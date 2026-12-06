"""Translation baseline: quality-weighted stacking and raw CFA RGB backprojection."""

from __future__ import annotations

import atexit
import sys
import time
from typing import Callable
from dataclasses import replace
from functools import partial
from itertools import islice

import numpy as np

from planetrecon import constants as C
from planetrecon.backends.base import select_backend
from planetrecon.calibration import Calibration, apply_calibration, load_calibration
from planetrecon.detector import (
    bilinear_demosaic,
    bilinear_shift_zero,
    PreparedBilinearDemosaic,
    cfa_accumulate,
    extract_green_proxy,
    is_bayer,
)
from planetrecon.io.source import FrameSource
from planetrecon.rank import laplacian_score
from planetrecon.reconstruction import ReconstructionConfig
from planetrecon.result import DeferredResult, ReconstructionResult
from planetrecon.pipeline.provenance import capture_provenance
from planetrecon.pipeline.colour import complete_bayer_rgb


# A checkpoint holds every accumulator (with Fourier weighting, two full-frame sums
# per rank bin), so it is rewritten at most this often during a stack.
CHECKPOINT_INTERVAL_S = 60.

PreviewFn = Callable[[ReconstructionResult, dict], None]
CancelFn = Callable[[], bool]


class SetupProgress:
    """Lightweight event for setup phases that precede the first stacked frame."""
    stage = 'setup'


def _alignment_plane(frame: np.ndarray, color_mode: str) -> np.ndarray:
    if frame.ndim == 3 and frame.shape[-1] == 3:
        return 0.5 * frame[..., 1] + 0.25 * frame[..., 0] + 0.25 * frame[..., 2]
    if is_bayer(color_mode):
        return extract_green_proxy(frame, color_mode)
    return np.asarray(frame, dtype=np.float64)


def _colour_registration_plane(frame: np.ndarray, color_mode: str, *, demosaic=None) -> np.ndarray:
    """Use every colour for motion estimates; original samples form the output."""
    if is_bayer(color_mode):
        rgb = bilinear_demosaic(frame, color_mode) if demosaic is None else demosaic(frame)
        return rgb @ np.array([.25, .5, .25])
    return _alignment_plane(frame, color_mode)


def _saturated(frame: np.ndarray, bit_depth: int) -> bool:
    if bit_depth > 16:  # floating observations have no integer ADC ceiling
        return False
    peak = (1 << min(int(bit_depth), 16)) - 1
    frac = float(np.mean(np.asarray(frame) >= peak))
    return bool(frac > 0.05)


def stack_source(
    source: FrameSource,
    config: ReconstructionConfig,
    *,
    calibration: Calibration | None = None,
    on_event: PreviewFn | None = None,
    should_cancel: CancelFn | None = None,
    resume_from=None,
    state_checkpoint=None,
    preprocessing=None,
    preprocessing_cache=None,
    cache_validation=None,
    verify_cache=True,
) -> ReconstructionResult:
    from contextlib import nullcontext
    from planetrecon.backends.memory import cuda_allocation_limit
    from planetrecon.memory import cpu_memory_limit
    from planetrecon.pipeline.brightness import detector_full_scale, normalise_result

    full_scale = detector_full_scale(source, config, calibration) if config.normalise_brightness else None

    context = (cuda_allocation_limit(config.max_vram_bytes)
               if config.device != 'cpu' and config.geometry_mode == 'none' else nullcontext(None))
    from planetrecon.io.readahead import Readahead
    with cpu_memory_limit(config.max_ram_bytes) as cpu_report, context as memory_report, \
            Readahead(source) as reader:
        def event(result, info):
            if result.stage == 'setup':
                on_event(result, info)
                return

            def finish(result):
                if full_scale is not None:
                    normalise_result(result, config.normalise_percent, full_scale)
                if cpu_report is not None:
                    result.provenance['cpu_memory_budget'] = cpu_report
            if isinstance(result, DeferredResult):
                result.then(finish)
            else:
                finish(result)
            if on_event is not None:
                on_event(result, info)
        result = _stack_source(source, config, calibration=calibration, on_event=event if on_event else None,
                             should_cancel=should_cancel, resume_from=resume_from,
                             state_checkpoint=state_checkpoint, memory_report=memory_report, reader=reader,
                             preprocessing=preprocessing, preprocessing_cache=preprocessing_cache,
                             cache_validation=cache_validation, verify_cache=verify_cache)
        if cpu_report is not None:
            result.provenance['cpu_memory_budget'] = cpu_report
        if full_scale is not None:
            normalise_result(result, config.normalise_percent, full_scale)
        if config.geometry_mode != 'none':
            from planetrecon.geometry.pose import output_epoch
            # The time a motion-model stack represents; output names follow it.
            epoch = output_epoch(source, config.reference_epoch_s, cadence_s=config.cadence_s)
            if epoch is not None:
                result.provenance['output_epoch'] = epoch
        return result


def _stack_source(
    source: FrameSource,
    config: ReconstructionConfig,
    *,
    calibration: Calibration | None = None,
    on_event: PreviewFn | None = None,
    should_cancel: CancelFn | None = None,
    resume_from=None,
    state_checkpoint=None,
    preprocessing=None,
    preprocessing_cache=None,
    cache_validation=None,
    verify_cache=True,
    memory_report=None,
    reader=None,
) -> ReconstructionResult:
    """``reader`` (``io.readahead.Readahead``) reads ahead of each pass; source reads go through it."""
    if reader is None:
        from planetrecon.io.readahead import Readahead
        reader = Readahead(source)
    if resume_from is not None or state_checkpoint is not None:
        from planetrecon import resume
        if state_checkpoint is not None:
            resume.validate_destination(state_checkpoint,source,config)
    if any(getattr(config, key) is not None for key in (
            "bias_path", "dark_path", "flat_path", "gain_e_per_adu", "read_noise_e", "saturate_adu")):
        if calibration is not None:
            raise ValueError("use either calibration settings or an explicit Calibration, not both")
        from planetrecon.pipeline.preprocess_cache import _calibration_shape
        calibration = load_calibration(config, *_calibration_shape(source))
    if source.color_mode() not in ('mono', 'RGB', 'BGR', 'RGGB', 'GRBG', 'GBRG', 'BGGR'):
        raise ValueError(f'unsupported reconstruction color mode {source.color_mode()!r}')
    if source.metadata().units == 'e-' and calibration and calibration.gain_e_per_adu is not None:
        raise ValueError('gain calibration cannot be applied to observations already in electrons')
    fallback_warnings = []  # Local alignment that cannot apply at all falls back to global, visibly.
    selection = reference_selection = None
    cache_status = {'status': 'disabled', 'reason': 'Cached preprocessing is disabled for this run.'}
    if config.frame_preselection:
        from planetrecon.pipeline.preprocess_cache import (load_cache, identity, cache_report, selection_digest,
                                                           effective_selection)
        if preprocessing is not None:
            from planetrecon.pipeline.capture_hash import LEGACY_HASH_METHOD
            expected = preprocessing.validation_identity or preprocessing.identity
            if (preprocessing.cancelled or expected != identity(source, config, calibration, should_cancel,
                    hash_method=expected.get('pixels_hash_method', LEGACY_HASH_METHOD))
                    or preprocessing.digest != selection_digest(preprocessing)):
                raise ValueError('preprocessing measurements do not match the input or configuration')
            selection = preprocessing
            cache_status = cache_report(selection, config=config, source=source)
        else:
            selection, cache_status = load_cache(source, config, calibration, path=preprocessing_cache,
                                                should_cancel=should_cancel, validation=cache_validation,
                                                verify=verify_cache)
            if cache_status['status'] in ('stale', 'invalid'):
                raise ValueError(cache_status['reason'] + ' Run Preprocess again or disable cached preprocessing.')
        selection, cache_status = effective_selection(selection, cache_status, config)
        if config.local_alignment and selection is None:
            raise ValueError('Local alignment requires a matching cache. Run Preprocess first.')
        if config.stack_percent < 100 and selection is None:
            raise ValueError('Best-frame selection requires a matching preprocessing cache. Run Preprocess first, or set best frames to 100%.')
        reference_selection = selection
        if selection is not None and config.stack_percent < 100:
            from planetrecon.pipeline.preprocess import best_frame_mask, quality_range
            accepted = best_frame_mask(selection, config.stack_percent, config.frame_selection_mode)
            detail = {'percent': config.stack_percent, 'mode': config.frame_selection_mode,
                      'screened_frames': int(selection.accepted.sum()),
                      'selected_frames': int(accepted.sum()),
                      'additional_exclusions': int(selection.accepted.sum() - accepted.sum()),
                      'ranking': 'cached quality descending; equal scores use earliest frame'}
            if config.frame_selection_mode == 'quality_range':
                low, high = quality_range(selection)
                detail.update(quality_minimum=low, quality_maximum=high,
                              quality_cutoff=None if low is None else low+(high-low)*(1-config.stack_percent/100.),
                              ranking='strictly above capture quality-range cutoff; screening still applies')
            selection = replace(selection, accepted=accepted,
                                summary={**selection.summary, 'best_frame_selection': detail})
        if selection is not None:
            if not selection.accepted.any():
                raise ValueError('no usable frames remain after preprocessing')
            reference_mask = reference_selection if config.geometry_mode != 'none' else selection
            if config.local_alignment and np.count_nonzero(reference_mask.accepted) < 4:
                fallback_warnings.append('Fewer than four frames are selected, too few for a local alignment '
                                         'reference; using global alignment. Select more frames to enable it.')
                config = replace(config, local_alignment=False)
            if config.reference_index >= len(selection.accepted):
                raise ValueError('reference_index is outside the capture')
            if config.reference_index and not reference_mask.accepted[config.reference_index]:
                raise ValueError('selected reference frame was rejected by preprocessing or best-frame selection; choose a retained frame or automatic reference 0')
    if config.geometry_mode != "none" and hasattr(source, 'member_ranges'):
        from planetrecon.pipeline.capture_set_stack import stack_capture_set
        result = stack_capture_set(source, config, calibration=calibration, on_event=on_event,
                                   should_cancel=should_cancel, resume_from=resume_from,
                                   state_checkpoint=state_checkpoint, selection=selection, cache_status=cache_status,
                                   reference_selection=reference_selection, verify_cache=verify_cache)
        result.warnings = fallback_warnings + list(result.warnings)
        return result
    if config.geometry_mode != "none":
        from planetrecon.pipeline.geometry_stack import stack_source_geometry

        result = stack_source_geometry(
            source,
            config,
            calibration=calibration,
            on_event=on_event,
            should_cancel=should_cancel,
            resume_from=resume_from,
            state_checkpoint=state_checkpoint,
            selection=selection, cache_status=cache_status, reference_selection=reference_selection,
            reader=reader,
        )
        result.warnings = fallback_warnings + list(result.warnings)
        return result
    if hasattr(source, 'member_ranges'):
        raise ValueError('A capture set is stacked with a motion model, which matches each capture to the '
                         'reference capture; choose a motion model (Field with rate 0 for a still target).')
    budget_error = memory_report and memory_report['error']
    backend, report = select_backend('cpu' if budget_error else config.device, threads=config.threads)
    if budget_error:
        report.requested, report.fallback, report.reason = config.device, True, budget_error
    report.execution_history = [backend.name]
    meta = source.metadata()
    color = source.color_mode()
    n = source.n_frames()
    shape = source.frame_shape()
    h, w = int(shape[0]), int(shape[1])
    if n < 1 or h < 5 or w < 5:
        raise ValueError("stack requires frames of at least 5 by 5 pixels")
    if config.reference_index >= n:
        raise ValueError("reference_index is outside the capture")
    bit_depth = meta.bit_depth
    units = "e-" if calibration and calibration.gain_e_per_adu is not None else meta.units
    bayer = is_bayer(color)
    demosaic = PreparedBilinearDemosaic((h, w), color) if bayer else None
    # Alignment points register Bayer captures on bilinear RGB luminance. They
    # require cached screening, so scalar quality weights stay unchanged.
    colour_registration = config.local_alignment and bayer
    alignment_plane = partial(_colour_registration_plane, demosaic=demosaic) if colour_registration else _alignment_plane
    rgb = color in ("RGB", "BGR") or bayer
    from planetrecon.pipeline.drizzle import OutputGrid
    grid = OutputGrid((h, w), config.drizzle) if config.drizzle != 1 else None
    out_h, out_w = (h, w) if grid is None else grid.shape
    if rgb:
        accum = np.zeros((out_h, out_w, 3), dtype=np.float64)
        weight = np.zeros((out_h, out_w, 3), dtype=np.float64)
        channel_order = "RGB"
    else:
        accum = np.zeros((out_h, out_w), dtype=np.float64)
        weight = np.zeros((out_h, out_w), dtype=np.float64)
        channel_order = "mono"
    # Fourier weighting keeps one accumulator pair per local-quality rank bin.
    from planetrecon.pipeline import fourier_weights
    rank_bins = (fourier_weights.rank_bins(int(np.count_nonzero(selection.accepted)), config.drizzle)
                 if config.fourier_active else 0)
    n_bins = 2 * rank_bins
    if grid is not None:
        grid.check_memory(3 if rgb else 1, n_bins, config)
    bin_accum = np.zeros((n_bins,) + accum.shape) if n_bins else None
    bin_weight = np.zeros((n_bins,) + weight.shape) if n_bins else None

    from planetrecon.pipeline.ap_align import within_shift
    from planetrecon.pipeline.centring import VERSION as CENTRING_VERSION, Centring, spread
    centring = Centring(config.centre_target, config.surface_target, config.drizzle)

    def placed(shift):
        """A registration pull as one onto the output grid."""
        shift = centring.pulled(shift)
        return shift if grid is None else grid.field(shift)

    def usable_frame(raw):
        """The calibrated frame, or None when it has non-finite samples or too many saturated ones."""
        if (raw.dtype.kind not in 'ui' and not np.all(np.isfinite(raw))) or (
                config.reject_saturated and _saturated(raw, bit_depth)):
            return None
        calibrated, cal_info = apply_calibration(raw, calibration)
        if ((calibration is not None or raw.dtype.kind not in 'ui') and not np.all(np.isfinite(calibrated))) or (
                config.reject_saturated and cal_info["saturated"]):
            return None
        return calibrated

    reference = None
    reference_index = None
    chosen_reference = (config.reference_index if config.reference_index else
                        selection.best_reference_index if selection is not None else None)
    if chosen_reference is not None:
        raw_ref = reader.read_raw(chosen_reference)
        calibrated_ref, ref_info = apply_calibration(raw_ref, calibration)
        if (not np.all(np.isfinite(calibrated_ref)) or
                (config.reject_saturated and (_saturated(raw_ref, meta.bit_depth) or ref_info["saturated"]))):
            raise ValueError("selected reference frame is invalid or saturated")
        reference = alignment_plane(calibrated_ref, color)
        reference_index = chosen_reference
    n_used = 0
    n_rejected = 0
    cancelled = False
    # Quality of each accumulated frame (NaN otherwise) for the stack summary;
    # None after resuming a checkpoint that predates the record.
    frame_quality = np.full(n, np.nan)
    pending_quality = {}
    warnings = fallback_warnings + list(report.warnings)
    if "warnings" in meta.extras:
        warnings.extend(meta.extras["warnings"].value)
    if report.fallback:
        warnings.append(report.reason)
    seq = 0

    snapshot_provenance = capture_provenance(source, config, calibration)
    snapshot_provenance["preprocessing_cache"] = cache_status
    snapshot_provenance["scalar_frame_weight"] = "linear quality"
    snapshot_provenance['frame_brightness'] = 'recorded detector values; explicit calibration only; no per-frame brightness normalisation'
    if selection is not None:
        snapshot_provenance['preprocessing'] = selection.summary
    snapshot_provenance["registration"] = "Gaussian 1.5px amplitude correlation with subpixel peak fit"
    if grid is not None:
        snapshot_provenance['drizzle'] = grid.provenance()
    if memory_report is not None:
        snapshot_provenance['cuda_allocation_budget'] = memory_report
    next_index = 0
    state_identity = None
    restored = None
    if resume_from is not None or state_checkpoint is not None:
        state_identity = resume.identity(source, config, calibration, should_cancel)
        from planetrecon.pipeline.preprocess_cache import reconstruction_digest
        state_identity["preprocessing_digest"] = reconstruction_digest(selection) if selection is not None else None
        if config.local_alignment:
            state_identity['ap_registration_version'] = 1
            state_identity['local_registration_version'] = 2 if colour_registration else 1
            state_identity['local_template_boundary'] = 'normalised support; best-frame fill'
        if n_bins:
            state_identity['fourier_bins'] = n_bins
        if config.moon_stacking and not config.surface_target:
            from planetrecon.pipeline.moons import VERSION as MOON_VERSION
            state_identity['moon_stacking_version'] = MOON_VERSION
        if centring.enabled:
            state_identity['centring_version'] = CENTRING_VERSION
    if resume_from is not None:
        restored = resume.load(resume_from, state_identity, accum.shape, n, bayer, bins=n_bins,
                               native=(h, w))
        centring.restore(restored['centring'])
        bin_accum, bin_weight = restored['bin_accum'], restored['bin_weight']
        accum, weight = restored["accum"], restored["weight"]
        reference, reference_index = restored["reference"], restored["reference_index"]
        n_used, n_rejected = restored["n_used"], restored["n_rejected"]
        next_index = restored["next_index"]
        frame_quality = restored[resume.FRAME_QUALITY]
        history = restored["execution_history"]
        report.execution_history = history + ([] if history[-1] == backend.name else [backend.name])
        warnings = list(dict.fromkeys(restored["warnings"] + warnings))
        snapshot_provenance["resumed_from_frame"] = next_index

    device_sums = None  # Alignment-point CUDA batch sums; CPU arrays stay authoritative.

    def flush_device(everything=True):
        device_sums.flush(accum, weight, bins=(bin_accum, bin_weight) if n_bins else None, everything=everything)

    def cpu_fallback(exc):
        nonlocal backend, reference
        if backend.name != "cuda":
            raise exc
        from planetrecon.backends.cpu import CPUBackend
        message = f"CUDA operation failed; continued on CPU with prior sums retained: {type(exc).__name__}: {exc}"
        backend = CPUBackend(threads=config.threads)
        report.selected, report.fallback, report.reason = "cpu", True, message
        report.execution_history.append("cpu")
        warnings.append(message)
        if reference is not None:
            reference = backend.prepare_reference(reference)
        if device_sums is not None and (device_sums.pending or device_sums.bin_pending):
            try:
                flush_device()
            except Exception:
                # Unmerged device sums are lost: recompute exactly those frames' sums on CPU.
                pending, bin_only = device_sums.discard()
                for index in pending:
                    accumulate(process_frame((index, reader.read_raw(index))))
                for index in bin_only:
                    accumulate(process_frame((index, reader.read_raw(index))), main=False)

    def setup_progress(phase, done, total):
        if on_event is not None:
            on_event(SetupProgress, {'phase': phase, 'n_processed': done, 'n_total': total,
                                     'backend': backend.name})

    def prepare_reference():
        nonlocal reference
        if reference is not None:
            try:
                reference = backend.prepare_reference(reference)
            except RuntimeError as exc:
                cpu_fallback(exc)

    prepare_reference()

    def stop_requested():
        return should_cancel is not None and bool(should_cancel())

    if reference is None:
        # Without screening, the first valid frame is the fixed reference.
        for index in range(next_index, n):
            if stop_requested():
                cancelled = True
                break
            calibrated = usable_frame(reader.read_raw(index))
            if calibrated is not None:
                reference, reference_index = alignment_plane(calibrated, color), index
                prepare_reference()
                break

    local_matcher = None
    local_selection = None
    if config.local_alignment:
        from planetrecon.pipeline.ap_align import (REFERENCE_FRAMES, AlignmentPoints, FrameGroups,
                                                   calibration_indices, calibration_samples, refined_reference,
                                                   select_locally)
        from planetrecon.pipeline.local_align import cpu_backproject
        accepted = np.flatnonzero(selection.accepted)
        order = np.argsort(-selection.measurements[accepted, 0], kind='stable')
        candidates = accepted[order[:REFERENCE_FRAMES]]
        snapshot_provenance['local_alignment'] = {
            'version': 2 if colour_registration else 1, 'enabled': True, 'anchor_index': reference_index,
        }
        if colour_registration:
            snapshot_provenance['local_alignment']['registration_proxy'] = 'bilinear RGB luminance (0.25 R + 0.5 G + 0.25 B)'

        def read_plane(index):
            raw = reader.read_raw(index)
            if backend.name == 'cuda' and calibration is None:
                return backend.registration_plane(raw, color)  # Uploads the raw samples; float64 on the device.
            calibrated, _ = apply_calibration(raw, calibration)
            if backend.name == 'cuda':
                return backend.registration_plane(calibrated, color)
            return alignment_plane(calibrated, color)
        setup_group = _group_frames(h * w, 6 if rgb else 2, memory_report)
        group_stage, group_count = None, [0]

        def group_planes(indices):
            """Registration planes (B, h, w) of frames uploaded together without blocking (CUDA)."""
            nonlocal group_stage
            if group_stage is None:
                from planetrecon.backends.torch_ap import PinnedStage
                group_stage = PinnedStage()
            group_count[0] += 1
            raws = [reader.read_raw(index) for index in indices]
            # Uncalibrated integer frames go up as they are read.
            images = group_stage.upload_stack(('frames', group_count[0] % 2), raws if calibration is None else
                                              [apply_calibration(raw, calibration)[0] for raw in raws])
            return backend.registration_planes(images, color)

        def frame_groups():
            if backend.name != 'cuda':
                return None
            return FrameGroups(group_planes, backend, setup_group, plan=reader.expect, should_cancel=should_cancel)
        if resume_from is None:
            try:
                reference = refined_reference(reference, candidates, read_plane, backend.phase_correlation,
                                              config.max_shift_px, size=config.ap_size,
                                              use_cuda=backend.name == 'cuda', should_cancel=should_cancel,
                                              progress=setup_progress, plan=reader.expect, groups=frame_groups(),
                                              centring=centring)
            except RuntimeError as exc:
                cpu_fallback(exc)
                reference = refined_reference(reference, candidates, read_plane, backend.phase_correlation,
                                              config.max_shift_px, size=config.ap_size,
                                              should_cancel=should_cancel, progress=setup_progress,
                                              plan=reader.expect, centring=centring)
            prepare_reference()
        detail = snapshot_provenance['local_alignment']
        local_matcher = AlignmentPoints(reference, size=config.ap_size, should_cancel=should_cancel)
        if local_matcher.layers:
            def calibrate():
                groups = frame_groups()
                if groups is not None:
                    local_matcher.calibrate_groups(groups.aligned(
                        reference, calibration_indices(np.flatnonzero(selection.accepted)), config.max_shift_px,
                        offset=centring.offset, message='cancelled during alignment point registration'))
                    return
                local_matcher.calibrate(calibration_samples(np.flatnonzero(selection.accepted), read_plane,
                                                            backend.phase_correlation, reference,
                                                            config.max_shift_px, plan=reader.expect,
                                                            offset=centring.offset))
            local_matcher.use_cuda = backend.name == 'cuda'
            try:
                calibrate()
            except RuntimeError as exc:
                local_matcher.release_cuda()
                local_matcher.use_cuda = False
                cpu_fallback(exc)
                calibrate()
        detail.update(local_matcher.provenance, template_frames=len(candidates),
                      template='best selected frames averaged after global alignment, then again after '
                               'alignment-point registration to that mean; '
                               + ('target centred on the frame' if centring.reason is None else
                                  'origin anchored to the best frame'))
        if not local_matcher.layers:
            warnings.append('No bright, textured region fits an alignment point; using global alignment.')
        screened = np.flatnonzero(reference_selection.accepted)
        count = int(np.count_nonzero(selection.accepted))
        if not local_matcher.layers and n_bins:
            warnings.append('Fourier weighting needs alignment points; using ordinary weights.')
            n_bins, bin_accum, bin_weight = 0, None, None
        if local_matcher.layers and len(screened) <= count and not n_bins:
            # Every screened frame is selected (e.g. 100%): each point would
            # choose every frame, so ranking cannot change the result.
            detail['local_quality'] = {'frames_per_point': count, 'ranked_frames': 0,
                                       'skipped': 'every screened frame is selected'}
        elif local_matcher.layers:
            try:
                def rank_group(indices):
                    """Global shifts and point scores of frames registered together on CUDA."""
                    from planetrecon.backends import precision
                    from planetrecon.backends.torch_ap import local_quality_batch
                    planes = group_planes(indices)
                    found = backend.phase_correlations(reference, planes)
                    centres = group_stage.upload(('centres', group_count[0] % 2), local_matcher.centres.astype(float)[None]
                                                 + np.array([[float(dy), float(dx)] for dx, dy in found])[:, None, :])
                    return found, local_quality_batch(planes.to(precision.REGISTRATION), centres, local_matcher.size / 4)
                cuda_ranking = backend.name == 'cuda'
                local_selection = select_locally(local_matcher, screened, read_plane, backend.phase_correlation,
                                                 reference, count, selection.accepted.copy(), should_cancel,
                                                 use_cuda=cuda_ranking, progress=setup_progress,
                                                 n_bins=rank_bins if n_bins else 0,
                                                 global_scores=selection.measurements[:, 0], plan=reader.expect,
                                                 measure_group=rank_group if cuda_ranking else None,
                                                 group=setup_group, grid=grid)
            except RuntimeError as exc:
                cpu_fallback(exc)
                local_selection = select_locally(local_matcher, screened, read_plane, backend.phase_correlation,
                                                 reference, count, selection.accepted.copy(), should_cancel,
                                                 progress=setup_progress,
                                                 n_bins=rank_bins if n_bins else 0,
                                                 global_scores=selection.measurements[:, 0], plan=reader.expect,
                                                 grid=grid)
            selection = replace(selection, accepted=local_selection.frames())
            detail['local_quality'] = {
                'frames_per_point': count, 'ranked_frames': len(screened),
                'candidates': 'every screened frame',
                'contributing_frames': int(np.count_nonzero(selection.accepted)),
                'measure': 'squared Laplacian of the 1.5 px smoothed plane, Gaussian-weighted around each '
                           'point, divided by local brightness squared',
                'blending': 'normalised Gaussian footprints (sigma 0.6 x spacing); global selection outside points',
            }
        snapshot_provenance['registration'] += ' + alignment points'
        resident = None
        if backend.name == 'cuda':
            resident = _device_sums_fit((out_h, out_w), 3 if rgb else 1, n_bins, memory_report)
            if not resident['fits']:
                # Large frames (e.g. a 16-megapixel lunar surface with rank bins): registration stays on
                # CUDA, and each frame is added to the host sums, which are authoritative anyway.
                detail['cuda_execution'].update(accumulation=resident['reason'])
        if backend.name == 'cuda' and resident['fits']:
            from planetrecon.backends.torch_ap import DeviceSums
            if local_selection is not None:
                blend = local_selection.blend_tensors()
            else:
                # Every screened frame is selected: each frame weighs its score everywhere.
                import torch
                zeros = lambda *size: torch.zeros(size, dtype=torch.float64, device='cuda:0')
                blend = zeros(out_h, 1), zeros(1, out_w), zeros(out_h * out_w), torch.ones(
                    out_h * out_w, dtype=torch.float64, device='cuda:0')
            device_sums = DeviceSums((out_h, out_w), 3 if rgb else 1, n_bins, blend)
            group_frames = _group_frames(out_h * out_w, 6 if rgb else 2, memory_report)
            detail['cuda_execution'].update(
                frame_group=group_frames,
                accumulation=('fused Triton backprojection and slot sums (footprints computed per pixel)'
                              if device_sums.kernels is not None else 'torch backprojection and per-term sums'))

    moon_stack = None
    moon_state = None  # Checkpointed moon definitions; None when moons were not looked for.
    pending_moons = {}

    def moon_contributions(index, calibrated, plane, global_shift, score):
        if moon_stack is None:
            return
        if local_selection is not None:
            # Outside the alignment points the global frame selection applies.
            score = score * float(local_selection.global_mask[index])
        if score > 0:
            pending_moons[int(index)] = (moon_stack.contribute(int(index), calibrated, plane, global_shift), score)

    def emit(stage: str, incomplete: bool) -> None:
        """Report progress. The result's image, coverage and provenance are formed only if the
        consumer reads them (or keeps the result), so progress alone costs no image."""
        nonlocal seq
        if on_event is None:
            return

        def form(result):
            if device_sums is not None and device_sums.pending:
                try:
                    device_sums.flush_main(accum, weight)
                except RuntimeError as exc:
                    cpu_fallback(exc)
            cov = weight.copy()
            result.image = _normalise_stack(accum, weight) if moon_stack is None else moon_stack.composite(
                _normalise_stack(accum, weight))
            result.coverage, result.validity = cov, cov > 0
        result = DeferredResult(
            form,
            units=units,
            channel_order=channel_order,
            backend=backend.name,
            precision=backend.precision,
            stage=stage,
            incomplete=incomplete,
            n_used=n_used,
            n_rejected=n_rejected,
            provenance={
                **snapshot_provenance,
                "device_report": report.__dict__,
                "color_mode": color,
                "baseline_operator_version": C.BASELINE_OPERATOR_VERSION,
                "source": meta.as_dict(),
                "n_captured": n,
                "reference_index": reference_index,
            },
            warnings=list(warnings),
        )
        result.then(complete_bayer_rgb)
        seq += 1
        held = sys.getrefcount(result)
        on_event(result, {"seq": seq, "n_used": n_used, "n_processed": n_used + n_rejected, "n_total": n,
                          "backend": backend.name, "device_report": dict(report.__dict__)})
        if not result.formed and sys.getrefcount(result) > held:
            result.form()  # The consumer kept it: form it while the sums are those it reports.

    def device_group(chunk):
        """Alignment points on CUDA for a group of (index, raw): planes, matching, backprojection and
        weights stay on the device. Returns (indices used, (indices, contributions, pairs) or None).

        The frames go up in one non-blocking upload; their saturation counts, correlation surfaces
        and moon centroid windows come back in one copy, so the CPU prepares the next group while the
        GPU resamples and accumulates this one.
        """
        import torch
        kept = []
        for index, raw in chunk:
            index = int(index)
            if not selection.accepted[index] or not np.isfinite(selection.measurements[index, 0]):
                continue
            if raw.dtype.kind not in 'ui' and not np.all(np.isfinite(raw)):
                continue
            if calibration is None:
                calibrated = raw  # The raw samples are the measurements; saturation is counted on the device.
            else:
                if config.reject_saturated and _saturated(raw, bit_depth):
                    continue
                calibrated, cal_info = apply_calibration(raw, calibration)
                if not np.all(np.isfinite(calibrated)) or (config.reject_saturated and cal_info["saturated"]):
                    continue
            # Local quality already registered this frame against the same reference.
            shift = local_selection.shifts.get(index) if local_selection is not None else None
            kept.append([index, calibrated, shift])
        if not kept:
            return set(), None
        local_matcher._check_cancel()
        device_sums.groups += 1
        # Raw integer samples stay integers on the device; the kernels read them as float64.
        images = device_sums.stage.upload_stack(('frames', device_sums.groups % 2),
                                                [calibrated for _, calibrated, _ in kept])
        if device_sums.kernels is None:
            images = images.to(torch.float64)
        planes = backend.registration_planes(images, color)
        missing = [k for k, item in enumerate(kept) if item[2] is None]
        if missing:
            sub = planes if len(missing) == len(kept) else planes[torch.as_tensor(missing, device=planes.device)]
            for k, found in zip(missing, backend.phase_correlations(reference, sub)):
                kept[k][2] = found
        good = [k for k, (_, _, shift) in enumerate(kept) if within_shift(shift, config.max_shift_px, centring.registration_offset)]
        if not good:
            return set(), None
        if len(good) < len(kept):
            kept = [kept[k] for k in good]
            select = torch.as_tensor(good, device='cuda:0')
            images, planes = images[select], planes[select]
        shifts = [(float(shift[0]), float(shift[1])) for _, _, shift in kept]
        # Everything the CPU needs from the device, in one copy.
        parts, sizes = [], []
        count_saturated = calibration is None and config.reject_saturated and bit_depth <= 16
        if count_saturated:
            peak = (1 << int(bit_depth)) - 1
            samples = images if images.dtype.is_floating_point else images.to(torch.int32)  # No uint16 compare.
            parts.append((samples >= peak).flatten(1).sum(1).to(torch.float64))
        matcher = local_matcher._device()
        points = len(local_matcher.centres) > 0
        if points:
            ncc = matcher.correlations(planes, shifts)
            parts.append(ncc.reshape(-1).to(torch.float64))
        plan = None
        if moon_stack is not None:
            plan = moon_stack.plan([(index, centring.pulled(shift)) for (index, _, _), shift in zip(kept, shifts)], (h, w))
            parts.append(moon_stack.device_windows(
                planes, plan, upload=lambda a: device_sums.stage.upload(('moons', device_sums.groups % 2), a)))
        sizes = [len(part) for part in parts]
        host = torch.cat(parts).cpu().numpy() if parts else np.zeros(0)
        pieces = iter(np.split(host, np.cumsum(sizes)[:-1]) if parts else [])
        usable = np.ones(len(kept), bool)
        if count_saturated:
            usable &= next(pieces) / images[0].numel() <= .05
        ncc_host = next(pieces).reshape(ncc.shape) if points else None
        windows = next(pieces) if moon_stack is not None else None
        if not usable.any():
            return set(), None
        rows = np.flatnonzero(usable)
        if len(rows) < len(kept):
            select = torch.as_tensor(rows, device='cuda:0')
            images = images[select]
            ncc_host = ncc_host[rows] if points else None
        fields = placed(matcher.solve(ncc_host, [shifts[k] for k in rows]))
        if device_sums.kernels is not None:
            from planetrecon.detector import BAYER_PATTERNS
            labels = ([["RGB".index(c) for c in row] for row in BAYER_PATTERNS[color]] if bayer else None)
            contributions = device_sums.kernels.pull(images, fields, labels, grid)
        else:
            contributions = backend.backproject_group(images, fields, color, grid)
        indices, scores, pairs = [], [], []
        for f, k in enumerate(rows):
            index = kept[k][0]
            score = max(selection.measurements[index, 0], 1e-12)
            pending_quality[index] = score
            indices.append(index)
            scores.append(score)
            terms = (local_selection.pairs(index, device_sums.main) if local_selection is not None
                     else [(device_sums.main, np.zeros(0, np.int64), 1.)])
            pairs.extend((f, slot, chosen, outside, score) for slot, chosen, outside in terms)
        if moon_stack is not None:
            # While the GPU resamples: the moons' centroids on their windows of the registration planes.
            followed = moon_stack.follow([calibrated for _, calibrated, _ in kept], plan, windows)
            for k, index, score in zip(rows, indices, scores):
                if local_selection is not None:
                    # Outside the alignment points the global frame selection applies.
                    score = score * float(local_selection.global_mask[index])
                if score > 0:
                    pending_moons[index] = (followed[k], score)
        return set(indices), (indices, contributions.reshape(len(rows), out_h * out_w, -1), pairs)

    pinned = {}

    def host_maps(index):
        """This frame's selection map and [(bin, map)] from the device into reused page-locked buffers.

        The per-frame path adds each frame before forming the next, so the buffers are free again;
        forming a 16-megapixel frame's 16 bin maps on the host took 1.3 s, on the device 0.07 s.
        """
        import torch
        order, selections, outside = local_selection.bin_selections(index) if n_bins else ([], None, -1)
        needed = 1 + len(order)
        buffer = pinned.get('maps')
        if buffer is None or buffer.shape[0] < needed:
            # The selection map and this frame's rank bins (each frame falls in a bin's one half).
            buffer = pinned['maps'] = torch.empty((needed, out_h, out_w), dtype=torch.float64, pin_memory=True)
        buffer[0].copy_(local_selection.weights_tensor(index))
        if n_bins and order:
            # A few maps at a time keep the device's working set small beside the frame.
            j = 1
            for start in range(0, len(order), 2):
                part = local_selection._device_maps(selections[start:start + 2], 'cuda:0')
                rest = local_selection._device[1]
                for idx_in_part, b in enumerate(order[start:start + len(part)]):
                    m = part[idx_in_part] + rest if b == outside else part[idx_in_part]
                    buffer[j].copy_(m)
                    j += 1
        host = buffer.numpy()
        return host[0], [(b, host[j + 1]) for j, b in enumerate(order)]

    def process_frame(item):
        index, raw = item
        if selection is not None and not selection.accepted[index]:
            return None
        calibrated = usable_frame(raw)
        if calibrated is None:
            return None
        if colour_registration and backend.name != 'cuda':
            plane = _alignment_plane(demosaic(calibrated), 'RGB')
        elif colour_registration and backend.name == 'cuda':
            # The device's colour registration plane (as the grouped CUDA path uses), not a host demosaic.
            try:
                plane = backend.registration_plane(calibrated, color).cpu().numpy()
            except RuntimeError as exc:
                cpu_fallback(exc)
                plane = alignment_plane(calibrated, color)
        else:
            plane = alignment_plane(calibrated, color)
        if local_selection is not None and int(index) in local_selection.shifts:
            shift = local_selection.shifts[int(index)]
        elif int(index) == reference_index and local_matcher is None:
            shift = (0., 0.)  # The reference frame itself.
        else:
            try:
                shift = backend.phase_correlation(reference, plane)
            except RuntimeError as exc:
                cpu_fallback(exc)
                shift = backend.phase_correlation(reference, plane)
        if not within_shift(shift, config.max_shift_px, centring.registration_offset):
            return None
        score = max(selection.measurements[index, 0] if selection is not None else laplacian_score(plane), 1e-12)
        if not np.isfinite(score):
            return None
        pending_quality[int(index)] = score
        moon_contributions(index, calibrated, plane, centring.pulled(shift), score)
        if local_matcher is not None:
            if local_matcher.use_cuda != (backend.name == 'cuda'):
                local_matcher.use_cuda = backend.name == 'cuda'
            try:
                global_shift = shift
                shift = (local_matcher.displacement_tensor(plane, shift) if backend.name == 'cuda'
                         else local_matcher.displacement(plane, shift))
            except RuntimeError as exc:
                if hasattr(local_matcher, 'release_cuda'):
                    local_matcher.release_cuda()
                cpu_fallback(exc)
                local_matcher.use_cuda = False
                shift = local_matcher.displacement(plane, shift)
        shift = placed(shift)
        projected = None
        if backend.name == 'cuda':
            try:
                projected = backend.backproject(calibrated, shift, color, grid)
            except RuntimeError as exc:
                cpu_fallback(exc)
                if hasattr(shift, 'detach'):
                    local_matcher.release_cuda()
                    local_matcher.use_cuda = False
                    shift = placed(local_matcher.displacement(plane, global_shift))
        if projected is None and grid is not None:
            projected = grid.backproject(calibrated, shift, color)
        elif projected is None and local_matcher is not None:
            projected = cpu_backproject(calibrated, shift, color)
        if projected is not None:
            if local_selection is not None and backend.name == 'cuda':
                # Host sums with CUDA registration (frames too large for device sums): the blended
                # footprints come from the device, into reused pinned buffers (see _host_maps).
                maps = host_maps(index)
                bins = ([(2*b + fourier_weights.half(index), np.multiply(m, score, out=m)) for b, m in maps[1]]
                        if n_bins else None)
                return (np.multiply(maps[0], score, out=maps[0]), *projected, bins)
            bins = [(2*b + fourier_weights.half(index), score * m) for b, m in local_selection.bin_weights(index)] if n_bins else None
            if local_selection is not None:
                # Per-pixel blend of the alignment points that selected this frame.
                score = score * local_selection.weights(index)
            return (score, *projected, bins)
        if bayer:
            add, wt = cfa_accumulate(calibrated, shift, color)
            return score, add, wt, None, None
        support = bilinear_shift_zero(np.ones((h, w), dtype=np.float64), (-shift[1], -shift[0]))
        if rgb:
            if calibrated.ndim != 3:
                raise ValueError('RGB source produced a 2-D frame')
            add = bilinear_shift_zero(calibrated, (-shift[1], -shift[0]))
            return score, add, support[..., None], None, None
        add = bilinear_shift_zero(calibrated, (-shift[1], -shift[0]))
        return score, add, support, None, None

    def accumulate(projected, main=True):
        """Add one frame's contributions; ``main=False`` adds only its Fourier rank-bin sums."""
        if projected is None:
            return
        score, add, wt, demo, support, *bins = projected
        terms = [(accum, score, add), (weight, score, wt)] if main else []
        for b, m in (bins[0] or []) if bins else []:
            terms += [(bin_accum[b], m, add), (bin_weight[b], m, wt)]
        _add_products(terms, config.threads)

    from planetrecon.pipeline.cpu_pool import CPUFramePool
    out_shape = (out_h, out_w, *shape[2:])

    def pilot_stack():
        """(accum, weight) of a spread sample of frames, contributed as the stack's are; None when cancelled."""
        indices = spread(np.arange(n) if selection is None else np.flatnonzero(selection.accepted))
        frames = ((int(index), reader.read_raw(int(index))) for index in indices)
        pilot_accum, pilot_weight = np.zeros_like(accum), np.zeros_like(weight)

        def progress(before, done):
            if before // 25 != done // 25:
                setup_progress('Measuring the target centre', done, len(indices))
        if device_sums is not None and backend.name == 'cuda':
            reader.expect(indices)
            try:
                for start in range(0, len(indices), group_frames):
                    if stop_requested():
                        return None
                    _, payload = device_group(list(islice(frames, group_frames)))
                    pairs = [] if payload is None else [pair for pair in payload[2] if pair[1] == device_sums.main]
                    if pairs:
                        device_sums.add(payload[0], payload[1], pairs)
                    progress(start, min(start + group_frames, len(indices)))
                device_sums.flush_main(pilot_accum, pilot_weight)
                return pilot_accum, pilot_weight
            except RuntimeError as exc:
                device_sums.discard()  # Pilot sums must not reach the stack's in the fallback.
                local_matcher.release_cuda()
                local_matcher.use_cuda = False
                cpu_fallback(exc)
                pilot_accum, pilot_weight = np.zeros_like(accum), np.zeros_like(weight)
                frames = ((int(index), reader.read_raw(int(index))) for index in indices)
            finally:
                device_sums.discard()
        reader.expect(indices)
        with CPUFramePool(config, out_shape, len(indices), enabled=backend.name == 'cpu',
                          should_cancel=should_cancel) as pool:
            if local_matcher is not None and pool.workers > 1:
                local_matcher.should_cancel = pool.stop.is_set
            try:
                for done, projected in enumerate(pool.map(process_frame, frames), 1):
                    if projected is not None:
                        score, add, wt = projected[:3]
                        _add_products([(pilot_accum, score, add), (pilot_weight, score, wt)], config.threads)
                    progress(done - 1, done)
            except InterruptedError:
                if not pool.cancelled():
                    raise
            finally:
                if local_matcher is not None:
                    local_matcher.should_cancel = should_cancel
            return None if pool.cancelled() else (pilot_accum, pilot_weight)

    if resume_from is None or restored['centring'] is None:
        if centring.needs_pilot and reference is not None and not cancelled:
            accepted_fits = None if local_matcher is None else len(local_matcher.accepted)
            sums = pilot_stack()
            # The pilot leaves no trace but the grid.
            pending_quality.clear()
            if accepted_fits is not None:
                del local_matcher.accepted[accepted_fits:]
            if sums is None:
                cancelled = True
            else:
                centring.settle(_normalise_stack(*sums), sums[1])
    snapshot_provenance['centring'] = centring.report()
    centring_warning = centring.warning((h, w))
    if centring_warning and centring_warning not in warnings:
        warnings = [*warnings, centring_warning]

    if cancelled or not config.moon_stacking:
        snapshot_provenance['moons'] = {'enabled': False}
    elif config.surface_target:
        # Craters and peaks are compact bright sources too; there is no planet beside the moons.
        snapshot_provenance['moons'] = {'enabled': True, 'skipped': 'the surface fills the frame'}
    elif selection is None or reference is None:
        snapshot_provenance['moons'] = {'enabled': True, 'skipped': 'needs preprocessing to choose a reference'}
    else:
        from planetrecon.pipeline import moons as moon_module
        times, real_time = moon_module.frame_times(source)
        t_out = .5 * (times[0] + times[-1])
        channels = 3 if rgb else 1
        if restored is not None and restored.get('moons') is not None:
            moon_stack = moon_module.MoonStack(
                [moon_module.Moon.from_dict(m) for m in restored['moons']['moons']], (h, w), channels, times,
                t_out, bayer=color if bayer else None, accum=restored['moon_accum'], weight=restored['moon_weight'],
                counts=restored['moons'].get('counts'), grid=grid)
            moon_summary = restored['moons'].get('summary', {})
        else:
            def read_moon_plane(index):
                raw = reader.read_raw(index)
                if backend.name == 'cuda' and (colour_registration or not bayer):
                    # The device registration plane is the stack's alignment plane here.
                    image = raw if calibration is None else apply_calibration(raw, calibration)[0]
                    registration = backend.registration_plane(image, color)
                    return registration.double().cpu().numpy(), registration
                calibrated, _ = apply_calibration(raw, calibration)
                plane = np.asarray(alignment_plane(calibrated, color), dtype=np.float64)
                return plane, plane

            def find_moons():
                points = local_matcher.centres if local_matcher is not None and local_matcher.layers else ()
                return moon_module.setup(
                    np.flatnonzero(local_selection.global_mask if local_selection is not None
                                   else selection.accepted), read_moon_plane,
                    lambda image, plane: centring.pulled(backend.phase_correlation(image, plane)), reference,
                    config.max_shift_px, times, t_out, real_time=real_time, points=points,
                    point_reach=.75 * config.ap_size, progress=setup_progress,
                    check_cancel=check_cancel, plan=reader.expect,
                    known_shifts=({k: centring.pulled(v) for k, v in local_selection.shifts.items()}
                                  if local_selection is not None else None),
                    offset=centring.offset)

            def check_cancel():
                if should_cancel is not None and should_cancel():
                    raise InterruptedError('stack cancelled while finding moons')
            try:
                found, moon_summary = find_moons()
            except RuntimeError as exc:
                cpu_fallback(exc)
                found, moon_summary = find_moons()
            moon_stack = moon_module.MoonStack(found, (h, w), channels, times, t_out,
                                               bayer=color if bayer else None, grid=grid)
        moon_state = {**moon_stack.state(), 'summary': moon_summary}
        if not moon_stack.moons:
            moon_stack = None
        snapshot_provenance['moons'] = {
            'enabled': True, 'version': moon_module.VERSION, 'method': moon_module.METHOD,
            'time_unit': 's' if real_time else 'frame', **moon_summary,
            'stacked': len(moon_stack.moons) if moon_stack is not None else 0,
            # Output positions (pixel indices, y then x) known before stacking, so progress
            # previews can point to the moons too.
            'positions_px': [] if moon_stack is None else moon_stack.positions()}

    with CPUFramePool(config, out_shape, n-next_index, enabled=backend.name == 'cpu',
                      should_cancel=should_cancel) as pool:
        if backend.name == 'cpu':
            report.frame_workers = pool.workers
        snapshot_provenance['cpu_frame_workers'] = {'workers': pool.workers, 'limit': pool.reason,
            'scratch_budget_bytes': pool.scratch_budget_bytes,
            'estimated_frame_bytes': pool.estimated_frame_bytes,
            'accumulation': 'capture order; float64; no frame brightness normalisation'}
        if local_matcher is not None and pool.workers > 1:
            # Only the owner polls the caller; workers observe a thread-safe flag.
            local_matcher.should_cancel = pool.stop.is_set
        if config.frame_preselection:
            emit('cache_ready', incomplete=True)
        # Selected frames in capture order, read ahead of the work; unselected frames are
        # skipped (counted as rejected from the gaps between indices).
        order = np.arange(next_index, n)
        if selection is not None:
            order = order[selection.accepted[next_index:]]
        raw_bytes = 2 * int(np.prod(shape))  # Raw samples are 16-bit integers.
        batches = reader.batches(order, min(config.batch_frames, max(1, (64 << 20) // raw_bytes)),
                                 should_cancel=should_cancel)
        last_checkpoint, dirty = [time.monotonic()], [False]

        def record(index, projected):
            """Count one consumed frame in capture order; ``projected`` is its CPU contributions,
            True when the device sums already hold it, or None when it was rejected."""
            nonlocal n_used, n_rejected
            # Screening exclusions may have been skipped while filling
            # the work batch. Account for exactly the consumed prefix.
            n_rejected += int(index) - (n_used + n_rejected)
            quality = pending_quality.pop(int(index), np.nan)
            moon_frame = pending_moons.pop(int(index), None)
            if projected is None or projected is False:
                n_rejected += 1
                return
            if projected is not True:
                accumulate(projected)
            if frame_quality is not None:
                frame_quality[int(index)] = quality
            if moon_frame is not None:
                moon_stack.add(*moon_frame)
            n_used += 1

        def save_checkpoint():
            resume.save(state_checkpoint, state_identity, {
                "accum": accum, "weight": weight, "reference": reference,
                "bin_accum": bin_accum, "bin_weight": bin_weight,
                "reference_index": reference_index, "n_used": n_used, "n_rejected": n_rejected,
                "next_index": n_used + n_rejected, resume.FRAME_QUALITY: frame_quality,
                "execution_history": report.execution_history, "warnings": warnings,
                "centring": centring.state(),
                "moons": moon_state if moon_stack is None else {**moon_state, **moon_stack.state()},
                "moon_accum": None if moon_stack is None else moon_stack.accum,
                "moon_weight": None if moon_stack is None else moon_stack.weight})
            last_checkpoint[0], dirty[0] = time.monotonic(), False

        for indices, batch in batches:
            if cancelled or pool.cancelled():
                cancelled = True
                break
            dirty[0] = True
            try:
                if device_sums is not None and backend.name == 'cuda':
                    items = list(zip(indices, batch))
                    for start in range(0, len(items), group_frames):
                        if pool.cancelled():
                            cancelled = True
                            break
                        chunk = items[start:start + group_frames]
                        if backend.name != 'cuda':  # A CUDA failure earlier in this batch.
                            for index, raw in chunk:
                                record(index, process_frame((index, raw)))
                            continue
                        try:
                            used, payload = device_group(chunk)
                            if payload is not None:
                                device_sums.add(*payload)
                        except RuntimeError as exc:
                            for index, _ in chunk:
                                pending_quality.pop(int(index), None)
                                pending_moons.pop(int(index), None)
                            local_matcher.release_cuda()
                            local_matcher.use_cuda = False
                            cpu_fallback(exc)
                            for index, raw in chunk:
                                record(index, process_frame((index, raw)))
                            continue
                        for index, _ in chunk:
                            record(index, int(index) in used)
                else:
                    for index, projected in zip(indices, pool.map(process_frame, zip(indices, batch))):
                        if pool.cancelled():
                            cancelled = True
                            break
                        record(index, projected)
            except InterruptedError:
                if not pool.cancelled():
                    raise
                cancelled = True
            cancelled = cancelled or pool.cancelled()
            # Checkpoints are written at most every CHECKPOINT_INTERVAL_S, on cancellation and at the end.
            save = state_checkpoint is not None and (
                cancelled or time.monotonic() - last_checkpoint[0] >= CHECKPOINT_INTERVAL_S)
            if device_sums is not None and (device_sums.pending or (save and device_sums.bin_pending)):
                try:
                    flush_device(everything=save)
                except RuntimeError as exc:
                    cpu_fallback(exc)
            if save:
                save_checkpoint()
            emit("baseline", incomplete=True)
            if cancelled:
                break
        if device_sums is not None and (device_sums.pending or device_sums.bin_pending):
            try:
                flush_device()
            except RuntimeError as exc:
                cpu_fallback(exc)
        if state_checkpoint is not None and dirty[0]:
            save_checkpoint()
        if not cancelled and not pool.cancelled():
            n_rejected += n - (n_used + n_rejected)

    cancelled = cancelled or bool(should_cancel is not None and should_cancel())
    image = _normalise_stack(accum, weight)
    fourier_detail = None
    if n_bins and n_used:
        image, fourier_detail = fourier_weights.apply(bin_accum, bin_weight, config.fourier_power, config.drizzle)
    if moon_stack is not None:
        image = moon_stack.composite(image)
        snapshot_provenance['moons']['moons'] = moon_stack.provenance()
    cov = weight
    provenance = {
        **snapshot_provenance,
        "device_report": report.__dict__,
        "color_mode": color,
        "baseline_operator_version": C.BASELINE_OPERATOR_VERSION,
        "source": meta.as_dict(),
        "n_captured": n,
        "reference_index": reference_index,
        "config": config.to_dict(),
        "calibration_mode": (calibration.mode if calibration else "approximate-noise"),
    }
    if n_used == 0 and not cancelled:
        raise ValueError("no usable frames remain after rejection")
    if fourier_detail is not None:
        provenance['fourier_weighting'] = fourier_detail
    provenance["stack_quality"] = _stack_quality(source, calibration, config, frame_quality,
                                                 reference_selection, local_selection, fourier_detail is not None)
    result = ReconstructionResult(
        image=image,
        coverage=cov,
        validity=cov > 0,
        units=units,
        channel_order=channel_order,
        backend=backend.name,
        precision=backend.precision,
        stage="final" if not cancelled else "baseline",
        incomplete=cancelled or n_used == 0,
        n_used=n_used,
        n_rejected=n_rejected,
        provenance=provenance,
        warnings=warnings,
    )
    complete_bayer_rgb(result)
    result.provenance['centring'] = centring.report(result.image, cov)
    if grid is not None:
        grid.report_gaps(result)
    emit(result.stage, incomplete=result.incomplete)
    return result


GROUP_FRAMES = 8  # Most frames matched, resampled and accumulated together on CUDA.
GROUP_BUDGET_BYTES = 1 << 30


# Host sums below this many values per frame are added on the calling thread.
PARALLEL_ADD_VALUES = 1 << 22
ADD_SUBBAND_BYTES = 1 << 18
_ADD_POOL = {}


def _shutdown_add_pools():
    for pool in list(_ADD_POOL.values()):
        pool.shutdown(wait=False)
    _ADD_POOL.clear()


atexit.register(_shutdown_add_pools)


def _add_products(terms, threads):
    """``target += scale * value`` for each (target, scale, value), in place. ``scale`` is a
    scalar or an (h, w) map (broadcast over colour channels).

    Large frames (a 16-megapixel lunar surface with 16 rank bins adds about 1.6e9 products
    per frame) are split into bands of rows across up to ``threads`` threads (NumPy releases
    the GIL), each multiplying into a small scratch band, not a full-frame temporary.
    Every element's arithmetic is the same as ``target += scale * value``.
    """
    if not terms:
        return
    rows = terms[0][0].shape[0]
    size = terms[0][0].size

    def factor(scale, value, rows):
        # A scalar or a per-pixel (h, w) map, against (h, w[, C]) values.
        if np.ndim(scale):
            part = scale[rows]
        else:
            return scale
        return part[..., None] if value.ndim == 3 and part.ndim == 2 else part
    workers = max(1, min(int(threads), rows, size // PARALLEL_ADD_VALUES))
    if workers == 1:
        everything = slice(None)
        for target, scale, value in terms:
            target += factor(scale, value, everything) * value
        return
    from concurrent.futures import ThreadPoolExecutor
    pool = _ADD_POOL.get(workers)
    if pool is None:
        pool = _ADD_POOL[workers] = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='planetrecon-add')
    bounds = np.linspace(0, rows, workers + 1).astype(int)

    # Cache-sized sub-bands: a frame's values (shared by all its terms) are read from memory once.
    step = max(1, ADD_SUBBAND_BYTES // max(1, terms[0][0][:1].nbytes))

    def band(lo, hi):
        for top in range(lo, hi, step):
            rows = slice(top, min(hi, top + step))
            for target, scale, value in terms:
                target[rows] += np.multiply(factor(scale, value, rows), value[rows])
    list(pool.map(lambda k: band(bounds[k], bounds[k + 1]), range(workers)))


def _device_sums_fit(shape, channels, n_bins, memory_report):
    """Whether alignment points' resident CUDA sums (ordinary plus every rank bin, float64) fit
    in half of the free device memory, or of the CUDA allocation budget; a report either way."""
    import gc
    import torch
    gc.collect()  # An earlier stack's closures are cycles that still hold its sums.
    h, w = shape
    needed = (n_bins + 1) * h * w * 2 * channels * 8
    room = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    limit = (memory_report or {}).get('effective_bytes')
    if limit:
        room = min(room, int(limit) - torch.cuda.memory_allocated())
    fits = needed <= room // 2
    gib = lambda value: f'{value / 2**30:.1f} GiB'
    reason = (None if fits else
              f'host sums: the resident sums ({gib(needed)} for {n_bins} rank-bin slots) exceed half of the '
              f'{gib(room)} available on the device; registration stays on CUDA')
    return {'fits': fits, 'bytes': needed, 'available_bytes': int(room), 'reason': reason}


def _group_frames(pixels, contribution_channels, memory_report):
    """Frames per CUDA group: their working set (raw frame, registration plane, proxy, fields,
    contributions and resampling terms) within GROUP_BUDGET_BYTES, or an eighth of a CUDA
    allocation budget."""
    per_frame = pixels * (8 + 8 + 12 + 16 + 8 * contribution_channels + 32)
    budget = GROUP_BUDGET_BYTES
    limit = (memory_report or {}).get('effective_bytes')
    if limit:
        budget = min(budget, int(limit) // 8)
    return int(max(1, min(GROUP_FRAMES, budget // per_frame)))


def _stack_quality(source, calibration, config, frame_quality, screened_selection, local_selection, fourier=False):
    """Frames, weighting, effective frame count and estimated SNR of a finished stack."""
    from planetrecon.pipeline.stack_quality import single_frame_snr, summarise
    if frame_quality is None:
        return {'unavailable': 'resumed from a checkpoint that predates per-frame quality records'}
    screened = None
    if screened_selection is not None:
        screened = np.where(screened_selection.accepted, screened_selection.measurements[:, 0], np.nan)
    used = np.flatnonzero(np.isfinite(frame_quality))
    return summarise(frame_quality, screened=screened, local_selection=local_selection,
                     frame_snr=single_frame_snr(source, calibration, used),
                     fourier_power=config.fourier_power if fourier else None)


def _normalise_stack(accum: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return np.divide(accum, weight, out=np.zeros_like(accum), where=weight > 0)
