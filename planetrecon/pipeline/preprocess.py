"""Streaming capture screening before any reconstruction samples are accumulated.

The noise-robust squared-Laplacian is an adaptation of Kraaikamp's published
AutoStakkert estimator family, not a claim of bitwise AutoStakkert equivalence.
See docs/preprocessing.md for the exact reproducible algorithm and limitations.
"""
from dataclasses import dataclass, replace
from contextlib import contextmanager
from functools import partial

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, label, laplace, median_filter

from planetrecon.calibration import apply_calibration
from planetrecon.detector import is_bayer


def measurement_plane(frame, color):
    """2x2 area means suppress noise and remove the Bayer colour lattice.

    Each Bayer cell contains R, G, G, B, giving the same luminance weights as
    RGB (1/4, 1/2, 1/4), without interpolating detector samples for stacking.
    """
    plane = np.asarray(frame, dtype=np.float64)
    if plane.ndim == 3:
        plane = .25 * plane[..., 0] + .5 * plane[..., 1] + .25 * plane[..., 2]
    h, w = plane.shape
    if min(h, w) >= 10 or is_bayer(color):
        return plane[:h//2*2, :w//2*2].reshape(h//2, 2, w//2, 2).mean(axis=(1, 3)), 2
    return plane, 1


# Columns of FrameSelection.measurements: the Laplacian quality, apparent
# silhouette, and the disc brightness, sky and pixel noise line (variance =
# slope * brightness + offset) that transparency compensation needs. Caches
# from before the last four have four columns.
MEASUREMENTS = ('quality', 'width_px', 'height_px', 'angle_rad', 'disc_level', 'sky_level', 'noise_slope', 'noise_offset')
N_MEASUREMENTS = len(MEASUREMENTS)
# Immerkaer's (1996) noise operator: blind to planes and to separable quadratics,
# so a smooth disc leaves little signal; white noise of variance s^2 gives 36 s^2.
# Noise correlated between pixels (some colour cameras and resampled captures)
# is underestimated; see docs/preprocessing.md for how one such capture fared.
NOISE_OPERATOR = np.outer([1., -2., 1.], [1., -2., 1.])


def _laplacian_noise_gain():
    """Squared-Laplacian energy of the quality filter per unit white-noise variance."""
    delta = np.zeros((41, 41))
    delta[20, 20] = 1.
    return float(np.sum(laplace(gaussian_filter(delta, 1.0, mode='constant'), mode='constant') ** 2))


LAPLACIAN_NOISE_GAIN = _laplacian_noise_gain()


def noise_residual(plane):
    p = np.pad(np.asarray(plane, dtype=np.float64), 1, mode='edge')
    h = p[:, :-2] - 2. * p[:, 1:-1] + p[:, 2:]
    return h[:-2, :] - 2. * h[1:-1, :] + h[2:, :]


def measure_frame(frame, color, surface=False):
    """Return the measurements named by MEASUREMENTS, and a status.

    The largest connected illuminated silhouette excludes detached moons and
    hot pixels. Principal axes follow rings/phase/roll; these are apparent
    dimensions, not an inferred physical equator or circular globe diameter.
    With ``surface`` the target fills the frame (``measure_surface``).
    """
    plane, scale = measurement_plane(frame, color)
    smooth = gaussian_filter(plane, 1.0, mode='nearest')
    return measure_filtered(smooth, scale, residual=noise_residual(plane), surface=surface)


def measure_surface(smooth, scale, laplacian=None, residual=None):
    """Measurements for a surface that fills the frame (e.g. the Moon at high resolution).

    There is no silhouette: a limb-finding threshold reaches the frame edge and every
    frame would be a clipped target. Quality is the squared Laplacian over the whole
    frame inside a one-pixel border; width and height are the frame's own (so no shape
    outliers); there is no sky, so brightness is the mean level above zero and the
    noise line is the frame's mean noise variance with no brightness slope.
    """
    missing = (np.nan,) * N_MEASUREMENTS
    support = np.ones(smooth.shape, dtype=bool)
    support[[0, -1], :] = False
    support[:, [0, -1]] = False
    values = smooth[support]
    if not values.size or float(np.ptp(values)) <= np.finfo(float).eps * max(float(np.abs(values).max()), 1.):
        return (*missing, 'no_target')
    if laplacian is None:
        laplacian = laplace(smooth, mode='nearest')
    quality = float(np.mean(laplacian[support] ** 2))
    level = float(np.mean(values))
    offset = float(np.mean(residual[support] ** 2)) / 36 if residual is not None else np.nan
    height, width = (np.array(smooth.shape, dtype=float) * scale)
    return quality, float(width), float(height), 0., level, 0., 0., offset, 'ok'


def measure_filtered(smooth, scale, laplacian=None, residual=None, surface=False):
    """Shared CPU silhouette decisions after CPU or CUDA filtering.

    ``residual`` is the unsmoothed plane under NOISE_OPERATOR.
    """
    if surface:
        return measure_surface(smooth, scale, laplacian, residual)
    missing = (np.nan,) * N_MEASUREMENTS
    border = np.concatenate((smooth[0], smooth[-1], smooth[1:-1, 0], smooth[1:-1, -1]))
    sky = float(np.median(border))
    noise = 1.4826 * float(np.median(np.abs(border - sky)))
    peak = float(smooth.max())
    contrast = peak - sky
    if contrast <= max(6 * noise, np.finfo(float).eps * max(abs(peak), 1)):
        return (*missing, 'no_target')
    labels, count = label(smooth > sky + max(.15 * contrast, 6 * noise))
    sizes = np.bincount(labels.ravel(), minlength=count+1)
    sizes[0] = 0
    mask = labels == int(sizes.argmax())
    if sizes.max() < 9:
        return (*missing, 'no_target')
    yy, xx = np.nonzero(mask)
    h, w = smooth.shape
    y0, y1 = int(yy.min()), int(yy.max()) + 1
    x0, x1 = int(xx.min()), int(xx.max()) + 1
    if x0 == 0 or y0 == 0 or x1 == w or y1 == h:
        return (*missing, 'clipped_target')
    dx = xx - xx.mean()
    dy = yy - yy.mean()
    inv_n = 1. / len(xx)
    cxx = float(dx @ dx) * inv_n
    cxy = float(dx @ dy) * inv_n
    cyy = float(dy @ dy) * inv_n
    # The major apparent axis becomes horizontal, including a ring system or
    # the long axis of a crescent. Do not force width == height.
    if cxy == 0. and cxx == cyy:
        c, s = 0., 1.
    else:
        theta = 0.5 * np.arctan2(2. * cxy, cxx - cyy)
        c, s = float(np.cos(theta)), float(np.sin(theta))
    angle = float(np.arctan2(s, c) % np.pi)
    p_major = dx * c + dy * s
    p_minor = -dx * s + dy * c
    # Pixel squares have a projected extent, too; include it at both limbs.
    pad = abs(c) + abs(s)
    width = (float(p_major.max() - p_major.min()) + pad) * scale
    height = (float(p_minor.max() - p_minor.min()) + pad) * scale
    ry0, ry1 = max(0, y0 - 7), min(h, y1 + 7)
    rx0, rx1 = max(0, x0 - 7), min(w, x1 + 7)
    sub_mask = mask[ry0:ry1, rx0:rx1]
    sub_dil2 = binary_dilation(sub_mask, iterations=2)
    sub_support = sub_dil2.copy()
    if ry0 == 0:
        sub_support[0, :] = False
    if ry1 == h:
        sub_support[-1, :] = False
    if rx0 == 0:
        sub_support[:, 0] = False
    if rx1 == w:
        sub_support[:, -1] = False
    if laplacian is None:
        ly0, ly1 = max(0, ry0 - 1), min(h, ry1 + 1)
        lx0, lx1 = max(0, rx0 - 1), min(w, rx1 + 1)
        sub_lap = laplace(smooth[ly0:ly1, lx0:lx1], mode='nearest')[ry0 - ly0:ry1 - ly0, rx0 - lx0:rx1 - lx0]
    else:
        sub_lap = laplacian[ry0:ry1, rx0:rx1]
    quality = float(np.mean(sub_lap[sub_support] ** 2))
    level = float(np.mean(smooth[ry0:ry1, rx0:rx1][sub_support]))
    slope, offset = (_noise_line(smooth, residual, sub_mask, sub_dil2, ry0, ry1, rx0, rx1)
                     if residual is not None else (np.nan, np.nan))
    return quality, float(width), float(height), angle, level, sky, slope, offset, 'ok'


def _noise_line(smooth, residual, sub_mask, sub_dil2, ry0, ry1, rx0, rx1):
    """Pixel noise variance as slope * brightness + offset (photon plus read noise).

    Mean squares (not medians), so 8-bit quantisation counts as the noise it
    is. Measured inside the disc clear of the limb, which the operator sees,
    and on the sky clear of the halo.
    """
    inner = binary_erosion(sub_mask, iterations=3)
    if inner.sum() < 9:
        inner = sub_mask
    sub_res = residual[ry0:ry1, rx0:rx1]
    sub_sm = smooth[ry0:ry1, rx0:rx1]
    v_in, l_in = float(np.mean(sub_res[inner] ** 2)) / 36, float(np.mean(sub_sm[inner]))
    sub_dil6 = binary_dilation(sub_dil2, iterations=4)
    outer = np.ones(smooth.shape, dtype=bool)
    outer[ry0:ry1, rx0:rx1] = ~sub_dil6
    outer[[0, -1], :] = outer[:, [0, -1]] = False
    if outer.sum() < 9:
        return 0., v_in
    v_out, l_out = float(np.mean(residual[outer] ** 2)) / 36, float(np.mean(smooth[outer]))
    if l_in - l_out <= 0:
        return 0., v_in
    slope = max((v_in - v_out) / (l_in - l_out), 0.)
    return slope, v_in - slope * l_in


# Size bounds are the population mean ± 2σ of the frames within SIZE_GATE robust σ
# (1.4826 MAD) of the median: a run of partly occulted or clipped frames (thousands,
# at a capture's end) must not widen the bounds until those frames pass. Clean
# captures keep their bounds: the gate excludes only gross outliers.
SIZE_GATE = 6.
SIZE_BOUNDS = 'population 2σ of frames within 6 robust σ (1.4826 MAD) of the median v1'
_MAD_SCALE = 1.4826


def sigma_selection(measurements, valid):
    """One simultaneous population-2σ decision; equality is retained.

    Quality is cut once, below the mean − 2σ of all valid frames. Width and height
    are cut on both sides, with the mean and σ of the frames within SIZE_GATE
    robust σ of the median (all frames when over half measure identically).
    """
    measurements = np.asarray(measurements, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(measurements[:, :3]).all(axis=1)
    rejected = np.zeros((len(valid), 3), dtype=bool)
    stats = {}
    for column, name in enumerate(('quality', 'width_px', 'height_px')):
        values = measurements[valid, column]
        if not len(values):
            stats[name] = None
            continue
        gate = None
        if column:
            median = float(np.median(values))
            robust = _MAD_SCALE * float(np.median(np.abs(values - median)))
            if robust > 0:
                inside = np.abs(values - median) <= SIZE_GATE * robust
                gate = {'median': median, 'robust_std': robust, 'gate_sigma': SIZE_GATE,
                        'n_outside_gate': int((~inside).sum())}
                values = values[inside]
        mean, std = float(values.mean()), float(values.std(ddof=0))
        low, high = mean - 2 * std, mean + 2 * std
        # Identical measurements must survive tiny floating-point roundoff.
        tolerance = 32 * np.finfo(float).eps * max(abs(mean), 1)
        rejected[:, column] = valid & (measurements[:, column] < low - tolerance)
        if column:
            rejected[:, column] |= valid & (measurements[:, column] > high + tolerance)
        stats[name] = {'mean': mean, 'std': std, 'lower': low, 'upper': high if column else None}
        if gate is not None:
            stats[name].update(gate)
    return valid & ~rejected.any(axis=1), rejected, stats


_TARGET_REASONS = ('invalid', 'saturated', 'no_target', 'clipped_target')
_SCREEN_REASONS = ('low_quality', 'width_outlier', 'height_outlier')


def rescreen(selection):
    """The cached measurements screened again with the current bounds (no frame is reread).

    Validity and target decisions (invalid, saturated, no or clipped target) are kept.
    """
    reasons = dict(selection.summary['rejected_indices_by_reason'])
    valid = np.isfinite(selection.measurements[:, :3]).all(axis=1)
    for name in _TARGET_REASONS:
        valid[np.asarray(reasons.get(name, []), dtype=int)] = False
    accepted, cuts, stats = sigma_selection(selection.measurements, valid)
    reasons.update({name: np.flatnonzero(cuts[:, i]).tolist() for i, name in enumerate(_SCREEN_REASONS)})
    summary = {**selection.summary, 'statistics': stats, 'rejected_indices_by_reason': reasons,
               'size_bounds': SIZE_BOUNDS, 'n_accepted': int(accepted.sum()),
               'n_rejected': int(selection.summary['n_measured'] - accepted.sum())}
    return replace(selection, accepted=accepted, summary=summary)


@dataclass
class FrameSelection:
    accepted: np.ndarray
    measurements: np.ndarray
    summary: dict
    cancelled: bool = False
    identity: dict | None = None
    digest: str | None = None
    # Optional parallel verification for caches made with the legacy checksum.
    # Excluded from selection/checkpoint identity to preserve existing results.
    validation_identity: dict | None = None

    @property
    def best_reference_index(self) -> int | None:
        """Sharpest retained observation; equal scores choose the earliest."""
        indices = np.flatnonzero(self.accepted & np.isfinite(self.measurements[:, 0]))
        return int(indices[np.argmax(self.measurements[indices, 0])]) if indices.size else None


def _measure_observation(raw, *, color, bit_depth, reject_saturated, calibration, surface=False):
    from planetrecon.pipeline.baseline import _saturated
    values, status = (np.nan,)*N_MEASUREMENTS, 'invalid'
    if raw.dtype.kind in 'ui' or np.isfinite(raw).all():
        if reject_saturated and _saturated(raw, bit_depth):
            status = 'saturated'
        else:
            calibrated, info = apply_calibration(raw, calibration)
            if (calibration is None and raw.dtype.kind in 'ui') or np.isfinite(calibrated).all():
                if reject_saturated and info['saturated']:
                    status = 'saturated'
                else:
                    *values, status = measure_frame(calibrated, color, surface)
                    if status == 'ok' and not np.isfinite(values).all():
                        status = 'invalid'
    return values, status


@contextmanager
def _measurement_pool(source, config):
    # Honour the requested concurrency without a separate screening cap.
    # The batch bounds active frames; preprocess_source applies the configured
    # process memory ceiling to the whole job, including measurement scratch.
    workers = max(1, min(config.threads, config.batch_frames, source.n_frames()))
    if workers > 1:
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:
            pass  # Optional runtime: keep serial execution without nested-pool control.
        else:
            from concurrent.futures import ThreadPoolExecutor
            with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
                yield pool
            return
    yield None


@contextmanager
def _screening_backend(source, config, calibration):
    """Optional CUDA filtering, with the same allocator policy as stacking."""
    from contextlib import ExitStack
    accelerator = None
    report = {'backend': 'cpu', 'reason': 'explicit_cpu', 'precision': 'float64'}
    with ExitStack() as resources:
        if config.device != 'cpu':
            try:
                from planetrecon.backends.memory import cuda_allocation_limit
                budget = resources.enter_context(cuda_allocation_limit(config.max_vram_bytes))
                if budget['error']:
                    raise RuntimeError(budget['error'])
                from planetrecon.backends.base import probe_torch_cuda
                probe = probe_torch_cuda()
                if probe.selected != 'gpu':
                    raise RuntimeError(probe.reason)
                from planetrecon.backends.screening import CUDAScreening
                accelerator = CUDAScreening(source.frame_shape(), source.color_mode(), calibration)
                report.update(backend='cuda', reason='Batched CUDA filtering; CPU silhouette measurements')
            except Exception as exc:
                report.update(reason=f'CUDA preprocessing unavailable; using CPU: {type(exc).__name__}: {exc}')
        try:
            yield accelerator, report
        finally:
            if accelerator is not None:
                accelerator.close()


def _measurement_batches(source, config, calibration, accelerator, execution, should_cancel, on_device,
                         hasher=None):
    """Keep source I/O on the owner; prefetch only one CUDA batch. ``hasher`` (a capture_hash
    FrameHasher) receives every frame as it is read, before anything measures it."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    bit_depth = None
    pending = None

    def resolve(entry):
        nonlocal accelerator
        indices, batch, measure, future, cuda_measure = entry
        if future is not None:
            try:
                items = future.result()
            except RuntimeError as exc:
                accelerator.close()
                accelerator = None
                execution.update(backend='cpu', reason=f'CUDA preprocessing failed; using CPU: {exc}')
                if on_device:
                    on_device(dict(execution))
            else:
                return indices, items, cuda_measure, True
        return indices, batch, measure, False

    context = (ThreadPoolExecutor(max_workers=1, thread_name_prefix='planetrecon-screen-cuda')
               if accelerator is not None else nullcontext(None))
    with context as gpu_pool:
        for indices, batch in source.iter_batches(config.batch_frames, should_cancel=should_cancel):
            if should_cancel is not None and should_cancel():
                return
            if hasher is not None:
                for frame in batch:
                    hasher.add(frame)
            if config.reject_saturated and bit_depth is None and any(
                    raw.dtype.kind in 'ui' or np.isfinite(raw).all() for raw in batch):
                bit_depth = source.metadata().bit_depth
            measure = partial(_measure_observation, color=source.color_mode(), bit_depth=bit_depth,
                              reject_saturated=config.reject_saturated, calibration=calibration,
                              surface=config.surface_target)
            if gpu_pool is None:
                yield indices, batch, measure, False
                continue
            # Resolve before launching another batch, so a failing accelerator
            # is never reused. CPU measurement of the previous batch overlaps
            # the next GPU job; no source handle is accessed by that job.
            previous = resolve(pending) if pending is not None else None
            future = (gpu_pool.submit(accelerator.prepare, batch, bit_depth,
                                      config.reject_saturated, should_cancel)
                      if accelerator is not None else None)
            pending = (indices, batch, measure, future,
                       None if accelerator is None else
                       partial(accelerator.measure, surface=True) if config.surface_target else accelerator.measure)
            if previous is not None:
                yield previous
        if pending is not None and not (should_cancel and should_cancel()):
            yield resolve(pending)


def screen_source(source, config, calibration=None, *, should_cancel=None, on_progress=None, on_device=None,
                  hasher=None):
    """Read serial bounded batches; measure independent frames in a bounded pool.

    ``hasher`` hashes the frames in the same read, so preprocessing reads the capture once.
    """

    n = source.n_frames()
    metrics = np.full((n, N_MEASUREMENTS), np.nan)
    statuses = np.full(n, 'unmeasured', dtype='<U20')
    processed = 0
    stopped = False
    cuda_frames = 0
    with _measurement_pool(source, config) as pool, _screening_backend(source, config, calibration) as (accelerator, execution):
        if on_device:
            on_device(dict(execution))
        batches = _measurement_batches(source, config, calibration, accelerator, execution, should_cancel, on_device,
                                       hasher)
        try:
            for indices, items, measure, used_cuda in batches:
                if should_cancel is not None and should_cancel():
                    stopped = True
                    break
                results = pool.map(measure, items) if pool is not None else map(measure, items)
                try:
                    for index in indices:
                        if should_cancel is not None and should_cancel():
                            stopped = True
                            break
                        values, status = next(results)
                        metrics[index], statuses[index] = values, status
                        processed += 1
                        cuda_frames += int(used_cuda)
                finally:
                    if pool is not None:
                        results.close()  # Cancel queued work on cancellation or an exception.
                if on_progress is not None:
                    on_progress(processed, n)
                if stopped:
                    break
        except InterruptedError:
            stopped = True
        finally:
            batches.close()  # Join the pending GPU job before releasing its tables/budget.
    stopped = stopped or processed < n or bool(should_cancel and should_cancel())
    accepted, cuts, stats = sigma_selection(metrics, statuses == 'ok')
    reasons = {name: np.flatnonzero(statuses == name).tolist()
               for name in ('invalid', 'saturated', 'no_target', 'clipped_target')}
    reasons.update({name: np.flatnonzero(cuts[:, i]).tolist()
                    for i, name in enumerate(('low_quality', 'width_outlier', 'height_outlier'))})
    summary = {
        'method': 'Kraaikamp-style noise-robust squared Laplacian adaptation v1',
        'noise_filter': '2x2 area bin then Gaussian sigma=1 binned pixel',
        'size_method': ('surface fills the frame: whole-frame quality, no silhouette' if config.surface_target
                        else '15% contrast largest silhouette; principal-axis projected extents'),
        'sigma': 2.0, 'std_ddof': 0, 'size_bounds': SIZE_BOUNDS, 'statistics': stats,
        'n_measured': processed, 'n_total': n, 'n_accepted': int(accepted.sum()),
        'n_rejected': int(processed - accepted.sum()), 'complete': not stopped,
        'rejected_indices_by_reason': reasons,
        'axis_note': 'Apparent major/minor axes; phase and rings included, physical equator not inferred.',
        'execution': {**execution, 'cuda_frames': cuda_frames},
    }
    return FrameSelection(accepted, metrics, summary, stopped)


# Compensation restores frames down to this brightness relative to the capture
# median. Below it noise dominates the score, so a small noise-model error
# would rank a frame through thick cloud as sharp; such frames still rank down.
MIN_COMPENSATED_BRIGHTNESS = .5


def _noise_model(slopes, offsets):
    """The capture's noise line: medians of the frames' lines.

    Each frame spans sky to disc, so the line is determined however little the
    transparency varies; medians keep odd frames, and texture that leaks into
    the noise operator in the sharpest frames, from steering it.
    """
    return float(np.median(slopes)), float(np.median(offsets))


def transparency_compensated(selection):
    """Selection ranked by sharpness alone when sky transparency varies.

    Quality becomes the disc's Laplacian energy less its expected noise energy,
    divided by the squared disc brightness above the sky relative to the
    capture's median (floored at MIN_COMPENSATED_BRIGHTNESS): a sharp frame
    through thin cloud keeps its rank. Screening is decided again on the
    compensated scores; the cached measurements are not changed. Requires the
    brightness and noise columns.
    """
    m = selection.measurements
    if m.shape[1] < N_MEASUREMENTS:
        raise ValueError('transparency compensation needs brightness and noise measurements; run Preprocess again')
    valid = np.isfinite(m).all(axis=1)
    level, sky = m[:, 4], m[:, 5]
    contrast = level - sky
    valid &= contrast > 0
    slope, intercept = _noise_model(m[valid, 6], m[valid, 7]) if valid.any() else (0., 0.)
    expected = LAPLACIAN_NOISE_GAIN * np.maximum(slope * level + intercept, 0.)
    reference = float(np.median(contrast[valid])) if valid.any() else 1.
    measurements = m.copy()
    with np.errstate(invalid='ignore', divide='ignore'):
        signal = np.maximum(m[:, 0] - expected, 1e-6 * m[:, 0])
        brightness = np.maximum(contrast / reference, MIN_COMPENSATED_BRIGHTNESS)
        measurements[:, 0] = np.where(valid, signal / brightness ** 2, np.nan)
    accepted, cuts, stats = sigma_selection(measurements, valid)
    reasons = dict(selection.summary['rejected_indices_by_reason'])
    reasons.update({name: np.flatnonzero(cuts[:, i]).tolist()
                    for i, name in enumerate(('low_quality', 'width_outlier', 'height_outlier'))})
    # Frames the screen measured but compensation cannot (no brightness above the sky).
    reasons['invalid'] = sorted(set(reasons['invalid']) | set(
        np.flatnonzero(np.isfinite(m[:, :3]).all(axis=1) & ~valid).tolist()))
    relative = contrast[valid] / reference
    summary = {**selection.summary, 'statistics': stats, 'rejected_indices_by_reason': reasons,
               'n_accepted': int(accepted.sum()),
               'n_rejected': int(selection.summary['n_measured'] - accepted.sum()),
               'transparency_compensation': {
                   'method': 'squared-Laplacian quality less expected noise energy, per squared disc '
                             'brightness above sky, at the median disc brightness',
                   'minimum_compensated_brightness': MIN_COMPENSATED_BRIGHTNESS,
                   'noise_model': {'slope': slope, 'intercept': intercept,
                                   'laplacian_noise_gain': LAPLACIAN_NOISE_GAIN},
                   'median_disc_brightness': reference,
                   'relative_brightness_percentiles': (
                       {str(q): float(np.percentile(relative, q)) for q in (1, 5, 50, 95, 99)}
                       if relative.size else None)}}
    return replace(selection, accepted=accepted, measurements=measurements, summary=summary)


def relative_brightness(selection):
    """Disc brightness above the sky relative to the capture median, or None without it."""
    m = selection.measurements
    if m.shape[1] < N_MEASUREMENTS:
        return None
    contrast = m[:, 4] - m[:, 5]
    valid = np.isfinite(contrast) & (contrast > 0)
    if not valid.any():
        return None
    return np.where(valid, contrast / np.median(contrast[valid]), np.nan)


TRANSPARENCY_WINDOW = 151


def transparency_gain(selection):
    """Per-frame transparency (running median of relative_brightness over TRANSPARENCY_WINDOW
    measured frames: seeing moves single levels a few percent, haze over seconds) and the
    median sky, or None without measurements."""
    brightness = None if selection is None else relative_brightness(selection)
    if brightness is None:
        return None
    measured = np.flatnonzero(range_frames(selection) & np.isfinite(brightness))
    if not measured.size:
        return None
    level = median_filter(brightness[measured], TRANSPARENCY_WINDOW, mode='nearest')
    return (np.interp(np.arange(len(brightness)), measured, level),
            float(np.median(selection.measurements[measured, 5])))


def range_frames(selection):
    """Frames whose scores span the quality range: finite and screened out, if at
    all, only for low quality.

    Shape, target and validity rejections measure something other than the
    target; a speck of noise scored as the target can exceed every real frame.
    """
    mask = np.isfinite(selection.measurements[:, 0])
    for reason, indices in selection.summary.get('rejected_indices_by_reason', {}).items():
        if reason != 'low_quality':
            mask[np.asarray(indices, dtype=int)] = False
    return mask


def quality_range(selection):
    """Worst/best quality of the capture's target measurements, before quality screening."""
    scores = selection.measurements[range_frames(selection), 0]
    return (float(scores.min()), float(scores.max())) if scores.size else (None, None)


def quality_range_counts(selection):
    low, high = quality_range(selection)
    scores = np.sort(selection.measurements[selection.accepted, 0])
    if low is None or high == low:
        counts = [len(scores)] * 100
    else:
        cutoffs = low + (high-low)*(1-np.arange(1, 101)/100.)
        counts = (len(scores)-np.searchsorted(scores, cutoffs, side='right')).tolist()
        counts[-1] = len(scores)  # 100% retains all screened frames, including the minimum.
    return {'minimum': low, 'maximum': high, 'retained_counts': counts,
            'range_scope': 'accepted and low-quality frames; shape, target and validity rejections excluded; screening still applies'}


def best_frame_mask(selection, percent, mode='frame_count'):
    """Rank screened frames without overwriting cached measurements or decisions.

    Count mode rounds up and breaks ties by frame index. Quality-range mode keeps
    scores strictly above low + (high-low)*(1-percent/100), then applies screening.
    A flat quality range and 100% retain all screened frames.
    """
    if type(percent) is not int or not 1 <= percent <= 100:
        raise ValueError('stack_percent must be an integer from 1 to 100')
    if mode not in ('frame_count', 'quality_range'):
        raise ValueError('unknown frame_selection_mode')
    indices = np.flatnonzero(selection.accepted)
    scores = selection.measurements[indices, 0]
    if not np.isfinite(scores).all():
        raise ValueError('retained preprocessing quality scores must be finite')
    if mode == 'quality_range':
        low, high = quality_range(selection)
        if low is None or low == high or percent == 100:
            return selection.accepted.copy()
        cutoff = low + (high-low)*(1-percent/100.)
        return selection.accepted & (selection.measurements[:, 0] > cutoff)
    count = (len(indices) * percent + 99) // 100
    order = np.argsort(-scores, kind='stable')
    mask = np.zeros_like(selection.accepted)
    mask[indices[order[:count]]] = True
    return mask
