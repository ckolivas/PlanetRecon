"""Geometry-aware baseline: field and/or rigid globe accumulation with coverage."""

from __future__ import annotations

import sys
import time
from contextlib import nullcontext
from typing import Callable
from dataclasses import replace

import numpy as np

from planetrecon import constants as C
from planetrecon.backends.base import select_backend
from planetrecon.calibration import Calibration, apply_calibration
from planetrecon.detector import PreparedBilinearDemosaic, cfa_labels, channel_mask, is_bayer
from planetrecon.geometry.coords import detector_xy_grids
from planetrecon.geometry.fit import estimate_field_angle, fit_globe_disc, sequence_degeneracy
from planetrecon.geometry.model import (SceneModel, FieldOnlyModel, OblateGlobeModel, select_scene_model,
                                       render_observed, deposition_model)
from planetrecon.geometry.pose import FramePose, build_frame_poses, globe_for_config, source_times_s, unwrap_angles
from planetrecon.geometry.rings import RingParams
from planetrecon.geometry.saturn import LAYER_GLOBE, LAYER_FAR_RING, LAYER_NEAR_RING, MoonTrack, SaturnSceneModel, fit_saturn_geometry
from planetrecon.geometry.warp import bilinear_push
from planetrecon.geometry.limb import PLACEMENT_POLICY, placement_share
from planetrecon.io.source import FrameSource
from planetrecon.rank import laplacian_score
from planetrecon.reconstruction import ReconstructionConfig
from planetrecon.result import DeferredResult, ReconstructionResult
from planetrecon.pipeline.baseline import (CHECKPOINT_INTERVAL_S, SetupProgress, _alignment_plane, _normalise_stack,
                                          _saturated)
from planetrecon.pipeline.provenance import capture_provenance
from planetrecon.pipeline.colour import complete_bayer_rgb
from planetrecon.pipeline.align import phase_correlation_shift, prepare_reference_spectrum


# Frames per device group: drift, alignment points and accumulation share kernel launches.
FRAME_GROUP = 8


class _UnresolvedMotion(ValueError):
    """A geometry or tracking estimate cannot yet authorize accumulation."""


PreviewFn = Callable[[ReconstructionResult, dict], None]
CancelFn = Callable[[], bool]


def _warn_exposure(
    config: ReconstructionConfig, radius: float,
    field_rate: float, surface_rate: float, ring_radius: float | None = None,
) -> list[str]:
    warnings: list[str] = []
    speed = 0.0
    if config.geometry_mode in ("field", "combined", "saturn"):
        speed += abs(field_rate) * max(radius, ring_radius or radius)
    if config.geometry_mode in ("surface", "combined", "saturn"):
        speed += abs(surface_rate) * radius
    if config.geometry_mode == "saturn" and config.moon_x is not None:
        speed = max(speed, float(np.hypot(config.moon_vx_px_s, config.moon_vy_px_s)))
    motion = speed * float(config.exposure_s)
    if motion > C.GEOMETRY_EXPOSURE_MOTION_PX and config.freeze_mid_exposure:
        warnings.append(
            "exposure_geometry_frozen: "
            f"limb motion {motion:.3f}px during exposure exceeds {C.GEOMETRY_EXPOSURE_MOTION_PX}"
        )
    return warnings


def prepare_geometry(
    source: FrameSource,
    config: ReconstructionConfig,
    planes: list[np.ndarray] | None = None,
    *,
    sample_indices: list[int] | None = None,
    reference_index: int | None = None,
    viewing_record: dict | None = None,
) -> tuple[list[FramePose], SceneModel, dict, list[str]]:
    from dataclasses import replace
    from planetrecon.geometry.pose import capture_exposure
    from planetrecon.geometry.viewing import resolve_viewing
    config, resolved_view = resolve_viewing(source, config)
    viewing_record = viewing_record or resolved_view
    config.require_saturn_geometry()
    config = replace(config, exposure_s=capture_exposure(source, config.exposure_s)['value_s'])
    reference_index = config.reference_index if reference_index is None else reference_index
    times, time_origin = source_times_s(source, cadence_s=config.cadence_s)
    if times.size == 0:
        raise ValueError("geometry requires at least one frame")
    active_rates = []
    if config.geometry_mode in ("field", "combined", "saturn"):
        active_rates.append(config.field_rate_rad_s)
    if config.geometry_mode in ("surface", "combined", "saturn"):
        active_rates.append(config.effective_surface_rate())
    if config.geometry_mode == "saturn" and config.moon_x is not None:
        active_rates.extend([config.moon_vx_px_s, config.moon_vy_px_s])
    if time_origin == "inferred" and (
        any(rate is not None and rate != 0 for rate in active_rates)
        or config.exposure_s > 0 or config.reference_epoch_s != 0
    ):
        raise ValueError("geometry in seconds requires measured timestamps or an explicit cadence_s")
    if planes is None:
        color = source.color_mode()
        sample_indices = sorted({0, source.n_frames() // 2, source.n_frames() - 1, reference_index})
        planes = [_alignment_plane(np.asarray(source.read_raw(i), dtype=np.float64), color) for i in sample_indices]
    if sample_indices is None:
        sample_indices = list(range(len(planes)))
    if not planes or len(sample_indices) != len(planes):
        raise ValueError("geometry planes require matching sample_indices")
    indices = np.asarray(sample_indices)
    if (not np.issubdtype(indices.dtype, np.integer) or np.any(indices < 0)
            or np.any(indices >= len(times)) or np.any(np.diff(indices) <= 0)):
        raise ValueError("sample_indices must be unique increasing frame indices")
    if not all(np.all(np.isfinite(plane)) for plane in planes):
        raise ValueError("geometry sample planes must be finite")
    anchor = sample_indices.index(reference_index) if reference_index in sample_indices else 0
    saturn_fit = None
    if config.geometry_mode == "saturn":
        saturn_fit = fit_saturn_geometry(planes[anchor])
        disc = saturn_fit
        degeneracy = list(saturn_fit.get("degeneracy") or ())
    else:
        disc = fit_globe_disc(planes[anchor])
        degeneracy = list(sequence_degeneracy(planes))
    cx = config.field_center_x
    cy = config.field_center_y
    radius = config.equatorial_radius_px
    centre_origin = "user"
    if radius is None and not disc["ok"] and cx is not None and cy is not None and config.geometry_mode == "field":
        h, w = source.frame_shape()[:2]
        radius = float(np.hypot(h, w) / 2)
    if cx is None or cy is None or radius is None:
        if not disc["ok"]:
            raise ValueError("geometry requires a disc centre/radius or a fitted disc")
        cx = float(disc["cx"] if cx is None else cx)
        cy = float(disc["cy"] if cy is None else cy)
        radius = float(disc["radius"] if radius is None else radius)
        centre_origin = "inferred" if config.field_center_x is None or config.field_center_y is None else "user"
        if config.field_center_x is None or config.field_center_y is None:
            degeneracy = list(dict.fromkeys([*degeneracy, *disc["degeneracy"]]))
    field_rate = config.field_rate_rad_s
    h, w = planes[anchor].shape
    cropped_field = (config.geometry_mode == 'field'
                     and radius > min(cx-.5, w-.5-cx, cy-.5, h-.5-cy))
    field_origin = "user"
    field_resolved = field_rate is not None
    angles = None
    field_fit = None
    field_sample_shifts = None
    if field_rate is None and config.geometry_mode in ("field", "combined", "saturn"):
        field_origin = "inferred"
        if len(planes) >= 2:
            from scipy.ndimage import shift
            # Polar angles must be measured about the same planet centre.
            # Camera drift otherwise appears as rotation (even with no spin).
            # Resample these estimation proxies only; raw accumulation still
            # combines the fitted motion and translation in a single warp.
            estimates = []
            field_sample_shifts = []
            registered = []
            angle_radius = radius
            annulus = np.ones(planes[anchor].shape, dtype=bool)
            if config.geometry_mode == 'saturn':
                xp, yp = detector_xy_grids(*planes[anchor].shape)
                annulus = np.hypot(xp-cx, yp-cy) > radius + 1.
                angle_radius = config.ring_outer_radius_px
            angular_reference = np.where(annulus, planes[anchor], 0.)
            from planetrecon.geometry.model import FieldOnlyModel
            reference_pose = FramePose(0., 0., cx, cy)
            for sample, plane in enumerate(planes):
                aligned = plane
                dx = dy = 0.
                good = True
                if sample != anchor:
                    from planetrecon.geometry.fit import estimate_field_angle as fit_angle
                    angle = fit_angle(angular_reference, np.where(annulus, plane, 0.),
                                      cx, cy, angle_radius)['angle_rad']
                    # Alternate angle and displacement about the configured
                    # centre, rather than letting translation absorb rotation.
                    # Cropped texture couples translation and rotation strongly.
                    # Stop on stable detector displacement, not four rounds that
                    # can still leave several pixels of rotational motion.
                    converged = not cropped_field
                    for _ in range(64 if cropped_field else 4):
                        previous = np.array([dx, dy, angle*angle_radius])
                        predicted = (None if cropped_field else
                            render_observed(planes[anchor], FieldOnlyModel(),
                                FramePose(0., angle, cx, cy), reference_pose))
                        if config.geometry_mode == 'saturn':
                            from planetrecon.pipeline.ring_align import RingRegistration
                            displacement = RingRegistration(predicted, cx, cy, radius,
                                angle_radius).displacement(plane)
                            if displacement is None:
                                good = False
                                break
                            dx, dy = displacement
                        elif cropped_field:
                            from planetrecon.pipeline.field_align import field_displacement
                            displacement = field_displacement(planes[anchor], plane,
                                FramePose(0., angle, cx, cy), reference_pose, radius)
                            if displacement is None:
                                good = False
                                break
                            dx, dy = displacement
                        else:
                            dx, dy = phase_correlation_shift(predicted, plane)
                        good = (np.isfinite([dx, dy]).all() and abs(dx) <= config.max_shift_px
                                and abs(dy) <= config.max_shift_px)
                        if not good:
                            break
                        if cropped_field:
                            angle = fit_angle(angular_reference, plane, cx, cy,
                                angle_radius, frame_center=(cx+dx, cy+dy))['angle_rad']
                        else:
                            aligned = shift(plane, (-dy, -dx), order=1, mode='constant',
                                            cval=float(np.median(plane)), prefilter=False)
                            angle = fit_angle(angular_reference, np.where(annulus, aligned, 0.),
                                              cx, cy, angle_radius)['angle_rad']
                        if cropped_field and np.max(np.abs(
                                np.array([dx, dy, angle*angle_radius])-previous)) < .001:
                            converged = True
                            break
                    good = good and converged
                registered.append(good)
                field_sample_shifts.append([float(dx), float(dy)] if good else None)
                if cropped_field:
                    estimates.append(estimate_field_angle(angular_reference, plane,
                        cx, cy, angle_radius,
                        frame_center=(cx+dx, cy+dy) if good else (cx, cy)))
                else:
                    estimates.append(estimate_field_angle(angular_reference,
                        np.where(annulus, aligned, 0.), cx, cy, angle_radius))
            for estimate in estimates:
                degeneracy.extend(estimate["degeneracy"])
            raw_angles = np.array([estimate["angle_rad"] for estimate in estimates])
            if config.geometry_mode == 'saturn':
                # Rings look the same turned by half a turn: keep each angle on
                # the half-turn branch nearest the anchor's.
                raw_angles = raw_angles - np.pi*np.round((raw_angles - raw_angles[anchor])/np.pi)
            angles = unwrap_angles(raw_angles)
            usable = np.array([good and not estimate["degeneracy"]
                               for good, estimate in zip(registered, estimates)])
            # A rejected sample must neither disconnect the valid endpoints nor
            # introduce an angle-wrap branch into their rate. Use actual elapsed
            # time between retained samples; timestamp ties still supply no rate.
            valid_angles = unwrap_angles(raw_angles[usable])
            sample_times = times[indices[usable]]
            if len(sample_times) >= 2 and np.ptp(sample_times) > 0:
                field_resolved = True
                from planetrecon.geometry.fit import field_rate_fit
                field_rate, field_fit = field_rate_fit(sample_times, valid_angles)
            else:
                field_rate = 0.0
                degeneracy.append("roll_unconstrained")
        else:
            field_rate = 0.0
            degeneracy.append("roll_unconstrained")
    if field_rate is None:
        field_rate = 0.0
    requested_surface_rate = config.effective_surface_rate()
    surface_rate = 0.0 if requested_surface_rate is None else float(requested_surface_rate)
    surface_origin = ('user' if config.surface_rate_rad_s is not None else
                      'planet_preset' if config.rotation_planet is not None else 'inferred')
    if config.geometry_mode in ("surface", "combined", "saturn") and requested_surface_rate is None:
        degeneracy.append("spin_unconstrained")
        surface_origin = "inferred"
    degeneracy_t = tuple(dict.fromkeys(degeneracy))
    poses = build_frame_poses(
        times,
        cx=cx,
        cy=cy,
        field_angle0_rad=config.field_angle0_rad,
        field_rate_rad_s=float(field_rate),
        reference_epoch_s=config.reference_epoch_s,
        field_origin=field_origin,
        surface_origin=surface_origin,
        freeze_mid_exposure=config.freeze_mid_exposure,
        exposure_s=config.exposure_s,
        degeneracy=degeneracy_t,
    )
    globe = None
    if config.geometry_mode in ("surface", "combined", "saturn"):
        globe = globe_for_config(
            radius,
            config.flattening,
            config.pole_pa_rad,
            config.sub_obs_lat_rad if config.sub_obs_lat_rad is not None else 0.0,
            config.sub_obs_lon0_rad,
            surface_rate,
            config.reference_epoch_s,
        )
    rings = None
    moon = None
    if config.geometry_mode == "saturn":
        inner = config.ring_inner_radius_px
        outer = config.ring_outer_radius_px
        rings = RingParams(
            inner_radius_px=float(inner),
            outer_radius_px=float(outer),
            transmission=float(config.ring_transmission),
            sun_lon_rad=config.sun_lon_rad,
            sun_lat_rad=config.sun_lat_rad,
        )
        if config.moon_x is not None:
            moon = MoonTrack(
                x=float(config.moon_x),
                y=float(config.moon_y),
                radius_px=float(config.moon_radius_px),
                vx_px_s=float(config.moon_vx_px_s),
                vy_px_s=float(config.moon_vy_px_s),
            )
    limb = None
    if globe is not None and surface_rate != 0:
        if config.limb_darkening_power is not None:
            limb = {'power': float(config.limb_darkening_power), 'origin': 'user'}
        else:
            from planetrecon.geometry.limb import fit_limb_darkening
            anchor_pose = poses[int(sample_indices[anchor])]
            limb = fit_limb_darkening(planes[anchor], globe, anchor_pose.cx, anchor_pose.cy,
                                      anchor_pose.field_angle_rad if config.geometry_mode != 'surface' else 0.,
                                      rings=rings)
        limb['law'] = 'mu ** power; moved globe light is scaled by L(mu_ref) / L(mu_src) with mu >= 0.2'
    model = select_scene_model(
        config.geometry_mode, globe, rings=rings, moon=moon,
        field_angle0_rad=config.field_angle0_rad, ld_power=0. if limb is None else limb['power'],
    )
    diagnostics = {
        "time_origin": time_origin,
        "timestamp_duplicate_intervals": int(np.count_nonzero(np.diff(times) == 0)),
        "time_unit": "frame" if time_origin == "inferred" else "s",
        "centre_origin": centre_origin,
        "field_origin": field_origin,
        "surface_origin": surface_origin,
        "cx": cx,
        "cy": cy,
        "radius": radius,
        "field_rate_rad_s": float(field_rate),
        "surface_rate_rad_s": surface_rate,
        "degeneracy": list(degeneracy_t),
        "disc": {k: (v if not isinstance(v, tuple) else list(v)) for k, v in disc.items()},
        "reference_index": int(sample_indices[anchor]),
        "sample_indices": [int(i) for i in sample_indices],
        "sample_times_s": [float(t) for t in times[indices]],
        "reference_epoch_s": float(config.reference_epoch_s),
        "estimated_angles_rad": None if angles is None else [float(a) for a in angles],
        "field_rate_fit": field_fit,
        "limb_darkening": limb,
        "field_sample_shifts_px": field_sample_shifts,
        "geometry_operator_version": C.GEOMETRY_OPERATOR_VERSION,
        "geometry_mode": config.geometry_mode,
        "rings": None if rings is None else {
            "inner_radius_px": rings.inner_radius_px,
            "outer_radius_px": rings.outer_radius_px,
            "transmission": rings.transmission,
        },
        "edge_on_rings": bool(getattr(model, "edge_on", False)),
        "low_opening": bool(getattr(model, "low_opening", False)),
    }
    if viewing_record is not None:
        diagnostics['viewing_geometry'] = viewing_record
    if isinstance(model, SaturnSceneModel):
        # This changes which observations enter each sum. Include it in the
        # checkpoint geometry identity so old masked sums cannot be resumed.
        diagnostics['ring_globe_overlap_policy'] = ('near ring over the globe keeps ring alignment where globe '
                                                    'spin would carry it 0.5-1.5 px across its edges; globe spin '
                                                    'fades in 1-4 px beyond them; smooth limb taper v5')
        diagnostics['saturn_boundary_policy'] = 'unclipped footprints; product of squared-mu smoothsteps at both limbs, mu=0.4'
        if model.ring_motion:
            from planetrecon.geometry.saturn import RING_MOTION_CLEAR_PX, RING_MOTION_EDGE_PX
            diagnostics['ring_motion'] = (
                'ring plane turns with the globe (spokes follow Saturn\'s rotation); fades in from '
                f'{RING_MOTION_CLEAR_PX[0]:g} to {RING_MOTION_CLEAR_PX[1]:g} px clear of the globe silhouette '
                'and its shadow, and out from '
                f'{RING_MOTION_EDGE_PX[0]:g} to {RING_MOTION_EDGE_PX[1]:g} px beyond the ring edges')
    if cropped_field and field_origin == 'inferred':
        diagnostics['field_estimation'] = 'direct observed polar samples; stable joint drift'
    if surface_origin == 'planet_preset':
        from planetrecon.geometry.rotation import rotation_preset
        diagnostics['surface_rotation_preset'] = rotation_preset(config.rotation_planet,
            reverse=config.reverse_rotation, radius_px=radius)
    if field_origin == 'inferred':
        diagnostics['field_polar_sampling'] = 'sparse radii; unresolved fits retry dense cubic'
        diagnostics['field_peak_uniqueness'] = 'distinct angular peaks separated by 0.001 normalized correlation'
    unavailable = []
    if config.geometry_mode in ('field', 'combined', 'saturn') and not field_resolved:
        reason = ('field rotation could not be estimated: ambiguous repeated angular features'
                  if 'roll_ambiguous' in degeneracy_t else 'field rotation could not be estimated')
        unavailable.append(reason + '; supply a known field rate '
                           '(0 explicitly disables field rotation)')
    if diagnostics['edge_on_rings']:
        unavailable.append('edge-on rings cannot be reconstructed by the Saturn motion model')
    if unavailable:
        diagnostics['unavailable_motion'] = unavailable
    warnings = (_warn_exposure(config, radius, float(field_rate), surface_rate,
                               None if rings is None else rings.outer_radius_px)
                if time_origin != "inferred" else [])
    if (config.geometry_mode in ('surface', 'combined') and centre_origin == 'user'
            and disc.get('method') == 'limb edges'):
        offset = float(np.hypot(cx - disc['cx'], cy - disc['cy']))
        diagnostics['limb_centre_offset_px'] = offset
        if offset > 1.:
            # Globe light beside a misplaced limb moves (or stays) wrongly: a doubled limb.
            warnings.append(f"globe_centre_off_limb: the globe centre is {offset:.1f} px from the reference "
                            f"limb's centre ({disc['cx']:.2f}, {disc['cy']:.2f}); surface derotation doubles "
                            "the limb. Run Preprocess again or enter the limb centre")
    if diagnostics['timestamp_duplicate_intervals']:
        warnings.append('timestamp_ties: frames with equal recorded timestamps are retained at the same time; zero intervals are excluded from rate estimation')
    if time_origin == "inferred":
        warnings.append("cadence_unknown: relative field motion uses frame indices; physical seconds are unmeasured")
    if "roll_unconstrained" in degeneracy_t and config.geometry_mode in ("field", "combined", "saturn"):
        warnings.append("roll_unconstrained: insufficient or ambiguous angular detail cannot constrain field angle")
    if getattr(model, "edge_on", False):
        warnings.append("edge_on_rings: ring plane is degenerate; ring samples are masked")
    if isinstance(model, SaturnSceneModel) and not model.edge_on:
        warnings.append("ring_globe_overlap: the ring in front of the globe keeps ring alignment where the globe's spin would carry it across its edges (spin fades in beyond them); ring and globe light are not separated")
    if "spin_unconstrained" in degeneracy_t and config.geometry_mode in ("surface", "combined", "saturn"):
        if requested_surface_rate is None:
            warnings.append("spin_unconstrained: surface rate was not supplied and was not estimated; motion compensation cannot run")
        else:
            warnings.append("spin_unconstrained: image texture cannot constrain spin; using supplied surface rate")
    return poses, model, diagnostics, warnings


def stack_source_geometry(
    source: FrameSource,
    config: ReconstructionConfig,
    *,
    calibration: Calibration | None = None,
    on_event: PreviewFn | None = None,
    should_cancel: CancelFn | None = None,
    resume_from=None,
    state_checkpoint=None,
    selection=None,
    cache_status=None,
    reference_selection=None,
    reader=None,
) -> ReconstructionResult:
    if config.frame_preselection and cache_status is None:
        from planetrecon.pipeline.baseline import stack_source
        return stack_source(source, config, calibration=calibration, on_event=on_event,
                            should_cancel=should_cancel, resume_from=resume_from,
                            state_checkpoint=state_checkpoint)
    from planetrecon.io.readahead import Readahead
    own_reader = Readahead(source) if reader is None else nullcontext(reader)
    with own_reader as active_reader:
        return _stack_source_geometry(
            source, config, calibration=calibration, on_event=on_event, should_cancel=should_cancel,
            resume_from=resume_from, state_checkpoint=state_checkpoint, selection=selection,
            cache_status=cache_status, reference_selection=reference_selection, reader=active_reader)


def _stack_source_geometry(
    source: FrameSource,
    config: ReconstructionConfig,
    *,
    calibration: Calibration | None = None,
    on_event: PreviewFn | None = None,
    should_cancel: CancelFn | None = None,
    resume_from=None,
    state_checkpoint=None,
    selection=None,
    cache_status=None,
    reference_selection=None,
    reader=None,
) -> ReconstructionResult:
    from planetrecon.geometry.viewing import resolve_viewing
    config.require_motion_parameters(cache_status, allow_auto_latitude=True)
    requested_config = config
    config, viewing_record = resolve_viewing(source, config)
    config.require_motion_parameters(cache_status)
    if state_checkpoint is not None:
        from planetrecon import resume
        resume.validate_destination(state_checkpoint, source, config)
    backend, report = select_backend(config.device, threads=config.threads)
    report.requested = config.device
    meta = source.metadata()
    color = source.color_mode()
    n = source.n_frames()
    shape = source.frame_shape()
    h, w = int(shape[0]), int(shape[1])
    if color not in ("mono", "RGB", "BGR", "RGGB", "GRBG", "GBRG", "BGGR"):
        raise ValueError(f"unsupported reconstruction color mode {color!r}")
    if n < 1 or h < 5 or w < 5:
        raise ValueError("stack requires frames of at least 5 by 5 pixels")
    if config.reference_index >= n:
        raise ValueError("reference_index is outside the capture")
    units = "e-" if calibration and calibration.gain_e_per_adu is not None else meta.units
    if meta.units == "e-" and calibration and calibration.gain_e_per_adu is not None:
        raise ValueError("gain calibration cannot be applied to observations already in electrons")
    bayer = is_bayer(color)
    demosaic = PreparedBilinearDemosaic((h, w), color) if bayer else None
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
    demosaic_accum = None
    demosaic_weight = None
    globe_weight = np.zeros((out_h, out_w), dtype=np.float64)
    ring_weight = np.zeros((out_h, out_w), dtype=np.float64)
    # Fourier weighting keeps one accumulator pair per local-quality rank bin and half.
    from planetrecon.pipeline import fourier_weights
    rank_bins = (fourier_weights.rank_bins(int(np.count_nonzero(selection.accepted)), config.drizzle)
                 if config.fourier_active and selection is not None else 0)
    if grid is not None:
        grid.check_memory(3 if rgb else 1, 2 * rank_bins, config)

    def cancelled_before_geometry():
        result = ReconstructionResult(
            image=accum.copy(), coverage=weight.copy(), validity=weight > 0,
            units=units, channel_order=channel_order, backend=backend.name,
            precision=backend.precision, stage="baseline", incomplete=True,
            reference_epoch=str(config.reference_epoch_s),
            provenance={"device_report": report.__dict__, "source": meta.as_dict(),
                        "config": config.to_dict(), "geometry_operator_version": C.GEOMETRY_OPERATOR_VERSION},
            warnings=[report.reason] if report.fallback else [],
        )
        if selection is not None:
            result.provenance['preprocessing'] = selection.summary
        if on_event is not None:
            on_event(result, {"seq": 1, "n_used": 0, "n_processed": 0, "n_total": n, "backend": backend.name})
        return result

    def usable_frame(raw):
        if (raw.dtype.kind not in 'ui' and not np.all(np.isfinite(raw))) or (
                config.reject_saturated and _saturated(raw, meta.bit_depth)):
            return None
        calibrated, info = apply_calibration(raw, calibration)
        if ((calibration is not None or raw.dtype.kind not in 'ui') and not np.all(np.isfinite(calibrated))) or (
                config.reject_saturated and info["saturated"]):
            return None
        return calibrated

    sample_idx = []
    sample_planes = []
    sample_frames = []
    from planetrecon.pipeline.motion_reference import motion_reference_plan
    reference_selection = selection if reference_selection is None else reference_selection
    reference_plan = motion_reference_plan(source, config, reference_selection)
    from planetrecon.pipeline.preprocess import transparency_gain
    transparency = transparency_gain(selection)

    def frame_gain(index):
        return 1. if transparency is None else float(transparency[0][index])
    chosen_reference = reference_plan['anchor_index']
    # An uncached capture has not yet had invalid/saturated frames screened.
    # Move the automatic anchor to another usable candidate, not an arbitrary
    # surviving geometry sample. Never replace an explicit user reference.
    from planetrecon.pipeline.preprocess import FrameSelection
    unscreened = None
    while True:
        if should_cancel is not None and should_cancel():
            return cancelled_before_geometry()
        reference_frame = usable_frame(source.read_raw(chosen_reference))
        if reference_frame is not None:
            break
        if reference_selection is not None or config.reference_index:
            raise ValueError('selected reference frame is invalid or saturated')
        if unscreened is None:
            unscreened = FrameSelection(np.ones(n, dtype=bool), np.ones((n, 4)), {})
        unscreened.accepted[chosen_reference] = False
        reference_plan = motion_reference_plan(source, config, unscreened)
        chosen_reference = reference_plan['anchor_index']
    capture_set = hasattr(source, 'member_ranges')
    # A capture set estimates geometry within its reference capture, as that capture alone;
    # the other captures are matched to it below.
    lo, hi = (source.member_ranges()[int(source.member_of(chosen_reference))] if capture_set else (0, n))
    candidates = sorted({lo, (lo + hi) // 2, hi - 1, chosen_reference})
    if selection is not None:
        accepted_indices = np.flatnonzero(selection.accepted[lo:hi]) + lo
        candidates = sorted({int(accepted_indices[0]), int(accepted_indices[len(accepted_indices)//2]),
                             int(accepted_indices[-1]), chosen_reference})
    for index in candidates:
        if should_cancel is not None and should_cancel():
            return cancelled_before_geometry()
        if selection is not None and not selection.accepted[index] and index != chosen_reference:
            continue
        frame = reference_frame if index == chosen_reference else usable_frame(source.read_raw(index))
        if frame is None:
            if index == chosen_reference:
                raise ValueError("selected reference frame is invalid or saturated")
            continue
        sample_idx.append(index)
        sample_planes.append(_alignment_plane(frame, color))
        sample_frames.append(frame)
    if not sample_planes:
        for index in range(n):
            if should_cancel is not None and should_cancel():
                return cancelled_before_geometry()
            if index in candidates:
                continue
            if selection is not None and not selection.accepted[index]:
                continue
            frame = usable_frame(source.read_raw(index))
            if frame is not None:
                sample_idx.append(index)
                sample_planes.append(_alignment_plane(frame, color))
                sample_frames.append(frame)
                break
    if not sample_planes:
        raise ValueError("no usable frames remain for geometry estimation")
    orientation = None
    # Frames whose drift no feature resolves are rejected and reported (see required_displacement).
    unresolved = set()
    # Try all observed colours only when green cannot authorize the run. The
    # selected geometry proxy and per-frame tracking retry bind checkpoint identity.
    # Preflight emits no output and cannot mix differently registered sums.
    for colour_retry in ((False, True) if bayer else (False,)):
        if colour_retry:
            sample_planes = [_alignment_plane(demosaic(frame), 'RGB')
                             for frame in sample_frames]
        try:
            poses, model, diagnostics, geo_warnings = prepare_geometry(
                source, config, planes=sample_planes, sample_indices=sample_idx, reference_index=chosen_reference,
                viewing_record=viewing_record,
            )
            diagnostics['motion_reference'] = reference_plan
            if capture_set:
                if orientation is None:
                    from planetrecon.pipeline.capture_orientation import capture_orientations
                    anchor = diagnostics['reference_index']
                    extent = (model.rings.outer_radius_px * 1.05 + 4 if isinstance(model, SaturnSceneModel)
                              else diagnostics['radius'] * 1.05 + 4)
                    def orientation_plane(index):
                        frame = usable_frame(source.read_raw(int(index)))
                        return None if frame is None else _alignment_plane(frame, color)
                    orientation = capture_orientations(
                        source, selection if selection is not None else FrameSelection(
                            np.ones(n, dtype=bool), np.ones((n, 4)), {}),
                        poses, model, anchor, sample_planes[sample_idx.index(anchor)], orientation_plane,
                        extent_px=extent, should_cancel=should_cancel, threads=config.threads)
                    geo_warnings.extend(orientation['warnings'])
                offsets = orientation['offsets_rad'][source.member_of(np.arange(n))]
                poses = [replace(p, field_angle_rad=p.field_angle_rad + float(o)) if o else p
                         for p, o in zip(poses, offsets)]
                if np.any(offsets) and isinstance(model, OblateGlobeModel) and not model.apply_field:
                    model.apply_field = True  # Surface derotation follows each capture's orientation.
                diagnostics['capture_set'] = orientation['report']
            deposit_model = deposition_model(model)
            if deposit_model is not model:
                diagnostics['limb_taper'] = {'mu': deposit_model.limb_taper_mu, 'applies_to': 'sample deposition',
                    'policy': 'spin displacement fades in with smoothstep((mu/taper)^2) inside both limbs; '
                              'tracking predictions use the exact map'}
            if isinstance(model, (OblateGlobeModel, SaturnSceneModel)) and model.apply_surface:
                # Changes which observations enter each sum: part of the checkpoint identity.
                diagnostics['placement_weight'] = PLACEMENT_POLICY
            if diagnostics.get('unavailable_motion'):
                raise _UnresolvedMotion('Motion compensation cannot run: ' + '; '.join(diagnostics['unavailable_motion'])
                                 + '. Correct the geometry or choose Motion model None for ordinary stacking.')
            if colour_retry:
                diagnostics['registration_proxy'] = 'RGB luminance after unresolved green preflight'
            uncentred_pose = ref_pose = _reference_pose(poses, config)
            renderer = None
            if backend.name == 'cuda' and not isinstance(model, SaturnSceneModel):
                from planetrecon.backends.torch_globe import TorchGlobeWarp
                renderer = TorchGlobeWarp((h,w),model).render
            anchor_index = diagnostics['reference_index']
            anchor_plane = sample_planes[sample_idx.index(anchor_index)]
            anchor_pose = poses[anchor_index]
            surface_tracker = None
            if renderer is not None and isinstance(model, OblateGlobeModel):
                # Device camera-drift tracking; same decisions as surface_displacement.
                from planetrecon.backends.torch_surface import TorchSurfaceTracker
                surface_tracker = TorchSurfaceTracker(renderer.__self__, anchor_plane, anchor_pose)
            turned = capture_set and bool(np.any(orientation['offsets_rad']))
            static_attitude = (diagnostics['surface_rate_rad_s'] == 0 or config.geometry_mode == 'field') and (
                diagnostics['field_rate_rad_s'] == 0 or config.geometry_mode == 'surface') and not turned
            # Whole-frame Saturn predictions have visibility holes during rotation.
            # Static layers can share generic translation tracking; rotating layers use
            # exposed rings below. Moon tracks retain absolute detector coordinates.
            track_translation = (not isinstance(model, SaturnSceneModel)
                                 or (model.moon is None and static_attitude))
            ring_registration = None
            ring_on_device = False
            if (isinstance(model, SaturnSceneModel) and model.moon is None
                    and not model.edge_on
                    and not static_attitude):
                ring_on_device = backend.name == 'cuda'
                if ring_on_device:
                    # Device ring drift tracking; same decisions as RingRegistration.
                    from planetrecon.backends.torch_surface import TorchRingTracker as RingRegistration
                else:
                    from planetrecon.pipeline.ring_align import RingRegistration
                ring_registration = RingRegistration(anchor_plane, anchor_pose.cx, anchor_pose.cy,
                    model.globe.equatorial_radius_px, model.rings.outer_radius_px)
            member_rings = {}

            def rings_for(index):
                """Ring registration in this frame's capture orientation (stationary field)."""
                if not turned:
                    return ring_registration
                member = int(source.member_of(index))
                offset = float(orientation['offsets_rad'][member])
                if not offset:
                    return ring_registration
                if member not in member_rings:
                    # The anchor turned to the capture's orientation about the anchor centre.
                    turned_anchor = render_observed(anchor_plane, FieldOnlyModel(),
                        FramePose(0., offset, anchor_pose.cx, anchor_pose.cy),
                        FramePose(0., 0., anchor_pose.cx, anchor_pose.cy))
                    member_rings[member] = type(ring_registration)(turned_anchor, anchor_pose.cx, anchor_pose.cy,
                        model.globe.equatorial_radius_px, model.rings.outer_radius_px)
                return member_rings[member]
            track_surface = (isinstance(model, OblateGlobeModel)
                             and diagnostics['surface_rate_rad_s'] != 0)
            track_field = (config.geometry_mode == 'field' and not static_attitude
                           and diagnostics['radius'] > min(anchor_pose.cx-.5, w-.5-anchor_pose.cx,
                               anchor_pose.cy-.5, h-.5-anchor_pose.cy))
            if track_field:
                diagnostics['registration'] = 'shared observed field; unresolved frames are rejected and reported'
            elif track_surface:
                diagnostics['registration'] = 'shared visible surface; unresolved frames are rejected and reported'
            elif track_translation:
                diagnostics['registration'] = 'model-predicted reference plus Gaussian 1.5px subpixel translation'
            elif ring_registration is not None:
                diagnostics['registration'] = (
                    'exposed stationary rings; unresolved frames are rejected and reported'
                    if diagnostics['field_rate_rad_s'] == 0 else
                    'exposed rings with interpolation-gated field tracking; unresolved frames are rejected and reported')
            else:
                diagnostics['registration'] = ('fixed centre (Saturn detector tracks)' if model.moon is not None
                                               else 'fixed centre (Saturn moving layers)')
            field_tracker = None
            if renderer is not None and isinstance(model, FieldOnlyModel):
                # Device drift tracking under field rotation; same decisions as the CPU paths below.
                # Like globe and ring drift it matches in float64: drift is a whole-frame shift.
                from planetrecon.backends.torch_surface import TorchFieldTracker
                field_tracker = TorchFieldTracker(renderer.__self__, backend, anchor_plane, anchor_pose,
                                                  diagnostics['radius'], cropped=track_field,
                                                  static=static_attitude)
            if track_field or track_surface or ring_registration is not None:
                # Part of resume identity: older sums used independent axis peak fits.
                diagnostics['registration_peak'] = 'joint two-dimensional quadratic'
            if track_surface:
                diagnostics['reference_support'] = 'observed reference limb neighbourhood'
                diagnostics['surface_peak_uniqueness'] = 'separate local maxima; broad shoulders excluded v1'
            if ring_registration is not None:
                diagnostics['ring_peak_uniqueness'] = 'separate local maxima; broad shoulders excluded v1'
            colour_anchor = None
            colour_rings = None
            if bayer and (track_surface or track_field or ring_registration is not None):
                diagnostics['colour_tracking_retry'] = 'sampled and later unresolved green drift retry RGB luminance'
            def required_displacement(index, plane, frame=None, *, tolerate=False):
                """Drift of one frame. Unresolved: stops the run for estimation samples; otherwise
                (``tolerate``) the frame is rejected and reported (tracking failures are not uncommon)."""
                nonlocal colour_anchor, colour_rings
                if index == anchor_index:
                    return 0., 0.
                pose = poses[index]
                if ring_registration is not None:
                    displacement = (rings_for(index).displacement(plane)
                                    if diagnostics['field_rate_rad_s'] == 0 else
                                    ring_registration.displacement_at_pose(plane, pose, anchor_pose))
                    feature = 'exposed rings'
                elif track_field:
                    from planetrecon.pipeline.field_align import field_displacement
                    displacement = (field_tracker.displacement(plane, pose) if field_tracker is not None else
                                    field_displacement(anchor_plane, plane, pose, anchor_pose,
                                                       diagnostics['radius']))
                    feature = 'shared observed field'
                else:
                    from planetrecon.pipeline.globe_align import surface_displacement
                    displacement = (surface_tracker.displacement(plane, pose) if surface_tracker is not None else
                                    surface_displacement(anchor_plane, plane, model, pose, anchor_pose,
                                                         **({'renderer':renderer} if renderer is not None else {})))
                    feature = 'shared visible surface'
                if displacement is None and bayer and not colour_retry and frame is not None:
                    if hasattr(frame, 'cpu'):
                        frame = frame.cpu().numpy()
                    if colour_anchor is None:
                        anchor_frame = sample_frames[sample_idx.index(anchor_index)]
                        colour_anchor = _alignment_plane(demosaic(anchor_frame), 'RGB')
                        if ring_registration is not None:
                            colour_rings = type(ring_registration)(colour_anchor, anchor_pose.cx, anchor_pose.cy,
                                model.globe.equatorial_radius_px, model.rings.outer_radius_px)
                    colour_plane = _alignment_plane(demosaic(frame), 'RGB')
                    if colour_rings is not None:
                        displacement = (colour_rings.displacement(colour_plane)
                            if diagnostics['field_rate_rad_s'] == 0 and pose.field_angle_rad == anchor_pose.field_angle_rad
                            else colour_rings.displacement_at_pose(colour_plane, pose, anchor_pose))
                    elif track_field:
                        displacement = field_displacement(colour_anchor, colour_plane, pose, anchor_pose,
                                                          diagnostics['radius'])
                    else:
                        displacement = surface_displacement(colour_anchor, colour_plane, model, pose, anchor_pose,
                                                            **({'renderer':renderer} if renderer is not None else {}))
                if displacement is None and tolerate:
                    unresolved.add(int(index))
                    return np.nan, np.nan
                if displacement is None:
                    raise _UnresolvedMotion(f'Motion compensation cannot run: {feature} cannot constrain camera drift '
                        f'at frame {index+1}. Check the geometry and reference frame, or choose '
                        'Motion model None for ordinary stacking.')
                return displacement

            # Diagnose the already-read estimation frames before emitting a reconstruction
            # preview or saving sums. Other frames are checked as they are read.
            # A sample other than the anchor that cannot be tracked (a corrupt frame that passed
            # screening, often the capture's last) is rejected like any frame; only when none
            # can be tracked is the geometry itself in doubt, and the run stops (or retries RGB).
            unresolved.clear()
            sampled_displacements = ({index: required_displacement(index, plane, frame, tolerate=True)
                                      for index, plane, frame in zip(sample_idx, sample_planes, sample_frames)}
                                     if ring_registration is not None or track_surface or track_field else {})
            others = [index for index in sampled_displacements if index != anchor_index]
            if others and all(index in unresolved for index in others):
                feature = ('exposed rings' if ring_registration is not None else
                           'shared observed field' if track_field else 'shared visible surface')
                raise _UnresolvedMotion(f'Motion compensation cannot run: {feature} cannot constrain camera drift '
                    f'at any geometry sample ({", ".join(str(i + 1) for i in others)}). Check the geometry and '
                    'reference frame, or choose Motion model None for ordinary stacking.')
            break
        except _UnresolvedMotion:
            if not bayer or colour_retry:
                raise
    from planetrecon.pipeline.centring import VERSION as CENTRING_VERSION, Centring, spread
    centring = Centring(config.centre_target, config.surface_target, config.drizzle)
    local_template = local_support = local_render = None
    local_selection = None
    # Device registration planes when surface or ring drift is tracked on CUDA.
    # Frames then move through drift, matching and accumulation in groups that
    # share each kernel launch; every decision is still made per frame.
    gpu_planes = None
    group = 1
    if (surface_tracker is not None and track_surface) or ring_on_device or field_tracker is not None:
        from planetrecon.backends.torch_surface import TorchPlanes
        gpu_planes = TorchPlanes((h, w), color)
        group = FRAME_GROUP

    def group_planes(frames):
        """Upload frames together: raw float64 tensor, then bilinear RGB (Bayer), colour and
        tracking planes in registration precision."""
        from planetrecon.backends.precision import REGISTRATION
        stacked = gpu_planes.upload(np.stack(frames))
        planes = stacked.to(REGISTRATION)
        rgb = gpu_planes.demosaic(planes) if bayer else None
        colour_planes = gpu_planes.luminance(planes, rgb)
        return stacked, rgb, colour_planes, colour_planes if colour_retry else gpu_planes.tracking(planes)

    def group_displacements(indices, planes, frames):
        """Required drift per frame; drift not yet known is measured together on the device."""
        todo = [k for k, index in enumerate(indices) if index not in sampled_displacements and index != anchor_index]
        if todo:
            import torch
            chosen = planes[torch.as_tensor(todo, device=planes.device)]
            frame_poses = [poses[indices[k]] for k in todo]
            if ring_registration is not None and diagnostics['field_rate_rad_s'] == 0:
                # Frames of one capture share its orientation: one fixed reference per capture.
                found = [None] * len(todo)
                trackers = [rings_for(indices[k]) for k in todo]
                for tracker in dict.fromkeys(trackers):
                    which = [j for j, t in enumerate(trackers) if t is tracker]
                    for j, displacement in zip(which, tracker.displacements(
                            chosen[torch.as_tensor(which, device=chosen.device)])):
                        found[j] = displacement
            elif ring_registration is not None:
                found = ring_registration.displacements_at_poses(chosen, frame_poses, anchor_pose)
            elif field_tracker is not None:
                found = field_tracker.displacements(chosen, frame_poses)
            else:
                found = surface_tracker.displacements(chosen, frame_poses)
            for k, displacement in zip(todo, found):
                # An unresolved green match retries RGB luminance or stops the run, frame by frame.
                sampled_displacements[indices[k]] = (displacement if displacement is not None else
                                                     required_displacement(indices[k], planes[k], frames[k],
                                                                           tolerate=True))
        return [sampled_displacements.get(index, (0., 0.)) for index in indices]

    anchor_spectrum = (prepare_reference_spectrum(anchor_plane)
                       if track_translation and static_attitude else None)

    def translation_shift(index, plane, *, render_fn=None):
        """Translation shift for ``track_translation``, reusing cached shifts and static spectrum."""
        if index in sampled_displacements:
            return sampled_displacements[index]
        if index == anchor_index:
            shift = (0., 0.)
        elif static_attitude:
            shift = phase_correlation_shift(anchor_plane, plane, reference_spectrum=anchor_spectrum)
        else:
            predicted = (render_fn(anchor_plane, poses[index], anchor_pose) if render_fn is not None
                         else render_observed(anchor_plane, model, poses[index], anchor_pose))
            shift = phase_correlation_shift(predicted, plane)
        sampled_displacements[index] = shift
        return shift

    def observe(indices):
        """Drift-corrected pose and colour plane per index; None for unusable or out-of-range frames."""
        frames = [usable_frame(reader.read_raw(int(index))) for index in indices]
        kept = [k for k, frame in enumerate(frames) if frame is not None]
        observed = [None] * len(indices)
        if not kept:
            return observed
        if gpu_planes is not None:
            usable = [frames[k] for k in kept]
            _, _, colour_planes, planes = group_planes(usable)
            shifts = group_displacements([int(indices[k]) for k in kept], planes, usable)
        else:
            colour_planes, shifts = [], []
            for k in kept:
                index, frame = int(indices[k]), frames[k]
                colour_plane = local_plane(frame)
                plane = colour_plane if colour_retry else _alignment_plane(frame,color)
                if ring_registration is not None or track_surface or track_field:
                    if index not in sampled_displacements:
                        sampled_displacements[index] = required_displacement(index,plane,frame,tolerate=True)
                    shift = sampled_displacements[index]
                elif track_translation:
                    shift = translation_shift(index, plane, render_fn=local_render)
                else:
                    shift = 0.,0.
                colour_planes.append(colour_plane)
                shifts.append(shift)
        for j, (k, (dx, dy)) in enumerate(zip(kept, shifts)):
            if np.isfinite([dx,dy]).all() and max(abs(dx),abs(dy)) <= config.max_shift_px:
                pose = poses[int(indices[k])]
                observed[k] = replace(pose,cx=pose.cx+dx,cy=pose.cy+dy), colour_planes[j]
        return observed

    def frame_drift(index, frame):
        """A frame's camera drift (dx, dy), measured as stacking measures it; drift tracked by a
        feature is kept for stacking, so it is measured once."""
        index = int(index)
        if index in sampled_displacements or index == anchor_index:
            return sampled_displacements.get(index, (0., 0.))
        if gpu_planes is not None:
            _, _, _, planes = group_planes([frame])
            return group_displacements([index], planes, [frame])[0]
        plane = _alignment_plane(demosaic(frame), 'RGB') if colour_retry else _alignment_plane(frame, color)
        if ring_registration is not None or track_surface or track_field:
            sampled_displacements[index] = required_displacement(index, plane, frame, tolerate=True)
            return sampled_displacements[index]
        if track_translation:
            return translation_shift(index, plane)
        return 0., 0.

    registration_precision = 'float64'
    if gpu_planes is not None:
        from planetrecon.backends.precision import REGISTRATION
        registration_precision = str(REGISTRATION).removeprefix('torch.')
    if config.local_alignment:
        from planetrecon.pipeline.motion_local import build_motion_template, local_coordinates
        if selection is None:
            raise ValueError('Local motion alignment requires cached preprocessing. Run Preprocess first.')
        if backend.name == 'cuda' and isinstance(model, SaturnSceneModel):
            from planetrecon.backends.torch_saturn import TorchSaturnWarp
            renderer = TorchSaturnWarp((h,w),model).render
        local_render = renderer or (lambda image, src, ref, **kwargs: render_observed(image,model,src,ref,**kwargs))
        def local_plane(frame):
            return _alignment_plane(demosaic(frame),'RGB') if bayer else _alignment_plane(frame,color)
        local_anchor = local_plane(sample_frames[sample_idx.index(anchor_index)])
        # A low-noise derotated reference from many of the best selected frames;
        # the best screened frames when too few are selected to form one.
        from planetrecon.pipeline.ap_align import REFERENCE_FRAMES
        chosen = np.flatnonzero(selection.accepted[lo:hi]) + lo  # A capture set's reference capture.
        if len(chosen) < 4 and reference_selection is not None:
            chosen = np.flatnonzero(reference_selection.accepted[lo:hi]) + lo
        ranked = chosen[np.argsort(-selection.measurements[chosen, 0], kind='stable')[:REFERENCE_FRAMES]]
        candidates = np.sort(ranked)

        def read_aligned(index):
            observed = observe([index])[0]
            if observed is None:
                return None
            pose, colour_plane = observed
            stacked = np.stack((colour_plane,np.ones((h,w))),axis=-1)
            projected = local_render(stacked,anchor_pose,pose,gain_channels=1)
            return projected[...,0],projected[...,1]

        read_group = None
        if gpu_planes is not None:
            def read_group(indices):
                """read_aligned for several frames, rendered together on the device."""
                import torch
                observed = observe(indices)
                kept = [k for k, o in enumerate(observed) if o is not None]
                aligned = [None] * len(indices)
                if kept:
                    planes = torch.stack([observed[k][1] for k in kept])
                    projected = renderer.__self__.render_tensor(
                        torch.stack((planes, torch.ones_like(planes)), -1), anchor_pose,
                        [observed[k][0] for k in kept], per_pose=True, gain_channels=1)
                    for j, k in enumerate(kept):
                        aligned[k] = projected[j, ..., 0], projected[j, ..., 1]
                return aligned
        local_template,local_support = build_motion_template(local_anchor,candidates,read_aligned,should_cancel,
                                                             read_group=read_group,group=group)
        from planetrecon.pipeline.ap_align import AlignmentPoints
        from planetrecon.pipeline.motion_points import calibrate_motion_points, refine_motion_template
        local_template, local_support = refine_motion_template(
            local_template, candidates, read_aligned, size=config.ap_size,
            use_cuda=backend.name == 'cuda', should_cancel=should_cancel, read_group=read_group, group=group)
        local_matcher = AlignmentPoints(local_template, size=config.ap_size, should_cancel=should_cancel)
        if len(local_matcher.centres):
            # Correlations on the device when available; the matcher itself stays a CPU reference.
            calibration_frames = np.flatnonzero(selection.accepted) if selection is not None else candidates
            local_matcher.use_cuda = backend.name == 'cuda'
            try:
                calibrate_motion_points(local_matcher, calibration_frames, read_aligned,
                                        read_group if local_matcher.use_cuda else None, group)
            except RuntimeError:
                if not local_matcher.use_cuda or read_group is not None:
                    raise  # Device-only planes cannot be calibrated on the CPU.
                local_matcher.use_cuda = False
                calibrate_motion_points(local_matcher, calibration_frames, read_aligned)
            local_matcher.use_cuda = False
            local_matcher.release_cuda()
        local_trust = local_matcher.trust_map()
        # The stack follows the template, so its centre of brightness is the stack's. Moving the output
        # pose moves every sample, moon and local-quality footprint with it, before anything is stacked.
        view, seen = _output_view(local_template, deposit_model, anchor_pose, uncentred_pose)
        centring.place(view, valid=seen > .5)
        ref_pose = centring.pose(uncentred_pose)
        local_template_with_support = np.stack((local_template,local_support),axis=-1)
        if len(local_matcher.centres):
            local_selection, selection = _motion_local_quality(
                local_matcher, selection, reference_selection, observe, group, anchor_pose, ref_pose, model,
                use_cuda=backend.name == 'cuda', should_cancel=should_cancel, n_bins=rank_bins,
                grid=grid)
        if backend.name == 'cuda':
            import torch
            # The reference stays fixed for this run; avoid rebuilding and
            # uploading both planes at every observation time.
            local_template_with_support = torch.as_tensor(
                local_template_with_support,device='cuda:0',dtype=torch.float64)
            if gpu_planes is not None:
                local_template_with_support = local_template_with_support.to(REGISTRATION)
        diagnostics['local_alignment'] = {
            'version': 3, 'enabled': True, 'anchor_index': anchor_index,
            'registration_proxy': 'RGB luminance' if bayer else 'luminance',
            **local_matcher.provenance, 'template_frames': len(candidates),
            'template': 'derotated mean of the best selected frames in the anchor geometry, refined once with '
                        'alignment points',
            'matching': 'reference predicted at each frame time; alignment points on its fully observed support',
            'composition': 'invert residual pull; evaluate geometry; scatter original samples once',
            'local_quality_grid': 'fixed points on the derotated reference',
        }
        diagnostics['local_alignment'].pop('cuda_execution', None)
        if local_selection is not None:
            diagnostics['local_alignment']['local_quality'] = {
                'frames_per_point': int(len(local_selection.chosen) and local_selection.chosen.sum(0).max()),
                'ranked_frames': len(local_selection.row),
                'contributing_frames': int(np.count_nonzero(selection.accepted)),
                'measure': 'squared Laplacian of the smoothed plane at each point\'s predicted frame position',
                'blending': 'normalised Gaussian footprints at reference-epoch point positions'}
    if rank_bins and local_selection is None:
        geo_warnings.append('Fourier weighting needs alignment points; using ordinary weights.')
        rank_bins = 0
    n_bins = 2 * rank_bins
    bin_accum = np.zeros((n_bins,) + accum.shape) if n_bins else None
    bin_weight = np.zeros((n_bins,) + weight.shape) if n_bins else None
    xg, yg = detector_xy_grids(h, w)
    cfa_channel_masks = ([(idx, channel_mask(cfa_labels(h, w, color), name))
                          for name, idx in (("R", 0), ("G", 1), ("B", 2))] if bayer else None)
    ones_hw = np.ones((h, w), dtype=np.float64)
    n_used = 0
    n_rejected = 0
    # Quality of each accumulated frame (NaN otherwise) for the stack summary;
    # None after resuming a checkpoint that predates the record.
    frame_quality = np.full(n, np.nan)
    warnings = list(report.warnings) + list(geo_warnings)
    if "warnings" in meta.extras:
        warnings.extend(meta.extras["warnings"].value)
    if report.fallback:
        warnings.append(report.reason)
    seq = 0
    cancelled = False

    snapshot_provenance = capture_provenance(source, requested_config, calibration)
    snapshot_provenance['scalar_frame_weight'] = 'linear quality'
    if grid is not None:
        snapshot_provenance['drizzle'] = grid.provenance()
    snapshot_provenance['motion_reference'] = reference_plan
    snapshot_provenance['frame_brightness'] = (
        'recorded detector values; explicit calibration only; no per-frame brightness normalisation'
        if transparency is None else
        {'method': 'each frame divided by its transparency about the median sky and weighted by it, '
                   'so uniform weights sum frames as recorded',
         'transparency': 'disc brightness above the sky relative to the capture median, running median '
                         'over 151 measured frames',
         'percentiles_1_50_99': [round(float(v), 4) for v in np.percentile(transparency[0], (1, 50, 99))],
         'sky': transparency[1]})
    snapshot_provenance["preprocessing_cache"] = cache_status or {"status": "disabled"}
    if config.local_alignment:
        snapshot_provenance['local_alignment'] = diagnostics['local_alignment']
    if selection is not None:
        snapshot_provenance['preprocessing'] = selection.summary
    next_index = 0
    state_identity = None
    execution_history = []
    if resume_from is not None or state_checkpoint is not None:
        from planetrecon import resume
        import hashlib
        import json
        state_identity = resume.identity(source, requested_config, calibration, should_cancel)
        from planetrecon.pipeline.preprocess_cache import reconstruction_digest
        state_identity["preprocessing_digest"] = reconstruction_digest(selection) if selection is not None else None
        state_identity['reference_selection_digest'] = (reconstruction_digest(reference_selection)
                                                       if reference_selection is not None else None)
        # Re-estimation is bounded in image count. Refuse continuation if any
        # fitted geometry or per-frame timing changed, even with identical sums.
        pose_hash = hashlib.sha256()
        for pose in poses:
            if should_cancel is not None and should_cancel():
                raise InterruptedError('checkpoint geometry verification cancelled')
            pose_hash.update(json.dumps({
                **pose.__dict__, 'degeneracy': list(pose.degeneracy),
            }, sort_keys=True).encode())
        state_identity['geometry'] = diagnostics
        state_identity['poses_sha256'] = pose_hash.hexdigest()
        if n_bins:
            state_identity['fourier_bins'] = n_bins
        if config.moon_stacking and not config.surface_target:
            from planetrecon.pipeline.moons import VERSION as MOON_VERSION
            state_identity['moon_stacking_version'] = MOON_VERSION
        if centring.enabled:
            state_identity['centring_version'] = CENTRING_VERSION
    restored = None
    if resume_from is not None:
        restored = resume.load(resume_from, state_identity, accum.shape, n, bayer, geometry=True, bins=n_bins)
        accum, weight = restored['accum'], restored['weight']
        bin_accum, bin_weight = restored['bin_accum'], restored['bin_weight']
        globe_weight, ring_weight = restored['globe_weight'], restored['ring_weight']
        n_used, n_rejected = restored['n_used'], restored['n_rejected']
        next_index = restored['next_index']
        frame_quality = restored[resume.FRAME_QUALITY]
        warnings = list(dict.fromkeys(restored['warnings'] + warnings))
        execution_history = restored['execution_history']
        snapshot_provenance['resumed_from_frame'] = next_index
        centring.restore(restored['centring'])

    point_grid = None
    if gpu_planes is not None and config.local_alignment:
        from planetrecon.backends.torch_ap import PointGrid, predicted_local_coordinates_batch
        point_grid = PointGrid((h, w), config.ap_size)
        point_grid.set_trust(local_trust)

    def deposit(calibrated, pose, sample_xy, layer_info=None):
        """One frame on the output grid on the CPU: (signal, weight, push), where
        ``push(samples, mask)`` deposits other samples the same way."""
        sx,sy = (xg,yg) if sample_xy is None else sample_xy
        xd, yd, valid, gain, misplaced, held = deposit_model.src_to_ref(sx, sy, pose, ref_pose, gain=True,
                                                                       placement=True)
        if grid is not None:
            xd, yd = grid.edges(xd, 1), grid.edges(yd, 0)
        # Globe light the deposit map keeps far from its spin position counts less (geometry.limb).
        placed = placement_share(misplaced, deposit_model.ring_light(sx, sy, pose)
                                 if hasattr(deposit_model, 'ring_light') else None, held)
        # Limb-darkening compensation scales each moved sample (geometry.limb).
        calibrated = calibrated * (gain[..., None] if calibrated.ndim == 3 else gain)
        if layer_info is not None:
            valid &= ~layer_info['moon'] & ~layer_info['ring_degenerate']

        def push(samples, mask=True):
            return bilinear_push(samples, yd - 0.5, xd - 0.5, (out_h, out_w), valid=valid & mask, weights=placed)
        if bayer:
            signal, weights = np.zeros((out_h, out_w, 3)), np.zeros((out_h, out_w, 3))
            for c, mask in cfa_channel_masks:
                signal[..., c], weights[..., c] = push(calibrated, mask)
            return signal, weights, push
        if rgb and calibrated.ndim == 2:
            raise ValueError("RGB source produced a 2-D frame")
        return *push(calibrated), push

    def pilot_stack():
        """(accum, weight) of a spread sample of frames, placed and weighted as the stack's are;
        None when cancelled."""
        from concurrent.futures import ThreadPoolExecutor
        indices = spread(np.arange(n) if selection is None else np.flatnonzero(selection.accepted))
        pilot_accum, pilot_weight = np.zeros_like(accum), np.zeros_like(weight)
        step = max(group, config.threads)

        def placed(members):
            """[(index, frame, drift-corrected pose, local sample positions or None)] of (index, frame)s."""
            found = []
            if gpu_planes is not None:
                frames = [frame for _, frame in members]
                _, _, colour_planes, planes = group_planes(frames)
                shifts = group_displacements([index for index, _ in members], planes, frames)
            else:
                shifts = [frame_drift(index, frame) for index, frame in members]
            for k, ((index, frame), (dx, dy)) in enumerate(zip(members, shifts)):
                if np.isfinite([dx, dy]).all() and max(abs(dx), abs(dy)) <= config.max_shift_px:
                    pose = poses[index]
                    found.append((k, index, frame, replace(pose, cx=pose.cx + dx, cy=pose.cy + dy)))
            if not config.local_alignment or not found:
                return [(*item[1:], None) for item in found]
            if gpu_planes is not None:
                import torch
                chosen = torch.as_tensor([k for k, *_ in found], device=colour_planes.device)
                x, y = predicted_local_coordinates_batch(
                    local_template_with_support, colour_planes[chosen], [pose for *_, pose in found], anchor_pose,
                    renderer.__self__, point_grid)
                x, y = x.double().cpu().numpy(), y.double().cpu().numpy()
                return [(*item[1:], (x[j], y[j])) for j, item in enumerate(found)]
            return [(index, frame, pose, local_coordinates(
                local_template_with_support, local_plane(frame), pose, anchor_pose, local_render,
                backend.name == 'cuda', should_cancel=should_cancel, ap_size=config.ap_size, trust=local_trust))
                for _, index, frame, pose in found]

        def contribution(item):
            index, frame, pose, sample_xy = item
            layers = model.classify_detector(xg, yg, pose) if isinstance(model, SaturnSceneModel) else None
            if selection is not None:
                score = max(selection.measurements[index, 0], 1e-12)
            else:  # Saturn's masked score only re-weights unscreened frames a little: not worth repeating.
                score = 1. if layers is not None else max(laplacian_score(_alignment_plane(frame, color)), 1e-12)
            return score, *deposit(frame, pose, sample_xy, layers)[:2]
        reader.expect(indices)
        with ThreadPoolExecutor(config.threads, thread_name_prefix='planetrecon-pilot') as pool:
            for start in range(0, len(indices), step):
                if should_cancel is not None and should_cancel():
                    return None
                if on_event is not None and max(start - step, 0) // 25 != start // 25:
                    on_event(SetupProgress, {'phase': 'Measuring the target centre', 'n_processed': start,
                                             'n_total': len(indices), 'backend': backend.name})
                members = []
                for index in indices[start:start + step]:
                    frame = usable_frame(reader.read_raw(int(index)))
                    if frame is not None:
                        members.append((int(index), frame))
                items = [item for k in range(0, len(members), group) for item in placed(members[k:k + group])]
                for (index, *_), (score, signal, weights) in zip(items, pool.map(contribution, items)):
                    if local_selection is not None:
                        score = score * local_selection.weights(index)
                        score = score[..., None] if signal.ndim == 3 else score
                    pilot_accum += score * signal
                    pilot_weight += score * weights
        return pilot_accum, pilot_weight

    if resume_from is None and centring.needs_pilot:
        sums = pilot_stack()
        if sums is None:
            cancelled = True
        else:
            centring.settle(_normalise_stack(*sums), sums[1])
    ref_pose = centring.pose(uncentred_pose)
    snapshot_provenance['centring'] = centring.report()
    centring_warning = centring.warning((h, w))
    if centring_warning and centring_warning not in warnings:
        warnings = [*warnings, centring_warning]

    accumulate_on = backend.name
    if grid is not None and backend.name == 'cuda':
        from planetrecon.pipeline.baseline import _device_sums_fit
        if not _device_sums_fit((out_h, out_w), 3 if rgb else 1, n_bins, None)['fits']:
            accumulate_on = 'cpu'
            message = ('drizzle_on_cpu: the drizzled sums are too large for the available GPU memory, so frames are '
                       'added on the CPU, which is slower')
            if message not in warnings:
                warnings = [*warnings, message]
    execution_history = list(dict.fromkeys([*execution_history, backend.name]))
    device_drift = ring_on_device or surface_tracker is not None or field_tracker is not None
    snapshot_provenance['execution_history'] = execution_history
    snapshot_provenance['geometry_execution'] = {
        'projection_and_accumulation': accumulate_on,
        'geometry_estimation': 'cpu',
        'drift_matching': 'cuda' if device_drift else 'cpu',
        'ring_reference_warps_and_correlations': backend.name if ring_registration is not None else 'unused',
        'drift_peak_acceptance': 'cuda with cpu subpixel solve' if device_drift else 'cpu',
        'alignment_point_correlations': backend.name if config.local_alignment else 'unused',
        'local_reference_prediction': backend.name if config.local_alignment else 'unused',
        'local_residual_inversion': backend.name if config.local_alignment else 'unused',
        'registration_precision': registration_precision,
        'accumulator_precision': 'float64',
    }
    moon_stack, moon_state, moon_placed = _setup_moons(
        source, config, selection, local_selection, local_matcher if config.local_alignment else None,
        poses, ref_pose, anchor_pose, model, restored, snapshot_provenance, on_event, backend.name, h, w, rgb,
        color if bayer else None, read=lambda index: usable_frame(source.read_raw(index)),
        drift=lambda index, frame: frame_drift(index, frame), plane=lambda frame: _alignment_plane(frame, color),
        should_cancel=should_cancel, cancelled=cancelled, grid=grid)

    def moon_score(index, score):
        """A frame's scalar weight for its moon windows: outside the alignment points the global
        frame selection applies."""
        score = score * frame_gain(index)
        if local_selection is not None:
            score = score * float(local_selection.global_mask[int(index)])
        return score

    def add_moons(entries):
        """Accumulate [(index, calibrated frame, drift-corrected pose, scalar weight[, plane])] in the moon windows."""
        if moon_stack is None:
            return
        active = [entry for entry in entries if entry[3] > 0]
        if not active:
            return
        frames = [(int(entry[0]), entry[1],
                   entry[4] if len(entry) > 4 and entry[4] is not None else _alignment_plane(entry[1], color),
                   moon_placed(entry[2]))
                  for entry in active]
        for contribution, entry in zip(moon_stack.contribute_many(frames), active):
            moon_stack.add(contribution, entry[3])

    gpu_accumulator = None
    if accumulate_on == 'cuda':
        if isinstance(model, SaturnSceneModel):
            from planetrecon.backends.torch_saturn import TorchSaturnAccumulator
            gpu_accumulator = TorchSaturnAccumulator((h,w),model,color,accum,weight,
                None,None,globe_weight,ring_weight,ref_pose,grid=grid)
        else:
            from planetrecon.backends.torch_globe import TorchGlobeAccumulator
            gpu_accumulator = TorchGlobeAccumulator((h,w),model,color,accum,weight,
                                                   None,None,grid=grid)
        if n_bins:
            gpu_accumulator.enable_bins(bin_accum, bin_weight)

    def sync_sums(bins=True):
        """Copy the device sums to the host; previews leave the rank-bin sums on the device."""
        nonlocal accum, weight, globe_weight, ring_weight, bin_accum, bin_weight
        if gpu_accumulator is not None:
            sums = gpu_accumulator.download()
            accum, weight = sums[:2]
            if isinstance(model, SaturnSceneModel):
                globe_weight,ring_weight = sums[4:]
            if n_bins and bins:
                bin_accum, bin_weight = gpu_accumulator.download_bins()

    def frame_bins(index, score, device):
        """Fourier weighting's [(accumulator, weight map)] for one frame, or None."""
        if not n_bins:
            return None
        weights = local_selection.bin_weights_tensor if device else local_selection.bin_weights
        return [(2*b + fourier_weights.half(index), score * m) for b, m in weights(int(index))]

    def emit(stage: str, incomplete: bool) -> None:
        nonlocal seq
        if on_event is None:
            return

        def form(result):
            sync_sums(bins=False)  # The preview is the plain weighted mean.
            cov = weight.copy()
            image = _normalise_stack(accum, weight)
            if moon_stack is not None:
                image = moon_stack.composite(image)
            result.image = image
            result.coverage, result.validity = cov, cov > 0
            if isinstance(model, SaturnSceneModel):
                result.layer_coverage = {"globe": globe_weight.copy(), "ring": ring_weight.copy()}

        result = DeferredResult(
            form,
            units=units,
            channel_order=channel_order,
            backend=backend.name,
            precision=backend.precision,
            stage=stage,
            incomplete=incomplete,
            reference_epoch=str(config.reference_epoch_s),
            n_used=n_used,
            n_rejected=n_rejected,
            provenance={
                **snapshot_provenance,
                "device_report": report.__dict__,
                "color_mode": color,
                "baseline_operator_version": C.BASELINE_OPERATOR_VERSION,
                "geometry_operator_version": C.GEOMETRY_OPERATOR_VERSION,
                "source": meta.as_dict(),
                "n_captured": n,
                "reference_index": diagnostics["reference_index"],
                "geometry": diagnostics,
            },
            warnings=list(warnings),
        )
        result.then(complete_bayer_rgb)
        seq += 1
        held = sys.getrefcount(result)
        on_event(
            result,
            {"seq": seq, "n_used": n_used, "n_processed": n_used + n_rejected, "n_total": n, "backend": backend.name},
        )
        if not result.formed and sys.getrefcount(result) > held:
            result.form()

    if config.frame_preselection:
        emit("cache_ready", incomplete=True)
    # Device groups whenever drift is tracked on CUDA and every per-frame step has a batched form.
    grouped = (gpu_planes is not None and gpu_accumulator is not None
               and (selection is not None or not isinstance(model, SaturnSceneModel)))
    # Frames whose output-sized weight maps are on the device together.
    add_frames = max(1, int(FRAME_GROUP / config.drizzle ** 2))

    def stack_group(members):
        """Accumulate (index, calibrated) frames together; returns (used, rejected)."""
        import torch
        indices = [index for index, _ in members]
        frames = [frame for _, frame in members]
        stacked, _, colour_planes, planes = group_planes(frames)
        kept, frame_poses, scores = [], [], []
        for k, (index, (dx, dy)) in enumerate(zip(indices, group_displacements(indices, planes, frames))):
            if not np.isfinite([dx, dy]).all() or max(abs(dx), abs(dy)) > config.max_shift_px:
                continue
            score = max(selection.measurements[index, 0] if selection is not None else
                        laplacian_score(_alignment_plane(frames[k], color)), 1e-12)
            if not np.isfinite(score):
                continue
            kept.append(k)
            frame_poses.append(replace(poses[index], cx=poses[index].cx + dx, cy=poses[index].cy + dy))
            scores.append(score)
        if not kept:
            return 0, len(members)
        weighted = [s * frame_gain(indices[k]) for k, s in zip(kept, scores)]
        chosen = torch.as_tensor(kept, device=stacked.device)
        sample_xy = None
        if config.local_alignment:
            sample_xy = predicted_local_coordinates_batch(local_template_with_support, colour_planes[chosen],
                                                          frame_poses, anchor_pose, renderer.__self__, point_grid)
        covered = []
        for start in range(0, len(kept), add_frames):
            part = slice(start, start + add_frames)
            bins = [frame_bins(indices[k], s, True) for k, s in zip(kept[part], weighted[part])] if n_bins else None
            score = torch.as_tensor(weighted[part], device=stacked.device, dtype=torch.float64)
            if local_selection is not None:
                # Blend of the alignment points that selected each frame, in reference geometry.
                score = score[:, None, None] * torch.stack(
                    [local_selection.weights_tensor(indices[k]) for k in kept[part]])
            covered += gpu_accumulator.add(
                stacked[chosen[part]], frame_poses[part], ref_pose, score, None,
                None if sample_xy is None else tuple(a[part] for a in sample_xy), bins=bins)
        add_moons([(indices[k], frames[k], pose, moon_score(indices[k], s),
                    None if colour_retry else planes[k])
                   for k, pose, s, ok in zip(kept, frame_poses, scores, covered) if ok])
        if frame_quality is not None:
            for k, quality, ok in zip(kept, scores, covered):
                if ok:
                    frame_quality[indices[k]] = quality
        return sum(covered), len(members) - sum(covered)

    order = np.arange(next_index, n)
    if selection is not None:
        order = order[selection.accepted[next_index:]]
    cursor = next_index
    last_checkpoint = time.monotonic()
    dirty = False

    def save_checkpoint():
        nonlocal last_checkpoint, dirty
        sync_sums()
        resume.save(state_checkpoint, state_identity, {
            'accum': accum, 'weight': weight, 'reference': None,
            'demosaic_accum': demosaic_accum, 'demosaic_weight': demosaic_weight,
            'globe_weight': globe_weight, 'ring_weight': ring_weight,
            'bin_accum': bin_accum, 'bin_weight': bin_weight,
            'reference_index': diagnostics['reference_index'],
            'n_used': n_used, 'n_rejected': n_rejected, 'next_index': n_used + n_rejected,
            resume.FRAME_QUALITY: frame_quality,
            'execution_history': execution_history, 'warnings': warnings,
            'centring': centring.state(),
            'moons': moon_state if moon_stack is None else {**moon_state, **moon_stack.state()},
            'moon_accum': None if moon_stack is None else moon_stack.accum,
            'moon_weight': None if moon_stack is None else moon_stack.weight}, geometry=True)
        last_checkpoint, dirty = time.monotonic(), False

    for indices, batch in reader.batches(order, config.batch_frames, should_cancel=should_cancel):
        if cancelled or (should_cancel is not None and should_cancel()):
            cancelled = True
            break
        dirty = True
        members = []
        for local, index in enumerate(indices):
            if should_cancel is not None and should_cancel():
                cancelled = True
                break
            index = int(index)
            n_rejected += index - cursor
            cursor = index + 1
            calibrated = usable_frame(batch[local])
            if calibrated is None:
                n_rejected += 1
                continue
            if transparency is not None:
                # Divided by its transparency and weighted by it, a frame adds what it recorded,
                # so uniformly weighted sums keep their noise, but the weight maps that change
                # with time (spin, limbs, near ring, points, moons) no longer follow the haze.
                calibrated = (calibrated - transparency[1]) / frame_gain(index) + transparency[1]
            if grouped:
                members.append((index, calibrated))
                if len(members) == group:
                    used, rejected = stack_group(members)
                    n_used, n_rejected, members = n_used + used, n_rejected + rejected, []
                continue
            gpu_frame = gpu_planes.upload(calibrated) if gpu_planes is not None else None
            if gpu_frame is not None:
                quality_plane = None
                demo = gpu_planes.demosaic(gpu_frame) if bayer and (colour_retry or config.local_alignment) else None
                plane = gpu_planes.luminance(gpu_frame, demo) if colour_retry else gpu_planes.tracking(gpu_frame)
            else:
                quality_plane = _alignment_plane(calibrated, color)
                demo = demosaic(calibrated) if bayer and (colour_retry or config.local_alignment) else None
                plane = (_alignment_plane(demo, 'RGB')
                         if colour_retry else quality_plane)
            pose = poses[index]
            if ring_registration is not None or track_surface or track_field:
                dx, dy = (sampled_displacements[index] if index in sampled_displacements
                          else required_displacement(index, plane, calibrated, tolerate=True))
            elif track_translation:
                # Predict the anchor before fitting camera translation, so
                # registration does not absorb the selected field rotation.
                dx, dy = translation_shift(index, plane)
            if ring_registration is not None or track_translation or track_surface or track_field:
                if (not np.isfinite([dx, dy]).all() or abs(dx) > config.max_shift_px
                        or abs(dy) > config.max_shift_px):
                    n_rejected += 1
                    continue
                pose = replace(pose, cx=pose.cx + dx, cy=pose.cy + dy)
            layer_labels = None
            if isinstance(model, SaturnSceneModel):
                from scipy.ndimage import binary_erosion, convolve
                from planetrecon.rank import LAPLACIAN_KERNEL

                if gpu_accumulator is not None:
                    score_regions = gpu_accumulator.prepare_source(pose) if selection is None else None
                else:
                    layer_info = model.classify_detector(xg, yg, pose)
                    layer_labels = model.reconstruction_labels(layer_info)
                    source_regions = model.reconstruction_regions(layer_info)
                    score_regions = np.where((layer_info['labels'] == LAYER_GLOBE)
                        & ~(layer_info['on_ring'] & model.low_opening), source_regions, -1)
                if selection is not None:
                    score = max(selection.measurements[index, 0], 1e-12)
                else:
                    # Evaluate real globe texture only where the whole Laplacian
                    # stencil stays in one illumination region; no artificial edge.
                    score_mask = (binary_erosion(score_regions == 1, iterations=2 if bayer else 1)
                                  | binary_erosion(score_regions == 3, iterations=2 if bayer else 1))
                    score_mask[:2] = score_mask[-2:] = False
                    score_mask[:, :2] = score_mask[:, -2:] = False
                    if quality_plane is None:
                        quality_plane = _alignment_plane(calibrated, color)
                    lap = convolve(quality_plane, LAPLACIAN_KERNEL, mode="nearest")
                    score = max(float(np.mean(lap[score_mask] ** 2)), 1e-12) if score_mask.any() else 1e-12
            else:
                if selection is None and quality_plane is None:
                    quality_plane = _alignment_plane(calibrated, color)
                score = max(selection.measurements[index, 0] if selection is not None else laplacian_score(quality_plane), 1e-12)
            if not np.isfinite(score):
                n_rejected += 1
                continue
            quality = score
            score = score * frame_gain(index)
            bins = frame_bins(index, score, gpu_accumulator is not None)
            if local_selection is not None:
                # Blend of the alignment points that selected this frame, in reference geometry.
                score = score * (local_selection.weights_tensor(index) if gpu_accumulator is not None
                                 else local_selection.weights(index))
            sample_xy = None
            # Alignment points with device drift tracking always stack in groups (stack_group).
            if config.local_alignment:
                local_image = (gpu_planes.luminance(gpu_frame, demo).cpu().numpy() if gpu_frame is not None else
                               _alignment_plane(demo,'RGB') if bayer else local_plane(calibrated))
                sample_xy = local_coordinates(local_template_with_support,local_image,
                    pose,anchor_pose,local_render,backend.name == 'cuda',
                    should_cancel=should_cancel,ap_size=config.ap_size,trust=local_trust)
            if gpu_accumulator is not None:
                if gpu_accumulator.add(calibrated if gpu_frame is None else gpu_frame,
                                       pose,ref_pose,score,None,sample_xy,bins=bins):
                    if frame_quality is not None:
                        frame_quality[index] = quality
                    add_moons([(index, calibrated, pose, moon_score(index, quality))])
                    n_used += 1
                else:
                    n_rejected += 1
                continue
            frame_sum, frame_coverage, push = deposit(
                calibrated, pose, sample_xy, layer_info if isinstance(model, SaturnSceneModel) else None)
            scale = score[..., None] if np.ndim(score) == 2 and frame_sum.ndim == 3 else score
            accum += scale * frame_sum
            weight += scale * frame_coverage
            if not np.any(frame_coverage > 0):
                n_rejected += 1
                continue
            for k, m in bins or ():
                m = m[..., None] if frame_sum.ndim == 3 else m
                bin_accum[k] += m * frame_sum
                bin_weight[k] += m * frame_coverage
            if layer_labels is not None:
                _ga, gw = push(ones_hw, layer_labels == LAYER_GLOBE)
                _ra, rw = push(ones_hw, (layer_labels == LAYER_NEAR_RING) | (layer_labels == LAYER_FAR_RING))
                globe_weight += score * gw
                ring_weight += score * rw
            if frame_quality is not None:
                frame_quality[index] = quality
            add_moons([(index, calibrated, pose, moon_score(index, quality))])
            n_used += 1
        if members:
            # Frames read before a cancellation still complete, so the checkpoint stays contiguous.
            used, rejected = stack_group(members)
            n_used, n_rejected = n_used + used, n_rejected + rejected
        cancelled = cancelled or bool(should_cancel is not None and should_cancel())
        if state_checkpoint is not None and (
                cancelled or time.monotonic() - last_checkpoint >= CHECKPOINT_INTERVAL_S):
            save_checkpoint()
        emit("baseline", incomplete=True)
        if cancelled:
            break
    if not cancelled and not (should_cancel is not None and should_cancel()):
        n_rejected += n - cursor
    if state_checkpoint is not None and dirty:
        save_checkpoint()

    cancelled = cancelled or bool(should_cancel is not None and should_cancel())
    if unresolved:
        warnings.append(f'unresolved_tracking: {len(unresolved)} frames whose camera drift could not be tracked '
                        'were rejected')
    sync_sums()
    image = _normalise_stack(accum, weight)
    fourier_detail = None
    if n_bins and n_used:
        image, fourier_detail = fourier_weights.apply(bin_accum, bin_weight, config.fourier_power, config.drizzle)
    if moon_stack is not None:
        image = moon_stack.composite(image)
        snapshot_provenance['moons']['moons'] = moon_stack.provenance()
    provenance = {
        **snapshot_provenance,
        "device_report": report.__dict__,
        "color_mode": color,
        "baseline_operator_version": C.BASELINE_OPERATOR_VERSION,
        "geometry_operator_version": C.GEOMETRY_OPERATOR_VERSION,
        "source": meta.as_dict(),
        "n_captured": n,
        "reference_index": diagnostics["reference_index"],
        "config": config.to_dict(),
        "calibration_mode": (calibration.mode if calibration else "approximate-noise"),
        "geometry": diagnostics,
        "unresolved_tracking": {'frames': len(unresolved), 'indices': sorted(unresolved)[:1000],
                                'policy': 'rejected and reported; the run stops only when no geometry sample besides the anchor can be tracked'},
        "layers": {
            "globe_coverage_mean": float(np.mean(globe_weight)),
            "ring_coverage_mean": float(np.mean(ring_weight)),
        },
    }
    if n_used == 0 and not cancelled:
        raise ValueError("no usable frames remain after rejection")
    from planetrecon.pipeline.baseline import _stack_quality
    if fourier_detail is not None:
        provenance['fourier_weighting'] = fourier_detail
    provenance["stack_quality"] = _stack_quality(source, calibration, config, frame_quality,
                                                 reference_selection, local_selection, fourier_detail is not None)
    result = ReconstructionResult(
        image=image,
        coverage=weight,
        validity=weight > 0,
        units=units,
        channel_order=channel_order,
        backend=backend.name,
        precision=backend.precision,
        stage="final" if not cancelled else "baseline",
        incomplete=cancelled or n_used == 0,
        reference_epoch=str(config.reference_epoch_s),
        n_used=n_used,
        n_rejected=n_rejected,
        provenance=provenance,
        warnings=warnings,
        layer_coverage={"globe": globe_weight, "ring": ring_weight}
        if isinstance(model, SaturnSceneModel) else {},
    )
    complete_bayer_rgb(result)
    result.provenance['centring'] = centring.report(result.image, weight)
    if grid is not None:
        grid.report_gaps(result)
    emit(result.stage, incomplete=result.incomplete)
    return result


def _output_view(plane, model, pose, ref_pose):
    """(image, support) of ``plane``, seen at ``pose``, as the stack shows it at ``ref_pose``.

    Light the model leaves out of the stack (a tracked moon, unresolved rings) has no support.
    """
    stacked = np.stack((np.asarray(plane, dtype=np.float64), np.ones(np.shape(plane))), axis=-1)
    view = render_observed(stacked, model, ref_pose, pose, gain_channels=1)
    image, support = view[..., 0], view[..., 1]
    return np.divide(image, support, out=np.zeros_like(image), where=support > 0), support


def _sky_placement(model, ref_pose):
    """``place(pose)``: the moons.Placement of a drift-corrected frame pose, putting output pixels on
    its detector as the stack maps the sky: turned about the planet's centre by the field-angle
    difference (when the model applies field angles) and moved with the planet's centre."""
    from planetrecon.pipeline.moons import Placement
    field = FieldOnlyModel()
    turns = getattr(model, 'apply_field', True)
    step = 64.
    # Output pixel indices (y, x) about the output centre; detector coordinates are indices + 0.5.
    base = np.array([ref_pose.cy - .5, ref_pose.cx - .5])
    points = base + np.array([[0., 0.], [0., step], [step, 0.]])

    def place(pose):
        frame = pose if turns else replace(pose, field_angle_rad=ref_pose.field_angle_rad)
        x, y, _ = field.src_to_ref(points[:, 1] + .5, points[:, 0] + .5, ref_pose, frame)
        detector = np.stack([np.asarray(y, dtype=np.float64) - .5, np.asarray(x, dtype=np.float64) - .5], 1)
        matrix = np.stack([detector[2] - detector[0], detector[1] - detector[0]], 1) / step
        if np.allclose(matrix, np.eye(2), rtol=0., atol=1e-12):
            matrix = np.eye(2)
        return Placement(matrix, detector[0] - matrix @ points[0])
    return place


def _setup_moons(source, config, selection, local_selection, local_matcher, poses, ref_pose, anchor_pose, model,
                 restored, provenance, on_event, backend_name, h, w, rgb, bayer, *, read, drift, plane,
                 should_cancel=None, cancelled=False, grid=None):
    """(MoonStack or None, its checkpoint state or None, ``place(pose)``) for a motion-model stack.

    Moons are found and calibrated as in ordinary stacking (pipeline.moons), on output pixels:
    each calibration frame is placed by its tracked pose, so the field turn, any capture-set
    orientation offset and the camera drift are those the planet is stacked with. ``read(index)``
    returns the calibrated frame or None, ``drift(index, frame)`` its camera drift (dx, dy) as
    stacking measures it, and ``plane(frame)`` the plane moons are measured on.
    """
    from planetrecon.pipeline import moons as moon_module
    place = _sky_placement(model, ref_pose)
    if cancelled or not config.moon_stacking:
        provenance['moons'] = {'enabled': False}
        return None, None, place
    if config.surface_target:
        # Craters and peaks are compact bright sources too; there is no planet beside the moons.
        provenance['moons'] = {'enabled': True, 'skipped': 'the surface fills the frame'}
        return None, None, place
    if selection is None:
        provenance['moons'] = {'enabled': True, 'skipped': 'needs preprocessing to choose calibration frames'}
        return None, None, place
    times = np.array([p.t_s for p in poses], dtype=np.float64)
    t_out = float(ref_pose.t_s)  # Moons are placed where they were at the output epoch.
    _, real_time = moon_module.frame_times(source)
    channels = 3 if rgb else 1
    if restored is not None and restored.get('moons') is not None:
        stack = moon_module.MoonStack(
            [moon_module.Moon.from_dict(m) for m in restored['moons']['moons']], (h, w), channels, times, t_out,
            bayer=bayer, accum=restored['moon_accum'], weight=restored['moon_weight'],
            counts=restored['moons'].get('counts'), grid=grid)
        summary = restored['moons'].get('summary', {})
    else:
        placements = {}

        def read_placed(index):
            frame = read(index)
            if frame is None:
                return None, None
            if index not in placements:
                dx, dy = drift(index, frame)
                ok = np.isfinite([dx, dy]).all() and max(abs(dx), abs(dy)) <= config.max_shift_px
                pose = poses[index]
                placements[index] = place(replace(pose, cx=pose.cx + dx, cy=pose.cy + dy)) if ok else None
            return plane(frame), placements[index]

        points = ()
        if local_matcher is not None and len(local_matcher.centres):
            # Alignment points lie on the anchor geometry; moons are found on output pixels.
            points = place(anchor_pose).reference(np.asarray(local_matcher.centres, dtype=np.float64))

        def progress(phase, done, total):
            if on_event is not None:
                on_event(SetupProgress, {'phase': phase, 'n_processed': done, 'n_total': total,
                                         'backend': backend_name})

        def check_cancel():
            if should_cancel is not None and should_cancel():
                raise InterruptedError('stack cancelled while finding moons')
        found, summary = moon_module.setup_placed(
            np.flatnonzero(local_selection.global_mask if local_selection is not None else selection.accepted),
            read_placed, times, t_out, real_time=real_time, points=points, point_reach=.75 * config.ap_size,
            progress=progress, check_cancel=check_cancel)
        stack = moon_module.MoonStack(found, (h, w), channels, times, t_out, bayer=bayer, grid=grid)
    state = {**stack.state(), 'summary': summary}
    if not stack.moons:
        stack = None
    provenance['moons'] = {
        'enabled': True, 'version': moon_module.VERSION, 'method': moon_module.METHOD,
        'registration': ('each frame placed by its motion-model pose: field turn about the planet centre '
                         'and camera drift; windows sampled by translation'),
        'time_unit': 's' if real_time else 'frame', **summary,
        'stacked': len(stack.moons) if stack is not None else 0,
        'positions_px': [] if stack is None else stack.positions()}
    return stack, state, place


def _motion_local_quality(matcher, selection, reference_selection, observe, group, anchor_pose, ref_pose, model, *,
                          use_cuda, should_cancel, n_bins=0, grid=None):
    """Per-point local quality with a motion model.

    Points live on the derotated anchor-geometry reference. Each frame is
    ranked at every point's predicted position in that frame; blend weights
    are placed at the points' reference-epoch positions for accumulation.
    ``observe`` returns drift-corrected poses and colour planes for ``group``
    frames at a time (device planes are measured together). With ``n_bins``
    (Fourier weighting) each point's frames are also split into rank bins, and
    ranking runs even when every screened frame is selected.
    """
    from types import SimpleNamespace
    from planetrecon.pipeline.ap_align import LocalQuality, LocalSelection
    screened = np.flatnonzero((reference_selection if reference_selection is not None else selection).accepted)
    count = int(np.count_nonzero(selection.accepted))
    if len(screened) <= count and not n_bins:
        return None, selection
    quality = LocalQuality(matcher, use_cuda=use_cuda)
    rows, cols = matcher.centres[:, 0] + .5, matcher.centres[:, 1] + .5   # pixel-centre coordinates
    scores = np.full((len(screened), len(rows)), -np.inf)
    for begin in range(0, len(screened), group):
        if should_cancel is not None and should_cancel():
            raise InterruptedError('cancelled while measuring local quality')
        part = screened[begin:begin + group]
        measured, planes, centres = [], [], []
        for k, observed in enumerate(observe([int(i) for i in part])):
            if observed is None:
                continue
            pose, plane = observed
            fx, fy, ok = model.src_to_ref(cols, rows, anchor_pose, pose)
            ok &= np.isfinite(fx) & np.isfinite(fy)
            measured.append(begin + k)
            planes.append(plane)
            centres.append(np.column_stack([np.where(ok, fy, rows + pose.cy - anchor_pose.cy) - .5,
                                            np.where(ok, fx, cols + pose.cx - anchor_pose.cx) - .5]))
        if not measured:
            continue
        if use_cuda and len(measured) > 1:
            import torch
            from planetrecon.backends.torch_ap import local_quality_batch
            scores[measured] = local_quality_batch(
                torch.stack([p if torch.is_tensor(p) else torch.as_tensor(p, device='cuda:0', dtype=torch.float64)
                             for p in planes]), np.stack(centres), quality.sigma)
        else:
            for k, plane, c in zip(measured, planes, centres):
                scores[k] = quality.measure_at(plane, c)
    order = np.argsort(-scores, axis=0, kind='stable')[:count]
    chosen = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(chosen, order, True, axis=0)
    chosen &= np.isfinite(scores)
    rx, ry, ok = model.src_to_ref(cols, rows, anchor_pose, ref_pose)
    ok &= np.isfinite(rx) & np.isfinite(ry)
    placed = SimpleNamespace(shape=matcher.shape, spacing=matcher.spacing,
                             centres=np.column_stack([np.where(ok, ry, rows) - .5, np.where(ok, rx, cols) - .5]))
    if grid is not None:
        placed = grid.placed(placed)
    bins = global_bins = None
    if n_bins:
        from planetrecon.pipeline.ap_align import assign_bins
        bins, global_bins = assign_bins(order, chosen, n_bins, selection.accepted, selection.measurements[:, 0])
    local = LocalSelection(placed, chosen, screened, selection.accepted.copy(), bins=bins, global_bins=global_bins)
    return local, replace(selection, accepted=local.frames())


def _reference_pose(poses: list[FramePose], config: ReconstructionConfig) -> FramePose:
    target = float(config.reference_epoch_s)
    # The output epoch is exact; only observed exposures use their midpoints.
    idx = int(np.argmin([abs(p.t_s - target) for p in poses]))
    p = poses[idx]
    return FramePose(
        t_s=target,
        field_angle_rad=float(config.field_angle0_rad),
        cx=p.cx,
        cy=p.cy,
        field_origin=p.field_origin,
        surface_origin=p.surface_origin,
        degeneracy=p.degeneracy,
    )


def freeze_midexposure_error(
    reference: np.ndarray,
    model: SceneModel,
    src_t0: float,
    exposure_s: float,
    ref: FramePose,
    make_pose,
    n_quad: int = 5,
) -> float:
    """Relative L2 between freeze-at-mid-exposure and a J-sample geometry quadrature."""
    from planetrecon.geometry.model import render_observed
    from planetrecon.operators import relative_l2

    mid = src_t0 + 0.5 * float(exposure_s)
    frozen = render_observed(reference, model, make_pose(mid), ref)
    acc = np.zeros_like(frozen)
    for i in range(int(n_quad)):
        t = src_t0 + (i + 0.5) * float(exposure_s) / float(n_quad)
        acc = acc + render_observed(reference, model, make_pose(t), ref)
    quad = acc / float(n_quad)
    mask = np.abs(quad) > 1e-12
    if frozen.ndim == 3:
        mask = np.any(mask, axis=2)
        return relative_l2(frozen[mask], quad[mask])
    return relative_l2(frozen, quad, mask)
