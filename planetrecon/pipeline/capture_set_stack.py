"""Capture sets: each capture stacked alone, then the stacks derotated to the set's epoch and combined.

Moving every frame of a long set straight to one epoch made the motion model hold or drop
frames far from it beside the limb and the near ring, so the mix of captures changed within a
few pixels and sharpening drew arcs and boxes (2026-12-03 Saturn L3, five 6-minute captures
over 30 minutes). Here each capture is stacked at its own midpoint, as when it is opened alone.
Its stack is registered to the reference capture's, its texture derotated to the set's epoch on
the reference capture's grid, and every capture keeps one weight everywhere. Near the limb and
the near ring, whose blurred light stays with the sky, each stack is used as captured,
crossfading to derotated over widths set by that stack's measured blur.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, spline_filter
from scipy.optimize import minimize

METHOD = 'capture stacks derotated to the set epoch and combined v1'
STATE_SCHEMA = 'planetrecon-capture-set-state-1'
# Zone widths in multiples of a stack's limb blur (second moment of the limb's edge profile within
# EDGE_WINDOW_PX): used as captured inside the first, fully derotated beyond the second. Calibrated
# on the 2026-12-03 L3 stacks (blur 6.9-7.0 px; 12-26 px at the limb, 12-24 px at the ring).
LIMB_ZONE = (1.75, 3.75)
RING_ZONE = (1.75, 3.5)
LOWPASS = .45  # Gaussian (x blur) of the brightness a derotated stack takes from its captured one near the limb.
MATCH_MU = (.6, .9)  # That brightness matching fades out between these mu.
EDGE_WINDOW_PX = 15.
DEFAULT_BLUR_PX = 3.
LD_MU_FLOOR = .2


def _smooth(u):
    u = np.clip(u, 0., 1.)
    return u * u * (3. - 2. * u)


def _luma(image):
    return image if image.ndim == 2 else image.mean(-1)


def _member_selection(selection, source, k):
    """Capture ``k``'s part of the set's selection (best-frame cut and scoring kept), in its own frames."""
    if selection is None:
        return None
    lo, hi = source.member_ranges()[k]
    summary = {key: value for key, value in selection.summary.items() if key != 'capture_set'}
    summary['rejected_indices_by_reason'] = {
        name: [int(i) - lo for i in indices if lo <= int(i) < hi]
        for name, indices in selection.summary.get('rejected_indices_by_reason', {}).items()}
    members = selection.summary.get('capture_set', {}).get('members', [])
    if k < len(members):
        summary['statistics'] = members[k]['statistics']
    summary['capture_set_member'] = source.member_names()[k]
    return replace(selection, accepted=selection.accepted[lo:hi].copy(), measurements=selection.measurements[lo:hi],
                   summary=summary, identity=None, digest=None)


def _member_centre(source, config, k, calibration, verify_cache):
    """Capture ``k``'s own measured centre at its motion reference frame, or None."""
    if not config.frame_preselection:
        return None
    from planetrecon.pipeline.capture_set_cache import member_config
    from planetrecon.pipeline.preprocess_cache import load_cache
    chosen, report = load_cache(source.members[k], member_config(source, config, k), calibration, verify=verify_cache)
    if report['status'] != 'ready':
        return None
    suggestions = chosen.summary.get('geometry_estimate', {}).get('suggestions', {})
    if suggestions.get('field_center_x') is None or suggestions.get('field_center_y') is None:
        return None
    return float(suggestions['field_center_x']), float(suggestions['field_center_y'])


def _member_config(source, config, k, start_s, centre, reference):
    """The set's settings for capture ``k`` alone: its own midpoint epoch and centre; times in its own base."""
    from planetrecon.pipeline.capture_set_cache import member_config
    cfg = member_config(source, config, k)
    lo, hi = source.member_ranges()[k]
    changes = {}
    if config.reference_index and lo <= config.reference_index < hi:
        changes['reference_index'] = config.reference_index - lo
    if centre is None and k != reference:
        centre = (None, None)  # Measured on the capture's own reference frame.
    if centre is not None:
        changes.update(field_center_x=centre[0], field_center_y=centre[1])
    dt = start_s + cfg.reference_epoch_s - config.reference_epoch_s
    if config.field_rate_rad_s:
        changes['field_angle0_rad'] = config.field_angle0_rad + config.field_rate_rad_s * dt
    if config.moon_x is not None:
        moved = (0., 0.)
        if centre is not None and centre[0] is not None and config.field_center_x is not None:
            moved = (centre[0] - config.field_center_x, centre[1] - config.field_center_y)
        changes.update(moon_x=config.moon_x + config.moon_vx_px_s * dt + moved[0],
                       moon_y=config.moon_y + config.moon_vy_px_s * dt + moved[1])
    return replace(cfg, **changes)


def _forward(on_event, label, done, total):
    if on_event is None:
        return None

    def event(result, info):
        info = dict(info)
        if result.stage == 'setup':
            info['phase'] = f"{label}: {info.get('phase', '')}"
        else:
            info.update(n_processed=done + info.get('n_processed', 0), n_total=total, capture=label)
        on_event(result, info)
    return event


def _save_state(path, identity, results, should_cancel=None):
    """Finished capture stacks, so a resumed set starts at the next capture."""
    path = Path(path)
    arrays, members = {}, []
    for k, result in results.items():
        arrays.update({f'm{k}__image': result.image, f'm{k}__coverage': result.coverage,
                       f'm{k}__validity': result.validity,
                       **{f'm{k}__layer__{name}': v for name, v in result.layer_coverage.items()}})
        members.append({'index': k, 'result': result.metadata(), 'provenance': result.provenance})
    metadata = json.dumps({'schema': STATE_SCHEMA, 'identity': identity, 'members': members},
                          sort_keys=True, allow_nan=False)
    if should_cancel is not None and should_cancel():
        raise InterruptedError('checkpoint cancelled before publication')
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez_compressed(stream, metadata=metadata, **arrays)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _load_state(path, identity, count, shape):
    from planetrecon.result import ReconstructionResult
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data['metadata']))
        if meta.get('schema') != STATE_SCHEMA or meta.get('identity') != identity:
            raise ValueError('state checkpoint identity/configuration mismatch')
        done = {}
        for entry in meta['members']:
            k, fields = int(entry['index']), dict(entry['result'])
            if not 0 <= k < count or k in done:
                raise ValueError('state checkpoint lists an unknown or repeated capture')
            names = fields.pop('layer_names')
            arrays = {name: data[f'm{k}__{name}'] for name in ('image', 'coverage', 'validity')}
            layers = {n: data[f'm{k}__layer__{n}'] for n in names}
            if (any(a.shape[:2] != shape for a in (*arrays.values(), *layers.values()))
                    or arrays['validity'].dtype != np.bool_
                    or not all(np.isfinite(a).all() for a in (arrays['image'], arrays['coverage'], *layers.values()))):
                raise ValueError('state checkpoint arrays are invalid')
            done[k] = ReconstructionResult(**fields, **arrays, layer_coverage=layers)
            done[k].provenance = entry['provenance']
        return done


def stack_capture_set(source, config, *, calibration=None, on_event=None, should_cancel=None, resume_from=None,
                      state_checkpoint=None, selection=None, cache_status=None, reference_selection=None,
                      verify_cache=True):
    """Stack each capture at its own midpoint, then derotate the stacks to ``config.reference_epoch_s``
    (set time) and combine them (see the module docstring)."""
    from planetrecon.geometry.pose import source_times_s
    from planetrecon.io.readahead import Readahead
    from planetrecon.pipeline.geometry_stack import stack_source_geometry
    names, ranges = source.member_names(), source.member_ranges()
    times, _ = source_times_s(source, cadence_s=config.cadence_s)
    centres = [_member_centre(source, config, k, calibration, verify_cache) for k in range(len(names))]
    from planetrecon.pipeline.capture_set_cache import member_config
    epochs = [float(times[lo]) + member_config(source, config, k).reference_epoch_s
              for k, (lo, _) in enumerate(ranges)]
    reference = int(np.argmin(np.abs(np.array(epochs) - config.reference_epoch_s)))
    configs = [_member_config(source, config, k, float(times[lo]), centres[k], reference)
               for k, (lo, _) in enumerate(ranges)]
    identity = None
    if resume_from is not None or state_checkpoint is not None:
        from planetrecon import resume
        identity = resume.identity(source, config, calibration, should_cancel)
    from planetrecon.pipeline.drizzle import OutputGrid
    shape = OutputGrid(source.frame_shape()[:2], config.drizzle).shape
    results = _load_state(resume_from, identity, len(names), shape) if resume_from is not None else {}
    total, done = source.n_frames(), 0
    for k, member in enumerate(source.members):
        lo, hi = ranges[k]
        if k in results:
            done += hi - lo
            continue
        if results and should_cancel is not None and should_cancel():
            break
        with Readahead(member) as reader:
            result = stack_source_geometry(
                member, configs[k], calibration=calibration,
                on_event=_forward(on_event, f'{names[k]} ({k + 1}/{len(names)})', done, total),
                should_cancel=should_cancel, selection=_member_selection(selection, source, k),
                cache_status=cache_status, reference_selection=_member_selection(reference_selection, source, k),
                reader=reader)
        done += hi - lo
        results[k] = result
        if result.incomplete:
            break
        if state_checkpoint is not None:
            _save_state(state_checkpoint, identity, {j: r for j, r in results.items() if not r.incomplete},
                        should_cancel)
    usable = {k: r for k, r in results.items() if r.n_used > 0}
    if not usable:
        return results[max(results)]
    if reference not in usable:
        reference = min(usable, key=lambda k: abs(epochs[k] - config.reference_epoch_s))
    combined = _combine(source, config, calibration, usable, configs, epochs, reference)
    combined.incomplete = combined.incomplete or len(usable) < len(names) or any(r.incomplete for r in results.values())
    if combined.incomplete:
        combined.stage = 'baseline'
    if on_event is not None:
        preview = replace(combined, provenance=dict(combined.provenance))
        on_event(preview, {'seq': 0, 'n_used': combined.n_used, 'n_processed': done, 'n_total': total,
                           'backend': combined.backend})
    return combined


class _Capture:
    """One capture's stack and where its output pixels lie on the reference stack's grid."""

    def __init__(self, k, result, cfg, epoch, grid):
        self.k, self.result, self.cfg, self.epoch = k, result, cfg, epoch
        geometry = result.provenance['geometry']
        offset = result.provenance.get('centring', {}).get('offset_px') or [0., 0.]
        self.centre = np.array([grid.edges(float(geometry['cx']) - offset[0], 1),
                                grid.edges(float(geometry['cy']) - offset[1], 0)])
        self.angle = float(cfg.field_angle0_rad)
        image = np.asarray(result.image, dtype=np.float64)
        self.channels = [image] if image.ndim == 2 else [image[..., c] for c in range(image.shape[-1])]
        self.coefficients = [spline_filter(c, order=3) for c in self.channels]
        self.luma = spline_filter(_luma(image), order=3)
        valid = np.asarray(result.validity)
        self.valid = (valid if valid.ndim == 2 else valid.all(-1)).astype(np.float64)
        coverage = np.asarray(result.coverage, dtype=np.float64)
        coverage = coverage if coverage.ndim == 2 else coverage.mean(-1)
        support = self.valid > 0
        self.weight = float(np.median(coverage[support])) if support.any() else 0.
        self.shift = np.zeros(2)
        self.turn = 0.
        self.gain = 1.


def _sample(coefficients, x, y, cval=0.):
    """Spline-filtered image at detector coordinates (x, y), pixel centres at + 0.5."""
    return map_coordinates(coefficients, (y - .5, x - .5), order=3, mode='constant', cval=cval, prefilter=False)


def _limb_blur(image, on, clear, scale=1.):
    """Second moment of the limb's edge profile (px): its light falling off across the silhouette."""
    inside = distance_transform_edt(on) - .5
    outside = distance_transform_edt(~on) - .5
    d = np.where(on, -inside, outside)
    window = EDGE_WINDOW_PX * scale
    bins = np.arange(-window - 5, window + 5.5)
    use = clear & (np.abs(d) < bins[-1])
    if use.sum() < 50:
        return None
    index = np.digitize(d[use], bins) - 1
    counts = np.bincount(index, minlength=len(bins))[:len(bins) - 1]
    sums = np.bincount(index, image[use], minlength=len(bins))[:len(bins) - 1]
    centres = bins[:-1] + .5
    keep = counts > 0
    if keep.sum() < len(centres) // 2:
        return None
    profile = np.interp(centres, centres[keep], sums[keep] / counts[keep])
    slope = np.clip(-np.gradient(profile, centres), 0., None)
    near = np.abs(centres) <= window
    total = slope[near].sum()
    if total <= 0:
        return None
    mean = float(np.sum(slope[near] * centres[near]) / total)
    return float(np.sqrt(np.sum(slope[near] * (centres[near] - mean) ** 2) / total))


def _combine(source, config, calibration, results, configs, epochs, reference):
    from planetrecon.geometry.coords import detector_to_sky, detector_xy_grids, rotate_sky, sky_to_detector
    from planetrecon.geometry.globe import body_to_sky, globe_hit
    from planetrecon.geometry.model import select_scene_model
    from planetrecon.geometry.pose import globe_for_config
    from planetrecon.geometry.rings import RingParams
    from planetrecon.pipeline.drizzle import OutputGrid
    from planetrecon.pipeline.provenance import capture_provenance
    from planetrecon.result import ReconstructionResult
    ref = results[reference]
    scale = float(config.drizzle)
    grid = OutputGrid(source.frame_shape()[:2], scale)
    captures = {k: _Capture(k, r, configs[k], epochs[k], grid) for k, r in results.items()}
    base = captures[reference]
    T = float(config.reference_epoch_s)
    height, width = ref.image.shape[:2]
    x, y = detector_xy_grids(height, width)
    sx, sy = detector_to_sky(x, y, *base.centre)
    geometry = ref.provenance['geometry']
    mode = config.geometry_mode
    spinning = mode in ('surface', 'combined', 'saturn') and not config.surface_target and float(
        geometry.get('surface_rate_rad_s') or 0.) != 0.
    radius = float(geometry['radius']) * scale
    on = np.zeros((height, width), dtype=bool)
    ring_distance = None
    globe = model = None
    power = 0.
    if mode in ('surface', 'combined', 'saturn') and not config.surface_target:
        latitude = config.sub_obs_lat_rad
        if latitude is None:
            latitude = (geometry.get('viewing_geometry') or {}).get('sub_obs_lat_rad', 0.) or 0.
        globe = globe_for_config(radius, config.flattening, config.pole_pa_rad, float(latitude),
                                 config.sub_obs_lon0_rad, float(geometry.get('surface_rate_rad_s') or 0.), T)
        fx, fy = rotate_sky(sx, sy, -base.angle)
        lon, lat, on, mu_out, _ = globe_hit(fx, fy, globe, T)
        on = on & (mu_out > 0)
        power = float((geometry.get('limb_darkening') or {}).get('power') or 0.)
        if mode == 'saturn' and geometry.get('rings'):
            rings = RingParams(inner_radius_px=float(geometry['rings']['inner_radius_px']) * scale,
                               outer_radius_px=float(geometry['rings']['outer_radius_px']) * scale,
                               transmission=float(config.ring_transmission))
            model = select_scene_model('saturn', globe, rings=rings)
            if model.edge_on:
                model = None
            else:
                ring_distance = distance_transform_edt(model.front_ring_cover(fx, fy) < .5)

    def blur_of(capture):
        """The capture's limb blur, measured about its own centre where the limb is clear of the rings."""
        if globe is None:
            return None
        u, v = rotate_sky(*detector_to_sky(x, y, *capture.centre), -capture.angle)
        _lon, _lat, inside, m, _ = globe_hit(u, v, globe, T)
        inside = inside & (m > 0)
        clear = np.ones_like(inside)
        if model is not None:
            r = model._ring_plane_coords(u, v)[4]
            ringed = (r > model.rings.inner_radius_px * .85) & (r < model.rings.outer_radius_px * 1.15)
            clear = distance_transform_edt(~ringed) > (EDGE_WINDOW_PX + 10.) * scale
        return _limb_blur(_luma(capture.channels[0] if len(capture.channels) == 1 else
                                np.stack(capture.channels, -1)), inside, clear, scale) if inside.any() else None
    blurs = {k: blur_of(capture) or DEFAULT_BLUR_PX * scale for k, capture in captures.items()}
    reference_luma = _luma(np.asarray(ref.image, dtype=np.float64))
    support = gaussian_filter(reference_luma, 2.) > .05 * np.percentile(reference_luma, 99.9)
    support = distance_transform_edt(~support) < blurs[reference] * 2
    support &= base.valid > 0
    maps = {}
    for k, capture in captures.items():
        static = (sx, sy)
        sigma = blurs[k]
        if spinning:
            gx, gy, visible, mu_k = body_to_sky(lon, lat, globe, capture.epoch)
            spin = on & visible & (mu_k > 0)
            gx, gy = rotate_sky(gx, gy, base.angle)
            spun = (np.where(spin, gx, sx), np.where(spin, gy, sy))
            near = np.minimum(np.where(spin, mu_k, 0.), mu_out).clip(0., 1.)
            depth = radius * (1. - np.sqrt(1. - near ** 2))
            z = np.where(spin, 1. - _smooth((depth - LIMB_ZONE[0] * sigma) / ((LIMB_ZONE[1] - LIMB_ZONE[0]) * sigma)), 1.)
            if ring_distance is not None:
                ringed = 1. - _smooth((ring_distance - RING_ZONE[0] * sigma) / ((RING_ZONE[1] - RING_ZONE[0]) * sigma))
                z = np.maximum(z, ringed)
            ratio = np.where(spin, (np.clip(mu_out, LD_MU_FLOOR, 1.) / np.clip(mu_k, LD_MU_FLOOR, 1.)) ** power, 1.)
            match = np.where(spin, 1. - _smooth((near - MATCH_MU[0]) / (MATCH_MU[1] - MATCH_MU[0])), 0.)
            masked = spin & (ring_distance > 1. if ring_distance is not None else True)
            maps[k] = dict(static=static, spun=spun, z=z, ratio=ratio, match=match, mask=masked.astype(float),
                           sigma=sigma)
        else:
            maps[k] = dict(static=static, spun=static, z=np.ones((height, width)), ratio=1., match=0.,
                           mask=np.zeros((height, width)), sigma=sigma)

    def coordinates(capture, which, shift, turn):
        u, v = rotate_sky(*maps[capture.k][which], turn)
        return sky_to_detector(u, v, *(capture.centre + shift))

    def view(capture, coefficients, shift, turn):
        m = maps[capture.k]
        static = _sample(coefficients, *coordinates(capture, 'static', shift, turn))
        if np.all(m['z'] >= 1.):
            return static, static
        spun = _sample(coefficients, *coordinates(capture, 'spun', shift, turn)) * m['ratio']
        return static, spun

    extent = max(radius, 1.)
    reference_static, reference_spun = view(base, base.luma, np.zeros(2), 0.)
    reference_image = maps[reference]['z'] * reference_static + (1. - maps[reference]['z']) * reference_spun
    for k, capture in captures.items():
        if k == reference:
            continue
        z = maps[k]['z']
        # Rings pin both shift and turn; Saturn's bands barely pin a shift along them, so with rings
        # the fit uses only light that does not spin (rings, the limb zone, the halo), else the planet.
        use = support & (z >= .999) & (maps[reference]['z'] >= .999) if model is not None else support
        target, z = reference_image[use], z[use]

        def cost(p, capture=capture, z=z, use=use, target=target):
            static, spun = view(capture, capture.luma, p[:2], p[2] / extent)
            image = z * static[use] + (1. - z) * spun[use]
            a = float(image @ target) / max(float(image @ image), 1e-30)
            return float(np.sum((a * image - target) ** 2))
        # Field rotation between the captures' epochs turns their stacks; the fit starts from it.
        start = np.array([0., 0., float(geometry.get('field_rate_rad_s') or 0.) * (capture.epoch - base.epoch) * extent])
        fit = minimize(cost, start, method='Nelder-Mead',
                       options={'xatol': 1e-3, 'fatol': 1e-12, 'maxiter': 400,
                                'initial_simplex': start + np.array([[0, 0, 0], [.5, 0, 0], [0, .5, 0], [0, 0, .5]])})
        capture.shift, capture.turn = np.array(fit.x[:2]), float(fit.x[2] / extent)
    # Each capture's texture, its brightness matched near the limb to its captured light.
    sums = weights = 0.
    layers = {}
    report = []
    for k, capture in captures.items():
        m = maps[k]
        planes = []
        for coefficients in capture.coefficients:
            static, spun = view(capture, coefficients, capture.shift, capture.turn)
            if np.any(m['match']):
                width_lp = max(1., LOWPASS * m['sigma'])
                mask = m['mask']
                held = np.maximum(gaussian_filter(mask, width_lp), 1e-12)
                full = np.where(mask > 0, spun, static)
                fix = (gaussian_filter(static * mask, width_lp) / held) / np.maximum(
                    gaussian_filter(full * mask, width_lp) / held, 1e-12)
                fix = np.where(np.isfinite(fix) & (fix > 0), fix, 1.)
                spun = spun * (1. + m['match'] * (fix - 1.))
            planes.append(m['z'] * static + (1. - m['z']) * spun)
        image = planes[0] if len(planes) == 1 else np.stack(planes, -1)
        v_static = map_coordinates(capture.valid, tuple(np.array(c) - .5 for c in coordinates(
            capture, 'static', capture.shift, capture.turn)[::-1]), order=1, mode='constant', cval=0.)
        v_spun = map_coordinates(capture.valid, tuple(np.array(c) - .5 for c in coordinates(
            capture, 'spun', capture.shift, capture.turn)[::-1]), order=1, mode='constant', cval=0.)
        valid = np.clip(m['z'] * v_static + (1. - m['z']) * v_spun, 0., 1.)
        valid = np.where(valid > .999, 1., valid * (valid > .5))
        luma = _luma(image)
        use = support & (valid > 0) & (base.valid > 0)
        capture.gain = 1. if k == reference else float(
            np.sum(luma[use] * reference_luma[use]) / max(float(np.sum(luma[use] ** 2)), 1e-30))
        if not np.isfinite(capture.gain) or capture.gain <= 0:
            raise ValueError(f'{source.member_names()[k]} does not overlap the reference capture\'s stack')
        image = image * capture.gain
        weight = capture.weight / capture.gain * valid
        weight = weight * _moon_holes(capture, captures, base, (height, width))
        w = weight if image.ndim == 2 else weight[..., None]
        sums = sums + w * image
        weights = weights + w
        for name, layer in capture.result.layer_coverage.items():
            moved = map_coordinates(np.asarray(layer, dtype=np.float64) if np.ndim(layer) == 2 else
                                    np.asarray(layer, dtype=np.float64).mean(-1),
                                    tuple(np.array(c) - .5 for c in coordinates(
                                        capture, 'static', capture.shift, capture.turn)[::-1]),
                                    order=1, mode='constant', cval=0.)
            layers[name] = layers.get(name, 0.) + moved
        a = luma[use] * capture.gain
        b = reference_luma[use]
        correlation = float(np.corrcoef(a, b)[0, 1]) if use.sum() > 2 else None
        report.append({'name': source.member_names()[k], 'reference': k == reference,
                       'epoch_s': round(capture.epoch, 3), 'offset_from_epoch_s': round(capture.epoch - T, 3),
                       'frames_stacked': int(capture.result.n_used), 'frames_rejected': int(capture.result.n_rejected),
                       'weight': capture.weight / capture.gain, 'brightness_scale': capture.gain,
                       'shift_px': [round(float(v), 4) for v in capture.shift],
                       'orientation_offset_deg': float(np.degrees(capture.turn)),
                       'correlation': correlation, 'blur_px': round(m['sigma'], 3),
                       'captured_within_px': {'limb': round(LIMB_ZONE[0] * m['sigma'], 2),
                                              'near_ring': round(RING_ZONE[0] * m['sigma'], 2)
                                              if ring_distance is not None else None},
                       'derotated_beyond_px': {'limb': round(LIMB_ZONE[1] * m['sigma'], 2),
                                               'near_ring': round(RING_ZONE[1] * m['sigma'], 2)
                                               if ring_distance is not None else None},
                       'stack_quality': capture.result.provenance.get('stack_quality'),
                       'warnings': list(capture.result.warnings)})
    held = weights if np.ndim(weights) == 2 else weights[..., 0]
    image = np.divide(sums, weights, out=np.zeros_like(sums), where=weights > 0)
    image, moon_report, moon_weight = _composite_moons(image, captures, base, T)
    coverage = held + moon_weight
    validity = coverage > 0
    ref_coverage = np.asarray(ref.coverage)
    if ref_coverage.ndim == 3:
        coverage = np.repeat(coverage[..., None], ref_coverage.shape[-1], -1)
        validity = np.repeat(validity[..., None], ref_coverage.shape[-1], -1)
    provenance = {**ref.provenance}
    provenance.update(capture_provenance(source, config, calibration))
    provenance['config'] = config.to_dict()
    provenance['reference_index'] = int(source.member_ranges()[reference][0] + ref.provenance['reference_index'])
    provenance['geometry'] = {**ref.provenance['geometry'], 'reference_epoch_s': T}
    provenance['geometry']['capture_set'] = {
        'method': METHOD, 'reference_member': reference, 'output_epoch_s': T,
        'policy': ('each capture stacked at its own midpoint; stacks registered to the reference capture by '
                   'translation and turn on the derotated planet and rings; texture derotated by the spin, '
                   'used as captured near the limb and the near ring (zones in multiples of the stack\'s limb '
                   'blur), crossfading; limb darkening L(mu) = mu ** power moved with the texture; each '
                   'capture one weight (its median sample weight) everywhere'),
        'zones_blur_multiples': {'limb': list(LIMB_ZONE), 'near_ring': list(RING_ZONE),
                                 'limb_brightness_lowpass': LOWPASS, 'brightness_matching_mu': list(MATCH_MU)},
        'limb_darkening_power': power,
        'members': report}
    provenance['moons'] = {**provenance.get('moons', {}), 'capture_set': moon_report}
    provenance['stack_quality'] = _set_quality([c.result for c in captures.values()])
    provenance['execution_history'] = sorted({h for c in captures.values()
                                              for h in c.result.provenance.get('execution_history', [])})
    warnings = []
    shared = set.intersection(*(set(c.result.warnings) for c in captures.values()))
    for k, capture in captures.items():
        warnings.extend(w if w in shared else f'{source.member_names()[k]}: {w}' for w in capture.result.warnings)
    return ReconstructionResult(
        image=image, coverage=coverage, validity=validity, units=ref.units, channel_order=ref.channel_order,
        backend=ref.backend, precision=ref.precision, stage='final', incomplete=False,
        reference_epoch=str(T), n_used=sum(c.result.n_used for c in captures.values()),
        n_rejected=sum(c.result.n_rejected for c in captures.values()), provenance=provenance,
        warnings=list(dict.fromkeys(warnings)), layer_coverage=layers)


def _set_quality(results):
    """``stack_quality.summarise``'s summary for the set: counts summed over captures, qualities weighted
    by frames, SNR root-sum-square (each capture's stack is independent)."""
    summaries = [r.provenance.get('stack_quality') or {} for r in results]
    frames = [int(s.get('frames_stacked', r.n_used)) for s, r in zip(summaries, results)]
    total = sum(frames)
    weighting = list(dict.fromkeys(s.get('weighting', 'linear quality') for s in summaries))
    out = {'frames_stacked': total, 'weighting': weighting[0] if len(weighting) == 1 else ', '.join(weighting),
           'method': 'capture set: counts summed over captures, qualities weighted by frames, SNR root-sum-square'}
    if not total or not all('quality' in s for s in summaries):
        return out

    def weighted(values, counts):
        return float(sum(c * v for c, v in zip(counts, values)) / max(sum(counts), 1))
    q = [s['quality'] for s in summaries]
    quality = {'mean': weighted([v['mean'] for v in q], frames),
               'weighted_mean': weighted([v['weighted_mean'] for v in q], frames),
               'minimum': min(v['minimum'] for v in q), 'maximum': max(v['maximum'] for v in q)}
    if all('screened_frames' in v for v in q):
        screened = [v['screened_frames'] for v in q]
        quality.update(screened_frames=int(sum(screened)),
                       screened_mean=weighted([v['screened_mean'] for v in q], screened))
    out['quality'] = quality
    out['effective_frames'] = float(sum(s['effective_frames'] for s in summaries))
    effective = out['effective_frames']
    if all(s.get('alignment_points') for s in summaries):
        points = [s['alignment_points'] for s in summaries]

        def summed(key):
            return {stat: float(sum(p[key][stat] for p in points)) for stat in ('median', 'minimum', 'maximum')}
        out['alignment_points'] = {
            'points': max(p['points'] for p in points), 'frames_per_point': summed('frames_per_point'),
            'effective_frames': summed('effective_frames'),
            'weighted_quality': {stat: weighted([p['weighted_quality'][stat] for p in points], frames)
                                 for stat in ('median', 'minimum', 'maximum')}}
        effective = out['alignment_points']['effective_frames']['median']
    out['snr_gain'] = float(np.sqrt(effective))
    if all('estimated_snr' in s for s in summaries):
        out['estimated_snr'] = float(np.sqrt(sum(s['estimated_snr'] ** 2 for s in summaries)))
        out['single_frame'] = {'snr': out['estimated_snr'] / out['snr_gain'],
                               'origin': "the captures' combined SNR over the set's SNR gain"}
    return out


def _moons(capture, captures, base):
    """Capture's moons: (position on the reference grid as (y, x) indices, window radius, drift px/s (y, x))."""
    from planetrecon.geometry.coords import detector_to_sky, rotate_sky, sky_to_detector
    detail = (capture.result.provenance.get('moons') or {}).get('moons') or []
    found = []
    for moon in detail:
        if 'output_position_px' not in moon or 'window_radius_px' not in moon:
            continue
        py, px = moon['output_position_px']
        u, v = detector_to_sky(px + .5, py + .5, *(capture.centre + capture.shift))
        u, v = rotate_sky(u, v, -capture.turn)
        x, y = sky_to_detector(u, v, *base.centre)
        found.append((np.array([float(y) - .5, float(x) - .5]), float(moon['window_radius_px']),
                      np.array(moon.get('drift_px_s') or [0., 0.], dtype=float), np.array([py, px], dtype=float)))
    return found


def _disc(shape, centre, radius):
    yy, xx = np.indices(shape, dtype=np.float64)
    d = np.hypot(yy - centre[0], xx - centre[1])
    return 1. - _smooth((d - .6 * radius) / max(.4 * radius, 1.))


def _moon_holes(capture, captures, base, shape):
    """1 outside the capture's own moon windows (its moons are placed at the epoch separately), 0 inside."""
    keep = np.ones(shape)
    for position, radius, _drift, _own in _moons(capture, captures, base):
        keep = np.minimum(keep, 1. - _disc(shape, position, radius))
    return keep


def _composite_moons(image, captures, base, epoch):
    """Each moon's windows from every capture that stacked it, moved to its position at ``epoch``."""
    entries = []
    for k, capture in captures.items():
        for position, radius, drift, own in _moons(capture, captures, base):
            entries.append((k, position + drift * (epoch - capture.epoch), radius, own))
    shape = image.shape[:2]
    weight_total = np.zeros(shape)
    if not entries:
        return image, [], weight_total
    clusters = []
    for entry in entries:
        for cluster in clusters:
            if np.hypot(*(cluster[0][1] - entry[1])) < max(3., .5 * max(cluster[0][2], entry[2])):
                cluster.append(entry)
                break
        else:
            clusters.append([entry])
    out = np.array(image, copy=True)
    report = []
    for cluster in clusters:
        weights = [captures[k].weight / captures[k].gain for k, *_ in cluster]
        centre = sum(w * e[1] for w, e in zip(weights, cluster)) / max(sum(weights), 1e-30)
        radius = max(e[2] for e in cluster)
        sums = 0.
        held = np.zeros(shape)
        for w, (k, _position, _radius, own) in zip(weights, cluster):
            capture = captures[k]
            yy, xx = np.indices(shape, dtype=np.float64)
            rows, cols = yy - centre[0] + own[0], xx - centre[1] + own[1]
            planes = [map_coordinates(c, (rows, cols), order=3, mode='constant', cval=0., prefilter=False)
                      for c in capture.coefficients]
            window = (planes[0] if len(planes) == 1 else np.stack(planes, -1)) * capture.gain
            mask = _disc(shape, centre, radius) * w
            sums = sums + (mask if window.ndim == 2 else mask[..., None]) * window
            held = held + mask
        blend = _disc(shape, centre, radius)
        moon = np.divide(sums, held if image.ndim == 2 else held[..., None], out=np.zeros_like(out),
                         where=(held if image.ndim == 2 else held[..., None]) > 0)
        b = blend if image.ndim == 2 else blend[..., None]
        out = out * (1. - b) + moon * b
        weight_total = weight_total + held
        report.append({'output_position_px': [round(float(v), 3) for v in centre], 'window_radius_px': radius,
                       'captures': [int(k) for k, *_ in cluster]})
    return out, report, weight_total
