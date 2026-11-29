"""Base orientation of each capture in a set, matched to the reference capture.

Repositioning the camera between captures (recentring, refocusing, a nudge of
the focuser) can turn the planet slightly on the detector even without field
rotation. Before stacking a capture set, each capture's orientation is measured
once against the reference capture and added to its frames' field angles, so
every motion model and tracker sees one consistent sky.

In several windows spread over each capture (the reference capture included), the
best screened frames within a short span (little planetary rotation) are registered
by translation and averaged. One reference image from the reference capture is
predicted at each window's time by the motion model (spin, rings and the known field
rotation), so only the base orientation and a translation remain. Those are fitted
by maximising the normalised correlation over the planet and its rings, with the
model's own field-rotation convention. A capture's offset is its median window turn
less the reference capture's, so the reference image's own error cancels. Image
scale is not fitted: refocusing changes it far less than seeing and noise can measure.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import map_coordinates, shift as ndshift, spline_filter
from scipy.optimize import minimize

from planetrecon.geometry.coords import detector_xy_grids
from planetrecon.geometry.model import FieldOnlyModel, render_observed
from planetrecon.geometry.pose import FramePose
from planetrecon.pipeline.align import phase_correlation_shift, prepare_reference_spectrum

METHOD = 'capture base orientation v2'
WINDOWS = 6          # Windows measured per capture, spread over its duration.
FRAMES = 32          # Best screened frames averaged per window.
WINDOW_S = 60.       # A window's span: little spin blur, even for Jupiter.
SEARCH_DEG = 10.     # Coarse search half-range before the local fit.
COARSE_STEP_DEG = .5
MIN_CORRELATION = .9  # Below this the captures do not show the same planet and rings.
LARGE_TURN_DEG = 3.
CROP_MARGIN_PX = 24  # Beyond the planet's extent: drift between captures and the shift search.


def _windows(selection, times, lo, hi):
    """Up to WINDOWS groups of a member's frames spread over its duration: in each, the best
    FRAMES accepted frames within WINDOW_S of that part's sharpest frame."""
    accepted = np.flatnonzero(selection.accepted[lo:hi]) + lo
    groups = []
    for part in np.array_split(accepted, min(WINDOWS, len(accepted))) if len(accepted) else ():
        quality = selection.measurements[part, 0]
        centre = part[np.argmax(quality)]
        near = part[np.abs(times[part] - times[centre]) <= WINDOW_S / 2]
        groups.append([int(i) for i in near[np.argsort(-selection.measurements[near, 0], kind='stable')[:FRAMES]]])
    return groups


def _read_window(frames, read_plane, should_cancel=None):
    """[(index, plane)] of the usable frames, read in order (sources are not thread-safe)."""
    planes = []
    for index in frames:
        if should_cancel is not None and should_cancel():
            raise InterruptedError('capture orientation cancelled')
        plane = read_plane(index)
        if plane is not None:
            planes.append((index, plane))
    return planes


def _mean_image(planes, reference=None):
    """Translation-registered mean of [(index, plane)] on the first plane (or ``reference``)."""
    images, used = [], []
    ref_spec = None if reference is None else prepare_reference_spectrum(reference)
    for index, plane in planes:
        if reference is None:
            reference = plane
            ref_spec = prepare_reference_spectrum(reference)
        dx, dy = phase_correlation_shift(reference, plane, reference_spectrum=ref_spec)
        if not np.isfinite([dx, dy]).all():
            continue
        images.append(ndshift(plane, (-dy, -dx), order=3, mode='nearest') if dx or dy else plane)
        used.append(index)
    if not images:
        return None, []
    return np.mean(images, axis=0), used


def _fit_turn(predicted, support, target, cx, cy, extent):
    """(angle, dx, dy, correlation, correlation at that shift unturned) taking ``predicted`` onto ``target``.

    ``target``'s frame has field angle ``angle`` and centre (cx+dx, cy+dy) relative to
    ``predicted``'s (angle 0, centre (cx, cy)), in FieldOnlyModel's convention.
    """
    h, w = target.shape
    x, y = detector_xy_grids(h, w)
    margin = 3.
    region = ((np.hypot(x - cx, y - cy) < extent) & (x > margin) & (x < w - margin)
              & (y > margin) & (y < h - margin) & (support > 1 - 1e-9))
    ys, xs = np.nonzero(region)
    if len(ys) < 64:
        return None
    px, py = x[ys, xs], y[ys, xs]
    goal = target[ys, xs] - target[ys, xs].mean()
    goal /= max(np.sqrt(goal @ goal), 1e-300)
    coefficients = spline_filter(predicted, order=3)
    field = FieldOnlyModel()
    reference = FramePose(0., 0., cx, cy)

    def correlation(angle, dx, dy):
        sx, sy, _ = field.src_to_ref(px, py, FramePose(0., angle, cx + dx, cy + dy), reference)
        values = map_coordinates(coefficients, (sy - .5, sx - .5), order=3, mode='nearest', prefilter=False)
        values = values - values.mean()
        return float(values @ goal / max(np.sqrt(values @ values), 1e-300))

    def rotated(angle):
        sx, sy, _ = field.src_to_ref(x, y, FramePose(0., angle, cx, cy), reference)
        return map_coordinates(coefficients, (sy - .5, sx - .5), order=3, mode='nearest', prefilter=False)

    target_spec = prepare_reference_spectrum(target)
    best = None
    for degrees in np.arange(-SEARCH_DEG, SEARCH_DEG + 1e-9, COARSE_STEP_DEG):
        angle = np.radians(degrees)
        dx, dy = phase_correlation_shift(target, rotated(angle), reference_spectrum=target_spec)
        dx, dy = -dx, -dy
        if not np.isfinite([dx, dy]).all():
            continue
        value = correlation(angle, dx, dy)
        if best is None or value > best[0]:
            best = (value, angle, dx, dy)
    if best is None:
        return None
    _, angle, dx, dy = best
    # Turn in pixels at the extent, so all three parameters move comparably.
    scale = max(extent, 1.)
    found = minimize(lambda p: -correlation(p[0] / scale, p[1], p[2]), [angle * scale, dx, dy],
                     method='Powell', options={'xtol': 2e-3, 'ftol': 1e-10, 'maxfev': 2000})
    angle, dx, dy = found.x[0] / scale, found.x[1], found.x[2]
    return float(angle), float(dx), float(dy), -float(found.fun), correlation(0., dx, dy)


def capture_orientations(source, selection, poses, model, anchor_index, anchor_plane, read_plane, *,
                         extent_px, should_cancel=None, threads=1):
    """{'offsets_rad': per-member field-angle offsets, 'report': provenance, 'warnings': [...]}.

    ``poses`` are the frames' poses before any offset; ``read_plane(index)`` returns a
    frame's calibrated registration plane, or None when it is unusable. Every member,
    the reference included, is measured in several windows against one reference image;
    each offset is the difference of medians, so that image's own error cancels.
    """
    times = np.array([p.t_s for p in poses])
    # Everything is measured in a box around the planet (and rings); geometry is relative
    # to the pose centre, so centres move with the box.
    h, w = np.shape(anchor_plane)
    reach = int(np.ceil(extent_px)) + CROP_MARGIN_PX
    centre = poses[anchor_index]
    y0, y1 = max(0, int(centre.cy) - reach), min(h, int(centre.cy) + reach + 1)
    x0, x1 = max(0, int(centre.cx) - reach), min(w, int(centre.cx) + reach + 1)
    full_plane = read_plane

    def read_plane(index):
        plane = full_plane(index)
        return None if plane is None else plane[y0:y1, x0:x1]
    anchor_plane = np.asarray(anchor_plane)[y0:y1, x0:x1]
    cx, cy = centre.cx - x0, centre.cy - y0
    ranges = source.member_ranges()
    names = source.member_names()
    reference_member = int(source.member_of(anchor_index))
    lo, hi = ranges[reference_member]
    accepted = np.flatnonzero(selection.accepted[lo:hi]) + lo
    near = accepted[np.abs(times[accepted] - times[anchor_index]) <= WINDOW_S / 2]
    chosen = [anchor_index, *[int(i) for i in near[np.argsort(-selection.measurements[near, 0], kind='stable')]
                              if i != anchor_index][:FRAMES - 1]]
    reference, used = _mean_image(_read_window(chosen, read_plane, should_cancel), anchor_plane)
    if reference is None:
        raise ValueError(f'capture set: the reference capture {names[reference_member]} has no usable frames')
    ref_pose = FramePose(float(np.mean(times[used])), float(np.mean([poses[i].field_angle_rad for i in used])),
                         cx, cy)
    stacked = np.stack((reference, np.ones_like(reference)), -1)
    def _project_and_fit(pose, image):
        projected = render_observed(stacked, model, pose, ref_pose, gain_channels=1)
        return _fit_turn(projected[..., 0], projected[..., 1], image, cx, cy, extent_px)

    with ThreadPoolExecutor(max(1, int(threads))) as pool:
        # Frames are read here in order; window means, projections and turn fits run on the pool.
        means = [[pool.submit(_mean_image, _read_window(frames, read_plane, should_cancel))
                  for frames in _windows(selection, times, lo, hi)] for lo, hi in ranges]
        fits = []
        for windows in means:
            fits.append([])
            for mean in windows:
                image, chosen = mean.result()
                if image is None:
                    continue
                epoch = float(np.mean(times[chosen]))
                pose = FramePose(epoch, float(np.mean([poses[i].field_angle_rad for i in chosen])), cx, cy)
                fits[-1].append((epoch, len(chosen), pool.submit(_project_and_fit, pose, image)))
        fits = [[(epoch, count, fit.result()) for epoch, count, fit in windows] for windows in fits]
    medians = {}
    members, warnings = [], []
    for k, (lo, hi) in enumerate(ranges):
        entry = {'name': names[k], 'first_frame': lo, 'n_frames': hi - lo}
        found = [(epoch, count, fit) for epoch, count, fit in fits[k] if fit is not None]
        if not found:
            raise ValueError(f'capture set: {names[k]} shares too little of the planet with the reference capture')
        epochs, counts, results = zip(*found)
        angles, dxs, dys, values, unturned = (list(v) for v in zip(*results))
        if max(values) < MIN_CORRELATION:
            raise ValueError(f'capture set: {names[k]} does not match the reference capture '
                             f'(correlation {max(values):.3f}); check that the captures show the same target')
        medians[k] = float(np.median(angles))
        spread = float(1.4826 * np.median(np.abs(np.array(angles) - medians[k]))) if len(angles) > 2 else None
        entry.update(reference=k == reference_member, windows=len(angles), frames_per_window=list(counts),
                     window_epochs_s=list(epochs), window_turn_deg=[float(np.degrees(a)) for a in angles],
                     window_shift_px=[[x, y] for x, y in zip(dxs, dys)], window_correlation=values,
                     window_correlation_unturned_same_shift=unturned,
                     turn_spread_deg=None if spread is None else float(np.degrees(spread)))
        members.append(entry)
    offsets = np.array([medians[k] - medians[reference_member] for k in range(len(ranges))])
    for k, entry in enumerate(members):
        angle = float(offsets[k])
        entry.update(orientation_offset_deg=float(np.degrees(angle)), turn_at_extent_px=float(abs(angle) * extent_px))
        if abs(np.degrees(angle)) >= SEARCH_DEG - COARSE_STEP_DEG:
            raise ValueError(f'capture set: {names[k]} is turned {np.degrees(angle):+.1f}° from the reference '
                             f'capture, at the edge of the ±{SEARCH_DEG:g}° search')
        if abs(np.degrees(angle)) > LARGE_TURN_DEG:
            warnings.append(f'capture_set_large_turn: {names[k]} is turned {np.degrees(angle):+.2f}° from the '
                            'reference capture; check that the camera was not rotated deliberately')
    report = {'method': METHOD, 'reference_member': reference_member, 'members': members,
              'reference_image': {'frames': len(used), 'epoch_s': ref_pose.t_s},
              'windows_per_capture': WINDOWS, 'frames_per_window': FRAMES, 'window_s': WINDOW_S,
              'extent_px': float(extent_px),
              'policy': ('per-capture field-angle offset: median turn of translation-registered best-frame windows '
                         'against one reference image predicted by the motion model, less the reference capture\'s '
                         'median; no scale fit')}
    return {'offsets_rad': offsets, 'report': report, 'warnings': warnings}
