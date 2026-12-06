"""Moons beside the planet: found, tracked and stacked on their own positions.

Moons lie tens of arcseconds from the planet, beyond the patch of sky whose
seeing tilt the planet's registration removes. Each frame tilts them by its
own amount (about 0.3" rms per axis on a 16" telescope), and they drift along
their orbits by a pixel or more in a few minutes. Registered with the planet
they blur to about twice their size.

A calibration pass over up to MOON_FRAMES frames, spread through the
selection, stacks a detection image with the planet's global registration
and finds compact sources whose windows stay clear of the planet's glow and
of the alignment points. In the same frames each moon's position is a
Gaussian-weighted centroid. A straight line (a quadratic for long captures)
through its positions relative to the planet gives its orbital drift; the
scatter about it is seeing tilt plus centroid noise. The noise is measured
by placing copies of the brightest moon's profile, at each moon's
brightness, in clear sky and finding them again. Sources fixed on the
detector while the planet moves (hot pixels) are dropped.

While stacking, each frame's moon position is the drift model, plus the
tilt its well-measured neighbours predict for it (their noise is not its
noise), plus the share k = s^2 / (s^2 + n^2) of the rest of its own
deviation, s^2 being the seeing variance the neighbours do not predict and
n^2 the noise variance. A bright moon follows its measured tilt (k near 1);
a moon whose centroid cannot beat its noise follows its drift and its
neighbours, so noise cannot choose positions and sharpen itself into a
false point. A small window round each moon is accumulated with the
frame's weight, then replaces the planet-registered moon in the result at
its position at the output epoch, feathered at the window edge;
neighbouring moons share their windows along the line halfway between them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from functools import lru_cache

import numpy as np
from scipy.ndimage import affine_transform, distance_transform_edt, gaussian_filter, maximum_filter, median_filter

VERSION = 1
METHOD = ('compact sources clear of the glow found on a planet-registered stack of calibration frames; '
          'Gaussian-weighted centroids each frame; polynomial drift relative to the planet, plus the tilt '
          'predicted from well-measured neighbours, plus the share seeing^2/(seeing^2+noise^2) of the rest '
          'of each frame\'s own deviation, noise measured on copies of the brightest moon injected into clear '
          'sky; windows stacked with the frame weights and feathered in at the output epoch')
MOON_FRAMES = 400  # frames that find the moons and calibrate their tracks
MIN_MEASURED = 30  # measured positions a moon needs before it is stacked
DETECTION_SNR = 10.  # detection-image peak over the sky noise
GLOW_FRACTION = .02  # smooth background over the sky, as a fraction of the planet's brightness
MAX_MOONS = 16
QUADRATIC_S = 600.  # captures at least this long fit curved tracks
OUTLIER_SIGMA = 4.  # a deviation beyond this many standard deviations is not a moon position
NEIGHBOUR_SOFTNESS = 1.5  # px; width of the hand-over between neighbouring moons


@dataclass(frozen=True)
class Placement:
    """Where a frame puts reference (output) pixels on its detector: ``detector = matrix @ ref + offset``,
    positions (y, x). The planet's registration as a translation, or, with a motion model, the
    sky's field turn about the planet's centre and the camera drift."""
    matrix: np.ndarray
    offset: np.ndarray

    @classmethod
    def of(cls, shift):
        """A Placement as is; a global shift (sx, sy) as a translation."""
        if isinstance(shift, Placement):
            return shift
        return cls(np.eye(2), np.array([float(shift[1]), float(shift[0])]))

    @property
    def translation(self):
        return bool(np.array_equal(self.matrix, np.eye(2)))

    def detector(self, ref):
        """Detector positions (..., 2) of reference positions (..., 2)."""
        return np.asarray(ref, dtype=np.float64) @ self.matrix.T + self.offset

    def reference(self, detector):
        return (np.asarray(detector, dtype=np.float64) - self.offset) @ np.linalg.inv(self.matrix).T

    def to_reference_vector(self, vector):
        """A detector displacement (..., 2) as a reference displacement."""
        return np.asarray(vector, dtype=np.float64) @ np.linalg.inv(self.matrix).T


@dataclass
class Moon:
    """One moon: drift model relative to the planet and its stacking state."""
    y: float  # Output position (reference pixels) at the output epoch.
    x: float
    sigma: float  # Centroid weighting Gaussian, px.
    half: int  # Centroid window half-size, px.
    coef_y: list  # Polynomial in (t - t_out), highest power first, for the position relative to the planet.
    coef_x: list
    gain: float  # Share of a frame's own deviation from the neighbours' prediction that is followed.
    detail: dict = field(default_factory=dict)
    # Tilt shared with well-measured moons: {index of that moon: [coefficient y, coefficient x]}
    # predicting this moon's deviation from its drift from theirs.
    coupling: dict = field(default_factory=dict)

    def relative(self, t):
        return np.polyval(self.coef_y, t), np.polyval(self.coef_x, t)

    def as_dict(self):
        return {'y': self.y, 'x': self.x, 'sigma': self.sigma, 'half': self.half,
                'coef_y': list(self.coef_y), 'coef_x': list(self.coef_x), 'gain': self.gain,
                'detail': self.detail, 'coupling': {str(k): list(v) for k, v in self.coupling.items()}}

    @classmethod
    def from_dict(cls, data):
        return cls(float(data['y']), float(data['x']), float(data['sigma']), int(data['half']),
                   [float(v) for v in data['coef_y']], [float(v) for v in data['coef_x']],
                   float(data['gain']), dict(data.get('detail', {})),
                   {int(k): [float(v[0]), float(v[1])] for k, v in data.get('coupling', {}).items()})


def frame_times(source):
    """Seconds from the first frame, and whether they are real times (else frame numbers)."""
    ticks = source.timestamps()
    n = source.n_frames()
    if ticks is not None and len(ticks) == n and n > 1:
        t = (np.asarray(ticks, dtype=np.float64) - float(ticks[0])) * source.timestamp_scale_s()
        if np.isfinite(t).all() and t[-1] > 0 and np.all(np.diff(t) >= 0):
            return t, True
    return np.arange(n, dtype=np.float64), False


def spread(indices, count):
    indices = np.asarray(indices)
    if len(indices) > count:
        indices = indices[np.linspace(0, len(indices) - 1, count).round().astype(int)]
    return indices


@lru_cache(maxsize=32)
def _offsets(half):
    offsets = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float64)
    offsets.flags.writeable = False
    return offsets


@lru_cache(maxsize=32)
def _border_fit(half):
    """(border mask, least-squares operator) of the plane fitted to a window's border."""
    yy, xx = _offsets(half)
    border = np.maximum(np.abs(yy), np.abs(xx)) > half - 3
    design = np.stack([np.ones(border.sum()), yy[border], xx[border]], 1)
    operator = np.linalg.pinv(design)
    border.flags.writeable = operator.flags.writeable = False
    return border, operator


def centroid(plane, cy, cx, sigma, half, parity=None, *, origin=(0, 0), shape=None):
    """Gaussian-weighted centroid (y, x) near (cy, cx), or None.

    A plane fitted to the window's border removes sky and glow gradients.
    ``parity`` 0 or 1 uses only pixels whose (row + column) has that parity.
    ``plane`` may be a crop of a frame of ``shape`` whose pixel (0, 0) is the
    frame's ``origin`` (row, column); coordinates stay those of the frame.
    """
    h, w = plane.shape if shape is None else shape
    iy, ix = int(round(cy)), int(round(cx))
    if iy - half < 0 or ix - half < 0 or iy + half >= h or ix + half >= w:
        return None
    oy, ox = origin
    win = np.asarray(plane[iy - half - oy:iy + half + 1 - oy, ix - half - ox:ix + half + 1 - ox], dtype=np.float64)
    y, x = centroids(win[None], np.array([cy - iy]), np.array([cx - ix]), sigma, half, parity)
    return None if np.isnan(y[0]) else (iy + y[0], ix + x[0])


def centroids(windows, y0, x0, sigma, half, parity=None):
    """``centroid`` of many (2 half + 1)-square windows at once: offsets (y, x) from each window's
    centre, starting from (y0, x0); NaN where a centroid fails."""
    win = np.asarray(windows, dtype=np.float64)
    yy, xx = _offsets(half)
    border, operator = _border_fit(half)
    coef = win[:, border] @ operator.T
    win = win - (coef[:, 0, None, None] + coef[:, 1, None, None] * yy + coef[:, 2, None, None] * xx)
    if parity is not None:
        win = win * ((yy + xx) % 2 == parity)
    y0, x0 = np.array(y0, dtype=np.float64), np.array(x0, dtype=np.float64)
    active = np.arange(len(win))
    failed = np.zeros(len(win), bool)
    inv_2s2 = 1. / (2. * sigma * sigma)
    for _ in range(8):
        if not len(active):
            break
        ya, xa = y0[active], x0[active]
        g = win[active] * np.exp(-((yy - ya[:, None, None]) ** 2 + (xx - xa[:, None, None]) ** 2) * inv_2s2)
        f = g.sum(axis=(1, 2))
        bad = ~(f > 0)
        safe = np.where(f > 0, f, 1.)
        y1 = (g * yy).sum(axis=(1, 2)) / safe
        x1 = (g * xx).sum(axis=(1, 2)) / safe
        bad |= (np.abs(y1) > half - 2) | (np.abs(x1) > half - 2)
        if bad.any():
            failed[active[bad]] = True
        good = ~bad
        if not good.any():
            break
        keep = active[good]
        y1g, x1g = y1[good], x1[good]
        done = (np.abs(y1g - y0[keep]) < 1e-3) & (np.abs(x1g - x0[keep]) < 1e-3)
        y0[keep], x0[keep] = y1g, x1g
        active = keep[~done]
    return np.where(failed, np.nan, y0), np.where(failed, np.nan, x0)


def _shifted(plane, dy, dx):
    """``plane`` moved by (dy, dx) with bilinear weights and zero outside: SciPy's order-one
    ``shift`` (``prefilter=False``, ``mode='grid-constant'``), and its support, from four slices."""
    h, w = plane.shape
    out, support = np.zeros_like(plane, dtype=np.float64), np.zeros((h, w))
    iy, ix = int(np.floor(-dy)), int(np.floor(-dx))
    fy, fx = -dy - iy, -dx - ix
    for oy, wy in ((iy, 1 - fy), (iy + 1, fy)):
        for ox, wx in ((ix, 1 - fx), (ix + 1, fx)):
            y0, y1, x0, x1 = max(0, -oy), min(h, h - oy), max(0, -ox), min(w, w - ox)
            if wy * wx == 0 or y1 <= y0 or x1 <= x0:
                continue
            out[y0:y1, x0:x1] += (wy * wx) * plane[y0 + oy:y1 + oy, x0 + ox:x1 + ox]
            support[y0:y1, x0:x1] += wy * wx
    return out, support


def _placed(plane, placement):
    """``plane`` resampled onto reference pixels by ``placement`` (bilinear, zero outside), and its
    support; a translation is ``_shifted``."""
    if placement.translation:
        return _shifted(plane, -placement.offset[0], -placement.offset[1])
    plane = np.asarray(plane, dtype=np.float64)
    moved = affine_transform(plane, placement.matrix, placement.offset, order=1, mode='constant', cval=0.)
    support = affine_transform(np.ones_like(plane), placement.matrix, placement.offset, order=1,
                               mode='constant', cval=0.)
    return moved, support


def pull(plane, sy, sx, radius, cy, cx):
    """Bilinear window (2r+1 square) whose pixel (i, j) samples ``plane`` at (oy+i+sy, ox+j+sx).

    The window origin is (round(cy) - r, round(cx) - r). None when the samples
    leave the frame. ``plane`` may carry a trailing channel axis.
    """
    n = 2 * radius + 1
    fy, fx = round(cy) - radius + sy, round(cx) - radius + sx
    iy, ix = int(np.floor(fy)), int(np.floor(fx))
    dy, dx = fy - iy, fx - ix
    if iy < 0 or ix < 0 or iy + n >= plane.shape[0] or ix + n >= plane.shape[1]:
        return None
    c = np.asarray(plane[iy:iy + n + 1, ix:ix + n + 1], dtype=np.float64)
    return ((1 - dy) * ((1 - dx) * c[:-1, :-1] + dx * c[:-1, 1:])
            + dy * ((1 - dx) * c[1:, :-1] + dx * c[1:, 1:]))


def _fwhm(image, y, x, half):
    """Equivalent-circle FWHM of a source after removing a border plane."""
    iy, ix = int(round(y)), int(round(x))
    win = np.asarray(image[iy - half:iy + half + 1, ix - half:ix + half + 1], dtype=np.float64)
    yy, xx = _offsets(half)
    border, operator = _border_fit(half)
    coef = operator @ win[border]
    win = win - (coef[0] + coef[1] * yy + coef[2] * xx)
    peak = win[half - 2:half + 3, half - 2:half + 3].max()
    if not peak > 0:
        return None
    return float(2 * np.sqrt(np.count_nonzero(win > peak / 2) / np.pi))


def detect(image, coverage, *, points=(), point_reach=0., edge=0):
    """Compact sources clear of the planet's glow.

    Returns (accepted, excluded, blank): lists of dicts, and the (y, x) of
    the clear sky farthest from any source, the glow and the field edge.
    """
    image = np.asarray(image, dtype=np.float64)
    h, w = image.shape
    small = image[::2, ::2]
    background = np.repeat(np.repeat(median_filter(small, size=21, mode='nearest'), 2, 0), 2, 1)[:h, :w]
    sky = float(np.median(image[coverage]))
    level = float(np.percentile(image[coverage], 99.9)) - sky
    if not level > 0:
        return [], [], None
    glow = background - sky >= GLOW_FRACTION * level
    clear = coverage & ~glow
    residual = gaussian_filter(image - background, 1.5)
    values = residual[clear]
    if values.size < 100:
        return [], [], None
    noise = 1.4826 * float(np.median(np.abs(values - np.median(values))))
    if not noise > 0:
        return [], [], None
    sources = maximum_filter(residual > 3 * noise, size=31)
    room = distance_transform_edt(np.pad(clear & ~sources, 1))[1:-1, 1:-1]
    blank = np.unravel_index(int(np.argmax(room)), room.shape)
    blank = (int(blank[0]), int(blank[1])) if room[blank] > 24 else None
    peaks = (residual == maximum_filter(residual, size=15)) & (residual > DETECTION_SNR * noise) & coverage
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    accepted, excluded = [], []
    for y, x in sorted(zip(*np.nonzero(peaks)), key=lambda p: -residual[p]):
        snr = float(residual[y, x] / noise)
        record = {'y': int(y), 'x': int(x), 'snr': round(snr, 1)}
        if glow[y, x]:
            # The planet, its rings and anything in their glow keep the planet's registration.
            if image[y, x] - sky < .5 * level:
                excluded.append({**record, 'reason': "in the planet's glow"})
            continue
        if len(points) and np.hypot(*(points - (y, x)).T).min() < point_reach:
            excluded.append({**record, 'reason': 'within reach of an alignment point'})
            continue
        half = 20
        if y < half + edge or x < half + edge or y >= h - half - edge or x >= w - half - edge:
            excluded.append({**record, 'reason': 'too close to the frame edge'})
            continue
        fwhm = _fwhm(image, y, x, half)
        if fwhm is None or fwhm < 1.:
            excluded.append({**record, 'reason': 'not a resolved point (hot pixel or noise)'})
            continue
        reach = max(half, window_radius(fwhm))
        if glow[max(y - reach, 0):y + reach + 1, max(x - reach, 0):x + reach + 1].any():
            excluded.append({**record, 'reason': "its window reaches the planet's glow"})
            continue
        if (y < reach + edge or x < reach + edge or y >= h - reach - edge or x >= w - reach - edge
                or not coverage[y - reach:y + reach + 1, x - reach:x + reach + 1].all()):
            excluded.append({**record, 'reason': 'too close to the edge of the stacked field'})
            continue
        accepted.append({**record, 'fwhm_px': round(fwhm, 2)})
    return accepted[:MAX_MOONS], excluded, blank


def window_radius(fwhm):
    """Stacking window half-size: covers the planet-registered moon's halo."""
    return int(max(12, np.ceil(2 * fwhm)))


def _robust_fit(t, v, degree):
    keep = np.isfinite(v)
    coef = np.zeros(degree + 1)
    for _ in range(4):
        if keep.sum() <= degree + 2:
            break
        coef = np.polyfit(t[keep], v[keep], degree)
        r = v - np.polyval(coef, t)
        scale = 1.4826 * np.median(np.abs(r[keep]))
        if not scale > 0:
            break
        keep = np.isfinite(v) & (np.abs(r) < OUTLIER_SIGMA * scale)
    return coef, keep


def _flat(window, half):
    """``window`` less a plane fitted to its border."""
    yy, xx = _offsets(half)
    border, operator = _border_fit(half)
    coef = operator @ window[border]
    return window - (coef[0] + coef[1] * yy + coef[2] * xx)


def _clipped_variance(residual):
    """Per-axis variance of (n, 2) residuals within OUTLIER_SIGMA robust deviations."""
    residual = residual[np.isfinite(residual).all(1)]
    if len(residual) < MIN_MEASURED:
        return None
    scale = 1.4826 * np.median(np.abs(residual - np.median(residual, 0)), 0)
    keep = (np.abs(residual - np.median(residual, 0)) <= OUTLIER_SIGMA * np.maximum(scale, 1e-9)).all(1)
    return residual[keep].var(0)


def calibrate(candidates, frames, t_out, *, blank=None, real_time=True, seed=0):
    """Moons from candidates and calibration frames.

    ``frames()`` yields (time, global shift (sx, sy) or Placement, plane) afresh on every
    call; it is read twice: to track the moons, then to measure how far
    centroids stray on noise alone. For that a copy of the brightest moon's
    profile, at each moon's own brightness, is placed in clear sky at
    ``blank`` (y, x) in each frame. Without a blank spot the noise is taken
    from the centroids of the two halves of a checkerboard. Returns (moons,
    dropped) where dropped lists candidates too faint to track.
    """
    if not candidates:
        return [], []
    for c in candidates:
        c['sigma'] = float(np.clip(c['fwhm_px'] / 4, 1.5, 8.))
        c['half'] = int(max(8, np.ceil(4 * c['sigma']) + 3))
    max_half = max(c['half'] for c in candidates)
    capture_margin = 2 * max_half + 2
    blank_crops = [] if blank is not None else None
    blank_missed = False
    tracks = [[] for _ in candidates]
    profiles = [np.zeros((2 * c['half'] + 1,) * 2) for c in candidates]
    counts = np.zeros(len(candidates))
    times = []
    detected = [[] for _ in candidates]  # Detector positions, for the hot-pixel test.
    for t, shift, plane in frames():
        times.append(t)
        if blank is not None:
            by, bx = blank
            if (by - capture_margin >= 0 and bx - capture_margin >= 0
                    and by + capture_margin < plane.shape[0] and bx + capture_margin < plane.shape[1]):
                blank_crops.append(np.array(
                    plane[by - capture_margin:by + capture_margin + 1, bx - capture_margin:bx + capture_margin + 1],
                    dtype=np.float64, copy=True))
            else:
                blank_missed = True
        place = Placement.of(shift)
        for k, c in enumerate(candidates):
            start = place.detector((c['y'], c['x']))
            full = centroid(plane, start[0], start[1], c['sigma'], c['half'])
            if full is None:
                tracks[k].append((np.nan,) * 6)
                detected[k].append((np.nan, np.nan))
                continue
            even = centroid(plane, *full, c['sigma'], c['half'], parity=0)
            odd = centroid(plane, *full, c['sigma'], c['half'], parity=1)
            # Half-centroid differences measure noise; their axes are the reference axes too.
            halves = ((*place.to_reference_vector(even), *place.to_reference_vector(odd))
                      if even is not None and odd is not None else (np.nan,) * 4)
            tracks[k].append((*place.reference(full), *halves))
            detected[k].append(full)
            window = pull(plane, full[0], full[1], c['half'], 0, 0)
            if window is not None:
                profiles[k] += window
                counts[k] += 1
    times = np.asarray(times, dtype=np.float64) - t_out
    span = float(np.ptp(times)) if len(times) else 0.
    degree = 2 if real_time and span >= QUADRATIC_S else 1
    fits, dropped = [], []
    for k, c in enumerate(candidates):
        track = np.asarray(tracks[k], dtype=np.float64).reshape(-1, 6)
        measured = np.isfinite(track[:, 0])
        if measured.sum() < MIN_MEASURED or counts[k] < MIN_MEASURED:
            dropped.append({'y': c['y'], 'x': c['x'], 'snr': c['snr'],
                            'reason': f'measured in {int(measured.sum())} of {len(track)} calibration frames'})
            continue
        coef_y, keep_y = _robust_fit(times, track[:, 0], degree)
        coef_x, keep_x = _robust_fit(times, track[:, 1], degree)
        keep = keep_y & keep_x
        # A moon moves across the detector with the planet; a hot pixel or
        # sensor defect stays put while the planet moves past it.
        on_detector = np.asarray(detected[k], dtype=np.float64).reshape(-1, 2)
        if keep.sum() >= MIN_MEASURED and (np.sum(on_detector[keep].var(0))
                                           < .5 * np.sum(track[keep, :2].var(0))):
            dropped.append({'y': c['y'], 'x': c['x'], 'snr': c['snr'],
                            'reason': 'fixed on the detector (hot pixel or sensor defect)'})
            continue
        residual = np.stack([track[keep, 0] - np.polyval(coef_y, times[keep]),
                             track[keep, 1] - np.polyval(coef_x, times[keep])], 1)
        profile = _flat(profiles[k] / counts[k], c['half'])
        fits.append({'k': k, 'c': c, 'track': track, 'keep': keep, 'coef': (coef_y, coef_x),
                     'scatter': residual.var(0), 'profile': profile, 'flux': float(profile.sum())})
    noise = {}
    usable = [f for f in fits if f['flux'] > 0]
    if blank is not None and usable:
        # The brightest moon's own stack on its measured positions is the profile
        # every moon is injected with, scaled to that moon's flux.
        brightest = max(usable, key=lambda f: f['c']['snr'])
        template = brightest['profile'] / brightest['flux']
        th = brightest['c']['half']
        margin = max(f['c']['half'] for f in usable) + th + 2
        rng = np.random.default_rng(seed)
        if blank_missed:
            by, bx = blank
            bases = []
            for _, _, plane in frames():
                if by - margin < 0 or bx - margin < 0 or by + margin >= plane.shape[0] or bx + margin >= plane.shape[1]:
                    continue
                bases.append(np.asarray(plane[by - margin:by + margin + 1, bx - margin:bx + margin + 1], dtype=np.float64))
        else:
            pad = capture_margin - margin
            bases = [crop[pad:pad + 2 * margin + 1, pad:pad + 2 * margin + 1] if pad else crop
                     for crop in blank_crops]
        if bases:
            # Preserve per-frame, per-moon RNG draw order for reproducible noise calibration.
            starts = {f['k']: [] for f in usable}
            for _ in bases:
                for f in usable:
                    starts[f['k']].append(rng.normal(0., np.sqrt(f['scatter'])))
            base_stack = np.stack(bases)
            psize = 2 * margin + 1
            for f in usable:
                half = f['c']['half']
                st = np.asarray(starts[f['k']], dtype=np.float64)
                cy = margin + st[:, 0]
                cx = margin + st[:, 1]
                iy = np.rint(cy).astype(np.int64)
                ix = np.rint(cx).astype(np.int64)
                valid = (iy - half >= 0) & (ix - half >= 0) & (iy + half < psize) & (ix + half < psize)
                e = np.full((len(bases), 2), np.nan, dtype=np.float64)
                if valid.any():
                    injected = base_stack[valid].copy()
                    injected[:, margin - th:margin + th + 1, margin - th:margin + th + 1] += f['flux'] * template
                    n_win = 2 * half + 1
                    viy, vix = iy[valid], ix[valid]
                    wins = np.empty((len(viy), n_win, n_win), dtype=np.float64)
                    for idx_w, (wy0, wx0) in enumerate(zip(viy - half, vix - half)):
                        wins[idx_w] = injected[idx_w, wy0:wy0 + n_win, wx0:wx0 + n_win]
                    ry, rx = centroids(wins, cy[valid] - viy, cx[valid] - vix, f['c']['sigma'], half)
                    e[valid, 0] = viy + ry - margin
                    e[valid, 1] = vix + rx - margin
                variance = _clipped_variance(e)
                if variance is not None:
                    noise[f['k']] = (float(np.mean(variance)), 'injected copies of the brightest moon in clear sky')
    # Deviations from each drift model; tilt shared with well-measured moons
    # predicts each moon's deviation without its own noise.
    deviation = np.full((len(times), len(fits), 2), np.nan)
    variances, methods = [], []
    for i, f in enumerate(fits):
        track, keep, (coef_y, coef_x) = f['track'], f['keep'], f['coef']
        deviation[keep, i, 0] = track[keep, 0] - np.polyval(coef_y, times[keep])
        deviation[keep, i, 1] = track[keep, 1] - np.polyval(coef_x, times[keep])
        if f['k'] in noise:
            variance, method = noise[f['k']]
        else:
            split = np.isfinite(track[:, 2]) & keep
            difference = np.stack([track[split, 2] - track[split, 4], track[split, 3] - track[split, 5]], 1)
            # Each half has twice the full centroid's noise variance; their difference four times.
            halves = _clipped_variance(difference)
            variance, method = ((float(np.mean(f['scatter'])), 'no clear sky to measure it: treated as all noise')
                                if halves is None else (float(np.mean(halves)) / 4, 'checkerboard half centroids'))
        variances.append(variance)
        methods.append(method)
    alone = [max(float(np.mean(f['scatter'])) - v, 0.) for f, v in zip(fits, variances)]
    trusted = [i for i in range(len(fits)) if alone[i] > variances[i]]  # Seeing dominates their noise.
    moons = []
    for i, f in enumerate(fits):
        c, track, keep, (coef_y, coef_x) = f['c'], f['track'], f['keep'], f['coef']
        scatter, variance = float(np.mean(f['scatter'])), variances[i]
        others = [j for j in trusted if j != i]
        coupling, explained = {}, 0.
        if others:
            rows = np.isfinite(deviation[:, [i] + others, :]).all((1, 2))
            if rows.sum() >= MIN_MEASURED + 2 * len(others):
                betas = []
                for axis in range(2):
                    x = deviation[rows][:, others, axis]
                    y = deviation[rows, i, axis]
                    x, y = x - x.mean(0), y - y.mean()
                    beta = np.linalg.lstsq(x, y, rcond=None)[0]
                    betas.append(beta)
                    explained += float(np.var(x @ beta)) / 2
                coupling = {j: [float(betas[0][n]), float(betas[1][n])] for n, j in enumerate(others)}
        residual_seeing = max(scatter - variance - explained, 0.)
        gain = residual_seeing / (residual_seeing + variance) if residual_seeing + variance > 0 else 0.
        y, x = float(np.polyval(coef_y, 0.)), float(np.polyval(coef_x, 0.))
        unit, scale = ('px_per_min', 60.) if real_time else ('px_per_1000_frames', 1000.)
        moons.append(Moon(y, x, c['sigma'], c['half'], coef_y.tolist(), coef_x.tolist(), float(gain), {
            'detected_at': [c['y'], c['x']], 'detection_snr': c['snr'],
            'planet_registered_fwhm_px': c['fwhm_px'],
            f'drift_{unit}': [round(float(coef_y[-2]) * scale, 4), round(float(coef_x[-2]) * scale, 4)],
            'track_degree': degree,
            'calibration_frames': int(len(track)), 'measured_frames': int(keep.sum()),
            'seeing_jitter_px': round(float(np.sqrt(max(scatter - variance, 0.))), 3),
            'centroid_noise_px': round(float(np.sqrt(variance)), 3),
            'noise_measurement': methods[i],
            'shared_with_neighbours_px': round(float(np.sqrt(explained)), 3),
            'gain': round(float(gain), 3)}, coupling))
    # Coupling indices refer to positions in ``fits``; those are the moons' positions too.
    return moons, dropped


class MoonStack:
    """Per-moon windows accumulated on each moon's own position."""

    def __init__(self, moons, shape, channels, times, t_out, *, bayer=None, accum=None, weight=None,
                 counts=None, grid=None):
        """``grid`` (``drizzle.OutputGrid``): windows are its output pixels; moons stay in capture pixels."""
        self.grid, self.scale = grid, 1. if grid is None else grid.scale
        self.moons = list(moons)
        self.times, self.t_out = times, float(t_out)
        self.bayer = bayer
        self.shape = tuple(shape[:2])
        fwhm = max([m.detail.get('planet_registered_fwhm_px', 6.) for m in self.moons] or [6.])
        self.radius = int(np.ceil(window_radius(fwhm) * self.scale))
        n = 2 * self.radius + 1
        tail = () if channels == 1 else (channels,)
        self.window_shape = (n, n) + tail
        size = (len(self.moons),) + self.window_shape
        self.accum = np.zeros(size) if accum is None else accum
        self.weight = np.zeros(size) if weight is None else weight
        counts = counts or {}
        self.followed = np.array(counts.get('followed', [0] * len(self.moons)), dtype=np.int64)
        self.modelled = np.array(counts.get('modelled', [0] * len(self.moons)), dtype=np.int64)
        self.masks = self._masks()

    def position(self, moon):
        """A moon's output pixel (y, x)."""
        return (moon.y, moon.x) if self.grid is None else (self.grid.output(moon.y, 0), self.grid.output(moon.x, 1))

    def positions(self):
        """Provenance known before stacking."""
        return [{'output_position_px': [round(v, 3) for v in self.position(m)],
                 'planet_registered_fwhm_px': m.detail.get('planet_registered_fwhm_px')} for m in self.moons]

    def _origin(self, moon):
        y, x = self.position(moon)
        return int(round(y)) - self.radius, int(round(x)) - self.radius

    def _masks(self):
        r = self.radius
        yy, xx = _offsets(r)
        masks = []
        for k, moon in enumerate(self.moons):
            oy, ox = self._origin(moon)
            gy, gx = yy + oy + r, xx + ox + r
            y, x = self.position(moon)
            d = np.hypot(gy - y, gx - x)
            u = np.clip((.95 * r - d) / (.25 * r), 0., 1.)
            mask = u * u * (3 - 2 * u)
            for j, other in enumerate(self.moons):
                oy, ox = self.position(other)
                if j != k and np.hypot(oy - y, ox - x) < 2 * r:
                    dj = np.hypot(gy - oy, gx - ox)
                    mask = mask / (1 + np.exp(-(dj - d) / (NEIGHBOUR_SOFTNESS * self.scale)))
            masks.append(mask)
        return np.asarray(masks)

    def contribute(self, index, calibrated, plane, shift):
        """Per-moon (window, weight, own tilt followed) of one frame; windows leaving the frame are None."""
        return self.contribute_many([(index, calibrated, plane, shift)])[0]

    def contribute_many(self, frames):
        """``contribute`` for [(index, calibrated, plane, shift)]; device planes' windows are copied together."""
        plan = self.plan([(index, shift) for index, _, _, shift in frames], frames[0][2].shape[:2])
        planes = [plane for _, _, plane, _ in frames]
        if hasattr(planes[0], 'cpu'):
            import torch
            flat = self.device_windows(torch.stack(planes), plan).cpu().numpy()
        else:
            flat = self.host_windows(planes, plan)
        return self.follow([calibrated for _, calibrated, _, _ in frames], plan, flat)

    def plan(self, frames, shape):
        """Predicted detector positions (G, M, 2) of every moon in frames [(index, global shift (x, y)
        or Placement)] and, per moon, its centroid windows' top-left corners (G, 2) and whether they
        fit in ``shape``. The frames' placements come last."""
        t = np.array([self.times[index] - self.t_out for index, _ in frames])
        places = [Placement.of(s) for _, s in frames]
        relative = np.stack([np.stack(moon.relative(t), -1) for moon in self.moons], 1)
        predicted = np.stack([place.detector(rows) for place, rows in zip(places, relative)])
        boxes = []
        for k, moon in enumerate(self.moons):
            centre = np.array([[int(round(v)) for v in point] for point in predicted[:, k]]).reshape(-1, 2)
            inside = ((centre - moon.half >= 0) & (centre + moon.half < np.array(shape))).all(axis=1)
            boxes.append((centre - moon.half, inside))
        return predicted, boxes, places

    def device_windows(self, planes, plan, upload=None):
        """Every fitting centroid window of device planes (G, h, w), flattened by moon, then frame:
        one gather. ``upload(array)`` optionally moves the gather indices to the device."""
        import torch
        G, h, w = planes.shape
        index = []
        for moon, (corner, inside) in zip(self.moons, plan[1]):
            span = np.arange(2 * moon.half + 1)
            for f, (y, x) in zip(np.flatnonzero(inside), corner[inside]):
                index.append((f * h + y + span)[:, None] * w + (x + span)[None, :])
        if not index:
            return torch.zeros(0, dtype=torch.float64, device=planes.device)
        index = np.concatenate([i.ravel() for i in index]).astype(np.int64)
        index = upload(index) if upload is not None else torch.as_tensor(index, device=planes.device)
        return planes.reshape(-1)[index].to(torch.float64)

    def host_windows(self, planes, plan):
        """``device_windows`` for NumPy planes."""
        parts = []
        for moon, (corner, inside) in zip(self.moons, plan[1]):
            n = 2 * moon.half + 1
            parts += [np.asarray(planes[f][y:y + n, x:x + n], dtype=np.float64).ravel()
                      for f, (y, x) in zip(np.flatnonzero(inside), corner[inside])]
        return np.concatenate(parts) if parts else np.zeros(0)

    def follow(self, calibrated, plan, flat):
        """Per frame, per moon (window, weight, own tilt followed) from the centroid windows ``flat``."""
        predicted, boxes, places = plan
        G, M = predicted.shape[:2]
        turned = not all(place.translation for place in places)
        if turned:
            matrices = np.stack([place.matrix for place in places])
            inverses = np.linalg.inv(matrices)
        measured = np.full((G, M, 2), np.nan)
        start = 0
        for k, (moon, (corner, inside)) in enumerate(zip(self.moons, boxes)):
            n, count = 2 * moon.half + 1, int(inside.sum())
            if not count:
                continue
            windows = flat[start:start + count * n * n].reshape(count, n, n)
            start += count * n * n
            centre = corner[inside] + moon.half
            y, x = centroids(windows, predicted[inside, k, 0] - centre[:, 0], predicted[inside, k, 1] - centre[:, 1],
                             moon.sigma, moon.half)
            deviation = np.stack([centre[:, 0] + y, centre[:, 1] + x], -1) - predicted[inside, k]
            if turned:
                # Drift, neighbours and gains were calibrated on reference axes.
                deviation = np.einsum('fij,fj->fi', inverses[inside], deviation)
            limit = OUTLIER_SIGMA * (moon.detail.get('seeing_jitter_px', 0.) ** 2
                                     + moon.detail.get('centroid_noise_px', 0.) ** 2) ** .5 + 1.
            ok = np.isfinite(deviation).all(axis=1) & (np.hypot(*deviation.T) <= limit)
            rows = np.flatnonzero(inside)[ok]
            measured[rows, k] = deviation[ok]
        followed = np.isfinite(measured).all(axis=2)
        known = np.where(followed[..., None], measured, 0.)
        out = [[None] * M for _ in range(G)]
        for k, moon in enumerate(self.moons):
            shared = np.zeros((G, 2))
            for j, beta in moon.coupling.items():
                shared += np.asarray(beta) * known[:, j]
            move = shared + np.where(followed[:, k, None], moon.gain * (known[:, k] - shared), 0.)
            if turned:
                move = np.einsum('fij,fj->fi', matrices, move)
            # The window is sampled by translation: a compact moon turns by the frame's small
            # field turn about its own centre, which does not move it.
            sy = predicted[:, k, 0] + move[:, 0] - moon.y
            sx = predicted[:, k, 1] + move[:, 1] - moon.x
            for f, (add, wt) in enumerate(self._windows(calibrated, moon, sy, sx)):
                out[f][k] = (add, wt, bool(followed[f, k]))
        return out

    def _windows(self, calibrated, moon, sy, sx):
        """Each frame's (window, weight) of ``moon`` at sampling shifts (sy, sx) (G,); (None, None) where
        the window leaves the frame. Bayer frames give each colour's CFA samples and their sites, pulled
        bilinearly (``detector.cfa_accumulate`` restricted to the window, with cached colour masks)."""
        r = self.radius
        n = 2 * r + 1
        if self.grid is not None:
            return [self._drizzled(frame, moon, y, x) for frame, y, x in zip(calibrated, sy, sx)]
        fy, fx = round(moon.y) - r + sy, round(moon.x) - r + sx
        iy, ix = np.floor(fy).astype(int), np.floor(fx).astype(int)
        out = [(None, None)] * len(sy)
        keep = [f for f in range(len(sy)) if iy[f] >= 0 and ix[f] >= 0 and iy[f] + n < calibrated[f].shape[0]
                and ix[f] + n < calibrated[f].shape[1]]
        if not keep:
            return out
        crops = np.stack([np.asarray(calibrated[f][iy[f]:iy[f] + n + 1, ix[f]:ix[f] + n + 1], dtype=np.float64)
                          for f in keep])
        dy, dx = (fy - iy)[keep], (fx - ix)[keep]
        if self.bayer is not None:
            masks = np.stack([self._cfa_masks(n + 1, iy[f] % 2, ix[f] % 2) for f in keep])
            crops = crops[..., None] * masks
        shape = (-1,) + (1,) * (crops.ndim - 1)
        dy, dx = dy.reshape(shape), dx.reshape(shape)

        def bilinear(c):
            return ((1 - dy) * ((1 - dx) * c[:, :-1, :-1] + dx * c[:, :-1, 1:])
                    + dy * ((1 - dx) * c[:, 1:, :-1] + dx * c[:, 1:, 1:]))
        add = bilinear(crops)
        wt = bilinear(masks) if self.bayer is not None else np.ones_like(add)
        for j, f in enumerate(keep):
            out[f] = (add[j], wt[j])
        return out

    def _drizzled(self, frame, moon, sy, sx):
        y, x = (self.grid.capture(origin + np.arange(2 * self.radius + 1.), axis) + shift
                for axis, (origin, shift) in enumerate(zip(self._origin(moon), (sy, sx))))
        if any(not p[0] >= 0 or p[-1] >= size - 1 for p, size in zip((y, x), frame.shape)):
            return None, None
        masks = None
        if self.bayer is not None:
            from planetrecon.pipeline.local_align import _cfa_masks
            masks = _cfa_masks(frame.shape, self.bayer)
        return self.grid.sample(np.asarray(frame), y[:, None], x[None, :], masks)

    def _cfa_masks(self, size, py, px):
        """(size, size, 3) colour masks of a window whose origin has row and column parity (py, px)."""
        cache = self.__dict__.setdefault('_mask_cache', {})
        key = (size, py, px)
        if key not in cache:
            from planetrecon.detector import CHANNEL_INDEX, cfa_labels
            labels = cfa_labels(size, size, self.bayer, (px, py))
            cache[key] = np.stack([labels == c for c in sorted(CHANNEL_INDEX, key=CHANNEL_INDEX.get)],
                                  -1).astype(np.float64)
        return cache[key]

    def add(self, contributions, score):
        for k, (add, wt, followed) in enumerate(contributions):
            if add is None or not score > 0:
                continue
            self.accum[k] += score * add
            self.weight[k] += score * wt
            if followed:
                self.followed[k] += 1
            else:
                self.modelled[k] += 1

    def composite(self, image):
        """``image`` with each moon's own stack feathered in at its output position."""
        if not self.moons:
            return image
        out = np.array(image, copy=True)
        r = self.radius
        for k, moon in enumerate(self.moons):
            oy, ox = self._origin(moon)
            region = out[oy:oy + 2 * r + 1, ox:ox + 2 * r + 1]
            if region.shape[:2] != self.window_shape[:2]:
                continue
            w = self.weight[k]
            stacked = np.divide(self.accum[k], w, out=np.zeros_like(w), where=w > 0)
            mask = self.masks[k] if region.ndim == 2 else self.masks[k][..., None]
            mask = np.where(w > 0, mask, 0.)
            region[...] = region * (1 - mask) + stacked * mask
        return out

    def provenance(self):
        moons = []
        for k, moon in enumerate(self.moons):
            w = self.weight[k]
            plane = np.divide(self.accum[k], w, out=np.zeros_like(w), where=w > 0)
            if plane.ndim == 3:
                plane = plane.mean(-1)
            fwhm = _fwhm(plane, self.radius, self.radius, min(int(round(20 * self.scale)), self.radius)) if w.any() else None
            moons.append({**moon.detail, 'output_position_px': [round(v, 3) for v in self.position(moon)],
                          'stacked_fwhm_px': None if fwhm is None else round(fwhm / self.scale, 2),
                          'frames_following_measured_tilt': int(self.followed[k]),
                          'frames_on_drift_model': int(self.modelled[k]),
                          'window_radius_px': self.radius,
                          'drift_px_s': [round(float(np.polyval(np.polyder(c), 0.)) * self.scale, 6)
                                         if len(c) > 1 else 0. for c in (moon.coef_y, moon.coef_x)]})
        return moons

    def state(self):
        return {'moons': [m.as_dict() for m in self.moons], 'radius': self.radius,
                'counts': {'followed': self.followed.tolist(), 'modelled': self.modelled.tolist()}}


def setup(indices, read, correlate, reference, max_shift, times, t_out, *, real_time=True,
          points=(), point_reach=0., progress=None, check_cancel=None, plan=None, known_shifts=None,
          offset=(0., 0.)):
    """Find and calibrate moons from up to MOON_FRAMES of ``indices``, registered by translation.

    ``read(index)`` returns (measurement plane as a NumPy array, registration
    plane for ``correlate``). ``plan`` (optional) is told each pass's reading
    order first, e.g. to read ahead. Shifts are limited to ``max_shift`` about ``offset``
    (``centring.Centring.offset``). Returns (moons, summary).
    """
    cached = {} if known_shifts is None else {int(k): v for k, v in known_shifts.items()}

    def place(index):
        plane, registration = read(index)
        if index in cached:
            s = cached[index]
        else:
            s = correlate(reference, registration)
            cached[index] = s
        if s is None or not np.all(np.isfinite(s)) or max(
                abs(float(v) - o) for v, o in zip(s, offset)) > max_shift:
            return plane, None
        return plane, Placement.of((float(s[0]), float(s[1])))
    return setup_placed(indices, place, times, t_out, real_time=real_time, points=points,
                        point_reach=point_reach, progress=progress, check_cancel=check_cancel, plan=plan)


def setup_placed(indices, read, times, t_out, *, real_time=True, points=(), point_reach=0., progress=None,
                 check_cancel=None, plan=None):
    """``setup`` with ``read(index)`` returning (measurement plane, Placement or None when the
    frame's registration failed): the planet's registration by any motion model."""
    plan = plan or (lambda order: None)
    indices = spread(indices, MOON_FRAMES)
    shifts = {}
    accum = support = None
    plan(indices)
    for step, index in enumerate(indices):
        if check_cancel is not None:
            check_cancel()
        plane, s = read(int(index))
        if progress is not None:
            progress('Finding moons', step + 1, len(indices))
        if s is None:
            continue
        shifts[int(index)] = s
        moved, cover = _placed(plane, s)
        if accum is None:
            accum, support = moved, cover
        else:
            accum += moved
            support += cover
    summary = {'calibration_frames': len(shifts), 'output_epoch_s' if real_time else 'output_epoch_frame': t_out}
    if len(shifts) < MIN_MEASURED:
        return [], {**summary, 'skipped': 'too few registered calibration frames'}
    image = np.divide(accum, support, out=np.zeros_like(accum), where=support > 0)
    coverage = support > len(shifts) - .5
    candidates, excluded, blank = detect(image, coverage, points=points, point_reach=point_reach)
    summary['excluded'] = excluded
    if not candidates:
        return [], summary
    passes = iter(('Measuring moon tracks', 'Measuring moon centroid noise'))

    def frames():
        phase = next(passes, 'Measuring moons')
        plan(list(shifts))
        for step, (index, s) in enumerate(shifts.items()):
            if check_cancel is not None:
                check_cancel()
            if progress is not None:
                progress(phase, step + 1, len(shifts))
            yield times[index], s, read(index)[0]
    moons, dropped = calibrate(candidates, frames, t_out, blank=blank, real_time=real_time)
    summary['too_faint'] = dropped
    return moons, summary
