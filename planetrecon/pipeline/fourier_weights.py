"""Frequency-domain lucky-imaging weights from local-quality rank bins.

Frequency-domain lucky imaging (Garrel, Guyon & Baudoz 2012) weights each
frame separately at every spatial frequency, so coarse detail uses nearly all
frames while the finest detail comes from the luckiest ones. Weighting a frame
by its own Fourier amplitude needs that amplitude to be measurable: in
seeing-limited planetary video the per-frame signal above about 0.1 cycles/px
is far below the noise, and weighting by noisy amplitudes would weight noise.

Instead each alignment point splits its chosen frames into equal-count bins of
local-quality rank, and each bin into two halves (alternate blocks of 32
frames), accumulated separately. After stacking, every bin-stack holds
thousands of frames and is measured on narrow rings of radial frequency: its
transfer T, the cross-spectrum against the stack of all other bins
(independent noise, hence no noise bias) over that reference's power, and its
incoherent residual V from the difference of its two halves, which cancels all
common signal whatever its blur and leaves noise plus random distortion from
imperfect alignment (larger in poor frames). Image weights T^p / V, with T
non-increasing and V smooth over rank, are the inverse-variance matched filter
when p = 1 (best ring signal-to-noise); larger p favours sharpness over noise
(the default, 4, looked best on a Saturn capture sharpened by eye).

The rings form a smooth partition of unity in radial frequency, so equal
weights reproduce the ordinary stack exactly. The weighted ring stacks are
recombined as the ordinary stack plus each ring's difference from it. The
halves also give each result's signal-to-noise per ring from their Fourier
ring correlation.
"""
import os

import numpy as np
from scipy import fft as sfft
from scipy.ndimage import binary_erosion, gaussian_filter

# Threads for the final combination's transforms and weighted sums (run once per stack).
WORKERS = min(32, os.cpu_count() or 1)
BAND_CHUNK = 16  # Weighted ring stacks formed together (one matrix product, one read of the bins, per chunk).

BINS = 16
MIN_BIN_FRAMES = 20  # Each rank bin keeps at least ten frames of each half.
# Halves alternate in blocks of frames, so frames sharing seeing (a few ms
# apart) fall in the same half and the halves' errors are independent.
HALF_BLOCK = 32


def half(index):
    """Half (0 or 1) of the capture-order block containing frame ``index``."""
    return (int(index) // HALF_BLOCK) % 2
# Radial ring centres in cycles per pixel; cos^2 transitions between them.
BAND_CENTRES = tuple(np.round(np.arange(0., .5001, .01), 2))
SMOOTH_BANDS = 1.5  # Gaussian smoothing of the measurements across neighbouring rings
RANK_TREND_DEGREE = 2
WINDOW_LEVEL = .1
WINDOW_TAPER_PX = 8.


def rank_bins(frames_per_point):
    """Rank bins for points stacking ``frames_per_point`` frames; accumulator 2b + h holds bin b, half h."""
    return int(np.clip(frames_per_point // MIN_BIN_FRAMES, 2, BINS))


def band_filters(shape):
    """(bands, h, w) radial filters summing to one at every frequency."""
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    r = np.minimum(np.hypot(fy, fx), BAND_CENTRES[-1])
    c = np.asarray(BAND_CENTRES)
    filters = np.zeros((len(c),) + tuple(shape[:2]))
    for b in range(len(c)):
        if b > 0:
            rising = (r >= c[b-1]) & (r <= c[b])
            filters[b][rising] = np.sin(.5 * np.pi * (r[rising] - c[b-1]) / (c[b] - c[b-1])) ** 2
        if b < len(c) - 1:
            falling = (r >= c[b]) & (r < c[b+1])
            filters[b][falling] = np.cos(.5 * np.pi * (r[falling] - c[b]) / (c[b+1] - c[b])) ** 2
        else:
            filters[b][r >= c[b]] = 1.
    return filters


class Bands:
    """``band_filters`` in compact form: a frequency lies in band ``lower`` with weight ``low`` and in
    ``lower + 1`` with ``1 - low`` (the raised-cosine bands overlap only in neighbours), so per-band
    sums and filters need no (bands, h, w) stack (6.6 GB for a 16-megapixel frame)."""

    def __init__(self, shape, real=False):
        """Bands over the (h, w) frequency plane, or with ``real`` over rfft2's half plane (h, w // 2 + 1)."""
        fy = np.fft.fftfreq(shape[0])[:, None]
        fx = (np.fft.rfftfreq(shape[1]) if real else np.fft.fftfreq(shape[1]))[None, :]
        c = np.asarray(BAND_CENTRES)
        r = np.minimum(np.hypot(fy, fx), c[-1])
        lower = np.clip(np.searchsorted(c, r, side='right') - 1, 0, len(c) - 1)
        top = lower == len(c) - 1
        span = c[np.minimum(lower + 1, len(c) - 1)] - c[lower]
        t = np.where(top, 0., (r - c[lower]) / np.where(top, 1., span))
        self.lower = lower.ravel()
        self.low = np.where(top, 1., np.cos(.5 * np.pi * t) ** 2).ravel()
        self.high = np.where(top, 0., np.sin(.5 * np.pi * t) ** 2).ravel()
        self.count, self.shape = len(c), (len(fy), fx.shape[1])

    def sums(self, values):
        """Per band, the filter-weighted sum of ``values`` (h, w): sum over pixels of f_b * values."""
        v = np.asarray(values, dtype=np.float64).ravel()
        n = self.count
        return (np.bincount(self.lower, self.low * v, minlength=n)
                + np.bincount(np.minimum(self.lower + 1, n - 1), self.high * v, minlength=n))

    def filter(self, b):
        """Band ``b``'s filter (h, w)."""
        return (np.where(self.lower == b, self.low, 0.) + np.where(self.lower + 1 == b, self.high, 0.)).reshape(self.shape)


def luminance(image):
    return image @ np.array([.25, .5, .25]) if image.ndim == 3 else image


def _normalise(accum, weight):
    return np.divide(accum, weight, out=np.zeros_like(accum), where=weight > 0)


def window(image):
    """Tapered target support: bright pixels, eroded, then smoothed."""
    lum = luminance(image)
    mask = lum > WINDOW_LEVEL * lum.max()
    mask = binary_erosion(mask, iterations=int(WINDOW_TAPER_PX))
    return gaussian_filter(mask.astype(float), WINDOW_TAPER_PX)


def halves(bin_accum, bin_weight):
    """(bins, 2, ...) views of the accumulators: rank bin, then half."""
    return (bin_accum.reshape((-1, 2) + bin_accum.shape[1:]),
            bin_weight.reshape((-1, 2) + bin_weight.shape[1:]))


def _spectra(taper):
    def spectrum(image):
        lum = luminance(image)
        level = np.sum(lum * taper) / np.sum(taper)
        return sfft.fft2((lum - level) * taper, workers=WORKERS)
    return spectrum


def measure(bin_accum, bin_weight):
    """(bins, bands) transfer T and incoherent residual V, and (bins,) window weight D, per rank bin."""
    a, w = halves(bin_accum, bin_weight)
    full_a, full_w = a.sum(1), w.sum(1)
    total_accum, total_weight = full_a.sum(0), full_w.sum(0)
    taper = window(_normalise(total_accum, total_weight))
    bands = Bands(taper.shape)
    spectrum = _spectra(taper)
    used = taper > 0
    D = np.array([[np.sum(luminance(w[k, h]) * taper) for h in (0, 1)] for k in range(len(a))]) / np.sum(taper)
    K, B = len(a), bands.count
    area = bands.sums(np.ones(taper.shape))
    T, V = np.full((K, B), np.nan), np.full((K, B), np.nan)
    for k in range(K):
        if not all((luminance(w[k, h])[used] > 0).all() for h in (0, 1)):
            continue  # A bin missing part of the target cannot be compared.
        own = spectrum(_normalise(full_a[k], full_w[k]))
        other = spectrum(_normalise(total_accum - full_a[k], total_weight - full_w[k]))
        power = np.abs(other) ** 2
        cross = np.real(own * np.conj(other))
        split = np.abs(spectrum(_normalise(a[k, 0], w[k, 0])) - spectrum(_normalise(a[k, 1], w[k, 1]))) ** 2
        T[k] = bands.sums(cross) / np.maximum(bands.sums(power), 1e-300)
        # Half variances scale as 1/D_h; the full bin's is c / (D0 + D1).
        c = (bands.sums(split) / area) / (1 / D[k, 0] + 1 / D[k, 1])
        V[k] = c / D[k].sum()
    return T, V, D.sum(1)


def smooth(values):
    """Gaussian smoothing across neighbouring rings, per bin."""
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(values, SMOOTH_BANDS, axis=1, mode='nearest')


def rank_trend(values, ranks):
    """Quadratic fit of log values over rank, per ring: residuals vary smoothly with quality rank,
    while their bin-to-bin scatter is estimation noise."""
    degree = min(RANK_TREND_DEGREE, len(ranks) - 1)
    if degree < 1:
        return values
    x = ranks / max(ranks.max(), 1)
    coefficients = np.polyfit(x, np.log(values), degree)
    return np.exp(np.polyval(coefficients, x[:, None]) if values.ndim == 1 else
                  np.stack([np.polyval(coefficients[:, b], x) for b in range(values.shape[1])], axis=1))


def monotone(values):
    """Non-increasing least-squares fit (pool adjacent violators), best bin first."""
    blocks = []
    for v in values:
        blocks.append([float(v), 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            v2, n2 = blocks.pop()
            v1, n1 = blocks.pop()
            blocks.append([(v1 * n1 + v2 * n2) / (n1 + n2), n1 + n2])
    return np.concatenate([[v] * n for v, n in blocks])


def weights(T, V, D, power):
    """(bins, bands) accumulator weights T^power / (V D): image weights T^power / V.

    T is made non-increasing over rank and clipped at zero, V follows a smooth
    trend over rank; a band without measurable transfer keeps equal weights.
    """
    valid = np.isfinite(T[:, 0])
    W = np.zeros_like(T)
    if not valid.any():
        return np.ones_like(T)
    t = smooth(T[valid])
    t = np.stack([monotone(t[:, b]) for b in range(t.shape[1])], axis=1)
    v = rank_trend(np.maximum(smooth(V[valid]), 1e-300), np.flatnonzero(valid))
    W[valid] = np.clip(t, 0., None) ** power / (v * D[valid, None])
    # A bin that could not be measured takes its nearest measured neighbour's weights.
    measured = np.flatnonzero(valid)
    for k in np.flatnonzero(~valid):
        W[k] = W[measured[np.argmin(abs(measured - k))]]
    W /= np.maximum(W.max(0), 1e-300)
    W[:, W.sum(0) <= 0] = 1.
    return W


def _row_bands(work, rows):
    """Run ``work(slice)`` over bands of rows on up to WORKERS threads (NumPy releases the GIL)."""
    from concurrent.futures import ThreadPoolExecutor
    bounds = np.linspace(0, rows, min(WORKERS, max(1, rows // 64)) + 1).astype(int)
    if len(bounds) == 2:
        work(slice(0, rows))
        return
    pool = _POOL.get('rows')
    if pool is None:
        pool = _POOL['rows'] = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix='planetrecon-fourier')
    list(pool.map(lambda k: work(slice(bounds[k], bounds[k + 1])), range(len(bounds) - 1)))


_POOL = {}


def combine(bin_accum, bin_weight, W, half=None):
    """Ordinary stack plus each band's weighted-bin difference from it; one half with ``half``."""
    a, w = halves(bin_accum, bin_weight)
    a, w = (a.sum(1), w.sum(1)) if half is None else (a[:, half], w[:, half])
    accum, weight = a.sum(0), w.sum(0)
    base = _normalise(accum, weight)
    bands = Bands(base.shape, real=True)  # Real images: half spectra (rfft2), half the work.
    out = base.copy()
    # Equal weights reproduce the ordinary stack.
    varying = [b for b in range(bands.count) if not np.allclose(W[:, b], W[0, b], rtol=1e-12, atol=0.)]
    if not varying:
        return np.where(weight > 0, out, 0.)
    flat_a, flat_w = a.reshape(len(a), -1), w.reshape(len(w), -1)
    valid = weight > 0
    difference = np.empty_like(base)
    # The filtered spectra add up before one inverse transform (the transform is linear).
    total = None
    for start in range(0, len(varying), BAND_CHUNK):
        chunk = varying[start:start + BAND_CHUNK]
        num, den = W[:, chunk].T @ flat_a, W[:, chunk].T @ flat_w
        for j, b in enumerate(chunk):
            n, d = num[j].reshape(base.shape), den[j].reshape(base.shape)

            def rows(part):
                # where(weight > 0, normalise(n, d) - base, 0) for these rows, into the reused buffer.
                out = difference[part]
                out.fill(0.)
                np.divide(n[part], d[part], out=out, where=d[part] > 0)
                out -= base[part]
                out[~valid[part]] = 0.
            _row_bands(rows, base.shape[0])
            f = bands.filter(b)
            term = sfft.rfft2(difference, axes=(0, 1), workers=WORKERS)
            term *= f[..., None] if difference.ndim == 3 else f
            if total is None:
                total = term
            else:
                total += term
    out += sfft.irfft2(total, s=base.shape[:2], axes=(0, 1), workers=WORKERS)
    return np.where(weight > 0, out, 0.)


def ring_snr(bin_accum, bin_weight, W):
    """Signal-to-noise power per band of the weighted stack, from its halves' Fourier ring correlation.

    Each half has half the frames, so the full stack's ratio is twice a half's.
    """
    first, second = (combine(bin_accum, bin_weight, W, half) for half in (0, 1))
    taper = window(first + second)
    spectrum = _spectra(taper)
    f0, f1 = spectrum(first), spectrum(second)
    cross, p0, p1 = np.real(f0 * np.conj(f1)), np.abs(f0) ** 2, np.abs(f1) ** 2
    bands = Bands(taper.shape)
    frc = bands.sums(cross) / np.sqrt(bands.sums(p0) * bands.sums(p1))
    return 2 * np.clip(frc, 0., 1 - 1e-12) / (1 - np.clip(frc, 0., 1 - 1e-12))


def effective_frames(bin_weight, W):
    """Per band, the effective share of frames: (sum w n)^2 / (n sum w^2 n) for bin weights w and sizes n."""
    n = halves(bin_weight, bin_weight)[1].reshape(W.shape[0], -1).sum(1)
    return [float((np.sum(W[:, b] * n) ** 2) / (np.sum(n) * np.sum(W[:, b] ** 2 * n))) for b in range(W.shape[1])]


def apply(bin_accum, bin_weight, power):
    """Fourier-weighted image and its diagnostics."""
    T, V, D = measure(bin_accum, bin_weight)
    W = weights(T, V, D, power)
    image = combine(bin_accum, bin_weight, W)
    clean = lambda a: np.where(np.isfinite(a), np.asarray(a, dtype=float), None).tolist()  # JSON has no NaN
    return image, {
        'method': 'local-quality rank bins split into halves of alternate 32-frame blocks; per-ring transfer T '
                  'against the stack of the other bins and incoherent residual V from the difference of the halves; image weights T^p / V '
                  'after smoothing across rings and a non-increasing fit of T over rank',
        'bins': len(T), 'power': power, 'band_centres_cycles_per_px': list(BAND_CENTRES),
        'transfer': clean(T), 'residual': clean(V), 'weights': clean(W),
        'effective_frame_share': clean(effective_frames(bin_weight, W)),
        'ring_snr': clean(ring_snr(bin_accum, bin_weight, W)),
        'ordinary_ring_snr': clean(ring_snr(bin_accum, bin_weight, np.ones_like(W))),
    }
