"""Limb-darkening compensation for moving globe light, as WinJUPOS derotation applies it.

A globe's brightness is its surface albedo times a limb-darkening factor that
depends on the emission cosine mu. Spin moves the albedo across the disc but
the limb darkening stays fixed to the viewing geometry. Moving a sample from
mu_src to mu_ref therefore scales it by L(mu_ref) / L(mu_src). Without this the
limb-darkening slope itself moves with the spin, and a stack whose frames are
not centred on the reference time gains a bright rind inside one limb.

L(mu) = mu ** power is fitted per capture on the globe (mu >= FIT_MU_MIN, clear
of the blurred limb), with a separate brightness per latitude band so belts do
not bias it. Below LD_MU_FLOOR the limb is dominated by optical blur rather
than limb darkening; mu is clamped there.
"""
import numpy as np

LD_MU_FLOOR = .2
FIT_MU_MIN = .5
FIT_LATITUDE_BAND_RAD = np.radians(2.)
FIT_MIN_PIXELS = 500
FIT_MIN_BAND_PIXELS = 20
MAX_POWER = 3.
# Seeing blurs a globe's light across its limb. Spin may only move light that is
# clearly on the globe: a hard boundary splits the blurred limb into moved and
# unmoved parts that no longer join, leaving a notch (a dark arc after sharpening)
# at both limbs along the equator. The spin displacement fades in with
# smoothstep((mu/LIMB_TAPER_MU)^2) at both the source and reference positions.
LIMB_TAPER_MU = 0.4
# Where deposition keeps globe light off its spin position (the limb taper above, and
# Saturn's near ring with the globe beside its edges), a frame far from the output
# epoch would place that light pixels away: a capture set spanning half an hour turns
# Saturn by ~9 degrees, ~14 px at the disc centre, leaving arcs and steps in those
# bands. Each sample's weight falls from 1 to 0 as that misplacement grows from
# PLACEMENT_PX[0] to PLACEMENT_PX[1], so those bands come from frames near the epoch.
# A single capture of a few minutes misplaces under about PLACEMENT_PX[0] at the limbs.
# With 1-3 px, light 1 px off still entered and left a faint ripple where the taper
# begins (mu 0.4); tighter tolerances only move the ripple to where the mix of frames
# changes, which the spread below removes.
PLACEMENT_PX = (0.5, 1.5)
# Captures differ (seeing blurs each one's limb differently), so where a frame's share
# changes the stack changes from one mix of frames to another. A share that switched
# within a pixel would leave that step as a line after sharpening: each frame's lost
# share is widened by PLACEMENT_SPREAD_PX[0] px and its edge smoothed by a Gaussian of
# PLACEMENT_SPREAD_PX[1] px, so the mix changes gradually (and the blurred limb outside
# the disc comes from the same frames as the light just inside it).
PLACEMENT_SPREAD_PX = (9, 6.)
PLACEMENT_POLICY = ('sample weight 1 - smoothstep((e - 0.5) / 1) for e px of globe light kept off its spin '
                    'position by the limb taper (and, for Saturn, beside the near ring over the globe); the lost '
                    'share widened by 9 px and smoothed by a 6 px Gaussian')


def placement_share(error):
    """``placement_weight(error)``, or None when no sample is beyond the tolerance (every weight 1)."""
    if not bool((error > PLACEMENT_PX[0]).any()):
        return None
    return placement_weight(error)


def placement_weight(error):
    """Sample weight for globe light deposited ``error`` px from its spin position (numpy or torch).

    ``error`` is one frame's (h, w) map or a batch (B, h, w) on the source pixel grid.
    """
    lo, hi = PLACEMENT_PX
    u = ((error - lo) / (hi - lo)).clip(0., 1.)
    lost = u * u * (3. - 2. * u)
    radius, sigma = PLACEMENT_SPREAD_PX
    reach = int(np.ceil(3 * sigma))
    taps = np.exp(-.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    taps /= taps.sum()
    if isinstance(lost, np.ndarray):
        from scipy.ndimage import convolve1d, maximum_filter
        axes = (-2, -1)
        lost = maximum_filter(lost, size=[1] * (lost.ndim - 2) + [2 * radius + 1] * 2, mode='constant')
        for axis in axes:
            lost = convolve1d(lost, taps, axis=axis, mode='constant')
        return 1. - lost.clip(0., 1.)
    import torch
    import torch.nn.functional as F
    shape = lost.shape
    lost = lost.reshape(-1, 1, *shape[-2:])
    lost = F.max_pool2d(lost, 2 * radius + 1, stride=1, padding=radius)
    kernel = torch.as_tensor(taps, dtype=lost.dtype, device=lost.device)
    lost = F.conv2d(lost, kernel.view(1, 1, 1, -1), padding=(0, reach))
    lost = F.conv2d(lost, kernel.view(1, 1, -1, 1), padding=(reach, 0))
    return (1. - lost.clamp(0., 1.)).reshape(shape)


def ld_ratio(mu_to, mu_from, power):
    """L(mu_to) / L(mu_from) for L(mu) = mu ** power (numpy arrays or torch tensors)."""
    return (mu_to.clip(LD_MU_FLOOR, None) / mu_from.clip(LD_MU_FLOOR, None)) ** power


def fit_limb_darkening(plane, globe, cx, cy, field_angle_rad=0., rings=None):
    """Fit L(mu) = mu ** power to one alignment plane of the globe.

    Excludes rings in front of the globe and ring shadows when ``rings`` is
    given. Returns {'power', 'pixels', 'rms', 'origin'}; power 0 (no
    compensation) when too little of the globe is usable.
    """
    from planetrecon.geometry.coords import detector_to_sky, detector_xy_grids
    from planetrecon.geometry.globe import field_rotate_sky, globe_hit
    plane = np.asarray(plane, dtype=np.float64)
    x, y = detector_xy_grids(*plane.shape)
    sx, sy = field_rotate_sky(*detector_to_sky(x, y, cx, cy), -float(field_angle_rad))
    _lon, lat, visible, mu, _t = globe_hit(sx, sy, globe, globe.reference_epoch_s)
    use = visible & (mu >= FIT_MU_MIN) & np.isfinite(plane) & (plane > 0)
    if rings is not None:
        from planetrecon.geometry.saturn import classify_layers
        info = classify_layers(sx, sy, globe, rings, globe.reference_epoch_s)
        use &= ~info['on_ring'] & ~info['ring_shadow']
    band = np.floor(np.where(use, lat, 0.) / FIT_LATITUDE_BAND_RAD).astype(np.int64)
    band = band[use]
    lx, ly = np.log(mu[use]), np.log(plane[use])
    # Remove each latitude band's mean: its own brightness (belts) drops out.
    keys, inverse, counts = np.unique(band, return_inverse=True, return_counts=True)
    keep = counts[inverse] >= FIT_MIN_BAND_PIXELS
    if np.count_nonzero(keep) < FIT_MIN_PIXELS:
        return {'power': 0., 'pixels': int(np.count_nonzero(keep)), 'rms': None, 'origin': 'unmeasured'}
    inverse, lx, ly = inverse[keep], lx[keep], ly[keep]
    count = np.maximum(np.bincount(inverse), 1)
    dx = lx - (np.bincount(inverse, lx) / count)[inverse]
    dy = ly - (np.bincount(inverse, ly) / count)[inverse]
    denominator = float(np.sum(dx * dx))
    if denominator <= 0:
        return {'power': 0., 'pixels': int(len(lx)), 'rms': None, 'origin': 'unmeasured'}
    power = float(np.sum(dx * dy) / denominator)
    rms = float(np.sqrt(np.mean((dy - power * dx) ** 2)))
    return {'power': float(np.clip(power, 0., MAX_POWER)), 'pixels': int(len(lx)), 'rms': rms, 'origin': 'fitted'}


def limb_blend(mu_src, mu_ref, use, taper=LIMB_TAPER_MU):
    """Weight of the spin displacement: 0 at and beyond either limb, 1 once mu >= taper.

    mu is proportional to sqrt(distance inside the projected limb); squaring it before
    smoothstep keeps the displacement's first derivative continuous there.
    """
    blend = np.ones(np.shape(mu_src))
    for mu in (mu_src, mu_ref):
        u = np.clip(np.where(use, mu, 0.) / taper, 0., 1.)**2
        blend *= u*u*(3.-2.*u)
    return blend
