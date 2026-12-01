"""Put the target's centre of brightness (centre of gravity) at the centre of the stack (``centre_target``).

Frames register to one reference frame, and that frame's seeing and tracking decide where
the target lies, so stacks of one target would differ in position by pixels. The output grid
is centred before any frame is stacked, and samples are deposited straight onto it: centring
never resamples an image.

Alignment points first centre their template (``place``), which carries the points and local
weights to the right place. Then a pilot stack, a spread sample of frames contributed exactly
as the stack's own are, is measured and the grid moved by what remains (``settle``): local
warps, frame weights and colour dispersion shift a stack's brightness by up to a few tenths
of a pixel from the template's, differently for each capture.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter, label, shift as ndshift

VERSION = 1
CENTRE_FRAMES = 256  # frames in the pilot stack
THRESHOLD = .15  # of the target's contrast over the sky, as frame screening uses
MIN_CONTRAST = 1e-6  # of the peak: rounding in a flat image is not a target
LARGE_MOVE = .1  # of the frame's width or height: worth a warning, as light beyond the frame is lost

CLIPPED = 'the target reaches the frame edge'
NO_TARGET = 'no target stands out from the background'


def brightness_centre(image, valid=None, sigma=1.):
    """((x, y) pixel position, None) of the target's centre of brightness, or (None, reason).

    Brightness counts above a threshold, from zero there, over the largest connected bright
    region: sky, halo noise and detached moons have no say, and pixels flickering across the
    threshold have no weight. Pixels outside ``valid`` count as sky.
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim == 3:
        image = image @ (np.array([.25, .5, .25]) if image.shape[2] == 3 else
                         np.full(image.shape[2], 1. / image.shape[2]))
    usable = np.isfinite(image) if valid is None else np.isfinite(image) & valid
    if not usable.any():
        return None, NO_TARGET
    if not usable.all():
        image = np.where(usable, image, np.percentile(image[usable], 10))
    smooth = gaussian_filter(image, sigma, mode='nearest')
    border = np.concatenate((smooth[0], smooth[-1], smooth[1:-1, 0], smooth[1:-1, -1]))
    sky = float(np.median(border))
    noise = 1.4826 * float(np.median(np.abs(border - sky)))
    peak = float(smooth.max())
    contrast = peak - sky
    if contrast <= max(6 * noise, MIN_CONTRAST * abs(peak)):
        return None, NO_TARGET
    threshold = sky + max(THRESHOLD * contrast, 6 * noise)
    labels, count = label(smooth > threshold)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    sizes[0] = 0
    if sizes.max() < 9:
        return None, NO_TARGET
    y, x = np.nonzero(labels == int(sizes.argmax()))
    h, w = smooth.shape
    if y.min() == 0 or x.min() == 0 or y.max() == h - 1 or x.max() == w - 1:
        return None, CLIPPED
    light = smooth[y, x] - threshold
    total = float(light.sum())
    return (float(x @ light) / total, float(y @ light) / total), None


def stack_centre(image, weight, sigma=1.):
    """``brightness_centre`` of a stack from its samples' own (h, w[, 3]) weights.

    Each colour is smoothed by its weights, which keeps its light where it was deposited.
    Filling a missing Bayer colour from its neighbours would move it, by up to half a pixel
    when the frames barely move.
    """
    image, weight = np.atleast_3d(image), np.atleast_3d(weight)
    shares = (.25, .5, .25) if image.shape[2] == 3 else (1. / image.shape[2],) * image.shape[2]
    luminance, support = 0., np.inf
    for c, share in enumerate(shares):
        held = gaussian_filter(weight[..., c], sigma, mode='constant')
        light = gaussian_filter(image[..., c] * weight[..., c], sigma, mode='constant')
        luminance = luminance + share * np.divide(light, held, out=np.zeros_like(light), where=held > 0)
        support = np.minimum(support, held)
    return brightness_centre(luminance, support > .01 * support.max(), sigma)


def spread(indices, count=CENTRE_FRAMES):
    """Up to ``count`` of ``indices``, spread evenly."""
    indices = np.asarray(indices)
    if len(indices) > count:
        indices = indices[np.linspace(0, len(indices) - 1, count).round().astype(int)]
    return indices


class Centring:
    """Where one stack's output grid lies: output pixel p shows uncentred position p + ``offset`` (x, y).

    The uncentred grid is the reference frame's own (for motion models, the output pose's).
    ``step`` is the part of ``offset`` beyond the image frames register to: a recorded reference
    frame lies on the uncentred grid, a placed template already on the first centred one.
    Everything is in capture pixels; stacks have ``scale`` times as many (``drizzle``).
    """

    def __init__(self, enabled=True, surface=False, scale=1.):
        self.scale = scale
        self.enabled = bool(enabled) and not surface
        self.measured = False
        self.offset = self.step = (0., 0.)
        self.reason = (None if self.enabled else 'the surface fills the frame' if surface else
                       'centring is turned off')

    def place(self, image, origin=(0., 0.), valid=None):
        """Measure ``image``; returns the (x, y) pull that puts it on the output grid.

        ``origin`` is the pull that puts it on the uncentred grid, and is returned when
        there is nothing to centre.
        """
        self.offset = self.step = (0., 0.)
        self.measured = True
        if not self.enabled:
            return origin
        centre, self.reason = brightness_centre(image, valid)
        if centre is None:
            return origin
        h, w = np.shape(image)[:2]
        pull = centre[0] - (w - 1) / 2, centre[1] - (h - 1) / 2
        self.offset = pull[0] - float(origin[0]), pull[1] - float(origin[1])
        return pull

    @property
    def needs_pilot(self):
        return self.enabled and self.reason is None

    def settle(self, image, weight):
        """Move the grid by the distance of a pilot stack's centre of brightness from the centre."""
        centre, reason = stack_centre(image, weight, self.scale)
        if centre is None:
            if not self.measured:
                self.reason = reason
        else:
            h, w = image.shape[:2]
            x, y = (centre[0] - (w - 1) / 2) / self.scale, (centre[1] - (h - 1) / 2) / self.scale
            self.offset = self.offset[0] + x, self.offset[1] + y
            self.step = self.step[0] + x, self.step[1] + y
        self.measured = True

    @property
    def registration_offset(self):
        """``offset`` of the image frames register to: their shifts are limited about this."""
        return self.offset[0] - self.step[0], self.offset[1] - self.step[1]

    def pulled(self, shift):
        """A pull (x, y) onto the registration image, as one onto the output grid: numbers, (h, w)
        fields, or a device tensor of fields ([B, ]2, h, w)."""
        if self.step == (0., 0.):
            return shift
        if hasattr(shift, 'new_tensor'):
            return shift + shift.new_tensor(self.step)[:, None, None]
        return shift[0] + self.step[0], shift[1] + self.step[1]

    def moved(self, image):
        """An image on the uncentred grid moved to the output grid, its edges extended."""
        if self.offset == (0., 0.):
            return image
        return ndshift(image, (-self.offset[1], -self.offset[0]), order=1, mode='nearest', prefilter=False)

    def pose(self, pose):
        """An uncentred output pose with its centre moved to the output grid."""
        from dataclasses import replace
        return replace(pose, cx=pose.cx - self.offset[0], cy=pose.cy - self.offset[1])

    def warning(self, shape):
        """What the user should know about the position of a stack of (h, w) ``shape``, or None."""
        if not self.enabled or not self.measured:
            return None
        if self.reason is not None:
            return f"centring_skipped: {self.reason}; the stack keeps the reference frame's position"
        x, y = self.offset
        if abs(x) <= LARGE_MOVE * shape[1] and abs(y) <= LARGE_MOVE * shape[0]:
            return None
        lost = [f'{abs(v):.0f} px at the {side}' for v, side in (
            (x, 'left' if x > 0 else 'right'), (y, 'top' if y > 0 else 'bottom')) if abs(v) >= .5]
        return ('centring_moved_far: the target was far from the frame centre, so the stack leaves out '
                + ' and '.join(lost) + ' of the frame (a moon there is not in the result) '
                'and has no data along the opposite edges; turn off Centre the target to keep its position')

    def state(self):
        """Checkpoint state: a resumed stack must keep exactly its grid."""
        return ({'offset': list(self.offset), 'step': list(self.step), 'reason': self.reason}
                if self.measured else None)

    def restore(self, state):
        if state is not None:
            self.offset, self.step = tuple(state['offset']), tuple(state['step'])
            self.reason, self.measured = state['reason'], True

    def report(self, image=None, weight=None):
        """Provenance; with the finished ``image`` and its direct sample weights, also its remaining
        distance from the centre."""
        detail = {'version': VERSION, 'centred': self.measured and self.enabled and self.reason is None,
                  'offset_px': [round(v, 4) for v in self.offset]}
        if self.reason is not None:
            detail['reason'] = self.reason
        if detail['centred']:
            detail['method'] = ('brightness centre of the largest connected target in a pilot stack of up to '
                                f'{CENTRE_FRAMES} frames; samples deposited on the centred grid, no extra resampling')
            if image is not None:
                centre, _ = stack_centre(image, weight, self.scale)
                if centre is not None:
                    h, w = image.shape[:2]
                    detail['residual_px'] = [round((centre[0] - (w - 1) / 2) / self.scale, 4),
                                             round((centre[1] - (h - 1) / 2) / self.scale, 4)]
        return detail


def valid_state(state):
    """Whether checkpoint metadata holds a usable ``Centring.state`` (or none)."""
    if state is None:
        return True
    return (isinstance(state, dict)
            and all(isinstance(state.get(key), list) and len(state[key]) == 2
                    and all(type(v) in (int, float) and math.isfinite(v) for v in state[key])
                    for key in ('offset', 'step'))
            and (state.get('reason') is None or isinstance(state['reason'], str)) and 'reason' in state)
