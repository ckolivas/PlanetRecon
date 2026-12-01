"""Output grids finer than the capture (``drizzle``), filled by the recorded samples.

Each sample is a square drop one output pixel wide, shared among the output pixels it
overlaps: bilinear weights on the output grid, placed once. At scale 1 that is the
ordinary stack's bilinear resampling. Both grids have the same centre.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

METHOD = ('each sample is a square drop one output pixel wide, shared among the output pixels it overlaps; '
          'registration, geometry and centring stay in capture pixels')
MEMORY_SHARE = .8  # of RAM the sums and their final Fourier combination may need


class OutputGrid:
    """A (h, w) capture's output grid at ``scale``. Positions are pixel indices on axis 0 (y) or 1 (x)."""

    def __init__(self, shape, scale):
        self.scale = float(scale)
        self.native = tuple(int(n) for n in shape[:2])
        self.shape = tuple(int(round(n * self.scale)) for n in self.native)
        self.rows, self.cols = (self.capture(np.arange(n, dtype=float), axis) for axis, n in enumerate(self.shape))
        self._lerp = None
        self._devices = {}

    def capture(self, positions, axis):
        return (positions - (self.shape[axis] - 1) / 2) / self.scale + (self.native[axis] - 1) / 2

    def output(self, positions, axis):
        return (positions - (self.native[axis] - 1) / 2) * self.scale + (self.shape[axis] - 1) / 2

    def edges(self, positions, axis):
        """``output`` for coordinates from the grid's edge (pixel centres at + 0.5)."""
        return (positions - self.native[axis] / 2) * self.scale + self.shape[axis] / 2

    def placed(self, points):
        """Alignment points (shape, spacing, centres) in output pixels."""
        centres = np.asarray(points.centres, dtype=float).reshape(-1, 2)
        return SimpleNamespace(shape=self.shape, spacing=points.spacing * self.scale, centres=np.column_stack(
            [self.output(centres[:, axis], axis) for axis in (0, 1)]))

    def tensors(self, device):
        """(rows, cols, scale then rows then cols, interpolation of ``field``) float64 on ``device``."""
        import torch
        key = str(device)
        if key not in self._devices:
            put = lambda a: torch.as_tensor(a, device=device)
            self._devices[key] = (put(self.rows), put(self.cols),
                                  put(np.concatenate(([self.scale], self.rows, self.cols))),
                                  tuple((put(j), put(t)) for j, t in self._interpolation()))
        return self._devices[key]

    def _interpolation(self):
        if self._lerp is None:
            from planetrecon.pipeline.ap_align import _interpolation
            self._lerp = tuple(_interpolation(p, np.arange(n, dtype=float))
                               for p, n in zip((self.rows, self.cols), self.native))
        return self._lerp

    def field(self, shift):
        """A pull (x, y) at every output pixel: numbers, (h, w) fields or a device tensor ([B, ]2, h, w)."""
        tensor = hasattr(shift, 'new_tensor')
        if tensor:
            (jy, ty), (jx, tx) = self.tensors(shift.device)[3]
        elif not np.ndim(shift[0]):
            return shift
        else:
            (jy, ty), (jx, tx) = self._interpolation()
            shift = np.stack(shift)
        shift = shift[..., jy, :] * (1 - ty)[:, None] + shift[..., jy + 1, :] * ty[:, None]
        shift = shift[..., jx] * (1 - tx) + shift[..., jx + 1] * tx
        return shift if tensor else (shift[0], shift[1])

    def _taps(self, position):
        s = self.scale
        if s >= 2:  # Drops at most half a capture pixel wide: only the nearest sample can overlap.
            near = np.rint(position)
            return [(near.astype(np.int64), np.maximum(1 - s * np.abs(position - near), 0.))]
        low = np.floor(position)
        f, low = position - low, low.astype(np.int64)
        return [(low, np.maximum(1 - s * f, 0.)), (low + 1, np.maximum(1 - s * (1 - f), 0.))]

    def sample(self, raw, y, x, masks=None):
        """(signal, weight) of a frame's drops at output pixels whose centres lie at capture positions
        (y, x), broadcast together; ``masks`` (h, w, 3) are a Bayer frame's colour sites."""
        h, w = raw.shape[:2]
        shape = np.broadcast_shapes(y.shape, x.shape)
        signal = np.zeros(shape + ((3,) if masks is not None else raw.shape[2:]))
        weight = np.zeros(signal.shape if masks is not None else shape)
        for iy, wy in self._taps(y):
            for ix, wx in self._taps(x):
                share = wy * wx * ((iy >= 0) & (iy < h) & (ix >= 0) & (ix < w))
                iy_, ix_ = np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)
                values = raw[iy_, ix_]
                if masks is not None:
                    share, values = share[..., None] * masks[iy_, ix_], values[..., None]
                weight += share
                signal += (share[..., None] if values.ndim > share.ndim else share) * values
        return signal, np.broadcast_to(weight[..., None], signal.shape) if weight.ndim < signal.ndim else weight

    def backproject(self, raw, shift, color):
        """``local_align.cpu_backproject`` onto this grid, for a pull from ``field``."""
        from planetrecon.detector import is_bayer
        from planetrecon.pipeline.local_align import _cfa_masks
        raw = np.asarray(raw, dtype=np.float64)
        masks = _cfa_masks(raw.shape, color) if is_bayer(color) else None
        return (*self.sample(raw, self.rows[:, None] + shift[1], self.cols[None, :] + shift[0], masks), None, None)

    def check_memory(self, channels, n_bins, config):
        """Refuse, before stacking, sums that would not fit in RAM."""
        from planetrecon.memory import total_ram_bytes
        limits = [v for v in (total_ram_bytes(), config.max_ram_bytes) if v is not None]
        # Signal and weight sums; combining the rank bins copies half of theirs, plus a few images.
        needed = 2 * (4 + 1.5 * n_bins) * math.prod(self.shape) * channels * 8
        if limits and needed > MEMORY_SHARE * min(limits):
            raise ValueError(
                f'Drizzle {self.scale:.1f} needs about {needed / 2**30:.0f} GiB of memory for this capture, too much '
                f'for the {min(limits) / 2**30:.0f} GiB available to it. Choose a smaller drizzle or stacking region'
                + (', or turn off Fourier weighting.' if n_bins else '.'))

    def provenance(self):
        return {'scale': self.scale, 'capture_shape': list(self.native), 'output_shape': list(self.shape),
                'method': METHOD}

    def report_gaps(self, result):
        """Record output pixels no drop reached where most frames overlap; they stay missing."""
        from scipy.ndimage import uniform_filter
        if result.incomplete:
            return
        seen, weight = result.validity, np.asarray(result.coverage, dtype=float)
        if seen.ndim == 3:
            seen, weight = seen.all(axis=2), weight.mean(axis=2)
        # Outside a straight edge the mean is below half: the frames' ragged border is not a gap.
        mean = uniform_filter(weight, 4 * math.ceil(self.scale) + 1, mode='constant')
        covered = mean >= .5 * np.median(mean[mean > 0]) if (mean > 0).any() else np.zeros(mean.shape, bool)
        missing = int(np.count_nonzero(covered & ~seen))
        result.provenance['drizzle'] = {**result.provenance['drizzle'], 'gap_pixels': missing}
        if missing:
            share = missing / np.count_nonzero(covered)
            result.warnings = [*result.warnings, (
                f'drizzle_gaps: {missing} output pixels ({share:.2%}) received no samples of every colour and are '
                'left missing; use a smaller drizzle or more frames')]
