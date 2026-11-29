"""Batched CUDA measurement filters; raw stacking observations are untouched."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from planetrecon.detector import is_bayer


class CUDAScreening:
    def __init__(self, shape, color, calibration):
        self.shape = tuple(shape)
        self.scale = 2 if min(shape[:2]) >= 10 or is_bayer(color) else 1
        self.calibration = calibration
        self.tables = {}
        if calibration is not None:
            for name in ('bias', 'dark', 'flat'):
                value = getattr(calibration, name)
                if value is None:
                    continue
                value = np.asarray(value, dtype=np.float64)
                if name == 'flat':
                    if value.shape != self.shape or not np.isfinite(value).all() or np.any(value <= 0):
                        raise ValueError('flat must be finite, positive and match the raw detector frame shape')
                    relative = value / value.max()
                    value = float(np.median(relative)) / relative
                self.tables[name] = torch.tensor(value, device='cuda:0', dtype=torch.float64)
        # Same radius, coefficients and nearest-edge extension as SciPy sigma=1.
        x = np.arange(-4, 5, dtype=np.float64)
        kernel = np.exp(-.5*x*x)
        self.kernel = kernel/kernel.sum()
        k_t = torch.tensor(self.kernel, device='cuda:0', dtype=torch.float64)
        self._k_row = k_t.view(1, 1, -1, 1)
        self._k_col = k_t.view(1, 1, 1, -1)

    def close(self):
        self.tables.clear()

    def _filter(self, plane, axis):
        if axis == 1:
            padded = F.pad(plane[:, None], (0, 0, 4, 4), mode='replicate')
            return F.conv2d(padded, self._k_row)[:, 0]
        padded = F.pad(plane[:, None], (4, 4, 0, 0), mode='replicate')
        return F.conv2d(padded, self._k_col)[:, 0]

    @torch.no_grad()
    def prepare(self, batch, bit_depth, reject_saturated, should_cancel=None):
        free, total = torch.cuda.mem_get_info(0)
        cap = int(total * torch.cuda.get_per_process_memory_fraction(0))
        room = max(0, min(free, cap-torch.cuda.memory_allocated(0)))
        # Conservative simultaneous raw/calibrated/filter/noise scratch estimate.
        chunk = max(1, min(len(batch), room//2//max(1, 80*int(np.prod(self.shape)))))
        items = []
        cal = self.calibration
        has_cal_op = bool(self.tables) or (cal is not None and cal.gain_e_per_adu is not None)
        n_pix = int(np.prod(self.shape))
        for start in range(0, len(batch), chunk):
            if should_cancel is not None and should_cancel():
                raise InterruptedError('CUDA preprocessing cancelled')
            raw = np.asarray(batch[start:start+chunk])
            raw = np.ascontiguousarray(raw, dtype=raw.dtype.newbyteorder('='))
            work = torch.as_tensor(raw, device='cuda:0').to(dtype=torch.float64)
            is_int = raw.dtype.kind in 'iu'
            finite = (torch.ones(len(work), dtype=torch.bool, device='cuda:0')
                      if is_int else torch.isfinite(work).flatten(1).all(1))
            codes = torch.zeros(len(work), dtype=torch.int8, device='cuda:0')
            if reject_saturated and cal is not None and cal.saturate_adu is not None:
                threshold = cal.saturate_adu
                if raw.dtype.kind == 'f':
                    threshold = np.asarray(threshold, dtype=np.result_type(raw, threshold)).item()
                codes[(work >= threshold).flatten(1).any(1)] = 1
            saturated = None
            if reject_saturated and bit_depth is not None and bit_depth <= 16:
                peak = (1 << min(int(bit_depth), 16))-1
                # Integer comparison keeps the exact 5% boundary independent
                # of a GPU mean reduction's rounding order.
                saturated = (work >= peak).flatten(1).sum(1)*20 > n_pix
            for name in ('bias', 'dark'):
                if name in self.tables:
                    work.sub_(self.tables[name])
            if 'flat' in self.tables:
                work.mul_(self.tables['flat'])
            if cal is not None and cal.gain_e_per_adu is not None:
                work.mul_(float(cal.gain_e_per_adu))
            # Preserve CPU rejection precedence: invalid raw, raw saturation,
            # invalid calibration, then the configured detector saturation.
            if has_cal_op:
                calibrated_finite = torch.isfinite(work).flatten(1).all(1)
                codes[~calibrated_finite] = 2
            if saturated is not None:
                codes[saturated] = 1
            if not is_int:
                codes[~finite] = 2
            if work.ndim == 4:
                work = .25*work[..., 0] + .5*work[..., 1] + .25*work[..., 2]
            if self.scale == 2:
                n, h, w = work.shape
                work = work[:, :h//2*2, :w//2*2].reshape(n, h//2, 2, w//2, 2).mean((2, 4))
            # preprocess.NOISE_OPERATOR: second differences across, then down.
            padded = F.pad(work[:, None], (1, 1, 1, 1), mode='replicate')[:, 0]
            across = padded[:, :, :-2] - 2*padded[:, :, 1:-1] + padded[:, :, 2:]
            residual = across[:, :-2] - 2*across[:, 1:-1] + across[:, 2:]
            smooth = self._filter(self._filter(work, 1), 2)
            padded = F.pad(smooth[:, None], (1, 1, 1, 1), mode='replicate')[:, 0]
            vertical = padded[:, :-2, 1:-1] - 2*smooth + padded[:, 2:, 1:-1]
            horizontal = padded[:, 1:-1, :-2] - 2*smooth + padded[:, 1:-1, 2:]
            planes = torch.stack((smooth, vertical+horizontal, residual), dim=1).cpu().numpy()
            flags = codes.cpu().numpy()
            items.extend((plane[0], plane[1], plane[2], int(flag), self.scale) for plane, flag in zip(planes, flags))
        return items

    @staticmethod
    def measure(item, surface=False):
        from planetrecon.pipeline.preprocess import N_MEASUREMENTS, measure_filtered
        smooth, laplacian, residual, code, scale = item
        values, status = (np.nan,)*N_MEASUREMENTS, 'invalid' if code == 2 else 'saturated'
        if code == 0:
            *values, status = measure_filtered(smooth, scale, laplacian, residual, surface=surface)
            if status == 'ok' and not np.isfinite(values).all():
                status = 'invalid'
        return values, status
