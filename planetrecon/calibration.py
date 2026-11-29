"""Detector-space calibration. Missing tables yield labelled approximate-noise."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Calibration:
    bias: np.ndarray | None = None
    dark: np.ndarray | None = None
    flat: np.ndarray | None = None
    gain_e_per_adu: float | None = None
    read_noise_e: float | None = None
    saturate_adu: float | None = None

    @property
    def mode(self) -> str:
        if self.gain_e_per_adu is None:
            return "approximate-noise"
        return "calibrated"

    def flat_scale(self, shape: tuple[int, ...]) -> np.ndarray | None:
        if self.flat is None:
            return None
        cached = self.__dict__.get("_flat_scale")
        if cached is not None:
            if cached.shape != shape:
                raise ValueError('flat must be finite, positive and match the raw detector frame shape')
            return cached
        flat = np.asarray(self.flat, dtype=np.float64)
        if flat.shape != shape or not np.isfinite(flat).all() or np.any(flat <= 0):
            raise ValueError('flat must be finite, positive and match the raw detector frame shape')
        # Flat illumination has arbitrary units. Form relative sensitivity
        # before correcting observations; an absolute floor changes the image
        # when the same flat is saved on a smaller numeric scale.
        relative = flat / flat.max()
        scale = float(np.median(relative)) / relative
        object.__setattr__(self, "_flat_scale", scale)
        return scale


def load_calibration(config, shape: tuple[int, ...], window=None) -> Calibration | None:
    """Load detector-lattice NPY tables, without broadcasting or pickle objects.

    Tables match the whole detector ``shape``; ``window`` (row and column slices) keeps
    the part a stacking region reads.
    """
    values = {name: getattr(config, name) for name in ("gain_e_per_adu", "read_noise_e", "saturate_adu")}
    for name in ("bias", "dark", "flat"):
        path = getattr(config, name + "_path")
        if path is None:
            values[name] = None
            continue
        array = np.load(path, allow_pickle=False)
        if not isinstance(array, np.ndarray):
            array.close()
            raise ValueError(f"{name} must be an NPY array")
        if array.shape != shape or array.dtype.kind not in "fiu" or not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must be finite and match the raw detector frame shape {shape}")
        if name == "flat" and np.any(array <= 0):
            raise ValueError("flat values must be positive")
        values[name] = np.asarray(array if window is None else array[window], dtype=np.float64)
    return Calibration(**values) if any(v is not None for v in values.values()) else None


def apply_calibration(frame: np.ndarray, cal: Calibration | None) -> tuple[np.ndarray, dict]:
    raw = np.asarray(frame)
    if cal is None:
        return np.asarray(raw, dtype=np.float64), {"mode": "approximate-noise", "saturated": False}
    sat = bool(np.any(raw >= cal.saturate_adu)) if cal.saturate_adu is not None else False
    needs_mut = (cal.bias is not None or cal.dark is not None
                 or cal.flat is not None or cal.gain_e_per_adu is not None)
    work = np.array(raw, dtype=np.float64, copy=True) if needs_mut else np.asarray(raw, dtype=np.float64)
    if cal.bias is not None:
        work -= cal.bias
    if cal.dark is not None:
        work -= cal.dark
    flat_scale = cal.flat_scale(work.shape)
    if flat_scale is not None:
        work *= flat_scale
    if cal.gain_e_per_adu is not None:
        work *= float(cal.gain_e_per_adu)
        units = "e-"
    else:
        units = "adu"
    return work, {"mode": cal.mode, "saturated": sat, "units": units}
