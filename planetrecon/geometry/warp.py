"""Bilinear sampling, its adjoint, and measurement scatter."""

from __future__ import annotations

import numpy as np


def _weights(y, x):
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    y, x = np.broadcast_arrays(y, x)
    finite = np.isfinite(y) & np.isfinite(x)
    y = np.where(finite, y, -2.0)
    x = np.where(finite, x, -2.0)
    # Round-off from composed rotations must not invent direct CFA support at
    # another colour site. Use the same coordinates for sampling and adjoints.
    yr = np.rint(y)
    xr = np.rint(x)
    y = np.where(np.abs(y - yr) < 1e-10, yr, y)
    x = np.where(np.abs(x - xr) < 1e-10, xr, x)
    y0f = np.floor(y)
    x0f = np.floor(x)
    wy = y - y0f
    wx = x - x0f
    return y0f.astype(np.int64), x0f.astype(np.int64), wy, wx


def bilinear_sample(src: np.ndarray, y, x, fill: float = 0.0) -> np.ndarray:
    """Sample ``src[y, x]`` with bilinear interpolation. Out-of-bounds is ``fill``."""
    src = np.asarray(src, dtype=np.float64)
    h, w = src.shape[:2]
    y0, x0, wy, wx = _weights(y, x)
    y1, x1 = y0 + 1, x0 + 1
    omy, omx = 1.0 - wy, 1.0 - wx
    corners = (
        (y0, x0, omy * omx),
        (y0, x1, omy * wx),
        (y1, x0, wy * omx),
        (y1, x1, wy * wx),
    )
    acc = np.zeros(y0.shape + src.shape[2:], dtype=np.float64)
    fill_val = float(fill)
    need_cov = fill_val != 0.0
    covered = np.zeros(y0.shape, dtype=np.float64) if need_cov else None
    is_3d = src.ndim == 3
    for yi, xi, wt in corners:
        valid = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)
        if not np.any(valid):
            continue
        wv = wt[valid]
        vals = src[yi[valid], xi[valid]]
        acc[valid] += (wv[:, None] if is_3d else wv) * vals
        if need_cov:
            covered[valid] += wv
    if need_cov:
        missing = 1.0 - covered
        acc += (missing[..., None] if is_3d else missing) * fill_val
    return acc


def bilinear_sample_adjoint(dest: np.ndarray, y, x, src_shape: tuple[int, int]) -> np.ndarray:
    """Adjoint of :func:`bilinear_sample` with fill 0, mapping dest → src."""
    dest = np.asarray(dest, dtype=np.float64)
    h, w = int(src_shape[0]), int(src_shape[1])
    y0, x0, wy, wx = _weights(y, x)
    y1, x1 = y0 + 1, x0 + 1
    omy, omx = 1.0 - wy, 1.0 - wx
    corners = (
        (y0, x0, omy * omx),
        (y0, x1, omy * wx),
        (y1, x0, wy * omx),
        (y1, x1, wy * wx),
    )
    n_pix = h * w
    is_3d = dest.ndim == 3
    out = np.zeros((h, w) + dest.shape[2:], dtype=np.float64)
    for yi, xi, wt in corners:
        valid = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)
        if not np.any(valid):
            continue
        flat_idx = yi[valid] * w + xi[valid]
        wv = wt[valid]
        dv = dest[valid]
        if is_3d:
            for c in range(dest.shape[-1]):
                out[..., c] += np.bincount(flat_idx, weights=wv * dv[:, c], minlength=n_pix).reshape(h, w)
        else:
            out += np.bincount(flat_idx, weights=wv * dv, minlength=n_pix).reshape(h, w)
    return out


def bilinear_push(
    src: np.ndarray,
    y_dest,
    x_dest,
    dest_shape: tuple[int, int],
    valid: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Scatter source samples onto a destination canvas with bilinear weights.

    This is the measurement backprojection (push) used by geometry-aware
    accumulation. ``valid`` masks samples that must not contribute; ``weights``
    scales each sample's share (its value and its weight alike).
    """
    src = np.asarray(src, dtype=np.float64)
    h, w = int(dest_shape[0]), int(dest_shape[1])
    n_pix = h * w
    y0, x0, wy, wx = _weights(y_dest, x_dest)
    valid_arr = None if valid is None else np.asarray(valid, dtype=bool)
    y1, x1 = y0 + 1, x0 + 1
    omy = 1.0 - wy
    wy_s = wy
    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64)
        omy = omy * w_arr
        wy_s = wy_s * w_arr
    omx = 1.0 - wx
    corners = (
        (y0, x0, omy * omx),
        (y0, x1, omy * wx),
        (y1, x0, wy_s * omx),
        (y1, x1, wy_s * wx),
    )
    is_3d = src.ndim == 3
    accum = np.zeros((h, w) + src.shape[2:], dtype=np.float64)
    weight = np.zeros((h, w), dtype=np.float64)
    for yi, xi, wt in corners:
        inb = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w) & np.isfinite(wt)
        if valid_arr is not None:
            inb &= valid_arr
        if not np.any(inb):
            continue
        flat_idx = yi[inb] * w + xi[inb]
        wv = wt[inb]
        sv = src[inb]
        weight += np.bincount(flat_idx, weights=wv, minlength=n_pix).reshape(h, w)
        if is_3d:
            for c in range(src.shape[-1]):
                accum[..., c] += np.bincount(flat_idx, weights=wv * sv[:, c], minlength=n_pix).reshape(h, w)
        else:
            accum += np.bincount(flat_idx, weights=wv * sv, minlength=n_pix).reshape(h, w)
    if is_3d:
        weight = np.broadcast_to(weight[..., None], accum.shape).copy()
    return accum, weight
