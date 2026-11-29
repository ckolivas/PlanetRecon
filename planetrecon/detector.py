"""CFA sampling, green proxy, and joint RGB accumulation adjoints."""

from __future__ import annotations

import numpy as np


BAYER_PATTERNS = {
    "RGGB": (("R", "G"), ("G", "B")),
    "GRBG": (("G", "R"), ("B", "G")),
    "GBRG": (("G", "B"), ("R", "G")),
    "BGGR": (("B", "G"), ("G", "R")),
}
CHANNEL_INDEX = {"R": 0, "G": 1, "B": 2}


def is_bayer(color_mode: str) -> bool:
    return color_mode in BAYER_PATTERNS


def cfa_labels(height: int, width: int, pattern: str, origin_xy=(0, 0)) -> np.ndarray:
    if pattern not in BAYER_PATTERNS:
        raise ValueError(f"unknown Bayer pattern {pattern!r}")
    ox, oy = int(origin_xy[0]) % 2, int(origin_xy[1]) % 2
    # A four-site lattice needs neither full detector coordinate grids nor
    # Python objects. Fixed-width labels also make per-channel masks vectorized
    # native comparisons instead of a Python string comparison at every pixel.
    tiles = BAYER_PATTERNS[pattern]
    labels = np.empty((height, width), dtype='U1')
    for y in range(2):
        for x in range(2):
            labels[y::2, x::2] = tiles[(y + oy) % 2][(x + ox) % 2]
    return labels


def channel_mask(labels: np.ndarray, channel: str) -> np.ndarray:
    return labels == channel


def extract_green_proxy(raw: np.ndarray, pattern: str, origin_xy=(0, 0)) -> np.ndarray:
    """Full-res green field: measured G sites, neighbour mean elsewhere."""
    if pattern not in BAYER_PATTERNS:
        raise ValueError(f"unknown Bayer pattern {pattern!r}")
    raw = np.asarray(raw, dtype=np.float64)
    h, w = raw.shape
    ox, oy = int(origin_xy[0]) % 2, int(origin_xy[1]) % 2
    g_parity = (0 if pattern in ("GRBG", "GBRG") else 1) ^ ((ox + oy) & 1)
    filled = raw.copy()
    if h == 0 or w == 0:
        return filled
    for sy, sx in ((0, 1 - g_parity), (1, g_parity)):
        if sy >= h or sx >= w:
            continue
        ny = (h - sy + 1) // 2
        nx = (w - sx + 1) // 2
        acc = np.zeros((ny, nx), dtype=np.float64)
        w_row = np.zeros(ny, dtype=np.float64)
        w_col = np.zeros(nx, dtype=np.float64)
        # Below: y + 1 < h
        n_below = (h - 1 - sy + 1) // 2 if sy + 1 < h else 0
        if n_below:
            acc[:n_below] += raw[sy + 1 : sy + 1 + 2 * n_below : 2, sx::2]
            w_row[:n_below] += 1.0
        # Above: y - 1 >= 0
        if sy == 1:
            acc += raw[0 : 2 * ny : 2, sx::2]
            w_row += 1.0
        elif ny > 1:
            acc[1:] += raw[1 : 2 * ny - 1 : 2, sx::2]
            w_row[1:] += 1.0
        # Right: x + 1 < w
        n_right = (w - 1 - sx + 1) // 2 if sx + 1 < w else 0
        if n_right:
            acc[:, :n_right] += raw[sy::2, sx + 1 : sx + 1 + 2 * n_right : 2]
            w_col[:n_right] += 1.0
        # Left: x - 1 >= 0
        if sx == 1:
            acc += raw[sy::2, 0 : 2 * nx : 2]
            w_col += 1.0
        elif nx > 1:
            acc[:, 1:] += raw[sy::2, 1 : 2 * nx - 1 : 2]
            w_col[1:] += 1.0
        denom = np.maximum(w_row[:, None] + w_col[None, :], 1.0)
        filled[sy::2, sx::2] = acc / denom
    return filled


def _neighbour_sum(plane):
    # Keep this order identical for measured intensities and sample counts.
    acc = np.zeros_like(plane, dtype=np.float64)
    acc[:-1] += plane[1:]
    acc[1:] += plane[:-1]
    acc[:, :-1] += plane[:, 1:]
    acc[:, 1:] += plane[:, :-1]
    acc[:-1, :-1] += plane[1:, 1:]
    acc[1:, 1:] += plane[:-1, :-1]
    acc[:-1, 1:] += plane[1:, :-1]
    acc[1:, :-1] += plane[:-1, 1:]
    return acc


def _demosaic_geometry(shape, pattern, origin_xy):
    labels = cfa_labels(*shape, pattern, origin_xy)
    for name, idx in CHANNEL_INDEX.items():
        mask = channel_mask(labels, name)
        missing = ~mask
        divisor = np.clip(_neighbour_sum(mask)[missing], 1.0, None)
        yield idx, mask, missing, divisor


def _demosaic_with_geometry(raw, geometry):
    rgb = np.zeros(raw.shape + (3,), dtype=np.float64)
    for idx, mask, missing, divisor in geometry:
        plane = np.zeros_like(raw)
        plane[mask] = raw[mask]
        acc = _neighbour_sum(plane)
        plane[missing] = acc[missing] / divisor
        rgb[..., idx] = plane
    return rgb


def bilinear_demosaic(raw: np.ndarray, pattern: str, origin_xy=(0, 0)) -> np.ndarray:
    """Conventional demosaic-first comparison path. Labelled, not the joint solve."""
    raw = np.asarray(raw, dtype=np.float64)
    return _demosaic_with_geometry(raw, _demosaic_geometry(raw.shape, pattern, origin_xy))


class PreparedBilinearDemosaic:
    """Run-owned CFA geometry; no images or global shape cache are retained."""

    def __init__(self, shape, pattern, origin_xy=(0, 0)):
        self.shape = tuple(shape)
        self._geometry = tuple(_demosaic_geometry(self.shape, pattern, origin_xy))
        for _, mask, missing, divisor in self._geometry:
            for array in (mask, missing, divisor):
                array.setflags(write=False)

    def __call__(self, raw):
        raw = np.asarray(raw, dtype=np.float64)
        if raw.shape != self.shape:
            raise ValueError('frame shape differs from prepared Bayer geometry')
        return _demosaic_with_geometry(raw, self._geometry)


def nearest_debayer_preview(raw: np.ndarray, pattern: str, origin_xy=(0, 0), stride=1) -> np.ndarray:
    """Display-only RGB: copy the closest measured site for each colour.

    Sampling is evaluated on the original detector lattice before preview
    reduction. No averaging or interpolation; ties choose a deterministic site.
    Temporary storage scales with the preview, not a full-resolution RGB image.
    """
    raw = np.asarray(raw)
    if raw.ndim != 2 or min(raw.shape) < 2 or pattern not in BAYER_PATTERNS:
        raise ValueError('nearest Bayer display requires a 2-D mosaic of at least 2 by 2 and a known pattern')
    if type(stride) is not int or stride < 1:
        raise ValueError('preview stride must be a positive integer')
    h,w = raw.shape
    y,x = np.arange(0,h,stride),np.arange(0,w,stride)
    labels = cfa_labels(2,2,pattern,origin_xy)
    rgb = np.empty((len(y),len(x),3),dtype=raw.dtype)
    for channel,index in CHANNEL_INDEX.items():
        best_distance = np.full((len(y),len(x)),np.iinfo(np.int64).max,dtype=np.int64)
        for py,px in np.argwhere(labels==channel):
            yy = py + 2*np.clip((y-py+1)//2,0,(h-1-py)//2)
            xx = px + 2*np.clip((x-px+1)//2,0,(w-1-px)//2)
            distance = (y-yy)[:,None]**2 + (x-xx)[None,:]**2
            closer = distance < best_distance
            values = raw[yy[:,None],xx[None,:]]
            rgb[...,index][closer] = values[closer]
            best_distance[closer] = distance[closer]
    return rgb


def bilinear_shift_zero(array: np.ndarray, shift_yx: tuple[float, float]) -> np.ndarray:
    """Bilinear translation with zero exterior, matching scipy.ndimage.shift(order=1, mode='grid-constant')."""
    src = np.asarray(array, dtype=np.float64)
    h, w = src.shape[:2]
    # ndimage.shift(..., shift=(dy, dx)) samples src at (y - dy, x - dx).
    sy, sx = -float(shift_yx[0]), -float(shift_yx[1])
    fy = int(np.floor(sy))
    fx = int(np.floor(sx))
    wy = sy - fy
    wx = sx - fx
    out = np.zeros_like(src, dtype=np.float64)
    for oy, cy in ((fy, 1.0 - wy), (fy + 1, wy)):
        if cy == 0.0:
            continue
        dst_y0 = max(0, -oy)
        dst_y1 = min(h, h - oy)
        if dst_y0 >= dst_y1:
            continue
        src_y = slice(dst_y0 + oy, dst_y1 + oy)
        dst_y = slice(dst_y0, dst_y1)
        for ox, cx in ((fx, 1.0 - wx), (fx + 1, wx)):
            wt = cy * cx
            if wt == 0.0:
                continue
            dst_x0 = max(0, -ox)
            dst_x1 = min(w, w - ox)
            if dst_x0 >= dst_x1:
                continue
            out[dst_y, dst_x0:dst_x1] += wt * src[src_y, dst_x0 + ox : dst_x1 + ox]
    return out


def cfa_accumulate(
    raw: np.ndarray,
    shift_xy: tuple[float, float],
    pattern: str,
    origin_xy=(0, 0),
) -> tuple[np.ndarray, np.ndarray]:
    """Scatter each CFA sample onto its colour plane after the inverse shift.

    Green G1 and G2 update the same green radiance field.
    """
    if pattern not in BAYER_PATTERNS:
        raise ValueError(f"unknown Bayer pattern {pattern!r}")
    raw = np.asarray(raw, dtype=np.float64)
    h, w = raw.shape
    ox, oy = int(origin_xy[0]) % 2, int(origin_xy[1]) % 2
    tiles = BAYER_PATTERNS[pattern]
    rgb = np.zeros((h, w, 3), dtype=np.float64)
    weight = np.zeros((h, w, 3), dtype=np.float64)
    sy, sx = float(shift_xy[1]), float(shift_xy[0])
    # ndimage.shift(..., shift=(-sy, -sx)) samples src at (y + sy, x + sx).
    fy = int(np.floor(sy))
    fx = int(np.floor(sx))
    wy = sy - fy
    wx = sx - fx
    planes = np.zeros((h, w, 3), dtype=np.float64)
    masks = np.zeros((h, w, 3), dtype=np.float64)
    for y_sub in range(2):
        for x_sub in range(2):
            idx = CHANNEL_INDEX[tiles[(y_sub + oy) % 2][(x_sub + ox) % 2]]
            planes[y_sub::2, x_sub::2, idx] = raw[y_sub::2, x_sub::2]
            masks[y_sub::2, x_sub::2, idx] = 1.0
    for off_y, cy in ((fy, 1.0 - wy), (fy + 1, wy)):
        if cy == 0.0:
            continue
        dst_y0 = max(0, -off_y)
        dst_y1 = min(h, h - off_y)
        if dst_y0 >= dst_y1:
            continue
        src_y = slice(dst_y0 + off_y, dst_y1 + off_y)
        dst_y = slice(dst_y0, dst_y1)
        for off_x, cx in ((fx, 1.0 - wx), (fx + 1, wx)):
            wt = cy * cx
            if wt == 0.0:
                continue
            dst_x0 = max(0, -off_x)
            dst_x1 = min(w, w - off_x)
            if dst_x0 >= dst_x1:
                continue
            src_x = slice(dst_x0 + off_x, dst_x1 + off_x)
            dst_x = slice(dst_x0, dst_x1)
            rgb[dst_y, dst_x] += wt * planes[src_y, src_x]
            weight[dst_y, dst_x] += wt * masks[src_y, src_x]
    return rgb, weight
