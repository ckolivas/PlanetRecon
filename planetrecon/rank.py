"""Laplacian sharpness scoring."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve

from planetrecon import constants as C


LAPLACIAN_KERNEL = np.array(C.RANK_LAPLACIAN_KERNEL, dtype=np.float64)


def laplacian_score(
    image: np.ndarray,
    sky_mask: np.ndarray | None = None,
    border: int = C.RANK_BORDER_PX,
) -> float:
    work = np.asarray(image, dtype=np.float64)
    if sky_mask is not None:
        sky = np.asarray(sky_mask, dtype=bool)
        if sky.any():
            work = work - float(np.median(work[sky]))
    h, w = work.shape
    if border >= 1 and h > 2 * border and w > 2 * border:
        b = int(border)
        lap = (
            work[b - 1 : h - b - 1, b : w - b]
            + work[b + 1 : h - b + 1, b : w - b]
            + work[b : h - b, b - 1 : w - b - 1]
            + work[b : h - b, b + 1 : w - b + 1]
            - 4.0 * work[b : h - b, b : w - b]
        )
        return float(np.mean(lap * lap))
    lap = convolve(work, LAPLACIAN_KERNEL, mode="nearest")
    if border > 0:
        lap = lap[border:-border, border:-border]
    return float(np.mean(lap * lap))
