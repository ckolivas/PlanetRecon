"""Detector binning and OTF helpers."""

from __future__ import annotations

import numpy as np


def bin_box(image: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return image
    if image.shape[0] % factor or image.shape[1] % factor:
        raise ValueError(
            f"image shape {image.shape} is not divisible by bin factor {factor}"
        )
    ny, nx = image.shape
    return image.reshape(ny // factor, factor, nx // factor, factor).sum(axis=(1, 3))


def otf_from_centered_psf(psf: np.ndarray) -> np.ndarray:
    """OTF with DC at [0, 0] (numpy FFT layout)."""
    return np.fft.fft2(np.fft.ifftshift(psf))
