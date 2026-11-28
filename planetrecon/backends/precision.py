"""Floating-point precision of the grouped CUDA motion path.

Registration work (filtered and resampled planes, alignment-point and local
quality correlations, residual fields) runs in ``REGISTRATION`` precision.
Geometry coordinates, field solves, peak decisions and every accumulated sum
stay float64. Measured on real captures, float32 registration moves the
displacement fields by about 2e-4 px rms and leaves stacks far below their
noise floor (docs/alignment-points.md); tests set float64 to compare
the device path with the CPU reference exactly.
"""
import torch

REGISTRATION = torch.float32

# Alignment-point blending footprints (per-pixel frame weights) are summed in
# BLEND precision, then applied in float64; a relative weight error of ~1e-7.
BLEND = torch.float32

# Where samples are deposited, the rotating globe's map (backends.triton_warp._globe_map)
# runs in GLOBE_MAP after a float64 ray entry: only the small spin displacement passes
# through float32, about 1e-5 px rms on a 160 px Jupiter (1.6e-4 px at most for a 600 px
# globe). The field mapping, the coordinates returned and every sum stay float64. Consumer
# GPUs run float64 at 1/64 of the float32 rate (kernel 2.4 -> 0.6 ms for 8 frames of
# 404 x 404). On a 1-in-20 subsample of the 2021-09-13 Jupiter capture this changed the
# stack by 4.5e-6 ADU rms. Maps that render predictions for registration stay float64:
# errors of 7e-6 px there flipped registration decisions in a synthetic surface stack
# (0.1% of its peak), which float64 renders keep exactly as before.
GLOBE_MAP = torch.float32
