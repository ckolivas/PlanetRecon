"""A stacking region: a capture read through a rectangular window of its detector.

Opening a capture with ``region=(x, y, width, height)`` gives a source whose
frames are that window of the detector, so preprocessing, geometry, moons and
stacking all work on the subsection, and the result is its size. Positions
(centres, moons) are then in the region's pixels. On a colour filter array the
window starts on even rows and columns, so the pattern is unchanged.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from planetrecon.detector import is_bayer
from planetrecon.io.source import FieldValue, FrameSource, ObservationMetadata

MIN_SIZE = 16


def parse_region(value):
    """(x, y, width, height) as ints from a sequence or "x, y, width, height" text; ValueError otherwise."""
    if isinstance(value, str):
        parts = [p for p in value.translate(str.maketrans(',()[]', '     ')).split() if p]
        try:
            value = [int(p) for p in parts]
        except ValueError:
            raise ValueError('region: enter x, y, width, height in whole pixels') from None
    try:
        values = tuple(value)
    except TypeError:
        raise ValueError('region must be x, y, width, height') from None
    if len(values) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in values):
        raise ValueError('region must be four whole numbers: x, y, width, height')
    x, y, w, h = (int(v) for v in values)
    if x < 0 or y < 0:
        raise ValueError('region x and y must not be negative')
    if w < MIN_SIZE or h < MIN_SIZE:
        raise ValueError(f'region width and height must be at least {MIN_SIZE} pixels')
    return x, y, w, h


def region_text(region):
    return '' if region is None else ', '.join(str(v) for v in region)


def region_suffix(region):
    """The part of a cache name that tells regions apart."""
    return '' if region is None else '.region-{}-{}-{}x{}'.format(*region)


class RegionSource(FrameSource):
    """``base`` read through the detector window ``region`` (x, y, width, height)."""

    def __init__(self, base, region):
        x, y, w, h = parse_region(region)
        height, width = base.frame_shape()[:2]
        if x + w > width or y + h > height:
            base.close()
            raise ValueError(f'region {x}, {y}, {w}, {h} extends beyond the {width}x{height} frame')
        if is_bayer(base.color_mode()) and (x % 2 or y % 2):
            base.close()
            raise ValueError('a colour (Bayer) region must start on an even row and column')
        self.base = base
        self.region = (x, y, w, h)
        self.window = (slice(y, y + h), slice(x, x + w))

    def full_shape(self):
        return tuple(self.base.frame_shape())

    def metadata(self) -> ObservationMetadata:
        meta = self.base.metadata()
        x, y, w, h = self.region
        extras = {**meta.extras, 'stack_region': FieldValue(
            {'x': x, 'y': y, 'width': w, 'height': h, 'detector_width': meta.width, 'detector_height': meta.height},
            'user', 'Detector pixels stacked; positions are in this region\'s pixels.')}
        return replace(meta, width=w, height=h, extras=extras)

    def n_frames(self) -> int:
        return self.base.n_frames()

    def frame_shape(self) -> tuple[int, ...]:
        return (self.region[3], self.region[2], *self.base.frame_shape()[2:])

    def color_mode(self) -> str:
        return self.base.color_mode()

    def timestamps(self):
        return self.base.timestamps()

    def timestamp_scale_s(self) -> float:
        return self.base.timestamp_scale_s()

    def read_raw(self, index: int) -> np.ndarray:
        read_region = getattr(self.base, 'read_region', None)
        if read_region is not None:
            return read_region(index, *self.region)
        return np.ascontiguousarray(self.base.read_raw(index)[self.window])

    def close(self) -> None:
        self.base.close()
