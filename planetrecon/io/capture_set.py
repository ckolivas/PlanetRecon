"""Several captures of one target stacked as one: a time-ordered concatenation.

A capture set is a small JSON file (``*.planetrecon-set``) naming its member
captures. Opening it gives one ``FrameSource`` whose frames are the members'
frames in time order, with their recorded timestamps, so preprocessing, the
motion models and stacking treat the set as a single long observation.

Members must share the detector interpretation (frame shape, colour mode, bit
depth, units) and record frame times on the same clock. Each member keeps its
own preprocessing cache; the set adds its own geometry estimate. Members taken
after repositioning may be turned slightly on the detector: the motion stack
measures one orientation per member against the reference member
(``pipeline.capture_orientation``).
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from planetrecon.io.source import FieldValue, FrameSource, ObservationMetadata

SET_SUFFIX = '.planetrecon-set'
SET_SCHEMA = 'planetrecon-capture-set-1'
MAX_SET_BYTES = 1 << 20

# WinJUPOS / FireCapture capture time: YYYY-MM-DD-HHMM_T, T in tenths of a minute.
_WINJUPOS_TIME = re.compile(r'(\d{4}-\d{2}-\d{2})-(\d{2})(\d{2})_(\d)(?!\d)')
# SER trailer ticks: 100 ns from 0001-01-01 UTC.
_TICK_S = 1e-7


def is_capture_set(path) -> bool:
    return Path(path).suffix.lower() == SET_SUFFIX


def read_capture_set(path) -> list[Path]:
    """Member capture paths of a set file; relative names are beside the set file."""
    path = Path(path)
    if path.stat().st_size > MAX_SET_BYTES:
        raise ValueError(f'{path.name} is too large to be a capture set')
    try:
        data = json.loads(path.read_text())
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'{path.name} is not a capture set: {exc}') from None
    if not isinstance(data, dict) or data.get('schema') != SET_SCHEMA:
        raise ValueError(f'{path.name} is not a {SET_SCHEMA} capture set')
    members = data.get('captures')
    if not isinstance(members, list) or not all(isinstance(m, str) and m for m in members):
        raise ValueError(f'{path.name} lists no captures')
    return [(path.parent / m) if not Path(m).is_absolute() else Path(m) for m in members]


def _relative(member: Path, directory: Path) -> str:
    try:
        return str(member.resolve().relative_to(directory.resolve()))
    except ValueError:
        return str(member.resolve())


def write_capture_set(path, members) -> Path:
    """Write a set file listing ``members`` (relative to it when beside or below it)."""
    path = Path(path)
    if not is_capture_set(path):
        path = path.with_name(path.name + SET_SUFFIX)
    members = [Path(m) for m in members]
    if len(members) < 2:
        raise ValueError('a capture set needs at least two captures')
    if len({m.resolve() for m in members}) != len(members):
        raise ValueError('a capture set lists each capture once')
    for member in members:
        if is_capture_set(member):
            raise ValueError('a capture set cannot contain another capture set')
        if not member.is_file():
            raise FileNotFoundError(member)
    text = json.dumps({'schema': SET_SCHEMA, 'captures': [_relative(m, path.parent) for m in members]}, indent=2)
    path.write_text(text + '\n')
    return path


def _ticks_time(tick) -> datetime | None:
    lo = (datetime(1900, 1, 1) - datetime(1, 1, 1)).days * 864000000000
    hi = (datetime(2101, 1, 1) - datetime(1, 1, 1)).days * 864000000000
    if not lo <= int(tick) < hi:
        return None
    return datetime(1, 1, 1) + timedelta(microseconds=int(tick) // 10)


def default_set_path(members, **options) -> Path:
    """Beside the first member, named like a capture at the set's midpoint (WinJUPOS time)."""
    from planetrecon.io.source import open_source
    members = [Path(m) for m in members]
    spans = []
    options = {k: v for k, v in options.items() if k != 'region'}
    for member in members:
        with open_source(member, **options) as source:
            ticks = source.timestamps()
            if ticks is None or not len(ticks):
                raise ValueError(f'{member.name} records no frame times; a capture set needs them')
            spans.append((int(ticks[0]), int(ticks[-1]), source.timestamp_scale_s(), member))
    spans.sort(key=lambda s: s[0])
    first = spans[0][3]
    stem = first.stem
    match = _WINJUPOS_TIME.search(stem)
    middle = (spans[0][0] + max(s[1] for s in spans)) // 2
    time = _ticks_time(middle) if spans[0][2] == _TICK_S else None
    if match is not None and time is not None:
        stem = stem[:match.start()] + f'{time:%Y-%m-%d-%H%M}_{time.second // 6}' + stem[match.end():]
    else:
        stem += '-set'
    return first.with_name(stem + SET_SUFFIX)


def capture_set_for(members, **options) -> Path:
    """The set file for ``members``: an existing one beside the first capture listing exactly
    these captures, else a new one there (named at the set midpoint, never replacing a file)."""
    members = [Path(m) for m in members]
    wanted = {m.resolve() for m in members}
    path = default_set_path(members, **options)
    candidate, count = path, 2
    while candidate.exists() or candidate.is_symlink():
        try:
            if {m.resolve() for m in read_capture_set(candidate)} == wanted:
                return candidate
        except (OSError, ValueError):
            pass
        candidate = path.with_name(f'{path.name[:-len(SET_SUFFIX)]}-{count}{SET_SUFFIX}')
        count += 1
    return write_capture_set(candidate, members)


class CaptureSet(FrameSource):
    """Member captures as one source, ordered by their first recorded frame time."""

    def __init__(self, path, **options):
        from planetrecon.io.source import open_source
        self.path = Path(path)
        # A stacking region applies to every member capture.
        self.region = options.get('region')
        members = read_capture_set(self.path)
        if len(members) < 2:
            raise ValueError('a capture set needs at least two captures')
        sources = []
        try:
            for member in members:
                if is_capture_set(member):
                    raise ValueError('a capture set cannot contain another capture set')
                sources.append(open_source(member, **options))
            self._init_members(sources)
        except Exception:
            for source in sources:
                source.close()
            raise

    def _init_members(self, sources):
        first = sources[0]
        reference = (tuple(first.frame_shape()), first.color_mode(), first.metadata().bit_depth,
                     first.metadata().units)
        timed = []
        for source in sources:
            name = Path(source.metadata().path).name
            found = (tuple(source.frame_shape()), source.color_mode(), source.metadata().bit_depth,
                     source.metadata().units)
            if found != reference:
                raise ValueError(f'{name} differs from {Path(first.metadata().path).name} in frame size, '
                                 'colour, bit depth or units; a capture set needs matching captures')
            ticks = source.timestamps()
            if ticks is None or len(ticks) != source.n_frames() or not len(ticks):
                raise ValueError(f'{name} records no frame times; stacking several captures needs them')
            if source.timestamp_scale_s() != first.timestamp_scale_s():
                raise ValueError(f'{name} records frame times in different units')
            timed.append((ticks[0], ticks[-1], source, np.asarray(ticks)))
        timed.sort(key=lambda t: t[0])
        for (_, end, a, _), (start, _, b, _) in zip(timed, timed[1:]):
            if start <= end:
                raise ValueError(f'{Path(a.metadata().path).name} and {Path(b.metadata().path).name} '
                                 'overlap in time; a capture set needs separate captures')
        self.members = [t[2] for t in timed]
        ticks = [t[3] for t in timed]
        self._ticks = np.concatenate(ticks)
        counts = np.array([s.n_frames() for s in self.members], dtype=np.int64)
        self.starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        self._n = int(counts.sum())
        if self.region is not None:
            self.region = self.members[0].region
            self.window = self.members[0].window
            self.full_shape = self.members[0].full_shape

    # Member bookkeeping ------------------------------------------------------------------------

    def member_ranges(self) -> list[tuple[int, int]]:
        """(first, stop) frame indices of each member in set order."""
        return [(int(s), int(s + m.n_frames())) for s, m in zip(self.starts, self.members)]

    def member_of(self, indices):
        """Member number of each set frame index."""
        return np.searchsorted(self.starts, np.asarray(indices), side='right') - 1

    def member_names(self) -> list[str]:
        return [Path(m.metadata().path).name for m in self.members]

    def backing_files(self) -> list[Path]:
        return [Path(m.metadata().path) for m in self.members]

    # FrameSource --------------------------------------------------------------------------------

    def metadata(self) -> ObservationMetadata:
        from planetrecon.geometry.pose import capture_timing
        first = self.members[0].metadata()
        extras = {k: v for k, v in first.extras.items()
                  if k in ('color_id', 'little_endian_flag', 'endian_convention', 'observer', 'instrument',
                           'telescope', 'datetime_utc_ticks', 'ser_operator_version', 'bayer_override',
                           'endian_override', 'mono_or_bayer_choice')}
        exposures = {m.metadata().extras['exposure_s'].value if 'exposure_s' in m.metadata().extras else None
                     for m in self.members}
        warnings = []
        if len(exposures) == 1 and None not in exposures:
            extras['exposure_s'] = first.extras['exposure_s']
        elif len(exposures) > 1:
            warnings.append('capture_set_exposures_differ: the captures record different exposures; '
                            'enter one to correct their mid-exposure times')
        extras['capture_timing'] = FieldValue(capture_timing(self), 'measured',
                                              'First-to-last frame-start span of the whole set, gaps included.')
        if 'stack_region' in first.extras:
            extras['stack_region'] = first.extras['stack_region']
        extras['capture_set'] = FieldValue([
            {'path': str(m.metadata().path), 'first_frame': int(s), 'n_frames': int(m.n_frames())}
            for s, m in zip(self.starts, self.members)], 'user', 'Member captures in time order.')
        if warnings:
            extras['warnings'] = FieldValue(warnings, 'inferred')
        return ObservationMetadata(path=str(self.path), n_frames=self._n, width=first.width, height=first.height,
                                   color_mode=first.color_mode, bit_depth=first.bit_depth, endian=first.endian,
                                   units=first.units, extras=extras)

    def n_frames(self) -> int:
        return self._n

    def frame_shape(self) -> tuple[int, ...]:
        return tuple(self.members[0].frame_shape())

    def color_mode(self) -> str:
        return self.members[0].color_mode()

    def timestamps(self):
        return self._ticks.copy()

    def timestamp_scale_s(self) -> float:
        return float(self.members[0].timestamp_scale_s())

    def read_raw(self, index: int) -> np.ndarray:
        index = int(index)
        if index < 0 or index >= self._n:
            raise IndexError(index)
        k = int(self.member_of(index))
        return self.members[k].read_raw(index - int(self.starts[k]))

    def close(self) -> None:
        for member in self.members:
            member.close()
