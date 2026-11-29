"""Lossless, ordered SER filtering using validated preprocessing selections."""
from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

from planetrecon.export import ExportCancelled
from planetrecon.io import open_source
from planetrecon.io.ser import SERSource, SER_HEADER_SIZE, NAME_TO_COLOR
from planetrecon.pipeline.preprocess import best_frame_mask
from planetrecon.pipeline.preprocess_cache import effective_selection, load_cache


@dataclass(frozen=True)
class SERExportReport:
    path: Path
    n_input: int
    n_written: int
    has_timestamps: bool


def quality_threshold(value):
    if value is None:
        return None
    try:
        threshold = float(value)
    except (ValueError, TypeError):
        raise ValueError('Export quality must be a finite, non-negative score') from None
    if isinstance(value, bool) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError('Export quality must be a finite, non-negative score')
    return threshold


def export_frame_mask(selection, percent, mode, minimum_quality=None):
    """Use either the stack selection or a strict absolute estimator-score cutoff."""
    threshold = quality_threshold(minimum_quality)
    if threshold is None:
        return best_frame_mask(selection, percent, mode)
    scores = selection.measurements[:, 0]
    return selection.accepted & np.isfinite(scores) & (scores > threshold)


def export_filtered_ser(source_path, destination, config, *, cache_path=None,
                        expected_digest=None, validation=None, overwrite=False,
                        should_cancel=None, on_progress=None, minimum_quality=None, verify_cache=True):
    """Copy selected full detector frames verbatim, never quality-sort them.

    Calibration settings are used to validate the measurements only.
    Output pixels remain uncalibrated, uncropped and unnormalised. Explicit
    Bayer/endian interpretation is recorded in the output's ecosystem header.
    minimum_quality overrides stack selection with a strict absolute quality
    score threshold, retaining preprocessing exclusions (including size limits).
    verify_cache=False trusts a cache whose header, timestamps and calibration match
    without hashing the capture (see load_cache).
    """
    minimum_quality = quality_threshold(minimum_quality)
    source_path, destination = Path(source_path), Path(destination)
    if source_path.suffix.lower() != '.ser' or destination.suffix.lower() != '.ser':
        raise ValueError('Filtered SER export requires a SER input and .ser output')
    if not config.frame_preselection:
        raise ValueError('Enable cached preprocessing to export the selected quality/size range')
    if (destination.resolve() == source_path.resolve()
            or destination.exists() and destination.samefile(source_path)):
        raise ValueError('Filtered export cannot replace the input capture')
    if (destination.exists() or destination.is_symlink()) and not overwrite:
        raise FileExistsError(destination)

    def cancelled():
        if should_cancel is not None and should_cancel():
            raise ExportCancelled('SER export cancelled')

    def progress(stage, done, total):
        cancelled()
        if on_progress is not None:
            on_progress(stage, done, total)

    def stamp():
        stat = source_path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    temporary = None
    cancelled()
    before = stamp()
    try:
        options = dict(bayer_override=config.bayer_override, endian_override=config.endian_override,
                       endian_convention=config.endian_convention,
                       recover_complete_frames=config.recover_complete_frames)
        with SERSource(source_path, **options) as raw:
            measured = raw if config.region is None else open_source(source_path, region=config.region, **options)
            try:
                progress('Validating capture', 0, raw.n_frames())
                selection, report = load_cache(measured, config, path=cache_path, validation=validation,
                    verify=verify_cache, should_cancel=should_cancel, on_progress=lambda done, total: progress('Validating capture', done, total))
                if selection is None:
                    raise ValueError(report.get('reason', 'Preprocess this capture before exporting'))
                if expected_digest is not None and selection.digest != expected_digest:
                    raise ValueError('Preprocessing changed; reload the quality graph before exporting')
                selection, report = effective_selection(selection, report, config)
                indices = np.flatnonzero(export_frame_mask(selection, config.stack_percent,
                                                           config.frame_selection_mode, minimum_quality))
                if not indices.size:
                    raise ValueError('No frames remain inside the selected quality and size limits')
                timestamps = raw.timestamps()
                # Preserve opaque header text bytes rather than decoding/re-encoding.
                raw._file.seek(0)
                header = bytearray(raw._file.read(SER_HEADER_SIZE))
                struct.pack_into('<i', header, 18, NAME_TO_COLOR[raw.color_mode()])
                struct.pack_into('<i', header, 22, 0 if raw._little() else 1)
                struct.pack_into('<i', header, 38, len(indices))
                destination.parent.mkdir(parents=True, exist_ok=True)
                frame_bytes = raw.header.frame_bytes
                # Coalesce contiguous runs into bounded buffer copies (max ~8 MiB).
                max_run = max(1, (8 * 1024 * 1024) // max(frame_bytes, 1))
                buf = bytearray(min(max_run, len(indices)) * frame_bytes)
                mv = memoryview(buf)
                n_total = len(indices)
                report_step = max(1, n_total // 100)
                with tempfile.NamedTemporaryFile(mode='wb', dir=destination.parent,
                        prefix='.'+destination.name+'.', suffix='.tmp', delete=False) as output:
                    temporary = Path(output.name)
                    output.write(header)
                    progress('Exporting SER', 0, n_total)
                    pos = 0
                    next_report = report_step
                    while pos < n_total:
                        cancelled()
                        start_idx = int(indices[pos])
                        end_pos = pos + 1
                        limit = min(n_total, pos + max_run)
                        while end_pos < limit and int(indices[end_pos]) == start_idx + (end_pos - pos):
                            end_pos += 1
                        run_len = end_pos - pos
                        need = run_len * frame_bytes
                        raw._file.seek(SER_HEADER_SIZE + start_idx * frame_bytes)
                        view = mv[:need]
                        got = raw._file.readinto(view)
                        if got != need:
                            raise OSError('SER frame truncated while open')
                        output.write(view)
                        pos = end_pos
                        if pos >= next_report or pos == n_total:
                            progress('Exporting SER', pos, n_total)
                            next_report = pos + report_step
                    if timestamps is not None:
                        output.write(np.asarray(timestamps[indices], dtype='<i8').tobytes())
                    output.flush()
                    os.fsync(output.fileno())
                cancelled()
                raw._check_input()
                if stamp() != before:
                    raise OSError('Input capture changed during export; output was not published')
                if overwrite:
                    os.replace(temporary, destination)
                else:
                    # Atomic no-clobber publication also handles another writer
                    # creating the destination after the initial existence check.
                    os.link(temporary, destination)
                    temporary.unlink()
                temporary = None
                return SERExportReport(destination, raw.n_frames(), len(indices), timestamps is not None)
            finally:
                if measured is not raw:
                    measured.close()
    except InterruptedError as exc:
        raise ExportCancelled('SER export cancelled') from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
