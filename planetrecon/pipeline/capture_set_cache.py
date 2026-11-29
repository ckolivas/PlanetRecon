"""Preprocessing for a capture set: each member's own cache, merged, plus a set geometry estimate.

Every member is screened and cached exactly as when it is opened alone, so its
cache serves both uses. The set's cache (beside the set file) records the merged
screening, the member caches it was made from and a geometry estimate measured
on the reference member, in the set's time base. It is valid only while every
member's cache still matches the digest it recorded.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from planetrecon.io.capture_set import SET_SCHEMA
from planetrecon.pipeline.preprocess import FrameSelection

SET_CACHE_SCHEMA = 'planetrecon-capture-set-preprocessing-1'
# Summary fields that describe one capture's screening, merged with frame offsets or per member.
_PER_MEMBER = ('statistics', 'n_measured', 'n_total', 'n_accepted', 'n_rejected', 'complete',
               'rejected_indices_by_reason', 'execution', 'timing', 'geometry_estimate',
               'geometry_analysis_config', 'geometry_analysis_mode', 'best_frame_selection',
               'transparency_compensation')


def member_config(source, config, member):
    """The configuration a member is preprocessed with alone: its own midpoint epoch, automatic anchor."""
    from planetrecon.geometry.pose import capture_timing
    timing = capture_timing(source.members[member], cadence_s=config.cadence_s)
    epoch = timing['duration_s'] / 2. if timing['status'] == 'available' else 0.
    return replace(config, reference_index=0, reference_epoch_s=epoch)


def merge_selections(source, selections, reference_member):
    """One FrameSelection over the set from the members' selections (set frame indices)."""
    columns = min(s.measurements.shape[1] for s in selections)
    accepted = np.concatenate([s.accepted for s in selections])
    measurements = np.concatenate([s.measurements[:, :columns] for s in selections])
    reasons = {}
    for start, selection in zip(source.starts, selections):
        for name, indices in selection.summary['rejected_indices_by_reason'].items():
            reasons.setdefault(name, []).extend(int(i) + int(start) for i in indices)
    first = selections[reference_member].summary
    summary = {key: value for key, value in first.items() if key not in _PER_MEMBER}
    summary.update(
        statistics=first['statistics'],
        n_measured=sum(s.summary['n_measured'] for s in selections),
        n_total=sum(s.summary['n_total'] for s in selections),
        n_accepted=int(accepted.sum()),
        n_rejected=int(sum(s.summary['n_measured'] for s in selections) - accepted.sum()),
        complete=all(s.summary['complete'] for s in selections),
        rejected_indices_by_reason=reasons,
        execution=first.get('execution'),
        capture_set={'schema': SET_SCHEMA, 'reference_member': int(reference_member),
                     'screening': 'each capture screened against its own statistics',
                     'members': [{'name': name, 'first_frame': int(start), 'n_frames': len(s.accepted),
                                  'n_accepted': int(s.accepted.sum()), 'digest': s.digest,
                                  'statistics': s.summary['statistics']}
                                 for name, start, s in zip(source.member_names(), source.starts, selections)]})
    return FrameSelection(accepted, measurements, summary)


def _set_identity(source, selections, config):
    result = {'schema': SET_CACHE_SCHEMA,
              'members': [{'name': name, 'n_frames': len(s.accepted), 'digest': s.digest, 'identity': s.identity}
                          for name, s in zip(source.member_names(), selections)]}
    if config.surface_target:
        result['target'] = 'surface'
    return result


def set_identity(source, config, calibration, should_cancel=None, on_progress=None):
    """The set's input identity from its members' full input identities (hashes every member)."""
    from planetrecon.pipeline.preprocess_cache import identity
    members = []
    for name, member in zip(source.member_names(), source.members):
        members.append({'name': name, 'identity': identity(member, config, calibration, should_cancel)})
    return {'schema': SET_CACHE_SCHEMA, 'members': members}


def _reference_member(source, config, selection):
    from planetrecon.pipeline.motion_reference import motion_reference_plan
    try:
        return motion_reference_plan(source, config, selection)['capture_set_member']
    except (ValueError, StopIteration):
        return len(source.members) // 2


def load_set_cache(source, config, calibration=None, *, path=None, should_cancel=None, on_progress=None,
                   validation=None, force_full_validation=False, verify=True):
    """The set's cached preprocessing when every member cache still matches; same contract as load_cache."""
    from planetrecon.pipeline.preprocess_cache import (cache_report, default_cache_path, load_cache,
                                                       selection_digest)
    if validation is not None:
        validation.clear()
    path = Path(path) if path is not None else default_cache_path(source)
    if path is None or not path.is_file():
        return None, {'status': 'missing', 'reason': 'No preprocessing for this capture set; run Preprocess.'}
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data['metadata']))
            if meta.get('schema') != SET_CACHE_SCHEMA:
                raise ValueError('unsupported capture set cache schema')
            selection = FrameSelection(data['accepted'].copy(), data['measurements'].copy(), meta['summary'],
                                       identity=meta['identity'], digest=meta['digest'])
        if (selection.accepted.shape != (source.n_frames(),) or selection.accepted.dtype != np.bool_
                or selection.measurements.dtype != np.float64
                or selection_digest(selection) != selection.digest):
            raise ValueError('invalid capture set measurements')
        recorded = selection.identity.get('members', [])
        if [(m['name'], m['n_frames']) for m in recorded] != [
                (name, member.n_frames()) for name, member in zip(source.member_names(), source.members)]:
            return None, {'status': 'stale', 'reason': 'The capture set lists different captures; run Preprocess again.'}
        verified = True
        total, done = source.n_frames(), 0
        for k, (member, entry) in enumerate(zip(source.members, recorded)):
            if should_cancel and should_cancel():
                raise InterruptedError('preprocessing cache verification cancelled')
            progress = None if on_progress is None else (lambda a, b, d=done: on_progress(d + a, total))
            chosen, report = load_cache(member, member_config(source, config, k), calibration,
                                        should_cancel=should_cancel, on_progress=progress,
                                        force_full_validation=force_full_validation, verify=verify)
            done += member.n_frames()
            if report['status'] != 'ready':
                return None, {'status': 'stale' if report['status'] != 'invalid' else 'invalid',
                              'reason': f"{entry['name']}: {report['reason']}"}
            if chosen.digest != entry['digest']:
                return None, {'status': 'stale', 'reason': f"{entry['name']}'s preprocessing changed (preprocessed or "
                              'screened again) since the capture set was preprocessed; run Preprocess again (the '
                              "captures' own preprocessing is reused)."}
            verified = verified and report.get('verified', True)
        report = cache_report(selection, path, config, source)
        if not verified:
            report['verified'] = False
        return selection, report
    except InterruptedError:
        raise
    except (ValueError, OSError, KeyError, TypeError, BadZipFile) as exc:
        return None, {'status': 'invalid', 'reason': f'Capture set preprocessing unavailable: {exc}'}


def preprocess_set(source, config, *, calibration=None, cache_path=None, should_cancel=None, on_progress=None,
                   validation=None, on_device=None, measure_geometry=True, verify_cache=True):
    """Each member's cache (reused when it matches, measured and saved otherwise), merged, with set geometry."""
    from planetrecon.geometry.discovery import discover_geometry
    from planetrecon.geometry.pose import capture_timing
    from planetrecon.pipeline.preprocess_cache import (GEOMETRY_KEYS, calibration_for, default_cache_path,
                                                       load_cache, preprocess_source, selection_digest)
    if validation is not None:
        validation.clear()
    calibration = calibration_for(source, config, calibration)
    selections = []
    total, done = source.n_frames(), 0
    for k, member in enumerate(source.members):
        if should_cancel and should_cancel():
            raise InterruptedError('preprocessing cancelled')
        member_cfg = member_config(source, config, k)
        progress = None if on_progress is None else (lambda a, b, d=done: on_progress(d + a, total))
        label = f'{source.member_names()[k]} ({k + 1}/{len(source.members)})'
        if on_device:
            # Reusing a capture's own cache; a full read checks it when its file record is out of
            # date, unless cache validation is off.
            on_device({'backend': 'cpu', 'phase': f'checking the cached preprocessing of {label}'})
        chosen, report = load_cache(member, member_cfg, calibration, should_cancel=should_cancel,
                                    on_progress=progress, verify=verify_cache)
        if report['status'] != 'ready':
            if on_device:
                on_device({'backend': 'cpu', 'phase': f'quality and shape of {label}'})
            chosen = preprocess_source(member, member_cfg, calibration=calibration, should_cancel=should_cancel,
                                       on_progress=progress, on_device=on_device,
                                       measure_geometry=measure_geometry)
        if chosen.digest is None:
            chosen.digest = selection_digest(chosen)
        selections.append(chosen)
        done += member.n_frames()
    merged = merge_selections(source, selections, len(selections) // 2)
    reference = _reference_member(source, config, merged)
    merged = merge_selections(source, selections, reference)
    merged.summary['timing'] = capture_timing(source, cadence_s=config.cadence_s)
    if measure_geometry:
        if on_device:
            on_device({'backend': 'cpu', 'reason': 'Geometry estimation', 'phase': 'geometry'})
        lo, hi = source.member_ranges()[reference]
        only = np.zeros_like(merged.accepted)
        only[lo:hi] = merged.accepted[lo:hi]
        # The reference capture's own screening statistics, in the set's frames and time base.
        restricted = FrameSelection(only, merged.measurements, {**selections[reference].summary,
                                    'rejected_indices_by_reason': merged.summary['rejected_indices_by_reason']})
        estimate = discover_geometry(source, config, restricted, calibration, should_cancel)
        estimate.setdefault('notes', []).append(
            f'Capture set: geometry measured on the reference capture {source.member_names()[reference]}; '
            'the other captures are matched to its orientation when stacking.')
        merged.summary['geometry_estimate'] = estimate
        merged.summary['geometry_analysis_config'] = {key: getattr(config, key) for key in GEOMETRY_KEYS}
        merged.summary['geometry_analysis_mode'] = config.geometry_mode
    else:
        merged.summary['geometry_estimate'] = {'suggestions': {}, 'applicable': False, 'status': 'not_measured',
            'notes': ['Geometry was not measured; run Preprocess to estimate it. Quality/shape exclusions remain valid.']}
    merged.identity = _set_identity(source, selections, config)
    merged.digest = selection_digest(merged)
    if should_cancel and should_cancel():
        raise InterruptedError('preprocessing cancelled')
    path = cache_path if cache_path is not None else default_cache_path(source)
    if path is not None:
        save_set_cache(path, merged, source)
    return merged


def save_set_cache(path, selection, source):
    path = Path(path)
    if any(path.resolve() == Path(f).resolve() for f in [source.path, *source.backing_files()]):
        raise ValueError('preprocessing cache cannot replace a capture')
    meta = {'schema': SET_CACHE_SCHEMA, 'identity': selection.identity, 'summary': selection.summary,
            'digest': selection.digest}
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name, suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez_compressed(stream, accepted=selection.accepted, measurements=selection.measurements,
                                metadata=json.dumps(meta, sort_keys=True, allow_nan=False))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
