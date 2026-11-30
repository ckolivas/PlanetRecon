"""Independent preprocessing and atomic, input-validated reusable measurements."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from dataclasses import dataclass
from zipfile import BadZipFile

import numpy as np

from planetrecon.calibration import load_calibration
from planetrecon.pipeline.preprocess import (N_MEASUREMENTS, FrameSelection, relative_brightness, screen_source,
                                             quality_range_counts, transparency_compensated)
from planetrecon.pipeline.provenance import calibration_provenance
from planetrecon.reconstruction import ReconstructionConfig
from planetrecon.pipeline.capture_hash import HASH_METHOD, LEGACY_HASH_METHOD, FrameHasher, pixel_hash

SCHEMA = 'planetrecon-preprocessing-1'
GEOMETRY_KEYS = ('cadence_s', 'exposure_s', 'field_angle0_rad', 'field_rate_rad_s',
                 'reference_epoch_s', 'equatorial_radius_px', 'sub_obs_lat_rad', 'pole_pa_rad', 'rotation_planet',
                 'motion_reference', 'reference_index')
# Analysis inputs usually prefilled from an earlier estimate. Cleared later, they are
# suggested again rather than making the estimate stale; a different value is stale.
ASSUMED_GEOMETRY = ('equatorial_radius_px', 'field_rate_rad_s')


def _file_stamp(path):
    try:
        path = Path(path).resolve()
        stat = path.stat()
        return (str(path), stat.st_dev, stat.st_ino, stat.st_size,
                stat.st_mtime_ns, stat.st_ctime_ns)
    except OSError:
        return None


def _validation_key(source, config, calibration):
    # Only concrete file adapters qualify. Array/indexed/custom sources can
    # change independently of the path in their metadata and must be hashed.
    from planetrecon.io.ser import SERSource
    from planetrecon.io.avi import AVISource
    if type(source) not in (SERSource, AVISource):
        return None
    stamp = _file_stamp(source.metadata().path)
    if stamp is None:
        return None
    return (stamp, json.dumps({
        'adapter': type(source).__name__, 'metadata': source.metadata().as_dict(),
        'reject_saturated': config.reject_saturated,
        'calibration': calibration_provenance(calibration),
        **({'target': 'surface'} if config.surface_target else {}),
    }, sort_keys=True))


@dataclass
class CacheValidation:
    """Session-only proof of a full check, passed between desktop workers.

    Never store this object in settings, preprocessing files or result provenance.
    A separate cache-bound digest permits file-metadata reuse across sessions.
    Both the cache digest and file stamps are still checked on every use.
    """
    source_key: object = None
    cache_stamp: object = None
    digest: str | None = None

    def clear(self):
        self.source_key = self.cache_stamp = self.digest = None

    def remember(self, key, path, selection):
        self.source_key = key
        self.cache_stamp = _file_stamp(path) if path is not None else None
        self.digest = selection.digest


def cache_path_for(path, region=None):
    """The preprocessing cache beside a capture (or capture set) for a stacking region (None: whole frame)."""
    from planetrecon.io.region import region_suffix
    path = Path(path)
    return path.with_name(path.name + region_suffix(region) + '.planetrecon-preprocess.npz')


def default_cache_path(source):
    path = Path(source.metadata().path)
    return cache_path_for(path, getattr(source, 'region', None)) if path.is_file() else None


def _calibration_shape(source):
    """(detector shape the calibration tables match, window of it the source reads or None)."""
    window = getattr(source, 'window', None)
    return (tuple(source.full_shape()), window) if window is not None else (tuple(source.frame_shape()), None)


def calibration_for(source, config, calibration=None):
    configured = any(getattr(config, key) is not None for key in
                     ('bias_path', 'dark_path', 'flat_path', 'gain_e_per_adu', 'read_noise_e', 'saturate_adu'))
    if configured:
        if calibration is not None:
            raise ValueError('use either calibration settings or an explicit Calibration, not both')
        return load_calibration(config, *_calibration_shape(source))
    return calibration


def identity(source, config, calibration, should_cancel=None, on_progress=None, *,
             hash_method=HASH_METHOD, legacy_identity=None, pixels=None):
    """``pixels``: a HASH_METHOD digest already computed in another read (a FrameHasher)."""
    if hasattr(source, 'member_ranges'):
        from planetrecon.pipeline.capture_set_cache import set_identity
        return set_identity(source, config, calibration, should_cancel, on_progress)
    # Hash observed pixels, not just file timestamps or a few samples. This also
    # distinguishes crops/indexed sources backed by the very same capture file.
    if pixels is not None:
        if hash_method != HASH_METHOD or legacy_identity is not None:
            raise ValueError('a precomputed pixel digest uses the current hash method only')
        legacy = None
    else:
        pixels, legacy = pixel_hash(source, config, should_cancel, on_progress,
                                    method=hash_method, include_legacy=legacy_identity is not None)
    times = source.timestamps()
    time_hash = (None if times is None
                 else hashlib.sha256(memoryview(np.ascontiguousarray(times)).cast('B')).hexdigest())
    result = {'schema': SCHEMA, 'pixels_sha256': pixels,
            'shape': list(source.frame_shape()), 'n_frames': source.n_frames(),
            'color_mode': source.color_mode(), 'bit_depth': source.metadata().bit_depth,
            'units': source.metadata().units, 'timestamps_sha256': time_hash,
            'timestamp_scale_s': source.timestamp_scale_s(),
            'reject_saturated': config.reject_saturated,
            'calibration': calibration_provenance(calibration)}
    if config.surface_target:
        # Whole-frame screening measures different quantities; it never stands in for a silhouette screen.
        result['target'] = 'surface'
    if legacy_identity is not None:
        legacy_identity.update(result, pixels_sha256=legacy)
    if hash_method != LEGACY_HASH_METHOD:
        result['pixels_hash_method'] = hash_method
    return result


def _validation_digest(selection):
    """Bind a migrated verification identity to the unchanged cached selection."""
    def without_pixels(data):
        return {k: v for k, v in data.items() if k not in ('pixels_sha256', 'pixels_hash_method')}
    if (selection.validation_identity.get('pixels_hash_method') != HASH_METHOD
            or without_pixels(selection.validation_identity) != without_pixels(selection.identity)):
        raise ValueError('cache verification interpretation does not match its measurements')
    return hashlib.sha256(json.dumps([selection.digest, selection.validation_identity],
                                    sort_keys=True, allow_nan=False).encode()).hexdigest()


def _source_validation_digest(selection, key):
    """Bind an established full check to file metadata and cached measurements."""
    return hashlib.sha256(json.dumps(['source-validation-v1', selection.digest, key],
                                    sort_keys=True, allow_nan=False).encode()).hexdigest()


def _current_screening(selection):
    """``selection`` itself when screened with the current size bounds, else rescreened from its measurements."""
    from planetrecon.pipeline.preprocess import SIZE_BOUNDS, rescreen
    summary = selection.summary
    # Only a screening summary has bounds to update (not, e.g., a supplied selection).
    if summary.get('size_bounds') == SIZE_BOUNDS or 'statistics' not in summary or 'sigma' not in summary:
        return selection
    screened = rescreen(selection)
    screened.digest = selection_digest(screened)
    return screened


def selection_digest(selection):
    h = hashlib.sha256(json.dumps({'identity': selection.identity, 'summary': selection.summary},
                                sort_keys=True, allow_nan=False).encode())
    h.update(memoryview(np.ascontiguousarray(selection.accepted)).cast('B'))
    h.update(memoryview(np.ascontiguousarray(selection.measurements)).cast('B'))
    return h.hexdigest()


def reconstruction_digest(selection):
    """Only accepted indices/weights and input identity affect accumulator reuse."""
    h = hashlib.sha256(json.dumps(selection.identity, sort_keys=True, allow_nan=False).encode())
    h.update(memoryview(np.ascontiguousarray(selection.accepted)).cast('B'))
    h.update(memoryview(np.ascontiguousarray(selection.measurements[selection.accepted, 0])).cast('B'))
    return h.hexdigest()


def exclusion_counts(selection):
    reasons = selection.summary['rejected_indices_by_reason']
    quality = set(reasons['low_quality'])
    shape = set(reasons['width_outlier']) | set(reasons['height_outlier']) | set(reasons['clipped_target']) | set(reasons['no_target'])
    total = int((~selection.accepted).sum())
    return {'n_total': len(selection.accepted), 'accepted': int(selection.accepted.sum()),
            'quality': len(quality), 'shape': len(shape), 'quality_shape_overlap': len(quality & shape),
            'other': len(set(reasons['invalid']) | set(reasons['saturated'])), 'excluded': total}


def quality_plot_data(selection):
    """Per-frame display data, sent once by workers, never added to provenance."""
    return {'scores': selection.measurements[:, 0].copy(),
            'accepted': selection.accepted.copy(),
            'reasons': selection.summary['rejected_indices_by_reason'],
            'brightness': relative_brightness(selection)}


def effective_selection(selection, report, config):
    """Cached measurements as this configuration ranks them, with the report to match.

    Transparency compensation rescores and rescreens a copy; the cache and its
    digest are unchanged.
    """
    if selection is None or not config.transparency_compensation:
        return selection, report
    view = transparency_compensated(selection)
    return view, {**report, **exclusion_counts(view), 'best_reference_index': view.best_reference_index,
                  'quality_range': quality_range_counts(view),
                  'transparency_compensation': view.summary['transparency_compensation']}


def _with_spin_convention(estimate):
    """An estimate measured when a positive surface rate meant retrograde, in today's convention.

    The measured drift is unchanged. A pole end chosen from the spin sense of a preset or
    explicit rate is now the other end; a signed rate measured on the configured pole end
    changes sign. The line-of-sight roll removed from the field rate is the same either way.
    """
    from planetrecon.geometry.discovery import SPIN_CONVENTION
    if not estimate or estimate.get('spin_convention') == SPIN_CONVENTION:
        return estimate
    suggestions = dict(estimate.get('suggestions', {}))
    if estimate.get('spin_sense'):
        if 'pole_pa_rad' in suggestions:
            suggestions['pole_pa_rad'] = float((suggestions['pole_pa_rad'] + 2*np.pi) % (2*np.pi) - np.pi)
    elif 'surface_rate_rad_s' in suggestions:
        suggestions['surface_rate_rad_s'] = -suggestions['surface_rate_rad_s']
    return {**estimate, 'suggestions': suggestions, 'spin_convention': SPIN_CONVENTION}


def _with_spin_sense(estimate, config):
    """A measured drift with the opposite spin sense (reversed preset, rate sign) is the other pole end."""
    sense, spin = estimate.get('spin_sense'), config.effective_surface_rate()
    if not sense or not spin or np.sign(spin) == sense:
        return estimate
    suggestions = dict(estimate.get('suggestions', {}))
    if 'pole_pa_rad' in suggestions:
        suggestions['pole_pa_rad'] = float((suggestions['pole_pa_rad'] + 2*np.pi) % (2*np.pi) - np.pi)
    if 'surface_rate_rad_s' in suggestions:
        suggestions['surface_rate_rad_s'] = -suggestions['surface_rate_rad_s']
    return {**estimate, 'suggestions': suggestions, 'spin_sense': -sense}


def cache_report(selection, path=None, config=None, source=None):
    estimate = _with_spin_convention(selection.summary.get('geometry_estimate', {}))
    if config is not None:
        if config.geometry_mode == 'saturn':
            from planetrecon.geometry.discovery import without_assumed_saturn_view
            estimate = without_assumed_saturn_view(estimate)
        original = selection.summary.get('geometry_analysis_config', {})
        defaults = ReconstructionConfig()
        assumed = {}
        for key, value in original.items():
            if key == 'pole_pa_rad':
                # The configured pole only chooses which end of the measured axis is north;
                # any pole (a north/south flip included) leaves the estimate valid.
                continue
            current = getattr(config, key)
            suggested = estimate.get('suggestions', {}).get(key, value)
            def same(a, b):
                return (math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10)
                        if isinstance(a, (int, float)) and isinstance(b, (int, float)) else a == b)
            if same(current, value) or same(current, suggested):
                continue
            if key in ASSUMED_GEOMETRY and value is not None and same(current, getattr(defaults, key)):
                # Cleared since analysis (e.g. a reloaded capture): the estimate assumed this
                # value, so it remains valid and suggests the value again.
                assumed[key] = value
                continue
            estimate = {'suggestions': {}, 'applicable': False, 'notes': ['Geometry settings changed; run Preprocess to refresh geometry estimates. Quality/shape exclusions remain valid.']}
            break
        else:
            if assumed:
                estimate = {**estimate, 'suggestions': {**assumed, **estimate.get('suggestions', {})}}
            estimate = _with_spin_sense(estimate, config)
        if (config.geometry_mode == 'saturn' and 'flattening' in estimate.get('suggestions', {})
                and estimate.get('saturn_geometry', {}).get('status') != 'estimated'):
            estimate = {**estimate, 'suggestions': {k: v for k, v in estimate['suggestions'].items() if k != 'flattening'},
                        'notes': [*estimate.get('notes', []), 'Cached whole-silhouette flattening is not used for Saturn globe geometry.']}
    if (config is not None and 'reference_index' in estimate
            and 'motion_reference' not in selection.summary.get('geometry_analysis_config', {})):
        estimate = {'suggestions': {}, 'applicable': False,
                    'notes': ['Motion reference selection changed; run Preprocess to refresh geometry. Quality/shape exclusions remain valid.']}
    method = estimate.get('method', '')
    if method.startswith('projected spherical texture motion'):
        from planetrecon.geometry.discovery import MOTION_METHOD
        recorded = selection.summary['geometry_estimate']
        saturn = recorded.get('saturn_geometry', {})
        # Saturn's ring fit uses no surface motion and has its own version below. Without
        # field_rate_fit, its field rate may be noise, which also moved its pole.
        ring_fit = saturn.get('status') == 'estimated' and (
            'field_rate_fit' in saturn or 'field_rate_rad_s' not in recorded['suggestions'])
        if method != MOTION_METHOD and not ring_fit:
            estimate = {'suggestions': {}, 'applicable': False,
                        'notes': ['Surface motion estimator changed; run Preprocess to refresh geometry. Quality/shape exclusions remain valid.']}
    if 'saturn_geometry' in estimate:
        from planetrecon.geometry.saturn_fit import SATURN_FIT_VERSION
        if estimate['saturn_geometry'].get('estimator_version') != SATURN_FIT_VERSION:
            estimate = {'suggestions': {}, 'applicable': False,
                        'notes': ['Saturn boundary estimator changed; run Preprocess to refresh geometry. Quality/shape exclusions remain valid.']}
    if source is not None and config is not None:
        view = estimate.get('viewing_geometry', {})
        if view.get('origin') == 'jpl_horizons_geocentric':
            from planetrecon.geometry.viewing import capture_epoch_jd
            planet = 'saturn' if config.geometry_mode == 'saturn' else config.rotation_planet
            try:
                epoch = capture_epoch_jd(source, config.cadence_s)
            except ValueError:
                epoch = None
            if planet != view['planet'] or epoch != view['epoch_jd_utc']:
                estimate = {'suggestions': {}, 'applicable': False,
                            'notes': ['Planet or capture UTC changed; run Preprocess to refresh viewing geometry.']}
        from planetrecon.geometry.pose import capture_exposure
        recorded = selection.summary.get('geometry_estimate', {}).get('exposure')
        if recorded is not None and recorded != capture_exposure(source, config.exposure_s):
            estimate = {'suggestions': {}, 'applicable': False,
                        'notes': ['Exposure changed; run Preprocess to refresh geometry estimates. Quality/shape exclusions remain valid.']}
    timing = selection.summary.get('timing', {})
    if source is not None:
        from planetrecon.geometry.pose import capture_timing
        timing = capture_timing(source, cadence_s=config.cadence_s if config is not None else None)
    return {'status': 'ready', 'path': None if path is None else str(path),
            'digest': selection.digest, **exclusion_counts(selection),
            'best_reference_index': selection.best_reference_index,
            'quality_range': quality_range_counts(selection),
            'execution': selection.summary.get('execution'),
            'timing': timing,
            'geometry_estimate': estimate}


def atomic_save_npz(path, selection, meta):
    """Atomically write compressed preprocessing arrays and metadata JSON to ``path``."""
    path = Path(path)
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


def save_cache(path, selection, source, config, *, validation_key=None):
    path = Path(path)
    for value in (source.metadata().path, config.bias_path, config.dark_path, config.flat_path):
        if value and (path.resolve() == Path(value).resolve() or
                      (path.exists() and Path(value).exists() and path.samefile(value))):
            raise ValueError('preprocessing cache cannot replace a capture or calibration input')
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as data:
                owned = json.loads(str(data['metadata'])).get('schema') == SCHEMA
        except (ValueError, OSError, KeyError, TypeError, AttributeError, BadZipFile):
            owned = False
        if not owned and path != default_cache_path(source):
            raise FileExistsError('cache destination contains another file; choose a different cache path')
    meta = {'schema': SCHEMA, 'identity': selection.identity, 'summary': selection.summary,
            'digest': selection.digest}
    if selection.validation_identity is not None:
        meta['validation_identity'] = selection.validation_identity
        meta['validation_digest'] = _validation_digest(selection)
    if validation_key is not None:
        meta['source_validation_digest'] = _source_validation_digest(selection, validation_key)
    atomic_save_npz(path, selection, meta)


def _unhashed_identity(source, config, calibration):
    """Identity fields that need no pixel scan (header, timestamps, calibration)."""
    times = source.timestamps()
    return {'shape': list(source.frame_shape()), 'n_frames': source.n_frames(),
            'color_mode': source.color_mode(), 'bit_depth': source.metadata().bit_depth,
            'units': source.metadata().units,
            'timestamps_sha256': (None if times is None
                                  else hashlib.sha256(memoryview(np.ascontiguousarray(times)).cast('B')).hexdigest()),
            'timestamp_scale_s': source.timestamp_scale_s(), 'reject_saturated': config.reject_saturated,
            'calibration': calibration_provenance(calibration),
            # Absent from silhouette screens: compared with .get(), so either mode detects the other.
            'target': 'surface' if config.surface_target else None}


def load_cache(source, config, calibration=None, *, path=None, should_cancel=None, on_progress=None,
               validation=None, force_full_validation=False, verify=True):
    """Use verified file metadata by default; hash fully on changes or request.

    ``verify=False`` is for display only (opening a capture): a cache whose
    file-metadata proof does not hold is returned with ``verified: False``
    instead of scanning the capture's pixels. Processing workflows load the
    cache again with verification before using it.
    """
    if hasattr(source, 'member_ranges'):
        from planetrecon.pipeline.capture_set_cache import load_set_cache
        return load_set_cache(source, config, calibration, path=path, should_cancel=should_cancel,
                              on_progress=on_progress, validation=validation,
                              force_full_validation=force_full_validation, verify=verify)
    previous = (validation.source_key, validation.cache_stamp, validation.digest) if validation else None
    if validation is not None:
        validation.clear()
    path = Path(path) if path is not None else default_cache_path(source)
    if path is None or not path.is_file():
        return None, {'status': 'missing', 'reason': 'No preprocessing cache; run Preprocess to measure exclusions.'}
    if should_cancel and should_cancel():
        raise InterruptedError('preprocessing cache verification cancelled')
    if calibration is None:
        calibration = calibration_for(source, config)
    try:
        key = _validation_key(source, config, calibration)
        stamp = _file_stamp(path)
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data['metadata']))
            if meta['schema'] != SCHEMA:
                raise ValueError('unsupported cache schema')
            selection = FrameSelection(data['accepted'], data['measurements'],
                meta['summary'], identity=meta['identity'], digest=meta['digest'],
                validation_identity=meta.get('validation_identity'))
        n = source.n_frames()
        if (not isinstance(selection.identity, dict)
                or selection.accepted.dtype != np.bool_ or selection.accepted.shape != (n,)
                or selection.measurements.dtype != np.float64
                or selection.measurements.shape not in ((n, 4), (n, N_MEASUREMENTS))
                or not selection.summary['complete'] or selection.summary['n_measured'] != n
                or not np.isfinite(selection.measurements[selection.accepted]).all()
                or selection_digest(selection) != selection.digest):
            raise ValueError('invalid or incomplete cache measurements')
        if config.transparency_compensation and selection.measurements.shape[1] < N_MEASUREMENTS:
            return None, {'status': 'stale', 'reason': 'Transparency compensation needs the brightness and noise '
                          'measurements of a newer preprocessing cache; run Preprocess again.'}
        if (selection.validation_identity is not None
                and (not isinstance(selection.validation_identity, dict)
                     or meta.get('validation_digest') != _validation_digest(selection))):
            raise ValueError('invalid cache verification identity')
        persisted = (key is not None and meta.get('source_validation_digest')
                     == _source_validation_digest(selection, key))
        reused = not force_full_validation and (persisted or
                    key is not None and previous == (key, stamp, selection.digest))
        upgraded = False
        if not reused and not verify:
            expected = selection.validation_identity or selection.identity
            if any(expected.get(k) != v for k, v in _unhashed_identity(source, config, calibration).items()):
                return None, {'status': 'stale', 'reason': 'Capture interpretation or calibration changed; run Preprocess again.'}
            selection = _current_screening(selection)
            return selection, {**cache_report(selection, path, config, source), 'verified': False}
        if not reused:
            expected = selection.validation_identity or selection.identity
            old = {} if 'pixels_hash_method' not in expected else None
            current = identity(source, config, calibration, should_cancel, on_progress,
                               hash_method=expected.get('pixels_hash_method', HASH_METHOD), legacy_identity=old)
            if expected != (old if old is not None else current):
                return None, {'status': 'stale', 'reason': 'Capture interpretation or calibration changed; run Preprocess again.'}
            if old is not None:
                selection.validation_identity = current
                upgraded = True
        if key != _validation_key(source, config, calibration) or stamp != _file_stamp(path):
            raise ValueError('capture or cache changed during validation; retry')
        if should_cancel and should_cancel():
            raise InterruptedError('preprocessing cache verification cancelled')
        screened = _current_screening(selection)
        rescreened = screened is not selection
        selection = screened
        if upgraded or rescreened or (key is not None and not persisted):
            # One complete legacy check upgrades verification, without changing
            # quality/geometry measurements, their digest, or checkpoint identity.
            # A cache screened with older size bounds is screened again from its
            # measurements and saved: a new digest, no frame reread.
            try:
                save_cache(path, selection, source, config, validation_key=key)
            except OSError:
                pass  # Read-only caches remain usable; retry migration next load.
        if validation is not None and key is not None:
            validation.remember(key, path, selection)
        return selection, cache_report(selection, path, config, source)
    except InterruptedError:
        raise
    except (ValueError, OSError, KeyError, TypeError, BadZipFile) as exc:
        return None, {'status': 'invalid', 'reason': f'Preprocessing cache unavailable: {exc}'}


def preprocess_source(source, config, *, calibration=None, cache_path=None,
                      should_cancel=None, on_progress=None, validation=None, on_device=None,
                      measure_geometry=True, verify_cache=True):
    """Compute fresh screening + geometry, cache if file-backed, and return it.

    Callable independently of reconstruction, even when cache use is disabled.
    Cancellation never replaces an existing cache. Array sources return a
    reusable in-memory selection; callers can also choose an explicit path.
    Without measure_geometry only quality and shape are measured; the cache
    records an inapplicable estimate, so motion runs preprocess again.
    A capture set reuses its captures' own caches; verify_cache=False trusts them
    without hashing (see load_cache). A single capture is always measured.
    """
    from planetrecon.geometry.discovery import discover_geometry
    from planetrecon.memory import cpu_memory_limit
    from planetrecon.runtime import apply_thread_limits
    if validation is not None:
        validation.clear()
    apply_thread_limits(config.threads)
    if hasattr(source, 'member_ranges'):
        from planetrecon.pipeline.capture_set_cache import preprocess_set
        with cpu_memory_limit(config.max_ram_bytes):
            return preprocess_set(source, config, calibration=calibration, cache_path=cache_path,
                                  should_cancel=should_cancel, on_progress=on_progress, on_device=on_device,
                                  measure_geometry=measure_geometry, verify_cache=verify_cache)
    with cpu_memory_limit(config.max_ram_bytes):
        if source.n_frames() < 1 or min(source.frame_shape()[:2]) < 5:
            raise ValueError('preprocessing requires frames of at least 5 by 5 pixels')
        if source.color_mode() not in ('mono', 'RGB', 'BGR', 'RGGB', 'BGGR', 'GRBG', 'GBRG'):
            raise ValueError('unsupported preprocessing color mode')
        calibration = calibration_for(source, config, calibration)
        key = _validation_key(source, config, calibration)
        if source.metadata().units == 'e-' and calibration and calibration.gain_e_per_adu is not None:
            raise ValueError('gain calibration cannot be applied to observations already in electrons')
        # One read: screening hashes every frame as it measures it. A file's record (device,
        # inode, size, times) before and after proves it unchanged meanwhile; other sources
        # have no such record and are hashed before as well.
        before = None if key is not None else identity(source, config, calibration, should_cancel)
        with FrameHasher(source.n_frames(), config, should_cancel) as hasher:
            selection = screen_source(source, config, calibration, should_cancel=should_cancel,
                                      on_progress=on_progress, on_device=on_device, hasher=hasher)
            if selection.cancelled:
                raise InterruptedError('preprocessing cancelled')
            pixels = hasher.hexdigest()
        from planetrecon.geometry.pose import capture_timing
        selection.summary['timing'] = capture_timing(source, cadence_s=config.cadence_s)
        if measure_geometry:
            if on_device:
                on_device({'backend': 'cpu', 'reason': 'Geometry estimation', 'phase': 'geometry'})
            selection.summary['geometry_estimate'] = discover_geometry(source, config, selection, calibration, should_cancel)
            selection.summary['geometry_analysis_config'] = {key: getattr(config, key) for key in GEOMETRY_KEYS}
            selection.summary['geometry_analysis_mode'] = config.geometry_mode
        else:
            selection.summary['geometry_estimate'] = {'suggestions': {}, 'applicable': False, 'status': 'not_measured',
                'notes': ['Geometry was not measured; run Preprocess to estimate it. Quality/shape exclusions remain valid.']}
        selection.identity = identity(source, config, calibration, pixels=pixels)
        if before is not None and selection.identity != before:
            raise ValueError('capture changed during preprocessing; no cache was saved')
        if key != _validation_key(source, config, calibration):
            raise ValueError('capture or calibration changed during preprocessing; no cache was saved')
        selection.digest = selection_digest(selection)
        path = cache_path if cache_path is not None else default_cache_path(source)
        if should_cancel and should_cancel():
            raise InterruptedError('preprocessing cancelled')
        if path is not None:
            save_cache(path, selection, source, config, validation_key=key)
            if validation is not None and key is not None and key == _validation_key(source, config, calibration):
                validation.remember(key, path, selection)
        return selection
