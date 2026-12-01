"""Baseline accumulator checkpoints, with geometry and execution provenance."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from planetrecon.pipeline.centring import valid_state
from planetrecon.pipeline.provenance import capture_provenance

SCHEMA='planetrecon-baseline-state-2'
GEOMETRY_SCHEMA='planetrecon-geometry-state-1'
ARRAYS=('accum','weight','reference','demosaic_accum','demosaic_weight')
# Fourier weighting's rank-bin accumulators (bins first), present only for those jobs.
BIN_ARRAYS=('bin_accum','bin_weight')
GEOMETRY_ARRAYS=ARRAYS+('globe_weight','ring_weight')
# Per-frame quality of accumulated frames (NaN otherwise), for the stack quality
# summary. Optional: checkpoints written before it existed still resume.
FRAME_QUALITY='frame_quality'
# Moons stacked on their own positions: windows (moons, n, n[, 3]) and their
# definitions in the metadata. Present in jobs with moon stacking enabled.
MOON_ARRAYS=('moon_accum','moon_weight')


def identity(source,config,calibration,should_cancel=None):
    path=Path(source.metadata().path)
    digest=hashlib.sha256()
    # A capture set binds its set file and every member capture, in set order.
    for name in [path,*(source.backing_files() if hasattr(source,'backing_files') else ())]:
        with Path(name).open('rb') as stream:
            while True:
                if should_cancel is not None and should_cancel():
                    raise InterruptedError('checkpoint input verification cancelled')
                block=stream.read(1024*1024)
                if not block:break
                digest.update(block)
    settings = config.to_dict()
    capture = capture_provenance(source,config,calibration)
    # Output brightness never changes raw sums; allow changing it on resume.
    for key in ('normalise_brightness', 'normalise_percent'):
        settings.pop(key)
        capture['config'].pop(key)
    # Compensation changes frame scores, so it binds only jobs that use it.
    if not config.transparency_compensation:
        settings.pop('transparency_compensation')
        capture['config'].pop('transparency_compensation')
    # A checkpoint records its grid, so this binds only jobs that turn centring off.
    if config.centre_target or config.surface_target:
        settings.pop('centre_target')
        capture['config'].pop('centre_target')
    if config.drizzle == 1:
        settings.pop('drizzle')
        capture['config'].pop('drizzle')
    # Fourier weighting settings only bind jobs that use it.
    if not config.fourier_active:
        for key in ('fourier_weighting', 'fourier_power'):
            settings.pop(key)
            capture['config'].pop(key)
    # Alignment point settings only bind jobs that use alignment points.
    if not config.local_alignment:
        settings.pop('ap_size')
        capture['config'].pop('ap_size')
    if config.rotation_planet is None and not config.reverse_rotation:
        for key in ('rotation_planet', 'reverse_rotation'):
            settings.pop(key)
            capture['config'].pop(key)
    return {'input_sha256':digest.hexdigest(),'config':settings,'capture':capture}


def validate_destination(path,source,config):
    path=Path(path)
    members=[str(m) for m in source.backing_files()] if hasattr(source,'backing_files') else []
    for value in (source.metadata().path,*members,config.bias_path,config.dark_path,config.flat_path):
        if value is None:continue
        other=Path(value)
        if path.resolve()==other.resolve() or (path.exists() and other.exists() and path.samefile(other)):
            raise ValueError('state checkpoint cannot replace a capture or calibration input')


def save(path,identity,state,*,geometry=False,should_cancel=None):
    path=Path(path)
    names=(GEOMETRY_ARRAYS if geometry else ARRAYS)+BIN_ARRAYS
    metadata={'schema':GEOMETRY_SCHEMA if geometry else SCHEMA,'identity':identity,
        **{k:state[k] for k in ('n_used','n_rejected','reference_index','next_index')},
        'arrays':[name for name in names+MOON_ARRAYS if state.get(name) is not None]
                 +([FRAME_QUALITY] if state.get(FRAME_QUALITY) is not None else []),
        'moons':state.get('moons'),
        'centring':state.get('centring'),
        'execution_history':state.get('execution_history',['cpu']),
        'warnings':state.get('warnings',[])}
    if should_cancel is not None and should_cancel():
        raise InterruptedError('checkpoint cancelled before publication')
    fd,tmp=tempfile.mkstemp(prefix=f'.{path.name}-',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            from planetrecon.io.checkpoint_write import save_compressed
            save_compressed(stream,should_cancel=should_cancel,metadata=json.dumps(metadata,sort_keys=True),
                **{name:state[name] for name in metadata['arrays']})
        if should_cancel is not None and should_cancel():
            raise InterruptedError('checkpoint cancelled before publication')
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def load(path,expected,shape,n_frames,bayer,*,geometry=False,bins=0,native=None):
    """``native``: the reference's (h, w) when it differs from the sums'. ``bins``: number of quality-bin accumulators a Fourier-weighted job keeps (0 for none)."""
    allowed_arrays=(GEOMETRY_ARRAYS if geometry else ARRAYS)+BIN_ARRAYS
    with np.load(path,allow_pickle=False) as data:
        meta=json.loads(str(data['metadata']))
        schema=meta.get('schema')
        schemas=(GEOMETRY_SCHEMA,) if geometry else (SCHEMA,'planetrecon-baseline-state-1')
        if schema not in schemas or meta.get('identity')!=expected:
            raise ValueError('state checkpoint identity/configuration mismatch')
        if schema=='planetrecon-baseline-state-1' and expected['config']['device']!='cpu':
            raise ValueError('legacy state checkpoints require CPU execution')
        names=meta.get('arrays',[])
        # Translation stacks no longer keep the demosaic-first comparison sums (older checkpoints may).
        required={'accum','weight'}
        if geometry:required|={'globe_weight','ring_weight'}
        if bins:required|=set(BIN_ARRAYS)
        elif set(BIN_ARRAYS) & set(names):
            raise ValueError('state checkpoint arrays are incomplete or unknown')
        if not required.issubset(names) or set(names)-set(allowed_arrays)-{FRAME_QUALITY}-set(MOON_ARRAYS):
            raise ValueError('state checkpoint arrays are incomplete or unknown')
        state={name:(data[name] if name in names else None) for name in allowed_arrays}
        state[FRAME_QUALITY]=data[FRAME_QUALITY] if FRAME_QUALITY in names else None
        moons=meta.get('moons')
        if moons is not None and not (isinstance(moons,dict) and isinstance(moons.get('moons'),list)):
            raise ValueError('invalid state checkpoint moons')
        count=len(moons['moons']) if moons else 0
        if (count>0)!=all(name in names for name in MOON_ARRAYS) or (count==0 and any(n in names for n in MOON_ARRAYS)):
            raise ValueError('state checkpoint moon arrays are incomplete')
        state['moons']=moons
        for name in MOON_ARRAYS:
            arr=data[name] if name in names else None
            if arr is not None and (arr.ndim not in (3,4) or arr.shape[0]!=count or arr.dtype!=np.float64
                                    or not np.isfinite(arr).all() or ('weight' in name and (arr<0).any())):
                raise ValueError(f'invalid state checkpoint array {name}')
            state[name]=arr
    if not valid_state(meta.get('centring')):
        raise ValueError('invalid state checkpoint centring')
    state['centring']=meta.get('centring')
    for key in ('n_used','n_rejected','next_index'):
        value=meta.get(key)
        if type(value) is not int or not 0<=value<=n_frames:
            raise ValueError('invalid state checkpoint counts')
        state[key]=value
    if state['next_index']!=state['n_used']+state['n_rejected']:
        raise ValueError('state checkpoint counts disagree')
    ref=meta.get('reference_index')
    if ref is not None and (type(ref) is not int or not 0<=ref<n_frames):
        raise ValueError('invalid reference index in state checkpoint')
    if state['n_used'] and (ref is None or (not geometry and state['reference'] is None)):
        raise ValueError('state checkpoint reference missing')
    state['reference_index']=ref
    history=meta.get('execution_history',['cpu'] if schema=='planetrecon-baseline-state-1' else None)
    warnings=meta.get('warnings',[])
    if not isinstance(history,list) or not history or any(value not in ('cpu','cuda') for value in history):
        raise ValueError('invalid checkpoint execution history')
    if not isinstance(warnings,list) or any(not isinstance(value,str) for value in warnings):
        raise ValueError('invalid checkpoint warnings')
    quality=state[FRAME_QUALITY]
    if quality is not None and (quality.shape!=(n_frames,) or quality.dtype!=np.float64
            or np.isinf(quality).any() or np.count_nonzero(np.isfinite(quality))!=state['n_used']):
        raise ValueError('invalid state checkpoint frame quality')
    state['execution_history']=history
    state['warnings']=warnings
    for name,arr in ((name,state[name]) for name in allowed_arrays):
        if arr is None:continue
        expected_shape=(tuple(native) if native is not None and name=='reference' else
                        shape[:2] if name in ('reference','globe_weight','ring_weight') else
                        (bins,)+tuple(shape) if name in BIN_ARRAYS else shape)
        if arr.shape!=expected_shape or arr.dtype!=np.float64 or not np.isfinite(arr).all():
            raise ValueError(f'invalid state checkpoint array {name}')
        if 'weight' in name and (arr<0).any():raise ValueError('negative checkpoint weights')
    return state
