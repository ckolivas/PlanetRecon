"""Several captures of one target stacked as one, each matched to the reference capture's orientation."""
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from planetrecon.geometry.globe import GlobeParams
from planetrecon.geometry.pose import FramePose
from planetrecon.geometry.rings import RingParams
from planetrecon.geometry.saturn import render_saturn
from planetrecon.io.capture_set import (SET_SUFFIX, CaptureSet, capture_set_for, default_set_path,
                                        read_capture_set, write_capture_set)
from planetrecon.io.ser import write_ser
from planetrecon.io.source import open_source
from planetrecon.pipeline.baseline import stack_source
from planetrecon.pipeline.motion_reference import motion_reference_plan
from planetrecon.pipeline.preprocess_cache import load_cache, preprocess_source
from planetrecon.reconstruction import ReconstructionConfig

# 2026-11-24 10:50:00 UTC in SER ticks (100 ns from 0001-01-01).
EPOCH = 639311142000000000
TICK = 10**7


def globe(t, rate, turn=0., dx=0., dy=0.):
    """A textured sphere turned on the detector, supersampled then seeing-blurred (band-limited)."""
    n = 4
    y, x = np.indices((128*n, 128*n), dtype=float) / n
    sx, sy = x + .5/n - 64 - dx, 64 + dy - y - .5/n
    u = np.cos(turn)*sx + np.sin(turn)*sy
    v = -np.sin(turn)*sx + np.cos(turn)*sy
    inside = u*u + v*v < 42**2
    z = np.sqrt(np.maximum(42**2 - u*u - v*v, 0.))
    lon = np.arctan2(u, z) - rate*t  # Prograde: the surface moves right with north up.
    lat = np.arcsin(np.clip(v/42, -1., 1.))
    texture = 100 + 20*np.cos(12*lon)*np.cos(3*lat) + 15*np.sin(14*lat + 2*lon)
    return gaussian_filter(np.where(inside, texture, 0.), 1.5*n).reshape(128, n, 128, n).mean((1, 3))


def write_globe_set(folder, turns_deg, rate=.01, frames=12, gap_s=5., noise=30., seed=3, name='Jup'):
    rng = np.random.default_rng(seed)
    paths = []
    for k, turn in enumerate(np.radians(turns_deg)):
        t = gap_s*k + .2*np.arange(frames)
        images = np.array([globe(tt, rate, turn, *rng.normal(0, .5, 2)) for tt in t])*100
        images = np.clip(images + rng.normal(0, noise, images.shape), 0, 65535).astype('u2')
        paths.append(write_ser(folder/f'2026-11-24-1050_{k}-CK-L-{name}.ser', images,
                               timestamps=EPOCH + np.round(t*TICK).astype(np.int64)))
    return write_capture_set(folder/('globe' + SET_SUFFIX), paths), paths


def globe_config(**kwargs):
    return ReconstructionConfig(**{**dict(device='cpu', threads=4, geometry_mode='surface', field_center_x=64.,
        field_center_y=64., equatorial_radius_px=42., sub_obs_lat_rad=0., flattening=0., surface_rate_rad_s=.01,
        reference_epoch_s=6.1, local_alignment=False, frame_preselection=False), **kwargs})


def test_a_set_file_lists_captures_beside_it_and_opens_in_time_order(tmp_path):
    frames = np.zeros((3, 8, 10), 'u2')
    late = write_ser(tmp_path/'late.ser', frames + 2, timestamps=EPOCH + TICK*np.arange(10, 13))
    early = write_ser(tmp_path/'early.ser', frames + 1, timestamps=EPOCH + TICK*np.arange(3))
    path = write_capture_set(tmp_path/'both', [late, early])
    assert path.name == 'both' + SET_SUFFIX
    assert json.loads(path.read_text())['captures'] == ['late.ser', 'early.ser']
    assert read_capture_set(path) == [late, early]
    with open_source(path) as source:
        assert isinstance(source, CaptureSet) and source.member_names() == ['early.ser', 'late.ser']
        assert source.n_frames() == 6 and source.member_ranges() == [(0, 3), (3, 6)]
        assert [int(source.read_raw(i)[0, 0]) for i in range(6)] == [1, 1, 1, 2, 2, 2]
        assert list(source.member_of([0, 2, 3, 5])) == [0, 0, 1, 1]
        np.testing.assert_array_equal(source.timestamps(), EPOCH + TICK*np.array([0, 1, 2, 10, 11, 12]))
        extras = source.metadata().extras
        assert [m['n_frames'] for m in extras['capture_set'].value] == [3, 3]
        assert extras['capture_timing'].value['duration_s'] == 12.
        assert source.backing_files() == [early, late]


def test_captures_that_cannot_stack_together_are_refused(tmp_path):
    frames = np.zeros((3, 8, 10), 'u2')
    a = write_ser(tmp_path/'a.ser', frames, timestamps=EPOCH + TICK*np.arange(3))
    overlap = write_ser(tmp_path/'b.ser', frames, timestamps=EPOCH + TICK*np.arange(2, 5))
    small = write_ser(tmp_path/'c.ser', frames[:, :6], timestamps=EPOCH + TICK*np.arange(9, 12))
    untimed = write_ser(tmp_path/'d.ser', frames)
    for other, message in ((overlap, 'overlap in time'), (small, 'frame size'), (untimed, 'no frame times')):
        with pytest.raises(ValueError, match=message):
            CaptureSet(write_capture_set(tmp_path/'set', [a, other]))
    with pytest.raises(ValueError, match='at least two'):
        write_capture_set(tmp_path/'set', [a])
    (tmp_path/'bad.planetrecon-set').write_text('{"captures": ["a.ser"]}')
    with pytest.raises(ValueError, match='not a planetrecon-capture-set'):
        open_source(tmp_path/'bad.planetrecon-set')


def test_a_new_set_is_named_at_its_midpoint_and_reused(tmp_path):
    frames = np.zeros((2, 8, 10), 'u2')
    first = write_ser(tmp_path/'2026-11-24-1050_3-CK-L3-Sat.ser', frames, timestamps=EPOCH + TICK*np.array([0, 360]))
    last = write_ser(tmp_path/'2026-11-24-1115_9-CK-L3-Sat.ser', frames,
                     timestamps=EPOCH + TICK*np.array([1500, 1860]))
    # Midpoint 10:50:00 + 930 s = 11:05:30, tenth 5.
    assert default_set_path([last, first]).name == '2026-11-24-1105_5-CK-L3-Sat' + SET_SUFFIX
    path = capture_set_for([first, last])
    assert capture_set_for([last, first]) == path
    path.write_text(json.dumps({'schema': 'planetrecon-capture-set-1', 'captures': [first.name]}))
    assert capture_set_for([first, last]).name == '2026-11-24-1105_5-CK-L3-Sat-2' + SET_SUFFIX


def test_preprocessing_caches_each_capture_and_the_set(tmp_path):
    path, members = write_globe_set(tmp_path, [0., 0., 0.], frames=8)
    cfg = globe_config(frame_preselection=True, reference_epoch_s=0.)
    with open_source(path) as source:
        assert load_cache(source, cfg)[1]['status'] == 'missing'
        selection = preprocess_source(source, cfg)
        report = load_cache(source, cfg)[1]
    assert report['status'] == 'ready' and report['digest'] == selection.digest
    info = selection.summary['capture_set']
    assert [m['first_frame'] for m in info['members']] == [0, 8, 16] and info['reference_member'] == 1
    # Each member's own cache serves that capture alone, and the merged frames follow them.
    for member, start in zip(members, (0, 8, 16)):
        with open_source(member) as alone:
            own, status = load_cache(alone, replace(cfg, reference_epoch_s=.7))
            assert status['status'] == 'ready'
            np.testing.assert_array_equal(own.accepted, selection.accepted[start:start + 8])
    # The set's motion reference is the middle capture's own.
    with open_source(path) as source, open_source(members[1]) as middle:
        plan = motion_reference_plan(source, cfg, selection)
        own = motion_reference_plan(middle, cfg, load_cache(middle, cfg)[0])
        assert plan['capture_set_member'] == 1 and plan['anchor_index'] == own['anchor_index'] + 8
        estimate = selection.summary['geometry_estimate']
        assert estimate.get('reference_index', plan['anchor_index']) == plan['anchor_index']
    # Preprocessing one capture again makes the set's merged screening stale.
    with open_source(members[2]) as last:
        preprocess_source(last, replace(cfg, reject_saturated=False))
    with open_source(path) as source:
        assert load_cache(source, cfg)[1]['status'] == 'stale'


@pytest.mark.parametrize('device', ['cpu', pytest.param('gpu', marks=pytest.mark.skipif(
    not __import__('torch').cuda.is_available(), reason='CUDA device unavailable'))])
def test_turned_captures_are_matched_before_stacking(tmp_path, device, monkeypatch):
    turns = [-.5, 0., 1.]
    path, _ = write_globe_set(tmp_path, turns)
    truth = globe(6.1, .01) * 100
    inner = np.hypot(*np.mgrid[0:128, 0:128] - 63.5) < 38

    def error(result):
        from scipy.ndimage import shift
        from planetrecon.pipeline.align import phase_correlation_shift
        dx, dy = phase_correlation_shift(truth, result.image)
        return np.sqrt(np.mean((shift(result.image, (-dy, -dx), order=3) - truth)[inner]**2))
    with open_source(path) as source:
        matched = stack_source(source, globe_config(device=device))
    report = matched.provenance['geometry']['capture_set']
    assert report['reference_member'] == 1
    found = [m['orientation_offset_deg'] for m in report['members']]
    np.testing.assert_allclose(found, turns, atol=.1)
    assert all(m['correlation'] > .99 for m in report['members'])
    from planetrecon.gui.batch import quality_tag
    from planetrecon.pipeline.stack_quality import describe
    assert '36 frames stacked' in describe(matched.provenance['stack_quality'])
    assert quality_tag(matched.provenance['stack_quality']).startswith('-n36-q')
    import types
    import planetrecon.pipeline.capture_set_stack as capture_set_stack
    monkeypatch.setattr(capture_set_stack, 'minimize', lambda cost, start, **_: types.SimpleNamespace(x=start))
    with open_source(path) as source:
        unmatched = stack_source(source, globe_config(device=device))
    assert matched.n_used == unmatched.n_used == 36
    assert error(matched) < .75 * error(unmatched)


def saturn_frame(t, turn, dx=0., dy=0., rate=.01):
    globe_params = GlobeParams(equatorial_radius_px=20, flattening=.1, sub_obs_lat_rad=.3,
                               surface_rate_rad_s=rate)
    image = render_saturn(112, 112, FramePose(t, turn, 56 + dx, 56 + dy), globe_params, RingParams(26, 42, transmission=0),
                          lambda lon, lat: 1 + .2*np.cos(5*lon)*np.cos(3*lat),
                          ring_tex=lambda r, theta: 1 + .3*np.cos(r/2.))
    return gaussian_filter(image, 1.)


@pytest.mark.parametrize('device', ['cpu', pytest.param('gpu', marks=pytest.mark.skipif(
    not __import__('torch').cuda.is_available(), reason='CUDA device unavailable'))])
def test_saturn_rings_track_each_capture_in_its_own_orientation(tmp_path, device):
    rng = np.random.default_rng(5)
    turns = [.8, 0., -.6]
    paths = []
    for k, turn in enumerate(np.radians(turns)):
        t = 4.*k + .25*np.arange(8)
        images = np.array([saturn_frame(tt, turn, *rng.normal(0, .8, 2)) for tt in t]) * 20000
        paths.append(write_ser(tmp_path/f'2026-11-24-1050_{k}-CK-L3-Sat.ser', images.astype('u2'),
                               timestamps=EPOCH + np.round(t*TICK).astype(np.int64)))
    path = write_capture_set(tmp_path/('sat' + SET_SUFFIX), paths)
    cfg = ReconstructionConfig(device=device, threads=4, frame_preselection=False, local_alignment=False,
        geometry_mode='saturn', field_center_x=56., field_center_y=56., equatorial_radius_px=20., flattening=.1,
        sub_obs_lat_rad=.3, ring_inner_radius_px=26., ring_outer_radius_px=42., ring_transmission=0.,
        surface_rate_rad_s=.01, field_rate_rad_s=0., reference_epoch_s=5.)
    with open_source(path) as source:
        result = stack_source(source, cfg)
    report = result.provenance['geometry']['capture_set']
    np.testing.assert_allclose([m['orientation_offset_deg'] for m in report['members']], turns, atol=.15)
    assert result.n_used == 24 and result.n_rejected == 0
    assert 'exposed stationary rings' in result.provenance['geometry']['registration']


def test_a_set_needs_a_motion_model(tmp_path):
    path, _ = write_globe_set(tmp_path, [0., 0.], frames=4)
    with open_source(path) as source:
        with pytest.raises(ValueError, match='needs a motion model|stacked with a motion model'):
            stack_source(source, globe_config(geometry_mode='none'))


def test_cli_writes_a_capture_set(tmp_path, capsys):
    from planetrecon.cli import main
    frames = np.zeros((2, 8, 10), 'u2')
    a = write_ser(tmp_path/'2026-11-24-1050_3-CK-L3-Sat.ser', frames, timestamps=EPOCH + TICK*np.array([0, 60]))
    b = write_ser(tmp_path/'2026-11-24-1056_6-CK-L3-Sat.ser', frames, timestamps=EPOCH + TICK*np.array([360, 420]))
    assert main(['capture-set', str(b), str(a)]) == 0
    out = capsys.readouterr().out
    assert '2026-11-24-1053_5-CK-L3-Sat.planetrecon-set · 2 captures · 4 frames' in out


def test_opening_several_captures_in_the_gui_opens_their_set(tmp_path):
    from planetrecon.gui.app import create_app, MainWindow
    create_app(['capture-set'])
    frames = np.zeros((2, 8, 10), 'u2')
    a = write_ser(tmp_path/'2026-11-24-1050_3-CK-L3-Sat.ser', frames, timestamps=EPOCH + TICK*np.array([0, 60]))
    b = write_ser(tmp_path/'2026-11-24-1056_6-CK-L3-Sat.ser', frames, timestamps=EPOCH + TICK*np.array([360, 420]))
    window = MainWindow(settings_path=tmp_path/'settings.json')
    try:
        assert window.open_captures([str(a)]) == str(a)
        opened = window.open_captures([str(b), str(a)])
        assert opened.endswith('2026-11-24-1053_5-CK-L3-Sat.planetrecon-set')
        assert read_capture_set(opened) == [b, a]
    finally:
        window._shutdown()


def test_a_cancelled_set_resumes_at_the_next_capture(tmp_path):
    path, _ = write_globe_set(tmp_path, [0., 0., 0.], frames=6)
    state = tmp_path/'set-state.npz'
    with open_source(path) as source:
        whole = stack_source(source, globe_config())
    started = []

    def cancel():
        return any('(2/3)' in label for label in started)
    with open_source(path) as source:
        partial = stack_source(source, globe_config(), state_checkpoint=state, should_cancel=cancel,
                               on_event=lambda result, info: started.append(info.get('capture') or ''))
    assert partial.incomplete and state.exists()
    with open_source(path) as source:
        resumed = stack_source(source, globe_config(), resume_from=state, state_checkpoint=state)
    assert not resumed.incomplete and resumed.n_used == whole.n_used == 18
    np.testing.assert_allclose(resumed.image, whole.image, rtol=1e-9, atol=1e-9)
