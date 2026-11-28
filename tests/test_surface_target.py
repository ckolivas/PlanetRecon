"""The Moon surface preset: a surface that fills the frame is screened and stacked without a disc."""
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift as ndshift

from planetrecon.geometry.discovery import discover_geometry
from planetrecon.geometry.rotation import PRESETS, planet_from_capture_name, preset_label
from planetrecon.io.ser import SERSource, write_ser
from planetrecon.io.source import ArraySource
from planetrecon.pipeline.baseline import stack_source
from planetrecon.pipeline.preprocess import measure_frame, screen_source
from planetrecon.pipeline.preprocess_cache import load_cache, preprocess_source
from planetrecon.reconstruction import ReconstructionConfig

MOON = '2026-04-27-1128_8-CK-L3-Moon.ser'


def craters(shape=(96, 128), seed=4):
    """Bright cratered terrain covering every pixel."""
    rng = np.random.default_rng(seed)
    image = 2000 + gaussian_filter(rng.normal(0, 400, shape), 3) + gaussian_filter(rng.normal(0, 150, shape), 1)
    y, x = np.indices(shape)
    for cy, cx, r in rng.uniform((0, 0, 4), (*shape, 12), (12, 3)):
        d = np.hypot(y - cy, x - cx)
        image += 600 * np.exp(-((d - r) / 1.5) ** 2) - 400 * (d < r - 1)
    return image


def frames(n=20, seed=5):
    """The terrain drifting and blurred by seeing, with noise; every fifth frame softer."""
    rng = np.random.default_rng(seed)
    scene = craters()
    out = []
    for k in range(n):
        frame = ndshift(scene, rng.normal(0, 1.5, 2), order=3, mode='reflect')
        frame = gaussian_filter(frame, 2.5 if k % 5 == 0 else .8)
        out.append(np.clip(frame + rng.normal(0, 20, frame.shape), 0, 65535))
    return np.stack(out)


def config(**kwargs):
    return ReconstructionConfig(**{**dict(device='cpu', threads=2, rotation_planet='moon'), **kwargs})


def test_moon_in_the_filename_selects_the_surface_preset():
    assert planet_from_capture_name(MOON) == 'moon' and planet_from_capture_name('lunar-01.ser') == 'moon'
    assert 'moon' in PRESETS and preset_label('moon') == 'Moon (surface fills frame)'


def test_the_surface_preset_has_no_disc_to_derotate():
    cfg = config()
    assert cfg.surface_target and cfg.effective_surface_rate() is None
    assert not ReconstructionConfig(rotation_planet='jupiter').surface_target
    for mode in ('field', 'surface', 'combined', 'saturn'):
        with pytest.raises(ValueError, match='Motion model None'):
            replace(config(), geometry_mode=mode).validate()


def test_a_full_frame_surface_is_measured_instead_of_clipped():
    frame = craters()
    *values, status = measure_frame(frame, 'mono')
    assert status in ('clipped_target', 'no_target')  # No planet silhouette inside the frame.
    *values, status = measure_frame(frame, 'mono', surface=True)
    assert status == 'ok' and values[0] > 0
    assert values[1:3] == [128., 96.] and values[5] == 0. and np.isfinite(values).all()
    *_, status = measure_frame(np.full((96, 128), 500.), 'mono', surface=True)
    assert status == 'no_target'


def test_screening_keeps_the_sharp_frames_of_a_surface():
    source = ArraySource(frames(), timestamps=np.arange(20.))
    planet = screen_source(source, config(rotation_planet=None))
    reasons = planet.summary['rejected_indices_by_reason']
    assert planet.accepted.sum() == 0 and len(reasons['clipped_target']) + len(reasons['no_target']) == 20
    surface = screen_source(source, config())
    # The four softened frames score lowest; the rest pass.
    assert set(np.argsort(surface.measurements[:, 0])[:4]) == set(range(0, 20, 5))
    assert surface.accepted.sum() >= 16
    assert 'whole-frame' in surface.summary['size_method']


def test_screens_for_planets_and_surfaces_never_stand_in_for_each_other(tmp_path):
    path = write_ser(tmp_path / MOON, np.round(frames(12)).astype('u2'), timestamps=np.arange(12) * 10**6)
    with SERSource(path) as source:
        selection = preprocess_source(source, config())
        assert selection.identity['target'] == 'surface' and selection.accepted.sum() >= 9
        assert selection.summary['geometry_estimate']['status'] == 'not_applicable'
        assert load_cache(source, config())[1]['status'] == 'ready'
        for verify in (True, False):
            assert load_cache(source, config(rotation_planet=None), verify=verify)[1]['status'] == 'stale'
        preprocess_source(source, config(rotation_planet='jupiter'))
        assert load_cache(source, config(rotation_planet='saturn'))[1]['status'] == 'ready'
        for verify in (True, False):
            assert load_cache(source, config(), verify=verify)[1]['status'] == 'stale'


def test_discovery_reports_nothing_to_measure():
    source = ArraySource(frames(12), timestamps=np.arange(12.))
    cfg = config()
    report = discover_geometry(source, cfg, screen_source(source, cfg))
    assert report['suggestions'] == {} and report['status'] == 'not_applicable'
    assert 'fills the frame' in report['notes'][0]


@pytest.mark.parametrize('local_alignment', [False, True])
def test_a_surface_stacks_with_alignment_points_and_no_moon_search(tmp_path, local_alignment):
    path = write_ser(tmp_path / MOON, np.round(frames()).astype('u2'), timestamps=np.arange(20) * 10**6)
    cfg = config(local_alignment=local_alignment, moon_stacking=True, ap_size=32)
    with SERSource(path) as source:
        preprocess_source(source, cfg)
        result = stack_source(source, cfg)
    assert result.n_used >= 16
    assert result.provenance['surface_target']['preset'] == 'moon'
    assert result.provenance['moons'] == {'enabled': True, 'skipped': 'the surface fills the frame'}
    if local_alignment:
        assert result.provenance['local_alignment']['points'] > 4
    from planetrecon.pipeline.align import phase_correlation_shift
    truth = gaussian_filter(craters(), .8)
    dx, dy = phase_correlation_shift(result.image, truth)
    aligned = ndshift(truth, (-dy, -dx), order=3, mode='reflect')
    inner = (slice(10, -10), slice(10, -10))
    # Registered on the terrain: the stack matches the scene, sharper than a soft frame does.
    corr = np.corrcoef(result.image[inner].ravel(), aligned[inner].ravel())[0, 1]
    soft = gaussian_filter(craters(), 2.5)
    assert corr > .99 and corr > np.corrcoef(soft[inner].ravel(), truth[inner].ravel())[0, 1]


def test_choosing_the_surface_preset_locks_motion_model_none():
    from planetrecon.gui.app import create_app
    from planetrecon.gui.controls import ConfigControls
    create_app(['surface-target'])
    controls = ConfigControls(ReconstructionConfig(geometry_mode='combined'))
    mode, chooser = controls.fields['geometry_mode'], controls.fields['rotation_planet']
    controls.suggest_capture_planet(MOON)
    assert controls.configuration().rotation_planet == 'moon'
    assert controls.configuration().geometry_mode == 'none' and not mode.isEnabled()
    assert 'whole field' in controls.planet_identification_label.text()
    assert chooser.currentText() == 'Moon (surface fills frame)'
    chooser.setCurrentIndex(chooser.findData('jupiter'))
    assert mode.isEnabled()
