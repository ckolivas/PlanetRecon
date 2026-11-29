"""A stacking region: part of the detector preprocessed and stacked on its own."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift as ndshift

from planetrecon.io.capture_set import write_capture_set
from planetrecon.io.region import RegionSource, parse_region
from planetrecon.io.ser import SERSource, write_ser
from planetrecon.io.source import open_source
from planetrecon.pipeline.baseline import stack_source
from planetrecon.pipeline.preprocess_cache import cache_path_for, load_cache, preprocess_source
from planetrecon.reconstruction import ReconstructionConfig

H, W = 72, 120
REGION = (40, 10, 64, 52)  # x, y, width, height: the planet and its surroundings


def config(**kwargs):
    return ReconstructionConfig(**{**dict(device='cpu', threads=2, batch_frames=8, local_alignment=False,
                                          moon_stacking=False), **kwargs})


def frames(n=24, seed=1, color=False):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((H, W))
    disc = ((xx - 72) / 16) ** 2 + ((yy - 36) / 14) ** 2 < 1
    planet = gaussian_filter(disc * (2000 + 500 * np.cos(yy / 2.) + 300 * np.sin(xx / 3.)), 1.)
    out = []
    for _ in range(n):
        scene = ndshift(planet, rng.normal(0, 1., 2), order=1) + 100
        # A bright distraction outside the region (a moon or hot spot the region leaves out).
        scene[60:64, 4:8] += 3000 * rng.uniform(.5, 1.5)
        out.append(np.clip(scene + rng.normal(0, 10, scene.shape), 0, 65535).astype('u2'))
    out = np.stack(out)
    if color:
        out[:, ::2, ::2] = (out[:, ::2, ::2] * .8).astype('u2')
    return out


def ticks(n):
    return (np.arange(n) * 1e5).astype('<i8') + 638000000000000000


def write(path, data, color=False):
    return write_ser(path, data, timestamps=ticks(len(data)), **({'color_id': 8} if color else {}))


def cropped(data, region=REGION):
    x, y, w, h = region
    return data[:, y:y + h, x:x + w]


def test_region_text_and_bounds(tmp_path):
    assert parse_region('40, 10, 64, 52') == parse_region([40, 10, 64, 52]) == parse_region('(40 10 64 52)') == REGION
    for bad in ('1, 2, 3', '-2, 0, 32, 32', '0, 0, 8, 32', '0, 0, 32.5, 32', 'a, b, c, d'):
        with pytest.raises(ValueError):
            parse_region(bad)
    assert ReconstructionConfig(region=[40, 10, 64, 52]).region == REGION
    path = write(tmp_path / 'a.ser', frames(4))
    with pytest.raises(ValueError, match='beyond'):
        open_source(path, region=(100, 0, 32, 32))
    colour = write(tmp_path / 'c.ser', frames(4, color=True), color=True)
    with pytest.raises(ValueError, match='even row and column'):
        open_source(colour, region=(41, 10, 64, 52))


def test_region_source_reads_the_window_and_records_it(tmp_path):
    data = frames(4)
    with open_source(write(tmp_path / 'a.ser', data), region=REGION) as source:
        assert isinstance(source, RegionSource)
        assert source.frame_shape() == (52, 64) and source.full_shape() == (H, W)
        np.testing.assert_array_equal(source.read_raw(2), cropped(data)[2])
        meta = source.metadata()
        assert (meta.width, meta.height) == (64, 52)
        assert meta.extras['stack_region'].value == {'x': 40, 'y': 10, 'width': 64, 'height': 52,
                                                    'detector_width': W, 'detector_height': H}
        np.testing.assert_array_equal(source.timestamps(), ticks(4))


@pytest.mark.parametrize('device', ['cpu', 'gpu'])
def test_a_region_stacks_exactly_as_the_cropped_capture(tmp_path, device):
    if device == 'gpu':
        torch = pytest.importorskip('torch')
        if not torch.cuda.is_available():
            pytest.skip('CUDA unavailable')
    data = frames()
    whole, part = write(tmp_path / 'whole.ser', data), write(tmp_path / 'part.ser', cropped(data))
    cfg = config(stack_percent=50, frame_selection_mode='frame_count', device=device, local_alignment=True,
                 ap_size=32)
    with open_source(whole, region=REGION) as source:
        preprocess_source(source, replace(cfg, region=REGION))
        region_result = stack_source(source, replace(cfg, region=REGION))
    with SERSource(part) as source:
        preprocess_source(source, cfg)
        expected = stack_source(source, cfg)
    assert region_result.image.shape == (52, 64)
    assert region_result.n_used == expected.n_used
    assert region_result.backend == expected.backend == ('cuda' if device == 'gpu' else 'cpu')
    # GPU sums agree to rounding between runs.
    np.testing.assert_allclose(region_result.image, expected.image, rtol=1e-12 if device == 'gpu' else 0, atol=0)
    assert region_result.provenance['source']['extras']['stack_region']['value']['x'] == 40


def test_each_region_keeps_its_own_preprocessing_cache(tmp_path):
    path = write(tmp_path / 'a.ser', frames())
    cfg = config()
    with SERSource(path) as source:
        preprocess_source(source, cfg)
    with open_source(path, region=REGION) as source:
        assert load_cache(source, replace(cfg, region=REGION))[1]['status'] == 'missing'
        preprocess_source(source, replace(cfg, region=REGION))
    assert cache_path_for(path).is_file()
    assert cache_path_for(path, REGION).name == 'a.ser.region-40-10-64x52.planetrecon-preprocess.npz'
    assert cache_path_for(path, REGION).is_file()
    with SERSource(path) as source:
        whole, report = load_cache(source, cfg)
        assert report['status'] == 'ready' and whole.summary['statistics']['width_px']['mean'] > 0
    with open_source(path, region=REGION) as source:
        assert load_cache(source, replace(cfg, region=REGION))[1]['status'] == 'ready'


def test_calibration_tables_for_the_whole_detector_are_cut_to_the_region(tmp_path):
    data = frames(12)
    bias = np.random.default_rng(4).normal(50, 3, (H, W))
    np.save(tmp_path / 'bias.npy', bias)
    np.save(tmp_path / 'bias_part.npy', cropped(bias[None])[0])
    whole, part = write(tmp_path / 'whole.ser', data), write(tmp_path / 'part.ser', cropped(data))
    cfg = config(frame_preselection=False)
    with open_source(whole, region=REGION) as source:
        got = stack_source(source, replace(cfg, region=REGION, bias_path=str(tmp_path / 'bias.npy')))
    with SERSource(part) as source:
        expected = stack_source(source, replace(cfg, bias_path=str(tmp_path / 'bias_part.npy')))
    np.testing.assert_array_equal(got.image, expected.image)


def test_a_capture_set_stacks_the_region_of_every_capture(tmp_path):
    data = frames(32)
    first = write_ser(tmp_path / 'a.ser', data[:16], timestamps=ticks(16))
    second = write_ser(tmp_path / 'b.ser', data[16:], timestamps=ticks(32)[16:] + 10 ** 7)
    set_path = write_capture_set(tmp_path / 'pair.planetrecon-set', [first, second])
    with open_source(set_path, region=REGION) as source:
        assert source.frame_shape() == (52, 64) and source.region == REGION
        assert all(m.frame_shape() == (52, 64) for m in source.members)
        np.testing.assert_array_equal(source.read_raw(20), cropped(data)[20])
        assert source.metadata().extras['stack_region'].value['width'] == 64
    from planetrecon.pipeline.preprocess_cache import default_cache_path
    with open_source(set_path, region=REGION) as source:
        assert default_cache_path(source).name == 'pair.planetrecon-set.region-40-10-64x52.planetrecon-preprocess.npz'


def test_a_motion_model_uses_positions_in_region_pixels(tmp_path):
    data = frames(16)
    whole, part = write(tmp_path / 'whole.ser', data), write(tmp_path / 'part.ser', cropped(data))
    x, y = REGION[:2]
    cfg = config(geometry_mode='field', field_rate_rad_s=0., equatorial_radius_px=16., frame_preselection=False)
    with open_source(whole, region=REGION) as source:
        got = stack_source(source, replace(cfg, region=REGION, field_center_x=72.5 - x, field_center_y=36.5 - y))
    with SERSource(part) as source:
        expected = stack_source(source, replace(cfg, field_center_x=72.5 - x, field_center_y=36.5 - y))
    np.testing.assert_array_equal(got.image, expected.image)


def test_command_line_region(tmp_path, capsys):
    from planetrecon.cli import main
    path = write(tmp_path / 'a.ser', frames())
    assert main(['preprocess', '--path', str(path), '--device', 'cpu', '--region', '40,10,64,52']) == 0
    assert cache_path_for(path, REGION).is_file()
    out = tmp_path / 'out'
    assert main(['stack', '--path', str(path), '--out', str(out), '--device', 'cpu', '--region', '40,10,64,52']) == 0
    with np.load(out / 'stack.npz') as stacked:
        assert stacked['image'].shape == (52, 64)


def test_gui_box_is_drawn_moved_resized_and_cleared(tmp_path, monkeypatch):
    pytest.importorskip('PySide6')
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from planetrecon.gui.app import MainWindow, create_app
    from test_w14 import pump
    app = create_app([])
    path = write(tmp_path / 'a.ser', frames())
    win = MainWindow(config=ReconstructionConfig(device='cpu', threads=2), settings_path=tmp_path / 'prefs.json')
    try:
        win.window.resize(1000, 700)
        win.show()
        monkeypatch.setattr('planetrecon.gui.app.QFileDialog.getOpenFileNames', lambda *a: ([str(path)], ''))
        win._choose()
        win.zoom.setCurrentText('400%')  # 4 screen pixels per detector pixel
        app.processEvents()
        assert win.view.currentText() == 'Input' and win.applied_region is None
        label = win.image_label

        def drag(a, b):
            QTest.mousePress(label, Qt.MouseButton.LeftButton, pos=QPoint(*a))
            QTest.mouseMove(label, QPoint((a[0] + b[0]) // 2, (a[1] + b[1]) // 2))
            QTest.mouseMove(label, QPoint(*b))
            QTest.mouseRelease(label, Qt.MouseButton.LeftButton, pos=QPoint(*b))
            pump(app, lambda: win.job is None)

        drag((4 * 41, 4 * 11), (4 * 103, 4 * 61))  # Detector (41, 11) to (103, 61): snapped even.
        assert win.applied_region == (40, 10, 64, 52)
        assert win.controls.fields['region'].text() == '40, 10, 64, 52'
        assert win.controls.configuration().region == (40, 10, 64, 52)
        assert 'Stacking region 64×52 at (40, 10)' in win.histogram.text()
        # A manual centre (in region pixels) moves with the region's origin.
        win.controls.fields['field_center_x'].setText('32.5')
        win.controls.fields['field_center_y'].setText('26.5')
        win.controls.geometry_manual.update({'field_center_x', 'field_center_y'})
        drag((4 * 60, 4 * 30), (4 * 50, 4 * 34))  # Move by (-10, +4).
        assert win.applied_region == (30, 14, 64, 52)
        assert float(win.controls.fields['field_center_x'].text()) == pytest.approx(72.5 - 30)
        drag((4 * 94, 4 * 66), (4 * 110, 4 * 70))  # Bottom-right corner, held within the frame.
        assert win.applied_region == (30, 14, 80, 56)
        assert float(win.controls.fields['field_center_y'].text()) == pytest.approx(36.5 - 14)
        QTest.mouseClick(label, Qt.MouseButton.LeftButton, pos=QPoint(4 * 5, 4 * 5))  # A click keeps it.
        assert win.applied_region == (30, 14, 80, 56)
        win.whole_frame_btn.click()
        pump(app, lambda: win.job is None)
        assert win.applied_region is None and win.controls.fields['region'].text() == ''
        assert float(win.controls.fields['field_center_x'].text()) == pytest.approx(72.5)
        # Preprocessing with a region writes the region's cache; the whole-frame view stays.
        win._set_region((40, 10, 64, 52))
        win._preprocess()
        pump(app, lambda: win.job is None, timeout=30)
        assert not win.error.text(), win.error.text()
        assert cache_path_for(path, (40, 10, 64, 52)).is_file() and not cache_path_for(path).exists()
        assert np.shape(win.input_image) == (H, W)
    finally:
        win.window.close()
        app.processEvents()
