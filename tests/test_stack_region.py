"""A stacking region: part of the detector preprocessed and stacked on its own."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift as ndshift

from planetrecon.io.capture_set import write_capture_set
from planetrecon.io.region import RegionSource, offset_text, parse_region, parse_size, place_region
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
        assert win.controls.fields['region'].text() == '64, 52'
        assert win.controls.region_offset.text() == offset_text(REGION, (W, H))
        assert win.controls.configuration().region == (40, 10, 64, 52)
        assert f'Stacking region 64×52, offset ({offset_text(REGION, (W, H))}) from the centre' in win.histogram.text()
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


def test_sizes_are_centred_and_offsets_kept_on_other_frames():
    assert parse_size('440, 268') == parse_size('440x268') == parse_size(' 440 268 ') == (440, 268)
    assert parse_size('  ') is None
    for bad in ('440', '1, 2, 440, 268', '8, 268', '-32, 32', '32.5, 32', 'a, b'):
        with pytest.raises(ValueError):
            parse_size(bad)
    # Centred, to an even origin: the offset reports what rounding left.
    assert place_region((440, 268), (640, 480)) == (100, 106, 440, 268)
    assert offset_text((100, 106, 440, 268), (640, 480)) == '0, 0'
    assert place_region((442, 271), (640, 480)) == (98, 104, 442, 271)
    assert offset_text((98, 104, 442, 271), (640, 480)) == '-1, -0.5'
    assert place_region((640, 480), (640, 480)) == (0, 0, 640, 480)
    # A placed box is exact on its own frame, whatever its origin, and keeps its offset on another.
    for place in ((111, 21), (111, 21, 640, 480)):
        assert place_region((440, 268), (640, 480), place) == (111, 21, 440, 268)
    place = (140, 66, 640, 480)
    assert offset_text((*place[:2], 440, 268), (640, 480)) == '+40, -40'
    wide = place_region((440, 268), (1280, 960), place)
    assert wide == (460, 306, 440, 268) and offset_text(wide, (1280, 960)) == '+40, -40'
    assert place_region((440, 268), (640, 960), place) == (140, 306, 440, 268)
    # Held within a smaller frame, and refused where it cannot fit.
    assert place_region((440, 268), (450, 271), place) == (10, 0, 440, 268)
    with pytest.raises(ValueError, match='440×268 stacking region is larger than the 400×300 frame'):
        place_region((440, 268), (400, 300))


@pytest.fixture
def region_window(tmp_path, monkeypatch):
    pytest.importorskip('PySide6')
    from PySide6.QtTest import QTest
    from planetrecon.gui.app import MainWindow, create_app
    from test_w14 import pump
    app = create_app([])
    windows = []

    def window(**kwargs):
        windows.append(MainWindow(settings_path=tmp_path / 'prefs.json', **kwargs))
        return windows[-1]

    def open_capture(win, path):
        monkeypatch.setattr('planetrecon.gui.app.QFileDialog.getOpenFileNames', lambda *a: ([str(path)], ''))
        win._choose()
        pump(app, lambda: win.job is None, timeout=30)

    def type_size(win, text):
        edit = win.controls.fields['region']
        edit.selectAll()
        QTest.keyClicks(edit, text)
        edit.editingFinished.emit()
        pump(app, lambda: win.job is None, timeout=30)
    yield window, open_capture, type_size
    for win in windows:
        win.window.close()
    app.processEvents()


def capture_of(tmp_path, name, width, height):
    return write_ser(tmp_path / name, np.full((4, height, width), 100, np.uint16))


def test_gui_typed_size_is_centred_and_a_dragged_one_keeps_its_offset(region_window, tmp_path):
    window, open_capture, type_size = region_window
    small, large = capture_of(tmp_path, 'small.ser', 160, 120), capture_of(tmp_path, 'large.ser', 320, 200)
    tiny = capture_of(tmp_path, 'tiny.ser', 48, 40)
    win = window(config=ReconstructionConfig(device='cpu', threads=2))
    controls = win.controls
    # Typed before any capture: centred on whichever one is opened.
    type_size(win, '64, 52')
    assert controls.configuration().region is None and win.applied_region is None
    assert controls.region_offset.text() == 'Shown with a capture'
    for path, expected in ((small, (48, 34, 64, 52)), (large, (128, 74, 64, 52)), (small, (48, 34, 64, 52))):
        open_capture(win, path)
        assert win.applied_region == controls.configuration().region == expected
        assert controls.region_offset.text() == '0, 0'
    # A dragged box reports its offset, kept on another frame size and exactly restored on its own.
    win._set_region((20, 40, 64, 52))
    assert controls.fields['region'].text() == '64, 52' and controls.region_offset.text() == '-28, +6'
    controls.fields['region'].editingFinished.emit()  # Leaving the box untouched keeps its place.
    assert win.applied_region == (20, 40, 64, 52)
    open_capture(win, large)
    assert win.applied_region == (100, 80, 64, 52) and controls.region_offset.text() == '-28, +6'
    open_capture(win, small)
    assert win.applied_region == (20, 40, 64, 52)
    # Typing a size, even the same one, centres it again.
    type_size(win, '64, 52')
    assert win.applied_region == (48, 34, 64, 52) and controls.region_offset.text() == '0, 0'
    # Bad sizes are refused and keep the applied region.
    for bad in ('64', '10, 20, 64, 52', '200, 52'):
        type_size(win, bad)
        assert win.error.text() and win.applied_region == (48, 34, 64, 52)
    type_size(win, '64, 52')
    assert not win.error.text() and win.applied_region == (48, 34, 64, 52)
    # A capture too small for the box is shown but not processed until the box is changed.
    open_capture(win, tiny)
    assert 'larger than the 48×40 frame' in win.error.text()
    assert win.input_image is not None and win.applied_region is None
    win._preprocess()
    assert win.job is None and 'larger than the 48×40 frame' in win.error.text()
    win.whole_frame_btn.click()
    assert not win.error.text() and controls.configuration().region is None


def test_gui_recentre_button_keeps_the_size(region_window, tmp_path):
    import json
    window, open_capture, type_size = region_window
    win = window(config=ReconstructionConfig(device='cpu', threads=2))
    controls, button = win.controls, win.recentre_btn
    assert not button.isEnabled()  # Whole frame.
    open_capture(win, capture_of(tmp_path, 'a.ser', 160, 120))
    win._set_region((20, 40, 64, 52))
    assert button.isEnabled() and controls.region_offset.text() == '-28, +6'
    # An entered position stays on the same detector pixel.
    controls.fields['field_center_x'].setText('30.0')
    controls.geometry_manual.add('field_center_x')
    button.click()
    assert win.applied_region == controls.configuration().region == (48, 34, 64, 52)
    assert controls.fields['region'].text() == '64, 52' and controls.region_offset.text() == '0, 0'
    assert float(controls.fields['field_center_x'].text()) == pytest.approx(30 + 20 - 48)
    assert not button.isEnabled()
    assert json.loads((tmp_path / 'prefs.json').read_text())['controls']['region_place'] is None
    # A box dragged to the exact centre becomes a centred one, and that is saved too.
    win._set_region((48, 34, 64, 52))
    assert button.isEnabled()
    button.click()
    assert win.applied_region == (48, 34, 64, 52) and not button.isEnabled()
    assert json.loads((tmp_path / 'prefs.json').read_text())['controls']['region_place'] is None
    # Like dragging, it waits for processing to finish.
    win._set_region((20, 40, 64, 52))
    win.run_stage = 'stack'
    win._buttons()
    assert not button.isEnabled()
    win._recentre_region()
    assert win.applied_region == (20, 40, 64, 52) and controls.region_place == (20, 40, 160, 120)
    win.run_stage = None
    win._buttons()
    assert button.isEnabled()
    win.whole_frame_btn.click()
    assert not button.isEnabled()


def test_gui_region_survives_restart_and_old_settings_keep_their_position(region_window, tmp_path):
    import json
    window, open_capture, type_size = region_window
    path = capture_of(tmp_path, 'a.ser', 160, 120)
    win = window(config=ReconstructionConfig(device='cpu', threads=2))
    open_capture(win, path)
    win._set_region((20, 40, 64, 52))
    win.window.close()
    prefs = tmp_path / 'prefs.json'
    saved = json.loads(prefs.read_text())
    assert saved['controls']['fields']['region'] == '64, 52'
    assert saved['controls']['region_place'] == [20, 40, 160, 120]
    win = window()
    assert win.controls.fields['region'].text() == '64, 52'
    open_capture(win, path)
    assert win.applied_region == (20, 40, 64, 52) and win.controls.region_offset.text() == '-28, +6'
    win.window.close()
    # Earlier settings hold "x, y, width, height": the same window, so its cache still applies.
    saved = json.loads(prefs.read_text())
    saved['controls']['fields']['region'] = '21, 41, 64, 52'
    del saved['controls']['region_place']
    prefs.write_text(json.dumps(saved))
    win = window()
    assert win.controls.fields['region'].text() == '64, 52'
    open_capture(win, path)
    assert win.applied_region == (21, 41, 64, 52)
    assert win.controls.region_place == (21, 41, 160, 120)
    # An explicit configuration's region is placed exactly too.
    from planetrecon.gui.controls import ConfigControls
    controls = ConfigControls(ReconstructionConfig(region=(10, 12, 64, 52)))
    assert controls.configuration().region == controls.place_region((160, 120)) == (10, 12, 64, 52)


def test_batch_centres_the_size_on_each_capture(region_window, tmp_path):
    from test_w14 import pump
    from planetrecon.gui.app import create_app
    window, open_capture, type_size = region_window
    paths = [capture_of(tmp_path, 'small.ser', 160, 120), capture_of(tmp_path, 'large.ser', 320, 200)]
    win = window(config=ReconstructionConfig(device='cpu', threads=2))
    seen = []
    win._processing_done, done = (lambda kind: (seen.append(win.applied_region), done(kind))), win._processing_done
    win.controls.fields['region'].setText('64, 52')
    (tmp_path / 'out').mkdir()
    assert win.start_batch(paths, tmp_path / 'out')  # Blank captures fail; only the placement matters.
    pump(create_app([]), lambda: not win.batch_active, timeout=30)
    assert seen == [(48, 34, 64, 52), (128, 74, 64, 52)]
