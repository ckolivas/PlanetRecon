"""WinJUPOS .ims measurements of stacks and of cached preprocessing."""
from dataclasses import replace
import math
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from planetrecon import winjupos
from planetrecon.reconstruction import ReconstructionConfig
from test_limb_fit import globe
from test_saturn_radius_discovery import scene
from test_w14 import gui, pump


def decode(data):
    assert data[:8] == b'\x07**IMS**'
    values = struct.unpack_from('<12d', data, 0x2c)
    texts, at = [], 0xbc
    for _ in range(10):
        assert data[at:at + 4] == b'*WS*'
        size, = struct.unpack_from('<i', data, at + 4)
        texts.append(data[at + 8:at + 8 + size].decode('utf-16-le'))
        at += 8 + size
    assert len(data) - at == 367
    return SimpleNamespace(header=struct.unpack_from('<ii3d', data, 8), centre=values[7:9],
                           radius=values[9], rotation=values[10], texts=texts)


def stack_result(image, config, **provenance):
    return SimpleNamespace(image=image, validity=np.ones(image.shape, bool),
                           provenance={'config': config.to_dict(), **provenance})


@pytest.mark.parametrize('configured, north', [(0., 0.), (math.pi, math.pi)])
def test_saturn_stack_measures_its_axis_and_takes_the_configured_north_end(configured, north):
    image = scene(latitude=.4, angle=.1, scale=2.)
    config = ReconstructionConfig(rotation_planet='saturn', pole_pa_rad=configured)
    from planetrecon.geometry.saturn_fit import fit_saturn_geometry
    fit = fit_saturn_geometry(image)
    m = winjupos.measure_stack(stack_result(image, config))
    assert (m.cx, m.cy, m.radius) == pytest.approx((fit['cx'], fit['cy'], fit['radius']))
    assert math.cos(m.rotation_rad + fit['pa_rad'] + north) == pytest.approx(1)


def test_stack_ims_is_written_beside_the_image_and_never_replaces_one(tmp_path):
    config = ReconstructionConfig(rotation_planet='jupiter', pole_pa_rad=.9)
    result = stack_result(globe(), config, output_epoch={'offset_from_midpoint_s': 60.})
    from planetrecon.io.ser import write_ser
    capture = write_ser(tmp_path / '2026-01-02-0304_5-XY-R-Jup.ser', np.zeros((2, 16, 16), 'u2'))
    image = tmp_path / '2026-01-02-0305_5-XY-R-Jup.tif'
    first, note = winjupos.save_stack_ims(result, image, capture, '10.5, -20')
    second, _ = winjupos.save_stack_ims(result, image, capture)
    assert (first.name, second.name) == (image.stem + '.ims', image.stem + '-2.ims') and not note
    ims = decode(first.read_bytes())
    assert ims.header[:2] == (14, 5) and ims.header[3:] == (10.5, -20.)
    assert ims.header[2] == pytest.approx(2461042.5 + (3*3600 + 4*60 + 33 + 60)/86400, abs=1e-8)
    assert ims.centre == pytest.approx((104.3, 97.6), abs=.5) and -1.6 < ims.radius - 70 < 0
    assert ims.rotation == pytest.approx(2*math.pi - .9)
    assert ims.texts[:4] == [winjupos.windows_path(image), 'XY', '', 'R-Jup']
    assert decode(second.read_bytes()).header[3:] == (0., 0.)


def test_cached_measurements_use_whole_frame_pixels_and_need_a_measured_limb():
    config = ReconstructionConfig(rotation_planet='saturn', pole_pa_rad=math.pi, region=(100, 40, 64, 64))
    estimate = {'saturn_geometry': {'status': 'estimated'}, 'suggestions': {
        'field_center_x': 30., 'field_center_y': 31., 'equatorial_radius_px': 12., 'pole_pa_rad': -.06}}
    m = winjupos.measure_cached(estimate, config)
    assert (m.cx, m.cy, m.radius) == (130., 71., 12.)
    assert m.rotation_rad == pytest.approx(math.pi + .06)
    mars = {'centre_origin': 'limb edges', 'suggestions': {**estimate['suggestions'], 'pole_pa_rad': -2.1}}
    for pole, warned in ((-2.1, False), (-2.1 + math.pi, False), (0., True)):
        m = winjupos.measure_cached(mars, replace(config, rotation_planet='mars', pole_pa_rad=pole))
        assert m.rotation_rad == pytest.approx(-pole % (2*math.pi)) and ('measured -120.3°' in m.note) == warned
    for bad, cfg in (({**estimate, 'applicable': False}, config),
                     ({**estimate, 'saturn_geometry': {'status': 'unresolved'}}, config),
                     (estimate, replace(config, rotation_planet='mars')),
                     (estimate, replace(config, rotation_planet=None))):
        with pytest.raises(ValueError):
            winjupos.measure_cached(bad, cfg)


@pytest.mark.parametrize('text', ['1', 'a, b', '181, 0', '0, 91', 'nan, 0'])
def test_bad_sites_are_refused(text):
    with pytest.raises(ValueError, match='WinJUPOS site'):
        winjupos.parse_site(text)


def test_gui_saves_cached_measurements_and_never_loses_a_stack_to_them(gui, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from planetrecon.export import ExportConfig
    from planetrecon.jobs import result_payload
    from test_w14 import result
    app, win = gui
    win.path = tmp_path / '2026-01-02-0304_5-XY-R-Jup.ser'
    from planetrecon.io.ser import write_ser
    write_ser(win.path, np.zeros((2, 16, 16), 'u2'))
    win.controls.fields['rotation_planet'].setCurrentIndex(
        win.controls.fields['rotation_planet'].findData('jupiter'))
    assert not win.cached_ims_btn.isEnabled()
    win.preprocessing_info = {'status': 'ready', 'geometry_estimate': {
        'centre_origin': 'limb edges', 'suggestions': {
            'field_center_x': 8., 'field_center_y': 9., 'equatorial_radius_px': 5.}}}
    win._buttons()
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(tmp_path / 'cached'), ''))
    win.cached_ims_btn.click()
    assert decode((tmp_path / 'cached.ims').read_bytes()).centre == (8., 9.)
    assert 'pole angle is unknown' in win.save_status.text()
    win.save_ims.setChecked(True)
    win.ims_site.setText('999, 0')
    with pytest.raises(ValueError, match='WinJUPOS site'):
        win._check_export_settings()
    win.ims_site.clear()
    win._accept_result(result_payload(result(incomplete=False)))
    image = tmp_path / 'stack.tif'
    assert win.save_result(image, ExportConfig('tiff32_raw'))
    pump(app, lambda: win.export_worker is None)
    assert image.is_file() and not image.with_suffix('.ims').exists()
    assert 'Saved' in win.save_status.text() and 'WinJUPOS measurements not saved' in win.save_status.text()
