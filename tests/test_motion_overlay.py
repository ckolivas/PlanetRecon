"""Predicted motion arrows follow the stack's own motion model."""
import numpy as np
import pytest

from planetrecon.geometry.globe import GlobeParams
from planetrecon.geometry.model import OblateGlobeModel, FieldOnlyModel
from planetrecon.geometry.pose import FramePose
from planetrecon.gui.motion import predicted_motion
from planetrecon.reconstruction import ReconstructionConfig


def config(**kwargs):
    return ReconstructionConfig(**{'geometry_mode': 'surface', 'field_center_x': 200., 'field_center_y': 150.,
                                   'equatorial_radius_px': 80., 'surface_rate_rad_s': 1.7e-4,
                                   'sub_obs_lat_rad': .3, 'pole_pa_rad': .4, **kwargs})


def tangent_at_middle(points):
    k = len(points) // 2
    return points[k+1] - points[k-1], points[k]


@pytest.mark.parametrize('rate', [1.7e-4, -1.7e-4])
@pytest.mark.parametrize('lat', [.3, -.3, .02, -.02])  # Nearly edge-on views are drawn tilted.
def test_surface_arrow_runs_the_way_the_globe_model_moves_features(rate, lat):
    cfg = config(surface_rate_rad_s=rate, sub_obs_lat_rad=lat)
    arrows, notes = predicted_motion(cfg)
    (arrow,) = [a for a in arrows if a.kind == 'surface']
    assert not notes
    direction, (x, y) = tangent_at_middle(arrow.points)
    assert np.hypot(x - 200, y - 150) < 80  # On the disc.
    globe = GlobeParams(80., pole_pa_rad=.4, sub_obs_lat_rad=lat, surface_rate_rad_s=rate)
    dt = 10.
    later_x, later_y, valid = OblateGlobeModel(globe, apply_field=False).src_to_ref(
        np.array([x]), np.array([y]), FramePose(0., 0., 200., 150.), FramePose(dt, 0., 200., 150.))
    assert valid[0] and np.dot(direction, [later_x[0] - x, later_y[0] - y]) > 0


def test_reversed_rotation_reverses_the_preset_arrow():
    forward, _ = predicted_motion(config(surface_rate_rad_s=None, rotation_planet='saturn'))
    backward, _ = predicted_motion(config(surface_rate_rad_s=None, rotation_planet='saturn', reverse_rotation=True))
    np.testing.assert_allclose(forward[0].points, backward[0].points[::-1])


@pytest.mark.parametrize('rate', [2e-4, -2e-4])
def test_field_arrow_turns_with_the_field_and_stays_on_the_detector(rate):
    cfg = config(geometry_mode='saturn', field_rate_rad_s=rate, ring_inner_radius_px=100.,
                 ring_outer_radius_px=140.)
    arrows, _ = predicted_motion(cfg, shape=(300, 400))
    field = next(a for a in arrows if a.kind == 'field')
    assert (field.points[:, 1] >= 0).all() and (field.points[:, 1] <= 300).all()
    direction, (x, y) = tangent_at_middle(field.points)
    later_x, later_y, _ = FieldOnlyModel().src_to_ref(np.array([x]), np.array([y]),
        FramePose(0., 0., 200., 150.), FramePose(10., rate*10., 200., 150.))
    assert np.dot(direction, [later_x[0] - x, later_y[0] - y]) > 0


def test_notes_explain_missing_predictions():
    assert predicted_motion(config(geometry_mode='none'))[0] == []
    assert 'centre and radius' in predicted_motion(config(field_center_x=None))[1][0]
    arrows, notes = predicted_motion(config(geometry_mode='combined'))
    assert [a.kind for a in arrows] == ['surface', 'north'] and 'estimated when stacking' in notes[0]
    assert [a.kind for a in predicted_motion(config(surface_rate_rad_s=0.))[0]] == ['north']


def north(shape=None, **kwargs):
    arrows, notes = predicted_motion(config(**kwargs), shape=shape)
    found = [a for a in arrows if a.kind == 'north']
    return (found[0].points if found else None), notes


@pytest.mark.parametrize('lat', [.3, -.3, 0.])
def test_north_arrow_points_from_the_limb_to_the_pole_end_and_turns_when_flipped(lat):
    up, _ = north(pole_pa_rad=0., sub_obs_lat_rad=lat)
    down, _ = north(pole_pa_rad=np.pi, sub_obs_lat_rad=lat)
    for points, sign in ((up, -1), (down, 1)):  # Image rows grow downward.
        tail, tip = points[0], points[-1]
        assert np.hypot(tail[0] - 200, tail[1] - 150) > 80  # Beyond the limb.
        assert sign * (tip[1] - tail[1]) > 0 and abs(tip[0] - tail[0]) < 1e-9
    tilted, _ = north(pole_pa_rad=.4)
    direction = tilted[-1] - tilted[0]
    globe = GlobeParams(80., pole_pa_rad=.4, sub_obs_lat_rad=.3)
    from planetrecon.geometry.globe import body_to_sky
    px, py, _, _ = body_to_sky(0., np.pi / 2, globe, 0.)
    assert np.dot(direction, [px, -py]) / np.hypot(*direction) / np.hypot(px, py) == pytest.approx(1.)


def test_north_arrow_follows_the_field_attitude_and_stays_on_the_detector():
    plain, _ = north(geometry_mode='saturn', pole_pa_rad=0., field_angle0_rad=0., ring_inner_radius_px=100.,
                     ring_outer_radius_px=140.)
    turned, _ = north(geometry_mode='saturn', pole_pa_rad=0., field_angle0_rad=.3, ring_inner_radius_px=100.,
                      ring_outer_radius_px=140.)
    angle = lambda p: np.arctan2(-(p[-1][1] - p[0][1]), p[-1][0] - p[0][0])
    assert angle(turned) - angle(plain) == pytest.approx(.3)
    # No room above the disc: drawn on the disc instead.
    inside, _ = north(field_center_y=60., shape=(300, 400))
    assert (inside[:, 1] >= 0).all() and np.hypot(*(inside[0] - [200, 60])) < 80
    pole_on, notes = north(sub_obs_lat_rad=np.pi / 2)
    assert pole_on is None and any('Pole-on' in n for n in notes)


def test_image_tab_draws_arrows_after_preprocessing(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    from planetrecon.gui.app import MainWindow, create_app
    app = create_app([])
    win = MainWindow(config=config(local_alignment=True))
    try:
        win.input_image = np.full((300, 400), 100.)
        win.input_stride = 1
        win.view.setCurrentText('Input')
        win.zoom.setCurrentText('100%')
        win.black.setValue(0.); win.white.setValue(1000.)

        def drawn():
            win._draw()
            return win.image_label.pixmap().toImage()
        plain = drawn()
        win.preprocessing_info = {'status': 'ready'}
        arrows = drawn()
        assert arrows != plain and 'Predicted motion: surface' in win.histogram.text()
        assert 'North (green N)' in win.histogram.text()
        # Flipping the pole redraws the north arrow the other way.
        win.controls.fields['pole_pa_rad'].setText('0')
        before = drawn()
        win.controls.flip_pole_button.click()
        assert win.controls.fields['pole_pa_rad'].text() == '180'
        assert drawn() != before
        win.motion_check.setChecked(False)
        assert drawn() == plain
    finally:
        win.window.close()
