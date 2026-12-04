"""Globe light that deposition keeps off its spin position counts less, and its share changes gradually."""
import numpy as np
import pytest

from planetrecon.geometry.coords import detector_xy_grids
from planetrecon.geometry.globe import GlobeParams
from planetrecon.geometry.limb import PLACEMENT_PX, placement_weight
from planetrecon.geometry.model import OblateGlobeModel, deposition_model
from planetrecon.geometry.pose import FramePose
from planetrecon.geometry.rings import RingParams
from planetrecon.geometry.saturn import SaturnSceneModel
from test_globe_limb_taper import devices

SATURN_RATE = 1.6378e-4
H, W, CX, CY, R = 200, 320, 160.3, 100.2, 60.


def globe(lat=-.13):
    return GlobeParams(equatorial_radius_px=R, flattening=.1, pole_pa_rad=-.05, sub_obs_lat_rad=lat,
                       sub_obs_lon0_rad=0., surface_rate_rad_s=SATURN_RATE, reference_epoch_s=0.)


def saturn(lat=-.13):
    return SaturnSceneModel(globe(lat), RingParams(1.5*R, 2.25*R, .35, None, None), apply_field=True,
                            apply_surface=True, ld_power=.5)


def deposit(model, dt, src=None):
    x, y = detector_xy_grids(H, W)
    src = src or FramePose(dt, .01, CX + .4, CY - .3)
    return deposition_model(model).src_to_ref(x, y, src, FramePose(0., 0., CX, CY), gain=True, placement=True)


def test_a_few_minutes_keeps_almost_every_globe_sample():
    # A single capture: spin moves limb light little more than the tolerance's start.
    *_, error, _held = deposit(OblateGlobeModel(globe(), ld_power=.5), 180.)
    assert error.max() < PLACEMENT_PX[0] + .2
    assert placement_weight(error).min() > .9


def test_half_an_hour_drops_the_limb_band_gradually():
    *_, error, _held = deposit(OblateGlobeModel(globe(), ld_power=.5), 900.)
    weight = placement_weight(error)
    x, y = detector_xy_grids(H, W)
    r = np.hypot(x - CX, y - CY)
    assert error.max() > PLACEMENT_PX[1] and weight[r < .3*R].min() > .999  # The centre keeps every frame.
    assert weight[(r > .9*R) & (r < R) & (abs(y - CY) < 10)].mean() < .5  # Limb band along the equator.
    # The share changes over several pixels, never as a step.
    assert max(np.abs(np.diff(weight, axis=0)).max(), np.abs(np.diff(weight, axis=1)).max()) < .2


@pytest.mark.parametrize('lat', [-.13, -.45])
def test_saturn_ring_light_over_the_globe_is_not_misplaced_globe_light(lat):
    model = saturn(lat)
    src = FramePose(900., 0., CX, CY)  # Field-free sky offsets are then x - CX, CY - y.
    *_, error, held = deposit(model, 900., src)
    x, y = detector_xy_grids(H, W)
    sx, sy = x - CX, CY - y
    on_globe = model.classify_detector(x, y, src)['on_globe']
    inside = model.front_ring_inside(sx, sy)
    cover = model.front_ring_cover(sx, sy)
    assert np.all(error[on_globe & (inside == 1)] == 0)
    # Ring alignment holds globe light beside the ring only where spin would carry ring light
    # across its edges: never near the central meridian, where spin runs along the ring.
    beside = on_globe & (inside == 0) & (cover > .99)
    assert beside.any() and held[beside & (abs(sx) < .2*R)].max() < PLACEMENT_PX[0]
    weight = placement_weight(error, model.ring_light(x, y, src), held)
    if lat == -.13:  # At a low opening the globe beside the ring keeps every frame.
        assert weight[beside & (np.hypot(sx, sy) < .35*R)].min() > .99  # Clear of the limb band.
    else:
        assert (held[beside] > PLACEMENT_PX[1]).any()


def test_a_long_span_keeps_every_frame_in_the_ring_and_drops_only_a_strip_beside_it():
    # Ring light over the globe is placed correctly by every frame, and the loss beside the
    # ring spreads only a few pixels: the limb's wider spread made a band ~40 px deep.
    model = saturn(-.45)
    src = FramePose(900., 0., CX, CY)
    *_, error, held = deposit(model, 900., src)
    x, y = detector_xy_grids(H, W)
    sx, sy = x - CX, CY - y
    ring = model.ring_light(x, y, src)
    weight = placement_weight(error, ring, held)
    on_globe = model.classify_detector(x, y, src)['on_globe']
    centre = on_globe & (np.hypot(sx, sy) < .8*R)
    assert np.all(weight[centre & (ring == 1)] == 1.)
    beside = centre & (held > PLACEMENT_PX[1]) & (ring == 0)
    assert beside.any() and weight[beside].max() < .05
    # Rows of the central globe well away from the held strip keep every frame.
    from scipy.ndimage import distance_transform_edt
    far = distance_transform_edt(~(held > 0)) > 12
    inner = on_globe & (np.hypot(sx, sy) < .35*R)  # Clear of the limb band's own spread.
    assert (inner & far).any() and weight[inner & far].min() > .99
    # Without the narrow spread beside the ring, rows near the held strip would lose more frames.
    from planetrecon.geometry.limb import PLACEMENT_SPREAD_PX
    assert ((weight - placement_weight(error, ring))[on_globe] > .1).any() and PLACEMENT_SPREAD_PX[0] > 3


@pytest.mark.skipif('gpu' not in devices(), reason='CUDA unavailable')
@pytest.mark.parametrize('kind', ['globe', 'saturn'])
def test_cuda_placement_matches_the_cpu_model(kind):
    from planetrecon.backends.torch_globe import TorchGlobeAccumulator
    from planetrecon.backends.torch_saturn import TorchSaturnAccumulator
    zero = np.zeros((H, W))
    ref = FramePose(0., 0., CX, CY)
    poses = [FramePose(dt, .01, CX + .4, CY - .3) for dt in (-900., 400.)]
    if kind == 'globe':
        model = OblateGlobeModel(globe(), ld_power=.5)
        accumulator = TorchGlobeAccumulator((H, W), model, 'MONO', zero, zero, None, None)
    else:
        model = saturn()
        accumulator = TorchSaturnAccumulator((H, W), model, 'MONO', zero, zero, None, None, zero, zero, ref)
    for single in (True, False):
        *_, placed = accumulator.placed_sample_map(poses[0] if single else poses, ref)
        placed = placed.cpu().numpy()
        for k, pose in enumerate(poses[:1] if single else poses):
            x, y = detector_xy_grids(H, W)
            *_, error, held = deposition_model(model).src_to_ref(x, y, pose, ref, gain=True, placement=True)
            ring = model.ring_light(x, y, pose) if kind == 'saturn' else None
            np.testing.assert_allclose(placed if single else placed[k], placement_weight(error, ring, held),
                                       atol=1e-4)
