"""Unless turned off, every stack puts its target's centre of brightness at the centre of the frame."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift as ndshift

from planetrecon import resume
from planetrecon.io.ser import SERSource, write_ser
from planetrecon.io.source import ArraySource
from planetrecon.pipeline.baseline import stack_source
from planetrecon.pipeline.centring import (CLIPPED, NO_TARGET, Centring, brightness_centre, stack_centre,
                                           valid_state)
from planetrecon.pipeline.preprocess_cache import preprocess_source
from planetrecon.reconstruction import ReconstructionConfig

H, W = 110, 128


def disc(y, x, radius=24., shape=(H, W)):
    """A textured disc, brighter on one side so its centre of brightness is off its limb's centre."""
    yy, xx = np.indices(shape)
    u, v = xx - x, yy - y
    light = 2000 + 400 * np.cos(v / 2.5) + 250 * np.sin(u / 3. + v / 5.) + 12 * u
    return gaussian_filter((np.hypot(u, v) < radius) * light, 1.2)


def off_centre(result):
    centre, reason = brightness_centre(result.image, result.coverage > 0 if result.coverage.ndim == 2
                                       else result.coverage.min(axis=2) > 0)
    assert reason is None
    return np.array(centre) - [(result.image.shape[1] - 1) / 2, (result.image.shape[0] - 1) / 2]


def capture(tmp_path, *, position=(50., 70.), n=24, kind='mono', seed=2, jitter=2.):
    rng = np.random.default_rng(seed)
    planet = disc(*position)
    shifts = rng.normal(0, jitter, (n, 2))
    frames = np.stack([ndshift(planet, s, order=1) + 100 + rng.normal(0, 15, planet.shape) for s in shifts])
    if kind == 'RGGB':
        frames[:, ::2, ::2] *= .8
    frames = np.clip(frames, 0, 65535).astype('u2')
    ticks = np.arange(n) * 100000 + 638000000000000000
    return write_ser(tmp_path / 'planet.ser', frames, color_id=8 if kind == 'RGGB' else 0,
                     timestamps=ticks.astype('<i8'))


def config(**kwargs):
    return ReconstructionConfig(**{**dict(device='cpu', threads=2, batch_frames=8, moon_stacking=False,
                                          frame_selection_mode='frame_count'), **kwargs})


def field_config(**kwargs):
    return config(**{**dict(geometry_mode='field', field_rate_rad_s=0., field_center_x=70.5, field_center_y=50.5,
                            equatorial_radius_px=24., reference_epoch_s=.12), **kwargs})


def need_cuda():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')


def test_brightness_centre_is_subpixel_and_ignores_sky_noise_and_moons():
    rng = np.random.default_rng(4)
    clean, _ = brightness_centre(disc(50.3, 60.7) + 300.)
    moon = np.zeros((H, W))
    moon[10:14, 110:114] = 3000.
    noisy, reason = brightness_centre(disc(50.3, 60.7) + moon + 300. + rng.normal(0, 10, (H, W)))
    assert reason is None
    np.testing.assert_allclose(noisy, clean, atol=.03)
    assert clean[0] > 60.8  # Brightness, not the limb: this disc is brighter to the right.
    moved, _ = brightness_centre(disc(52.55, 58.45))
    np.testing.assert_allclose(np.subtract(moved, clean), (-2.25, 2.25), atol=.05)  # The drawn limb is whole pixels.
    colour, _ = brightness_centre(np.stack([disc(50.3, 60.7)] * 3, -1))
    np.testing.assert_allclose(colour, clean, atol=1e-3)


def test_missing_pixels_count_as_sky():
    image = disc(50., 60.) + 500.
    expected, _ = brightness_centre(image)
    valid = np.ones((H, W), bool)
    valid[:, :15] = valid[:12] = False
    found, _ = brightness_centre(np.where(valid, image, 0.), valid)
    np.testing.assert_allclose(found, expected, atol=.01)
    assert brightness_centre(image, np.zeros((H, W), bool)) == (None, NO_TARGET)


@pytest.mark.parametrize('position', [(24., 32.), (23.5, 31.5), (22.3, 33.8)])
@pytest.mark.parametrize('cfg', [config(frame_preselection=False), config(
    frame_preselection=False, geometry_mode='field', field_rate_rad_s=0., field_center_x=32.5, field_center_y=24.5,
    equatorial_radius_px=14.)], ids=['none', 'field'])
def test_bayer_frames_that_never_move_are_measured_where_their_light_is(position, cfg):
    y, x = np.indices((48, 64))
    light = 1 / (1 + np.exp(np.hypot(x - position[1], y - position[0]) - 14))
    frame = (100 + light * 2000).astype('u2')
    result = stack_source(ArraySource(np.repeat(frame[None], 4, 0), color_mode='RGGB', bit_depth=16,
                                      timestamps=np.arange(4.)), cfg)
    detail = result.provenance['centring']
    np.testing.assert_allclose(detail['offset_px'], (position[1] - 31.5, position[0] - 23.5), atol=.05)
    assert np.abs(detail['residual_px']).max() < .05


def test_clipped_and_absent_targets_are_not_centred():
    assert brightness_centre(disc(50., 10.)) == (None, CLIPPED)
    assert brightness_centre(np.full((H, W), 20.) * (1 + 1e-15 * np.indices((H, W))[0])) == (None, NO_TARGET)
    centring = Centring()
    assert centring.place(disc(50., 10.), (1.5, -2.)) == (1.5, -2.) and centring.offset == (0., 0.)
    assert 'frame edge' in centring.warning((H, W)) and not centring.report()['centred']


def test_offset_is_the_output_grids_place_on_the_uncentred_grid():
    image = disc(50., 70.)
    centre, _ = brightness_centre(image)
    centring = Centring()
    pull = centring.place(image, (.5, -.25))
    np.testing.assert_allclose(pull, (centre[0] - (W - 1) / 2, centre[1] - (H - 1) / 2))
    np.testing.assert_allclose(centring.offset, (pull[0] - .5, pull[1] + .25))
    again = Centring()
    again.restore(centring.state())
    assert again.offset == centring.offset and valid_state(centring.state())
    good = centring.state()
    for bad in ({}, {**good, 'offset': [1.]}, {**good, 'step': [float('nan'), 0.]}, {**good, 'reason': 1}, [0., 0.]):
        assert not valid_state(bad)


def test_pilot_stack_moves_the_grid_by_what_the_template_missed():
    template, pilot = disc(50., 70.), disc(54.3, 63.9)  # As the stack's light lands on the template's grid.
    centring = Centring()
    centring.place(template, (.5, -.25))
    placed = centring.offset
    assert centring.registration_offset == placed and centring.pulled((1., 2.)) == (1., 2.)
    centre, _ = stack_centre(pilot, np.ones((H, W)))
    centring.settle(pilot, np.ones((H, W)))
    step = centre[0] - (W - 1) / 2, centre[1] - (H - 1) / 2
    np.testing.assert_allclose(centring.offset, np.add(placed, step))
    np.testing.assert_allclose(centring.registration_offset, placed)
    np.testing.assert_allclose(centring.pulled((1., 2.)), np.add((1., 2.), step))
    fields = np.zeros((2, 3, 4))
    np.testing.assert_allclose(centring.pulled(fields)[1], np.full((3, 4), step[1]))
    # A recorded reference frame lies on the uncentred grid: its shifts move by the whole offset.
    recorded = Centring()
    recorded.settle(pilot, np.ones((H, W)))
    assert recorded.registration_offset == (0., 0.) and recorded.step == recorded.offset != (0., 0.)
    # A pilot without a measurable centre leaves a placed template's grid alone.
    kept = Centring()
    kept.place(template)
    kept.settle(np.zeros((H, W)), np.ones((H, W)))
    assert kept.offset != (0., 0.) and kept.report()['centred']


@pytest.mark.parametrize('name', ['global', 'alignment points', 'field'])
def test_dispersed_colours_are_centred_together(tmp_path, name):
    """Green alone is off the colour image's centre when the atmosphere disperses the colours unevenly."""
    planet = disc(50., 66.)
    red, green, blue = ndshift(planet, (1.8, 0)), planet, ndshift(planet, (-.4, .3))
    rng = np.random.default_rng(6)
    frames = []
    for d in rng.normal(0, 2., (24, 2)):
        r, g, b = (ndshift(plane, d, order=1) for plane in (red, green, blue))
        frame = g.copy()
        frame[::2, ::2], frame[1::2, 1::2] = r[::2, ::2], b[1::2, 1::2]
        frames.append(frame + 100 + rng.normal(0, 10, frame.shape))
    path = write_ser(tmp_path / 'colour.ser', np.clip(frames, 0, 65535).astype('u2'), color_id=8,
                     timestamps=(np.arange(24) * 100000 + 638000000000000000).astype('<i8'))
    result = stack(path, STACKS[name])
    assert np.abs(off_centre(result)).max() < .02
    green_centre, _ = brightness_centre(result.image[..., 1])
    assert abs(green_centre[1] - (H - 1) / 2) > .2


STACKS = {
    'global': config(),
    'global without screening': config(frame_preselection=False),
    'alignment points': config(local_alignment=True, ap_size=32),
    'field': field_config(),
    'field alignment points': field_config(local_alignment=True, ap_size=32),
    'turning field': field_config(field_rate_rad_s=.3),
    'surface': field_config(geometry_mode='surface', field_rate_rad_s=0., surface_rate_rad_s=.05,
                            sub_obs_lat_rad=0., flattening=0.),
}


def stack(path, cfg, **kwargs):
    with SERSource(path) as source:
        if cfg.frame_preselection:
            preprocess_source(source, cfg)
        return stack_source(source, cfg, **kwargs)


@pytest.mark.parametrize('device', ['cpu', 'gpu'])
@pytest.mark.parametrize('kind', ['mono', 'RGGB'])
@pytest.mark.parametrize('name', list(STACKS))
def test_every_stack_is_centred_whatever_its_reference_frame(tmp_path, name, kind, device):
    if device == 'gpu':
        need_cuda()
    cfg = replace(STACKS[name], device=device)
    path = capture(tmp_path, kind=kind)
    results = [stack(path, replace(cfg, reference_index=index)) for index in (3, 11)]
    for result in results:
        assert result.backend == ('cuda' if device == 'gpu' else 'cpu')
        assert np.abs(off_centre(result)).max() < .02
        detail = result.provenance['centring']
        assert detail['centred'] and np.abs(detail['residual_px']).max() < .02
        assert detail['offset_px'][0] > 3 and detail['offset_px'][1] < -1
        assert not any('centring' in warning for warning in result.warnings)
    assert np.abs(off_centre(results[0]) - off_centre(results[1])).max() < .02


@pytest.mark.parametrize('name', ['global', 'alignment points'])
def test_separate_captures_of_one_target_agree(tmp_path, name):
    found = []
    for k, position in enumerate(((50., 70.), (56.4, 61.7))):
        folder = tmp_path / str(k)
        folder.mkdir()
        found.append(off_centre(stack(capture(folder, position=position, seed=k), STACKS[name])))
    assert np.abs(found[0] - found[1]).max() < .02


def test_centring_adds_no_resampling():
    # An odd frame whose target lies a whole number of pixels from the centre: the pixels move unchanged.
    yy, xx = np.indices((61, 71))
    frame = 100. + 500 * np.exp(-((yy - 25) ** 2 + (xx - 42) ** 2) / 60.)
    result = stack_source(ArraySource(np.repeat(frame[None], 5, 0), bit_depth=32), config(frame_preselection=False))
    np.testing.assert_allclose(result.provenance['centring']['offset_px'], (7., -5.), atol=1e-3)
    np.testing.assert_allclose(result.image[8:-8, 8:-8], np.roll(frame, (5, -7), (0, 1))[8:-8, 8:-8], rtol=2e-4)
    # The strips the capture does not cover stay uncovered.
    assert not result.validity[:4].any() and not result.validity[:, -6:].any()


@pytest.mark.parametrize('name', ['global', 'alignment points', 'field', 'field alignment points'])
def test_shift_limit_is_measured_from_the_reference_frame(tmp_path, name):
    # Centring moves this target 20 px, beyond the limit on each frame's own movement.
    path = capture(tmp_path, position=(50., 84.), jitter=1.)
    cfg = replace(STACKS[name], max_shift_px=8.)
    if cfg.geometry_mode == 'field':
        cfg = replace(cfg, field_center_x=84.5)
    with SERSource(path) as source:
        screened = int(preprocess_source(source, cfg).accepted.sum())
    result = stack(path, cfg)
    assert result.n_used == screened >= 18
    assert result.provenance['centring']['offset_px'][0] > 18
    assert np.abs(off_centre(result)).max() < .1
    assert any(w.startswith('centring_moved_far') and 'px at the left' in w for w in result.warnings)


@pytest.mark.parametrize('name', list(STACKS))
def test_resumed_stack_keeps_its_grid(tmp_path, name):
    cfg, checkpoint = STACKS[name], tmp_path / 'state.npz'
    path = capture(tmp_path)
    whole = stack(path, cfg)
    stops = []
    partial = stack(path, cfg, state_checkpoint=checkpoint, should_cancel=lambda: bool(stops),
                    on_event=lambda result, info: stops.append(1) if result.stage == 'baseline' else None)
    assert partial.incomplete and 0 < partial.n_used < 24
    resumed = stack(path, cfg, resume_from=checkpoint)
    assert resumed.provenance['resumed_from_frame'] > 0
    assert resumed.provenance['centring'] == whole.provenance['centring']
    np.testing.assert_array_equal(resumed.image, whole.image)
    np.testing.assert_array_equal(resumed.coverage, whole.coverage)


@pytest.mark.parametrize('name', ['global', 'alignment points', 'field', 'field alignment points'])
def test_cancelling_while_measuring_stacks_nothing(tmp_path, name):
    checkpoint, polls = tmp_path / 'state.npz', []
    path = capture(tmp_path)

    def cancel():
        import inspect
        polls.append(any(frame.function == 'pilot_stack' for frame in inspect.stack()))
        return any(polls)
    partial = stack(path, replace(STACKS[name], moon_stacking=True), state_checkpoint=checkpoint, should_cancel=cancel)
    assert any(polls) and partial.incomplete and partial.n_used == 0
    assert not checkpoint.exists()


def test_surface_targets_are_left_alone():
    frames = np.repeat(disc(50., 70.)[None], 4, 0)
    result = stack_source(ArraySource(frames, bit_depth=32), config(frame_preselection=False, rotation_planet='moon'))
    detail = result.provenance['centring']
    assert not detail['centred'] and detail['offset_px'] == [0., 0.] and 'fills the frame' in detail['reason']
    np.testing.assert_allclose(result.image, frames[0], atol=1e-9)
    assert not any('centring' in warning for warning in result.warnings)


@pytest.mark.parametrize('name', ['global', 'alignment points', 'field', 'field alignment points'])
def test_turned_off_keeps_an_offset_target_in_place(tmp_path, name):
    checkpoint, path = tmp_path / 'state.npz', capture(tmp_path, position=(50., 84.), jitter=1.)
    on = STACKS[name]
    if on.geometry_mode == 'field':
        on = replace(on, field_center_x=84.5)
    off = replace(on, centre_target=False)
    assert ReconstructionConfig.from_dict(off.to_dict()) == off
    centred, kept = stack(path, on), stack(path, off)
    detail = kept.provenance['centring']
    assert not detail['centred'] and detail['offset_px'] == [0., 0.] and detail['reason'] == 'centring is turned off'
    assert not any('centring' in warning for warning in kept.warnings)
    np.testing.assert_allclose(off_centre(kept), centred.provenance['centring']['offset_px'], atol=.3)
    stops = []
    partial = stack(path, off, state_checkpoint=checkpoint, should_cancel=lambda: bool(stops),
                    on_event=lambda result, info: stops.append(1) if result.stage == 'baseline' else None)
    assert partial.incomplete and 0 < partial.n_used < kept.n_used
    with pytest.raises(ValueError, match='identity/configuration mismatch'):
        stack(path, on, resume_from=checkpoint)
    np.testing.assert_array_equal(stack(path, off, resume_from=checkpoint).image, kept.image)
    with SERSource(path) as source:  # Checkpoints from before the option still resume.
        bound = resume.identity(source, on, None)
        assert 'centre_target' not in bound['config'] and 'centre_target' not in bound['capture']['config']


@pytest.mark.parametrize('points', [False, True])
def test_moons_move_with_the_planet(tmp_path, points):
    import test_moons
    cfg = test_moons.config(local_alignment=points, ap_size=32)
    with SERSource(test_moons.capture(tmp_path)) as source:
        preprocess_source(source, cfg)
        on = stack_source(source, cfg)
        off = stack_source(source, replace(cfg, moon_stacking=False))
    ox, oy = on.provenance['centring']['offset_px']
    assert ox < -80 and np.abs(off_centre(on)).max() < .1
    bright = (test_moons.BRIGHT[0] - oy, test_moons.BRIGHT[1] - ox)
    found = min(on.provenance['moons']['moons'], key=lambda m: abs(m['output_position_px'][0] - bright[0]))
    assert np.hypot(*np.subtract(found['output_position_px'], bright)) < 3.
    assert test_moons.moon_gain(on.image, off.image, *bright) > 1.6
