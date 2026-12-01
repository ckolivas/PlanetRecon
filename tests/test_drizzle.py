"""Drizzle drops each sample once onto a finer output grid; registration stays in capture pixels."""
from dataclasses import replace

import numpy as np
import pytest

from planetrecon.io.ser import SERSource, write_ser
from planetrecon.io.source import ArraySource
from planetrecon.pipeline.baseline import stack_source
from planetrecon.pipeline.drizzle import OutputGrid
from planetrecon.pipeline.preprocess_cache import preprocess_source
from planetrecon.reconstruction import ReconstructionConfig
from test_centring import STACKS, need_cuda, stack

H, W = 90, 101
CENTRE = 43.3, 53.6


def scene(y, x):
    """A disc whose fine stripes the capture undersamples (0.62 cycles per capture pixel)."""
    u, v = x - CENTRE[1], y - CENTRE[0]
    edge = 1 / (1 + np.exp((np.hypot(u, v) - 26) / .8))
    broad = 2000 + 400 * np.cos(v / 2.5) + 250 * np.sin(u / 3. + v / 5.)
    return 100 + edge * (broad + 500 * np.cos(2 * np.pi * .62 * u))


def capture(tmp_path, kind='mono', n=180):
    rng = np.random.default_rng(5)
    yy, xx = np.indices((H, W), dtype=float)
    frames = [scene(yy - dy, xx - dx) for dy, dx in rng.uniform(-2, 2, (n, 2))]
    frames = np.clip(np.round(frames), 0, 65535).astype('u2')
    return write_ser(tmp_path / 'planet.ser', frames, color_id=8 if kind == 'RGGB' else 0,
                     timestamps=(np.arange(n) * 100000 + 638000000000000000).astype('<i8'))


def configured(name, **kwargs):
    cfg = replace(STACKS[name], **kwargs)
    return cfg if cfg.geometry_mode == 'none' else replace(cfg, field_center_x=CENTRE[1] + .5,
                                                           field_center_y=CENTRE[0] + .5, equatorial_radius_px=26.)


def test_option_is_validated_and_grids_share_their_centre():
    assert ReconstructionConfig().drizzle == 1.
    for k in range(10, 31):
        cfg = ReconstructionConfig(drizzle=k / 10 + 1e-9)  # As 0.1 steps add up.
        assert cfg.drizzle == k / 10 and ReconstructionConfig.from_dict(cfg.to_dict()) == cfg
        grid = OutputGrid((H, W), cfg.drizzle)
        assert grid.shape == (round(H * cfg.drizzle), round(W * cfg.drizzle))
        for axis, positions in enumerate((grid.rows, grid.cols)):
            assert np.isclose(positions.mean(), (grid.native[axis] - 1) / 2)
            np.testing.assert_allclose(grid.output(positions, axis), np.arange(grid.shape[axis]), atol=1e-9)
            np.testing.assert_allclose(grid.edges(positions + .5, axis) - .5, np.arange(grid.shape[axis]), atol=1e-9)
    for bad in (.9, 3.1, 1.25, np.nan, True, '2'):
        with pytest.raises(ValueError, match='drizzle'):
            ReconstructionConfig(drizzle=bad)
    with pytest.raises(ValueError, match='smaller drizzle'):
        OutputGrid((20000, 20000), 3.).check_memory(3, 32, ReconstructionConfig())


@pytest.mark.parametrize('scale', [1., 1.3, 2., 3.])
def test_every_pull_matches_exact_drop_overlaps(scale):
    """CPU, torch and Triton pulls equal the drops' analytic overlaps, for constant and varying fields."""
    rng = np.random.default_rng(1)
    grid = OutputGrid((12, 15), scale)
    raw, sy, sx = rng.uniform(0, 100, (12, 15)), .37, -1.21

    def overlap(position, size):
        d = np.abs(position[:, None] - np.arange(size)[None, :])
        # Drop and output pixel are each 1 / scale wide.
        return np.clip(1 / scale - d, 0, None) * scale
    wy, wx = overlap(grid.rows + sy, 12), overlap(grid.cols + sx, 15)
    signal, weight, *_ = grid.backproject(raw, (sx, sy), 'mono')
    np.testing.assert_allclose(signal, wy @ raw @ wx.T, atol=1e-10)
    np.testing.assert_allclose(weight, wy @ np.ones_like(raw) @ wx.T, atol=1e-12)
    ramp = sx + .02 * np.arange(15.)[None, :] + np.zeros((12, 1)), sy + .03 * np.arange(12.)[:, None] + np.zeros((1, 15))
    field = grid.field(ramp)
    inner = slice(3, -3)
    np.testing.assert_allclose(field[0][inner, inner], (sx + .02 * grid.cols)[None, inner].repeat(
        grid.shape[0] - 6, 0), atol=1e-12)
    need_cuda()
    import torch
    from planetrecon.backends import torch_ap, torch_accel
    backend = torch_accel.TorchBackend()
    device_field = grid.field(torch.as_tensor(np.stack(ramp), device='cuda:0'))
    colour = rng.uniform(0, 100, (12, 15, 3))
    for image, mode, labels in ((raw, 'mono', None), (raw, 'RGGB', [[0, 1], [1, 2]]), (colour, 'RGB', None)):
        expected = np.concatenate([np.atleast_3d(a) for a in grid.backproject(image, field, mode)[:2]], -1)
        single = backend.backproject(image, device_field, mode, grid)[:2]
        np.testing.assert_allclose(np.concatenate([np.atleast_3d(a) for a in single], -1), expected, atol=1e-9)
        images = torch.as_tensor(image, device='cuda:0')[None]
        np.testing.assert_allclose(backend.backproject_group(images, device_field[None], mode, grid)[0].cpu(),
                                   expected, atol=1e-9)
        kernels = torch_ap.fused_kernels()
        if kernels is not None:
            np.testing.assert_allclose(kernels.pull(images, device_field[None], labels, grid)[0].cpu(),
                                       expected, atol=1e-9)


@pytest.mark.parametrize('device', ['cpu', 'gpu'])
@pytest.mark.parametrize('kind', ['mono', 'RGGB'])
@pytest.mark.parametrize('name', ['global', 'alignment points', 'field', 'field alignment points', 'surface'])
def test_every_stack_is_enlarged_in_place(tmp_path, name, kind, device):
    if device == 'gpu':
        need_cuda()
    path = capture(tmp_path, kind)
    cfg = configured(name, device=device, drizzle=1.5, **({'surface_rate_rad_s': 1e-6} if name == 'surface' else {}))
    result = stack(path, cfg)
    grid = OutputGrid((H, W), 1.5)
    assert result.image.shape[:2] == result.coverage.shape[:2] == grid.shape
    assert result.backend == ('cuda' if device == 'gpu' else 'cpu')
    centring = result.provenance['centring']
    assert centring['centred'] and np.abs(centring['residual_px']).max() < .05
    assert result.provenance['drizzle']['output_shape'] == list(grid.shape)
    # Smoothed alike, past the stripes, it is the ordinary stack: the same brightness, scale and place.
    plain = stack(path, replace(cfg, drizzle=1.))
    py, px = grid.rows[:, None], grid.cols[None, :]
    from scipy.ndimage import gaussian_filter, map_coordinates
    green = lambda r: r.image[..., 1] if r.image.ndim == 3 else r.image
    smooth = gaussian_filter(green(result), 3.)
    expected = map_coordinates(gaussian_filter(green(plain), 2.), np.broadcast_arrays(py, px), order=3)
    roi = np.hypot(px - (W - 1) / 2, py - (H - 1) / 2) < 20
    assert np.sqrt(np.mean((smooth - expected)[roi] ** 2)) < 25
    assert result.validity[roi].all()


@pytest.mark.parametrize('name', ['alignment points', 'field alignment points'])
def test_sums_too_large_for_the_gpu_are_kept_on_the_host(tmp_path, name, monkeypatch):
    need_cuda()
    from planetrecon.pipeline import baseline
    path, cfg = capture(tmp_path, 'RGGB', n=90), configured(name, device='gpu', drizzle=1.5)
    device = stack(path, cfg)
    monkeypatch.setattr(baseline, '_device_sums_fit', lambda *a: {'fits': False, 'reason': 'test'})
    host = stack(path, cfg)
    assert host.backend == 'cuda' and host.n_used == device.n_used
    assert any(w.startswith('drizzle_on_cpu') for w in host.warnings) == (name != 'alignment points')
    np.testing.assert_allclose(host.coverage, device.coverage, rtol=1e-5, atol=1e-6 * device.coverage.max())
    np.testing.assert_allclose(host.image, device.image, atol=1e-3 * device.image.max())


def test_saturn_layers_follow_the_finer_grid(tmp_path):
    from test_best_reference import capture as saturn_capture
    path = saturn_capture(tmp_path)
    cfg = ReconstructionConfig(device='cpu', threads=2, batch_frames=2, geometry_mode='saturn', cadence_s=.1,
        reference_epoch_s=.75, field_rate_rad_s=0., surface_rate_rad_s=0., field_center_x=40.5, field_center_y=32.5,
        equatorial_radius_px=21., sub_obs_lat_rad=.4, ring_inner_radius_px=25., ring_outer_radius_px=30.,
        local_alignment=True, ap_size=32, drizzle=1.5)
    results = [stack(path, cfg)]
    with SERSource(path) as source:
        shape = OutputGrid(source.frame_shape(), 1.5).shape
    import torch
    if torch.cuda.is_available():
        results.append(stack(path, replace(cfg, device='gpu')))
        assert results[1].backend == 'cuda'
        np.testing.assert_allclose(results[1].coverage, results[0].coverage, rtol=1e-4,
                                   atol=1e-4 * results[0].coverage.max())
    for result in results:
        assert result.image.shape[:2] == result.layer_coverage['globe'].shape == shape
        assert result.layer_coverage['globe'].max() > 0 and result.layer_coverage['ring'].max() > 0


def test_drizzle_recovers_detail_beyond_the_captures_sampling():
    """0.62 cycles per capture pixel aliases in every frame, and only resolves on a finer grid."""
    rng = np.random.default_rng(8)
    yy, xx = np.indices((H, W), dtype=float)
    shifts = rng.uniform(-2, 2, (300, 2))
    frames = np.array([scene(yy - dy, xx - dx) for dy, dx in shifts])
    amplitude = {}
    for scale in (1., 2., 3.):
        grid = OutputGrid((H, W), scale)
        total, weight = 0., 0.
        for frame, (dy, dx) in zip(frames, shifts):
            add, wt, *_ = grid.backproject(frame, (dx, dy), 'mono')
            total, weight = total + add, weight + wt
        assert (weight > 0)[grid.shape[0] // 4:-grid.shape[0] // 4, grid.shape[1] // 4:-grid.shape[1] // 4].all()
        image = total / np.maximum(weight, 1e-12)
        y, x = np.meshgrid(grid.rows, grid.cols, indexing='ij')
        roi = np.hypot(x - CENTRE[1], y - CENTRE[0]) < 18
        phase = np.exp(-2j * np.pi * .62 * (x - CENTRE[1]))[roi]
        truth = scene(y, x)[roi]
        amplitude[scale] = abs(np.mean((image[roi] - image[roi].mean()) * phase)) / abs(
            np.mean((truth - truth.mean()) * phase))
    assert amplitude[3.] > .8 > amplitude[2.] > .5


@pytest.mark.parametrize('name', ['alignment points', 'field alignment points'])
def test_drizzled_stacks_resume_and_bind_their_scale(tmp_path, name):
    path, checkpoint = capture(tmp_path, 'RGGB', n=60), tmp_path / 'state.npz'
    cfg = configured(name, drizzle=1.4)
    whole, stops = stack(path, cfg), []
    partial = stack(path, cfg, state_checkpoint=checkpoint, should_cancel=lambda: bool(stops),
                    on_event=lambda result, info: stops.append(1) if result.stage == 'baseline' else None)
    assert partial.incomplete and 0 < partial.n_used < whole.n_used
    np.testing.assert_array_equal(stack(path, cfg, resume_from=checkpoint).image, whole.image)
    with pytest.raises(ValueError, match='identity/configuration mismatch'):
        stack(path, replace(cfg, drizzle=1.), resume_from=checkpoint)
    from planetrecon import resume
    with SERSource(path) as source:  # Checkpoints from before the option still resume at 1.0.
        assert 'drizzle' not in resume.identity(source, replace(cfg, drizzle=1.), None)['config']


def test_gaps_stay_missing_and_are_reported():
    frames = np.repeat(scene(*np.indices((H, W), dtype=float))[None], 5, 0)
    cfg = ReconstructionConfig(device='cpu', threads=2, frame_preselection=False, moon_stacking=False)
    still = stack_source(ArraySource(frames, bit_depth=32), replace(cfg, drizzle=3.))
    assert still.provenance['drizzle']['gap_pixels'] > .5 * still.validity.size
    assert any(w.startswith('drizzle_gaps') for w in still.warnings)
    assert not still.validity.all()
    gentle = stack_source(ArraySource(frames, bit_depth=32), replace(cfg, drizzle=1.5))
    assert gentle.provenance['drizzle']['gap_pixels'] == 0
    assert not any(w.startswith('drizzle_gaps') for w in gentle.warnings)


@pytest.mark.parametrize('kind', ['none', 'field'])
def test_moons_are_stacked_on_the_finer_grid(tmp_path, kind):
    import test_moons
    from planetrecon.gui.moon_markers import moon_positions
    cfg = test_moons.config(drizzle=1.5, centre_target=False)
    if kind == 'field':
        cfg = replace(cfg, geometry_mode='field', field_rate_rad_s=0., field_center_x=100., field_center_y=100.,
                      equatorial_radius_px=40.)
    with SERSource(test_moons.capture(tmp_path)) as source:
        preprocess_source(source, cfg)
        native = stack_source(source, replace(cfg, drizzle=1.))
        result = stack_source(source, cfg)
        shape = source.frame_shape()
    grid = OutputGrid(shape, 1.5)
    moons = result.provenance['moons']['moons']
    assert len(moons) == len(native.provenance['moons']['moons']) > 0
    for moon, plain in zip(moons, native.provenance['moons']['moons']):
        y, x = plain['output_position_px']
        np.testing.assert_allclose(moon['output_position_px'], (grid.output(y, 0), grid.output(x, 1)), atol=.01)
        # Widths are capture pixels. Finer drops blur less.
        assert .6 < moon['stacked_fwhm_px'] / plain['stacked_fwhm_px'] < 1.15
    (x, y, width), moon = moon_positions(result.provenance)[0], moons[0]
    assert (y - .5, x - .5) == tuple(moon['output_position_px'])
    assert width == pytest.approx(1.5 * moon['planet_registered_fwhm_px'])
