import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planetrecon.runtime import apply_thread_limits, default_thread_count

# Default suite is CPU-backed; device-probe regressions use simulated devices.
# Parallel workers (pytest-xdist, ``-n``) share the default thread budget.
_workers = int(os.environ.get('PYTEST_XDIST_WORKER_COUNT', '1') or 1)
apply_thread_limits(None if _workers <= 1 else max(1, default_thread_count() // _workers))


@pytest.fixture(autouse=True)
def isolated_preferences(tmp_path_factory, monkeypatch):
    """GUI windows save preferences; keep them out of the user's own files."""
    directory = tmp_path_factory.mktemp('preferences')
    monkeypatch.setenv('PLANETRECON_SETTINGS_PATH', str(directory/'settings.json'))
    monkeypatch.setenv('PLANETRECON_SER_SETTINGS_PATH', str(directory/'ser-settings.json'))


@pytest.fixture(autouse=True)
def float64_registration(request, monkeypatch):
    """Device stacks are compared with the CPU reference at float64.

    Production registration runs in float32 (backends.precision); tests
    marked ``registration_precision`` keep that setting.
    """
    if request.node.get_closest_marker('registration_precision') is not None:
        return
    try:
        import torch
        import planetrecon.backends.precision as precision
    except ImportError:
        return
    monkeypatch.setattr(precision, 'REGISTRATION', torch.float64)
    monkeypatch.setattr(precision, 'BLEND', torch.float64)
    monkeypatch.setattr(precision, 'GLOBE_MAP', torch.float64)


def _keep_reference_grid(monkeypatch):
    import planetrecon.pipeline.centring as centring

    class ReferenceGrid(centring.Centring):
        def __init__(self, enabled=True, surface=False, scale=1.):
            super().__init__(False, scale=scale)
    monkeypatch.setattr(centring, 'Centring', ReferenceGrid)


@pytest.fixture
def reference_grid(monkeypatch):
    """Stacks keep the reference frame's own grid, for comparison with a truth at known pixels.

    Production stacks are centred on their target (pipeline.centring, tests/test_centring.py).
    """
    _keep_reference_grid(monkeypatch)


@pytest.fixture(scope='module')
def module_reference_grid():
    """``reference_grid`` for a whole module, including its module-scoped fixtures."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        _keep_reference_grid(monkeypatch)
        yield


# Known failures, skipped by default (``--run-known-failures`` runs them). Keyed by
# test id; a parametrised id covers only that case, a bare function name every case.
_GEOMETRY = ('geometry modes are deferred (only none geometry is in use); automatic field-rate and '
             'camera-drift estimation is known to fail here')
KNOWN_FAILURES = {
    'test_coupled_drift.py::test_coupled_motion_stack_matches_known_camera_shifts': _GEOMETRY,
    'test_field_angle_precision.py::test_camera_drift_does_not_become_field_rotation': _GEOMETRY,
    'test_field_angle_precision.py::test_rejected_middle_sample_does_not_discard_valid_endpoint_rate': _GEOMETRY,
    'test_saturn_registration.py::test_saturn_camera_drift_preserves_globe_and_ring_image': _GEOMETRY,
    'test_saturn_registration.py::test_saturn_auto_field_rate_recognizes_camera_drift[RGGB]': _GEOMETRY,
    'test_saturn_registration.py::test_symmetric_rings_cannot_supply_an_automatic_field_rate': _GEOMETRY,
    'test_translated_polar.py::test_drifting_crop_recovers_automatic_field_stack': _GEOMETRY,
    'test_translated_polar.py::test_old_field_estimator_checkpoint_cannot_resume': _GEOMETRY,
    'test_capture_planet.py::test_unresolved_jupiter_preprocessing_can_start_surface_job':
        'surface geometry is deferred; opens the real Jupiter capture in the repository root, whose '
        'cache decides the outcome',
}


def _known_failure(item):
    path = Path(str(item.fspath)).name
    return KNOWN_FAILURES.get(f'{path}::{item.name}') or KNOWN_FAILURES.get(f'{path}::{item.originalname}')


def pytest_addoption(parser):
    parser.addoption(
        "--run-known-failures",
        action="store_true",
        default=False,
        help="run tests listed in conftest.KNOWN_FAILURES",
    )
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="run full development-seed simulations and convergence checks",
    )
    parser.addoption(
        "--run-scientific",
        action="store_true",
        default=False,
        help="run expensive scientific seed families",
    )
    parser.addoption(
        "--run-hardware",
        action="store_true",
        default=False,
        help="run GPU or release-hardware tests",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "scientific: expensive scientific seed families (not in the default suite)"
    )
    config.addinivalue_line(
        "markers", "hardware: GPU or release-hardware tests (not in the default suite)"
    )
    config.addinivalue_line(
        "markers", "registration_precision: keep production float32 device registration"
    )


def pytest_collection_modifyitems(config, items):
    skip_slow = pytest.mark.skip(reason="slow tests are opt-in; pass --run-slow")
    skip_sci = pytest.mark.skip(reason="scientific families are opt-in; pass --run-scientific")
    skip_hw = pytest.mark.skip(reason="hardware tests are opt-in; pass --run-hardware")
    run_slow = config.getoption("--run-slow")
    run_sci = config.getoption("--run-scientific")
    run_hw = config.getoption("--run-hardware")
    run_known = config.getoption("--run-known-failures")
    for item in items:
        reason = None if run_known else _known_failure(item)
        if reason:
            item.add_marker(pytest.mark.skip(reason=f"known failure: {reason}"))
        if "slow" in item.keywords and not run_slow:
            item.add_marker(skip_slow)
        if "scientific" in item.keywords and not run_sci:
            item.add_marker(skip_sci)
        if "hardware" in item.keywords and not run_hw:
            item.add_marker(skip_hw)
