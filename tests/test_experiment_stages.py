import json
import time
import numpy as np
import pytest

from tools.experiment_stages import StageStore


@pytest.mark.parametrize('key', ['input', 'physics', 'sampling', 'calibration', 'solver', 'protocol'])
def test_changed_dependencies_rejected(tmp_path, key):
    identity = {k: 'old' for k in ('input', 'physics', 'sampling', 'calibration', 'solver', 'protocol')}
    StageStore(tmp_path, identity)
    with pytest.raises(ValueError, match='identity mismatch'):
        StageStore(tmp_path, {**identity, key: 'new'})


def test_failure_budget_corruption_and_orphan_payload(tmp_path):
    store = StageStore(tmp_path, {'id': 1})
    def fail():
        raise RuntimeError('solver failed')
    with pytest.raises(RuntimeError):
        store.run('failed', fail)
    assert len(list(tmp_path.glob('failed.failure-*.json'))) == 1
    (tmp_path/'ok.npz').write_bytes(b'uncommitted orphan')
    store.run('ok', lambda: (np.ones((2, 2)), {'converged': False, 'n_iter': 1}))
    record = json.loads((tmp_path/'ok.json').read_text())
    assert record['solver_converged'] is False
    store.deadline = time.monotonic()-1
    store.run('ok', fail)  # completed work can be read after deadline
    with pytest.raises(TimeoutError):
        store.run('new', fail)
    (tmp_path/'ok.npz').write_bytes(b'broken')
    with pytest.raises(ValueError, match='corrupt stage'):
        store.run('ok', fail)
