"""The packaging check runs in its own process, as the frozen build runs it."""
import json
import os
import subprocess
import sys

import pytest


def test_gui_smoke_stacks_resumes_and_saves(tmp_path):
    pytest.importorskip('PySide6')
    env = {**os.environ, 'QT_QPA_PLATFORM': 'offscreen',
           'PLANETRECON_SETTINGS_PATH': str(tmp_path / 'settings.json')}
    done = subprocess.run([sys.executable, '-m', 'planetrecon', 'gui-smoke', '--out', str(tmp_path / 'out')],
                          env=env, capture_output=True, text=True, timeout=60)
    report, = (tmp_path / 'out').glob('gui-*/smoke.json')
    outcome = json.loads(report.read_text())
    assert done.returncode == 0 and outcome['status'] == 'passed', outcome
    assert outcome['cancel_restart'] and outcome['checkpoint_resume'] and outcome['n_used'] == 4
    assert outcome['shape'] == [48, 64, 3] and outcome['invalid_samples'] == 0
    assert outcome['filled_colour_samples'] == 2*48*64
    assert (report.parent / 'result.tif').is_file() and (report.parent / 'window.png').is_file()
