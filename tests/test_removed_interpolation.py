"""Rejected interpolation jobs must not silently become ordinary stacks."""
import pytest

from planetrecon.reconstruction import ReconstructionConfig


def test_saved_ordinary_job_retains_its_settings():
    expected = ReconstructionConfig(stack_percent=63, frame_selection_mode='quality_range')
    saved = {**expected.to_dict(), 'local_cfa_interpolation': False}
    assert ReconstructionConfig.from_dict(saved) == expected
    assert saved['local_cfa_interpolation'] is False
    assert 'local_cfa_interpolation' not in expected.to_dict()


def test_saved_interpolation_job_is_refused():
    saved = {**ReconstructionConfig().to_dict(), 'local_cfa_interpolation': True}
    with pytest.raises(ValueError, match='removed after artifact review'):
        ReconstructionConfig.from_dict(saved)
