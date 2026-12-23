"""Stage C real-data wiring tests (R6 integration, 2026-12-24).

Covers: proprio dims schema derivation (g1 → 43/7 vs canonical29 → 29/6)
and the VJEPAEncoder device helpers (``.to``/``.device``) used by the GPU
encode path for real-data pilots.
"""

from __future__ import annotations

import pytest


def test_proprio_dims_for_schema():
    """Schema → (num_joints, base_dim): g1 real = (43, 7); synthetic = (29, 6)."""
    pytest.importorskip("torch")  # stage_c module is torch-gated
    from jaguar.training.stage_c_j1 import StageCJ1Trainer

    assert StageCJ1Trainer.proprio_dims_for_schema("g1") == (43, 7)
    assert StageCJ1Trainer.proprio_dims_for_schema("canonical29") == (29, 6)


def test_vjepa_encoder_device_helpers():
    """VJEPAEncoder.to()/.device — GPU encode path plumbing (R6 pilot)."""
    pytest.importorskip("torch")
    from jaguar.representation import VJEPAEncoder

    enc = VJEPAEncoder(mock=True, resolution=32)
    assert enc.to("cpu") is enc
    assert enc.device.type == "cpu"


def test_group_samples_fast_path_avoids_decoding():
    """group_samples_by_trajectory must use trajectory_index_groups() when present."""
    pytest.importorskip("torch")
    from jaguar.training.stage_c_j1 import group_samples_by_trajectory

    class _Fake:
        def trajectory_index_groups(self):
            return {"a": [0, 1], "b": [2]}

        def __getitem__(self, i):
            raise AssertionError("fast path must not decode samples")

    assert group_samples_by_trajectory(_Fake()) == {"a": [0, 1], "b": [2]}
