"""Stage S 编排回归测试（W4/E2 — server mock smoke 抓出潜在 bug 后补）。

背景：run_stage_s --mock 曾在 server 上把 numpy batch 直接传进
``encoder.encode``（VJEPA wrapper 要求 torch tensor）——该函数此前 0 测试
覆盖。本档用「只收 torch tensor」的假 encoder 重现该契约（torch-gated），
另测 numpy duck-typed 路径与 save_stage_s_outputs 的 HF 目录 roundtrip。
"""

from __future__ import annotations

import numpy as np
import pytest


class _DictConfig:
    """Minimal dotted-get config stand-in (stage_s reads dotted keys)."""

    def __init__(self, values: dict) -> None:
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


def _fake_cfg() -> _DictConfig:
    return _DictConfig(
        {
            "segmentation.method": "cusum",
            "segmentation.min_seg": 2,
            "segmentation.threshold_scale": 4.0,
            "segmentation.slack_scale": 1.0,
            "segmentation.window": 4,
            "reference_bank.stratify": ["task_id"],
            "reference_bank.held_out_frac": 0.25,
            "reference_bank.seed": 0,
            "reference_bank.qc_n": 4,
        }
    )


def _small_dataset():
    """Tiny synthetic LocoMan dataset (16×24 images, 36 samples ≈ 4 trajs)."""
    from jaguar.data.locoman_dataset import LocoManDataset, LocoManTaskRegistry

    return LocoManDataset(
        root=None,
        registry=LocoManTaskRegistry(),
        synthetic=True,
        locoman_binary_hand=False,
        max_samples=36,
        image_height=16,
        image_width=24,
    )


class _NumpyEncoder:
    """Duck-typed numpy encoder（torch-free 路徑；接受 ndarray 或 tensor）。"""

    is_mock = True

    def encode(self, images):
        n = images.shape[0]
        return np.random.default_rng(0).normal(
            size=(n, 4, 8)
        ).astype(np.float32)


class _TorchOnlyEncoder:
    """只收 torch tensor 的 encoder——重現 VJEPA wrapper 契約。"""

    is_mock = True

    def encode(self, images):
        torch = pytest.importorskip("torch")
        assert isinstance(images, torch.Tensor), (
            f"stage_s 必須把影像轉成 torch tensor 再 encode，got {type(images)}"
        )
        return torch.randn(images.shape[0], 4, 8)


def test_build_reference_bank_numpy_encoder_path():
    """numpy 假 encoder＋無 torch 環境：编排跑通、輸出鍵齊全。"""
    from jaguar.data.stage_s import build_reference_bank_from_dataset

    result = build_reference_bank_from_dataset(
        _fake_cfg(),
        encoder=_NumpyEncoder(),
        dataset=_small_dataset(),
        max_trajs=2,
        encode_chunk=4,
    )
    assert set(result) >= {
        "bank", "train", "heldout", "qc",
        "n_trajectories", "n_segments", "encoder_mock",
    }
    assert result["n_trajectories"] == 2
    assert result["encoder_mock"] is True
    assert len(result["train"]) + len(result["heldout"]) == len(result["bank"])
    assert result["n_segments"] >= 2


def test_build_reference_bank_torch_tensor_contract():
    """torch-gated：stage_s 必須傳 tensor 給 encoder（server bug 回帰防止）。"""
    pytest.importorskip("torch")
    from jaguar.data.stage_s import build_reference_bank_from_dataset

    result = build_reference_bank_from_dataset(
        _fake_cfg(),
        encoder=_TorchOnlyEncoder(),
        dataset=_small_dataset(),
        max_trajs=2,
        encode_chunk=4,
    )
    assert result["n_trajectories"] == 2
    assert result["n_segments"] >= 2


def test_save_stage_s_outputs_roundtrip(tmp_path):
    """save→HF 目錄→reload：bank/分層/qc/summary 一致（R5/P10.6 契約）。"""
    from jaguar.data.reference_bank import ReferenceBank
    from jaguar.data.stage_s import build_reference_bank_from_dataset, save_stage_s_outputs

    result = build_reference_bank_from_dataset(
        _fake_cfg(),
        encoder=_NumpyEncoder(),
        dataset=_small_dataset(),
        max_trajs=2,
        encode_chunk=4,
    )
    paths = save_stage_s_outputs(result, tmp_path / "stage_s_out")
    assert (tmp_path / "stage_s_out" / "qc_sheet.json").exists()
    assert (tmp_path / "stage_s_out" / "stage_s_summary.json").exists()

    bank_reloaded = ReferenceBank.load(paths["reference_bank"])
    assert len(bank_reloaded) == len(result["bank"])
    train_reloaded = ReferenceBank.load(paths["reference_bank_train"])
    heldout_reloaded = ReferenceBank.load(paths["reference_bank_heldout"])
    assert len(train_reloaded) + len(heldout_reloaded) == len(bank_reloaded)
