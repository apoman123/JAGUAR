"""Stage S GPU-utilization 优化回归：fast decode path + 并行 naming。

2026-12-25 使用者指示「優化一下code, gpu utilization很低」——stage_s .loop
重寫為 (1) dataset.anchor_frames_for_indices 快速解碼（one av.open per
episode，bit-identical——fixture test 在 test_locoman_dataset.py）、
(2) 2-worker decode prefetch 与 GPU encode 重疊、(3) 4-worker VLM naming
pool（關鍵幀 copy 防 frame-stack 引用駐留）。本檔測 stage_s 编排層：
fast path 走通＋naming 結果/誠實計數＋fallback 降級。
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
    """Duck-typed numpy encoder（torch-free 路徑）。"""

    is_mock = True

    def encode(self, images):
        n = images.shape[0]
        return np.random.default_rng(0).normal(size=(n, 4, 8)).astype(np.float32)


class _FastPathDataset:
    """Synthetic dataset + ``anchor_frames_for_indices``（fast-path 契約）。"""

    def __init__(self, inner) -> None:
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __getitem__(self, index):
        return self._inner[index]

    def __len__(self):
        return len(self._inner)

    def anchor_frames_for_indices(self, idxs):
        return np.stack([self._inner[i]["image"] for i in idxs])


class _BrokenPathDataset:
    """Fast-path 方法存在但 raise（synthetic real-mode 语义）→ stage_s 降級。"""

    def __init__(self, inner) -> None:
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __getitem__(self, index):
        return self._inner[index]

    def __len__(self):
        return len(self._inner)

    def anchor_frames_for_indices(self, idxs):
        raise NotImplementedError("real-mode only")


class _FakeNamer:
    """``name_segment`` fake：記錄呼叫；fail_all 时全部 raise。"""

    def __init__(self, fail_all: bool = False) -> None:
        self.calls: list = []
        self.fail_all = fail_all

    def name_segment(
        self, frames, *, instruction, trajectory_id, start, end, segment_index
    ):
        self.calls.append((trajectory_id, start, end))
        if self.fail_all:
            raise RuntimeError("endpoint down")
        return f"named:{trajectory_id}:{start}-{end}"


def _run(dataset, namer):
    from jaguar.data.stage_s import build_reference_bank_from_dataset

    return build_reference_bank_from_dataset(
        _fake_cfg(),
        encoder=_NumpyEncoder(),
        dataset=dataset,
        vlm_namer=namer,
        max_trajs=2,
        encode_chunk=4,
    )


def test_stage_s_fast_decode_and_parallel_naming():
    """Fast decode path + naming pool：結果正确＋named 計數誠實。"""
    namer = _FakeNamer()
    result = _run(_FastPathDataset(_small_dataset()), namer)
    assert result["vlm_naming"]["enabled"] is True
    assert result["vlm_naming"]["failed"] == 0
    assert result["vlm_naming"]["named"] == len(result["bank"])
    texts = {r.subtask_text for r in result["bank"].records}
    assert all(t.startswith("named:") for t in texts)
    assert len(namer.calls) == len(result["bank"])


def test_stage_s_naming_failure_counted():
    """Naming 全失敗 → 模板 fallback＋failed 計數（誠實紀律）。"""
    namer = _FakeNamer(fail_all=True)
    result = _run(_FastPathDataset(_small_dataset()), namer)
    assert result["vlm_naming"]["named"] == 0
    assert result["vlm_naming"]["failed"] == len(result["bank"])
    texts = {r.subtask_text for r in result["bank"].records}
    assert all(t.startswith("subtask") for t in texts)


def test_stage_s_fast_path_falls_back_on_not_implemented():
    """Fast path raise（synthetic 语义）→ per-sample 降級、結果不变。"""
    namer = _FakeNamer()
    result_broken = _run(_BrokenPathDataset(_small_dataset()), namer)
    result_plain = _run(_small_dataset(), namer)
    assert result_broken["n_segments"] == result_plain["n_segments"]
    assert result_broken["vlm_naming"]["enabled"] is True
    assert result_broken["vlm_naming"]["failed"] == 0
