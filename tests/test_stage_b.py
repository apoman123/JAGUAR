"""Tests for jaguar.training.stage_b_latent_actions (plan P6.3; proposal §7 Stage B).

Two tiers (INTERFACES §0.3): pure logic (frame-pair indexing, numpy
collation, codebook init, config parsing, report assembly) runs locally
WITHOUT torch; full ``stage_b_run`` smoke tests are torch-gated via
``pytest.importorskip("torch")``.

Synthetic clips are MOCK — MOCK — pipeline check only, not research
results (see :class:`jaguar.data.human_video.HumanVideoDataset`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from jaguar.config import Config, load_config
from jaguar.training.common import MOCK_LABEL, apply_overrides
from jaguar.training.stage_b_latent_actions import (
    SONIC_TOKEN_DIM,
    assemble_stage_b_report,
    collate_clips,
    frame_pair_indices,
    init_codebook,
    read_stage_b_config,
    stage_b_run,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _fake_clip(i: int, T: int = 3, H: int = 8, W: int = 8) -> dict:
    """Deterministic MOCK clip dict (HumanVideoDataset-compatible)."""
    rng = np.random.default_rng([123, i])
    return {
        "frames": rng.integers(0, 256, size=(T, 3, H, W), dtype=np.uint8),
        "video_id": f"synth_clip_{i:04d}",
        "timestamps": np.arange(T, dtype=np.float64) * 2 / 30.0,
    }


# -- pure: pair indexing / collation / codebook ----------------------------------


def test_frame_pair_indices():
    assert frame_pair_indices(8, 2) == [(0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7)]
    assert frame_pair_indices(4, 1) == [(0, 1), (1, 2), (2, 3)]
    assert frame_pair_indices(3, 5) == []  # clip 太短 → 無配對
    assert frame_pair_indices(3, 3) == []
    with pytest.raises(ValueError):
        frame_pair_indices(8, 0)


def test_collate_clips_shapes():
    samples = [_fake_clip(0), _fake_clip(1)]
    batch = collate_clips(samples)
    assert batch["frames"].shape == (2, 3, 3, 8, 8)
    assert batch["frames"].dtype == np.uint8
    assert batch["video_ids"] == ["synth_clip_0000", "synth_clip_0001"]
    assert batch["timestamps"].shape == (2, 3)
    # 内容一致（stack 对应）
    assert np.array_equal(batch["frames"][1], samples[1]["frames"])


def test_collate_clips_errors():
    with pytest.raises(ValueError):
        collate_clips([])
    with pytest.raises(ValueError):
        collate_clips([_fake_clip(0, T=3), _fake_clip(1, T=4)])


def test_init_codebook():
    deltas = np.arange(20, dtype=np.float64).reshape(5, 4)
    cb = init_codebook(deltas, codebook_size=8, seed=0)
    assert cb.shape == (8, 4)
    # 每列都是某个观测 delta 的复制（n < K → 有放回采样）
    rows = {tuple(row) for row in cb}
    assert rows <= {tuple(row) for row in deltas}
    # 决定论
    assert np.array_equal(cb, init_codebook(deltas, codebook_size=8, seed=0))
    assert not np.array_equal(cb, init_codebook(deltas, codebook_size=8, seed=1))
    with pytest.raises(ValueError):
        init_codebook(deltas, codebook_size=0)
    with pytest.raises(ValueError):
        init_codebook(deltas.ravel(), codebook_size=4)


# -- pure: config -----------------------------------------------------------------


def test_read_stage_b_config_defaults():
    sb = read_stage_b_config(Config({}))
    assert sb.codebook_size == 512  # configs/stage_b.yaml 契约值
    assert sb.horizon_k == 2
    assert sb.align_sonic is True
    assert sb.sonic_dim == SONIC_TOKEN_DIM == 64
    assert sb.T == 8 and sb.num_samples == 64


def test_read_stage_b_config_continuous_and_overrides():
    cfg = Config({"latent_actions": {"codebook_size": None, "horizon_k": 3,
                                     "align_sonic": False}})
    sb = read_stage_b_config(cfg)
    assert sb.codebook_size is None  # null → 连续 delta 投影
    assert sb.horizon_k == 3
    assert sb.align_sonic is False
    cfg2 = Config({})
    sb2 = read_stage_b_config(apply_overrides(cfg2, {"latent_actions.codebook_size": 16}))
    assert sb2.codebook_size == 16
    with pytest.raises(ValueError):
        read_stage_b_config(Config({"latent_actions": {"codebook_size": 0}}))


def test_stage_b_yaml_contract_keys():
    """configs/stage_b.yaml keys must parse to the contract values."""
    cfg = load_config(REPO_ROOT / "configs" / "base.yaml",
                      REPO_ROOT / "configs" / "stage_b.yaml")
    sb = read_stage_b_config(cfg)
    assert sb.codebook_size == 512
    assert sb.horizon_k == 2
    assert sb.align_sonic is True
    assert sb.frame_stride == 2  # data.frame_stride from stage_b.yaml


# -- pure: report ------------------------------------------------------------------


def test_assemble_stage_b_report():
    report = assemble_stage_b_report(
        mode="vq", codebook_size=512, horizon_k=2, align_sonic=True,
        sonic_status="mock supervision (MOCK targets)",
        seed=0, mock=True, encoder_mock=True, synthetic=True,
        losses=[0.5, 0.4], checkpoint_path="/tmp/x.pt", metrics_path="/tmp/m.jsonl",
    )
    assert report["stage"] == "b"
    assert report["mode"] == "vq"
    assert report["label"] == MOCK_LABEL
    assert "[目標]" in report["sonic_weight_status"]
    assert report["losses"] == [0.5, 0.4]
    json.dumps(report)
    report2 = assemble_stage_b_report(
        mode="continuous", codebook_size=None, horizon_k=2, align_sonic=False,
        sonic_status="disabled", seed=0, mock=False, encoder_mock=False,
        synthetic=False, losses=[0.1],
    )
    assert "label" not in report2
    assert report2["data_source"].startswith("real")


# -- torch-gated: full stage_b_run smoke -------------------------------------------


def _stage_b_cfg(tmp_path, **sb_overrides):
    cfg_dict = {
        "training": {"output_dir": str(tmp_path), "epochs": 1, "batch_size": 2,
                     "lr": 1e-3, "seed": 0},
        "data": {"synthetic": True, "frame_stride": 2},
        "representation": {"mock": True, "resolution": 384},
        "latent_actions": {"codebook_size": 16, "horizon_k": 2, "align_sonic": True},
        "stage_b": {"num_samples": 4, "T": 4, "image_height": 32,
                    "image_width": 32, "head_hidden": 32},
    }
    cfg_dict["stage_b"].update(sb_overrides)
    return Config(cfg_dict)


def test_stage_b_run_vq_smoke(tmp_path):
    pytest.importorskip("torch")
    summary = stage_b_run(_stage_b_cfg(tmp_path), mock=True)
    assert summary["stage"] == "b"
    assert summary["mode"] == "vq"
    assert summary["mock"] is True
    assert summary["label"] == MOCK_LABEL
    assert summary["encoder_mock"] is True
    assert len(summary["losses"]) == 1  # epochs=1
    assert np.isfinite(summary["losses"][0])
    # §4.13 契约字段：losses / checkpoint / metrics 路径
    assert Path(summary["checkpoint_path"]).is_file()
    assert Path(summary["metrics_path"]).is_file()
    assert Path(summary["report_path"]).is_file()
    report = json.loads(Path(summary["report_path"]).read_text())
    assert report["label"] == MOCK_LABEL
    assert report["mode"] == "vq" and report["codebook_size"] == 16
    # SONIC 对齐：mock 监督路径被行使
    sonic = summary["sonic_alignment"]
    assert sonic["enabled"] is True
    assert "mock supervision" in sonic["status"]
    assert sonic["sonic_dim"] == 64


def test_stage_b_run_continuous_mode(tmp_path):
    pytest.importorskip("torch")
    summary = stage_b_run(
        _stage_b_cfg(tmp_path), mock=True,
        **{"latent_actions.codebook_size": None},
    )
    assert summary["mode"] == "continuous"
    assert summary["codebook_size"] is None
    assert np.isfinite(summary["losses"][0])
    report = json.loads(Path(summary["report_path"]).read_text())
    assert report["mode"] == "continuous"


def test_stage_b_run_sonic_disabled(tmp_path):
    pytest.importorskip("torch")
    summary = stage_b_run(
        _stage_b_cfg(tmp_path), mock=True,
        **{"latent_actions.align_sonic": False},
    )
    sonic = summary["sonic_alignment"]
    assert sonic["enabled"] is False
    assert "disabled" in sonic["status"]
    assert sonic["sonic_dim"] is None


def test_stage_b_run_no_sonic_supervision_status(tmp_path):
    """align_sonic=true 但无 paired actions → 状态诚实回报 skipped（server TODO）。"""
    pytest.importorskip("torch")
    summary = stage_b_run(
        _stage_b_cfg(tmp_path), mock=False,
        **{"data.synthetic": True, "representation.mock": True,
           "stage_b.mock_sonic_supervision": False},
    )
    assert "skipped" in summary["sonic_alignment"]["status"]
    assert "server TODO" in summary["sonic_alignment"]["status"]


def test_stage_b_horizon_k_must_be_lt_T(tmp_path):
    """horizon_k >= T → 无帧对 → 提前 ValueError（torch-free 校验路径）。"""
    cfg = _stage_b_cfg(tmp_path)
    cfg.set("latent_actions.horizon_k", 4)  # T=4 → 无配对
    with pytest.raises(ValueError):
        stage_b_run(cfg, mock=True)


def test_stage_b_real_mode_not_implemented(tmp_path):
    """real 模式：dataset 建构通过（合法 manifest），迭代时 NotImplementedError。"""
    pytest.importorskip("torch")
    root = tmp_path / "human_video"
    (root / "meta").mkdir(parents=True)
    manifest = [{
        "video_id": "v0", "path": "videos/v0.mp4", "fps": 30.0,
        "start_frame": 0, "n_frames": 8,
    }]
    (root / "meta" / "manifest.json").write_text(json.dumps(manifest))
    cfg = _stage_b_cfg(tmp_path)
    cfg.set("data.synthetic", False)
    cfg.set("data.root", str(root))
    cfg.set("stage_b.num_samples", 1)
    with pytest.raises(NotImplementedError):
        stage_b_run(cfg, mock=False)