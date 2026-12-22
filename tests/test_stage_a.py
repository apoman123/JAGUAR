"""Tests for jaguar.training.stage_a_encoder (plan P6.2; proposal §7 Stage A).

Two tiers (INTERFACES §0.3): pure-numpy logic (synthetic domains,
separability statistics, probe/AUC helpers, config parsing, report
assembly) runs locally WITHOUT torch; full ``stage_a_run`` smoke tests are
torch-gated via ``pytest.importorskip("torch")``.

Synthetic domains are MOCK placeholders — MOCK — pipeline check only, not
research results.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from jaguar.config import Config
from jaguar.training.common import MOCK_LABEL
from jaguar.training.stage_a_encoder import (
    DOMAIN_NATURAL,
    DOMAIN_ROBOT,
    assemble_stage_a_report,
    feature_separability_np,
    generate_synthetic_domains,
    load_domain_images,
    nearest_centroid_accuracy_loo,
    rank_auc_np,
    read_stage_a_config,
    stage_a_run,
)

# -- pure: synthetic domains ----------------------------------------------------


def test_synthetic_domains_shapes_and_dtypes():
    domains = generate_synthetic_domains(n_per_domain=5, image_h=16, image_w=24, seed=0)
    assert set(domains) == {DOMAIN_ROBOT, DOMAIN_NATURAL}
    for name, arr in domains.items():
        assert arr.shape == (5, 3, 16, 24), name
        assert arr.dtype == np.uint8, name


def test_synthetic_domains_deterministic_and_order_independent():
    a = generate_synthetic_domains(n_per_domain=4, image_h=12, image_w=12, seed=7)
    b = generate_synthetic_domains(n_per_domain=4, image_h=12, image_w=12, seed=7)
    for name in (DOMAIN_ROBOT, DOMAIN_NATURAL):
        assert np.array_equal(a[name], b[name])
    # different seed → different content
    c = generate_synthetic_domains(n_per_domain=4, image_h=12, image_w=12, seed=8)
    assert not np.array_equal(a[DOMAIN_ROBOT], c[DOMAIN_ROBOT])


def test_synthetic_domains_have_distinct_statistics():
    """Robot placeholder: channels correlated (grayish); natural: decorrelated."""
    domains = generate_synthetic_domains(n_per_domain=8, image_h=32, image_w=32, seed=0)
    robot = domains[DOMAIN_ROBOT].astype(np.float64)
    natural = domains[DOMAIN_NATURAL].astype(np.float64)

    def channel_corr(x):
        c0, c1 = x[:, 0].ravel(), x[:, 1].ravel()
        return float(np.corrcoef(c0, c1)[0, 1])

    assert channel_corr(robot) > 0.8  # 灰階 PLACEHOLDER → 通道相關
    assert abs(channel_corr(natural)) < 0.5  # 全 range 噪声 → 去相關
    # robot 域對比度（std）顯著低於 natural 域
    assert robot.std() < 0.5 * natural.std()


def test_synthetic_domains_invalid_args():
    with pytest.raises(ValueError):
        generate_synthetic_domains(n_per_domain=0)
    with pytest.raises(ValueError):
        generate_synthetic_domains(image_h=0)


def test_load_domain_images_is_server_todo():
    with pytest.raises(NotImplementedError):
        load_domain_images("/nonexistent-root")


# -- pure: separability / AUC ----------------------------------------------------


def test_rank_auc_known_answers():
    """§2 convention: separable=1.0, reversed=0.0, tie=0.5."""
    assert rank_auc_np([2.0, 3.0], [1.0, 0.5]) == 1.0
    assert rank_auc_np([1.0], [2.0]) == 0.0
    assert rank_auc_np([1.0], [1.0]) == 0.5
    with pytest.raises(ValueError):
        rank_auc_np([], [1.0])


def test_nearest_centroid_loo_separable_and_chance():
    rng = np.random.default_rng(0)
    sep_z = np.concatenate([rng.normal(0.0, 0.2, (20, 8)), rng.normal(4.0, 0.2, (20, 8))])
    sep_y = np.concatenate([np.zeros(20), np.ones(20)])
    assert nearest_centroid_accuracy_loo(sep_z, sep_y) == 1.0
    same_z = rng.normal(0.0, 1.0, (40, 8))
    acc = nearest_centroid_accuracy_loo(same_z, sep_y)
    assert 0.2 <= acc <= 0.8  # 同分佈 → ≈ chance
    with pytest.raises(ValueError):
        nearest_centroid_accuracy_loo(same_z, np.zeros(40))  # 非二元标签


def test_feature_separability_same_distribution():
    rng = np.random.default_rng(1)
    za = rng.normal(0.0, 1.0, (40, 8))
    zb = rng.normal(0.0, 1.0, (40, 8))
    sep = feature_separability_np(za, zb, seed=0)
    assert 0.6 < sep["gap_ratio"] < 1.6  # 同分佈 → ratio ≈ 1
    assert 0.25 <= sep["centroid_accuracy_loo"] <= 0.75
    assert sep["n_robot"] == 40 and sep["n_natural"] == 40 and sep["feature_dim"] == 8


def test_feature_separability_separated_domains():
    rng = np.random.default_rng(2)
    za = rng.normal(0.0, 0.3, (40, 8))
    zb = rng.normal(5.0, 0.3, (40, 8))  # 远离的群聚
    sep = feature_separability_np(za, zb, seed=0)
    assert sep["gap_ratio"] > 1.3
    assert sep["centroid_accuracy_loo"] > 0.9


def test_feature_separability_pools_patch_axis():
    """(n, P, d) input must equal its patch-mean pooled (n, d) input."""
    rng = np.random.default_rng(3)
    means_r = rng.normal(0.0, 1.0, (12, 6))
    means_n = rng.normal(0.5, 1.0, (12, 6))
    P = 5
    z3_r = np.repeat(means_r[:, None, :], P, axis=1)
    z3_n = np.repeat(means_n[:, None, :], P, axis=1)
    sep3 = feature_separability_np(z3_r, z3_n, seed=0)
    sep2 = feature_separability_np(means_r, means_n, seed=0)
    assert sep3["gap_ratio"] == pytest.approx(sep2["gap_ratio"], abs=1e-12)
    assert sep3["centroid_accuracy_loo"] == sep2["centroid_accuracy_loo"]


def test_feature_separability_empty_raises():
    with pytest.raises(ValueError):
        feature_separability_np(np.zeros((1, 4)), np.zeros((5, 4)))


# -- pure: config + report -------------------------------------------------------


def test_read_stage_a_config_defaults_and_overrides():
    sa = read_stage_a_config(Config({}))
    assert sa.n_per_domain == 32
    assert sa.image_h == 64 and sa.image_w == 64
    assert sa.probe_hidden == 0  # linear probe default
    assert sa.train_adapter is False
    assert sa.adapter_rank == 8
    cfg = Config({"stage_a": {"n_per_domain": 8, "train_adapter": True}})
    sa2 = read_stage_a_config(cfg)
    assert sa2.n_per_domain == 8 and sa2.train_adapter is True
    with pytest.raises(ValueError):
        read_stage_a_config(Config({"stage_a": {"n_per_domain": 1}}))
    with pytest.raises(ValueError):
        read_stage_a_config(Config({"stage_a": {"probe_val_frac": 1.5}}))


def test_assemble_stage_a_report_honest_labels():
    report = assemble_stage_a_report(
        seed=0,
        mock=True,
        encoder_mock=True,
        synthetic=True,
        separability={"gap_ratio": 1.0},
        probe={"val_accuracy": 0.5},
        n_robot=8,
        n_natural=8,
    )
    assert report["stage"] == "a"
    assert report["mock"] is True
    assert report["label"] == MOCK_LABEL
    # 【目標】門檻必須標記為未校準，且不得給出 pass/fail 結論
    assert "pending pilot calibration" in report["status"]
    for thr in report["thresholds"].values():
        assert "[目標]" in thr["status"]
    assert report["data_source"].startswith("synthetic")
    # JSON-safe
    json.dumps(report)
    # 非 mock 跑不带 MOCK label
    report2 = assemble_stage_a_report(
        seed=0, mock=False, encoder_mock=False, synthetic=False,
        separability={"gap_ratio": 1.0}, probe={"val_accuracy": 0.5},
    )
    assert "label" not in report2


# -- torch-gated: full stage_a_run smoke -----------------------------------------


def _stage_a_cfg(tmp_path, **stage_a_overrides):
    cfg_dict = {
        "training": {"output_dir": str(tmp_path), "epochs": 1, "seed": 0},
        "data": {"synthetic": True},
        "representation": {"mock": True, "resolution": 384},
        "stage_a": {
            "n_per_domain": 6,
            "image_h": 32,
            "image_w": 32,
            "probe_epochs": 3,
            "probe_hidden": 0,
        },
    }
    cfg_dict["stage_a"].update(stage_a_overrides)
    return Config(cfg_dict)


def test_stage_a_run_mock_smoke(tmp_path):
    pytest.importorskip("torch")
    summary = stage_a_run(_stage_a_cfg(tmp_path), mock=True)
    assert summary["stage"] == "a"
    assert summary["mock"] is True
    assert summary["label"] == MOCK_LABEL
    assert summary["encoder_mock"] is True
    # probe 指标在合理范围
    probe = summary["probe"]
    assert 0.0 <= probe["val_accuracy"] <= 1.0
    assert probe["n_train"] + probe["n_val"] == 12
    assert len(probe["train_loss_history"]) == 3
    # separability 指标存在且为正
    sep = summary["separability"]
    assert sep["gap_ratio"] > 0 and sep["feature_dim"] == 384
    assert sep["n_robot"] == 6 and sep["n_natural"] == 6
    # losses / metrics / report 路径（§4.13 契约字段）
    assert isinstance(summary["losses"], list) and summary["losses"]
    assert Path(summary["metrics_path"]).is_file()
    report_path = Path(summary["report_path"])
    assert report_path.is_file()
    report = json.loads(report_path.read_text())
    assert report["label"] == MOCK_LABEL
    assert "probe" in report and "separability" in report
    # adapter 默认关闭 → 无 checkpoint
    assert summary["adapter"] is None
    assert summary["checkpoint_path"] is None


def test_stage_a_run_overrides_applied(tmp_path):
    pytest.importorskip("torch")
    summary = stage_a_run(
        _stage_a_cfg(tmp_path), mock=True, **{"stage_a.n_per_domain": 4}
    )
    assert summary["separability"]["n_robot"] == 4
    assert summary["probe"]["n_train"] + summary["probe"]["n_val"] == 8


def test_stage_a_run_adapter_path(tmp_path):
    pytest.importorskip("torch")
    summary = stage_a_run(
        _stage_a_cfg(tmp_path), mock=True,
        **{"stage_a.train_adapter": True, "stage_a.adapter_epochs": 2,
           "stage_a.adapter_rank": 4},
    )
    adapter = summary["adapter"]
    assert adapter is not None
    assert len(adapter["losses"]) == 2
    assert adapter["rank"] == 4
    assert "separability_before" in adapter and "separability_after" in adapter
    ckpt = Path(summary["checkpoint_path"])
    assert ckpt.is_file()
    assert ckpt.name == "adapter.pt"
    report = json.loads(Path(summary["report_path"]).read_text())
    assert "adapter" in report


def test_stage_a_run_backup_encoder_dinov3(tmp_path):
    pytest.importorskip("torch")
    summary = stage_a_run(
        _stage_a_cfg(tmp_path), mock=True,
        **{"representation.backup_encoder": "dinov3"},
    )
    backup = summary["backup_encoder"]
    assert backup is not None
    assert backup["encoder"] == "dinov3"
    assert backup["is_mock"] is True  # 本地无权重 → mock fallback（seed=1 区分）
    assert backup["separability"]["gap_ratio"] > 0
    assert 0.0 <= backup["probe"]["val_accuracy"] <= 1.0
    report = json.loads(Path(summary["report_path"]).read_text())
    assert "backup_encoder" in report


def test_stage_a_real_mode_is_server_todo(tmp_path):
    """data.synthetic=false → NotImplementedError（real 資料 = server TODO）。"""
    cfg = _stage_a_cfg(tmp_path)
    cfg.set("data.synthetic", False)
    with pytest.raises(NotImplementedError):
        stage_a_run(cfg, mock=False)