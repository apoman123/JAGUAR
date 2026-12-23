"""Tests for jaguar.training.stage_c_j1 (plan P6.4; proposal §7 Stage C).

Two tiers (INTERFACES §0.3): pure logic (step-weight schemes, config
resolution/overrides, anchor planning, synthetic tracker/feasibility
proxies, numpy batch assembly, batch stream) runs locally WITHOUT torch;
full ``stage_c_run`` smoke tests are torch-gated via
``pytest.importorskip("torch")``.

All synthetic data here is MOCK — pipeline check only, not research
results. No 【目標】-style threshold is asserted as achieved; loss values
are only checked for finiteness/shape.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pytest

from jaguar.config import Config, load_config
from jaguar.training.common import MOCK_LABEL, apply_overrides
from jaguar.training.stage_c_j1 import (
    CHUNK_H,
    ENV_DIM,
    FEAS_DIM,
    PROPRIO_DIM,
    SUBTASK_DIM,
    TRACKER_STATE_DIM,
    AnchorRecord,
    StageCJ1Trainer,
    assemble_stage_c_batch,
    group_samples_by_trajectory,
    plan_anchors,
    resolve_stage_c_params,
    resolve_step_weights,
    stage_c_run,
    strip_frame_images,
    subtask_embedding,
    synthetic_env_summary,
    synthetic_feasibility_targets,
    synthetic_tracker_state,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# -- fixtures: tiny synthetic trajectory caches (torch-free) --------------------


def _fake_frame(i: int, T_lang: str = "pick up the cup") -> dict:
    """Deterministic MOCK frame dict (LocoManDataset-sample compatible)."""
    rng = np.random.default_rng([7, i])
    return {
        "image": rng.integers(0, 256, size=(3, 8, 8), dtype=np.uint8),
        "proprio": {
            "joints_pos": rng.normal(0.0, 0.1, 29).astype(np.float32),
            "joints_vel": rng.normal(0.0, 0.05, 29).astype(np.float32),
            "base_pose": rng.normal(0.0, 0.1, 6).astype(np.float32),
            "com": (np.array([0.0, 0.0, 0.75]) + rng.normal(0.0, 0.03, 3)).astype(np.float32),
        },
        "action": rng.normal(0.0, 1.0, (CHUNK_H, 78)).astype(np.float32),
        "language": T_lang,
        "task_id": "lb_01",
        "scene_id": "scene_00",
        "trajectory_id": "synth_lb_01_t00",
        "subgoal_annotations": None,
    }


def _fake_cache(traj_id: str, T: int = 12, P: int = 4, d: int = 8) -> dict:
    """Fake trajectory cache: latents (T,P,d) + frames (T dicts)."""
    rng = np.random.default_rng([11, zlib.crc32(traj_id.encode("utf-8")) % 1000])
    z = rng.normal(0.0, 1.0, (T, P, d)).astype(np.float32)
    frames = [
        {**_fake_frame(i), "trajectory_id": traj_id} for i in range(T)
    ]
    return {"traj_id": traj_id, "z": z, "frames": frames}


# -- pure: step weights (§5.2) ---------------------------------------------------


def test_resolve_step_weights_uniform():
    w = resolve_step_weights(4, "uniform")
    assert w.shape == (4,)
    assert np.allclose(w, 1.0)
    # equal 别名
    assert np.allclose(resolve_step_weights(4, "equal"), w)


def test_resolve_step_weights_geometric():
    w = resolve_step_weights(5, "geometric", gamma=0.5)
    assert w.shape == (5,)
    assert np.isclose(w.mean(), 1.0)  # mean-1 normalization
    # 递减：近步权重 > 远步权重
    assert np.all(np.diff(w) < 0)
    # 比例 = gamma（归一化不改变比值）
    ratios = w[:-1] / w[1:]
    assert np.allclose(ratios, 1.0 / 0.5)
    # gamma=1 → uniform
    assert np.allclose(resolve_step_weights(3, "geometric", gamma=1.0), 1.0)


def test_resolve_step_weights_errors():
    with pytest.raises(ValueError):
        resolve_step_weights(0)
    with pytest.raises(ValueError):
        resolve_step_weights(4, "quadratic")
    with pytest.raises(ValueError):
        resolve_step_weights(4, "geometric", gamma=0.0)
    with pytest.raises(ValueError):
        resolve_step_weights(4, "geometric", gamma=1.5)


# -- pure: config resolution ------------------------------------------------------


def test_resolve_stage_c_params_defaults():
    p = resolve_stage_c_params(Config({}))
    # INTERFACES §3 / §2 defaults
    assert p.pred_hidden == 512 and p.pred_depth == 6 and p.pred_heads == 8
    assert p.pred_M == 4 and p.context_window == 3 and p.horizon == 8
    assert p.pred_adaln is True and p.pred_rope is True
    assert p.flow_hidden == 512 and p.flow_depth == 6 and p.flow_heads == 8
    assert p.beta_s == 0.999
    assert p.feas_state_dim == TRACKER_STATE_DIM == 64
    assert p.feas_hidden == 128 and p.feas_out_dim == FEAS_DIM == 3
    assert p.sigma_floor == -5.0
    assert p.proprio_future_weight == 0.5
    assert p.pred_weight_scheme == "geometric"
    assert p.energy_lam == p.energy_mu == p.energy_nu == 1.0
    assert p.energy_dist == "l1"
    assert p.resolution == 384 and p.image_h == 376 and p.image_w == 672


def test_resolve_stage_c_params_mock_forces_synthetic():
    p = resolve_stage_c_params(Config({}), mock=True)
    assert p.mock is True
    assert p.synthetic is True  # mock → synthetic 强制
    assert p.encoder_mock is True


def test_resolve_stage_c_params_validation():
    with pytest.raises(ValueError):
        resolve_stage_c_params(Config({"models": {"predictor": {"horizon": 0}}}))
    with pytest.raises(ValueError):
        resolve_stage_c_params(Config({"losses": {"pred_weight_k": "bogus"}}))
    with pytest.raises(ValueError):
        resolve_stage_c_params(Config({"losses": {"gaussian_sigma_floor": -5.0,
                                                  "proprio_future_weight": -1.0}}))
    with pytest.raises(ValueError):
        resolve_stage_c_params(Config({"representation": {"resolution": 8}}))


def test_stage_c_yaml_contract_keys():
    """configs/stage_c.yaml keys must parse to the contract values."""
    cfg = load_config(REPO_ROOT / "configs" / "base.yaml",
                      REPO_ROOT / "configs" / "stage_c.yaml")
    p = resolve_stage_c_params(cfg)
    assert p.pred_weight_scheme == "geometric"  # losses.pred_weight_k
    assert p.sigma_floor == -5.0                # losses.gaussian_sigma_floor
    assert p.proprio_future_weight == 0.5       # losses.proprio_future_weight
    assert p.horizon == 8                       # models.predictor.horizon
    assert p.synthetic is True and p.encoder_mock is True  # data/representation


def test_apply_overrides_delegation():
    cfg = Config({"training": {"epochs": 100}})
    out = apply_overrides(cfg, {"training.epochs": 2, "epochs": 3})
    # dotted key 生效；bare alias 亦生效（后者覆盖前者，dict 序）
    assert out.get("training.epochs") == 3
    # 原 config 不被 mutate
    assert cfg.get("training.epochs") == 100
    with pytest.raises(ValueError):
        apply_overrides(cfg, {"not_a_key": 1})


# -- pure: anchor planning ---------------------------------------------------------


def test_plan_anchors_buckets():
    # T=12, W=3, K=8 → k=min(8, 12-3, 16)=8；t ∈ [2, 12-8-1=3] → t=2,3
    buckets = plan_anchors({"a": 12}, context_window=3, horizon=8)
    assert set(buckets) == {8}
    assert [r.t for r in buckets[8]] == [2, 3]
    assert all(r.k == 8 and r.traj_id == "a" for r in buckets[8])


def test_plan_anchors_short_horizon():
    # T=6, W=3, K=8 → k=min(8, 6-3, 16)=3；t ∈ [2, 6-3-1=2] → t=2
    buckets = plan_anchors({"a": 6}, context_window=3, horizon=8)
    assert set(buckets) == {3}
    assert [r.t for r in buckets[3]] == [2]


def test_plan_anchors_too_short():
    # T <= W → 无 anchor
    assert plan_anchors({"a": 3}, context_window=3, horizon=8) == {}
    assert plan_anchors({"a": 2}, context_window=3, horizon=8) == {}


def test_plan_anchors_multi_traj_mixed_k():
    buckets = plan_anchors({"a": 12, "b": 6}, context_window=3, horizon=8)
    assert set(buckets) == {8, 3}
    assert len(buckets[8]) == 2 and len(buckets[3]) == 1


def test_group_samples_by_trajectory():
    class _Ds:
        def __len__(self):
            return 4

        def __getitem__(self, i):
            return {"trajectory_id": f"t{i % 2}", "image": None}

    grouped = group_samples_by_trajectory(_Ds())
    assert grouped == {"t0": [0, 2], "t1": [1, 3]}


def test_strip_frame_images():
    s = _fake_frame(0)
    out = strip_frame_images(s)
    assert "image" not in out
    assert "proprio" in out and "action" in out
    assert "image" in s  # 原 dict 不变


# -- pure: synthetic J0 proxies (Risk R2) ------------------------------------------


def test_synthetic_tracker_state_layout():
    f = _fake_frame(0)
    st = synthetic_tracker_state(f)
    assert st.shape == (TRACKER_STATE_DIM,)
    assert st.dtype == np.float32
    assert np.allclose(st[0:3], f["proprio"]["com"])
    assert np.allclose(st[3:9], f["proprio"]["base_pose"])
    assert np.allclose(st[9:38], f["proprio"]["joints_pos"])
    assert np.allclose(st[38:], 0.0)  # padding


def test_synthetic_feasibility_targets():
    f = _fake_frame(0)
    tgt = synthetic_feasibility_targets(f)
    assert tgt.shape == (FEAS_DIM,)
    assert np.all(tgt >= 0.0) and np.all(tgt <= 1.0)  # clipped reports
    # CoM 远离中心 → margin 下降
    f2 = _fake_frame(0)
    f2["proprio"] = {**f2["proprio"], "com": np.array([0.5, 0.0, 0.75], dtype=np.float32)}
    assert synthetic_feasibility_targets(f2)[0] < tgt[0]


def test_synthetic_env_summary():
    f = _fake_frame(0)
    env = synthetic_env_summary(f)
    assert env.shape == (ENV_DIM,)
    assert np.isclose(env[0], f["proprio"]["com"][2])
    assert np.allclose(env[3:9], f["proprio"]["base_pose"])


def test_subtask_embedding_deterministic():
    e1 = subtask_embedding("pick up the cup")
    e2 = subtask_embedding("pick up the cup")
    e3 = subtask_embedding("place the block")
    assert e1.shape == (SUBTASK_DIM,)
    assert np.isclose(np.linalg.norm(e1), 1.0)  # unit norm
    assert np.array_equal(e1, e2)  # 决定论（sha256-seeded）
    assert not np.array_equal(e1, e3)


# -- pure: numpy batch assembly ------------------------------------------------------


def test_assemble_shapes_and_alignment():
    caches = {"a": _fake_cache("a", T=12, P=4, d=8)}
    recs = [AnchorRecord(traj_id="a", t=2, k=8), AnchorRecord(traj_id="a", t=3, k=8)]
    batch = assemble_stage_c_batch(recs, caches, context_window=3, chunk_len=CHUNK_H)
    B, k, W, P, d, A = 2, 8, 3, 4, 8, 78
    assert batch["z_ctx"].shape == (B, W, P, d)
    assert batch["actions"].shape == (B, k, A)
    assert batch["targets_z"].shape == (B, k, P, d)
    assert batch["com"].shape == (B, k, 3)
    assert batch["com_targets"].shape == (B, k, 3)
    assert batch["base_vel_targets"].shape == (B, k, 3)
    assert batch["tracker_states"].shape == (B * k, TRACKER_STATE_DIM)
    assert batch["feas_targets"].shape == (B * k, FEAS_DIM)
    assert batch["cond_z_t"].shape == (B, P, d)
    assert batch["cond_goal"].shape == (B, P, d)
    assert batch["cond_subtask"].shape == (B, SUBTASK_DIM)
    assert batch["cond_env"].shape == (B, ENV_DIM)
    assert batch["a1"].shape == (B, CHUNK_H, A)
    assert all(v.dtype == np.float32 for v in batch.values())

    z = caches["a"]["z"]
    frames = caches["a"]["frames"]
    # context = frames t-W+1..t（最旧→最新）
    assert np.array_equal(batch["z_ctx"][0], z[0:3])
    # actions = 锚点 chunk 的第 0..k-1 列（transition-aligned）
    chunk_t = frames[2]["action"]
    assert np.array_equal(batch["actions"][0], chunk_t[:k])
    # targets = futures t+1..t+k
    assert np.array_equal(batch["targets_z"][0], z[3 : 3 + k])
    # com_targets = CoM at frames t+1..t+k
    assert np.allclose(
        batch["com_targets"][0, :, :],
        np.stack([frames[s]["proprio"]["com"] for s in range(3, 3 + k)]),
    )
    # base_vel_targets = base position 有限差分
    bp = np.stack([frames[s]["proprio"]["base_pose"][:3] for s in range(2, 2 + k + 1)])
    assert np.allclose(batch["base_vel_targets"][0], np.diff(bp, axis=0))
    # cond_goal = chunk-end proxy min(t+16, T-1) = min(18, 11) = 11
    assert np.array_equal(batch["cond_goal"][0], z[11])
    # cond_subtask = 决定论 embedding
    assert np.array_equal(batch["cond_subtask"][0], subtask_embedding(frames[2]["language"]))
    # tracker/feas 逐帧展开（B*k, ·），顺序 = anchor-major, step-minor
    assert np.allclose(batch["tracker_states"][0], synthetic_tracker_state(frames[2]))
    assert np.allclose(batch["feas_targets"][k - 1 + 1], synthetic_feasibility_targets(frames[3]))


def test_assemble_errors():
    caches = {"a": _fake_cache("a", T=12)}
    with pytest.raises(ValueError):
        assemble_stage_c_batch([], caches, context_window=3)
    with pytest.raises(ValueError):  # mixed k
        assemble_stage_c_batch(
            [AnchorRecord("a", 2, 8), AnchorRecord("a", 2, 4)], caches, context_window=3
        )
    with pytest.raises(ValueError):  # unknown traj
        assemble_stage_c_batch([AnchorRecord("zz", 2, 8)], caches, context_window=3)
    with pytest.raises(ValueError):  # out of range
        assemble_stage_c_batch([AnchorRecord("a", 10, 8)], caches, context_window=3)


# -- pure: batch stream ----------------------------------------------------------------


def test_anchor_batch_stream_determinism():
    from jaguar.training.stage_c_j1 import _AnchorBatchStream

    buckets = {8: [AnchorRecord("a", t, 8) for t in range(4)]}
    calls = []

    def assemble(recs):
        calls.append([r.t for r in recs])
        return {"n": len(recs)}

    s1 = _AnchorBatchStream(buckets, batch_size=2, assemble_fn=assemble, seed=0)
    assert len(s1) == 2  # 4 anchors / bs 2
    epoch0 = list(s1)
    epoch1 = list(s1)  # 第二次迭代 → epoch=1 → 不同洗牌
    assert len(epoch0) == 2 and len(epoch1) == 2
    # 同 seed 同 epoch → 同順序（s2 的第一個 epoch = calls[4:6]）
    s2 = _AnchorBatchStream(buckets, batch_size=2, assemble_fn=assemble, seed=0)
    list(s2)
    assert calls[0] == calls[4] and calls[1] == calls[5]
    # 每 epoch 覆蓋全部 anchor
    assert sorted(calls[0] + calls[1]) == [0, 1, 2, 3]


# -- torch-gated: full stage_c_run smoke ----------------------------------------------


def _stage_c_cfg(tmp_path, **over):
    cfg_dict = {
        "training": {"output_dir": str(tmp_path), "epochs": 1, "batch_size": 2,
                     "lr": 1e-3, "seed": 0},
        "data": {"synthetic": True, "max_samples": 12},
        "representation": {"mock": True, "resolution": 32},
        "models": {
            "predictor": {"hidden": 32, "depth": 1, "heads": 2, "M": 2,
                          "context_window": 3, "horizon": 4},
            "flow_policy": {"hidden": 32, "depth": 1, "heads": 2},
            "feasibility": {"state_dim": 64, "hidden": 32, "out_dim": 3},
        },
        "losses": {"pred_weight_k": "geometric", "gaussian_sigma_floor": -5.0,
                   "proprio_future_weight": 0.5},
    }
    cfg = Config(cfg_dict)
    for key, value in over.items():
        cfg.set(key, value)
    return cfg


def test_stage_c_run_smoke(tmp_path):
    pytest.importorskip("torch")
    summary = stage_c_run(_stage_c_cfg(tmp_path), mock=True)
    assert summary["stage"] == "c"
    assert summary["mock"] is True
    assert summary["label"] == MOCK_LABEL
    assert summary["encoder_mock"] is True
    assert summary["data_source"].startswith("synthetic")
    # §4.13 契约字段：losses / checkpoint / metrics 路径
    assert len(summary["losses"]) == 1  # epochs=1
    assert np.isfinite(summary["losses"][0])
    assert Path(summary["checkpoint_path"]).is_file()
    assert Path(summary["metrics_path"]).is_file()
    assert Path(summary["report_path"]).is_file()
    assert Path(summary["checkpoint_best_path"]).is_file()
    report = json.loads(Path(summary["report_path"]).read_text())
    assert report["label"] == MOCK_LABEL
    # 五项损失 + total 均在 final_losses（有限值）
    fl = summary["final_losses"]
    assert set(fl) >= {"pred", "gauss", "proprio", "fm", "feas", "total"}
    assert all(np.isfinite(v) for v in fl.values())
    # anchor 规划：12 samples / 36 tasks... synthetic max_samples=12 → 1 traj × 9 windows
    # T=9, W=3, K=4 → k=min(4, 6, 16)=4 → t ∈ [2, 4] → 3 anchors
    assert summary["n_anchors"] >= 1
    assert summary["n_batches_per_epoch"] >= 1
    # 参数量：四个模块皆 > 0
    assert all(v > 0 for v in summary["n_params"].values())
    assert set(summary["n_params"]) == {
        "predictor", "flow_policy", "feasibility_head", "proprio_encoder",
    }
    # energy 权重带出（config-only，planner 用）
    assert summary["energy_weights"]["dist"] == "l1"


def test_stage_c_run_overrides_epochs(tmp_path):
    pytest.importorskip("torch")
    summary = stage_c_run(_stage_c_cfg(tmp_path), mock=True, epochs=2)
    assert len(summary["losses"]) == 2  # bare alias override 生效
    assert all(np.isfinite(x) for x in summary["losses"])


def test_stage_c_run_uniform_weights(tmp_path):
    pytest.importorskip("torch")
    summary = stage_c_run(
        _stage_c_cfg(tmp_path), mock=True,
        **{"losses.pred_weight_k": "uniform"},
    )
    assert np.isfinite(summary["losses"][0])


def test_stage_c_run_binary_hand(tmp_path):
    pytest.importorskip("torch")
    summary = stage_c_run(
        _stage_c_cfg(tmp_path), mock=True,
        **{"data.locoman_binary_hand": True},
    )
    # 66-dim 动作空间（§4.1 binary-hand switch）
    assert np.isfinite(summary["losses"][0])
    assert summary["params"]["locoman_binary_hand"] is True


def test_stage_c_run_no_anchors_raises(tmp_path):
    """轨迹太短（T <= W）→ 提前 ValueError（torch-free 校验在 build 内）。"""
    pytest.importorskip("torch")
    cfg = _stage_c_cfg(tmp_path)
    cfg.set("data.max_samples", 2)  # < context_window+1 → 无 anchor
    with pytest.raises(ValueError, match="anchor"):
        stage_c_run(cfg, mock=True)


def test_stage_c_trainer_build_without_train(tmp_path):
    """build() 单独可行：模型/容器/anchor 就绪，train() 前状态检查。"""
    pytest.importorskip("torch")
    import torch

    cfg = _stage_c_cfg(tmp_path)
    params = resolve_stage_c_params(cfg, mock=True)
    trainer = StageCJ1Trainer(cfg, params)
    trainer.build()
    assert trainer.container is not None
    assert set(trainer.models) == {
        "predictor", "flow_policy", "feasibility_head", "proprio_encoder",
    }
    n_params = sum(len(list(m.parameters())) for m in trainer.models.values())
    assert n_params > 0
    # container 收纳全部子模块（BaseTrainer 优化单一 model）
    assert len(list(trainer.container.parameters())) == n_params
    # cond_dim 钉死为 canonical 总宽（2*384+256+256+64=1344，resolution=32 时
    # patch_dim 仍为 384 — MockVJEPA 的 d 不随 resolution 变）。
    # W4：宽度记录在 config（FlowPolicyHead 以 config.cond_dim + 运行期观察
    # 总宽校验钉死；INTERFACES §6.3）。
    flow = trainer.models["flow_policy"]
    assert flow.config.cond_dim == 2 * 384 + SUBTASK_DIM + PROPRIO_DIM + ENV_DIM
    assert not torch.cuda.is_available() or trainer.device.type in ("cpu", "cuda")