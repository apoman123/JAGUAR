"""Tests for jaguar.eval.calibration (plan P11.5/R7; proposal §8.11).

Two tiers (INTERFACES §0.3):

- **torch-free** (runs in ``.venv``): summarize quantile correctness on
  hand-computed arrays, mock-path report structure (random-latent fakes,
  no models, no torch), and script-level ``--mock`` structural smoke.
- **torch-gated** (``pytest.importorskip("torch")``, runs in
  ``.venv-torch``): fake Stage-C bundle via :func:`jaguar.utils.save_checkpoint`
  of tiny models → :func:`load_j1_stack` rebuild + strict state-dict load;
  :func:`collect_signals` shapes/determinism on a tiny fake encoder.

Honesty (proposal §8.11): every proposed threshold is asserted to carry
``status == "proposed — pending review"`` and ``auto_locked is False`` —
nothing may be reported as locked/achieved. Mock outputs carry MOCK_LABEL.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jaguar.config import load_config
from jaguar.data.reference_bank import ReferenceBank, ReferenceRecord
from jaguar.eval.calibration import (
    FEAS_NAMES,
    GATE_PLACEHOLDERS,
    MOCK_LABEL,
    PROPOSED_STATUS,
    collect_signals,
    load_j1_stack,
    run_calibration,
    summarize,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# fixtures: tiny reference bank + signal dicts (torch-free)
# ---------------------------------------------------------------------------


def _tiny_bank(n: int = 6, p: int = 8, d: int = 4, seed: int = 0) -> ReferenceBank:
    """Deterministic MOCK bank of ``(n,)`` records with ``(p, d)`` latents."""
    rng = np.random.default_rng(seed)
    recs = [
        ReferenceRecord(
            trajectory_id=f"t{i:02d}",
            task_id="task",
            scene_id="scene",
            subtask_index=0,
            subtask_text=f"subtask {i}",
            start=0,
            end=1,
            z_context=np.zeros((p, d), dtype=np.float32),
            z_boundary=rng.normal(size=(p, d)).astype(np.float32),
        )
        for i in range(n)
    ]
    return ReferenceBank(recs)


def _fake_signals(n: int = 40, seed: int = 1) -> dict:
    """Deterministic fake signal dict with the collect_signals key layout."""
    rng = np.random.default_rng(seed)
    return {
        "energy": rng.uniform(0.5, 3.0, size=n).astype(np.float64),
        "feasibility": rng.uniform(0.0, 1.0, size=(n, 3)).astype(np.float64),
        "ensemble_var": rng.uniform(0.0, 0.05, size=n).astype(np.float64),
        "nn_dist": rng.uniform(0.1, 2.0, size=n).astype(np.float64),
        "nn_ref_idx": rng.integers(0, 6, size=n).astype(np.int64),
    }


def _base_cfg(**overrides) -> object:
    """Merged base config with optional dotted overrides applied."""
    cfg = load_config(str(REPO_ROOT / "configs/base.yaml"))
    for key, value in overrides.items():
        cfg.set(key, value)
    return cfg


# ---------------------------------------------------------------------------
# torch-free：summarize 分位数正确性（手算数组）
# ---------------------------------------------------------------------------


def test_summarize_quantiles_hand_computed():
    """p10/p50/p90/p95/p99 + mean/std/count match np.quantile on a known array."""
    arr = np.arange(1, 101, dtype=np.float64)  # 1..100
    signals = {"energy": arr}
    out = summarize(signals)
    entry = out["signals"]["energy"]
    assert entry["count"] == 100
    assert entry["mean"] == pytest.approx(50.5)
    assert entry["std"] == pytest.approx(arr.std())
    for name, q in (("p10", 0.10), ("p50", 0.50), ("p90", 0.90),
                    ("p95", 0.95), ("p99", 0.99)):
        assert entry["quantiles"][name] == pytest.approx(
            float(np.quantile(arr, q)), rel=1e-12
        )


def test_summarize_feasibility_per_column():
    """The (n, 3) feasibility array is summarized per §4.7 column name."""
    signals = _fake_signals(n=30)
    out = summarize(signals)
    feas = out["signals"]["feasibility"]
    assert set(feas.keys()) == set(FEAS_NAMES)
    raw = signals["feasibility"]
    for i, col in enumerate(FEAS_NAMES):
        assert feas[col]["count"] == 30
        assert feas[col]["mean"] == pytest.approx(float(raw[:, i].mean()))
    # nn_ref_idx is categorical → count only, no quantiles
    assert "quantiles" not in out["signals"]["nn_ref_idx"]
    assert out["signals"]["nn_ref_idx"]["count"] == 30


def test_summarize_proposals_marked_and_not_locked():
    """Every proposed threshold carries the honest status; nothing auto-locks."""
    out = summarize(_fake_signals())
    assert out["auto_locked"] is False
    assert out["proposed_status"] == PROPOSED_STATUS
    props = out["proposed_thresholds"]
    assert set(props) == {"tau_e", "tau_v", "tau_m", "tau_nn"}
    for gate, prop in props.items():
        assert prop["status"] == PROPOSED_STATUS, gate
        assert prop["auto_locked"] is False, gate
        assert prop["rationale"], gate
    # tau_e/tau_v candidates come from the p90/p95 band; tau_m from the
    # balance_margin LOW tail (gate escalates when margin < tau_m).
    energy = _fake_signals()["energy"]
    assert props["tau_e"]["candidates"]["p90"] == pytest.approx(
        float(np.quantile(energy, 0.90))
    )
    assert props["tau_e"]["candidates"]["p95"] == pytest.approx(
        float(np.quantile(energy, 0.95))
    )
    margin = _fake_signals()["feasibility"][:, 0]
    assert props["tau_m"]["candidates"]["p05"] == pytest.approx(
        float(np.quantile(margin, 0.05))
    )
    assert props["tau_m"]["candidates"]["p10"] == pytest.approx(
        float(np.quantile(margin, 0.10))
    )
    # placeholders exposed for human comparison（【目標】对照）
    assert props["tau_e"]["current_placeholder"] == GATE_PLACEHOLDERS["tau_e"]
    # JSON-safe
    json.dumps(out, default=str)


def test_summarize_empty_signals():
    """Empty signals degrade to count=0 entries without raising."""
    out = summarize({"energy": np.zeros(0), "feasibility": np.zeros((0, 3))})
    assert out["signals"]["energy"]["count"] == 0
    assert out["auto_locked"] is False


# ---------------------------------------------------------------------------
# torch-free：mock run_calibration 结构（无模型、无 torch）
# ---------------------------------------------------------------------------


def test_run_calibration_mock_structure(tmp_path):
    """Mock path produces the full report structure without torch/models."""
    cfg = _base_cfg()  # data.synthetic=false, representation.mock=false
    report = run_calibration(
        cfg,
        ckpt_path=None,
        bank_dir=None,  # mock synthesizes a small bank
        encoder=None,
        max_windows=12,
        seed=3,
        mock=True,
    )
    # 诚实标注（INTERFACES §0.5 / proposal §8.11）
    assert report["mock"] is True
    assert report["label"] == MOCK_LABEL
    assert report["auto_locked"] is False
    assert "pending review" in report["status"]
    assert report["n_windows"] == 12
    assert report["n_bank_refs"] == 24  # synthesized mock bank
    assert report["held_out_trajectories"] is None
    # signal stats present for every gate signal
    for key in ("energy", "feasibility", "ensemble_var", "nn_dist"):
        assert key in report["signals"], key
    props = report["proposed_thresholds"]
    for gate in ("tau_e", "tau_v", "tau_m", "tau_nn"):
        assert props[gate]["status"] == PROPOSED_STATUS
    # JSON-safe round trip
    text = json.dumps(report, ensure_ascii=False, default=str)
    assert json.loads(text)["report"] == "threshold_calibration_pilot"
    # deterministic for a fixed seed
    again = run_calibration(cfg, None, None, None, 12, seed=3, mock=True)
    assert again["signals"]["energy"]["mean"] == report["signals"]["energy"]["mean"]


def test_run_calibration_mock_uses_real_bank_dims(tmp_path):
    """When a bank dir exists the mock path uses its (P, d) dims."""
    bank = _tiny_bank(n=5, p=16, d=8, seed=7)
    bank_dir = tmp_path / "bank"
    bank.save(bank_dir, mock=True)
    report = run_calibration(
        _base_cfg(), None, str(bank_dir), None, max_windows=8, seed=0, mock=True
    )
    assert report["n_bank_refs"] == 5
    assert report["dims"] == {"P": 16, "d": 8}
    assert report["n_windows"] == 8


def test_run_calibration_mock_rejects_bad_max_windows():
    with pytest.raises(ValueError):
        run_calibration(_base_cfg(), None, None, None, 0, mock=True)


# ---------------------------------------------------------------------------
# script-level：--mock 结构 smoke（.venv 无 torch 可跑）
# ---------------------------------------------------------------------------


def test_run_calibration_script_mock(tmp_path):
    """``scripts/run_calibration.py --mock`` writes a structured report."""
    bank = _tiny_bank(n=4, p=16, d=8, seed=2)
    bank_dir = tmp_path / "bank"
    bank.save(bank_dir, mock=True)
    out = tmp_path / "calibration_report.json"
    proc = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts/run_calibration.py"),
            "--mock", "--max-windows", "6", "--bank", str(bank_dir),
            "--out", str(out),
        ],
        capture_output=True, text=True, timeout=300,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert out.exists()
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["mock"] is True
    assert report["label"] == MOCK_LABEL
    assert report["auto_locked"] is False
    assert report["n_bank_refs"] == 4
    assert "proposed" in proc.stdout.lower()
    assert "MOCK" in proc.stdout


# ---------------------------------------------------------------------------
# torch-gated：bundle rebuild + signal collection（.venv-torch，CPU）
# ---------------------------------------------------------------------------


def _tiny_stack_modules(p: int = 4, d: int = 6, action_dim: int = 66):
    """Build tiny J1 modules mirroring stage_c._build_models (g1 schema)."""
    import torch  # noqa: F401 — gate
    from torch import nn

    from jaguar.modeling.configuration_jaguar import (
        JaguarFeasibilityHeadConfig,
        JaguarFlowPolicyConfig,
        JaguarPredictorConfig,
        JaguarProprioEncoderConfig,
    )
    from jaguar.modeling.modeling_encoders import ProprioEncoder
    from jaguar.modeling.modeling_flow_policy import FlowPolicyHead
    from jaguar.modeling.modeling_heads import FeasibilityHead
    from jaguar.modeling.modeling_predictor import ActionConditionedPredictor

    predictor = ActionConditionedPredictor(JaguarPredictorConfig(
        patch_dim=d, num_patches=p, action_dim=action_dim,
        proprio_dim=256, feas_dim=3,
        hidden=16, depth=2, heads=2, M=2,
        context_window=2, horizon=3,
    ))
    flow_policy = FlowPolicyHead(JaguarFlowPolicyConfig(
        action_dim=action_dim, chunk=16,
        cond_dim=2 * d + 256 + 256 + 64,
        hidden=16, depth=1, heads=2,
    ))
    feasibility_head = FeasibilityHead(JaguarFeasibilityHeadConfig(
        state_dim=64, hidden=16, out_dim=3,
    ))
    # g1 schema：43 joints / 7 base / 3 com（R6 路由）
    proprio_encoder = ProprioEncoder(JaguarProprioEncoderConfig(
        num_joints=43, base_dim=7, com_dim=3, hidden=16, out_dim=256,
    ))
    container = nn.Module()
    for name, module in {
        "predictor": predictor,
        "flow_policy": flow_policy,
        "feasibility_head": feasibility_head,
        "proprio_encoder": proprio_encoder,
    }.items():
        setattr(container, name, module)
    return container


def _save_fake_bundle(tmp_path, container, **cfg_overrides):
    """Save a Stage-C-style bundle (state dicts + metadata config snapshot).

    ``representation.resolution=32`` in the snapshot pins ``num_patches=4``
    ((32//16)²) — matching the tiny stacks built with ``p=4``.
    """
    from jaguar.utils import save_checkpoint

    path = tmp_path / "best.pt"
    metadata = {
        "stage": "c",
        "seed": 0,
        "config": {
            "data": {"synthetic": False},
            "representation": {"resolution": 32},
            # snapshot 携带与 tiny stack 一致的超参（mirror 真实 bundle：
            # metadata["config"]＝训练时 merged cfg）
            "models": {
                "predictor": {"horizon": 3, "heads": 2},
                "flow_policy": {"heads": 2},
            },
        },
    }
    metadata["config"]["models"].update(cfg_overrides.get("models", {}))
    save_checkpoint(
        path,
        {"model": container.state_dict(), "optimizer": {}, "epoch": 2, "global_step": 9},
        metadata=metadata,
    )
    return path


class _FakeEncoder:
    """Duck-typed frozen encoder: deterministic random ``(B, P, d)`` latents."""

    def __init__(self, p: int, d: int, seed: int = 0):
        self.resolution = 16
        self.p = p
        self.d = d
        self.is_mock = True
        self._gen = np.random.default_rng(seed)

    @property
    def device(self):
        import torch

        return torch.device("cpu")

    def encode(self, images):
        import torch

        b = images.shape[0]
        z = self._gen.normal(size=(b, self.p, self.d)).astype(np.float32)
        return torch.as_tensor(z)


def _fake_window(rng, p_img: int = 16, action_dim: int = 66) -> dict:
    """One MOCK LocoMan-sample-shaped window (g1 schema widths)."""
    return {
        "image": rng.integers(0, 256, size=(3, p_img, p_img), dtype=np.uint8),
        "proprio": {
            "joints_pos": rng.normal(size=43).astype(np.float32),
            "joints_vel": rng.normal(size=43).astype(np.float32),
            "base_pose": rng.normal(size=7).astype(np.float32),
            "com": np.zeros(3, dtype=np.float32),  # com_proxy（real 模式语义）
        },
        "action": rng.normal(size=(16, action_dim)).astype(np.float32),
        "language": "pick up the cup",
        "trajectory_id": "t00",
    }


@pytest.fixture()
def torch_env():
    pytest.importorskip("torch")


def test_load_j1_stack_rebuilds_from_bundle(torch_env, tmp_path):
    """Fake bundle → config-first rebuild with strict state-dict load."""
    container = _tiny_stack_modules(p=4, d=6, action_dim=66)
    path = _save_fake_bundle(tmp_path, container)
    stack = load_j1_stack(path, _base_cfg())
    meta = stack["meta"]
    assert meta["patch_dim"] == 6
    assert meta["num_patches"] == 4  # snapshot resolution=32 → (32//16)²
    assert meta["action_dim"] == 66
    assert meta["robot_schema"] == "g1"
    assert meta["num_joints"] == 43 and meta["base_dim"] == 7
    assert meta["horizon"] == 3  # from the bundle's config snapshot
    assert meta["M"] == 2
    assert meta["context_window"] == 2
    assert meta["bundle_metadata"]["stage"] == "c"
    # 前向 smoke：rollout 形状契约（§4.1/§5.2）
    import torch

    from jaguar.modeling.modeling_predictor import ActionConditionedPredictor

    z0 = torch.zeros(2, 4, 6)
    actions = torch.zeros(2, 3, 66)
    out = stack["predictor"].rollout(z0, actions, steps=3)
    assert tuple(out.shape) == (2, 2, 3, 4, 6)
    var = ActionConditionedPredictor.ensemble_variance(out)
    assert tuple(var.shape) == (2, 3, 4, 6)


def test_load_j1_stack_rejects_bad_bundle(torch_env, tmp_path):
    """A bundle without a model state dict raises a clear ValueError."""
    from jaguar.utils import save_checkpoint

    path = tmp_path / "bad.pt"
    save_checkpoint(path, {"optimizer": {}}, metadata={"stage": "c"})
    with pytest.raises(ValueError, match="state.model"):
        load_j1_stack(path, _base_cfg())


def test_collect_signals_shapes_and_determinism(torch_env, tmp_path):
    """Signal shapes/keys per contract; same seed → identical signals."""
    torch = pytest.importorskip("torch")
    container = _tiny_stack_modules(p=4, d=6, action_dim=66)
    path = _save_fake_bundle(tmp_path, container)
    stack = load_j1_stack(path, _base_cfg())
    encoder = _FakeEncoder(p=4, d=6, seed=11)
    bank = _tiny_bank(n=5, p=4, d=6, seed=5)
    rng = np.random.default_rng(0)
    windows = [_fake_window(rng) for _ in range(7)]
    cfg = _base_cfg(**{"models.energy.lam": 1.0, "eval.calibration_chunk_size": 3})

    signals = collect_signals(stack, encoder, windows, bank, cfg)
    assert set(signals) == {
        "energy", "feasibility", "ensemble_var", "nn_dist", "nn_ref_idx",
    }
    assert signals["energy"].shape == (7,)
    assert signals["feasibility"].shape == (7, 3)
    assert signals["ensemble_var"].shape == (7,)
    assert signals["nn_dist"].shape == (7,)
    assert signals["nn_ref_idx"].shape == (7,)
    assert np.isfinite(signals["energy"]).all()
    assert (signals["nn_dist"] >= 0).all()
    assert signals["nn_ref_idx"].min() >= 0 and signals["nn_ref_idx"].max() < 5
    # 分块（chunk=3 < 7）与一次性结果一致——分块不改变语义
    whole = collect_signals(
        stack, _FakeEncoder(p=4, d=6, seed=11), windows, bank,
        _base_cfg(**{"eval.calibration_chunk_size": 32}),
    )
    for key in signals:
        np.testing.assert_allclose(signals[key], whole[key], rtol=1e-6, atol=1e-9)
    # summarize 消费真实收集结果且保持 proposed 标注
    out = summarize(signals)
    assert out["signals"]["energy"]["count"] == 7
    assert out["proposed_thresholds"]["tau_e"]["status"] == PROPOSED_STATUS


def test_collect_signals_rejects_schema_mismatch(torch_env, tmp_path):
    """g1-stack + canonical29-shaped window → clear ValueError (no guessing)."""
    container = _tiny_stack_modules(p=4, d=6, action_dim=66)
    path = _save_fake_bundle(tmp_path, container)
    stack = load_j1_stack(path, _base_cfg())
    encoder = _FakeEncoder(p=4, d=6, seed=11)
    bank = _tiny_bank(n=3, p=4, d=6, seed=5)
    rng = np.random.default_rng(0)
    bad = _fake_window(rng)
    bad["proprio"]["joints_pos"] = np.zeros(29, dtype=np.float32)  # canonical29 宽度
    with pytest.raises(ValueError, match="joints_pos"):
        collect_signals(stack, encoder, [bad], bank, _base_cfg())


def test_run_calibration_real_path_requires_root(torch_env, tmp_path):
    """Real (non-mock) path without data.root raises before touching data."""
    container = _tiny_stack_modules(p=4, d=6, action_dim=66)
    path = _save_fake_bundle(tmp_path, container)
    bank = _tiny_bank(n=3, p=4, d=6, seed=5)
    bank_dir = tmp_path / "bank"
    bank.save(bank_dir)
    with pytest.raises(ValueError, match="data.root"):
        run_calibration(
            _base_cfg(), ckpt_path=str(path), bank_dir=str(bank_dir),
            encoder=_FakeEncoder(p=4, d=6), max_windows=4, seed=0, mock=False,
        )
