"""Tests for jaguar.eval.calibration (plan P11.5/R7; proposal §8.11).

Two tiers (INTERFACES §0.3):

- **torch-free** (runs in ``.venv``): summarize quantile correctness on
  hand-computed arrays, mock-path report structure (random-latent fakes,
  no models, no torch), and script-level ``--mock`` structural smoke.
- **torch-gated** (``pytest.importorskip("torch")``, runs in
  ``.venv-torch``): fake Stage-C bundle via :func:`jaguar.utils.save_checkpoint`
  of tiny models → :func:`load_j1_stack` rebuild + strict state-dict load;
  :func:`collect_signals` shapes/determinism on a tiny fake encoder.

Pass-2 (plan P12.5/F4) adds torch-free coverage for the energy-weights
override precedence (:func:`resolve_energy_weights`), the (λ,μ,ν) sensitivity
sweep (:func:`sweep_energy_weights` — linear decomposition exactness), the
window-level bootstrap (:func:`bootstrap_stability`), the ``window_stride``
option, and a script-level ``--sweep-weights`` smoke; plus a torch-gated
check that the bundle-snapshot weight layer is honoured by
:func:`collect_signals` and beaten only by the explicit override.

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
    bootstrap_stability,
    collect_signals,
    load_j1_stack,
    resolve_energy_weights,
    run_calibration,
    summarize,
    sweep_energy_weights,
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
# pass-2（P12.5/F4）torch-free：override  precedence / sweep / bootstrap / stride
# ---------------------------------------------------------------------------


def test_resolve_energy_weights_precedence():
    """显式 override > bundle snapshot > config > default，且来源如實標記。"""
    # config 层（base.yaml 携带 models.energy.*）
    weights, sources = resolve_energy_weights(_base_cfg())
    assert weights["lam"] == 1.0 and sources["lam"] == "config"
    assert sources["dist"] == "config"
    # bundle 层勝過 config
    weights, sources = resolve_energy_weights(
        _base_cfg(), bundle_weights={"lam": 2.5, "mu": 0.5}
    )
    assert weights["lam"] == 2.5 and sources["lam"] == "bundle"
    assert weights["mu"] == 0.5 and sources["mu"] == "bundle"
    assert weights["nu"] == 1.0 and sources["nu"] == "config"  # 未覆盖→config
    # 显式 override 勝過 bundle 與 config（per-key）
    cfg = _base_cfg(**{"eval.calibration.energy_weights_override.lam": 7.0})
    weights, sources = resolve_energy_weights(
        cfg, bundle_weights={"lam": 2.5, "mu": 0.5}
    )
    assert weights["lam"] == 7.0 and sources["lam"] == "override"
    assert weights["mu"] == 0.5 and sources["mu"] == "bundle"
    # default 层：空 config（無 models.energy）
    weights, sources = resolve_energy_weights({"models": {}})
    assert weights == {"lam": 1.0, "mu": 1.0, "nu": 1.0, "dist": "l1"}
    assert set(sources.values()) == {"default"}
    # JSON-safe
    json.dumps({"w": weights, "s": sources})


def test_resolve_energy_weights_rejects_bad_input():
    """未知 key / 非數值 / 非法 dist → 清晰 ValueError（不猜）。"""
    cfg = _base_cfg(**{"eval.calibration.energy_weights_override.kappa": 1.0})
    with pytest.raises(ValueError, match="unknown key"):
        resolve_energy_weights(cfg)
    cfg = _base_cfg(**{"eval.calibration.energy_weights_override.lam": "abc"})
    with pytest.raises(ValueError, match="numeric"):
        resolve_energy_weights(cfg)
    cfg = _base_cfg(**{"eval.calibration.energy_weights_override.dist": "l3"})
    with pytest.raises(ValueError, match="dist"):
        resolve_energy_weights(cfg)
    cfg = _base_cfg(**{"eval.calibration.energy_weights_override": 5})
    with pytest.raises(ValueError, match="mapping"):
        resolve_energy_weights(cfg)


def _decomposable_signals(n: int = 24, seed: int = 3) -> dict:
    """signals where E = region + 1.0·ens + 1.0·Φ holds **exactly**.

    margin ≥ 0 and tracking_error ≤ 1 make both §5.8 hinges zero, so
    Φ(feas) == shortfall == feas[:, 1] — the sweep decomposition is then
    hand-checkable without torch.
    """
    rng = np.random.default_rng(seed)
    region = rng.uniform(0.5, 2.0, size=n)
    ens = rng.uniform(0.0, 0.01, size=n)
    feas = np.column_stack([
        rng.uniform(0.0, 1.0, size=n),
        rng.uniform(0.0, 1.0, size=n),
        rng.uniform(0.0, 1.0, size=n),
    ])
    energy = region + 1.0 * ens + 1.0 * feas[:, 1]
    return {
        "energy": energy,
        "ensemble_var": ens,
        "feasibility": feas,
        "nn_dist": rng.uniform(0.1, 2.0, size=n),
        "nn_ref_idx": np.zeros(n, dtype=np.int64),
    }


def test_sweep_energy_weights_decomposition_exact():
    """線性分解：grid group 的 energy == region + λ·ens + μ·Φ（手算核對）。"""
    signals = _decomposable_signals()
    base = {"lam": 1.0, "mu": 1.0, "nu": 1.0, "dist": "l1"}
    out = sweep_energy_weights(
        signals, base,
        grid={"lam": [1.0, 2.0], "mu": [0.5, 1.0], "nu": [1.0]},
    )
    assert out["status"] == PROPOSED_STATUS and out["auto_locked"] is False
    assert out["n_groups"] == 4
    ens = signals["ensemble_var"]
    phi = signals["feasibility"][:, 1]  # == Φ(feas)（見 _decomposable_signals）
    for g in out["groups"]:
        lam, mu = g["weights"]["lam"], g["weights"]["mu"]
        expected = signals["energy"] - ens - phi + lam * ens + mu * phi
        assert g["energy"]["mean"] == pytest.approx(float(expected.mean()), rel=1e-12)
        assert g["energy"]["count"] == ens.size
        # 判别力指標与 hand-computed 一致
        d = g["discriminability"]
        assert d["p95_p50_ratio"] == pytest.approx(
            float(np.quantile(expected, 0.95) / np.quantile(expected, 0.50))
        )
        assert d["std_over_mean"] == pytest.approx(float(expected.std() / expected.mean()))
    # base 權重 group 标记且与原 energy 分佈一致
    base_groups = [g for g in out["groups"] if g["is_base_weights"]]
    assert len(base_groups) == 1
    np.testing.assert_allclose(
        base_groups[0]["energy"]["quantiles"]["p95"],
        float(np.quantile(signals["energy"], 0.95)),
    )
    json.dumps(out, default=str)


def test_sweep_energy_weights_grid_and_nu_inert():
    """網格解析（默认/config/顯式）＋ nu 軸 inert（balance=None）如實記錄。"""
    signals = _decomposable_signals(n=12)
    base = {"lam": 1.0, "mu": 1.0, "nu": 1.0, "dist": "l1"}
    # 默认網格 {0.5,1,2}³ = 27 groups
    out = sweep_energy_weights(signals, base)
    assert out["n_groups"] == 27
    assert out["grid"] == {"lam": [0.5, 1.0, 2.0], "mu": [0.5, 1.0, 2.0],
                           "nu": [0.5, 1.0, 2.0]}
    # config 覆盖：comma string → 同值套三軸（2³ = 8）
    cfg = _base_cfg(**{"eval.calibration.sweep_weights": "0.5,2.0"})
    out = sweep_energy_weights(signals, base, cfg=cfg)
    assert out["n_groups"] == 8
    # per-axis dict：未指定軸用默认（1·2·3 = 6）
    cfg = _base_cfg(**{
        "eval.calibration.sweep_weights.lam": [1.0],
        "eval.calibration.sweep_weights.mu": [0.5, 2.0],
    })
    out = sweep_energy_weights(signals, base, cfg=cfg)
    assert out["n_groups"] == 6
    # 显式 grid 参数勝過 config
    out = sweep_energy_weights(signals, base, grid=[1.0], cfg=cfg)
    assert out["n_groups"] == 1
    # nu inert：仅 nu 不同的 group 数値完全相同（构造上必然）
    out = sweep_energy_weights(signals, base, grid={"lam": [1.0], "mu": [1.0],
                                                    "nu": [0.5, 2.0]})
    assert out["groups"][0]["energy"] == out["groups"][1]["energy"]
    assert "inert" in out["note_nu_inert"]
    # 非法網格 → ValueError
    with pytest.raises(ValueError, match="unknown axis"):
        sweep_energy_weights(signals, base, grid={"rho": [1.0]})
    with pytest.raises(ValueError, match="exceeds"):
        sweep_energy_weights(signals, base, grid=[float(i) for i in range(20)])
    with pytest.raises(ValueError):
        sweep_energy_weights({"energy": np.zeros(0)}, base)


def test_bootstrap_stability_deterministic_and_seeded():
    """窗口級 bootstrap：同 seed 可重現、異 seed 不同、guard 明確。"""
    signals = _fake_signals(n=30, seed=1)
    out = bootstrap_stability(signals, n_boot=50, seed=7)
    assert out["status"] == PROPOSED_STATUS and out["auto_locked"] is False
    assert out["n_boot"] == 50 and out["n_windows"] == 30
    assert set(out["candidates"]) == {
        "tau_e_p90", "tau_e_p95", "tau_v_p90", "tau_v_p95",
        "tau_m_p05", "tau_m_p10", "tau_nn_p95",
    }
    for entry in out["candidates"].values():
        assert entry["count"] == 50
        qs = entry["quantiles"]
        assert qs["p10"] <= qs["p50"] <= qs["p90"]
    # 同 seed → 完全可重現
    again = bootstrap_stability(signals, n_boot=50, seed=7)
    assert again["candidates"] == out["candidates"]
    # 異 seed → 不同抽樣（連續分佈下碰撞率趨近 0）
    other = bootstrap_stability(signals, n_boot=50, seed=8)
    assert other["candidates"]["tau_e_p90"]["mean"] != out["candidates"]["tau_e_p90"]["mean"]
    # bootstrap 均值应接近点估计（大数律方向性检查，宽松容差）
    point = float(np.quantile(signals["energy"], 0.90))
    assert out["candidates"]["tau_e_p90"]["mean"] == pytest.approx(point, rel=0.25)
    # guard：n_boot < 2 / 窗口数 < 2
    with pytest.raises(ValueError, match="n_boot"):
        bootstrap_stability(signals, n_boot=1)
    with pytest.raises(ValueError, match="2 windows"):
        bootstrap_stability({"energy": np.zeros(1)}, n_boot=10)
    json.dumps(out, default=str)


def test_run_calibration_mock_pass2_options():
    """mock 路徑：window_stride / sweep_weights / n_boot / override 全部生效。"""
    cfg = _base_cfg()
    report = run_calibration(
        cfg, None, None, None, max_windows=12, seed=3, mock=True,
        window_stride=5, sweep_weights=True, n_boot=10,
    )
    # stride：indices 0,5,10 → 3 windows
    assert report["n_windows"] == 3
    assert report["window_stride"] == 5
    # sweep section
    ws = report["weight_sensitivity"]
    assert ws["n_groups"] == 27 and ws["n_windows"] == 3
    assert ws["status"] == PROPOSED_STATUS and ws["auto_locked"] is False
    # bootstrap section
    bs = report["bootstrap_stability"]
    assert bs["n_boot"] == 10 and bs["n_windows"] == 3 and bs["seed"] == 3
    # override：lam=3 → 与 base 跑（lam=1）差 2·mean(ens)（同一 RNG 流）
    base = run_calibration(cfg, None, None, None, 12, seed=3, mock=True)
    cfg_ovr = _base_cfg(**{"eval.calibration.energy_weights_override.lam": 3.0})
    ovr = run_calibration(cfg_ovr, None, None, None, 12, seed=3, mock=True)
    assert ovr["energy_weights"]["lam"] == 3.0
    assert ovr["energy_weights_sources"]["lam"] == "override"
    assert base["energy_weights_sources"]["lam"] == "config"
    delta = ovr["signals"]["energy"]["mean"] - base["signals"]["energy"]["mean"]
    assert delta == pytest.approx(
        2.0 * float(np.asarray(base["signals"]["ensemble_var"]["mean"])), rel=1e-9
    )
    # 默认（无 pass-2 flags）不产生新 section——向后兼容
    assert "weight_sensitivity" not in base
    assert "bootstrap_stability" not in base
    json.dumps(report, default=str)


def test_run_calibration_mock_pass2_guards():
    """window_stride < 1 / n_boot == 1 → ValueError（不静默吞掉）。"""
    with pytest.raises(ValueError, match="window_stride"):
        run_calibration(_base_cfg(), None, None, None, 8, mock=True, window_stride=0)
    with pytest.raises(ValueError, match="n_boot"):
        run_calibration(_base_cfg(), None, None, None, 8, mock=True, n_boot=1)


def test_run_calibration_script_pass2_flags(tmp_path):
    """script 層：--sweep-weights / --window-stride / override --set 全打通。"""
    bank = _tiny_bank(n=4, p=16, d=8, seed=2)
    bank_dir = tmp_path / "bank"
    bank.save(bank_dir, mock=True)
    out = tmp_path / "calibration_report.json"
    proc = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts/run_calibration.py"),
            "--mock", "--max-windows", "10", "--bank", str(bank_dir),
            "--sweep-weights", "--window-stride", "3",
            "--set", "eval.calibration.sweep_weights=0.5,2.0",
            "--set", "eval.calibration.energy_weights_override.lam=2.0",
            "--out", str(out),
        ],
        capture_output=True, text=True, timeout=300,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    # stride：10 windows → indices 0,3,6,9 → 4
    assert report["n_windows"] == 4
    # 縮網 sweep：2³ = 8 groups
    assert report["weight_sensitivity"]["n_groups"] == 8
    assert report["weight_sensitivity"]["n_windows"] == 4
    # override 生效
    assert report["energy_weights"]["lam"] == 2.0
    assert report["energy_weights_sources"]["lam"] == "override"
    # bootstrap 未开启 → 无 section
    assert "bootstrap_stability" not in report
    # human summary 包含两个新 section 标题
    assert "WEIGHT SENSITIVITY" in proc.stdout
    assert "pending review" in proc.stdout.lower()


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


def test_collect_signals_bundle_energy_weights_layer(torch_env, tmp_path):
    """pass-2（P12.5/F4）：bundle snapshot 權重層生效；顯式 override 最高。

    Bundle metadata config 携带 ``models.energy.lam=2.5``（bundle-wins 規則
    的原語境）；cfg 的 ``lam=1.0`` 盖不掉它。显式
    ``eval.calibration.energy_weights_override.lam=4.0`` 則勝過 bundle——
    energy 差应為 ``(4.0 − 2.5) · mean(ens_var)``（其餘項相同、同 RNG 流）。
    """
    container = _tiny_stack_modules(p=4, d=6, action_dim=66)
    path = _save_fake_bundle(
        tmp_path, container, models={"energy": {"lam": 2.5, "mu": 0.5}}
    )
    stack = load_j1_stack(path, _base_cfg())
    assert stack["meta"]["bundle_energy_weights"]["lam"] == 2.5
    assert stack["meta"]["bundle_energy_weights"]["mu"] == 0.5
    # resolve 层級：bundle 勝過 cfg 的 lam=1.0
    weights, sources = resolve_energy_weights(
        _base_cfg(), bundle_weights=stack["meta"]["bundle_energy_weights"]
    )
    assert weights["lam"] == 2.5 and sources["lam"] == "bundle"
    assert weights["mu"] == 0.5 and sources["mu"] == "bundle"

    bank = _tiny_bank(n=5, p=4, d=6, seed=5)
    rng = np.random.default_rng(0)
    windows = [_fake_window(rng) for _ in range(7)]

    # run A：無 override → bundle lam=2.5 生效（cfg lam=1.0 盖不掉）
    sig_a = collect_signals(
        stack, _FakeEncoder(p=4, d=6, seed=11), windows, bank,
        _base_cfg(**{"models.energy.lam": 1.0}),
    )
    # run B：显式 override lam=4.0 → 勝過 bundle
    sig_b = collect_signals(
        stack, _FakeEncoder(p=4, d=6, seed=11), windows, bank,
        _base_cfg(**{
            "models.energy.lam": 1.0,
            "eval.calibration.energy_weights_override.lam": 4.0,
        }),
    )
    # 同 encoder seed / 同 windows → ens/feas/region 相同；energy 差 = 1.5·ens
    np.testing.assert_allclose(sig_b["ensemble_var"], sig_a["ensemble_var"])
    delta = sig_b["energy"] - sig_a["energy"]
    np.testing.assert_allclose(delta, 1.5 * sig_a["ensemble_var"], rtol=1e-4, atol=1e-6)
    # 若 bundle 层被忽略（cfg lam=1.0 生效），差應為 3.0·ens——明確排除
    assert not np.allclose(delta, 3.0 * sig_a["ensemble_var"], rtol=1e-3)
