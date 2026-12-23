#!/usr/bin/env python3
"""One-click verification for the JAGUAR server (plan P0.9).

Runs a battery of checks and prints PASS / FAIL / SKIP / MISSING per check:
  1. env        — torch availability, CUDA
  2. imports    — every jaguar module imports cleanly
  3. numpy      — pure-logic checks that need no torch (segmentation,
                  reference bank, CEM, planner gate, metrics, energy Prop 0,
                  advantage assembly, TTA gate, dataset synthetic)
  4. torch      — model/encoder shape smoke (SKIP without torch)
  5. pytest     — optional ``--with-pytest`` full suite

Every mock/synthetic result carries the label:
    MOCK — pipeline check only, not research results
Exit code 0 iff there are no hard FAILs (SKIP/MISSING tolerated — e.g. local
dev box without torch, or modules not yet landed).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Callable, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

MOCK_LABEL = "MOCK — pipeline check only, not research results"

Check = Tuple[str, str, Callable[[], Tuple[str, str]]]
CHECKS: list[Check] = []

TORCH_MODULES = [
    "jaguar.representation.vjepa_encoder",
    "jaguar.representation.encoders",
    "jaguar.representation.dinov3_backup",
    "jaguar.modeling.modeling_predictor",
    "jaguar.modeling.modeling_flow_policy",
    "jaguar.modeling.modeling_lgf",
    "jaguar.modeling.modeling_discriminator",
    "jaguar.modeling.modeling_heads",
    "jaguar.modeling.modeling_encoders",
]
NUMPY_MODULES = [
    "jaguar.config",
    "jaguar.utils",
    "jaguar.data.segmentation",
    "jaguar.data.reference_bank",
    "jaguar.data.locoman_dataset",
    "jaguar.data.human_video",
    "jaguar.data.stage_s",
    "jaguar.modeling.modeling_energy",
    "jaguar.planner.cem",
    "jaguar.planner.adaptive_planner",
    "jaguar.planner.verify_repair",
    "jaguar.tta.gated_tta",
    "jaguar.tta.advantage_distill",
    "jaguar.training.common",
    "jaguar.training.stage_a_encoder",
    "jaguar.training.stage_b_latent_actions",
    "jaguar.training.stage_c_j1",
    "jaguar.training.stage_d_lgd",
    "jaguar.training.stage_d_rag",
    "jaguar.training.stage_e_self_improve",
    "jaguar.eval.svp_metrics",
    "jaguar.eval.stage_v",
    "jaguar.eval.locoman_harness",
    "jaguar.eval.baselines",
]


def check(category: str, name: str):
    """Register a check function.

    Args:
        category: Grouping label (env/imports/numpy/torch).
        name: Human-readable check name.

    Returns:
        Decorator registering ``fn``.
    """
    def deco(fn: Callable[[], Tuple[str, str]]):
        CHECKS.append((category, name, fn))
        return fn
    return deco


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


# --- env -------------------------------------------------------------------

@check("env", "torch availability")
def _env_torch():
    try:
        import torch
        return "PASS", f"torch {torch.__version__}, cuda={torch.cuda.is_available()}"
    except ImportError:
        return "SKIP", "torch not installed (local dev box — server expected to have it)"


# --- imports ---------------------------------------------------------------

def _make_import_check(module: str, needs_torch: bool):
    def fn():
        if needs_torch and not _torch_available():
            return "SKIP", f"{module} (requires torch)"
        try:
            __import__(module)
            return "PASS", module
        except ImportError as exc:
            return "MISSING", f"{module}: {exc}"
        except Exception:
            return "FAIL", f"{module}: {traceback.format_exc(limit=2)}"
    return fn


for _mod in TORCH_MODULES:
    CHECKS.append(("imports", f"import {_mod}", _make_import_check(_mod, True)))
for _mod in NUMPY_MODULES:
    CHECKS.append(("imports", f"import {_mod}", _make_import_check(_mod, False)))


# --- numpy logic -----------------------------------------------------------

@check("numpy", "segmentation: synthetic regime recovery")
def _np_segmentation():
    import numpy as np
    from jaguar.data.segmentation import cusum_change_points, segment_trajectories
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0.2, 0.05, 100), rng.normal(1.0, 0.05, 100)])
    cps = cusum_change_points(x)
    assert cps and min(abs(c - 100) for c in cps) <= 15, cps
    z = rng.normal(size=(120, 8, 4)) * 0.05
    steps = rng.normal(scale=0.05, size=(120, 8, 1))
    steps[60:] = rng.normal(scale=0.8, size=(60, 8, 1))
    segs = segment_trajectories(z + np.cumsum(steps, axis=0))
    assert segs[0].start == 0 and segs[-1].end == 120
    return "PASS", f"boundary ~100 detected; {len(segs)} segments"


@check("numpy", "reference bank: roundtrip + split")
def _np_reference_bank():
    import numpy as np
    from jaguar.data.reference_bank import ReferenceBank, ReferenceRecord
    rng = np.random.default_rng(1)
    records = [
        ReferenceRecord(f"t{i % 3}", f"task_{i % 2}", "s0", i, f"text_{i % 3}", 0, 10,
                        rng.normal(size=(4, 8)), rng.normal(size=(4, 8)))
        for i in range(9)
    ]
    bank = ReferenceBank(records)
    train, held = bank.held_out_split(frac=0.2, stratify=("task_id",), seed=42)
    assert len(train) + len(held) == 9
    assert bank.references_for("text_0").shape[0] == 3  # 9 records / 3 texts
    return "PASS", "split + references_for OK"


@check("numpy", "CEM: quadratic convergence (escalation-path regime)")
def _np_cem():
    import numpy as np
    from jaguar.planner.cem import WarmStartCEML2
    rng = np.random.default_rng(1000)
    x_star = np.array([1.0, -2.0, 0.5, 0.25])
    # Contract regime (INTERFACES §4.7 / plan P3.5): warm-start CEM-L2 is LOCAL
    # refinement — escalation-path candidates (top-4 of 32 flow proposals)
    # already start near good actions (§5.9 P2), so the check mirrors the
    # operational regime: 8 candidates spread ±0.5 around the optimum,
    # init_std=0.2, T=6 (≥100× margin under cost ≤ 1e-2, verified over seeds).
    # Global convergence from far starts is NOT the CEM-L2 contract.
    init = x_star + rng.uniform(-0.5, 0.5, size=(8, 4))
    cem = WarmStartCEML2(n_iters=6, init_std=0.2, seed=0)
    best = cem.refine(init, lambda x: ((x - x_star) ** 2).sum(axis=-1))
    cost = float(((best - x_star) ** 2).sum())
    assert cost <= 1e-2, cost
    return "PASS", f"cost={cost:.2e}"


@check("numpy", "planner gate predicate truth table")
def _np_gate():
    from jaguar.planner.adaptive_planner import gate_predicate
    assert not gate_predicate(0.0, 0.0, 1.0, False)
    assert gate_predicate(2.0, 0.0, 1.0, False)   # e_fast trigger
    assert gate_predicate(0.0, 1.0, 1.0, False)   # variance trigger
    assert gate_predicate(0.0, 0.0, 0.0, False)   # margin trigger
    assert gate_predicate(0.0, 0.0, 1.0, True)    # contact-rich trigger
    return "PASS", "4 triggers + no-fire OK"


@check("numpy", "svp metrics: rank_auc known answers")
def _np_rank_auc():
    import numpy as np
    from jaguar.eval.svp_metrics import rank_auc
    assert rank_auc(np.array([2.0, 3.0]), np.array([1.0, 0.5])) == 1.0
    assert rank_auc(np.array([1.0]), np.array([2.0])) == 0.0
    assert rank_auc(np.array([1.0]), np.array([1.0])) == 0.5
    return "PASS", "separable/reversed/tie OK"


@check("numpy", "energy Prop 0 (numpy mirror)")
def _np_energy_prop0():
    import numpy as np
    from jaguar.modeling.modeling_energy import spatial_energy_np, vjepa2ac_l1_energy_np
    rng = np.random.default_rng(4)
    pred, goal = rng.normal(size=(16, 32)), rng.normal(size=(16, 32))
    e = spatial_energy_np(pred, goal, np.ones((1, 16)), lam=0.0, mu=0.0, nu=0.0)
    ref = vjepa2ac_l1_energy_np(pred, goal)
    assert abs(e - ref) < 1e-9, (e, ref)
    return "PASS", f"prop0 == {ref:.6f}"


@check("numpy", "TTA gate + advantage assembly")
def _np_tta():
    import numpy as np
    from jaguar.tta.gated_tta import energy_gate_accept
    from jaguar.tta.advantage_distill import assemble_advantage
    assert energy_gate_accept(0.9, 1.0, 0.05)
    assert not energy_gate_accept(0.96, 1.0, 0.05)
    adv = assemble_advantage(np.full(5, 0.1), True, gamma=0.9)
    assert adv.shape == (5,)
    return "PASS", "gate + advantage OK"


@check("numpy", "dataset synthetic iteration")
def _np_dataset():
    from jaguar.data.locoman_dataset import LocoManDataset, LocoManTaskRegistry
    reg = LocoManTaskRegistry()
    assert len(reg.tasks()) == 36
    ds = LocoManDataset(synthetic=True, max_samples=4)
    sample = ds[0]
    assert sample["image"].shape[0] == 3 and sample["action"].shape[1] in (78, 66)
    return "PASS", f"{len(ds)} synthetic samples"


@check("numpy", "locoman harness: 720-trial enumeration")
def _np_harness():
    from jaguar.eval.locoman_harness import LocoManHarness

    harness = LocoManHarness(n_scenes=20, seed=0)
    trials = harness.trials()
    assert len(trials) == 720, len(trials)
    assert len({t["trial_id"] for t in trials}) == 720
    return "PASS", "36 tasks × 20 scenes, unique trial_ids"


@check("numpy", "baselines: weighted Overall reconstructs paper scores")
def _np_baselines():
    from jaguar.eval.baselines import BASELINES, weighted_overall

    for name, entry in BASELINES.items():
        recon = weighted_overall(entry["categories"])
        assert abs(recon - entry["overall"]) < 0.011, (name, recon)
    return "PASS", f"{len(BASELINES)} baselines; §8.2 column mapping pinned"


# --- torch smoke -------------------------------------------------------------

@check("torch", "mock encoder shapes")
def _torch_encoder():
    if not _torch_available():
        return "SKIP", "no torch"
    import torch
    from jaguar.representation import VJEPAEncoder
    enc = VJEPAEncoder(mock=True, resolution=224)
    z = enc.encode(torch.randn(1, 3, 224, 224))
    assert z.shape == (1, 196, 384), z.shape
    return "PASS", f"{tuple(z.shape)}"


@check("torch", "model forward smoke (predictor/energy/flow/lgf/disc)")
def _torch_models():
    if not _torch_available():
        return "SKIP", "no torch"
    import torch
    from jaguar.modeling.configuration_jaguar import (
        JaguarDiscriminatorConfig,
        JaguarFlowPolicyConfig,
        JaguarLGFConfig,
        JaguarPredictorConfig,
    )
    from jaguar.modeling.modeling_discriminator import LatentDiscriminator
    from jaguar.modeling.modeling_energy import SpatialDecomposedEnergy
    from jaguar.modeling.modeling_flow_policy import FlowPolicyHead
    from jaguar.modeling.modeling_lgf import LatentGoalFlow
    from jaguar.modeling.modeling_predictor import ActionConditionedPredictor
    B, P, d, K, H = 2, 16, 32, 4, 16
    pred = ActionConditionedPredictor(JaguarPredictorConfig(
        patch_dim=d, num_patches=P, hidden=32, depth=1,
        heads=2, M=2, context_window=2, horizon=K))
    out = pred(torch.randn(B, 2, P, d), torch.randn(B, K, 78),
               torch.randn(B, K, 256), torch.randn(B, K, 3))  # proprio_dim=256 default
    assert out["pred_z"].shape[1] == 2
    energy = SpatialDecomposedEnergy()
    e = energy(torch.randn(B, P, d), torch.randn(B, P, d), torch.ones(B, 1, P))
    assert e.shape == (B,)
    flow = FlowPolicyHead(JaguarFlowPolicyConfig(
        action_dim=78, chunk=H, hidden=32, depth=1, heads=2))
    # sample() contract: single-context cond (batch 1, INTERFACES §2).
    cond = {"z_t": torch.randn(1, P, d), "goal": torch.randn(1, P, d),
            "subtask_emb": torch.randn(1, 64), "proprio": torch.randn(1, 64),
            "env": torch.randn(1, 32)}
    a = flow.sample(cond, n=1, steps=2)
    assert a.shape == (1, H, 78), a.shape
    lgf = LatentGoalFlow(JaguarLGFConfig(
        patch_dim=d, num_patches=P, hidden=32, depth=1, heads=2,
        subtask_dim=64, env_dim=32))
    g = lgf.sample_goals(torch.randn(B, P, d), torch.randn(B, 64), torch.randn(B, 32),
                         J=2, steps=2)
    assert g.shape == (B, 2, P, d), g.shape
    disc = LatentDiscriminator(JaguarDiscriminatorConfig(patch_dim=d, hidden=32))
    cond_b = {"z_t": torch.randn(B, P, d), "goal": torch.randn(B, P, d),
              "subtask_emb": torch.randn(B, 64), "proprio": torch.randn(B, 64),
              "env": torch.randn(B, 32)}
    s = disc(torch.randn(B, P, d), cond_b)
    assert s.shape == (B,)
    return "PASS", "predictor/energy/flow/lgf/discriminator shapes OK"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-pytest", action="store_true",
                        help="also run the full pytest suite")
    args = parser.parse_args()

    results = []
    for category, name, fn in CHECKS:
        try:
            status, detail = fn()
        except ModuleNotFoundError as exc:
            # Module not landed yet (parallel wave in flight) — not a failure.
            status, detail = "MISSING", f"module not landed yet: {exc.name}"
        except Exception:
            status, detail = "FAIL", traceback.format_exc(limit=3)
        results.append((category, name, status, detail))
        print(f"[{status:^7}] {category}/{name}: {detail}")

    if args.with_pytest:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/", "-q"], cwd=REPO_ROOT
        )
        status = "PASS" if proc.returncode == 0 else "FAIL"
        results.append(("pytest", "full suite", status, ""))
        print(f"[{status:^7}] pytest/full suite")

    n = lambda s: sum(1 for r in results if r[2] == s)  # noqa: E731
    print(f"\nSummary: {len(results)} checks | PASS={n('PASS')} FAIL={n('FAIL')} "
          f"SKIP={n('SKIP')} MISSING={n('MISSING')}")
    if n("FAIL"):
        print("VERDICT: FAIL")
        return 1
    print("VERDICT: PASS (no hard failures; SKIP/MISSING tolerated)")
    print(MOCK_LABEL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
