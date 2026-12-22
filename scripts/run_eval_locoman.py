#!/usr/bin/env python3
"""Run the LocoMan-Base evaluation harness (proposal §8.1–8.6).

    python scripts/run_eval_locoman.py --policy mock     # pipeline check (MOCK)
    python scripts/run_eval_locoman.py --policy jaguar   # full stack (adapter point)

36 tasks × 20 fixed scenes = 720 trials; per-category + Overall scores;
baseline drift check vs proposal §8 paper numbers (tol = eval.drift_tol).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, finalize_cfg  # noqa: E402

MOCK_LABEL = "MOCK — pipeline check only, not research results"


class MockPolicy:
    """Deterministic synthetic policy for harness pipeline checks.

    Not a research result — produces scripted pseudo-actions so the
    enumeration/scoring/aggregation pipeline can be exercised end-to-end.
    """

    def __init__(self, action_dim: int = 78, seed: int = 0):
        self.action_dim = action_dim
        self._rng = np.random.default_rng(seed)

    def reset(self, trial: dict) -> None:
        self._trial = trial

    def step(self, obs: dict) -> np.ndarray:
        return self._rng.normal(size=(16, self.action_dim)).astype(np.float32)


def build_policy(name: str, cfg, seed: int):
    """Build the evaluation policy by name.

    Args:
        name: ``mock`` or ``jaguar``.
        cfg: Merged config.
        seed: RNG seed.

    Returns:
        Policy object accepted by ``LocoManHarness.run_method``.
    """
    if name == "mock":
        return MockPolicy(seed=seed)
    if name == "jaguar":
        # Adapter point: assemble the three-layer JAGUAR stack
        # (J2 VLM+LGF → J1 adaptive planner → J0 SONIC) once the training
        # stages have produced checkpoints. TODO(server): wire checkpoints
        # from training.output_dir; raise until then.
        raise NotImplementedError(
            "jaguar policy assembly is an integration adapter point — "
            "wire J2/J1/J0 checkpoints here (plan Phase 9)"
        )
    raise ValueError(f"unknown policy {name!r}")


def main() -> int:
    parser = base_parser(
        __doc__, ["configs/base.yaml", "configs/eval_locoman.yaml"]
    )
    parser.add_argument(
        "--policy", choices=["mock", "jaguar"], default="mock",
        help="which policy to evaluate (default: mock)",
    )
    args = parser.parse_args()
    cfg = finalize_cfg(args)

    try:
        from jaguar.eval.locoman_harness import LocoManHarness
    except ImportError as exc:
        print(f"[eval] harness module not available yet: {exc}", file=sys.stderr)
        return 2

    harness = LocoManHarness(
        n_scenes=int(cfg.get("eval.n_scenes", 20)),
        mock_dynamics=bool(cfg.get("eval.mock_dynamics", True)),
        seed=int(cfg.get("seed", 0)),
    )
    trials = harness.trials()
    policy = build_policy(args.policy, cfg, int(cfg.get("seed", 0)))
    results = harness.run_method(policy, trials)

    print(f"trials: {len(trials)} | policy: {args.policy}")
    print("overall:", results.get("overall"))
    print("per_category:", results.get("per_category"))
    if bool(cfg.get("eval.mock_dynamics", True)) or args.policy == "mock":
        print(MOCK_LABEL)

    # Baseline drift check (proposal §8 numbers).
    try:
        from jaguar.eval.baselines import score_drift_check

        overall = results.get("overall")
        if overall is not None:
            tol = float(cfg.get("eval.drift_tol", 2.0))
            print("drift check vs WB-WAM (62.95):",
                  score_drift_check(float(overall), "wb_wam", tol=tol))
    except (ImportError, NotImplementedError):
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
