#!/usr/bin/env python3
"""Run the LocoMan-Base evaluation harness (proposal §8.1–8.6).

    python scripts/run_eval_locoman.py --policy mock     # pipeline check (MOCK)
    python scripts/run_eval_locoman.py --policy jaguar --mock   # assembled stack, mock encoder (MOCK)
    python scripts/run_eval_locoman.py --policy jaguar --ckpt outputs/stage_c/best.pt \
        --set representation.weights_path=weights/vjepa2-vitl-fpc64-256   # real checkpoint (server)

36 tasks × 20 fixed scenes = 720 trials; per-category + Overall scores;
baseline drift check vs proposal §8 paper numbers (tol = eval.drift_tol).

``--policy jaguar`` assembles the full JAGUAR policy via
:func:`jaguar.eval.jaguar_policy.build_jaguar_policy`（冻結 V-JEPA encoder＋
Stage-C J1 stack from the bundle; plan P12.4/F3）. Mock mode is preferred
locally（mock encoder＋optional bundle weights）; the real-checkpoint mode
requires torch and is run server-side.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import REPO_ROOT, base_parser, finalize_cfg  # noqa: E402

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


def build_policy(name: str, cfg, seed: int, ckpt_path: str | None = None,
                 mock: bool = False):
    """Build the evaluation policy by name.

    Args:
        name: ``mock`` or ``jaguar``.
        cfg: Merged config.
        seed: RNG seed.
        ckpt_path: Stage-C bundle for ``jaguar``（optional in mock mode —
            a fresh untrained stack is built instead; required in real mode）.
        mock: Force mock assembly for ``jaguar``（mock encoder / untrained
            weights allowed; outputs labeled MOCK）.

    Returns:
        Policy object accepted by ``LocoManHarness.run_method``.

    Raises:
        ValueError: On an unknown policy name.
        ImportError: If torch is unavailable for ``jaguar`` assembly
            (INTERFACES §0.3 — run on the server ``.venv-torch``).
    """
    if name == "mock":
        return MockPolicy(seed=seed)
    if name == "jaguar":
        # P12.4/F3 adapter point: assemble the frozen V-JEPA encoder ＋ the
        # Stage-C J1 stack（predictor/flow_policy/feasibility_head/
        # proprio_encoder）from the bundle checkpoint（config-first）and
        # expose the harness reset/step protocol. J2 (VLM+LGF) goal
        # generation is Stage D scope — the flow-policy cond ``goal`` is a
        # current-frame latent proxy until then (documented in
        # jaguar_policy's module docstring).
        from jaguar.eval.jaguar_policy import build_jaguar_policy

        return build_jaguar_policy(cfg, seed=seed, ckpt_path=ckpt_path, mock=mock)
    raise ValueError(f"unknown policy {name!r}")


def main() -> int:
    parser = base_parser(
        __doc__, ["configs/base.yaml", "configs/eval_locoman.yaml"]
    )
    parser.add_argument(
        "--policy", choices=["mock", "jaguar"], default="mock",
        help="which policy to evaluate (default: mock)",
    )
    parser.add_argument(
        "--ckpt", default=None,
        help="Stage-C checkpoint bundle for --policy jaguar (repo-root "
             "relative or absolute; optional under --mock — a fresh "
             "untrained stack is assembled instead; required for real mode)",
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

    ckpt_path = None
    if args.ckpt:
        ckpt = Path(args.ckpt)
        ckpt_path = str(ckpt if ckpt.is_absolute() else REPO_ROOT / ckpt)

    try:
        policy = build_policy(
            args.policy, cfg, int(cfg.get("seed", 0)),
            ckpt_path=ckpt_path, mock=bool(args.mock),
        )
    except (ImportError, ValueError) as exc:
        print(f"[eval] policy assembly failed: {exc}", file=sys.stderr)
        return 2

    results = harness.run_method(policy, trials)

    print(f"trials: {len(trials)} | policy: {args.policy}")
    if args.policy == "jaguar":
        meta = getattr(policy, "meta", {})
        print(
            f"stack: source={meta.get('source')} "
            f"action=({meta.get('chunk')}, {meta.get('action_dim')}) "
            f"schema={meta.get('robot_schema')} "
            f"ckpt={meta.get('ckpt_path')}"
        )
        if getattr(policy, "label", None):
            print(policy.label)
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
