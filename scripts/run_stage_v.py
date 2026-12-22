#!/usr/bin/env python3
"""Run Stage V validation (proposal §8.14).

    python scripts/run_stage_v.py --mock                 # known-answer demo (MOCK)
    python scripts/run_stage_v.py --bank bank.npz --generated gen.npz --sigma-demo sigma.npz

⚠ All thresholds are 【目標】 placeholders pending pilot calibration —
this script never reports unmet thresholds as passed (§8.11 pre-registration
discipline). Inputs: held-out reference bank (Stage S) + generated goal
arrays from the trained LGF (npz with ``goals`` key, shapes per
INTERFACES.md §4.12).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, finalize_cfg  # noqa: E402

MOCK_LABEL = "MOCK — pipeline check only, not research results"


def _load_npz(path: str, key: str) -> np.ndarray:
    """Load one array from an npz file.

    Args:
        path: Source file.
        key: Array name.

    Returns:
        The array as float64.
    """
    data = np.load(path, allow_pickle=False)
    if key not in data:
        raise KeyError(f"{path}: expected key {key!r}, got {list(data.keys())}")
    return np.asarray(data[key], dtype=np.float64)


def main() -> int:
    parser = base_parser(
        __doc__, ["configs/base.yaml", "configs/stage_v.yaml"]
    )
    parser.add_argument("--bank", default=None, help="held-out reference bank npz")
    parser.add_argument("--generated", default=None, help="generated goals npz ('goals' key)")
    parser.add_argument("--sigma-demo", default=None, help="per-type sigma_demo npz")
    args = parser.parse_args()
    cfg = finalize_cfg(args)

    try:
        from jaguar.eval.stage_v import PREREGISTERED, StageValidator
    except ImportError as exc:
        print(f"[stage_v] module not available yet: {exc}", file=sys.stderr)
        return 2

    validator = StageValidator(cfg=cfg.to_dict())

    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    if args.mock or not (args.bank and args.generated):
        # Synthetic known-answer demo: generated == held-out refs → r1/r2 = 1.0.
        n, P, d, J = 64, 16, 32, 8
        refs = rng.normal(size=(n, P, d))
        gen = refs.copy()  # perfect-audit known answer (MOCK)
        gen_goals = np.stack(
            [rng.normal(size=(J, P, d)) for _ in range(n)], axis=0
        )
        sigma = np.full(n, 1e-6)
        mode = "mock_known_answer"
    else:
        refs = _load_npz(args.bank, "z_boundary")
        gen = _load_npz(args.generated, "goals")
        if args.sigma_demo:
            sigma = _load_npz(args.sigma_demo, "sigma")
        else:
            sigma = 1.0
        gen_goals = gen  # single-sample fallback when J-samples unavailable
        mode = "real_arrays"

    results = validator.v1b(
        gen=gen, held_out_refs=refs, sigma_demo=sigma,
        gen_goals_J=gen_goals, positives=refs,
        negatives=np.stack([refs[(i + 1) % len(refs)] for i in range(len(refs))]),
        scores_real=rng.uniform(0.5, 1.0, size=len(refs)) if args.mock else None,
        scores_fake=rng.uniform(0.0, 0.5, size=len(refs)) if args.mock else None,
    )
    report = validator.report(results)
    print(f"mode: {mode}")
    print(report)
    if mode == "mock_known_answer":
        print(MOCK_LABEL)
    print(f"thresholds: {PREREGISTERED} — [TARGET] pending pilot calibration")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
