#!/usr/bin/env python3
"""Run JAGUAR Stage C — J1 action-conditioned post-training: predictor +
energy + flow policy + feasibility head (proposal §7 Stage C). Usage:
    python scripts/run_stage_c.py [--mock] [--set models.predictor.M=4]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, finalize_cfg  # noqa: E402


def main() -> int:
    parser = base_parser(
        __doc__, ["configs/base.yaml", "configs/stage_c.yaml"]
    )
    args = parser.parse_args()
    cfg = finalize_cfg(args)
    try:
        from jaguar.training.stage_c_j1 import stage_c_run
    except ImportError as exc:
        print(f"[stage_c] module not available yet: {exc}", file=sys.stderr)
        return 2
    summary = stage_c_run(cfg, mock=args.mock)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
