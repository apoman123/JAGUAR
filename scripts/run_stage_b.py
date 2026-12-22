#!/usr/bin/env python3
"""Run JAGUAR Stage B — latent action pretraining from human video
(proposal §7 Stage B). Usage:
    python scripts/run_stage_b.py [--mock] [--set training.epochs=50]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, finalize_cfg  # noqa: E402


def main() -> int:
    parser = base_parser(
        __doc__, ["configs/base.yaml", "configs/stage_b.yaml"]
    )
    args = parser.parse_args()
    cfg = finalize_cfg(args)
    try:
        from jaguar.training.stage_b_latent_actions import stage_b_run
    except ImportError as exc:
        print(f"[stage_b] module not available yet: {exc}", file=sys.stderr)
        return 2
    summary = stage_b_run(cfg, mock=args.mock)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
