#!/usr/bin/env python3
"""Run JAGUAR Stage A — representation foundation (proposal §7 Stage A).

Encoder domain-gap assessment (robot close-up vs natural images) + optional
LoRA-level adapter. Usage:
    python scripts/run_stage_a.py [--mock] [--config ...] [--set k=v]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, finalize_cfg  # noqa: E402


def main() -> int:
    parser = base_parser(
        __doc__, ["configs/base.yaml", "configs/stage_a.yaml"]
    )
    args = parser.parse_args()
    cfg = finalize_cfg(args)
    try:
        from jaguar.training.stage_a_encoder import stage_a_run
    except ImportError as exc:
        print(f"[stage_a] module not available yet: {exc}", file=sys.stderr)
        return 2
    summary = stage_a_run(cfg, mock=args.mock)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
