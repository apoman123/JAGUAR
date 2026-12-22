#!/usr/bin/env python3
"""Run JAGUAR Stage E — real-robot self-improvement: gated TTA + advantage
distillation (proposal §7 Stage E, §4.5–§4.6).

⚠ Real-robot stage: this repo provides the loop + safety protocol hooks;
physical execution lives server/hardware-side (e-stop integration point in
configs/stage_e.yaml). Usage:
    python scripts/run_stage_e.py [--mock]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, finalize_cfg  # noqa: E402


def main() -> int:
    parser = base_parser(
        __doc__, ["configs/base.yaml", "configs/stage_e.yaml"]
    )
    args = parser.parse_args()
    cfg = finalize_cfg(args)
    try:
        from jaguar.training.stage_e_self_improve import stage_e_run
    except ImportError as exc:
        print(f"[stage_e] module not available yet: {exc}", file=sys.stderr)
        return 2
    summary = stage_e_run(cfg, mock=args.mock)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
