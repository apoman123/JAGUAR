#!/usr/bin/env python3
"""Run JAGUAR Stage D — J2 training (proposal §7.1 LGD / §7.2 RAG).

    python scripts/run_stage_d.py --phase lgd [--mock]
    python scripts/run_stage_d.py --phase rag [--mock]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import REPO_ROOT, base_parser, finalize_cfg  # noqa: E402


def main() -> int:
    parser = base_parser(
        __doc__, ["configs/base.yaml", "configs/stage_d_lgd.yaml"]
    )
    parser.add_argument(
        "--phase", choices=["lgd", "rag"], default=None,
        help="LGD (decomposer) or RAG (LGF); default: from config",
    )
    args = parser.parse_args()

    phase = args.phase
    if phase is None:
        # Pick the matching stage config default before merging.
        default_stage = "configs/stage_d_lgd.yaml"
        cfg_path = REPO_ROOT / default_stage
        if cfg_path.exists():
            import yaml

            with open(cfg_path, encoding="utf-8") as fh:
                phase = (yaml.safe_load(fh) or {}).get("phase", "lgd")
        else:
            phase = "lgd"
    stage_config = f"configs/stage_d_{phase}.yaml"
    parser_default = ["configs/base.yaml", stage_config]
    # Rebuild parser with the phase-appropriate default config.
    parser = base_parser(__doc__, parser_default)
    parser.add_argument(
        "--phase", choices=["lgd", "rag"], default=phase,
        help="LGD (decomposer) or RAG (LGF)",
    )
    args = parser.parse_args()
    phase = args.phase
    cfg = finalize_cfg(args)

    if phase == "lgd":
        try:
            from jaguar.training.stage_d_lgd import stage_d_lgd_run
        except ImportError as exc:
            print(f"[stage_d/lgd] module not available yet: {exc}", file=sys.stderr)
            return 2
        summary = stage_d_lgd_run(cfg, mock=args.mock)
    else:
        try:
            from jaguar.training.stage_d_rag import stage_d_rag_run
        except ImportError as exc:
            print(f"[stage_d/rag] module not available yet: {exc}", file=sys.stderr)
            return 2
        summary = stage_d_rag_run(cfg, mock=args.mock)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
