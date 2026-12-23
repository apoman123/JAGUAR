#!/usr/bin/env python3
"""Run JAGUAR Stage S — sub-task segmentation + reference latent bank
(proposal §7 Stage S). Usage:
    python scripts/run_stage_s.py [--mock] [--set reference_bank.qc_n=200]

Outputs (under training.output_dir/stage_s by default): reference bank HF
datasets dirs (save_to_disk; npz retired — W4/P10.6), held-out split, QC
sheet json, summary. ``--max-trajs`` caps trajectories for pilots.
Segmentation quality guard: human QC (kappa >= 0.7) — automatic
segmentation is the weakest link (§7 Stage S).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import REPO_ROOT, base_parser, finalize_cfg  # noqa: E402


def main() -> int:
    parser = base_parser(
        __doc__, ["configs/base.yaml", "configs/stage_s.yaml"]
    )
    parser.add_argument(
        "--max-trajs", type=int, default=None,
        help="cap trajectories processed (pilot guard; None = all)",
    )
    args = parser.parse_args()
    cfg = finalize_cfg(args)
    try:
        from jaguar.data.stage_s import (
            build_reference_bank_from_dataset,
            save_stage_s_outputs,
        )
    except ImportError as exc:
        print(f"[stage_s] module not available yet: {exc}", file=sys.stderr)
        return 2

    result = build_reference_bank_from_dataset(cfg, max_trajs=args.max_trajs)
    out_dir = Path(
        cfg.get("training.output_dir", "outputs"),
        "stage_s",
    )
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    paths = save_stage_s_outputs(result, out_dir)
    print(
        {
            "n_trajectories": result["n_trajectories"],
            "n_segments": result["n_segments"],
            "encoder_mock": result["encoder_mock"],
            "outputs": paths,
        }
    )
    if result["encoder_mock"]:
        print("MOCK — pipeline check only, not research results")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
