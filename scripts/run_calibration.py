#!/usr/bin/env python3
"""Run the JAGUAR threshold-calibration pilot (plan P11.5/R7; proposal §8.11).

Rebuilds the Stage-C J1 stack from a checkpoint bundle, collects the four
gate signals (energy / feasibility / ensemble variance / bank NN distance)
on held-out real LocoMan windows and writes a report with quantile
distributions plus **proposed** thresholds — every proposal is marked
``【proposed — pending review】`` and NOTHING is auto-locked (the R6
pre-registration lock is a separate human-reviewed step).

Usage:
    # server (real): .venv-torch/bin/python scripts/run_calibration.py \
    #     --ckpt outputs/stage_c/best.pt --bank outputs/stage_s/reference_bank \
    #     --max-windows 200 --set data.root=/path/to/locoman \
    #     --set representation.weights_path=weights/vjepa2-vitl-fpc64-256
    # local (mock, no torch needed): .venv/bin/python scripts/run_calibration.py --mock
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import REPO_ROOT, base_parser, finalize_cfg  # noqa: E402

#: 报告默认落盘位置（不写 config/README——诚实纪律，proposal §8.11）。
REPORT_REL = Path("outputs/calibration/calibration_report.json")


def main() -> int:
    parser = base_parser(
        __doc__, ["configs/base.yaml", "configs/eval_locoman.yaml"]
    )
    parser.add_argument(
        "--ckpt", default="outputs/stage_c/best.pt",
        help="Stage-C checkpoint bundle (default: %(default)s)",
    )
    parser.add_argument(
        "--bank", default="outputs/stage_s/reference_bank",
        help="Stage-S reference bank directory (default: %(default)s)",
    )
    parser.add_argument(
        "--max-windows", type=int, default=200,
        help="cap on calibration windows (default: %(default)s)",
    )
    parser.add_argument(
        "--out", default=str(REPORT_REL),
        help="report destination (default: %(default)s, repo-root relative)",
    )
    args = parser.parse_args()
    cfg = finalize_cfg(args)

    try:
        from jaguar.eval.calibration import MOCK_LABEL, run_calibration
    except ImportError as exc:  # pragma: no cover — module always present
        print(f"[calibration] module not available: {exc}", file=sys.stderr)
        return 2

    ckpt = None if args.mock else str(
        Path(args.ckpt) if Path(args.ckpt).is_absolute() else REPO_ROOT / args.ckpt
    )
    bank = str(Path(args.bank) if Path(args.bank).is_absolute() else REPO_ROOT / args.bank)
    seed = int(cfg.get("seed", cfg.get("training.seed", 0)) or 0)

    report = run_calibration(
        cfg,
        ckpt_path=ckpt,
        bank_dir=bank,
        encoder=None,  # real path builds the frozen encoder from cfg
        max_windows=int(args.max_windows),
        seed=seed,
        mock=bool(args.mock),
    )

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)

    # -- 人类可读摘要（诚实标注：proposed / MOCK）--------------------------
    print("=" * 72)
    if report.get("mock"):
        print(f"!! {MOCK_LABEL}")
    print(f"threshold calibration report -> {out_path}")
    print(f"status: {report['status']}")
    print(
        f"windows={report['n_windows']}  bank_refs={report['n_bank_refs']}  "
        f"dims={report['dims']}  held_out_trajectories={report['held_out_trajectories']}"
    )
    print("-" * 72)
    print("signal distributions (held-out windows):")
    for name, entry in report["signals"].items():
        if not isinstance(entry, dict):
            continue
        if "quantiles" in entry:
            qs = entry.get("quantiles", {})
            mean = entry.get("mean")
            std = entry.get("std")
            head = f"n={entry.get('count')}"
            if mean is not None:
                head += f" mean={mean:.4g} std={std:.4g}"
            print(
                f"  {name:<14} {head}  "
                + "  ".join(f"{k}={v:.4g}" for k, v in qs.items() if v is not None)
            )
        elif any(isinstance(v, dict) and "quantiles" in v for v in entry.values()):
            for col, col_entry in entry.items():
                if not isinstance(col_entry, dict):
                    continue
                qs = col_entry.get("quantiles", {})
                print(
                    f"  {name}.{col:<22} n={col_entry.get('count')}  "
                    + "  ".join(f"{k}={v:.4g}" for k, v in qs.items() if v is not None)
                )
        else:
            print(f"  {name:<14} {entry}")
    print("-" * 72)
    print("PROPOSED thresholds 【proposed — pending review】 (NOT locked):")
    for gate, prop in report["proposed_thresholds"].items():
        cands = prop.get("candidates") or {}
        cand_str = ", ".join(
            f"{k}={v:.4g}" for k, v in cands.items() if v is not None
        )
        ph = prop.get("current_placeholder")
        ph_str = f"【目標】placeholder={ph}" if ph is not None else "no placeholder"
        print(f"  {gate:<34} [{prop['status']}]  candidates: {cand_str or '—'}  ({ph_str})")
    print("-" * 72)
    print("human review checklist:")
    for item in report["human_review_checklist"]:
        print(f"  - {item}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
