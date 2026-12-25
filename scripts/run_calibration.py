#!/usr/bin/env python3
"""Run the JAGUAR threshold-calibration pilot (plan P11.5/R7; proposal §8.11).

Rebuilds the Stage-C J1 stack from a checkpoint bundle, collects the four
gate signals (energy / feasibility / ensemble variance / bank NN distance)
on held-out real LocoMan windows and writes a report with quantile
distributions plus **proposed** thresholds — every proposal is marked
``【proposed — pending review】`` and NOTHING is auto-locked (the R6
pre-registration lock is a separate human-reviewed step).

Pass-2 tooling (plan P12.5/F4) — additive flags, defaults keep R7 behaviour:

- Energy-weights override: ``--set eval.calibration.energy_weights_override.lam=2.0``
  (also ``.mu`` / ``.nu`` / ``.dist``; per-key). Precedence: **explicit
  override > bundle metadata snapshot > config > default** — this closes the
  pass-1 gap where the bundle-wins rule made ``--set models.energy.*``
  ineffective. The report records which layer won each key
  (``energy_weights_sources``).
- ``--sweep-weights``: (λ, μ, ν) sensitivity sweep over the SAME collected
  windows (default grid ``{0.5, 1.0, 2.0}³``; override with
  ``--set eval.calibration.sweep_weights=0.5,1.0,2.0`` or a per-axis dict
  ``--set eval.calibration.sweep_weights.mu=0.25,1.0``). Adds the
  ``weight_sensitivity`` report section: per-group energy distribution
  stats + discriminability (p95/p50 ratio, std/mean, tail mass above the
  base-run τ_e p90 candidate and above the 【目標】 placeholder).
- ``--window-stride N``: deterministic subsampling — keep every N-th
  selected window (window-level stability approximation).
- ``--bootstrap N``: window-level bootstrap of the proposed candidates
  (N ≥ 2 resamples; the run ``--seed`` controls the resample RNG — the
  §8.11 ≥3-seeds protocol's window-level approximation). Adds the
  ``bootstrap_stability`` report section.

Usage:
    # server (real): .venv-torch/bin/python scripts/run_calibration.py \
    #     --ckpt outputs/stage_c/best.pt --bank outputs/stage_s/reference_bank \
    #     --max-windows 200 --set data.root=/path/to/locoman \
    #     --set representation.weights_path=weights/vjepa2-vitl-fpc64-256
    # server (pass-2): same + --sweep-weights --window-stride 2 --bootstrap 200
    #     --set eval.calibration.energy_weights_override.lam=0.5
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
    # -- pass-2 (P12.5/F4) additive flags --------------------------------
    parser.add_argument(
        "--sweep-weights", action="store_true",
        help="(λ,μ,ν) sensitivity sweep on the same windows; grid via "
             "--set eval.calibration.sweep_weights=... (default 0.5,1.0,2.0 "
             "per axis). Adds the weight_sensitivity report section.",
    )
    parser.add_argument(
        "--window-stride", type=int, default=1,
        help="deterministic window subsampling: keep every N-th selected "
             "window (default: %(default)s = all)",
    )
    parser.add_argument(
        "--bootstrap", type=int, default=0,
        help="window-level bootstrap resamples for the proposed candidates "
             "(0=off, >=2; run --seed controls the resample RNG). Adds the "
             "bootstrap_stability report section.",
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
        window_stride=int(args.window_stride),
        sweep_weights=bool(args.sweep_weights),
        n_boot=int(args.bootstrap),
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
    ew = report.get("energy_weights", {})
    esrc = report.get("energy_weights_sources", {})
    print(
        "energy weights (resolved; 显式 override > bundle > config > default): "
        + "  ".join(
            f"{k}={ew.get(k)}[{esrc.get(k, '?')}]"
            for k in ("lam", "mu", "nu", "dist")
        )
    )
    if report.get("window_stride", 1) > 1:
        print(f"window_stride={report['window_stride']} (deterministic subsampling)")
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
    # -- pass-2 摘要 sections ----------------------------------------------
    ws = report.get("weight_sensitivity")
    if ws:
        def _fmt(v, spec=".4g"):
            return format(v, spec) if isinstance(v, (int, float)) else "—"

        print("-" * 72)
        print(
            f"WEIGHT SENSITIVITY sweep 【{ws['status']}】 (NOT locked) — "
            f"{ws['n_groups']} groups on {ws['n_windows']} windows; "
            f"grid lam={ws['grid']['lam']} mu={ws['grid']['mu']} nu={ws['grid']['nu']}"
        )
        print(f"  base τ_e p90 candidate={_fmt(ws['base_tau_e_p90_candidate'])}  "
              f"【目標】placeholder tau_e={ws['placeholder_tau_e']}")
        for g in ws["groups"]:
            w = g["weights"]
            d = g["discriminability"]
            star = " *base*" if g.get("is_base_weights") else ""
            qs = g["energy"]["quantiles"]
            print(
                f"  lam={w['lam']:<4g} mu={w['mu']:<4g} nu={w['nu']:<4g}{star:<7} "
                f"mean={_fmt(g['energy']['mean'])}  p50={_fmt(qs['p50'])}  "
                f"p95={_fmt(qs['p95'])}  p95/p50={_fmt(d['p95_p50_ratio'])}  "
                f"std/mean={_fmt(d['std_over_mean'])}  "
                f"tail>p90base={_fmt(d['tail_mass_above_base_tau_e_p90'], '.3f')}  "
                f"tail>tau_e(1.0)={_fmt(d['tail_mass_above_placeholder_tau_e'], '.3f')}"
            )
        print(f"  note: {ws['note_nu_inert']}")
    bs = report.get("bootstrap_stability")
    if bs:
        print("-" * 72)
        print(
            f"BOOTSTRAP STABILITY 【{bs['status']}】 (NOT locked) — "
            f"{bs['n_boot']} resamples x {bs['n_windows']} windows (seed={bs['seed']})"
        )
        for name, entry in bs["candidates"].items():
            if entry.get("mean") is None:
                print(f"  {name:<12} — (no valid resample draws)")
                continue
            qs = entry.get("quantiles", {})
            print(
                f"  {name:<12} mean={entry['mean']:.4g}  std={_fmt(entry['std'])}  "
                + "  ".join(f"{k}={v:.4g}" for k, v in qs.items() if v is not None)
            )
        print("  (window-level approximation of the §8.11 ≥3-seeds protocol — "
              "does NOT replace multi-seed reruns)")
    print("-" * 72)
    print("human review checklist:")
    for item in report["human_review_checklist"]:
        print(f"  - {item}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())