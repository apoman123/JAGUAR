"""LocoMan baseline registry (proposal §8.2 — LocoMan paper Table 3 scores).

Honesty discipline (§12.3): every number here is vendor-reported
(paper/leaderboard) — NOT a same-benchmark rerun by us.
:func:`score_drift_check` flags protocol/eval mismatches when we do rerun.

Column-mapping note: the paper table's column order is (Lower-Body,
Postural, Whole-Body Coord., Upper-Body, Bimanual, Long-Horizon), which
differs from the registry's canonical CATEGORIES order (lower_body,
upper_body, postural, whole_body, bimanual, long_horizon). The mapping
below is verified by task-count-weighted Overall reconstruction (weights
per §8.1: lower_body 22, upper_body 23, postural 25, whole_body 15,
bimanual 23, long_horizon 13; total 121 tasks) — see
tests/test_baselines.py, which pins every baseline's Overall to <0.011.
"""

from __future__ import annotations

from typing import Optional

__all__ = [
    "BASELINES",
    "TASK_COUNT_WEIGHTS",
    "score_drift_check",
    "weighted_overall",
]

# Task counts per category (proposal §8.1; total 121 = full LocoMan suite).
TASK_COUNT_WEIGHTS = {
    "lower_body": 22,
    "upper_body": 23,
    "postural": 25,
    "whole_body": 15,
    "bimanual": 23,
    "long_horizon": 13,
}

_VENDOR_NOTE = (
    "vendor-reported (LocoMan paper Table 3) — not a same-benchmark "
    "rerun (§12.3)"
)

BASELINES = {
    "pi0.5": {
        "display_name": "π0.5",
        "type": "VLA",
        "overall": 48.02,
        "categories": {
            "lower_body": 75.45,
            "upper_body": 58.26,
            "postural": 39.20,
            "whole_body": 40.00,
            "bimanual": 42.61,
            "long_horizon": 19.28,
        },
        "source": "LocoMan paper Table 3 (arXiv:2612.01678)",
        "note": _VENDOR_NOTE,
    },
    "gr00t_n1.7": {
        "display_name": "GR00T N1.7",
        "type": "VLA",
        "overall": 48.88,
        "categories": {
            "lower_body": 87.50,
            "upper_body": 53.26,
            "postural": 38.20,
            "whole_body": 31.00,
            "bimanual": 42.61,
            "long_horizon": 28.03,
        },
        "source": "LocoMan paper Table 3 (arXiv:2612.01678; GR00T N1 arXiv:2503.14734)",
        "note": _VENDOR_NOTE,
    },
    "psi0": {
        "display_name": "Ψ0 (Psi0, RSS'26)",
        "type": "VLA (egocentric pretraining)",
        "overall": 27.28,
        "categories": {
            "lower_body": 80.23,
            "upper_body": 25.87,
            "postural": 11.00,
            "whole_body": 22.33,
            "bimanual": 8.70,
            "long_horizon": 10.08,
        },
        "source": "LocoMan paper Table 3 (arXiv:2612.01678)",
        "note": _VENDOR_NOTE,
    },
    "motion_wam": {
        "display_name": "MotionWAM",
        "type": "dual-DiT WAM",
        "overall": 37.20,
        "categories": {
            "lower_body": 71.36,
            "upper_body": 36.52,
            "postural": 24.80,
            "whole_body": 34.67,
            "bimanual": 32.83,
            "long_horizon": 15.10,
        },
        "source": "LocoMan paper Table 3 (arXiv:2606.09215)",
        "note": _VENDOR_NOTE,
    },
    "open_wam": {
        "display_name": "OpenWAM",
        "type": "composable WAM framework",
        "overall": 30.85,
        "categories": {
            "lower_body": 79.09,
            "upper_body": 32.39,
            "postural": 11.80,
            "whole_body": 24.67,
            "bimanual": 17.83,
            "long_horizon": 13.32,
        },
        "source": "LocoMan paper Table 3 (openwam.stanford.edu)",
        "note": _VENDOR_NOTE,
    },
    "wb_wam": {
        "display_name": "WB-WAM (current scoring SOTA)",
        "type": "video-generation WAM + whole-body supervision",
        "overall": 62.95,
        "categories": {
            "lower_body": 85.68,
            "upper_body": 73.91,
            "postural": 51.00,
            "whole_body": 55.67,
            "bimanual": 59.78,
            "long_horizon": 42.04,
        },
        "source": "LocoMan paper Table 3 (arXiv:2609.34199)",
        "note": _VENDOR_NOTE,
    },
}


def weighted_overall(categories: dict, weights: Optional[dict] = None) -> float:
    """Reconstruct Overall from per-category scores via task-count weights.

    Args:
        categories: Per-category scores keyed by CATEGORIES names.
        weights: Task counts per category; defaults to
            :data:`TASK_COUNT_WEIGHTS`.

    Returns:
        Weighted Overall (0–100 scale).
    """
    w = weights if weights is not None else TASK_COUNT_WEIGHTS
    total = float(sum(w.values()))
    return float(sum(categories[c] * w[c] for c in w) / total)


def score_drift_check(
    our_score: float, baseline_name: str, tol: Optional[float] = None
) -> dict:
    """Compare a same-benchmark rerun score against a vendor-reported baseline.

    Args:
        our_score: Our rerun Overall score (0–100).
        baseline_name: Key in :data:`BASELINES` (e.g. ``"wb_wam"``).
        tol: Drift tolerance in score points; defaults to 2.0 (mirrors
            configs/eval_locoman.yaml ``eval.drift_tol``).

    Returns:
        Dict with baseline/paper_overall/our_score/drift/within_tol/tol/note.

    Raises:
        KeyError: Unknown baseline name.
    """
    if baseline_name not in BASELINES:
        raise KeyError(
            f"unknown baseline {baseline_name!r}; known: {sorted(BASELINES)}"
        )
    entry = BASELINES[baseline_name]
    tol = 2.0 if tol is None else float(tol)
    drift = float(our_score) - float(entry["overall"])
    return {
        "baseline": baseline_name,
        "paper_overall": float(entry["overall"]),
        "our_score": float(our_score),
        "drift": drift,
        "within_tol": abs(drift) <= tol,
        "tol": tol,
        "note": "vendor-reported reference — drift flags protocol/eval "
        "mismatches (§8.5)",
    }
