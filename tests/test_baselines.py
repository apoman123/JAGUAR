"""Baseline registry tests (plan P7.4).

Pins the §8.2 vendor-reported numbers AND the paper-table column mapping:
the weighted Overall reconstruction (task counts 22/23/25/15/23/13 = 121)
must reproduce every paper Overall to <0.011 — this fails loudly if any
category score is mapped to the wrong column.
"""

from __future__ import annotations

import pytest

from jaguar.data.locoman_dataset import CATEGORIES
from jaguar.eval.baselines import (
    BASELINES,
    TASK_COUNT_WEIGHTS,
    score_drift_check,
    weighted_overall,
)


def test_registry_complete_and_honest():
    """6 baselines; full category coverage; vendor-reported notes present."""
    assert len(BASELINES) == 6
    for name, entry in BASELINES.items():
        assert set(entry["categories"]) == set(CATEGORIES), name
        assert "overall" in entry and "source" in entry, name
        assert "vendor-reported" in entry["note"], name
        assert entry["display_name"], name


def test_weighted_reconstruction_pins_column_mapping():
    """Task-count-weighted reconstruction reproduces every paper Overall."""
    for name, entry in BASELINES.items():
        recon = weighted_overall(entry["categories"])
        assert abs(recon - entry["overall"]) < 0.011, (
            f"{name}: weighted recon {recon:.3f} != paper {entry['overall']}"
        )


def test_weights_sum_to_121():
    """Category task counts sum to the full LocoMan suite (§8.1)."""
    assert sum(TASK_COUNT_WEIGHTS.values()) == 121
    assert set(TASK_COUNT_WEIGHTS) == set(CATEGORIES)


def test_specific_paper_numbers():
    """Spot-check headline numbers against proposal §8.2."""
    assert BASELINES["wb_wam"]["overall"] == 62.95
    assert BASELINES["wb_wam"]["categories"]["long_horizon"] == 42.04
    assert BASELINES["wb_wam"]["categories"]["postural"] == 51.00
    assert BASELINES["pi0.5"]["overall"] == 48.02
    assert BASELINES["gr00t_n1.7"]["overall"] == 48.88
    assert BASELINES["psi0"]["categories"]["postural"] == 11.00
    assert BASELINES["psi0"]["categories"]["bimanual"] == 8.70
    assert BASELINES["motion_wam"]["overall"] == 37.20
    assert BASELINES["open_wam"]["overall"] == 30.85


def test_drift_check_within_and_beyond_tol():
    """Drift verdicts respect the tolerance (default 2.0 score points)."""
    ok = score_drift_check(63.5, "wb_wam")
    assert ok["within_tol"] is True
    assert ok["drift"] == pytest.approx(0.55)
    assert ok["tol"] == 2.0

    bad = score_drift_check(50.0, "wb_wam")
    assert bad["within_tol"] is False
    assert bad["drift"] == pytest.approx(-12.95)

    exact = score_drift_check(62.95, "wb_wam", tol=0.0)
    assert exact["within_tol"] is True

    wide = score_drift_check(60.0, "wb_wam", tol=5.0)
    assert wide["within_tol"] is True


def test_drift_check_unknown_baseline():
    """Unknown baseline names raise KeyError with the known list."""
    with pytest.raises(KeyError, match="no_such_method"):
        score_drift_check(50.0, "no_such_method")
