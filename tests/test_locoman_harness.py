"""LocoMan harness tests (plan P7.3) — pure numpy, local.

All mock outputs are labeled MOCK — pipeline check only, not research
results. The 720-trial enumeration, determinism, protocol loop, energy
criterion, partial credit, and aggregation paths are exercised here;
real dynamics (Isaac Sim/G1) are a server-side adapter (TODO §8.4).
"""

from __future__ import annotations

import numpy as np
import pytest

from jaguar.data.locoman_dataset import CATEGORIES
from jaguar.eval.locoman_harness import (
    MOCK_LABEL,
    LocoManHarness,
    MockDynamics,
    format_leaderboard_row,
)


class DummyPolicy:
    """Minimal protocol-compliant policy (reset/step) for pipeline checks."""

    def __init__(self) -> None:
        self.n_steps = 0
        self.trial = None

    def reset(self, trial: dict) -> None:
        self.trial = trial
        self.n_steps = 0

    def step(self, obs: dict) -> np.ndarray:
        self.n_steps += 1
        assert obs["subgoal_index"] < obs["n_subgoals"]
        return np.zeros((16, 78), dtype=np.float32)


def test_enumeration_720():
    """36 tasks × 20 scenes = 720 unique trials, 6 categories."""
    harness = LocoManHarness(n_scenes=20, seed=0)
    trials = harness.trials()
    assert len(trials) == 720
    assert len({t["trial_id"] for t in trials}) == 720
    assert {t["category"] for t in trials} == set(CATEGORIES)
    for t in trials:
        assert t["instruction"]
        expected = 4 if t["category"] == "long_horizon" else 1
        assert t["n_subgoals"] == expected


def test_n_scenes_scaling():
    """n_scenes scales the protocol linearly."""
    assert len(LocoManHarness(n_scenes=5).trials()) == 180


def test_determinism_same_seed():
    """Same seed → bitwise-identical results across instances."""
    r1 = LocoManHarness(n_scenes=2, seed=7).run_method(DummyPolicy())
    r2 = LocoManHarness(n_scenes=2, seed=7).run_method(DummyPolicy())
    assert r1["overall"] == r2["overall"]
    assert [r["score"] for r in r1["results"]] == [r["score"] for r in r2["results"]]
    assert [r["energies"] for r in r1["results"]] == [
        r["energies"] for r in r2["results"]
    ]


def test_different_seed_differs():
    """Different seeds produce different synthetic outcomes."""
    r1 = LocoManHarness(n_scenes=2, seed=1).run_method(DummyPolicy())
    r2 = LocoManHarness(n_scenes=2, seed=2).run_method(DummyPolicy())
    assert r1["overall"] != r2["overall"]


def test_run_method_protocol_and_aggregation():
    """Full protocol run: 720 trials, 6 categories, overall in [0, 100]."""
    harness = LocoManHarness(n_scenes=20, seed=0)
    res = harness.run_method(DummyPolicy())
    assert res["n_trials"] == 720
    assert set(res["per_category"]) == set(CATEGORIES)
    assert 0.0 <= res["overall"] <= 100.0
    # Overall = mean of the 6 per-category means (6 tasks/category in Base).
    cat_means = [res["per_category"][c] for c in CATEGORIES]
    assert res["overall"] == pytest.approx(float(np.mean(cat_means)))
    assert res["mock"] is True
    assert res["label"] == MOCK_LABEL


def test_partial_credit_long_horizon():
    """Long-Horizon trials produce fractional (partial-credit) scores."""
    harness = LocoManHarness(n_scenes=20, seed=0, tau_energy=1.0)
    res = harness.run_method(DummyPolicy())
    lh = [r for r in res["results"] if r["category"] == "long_horizon"]
    assert len(lh) == 120
    fractional = [r for r in lh if 0 < r["n_success"] < r["n_subgoals"]]
    assert fractional, "expected at least one partially-completed LH trial"
    for r in fractional:
        assert r["score"] == pytest.approx(100.0 * r["n_success"] / r["n_subgoals"])


def test_tau_bounds():
    """tau=+inf → all succeed (100); tau=-inf → all fail (0)."""
    hi = LocoManHarness(n_scenes=2, tau_energy=1e9).run_method(DummyPolicy())
    lo = LocoManHarness(n_scenes=2, tau_energy=-1e9).run_method(DummyPolicy())
    assert hi["overall"] == pytest.approx(100.0)
    assert lo["overall"] == pytest.approx(0.0)


def test_energy_criterion_sanity():
    """MockDynamics energy is finite, non-negative, and threshold-consistent."""
    dynamics = MockDynamics(seed=0, tau=1.0)
    trial = {"trial_id": "lb_01_s00", "category": "lower_body"}
    outcome = dynamics.run_subgoal(trial, 0)
    assert np.isfinite(outcome.energy) and outcome.energy >= 0.0
    assert outcome.success == (outcome.energy < 1.0)
    # Deterministic per (seed, trial, subgoal).
    again = dynamics.run_subgoal(trial, 0)
    assert again.energy == outcome.energy


def test_real_mode_raises():
    """mock_dynamics=False raises the §8.4 adapter-point error on execution."""
    harness = LocoManHarness(mock_dynamics=False)
    trials = harness.trials()  # enumeration still works
    assert len(trials) == 720
    with pytest.raises(NotImplementedError, match="Isaac Sim"):
        harness.run_method(DummyPolicy(), trials[:2])


def test_leaderboard_row_format():
    """Leaderboard row: method + 6 category columns + Overall."""
    res = LocoManHarness(n_scenes=2).run_method(DummyPolicy())
    row = format_leaderboard_row("jaguar_mock", res)
    assert row.startswith("| jaguar_mock |")
    assert row.count("|") == 9  # 6 categories + overall + leading/trailing
    assert row.endswith(f"{res['overall']:.2f} |")


def test_script_protocol_compatibility():
    """The reset/step protocol used by scripts/run_eval_locoman.py works."""
    harness = LocoManHarness(n_scenes=1, seed=0)
    trial = harness.trials()[0]
    policy = DummyPolicy()
    result = harness.score_trial(policy, trial)
    assert policy.n_steps == trial["n_subgoals"]
    assert result["action_shapes"] == [(16, 78)] * trial["n_subgoals"]
