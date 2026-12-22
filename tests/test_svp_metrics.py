"""Known-answer local tests for the SVP metric suite M1–M8 (proposal §8.13).

Pure numpy with deterministic synthetic latents — no torch, no server, no
simulation harness. Known answers are computed by hand or by an independent
naive loop implementation of the §2 distance convention.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from jaguar.eval.svp_metrics import (
    latent_distance,
    m1_manifold_nn,
    m2_demo_match,
    m3_gfs_reach,
    m4_sim_render,
    m5_energy_calibration,
    m6_diversity_coverage,
    m7_condition_sensitivity,
    m8_progress_monotonicity,
    pairwise_latent_distances,
    rank_auc,
)

# Small patch/dim sizes keep the known-answer arithmetic hand-checkable.
P, D = 4, 3


def test_no_torch_dependency():
    """The eval stack must import with torch blocked (pure-numpy contract).

    Subprocess isolation keeps the check meaningful when torch IS installed
    (a shared pytest session may legitimately import torch for other tests).
    """
    import os
    import subprocess
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    src = str(repo_root / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import jaguar.eval; "
        "assert sys.modules['torch'] is None, 'eval stack imported torch'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# §2 canonical conventions
# ---------------------------------------------------------------------------


def test_latent_distance_convention():
    """latent_distance = mean over patches of per-patch L2 (§2)."""
    z1 = np.zeros((P, D))
    z2 = np.zeros((P, D))
    z2[0] = np.array([3.0, 4.0, 0.0])  # per-patch L2 = 5 on patch 0, else 0
    assert latent_distance(z1, z2) == pytest.approx(5.0 / P)
    # Region-aware: one-hot weight on patch 0 → distance = 5.0.
    w = np.zeros(P)
    w[0] = 1.0
    assert latent_distance(z1, z2, region_weights=w) == pytest.approx(5.0)


def test_pairwise_diagonal_matches_paired():
    """pairwise_latent_distances diagonal == paired_latent_distances."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, P, D))
    pw = pairwise_latent_distances(a, a)
    assert np.allclose(np.diag(pw), latent_distance(a[0], a[0]))
    assert np.allclose(pw, pw.T)


def test_pairwise_chunked_path_matches_exact():
    """The memory-safe chunked kernel matches the exact path (tol 1e-6)."""
    import jaguar.eval.svp_metrics as svm

    rng = np.random.default_rng(0)
    a = rng.normal(size=(9, P, D))
    b = rng.normal(size=(7, P, D))
    exact = svm.pairwise_latent_distances(a, b)
    saved = svm._EXACT_BUDGET
    try:
        svm._EXACT_BUDGET = 0  # force the chunked squared-distance path
        chunked = svm.pairwise_latent_distances(a, b)
    finally:
        svm._EXACT_BUDGET = saved
    assert np.allclose(exact, chunked, atol=1e-6)


def test_rank_auc_known_answers():
    """rank_auc: separable → 1.0, reversed → 0.0, ties → 0.5, mixed → exact."""
    assert rank_auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == pytest.approx(1.0)
    assert rank_auc(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == pytest.approx(0.0)
    assert rank_auc(np.array([2.0, 2.0]), np.array([2.0, 2.0])) == pytest.approx(0.5)
    # pos=[3,2], neg=[1,3]: pairs (3,1)+, (3,3)=, (2,1)+, (2,3)−
    # → (2 wins + 0.5·1 tie) / 4 = 0.625.
    assert rank_auc(np.array([3.0, 2.0]), np.array([1.0, 3.0])) == pytest.approx(0.625)
    with pytest.raises(ValueError):
        rank_auc(np.array([]), np.array([1.0]))


# ---------------------------------------------------------------------------
# M1 — manifold NN distance + τ_95
# ---------------------------------------------------------------------------


def _manual_tau95(bank: np.ndarray) -> float:
    """Independent naive-loop reference for the real-to-real τ_95."""
    m = len(bank)
    dists = np.full((m, m), np.inf)
    for i in range(m):
        for j in range(m):
            if i != j:
                dists[i, j] = np.linalg.norm(bank[i] - bank[j], axis=-1).mean()
    return float(np.percentile(dists.min(axis=1), 95))


def test_m1_generated_eq_bank_known_answer():
    """generated == bank → every d_nn = 0 and within-τ_95 rate = 1.0."""
    rng = np.random.default_rng(1)
    bank = rng.normal(size=(8, P, D))
    out = m1_manifold_nn(bank, bank)
    assert np.allclose(out["d_nn"], 0.0)
    assert out["within_tau95_rate"] == pytest.approx(1.0)
    # τ_95 matches the independent naive-loop computation.
    assert out["tau_95"] == pytest.approx(_manual_tau95(bank))


def test_m1_far_goals_fail_and_shapes():
    """Far generated goals drop the within-τ_95 rate; degenerate banks raise."""
    rng = np.random.default_rng(2)
    bank = rng.normal(size=(8, P, D))
    far = bank + 100.0
    out = m1_manifold_nn(far, bank)
    assert out["within_tau95_rate"] == pytest.approx(0.0)
    assert out["d_nn"].shape == (8,)
    with pytest.raises(ValueError):
        m1_manifold_nn(rng.normal(size=(3, P, D)), bank[:1])  # bank < 2


# ---------------------------------------------------------------------------
# M2 — demo match (within-1σ_demo)
# ---------------------------------------------------------------------------


def _two_type_refs(rng: np.random.Generator, n_per_type: int = 4):
    """Well-separated two-type reference sets (types ~10 apart)."""
    base_a = rng.normal(size=(n_per_type, P, D))
    refs = {"pick": base_a, "place": base_a + 10.0}
    return refs


def test_m2_perfect_match_rate_one():
    """Generated goals identical to references → within-1σ rate = 1.0."""
    rng = np.random.default_rng(3)
    refs = _two_type_refs(rng)
    gen = np.concatenate([refs["pick"], refs["place"]], axis=0)
    sigma = {"pick": 1.0, "place": 1.0}
    out = m2_demo_match(gen, refs, sigma)
    assert out["within_1sigma_rate"] == pytest.approx(1.0)
    assert out["per_type"]["pick"]["within_1sigma_rate"] == pytest.approx(1.0)
    assert out["per_type"]["place"]["within_1sigma_rate"] == pytest.approx(1.0)
    assert out["per_type"]["pick"]["n_assigned"] == 4


def test_m2_mismatched_goals_rate_zero():
    """Goals shifted far beyond σ_demo → within-1σ rate = 0.0."""
    rng = np.random.default_rng(4)
    refs = _two_type_refs(rng)
    gen = np.concatenate([refs["pick"], refs["place"]], axis=0) + 5.0
    sigma = {"pick": 1.0, "place": 1.0}
    out = m2_demo_match(gen, refs, sigma)
    assert out["within_1sigma_rate"] == pytest.approx(0.0)


def test_m2_missing_sigma_raises():
    """σ_demo must cover every reference type."""
    rng = np.random.default_rng(5)
    refs = _two_type_refs(rng, n_per_type=2)
    gen = refs["pick"]
    with pytest.raises(KeyError):
        m2_demo_match(gen, refs, {"pick": 1.0})


# ---------------------------------------------------------------------------
# M5 — energy-reality calibration (ECE + AUC)
# ---------------------------------------------------------------------------


def test_m5_known_answer_ece_and_auc():
    """Hand-computed ECE = 0.15 and AUC = 1.0 on a 4-point example."""
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    labels = np.array([1, 1, 0, 0])
    out = m5_energy_calibration(scores, labels, n_bins=10)
    # bins: 0.9→|0.9−1|=0.1, 0.8→0.2, 0.2→0.2, 0.1→0.1; each weight 1/4.
    assert out["ece"] == pytest.approx(0.15)
    assert out["auc"] == pytest.approx(1.0)


def test_m5_perfectly_calibrated_zero_ece():
    """Perfect calibration → ECE = 0; AUC = 1 on separable scores."""
    out = m5_energy_calibration(np.array([1.0, 0.0]), np.array([1, 0]), n_bins=10)
    assert out["ece"] == pytest.approx(0.0)
    assert out["auc"] == pytest.approx(1.0)


def test_m5_single_class_raises():
    """AUC is undefined when only one class is present."""
    with pytest.raises(ValueError):
        m5_energy_calibration(np.array([0.5, 0.6]), np.array([1, 1]))


# ---------------------------------------------------------------------------
# M6 — diversity / reverse-NN coverage
# ---------------------------------------------------------------------------


def test_m6_coverage_known_answers():
    """generated == bank → coverage 1.0; far goals → 0.0; empty → 0.0."""
    rng = np.random.default_rng(6)
    bank = rng.normal(size=(10, P, D))
    out = m6_diversity_coverage(bank, bank)
    assert out["reverse_nn_coverage"] == pytest.approx(1.0)
    assert out["mean_reverse_nn_distance"] == pytest.approx(0.0)

    far = bank + 100.0
    out_far = m6_diversity_coverage(far, bank)
    assert out_far["reverse_nn_coverage"] == pytest.approx(0.0)

    out_empty = m6_diversity_coverage(np.zeros((0, P, D)), bank)
    assert out_empty["reverse_nn_coverage"] == pytest.approx(0.0)
    assert out_empty["mean_reverse_nn_distance"] == float("inf")


# ---------------------------------------------------------------------------
# M7 — condition sensitivity (region-shift accuracy)
# ---------------------------------------------------------------------------


def test_m7_condition_sensitivity_known_answers():
    """Identical goals → 0.0 (no response); large shift → 1.0."""
    rng = np.random.default_rng(7)
    goals_a = rng.normal(size=(16, P, D))
    # No condition shift: goals do not move → accuracy 0.0.
    out_same = m7_condition_sensitivity(goals_a, goals_a.copy())
    assert out_same["region_shift_accuracy"] == pytest.approx(0.0)
    # Large condition shift (>> within-condition spread) → accuracy 1.0.
    goals_b = goals_a + 5.0
    out_shift = m7_condition_sensitivity(goals_a, goals_b, shift_desc={"field": "subtask", "from": "cup", "to": "bowl"})
    assert out_shift["region_shift_accuracy"] == pytest.approx(1.0)
    assert out_shift["shift_desc"] == {"field": "subtask", "from": "cup", "to": "bowl"}
    with pytest.raises(ValueError):
        m7_condition_sensitivity(goals_a, goals_a[:8])


# ---------------------------------------------------------------------------
# M8 — progress monotonicity + stall flag
# ---------------------------------------------------------------------------


def test_m8_monotone_decreasing():
    """Strictly decreasing history → monotonicity 1.0, stall False."""
    hist = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    out = m8_progress_monotonicity(hist)
    assert out["monotonicity"] == pytest.approx(1.0)
    assert out["stall"] is False


def test_m8_rising_and_stalled_stall_true():
    """Rising and flat histories → stall True (no net recent decrease)."""
    rising = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    out_r = m8_progress_monotonicity(rising)
    assert out_r["monotonicity"] == pytest.approx(0.0)
    assert out_r["stall"] is True

    flat = np.full(10, 5.0)
    out_f = m8_progress_monotonicity(flat)
    assert out_f["monotonicity"] == pytest.approx(0.0)
    assert out_f["stall"] is True


def test_m8_mixed_series_partial_monotonicity():
    """Partial decrease → monotonicity between 0 and 1."""
    hist = np.array([5.0, 4.0, 6.0, 3.0, 2.0])  # 3 of 4 steps decrease
    out = m8_progress_monotonicity(hist)
    assert out["monotonicity"] == pytest.approx(0.75)


def test_m8_insufficient_history_honest_nan():
    """T < 2 → monotonicity NaN (undefined), stall False — not faked as 1.0."""
    out = m8_progress_monotonicity(np.array([3.0]))
    assert np.isnan(out["monotonicity"])
    assert out["stall"] is False


# ---------------------------------------------------------------------------
# M3 / M4 — simulation-harness stubs
# ---------------------------------------------------------------------------


def test_m3_m4_stubs_raise_not_implemented():
    """M3/M4 require the sim harness — honest stubs, not silent fakes."""
    with pytest.raises(NotImplementedError, match="需仿真 harness"):
        m3_gfs_reach()
    with pytest.raises(NotImplementedError, match="需仿真 harness"):
        m4_sim_render()