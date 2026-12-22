"""Known-answer local tests for the Stage V validator (proposal §8.14).

Covers V.1b R1–R4 known answers, G1/G2 gate evaluation against the
pre-registered thresholds, the failure decision-tree routing strings, and
the V.2 protocol export sheets. Pure numpy, deterministic, no torch.

Honesty checks are first-class: unmet thresholds must never be reported as
passed, and every threshold-bearing output must carry the
"[TARGET] pending pilot calibration" flag.
"""

from __future__ import annotations

import numpy as np
import pytest

from jaguar.eval.stage_v import (
    PREREGISTERED,
    TARGET_STATUS,
    StageValidator,
    gate_evaluation,
    r1_reference_distance_rate,
    r2_rank_test,
    r3_info_nce_accuracy,
    r4_discriminator_auc,
)

P, D = 4, 3
J = 8


# ---------------------------------------------------------------------------
# Pre-registered thresholds (frozen contract values)
# ---------------------------------------------------------------------------


def test_preregistered_values_frozen():
    """PREREGISTERED matches the INTERFACES §4.12 contract exactly."""
    assert PREREGISTERED == {
        "r1_min": 0.70,
        "r2_min": 0.50,
        "r3_min": 0.80,
        "r4_max": 0.65,
        "neg_control_max": 0.30,
    }
    assert TARGET_STATUS == "[TARGET] pending pilot calibration"


# ---------------------------------------------------------------------------
# R1 — reference distance rate
# ---------------------------------------------------------------------------


def test_r1_exact_match_sigma_zero_is_one():
    """generated == held_out_refs with σ_demo=0 → r1 = 1.0 (known answer)."""
    rng = np.random.default_rng(11)
    refs = rng.normal(size=(12, P, D))
    assert r1_reference_distance_rate(refs, refs.copy(), 0.0) == pytest.approx(1.0)
    # Per-pair sigma array broadcast equivalent.
    assert r1_reference_distance_rate(refs, refs.copy(), np.zeros(12)) == pytest.approx(1.0)


def test_r1_mismatch_lowers_rate():
    """Goals shifted far beyond σ_demo → r1 = 0.0; partial shift → partial."""
    rng = np.random.default_rng(12)
    refs = rng.normal(size=(12, P, D))
    far = refs + 50.0
    assert r1_reference_distance_rate(far, refs, 1.0) == pytest.approx(0.0)
    half = refs.copy()
    half[6:] += 50.0
    assert r1_reference_distance_rate(half, refs, 1.0) == pytest.approx(0.5)


def test_r1_shape_and_sigma_validation():
    """Shape mismatch / negative sigma raise ValueError."""
    rng = np.random.default_rng(13)
    refs = rng.normal(size=(5, P, D))
    with pytest.raises(ValueError):
        r1_reference_distance_rate(refs, refs[:3], 1.0)
    with pytest.raises(ValueError):
        r1_reference_distance_rate(refs, refs, -1.0)


def test_r1_region_weights_uniform_equals_plain():
    """Uniform region weights reduce to the plain §2 mean distance."""
    rng = np.random.default_rng(14)
    refs = rng.normal(size=(8, P, D))
    gen = refs + 0.5 * rng.normal(size=(8, P, D))
    for sigma in (1e9, 0.7):  # trivial all-pass and a mixed regime
        plain = r1_reference_distance_rate(gen, refs, sigma)
        uniform = r1_reference_distance_rate(gen, refs, sigma, region_weights=np.ones(P))
        assert plain == pytest.approx(uniform)


# ---------------------------------------------------------------------------
# R2 — rank test
# ---------------------------------------------------------------------------


def test_r2_reference_first_among_generated_is_one():
    """True reference injected as slot 0 among J generated → r2 = 1.0."""
    rng = np.random.default_rng(15)
    n = 20
    refs = rng.normal(size=(n, P, D))
    # Slot 0 = the true reference; slots 1..J−1 = far distractors.
    gen_goals = np.concatenate(
        [refs[:, None, :, :], (refs + 50.0)[:, None, :, :].repeat(J - 1, axis=1)], axis=1
    )
    assert gen_goals.shape == (n, J, P, D)
    assert r2_rank_test(refs, gen_goals) == pytest.approx(1.0)


def test_r2_random_level_approximately_one_over_j():
    """Shuffled protocol (reference NOT in slot 0) → rate ≈ 1/J = 12.5%."""
    rng = np.random.default_rng(16)
    n = 800
    refs = rng.normal(size=(n, P, D))
    # Slot 0 is an independent distractor; the reference appears nowhere.
    gen_goals = rng.normal(size=(n, J, P, D)) + 10.0
    rate = r2_rank_test(refs, gen_goals)
    # Exchangeability: P(slot 0 attains the min) = 1/J exactly per sample;
    # with n=800 the sampling std ≈ 0.012, so ±0.06 is >4σ.
    assert abs(rate - 1.0 / J) < 0.06


def test_r2_validation():
    """Shape mismatches and J<1 raise."""
    rng = np.random.default_rng(17)
    refs = rng.normal(size=(4, P, D))
    with pytest.raises(ValueError):
        r2_rank_test(refs, rng.normal(size=(3, J, P, D)))
    with pytest.raises(ValueError):
        r2_rank_test(refs, rng.normal(size=(4, 0, P, D)))


# ---------------------------------------------------------------------------
# R3 — InfoNCE separability
# ---------------------------------------------------------------------------


def test_r3_perfect_separation_is_one():
    """pos == gen (distance 0) and negatives far → accuracy 1.0."""
    rng = np.random.default_rng(18)
    n, k = 10, 3
    gen = rng.normal(size=(n, P, D))
    positives = gen.copy()
    negatives = gen[:, None, :, :] + 50.0
    assert r3_info_nce_accuracy(gen, positives, negatives) == pytest.approx(1.0)


def test_r3_inverted_separation_is_zero():
    """Negatives closer than positives → accuracy 0.0."""
    rng = np.random.default_rng(19)
    n, k = 10, 3
    gen = rng.normal(size=(n, P, D))
    positives = gen + 50.0
    negatives = gen[:, None, :, :] + 0.1
    assert r3_info_nce_accuracy(gen, positives, negatives) == pytest.approx(0.0)


def test_r3_validation():
    """k<1 and shape mismatch raise."""
    rng = np.random.default_rng(20)
    gen = rng.normal(size=(4, P, D))
    with pytest.raises(ValueError):
        r3_info_nce_accuracy(gen, gen, np.zeros((4, 0, P, D)))
    with pytest.raises(ValueError):
        r3_info_nce_accuracy(gen, gen[:2], rng.normal(size=(4, 2, P, D)))


# ---------------------------------------------------------------------------
# R4 — discriminator AUC (delegates to the §2 rank_auc convention)
# ---------------------------------------------------------------------------


def test_r4_known_answers():
    """Separable → 1.0; reversed → 0.0; all ties → 0.5 (rank_auc §2)."""
    assert r4_discriminator_auc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == pytest.approx(1.0)
    assert r4_discriminator_auc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == pytest.approx(0.0)
    assert r4_discriminator_auc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Gate evaluation: G1/G2 + decision tree + honesty flags
# ---------------------------------------------------------------------------

_ALL_PASS = {"r1": 0.90, "r2": 0.60, "r3": 0.90, "r4": 0.50, "neg_control": 0.10}
_ALL_FAIL = {"r1": 0.30, "r2": 0.20, "r3": 0.40, "r4": 0.95, "neg_control": 0.80}


def test_gate_all_pass_g1_true_with_target_flag():
    """All thresholds met → G1 pass True, but status still carries [TARGET]."""
    out = gate_evaluation(_ALL_PASS)
    assert out["G1"]["pass"] is True
    assert out["status"] == TARGET_STATUS
    assert out["G1"]["checks"]["r1"]["pass"] is True
    # G2 is not evaluated here (needs the sim harness) — honestly None.
    assert out["G2"]["pass"] is None
    assert out["G2"]["evaluated"] is False


def test_gate_failing_results_never_passed():
    """Unmet thresholds → G1 pass False with per-metric failure reasons."""
    out = gate_evaluation(_ALL_FAIL)
    assert out["G1"]["pass"] is False
    assert out["status"] == TARGET_STATUS
    for key in ("r1", "r2", "r3", "r4", "neg_control"):
        assert out["G1"]["checks"][key]["pass"] is False
    assert len(out["G1"]["reasons"]) >= 5


def test_gate_decision_tree_routing_strings():
    """§8.14 routing: R1 low → Stage S first; R3 low → RAG-2; V.2 → fallback."""
    out = gate_evaluation(_ALL_FAIL)
    tree = " | ".join(out["decision_tree"])
    assert "Stage S" in tree  # R1 low → segmentation quality checked FIRST
    assert "RAG-2" in tree  # R3 low → contrastive weight
    assert "fallback" in tree  # V.2 fail → raise fallback weights
    assert "Pivot" in tree or "pause" in tree.lower() or "暂停" in tree


def test_gate_cross_check_d_shortcut_flag():
    """D says real (low AUC) but R1 fails → shortcut cross-check flag."""
    out = gate_evaluation({"r1": 0.30, "r2": 0.60, "r3": 0.90, "r4": 0.40, "neg_control": 0.10})
    tree = " | ".join(out["decision_tree"])
    assert "shortcut" in tree
    assert out["G1"]["pass"] is False  # R1 still fails the gate


def test_gate_missing_metric_not_passed():
    """Unevaluated metrics → honest fail, never a silent pass."""
    out = gate_evaluation({"r1": 0.99})
    assert out["G1"]["pass"] is False
    assert out["G1"]["checks"]["r2"]["evaluated"] is False
    assert out["G1"]["checks"]["r2"]["pass"] is False
    assert any("not evaluated" in r for r in out["G1"]["reasons"])


def test_gate_nested_v1b_v2_extraction():
    """Gate reads metrics nested under v1b / v2 sections."""
    results = {
        "v1b": {"r1": 0.8, "r2": 0.7, "r3": 0.85, "r4": 0.3},
        "v2": {"negative_control": {"satisfaction_rate": 0.05}},
    }
    out = gate_evaluation(results)
    assert out["G1"]["pass"] is True


def test_gate_threshold_override_and_flag():
    """Custom thresholds applied; echoed thresholds carry the [TARGET] flag."""
    out = gate_evaluation({"r1": 0.60, "r2": 0.7, "r3": 0.9, "r4": 0.5, "neg_control": 0.1},
                          thresholds={"r1_min": 0.5})
    assert out["G1"]["pass"] is True
    assert out["thresholds"]["flag"] == TARGET_STATUS


# ---------------------------------------------------------------------------
# StageValidator: V.1 suite, V.1b, V.2 export, report
# ---------------------------------------------------------------------------


def _synthetic_inputs(rng: np.random.Generator, n: int = 12):
    bank = rng.normal(size=(30, P, D))
    gen = bank[:n] + 0.1 * rng.normal(size=(n, P, D))
    refs_by_type = {"pick": bank[:5], "place": bank[5:10]}
    sigma_demo = {"pick": 2.0, "place": 2.0}
    return bank, gen, refs_by_type, sigma_demo


def test_v1_suite_keys_and_status_flag():
    """V.1 calls M1/M2/M6; M7 skipped honestly without shifted goals."""
    rng = np.random.default_rng(21)
    bank, gen, refs_by_type, sigma_demo = _synthetic_inputs(rng)
    v = StageValidator()
    out = v.v1_suite(gen, bank, refs_by_type, sigma_demo)
    assert {"m1", "m2", "m6", "m7", "status"} <= set(out)
    assert out["status"] == TARGET_STATUS
    assert "d_nn" in out["m1"] and "tau_95" in out["m1"]
    assert "within_1sigma_rate" in out["m2"]
    assert "reverse_nn_coverage" in out["m6"]
    assert out["m7"]["skipped"] is True  # no goals_b provided
    # V.1 targets carry the [TARGET] flag.
    assert out["v1_targets"]["m2_within_1sigma_rate_min"]["flag"] == TARGET_STATUS


def test_v1_suite_with_shifted_goals_computes_m7():
    """Providing goals_b enables M7 region-shift accuracy."""
    rng = np.random.default_rng(22)
    bank, gen, refs_by_type, sigma_demo = _synthetic_inputs(rng)
    v = StageValidator()
    goals_b = gen + 5.0
    out = v.v1_suite(gen, bank, refs_by_type, sigma_demo, goals_b=goals_b)
    assert "skipped" not in out["m7"]
    assert out["m7"]["region_shift_accuracy"] == pytest.approx(1.0)


def test_v1b_known_answers_and_flag():
    """V.1b end-to-end on the known-answer construction → R1=R2=R3=1.0."""
    rng = np.random.default_rng(23)
    n = 12
    gen = rng.normal(size=(n, P, D))
    gen_goals_J = np.concatenate(
        [gen[:, None], (gen + 50.0)[:, None].repeat(J - 1, axis=1)], axis=1
    )
    positives = gen.copy()
    negatives = gen[:, None] + 50.0
    scores_real = np.array([1.0, 1.0])
    scores_fake = np.array([1.0, 1.0])  # ties → AUC 0.5 (indistinguishable)
    v = StageValidator()
    out = v.v1b(gen, gen.copy(), 0.0, gen_goals_J, positives, negatives,
                scores_real, scores_fake)
    assert out["r1"] == pytest.approx(1.0)
    assert out["r2"] == pytest.approx(1.0)
    assert out["r3"] == pytest.approx(1.0)
    assert out["r4"] == pytest.approx(0.5)
    assert out["status"] == TARGET_STATUS
    assert out["thresholds"]["flag"] == TARGET_STATUS


def test_v2_export_sheets_required_fields():
    """V.2 export: OOD sheet (n=50), negative control ≤0.30, κ≥0.7 protocol."""
    v = StageValidator()
    out = v.v2_export(n_ood=50, seed=0)
    ood = out["ood_sampling"]
    assert ood["n_goals"] == 50
    assert len(ood["entries"]) == 50
    assert {"slot", "goal_id", "n_annotators", "satisfy_votes"} <= set(ood["entries"][0])
    nc = out["negative_control"]
    assert nc["criterion_max_satisfaction"] == pytest.approx(PREREGISTERED["neg_control_max"])
    assert len(nc["entries"]) == 50
    assert "shuffled" in nc["entries"][0]["construction"]
    proto = out["annotation_protocol"]
    assert proto["kappa_threshold"] == pytest.approx(0.7)
    assert "goal_id" in proto["annotation_fields"]
    assert out["status"] == TARGET_STATUS
    # Deterministic given the seed.
    out2 = v.v2_export(n_ood=50, seed=0)
    assert [e["goal_id"] for e in out["ood_sampling"]["entries"]] == [
        e["goal_id"] for e in out2["ood_sampling"]["entries"]
    ]


def test_report_aggregates_gate_and_honesty():
    """report() = gate_evaluation + mandatory honest labeling."""
    v = StageValidator()
    results = {"v1b": {"r1": 0.9, "r2": 0.6, "r3": 0.9, "r4": 0.4},
               "neg_control": 0.1}
    rep = v.report(results)
    assert rep["gate"]["G1"]["pass"] is True
    assert rep["status"] == TARGET_STATUS
    assert "[TARGET]" in rep["honesty_note"] or "目標" in rep["honesty_note"]
    # Failing results are never reported as passed.
    rep_fail = v.report({"r1": 0.1, "r2": 0.1, "r3": 0.1, "r4": 0.99, "neg_control": 0.9})
    assert rep_fail["gate"]["G1"]["pass"] is False
    assert rep_fail["status"] == TARGET_STATUS


def test_stage_validator_cfg_override():
    """stage_v config namespace overrides defaults (dict config)."""
    v = StageValidator(cfg={"stage_v": {"r1_min": 0.55, "r4_max": 0.60}})
    assert v.thresholds["r1_min"] == pytest.approx(0.55)
    assert v.thresholds["r4_max"] == pytest.approx(0.60)
    assert v.thresholds["r2_min"] == pytest.approx(PREREGISTERED["r2_min"])