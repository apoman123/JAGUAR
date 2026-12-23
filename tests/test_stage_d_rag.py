"""Stage D RAG training tests (proposal §7.2; plan P6.6; INTERFACES §4.13).

Two tiers, mirroring the module's torch discipline (INTERFACES §0.3):

1. **Pure-logic tests (local, no torch)** — warm-up schedule math, negative
   sampling structure, InfoNCE numpy mirror (known answer), energy-rank
   weighting, repair-feedback buffer, collapse monitoring, synthetic bank.
   These run on the torch-free local box.
2. **Torch-gated tests** — each calls ``pytest.importorskip("torch")``
   inside the test function, so the file collects and the pure tier runs
   everywhere while the torch tier executes on the training server.

All data here is synthetic — MOCK — pipeline check only, not research
results. Thresholds cited in assertions are config values / 【目標】
placeholders, never achieved-result claims.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from jaguar.training.stage_d_rag import (
    MOCK_LABEL,
    RepairFeedbackBuffer,
    build_negative_pool,
    collapse_monitor_report,
    d_score_saturation,
    energy_rank_weights,
    goal_fingerprint,
    infonce_loss_np,
    resolve_rag_config,
    r4_trend,
    same_subtask_references,
    sample_multi_reference,
    sample_positive_reference,
    stage_d_rag_run,
    synthetic_reference_bank,
    synthetic_subtask_embedding,
    warmup_schedule,
    weighted_sample_indices,
)

# ---------------------------------------------------------------------------
# fixtures (pure numpy)
# ---------------------------------------------------------------------------


@pytest.fixture()
def bank():
    """Deterministic synthetic reference bank (3 tasks × 2 subtasks × 2 eps)."""
    return synthetic_reference_bank(n_tasks=3, n_subtasks=2, n_episodes=2,
                                    patch_dim=8, num_patches=4, seed=0)


# ---------------------------------------------------------------------------
# 1. warm-up schedule (pure math; §7.2 預注册排程)
# ---------------------------------------------------------------------------


def test_warmup_schedule_gates_rag5():
    """Epochs < warmup are pure FM/contrastive; from warmup on, λ_GAN applies."""
    s0 = warmup_schedule(epoch=0, warmup_epochs=10, lambda_gan=0.1)
    s9 = warmup_schedule(epoch=9, warmup_epochs=10, lambda_gan=0.1)
    s10 = warmup_schedule(epoch=10, warmup_epochs=10, lambda_gan=0.1)
    assert s0 == {"phase": "warmup", "rag5_active": False, "lambda_gan": 0.0}
    assert s9["rag5_active"] is False and s9["lambda_gan"] == 0.0
    assert s10 == {"phase": "gan", "rag5_active": True, "lambda_gan": 0.1}


def test_warmup_schedule_zero_warmup_and_validation():
    """warmup_epochs=0 enables GAN from epoch 0; bad inputs raise."""
    assert warmup_schedule(0, 0, 0.1)["rag5_active"] is True
    with pytest.raises(ValueError):
        warmup_schedule(0, -1, 0.1)
    with pytest.raises(ValueError):
        warmup_schedule(0, 5, -0.1)


# ---------------------------------------------------------------------------
# 2. config resolution (INTERFACES §3 defaults + configs/stage_d_rag.yaml)
# ---------------------------------------------------------------------------


def test_resolve_rag_config_defaults_match_interfaces():
    """Empty config resolves to the §3/§7.2 defaults used across the repo."""
    rc = resolve_rag_config({})
    assert rc["warmup_epochs"] == 10
    assert rc["lambda_gan"] == 0.1
    assert rc["info_nce_tau"] == 0.1
    assert rc["neg_off_manifold_frac"] == 0.25
    assert rc["predictor_consistency_weight"] == 0.3
    assert rc["repair_feedback_weight"] == 1.5
    assert rc["monitor_every"] == 5
    assert rc["patch_dim"] == 384 and rc["num_patches"] == 576
    assert rc["action_dim"] == 78


def test_resolve_rag_config_from_stage_yaml():
    """The real stage_d_rag.yaml values flow through (contract check)."""
    from pathlib import Path

    from jaguar.config import load_config

    cfgs = Path(__file__).resolve().parents[1] / "configs"
    cfg = load_config(cfgs / "base.yaml", cfgs / "stage_d_rag.yaml")
    rc = resolve_rag_config(cfg)
    assert rc["warmup_epochs"] == 10
    assert rc["lambda_gan"] == 0.1
    assert rc["info_nce_tau"] == 0.1
    assert rc["neg_off_manifold_frac"] == 0.25
    assert rc["predictor_consistency_weight"] == 0.3
    assert rc["repair_feedback_weight"] == 1.5
    assert rc["monitor_every"] == 5
    assert rc["epochs"] == 60
    assert rc["batch_size"] == 32


def test_resolve_rag_config_validation():
    """Nonsensical schedules/temperatures fail fast."""
    with pytest.raises(ValueError):
        resolve_rag_config({"rag": {"info_nce_tau": 0.0}})
    with pytest.raises(ValueError):
        resolve_rag_config({"rag": {"neg_off_manifold_frac": 1.5}})
    with pytest.raises(ValueError):
        resolve_rag_config({"rag": {"lambda_gan": -0.1}})
    with pytest.raises(ValueError):
        resolve_rag_config({"training": {"epochs": 0}})
    with pytest.raises(ValueError):
        resolve_rag_config({"training": {"lr": 0.0}})


# ---------------------------------------------------------------------------
# 3. reference sampling (pure; §7.2 RAG-1/2 pools)
# ---------------------------------------------------------------------------


def test_same_subtask_references_and_multi_sample(bank):
    """Multi-reference sampling stays inside the same-sub-task pool (§7.2 RAG-1)."""
    text = bank.records[0].subtask_text
    refs = same_subtask_references(bank.records, text)
    assert refs.shape == (2, 4, 8)  # 2 episodes share this sub-task text
    rng = np.random.default_rng(0)
    for _ in range(10):
        z = sample_multi_reference(bank.records, text, rng)
        assert z.shape == (4, 8)
        assert any(np.array_equal(z, r) for r in refs)
    with pytest.raises(ValueError):
        same_subtask_references(bank.records, "no/such/subtask")


def test_sample_positive_reference_prefers_other_episode(bank):
    """Positives are same-sub-task refs from *different* episodes (§7.2 RAG-2)."""
    anchor = bank.records[0]
    rng = np.random.default_rng(1)
    for _ in range(10):
        z, is_self = sample_positive_reference(bank.records, anchor, rng)
        assert not is_self
        assert z.shape == (4, 8)
        assert not np.array_equal(z, anchor.z_boundary)
    # degenerate case: single-reference sub-task → self positive, flagged
    single = bank.records[0]
    solo_records = [r for r in bank.records if r.subtask_text == single.subtask_text][:1]
    z, is_self = sample_positive_reference(solo_records, solo_records[0], rng)
    assert is_self and np.array_equal(z, single.z_boundary)


def test_build_negative_pool_structure(bank):
    """Negative mix: same-episode other-subtask + cross-task + off-manifold frac."""
    records = list(bank.records)
    anchors = records[:3]
    rng = np.random.default_rng(2)
    negs, comp = build_negative_pool(
        records, anchors, rng, n_neg=8, off_manifold_frac=0.25, noise_std=1.0
    )
    assert negs.shape == (3, 8, 4, 8)  # (B, n_neg, P, d)
    assert sum(comp.values()) == 3 * 8
    # 0.25 of 8 → exactly 2 off-manifold per anchor when real pools suffice
    assert comp["off_manifold"] == 3 * 2
    assert comp["same_episode_other_subtask"] >= 3  # each anchor has ≥1 same-traj sibling
    # determinism under a seeded rng
    negs2, comp2 = build_negative_pool(
        records, anchors, np.random.default_rng(2), n_neg=8,
        off_manifold_frac=0.25, noise_std=1.0,
    )
    assert np.array_equal(negs, negs2) and comp == comp2


def test_build_negative_pool_excludes_anchor_subtask(bank):
    """No negative may carry the anchor's own sub-task text (it is a positive)."""
    records = list(bank.records)
    anchor = records[0]
    rng = np.random.default_rng(3)
    negs, comp = build_negative_pool(records, [anchor], rng, n_neg=4,
                                     off_manifold_frac=0.0, noise_std=1.0)
    assert comp["off_manifold"] == 0
    pool_texts = {r.subtask_text for r in records if r.subtask_text != anchor.subtask_text}
    for z in negs[0]:
        assert any(np.allclose(z, r.z_boundary) for r in records
                   if r.subtask_text in pool_texts)


def test_build_negative_pool_tiny_bank_cycles(bank):
    """Tiny pools top up by cycling instead of crashing (honest composition)."""
    tiny = bank.records[:2]  # one trajectory, two sub-tasks, no cross-task pool
    rng = np.random.default_rng(4)
    negs, comp = build_negative_pool(tiny, [tiny[0]], rng, n_neg=6,
                                     off_manifold_frac=0.0, noise_std=1.0)
    assert negs.shape == (1, 6, 4, 8)
    assert sum(comp.values()) == 6
    with pytest.raises(ValueError):
        build_negative_pool(tiny, [tiny[0]], rng, n_neg=0)


# ---------------------------------------------------------------------------
# 4. InfoNCE numpy mirror (pure; §7.2 RAG-2 formula, known answer)
# ---------------------------------------------------------------------------


def test_infonce_known_answer():
    """Hand-computable case: L = log(1 + 2·e^{-1/τ}) for sim_pos=0, sims=-1."""
    goals = np.zeros((1, 2, 1))
    positives = np.zeros((1, 2, 1))
    # (n=1, k=2, P=2, d=1): neg0 all -1, neg1 all +1 → per-patch L2 = 1 each
    negatives = np.array([[[[-1.0], [-1.0]], [[1.0], [1.0]]]])
    tau = 1.0
    # dist(g,pos)=0 → s_pos=0; dist to each neg = 1 → s_neg=[-1,-1]
    expected = math.log(1.0 + 2.0 * math.exp(-1.0))
    assert infonce_loss_np(goals, positives, negatives, tau) == pytest.approx(expected)
    per = infonce_loss_np(goals, positives, negatives, tau, per_sample=True)
    assert per.shape == (1,) and per[0] == pytest.approx(expected)


def test_infonce_positive_closer_lowers_loss():
    """A nearer positive must produce a strictly smaller InfoNCE loss."""
    rng = np.random.default_rng(5)
    goals = rng.normal(size=(2, 3, 4))
    negs = rng.normal(size=(2, 3, 3, 4))
    pos_near = goals + 0.01
    pos_far = goals + 5.0
    l_near = infonce_loss_np(goals, pos_near, negs, tau=0.1)
    l_far = infonce_loss_np(goals, pos_far, negs, tau=0.1)
    assert l_near < l_far


def test_infonce_validation():
    """Shape/temperature errors fail fast."""
    g = np.zeros((1, 2, 3))
    with pytest.raises(ValueError):
        infonce_loss_np(g, np.zeros((2, 2, 3)), np.zeros((1, 2, 2, 3)), 0.1)
    with pytest.raises(ValueError):
        infonce_loss_np(g, g, np.zeros((1, 2, 5, 3)), 0.1)
    with pytest.raises(ValueError):
        infonce_loss_np(g, g, np.zeros((1, 2, 2, 3)), 0.0)


# ---------------------------------------------------------------------------
# 5. RAG-4 energy-rank weighting + repair feedback (pure; §7.2)
# ---------------------------------------------------------------------------


def test_energy_rank_weights_properties():
    """Mean-1 normalization, energy monotonicity, repair boost (【目標】 1.5×)."""
    energies = np.array([0.1, 0.5, 0.9, 0.3])
    w = energy_rank_weights(energies, rank_alpha=1.0)
    assert w.mean() == pytest.approx(1.0)
    # higher energy → higher weight (hard-example emphasis)
    order = np.argsort(energies)
    assert np.all(np.diff(w[order]) > 0)
    # rank_alpha=0 → uniform base; the repair boost then shows as an exact ratio
    assert energy_rank_weights(energies, rank_alpha=0.0) == pytest.approx(np.ones(4))
    flags = np.array([True, False, False, False])
    w_rep = energy_rank_weights(energies, repair_flags=flags,
                                repair_feedback_weight=1.5, rank_alpha=0.0)
    assert w_rep.mean() == pytest.approx(1.0)
    assert w_rep[0] / w_rep[1] == pytest.approx(1.5)  # repaired vs unrepaired
    # with ranking on, a repaired goal still ends up above its unboosted weight
    w2 = energy_rank_weights(energies, repair_flags=flags, repair_feedback_weight=1.5)
    assert w2[0] > w[0]
    assert energy_rank_weights(np.array([])).shape == (0,)
    with pytest.raises(ValueError):
        energy_rank_weights(energies, repair_flags=np.array([True]))


def test_repair_feedback_buffer(bank):
    """Repaired goals are flagged and boosted; fingerprinting is stable."""
    z = bank.records[0].z_boundary
    buf = RepairFeedbackBuffer(repair_feedback_weight=1.5)
    assert buf.weight_multiplier(z) == 1.0
    buf.note(z)
    assert buf.contains(z) and len(buf) == 1
    assert buf.weight_multiplier(z) == 1.5
    assert buf.repair_flags([z, bank.records[1].z_boundary]).tolist() == [True, False]
    # fingerprint is content-stable for identical bytes, sensitive to any change
    assert goal_fingerprint(z) == goal_fingerprint(np.array(z))
    assert goal_fingerprint(z) != goal_fingerprint(z + 1e-3)
    with pytest.raises(ValueError):
        RepairFeedbackBuffer(repair_feedback_weight=-1.0)


def test_weighted_sample_indices_boosts_repaired(bank):
    """Repaired records are sampled more often under weighted sampling."""
    records = list(bank.records)
    weights = np.array([
        1.5 if r.subtask_text == records[0].subtask_text else 1.0 for r in records
    ])
    rng = np.random.default_rng(6)
    idx = weighted_sample_indices(weights, 200, rng)
    boosted_share = float(np.mean([records[i].subtask_text == records[0].subtask_text
                                   for i in idx]))
    base_share = 2.0 / len(records)  # 2 of 12 records share that sub-task text
    assert boosted_share > base_share  # direction only — statistical, seeded
    with pytest.raises(ValueError):
        weighted_sample_indices(np.array([0.0, 0.0]), 2, rng)
    with pytest.raises(ValueError):
        weighted_sample_indices(np.array([-1.0, 2.0]), 2, rng)


# ---------------------------------------------------------------------------
# 6. collapse monitoring (pure numpy; §7.2 三重監控)
# ---------------------------------------------------------------------------


def test_d_score_saturation():
    """Hinge dead zones (D ≥ 1 fooled / D ≤ -1 satisfied) drive the alert."""
    inactive = d_score_saturation(None)
    assert inactive["active"] is False and inactive["alert"] is False
    healthy = d_score_saturation(np.array([0.2, -0.3, 0.0]))
    assert healthy["active"] is True and healthy["alert"] is False
    saturated = d_score_saturation(np.array([1.5, 1.2, -1.5, 0.0, 0.1]))
    assert saturated["frac_ge_1"] == pytest.approx(2 / 5)
    assert saturated["frac_le_neg1"] == pytest.approx(1 / 5)
    assert saturated["alert"] is True  # 3/5 > 0.5 【目標】 alert fraction


def test_r4_trend():
    """Rising AUC past the 【目標】 0.65 ceiling alerts; empty history is unknown."""
    assert r4_trend([])["direction"] == "unknown"
    t = r4_trend([0.50, 0.60, 0.70], r4_max=0.65)
    assert t["direction"] == "rising" and t["exceeds_target"] is True and t["alert"] is True
    ok = r4_trend([0.70, 0.60, 0.55], r4_max=0.65)
    assert ok["direction"] == "falling" and ok["alert"] is False
    flat = r4_trend([0.5, 0.5])
    assert flat["direction"] == "flat" and flat["delta"] == pytest.approx(0.0)


def test_collapse_monitor_report_m6_and_r4(bank):
    """Report combines M6 coverage (generated==bank → 1.0) with D/R4 monitors."""
    bk = np.stack([r.z_boundary for r in bank.records])  # (12, 4, 8)
    rep = collapse_monitor_report(
        generated=bk, bank=bk,
        d_real=np.array([1.0, 1.0]), d_fake=np.array([0.0, 0.0]),
        auc_history=[], r4_max=0.65,
    )
    assert rep["m6_reverse_nn_coverage"] == pytest.approx(1.0)
    assert rep["r4_auc_current"] == pytest.approx(1.0)  # real always above fake
    assert rep["r4"]["alert"] is True
    assert rep["collapse_alert"] is True
    # degenerate bank (< 2) → M6 honestly unavailable
    rep2 = collapse_monitor_report(bk[:1], bk[:1], None, None, [], 0.65)
    assert rep2["m6_reverse_nn_coverage"] is None
    assert any("M6" in n for n in rep2["notes"])


# ---------------------------------------------------------------------------
# 7. synthetic MOCK bank / embeddings (pure; pipeline check only)
# ---------------------------------------------------------------------------


def test_synthetic_bank_structure_and_determinism():
    """Bank layout matches Stage S format; same seed → identical latents."""
    b1 = synthetic_reference_bank(n_tasks=2, n_subtasks=3, n_episodes=2,
                                  patch_dim=8, num_patches=4, seed=7)
    b2 = synthetic_reference_bank(n_tasks=2, n_subtasks=3, n_episodes=2,
                                  patch_dim=8, num_patches=4, seed=7)
    assert len(b1) == 2 * 3 * 2
    assert len(b1.records) == len(b2.records)
    for r1, r2 in zip(b1.records, b2.records):
        assert np.array_equal(r1.z_boundary, r2.z_boundary)
        assert r1.trajectory_id == r2.trajectory_id
    # same-sub-task refs across episodes are close; cross-sub-task far (§7.2 RAG-2)
    from jaguar.eval.svp_metrics import latent_distance

    text0 = b1.records[0].subtask_text
    refs = same_subtask_references(b1.records, text0)
    other_text = next(r.subtask_text for r in b1.records if r.subtask_text != text0)
    other = same_subtask_references(b1.records, other_text)
    assert latent_distance(refs[0], refs[1]) < latent_distance(refs[0], other[0])


def test_synthetic_subtask_embedding():
    """Deterministic, unit-norm, text-discriminating pseudo-embeddings (MOCK)."""
    e1 = synthetic_subtask_embedding("pick up the cup", dim=16, seed=0)
    e2 = synthetic_subtask_embedding("pick up the cup", dim=16, seed=0)
    e3 = synthetic_subtask_embedding("put the cup down", dim=16, seed=0)
    assert np.array_equal(e1, e2)
    assert not np.array_equal(e1, e3)
    assert np.linalg.norm(e1) == pytest.approx(1.0)
    assert e1.shape == (16,)


# ---------------------------------------------------------------------------
# 8. torch-gated tier (server; each test skips cleanly without torch)
# ---------------------------------------------------------------------------


def test_latent_distance_torch_matches_numpy():
    """Torch §2 distance mirror == numpy paired_latent_distances (§5.5 discipline)."""
    torch = pytest.importorskip("torch")
    from jaguar.eval.svp_metrics import paired_latent_distances
    from jaguar.training.stage_d_rag import _latent_distance_torch

    rng = np.random.default_rng(10)
    a = torch.as_tensor(rng.normal(size=(5, 6, 4)), dtype=torch.float64)
    b = torch.as_tensor(rng.normal(size=(5, 6, 4)), dtype=torch.float64)
    got = _latent_distance_torch(a, b).numpy()
    want = paired_latent_distances(a.numpy(), b.numpy())
    np.testing.assert_allclose(got, want, atol=1e-9)


def test_infonce_torch_matches_numpy_and_gradients():
    """Torch InfoNCE == numpy mirror (float64, atol 1e-9); grads flow to goals."""
    torch = pytest.importorskip("torch")
    from jaguar.training.stage_d_rag import _infonce_loss_torch

    rng = np.random.default_rng(11)
    g_np = rng.normal(size=(3, 4, 5))
    p_np = rng.normal(size=(3, 4, 5))
    n_np = rng.normal(size=(3, 2, 4, 5))
    tau = 0.1
    want = infonce_loss_np(g_np, p_np, n_np, tau)
    g = torch.as_tensor(g_np, dtype=torch.float64).requires_grad_(True)
    got = _infonce_loss_torch(g, torch.as_tensor(p_np, dtype=torch.float64),
                              torch.as_tensor(n_np, dtype=torch.float64), tau)
    assert float(got) == pytest.approx(want, abs=1e-9)
    got.backward()
    assert g.grad is not None and float(g.grad.abs().sum()) > 0.0
    with pytest.raises(ValueError):
        _infonce_loss_torch(g, g[:, :2], torch.as_tensor(n_np, dtype=torch.float64), tau)


def test_one_step_goal_estimate_mode_and_grads():
    """One-step Euler estimate is differentiable into the LGF (§5.7 velocity)."""
    torch = pytest.importorskip("torch")
    from jaguar.modeling.configuration_jaguar import JaguarLGFConfig
    from jaguar.modeling.modeling_lgf import LatentGoalFlow
    from jaguar.training.stage_d_rag import _one_step_goal_estimate

    torch.manual_seed(12)
    lgf = LatentGoalFlow(JaguarLGFConfig(
        patch_dim=8, num_patches=4, subtask_dim=6, env_dim=3,
        hidden=16, depth=1, heads=4))
    z_t = torch.randn(2, 4, 8)
    emb = torch.randn(2, 6)
    env = torch.randn(2, 3)
    g_hat, mode = _one_step_goal_estimate(lgf, z_t, emb, env)
    assert mode == "one-step-euler"
    assert g_hat.shape == (2, 4, 8) and g_hat.requires_grad
    g_hat.sum().backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
               for p in lgf.parameters())


def test_inverse_action_head_shapes():
    """q_ω(g, z_t) → â with the contracted (B, action_dim) shape."""
    torch = pytest.importorskip("torch")
    from jaguar.training.stage_d_rag import InverseActionHead

    head = InverseActionHead(patch_dim=8, action_dim=5, hidden=16)
    out = head(torch.randn(3, 4, 8), torch.randn(3, 4, 8))
    assert out.shape == (3, 5)


def test_rag_trainer_mock_smoke(tmp_path):
    """Full MOCK pipeline: 3 epochs, warmup 1, monitor every epoch (§7.2 loop)."""
    pytest.importorskip("torch")
    cfg = {
        "training": {"epochs": 3, "batch_size": 4, "lr": 1e-3, "seed": 0,
                     "output_dir": str(tmp_path)},
        "rag": {"warmup_epochs": 1, "lambda_gan": 0.1, "monitor_every": 1,
                "n_negatives": 4},
    }
    summary = stage_d_rag_run(cfg, mock=True)
    assert summary["mock"] is True
    assert summary["label"] == MOCK_LABEL
    assert summary["mock"] and "MOCK" in summary["label"]
    # schedule: epoch 0 warmup, epochs 1-2 GAN
    assert summary["schedule"]["gan_active_epochs"] == 2
    assert summary["final_losses"]["rag5_g"] is not None
    assert summary["final_losses"]["rag1_fm"] is not None
    assert all(math.isfinite(v) for v in summary["losses"].values() if v is not None)
    # RAG-3 active in mock (predictor constructed directly); RAG-2 mode honest
    assert summary["rag3_enabled"] is True
    assert summary["rag2_mode"] == "one-step-euler"
    # monitoring ran every epoch
    assert summary["monitor"]["events"] == 3
    last = summary["monitor"]["last_report"]
    assert last is not None and "m6_reverse_nn_coverage" in last
    # artifacts exist
    from pathlib import Path

    assert Path(summary["checkpoint"]).exists()
    assert Path(summary["metrics_path"]).exists()
    assert Path(summary["metrics_path"]).stat().st_size > 0
    # BaseTrainer probe is lazy — either string is acceptable, never a crash
    assert "self-contained" in summary["base_trainer"]


def test_rag_trainer_warmup_gating(tmp_path):
    """With warmup ≥ epochs, no GAN term ever runs (§7.2 暖啟動防塌縮)."""
    pytest.importorskip("torch")
    cfg = {
        "training": {"epochs": 2, "batch_size": 4, "lr": 1e-3, "seed": 1,
                     "output_dir": str(tmp_path)},
        "rag": {"warmup_epochs": 5, "monitor_every": 2},
    }
    summary = stage_d_rag_run(cfg, mock=True)
    assert summary["schedule"]["gan_active_epochs"] == 0
    assert summary["losses"]["rag5_d"] is None
    assert summary["losses"]["rag5_g"] is None
    assert summary["final_losses"]["rag1_fm"] is not None


def test_rag_trainer_repair_feedback_seeding(tmp_path):
    """Seeded repaired goals land in the RAG-4 buffer (sampling-side boost)."""
    torch = pytest.importorskip("torch")
    # MOCK dims must match the trainer's mock override (32/16) — validation above.
    mock_bank = synthetic_reference_bank(n_tasks=3, n_subtasks=2, n_episodes=2,
                                         patch_dim=32, num_patches=16, seed=0)
    cfg = {
        "training": {"epochs": 1, "batch_size": 4, "lr": 1e-3, "seed": 2,
                     "output_dir": str(tmp_path)},
        "rag": {"warmup_epochs": 1, "monitor_every": 1},
    }
    zs = [r.z_boundary for r in mock_bank.records[:2]]
    summary = stage_d_rag_run(cfg, mock=True, bank=mock_bank, repaired_goals=zs)
    assert summary["rag4"]["repaired_noted"] == 2
    assert summary["rag4"]["repair_feedback_weight"] == 1.5


def test_rag_trainer_real_mode_requires_bank(tmp_path):
    """Real mode without reference_bank.path fails honestly (not silent synth)."""
    pytest.importorskip("torch")
    cfg = {
        "training": {"epochs": 1, "batch_size": 2, "output_dir": str(tmp_path)},
        "reference_bank": {"path": None},
    }
    with pytest.raises(ValueError, match="reference_bank.path"):
        stage_d_rag_run(cfg, mock=False)