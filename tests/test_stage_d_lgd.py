"""Stage D-LGD module tests (proposal §7.1, plan P6.5/P6.9).

Local (torch-free) coverage: DPO loss numpy mirror, LGD-3 reward assembly +
RECAP weights, synthetic reference bank, decomposition-sample building,
tokenizer, mock rollout collection (repair_count from VerifyRepairLoop),
mock Verify–Repair collaborators, config plumbing, and the clear-error
paths (missing torch / real-VLM adapter point).

Torch-gated coverage (``pytest.importorskip("torch")``): mock VLM loss /
logprob shapes and gradient flow, ``dpo_loss_torch`` ↔ ``dpo_loss_np``
numerical agreement, and a full ``stage_d_lgd_run(cfg, mock=True)`` smoke
run (MOCK — pipeline check only, not research results).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jaguar.training.stage_d_lgd import (  # noqa: E402
    MOCK_LABEL,
    SimpleWordTokenizer,
    assemble_lgd3_reward,
    build_decomposition_samples,
    build_sft_dataset,
    build_synthetic_reference_bank,
    collect_mock_rollouts,
    dpo_loss_np,
    lgd3_recap_weights,
    load_real_vlm,
    mock_verify_repair_loop,
    prepare_lgd_data,
    proxy_stream_from_records,
    render_decomposition,
    stage_d_lgd_run,
)
from jaguar.training import stage_d_lgd as lgd  # noqa: E402


# -- DPO loss (§7.1 LGD-2 formula) ------------------------------------------------


def test_dpo_loss_zero_margin_is_log_two():
    """Policy and reference agree (margin 0) → loss = log σ(0)⁻¹ = ln 2."""
    val = float(dpo_loss_np(1.0, 0.0, 1.0, 0.0, beta=0.1))
    assert val == pytest.approx(np.log(2.0), abs=1e-12)


def test_dpo_loss_prefers_policy_margin_over_reference():
    """A policy margin above the reference margin lowers the loss."""
    base = float(dpo_loss_np(0.0, 0.0, 0.0, 0.0, beta=0.1))
    better = float(dpo_loss_np(2.0, 0.0, 0.0, 0.0, beta=0.1))
    worse = float(dpo_loss_np(-2.0, 0.0, 0.0, 0.0, beta=0.1))
    assert better < base < worse


def test_dpo_loss_beta_scales_margin():
    """β scales the margin: β=0 → ln 2 regardless of log-probs."""
    assert float(dpo_loss_np(5.0, 0.0, 0.0, 0.0, beta=0.0)) == pytest.approx(np.log(2.0))


def test_dpo_loss_array_input():
    """Array inputs broadcast elementwise; larger margin → smaller loss."""
    out = dpo_loss_np(np.array([1.0, 2.0]), np.zeros(2), np.zeros(2), np.zeros(2), beta=0.1)
    assert out.shape == (2,)
    assert out[1] < out[0]  # margin 0.2 beats margin 0.1


# -- LGD-3 reward assembly (§7.1) ----------------------------------------------------


def test_assemble_lgd3_reward_known_value():
    """r = r_task + Σ w_i ΔE_i − pen_chain·L − pen_repair·R (hand-computed)."""
    out = assemble_lgd3_reward(
        [0.5, 0.25], task_success=True, chain_length=2, repair_count=1,
        w_energy=1.0, penalty_chain_length=0.01, penalty_repair_count=0.05,
    )
    # 1.0 + 0.75 − 0.02 − 0.05 = 1.68
    assert out["reward"] == pytest.approx(1.68)
    assert out["components"]["energy_term"] == pytest.approx(0.75)
    assert out["components"]["penalty_chain"] == pytest.approx(0.02)
    assert out["components"]["penalty_repair"] == pytest.approx(0.05)


def test_assemble_lgd3_reward_reuses_assemble_advantage():
    """The advantage term is exactly assemble_advantage(ΔE, success, γ)."""
    from jaguar.tta.advantage_distill import assemble_advantage

    de = [0.4, 0.2, 0.1]
    out = assemble_lgd3_reward(de, task_success=True, gamma=0.9)
    expected = assemble_advantage(de, True, 0.9)
    np.testing.assert_allclose(out["advantage"], expected)
    # sparse success bonus lands at the final step (γ^(K−1))
    assert out["advantage"][-1] == pytest.approx(de[-1] + 0.9 ** 2)


def test_assemble_lgd3_reward_w_energy_scales_credit():
    """w_energy scales the dense per-boundary credit term."""
    out = assemble_lgd3_reward([1.0, 1.0], task_success=False, w_energy=2.5, chain_length=2)
    assert out["components"]["energy_term"] == pytest.approx(5.0)
    assert out["reward"] == pytest.approx(0.0 + 5.0 - 0.01 * 2 - 0.0)


def test_assemble_lgd3_reward_validates_inputs():
    """Negative counts / non-finite weights / wrong rank raise ValueError."""
    with pytest.raises(ValueError):
        assemble_lgd3_reward([0.1], chain_length=-1)
    with pytest.raises(ValueError):
        assemble_lgd3_reward([0.1], repair_count=-1)
    with pytest.raises(ValueError):
        assemble_lgd3_reward([0.1], w_energy=float("nan"))
    with pytest.raises(ValueError):
        assemble_lgd3_reward(np.zeros((2, 2)))


def test_lgd3_recap_weights_softmax_and_reuse():
    """Weights sum to 1, order-preserving, and reuse recap_weights (§5.6)."""
    from jaguar.tta.advantage_distill import recap_weights

    rewards = [2.0, 1.0, 0.0]
    w = lgd3_recap_weights(rewards, beta=1.0)
    assert w.sum() == pytest.approx(1.0)
    assert w[0] > w[1] > w[2]
    np.testing.assert_allclose(w, recap_weights(np.asarray(rewards), 1.0))


# -- data pipeline (torch-free) -------------------------------------------------------


def test_synthetic_bank_deterministic_and_structured():
    """Same seed → same bank; instructions mapping covers every trajectory."""
    bank_a, instr_a = build_synthetic_reference_bank(seed=0, n_traj=3)
    bank_b, instr_b = build_synthetic_reference_bank(seed=0, n_traj=3)
    assert len(bank_a) == len(bank_b) == 9  # 3 traj × 3 segments
    assert instr_a == instr_b
    assert set(instr_a) == {r.trajectory_id for r in bank_a.records}


def test_build_decomposition_samples_groups_and_orders():
    """One sample per trajectory; steps ordered by subtask_index."""
    bank, instr = build_synthetic_reference_bank(seed=1, n_traj=2)
    samples = build_decomposition_samples(bank, instructions=instr)
    assert len(samples) == 2
    for s in samples:
        assert len(s.steps) == 3
        assert s.boundaries == [12, 24, 36]
        assert s.instruction == instr[s.trajectory_id]
        assert s.z_stream.shape == (36, 4, 8)
        assert len(s.goals) == 3


def test_build_decomposition_samples_instruction_fallback():
    """Without an instructions map, the 'subtask N: ...' template is parsed."""
    from jaguar.data.reference_bank import ReferenceBank

    bank, _ = build_synthetic_reference_bank(seed=2, n_traj=1)
    # rebuild with the default template namer (vlm_namer=None)
    z = {r.trajectory_id: None for r in bank.records}
    streams = {tid: proxy_stream_from_records([r for r in bank.records if r.trajectory_id == tid]) for tid in z}
    segments = {tid: [(r.start, r.end) for r in bank.records if r.trajectory_id == tid] for tid in z}
    metas = {tid: {"task_id": "t", "scene_id": "s", "instruction": "wipe the table"} for tid in z}
    tmpl_bank = ReferenceBank.build(streams, segments, metas)  # vlm_namer=None
    samples = build_decomposition_samples(tmpl_bank)
    assert samples[0].instruction == "wipe the table"


def test_proxy_stream_endpoints_match_reference_goals():
    """z[end−1] of the proxy stream equals each record's z_boundary."""
    bank, _ = build_synthetic_reference_bank(seed=3, n_traj=1)
    recs = [r for r in bank.records if r.trajectory_id == "traj_0"]
    z = proxy_stream_from_records(recs)
    for r in recs:
        np.testing.assert_allclose(z[r.end - 1], r.z_boundary, atol=1e-12)


def test_build_sft_dataset_prompt_target():
    """Prompt carries the instruction; target is the rendered decomposition."""
    bank, instr = build_synthetic_reference_bank(seed=4, n_traj=1)
    samples = build_decomposition_samples(bank, instructions=instr)
    ds = build_sft_dataset(samples, observation_text="obs summary")
    assert len(ds) == 1
    assert ds[0].instruction_text.startswith("decompose task:")
    assert "observation: obs summary" in ds[0].instruction_text
    assert ds[0].target_text == render_decomposition(samples[0].steps)


def test_tokenizer_roundtrip_and_specials():
    """encode/decode roundtrip; specials have fixed ids; unknown → <unk>."""
    tok = SimpleWordTokenizer.fit(["pick up the cup", "wipe the table"])
    assert tok.pad_id == 0 and tok.unk_id == 1 and tok.bos_id == 2 and tok.eos_id == 3
    ids = tok.encode("pick up the cup")
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id
    assert tok.decode(ids) == "pick up the cup"
    unk_ids = tok.encode("zzunknownword")
    assert tok.vocab["<unk>"] in unk_ids


def test_prepare_lgd_data_end_to_end():
    """prepare_lgd_data yields bank/samples/dataset/tokenizer/pairs torch-free."""
    data = prepare_lgd_data(None, mock=True, seed=0)
    assert len(data["samples"]) == 4
    assert len(data["dataset"]) == 4
    assert data["tokenizer"].vocab_size > 4
    assert len(data["pairs"]) > 0
    assert set(data["pair_stats"]) == set(lgd.CORRUPTION_NAMES)


# -- mock rollouts + Verify–Repair collaborators (§4.9 / §7.1 LGD-3) ------------------


def test_mock_rollouts_deterministic_and_labeled():
    """Same seed → identical rollouts; every rollout carries the MOCK label."""
    bank, instr = build_synthetic_reference_bank(seed=5, n_traj=2)
    samples = build_decomposition_samples(bank, instructions=instr)
    r1 = collect_mock_rollouts(samples, seed=42)
    r2 = collect_mock_rollouts(samples, seed=42)
    assert len(r1) == 2
    for a, b in zip(r1, r2):
        assert a["sample_id"] == b["sample_id"]
        np.testing.assert_allclose(a["energy_decreases"], b["energy_decreases"])
        assert a["task_success"] == b["task_success"]
        assert a["repair_count"] == b["repair_count"]
        assert a["label"] == MOCK_LABEL
    for ro in r1:
        assert ro["chain_length"] == 3
        assert isinstance(ro["repair_count"], int)


def test_mock_verify_repair_passes_when_goals_reachable():
    """goal_scale ≪ tau_verify → direct acceptance, repair_count == 0."""
    loop = mock_verify_repair_loop(seed=0, goal_scale=0.01, tau_verify=1.0, max_repairs=2)
    result = loop.run(np.zeros((4, 8)), np.zeros(16), np.zeros(8), J=4)
    assert result["repair_count"] == 0
    assert result["escalate_to_j2"] is False
    assert result["goals"].shape[0] >= 1


def test_mock_verify_repair_exhausts_when_goals_unreachable():
    """goal_scale ≫ tau_verify → max_repairs regenerations then escalation."""
    loop = mock_verify_repair_loop(seed=0, goal_scale=100.0, tau_verify=1.0, max_repairs=2)
    result = loop.run(np.zeros((4, 8)), np.zeros(16), np.zeros(8), J=4)
    assert result["repair_count"] == 2  # §4.9 required output (§7.1 penalty signal)
    assert result["escalate_to_j2"] is True


def test_mock_rollout_repair_count_comes_from_verify_repair():
    """The rollout repair_count equals the VerifyRepairLoop output (§7.1)."""
    bank, instr = build_synthetic_reference_bank(seed=6, n_traj=1)
    samples = build_decomposition_samples(bank, instructions=instr)
    ro = collect_mock_rollouts(samples, seed=0, goal_scale=100.0)[0]
    loop = mock_verify_repair_loop(seed=0, goal_scale=100.0, max_repairs=2)
    z_t = np.asarray(samples[0].goals[0])
    expected = loop.run(z_t, np.zeros(16), np.zeros(8), J=8)["repair_count"]
    assert ro["repair_count"] == expected


# -- config plumbing / error paths ------------------------------------------------------


def test_cfg_get_nested_dict_and_defaults():
    """_cfg_get walks nested plain dicts and falls back to defaults."""
    cfg = {"lgd": {"reward": {"w_energy": 2.0}}}
    assert lgd._cfg_get(cfg, "lgd.reward.w_energy", 1.0) == 2.0
    assert lgd._cfg_get(cfg, "lgd.reward.missing", 0.5) == 0.5
    assert lgd._cfg_get(None, "anything", 7) == 7


def test_apply_overrides_mutates_dict_cfg():
    """Dotted overrides land in the nested dict."""
    cfg = {"training": {"epochs": 30}}
    lgd._apply_overrides(cfg, {"training.epochs": 2, "rag.beta_dpo": 0.2})
    assert cfg["training"]["epochs"] == 2
    assert cfg["rag"]["beta_dpo"] == 0.2


def test_stage_run_without_torch_raises_clear_error(tmp_path):
    """Local env (no torch): stage_d_lgd_run raises a clear RuntimeError."""
    try:
        import torch  # noqa: F401

        pytest.skip("torch present — covered by the torch-gated smoke test")
    except ImportError:
        pass
    with pytest.raises(RuntimeError, match="torch is required"):
        stage_d_lgd_run(
            {"training": {"output_dir": str(tmp_path)}, "lgd": {"n_synth_traj": 2}},
            mock=True,
        )


def test_real_vlm_adapter_point_raises():
    """lgd.vlm.model set → clear NotImplementedError (TODO server adapter)."""
    with pytest.raises(NotImplementedError, match="adapter point"):
        load_real_vlm("/models/qwen2.5-vl")


def test_stage_run_rejects_unknown_phase_and_corruption(tmp_path):
    """Unknown phase / corruption names fail fast with ValueError."""
    with pytest.raises(ValueError, match="unknown LGD phases"):
        stage_d_lgd_run(
            {"lgd": {"phases": ["bogus"]}, "training": {"output_dir": str(tmp_path)}},
            mock=True,
        )
    with pytest.raises(ValueError, match="unknown corruptions"):
        stage_d_lgd_run(
            {"lgd": {"corruptions": ["bogus"]}, "training": {"output_dir": str(tmp_path)}},
            mock=True,
        )


# -- torch-gated: mock VLM + DPO loss agreement + full smoke run ------------------------


def _torch():
    return pytest.importorskip("torch")


def test_mock_vlm_loss_and_logprob_shapes():
    """Mock VLM: scalar loss/logprob; gradients flow; length guard fires."""
    torch = _torch()
    vlm = lgd.build_mock_vlm(vocab_size=32, max_len=64, hidden=32, depth=1, heads=4, seed=0)
    inp = torch.as_tensor([2, 5, 6, 3])
    tgt = torch.as_tensor([7, 8, 3])
    loss = vlm.loss(inp, tgt)
    assert loss.ndim == 0 and torch.isfinite(loss)
    lp = vlm.logprob(inp, tgt)
    assert lp.ndim == 0 and lp <= 0.0
    loss.backward()
    grad = next(vlm.parameters()).grad
    assert grad is not None and torch.isfinite(grad).all()
    with pytest.raises(ValueError, match="max_len"):
        vlm.loss(torch.as_tensor(list(range(30))), torch.as_tensor([3] * 40))


def test_dpo_loss_torch_matches_numpy():
    """dpo_loss_torch agrees with the numpy mirror (tol 1e-6)."""
    torch = _torch()
    pc, pr, rc, rr = torch.tensor([1.5, -0.5]), torch.tensor([0.2, 0.9]), torch.tensor([1.0, 0.0]), torch.tensor([0.7, 0.7])
    t = float(lgd.dpo_loss_torch(pc, pr, rc, rr, beta=0.1))
    n = float(np.mean(dpo_loss_np(np.array([1.5, -0.5]), np.array([0.2, 0.9]), np.array([1.0, 0.0]), np.array([0.7, 0.7]), beta=0.1)))
    assert t == pytest.approx(n, abs=1e-6)


def test_stage_d_lgd_run_mock_smoke(tmp_path):
    """Full three-phase MOCK smoke run: losses, metrics JSONL, checkpoint.

    MOCK — pipeline check only, not research results; the [目標] reward
    weights are placeholders and must not be read as achieved.
    """
    _torch()
    cfg = {
        "training": {"output_dir": str(tmp_path), "epochs": 1, "batch_size": 2, "seed": 0},
        "lgd": {"n_synth_traj": 2, "phases": ["sft", "dpo", "rl"]},
        "rag": {"beta_dpo": 0.1},
        "data": {"synthetic": True},
    }
    summary = stage_d_lgd_run(cfg, mock=True)
    assert summary["stage"] == "d" and summary["phase"] == "lgd"
    assert summary["mock"] is True
    assert summary["label"] == MOCK_LABEL
    assert set(summary["losses"]) == {"sft", "dpo", "rl"}
    for phase, out in summary["losses"].items():
        assert out["loss"] is not None and np.isfinite(out["loss"]), phase
    assert summary["n_dpo_pairs"] > 0
    assert summary["beta_dpo"] == pytest.approx(0.1)
    assert summary["reward_params"]["w_energy"] == pytest.approx(1.0)  # [目標] default
    # metrics JSONL written and parseable
    metrics_path = Path(summary["metrics_path"])
    assert metrics_path.exists()
    records = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    assert any(r.get("phase") == "summary" for r in records)
    # checkpoint saved via utils.save_checkpoint
    assert summary["checkpoint"] is not None and Path(summary["checkpoint"]).exists()


def test_stage_d_lgd_run_injected_rollout_hook(tmp_path):
    """A per-sample sim hook (TODO server integration point) is honored."""
    _torch()
    bank, instr = build_synthetic_reference_bank(seed=7, n_traj=2)
    samples = build_decomposition_samples(bank, instructions=instr)

    def hook(sample):
        return {
            "energy_decreases": [0.3, 0.2],
            "task_success": True,
            "chain_length": len(sample.steps),
            "repair_count": 1,
        }

    cfg = {
        "training": {"output_dir": str(tmp_path), "epochs": 1, "batch_size": 2},
        "lgd": {"phases": ["rl"], "n_synth_traj": 2},
    }
    summary = stage_d_lgd_run(cfg, mock=True, rollout_hook=hook)
    rl = summary["losses"]["rl"]
    assert rl["n_rollouts"] == 2
    # r = 1.0 + 0.5·1.0 − 0.01·3 − 0.05·1 = 1.42 per rollout (defaults)
    assert rl["mean_reward"] == pytest.approx(1.42)
    assert len(rl["weights"]) == 2 and sum(rl["weights"]) == pytest.approx(1.0)