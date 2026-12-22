"""Advantage distillation tests (proposal §4.6/§5.6; INTERFACES.md §4.10).

Pure-numpy surface (:func:`assemble_advantage`, :func:`recap_weights`, config
parsing, batch advantage assembly) runs locally without torch. The
``AdvantageDistillation.loss`` torch path is gated with
``pytest.importorskip("torch")`` inside the test functions.

All synthetic ΔE sequences below are MOCK — pipeline check only, not research
results.
"""

from __future__ import annotations

import numpy as np
import pytest

from jaguar.tta.advantage_distill import (
    AdvantageDistillation,
    assemble_advantage,
    recap_weights,
)

# ---------------------------------------------------------------------------
# assemble_advantage — dense / sparse / correction terms (pure numpy)
# ---------------------------------------------------------------------------


def test_dense_term_passthrough():
    """Without success/correction the advantage equals the dense ΔE term."""
    de = np.array([0.5, -0.2, 0.3])  # MOCK synthetic energy decreases
    adv = assemble_advantage(de, task_success=None)
    np.testing.assert_allclose(adv, de)
    assert adv.dtype == np.float64
    # input must not be mutated
    np.testing.assert_allclose(de, [0.5, -0.2, 0.3])


def test_success_bonus_discounted_at_final_step():
    """γ^(K−1)·success lands on the final step only."""
    de = np.array([0.1, 0.2, 0.3, 0.4])  # K=4, MOCK
    adv = assemble_advantage(de, task_success=True, gamma=0.9)
    expected = de.copy()
    expected[-1] += 0.9 ** 3  # t = K−1 = 3
    np.testing.assert_allclose(adv, expected)
    # non-final steps untouched
    np.testing.assert_allclose(adv[:-1], de[:-1])


def test_success_false_or_none_no_sparse_term():
    """task_success=None (unknown) or False contributes no bonus."""
    de = np.array([0.1, 0.2])
    np.testing.assert_allclose(assemble_advantage(de, None, gamma=0.9), de)
    np.testing.assert_allclose(assemble_advantage(de, False, gamma=0.9), de)


def test_gamma_one_and_short_horizon():
    """γ=1 ⇒ full bonus; K=1 ⇒ γ⁰=1 regardless of γ."""
    de = np.array([0.2, 0.1])
    adv = assemble_advantage(de, True, gamma=1.0)
    assert adv[-1] == pytest.approx(1.1)  # 0.1 dense + γ¹·1
    adv1 = assemble_advantage(np.array([0.5]), True, gamma=0.5)
    assert adv1[-1] == pytest.approx(1.5)  # γ⁰ = 1


def test_gamma_zero_kills_bonus_for_k_gt_1():
    """γ=0 ⇒ 0^(K−1)=0 bonus for K>1 (but γ⁰=1 at K=1)."""
    de = np.array([0.1, 0.2, 0.3])
    adv = assemble_advantage(de, True, gamma=0.0)
    np.testing.assert_allclose(adv, de)
    adv1 = assemble_advantage(np.array([0.1]), True, gamma=0.0)
    assert adv1[-1] == pytest.approx(1.1)  # 0⁰ = 1


def test_human_correction_hook():
    """The correction hook adds an undiscounted terminal term when given."""
    de = np.array([0.3, 0.1, 0.2])  # MOCK
    base = assemble_advantage(de, None)
    corrected = assemble_advantage(de, None, human_correction=0.25)
    np.testing.assert_allclose(corrected[:-1], base[:-1])
    assert corrected[-1] == pytest.approx(0.2 + 0.25)
    # negative corrections also work
    neg = assemble_advantage(de, None, human_correction=-0.5)
    assert neg[-1] == pytest.approx(0.2 - 0.5)
    # None hook ⇒ unchanged
    np.testing.assert_allclose(assemble_advantage(de, None, human_correction=None), base)


def test_success_and_correction_combine_at_final_step():
    """Both sparse terms stack on the final step."""
    de = np.array([0.1, 0.2])  # K=2, MOCK
    adv = assemble_advantage(de, True, gamma=0.9, human_correction=0.5)
    assert adv[-1] == pytest.approx(0.2 + 0.9 + 0.5)
    np.testing.assert_allclose(adv[:-1], de[:-1])


def test_empty_trajectory():
    """K=0 ⇒ empty output, no crash even with success/correction."""
    adv = assemble_advantage(np.array([]), task_success=True, human_correction=1.0)
    assert adv.shape == (0,)


def test_accepts_lists_and_validates_inputs():
    """List input is coerced; malformed inputs raise ValueError."""
    adv = assemble_advantage([0.1, 0.2], None)
    assert adv.shape == (2,)
    with pytest.raises(ValueError):
        assemble_advantage(np.zeros((2, 3)))  # not 1-D
    with pytest.raises(ValueError):
        assemble_advantage(np.array([0.1]), gamma=-0.1)
    with pytest.raises(ValueError):
        assemble_advantage(np.array([0.1]), human_correction=float("nan"))


# ---------------------------------------------------------------------------
# recap_weights — RECAP softmax weighting (§5.6)
# ---------------------------------------------------------------------------


def test_recap_weights_sums_to_one_and_monotone():
    """Weights are positive, normalized, and increasing in advantage."""
    a = np.array([0.0, 1.0, 2.0])  # MOCK
    w = recap_weights(a, beta=1.0)
    assert w.shape == (3,)
    assert float(w.sum()) == pytest.approx(1.0)
    assert (w > 0).all()
    assert w[0] < w[1] < w[2]


def test_recap_weights_beta_controls_sharpness():
    """Large β ⇒ near-uniform; small β ⇒ peaked on the best."""
    a = np.array([0.0, 1.0])
    w_flat = recap_weights(a, beta=1e6)
    np.testing.assert_allclose(w_flat, [0.5, 0.5], atol=1e-6)
    w_sharp = recap_weights(a, beta=1e-3)
    assert w_sharp[1] > 0.99


def test_recap_weights_numerically_stable():
    """Huge advantages must not overflow (max-shifted softmax)."""
    w = recap_weights(np.array([1000.0, 1001.0, 999.0]), beta=1.0)
    assert np.isfinite(w).all()
    assert float(w.sum()) == pytest.approx(1.0)


def test_recap_weights_validates():
    """Empty / non-1-D input and β=0 raise ValueError."""
    with pytest.raises(ValueError):
        recap_weights(np.array([]))
    with pytest.raises(ValueError):
        recap_weights(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        recap_weights(np.array([1.0]), beta=0.0)


# ---------------------------------------------------------------------------
# AdvantageDistillation — config parsing + batch assembly (pure numpy)
# ---------------------------------------------------------------------------


def _distill(cfg=None) -> AdvantageDistillation:
    return AdvantageDistillation(policy=object(), cfg=cfg)


def test_distill_cfg_namespace_defaults():
    """gamma defaults to 0.9 (§3 tta namespace); beta extension defaults to 1.0."""
    d = _distill(None)
    assert d.gamma == 0.9
    assert d.beta == 1.0
    d2 = _distill({"tta": {"gamma": 0.5, "beta": 2.0}})
    assert (d2.gamma, d2.beta) == (0.5, 2.0)
    d3 = _distill({"gamma": 0.75})
    assert d3.gamma == 0.75


def test_trajectory_advantages_explicit_passthrough():
    """An explicit 'advantage' (B,) passes through unchanged."""
    d = _distill()
    adv = d._trajectory_advantages({"advantage": [1.0, 2.0, 3.0]}, b=3)
    np.testing.assert_allclose(adv, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        d._trajectory_advantages({"advantage": [1.0, 2.0]}, b=3)


def test_trajectory_advantages_assembled_from_batch():
    """(B,K) ΔE + per-sample success + scalar correction assemble per §5.6."""
    d = _distill({"gamma": 0.9})
    ed = np.array(  # MOCK synthetic per-step energy decreases, (B=3, K=2)
        [
            [0.1, 0.2],
            [0.3, -0.1],
            [0.0, 0.4],
        ]
    )
    batch = {
        "energy_decreases": ed,
        "task_success": np.array([True, False, True]),
        "human_correction": 0.5,  # scalar broadcast to all samples
    }
    adv = d._trajectory_advantages(batch, b=3)
    expected = np.array(
        [
            assemble_advantage(ed[0], True, 0.9, 0.5).sum(),
            assemble_advantage(ed[1], False, 0.9, 0.5).sum(),
            assemble_advantage(ed[2], True, 0.9, 0.5).sum(),
        ]
    )
    np.testing.assert_allclose(adv, expected)


def test_trajectory_advantages_missing_source_raises():
    """Neither 'advantage' nor 'energy_decreases' ⇒ ValueError."""
    d = _distill()
    with pytest.raises(ValueError):
        d._trajectory_advantages({}, b=2)
    with pytest.raises(ValueError):
        d._trajectory_advantages({"energy_decreases": np.zeros((2, 2, 2))}, b=2)


# ---------------------------------------------------------------------------
# torch-gated: AdvantageDistillation.loss
# ---------------------------------------------------------------------------


def _mock_policy(torch):
    """Deterministic policy: per-sample FM loss = mean(a1²); records cond keys."""
    import torch.nn as nn

    class MockPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_cond_keys = None
            self.seen_a1_shapes = []

        def fm_loss(self, a1, cond):
            self.seen_cond_keys = sorted(cond.keys())
            self.seen_a1_shapes.append(tuple(a1.shape))
            return (a1 ** 2).mean()

    return MockPolicy()


def test_distill_loss_matches_recap_weighting():
    """loss == Σ_i w_i·l_i with w = softmax(A/β); advantage keys reach policy."""
    torch = pytest.importorskip("torch")
    policy = _mock_policy(torch)
    d = AdvantageDistillation(policy, {"beta": 1.0})

    B, H, D = 3, 2, 4
    actions = np.array(  # MOCK
        [
            [[1.0, 0.0, -1.0, 0.5], [0.2, 0.2, 0.0, 0.0]],
            [[0.5, 0.5, 0.5, 0.5], [-0.5, 0.0, 1.0, 0.0]],
            [[0.1, 0.1, 0.1, 0.1], [0.0, 0.0, 0.0, 2.0]],
        ]
    )
    adv = np.array([0.0, 1.0, 3.0])  # MOCK trajectory advantages
    batch = {
        "actions": actions,
        "cond": {"z_t": np.zeros((B, 2, 3), dtype=np.float32)},
        "advantage": adv,
    }
    loss = d.loss(batch)

    # expected: per-sample l_i = mean(a1_i²), weighted by recap softmax
    l = np.array([float((actions[i] ** 2).mean()) for i in range(B)])
    w = recap_weights(adv, beta=1.0)
    expected = float((w * l).sum())
    assert float(loss) == pytest.approx(expected, rel=1e-5, abs=1e-7)

    # policy saw per-sample slices and the RECAP advantage conditioning key
    assert policy.seen_a1_shapes == [(1, H, D)] * B
    assert "advantage" in policy.seen_cond_keys
    assert "z_t" in policy.seen_cond_keys


def test_distill_loss_assembled_path_equals_explicit():
    """Assembling from ΔE + success gives the same loss as explicit advantages."""
    torch = pytest.importorskip("torch")
    p1, p2 = _mock_policy(torch), _mock_policy(torch)
    d1 = AdvantageDistillation(p1, {"gamma": 0.9})
    d2 = AdvantageDistillation(p2, {"gamma": 0.9})

    ed = np.array([[0.1, 0.2], [0.3, -0.1]])  # MOCK, (B=2, K=2)
    actions = np.ones((2, 2, 3), dtype=np.float32)
    cond = {"z_t": np.zeros((2, 2, 3), dtype=np.float32)}
    success = np.array([True, False])

    l_asm = d1.loss({"actions": actions, "cond": cond, "energy_decreases": ed,
                     "task_success": success})
    explicit = np.array(
        [assemble_advantage(ed[i], bool(success[i]), 0.9).sum() for i in range(2)]
    )
    l_exp = d2.loss({"actions": actions, "cond": cond, "advantage": explicit})
    assert float(l_asm) == pytest.approx(float(l_exp), rel=1e-6)


def test_distill_loss_gradients_flow():
    """backward() works and the loss stays attached to the action graph."""
    torch = pytest.importorskip("torch")
    policy = _mock_policy(torch)
    d = AdvantageDistillation(policy, {"beta": 1.0})
    actions = torch.randn(2, 2, 3, requires_grad=True)
    batch = {
        "actions": actions,
        "cond": {"z_t": torch.zeros(2, 2, 3)},
        "advantage": torch.tensor([0.0, 1.0]),
    }
    loss = d.loss(batch)
    loss.backward()
    # MockPolicy has no trainable params; the graph must still reach actions.
    assert torch.is_tensor(loss) and loss.ndim == 0 and torch.isfinite(loss)
    assert loss.requires_grad
    assert actions.grad is not None and torch.isfinite(actions.grad).all()


def test_distill_loss_validates_batch():
    """Malformed batches / policies raise clear errors."""
    torch = pytest.importorskip("torch")
    d = AdvantageDistillation(_mock_policy(torch), None)
    ok = {"actions": np.zeros((2, 2, 3)), "cond": {"z_t": np.zeros((2, 2, 3))},
          "advantage": [0.0, 1.0]}
    with pytest.raises(ValueError):
        d.loss({"cond": ok["cond"], "advantage": [0.0, 1.0]})  # no actions
    with pytest.raises(ValueError):
        d.loss({"actions": ok["actions"], "advantage": [0.0, 1.0]})  # no cond
    with pytest.raises(ValueError):
        d.loss({**ok, "actions": np.zeros((2, 2))})  # actions not (B,H,D)
    with pytest.raises(ValueError):
        d.loss({**ok, "cond": {"z_t": np.zeros((3, 2, 3))}})  # batch mismatch
    # policy without fm_loss
    d2 = AdvantageDistillation(object(), None)
    with pytest.raises(AttributeError):
        d2.loss(ok)