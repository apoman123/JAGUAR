"""LatentGoalFlow tests (proposal §4.8, §5.7, §7.2 RAG-1; INTERFACES §4.4).

Torch-gated: every test skips cleanly where torch is absent (local box);
the tests run on the training server. All data here is synthetic —
MOCK — pipeline check only, not research results.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from jaguar.models.lgf import LatentGoalFlow  # noqa: E402


def _tiny_lgf(**kw) -> LatentGoalFlow:
    """Tiny LatentGoalFlow for fast smoke/overfit tests."""
    defaults = dict(
        patch_dim=16, num_patches=9, subtask_dim=8, env_dim=4,
        hidden=32, depth=1, heads=4,
    )
    defaults.update(kw)
    return LatentGoalFlow(**defaults)


def _make_args(b: int = 2) -> tuple:
    """Synthetic (g1, z_t, subtask_emb, env) with tiny dims."""
    g1 = torch.randn(b, 9, 16)
    z_t = torch.randn(b, 9, 16)
    subtask_emb = torch.randn(b, 8)
    env = torch.randn(b, 4)
    return g1, z_t, subtask_emb, env


def test_fm_loss_scalar_finite_and_grad():
    """fm_loss returns a finite scalar and gradients flow (§5.7)."""
    torch.manual_seed(0)
    lgf = _tiny_lgf()
    g1, z_t, subtask_emb, env = _make_args(b=4)
    loss = lgf.fm_loss(g1, z_t, subtask_emb, env)
    assert loss.dim() == 0
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in lgf.parameters() if p.grad is not None]
    assert grads, "expected at least one parameter to receive a gradient"
    assert any(g.abs().sum() > 0 for g in grads)


def test_sample_goals_shape_default_j():
    """sample_goals defaults to J=8, steps=8 and returns (B, J, P, d)."""
    torch.manual_seed(1)
    lgf = _tiny_lgf()
    _, z_t, subtask_emb, env = _make_args(b=3)
    goals = lgf.sample_goals(z_t, subtask_emb, env)
    assert goals.shape == (3, 8, 9, 16)
    assert torch.isfinite(goals).all()
    assert not goals.requires_grad  # sample_goals() is @torch.no_grad


def test_sample_goals_shape_custom_j_steps():
    """sample_goals honours custom J/steps (§4.8 candidate count)."""
    torch.manual_seed(2)
    lgf = _tiny_lgf()
    _, z_t, subtask_emb, env = _make_args(b=2)
    goals = lgf.sample_goals(z_t, subtask_emb, env, J=3, steps=2)
    assert goals.shape == (2, 3, 9, 16)
    assert torch.isfinite(goals).all()


def test_sample_goals_diverse_across_j():
    """Independent noise per candidate → J goals are not identical.

    Distributional behaviour (§4.8: 取樣 J 個候選); MOCK data only.
    """
    torch.manual_seed(3)
    lgf = _tiny_lgf()
    _, z_t, subtask_emb, env = _make_args(b=1)
    goals = lgf.sample_goals(z_t, subtask_emb, env, J=4, steps=8)
    j0 = goals[0, 0].flatten()
    for j in range(1, 4):
        assert not torch.allclose(j0, goals[0, j].flatten()), (
            f"candidates J=0 and J={j} are identical — sampling collapsed"
        )


def test_shape_mismatch_raises():
    """Wrong patch/subtask/env dims raise a clear ValueError."""
    lgf = _tiny_lgf()
    g1, z_t, subtask_emb, env = _make_args(b=2)
    with pytest.raises(ValueError, match="g1 must have shape"):
        lgf.fm_loss(torch.randn(2, 5, 16), z_t, subtask_emb, env)
    with pytest.raises(ValueError, match="subtask_emb must have shape"):
        lgf.fm_loss(g1, z_t, torch.randn(2, 5), env)
    with pytest.raises(ValueError, match="env must have shape"):
        lgf.fm_loss(g1, z_t, subtask_emb, torch.randn(2, 5))


def test_batch_mismatch_raises():
    """Inconsistent leading batch dims raise."""
    lgf = _tiny_lgf()
    g1, z_t, subtask_emb, env = _make_args(b=2)
    with pytest.raises(ValueError, match="batch"):
        lgf.fm_loss(g1[:1], z_t, subtask_emb, env)


def test_overfit_one_batch_loss_decreases():
    """A tiny LGF overfits one fixed batch: FM loss decreases (§5.7).

    The target ``g1`` is correlated with the condition ``z_t`` (as in real
    training, where goal latents depend on the state), so a fixed batch is
    genuinely overfittable. MOCK — pipeline check only, not research
    results. Runtime target < 60 s.
    """
    torch.manual_seed(0)
    lgf = LatentGoalFlow(
        patch_dim=16, num_patches=9, subtask_dim=8, env_dim=4,
        hidden=64, depth=2, heads=4,
    )
    z = torch.randn(8, 9, 16)
    g1 = 0.5 * z + 0.05 * torch.randn(8, 9, 16)  # correlated with cond z_t
    z_t = z
    subtask_emb = torch.randn(8, 8)
    env = torch.randn(8, 4)
    opt = torch.optim.Adam(lgf.parameters(), lr=1e-2)
    losses = []
    for _ in range(500):
        loss = lgf.fm_loss(g1, z_t, subtask_emb, env)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(l == l for l in losses)  # no NaN
    first = sum(losses[:40]) / 40
    last = sum(losses[-40:]) / 40
    assert last < first, f"LGF loss did not decrease: {first:.4f} -> {last:.4f}"


def test_region_weights_not_generated():
    """The LGF docstring states region weights come from GroundingHead (§4.8)."""
    doc = (LatentGoalFlow.__doc__ or "") + (LatentGoalFlow.fm_loss.__doc__ or "")
    assert "GroundingHead" in doc
    assert "region weights" in doc.lower() or "region weight" in doc.lower()