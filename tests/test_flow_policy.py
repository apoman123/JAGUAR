"""FlowPolicyHead tests (proposal §4.4, §5.4(i); INTERFACES §4.3).

Torch-gated: every test skips cleanly where torch is absent (local box);
the tests run on the training server. All data here is synthetic —
MOCK — pipeline check only, not research results.
"""

from __future__ import annotations

import warnings

import pytest

torch = pytest.importorskip("torch")

from jaguar.models.flow_policy import (  # noqa: E402
    COND_KEYS,
    FlowPolicyHead,
)


def _make_cond(b: int = 2, p: int = 4, d: int = 384) -> dict:
    """Synthetic cond dict with canonical widths (INTERFACES §2)."""
    return {
        "z_t": torch.randn(b, p, d),
        "goal": torch.randn(b, p, d),
        "subtask_emb": torch.randn(b, 256),
        "proprio": torch.randn(b, 256),
        "env": torch.randn(b, 64),
    }


def _tiny_model(**kw) -> FlowPolicyHead:
    """Tiny FlowPolicyHead for fast smoke/overfit tests."""
    defaults = dict(action_dim=8, chunk=4, hidden=32, depth=1, heads=4)
    defaults.update(kw)
    return FlowPolicyHead(**defaults)


def test_fm_loss_scalar_finite_and_grad():
    """fm_loss returns a finite scalar and gradients flow (§5.4(i))."""
    torch.manual_seed(0)
    model = _tiny_model()
    a1 = torch.randn(4, 4, 8)  # MOCK — pipeline check only
    cond = _make_cond(b=4)
    loss = model.fm_loss(a1, cond)
    assert loss.dim() == 0
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "expected at least one parameter to receive a gradient"
    assert any(g.abs().sum() > 0 for g in grads)


def test_sample_shapes_fast_and_escalation():
    """sample() honours the (n, H, action_dim) contract for both paths.

    Fast path n=1/steps=4 (K_e=4) and escalation n=32 (§4.4, §5.4(i)).
    """
    torch.manual_seed(1)
    model = _tiny_model()
    cond = _make_cond(b=1)
    fast = model.sample(cond, n=1, steps=4)
    assert fast.shape == (1, 4, 8)
    assert torch.isfinite(fast).all()
    assert not fast.requires_grad  # sample() is @torch.no_grad
    esc = model.sample(cond, n=32, steps=4)
    assert esc.shape == (32, 4, 8)
    assert torch.isfinite(esc).all()


def test_missing_cond_key_raises():
    """A missing cond-dict key is a caller error (§2/§4.3)."""
    model = _tiny_model()
    cond = _make_cond(b=2)
    del cond["env"]
    with pytest.raises(ValueError, match="missing required key"):
        model.fm_loss(torch.randn(2, 4, 8), cond)


def test_cond_dim_mismatch_raises():
    """An explicit cond_dim that disagrees with the cond dict raises."""
    model = _tiny_model(cond_dim=999)
    with pytest.raises(ValueError, match="cond_dim"):
        model.fm_loss(torch.randn(2, 4, 8), _make_cond(b=2))


def test_cond_width_rebuild_warns():
    """Non-canonical cond widths rebuild the projections with a warning."""
    torch.manual_seed(2)
    model = _tiny_model()
    cond = _make_cond(b=2, d=16)  # non-canonical patch width → rebuild
    with pytest.warns(UserWarning, match="cond widths"):
        loss = model.fm_loss(torch.randn(2, 4, 8), cond)
    assert torch.isfinite(loss)
    # Second call uses the rebuilt projections — no further warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        loss2 = model.fm_loss(torch.randn(2, 4, 8), cond)
    assert torch.isfinite(loss2)


def test_sample_requires_batch_one():
    """sample() is single-context inference (B=1, §2 batch convention)."""
    model = _tiny_model()
    with pytest.raises(ValueError, match="single-context"):
        model.sample(_make_cond(b=2), n=1, steps=4)


def test_bad_a1_shape_raises():
    """fm_loss validates the (B, chunk, action_dim) shape."""
    model = _tiny_model()
    with pytest.raises(ValueError, match="a1 must have shape"):
        model.fm_loss(torch.randn(2, 5, 8), _make_cond(b=2))  # wrong chunk


def test_overfit_one_batch_loss_decreases():
    """A tiny model overfits one fixed batch: FM loss decreases (§5.4(i)).

    The target ``a1`` is correlated with the condition (as in real training,
    where action chunks depend on the state), so a fixed batch is genuinely
    overfittable and the loss decrease is not masked by irreducible noise.
    MOCK — pipeline check only, not research results. Runtime target < 60 s.
    """
    torch.manual_seed(0)
    model = FlowPolicyHead(action_dim=8, chunk=4, hidden=64, depth=2, heads=4)
    z = torch.randn(8, 4, 384)
    cond = {
        "z_t": z,
        "goal": torch.randn(8, 4, 384),
        "subtask_emb": torch.randn(8, 256),
        "proprio": torch.randn(8, 256),
        "env": torch.randn(8, 64),
    }
    base = z.mean(dim=1)[:, :8]  # (8, 8) — recoverable from the z_t cond token
    a1 = 0.5 * base.unsqueeze(1) + 0.05 * torch.randn(8, 4, 8)  # (8, 4, 8)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(500):
        loss = model.fm_loss(a1, cond)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(l == l for l in losses)  # no NaN
    first = sum(losses[:40]) / 40
    last = sum(losses[-40:]) / 40
    assert last < first, f"FM loss did not decrease: {first:.4f} -> {last:.4f}"


def test_cond_keys_contract():
    """COND_KEYS matches the five-key §4.3 contract."""
    assert set(COND_KEYS) == {"z_t", "goal", "subtask_emb", "proprio", "env"}