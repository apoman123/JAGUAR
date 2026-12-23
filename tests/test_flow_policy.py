"""FlowPolicyHead tests (proposal §4.4, §5.4(i); INTERFACES §4.3, §6).

W4 refactor (P10.3): config-based construction via
:class:`~jaguar.modeling.configuration_jaguar.JaguarFlowPolicyConfig` and
:meth:`~jaguar.modeling.modeling_flow_policy.FlowPolicyHead.save_pretrained` /
``from_pretrained`` round-trip coverage. Every pre-refactor case is kept
(fm_loss grads, sample shapes fast/escalation, missing/mismatch cond keys
raise, overfit-one-batch loss decrease, cond-width rebuild warning).

Torch-gated: every test skips cleanly where torch (or transformers) is
absent (local box); the tests run on the training server. All data here is
synthetic — MOCK — pipeline check only, not research results.
"""

from __future__ import annotations

import warnings

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from jaguar.modeling.configuration_jaguar import (  # noqa: E402
    JaguarFlowPolicyConfig,
)
from jaguar.modeling.modeling_flow_policy import (  # noqa: E402
    COND_KEYS,
    ENV_DIM,
    PATCH_DIM,
    PROPRIO_DIM,
    SUBTASK_DIM,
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


def _tiny_config(**kw) -> JaguarFlowPolicyConfig:
    """Tiny FlowPolicyHead config for fast smoke/overfit tests."""
    defaults = dict(action_dim=8, chunk=4, hidden=32, depth=1, heads=4)
    defaults.update(kw)
    return JaguarFlowPolicyConfig(**defaults)


def _tiny_model(**kw) -> FlowPolicyHead:
    """Tiny FlowPolicyHead (config-first, INTERFACES §6.3)."""
    return FlowPolicyHead(_tiny_config(**kw))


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
    model = FlowPolicyHead(_tiny_config(hidden=64, depth=2))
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


def test_exported_width_constants():
    """Module exports the canonical §2 widths used by the rebuild mechanism."""
    assert (PATCH_DIM, SUBTASK_DIM, PROPRIO_DIM, ENV_DIM) == (384, 256, 256, 64)


def test_beta_weighting_distribution():
    """Flow times follow s ~ Beta(1.0, beta_s) (§4.3, π0/GR00T 式加權).

    Beta(1, b) has mean 1/(1+b): ``beta_s=0.5`` → ≈0.667 (tilt toward s→1);
    the default ``beta_s=0.999`` → ≈0.500 (near-uniform). Large sample +
    fixed seed keeps the assertion non-flaky. MOCK — synthetic draws only.
    """
    torch.manual_seed(3)
    tilted = _tiny_model(beta_s=0.5)
    s = tilted._sample_t(20000, torch.device("cpu"), torch.float32)
    assert s.dim() == 1 and s.numel() == 20000
    assert bool(((s >= 0.0) & (s <= 1.0)).all())
    assert 0.60 < s.mean().item() < 0.73  # Beta(1, 0.5) mean = 2/3
    uniform = _tiny_model()  # beta_s=0.999 default
    s2 = uniform._sample_t(20000, torch.device("cpu"), torch.float32)
    assert 0.45 < s2.mean().item() < 0.55  # near-uniform


def test_config_validation_propagates():
    """Config-level validation rules surface through model construction (§6.2)."""
    with pytest.raises(ValueError, match="divisible by heads"):
        _tiny_config(hidden=30)  # 30 % 4 != 0
    with pytest.raises(ValueError, match="beta_s"):
        _tiny_config(beta_s=-1.0)


def test_config_round_trip(tmp_path):
    """save_pretrained / from_pretrained preserves config + weights (§6.3)."""
    torch.manual_seed(4)
    model = _tiny_model()
    model.save_pretrained(tmp_path)
    loaded = FlowPolicyHead.from_pretrained(tmp_path)
    # Config fields round-trip.
    assert isinstance(loaded.config, JaguarFlowPolicyConfig)
    assert loaded.config.action_dim == model.config.action_dim
    assert loaded.config.chunk == model.config.chunk
    assert loaded.config.hidden == model.config.hidden
    assert loaded.config.depth == model.config.depth
    assert loaded.config.heads == model.config.heads
    assert loaded.config.beta_s == model.config.beta_s
    assert loaded.config.cond_dim == model.config.cond_dim
    # Weights round-trip bit-exact (keys + values).
    sd_model, sd_loaded = model.state_dict(), loaded.state_dict()
    assert set(sd_model) == set(sd_loaded)
    for k in sd_model:
        assert torch.equal(sd_model[k], sd_loaded[k]), f"weight mismatch: {k}"
    # Loaded model is functional (canonical widths → no rebuild warning).
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        loss = loaded.fm_loss(torch.randn(2, 4, 8), _make_cond(b=2))
        assert torch.isfinite(loss)
        chunk = loaded.sample(_make_cond(b=1), n=2, steps=2)
    assert chunk.shape == (2, 4, 8)
    assert torch.isfinite(chunk).all()