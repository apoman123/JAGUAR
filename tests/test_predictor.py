"""Predictor tests (proposal §4.2, §5.2; INTERFACES §4.1, §6.3).

Torch-gated: the whole module skips where torch is absent
(`pytest.importorskip` at module top, per INTERFACES §0.3). W4 refactor:
models are constructed from :class:`JaguarPredictorConfig` via
``jaguar.modeling.modeling_predictor`` (transformers style, INTERFACES §6).
Every legacy test case (shapes, known values, gradient flows) is preserved.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from jaguar.modeling.configuration_jaguar import JaguarPredictorConfig  # noqa: E402
from jaguar.modeling.modeling_predictor import (  # noqa: E402
    ActionConditionedPredictor,
    isotropic_gaussian_loss,
    multi_step_rollout_loss,
)

# Small config for fast local/server smoke tests.
SMALL = dict(
    patch_dim=8,
    num_patches=6,
    action_dim=4,
    proprio_dim=5,
    feas_dim=3,
    hidden=16,
    depth=2,
    heads=4,
    M=3,
    context_window=2,
    horizon=4,
)


def _make_config(**overrides) -> JaguarPredictorConfig:
    """Build a small predictor config with keyword overrides.

    Args:
        **overrides: Config keyword overrides.

    Returns:
        ``JaguarPredictorConfig`` instance.
    """
    cfg = dict(SMALL)
    cfg.update(overrides)
    return JaguarPredictorConfig(**cfg)


def _make_model(**overrides) -> ActionConditionedPredictor:
    """Build a small predictor from config with a fixed seed.

    Args:
        **overrides: Config keyword overrides.

    Returns:
        Seeded ``ActionConditionedPredictor`` in train mode.
    """
    torch.manual_seed(0)
    return ActionConditionedPredictor(_make_config(**overrides))


def _inputs(batch: int = 2, k: int = 4):
    """Random contract-shaped inputs.

    Args:
        batch: Batch size B.
        k: Number of future steps K.

    Returns:
        Tuple ``(z_ctx, actions, proprio, feas)`` with shapes
        (B, W, P, d), (B, K, action_dim), (B, K, proprio_dim), (B, K, feas_dim).
    """
    g = torch.Generator().manual_seed(1)
    w, p, d = SMALL["context_window"], SMALL["num_patches"], SMALL["patch_dim"]
    z_ctx = torch.randn(batch, w, p, d, generator=g)
    actions = torch.randn(batch, k, SMALL["action_dim"], generator=g)
    proprio = torch.randn(batch, k, SMALL["proprio_dim"], generator=g)
    feas = torch.randn(batch, k, SMALL["feas_dim"], generator=g)
    return z_ctx, actions, proprio, feas


# ---------------------------------------------------------------------------
# config-first construction (INTERFACES §6.3) + round-trips
# ---------------------------------------------------------------------------


def test_config_round_trip_to_dict_from_dict():
    """JaguarPredictorConfig survives to_dict → from_dict unchanged (§6.2)."""
    cfg = JaguarPredictorConfig(
        patch_dim=32, num_patches=16, hidden=32, depth=1, heads=2,
        M=2, context_window=2, horizon=4,
    )
    d = cfg.to_dict()
    cfg2 = JaguarPredictorConfig.from_dict(d)
    assert cfg2.model_type == "jaguar_predictor"
    assert cfg2.patch_dim == 32
    assert cfg2.num_patches == 16
    assert cfg2.action_dim == 78  # default preserved through round-trip
    assert cfg2.proprio_dim == 256
    assert cfg2.feas_dim == 3
    assert cfg2.hidden == 32
    assert cfg2.depth == 1
    assert cfg2.heads == 2
    assert cfg2.M == 2
    assert cfg2.context_window == 2
    assert cfg2.horizon == 4
    assert cfg2.use_rope is True and cfg2.adaln is True


def test_config_validation_lives_in_config():
    """Hyperparameter validation moved from the model into the config (§6.2)."""
    with pytest.raises(ValueError):
        JaguarPredictorConfig(hidden=17, heads=4)  # hidden % heads != 0
    with pytest.raises(ValueError):
        JaguarPredictorConfig(depth=0)


def test_task_example_config_forward():
    """The task's example config builds and runs the full forward contract."""
    torch.manual_seed(0)
    config = JaguarPredictorConfig(
        patch_dim=32, num_patches=16, hidden=32, depth=1, heads=2,
        M=2, context_window=2, horizon=4,
    )
    model = ActionConditionedPredictor(config)
    g = torch.Generator().manual_seed(3)
    z_ctx = torch.randn(2, 2, 16, 32, generator=g)
    actions = torch.randn(2, 4, config.action_dim, generator=g)
    proprio = torch.randn(2, 4, config.proprio_dim, generator=g)
    feas = torch.randn(2, 4, config.feas_dim, generator=g)
    out = model(z_ctx, actions, proprio, feas)
    assert out["pred_z"].shape == (2, 2, 4, 16, 32)
    assert out["log_sigma"].shape == (2, 4, 16, 32)
    assert out["com_traj"].shape == (2, 4, 3)
    assert out["base_vel"].shape == (2, 4, 3)
    assert torch.isfinite(out["pred_z"]).all()


def test_save_pretrained_from_pretrained_round_trip(tmp_path):
    """save_pretrained → from_pretrained reproduces outputs exactly (§6.3)."""
    model = _make_model()
    z_ctx, actions, proprio, feas = _inputs(batch=1, k=2)
    ref = model(z_ctx, actions, proprio, feas)["pred_z"]
    model.save_pretrained(tmp_path)
    loaded = ActionConditionedPredictor.from_pretrained(tmp_path)
    assert isinstance(loaded.config, JaguarPredictorConfig)
    out = loaded(z_ctx, actions, proprio, feas)["pred_z"]
    assert torch.allclose(ref, out, atol=1e-6)


def test_custom_inits_applied():
    """_init_weights customizations: adaLN-zero modulation + RoPE tables (§6.3)."""
    model = _make_model()
    # adaLN-zero: decoder modulation projections start at exact zero.
    for block in model.dec_blocks:
        ada_lin = getattr(block, "ada_lin", None)
        assert ada_lin is not None
        assert torch.all(ada_lin.weight == 0)
        assert torch.all(ada_lin.bias == 0)
    # RoPE frequency tables filled (deterministic non-persistent buffers).
    assert model.rope_cos.shape == (SMALL["num_patches"], model.head_dim // 2)
    assert torch.isfinite(model.rope_cos).all() and torch.isfinite(model.rope_sin).all()
    assert model.rope_cos.abs().sum() > 0
    # Frame embedding initialized (normal std=0.02), not left at zeros.
    assert model.frame_emb.abs().sum() > 0


# ---------------------------------------------------------------------------
# forward contract shapes (§4.1)
# ---------------------------------------------------------------------------


def test_forward_output_shapes():
    """forward returns the four contract keys with the documented shapes."""
    model = _make_model()
    z_ctx, actions, proprio, feas = _inputs(batch=2, k=4)
    out = model(z_ctx, actions, proprio, feas)
    assert set(out) == {"pred_z", "log_sigma", "com_traj", "base_vel"}
    assert out["pred_z"].shape == (2, SMALL["M"], 4, SMALL["num_patches"], SMALL["patch_dim"])
    assert out["log_sigma"].shape == (2, 4, SMALL["num_patches"], SMALL["patch_dim"])
    assert out["com_traj"].shape == (2, 4, 3)
    assert out["base_vel"].shape == (2, 4, 3)
    for value in out.values():
        assert torch.isfinite(value).all()


def test_forward_variable_horizon():
    """K is taken from the actions length, not fixed to the horizon."""
    model = _make_model()
    z_ctx, actions, proprio, feas = _inputs(batch=1, k=2)
    out = model(z_ctx, actions, proprio, feas)
    assert out["pred_z"].shape[2] == 2
    assert out["log_sigma"].shape[1] == 2


def test_forward_rejects_bad_shapes():
    """Shape violations raise ValueError (contract enforcement).

    Includes the server-verification proprio fix: proprio must be
    (B, K, proprio_dim) — a wrong K is rejected, not silently accepted.
    """
    model = _make_model()
    z_ctx, actions, proprio, feas = _inputs()
    with pytest.raises(ValueError):
        model(z_ctx[:, :1], actions, proprio, feas)  # wrong W
    with pytest.raises(ValueError):
        model(z_ctx, actions[:, :, :2], proprio, feas)  # wrong action_dim
    with pytest.raises(ValueError):
        model(z_ctx, actions, proprio[:, :1], feas)  # wrong proprio K
    with pytest.raises(ValueError):
        model(z_ctx, actions, proprio[:, :, :1], feas)  # wrong proprio_dim
    with pytest.raises(ValueError):
        model(z_ctx[:, :, :3], actions, proprio, feas)  # wrong num_patches
    with pytest.raises(ValueError):
        model(z_ctx, actions, proprio, torch.randn(2, 4, 2))  # wrong feas_dim


def test_forward_ablation_switches():
    """use_rope=False and adaln=False paths produce valid outputs (§8.7 ablations)."""
    for kwargs in ({"use_rope": False}, {"adaln": False}, {"use_rope": False, "adaln": False}):
        model = _make_model(**kwargs)
        z_ctx, actions, proprio, feas = _inputs(batch=2, k=3)
        out = model(z_ctx, actions, proprio, feas)
        assert out["pred_z"].shape == (2, SMALL["M"], 3, SMALL["num_patches"], SMALL["patch_dim"])
        assert torch.isfinite(out["pred_z"]).all()


# ---------------------------------------------------------------------------
# rollout (§5.2 stop-gradient recursion)
# ---------------------------------------------------------------------------


def test_rollout_shapes():
    """rollout returns (B, M, steps, P, d); steps defaults to the horizon."""
    model = _make_model()
    g = torch.Generator().manual_seed(2)
    z0 = torch.randn(2, SMALL["num_patches"], SMALL["patch_dim"], generator=g)
    actions = torch.randn(2, SMALL["horizon"], SMALL["action_dim"], generator=g)
    y_default = model.rollout(z0, actions)
    assert y_default.shape == (2, SMALL["M"], SMALL["horizon"], SMALL["num_patches"], SMALL["patch_dim"])
    y_two = model.rollout(z0, actions, steps=2)
    assert y_two.shape == (2, SMALL["M"], 2, SMALL["num_patches"], SMALL["patch_dim"])
    # steps > action length cycles the actions.
    y_six = model.rollout(z0, actions, steps=6)
    assert y_six.shape == (2, SMALL["M"], 6, SMALL["num_patches"], SMALL["patch_dim"])
    assert torch.isfinite(y_default).all() and torch.isfinite(y_six).all()


def test_rollout_first_step_matches_forward():
    """The first rollout step equals forward on the replicated context window."""
    model = _make_model()
    g = torch.Generator().manual_seed(3)
    z0 = torch.randn(2, SMALL["num_patches"], SMALL["patch_dim"], generator=g)
    actions = torch.randn(2, 2, SMALL["action_dim"], generator=g)
    w = SMALL["context_window"]
    ctx = z0.unsqueeze(1).expand(-1, w, -1, -1)
    ref = model(ctx, actions[:, :1], actions.new_zeros(2, 1, SMALL["proprio_dim"]),
                actions.new_zeros(2, 1, SMALL["feas_dim"]))["pred_z"][:, :, 0]
    y = model.rollout(z0, actions, steps=2)
    assert torch.allclose(y[:, :, 0], ref, atol=1e-6)


def test_rollout_stop_gradient_between_steps():
    """Gradients do not flow through rolled steps (§5.2 sg recursion).

    Structural check: the gradient of the second (rolled) step's output w.r.t.
    the first step's output must be zero/None, because the feedback enters the
    context window detached. Also verifies the rollout values match a manual
    chain with explicit detach, and that gradients still reach z0/params.
    """
    model = _make_model()
    g = torch.Generator().manual_seed(4)
    z0 = torch.randn(2, SMALL["num_patches"], SMALL["patch_dim"], generator=g, requires_grad=True)
    actions = torch.randn(2, 2, SMALL["action_dim"], generator=g)
    proprio = torch.randn(2, 2, SMALL["proprio_dim"], generator=g)
    feas = torch.randn(2, 2, SMALL["feas_dim"], generator=g)
    w = SMALL["context_window"]

    y = model.rollout(z0, actions, steps=2, proprio=proprio, feas=feas)
    assert y.shape == (2, SMALL["M"], 2, SMALL["num_patches"], SMALL["patch_dim"])

    # Value-level: step 1 equals a manual chain whose feedback is detached.
    ctx0 = torch.stack([z0] * w, dim=1)
    out0 = model(ctx0, actions[:, :1], proprio[:, :1], feas[:, :1])["pred_z"][:, :, 0]
    fb = out0.mean(dim=1).detach()
    ctx1 = torch.stack([z0] * (w - 1) + [fb], dim=1)
    out1 = model(ctx1, actions[:, 1:2], proprio[:, 1:2], feas[:, 1:2])["pred_z"][:, :, 0]
    assert torch.allclose(y[:, :, 1], out1, atol=1e-6)

    # Structural: the rolled step's loss has no gradient path to step-0 output.
    g0 = torch.autograd.grad(y[:, :, 1].sum(), y[:, :, 0], allow_unused=True)[0]
    assert g0 is None or torch.allclose(g0, torch.zeros_like(g0), atol=1e-8)

    # Gradients still reach the true context z0 (and the parameters, see the
    # dedicated parameter-gradient test below).
    gz, = torch.autograd.grad(y[:, :, 1].sum(), z0)
    assert gz is not None and torch.isfinite(gz).all() and gz.abs().sum() > 0


def test_rollout_gradient_flows_to_parameters():
    """Backward through a rollout populates model-parameter gradients."""
    model = _make_model()
    g = torch.Generator().manual_seed(5)
    z0 = torch.randn(2, SMALL["num_patches"], SMALL["patch_dim"], generator=g)
    actions = torch.randn(2, 3, SMALL["action_dim"], generator=g)
    y = model.rollout(z0, actions, steps=3)
    y.sum().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no parameter received gradient through rollout"
    assert all(torch.isfinite(gr).all() for gr in grads)


def test_rollout_rejects_bad_shapes():
    """Bad z0 / actions shapes raise ValueError."""
    model = _make_model()
    g = torch.Generator().manual_seed(6)
    z0 = torch.randn(2, SMALL["num_patches"], SMALL["patch_dim"], generator=g)
    actions = torch.randn(2, 2, SMALL["action_dim"], generator=g)
    with pytest.raises(ValueError):
        model.rollout(z0[:, :2], actions)  # wrong P
    with pytest.raises(ValueError):
        model.rollout(z0, actions[:, :, :2])  # wrong action_dim
    with pytest.raises(ValueError):
        model.rollout(z0, actions, steps=0)  # steps < 1


# ---------------------------------------------------------------------------
# ensemble variance (N3 risk signal, §5.2)
# ---------------------------------------------------------------------------


def test_ensemble_variance_shapes_and_values():
    """ensemble_variance reduces (B, M, ...) → (B, ...) with known values."""
    ev = ActionConditionedPredictor.ensemble_variance
    # Known value: heads [1, 3] → mean 2 → var = ((1-2)² + (3-2)²)/2 = 1.
    pred = torch.tensor([[[1.0], [3.0]]])  # (B=1, M=2, F=1)
    assert torch.allclose(ev(pred), torch.tensor([[1.0]]))
    # 5-D contract shape (B, M, K, P, d) → (B, K, P, d).
    pred5 = torch.randn(2, SMALL["M"], 3, SMALL["num_patches"], SMALL["patch_dim"])
    assert ev(pred5).shape == (2, 3, SMALL["num_patches"], SMALL["patch_dim"])
    # Single-step shape (B, M, P, d) → (B, P, d) (energy-module input).
    pred4 = torch.randn(2, SMALL["M"], SMALL["num_patches"], SMALL["patch_dim"])
    assert ev(pred4).shape == (2, SMALL["num_patches"], SMALL["patch_dim"])
    # Identical heads → zero variance.
    base = torch.randn(2, 1, 4, 3)
    same = base.expand(2, SMALL["M"], 4, 3)
    assert torch.allclose(ev(same), torch.zeros(2, 4, 3), atol=1e-6)
    with pytest.raises(ValueError):
        ev(torch.randn(4))  # no M axis


def test_ensemble_variance_feeds_energy_shape():
    """The variance of a rollout is a valid energy-module ensemble_var input."""
    model = _make_model()
    g = torch.Generator().manual_seed(7)
    z0 = torch.randn(2, SMALL["num_patches"], SMALL["patch_dim"], generator=g)
    actions = torch.randn(2, 2, SMALL["action_dim"], generator=g)
    y = model.rollout(z0, actions, steps=2)  # (B, M, K, P, d)
    var = ActionConditionedPredictor.ensemble_variance(y)
    assert var.shape == (2, 2, SMALL["num_patches"], SMALL["patch_dim"])
    assert (var >= 0).all() and torch.isfinite(var).all()


# ---------------------------------------------------------------------------
# Losses (§5.2) — known values + smoke
# ---------------------------------------------------------------------------


def test_multi_step_rollout_loss_known_value():
    """SmoothL1(0, 2) = 1.5 with M=1, K=1 and uniform weights (§5.2)."""
    pred = torch.zeros(1, 1, 1, 1, 1)
    target = torch.full((1, 1, 1, 1), 2.0)
    loss = multi_step_rollout_loss(pred, target)
    assert loss.item() == pytest.approx(1.5, abs=1e-6)
    # Targets are stop-gradient: gradient reaches pred, never the targets.
    pred_g = pred.clone().requires_grad_(True)
    target_g = target.clone().requires_grad_(True)
    multi_step_rollout_loss(pred_g, target_g).backward()
    assert target_g.grad is None
    assert pred_g.grad is not None


def test_multi_step_rollout_loss_weights_and_shape():
    """Per-step weights apply; shape mismatches raise.

    targets_z is strictly 4-dim (B, K, P, d) per the contract.
    """
    pred = torch.zeros(2, 2, 3, 4, 5)
    target = torch.randn(2, 3, 4, 5)
    loss = multi_step_rollout_loss(pred, target, weights=torch.tensor([1.0, 0.0, 0.0]))
    assert loss.shape == ()
    assert torch.isfinite(loss)
    with pytest.raises(ValueError):
        multi_step_rollout_loss(pred, target, weights=torch.tensor([1.0, 0.0]))
    with pytest.raises(ValueError):
        multi_step_rollout_loss(pred, target[:, :2])
    with pytest.raises(ValueError):
        multi_step_rollout_loss(pred, target.unsqueeze(1))  # 5-dim targets rejected


def test_isotropic_gaussian_loss_known_values():
    """NLL = err²/(2σ²) + log σ with a σ floor (LeWAM constraint, §5.2)."""
    pred = torch.ones(1, 2, 1, 3, 4)  # (B, M, K, P, d)
    target = torch.zeros(1, 1, 3, 4)  # (B, K, P, d) — module contract (4-dim)
    log_sigma = torch.zeros(1, 1, 1, 3, 4)  # (B, M'=1, K, P, d); σ = 1 → NLL = 0.5
    loss = isotropic_gaussian_loss(log_sigma, pred, target)
    assert loss.item() == pytest.approx(0.5, abs=1e-6)
    # σ floor: log_sigma = -100 clamps to -5; err = 0 → NLL = -5.
    log_floor = torch.full((1, 1, 1, 3, 4), -100.0)
    loss_floor = isotropic_gaussian_loss(log_floor, target, target)
    assert loss_floor.item() == pytest.approx(-5.0, abs=1e-6)
    # Shared log_sigma (B, K, P, d) broadcasts over M heads.
    loss_shared = isotropic_gaussian_loss(torch.zeros(1, 1, 3, 4), pred, target)
    assert loss_shared.item() == pytest.approx(0.5, abs=1e-6)
    with pytest.raises(ValueError):
        isotropic_gaussian_loss(torch.zeros(1, 1, 3), pred, target)


def test_small_batch_overfit_smoke():
    """Smoke: a tiny fixed batch's rollout loss decreases over Adam steps."""
    torch.manual_seed(11)
    model = _make_model()
    g = torch.Generator().manual_seed(12)
    z0 = torch.randn(2, SMALL["num_patches"], SMALL["patch_dim"], generator=g)
    actions = torch.randn(2, 3, SMALL["action_dim"], generator=g)
    targets = torch.randn(2, 3, SMALL["num_patches"], SMALL["patch_dim"], generator=g)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    losses = []
    for _ in range(80):
        opt.zero_grad()
        y = model.rollout(z0, actions, steps=3)
        loss = multi_step_rollout_loss(y, targets)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    early = sum(losses[:10]) / 10.0
    late = sum(losses[-10:]) / 10.0
    assert late < early, f"loss did not decrease ({early} → {late})"