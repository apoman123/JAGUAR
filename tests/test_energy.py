"""Energy tests (proposal §4.3, §5.3, Proposition 0; INTERFACES §4.2, §6.4).

The pure-numpy core runs locally without torch; the torch cross-check
section is gated INSIDE each test function (``pytest.importorskip``), so the
numpy tests still run where torch is absent (INTERFACES §0.3). W4 refactor:
imports moved to ``jaguar.modeling.modeling_energy``; the torch-tolerant
design (kwargs API + optional duck-typed config) is covered by new tests.
Every legacy test case (Prop 0 equality 1e-9, term known values, torch-vs-
numpy mirror tol 1e-5, gradient flows) is preserved.
"""

from __future__ import annotations

import numpy as np
import pytest

from jaguar.modeling.modeling_energy import (
    DIST_OPTIONS,
    SpatialDecomposedEnergy,
    spatial_energy_np,
    vjepa2ac_l1_energy_np,
)


# ---------------------------------------------------------------------------
# Pure-numpy tests (run locally; no torch)
# ---------------------------------------------------------------------------


def test_vjepa2ac_l1_known_answer():
    """vjepa2ac_l1_energy_np is the global mean absolute difference (§5.3)."""
    pred = np.array([[1.0, 2.0], [3.0, 4.0]])
    goal = np.zeros((2, 2))
    assert vjepa2ac_l1_energy_np(pred, goal) == pytest.approx(2.5, abs=1e-12)
    # Identical inputs → zero energy.
    assert vjepa2ac_l1_energy_np(pred, pred) == pytest.approx(0.0, abs=1e-12)


def test_prop0_exact_degeneration():
    """Prop 0: R=1, global mask, l1, lam=mu=nu=0 → V-JEPA 2-AC global L1."""
    rng = np.random.default_rng(0)
    pred = rng.normal(size=(5, 3))
    goal = rng.normal(size=(5, 3))
    full_mask = np.ones((1, 5))  # R=1, Ω_1 = global
    energy = spatial_energy_np(
        pred, goal, full_mask, lam=0.0, mu=0.0, nu=0.0, dist="l1"
    )
    reference = vjepa2ac_l1_energy_np(pred, goal)
    assert abs(energy - reference) <= 1e-9
    # Literal contract example: single patch, region_weights=[[1.0]].
    pred1 = np.array([[1.5, -2.0]])
    goal1 = np.array([[0.5, 0.0]])
    energy1 = spatial_energy_np(pred1, goal1, [[1.0]], lam=0.0, mu=0.0, nu=0.0)
    ref1 = vjepa2ac_l1_energy_np(pred1, goal1)
    assert abs(energy1 - ref1) <= 1e-9


def test_degenerate_check_method():
    """SpatialDecomposedEnergy.degenerate_check passes on the numpy path."""
    rng = np.random.default_rng(1)
    pred = rng.normal(size=(6, 4))
    goal = rng.normal(size=(6, 4))
    result = SpatialDecomposedEnergy().degenerate_check(pred, goal)
    assert result["passed"]
    assert result["max_abs_diff"] <= 1e-9


def test_term1_region_goal_match():
    """Term 1 is the mask-mass-weighted region distance (Σ_r ω_r = 1)."""
    # 4 patches, 1 dim: patches 0,1 perfect; patches 2,3 off by 10.
    pred = np.zeros((4, 1))
    goal = np.array([[0.0], [0.0], [10.0], [10.0]])  # per-patch dist [0,0,10,10]
    # Region A = patches 0,1 (mass 2, mean dist 0); region B = patches 1,2,3
    # (mass 3, mean dist 20/3) → ω = [2/5, 3/5] → E = 0.6 * 20/3 = 4.0.
    # (Overlapping masks keep the decomposition non-degenerate; disjoint
    # masks reduce exactly to the global mean by construction.)
    rw = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0]])
    energy = spatial_energy_np(pred, goal, rw, lam=0.0, mu=0.0, nu=0.0, dist="l1")
    assert energy == pytest.approx(4.0, abs=1e-12)
    # A single global region gives the plain mean (5.0).
    energy_global = spatial_energy_np(
        pred, goal, np.ones((1, 4)), lam=0.0, mu=0.0, nu=0.0, dist="l1"
    )
    assert energy_global == pytest.approx(5.0, abs=1e-12)
    # Perfect prediction → zero term-1 energy for any mask.
    assert spatial_energy_np(goal, goal, rw, lam=0.0, mu=0.0, nu=0.0) == pytest.approx(
        0.0, abs=1e-12
    )


def test_dist_variants_known_answers():
    """l1 / smooth_l1 / l2 per-patch distances match hand-computed values."""
    mask = np.array([[1.0]])
    # |diff| = 0.5 (< beta=1): l1 = 0.5, smooth_l1 = 0.5*0.25, l2 = 0.5.
    pred_small = np.array([[0.5]])
    goal_zero = np.array([[0.0]])
    assert spatial_energy_np(pred_small, goal_zero, mask, dist="l1") == pytest.approx(0.5, abs=1e-12)
    assert spatial_energy_np(pred_small, goal_zero, mask, dist="smooth_l1") == pytest.approx(0.125, abs=1e-12)
    assert spatial_energy_np(pred_small, goal_zero, mask, dist="l2") == pytest.approx(0.5, abs=1e-12)
    # |diff| = 2.0 (>= beta): l1 = 2.0, smooth_l1 = 1.5, l2 = 2.0.
    pred_big = np.array([[2.0]])
    assert spatial_energy_np(pred_big, goal_zero, mask, dist="l1") == pytest.approx(2.0, abs=1e-12)
    assert spatial_energy_np(pred_big, goal_zero, mask, dist="smooth_l1") == pytest.approx(1.5, abs=1e-12)
    assert spatial_energy_np(pred_big, goal_zero, mask, dist="l2") == pytest.approx(2.0, abs=1e-12)
    assert DIST_OPTIONS == ("l1", "smooth_l1", "l2")


def test_term2_ensemble_variance_additive():
    """Term 2 adds exactly lam * mean(ensemble_var) (proposal §5.2 N3)."""
    rng = np.random.default_rng(2)
    pred = rng.normal(size=(4, 3))
    goal = rng.normal(size=(4, 3))
    mask = np.ones((1, 4))
    ev = np.abs(rng.normal(size=(4, 3)))
    base = spatial_energy_np(pred, goal, mask, lam=0.0, mu=0.0, nu=0.0, ensemble_var=ev)
    with_lam = spatial_energy_np(pred, goal, mask, lam=2.0, mu=0.0, nu=0.0, ensemble_var=ev)
    assert with_lam - base == pytest.approx(2.0 * float(ev.mean()), abs=1e-12)


def test_term3_feasibility_penalty():
    """Term 3 is mu * [hinge(margin) + shortfall + hinge(err - err_max)] (§5.8)."""
    rng = np.random.default_rng(3)
    pred = rng.normal(size=(3, 2))
    goal = rng.normal(size=(3, 2))
    mask = np.ones((1, 3))
    base = spatial_energy_np(pred, goal, mask, lam=0.0, mu=0.0, nu=0.0)
    # Bad report: margin=-1 (hinge 1), shortfall 0.5, err 2.0 (hinge 1) → Φ=2.5.
    bad = np.array([-1.0, 0.5, 2.0])
    penalized = spatial_energy_np(pred, goal, mask, lam=0.0, mu=3.0, nu=0.0, feasibility=bad)
    assert penalized - base == pytest.approx(3.0 * 2.5, abs=1e-12)
    # Good report: margin 1, no shortfall, err under budget → Φ=0.
    good = np.array([1.0, 0.0, 0.5])
    clean = spatial_energy_np(pred, goal, mask, lam=0.0, mu=3.0, nu=0.0, feasibility=good)
    assert clean == pytest.approx(base, abs=1e-12)


def test_term4_balance_penalty():
    """Term 4 is nu * hinge(-CoM margin distance) (§4.3 balance)."""
    rng = np.random.default_rng(4)
    pred = rng.normal(size=(3, 2))
    goal = rng.normal(size=(3, 2))
    mask = np.ones((1, 3))
    base = spatial_energy_np(pred, goal, mask, lam=0.0, mu=0.0, nu=0.0)
    # CoM outside the support polygon (negative margin) → positive penalty.
    penalized = spatial_energy_np(
        pred, goal, mask, lam=0.0, mu=0.0, nu=2.0, balance=np.array([-0.75])
    )
    assert penalized - base == pytest.approx(2.0 * 0.75, abs=1e-12)
    # Stable stance (positive margin) → no penalty.
    stable = spatial_energy_np(
        pred, goal, mask, lam=0.0, mu=0.0, nu=2.0, balance=np.array([1.0])
    )
    assert stable == pytest.approx(base, abs=1e-12)


def test_zero_weights_kill_terms_2_to_4():
    """lam=mu=nu=0 reduces the energy to term 1 even with bad inputs."""
    rng = np.random.default_rng(5)
    pred = rng.normal(size=(5, 3))
    goal = rng.normal(size=(5, 3))
    mask = np.ones((1, 5))
    bad_inputs = dict(
        ensemble_var=np.abs(rng.normal(size=(5, 3))) + 5.0,
        feasibility=np.array([-3.0, 2.0, 9.0]),
        balance=np.array([-2.0]),
    )
    energy = spatial_energy_np(pred, goal, mask, lam=0.0, mu=0.0, nu=0.0, **bad_inputs)
    reference = vjepa2ac_l1_energy_np(pred, goal)
    assert abs(energy - reference) <= 1e-9


def test_invalid_dist_and_shapes_raise():
    """Unknown dist / mismatched shapes raise ValueError."""
    pred = np.zeros((3, 2))
    goal = np.zeros((3, 2))
    mask = np.ones((1, 3))
    with pytest.raises(ValueError):
        spatial_energy_np(pred, goal, mask, dist="cosine")
    with pytest.raises(ValueError):
        spatial_energy_np(pred, goal, np.ones((1, 4)))  # mask patches != P
    with pytest.raises(ValueError):
        spatial_energy_np(pred, goal, mask, feasibility=np.array([1.0, 0.0]))  # size != 3
    with pytest.raises(ValueError):
        vjepa2ac_l1_energy_np(pred, np.zeros((2, 2)))


# ---------------------------------------------------------------------------
# Construction API: kwargs + optional duck-typed config (INTERFACES §6.4)
# ---------------------------------------------------------------------------


def test_kwargs_api_defaults_and_overrides():
    """Kwargs API preserved: defaults lam=mu=nu=1.0, dist="l1" (§3 energy)."""
    model = SpatialDecomposedEnergy()
    assert (model.lam, model.mu, model.nu, model.dist) == (1.0, 1.0, 1.0, "l1")
    model = SpatialDecomposedEnergy(lam=2.0, mu=0.5, nu=3.0, dist="l2")
    assert (model.lam, model.mu, model.nu, model.dist) == (2.0, 0.5, 3.0, "l2")
    with pytest.raises(ValueError):
        SpatialDecomposedEnergy(dist="cosine")


def test_optional_config_first_arg_duck_typed():
    """Optional duck-typed config first arg; kwargs override config (§6.4)."""

    class _StubEnergyConfig:
        """Duck-typed stand-in for JaguarEnergyConfig (torch-free test)."""

        lam = 2.0
        mu = 4.0
        nu = 8.0
        dist = "smooth_l1"

    from_config = SpatialDecomposedEnergy(_StubEnergyConfig())
    assert (from_config.lam, from_config.mu, from_config.nu) == (2.0, 4.0, 8.0)
    assert from_config.dist == "smooth_l1"
    # Explicit kwargs win over config attributes.
    overridden = SpatialDecomposedEnergy(_StubEnergyConfig(), lam=0.0, dist="l2")
    assert overridden.lam == 0.0 and overridden.dist == "l2"
    assert overridden.mu == 4.0  # untouched attribute falls through from config
    # Partial config: missing attributes fall back to class defaults.

    class _PartialConfig:
        nu = 5.0

    partial = SpatialDecomposedEnergy(_PartialConfig())
    assert (partial.lam, partial.mu, partial.nu, partial.dist) == (1.0, 1.0, 5.0, "l1")
    # A bare number as first arg is a contract error (config expected).
    with pytest.raises(TypeError):
        SpatialDecomposedEnergy(2.0)


def test_jaguar_energy_config_integration():
    """JaguarEnergyConfig feeds SpatialDecomposedEnergy via duck-typing."""
    pytest.importorskip("transformers")
    from jaguar.modeling.configuration_jaguar import JaguarEnergyConfig

    config = JaguarEnergyConfig(lam=0.5, mu=1.5, nu=2.5, dist="l2")
    model = SpatialDecomposedEnergy(config)
    assert (model.lam, model.mu, model.nu, model.dist) == (0.5, 1.5, 2.5, "l2")
    # Round-trip through the composite config serialization keeps values.
    restored = JaguarEnergyConfig.from_dict(config.to_dict())
    model2 = SpatialDecomposedEnergy(restored)
    assert (model2.lam, model2.mu, model2.nu, model2.dist) == (0.5, 1.5, 2.5, "l2")
    # Composite JaguarConfig carries the energy sub-config.
    from jaguar.modeling.configuration_jaguar import JaguarConfig

    composite = JaguarConfig(energy={"lam": 3.0})
    assert composite.energy.lam == 3.0
    assert SpatialDecomposedEnergy(composite.energy).lam == 3.0


# ---------------------------------------------------------------------------
# Torch-gated cross-checks (skipped where torch is absent)
# ---------------------------------------------------------------------------


def test_torch_forward_matches_numpy_mirror():
    """torch forward ≈ numpy mirror on random inputs (tol 1e-5; §5.5)."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    batch, patches, dim, regions = 3, 7, 5, 2
    pred = rng.normal(size=(batch, patches, dim))
    goal = rng.normal(size=(batch, patches, dim))
    rw = rng.uniform(0.0, 1.0, size=(batch, regions, patches))
    ev = np.abs(rng.normal(size=(batch, patches, dim)))
    feas = rng.normal(size=(batch, 3))
    bal = rng.normal(size=(batch, 1))
    t_pred = torch.as_tensor(pred)
    t_goal = torch.as_tensor(goal)
    t_rw = torch.as_tensor(rw)
    t_ev = torch.as_tensor(ev)
    t_feas = torch.as_tensor(feas)
    t_bal = torch.as_tensor(bal)
    for dist in ("l1", "smooth_l1", "l2"):
        for lam, mu, nu in ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (2.0, 0.5, 1.0)):
            model = SpatialDecomposedEnergy(lam=lam, mu=mu, nu=nu, dist=dist)
            # Positional call convention (INTERFACES §5.1).
            out = model(t_pred, t_goal, t_rw, t_ev, t_feas, t_bal)
            assert out.shape == (batch,)
            expected = np.array(
                [
                    spatial_energy_np(
                        pred[b], goal[b], rw[b],
                        lam=lam, mu=mu, nu=nu,
                        ensemble_var=ev[b], feasibility=feas[b], balance=bal[b],
                        dist=dist,
                    )
                    for b in range(batch)
                ]
            )
            np.testing.assert_allclose(out.detach().numpy(), expected, atol=1e-5, rtol=1e-5)


def test_torch_forward_optional_terms_skipped():
    """None ensemble_var/feasibility/balance skip terms 2-4 in torch too."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(8)
    pred = torch.as_tensor(rng.normal(size=(2, 4, 3)))
    goal = torch.as_tensor(rng.normal(size=(2, 4, 3)))
    rw = torch.as_tensor(np.ones((2, 1, 4)))
    model = SpatialDecomposedEnergy(lam=3.0, mu=3.0, nu=3.0, dist="l1")
    out = model(pred, goal, rw)  # all optional inputs None
    expected = np.array(
        [
            spatial_energy_np(
                pred.detach().numpy()[b], goal.detach().numpy()[b],
                rw.detach().numpy()[b], lam=0.0, mu=0.0, nu=0.0, dist="l1",
            )
            for b in range(2)
        ]
    )
    np.testing.assert_allclose(out.detach().numpy(), expected, atol=1e-5, rtol=1e-5)


def test_torch_prop0_degeneration():
    """Prop 0 holds through the torch class (float64, tol 1e-9)."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(9)
    pred_np = rng.normal(size=(2, 4, 3))
    goal_np = rng.normal(size=(2, 4, 3))
    model = SpatialDecomposedEnergy(lam=0.0, mu=0.0, nu=0.0, dist="l1")
    rw = torch.as_tensor(np.ones((2, 1, 4)))
    out = model(torch.as_tensor(pred_np), torch.as_tensor(goal_np), rw)
    reference = np.array(
        [vjepa2ac_l1_energy_np(pred_np[b], goal_np[b]) for b in range(2)]
    )
    np.testing.assert_allclose(out.detach().numpy(), reference, atol=1e-9, rtol=0)


def test_torch_forward_gradient_flows():
    """Energy backprops to pred_z through term 1 (server-side training path)."""
    torch = pytest.importorskip("torch")
    pred = torch.randn(2, 4, 3, requires_grad=True)
    goal = torch.randn(2, 4, 3)
    rw = torch.as_tensor(np.ones((2, 2, 4)))
    model = SpatialDecomposedEnergy(lam=1.0, mu=1.0, nu=1.0, dist="smooth_l1")
    loss = model(pred, goal, rw).sum()
    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert pred.grad.abs().sum() > 0


def test_torch_dtype_unification_fix():
    """Server-verification fix: numpy float64 side inputs × torch float32 latents.

    float64 numpy masks/values passed alongside float32 torch pred_z must be
    cast to pred.dtype instead of raising a dtype mismatch.
    """
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(10)
    batch, patches, dim, regions = 2, 5, 4, 2
    pred = torch.as_tensor(rng.normal(size=(batch, patches, dim)), dtype=torch.float32)
    goal_np = rng.normal(size=(batch, patches, dim))  # float64 numpy
    rw_np = rng.uniform(0.0, 1.0, size=(batch, regions, patches))  # float64 numpy
    ev_np = np.abs(rng.normal(size=(batch, patches, dim)))
    feas_np = rng.normal(size=(batch, 3))
    bal_np = rng.normal(size=(batch, 1))
    model = SpatialDecomposedEnergy(lam=1.0, mu=1.0, nu=1.0, dist="l1")
    out = model(pred, goal_np, rw_np, ev_np, feas_np, bal_np)
    assert out.shape == (batch,) and out.dtype == torch.float32
    expected = np.array(
        [
            spatial_energy_np(
                pred.detach().numpy()[b].astype(np.float64), goal_np[b], rw_np[b],
                lam=1.0, mu=1.0, nu=1.0,
                ensemble_var=ev_np[b], feasibility=feas_np[b], balance=bal_np[b],
                dist="l1",
            )
            for b in range(batch)
        ]
    )
    np.testing.assert_allclose(out.detach().numpy(), expected, atol=1e-5, rtol=1e-5)


def test_torch_balance_1d_broadcast_fix():
    """Server-verification fix: balance (B,) and (B, 1) both broadcast to (B,)."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(11)
    batch, patches, dim = 3, 4, 2
    pred = torch.as_tensor(rng.normal(size=(batch, patches, dim)))
    goal = torch.as_tensor(rng.normal(size=(batch, patches, dim)))
    rw = torch.as_tensor(np.ones((batch, 1, patches)))
    model = SpatialDecomposedEnergy(lam=0.0, mu=0.0, nu=2.0, dist="l1")
    bal_2d = torch.as_tensor(rng.normal(size=(batch, 1)))
    bal_1d = bal_2d.reshape(-1)  # (B,)
    out_2d = model(pred, goal, rw, balance=bal_2d)
    out_1d = model(pred, goal, rw, balance=bal_1d)
    assert out_2d.shape == (batch,) and out_1d.shape == (batch,)
    np.testing.assert_allclose(out_1d.detach().numpy(), out_2d.detach().numpy(), atol=1e-9)


def test_torch_config_constructed_forward_matches():
    """A config-constructed energy equals its kwargs twin numerically (§6.4)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from jaguar.modeling.configuration_jaguar import JaguarEnergyConfig

    rng = np.random.default_rng(12)
    batch, patches, dim, regions = 2, 6, 3, 2
    pred = torch.as_tensor(rng.normal(size=(batch, patches, dim)))
    goal = torch.as_tensor(rng.normal(size=(batch, patches, dim)))
    rw = torch.as_tensor(rng.uniform(0.0, 1.0, size=(batch, regions, patches)))
    config_model = SpatialDecomposedEnergy(JaguarEnergyConfig(lam=1.5, mu=0.5, nu=2.0, dist="l2"))
    kwargs_model = SpatialDecomposedEnergy(lam=1.5, mu=0.5, nu=2.0, dist="l2")
    out_config = config_model(pred, goal, rw)
    out_kwargs = kwargs_model(pred, goal, rw)
    np.testing.assert_allclose(
        out_config.detach().numpy(), out_kwargs.detach().numpy(), atol=1e-9, rtol=0
    )