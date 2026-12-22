"""Tests for the pure-numpy warm-start CEM-L2 core (INTERFACES.md §4.7).

Plan P3.5: synthetic quadratic score ‖x − x*‖² from a scattered init must
converge within 1e-2 (cost tolerance) — runs locally, torch-free (no gate).
Covers: convergence, seed determinism, respect for the initial candidate
pool (§5.4(iv)), shapes/edge cases, and input validation.
"""

from __future__ import annotations

import numpy as np
import pytest

from jaguar.planner.cem import WarmStartCEML2


def _quadratic(xstar: np.ndarray):
    """Batched cost callback ‖x − x*‖² (lower = better), (m,D) → (m,).

    Args:
        xstar: Optimum ``(D,)``.

    Returns:
        ``score_fn`` accepting ``(m, D)`` and returning ``(m,)`` costs.
    """

    def score(x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x) - xstar) ** 2).sum(axis=1)

    return score


def _cost(x: np.ndarray, xstar: np.ndarray) -> float:
    """Scalar quadratic cost of a single point."""
    return float(((np.asarray(x) - xstar) ** 2).sum())


# (1) Convergence: scattered init around the optimum → cost ≤ 1e-2 (plan P3.5).
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_converges_on_quadratic_from_scattered_init(seed: int) -> None:
    """CEM-L2 refines a scattered candidate cloud to within 1e-2 cost."""
    rng = np.random.default_rng(1000 + seed)
    d = 4
    xstar = rng.uniform(-1.0, 1.0, size=d)
    # "Scattered" init: 8 candidates spread ±0.5 around the optimum — the
    # escalation-path regime (top-4 of 32 proposals, §5.4). init_std=0.2 and
    # T=6 give a ≥100× margin under the 1e-2 tolerance (verified locally).
    init = xstar + rng.uniform(-0.5, 0.5, size=(8, d))
    cem = WarmStartCEML2(
        n_iters=6, n_samples=100, elite_frac=0.1, init_std=0.2, seed=seed
    )
    best = cem.refine(init, _quadratic(xstar))
    assert best.shape == (d,)
    assert _cost(best, xstar) <= 1e-2


def test_default_hyperparams_refine_near_optimal_init() -> None:
    """Contract defaults (T=3, S=100, σ=0.05) converge when init is already near x*.

    Mirrors the planner use case: top-n candidates from the flow policy are
    already close to a good region; CEM only polishes (§5.4(iii)).
    """
    rng = np.random.default_rng(7)
    d = 4
    xstar = np.zeros(d)
    init = rng.uniform(-0.1, 0.1, size=(4, d))
    cem = WarmStartCEML2(seed=0)  # contract defaults
    best = cem.refine(init, _quadratic(xstar))
    assert _cost(best, xstar) <= 1e-2


# (2) Determinism: same seed → identical results.
def test_determinism_same_seed_identical() -> None:
    """Same seed + same inputs → bitwise-identical output (reproducible)."""
    rng = np.random.default_rng(11)
    init = rng.uniform(-0.5, 0.5, size=(6, 3))
    score = _quadratic(np.zeros(3))
    a = WarmStartCEML2(n_iters=3, init_std=0.1, seed=42).refine(init, score)
    b = WarmStartCEML2(n_iters=3, init_std=0.1, seed=42).refine(init, score)
    assert np.array_equal(a, b)
    # A fresh Generator per refine() call → repeated calls on one instance
    # are also reproducible.
    cem = WarmStartCEML2(n_iters=3, init_std=0.1, seed=42)
    assert np.array_equal(cem.refine(init, score), a)
    # Different seeds give valid results (not necessarily identical).
    c = WarmStartCEML2(n_iters=3, init_std=0.1, seed=43).refine(init, score)
    assert c.shape == (3,) and np.all(np.isfinite(c))


# (3) Respects init_candidates: the pool includes the initial candidates.
def test_respects_init_candidates() -> None:
    """Returned cost ≤ best initial candidate cost (§5.4(iv) argmin pool)."""
    rng = np.random.default_rng(13)
    d = 4
    xstar = np.zeros(d)
    init = rng.uniform(-2.0, 2.0, size=(8, d))
    init_costs = np.array([_cost(c, xstar) for c in init])
    cem = WarmStartCEML2(n_iters=3, init_std=0.2, seed=0)
    best = cem.refine(init, _quadratic(xstar))
    assert _cost(best, xstar) <= float(init_costs.min()) + 1e-12

    # Stronger: when x* itself is an initial candidate, the returned point
    # attains cost 0 (the candidate cannot be beaten by sampling noise).
    init2 = np.vstack([xstar, rng.uniform(-2.0, 2.0, size=(7, d))])
    best2 = WarmStartCEML2(n_iters=3, init_std=0.2, seed=1).refine(
        init2, _quadratic(xstar)
    )
    assert _cost(best2, xstar) <= 1e-12


# (4) Shape / edge cases.
def test_single_candidate_shape() -> None:
    """n=1 candidate works and returns a (D,) vector."""
    init = np.array([[1.0, 2.0, 3.0]])
    best = WarmStartCEML2(n_iters=2, n_samples=10, seed=1).refine(
        init, _quadratic(np.zeros(3))
    )
    assert best.shape == (3,)
    assert np.all(np.isfinite(best))


def test_scalar_dimension_and_small_sample_budget() -> None:
    """D=1 and n_samples < n_candidates (stratified allocation) do not crash."""
    rng = np.random.default_rng(17)
    # D=1
    best = WarmStartCEML2(n_iters=2, n_samples=10, seed=2).refine(
        np.array([[3.0], [-1.0]]), _quadratic(np.array([0.0]))
    )
    assert best.shape == (1,)
    # n_samples=3 < n_candidates=6: only the first 3 components get samples.
    init = rng.uniform(-1.0, 1.0, size=(6, 4))
    best2 = WarmStartCEML2(n_iters=2, n_samples=3, seed=3).refine(
        init, _quadratic(np.zeros(4))
    )
    assert best2.shape == (4,) and np.all(np.isfinite(best2))


def test_full_cov_path() -> None:
    """full_cov=True (Cholesky sampling + full elite covariance) runs and stays finite."""
    rng = np.random.default_rng(19)
    d = 4
    xstar = rng.uniform(-1.0, 1.0, size=d)
    init = xstar + rng.uniform(-0.5, 0.5, size=(8, d))
    cem = WarmStartCEML2(n_iters=4, n_samples=100, init_std=0.2, seed=4, full_cov=True)
    best = cem.refine(init, _quadratic(xstar))
    assert best.shape == (d,)
    assert _cost(best, xstar) <= float(min(_cost(c, xstar) for c in init)) + 1e-12


def test_score_fn_called_with_batch_shapes() -> None:
    """score_fn sees (n,D) for the initial pool, then n_iters × (n_samples,D)."""
    shapes: list[tuple[int, int]] = []

    def recorder(x: np.ndarray) -> np.ndarray:
        shapes.append((x.shape[0], x.shape[1]))
        return ((x - 0.0) ** 2).sum(axis=1)

    init = np.random.default_rng(23).uniform(-1.0, 1.0, size=(5, 3))
    WarmStartCEML2(n_iters=3, n_samples=20, seed=5).refine(init, recorder)
    assert shapes == [(5, 3)] + [(20, 3)] * 3


def test_invalid_inputs_raise() -> None:
    """Malformed candidates / score_fn outputs / constructor args raise ValueError."""
    score = _quadratic(np.zeros(3))
    with pytest.raises(ValueError):
        WarmStartCEML2().refine(np.array([1.0, 2.0, 3.0]), score)  # 1-D
    with pytest.raises(ValueError):
        WarmStartCEML2().refine(np.zeros((0, 3)), score)  # empty
    with pytest.raises(ValueError):
        WarmStartCEML2().refine(np.array([[np.nan, 1.0, 2.0]]), score)  # non-finite
    with pytest.raises(ValueError):  # wrong score_fn output shape
        WarmStartCEML2(n_samples=4).refine(
            np.ones((2, 3)), lambda x: np.array([1.0, 2.0])
        )
    with pytest.raises(ValueError):  # non-finite costs
        WarmStartCEML2().refine(np.ones((2, 3)), lambda x: np.full(2, np.nan))
    for kwargs in ({"n_iters": 0}, {"n_samples": 0}, {"elite_frac": 0.0},
                   {"elite_frac": 1.5}, {"init_std": -1.0}):
        with pytest.raises(ValueError):
            WarmStartCEML2(**kwargs)