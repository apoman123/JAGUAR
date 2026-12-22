"""Warm-start CEM-L2 planner core — PURE NUMPY (no torch import anywhere).

Proposal §5.4(iii): on the escalation path of the adaptive dual-speed planner
(§4.4), the top-n flow-policy candidates seed one Gaussian each
(N(μ_j⁽⁰⁾, Σ_j⁽⁰⁾), μ_j⁽⁰⁾ = candidate) and CEM-L2 runs T rounds: sample S
from the mixture → score (lower = better) → elite top-q → μ ← mean(elite),
Σ ← cov(elite). JEPA-WM research: CEM-L2 is the most stable choice; gradient
methods fail on contact-rich tasks; warm-starting cuts the required sample
count from the ~800 level (V-JEPA 2-AC) to the ~100 level (§5.9 P2).

Final selection (§5.4(iv)) is over {initial candidates} ∪ {CEM samples}:
``refine`` re-scores the initial candidates and returns the lowest-cost
sample across all iterations AND the initial pool.

Interface contract: INTERFACES.md §4.7 (signature is hard). The sibling
adaptive planner (owner E, §4.8) duck-types ``cem.refine(cands, score_fn)``
with numpy mocks — hence the strict no-torch rule for this module.

Determinism: each ``refine`` call derives a fresh ``numpy.random.Generator``
from ``self.seed``, so identical (seed, candidates, score_fn) give identical
results (reproducible ablations); vary ``seed`` to decorrelate cycles.

Local tests (torch-free): ``tests/test_cem.py``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

__all__ = ["WarmStartCEML2", "ScoreFn"]

#: Cost callback: batch of candidates ``(m, D)`` → per-row costs ``(m,)``
#: (lower is better). Called outside any autograd graph — CEM needs none.
ScoreFn = Callable[[np.ndarray], np.ndarray]

#: Additive jitter floor on updated covariances (numerical safety).
_JITTER_FLOOR = 1e-6

#: Floor on eigenvalues when a full covariance loses positive-definiteness.
_EIG_FLOOR = 1e-8


def _robust_cholesky(cov: np.ndarray) -> np.ndarray:
    """Cholesky factor with an eigenvalue-clipping fallback.

    Args:
        cov: Symmetric ``(D, D)`` positive-semidefinite matrix.

    Returns:
        Lower-triangular ``(D, D)`` factor ``L`` with ``cov ≈ L @ L.T``.
    """
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        w, v = np.linalg.eigh(cov)
        w = np.maximum(w, _EIG_FLOOR)
        return v @ np.diag(np.sqrt(w))


class WarmStartCEML2:
    """Warm-start CEM-L2 refinement of top-n action-chunk candidates.

    Per-candidate Gaussians (mean = candidate, isotropic ``init_std²·I`` or
    full covariance when ``full_cov=True``) form the initial mixture. Each of
    the ``n_iters`` iterations samples ``n_samples`` points from the mixture
    (stratified evenly across components), scores them, takes the global elite
    top-q (``q = ceil(elite_frac · n_samples)``) and collapses the mixture to
    a single Gaussian around the elite (μ ← mean, Σ ← cov + jitter floor),
    per the literal §5.4(iii) update. The returned vector is the lowest-cost
    point over {initial candidates} ∪ {all sampled points} (§5.4(iv)).

    Note: with ``full_cov=False`` all covariances stay diagonal (cheap,
    stable for D=78 chunks); with ``full_cov=True`` the elite update uses the
    full empirical covariance (Cholesky sampling, eigen-fallback). Initial
    covariances are isotropic in both modes — no correlation prior exists
    before the first elite set.

    Args:
        n_iters: Number of CEM iterations T (default 3, §3 planner config).
        n_samples: Samples per iteration S (default 100, §3 planner config).
        elite_frac: Elite fraction; q = ceil(elite_frac · n_samples).
        init_std: Standard deviation of the initial per-candidate Gaussians.
        seed: RNG seed; makes ``refine`` deterministic and reproducible.
        full_cov: Use full-covariance Gaussians (vs diagonal) in updates.

    Raises:
        ValueError: On invalid constructor arguments or invalid
            ``init_candidates`` / ``score_fn`` outputs in :meth:`refine`.
    """

    def __init__(
        self,
        n_iters: int = 3,
        n_samples: int = 100,
        elite_frac: float = 0.1,
        init_std: float = 0.05,
        seed: int = 0,
        full_cov: bool = False,
    ) -> None:
        if n_iters < 1:
            raise ValueError(f"n_iters must be >= 1, got {n_iters}")
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")
        if not 0.0 < elite_frac <= 1.0:
            raise ValueError(f"elite_frac must be in (0, 1], got {elite_frac}")
        if init_std < 0.0:
            raise ValueError(f"init_std must be >= 0, got {init_std}")
        self.n_iters = int(n_iters)
        self.n_samples = int(n_samples)
        self.elite_frac = float(elite_frac)
        self.init_std = float(init_std)
        self.seed = int(seed)
        self.full_cov = bool(full_cov)
        #: Elite set size q = ceil(elite_frac · n_samples), clamped to ≥ 1.
        self.q_elite = max(1, math.ceil(self.elite_frac * self.n_samples))

    # -- public API ---------------------------------------------------------

    def refine(self, init_candidates: np.ndarray, score_fn: ScoreFn) -> np.ndarray:
        """Refine top-n candidates with warm-start CEM-L2 (§5.4(iii)-(iv)).

        Args:
            init_candidates: ``(n, D)`` initial candidates (e.g. the top-4
                chunks of the escalation path, D = 78). Must be finite.
            score_fn: ``(m, D) -> (m,)`` cost callback (lower = better);
                invoked once on the initial candidates and once per iteration
                on the sampled batch. Must return finite costs.

        Returns:
            ``(D,)`` the lowest-cost point over {initial candidates} ∪
            {all samples across all iterations}.

        Raises:
            ValueError: If ``init_candidates`` is not a finite 2-D array, or
                ``score_fn`` returns a wrong-shaped / non-finite result.
        """
        cands = self._validate_candidates(init_candidates)
        n, d = cands.shape
        rng = np.random.default_rng(self.seed)

        # Pool the initial candidates too (§5.4(iv)): score them once.
        init_costs = self._score(score_fn, cands)
        best_idx = int(np.argmin(init_costs))
        best_x = cands[best_idx].copy()
        best_cost = float(init_costs[best_idx])

        # Per-candidate Gaussians: mean = candidate; isotropic init cov.
        means = [c.copy() for c in cands]
        if self.full_cov:
            covs = [self.init_std**2 * np.eye(d) for _ in range(n)]
        else:
            covs = [
                np.full(d, self.init_std**2, dtype=np.float64) for _ in range(n)
            ]

        for _ in range(self.n_iters):
            samples = self._sample_mixture(means, covs, rng)
            costs = self._score(score_fn, samples)
            if float(costs.min()) < best_cost:
                k = int(np.argmin(costs))
                best_cost = float(costs[k])
                best_x = samples[k].copy()

            # Global elite top-q (stable sort → deterministic tie-breaking).
            q = min(self.q_elite, samples.shape[0])
            elite = samples[np.argsort(costs, kind="stable")[:q]]

            # Mixture collapse (§5.4(iii), literal singular μ/Σ update):
            # one Gaussian around the elite, with a jitter floor.
            mu = elite.mean(axis=0)
            if q >= 2:
                cov = np.asarray(
                    np.cov(elite, rowvar=False), dtype=np.float64
                ).reshape(d, d)
            else:
                cov = np.zeros((d, d), dtype=np.float64)
            if self.full_cov:
                covs = [cov + _JITTER_FLOOR * np.eye(d)]
            else:
                var = np.maximum(np.diag(cov), 0.0) + _JITTER_FLOOR
                covs = [var]
            means = [mu]

        return best_x

    # -- internals ----------------------------------------------------------

    @staticmethod
    def _validate_candidates(init_candidates: np.ndarray) -> np.ndarray:
        """Coerce and validate the ``(n, D)`` candidate array.

        Args:
            init_candidates: Array-like of shape ``(n, D)``, n ≥ 1, finite.

        Returns:
            ``(n, D)`` float64 copy.

        Raises:
            ValueError: On non-finite or malformed input.
        """
        arr = np.asarray(init_candidates, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(
                f"init_candidates must be 2-D (n, D); got shape {arr.shape}"
            )
        if arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(
                f"init_candidates must be non-empty; got shape {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("init_candidates must contain only finite values")
        return arr

    @staticmethod
    def _score(score_fn: ScoreFn, x: np.ndarray) -> np.ndarray:
        """Call ``score_fn`` and validate its ``(m,)`` finite output.

        Args:
            score_fn: Cost callback ``(m, D) -> (m,)`` (lower = better).
            x: ``(m, D)`` batch to score.

        Returns:
            ``(m,)`` float64 costs.

        Raises:
            ValueError: On wrong-shaped or non-finite outputs.
        """
        out = np.asarray(score_fn(x), dtype=np.float64)
        m = x.shape[0]
        if out.shape != (m,):
            raise ValueError(
                f"score_fn must map (m, D) -> (m,) with m={m}; got shape {out.shape}"
            )
        if not np.all(np.isfinite(out)):
            raise ValueError("score_fn returned non-finite costs")
        return out

    def _sample_mixture(
        self,
        means: list[np.ndarray],
        covs: list[np.ndarray],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Stratified sample of ``n_samples`` points from the Gaussian mixture.

        Samples are allocated as evenly as possible across mixture components
        (first ``n_samples % n_comp`` components get one extra), guaranteeing
        every candidate region is probed while remaining deterministic.

        Args:
            means: List of ``(D,)`` component means.
            covs: List of component covariances — ``(D,)`` variance vectors
                (diagonal mode) or ``(D, D)`` matrices (full mode).
            rng: Fresh per-call generator (seeded in :meth:`refine`).

        Returns:
            ``(n_samples, D)`` sampled points.
        """
        n_comp = len(means)
        d = means[0].shape[0]
        base, rem = divmod(self.n_samples, n_comp)
        chunks: list[np.ndarray] = []
        for j in range(n_comp):
            m_j = base + (1 if j < rem else 0)
            if m_j == 0:  # n_samples < n_comp: trailing components unsampled
                continue
            chunks.append(self._sample_component(means[j], covs[j], m_j, rng, d))
        return np.concatenate(chunks, axis=0)

    def _sample_component(
        self,
        mu: np.ndarray,
        cov: np.ndarray,
        m: int,
        rng: np.random.Generator,
        d: int,
    ) -> np.ndarray:
        """Draw ``m`` points from one component Gaussian N(mu, cov).

        Args:
            mu: ``(D,)`` mean.
            cov: ``(D,)`` variance vector (diagonal mode) or ``(D, D)``
                covariance (full mode).
            m: Number of points.
            rng: Generator for the standard normal draws.
            d: Dimensionality (sanity).

        Returns:
            ``(m, D)`` samples.
        """
        z = rng.normal(size=(m, d))
        if self.full_cov:
            cov = np.asarray(cov, dtype=np.float64).reshape(d, d)
            return mu + z @ _robust_cholesky(cov).T
        std = np.sqrt(np.maximum(np.asarray(cov, dtype=np.float64), 0.0))
        return mu + z * std