"""J1-B: spatially decomposed, risk-aware energy function — transformers-style
package placement, torch-tolerant by design (proposal §4.3, §5.3).

W4 自 ``jaguar.models.energy`` 迁移（INTERFACES §6.4 例外条款）：本模块**不是**
PreTrainedModel——能量函数无可学习参数，且必须维持 numpy mirror 契约
（§0.3 torch-tolerant）。``JaguarEnergyConfig`` 仅供复合 config 序列化；
类别本体维持 kwargs API（``lam``/``mu``/``nu``/``dist``）并接受可选的
duck-typed config 第一位置参数（``getattr(config, "lam"/"mu"/"nu"/"dist")``）。

Per-planning-step formalization (proposal §5.3; the horizon-level discounted
sum ``Σ_k γ^k [·]`` shown in §5.3 is the caller's — e.g. the planner's —
responsibility, cf. INTERFACES §4.8/§5.1):

    E = Σ_r ω_r · D_r(pred_z, goal; Ω_r)     # (1) region goal match (§4.3)
      + lam · mean(ensemble_var)             # (2) risk / N3 uncertainty (§4.2, §5.2)
      + mu  · Φ(feasibility)                 # (3) feasibility, J0 report (§4.7, §5.8)
      + nu  · Ψ(balance)                     # (4) balance, CoM margin (§4.3)

``D_r`` is the mask-weighted mean per-patch distance inside region ``r``
(soft mask ``Ω_r`` produced by the grounding head, INTERFACES §4.6), and the
region weights satisfy ``Σ_r ω_r = 1`` per sample. Because ``forward`` only
receives the soft masks ``region_weights (B, R, P)`` (INTERFACES §4.2), the
scalars ``ω_r`` are derived from the per-region mask mass
(``den_r / Σ_r den_r``) while ``D_r`` is the mask-weighted mean within each
region — this reduces *exactly* to the global mean per-patch distance for
Proposition 0 (R=1, all-ones mask, ``dist="l1"``).

``Φ`` / ``Ψ`` are hinge penalties over the J0 feasibility report
(``[margin, envelope_shortfall, tracking_error]`` — INTERFACES §4.6) and the
signed CoM-to-support-boundary distance ``balance``. Note: proposal §5.8
writes the third hinge as ``hinge(err_max − err)``; read literally it would
penalize *good* tracking, so it is implemented as ``hinge(err − err_max)``
(penalize error above budget) — see integration notes. The hinge thresholds
are uncalibrated placeholders (【目標】-style; locked after pilot calibration,
proposal §8.11 discipline — never reported as achieved).

**Proposition 0** (proposal §5.3): with ``R=1``, ``Ω_1`` = all-ones,
``dist="l1"`` and ``lam=mu=nu=0``, the energy degenerates *exactly* to the
V-JEPA 2-AC global L1 energy ``mean(|pred_z − z_g|)``
(``vjepa2ac_l1_energy_np``); verified numerically in ``tests/test_energy.py``.

Call convention (INTERFACES §5.1): planners call ``forward`` **positionally**
as ``energy_fn(pred_z, goal, region_weights, ensemble_var, feasibility,
balance)`` — the argument order is a hard contract.

torch discipline (INTERFACES §0.3, §6.4): this module imports and runs
**without torch** — ``spatial_energy_np`` / ``vjepa2ac_l1_energy_np`` are the
torch-free reference path (used by the local Proposition 0 tests).
``SpatialDecomposedEnergy`` subclasses ``torch.nn.Module`` when torch is
importable at module-load time; otherwise it degrades to a plain (still
callable) class whose ``forward`` lazily re-imports torch. If the module is
imported before torch in a torch-capable process, import
``jaguar.modeling.modeling_energy`` after torch (or rely on ``forward``) to
get full ``nn.Module`` machinery.

Server-verification round fixes kept verbatim:
- dtype unification: side inputs (goal / region masks / ensemble_var /
  feasibility / balance) are cast to ``pred_z.dtype`` — numpy float64 masks
  × torch float32 latents must not raise.
- ``(B, R)`` / ``(B,)`` broadcast: per-sample region weights divide by the
  per-sample mask mass with an explicit ``unsqueeze(-1)``, and the
  zero-mass guard uses ``torch.where`` on the ``(B,)`` total.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:  # torch is optional at import time (INTERFACES §0.3).
    import torch
except ModuleNotFoundError:  # pragma: no cover -- local env without torch
    torch = None  # type: ignore[assignment]

__all__ = [
    "DIST_OPTIONS",
    "SpatialDecomposedEnergy",
    "spatial_energy_np",
    "vjepa2ac_l1_energy_np",
]

#: Supported per-patch distance functions (INTERFACES §4.2).
DIST_OPTIONS = ("l1", "smooth_l1", "l2")

# Uncalibrated hinge thresholds — 【目標】-style placeholders pending pilot
# calibration (proposal §8.11); shared by the torch and numpy paths so the
# two implementations stay numerically identical.
FEAS_MARGIN_FLOOR: float = 0.0
FEAS_ERR_MAX: float = 1.0
BALANCE_FLOOR: float = 0.0

# Class defaults (INTERFACES §3 models.energy namespace; 【目標】 placeholders
# pending pilot calibration — proposal §8.11).
_DEFAULT_LAM = 1.0
_DEFAULT_MU = 1.0
_DEFAULT_NU = 1.0
_DEFAULT_DIST = "l1"


# ---------------------------------------------------------------------------
# Pure-numpy reference path (torch-free; INTERFACES §0.3, §5.5)
# ---------------------------------------------------------------------------


def _as_float_array(x: Any, name: str, ndim: int | None = None) -> np.ndarray:
    """Coerce ``x`` to a float64 ndarray with an optional dimensionality check.

    Args:
        x: Input array-like.
        name: Parameter name used in error messages.
        ndim: If given, required number of dimensions.

    Returns:
        The coerced float64 array.

    Raises:
        ValueError: If ``ndim`` is given and does not match.
    """
    arr = np.asarray(x, dtype=np.float64)
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimension(s), got {arr.ndim}")
    return arr


def _patchwise_dist_np(pred_z: np.ndarray, goal: np.ndarray, dist: str) -> np.ndarray:
    """Per-patch distances between ``(P, d)`` latents.

    Args:
        pred_z: Predicted patch latents, shape (P, d).
        goal: Goal patch latents, shape (P, d).
        dist: One of ``DIST_OPTIONS``. ``l1`` uses ``mean_d |diff|``;
            ``smooth_l1`` the elementwise Huber form (beta=1) averaged over
            ``d``; ``l2`` the per-patch RMS over ``d``.

    Returns:
        Per-patch distance vector, shape (P,).
    """
    diff = pred_z - goal
    if dist == "l1":
        return np.abs(diff).mean(axis=-1)
    if dist == "smooth_l1":
        abs_diff = np.abs(diff)
        elem = np.where(abs_diff < 1.0, 0.5 * diff * diff, abs_diff - 0.5)
        return elem.mean(axis=-1)
    return np.sqrt((diff * diff).mean(axis=-1))


def _region_term_np(
    pred_z: np.ndarray, goal: np.ndarray, region_weights: np.ndarray, dist: str
) -> float:
    """Term 1: ``Σ_r ω_r · D_r`` with mask-mass-derived region weights.

    Args:
        pred_z: Predicted patch latents, (P, d).
        goal: Goal patch latents, (P, d).
        region_weights: Soft region masks Ω_r, (R, P).
        dist: One of ``DIST_OPTIONS``.

    Returns:
        Scalar region-goal-match energy (0.0 when total mask mass is 0).
    """
    pd = _patchwise_dist_np(pred_z, goal, dist)  # (P,)
    num = region_weights @ pd  # (R,)
    den = region_weights.sum(axis=-1)  # (R,)
    total = float(den.sum())
    if total <= 0.0:
        return 0.0
    omega = den / total  # Σ_r ω_r = 1 per INTERFACES §4.2
    region_dist = num / np.maximum(den, 1e-12)  # mask-weighted mean within region
    return float(np.sum(omega * region_dist))


def _feas_penalty_np(feas: np.ndarray) -> float:
    """Φ: hinge margin loss + envelope loss + tracking-error loss (§5.8).

    Args:
        feas: J0 report ``[balance_margin, envelope_shortfall, tracking_error]``,
            shape (3,).

    Returns:
        Non-negative scalar feasibility penalty.
    """
    margin, shortfall, err = float(feas[0]), float(feas[1]), float(feas[2])
    return (
        max(0.0, FEAS_MARGIN_FLOOR - margin)
        + max(0.0, shortfall)
        + max(0.0, err - FEAS_ERR_MAX)
    )


def _balance_penalty_np(balance: np.ndarray) -> float:
    """Ψ: hinge on the signed CoM-to-support-boundary distance (§4.3).

    Args:
        balance: Signed CoM margin distance, shape (1,) (positive = inside).

    Returns:
        Non-negative scalar balance penalty.
    """
    return max(0.0, BALANCE_FLOOR - float(balance.reshape(-1)[0]))


def vjepa2ac_l1_energy_np(pred_z: np.ndarray, z_g: np.ndarray) -> float:
    """V-JEPA 2-AC global L1 energy — the Proposition 0 degenerate target.

    Args:
        pred_z: Predicted patch latents, (P, d).
        z_g: Goal patch latents, (P, d).

    Returns:
        ``mean(|pred_z − z_g|)`` over all elements (global L1).
    """
    pred = _as_float_array(pred_z, "pred_z", ndim=2)
    goal = _as_float_array(z_g, "z_g", ndim=2)
    if pred.shape != goal.shape:
        raise ValueError(f"pred_z {pred.shape} and z_g {goal.shape} must match")
    return float(np.mean(np.abs(pred - goal)))


def spatial_energy_np(
    pred_z: np.ndarray,
    goal: np.ndarray,
    region_weights: np.ndarray,
    lam: float = 0.0,
    mu: float = 0.0,
    nu: float = 0.0,
    ensemble_var: np.ndarray | None = None,
    feasibility: np.ndarray | None = None,
    balance: np.ndarray | None = None,
    dist: str = "l1",
) -> float:
    """Pure-numpy mirror of :meth:`SpatialDecomposedEnergy.forward` (single sample).

    Numerically identical to the torch forward on the same inputs (INTERFACES
    §5.5, tol 1e-5 in the torch-gated test); defaults ``lam=mu=nu=0`` per
    INTERFACES §4.2 (the torch class defaults to 1.0).

    Args:
        pred_z: Predicted patch latents, (P, d).
        goal: Goal patch latents, (P, d).
        region_weights: Soft region masks Ω_r, (R, P).
        lam: Weight of the ensemble-variance (risk) term.
        mu: Weight of the feasibility penalty term.
        nu: Weight of the balance penalty term.
        ensemble_var: Optional predictor ensemble variance (P, d); term skipped
            when None.
        feasibility: Optional J0 report (3,); term skipped when None.
        balance: Optional signed CoM margin distance, size-1; term skipped
            when None.
        dist: One of ``DIST_OPTIONS``.

    Returns:
        Scalar energy for the single sample.

    Raises:
        ValueError: On unknown ``dist`` or shape mismatches.
    """
    if dist not in DIST_OPTIONS:
        raise ValueError(f"dist must be one of {DIST_OPTIONS}, got {dist!r}")
    pred = _as_float_array(pred_z, "pred_z", ndim=2)
    g = _as_float_array(goal, "goal", ndim=2)
    if pred.shape != g.shape:
        raise ValueError(f"pred_z {pred.shape} and goal {g.shape} must match")
    w = _as_float_array(region_weights, "region_weights", ndim=2)
    if w.shape[1] != pred.shape[0]:
        raise ValueError("region_weights must be (R, P) matching pred_z patches")
    if w.shape[0] < 1:
        raise ValueError("region_weights must have at least one region")

    energy = _region_term_np(pred, g, w, dist)
    if ensemble_var is not None:
        ev = _as_float_array(ensemble_var, "ensemble_var")
        energy += float(lam) * float(ev.mean())
    if feasibility is not None:
        feas = _as_float_array(feasibility, "feasibility")
        if feas.size != 3:
            raise ValueError(
                "feasibility must have 3 elements [margin, shortfall, tracking_error]"
            )
        energy += float(mu) * _feas_penalty_np(feas)
    if balance is not None:
        bal = _as_float_array(balance, "balance")
        if bal.size != 1:
            raise ValueError("balance must be a single CoM margin value")
        energy += float(nu) * _balance_penalty_np(bal)
    return float(energy)


# ---------------------------------------------------------------------------
# torch path (lazy / optional per INTERFACES §0.3)
# ---------------------------------------------------------------------------

if torch is not None:  # pragma: no cover - environment dependent
    _ModuleBase = torch.nn.Module
else:  # pragma: no cover - torch-free local import
    _ModuleBase = object


def _require_torch():
    """Return the torch module, re-importing if unavailable at import time.

    Returns:
        The ``torch`` module object.

    Raises:
        RuntimeError: If torch cannot be imported (use ``spatial_energy_np``
            for the torch-free reference path).
    """
    global torch
    if torch is None:
        try:
            import torch  # noqa: F401,F811 -- rebind the module-level handle
        except ModuleNotFoundError as exc:  # pragma: no cover
            raise RuntimeError(
                "SpatialDecomposedEnergy.forward requires torch; use "
                "spatial_energy_np for the torch-free reference path"
            ) from exc
    return torch


def _patchwise_dist_torch(pred_z, goal, dist: str):
    """Per-patch distances (B, P) — torch mirror of :func:`_patchwise_dist_np`.

    Args:
        pred_z: Predicted patch latents, (B, P, d).
        goal: Goal patch latents, (B, P, d).
        dist: One of ``DIST_OPTIONS``.

    Returns:
        Per-patch distance tensor, shape (B, P).
    """
    diff = pred_z - goal
    if dist == "l1":
        return diff.abs().mean(dim=-1)
    if dist == "smooth_l1":
        abs_diff = diff.abs()
        elem = torch.where(abs_diff < 1.0, 0.5 * diff * diff, abs_diff - 0.5)
        return elem.mean(dim=-1)
    return diff.pow(2).mean(dim=-1).sqrt()


def _region_term_torch(pred_z, goal, region_weights, dist: str):
    """Term 1 (B,) — torch mirror of :func:`_region_term_np`.

    Args:
        pred_z: Predicted patch latents, (B, P, d).
        goal: Goal patch latents, (B, P, d).
        region_weights: Soft region masks Ω_r, (B, R, P).
        dist: One of ``DIST_OPTIONS``.

    Returns:
        Per-sample region-goal-match energy, shape (B,).
    """
    pd = _patchwise_dist_torch(pred_z, goal, dist)  # (B, P)
    num = torch.einsum("brp,bp->br", region_weights, pd)  # (B, R)
    den = region_weights.sum(dim=-1)  # (B, R)
    total = den.sum(dim=-1)  # (B,)
    region_dist = num / den.clamp_min(1e-12)
    # (B, R) / (B, 1) broadcast — server-verification round fix。
    omega = den / total.clamp_min(1e-12).unsqueeze(-1)
    term = (omega * region_dist).sum(dim=-1)
    return torch.where(total > 0.0, term, torch.zeros_like(term))


def _feas_penalty_torch(feas):
    """Φ (B,) — torch mirror of :func:`_feas_penalty_np`.

    Args:
        feas: J0 report, (B, 3).

    Returns:
        Per-sample feasibility penalty, shape (B,).
    """
    margin, shortfall, err = feas[..., 0], feas[..., 1], feas[..., 2]
    return (
        torch.clamp(FEAS_MARGIN_FLOOR - margin, min=0.0)
        + torch.clamp(shortfall, min=0.0)
        + torch.clamp(err - FEAS_ERR_MAX, min=0.0)
    )


def _balance_penalty_torch(balance):
    """Ψ (B,) — torch mirror of :func:`_balance_penalty_np`.

    Args:
        balance: Signed CoM margin distance, (B,).

    Returns:
        Per-sample balance penalty, shape (B,).
    """
    return torch.clamp(BALANCE_FLOOR - balance, min=0.0)


class SpatialDecomposedEnergy(_ModuleBase):
    """Spatially decomposed, risk-aware energy (proposal §4.3, §5.3; Prop 0).

    Four terms per planning step (see module docstring for the formalization):
    region goal match, ``lam``·ensemble variance (N3 risk), ``mu``·feasibility
    hinge (J0 §5.8), ``nu``·balance hinge (CoM). Subclasses ``torch.nn.Module``
    when torch is importable at module-load time; otherwise degrades to a
    plain callable class (torch-free import, INTERFACES §0.3 / §6.4).

    The class carries no learnable parameters — ``lam``/``mu``/``nu``/``dist``
    are configuration (INTERFACES §3 ``models.energy`` namespace). It is
    deliberately **not** a :class:`~transformers.PreTrainedModel` (§6.4
    exception): an optional duck-typed config may be passed as the first
    positional argument (``getattr(config, "lam"/"mu"/"nu"/"dist")`` — e.g.
    :class:`~jaguar.modeling.configuration_jaguar.JaguarEnergyConfig`), but
    the kwargs API is preserved.

    Resolution order per parameter: explicit kwarg > config attribute >
    class default (``lam=mu=nu=1.0``, ``dist="l1"`` — 【目標】 placeholders
    pending pilot calibration, proposal §8.11).
    """

    def __init__(
        self,
        config: Any | None = None,
        lam: float | None = None,
        mu: float | None = None,
        nu: float | None = None,
        dist: str | None = None,
    ) -> None:
        """Configure term weights and the per-patch distance function.

        Args:
            config: Optional duck-typed configuration object exposing ``lam``,
                ``mu``, ``nu`` and/or ``dist`` attributes (e.g.
                ``JaguarEnergyConfig``). Missing attributes fall back to the
                kwargs / class defaults.
            lam: Weight of the ensemble-variance (risk) term; overrides the
                config value when given.
            mu: Weight of the feasibility penalty term; overrides the config
                value when given.
            nu: Weight of the balance penalty term; overrides the config
                value when given.
            dist: Per-patch distance in ``DIST_OPTIONS``; overrides the
                config value when given.

        Raises:
            TypeError: If ``config`` is a bare number/string (the first
                positional argument is the config; term weights are keywords).
            ValueError: If ``dist`` is not in ``DIST_OPTIONS``.
        """
        super().__init__()
        if config is not None and isinstance(config, (int, float, str)):
            raise TypeError(
                "SpatialDecomposedEnergy: the first positional argument is an "
                "optional duck-typed config object; pass term weights "
                "(lam/mu/nu/dist) as keywords"
            )

        def resolve(name: str, value: Any, default: Any) -> Any:
            # 显式 kwargs > config 属性 > 类别默认（§6.4）。
            if value is not None:
                return value
            if config is not None:
                return getattr(config, name, default)
            return default

        self.lam = float(resolve("lam", lam, _DEFAULT_LAM))
        self.mu = float(resolve("mu", mu, _DEFAULT_MU))
        self.nu = float(resolve("nu", nu, _DEFAULT_NU))
        self.dist = str(resolve("dist", dist, _DEFAULT_DIST))
        if self.dist not in DIST_OPTIONS:
            raise ValueError(f"dist must be one of {DIST_OPTIONS}, got {self.dist!r}")

    def forward(
        self,
        pred_z,
        goal,
        region_weights,
        ensemble_var=None,
        feasibility=None,
        balance=None,
    ):
        """Compute the four-term energy per sample (proposal §5.3).

        Positional argument order is a hard contract (INTERFACES §5.1):
        planners call ``energy_fn(pred_z, goal, region_weights, ensemble_var,
        feasibility, balance)``.

        Args:
            pred_z: Predicted patch latents, (B, P, d).
            goal: Goal patch latents, (B, P, d).
            region_weights: Soft region masks Ω_r from the grounding head,
                (B, R, P); per-sample region weights ω_r are derived from
                mask mass (module docstring).
            ensemble_var: Optional predictor ensemble variance (N3 signal),
                (B, P, d); term skipped when None.
            feasibility: Optional J0 report ``[margin, shortfall, tracking_error]``,
                (B, 3); term skipped when None.
            balance: Optional signed CoM margin distance, (B, 1) or (B,);
                term skipped when None.

        Returns:
            Per-sample energy, shape (B,).

        Raises:
            ValueError: On shape mismatches or an unknown ``dist``.
            RuntimeError: If torch is unavailable (use ``spatial_energy_np``).
        """
        torch = _require_torch()

        def as_t(x):
            return x if torch.is_tensor(x) else torch.as_tensor(x)

        pred = as_t(pred_z)
        g = as_t(goal)
        w = as_t(region_weights)
        if pred.dim() != 3 or g.dim() != 3:
            raise ValueError("pred_z and goal must be (B, P, d)")
        if pred.shape != g.shape:
            raise ValueError(f"pred_z {tuple(pred.shape)} and goal {tuple(g.shape)} must match")
        if w.dim() != 3 or w.shape[0] != pred.shape[0] or w.shape[2] != pred.shape[1]:
            raise ValueError("region_weights must be (B, R, P) matching pred_z")
        if w.shape[1] < 1:
            raise ValueError("region_weights must have at least one region")
        batch, n_patches, dim = pred.shape

        # dtype unification: numpy callers hand float64 masks while torch
        # callers hand float32 latents — side inputs follow pred's dtype.
        # (server-verification round fix, kept verbatim.)
        if g.dtype != pred.dtype:
            g = g.to(pred.dtype)
        w = w.to(pred.dtype)

        energy = _region_term_torch(pred, g, w, self.dist)
        if ensemble_var is not None:
            ev = as_t(ensemble_var).to(pred.dtype)
            if tuple(ev.shape) != (batch, n_patches, dim):
                raise ValueError("ensemble_var must be (B, P, d) matching pred_z")
            energy = energy + self.lam * ev.mean(dim=(1, 2))
        if feasibility is not None:
            feas = as_t(feasibility).to(pred.dtype)
            if feas.dim() != 2 or feas.shape[0] != batch or feas.shape[1] != 3:
                raise ValueError("feasibility must be (B, 3)")
            energy = energy + self.mu * _feas_penalty_torch(feas)
        if balance is not None:
            bal = as_t(balance).to(pred.dtype)
            if bal.shape[0] != batch:
                raise ValueError("balance must be (B, 1) or (B,)")
            energy = energy + self.nu * _balance_penalty_torch(bal.reshape(-1))
        return energy

    def degenerate_check(self, pred_z, goal, tol: float = 1e-9) -> dict:
        """Proposition 0 numeric check via the torch-free numpy reference path.

        With R=1, Ω_1 = global (all-ones mask), λ=μ=ν=0 and dist="l1", the
        energy must degenerate exactly to the V-JEPA 2-AC global L1 energy
        ``mean(|pred_z − z_g|)`` (proposal §5.3). This runs on the numpy
        mirror so it is locally testable without torch (plan P2.2).

        Args:
            pred_z: Predicted patch latents, (P, d).
            goal: Goal patch latents, (P, d).
            tol: Absolute tolerance for the degeneration equality.

        Returns:
            Dict with ``passed`` (bool) and ``max_abs_diff`` (float).
        """
        pred = _as_float_array(pred_z, "pred_z", ndim=2)
        g = _as_float_array(goal, "goal", ndim=2)
        n_patches = pred.shape[0]
        full_mask = np.ones((1, n_patches), dtype=np.float64)
        e_spatial = spatial_energy_np(
            pred, g, full_mask, lam=0.0, mu=0.0, nu=0.0, dist="l1"
        )
        e_vjepa2ac = vjepa2ac_l1_energy_np(pred, g)
        diff = abs(e_spatial - e_vjepa2ac)
        return {"passed": bool(diff <= tol), "max_abs_diff": float(diff)}


if _ModuleBase is object:  # pragma: no cover -- torch-free degraded path
    # Keep instances callable (planner convention, INTERFACES §5.1) even when
    # the class degraded to a plain-object base because torch was absent at
    # module-import time.
    SpatialDecomposedEnergy.__call__ = SpatialDecomposedEnergy.forward  # type: ignore[method-assign]