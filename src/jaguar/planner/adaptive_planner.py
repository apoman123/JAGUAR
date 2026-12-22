"""Adaptive dual-speed planner (J1-C) — proposal §4.4 (v0.14), formalized §5.4.

Signal-gated compute allocation (§4.4): the default **fast path** runs the
flow head's direct inference (K_e=4 forward-Euler steps, GR00T N1.7-style)
plus a *single* latent consequence quick-check (one predictor rollout +
energy evaluation), proposal target ~40-60 ms per replanning cycle; when any
of four escalation triggers fires, the **escalation path** runs the full
v0.13 search (K=32 candidate chunks -> vectorized latent verification ->
top-4 -> warm-start CEM-L2 refinement), proposal target <100 ms. All
latency figures are proposal *targets* (A2 measures the real Pareto curve),
never measured results of this module.

Escalation triggers (§4.4 / §5.4(0), OR-ed by :func:`gate_predicate`):

1. fast-path quick-check energy too high (``e_fast > tau_e``);
2. predictor ensemble variance too high — N3 risk signal (``var_k > tau_v``);
3. J0 balance-margin violation (``margin < tau_m``, §4.7 uplink channel);
4. contact-rich sub-task (grasp/place phases, §4.4 trigger 4).

The escalation frequency ``p`` (proposal estimate 10-30% of cycles; the A2
metric) is tracked online by :attr:`AdaptiveDualSpeedPlanner.escalation_rate`.

Torch-free discipline (INTERFACES §0.3, §5.2): **no module-level ``torch``
import**. Every model is a duck-typed callable/object (numpy in / numpy out);
torch tensors are converted via ``hasattr(x, "detach")`` ->
``x.detach().cpu().numpy()`` *without* importing torch. ``energy_fn`` is
called positionally in the hard contract order (§5.1):
``energy_fn(pred_z, goal, region_weights, ensemble_var, feasibility, balance)``.
``cem.refine`` follows §4.7: the planner passes *flattened* top-n chunks
``(top_n, H·D)`` with a matching flattening ``score_fn`` (the CEM core is
dimension-agnostic; see integration notes).

Conventions: single-sample planning per §2 (``B=1`` internally; all model
batches are built by the planner). Reduction choices from the predictor's
``rollout`` output ``(B, M, S, P, d)`` (§4.1): the energy sees the
head/step-averaged predicted latent ``(B, P, d)`` (mean-field consequence
over the horizon); the gate's ``var_k`` is the mean M-head ensemble
variance; the energy's ``ensemble_var`` slot receives the step-averaged
head variance ``(B, P, d)`` (§4.2).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

__all__ = ["gate_predicate", "PlanResult", "AdaptiveDualSpeedPlanner"]

logger = logging.getLogger(__name__)

#: §3 ``planner`` namespace defaults (INTERFACES §3). Gate thresholds are
#: [target] placeholders locked after pilot calibration (§2 threshold table).
_PLANNER_DEFAULTS: Dict[str, Any] = {
    "h_exec": 8,
    "horizon": 8,
    "k_fast_n": 1,
    "k_esc_n": 32,
    "top_n": 4,
    "euler_steps": 4,
    "cem_iters": 3,
    "cem_samples": 100,
    "cem_elite_frac": 0.1,
    "init_std": 0.05,
    "tau_e": 1.0,
    "tau_v": 0.5,
    "tau_m": 0.1,
    "contact_rich_subtasks": [],
}


def _to_numpy(x: Any) -> np.ndarray:
    """Convert a torch-like tensor to numpy **without importing torch**.

    Duck-typing rule (INTERFACES §0.3): anything exposing ``detach`` (torch
    tensors) goes through ``detach().cpu().numpy()``; everything else is
    passed through ``np.asarray``.

    Args:
        x: Tensor-like or array-like object.

    Returns:
        ``np.ndarray`` view/copy of the input data.
    """
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _cfg_get(cfg: Any, key: str, default: Any) -> Any:
    """Read ``<namespace>.<key>`` from a Config-like object or plain dict.

    Supports (in order): Config-style dotted ``get`` (``jaguar.config.Config``),
    a flat dict carrying the literal dotted key, and a nested dict
    ``{"<namespace>": {"<key>": ...}}``.

    Args:
        cfg: Config object, nested dict, flat dotted dict, or ``None``.
        key: Dotted key, e.g. ``"planner.h_exec"``.
        default: Returned when the key is absent everywhere.

    Returns:
        The resolved value, or ``default``.
    """
    if cfg is None:
        return default
    get = getattr(cfg, "get", None)
    if callable(get):
        try:
            val = get(key, None)
        except TypeError:  # pragma: no cover — exotic get signatures
            val = None
        if val is not None:
            return val
    if isinstance(cfg, dict):
        namespace, _, leaf = key.partition(".")
        sub = cfg.get(namespace)
        if isinstance(sub, dict) and leaf in sub:
            return sub[leaf]
        if key in cfg:
            return cfg[key]
    return default


def gate_predicate(
    e_fast: float,
    var_k: float,
    margin: float,
    contact_rich: bool,
    tau_e: float = 1.0,
    tau_v: float = 0.5,
    tau_m: float = 0.1,
) -> bool:
    """Escalation trigger σ of the adaptive dual-speed gate (§5.4(0), §4.4).

    Pure function: ``σ = 1`` iff **any** of the four triggers fires —

    * fast-path quick-check energy too high: ``e_fast > tau_e``;
    * ensemble variance too high (N3 risk signal): ``var_k > tau_v``;
    * J0 balance-margin violation (§4.7): ``margin < tau_m``;
    * contact-rich sub-task: ``contact_rich``.

    Comparisons are strict, so values exactly at a threshold do **not**
    trigger escalation. Threshold defaults are [target] placeholders pending
    pilot calibration (§2).

    Args:
        e_fast: Fast-path quick-check energy ``E(â_fast; z_t, g, m_t)``.
        var_k: Predictor M-head ensemble variance signal (scalar).
        margin: J0 normalized balance margin (§5.8 ``margin_t``).
        contact_rich: Whether the current sub-task is contact-rich.
        tau_e: Energy threshold (default 1.0, §3).
        tau_v: Variance threshold (default 0.5, §3).
        tau_m: Margin floor (default 0.1, §3).

    Returns:
        ``True`` when the planner must escalate to the search path (§4.4).
    """
    return bool(
        float(e_fast) > float(tau_e)
        or float(var_k) > float(tau_v)
        or float(margin) < float(tau_m)
        or bool(contact_rich)
    )


@dataclass
class PlanResult:
    """One replanning cycle's output (§4.8 contract).

    Attributes:
        action: Executed action prefix, shape ``(H_exec, D)`` — the first
            ``h_exec`` steps of the winning chunk (receding horizon, §5.4(iv)).
        path: ``"fast"`` or ``"escalate"`` — which path produced the action.
        diagnostics: Dict carrying at least ``e_fast``, ``var_k``, ``margin``
            and ``n_candidates`` (§4.8), plus trigger breakdown and
            path-specific bookkeeping.
    """

    action: np.ndarray
    path: str
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        action = np.asarray(self.action)
        if action.ndim != 2:
            raise ValueError(f"PlanResult.action must be 2-D (H_exec, D), got shape {action.shape}")
        if self.path not in ("fast", "escalate"):
            raise ValueError(f"PlanResult.path must be 'fast' or 'escalate', got {self.path!r}")
        self.action = action


class AdaptiveDualSpeedPlanner:
    """Signal-gated dual-speed planner for J1-C (§4.4 v0.14, §5.4).

    Per replanning cycle (:meth:`plan`):

    **Fast path (default; expected 70-90% of cycles, proposal estimate):**
    flow-head direct inference (``k_fast_n`` chunks, ``euler_steps`` Euler
    steps) -> single latent quick-check (predictor rollout over ``horizon``
    steps -> ensemble variance -> positional energy call) ->
    :func:`gate_predicate`. On pass, the first ``h_exec`` steps of the
    best-energy fast chunk are returned.

    **Escalation path (triggered; expected 10-30%, the A2 metric ``p``):**
    ``k_esc_n`` candidate chunks -> batched latent rollout + energy scoring
    (vectorized verification, §5.4(ii)) -> ``top_n`` selection -> warm-start
    CEM-L2 refinement (§5.4(iii), via the injected ``cem.refine``) -> first
    ``h_exec`` steps of the refined chunk (§5.4(iv)). Consecutive escalation
    failures are the caller's cue to request a J2 goal change (§4.4).

    Duck-typed collaborators (INTERFACES §5.2): ``flow_policy.sample(cond,
    n=, steps=)``, ``predictor.rollout(z0, actions, steps=)`` (optionally
    ``predictor.ensemble_variance``), ``energy_fn`` positional per §5.1,
    ``cem.refine(cands, score_fn)`` per §4.7. All inputs/outputs are numpy;
    torch tensors are converted via ``hasattr(x, "detach")`` without
    importing torch.

    Note: ``proprio`` is accepted per the §4.8 ``plan`` signature but is
    *not* forwarded to ``predictor.rollout`` — the §5.2 duck-typing
    convention calls ``rollout(z0, actions, steps=)`` and the proprio/feas
    rollout-kwarg shapes are unspecified in §4.1 (see integration notes).

    Example:
        >>> import numpy as np
        >>> from jaguar.planner.adaptive_planner import AdaptiveDualSpeedPlanner
        >>> _ = np.set_printoptions(precision=2)  # illustrative only
    """

    def __init__(
        self,
        flow_policy: Callable[..., Any],
        predictor: Callable[..., Any],
        energy_fn: Callable[..., Any],
        cem: Callable[..., Any],
        cfg: Optional[dict] = None,
    ) -> None:
        """Store collaborators and resolve §3 ``planner`` config keys.

        Args:
            flow_policy: Flow-head proxy exposing ``sample(cond, n, steps)``
                returning ``(n, H, D)`` chunks (§4.3).
            predictor: World-model proxy exposing ``rollout(z0, actions,
                steps=)`` returning ``(B, M, S, P, d)`` (§4.1); optionally
                an ``ensemble_variance`` callable.
            energy_fn: Energy model called **positionally** per §5.1:
                ``(pred_z, goal, region_weights, ensemble_var, feasibility,
                balance) -> (B,)`` (§4.2).
            cem: Warm-start CEM-L2 proxy exposing ``refine((n, D), score_fn)
                -> (D,)`` (§4.7); receives flattened top-n chunks.
            cfg: Config object / nested dict / flat dotted dict carrying the
                §3 ``planner`` namespace; ``None`` -> documented defaults.

        Raises:
            ValueError: On non-positive ``h_exec``/``horizon``/``k_fast_n``/
                ``k_esc_n``/``top_n``/``euler_steps`` or negative thresholds.
        """
        self.flow_policy = flow_policy
        self.predictor = predictor
        self.energy_fn = energy_fn
        self.cem = cem

        def _pos_int(key: str) -> int:
            val = int(_cfg_get(cfg, f"planner.{key}", _PLANNER_DEFAULTS[key]))
            if val < 1:
                raise ValueError(f"planner.{key} must be >= 1, got {val}")
            return val

        self.h_exec: int = _pos_int("h_exec")
        self.horizon: int = _pos_int("horizon")
        self.k_fast_n: int = _pos_int("k_fast_n")
        self.k_esc_n: int = _pos_int("k_esc_n")
        self.top_n: int = _pos_int("top_n")
        self.euler_steps: int = _pos_int("euler_steps")

        # CEM hyperparameters (§3) live on the injected cem object; resolved
        # here only so integration can rebuild a cem from planner cfg.
        self.cem_iters: int = int(_cfg_get(cfg, "planner.cem_iters", _PLANNER_DEFAULTS["cem_iters"]))
        self.cem_samples: int = int(_cfg_get(cfg, "planner.cem_samples", _PLANNER_DEFAULTS["cem_samples"]))
        self.cem_elite_frac: float = float(
            _cfg_get(cfg, "planner.cem_elite_frac", _PLANNER_DEFAULTS["cem_elite_frac"])
        )
        self.init_std: float = float(_cfg_get(cfg, "planner.init_std", _PLANNER_DEFAULTS["init_std"]))

        self.tau_e: float = float(_cfg_get(cfg, "planner.tau_e", _PLANNER_DEFAULTS["tau_e"]))
        self.tau_v: float = float(_cfg_get(cfg, "planner.tau_v", _PLANNER_DEFAULTS["tau_v"]))
        self.tau_m: float = float(_cfg_get(cfg, "planner.tau_m", _PLANNER_DEFAULTS["tau_m"]))
        if min(self.tau_e, self.tau_v, self.tau_m) < 0.0:
            raise ValueError("planner gate thresholds tau_e/tau_v/tau_m must be >= 0")
        #: Sub-task types flagged contact-rich upstream (VLM side); the
        #: ``contact_rich`` bool arrives via :meth:`plan` (§4.4 trigger 4).
        self.contact_rich_subtasks: List[str] = list(
            _cfg_get(cfg, "planner.contact_rich_subtasks", _PLANNER_DEFAULTS["contact_rich_subtasks"])
        )

        # A2 metric bookkeeping: escalation frequency p = n_escalations / n_cycles.
        self.n_cycles: int = 0
        self.n_escalations: int = 0

    # -- public API ---------------------------------------------------------

    @property
    def escalation_rate(self) -> float:
        """Online estimate of the escalation frequency ``p`` (A2 metric, §4.4).

        Returns:
            ``n_escalations / n_cycles``; ``0.0`` before the first cycle
            (no division by zero).
        """
        if self.n_cycles == 0:
            return 0.0
        return self.n_escalations / self.n_cycles

    def plan(
        self,
        z_t: np.ndarray,
        goal: np.ndarray,
        region_weights: np.ndarray,
        cond: Dict[str, Any],
        proprio: np.ndarray,
        feas: np.ndarray,
        balance: np.ndarray,
        contact_rich: bool = False,
    ) -> PlanResult:
        """Run one replanning cycle: fast path, escalate on trigger (§4.4).

        Single-sample convention (§2): ``z_t``/``goal`` are ``(P, d)``,
        ``region_weights`` is ``(R, P)``, ``proprio`` is ``(d_u,)``, ``feas``
        is ``(3,)`` = [balance_margin, envelope_shortfall, tracking_error]
        (§4.6), ``balance`` is ``(1,)`` (CoM margin distance, §4.7). The
        gate's ``margin`` is ``feas[0]`` (J0 normalized balance margin,
        §5.8); ``None`` feas is treated as "no margin info" (never violates).
        ``cond`` follows the §2 key convention and is forwarded to the flow
        head untouched.

        Args:
            z_t: Current latent, ``(P, d)``.
            goal: Latent goal ``g``, ``(P, d)``.
            region_weights: Grounding region weights ``Ω_r``, ``(R, P)``.
            cond: Flow-policy condition dict (§2 keys; consumed by
                ``flow_policy.sample``).
            proprio: Proprioceptive embedding ``(d_u,)`` (accepted per the
                §4.8 signature; see class docstring note).
            feas: J0 feasibility vector ``(3,)``; ``feas[0]`` feeds the gate
                margin, the full vector feeds the energy feasibility term.
            balance: Balance term ``(1,)`` fed to the energy (§4.2 term 4).
            contact_rich: Whether the sub-task is contact-rich (§4.4 trigger
                4); upstream decides via ``planner.contact_rich_subtasks``.

        Returns:
            :class:`PlanResult` with ``action`` of shape ``(h_exec, D)``
            (clamped to the chunk length), ``path`` in ``{"fast",
            "escalate"}``, and diagnostics (§4.8 keys).

        Raises:
            ValueError: On shape mismatches (``z_t``/``goal`` not 2-D or
                disagreeing, ``region_weights`` patch dim mismatch, empty
                candidate batches) or non-finite model outputs.
        """
        z_t = np.asarray(_to_numpy(z_t), dtype=float)
        goal = np.asarray(_to_numpy(goal), dtype=float)
        rw = np.asarray(_to_numpy(region_weights), dtype=float)
        feas_arr = None if feas is None else np.asarray(_to_numpy(feas), dtype=float).reshape(-1)
        bal_arr = None if balance is None else np.asarray(_to_numpy(balance), dtype=float).reshape(-1)

        if z_t.ndim != 2:
            raise ValueError(f"z_t must be (P, d), got shape {z_t.shape}")
        if goal.shape != z_t.shape:
            raise ValueError(f"goal shape {goal.shape} must match z_t shape {z_t.shape}")
        if rw.ndim != 2 or rw.shape[1] != z_t.shape[0]:
            raise ValueError(f"region_weights must be (R, {z_t.shape[0]}), got shape {rw.shape}")
        if bal_arr is not None and bal_arr.shape[0] != 1:
            raise ValueError(f"balance must have exactly 1 element, got {bal_arr.shape[0]}")

        P, d = z_t.shape
        margin = float(feas_arr[0]) if feas_arr is not None and feas_arr.shape[0] >= 1 else float("inf")

        self.n_cycles += 1

        # -- fast path: direct inference + single latent quick-check (§4.4) --
        fast_chunks = self._sample_chunks(cond, self.k_fast_n)
        _, fast_var, fast_scores = self._score_chunks(fast_chunks, z_t, goal, rw, feas_arr, bal_arr)
        best = int(np.argmin(fast_scores))
        e_fast = float(fast_scores[best])
        var_k = float(fast_var[best].mean()) if fast_var.ndim >= 2 else float(fast_var)

        triggers = {
            "energy": bool(e_fast > self.tau_e),
            "variance": bool(var_k > self.tau_v),
            "margin": bool(margin < self.tau_m),
            "contact_rich": bool(contact_rich),
        }
        sigma = gate_predicate(e_fast, var_k, margin, contact_rich, self.tau_e, self.tau_v, self.tau_m)

        base_diag: Dict[str, Any] = {
            "e_fast": e_fast,
            "var_k": var_k,
            "margin": margin,
            "contact_rich": bool(contact_rich),
            "triggers": triggers,
            "tau_e": self.tau_e,
            "tau_v": self.tau_v,
            "tau_m": self.tau_m,
        }

        if not sigma:
            chunk = fast_chunks[best]
            action = chunk[: min(self.h_exec, chunk.shape[0])]
            base_diag.update(
                {
                    "n_candidates": int(fast_chunks.shape[0]),
                    "selected_fast": best,
                    "h_exec": int(action.shape[0]),
                    "n_cycles": self.n_cycles,
                    "n_escalations": self.n_escalations,
                }
            )
            logger.debug(
                "fast path accepted (e_fast=%.4f, var_k=%.4f, margin=%.4f)", e_fast, var_k, margin
            )
            return PlanResult(action=action, path="fast", diagnostics=base_diag)

        # -- escalation path: K candidates -> verify -> top-n -> CEM (§5.4) --
        self.n_escalations += 1
        logger.info(
            "escalating (triggers=%s, e_fast=%.4f, var_k=%.4f, margin=%.4f)",
            [k for k, v in triggers.items() if v],
            e_fast,
            var_k,
            margin,
        )
        esc_chunks = self._sample_chunks(cond, self.k_esc_n)
        _, _, esc_scores = self._score_chunks(esc_chunks, z_t, goal, rw, feas_arr, bal_arr)
        if not np.all(np.isfinite(esc_scores)):
            raise ValueError("escalation scoring produced non-finite energies")

        top_k = min(self.top_n, esc_chunks.shape[0])
        order = np.argsort(esc_scores)[:top_k]  # ascending energy = best first
        top_chunks = esc_chunks[order]
        H, D = int(top_chunks.shape[1]), int(top_chunks.shape[2])

        # §5.4(iii): warm-start CEM-L2 on flattened chunks; score_fn mirrors
        # the verification reduction so costs stay comparable (§4.7 contract).
        flat_top = top_chunks.reshape(top_k, -1)  # (top_n, H·D)

        def score_fn(cands: np.ndarray) -> np.ndarray:
            cands = np.asarray(cands, dtype=float)
            if cands.ndim != 2 or cands.shape[1] != H * D:
                raise ValueError(f"score_fn expects (m, {H * D}), got {cands.shape}")
            reshaped = cands.reshape(cands.shape[0], H, D)
            _, _, scores = self._score_chunks(reshaped, z_t, goal, rw, feas_arr, bal_arr)
            return scores

        best_flat = _to_numpy(self.cem.refine(flat_top, score_fn))
        best_flat = np.asarray(best_flat, dtype=float).reshape(-1)
        if best_flat.shape[0] != H * D:
            raise ValueError(
                f"cem.refine returned {best_flat.shape[0]} values, expected {H * D}"
            )
        if not np.all(np.isfinite(best_flat)):
            raise ValueError("cem.refine returned non-finite values")
        best_chunk = best_flat.reshape(H, D)
        action = best_chunk[: min(self.h_exec, H)]

        base_diag.update(
            {
                "n_candidates": int(esc_chunks.shape[0]),
                "top_n": int(top_k),
                "top_indices": [int(i) for i in order],
                "top_energies": [float(s) for s in esc_scores[order]],
                "best_top_energy": float(esc_scores[order].min()) if top_k else None,
                "h_exec": int(action.shape[0]),
                "n_cycles": self.n_cycles,
                "n_escalations": self.n_escalations,
                "escalation_rate": self.escalation_rate,
            }
        )
        return PlanResult(action=action, path="escalate", diagnostics=base_diag)

    # -- internals ----------------------------------------------------------

    def _sample_chunks(self, cond: Dict[str, Any], n: int) -> np.ndarray:
        """Sample ``n`` action chunks from the flow head (§5.4(i)).

        Args:
            cond: Flow-policy condition dict (§2 keys), forwarded untouched.
            n: Number of chunks (``k_fast_n`` or ``k_esc_n``).

        Returns:
            ``(n, H, D)`` float64 array.

        Raises:
            ValueError: On unexpected sample rank or an empty batch.
        """
        raw = _to_numpy(self.flow_policy.sample(cond, n=n, steps=self.euler_steps))
        chunks = np.asarray(raw, dtype=float)
        if chunks.ndim == 2:  # single chunk without batch dim
            chunks = chunks[None]
        if chunks.ndim != 3:
            raise ValueError(f"flow_policy.sample must return (n, H, D), got shape {chunks.shape}")
        if chunks.shape[0] < 1:
            raise ValueError("flow_policy.sample returned an empty batch")
        return chunks

    def _score_chunks(
        self,
        chunks: np.ndarray,
        z_t: np.ndarray,
        goal: np.ndarray,
        rw: np.ndarray,
        feas: Optional[np.ndarray],
        bal: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized latent verification of candidate chunks (§5.4(ii)).

        Rolls out every chunk in one batch, reduces the predictor output
        ``(B, M, S, P, d)`` to the energy's ``(B, P, d)`` slots, and calls
        ``energy_fn`` **positionally** per §5.1.

        Args:
            chunks: ``(B, H, D)`` candidate chunks.
            z_t: Current latent ``(P, d)`` (rollout start, replicated).
            goal: Latent goal ``(P, d)`` (replicated per candidate).
            rw: Region weights ``(R, P)`` (replicated per candidate).
            feas: Feasibility vector ``(F,)`` or ``None`` (replicated).
            bal: Balance term ``(1,)`` or ``None`` (replicated).

        Returns:
            Tuple ``(pred_z (B, P, d), ens_var (B, P, d), scores (B,))``
            where ``pred_z`` is the head/step-averaged predicted latent and
            ``ens_var`` the step-averaged M-head variance (N3 risk signal).

        Raises:
            ValueError: On unexpected rollout rank or score batch mismatch.
        """
        B, H, _D = chunks.shape
        S = min(self.horizon, H)
        acts = chunks[:, :S]
        z0 = np.repeat(z_t[None], B, axis=0)  # (B, P, d)

        pred = np.asarray(_to_numpy(self.predictor.rollout(z0, acts, steps=S)), dtype=float)
        if pred.ndim != 5:
            raise ValueError(
                f"predictor.rollout must return (B, M, S, P, d), got shape {pred.shape}"
            )
        if pred.shape[0] != B or pred.shape[3] != z_t.shape[0] or pred.shape[4] != z_t.shape[1]:
            raise ValueError(
                f"rollout shape {pred.shape} inconsistent with (B={B}, P={z_t.shape[0]}, d={z_t.shape[1]})"
            )

        # Mean-field consequence over heads and horizon steps -> (B, P, d).
        pred_z = pred.mean(axis=(1, 2))
        # M-head ensemble variance: prefer the predictor's own hook (§4.1),
        # fall back to np.var over the M axis.
        ens_fn = getattr(self.predictor, "ensemble_variance", None)
        if callable(ens_fn):
            head_var = np.asarray(_to_numpy(ens_fn(pred)), dtype=float)
        else:
            head_var = np.var(pred, axis=1)
        if head_var.ndim == 4:  # (B, S, P, d)
            ens_var = head_var.mean(axis=1)
        elif head_var.ndim == 3:  # already (B, P, d)
            ens_var = head_var
        else:
            raise ValueError(f"ensemble variance has unexpected rank {head_var.ndim}")

        goal_b = np.repeat(goal[None], B, axis=0)  # (B, P, d)
        rw_b = np.repeat(rw[None], B, axis=0)  # (B, R, P)
        feas_b = None if feas is None else np.repeat(feas[None], B, axis=0)
        bal_b = None if bal is None else np.repeat(bal.reshape(1, 1), B, axis=0)

        scores = np.asarray(
            _to_numpy(
                self.energy_fn(pred_z, goal_b, rw_b, ens_var, feas_b, bal_b)
            ),
            dtype=float,
        ).reshape(-1)
        if scores.shape[0] != B:
            raise ValueError(f"energy_fn returned {scores.shape[0]} scores for batch {B}")
        return pred_z, ens_var, scores