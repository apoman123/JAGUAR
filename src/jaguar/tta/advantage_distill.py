"""RECAP-style advantage distillation with energy-shaped advantage (J1-E).

Proposal §4.6 / §5.6 (Novelty N6). Borrowing the RECAP (π*0.6,
arXiv:2511.14759) "advantage conditioning" framing turns online RL into
conditional supervised learning. The difference vs RECAP/GR00T 2: their
advantage comes from task reward / a trained value function / human
correction; ours is the **JEPA energy decrease rate** — a dense, critic-free
endogenous signal from the world model — mixed with a sparse task-success
term and an optional human-correction hook:

    A_i = Σ_k (E_k − E_{k+1})  +  γ^t · 1{success}  +  (human correction)

Distillation weights follow the RECAP softmax form (§5.6):
``w_i = exp(A_i/β) / Σ_j exp(A_j/β)`` and
``L_distill = Σ_i w_i · L_FM(â^(i) | c)``, with the advantage estimate also
fed back to the policy as an extra ``"advantage"`` conditioning key.

Torch discipline (INTERFACES.md §0.3): this module imports **without torch**;
``AdvantageDistillation.loss`` imports torch lazily. Advantage assembly
(:func:`assemble_advantage`, :func:`recap_weights`) is pure numpy and tested
locally on synthetic ΔE sequences (MOCK — pipeline check only, not research
results).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

import numpy as np

__all__ = ["assemble_advantage", "recap_weights", "AdvantageDistillation"]


def _cfg_value(cfg: Any, dotted: str, default: Any) -> Any:
    """Read a config value tolerating Config objects, flat dicts and nested dicts.

    Resolution order: dotted key (``jaguar.config.Config`` style, e.g.
    ``"tta.gamma"``), then the flat last segment (``"gamma"`` for a plain
    tta-namespace dict), then nested-dict traversal (``{"tta": {...}}``),
    then ``default``. Mirrors the helper in :mod:`jaguar.tta.gated_tta`.

    Args:
        cfg: Config-like object, plain dict, or ``None``.
        dotted: Dotted key path inside the ``tta`` namespace.
        default: Value returned when nothing is found.

    Returns:
        The resolved config value.
    """
    _MISSING = object()
    if cfg is None:
        return default
    getter = getattr(cfg, "get", None)
    if callable(getter):
        value = getter(dotted, _MISSING)
        if value is not _MISSING:
            return value
        flat = dotted.rsplit(".", 1)[-1]
        value = getter(flat, _MISSING)
        if value is not _MISSING:
            return value
    node: Any = cfg
    for part in dotted.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return default
    return node


def _import_torch():
    """Lazily import torch, raising a clear error when it is absent.

    Returns:
        The ``torch`` module.

    Raises:
        RuntimeError: If torch is not installed (server-only path).
    """
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - server-only path
        raise RuntimeError(
            "torch is required for AdvantageDistillation.loss (server-side); "
            "the module itself imports without torch"
        ) from exc
    return torch


def _to_tensor(x: Any):
    """Convert an array-like batch value to a ``float32`` torch tensor.

    Torch tensors pass through untouched.

    Args:
        x: Tensor, ndarray, or array-like.

    Returns:
        A ``torch.Tensor``.
    """
    if hasattr(x, "detach"):
        return x
    import torch

    arr = np.asarray(x)
    if arr.dtype.kind in "fiu":
        return torch.as_tensor(arr, dtype=torch.float32)
    return torch.as_tensor(arr)


def assemble_advantage(
    energy_decreases: Sequence[float] | np.ndarray,
    task_success: Optional[bool] = None,
    gamma: float = 0.9,
    human_correction: Optional[float] = None,
) -> np.ndarray:
    """Assemble the per-step advantage for one trajectory (§4.6/§5.6).

    The advantage mixes three terms:

    * **Dense** — the per-step energy decrease rate ``ΔE_k = E_k − E_{k+1}``
      (critic-free, endogenous to the JEPA world model); passes through
      unchanged.
    * **Sparse success** — ``γ^t · 1{success}`` applied at the **final step**
      (``t = K−1``), i.e. the discounted terminal bonus. ``task_success=None``
      (unknown) or ``False`` contributes nothing.
    * **Human correction (placeholder hook)** — when a correction magnitude is
      supplied it is added, undiscounted, at the final step alongside the
      success bonus. TODO(Stage E): wire the real correction interface
      (timestamped corrections, §4.6/§7) in place of this scalar placeholder.

    Args:
        energy_decreases: ``(K,)`` array-like of per-step energy decreases
            ``E_k − E_{k+1}`` (positive = the energy went down).
        task_success: ``True``/``False`` task outcome, or ``None`` when
            unknown (no sparse term).
        gamma: Discount ``γ ∈ [0, 1]`` applied to the success bonus
            (``tta.gamma``, default 0.9).
        human_correction: Optional correction magnitude (float); ``None``
            disables the hook.

    Returns:
        ``(K,)`` float64 ndarray — a fresh copy; the input is not mutated.
        For ``K == 0`` an empty array is returned (no final step exists).

    Raises:
        ValueError: If ``energy_decreases`` is not 1-D, ``gamma`` is negative
            or non-finite, or ``human_correction`` is non-finite.
    """
    de = np.asarray(energy_decreases, dtype=float)
    if de.ndim != 1:
        raise ValueError(f"energy_decreases must be 1-D (K,), got shape {de.shape}")
    gamma = float(gamma)
    if not math.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"gamma must be a finite non-negative float, got {gamma}")
    if human_correction is not None:
        human_correction = float(human_correction)
        if not math.isfinite(human_correction):
            raise ValueError(f"human_correction must be finite, got {human_correction}")

    adv = de.copy()
    k = adv.shape[0]
    if k > 0:
        if task_success:
            # γ^t discounted success bonus at the final step (t = K−1).
            adv[-1] += gamma ** (k - 1) * 1.0
        if human_correction is not None:
            # Placeholder hook: terminal additive correction (§4.6).
            adv[-1] += human_correction
    return adv


def recap_weights(advantages: Sequence[float] | np.ndarray, beta: float = 1.0) -> np.ndarray:
    """RECAP softmax distillation weights ``w_i ∝ exp(A_i/β)`` (§5.6).

    Numerically stable (max-shifted softmax). Higher advantage ⇒ larger
    weight; the weights sum to 1.

    Args:
        advantages: ``(B,)`` array-like of per-trajectory advantages ``A_i``.
        beta: Temperature ``β ≠ 0`` (smaller ⇒ sharper weighting).

    Returns:
        ``(B,)`` float64 ndarray of weights summing to 1.

    Raises:
        ValueError: If ``advantages`` is not 1-D, is empty, or ``beta == 0``.
    """
    a = np.asarray(advantages, dtype=float)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"advantages must be a non-empty 1-D array, got shape {a.shape}")
    beta = float(beta)
    if beta == 0.0:
        raise ValueError("beta must be non-zero")
    z = (a - a.max()) / beta
    w = np.exp(z)
    return w / w.sum()


class AdvantageDistillation:
    """RECAP-style advantage-conditioned offline distillation (J1-E, §4.6/§5.6).

    The policy is conditioned on the advantage estimate (extra ``"advantage"``
    key in the conditioning dict) and trained with advantage-weighted
    flow-matching losses:

    ``L = Σ_i w_i · policy.fm_loss(â^(i)_{i:i+1}, cond_i)``, with
    ``w = recap_weights(A, β)``.

    Per-trajectory advantages ``A_i`` are either given directly (``batch
    ["advantage"]``) or assembled on the fly from per-step
    ``energy_decreases (B, K)`` + ``task_success`` + ``human_correction`` via
    :func:`assemble_advantage`, reduced to a trajectory scalar by summing the
    per-step advantages (matching the trajectory-level ``A_i`` of §5.6).
    """

    def __init__(self, policy: Any, cfg: Any):
        """Store the policy and read the ``tta`` config namespace (§3).

        Args:
            policy: Advantage-conditioned policy exposing
                ``fm_loss(a1 (B,H,D), cond: dict) -> Tensor`` (e.g. the §4.3
                flow-policy head). Duck-typed; checked at :meth:`loss` time.
            cfg: Config object or dict carrying the ``tta`` namespace
                (``gamma`` default 0.9; extension key ``beta`` default 1.0 —
                not part of the §3 namespace, see integration notes).
        """
        self.policy = policy
        self.gamma: float = float(_cfg_value(cfg, "tta.gamma", 0.9))
        self.beta: float = float(_cfg_value(cfg, "tta.beta", 1.0))

    def _trajectory_advantages(self, batch: Dict[str, Any], b: int) -> np.ndarray:
        """Resolve per-trajectory advantages ``(B,)`` from the batch.

        Args:
            batch: Distillation batch (see :meth:`loss`).
            b: Batch size to validate against.

        Returns:
            ``(B,)`` float64 advantages.

        Raises:
            ValueError: If neither ``advantage`` nor ``energy_decreases`` is
                present, or shapes disagree with the batch size.
        """
        adv = batch.get("advantage")
        if adv is not None:
            a = np.asarray(adv, dtype=float).ravel()
            if a.shape[0] != b:
                raise ValueError(f"advantage has {a.shape[0]} entries, expected batch size {b}")
            return a
        ed = batch.get("energy_decreases")
        if ed is None:
            raise ValueError(
                "batch needs either 'advantage' (B,) or 'energy_decreases' (B, K) "
                "to assemble the advantage (§5.6)"
            )
        ed = np.asarray(ed, dtype=float)
        if ed.ndim != 2 or ed.shape[0] != b:
            raise ValueError(f"energy_decreases must be (B, K) with B={b}, got shape {ed.shape}")
        success = batch.get("task_success")
        if success is not None:
            success = np.asarray(success)
            if success.ndim == 0:
                success = np.repeat(bool(success), b)
            if success.shape[0] != b:
                raise ValueError(f"task_success has {success.shape[0]} entries, expected {b}")
        hc = batch.get("human_correction")
        if hc is not None:
            hc = np.asarray(hc, dtype=float)
            if hc.ndim == 0:
                hc = np.repeat(float(hc), b)
        out = np.empty(b, dtype=float)
        for i in range(b):
            s_i = None if success is None else bool(success[i])
            h_i = None if hc is None else float(hc[i])
            out[i] = assemble_advantage(ed[i], s_i, self.gamma, h_i).sum()
        return out

    def loss(self, batch: Dict[str, Any]):
        """Compute the advantage-weighted distillation loss for one batch.

        Torch-gated path (lazy ``import torch``). Expects:

        * ``"actions"``: ``(B, H, D)`` recorded actions ``â^(i)`` to distill;
        * ``"cond"``: conditioning dict (leading batch dim on every value;
          §2 keys such as ``z_t``, ``goal``, ``subtask_emb``, ``proprio``,
          ``env`` — the policy picks what it needs);
        * advantage source: ``"advantage" (B,)`` **or** ``"energy_decreases"
          (B, K)`` plus optional ``"task_success" (B,)``/scalar and
          ``"human_correction"`` (B,)/scalar (§5.6 assembly).

        The advantage estimate is appended to the conditioning dict under the
        key ``"advantage"`` (shape ``(B, 1)``) so the policy can condition on
        it RECAP-style; per-sample losses are weighted by
        :func:`recap_weights`.

        Args:
            batch: Distillation batch dict (see above).

        Returns:
            Scalar ``torch.Tensor`` loss ``Σ_i w_i · L_FM(â^(i) | c, A_i)``.

        Raises:
            RuntimeError: If torch is not installed.
            ValueError: On missing/malformed batch entries.
            AttributeError: If the policy exposes no ``fm_loss``.
        """
        torch = _import_torch()
        if "actions" not in batch:
            raise ValueError("batch must contain 'actions' (B, H, D)")
        if "cond" not in batch or not isinstance(batch["cond"], dict):
            raise ValueError("batch must contain 'cond': a conditioning dict (§2 keys)")
        actions = _to_tensor(batch["actions"])
        if actions.ndim != 3:
            raise ValueError(f"'actions' must be (B, H, D), got shape {tuple(actions.shape)}")
        b = int(actions.shape[0])

        cond = {k: _to_tensor(v) for k, v in batch["cond"].items()}
        for k, v in cond.items():
            if v.ndim == 0 or int(v.shape[0]) != b:
                raise ValueError(
                    f"cond['{k}'] must carry the leading batch dim B={b}, got shape {tuple(v.shape)}"
                )

        adv = self._trajectory_advantages(batch, b)
        weights = recap_weights(adv, self.beta)
        adv_t = torch.as_tensor(adv, dtype=torch.float32).reshape(b, 1)
        w_t = torch.as_tensor(weights, dtype=torch.float32)

        fm_loss = getattr(self.policy, "fm_loss", None)
        if not callable(fm_loss):
            raise AttributeError(
                f"policy of type {type(self.policy).__name__!r} must expose fm_loss(a1, cond) (§4.3)"
            )

        cond_out: Dict[str, Any] = dict(cond)
        cond_out["advantage"] = adv_t  # RECAP-style advantage conditioning (§5.6)

        total = torch.zeros((), dtype=torch.float32)
        for i in range(b):
            cond_i = {k: v[i : i + 1] for k, v in cond_out.items()}
            li = fm_loss(actions[i : i + 1], cond_i)
            total = total + w_t[i] * _to_tensor(li).reshape(())
        return total