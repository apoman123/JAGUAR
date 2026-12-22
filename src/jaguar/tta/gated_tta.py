"""Gated test-time adaptation (J1-D): LoRA adapters + energy gate + replay.

Proposal §4.5 / §5.5 (Novelty N4/G4). After each executed chunk, the observed
transition ``(z_t, a_hat, m_t, z_{t+1})`` becomes a self-supervised sample: one
gradient step updates **only** the LoRA adapter parameters attached to the
predictor (backbone and vision encoder stay frozen, §4.1). Before committing,
held-out energies on a sliding window of recent transitions are compared —
commit only if the new energy improves over the old by at least ``epsilon``,
otherwise roll back (AdaJEPA has no such stability mechanism). A replay buffer
mixes current-episode and past-episode transitions to suppress catastrophic
forgetting across frequent scene switches (§4.5: "tidy the table" vs "open the
fridge" dynamics must share one model).

Torch discipline (INTERFACES.md §0.3): this module imports **without torch**.
``import torch`` happens lazily inside :func:`inject_lora` and
:meth:`GatedTTA.update`; the gate logic (:func:`energy_gate_accept`,
:class:`ReplayBuffer`, :meth:`GatedTTA._should_accept`) is pure numpy and
tested locally.

Local tests use synthetic transitions — MOCK pipeline checks, not research
results.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, Generator, Sequence

import numpy as np

__all__ = [
    "energy_gate_accept",
    "ReplayBuffer",
    "inject_lora",
    "has_lora",
    "lora_parameters",
    "GatedTTA",
    "REQUIRED_TRANSITION_KEYS",
]

#: Required keys of a TTA transition tuple (proposal §5.5).
REQUIRED_TRANSITION_KEYS: tuple = ("z_t", "action", "margin", "z_next", "episode_id")

#: Default single-step learning rate for the TTA gradient (extension key
#: ``tta.lr``; not part of the §3 tta namespace — see integration notes).
DEFAULT_TTA_LR: float = 1e-3

_MISSING = object()


def _cfg_value(cfg: Any, dotted: str, default: Any) -> Any:
    """Read a config value tolerating Config objects, flat dicts and nested dicts.

    Resolution order: dotted key (``jaguar.config.Config`` style, e.g.
    ``"tta.epsilon"``), then the flat last segment (``"epsilon"`` for a plain
    tta-namespace dict), then nested-dict traversal (``{"tta": {...}}``),
    then ``default``.

    Args:
        cfg: Config-like object, plain dict, or ``None``.
        dotted: Dotted key path inside the ``tta`` namespace.
        default: Value returned when nothing is found.

    Returns:
        The resolved config value.
    """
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
            "torch is required for the GatedTTA update / LoRA path (server-side); "
            "the module itself imports without torch"
        ) from exc
    return torch


def _to_tensor(x: Any):
    """Convert an array-like transition value to a torch tensor (lazy import).

    Torch tensors pass through untouched; numpy/array-like inputs are cast to
    ``float32`` so they compose with default-dtype model parameters.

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


def energy_gate_accept(new_energy: float, old_energy: float, epsilon: float) -> bool:
    """Energy-improvement gate: accept only ``new < old - epsilon`` (§4.5, §5.5).

    The proposal writes the commit rule as ``E_W(theta') <= E_W(theta) - eps``;
    the INTERFACES.md §4.10 contract form is the strict inequality, so an
    improvement of *exactly* ``epsilon`` is rejected here.

    Args:
        new_energy: Held-out window energy after the candidate update.
        old_energy: Held-out window energy before the update.
        epsilon: Minimum required improvement (``>= 0``).

    Returns:
        ``True`` iff the candidate update improves energy by more than
        ``epsilon`` (commit), ``False`` otherwise (roll back).
    """
    return bool(new_energy < old_energy - epsilon)


class ReplayBuffer:
    """Fixed-capacity ring of transitions mixing current and past episodes.

    Anti-catastrophic-forgetting buffer (§4.5): scene switching is frequent in
    humanoid loco-manipulation, so TTA samples are drawn from
    ``B_cur ∪ B_rep`` at ratio ``current_frac`` (§5.5). The buffer keeps at
    most ``capacity`` transitions; appending beyond capacity evicts the
    oldest (ring semantics). "Current episode" is the ``episode_id`` of the
    most recently added transition.

    Example:
        >>> buf = ReplayBuffer(capacity=8, seed=0)
        >>> buf.add({"z_t": np.zeros((2, 4)), "action": np.zeros(3),
        ...          "margin": 0.9, "z_next": np.ones((2, 4)), "episode_id": 0})
        >>> sorted(buf.sample(1, current_frac=1.0))  # doctest: +ELLIPSIS
        ['action', 'episode_id', 'margin', 'z_next', 'z_t']
    """

    def __init__(self, capacity: int = 10000, seed: int = 0):
        """Initialize the buffer.

        Args:
            capacity: Maximum number of transitions kept (oldest evicted).
            seed: RNG seed for deterministic sampling.

        Raises:
            ValueError: If ``capacity`` is not a positive integer.
        """
        capacity = int(capacity)
        if capacity <= 0:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self.capacity: int = capacity
        self._items: deque = deque(maxlen=capacity)
        self._rng = np.random.default_rng(seed)
        self._current_episode: Any = None

    def __len__(self) -> int:
        """Return the number of transitions currently stored."""
        return len(self._items)

    @property
    def current_episode(self) -> Any:
        """Episode id of the most recently added transition (``None`` if empty)."""
        return self._current_episode

    def add(self, transition: dict) -> None:
        """Store one transition, evicting the oldest when at capacity.

        Args:
            transition: Dict with at least the keys ``z_t``, ``action``,
                ``margin``, ``z_next``, ``episode_id`` (extra keys allowed;
                all sampled transitions must share the same key set and
                per-key shapes).

        Raises:
            KeyError: If a required key is missing.
        """
        missing = [k for k in REQUIRED_TRANSITION_KEYS if k not in transition]
        if missing:
            raise KeyError(f"transition missing required keys: {missing}")
        item = {k: np.asarray(v) for k, v in transition.items()}
        self._items.append(item)
        self._current_episode = transition["episode_id"]

    def sample(self, n: int, current_frac: float = 0.5) -> Dict[str, np.ndarray]:
        """Draw ``n`` transitions mixing the current episode and the past.

        ``round(n * current_frac)`` samples come from the current episode and
        the remainder from past episodes; when a pool is too small the deficit
        is refilled from the other pool (without replacement).

        Args:
            n: Number of transitions to draw (``>= 1``).
            current_frac: Fraction of the draw from the current episode,
                in ``[0, 1]``.

        Returns:
            Dict mapping each transition key to a stacked ``(n, ...)``
            ndarray (``margin``/``episode_id`` become ``(n,)``).

        Raises:
            ValueError: If the buffer is empty, ``n <= 0``,
                ``current_frac`` is out of range, or the buffer holds fewer
                than ``n`` transitions.
        """
        items = list(self._items)
        if len(items) == 0:
            raise ValueError("cannot sample from an empty ReplayBuffer")
        n = int(n)
        if n <= 0:
            raise ValueError(f"n must be >= 1, got {n}")
        if not 0.0 <= float(current_frac) <= 1.0:
            raise ValueError(f"current_frac must be in [0, 1], got {current_frac}")
        if n > len(items):
            raise ValueError(f"cannot sample n={n}: buffer holds only {len(items)} transitions")

        cur_idx, past_idx = [], []
        for i, item in enumerate(items):
            if item["episode_id"] == self._current_episode:
                cur_idx.append(i)
            else:
                past_idx.append(i)

        n_cur = min(int(round(n * float(current_frac))), len(cur_idx))
        n_past = n - n_cur
        if n_past > len(past_idx):
            overflow = n_past - len(past_idx)
            n_past = len(past_idx)
            n_cur = min(n_cur + overflow, len(cur_idx))
        if n_cur + n_past < n:  # pragma: no cover - guarded by n <= len(items)
            raise ValueError(f"cannot sample n={n} from pools of size {len(cur_idx)}/{len(past_idx)}")

        sel_cur = (
            self._rng.choice(cur_idx, size=n_cur, replace=False)
            if n_cur and cur_idx
            else np.empty(0, dtype=int)
        )
        sel_past = (
            self._rng.choice(past_idx, size=n_past, replace=False)
            if n_past and past_idx
            else np.empty(0, dtype=int)
        )
        sel = self._rng.permutation(np.concatenate([sel_cur, sel_past]))

        first = items[int(sel[0])]
        return {k: np.stack([items[int(i)][k] for i in sel]) for k in first}


# ---------------------------------------------------------------------------
# LoRA injection (torch-gated; lazy import inside the functions)
# ---------------------------------------------------------------------------

_LORA_CLASS_CACHE: Dict[str, Any] = {}


def _lora_linear_cls():
    """Build (once, cached) the ``LoRALinear`` wrapper class. Needs torch.

    ``LoRALinear`` wraps a frozen ``nn.Linear`` base and adds low-rank adapter
    parameters ``lora_A`` (rank, in) and ``lora_B`` (out, rank, zero-init),
    so the module output is unchanged at injection time:
    ``y = base(x) + dropout(x) @ A^T @ B^T * (alpha / rank)``.

    Returns:
        The ``LoRALinear`` class (an ``nn.Module`` subclass).
    """
    if "cls" not in _LORA_CLASS_CACHE:
        import torch
        import torch.nn as nn

        class LoRALinear(nn.Module):
            """Frozen linear base plus trainable low-rank adapter (§4.5)."""

            is_lora = True

            def __init__(self, base: "nn.Module", rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
                super().__init__()
                self.base = base
                self.rank = int(rank)
                self.alpha = float(alpha)
                self.scaling = self.alpha / self.rank
                in_features = base.in_features
                out_features = base.out_features
                self.lora_A = nn.Parameter(torch.empty(self.rank, in_features))
                self.lora_B = nn.Parameter(torch.zeros(out_features, self.rank))
                nn.init.normal_(self.lora_A, std=1.0 / math.sqrt(in_features))
                self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
                for p in self.base.parameters():
                    p.requires_grad_(False)

            def forward(self, x: Any):
                out = self.base(x)
                delta = self.lora_dropout(x) @ self.lora_A.t() @ self.lora_B.t()
                return out + delta * self.scaling

        _LORA_CLASS_CACHE["cls"] = LoRALinear
    return _LORA_CLASS_CACHE["cls"]


def _wrap_linears(module: Any, cls: Any, nn: Any, rank: int, alpha: float, dropout: float) -> int:
    """Recursively replace ``nn.Linear`` children with ``LoRALinear`` wrappers.

    Already-wrapped (``is_lora``) subtrees are skipped, making the operation
    idempotent.

    Args:
        module: Torch module to transform in place.
        cls: The ``LoRALinear`` class.
        nn: The ``torch.nn`` module (for the ``Linear`` isinstance check).
        rank: Adapter rank.
        alpha: Adapter alpha (scaling = alpha / rank).
        dropout: Dropout on the adapter input path.

    Returns:
        Number of linear layers wrapped.
    """
    replaced = 0
    for name, child in list(module.named_children()):
        if getattr(child, "is_lora", False):
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, cls(child, rank=rank, alpha=alpha, dropout=dropout))
            replaced += 1
        else:
            replaced += _wrap_linears(child, cls, nn, rank, alpha, dropout)
    return replaced


def _freeze_base_parameters(module: Any) -> None:
    """Freeze every parameter except those of LoRA wrappers (idempotent).

    Adapter parameters (``lora_A``/``lora_B``) stay trainable; the frozen
    base linear inside each wrapper was already frozen at wrap time.

    Args:
        module: Torch module whose parameters are frozen in place.
    """
    for m in module.modules():
        if getattr(m, "is_lora", False):
            continue
        for p in m.parameters(recurse=False):
            p.requires_grad_(False)


def inject_lora(module: Any, rank: int = 8, alpha: float = 16, dropout: float = 0.0) -> Any:
    """Attach trainable LoRA adapters to a torch module, in place (§4.5).

    Freezes all base parameters (backbone stays frozen per §4.1/§4.5) and
    wraps every ``nn.Linear`` submodule in a ``LoRALinear`` adapter
    (``lora_B`` zero-init ⇒ module output is unchanged at injection time).
    Idempotent: re-injection keeps the existing adapters and their values.
    Torch is imported lazily inside this function; the module itself stays
    torch-free at import time.

    Args:
        module: A ``torch.nn.Module`` (e.g. the predictor; per §4.5 adapters
            also go on the body/action encoders — the caller injects those
            separately).
        rank: Low-rank adapter rank (default 8, ``tta.lora_rank``).
        alpha: Adapter alpha; effective scaling is ``alpha / rank``
            (default 16, ``tta.lora_alpha``).
        dropout: Dropout probability on the adapter input path.

    Returns:
        The same module, modified in place.

    Raises:
        TypeError: If ``module`` is not a torch module.
        RuntimeError: If torch is not installed.
        ValueError: If the module contains no ``nn.Linear`` submodule.
    """
    if not hasattr(module, "parameters"):
        raise TypeError(
            f"inject_lora expects a torch.nn.Module, got {type(module).__name__!r}"
        )
    torch = _import_torch()
    nn = torch.nn
    cls = _lora_linear_cls()
    replaced = _wrap_linears(module, cls, nn, int(rank), float(alpha), float(dropout))
    _freeze_base_parameters(module)
    if replaced == 0 and not has_lora(module):
        raise ValueError("inject_lora found no nn.Linear submodules to wrap")
    return module


def has_lora(module: Any) -> bool:
    """Return whether the module (or any submodule) carries LoRA wrappers.

    Args:
        module: Torch module (or any object; non-modules return ``False``).

    Returns:
        ``True`` if at least one ``LoRALinear`` wrapper is present.
    """
    if not hasattr(module, "modules"):
        return False
    return any(getattr(m, "is_lora", False) for m in module.modules())


def lora_parameters(module: Any) -> Generator:
    """Yield the trainable LoRA adapter parameters (``lora_A`` then ``lora_B``).

    Args:
        module: A torch module previously passed to :func:`inject_lora`.

    Yields:
        Adapter parameters with ``requires_grad=True`` (one ``nn.Parameter``
        per wrapped linear layer, two per layer).

    Raises:
        TypeError: If ``module`` is not a torch module.
    """
    if not hasattr(module, "modules"):
        raise TypeError(f"lora_parameters expects a torch.nn.Module, got {type(module).__name__!r}")
    for m in module.modules():
        if getattr(m, "is_lora", False):
            yield m.lora_A
            yield m.lora_B


class GatedTTA:
    """Gated test-time adaptation loop for the predictor (J1-D, §4.5/§5.5).

    One :meth:`update` call per executed chunk:

    1. the observed transition joins the replay buffer and the sliding
       held-out window (``tta.window`` transitions),
    2. window energies are evaluated with the current parameters,
    3. a single gradient step of the self-supervised TTA loss
       ``D(P(z_t, a_hat), sg(z_next))`` (§5.5) updates **only** the LoRA
       adapter parameters (lazily injected on first use),
    4. window energies are re-evaluated; the update is committed only if
       :meth:`_should_accept` passes, otherwise the adapters are rolled back
       to their pre-step snapshot.

    The pure-numpy gate (:meth:`_should_accept`) and the replay buffer work
    without torch; :meth:`update` is the torch path and raises a clear
    ``RuntimeError`` when torch is absent.

    Example:
        >>> tta = GatedTTA(None, None, {"tta": {"epsilon": 0.05, "window": 4}})
        >>> tta._should_accept([0.8, 0.85], [1.0, 1.05])
        True
    """

    def __init__(self, predictor: Any, energy_fn: Any, cfg: Any):
        """Store the collaborators and read the ``tta`` config namespace (§3).

        Args:
            predictor: The J1-A predictor (torch module on the server; may be
                ``None`` for pure-gate usage — only :meth:`update` needs it).
            energy_fn: Energy callable for the held-out window energies
                (positional §5.1 convention; ``None`` falls back to the
                mean smooth-L1 prediction error).
            cfg: Config object or dict carrying the ``tta`` namespace
                (``epsilon``, ``window``, ``lora_rank``, ``lora_alpha``,
                ``replay_capacity``; optional extension keys ``lr``, ``seed``).
        """
        self.predictor = predictor
        self.energy_fn = energy_fn
        self.epsilon: float = float(_cfg_value(cfg, "tta.epsilon", 0.05))
        self.window_size: int = int(_cfg_value(cfg, "tta.window", 20))
        self.lora_rank: int = int(_cfg_value(cfg, "tta.lora_rank", 8))
        self.lora_alpha: float = float(_cfg_value(cfg, "tta.lora_alpha", 16))
        self.replay_capacity: int = int(_cfg_value(cfg, "tta.replay_capacity", 10000))
        self.lr: float = float(_cfg_value(cfg, "tta.lr", DEFAULT_TTA_LR))
        self.replay: ReplayBuffer = ReplayBuffer(
            capacity=self.replay_capacity, seed=int(_cfg_value(cfg, "tta.seed", 0))
        )
        self._window: deque = deque(maxlen=self.window_size)
        self.n_updates: int = 0
        self.n_accepted: int = 0

    @property
    def window(self) -> deque:
        """Sliding deque of recent transitions used for the energy gate."""
        return self._window

    def _should_accept(self, window_new: Sequence[float], window_old: Sequence[float]) -> bool:
        """Decide commit vs rollback from the held-out energy windows (§5.5).

        Pure numpy: compares the **mean** window energy (a median statistic
        is a drop-in alternative for outlier-robust gating; the mean matches
        the window-energy semantics of §5.5) and applies
        :func:`energy_gate_accept` with ``self.epsilon``. An empty window
        never accepts (no evidence ⇒ safe default: roll back).

        Args:
            window_new: Per-transition energies after the candidate update.
            window_old: Per-transition energies before the update.

        Returns:
            ``True`` iff ``mean(new) < mean(old) - epsilon``.
        """
        new = np.asarray(window_new, dtype=float).ravel()
        old = np.asarray(window_old, dtype=float).ravel()
        if new.size == 0 or old.size == 0:
            return False
        return energy_gate_accept(float(new.mean()), float(old.mean()), self.epsilon)

    # -- torch path ---------------------------------------------------------

    def _predict_next(self, transition: dict):
        """Predict ``z_hat_{t+1}`` from ``(z_t, action)`` with the predictor.

        Duck-typed against the §4.1 predictor contract: prefers
        ``predictor.rollout(z0 (B,P,d), actions (B,K,D), steps=1)`` returning
        ``(B, M, steps, P, d)`` (ensemble mean, first step), and falls back to
        ``predictor.forward(z_ctx (B,1,P,d), actions, proprio=None,
        feas=None)`` reading ``"pred_z"``. ``margin`` is stored for replay
        mixing but not consumed by this call (see integration notes).

        Args:
            transition: Dict with ``z_t`` and ``action`` entries.

        Returns:
            Tensor of shape ``(B, P, d)`` with ``B=1``.

        Raises:
            RuntimeError: If the predictor exposes neither usable interface.
        """
        z_t = _to_tensor(transition["z_t"])
        action = _to_tensor(transition["action"])
        if z_t.ndim == 2:
            z_t = z_t[None]  # (P, d) -> (1, P, d)
        if action.ndim == 1:
            action = action[None, None]  # (D,) -> (1, 1, D) single-step chunk
        elif action.ndim == 2:
            action = action[None]  # (K, D) -> (1, K, D)

        rollout = getattr(self.predictor, "rollout", None)
        if callable(rollout):
            out = _to_tensor(rollout(z_t, action, steps=1))
            if out.ndim == 5:  # (B, M, steps, P, d)
                return out.mean(dim=1)[:, 0]
            if out.ndim == 4:  # (B, steps, P, d) — no ensemble head
                return out[:, 0]
            raise RuntimeError(
                f"predictor.rollout returned unexpected rank {out.ndim}; "
                "expected (B, M, steps, P, d) per §4.1"
            )

        forward = getattr(self.predictor, "forward", None)
        if callable(forward):
            z_ctx = z_t[:, None]  # (B, 1, P, d): context window W=1
            try:
                result = forward(z_ctx=z_ctx, actions=action, proprio=None, feas=None)
            except TypeError:
                result = forward(z_ctx, action)
            if isinstance(result, dict):
                result = result.get("pred_z")
            if result is None:
                raise RuntimeError("predictor.forward returned no 'pred_z' entry (§4.1)")
            out = _to_tensor(result)
            if out.ndim == 5:
                return out.mean(dim=1)[:, 0]
            if out.ndim == 4:
                return out[:, 0]
            return out
        raise RuntimeError(
            "predictor must expose rollout(z0, actions, steps) or forward(z_ctx, actions) "
            "per §4.1 for GatedTTA.update"
        )

    def _tta_loss(self, transition: dict):
        """Self-supervised TTA loss ``D(P(z_t, a_hat), sg(z_next))`` (§5.5).

        Args:
            transition: Dict with ``z_t``, ``action``, ``z_next``.

        Returns:
            Scalar tensor (mean smooth-L1 between prediction and the
            stop-gradient observed next latent).
        """
        import torch.nn.functional as F

        pred = self._predict_next(transition)
        target = _to_tensor(transition["z_next"])
        if target.ndim == 2:
            target = target[None]
        if target.shape != pred.shape:
            target = target.reshape(pred.shape)
        # stop-gradient on the observed next latent (§5.5: sg(z_next)).
        return F.smooth_l1_loss(pred, target.detach())

    def _transition_energy(self, transition: dict) -> float:
        """Held-out energy of one transition under the current parameters.

        With ``energy_fn``: positional §5.1 call
        ``energy_fn(pred_z (B,P,d), goal (B,P,d), region_weights (B,1,P),
        None, None, None)`` where the self-supervised goal is the observed
        ``z_next`` and the single uniform global region reproduces the Prop 0
        degenerate configuration (§4.2). Without ``energy_fn``: mean
        smooth-L1 distance between prediction and ``z_next``.

        Args:
            transition: Dict with ``z_t``, ``action``, ``z_next``.

        Returns:
            Scalar energy (float).
        """
        import torch
        import torch.nn.functional as F

        pred = self._predict_next(transition)  # (1, P, d)
        z_next = _to_tensor(transition["z_next"])
        if z_next.ndim == 2:
            z_next = z_next[None]
        if self.energy_fn is not None:
            p = pred.shape[-2]
            region_weights = torch.ones(
                pred.shape[0], 1, p, dtype=pred.dtype, device=pred.device
            )
            out = _to_tensor(self.energy_fn(pred, z_next, region_weights, None, None, None))
            if out.numel() == 0:
                return 0.0
            return float(out.reshape(-1)[0].item())
        return float(F.smooth_l1_loss(pred, z_next).item())

    def update(self, transition: dict) -> Dict[str, Any]:
        """Run one gated TTA step on an observed transition (§4.5/§5.5).

        Torch path: lazily injects LoRA adapters into the predictor on first
        use, evaluates held-out window energies before and after a single
        SGD step on the transition's TTA loss, commits when
        :meth:`_should_accept` passes and otherwise restores the pre-step
        adapter snapshot exactly.

        Args:
            transition: Dict with keys ``z_t``, ``action``, ``margin``,
                ``z_next``, ``episode_id`` (numpy or torch values).

        Returns:
            Decision dict ``{"accepted": bool, "old_energy": float,
            "new_energy": float}`` (window-mean energies).

        Raises:
            RuntimeError: If torch is missing or the predictor exposes no
                supported call interface.
            TypeError: If the predictor is not a torch module.
        """
        torch = _import_torch()
        if not hasattr(self.predictor, "parameters"):
            raise TypeError(
                f"GatedTTA.update requires a torch predictor module, got {type(self.predictor).__name__!r}"
            )
        if not has_lora(self.predictor):
            inject_lora(self.predictor, rank=self.lora_rank, alpha=self.lora_alpha)
        params = list(lora_parameters(self.predictor))
        if not params:
            raise RuntimeError("GatedTTA: no LoRA parameters found after injection")
        snapshot = [p.detach().clone() for p in params]

        self.replay.add(transition)
        self._window.append(dict(transition))

        with torch.no_grad():
            old_energies = [self._transition_energy(tr) for tr in list(self._window)]

        loss = self._tta_loss(transition)
        loss.backward()
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p.sub_(self.lr * p.grad)
        for p in self.predictor.parameters():
            p.grad = None

        with torch.no_grad():
            new_energies = [self._transition_energy(tr) for tr in list(self._window)]

        accepted = self._should_accept(new_energies, old_energies)
        if accepted:
            self.n_accepted += 1
        else:
            # Rollback: in-place restore on leaf parameters requires no_grad
            # (server torch run caught the bare `p.copy_(snap)` raising
            # "leaf Variable ... in-place operation").
            with torch.no_grad():
                for p, snap in zip(params, snapshot):
                    p.copy_(snap)
        self.n_updates += 1
        return {
            "accepted": bool(accepted),
            "old_energy": float(np.mean(old_energies)),
            "new_energy": float(np.mean(new_energies)),
        }