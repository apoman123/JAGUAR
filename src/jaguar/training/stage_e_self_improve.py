"""JAGUAR Stage E — real-robot self-improvement loop (plan item P6.7).

Proposal §7 Stage E / §4.6 (J1-E) / §5.6; gated TTA per §4.5 / §5.5; safety
protocol hooks per §4.7. The loop consumes executed-chunk transitions
``(z_t, â, m_t, z_{t+1})`` observed after each chunk and feeds two
adaptation channels:

1. **Gated TTA (§4.5/§5.5)** — :class:`jaguar.tta.gated_tta.GatedTTA`: one
   LoRA gradient step per transition, committed only when the held-out
   window energy improves by more than ``tta.epsilon`` (strict
   ``new < old − ε``), otherwise rolled back; a ``ReplayBuffer`` mixes
   current- and past-episode transitions to suppress catastrophic
   forgetting (§4.5). Wave-1 fact: ``GatedTTA.update`` auto-injects LoRA on
   the **predictor only** — this loop therefore calls :func:`inject_lora`
   on the representation encoder modules (``representation.*``) separately,
   per §4.5 (adapters on predictor + body/action encoders; the vision
   encoder stays frozen).
2. **Advantage distillation (§4.6/§5.6)** — RECAP-style advantage
   conditioning on collected tuples: per-step JEPA energy-decrease rate
   (critic-free dense signal) + sparse task success + optional human
   correction, assembled with :func:`jaguar.tta.advantage_distill.assemble_advantage`
   / :func:`recap_weights` and distilled through
   :meth:`jaguar.tta.advantage_distill.AdvantageDistillation.loss` (the
   policy must expose ``fm_loss(a1, cond)`` per §4.3).

Safety protocol hooks (§4.7): ``safety.pause_on_margin_violation=true``
pauses adaptation (TTA **and** distillation) on a J0 balance-margin
violation (margin below ``safety.margin_threshold``, default
``planner.tau_m`` — 【目標】placeholder pending pilot calibration);
``safety.estop_integration`` is the hardware e-stop adapter point
(``null`` = unwired: events are recorded in
:meth:`SafetyMonitor.pending_estop_events`, never silently dropped).

Discipline (INTERFACES.md §0):
* Real-robot execution is a **hardware-side TODO** —
  :class:`RealRobotTransitionSource` and ``stage_e_run(mock=False)`` raise
  a clear error pointing at the adapter points; this repo ships the loop +
  safety hooks only (configs/stage_e.yaml).
* ``mock=True`` (or ``data.synthetic`` / ``representation.mock``) runs the
  torch-free mirror path (synthetic transitions, ``ReplayBuffer``,
  :func:`energy_gate_accept`) — all synthetic outputs are labeled MOCK.
* Torch discipline (§0.3): the module imports **without torch**; torch
  paths (encoder LoRA injection, ``GatedTTA.update``, distillation loss)
  import torch lazily and are server-only.
* The loop is transition-stream driven, not epoch driven
  (configs/stage_e.yaml: ``training.epochs: 0``) — ``training/common.py``
  ``BaseTrainer`` (owner H, written in parallel) is intentionally **not**
  imported here; import it lazily if a server-side wrapper ever needs it
  (§4.13).
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from jaguar.tta.advantage_distill import (
    AdvantageDistillation,
    assemble_advantage,
    recap_weights,
)
from jaguar.tta.gated_tta import GatedTTA, energy_gate_accept, inject_lora
from jaguar.utils import MetricsLogger, get_logger, save_checkpoint, set_seed

__all__ = [
    "MOCK_LABEL",
    "SafetyDecision",
    "SafetyMonitor",
    "TransitionSource",
    "RealRobotTransitionSource",
    "SyntheticTransitionSource",
    "chunk_episode_transitions",
    "build_distill_batch",
    "assemble_episode_advantages",
    "StageESelfImprove",
    "stage_e_run",
]

#: Honest label attached to every synthetic (MOCK) artifact (§0.5).
MOCK_LABEL = "MOCK — pipeline check only, not research results"

# -- defaults (mirror INTERFACES.md §2/§3; 【目標】placeholders stay placeholders)
DEFAULT_N_EPISODES: int = 2  # stage_e.n_episodes extension key
DEFAULT_STEPS_PER_EPISODE: int = 16  # stage_e.steps_per_episode extension key
DEFAULT_CHUNK_H: int = 8  # planner.h_exec (§2 H_EXEC)
DEFAULT_MARGIN_THRESHOLD: float = 0.1  # planner.tau_m —【目標】placeholder (§2)

#: Scripted synthetic safety events (MOCK): episode 0 step 3 → J0 margin
#: violation; episode 0 step 10 → e-stop flag. Deterministic, seed-stable.
DEFAULT_VIOLATION_SCRIPT: Dict[int, tuple] = {0: (3,)}
DEFAULT_ESTOP_SCRIPT: Dict[int, tuple] = {0: (10,)}

_REAL_HARDWARE_MSG = (
    "Stage E real-robot execution is a hardware-side TODO (proposal §7 "
    "Stage E; configs/stage_e.yaml safety namespace): this repo ships the "
    "self-improvement loop + safety protocol hooks only. Physical transition "
    "collection needs server/hardware-side wiring of: (1) frozen "
    "representation encoders for z_t/z_next (§4.1), (2) the SONIC/J0 "
    "executed-chunk action stream (§4.7), (3) the J0 feasibility-head "
    "balance-margin uplink ~10Hz (§4.7), (4) the physical e-stop reader → "
    "safety.estop_integration adapter. Use mock=True (or data.synthetic="
    "true) for the synthetic pipeline smoke (MOCK outputs)."
)

_MISSING = object()


def _cfg_value(cfg: Any, dotted: str, default: Any) -> Any:
    """Read a config value tolerating Config objects, flat dicts and nested dicts.

    Resolution order mirrors :mod:`jaguar.tta.gated_tta`: dotted key
    (``jaguar.config.Config`` style), then the flat last segment, then
    nested-dict traversal, then ``default``.

    Args:
        cfg: Config-like object, plain dict, or ``None``.
        dotted: Dotted key path (e.g. ``"tta.epsilon"``).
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


def _apply_overrides(cfg: Any, overrides: Dict[str, Any]) -> Any:
    """Apply dotted-key overrides to a ``Config`` or plain nested dict in place.

    Args:
        cfg: :class:`jaguar.config.Config` or nested ``dict`` (mutated).
        overrides: Mapping of dotted key → value (``stage_e_run``'s
            ``**overrides``).

    Returns:
        The same ``cfg`` object.

    Raises:
        TypeError: If ``cfg`` is neither a Config-like object nor a dict.
        ValueError: If an override key is empty.
    """
    for key, value in overrides.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"override key must be a non-empty string, got {key!r}")
        setter = getattr(cfg, "set", None)
        if callable(setter):
            setter(key, value)
            continue
        if not isinstance(cfg, dict):
            raise TypeError(f"cfg must be a Config or dict, got {type(cfg).__name__!r}")
        parts = key.split(".")
        node = cfg
        for part in parts[:-1]:
            nxt = node.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                node[part] = nxt
            node = nxt
        node[parts[-1]] = value
    return cfg


def _safe_float(value: Any) -> Optional[float]:
    """Coerce to a finite float; ``None`` for missing/non-numeric/non-finite input.

    Args:
        value: Candidate scalar (float, numeric string, array-like scalar, ``None``).

    Returns:
        Finite ``float`` or ``None`` (callers treat ``None`` fail-closed where
        safety is involved, §4.7).
    """
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _normalize_optional(values: Any, b: int, name: str) -> List[Any]:
    """Normalize a scalar/list/``None`` per-sample value to a length-``b`` list.

    ``None`` entries are preserved (consumers decide the neutral fill:
    ``task_success`` skips the sparse term, ``human_correction`` adds 0).

    Args:
        values: ``None``, scalar, or length-``b`` list/array.
        b: Expected batch size.
        name: Field name (error messages).

    Returns:
        Length-``b`` list (all ``None`` when ``values is None``).

    Raises:
        ValueError: If a non-scalar length disagrees with ``b``.
    """
    if values is None:
        return [None] * b
    if isinstance(values, (list, tuple)):
        items = list(values)
    else:
        arr = np.asarray(values)
        items = [arr.item()] * b if arr.ndim == 0 else list(arr.ravel())
    if len(items) != b:
        raise ValueError(f"{name} has {len(items)} entries, expected batch size {b}")
    return items


def _normalize_encoders(encoders: Any) -> Dict[str, Any]:
    """Normalize the encoder argument to an ordered ``{name: module}`` dict.

    Args:
        encoders: ``None``, ``{name: module}`` dict, or sequence of modules
            (named ``encoder_0``, ``encoder_1``, ...).

    Returns:
        Ordered dict of encoder name → torch module.

    Raises:
        TypeError: On unsupported container types.
    """
    if encoders is None:
        return {}
    if isinstance(encoders, dict):
        return dict(encoders)
    if isinstance(encoders, (list, tuple)):
        return {f"encoder_{i}": m for i, m in enumerate(encoders)}
    raise TypeError(
        "encoders must be a dict {name: module} or a sequence of modules, "
        f"got {type(encoders).__name__!r}"
    )


def _json_fallback(obj: Any) -> Any:
    """JSON serializer for numpy scalars/arrays (torch-free checkpoint bundle).

    Args:
        obj: Object encountered during ``json.dump``.

    Returns:
        A JSON-serializable representation.
    """
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


# ---------------------------------------------------------------------------
# Safety protocol hooks (§4.7)
# ---------------------------------------------------------------------------


@dataclass
class SafetyDecision:
    """Outcome of one safety check on an observed transition (§4.7).

    Attributes:
        margin: J0 balance margin read from the transition (``None`` when
            missing/non-finite — fail-closed violation).
        margin_violation: ``True`` when margin is unavailable or below the
            threshold (default ``planner.tau_m``, 【目標】placeholder).
        estop: ``True`` when the transition carries an e-stop flag.
        paused: ``True`` when adaptation is paused **after** this check
            (margin violation + ``safety.pause_on_margin_violation``).
        reason: Human-readable explanation (``None`` when all clear).
    """

    margin: Optional[float]
    margin_violation: bool
    estop: bool
    paused: bool
    reason: Optional[str]

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly dict (metrics logging)."""
        return {
            "margin": self.margin,
            "margin_violation": self.margin_violation,
            "estop": self.estop,
            "paused": self.paused,
            "reason": self.reason,
        }


class SafetyMonitor:
    """J0 safety protocol hooks for the Stage E loop (§4.7, P6.7).

    Two hooks, both config-driven (``safety`` namespace,
    configs/stage_e.yaml):

    * **Margin pause** — ``pause_on_margin_violation=true`` pauses
      adaptation (the loop skips TTA updates *and* distillation while
      paused) when the observed J0 balance margin drops below
      ``safety.margin_threshold`` (default ``planner.tau_m`` = 0.1,
      【目標】placeholder pending pilot calibration). A missing/NaN margin
      is a **fail-closed** violation: the safety hook never guesses.
      The loop auto-resumes at the next episode start (new scene ⇒ new
      safety envelope); :meth:`resume` also allows explicit resumption.
    * **E-stop integration point** — ``safety.estop_integration`` is the
      hardware adapter point (TODO server/hardware: physical SONIC e-stop
      wiring, §4.7 "物理層保留 SONIC 原有的临界阻尼彈簧與 e-stop"). When a
      callable is provided it receives an event payload dict on every e-stop
      flag; when ``null`` (default) events are recorded in
      :attr:`pending_estop_events` — never silently dropped.

    Example:
        >>> mon = SafetyMonitor({"safety": {"pause_on_margin_violation": True}})
        >>> d = mon.check({"margin": 0.01, "episode_id": 0})
        >>> d.margin_violation, d.paused
        (True, True)
    """

    def __init__(self, cfg: Any = None, estop_adapter: Any = None):
        """Initialize the monitor and read the ``safety`` config namespace.

        Args:
            cfg: Config-like object (``safety.pause_on_margin_violation``,
                ``safety.margin_threshold``, ``safety.estop_integration``;
                margin threshold falls back to ``planner.tau_m``).
            estop_adapter: Optional explicit e-stop callable; takes precedence
                over ``cfg["safety.estop_integration"]``.

        Raises:
            TypeError: If the resolved e-stop adapter is not callable.
        """
        self.pause_on_violation: bool = bool(
            _cfg_value(cfg, "safety.pause_on_margin_violation", True)
        )
        default_threshold = float(_cfg_value(cfg, "planner.tau_m", DEFAULT_MARGIN_THRESHOLD))
        self.margin_threshold: float = float(
            _cfg_value(cfg, "safety.margin_threshold", default_threshold)
        )
        adapter = estop_adapter
        if adapter is None:
            adapter = _cfg_value(cfg, "safety.estop_integration", None)
        if adapter is not None and not callable(adapter):
            raise TypeError(
                "safety.estop_integration must be a callable adapter or null "
                f"(hardware TODO point), got {type(adapter).__name__!r}"
            )
        self.estop_adapter = adapter
        self._paused: bool = False
        self.n_violations: int = 0
        self.n_estops: int = 0
        self.pending_estop_events: List[Dict[str, Any]] = []

    @property
    def paused(self) -> bool:
        """Whether adaptation is currently paused (margin violation hook)."""
        return self._paused

    def resume(self) -> bool:
        """Resume adaptation after a pause; returns whether a pause was active."""
        was = self._paused
        self._paused = False
        return was

    def check(self, transition: dict) -> SafetyDecision:
        """Evaluate the safety hooks for one observed transition (§4.7).

        Args:
            transition: Transition dict; reads ``margin`` (J0 balance margin
                uplink) and optional ``estop`` (bool flag).

        Returns:
            :class:`SafetyDecision` — ``paused`` reflects the state **after**
            this check (a violation with the pause hook enabled pauses
            immediately).
        """
        margin = _safe_float(transition.get("margin"))
        violation = (
            margin is None
            or not math.isfinite(margin)
            or margin < self.margin_threshold
        )
        estop = bool(transition.get("estop", False))

        if estop:
            self.n_estops += 1
            payload = {
                "margin": margin,
                "episode_id": transition.get("episode_id"),
                "estop": True,
                "source": "jaguar.training.stage_e_self_improve",
            }
            if self.estop_adapter is not None:
                self.estop_adapter(payload)
            else:
                # Hardware adapter point (TODO server/hardware): record, never drop.
                self.pending_estop_events.append(payload)

        if violation:
            self.n_violations += 1
            if self.pause_on_violation:
                self._paused = True

        reason: Optional[str] = None
        if margin is None:
            reason = "margin unavailable/non-finite — fail-closed violation (§4.7)"
        elif violation:
            reason = (
                f"J0 margin violation: margin={margin:.4f} < "
                f"threshold={self.margin_threshold:.4f} (【目標】placeholder)"
            )
            if self.pause_on_violation:
                reason += " — adaptation paused"
        return SafetyDecision(
            margin=margin,
            margin_violation=violation,
            estop=estop,
            paused=self._paused,
            reason=reason,
        )


# ---------------------------------------------------------------------------
# Transition collection interfaces (§5.5)
# ---------------------------------------------------------------------------


class TransitionSource:
    """Interface for executed-chunk transition collection (proposal §5.5).

    Concrete sources implement three methods:

    * ``start_episode(episode_id)`` — begin a new episode (reset per-episode
      state, e.g. synthesize the episode latent goal);
    * ``step()`` — return the next transition dict. Required keys
      (``gated_tta.REQUIRED_TRANSITION_KEYS``, §5.5): ``z_t (P,d)``,
      ``action (D,)``, ``margin`` (J0 balance margin), ``z_next (P,d)``,
      ``episode_id``; optional ``estop`` (bool) plus distillation extras
      ``energy``/``energy_next`` (floats, §4.6 advantage signal),
      ``subtask_emb (S,)``, ``proprio (d_u,)``, ``env (d_e,)`` (§4.3 cond
      keys); mock-gate extras ``energy_old``/``energy_new`` (floats);
    * ``episode_summary(episode_id)`` — ``{"task_success": bool|None,
      "human_correction": float|None, "goal": (P,d)|None}`` (§4.6/§5.6).
    """

    MOCK: bool = False

    def start_episode(self, episode_id: int) -> None:
        """Begin episode ``episode_id``. Hardware-side TODO (§4.7 wiring)."""
        raise NotImplementedError(_REAL_HARDWARE_MSG)

    def step(self) -> dict:
        """Return the next observed transition. Hardware-side TODO (§5.5)."""
        raise NotImplementedError(_REAL_HARDWARE_MSG)

    def episode_summary(self, episode_id: int) -> dict:
        """Return episode outcome (success/correction/goal). Hardware-side TODO."""
        raise NotImplementedError(_REAL_HARDWARE_MSG)


class RealRobotTransitionSource(TransitionSource):
    """Real-robot transition source — **hardware-side TODO** (clear error).

    This repo ships the loop + safety protocol hooks only
    (configs/stage_e.yaml: 「本 repo 只到接口＋安全协议 hooks；实机执行在
    server/硬件端」). Server/hardware wiring points, in order:

    1. ``encoder`` — frozen representation encoders (§4.1) producing
       ``z_t`` / ``z_next`` from observed frames;
    2. ``executor`` — SONIC/J0 executed-chunk action stream (§4.7): the
       ``action`` recorded per transition is the executed chunk â;
    3. ``feasibility_head`` — J0 feasibility-head uplink (~10Hz, §4.7)
       supplying the ``margin`` (balance margin) consumed by
       :class:`SafetyMonitor`;
    4. ``estop_reader`` — physical e-stop state (SONIC layer, §4.7) feeding
       the ``estop`` flag / ``safety.estop_integration`` adapter.

    Every method raises :class:`NotImplementedError` until that wiring
    exists — the failure is deliberate and loud, never a silent fallback.
    """

    MOCK: bool = False

    def __init__(
        self,
        encoder: Any = None,
        executor: Any = None,
        feasibility_head: Any = None,
        estop_reader: Any = None,
    ):
        """Store (unused until hardware wiring) the collaborator handles.

        Args:
            encoder: Frozen representation encoder (z encoding, §4.1).
            executor: SONIC/J0 executor exposing the executed action stream.
            feasibility_head: J0 feasibility head (margin uplink, §4.7).
            estop_reader: Physical e-stop state reader (§4.7).
        """
        self.encoder = encoder
        self.executor = executor
        self.feasibility_head = feasibility_head
        self.estop_reader = estop_reader

    def start_episode(self, episode_id: int) -> None:
        """Raise — hardware-side TODO (§4.7/§5.5 wiring required)."""
        raise NotImplementedError(_REAL_HARDWARE_MSG)

    def step(self) -> dict:
        """Raise — hardware-side TODO (§4.7/§5.5 wiring required)."""
        raise NotImplementedError(_REAL_HARDWARE_MSG)

    def episode_summary(self, episode_id: int) -> dict:
        """Raise — hardware-side TODO (§4.7/§5.5 wiring required)."""
        raise NotImplementedError(_REAL_HARDWARE_MSG)


class SyntheticTransitionSource(TransitionSource):
    """Deterministic synthetic transitions for the mock smoke — **MOCK**.

    Generates §5.5 transition tuples plus the distillation/gate extras on a
    seeded RNG (reproducible; same seed ⇒ identical stream). Scripted safety
    events (MOCK, deterministic): episode 0 step 3 carries a J0 margin
    violation (``margin=0.01`` < threshold) and episode 0 step 10 carries an
    e-stop flag; all other margins are healthy ``U(0.2, 1.0)``. Episode
    outcomes: ``task_success = (episode_id % 2 == 0)``, human correction
    ``0.25`` on episode 1 — deterministic placeholders, **not** research
    results.

    Synthetic energies (MOCK): per-step trajectory energies ``U(0.5, 1.5)``
    with ``energy_next = energy − U(−0.2, 0.3)`` (ΔE can be negative);
    gate proxies ``energy_old ~ U(0.8, 1.2)``,
    ``energy_new = energy_old − U(−0.1, 0.2)`` (the strict gate
    ``new < old − ε`` therefore sometimes accepts, sometimes rolls back).
    """

    MOCK: bool = True

    def __init__(
        self,
        seed: int = 0,
        patches: int = 4,
        dim: int = 8,
        action_dim: int = 6,
        subtask_dim: int = 8,
        proprio_dim: int = 6,
        env_dim: int = 3,
        violation_script: Optional[Dict[int, tuple]] = None,
        estop_script: Optional[Dict[int, tuple]] = None,
        human_correction_episode: Optional[int] = 1,
    ):
        """Initialize the seeded synthetic generator.

        Args:
            seed: RNG seed (deterministic stream).
            patches: Latent patch count ``P`` (small for smoke; canonical
                ``NUM_PATCHES=576`` on the server, §2).
            dim: Latent feature width ``d`` per patch.
            action_dim: Action dimension ``D`` (canonical 78/66, §2).
            subtask_dim: Sub-task embedding width ``S``.
            proprio_dim: Proprioceptive embedding width ``d_u``.
            env_dim: Environment embedding width ``d_e``.
            violation_script: ``{episode_id: (step_indices,)}`` forcing
                low-margin steps (default ``{0: (3,)}``).
            estop_script: ``{episode_id: (step_indices,)}`` forcing e-stop
                steps (default ``{0: (10,)}``).
            human_correction_episode: Episode id receiving the scripted
                human-correction magnitude (``None`` disables).
        """
        self._rng = np.random.default_rng(int(seed))
        self.patches = int(patches)
        self.dim = int(dim)
        self.action_dim = int(action_dim)
        self.subtask_dim = int(subtask_dim)
        self.proprio_dim = int(proprio_dim)
        self.env_dim = int(env_dim)
        self.violation_script = (
            DEFAULT_VIOLATION_SCRIPT if violation_script is None else dict(violation_script)
        )
        self.estop_script = (
            DEFAULT_ESTOP_SCRIPT if estop_script is None else dict(estop_script)
        )
        self.human_correction_episode = human_correction_episode
        self._episode_id: Optional[int] = None
        self._step_in_episode: int = 0
        self._goals: Dict[int, np.ndarray] = {}

    def start_episode(self, episode_id: int) -> None:
        """Begin episode ``episode_id`` and synthesize its latent goal (MOCK).

        Args:
            episode_id: Integer episode identifier.
        """
        self._episode_id = int(episode_id)
        self._step_in_episode = 0
        self._goals[self._episode_id] = self._rng.normal(
            size=(self.patches, self.dim)
        )

    def step(self) -> dict:
        """Return the next synthetic transition (MOCK — labeled, deterministic).

        Returns:
            Transition dict with §5.5 required keys plus ``estop``,
            ``energy``/``energy_next`` (advantage), ``energy_old``/
            ``energy_new`` (mock-gate proxies) and the §4.3 cond parts
            ``subtask_emb``/``proprio``/``env``.

        Raises:
            RuntimeError: If called before :meth:`start_episode`.
        """
        if self._episode_id is None:
            raise RuntimeError("SyntheticTransitionSource.step requires start_episode first")
        rng = self._rng
        ep = self._episode_id
        idx = self._step_in_episode
        z_t = rng.normal(size=(self.patches, self.dim))
        z_next = z_t + 0.05 * rng.normal(size=(self.patches, self.dim))
        action = rng.normal(size=(self.action_dim,))
        scripted_violation = idx in self.violation_script.get(ep, ())
        margin = 0.01 if scripted_violation else float(rng.uniform(0.2, 1.0))
        estop = idx in self.estop_script.get(ep, ())
        energy = float(rng.uniform(0.5, 1.5))
        energy_next = energy - float(rng.uniform(-0.2, 0.3))  # ΔE ∈ (−0.3, +0.2)
        energy_old = float(rng.uniform(0.8, 1.2))
        energy_new = energy_old - float(rng.uniform(-0.1, 0.2))
        self._step_in_episode += 1
        return {
            # §5.5 required keys
            "z_t": z_t,
            "action": action,
            "margin": margin,
            "z_next": z_next,
            "episode_id": ep,
            # safety + advantage + gate extras (MOCK)
            "estop": estop,
            "energy": energy,
            "energy_next": energy_next,
            "energy_old": energy_old,
            "energy_new": energy_new,
            # §4.3 cond parts
            "subtask_emb": rng.normal(size=(self.subtask_dim,)),
            "proprio": rng.normal(size=(self.proprio_dim,)),
            "env": rng.normal(size=(self.env_dim,)),
        }

    def episode_summary(self, episode_id: int) -> dict:
        """Return the deterministic synthetic episode outcome (MOCK).

        Args:
            episode_id: Episode previously passed to :meth:`start_episode`.

        Returns:
            ``{"task_success": bool, "human_correction": float|None,
            "goal": (P,d) ndarray|None}`` — success on even episodes,
            scripted human correction on ``human_correction_episode``.
        """
        episode_id = int(episode_id)
        hc: Optional[float] = None
        if (
            self.human_correction_episode is not None
            and episode_id == int(self.human_correction_episode)
        ):
            hc = 0.25  # MOCK placeholder magnitude (§4.6 human-correction hook)
        return {
            "task_success": bool(episode_id % 2 == 0),
            "human_correction": hc,
            "goal": self._goals.get(episode_id),
        }


# ---------------------------------------------------------------------------
# Pure assembly: chunks → distillation batch → advantages (§4.6/§5.6)
# ---------------------------------------------------------------------------

_CHUNK_REQUIRED_KEYS = (
    "z_t",
    "z_next",
    "action",
    "energy",
    "energy_next",
    "subtask_emb",
    "proprio",
    "env",
)


def chunk_episode_transitions(
    transitions: Sequence[dict], chunk_h: int, goal: Optional[np.ndarray] = None
) -> List[Dict[str, Any]]:
    """Group per-step transitions into fixed-size action chunks (§4.4 H_EXEC).

    Only **complete** chunks are kept; a partial tail (fewer than ``chunk_h``
    remaining steps) is dropped and reported by the caller via the chunk
    count. Per-chunk records carry the distillation schema:

    * ``actions (H, D)`` — executed chunk â stacked in order;
    * ``z_t (P, d)`` — chunk-start latent; ``goal (P, d)`` — episode goal
      (falls back to the chunk-last ``z_next`` when ``goal is None``);
    * ``subtask_emb (S,)`` / ``proprio (d_u,)`` / ``env (d_e,)`` — chunk-start
      cond parts (§4.3 keys);
    * ``energy_decreases (H,)`` — per-step ``ΔE_k = E_k − E_{k+1}`` with
      ``E_H`` taken from the chunk-last ``energy_next`` (§4.6 dense signal).

    Args:
        transitions: Ordered per-step transition dicts (synthetic or real).
        chunk_h: Chunk horizon ``H`` (``planner.h_exec``, ≥ 1).
        goal: Optional episode-level latent goal ``(P, d)``.

    Returns:
        List of chunk records (possibly empty when ``len(transitions) < H``).

    Raises:
        ValueError: If ``chunk_h < 1``.
        KeyError: If a transition lacks a required assembly key.
    """
    chunk_h = int(chunk_h)
    if chunk_h < 1:
        raise ValueError(f"chunk_h must be >= 1, got {chunk_h}")
    records: List[Dict[str, Any]] = []
    n_chunks = (len(transitions)) // chunk_h
    for c in range(n_chunks):
        step = list(transitions[c * chunk_h : (c + 1) * chunk_h])
        for key in _CHUNK_REQUIRED_KEYS:
            if key not in step[0]:
                raise KeyError(
                    f"transition missing key '{key}' required for chunk assembly "
                    "(distillation extras per TransitionSource protocol)"
                )
        first, last = step[0], step[-1]
        energies = [float(s["energy"]) for s in step]
        e_final = float(last["energy_next"])  # E_H after the chunk's last step
        decreases = np.array(
            [
                energies[k] - (energies[k + 1] if k + 1 < chunk_h else e_final)
                for k in range(chunk_h)
            ],
            dtype=float,
        )
        records.append(
            {
                "actions": np.stack([np.asarray(s["action"], dtype=float) for s in step]),
                "z_t": np.asarray(first["z_t"], dtype=float),
                "goal": (
                    np.asarray(goal, dtype=float)
                    if goal is not None
                    else np.asarray(last["z_next"], dtype=float)
                ),
                "subtask_emb": np.asarray(first["subtask_emb"], dtype=float),
                "proprio": np.asarray(first["proprio"], dtype=float),
                "env": np.asarray(first["env"], dtype=float),
                "energy_decreases": decreases,
            }
        )
    return records


def build_distill_batch(
    records: Sequence[Dict[str, Any]],
    task_success: Any = None,
    human_correction: Any = None,
) -> Dict[str, Any]:
    """Assemble the RECAP-style distillation batch from chunk records (§5.6).

    Batch schema (consumed by
    :meth:`jaguar.tta.advantage_distill.AdvantageDistillation.loss`):

    * ``"actions" (B, H, D)`` — recorded actions â to distill;
    * ``"cond"`` — §4.3 conditioning dict (leading batch dim on every
      value): ``z_t``, ``goal``, ``subtask_emb``, ``proprio``, ``env``;
    * ``"energy_decreases" (B, H)`` — per-step dense energy decreases;
      ``AdvantageDistillation`` assembles per-trajectory advantages via
      :func:`assemble_advantage` (reuse, not re-implementation);
    * optional ``"task_success" (B,)`` bool and ``"human_correction" (B,)``
      float (``None`` entries filled with 0.0 — additive-neutral; the key
      is omitted entirely when every entry is ``None``).

    Args:
        records: Chunk records from :func:`chunk_episode_transitions` (non-empty).
        task_success: Scalar bool, length-``B`` list/array, or ``None``
            (unknown outcome → no sparse term).
        human_correction: Scalar float, length-``B`` list/array (``None``
            entries allowed), or ``None`` (hook disabled).

    Returns:
        Distillation batch dict.

    Raises:
        ValueError: If ``records`` is empty or per-sample lengths disagree
            with ``B``.
    """
    if not records:
        raise ValueError("build_distill_batch requires at least one chunk record")
    b = len(records)
    actions = np.stack([np.asarray(r["actions"], dtype=float) for r in records])
    cond = {
        "z_t": np.stack([np.asarray(r["z_t"], dtype=float) for r in records]),
        "goal": np.stack([np.asarray(r["goal"], dtype=float) for r in records]),
        "subtask_emb": np.stack([np.asarray(r["subtask_emb"], dtype=float) for r in records]),
        "proprio": np.stack([np.asarray(r["proprio"], dtype=float) for r in records]),
        "env": np.stack([np.asarray(r["env"], dtype=float) for r in records]),
    }
    batch: Dict[str, Any] = {
        "actions": actions,
        "cond": cond,
        "energy_decreases": np.stack(
            [np.asarray(r["energy_decreases"], dtype=float) for r in records]
        ),
    }
    success_items = _normalize_optional(task_success, b, "task_success")
    if any(v is not None for v in success_items):
        batch["task_success"] = np.array([bool(v) for v in success_items])
    hc_items = _normalize_optional(human_correction, b, "human_correction")
    if any(v is not None for v in hc_items):
        # None → 0.0: adding zero is exactly the "hook disabled" semantics.
        batch["human_correction"] = np.array(
            [0.0 if v is None else float(v) for v in hc_items]
        )
    return batch


def assemble_episode_advantages(
    records: Sequence[Dict[str, Any]],
    gamma: float,
    task_success: Any = None,
    human_correction: Any = None,
) -> np.ndarray:
    """Assemble per-trajectory advantages ``A_i`` with the contract function (§5.6).

    Thin loop over :func:`jaguar.tta.advantage_distill.assemble_advantage`
    (dense ΔE + γ^(K−1)·success + human-correction hook), reduced to the
    trajectory scalar ``A_i = Σ_k adv_k`` — the same reduction
    ``AdvantageDistillation`` applies internally. Used for metrics logging
    (mean advantage / RECAP weights) independent of the torch loss path.

    Args:
        records: Chunk records (each with ``energy_decreases (H,)``).
        gamma: Discount γ (``tta.gamma``).
        task_success: Scalar/list/``None`` per-sample success.
        human_correction: Scalar/list/``None`` per-sample correction.

    Returns:
        ``(B,)`` float64 advantages.

    Raises:
        ValueError: If ``records`` is empty.
    """
    if not records:
        raise ValueError("assemble_episode_advantages requires at least one record")
    b = len(records)
    success_items = _normalize_optional(task_success, b, "task_success")
    hc_items = _normalize_optional(human_correction, b, "human_correction")
    out = np.empty(b, dtype=float)
    for i, rec in enumerate(records):
        s_i = None if success_items[i] is None else bool(success_items[i])
        h_i = None if hc_items[i] is None else float(hc_items[i])
        out[i] = float(
            assemble_advantage(rec["energy_decreases"], s_i, gamma, h_i).sum()
        )
    return out


# ---------------------------------------------------------------------------
# The loop itself
# ---------------------------------------------------------------------------


class StageESelfImprove:
    """Transition-stream self-improvement loop (P6.7; §7 Stage E).

    One :meth:`run` pass drives ``n_episodes`` episodes; each episode pulls
    transitions from a :class:`TransitionSource` and, per transition:

    1. runs the :class:`SafetyMonitor` hooks (§4.7) — margin violation with
       ``pause_on_margin_violation`` pauses adaptation (TTA **and**
       distillation; collection/replay continue), e-stop flags are routed to
       the ``safety.estop_integration`` adapter (or recorded);
    2. performs one gated TTA step — torch path:
       :meth:`jaguar.tta.gated_tta.GatedTTA.update` returning
       ``{'accepted', 'old_energy', 'new_energy'}`` (Wave-1 fact: LoRA is
       auto-injected on the predictor **only**; this loop injects the
       ``representation.*`` encoder modules separately via
       :func:`inject_lora`, §4.5). Mock path (``mock=True``, torch-free):
       the same strict gate (:func:`energy_gate_accept` over window means,
       mirroring ``GatedTTA._should_accept``) on the transition's synthetic
       proxy energies, with transitions fed to the shared
       :class:`jaguar.tta.gated_tta.ReplayBuffer` (current + past episode
       mixing, §4.5).

    At episode end the collected steps are chunked (:func:`chunk_episode_transitions`)
    and distilled (:func:`build_distill_batch` → ``AdvantageDistillation.loss``,
    policy must expose ``fm_loss(a1, cond)`` per §4.3). The mock path
    assembles and logs advantages (``assemble_advantage``/``recap_weights``)
    but skips the torch policy loss.

    Example:
        >>> engine = StageESelfImprove(cfg=None, source=SyntheticTransitionSource(seed=0),
        ...                            mock=True)
        >>> summary = engine.run(n_episodes=1, steps_per_episode=8)
        >>> summary["mock"], summary["transitions_collected"]
        (True, 8)
    """

    def __init__(
        self,
        cfg: Any = None,
        source: Optional[TransitionSource] = None,
        predictor: Any = None,
        energy_fn: Any = None,
        policy: Any = None,
        encoders: Any = None,
        mock: bool = False,
        metrics: Optional[MetricsLogger] = None,
        logger: Any = None,
    ):
        """Initialize the loop, its collaborators and the tta/safety namespaces.

        Args:
            cfg: Config-like object (``tta.*``, ``safety.*``, ``planner.h_exec``,
                ``representation.lora_modules``, ``stage_e.*`` extension keys).
            source: Transition source (required).
            predictor: J1-A predictor (torch module on the server; ``None``
                only for the mock mirror path).
            energy_fn: Energy callable for held-out window energies (§5.1
                positional convention; ``None`` → GatedTTA smooth-L1 fallback).
            policy: Advantage-conditioned policy exposing ``fm_loss(a1, cond)``
                (§4.3); ``None`` disables the distillation loss (advantages
                still logged).
            encoders: Representation encoder modules for **separate** LoRA
                injection (dict ``{name: module}`` or sequence; Wave-1 fact:
                GatedTTA auto-injects the predictor only). Selection via
                ``representation.lora_modules`` (default ``("proprio",
                "action")`` per §4.5 — the vision encoder stays frozen).
            mock: Torch-free mirror gate path (synthetic smoke).
            metrics: Optional :class:`jaguar.utils.MetricsLogger` (JSONL).
            logger: Optional logger (default ``jaguar.stage_e``).

        Raises:
            ValueError: If ``source`` is ``None``.
            AttributeError: If ``policy`` is given but exposes no ``fm_loss``.
            TypeError: If ``encoders`` has an unsupported container type.
        """
        if source is None:
            raise ValueError("StageESelfImprove requires a TransitionSource")
        if policy is not None and not callable(getattr(policy, "fm_loss", None)):
            raise AttributeError(
                f"policy of type {type(policy).__name__!r} must expose "
                "fm_loss(a1, cond) (§4.3) for advantage distillation"
            )
        self.cfg = cfg
        self.source = source
        self.predictor = predictor
        self.energy_fn = energy_fn
        self.policy = policy
        self.mock = bool(mock)
        self.metrics = metrics
        self.logger = logger or get_logger("jaguar.stage_e")

        # tta namespace (§3; defaults match INTERFACES.md)
        self.epsilon: float = float(_cfg_value(cfg, "tta.epsilon", 0.05))
        self.window_size: int = int(_cfg_value(cfg, "tta.window", 20))
        self.lora_rank: int = int(_cfg_value(cfg, "tta.lora_rank", 8))
        self.lora_alpha: float = float(_cfg_value(cfg, "tta.lora_alpha", 16))
        self.gamma: float = float(_cfg_value(cfg, "tta.gamma", 0.9))
        self.beta: float = float(_cfg_value(cfg, "tta.beta", 1.0))
        self.chunk_h: int = int(_cfg_value(cfg, "planner.h_exec", DEFAULT_CHUNK_H))

        # representation encoder selection (§4.5: predictor + body/action
        # encoders get adapters; the vision encoder stays frozen)
        self.encoders: Dict[str, Any] = _normalize_encoders(encoders)
        modules_cfg = _cfg_value(cfg, "representation.lora_modules", None)
        self.lora_module_names: tuple = (
            tuple(modules_cfg) if modules_cfg is not None else ("proprio", "action")
        )

        # collaborators (torch-tolerant constructors; update/loss are torch paths)
        self.gated_tta = GatedTTA(predictor, energy_fn, cfg)
        self.distiller = AdvantageDistillation(policy, cfg) if policy is not None else None
        self.safety = SafetyMonitor(cfg)

        # state / counters
        self._mock_window_old: deque = deque(maxlen=self.window_size)
        self._mock_window_new: deque = deque(maxlen=self.window_size)
        self._encoders_lora_done: bool = False
        self._lora_injected: List[str] = []
        self._lora_skipped: List[str] = []
        self.step_count: int = 0
        self.n_episodes_run: int = 0
        self.n_steps: int = 0
        self.n_tta_updates: int = 0
        self.n_tta_accepted: int = 0
        self.n_paused_skips: int = 0
        self.n_auto_resumes: int = 0
        self.n_distill_batches: int = 0
        self.n_distill_skipped: int = 0
        self.distill_losses: List[float] = []
        self.advantages: List[float] = []
        self._last_max_weight: Optional[float] = None
        self.last_record: Optional[Dict[str, Any]] = None

    # -- LoRA injection (Wave-1 fact: GatedTTA covers the predictor only) ----

    def _ensure_encoder_lora(self) -> None:
        """Inject LoRA adapters on the selected representation encoder modules.

        Called once, lazily, before the first torch-path TTA update.
        :class:`jaguar.tta.gated_tta.GatedTTA` auto-injects the predictor on
        its first :meth:`~jaguar.tta.gated_tta.GatedTTA.update`; the
        ``representation.*`` encoder modules must be injected here separately
        (§4.5: adapters on predictor + body/action encoders). Requires torch
        (lazy import inside :func:`inject_lora`); the mock mirror path never
        calls this.

        Raises:
            RuntimeError: If torch is absent but encoders were provided.
            ValueError: If a selected encoder holds no ``nn.Linear`` submodule.
        """
        if self._encoders_lora_done:
            return
        self._encoders_lora_done = True
        if not self.encoders:
            return
        for name, module in self.encoders.items():
            if name in self.lora_module_names:
                inject_lora(module, rank=self.lora_rank, alpha=self.lora_alpha)
                self._lora_injected.append(name)
            else:
                # Not selected (e.g. the frozen vision encoder, §4.5) — reported.
                self._lora_skipped.append(name)

    # -- per-transition processing -------------------------------------------

    def _mock_gate_step(self, transition: dict) -> Dict[str, Any]:
        """Torch-free mirror of the §5.5 gate on synthetic proxy energies.

        Mirrors :meth:`jaguar.tta.gated_tta.GatedTTA._should_accept`
        semantics (Wave-1 facts: :func:`energy_gate_accept` is the strict
        ``new < old − ε``; the decision uses the **window mean**): pushes the
        transition's ``energy_old``/``energy_new`` proxies into a sliding
        window of size ``tta.window`` and gates the means. The transition
        also joins the shared ``ReplayBuffer`` (current + past mixing).

        Args:
            transition: Synthetic transition carrying ``energy_old``/
                ``energy_new`` proxy floats.

        Returns:
            Decision dict ``{'accepted', 'old_energy', 'new_energy'}``
            (window-mean energies), same schema as ``GatedTTA.update``.

        Raises:
            KeyError: If the proxy energies are missing.
        """
        for key in ("energy_old", "energy_new"):
            if key not in transition:
                raise KeyError(
                    f"mock gate path requires '{key}' proxy energy on transitions "
                    "(SyntheticTransitionSource provides it)"
                )
        self._mock_window_old.append(float(transition["energy_old"]))
        self._mock_window_new.append(float(transition["energy_new"]))
        old_mean = float(np.mean(self._mock_window_old))
        new_mean = float(np.mean(self._mock_window_new))
        accepted = energy_gate_accept(new_mean, old_mean, self.epsilon)
        self.gated_tta.replay.add(transition)
        return {"accepted": bool(accepted), "old_energy": old_mean, "new_energy": new_mean}

    def _process_transition(self, transition: dict, episode_id: int, step_idx: int) -> Dict[str, Any]:
        """Run safety hooks + one gated TTA step for a single transition.

        Args:
            transition: Observed transition dict (§5.5 keys + extras).
            episode_id: Current episode identifier (logging).
            step_idx: Step index within the episode (logging).

        Returns:
            Per-step record dict (metrics-friendly): episode/step/margin/
            violation/paused/estop/adapted/reason/accepted/old_energy/
            new_energy.

        Raises:
            RuntimeError: If torch is absent on the torch path.
            TypeError: If the torch path has no usable predictor.
        """
        decision = self.safety.check(transition)
        record: Dict[str, Any] = {
            "episode": episode_id,
            "step_idx": step_idx,
            "margin": decision.margin,
            "margin_violation": decision.margin_violation,
            "paused": decision.paused,
            "estop": decision.estop,
            "safety_reason": decision.reason,
        }
        if decision.estop:
            self.logger.warning(
                "safety: e-stop event (episode %s step %d) — adapter %s",
                episode_id,
                step_idx,
                "called" if self.safety.estop_adapter is not None else "recorded (hardware TODO)",
            )
        if decision.paused:
            # §4.7 hook: pause adaptation — keep collecting/replaying, skip TTA.
            self.gated_tta.replay.add(transition)
            self.n_paused_skips += 1
            record.update(
                {"adapted": False, "accepted": None, "old_energy": None, "new_energy": None}
            )
            self.last_record = record
            return record

        self.n_tta_updates += 1
        if self.mock:
            result = self._mock_gate_step(transition)
        else:
            # Torch path: encoder LoRA first (GatedTTA covers predictor only),
            # then the gated update → {'accepted','old_energy','new_energy'}.
            self._ensure_encoder_lora()
            result = self.gated_tta.update(transition)
        if result["accepted"]:
            self.n_tta_accepted += 1
        record.update(
            {
                "adapted": True,
                "accepted": bool(result["accepted"]),
                "old_energy": float(result["old_energy"]),
                "new_energy": float(result["new_energy"]),
            }
        )
        self.last_record = record
        return record

    # -- episode / run --------------------------------------------------------

    def _run_episode(self, episode_id: int, n_steps: int) -> None:
        """Collect one episode, then chunk + distill it (§7 Stage E).

        Args:
            episode_id: Episode identifier.
            n_steps: Number of transitions to collect.
        """
        self.source.start_episode(episode_id)
        if self.safety.paused:
            # Auto-resume at episode start: a new scene resets the safety
            # envelope (documented policy; explicit resume() also available).
            self.safety.resume()
            self.n_auto_resumes += 1
            self.logger.info("safety: auto-resume adaptation at episode %s start", episode_id)

        steps: List[dict] = []
        for i in range(n_steps):
            transition = self.source.step()
            self.step_count += 1
            self.n_steps += 1
            record = self._process_transition(transition, episode_id, i)
            steps.append(transition)
            if self.metrics is not None:
                self.metrics.log(self.step_count, stage="e", **record)

        summary = self.source.episode_summary(episode_id)
        records = chunk_episode_transitions(steps, self.chunk_h, goal=summary.get("goal"))
        if not records:
            self.logger.warning(
                "episode %s: fewer than chunk_h=%d steps — no complete chunks to distill",
                episode_id,
                self.chunk_h,
            )
            return

        batch = build_distill_batch(
            records,
            task_success=summary.get("task_success"),
            human_correction=summary.get("human_correction"),
        )
        advantages = assemble_episode_advantages(
            records,
            self.gamma,
            summary.get("task_success"),
            summary.get("human_correction"),
        )
        weights = recap_weights(advantages, self.beta)
        self.advantages.extend(advantages.tolist())
        self._last_max_weight = float(weights.max())
        self.n_distill_batches += 1

        loss_value: Optional[float] = None
        if self.safety.paused:
            # §4.7 hook: adaptation paused → distillation paused too.
            self.n_distill_skipped += 1
            self.logger.info(
                "safety: adaptation paused — distillation skipped for episode %s", episode_id
            )
        elif self.distiller is not None and not self.mock:
            loss_value = float(self.distiller.loss(batch))
            self.distill_losses.append(loss_value)
        # mock path / no-policy: advantages + weights logged, no torch loss.

        if self.metrics is not None:
            self.metrics.log(
                self.step_count,
                stage="e",
                event="episode_end",
                episode=episode_id,
                n_chunks=len(records),
                mean_advantage=float(advantages.mean()),
                max_recap_weight=self._last_max_weight,
                distill_loss=loss_value,
                distill_skipped=self.safety.paused,
            )

    def run(self, n_episodes: Optional[int] = None, steps_per_episode: Optional[int] = None) -> dict:
        """Run the self-improvement loop over ``n_episodes`` episodes.

        Args:
            n_episodes: Episode count (default ``stage_e.n_episodes`` = 2).
            steps_per_episode: Transitions per episode (default
                ``stage_e.steps_per_episode`` = 16; must be a multiple of
                ``planner.h_exec`` for all steps to form complete chunks).

        Returns:
            Summary dict (counters, safety/tta/distill stats, LoRA injection
            report, replay buffer size) — see :meth:`summary`.

        Raises:
            ValueError: If episode/step counts are < 1.
        """
        n_episodes = int(
            n_episodes
            if n_episodes is not None
            else _cfg_value(self.cfg, "stage_e.n_episodes", DEFAULT_N_EPISODES)
        )
        steps = int(
            steps_per_episode
            if steps_per_episode is not None
            else _cfg_value(self.cfg, "stage_e.steps_per_episode", DEFAULT_STEPS_PER_EPISODE)
        )
        if n_episodes < 1 or steps < 1:
            raise ValueError(f"n_episodes/steps_per_episode must be >= 1, got {n_episodes}/{steps}")
        for ep in range(n_episodes):
            self._run_episode(ep, steps)
            self.n_episodes_run += 1
        return self.summary()

    def summary(self) -> dict:
        """Return the loop summary (counters + honest stats).

        Returns:
            Dict with ``stage``, ``mock``/``mock_label``, episode/step counts,
            ``tta``/``distill``/``safety``/``lora`` sub-dicts, replay buffer
            size and a ``losses`` block (§4.13 contract keys).
        """
        accept_rate = (
            self.n_tta_accepted / self.n_tta_updates if self.n_tta_updates else 0.0
        )
        mean_loss = float(np.mean(self.distill_losses)) if self.distill_losses else None
        return {
            "stage": "e",
            "mock": self.mock,
            "mock_label": MOCK_LABEL if self.mock else None,
            "episodes_run": self.n_episodes_run,
            "steps_total": self.n_steps,
            "transitions_collected": self.n_steps,
            "tta": {
                "n_updates": self.n_tta_updates,
                "n_accepted": self.n_tta_accepted,
                "accept_rate": accept_rate,
                "n_paused_skips": self.n_paused_skips,
            },
            "distill": {
                "n_batches": self.n_distill_batches,
                "n_losses": len(self.distill_losses),
                "mean_loss": mean_loss,
                "n_skipped_paused": self.n_distill_skipped,
                "mean_advantage": float(np.mean(self.advantages)) if self.advantages else None,
                "max_recap_weight": self._last_max_weight,
            },
            "safety": {
                "n_margin_violations": self.safety.n_violations,
                "n_estop_events": self.safety.n_estops,
                "pending_estop_events": len(self.safety.pending_estop_events),
                "pause_on_margin_violation": self.safety.pause_on_violation,
                "margin_threshold": self.safety.margin_threshold,
                "n_auto_resumes": self.n_auto_resumes,
            },
            "lora": {
                "encoder_modules_injected": list(self._lora_injected),
                "encoder_modules_skipped": list(self._lora_skipped),
                "lora_rank": self.lora_rank,
                "lora_alpha": self.lora_alpha,
                "predictor_note": (
                    "GatedTTA auto-injects predictor LoRA on first update "
                    "(torch path); encoders injected separately by this loop (§4.5)"
                ),
            },
            "replay_buffer_size": len(self.gated_tta.replay),
            "losses": {
                "distill_loss_mean": mean_loss,
                "tta_accept_rate": accept_rate,
            },
        }


# ---------------------------------------------------------------------------
# Stage entry point (§4.13 contract: stage_X_run(cfg, mock=False, **overrides))
# ---------------------------------------------------------------------------


def _save_state(cfg: Any, summary: dict, seed: int, output_dir: Path):
    """Persist the Stage E state bundle (torch checkpoint or JSON fallback).

    Torch available → :func:`jaguar.utils.save_checkpoint` (``.pt``);
    torch-free (local smoke) → a JSON bundle with the same
    ``{"state": ..., "metadata": ...}`` shape (``.json``). The choice is
    reported honestly in the summary (``checkpoint_format``).

    Args:
        cfg: Config-like object (snapshot keys recorded).
        summary: Loop summary (scalar counters recorded).
        seed: Seed used for the run.
        output_dir: Stage output directory (``training.output_dir/stage_e``).

    Returns:
        ``(path, format)`` — written file path and ``"torch"``/``"json"``.
    """
    state = {
        "mock": bool(summary.get("mock")),
        "mock_label": summary.get("mock_label"),
        "counters": {
            k: v
            for k, v in summary.items()
            if isinstance(v, (int, float, bool, str, type(None)))
        },
        "tta_config": {
            "epsilon": float(_cfg_value(cfg, "tta.epsilon", 0.05)),
            "window": int(_cfg_value(cfg, "tta.window", 20)),
            "lora_rank": int(_cfg_value(cfg, "tta.lora_rank", 8)),
            "lora_alpha": float(_cfg_value(cfg, "tta.lora_alpha", 16)),
            "gamma": float(_cfg_value(cfg, "tta.gamma", 0.9)),
            "beta": float(_cfg_value(cfg, "tta.beta", 1.0)),
        },
        "safety_config": {
            "pause_on_margin_violation": bool(
                _cfg_value(cfg, "safety.pause_on_margin_violation", True)
            ),
            "margin_threshold": float(_cfg_value(cfg, "planner.tau_m", DEFAULT_MARGIN_THRESHOLD)),
            "estop_integration": _cfg_value(cfg, "safety.estop_integration", None),
        },
        "seed": int(seed),
    }
    metadata = {
        "stage": "e",
        "plan_item": "P6.7",
        "proposal": "§7 Stage E, §4.5–§4.7, §5.5–§5.6",
        "mock_label": summary.get("mock_label"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        import torch  # noqa: F401 — availability probe (lazy, §0.3)

        have_torch = True
    except ImportError:
        have_torch = False
    if have_torch:
        path = output_dir / "stage_e_latest.pt"
        save_checkpoint(path, state, metadata)
        return path, "torch"
    path = output_dir / "stage_e_latest.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"state": state, "metadata": metadata}, fh, indent=2, default=_json_fallback)
    return path, "json"


def stage_e_run(cfg: Any, mock: bool = False, **overrides: Any) -> dict:
    """Run JAGUAR Stage E — real-robot self-improvement (P6.7, §7 Stage E).

    Contract (§4.13): ``stage_e_run(cfg, mock=False, **overrides) -> dict``
    returning losses, the checkpoint path and the MetricsLogger path.

    Mode resolution: ``mock=True`` **or** ``data.synthetic=true`` **or**
    ``representation.mock=true`` selects the torch-free synthetic smoke
    (synthetic transitions labeled MOCK, mirror gate, replay mixing,
    safety hooks, advantage assembly). Otherwise the run **fails fast** with
    a clear hardware-side TODO error — physical execution lives in
    server/hardware (transition source + e-stop adapter wiring); use the
    :class:`StageESelfImprove` class directly on the server with real
    modules.

    Args:
        cfg: Config-like object (``Config`` or nested dict).
        mock: Force the synthetic smoke path.
        **overrides: Dotted config key overrides applied before the run
            (e.g. ``training.output_dir=...``).

    Returns:
        Summary dict: ``status``/``mock``/``mock_label``, collected counts,
        ``tta``/``distill``/``safety``/``lora`` stats, ``losses``,
        ``metrics_path``, ``checkpoint``, ``checkpoint_format``,
        ``replay_buffer_size``.

    Raises:
        NotImplementedError: If ``mock`` resolves False (hardware-side TODO).
    """
    cfg = _apply_overrides(cfg, overrides)
    mock = bool(mock) or bool(_cfg_value(cfg, "data.synthetic", False)) or bool(
        _cfg_value(cfg, "representation.mock", False)
    )
    if not mock:
        # Fail fast, before any side effect: real-robot execution is not
        # implemented in this repo by design (configs/stage_e.yaml).
        raise NotImplementedError(_REAL_HARDWARE_MSG)

    seed = int(_cfg_value(cfg, "training.seed", _cfg_value(cfg, "seed", 0)) or 0)
    set_seed(seed)
    output_dir = Path(_cfg_value(cfg, "training.output_dir", "outputs")) / "stage_e"
    metrics = MetricsLogger(output_dir / "metrics.jsonl")

    source = SyntheticTransitionSource(seed=seed)
    engine = StageESelfImprove(cfg=cfg, source=source, mock=True, metrics=metrics)
    summary = engine.run()

    metrics.log(
        engine.step_count,
        stage="e",
        event="summary",
        transitions_collected=summary["transitions_collected"],
        tta_updates=summary["tta"]["n_updates"],
        tta_accepted=summary["tta"]["n_accepted"],
        margin_violations=summary["safety"]["n_margin_violations"],
        estop_events=summary["safety"]["n_estop_events"],
        distill_batches=summary["distill"]["n_batches"],
        mean_advantage=summary["distill"]["mean_advantage"],
    )
    checkpoint_path, checkpoint_format = _save_state(cfg, summary, seed, output_dir)

    summary["status"] = "mock_smoke"
    summary["mock_label"] = MOCK_LABEL
    summary["metrics_path"] = str(output_dir / "metrics.jsonl")
    summary["checkpoint"] = str(checkpoint_path)
    summary["checkpoint_format"] = checkpoint_format
    return summary