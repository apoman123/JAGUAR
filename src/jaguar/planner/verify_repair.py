"""Verify–Repair loop and latent progress monitor (J2) — proposal §4.8, §5.7, N7.

The :class:`VerifyRepairLoop` closes the world-model ↔ goal-generator loop
(§4.8 novelty, N1): ``J`` latent goals are sampled from the LGF (§4.4), each
candidate is screened by a J1-predictor reachability check scored with the
spatial energy (§5.7 ``r^(j) = E(â_sub(g^(j)); z_t, g^(j), m_t)``),
failures trigger stochastic LGF regeneration with the per-region residual
fed back into the condition (§5.7 repair condition ``c' = c ∪ {ρ_r}``,
≤ ``max_repairs`` rounds), and persistent failure walks the fallback chain
retrieval → pixel → J2 goal change (§4.8 兜底鏈). ``repair_count`` is a
**required** output: it feeds the LGD-3 penalty term (§7.1
``penalty_repair_count``).

The :class:`LatentProgressMonitor` implements N7 (§4.8 / §5.7): pixel-free
sub-task progress tracking from the energy history — monotonicity plus a
stall flag whose rise triggers repair / goal change upstream (§4.4).

Verification criterion (honesty note): the reachability check is an
**energy-based proxy** — the predictor is rolled out from ``z_t`` under a
neutral sub-policy proxy and every candidate goal is scored with the
positional energy call (§5.1); goals with ``score <= tau_verify`` pass.
The *exact* criterion (which sub-policy ``â_sub(g)`` is proposed per goal,
threshold calibration, residual extraction quality) is pending Stage V
calibration and is marked 【目標】 (target placeholder, §2 / §8.14). Do not
report it as a validated criterion.

Torch-free discipline (INTERFACES §0.3, §5.2): **no module-level ``torch``
import**; models are duck-typed callables (numpy in / numpy out); torch
tensors are converted via ``hasattr(x, "detach")`` without importing torch.
``energy_fn`` is called positionally per §5.1.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

__all__ = ["VerifyRepairLoop", "LatentProgressMonitor"]

logger = logging.getLogger(__name__)


def _to_numpy(x: Any) -> np.ndarray:
    """Convert a torch-like tensor to numpy **without importing torch**.

    Args:
        x: Tensor-like (has ``detach``) or array-like object.

    Returns:
        ``np.ndarray`` of the input data.
    """
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _cfg_get(cfg: Any, key: str, default: Any) -> Any:
    """Read a dotted config key from Config-like objects or plain dicts.

    Supports Config-style dotted ``get`` (``jaguar.config.Config``), a flat
    dict carrying the literal dotted key, and a nested dict
    ``{"<namespace>": {"<key>": ...}}``.

    Args:
        cfg: Config object / nested dict / flat dotted dict / ``None``.
        key: Dotted key, e.g. ``"verify_repair.max_repairs"``.
        default: Value returned when the key is absent everywhere.

    Returns:
        Resolved value or ``default``.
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


class VerifyRepairLoop:
    """Generate–Verify–Repair loop over LGF goal samples (§4.8, §5.7).

    Per :meth:`run`:

    1. **Generate**: ``lgf.sample_goals(z_t, subtask_emb, env, J=J, steps=)``
       draws ``J`` candidate latent goals ``(J, P, d)`` (§4.4 LGF contract).
    2. **Verify** (energy-based reachability proxy, 【目標】 pending Stage V
       calibration): roll the predictor from ``z_t`` under a neutral
       sub-policy proxy, score every candidate with the positional energy
       call (§5.1 / §5.7 ``r^(j)``), and keep the goals with
       ``score <= tau_verify`` (screening, §4.8 篩選).
    3. **Repair**: if *no* candidate passes, regenerate stochastically from
       the LGF up to ``max_repairs`` times, feeding the best candidate's
       per-region residual ``ρ_r`` back through the condition (§5.7). Each
       regeneration increments ``repair_count`` (LGD-3 penalty signal, §7.1).
    4. **Fallback chain** (§4.8): after ``max_repairs`` failed regenerations,
       try ``retrieval_fallback(z_t, subtask_emb)`` — episodic-memory nearest
       neighbour, *guaranteed reachable by construction* (achieved states),
       hence accepted without re-verification — then ``pixel_fallback``
       (generated imagery **must** re-pass verification, §4.8 必過驗證迴路).
       If everything fails, ``escalate_to_j2=True`` and the caller requests
       a J2 goal change (§4.4 升速後連續失敗 → 向 J2 要求換 goal).

    Duck-typed collaborators (INTERFACES §5.2): ``lgf.sample_goals(z_t,
    subtask_emb, env, J=, steps=) -> (B, J, P, d)``; ``predictor.rollout(z0,
    actions, steps=) -> (B, M, S, P, d)``; ``energy_fn`` positional per §5.1;
    fallbacks ``f(z_t, subtask_emb) -> (P, d) | None``.

    Example:
        >>> import numpy as np
        >>> # MOCK — pipeline check only, not research results
        >>> _ = np.zeros((1, 2, 3))  # illustrative shapes only
    """

    def __init__(
        self,
        lgf: Callable[..., Any],
        predictor: Callable[..., Any],
        energy_fn: Callable[..., Any],
        grounding_head: Optional[Callable[..., Any]] = None,
        retrieval_fallback: Optional[Callable[[np.ndarray, np.ndarray], Any]] = None,
        pixel_fallback: Optional[Callable[[np.ndarray, np.ndarray], Any]] = None,
        max_repairs: int = 2,
        cfg: Optional[dict] = None,
    ) -> None:
        """Store collaborators and resolve config (defaults per §3 / §2).

        Args:
            lgf: Latent Goal Flow proxy (§4.4) exposing ``sample_goals``.
            predictor: World-model proxy (§4.1) exposing ``rollout``.
            energy_fn: Energy model, positional call per §5.1 (§4.2).
            grounding_head: Optional grounding proxy (§4.6) exposing
                ``forward(noun_embs, patch_tokens) -> (B, n, P)``. Reserved
                for J2-side region-weight derivation; :meth:`run` takes
                ``region_weights`` directly per the §4.9 contract.
            retrieval_fallback: Episodic-memory retrieval
                ``f(z_t, subtask_emb) -> (P, d) | None`` (§4.8 兜底 1,
                guaranteed reachable).
            pixel_fallback: Pixel-generation fallback
                ``f(z_t, subtask_emb) -> (P, d) | None`` (§4.8 兜底 2); its
                output must re-pass verification (必過驗證迴路).
            max_repairs: Maximum stochastic LGF regenerations before the
                fallback chain (§4.8; default 2, §3 ``verify_repair``).
            cfg: Optional config (Config-like / nested dict) for keys
                ``verify_repair.max_repairs``, ``verify_repair.tau_verify``
                (【目標】 placeholder), ``lgf.steps``,
                ``predictor.horizon``, ``planner.action_dim``.

        Raises:
            ValueError: On ``max_repairs < 0`` or negative ``tau_verify``.
        """
        if max_repairs < 0:
            raise ValueError(f"max_repairs must be >= 0, got {max_repairs}")
        self.lgf = lgf
        self.predictor = predictor
        self.energy_fn = energy_fn
        self.grounding_head = grounding_head
        self.retrieval_fallback = retrieval_fallback
        self.pixel_fallback = pixel_fallback
        #: Whether the LGF's ``sample_goals`` accepts a residual kwarg — the
        #: §5.7 repair-condition feedback (``c' = c ∪ {ρ_r}``) is passed only
        #: when the collaborator's signature allows it (duck-typed probe via
        #: ``inspect``; the stock §4.4 signature does not).
        self._lgf_takes_residual: bool = self._probe_residual_param(lgf)

        cfg_max = _cfg_get(cfg, "verify_repair.max_repairs", None)
        self.max_repairs: int = int(cfg_max) if cfg_max is not None else int(max_repairs)
        tau = _cfg_get(cfg, "verify_repair.tau_verify", None)
        #: Reachability threshold — [目標] placeholder pending Stage V
        #: calibration (§8.14); default 1.0 mirrors the §2 energy threshold.
        self.tau_verify: float = float(tau) if tau is not None else 1.0
        if self.tau_verify < 0.0:
            raise ValueError(f"tau_verify must be >= 0, got {self.tau_verify}")
        #: LGF flow-integration steps for goal sampling (§3 ``lgf.steps``).
        self.lgf_steps: int = int(_cfg_get(cfg, "lgf.steps", 8))
        #: Predictor rollout horizon for verification (§2 ``K_HORIZON``).
        self.horizon: int = int(_cfg_get(cfg, "predictor.horizon", 8))
        #: Action dimension for the neutral sub-policy proxy (§2 ACTION_DIM;
        #: optional ``planner.action_dim`` cfg override).
        self.action_dim: int = int(_cfg_get(cfg, "planner.action_dim", 78))

    # -- public API ----------------------------------------------------------

    def run(
        self,
        z_t: np.ndarray,
        subtask_emb: np.ndarray,
        env: np.ndarray,
        J: int = 8,
        region_weights: Optional[np.ndarray] = None,
        feasibility: Optional[np.ndarray] = None,
        balance: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Run one Verify–Repair cycle for the current sub-task (§4.8).

        Single-sample convention (§2): ``z_t`` is ``(P, d)``, ``subtask_emb``
        is ``(S,)``, ``env`` is ``(E,)``; ``region_weights`` is ``(R, P)``
        (``None`` -> uniform single region), ``feasibility`` is ``(3,)`` and
        ``balance`` is ``(1,)`` (both optional; ``None`` skips the
        corresponding energy term, §4.2).

        Args:
            z_t: Current latent ``(P, d)``.
            subtask_emb: Sub-task text embedding ``(S,)`` (§2 cond keys).
            env: J0 envelope summary ``(E,)`` (LGF condition, §4.8).
            J: Number of LGF goal samples (§2 ``J_GOALS`` default 8).
            region_weights: Grounding region weights ``(R, P)`` or ``None``.
            feasibility: J0 feasibility vector ``(3,)`` or ``None``.
            balance: Balance term ``(1,)`` or ``None``.

        Returns:
            Dict with the §4.9 contract keys:

            * ``"goals"``: accepted goal latents ``(J', P, d)`` — the
              screened-in candidates (``score <= tau_verify``), a single
              fallback goal, or ``(0, P, d)`` when ``escalate_to_j2``.
            * ``"repair_count"``: int — number of LGF regenerations used
              (**required**; LGD-3 penalty signal, §7.1).
            * ``"fallbacks_used"``: list of str — fallback names invoked in
              the chain that *produced* a goal candidate, in order
              (``"retrieval"`` / ``"pixel"``), regardless of whether the
              candidate was ultimately accepted; empty when verification
              succeeded directly.
            * ``"escalate_to_j2"``: bool — ``True`` when generation, all
              repairs and the whole fallback chain failed; the caller should
              request a J2 goal change (§4.4 / §4.8).

            Plus a ``"diagnostics"`` key (additive, not part of the hard
            contract): ``tau_verify``, ``max_repairs``, ``J``, per-round
            ``score_history``, the residual vector, and ``n_accepted``.

        Raises:
            ValueError: On shape mismatches, ``J < 1``, or non-finite model
                outputs.
        """
        z_t = np.asarray(_to_numpy(z_t), dtype=float)
        subtask_emb = np.asarray(_to_numpy(subtask_emb), dtype=float).reshape(-1)
        env = np.asarray(_to_numpy(env), dtype=float).reshape(-1)
        if z_t.ndim != 2:
            raise ValueError(f"z_t must be (P, d), got shape {z_t.shape}")
        P, d = z_t.shape
        if J < 1:
            raise ValueError(f"J must be >= 1, got {J}")

        rw = self._resolve_region_weights(region_weights, P)
        feas_arr = (
            None if feasibility is None
            else np.asarray(_to_numpy(feasibility), dtype=float).reshape(-1)
        )
        bal_arr = (
            None if balance is None
            else np.asarray(_to_numpy(balance), dtype=float).reshape(-1)
        )

        fallbacks_used: List[str] = []
        repair_count = 0
        escalate = False
        accepted: Optional[np.ndarray] = None
        score_history: List[float] = []
        residual: Optional[np.ndarray] = None

        # -- 1. generate + 2. verify (screen) --------------------------------
        cond = self._build_cond(z_t, subtask_emb, env, residual)
        goals = self._sample_goals(cond, J)
        scores = self._score_all(goals, z_t, rw, feas_arr, bal_arr)
        score_history.append(float(scores.min()))
        passed = scores <= self.tau_verify

        if passed.any():
            accepted = goals[passed]  # (J', P, d), J' >= 1
        else:
            # -- 3. repair: stochastic LGF regeneration with ρ_r feedback ----
            best_idx = int(np.argmin(scores))
            residual = self._residual(goals[best_idx], z_t, rw)
            while accepted is None and repair_count < self.max_repairs:
                repair_count += 1
                logger.info(
                    "Verify–Repair regeneration %d/%d (best score=%.4f > tau=%.4f)",
                    repair_count, self.max_repairs, scores.min(), self.tau_verify,
                )
                cond = self._build_cond(z_t, subtask_emb, env, residual)
                goals = self._sample_goals(cond, J)
                scores = self._score_all(goals, z_t, rw, feas_arr, bal_arr)
                score_history.append(float(scores.min()))
                passed = scores <= self.tau_verify
                if passed.any():
                    accepted = goals[passed]
                else:
                    best_idx = int(np.argmin(scores))
                    residual = self._residual(goals[best_idx], z_t, rw)

        # -- 4. fallback chain: retrieval -> pixel -> J2 (§4.8) ---------------
        if accepted is None:
            # Retrieval = achieved-state nearest neighbour: reachable by
            # construction (§4.8 兜底 1), accepted without re-verification.
            goal = self._invoke_fallback(self.retrieval_fallback, z_t, subtask_emb)
            if goal is not None:
                fallbacks_used.append("retrieval")
                accepted = goal[None]
            else:
                # Pixel generation: novel-scene downgrade; MUST pass the
                # verification loop (§4.8 兜底 2, 必過驗證迴路). The name is
                # recorded whenever the fallback produces a candidate (even
                # if verification then rejects it), so the chain is
                # observable in diagnostics.
                goal = self._invoke_fallback(self.pixel_fallback, z_t, subtask_emb)
                if goal is not None:
                    fallbacks_used.append("pixel")
                    score = float(self._score_all(goal[None], z_t, rw, feas_arr, bal_arr)[0])
                    if score <= self.tau_verify:
                        accepted = goal[None]
                    else:
                        logger.info(
                            "pixel fallback goal failed verification (score=%.4f > tau=%.4f)",
                            score, self.tau_verify,
                        )

        if accepted is None:
            escalate = True
            accepted = np.empty((0, P, d), dtype=float)
            logger.warning(
                "Verify–Repair exhausted (repairs=%d); escalating to J2 goal change",
                repair_count,
            )

        return {
            "goals": np.asarray(accepted, dtype=float),
            "repair_count": int(repair_count),
            "fallbacks_used": fallbacks_used,
            "escalate_to_j2": bool(escalate),
            "diagnostics": {
                "tau_verify": self.tau_verify,
                "max_repairs": self.max_repairs,
                "J": int(J),
                "score_history": score_history,
                "residual": None if residual is None else np.asarray(residual),
                "n_accepted": int(np.asarray(accepted).shape[0]),
            },
        }

    # -- internals ----------------------------------------------------------

    @staticmethod
    def _probe_residual_param(lgf: Any) -> bool:
        """Check whether ``lgf.sample_goals`` accepts a ``residual`` argument.

        Duck-typed signature probe (stdlib ``inspect``, no torch): the §5.7
        residual feedback is only passed to LGF collaborators whose
        ``sample_goals`` declares a ``residual`` parameter or ``**kwargs``.

        Args:
            lgf: LGF-like object.

        Returns:
            ``True`` when a residual kwarg can be passed, else ``False``.
        """
        import inspect

        sample = getattr(lgf, "sample_goals", None)
        if sample is None:
            return False
        try:
            params = inspect.signature(sample).parameters
        except (TypeError, ValueError):  # pragma: no cover — builtins/C calls
            return False
        if "residual" in params:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    def _build_cond(
        self,
        z_t: np.ndarray,
        subtask_emb: np.ndarray,
        env: np.ndarray,
        residual: Optional[np.ndarray],
    ) -> Dict[str, Any]:
        """Assemble the LGF condition dict (§2 keys + §5.7 residual feedback).

        The §4.4 ``sample_goals`` signature carries only ``(z_t,
        subtask_emb, env)``; when a residual ``ρ_r`` is available it is
        attached here as ``"residual"`` and forwarded as a kwarg **only** to
        LGF collaborators whose signature declares it (duck-typed probe in
        ``__init__``), implementing §5.7 repair-conditioned regeneration
        ``c' = c ∪ {ρ_r}``. Stock LGFs never see the key.

        Args:
            z_t: Current latent ``(P, d)``.
            subtask_emb: Sub-task embedding ``(S,)``.
            env: Envelope summary ``(E,)``.
            residual: Per-region residual ``(R,)`` or ``None``.

        Returns:
            Cond dict with batch dim 1 (§2 convention).
        """
        cond: Dict[str, Any] = {
            "z_t": z_t[None],
            "subtask_emb": subtask_emb[None],
            "env": env[None],
        }
        if residual is not None:
            cond["residual"] = np.asarray(residual, dtype=float).reshape(1, -1)
        return cond

    def _sample_goals(self, cond: Dict[str, Any], J: int) -> np.ndarray:
        """Draw ``J`` goal samples from the LGF (§4.4 ``sample_goals``).

        Args:
            cond: LGF condition dict (§2 keys, batch dim 1).
            J: Number of samples.

        Returns:
            ``(J, P, d)`` float64 goals.

        Raises:
            ValueError: On unexpected rank or a J mismatch.
        """
        sample_kwargs: Dict[str, Any] = {}
        if self._lgf_takes_residual and "residual" in cond:
            sample_kwargs["residual"] = cond["residual"]
        raw = _to_numpy(
            self.lgf.sample_goals(
                cond["z_t"],
                cond["subtask_emb"],
                cond["env"],
                J=J,
                steps=self.lgf_steps,
                **sample_kwargs,
            )
        )
        goals = np.asarray(raw, dtype=float)
        if goals.ndim == 4:
            if goals.shape[0] != 1:
                raise ValueError(
                    "lgf.sample_goals batch dim must be 1 (single-sample "
                    f"convention, §2), got B={goals.shape[0]}"
                )
            goals = goals[0]  # (1, J, P, d) -> (J, P, d)
        if goals.ndim != 3:
            raise ValueError(
                f"lgf.sample_goals must return (B, J, P, d), got rank {goals.ndim}"
            )
        if goals.shape[0] != J:
            raise ValueError(f"lgf returned {goals.shape[0]} goals, expected J={J}")
        return goals

    @staticmethod
    def _resolve_region_weights(region_weights: Optional[np.ndarray], P: int) -> np.ndarray:
        """Normalise region weights to ``(R, P)`` (§2 region convention).

        Args:
            region_weights: ``(R, P)`` array or ``None``.
            P: Number of patches.

        Returns:
            ``(R, P)`` float64 weights; ``None`` -> uniform single region
            ``ones((1, P))`` (global masking, Prop-0 style, §4.2).

        Raises:
            ValueError: On a shape mismatch.
        """
        if region_weights is None:
            return np.ones((1, P), dtype=float)
        rw = np.asarray(_to_numpy(region_weights), dtype=float)
        if rw.ndim != 2 or rw.shape[1] != P:
            raise ValueError(f"region_weights must be (R, {P}), got shape {rw.shape}")
        return rw

    def _sub_policy_proxy(self, S: int) -> np.ndarray:
        """Neutral sub-policy action chunk for the verification rollout.

        §5.7 rolls out under a *proposed* sub-policy ``â_sub(g^(j))``; the
        proposal mechanism is pending Stage V calibration (【目標】), so a
        zero-action chunk ``(1, S, action_dim)`` stands in — verification
        then reduces to "does the unactuated consequence already sit near
        the goal region", a conservative reachability proxy.

        Args:
            S: Rollout step count.

        Returns:
            ``(1, S, action_dim)`` zero chunk (action_dim per §2, default 78).
        """
        return np.zeros((1, S, self.action_dim), dtype=float)

    def _score_all(
        self,
        goals: np.ndarray,
        z_t: np.ndarray,
        rw: np.ndarray,
        feas: Optional[np.ndarray],
        bal: Optional[np.ndarray],
    ) -> np.ndarray:
        """Score every candidate goal with the positional energy (§5.1/§5.7).

        One batched predictor rollout from ``z_t`` under the neutral
        sub-policy proxy; the head/step-averaged consequence ``(J, P, d)``
        is scored against each goal via ``energy_fn(pred_z, goal,
        region_weights, ensemble_var, feasibility, balance)`` — positional
        per §5.1. ``ensemble_var`` is passed as ``None`` (the proxy carries
        no risk term; §4.2 skips it).

        Args:
            goals: ``(J, P, d)`` candidate goals.
            z_t: Current latent ``(P, d)``.
            rw: Region weights ``(R, P)``.
            feas: Feasibility ``(F,)`` or ``None``.
            bal: Balance ``(1,)`` or ``None``.

        Returns:
            ``(J,)`` float64 scores (lower = more reachable).

        Raises:
            ValueError: On unexpected rollout rank or non-finite scores.
        """
        J = goals.shape[0]
        S = max(1, self.horizon)
        acts = np.repeat(self._sub_policy_proxy(S), J, axis=0)  # (J, S, D)
        z0 = np.repeat(z_t[None], J, axis=0)  # (J, P, d)

        pred = np.asarray(
            _to_numpy(self.predictor.rollout(z0, acts, steps=S)), dtype=float
        )
        if pred.ndim != 5:
            raise ValueError(
                f"predictor.rollout must return (B, M, S, P, d), got rank {pred.ndim}"
            )
        pred_z = pred.mean(axis=(1, 2))  # (J, P, d) mean-field consequence
        rw_b = np.repeat(rw[None], J, axis=0)  # (J, R, P)
        feas_b = None if feas is None else np.repeat(feas[None], J, axis=0)
        bal_b = None if bal is None else np.repeat(bal.reshape(1, 1), J, axis=0)

        scores = np.asarray(
            _to_numpy(self.energy_fn(pred_z, goals, rw_b, None, feas_b, bal_b)),
            dtype=float,
        ).reshape(-1)
        if scores.shape[0] != J:
            raise ValueError(f"energy_fn returned {scores.shape[0]} scores for J={J}")
        if not np.all(np.isfinite(scores)):
            raise ValueError("verification produced non-finite energies")
        return scores

    @staticmethod
    def _residual(goal: np.ndarray, z_t: np.ndarray, rw: np.ndarray) -> np.ndarray:
        """Per-region residual ρ_r: region-weighted mean distance (§5.7).

        The residual signals "which region's distance is not shrinking"
        (per-patch L2 over ``d``, §2 distance convention, weighted by the
        region mask and averaged over patches within each region).

        Args:
            goal: Candidate goal ``(P, d)``.
            z_t: Current latent ``(P, d)``.
            rw: Region weights ``(R, P)``.

        Returns:
            ``(R,)`` float64 residual per region.
        """
        dist = np.linalg.norm(goal - z_t, axis=-1)  # (P,)
        denom = np.maximum(rw.sum(axis=1), 1e-12)  # (R,)
        return (rw * dist[None, :]).sum(axis=1) / denom

    @staticmethod
    def _invoke_fallback(
        fallback: Optional[Callable[[np.ndarray, np.ndarray], Any]],
        z_t: np.ndarray,
        subtask_emb: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Call one fallback and normalise its output (§4.8 chain).

        Args:
            fallback: ``f(z_t, subtask_emb) -> (P, d) | None`` or ``None``.
            z_t: Current latent ``(P, d)``.
            subtask_emb: Sub-task embedding ``(S,)``.

        Returns:
            ``(P, d)`` goal, or ``None`` when the fallback is absent or
            returns ``None``.

        Raises:
            ValueError: If the fallback returns a wrongly shaped array.
        """
        if fallback is None:
            return None
        raw = fallback(z_t, subtask_emb)
        if raw is None:
            return None
        goal = np.asarray(_to_numpy(raw), dtype=float)
        if goal.ndim != 2 or goal.shape[0] != z_t.shape[0]:
            raise ValueError(
                f"fallback must return (P={z_t.shape[0]}, d), got shape {goal.shape}"
            )
        return goal


class LatentProgressMonitor:
    """Pixel-free sub-task progress monitoring — novelty N7 (§4.8, §5.7).

    Sub-task switching must not rely on pixel discrimination: progress is
    tracked from the **latent energy history** only (millisecond-level, no
    vision-model overhead — §4.8). Two signals are produced from an energy
    history ``(T,)``:

    * **monotonicity**: fraction of consecutive steps where energy
      *decreased* (1.0 = perfectly monotone descent);
    * **stall**: ``True`` when the energy inside the recent window is *not
      decreasing* — the second half of the window does not fall below its
      first half by more than ``stall_rise`` (a flat plateau, where progress
      has stopped, or a genuine rise both count; §4.9 不降反升). The flag
      triggers repair / goal change upstream (§4.4).

    Window/threshold defaults are [目標] placeholders pending pilot
    calibration. The monitor is stateless (a pure function of the history),
    so callers control the sampling cadence.
    """

    def __init__(
        self,
        window: int = 8,
        stall_rise: float = 0.0,
        cfg: Optional[dict] = None,
    ) -> None:
        """Configure the stall detector (defaults are [目標] placeholders).

        Args:
            window: Recent-window length ``W`` for the stall check (steps);
                effective window is ``min(window, T)``.
            stall_rise: Minimum *decrease* (energy units) the recent window
                must show to avoid a stall flag; ``0.0`` means any window
                that is not net-decreasing stalls (flat plateau or rise).
                [目標] — calibrate in pilot.
            cfg: Optional config; reads ``verify_repair.progress_window``
                and ``verify_repair.progress_stall_rise`` when present.

        Raises:
            ValueError: On ``window < 2``.
        """
        self.window: int = int(_cfg_get(cfg, "verify_repair.progress_window", window))
        if self.window < 2:
            raise ValueError(f"window must be >= 2, got {self.window}")
        self.stall_rise: float = float(
            _cfg_get(cfg, "verify_repair.progress_stall_rise", stall_rise)
        )

    def progress(self, energy_history: np.ndarray) -> Tuple[float, bool]:
        """Summarise progress from an energy history (§5.7 / N7).

        Monotonicity is the fraction of consecutive differences that are
        strictly negative ("fraction of decreasing steps").

        Stall rule: with ``W = min(window, T)`` and window ``w =
        energy_history[-W:]``, the trend is ``mean(w[W//2:]) - mean(w[:W//2])``
        (second half vs first half). A stall is flagged when the trend is
        ``>= -stall_rise`` — i.e. the recent window is flat (progress
        stopped) or rising (不降反升, §4.9); a window falling by more than
        ``stall_rise`` does not stall.

        Args:
            energy_history: Energy values ``(T,)``; ``T >= 1`` (a single
                point yields monotonicity 1.0 and no stall by definition).

        Returns:
            Tuple ``(monotonicity, stall)`` with ``monotonicity`` in
            ``[0, 1]`` and ``stall`` a bool.

        Raises:
            ValueError: On an empty history or non-finite values.
        """
        hist = np.asarray(_to_numpy(energy_history), dtype=float).reshape(-1)
        if hist.shape[0] == 0:
            raise ValueError("energy_history must contain at least 1 value")
        if not np.all(np.isfinite(hist)):
            raise ValueError("energy_history contains non-finite values")

        T = hist.shape[0]
        if T < 2:
            return 1.0, False

        diffs = np.diff(hist)
        monotonicity = float(np.mean(diffs < 0.0))

        # Recent window: the last min(window, T) steps (T >= 2 is guaranteed
        # by the early return above, so W >= 2 and both halves are non-empty).
        W = min(self.window, T)
        w = hist[-W:]
        half = W // 2
        # Trend = late-half mean minus early-half mean of the recent window.
        trend = float(w[half:].mean() - w[:half].mean())
        # Stall = the recent window is *not decreasing*: with the default
        # ``stall_rise = 0.0`` a flat plateau (trend == 0, progress stopped)
        # or a genuine rise (不降反升, §4.9) both flag; a window falling by
        # more than ``stall_rise`` counts as healthy progress.
        stall = bool(trend >= -self.stall_rise)
        if stall:
            logger.debug(
                "latent progress stall: window trend=%.4f (W=%d, stall_rise=%.4f)",
                trend, W, self.stall_rise,
            )
        return monotonicity, stall