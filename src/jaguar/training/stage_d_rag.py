"""Stage D phase 2 — RAG training loop (proposal §7.2; plan P6.6; INTERFACES §4.13).

Reference-Anchored Goal Flow (RAG) training for the LatentGoalFlow (LGF):

- **RAG-1** reference-supervised flow matching (§7.2): target ``g¹ = z*_i``
  sampled from the same sub-task reference set (multi-reference sampling —
  different episodes of one sub-task type are legitimate variants; flow
  matching models the distributed target instead of collapsing it).
  Loss = :meth:`jaguar.modeling.modeling_lgf.LatentGoalFlow.fm_loss`.
- **RAG-2** JEPA-native InfoNCE contrastive (§7.2): positives = same-sub-task
  references (natural positives, different episodes); negatives = same-episode
  other-sub-task references + cross-task references + off-manifold Gaussian
  noise (``rag.neg_off_manifold_frac``, default 0.25); temperature
  ``rag.info_nce_tau`` (default 0.1). Similarity uses the §2 latent-distance
  convention (per-patch L2 norm, mean over P): ``sim(g, z) = -dist(g, z)``.
- **RAG-3** predictor consistency (§7.2): a small latent-space inverse head
  ``q_ω(g, z_t) → â`` (:class:`InverseActionHead`, defined here — no other
  module owns it) plus the penalty ``‖P(z_t, q_ω(g, z_t)) − g‖`` with the J1
  predictor **frozen** (冻结; §7.2 allows 冻结或 LoRA — we freeze). Requires a
  Stage C predictor; **mock mode constructs :class:`ActionConditionedPredictor`
  directly** (Wave-2 stage C not landed yet). Weight
  ``rag.predictor_consistency_weight`` (default 0.3).
- **RAG-4** energy ranking + repair feedback (§7.2): LGF goal samples are
  scored with :mod:`jaguar.modeling.modeling_energy` (positional call per §5.1, uniform
  single region → Prop 0 global-L1 degeneracy until the grounding head is
  wired) and weighted by energy rank; goals repaired by the Verify–Repair
  loop get a higher weight next round
  (``rag.repair_feedback_weight``, default 1.5) via :class:`RepairFeedbackBuffer`
  (sampling-side boost) — closing the runtime loop into training.
- **RAG-5** latent-level adversarial realism (§7.2): conditional hinge
  discriminator (:mod:`jaguar.modeling.modeling_discriminator`) on context-matched pairs
  (real = same-sub-task reference under the same cond ``c``; generated = LGF
  goal sample). Capacity guard via the ``lgf_hidden`` kwarg.

**Warm-up schedule (预注册, §7.2)**: epochs ``< rag.warmup_epochs`` (default 10)
train pure RAG-1/RAG-2 (+RAG-3/4 when available); from ``rag.warmup_epochs``
on, ``rag.lambda_gan`` (default 0.1) · RAG-5 hinge is added. A pure GAN from
scratch collapses — the FM/contrastive warm start is the standard remedy.

**Collapse monitoring (塌縮監控, §7.2)** every ``rag.monitor_every`` (default 5)
epochs — and always on the final epoch:
(i) M6 reverse-NN coverage via :func:`jaguar.eval.svp_metrics.m6_diversity_coverage`;
(ii) D-score saturation detection (hinge dead zones: ``D(fake) ≥ 1`` ⇒ D fooled
⇒ generator hinge gradient dead; ``D(fake) ≤ −1`` ⇒ hinge satisfied);
(iii) R4 AUC trend via the canonical **numpy** :func:`jaguar.eval.svp_metrics.rank_auc`
(§2 convention — Wave-1 integration note: the numpy version is canonical for
monitoring on bank arrays, not the discriminator's torch ``rank_auc``).
R4 target ``stage_v.r4_max`` = 0.65 is a 【目標】 placeholder pending pilot
calibration — never reported as achieved.

torch discipline (INTERFACES §0.3): this module imports cleanly **without**
torch. All pure logic (warm-up schedule math, negative sampling structure,
InfoNCE numpy mirror, energy-rank weighting, repair feedback, collapse
monitoring, synthetic bank) is torch-free and locally testable; torch imports
for models/optimizers happen inside functions/classes.

BaseTrainer note: ``training/common.py`` (sibling H, plan P6.1) is being
written in parallel; it is probed via **lazy import** for availability
reporting only. This loop is intentionally self-contained (Adam + clipping)
until the BaseTrainer API is frozen — INTERFACES §4.13 describes its
capabilities, not signatures we may call.

Honesty (§0.5): mock runs are labeled ``MOCK — pipeline check only, not
research results``; sub-task embeddings are deterministic pseudo-embeddings
until the VLM text encoder is wired (TODO server); all thresholds are
config values / 【目標】 placeholders, never claims.
"""

from __future__ import annotations

import hashlib
import warnings
import zlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:  # torch is optional at import time (INTERFACES §0.3).
    import torch
except ModuleNotFoundError:  # pragma: no cover -- local torch-free box
    torch = None  # type: ignore[assignment]

from jaguar.config import Config
from jaguar.data.reference_bank import ReferenceBank, ReferenceRecord
from jaguar.eval.svp_metrics import (
    m6_diversity_coverage,
    paired_latent_distances,
    pairwise_latent_distances,
    rank_auc,
)

__all__ = [
    "MOCK_LABEL",
    "InverseActionHead",
    "RepairFeedbackBuffer",
    "RAGTrainer",
    "build_negative_pool",
    "collapse_monitor_report",
    "d_score_saturation",
    "energy_rank_weights",
    "goal_fingerprint",
    "infonce_loss_np",
    "resolve_rag_config",
    "resolve_reference_bank",
    "r4_trend",
    "same_subtask_references",
    "sample_multi_reference",
    "sample_positive_reference",
    "stage_d_rag_run",
    "synthetic_reference_bank",
    "synthetic_subtask_embedding",
    "validate_bank_dims",
    "warmup_schedule",
    "weighted_sample_indices",
]

#: Honesty label for mock outputs (§0.5; shared convention with stage_s/human_video).
MOCK_LABEL = "MOCK — pipeline check only, not research results"

# Canonical widths (INTERFACES §2) — RAG reads dims from config but falls back
# to these constants when the config namespace does not carry them.
PATCH_DIM = 384
NUM_PATCHES = 576
SUBTASK_DIM = 256
ENV_DIM = 64
ACTION_DIM = 78
ACTION_DIM_BINARY_HAND = 66
PROPRIO_DIM = 256
FEAS_DIM = 3

# Tiny MOCK dims for local/server smoke runs (pipeline check only).
_MOCK_OVERRIDES: dict[str, Any] = {
    "patch_dim": 32,
    "num_patches": 16,
    "subtask_dim": 16,
    "env_dim": 8,
    "action_dim": 8,
    "lgf_hidden": 64,
    "lgf_depth": 1,
    "lgf_heads": 4,
    "disc_hidden": 32,
    "predictor_hidden": 32,
    "predictor_depth": 2,
    "predictor_heads": 4,
    "predictor_M": 2,
    "predictor_context_window": 2,
    "predictor_horizon": 2,
    "inverse_head_hidden": 32,
    "n_negatives": 4,
}


# ---------------------------------------------------------------------------
# config resolution (pure; INTERFACES §3 namespaces + configs/stage_d_rag.yaml)
# ---------------------------------------------------------------------------


def _cfg_get(cfg: Any, dotted: str, default: Any = None) -> Any:
    """Read a dotted config key from a :class:`~jaguar.config.Config` or dict.

    Args:
        cfg: Config object (dotted ``.get``) or nested plain dict.
        dotted: Dot-separated key path, e.g. ``"rag.info_nce_tau"``.
        default: Value returned when the path is absent.

    Returns:
        The resolved value, or ``default``.
    """
    if cfg is None:
        return default
    if isinstance(cfg, Config):
        return cfg.get(dotted, default)
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def resolve_rag_config(cfg: Any) -> dict:
    """Resolve every RAG training knob with INTERFACES §3-consistent defaults.

    Reads the ``rag`` / ``training`` / ``models`` / ``reference_bank`` /
    ``stage_v`` namespaces (see ``configs/stage_d_rag.yaml``). Module
    extension keys (``rag.n_negatives``, ``rag.energy_rank_alpha``,
    ``rag.off_manifold_noise_std``, ``training.stage_c_checkpoint``) are read
    with defaults and documented in the integration notes.

    Args:
        cfg: Merged config (``jaguar.config.Config`` or nested dict).

    Returns:
        Flat dict of resolved training parameters.

    Raises:
        ValueError: On out-of-range values (tau <= 0, fraction outside
            [0, 1], negative weights, non-positive counts/lr).
    """
    def g(key: str, default: Any) -> Any:
        return _cfg_get(cfg, key, default)

    binary_hand = bool(g("data.locoman_binary_hand", False))
    rc: dict[str, Any] = {
        # rag namespace (§7.2 schedule; configs/stage_d_rag.yaml)
        "warmup_epochs": int(g("rag.warmup_epochs", 10)),
        "lambda_gan": float(g("rag.lambda_gan", 0.1)),
        "info_nce_tau": float(g("rag.info_nce_tau", 0.1)),
        "neg_off_manifold_frac": float(g("rag.neg_off_manifold_frac", 0.25)),
        "predictor_consistency_weight": float(g("rag.predictor_consistency_weight", 0.3)),
        "repair_feedback_weight": float(g("rag.repair_feedback_weight", 1.5)),
        "monitor_every": int(g("rag.monitor_every", 5)),
        # module extension keys (§7.2 does not fix these — 【目標】-style defaults)
        "n_negatives": int(g("rag.n_negatives", 8)),
        "energy_rank_alpha": float(g("rag.energy_rank_alpha", 1.0)),
        "off_manifold_noise_std": g("rag.off_manifold_noise_std", None),
        # training namespace
        "epochs": int(g("training.epochs", 60)),
        "batch_size": int(g("training.batch_size", 32)),
        "lr": float(g("training.lr", 1.0e-4)),
        "seed": int(g("training.seed", g("seed", 0))),
        "output_dir": str(g("training.output_dir", "outputs")),
        "stage_c_checkpoint": g("training.stage_c_checkpoint", None),
        # model dims (INTERFACES §2/§3)
        "patch_dim": PATCH_DIM,
        "num_patches": NUM_PATCHES,
        "subtask_dim": SUBTASK_DIM,
        "env_dim": ENV_DIM,
        "proprio_dim": PROPRIO_DIM,
        "feas_dim": FEAS_DIM,
        "action_dim": ACTION_DIM_BINARY_HAND if binary_hand else ACTION_DIM,
        "lgf_hidden": int(g("models.lgf.hidden", 512)),
        "lgf_depth": int(g("models.lgf.depth", 6)),
        "lgf_heads": int(g("models.lgf.heads", 8)),
        "lgf_j": int(g("models.lgf.J", 8)),
        "lgf_steps": int(g("models.lgf.steps", 8)),
        "disc_hidden": int(g("models.discriminator.hidden", 256)),
        "disc_spectral_norm": bool(g("models.discriminator.spectral_norm", True)),
        "energy_lam": float(g("models.energy.lam", 1.0)),
        "energy_mu": float(g("models.energy.mu", 1.0)),
        "energy_nu": float(g("models.energy.nu", 1.0)),
        "energy_dist": str(g("models.energy.dist", "l1")),
        "predictor_hidden": int(g("models.predictor.hidden", 512)),
        "predictor_depth": int(g("models.predictor.depth", 6)),
        "predictor_heads": int(g("models.predictor.heads", 8)),
        "predictor_M": int(g("models.predictor.M", 4)),
        "predictor_context_window": int(g("models.predictor.context_window", 3)),
        "predictor_horizon": int(g("models.predictor.horizon", 8)),
        "inverse_head_hidden": int(g("rag.inverse_head_hidden", 128)),
        # data / bank / eval thresholds
        "bank_path": g("reference_bank.path", None),
        "r4_max": float(g("stage_v.r4_max", 0.65)),
    }

    # --- validation (fail fast on nonsensical schedules) ---
    if rc["warmup_epochs"] < 0:
        raise ValueError(f"rag.warmup_epochs must be >= 0, got {rc['warmup_epochs']}")
    if rc["info_nce_tau"] <= 0.0:
        raise ValueError(f"rag.info_nce_tau must be > 0, got {rc['info_nce_tau']}")
    if not 0.0 <= rc["neg_off_manifold_frac"] <= 1.0:
        raise ValueError(
            f"rag.neg_off_manifold_frac must be in [0, 1], got {rc['neg_off_manifold_frac']}"
        )
    for key in ("lambda_gan", "predictor_consistency_weight", "repair_feedback_weight",
                "energy_rank_alpha"):
        if rc[key] < 0.0:
            raise ValueError(f"rag.{key} must be >= 0, got {rc[key]}")
    for key in ("epochs", "batch_size", "n_negatives", "monitor_every"):
        if rc[key] < 1:
            raise ValueError(f"{key} must be >= 1, got {rc[key]}")
    if rc["lr"] <= 0.0:
        raise ValueError(f"training.lr must be > 0, got {rc['lr']}")
    return rc


# ---------------------------------------------------------------------------
# warm-up schedule (pure math; §7.2 預注册排程)
# ---------------------------------------------------------------------------


def warmup_schedule(epoch: int, warmup_epochs: int, lambda_gan: float) -> dict:
    """Compute the RAG term schedule for one epoch (§7.2 pre-registered).

    Pure FM/contrastive warm-up: epochs ``< warmup_epochs`` run RAG-1/RAG-2
    (+RAG-3/4 where available) with **no** adversarial term; from
    ``warmup_epochs`` on, ``lambda_gan`` · RAG-5 hinge is added. A pure GAN
    from scratch collapses — the warm start pulls samples near the manifold
    first (§7.2: 暖启动防塌缩).

    Args:
        epoch: Zero-based epoch index.
        warmup_epochs: Number of pure FM/contrastive warm-up epochs (>= 0).
        lambda_gan: GAN weight applied once the warm-up ends (>= 0).

    Returns:
        Dict with keys ``phase`` (``"warmup"``/``"gan"``), ``rag5_active``
        (bool), ``lambda_gan`` (effective weight for this epoch).

    Raises:
        ValueError: On ``warmup_epochs < 0`` or negative ``lambda_gan``.
    """
    if warmup_epochs < 0:
        raise ValueError(f"warmup_epochs must be >= 0, got {warmup_epochs}")
    if lambda_gan < 0.0:
        raise ValueError(f"lambda_gan must be >= 0, got {lambda_gan}")
    active = epoch >= warmup_epochs
    return {
        "phase": "gan" if active else "warmup",
        "rag5_active": active,
        "lambda_gan": float(lambda_gan) if active else 0.0,
    }


# ---------------------------------------------------------------------------
# reference-bank sampling (pure numpy over ReferenceRecords; §7.2 RAG-1/2)
# ---------------------------------------------------------------------------


def same_subtask_references(records: Sequence[ReferenceRecord], subtask_text: str) -> np.ndarray:
    """Collect all reference goals ``z*_i`` of one sub-task type (§7.2 RAG-1).

    Args:
        records: Bank records to scan.
        subtask_text: Exact sub-task text.

    Returns:
        ``(n, P, d)`` float64 array of boundary latents (``n >= 1``).

    Raises:
        ValueError: If no record carries this sub-task text.
    """
    zs = [np.asarray(r.z_boundary, dtype=np.float64) for r in records if r.subtask_text == subtask_text]
    if not zs:
        raise ValueError(f"no references for subtask {subtask_text!r}")
    return np.stack(zs)


def sample_multi_reference(
    records: Sequence[ReferenceRecord], subtask_text: str, rng: np.random.Generator
) -> np.ndarray:
    """Sample one reference goal of a sub-task type (RAG-1 multi-reference sampling).

    Different episodes of the same sub-task type are legitimate variants
    (§7.2 RAG-1); flow matching models the distributed target instead of
    collapsing it to a point regression.

    Args:
        records: Bank records to scan.
        subtask_text: Exact sub-task text.
        rng: Numpy Generator (seeded by the caller for determinism).

    Returns:
        ``(P, d)`` float64 sampled boundary latent.

    Raises:
        ValueError: If no record carries this sub-task text.
    """
    refs = same_subtask_references(records, subtask_text)
    return refs[int(rng.integers(refs.shape[0]))]


def sample_positive_reference(
    records: Sequence[ReferenceRecord], anchor: ReferenceRecord, rng: np.random.Generator
) -> tuple[np.ndarray, bool]:
    """Sample an RAG-2 positive: a same-sub-task reference, preferably another episode.

    Args:
        records: Bank records to scan.
        anchor: The anchor record whose sub-task type defines the positive pool.
        rng: Numpy Generator.

    Returns:
        Tuple ``(z_plus (P, d) float64, is_self)`` — ``is_self=True`` only when
        the sub-task type has a single reference (degenerate positive; the
        anchor's own boundary latent is returned).

    Raises:
        ValueError: If no record carries the anchor's sub-task text.
    """
    refs = [r for r in records if r.subtask_text == anchor.subtask_text]
    if not refs:
        raise ValueError(f"no references for subtask {anchor.subtask_text!r}")
    others = [r for r in refs if id(r) != id(anchor)]
    if not others:
        return np.asarray(anchor.z_boundary, dtype=np.float64), True
    pick = others[int(rng.integers(len(others)))]
    return np.asarray(pick.z_boundary, dtype=np.float64), False


def build_negative_pool(
    records: Sequence[ReferenceRecord],
    anchors: Sequence[ReferenceRecord],
    rng: np.random.Generator,
    n_neg: int = 8,
    off_manifold_frac: float = 0.25,
    noise_std: float = 1.0,
) -> tuple[np.ndarray, dict[str, int]]:
    """Build the RAG-2 negative pool per anchor (§7.2 RAG-2).

    Per-anchor negative mix (priority order for the real-reference budget):

    1. ``same_episode_other_subtask`` — other sub-task refs within the same
       trajectory/episode (natural hard negatives);
    2. ``cross_task`` — refs from a different LocoMan task;
    3. ``other_subtask`` — fallback: any ref of a different sub-task type;
    4. ``off_manifold`` — isotropic Gaussian noise (off-manifold), taking
       ``off_manifold_frac`` of the per-anchor budget (default 0.25).

    Real-reference pools are exhausted before the fallback; when a pool is
    shorter than its quota it is topped up by cycling (repetition), and when
    *all* real pools are empty the whole budget becomes off-manifold noise
    (reported honestly in the composition dict).

    Args:
        records: All bank records (pool source).
        anchors: One anchor record per batch element.
        rng: Numpy Generator (seeded by the caller for determinism).
        n_neg: Negatives per anchor (>= 1).
        off_manifold_frac: Fraction of the budget spent on noise, in [0, 1].
        noise_std: Std of the off-manifold Gaussian (bank-latent scale).

    Returns:
        Tuple ``(negatives, composition)`` with ``negatives`` of shape
        ``(B, n_neg, P, d)`` float64 and ``composition`` a dict counting
        ``same_episode_other_subtask`` / ``cross_task`` / ``other_subtask`` /
        ``off_manifold`` draws (sums to ``B * n_neg``).

    Raises:
        ValueError: On empty records/anchors, ``n_neg < 1``, or a fraction
            outside [0, 1].
    """
    if not records:
        raise ValueError("build_negative_pool: records must not be empty")
    if len(anchors) == 0:
        raise ValueError("build_negative_pool: anchors must not be empty")
    if n_neg < 1:
        raise ValueError(f"n_neg must be >= 1, got {n_neg}")
    if not 0.0 <= off_manifold_frac <= 1.0:
        raise ValueError(f"off_manifold_frac must be in [0, 1], got {off_manifold_frac}")

    n_off = int(round(n_neg * float(off_manifold_frac)))
    n_off = max(0, min(n_neg, n_off))
    n_real_budget = n_neg - n_off
    shape = np.asarray(anchors[0].z_boundary, dtype=np.float64).shape

    per_anchor: list[np.ndarray] = []
    comp = {"same_episode_other_subtask": 0, "cross_task": 0, "other_subtask": 0, "off_manifold": 0}

    for anchor in anchors:
        same_ep = [
            r for r in records
            if r.trajectory_id == anchor.trajectory_id and r.subtask_text != anchor.subtask_text
        ]
        cross = [
            r for r in records
            if r.task_id != anchor.task_id and r.subtask_text != anchor.subtask_text
        ]
        other = [r for r in records if r.subtask_text != anchor.subtask_text]

        # shuffle each pool, then concatenate by priority with identity dedup
        pools: list[tuple[str, list[ReferenceRecord]]] = []
        for name, pool in (
            ("same_episode_other_subtask", same_ep),
            ("cross_task", cross),
            ("other_subtask", other),
        ):
            shuffled = list(pool)
            rng.shuffle(shuffled)
            pools.append((name, shuffled))

        tagged: list[tuple[str, ReferenceRecord]] = []
        seen: set[int] = set()
        for name, pool in pools:
            for r in pool:
                if id(r) not in seen:
                    seen.add(id(r))
                    tagged.append((name, r))

        taken: list[tuple[str, ReferenceRecord]] = []
        if tagged and n_real_budget > 0:
            if len(tagged) >= n_real_budget:
                taken = tagged[:n_real_budget]
            else:  # cycle when pools are short (tiny banks) — repetition, not crashes
                taken = [tagged[i % len(tagged)] for i in range(n_real_budget)]
        for name, _ in taken:
            comp[name] += 1

        rows = [np.asarray(r.z_boundary, dtype=np.float64) for _, r in taken]
        n_off_actual = n_neg - len(rows)
        if n_off_actual > 0:
            noise = rng.normal(0.0, float(noise_std), size=(n_off_actual, *shape))
            rows.extend(noise)
            comp["off_manifold"] += n_off_actual
        per_anchor.append(np.stack(rows))

    negatives = np.stack(per_anchor)  # (B, n_neg, P, d)
    return negatives, comp


# ---------------------------------------------------------------------------
# InfoNCE (numpy mirror — pure logic; §7.2 RAG-2 formula)
# ---------------------------------------------------------------------------


def _logsumexp_np(x: np.ndarray, axis: int) -> np.ndarray:
    """Numerically stable log-sum-exp along ``axis`` (numpy only).

    Args:
        x: Input array.
        axis: Reduction axis.

    Returns:
        ``log(sum(exp(x)))`` with ``x`` reduced out along ``axis``.
    """
    m = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(x - m), axis=axis))


def infonce_loss_np(
    goals: np.ndarray,
    positives: np.ndarray,
    negatives: np.ndarray,
    tau: float,
    per_sample: bool = False,
) -> np.ndarray | float:
    """InfoNCE loss (numpy mirror; §7.2 RAG-2 formula).

    ``L = -E log[ exp(sim(g, z+)/τ) / (exp(sim(g, z+)/τ) + Σ_j exp(sim(g, z⁻_j)/τ)) ]``
    with the §2 similarity convention ``sim(g, z) = -latent_distance(g, z)``
    (per-patch L2 norm, mean over P — :func:`jaguar.eval.svp_metrics.paired_latent_distances`).
    This is the torch-free reference for :func:`_infonce_loss_torch` (the two
    must agree to 1e-5 on the same inputs, mirroring the §5.5 energy
    consistency discipline).

    Args:
        goals: ``(n, P, d)`` anchor goals (LGF one-step estimates in training).
        positives: ``(n, P, d)`` same-sub-task reference positives.
        negatives: ``(n, k, P, d)`` per-anchor negatives (mixed pools).
        tau: Temperature (> 0; ``rag.info_nce_tau``, default 0.1).
        per_sample: When True return the ``(n,)`` per-anchor losses instead
            of the batch mean (RAG-4 weighting consumes per-sample values).

    Returns:
        ``(n,)`` array (``per_sample=True``) or scalar float (mean).

    Raises:
        ValueError: On shape mismatches or ``tau <= 0``.
    """
    g = np.asarray(goals, dtype=np.float64)
    p = np.asarray(positives, dtype=np.float64)
    n = np.asarray(negatives, dtype=np.float64)
    if g.ndim != 3 or p.ndim != 3:
        raise ValueError("goals/positives must be (n, P, d)")
    if g.shape != p.shape:
        raise ValueError(f"goals {g.shape} and positives {p.shape} must match")
    if n.ndim != 4 or n.shape[0] != g.shape[0] or n.shape[2:] != g.shape[1:]:
        raise ValueError(f"negatives must be (n, k, P, d) matching goals, got {n.shape}")
    if tau <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")

    n_anchors = g.shape[0]
    s_pos = -paired_latent_distances(g, p)  # (n,) — positives are shape-aligned
    # per-anchor negative distances: pairwise over (1, P, d) vs (k, P, d)
    s_neg = np.stack(
        [-pairwise_latent_distances(g[i][None, ...], n[i])[0] for i in range(n_anchors)]
    )  # (n, k)
    logits = np.concatenate([s_pos[:, None], s_neg], axis=1) / float(tau)
    loss = _logsumexp_np(logits, axis=1) - logits[:, 0]  # -log softmax at positive
    return loss if per_sample else float(loss.mean())


# ---------------------------------------------------------------------------
# RAG-4 energy-rank weighting + repair feedback (pure logic; §7.2)
# ---------------------------------------------------------------------------


def energy_rank_weights(
    energies: np.ndarray,
    repair_flags: np.ndarray | None = None,
    repair_feedback_weight: float = 1.5,
    rank_alpha: float = 1.0,
) -> np.ndarray:
    """Energy-rank sample weights with repair-feedback boost (§7.2 RAG-4).

    Weight model (documented design choice — the proposal fixes only the
    repair-boost direction, not the rank curve)::

        w_i = (1 + rank_alpha · percentile_i) · (repair_feedback_weight if repaired else 1)

    where ``percentile_i ∈ [0, 1]`` is the ascending-energy rank percentile
    (highest energy → 1). Higher-energy (harder / less reachable) samples get
    **more** training weight — hard-example emphasis consistent with the
    repair-feedback philosophy; ties are broken by input order. Weights are
    normalized to mean 1 so the effective loss scale is unchanged.

    Args:
        energies: ``(n,)`` per-sample energies (predictor-energy ranking input).
        repair_flags: Optional ``(n,)`` bool — True for goals the Verify–Repair
            loop repaired (they get the ``repair_feedback_weight`` boost).
        repair_feedback_weight: Multiplier for repaired goals (default 1.5,
            ``rag.repair_feedback_weight``; 【目標】 placeholder).
        rank_alpha: Strength of the rank emphasis (default 1.0; 0 disables
            ranking → uniform weights before the repair boost).

    Returns:
        ``(n,)`` float64 weights with mean 1 (empty input → empty output).

    Raises:
        ValueError: On mismatched ``repair_flags`` length or negative alpha.
    """
    e = np.asarray(energies, dtype=np.float64).ravel()
    n = e.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if rank_alpha < 0.0:
        raise ValueError(f"rank_alpha must be >= 0, got {rank_alpha}")
    ranks = np.argsort(np.argsort(e)).astype(np.float64) / max(n - 1, 1)
    w = 1.0 + float(rank_alpha) * ranks
    if repair_flags is not None:
        flags = np.asarray(repair_flags, dtype=bool).ravel()
        if flags.size != n:
            raise ValueError(f"repair_flags length {flags.size} != energies length {n}")
        w = np.where(flags, w * float(repair_feedback_weight), w)
    return w / w.mean()


def goal_fingerprint(z: np.ndarray) -> str:
    """Stable content hash of a goal latent (repair-feedback bookkeeping).

    Args:
        z: ``(P, d)`` goal latent (any float dtype).

    Returns:
        16-hex-char SHA-256 fingerprint (deterministic for identical bytes).
    """
    arr = np.ascontiguousarray(np.asarray(z, dtype=np.float64))
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


class RepairFeedbackBuffer:
    """Track Verify–Repair–repaired goals and boost their next-round weight (§7.2 RAG-4).

    The runtime Verify–Repair loop (:mod:`jaguar.planner.verify_repair`)
    repairs goals that fail the energy reachability screen; repaired goals
    should receive **higher weight** in the next RAG training round — this
    buffer closes that loop into training (与 N6/§4.8 呼應). Fingerprints are
    content hashes so the same latent repaired twice accumulates naturally.

    Args:
        repair_feedback_weight: Weight multiplier for repaired goals
            (default 1.5; ``rag.repair_feedback_weight``).
        capacity: Maximum distinct fingerprints kept (FIFO eviction beyond).
    """

    def __init__(self, repair_feedback_weight: float = 1.5, capacity: int = 10000) -> None:
        if repair_feedback_weight < 0.0:
            raise ValueError(f"repair_feedback_weight must be >= 0, got {repair_feedback_weight}")
        self.repair_feedback_weight = float(repair_feedback_weight)
        self.capacity = int(capacity)
        self._counts: dict[str, int] = {}

    def note(self, z: np.ndarray) -> None:
        """Record one repaired goal (content-hash fingerprint).

        Args:
            z: ``(P, d)`` repaired goal latent.
        """
        fp = goal_fingerprint(z)
        self._counts[fp] = self._counts.get(fp, 0) + 1
        if len(self._counts) > self.capacity:  # FIFO eviction (insertion order)
            for old in list(self._counts)[: len(self._counts) - self.capacity]:
                del self._counts[old]

    def contains(self, z: np.ndarray) -> bool:
        """Whether this exact goal latent was repaired at least once."""
        return goal_fingerprint(z) in self._counts

    def weight_multiplier(self, z: np.ndarray) -> float:
        """Sampling-weight multiplier for one goal (``repair_feedback_weight`` if repaired)."""
        return self.repair_feedback_weight if self.contains(z) else 1.0

    def repair_flags(self, zs: Sequence[np.ndarray]) -> np.ndarray:
        """Per-goal bool flags for a batch of ``(P, d)`` latents."""
        return np.array([self.contains(z) for z in zs], dtype=bool)

    def __len__(self) -> int:
        return len(self._counts)


def weighted_sample_indices(
    weights: np.ndarray, n_samples: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample record indices with probability proportional to ``weights`` (§7.2 RAG-4).

    Args:
        weights: ``(n,)`` non-negative weights (repaired goals boosted).
        n_samples: Number of indices to draw.
        rng: Numpy Generator.

    Returns:
        ``(n_samples,)`` int64 indices (sampling with replacement when
        ``n_samples > n``).

    Raises:
        ValueError: On negative weights or a non-positive total weight.
    """
    w = np.asarray(weights, dtype=np.float64).ravel()
    if w.size == 0:
        raise ValueError("weighted_sample_indices: weights must not be empty")
    if np.any(w < 0.0):
        raise ValueError("weighted_sample_indices: weights must be >= 0")
    total = float(w.sum())
    if total <= 0.0:
        raise ValueError("weighted_sample_indices: total weight must be > 0")
    return rng.choice(w.size, size=int(n_samples), replace=int(n_samples) > w.size, p=w / total)


# ---------------------------------------------------------------------------
# collapse monitoring (pure numpy; §7.2 塌縮監控三重指标)
# ---------------------------------------------------------------------------


def d_score_saturation(d_fake: np.ndarray | None, alert_frac: float = 0.5) -> dict:
    """Detect discriminator-score saturation on generated goals (§7.2 RAG-5).

    Hinge dead zones (generator gradient dies): ``D(fake) >= 1`` means D is
    fooled (``relu(1 − D)`` has zero gradient) and ``D(fake) <= -1`` means the
    hinge is satisfied (§7.2: "generated 上 D 分数饱和到 1 → 梯度死，降 λ 或
    刷新 D"). ``alert_frac`` is a 【目標】 placeholder pending pilot
    calibration — never reported as an achieved threshold.

    Args:
        d_fake: ``(m,)`` D scores on generated goals, or None/empty when the
            GAN term is not active (warm-up).
        alert_frac: Saturation fraction above which ``alert`` fires.

    Returns:
        Dict with ``frac_ge_1``, ``frac_le_neg1``, ``saturation_frac``,
        ``mean``, ``alert``, ``active``.
    """
    s = np.asarray(d_fake, dtype=np.float64).ravel() if d_fake is not None else np.zeros(0)
    if s.size == 0:
        return {
            "frac_ge_1": 0.0,
            "frac_le_neg1": 0.0,
            "saturation_frac": 0.0,
            "mean": float("nan"),
            "alert": False,
            "active": False,
        }
    frac_up = float(np.mean(s >= 1.0))
    frac_down = float(np.mean(s <= -1.0))
    sat = frac_up + frac_down
    return {
        "frac_ge_1": frac_up,
        "frac_le_neg1": frac_down,
        "saturation_frac": sat,
        "mean": float(s.mean()),
        "alert": bool(sat > float(alert_frac)),
        "active": True,
    }


def r4_trend(auc_history: Sequence[float], r4_max: float = 0.65) -> dict:
    """R4 D-AUC trend over monitoring epochs (§7.2 RAG-5 / §8.14 V.1b).

    ``rank_auc`` here is the canonical **numpy** convention (§2; Wave-1
    integration note — monitoring on bank arrays uses the svp_metrics numpy
    version, not the discriminator's torch ``rank_auc``). R4 target
    ``<= r4_max`` (0.65, 【目標】 pending pilot calibration) means
    ≈ indistinguishable; AUC → 1.0 means the generated distribution is
    detectably fake. A rising trend that exceeds the target is the collapse
    warning pattern.

    Args:
        auc_history: Per-monitor R4 AUC values (chronological; may be empty).
        r4_max: Target ceiling (``stage_v.r4_max``, default 0.65).

    Returns:
        Dict with ``latest``, ``delta``, ``direction`` (``"rising"``/
        ``"falling"``/``"flat"``/``"unknown"``), ``exceeds_target``, ``alert``.
    """
    h = [float(x) for x in auc_history]
    if not h:
        return {"latest": None, "delta": None, "direction": "unknown",
                "exceeds_target": None, "alert": False}
    latest = h[-1]
    delta = latest - h[-2] if len(h) >= 2 else 0.0
    direction = "rising" if delta > 1e-9 else ("falling" if delta < -1e-9 else "flat")
    exceeds = bool(latest > float(r4_max))
    return {
        "latest": latest,
        "delta": delta,
        "direction": direction,
        "exceeds_target": exceeds,
        "alert": exceeds,  # rising + exceeds is reported via direction for the log
    }


def collapse_monitor_report(
    generated: np.ndarray,
    bank: np.ndarray,
    d_real: np.ndarray | None = None,
    d_fake: np.ndarray | None = None,
    auc_history: Sequence[float] = (),
    r4_max: float = 0.65,
) -> dict:
    """Combine the three §7.2 collapse monitors into one report (pure numpy).

    (i) M6 reverse-NN coverage of generated goals against the reference bank
    (:func:`jaguar.eval.svp_metrics.m6_diversity_coverage`); (ii) D-score
    saturation (:func:`d_score_saturation`); (iii) R4 AUC trend
    (:func:`r4_trend`, current AUC computed from ``d_real``/``d_fake`` with
    the canonical numpy :func:`rank_auc` and appended to the history).

    Args:
        generated: ``(n, P, d)`` LGF-sampled goal latents (numpy).
        bank: ``(m, P, d)`` reference-bank boundary latents (``m >= 2`` for M6).
        d_real: ``(B,)`` D scores on real (context-matched) goals, or None.
        d_fake: ``(B,)`` D scores on generated goals, or None.
        auc_history: Previous R4 AUC values (chronological, excluding current).
        r4_max: R4 target ceiling (【目標】 placeholder).

    Returns:
        Report dict with ``m6_reverse_nn_coverage``, ``d_saturation``,
        ``r4_auc_current``, ``r4``, ``collapse_alert`` and honest ``notes``
        for any monitor that could not run.
    """
    gen = np.asarray(generated, dtype=np.float64)
    bk = np.asarray(bank, dtype=np.float64)
    report: dict[str, Any] = {"notes": []}

    # (i) M6 coverage — needs a bank with >= 2 refs and matching (P, d)
    if bk.ndim == 3 and bk.shape[0] >= 2 and gen.ndim == 3 and gen.shape[1:] == bk.shape[1:]:
        m6 = m6_diversity_coverage(gen, bk)
        report["m6_reverse_nn_coverage"] = float(m6["reverse_nn_coverage"])
        report["m6_mean_reverse_nn"] = float(m6["mean_reverse_nn_distance"])
    else:
        report["m6_reverse_nn_coverage"] = None
        report["notes"].append("M6 not computable: bank < 2 references or (P, d) mismatch")

    # (ii) D-score saturation
    report["d_saturation"] = d_score_saturation(d_fake)

    # (iii) R4 AUC (canonical numpy rank_auc) + trend
    current_auc: float | None = None
    dr = np.asarray(d_real, dtype=np.float64).ravel() if d_real is not None else np.zeros(0)
    df = np.asarray(d_fake, dtype=np.float64).ravel() if d_fake is not None else np.zeros(0)
    if dr.size > 0 and df.size > 0:
        current_auc = float(rank_auc(dr, df))
    report["r4_auc_current"] = current_auc
    report["r4"] = r4_trend(list(auc_history) + ([current_auc] if current_auc is not None else []), r4_max)

    # M6 coverage is reported factually (no threshold — 【目標】 discipline);
    # alerts fire on the two monitorable failure signals (D saturation, R4).
    report["collapse_alert"] = bool(
        report["d_saturation"]["alert"] or report["r4"]["alert"]
    )
    return report


# ---------------------------------------------------------------------------
# synthetic MOCK bank / embeddings (pure numpy; pipeline check only)
# ---------------------------------------------------------------------------


def validate_bank_dims(bank: ReferenceBank, num_patches: int, patch_dim: int) -> None:
    """Check every bank record's latents match the model's ``(P, d)``.

    Injected banks are the usual mismatch source (e.g. a full-dim Stage S
    bank handed to a MOCK-dims trainer), so the check lives in the pure
    logic tier where it is locally testable.

    Args:
        bank: Reference bank to validate.
        num_patches: Expected patch count ``P``.
        patch_dim: Expected latent width ``d``.

    Raises:
        ValueError: On a shape mismatch in ``z_context`` or ``z_boundary``.
    """
    expected = (int(num_patches), int(patch_dim))
    for i, r in enumerate(bank.records):
        for name in ("z_context", "z_boundary"):
            shape = tuple(np.asarray(getattr(r, name)).shape)
            if shape != expected:
                raise ValueError(
                    f"reference bank record {i} ({r.trajectory_id!r}) {name} has "
                    f"shape {shape}, expected {expected} (num_patches, patch_dim) "
                    "— bank/model dim mismatch"
                )


def resolve_reference_bank(
    cfg: Any, rc: dict, mock: bool, bank: ReferenceBank | None = None
) -> tuple[ReferenceBank, str]:
    """Resolve the training reference bank and its source label (pure logic).

    Precedence: injected ``bank`` > MOCK synthetic bank > ``reference_bank.path``.
    Real mode without a bank path fails honestly instead of silently
    synthesizing (proposal §5.4: the train side comes from the Stage S split).

    Args:
        cfg: Merged config (used for the bank path fallback read).
        rc: Resolved config dict from :func:`resolve_rag_config`.
        mock: MOCK pipeline-check mode → synthetic bank.
        bank: Optional pre-built bank (overrides everything).

    Returns:
        Tuple ``(bank, source_label)``.

    Raises:
        ValueError: On real mode without ``reference_bank.path``, or a bank
            with fewer than 2 records.
    """
    if bank is not None:
        source = "injected"
    elif mock:
        bank = synthetic_reference_bank(
            patch_dim=rc["patch_dim"], num_patches=rc["num_patches"], seed=rc["seed"]
        )
        source = "synthetic (MOCK)"
    else:
        path = rc["bank_path"] or _cfg_get(cfg, "reference_bank.path", None)
        if not path:
            raise ValueError(
                "real RAG training requires reference_bank.path — run Stage S "
                "first (proposal §7 Stage S); use mock=True for a synthetic "
                "pipeline check (MOCK)."
            )
        bank = ReferenceBank.load(path)
        source = str(path)
    if len(bank.records) < 2:
        raise ValueError(f"reference bank needs >= 2 records, got {len(bank.records)}")
    return bank, source


def synthetic_reference_bank(
    n_tasks: int = 3,
    n_subtasks: int = 2,
    n_episodes: int = 2,
    patch_dim: int = 32,
    num_patches: int = 16,
    seed: int = 0,
) -> ReferenceBank:
    """Build a deterministic synthetic reference bank (MOCK — pipeline check only).

    Structure mirrors the Stage S bank format (§7 Stage S): one trajectory per
    ``(task, episode)``, several sub-task segments per trajectory, and one
    boundary reference per segment. Same-sub-task references across episodes
    share a per-(task, sub-task) base latent with small noise (natural
    positives, §7.2 RAG-2); cross-sub-task references are far apart.

    Args:
        n_tasks: Number of synthetic LocoMan tasks.
        n_subtasks: Sub-task segments per trajectory.
        n_episodes: Episodes (trajectories) per task.
        patch_dim: Latent width ``d``.
        num_patches: Patch count ``P``.
        seed: RNG seed (deterministic output).

    Returns:
        Populated :class:`ReferenceBank` with ``n_tasks · n_subtasks · n_episodes``
        records. **MOCK — not research data.**
    """
    rng = np.random.default_rng(seed)
    bases = {
        (t, s): rng.normal(scale=1.0, size=(num_patches, patch_dim))
        for t in range(n_tasks)
        for s in range(n_subtasks)
    }
    records: list[ReferenceRecord] = []
    for t in range(n_tasks):
        for e in range(n_episodes):
            traj_id = f"traj{t}_{e}"
            for s in range(n_subtasks):
                text = f"task{t}/subtask{s}"
                z_boundary = bases[(t, s)] + rng.normal(scale=0.05, size=(num_patches, patch_dim))
                z_context = rng.normal(scale=1.0, size=(num_patches, patch_dim))
                records.append(
                    ReferenceRecord(
                        trajectory_id=traj_id,
                        task_id=f"task{t}",
                        scene_id=f"scene{e}",
                        subtask_index=s,
                        subtask_text=text,
                        start=0,
                        end=num_patches,
                        z_context=z_context,
                        z_boundary=z_boundary,
                    )
                )
    return ReferenceBank(records)


def synthetic_subtask_embedding(text: str, dim: int = SUBTASK_DIM, seed: int = 0) -> np.ndarray:
    """Deterministic pseudo-embedding for a sub-task text (MOCK placeholder).

    Until the VLM text encoder is wired (TODO server), sub-task texts are
    mapped to unit-norm Gaussian embeddings seeded by a content hash — the
    same text always yields the same vector, different texts differ. This is
    a pipeline-check stand-in, **not** a semantic embedding.

    Args:
        text: Sub-task text.
        dim: Embedding width (``S_DIM``, default 256).
        seed: Global seed mixed into the per-text hash seed.

    Returns:
        ``(dim,)`` float64 unit-norm vector.
    """
    crc = zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, int(crc)])
    v = rng.normal(size=int(dim))
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0.0 else v


# ---------------------------------------------------------------------------
# torch path (lazy imports; INTERFACES §0.3)
# ---------------------------------------------------------------------------

if torch is not None:  # pragma: no cover - environment dependent
    _ModuleBase = torch.nn.Module
else:  # pragma: no cover - torch-free local import
    _ModuleBase = object


class InverseActionHead(_ModuleBase):
    """Small latent-space inverse head ``q_ω(g, z_t) → â`` (§7.2 RAG-3).

    Mean-pools the goal ``g`` and the current state ``z_t`` over patches,
    concatenates them, and regresses a single action vector through a small
    MLP. Trained **only** through the RAG-3 consistency penalty
    ``‖P(z_t, q_ω(g, z_t)) − g‖`` (self-supervised reachability — no action
    labels needed); the J1 predictor ``P`` is frozen (§7.2 allows 冻结或 LoRA;
    we freeze). Owned by this module — no other module declares an inverse
    head (INTERFACES §4.6 heads are grounding/feasibility only).

    Args:
        patch_dim: Latent width ``d`` (384).
        action_dim: Action width (78; 66 binary-hand).
        hidden: MLP width (128 default; extension key ``rag.inverse_head_hidden``).

    Note:
        Raises :class:`RuntimeError` at construction when torch is absent —
        the torch-free RAG logic in this module stays importable regardless.
    """

    def __init__(self, patch_dim: int = PATCH_DIM, action_dim: int = ACTION_DIM, hidden: int = 128) -> None:
        if torch is None:  # pragma: no cover - torch-free box
            raise RuntimeError(
                "InverseActionHead requires torch (server-side); the torch-free "
                "RAG logic remains importable (INTERFACES §0.3)."
            )
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2 * patch_dim, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, action_dim),
        )

    def forward(self, g: "torch.Tensor", z_t: "torch.Tensor") -> "torch.Tensor":
        """Predict the action ``â`` that should drive ``z_t`` toward goal ``g``.

        Args:
            g: ``(B, P, d)`` goal patch latents.
            z_t: ``(B, P, d)`` current state patch latents.

        Returns:
            ``(B, action_dim)`` predicted action.
        """
        pooled = torch.cat([g.mean(dim=1), z_t.mean(dim=1)], dim=-1)
        return self.net(pooled)


def _require_torch() -> Any:
    """Return the torch module or raise a server-side hint (INTERFACES §0.3)."""
    if torch is None:  # pragma: no cover - torch-free box
        raise RuntimeError(
            "stage_d_rag training requires torch (server-side). The torch-free "
            "pure logic (schedule / sampling / InfoNCE mirror / weighting / "
            "monitoring) remains importable and locally testable."
        )
    return torch


def _latent_distance_torch(a: "torch.Tensor", b: "torch.Tensor") -> "torch.Tensor":
    """Per-sample §2 latent distance (torch mirror of ``paired_latent_distances``).

    Per-patch L2 norm, mean over P — numerically identical to the numpy
    convention (tol 1e-5, §5.5 consistency discipline).

    Args:
        a: ``(n, P, d)`` latents.
        b: ``(n, P, d)`` latents (same shape).

    Returns:
        ``(n,)`` distances.
    """
    return torch.linalg.norm(a - b, dim=-1).mean(dim=-1)


def _infonce_loss_torch(
    goals: "torch.Tensor",
    positives: "torch.Tensor",
    negatives: "torch.Tensor",
    tau: float,
    per_sample: bool = False,
) -> "torch.Tensor":
    """InfoNCE loss (torch; §7.2 RAG-2) — mirror of :func:`infonce_loss_np`.

    ``sim(g, z) = -latent_distance(g, z)`` (§2 convention); gradients flow
    through ``goals`` (the LGF one-step estimate) into the LGF parameters.

    Args:
        goals: ``(B, P, d)`` differentiable anchor goals.
        positives: ``(B, P, d)`` same-sub-task reference positives.
        negatives: ``(B, k, P, d)`` per-anchor negatives.
        tau: Temperature (> 0; ``rag.info_nce_tau``).
        per_sample: Return ``(B,)`` per-anchor losses instead of the mean.

    Returns:
        ``(B,)`` tensor (``per_sample=True``) or scalar tensor (mean).

    Raises:
        ValueError: On shape mismatches or ``tau <= 0``.
    """
    _require_torch()
    if goals.shape != positives.shape:
        raise ValueError(f"goals {tuple(goals.shape)} and positives {tuple(positives.shape)} must match")
    if negatives.dim() != 4 or negatives.shape[0] != goals.shape[0] or tuple(negatives.shape[2:]) != tuple(goals.shape[1:]):
        raise ValueError(f"negatives must be (B, k, P, d) matching goals, got {tuple(negatives.shape)}")
    if tau <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")

    s_pos = -_latent_distance_torch(goals, positives)  # (B,)
    s_neg = torch.stack(
        [-_latent_distance_torch(goals[i], negatives[i]) for i in range(goals.shape[0])]
    )  # (B, k)
    logits = torch.cat([s_pos.unsqueeze(1), s_neg], dim=1) / float(tau)
    loss = torch.logsumexp(logits, dim=1) - logits[:, 0]
    return loss if per_sample else loss.mean()


def _one_step_goal_estimate(
    lgf: Any,
    z_t: "torch.Tensor",
    subtask_emb: "torch.Tensor",
    env: "torch.Tensor",
) -> tuple["torch.Tensor", str]:
    """Differentiable one-step Euler goal estimate ``ĝ = g⁰ + v_ω(g⁰, 0 | c)``.

    RAG-2/3/5 need a **differentiable** goal sample, but
    :meth:`jaguar.modeling.modeling_lgf.LatentGoalFlow.sample_goals` is ``@torch.no_grad``
    (INTERFACES §4.4). This helper takes a single forward-Euler step from pure
    noise at ``s = 0`` through the LGF velocity field, keeping gradients
    flowing into the LGF parameters (the flow-matching target ``u = g¹ − g⁰``
    makes the s=0 velocity field the goal direction, §5.7).

    It uses the LGF internals ``_encode_cond`` / ``_velocity`` (same repo,
    Wave-1 owner B); if those internals ever change it degrades honestly to
    detached :meth:`sample_goals` (RAG-2 becomes monitoring-only) and reports
    the mode so the summary never overclaims gradient flow.

    Args:
        lgf: A :class:`~jaguar.modeling.modeling_lgf.LatentGoalFlow` instance.
        z_t: ``(B, P, d)`` current state latents.
        subtask_emb: ``(B, subtask_dim)`` sub-task embeddings.
        env: ``(B, env_dim)`` J0 envelope summaries.

    Returns:
        Tuple ``(ĝ (B, P, d), mode)`` with ``mode`` in
        ``{"one-step-euler", "detached-fallback"}``.
    """
    _require_torch()
    g0 = torch.randn_like(z_t)
    s = torch.zeros(z_t.shape[0], device=z_t.device, dtype=z_t.dtype)
    try:
        cond_tokens = lgf._encode_cond(z_t, subtask_emb, env)  # noqa: SLF001 (same-repo coupling, documented)
        v = lgf._velocity(g0, s, cond_tokens)  # noqa: SLF001
        return g0 + v, "one-step-euler"
    except AttributeError:
        with torch.no_grad():
            return lgf.sample_goals(z_t, subtask_emb, env, J=1).squeeze(1), "detached-fallback"


class RAGTrainer:
    """Self-contained RAG training loop (proposal §7.2; plan P6.6; INTERFACES §4.13).

    Wires the five RAG terms around :class:`~jaguar.modeling.modeling_lgf.LatentGoalFlow`:
    reference FM (RAG-1), InfoNCE contrastive (RAG-2), predictor consistency
    with a frozen Stage-C predictor + inverse head (RAG-3), energy-rank
    weighting with repair feedback (RAG-4), and the context-matched hinge
    discriminator (RAG-5) behind the pre-registered warm-up schedule, with
    triple collapse monitoring every ``rag.monitor_every`` epochs.

    BaseTrainer (``training/common.py``, sibling H) is probed via lazy import
    for availability reporting only — this loop stays self-contained (Adam +
    grad clipping, CPU) until that API is frozen; AMP/gradient-accumulation/
    cosine scheduling are BaseTrainer responsibilities (§4.13).

    Args:
        cfg: Merged config (``jaguar.config.Config`` or nested dict).
        mock: MOCK pipeline-check mode — tiny dims, synthetic reference bank,
            predictor constructed directly (Wave-2 stage C not landed).
        bank: Optional pre-built :class:`ReferenceBank` (overrides
            ``reference_bank.path`` / synthetic generation).
        repaired_goals: Optional list of ``(P, d)`` arrays already repaired by
            the Verify–Repair loop — seeds the RAG-4 feedback buffer.

    Raises:
        RuntimeError: If torch is unavailable (server-side requirement).
        ValueError: On invalid config or a missing bank in real mode.
    """

    def __init__(
        self,
        cfg: Any,
        mock: bool = False,
        bank: ReferenceBank | None = None,
        repaired_goals: Sequence[np.ndarray] | None = None,
    ) -> None:
        _require_torch()
        self.cfg = cfg
        self.mock = bool(mock)
        self.rc = resolve_rag_config(cfg)
        if self.mock:
            # MOCK tiny dims (pipeline check only) — dims, not epochs/batch:
            # the caller controls runtime via training.epochs / batch_size.
            self.rc.update(_MOCK_OVERRIDES)

        from jaguar.utils import set_seed

        set_seed(self.rc["seed"])
        self.rng = np.random.default_rng(self.rc["seed"])

        # --- reference bank (§5.4: train side of the Stage S split) ---
        self.bank, self.bank_source = resolve_reference_bank(cfg, self.rc, self.mock, bank)
        validate_bank_dims(self.bank, self.rc["num_patches"], self.rc["patch_dim"])
        self.records: list[ReferenceRecord] = list(self.bank.records)
        self._bank_array = np.stack(
            [np.asarray(r.z_boundary, dtype=np.float64) for r in self.records]
        )
        std_all = float(self._bank_array.std())
        self.bank_noise_std = (
            float(self.rc["off_manifold_noise_std"])
            if self.rc["off_manifold_noise_std"] is not None
            else max(std_all, 1e-6)
        )

        # --- RAG-4 repair feedback buffer (§7.2) ---
        self.repair_buffer = RepairFeedbackBuffer(self.rc["repair_feedback_weight"])
        for z in repaired_goals or ():
            self.repair_buffer.note(np.asarray(z, dtype=np.float64))

        # --- deterministic per-record conditioning (pseudo-embeddings until VLM lands) ---
        self._emb_cache: dict[str, np.ndarray] = {}
        self._env_cache: dict[tuple[str, int], np.ndarray] = {}

        self._build_models()

        out_dir = Path(self.rc["output_dir"]) / "stage_d_rag"
        from jaguar.utils import MetricsLogger

        self.metrics = MetricsLogger(out_dir / "metrics.jsonl")
        self.checkpoint_path = out_dir / "rag_checkpoint.pt"
        self._auc_history: list[float] = []
        self._last_monitor: dict | None = None
        self._monitor_events = 0
        self._rag2_mode = "one-step-euler"

    # -- model construction ------------------------------------------------

    def _build_models(self) -> None:
        """Construct LGF / discriminator / energy / (predictor + inverse head) and optimizers."""
        from jaguar.modeling.configuration_jaguar import (
            JaguarDiscriminatorConfig,
            JaguarLGFConfig,
        )
        from jaguar.modeling.modeling_discriminator import LatentDiscriminator
        from jaguar.modeling.modeling_energy import SpatialDecomposedEnergy
        from jaguar.modeling.modeling_lgf import LatentGoalFlow

        rc = self.rc
        self.lgf = LatentGoalFlow(JaguarLGFConfig(
            patch_dim=rc["patch_dim"], num_patches=rc["num_patches"],
            subtask_dim=rc["subtask_dim"], env_dim=rc["env_dim"],
            hidden=rc["lgf_hidden"], depth=rc["lgf_depth"], heads=rc["lgf_heads"],
        ))
        self.disc = LatentDiscriminator(JaguarDiscriminatorConfig(
            patch_dim=rc["patch_dim"], cond_dim=None,
            hidden=rc["disc_hidden"], spectral_norm=rc["disc_spectral_norm"],
            lgf_hidden=rc["lgf_hidden"],  # capacity guard (§7.2 RAG-5)
        ))
        # Wave-1 integration note: LatentDiscriminator rebuilds its cond
        # projections on the first call that observes actual widths — probe
        # BEFORE optimizer creation so the optimizer references final params.
        with torch.no_grad():
            probe_cond = {
                "z_t": torch.zeros(1, rc["num_patches"], rc["patch_dim"]),
                "subtask_emb": torch.zeros(1, rc["subtask_dim"]),
                "env": torch.zeros(1, rc["env_dim"]),
            }
            self.disc(torch.zeros(1, rc["num_patches"], rc["patch_dim"]), probe_cond)

        self.energy_fn = SpatialDecomposedEnergy(
            lam=rc["energy_lam"], mu=rc["energy_mu"], nu=rc["energy_nu"], dist=rc["energy_dist"]
        )

        # RAG-3: predictor (frozen) + inverse head. Mock constructs the
        # ActionConditionedPredictor directly (Wave-2 stage C not landed).
        self.predictor: Any = None
        self.q_omega: Any = None
        self.rag3_enabled = False
        if self.mock:
            from jaguar.modeling.configuration_jaguar import JaguarPredictorConfig
            from jaguar.modeling.modeling_predictor import ActionConditionedPredictor

            self.predictor = ActionConditionedPredictor(JaguarPredictorConfig(
                patch_dim=rc["patch_dim"], num_patches=rc["num_patches"],
                action_dim=rc["action_dim"], proprio_dim=rc["proprio_dim"],
                feas_dim=rc["feas_dim"], hidden=rc["predictor_hidden"],
                depth=rc["predictor_depth"], heads=rc["predictor_heads"],
                M=rc["predictor_M"], context_window=rc["predictor_context_window"],
                horizon=rc["predictor_horizon"],
            ))
            self.rag3_enabled = True
        else:
            ckpt = self._find_stage_c_checkpoint()
            if ckpt is not None:
                from jaguar.modeling.configuration_jaguar import JaguarPredictorConfig
                from jaguar.modeling.modeling_predictor import ActionConditionedPredictor
                from jaguar.utils import load_checkpoint

                bundle = load_checkpoint(ckpt)
                self.predictor = ActionConditionedPredictor(JaguarPredictorConfig(
                    patch_dim=rc["patch_dim"], num_patches=rc["num_patches"],
                    action_dim=rc["action_dim"], proprio_dim=rc["proprio_dim"],
                    feas_dim=rc["feas_dim"], hidden=rc["predictor_hidden"],
                    depth=rc["predictor_depth"], heads=rc["predictor_heads"],
                    M=rc["predictor_M"], context_window=rc["predictor_context_window"],
                    horizon=rc["predictor_horizon"],
                ))
                state = (bundle.get("state") or {}).get("predictor")
                if state is not None:
                    self.predictor.load_state_dict(state)
                self.rag3_enabled = True
            else:
                warnings.warn(
                    "RAG-3 disabled: Stage C predictor checkpoint not found "
                    "(training.stage_c_checkpoint / outputs/stage_c/predictor.pt). "
                    "Predictor consistency (§7.2 RAG-3) requires Stage C.",
                    stacklevel=2,
                )
        if self.rag3_enabled:
            # P frozen (§7.2 RAG-3: 冻结或 LoRA — we freeze); gradients still
            # flow through P's ops to the action and the goal estimate.
            for p in self.predictor.parameters():
                p.requires_grad_(False)
            self.predictor.eval()
            self.q_omega = InverseActionHead(
                patch_dim=rc["patch_dim"], action_dim=rc["action_dim"],
                hidden=rc["inverse_head_hidden"],
            )

        gen_params = list(self.lgf.parameters())
        if self.q_omega is not None:
            gen_params += list(self.q_omega.parameters())
        self.opt_g = torch.optim.Adam(gen_params, lr=rc["lr"])
        self.opt_d = torch.optim.Adam(self.disc.parameters(), lr=rc["lr"])

    def _find_stage_c_checkpoint(self) -> Path | None:
        """Locate the Stage C predictor checkpoint (explicit key or conventional path)."""
        explicit = self.rc["stage_c_checkpoint"]
        candidates = []
        if explicit:
            candidates.append(Path(str(explicit)))
        candidates.append(Path(self.rc["output_dir"]) / "stage_c" / "predictor.pt")
        for c in candidates:
            if c.exists():
                return c
        return None

    # -- batch conditioning helpers ------------------------------------------

    def _record_embedding(self, text: str) -> np.ndarray:
        """Deterministic pseudo-embedding per sub-task text (VLM encoder TODO server)."""
        if text not in self._emb_cache:
            self._emb_cache[text] = synthetic_subtask_embedding(
                text, dim=self.rc["subtask_dim"], seed=self.rc["seed"]
            )
        return self._emb_cache[text]

    def _record_env(self, rec: ReferenceRecord) -> np.ndarray:
        """Deterministic per-record J0 envelope summary (mock proxy; TODO tracker wiring)."""
        key = (rec.trajectory_id, rec.subtask_index)
        if key not in self._env_cache:
            seed = (zlib.crc32(f"{rec.trajectory_id}|{rec.subtask_index}".encode()) ^ (self.rc["seed"] & 0xFFFFFFFF)) & 0xFFFFFFFF
            self._env_cache[key] = np.random.default_rng(seed).normal(size=self.rc["env_dim"])
        return self._env_cache[key]

    def _to_t(self, arr: np.ndarray) -> "torch.Tensor":
        """float64 numpy → float32 CPU tensor (CPU training; DDP via BaseTrainer later)."""
        return torch.as_tensor(np.asarray(arr, dtype=np.float64), dtype=torch.float32)

    def _sample_records(self, batch_size: int) -> list[ReferenceRecord]:
        """Sample a batch, boosting repaired goals' records (RAG-4 sampling side)."""
        weights = np.array(
            [self.repair_buffer.weight_multiplier(r.z_boundary) for r in self.records],
            dtype=np.float64,
        )
        idx = weighted_sample_indices(weights, batch_size, self.rng)
        return [self.records[int(i)] for i in idx]

    # -- one epoch ------------------------------------------------------------

    def _monitor_due(self, epoch: int, epochs: int) -> bool:
        """Monitoring cadence: every ``rag.monitor_every`` epochs + always the final epoch."""
        return (epoch + 1) % self.rc["monitor_every"] == 0 or epoch == epochs - 1

    def train_epoch(self, epoch: int, epochs: int) -> dict:
        """Run one RAG epoch and return its loss/monitor record.

        Args:
            epoch: Zero-based epoch index.
            epochs: Total epoch count (final-epoch monitoring trigger).

        Returns:
            Dict with per-term float losses (None when a term is inactive) and
            an optional ``"monitor"`` collapse report.
        """
        rc = self.rc
        sched = warmup_schedule(epoch, rc["warmup_epochs"], rc["lambda_gan"])
        batch_recs = self._sample_records(rc["batch_size"])
        b = len(batch_recs)

        z_t = self._to_t(np.stack([r.z_context for r in batch_recs]))
        emb = self._to_t(np.stack([self._record_embedding(r.subtask_text) for r in batch_recs]))
        env = self._to_t(np.stack([self._record_env(r) for r in batch_recs]))
        cond = {"z_t": z_t, "subtask_emb": emb, "env": env}

        # --- RAG-1: reference FM with multi-reference sampling (§7.2 RAG-1) ---
        g1 = self._to_t(np.stack([
            sample_multi_reference(self.records, r.subtask_text, self.rng) for r in batch_recs
        ]))
        loss_fm = self.lgf.fm_loss(g1, z_t, emb, env)

        # --- differentiable goal estimate for RAG-2/3/5 (one-step Euler, §5.7) ---
        g_hat, self._rag2_mode = _one_step_goal_estimate(self.lgf, z_t, emb, env)

        # --- RAG-2: InfoNCE contrastive (§7.2) ---
        positives_np = np.stack([
            sample_positive_reference(self.records, r, self.rng)[0] for r in batch_recs
        ])
        negatives_np, _ = build_negative_pool(
            self.records, batch_recs, self.rng,
            n_neg=rc["n_negatives"],
            off_manifold_frac=rc["neg_off_manifold_frac"],
            noise_std=self.bank_noise_std,
        )
        loss_rag2_per = _infonce_loss_torch(
            g_hat, self._to_t(positives_np), self._to_t(negatives_np), rc["info_nce_tau"],
            per_sample=True,
        )

        # --- RAG-3: predictor consistency (frozen P + inverse head; §7.2) ---
        loss_rag3_per = None
        pred_mean = None
        if self.rag3_enabled:
            a_hat = self.q_omega(g_hat, z_t)  # (B, action_dim)
            pred = self.predictor.rollout(z0=z_t, actions=a_hat.unsqueeze(1), steps=1)  # (B, M, 1, P, d)
            pred_mean = pred.mean(dim=1)[:, 0]  # head-mean single-step prediction (B, P, d)
            loss_rag3_per = _latent_distance_torch(pred_mean, g_hat)

        # --- RAG-4: energy-rank weighting (+ repair feedback via sampling) ---
        weights = None
        if self.rag3_enabled and pred_mean is not None:
            with torch.no_grad():
                energies = self.energy_fn(
                    pred_mean.detach(), g_hat.detach(),
                    torch.ones(b, 1, rc["num_patches"], device=z_t.device, dtype=torch.float32),
                    None, None, None,  # positional call per §5.1; uniform single region (Prop 0)
                )
            weights_np = energy_rank_weights(
                energies.cpu().numpy().astype(np.float64),
                repair_flags=self.repair_buffer.repair_flags([r.z_boundary for r in batch_recs]),
                repair_feedback_weight=rc["repair_feedback_weight"],
                rank_alpha=rc["energy_rank_alpha"],
            )
            weights = torch.as_tensor(weights_np, dtype=torch.float32)

        def _weighted_mean(per: "torch.Tensor") -> "torch.Tensor":
            """Weighted per-sample mean (uniform when RAG-4 weights are off)."""
            if weights is None:
                return per.mean()
            return (weights * per).sum() / weights.sum().clamp(min=1e-12)

        loss_rag2 = _weighted_mean(loss_rag2_per)
        loss_rag3 = _weighted_mean(loss_rag3_per) if loss_rag3_per is not None else None

        # --- RAG-5: hinge discriminator, post warm-up only (§7.2 排程) ---
        loss_d = None
        loss_g = None
        if sched["rag5_active"]:
            real = self._to_t(positives_np)  # context-matched same-sub-task refs (§7.2 RAG-5)
            with torch.no_grad():
                fake = g_hat.detach()
            loss_d = self.disc.d_loss(real, fake, cond)
            self.opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            self.opt_d.step()  # D updated before the G total (residual D grads from g_loss are zeroed next epoch)
            loss_g = self.disc.g_loss(g_hat, cond)  # differentiable into LGF

        total = loss_fm + loss_rag2
        if loss_rag3 is not None:
            total = total + rc["predictor_consistency_weight"] * loss_rag3
        if loss_g is not None:
            total = total + sched["lambda_gan"] * loss_g

        self.opt_g.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.opt_g.param_groups[0]["params"], 1.0)
        self.opt_g.step()

        out: dict[str, Any] = {
            "epoch": epoch,
            "phase": sched["phase"],
            "rag1_fm": float(loss_fm.detach().cpu()),
            "rag2_infonce": float(loss_rag2.detach().cpu()),
            "rag3_consistency": float(loss_rag3.detach().cpu()) if loss_rag3 is not None else None,
            "rag5_d": float(loss_d.detach().cpu()) if loss_d is not None else None,
            "rag5_g": float(loss_g.detach().cpu()) if loss_g is not None else None,
            "total": float(total.detach().cpu()),
            "weight_mean": float(weights.mean().cpu()) if weights is not None else 1.0,
        }

        # --- collapse monitoring (§7.2 三重监控) ---
        if self._monitor_due(epoch, epochs):
            with torch.no_grad():
                goals = self.lgf.sample_goals(z_t, emb, env, J=rc["lgf_j"], steps=rc["lgf_steps"])
                gen_np = goals.cpu().numpy().reshape(-1, rc["num_patches"], rc["patch_dim"])
                if sched["rag5_active"]:
                    d_real = self.disc(real, cond).cpu().numpy()
                    d_fake = self.disc(fake, cond).cpu().numpy()
                else:
                    d_real = d_fake = None
            report = collapse_monitor_report(
                gen_np, self._bank_array, d_real, d_fake,
                auc_history=self._auc_history, r4_max=rc["r4_max"],
            )
            if report.get("r4_auc_current") is not None:
                self._auc_history.append(float(report["r4_auc_current"]))
            report["epoch"] = epoch
            self._last_monitor = report
            self._monitor_events += 1
            out["monitor"] = report
        return out

    # -- full run ---------------------------------------------------------------

    def run(self) -> dict:
        """Train all epochs; save checkpoint + metrics; return the §4.13 summary.

        Returns:
            Summary dict: per-term mean/final losses, schedule info, RAG-2
            mode, RAG-4 stats, collapse-monitor history (last report),
            checkpoint path, MetricsLogger path, param counts, MOCK label.
        """
        from jaguar.utils import count_parameters, save_checkpoint

        epochs = self.rc["epochs"]
        keys = ("rag1_fm", "rag2_infonce", "rag3_consistency", "rag5_d", "rag5_g", "total")
        hist: dict[str, list[float]] = {k: [] for k in keys}
        last: dict[str, Any] = {}
        for epoch in range(epochs):
            out = self.train_epoch(epoch, epochs)
            last = out
            for k in keys:
                if out.get(k) is not None:
                    hist[k].append(float(out[k]))
            self.metrics.log(
                epoch,
                **{k: float(v) for k, v in out.items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
            )

        save_checkpoint(
            self.checkpoint_path,
            {
                "lgf": self.lgf.state_dict(),
                "discriminator": self.disc.state_dict(),
                "inverse_head": self.q_omega.state_dict() if self.q_omega is not None else None,
                "epoch": epochs - 1,
            },
            metadata={
                "stage": "stage_d_rag",
                "mock": self.mock,
                "label": MOCK_LABEL if self.mock else None,
                "config": {k: self.rc[k] for k in ("warmup_epochs", "lambda_gan", "info_nce_tau",
                                                   "neg_off_manifold_frac", "predictor_consistency_weight",
                                                   "repair_feedback_weight", "monitor_every", "epochs", "lr")},
            },
        )

        try:  # lazy probe (§4.13 sibling note) — availability report only
            from jaguar.training.common import BaseTrainer  # noqa: F401

            base_trainer = "available (probe only — self-contained loop until API frozen)"
        except ImportError:
            base_trainer = "unavailable (self-contained loop)"

        summary: dict[str, Any] = {
            "stage": "stage_d_rag",
            "phase": "rag",
            "mock": self.mock,
            "label": MOCK_LABEL if self.mock else None,
            "epochs": epochs,
            "losses": {k: (float(np.mean(v)) if v else None) for k, v in hist.items()},
            "final_losses": {k: last.get(k) for k in keys},
            "schedule": {
                "warmup_epochs": self.rc["warmup_epochs"],
                "lambda_gan": self.rc["lambda_gan"],
                "gan_active_epochs": len(hist["rag5_g"]),
                "phases": {"warmup": self.rc["warmup_epochs"], "gan": max(epochs - self.rc["warmup_epochs"], 0)},
            },
            "rag2_mode": self._rag2_mode,
            "rag3_enabled": self.rag3_enabled,
            "rag4": {
                "energy_ranking": bool(self.rag3_enabled),
                "repair_feedback_weight": self.rc["repair_feedback_weight"],
                "repaired_noted": len(self.repair_buffer),
                "bank_noise_std": self.bank_noise_std,
            },
            "monitor": {
                "events": self._monitor_events,
                "monitor_every": self.rc["monitor_every"],
                "last_report": self._last_monitor,
                "auc_history": list(self._auc_history),
            },
            "bank": {"source": self.bank_source, "n_records": len(self.records)},
            "params": {
                "lgf": count_parameters(self.lgf),
                "discriminator": count_parameters(self.disc),
                "inverse_head": count_parameters(self.q_omega) if self.q_omega is not None else 0,
            },
            "base_trainer": base_trainer,
            "checkpoint": str(self.checkpoint_path),
            "metrics_path": str(self.metrics.path),
            "subtask_embeddings": "deterministic pseudo-embedding (VLM encoder integration TODO server)",
        }
        return summary


# ---------------------------------------------------------------------------
# contract entry point (INTERFACES §4.13)
# ---------------------------------------------------------------------------


def _apply_overrides(cfg: Any, overrides: dict) -> Any:
    """Apply dotted-key overrides to a config without mutating the caller's object for dicts.

    Args:
        cfg: Config object or nested dict.
        overrides: Dotted key → value mapping (e.g. ``{"training.epochs": 2}``).

    Returns:
        The config with overrides applied (Config objects are mutated in
        place; dicts are deep-copied first).
    """
    if not overrides:
        return cfg
    if hasattr(cfg, "set"):
        for key, value in overrides.items():
            cfg.set(key, value)
        return cfg
    import copy as _copy

    out = _copy.deepcopy(dict(cfg))
    for key, value in overrides.items():
        parts = key.split(".")
        node = out
        for part in parts[:-1]:
            if not isinstance(node.get(part), dict):
                node[part] = {}
            node = node[part]
        node[parts[-1]] = value
    return out


def stage_d_rag_run(cfg: Any, mock: bool = False, **overrides: Any) -> dict:
    """Stage D phase 2 entry point — RAG training for the LGF (§4.13 contract).

    ``scripts/run_stage_d.py --phase rag`` calls this with the merged config;
    ``--phase rag --mock`` runs the MOCK synthetic pipeline check.

    Args:
        cfg: Merged config (``jaguar.config.Config`` or nested dict).
        mock: MOCK pipeline-check mode (tiny dims + synthetic bank + directly
            constructed predictor; labeled, not research results).
        **overrides: Dotted config overrides (e.g. ``training.epochs=2``).
            Two non-config kwargs are popped before cfg application:
            ``repaired_goals`` (list of ``(P, d)`` arrays seeding the RAG-4
            repair-feedback buffer) and ``bank`` (pre-built ReferenceBank).

    Returns:
        Summary dict (losses, checkpoint path, MetricsLogger path, schedule,
            monitor history, MOCK label — see :meth:`RAGTrainer.run`).

    Raises:
        RuntimeError: If torch is unavailable (server-side training).
        ValueError: On invalid config or a missing bank in real mode.
    """
    repaired_goals = overrides.pop("repaired_goals", None)
    bank = overrides.pop("bank", None)
    cfg = _apply_overrides(cfg, overrides)
    trainer = RAGTrainer(cfg, mock=mock, bank=bank, repaired_goals=repaired_goals)
    return trainer.run()