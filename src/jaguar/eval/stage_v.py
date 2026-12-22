"""Stage V: subgoal latent validity gate experiment (proposal §8.14).

Stage V is the FIRST experiment stage and a hard gate: if it fails, the rest
of the experiment plan (A1–A14, the 720-trial evaluation, real-robot work)
is paused and the pre-registered failure decision tree applies (§8.14).

Layers implemented here (Wave 1, no J1 required):
- **V.1** distributional checks — delegates to the SVP suite
  (:mod:`jaguar.eval.svp_metrics`, M1/M2/M6/M7).
- **V.1b** reference-level primary audit — R1–R4 against Stage S held-out
  reference latents (quantitative, human-free, no reconstruction).
- **V.2** human-audit protocol export — OOD sampling sheet (n=50 per
  checkpoint), shuffled-goal negative control (satisfaction ≤ 0.30
  criterion), and the κ≥0.7 annotation protocol sheet.
- **G1/G2 gates** — :func:`gate_evaluation` compares results against the
  pre-registered thresholds and emits decision-tree routing strings.

Pre-registration discipline (§8.11/§8.14): every threshold in
:data:`PREREGISTERED` is a 【目標】 placeholder pending pilot calibration.
Every consumer of these thresholds MUST carry the
``"[TARGET] pending pilot calibration"`` status flag, and unmet thresholds
are NEVER reported as passed — negative results are reported honestly.

Pure numpy: no torch anywhere (metrics never need gradients; the
discriminator's torch ``auc()`` delegates to the same ``rank_auc``
convention in :mod:`jaguar.eval.svp_metrics`).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Union

import numpy as np

from .svp_metrics import (
    m1_manifold_nn,
    m2_demo_match,
    m6_diversity_coverage,
    m7_condition_sensitivity,
    paired_latent_distances,
    rank_auc,
)

__all__ = [
    "PREREGISTERED",
    "TARGET_STATUS",
    "r1_reference_distance_rate",
    "r2_rank_test",
    "r3_info_nce_accuracy",
    "r4_discriminator_auc",
    "gate_evaluation",
    "StageValidator",
]

# Pre-registered thresholds (§8.14 V.1b / V.2). 【目標】 — these are targets
# pending pilot calibration; they must be locked after the pilot run and the
# lock recorded in the repo README with a timestamp (§8.11 pre-registration
# discipline, Risk R6).
PREREGISTERED: Dict[str, float] = {
    "r1_min": 0.70,
    "r2_min": 0.50,
    "r3_min": 0.80,
    "r4_max": 0.65,
    "neg_control_max": 0.30,
}

# Mandatory honest flag carried by every threshold consumer (§8.11).
TARGET_STATUS = "[TARGET] pending pilot calibration"


def _as_pxd(a: Any, name: str) -> np.ndarray:
    """Coerce to float64 ``(n, P, d)``.

    Args:
        a: Input array-like.
        name: Argument name for error messages.

    Returns:
        ``(n, P, d)`` float64 array.

    Raises:
        ValueError: If ``a`` is not 3-D.
    """
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"{name} must be (n, P, d), got ndim={arr.ndim} shape={arr.shape}")
    return arr


def _as_pjxd(a: Any, name: str) -> np.ndarray:
    """Coerce to float64 ``(n, J, P, d)``.

    Args:
        a: Input array-like.
        name: Argument name for error messages.

    Returns:
        ``(n, J, P, d)`` float64 array.

    Raises:
        ValueError: If ``a`` is not 4-D.
    """
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim != 4:
        raise ValueError(f"{name} must be (n, J, P, d), got ndim={arr.ndim} shape={arr.shape}")
    return arr


def _patch_weights(region_weights: Optional[np.ndarray], p: int) -> Optional[np.ndarray]:
    """Normalize region weights to a single ``(P,)`` per-patch weight vector.

    Accepts ``None`` (uniform), ``(P,)`` (used as-is), or ``(R, P)``
    (per-region soft masks; each region normalized, then averaged over
    regions). The result is the patch-weight vector for the §2
    region-aware distance convention.

    Args:
        region_weights: Weights or ``None``.
        p: Patch count the weights must be compatible with.

    Returns:
        ``(P,)`` weight vector or ``None``.

    Raises:
        ValueError: On incompatible shapes or degenerate weights.
    """
    if region_weights is None:
        return None
    w = np.asarray(region_weights, dtype=np.float64)
    if w.ndim == 1:
        if w.shape != (p,):
            raise ValueError(f"region_weights must be ({p},) or (R, {p}), got {w.shape}")
        if w.mean() <= 0.0:
            raise ValueError("region_weights must not be all zero")
        return w
    if w.ndim == 2:
        if w.shape[1] != p:
            raise ValueError(f"region_weights must be (R, {p}), got {w.shape}")
        norms = w.sum(axis=1, keepdims=True)
        if np.any(norms <= 0.0):
            raise ValueError("each region's weights must sum to a positive value")
        return (w / norms).mean(axis=0)
    raise ValueError(f"region_weights must be 1-D or 2-D, got ndim={w.ndim}")


# ---------------------------------------------------------------------------
# V.1b reference-level primary audit (R1–R4)
# ---------------------------------------------------------------------------


def r1_reference_distance_rate(
    gen: np.ndarray,
    held_out_refs: np.ndarray,
    sigma_demo: Union[np.ndarray, float],
    region_weights: Optional[np.ndarray] = None,
) -> float:
    """R1 reference distance rate: paired within-1σ_demo fraction (§8.14 V.1b).

    For each paired ``(gen[i], held_out_refs[i])`` the region-aware latent
    distance (§2 convention) must be ≤ ``sigma_demo[i]`` (the between-demo
    variability of the same sub-task type), where a scalar ``sigma_demo`` is
    broadcast to all pairs. Target ≥ 0.70 — 【目標】 pending pilot
    calibration.

    Args:
        gen: ``(n, P, d)`` LGF-generated goal latents.
        held_out_refs: ``(n, P, d)`` Stage S held-out reference latents
            (paired by index with ``gen``).
        sigma_demo: ``(n,)`` per-pair σ_demo, or a scalar broadcast to all
            pairs.
        region_weights: Optional ``(P,)`` or ``(R, P)`` region weights.

    Returns:
        Fraction of pairs within 1σ_demo, in ``[0, 1]``.

    Raises:
        ValueError: On shape mismatch, empty input, or negative σ_demo.
    """
    G = _as_pxd(gen, "gen")
    R = _as_pxd(held_out_refs, "held_out_refs")
    if G.shape != R.shape:
        raise ValueError(f"r1: gen and held_out_refs shape mismatch {G.shape} vs {R.shape}")
    n = G.shape[0]
    if n == 0:
        raise ValueError("r1: empty input")
    sigma = np.asarray(sigma_demo, dtype=np.float64)
    if sigma.ndim == 0:
        sigma = np.full(n, float(sigma))
    elif sigma.shape != (n,):
        raise ValueError(f"r1: sigma_demo must be scalar or ({n},), got {sigma.shape}")
    if np.any(sigma < 0.0) or not np.isfinite(sigma).all():
        raise ValueError("r1: sigma_demo must be finite and non-negative")
    w = _patch_weights(region_weights, G.shape[1])
    dists = paired_latent_distances(G, R, region_weights=w)
    return float(np.mean(dists <= sigma))


def r2_rank_test(
    true_refs: np.ndarray,
    gen_goals: np.ndarray,
    region_weights: Optional[np.ndarray] = None,
) -> float:
    """R2 rank test: true reference top-1 among J generated samples (§8.14).

    Operationalization (the audit signature carries no sub-task labels): the
    harness designates slot 0 of ``gen_goals[i]`` as the injected true
    reference (the known-answer protocol places the reference first among the
    J LGF samples); slots 1..J−1 act as distractors. For each i, the J
    candidates are ranked by region-aware similarity to ``true_refs[i]``
    (similarity = −latent distance, §2 convention). Success iff the injected
    candidate ranks top-1, ties counting as top-1 (lenient convention,
    documented — an exact reference match at distance 0 always wins).

    A genuine (non-copy) slot-0 candidate turns this into the real §8.14
    rank test: same-sub-task samples must be retrieved closer to the
    reference than distractors. Random baseline: 1/J (J=8 → 12.5%);
    pre-registered target ≥ 0.50 — 【目標】 pending pilot calibration.

    Args:
        true_refs: ``(n, P, d)`` held-out true reference latents.
        gen_goals: ``(n, J, P, d)`` J candidates per reference; slot 0 is
            the designated true match (J >= 1).
        region_weights: Optional ``(P,)`` or ``(R, P)`` region weights.

    Returns:
        Fraction of references whose designated match ranks top-1.

    Raises:
        ValueError: On shape mismatch or empty input.
    """
    T = _as_pxd(true_refs, "true_refs")
    G = _as_pjxd(gen_goals, "gen_goals")
    if T.shape[0] != G.shape[0]:
        raise ValueError(f"r2: true_refs/gen_goals n mismatch {T.shape[0]} vs {G.shape[0]}")
    if T.shape[1:] != G.shape[2:]:
        raise ValueError(f"r2: (P, d) mismatch {T.shape[1:]} vs {G.shape[2:]}")
    if G.shape[1] < 1:
        raise ValueError("r2: gen_goals must have at least 1 candidate (J >= 1)")
    n = T.shape[0]
    if n == 0:
        raise ValueError("r2: empty input")
    w = _patch_weights(region_weights, T.shape[1])
    # (n, J, P, d) vs (n, 1, P, d) broadcast → per-candidate distances (n, J)
    diff = G - T[:, None, :, :]
    pd = np.linalg.norm(diff, axis=-1)  # (n, J, P)
    if w is not None:
        dists = (pd * w).mean(axis=-1) / w.mean()
    else:
        dists = pd.mean(axis=-1)  # (n, J)
    # Top-1 with lenient ties: the designated slot (0) attains the minimum.
    top1 = dists[:, 0] <= dists.min(axis=1)
    return float(np.mean(top1))


def r3_info_nce_accuracy(
    gen: np.ndarray,
    positives: np.ndarray,
    negatives: np.ndarray,
) -> float:
    """R3 InfoNCE separability accuracy (§8.14 V.1b).

    Fraction of generated goals whose similarity to their positive reference
    strictly exceeds similarity to *every* negative (similarity = −latent
    distance, §2 convention). Target ≥ 0.80 — 【目標】 pending pilot
    calibration; low R3 routes to raising the RAG-2 contrastive weight
    (§8.14 decision tree).

    Args:
        gen: ``(n, P, d)`` generated goal latents (anchors).
        positives: ``(n, P, d)`` same-sub-task reference positives (paired).
        negatives: ``(n, k, P, d)`` other-sub-task / off-manifold negatives,
            ``k >= 1``.

    Returns:
        Fraction of anchors with positive strictly closer than all negatives.

    Raises:
        ValueError: On shape mismatch, empty input, or ``k < 1``.
    """
    G = _as_pxd(gen, "gen")
    P = _as_pxd(positives, "positives")
    N = np.asarray(negatives, dtype=np.float64)
    if N.ndim != 4:
        raise ValueError(f"r3: negatives must be (n, k, P, d), got ndim={N.ndim}")
    if G.shape != P.shape:
        raise ValueError(f"r3: gen/positives shape mismatch {G.shape} vs {P.shape}")
    if N.shape[0] != G.shape[0] or N.shape[2:] != G.shape[1:]:
        raise ValueError(f"r3: negatives shape incompatible with gen {G.shape}")
    if N.shape[1] < 1:
        raise ValueError("r3: negatives must have k >= 1")
    if G.shape[0] == 0:
        raise ValueError("r3: empty input")
    d_pos = paired_latent_distances(G, P)  # (n,)
    # (n, k) distances from each anchor to its negatives.
    diff = N - G[:, None, :, :]
    pd = np.linalg.norm(diff, axis=-1)  # (n, k, P)
    d_neg = pd.mean(axis=-1)  # (n, k)
    success = d_pos[:, None] < d_neg  # strict separation per negative
    return float(np.all(success, axis=1).mean())


def r4_discriminator_auc(scores_real: np.ndarray, scores_fake: np.ndarray) -> float:
    """R4 discriminator AUC (held-out real vs generated), §8.14 V.1b.

    Delegates to the canonical :func:`jaguar.eval.svp_metrics.rank_auc`
    convention (the discriminator's torch ``auc()`` uses the same definition).
    Target ≤ 0.65 (≈ indistinguishable) — 【目標】 pending pilot calibration;
    AUC → 1.0 means the generated distribution is detectably fake.

    Args:
        scores_real: ``(n,)`` discriminator scores on held-out real latents.
        scores_fake: ``(m,)`` discriminator scores on generated latents.

    Returns:
        AUC in ``[0, 1]``.

    Raises:
        ValueError: Propagated from :func:`rank_auc` on empty input.
    """
    return rank_auc(np.asarray(scores_real, dtype=np.float64).ravel(),
                    np.asarray(scores_fake, dtype=np.float64).ravel())


# ---------------------------------------------------------------------------
# G1/G2 gates + decision tree (§8.14)
# ---------------------------------------------------------------------------


def _extract_results(results: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    """Pull R1–R4 and the negative-control satisfaction rate out of results.

    Accepts flat keys (``r1``..``r4``, ``neg_control``) and the nested
    shapes produced by :meth:`StageValidator.v1b` /
    :meth:`StageValidator.v2_export` (``results["v1b"]["r1"]``,
    ``results["v2"]["negative_control"]["satisfaction_rate"]``).

    Args:
        results: Aggregated results mapping.

    Returns:
        Dict with keys ``r1``, ``r2``, ``r3``, ``r4``, ``neg_control`` —
        values are floats or ``None`` when not evaluated.
    """
    out: Dict[str, Optional[float]] = {k: None for k in ("r1", "r2", "r3", "r4", "neg_control")}
    v1b = results.get("v1b") if isinstance(results.get("v1b"), Mapping) else {}
    v2 = results.get("v2") if isinstance(results.get("v2"), Mapping) else {}
    neg = v2.get("negative_control") if isinstance(v2.get("negative_control"), Mapping) else {}
    for key in ("r1", "r2", "r3", "r4"):
        for source in (results, v1b):
            if source.get(key) is not None:
                out[key] = float(source[key])
                break
    nc = results.get("neg_control", neg.get("satisfaction_rate"))
    if nc is not None:
        out["neg_control"] = float(nc)
    return out


def gate_evaluation(
    results: Mapping[str, Any],
    thresholds: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """G1/G2 gate evaluation against pre-registered thresholds (§8.14).

    G1 (Wave 1) passes iff R1 ≥ ``r1_min``, R2 ≥ ``r2_min``, R3 ≥
    ``r3_min``, R4 ≤ ``r4_max`` (all evaluated — missing metrics never count
    as passed) and the V.2 negative-control satisfaction ≤
    ``neg_control_max``. G2 (Wave 2) requires the sim harness (V.3 GFS +
    V.4 calibration) and is reported honestly as not evaluated here.

    On failure, pre-registered decision-tree routing strings (§8.14) are
    emitted: R1 low → check Stage S segmentation quality FIRST, then RAG
    training; R3 low → raise the RAG-2 contrastive weight; V.2 failure →
    OOD extrapolation weak → raise fallback weights; plus the D-shortcut
    cross-check flag when D-AUC and R1/R2 disagree.

    Args:
        results: Mapping with ``r1``..``r4`` / ``neg_control`` (flat or
            nested under ``v1b`` / ``v2``).
        thresholds: Optional threshold override (defaults to
            :data:`PREREGISTERED`).

    Returns:
        Dict with ``G1``, ``G2``, ``decision_tree``, ``status`` —
        ``status`` is always ``"[TARGET] pending pilot calibration"``.
        Unmet thresholds are reported as ``pass: false`` with reasons,
        never as passed.
    """
    th = dict(PREREGISTERED)
    if thresholds is not None:
        th.update({k: float(v) for k, v in thresholds.items()})
    vals = _extract_results(results)

    checks: Dict[str, Any] = {}
    g1_pass = True
    reasons: list[str] = []

    def _check(name: str, value: Optional[float], target: str, ok: bool) -> None:
        nonlocal g1_pass
        checks[name] = {
            "value": value,
            "target": target,
            "evaluated": value is not None,
            "pass": bool(ok) if value is not None else False,
        }
        if value is None:
            g1_pass = False
            reasons.append(f"{name} not evaluated — cannot claim pass (honest reporting, §8.11)")
        elif not ok:
            g1_pass = False
            reasons.append(f"{name} {value:.4f} fails {target}")

    _check("r1", vals["r1"], f">= {th['r1_min']}",
           vals["r1"] is not None and vals["r1"] >= th["r1_min"])
    _check("r2", vals["r2"], f">= {th['r2_min']}",
           vals["r2"] is not None and vals["r2"] >= th["r2_min"])
    _check("r3", vals["r3"], f">= {th['r3_min']}",
           vals["r3"] is not None and vals["r3"] >= th["r3_min"])
    _check("r4", vals["r4"], f"<= {th['r4_max']}",
           vals["r4"] is not None and vals["r4"] <= th["r4_max"])

    # V.2 negative control (human satisfaction on shuffled goals).
    nc = vals["neg_control"]
    nc_ok = nc is not None and nc <= th["neg_control_max"]
    checks["neg_control"] = {
        "value": nc,
        "target": f"<= {th['neg_control_max']}",
        "evaluated": nc is not None,
        "pass": bool(nc_ok),
    }
    if nc is None:
        g1_pass = False
        reasons.append("V.2 negative control not evaluated — G1 cannot pass without it")
    elif not nc_ok:
        g1_pass = False
        reasons.append(f"neg_control {nc:.4f} fails <= {th['neg_control_max']}")

    # Pre-registered failure decision tree (§8.14).
    tree: list[str] = []
    if vals["r1"] is not None and vals["r1"] < th["r1_min"]:
        tree.append(
            "R1 low → FIRST check Stage S segmentation quality (boundary P/R, κ), "
            "THEN check RAG training (reference sampling/augmentation/contrastive weight)"
        )
    if vals["r2"] is not None and vals["r2"] < th["r2_min"]:
        tree.append(
            "R2 low → check RAG-1 reference FM coverage and LGF sampling diversity "
            "(mode collapse suspected; cross-check M6 coverage)"
        )
    if vals["r3"] is not None and vals["r3"] < th["r3_min"]:
        tree.append("R3 low → RAG-2 contrastive weight insufficient → raise InfoNCE weight / add hard negatives")
    if vals["r4"] is not None and vals["r4"] > th["r4_max"]:
        tree.append(
            "R4 high → generated distribution detectably fake → check mode collapse "
            "(M6 coverage / D score saturation) and retrain RAG-5 discriminator"
        )
    if nc is not None and nc > th["neg_control_max"]:
        tree.append(
            "V.2 fail → semantic misalignment concentrated in novel scenes (OOD "
            "extrapolation weak, known) → raise fallback-chain weights (retrieval/pixel), fix grounding"
        )
    # Cross-check discipline (§8.14 V.1b): D says "real" but reference-level
    # audit says otherwise → D may have learned a shortcut.
    if (
        vals["r4"] is not None
        and vals["r4"] <= th["r4_max"]
        and (
            (vals["r1"] is not None and vals["r1"] < th["r1_min"])
            or (vals["r2"] is not None and vals["r2"] < th["r2_min"])
        )
    ):
        tree.append(
            "cross-check flag: D-AUC says 'real' but R1/R2 reference audit fails → "
            "D may have learned a shortcut; investigate before concluding"
        )
    if not g1_pass:
        tree.append(
            "G1 fail → diagnose per-metric above; if still failing after repair → "
            "Pivot decision point: retrieval/pixel goal route, J1 continues with "
            "oracle goals for attribution, main N1 claim paused (§8.14)"
        )

    return {
        "G1": {
            "pass": bool(g1_pass),
            "checks": checks,
            "reasons": reasons,
            "wave": "Wave 1 (V.1 + V.1b + V.2)",
        },
        "G2": {
            "pass": None,
            "evaluated": False,
            "note": (
                "G2 (Wave 2: V.3 GFS + sim-render + V.4 calibration) requires the "
                "simulation harness — not evaluated in this pure-numpy module "
                "(M3/M4 stubs); honest reporting: unevaluated ≠ passed"
            ),
        },
        "decision_tree": tree,
        "thresholds": {**th, "flag": TARGET_STATUS},
        "status": TARGET_STATUS,
    }


# ---------------------------------------------------------------------------
# StageValidator
# ---------------------------------------------------------------------------


def _cfg_get(cfg: Any, dotted: str, default: Any) -> Any:
    """Read a dotted config key from ``None`` / dict / jaguar ``Config``.

    Args:
        cfg: Config object, nested dict, or ``None``.
        dotted: Dot-separated key path, e.g. ``"stage_v.r1_min"``.
        default: Value returned when the path is absent.

    Returns:
        The resolved value or ``default``.
    """
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        node: Any = cfg
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node
    getter = getattr(cfg, "get", None)
    if callable(getter):
        return getter(dotted, default)
    return default


class StageValidator:
    """Stage V validator: V.1 suite, V.1b R1–R4, V.2 protocol export, report.

    All thresholds default to :data:`PREREGISTERED` and can be overridden via
    the ``stage_v`` config namespace (§3). Every threshold-bearing output
    carries ``status = "[TARGET] pending pilot calibration"`` — pre-registered
    values are targets until the pilot calibration locks them (§8.11).

    Args:
        cfg: Optional config (jaguar ``Config`` or nested dict); reads
            ``stage_v.{r1_min,r2_min,r3_min,r4_max,neg_control_max}``.
    """

    def __init__(self, cfg: Optional[Any] = None):
        self.thresholds: Dict[str, float] = {
            key: float(_cfg_get(cfg, f"stage_v.{key}", default))
            for key, default in PREREGISTERED.items()
        }
        self.cfg = cfg

    # -- V.1 distributional suite -------------------------------------------

    def v1_suite(
        self,
        generated: np.ndarray,
        bank: np.ndarray,
        refs_by_type: Dict[str, np.ndarray],
        sigma_demo: Dict[str, float],
        goals_b: Optional[np.ndarray] = None,
        shift_desc: Any = None,
    ) -> Dict[str, Any]:
        """V.1 distributional checks: SVP M1 / M2 / M6 (+ M7 when paired).

        Calls :func:`jaguar.eval.svp_metrics.m1_manifold_nn`,
        ``m2_demo_match``, ``m6_diversity_coverage`` and (when a
        shifted-condition goal set ``goals_b`` is supplied)
        ``m7_condition_sensitivity``. The §8.14 V.1 pre-registered targets
        (≥90% d_NN ≤ τ_95, M2 ≥70%, M6 coverage ≥80%, M7 ≥90%) are
        【目標】 placeholders reported alongside the measurements — they are
        NOT part of :data:`PREREGISTERED` and never claimed as met.

        Args:
            generated: ``(n, P, d)`` generated goal latents.
            bank: ``(m, P, d)`` held-out achieved-state bank.
            refs_by_type: ``{sub-task type: (m_t, P, d)}`` demo references.
            sigma_demo: ``{sub-task type: float}`` between-demo variability.
            goals_b: Optional ``(n, P, d)`` goals under a shifted condition
                (enables M7; paired by index with ``generated``).
            shift_desc: Optional provenance for the M7 condition shift.

        Returns:
            Dict with ``m1``, ``m2``, ``m6``, ``m7`` (or a skip record),
            ``v1_targets`` (【目標】 flags), and ``status``.
        """
        m1 = m1_manifold_nn(generated, bank)
        m2 = m2_demo_match(generated, refs_by_type, sigma_demo)
        m6 = m6_diversity_coverage(generated, bank)
        if goals_b is None:
            m7: Dict[str, Any] = {
                "region_shift_accuracy": None,
                "skipped": True,
                "reason": "no shifted-condition goal set (goals_b) provided",
            }
        else:
            m7 = m7_condition_sensitivity(generated, goals_b, shift_desc=shift_desc)
        v1_targets = {
            "d_nn_within_tau95_rate_min": {"target": 0.90, "flag": TARGET_STATUS},
            "m2_within_1sigma_rate_min": {"target": 0.70, "flag": TARGET_STATUS},
            "m6_bank_coverage_min": {"target": 0.80, "flag": TARGET_STATUS},
            "m7_region_shift_accuracy_min": {"target": 0.90, "flag": TARGET_STATUS},
            "note": "V.1 targets (§8.14) are 【目標】 pending pilot calibration",
        }
        return {"m1": m1, "m2": m2, "m6": m6, "m7": m7, "v1_targets": v1_targets, "status": TARGET_STATUS}

    # -- V.1b reference-level primary audit ----------------------------------

    def v1b(
        self,
        gen: np.ndarray,
        held_out_refs: np.ndarray,
        sigma_demo: Union[np.ndarray, float],
        gen_goals_J: np.ndarray,
        positives: np.ndarray,
        negatives: np.ndarray,
        scores_real: np.ndarray,
        scores_fake: np.ndarray,
        region_weights: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """V.1b reference-level primary audit: R1–R4 (§8.14).

        Args:
            gen: ``(n, P, d)`` generated goal latents.
            held_out_refs: ``(n, P, d)`` Stage S held-out references (paired
                with ``gen`` for R1; serve as true references for R2).
            sigma_demo: ``(n,)`` or scalar σ_demo for R1.
            gen_goals_J: ``(n, J, P, d)`` J generated samples per reference
                for the R2 rank test.
            positives: ``(n, P, d)`` R3 positives (paired with ``gen``).
            negatives: ``(n, k, P, d)`` R3 negatives (k ≥ 1).
            scores_real: ``(n,)`` held-out discriminator scores (real).
            scores_fake: ``(m,)`` discriminator scores (generated).
            region_weights: Optional ``(P,)`` or ``(R, P)`` region weights.

        Returns:
            Dict with ``r1``..``r4``, ``thresholds`` (carrying the 【目標】
            flag), and ``status``.
        """
        r1 = r1_reference_distance_rate(gen, held_out_refs, sigma_demo, region_weights=region_weights)
        r2 = r2_rank_test(held_out_refs, gen_goals_J, region_weights=region_weights)
        r3 = r3_info_nce_accuracy(gen, positives, negatives)
        r4 = r4_discriminator_auc(scores_real, scores_fake)
        return {
            "r1": r1,
            "r2": r2,
            "r3": r3,
            "r4": r4,
            "thresholds": {**self.thresholds, "flag": TARGET_STATUS},
            "status": TARGET_STATUS,
        }

    # -- V.2 human-audit protocol export -------------------------------------

    def v2_export(self, n_ood: int = 50, seed: int = 0) -> Dict[str, Any]:
        """V.2 protocol export: OOD sheet + negative control + κ protocol.

        Scope (§8.14, v0.10 narrowing): human audit covers only (i) the
        OOD/novel subset (no reference available) — n=50 goals per
        checkpoint, 3 annotators judging "does the NN real image satisfy the
        subgoal" (NN display = real pixels, retrieval not reconstruction) —
        and (ii) Stage S segmentation QC. The shuffled-goal negative control
        keeps the audit honest: human satisfaction on wrong-subtask goals
        must be ≤ 0.30 【目標】, otherwise the audit itself is invalid.

        The sheets are deterministic templates (slot ids derived from
        ``seed``); the training/eval pipeline fills in goal ids and votes.

        Args:
            n_ood: Number of OOD goals to sample per checkpoint (default 50).
            seed: RNG seed for deterministic slot ordering.

        Returns:
            Dict with ``ood_sampling``, ``negative_control``,
            ``annotation_protocol``, and ``status``.
        """
        if n_ood < 1:
            raise ValueError(f"v2_export: n_ood must be >= 1, got {n_ood}")
        rng = np.random.default_rng(seed)
        slot_order = rng.permutation(n_ood)
        ood_entries = [
            {
                "slot": int(slot_order[i]),
                "goal_id": f"ood_{seed}_{int(slot_order[i]):04d}",
                "source": "OOD/novel subset (no held-out reference available)",
                "nn_real_image_shown": True,
                "n_annotators": 3,
                "question": "Does the NN real image satisfy the subgoal? (retrieval display, not reconstruction)",
                "satisfy_votes": None,
            }
            for i in range(n_ood)
        ]
        nc_entries = [
            {
                "slot": int(slot_order[i]),
                "control_goal_id": f"shuffled_{seed}_{int(slot_order[i]):04d}",
                "construction": "goal shuffled across sub-tasks (wrong-subtask negative control)",
                "satisfy_votes": None,
            }
            for i in range(n_ood)
        ]
        return {
            "ood_sampling": {
                "n_goals": int(n_ood),
                "seed": int(seed),
                "entries": ood_entries,
            },
            "negative_control": {
                "criterion_max_satisfaction": float(self.thresholds["neg_control_max"]),
                "criterion_note": (
                    f"human satisfaction on shuffled goals must be <= "
                    f"{self.thresholds['neg_control_max']} 【目標】; if humans call "
                    f"fake goals 'correct', the audit is invalid (§8.14 V.2)"
                ),
                "satisfaction_rate": None,
                "entries": nc_entries,
            },
            "annotation_protocol": {
                "kappa_threshold": 0.7,
                "kappa_note": (
                    "Cohen's κ >= 0.7 【目標】 required for subgoal/segmentation "
                    "annotation agreement; below κ → fallback to human-annotated subset"
                ),
                "annotation_fields": [
                    "goal_id",
                    "annotator_id",
                    "satisfy_vote (0/1)",
                    "confidence",
                    "notes",
                ],
            },
            "status": TARGET_STATUS,
        }

    # -- aggregate report -----------------------------------------------------

    def report(self, results: Mapping[str, Any]) -> Dict[str, Any]:
        """Aggregate report: gate evaluation + honest 【目標】 labeling.

        Runs :func:`gate_evaluation` on the (possibly nested) results and
        attaches the mandatory pre-registration status. Unmet thresholds are
        reported as failures with decision-tree routing; nothing unmet is
        ever labeled passed (§8.11 honesty discipline).

        Args:
            results: Mapping with ``v1`` / ``v1b`` / ``v2`` sections or flat
                ``r1``..``r4`` / ``neg_control`` keys.

        Returns:
            Dict with ``gate``, ``status``, and ``honesty_note``.
        """
        gate = gate_evaluation(results, thresholds=self.thresholds)
        return {
            "gate": gate,
            "status": TARGET_STATUS,
            "honesty_note": (
                "All thresholds are 【目標】 placeholders pending pilot calibration "
                "(§8.11/§8.14); unmet or unevaluated metrics are reported as "
                "failures, never as passed. Negative results are reported honestly."
            ),
        }