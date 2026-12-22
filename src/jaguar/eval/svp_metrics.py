"""SVP metric suite M1–M8: subgoal latent validity verification (proposal §8.13).

Pure numpy — no torch anywhere: metrics never need gradients. The latent
discriminator's torch ``auc()`` (INTERFACES.md §4.5) delegates to the same
``rank_auc`` convention defined here.

Conventions (INTERFACES.md §2):
- ``latent_distance(z1, z2)`` = mean over the P patches of the per-patch L2
  norms (consistent with ``data.segmentation.frame_distances``). The
  region-aware variant multiplies per-patch distances by region weights and
  then averages (normalized weighted mean; uniform weights reduce to the
  plain mean).
- ``rank_auc(pos, neg) = (#{pos>neg} + 0.5·#{tie}) / (n_pos·n_neg)``.

Function names follow INTERFACES.md §4.12. Mapping to the proposal §8.13
metric table: M1→``m1_manifold_nn``, M2→``m2_demo_match``, M3→``m3_gfs_reach``
(stub), energy-reality calibration→``m5_energy_calibration``, M6→
``m6_diversity_coverage``, M7→``m7_condition_sensitivity``, M8→
``m8_progress_monotonicity``; ``m4_sim_render`` is the §8.14 sim-render
audit stub. The proposal's M5 (negative-control discriminability) is covered
by Stage V (R4 + the V.2 negative-control sheet, ``eval/stage_v.py``).

Honesty (proposal §8.11/§8.13): these metrics are evidence, not verdicts;
the thresholds they feed (Stage V gates) are 【目標】/[TARGET] placeholders
pending pilot calibration, and negative results are reported as-is.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

__all__ = [
    "latent_distance",
    "paired_latent_distances",
    "pairwise_latent_distances",
    "rank_auc",
    "m1_manifold_nn",
    "m2_demo_match",
    "m3_gfs_reach",
    "m4_sim_render",
    "m5_energy_calibration",
    "m6_diversity_coverage",
    "m7_condition_sensitivity",
    "m8_progress_monotonicity",
]

# Memory budgets for the distance kernels (float64 elements).
_EXACT_BUDGET = 1 << 23  # exact (n,m,P,d) diff path when within this budget
_A_CHUNK = 32
_B_CHUNK = 256


# ---------------------------------------------------------------------------
# distance kernels (§2 latent_distance convention)
# ---------------------------------------------------------------------------


def _as_pxd(a: Any, name: str) -> np.ndarray:
    """Coerce to a float64 ``(n, P, d)`` array.

    Args:
        a: Input array-like.
        name: Argument name used in error messages.

    Returns:
        ``(n, P, d)`` float64 array.

    Raises:
        ValueError: If ``a`` is not 3-D.
    """
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"{name} must be (n, P, d), got ndim={arr.ndim} shape={arr.shape}")
    return arr


def _resolve_weights(region_weights: np.ndarray | None, p: int) -> np.ndarray | None:
    """Validate and return region weights as a flat float64 ``(P,)`` array.

    Args:
        region_weights: ``(P,)`` weights or ``None``.
        p: Number of patches the weights must match.

    Returns:
        Weight array, or ``None`` when ``region_weights`` is ``None``.

    Raises:
        ValueError: On shape mismatch, non-finite values, or all-zero weights.
    """
    if region_weights is None:
        return None
    w = np.asarray(region_weights, dtype=np.float64).ravel()
    if w.shape != (p,):
        raise ValueError(f"region_weights must be ({p},), got shape {w.shape}")
    if not np.isfinite(w).all():
        raise ValueError("region_weights must be finite")
    if w.mean() <= 0.0:
        raise ValueError("region_weights must not be all zero (non-negative weights expected)")
    return w


def latent_distance(z1: np.ndarray, z2: np.ndarray, region_weights: np.ndarray | None = None) -> float:
    """Patch-latent distance per the §2 convention.

    Mean over the P patches of the per-patch L2 norms. With
    ``region_weights`` the per-patch distances are multiplied by the weights
    and then averaged as a normalized weighted mean
    (``sum(w*d) / sum(w)``); uniform weights reduce to the plain mean.

    Args:
        z1: ``(P, d)`` patch latents.
        z2: ``(P, d)`` patch latents (same shape as ``z1``).
        region_weights: Optional ``(P,)`` region weights (e.g., a grounding
            soft mask Ω_r from ``models.heads.GroundingHead``).

    Returns:
        Scalar distance.

    Raises:
        ValueError: On shape mismatch or invalid weights.
    """
    a = np.asarray(z1, dtype=np.float64)
    b = np.asarray(z2, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        raise ValueError(
            f"latent_distance expects two (P, d) arrays of equal shape, got {a.shape} vs {b.shape}"
        )
    pd = np.linalg.norm(a - b, axis=-1)  # (P,)
    w = _resolve_weights(region_weights, a.shape[0])
    if w is not None:
        return float(np.sum(w * pd) / np.sum(w))
    return float(pd.mean())


def paired_latent_distances(
    a: np.ndarray, b: np.ndarray, region_weights: np.ndarray | None = None
) -> np.ndarray:
    """Element-wise latent distances between two ``(n, P, d)`` arrays.

    Args:
        a: ``(n, P, d)`` latents.
        b: ``(n, P, d)`` latents (same shape as ``a``).
        region_weights: Optional ``(P,)`` region weights (see
            :func:`latent_distance`).

    Returns:
        ``(n,)`` distances.

    Raises:
        ValueError: On shape mismatch or invalid weights.
    """
    A = _as_pxd(a, "a")
    B = _as_pxd(b, "b")
    if A.shape != B.shape:
        raise ValueError(f"paired_latent_distances: shape mismatch {A.shape} vs {B.shape}")
    pd = np.linalg.norm(A - B, axis=-1)  # (n, P)
    w = _resolve_weights(region_weights, A.shape[1])
    if w is not None:
        return (pd * w).mean(axis=-1) / w.mean()
    return pd.mean(axis=-1)


def pairwise_latent_distances(
    a: np.ndarray, b: np.ndarray, region_weights: np.ndarray | None = None
) -> np.ndarray:
    """All-pairs latent distances between ``(n, P, d)`` and ``(m, P, d)``.

    Uses the exact per-patch difference form when the intermediate fits a
    memory budget, otherwise a chunked squared-distance expansion
    (``||a||² + ||b||² − 2 a·b`` per patch). Near-zero distances on the
    chunked path may carry ~1e-7 absolute error from the expansion; callers
    should compare with a tolerance.

    Args:
        a: ``(n, P, d)`` latents.
        b: ``(m, P, d)`` latents (same P and d as ``a``).
        region_weights: Optional ``(P,)`` region weights (see
            :func:`latent_distance`).

    Returns:
        ``(n, m)`` distance matrix.

    Raises:
        ValueError: On incompatible P/d or invalid weights.
    """
    A = _as_pxd(a, "a")
    B = _as_pxd(b, "b")
    if A.shape[1:] != B.shape[1:]:
        raise ValueError(f"pairwise_latent_distances: (P, d) mismatch {A.shape[1:]} vs {B.shape[1:]}")
    n, m, p, dim = A.shape[0], B.shape[0], A.shape[1], A.shape[2]
    w = _resolve_weights(region_weights, p)
    w_mean = float(w.mean()) if w is not None else 1.0
    out = np.empty((n, m), dtype=np.float64)
    if n * m * p * dim <= _EXACT_BUDGET:
        diff = A[:, None, :, :] - B[None, :, :, :]  # (n, m, P, d)
        pd = np.linalg.norm(diff, axis=-1)  # (n, m, P)
        if w is not None:
            pd = pd * w
        out[:] = pd.mean(axis=-1) / w_mean
        return out
    b2 = np.einsum("mpd,mpd->mp", B, B)
    for s in range(0, n, _A_CHUNK):
        Ac = A[s : s + _A_CHUNK]
        a2 = np.einsum("cpd,cpd->cp", Ac, Ac)
        ca = Ac.shape[0]
        for t in range(0, m, _B_CHUNK):
            Bc = B[t : t + _B_CHUNK]
            cb = Bc.shape[0]
            ab = np.einsum("cpd,mpd->cmp", Ac, Bc)
            pd2 = a2[:, None, :] + b2[None, t : t + cb, :] - 2.0 * ab
            pd = np.sqrt(np.clip(pd2, 0.0, None))
            if w is not None:
                pd = pd * w
            out[s : s + ca, t : t + cb] = pd.mean(axis=-1) / w_mean
    return out


# ---------------------------------------------------------------------------
# canonical AUC convention (§2)
# ---------------------------------------------------------------------------


def rank_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Canonical rank AUC (INTERFACES.md §2; shared by Stage V R4 and the
    discriminator's ``auc()``).

    Formula::

        rank_auc(pos, neg) = (#{(i,j) : pos_i > neg_j} + 0.5 · #{(i,j) : pos_i == neg_j})
                             / (n_pos · n_neg)

    i.e., the probability that a random positive scores above a random
    negative, with ties counting as half. 1.0 = perfectly separable,
    0.5 = indistinguishable, 0.0 = perfectly reversed.

    Args:
        pos: ``(n,)`` positive-class scores (e.g., real latents / reachable).
        neg: ``(m,)`` negative-class scores (e.g., generated / unreachable).

    Returns:
        AUC in ``[0, 1]``.

    Raises:
        ValueError: If either array is empty.
    """
    p = np.asarray(pos, dtype=np.float64).ravel()
    q = np.asarray(neg, dtype=np.float64).ravel()
    n, m = p.size, q.size
    if n == 0 or m == 0:
        raise ValueError("rank_auc requires non-empty pos and neg arrays")
    greater = int(np.count_nonzero(p[:, None] > q[None, :]))
    equal = int(np.count_nonzero(p[:, None] == q[None, :]))
    return (greater + 0.5 * equal) / (n * m)


# ---------------------------------------------------------------------------
# M1 — manifold NN distance + τ_95 (§8.13 M1, verifies V1)
# ---------------------------------------------------------------------------


def _real_to_real_tau95(bank: np.ndarray) -> float:
    """95th percentile of real-to-real NN distances within a latent bank.

    Args:
        bank: ``(m, P, d)`` achieved-state latents with ``m >= 2``.

    Returns:
        ``tau_95`` (float).

    Raises:
        ValueError: If the bank has fewer than 2 items.
    """
    m = bank.shape[0]
    if m < 2:
        raise ValueError("bank needs >= 2 references for the real-to-real tau_95 (undefined otherwise)")
    rr = pairwise_latent_distances(bank, bank)
    np.fill_diagonal(rr, np.inf)  # exclude self-matches
    return float(np.percentile(rr.min(axis=1), 95))


def m1_manifold_nn(generated: np.ndarray, bank: np.ndarray) -> Dict[str, Any]:
    """M1 manifold NN distance (proposal §8.13; verifies V1 manifold validity).

    ``d_nn(g)`` = min latent distance (§2 convention) from each generated goal
    to the achieved-state bank. ``tau_95`` = 95th percentile of the
    real-to-real NN distance distribution (each bank item vs. the *other*
    bank items). ``within_tau95_rate`` = fraction of generated goals with
    ``d_nn <= tau_95`` — the quantity the §8.14 V.1 pre-registered target
    (≥90%, 【目標】) is judged on.

    Args:
        generated: ``(n, P, d)`` generated goal latents (``n >= 1``).
        bank: ``(m, P, d)`` held-out achieved-state latent bank (``m >= 2``).

    Returns:
        ``{"d_nn": (n,) array, "tau_95": float, "within_tau95_rate": float}``.

    Raises:
        ValueError: On empty inputs, a bank smaller than 2, or mismatched
            ``(P, d)``.
    """
    gen = _as_pxd(generated, "generated")
    bk = _as_pxd(bank, "bank")
    if gen.shape[0] == 0:
        raise ValueError("m1_manifold_nn: generated is empty")
    if bk.shape[0] < 2:
        raise ValueError("m1_manifold_nn: bank needs >= 2 references")
    if gen.shape[1:] != bk.shape[1:]:
        raise ValueError(f"m1_manifold_nn: (P, d) mismatch {gen.shape[1:]} vs {bk.shape[1:]}")
    d_nn = pairwise_latent_distances(gen, bk).min(axis=1)
    tau_95 = _real_to_real_tau95(bk)
    within = float(np.mean(d_nn <= tau_95))
    return {"d_nn": d_nn, "tau_95": tau_95, "within_tau95_rate": within}


# ---------------------------------------------------------------------------
# M2 — demo match rate (§8.13 M2, verifies V1+V2)
# ---------------------------------------------------------------------------


def m2_demo_match(
    generated: np.ndarray,
    refs_by_type: Dict[str, np.ndarray],
    sigma_demo: Dict[str, float],
) -> Dict[str, Any]:
    """M2 demo match rate: within-1σ_demo per sub-task type + aggregate.

    Concrete definition (the contract signature carries no per-goal type
    labels): each generated goal is assigned to the type of its globally
    nearest reference (ties → the type that appears first in sorted type
    order); a goal *matches* its type when that nearest-reference distance
    is ≤ ``sigma_demo[type]`` — σ_demo being the between-demo variability of
    the same sub-task, so a generated goal should be as typical as "one
    real demo's goal" (§8.13 M2). ``within_1sigma_rate`` is the aggregate
    fraction over all goals; ``per_type`` reports the assigned-goal count
    and within-rate per type (``None`` when a type received no goals).

    Args:
        generated: ``(n, P, d)`` generated goal latents (``n >= 1``).
        refs_by_type: ``{sub-task type: (m_t, P, d)}`` held-out demo
            references; every type must have ``m_t >= 1``.
        sigma_demo: ``{sub-task type: float >= 0}`` between-demo variability
            σ_demo; must cover every key of ``refs_by_type``.

    Returns:
        ``{"within_1sigma_rate": float, "per_type": {type: {"n_assigned": int,
        "within_1sigma_rate": float | None}}}``.

    Raises:
        KeyError: If ``sigma_demo`` lacks a type present in ``refs_by_type``.
        ValueError: On empty inputs or negative σ_demo.
    """
    gen = _as_pxd(generated, "generated")
    if gen.shape[0] == 0:
        raise ValueError("m2_demo_match: generated is empty")
    if not refs_by_type:
        raise ValueError("m2_demo_match: refs_by_type is empty")
    missing = [t for t in refs_by_type if t not in sigma_demo]
    if missing:
        raise KeyError(f"m2_demo_match: sigma_demo missing types {sorted(missing)}")
    types = sorted(refs_by_type)
    stacked, labels = [], []
    for t in types:
        refs = _as_pxd(refs_by_type[t], f"refs_by_type[{t!r}]")
        if refs.shape[0] == 0:
            raise ValueError(f"m2_demo_match: refs_by_type[{t!r}] is empty")
        if refs.shape[1:] != gen.shape[1:]:
            raise ValueError(
                f"m2_demo_match: (P, d) mismatch for type {t!r}: {refs.shape[1:]} vs {gen.shape[1:]}"
            )
        stacked.append(refs)
        labels.extend([t] * refs.shape[0])
        sigma = float(sigma_demo[t])
        if not np.isfinite(sigma) or sigma < 0.0:
            raise ValueError(f"m2_demo_match: sigma_demo[{t!r}] must be a finite non-negative number")
    all_refs = np.concatenate(stacked, axis=0)
    dists = pairwise_latent_distances(gen, all_refs)  # (n, M)
    nearest = np.argmin(dists, axis=1)
    d_min = dists[np.arange(dists.shape[0]), nearest]
    assigned = np.array([labels[j] for j in nearest])
    sigmas = np.array([float(sigma_demo[t]) for t in assigned])
    within = d_min <= sigmas
    per_type: Dict[str, Any] = {}
    for t in types:
        mask = assigned == t
        per_type[t] = {
            "n_assigned": int(mask.sum()),
            "within_1sigma_rate": float(within[mask].mean()) if mask.any() else None,
        }
    return {"within_1sigma_rate": float(within.mean()), "per_type": per_type}


# ---------------------------------------------------------------------------
# M3 / M4 — simulation-harness stubs (§8.13 M3, §8.14 sim-render)
# ---------------------------------------------------------------------------


def m3_gfs_reach(*args: Any, **kwargs: Any) -> Any:
    """M3 goal-following success (GFS) — 需仿真 harness（M3）— server-side.

    Closed-loop execution toward each goal with reached/satisfied judged on
    *real observations* (proposal §8.13 M3; §8.14 V.3). Requires the sim/
    real harness (``eval/locoman_harness.py``) and is therefore a stub in
    this pure-numpy module.

    Raises:
        NotImplementedError: Always — 需仿真 harness（M3）— server-side.
    """
    raise NotImplementedError("需仿真 harness（M3）— server-side")


def m4_sim_render(*args: Any, **kwargs: Any) -> Any:
    """Sim-render audit — 需仿真 harness（M4）— server-side.

    Execute the planner toward each goal in simulation, render the final
    real frame, and judge satisfaction (proposal §8.14 Wave 2 sim-render
    audit). Requires the sim harness; stub in this pure-numpy module.

    Raises:
        NotImplementedError: Always — 需仿真 harness（M4）— server-side.
    """
    raise NotImplementedError("需仿真 harness（M4）— server-side")


# ---------------------------------------------------------------------------
# M5 — energy-reality calibration (§8.13 energy-reality calibration row)
# ---------------------------------------------------------------------------


def m5_energy_calibration(
    scores: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> Dict[str, Any]:
    """M5 energy-reality calibration: ECE over score bins + reachability AUC.

    ``scores`` are predictor reachability probabilities in ``[0, 1]`` and
    ``labels`` the binary ground truth (reached or not). ECE uses equal-width
    bins over ``[0, 1]`` (scores clipped into range for binning):
    ``ECE = Σ_b (n_b/n)·|mean(score_b) − mean(label_b)|`` over non-empty
    bins. ``auc`` uses the canonical :func:`rank_auc` convention (scores
    predicting the positive label class).

    Args:
        scores: ``(n,)`` predicted reachability scores.
        labels: ``(n,)`` binary labels (0/1 or bool).
        n_bins: Number of equal-width ECE bins (default 10).

    Returns:
        ``{"ece": float, "auc": float}``.

    Raises:
        ValueError: On empty input, length mismatch, non-binary labels, a
            single-class label set (AUC undefined), or ``n_bins < 1``.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    lab_raw = np.asarray(labels)
    if s.shape != lab_raw.shape:
        raise ValueError(f"m5_energy_calibration: shape mismatch {s.shape} vs {lab_raw.shape}")
    if s.size == 0:
        raise ValueError("m5_energy_calibration: empty input")
    uniq = np.unique(lab_raw)
    if not set(uniq.tolist()) <= {0, 1, False, True}:
        raise ValueError(f"m5_energy_calibration: labels must be 0/1, got values {uniq}")
    lab = lab_raw.astype(bool)
    if lab.all() or not lab.any():
        raise ValueError("m5_energy_calibration: labels must contain both classes (AUC undefined otherwise)")
    if n_bins < 1:
        raise ValueError("m5_energy_calibration: n_bins must be >= 1")
    auc = rank_auc(s[lab], s[~lab])
    s_clipped = np.clip(s, 0.0, 1.0)
    bin_idx = np.minimum((s_clipped * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    n = s.size
    for b in range(n_bins):
        mask = bin_idx == b
        nb = int(mask.sum())
        if nb == 0:
            continue
        ece += (nb / n) * abs(float(s_clipped[mask].mean()) - float(lab[mask].mean()))
    return {"ece": float(ece), "auc": float(auc)}


# ---------------------------------------------------------------------------
# M6 — diversity / coverage (§8.13 M6, verifies V5 non-degeneracy)
# ---------------------------------------------------------------------------


def m6_diversity_coverage(generated: np.ndarray, bank: np.ndarray) -> Dict[str, Any]:
    """M6 reverse-NN coverage: fraction of bank goals covered by generated goals.

    Concrete τ: the real-to-real NN 95th percentile (same ``tau_95`` as M1) —
    a bank item is *covered* when its nearest generated goal lies within τ.
    ``mean_reverse_nn_distance`` is the mean bank-item → nearest-generated
    distance (a mode-collapse / spread signal; §8.13 M6).

    Args:
        generated: ``(n, P, d)`` generated goal latents (may be empty →
            coverage 0.0, reported honestly).
        bank: ``(m, P, d)`` achieved-state bank (``m >= 2``).

    Returns:
        ``{"reverse_nn_coverage": float, "tau": float,
        "mean_reverse_nn_distance": float}``.

    Raises:
        ValueError: On a bank smaller than 2 or mismatched ``(P, d)``.
    """
    gen = _as_pxd(generated, "generated")
    bk = _as_pxd(bank, "bank")
    if bk.shape[0] < 2:
        raise ValueError("m6_diversity_coverage: bank needs >= 2 references")
    if gen.shape[1:] != bk.shape[1:]:
        raise ValueError(f"m6_diversity_coverage: (P, d) mismatch {gen.shape[1:]} vs {bk.shape[1:]}")
    tau = _real_to_real_tau95(bk)
    if gen.shape[0] == 0:
        return {
            "reverse_nn_coverage": 0.0,
            "tau": tau,
            "mean_reverse_nn_distance": float("inf"),
        }
    reverse = pairwise_latent_distances(bk, gen).min(axis=1)  # (m,)
    return {
        "reverse_nn_coverage": float(np.mean(reverse <= tau)),
        "tau": tau,
        "mean_reverse_nn_distance": float(reverse.mean()),
    }


# ---------------------------------------------------------------------------
# M7 — condition sensitivity (§8.13 M7, verifies V2+V5)
# ---------------------------------------------------------------------------


def m7_condition_sensitivity(
    goals_a: np.ndarray, goals_b: np.ndarray, shift_desc: Any = None
) -> Dict[str, Any]:
    """M7 condition sensitivity: region-shift accuracy under a condition shift.

    Concrete comparison (the proposal's text-edit test, §8.13 M7, operational
    for paired latent goals): ``goals_a`` are generated under condition A
    (e.g., sub-task "pick up the cup") and ``goals_b`` under the shifted
    condition B (e.g., "... the bowl"), paired by index. For each pair i:

    - ``shift_i`` = latent_distance(goals_a[i], goals_b[i]) — how far the
      goal moved when the condition shifted;
    - ``within_scale_i`` = mean distance from goals_a[i] to the *other*
      goals_a (natural within-condition sampling variability; 0 when n=1);
    - the pair is *sensitive* when ``shift_i > within_scale_i`` — the goal
      responded to the condition change beyond sampling noise.

    ``region_shift_accuracy`` = fraction of sensitive pairs (V.1 target
    ≥90%, 【目標】). ``shift_desc`` is free-form provenance (e.g.,
    ``{"field": "subtask", "from": "cup", "to": "bowl"}``) echoed back.

    Args:
        goals_a: ``(n, P, d)`` goals under condition A (``n >= 1``).
        goals_b: ``(n, P, d)`` goals under shifted condition B (same n).
        shift_desc: Optional description of the condition shift.

    Returns:
        ``{"region_shift_accuracy": float, "mean_shift": float,
        "mean_within_scale": float, "shift_desc": Any}``.

    Raises:
        ValueError: On empty input or mismatched shapes.
    """
    A = _as_pxd(goals_a, "goals_a")
    B = _as_pxd(goals_b, "goals_b")
    if A.shape != B.shape:
        raise ValueError(f"m7_condition_sensitivity: shape mismatch {A.shape} vs {B.shape}")
    if A.shape[0] == 0:
        raise ValueError("m7_condition_sensitivity: empty input")
    shift = paired_latent_distances(A, B)  # (n,)
    n = A.shape[0]
    if n >= 2:
        rr = pairwise_latent_distances(A, A)
        np.fill_diagonal(rr, np.nan)
        within_scale = np.nanmean(rr, axis=1)
    else:
        within_scale = np.zeros(n)
    sensitive = shift > within_scale
    return {
        "region_shift_accuracy": float(sensitive.mean()),
        "mean_shift": float(shift.mean()),
        "mean_within_scale": float(within_scale.mean()),
        "shift_desc": shift_desc,
    }


# ---------------------------------------------------------------------------
# M8 — progress monotonicity (§8.13 M8, verifies V4)
# ---------------------------------------------------------------------------


def m8_progress_monotonicity(energy_history: np.ndarray, window: int = 8) -> Dict[str, Any]:
    """M8 progress curve: fraction of decreasing steps + recent-window stall flag.

    ``monotonicity`` = fraction of consecutive steps with a strictly
    decreasing energy (V4 progressiveness signal). ``stall`` = True when the
    recent window (last ``window`` steps, capped at the history length) shows
    no net decrease (``e[-1] >= e[-window]``) — energy not descending where
    progress is expected (§4.9 LatentProgressMonitor convention).

    Args:
        energy_history: ``(T,)`` energy (or to-goal distance) trajectory.
        window: Recent-window size for the stall check (default 8).

    Returns:
        ``{"monotonicity": float, "stall": bool, "n_steps": int, "window": int}``.
        For ``T < 2`` the monotonicity is undefined (``nan``) and stall is
        ``False`` (insufficient history — reported honestly, not as 1.0).
    """
    e = np.asarray(energy_history, dtype=np.float64).ravel()
    T = int(e.size)
    if T < 2:
        return {
            "monotonicity": float("nan"),
            "stall": False,
            "n_steps": T,
            "window": 0,
            "note": "insufficient history (< 2 steps)",
        }
    decreasing = e[1:] < e[:-1]
    monotonicity = float(decreasing.mean())
    w = int(min(max(window, 1), T))
    stall = bool(e[-1] >= e[-w])
    return {"monotonicity": monotonicity, "stall": stall, "n_steps": T, "window": w}