"""Stage S sub-task segmentation: latent change-point detection (§7 Stage S).

Input: encoded frame-latent stream ``z_1..z_T`` of a LocoMan trajectory
(frozen V-JEPA 2.1). Candidate sub-task boundaries are detected with CUSUM
(default) or a simplified BOCPD on the frame-to-frame latent-distance stream,
then aligned with task metadata downstream (``reference_bank.py``).

Honest note (proposal §7 Stage S): automatic segmentation is the weakest link
in the pipeline — human QC (200 trajectories × 2 annotators, κ≥0.7, boundary
P/R) is the guard, with fallback to a human-annotated subset (500
trajectories) if QC fails. These detectors produce *candidates*, not ground
truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

__all__ = [
    "Segment",
    "frame_distances",
    "cusum_change_points",
    "bocpd_change_points",
    "segment_trajectories",
]


@dataclass(frozen=True)
class Segment:
    """One candidate sub-task segment covering frames ``[start, end)``."""

    start: int
    end: int


def frame_distances(z_stream: np.ndarray) -> np.ndarray:
    """Consecutive-frame latent distances.

    Args:
        z_stream: ``(T, P, d)`` patch latents or ``(T, d)`` pooled latents.

    Returns:
        ``(T-1,)`` distance per consecutive frame pair: mean over patches of
        per-patch L2 norms (patch-level, per §5.0 ``D(·,·)`` convention).

    Raises:
        ValueError: If ``z_stream`` is not 2-D or 3-D.
    """
    z = np.asarray(z_stream, dtype=np.float64)
    if z.ndim == 3:
        diff = z[1:] - z[:-1]
        return np.linalg.norm(diff, axis=-1).mean(axis=-1)
    if z.ndim == 2:
        diff = z[1:] - z[:-1]
        return np.linalg.norm(diff, axis=-1)
    raise ValueError(f"z_stream must be (T,P,d) or (T,d), got shape {z.shape}")


def cusum_change_points(
    x: np.ndarray,
    threshold_scale: float = 4.0,
    slack_scale: float = 1.0,
    min_seg: int = 8,
    window: int = 30,
) -> List[int]:
    """Two-sided tabular CUSUM with a causal windowed baseline.

    Recursion per side: ``S_t = max(0, S_{t-1} + (x_t − base_t − k))`` (upper)
    or ``S_t = max(0, S_{t-1} + (base_t − k − x_t))`` (lower); a boundary is
    recorded where the statistic exceeds ``h``. ``base_t`` is the mean of the
    previous ``window`` samples (expanding at the start), so both step-ups and
    step-downs relative to the local regime are detected — unlike a global
    median baseline, which misses shifts when the median sits inside one
    regime.

    Defaults follow the classical CUSUM design for candidate generation
    (k=1σ, h=4σ): stationary noise yields essentially no false boundaries,
    while regime steps ≥1.5σ still fire within a few samples (recall first —
    the human QC guard filters candidates downstream).

    Args:
        x: ``(T,)`` 1-D signal (e.g., frame distances).
        threshold_scale: Decision boundary ``h`` in units of ``std(x)``.
        slack_scale: Allowance ``k`` in units of ``std(x)``.
        min_seg: Minimum samples between recorded boundaries.
        window: Causal baseline window (expanding mean before it fills).

    Returns:
        Sorted list of boundary indices into ``x``.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    T = x.size
    if T < 3:
        return []
    std = float(np.std(x))
    if std <= 0.0:
        return []
    h = threshold_scale * std
    k = slack_scale * std

    base = np.empty(T)
    for t in range(T):
        lo = max(0, t - window)
        base[t] = x[lo:t].mean() if t > lo else x[t]

    boundaries: List[int] = []
    last = -10**9
    s_up = 0.0
    s_dn = 0.0
    for t in range(T):
        s_up = max(0.0, s_up + (x[t] - base[t] - k))
        s_dn = max(0.0, s_dn + (base[t] - k - x[t]))
        if t - last >= min_seg:
            if s_up > h:
                boundaries.append(int(t))
                last = t
                s_up = 0.0
            elif s_dn > h:
                boundaries.append(int(t))
                last = t
                s_dn = 0.0
    return boundaries


def bocpd_change_points(
    x: np.ndarray,
    hazard_lambda: float = 30.0,
    min_seg: int = 8,
    max_run: int = 200,
    var: float | None = None,
) -> List[int]:
    """Simplified BOCPD change-point detection (Adams & MacKay 2009 style).

    Gaussian likelihood with the observation variance estimated robustly
    (median squared consecutive difference / 2); segment means use a vague
    Gaussian prior (global mean/variance) on the change branch; long-run
    hazard ``1/hazard_lambda``; run lengths truncated at ``max_run``. A
    boundary is recorded where the posterior probability that the current
    observation starts a new segment exceeds 0.5.

    Simplifications vs the full normal-gamma version are documented here and
    in the plan — this is a candidate generator; the QC guard applies.

    Args:
        x: ``(T,)`` 1-D signal.
        hazard_lambda: Long-run hazard λ (hazard = 1/λ).
        min_seg: Minimum samples between recorded boundaries.
        max_run: Maximum tracked run length.
        var: Observation variance; default = robust estimate from ``x``.

    Returns:
        Sorted list of boundary indices into ``x``.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    T = x.size
    if T < 3:
        return []
    if var is None:
        diff = np.diff(x)
        var = float(np.median(diff * diff) / 2.0) if diff.size else 0.0
    if not np.isfinite(var) or var <= 0.0:
        return []
    hazard = 1.0 / float(hazard_lambda)
    mu0 = float(np.mean(x))
    var_g = float(np.var(x))
    prior_pv = var + var_g
    two_pi = 2.0 * np.pi

    S = np.concatenate(([0.0], np.cumsum(x)))  # S[t] = sum(x[:t])
    rp = np.zeros(max_run + 1)  # rp[r] = P(current segment length == r)
    rp[1] = 1.0
    boundaries: List[int] = []
    last = -min_seg - 1

    for t in range(1, T):
        rmax = min(max_run - 1, t)
        r = np.arange(1, rmax + 1)
        means = (S[t] - S[t - r]) / r
        pv = var * (1.0 + 1.0 / r)
        lik_cont = np.exp(-0.5 * (x[t] - means) ** 2 / pv) / np.sqrt(two_pi * pv)
        lik_ch = np.exp(
            -0.5 * (x[t] - mu0) ** 2 / (2.0 * prior_pv)
        ) / np.sqrt(two_pi * prior_pv)

        new_rp = np.zeros(max_run + 1)
        new_rp[1] = hazard * lik_ch * rp[1:].sum()
        new_rp[2 : rmax + 2] = (1.0 - hazard) * rp[1 : rmax + 1] * lik_cont
        total = new_rp.sum()
        if not np.isfinite(total) or total <= 0.0:
            new_rp = np.zeros(max_run + 1)
            new_rp[1] = 1.0
        else:
            new_rp /= total
        rp = new_rp

        if rp[1] > 0.5 and t - last >= min_seg:
            boundaries.append(int(t))
            last = t
    return boundaries


def segment_trajectories(
    z_stream: np.ndarray,
    method: str = "cusum",
    min_seg: int = 8,
    threshold_scale: float = 4.0,
    slack_scale: float = 1.0,
    window: int = 30,
    hazard_lambda: float = 30.0,
    max_run: int = 200,
) -> List[Segment]:
    """Full segmentation: frame distances → change points → contiguous segments.

    Args:
        z_stream: ``(T, P, d)`` or ``(T, d)`` encoded latents.
        method: ``'cusum'`` (default) or ``'bocpd'``.
        min_seg: Minimum segment length (boundaries closer than this are
            dropped; tiny segments are merged into the previous one).
        threshold_scale: CUSUM ``h`` scale (cusum method).
        slack_scale: CUSUM ``k`` scale (cusum method).
        window: CUSUM baseline window (cusum method).
        hazard_lambda: BOCPD hazard λ (bocpd method).
        max_run: BOCPD max run length (bocpd method).

    Returns:
        Contiguous :class:`Segment` list covering ``[0, T)``.

    Raises:
        ValueError: On unknown ``method``.
    """
    z = np.asarray(z_stream)
    T = int(z.shape[0])
    if T == 0:
        return []
    if T < 3:
        return [Segment(0, T)]
    d = frame_distances(z)
    if method == "cusum":
        cps = cusum_change_points(
            d,
            threshold_scale=threshold_scale,
            slack_scale=slack_scale,
            min_seg=min_seg,
            window=window,
        )
    elif method == "bocpd":
        cps = bocpd_change_points(
            d, hazard_lambda=hazard_lambda, min_seg=min_seg, max_run=max_run
        )
    else:
        raise ValueError(f"unknown method {method!r}; use 'cusum' or 'bocpd'")

    # d[i] = dist(frame i, frame i+1) → a regime shift at d-index c means the
    # new regime starts around frame c+1.
    frames = sorted({min(max(c + 1, 1), T - 1) for c in cps})
    segs: List[Segment] = []
    prev = 0
    for f in frames:
        if f > prev:
            segs.append(Segment(prev, f))
        prev = f
    segs.append(Segment(prev, T))

    merged: List[Segment] = []
    for s in segs:
        if merged and (s.end - s.start) < min_seg:
            merged[-1] = Segment(merged[-1].start, s.end)
        else:
            merged.append(s)
    return merged
