"""Stage S segmentation tests (§7 Stage S). Pure numpy — runs locally."""

import numpy as np

from jaguar.data.segmentation import (
    bocpd_change_points,
    cusum_change_points,
    frame_distances,
    segment_trajectories,
)


def _regime_stream(regimes, noise=0.05, seed=0):
    """Synthetic distance stream from (mean, count) regimes."""
    rng = np.random.default_rng(seed)
    parts = [rng.normal(m, noise, n) for m, n in regimes]
    return np.concatenate(parts).astype(np.float64)


def test_frame_distances_shapes():
    """Distances collapse (T,P,d)/(T,d) streams to (T-1,)."""
    rng = np.random.default_rng(0)
    z3 = rng.normal(size=(50, 16, 8))
    assert frame_distances(z3).shape == (49,)
    z2 = rng.normal(size=(50, 8))
    assert frame_distances(z2).shape == (49,)


def test_cusum_single_shift():
    """CUSUM recovers a strong step-up within detection delay tolerance."""
    x = _regime_stream([(0.2, 100), (1.0, 100)], noise=0.05, seed=1)
    cps = cusum_change_points(x, threshold_scale=3.0, min_seg=8)
    assert len(cps) >= 1
    assert min(abs(c - 100) for c in cps) <= 15


def test_cusum_three_regimes():
    """Both step-up and step-down boundaries are found (windowed baseline)."""
    x = _regime_stream([(0.2, 100), (1.0, 80), (0.3, 120)], noise=0.05, seed=2)
    cps = cusum_change_points(x, threshold_scale=3.0, min_seg=8)
    assert any(abs(c - 100) <= 15 for c in cps), cps
    assert any(abs(c - 180) <= 15 for c in cps), cps


def test_cusum_no_false_positives_on_noise():
    """Stationary noise produces no boundaries at the candidate-gen defaults."""
    rng = np.random.default_rng(3)
    x = rng.normal(0.5, 0.05, 300)
    cps = cusum_change_points(x, threshold_scale=4.0, min_seg=8)
    assert cps == []


def test_cusum_min_seg_enforced():
    """Consecutive boundaries are at least min_seg apart."""
    x = _regime_stream([(0.2, 60), (1.0, 15), (0.2, 15), (1.0, 60)], noise=0.03, seed=5)
    cps = cusum_change_points(x, threshold_scale=2.5, min_seg=40)
    assert all(b - a >= 40 for a, b in zip(cps, cps[1:])), cps


def test_bocpd_detects_dominant_shift():
    """Simplified BOCPD finds the dominant regime shift."""
    x = _regime_stream([(0.2, 120), (1.2, 120)], noise=0.05, seed=6)
    cps = bocpd_change_points(x, min_seg=8)
    assert len(cps) >= 1
    assert min(abs(c - 120) for c in cps) <= 20


def test_segment_trajectories_contiguous():
    """Segments cover [0,T) contiguously and boundaries land near regime shifts."""
    rng = np.random.default_rng(7)
    T, P, d = 240, 8, 4
    base = rng.normal(size=(T, P, d)) * 0.05
    steps = rng.normal(scale=0.05, size=(T, P, 1))  # near-static regimes
    steps[80:160] = rng.normal(scale=0.8, size=(80, P, 1))  # fast-motion regime
    z = base + np.cumsum(steps, axis=0)

    segs = segment_trajectories(z, method="cusum", min_seg=8)
    assert segs[0].start == 0
    assert segs[-1].end == T
    for a, b in zip(segs, segs[1:]):
        assert a.end == b.start
    starts = [s.start for s in segs[1:]]
    assert any(abs(s - 80) <= 20 for s in starts), starts
    assert any(abs(s - 160) <= 20 for s in starts), starts


def test_segment_trajectories_short_stream():
    """Streams shorter than the detector window pass through as one segment."""
    z = np.random.default_rng(8).normal(size=(2, 4, 4))
    segs = segment_trajectories(z)
    assert len(segs) == 1
    assert segs[0].start == 0 and segs[0].end == 2
