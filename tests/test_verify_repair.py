"""Tests for the Verify–Repair loop and the latent progress monitor (N7).

Covers INTERFACES.md §4.9 and proposal §4.8 / §5.7, plan items P3.3 / P3.5:

* all-pass verification -> no repair, no fallback, no escalation;
* persistent failure -> ``repair_count`` > 0 (LGD-3 penalty signal, §7.1)
  -> fallback chain (retrieval accepted by construction; pixel must re-pass
  verification, §4.8) -> ``escalate_to_j2`` when everything fails;
* §5.7 residual feedback is forwarded to residual-aware LGF collaborators
  only (duck-typed signature probe);
* output contract keys/shapes; §5.1 positional energy-call convention;
* torch-free tensor conversion via ``hasattr(x, "detach")``;
* :class:`LatentProgressMonitor`: monotone-decreasing series ->
  ``(1.0, stall=False)``; stalled (plateau) / rising series -> ``stall=True``.

MOCK — pipeline check only, not research results. Every model below is a
duck-typed numpy mock; torch is never imported (not installed locally by
design). The verification criterion itself is an energy-based reachability
proxy whose exact form is pending Stage V calibration (【目標】) — these
tests check the loop *plumbing*, not the criterion's validity.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
import pytest

from jaguar.planner.verify_repair import LatentProgressMonitor, VerifyRepairLoop

# ---------------------------------------------------------------------------
# Shared mock geometry (small for speed; canonical dims live in §2)
# ---------------------------------------------------------------------------

P = 4  # patches (mock; canonical 576)
D_LAT = 3  # latent width (mock; canonical 384)
S_SUB = 6  # sub-task embedding dim
E_ENV = 4  # envelope dim
M_HEADS = 2
J_DEFAULT = 8

Z_T = np.zeros((P, D_LAT))
SUBTASK_EMB = np.zeros(S_SUB)
ENV = np.zeros(E_ENV)


class FakeTensor:
    """MOCK torch-like tensor: ``detach().cpu().numpy()`` chain, no torch."""

    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr)

    def detach(self) -> "FakeTensor":
        return self

    def cpu(self) -> "FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class MockLGF:
    """MOCK — pipeline check only, not research results.

    ``sample_goals(z_t, subtask_emb, env, J, steps)`` returns ``(1, J, P, d)``
    per the §4.4 contract. Goals are ``z_t`` shifted by a per-call offset
    drawn from ``offsets`` (cycled), so tests control reachability through
    the energy proxy. Records whether a ``residual`` kwarg was accepted.
    """

    def __init__(self, offsets: list[float], wrap: bool = False):
        self.offsets = offsets
        self.wrap = wrap
        self.calls: list[dict[str, Any]] = []
        self._i = 0

    def sample_goals(self, z_t, subtask_emb, env, J: int = 8, steps: int = 8, residual=None) -> Any:
        self.calls.append(
            {
                "J": J,
                "steps": steps,
                "residual": None if residual is None else np.asarray(residual),
                "z_t": np.asarray(z_t).shape,
            }
        )
        z = np.asarray(z_t, dtype=float)  # (1, P, d) per the §2 batch convention
        off = self.offsets[self._i % len(self.offsets)]
        self._i += 1
        arr = np.broadcast_to(z + off, (1, J, P, D_LAT)).copy()
        if self.wrap:
            return FakeTensor(arr)
        return arr


class StockSignatureLGF:
    """MOCK — §4.4 signature WITHOUT a residual kwarg (residual probe target).

    Always returns FAR goals (offset 5.0) so verification fails and the
    regeneration path runs; any attempt to pass ``residual`` would raise
    ``TypeError``, proving the loop's duck-typed probe never forwards it
    to this collaborator.
    """

    def __init__(self):
        self.calls = 0

    def sample_goals(self, z_t, subtask_emb, env, J: int = 8, steps: int = 8) -> np.ndarray:
        self.calls += 1
        z = np.asarray(z_t, dtype=float)  # (1, P, d)
        return np.broadcast_to(z + 5.0, (1, J, P, D_LAT)).copy()


class MockPredictor:
    """MOCK — pipeline check only, not research results.

    ``rollout(z0, actions, steps=)`` returns ``(B, M, S, P, d)`` = ``z0``
    broadcast (action-insensitive: the verification sub-policy proxy is the
    zero-action chunk, so the consequence is just ``z_t``).
    """

    def __init__(self, wrap: bool = False):
        self.wrap = wrap
        self.rollout_calls: list[dict[str, Any]] = []

    def rollout(self, z0, actions, steps=None, proprio=None, feas=None) -> Any:
        z0 = np.asarray(z0, dtype=float)
        actions = np.asarray(actions, dtype=float)
        B = z0.shape[0]
        P_, d_ = z0.shape[1], z0.shape[2]
        S = int(steps) if steps is not None else actions.shape[1]
        self.rollout_calls.append({"B": B, "S": S, "actions": actions.shape})
        out = np.broadcast_to(z0[:, None, None], (B, M_HEADS, S, P_, d_)).copy()
        if self.wrap:
            return FakeTensor(out)
        return out


class MockEnergy:
    """MOCK — pipeline check only, not research results.

    Positional-only callable enforcing the §5.1 contract. Score per sample:
    ``scale * mean(|pred_z - goal|)`` — with the action-insensitive
    predictor this is ``scale * |offset|``, giving exact control over
    pass/fail against ``tau_verify``. Records all six argument shapes.
    """

    def __init__(self, scale: float = 1.0, wrap: bool = False):
        self.scale = scale
        self.wrap = wrap
        self.calls: list[dict[str, Any]] = []

    def __call__(self, pred_z, goal, region_weights, ensemble_var, feasibility, balance, /):
        pred_z = np.asarray(pred_z, dtype=float)
        goal = np.asarray(goal, dtype=float)
        self.calls.append(
            {
                "pred_z": pred_z.shape,
                "goal": goal.shape,
                "region_weights": None if region_weights is None else np.asarray(region_weights).shape,
                "ensemble_var": None if ensemble_var is None else np.asarray(ensemble_var).shape,
                "feasibility": None if feasibility is None else np.asarray(feasibility).shape,
                "balance": None if balance is None else np.asarray(balance).shape,
            }
        )
        out = np.abs(pred_z - goal).mean(axis=(1, 2)) * self.scale
        if self.wrap:
            return FakeTensor(out)
        return out


def make_loop(
    lgf: Optional[MockLGF] = None,
    energy: Optional[MockEnergy] = None,
    **kwargs: Any,
) -> tuple[VerifyRepairLoop, MockLGF, MockPredictor, MockEnergy]:
    """Build a VerifyRepairLoop over mocks with default geometry."""
    lgf = lgf if lgf is not None else MockLGF(offsets=[0.0])
    pred = kwargs.pop("pred", None) or MockPredictor()
    energy = energy if energy is not None else MockEnergy()
    loop = VerifyRepairLoop(lgf, pred, energy, **kwargs)
    return loop, lgf, pred, energy


# ---------------------------------------------------------------------------
# VerifyRepairLoop.run — happy path
# ---------------------------------------------------------------------------


class TestVerifyRepairHappyPath:
    def test_all_pass_no_repair_no_fallback(self):
        # offset 0.0 -> score 0.0 <= tau_verify (1.0 default) for all J goals
        loop, lgf, pred, energy = make_loop(MockLGF(offsets=[0.0]))
        out = loop.run(Z_T, SUBTASK_EMB, ENV, J=J_DEFAULT)

        assert out["repair_count"] == 0
        assert out["fallbacks_used"] == []
        assert out["escalate_to_j2"] is False
        assert out["goals"].shape == (J_DEFAULT, P, D_LAT)
        assert len(lgf.calls) == 1  # generated once, no regeneration
        assert lgf.calls[0]["J"] == J_DEFAULT
        assert out["diagnostics"]["n_accepted"] == J_DEFAULT

    def test_output_contract_keys_and_types(self):
        loop, _, _, _ = make_loop()
        out = loop.run(Z_T, SUBTASK_EMB, ENV, J=4)
        assert set(out.keys()) >= {"goals", "repair_count", "fallbacks_used", "escalate_to_j2"}
        assert isinstance(out["goals"], np.ndarray)
        assert isinstance(out["repair_count"], int)
        assert isinstance(out["fallbacks_used"], list)
        assert isinstance(out["escalate_to_j2"], bool)
        assert out["goals"].shape == (4, P, D_LAT)

    def test_partial_pass_keeps_only_verified_goals(self):
        # half the goals near (score 0.5), half far (score 5.0)
        class MixedLGF(MockLGF):
            def sample_goals(self, z_t, subtask_emb, env, J=8, steps=8, residual=None):
                self.calls.append({"J": J, "steps": steps, "residual": residual})
                z = np.asarray(z_t, dtype=float)[0]  # (P, d)
                half = J // 2
                goals = np.empty((1, J, P, D_LAT))
                goals[0, :half] = z + 0.5
                goals[0, half:] = z + 5.0
                return goals

        loop, lgf, _, energy = make_loop(MixedLGF(offsets=[0.0]))
        out = loop.run(Z_T, SUBTASK_EMB, ENV, J=8)
        # 0.5 <= 1.0 passes; 5.0 > 1.0 fails -> only the near half accepted
        assert out["repair_count"] == 0  # min score passes -> no regeneration
        assert out["goals"].shape == (4, P, D_LAT)
        assert out["escalate_to_j2"] is False

    def test_energy_positional_call_shapes(self):
        loop, _, _, energy = make_loop(MockLGF(offsets=[0.0]))
        loop.run(Z_T, SUBTASK_EMB, ENV, J=4, region_weights=np.ones((2, P)),
                 feasibility=np.array([1.0, 0.0, 0.0]), balance=np.array([0.5]))
        call = energy.calls[0]
        assert call["pred_z"] == (4, P, D_LAT)
        assert call["goal"] == (4, P, D_LAT)
        assert call["region_weights"] == (4, 2, P)
        assert call["feasibility"] == (4, 3)
        assert call["balance"] == (4, 1)

    def test_optional_feasibility_balance_none(self):
        loop, _, _, energy = make_loop()
        loop.run(Z_T, SUBTASK_EMB, ENV, J=4)
        assert energy.calls[0]["feasibility"] is None
        assert energy.calls[0]["balance"] is None

    def test_default_region_weights_uniform(self):
        loop, _, _, energy = make_loop()
        loop.run(Z_T, SUBTASK_EMB, ENV, J=4)
        assert energy.calls[0]["region_weights"] == (4, 1, P)

    def test_tensor_like_outputs_converted(self):
        lgf = MockLGF(offsets=[0.0], wrap=True)
        energy = MockEnergy(wrap=True)
        loop, _, _, _ = make_loop(lgf, energy, pred=MockPredictor(wrap=True))
        out = loop.run(FakeTensor(Z_T), FakeTensor(SUBTASK_EMB), FakeTensor(ENV), J=4)
        assert isinstance(out["goals"], np.ndarray)
        assert out["goals"].shape == (4, P, D_LAT)
        assert out["escalate_to_j2"] is False


# ---------------------------------------------------------------------------
# VerifyRepairLoop.run — repair + fallback chain (§4.8, §5.7)
# ---------------------------------------------------------------------------


class TestVerifyRepairChain:
    def test_persistent_fail_repairs_then_escalates(self):
        # every generation scores 5.0 > tau_verify -> regenerate max_repairs
        # times, then the (absent) fallback chain fails -> escalate to J2
        loop, lgf, _, _ = make_loop(MockLGF(offsets=[5.0]), max_repairs=2)
        out = loop.run(Z_T, SUBTASK_EMB, ENV, J=4)

        assert out["repair_count"] == 2  # LGD-3 penalty signal (§7.1)
        assert len(lgf.calls) == 3  # initial + 2 regenerations
        assert out["fallbacks_used"] == []
        assert out["escalate_to_j2"] is True
        assert out["goals"].shape == (0, P, D_LAT)

    def test_repair_succeeds_on_second_attempt(self):
        # first generation far (5.0), regeneration near (0.5) -> accept
        loop, lgf, _, _ = make_loop(MockLGF(offsets=[5.0, 0.5]), max_repairs=2)
        out = loop.run(Z_T, SUBTASK_EMB, ENV, J=4)

        assert out["repair_count"] == 1
        assert len(lgf.calls) == 2
        assert out["escalate_to_j2"] is False
        assert out["goals"].shape == (4, P, D_LAT)
        assert out["fallbacks_used"] == []

    def test_retrieval_fallback_used_when_lgf_fails(self):
        # retrieval returns a NEAR goal (0.5) — accepted by construction
        # (§4.8 兜底 1: achieved-state nearest neighbour, guaranteed reachable)
        loop, lgf, _, _ = make_loop(
            MockLGF(offsets=[5.0]),
            max_repairs=1,
            retrieval_fallback=lambda z, s: z + 0.5,
        )
        out = loop.run(Z_T, SUBTASK_EMB, ENV, J=4)

        assert out["repair_count"] == 1
        assert out["fallbacks_used"] == ["retrieval"]
        assert out["escalate_to_j2"] is False
        assert out["goals"].shape == (1, P, D_LAT)
        np.testing.assert_allclose(out["goals"][0], Z_T + 0.5)

    def test_pixel_fallback_must_pass_verification(self):
        # pixel returns a FAR goal (5.0): 必過驗證迴路 -> rejected -> escalate
        loop, _, _, _ = make_loop(
            MockLGF(offsets=[5.0]),
            max_repairs=0,
            pixel_fallback=lambda z, s: z + 5.0,
        )
        out = loop.run(Z_T, SUBTASK_EMB, ENV, J=4)
        assert out["repair_count"] == 0
        assert out["fallbacks_used"] == ["pixel"]  # invoked, produced a candidate
        assert out["escalate_to_j2"] is True

    def test_pixel_fallback_near_goal_accepted(self):
        loop, _, _, _ = make_loop(
            MockLGF(offsets=[5.0]),
            max_repairs=0,
            retrieval_fallback=lambda z, s: None,  # retrieval exhausted
            pixel_fallback=lambda z, s: z + 0.5,
        )
        out = loop.run(Z_T, SUBTASK_EMB, ENV, J=4)
        assert out["fallbacks_used"] == ["pixel"]
        assert out["escalate_to_j2"] is False
        assert out["goals"].shape == (1, P, D_LAT)

    def test_retrieval_returns_none_falls_through_to_pixel(self):
        calls = []

        def retr(z, s):
            calls.append("retrieval")
            return None

        def pix(z, s):
            calls.append("pixel")
            return z + 0.25

        loop, _, _, _ = make_loop(
            MockLGF(offsets=[5.0]), max_repairs=0, retrieval_fallback=retr, pixel_fallback=pix
        )
        out = loop.run(Z_T, SUBTASK_EMB, ENV, J=4)
        assert calls == ["retrieval", "pixel"]
        assert out["fallbacks_used"] == ["pixel"]
        assert out["escalate_to_j2"] is False

    def test_no_fallbacks_configured_escalates(self):
        loop, _, _, _ = make_loop(MockLGF(offsets=[5.0]), max_repairs=0)
        out = loop.run(Z_T, SUBTASK_EMB, ENV, J=4)
        assert out["repair_count"] == 0
        assert out["fallbacks_used"] == []
        assert out["escalate_to_j2"] is True

    def test_max_repairs_zero_skips_regeneration(self):
        loop, lgf, _, _ = make_loop(MockLGF(offsets=[5.0]), max_repairs=0)
        out = loop.run(Z_T, SUBTASK_EMB, ENV, J=4)
        assert len(lgf.calls) == 1  # generated once, no repairs
        assert out["repair_count"] == 0

    def test_cfg_max_repairs_overrides_argument(self):
        loop, lgf, _, _ = make_loop(
            MockLGF(offsets=[5.0]),
            max_repairs=5,
            cfg={"verify_repair": {"max_repairs": 1}},
        )
        assert loop.max_repairs == 1
        out = loop.run(Z_T, SUBTASK_EMB, ENV, J=4)
        assert out["repair_count"] == 1
        assert len(lgf.calls) == 2


# ---------------------------------------------------------------------------
# §5.7 residual feedback (duck-typed probe)
# ---------------------------------------------------------------------------


class TestResidualFeedback:
    def test_residual_forwarded_to_aware_lgf(self):
        # residual-aware LGF: regeneration must receive the per-region rho_r
        loop, lgf, _, _ = make_loop(MockLGF(offsets=[5.0, 0.5]), max_repairs=1)
        assert loop._lgf_takes_residual is True
        out = loop.run(Z_T, SUBTASK_EMB, ENV, J=4, region_weights=np.ones((2, P)))
        assert out["repair_count"] == 1
        # first call: no residual; second call (regeneration): residual present
        assert lgf.calls[0]["residual"] is None
        rho = lgf.calls[1]["residual"]
        assert rho is not None
        assert rho.shape == (1, 2)  # (B=1, R=2)
        # z_t = 0, far goal offset 5.0 in all d=3 latent dims -> per-patch
        # L2 distance (§2 convention) = 5*sqrt(3) in every region
        np.testing.assert_allclose(rho, np.array([[5.0 * np.sqrt(3)] * 2]))

    def test_stock_signature_lgf_never_receives_residual(self):
        # the probe must detect the missing kwarg and never forward it
        stock = StockSignatureLGF()
        pred, energy = MockPredictor(), MockEnergy()
        loop = VerifyRepairLoop(stock, pred, energy, max_repairs=1)
        assert loop._lgf_takes_residual is False
        out = loop.run(Z_T, SUBTASK_EMB, ENV, J=4)
        assert stock.calls == 2  # initial + 1 regeneration, no TypeError
        assert out["repair_count"] == 1
        assert out["escalate_to_j2"] is True  # far goals + no fallbacks

    def test_residual_shape_with_custom_regions(self):
        seen = {}

        class AwareLGF(MockLGF):
            def sample_goals(self, z_t, subtask_emb, env, J=8, steps=8, residual=None):
                seen["residual"] = residual
                return super().sample_goals(z_t, subtask_emb, env, J=J, steps=steps, residual=residual)

        rw = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0]])
        loop, _, _, _ = make_loop(AwareLGF(offsets=[5.0, 0.5]), max_repairs=1)
        loop.run(Z_T, SUBTASK_EMB, ENV, J=4, region_weights=rw)
        # every patch sits at per-patch L2 distance 5*sqrt(3) (§2), so both
        # regions (patch 0 only / patches 1-3) reduce to the same residual
        np.testing.assert_allclose(seen["residual"], np.array([[5.0 * np.sqrt(3)] * 2]))


# ---------------------------------------------------------------------------
# Config + validation
# ---------------------------------------------------------------------------


class TestVerifyRepairConfig:
    def test_defaults(self):
        loop, _, _, _ = make_loop()
        assert loop.max_repairs == 2  # §3 verify_repair.max_repairs
        assert loop.tau_verify == 1.0  # 【目標】 placeholder
        assert loop.lgf_steps == 8
        assert loop.horizon == 8

    def test_invalid_constructor_raises(self):
        lgf, pred, energy = MockLGF(offsets=[0.0]), MockPredictor(), MockEnergy()
        with pytest.raises(ValueError):
            VerifyRepairLoop(lgf, pred, energy, max_repairs=-1)
        with pytest.raises(ValueError):
            VerifyRepairLoop(lgf, pred, energy, cfg={"verify_repair": {"tau_verify": -0.5}})

    def test_invalid_run_inputs_raise(self):
        loop, _, _, _ = make_loop()
        with pytest.raises(ValueError):
            loop.run(np.zeros(P), SUBTASK_EMB, ENV)  # z_t not 2-D
        with pytest.raises(ValueError):
            loop.run(Z_T, SUBTASK_EMB, ENV, J=0)
        with pytest.raises(ValueError):
            loop.run(Z_T, SUBTASK_EMB, ENV, J=4, region_weights=np.ones((2, P + 1)))

    def test_sub_policy_proxy_shape(self):
        loop, _, _, _ = make_loop()
        acts = loop._sub_policy_proxy(5)
        assert acts.shape == (1, 5, 78)  # §2 ACTION_DIM default
        np.testing.assert_allclose(acts, np.zeros((1, 5, 78)))

    def test_rollout_uses_horizon_steps(self):
        loop, _, pred, _ = make_loop(MockLGF(offsets=[0.0]))
        loop.run(Z_T, SUBTASK_EMB, ENV, J=4)
        # verification rollout: B=J, S=horizon (default 8)
        assert pred.rollout_calls[0]["B"] == 4
        assert pred.rollout_calls[0]["S"] == 8


# ---------------------------------------------------------------------------
# LatentProgressMonitor (N7, §4.8 / §5.7)
# ---------------------------------------------------------------------------


class TestLatentProgressMonitor:
    def test_monotone_decreasing_series(self):
        mon = LatentProgressMonitor()
        hist = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
        monotonicity, stall = mon.progress(hist)
        assert monotonicity == pytest.approx(1.0)  # every step decreases
        assert stall is False

    def test_long_monotone_decreasing_series_no_stall(self):
        mon = LatentProgressMonitor(window=8)
        hist = np.linspace(10.0, 1.0, 40)
        monotonicity, stall = mon.progress(hist)
        assert monotonicity == pytest.approx(1.0)
        assert stall is False  # recent window still clearly decreasing

    def test_rising_series_stalls(self):
        mon = LatentProgressMonitor()
        hist = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        monotonicity, stall = mon.progress(hist)
        assert monotonicity == pytest.approx(0.0)  # no step decreases
        assert stall is True  # 不降反升 (§4.9)

    def test_plateau_after_descent_stalls(self):
        # descent then flat: progress stopped -> stall even though the
        # overall history decreases
        mon = LatentProgressMonitor(window=8)
        hist = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        monotonicity, stall = mon.progress(hist)
        assert stall is True
        assert 0.0 < monotonicity < 1.0

    def test_mixed_series_monotonicity_fraction(self):
        mon = LatentProgressMonitor()
        # diffs: -1, +2, -1, -1 -> 3 of 4 steps decrease
        hist = np.array([5.0, 4.0, 6.0, 5.0, 4.0])
        monotonicity, stall = mon.progress(hist)
        assert monotonicity == pytest.approx(0.75)

    def test_single_point_history(self):
        mon = LatentProgressMonitor()
        monotonicity, stall = mon.progress(np.array([3.0]))
        assert monotonicity == pytest.approx(1.0)
        assert stall is False

    def test_two_point_history(self):
        mon = LatentProgressMonitor()
        assert mon.progress(np.array([3.0, 2.0])) == (pytest.approx(1.0), False)
        assert mon.progress(np.array([2.0, 3.0]))[1] is True  # rising -> stall

    def test_empty_history_raises(self):
        mon = LatentProgressMonitor()
        with pytest.raises(ValueError):
            mon.progress(np.array([]))

    def test_non_finite_history_raises(self):
        mon = LatentProgressMonitor()
        with pytest.raises(ValueError):
            mon.progress(np.array([1.0, np.nan, 2.0]))

    def test_invalid_window_raises(self):
        with pytest.raises(ValueError):
            LatentProgressMonitor(window=1)

    def test_stall_rise_threshold(self):
        # gentle recent decline smaller than stall_rise still stalls
        mon = LatentProgressMonitor(window=4, stall_rise=0.5)
        hist = np.array([5.0, 4.8, 4.7, 4.6])  # recent trend -0.1 > -0.5
        monotonicity, stall = mon.progress(hist)
        assert stall is True
        # a clear decline beyond the threshold does not stall
        hist2 = np.array([5.0, 4.0, 3.0, 2.0])  # trend -1.0 < -0.5
        assert mon.progress(hist2)[1] is False

    def test_cfg_overrides(self):
        mon = LatentProgressMonitor(cfg={"verify_repair": {"progress_window": 4}})
        assert mon.window == 4

    def test_returns_plain_python_types(self):
        mon = LatentProgressMonitor()
        monotonicity, stall = mon.progress(np.linspace(5.0, 1.0, 10))
        assert isinstance(monotonicity, float)
        assert isinstance(stall, bool)