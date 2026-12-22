"""Tests for the adaptive dual-speed planner (gate predicate + path routing).

Covers INTERFACES.md §4.8 and proposal §4.4 / §5.4 (v0.14 adaptive
dual-speed design), plan items P3.2 / P3.5:

* ``gate_predicate`` truth table — each of the four escalation triggers
  fires alone, all-quiet does not fire, exact-threshold boundaries do not
  fire (strict comparisons), custom thresholds respected;
* fast path taken when the single latent quick-check passes;
* escalation taken per trigger, with the §5.4 wiring (K candidates ->
  vectorized verification -> top-n -> warm-start CEM);
* ``h_exec`` receding-horizon slicing (and clamping to chunk length);
* ``escalation_rate`` (the A2 metric ``p``) accumulating over mixed cycles;
* the §5.1 positional energy-call convention (enforced with a
  positional-only mock) and §5.2 duck-typed call shapes;
* torch-free tensor conversion via ``hasattr(x, "detach")``;
* §3 planner-namespace config defaults and Config/nested/flat access.

MOCK — pipeline check only, not research results. Every model below is a
duck-typed numpy mock; torch is never imported (it is not installed in the
local venv by design). The latency figures quoted in the proposal
(~40-60 ms fast path, <100 ms escalation, 70-90% / 10-30% cycle split) are
proposal *targets*, NOT measurements made by these tests.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
import pytest

from jaguar.planner.adaptive_planner import (
    AdaptiveDualSpeedPlanner,
    PlanResult,
    gate_predicate,
)

# ---------------------------------------------------------------------------
# Shared mock geometry (small for speed; canonical dims live in §2)
# ---------------------------------------------------------------------------

P = 4  # patches (mock; canonical 576)
D_LAT = 3  # latent width (mock; canonical 384)
H = 16  # chunk length (canonical CHUNK_H)
D_ACT = 8  # action width (mock; canonical 78)
M_HEADS = 2  # ensemble heads (canonical M_ENSEMBLE = 4)
R_REG = 2  # grounding regions
SUB_DIM = 6
PROPRIO_DIM = 5
ENV_DIM = 4

TEST_CFG = {
    "planner": {
        "h_exec": 2,
        "horizon": 3,
        "k_fast_n": 1,
        "k_esc_n": 4,
        "top_n": 2,
        "euler_steps": 4,
        "tau_e": 1.0,
        "tau_v": 0.5,
        "tau_m": 0.1,
    }
}


class FakeTensor:
    """MOCK torch-like tensor: ``detach().cpu().numpy()`` chain, no torch.

    Exercises the INTERFACES §0.3 duck-typing rule (``hasattr(x,
    "detach")``) in a torch-free environment.
    """

    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr)

    def detach(self) -> "FakeTensor":
        return self

    def cpu(self) -> "FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class MockFlowPolicy:
    """MOCK — pipeline check only, not research results.

    ``sample(cond, n, steps)`` returns ``(n, H, D_ACT)`` chunks: either
    seeded Gaussian noise or a deterministic ``chunk_builder(i)`` per
    candidate. Records every call (including the ``cond`` object identity)
    so tests can assert the §5.2 call convention and cond pass-through.
    """

    def __init__(
        self,
        seed: int = 0,
        chunk_builder: Optional[Callable[[int], np.ndarray]] = None,
        wrap: bool = False,
    ):
        self.rng = np.random.default_rng(seed)
        self.chunk_builder = chunk_builder
        self.wrap = wrap
        self.calls: list[dict[str, Any]] = []
        self.last: Optional[np.ndarray] = None

    def sample(self, cond: dict, n: int = 1, steps: int = 4) -> Any:
        self.calls.append({"n": n, "steps": steps, "cond": cond})
        if self.chunk_builder is not None:
            arr = np.stack([self.chunk_builder(i) for i in range(n)])
        else:
            arr = self.rng.normal(size=(n, H, D_ACT))
        self.last = arr
        if self.wrap:
            return FakeTensor(arr)
        return arr


class MockPredictor:
    """MOCK — pipeline check only, not research results.

    ``rollout(z0, actions, steps=)`` returns ``(B, M, S, P, d)`` per §4.1:
    ``z0`` broadcast plus an action-summary term (so chunks with different
    means score differently) plus a head-offset structure. ``head_spread``
    controls the M-head variance: 0.0 -> identical heads (variance ~0),
    ``s`` -> head offsets ``{0, s, 2s, ...}`` giving head variance
    ``s^2 * var(arange(M))`` (for M=2: ``s^2 / 4``).
    """

    def __init__(self, head_spread: float = 0.0, gain: float = 1.0, wrap: bool = False):
        self.head_spread = head_spread
        self.gain = gain
        self.wrap = wrap
        self.rollout_calls: list[dict[str, Any]] = []

    def rollout(self, z0, actions, steps=None, proprio=None, feas=None) -> Any:
        z0 = np.asarray(z0, dtype=float)
        actions = np.asarray(actions, dtype=float)
        B = z0.shape[0]
        P_, d_ = z0.shape[1], z0.shape[2]
        S = int(steps) if steps is not None else actions.shape[1]
        self.rollout_calls.append({"B": B, "S": S, "actions": actions.shape})
        summary = actions.reshape(B, -1).mean(axis=1)  # (B,)
        base = z0[:, None, None] + self.gain * summary[:, None, None, None, None]
        if self.head_spread > 0:
            head_off = (np.arange(M_HEADS) * self.head_spread).reshape(1, M_HEADS, 1, 1, 1)
        else:
            head_off = np.zeros((1, M_HEADS, 1, 1, 1))
        out = np.repeat(base, M_HEADS, axis=1) + head_off  # (B,M,1,P,d)
        out = np.broadcast_to(out, (B, M_HEADS, S, P_, d_)).copy()
        if self.wrap:
            return FakeTensor(out)
        return out


class MockEnergy:
    """MOCK — pipeline check only, not research results.

    Positional-only callable enforcing the §5.1 hard contract
    ``energy_fn(pred_z, goal, region_weights, ensemble_var, feasibility,
    balance)`` — a keyword call raises ``TypeError``. Three scoring modes:

    * ``"constant"``: every sample scores ``self.score``;
    * ``"mean"``: ``scale * mean(pred_z)`` per sample (action-sensitive);
    * ``"distance"``: ``scale * mean(|pred_z - goal|)`` per sample.

    Records the shapes of all six positional arguments per call.
    """

    def __init__(self, mode: str = "constant", score: float = 0.0, scale: float = 1.0, wrap: bool = False):
        if mode not in ("constant", "mean", "distance"):
            raise ValueError(f"unknown mock energy mode {mode!r}")
        self.mode = mode
        self.score = score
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
        B = pred_z.shape[0]
        if self.mode == "constant":
            out = np.full((B,), self.score)
        elif self.mode == "mean":
            out = pred_z.mean(axis=(1, 2)) * self.scale
        else:
            out = np.abs(pred_z - goal).mean(axis=(1, 2)) * self.scale
        if self.wrap:
            return FakeTensor(out)
        return out


class MockCEM:
    """MOCK — pipeline check only, not research results.

    Mimics the §4.7 contract: ``refine(init_candidates (n, D), score_fn)``
    scores the initial candidates and returns the lowest-cost one as a
    flat ``(D,)`` vector. Records the init shape and every ``score_fn``
    batch shape it receives.
    """

    def __init__(self, wrap: bool = False):
        self.wrap = wrap
        self.refine_calls: list[dict[str, Any]] = []

    def refine(self, init_candidates, score_fn) -> Any:
        init = np.asarray(init_candidates, dtype=float)
        entry: dict[str, Any] = {"init_shape": init.shape, "score_shapes": []}
        self.refine_calls.append(entry)

        def scored(x):
            x = np.asarray(x, dtype=float)
            entry["score_shapes"].append(x.shape)
            return np.asarray(score_fn(x), dtype=float)

        costs = scored(init)
        best = init[int(np.argmin(costs))]
        if self.wrap:
            return FakeTensor(best)
        return best


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_planner(
    cfg_over: Optional[dict] = None,
    flow: Optional[MockFlowPolicy] = None,
    pred: Optional[MockPredictor] = None,
    energy: Optional[MockEnergy] = None,
    cem: Optional[MockCEM] = None,
    cfg: Any = None,
) -> AdaptiveDualSpeedPlanner:
    """Build a planner over mocks with the small TEST_CFG (or ``cfg``)."""
    if cfg is None:
        cfg = {"planner": dict(TEST_CFG["planner"])}
        if cfg_over:
            cfg["planner"].update(cfg_over)
    return AdaptiveDualSpeedPlanner(
        flow or MockFlowPolicy(), pred or MockPredictor(), energy or MockEnergy(), cem or MockCEM(), cfg=cfg
    )


def scene():
    """Single-sample scene inputs per the §4.8 ``plan`` signature."""
    z_t = np.zeros((P, D_LAT))
    goal = np.ones((P, D_LAT))
    rw = np.ones((R_REG, P))
    cond = {
        "z_t": z_t[None],
        "goal": goal[None],
        "subtask_emb": np.zeros((1, SUB_DIM)),
        "proprio": np.zeros((1, PROPRIO_DIM)),
        "env": np.zeros((1, ENV_DIM)),
    }
    proprio = np.zeros(PROPRIO_DIM)
    feas = np.array([1.0, 0.0, 0.0])  # healthy balance margin
    balance = np.array([0.5])
    return z_t, goal, rw, cond, proprio, feas, balance


def det_chunks(scale: float):
    """Deterministic chunk builder: candidate i is ``(i+1)*scale`` everywhere."""
    return lambda i: np.full((H, D_ACT), (i + 1) * scale)


# ---------------------------------------------------------------------------
# gate_predicate truth table (§5.4(0))
# ---------------------------------------------------------------------------


class TestGatePredicate:
    def test_all_quiet_does_not_fire(self):
        assert gate_predicate(0.0, 0.0, 1.0, False) is False

    def test_each_trigger_alone_fires(self):
        # trigger 1: quick-check energy too high
        assert gate_predicate(1.5, 0.0, 1.0, False) is True
        # trigger 2: ensemble variance too high (N3 risk signal)
        assert gate_predicate(0.0, 0.6, 1.0, False) is True
        # trigger 3: J0 balance-margin violation
        assert gate_predicate(0.0, 0.0, 0.05, False) is True
        # trigger 4: contact-rich sub-task
        assert gate_predicate(0.0, 0.0, 1.0, True) is True

    def test_boundary_values_do_not_fire(self):
        # strict comparisons: values exactly at a threshold stay on the fast path
        assert gate_predicate(1.0, 0.0, 1.0, False) is False  # e_fast == tau_e
        assert gate_predicate(0.0, 0.5, 1.0, False) is False  # var_k == tau_v
        assert gate_predicate(0.0, 0.0, 0.1, False) is False  # margin == tau_m

    def test_just_past_boundary_fires(self):
        eps = 1e-9
        assert gate_predicate(1.0 + eps, 0.0, 1.0, False) is True
        assert gate_predicate(0.0, 0.5 + eps, 1.0, False) is True
        assert gate_predicate(0.0, 0.0, 0.1 - eps, False) is True

    def test_multiple_triggers_fire(self):
        assert gate_predicate(2.0, 1.0, 0.0, True) is True
        assert gate_predicate(1.5, 0.0, 0.05, False) is True  # two triggers

    def test_custom_thresholds_respected(self):
        assert gate_predicate(0.6, 0.0, 1.0, False, tau_e=1.0) is False
        assert gate_predicate(0.6, 0.0, 1.0, False, tau_e=0.5) is True
        assert gate_predicate(0.0, 0.4, 1.0, False, tau_v=0.5) is False
        assert gate_predicate(0.0, 0.4, 1.0, False, tau_v=0.3) is True
        assert gate_predicate(0.0, 0.0, 0.2, False, tau_m=0.1) is False
        assert gate_predicate(0.0, 0.0, 0.2, False, tau_m=0.3) is True

    def test_is_pure_function(self):
        args = (0.7, 0.2, 0.5, False)
        first = gate_predicate(*args)
        for _ in range(3):
            assert gate_predicate(*args) == first
        assert first is False


# ---------------------------------------------------------------------------
# Path routing (§4.4)
# ---------------------------------------------------------------------------


class TestPathRouting:
    def test_fast_path_when_quick_check_passes(self):
        flow, pred = MockFlowPolicy(), MockPredictor()
        energy = MockEnergy(mode="constant", score=0.0)
        cem = MockCEM()
        planner = make_planner(flow=flow, pred=pred, energy=energy, cem=cem)
        res = planner.plan(*scene(), contact_rich=False)

        assert isinstance(res, PlanResult)
        assert res.path == "fast"
        assert res.action.shape == (2, D_ACT)  # (h_exec, D)
        # the fast chunk is candidate 0 of the single fast sample, first h_exec steps
        np.testing.assert_allclose(res.action, flow.last[0][:2])
        # flow head called once, with n=k_fast_n and steps=euler_steps (§5.2)
        assert len(flow.calls) == 1
        assert flow.calls[0]["n"] == 1
        assert flow.calls[0]["steps"] == 4
        # CEM never invoked on the fast path
        assert cem.refine_calls == []
        # counters + A2 rate
        assert planner.n_cycles == 1
        assert planner.n_escalations == 0
        assert planner.escalation_rate == 0.0

    def test_fast_path_k_fast_n_gt1_picks_best_chunk(self):
        flow = MockFlowPolicy(chunk_builder=det_chunks(0.5))
        energy = MockEnergy(mode="mean")  # score(b) = mean of chunk b = (b+1)*0.5
        planner = make_planner(cfg_over={"k_fast_n": 3}, flow=flow, energy=energy)
        res = planner.plan(*scene())
        assert res.path == "fast"
        assert flow.calls[0]["n"] == 3
        # best (lowest-energy) chunk is candidate 0 -> all 0.5 values
        np.testing.assert_allclose(res.action, np.full((2, D_ACT), 0.5))
        assert res.diagnostics["n_candidates"] == 3
        assert res.diagnostics["selected_fast"] == 0

    @pytest.mark.parametrize(
        "trigger,build",
        [
            ("energy", lambda: dict(energy=MockEnergy(mode="constant", score=5.0))),
            ("variance", lambda: dict(pred=MockPredictor(head_spread=2.0))),
            ("margin", lambda: dict()),
            ("contact", lambda: dict()),
        ],
    )
    def test_escalation_per_trigger(self, trigger, build):
        kwargs = build()
        flow = MockFlowPolicy()
        pred = kwargs.get("pred", MockPredictor())
        energy = kwargs.get("energy", MockEnergy(mode="constant", score=0.0))
        cem = MockCEM()
        planner = make_planner(flow=flow, pred=pred, energy=energy, cem=cem)
        z_t, goal, rw, cond, proprio, feas, balance = scene()
        if trigger == "margin":
            feas = np.array([0.05, 0.0, 0.0])  # margin < tau_m
        contact = trigger == "contact"
        res = planner.plan(z_t, goal, rw, cond, proprio, feas, balance, contact_rich=contact)

        assert res.path == "escalate"
        assert res.diagnostics["triggers"][trigger if trigger != "contact" else "contact_rich"] is True
        assert planner.n_escalations == 1
        assert planner.escalation_rate == 1.0
        # §5.4 wiring: fast probe (n=k_fast_n) then escalation proposal (n=k_esc_n)
        assert [c["n"] for c in flow.calls] == [1, 4]
        assert all(c["steps"] == 4 for c in flow.calls)
        # CEM received the top-n flattened chunks (top_n=2, H*D_ACT=128)
        assert cem.refine_calls[0]["init_shape"] == (2, H * D_ACT)
        # action is the refined chunk's first h_exec steps
        assert res.action.shape == (2, D_ACT)

    def test_escalation_selects_top_n_and_refines(self):
        # deterministic chunks with clearly separated energies: scores [1,2,3,4]
        flow = MockFlowPolicy(chunk_builder=det_chunks(1.0))
        pred = MockPredictor(head_spread=0.0)
        energy = MockEnergy(mode="mean")
        cem = MockCEM()
        planner = make_planner(flow=flow, pred=pred, energy=energy, cem=cem)
        res = planner.plan(*scene(), contact_rich=True)  # trigger 4 fires the gate

        assert res.path == "escalate"
        diag = res.diagnostics
        assert diag["n_candidates"] == 4
        assert diag["top_indices"] == [0, 1]  # two lowest energies
        assert diag["top_energies"] == pytest.approx([1.0, 2.0])
        assert diag["best_top_energy"] == pytest.approx(1.0)
        # CEM scored the top-2 init and returned candidate 0 (lowest cost)
        assert cem.refine_calls[0]["score_shapes"][0] == (2, H * D_ACT)
        np.testing.assert_allclose(res.action, np.full((2, D_ACT), 1.0))

    def test_escalation_rollout_batches(self):
        flow, pred = MockFlowPolicy(), MockPredictor()
        energy = MockEnergy(mode="constant", score=5.0)
        cem = MockCEM()
        planner = make_planner(flow=flow, pred=pred, energy=energy, cem=cem)
        planner.plan(*scene())
        # B=1 fast probe, B=4 escalation verification, B=2 CEM init scoring
        assert [c["B"] for c in pred.rollout_calls] == [1, 4, 2]
        assert all(c["S"] == 3 for c in pred.rollout_calls)  # steps=horizon

    def test_h_exec_slicing_and_clamping(self):
        planner = make_planner(cfg_over={"h_exec": 2})
        res = planner.plan(*scene())
        assert res.action.shape == (2, D_ACT)
        # h_exec beyond the chunk length clamps to H
        planner2 = make_planner(cfg_over={"h_exec": 20})
        res2 = planner2.plan(*scene())
        assert res2.action.shape == (H, D_ACT)
        assert res2.diagnostics["h_exec"] == H


# ---------------------------------------------------------------------------
# A2 escalation-rate accumulation
# ---------------------------------------------------------------------------


class TestEscalationRate:
    def test_rate_before_any_cycle_is_zero(self):
        planner = make_planner()
        assert planner.escalation_rate == 0.0
        assert planner.n_cycles == 0

    def test_rate_accumulates_over_mixed_cycles(self):
        energy = MockEnergy(mode="constant", score=0.0)
        planner = make_planner(energy=energy)
        s = scene()
        planner.plan(*s)  # 1 fast
        planner.plan(*s, contact_rich=True)  # 2 escalate (trigger 4)
        planner.plan(*s)  # 3 fast
        energy.score = 5.0
        planner.plan(*s)  # 4 escalate (trigger 1)
        energy.score = 0.0
        planner.plan(*s)  # 5 fast

        assert planner.n_cycles == 5
        assert planner.n_escalations == 2
        assert planner.escalation_rate == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# §5.1 positional energy convention + call shapes
# ---------------------------------------------------------------------------


class TestEnergyContract:
    def test_positional_call_shapes_fast_path(self):
        energy = MockEnergy(mode="constant", score=0.0)
        planner = make_planner(energy=energy)
        planner.plan(*scene())
        assert len(energy.calls) == 1
        call = energy.calls[0]
        assert call["pred_z"] == (1, P, D_LAT)
        assert call["goal"] == (1, P, D_LAT)
        assert call["region_weights"] == (1, R_REG, P)
        assert call["ensemble_var"] == (1, P, D_LAT)
        assert call["feasibility"] == (1, 3)
        assert call["balance"] == (1, 1)

    def test_positional_only_mock_rejects_keywords(self):
        # the mock is positional-only; a keyword call must raise TypeError,
        # proving the planner cannot accidentally deviate from §5.1
        energy = MockEnergy()
        z = np.zeros((1, P, D_LAT))
        with pytest.raises(TypeError):
            energy(pred_z=z, goal=z, region_weights=np.ones((1, R_REG, P)),
                   ensemble_var=None, feasibility=None, balance=None)

    def test_optional_feasibility_and_balance(self):
        energy = MockEnergy(mode="constant", score=0.0)
        planner = make_planner(energy=energy)
        z_t, goal, rw, cond, proprio, _, _ = scene()
        res = planner.plan(z_t, goal, rw, cond, proprio, None, None)
        assert res.path == "fast"
        assert energy.calls[0]["feasibility"] is None
        assert energy.calls[0]["balance"] is None
        # margin unknown -> inf -> the margin trigger never fires
        assert res.diagnostics["margin"] == float("inf")
        assert res.diagnostics["triggers"]["margin"] is False


# ---------------------------------------------------------------------------
# Torch-free tensor conversion (§0.3)
# ---------------------------------------------------------------------------


class TestTensorConversion:
    def test_tensor_like_model_outputs_are_converted(self):
        flow = MockFlowPolicy(wrap=True)
        pred = MockPredictor(wrap=True)
        energy = MockEnergy(mode="constant", score=0.0, wrap=True)
        cem = MockCEM(wrap=True)
        planner = make_planner(flow=flow, pred=pred, energy=energy, cem=cem)
        res = planner.plan(*scene())
        assert res.path == "fast"
        assert isinstance(res.action, np.ndarray)
        assert res.action.shape == (2, D_ACT)

    def test_tensor_like_inputs_are_converted(self):
        planner = make_planner()
        z_t, goal, rw, cond, proprio, feas, balance = scene()
        res = planner.plan(
            FakeTensor(z_t), FakeTensor(goal), FakeTensor(rw), cond,
            FakeTensor(proprio), FakeTensor(feas), FakeTensor(balance),
        )
        assert res.path == "fast"

    def test_tensor_like_inputs_on_escalation(self):
        flow = MockFlowPolicy(wrap=True)
        energy = MockEnergy(mode="constant", score=5.0, wrap=True)
        planner = make_planner(flow=flow, energy=energy, cem=MockCEM(wrap=True))
        z_t, goal, rw, cond, proprio, feas, balance = scene()
        res = planner.plan(
            FakeTensor(z_t), FakeTensor(goal), FakeTensor(rw), cond,
            proprio, feas, balance,
        )
        assert res.path == "escalate"
        assert isinstance(res.action, np.ndarray)


# ---------------------------------------------------------------------------
# Config plumbing (§3 planner namespace)
# ---------------------------------------------------------------------------


class TestConfig:
    def test_defaults_match_interfaces_section3(self):
        # build directly with cfg=None to exercise the documented defaults
        planner = AdaptiveDualSpeedPlanner(
            MockFlowPolicy(), MockPredictor(), MockEnergy(), MockCEM(), cfg=None
        )
        assert planner.h_exec == 8
        assert planner.horizon == 8
        assert planner.k_fast_n == 1
        assert planner.k_esc_n == 32
        assert planner.top_n == 4
        assert planner.euler_steps == 4
        assert planner.tau_e == 1.0
        assert planner.tau_v == 0.5
        assert planner.tau_m == 0.1
        assert planner.contact_rich_subtasks == []
        # CEM hyperparameter defaults (§3) are resolved for integration
        assert planner.cem_iters == 3
        assert planner.cem_samples == 100
        assert planner.cem_elite_frac == 0.1
        assert planner.init_std == 0.05

    def test_nested_dict_config(self):
        planner = make_planner(cfg_over={"h_exec": 3, "tau_e": 2.5})
        assert planner.h_exec == 3
        assert planner.tau_e == 2.5

    def test_flat_dotted_config(self):
        cfg = {"planner.h_exec": 5, "planner.tau_v": 0.25}
        planner = AdaptiveDualSpeedPlanner(
            MockFlowPolicy(), MockPredictor(), MockEnergy(), MockCEM(), cfg=cfg
        )
        assert planner.h_exec == 5
        assert planner.tau_v == 0.25

    def test_jaguar_config_object(self):
        from jaguar.config import Config

        cfg = Config({"planner": {"h_exec": 4, "k_esc_n": 8}})
        planner = AdaptiveDualSpeedPlanner(
            MockFlowPolicy(), MockPredictor(), MockEnergy(), MockCEM(), cfg=cfg
        )
        assert planner.h_exec == 4
        assert planner.k_esc_n == 8
        # untouched keys fall back to §3 defaults
        assert planner.top_n == 4

    def test_invalid_config_raises(self):
        with pytest.raises(ValueError):
            make_planner(cfg_over={"h_exec": 0})
        with pytest.raises(ValueError):
            make_planner(cfg_over={"tau_e": -1.0})


# ---------------------------------------------------------------------------
# PlanResult contract + cond pass-through
# ---------------------------------------------------------------------------


class TestPlanResult:
    def test_valid_construction(self):
        r = PlanResult(action=np.zeros((2, 3)), path="fast", diagnostics={"e_fast": 0.0})
        assert r.action.shape == (2, 3)
        assert r.path == "fast"

    def test_invalid_path_raises(self):
        with pytest.raises(ValueError):
            PlanResult(action=np.zeros((2, 3)), path="sideways")

    def test_invalid_action_rank_raises(self):
        with pytest.raises(ValueError):
            PlanResult(action=np.zeros(3), path="fast")

    def test_cond_is_passed_through_untouched(self):
        flow = MockFlowPolicy()
        planner = make_planner(flow=flow)
        s = scene()
        planner.plan(*s)
        assert flow.calls[0]["cond"] is s[3]

    def test_diagnostics_required_keys(self):
        planner = make_planner()
        res = planner.plan(*scene())
        for key in ("e_fast", "var_k", "margin", "n_candidates"):
            assert key in res.diagnostics

    def test_input_shape_validation(self):
        planner = make_planner()
        s = scene()
        with pytest.raises(ValueError):
            planner.plan(np.zeros(P), *s[1:])  # z_t not 2-D
        with pytest.raises(ValueError):
            planner.plan(np.zeros((P, D_LAT)), np.zeros((P + 1, D_LAT)), *s[2:])  # goal mismatch
        with pytest.raises(ValueError):
            planner.plan(*s[:2], np.zeros((R_REG, P + 1)), *s[3:])  # region_weights patch mismatch