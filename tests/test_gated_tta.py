"""Gated TTA tests (proposal §4.5/§5.5; INTERFACES.md §4.10).

Pure-numpy surface (energy gate, replay buffer, ``_should_accept``, config
parsing) runs locally without torch. Torch-dependent parts (``inject_lora``,
``GatedTTA.update``) are gated with ``pytest.importorskip("torch")`` inside
the test functions so the numpy tests still run in the local uv venv.

All synthetic transitions/energies below are MOCK — pipeline check only,
not research results.
"""

from __future__ import annotations

import numpy as np
import pytest

from jaguar.tta.gated_tta import (
    GatedTTA,
    ReplayBuffer,
    energy_gate_accept,
    has_lora,
    inject_lora,
    lora_parameters,
)

# ---------------------------------------------------------------------------
# helpers (MOCK synthetic data)
# ---------------------------------------------------------------------------


def _tr(i: int, episode: int = 0, patches: int = 2, dim: int = 4) -> dict:
    """One synthetic transition tagged with index ``i`` (MOCK values)."""
    return {
        "z_t": np.full((patches, dim), float(i)),
        "action": np.full(dim, float(i) * 0.1),
        "margin": float(i),
        "z_next": np.full((patches, dim), float(i) + 1.0),
        "episode_id": episode,
    }


def _tta(cfg=None) -> GatedTTA:
    """GatedTTA on the pure-numpy path (no predictor / energy function)."""
    return GatedTTA(predictor=None, energy_fn=None, cfg=cfg)


# ---------------------------------------------------------------------------
# energy gate truth table (pure numpy)
# ---------------------------------------------------------------------------


def test_gate_truth_table():
    """Accept iff new < old − ε (strict); boundary and regressions reject."""
    assert energy_gate_accept(0.90, 1.00, 0.05) is True  # Δ=0.10 > ε
    assert energy_gate_accept(0.95, 1.00, 0.05) is False  # Δ == ε → strict reject
    assert energy_gate_accept(0.96, 1.00, 0.05) is False  # Δ < ε
    assert energy_gate_accept(1.20, 1.00, 0.05) is False  # energy got worse


def test_gate_epsilon_zero_edge():
    """ε=0: any strict improvement accepts; equality rejects."""
    assert energy_gate_accept(0.999, 1.0, 0.0) is True
    assert energy_gate_accept(1.0, 1.0, 0.0) is False
    assert energy_gate_accept(1.0001, 1.0, 0.0) is False


# ---------------------------------------------------------------------------
# replay buffer (pure numpy)
# ---------------------------------------------------------------------------


def test_replay_capacity_evicts_oldest():
    """Adding beyond capacity evicts the oldest transitions (ring)."""
    buf = ReplayBuffer(capacity=5, seed=0)
    for i in range(12):
        buf.add(_tr(i, episode=0))
    assert len(buf) == 5
    out = buf.sample(5, current_frac=1.0)
    # oldest (indices 0..6) gone; only the last five survive
    assert sorted(out["margin"].tolist()) == [7.0, 8.0, 9.0, 10.0, 11.0]


def test_replay_sample_mixing_ratio():
    """current_frac controls the current-episode share (without replacement)."""
    buf = ReplayBuffer(capacity=200, seed=0)
    for i in range(60):
        buf.add(_tr(i, episode=0))  # past
    for i in range(60, 100):
        buf.add(_tr(i, episode=1))  # current (most recent episode_id)
    assert buf.current_episode == 1

    out = buf.sample(20, current_frac=0.5)
    eps = out["episode_id"]
    assert eps.shape == (20,)
    assert int((eps == 1).sum()) == 10

    out2 = buf.sample(20, current_frac=0.75)
    assert int((out2["episode_id"] == 1).sum()) == 15


def test_replay_sample_refills_when_current_pool_small():
    """Deficit in the current pool is refilled from the past pool."""
    buf = ReplayBuffer(capacity=50, seed=1)
    for i in range(10):
        buf.add(_tr(i, episode=0))  # past pool = 10
    for i in range(10, 13):
        buf.add(_tr(i, episode=1))  # current pool = 3
    out = buf.sample(10, current_frac=0.5)
    assert int((out["episode_id"] == 1).sum()) == 3  # min(5, 3)
    assert len(out["margin"]) == 10


def test_replay_empty_buffer_raises():
    """Sampling from an empty buffer is an error."""
    buf = ReplayBuffer(capacity=4)
    with pytest.raises(ValueError):
        buf.sample(1)


def test_replay_invalid_inputs_raise():
    """n, current_frac, capacity and missing keys are validated."""
    buf = ReplayBuffer(capacity=4, seed=0)
    buf.add(_tr(0))
    with pytest.raises(ValueError):
        buf.sample(0)
    with pytest.raises(ValueError):
        buf.sample(5)  # more than stored
    with pytest.raises(ValueError):
        buf.sample(1, current_frac=1.5)
    with pytest.raises(ValueError):
        buf.sample(1, current_frac=-0.1)
    with pytest.raises(KeyError):
        buf.add({"z_t": np.zeros((2, 3))})  # missing required keys
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=0)


def test_replay_determinism_same_seed():
    """Same seed + same inserts → identical draws."""

    def build():
        buf = ReplayBuffer(capacity=30, seed=42)
        for i in range(20):
            buf.add(_tr(i, episode=i % 2))
        return buf

    a = build().sample(8, 0.5)
    b = build().sample(8, 0.5)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_replay_sample_shapes_and_keys():
    """sample returns one stacked ndarray per transition key."""
    buf = ReplayBuffer(capacity=10, seed=0)
    for i in range(6):
        buf.add(_tr(i, episode=i % 2))
    out = buf.sample(4, 0.5)
    assert set(out) == {"z_t", "action", "margin", "z_next", "episode_id"}
    assert out["z_t"].shape == (4, 2, 4)
    assert out["action"].shape == (4, 4)
    assert out["margin"].shape == (4,)
    assert out["episode_id"].shape == (4,)


# ---------------------------------------------------------------------------
# GatedTTA pure logic + config (no torch)
# ---------------------------------------------------------------------------


def test_should_accept_mean_improvement():
    """_should_accept compares mean window energies against ε."""
    tta = _tta({"epsilon": 0.05})
    assert tta._should_accept([0.80, 0.85], [1.00, 1.05]) is True  # Δ=0.20
    assert tta._should_accept([0.96, 0.97], [1.00, 1.00]) is False  # Δ=0.035
    assert tta._should_accept([1.00, 1.00], [1.00, 1.00]) is False  # no gain
    assert tta._should_accept([1.10], [1.00]) is False  # regression


def test_should_accept_boundary_strict():
    """Improvement of exactly ε rejects (strict <, §4.10 contract form)."""
    tta = _tta({"epsilon": 0.1})
    assert tta._should_accept([0.90], [1.00]) is False
    assert tta._should_accept([0.89], [1.00]) is True


def test_should_accept_empty_window_rejects():
    """No evidence ⇒ safe default: roll back."""
    tta = _tta({"epsilon": 0.0})
    assert tta._should_accept([], []) is False
    assert tta._should_accept([0.1], []) is False
    assert tta._should_accept([], [0.1]) is False


def test_should_accept_accepts_ndarrays():
    """Window inputs may be lists or ndarrays."""
    tta = _tta({"epsilon": 0.05})
    assert tta._should_accept(np.array([0.7, 0.8]), np.array([1.0, 1.0])) is True


def test_gated_tta_cfg_namespace_forms():
    """tta namespace reads: flat dict, nested dict, dotted Config, defaults."""
    t1 = _tta(
        {
            "epsilon": 0.1,
            "window": 7,
            "lora_rank": 4,
            "lora_alpha": 8,
            "replay_capacity": 100,
        }
    )
    assert (t1.epsilon, t1.window_size) == (0.1, 7)
    assert (t1.lora_rank, t1.lora_alpha, t1.replay_capacity) == (4, 8, 100)

    t2 = _tta({"tta": {"epsilon": 0.2, "window": 5}})
    assert (t2.epsilon, t2.window_size) == (0.2, 5)

    class _FakeConfig:
        def get(self, dotted, default=None):
            table = {"tta.epsilon": 0.3, "tta.window": 9}
            return table.get(dotted, default)

    t3 = _tta(_FakeConfig())
    assert (t3.epsilon, t3.window_size) == (0.3, 9)

    # defaults match the §3 tta namespace
    t4 = _tta(None)
    assert (t4.epsilon, t4.window_size) == (0.05, 20)
    assert (t4.lora_rank, t4.lora_alpha, t4.replay_capacity) == (8, 16, 10000)
    assert t4.replay.capacity == 10000


def test_no_module_level_torch_import():
    """Both tta modules stay importable without torch (lazy imports only)."""
    import inspect

    import jaguar.tta.advantage_distill as ad
    import jaguar.tta.gated_tta as gt

    for mod in (gt, ad):
        for line in inspect.getsource(mod).splitlines():
            assert not line.startswith("import torch"), mod.__name__
            assert not line.startswith("from torch"), mod.__name__


# ---------------------------------------------------------------------------
# torch-gated: inject_lora
# ---------------------------------------------------------------------------


def test_inject_lora_freezes_base_and_keeps_output():
    """inject_lora freezes base params, adds trainable A/B, output unchanged."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 4)
            self.b = nn.Sequential(nn.Linear(4, 4), nn.ReLU())

        def forward(self, x):
            return self.b(self.a(x))

    torch.manual_seed(0)
    net = Net()
    x = torch.randn(3, 4)
    out0 = net(x).detach().clone()

    ret = inject_lora(net, rank=2, alpha=4, dropout=0.0)
    assert ret is net  # same module, modified in place
    assert has_lora(net)

    lora_ps = list(lora_parameters(net))
    assert len(lora_ps) == 4  # A and B for each of the two linears
    assert all(p.requires_grad for p in lora_ps)

    # every non-LoRA parameter is frozen (backbone frozen, §4.5)
    for m in net.modules():
        if getattr(m, "is_lora", False):
            continue
        for p in m.parameters(recurse=False):
            assert not p.requires_grad

    # lora_B zero-init ⇒ output unchanged at injection time
    assert torch.allclose(net(x), out0, atol=1e-6)


def test_inject_lora_idempotent():
    """Re-injection does not double-wrap adapters."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 4)

    torch.manual_seed(0)
    net = Net()
    inject_lora(net, rank=2)
    n1 = len(list(lora_parameters(net)))
    inject_lora(net, rank=2)
    n2 = len(list(lora_parameters(net)))
    assert n1 == n2 == 2


def test_inject_lora_rejects_non_module():
    """Non-module input raises TypeError (before any torch use)."""
    with pytest.raises(TypeError):
        inject_lora(object())


def test_inject_lora_without_linear_raises():
    """A module with no nn.Linear submodules cannot be adapted."""
    pytest.importorskip("torch")
    import torch.nn as nn

    class NoLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.relu = nn.ReLU()

    with pytest.raises(ValueError):
        inject_lora(NoLinear())


# ---------------------------------------------------------------------------
# torch-gated: GatedTTA.update
# ---------------------------------------------------------------------------


def _mock_predictor(torch, patches: int = 2, dim: int = 3):
    """Tiny predictor exposing rollout(z0, actions, steps) → (B, M, steps, P, d)."""
    import torch.nn as nn

    class MockPredictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(patches * dim, patches * dim)

        def rollout(self, z0, actions, steps=1):
            b, p, d = z0.shape
            pred = self.fc(z0.reshape(b, p * d)).reshape(b, p, d)
            return pred.unsqueeze(1).unsqueeze(2).expand(b, 1, steps, p, d)

    return MockPredictor()


def test_gated_tta_update_rejects_and_rolls_back():
    """Impossible gate (ε=1e9) ⇒ reject, exact parameter rollback, side effects kept."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)

    pred = _mock_predictor(torch)
    inject_lora(pred, rank=2, alpha=4)
    snap = [p.detach().clone() for p in lora_parameters(pred)]

    tta = GatedTTA(pred, None, {"epsilon": 1e9, "window": 4, "lr": 0.01})
    z_t = rng.normal(size=(2, 3))
    tr = {
        "z_t": z_t,
        "action": rng.normal(size=3),
        "margin": 1.0,
        "z_next": z_t + 0.3,
        "episode_id": 0,
    }
    decision = tta.update(tr)

    assert set(decision) == {"accepted", "old_energy", "new_energy"}
    assert decision["accepted"] is False
    assert isinstance(decision["old_energy"], float)
    assert isinstance(decision["new_energy"], float)
    # rollback restores the pre-step adapter parameters exactly
    for p, s in zip(lora_parameters(pred), snap):
        assert torch.equal(p.detach(), s)
    # bookkeeping still recorded
    assert len(tta.replay) == 1
    assert len(tta.window) == 1
    assert tta.n_updates == 1
    assert tta.n_accepted == 0


def test_gated_tta_update_accepts_forced_and_commits_step():
    """Forced accept (ε=-1e9 ⇒ gate always passes) commits the 1-step gradient.

    MOCK setup: determinism comes from the forced gate, not from gradient
    direction. The committed-step assertion checks the torch backward/step
    path ran: ``lora_B`` is zero-init, so a committed step must make it
    nonzero (``lora_A``'s gradient vanishes at B=0 by LoRA construction).
    """
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)

    pred = _mock_predictor(torch)
    inject_lora(pred, rank=4, alpha=8)  # pre-inject so we can snapshot B
    b_before = [
        p.detach().clone()
        for m in pred.modules()
        if getattr(m, "is_lora", False)
        for p in [m.lora_B]
    ]
    assert all(float(b.abs().sum()) == 0 for b in b_before)  # zero-init sanity

    tta = GatedTTA(
        pred,
        None,
        {"epsilon": -1e9, "window": 4, "lr": 0.01, "lora_rank": 4, "lora_alpha": 8},
    )
    z_t = rng.normal(size=(2, 3)) * 0.5
    tr = {
        "z_t": z_t,
        "action": rng.normal(size=3) * 0.1,
        "margin": 1.0,
        "z_next": z_t + 0.3,
        "episode_id": 0,
    }
    decision = tta.update(tr)

    assert decision["accepted"] is True
    assert tta.n_accepted == 1
    assert tta.n_updates == 1
    assert len(tta.replay) == 1
    assert len(tta.window) == 1
    b_after = [
        p.detach().clone()
        for m in pred.modules()
        if getattr(m, "is_lora", False)
        for p in [m.lora_B]
    ]
    assert any(not torch.equal(a, b) for a, b in zip(b_after, b_before)), (
        "committed update left lora_B untouched — gradient step did not run"
    )


def test_gated_tta_update_lazy_injects_lora():
    """update() injects LoRA adapters lazily on first use (MOCK setup)."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    pred = _mock_predictor(torch)
    assert not has_lora(pred)
    tta = GatedTTA(pred, None, {"epsilon": -1e9, "window": 2, "lr": 0.01})
    tr = {
        "z_t": rng.normal(size=(2, 3)),
        "action": rng.normal(size=3),
        "margin": 0.5,
        "z_next": rng.normal(size=(2, 3)),
        "episode_id": 0,
    }
    decision = tta.update(tr)
    assert has_lora(pred)
    assert decision["accepted"] is True
    assert len(list(lora_parameters(pred))) == 2  # A and B of the one wrapped Linear


def test_gated_tta_update_uses_energy_fn_positional():
    """energy_fn is called with the §5.1 positional convention; old_energy matches."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)

    pred = _mock_predictor(torch)
    inject_lora(pred, rank=2, alpha=4)

    seen = {}

    def energy_fn(pred_z, goal, region_weights, ensemble_var, feasibility, balance):
        seen["shapes"] = (
            tuple(pred_z.shape),
            tuple(goal.shape),
            tuple(region_weights.shape),
            ensemble_var,
            feasibility,
            balance,
        )
        return (pred_z - goal).abs().mean(dim=(1, 2))

    tta = GatedTTA(pred, energy_fn, {"epsilon": 1e9, "window": 2})
    z_t = rng.normal(size=(2, 3))
    tr = {
        "z_t": z_t,
        "action": np.zeros(3),
        "margin": 0.5,
        "z_next": z_t + 0.2,
        "episode_id": 0,
    }
    decision = tta.update(tr)
    assert decision["accepted"] is False  # ε=1e9 forces reject regardless

    # §5.1 positional order: (pred (B,P,d), goal (B,P,d), region_weights (B,1,P),
    # ensemble_var, feasibility, balance) with the None-able tail terms skipped.
    assert seen["shapes"] == ((1, 2, 3), (1, 2, 3), (1, 1, 2), None, None, None)

    # parameters were rolled back ⇒ recompute the pre-step energy and compare
    with torch.no_grad():
        z = torch.as_tensor(z_t, dtype=torch.float32)[None]
        p = pred.rollout(z, torch.zeros(1, 1, 3), steps=1)
        pred_z = p.mean(dim=1)[:, 0]
        goal = torch.as_tensor(z_t + 0.2, dtype=torch.float32)[None]
        expected = float((pred_z - goal).abs().mean())
    assert decision["old_energy"] == pytest.approx(expected, rel=1e-5, abs=1e-7)


def test_gated_tta_update_requires_torch_predictor():
    """A non-torch predictor raises TypeError on the update path."""
    pytest.importorskip("torch")
    tta = GatedTTA(object(), None, {"epsilon": 0.05})
    with pytest.raises(TypeError):
        tta.update(
            {
                "z_t": np.zeros((2, 3)),
                "action": np.zeros(3),
                "margin": 1.0,
                "z_next": np.zeros((2, 3)),
                "episode_id": 0,
            }
        )