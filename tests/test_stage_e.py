"""Stage E self-improvement tests (plan item P6.7; proposal §7 Stage E,
§4.5–§4.7, §5.5–§5.6; INTERFACES.md §4.10/§4.13).

Pure-logic surface — safety-hook decisions (J0 margin pause, e-stop
adapter point), synthetic transition collection, chunk/advantage assembly,
mock-gate decisions, replay mixing — runs locally **without torch**.
Torch-gated parts (separate encoder LoRA injection, ``GatedTTA.update``
torch path, distillation loss) use ``pytest.importorskip("torch")`` inside
the test functions (INTERFACES.md §0.3).

All synthetic transitions/energies/margins below are MOCK — pipeline check
only, not research results. 【目標】thresholds (e.g. J0 margin ``tau_m``)
remain placeholders pending pilot calibration.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import jaguar.training.stage_e_self_improve as mod
from jaguar.config import Config
from jaguar.tta.advantage_distill import assemble_advantage, recap_weights
from jaguar.tta.gated_tta import GatedTTA, has_lora, lora_parameters
from jaguar.training.stage_e_self_improve import (
    MOCK_LABEL,
    RealRobotTransitionSource,
    SafetyMonitor,
    StageESelfImprove,
    SyntheticTransitionSource,
    TransitionSource,
    assemble_episode_advantages,
    build_distill_batch,
    chunk_episode_transitions,
    stage_e_run,
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _test_cfg(**overrides) -> dict:
    """Minimal nested-dict config; defaults mirror INTERFACES.md §3.

    Args:
        **overrides: Dotted-key overrides (e.g. ``"tta.window"``).

    Returns:
        Nested dict config (mutated by overrides).
    """
    cfg: dict = {
        "seed": 0,
        "training": {"seed": 0, "output_dir": "outputs"},
        "planner": {"h_exec": 8, "tau_m": 0.1},
        "tta": {
            "epsilon": 0.05,
            "window": 4,
            "lora_rank": 2,
            "lora_alpha": 4,
            "replay_capacity": 100,
            "gamma": 0.9,
            "beta": 1.0,
            "lr": 1e-3,
            "seed": 0,
        },
        "safety": {"pause_on_margin_violation": True, "estop_integration": None},
        "representation": {"mock": False, "lora_modules": ["proprio", "action"]},
        "data": {"synthetic": False},
        "stage_e": {"n_episodes": 2, "steps_per_episode": 16},
    }
    for key, value in overrides.items():
        parts = key.split(".")
        node = cfg
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return cfg


class _FixedEnergySource(SyntheticTransitionSource):
    """Synthetic source with scripted per-step energies (MOCK, controlled).

    Args:
        energies: List of ``(energy, energy_next)`` pairs, one per step.
        gates: Optional list of ``(energy_old, energy_new)`` mock-gate pairs.
        **kwargs: Passed to :class:`SyntheticTransitionSource`.
    """

    def __init__(self, energies, gates=None, **kwargs):
        super().__init__(**kwargs)
        self._energies = list(energies)
        self._gates = list(gates) if gates is not None else None

    def step(self) -> dict:
        """Return the next transition with the scripted energies (MOCK)."""
        tr = super().step()
        energy, energy_next = self._energies.pop(0)
        tr["energy"] = float(energy)
        tr["energy_next"] = float(energy_next)
        if self._gates is not None:
            old, new = self._gates.pop(0)
            tr["energy_old"] = float(old)
            tr["energy_new"] = float(new)
        return tr


def _steps(n: int, episode: int = 0, **source_kwargs) -> list:
    """Collect ``n`` synthetic steps for assembly tests (MOCK)."""
    src = SyntheticTransitionSource(**source_kwargs)
    src.start_episode(episode)
    return [src.step() for _ in range(n)]


# ---------------------------------------------------------------------------
# safety hooks (§4.7) — pure logic
# ---------------------------------------------------------------------------


def test_safety_fail_closed_missing_or_nan_margin():
    """Missing/NaN margin is a fail-closed violation; pause hook fires."""
    mon = SafetyMonitor(_test_cfg())
    d_missing = mon.check({"episode_id": 0})
    assert d_missing.margin_violation is True
    assert d_missing.paused is True  # pause_on_margin_violation default True
    mon2 = SafetyMonitor(_test_cfg())
    d_nan = mon2.check({"margin": float("nan"), "episode_id": 0})
    assert d_nan.margin_violation is True
    assert d_nan.margin is None  # non-finite normalized to None


def test_safety_pause_on_margin_violation_and_resume():
    """J0 margin violation pauses adaptation; resume() clears the pause."""
    mon = SafetyMonitor(_test_cfg())
    assert mon.check({"margin": 0.9, "episode_id": 0}).paused is False
    d = mon.check({"margin": 0.05, "episode_id": 0})
    assert d.margin_violation is True
    assert d.paused is True
    assert mon.paused is True
    assert mon.check({"margin": 0.9, "episode_id": 0}).paused is True  # stays paused
    assert mon.resume() is True
    assert mon.paused is False
    assert mon.check({"margin": 0.9, "episode_id": 0}).paused is False


def test_safety_no_pause_when_hook_disabled():
    """pause_on_margin_violation=false → violation detected, no pause."""
    mon = SafetyMonitor(_test_cfg(**{"safety.pause_on_margin_violation": False}))
    d = mon.check({"margin": 0.01, "episode_id": 0})
    assert d.margin_violation is True
    assert d.paused is False
    assert mon.paused is False


def test_safety_margin_threshold_default_and_override():
    """Default threshold = planner.tau_m (【目標】placeholder); override wins."""
    mon = SafetyMonitor(_test_cfg(**{"planner.tau_m": 0.15}))
    assert mon.margin_threshold == 0.15
    assert mon.check({"margin": 0.12, "episode_id": 0}).margin_violation is True
    mon2 = SafetyMonitor(_test_cfg(**{"safety.margin_threshold": 0.3}))
    assert mon2.margin_threshold == 0.3
    assert mon2.check({"margin": 0.12, "episode_id": 0}).margin_violation is True
    assert mon2.check({"margin": 0.5, "episode_id": 0}).margin_violation is False


def test_safety_estop_adapter_called_with_payload():
    """A provided e-stop adapter receives the event payload."""
    seen = []
    mon = SafetyMonitor(_test_cfg(), estop_adapter=lambda payload: seen.append(payload))
    d = mon.check({"margin": 0.9, "episode_id": 7, "estop": True})
    assert d.estop is True
    assert mon.n_estops == 1
    assert len(seen) == 1
    assert seen[0]["episode_id"] == 7
    assert seen[0]["estop"] is True
    assert mon.pending_estop_events == []  # adapter consumed it


def test_safety_estop_none_records_pending_event():
    """estop_integration=null → events recorded, never silently dropped."""
    mon = SafetyMonitor(_test_cfg())  # estop_integration: null
    assert mon.estop_adapter is None
    mon.check({"margin": 0.9, "episode_id": 0, "estop": True})
    assert mon.n_estops == 1
    assert len(mon.pending_estop_events) == 1  # hardware adapter TODO point


def test_safety_estop_non_callable_raises():
    """A non-callable, non-null estop_integration is a config error."""
    with pytest.raises(TypeError, match="callable"):
        SafetyMonitor(_test_cfg(**{"safety.estop_integration": "/dev/tty0"}))


# ---------------------------------------------------------------------------
# transition collection interfaces (§5.5) — pure logic
# ---------------------------------------------------------------------------


def test_synthetic_source_determinism():
    """Same seed ⇒ identical transition stream; different seed ⇒ different."""
    def stream(seed: int) -> list:
        src = SyntheticTransitionSource(seed=seed, violation_script={}, estop_script={})
        src.start_episode(0)
        return [src.step() for _ in range(5)]

    a, b = stream(0), stream(0)
    for t1, t2 in zip(a, b):
        assert t1.keys() == t2.keys()
        for k in ("z_t", "action", "z_next", "subtask_emb", "proprio", "env"):
            assert np.array_equal(t1[k], t2[k]), k
        assert t1["margin"] == t2["margin"]
    c = stream(1)
    assert not np.array_equal(a[0]["z_t"], c[0]["z_t"])


def test_synthetic_source_schema():
    """Transitions carry §5.5 required keys plus MOCK extras."""
    tr = _steps(1, episode=0)[0]
    for key in ("z_t", "action", "margin", "z_next", "episode_id"):
        assert key in tr, key
    assert tr["z_t"].shape == (4, 8)
    assert tr["z_next"].shape == (4, 8)
    assert tr["action"].shape == (6,)
    assert tr["episode_id"] == 0
    # distillation / gate extras (MOCK)
    for key in ("energy", "energy_next", "energy_old", "energy_new", "estop"):
        assert key in tr, key
    assert tr["subtask_emb"].shape == (8,)
    assert tr["proprio"].shape == (6,)
    assert tr["env"].shape == (3,)


def test_synthetic_scripted_safety_events():
    """Scripted MOCK events: ep0 step3 margin violation, ep0 step10 e-stop."""
    src = SyntheticTransitionSource(seed=0)  # default scripts
    src.start_episode(0)
    margins, estops = [], []
    for _ in range(16):
        tr = src.step()
        margins.append(tr["margin"])
        estops.append(tr["estop"])
    assert margins[3] == 0.01  # scripted J0 margin violation (< 0.1 threshold)
    assert estops[10] is True  # scripted e-stop
    assert all(m >= 0.2 for i, m in enumerate(margins) if i not in (3,))
    summary = src.episode_summary(0)
    assert summary["task_success"] is True  # even episode (MOCK rule)
    assert summary["human_correction"] is None
    assert summary["goal"] is not None and summary["goal"].shape == (4, 8)
    src.start_episode(1)
    s1 = src.episode_summary(1)
    assert s1["task_success"] is False
    assert s1["human_correction"] == 0.25  # scripted correction episode (MOCK)


def test_real_robot_source_raises_clear_hardware_error():
    """Real-robot collection is a hardware-side TODO: loud, documented error."""
    src = RealRobotTransitionSource()
    for call in (
        lambda: src.start_episode(0),
        lambda: src.step(),
        lambda: src.episode_summary(0),
    ):
        with pytest.raises(NotImplementedError, match="hardware-side TODO"):
            call()
    # base interface too
    base = TransitionSource()
    with pytest.raises(NotImplementedError):
        base.step()


def test_base_source_mock_flag():
    """MOCK flags distinguish synthetic (True) from real (False) sources."""
    assert SyntheticTransitionSource.MOCK is True
    assert RealRobotTransitionSource.MOCK is False
    assert TransitionSource.MOCK is False


# ---------------------------------------------------------------------------
# chunk / batch / advantage assembly (§4.6/§5.6) — pure logic
# ---------------------------------------------------------------------------


def test_chunk_assembly_shapes_and_partial_tail():
    """Complete chunks only; partial tail dropped; §4.3 cond keys present."""
    steps = _steps(10, episode=0, violation_script={}, estop_script={})
    goal = np.full((4, 8), 0.5)
    recs = chunk_episode_transitions(steps, chunk_h=8, goal=goal)
    assert len(recs) == 1  # 10 steps → 1 complete chunk, 2 dropped
    r = recs[0]
    assert r["actions"].shape == (8, 6)  # (H, D)
    assert r["z_t"].shape == (4, 8)
    assert np.array_equal(r["goal"], goal)
    assert r["energy_decreases"].shape == (8,)
    # goal fallback = chunk-last z_next when no episode goal given
    recs_nogoal = chunk_episode_transitions(steps, chunk_h=8)
    assert np.array_equal(recs_nogoal[0]["goal"], steps[7]["z_next"])
    # fewer steps than H → no chunks
    assert chunk_episode_transitions(_steps(5), chunk_h=8) == []
    with pytest.raises(ValueError):
        chunk_episode_transitions(steps, chunk_h=0)


def test_chunk_assembly_requires_extras():
    """Missing distillation extras raise a clear KeyError."""
    steps = _steps(8)
    del steps[0]["energy"]
    with pytest.raises(KeyError, match="energy"):
        chunk_episode_transitions(steps, chunk_h=8)


def test_energy_decreases_math():
    """ΔE_k = E_k − E_{k+1}; final step uses energy_next (E_H)."""
    src = _FixedEnergySource(
        energies=[(1.0, 0.0), (0.9, 0.0), (0.8, 0.0), (0.7, 0.5)],
        seed=0,
        violation_script={},
        estop_script={},
    )
    src.start_episode(0)
    steps = [src.step() for _ in range(4)]
    recs = chunk_episode_transitions(steps, chunk_h=4)
    assert len(recs) == 1
    expected = np.array([0.1, 0.1, 0.1, 0.2])  # E_H = 0.5 (last energy_next)
    assert np.allclose(recs[0]["energy_decreases"], expected)


def test_build_distill_batch_schema():
    """Batch schema: actions (B,H,D), §4.3 cond, energy_decreases (B,H)."""
    steps = _steps(16, episode=0, violation_script={}, estop_script={})
    recs = chunk_episode_transitions(steps, chunk_h=8, goal=np.zeros((4, 8)))
    batch = build_distill_batch(recs, task_success=True, human_correction=0.25)
    assert batch["actions"].shape == (2, 8, 6)  # (B, H, D)
    assert set(batch["cond"]) == {"z_t", "goal", "subtask_emb", "proprio", "env"}
    assert batch["cond"]["z_t"].shape == (2, 4, 8)
    assert batch["cond"]["subtask_emb"].shape == (2, 8)
    assert batch["cond"]["proprio"].shape == (2, 6)
    assert batch["cond"]["env"].shape == (2, 3)
    assert batch["energy_decreases"].shape == (2, 8)
    assert batch["task_success"].shape == (2,)
    assert batch["task_success"].tolist() == [True, True]  # scalar broadcast
    assert batch["human_correction"].tolist() == [0.25, 0.25]
    with pytest.raises(ValueError):
        build_distill_batch([])


def test_build_distill_batch_optional_fields():
    """All-None success/correction → keys omitted; per-sample lists kept."""
    steps = _steps(8, violation_script={}, estop_script={})
    recs = chunk_episode_transitions(steps, chunk_h=8)
    batch = build_distill_batch(recs)
    assert "task_success" not in batch
    assert "human_correction" not in batch
    batch2 = build_distill_batch(
        chunk_episode_transitions(_steps(16), chunk_h=8),
        task_success=[True, False],
        human_correction=[0.1, None],  # None → additive-neutral 0.0 fill
    )
    assert batch2["task_success"].tolist() == [True, False]
    assert batch2["human_correction"].tolist() == [0.1, 0.0]
    with pytest.raises(ValueError, match="task_success"):
        build_distill_batch(recs, task_success=[True, False, True])


def test_advantage_assembly_reuses_contract():
    """Advantages match assemble_advantage; recap_weights sums to 1 (§5.6)."""
    steps = _steps(16, episode=0, violation_script={}, estop_script={})
    recs = chunk_episode_transitions(steps, chunk_h=8)
    adv = assemble_episode_advantages(recs, gamma=0.9, task_success=True, human_correction=0.25)
    assert adv.shape == (2,)
    for i, rec in enumerate(recs):
        expected = assemble_advantage(rec["energy_decreases"], True, 0.9, 0.25).sum()
        assert adv[i] == pytest.approx(expected)
    weights = recap_weights(adv, beta=1.0)
    assert weights.sum() == pytest.approx(1.0)
    assert (weights >= 0).all()


# ---------------------------------------------------------------------------
# loop mechanics — mock mirror gate + replay (§4.5/§5.5), pure logic
# ---------------------------------------------------------------------------


def test_mock_gate_strictness_window_one():
    """Mirror gate is strict (new < old − ε) at window size 1 (Wave-1 fact)."""
    cfg = _test_cfg(**{"tta.window": 1})
    src = _FixedEnergySource(
        energies=[(1.0, 1.0)] * 3,
        gates=[(1.0, 0.94), (1.0, 0.95), (1.0, 1.01)],  # Δ=0.06 / Δ=ε / regression
        seed=0,
        violation_script={},
        estop_script={},
    )
    engine = StageESelfImprove(cfg=cfg, source=src, mock=True)
    src.start_episode(0)
    r0 = engine._process_transition(src.step(), 0, 0)
    r1 = engine._process_transition(src.step(), 0, 1)
    r2 = engine._process_transition(src.step(), 0, 2)
    assert r0["accepted"] is True  # improvement 0.06 > ε → commit
    assert r1["accepted"] is False  # improvement == ε exactly → strict reject
    assert r2["accepted"] is False  # energy got worse → rollback


def test_mock_gate_uses_window_mean():
    """Decision uses the window mean, not the per-transition delta (Wave-1)."""
    cfg = _test_cfg(**{"tta.window": 2})
    src = _FixedEnergySource(
        energies=[(1.0, 1.0)] * 2,
        gates=[(1.0, 0.80), (1.0, 1.08)],  # step2 regresses alone; mean improves
        seed=0,
        violation_script={},
        estop_script={},
    )
    engine = StageESelfImprove(cfg=cfg, source=src, mock=True)
    src.start_episode(0)
    engine._process_transition(src.step(), 0, 0)
    r1 = engine._process_transition(src.step(), 0, 1)
    # mean old = 1.0, mean new = (0.80 + 1.08)/2 = 0.94 < 1.0 − 0.05 → accept
    assert r1["accepted"] is True
    assert r1["old_energy"] == pytest.approx(1.0)
    assert r1["new_energy"] == pytest.approx(0.94)


def test_mock_gate_missing_proxy_energy_raises():
    """Mock gate requires energy_old/energy_new proxies (clear KeyError)."""
    engine = StageESelfImprove(cfg=_test_cfg(), source=SyntheticTransitionSource(), mock=True)
    tr = _steps(1)[0]
    del tr["energy_old"]
    with pytest.raises(KeyError, match="energy_old"):
        engine._mock_gate_step(tr)


def test_pause_skips_adaptation_but_keeps_replay():
    """Margin violation pauses TTA + distillation; collection/replay continue."""
    cfg = _test_cfg(**{"stage_e.n_episodes": 1, "stage_e.steps_per_episode": 8})
    engine = StageESelfImprove(cfg=cfg, source=SyntheticTransitionSource(seed=0), mock=True)
    summary = engine.run()
    # scripted violation at step 3 → steps 0-2 adapt, 3-7 skip
    assert summary["tta"]["n_updates"] == 3
    assert summary["tta"]["n_paused_skips"] == 5
    assert summary["safety"]["n_margin_violations"] == 1
    assert summary["distill"]["n_skipped_paused"] == 1  # ep0 distill paused
    assert summary["replay_buffer_size"] == 8  # all transitions still replayed
    # auto-resume: the next run() start clears the pause from the previous run
    engine.run(n_episodes=1, steps_per_episode=8)  # episode 0 again
    assert engine.n_auto_resumes == 1  # resumed at the second run's episode start
    assert summary["safety"]["n_auto_resumes"] == 0  # first summary taken pre-resume


def test_replay_mixing_current_past():
    """ReplayBuffer mixes current- and past-episode transitions (§4.5)."""
    cfg = _test_cfg()
    engine = StageESelfImprove(cfg=cfg, source=SyntheticTransitionSource(seed=0), mock=True)
    engine.run(n_episodes=2, steps_per_episode=16)
    buf = engine.gated_tta.replay
    assert len(buf) == 32
    episodes = {int(item["episode_id"]) for item in buf._items}
    assert episodes == {0, 1}
    drawn = buf.sample(8, current_frac=0.5)
    assert drawn["episode_id"].shape == (8,)
    assert set(np.asarray(drawn["episode_id"]).ravel().tolist()) <= {0, 1}


def test_engine_requires_source_and_policy_contract():
    """Source is mandatory; policy must expose fm_loss(a1, cond) (§4.3)."""
    with pytest.raises(ValueError, match="TransitionSource"):
        StageESelfImprove(cfg=None, source=None, mock=True)

    class _NoFM:
        pass

    with pytest.raises(AttributeError, match="fm_loss"):
        StageESelfImprove(
            cfg=None, source=SyntheticTransitionSource(), policy=_NoFM(), mock=True
        )


def test_mock_path_never_calls_policy():
    """Mock mirror path skips the torch policy loss entirely."""

    class _ExplodingPolicy:
        def fm_loss(self, a1, cond):  # pragma: no cover — must not be called
            raise AssertionError("policy.fm_loss called on the mock path")

    cfg = _test_cfg(**{"stage_e.n_episodes": 1, "stage_e.steps_per_episode": 8})
    engine = StageESelfImprove(
        cfg=cfg, source=SyntheticTransitionSource(seed=0, violation_script={}, estop_script={}),
        policy=_ExplodingPolicy(), mock=True,
    )
    summary = engine.run()
    assert summary["distill"]["n_batches"] == 1
    assert summary["distill"]["n_losses"] == 0
    assert summary["distill"]["mean_loss"] is None


# ---------------------------------------------------------------------------
# stage_e_run entry point (§4.13) — pure logic
# ---------------------------------------------------------------------------


def test_stage_e_run_mock_smoke(tmp_path):
    """Mock smoke: MOCK labels, scripted safety events, metrics + checkpoint."""
    cfg = _test_cfg(**{"training.output_dir": str(tmp_path / "out")})
    summary = stage_e_run(cfg, mock=True)
    # honest labeling (§0.5)
    assert summary["mock"] is True
    assert summary["mock_label"] == MOCK_LABEL
    assert summary["status"] == "mock_smoke"
    # deterministic scripted-event accounting (ep0: 3 adapt + 13 paused skips)
    assert summary["transitions_collected"] == 32
    assert summary["tta"]["n_updates"] == 19
    assert summary["tta"]["n_paused_skips"] == 13
    assert summary["safety"]["n_margin_violations"] == 1
    assert summary["safety"]["n_estop_events"] == 1
    assert summary["safety"]["pending_estop_events"] == 1  # no adapter wired
    assert summary["safety"]["n_auto_resumes"] == 1
    assert summary["distill"]["n_batches"] == 2
    assert summary["distill"]["n_skipped_paused"] == 1
    assert summary["distill"]["mean_advantage"] is not None
    assert summary["losses"]["distill_loss_mean"] is None  # mock: no torch policy loss
    # metrics JSONL: 32 step records + 2 episode_end + 1 summary
    metrics_path = Path(summary["metrics_path"])
    assert metrics_path.exists()
    lines = metrics_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 35
    assert json.loads(lines[-1])["event"] == "summary"
    # checkpoint: torch-free runs write a JSON bundle; torch runs write a
    # torch.save bundle with the same {"state", "metadata"} shape.
    ckpt = Path(summary["checkpoint"])
    assert ckpt.exists()
    fmt = summary["checkpoint_format"]
    assert fmt in ("json", "torch")
    if fmt == "json":
        bundle = json.loads(ckpt.read_text(encoding="utf-8"))
    else:
        import torch

        bundle = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert bundle["metadata"]["stage"] == "e"
    assert bundle["state"]["mock"] is True
    # §4.13 contract keys present
    for key in ("losses", "checkpoint", "metrics_path"):
        assert key in summary


def test_stage_e_run_mock_determinism(tmp_path):
    """Same seed ⇒ same gate decisions across runs (deterministic smoke)."""
    s1 = stage_e_run(_test_cfg(**{"training.output_dir": str(tmp_path / "a")}), mock=True)
    s2 = stage_e_run(_test_cfg(**{"training.output_dir": str(tmp_path / "b")}), mock=True)
    assert s1["tta"]["n_accepted"] == s2["tta"]["n_accepted"]
    assert s1["tta"]["n_updates"] == s2["tta"]["n_updates"]


def test_stage_e_run_real_mode_fail_fast():
    """mock=False → clear hardware-side TODO error before any side effect."""
    with pytest.raises(NotImplementedError, match="hardware-side TODO"):
        stage_e_run(_test_cfg(), mock=False)


def test_stage_e_run_synthetic_config_selects_mock(tmp_path):
    """data.synthetic / representation.mock also select the mock path."""
    cfg = _test_cfg(**{"training.output_dir": str(tmp_path / "s"), "data.synthetic": True})
    assert stage_e_run(cfg, mock=False)["mock"] is True
    cfg2 = _test_cfg(
        **{"training.output_dir": str(tmp_path / "r"), "representation.mock": True}
    )
    assert stage_e_run(cfg2, mock=False)["mock"] is True


def test_apply_overrides_config_and_dict():
    """Overrides apply to both Config objects and plain nested dicts."""
    cfg = Config({"tta": {"epsilon": 0.05}})
    mod._apply_overrides(cfg, {"tta.epsilon": 0.1, "new.key": 1})
    assert cfg.get("tta.epsilon") == 0.1
    assert cfg.get("new.key") == 1
    d: dict = {}
    mod._apply_overrides(d, {"a.b.c": 2})
    assert d == {"a": {"b": {"c": 2}}}
    with pytest.raises(ValueError):
        mod._apply_overrides({}, {"": 1})


# ---------------------------------------------------------------------------
# torch-gated paths (server-side; skipped locally — no torch)
# ---------------------------------------------------------------------------


def _torch_fixtures():
    """Build (MockPredictor, MockPolicy, mock_encoder) or skip without torch."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class MockPredictor(nn.Module):
        """Minimal §4.1-shaped predictor: one Linear + ensemble rollout."""

        def __init__(self, dim: int = 8, m: int = 2):
            super().__init__()
            self.proj = nn.Linear(dim, dim)
            self.m = m

        def rollout(self, z0, actions, steps=None):
            steps = 1 if steps is None else int(steps)
            B, P, d = z0.shape
            out = self.proj(z0)
            return out[:, None, None].expand(B, self.m, steps, P, d)

    class MockPolicy(nn.Module):
        """Minimal policy exposing fm_loss(a1, cond) (§4.3)."""

        def __init__(self):
            super().__init__()
            self.last_cond = None

        def fm_loss(self, a1, cond):
            self.last_cond = cond
            return (a1**2).mean()

    def mock_encoder():
        return nn.Sequential(nn.Linear(6, 8), nn.ReLU())

    return MockPredictor, MockPolicy, mock_encoder


def test_encoder_lora_injected_separately():
    """Wave-1 fact: GatedTTA injects the predictor only — Stage E injects
    representation encoders separately (§4.5); the vision encoder stays frozen."""
    MockPredictor, MockPolicy, mock_encoder = _torch_fixtures()
    encoders = {"proprio": mock_encoder(), "action": mock_encoder(), "vision": mock_encoder()}
    cfg = _test_cfg(**{"stage_e.n_episodes": 1, "stage_e.steps_per_episode": 8})
    src = SyntheticTransitionSource(seed=0, violation_script={}, estop_script={})
    engine = StageESelfImprove(
        cfg=cfg, source=src, predictor=MockPredictor(), policy=MockPolicy(),
        encoders=encoders, mock=False,
    )
    engine.run()
    # selected encoders injected; unselected (vision) frozen per §4.5
    assert has_lora(encoders["proprio"]) is True
    assert has_lora(encoders["action"]) is True
    assert has_lora(encoders["vision"]) is False
    # GatedTTA auto-injected the predictor on first update
    assert engine._lora_injected == ["proprio", "action"]
    assert engine._lora_skipped == ["vision"]
    # adapters trainable, base frozen (§4.5)
    for enc in (encoders["proprio"], encoders["action"]):
        assert all(p.requires_grad for p in lora_parameters(enc))
        for m in enc.modules():
            if getattr(m, "is_lora", False):
                assert not any(p.requires_grad for p in m.base.parameters())


def test_torch_path_decision_schema_and_distill_loss():
    """Torch path: update decisions carry the §4.10 schema; distill loss finite."""
    MockPredictor, MockPolicy, mock_encoder = _torch_fixtures()
    cfg = _test_cfg(**{"stage_e.n_episodes": 1, "stage_e.steps_per_episode": 8})
    src = SyntheticTransitionSource(seed=0, violation_script={}, estop_script={})
    policy = MockPolicy()
    engine = StageESelfImprove(
        cfg=cfg, source=src, predictor=MockPredictor(), policy=policy,
        encoders={"proprio": mock_encoder()}, mock=False,
    )
    summary = engine.run()
    assert summary["tta"]["n_updates"] == 8
    rec = engine.last_record
    assert {"accepted", "old_energy", "new_energy"} <= set(rec)
    assert isinstance(rec["accepted"], bool)
    assert isinstance(rec["old_energy"], float) and isinstance(rec["new_energy"], float)
    # distillation: 1 chunk-batch, 1 torch loss, RECAP advantage conditioning (§5.6)
    assert summary["distill"]["n_batches"] == 1
    assert summary["distill"]["n_losses"] == 1
    assert np.isfinite(summary["distill"]["mean_loss"])
    assert policy.last_cond is not None
    assert "advantage" in policy.last_cond
    assert tuple(policy.last_cond["advantage"].shape) == (1, 1)


def test_gated_tta_update_returns_decision_dict():
    """GatedTTA.update(transition) → {'accepted','old_energy','new_energy'} (§4.10)."""
    MockPredictor, _MockPolicy, _mock_encoder = _torch_fixtures()
    tta = GatedTTA(MockPredictor(), None, _test_cfg())
    src = SyntheticTransitionSource(seed=0, violation_script={}, estop_script={})
    src.start_episode(0)
    decision = tta.update(src.step())
    assert set(decision) == {"accepted", "old_energy", "new_energy"}
    assert isinstance(decision["accepted"], bool)


def test_torch_path_requires_predictor():
    """Torch path without a predictor fails loudly (no silent fallback)."""
    cfg = _test_cfg(**{"stage_e.n_episodes": 1, "stage_e.steps_per_episode": 8})
    src = SyntheticTransitionSource(seed=0, violation_script={}, estop_script={})
    engine = StageESelfImprove(cfg=cfg, source=src, predictor=None, mock=False)
    with pytest.raises((TypeError, RuntimeError)):
        engine._process_transition(src.step(), 0, 0)