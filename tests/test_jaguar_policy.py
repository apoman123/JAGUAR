"""Tests for jaguar.eval.jaguar_policy (plan P12.4/F3; proposal §8.1).

Two tiers (INTERFACES §0.3):

- **torch-free structural** (runs in ``.venv``): the module imports WITHOUT
  torch; schema width table, observation normalization/validation helpers,
  per-step fingerprinting and config helpers are pure logic.
- **torch-gated** (``pytest.importorskip("torch")``, runs in
  ``.venv-torch``): tiny Stage-C bundle via :func:`jaguar.utils.save_checkpoint`
  → :func:`load_jaguar_stack` rebuild (mirror of calibration's pattern,
  self-contained) → :func:`build_jaguar_policy` assembly with a
  bundle-matched mock encoder → harness reset/step protocol producing
  ``(16, 66)`` g1-schema action chunks; plus script-level
  ``--policy jaguar --mock`` smoke through ``scripts/run_eval_locoman.py``.

Honesty (INTERFACES §0.5): fresh/untrained and mock-encoder assemblies must
carry ``MOCK_LABEL``; real mode without a checkpoint must raise.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from jaguar.config import load_config
from jaguar.eval import jaguar_policy as jp

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# fixtures: tiny configs + tiny Stage-C-style bundle (torch-free parts first)
# ---------------------------------------------------------------------------


def _base_cfg(**overrides) -> object:
    """Merged base config with optional dotted overrides applied."""
    cfg = load_config(str(REPO_ROOT / "configs/base.yaml"))
    for key, value in overrides.items():
        cfg.set(key, value)
    return cfg


def _tiny_cfg(**overrides) -> object:
    """Tiny-dims config for fast CPU forwards (mock encoder + fresh stack)."""
    return _base_cfg(
        **{
            "representation.resolution": 32,
            "data.image_h": 32,
            "data.image_w": 32,
            "models.predictor.hidden": 16,
            "models.predictor.depth": 2,
            "models.predictor.heads": 2,
            "models.predictor.M": 2,
            "models.predictor.context_window": 2,
            "models.predictor.horizon": 3,
            "models.flow_policy.hidden": 16,
            "models.flow_policy.depth": 1,
            "models.flow_policy.heads": 2,
            "models.feasibility.hidden": 16,
            "models.proprio_encoder.hidden": 16,
            "planner.k_fast_n": 1,
            "planner.euler_steps": 2,
            **overrides,
        }
    )


def _trial(task_id: str = "lb_01") -> dict:
    """One harness-style trial dict."""
    return {
        "trial_id": f"{task_id}_s00",
        "task_id": task_id,
        "category": "lower_body",
        "scene_id": "scene_00",
        "instruction": "pick up the cup",
        "n_subgoals": 1,
    }


# ---------------------------------------------------------------------------
# torch-free：module import discipline + pure helpers
# ---------------------------------------------------------------------------


def test_module_importable_without_torch():
    """§0.3: the module imports without torch and binds no torch at top level."""
    if importlib.util.find_spec("torch") is None:
        # .venv: a successful top-level import already proves the discipline.
        assert jp is not None
    assert "torch" not in vars(jp), "module must not bind torch at top level"
    for name in jp.__all__:
        assert hasattr(jp, name), name
    assert jp.MOCK_LABEL == "MOCK — pipeline check only, not research results"


def test_require_torch_gate_message():
    """_require_torch raises a helpful ImportError when torch is absent."""
    if importlib.util.find_spec("torch") is None:
        with pytest.raises(ImportError, match="torch"):
            jp._require_torch()
    else:
        assert jp._require_torch() is not None


def test_proprio_input_width_table():
    """Schema width arithmetic: g1 → 96, canonical29 → 67; unknown raises."""
    assert jp.proprio_input_width("g1") == 2 * 43 + 7 + 3 == 96
    assert jp.proprio_input_width("canonical29") == 2 * 29 + 6 + 3 == 67
    with pytest.raises(ValueError, match="unknown robot schema"):
        jp.proprio_input_width("nao")


def test_normalize_frames_shapes_and_scales():
    """(3,H,W) promotes; [0,1] floats rescale; 0–255 floats clip; bad dims raise."""
    u8 = np.random.default_rng(0).integers(0, 256, size=(3, 8, 8), dtype=np.uint8)
    out = jp._normalize_frames(u8)
    assert out.shape == (1, 3, 8, 8) and out.dtype == np.uint8

    stacked = np.random.default_rng(1).integers(0, 256, size=(2, 3, 8, 8), dtype=np.uint8)
    assert jp._normalize_frames(stacked).shape == (2, 3, 8, 8)

    fl = np.linspace(0.0, 1.0, 3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4)
    scaled = jp._normalize_frames(fl)
    assert scaled.dtype == np.uint8
    assert int(scaled.max()) > 200  # [0,1] → 0–255 rescale happened

    wide = (np.linspace(0.0, 300.0, 3 * 4 * 4)).reshape(3, 4, 4)
    assert jp._normalize_frames(wide).max() == 255  # clipped, not rescaled

    with pytest.raises(ValueError, match=r"\(3,H,W\) or \(T,3,H,W\)"):
        jp._normalize_frames(np.zeros((4, 8)))


def test_validate_proprio_widths_and_fields():
    """Schema widths enforced; missing fields and wrong widths raise by name."""
    good = {
        "joints_pos": np.zeros(43, dtype=np.float32),
        "joints_vel": np.zeros(43, dtype=np.float32),
        "base_pose": np.zeros(7, dtype=np.float32),
        "com": np.zeros(3, dtype=np.float32),
    }
    out = jp._validate_proprio(good, 43, 7, "g1")
    assert set(out) == set(good)

    bad = dict(good, joints_pos=np.zeros(29, dtype=np.float32))
    with pytest.raises(ValueError, match="joints_pos"):
        jp._validate_proprio(bad, 43, 7, "g1")

    missing = {k: v for k, v in good.items() if k != "com"}
    with pytest.raises(ValueError, match="com"):
        jp._validate_proprio(missing, 43, 7, "g1")

    with pytest.raises(ValueError, match="mapping"):
        jp._validate_proprio([1, 2, 3], 43, 7, "g1")


def test_fingerprint_deterministic_and_bounded():
    """Per-step fingerprint: deterministic, < 2**32, varies by subgoal."""
    a = jp._fingerprint(0, "lb_01_s00", 0)
    assert a == jp._fingerprint(0, "lb_01_s00", 0)
    assert 0 <= a < 2**32
    assert a != jp._fingerprint(0, "lb_01_s00", 1)
    assert a != jp._fingerprint(1, "lb_01_s00", 0)


def test_cfg_helpers_snapshot_priority():
    """_cfg_get reads Config/dict; _resolve_param: snapshot > cfg > default."""
    cfg = _base_cfg(**{"models.predictor.horizon": 5})
    assert jp._cfg_get(cfg, "models.predictor.horizon") == 5
    assert jp._cfg_get({"models": {"predictor": {"horizon": 7}}},
                        "models.predictor.horizon") == 7
    assert jp._cfg_get(cfg, "models.predictor.nope", "d") == "d"
    snapshot = {"models": {"predictor": {"horizon": 3}}}
    assert jp._resolve_param(snapshot, cfg, "models.predictor.horizon", 8) == 3
    assert jp._resolve_param({}, cfg, "models.predictor.horizon", 8) == 5
    assert jp._resolve_param({}, {}, "models.predictor.horizon", 8) == 8


# ---------------------------------------------------------------------------
# torch-gated：bundle rebuild + policy assembly + harness protocol
# ---------------------------------------------------------------------------


@pytest.fixture()
def torch_env():
    pytest.importorskip("torch")


def _tiny_stack_modules(p: int = 4, d: int = 6, action_dim: int = 66,
                        num_joints: int = 43, base_dim: int = 7):
    """Tiny J1 modules mirroring stage_c._build_models（g1 schema 預設）.

    A Stage-C-style warm-up ``fm_loss`` call pins the FlowPolicyHead cond
    projections at the pipeline widths before the state dict is saved —
    exactly what a real Stage-C bundle contains (INTERFACES §6.3).
    """
    import torch
    from torch import nn

    from jaguar.modeling.configuration_jaguar import (
        JaguarFeasibilityHeadConfig,
        JaguarFlowPolicyConfig,
        JaguarPredictorConfig,
        JaguarProprioEncoderConfig,
    )
    from jaguar.modeling.modeling_encoders import ProprioEncoder
    from jaguar.modeling.modeling_flow_policy import FlowPolicyHead
    from jaguar.modeling.modeling_heads import FeasibilityHead
    from jaguar.modeling.modeling_predictor import ActionConditionedPredictor

    predictor = ActionConditionedPredictor(JaguarPredictorConfig(
        patch_dim=d, num_patches=p, action_dim=action_dim,
        proprio_dim=256, feas_dim=3,
        hidden=16, depth=2, heads=2, M=2,
        context_window=2, horizon=3,
    ))
    flow_policy = FlowPolicyHead(JaguarFlowPolicyConfig(
        action_dim=action_dim, chunk=16,
        cond_dim=2 * d + 256 + 256 + 64,
        hidden=16, depth=1, heads=2,
    ))
    feasibility_head = FeasibilityHead(JaguarFeasibilityHeadConfig(
        state_dim=64, hidden=16, out_dim=3,
    ))
    proprio_encoder = ProprioEncoder(JaguarProprioEncoderConfig(
        num_joints=num_joints, base_dim=base_dim, com_dim=3,
        hidden=16, out_dim=256,
    ))
    container = nn.Module()
    for name, module in {
        "predictor": predictor,
        "flow_policy": flow_policy,
        "feasibility_head": feasibility_head,
        "proprio_encoder": proprio_encoder,
    }.items():
        setattr(container, name, module)

    # warm-up（同 StageCJ1Trainer._warmup_cond_encoder）：把 cond projections
    # 重建為實際管線寬度后才存 state dict。
    dummy_cond = {
        "z_t": torch.zeros(1, p, d),
        "goal": torch.zeros(1, p, d),
        "subtask_emb": torch.zeros(1, 256),
        "proprio": torch.zeros(1, 256),
        "env": torch.zeros(1, 64),
    }
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        container.flow_policy.fm_loss(torch.zeros(1, 16, action_dim), dummy_cond)
    return container


def _save_tiny_bundle(tmp_path, container, **cfg_overrides):
    """Save a Stage-C-style bundle (state dicts + metadata config snapshot).

    ``representation.resolution=32`` in the snapshot pins ``num_patches=4``
    ((32//16)²) — matching the tiny stacks built with ``p=4``.
    """
    from jaguar.utils import save_checkpoint

    path = tmp_path / "best.pt"
    metadata = {
        "stage": "c",
        "seed": 0,
        "epoch": 1,
        "global_step": 5,
        "config": {
            "data": {"synthetic": False},
            "representation": {"resolution": 32},
            "models": {
                "predictor": {"horizon": 3, "heads": 2},
                "flow_policy": {"heads": 2},
            },
        },
    }
    metadata["config"]["models"].update(cfg_overrides.get("models", {}))
    if "data" in cfg_overrides:
        metadata["config"]["data"].update(cfg_overrides["data"])
    save_checkpoint(
        path,
        {"model": container.state_dict(), "optimizer": {}, "epoch": 1,
         "global_step": 5},
        metadata=metadata,
    )
    return path


class _FakeEncoder:
    """Duck-typed frozen encoder with fixed (P, d) for mismatch tests."""

    def __init__(self, p: int, d: int):
        self.resolution = 16
        self.is_mock = False
        self._p = p
        self._d = d

    @property
    def device(self):
        import torch

        return torch.device("cpu")

    @property
    def patch_dim(self):
        return self._d

    @property
    def num_patches(self):
        return self._p

    def encode(self, images):
        import torch

        b = images.shape[0]
        return torch.zeros(b, self._p, self._d)

    def to(self, device):
        return self


def test_load_jaguar_stack_rebuilds_from_bundle(torch_env, tmp_path):
    """Fake bundle → config-first rebuild with strict state-dict load."""
    container = _tiny_stack_modules(p=4, d=6, action_dim=66)
    path = _save_tiny_bundle(tmp_path, container)
    stack = jp.load_jaguar_stack(path, _base_cfg())
    meta = stack["meta"]
    assert meta["source"] == "bundle"
    assert meta["patch_dim"] == 6
    assert meta["num_patches"] == 4  # snapshot resolution=32 → (32//16)²
    assert meta["action_dim"] == 66
    assert meta["chunk"] == 16
    assert meta["robot_schema"] == "g1"
    assert meta["num_joints"] == 43 and meta["base_dim"] == 7
    assert meta["horizon"] == 3  # from the bundle's config snapshot
    assert meta["M"] == 2
    assert meta["context_window"] == 2
    assert meta["bundle_metadata"]["stage"] == "c"
    for key in ("predictor", "flow_policy", "feasibility_head", "proprio_encoder"):
        module = stack[key]
        assert not module.training, "rebuilt modules must be in eval mode"


def test_load_jaguar_stack_schema_fallback_from_tensors(torch_env, tmp_path):
    """canonical29-width bundle + synthetic=False snapshot → tensor-authoritative."""
    container = _tiny_stack_modules(p=4, d=6, action_dim=78,
                                    num_joints=29, base_dim=6)
    path = _save_tiny_bundle(tmp_path, container)  # snapshot says synthetic=False
    stack = jp.load_jaguar_stack(path, _base_cfg())
    meta = stack["meta"]
    assert meta["robot_schema"] == "canonical29"
    assert meta["num_joints"] == 29 and meta["base_dim"] == 6
    assert meta["action_dim"] == 78


def test_load_jaguar_stack_rejects_bad_bundle(torch_env, tmp_path):
    """A bundle without a model state dict raises a clear ValueError."""
    from jaguar.utils import save_checkpoint

    path = tmp_path / "bad.pt"
    save_checkpoint(path, {"optimizer": {}}, metadata={"stage": "c"})
    with pytest.raises(ValueError, match="state.model"):
        jp.load_jaguar_stack(path, _base_cfg())


def test_build_policy_bundle_mock_forward(torch_env, tmp_path):
    """Bundle + bundle-matched mock encoder → (16, 66) deterministic chunks."""
    container = _tiny_stack_modules(p=4, d=6, action_dim=66)
    path = _save_tiny_bundle(tmp_path, container)
    cfg = _tiny_cfg()
    policy = jp.build_jaguar_policy(cfg, seed=0, ckpt_path=str(path), mock=True)
    assert policy.meta["source"] == "bundle"
    assert policy.action_dim == 66 and policy.chunk == 16
    assert policy.encoder.is_mock is True
    assert policy.label == jp.MOCK_LABEL  # mock encoder → honest MOCK label

    trial = _trial()
    policy.reset(trial)
    obs = {
        "trial": trial,
        "subgoal_index": 0,
        "n_subgoals": 1,
        "observation": {"synthetic": True},
    }
    action = policy.step(obs)
    assert action.shape == (16, 66)
    assert action.dtype == np.float32
    assert np.isfinite(action).all()
    assert policy.diagnostics["feasibility"].shape == (3,)
    assert policy.diagnostics["synthetic_observation"] is True
    assert policy.n_steps == 1

    # 确定性：同 seed 重建 → bitwise-identical actions（per-step fingerprint）。
    again = jp.build_jaguar_policy(cfg, seed=0, ckpt_path=str(path), mock=True)
    again.reset(trial)
    np.testing.assert_array_equal(again.step(obs), action)
    # 不同 subgoal → 不同 fingerprint → （高機率）不同動作；至少形狀守約。
    obs2 = dict(obs, subgoal_index=1)
    assert again.step(obs2).shape == (16, 66)


def test_build_policy_explicit_observation(torch_env, tmp_path):
    """Real-style obs（image frames ＋ g1 proprio）runs the same action path."""
    container = _tiny_stack_modules(p=4, d=6, action_dim=66)
    path = _save_tiny_bundle(tmp_path, container)
    policy = jp.build_jaguar_policy(_tiny_cfg(), seed=1,
                                    ckpt_path=str(path), mock=True)
    rng = np.random.default_rng(0)
    obs = {
        "trial": _trial(),
        "subgoal_index": 0,
        "n_subgoals": 1,
        "observation": {
            "image": rng.integers(0, 256, size=(3, 32, 32), dtype=np.uint8),
            "proprio": {
                "joints_pos": rng.normal(size=43).astype(np.float32),
                "joints_vel": rng.normal(size=43).astype(np.float32),
                "base_pose": rng.normal(size=7).astype(np.float32),
                "com": np.zeros(3, dtype=np.float32),
            },
        },
    }
    policy.reset(_trial())
    action = policy.step(obs)
    assert action.shape == (16, 66)
    assert policy.diagnostics["synthetic_observation"] is False

    # schema 不符 → 明确错误（不猜）。
    bad = dict(obs, observation=dict(
        obs["observation"],
        proprio=dict(obs["observation"]["proprio"],
                     joints_pos=np.zeros(29, dtype=np.float32)),
    ))
    with pytest.raises(ValueError, match="joints_pos"):
        policy.step(bad)


def test_build_policy_fresh_mock_stack(torch_env):
    """No bundle + mock → fresh untrained stack; g1 schema; MOCK-labeled."""
    policy = jp.build_jaguar_policy(_tiny_cfg(), seed=2, ckpt_path=None, mock=True)
    assert policy.meta["source"] == "fresh-untrained"
    assert policy.meta["robot_schema"] == "g1"
    assert policy.action_dim == 66  # 64 SONIC ＋ 2 binary-hand（§4.1）
    assert policy.label == jp.MOCK_LABEL
    policy.reset(_trial())
    action = policy.step({"subgoal_index": 0, "observation": {"synthetic": True}})
    assert action.shape == (16, 66)
    assert action.dtype == np.float32


def test_build_policy_real_mode_requires_ckpt(torch_env):
    """Real (non-mock) assembly without a bundle raises — no silent fallback."""
    with pytest.raises(ValueError, match="ckpt_path"):
        jp.build_jaguar_policy(_tiny_cfg(), seed=0, ckpt_path=None, mock=False)


def test_build_policy_encoder_bundle_mismatch(torch_env, tmp_path):
    """Injected encoder whose (P, d) disagrees with the bundle → clear error."""
    container = _tiny_stack_modules(p=4, d=6, action_dim=66)
    path = _save_tiny_bundle(tmp_path, container)
    with pytest.raises(ValueError, match="does not match"):
        jp.build_jaguar_policy(
            _tiny_cfg(), seed=0, ckpt_path=str(path), mock=False,
            encoder=_FakeEncoder(p=4, d=8),
        )


def test_harness_protocol_integration(torch_env, tmp_path):
    """LocoManHarness.run_method drives the assembled policy end-to-end."""
    from jaguar.eval.locoman_harness import LocoManHarness

    container = _tiny_stack_modules(p=4, d=6, action_dim=66)
    path = _save_tiny_bundle(tmp_path, container)
    policy = jp.build_jaguar_policy(_tiny_cfg(), seed=3,
                                    ckpt_path=str(path), mock=True)
    harness = LocoManHarness(n_scenes=1, seed=0)
    trials = harness.trials()[:4]
    results = harness.run_method(policy, trials)
    assert results["n_trials"] == 4
    for r in results["results"]:
        assert r["action_shapes"] == [(16, 66)] * r["n_subgoals"]
        assert 0.0 <= r["score"] <= 100.0
    assert results["label"] == "MOCK — pipeline check only, not research results"


def test_script_jaguar_mock_end_to_end(torch_env, tmp_path):
    """``scripts/run_eval_locoman.py --policy jaguar --mock`` runs end-to-end."""
    proc = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts/run_eval_locoman.py"),
            "--policy", "jaguar", "--mock",
            "--set", "eval.n_scenes=2",
            "--set", "representation.resolution=32",
            "--set", "data.image_h=32", "--set", "data.image_w=32",
            "--set", "models.predictor.hidden=16",
            "--set", "models.predictor.depth=2",
            "--set", "models.predictor.heads=2",
            "--set", "models.predictor.M=2",
            "--set", "models.predictor.context_window=2",
            "--set", "models.predictor.horizon=3",
            "--set", "models.flow_policy.hidden=16",
            "--set", "models.flow_policy.depth=1",
            "--set", "models.flow_policy.heads=2",
            "--set", "models.feasibility.hidden=16",
            "--set", "models.proprio_encoder.hidden=16",
            "--set", "planner.euler_steps=2",
        ],
        capture_output=True, text=True, timeout=600,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert "policy: jaguar" in proc.stdout
    assert "source=fresh-untrained" in proc.stdout
    assert "action=(16, 66)" in proc.stdout
    assert "schema=g1" in proc.stdout
    assert "MOCK" in proc.stdout
    assert proc.stdout.count("trials: 72") == 1  # 36 tasks × 2 scenes