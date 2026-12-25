"""JAGUAR policy assembly adapter for the LocoMan eval harness (plan P12.4/F3).

組裝完整評測 policy——凍結 V-JEPA encoder＋Stage-C J1 stack
（predictor / flow_policy / feasibility_head / proprio_encoder）——並通過
:class:`~jaguar.eval.locoman_harness.LocoManHarness` 的 policy 協議暴露::

    policy.reset(trial)          # 每 trial 一次
    action = policy.step(obs)    # 每 subgoal chunk 一次
    # action: (chunk, action_dim) float32 — LocoMan g1 二元手協議下為
    # (16, 66)（§4.1：64 SONIC ＋ 2 binary-hand）；harness 會記錄形狀。

Observation contract（``obs["observation"]``；頂層鍵為 defensive fallback）:

- real dynamics（未来 Isaac Sim/G1 adapter，§8.4）：``image``/``images``/
  ``frames``（uint8 ``(3,H,W)`` 或 ``(T,3,H,W)``）＋ ``proprio`` dict
  （``joints_pos``/``joints_vel``/``base_pose``/``com``，schema 寬度）；
- mock harness（``{"synthetic": True}``）：frames＋proprio 按
  (seed, trial_id, subgoal_index) 确定性生成——組裝好的 stack 仍端到端
  執行（mock encoder／未訓練權重皆可；一律標 :data:`MOCK_LABEL`）。

Action path（快路徑，§4.4）：flow-head Euler 採樣
（``flow_policy.sample(cond, n=planner.k_fast_n, steps=planner.euler_steps)``）
over the §2 cond dict（``z_t/goal/subtask_emb/proprio/env`` 五鍵）。
``goal`` 為當前幀 latent proxy——J2 LGF goal 生成屬 Stage D scope（§7.2），
此處不組裝（文件化偏離，非 silent）。feasibility head 每步執行（tracker
proxy，Risk R2），其 §4.7 報告存於 :attr:`JaguarPolicy.diagnostics`；
predictor 組裝並暴露給 planner 端驗證（§4.4，owner E），不在 action 路徑上。

Bundle 重建鏡像 :func:`jaguar.eval.calibration.load_j1_stack`（config-first
via :mod:`jaguar.modeling.configuration_jaguar`；寬度以 saved tensors 為
權威推斷；DDP ``module.`` 前綴容忍；FlowPolicyHead cond projections 對齊
saved 寬度後 strict load）。鏡像刻意 self-contained：calibration.py 正由
F4 agent 并行修改（plan P12.5），本模块不從其 import 任何東西。

Torch discipline（INTERFACES §0.3）：本模块無 torch 可 import——所有
torch/modeling/representation import 皆為函数內 lazy import。純邏輯部分
（schema 寬度表、config helper、obs 正規化、policy 協議接線）torch-free
且可本機測試（``tests/test_jaguar_policy.py``）；stack 組裝／policy 前向
為 torch-gated（server 端 ``.venv-torch``）。

Honesty（INTERFACES §0.5）：mock encoder、未訓練的 fresh 權重或 synthetic
observation 都 carry :data:`MOCK_LABEL`；在 real checkpoint＋real dynamics
之前，此處輸出一律不是研究結果。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np

from jaguar.constants import BINARY_ACTION_DIM, CHUNK
from jaguar.utils import get_logger

__all__ = [
    "MOCK_LABEL",
    "PROPRIO_SCHEMA_DIMS",
    "JaguarPolicy",
    "build_jaguar_policy",
    "load_jaguar_stack",
    "proprio_input_width",
]

#: 誠實紀律（INTERFACES §0.5）：mock/synthetic 產出一律標記（与兄弟模块同字串）。
MOCK_LABEL = "MOCK — pipeline check only, not research results"

#: Robot-schema proprio widths（mirror ``StageCJ1Trainer.proprio_dims_for_schema``；
#: R6 路由）。``g1``＝LocoMan 真实 G1（43 joints；base_pose = root_orientation(4)
#: ⊕ projected_gravity(3)）；``canonical29``＝synthetic canonical schema。
#: com_dim 恆 3（real 模式為 zeros placeholder——``com_proxy``，dataset summary()）。
PROPRIO_SCHEMA_DIMS: dict = {"g1": (43, 7), "canonical29": (29, 6)}

#: proprio 输入寬度算術（INTERFACES §4.1）：``2*num_joints + base_dim + com_dim``。
_COM_DIM = 3

_MISSING = object()

_LOG = get_logger("jaguar.eval.jaguar_policy")


# ---------------------------------------------------------------------------
# 純邏輯：schema 寬度表＋config helper（torch-free）
# ---------------------------------------------------------------------------


def proprio_input_width(schema: str) -> int:
    """ProprioEncoder 输入寬度 per robot schema（torch-free）。

    Args:
        schema: ``"g1"`` or ``"canonical29"``.

    Returns:
        ``2*num_joints + base_dim + 3``（g1 → 96；canonical29 → 67）。

    Raises:
        ValueError: On an unknown schema.
    """
    if schema not in PROPRIO_SCHEMA_DIMS:
        raise ValueError(
            f"unknown robot schema {schema!r} (expected one of "
            f"{sorted(PROPRIO_SCHEMA_DIMS)})"
        )
    num_joints, base_dim = PROPRIO_SCHEMA_DIMS[schema]
    return 2 * int(num_joints) + int(base_dim) + _COM_DIM


def _dotted_get(data: Any, path: str, default: Any = None) -> Any:
    """Read a dotted key path from a nested mapping.

    Args:
        data: Nested mapping (or None).
        path: Dotted key path, e.g. ``"models.predictor.horizon"``.
        default: Returned when the path is absent.

    Returns:
        The resolved value or ``default``.
    """
    node: Any = data
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def _cfg_get(cfg: Any, path: str, default: Any = None) -> Any:
    """Read a dotted key from a :class:`jaguar.config.Config` or mapping.

    Args:
        cfg: ``Config`` (dotted ``.get``), nested mapping, or None.
        path: Dotted key path.
        default: Returned when absent.

    Returns:
        The resolved value or ``default``.
    """
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        return _dotted_get(cfg, path, default)
    getter = getattr(cfg, "get", None)
    if callable(getter):
        value = getter(path, _MISSING)
        if value is not _MISSING:
            return value
    return default


def _resolve_param(train_cfg: Any, cfg: Any, path: str, default: Any) -> Any:
    """Resolve a hyperparameter: training-time snapshot > passed cfg > default.

    The checkpoint bundle embeds the training-time config snapshot
    (``metadata["config"]``, ``BaseTrainer.save_ckpt``); architecture keys
    must match the saved tensors, so the snapshot wins over a possibly
    re-overridden eval config (mirror of calibration's resolution order).

    Args:
        train_cfg: Training-time config snapshot (nested mapping or None).
        cfg: Caller config (``Config`` or mapping).
        path: Dotted key path.
        default: Final fallback (INTERFACES §3 default).

    Returns:
        The resolved value.
    """
    value = _dotted_get(train_cfg, path, _MISSING)
    if value is not _MISSING:
        return value
    value = _cfg_get(cfg, path, _MISSING)
    if value is not _MISSING:
        return value
    return default


def _require_torch():
    """Import torch lazily; raise a helpful ImportError when absent.

    Returns:
        The ``torch`` module.

    Raises:
        ImportError: If torch is not installed (local box — stack assembly
            and policy forwards are torch-gated; INTERFACES §0.3).
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "build_jaguar_policy/load_jaguar_stack require torch (J1 stack "
            "rebuild + frozen-encoder forwards + flow sampling are "
            "torch-gated); run on the server (.venv-torch) or use --policy "
            "mock for the torch-free harness pipeline check — the local box "
            "runs the torch-free structural tests (INTERFACES §0.3)"
        ) from exc
    return torch


def _fingerprint(seed: int, trial_id: str, subgoal_index: int) -> int:
    """Deterministic per-step RNG fingerprint (< 2**32).

    Same convention as calibration's ``_rng_seed``: sha256 digest prefix
    gives an independent, reproducible stream per (seed, trial, subgoal)
    usable by both :func:`numpy.random.default_rng` and
    ``torch.manual_seed`` (which requires a small non-negative int).

    Args:
        seed: Base run seed.
        trial_id: Trial identifier.
        subgoal_index: Zero-based subgoal position.

    Returns:
        Integer fingerprint in ``[0, 2**32)``.
    """
    import hashlib

    digest = hashlib.sha256(
        f"{int(seed)}|{trial_id}|{int(subgoal_index)}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big")


# ---------------------------------------------------------------------------
# 純邏輯：observation 正規化（torch-free）
# ---------------------------------------------------------------------------


def _normalize_frames(frames: Any) -> np.ndarray:
    """Normalize observation frames to ``(T, 3, H, W)`` uint8.

    Accepts ``(3,H,W)`` (promoted), ``(T,3,H,W)``, float ``[0,1]`` or
    0–255 scales (defensive rescale mirroring the encoder wrapper's
    convention).

    Args:
        frames: Array-like image frames.

    Returns:
        ``(T, 3, H, W)`` uint8 array.

    Raises:
        ValueError: On a shape that is not ``(3,H,W)`` / ``(T,3,H,W)``.
    """
    arr = np.asarray(frames)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[1] != 3:
        raise ValueError(
            f"observation frames must be (3,H,W) or (T,3,H,W), got shape {arr.shape}"
        )
    if arr.dtype != np.uint8:
        scaled = arr.astype(np.float64)
        if float(scaled.max()) <= 1.5:
            scaled = scaled * 255.0  # [0,1] convention → 0–255
        arr = np.clip(scaled, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _validate_proprio(
    proprio: Any, num_joints: int, base_dim: int, schema: str
) -> dict:
    """Validate a proprio dict against the robot schema widths.

    Args:
        proprio: Mapping with ``joints_pos``/``joints_vel``/``base_pose``/
            ``com`` fields.
        num_joints: Schema joint count (43 for g1, 29 for canonical29).
        base_dim: Schema base-pose width (7 for g1, 6 for canonical29).
        schema: Schema name (error messages only).

    Returns:
        Dict of ``(width,)`` float32 arrays.

    Raises:
        ValueError: On a non-mapping, missing fields, or width mismatches
            (no guessing — the harness/adapter must supply schema-consistent
            proprio; mirrors ``calibration.collect_signals``' checks).
    """
    if not isinstance(proprio, Mapping):
        raise ValueError(
            f"observation 'proprio' must be a mapping with joints_pos/"
            f"joints_vel/base_pose/com, got {type(proprio).__name__}"
        )
    expected = {
        "joints_pos": int(num_joints),
        "joints_vel": int(num_joints),
        "base_pose": int(base_dim),
        "com": _COM_DIM,
    }
    missing = [key for key in expected if key not in proprio]
    if missing:
        raise ValueError(
            f"observation proprio is missing field(s) {missing} "
            "(schema: joints_pos/joints_vel/base_pose/com)"
        )
    out: dict = {}
    for field, width in expected.items():
        arr = np.asarray(proprio[field], dtype=np.float32).reshape(-1)
        if arr.shape[0] != width:
            raise ValueError(
                f"observation proprio '{field}' width {arr.shape[0]} != "
                f"schema width {width} (robot_schema={schema})"
            )
        out[field] = arr
    return out


def _encode_images(encoder: Any, images_uint8: np.ndarray, torch) -> Any:
    """Encode ``(T, 3, H, W)`` uint8 frames to ``(T, P, d)`` float32.

    Mirrors ``calibration._encode_images`` / ``StageCJ1Trainer._encode_images``:
    uint8 → float32 ``/255`` (the ``[0, 1]`` convention) → bilinear resize to
    the encoder resolution when needed → frozen encoder under ``no_grad``.

    Args:
        encoder: Duck-typed frozen encoder (``.encode`` / ``.device`` /
            ``.resolution``).
        images_uint8: Stacked ``(T, 3, H, W)`` uint8 frames.
        torch: The torch module.

    Returns:
        ``(T, P, d)`` float32 tensor on the encoder device.
    """
    fn = torch.nn.functional
    x = torch.as_tensor(images_uint8, dtype=torch.float32).div_(255.0)
    res = getattr(encoder, "resolution", None)
    if res is not None and (
        int(x.shape[-2]) != int(res) or int(x.shape[-1]) != int(res)
    ):
        x = fn.interpolate(
            x, size=(int(res), int(res)), mode="bilinear", align_corners=False
        )
    device = getattr(encoder, "device", None)
    if device is not None:
        x = x.to(device)
    with torch.no_grad():
        z = encoder.encode(x)
    return z.float()


# ---------------------------------------------------------------------------
# torch-gated：mock encoder adapter（bundle-dim 匹配）
# ---------------------------------------------------------------------------


class _MockEncoderAdapter:
    """Wrap :class:`~jaguar.representation.MockVJEPA` in the encoder duck-type.

    Exposes the interface the policy consumes from
    :class:`~jaguar.representation.VJEPAEncoder`: ``encode`` / ``device`` /
    ``resolution`` / ``patch_dim`` / ``num_patches`` / ``is_mock`` / ``to``.
    Class definition is torch-free (lazy import in :meth:`encode`).
    """

    def __init__(self, model: Any) -> None:
        """Store the frozen MockVJEPA instance.

        Args:
            model: A :class:`~jaguar.representation.MockVJEPA` (eval mode,
                requires_grad disabled by the caller).
        """
        self._model = model
        self.is_mock = True
        self.resolution = int(model.resolution)

    @property
    def device(self) -> Any:
        """Device of the underlying encoder parameters."""
        return next(self._model.parameters()).device

    @property
    def patch_dim(self) -> int:
        """Feature width ``d``."""
        return int(self._model.dim)

    @property
    def num_patches(self) -> int:
        """Patch token count ``P``."""
        return int(self._model.num_patches)

    def to(self, device: Any) -> "_MockEncoderAdapter":
        """Move the underlying encoder to ``device``.

        Args:
            device: Target device.

        Returns:
            Self (chaining).
        """
        self._model.to(device)
        return self

    def encode(self, images: Any) -> Any:
        """Encode ``(B, 3, H, W)`` images to patch latents (frozen).

        Args:
            images: Float ``(B, 3, H, W)`` tensor.

        Returns:
            ``(B, P, d)`` float32 tensor.
        """
        import torch

        with torch.no_grad():
            return self._model(images).float()


def _build_mock_encoder_for(
    patch_dim: int, num_patches: int, seed: int = 0
) -> "_MockEncoderAdapter":
    """Bundle-matched mock encoder (mock mode ＋ real bundle weights).

    MockVJEPA defaults (dim=384, heads=6) need not divide the bundle's
    training-time patch width (e.g. official ViT-L d=1024), so dim/heads/
    resolution are derived from the bundle meta — the encoder output then
    always matches the rebuilt stack.

    Args:
        patch_dim: Bundle patch width ``d``.
        num_patches: Bundle patch count ``P``.
        seed: Mock RNG seed.

    Returns:
        :class:`_MockEncoderAdapter` wrapping a frozen MockVJEPA.

    Raises:
        ValueError: On ``num_patches`` that is not a perfect square (the
            patch-16 square-resolution convention cannot be inverted).
    """
    from jaguar.representation import MockVJEPA

    p = int(num_patches)
    d = int(patch_dim)
    side = math.isqrt(p)
    if side * side != p:
        raise ValueError(
            f"bundle num_patches={p} is not a perfect square — cannot derive "
            "a square mock-encoder resolution (patch-16 convention)"
        )
    heads = next((h for h in (6, 4, 3, 2) if d % h == 0), 1)
    model = MockVJEPA(resolution=side * 16, dim=d, seed=int(seed), heads=heads)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return _MockEncoderAdapter(model)


def _build_encoder(cfg: Any, mock: bool = False) -> Any:
    """Construct the frozen V-JEPA encoder from cfg (lazy torch import).

    Args:
        cfg: Config (``representation.*`` namespace).
        mock: Force the mock encoder (mock mode).

    Returns:
        A :class:`~jaguar.representation.VJEPAEncoder` instance (falls back
        to MockVJEPA internally when official weights are unavailable —
        ``is_mock`` then flags the run for honest MOCK labeling).
    """
    from jaguar.representation import VJEPAEncoder

    return VJEPAEncoder(
        weights_path=None if mock else _cfg_get(cfg, "representation.weights_path", None),
        variant=str(_cfg_get(cfg, "representation.encoder_variant", "vitl")),
        resolution=int(_cfg_get(cfg, "representation.resolution", 256)),
        views=int(_cfg_get(cfg, "representation.views", 1)),
        mock=bool(mock),
        seed=int(_cfg_get(cfg, "representation.seed", 0)),
    )


# ---------------------------------------------------------------------------
# torch-gated：J1 stack rebuild（mirror calibration.load_j1_stack）
# ---------------------------------------------------------------------------


def load_jaguar_stack(ckpt_path: str, cfg: Any) -> dict:
    """Rebuild the Stage-C J1 stack from a checkpoint bundle (config-first).

    Mirrors :func:`jaguar.eval.calibration.load_j1_stack` 1:1（self-contained
    mirror：calibration.py 由 F4 agent 并行修改中，本模块不 import 它）:
    the four trainable modules (``predictor`` / ``flow_policy`` /
    ``feasibility_head`` / ``proprio_encoder``) are constructed via
    :mod:`jaguar.modeling.configuration_jaguar` configs (INTERFACES §6.2)
    and their state dicts loaded from the bundle's container state dict
    (``state["model"]``, submodule-prefixed; DDP ``module.`` prefixes
    tolerated). Widths that the state dict pins are **inferred from the
    saved tensors** (authoritative): ``patch_dim``/``hidden`` from
    ``predictor.in_proj``, ``action_dim`` from ``predictor.cond_mlp``
    (minus ``proprio_dim``/``feas_dim``), ``M``/``context_window`` from
    ``pred_heads``/``frame_emb``, proprio schema widths from
    ``proprio_encoder.net`` (robot-schema-aware; g1 = 43 joints / 7 base /
    3 com, action 66; canonical29 = 29/6/3). ``num_patches`` is derived from
    ``representation.resolution`` (patch-16 convention: ``(res // 16) ** 2``).
    The FlowPolicyHead cond projections are rebuilt at the saved per-key
    widths before loading (Stage C pinned them via the warm-up call,
    INTERFACES §6.3).

    The frozen V-JEPA encoder is **not** loaded here — use
    :func:`build_jaguar_policy` (it assembles encoder ＋ stack into a
    :class:`JaguarPolicy`) or pass the encoder separately.

    Args:
        ckpt_path: Stage-C bundle (``outputs/stage_c/best.pt``) saved by
            :func:`jaguar.utils.save_checkpoint` (state dicts + params).
        cfg: Eval config (dotted access; fallback for hyperparameters the
            bundle snapshot does not carry).

    Returns:
        Dict with the four model handles (``predictor``, ``flow_policy``,
        ``feasibility_head``, ``proprio_encoder``) plus a ``meta`` dict
        (dims, robot schema, ``source="bundle"``, bundle metadata —
        JSON-safe subset).

    Raises:
        ImportError: If torch is unavailable.
        ValueError: On a bundle without a model state dict, or on
            shape/schema mismatches between saved tensors and config.
    """
    torch = _require_torch()  # noqa: F841 — fail fast before any side effect
    from jaguar.training.stage_c_j1 import (
        ENV_DIM,
        FEAS_DIM,
        SUBTASK_DIM,
        StageCJ1Trainer,
    )
    from jaguar.utils import load_checkpoint

    bundle = load_checkpoint(ckpt_path)
    state = bundle.get("state", {}) or {}
    raw_sd = state.get("model", None)
    if raw_sd is None or not hasattr(raw_sd, "keys"):
        raise ValueError(
            f"{ckpt_path}: bundle has no 'state.model' container state dict "
            "(expected a jaguar.utils save_checkpoint bundle from Stage C)"
        )
    # DDP 前綴容忍（與 BaseTrainer.resume 同語義）。
    sd = {
        (k[len("module."):] if k.startswith("module.") else k): v
        for k, v in raw_sd.items()
    }
    metadata = bundle.get("metadata", {}) or {}
    train_cfg = metadata.get("config", {}) or {}

    def prefix(name: str) -> dict:
        head = name + "."
        return {k[len(head):]: v for k, v in sd.items() if k.startswith(head)}

    pred_sd = prefix("predictor")
    flow_sd = prefix("flow_policy")
    feas_sd = prefix("feasibility_head")
    proprio_sd = prefix("proprio_encoder")
    missing = [
        n
        for n, s in (
            ("predictor", pred_sd),
            ("flow_policy", flow_sd),
            ("feasibility_head", feas_sd),
            ("proprio_encoder", proprio_sd),
        )
        if not s
    ]
    if missing:
        raise ValueError(
            f"{ckpt_path}: bundle is missing state-dict entries for {missing} "
            "(expected the Stage-C container: predictor/flow_policy/"
            "feasibility_head/proprio_encoder)"
        )

    # -- 宽度推断（saved tensors 为权威；INTERFACES §6.3 config-first 构造）--
    in_proj_w = pred_sd["in_proj.weight"]  # (hidden, patch_dim)
    hidden = int(in_proj_w.shape[0])
    patch_dim = int(in_proj_w.shape[1])
    proprio_hidden = int(proprio_sd["net.0.weight"].shape[0])
    proprio_out = int(proprio_sd["net.4.weight"].shape[0])
    proprio_in = int(proprio_sd["net.0.weight"].shape[1])
    # predictor 条件宽度：cond_mlp.0 = (hidden, action_dim + proprio + feas)
    action_dim = int(pred_sd["cond_mlp.0.weight"].shape[1]) - proprio_out - FEAS_DIM
    m_heads = len({k.split(".")[1] for k in pred_sd if k.startswith("pred_heads.")})
    context_window = int(pred_sd["frame_emb"].shape[0])

    # -- robot-schema proprio dims（R6 路由；g1 = 43/7/3，action 66）----------
    schema = (
        "canonical29"
        if bool(_resolve_param(train_cfg, cfg, "data.synthetic", False))
        else "g1"
    )
    num_joints, base_dim = StageCJ1Trainer.proprio_dims_for_schema(schema)
    expected_in = 2 * int(num_joints) + int(base_dim) + _COM_DIM
    if expected_in != proprio_in:
        # 容忍：以 saved in_dim 反查另一种 schema（checkpoint 与 cfg 不一致时
        # 以 tensors 为准——诚实报告，不猜）。
        other = "g1" if schema == "canonical29" else "canonical29"
        nj2, bd2 = StageCJ1Trainer.proprio_dims_for_schema(other)
        if 2 * int(nj2) + int(bd2) + _COM_DIM == proprio_in:
            schema, num_joints, base_dim = other, nj2, bd2
            expected_in = proprio_in
        else:
            raise ValueError(
                f"proprio_encoder saved in_dim={proprio_in} matches no known "
                f"robot schema (g1 → {2 * 43 + 7 + 3}, canonical29 → "
                f"{2 * 29 + 6 + 3}); bundle/config schema mismatch"
            )

    # -- 超參數（saved tensors 為權威；training-time snapshot > cfg > §3 default）
    feas_state_dim = int(feas_sd["net.0.weight"].shape[1])
    feas_hidden = int(feas_sd["net.0.weight"].shape[0])
    feas_out = int(feas_sd["net.2.weight"].shape[0])
    flow_hidden = int(flow_sd["action_in.weight"].shape[0])
    flow_chunk = int(flow_sd["pos_embed"].shape[1])
    flow_depth = len({k.split(".")[1] for k in flow_sd if k.startswith("blocks.")})
    n_ctx_saved = len({k.split(".")[1] for k in pred_sd if k.startswith("ctx_blocks.")})
    n_dec_saved = len({k.split(".")[1] for k in pred_sd if k.startswith("dec_blocks.")})
    depth = n_ctx_saved + n_dec_saved
    if n_ctx_saved != max(1, depth // 2):
        raise ValueError(
            f"predictor saved block split (ctx={n_ctx_saved}, dec={n_dec_saved}) "
            "is inconsistent with any depth (ctx must be max(1, depth//2))"
        )
    heads = int(_resolve_param(train_cfg, cfg, "models.predictor.heads", 8))
    horizon = int(_resolve_param(train_cfg, cfg, "models.predictor.horizon", 8))
    adaln = bool(_resolve_param(train_cfg, cfg, "models.predictor.adaln", True))
    use_rope = bool(_resolve_param(train_cfg, cfg, "models.predictor.use_rope", True))
    resolution = int(_resolve_param(train_cfg, cfg, "representation.resolution", 384))
    num_patches = (resolution // 16) ** 2  # patch-16 慣例（Risk R1：256px → P=256）

    # 與 saved tensors 交叉驗證（構造後 load_state_dict(strict) 也会擋，这里
    # 給出更明确的錯誤訊息）。
    if hidden % heads != 0:
        raise ValueError(f"predictor hidden ({hidden}) not divisible by heads ({heads})")
    flow_heads = int(_resolve_param(train_cfg, cfg, "models.flow_policy.heads", 8))
    if flow_hidden % flow_heads != 0:
        raise ValueError(
            f"flow_policy hidden ({flow_hidden}) not divisible by heads ({flow_heads})"
        )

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

    predictor = ActionConditionedPredictor(
        JaguarPredictorConfig(
            patch_dim=patch_dim,
            num_patches=num_patches,
            action_dim=action_dim,
            proprio_dim=proprio_out,
            feas_dim=FEAS_DIM,
            hidden=hidden,
            depth=depth,
            heads=heads,
            M=m_heads,
            context_window=context_window,
            horizon=horizon,
            use_rope=use_rope,
            adaln=adaln,
        )
    )
    # cond_dim 以實際管線寬度釘死（mirror stage_c._build_models），避免
    # 訓練中途重建 cond projections。
    cond_total = 2 * patch_dim + SUBTASK_DIM + proprio_out + ENV_DIM
    flow_policy = FlowPolicyHead(
        JaguarFlowPolicyConfig(
            action_dim=action_dim,
            chunk=flow_chunk,
            cond_dim=cond_total,
            hidden=flow_hidden,
            depth=flow_depth,
            heads=flow_heads,
            beta_s=float(_resolve_param(train_cfg, cfg, "models.flow_policy.beta_s", 0.999)),
        )
    )
    feasibility_head = FeasibilityHead(
        JaguarFeasibilityHeadConfig(
            state_dim=feas_state_dim, hidden=feas_hidden, out_dim=feas_out,
        )
    )
    proprio_encoder = ProprioEncoder(
        JaguarProprioEncoderConfig(
            num_joints=int(num_joints),
            base_dim=int(base_dim),
            com_dim=_COM_DIM,
            hidden=proprio_hidden,
            out_dim=proprio_out,
        )
    )

    # FlowPolicyHead cond projections：Stage C 的 warm-up call 已把寬度重建為
    # 實際管線寬度（INTERFACES §6.3）——rebuild 到 saved widths 再 strict load。
    cond_keys = ("z_t", "goal", "subtask_emb", "proprio", "env")
    saved_widths = {
        k: int(flow_sd[f"cond_proj.{k}.weight"].shape[1])
        for k in cond_keys
        if f"cond_proj.{k}.weight" in flow_sd
    }
    if saved_widths and saved_widths != dict(flow_policy._cond_dims):
        flow_policy._cond_dims = saved_widths
        flow_policy.cond_proj = flow_policy._build_cond_proj()

    loads = {
        "predictor": (predictor, pred_sd),
        "flow_policy": (flow_policy, flow_sd),
        "feasibility_head": (feasibility_head, feas_sd),
        "proprio_encoder": (proprio_encoder, proprio_sd),
    }
    for name, (module, sub_sd) in loads.items():
        try:
            module.load_state_dict(sub_sd, strict=True)
        except RuntimeError as exc:
            raise ValueError(
                f"load_jaguar_stack: strict load failed for '{name}' from "
                f"{ckpt_path} — bundle/config architecture mismatch: {exc}"
            ) from exc

    for module in (predictor, flow_policy, feasibility_head, proprio_encoder):
        module.eval()

    meta = {
        "ckpt_path": str(ckpt_path),
        "source": "bundle",
        "patch_dim": patch_dim,
        "num_patches": num_patches,
        "action_dim": action_dim,
        "proprio_dim": proprio_out,
        "feas_dim": FEAS_DIM,
        "robot_schema": schema,
        "num_joints": int(num_joints),
        "base_dim": int(base_dim),
        "com_dim": _COM_DIM,
        "tracker_state_dim": feas_state_dim,
        "horizon": horizon,
        "context_window": context_window,
        "M": m_heads,
        "hidden": hidden,
        "chunk": flow_chunk,
        "bundle_metadata": {
            k: metadata[k] for k in ("stage", "seed", "epoch", "global_step") if k in metadata
        },
    }
    _LOG.info(
        "J1 stack rebuilt from %s: patch_dim=%d num_patches=%d action_dim=%d "
        "schema=%s (%d joints/%d base)",
        ckpt_path, patch_dim, num_patches, action_dim, schema,
        meta["num_joints"], meta["base_dim"],
    )
    return {
        "predictor": predictor,
        "flow_policy": flow_policy,
        "feasibility_head": feasibility_head,
        "proprio_encoder": proprio_encoder,
        "meta": meta,
    }


def _build_fresh_stack(cfg: Any, patch_dim: int, num_patches: int, schema: str) -> tuple:
    """Construct an **untrained** (random-init) J1 stack at encoder dims.

    Mirrors the ``StageCJ1Trainer._build_models`` construction pattern
    (config-first; canonical widths pinned so no mid-run cond rebuild).
    Used only in mock mode without a bundle — the weights carry no research
    meaning and the resulting policy is labeled MOCK.

    Args:
        cfg: Eval config (``models.*`` namespaces).
        patch_dim: Encoder patch width ``d``.
        num_patches: Encoder patch count ``P``.
        schema: Robot schema for the proprio encoder widths.

    Returns:
        ``(modules, meta)`` — the four module handles and a meta dict with
        ``source="fresh-untrained"``.
    """
    _require_torch()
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
    from jaguar.training.stage_c_j1 import (
        ENV_DIM,
        FEAS_DIM,
        SUBTASK_DIM,
        StageCJ1Trainer,
    )

    # LocoMan 評測協議＝二元手（§4.1/§8.1）：64 SONIC ＋ 2 binary-hand = 66。
    action_dim = int(BINARY_ACTION_DIM)
    num_joints, base_dim = StageCJ1Trainer.proprio_dims_for_schema(schema)
    proprio_hidden = int(_cfg_get(cfg, "models.proprio_encoder.hidden", 256))
    proprio_out = int(_cfg_get(cfg, "models.proprio_encoder.out_dim", 256))

    predictor = ActionConditionedPredictor(
        JaguarPredictorConfig(
            patch_dim=patch_dim,
            num_patches=num_patches,
            action_dim=action_dim,
            proprio_dim=proprio_out,
            feas_dim=FEAS_DIM,
            hidden=int(_cfg_get(cfg, "models.predictor.hidden", 512)),
            depth=int(_cfg_get(cfg, "models.predictor.depth", 6)),
            heads=int(_cfg_get(cfg, "models.predictor.heads", 8)),
            M=int(_cfg_get(cfg, "models.predictor.M", 4)),
            context_window=int(_cfg_get(cfg, "models.predictor.context_window", 3)),
            horizon=int(_cfg_get(cfg, "models.predictor.horizon", 8)),
            use_rope=bool(_cfg_get(cfg, "models.predictor.use_rope", True)),
            adaln=bool(_cfg_get(cfg, "models.predictor.adaln", True)),
        )
    )
    cond_total = 2 * patch_dim + SUBTASK_DIM + proprio_out + ENV_DIM
    flow_policy = FlowPolicyHead(
        JaguarFlowPolicyConfig(
            action_dim=action_dim,
            chunk=int(CHUNK),
            cond_dim=cond_total,
            hidden=int(_cfg_get(cfg, "models.flow_policy.hidden", 512)),
            depth=int(_cfg_get(cfg, "models.flow_policy.depth", 6)),
            heads=int(_cfg_get(cfg, "models.flow_policy.heads", 8)),
            beta_s=float(_cfg_get(cfg, "models.flow_policy.beta_s", 0.999)),
        )
    )
    feas_state_dim = int(_cfg_get(cfg, "models.feasibility.state_dim", 64))
    feasibility_head = FeasibilityHead(
        JaguarFeasibilityHeadConfig(
            state_dim=feas_state_dim,
            hidden=int(_cfg_get(cfg, "models.feasibility.hidden", 128)),
            out_dim=int(_cfg_get(cfg, "models.feasibility.out_dim", FEAS_DIM)),
        )
    )
    proprio_encoder = ProprioEncoder(
        JaguarProprioEncoderConfig(
            num_joints=int(num_joints),
            base_dim=int(base_dim),
            com_dim=_COM_DIM,
            hidden=proprio_hidden,
            out_dim=proprio_out,
        )
    )

    modules = {
        "predictor": predictor,
        "flow_policy": flow_policy,
        "feasibility_head": feasibility_head,
        "proprio_encoder": proprio_encoder,
    }
    # cond projections 先行對齊實際管線寬度（patch_dim 非 canonical 384 時
    # 避免首次 sample() 呼叫觸發 rebuild＋warning——同 Stage C warm-up 語義）。
    actual_cond = {
        "z_t": int(patch_dim),
        "goal": int(patch_dim),
        "subtask_emb": SUBTASK_DIM,
        "proprio": proprio_out,
        "env": ENV_DIM,
    }
    if actual_cond != dict(flow_policy._cond_dims):
        flow_policy._cond_dims = actual_cond
        flow_policy.cond_proj = flow_policy._build_cond_proj()
    for module in modules.values():
        module.eval()
    meta = {
        "ckpt_path": None,
        "source": "fresh-untrained",
        "patch_dim": int(patch_dim),
        "num_patches": int(num_patches),
        "action_dim": action_dim,
        "proprio_dim": proprio_out,
        "feas_dim": FEAS_DIM,
        "robot_schema": schema,
        "num_joints": int(num_joints),
        "base_dim": int(base_dim),
        "com_dim": _COM_DIM,
        "tracker_state_dim": feas_state_dim,
        "horizon": int(_cfg_get(cfg, "models.predictor.horizon", 8)),
        "context_window": int(_cfg_get(cfg, "models.predictor.context_window", 3)),
        "M": int(_cfg_get(cfg, "models.predictor.M", 4)),
        "hidden": int(_cfg_get(cfg, "models.predictor.hidden", 512)),
        "chunk": int(CHUNK),
        "bundle_metadata": {},
    }
    _LOG.info(
        "J1 stack built fresh (untrained — MOCK weights): patch_dim=%d "
        "num_patches=%d action_dim=%d schema=%s",
        patch_dim, num_patches, action_dim, schema,
    )
    return modules, meta


# ---------------------------------------------------------------------------
# Policy（harness protocol：reset/step；torch-gated 組裝）
# ---------------------------------------------------------------------------


class JaguarPolicy:
    """Full JAGUAR policy for the LocoMan harness protocol (proposal §8.1).

    Wraps the frozen V-JEPA encoder ＋ the assembled J1 stack and exposes
    ``reset(trial)`` / ``step(obs)`` exactly as
    :class:`~jaguar.eval.locoman_harness.LocoManHarness` consumes::

        policy.reset(trial)        # once per trial
        action = policy.step(obs)  # (chunk, action_dim) float32, e.g. (16, 66)

    ``step`` runs the fast path (§4.4): encode the observation frames with
    the frozen encoder → proprio encode → flow-head Euler sampling over the
    §2 cond dict → action chunk. The feasibility head runs per step (tracker
    proxy, Risk R2) and its §4.7 report is kept in :attr:`diagnostics`; the
    predictor is exposed for planner-side verification (§4.4, owner E) but
    is not on the action path. ``goal`` is the current-frame latent proxy —
    J2 LGF goal generation is Stage D scope (§7.2) and not wired here.

    Every step is deterministic given ``(seed, trial_id, subgoal_index)``:
    the per-step fingerprint seeds both the synthetic-observation RNG and
    ``torch.manual_seed`` (flow-sampling noise). Under mock dynamics the
    harness synthesizes ``{"synthetic": True}`` observations — frames and
    proprio are then generated deterministically at schema widths and the
    full stack still runs end-to-end (labeled MOCK).

    Attributes:
        predictor: ActionConditionedPredictor handle (planner integration).
        flow_policy: FlowPolicyHead handle (action path).
        feasibility_head: FeasibilityHead handle (J0 uplink diagnostics).
        proprio_encoder: ProprioEncoder handle.
        encoder: Frozen V-JEPA encoder (duck-typed ``.encode``).
        meta: Stack metadata dict (dims, schema, ``source``).
        action_dim: Bundle/cfg action width (66 under the LocoMan binary-hand
            protocol for g1 bundles).
        chunk: Action chunk horizon (16).
        mock: True when any part of the run is mock/untrained/synthetic.
        label: :data:`MOCK_LABEL` when ``mock``, else None.
        diagnostics: Last step's diagnostics dict.
    """

    def __init__(
        self,
        modules: dict,
        encoder: Any,
        meta: dict,
        cfg: Any = None,
        seed: int = 0,
        mock: bool = False,
        device: Any = None,
    ) -> None:
        """Store the assembled handles (construction is torch-gated).

        Args:
            modules: Dict with ``predictor`` / ``flow_policy`` /
                ``feasibility_head`` / ``proprio_encoder`` handles.
            encoder: Frozen encoder (duck-typed).
            meta: Stack meta dict (from :func:`load_jaguar_stack` or
                :func:`_build_fresh_stack`).
            cfg: Eval config (planner sampling keys, image dims).
            seed: Base RNG seed (per-step fingerprinting).
            mock: Honest MOCK flag (mock encoder / untrained weights /
                synthetic observations).
            device: Resolution device (already applied by the builder).
        """
        self.predictor = modules["predictor"]
        self.flow_policy = modules["flow_policy"]
        self.feasibility_head = modules["feasibility_head"]
        self.proprio_encoder = modules["proprio_encoder"]
        self.encoder = encoder
        self.meta = dict(meta)
        self.cfg = cfg
        self.seed = int(seed)
        self.mock = bool(mock)
        self.label = MOCK_LABEL if self.mock else None
        self.device = device
        self.action_dim = int(self.meta["action_dim"])
        self.chunk = int(self.meta["chunk"])
        self.n_steps = 0
        self.diagnostics: dict = {}
        self._trial: dict = {}

    def reset(self, trial: dict) -> None:
        """Start a trial (harness protocol: once per trial).

        Args:
            trial: Trial dict from :meth:`LocoManHarness.trials`
                (uses ``trial_id`` / ``instruction``).
        """
        self._trial = dict(trial or {})
        self.n_steps = 0
        self.diagnostics = {}

    def step(self, obs: dict) -> np.ndarray:
        """Produce one action chunk for the current subgoal.

        Args:
            obs: Harness observation dict. ``obs["observation"]`` may carry
                ``image``/``images``/``frames`` (uint8) ＋ ``proprio``
                (schema widths); top-level keys are a defensive fallback.
                ``{"synthetic": True}`` (mock dynamics) → deterministic
                synthetic frames ＋ proprio.

        Returns:
            ``(chunk, action_dim)`` float32 array — ``(16, 66)`` under the
            LocoMan g1 binary-hand protocol.

        Raises:
            ValueError: On malformed frames/proprio (width or schema
                mismatch — no guessing).
        """
        import torch

        from jaguar.training.stage_c_j1 import (
            synthetic_env_summary,
            synthetic_tracker_state,
            subtask_embedding,
        )

        obs = obs if isinstance(obs, Mapping) else {}
        inner = obs.get("observation")
        if not isinstance(inner, Mapping):
            inner = {}
        source: dict = dict(inner)
        for key in ("image", "images", "frames", "proprio", "instruction"):
            if key in obs and key not in source:
                source[key] = obs[key]

        trial = self._trial if self._trial else dict(obs.get("trial") or {})
        subgoal_index = int(obs.get("subgoal_index", 0))

        # 确定性：每步指紋同時 seed synthetic obs RNG 與 flow 採樣噪聲。
        step_seed = _fingerprint(self.seed, str(trial.get("trial_id", "")), subgoal_index)
        torch.manual_seed(step_seed)
        rng = np.random.default_rng(step_seed)

        frames, proprio = self._resolve_observation(source, rng)
        device = self.device if self.device is not None else torch.device("cpu")

        with torch.no_grad():
            z = _encode_images(self.encoder, frames, torch)  # (T, P, d)
            z_t = z[-1:].float()  # (1, P, d) — 当前帧（最新）
            u = self.proprio_encoder(
                torch.as_tensor(proprio["joints_pos"], dtype=torch.float32, device=device).reshape(1, -1),
                torch.as_tensor(proprio["joints_vel"], dtype=torch.float32, device=device).reshape(1, -1),
                torch.as_tensor(proprio["base_pose"], dtype=torch.float32, device=device).reshape(1, -1),
                torch.as_tensor(proprio["com"], dtype=torch.float32, device=device).reshape(1, -1),
            )  # (1, d_u)
            env = torch.as_tensor(
                synthetic_env_summary({"proprio": proprio}),
                dtype=torch.float32, device=device,
            ).reshape(1, -1)  # (1, 64) — J0 envelope proxy（Risk R2）
            instruction = str(source.get("instruction") or trial.get("instruction") or "")
            subtask = torch.as_tensor(
                subtask_embedding(instruction), dtype=torch.float32, device=device
            ).reshape(1, -1)  # (1, 256) — deterministic mock text embedding
            tracker = torch.as_tensor(
                synthetic_tracker_state({"proprio": proprio}),
                dtype=torch.float32, device=device,
            ).reshape(1, -1)  # (1, 64) — tracker proxy（Risk R2）
            feas = self.feasibility_head(tracker)  # (1, 3) §4.7 report

            # §2 cond dict 五鍵；goal＝当前帧 latent proxy（J2 LGF 屬 Stage D）。
            cond = {
                "z_t": z_t,
                "goal": z_t,
                "subtask_emb": subtask,
                "proprio": u,
                "env": env,
            }
            chunks = self.flow_policy.sample(
                cond,
                n=int(_cfg_get(self.cfg, "planner.k_fast_n", 1)),
                steps=int(_cfg_get(self.cfg, "planner.euler_steps", 4)),
            )  # (n, chunk, D) — 快路徑（B=1 契約，INTERFACES §2）
            action = chunks[0].float().cpu().numpy().astype(np.float32)

        self.n_steps += 1
        self.diagnostics = {
            "subgoal_index": subgoal_index,
            "feasibility": feas[0].float().cpu().numpy(),
            "path": "fast",
            "goal_source": "current_frame_proxy",
            "synthetic_observation": not (
                source.get("image") is not None
                or source.get("images") is not None
                or source.get("frames") is not None
            ),
        }
        return action

    def _resolve_observation(self, source: dict, rng: np.random.Generator) -> tuple:
        """Extract (or synthesize) frames ＋ proprio for one step.

        Args:
            source: Merged observation mapping (inner dict ＋ top-level
                fallback keys).
            rng: Per-step deterministic RNG.

        Returns:
            ``(frames_uint8 (T,3,H,W), proprio dict of (width,) float32)``.
        """
        num_joints = int(self.meta["num_joints"])
        base_dim = int(self.meta["base_dim"])
        frames = source.get("images", source.get("image", source.get("frames")))
        proprio = source.get("proprio")
        if frames is None:
            # mock dynamics（{"synthetic": True}）：确定性合成帧＋proprio。
            h = int(_cfg_get(self.cfg, "data.image_h", 376))
            w = int(_cfg_get(self.cfg, "data.image_w", 672))
            frames = rng.integers(0, 256, size=(3, h, w), dtype=np.uint8)
        frames = _normalize_frames(frames)
        if proprio is None:
            proprio = {
                "joints_pos": rng.normal(size=num_joints).astype(np.float32),
                "joints_vel": rng.normal(size=num_joints).astype(np.float32),
                "base_pose": rng.normal(size=base_dim).astype(np.float32),
                # com_proxy 語義（§4.1：real 模式 carry zeros placeholder）。
                "com": np.zeros(_COM_DIM, dtype=np.float32),
            }
        else:
            proprio = _validate_proprio(
                proprio, num_joints, base_dim, str(self.meta.get("robot_schema", "?"))
            )
        return frames, proprio


# ---------------------------------------------------------------------------
# torch-gated：組裝入口
# ---------------------------------------------------------------------------


def build_jaguar_policy(
    cfg: Any,
    seed: int = 0,
    ckpt_path: Optional[str] = None,
    mock: Optional[bool] = None,
    encoder: Any = None,
    device: Optional[Any] = None,
) -> JaguarPolicy:
    """Assemble the full JAGUAR evaluation policy (frozen encoder ＋ J1 stack).

    Two weight sources:

    - ``ckpt_path`` given → :func:`load_jaguar_stack` rebuilds the Stage-C
      stack from the bundle（saved tensors authoritative）. The encoder must
      match the bundle's ``(P, d)``: mock mode gets a bundle-matched
      MockVJEPA adapter; real mode loads the official weights (graceful
      mock fallback → honest MOCK labeling) and a mismatch raises.
    - ``ckpt_path=None`` → mock mode only: a fresh **untrained** stack at
      the encoder dims (``source="fresh-untrained"``; labeled MOCK). Real
      mode without a checkpoint raises — untrained weights are not a real
      evaluation.

    Args:
        cfg: Merged eval config (``representation.*`` / ``models.*`` /
            ``planner.*`` / ``data.*``).
        seed: Base RNG seed (per-step determinism).
        ckpt_path: Stage-C bundle path (optional in mock mode).
        mock: Force mock assembly; None → infer from ``data.synthetic`` /
            ``representation.mock``.
        encoder: Pre-built encoder (duck-typed; testability). None → built
            from cfg (mock-matched adapter when mock ＋ bundle).
        device: Target device; None → the encoder's device when injected,
            else CUDA when available, else CPU.

    Returns:
        :class:`JaguarPolicy` wired for ``LocoManHarness.run_method``.

    Raises:
        ImportError: If torch is unavailable.
        ValueError: On real mode without ``ckpt_path``, encoder/bundle
            dimension mismatches, or a non-64 tracker state dim (the
            Risk-R2 proxy layout is fixed).
    """
    torch = _require_torch()
    if mock is None:
        mock = bool(_cfg_get(cfg, "data.synthetic", False)) or bool(
            _cfg_get(cfg, "representation.mock", False)
        )
    mock = bool(mock)
    encoder_injected = encoder is not None

    # -- stack（bundle 重建 or fresh untrained）-----------------------------
    if ckpt_path is not None:
        stack = load_jaguar_stack(ckpt_path, cfg)
        meta = stack["meta"]
        modules = {
            key: stack[key]
            for key in ("predictor", "flow_policy", "feasibility_head", "proprio_encoder")
        }
    else:
        if not mock:
            raise ValueError(
                "build_jaguar_policy: real (non-mock) mode requires ckpt_path "
                "(a Stage-C bundle) — fresh untrained weights are only "
                "meaningful under mock=True (they are labeled MOCK)"
            )
        meta = None  # fresh stack dims follow the encoder (below)

    # -- encoder（injected > mock-matched adapter > cfg-built）--------------
    if encoder is None:
        if mock and ckpt_path is not None:
            encoder = _build_mock_encoder_for(
                meta["patch_dim"], meta["num_patches"], seed=int(seed)
            )
        else:
            encoder = _build_encoder(cfg, mock=mock)

    if ckpt_path is not None:
        # encoder/bundle 维度一致性（诚实失败，不猜）。
        enc_p = int(getattr(encoder, "num_patches", 0) or 0)
        enc_d = int(getattr(encoder, "patch_dim", 0) or 0)
        if (enc_p, enc_d) != (int(meta["num_patches"]), int(meta["patch_dim"])):
            raise ValueError(
                f"jaguar policy: frozen encoder output (P, d)=({enc_p}, {enc_d}) "
                f"does not match the bundle stack (num_patches, patch_dim)="
                f"({meta['num_patches']}, {meta['patch_dim']}) — set "
                "representation.weights_path to the official V-JEPA weights "
                "used at training time, or run in mock mode (mock=True) for "
                "a bundle-matched mock encoder"
            )
    else:
        patch_dim = int(encoder.patch_dim)
        num_patches = int(encoder.num_patches)
        # Eval-side fresh stack 锁定 LocoMan G1 協議（§4.1/§8.1：43 joints /
        # 7 base / 3 com；action 66＝64 SONIC＋2 binary-hand）。bundle 路徑的
        # schema 以 saved tensors 為權威，不受此預設影響。
        schema = "g1"
        modules, meta = _build_fresh_stack(cfg, patch_dim, num_patches, schema)

    if int(meta["tracker_state_dim"]) != 64:
        raise ValueError(
            f"feasibility tracker_state_dim={meta['tracker_state_dim']} but "
            "the Stage-C proxy layout is fixed at 64 (Risk R2) — bundle "
            "config mismatch"
        )

    # -- device（injected encoder 跟随其自身；否则 CUDA 可用则 CUDA）----------
    if device is None:
        if encoder_injected:
            device = getattr(encoder, "device", None)
        if device is None:
            device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    elif isinstance(device, (str, tuple)):
        device = torch.device(device)
    to_fn = getattr(encoder, "to", None)
    if callable(to_fn):
        encoder.to(device)
    for module in modules.values():
        module.to(device)
        module.eval()

    encoder_mock = bool(getattr(encoder, "is_mock", False))
    policy_mock = bool(mock) or encoder_mock or ckpt_path is None
    _LOG.info(
        "JAGUAR policy assembled: source=%s action=(%d, %d) schema=%s mock=%s",
        meta["source"], meta["chunk"], meta["action_dim"],
        meta["robot_schema"], policy_mock,
    )
    if policy_mock:
        _LOG.warning("JAGUAR policy runs on MOCK components — %s", MOCK_LABEL)
    return JaguarPolicy(
        modules,
        encoder,
        meta,
        cfg=cfg,
        seed=int(seed),
        mock=policy_mock,
        device=device,
    )