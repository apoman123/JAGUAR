"""Threshold-calibration pilot tooling (plan P11.5/R7; proposal §8.11).

Rebuilds the Stage-C J1 stack from a ``jaguar.utils`` checkpoint bundle,
collects the four gate signals on held-out real LocoMan windows
(energy / feasibility / ensemble variance / bank nearest-neighbour distance)
and reports quantile distributions plus **proposed** gate thresholds.

Pre-registration discipline (proposal §8.11; INTERFACES §0.5):

- every proposed threshold is marked ``proposed — pending review``;
- **nothing auto-locks** — this module never writes configs/README; the R6
  pre-registration lock is a separate human-reviewed step;
- mock/synthetic runs carry :data:`MOCK_LABEL`.

Signal definitions (what a human reviews before locking τ):

1. ``energy`` — :class:`~jaguar.modeling.modeling_energy.SpatialDecomposedEnergy`
   on the predictor rollout ŷ (final step, head-mean) vs the nearest bank
   reference ``z_boundary`` (§7 Stage S). Called **positionally** per
   INTERFACES §5.1: ``energy_fn(pred_z, goal, region_weights, ensemble_var,
   feasibility, balance)``. ``lam/mu/nu/dist`` come from the
   ``models.energy`` config namespace (INTERFACES §3). Region weights are an
   all-ones ``(B, 1, P)`` mask: Stage C does not train a GroundingHead
   (INTERFACES §4.6 is Stage D scope), so R=1 reduces term 1 exactly to the
   global per-patch distance (Proposition 0, §5.3). ``balance=None``: real-mode
   CoM is a zeros placeholder (``com_proxy``, dataset ``summary()``), so the
   ``nu`` term is skipped and reported as such.
2. ``feasibility`` — FeasibilityHead output ``(B, 3)`` in the §4.7 layout
   ``[balance_margin, envelope_shortfall, tracking_error]``, driven by the
   same deterministic tracker-state proxy Stage C trained on
   (:func:`jaguar.training.stage_c_j1.synthetic_tracker_state`; Risk R2 —
   real tracker fields pending server-side SONIC inspection).
3. ``ensemble_var`` — per-window scalar mean of the elementwise M-head
   variance at the final rollout step (the exact quantity the energy risk
   term consumes: ``lam · mean(ensemble_var)``, §5.3; N3 risk signal §5.2).
4. ``nn_dist`` — per-window minimum :func:`~jaguar.eval.svp_metrics.latent_distance`
   (§2 convention: per-patch L2, mean over P) from the window's current
   frame latent to every bank ``z_boundary`` reference.

Torch discipline (INTERFACES §0.3): this module imports WITHOUT torch —
every torch/modeling use is a lazy import inside functions. The pure-logic
pieces (:func:`summarize`, the mock signal path, report assembly) are
torch-free and locally testable (``tests/test_calibration.py``); model
rebuild/signal collection are torch-gated (server-side).

Windows convention: each window is a LocoManDataset sample dict
(``image`` (3, H, W) uint8, ``proprio`` schema-aware, ``action`` (16, A));
images are fed through the same convention Stage C uses
(uint8 → float32 ``[0, 1]`` → bilinear resize to the encoder resolution →
frozen encoder, ``no_grad``; mirrors ``StageCJ1Trainer._encode_images``).
Memory is bounded by processing windows in chunks (default 32,
``eval.calibration_chunk_size`` extension key) — no full materialization.

Pass-2 tooling (plan P12.5/F4) — additive only, the R7 API is untouched:

- **Energy-weights override** — ``eval.calibration.energy_weights_override``
  (``lam``/``mu``/``nu``/``dist``, per key) resolves
  **explicit override > bundle metadata snapshot > config > default**
  (:func:`resolve_energy_weights`). The bundle-wins rule (INTERFACES §6.2:
  ``metadata["config"]`` is authoritative for the rebuilt stack) made
  ``--set models.energy.*`` ineffective against the training-time snapshot —
  the pass-1 tooling gap this layer closes.
- **Weight-sensitivity sweep** — :func:`sweep_energy_weights` re-weights a
  **single** collection pass over a (λ, μ, ν) grid (default ``{0.5, 1.0, 2.0}³``,
  config ``eval.calibration.sweep_weights``) via component decomposition
  (region / λ·mean(ens_var) / μ·Φ(feas) recovered analytically) and reports
  per-group distribution + discriminability stats (p95/p50 ratio, std/mean,
  tail mass above the base-run τ_e candidates). Everything is
  ``proposed — pending review``; **nothing auto-locks** (the R6 lock stays a
  human step).
- **Stability options** — deterministic ``window_stride`` subsampling of the
  seeded window selection and :func:`bootstrap_stability` (seeded,
  window-level bootstrap of the proposed candidates), a window-level
  approximation of the §8.11 ≥3-seeds protocol.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from jaguar.utils import get_logger, set_seed

__all__ = [
    "MOCK_LABEL",
    "PROPOSED_STATUS",
    "FEAS_NAMES",
    "GATE_PLACEHOLDERS",
    "load_j1_stack",
    "collect_signals",
    "summarize",
    "run_calibration",
    # pass-2 (P12.5/F4) — additive exports; the R7 API above is unchanged.
    "resolve_energy_weights",
    "sweep_energy_weights",
    "bootstrap_stability",
]

#: 誠實紀律（INTERFACES §0.5）：mock/synthetic 产出一律標記（与兄弟模块同字串）。
MOCK_LABEL = "MOCK — pipeline check only, not research results"

#: 每个提案门槛的诚实标注（proposal §8.11 预注册纪律——绝不写成已达成）。
PROPOSED_STATUS = "proposed — pending review"

#: FeasibilityHead 报告布局（INTERFACES §4.7 / §5.8）。
FEAS_NAMES = ("balance_margin", "envelope_shortfall", "tracking_error")

#: gate 【目標】占位（INTERFACES §2 / configs/base.yaml）——仅作为对照写入
#: 报告，供人工复核；本模块不读取也不修改 config 檔案。
GATE_PLACEHOLDERS = {"tau_e": 1.0, "tau_v": 0.5, "tau_m": 0.1}

#: Energy 項權重的默认层（INTERFACES §3 ``models.energy`` namespace；
#: 【目標】占位 pending pilot calibration — proposal §8.11）。
_ENERGY_WEIGHT_KEYS = ("lam", "mu", "nu", "dist")
_ENERGY_WEIGHT_DEFAULTS = {"lam": 1.0, "mu": 1.0, "nu": 1.0, "dist": "l1"}

#: pass-2 (P12.5/F4) 敏感度掃描：(lam, mu, nu) 三軸、每軸默认值，以及
#: config 覆盖键 ``eval.calibration.sweep_weights``（list → 套用到三軸；
#: dict → per-axis）。报告体积护栏：网格乘积上限。
_SWEEP_AXES = ("lam", "mu", "nu")
_SWEEP_GRID_DEFAULT = (0.5, 1.0, 2.0)
_MAX_SWEEP_GROUPS = 1024

_MISSING = object()

_LOG = get_logger("jaguar.eval.calibration")


# ---------------------------------------------------------------------------
# 純邏輯：config 取值 helper（torch-free；Config 點號 vs plain dict）
# ---------------------------------------------------------------------------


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
    """Resolve a hyperparameter: training-time config > passed cfg > default.

    The checkpoint bundle embeds the training-time config snapshot
    (``metadata["config"]``, ``BaseTrainer.save_ckpt``); architecture keys
    must match the saved tensors, so the snapshot wins over a possibly
    re-overridden calibration config.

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


# ---------------------------------------------------------------------------
# 純邏輯：energy 權重解析（pass-2, P12.5/F4）＋ sweep 網格 helper
# ---------------------------------------------------------------------------


def resolve_energy_weights(
    cfg: Any, bundle_weights: Mapping[str, Any] | None = None
) -> tuple[dict, dict]:
    """Resolve the energy term weights ``lam``/``mu``/``nu``/``dist``.

    Precedence per key (pass-2, P12.5/F4 — closes the pass-1 tooling gap
    where the bundle-wins rule made ``--set models.energy.*`` ineffective):

    1. **explicit override** — ``eval.calibration.energy_weights_override``
       (mapping with any subset of ``lam``/``mu``/``nu``/``dist``);
    2. **bundle metadata snapshot** — ``bundle_weights`` (the
       ``models.energy`` sub-mapping of the checkpoint bundle's
       ``metadata["config"]``, exposed by :func:`load_j1_stack` as
       ``meta["bundle_energy_weights"]``; INTERFACES §6.2 config-first);
    3. **caller config** — ``models.energy.<key>`` (INTERFACES §3);
    4. **default** — :data:`_ENERGY_WEIGHT_DEFAULTS`（【目標】占位）.

    Args:
        cfg: Calibration config (``Config`` or nested mapping).
        bundle_weights: Bundle-snapshot ``models.energy`` mapping (or None
            — mock path / bundles without the namespace).

    Returns:
        ``(weights, sources)`` — ``weights`` maps each key to its resolved
        value (``lam``/``mu``/``nu`` floats, ``dist`` str); ``sources`` maps
        each key to the winning layer (``"override"`` / ``"bundle"`` /
        ``"config"`` / ``"default"``) for honest reporting.

    Raises:
        ValueError: On unknown override keys, non-numeric weights, or a
            ``dist`` outside ``DIST_OPTIONS``.
    """
    from jaguar.modeling.modeling_energy import DIST_OPTIONS

    override = _cfg_get(cfg, "eval.calibration.energy_weights_override", None)
    if override is not None and not isinstance(override, Mapping):
        raise ValueError(
            "eval.calibration.energy_weights_override must be a mapping "
            "(lam/mu/nu/dist), got "
            f"{type(override).__name__}"
        )
    override = dict(override) if override else {}
    unknown = sorted(set(override) - set(_ENERGY_WEIGHT_KEYS))
    if unknown:
        raise ValueError(
            f"eval.calibration.energy_weights_override has unknown key(s) "
            f"{unknown} (allowed: {list(_ENERGY_WEIGHT_KEYS)})"
        )
    bundle = dict(bundle_weights) if isinstance(bundle_weights, Mapping) else {}

    weights: dict = {}
    sources: dict = {}
    for key, default in _ENERGY_WEIGHT_DEFAULTS.items():
        if key in override and override[key] is not None:
            value, source = override[key], "override"
        elif key in bundle and bundle[key] is not None:
            value, source = bundle[key], "bundle"
        else:
            value = _cfg_get(cfg, f"models.energy.{key}", _MISSING)
            if value is _MISSING:
                value, source = default, "default"
            else:
                source = "config"
        if key == "dist":
            value = str(value)
            if value not in DIST_OPTIONS:
                raise ValueError(
                    f"energy dist must be one of {list(DIST_OPTIONS)}, got "
                    f"{value!r} (source: {source})"
                )
        else:
            try:
                value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"energy weight '{key}' must be numeric, got {value!r} "
                    f"(source: {source})"
                ) from exc
        weights[key] = value
        sources[key] = source
    return weights, sources


def _parse_grid_axis(raw: Any, axis: str) -> list:
    """Coerce one sweep-grid axis spec to a sorted-unique float list.

    Accepts ``None`` (→ :data:`_SWEEP_GRID_DEFAULT`), a number, a
    comma-separated string (what ``--set eval.calibration.sweep_weights=…``
    produces), or a list/tuple of numbers.

    Args:
        raw: Raw axis spec.
        axis: Axis name (error messages only).

    Returns:
        Sorted, deduplicated list of finite floats.

    Raises:
        ValueError: On unparsable / empty / non-finite specs.
    """
    if raw is None:
        values: list = list(_SWEEP_GRID_DEFAULT)
    elif isinstance(raw, str):
        try:
            values = [float(part) for part in raw.split(",") if part.strip()]
        except ValueError as exc:
            raise ValueError(
                f"sweep grid axis '{axis}' string {raw!r} is not comma-"
                f"separated numbers"
            ) from exc
    elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
        values = [float(raw)]
    elif isinstance(raw, (list, tuple)):
        try:
            values = [float(v) for v in raw]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"sweep grid axis '{axis}' list {raw!r} contains non-numeric "
                f"entries"
            ) from exc
    else:
        raise ValueError(
            f"sweep grid axis '{axis}' must be a number, comma string, or "
            f"list, got {type(raw).__name__}"
        )
    if not values:
        raise ValueError(f"sweep grid axis '{axis}' is empty")
    for value in values:
        if not math.isfinite(value):
            raise ValueError(
                f"sweep grid axis '{axis}' has non-finite value {value!r}"
            )
    return sorted(set(values))


def _resolve_sweep_grid(
    cfg: Any = None, grid: Mapping[str, Any] | Sequence[float] | None = None
) -> dict:
    """Resolve the (lam, mu, nu) sweep grid: explicit > config > default.

    ``grid`` (function argument, e.g. from tests) wins; else the config key
    ``eval.calibration.sweep_weights`` — a list/number/comma-string applies
    the same values to all three axes, a mapping overrides per axis; else
    :data:`_SWEEP_GRID_DEFAULT` per axis.

    Args:
        cfg: Config to read ``eval.calibration.sweep_weights`` from.
        grid: Explicit grid spec (overrides cfg).

    Returns:
        ``{axis: [floats]}`` for each of ``lam``/``mu``/``nu``.

    Raises:
        ValueError: On unknown axis keys or a grid product above
            :data:`_MAX_SWEEP_GROUPS` (report-size guard).
    """
    if grid is None and cfg is not None:
        grid = _cfg_get(cfg, "eval.calibration.sweep_weights", None)
    if grid is None:
        return {axis: list(_SWEEP_GRID_DEFAULT) for axis in _SWEEP_AXES}
    if isinstance(grid, Mapping):
        unknown = sorted(set(grid) - set(_SWEEP_AXES))
        if unknown:
            raise ValueError(
                f"sweep grid has unknown axis key(s) {unknown} "
                f"(allowed: {list(_SWEEP_AXES)})"
            )
        resolved = {
            axis: _parse_grid_axis(grid.get(axis), axis) for axis in _SWEEP_AXES
        }
    else:
        common = _parse_grid_axis(grid, "sweep_weights")
        resolved = {axis: list(common) for axis in _SWEEP_AXES}
    product = 1
    for axis in _SWEEP_AXES:
        product *= len(resolved[axis])
    if product > _MAX_SWEEP_GROUPS:
        raise ValueError(
            f"sweep grid product {product} exceeds {_MAX_SWEEP_GROUPS} "
            f"groups — shrink eval.calibration.sweep_weights"
        )
    return resolved


def _require_torch():
    """Import torch lazily; raise a helpful ImportError when absent.

    Returns:
        The ``torch`` module.

    Raises:
        ImportError: If torch is not installed (local box — the model
            rebuild/signal paths are server-side; INTERFACES §0.3).
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "load_j1_stack/collect_signals require torch (Stage-C stack "
            "rebuild + frozen encoder forwards are torch-gated); run on the "
            "server (.venv-torch) or use the mock calibration path — the "
            "local box runs the torch-free pure-logic tests (INTERFACES §0.3)"
        ) from exc
    return torch


def _rng_seed(tag: str, seed: int) -> list:
    """Stable integer seed list for :func:`numpy.random.default_rng`.

    SeedSequence 不接受字串 seed——以 sha256 前 4 bytes 產生确定性的
    整數指紋，讓不同用途（mock bank / mock signals / window 揀選）的
    RNG 流互相獨立且可重現。

    Args:
        tag: Domain-separation label (e.g. ``"calibration-mock"``).
        seed: Base run seed.

    Returns:
        ``[seed, fingerprint]`` list usable as a default_rng seed.
    """
    import hashlib

    fp = int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big")
    return [int(seed), fp]


def _chunked(items: Iterable[Any], size: int) -> Iterator[list]:
    """Yield lists of at most ``size`` items from ``items`` (lazy).

    Args:
        items: Any iterable (generator-friendly — streaming datasets).
        size: Chunk size (>= 1).

    Returns:
        Iterator of lists.

    Raises:
        ValueError: On ``size < 1``.
    """
    if int(size) < 1:
        raise ValueError(f"chunk size must be >= 1, got {size}")
    chunk: list = []
    for item in items:
        chunk.append(item)
        if len(chunk) >= int(size):
            yield chunk
            chunk = []
    if chunk:
        yield chunk


# ---------------------------------------------------------------------------
# torch-gated：J1 stack rebuild from the Stage-C bundle
# ---------------------------------------------------------------------------


def load_j1_stack(ckpt_path: str | Path, cfg: Any) -> dict:
    """Rebuild the Stage-C J1 stack from a checkpoint bundle (config-first).

    Mirrors :meth:`jaguar.training.stage_c_j1.StageCJ1Trainer._build_models`:
    the four trainable modules (``predictor`` / ``flow_policy`` /
    ``feasibility_head`` / ``proprio_encoder``) are constructed via
    :mod:`jaguar.modeling.configuration_jaguar` configs (INTERFACES §6.2) and
    their state dicts loaded from the bundle's container state dict
    (``state["model"]``, submodule-prefixed; DDP ``module.`` prefixes
    tolerated). Widths that the state dict pins are **inferred from the
    saved tensors** (authoritative): ``patch_dim``/``hidden`` from
    ``predictor.in_proj``, ``action_dim`` from ``predictor.cond_mlp``
    (minus ``proprio_dim``/``feas_dim``), ``M``/``context_window`` from
    ``pred_heads``/``frame_emb``, proprio schema widths from
    ``proprio_encoder.net`` (robot-schema-aware via
    :meth:`jaguar.training.stage_c_j1.StageCJ1Trainer.proprio_dims_for_schema`
    — g1 = 43 joints / 7 base / 3 com, action 66; canonical29 = 29/6/3).
    ``num_patches`` is derived from ``representation.resolution``
    (patch-16 convention: ``(res // 16) ** 2``; real ViT-L @256px → P=256,
    d=1024 — matches the Stage-S bank). The FlowPolicyHead cond projections
    are rebuilt at the saved per-key widths before loading (Stage C pinned
    them via the warm-up call, INTERFACES §6.3).

    The frozen V-JEPA encoder is **not** loaded here — the caller loads it
    separately (``representation.weights_path`` from cfg) and passes it to
    :func:`collect_signals`.

    Pass-2 (P12.5/F4): the bundle snapshot's ``models.energy`` weights are
    exposed additively as ``meta["bundle_energy_weights"]`` so
    :func:`collect_signals` / :func:`resolve_energy_weights` can honour the
    bundle-wins rule (explicit override > bundle snapshot > config >
    default). No existing key or parameter changes — F3 read-only reuse is
    unaffected.

    Args:
        ckpt_path: Stage-C bundle (``outputs/stage_c/best.pt``) saved by
            :func:`jaguar.utils.save_checkpoint` (state dicts + params).
        cfg: Calibration config (dotted access; fallback for hyperparameters
            the bundle snapshot does not carry).

    Returns:
        Dict with the four model handles (``predictor``, ``flow_policy``,
        ``feasibility_head``, ``proprio_encoder``) plus a ``meta`` dict
        (dims, robot schema, bundle metadata — JSON-safe subset).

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
    missing = [n for n, s in (
        ("predictor", pred_sd), ("flow_policy", flow_sd),
        ("feasibility_head", feas_sd), ("proprio_encoder", proprio_sd),
    ) if not s]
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
    expected_in = 2 * int(num_joints) + int(base_dim) + 3
    if expected_in != proprio_in:
        # 容忍：以 saved in_dim 反查另一种 schema（checkpoint 与 cfg 不一致时
        # 以 tensors 为准——诚实报告，不猜）。
        other = "g1" if schema == "canonical29" else "canonical29"
        nj2, bd2 = StageCJ1Trainer.proprio_dims_for_schema(other)
        if 2 * int(nj2) + int(bd2) + 3 == proprio_in:
            schema, num_joints, base_dim = other, nj2, bd2
            expected_in = proprio_in
        else:
            raise ValueError(
                f"proprio_encoder saved in_dim={proprio_in} matches no known "
                f"robot schema (g1 → {2 * 43 + 7 + 3}, canonical29 → "
                f"{2 * 29 + 6 + 3}); bundle/config schema mismatch"
            )

    # -- 超參數（saved tensors 為權威；training-time snapshot > cfg > §3 default）
    # feasibility dims：net = [Linear(state,hidden), GELU, Linear(hidden,out)]
    feas_state_dim = int(feas_sd["net.0.weight"].shape[1])
    feas_hidden = int(feas_sd["net.0.weight"].shape[0])
    feas_out = int(feas_sd["net.2.weight"].shape[0])
    # flow dims：action_in (hidden, action_dim)、pos_embed (1, chunk, hidden)、
    # blocks.N.* 數量 = depth
    flow_hidden = int(flow_sd["action_in.weight"].shape[0])
    flow_chunk = int(flow_sd["pos_embed"].shape[1])
    flow_depth = len({k.split(".")[1] for k in flow_sd if k.startswith("blocks.")})
    # predictor depth：ctx_blocks + dec_blocks 數量（n_ctx = max(1, depth//2)）
    n_ctx_saved = len({k.split(".")[1] for k in pred_sd if k.startswith("ctx_blocks.")})
    n_dec_saved = len({k.split(".")[1] for k in pred_sd if k.startswith("dec_blocks.")})
    depth = n_ctx_saved + n_dec_saved
    if n_ctx_saved != max(1, depth // 2):
        raise ValueError(
            f"predictor saved block split (ctx={n_ctx_saved}, dec={n_dec_saved}) "
            f"is inconsistent with any depth (ctx must be max(1, depth//2))"
        )
    heads = int(_resolve_param(train_cfg, cfg, "models.predictor.heads", 8))
    horizon = int(_resolve_param(train_cfg, cfg, "models.predictor.horizon", 8))
    adaln = bool(_resolve_param(train_cfg, cfg, "models.predictor.adaln", True))
    use_rope = bool(_resolve_param(train_cfg, cfg, "models.predictor.use_rope", True))
    resolution = int(_resolve_param(train_cfg, cfg, "representation.resolution", 384))
    num_patches = (resolution // 16) ** 2  # patch-16 慣例（Risk R1 查證：256px → P=256）

    # 與 saved tensors 交叉驗證（構造後 load_state_dict(strict) 也会擋，这里
    # 給出更明确的錯誤訊息）。
    if hidden % heads != 0:
        raise ValueError(f"predictor hidden ({hidden}) not divisible by heads ({heads})")
    if flow_hidden % int(_resolve_param(train_cfg, cfg, "models.flow_policy.heads", 8)) != 0:
        raise ValueError(
            f"flow_policy hidden ({flow_hidden}) not divisible by heads "
            f"({_resolve_param(train_cfg, cfg, 'models.flow_policy.heads', 8)})"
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

    predictor = ActionConditionedPredictor(JaguarPredictorConfig(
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
    ))
    # cond_dim 以實際管線寬度釘死（mirror stage_c._build_models：
    # 2*d + S_DIM + d_u + E_DIM），避免訓練中途重建 cond projections。
    cond_total = 2 * patch_dim + SUBTASK_DIM + proprio_out + ENV_DIM
    flow_policy = FlowPolicyHead(JaguarFlowPolicyConfig(
        action_dim=action_dim,
        chunk=flow_chunk,
        cond_dim=cond_total,
        hidden=flow_hidden,
        depth=flow_depth,
        heads=int(_resolve_param(train_cfg, cfg, "models.flow_policy.heads", 8)),
        beta_s=float(_resolve_param(train_cfg, cfg, "models.flow_policy.beta_s", 0.999)),
    ))
    feasibility_head = FeasibilityHead(JaguarFeasibilityHeadConfig(
        state_dim=feas_state_dim, hidden=feas_hidden, out_dim=feas_out,
    ))
    proprio_encoder = ProprioEncoder(JaguarProprioEncoderConfig(
        num_joints=int(num_joints), base_dim=int(base_dim), com_dim=3,
        hidden=proprio_hidden, out_dim=proprio_out,
    ))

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
                f"load_j1_stack: strict load failed for '{name}' from "
                f"{ckpt_path} — bundle/config architecture mismatch: {exc}"
            ) from exc

    for module in (predictor, flow_policy, feasibility_head, proprio_encoder):
        module.eval()

    # bundle snapshot 的 models.energy 權重（pass-2 P12.5/F4；可能不存在）。
    raw_energy = _dotted_get(train_cfg, "models.energy", None)

    meta = {
        "ckpt_path": str(ckpt_path),
        "patch_dim": patch_dim,
        "num_patches": num_patches,
        "action_dim": action_dim,
        "proprio_dim": proprio_out,
        "feas_dim": FEAS_DIM,
        "robot_schema": schema,
        "num_joints": int(num_joints),
        "base_dim": int(base_dim),
        "com_dim": 3,
        "tracker_state_dim": feas_state_dim,
        "horizon": horizon,
        "context_window": context_window,
        "M": m_heads,
        "hidden": hidden,
        "chunk": flow_chunk,
        "bundle_metadata": {
            k: metadata[k]
            for k in ("stage", "seed", "epoch", "global_step")
            if k in metadata
        },
        # pass-2 (P12.5/F4)：bundle snapshot 的 models.energy 權重（additive
        # key；resolve_energy_weights 的 bundle 層用它——显式 override 仍最高）。
        "bundle_energy_weights": {
            k: raw_energy[k]
            for k in _ENERGY_WEIGHT_KEYS
            if isinstance(raw_energy, Mapping) and k in raw_energy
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


# ---------------------------------------------------------------------------
# torch-gated：signal collection on held-out windows
# ---------------------------------------------------------------------------


def _encode_images(encoder: Any, images_uint8: np.ndarray, torch) -> Any:
    """Encode ``(B, 3, H, W)`` uint8 frames to float32 latents (Stage C conv).

    Mirrors ``StageCJ1Trainer._encode_images``: uint8 → float32 ``/255``
    (the ``[0, 1]`` convention) → bilinear resize to the encoder resolution
    when needed → frozen encoder under ``no_grad``.

    Args:
        encoder: Duck-typed frozen encoder (``.encode`` / ``.device`` /
            optional ``.resolution``).
        images_uint8: Stacked ``(B, 3, H, W)`` uint8 frames.
        torch: The torch module.

    Returns:
        ``(B, P, d)`` float32 tensor on the encoder device.
    """
    fn = torch.nn.functional
    x = torch.as_tensor(images_uint8, dtype=torch.float32).div_(255.0)
    res = getattr(encoder, "resolution", None)
    if res is not None and (int(x.shape[-2]) != int(res) or int(x.shape[-1]) != int(res)):
        x = fn.interpolate(
            x, size=(int(res), int(res)), mode="bilinear", align_corners=False
        )
    device = getattr(encoder, "device", None)
    if device is not None:
        x = x.to(device)
    with torch.no_grad():
        z = encoder.encode(x)
    return z.float()


def collect_signals(
    stack: dict,
    encoder: Any,
    windows: Iterable[Mapping[str, Any]],
    bank: Any,
    cfg: Any,
) -> dict[str, np.ndarray]:
    """Collect the four gate signals over held-out windows (torch-gated).

    For each window (a LocoManDataset sample dict): the image frame is
    encoded by the frozen encoder (Stage C ``[0, 1]`` float convention), the
    predictor rolls out ``K = meta["horizon"]`` steps from the frame latent
    conditioned on the window's action chunk (anchor-frame proprio/feas
    encodings replicated across steps — single-frame windows carry no future
    proprio; documented approximation), and the signals are:

    - ``energy`` (n,): positional energy call (INTERFACES §5.1) on the final
      rollout step — head-mean prediction vs the nearest bank ``z_boundary``
      goal (retrieval proxy), all-ones ``(B, 1, P)`` region mask (no
      GroundingHead in Stage C → Prop 0 global degeneration), ensemble
      variance, feasibility report, ``balance=None`` (CoM is a proxy in
      real mode); ``lam/mu/nu/dist`` from ``models.energy`` cfg.
    - ``feasibility`` (n, 3): FeasibilityHead output, §4.7 layout, driven by
      the Stage-C tracker-state proxy (Risk R2).
    - ``ensemble_var`` (n,): scalar mean of the final-step M-head variance.
    - ``nn_dist`` (n,): min §2 latent distance from the frame latent to all
      bank references. ``nn_ref_idx`` (n,) int64: argmin reference index
      (audit trail for human review).

    Windows are processed in chunks (``eval.calibration_chunk_size``,
    default 32) under ``no_grad`` — memory-bounded, CPU-or-GPU agnostic
    (models are moved to the encoder device).

    Args:
        stack: Output of :func:`load_j1_stack` (model handles + ``meta``).
        encoder: Frozen V-JEPA encoder (duck-typed ``.encode``).
        windows: Iterable of sample dicts (``image``/``proprio``/``action``;
            generator-friendly — the streaming LocoManDataset is never fully
            materialized).
        bank: :class:`~jaguar.data.reference_bank.ReferenceBank` with
            ``(P, d)`` ``z_boundary`` references (real bank: (256, 1024)).
        cfg: Config for ``models.energy.*`` weights and chunk size.

    Returns:
        Dict of ``(n,)``/``(n, 3)`` numpy arrays keyed ``energy``,
        ``feasibility``, ``ensemble_var``, ``nn_dist``, ``nn_ref_idx``.

    Raises:
        ImportError: If torch is unavailable.
        ValueError: On empty windows/bank, dimension mismatches (bank vs
            encoder, sample vs stack schema), or a tracker state_dim that
            the fixed-64 proxy cannot drive.
    """
    torch = _require_torch()
    from jaguar.eval.svp_metrics import pairwise_latent_distances
    from jaguar.modeling.modeling_energy import SpatialDecomposedEnergy
    from jaguar.modeling.modeling_predictor import ActionConditionedPredictor
    from jaguar.training.stage_c_j1 import synthetic_tracker_state

    meta = stack["meta"]
    predictor = stack["predictor"]
    feasibility_head = stack["feasibility_head"]
    proprio_encoder = stack["proprio_encoder"]

    records = list(getattr(bank, "records", bank))
    if not records:
        raise ValueError("collect_signals: bank has no reference records")
    refs = np.stack([np.asarray(r.z_boundary, dtype=np.float32) for r in records])
    if refs.ndim != 3:
        raise ValueError(f"bank z_boundary must be (P, d) per record, got stack {refs.shape}")

    # device：跟随 frozen encoder（GPU 可用時整个 stack 搬上去——R6 pilot 同語義）。
    device = getattr(encoder, "device", None)
    if device is None:
        device = torch.device("cpu")
    for module in (predictor, feasibility_head, proprio_encoder):
        module.to(device)
        module.eval()

    patch_dim = int(meta["patch_dim"])
    num_patches = int(meta["num_patches"])
    action_dim = int(meta["action_dim"])
    num_joints = int(meta["num_joints"])
    base_dim = int(meta["base_dim"])
    tracker_dim = int(meta["tracker_state_dim"])
    horizon = int(meta["horizon"])
    if tracker_dim != 64:
        raise ValueError(
            f"feasibility tracker_state_dim={tracker_dim} but the Stage-C "
            "proxy layout is fixed at 64 (Risk R2) — bundle/proxy mismatch"
        )
    if int(refs.shape[1]) != num_patches or int(refs.shape[2]) != patch_dim:
        raise ValueError(
            f"bank references (P, d)={refs.shape[1:]} do not match the stack "
            f"(num_patches, patch_dim)=({num_patches}, {patch_dim})"
        )

    # pass-2 (P12.5/F4)：显式 override > bundle snapshot > config > default。
    # stack["meta"]["bundle_energy_weights"] 由 load_j1_stack 从 bundle
    # metadata config snapshot 抽出（旧 bundle 無此 key 時為空 dict）。
    energy_weights, energy_weight_sources = resolve_energy_weights(
        cfg,
        bundle_weights=(stack.get("meta") or {}).get("bundle_energy_weights"),
    )
    energy_fn = SpatialDecomposedEnergy(
        lam=energy_weights["lam"],
        mu=energy_weights["mu"],
        nu=energy_weights["nu"],
        dist=energy_weights["dist"],
    )
    chunk = int(_cfg_get(cfg, "eval.calibration_chunk_size", 32))
    refs64 = refs.astype(np.float64)  # §2 距離慣例は float64（chunk 外で一度だけ）

    acc: dict[str, list] = {
        "energy": [], "feasibility": [], "ensemble_var": [],
        "nn_dist": [], "nn_ref_idx": [],
    }
    n_done = 0
    for batch in _chunked(windows, chunk):
        samples = list(batch)
        b = len(samples)
        images = np.stack([np.asarray(s["image"], dtype=np.uint8) for s in samples])
        z = _encode_images(encoder, images, torch)  # (B, P, d) on device
        if tuple(z.shape[1:]) != (num_patches, patch_dim):
            raise ValueError(
                f"encoder output {tuple(z.shape[1:])} != stack "
                f"(num_patches, patch_dim)=({num_patches}, {patch_dim})"
            )

        # (d) NN 統計（numpy；§2 latent_distance 慣例；bank 全 references）
        z_np = z.detach().cpu().numpy().astype(np.float64)
        dists = pairwise_latent_distances(z_np, refs64)  # (B, m)
        nn_idx = dists.argmin(axis=1).astype(np.int64)
        nn_dist = dists.min(axis=1).astype(np.float64)

        # 样本宽度 against stack dims（schema-aware；不猜）。
        raw_actions = [np.asarray(s["action"], dtype=np.float32) for s in samples]
        short = [i for i, a in enumerate(raw_actions) if a.shape[0] < horizon]
        if short:
            raise ValueError(
                f"window(s) {short} have action chunks shorter than the "
                f"rollout horizon ({horizon}) — dataset window contract broken"
            )
        actions = np.stack([a[:horizon] for a in raw_actions])  # (B, K, A)
        if actions.shape[-1] != action_dim:
            raise ValueError(
                f"window action width {actions.shape[-1]} != stack action_dim "
                f"{action_dim} (robot schema mismatch?)"
            )
        proprio = [s["proprio"] for s in samples]
        for field, width in (
            ("joints_pos", num_joints), ("joints_vel", num_joints),
            ("base_pose", base_dim), ("com", 3),
        ):
            got = int(np.asarray(proprio[0][field]).reshape(-1).shape[0])
            if got != width:
                raise ValueError(
                    f"window proprio '{field}' width {got} != schema width "
                    f"{width} (robot_schema={meta['robot_schema']})"
                )

        with torch.no_grad():
            # anchor-frame proprio 編碼（g1: 43/43/7/3）→ replicate across K steps
            u = proprio_encoder(
                torch.as_tensor(np.stack([np.asarray(p["joints_pos"], dtype=np.float32) for p in proprio]), device=device),
                torch.as_tensor(np.stack([np.asarray(p["joints_vel"], dtype=np.float32) for p in proprio]), device=device),
                torch.as_tensor(np.stack([np.asarray(p["base_pose"], dtype=np.float32) for p in proprio]), device=device),
                torch.as_tensor(np.stack([np.asarray(p["com"], dtype=np.float32) for p in proprio]), device=device),
            )  # (B, d_u)
            u_rep = u.unsqueeze(1).expand(b, horizon, u.shape[-1])
            # (b) feasibility（tracker proxy — Stage C 訓練分佈一致；Risk R2）
            tracker = torch.as_tensor(
                np.stack([synthetic_tracker_state(s) for s in samples]).astype(np.float32),
                device=device,
            )  # (B, 64)
            feas = feasibility_head(tracker)  # (B, 3)
            feas_rep = feas.unsqueeze(1).expand(b, horizon, feas.shape[-1])
            # predictor rollout（§5.2 stop-gradient 遞迴；z0 複製初始化 context）
            pred = predictor.rollout(
                z,
                torch.as_tensor(actions, device=device),
                steps=horizon,
                proprio=u_rep,
                feas=feas_rep,
            )  # (B, M, K, P, d)
            y = pred[:, :, -1]  # 最終步（reached-state 估計）
            ens_var = ActionConditionedPredictor.ensemble_variance(y)  # (B, P, d)
            pred_z = y.mean(dim=1)  # head-mean (B, P, d)
            goal = torch.as_tensor(
                refs[nn_idx], device=device, dtype=z.dtype
            )  # 最近 bank reference（retrieval proxy）
            region_weights = torch.ones(
                (b, 1, num_patches), device=device, dtype=z.dtype
            )  # R=1 all-ones（无 GroundingHead → Prop 0 全域退化）
            energy = energy_fn(  # 位置呼叫序為硬性契約（INTERFACES §5.1）
                pred_z, goal, region_weights, ens_var, feas, None
            )  # (B,)

        acc["energy"].append(energy.detach().cpu().numpy().astype(np.float64))
        acc["feasibility"].append(feas.detach().cpu().numpy().astype(np.float64))
        acc["ensemble_var"].append(
            ens_var.detach().mean(dim=(1, 2)).cpu().numpy().astype(np.float64)
        )
        acc["nn_dist"].append(nn_dist)
        acc["nn_ref_idx"].append(nn_idx)
        n_done += b

    if n_done == 0:
        raise ValueError("collect_signals: no windows collected (empty iterable)")
    # 所有信号皆沿 window 轴 concatenate（feasibility 每 chunk 已是 (b, 3)）。
    return {name: np.concatenate(parts) for name, parts in acc.items()}


# ---------------------------------------------------------------------------
# 純邏輯：分佈摘要＋門檻提案（torch-free；proposal §8.11/§8.13）
# ---------------------------------------------------------------------------

_QUANTILES = {"p10": 0.10, "p50": 0.50, "p90": 0.90, "p95": 0.95, "p99": 0.99}


def _array_stats(arr: np.ndarray) -> dict:
    """Quantiles + mean/std/count for one 1-D float array.

    Args:
        arr: ``(n,)`` float array.

    Returns:
        Stats dict (JSON-safe floats; quantile keys p10/p50/p90/p95/p99).
    """
    arr = np.asarray(arr, dtype=np.float64).ravel()
    n = int(arr.size)
    if n == 0:
        return {"count": 0, "mean": None, "std": None,
                "quantiles": {k: None for k in _QUANTILES}}
    return {
        "count": n,
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "quantiles": {
            name: float(np.quantile(arr, q)) for name, q in _QUANTILES.items()
        },
    }


def _proposal(
    gate: str,
    candidates: dict | None,
    rationale: str,
    placeholder: float | None = None,
    n_windows: int | None = None,
) -> dict:
    """Build one honest ``proposed — pending review`` threshold entry.

    Args:
        gate: Config key this threshold would populate (e.g. ``planner.tau_e``).
        candidates: Quantile-named candidate values (None when the signal is
            unavailable).
        rationale: Why this band/quantile is proposed (with § citations).
        placeholder: Current 【目標】 placeholder for comparison.
        n_windows: Sample size behind the candidates.

    Returns:
        Proposal dict (never marked as locked/achieved).
    """
    return {
        "status": PROPOSED_STATUS,
        "gate": gate,
        "candidates": candidates,
        "current_placeholder": placeholder,
        "rationale": rationale,
        "n_windows": n_windows,
        "auto_locked": False,
    }


def summarize(signals: Mapping[str, np.ndarray]) -> dict:
    """Per-signal distributions + PROPOSED gate thresholds (no auto-lock).

    Computes count/mean/std and quantiles p10/p50/p90/p95/p99 for every
    signal (the ``(n, 3)`` feasibility array is summarized per §4.7 column
    name; the categorical ``nn_ref_idx`` gets count only). Threshold
    candidates follow the §8.13 discipline and the §4.8 gate predicate
    direction (escalate when ``e_fast > tau_e`` OR ``var_k > tau_v`` OR
    ``margin < tau_m``):

    - ``tau_e`` ← energy p90/p95 band (escalate roughly the worst 5–10%);
    - ``tau_v`` ← ensemble-variance p90/p95 band;
    - ``tau_m`` ← balance_margin **low-tail** p05/p10 (margin below τ_m
      escalates, so the candidate sits at the bad end);
    - ``tau_nn`` ← nn_dist p95 (§8.13 M1: τ_95 = real-to-real NN 95th
      percentile, ≥90% coverage discipline).

    Every entry carries ``status="proposed — pending review"``, a rationale
    string and ``auto_locked=False`` — locking is a separate human-reviewed
    step (proposal §8.11; the R6 pre-registration lock).

    Args:
        signals: Output of :func:`collect_signals` (or the mock path).

    Returns:
        Dict with ``signals`` (per-signal stats), ``proposed_thresholds``
        and the honesty flags.
    """
    stats: dict[str, Any] = {}
    for name, arr in signals.items():
        arr = np.asarray(arr)
        if arr.size == 0:
            stats[name] = {"count": 0, "note": "empty signal — no quantiles"}
            continue
        if name == "nn_ref_idx":
            stats[name] = {"count": int(arr.size), "note": "categorical reference indices — no quantiles"}
        elif arr.ndim == 1:
            stats[name] = _array_stats(arr)
        elif arr.ndim == 2 and arr.shape[1] == len(FEAS_NAMES):
            stats[name] = {
                col: _array_stats(arr[:, i])
                for i, col in enumerate(FEAS_NAMES)
            }
        else:
            stats[name] = _array_stats(arr.ravel())

    def q(signal: str, key: str) -> float | None:
        entry = stats.get(signal)
        if isinstance(entry, dict) and "quantiles" in entry:
            return entry["quantiles"].get(key)
        return None

    n_windows = None
    energy_entry = stats.get("energy")
    if isinstance(energy_entry, dict):
        n_windows = energy_entry.get("count")

    # balance_margin 低尾候選（p05/p10）不在固定 quantile 表——直接從 raw
    # 信号算（feasibility (n,3) 的第一欄＝§4.7 balance_margin）。
    margin_p05 = margin_p10 = None
    feas_raw = np.asarray(signals.get("feasibility", np.zeros((0,))))
    if feas_raw.ndim == 2 and feas_raw.shape[1] == len(FEAS_NAMES) and feas_raw.size:
        margin = feas_raw[:, 0].astype(np.float64)
        margin_p05 = float(np.quantile(margin, 0.05))
        margin_p10 = float(np.quantile(margin, 0.10))

    proposed = {
        "tau_e": _proposal(
            "planner.tau_e",
            {"p90": q("energy", "p90"), "p95": q("energy", "p95")},
            "Gate 升速門檻（INTERFACES §4.8 gate_predicate：e_fast > tau_e 触发）。"
            "候選帶＝held-out energy p90–p95（约 escalating 最差 5–10% 窗口）。"
            "当前 1.0 為【目標】占位（configs/base.yaml），未经校准。",
            GATE_PLACEHOLDERS["tau_e"], n_windows,
        ),
        "tau_v": _proposal(
            "planner.tau_v",
            {"p90": q("ensemble_var", "p90"), "p95": q("ensemble_var", "p95")},
            "N3 風險訊號門檻（var_k > tau_v 触发；§5.2 ensemble variance）。"
            "候選帶＝ensemble_var p90–p95。当前 0.5 為【目標】占位。",
            GATE_PLACEHOLDERS["tau_v"], n_windows,
        ),
        "tau_m": _proposal(
            "planner.tau_m",
            {"p05": margin_p05, "p10": margin_p10},
            "平衡邊際下限（margin < tau_m 触发；§4.8）。低尾候選 p05–p10："
            "只 escalating 最差 ~5–10% 邊際的窗口。注意：margin 来自 tracker "
            "proxy（Risk R2——真实欄位待 server SONIC 查證）。当前 0.1 為【目標】占位。",
            GATE_PLACEHOLDERS["tau_m"], n_windows,
        ),
        "tau_nn": _proposal(
            "eval.tau_nn (new — bank NN coverage)",
            {"p95": q("nn_dist", "p95")},
            "Bank NN 覆盖門檻，§8.13 M1 纪律（tau_95＝real-to-real NN 距離 95th "
            "percentile；≥90% 覆盖目标）。候選＝held-out nn_dist p95。",
            None, n_windows,
        ),
    }
    return {
        "signals": stats,
        "proposed_thresholds": proposed,
        "auto_locked": False,
        "proposed_status": PROPOSED_STATUS,
        "lock_note": (
            "Nothing in this report is locked. The R6 pre-registration lock "
            "is a separate human-reviewed step (proposal §8.11)."
        ),
    }


# ---------------------------------------------------------------------------
# 純邏輯（pass-2, P12.5/F4）：權重敏感度掃描＋窗口級 bootstrap 穩定性
# ---------------------------------------------------------------------------

#: bootstrap 報告的候選鍵（与 summarize 的 proposed 候選帶一致）。
_BOOTSTRAP_CANDIDATES = (
    "tau_e_p90", "tau_e_p95",
    "tau_v_p90", "tau_v_p95",
    "tau_m_p05", "tau_m_p10",
    "tau_nn_p95",
)


def _subsample_signals(signals: Mapping[str, np.ndarray], stride: int) -> dict:
    """Deterministically keep every ``stride``-th window of a signals dict.

    Args:
        signals: Output of :func:`collect_signals` (or the mock path).
        stride: Keep indices ``0, stride, 2·stride, …`` (``stride <= 1`` is
            a no-op copy).

    Returns:
        New dict with each array sliced along the window axis.
    """
    if int(stride) <= 1:
        return dict(signals)
    idx = slice(None, None, int(stride))
    return {name: np.asarray(arr)[idx] for name, arr in signals.items()}


def _feas_penalty_np_vec(feas: np.ndarray) -> np.ndarray:
    """Vectorised Φ hinge per window — numpy mirror of the §5.8 penalty.

    Uses the same shared constants as :func:`jaguar.modeling.modeling_energy
    ._feas_penalty_np` (``FEAS_MARGIN_FLOOR`` / ``FEAS_ERR_MAX``), so the
    sweep decomposition stays numerically consistent with the collected
    energy signal.

    Args:
        feas: ``(n, 3)`` array in the §4.7 layout
            ``[balance_margin, envelope_shortfall, tracking_error]``.

    Returns:
        ``(n,)`` non-negative penalty per window.
    """
    from jaguar.modeling.modeling_energy import FEAS_ERR_MAX, FEAS_MARGIN_FLOOR

    feas = np.asarray(feas, dtype=np.float64)
    margin, shortfall, err = feas[:, 0], feas[:, 1], feas[:, 2]
    return (
        np.maximum(0.0, FEAS_MARGIN_FLOOR - margin)
        + np.maximum(0.0, shortfall)
        + np.maximum(0.0, err - FEAS_ERR_MAX)
    )


def sweep_energy_weights(
    signals: Mapping[str, np.ndarray],
    base_weights: Mapping[str, Any],
    grid: Mapping[str, Any] | Sequence[float] | None = None,
    cfg: Any = None,
) -> dict:
    """Re-weight ONE collected pass over a (λ, μ, ν) grid — pass-2 (P12.5/F4).

    The energy signal decomposes linearly in the term weights (proposal
    §5.3, R=1 all-ones mask): ``E = region + λ·mean(ens_var) + μ·Φ(feas)``
    with the ``nu`` balance term **skipped** in Stage-C real mode
    (``balance=None`` — CoM is a zeros proxy). The region term and the
    model-side signals (``ensemble_var``, ``feasibility``) are independent
    of the energy weights, so a single collection pass at ``base_weights``
    suffices: ``region`` is recovered analytically as
    ``E_base − λ_base·ev − μ_base·Φ`` and each grid group is the exact
    linear re-combination (no re-rollout, no extra model forwards).

    Grid resolution: explicit ``grid`` argument > config key
    ``eval.calibration.sweep_weights`` > :data:`_SWEEP_GRID_DEFAULT`
    (``{0.5, 1.0, 2.0}`` per axis). A list/number/comma-string applies the
    same values to all three axes; a mapping overrides per axis.

    Per group the report carries the energy distribution stats
    (:func:`_array_stats`) plus discriminability indicators: ``p95/p50``
    ratio, ``std/mean``, tail mass above the **base-run** τ_e p90 candidate
    and above the 【目標】 placeholder ``tau_e``. Everything is
    ``proposed — pending review`` and ``auto_locked=False`` — the R6 lock
    stays a human step (proposal §8.11).

    Args:
        signals: Output of :func:`collect_signals` (or the mock path) —
            needs ``energy`` (n,), ``ensemble_var`` (n,) and ``feasibility``
            (n, 3).
        base_weights: Resolved weights the base pass ran at
            (``lam``/``mu``/``nu``/``dist`` — e.g. from
            :func:`resolve_energy_weights`).
        grid: Explicit grid spec (overrides ``cfg``).
        cfg: Config to read ``eval.calibration.sweep_weights`` from.

    Returns:
        JSON-safe ``weight_sensitivity`` section (grid, base weights, base
        τ_e p90 reference, per-group entries).

    Raises:
        ValueError: On missing/malformed signals or an unparsable grid.
    """
    energy = np.asarray(signals.get("energy", np.zeros(0)), dtype=np.float64).ravel()
    ens = np.asarray(signals.get("ensemble_var", np.zeros(0)), dtype=np.float64).ravel()
    feas = np.asarray(signals.get("feasibility", np.zeros((0, 3))), dtype=np.float64)
    n = int(energy.size)
    if n == 0:
        raise ValueError("sweep_energy_weights: signals['energy'] is empty")
    if ens.size != n:
        raise ValueError(
            f"sweep_energy_weights: ensemble_var size {ens.size} != energy size {n}"
        )
    if feas.ndim != 2 or feas.shape != (n, len(FEAS_NAMES)):
        raise ValueError(
            f"sweep_energy_weights: feasibility must be ({n}, {len(FEAS_NAMES)}), "
            f"got {feas.shape}"
        )

    resolved_grid = _resolve_sweep_grid(cfg=cfg, grid=grid)
    phi = _feas_penalty_np_vec(feas)
    lam_b = float(base_weights.get("lam", 1.0))
    mu_b = float(base_weights.get("mu", 1.0))
    # nu 項在 Stage-C real mode 被 skip（balance=None）——分解不受 nu 影響。
    region = energy - lam_b * ens - mu_b * phi
    base_tau_e_p90 = float(np.quantile(energy, 0.90))
    placeholder_tau_e = float(GATE_PLACEHOLDERS["tau_e"])

    groups: list = []
    for lam in resolved_grid["lam"]:
        for mu in resolved_grid["mu"]:
            for nu in resolved_grid["nu"]:
                weighted = region + lam * ens + mu * phi  # nu inert（見上）
                stats = _array_stats(weighted)
                qs = stats["quantiles"]
                p95_p50 = (
                    float(qs["p95"] / qs["p50"])
                    if qs["p95"] is not None and qs["p50"] not in (None, 0.0)
                    else None
                )
                std_mean = (
                    float(stats["std"] / stats["mean"])
                    if stats["mean"] not in (None, 0.0)
                    else None
                )
                groups.append({
                    "status": PROPOSED_STATUS,
                    "auto_locked": False,
                    "weights": {"lam": lam, "mu": mu, "nu": nu},
                    "is_base_weights": bool(
                        lam == lam_b and mu == mu_b
                        and nu == float(base_weights.get("nu", 1.0))
                    ),
                    "energy": stats,
                    "discriminability": {
                        "p95_p50_ratio": p95_p50,
                        "std_over_mean": std_mean,
                        "tail_mass_above_base_tau_e_p90": float(
                            np.mean(weighted > base_tau_e_p90)
                        ),
                        "tail_mass_above_placeholder_tau_e": float(
                            np.mean(weighted > placeholder_tau_e)
                        ),
                    },
                })

    return {
        "status": PROPOSED_STATUS,
        "auto_locked": False,
        "method": (
            "analytic linear re-weighting of ONE collection pass "
            "(E = region + λ·mean(ens_var) + μ·Φ(feas); region recovered as "
            "E_base − λ_base·ev − μ_base·Φ)"
        ),
        "grid": {axis: list(vals) for axis, vals in resolved_grid.items()},
        "base_weights": {
            "lam": lam_b,
            "mu": mu_b,
            "nu": float(base_weights.get("nu", 1.0)),
            "dist": str(base_weights.get("dist", "l1")),
        },
        "base_tau_e_p90_candidate": base_tau_e_p90,
        "placeholder_tau_e": placeholder_tau_e,
        "n_windows": n,
        "n_groups": len(groups),
        "groups": groups,
        "note_nu_inert": (
            "nu 軸在 Stage-C real mode 为 inert：balance=None（CoM 為 zeros "
            "placeholder，com_proxy）→ ν 項被 skip，仅 nu 不同的 group 数値 "
            "完全相同（构造上必然，非 bug）。"
        ),
        "lock_note": (
            "Nothing here is locked. The R6 pre-registration lock is a "
            "separate human-reviewed step (proposal §8.11)."
        ),
    }


def bootstrap_stability(
    signals: Mapping[str, np.ndarray], n_boot: int = 200, seed: int = 0
) -> dict:
    """Window-level bootstrap of the proposed candidates — pass-2 (P12.5/F4).

    Resamples **windows** with replacement (seeded via
    :func:`_rng_seed`, so a fixed ``seed`` reproduces the section exactly)
    and recomputes the proposed candidate quantiles per resample. The
    across-resample spread (mean/std/quantiles of each candidate) is a
    window-level approximation of the §8.11 ≥3-seeds stability protocol —
    it quantifies sampling noise of the candidates on the *current*
    window set, not checkpoint/seed variance of the full pipeline.

    Args:
        signals: Output of :func:`collect_signals` (or the mock path).
        n_boot: Number of bootstrap resamples (>= 2).
        seed: Base seed (bootstrap RNG is domain-separated from window
            selection / mock RNG).

    Returns:
        JSON-safe ``bootstrap_stability`` section; candidates with missing
        inputs degrade to ``count=0`` entries. ``auto_locked=False``.

    Raises:
        ValueError: On ``n_boot < 2`` or fewer than 2 windows.
    """
    n_boot = int(n_boot)
    if n_boot < 2:
        raise ValueError(f"n_boot must be >= 2, got {n_boot}")
    energy = np.asarray(signals.get("energy", np.zeros(0)), dtype=np.float64).ravel()
    n = int(energy.size)
    if n < 2:
        raise ValueError(
            f"bootstrap_stability needs >= 2 windows to resample, got {n}"
        )
    ens = (
        np.asarray(signals["ensemble_var"], dtype=np.float64).ravel()
        if "ensemble_var" in signals and np.asarray(signals["ensemble_var"]).size == n
        else None
    )
    feas = (
        np.asarray(signals["feasibility"], dtype=np.float64)
        if "feasibility" in signals
        and np.asarray(signals["feasibility"]).ndim == 2
        and np.asarray(signals["feasibility"]).shape == (n, len(FEAS_NAMES))
        else None
    )
    nn = (
        np.asarray(signals["nn_dist"], dtype=np.float64).ravel()
        if "nn_dist" in signals and np.asarray(signals["nn_dist"]).size == n
        else None
    )

    rng = np.random.default_rng(_rng_seed("calibration-bootstrap", int(seed)))
    draws: list[dict] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        e = energy[idx]
        draws.append({
            "tau_e_p90": float(np.quantile(e, 0.90)),
            "tau_e_p95": float(np.quantile(e, 0.95)),
            "tau_v_p90": float(np.quantile(ens[idx], 0.90)) if ens is not None else None,
            "tau_v_p95": float(np.quantile(ens[idx], 0.95)) if ens is not None else None,
            "tau_m_p05": float(np.quantile(feas[idx, 0], 0.05)) if feas is not None else None,
            "tau_m_p10": float(np.quantile(feas[idx, 0], 0.10)) if feas is not None else None,
            "tau_nn_p95": float(np.quantile(nn[idx], 0.95)) if nn is not None else None,
        })

    candidates = {
        name: _array_stats(
            np.array([d[name] for d in draws if d[name] is not None], dtype=np.float64)
        )
        for name in _BOOTSTRAP_CANDIDATES
    }
    return {
        "status": PROPOSED_STATUS,
        "auto_locked": False,
        "method": (
            "window-level bootstrap (resample windows with replacement, "
            "recompute candidate quantiles per resample) — a window-level "
            "approximation of the §8.11 >=3-seeds stability protocol; it "
            "does NOT replace multi-seed / multi-checkpoint reruns"
        ),
        "n_boot": n_boot,
        "seed": int(seed),
        "n_windows": n,
        "candidates": candidates,
        "lock_note": (
            "Nothing here is locked. The R6 pre-registration lock is a "
            "separate human-reviewed step (proposal §8.11)."
        ),
    }


# ---------------------------------------------------------------------------
# 純邏輯（mock）＋ torch-gated（real）：orchestration
# ---------------------------------------------------------------------------


def _build_mock_signals(
    n: int, refs: np.ndarray, cfg: Any, seed: int
) -> dict[str, np.ndarray]:
    """Deterministic MOCK signals from random latents — no torch, no models.

    Exercises the same report structure as the real path on synthetic
    content: fake rollouts (frame latent + noise) scored with the torch-free
    numpy energy mirror (:func:`jaguar.modeling.modeling_energy.spatial_energy_np`),
    random feasibility reports and ensemble variances, and real NN distances
    against the (synthetic or loaded) bank.

    Energy weights go through :func:`resolve_energy_weights` (no bundle in
    mock mode), so ``eval.calibration.energy_weights_override`` also works
    on the mock path. Pass-2 (P12.5/F4): the reported ``ensemble_var``
    signal is the **same** per-window mean that the energy λ-term consumes
    (mirror of the real-path contract), which keeps the
    :func:`sweep_energy_weights` linear decomposition exact on mock data.

    Args:
        n: Number of fake windows.
        refs: ``(m, P, d)`` float32 bank references.
        cfg: Config for ``models.energy.*`` weights (＋override key).
        seed: RNG seed (deterministic).

    Returns:
        Signals dict with the same keys as :func:`collect_signals`.
    """
    from jaguar.eval.svp_metrics import pairwise_latent_distances
    from jaguar.modeling.modeling_energy import spatial_energy_np

    rng = np.random.default_rng(_rng_seed("calibration-mock", seed))
    m, p, d = refs.shape
    z = rng.normal(size=(n, p, d)).astype(np.float32)
    dists = pairwise_latent_distances(z.astype(np.float64), refs.astype(np.float64))
    nn_idx = dists.argmin(axis=1)
    nn_dist = dists.min(axis=1)

    energy_weights, _sources = resolve_energy_weights(cfg)
    lam = energy_weights["lam"]
    mu = energy_weights["mu"]
    nu = energy_weights["nu"]
    dist = energy_weights["dist"]
    ones = np.ones((1, p), dtype=np.float64)

    energies = np.empty(n, dtype=np.float64)
    ens = np.empty(n, dtype=np.float64)
    feas = rng.uniform(0.0, 1.0, size=(n, len(FEAS_NAMES))).astype(np.float64)
    for i in range(n):
        pred = z[i] + rng.normal(scale=0.05, size=(p, d)).astype(np.float32)
        ev = rng.uniform(0.0, 0.01, size=(p, d))
        ens[i] = float(ev.mean())  # 与 energy λ 項consumed 的量一致（pass-2）
        energies[i] = spatial_energy_np(
            pred.astype(np.float64), refs[nn_idx[i]].astype(np.float64),
            ones, lam=lam, mu=mu, nu=nu,
            ensemble_var=ev, feasibility=feas[i], balance=None, dist=dist,
        )
    return {
        "energy": energies,
        "feasibility": feas,
        "ensemble_var": ens,
        "nn_dist": nn_dist,
        "nn_ref_idx": nn_idx.astype(np.int64),
    }


def _build_encoder(cfg: Any) -> Any:
    """Construct the frozen V-JEPA encoder from cfg (lazy torch import).

    Args:
        cfg: Config (``representation.*`` namespace).

    Returns:
        A :class:`~jaguar.representation.VJEPAEncoder` instance.
    """
    from jaguar.representation import VJEPAEncoder

    return VJEPAEncoder(
        weights_path=_cfg_get(cfg, "representation.weights_path", None),
        variant=str(_cfg_get(cfg, "representation.encoder_variant", "vitl")),
        resolution=int(_cfg_get(cfg, "representation.resolution", 384)),
        views=int(_cfg_get(cfg, "representation.views", 1)),
        mock=False,
        seed=int(_cfg_get(cfg, "representation.seed", 0)),
    )


def _select_windows(
    dataset: Any, bank: Any, max_windows: int, seed: int
) -> tuple[list, bool]:
    """Deterministically select held-out window indices.

    Held-out preference: trajectories absent from the bank's reference set
    (the bank was built from real episodes; excluding them keeps the
    calibration windows off the reference-construction data). Falls back to
    all trajectories with an honest ``held_out=False`` flag when no
    disjoint trajectory exists.

    Args:
        dataset: :class:`~jaguar.data.locoman_dataset.LocoManDataset`
            (real mode; ``trajectory_index_groups`` is decode-free).
        bank: ReferenceBank (its ``trajectory_id`` set defines overlap).
        max_windows: Cap on selected windows.
        seed: Shuffle seed (deterministic selection).

    Returns:
        ``(indices, held_out)`` — shuffled index list (≤ max_windows) and
        whether the selection is trajectory-disjoint from the bank.
    """
    rng = np.random.default_rng(_rng_seed("calibration-windows", seed))
    bank_trajs = {r.trajectory_id for r in bank.records}
    groups_fn = getattr(dataset, "trajectory_index_groups", None)
    if callable(groups_fn):
        groups = {str(k): list(v) for k, v in groups_fn().items()}
    else:  # duck-typed fallback（小型合成集合；真实模式有 decode-free 路徑）
        from jaguar.training.stage_c_j1 import group_samples_by_trajectory

        groups = group_samples_by_trajectory(dataset)
    held = [
        i for traj, idxs in groups.items() if traj not in bank_trajs for i in idxs
    ]
    held_out = bool(held)
    pool = np.asarray(held if held_out else [i for idxs in groups.values() for i in idxs])
    if pool.size == 0:
        return [], held_out
    rng.shuffle(pool)
    return [int(i) for i in pool[: int(max_windows)]], held_out


def run_calibration(
    cfg: Any,
    ckpt_path: str | Path | None,
    bank_dir: str | Path | None,
    encoder: Any,
    max_windows: int,
    seed: int = 0,
    mock: bool | None = None,
    # -- pass-2 (P12.5/F4) additive options; defaults preserve R7 behaviour --
    window_stride: int = 1,
    sweep_weights: bool = False,
    n_boot: int = 0,
) -> dict:
    """Orchestrate the threshold-calibration pilot; return a JSON-safe report.

    Real path (torch required): load the Stage-S bank, rebuild the J1 stack
    from the Stage-C bundle (:func:`load_j1_stack`), select held-out windows
    from the real LocoMan dataset (``data.root``; trajectory-disjoint from
    the bank when possible), collect the four gate signals in chunks
    (:func:`collect_signals`) and summarize with proposed thresholds
    (:func:`summarize`).

    Mock path (torch-free): when ``mock`` is None it is inferred from
    ``data.synthetic``/``representation.mock``; the bank is loaded when
    ``bank_dir`` exists (real dims) and otherwise synthesized small;
    signals come from :func:`_build_mock_signals` (random-latent fakes —
    no models). Everything is labeled :data:`MOCK_LABEL`.

    Pass-2 (P12.5/F4) options — all additive, defaults keep the R7 report
    shape intact:

    - ``window_stride``: deterministic subsampling — keep every N-th
      selected window (real path: strided index list; mock path: strided
      signals). ``1`` = no subsampling.
    - ``sweep_weights``: add the ``weight_sensitivity`` section —
      :func:`sweep_energy_weights` over the (λ, μ, ν) grid resolved from
      ``eval.calibration.sweep_weights`` (default ``{0.5, 1.0, 2.0}³``) on
      the SAME collected windows.
    - ``n_boot``: window-level bootstrap resamples (``0`` = off; ``>= 2``
      adds the ``bootstrap_stability`` section via :func:`bootstrap_stability`
      with the run ``seed`` controlling the resample RNG — the §8.11 ≥3-seeds
      protocol's window-level approximation).

    Args:
        cfg: Merged config (``models.energy.*``, ``representation.*``,
            ``data.*``, ``eval.calibration_chunk_size``, and the pass-2 keys
            ``eval.calibration.energy_weights_override`` /
            ``eval.calibration.sweep_weights``).
        ckpt_path: Stage-C bundle path (real path; ignored in mock).
        bank_dir: ReferenceBank directory (``ReferenceBank.load``).
        encoder: Frozen V-JEPA encoder (real path; None → built from cfg
            ``representation.*``). Ignored in mock.
        max_windows: Cap on calibration windows (>= 1).
        seed: Deterministic seed (window selection + mock RNG + bootstrap).
        mock: Force mock mode; None → infer from cfg flags.
        window_stride: Keep every N-th window (>= 1; 1 = all).
        sweep_weights: Add the weight-sensitivity sweep section.
        n_boot: Bootstrap resample count (0 = off; 1 raises; >= 2 = on).

    Returns:
        JSON-safe report dict: honesty flags, dims, per-signal stats,
        proposed thresholds (``proposed — pending review``), the current
        【目標】 placeholders for comparison, review checklist and notes —
        plus, when enabled, ``weight_sensitivity`` / ``bootstrap_stability``
        sections and the resolved ``energy_weights`` (+ sources).

    Raises:
        ValueError: On ``max_windows < 1``, ``window_stride < 1``,
            ``n_boot == 1``, a missing ``data.root`` (real path), or an
            empty window selection.
        ImportError: If torch is unavailable on the real path.
    """
    t0 = time.time()
    set_seed(int(seed))
    if int(max_windows) < 1:
        raise ValueError(f"max_windows must be >= 1, got {max_windows}")
    if int(window_stride) < 1:
        raise ValueError(f"window_stride must be >= 1, got {window_stride}")
    if int(n_boot) == 1:
        raise ValueError("n_boot must be 0 (off) or >= 2 — a single resample carries no stability information")
    if mock is None:
        mock = bool(_cfg_get(cfg, "data.synthetic", False)) or bool(
            _cfg_get(cfg, "representation.mock", False)
        )
    mock = bool(mock)

    # -- bank（mock：可載入真实 bank 取 dims；否則合成小 bank——標 MOCK）----
    from jaguar.data.reference_bank import ReferenceBank

    bank = None
    if bank_dir is not None and Path(bank_dir).exists():
        bank = ReferenceBank.load(bank_dir)
    if mock:
        if bank is None or len(bank) == 0:
            from jaguar.data.reference_bank import ReferenceRecord

            rng = np.random.default_rng(_rng_seed("calibration-mock-bank", seed))
            p, d, m = 16, 32, 24
            recs = [
                ReferenceRecord(
                    trajectory_id=f"mock_traj_{i:03d}",
                    task_id="mock_task",
                    scene_id="mock_scene",
                    subtask_index=0,
                    subtask_text=f"mock subtask {i}",
                    start=0,
                    end=1,
                    z_context=np.zeros((p, d), dtype=np.float32),
                    z_boundary=rng.normal(size=(p, d)).astype(np.float32),
                )
                for i in range(m)
            ]
            bank = ReferenceBank(recs)
        refs = np.stack([np.asarray(r.z_boundary, dtype=np.float32) for r in bank.records])
        signals = _build_mock_signals(int(max_windows), refs, cfg, int(seed))
        # pass-2：确定性窗口子抽樣（mock 路徑對 signals 視窗軸 stride）。
        signals = _subsample_signals(signals, int(window_stride))
        dims = {"P": int(refs.shape[1]), "d": int(refs.shape[2])}
        n_windows = int(np.asarray(signals["energy"]).shape[0])
        held_out = None
        stack_meta = None
        bundle_energy_weights = None  # mock 無 bundle snapshot
        encoder_mock = True  # mock 路径无真实 encoder——一律标 MOCK
    else:
        if ckpt_path is None:
            raise ValueError("run_calibration: ckpt_path is required on the real path")
        if bank is None:
            raise ValueError(
                f"run_calibration: reference bank not found at {bank_dir!r} "
                "(expected a ReferenceBank.save directory)"
            )
        root = _cfg_get(cfg, "data.root", None)
        if root is None:
            raise ValueError(
                "run_calibration: data.root is required on the real path "
                "(LocoMan dataset root)"
            )
        from jaguar.data.locoman_dataset import LocoManDataset

        stack = load_j1_stack(ckpt_path, cfg)
        if encoder is None:
            encoder = _build_encoder(cfg)
        # 誠實紀律（§0.5）：official weights 載入失敗時 VJEPAEncoder 會降級
        # MockVJEPA——real run 也必須標 MOCK（encoder_mock 欄位＋label）。
        encoder_mock = bool(getattr(encoder, "is_mock", False))
        dataset = LocoManDataset(
            root=root,
            synthetic=False,
            locoman_binary_hand=bool(_cfg_get(cfg, "data.locoman_binary_hand", False)),
            image_height=int(_cfg_get(cfg, "data.image_h", 376)),
            image_width=int(_cfg_get(cfg, "data.image_w", 672)),
        )
        indices, held_out = _select_windows(dataset, bank, int(max_windows), int(seed))
        if not indices:
            raise ValueError("run_calibration: no candidate windows in the dataset")
        # pass-2：确定性窗口子抽樣——每 window_stride 個保留一個（seeded
        # selection 之後 stride，可重現）。
        if int(window_stride) > 1:
            indices = indices[:: int(window_stride)]
            if not indices:
                raise ValueError(
                    "run_calibration: window_stride left no windows — lower "
                    "the stride or raise --max-windows"
                )
        signals = collect_signals(
            stack,
            encoder,
            (dataset[i] for i in indices),  # lazy streaming（不全量 materialize）
            bank,
            cfg,
        )
        dims = {
            "P": int(stack["meta"]["num_patches"]),
            "d": int(stack["meta"]["patch_dim"]),
            "action_dim": int(stack["meta"]["action_dim"]),
            "robot_schema": stack["meta"]["robot_schema"],
        }
        n_windows = len(indices)
        stack_meta = stack["meta"]["bundle_metadata"]
        bundle_energy_weights = stack["meta"].get("bundle_energy_weights")

    # pass-2（P12.5/F4）：resolved energy weights（显式 override > bundle
    # snapshot > config > default）——report 如實記錄權重来源層。
    energy_weights, energy_weight_sources = resolve_energy_weights(
        cfg, bundle_weights=bundle_energy_weights
    )
    summary = summarize(signals)
    report = {
        "report": "threshold_calibration_pilot",
        "plan": "P11.5/R7",
        "proposal_refs": ["§8.11 pre-registration discipline", "§8.13 M1 tau_95 coverage", "§4.8 gate predicate"],
        "mock": mock,
        "label": MOCK_LABEL if (mock or encoder_mock) else None,
        "status": (
            "[proposed — pending review] no threshold auto-locked; the R6 "
            "pre-registration lock is a separate human-reviewed step "
            "(proposal §8.11)"
        ),
        "auto_locked": False,
        "ckpt_path": None if mock else str(ckpt_path),
        "bank_path": None if bank_dir is None else str(bank_dir),
        "encoder_mock": bool(encoder_mock),
        "n_windows": n_windows,
        "n_bank_refs": int(len(bank)),
        "held_out_trajectories": held_out,
        "dims": dims,
        "stack_meta": stack_meta,
        "energy_weights": dict(energy_weights),
        "energy_weights_sources": dict(energy_weight_sources),
        "window_stride": int(window_stride),
        "current_placeholders": dict(GATE_PLACEHOLDERS),
        **summary,
        "notes": [
            "region_weights = all-ones (R=1): Stage C 未训 GroundingHead（§4.6 為 Stage D scope）—— term 1 退化為全域 per-patch 距離（Prop 0，§5.3）；region-aware 校準待 Stage D grounding。",
            "goal = 最近 bank z_boundary（§2 latent distance retrieval proxy）；energy 取最終 rollout step 的 head-mean 預測。",
            "balance 項 skip（None）：real-mode CoM 為 zeros placeholder（com_proxy）——nu 權重未进入这些信号。",
            "feasibility 来自 tracker-state proxy（stage_c synthetic_tracker_state 佈局；Risk R2——真实欄位待 server SONIC 查證），與 Stage C 訓練分佈一致。",
            "rollout 以 z0 複製初始化 context（predictor.rollout 契約，§5.2）；per-step proprio 以 anchor-frame 編碼 replicate 近似（單幀窗口無未來 proprio）。",
        ] if not mock else [
            MOCK_LABEL + " — random-latent fakes, no models; structure check only.",
        ],
        "human_review_checklist": [
            "確認 n_windows 覆盖足够多 trajectories/tasks（必要时提高 --max-windows 或分批跑）。",
            "对照 current_placeholders（【目標】 tau_e=1.0 / tau_v=0.5 / tau_m=0.1）审阅 proposed 候選帶，選定值並記錄理由。",
            "以 ≥3 seeds / 多个 checkpoint 重跑（§8.11 統計协议）確認分佈穩定后再鎖定。",
            "Risk R2：真实 tracker 欄位落地後重验 tau_m（目前 margin 来自 proxy）。",
            "R6 预注册鎖定為独立 human-reviewed 步骤（proposal §8.11）——本报告不写 config/README。",
        ],
        "seed": int(seed),
        "duration_s": round(time.time() - t0, 3),
    }
    # -- pass-2 (P12.5/F4)：敏感度掃描＋窗口級 bootstrap（全部 proposed，
    #    不自動鎖定——R6 lock 為獨立 human 步骤）---------------------------
    if sweep_weights:
        report["weight_sensitivity"] = sweep_energy_weights(
            signals, energy_weights, cfg=cfg
        )
    if int(n_boot) >= 2:
        report["bootstrap_stability"] = bootstrap_stability(
            signals, n_boot=int(n_boot), seed=int(seed)
        )
    if mock:
        _LOG.warning("calibration ran on MOCK data — %s", MOCK_LABEL)
    else:
        _LOG.info(
            "calibration done: %d window(s), bank refs=%d, report ready",
            n_windows, report["n_bank_refs"],
        )
    return report
