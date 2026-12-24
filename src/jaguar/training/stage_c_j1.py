"""Stage C — J1 action-conditioned post-training (proposal §7 Stage C; plan P6.4).

Trains the J1 stack on LocoMan teleoperation trajectories. The LocoMan action
space is *isomorphic* to the SONIC token interface (64 motion + 14 finger;
66 with the binary-hand switch), so the trajectories feed training directly
(§7 Stage C: 動作空間同構→資料直用). Scope per plan P6.4:

- :class:`~jaguar.modeling.modeling_predictor.ActionConditionedPredictor` — multi-step
  rollout loss (§5.2) + isotropic Gaussian constraint (LeWAM anti-collapse,
  §5.2) + balance-aware proprio-future heads (CoM trajectory, base velocity;
  §4.2). Training is teacher-forced from the true W=3 context window; the
  autoregressive stop-gradient recursion (``ŷ_{t+k+1}=P(sg(ŷ_{t+k}), a)``)
  lives in ``rollout()`` and is exercised by the planner at inference.
- :class:`~jaguar.modeling.modeling_flow_policy.FlowPolicyHead` — conditional flow
  matching on demonstration action chunks (§5.4(i)). The cond dict carries
  all five keys (INTERFACES §2/§4.3); ``goal`` is the chunk-end latent proxy
  during Stage C (the reference-goal flow arrives with Stage D RAG, §7.2).
- :class:`~jaguar.modeling.modeling_heads.FeasibilityHead` — the J0 uplink supervised
  from tracker internal state (§4.7, report layout
  ``[balance_margin, envelope_shortfall, tracking_error]``). Mock mode uses
  a deterministic synthetic tracker-state proxy; the real tracker fields are
  a server TODO (plan Risk R2 — SONIC inspection pending).

The frozen V-JEPA encoder supplies patch latents (mock fallback allowed);
the ProprioEncoder is trainable (§4.2: 凍結 encoder、只训 predictor/編解碼器).
The energy function is parameter-free (§5.3, ``lam/mu/nu`` are config) — its
weights are carried into the checkpoint metadata + report for the planner;
nothing about it is learned in Stage C. The TTA adapter is Stage E scope
(plan P6.7), not P6.4.

Training loop: :class:`jaguar.training.common.BaseTrainer` (owner H, plan
P6.1 — INTERFACES §4.13) provides AMP/grad-accum/clipping/LR-schedule/
checkpoint/metrics; this module supplies the Stage C data pipeline (frozen
latents → anchors → numpy batch assembly) and the loss assembly
(:meth:`StageCJ1Trainer.compute_losses`). ``BaseTrainer`` is imported
lazily inside functions (INTERFACES §0.3 torch discipline).

torch discipline (INTERFACES §0.3): this module imports **without torch** —
every torch use is a lazy import. The pure-logic helpers (step-weight
schemes, config resolution/overrides, anchor planning, synthetic tracker/
feasibility proxies, numpy batch assembly, batch stream) are torch-free and
locally testable (``tests/test_stage_c.py``).

Honesty: with synthetic/mock data every output carries
``MOCK_LABEL = "MOCK — pipeline check only, not research results"``; no
【目標】-style threshold is reported as achieved.

Known limitations (documented, not silent):
- Real (non-synthetic) LocoMan loading is supported since W4/R6 (verified G1
  schema, INTERFACES §7): proprio dims follow ``dataset.robot_schema``
  (g1 → 43 joints + 7-dim base_pose); derived/proxy fields are flagged,
  never presented as measured.
- ``training.ddp=true`` is not sharded for Stage C's anchor stream (each
  rank would see the same batches); a warning is logged. DDP integration
  belongs to BaseTrainer-level batch sharding.
- Latent caches cost ≈ ``n_frames × P × d × 4`` bytes (encode once, reuse
  across epochs); cap with ``data.max_samples`` / ``representation.resolution``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from jaguar.utils import get_logger, set_seed

__all__ = [
    "MOCK_LABEL",
    "SUBTASK_DIM",
    "PROPRIO_DIM",
    "ENV_DIM",
    "FEAS_DIM",
    "TRACKER_STATE_DIM",
    "CHUNK_H",
    "AnchorRecord",
    "StageCParams",
    "resolve_stage_c_params",
    "apply_overrides",
    "resolve_step_weights",
    "plan_anchors",
    "group_samples_by_trajectory",
    "strip_frame_images",
    "synthetic_tracker_state",
    "synthetic_feasibility_targets",
    "synthetic_env_summary",
    "subtask_embedding",
    "assemble_stage_c_batch",
    "StageCJ1Trainer",
    "stage_c_run",
]

#: 誠實紀律（INTERFACES §0.5）：mock/synthetic 產出一律標記。
MOCK_LABEL = "MOCK — pipeline check only, not research results"

# Canonical widths (INTERFACES §2). The Stage C data pipeline emits exactly
# these widths, so FlowPolicyHead's cond projections are pinned at
# construction and never rebuild mid-training (wave-1 integration note).
SUBTASK_DIM = 256
PROPRIO_DIM = 256
ENV_DIM = 64
FEAS_DIM = 3
TRACKER_STATE_DIM = 64  # §4.6 FeasibilityHead state_dim default
CHUNK_H = 16  # action chunk horizon (§4.1: 1.6 s @ ~10 token/s)

#: 合法的 ``losses.pred_weight_k`` 方案（stage_c.yaml 實作鍵）。
_WEIGHT_SCHEMES = ("geometric", "uniform", "equal")


# ---------------------------------------------------------------------------
# 純邏輯：step 權重方案（§5.2 multi-step rollout 加權）
# ---------------------------------------------------------------------------


def resolve_step_weights(k: int, scheme: str = "geometric", gamma: float = 0.9) -> np.ndarray:
    """Per-step rollout weights ``w_k`` for the multi-step loss (§5.2).

    ``losses.pred_weight_k`` (stage_c.yaml) selects the scheme:
    ``"geometric"`` decays far steps (``gamma ** arange(k)``, renormalized to
    mean 1 so the total loss scale matches the uniform scheme);
    ``"uniform"``/``"equal"`` are flat weights.

    Args:
        k: Number of rollout steps (>= 1).
        scheme: One of :data:`_WEIGHT_SCHEMES` (case-insensitive).
        gamma: Geometric decay factor in ``(0, 1]``
            (``losses.pred_weight_gamma``, extension key).

    Returns:
        ``(k,)`` float64 weights normalized to mean 1.

    Raises:
        ValueError: On ``k < 1``, an unknown scheme, or ``gamma`` out of range.
    """
    if k < 1:
        raise ValueError(f"resolve_step_weights: k must be >= 1, got {k}")
    scheme = str(scheme).strip().lower()
    if scheme in ("uniform", "equal"):
        weights = np.ones(int(k), dtype=np.float64)
    elif scheme == "geometric":
        if not (0.0 < float(gamma) <= 1.0):
            raise ValueError(f"resolve_step_weights: gamma must be in (0, 1], got {gamma}")
        weights = float(gamma) ** np.arange(int(k), dtype=np.float64)
        mean = float(weights.mean())
        if mean <= 0.0:  # pragma: no cover — gamma > 0 guarantees mean > 0
            raise ValueError("resolve_step_weights: degenerate geometric weights")
        weights = weights / mean  # 歸一化到 mean 1（與 uniform 尺度可比）
    else:
        raise ValueError(
            f"resolve_step_weights: unknown scheme {scheme!r} "
            f"(expected one of {_WEIGHT_SCHEMES})"
        )
    return weights


# ---------------------------------------------------------------------------
# 純邏輯：config 解析與 overrides
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StageCParams:
    """Resolved Stage C hyperparameters (defaults match INTERFACES §3).

    Covers the ``data.*`` / ``representation.*`` / ``models.*`` / ``losses.*``
    namespaces; the ``training.*`` namespace is owned by
    :func:`jaguar.training.common.read_training_config` (BaseTrainer).

    Attributes:
        mock: ``mock=True`` was requested for this run.
        synthetic: Effective data mode (mock OR ``data.synthetic``).
        root: LocoMan dataset root (real mode; R3 schema verified — R6/W4).
        locoman_binary_hand: LocoMan protocol switch → action width 66 (§4.1).
        max_samples: Optional dataset cap (extension key ``data.max_samples``).
        image_h: Sample image height (``data.image_h``, default 376).
        image_w: Sample image width (``data.image_w``, default 672).
        encoder_mock: Force the mock V-JEPA encoder.
        resolution: Encoder square resolution (``representation.resolution``).
        encoder_seed: Mock encoder RNG seed.
        encoder_variant: ``representation.encoder_variant`` (vitl default).
        encoder_views: ``representation.views`` (LocoMan main = 1, §8.1).
        weights_path: Official V-JEPA weights path (adapter point, Risk R1).
        pred_hidden: ``models.predictor.hidden``.
        pred_depth: ``models.predictor.depth``.
        pred_heads: ``models.predictor.heads``.
        pred_M: ``models.predictor.M`` (N3 ensemble size).
        context_window: ``models.predictor.context_window`` (W, default 3).
        horizon: ``models.predictor.horizon`` (K, default 8).
        pred_adaln: ``models.predictor.adaln``.
        pred_rope: ``models.predictor.use_rope``.
        flow_hidden: ``models.flow_policy.hidden``.
        flow_depth: ``models.flow_policy.depth``.
        flow_heads: ``models.flow_policy.heads``.
        beta_s: ``models.flow_policy.beta_s`` (π0/GR00T Beta time sampling).
        feas_state_dim: ``models.feasibility.state_dim`` (extension key).
        feas_hidden: ``models.feasibility.hidden`` (extension key).
        feas_out_dim: ``models.feasibility.out_dim`` (extension key).
        pred_weight_scheme: ``losses.pred_weight_k`` (stage_c.yaml).
        pred_weight_gamma: ``losses.pred_weight_gamma`` (extension key, 0.9).
        sigma_floor: ``losses.gaussian_sigma_floor`` (LeWAM constraint).
        proprio_future_weight: ``losses.proprio_future_weight`` (CoM/vel heads).
        energy_lam: ``models.energy.lam`` (config-only; carried to metadata).
        energy_mu: ``models.energy.mu``.
        energy_nu: ``models.energy.nu``.
        energy_dist: ``models.energy.dist``.
    """

    # -- mock / data -------------------------------------------------------
    mock: bool = False
    synthetic: bool = False
    root: str | None = None
    locoman_binary_hand: bool = False
    max_samples: int | None = None
    image_h: int = 376
    image_w: int = 672
    # -- representation ------------------------------------------------------
    encoder_mock: bool = False
    resolution: int = 384
    encoder_seed: int = 0
    encoder_variant: str = "vitl"
    encoder_views: int = 1
    weights_path: str | None = None
    # -- models.predictor（INTERFACES §3 defaults）--------------------------
    pred_hidden: int = 512
    pred_depth: int = 6
    pred_heads: int = 8
    pred_M: int = 4
    context_window: int = 3
    horizon: int = 8
    pred_adaln: bool = True
    pred_rope: bool = True
    # -- models.flow_policy ---------------------------------------------------
    flow_hidden: int = 512
    flow_depth: int = 6
    flow_heads: int = 8
    beta_s: float = 0.999
    # -- models.feasibility（extension keys；defaults = §4.6 ctor）----------
    feas_state_dim: int = TRACKER_STATE_DIM
    feas_hidden: int = 128
    feas_out_dim: int = FEAS_DIM
    # -- losses（stage_c.yaml 實作鍵）---------------------------------------
    pred_weight_scheme: str = "geometric"
    pred_weight_gamma: float = 0.9
    sigma_floor: float = -5.0
    proprio_future_weight: float = 0.5
    # -- models.energy（config-only；帶入 checkpoint metadata）--------------
    energy_lam: float = 1.0
    energy_mu: float = 1.0
    energy_nu: float = 1.0
    energy_dist: str = "l1"


def resolve_stage_c_params(cfg: Any, mock: bool = False) -> StageCParams:
    """Resolve Stage C hyperparameters from a merged config.

    Reads ``data.*`` / ``representation.*`` / ``models.*`` / ``losses.*`` via
    dotted ``cfg.get`` with INTERFACES §3 defaults. ``mock=True`` forces
    ``data.synthetic`` and ``representation.mock``. The ``training.*``
    namespace is validated separately by
    :func:`jaguar.training.common.read_training_config`.

    Args:
        cfg: Dot-accessible config (``jaguar.config.Config`` or equivalent).
        mock: Force synthetic data + mock encoder and MOCK labeling.

    Returns:
        Validated :class:`StageCParams`.

    Raises:
        ValueError: On out-of-range values.
    """
    params = StageCParams(
        mock=bool(mock),
        synthetic=bool(mock) or bool(cfg.get("data.synthetic", False)),
        root=cfg.get("data.root", None),
        locoman_binary_hand=bool(cfg.get("data.locoman_binary_hand", False)),
        max_samples=cfg.get("data.max_samples", None),
        image_h=int(cfg.get("data.image_h", 376)),
        image_w=int(cfg.get("data.image_w", 672)),
        encoder_mock=bool(mock) or bool(cfg.get("representation.mock", False)),
        resolution=int(cfg.get("representation.resolution", 384)),
        encoder_seed=int(cfg.get("representation.seed", 0)),
        encoder_variant=str(cfg.get("representation.encoder_variant", "vitl")),
        encoder_views=int(cfg.get("representation.views", 1)),
        weights_path=cfg.get("representation.weights_path", None),
        pred_hidden=int(cfg.get("models.predictor.hidden", 512)),
        pred_depth=int(cfg.get("models.predictor.depth", 6)),
        pred_heads=int(cfg.get("models.predictor.heads", 8)),
        pred_M=int(cfg.get("models.predictor.M", 4)),
        context_window=int(cfg.get("models.predictor.context_window", 3)),
        horizon=int(cfg.get("models.predictor.horizon", 8)),
        pred_adaln=bool(cfg.get("models.predictor.adaln", True)),
        pred_rope=bool(cfg.get("models.predictor.use_rope", True)),
        flow_hidden=int(cfg.get("models.flow_policy.hidden", 512)),
        flow_depth=int(cfg.get("models.flow_policy.depth", 6)),
        flow_heads=int(cfg.get("models.flow_policy.heads", 8)),
        beta_s=float(cfg.get("models.flow_policy.beta_s", 0.999)),
        feas_state_dim=int(cfg.get("models.feasibility.state_dim", TRACKER_STATE_DIM)),
        feas_hidden=int(cfg.get("models.feasibility.hidden", 128)),
        feas_out_dim=int(cfg.get("models.feasibility.out_dim", FEAS_DIM)),
        pred_weight_scheme=str(cfg.get("losses.pred_weight_k", "geometric")),
        pred_weight_gamma=float(cfg.get("losses.pred_weight_gamma", 0.9)),
        sigma_floor=float(cfg.get("losses.gaussian_sigma_floor", -5.0)),
        proprio_future_weight=float(cfg.get("losses.proprio_future_weight", 0.5)),
        energy_lam=float(cfg.get("models.energy.lam", 1.0)),
        energy_mu=float(cfg.get("models.energy.mu", 1.0)),
        energy_nu=float(cfg.get("models.energy.nu", 1.0)),
        energy_dist=str(cfg.get("models.energy.dist", "l1")),
    )
    _validate_params(params)
    return params


def _validate_params(p: StageCParams) -> None:
    """Range-check resolved Stage C params (training.* checked by common).

    Args:
        p: Params to validate.

    Raises:
        ValueError: On any out-of-range value.
    """
    checks = (
        (p.context_window >= 1, "models.predictor.context_window must be >= 1"),
        (p.horizon >= 1, "models.predictor.horizon must be >= 1"),
        (p.pred_M >= 1, "models.predictor.M must be >= 1"),
        (
            p.pred_hidden >= 1 and p.pred_depth >= 1 and p.pred_heads >= 1,
            "models.predictor hidden/depth/heads must be >= 1",
        ),
        (
            p.flow_hidden >= 1 and p.flow_depth >= 1 and p.flow_heads >= 1,
            "models.flow_policy hidden/depth/heads must be >= 1",
        ),
        (p.resolution >= 16, "representation.resolution must be >= 16 (patch 16)"),
        (p.image_h >= 16 and p.image_w >= 16, "data.image_h/image_w must be >= 16"),
        (
            p.proprio_future_weight >= 0.0,
            "losses.proprio_future_weight must be >= 0",
        ),
        (
            0.0 < p.pred_weight_gamma <= 1.0,
            "losses.pred_weight_gamma must be in (0, 1]",
        ),
        (
            str(p.pred_weight_scheme).strip().lower() in _WEIGHT_SCHEMES,
            f"losses.pred_weight_k must be one of {_WEIGHT_SCHEMES}",
        ),
        (
            p.feas_state_dim >= 1 and p.feas_hidden >= 1 and p.feas_out_dim >= 1,
            "models.feasibility state_dim/hidden/out_dim must be >= 1",
        ),
    )
    for ok, message in checks:
        if not ok:
            raise ValueError(message)


def apply_overrides(cfg: Any, overrides: Mapping[str, Any]) -> Any:
    """Deep-copy ``cfg`` and apply overrides via :mod:`jaguar.training.common`.

    Thin delegation to the shared helper (owner H) so Stage C honors the same
    override semantics as sibling stages: dotted keys (``"training.lr"``),
    bare training aliases (``epochs=2`` → ``training.epochs``) and existing
    top-level keys; unknown bare keys raise. The input config is never
    mutated. Lazy import keeps this module torch-/common-import-safe at
    module load (INTERFACES §0.3).

    Args:
        cfg: Source config (``Config`` or mapping).
        overrides: Mapping of override key → value.

    Returns:
        A new config with the overrides applied.
    """
    from jaguar.training.common import apply_overrides as _apply

    return _apply(cfg, dict(overrides or {}))


# ---------------------------------------------------------------------------
# 純邏輯：anchor 規劃（predictor 訓練錨點）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnchorRecord:
    """One training anchor: the context window ends at frame ``t``.

    Attributes:
        traj_id: Trajectory identifier (cache key).
        t: Anchor frame index; context = frames ``t-W+1 .. t``, futures =
            ``t+1 .. t+k``, actions from the chunk at window ``t``.
        k: Effective rollout horizon for this anchor
            (``min(horizon, T - W, chunk_len)``).
    """

    traj_id: str
    t: int
    k: int


def plan_anchors(
    traj_lengths: Mapping[str, int],
    context_window: int,
    horizon: int,
    chunk_len: int = CHUNK_H,
) -> dict[int, list[AnchorRecord]]:
    """Plan anchors and bucket them by effective horizon ``k``.

    A trajectory of ``T`` frames supports an anchor at ``t`` when the context
    fits (``t >= W-1``) and ``k`` future frames exist (``t + k <= T-1``),
    with ``k = min(horizon, T - W, chunk_len)`` (actions come from the chunk
    at window ``t``). Trajectories too short for ``W + 1`` frames contribute
    nothing. Batching requires a uniform ``k``, hence the buckets.

    Args:
        traj_lengths: Mapping ``traj_id -> T`` (insertion-ordered).
        context_window: Predictor context frames ``W``.
        horizon: Requested rollout horizon ``K``.
        chunk_len: Action chunk length ``H`` (default 16).

    Returns:
        Mapping ``k -> [AnchorRecord]`` (may be empty).
    """
    buckets: dict[int, list[AnchorRecord]] = {}
    w = int(context_window)
    for traj_id, length in traj_lengths.items():
        t_total = int(length)
        k = min(int(horizon), t_total - w, int(chunk_len))
        if k < 1:
            continue
        for t in range(w - 1, t_total - k):
            buckets.setdefault(k, []).append(AnchorRecord(traj_id=traj_id, t=t, k=k))
    return buckets


def group_samples_by_trajectory(dataset: Any) -> dict[str, list[int]]:
    """Group dataset indices by ``trajectory_id`` (first-appearance order).

    The dataset is duck-typed (``__len__`` / ``__getitem__``). Synthetic
    LocoMan samples are deterministic per index, so fetching twice (here for
    grouping, later for cache building) is consistent.

    Args:
        dataset: Dataset exposing ``len()`` and ``__getitem__(i) -> dict``
            with a ``trajectory_id`` field.

    Returns:
        Mapping ``trajectory_id -> [sample indices]`` (ascending).
    """
    # Fast path: LocoManDataset.trajectory_index_groups() is decode-free
    # (real-mode cum_offsets — 避免分組時全量影片解碼，R6 pilot)；
    # duck-typed fallback（小型 synthetic 集合）。
    fast = getattr(dataset, "trajectory_index_groups", None)
    if callable(fast):
        return {str(k): list(v) for k, v in fast().items()}
    out: dict[str, list[int]] = {}
    for i in range(len(dataset)):
        sample = dataset[i]
        out.setdefault(str(sample["trajectory_id"]), []).append(i)
    return out


def strip_frame_images(sample: Mapping[str, Any]) -> dict:
    """Copy of a dataset sample without the (large) image array.

    Args:
        sample: Dataset sample dict.

    Returns:
        Shallow copy with the ``"image"`` key removed (memory guard).
    """
    out = dict(sample)
    out.pop("image", None)
    return out


# ---------------------------------------------------------------------------
# 純邏輯：synthetic J0 tracker proxy（Risk R2 —— 真实欄位待 server SONIC 查證）
# ---------------------------------------------------------------------------


def synthetic_tracker_state(frame: Mapping[str, Any]) -> np.ndarray:
    """Deterministic MOCK tracker-state proxy, ``(64,)`` float32 (Risk R2).

    Layout (documented placeholder until server-side SONIC inspection — do
    NOT treat as the real tracker interface):

    - ``[0:3]``   CoM estimate
    - ``[3:9]``   base pose (6)
    - ``[9:38]``  joint positions (29, modified G1)
    - ``[38:64]`` zero padding

    Args:
        frame: Sample dict with a ``proprio`` sub-dict
            (``com`` / ``base_pose`` / ``joints_pos``).

    Returns:
        ``(64,)`` float32 state vector.
    """
    proprio = frame["proprio"]
    state = np.zeros(TRACKER_STATE_DIM, dtype=np.float32)
    state[0:3] = np.asarray(proprio["com"], dtype=np.float32).reshape(-1)[:3]
    state[3:9] = np.asarray(proprio["base_pose"], dtype=np.float32).reshape(-1)[:6]
    state[9:38] = np.asarray(proprio["joints_pos"], dtype=np.float32).reshape(-1)[:29]
    return state


def synthetic_feasibility_targets(frame: Mapping[str, Any]) -> np.ndarray:
    """MOCK feasibility report ``(3,)`` = ``[margin, shortfall, tracking_error]``.

    Deterministic proxies from the same frame (§4.7 report layout; Risk R2 —
    the real supervise fields are pending server-side SONIC inspection):

    - ``balance_margin``: ``1 - ||CoM_xy|| / 0.2``, clipped to ``[0, 1]``;
    - ``envelope_shortfall``: ``mean|joint vel| / 0.3``, clipped to ``[0, 1]``;
    - ``tracking_error``: ``mean|SONIC action tokens| / 2.0``, clipped to ``[0, 1]``.

    Args:
        frame: Sample dict with ``proprio`` (``com`` / ``joints_vel``) and
            ``action`` fields.

    Returns:
        ``(3,)`` float32 report.
    """
    proprio = frame["proprio"]
    com = np.asarray(proprio["com"], dtype=np.float64).reshape(-1)[:3]
    jvel = np.asarray(proprio["joints_vel"], dtype=np.float64).reshape(-1)
    action = np.asarray(frame["action"], dtype=np.float64).reshape(-1)
    margin = float(np.clip(1.0 - np.linalg.norm(com[:2]) / 0.2, 0.0, 1.0))
    shortfall = float(np.clip(np.mean(np.abs(jvel)) / 0.3, 0.0, 1.0))
    tracking = float(np.clip(np.mean(np.abs(action)) / 2.0, 0.0, 1.0))
    return np.array([margin, shortfall, tracking], dtype=np.float32)


def synthetic_env_summary(frame: Mapping[str, Any]) -> np.ndarray:
    """MOCK J0 envelope summary ``(64,)`` float32 for the flow cond dict.

    Coarse posture context (Risk R2 placeholder): ``[0]`` CoM height,
    ``[1]`` mean |joint velocity|, ``[2]`` base tilt norm, ``[3:9]`` base
    pose, zero padding to 64.

    Args:
        frame: Sample dict with a ``proprio`` sub-dict.

    Returns:
        ``(64,)`` float32 summary.
    """
    proprio = frame["proprio"]
    com = np.asarray(proprio["com"], dtype=np.float32).reshape(-1)[:3]
    jvel = np.asarray(proprio["joints_vel"], dtype=np.float32).reshape(-1)
    base = np.asarray(proprio["base_pose"], dtype=np.float32).reshape(-1)[:6]
    env = np.zeros(ENV_DIM, dtype=np.float32)
    env[0] = float(com[2])
    env[1] = float(np.mean(np.abs(jvel)))
    env[2] = float(np.linalg.norm(base[3:6]))
    env[3:9] = base
    return env


def subtask_embedding(text: str, dim: int = SUBTASK_DIM) -> np.ndarray:
    """Deterministic MOCK text embedding ``(dim,)``, unit L2 norm.

    Stage C has no VLM text encoder wired (that is Stage D LGD-1, §7.1), but
    the cond dict still needs ``subtask_emb`` (INTERFACES §2/§4.3). A stable
    sha256 seed makes the embedding reproducible per instruction string.
    MOCK — replace with the VLM text encoder on the server.

    Args:
        text: Instruction / sub-task text.
        dim: Embedding width (default 256 = ``S_DIM``).

    Returns:
        ``(dim,)`` float32 unit-norm vector.
    """
    digest = hashlib.sha256(str(text).encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=int(dim)).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0.0 else vec


# ---------------------------------------------------------------------------
# 純邏輯：numpy 批次組裝（torch 轉換由 trainer 負責，§4.11 慣例）
# ---------------------------------------------------------------------------


def assemble_stage_c_batch(
    records: Sequence[AnchorRecord],
    caches: Mapping[str, Mapping[str, Any]],
    context_window: int,
    chunk_len: int = CHUNK_H,
) -> dict[str, np.ndarray]:
    """Assemble one batch as float32 numpy arrays (torch conversion is the trainer's job).

    Per anchor at frame ``t`` with effective horizon ``k`` (window order:
    stream index == dataset window index, i.e. the chunk at window ``t``
    covers frames ``t .. t+chunk_len-1`` — real-data alignment verified
    against the release schema, R6/W4).
    Step-alignment convention: predictor step ``s`` (0-indexed) is conditioned
    on the state/action/feasibility at frame ``t+s`` and predicts the future
    at frame ``t+1+s`` (§5.2 recursion ``ŷ_{t+k+1}=P(sg(ŷ), a_{t+k})``).

    Returns:
        Dict with keys (B = batch size):

        - ``z_ctx`` (B, W, P, d): context window frames ``t-W+1 .. t``;
        - ``actions`` (B, k, A): anchor-chunk rows ``0 .. k-1`` — the action
          tokens of transitions ``t+s -> t+s+1`` (predictor actions);
        - ``targets_z`` (B, k, P, d): future latents ``t+1 .. t+k`` (§5.2 targets);
        - ``joints_pos`` / ``joints_vel`` / ``base_pose`` / ``com`` (B, k, ·):
          raw proprio at frames ``t .. t+k-1`` (ProprioEncoder inputs,
          transition-aligned with ``actions``);
        - ``com_targets`` (B, k, 3): CoM at frames ``t+1 .. t+k``
          (balance-aware head target at each predicted step, §5.2);
        - ``base_vel_targets`` (B, k, 3): finite-difference base velocity of
          transitions ``t+s -> t+s+1`` over frames ``t .. t+k`` (step-aligned);
        - ``tracker_states`` (B*k, 64): MOCK tracker proxy per frame
          (FeasibilityHead input);
        - ``feas_targets`` (B*k, 3): MOCK feasibility reports (§4.7 layout);
        - ``cond_z_t`` / ``cond_goal`` (B, P, d): flow cond latents — current
          frame and chunk-end goal proxy ``min(t+chunk_len, T-1)``;
        - ``cond_subtask`` (B, 256): MOCK sub-task embedding of the instruction;
        - ``cond_env`` (B, 64): MOCK envelope summary;
        - ``a1`` (B, chunk_len, A): demonstration chunk — the FM target (§5.4(i)).

    Raises:
        ValueError: On empty records, mixed effective horizons, missing
            trajectories, or out-of-range indices.
    """
    if not records:
        raise ValueError("assemble_stage_c_batch: empty record list")
    ks = {r.k for r in records}
    if len(ks) != 1:
        raise ValueError(f"batch records must share one effective horizon k, got {sorted(ks)}")
    k = int(next(iter(ks)))
    if k > int(chunk_len):
        raise ValueError(f"effective horizon k={k} exceeds chunk_len={chunk_len}")
    w = int(context_window)
    batch = len(records)

    z_ctx_l: list[np.ndarray] = []
    actions_l: list[np.ndarray] = []
    targets_l: list[np.ndarray] = []
    jp_l: list[np.ndarray] = []
    jv_l: list[np.ndarray] = []
    bp_l: list[np.ndarray] = []
    com_l: list[np.ndarray] = []
    com_t_l: list[np.ndarray] = []
    bvel_l: list[np.ndarray] = []
    trk_l: list[np.ndarray] = []
    fea_l: list[np.ndarray] = []
    cz_l: list[np.ndarray] = []
    cg_l: list[np.ndarray] = []
    cs_l: list[np.ndarray] = []
    ce_l: list[np.ndarray] = []
    a1_l: list[np.ndarray] = []

    for r in records:
        cache = caches.get(r.traj_id)
        if cache is None:
            raise ValueError(f"assemble_stage_c_batch: unknown trajectory {r.traj_id!r}")
        z = cache["z"]
        frames = cache["frames"]
        t_total = int(z.shape[0])
        t = int(r.t)
        if t < w - 1 or t + k > t_total - 1:
            raise ValueError(
                f"anchor (traj={r.traj_id}, t={t}, k={k}) out of range for T={t_total}"
            )
        # predictor 输入/目标（§5.2）：context、actions、future latents。
        # 錨點 chunk（window t 的 16 列）第 s 列 = frame t→t+1 的動作 token，
        # 故 actions[:, s] = chunk_t[s]（s = 0..k-1，transition-aligned）。
        chunk_t = np.asarray(frames[t]["action"], dtype=np.float32)  # (chunk_len, A)
        z_ctx_l.append(z[t - w + 1 : t + 1])
        actions_l.append(chunk_t[:k])
        targets_l.append(z[t + 1 : t + k + 1])
        # proprio（frames t .. t+k-1）：ProprioEncoder 输入
        prop = [frames[t + s]["proprio"] for s in range(k)]
        jp_l.append(np.stack([np.asarray(p["joints_pos"], dtype=np.float32) for p in prop]))
        jv_l.append(np.stack([np.asarray(p["joints_vel"], dtype=np.float32) for p in prop]))
        bp_l.append(np.stack([np.asarray(p["base_pose"], dtype=np.float32) for p in prop]))
        com_l.append(np.stack([np.asarray(p["com"], dtype=np.float32) for p in prop]))
        # CoM 未來目標（frames t+1 .. t+k，§5.2 平衡感知頭）
        com_t_l.append(
            np.stack(
                [
                    np.asarray(frames[t + s]["proprio"]["com"], dtype=np.float32)
                    for s in range(1, k + 1)
                ]
            )
        )
        # 基座速度 proxy：base position 有限差分（frames t .. t+k）
        base_pos = np.stack(
            [
                np.asarray(frames[t + s]["proprio"]["base_pose"], dtype=np.float32).reshape(-1)[:3]
                for s in range(k + 1)
            ]
        )
        bvel_l.append(np.diff(base_pos, axis=0))  # (k, 3)
        # J0 tracker proxy + feasibility 監督（frames t .. t+k-1，Risk R2）
        trk_l.append(np.stack([synthetic_tracker_state(frames[t + s]) for s in range(k)]))
        fea_l.append(np.stack([synthetic_feasibility_targets(frames[t + s]) for s in range(k)]))
        # flow policy cond dict（§2/§4.3 五鍵；goal = chunk-end proxy）
        cz_l.append(z[t])
        cg_l.append(z[min(t + int(chunk_len), t_total - 1)])
        cs_l.append(subtask_embedding(frames[t]["language"]))
        ce_l.append(synthetic_env_summary(frames[t]))
        a1_l.append(chunk_t)  # (chunk_len, A) — 完整 demonstration chunk（FM target）

    assembled = {
        "z_ctx": np.stack(z_ctx_l),
        "actions": np.stack(actions_l),
        "targets_z": np.stack(targets_l),
        "joints_pos": np.stack(jp_l),
        "joints_vel": np.stack(jv_l),
        "base_pose": np.stack(bp_l),
        "com": np.stack(com_l),
        "com_targets": np.stack(com_t_l),
        "base_vel_targets": np.stack(bvel_l),
        "tracker_states": np.stack(trk_l).reshape(batch * k, TRACKER_STATE_DIM),
        "feas_targets": np.stack(fea_l).reshape(batch * k, FEAS_DIM),
        "cond_z_t": np.stack(cz_l),
        "cond_goal": np.stack(cg_l),
        "cond_subtask": np.stack(cs_l),
        "cond_env": np.stack(ce_l),
        "a1": np.stack(a1_l),
    }
    return {name: np.asarray(arr, dtype=np.float32) for name, arr in assembled.items()}


# ---------------------------------------------------------------------------
# 純邏輯：epoch 批次流（每 epoch 重新洗牌；torch-free）
# ---------------------------------------------------------------------------


class _AnchorBatchStream:
    """Torch-free iterable of pre-assembled batches (reshuffled per epoch).

    :meth:`jaguar.training.common.BaseTrainer.fit` iterates its dataloader
    once per epoch; ``__iter__`` reshuffles each horizon bucket with a
    ``(seed, epoch)``-deterministic RNG before yielding assembled batches.
    ``__len__`` exposes the batch count so the LR-schedule horizon is exact.

    Args:
        anchors: Mapping ``k -> [AnchorRecord]`` from :func:`plan_anchors`.
        batch_size: Anchors per batch.
        assemble_fn: ``(records) -> batch dict`` callable (torch tensors in
            the training loop; numpy works too for torch-free tests).
        seed: Base RNG seed (``training.seed``).
    """

    def __init__(
        self,
        anchors: Mapping[int, Sequence[AnchorRecord]],
        batch_size: int,
        assemble_fn: Callable[[Sequence[AnchorRecord]], Any],
        seed: int = 0,
    ):
        self._keys = sorted(anchors)  # deterministic bucket order
        self._buckets = {k: list(anchors[k]) for k in self._keys}
        self._batch_size = int(batch_size)
        self._assemble = assemble_fn
        self._seed = int(seed)
        self._epoch = 0
        self._n_batches = sum(
            -(-len(v) // self._batch_size) for v in self._buckets.values()
        )

    def __len__(self) -> int:
        """Number of batches per epoch (exact, for the LR schedule)."""
        return self._n_batches

    def __iter__(self) -> Iterator[Any]:
        """Yield assembled batches for one epoch (reshuffled deterministically)."""
        epoch = self._epoch
        self._epoch += 1
        rng = np.random.default_rng([self._seed, epoch])
        for k in self._keys:
            recs = list(self._buckets[k])
            rng.shuffle(recs)
            for start in range(0, len(recs), self._batch_size):
                yield self._assemble(recs[start : start + self._batch_size])


# ---------------------------------------------------------------------------
# torch-gated：trainer（lazy torch import，INTERFACES §0.3）
# ---------------------------------------------------------------------------


def _require_torch():
    """Import torch lazily; raise a helpful ImportError when absent.

    Returns:
        The ``torch`` module.

    Raises:
        ImportError: If torch is not installed (local box — run the
            torch-free pure-logic tests instead; INTERFACES §0.3). Aligned
            with ``stage_b_run``'s torch-gate error type.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "stage_c_run requires torch (predictor/flow policy/feasibility "
            "head + training are torch-gated); install torch server-side — "
            "the local box runs the torch-free pure-logic tests only "
            "(INTERFACES §0.3)"
        ) from exc
    return torch


class StageCJ1Trainer:
    """Stage C orchestrator on top of :class:`jaguar.training.common.BaseTrainer`.

    ``build()`` (torch-gated) constructs the dataset, encodes frozen V-JEPA
    latents per LocoMan trajectory, plans anchors, builds the four trainable
    modules (predictor / flow policy / feasibility head / proprio encoder)
    wrapped in one container module, and reconciles the FlowPolicyHead cond
    projections with a discarded warm-up call (so the optimizer created by
    ``BaseTrainer.setup()`` references final parameters). ``train()`` lazily
    subclasses ``BaseTrainer`` (AMP/accum/clip/schedule/checkpoint/metrics
    come for free), fits over the anchor batch stream, and merges the §4.13
    summary (losses, checkpoint path, MetricsLogger path) with Stage C
    extras; a ``stage_c_report.json`` is written next to the checkpoints.

    Args:
        cfg: Config with overrides already applied (dotted access).
        params: Resolved :class:`StageCParams`.
    """

    def __init__(self, cfg: Any, params: StageCParams):
        """Store config + params; heavy construction happens in :meth:`build`."""
        self.cfg = cfg
        self.params = params
        self._torch = None
        self.device: Any = None
        self.dataset = None
        self.caches: dict[str, dict] = {}
        self.anchors: dict[int, list[AnchorRecord]] = {}
        self.models: dict[str, Any] = {}
        self.container = None
        self.encoder_mock = False
        self._best_total = float("inf")
        self._best_epoch = -1
        self._best_ckpt_path: str | None = None
        self._best_path: Any = None

    # -- construction -------------------------------------------------------

    @staticmethod
    def proprio_dims_for_schema(robot_schema: str) -> tuple[int, int]:
        """Proprio encoder widths per LocoMan robot schema (R6 integration).

        Args:
            robot_schema: ``"g1"`` (real LocoMan G1: 43 joints; base_pose =
                root_orientation(4) ⊕ projected_gravity(3)) or
                ``"canonical29"`` (synthetic canonical schema).

        Returns:
            ``(num_joints, base_dim)``. ``com_dim`` is always 3 — real mode
            carries a zeros placeholder (``com_proxy``, dataset summary()).
        """
        if robot_schema == "g1":
            return 43, 7
        return 29, 6

    def build(self) -> "StageCJ1Trainer":
        """Construct dataset, encoder, latent caches, anchors, models, container.

        Returns:
            ``self`` (fluent).

        Raises:
            ImportError: If torch is unavailable.
            ValueError: If no training anchors exist.
        """
        torch = _require_torch()
        self._torch = torch
        p = self.params
        set_seed(int(self.cfg.get("training.seed", 0) or 0))
        self.device = torch.device("cpu")  # BaseTrainer.setup() 之後会搬到 cuda

        # 資料集（synthetic=True 煙霧用；real=LeRobot 目錄已支援——data.root，R6/W4）
        from jaguar.data.locoman_dataset import LocoManDataset

        self.dataset = LocoManDataset(
            root=p.root,
            synthetic=p.synthetic,
            locoman_binary_hand=p.locoman_binary_hand,
            max_samples=p.max_samples,
            image_height=p.image_h,
            image_width=p.image_w,
        )
        traj_indices = group_samples_by_trajectory(self.dataset)

        # 凍結 encoder → 每條軌跡的 patch latent 流（chunked encode，no grad）
        from jaguar.representation import VJEPAEncoder

        encoder = VJEPAEncoder(
            weights_path=p.weights_path,
            variant=p.encoder_variant,
            resolution=p.resolution,
            views=p.encoder_views,
            mock=p.encoder_mock,
            seed=p.encoder_seed,
        )
        # Real data + ViT-L encode is too slow on CPU → GPU when available
        # (setup() 之後搬可訓練 container；這裡只搬凍結 encoder——R6 pilot)。
        if torch.cuda.is_available():
            encoder.to(torch.device("cuda"))
        patch_dim = int(encoder.patch_dim)
        num_patches = int(encoder.num_patches)
        self.encoder_mock = bool(getattr(encoder, "is_mock", False))
        lengths: dict[str, int] = {}
        for traj_id, idxs in traj_indices.items():
            samples = [self.dataset[i] for i in idxs]  # window order（ascending index）
            images = np.stack([s["image"] for s in samples])
            z = self._encode_images(encoder, images)  # (T, P, d) float32
            frames = [strip_frame_images(s) for s in samples]
            self.caches[traj_id] = {"traj_id": traj_id, "z": z, "frames": frames}
            lengths[traj_id] = len(frames)

        self.anchors = plan_anchors(lengths, p.context_window, p.horizon, CHUNK_H)
        n_anchors = sum(len(v) for v in self.anchors.values())
        if n_anchors == 0:
            raise ValueError(
                "no training anchors: trajectories too short for the context "
                "window + horizon (check data and models.predictor.*)"
            )

        action_dim = int(self.dataset.action_dim)
        self._build_models(patch_dim, num_patches, action_dim)
        self._warmup_cond_encoder(patch_dim, num_patches, action_dim)
        self._build_container()
        return self

    def _encode_images(self, encoder: Any, images: np.ndarray) -> np.ndarray:
        """Encode ``(T, 3, H, W)`` uint8 frames to ``(T, P, d)`` float32 latents.

        The LocoMan frame is 672×376; the encoder expects a square
        resolution — naive bilinear resize here (deviation documented in
        ``vjepa_encoder._load_official``; a real crop pipeline remains a
        TODO). The encoder is frozen and run under ``no_grad``.

        Args:
            encoder: Duck-typed encoder exposing ``.encode((B,3,H,W))``.
            images: Stacked frame batch.

        Returns:
            ``(T, P, d)`` float32 patch latents.
        """
        torch = self._torch
        fn = torch.nn.functional
        p = self.params
        outs: list[np.ndarray] = []
        chunk = 8  # memory guard（encode 批次）
        with torch.no_grad():
            for start in range(0, len(images), chunk):
                x = torch.as_tensor(images[start : start + chunk], dtype=torch.float32).div_(255.0)
                if x.shape[-2] != p.resolution or x.shape[-1] != p.resolution:
                    x = fn.interpolate(
                        x, size=(p.resolution, p.resolution), mode="bilinear", align_corners=False
                    )
                x = x.to(encoder.device)  # GPU encode when available（R6 pilot）
                outs.append(encoder.encode(x).float().cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    def _build_models(self, patch_dim: int, num_patches: int, action_dim: int) -> None:
        """Construct the trainable J1 stack (CPU; ``setup()`` moves it later).

        Args:
            patch_dim: V-JEPA patch width ``d``.
            num_patches: Patch count ``P``.
            action_dim: 78 (66 with binary hand).
        """
        p = self.params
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
            proprio_dim=PROPRIO_DIM,
            feas_dim=FEAS_DIM,
            hidden=p.pred_hidden,
            depth=p.pred_depth,
            heads=p.pred_heads,
            M=p.pred_M,
            context_window=p.context_window,
            horizon=p.horizon,
            use_rope=p.pred_rope,
            adaln=p.pred_adaln,
        ))
        # cond_dim 以實際管線寬度釘死（canonical ViT-L：384+384+256+256+64=1344），
        # 避免訓練中途重建 cond projections（wave-1 整合備註）。
        cond_total = 2 * patch_dim + SUBTASK_DIM + PROPRIO_DIM + ENV_DIM
        flow_policy = FlowPolicyHead(JaguarFlowPolicyConfig(
            action_dim=action_dim,
            chunk=CHUNK_H,
            cond_dim=cond_total,
            hidden=p.flow_hidden,
            depth=p.flow_depth,
            heads=p.flow_heads,
            beta_s=p.beta_s,
        ))
        feasibility_head = FeasibilityHead(JaguarFeasibilityHeadConfig(
            state_dim=p.feas_state_dim, hidden=p.feas_hidden, out_dim=p.feas_out_dim
        ))
        # ProprioEncoder 可訓練（§4.2 codec；凍結的只有視覺 encoder）。
        # Mode-aware dims（R6）：g1 real schema = 43 joints + base_pose 7-dim
        # （quat⊕gravity）；canonical29 synthetic = 29 + 6。com_dim 恆 3
        # （real 模式為 zeros placeholder——com_proxy，dataset summary()）。
        schema = str(getattr(self.dataset, "robot_schema", "canonical29"))
        num_joints, base_dim = self.proprio_dims_for_schema(schema)
        proprio_encoder = ProprioEncoder(JaguarProprioEncoderConfig(
            num_joints=num_joints, base_dim=base_dim, com_dim=3,
            hidden=256, out_dim=PROPRIO_DIM
        ))
        self.models = {
            "predictor": predictor,
            "flow_policy": flow_policy,
            "feasibility_head": feasibility_head,
            "proprio_encoder": proprio_encoder,
        }

    def _warmup_cond_encoder(self, patch_dim: int, num_patches: int, action_dim: int) -> None:
        """Reconcile FlowPolicyHead cond projections BEFORE optimizer creation.

        If the pipeline widths deviate from canonical (§2), the head rebuilds
        its cond projections on the first call (with a warning). One no-grad,
        discarded call here keeps :meth:`jaguar.training.common.BaseTrainer.setup`'s
        optimizer references valid. Canonical ViT-L widths (d=384) → no rebuild.

        Args:
            patch_dim: Patch width ``d``.
            num_patches: Patch count ``P``.
            action_dim: Action width.
        """
        torch = self._torch
        flow = self.models["flow_policy"]
        dummy_cond = {
            "z_t": torch.zeros(1, num_patches, patch_dim),
            "goal": torch.zeros(1, num_patches, patch_dim),
            "subtask_emb": torch.zeros(1, SUBTASK_DIM),
            "proprio": torch.zeros(1, PROPRIO_DIM),
            "env": torch.zeros(1, ENV_DIM),
        }
        with torch.no_grad():
            flow.fm_loss(torch.zeros(1, CHUNK_H, action_dim), dummy_cond)

    def _build_container(self) -> None:
        """Wrap the four modules in one ``nn.Module`` for BaseTrainer.

        ``BaseTrainer`` optimizes a single ``model``; the container's
        ``state_dict`` keys are prefixed per submodule (``predictor.*``,
        ``flow_policy.*``, ``feasibility_head.*``, ``proprio_encoder.*``).
        """
        from torch import nn

        container = nn.Module()
        for name, module in self.models.items():
            setattr(container, name, module)
        self.container = container

    # -- batch / loss ---------------------------------------------------------

    def _assemble_torch(self, records: Sequence[AnchorRecord]) -> dict[str, Any]:
        """Assemble one batch as torch tensors on the training device.

        Args:
            records: Anchor records sharing one effective horizon.

        Returns:
            Dict of tensors keyed ``z_ctx`` / ``actions`` / ``proprio`` /
            ``feas`` / ``targets_z`` / ``com_targets`` / ``base_vel_targets`` /
            ``tracker_states`` / ``feas_targets`` / ``cond`` / ``a1``.
        """
        torch = self._torch
        p = self.params
        nb = assemble_stage_c_batch(records, self.caches, p.context_window, CHUNK_H)

        def tt(x: np.ndarray):
            return torch.as_tensor(x, device=self.device, dtype=torch.float32)

        b, k = int(nb["actions"].shape[0]), int(nb["actions"].shape[1])
        # proprio 編碼带梯度（可訓練 codec，§4.2）
        u = self.models["proprio_encoder"](
            tt(nb["joints_pos"]).view(b * k, -1),
            tt(nb["joints_vel"]).view(b * k, -1),
            tt(nb["base_pose"]).view(b * k, -1),
            tt(nb["com"]).view(b * k, -1),
        ).view(b, k, PROPRIO_DIM)
        cond = {
            "z_t": tt(nb["cond_z_t"]),
            "goal": tt(nb["cond_goal"]),
            "subtask_emb": tt(nb["cond_subtask"]),
            "proprio": u[:, 0, :],
            "env": tt(nb["cond_env"]),
        }
        feas_flat = tt(nb["feas_targets"])  # (b*k, 3)
        return {
            "z_ctx": tt(nb["z_ctx"]),
            "actions": tt(nb["actions"]),
            "proprio": u,
            # predictor 的 feas 輸入用 ground-truth 報告 teacher-forcing（§5.2；
            # 推斷時才換成 FeasibilityHead 输出）
            "feas": feas_flat.view(b, k, FEAS_DIM),
            "targets_z": tt(nb["targets_z"]),
            "com_targets": tt(nb["com_targets"]),
            "base_vel_targets": tt(nb["base_vel_targets"]),
            "tracker_states": tt(nb["tracker_states"]),
            "feas_targets": feas_flat,
            "cond": cond,
            "a1": tt(nb["a1"]),
        }

    def compute_losses(self, tb: Mapping[str, Any]) -> dict[str, Any]:
        """The five Stage C loss terms plus the total.

        ``pred``: multi-step rollout loss (§5.2, teacher-forced from the true
        context window, geometric/uniform step weights);
        ``gauss``: isotropic Gaussian NLL (LeWAM anti-collapse, §5.2);
        ``proprio``: ``proprio_future_weight`` × (CoM MSE + base-vel MSE)
        (balance-aware heads, §4.2/§5.2);
        ``fm``: conditional flow matching on demonstration chunks (§5.4(i));
        ``feas``: feasibility-head MSE against the J0 report (§4.7).

        Args:
            tb: Torch batch from :meth:`_assemble_torch`.

        Returns:
            Dict of scalar tensors: ``pred`` / ``gauss`` / ``proprio`` /
            ``fm`` / ``feas`` / ``total``.
        """
        torch = self._torch
        fn = torch.nn.functional
        p = self.params
        from jaguar.modeling.modeling_predictor import (
            isotropic_gaussian_loss,
            multi_step_rollout_loss,
        )

        pred_out = self.models["predictor"](
            tb["z_ctx"], tb["actions"], tb["proprio"], tb["feas"]
        )
        k = int(tb["actions"].shape[1])
        weights = torch.as_tensor(
            resolve_step_weights(k, p.pred_weight_scheme, p.pred_weight_gamma),
            device=tb["actions"].device,
            dtype=tb["actions"].dtype,
        )
        l_pred = multi_step_rollout_loss(pred_out["pred_z"], tb["targets_z"], weights=weights)
        l_gauss = isotropic_gaussian_loss(
            pred_out["log_sigma"], pred_out["pred_z"], tb["targets_z"], sigma_floor=p.sigma_floor
        )
        l_com = fn.mse_loss(pred_out["com_traj"], tb["com_targets"])
        l_vel = fn.mse_loss(pred_out["base_vel"], tb["base_vel_targets"])
        l_prop = p.proprio_future_weight * (l_com + l_vel)
        l_fm = self.models["flow_policy"].fm_loss(tb["a1"], tb["cond"])
        l_feas = fn.mse_loss(
            self.models["feasibility_head"](tb["tracker_states"]), tb["feas_targets"]
        )
        total = l_pred + l_gauss + l_prop + l_fm + l_feas
        return {
            "pred": l_pred,
            "gauss": l_gauss,
            "proprio": l_prop,
            "fm": l_fm,
            "feas": l_feas,
            "total": total,
        }

    # -- training loop ---------------------------------------------------------

    def _make_base_trainer(self) -> Any:
        """Lazily subclass ``BaseTrainer`` with Stage C hooks (owner H, P6.1).

        The subclass adds per-term loss accumulation (epoch means in the
        history + MetricsLogger) and best-epoch checkpoint tracking
        (``best.pt`` next to ``last.pt``).

        Returns:
            A configured ``BaseTrainer`` instance (not yet ``setup()``-ed).
        """
        from jaguar.training.common import BaseTrainer, stage_output_dir

        orch = self

        class _StageCTrainer(BaseTrainer):
            """BaseTrainer subclass: Stage C loss terms + best-ckpt tracking."""

            def __init__(self, *args: Any, **kwargs: Any):
                super().__init__(*args, **kwargs)
                self._term_acc: dict[str, float] = {}
                self._term_n = 0

            def on_epoch_start(self, epoch: int) -> None:
                self._term_acc = {}
                self._term_n = 0

            def train_step(self, batch: Any):
                losses = orch.compute_losses(batch)
                terms = {key: float(val.detach()) for key, val in losses.items()}
                for key, val in terms.items():
                    self._term_acc[key] = self._term_acc.get(key, 0.0) + val
                self._term_n += 1
                metrics = {"loss": terms["total"]}
                for key in ("pred", "gauss", "proprio", "fm", "feas"):
                    if key in terms:
                        metrics[key] = terms[key]
                return losses["total"], metrics

            def on_epoch_end(self, epoch: int, metrics: dict):
                extra: dict[str, float] = {}
                if self._term_n > 0:
                    extra = {
                        f"{key}_mean": val / self._term_n
                        for key, val in self._term_acc.items()
                    }
                    self.log_metrics(self.global_step, epoch=epoch, **extra)
                train_loss = metrics.get("train_loss")
                if train_loss is not None and train_loss < orch._best_total:
                    orch._best_total = float(train_loss)
                    orch._best_epoch = epoch
                    orch._best_ckpt_path = self.save_ckpt(epoch, path=orch._best_path)
                return extra or None

        orch._best_path = stage_output_dir(self.cfg, "c") / "best.pt"
        return _StageCTrainer(self.cfg, model=self.container, stage="c")

    def train(self) -> dict:
        """Fit over the anchor stream via BaseTrainer; return the §4.13 summary.

        Saves ``last.pt`` (BaseTrainer schedule) and ``best.pt`` (best epoch
        train loss) under ``<output_dir>/stage_c``, writes
        ``stage_c_report.json`` there, and returns the merged summary. Keys
        follow the sibling-stage convention (``stage_b_run``): ``losses``,
        ``checkpoint_path``, ``metrics_path``, ``report_path``, ``label``,
        ``mock``, ``data_source``, ``duration_s`` — plus Stage C extras
        (``final_losses``, ``loss_history``, ``checkpoint_best_path``,
        ``n_anchors``, ``n_params``, ``energy_weights``).

        Returns:
            Summary dict (see above).

        Raises:
            ImportError: If torch is unavailable.
        """
        from jaguar.training.common import read_training_config, stage_output_dir, stage_report_path

        if self._torch is None:
            _require_torch()
        p = self.params
        cfg = self.cfg
        tc = read_training_config(cfg)
        logger = get_logger("jaguar.training.stage_c")
        out_dir = stage_output_dir(cfg, "c")
        out_dir.mkdir(parents=True, exist_ok=True)

        if bool(cfg.get("training.ddp", False)):
            logger.warning(
                "training.ddp=true — Stage C's anchor stream is NOT sharded "
                "across ranks yet (BaseTrainer-level batch sharding is the "
                "integration point); each rank would train on the same batches"
            )

        batch_size = tc.batch_size
        seed = int(cfg.get("training.seed", 0) or 0)
        stream = _AnchorBatchStream(self.anchors, batch_size, self._assemble_torch, seed=seed)
        n_anchors = sum(len(v) for v in self.anchors.values())
        logger.info(
            "Stage C: %d anchor(s), %d bucket(s), %d batch(es)/epoch; %s",
            n_anchors,
            len(self.anchors),
            len(stream),
            MOCK_LABEL if p.synthetic else "real-data mode (Risk R3: dataset decode pending)",
        )

        base = self._make_base_trainer()
        device = base.setup()  # device + DDP + AMP + optimizer（warmup 之后）
        self.device = device
        fit_summary = base.fit(stream)

        history = fit_summary.get("history", [])
        final_means = {
            key[: -len("_mean")]: val
            for key, val in (history[-1].items() if history else [])
            if key.endswith("_mean")
        }
        is_mock = bool(p.mock or self.encoder_mock or p.synthetic)
        report = {
            "stage": "c",
            "mock": is_mock,
            "synthetic": bool(p.synthetic),
            "encoder_mock": bool(self.encoder_mock),
            "label": MOCK_LABEL if is_mock else None,
            "data_source": (
                "synthetic (MOCK)" if p.synthetic
                else "real (LocoMan release — R3 schema verified R6/W4)"
            ),
            "n_anchors": n_anchors,
            "n_batches_per_epoch": len(stream),
            "losses": fit_summary.get("losses", []),
            "final_losses": {key: float(val) for key, val in final_means.items()},
            "loss_history": history,
            "global_step": fit_summary.get("global_step"),
            "checkpoint_path": fit_summary.get("checkpoint_path"),
            "checkpoint_best_path": self._best_ckpt_path,
            "metrics_path": fit_summary.get("metrics_path"),
            "n_params": {
                name: int(sum(q.numel() for q in m.parameters() if q.requires_grad))
                for name, m in self.models.items()
            },
            "energy_weights": {
                "lam": p.energy_lam,
                "mu": p.energy_mu,
                "nu": p.energy_nu,
                "dist": p.energy_dist,
            },
            "params": asdict(p),
            "device": str(device),
            "duration_s": fit_summary.get("duration_s"),
        }
        report_path = stage_report_path(cfg, "c", "stage_c_report.json")
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
        report["report_path"] = str(report_path)

        if is_mock:
            logger.warning("stage C ran on MOCK data — %s", MOCK_LABEL)
        logger.info(
            "stage c done: %d epoch(s), %d step(s), ckpt=%s, best=%s",
            len(history),
            report["global_step"],
            report["checkpoint_path"],
            report["checkpoint_best_path"],
        )
        return report


# ---------------------------------------------------------------------------
# 入口（INTERFACES §4.13 訓練契約）
# ---------------------------------------------------------------------------


def stage_c_run(cfg: Any, mock: bool = False, **overrides: Any) -> dict:
    """Stage C entry point (INTERFACES §4.13; plan P6.4).

    Trains the J1 stack on LocoMan trajectories: the action-conditioned
    predictor (multi-step rollout + isotropic Gaussian + balance-aware
    proprio-future heads), the flow policy (conditional flow matching on
    demonstration chunks) and the J0 feasibility head (tracker-state
    supervise). The LocoMan action space is isomorphic to the SONIC token
    interface, so the data feeds training directly (§7 Stage C).

    Args:
        cfg: Merged config (``data.*`` / ``representation.*`` / ``models.*`` /
            ``losses.*`` / ``training.*`` — see configs/stage_c.yaml).
        mock: Force synthetic data + mock encoder and label outputs MOCK.
        **overrides: Config overrides applied on a deep copy (dotted keys
            like ``"training.lr"``, bare training aliases like ``epochs=2``,
            or existing top-level keys — same semantics as
            :func:`jaguar.training.common.apply_overrides`).

    Returns:
        Summary dict: per-epoch losses, checkpoint paths, MetricsLogger path,
        report path, anchor/batch counts, parameter counts (INTERFACES §4.13).

    Raises:
        ImportError: If torch is unavailable (local box — run the
            torch-free pure-logic tests instead; INTERFACES §0.3).
        ValueError: On invalid config or when no training anchors exist.
        NotImplementedError: Real (non-synthetic) data decode — Risk R3.
    """
    from jaguar.training.common import read_training_config

    cfg = apply_overrides(cfg, overrides)
    read_training_config(cfg)  # fail fast：training.* 驗證（torch-free）
    params = resolve_stage_c_params(cfg, mock=mock)
    _require_torch()  # fail fast before any side effects
    set_seed(int(cfg.get("training.seed", 0) or 0))
    trainer = StageCJ1Trainer(cfg, params)
    trainer.build()
    return trainer.train()