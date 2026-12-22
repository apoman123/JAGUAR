"""Stage B — latent action pretraining from human video (proposal §7 Stage B).

「無標註影片上学『latent actions』（inverse dynamics in JEPA space）：從
egocentric 人類影片學全身動作表徵，對齊 SONIC token 空間」— plan P6.3.
Pipeline:

* Frame pairs ``(t, t+k)`` from :class:`~jaguar.data.human_video.HumanVideoDataset`
  clips (``k = latent_actions.horizon_k``, default 2) are encoded by the
  frozen V-JEPA encoder → patch latents ``z_t`` / ``z_next``.
* Pseudo latent-action labels come from the data-side utility
  :func:`jaguar.data.human_video.latent_action_pseudo_labels`
  (INTERFACES §4.11): continuous mode = per-patch delta mean-pooled;
  VQ mode = L2 nearest-neighbor codebook assignment
  (``latent_actions.codebook_size=512``; ``null`` → continuous).
* A :class:`BaseTrainer` loop trains the head (shared trunk over pooled
  pair statistics → continuous action branch / VQ logits branch).
* The SONIC alignment projector (``latent_actions.align_sonic=true``; §4.1
  78-dim token interface: 64-dim motion token + 14-dim fingers) maps the
  latent action into SONIC token space, supervised wherever paired actions
  exist. HumanVideoDataset carries no action annotations — real paired
  SONIC tokens are server-side TODO; mock runs exercise the path with
  deterministic MOCK targets (``stage_b.mock_sonic_supervision``).

Honest note: in continuous mode the pseudo-label (pooled Δ) is by
construction a closed-form function of the head inputs (§4.11 defines the
labels this way); the head is the trainable interface toward SONIC
alignment and VQ classification. LAM-style bottleneck refinement is a
server-side TODO.

Torch discipline (INTERFACES §0.3): the module imports without torch. Pure
logic (pair indexing, numpy collation, codebook init, config parsing,
report assembly) is locally testable; encoder/model/training are
torch-gated. Synthetic mode (``data.synthetic=true``) is the smoke path —
real video decoding raises ``NotImplementedError`` server-side TODO
(see :class:`HumanVideoDataset`).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from jaguar.config import Config
from jaguar.data.human_video import HumanVideoDataset, latent_action_pseudo_labels
from jaguar.training.common import (
    MOCK_LABEL,
    BaseTrainer,
    apply_overrides,
    stage_checkpoint_path,
    stage_metrics_path,
    stage_output_dir,
    stage_report_path,
)
# 私有 helper（同 wave 自有模块）：loss tensor → float，避免重複實作
from jaguar.training.common import _loss_value
from jaguar.utils import get_logger, set_seed

__all__ = [
    "SONIC_TOKEN_DIM",
    "StageBConfig",
    "StageBTrainer",
    "assemble_stage_b_report",
    "build_stage_b_model",
    "collate_clips",
    "frame_pair_indices",
    "init_codebook",
    "read_stage_b_config",
    "stage_b_run",
]

#  mirrors jaguar.representation.encoders.SONIC_DIM (§2 canonical constant);
#  kept as a local constant so this module stays torch-free at import time.
SONIC_TOKEN_DIM = 64
DEFAULT_CODEBOOK_SIZE = 512  # configs/stage_b.yaml: latent_actions.codebook_size
DEFAULT_HORIZON_K = 2        # configs/stage_b.yaml: latent_actions.horizon_k


def _as_config(cfg: Any) -> Config:
    """Coerce mapping/None to Config (local helper)."""
    return cfg if isinstance(cfg, Config) else Config(cfg or {})


def _json_default(obj: Any) -> Any:
    """Coerce numpy scalars/arrays for JSON serialization (report writer)."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _write_json(path: Path, obj: Any) -> None:
    """Write ``obj`` as pretty JSON, creating parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=_json_default)


# -- pure logic (torch-free; locally testable) --------------------------------


def frame_pair_indices(T: int, k: int) -> list[tuple[int, int]]:
    """``(t, t+k)`` frame-pair indices for one clip (plan P6.3).

    Args:
        T: Frames per clip.
        k: Inverse-dynamics span (``latent_actions.horizon_k``).

    Returns:
        List of ``(i, i + k)`` for ``i`` in ``range(max(0, T - k))`` —
        empty when the clip is too short for the span.

    Raises:
        ValueError: If ``k < 1``.
    """
    k = int(k)
    if k < 1:
        raise ValueError(f"horizon_k must be >= 1, got {k}")
    T = int(T)
    return [(i, i + k) for i in range(max(0, T - k))]


def collate_clips(samples: list[dict]) -> dict:
    """Stack HumanVideoDataset clip dicts into numpy arrays (no torch).

    WAVE-1 convention: dataset outputs are numpy; the trainer converts to
    torch inside the training step.

    Args:
        samples: List of ``{"frames": (T,3,H,W) uint8, "video_id": str,
            "timestamps": (T,) float}`` dicts.

    Returns:
        ``{"frames": (B,T,3,H,W) uint8, "video_ids": list[str],
        "timestamps": (B,T) float64}``.

    Raises:
        ValueError: If the batch is empty or clip shapes are inconsistent.
    """
    if not samples:
        raise ValueError("empty batch")
    frames = [np.asarray(s["frames"]) for s in samples]
    shape0 = frames[0].shape
    for f in frames[1:]:
        if f.shape != shape0:
            raise ValueError(
                f"inconsistent clip shapes: {shape0} vs {f.shape}"
            )
    stacked = np.stack(frames)
    video_ids = [str(s["video_id"]) for s in samples]
    timestamps = np.stack([np.asarray(s["timestamps"], dtype=np.float64)
                           for s in samples])
    return {"frames": stacked, "video_ids": video_ids, "timestamps": timestamps}


def init_codebook(deltas: Any, codebook_size: int, seed: int = 0) -> np.ndarray:
    """Data-initialized VQ codebook (pure numpy).

    Rows are drawn (with replacement when ``n < K``) from observed pooled
    deltas — a documented smoke-path choice; EMA codebook refinement is a
    server-side TODO. Deterministic under ``seed``.

    Args:
        deltas: ``(n, d)`` pooled latent deltas (observations).
        codebook_size: Number of codes ``K``.
        seed: RNG seed.

    Returns:
        ``(K, d)`` float64 codebook whose rows are copies of delta rows.

    Raises:
        ValueError: If ``deltas`` is not 2-D/non-empty or ``K < 1``.
    """
    deltas = np.asarray(deltas, dtype=np.float64)
    if deltas.ndim != 2 or deltas.shape[0] < 1:
        raise ValueError(f"deltas must be (n>=1, d), got {deltas.shape}")
    k = int(codebook_size)
    if k < 1:
        raise ValueError(f"codebook_size must be >= 1, got {codebook_size}")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, deltas.shape[0], size=k)
    return deltas[idx].copy()


@dataclass
class StageBConfig:
    """Resolved Stage B config (``latent_actions.*`` + module-local ``stage_b.*``).

    ``latent_actions.*`` keys come from ``configs/stage_b.yaml`` (contract);
    ``stage_b.*`` keys are module-local extensions documented here.
    """

    codebook_size: Optional[int] = DEFAULT_CODEBOOK_SIZE  # None → continuous
    horizon_k: int = DEFAULT_HORIZON_K
    align_sonic: bool = True
    sonic_dim: int = SONIC_TOKEN_DIM
    sonic_weight: float = 0.1     # 【目標】占位權重——pilot 校準前不聲稱達成
    head_hidden: int = 256
    num_samples: int = 64
    T: int = 8
    frame_stride: int = 2
    image_height: int = 224
    image_width: int = 224
    mock_sonic_supervision: bool = False


def read_stage_b_config(cfg: Any) -> StageBConfig:
    """Read and validate Stage B config keys.

    Args:
        cfg: Config or mapping (``latent_actions.*``, ``stage_b.*``,
            ``data.*``).

    Returns:
        Validated :class:`StageBConfig`.

    Raises:
        ValueError: If any value is out of range.
    """
    cfg = _as_config(cfg)
    cb = cfg.get("latent_actions.codebook_size", DEFAULT_CODEBOOK_SIZE)
    codebook_size = None if cb is None else int(cb)
    sb = StageBConfig(
        codebook_size=codebook_size,
        horizon_k=int(cfg.get("latent_actions.horizon_k", DEFAULT_HORIZON_K)),
        align_sonic=bool(cfg.get("latent_actions.align_sonic", True)),
        sonic_dim=int(cfg.get("stage_b.sonic_dim", SONIC_TOKEN_DIM)),
        sonic_weight=float(cfg.get("stage_b.sonic_weight", 0.1)),
        head_hidden=int(cfg.get("stage_b.head_hidden", 256)),
        num_samples=int(cfg.get("stage_b.num_samples", 64)),
        T=int(cfg.get("stage_b.T", 8)),
        frame_stride=int(cfg.get("data.frame_stride", 2)),
        image_height=int(cfg.get("stage_b.image_height", 224)),
        image_width=int(cfg.get("stage_b.image_width", 224)),
        mock_sonic_supervision=bool(cfg.get("stage_b.mock_sonic_supervision", False)),
    )
    if sb.codebook_size is not None and sb.codebook_size < 1:
        raise ValueError(
            f"latent_actions.codebook_size must be >= 1 or null, got {cb!r}"
        )
    if sb.horizon_k < 1:
        raise ValueError(f"latent_actions.horizon_k must be >= 1, got {sb.horizon_k}")
    if sb.sonic_dim < 1:
        raise ValueError(f"stage_b.sonic_dim must be >= 1, got {sb.sonic_dim}")
    if sb.sonic_weight < 0:
        raise ValueError(f"stage_b.sonic_weight must be >= 0, got {sb.sonic_weight}")
    if sb.head_hidden < 1:
        raise ValueError(f"stage_b.head_hidden must be >= 1, got {sb.head_hidden}")
    if sb.num_samples < 1:
        raise ValueError(f"stage_b.num_samples must be >= 1, got {sb.num_samples}")
    if sb.T < 2:
        raise ValueError(f"stage_b.T must be >= 2, got {sb.T}")
    if sb.frame_stride < 1:
        raise ValueError(f"data.frame_stride must be >= 1, got {sb.frame_stride}")
    if sb.image_height < 1 or sb.image_width < 1:
        raise ValueError("stage_b.image_height/image_width must be >= 1")
    return sb


def assemble_stage_b_report(
    *,
    mode: str,
    codebook_size: Optional[int],
    horizon_k: int,
    align_sonic: bool,
    sonic_status: str,
    seed: int,
    mock: bool,
    encoder_mock: bool,
    synthetic: bool,
    losses: list[float],
    checkpoint_path: Optional[str] = None,
    metrics_path: Optional[str] = None,
    duration_s: Optional[float] = None,
) -> dict:
    """Assemble the Stage B report dict (pure; JSON-safe).

    Honesty rules (INTERFACES §0.5): mock runs carry the MOCK label; the
    SONIC alignment weight is flagged 【目標】 (pending pilot calibration)
    and the alignment status is reported truthfully (mock supervision vs
    skipped — server TODO).

    Args:
        mode: ``"vq"`` or ``"continuous"``.
        codebook_size: Codebook size (None in continuous mode).
        horizon_k: Inverse-dynamics span.
        align_sonic: Whether SONIC alignment is enabled.
        sonic_status: Human-readable alignment status string.
        seed: Run seed.
        mock: Whether ``--mock`` was requested.
        encoder_mock: Whether the encoder fell back to mock.
        synthetic: Whether the dataset was synthetic.
        losses: Per-epoch mean losses.
        checkpoint_path: Head weights checkpoint path, if saved.
        metrics_path: MetricsLogger JSONL path.
        duration_s: Wall-clock duration, if measured.

    Returns:
        JSON-safe report dict.
    """
    is_mock = bool(mock or encoder_mock or synthetic)
    report = {
        "stage": "b",
        "name": "latent_action_pretraining",
        "mode": mode,
        "codebook_size": codebook_size,
        "horizon_k": int(horizon_k),
        "align_sonic": bool(align_sonic),
        "sonic_alignment_status": sonic_status,
        "sonic_weight_status": "[目標] stage_b.sonic_weight pending pilot calibration",
        "seed": int(seed),
        "mock": is_mock,
        "losses": [float(x) for x in losses],
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        "metrics_path": str(metrics_path) if metrics_path else None,
        "data_source": (
            "synthetic (MOCK placeholders)" if synthetic else "real (server TODO)"
        ),
    }
    if is_mock:
        report["label"] = MOCK_LABEL
    if duration_s is not None:
        report["duration_s"] = float(duration_s)
    return report


# -- torch-gated pieces (lazy imports; factory-local classes) ------------------


def build_stage_b_model(
    patch_dim: int,
    codebook_size: Optional[int] = None,
    sonic_dim: Optional[int] = None,
    hidden: int = 256,
) -> Any:
    """Build the Stage B model (torch-gated factory; plan P6.3).

    Architecture: a shared trunk over pooled frame-pair statistics
    ``[mean(z_t), mean(z_next), mean(Δ), std(Δ)]`` feeds

    * ``action_head`` — continuous latent-action regression (``d`` out);
    * ``code_head`` — VQ logits (``codebook_size`` out; VQ mode only);
    * ``projector`` — latent action → SONIC token space (``sonic_dim``
      out; built when ``sonic_dim`` is given).

    The codebook is registered as a buffer via :meth:`set_codebook` once
    data-initialized (first batch), so it persists in checkpoints.

    Args:
        patch_dim: Encoder feature width ``d`` (e.g. 384).
        codebook_size: VQ code count (``None`` → continuous mode).
        sonic_dim: SONIC token dim for the alignment projector
            (``None`` → no projector).
        hidden: Trunk hidden width.

    Returns:
        A torch ``nn.Module`` with ``forward(z_t, z_next) -> {"action",
        "logits"|None}``, ``align(anchor)``, ``set_codebook(cb)``.

    Raises:
        ImportError: If torch is unavailable.
        ValueError: If ``patch_dim``/``hidden`` < 1.
    """
    import torch
    import torch.nn as nn

    patch_dim = int(patch_dim)
    hidden = int(hidden)
    if patch_dim < 1 or hidden < 1:
        raise ValueError(f"patch_dim/hidden must be >= 1, got ({patch_dim}, {hidden})")
    codebook_size = int(codebook_size) if codebook_size is not None else None
    sonic_dim = int(sonic_dim) if sonic_dim is not None else None

    class _StageBModel(nn.Module):
        """Inverse-dynamics latent-action head + SONIC alignment projector."""

        def __init__(self) -> None:
            super().__init__()
            self.patch_dim = patch_dim
            self.codebook_size = codebook_size
            in_dim = 4 * patch_dim  # mean_t, mean_next, mean_delta, std_delta
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.GELU(),
                nn.Linear(hidden, hidden), nn.GELU(),
            )
            self.action_head = nn.Linear(hidden, patch_dim)
            self.code_head = (
                nn.Linear(hidden, codebook_size) if codebook_size is not None else None
            )
            self.projector = (
                nn.Sequential(
                    nn.Linear(patch_dim, hidden), nn.GELU(),
                    nn.Linear(hidden, sonic_dim),
                )
                if sonic_dim is not None
                else None
            )

        def set_codebook(self, codebook: Any) -> None:
            """Register the (frozen, data-initialized) codebook as a buffer."""
            self.register_buffer(
                "codebook", codebook.detach().to(torch.float32).clone()
            )

        def forward(self, z_t: Any, z_next: Any) -> dict:
            """Map a frame-pair latent batch to action predictions.

            Args:
                z_t: ``(n, P, d)`` latents at step t.
                z_next: ``(n, P, d)`` latents at step t+k.

            Returns:
                ``{"action": (n, d), "logits": (n, K) | None}``.
            """
            delta = z_next - z_t
            mean_t = z_t.mean(dim=1)
            mean_next = z_next.mean(dim=1)
            mean_d = delta.mean(dim=1)
            if z_t.shape[1] > 1:
                std_d = delta.std(dim=1)
            else:
                std_d = torch.zeros_like(mean_d)  # P=1 時 std 無定義
            feats = torch.cat([mean_t, mean_next, mean_d, std_d], dim=-1)
            h = self.trunk(feats)
            out = {"action": self.action_head(h)}
            out["logits"] = self.code_head(h) if self.code_head is not None else None
            return out

        def align(self, anchor: Any) -> Any:
            """Project a latent action into SONIC token space.

            Args:
                anchor: ``(n, d)`` continuous action or codebook-embedded
                    discrete action.

            Returns:
                ``(n, sonic_dim)`` tensor, or ``None`` without a projector.
            """
            if self.projector is None:
                return None
            return self.projector(anchor)

    return _StageBModel()


class StageBTrainer(BaseTrainer):
    """Stage B trainer: inverse-dynamics latent actions + SONIC alignment.

    Torch-gated at :meth:`setup`/:meth:`fit` (via :class:`BaseTrainer`);
    the class itself constructs without torch. Batches are numpy dicts
    from :func:`collate_clips` — the torch conversion happens here
    (WAVE-1 convention).

    Args:
        cfg: Merged config.
        encoder: Frozen V-JEPA wrapper (duck-typed ``.encode``).
        model: Model from :func:`build_stage_b_model` (required).
        **overrides: Dotted-key config overrides (§4.13).

    Raises:
        ValueError: If ``model`` is None or the config is invalid.
    """

    def __init__(self, cfg: Any, encoder: Any, model: Any = None,
                 **overrides: Any) -> None:
        super().__init__(cfg, model=model, stage="b", **overrides)
        if model is None:
            raise ValueError(
                "StageBTrainer requires a model (build_stage_b_model)"
            )
        self.encoder = encoder
        self.sb = read_stage_b_config(self.cfg)
        self._codebook_np: Optional[np.ndarray] = None
        if not self.sb.align_sonic:
            self._sonic_status = "disabled (latent_actions.align_sonic=false)"
        elif self.sb.mock_sonic_supervision:
            self._sonic_status = "mock supervision (MOCK targets)"
        else:
            self._sonic_status = (
                "skipped — no paired SONIC actions (server TODO)"
            )

    @property
    def sonic_alignment_status(self) -> str:
        """Human-readable SONIC alignment status for the report."""
        return self._sonic_status

    def _sonic_targets(self, n: int) -> Optional[Any]:
        """SONIC token targets: MOCK supervision or paired actions (TODO).

        HumanVideoDataset carries no action annotations — real paired
        SONIC tokens must come from the server-side data stack (TODO).
        With ``stage_b.mock_sonic_supervision`` the alignment path is
        exercised on deterministic MOCK targets (MOCK — pipeline check
        only, not research results).

        Args:
            n: Batch pair count.

        Returns:
            ``(n, sonic_dim)`` float32 tensor on ``self.device``, or
            ``None`` when no supervision source exists.
        """
        import torch

        sb = self.sb
        if not sb.align_sonic:
            return None
        if sb.mock_sonic_supervision:
            rng = np.random.default_rng([self.tc.seed, int(self.global_step)])
            targets = rng.uniform(-1.0, 1.0, size=(n, sb.sonic_dim))
            return torch.from_numpy(targets.astype(np.float32)).to(self.device)
        return None

    def train_step(self, batch: Any) -> Any:
        """One Stage B step: encode pairs → pseudo labels → head → losses.

        Pipeline: numpy frames → torch → frozen encoder (no_grad) →
        ``(z_t, z_next)`` pairs → pseudo labels via
        :func:`latent_action_pseudo_labels` (data-side utility, §4.11) →
        head loss (SmoothL1 continuous / CE VQ) → optional SONIC
        alignment MSE.

        Args:
            batch: ``{"frames": (B,T,3,H,W) uint8, ...}`` from
                :func:`collate_clips`.

        Returns:
            ``(loss, metrics)`` tuple, or ``None`` when clips are too
            short for ``horizon_k``.

        Raises:
            ValueError: If batch frames are not ``(B,T,3,H,W)``.
        """
        import torch
        import torch.nn.functional as F

        sb = self.sb
        frames = np.asarray(batch["frames"])
        if frames.ndim != 5:
            raise ValueError(f"frames must be (B,T,3,H,W), got {frames.shape}")
        B, T = int(frames.shape[0]), int(frames.shape[1])
        pairs = frame_pair_indices(T, sb.horizon_k)
        if not pairs:
            # clip 短於 horizon_k → 跳過此 batch（不丢 Epoch）
            return None

        # numpy → torch（WAVE-1：trainer 负责转换）；凍結 encoder 無梯度
        x = torch.from_numpy(frames).to(self.device)
        # frames is (B, T, C, H, W) → (B*T, C, H, W)
        x = (x.float() / 255.0).reshape(
            B * T, frames.shape[2], frames.shape[3], frames.shape[4]
        )
        with torch.no_grad():
            z = self.encoder.encode(x)
        z_np = z.detach().cpu().numpy().astype(np.float32).reshape(
            B, T, z.shape[1], z.shape[2]
        )
        idx_i = np.array([i for (i, _) in pairs])
        idx_j = np.array([j for (_, j) in pairs])
        z_t = z_np[:, idx_i, :, :].reshape(-1, z_np.shape[2], z_np.shape[3])
        z_next = z_np[:, idx_j, :, :].reshape(-1, z_np.shape[2], z_np.shape[3])
        n = z_t.shape[0]

        # 伪标签：data-side utility（§4.11；continuous = delta mean-pool）
        labels_np = latent_action_pseudo_labels(None, z_t, z_next)
        codes: Optional[np.ndarray] = None
        if self.model.codebook_size is None:
            target: Any = torch.from_numpy(labels_np).float().to(self.device)
        else:
            if self._codebook_np is None:
                # codebook 由首批觀測 delta 初始化（煙霧路徑；EMA 精修 TODO）
                self._codebook_np = init_codebook(
                    labels_np, int(self.model.codebook_size), seed=self.tc.seed
                ).astype(np.float32)
                self.model.set_codebook(
                    torch.from_numpy(self._codebook_np).to(self.device)
                )
            codes = latent_action_pseudo_labels(
                None, z_t, z_next, codebook=self._codebook_np
            )
            target = torch.from_numpy(codes).long().to(self.device)

        z_t_t = torch.from_numpy(z_t).float().to(self.device)
        z_next_t = torch.from_numpy(z_next).float().to(self.device)
        out = self.model(z_t_t, z_next_t)

        if self.model.codebook_size is None:
            main_loss = F.smooth_l1_loss(out["action"], target)
        else:
            main_loss = F.cross_entropy(out["logits"], target)
        loss = main_loss
        metrics = {"loss": _loss_value(main_loss), "n_pairs": n}

        # SONIC token 空間對齊（§4.1 接口；有動作配對處的監督）
        if sb.align_sonic and self.model.projector is not None:
            if self.model.codebook_size is None:
                anchor = out["action"]
            else:
                anchor = self.model.codebook[target]  # 离散码（torch tensor）→ codebook 向量
            sonic_targets = self._sonic_targets(n)
            if sonic_targets is not None:
                pred_sonic = self.model.align(anchor)
                sonic_loss = F.mse_loss(pred_sonic, sonic_targets) * sb.sonic_weight
                loss = loss + sonic_loss
                metrics["sonic_loss"] = _loss_value(sonic_loss)
                if self.sb.mock_sonic_supervision:
                    self._sonic_status = "mock supervision (MOCK targets)"
            else:
                self._sonic_status = (
                    "skipped — no paired SONIC actions (server TODO)"
                )
        return loss, metrics


# -- stage entry point ---------------------------------------------------------


def stage_b_run(cfg: Any, mock: bool = False, **overrides: Any) -> dict:
    """Run Stage B: latent action pretraining on human video.

    Contract (INTERFACES §4.13): ``stage_b_run(cfg, mock=False,
    **overrides) -> dict``. Pipeline:

    1. Resolve config (``mock=True`` forces ``data.synthetic`` +
       ``representation.mock`` + ``stage_b.mock_sonic_supervision``).
    2. Build :class:`HumanVideoDataset` (synthetic = smoke path; real
       decoding raises ``NotImplementedError`` server-side TODO).
    3. Build the frozen encoder + Stage B model (torch-gated).
    4. Train via :class:`StageBTrainer` (BaseTrainer epoch loop):
       inverse-dynamics pseudo labels (continuous or VQ codebook) +
       optional SONIC alignment projector.
    5. Write report JSON + metrics JSONL; checkpoint head weights.

    Args:
        cfg: Merged config (``training.*``, ``data.*``, ``representation.*``,
            ``latent_actions.*``, ``stage_b.*``).
        mock: Force synthetic data + mock encoder + MOCK SONIC supervision
            (pipeline check).
        **overrides: Dotted-key overrides (same convention as ``--set``),
            e.g. ``{"latent_actions.codebook_size": 16}``.

    Returns:
        Summary dict with ``losses`` (per-epoch), ``checkpoint_path``,
        ``metrics_path``, ``report_path``, ``mode``, ``sonic_alignment``,
        ``encoder_mock``, ``label`` (MOCK when applicable), ``duration_s``.

    Raises:
        ValueError: Invalid config, or ``horizon_k >=`` clip length ``T``.
        NotImplementedError: Real video decoding requested (server TODO —
            raised from the dataset during iteration).
        ImportError: torch unavailable (encoder/model/training are gated).
    """
    t0 = time.time()
    ov: dict = {}
    if mock:
        # --mock 語義對齊 scripts/_common.finalize_cfg + MOCK SONIC 監督
        ov.update({
            "data.synthetic": True,
            "representation.mock": True,
            "stage_b.mock_sonic_supervision": True,
        })
    ov.update(overrides)
    cfg2 = apply_overrides(cfg, ov)
    sb = read_stage_b_config(cfg2)
    seed = int(cfg2.get("training.seed", cfg2.get("seed", 0)) or 0)
    set_seed(seed)
    logger = get_logger("jaguar.training.b")
    paths = {
        "dir": stage_output_dir(cfg2, "b"),
        "report": stage_report_path(cfg2, "b", "stage_b_report.json"),
        "metrics": stage_metrics_path(cfg2, "b"),
        "checkpoint": stage_checkpoint_path(cfg2, "b", "last"),
    }

    # 1) dataset（synthetic = 本機煙霧路徑；real = server TODO）
    synthetic = bool(cfg2.get("data.synthetic", False))
    dataset = HumanVideoDataset(
        root=cfg2.get("data.root"),
        synthetic=synthetic,
        num_samples=sb.num_samples,
        frame_stride=sb.frame_stride,
        T=sb.T,
        image_height=sb.image_height,
        image_width=sb.image_width,
    )
    if sb.horizon_k >= dataset.T:
        raise ValueError(
            f"latent_actions.horizon_k ({sb.horizon_k}) must be < clip "
            f"length T ({dataset.T}) — no frame pairs would exist"
        )
    logger.info(
        "stage B dataset: %d clips × T=%d frames (%s), horizon_k=%d",
        len(dataset), dataset.T,
        "synthetic MOCK" if synthetic else "real (server)", sb.horizon_k,
    )

    # 2) encoder + model + trainer（torch-gated）
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "stage_b_run requires torch (encoder/model/training are "
            "torch-gated); install torch server-side"
        ) from exc
    from jaguar.representation import VJEPAEncoder

    encoder = VJEPAEncoder(
        weights_path=cfg2.get("representation.weights_path"),
        variant=str(cfg2.get("representation.encoder_variant", "vitl")),
        resolution=int(cfg2.get("representation.resolution", 384)),
        views=int(cfg2.get("representation.views", 1)),
        mock=bool(cfg2.get("representation.mock", False)),
        seed=int(cfg2.get("representation.seed", 0)),
    )
    model = build_stage_b_model(
        patch_dim=int(encoder.patch_dim),
        codebook_size=sb.codebook_size,
        sonic_dim=sb.sonic_dim if sb.align_sonic else None,
        hidden=sb.head_hidden,
    )
    trainer = StageBTrainer(cfg2, encoder=encoder, model=model)
    dataloader = trainer.build_dataloader(
        dataset, shuffle=True, collate_fn=collate_clips
    )

    # 3) 訓練（BaseTrainer epoch 迴路骨架）
    summary = trainer.fit(dataloader)

    # 4) report + summary（§4.13：losses / checkpoint / metrics 路徑）
    mode = "vq" if sb.codebook_size is not None else "continuous"
    is_mock = bool(mock or encoder.is_mock or synthetic)
    sonic_info = {
        "enabled": bool(sb.align_sonic),
        "status": trainer.sonic_alignment_status,
        "weight": sb.sonic_weight,
        "sonic_dim": sb.sonic_dim if sb.align_sonic else None,
    }
    report = assemble_stage_b_report(
        mode=mode,
        codebook_size=sb.codebook_size,
        horizon_k=sb.horizon_k,
        align_sonic=sb.align_sonic,
        sonic_status=trainer.sonic_alignment_status,
        seed=seed,
        mock=bool(mock),
        encoder_mock=bool(encoder.is_mock),
        synthetic=synthetic,
        losses=list(summary["losses"]),
        checkpoint_path=summary.get("checkpoint_path"),
        metrics_path=str(paths["metrics"]),
        duration_s=time.time() - t0,
    )
    _write_json(paths["report"], report)
    logger.info("stage B report written: %s", paths["report"])
    if is_mock:
        logger.warning("stage B ran on MOCK data — %s", MOCK_LABEL)

    summary.update({
        "stage": "b",
        "mode": mode,
        "codebook_size": sb.codebook_size,
        "horizon_k": sb.horizon_k,
        "sonic_alignment": sonic_info,
        "report_path": str(paths["report"]),
        "metrics_path": str(paths["metrics"]),
        "encoder_mock": bool(encoder.is_mock),
        "mock": is_mock,
        "label": MOCK_LABEL if is_mock else None,
        "data_source": "synthetic (MOCK)" if synthetic else "real (server TODO)",
        "duration_s": time.time() - t0,
    })
    return summary