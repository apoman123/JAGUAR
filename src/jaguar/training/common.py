"""Shared training infrastructure for all JAGUAR stages (proposal §7; plan P6.1).

``BaseTrainer`` is the epoch-loop skeleton every stage trainer builds on
(INTERFACES §4.13): AMP, gradient accumulation, gradient clipping,
cosine/linear LR schedule with warmup, DDP init, checkpoint save/resume
(via :mod:`jaguar.utils`), and MetricsLogger hooks.

Torch discipline (INTERFACES §0.3): this module imports cleanly WITHOUT
torch — every torch usage is lazy (inside methods). The pure logic
(schedule math, config parsing, checkpoint/metrics path resolution) is
torch-free and locally testable; training-loop tests are torch-gated
(``pytest.importorskip("torch")``).

Sibling stages (C/D/E) import ``BaseTrainer`` from here — the public
surface (constructor, :meth:`BaseTrainer.fit`, :meth:`BaseTrainer.compute_loss`
/ :meth:`BaseTrainer.train_step` hooks) follows the §4.13 contract and must
stay stable.

Stage-run contract (§4.13): each stage module exposes
``stage_X_run(cfg, mock=False, **overrides) -> dict`` returning a summary
with ``losses``, checkpoint path and MetricsLogger path; the helpers here
(:func:`apply_overrides`, :func:`read_training_config`, path helpers) are
the shared parsing/path pieces those runs build on.
"""

from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from jaguar.config import Config
from jaguar.utils import (
    MetricsLogger,
    get_logger,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)

__all__ = [
    "MOCK_LABEL",
    "BaseTrainer",
    "TrainingConfig",
    "apply_overrides",
    "compute_lr",
    "read_training_config",
    "stage_checkpoint_path",
    "stage_metrics_path",
    "stage_output_dir",
    "stage_report_path",
]

MOCK_LABEL = "MOCK — pipeline check only, not research results"

# -- config parsing / schedule math / paths (pure; no torch) -----------------

# Bare override keys (no dot) map onto the training namespace, so siblings
# may call e.g. stage_b_run(cfg, epochs=2) as a convenience.
_TRAINING_ALIASES = {
    "lr": "training.lr",
    "batch_size": "training.batch_size",
    "epochs": "training.epochs",
    "seed": "training.seed",
    "output_dir": "training.output_dir",
    "ddp": "training.ddp",
    "warmup_epochs": "training.warmup_epochs",
}

_VALID_SCHEDULES = ("cosine", "linear", "constant")


def as_config(cfg: Any) -> Config:
    """Coerce a mapping (or ``None``) into a :class:`Config`.

    Args:
        cfg: ``Config``, nested mapping, or ``None``.

    Returns:
        The input when already a ``Config``; otherwise a fresh ``Config``.
    """
    return cfg if isinstance(cfg, Config) else Config(cfg or {})


def apply_overrides(cfg: Any, overrides: dict) -> Config:
    """Deep-copy ``cfg`` and apply dotted-key overrides (INTERFACES §4.13).

    Keys may be dotted config paths (``"training.lr"``, same convention as
    the run scripts' ``--set KEY=VALUE``), bare training-namespace aliases
    (``"epochs"`` → ``"training.epochs"``, see :data:`_TRAINING_ALIASES`),
    or existing top-level keys. The input config is never mutated.

    Args:
        cfg: Base config (``Config`` or mapping; ``None`` → empty).
        overrides: Mapping of override key → value.

    Returns:
        New :class:`Config` with overrides applied.

    Raises:
        ValueError: If a key is empty or an unknown non-dotted key.
    """
    data = copy.deepcopy(cfg.to_dict() if isinstance(cfg, Config) else dict(cfg or {}))
    out = Config(data)
    for key, value in dict(overrides or {}).items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"override key must be a non-empty string, got {key!r}")
        key = key.strip()
        if "." in key:
            out.set(key, value)
        elif key in _TRAINING_ALIASES:
            out.set(_TRAINING_ALIASES[key], value)
        elif key in out.to_dict():
            out.set(key, value)
        else:
            raise ValueError(
                f"unknown override key {key!r}: use a dotted config key "
                f"(e.g. 'training.lr'), a training alias (e.g. 'epochs'), "
                f"or an existing top-level key"
            )
    return out


@dataclass
class TrainingConfig:
    """Resolved ``training.*`` namespace + trainer-level knobs.

    Defaults match INTERFACES §3 / ``configs/base.yaml``. The trainer-level
    keys (``schedule``, ``grad_accum_steps``, ``max_grad_norm``, ``amp``,
    ``min_lr_ratio``, ``save_every``, ``log_every``) are documented
    extensions under the same namespace (not part of §3); read via
    ``training.<key>`` with the defaults below.
    """

    lr: float = 1.0e-4
    batch_size: int = 32
    epochs: int = 100
    seed: int = 0
    output_dir: str = "outputs"
    ddp: bool = False
    warmup_epochs: int = 0
    schedule: str = "cosine"
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    amp: bool = True
    min_lr_ratio: float = 0.0
    save_every: int = 1
    log_every: int = 1


def read_training_config(cfg: Any) -> TrainingConfig:
    """Read and validate the resolved training configuration.

    Args:
        cfg: Config or mapping carrying the ``training.*`` namespace.

    Returns:
        Validated :class:`TrainingConfig`.

    Raises:
        ValueError: If any value is out of range (lr/batch/epochs/warmup/
            grad-accum/clip/min-lr-ratio/save-every/log-every) or the
            schedule name is unknown.
    """
    cfg = as_config(cfg)
    tc = TrainingConfig(
        lr=float(cfg.get("training.lr", 1.0e-4)),
        batch_size=int(cfg.get("training.batch_size", 32)),
        epochs=int(cfg.get("training.epochs", 100)),
        seed=int(cfg.get("training.seed", 0) or 0),
        output_dir=str(cfg.get("training.output_dir", "outputs")),
        ddp=bool(cfg.get("training.ddp", False)),
        warmup_epochs=int(cfg.get("training.warmup_epochs", 0)),
        schedule=str(cfg.get("training.schedule", "cosine")),
        grad_accum_steps=int(cfg.get("training.grad_accum_steps", 1)),
        max_grad_norm=float(cfg.get("training.max_grad_norm", 1.0)),
        amp=bool(cfg.get("training.amp", True)),
        min_lr_ratio=float(cfg.get("training.min_lr_ratio", 0.0)),
        save_every=int(cfg.get("training.save_every", 1)),
        log_every=int(cfg.get("training.log_every", 1)),
    )
    if not tc.lr > 0:
        raise ValueError(f"training.lr must be > 0, got {tc.lr}")
    if tc.batch_size < 1:
        raise ValueError(f"training.batch_size must be >= 1, got {tc.batch_size}")
    if tc.epochs < 1:
        raise ValueError(f"training.epochs must be >= 1, got {tc.epochs}")
    if tc.warmup_epochs < 0:
        raise ValueError(f"training.warmup_epochs must be >= 0, got {tc.warmup_epochs}")
    if tc.schedule not in _VALID_SCHEDULES:
        raise ValueError(
            f"training.schedule must be one of {_VALID_SCHEDULES}, got {tc.schedule!r}"
        )
    if tc.grad_accum_steps < 1:
        raise ValueError(
            f"training.grad_accum_steps must be >= 1, got {tc.grad_accum_steps}"
        )
    if not tc.max_grad_norm > 0:
        raise ValueError(f"training.max_grad_norm must be > 0, got {tc.max_grad_norm}")
    if not 0.0 <= tc.min_lr_ratio < 1.0:
        raise ValueError(
            f"training.min_lr_ratio must be in [0, 1), got {tc.min_lr_ratio}"
        )
    if tc.save_every < 1:
        raise ValueError(f"training.save_every must be >= 1, got {tc.save_every}")
    if tc.log_every < 1:
        raise ValueError(f"training.log_every must be >= 1, got {tc.log_every}")
    return tc


def compute_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_steps: int = 0,
    schedule: str = "cosine",
    min_lr_ratio: float = 0.0,
) -> float:
    """LR schedule math: linear warmup then cosine/linear decay (pure).

    Warmup ramps linearly from ``base_lr / warmup_steps`` (step 0) to
    ``base_lr`` (step ``warmup_steps - 1``). After warmup, ``progress``
    runs 0→1 over the remaining steps and the LR decays to
    ``base_lr * min_lr_ratio`` (cosine: half-cosine; linear: straight line;
    ``constant`` skips decay entirely).

    Args:
        step: 0-indexed optimizer-step counter.
        total_steps: Total optimizer steps of the schedule horizon.
        base_lr: Peak (post-warmup) learning rate.
        warmup_steps: Linear warmup length in steps (0 = no warmup).
        schedule: ``"cosine"`` | ``"linear"`` | ``"constant"``.
        min_lr_ratio: Decay floor as a fraction of ``base_lr``.

    Returns:
        Learning rate for ``step`` (float).

    Raises:
        ValueError: Unknown schedule, negative step, or invalid
            ``min_lr_ratio``.
    """
    if schedule not in _VALID_SCHEDULES:
        raise ValueError(
            f"schedule must be one of {_VALID_SCHEDULES}, got {schedule!r}"
        )
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if not 0.0 <= min_lr_ratio < 1.0:
        raise ValueError(f"min_lr_ratio must be in [0, 1), got {min_lr_ratio}")
    base_lr = float(base_lr)
    total_steps = int(total_steps)
    warmup_steps = int(warmup_steps)
    if total_steps <= 0 or schedule == "constant":
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        # 暖線性升溫：step 0 → base/warmup_steps；step warmup-1 → base
        return base_lr * (step + 1) / warmup_steps
    if warmup_steps >= total_steps:
        # 退化情形：暖啟佔滿整個排程 → 暖啟後直接落在 decay floor
        return base_lr * min_lr_ratio
    floor = base_lr * min_lr_ratio
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / denom))
    if schedule == "cosine":
        return floor + (base_lr - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return floor + (base_lr - floor) * (1.0 - progress)


def stage_output_dir(cfg: Any, stage: str) -> Path:
    """Per-stage output directory under ``training.output_dir``.

    Args:
        cfg: Config carrying ``training.output_dir`` (default ``outputs``).
        stage: Stage name (``"a"``, ``"b"``, ...).

    Returns:
        ``<output_dir>/stage_<stage>`` (not created here).
    """
    cfg = as_config(cfg)
    root = str(cfg.get("training.output_dir", "outputs"))
    return Path(root) / f"stage_{stage}"


def stage_metrics_path(cfg: Any, stage: str) -> Path:
    """MetricsLogger JSONL path for a stage (pure path logic).

    Args:
        cfg: Config carrying ``training.output_dir``.
        stage: Stage name.

    Returns:
        ``<stage_output_dir>/metrics.jsonl``.
    """
    return stage_output_dir(cfg, stage) / "metrics.jsonl"


def stage_report_path(cfg: Any, stage: str, name: str = "report.json") -> Path:
    """Report-JSON path for a stage (pure path logic).

    Args:
        cfg: Config carrying ``training.output_dir``.
        stage: Stage name.
        name: Report file name (e.g. ``"domain_gap_report.json"``).

    Returns:
        ``<stage_output_dir>/<name>``.
    """
    return stage_output_dir(cfg, stage) / name


def stage_checkpoint_path(cfg: Any, stage: str, name: str = "last") -> Path:
    """Checkpoint path for a stage (pure path logic).

    Args:
        cfg: Config carrying ``training.output_dir``.
        stage: Stage name.
        name: Checkpoint stem (``.pt`` appended).

    Returns:
        ``<stage_output_dir>/<name>.pt``.
    """
    return stage_output_dir(cfg, stage) / f"{name}.pt"


# -- trainer ------------------------------------------------------------------


def _len_or_none(obj: Any) -> Optional[int]:
    """Return ``len(obj)`` when available (DataLoader yes, iterators no)."""
    try:
        return len(obj)  # type: ignore[arg-type]
    except TypeError:
        return None


def _loss_value(loss: Any) -> float:
    """Detach a loss tensor to a python float (mean over any shape)."""
    value = loss.detach()
    return float(value.mean()) if value.numel() else 0.0


def _unwrap_model(model: Any) -> Any:
    """Unwrap a DDP wrapper to the underlying module (state-dict hygiene)."""
    return getattr(model, "module", model)


class BaseTrainer:
    """Epoch-loop skeleton for every JAGUAR training stage (plan P6.1).

    Provides AMP, gradient accumulation, gradient clipping, cosine/linear
    LR schedule with warmup, DDP init, checkpoint save/resume (via
    :func:`jaguar.utils.save_checkpoint` / :func:`load_checkpoint`) and
    MetricsLogger hooks — the INTERFACES §4.13 contract.

    Subclasses implement :meth:`compute_loss` (and may override
    :meth:`train_step`, :meth:`on_epoch_start`, :meth:`on_epoch_end`).
    Torch is imported lazily: the class constructs without torch, but
    :meth:`setup` / :meth:`fit` require it.

    Example:
        >>> class TinyTrainer(BaseTrainer):
        ...     def compute_loss(self, batch):
        ...         x, y = batch
        ...         return torch.nn.functional.mse_loss(self.model(x), y)
        >>> trainer = TinyTrainer(cfg, model=model, stage="t")
        >>> summary = trainer.fit(trainer.build_dataloader(dataset))

    Args:
        cfg: Merged config (``training.*`` namespace, INTERFACES §3).
        model: Torch module to train (``None`` allowed at construction;
            :meth:`fit` requires it). May be a DDP-wrapped module later.
        stage: Stage name used for output paths (``"a"``, ``"b"``, ...).
        **overrides: Dotted-key config overrides (§4.13), e.g.
            ``{"training.lr": 1e-3}``; bare ``epochs=2`` maps to
            ``training.epochs`` (see :data:`_TRAINING_ALIASES`).

    Raises:
        ValueError: Invalid training config (see :func:`read_training_config`).
    """

    def __init__(self, cfg: Any = None, model: Any = None, stage: str = "base",
                 **overrides: Any) -> None:
        self.cfg = apply_overrides(cfg, overrides)
        self.tc = read_training_config(self.cfg)
        self.stage = str(stage)
        self.model = model
        self.output_dir = stage_output_dir(self.cfg, self.stage)
        self.metrics_path = stage_metrics_path(self.cfg, self.stage)
        self.metrics = MetricsLogger(self.metrics_path)
        self.logger = get_logger(f"jaguar.training.{self.stage}")
        # 執行狀態（resume 時由 checkpoint 還原）
        self.epoch = 0
        self.global_step = 0
        self.history: list[dict] = []
        self.last_lr: Optional[float] = None
        self._last_ckpt: Optional[str] = None
        # torch 侧状态（setup() 才建立）
        self.device: Any = None
        self.optimizer: Any = None
        self._scaler: Any = None
        self._amp_enabled = False
        self._dist: Optional[dict] = None
        self._steps_per_epoch = 1
        self._warmup_steps = 0
        self._total_steps = 1
        set_seed(self.tc.seed)

    # -- schedule / metrics hooks -------------------------------------------

    def lr_at(self, step: int, total_steps: Optional[int] = None,
              warmup_steps: Optional[int] = None) -> float:
        """LR for ``step`` under the configured schedule (thin wrapper).

        Args:
            step: 0-indexed optimizer-step counter.
            total_steps: Schedule horizon (default: last ``fit`` horizon).
            warmup_steps: Warmup length in steps (default: warmup_epochs ×
                steps-per-epoch of the last ``fit``).

        Returns:
            Learning rate (float). See :func:`compute_lr`.
        """
        return compute_lr(
            step,
            int(total_steps if total_steps is not None else self._total_steps),
            self.tc.lr,
            int(warmup_steps if warmup_steps is not None else self._warmup_steps),
            self.tc.schedule,
            self.tc.min_lr_ratio,
        )

    def log_metrics(self, step: int, **kwargs: Any) -> None:
        """Write one MetricsLogger record (rank-0 only under DDP).

        Args:
            step: Global step/epoch counter.
            **kwargs: Arbitrary JSON-safe scalars.
        """
        if not self.is_main:
            return
        self.metrics.log(step=step, **kwargs)

    def on_epoch_start(self, epoch: int) -> None:
        """Hook called before each epoch (default: no-op).

        Args:
            epoch: 0-indexed epoch number.
        """

    def on_epoch_end(self, epoch: int, metrics: dict) -> Optional[dict]:
        """Hook called after each epoch; return extra metrics or ``None``.

        Args:
            epoch: 0-indexed epoch number.
            metrics: Epoch metrics accumulated by the loop.

        Returns:
            Optional dict merged into the epoch record.
        """
        return None

    @property
    def is_main(self) -> bool:
        """Whether this process is the DDP rank-0 (True when not DDP)."""
        if self._dist is None:
            return True
        return int(self._dist.get("rank", 0)) == 0

    # -- torch-gated setup ----------------------------------------------------

    def setup(self, device: Optional[str] = None) -> Any:
        """Initialize device, optional DDP, AMP scaler and optimizer.

        Torch-gated (lazy import). Idempotent: repeated calls are no-ops
        once device + optimizer exist.

        Args:
            device: Target device string (default: cuda if available).

        Returns:
            The resolved ``torch.device``.

        Raises:
            ValueError: If the model has no trainable parameters.
        """
        import torch

        if self.device is not None and self.optimizer is not None:
            return self.device
        if self.model is None:
            raise ValueError("setup() requires a model (constructor or attribute)")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = _unwrap_model(self.model).to(self.device)
        # DDP init（cfg training.ddp=true 且環境變數齊備時）
        if self.tc.ddp:
            self._dist = self._init_distributed()
        if self._dist is not None and self._dist["world_size"] > 1:
            import torch.nn as nn

            inner = _unwrap_model(self.model)
            if self.device.type == "cuda":
                self.model = nn.parallel.DistributedDataParallel(
                    inner, device_ids=[self._dist["local_rank"]]
                )
            else:
                self.model = nn.parallel.DistributedDataParallel(inner)
        # AMP：僅在 CUDA 上啟用（CPU 上 autocast/scaler 無意義）
        self._amp_enabled = bool(self.tc.amp) and self.device.type == "cuda"
        if self._amp_enabled:
            try:
                self._scaler = torch.amp.GradScaler("cuda", enabled=True)
            except (AttributeError, TypeError):
                # 舊版 torch API fallback
                self._scaler = torch.cuda.amp.GradScaler(enabled=True)  # type: ignore[attr-defined]
        params = [p for p in self.model.parameters() if p.requires_grad]
        if not params:
            raise ValueError("model has no trainable parameters — nothing to optimize")
        self.optimizer = torch.optim.AdamW(params, lr=self.tc.lr)
        return self.device

    def _init_distributed(self) -> Optional[dict]:
        """Init torch.distributed from env; ``None`` → single-process fallback.

        Reads ``RANK`` / ``WORLD_SIZE`` / ``LOCAL_RANK`` / ``MASTER_ADDR`` /
        ``MASTER_PORT`` (standard torchrun env). When ``training.ddp`` is
        set but the env is absent, falls back to single-process with a
        warning (local smoke convenience).

        Returns:
            Dict with ``rank`` / ``world_size`` / ``local_rank``, or ``None``
            when running single-process.
        """
        import torch
        import torch.distributed as dist

        if not dist.is_available():
            self.logger.warning("torch.distributed unavailable — single process")
            return None
        if dist.is_initialized():
            return {
                "rank": dist.get_rank(),
                "world_size": dist.get_world_size(),
                "local_rank": int(os.environ.get("LOCAL_RANK", 0)),
            }
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            self.logger.warning(
                "training.ddp=true but RANK/WORLD_SIZE env absent — "
                "single-process fallback"
            )
            return None
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if backend == "nccl":
            torch.cuda.set_device(local_rank)
        return {
            "rank": dist.get_rank(),
            "world_size": dist.get_world_size(),
            "local_rank": local_rank,
        }

    def build_dataloader(self, dataset: Any, batch_size: Optional[int] = None,
                         shuffle: bool = True, num_workers: int = 0,
                         collate_fn: Any = None) -> Any:
        """Build a torch DataLoader (DistributedSampler when DDP is active).

        Call after :meth:`setup` when DDP is enabled so the sampler picks
        up the distributed state. ``collate_fn`` may return plain numpy
        dicts — numpy→torch conversion is the trainer's job (WAVE-1 facts).

        Args:
            dataset: Any torch-style dataset (``__len__`` + ``__getitem__``).
            batch_size: Batch size (default: ``training.batch_size``).
            shuffle: Shuffle training order (ignored with a distributed
                sampler, which shards instead).
            num_workers: DataLoader worker processes.
            collate_fn: Batch collation callable (e.g. stage-B clip stack).

        Returns:
            A ``torch.utils.data.DataLoader``.
        """
        from torch.utils.data import DataLoader

        bs = int(batch_size if batch_size is not None else self.tc.batch_size)
        sampler = None
        if self._dist is not None and self._dist["world_size"] > 1:
            from torch.utils.data import DistributedSampler

            sampler = DistributedSampler(dataset, shuffle=shuffle, seed=self.tc.seed)
        return DataLoader(
            dataset,
            batch_size=bs,
            shuffle=shuffle and sampler is None,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )

    # -- training loop --------------------------------------------------------

    def compute_loss(self, batch: Any) -> Any:
        """Compute the loss for one batch (subclass contract).

        Args:
            batch: Collated batch (shape/format stage-specific).

        Returns:
            Scalar torch tensor loss.

        Raises:
            NotImplementedError: Always in the base class — subclasses must
                implement this (or override :meth:`train_step`).
        """
        raise NotImplementedError(
            "BaseTrainer subclasses must implement compute_loss(batch) -> Tensor"
        )

    def train_step(self, batch: Any) -> Any:
        """One training step: default is ``compute_loss`` + loss metric.

        Override for custom stepping (e.g. stage B's pseudo-label pipeline).
        Return ``(loss, metrics_dict)`` or a bare loss tensor, or ``None``
        to skip the batch (e.g. clips too short for ``horizon_k``).

        Args:
            batch: Collated batch.

        Returns:
            ``(loss, metrics)`` tuple, bare loss tensor, or ``None``.
        """
        loss = self.compute_loss(batch)
        if loss is None:
            return None
        return loss, {"loss": _loss_value(loss)}

    def _optimizer_step(self) -> None:
        """LR-set → unscale → clip → step → zero-grad → advance counter."""
        import torch

        lr = self.lr_at(self.global_step)
        self.last_lr = lr
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        if self._scaler is not None:
            self._scaler.unscale_(self.optimizer)
        if self.tc.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                           self.tc.max_grad_norm)
        if self._scaler is not None:
            self._scaler.step(self.optimizer)
            self._scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1

    def _run_epoch(self, dataloader: Any, epoch: int) -> dict:
        """Run one epoch: forward → backward (AMP + accum) → optimizer steps.

        Args:
            dataloader: Iterable of batches.
            epoch: 0-indexed epoch number (for metrics/logging).

        Returns:
            Epoch metrics dict (``train_loss``, ``n_batches``, ...).

        Raises:
            ValueError: If the dataloader yields no usable batches.
        """
        import torch

        accum = self.tc.grad_accum_steps
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        n_batches = 0
        micro = 0
        for batch in dataloader:
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self._amp_enabled,
            ):
                out = self.train_step(batch)
            if out is None:
                continue
            loss, metrics = out if isinstance(out, tuple) else (out, {})
            scaled = loss / accum
            if self._scaler is not None:
                self._scaler.scale(scaled).backward()
            else:
                scaled.backward()
            micro += 1
            n_batches += 1
            total_loss += _loss_value(loss)
            if micro % accum == 0:
                self._optimizer_step()
                if self.global_step % self.tc.log_every == 0:
                    step_metrics = dict(metrics)
                    step_metrics["epoch"] = epoch
                    step_metrics["global_step"] = self.global_step
                    step_metrics["lr"] = self.last_lr
                    self.log_metrics(self.global_step, **step_metrics)
        # 結尾未湊滿一個累積單位的餘數梯度仍要 step（不丢梯度）
        if micro > 0 and micro % accum != 0:
            self._optimizer_step()
        if n_batches == 0:
            raise ValueError("dataloader produced no usable batches (train_step "
                             "returned None for every batch?)")
        return {"train_loss": total_loss / n_batches, "n_batches": n_batches}

    def fit(self, dataloader: Any, max_epochs: Optional[int] = None,
            resume_from: Optional[str] = None,
            total_steps: Optional[int] = None) -> dict:
        """Run the epoch-loop skeleton (plan P6.1; INTERFACES §4.13).

        Loop: per epoch → :meth:`on_epoch_start` → batches through
        :meth:`train_step` with AMP/grad-accum → clip → optimizer step with
        LR schedule → :meth:`on_epoch_end` → MetricsLogger → periodic
        checkpoint. ``max_epochs`` is an absolute end epoch (resume
        continues from the checkpoint's epoch).

        Args:
            dataloader: Iterable (or ``len``-able) of batches; DDP sampler
                epoch sync is applied when present.
            max_epochs: Absolute end epoch (default: ``training.epochs``).
            resume_from: Checkpoint path to resume from (model/optimizer/
                scaler/epoch/global_step restored).
            total_steps: Explicit schedule horizon (default: remaining
                epochs × steps-per-epoch; requires ``len(dataloader)``).

        Returns:
            Summary dict: ``stage``, ``losses`` (per-epoch), ``global_step``,
            ``checkpoint_path``, ``metrics_path``, ``history``,
            ``duration_s``.

        Raises:
            ValueError: Missing model, invalid epoch count, or an empty
                dataloader.
        """
        import torch  # noqa: F401  — lazy gate: fit is torch-only

        if self.model is None:
            raise ValueError("fit() requires a model (constructor or attribute)")
        self.setup()
        if resume_from is not None:
            self.epoch = self.resume(resume_from)
        max_epochs = int(max_epochs if max_epochs is not None else self.tc.epochs)
        if max_epochs < 1:
            raise ValueError(f"max_epochs must be >= 1, got {max_epochs}")
        steps_per_epoch = _len_or_none(dataloader) or 1
        self._steps_per_epoch = steps_per_epoch
        remaining = max(0, max_epochs - self.epoch)
        if total_steps is None:
            total_steps = max(1, remaining * steps_per_epoch)
        self._total_steps = int(total_steps)
        self._warmup_steps = int(self.tc.warmup_epochs) * steps_per_epoch
        t0 = time.time()
        self.logger.info(
            "stage %s: epochs %d→%d, %d step(s)/epoch, warmup=%d step(s), "
            "accum=%d, schedule=%s, amp=%s, device=%s",
            self.stage, self.epoch, max_epochs, steps_per_epoch,
            self._warmup_steps, self.tc.grad_accum_steps, self.tc.schedule,
            self._amp_enabled, self.device,
        )
        for epoch in range(self.epoch, max_epochs):
            self.epoch = epoch
            sampler = getattr(dataloader, "sampler", None)
            if sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)  # DDP each epoch reshuffle 一致
            self.on_epoch_start(epoch)
            epoch_metrics = self._run_epoch(dataloader, epoch)
            extra = self.on_epoch_end(epoch, epoch_metrics)
            if extra:
                epoch_metrics.update(extra)
            epoch_metrics["epoch"] = epoch
            epoch_metrics["global_step"] = self.global_step
            self.history.append(epoch_metrics)
            self.log_metrics(self.global_step, epoch=epoch,
                             train_loss=epoch_metrics["train_loss"])
            if (epoch + 1) % self.tc.save_every == 0 or epoch == max_epochs - 1:
                self._last_ckpt = self.save_ckpt(epoch)
        summary = {
            "stage": self.stage,
            "losses": [h["train_loss"] for h in self.history],
            "global_step": self.global_step,
            "checkpoint_path": self._last_ckpt,
            "metrics_path": str(self.metrics_path),
            "history": self.history,
            "duration_s": time.time() - t0,
        }
        self.logger.info(
            "stage %s done: %d epoch(s), %d step(s), ckpt=%s",
            self.stage, len(self.history), self.global_step, self._last_ckpt,
        )
        return summary

    # -- checkpoints (via jaguar.utils; torch-gated) ---------------------------

    def save_ckpt(self, epoch: Optional[int] = None, path: Optional[Any] = None,
                  extra_state: Optional[dict] = None) -> Optional[str]:
        """Save model/optimizer/scaler/epoch via :func:`save_checkpoint`.

        Rank-0 only under DDP. ``path`` defaults to
        :func:`stage_checkpoint_path` (``<output_dir>/stage_<stage>/last.pt``).

        Args:
            epoch: Epoch recorded in the checkpoint (default: current).
            path: Destination path (default: stage ``last.pt``).
            extra_state: Extra state-dict entries (e.g. codebook).

        Returns:
            The saved path as ``str``, or ``None`` when skipped (non-rank-0).
        """
        if not self.is_main:
            return None
        if epoch is None:
            epoch = self.epoch
        if path is None:
            path = stage_checkpoint_path(self.cfg, self.stage, "last")
        state: dict = {
            "model": _unwrap_model(self.model).state_dict(),
            "optimizer": (self.optimizer.state_dict()
                          if self.optimizer is not None else {}),
            "epoch": int(epoch),
            "global_step": int(self.global_step),
        }
        if self._scaler is not None:
            state["scaler"] = self._scaler.state_dict()
        if extra_state:
            state.update(extra_state)
        metadata = {
            "stage": self.stage,
            "seed": self.tc.seed,
            "config": self.cfg.to_dict(),
        }
        save_checkpoint(path, state, metadata=metadata)
        self.logger.info("checkpoint saved: %s (epoch %d)", path, epoch)
        return str(path)

    def resume(self, path: Any) -> int:
        """Restore model/optimizer/scaler/epoch from a checkpoint.

        Tolerant of DDP ``module.`` prefixes and of state-dict drift (e.g.
        a codebook buffer registered after the model was built): falls back
        to ``strict=False`` with a warning.

        Args:
            path: Checkpoint file saved by :meth:`save_ckpt`.

        Returns:
            The next epoch to run (checkpoint epoch + 1).

        Raises:
            FileNotFoundError / torch error: If the checkpoint is unreadable.
        """
        bundle = load_checkpoint(path)
        state = bundle.get("state", {}) or {}
        target = _unwrap_model(self.model)
        if "model" in state:
            sd = state["model"]
            try:
                target.load_state_dict(sd)
            except RuntimeError:
                # DDP prefix 或 buffer 漂移（如 stage B codebook）→ 寬容載入
                stripped = {
                    (k[len("module."):] if k.startswith("module.") else k): v
                    for k, v in sd.items()
                }
                try:
                    target.load_state_dict(stripped)
                except RuntimeError as exc:
                    self.logger.warning(
                        "resume: strict load failed (%s); loading with "
                        "strict=False", exc,
                    )
                    target.load_state_dict(stripped, strict=False)
        if "optimizer" in state and self.optimizer is not None and state["optimizer"]:
            try:
                self.optimizer.load_state_dict(state["optimizer"])
            except ValueError as exc:
                self.logger.warning("resume: optimizer state not loaded (%s)", exc)
        if "scaler" in state and self._scaler is not None:
            try:
                self._scaler.load_state_dict(state["scaler"])
            except Exception as exc:  # noqa: BLE001 — scaler drift is benign
                self.logger.warning("resume: scaler state not loaded (%s)", exc)
        self.epoch = int(state.get("epoch", -1)) + 1
        self.global_step = int(state.get("global_step", 0))
        self.logger.info("resumed from %s: epoch=%d, global_step=%d",
                         path, self.epoch, self.global_step)
        return self.epoch