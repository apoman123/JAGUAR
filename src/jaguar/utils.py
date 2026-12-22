"""Shared utilities: seeding, logging, JSONL metrics, checkpointing."""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

__all__ = [
    "set_seed",
    "get_logger",
    "MetricsLogger",
    "save_checkpoint",
    "load_checkpoint",
    "count_parameters",
    "format_duration",
]

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def set_seed(seed: int) -> None:
    """Seed python/numpy (and torch when importable) for reproducibility.

    Args:
        seed: Integer seed applied to all RNG states.
    """
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_logger(name: str, log_file: str | Path | None = None) -> logging.Logger:
    """Build a console (and optional file) logger with a consistent format.

    Args:
        name: Logger name (usually ``__name__``).
        log_file: Optional path to also append plain-text logs.

    Returns:
        Configured :class:`logging.Logger` (idempotent per name).
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(_LOG_FORMAT)
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    logger.propagate = False
    return logger


class MetricsLogger:
    """Append-only JSONL metrics logger for experiment tracking.

    Args:
        path: Output ``.jsonl`` file; parent dirs are created on first write.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, step: int, **kwargs: Any) -> None:
        """Write one metrics record.

        Args:
            step: Global step/epoch counter.
            **kwargs: Arbitrary scalar metrics.
        """
        record = {"step": step, "time": time.time(), **kwargs}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=_json_default) + "\n")


def _json_default(obj: Any) -> Any:
    """Coerce numpy scalars/arrays for JSON serialization."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def save_checkpoint(path: str | Path, state: Mapping[str, Any], metadata: dict | None = None) -> None:
    """Save a torch/numpy state dict bundle with metadata.

    Args:
        path: Destination ``.pt`` file.
        state: Mapping of state dicts (e.g. ``{"model": ..., "optimizer": ...}``).
        metadata: Optional dict (stage, version, config snapshot, epoch).
    """
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": state, "metadata": metadata or {}}, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict:
    """Load a checkpoint bundle saved by :func:`save_checkpoint`.

    Args:
        path: Source ``.pt`` file.
        map_location: Torch map_location for tensors.

    Returns:
        Dict with ``"state"`` and ``"metadata"`` keys.
    """
    import torch

    return torch.load(path, map_location=map_location, weights_only=False)


def count_parameters(module: Any) -> int:
    """Count trainable parameters of a torch module.

    Args:
        module: Any ``nn.Module``.

    Returns:
        Number of parameters with ``requires_grad=True``.
    """
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def format_duration(seconds: float) -> str:
    """Format seconds as ``H:MM:SS``."""
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
