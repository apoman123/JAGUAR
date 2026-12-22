"""Configuration loading and dotted access for JAGUAR experiments.

Configs are YAML files merged left-to-right (later files override earlier
ones). ``configs/base.yaml`` carries shared defaults; each stage/eval config
overrides only the fields it cares about.

Example:
    >>> cfg = load_config("configs/base.yaml", "configs/stage_c.yaml")
    >>> cfg.get("model.predictor.num_heads")
    8
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

__all__ = ["Config", "load_config", "merge_dicts"]

_NO_DEFAULT = object()


class Config:
    """Dot-access wrapper around a nested mapping.

    Args:
        data: Nested mapping to wrap. Nested dicts become ``Config`` too.
    """

    def __init__(self, data: Mapping[str, Any]):
        object.__setattr__(self, "_data", dict(data))

    def __getattr__(self, key: str) -> Any:
        data = object.__getattribute__(self, "_data")
        if key not in data:
            raise AttributeError(f"config key not found: {key}")
        value = data[key]
        return Config(value) if isinstance(value, Mapping) else value

    def __setattr__(self, key: str, value: Any) -> None:
        object.__getattribute__(self, "_data")[key] = value

    def __contains__(self, key: str) -> bool:
        return key in object.__getattribute__(self, "_data")

    def get(self, dotted: str, default: Any = None) -> Any:
        """Return the value at a dotted key path, or ``default`` if absent.

        Args:
            dotted: Dot-separated key path, e.g. ``"train.lr"``.
            default: Value returned when the path does not exist.

        Returns:
            The resolved value (nested mappings stay plain dicts).
        """
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, dotted: str, value: Any) -> None:
        """Set a value at a dotted key path, creating intermediate dicts."""
        node = self._data
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    def to_dict(self) -> dict:
        """Return the underlying mapping (shallow copy)."""
        return dict(self._data)

    def __repr__(self) -> str:
        return f"Config({self._data!r})"


def merge_dicts(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict:
    """Deep-merge ``override`` onto ``base`` and return a new dict.

    Args:
        base: Base mapping (not mutated).
        override: Mapping whose values win; nested dicts are merged recursively.

    Returns:
        New merged dict.
    """
    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], Mapping) and isinstance(value, Mapping):
            out[key] = merge_dicts(out[key], value)
        else:
            out[key] = value
    return out


def load_config(*paths: str | Path) -> Config:
    """Load and deep-merge YAML config files in order.

    Args:
        *paths: YAML file paths; later files override earlier ones.

    Returns:
        Merged :class:`Config`.

    Raises:
        FileNotFoundError: If a path does not exist.
    """
    merged: dict = {}
    for path in paths:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"config not found: {path}")
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        merged = merge_dicts(merged, data)
    return Config(merged)
