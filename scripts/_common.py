"""Shared CLI helpers for JAGUAR run scripts (parent-agent owned).

Run scripts live in ``scripts/`` and are invoked directly, e.g.
``python scripts/run_stage_c.py --mock``. This module provides the common
argparse scaffolding, config merge (base → stage → --set overrides), seed
handling, and makes ``src/`` importable without an editable install.
Not part of the installed package.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = REPO_ROOT / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

__all__ = ["REPO_ROOT", "base_parser", "finalize_cfg", "parse_value"]


def _parse_value(raw: str) -> Any:
    """Coerce a ``--set`` string value to bool/None/int/float/str.

    Args:
        raw: Raw value text after ``=``.

    Returns:
        Parsed Python value.
    """
    low = raw.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("null", "none"):
        return None
    for caster in (int, float):
        try:
            return caster(raw)
        except ValueError:
            continue
    return raw


def base_parser(
    description: str, default_configs: Sequence[str]
) -> argparse.ArgumentParser:
    """Build the standard JAGUAR CLI parser.

    Args:
        description: Script description (shown by ``--help``).
        default_configs: Config paths (repo-root-relative or absolute),
            merged left-to-right.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config", nargs="+", default=list(default_configs),
        help="YAML configs merged in order (default: %(default)s)",
    )
    parser.add_argument(
        "--mock", action="store_true",
        help="synthetic data + mock encoder/dynamics (pipeline check only; "
             "outputs are labeled MOCK — not research results)",
    )
    parser.add_argument("--ddp", action="store_true", help="launch torch DDP")
    parser.add_argument("--seed", type=int, default=None, help="override seed")
    parser.add_argument(
        "--set", action="append", nargs="*", default=[], metavar="KEY=VALUE",
        help="override dotted config keys (repeatable; multiple values per "
             "flag also accepted), e.g. --set training.lr=3e-4",
    )
    return parser


def finalize_cfg(args: argparse.Namespace) -> Any:
    """Resolve config paths, apply CLI overrides, merge, and seed.

    Args:
        args: Parsed arguments from :func:`base_parser`.

    Returns:
        Merged :class:`jaguar.config.Config` (seed already applied).
    """
    from jaguar.config import load_config
    from jaguar.utils import set_seed

    paths = []
    for entry in args.config:
        path = Path(entry)
        if not path.is_absolute() and not path.exists():
            path = REPO_ROOT / entry
        paths.append(str(path))
    cfg = load_config(*paths)

    if getattr(args, "mock", False):
        cfg.set("data.synthetic", True)
        cfg.set("representation.mock", True)
        cfg.set("eval.mock_dynamics", True)
    if getattr(args, "ddp", False):
        cfg.set("training.ddp", True)
    if getattr(args, "seed", None) is not None:
        cfg.set("seed", args.seed)
        cfg.set("training.seed", args.seed)
    # action="append" + nargs="*": 每次出現產生一個 list——flatten 讓
    # 重複的 --set 旗標累積而非互相覆蓋（pilot 教訓：6 個 --set 只剩最後一個）。
    for group in args.set or []:
        items = group if isinstance(group, (list, tuple)) else [group]
        for kv in items:
            key, sep, value = kv.partition("=")
            if not sep:
                raise SystemExit(f"--set expects KEY=VALUE, got {kv!r}")
            cfg.set(key.strip(), _parse_value(value.strip()))

    seed = cfg.get("seed", cfg.get("training.seed", 0)) or 0
    set_seed(int(seed))
    return cfg
