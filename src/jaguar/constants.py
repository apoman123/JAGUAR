"""Canonical action-space constants (INTERFACES §2; proposal §4.1).

Torch-free single source of truth shared by the representation encoders and
the datasets. Values are part of the LocoMan/SONIC protocol contract:
78-dim action = 64-dim SONIC universal motion token + 14-dim finger commands
(LocoMan binary-hand protocol: 66-dim).
"""

from __future__ import annotations

__all__ = [
    "SONIC_DIM",
    "FINGER_DIM",
    "ACTION_DIM",
    "BINARY_HAND_DIM",
    "BINARY_ACTION_DIM",
    "CHUNK",
]

SONIC_DIM = 64       # universal whole-body motion token width
FINGER_DIM = 14      # dexterous-hand command width
ACTION_DIM = 78      # SONIC_DIM + FINGER_DIM
BINARY_HAND_DIM = 2  # LocoMan protocol: hand command binarized
BINARY_ACTION_DIM = SONIC_DIM + BINARY_HAND_DIM  # 66-dim binary-hand mode
CHUNK = 16           # action chunk horizon (1.6 s @ ~10 token/s)
