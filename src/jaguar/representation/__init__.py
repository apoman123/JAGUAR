"""Representation layer (proposal §4.1).

Frozen V-JEPA 2.1 visual encoder (with mock fallback) plus the proprioceptive
and action encoders shared by all three systems.
"""

from jaguar.representation.dinov3_backup import DinoV3BackupEncoder
from jaguar.representation.encoders import (
    CHUNK,
    FINGER_DIM,
    SONIC_DIM,
    ActionEncoder,
    ProprioEncoder,
)
from jaguar.representation.vjepa_encoder import MOCK_LABEL, MockVJEPA, VJEPAEncoder

__all__ = [
    "VJEPAEncoder",
    "MockVJEPA",
    "DinoV3BackupEncoder",
    "MOCK_LABEL",
    "ProprioEncoder",
    "ActionEncoder",
    "SONIC_DIM",
    "FINGER_DIM",
    "CHUNK",
]
