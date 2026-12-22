"""Test-time adaptation and self-improvement (proposal §4.5–§4.6, §5.5–§5.6).

Modules are torch-tolerant (lazy torch imports inside functions per
INTERFACES §0.3); pure-numpy logic is importable everywhere.
Integration-finalized exports.
"""

from jaguar.tta.advantage_distill import (
    AdvantageDistillation,
    assemble_advantage,
    recap_weights,
)
from jaguar.tta.gated_tta import (
    GatedTTA,
    ReplayBuffer,
    energy_gate_accept,
    has_lora,
    inject_lora,
    lora_parameters,
)

__all__ = [
    "GatedTTA",
    "ReplayBuffer",
    "energy_gate_accept",
    "inject_lora",
    "has_lora",
    "lora_parameters",
    "AdvantageDistillation",
    "assemble_advantage",
    "recap_weights",
]
