"""JAGUAR core models (proposal §4.2–§4.8, §5.2–§5.8).

Integration-finalized exports (plan P2.7). ``energy`` is torch-tolerant
(numpy mirrors always importable); the torch-dependent modules are exported
only when torch is importable — otherwise import submodules directly on a
torch-capable server.
"""

from jaguar.models.energy import (
    SpatialDecomposedEnergy,
    spatial_energy_np,
    vjepa2ac_l1_energy_np,
)

__all__ = [
    "SpatialDecomposedEnergy",
    "spatial_energy_np",
    "vjepa2ac_l1_energy_np",
]

try:  # environment-dependent: local dev boxes may lack torch
    import torch as _torch  # noqa: F401
except ImportError:
    _torch = None

if _torch is not None:
    from jaguar.models.discriminator import LatentDiscriminator
    from jaguar.models.flow_policy import FlowPolicyHead
    from jaguar.models.heads import FeasibilityHead, GroundingHead
    from jaguar.models.lgf import LatentGoalFlow
    from jaguar.models.predictor import (
        ActionConditionedPredictor,
        isotropic_gaussian_loss,
        multi_step_rollout_loss,
    )

    __all__ += [
        "ActionConditionedPredictor",
        "multi_step_rollout_loss",
        "isotropic_gaussian_loss",
        "FlowPolicyHead",
        "LatentGoalFlow",
        "LatentDiscriminator",
        "GroundingHead",
        "FeasibilityHead",
    ]
