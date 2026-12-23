"""JAGUAR modeling package — Hugging Face transformers conventions.

Integration-finalized exports (plan P10.7; INTERFACES §6). Layout per §6.1:
``configuration_jaguar.py`` (PretrainedConfig classes) + ``modeling_*.py``
(PreTrainedModel implementations; energy is the torch-tolerant exception,
§6.4). The energy numpy mirrors import without torch; every other export is
available only when torch (and hence transformers) is importable.

Contracts: INTERFACES.md §6 — class names, method signatures and return
shapes are unchanged from the §4 model contracts; only the organization
(package layout) and construction (config-first) migrated.
"""

from jaguar.modeling.modeling_energy import (
    SpatialDecomposedEnergy,
    spatial_energy_np,
    vjepa2ac_l1_energy_np,
)

__all__ = [
    "SpatialDecomposedEnergy",
    "spatial_energy_np",
    "vjepa2ac_l1_energy_np",
]

try:  # environment-dependent: numpy-only dev boxes lack torch
    import torch as _torch  # noqa: F401
except ImportError:
    _torch = None

if _torch is not None:
    from jaguar.modeling.configuration_jaguar import (
        JaguarActionEncoderConfig,
        JaguarConfig,
        JaguarDiscriminatorConfig,
        JaguarEnergyConfig,
        JaguarFeasibilityHeadConfig,
        JaguarFlowPolicyConfig,
        JaguarGroundingHeadConfig,
        JaguarLGFConfig,
        JaguarPredictorConfig,
        JaguarProprioEncoderConfig,
        jaguar_config_from_cfg,
    )
    from jaguar.modeling.modeling_discriminator import LatentDiscriminator
    from jaguar.modeling.modeling_encoders import ActionEncoder, ProprioEncoder
    from jaguar.modeling.modeling_flow_policy import FlowPolicyHead
    from jaguar.modeling.modeling_heads import FeasibilityHead, GroundingHead
    from jaguar.modeling.modeling_lgf import LatentGoalFlow
    from jaguar.modeling.modeling_predictor import (
        ActionConditionedPredictor,
        isotropic_gaussian_loss,
        multi_step_rollout_loss,
    )

    __all__ += [
        "JaguarActionEncoderConfig",
        "JaguarConfig",
        "JaguarDiscriminatorConfig",
        "JaguarEnergyConfig",
        "JaguarFeasibilityHeadConfig",
        "JaguarFlowPolicyConfig",
        "JaguarGroundingHeadConfig",
        "JaguarLGFConfig",
        "JaguarPredictorConfig",
        "JaguarProprioEncoderConfig",
        "jaguar_config_from_cfg",
        "LatentDiscriminator",
        "ActionEncoder",
        "ProprioEncoder",
        "FlowPolicyHead",
        "FeasibilityHead",
        "GroundingHead",
        "LatentGoalFlow",
        "ActionConditionedPredictor",
        "isotropic_gaussian_loss",
        "multi_step_rollout_loss",
    ]
