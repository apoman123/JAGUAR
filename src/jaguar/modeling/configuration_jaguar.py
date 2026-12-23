"""JAGUAR model configurations — Hugging Face transformers style.

Every JAGUAR model component owns a :class:`~transformers.PretrainedConfig`
subclass (``model_type`` registry key, keyword defaults, ``to_dict`` /
``from_dict`` round-trip, ``save_pretrained`` / ``from_pretrained``). The
composite :class:`JaguarConfig` aggregates all component configs so the full
system serializes as one ``config.json`` and rebuilds via
``JaguarConfig(**dict)`` / :meth:`~transformers.PretrainedConfig.from_dict`.

Design notes:
* Configs are plain data + validation; models read every hyperparameter from
  their config (no scattered constructor kwargs at call sites).
* :func:`jaguar_config_from_cfg` maps the project's YAML namespaces
  (``models.*`` — INTERFACES §3 / configs/base.yaml) onto the composite.
  Planner/TTA/representation namespaces are NOT model configs — they stay
  YAML-driven (the V-JEPA wrapper, planner and TTA are not PreTrainedModels).
* ``lgf.J``/``steps`` are sampling-time defaults carried in the LGF config;
  ``flow_policy.euler_steps`` lives in the planner namespace (not modeled).
* Energy is a functional module (no learnable parameters, torch-tolerant
  numpy mirror contract, INTERFACES §6.4) — its config exists for composite
  serialization only.
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Optional, Union

from transformers import PretrainedConfig

__all__ = [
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
]


class JaguarPredictorConfig(PretrainedConfig):
    """Action-conditioned latent predictor config (proposal §4.2, §5.2)."""

    model_type = "jaguar_predictor"

    def __init__(
        self,
        patch_dim: int = 384,
        num_patches: int = 576,
        action_dim: int = 78,
        proprio_dim: int = 256,
        feas_dim: int = 3,
        hidden: int = 512,
        depth: int = 6,
        heads: int = 8,
        M: int = 4,
        context_window: int = 3,
        horizon: int = 8,
        use_rope: bool = True,
        adaln: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if hidden % heads != 0:
            raise ValueError(f"hidden ({hidden}) must be divisible by heads ({heads})")
        if min(depth, M, context_window, horizon) < 1:
            raise ValueError("depth, M, context_window and horizon must be >= 1")
        self.patch_dim = int(patch_dim)
        self.num_patches = int(num_patches)
        self.action_dim = int(action_dim)
        self.proprio_dim = int(proprio_dim)
        self.feas_dim = int(feas_dim)
        self.hidden = int(hidden)
        self.depth = int(depth)
        self.heads = int(heads)
        self.M = int(M)
        self.context_window = int(context_window)
        self.horizon = int(horizon)
        self.use_rope = bool(use_rope)
        self.adaln = bool(adaln)


class JaguarEnergyConfig(PretrainedConfig):
    """Spatially decomposed risk-aware energy config (proposal §5.3).

    Energy is a functional module (no learnable parameters) — this config
    exists for composite serialization; the module keeps its kwargs API
    (INTERFACES §6.4). ``lam``/``mu``/``nu`` are 【目標】 placeholders pending
    pilot calibration (proposal §8.11 discipline).
    """

    model_type = "jaguar_energy"

    def __init__(
        self,
        lam: float = 1.0,
        mu: float = 1.0,
        nu: float = 1.0,
        dist: str = "l1",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.lam = float(lam)
        self.mu = float(mu)
        self.nu = float(nu)
        self.dist = str(dist)


class JaguarFlowPolicyConfig(PretrainedConfig):
    """Flow-matching action policy head config (proposal §4.4, §5.4(i))."""

    model_type = "jaguar_flow_policy"

    def __init__(
        self,
        action_dim: int = 78,
        chunk: int = 16,
        cond_dim: Optional[int] = None,
        hidden: int = 512,
        depth: int = 6,
        heads: int = 8,
        beta_s: float = 0.999,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if beta_s <= 0.0:
            raise ValueError(f"beta_s must be > 0, got {beta_s}")
        if hidden % heads != 0:
            raise ValueError(f"hidden ({hidden}) must be divisible by heads ({heads})")
        self.action_dim = int(action_dim)
        self.chunk = int(chunk)
        self.cond_dim = int(cond_dim) if cond_dim is not None else None
        self.hidden = int(hidden)
        self.depth = int(depth)
        self.heads = int(heads)
        self.beta_s = float(beta_s)


class JaguarLGFConfig(PretrainedConfig):
    """Latent Goal Flow config (proposal §4.8, §5.7).

    ``J``/``steps`` are sampling-time defaults: ``sample_goals`` falls back
    to them when called without explicit arguments.
    """

    model_type = "jaguar_lgf"

    def __init__(
        self,
        patch_dim: int = 384,
        num_patches: int = 576,
        subtask_dim: int = 256,
        env_dim: int = 64,
        hidden: int = 512,
        depth: int = 6,
        heads: int = 8,
        J: int = 8,
        steps: int = 8,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if hidden % heads != 0:
            raise ValueError(f"hidden ({hidden}) must be divisible by heads ({heads})")
        if min(J, steps) < 1:
            raise ValueError("J and steps must be >= 1")
        self.patch_dim = int(patch_dim)
        self.num_patches = int(num_patches)
        self.subtask_dim = int(subtask_dim)
        self.env_dim = int(env_dim)
        self.hidden = int(hidden)
        self.depth = int(depth)
        self.heads = int(heads)
        self.J = int(J)
        self.steps = int(steps)


class JaguarDiscriminatorConfig(PretrainedConfig):
    """RAG-5 latent discriminator config (proposal §7.2)."""

    model_type = "jaguar_discriminator"

    def __init__(
        self,
        patch_dim: int = 384,
        cond_dim: Optional[int] = None,
        hidden: int = 256,
        spectral_norm: bool = True,
        lgf_hidden: int = 512,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if hidden < 2:
            raise ValueError(f"hidden must be >= 2, got {hidden}")
        self.patch_dim = int(patch_dim)
        self.cond_dim = int(cond_dim) if cond_dim is not None else None
        self.hidden = int(hidden)
        self.spectral_norm = bool(spectral_norm)
        self.lgf_hidden = int(lgf_hidden)


class JaguarGroundingHeadConfig(PretrainedConfig):
    """Grounding head config — soft region masks Ω_r (proposal §4.6)."""

    model_type = "jaguar_grounding_head"

    def __init__(
        self,
        patch_dim: int = 384,
        num_patches: int = 576,
        text_dim: int = 256,
        hidden: int = 256,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.patch_dim = int(patch_dim)
        self.num_patches = int(num_patches)
        self.text_dim = int(text_dim)
        self.hidden = int(hidden)


class JaguarFeasibilityHeadConfig(PretrainedConfig):
    """Feasibility head config — J0 uplink (proposal §4.6/§4.7)."""

    model_type = "jaguar_feasibility_head"

    def __init__(
        self,
        state_dim: int = 64,
        hidden: int = 128,
        out_dim: int = 3,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.state_dim = int(state_dim)
        self.hidden = int(hidden)
        self.out_dim = int(out_dim)


class JaguarProprioEncoderConfig(PretrainedConfig):
    """Proprioception encoder config (proposal §4.1)."""

    model_type = "jaguar_proprio_encoder"

    def __init__(
        self,
        num_joints: int = 29,
        base_dim: int = 6,
        com_dim: int = 3,
        hidden: int = 256,
        out_dim: int = 256,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.num_joints = int(num_joints)
        self.base_dim = int(base_dim)
        self.com_dim = int(com_dim)
        self.hidden = int(hidden)
        self.out_dim = int(out_dim)


class JaguarActionEncoderConfig(PretrainedConfig):
    """Action encoder config (proposal §4.1; LocoMan 78=64+14 protocol)."""

    model_type = "jaguar_action_encoder"

    def __init__(
        self,
        sonic_dim: int = 64,
        finger_dim: int = 14,
        chunk: int = 16,
        out_dim: int = 256,
        locoman_binary_hand: bool = False,
        binary_hand_dim: int = 2,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.sonic_dim = int(sonic_dim)
        self.finger_dim = int(finger_dim)
        self.chunk = int(chunk)
        self.out_dim = int(out_dim)
        self.locoman_binary_hand = bool(locoman_binary_hand)
        self.binary_hand_dim = int(binary_hand_dim)


class JaguarConfig(PretrainedConfig):
    """Composite JAGUAR system config — all model components.

    Aggregates the nine component configs so the full system serializes as a
    single ``config.json`` (``to_dict``) and rebuilds from nested dicts
    (``__init__`` normalizes dict → config instance; ``from_dict`` therefore
    works unchanged). Component models are saved individually via their own
    ``save_pretrained``; this composite is the system-level spec.
    """

    model_type = "jaguar"

    # ClassVar: transformers v5 runs PretrainedConfig subclasses through
    # @dataclass — a plain annotated dict would be a field with mutable default.
    _COMPONENTS: ClassVar[Dict[str, type]] = {
        "predictor": JaguarPredictorConfig,
        "energy": JaguarEnergyConfig,
        "flow_policy": JaguarFlowPolicyConfig,
        "lgf": JaguarLGFConfig,
        "discriminator": JaguarDiscriminatorConfig,
        "grounding_head": JaguarGroundingHeadConfig,
        "feasibility_head": JaguarFeasibilityHeadConfig,
        "proprio_encoder": JaguarProprioEncoderConfig,
        "action_encoder": JaguarActionEncoderConfig,
    }

    def __init__(
        self,
        predictor: Union[None, Dict[str, Any], JaguarPredictorConfig] = None,
        energy: Union[None, Dict[str, Any], JaguarEnergyConfig] = None,
        flow_policy: Union[None, Dict[str, Any], JaguarFlowPolicyConfig] = None,
        lgf: Union[None, Dict[str, Any], JaguarLGFConfig] = None,
        discriminator: Union[None, Dict[str, Any], JaguarDiscriminatorConfig] = None,
        grounding_head: Union[None, Dict[str, Any], JaguarGroundingHeadConfig] = None,
        feasibility_head: Union[None, Dict[str, Any], JaguarFeasibilityHeadConfig] = None,
        proprio_encoder: Union[None, Dict[str, Any], JaguarProprioEncoderConfig] = None,
        action_encoder: Union[None, Dict[str, Any], JaguarActionEncoderConfig] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        values = {
            "predictor": predictor,
            "energy": energy,
            "flow_policy": flow_policy,
            "lgf": lgf,
            "discriminator": discriminator,
            "grounding_head": grounding_head,
            "feasibility_head": feasibility_head,
            "proprio_encoder": proprio_encoder,
            "action_encoder": action_encoder,
        }
        for name, cls in self._COMPONENTS.items():
            value = values[name]
            if value is None:
                value = cls()
            elif isinstance(value, dict):
                value = cls(**value)
            elif not isinstance(value, cls):
                raise TypeError(
                    f"{name}: expected {cls.__name__} or dict, got {type(value).__name__}"
                )
            setattr(self, name, value)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-safe dict (nested configs → nested dicts)."""
        out = super().to_dict()
        for name in self._COMPONENTS:
            out[name] = getattr(self, name).to_dict()
        return out


# YAML ``models.*`` keys read by :func:`jaguar_config_from_cfg` (INTERFACES
# §3 namespaces; keys absent from the YAML fall back to config defaults).
_COMPONENT_YAML_KEYS: Dict[str, List[str]] = {
    "predictor": [
        "patch_dim", "num_patches", "action_dim", "proprio_dim", "feas_dim",
        "hidden", "depth", "heads", "M", "context_window", "horizon",
        "use_rope", "adaln",
    ],
    "energy": ["lam", "mu", "nu", "dist"],
    "flow_policy": [
        "action_dim", "chunk", "cond_dim", "hidden", "depth", "heads", "beta_s",
    ],
    "lgf": [
        "patch_dim", "num_patches", "subtask_dim", "env_dim", "hidden",
        "depth", "heads", "J", "steps",
    ],
    "discriminator": [
        "patch_dim", "cond_dim", "hidden", "spectral_norm", "lgf_hidden",
    ],
    "grounding_head": ["patch_dim", "num_patches", "text_dim", "hidden"],
    "feasibility_head": ["state_dim", "hidden", "out_dim"],
    "proprio_encoder": ["num_joints", "base_dim", "com_dim", "hidden", "out_dim"],
    "action_encoder": [
        "sonic_dim", "finger_dim", "chunk", "out_dim",
        "locoman_binary_hand", "binary_hand_dim",
    ],
}


def jaguar_config_from_cfg(cfg: Any) -> JaguarConfig:
    """Map the YAML ``models.*`` namespaces onto a :class:`JaguarConfig`.

    Args:
        cfg: Merged project config supporting dotted ``get``
            (:class:`jaguar.config.Config`).

    Returns:
        Composite config; components fall back to their defaults for keys
        absent from the YAML.
    """
    components: Dict[str, Dict[str, Any]] = {}
    for name, keys in _COMPONENT_YAML_KEYS.items():
        kwargs: Dict[str, Any] = {}
        for key in keys:
            value = cfg.get(f"models.{name}.{key}", None)
            if value is not None:
                kwargs[key] = value
        components[name] = kwargs
    return JaguarConfig(**components)
