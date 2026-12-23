"""JAGUAR proprioception & action encoders — transformers-style modeling.

W4 refactor (INTERFACES §6): migrated from ``jaguar.representation.encoders``
into the ``jaguar.modeling`` package. Class names, forward signatures and
return shapes are unchanged (INTERFACES §4.1); construction migrates to
config-first (:class:`~jaguar.modeling.configuration_jaguar.JaguarProprioEncoderConfig`
/ :class:`~jaguar.modeling.configuration_jaguar.JaguarActionEncoderConfig`,
INTERFACES §6.2–§6.3). Legacy keyword construction is still accepted so
shim-era call sites (e.g. ``training/stage_c_j1.py``) keep working
(INTERFACES §6.1).

- :class:`ProprioEncoder`: shallow MLP over proprioceptive state (joint
  positions/velocities, base pose, CoM estimate from SONIC tracker internal
  state) → ``u_t`` (proposal §4.1). Input width arithmetic
  ``in_dim = 2*num_joints + base_dim + com_dim`` (67 by default) is
  unchanged.
- :class:`ActionEncoder`: SONIC whole-body token space — 78-dim =
  64-dim motion token + 14-dim finger (full interface). The LocoMan
  protocol simplifies the hand command to binary (closed-loop linkage
  switch), collapsing the finger section to ``BINARY_HAND_DIM`` channels
  (66-dim). Chunk granularity: H=16 tokens @ ~10 token/s = 1.6s (§4.1).

動作空間常數（SONIC_DIM / FINGER_DIM / CHUNK / BINARY_HAND_DIM）自
:mod:`jaguar.constants` import——該模块是 torch-free 的唯一 source of truth
（INTERFACES §7.4），本模块不得重新定義。

Interface contract: INTERFACES.md §4.1 (shapes/signatures) + §6 (modeling).
Torch-gated tests: ``tests/test_encoders.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional, Union

import torch
import torch.nn as nn
from transformers import PreTrainedModel, PretrainedConfig

from jaguar.constants import BINARY_HAND_DIM, CHUNK, FINGER_DIM, SONIC_DIM
from jaguar.modeling.configuration_jaguar import (
    JaguarActionEncoderConfig,
    JaguarProprioEncoderConfig,
)

__all__ = ["ProprioEncoder", "ActionEncoder"]

# canonical 常數錨點（INTERFACES §7.4：jaguar.constants 為唯一 source）——
# legacy/None 构造路徑以這些常數填補缺省 key（與 config 類別預設一致）。
_ACTION_DEFAULTS: dict = {
    "sonic_dim": SONIC_DIM,
    "finger_dim": FINGER_DIM,
    "chunk": CHUNK,
    "binary_hand_dim": BINARY_HAND_DIM,
}


def _resolve_config(
    config_cls: type,
    config: Optional[Union[Any, Mapping[str, Any]]],
    overrides: Mapping[str, Any],
    defaults: Optional[Mapping[str, Any]] = None,
) -> PretrainedConfig:
    """Normalize constructor input into a config instance.

    支援三種构造方式（INTERFACES §6.1/§6.3）：

    1. ``XxxModel(config_instance)`` — transformers 慣例（primary path）；
    2. ``XxxModel(mapping)`` — dict 展開為 config；
    3. ``XxxModel(**kwargs)`` — legacy kwargs 构造，保留給 shim 時代的
       呼叫端向後兼容（§6.1；例如 ``training/stage_c_j1.py``）。

    Args:
        config_cls: Config class to instantiate
            (e.g. :class:`JaguarProprioEncoderConfig`).
        config: Config instance, mapping, or None.
        overrides: Legacy keyword arguments folded into the config.
        defaults: Optional canonical defaults merged before ``config`` and
            ``overrides`` (anchors the legacy path to ``jaguar.constants``).

    Returns:
        A ``config_cls`` instance.

    Raises:
        TypeError: If ``config`` is neither an instance of ``config_cls``,
            a mapping, nor None.
        ValueError: If both a config instance and keyword overrides are
            given.
    """
    if isinstance(config, config_cls):
        if overrides:
            raise ValueError(
                f"{config_cls.__name__}: pass either a config instance or "
                "legacy keyword overrides, not both"
            )
        return config
    base: dict = dict(defaults) if defaults else {}
    if config is not None:
        if not isinstance(config, Mapping):
            raise TypeError(
                f"config must be a {config_cls.__name__} or mapping, "
                f"got {type(config).__name__}"
            )
        base.update(config)
    base.update(overrides)
    return config_cls(**base)


class ProprioEncoder(PreTrainedModel):
    """Encode proprioceptive state ``p_t`` to ``u_t`` with a shallow MLP.

    输入寬度算術不变（INTERFACES §4.1）：
    ``in_dim = 2*num_joints + base_dim + com_dim``（預設 2*29+6+3 = 67）。

    构造慣例（INTERFACES §6.3，config-first）::

        ProprioEncoder(JaguarProprioEncoderConfig(num_joints=29, ...))

    Legacy keyword construction (``ProprioEncoder(num_joints=29, ...)``) is
    still accepted for backward compatibility (INTERFACES §6.1).

    Args:
        config: :class:`JaguarProprioEncoderConfig` instance (or mapping);
            when None, the config is built from ``overrides``.
        **overrides: Legacy keyword fields folded into the config
            (``num_joints``, ``base_dim``, ``com_dim``, ``hidden``,
            ``out_dim``).
    """

    config_class = JaguarProprioEncoderConfig

    def __init__(
        self,
        config: Optional[Union[JaguarProprioEncoderConfig, Mapping[str, Any]]] = None,
        **overrides: Any,
    ) -> None:
        resolved = _resolve_config(JaguarProprioEncoderConfig, config, overrides)
        super().__init__(resolved)
        in_dim = 2 * resolved.num_joints + resolved.base_dim + resolved.com_dim
        # 保留重構前的公開屬性（duck-typing 向後兼容）
        self.out_dim = resolved.out_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, resolved.hidden),
            nn.GELU(),
            nn.Linear(resolved.hidden, resolved.hidden),
            nn.GELU(),
            nn.Linear(resolved.hidden, resolved.out_dim),
        )
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        """Preserve PyTorch default initialization (pre-refactor parity).

        保留 ``nn.Linear`` 构造子預設初始化分佈（kaiming uniform），而非
        library -wide 的 ``normal_(0, initializer_range)``，使數值行為与
        重構前一致（INTERFACES §6.3）。
        """
        if isinstance(module, nn.Linear):
            module.reset_parameters()

    def forward(
        self,
        joints_pos: torch.Tensor,
        joints_vel: torch.Tensor,
        base_pose: torch.Tensor,
        com: torch.Tensor,
    ) -> torch.Tensor:
        """Encode proprioceptive state.

        Args:
            joints_pos: ``(B, num_joints)`` joint positions.
            joints_vel: ``(B, num_joints)`` joint velocities.
            base_pose: ``(B, base_dim)`` base pose.
            com: ``(B, com_dim)`` CoM estimate.

        Returns:
            ``(B, out_dim)`` proprioceptive embedding ``u_t``.
        """
        x = torch.cat([joints_pos, joints_vel, base_pose, com], dim=-1)
        return self.net(x)


class ActionEncoder(PreTrainedModel):
    """Encode SONIC whole-body action tokens per chunk step.

    Action width arithmetic is unchanged (INTERFACES §4.1/§2, §7.4)：

    - full interface: ``action_dim = SONIC_DIM + FINGER_DIM = 78``；
    - LocoMan binary-hand protocol: ``action_dim = SONIC_DIM +
      BINARY_HAND_DIM = 66``（hand 指令二值化 ∈ {0,1}，SONIC 前綴寬度不变）。

    构造慣例（INTERFACES §6.3，config-first）::

        ActionEncoder(JaguarActionEncoderConfig(locoman_binary_hand=True))

    Legacy keyword construction is still accepted (§6.1 shim compatibility；
    ``training/stage_c_j1.py`` 以 kwargs 构造 ``ProprioEncoder``，同一機制)。

    Args:
        config: :class:`JaguarActionEncoderConfig` instance (or mapping);
            when None, the config is built from ``overrides`` anchored to
            the canonical ``jaguar.constants`` defaults.
        **overrides: Legacy keyword fields folded into the config
            (``sonic_dim``, ``finger_dim``, ``chunk``, ``out_dim``,
            ``locoman_binary_hand``, ``binary_hand_dim``).
    """

    config_class = JaguarActionEncoderConfig

    def __init__(
        self,
        config: Optional[Union[JaguarActionEncoderConfig, Mapping[str, Any]]] = None,
        **overrides: Any,
    ) -> None:
        resolved = _resolve_config(
            JaguarActionEncoderConfig, config, overrides, defaults=_ACTION_DEFAULTS
        )
        super().__init__(resolved)
        # 保留重構前的公開屬性（duck-typing 向後兼容）
        self.sonic_dim = resolved.sonic_dim
        self.finger_dim = resolved.finger_dim
        self.chunk = resolved.chunk
        self.out_dim = resolved.out_dim
        self.locoman_binary_hand = resolved.locoman_binary_hand
        self.binary_hand_dim = resolved.binary_hand_dim
        self.action_dim = resolved.sonic_dim + (
            resolved.binary_hand_dim if resolved.locoman_binary_hand
            else resolved.finger_dim
        )
        self.embed = nn.Sequential(
            nn.Linear(self.action_dim, resolved.out_dim), nn.LayerNorm(resolved.out_dim)
        )
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        """Preserve PyTorch default initialization (pre-refactor parity).

        保留 ``nn.Linear`` 构造子預設初始化；``nn.LayerNorm`` 由 nn 构造子
        預設（weight=1, bias=0），與重構前一致（INTERFACES §6.3）。
        """
        if isinstance(module, nn.Linear):
            module.reset_parameters()

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        """Embed per-step action tokens of a chunk.

        Args:
            actions: ``(B, H, action_dim)`` token chunk — 78-dim full
                interface, or 66-dim under the LocoMan binary-hand protocol
                (hand command columns binarized to {0,1}, SONIC prefix
                width identical).

        Returns:
            ``(B, H, out_dim)`` embeddings.
        """
        return self.embed(actions)