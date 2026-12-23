"""JAGUAR grounding & feasibility heads — transformers-style modeling.

W4 refactor (INTERFACES §6): migrated from ``jaguar.models.heads`` into the
``jaguar.modeling`` package. Class names, forward signatures and return
shapes are unchanged (INTERFACES §4.6); construction migrates to config-first
(:class:`~jaguar.modeling.configuration_jaguar.JaguarGroundingHeadConfig` /
:class:`~jaguar.modeling.configuration_jaguar.JaguarFeasibilityHeadConfig`,
INTERFACES §6.2–§6.3). Legacy keyword construction is still accepted so
shim-era call sites keep working (INTERFACES §6.1).

- :class:`GroundingHead` (proposal §4.3, §4.8, §5.7): the J2 VLM decomposer
  anchors sub-task nouns to patch regions of the frozen V-JEPA latent grid
  (e.g. "cup" → table region). Noun embeddings (VLM text encoder) act as
  cross-attention queries over patch tokens; the softmax over patches yields
  soft region masks Ω_r consumed by the spatially decomposed energy
  (§4.2/§5.3) and the Verify–Repair residual signal (§5.7).
- :class:`FeasibilityHead` (proposal §4.7, §5.8): the J0 uplink. A shallow
  MLP over SONIC tracker internal state (CoM / support polygon,
  commanded-vs-executed token deviation, pelvis height/posture) predicts the
  feasibility report
  ``m_t = [balance_margin, envelope_shortfall, tracking_error]`` at ~10 Hz,
  supervised from tracker internal state without modifying the tracker
  itself (Stage C, plan P6.4). The uplink feeds the J1 predictor context,
  the energy feasibility term (§5.3 term 3) and the J2 verifier summary.
  Safety reflex (margin < δ_min → <50 ms stabilization) lives in the J0
  runtime, not in this module.

Interface contract: INTERFACES.md §4.6 (shapes/signatures) + §6 (modeling).
Torch-gated tests: ``tests/test_heads.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional, Union

import torch
import torch.nn as nn
from transformers import PreTrainedModel, PretrainedConfig

from jaguar.modeling.configuration_jaguar import (
    JaguarFeasibilityHeadConfig,
    JaguarGroundingHeadConfig,
)

__all__ = ["GroundingHead", "FeasibilityHead"]


def _pick_num_heads(hidden: int, preferred: int = 4) -> int:
    """Largest divisor of ``hidden`` that is ``<= preferred`` (fallback 1).

    Keeps ``nn.MultiheadAttention`` happy for arbitrary hidden widths while
    preserving the contracted behavior — the internal head-count derivation
    is unchanged from the pre-refactor implementation (INTERFACES §4.6).

    Args:
        hidden: Embedding width that must be divisible by the head count.
        preferred: Preferred head count when divisible.

    Returns:
        A head count dividing ``hidden``.
    """
    for h in range(min(preferred, hidden), 0, -1):
        if hidden % h == 0:
            return h
    return 1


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
       呼叫端向後兼容（§6.1）。

    Args:
        config_cls: Config class to instantiate
            (e.g. :class:`JaguarGroundingHeadConfig`).
        config: Config instance, mapping, or None.
        overrides: Legacy keyword arguments folded into the config.
        defaults: Optional canonical defaults merged before ``config`` and
            ``overrides`` (encoders use this to anchor to
            ``jaguar.constants``, INTERFACES §7.4).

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


class GroundingHead(PreTrainedModel):
    """Ground sub-task noun embeddings to patch regions (soft masks Ω_r).

    Cross-attention with noun embeddings as queries and patch tokens as
    keys/values; the attention weights are softmaxed over patches and
    returned directly as soft region weights (proposal §4.3: "cup" → table
    region; §5.7: grounding maps nouns to patch regions {Ω_r}). Each noun's
    mask sums to 1 over the P patches; normalization across regions
    (Σ_r ω_r=1) is the caller's responsibility (INTERFACES.md §4.2).

    构造慣例（INTERFACES §6.3，config-first）::

        GroundingHead(JaguarGroundingHeadConfig(patch_dim=384, ...))

    Legacy keyword construction (``GroundingHead(patch_dim=384, ...)``) is
    still accepted for backward compatibility with shim-era call sites
    (INTERFACES §6.1).

    Args:
        config: :class:`JaguarGroundingHeadConfig` instance (or mapping);
            when None, the config is built from ``overrides``.
        **overrides: Legacy keyword fields folded into the config
            (``patch_dim``, ``num_patches``, ``text_dim``, ``hidden``).
    """

    config_class = JaguarGroundingHeadConfig

    def __init__(
        self,
        config: Optional[Union[JaguarGroundingHeadConfig, Mapping[str, Any]]] = None,
        **overrides: Any,
    ) -> None:
        resolved = _resolve_config(JaguarGroundingHeadConfig, config, overrides)
        super().__init__(resolved)
        # 保留重構前的公開屬性（duck-typing 向後兼容）
        self.patch_dim = resolved.patch_dim
        self.num_patches = resolved.num_patches
        self.text_dim = resolved.text_dim
        self.hidden = resolved.hidden
        self.query_proj = nn.Linear(resolved.text_dim, resolved.hidden)
        self.key_proj = nn.Linear(resolved.patch_dim, resolved.hidden)
        self.attn = nn.MultiheadAttention(
            embed_dim=resolved.hidden,
            num_heads=_pick_num_heads(resolved.hidden),
            dropout=0.0,
            batch_first=True,
        )
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        """Preserve PyTorch default initialization (pre-refactor parity).

        重構前的實作倚賴 ``nn.Linear`` / ``nn.MultiheadAttention`` 的构造子預設
        初始化；此處保留相同分佈（而非 library -wide 的
        ``normal_(0, initializer_range)``），使數值行為不变（§6.3）。
        """
        if isinstance(module, nn.Linear):
            module.reset_parameters()
        elif isinstance(module, nn.MultiheadAttention):
            module._reset_parameters()

    def forward(
        self,
        noun_embs: torch.Tensor,
        patch_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Compute soft region masks for each sub-task noun.

        Args:
            noun_embs: ``(B, n, text_dim)`` noun embeddings from the VLM text
                encoder (one row per grounded noun of the sub-task).
            patch_tokens: ``(B, P, patch_dim)`` patch tokens ``z_t`` from the
                frozen V-JEPA encoder.

        Returns:
            ``(B, n, P)`` attention weights: softmax over patches per noun —
            soft region masks Ω_r (non-negative, head-averaged, sum to 1
            along ``P``).

        Raises:
            ValueError: On non-3-D inputs or a batch-dim mismatch.
        """
        if noun_embs.dim() != 3 or patch_tokens.dim() != 3:
            raise ValueError(
                "noun_embs and patch_tokens must be 3-D "
                f"(B, n, text_dim) / (B, P, patch_dim); got "
                f"{tuple(noun_embs.shape)} and {tuple(patch_tokens.shape)}"
            )
        if noun_embs.shape[0] != patch_tokens.shape[0]:
            raise ValueError(
                "batch dim mismatch: noun_embs B="
                f"{noun_embs.shape[0]} vs patch_tokens B={patch_tokens.shape[0]}"
            )
        queries = self.query_proj(noun_embs)  # (B, n, hidden)
        keys = self.key_proj(patch_tokens)  # (B, P, hidden)
        # need_weights=True + average_attn_weights=True (default) →
        # (B, n, P) head-averaged attention weights, softmaxed over patches.
        _, weights = self.attn(queries, keys, keys, need_weights=True)
        return weights


class FeasibilityHead(PreTrainedModel):
    """J0 feasibility uplink: tracker state → [margin, envelope, tracking] (B,3).

    Shallow MLP mapping SONIC tracker internal state to the feasibility
    report ``m_t = (margin_t, env_t, err_t)`` of proposal §5.8:

    - ``balance_margin``: normalized distance from CoM to the support-polygon
      boundary (``dist(CoM, ∂Support) / scale``);
    - ``envelope_shortfall``: reachability shortfall of the workspace envelope
      under the current posture (squat/kneel/crawl change the envelope —
      SONIC supports pelvis heights 0.3–0.8 m);
    - ``tracking_error``: ‖commanded token − executed token‖ budget (what the
      SONIC critically-damped spring filtered out, §4.7).

    Supervised from tracker internal state at ~10 Hz during training
    (Stage C, plan P6.4); the tracker itself is not modified (§4.7). At
    inference the output feeds the J1 predictor context, the energy
    feasibility term (§5.3) and the J2 verifier summary. Exact supervise
    field names pending server-side SONIC inspection (plan Risk R2).

    构造慣例（INTERFACES §6.3，config-first）::

        FeasibilityHead(JaguarFeasibilityHeadConfig(state_dim=64, ...))

    Legacy keyword construction is still accepted (§6.1 shim compatibility).

    Args:
        config: :class:`JaguarFeasibilityHeadConfig` instance (or mapping);
            when None, the config is built from ``overrides``.
        **overrides: Legacy keyword fields folded into the config
            (``state_dim``, ``hidden``, ``out_dim``).
    """

    config_class = JaguarFeasibilityHeadConfig

    def __init__(
        self,
        config: Optional[Union[JaguarFeasibilityHeadConfig, Mapping[str, Any]]] = None,
        **overrides: Any,
    ) -> None:
        resolved = _resolve_config(JaguarFeasibilityHeadConfig, config, overrides)
        super().__init__(resolved)
        # 保留重構前的公開屬性（duck-typing 向後兼容）
        self.state_dim = resolved.state_dim
        self.hidden = resolved.hidden
        self.out_dim = resolved.out_dim
        self.net = nn.Sequential(
            nn.Linear(resolved.state_dim, resolved.hidden),
            nn.GELU(),
            nn.Linear(resolved.hidden, resolved.out_dim),
        )
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        """Preserve PyTorch default initialization (pre-refactor parity).

        同 :meth:`GroundingHead._init_weights`：保留 ``nn.Linear`` 构造子預設
        初始化分佈，使數值行為与重構前一致（§6.3）。
        """
        if isinstance(module, nn.Linear):
            module.reset_parameters()

    def forward(self, tracker_state: torch.Tensor) -> torch.Tensor:
        """Predict the feasibility report from tracker internal state.

        Args:
            tracker_state: ``(B, state_dim)`` SONIC tracker internal state
                (CoM/support polygon, command-vs-execution deviation, pelvis
                height/posture; field layout pending Risk R2).

        Returns:
            ``(B, out_dim)`` feasibility report
            ``[balance_margin, envelope_shortfall, tracking_error]``.

        Raises:
            ValueError: If ``tracker_state`` is not 2-D.
        """
        if tracker_state.dim() != 2:
            raise ValueError(
                f"tracker_state must be (B, state_dim); got {tuple(tracker_state.shape)}"
            )
        return self.net(tracker_state)