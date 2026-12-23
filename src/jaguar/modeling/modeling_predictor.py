"""J1-A: action-conditioned latent dynamics predictor — transformers style.

W4  refactor of ``jaguar.models.predictor`` (INTERFACES §6):
:class:`ActionConditionedPredictor` now follows HuggingFace transformers
conventions (§6.3):

* Construction: ``ActionConditionedPredictor(config: JaguarPredictorConfig)``
  — config 為第一位置參數，不再收散落 kwargs；超參數驗證
  （hidden % heads、正值檢查）已迁入 config constructor
  （``configuration_jaguar.py``，landed）。
* Custom initialization (adaLN-zero modulation、frame embedding、RoPE
  frequency tables) lives in :meth:`ActionConditionedPredictor._init_weights`,
  driven by the ``super().__init__(config)`` + ``self.post_init()`` pattern.
* ``save_pretrained`` / ``from_pretrained`` work via inheritance
  (``config_class`` declared; no Auto registration needed, §6.3).

The §4.1 contract is **unchanged**: ``forward`` / ``rollout`` /
``ensemble_variance`` signatures and return shapes match the legacy
implementation exactly, and the module-level losses
(:func:`multi_step_rollout_loss`, :func:`isotropic_gaussian_loss`) are
verbatim. The architecture is likewise unchanged: a shared transformer
backbone over V-JEPA patch tokens (RoPE positional encoding, context window
W) with M independent prediction heads and AdaLN conditioning of future
actions / proprio / feasibility signals (proposal §4.2, §5.2). The
multi-step rollout follows §5.2 with stop-gradient between steps
(``ŷ_{t+k+1} = P(sg(ŷ_{t+k}), a_{t+k})``, rolling from k=2); the ensemble
variance across M heads is the N3 risk signal consumed by the energy
function (§4.3/§5.3).

Design notes (contract-driven choices, recorded for integration):
- ``depth`` is split between a context-encoder stack and a per-step decoder
  stack (each ≥ 1 block); the backbone is shared across all M heads and all
  K steps ("共享骨幹", §4.2).
- ``rollout`` receives a single frame ``z0``; the W-frame context window is
  initialized by replicating ``z0`` (during training, ``forward`` receives
  the true window). After each step the head-mean prediction is appended to
  the window, detached — the §5.2 stop-gradient recursion.
- ``log_sigma`` is one shared isotropic-scale head (LeWAM-style anti-collapse
  constraint, §5.2), shared across the M heads (INTERFACES §4.1 shape
  ``(B, K, P, d)``).
- ``use_rope=False`` disables rotary embeddings; ``adaln=False`` replaces
  AdaLN modulation with additive conditioning (ablation switches, §8.7 style).
- RoPE cos/sin tables are deterministic non-persistent buffers: declared in
  ``__init__`` (shape/device), filled by ``_init_weights`` — they are
  recomputed on every construction and never enter the state dict.
"""

from __future__ import annotations

from torch import nn
import torch
import torch.nn.functional as F
from transformers import PreTrainedModel

from jaguar.modeling.configuration_jaguar import JaguarPredictorConfig

__all__ = [
    "ActionConditionedPredictor",
    "isotropic_gaussian_loss",
    "multi_step_rollout_loss",
]

_ROPE_BASE = 10000.0


def _rope_apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary positional embeddings to attention heads.

    Args:
        x: Head tensor, shape ``(B, H, L, head_dim)``.
        cos: Cosine table for the token positions, ``(L, head_dim // 2)``.
        sin: Sine table for the token positions, ``(L, head_dim // 2)``.

    Returns:
        Rotated tensor with the same shape as ``x``. An odd trailing dimension
        is passed through unrotated.
    """
    head_dim = x.shape[-1]
    half = head_dim // 2
    if half == 0:
        return x
    length = x.shape[-2]
    c = cos[:length].to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin[:length].to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    out = torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
    rest = x[..., 2 * half :]
    if rest.shape[-1] > 0:
        out = torch.cat([out, rest], dim=-1)
    return out


def _rope_tables(num_patches: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the deterministic RoPE cos/sin frequency tables (proposal §4.2).

    Args:
        num_patches: Number of patch positions ``P``.
        head_dim: Attention head dimension.

    Returns:
        ``(cos, sin)`` tables of shape ``(num_patches, head_dim // 2)``,
        float32. An odd head dimension yields zero-width tables (the rotary
        application then passes tokens through unrotated).
    """
    half = head_dim // 2
    if half == 0:
        empty = torch.zeros(num_patches, 0)
        return empty, empty.clone()
    inv_freq = 1.0 / (
        _ROPE_BASE
        ** (torch.arange(0, 2 * half, 2, dtype=torch.float32) / max(head_dim, 2))
    )
    positions = torch.arange(num_patches, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


class _TransformerBlock(nn.Module):
    """Pre-norm transformer block: self-attn (+ optional cross-attn) + FFN.

    Optional adaLN conditioning (DiT-style; §4.2: AdaLN averages best in the
    JEPA-WM study) modulates the self-attn and FFN sub-layers from a
    conditioning vector ``cond``. The modulation projection is
    zero-initialized by the owning model's ``_init_weights`` (adaLN-zero,
    transformers convention, INTERFACES §6.3), so blocks start as identities
    and conditioning strength is learned.

    Args:
        hidden: Model width.
        heads: Number of attention heads.
        adaln: Whether to enable adaLN modulation.
        ffn_mult: FFN expansion factor.
    """

    def __init__(self, hidden: int, heads: int, adaln: bool, ffn_mult: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.adaln = adaln
        self.ln_self = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.out_proj = nn.Linear(hidden, hidden)
        self.ln_cross = nn.LayerNorm(hidden)
        self.cross_q = nn.Linear(hidden, hidden)
        self.cross_kv = nn.Linear(hidden, 2 * hidden)
        self.cross_out = nn.Linear(hidden, hidden)
        self.ln_ffn = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, ffn_mult * hidden),
            nn.GELU(),
            nn.Linear(ffn_mult * hidden, hidden),
        )
        if adaln:
            # 權重初始化（zero-init）統一交給 ActionConditionedPredictor.
            # _init_weights 处理（transformers 慣例，INTERFACES §6.3）。
            # transformers v5 的 smart_apply 只拜訪葉模块——在 ada_lin 上打
            # 標記，讓 _init_weights 在造訪該 Linear 時辨識並 zero-init。
            self.ada_lin = nn.Linear(hidden, 6 * hidden)
            self.ada_lin._jaguar_zero_init = True

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor | None = None,
        cond: torch.Tensor | None = None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        memory_rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run one transformer block.

        Args:
            x: Token sequence, ``(B, L, hidden)``.
            memory: Optional cross-attention memory, ``(B, L_mem, hidden)``.
            cond: Optional adaLN conditioning vector, ``(B, hidden)``.
            rope: ``(cos, sin)`` position tables for ``x`` tokens.
            memory_rope: ``(cos, sin)`` position tables for ``memory`` tokens.

        Returns:
            Updated token sequence, ``(B, L, hidden)``.
        """
        batch, length, _ = x.shape
        mods = None
        if self.adaln and cond is not None:
            mods = self.ada_lin(cond).chunk(6, dim=-1)  # shift/scale/gate × 2 sub-layers
        h = self.ln_self(x)
        if mods is not None:
            h = h * (1.0 + mods[1].unsqueeze(1)) + mods[0].unsqueeze(1)
        qkv = self.qkv(h).view(batch, length, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each (B, heads, L, head_dim)
        if rope is not None:
            q = _rope_apply(q, rope[0], rope[1])
            k = _rope_apply(k, rope[0], rope[1])
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(batch, length, self.heads * self.head_dim)
        upd = self.out_proj(attn)
        x = x + (mods[2].unsqueeze(1) * upd if mods is not None else upd)

        if memory is not None:
            h2 = self.ln_cross(x)
            mem_len = memory.shape[1]
            q2 = self.cross_q(h2).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
            kv = (
                self.cross_kv(memory)
                .view(batch, mem_len, 2, self.heads, self.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            k2, v2 = kv.unbind(0)
            if rope is not None:
                q2 = _rope_apply(q2, rope[0], rope[1])
            if memory_rope is not None:
                k2 = _rope_apply(k2, memory_rope[0], memory_rope[1])
            attn2 = F.scaled_dot_product_attention(q2, k2, v2)
            x = x + self.cross_out(attn2.transpose(1, 2).reshape(batch, length, -1))

        h3 = self.ln_ffn(x)
        if mods is not None:
            h3 = h3 * (1.0 + mods[4].unsqueeze(1)) + mods[3].unsqueeze(1)
        ffn_upd = self.ffn(h3)
        x = x + (mods[5].unsqueeze(1) * ffn_upd if mods is not None else ffn_upd)
        return x


def _align_steps(x: torch.Tensor, steps: int, name: str) -> torch.Tensor:
    """Cycle or truncate a ``(B, T, F)`` sequence to exactly ``steps`` steps.

    Args:
        x: Sequence tensor, ``(B, T, F)`` with ``T >= 1``.
        steps: Required sequence length (>= 1).
        name: Parameter name used in error messages.

    Returns:
        Tensor of shape ``(B, steps, F)``.

    Raises:
        ValueError: If ``x`` is not 3-dimensional.
    """
    if x.dim() != 3:
        raise ValueError(f"{name} must be 3-dimensional (B, T, F), got {tuple(x.shape)}")
    length = x.shape[1]
    if length < 1:
        raise ValueError(f"{name} must have at least one step")
    if length == steps:
        return x
    if length > steps:
        return x[:, :steps]
    repeats = -(-steps // length)  # ceiling division
    return x.repeat(1, repeats, 1)[:, :steps]


class ActionConditionedPredictor(PreTrainedModel):
    """Action-conditioned latent dynamics predictor (J1-A, proposal §4.2, §5.2).

    Transformers-style construction (INTERFACES §6.3): the single constructor
    argument is a :class:`~jaguar.modeling.configuration_jaguar.JaguarPredictorConfig`;
    hyperparameter validation happens in the config. Custom weight
    initialization is centralized in :meth:`_init_weights`.

    Shared transformer backbone over patch latents with:
    - context window ``W`` frames of patch tokens (frame embeddings + RoPE),
    - per-step AdaLN conditioning from ``[action; proprio; feas]`` (§5.2
      ``b_{t:t+k}, m_{t:t+k}`` inputs),
    - M independent prediction heads sharing the backbone (N3 ensemble, §4.2),
    - a shared isotropic ``log_sigma`` head (LeWAM anti-collapse constraint),
    - shallow proprio-future regressors (CoM trajectory, base velocity).

    Args:
        config: Predictor configuration. Fields consumed (defaults per
            INTERFACES §2): ``patch_dim`` (384), ``num_patches`` (576),
            ``action_dim`` (78), ``proprio_dim`` (256), ``feas_dim`` (3),
            ``hidden`` (512), ``depth`` (6, split between context encoder and
            per-step decoder stacks), ``heads`` (8), ``M`` (4),
            ``context_window`` (3), ``horizon`` (8), ``use_rope`` (True),
            ``adaln`` (True).

    Raises:
        TypeError: If ``config`` is not a :class:`PreTrainedModel` config.
        ValueError: If config hyperparameters are invalid (raised by the
            config constructor, e.g. ``hidden`` not divisible by ``heads``).
    """

    config_class = JaguarPredictorConfig

    def __init__(self, config: JaguarPredictorConfig) -> None:
        super().__init__(config)
        cfg = config
        hidden = cfg.hidden
        heads = cfg.heads
        self.head_dim = hidden // heads

        n_ctx = max(1, cfg.depth // 2)
        n_dec = max(1, cfg.depth - n_ctx)
        self.in_proj = nn.Linear(cfg.patch_dim, hidden)
        self.frame_emb = nn.Parameter(torch.zeros(cfg.context_window, hidden))
        self.cond_mlp = nn.Sequential(
            nn.Linear(cfg.action_dim + cfg.proprio_dim + cfg.feas_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.ctx_blocks = nn.ModuleList(
            [
                _TransformerBlock(hidden, heads, adaln=False)
                for _ in range(n_ctx)
            ]
        )
        self.dec_blocks = nn.ModuleList(
            [
                _TransformerBlock(hidden, heads, adaln=cfg.adaln)
                for _ in range(n_dec)
            ]
        )
        # M 個獨立預測頭共享骨幹（§4.2）。
        self.pred_heads = nn.ModuleList([nn.Linear(hidden, cfg.patch_dim) for _ in range(cfg.M)])
        # Shared isotropic scale head (LeWAM constraint, §5.2).
        self.sigma_head = nn.Linear(hidden, cfg.patch_dim)
        proprio_hidden = max(16, hidden // 2)
        self.com_head = nn.Sequential(
            nn.Linear(hidden, proprio_hidden), nn.GELU(), nn.Linear(proprio_hidden, 3)
        )
        self.base_vel_head = nn.Sequential(
            nn.Linear(hidden, proprio_hidden), nn.GELU(), nn.Linear(proprio_hidden, 3)
        )

        if cfg.use_rope:
            # RoPE 频率表为非持久 buffer（确定性、每次构造重算，不进 state dict）；
            # 数值由 _init_weights 填入（transformers 惯例，INTERFACES §6.3）。
            half = self.head_dim // 2
            self.register_buffer("rope_cos", torch.zeros(cfg.num_patches, half), persistent=False)
            self.register_buffer("rope_sin", torch.zeros(cfg.num_patches, half), persistent=False)

        # transformers 惯例：post_init 驱动 _init_weights / 静态属性收集（§6.3）。
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        """Custom weight initialization (transformers convention, §6.3).

        标准 Linear/LayerNorm 初始化走 ``PreTrainedModel`` 基类实现；此处叠加
        JAGUAR 自定义初始化：

        - 带 ``_jaguar_zero_init`` 标记的模块（adaLN 调制投影 ``ada_lin``）：
          zero-init（adaLN-zero，DiT 惯例——block 起始为恒等映射，条件强度
          由学习决定，§4.2）。注意 transformers v5 的 ``smart_apply`` 只拜访
          叶子模块（``_TransformerBlock`` 本身不会收到回调），故以标记识别。
        - 根模块：frame embedding ``normal_(std=0.02)``，并填入 RoPE
          cos/sin 频率表（非持久 buffer，确定性重算）。

        Args:
            module: The module (or the root model itself) being initialized.
        """
        super()._init_weights(module)
        if getattr(module, "_jaguar_zero_init", False):
            nn.init.zeros_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif module is self:
            nn.init.normal_(self.frame_emb, std=0.02)
            if self.config.use_rope:
                cos, sin = _rope_tables(self.config.num_patches, self.head_dim)
                self.rope_cos.copy_(cos)
                self.rope_sin.copy_(sin)

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------

    def _validate_forward(
        self,
        z_ctx: torch.Tensor,
        actions: torch.Tensor,
        proprio: torch.Tensor,
        feas: torch.Tensor,
    ) -> None:
        """Validate forward input shapes against the INTERFACES §4.1 contract.

        Args:
            z_ctx: Context patch latents, ``(B, W, P, d)``.
            actions: Action sequence, ``(B, K, action_dim)``.
            proprio: Proprio sequence, ``(B, K, proprio_dim)``.
            feas: Feasibility sequence, ``(B, K, feas_dim)``.

        Raises:
            ValueError: On any shape mismatch.
        """
        cfg = self.config
        if z_ctx.dim() != 4:
            raise ValueError(f"z_ctx must be (B, W, P, d), got {tuple(z_ctx.shape)}")
        batch, window, patches, dim = z_ctx.shape
        if window != cfg.context_window:
            raise ValueError(
                f"z_ctx window must be {cfg.context_window}, got {window}"
            )
        if patches != cfg.num_patches or dim != cfg.patch_dim:
            raise ValueError(
                f"z_ctx patches/dim must be ({cfg.num_patches}, {cfg.patch_dim}), "
                f"got ({patches}, {dim})"
            )
        if actions.dim() != 3 or actions.shape[2] != cfg.action_dim:
            raise ValueError(
                f"actions must be (B, K, {cfg.action_dim}), got {tuple(actions.shape)}"
            )
        if actions.shape[1] < 1:
            raise ValueError("actions must have at least one step")
        if actions.shape[0] != batch:
            raise ValueError("actions batch must match z_ctx batch")
        k = actions.shape[1]
        # proprio/feas 驗證固定為 (B, K, dim)（server-verification round 契約）。
        if proprio.dim() != 3 or proprio.shape[0] != batch or proprio.shape[1] != k or proprio.shape[2] != cfg.proprio_dim:
            raise ValueError(
                f"proprio must be (B, {k}, {cfg.proprio_dim}), got {tuple(proprio.shape)}"
            )
        if feas.dim() != 3 or feas.shape[0] != batch or feas.shape[1] != k or feas.shape[2] != cfg.feas_dim:
            raise ValueError(
                f"feas must be (B, {k}, {cfg.feas_dim}), got {tuple(feas.shape)}"
            )

    def forward(
        self,
        z_ctx: torch.Tensor,
        actions: torch.Tensor,
        proprio: torch.Tensor,
        feas: torch.Tensor,
    ) -> dict:
        """Predict K-step patch-level latent futures plus proprio futures.

        Args:
            z_ctx: Context patch latents, ``(B, W, P, d)`` with ``W`` frames
                (oldest → newest).
            actions: Future actions, ``(B, K, action_dim)``.
            proprio: Future proprio encodings, ``(B, K, proprio_dim)``.
            feas: Future feasibility reports (J0), ``(B, K, feas_dim)``.

        Returns:
            Dict with contract keys (INTERFACES §4.1):
            ``pred_z`` (B, M, K, P, d), ``log_sigma`` (B, K, P, d),
            ``com_traj`` (B, K, 3), ``base_vel`` (B, K, 3).

        Raises:
            ValueError: On shape mismatches (see :meth:`_validate_forward`).
        """
        cfg = self.config
        self._validate_forward(z_ctx, actions, proprio, feas)
        batch, window, patches, dim = z_ctx.shape
        k_steps = actions.shape[1]

        # Context encoding: flatten W frames → W*P tokens with frame embeddings
        # and (optional) RoPE over patch positions (§4.2 shared backbone).
        tokens = self.in_proj(z_ctx.reshape(batch, window * patches, dim))
        tokens = tokens + self.frame_emb.repeat_interleave(patches, dim=0).unsqueeze(0)
        memory = tokens
        rope_ctx = None
        if cfg.use_rope:
            pos_ctx = torch.arange(window * patches, device=tokens.device) % patches
            rope_ctx = (self.rope_cos[pos_ctx], self.rope_sin[pos_ctx])
        for block in self.ctx_blocks:
            memory = block(memory, memory=None, cond=None, rope=rope_ctx)

        rope_q = None
        if cfg.use_rope:
            pos_q = torch.arange(patches, device=tokens.device)
            rope_q = (self.rope_cos[pos_q], self.rope_sin[pos_q])

        # Queries: newest context frame's encoded patch tokens.
        query = memory[:, (window - 1) * patches :]
        pred_steps: list[torch.Tensor] = []
        sigma_steps: list[torch.Tensor] = []
        com_steps: list[torch.Tensor] = []
        vel_steps: list[torch.Tensor] = []
        for step in range(k_steps):
            cond_in = torch.cat([actions[:, step], proprio[:, step], feas[:, step]], dim=-1)
            cond = self.cond_mlp(cond_in)
            h = query
            for block in self.dec_blocks:
                h = block(
                    h,
                    memory=memory,
                    cond=cond if cfg.adaln else None,
                    rope=rope_q,
                    memory_rope=rope_ctx,
                )
            if not cfg.adaln:
                h = h + cond.unsqueeze(1)  # additive conditioning fallback
            head_outs = torch.stack([head(h) for head in self.pred_heads], dim=1)
            pred_steps.append(head_outs)  # (B, M, P, d)
            sigma_steps.append(self.sigma_head(h))  # (B, P, d)
            pooled = h.mean(dim=1)  # (B, hidden)
            com_steps.append(self.com_head(pooled))  # (B, 3)
            vel_steps.append(self.base_vel_head(pooled))  # (B, 3)

        return {
            "pred_z": torch.stack(pred_steps, dim=2),  # (B, M, K, P, d)
            "log_sigma": torch.stack(sigma_steps, dim=1),  # (B, K, P, d)
            "com_traj": torch.stack(com_steps, dim=1),  # (B, K, 3)
            "base_vel": torch.stack(vel_steps, dim=1),  # (B, K, 3)
        }

    # ------------------------------------------------------------------
    # rollout (§5.2)
    # ------------------------------------------------------------------

    def rollout(
        self,
        z0: torch.Tensor,
        actions: torch.Tensor,
        steps: int | None = None,
        proprio: torch.Tensor | None = None,
        feas: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Multi-step autoregressive rollout with stop-gradient between steps.

        Implements the §5.2 recursion ``ŷ_{t+k+1} = P(sg(ŷ_{t+k}), a_{t+k})``
        (rolling from k=2): the first prediction uses the true context; from
        the second step on, the context window is fed with the model's own
        previous prediction, detached (stop-gradient). ``z0`` is a single
        frame, so the W-frame context window is initialized by replicating
        ``z0``; the feedback stream is the head-mean prediction (detached).

        Args:
            z0: Current patch latents, ``(B, P, d)``.
            actions: Action sequence, ``(B, K, action_dim)``; cycled or
                truncated to ``steps``.
            steps: Rollout step count; defaults to ``config.horizon``.
            proprio: Optional per-step proprio, ``(B, T, proprio_dim)``;
                cycled/truncated to ``steps``; zeros when None.
            feas: Optional per-step feasibility, ``(B, T, feas_dim)``;
                cycled/truncated to ``steps``; zeros when None.

        Returns:
            Rollout predictions, ``(B, M, steps, P, d)``.

        Raises:
            ValueError: On shape mismatches or ``steps < 1``.
        """
        cfg = self.config
        if z0.dim() != 3 or z0.shape[1] != cfg.num_patches or z0.shape[2] != cfg.patch_dim:
            raise ValueError(
                f"z0 must be (B, {cfg.num_patches}, {cfg.patch_dim}), got {tuple(z0.shape)}"
            )
        if actions.dim() != 3 or actions.shape[2] != cfg.action_dim:
            raise ValueError(
                f"actions must be (B, K, {cfg.action_dim}), got {tuple(actions.shape)}"
            )
        batch = z0.shape[0]
        if actions.shape[0] != batch:
            raise ValueError("actions batch must match z0 batch")
        n_steps = cfg.horizon if steps is None else int(steps)
        if n_steps < 1:
            raise ValueError("steps must be >= 1")
        actions = _align_steps(actions, n_steps, "actions")
        if proprio is None:
            proprio = torch.zeros(
                batch, n_steps, cfg.proprio_dim, device=z0.device, dtype=z0.dtype
            )
        else:
            if proprio.dim() != 3 or proprio.shape[0] != batch or proprio.shape[2] != cfg.proprio_dim:
                raise ValueError(
                    f"proprio must be (B, T, {cfg.proprio_dim}), got {tuple(proprio.shape)}"
                )
            proprio = _align_steps(proprio, n_steps, "proprio")
        if feas is None:
            feas = torch.zeros(batch, n_steps, cfg.feas_dim, device=z0.device, dtype=z0.dtype)
        else:
            if feas.dim() != 3 or feas.shape[0] != batch or feas.shape[2] != cfg.feas_dim:
                raise ValueError(
                    f"feas must be (B, T, {cfg.feas_dim}), got {tuple(feas.shape)}"
                )
            feas = _align_steps(feas, n_steps, "feas")

        window: list[torch.Tensor] = [z0] * cfg.context_window
        outputs: list[torch.Tensor] = []
        for step in range(n_steps):
            ctx = torch.stack(window, dim=1)  # (B, W, P, d)
            out = self.forward(
                ctx,
                actions[:, step : step + 1],
                proprio[:, step : step + 1],
                feas[:, step : step + 1],
            )
            y = out["pred_z"][:, :, 0]  # (B, M, P, d) — this call's single step
            outputs.append(y)
            feedback = y.mean(dim=1).detach()  # stop-gradient between steps (§5.2)
            window = window[1:] + [feedback]
        return torch.stack(outputs, dim=2)  # (B, M, steps, P, d)

    # ------------------------------------------------------------------
    # ensemble variance (N3 risk signal)
    # ------------------------------------------------------------------

    @staticmethod
    def ensemble_variance(pred_z: torch.Tensor) -> torch.Tensor:
        """Elementwise variance across the M-head axis (N3 risk signal).

        Reduces ``(B, M, ...)`` to ``(B, ...)`` via the population variance
        over heads, matching the INTERFACES §4.1/§4.2 shapes (the energy
        module consumes ``(B, P, d)``). Proposal §5.2's norm-form variance
        ``V = (1/M) Σ_m ‖ẑ^(m) − z̄‖²`` is recovered by summing over the
        trailing dims — the energy term takes a mean anyway (§5.3).

        Args:
            pred_z: Per-head predictions, ``(B, M, ...)``.

        Returns:
            Head-axis variance, ``(B, ...)``.

        Raises:
            ValueError: If ``pred_z`` has fewer than 2 dimensions.
        """
        if pred_z.dim() < 2:
            raise ValueError("pred_z must be (B, M, ...) with an M head axis")
        mean = pred_z.mean(dim=1, keepdim=True)
        return ((pred_z - mean) ** 2).mean(dim=1)


# ----------------------------------------------------------------------
# Losses (§5.2; INTERFACES §4.1) — unchanged from the legacy module
# ----------------------------------------------------------------------


def multi_step_rollout_loss(
    pred_z: torch.Tensor,
    targets_z: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multi-step rollout loss (proposal §5.2).

    ``Σ_k w_k · (1/M) Σ_m SmoothL1(ẑ^(m)_{t+k}, sg(z_{t+k}))`` — the target
    side is stop-gradient (§5.2: multi-step beats single-step; rolling from
    k=2). Default weights are uniform (``w_k = 1``); pass ``weights`` for a
    geometric decay emphasizing near steps (e.g. ``gamma ** arange(K)``).

    Args:
        pred_z: Predictions, ``(B, M, K, P, d)``.
        targets_z: Ground-truth latents, ``(B, K, P, d)`` (4-dim; detached here).
        weights: Optional per-step weights, ``(K,)``; uniform when None.

    Returns:
        Scalar loss (mean over batch).

    Raises:
        ValueError: On shape mismatches.
    """
    if pred_z.dim() != 5:
        raise ValueError("pred_z must be (B, M, K, P, d)")
    if targets_z.dim() != 4:
        raise ValueError("targets_z must be (B, K, P, d)")
    batch, m, k, patches, dim = pred_z.shape
    if (
        targets_z.shape[0] != batch
        or targets_z.shape[1] != k
        or tuple(targets_z.shape[2:]) != (patches, dim)
    ):
        raise ValueError("targets_z must match pred_z on (B, K, P, d)")
    if weights is None:
        w = torch.ones(k, dtype=pred_z.dtype, device=pred_z.device)
    else:
        w = torch.as_tensor(weights, dtype=pred_z.dtype, device=pred_z.device)
        if w.shape != (k,):
            raise ValueError(f"weights must have shape ({k},), got {tuple(w.shape)}")
    tgt = targets_z.detach().unsqueeze(1)  # sg on targets (§5.2)
    err = F.smooth_l1_loss(pred_z, tgt, reduction="none")  # broadcasts over M
    per_step = err.mean(dim=(-2, -1)).mean(dim=1)  # (B, K): mean over (P, d), then (1/M) Σ_m
    return (per_step * w).sum(dim=1).mean()


def isotropic_gaussian_loss(
    log_sigma: torch.Tensor,
    pred_z: torch.Tensor,
    targets_z: torch.Tensor,
    sigma_floor: float = -5.0,
) -> torch.Tensor:
    """Isotropic Gaussian NLL on latent predictions (LeWAM constraint, §5.2).

    ``NLL = err² / (2σ²) + log σ`` with ``σ = exp(clamp(log_sigma, min=sigma_floor))``
    — the floor prevents σ collapse and keeps the energy computable
    (INTERFACES §4.1). ``pred_z`` may be ``(B, M, K, P, d)`` or ``(B, K, P, d)``;
    ``log_sigma`` may be ``(B, K, P, d)`` or ``(B, M, K, P, d)`` (broadcast /
    mean-reduced over the M axis).

    Args:
        log_sigma: Log-scale of the isotropic Gaussian, ``(B, K, P, d)`` or
            ``(B, M, K, P, d)``.
        pred_z: Predicted latent means, ``(B, K, P, d)`` or ``(B, M, K, P, d)``.
        targets_z: Ground-truth latents, ``(B, K, P, d)`` (4-dim; detached).
        sigma_floor: Lower clamp on ``log_sigma`` (default -5.0).

    Returns:
        Scalar mean NLL.

    Raises:
        ValueError: On shape mismatches.
    """
    if targets_z.dim() != 4:
        raise ValueError("targets_z must be (B, K, P, d)")
    if pred_z.dim() not in (4, 5):
        raise ValueError("pred_z must be (B, K, P, d) or (B, M, K, P, d)")
    if log_sigma.dim() not in (4, 5):
        raise ValueError("log_sigma must be (B, K, P, d) or (B, M, K, P, d)")
    pred = pred_z if pred_z.dim() == 5 else pred_z.unsqueeze(1)  # (B, M, K, P, d)
    ls = log_sigma if log_sigma.dim() == 5 else log_sigma.unsqueeze(1)  # (B, M', K, P, d)
    tgt = targets_z.detach().unsqueeze(1)  # (B, 1, K, P, d)
    batch, m, k, patches, dim = pred.shape
    if pred.shape[0] != targets_z.shape[0] or ls.shape[0] != targets_z.shape[0]:
        raise ValueError("batch mismatch between pred_z, log_sigma and targets_z")
    if targets_z.shape[1] != k or tuple(targets_z.shape[2:]) != (patches, dim):
        raise ValueError("targets_z must match pred_z on (K, P, d)")
    if ls.shape[2] != k or tuple(ls.shape[3:]) != (patches, dim):
        raise ValueError("log_sigma must match pred_z on (K, P, d)")
    if m != 1 and ls.shape[1] not in (1, m):
        raise ValueError("log_sigma M axis must be 1 or match pred_z M")
    ls = ls.clamp(min=sigma_floor)
    err = pred - tgt  # (B, M, K, P, d), broadcasts sigma over heads
    sigma_sq = torch.exp(ls).pow(2)
    nll = err.pow(2) / (2.0 * sigma_sq) + ls  # log σ == clamped log_sigma
    return nll.mean()