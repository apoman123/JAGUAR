"""LatentGoalFlow (LGF) — System-2 goal synthesis in JEPA patch space
(proposal §4.8, §5.7, §7.2 RAG-1).

Transformers-style modeling refactor (W4 / plan item P10.3; INTERFACES §6):
:class:`~transformers.PreTrainedModel` driven by
:class:`~jaguar.modeling.configuration_jaguar.JaguarLGFConfig`. The §4.4
contract is unchanged — class name, :meth:`~LatentGoalFlow.fm_loss` signature,
return shapes, and the (B, J, P, d) goal tensor; per §6.3 ``sample_goals``
now takes ``J=None`` / ``steps=None`` and falls back to ``config.J`` /
``config.steps``.

Conditional flow matching directly in the frozen V-JEPA patch-latent space:
given the current state ``z_t``, the sub-task text embedding ``emb(s_i)``, and
the J0 envelope summary ``env_t``, the LGF integrates a learned velocity field
``v_ω(g^s, s | c)`` from ``g^0 ~ N(0, I)`` to ``s=1`` to draw patch-level goal
latents (§5.7). Training targets ``g^1`` are Stage S sub-task boundary
reference latents ``z*_i`` (§7.2 RAG-1); when a sub-task type has multiple
references, sampling among them is the *caller's* job (no sampling inside this
module).

**Region weights are NOT generated here.** The goal output of the LGF is the
patch-level distribution only; the region weights ``ω_r`` (soft masks Ω_r
mapping nouns to patch regions) come from the GroundingHead
(:mod:`jaguar.modeling.modeling_heads`, INTERFACES §4.6) — see the §4.8
clarification box. RAG-2 contrastive / RAG-3 predictor-consistency / RAG-4
energy-weighted repair re-injection losses live in
``training/stage_d_rag.py`` (Wave 2), not here.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel

from jaguar.modeling.configuration_jaguar import JaguarLGFConfig

__all__ = ["LatentGoalFlow"]

# Fourier-feature count for the flow-time embedding (s in [0, 1]).
_N_TIME_FREQS = 32

# Marker attribute tagging the adaLN-Zero modulation Linear so that
# ``_init_weights`` can zero-init it (INTERFACES §6.3: custom inits live in
# ``_init_weights``; the transformers base init would otherwise overwrite the
# DiT zero-init with normal(0, 0.02)).
_ADA_LN_MARKER = "_jaguar_ada_ln_zero_init"

# Cond-dict keys consumed by this module's dict call form (INTERFACES §2;
# the §4.4 positional form carries the same three tensors directly).
LGF_COND_KEYS: tuple = ("z_t", "subtask_emb", "env")


class _LGFTBlock(nn.Module):
    """One flow-matching block: AdaLN-modulated self-attn + cross-attn + MLP.

    Args:
        hidden: Token width.
        heads: Number of attention heads (must divide ``hidden``).
        mlp_mult: MLP expansion factor.
    """

    def __init__(self, hidden: int, heads: int, mlp_mult: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.self_attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden)
        self.cross_attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.norm3 = nn.LayerNorm(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, mlp_mult * hidden),
            nn.GELU(),
            nn.Linear(mlp_mult * hidden, hidden),
        )
        # adaLN-Zero: zero-init modulation → blocks start as identity maps。
        # 標記交給模型的 ``_init_weights``（INTERFACES §6.3），確保 post_init
        # 的基礎初始化不會覆蓋 zero-init。
        self.ada_ln = nn.Linear(hidden, 6 * hidden)
        setattr(self.ada_ln, _ADA_LN_MARKER, True)
        nn.init.zeros_(self.ada_ln.weight)
        nn.init.zeros_(self.ada_ln.bias)

    def forward(
        self,
        x: torch.Tensor,
        emb: torch.Tensor,
        cond_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the block.

        Args:
            x: ``(B, P, hidden)`` goal-state tokens.
            emb: ``(B, hidden)`` flow-time embedding.
            cond_tokens: ``(B, N, hidden)`` condition tokens (cross-attn KV).

        Returns:
            ``(B, P, hidden)`` updated tokens.
        """
        mod = self.ada_ln(emb)
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = mod.chunk(6, dim=-1)

        h = self.norm1(x)
        h = h * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        attn_out = self.self_attn(h, h, h, need_weights=False)[0]
        x = x + gate_msa.unsqueeze(1) * attn_out

        h = self.norm2(x)
        h = h * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h)

        x = x + self.cross_attn(
            self.norm3(x), cond_tokens, cond_tokens, need_weights=False
        )[0]
        return x


class LatentGoalFlow(PreTrainedModel):
    """Conditional flow matching over JEPA patch latents (J2 LGF, §5.7).

    Velocity-field architecture (plan P2.4): transformer over the ``P`` patch
    tokens with AdaLN injection of the flow time ``s``, cross-attention onto
    condition tokens built from ``(z_t, emb(s_i), env_t)``. Training target
    ``g^1`` is the Stage S reference latent ``z*_i``; the velocity regresses
    ``u = g^1 − g^0`` with ``g^s = s·g^1 + (1−s)·g^0`` (§5.7). Flow time is
    drawn uniformly from ``[0, 1]`` (the Beta-weighted schedule is the J1 flow
    policy's, §5.4(i); the proposal does not specify one for the LGF).

    Region weights are **not** produced by this module — they come from the
    GroundingHead (§4.6 / §4.8 clarification box); the LGF only models the
    patch-level goal distribution (region weights 不由本模块生成).

    Args:
        config: :class:`JaguarLGFConfig` carrying every hyperparameter
            (``patch_dim``, ``num_patches``, ``subtask_dim``, ``env_dim``,
            ``hidden``, ``depth``, ``heads``) plus the sampling-time defaults
            ``J`` / ``steps`` used by :meth:`sample_goals` when called with
            ``None`` (INTERFACES §6.3).
    """

    config_class = JaguarLGFConfig

    def __init__(self, config: JaguarLGFConfig) -> None:
        super().__init__(config)
        self.goal_in = nn.Linear(config.patch_dim, config.hidden)
        self.pos_embed = nn.Parameter(
            torch.randn(1, config.num_patches, config.hidden) * 0.02
        )
        self.register_buffer(
            "time_freqs",
            math.pi * torch.arange(1, _N_TIME_FREQS + 1, dtype=torch.float32),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(2 * _N_TIME_FREQS, config.hidden),
            nn.GELU(),
            nn.Linear(config.hidden, config.hidden),
        )
        # Condition encoders: z_t patch tokens + subtask/env summary tokens.
        self.z_proj = nn.Linear(config.patch_dim, config.hidden)
        self.subtask_proj = nn.Linear(config.subtask_dim, config.hidden)
        self.env_proj = nn.Linear(config.env_dim, config.hidden)
        self.blocks = nn.ModuleList(
            _LGFTBlock(config.hidden, config.heads)
            for _ in range(config.depth)
        )
        self.norm_f = nn.LayerNorm(config.hidden)
        self.out_proj = nn.Linear(config.hidden, config.patch_dim)
        self.post_init()

    # ------------------------------------------------------------------
    # transformers init hook (INTERFACES §6.3)
    # ------------------------------------------------------------------

    def _init_weights(self, module: nn.Module) -> None:
        """Custom initialization hook (INTERFACES §6.3).

        adaLN-Zero modulation layers are zero-initialized (DiT convention);
        the raw goal-state positional embedding follows its eager
        ``N(0, 0.02)`` init; every other module falls through to the
        transformers base scheme.

        Args:
            module: Module visited by ``initialize_weights``.
        """
        if isinstance(module, nn.Linear) and getattr(module, _ADA_LN_MARKER, False):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
            return
        if module is self:
            nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)
            return
        super()._init_weights(module)

    # ------------------------------------------------------------------
    # validation / conditioning
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_batch(*tensors: torch.Tensor, names: tuple[str, ...]) -> int:
        """Check leading-batch consistency; return the batch size.

        Args:
            tensors: Tensors whose first dim must agree.
            names: Error-message names.

        Returns:
            The shared batch size.

        Raises:
            ValueError: On a batch mismatch.
        """
        b = tensors[0].shape[0]
        for t, name in zip(tensors, names):
            if t.shape[0] != b:
                raise ValueError(f"{name} batch {t.shape[0]} != {names[0]} batch {b}")
        return b

    def _resolve_cond(
        self,
        z_t: torch.Tensor | dict,
        subtask_emb: torch.Tensor | None,
        env: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Normalize the two accepted call forms into ``(z_t, emb, env)``.

        Form A (§4.4 positional, kept for landed callers such as
        ``planner/verify_repair`` and ``training/stage_d_rag``):
        ``sample_goals(z_t, subtask_emb, env, ...)``.

        Form B (W4 task text, cond-dict form per INTERFACES §2):
        ``sample_goals(cond, ...)`` with ``cond`` carrying the ``z_t`` /
        ``subtask_emb`` / ``env`` keys.

        Args:
            z_t: ``(B, P, d)`` current state latents, or a cond dict.
            subtask_emb: ``(B, subtask_dim)`` sub-task text embedding.
            env: ``(B, env_dim)`` J0 envelope summary.

        Returns:
            The resolved ``(z_t, subtask_emb, env)`` tensors.

        Raises:
            ValueError: On a dict missing required keys, or on the positional
                form with missing ``subtask_emb``/``env``.
        """
        if isinstance(z_t, dict):
            missing = [k for k in LGF_COND_KEYS if k not in z_t]
            if missing:
                raise ValueError(
                    f"cond dict is missing required key(s) {missing}; "
                    f"LatentGoalFlow.sample_goals requires {list(LGF_COND_KEYS)} "
                    f"(INTERFACES §2)"
                )
            return z_t["z_t"], z_t["subtask_emb"], z_t["env"]
        if subtask_emb is None or env is None:
            raise ValueError(
                "sample_goals positional form requires (z_t, subtask_emb, env); "
                "got z_t plus missing condition tensors — or pass a cond dict "
                "(INTERFACES §2) as the first argument"
            )
        return z_t, subtask_emb, env

    def _validate_shapes(
        self,
        g1: torch.Tensor | None,
        z_t: torch.Tensor,
        subtask_emb: torch.Tensor,
        env: torch.Tensor,
    ) -> int:
        """Validate input shapes against the configured dims.

        Args:
            g1: ``(B, P, d)`` target reference latent, or ``None`` for sampling.
            z_t: ``(B, P, d)`` current state latents.
            subtask_emb: ``(B, subtask_dim)`` sub-task text embedding.
            env: ``(B, env_dim)`` J0 envelope summary.

        Returns:
            The batch size ``B``.

        Raises:
            ValueError: On any shape mismatch.
        """
        for t, name in ((z_t, "z_t"), (g1, "g1")):
            if t is None:
                continue
            if t.dim() != 3 or t.shape[1] != self.config.num_patches or t.shape[2] != self.config.patch_dim:
                raise ValueError(
                    f"{name} must have shape (B, {self.config.num_patches}, "
                    f"{self.config.patch_dim}), got {tuple(t.shape)}"
                )
        if subtask_emb.dim() != 2 or subtask_emb.shape[1] != self.config.subtask_dim:
            raise ValueError(
                f"subtask_emb must have shape (B, {self.config.subtask_dim}), "
                f"got {tuple(subtask_emb.shape)}"
            )
        if env.dim() != 2 or env.shape[1] != self.config.env_dim:
            raise ValueError(
                f"env must have shape (B, {self.config.env_dim}), got {tuple(env.shape)}"
            )
        tensors = [z_t, subtask_emb, env] + ([g1] if g1 is not None else [])
        names = ["z_t", "subtask_emb", "env"] + (["g1"] if g1 is not None else [])
        return self._validate_batch(*tensors, names=tuple(names))

    def _encode_cond(
        self, z_t: torch.Tensor, subtask_emb: torch.Tensor, env: torch.Tensor
    ) -> torch.Tensor:
        """Build cross-attention condition tokens ``(B, P+2, hidden)``.

        Args:
            z_t: ``(B, P, d)`` current state latents (patch tokens).
            subtask_emb: ``(B, subtask_dim)`` sub-task text embedding.
            env: ``(B, env_dim)`` J0 envelope summary.

        Returns:
            ``(B, P + 2, hidden)`` condition tokens.
        """
        z_tok = self.z_proj(z_t)  # (B, P, hidden)
        s_tok = self.subtask_proj(subtask_emb).unsqueeze(1)  # (B, 1, hidden)
        e_tok = self.env_proj(env).unsqueeze(1)  # (B, 1, hidden)
        return torch.cat([z_tok, s_tok, e_tok], dim=1)

    def _time_features(self, s: torch.Tensor) -> torch.Tensor:
        """Fourier features of the flow time.

        Args:
            s: ``(B,)`` flow time in ``[0, 1]``.

        Returns:
            ``(B, 2 * _N_TIME_FREQS)`` sinusoidal features.
        """
        ang = s.to(self.time_freqs.dtype).unsqueeze(-1) * self.time_freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def _velocity(
        self, g_s: torch.Tensor, s: torch.Tensor, cond_tokens: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate the velocity field ``v_ω(g^s, s | c)`` (§5.7).

        Args:
            g_s: ``(B, P, d)`` noisy goal-state latents.
            s: ``(B,)`` flow time.
            cond_tokens: ``(B, P+2, hidden)`` condition tokens.

        Returns:
            ``(B, P, d)`` predicted velocity.
        """
        x = self.goal_in(g_s) + self.pos_embed
        emb = self.time_mlp(self._time_features(s))
        for block in self.blocks:
            x = block(x, emb, cond_tokens)
        return self.out_proj(self.norm_f(x))

    # ------------------------------------------------------------------
    # training / sampling
    # ------------------------------------------------------------------

    def fm_loss(
        self,
        g1: torch.Tensor,
        z_t: torch.Tensor,
        subtask_emb: torch.Tensor,
        env: torch.Tensor,
    ) -> torch.Tensor:
        """Conditional flow-matching loss for goal latents (§5.7, RAG-1).

        Draws ``g^0 ~ N(0, I)``, ``s ~ U(0, 1)``, interpolates
        ``g^s = s·g^1 + (1−s)·g^0`` and regresses the velocity field onto
        ``u = g^1 − g^0`` (mean squared error over all elements).

        The target ``g1`` is the Stage S reference latent ``z*_i``; if the
        sub-task has multiple references, the caller samples among them (this
        module never samples references itself). Region weights are not part
        of this loss — they come from the GroundingHead (§4.6).

        Args:
            g1: ``(B, P, d)`` target reference latents.
            z_t: ``(B, P, d)`` current state latents.
            subtask_emb: ``(B, subtask_dim)`` sub-task text embedding.
            env: ``(B, env_dim)`` J0 envelope summary.

        Returns:
            Scalar FM loss tensor.

        Raises:
            ValueError: On shape or batch mismatches.
        """
        self._validate_shapes(g1, z_t, subtask_emb, env)
        g0 = torch.randn_like(g1)
        s = torch.rand(g1.shape[0], device=g1.device, dtype=g1.dtype)
        s_b = s.unsqueeze(1).unsqueeze(2)  # (B, 1, 1)
        g_s = s_b * g1 + (1.0 - s_b) * g0  # g^s = s·g1 + (1−s)·g0 (§5.7)
        u = g1 - g0  # target velocity u = g1 − g0

        cond_tokens = self._encode_cond(z_t, subtask_emb, env)
        v = self._velocity(g_s, s, cond_tokens)
        return F.mse_loss(v, u)

    @torch.no_grad()
    def sample_goals(
        self,
        z_t: torch.Tensor | dict,
        subtask_emb: torch.Tensor | None = None,
        env: torch.Tensor | None = None,
        J: int | None = None,
        steps: int | None = None,
    ) -> torch.Tensor:
        """Sample ``J`` candidate goal latents per context (§4.8, §5.7).

        Forward-Euler integration from ``g^0 ~ N(0, I)`` with ``steps``
        uniform steps; the ``J`` candidates start from independent noise so
        they form a genuine distribution over goals (the Verify–Repair loop
        consumes them as candidates, §5.7 "目標為分佈").

        Two call forms are accepted (see :meth:`_resolve_cond`):

        - Positional (§4.4, kept for landed callers):
          ``sample_goals(z_t, subtask_emb, env, J=..., steps=...)``.
        - Cond dict (W4 task form, INTERFACES §2 keys):
          ``sample_goals(cond, J=..., steps=...)``.

        ``J`` / ``steps`` default to ``None`` and fall back to
        ``config.J`` / ``config.steps`` (INTERFACES §6.3).

        Args:
            z_t: ``(B, P, d)`` current state latents, or a cond dict with
                keys ``z_t`` / ``subtask_emb`` / ``env``.
            subtask_emb: ``(B, subtask_dim)`` sub-task text embedding
                (positional form only).
            env: ``(B, env_dim)`` J0 envelope summary (positional form only).
            J: Number of candidate goals per context; ``None`` →
                ``config.J`` (default ``J_GOALS=8``, §2).
            steps: Number of forward-Euler integration steps; ``None`` →
                ``config.steps`` (default 8).

        Returns:
            ``(B, J, P, d)`` sampled goal latents (batched ``z_t`` →
            ``(B, J, P, d)``).

        Raises:
            ValueError: On invalid ``J``/``steps``, unresolved condition
                tensors, or shape mismatches.
        """
        z_t, subtask_emb, env = self._resolve_cond(z_t, subtask_emb, env)
        # §6.3：J/steps 為 None → fallback 到 config.J / config.steps。
        if J is None:
            J = self.config.J
        if steps is None:
            steps = self.config.steps
        if J < 1:
            raise ValueError(f"J must be >= 1, got {J}")
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        self._validate_shapes(None, z_t, subtask_emb, env)
        b = z_t.shape[0]

        cond_tokens = self._encode_cond(z_t, subtask_emb, env)  # (B, P+2, hidden)
        cond_tokens = cond_tokens.repeat_interleave(J, dim=0)  # (B*J, P+2, hidden)

        g = torch.randn(
            b * J, self.config.num_patches, self.config.patch_dim,
            device=z_t.device, dtype=z_t.dtype,
        )
        dt = 1.0 / steps
        for k in range(steps):
            s = torch.full(
                (b * J,), k / steps, device=z_t.device, dtype=z_t.dtype
            )
            v = self._velocity(g, s, cond_tokens)
            g = g + dt * v  # forward Euler
        return g.view(b, J, self.config.num_patches, self.config.patch_dim)