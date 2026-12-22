"""Latent Goal Flow (LGF) — System-2 goal synthesis in JEPA patch space
(proposal §4.8, §5.7, §7.2 RAG-1).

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
(:mod:`jaguar.models.heads`, INTERFACES §4.6) — see the §4.8 clarification
box. RAG-2 contrastive / RAG-3 predictor-consistency / RAG-4 energy-weighted
repair re-injection losses live in ``training/stage_d_rag.py`` (Wave 2), not
here.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["LatentGoalFlow"]

# Canonical defaults (INTERFACES §2 / §3 ``models.lgf``).
_PATCH_DIM = 384  # ViT-L feature width d
_NUM_PATCHES = 576  # 384px / 16 patch → 24×24
_SUBTASK_DIM = 256  # sub-task text embedding width
_ENV_DIM = 64  # J0 envelope summary width
_J_GOALS = 8  # J_GOALS (§2): Verify–Repair candidate count
_STEPS = 8  # Euler integration steps (config models.lgf.steps)

_N_TIME_FREQS = 32  # Fourier features for the flow-time embedding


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
        # adaLN-Zero: zero-init modulation → blocks start as identity maps.
        self.ada_ln = nn.Linear(hidden, 6 * hidden)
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


class LatentGoalFlow(nn.Module):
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
    patch-level goal distribution.

    Args:
        patch_dim: JEPA feature width ``d`` (384).
        num_patches: Patch count ``P`` (576 = 24×24 at 384px/16).
        subtask_dim: Sub-task text embedding width (256).
        env_dim: J0 envelope summary width (64).
        hidden: Transformer width (512; the RAG-5 discriminator capacity guard
            requires its hidden < this value, §7.2).
        depth: Number of blocks.
        heads: Attention heads (must divide ``hidden``).
    """

    def __init__(
        self,
        patch_dim: int = _PATCH_DIM,
        num_patches: int = _NUM_PATCHES,
        subtask_dim: int = _SUBTASK_DIM,
        env_dim: int = _ENV_DIM,
        hidden: int = 512,
        depth: int = 6,
        heads: int = 8,
    ) -> None:
        super().__init__()
        if hidden % heads != 0:
            raise ValueError(f"hidden ({hidden}) must be divisible by heads ({heads})")
        self.patch_dim = patch_dim
        self.num_patches = num_patches
        self.subtask_dim = subtask_dim
        self.env_dim = env_dim
        self.hidden = hidden

        self.goal_in = nn.Linear(patch_dim, hidden)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, hidden) * 0.02)
        self.register_buffer(
            "time_freqs",
            math.pi * torch.arange(1, _N_TIME_FREQS + 1, dtype=torch.float32),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(2 * _N_TIME_FREQS, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        # Condition encoders: z_t patch tokens + subtask/env summary tokens.
        self.z_proj = nn.Linear(patch_dim, hidden)
        self.subtask_proj = nn.Linear(subtask_dim, hidden)
        self.env_proj = nn.Linear(env_dim, hidden)
        self.blocks = nn.ModuleList(_LGFTBlock(hidden, heads) for _ in range(depth))
        self.norm_f = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, patch_dim)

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
            if t.dim() != 3 or t.shape[1] != self.num_patches or t.shape[2] != self.patch_dim:
                raise ValueError(
                    f"{name} must have shape (B, {self.num_patches}, {self.patch_dim}), "
                    f"got {tuple(t.shape)}"
                )
        if subtask_emb.dim() != 2 or subtask_emb.shape[1] != self.subtask_dim:
            raise ValueError(
                f"subtask_emb must have shape (B, {self.subtask_dim}), "
                f"got {tuple(subtask_emb.shape)}"
            )
        if env.dim() != 2 or env.shape[1] != self.env_dim:
            raise ValueError(
                f"env must have shape (B, {self.env_dim}), got {tuple(env.shape)}"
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
        module never samples references itself).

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
        z_t: torch.Tensor,
        subtask_emb: torch.Tensor,
        env: torch.Tensor,
        J: int = _J_GOALS,
        steps: int = _STEPS,
    ) -> torch.Tensor:
        """Sample ``J`` candidate goal latents per context (§4.8, §5.7).

        Forward-Euler integration from ``g^0 ~ N(0, I)`` with ``steps``
        uniform steps; the ``J`` candidates start from independent noise so
        they form a genuine distribution over goals (the Verify–Repair loop
        consumes them as candidates, §5.7 "目標為分佈").

        Args:
            z_t: ``(B, P, d)`` current state latents.
            subtask_emb: ``(B, subtask_dim)`` sub-task text embedding.
            env: ``(B, env_dim)`` J0 envelope summary.
            J: Number of candidate goals per context (default ``J_GOALS=8``).
            steps: Number of forward-Euler integration steps (default 8).

        Returns:
            ``(B, J, P, d)`` sampled goal latents.

        Raises:
            ValueError: On invalid ``J``/``steps`` or shape mismatches.
        """
        if J < 1:
            raise ValueError(f"J must be >= 1, got {J}")
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        self._validate_shapes(None, z_t, subtask_emb, env)
        b = z_t.shape[0]

        cond_tokens = self._encode_cond(z_t, subtask_emb, env)  # (B, P+2, hidden)
        cond_tokens = cond_tokens.repeat_interleave(J, dim=0)  # (B*J, P+2, hidden)

        g = torch.randn(b * J, self.num_patches, self.patch_dim, device=z_t.device, dtype=z_t.dtype)
        dt = 1.0 / steps
        for k in range(steps):
            s = torch.full((b * J,), k / steps, device=z_t.device, dtype=z_t.dtype)
            v = self._velocity(g, s, cond_tokens)
            g = g + dt * v  # forward Euler
        return g.view(b, J, self.num_patches, self.patch_dim)