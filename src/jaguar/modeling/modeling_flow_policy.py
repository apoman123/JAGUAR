"""FlowPolicyHead — conditional flow-matching action policy head (J1-C).

Transformers-style modeling refactor (W4 / plan item P10.3; INTERFACES §6):
the head is a :class:`~transformers.PreTrainedModel` driven by
:class:`~jaguar.modeling.configuration_jaguar.JaguarFlowPolicyConfig`
(config-first construction; ``save_pretrained`` / ``from_pretrained`` work
out of the box). The §4.3 contract is unchanged — class name, method
signatures (:meth:`~FlowPolicyHead.fm_loss`, :meth:`~FlowPolicyHead.sample`),
return shapes, and the five cond-dict keys ``z_t / goal / subtask_emb /
proprio / env`` (INTERFACES §2/§4.3).

DiT-style conditional flow matching over SONIC action chunks, following the
GR00T N1.7 System-1 pattern: action tokens with self-attention, AdaLN
injection of the flow time ``s``, and cross-attention onto System-2 condition
tokens built from the cond-dict keys (``z_t``/``goal`` are patch latents,
mean-pooled over patches before projection; §4.3 permits pooling).

- Training (:meth:`FlowPolicyHead.fm_loss`): Beta-weighted timestep sampling
  (π0/GR00T 式, ``s ~ Beta(concentration1=1.0, concentration0=beta_s)``),
  interpolation ``a^s = s·a1 + (1−s)·ε`` with ``ε ~ N(0, I)``, and velocity
  regression ``u = a1 − ε`` (§5.4(i)).
- Inference (:meth:`FlowPolicyHead.sample`): forward-Euler integration from
  noise under the single-context (batch 1) contract (INTERFACES §2). Fast
  path ``n=1, steps=4`` (K_e=4, §4.4 v0.14); escalation path ``n=32``
  candidate chunks feeding the planner's latent verify + CEM stage
  (§5.4(i)).

Cond-width rebuild (INTERFACES §6.3): with ``config.cond_dim=None`` the cond
projections are built eagerly at the canonical widths
(384/384/256/256/64 — INTERFACES §2). If a call observes different widths,
the projections are rebuilt and a :class:`UserWarning` is issued — trainers
must pin ``cond_dim`` (or run a warm-up call) BEFORE creating the optimizer.

Clarification (§4.4 box, "LGF ≠ J1 flow policy head"): the LGF
(:mod:`jaguar.modeling.modeling_lgf`) draws *goal* latents in JEPA patch
space (System 2, ~0.5–2 Hz, one call per sub-task); this head draws *action
chunks* (System 1, 5–10 Hz, one call per replanning cycle). Both use
conditional flow matching as a generation tool, but they model different
distributions for different consumers.
"""

from __future__ import annotations

import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel

from jaguar.modeling.configuration_jaguar import JaguarFlowPolicyConfig

__all__ = [
    "FlowPolicyHead",
    "COND_KEYS",
    "PATCH_DIM",
    "SUBTASK_DIM",
    "PROPRIO_DIM",
    "ENV_DIM",
]

# Canonical widths (INTERFACES §2). These are the *assumed* cond-dict widths
# used for eager construction of the cond projections; if a call observes
# different widths, the projections are rebuilt (with a warning).
PATCH_DIM = 384  # ViT-L feature width d (frozen V-JEPA patch latents)
SUBTASK_DIM = 256  # sub-task text embedding width (S_DIM)
PROPRIO_DIM = 256  # proprioceptive encoder output width (d_u)
ENV_DIM = 64  # J0 envelope summary width (d_e)

# Cond-dict keys consumed by this module (INTERFACES §4.3: all five), with
# the canonical ranks from the §2 cond-dict convention.
COND_KEYS: tuple = ("z_t", "goal", "subtask_emb", "proprio", "env")
_KEY_RANK: dict[str, int] = {
    "z_t": 3,  # (B, P, d) patch latents
    "goal": 3,  # (B, P, d) patch latents
    "subtask_emb": 2,  # (B, S_DIM)
    "proprio": 2,  # (B, d_u)
    "env": 2,  # (B, d_e)
}

# Fourier-feature count for the flow-time embedding (s in [0, 1]).
_N_TIME_FREQS = 32

# Marker attribute tagging the adaLN-Zero modulation Linear so that
# ``_init_weights`` can zero-init it (INTERFACES §6.3: custom inits live in
# ``_init_weights``; the transformers base init would otherwise overwrite
# the DiT zero-init with normal(0, 0.02)).
_ADA_LN_MARKER = "_jaguar_ada_ln_zero_init"


class _DiTBlock(nn.Module):
    """One DiT-style block: AdaLN-modulated self-attn + cross-attn + MLP.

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
        # adaLN-Zero (DiT): zero-init modulation so every block starts as an
        # identity map — stabilizes early flow-matching training (§5.4(i))。
        # 標記交給模型的 ``_init_weights``：post_init 的 transformers 基礎
        # 初始化會以 normal(0, 0.02) 覆蓋所有 Linear，marker 確保 adaLN 調變
        # 層維持 zero-init（INTERFACES §6.3）。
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
            x: ``(B, T, hidden)`` token stream.
            emb: ``(B, hidden)`` flow-time embedding.
            cond_tokens: ``(B, N, hidden)`` condition tokens (cross-attn KV).

        Returns:
            ``(B, T, hidden)`` updated token stream.
        """
        mod = self.ada_ln(emb)  # (B, 6*hidden)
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


class FlowPolicyHead(PreTrainedModel):
    """Conditional flow-matching action policy head (J1-C, proposal §4.4).

    Architecture (GR00T N1.7-style DiT): ``chunk`` action tokens
    (``action_dim`` → ``hidden``) run through ``depth`` blocks of
    self-attention + AdaLN(flow time ``s``) + cross-attention onto cond-dict
    tokens, then a linear head back to ``action_dim``. The cond dict keys
    ``z_t``/``goal`` (patch latents ``(B, P, d)``) are mean-pooled over
    patches; ``subtask_emb``/``proprio``/``env`` are projected as-is (§4.3
    permits pooling/concatenation of the cond keys).

    Args:
        config: :class:`JaguarFlowPolicyConfig` carrying every hyperparameter
            (``action_dim``, ``chunk``, ``cond_dim``, ``hidden``, ``depth``,
            ``heads``, ``beta_s``). ``cond_dim=None`` → per-key widths are
            derived from the cond dict at call time (INTERFACES §4.3/§6.3).

    Note:
        The cond projections are built eagerly with canonical widths
        (INTERFACES §2). If the first call observes different widths, they are
        rebuilt and a warning is issued — re-create any optimizer that
        references the previous cond parameters.
    """

    config_class = JaguarFlowPolicyConfig

    def __init__(self, config: JaguarFlowPolicyConfig) -> None:
        super().__init__(config)
        self.action_in = nn.Linear(config.action_dim, config.hidden)
        self.pos_embed = nn.Parameter(
            torch.randn(1, config.chunk, config.hidden) * 0.02
        )
        # Flow-time embedding: Fourier features of s in [0, 1] → hidden.
        self.register_buffer(
            "time_freqs",
            math.pi * torch.arange(1, _N_TIME_FREQS + 1, dtype=torch.float32),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(2 * _N_TIME_FREQS, config.hidden),
            nn.GELU(),
            nn.Linear(config.hidden, config.hidden),
        )
        self.blocks = nn.ModuleList(
            _DiTBlock(config.hidden, config.heads) for _ in range(config.depth)
        )
        self.norm_f = nn.LayerNorm(config.hidden)
        self.out_proj = nn.Linear(config.hidden, config.action_dim)

        # Cond projections: canonical widths assumed (INTERFACES §2); rebuilt
        # on the first call if the actual cond dict differs (see
        # ``_ensure_cond_encoder``).
        self._cond_dims: dict[str, int] = {
            "z_t": PATCH_DIM,
            "goal": PATCH_DIM,
            "subtask_emb": SUBTASK_DIM,
            "proprio": PROPRIO_DIM,
            "env": ENV_DIM,
        }
        self.cond_proj = self._build_cond_proj()
        self.post_init()

    # ------------------------------------------------------------------
    # transformers init hook (INTERFACES §6.3)
    # ------------------------------------------------------------------

    def _init_weights(self, module: nn.Module) -> None:
        """Custom initialization hook (INTERFACES §6.3).

        adaLN-Zero modulation layers are zero-initialized (DiT convention,
        §5.4(i)); the raw action-token positional embedding follows its eager
        ``N(0, 0.02)`` init; every other module falls through to the
        transformers base scheme (Linear normal(0, 0.02), LayerNorm
        ones/zeros, MultiheadAttention reset).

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
    # cond-dict handling
    # ------------------------------------------------------------------

    def _build_cond_proj(self) -> nn.ModuleDict:
        """Build one ``Linear(dim_k → hidden)`` projection per cond key."""
        return nn.ModuleDict(
            {
                k: nn.Linear(d, self.config.hidden)
                for k, d in self._cond_dims.items()
            }
        )

    def _observed_cond_dims(self, cond: dict) -> dict[str, int]:
        """Validate cond keys and read per-key feature widths.

        Args:
            cond: Cond dict (INTERFACES §2).

        Returns:
            Mapping key → last-dim width (before patch pooling).

        Raises:
            ValueError: If a required key is missing or a value has an
                unsupported rank.
        """
        missing = [k for k in COND_KEYS if k not in cond]
        if missing:
            raise ValueError(
                f"cond dict is missing required key(s) {missing}; "
                f"FlowPolicyHead requires {list(COND_KEYS)} (INTERFACES §2/§4.3)"
            )
        dims: dict[str, int] = {}
        for k in COND_KEYS:
            t = cond[k]
            if t.dim() != _KEY_RANK[k]:
                raise ValueError(
                    f"cond['{k}'] must be (B, P, d) for patch latents or "
                    f"(B, dim) for summary vectors (INTERFACES §2), "
                    f"got shape {tuple(t.shape)}"
                )
            dims[k] = int(t.shape[-1])
        return dims

    def _ensure_cond_encoder(self, cond: dict) -> None:
        """Validate the cond dict and rebuild projections if widths changed.

        Args:
            cond: Cond dict (INTERFACES §2).

        Raises:
            ValueError: On missing keys, unsupported ranks, or an explicit
                ``cond_dim`` mismatch.
        """
        dims = self._observed_cond_dims(cond)
        if self.config.cond_dim is not None:
            total = sum(dims.values())
            if total != self.config.cond_dim:
                raise ValueError(
                    f"cond_dim={self.config.cond_dim} but observed total cond width "
                    f"{total} (per-key {dims})"
                )
        if dims != self._cond_dims:
            # 觀測到非正則寬度 → rebuild projections + UserWarning；trainer 须
            # 在建立 optimizer 前 pin cond_dim 或先做 warm-up call（§6.3）。
            warnings.warn(
                f"FlowPolicyHead: cond widths {self._cond_dims} -> {dims}; cond "
                f"projections rebuilt — re-create any optimizer that references "
                f"the previous cond parameters.",
                stacklevel=3,
            )
            self._cond_dims = dims
            ref = next(self.parameters())  # inherit the model's device/dtype
            rebuilt = self._build_cond_proj()
            with torch.no_grad():
                rebuilt.apply(self._init_weights)  # 與主體一致的初始化方案
            self.cond_proj = rebuilt.to(device=ref.device, dtype=ref.dtype)

    def _check_batch(self, cond: dict, batch: int, what: str) -> None:
        """Check that every cond tensor shares the given batch size.

        Args:
            cond: Cond dict (INTERFACES §2).
            batch: Expected leading batch dimension.
            what: Name used in the error message (e.g. ``"a1"``).

        Raises:
            ValueError: On a batch-size mismatch.
        """
        for k in COND_KEYS:
            if cond[k].shape[0] != batch:
                raise ValueError(
                    f"cond['{k}'] batch {cond[k].shape[0]} != {what} batch {batch}"
                )

    def _encode_cond(self, cond: dict) -> torch.Tensor:
        """Encode the cond dict into ``(B, len(COND_KEYS), hidden)`` tokens.

        ``z_t``/``goal`` patch latents ``(B, P, d)`` are mean-pooled over the
        patch axis first (§2 pooling convention; §4.3 permits pooling).

        Args:
            cond: Cond dict with all five keys (validated by caller).

        Returns:
            ``(B, 5, hidden)`` condition tokens for cross-attention.
        """
        tokens = []
        for k in COND_KEYS:
            t = cond[k]
            if t.dim() == 3:
                t = t.mean(dim=1)  # (B, P, d) → (B, d)
            tokens.append(self.cond_proj[k](t))
        return torch.stack(tokens, dim=1)

    # ------------------------------------------------------------------
    # flow-matching core (§5.4(i))
    # ------------------------------------------------------------------

    def _time_features(self, s: torch.Tensor) -> torch.Tensor:
        """Fourier features of the flow time.

        Args:
            s: ``(B,)`` flow time in ``[0, 1]``.

        Returns:
            ``(B, 2 * _N_TIME_FREQS)`` sinusoidal features.
        """
        ang = s.to(self.time_freqs.dtype).unsqueeze(-1) * self.time_freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def _sample_t(
        self, batch: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Sample flow times from the Beta-weighted distribution (§4.3).

        π0/GR00T-style Beta weighting: ``s ~ Beta(concentration1=1.0,
        concentration0=beta_s)``, density ``∝ (1−s)^(beta_s−1)``. With the
        default ``beta_s=0.999`` this is near-uniform with a slight tilt
        toward the data end ``s→1``; smaller ``beta_s`` tilts further toward
        ``s→1``, larger toward ``s→0``.

        Args:
            batch: Number of samples.
            device: Target device.
            dtype: Target dtype.

        Returns:
            ``(batch,)`` flow times in ``[0, 1]``.
        """
        s = torch.distributions.Beta(
            concentration1=1.0, concentration0=self.config.beta_s
        ).sample(torch.Size([batch]))
        return s.to(device=device, dtype=dtype)

    def _velocity(
        self, a_s: torch.Tensor, s: torch.Tensor, cond_tokens: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate the velocity field ``v_ψ(a^s, s | cond)``.

        Args:
            a_s: ``(B, chunk, action_dim)`` noisy action chunk.
            s: ``(B,)`` flow time.
            cond_tokens: ``(B, N, hidden)`` condition tokens.

        Returns:
            ``(B, chunk, action_dim)`` predicted velocity.
        """
        x = self.action_in(a_s) + self.pos_embed
        emb = self.time_mlp(self._time_features(s))
        for block in self.blocks:
            x = block(x, emb, cond_tokens)
        return self.out_proj(self.norm_f(x))

    def fm_loss(self, a1: torch.Tensor, cond: dict) -> torch.Tensor:
        """Conditional flow-matching training loss (§5.4(i), §4.3).

        Samples ``s`` from the Beta-weighted distribution, interpolates
        ``a^s = s·a1 + (1−s)·ε`` with ``ε ~ N(0, I)``, and regresses the
        velocity field onto ``u = a1 − ε`` (mean squared error over all
        elements — i.e. ``E‖v−u‖²`` up to a constant factor).

        Args:
            a1: ``(B, chunk, action_dim)`` target action chunk (SONIC tokens).
            cond: Cond dict with keys ``z_t, goal, subtask_emb, proprio, env``
                (INTERFACES §2/§4.3). ``z_t``/``goal`` are ``(B, P, d)`` patch
                latents (mean-pooled over patches); the rest are ``(B, dim)``.

        Returns:
            Scalar FM loss tensor.

        Raises:
            ValueError: On shape, batch, or cond-key/dim mismatches.
        """
        chunk = self.config.chunk
        action_dim = self.config.action_dim
        if a1.dim() != 3 or a1.shape[1] != chunk or a1.shape[2] != action_dim:
            raise ValueError(
                f"a1 must have shape (B, {chunk}, {action_dim}), "
                f"got {tuple(a1.shape)}"
            )
        self._ensure_cond_encoder(cond)
        self._check_batch(cond, a1.shape[0], "a1")

        eps = torch.randn_like(a1)
        s = self._sample_t(a1.shape[0], a1.device, a1.dtype)
        s_b = s.unsqueeze(1).unsqueeze(2)  # (B, 1, 1)
        a_s = s_b * a1 + (1.0 - s_b) * eps  # a^s = s·a1 + (1−s)·ε
        u = a1 - eps  # target velocity u = a1 − ε (§5.4(i))

        cond_tokens = self._encode_cond(cond)
        v = self._velocity(a_s, s, cond_tokens)
        return F.mse_loss(v, u)

    @torch.no_grad()
    def sample(self, cond: dict, n: int = 1, steps: int = 4) -> torch.Tensor:
        """Forward-Euler sampling of action chunks from noise (§4.4, §5.4(i)).

        Integrates the learned velocity field from ``a^0 ~ N(0, I)`` with
        ``steps`` uniform Euler steps. Fast path: ``n=1, steps=4`` (K_e=4,
        GR00T N1.7 magnitude, §4.4 v0.14). Escalation path: ``n=32``
        candidate chunks for the planner's latent verify + CEM stage
        (§5.4(i)).

        Args:
            cond: Single-context cond dict; its batch must be ``1``
                (INTERFACES §2 batch convention — the planner calls
                single-sample inference with B=1).
            n: Number of candidate chunks to sample (fast path 1, escalation
                32; planner keys ``k_fast_n``/``k_esc_n``, §3).
            steps: Number of forward-Euler integration steps.

        Returns:
            ``(n, chunk, action_dim)`` sampled action chunks.

        Raises:
            ValueError: On invalid ``n``/``steps``, or a cond batch > 1.
        """
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        self._ensure_cond_encoder(cond)
        b = cond["z_t"].shape[0]
        if b != 1:
            # 單樣推理契約：planner 以 B=1 呼叫（INTERFACES §2 批次慣例）。
            raise ValueError(
                f"sample() expects a single-context cond (batch 1, INTERFACES "
                f"§2 batch convention); got batch {b}. Call per context or "
                f"replicate the cond dict."
            )
        cond_tokens = self._encode_cond(cond).expand(n, -1, -1)

        ref = cond["z_t"]
        x = torch.randn(
            n, self.config.chunk, self.config.action_dim,
            device=ref.device, dtype=ref.dtype,
        )
        dt = 1.0 / steps
        for k in range(steps):
            s = torch.full(
                (n,), k / steps, device=ref.device, dtype=ref.dtype
            )
            v = self._velocity(x, s, cond_tokens)
            x = x + dt * v  # forward Euler: a^(s+dt) = a^s + dt·v(a^s, s)
        return x