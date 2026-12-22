"""Latent discriminator for RAG-5 adversarial realism (proposal §7.2 RAG-5).

Scores whether a JEPA patch-latent goal ``g`` is a *real* Stage S reference
latent or an LGF-generated candidate, **conditioned on the context**
``c = (z_t, emb(s_i), env_t)``. Per §7.2 RAG-5 the discriminator judges
"context-matched" pairs only — real and fake latents are always compared
under the *same* ``c`` — so D learns "is this a plausible goal for *this*
sub-task/state?" instead of a global task-level shortcut (防 task-level
捷徑). Architecture per §7.2: context-conditioned patch attention pooling →
2-layer MLP (hidden) → scalar realness; optional spectral normalization;
capacity guard keeps D below the LGF head (§7.2: "D 容量 < LGF 头容量
（或谱归一化）防 D 压垮生成器").

Losses are the hinge variant (§7.2: "损失：hinge 变体（稳）"):
``d_loss = E[max(0, 1 − D(real))] + E[max(0, 1 + D(fake))]`` and
``g_loss = E[max(0, 1 − D(fake))]`` (the LGF adversarial term, weighted by
``λ_GAN`` in ``training/stage_d_rag.py``, Wave 2).

The ``auc()`` method implements the R4 audit metric (§8.14 V.1b) with the
canonical rank-AUC convention of INTERFACES §2. Note the honest boundary
(§7.2): D measures indistinguishability *in V-JEPA feature space*, not
ground-truth realism — R1/R2 reference anchors and OOD human audit are kept.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["LatentDiscriminator", "rank_auc", "SUBTASK_DIM", "ENV_DIM"]

# Canonical summary widths assumed until observed from the cond dict
# (INTERFACES §2; the discriminator signature carries only ``patch_dim``).
SUBTASK_DIM = 256  # sub-task text embedding width (S_DIM)
ENV_DIM = 64  # J0 envelope summary width (d_e)

# Default LGF head width (INTERFACES §3 ``models.lgf.hidden``) — the capacity
# guard reference (§7.2 RAG-5: D capacity < LGF head capacity, or spectral
# normalization).
LGF_HIDDEN_DEFAULT = 512

# Cond-dict keys consumed by this module (§4.5: z_t / subtask_emb / env),
# with canonical ranks from the §2 cond-dict convention. Extra keys in the
# cond dict (goal, proprio) are ignored — each module uses only its own keys.
COND_KEYS: tuple = ("z_t", "subtask_emb", "env")
_KEY_RANK: dict[str, int] = {
    "z_t": 3,  # (B, P, d) patch latents — pooled over patches for context
    "subtask_emb": 2,  # (B, S_DIM)
    "env": 2,  # (B, d_e)
}


def rank_auc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    """Canonical rank AUC (INTERFACES §2 convention; shared with Stage V R4).

    ``rank_auc(pos, neg) = (#{pos > neg} + 0.5 · #{ties}) / (n_pos · n_neg)``.

    Args:
        pos: 1-D tensor (or sequence) of positive ("real") scores.
        neg: 1-D tensor (or sequence) of negative ("fake") scores.

    Returns:
        AUC as a Python float in ``[0, 1]``.

    Raises:
        ValueError: On empty inputs or non-1-D shapes after flattening.
    """
    pos_t = torch.as_tensor(pos).flatten().to(torch.float64)
    neg_t = torch.as_tensor(neg).flatten().to(torch.float64)
    if pos_t.numel() == 0 or neg_t.numel() == 0:
        raise ValueError("rank_auc requires non-empty pos and neg score vectors")
    # Pairwise comparison; sizes here are evaluation-scale (hundreds–thousands).
    gt = pos_t.unsqueeze(1) > neg_t.unsqueeze(0)
    eq = pos_t.unsqueeze(1) == neg_t.unsqueeze(0)
    denom = pos_t.numel() * neg_t.numel()
    return float((gt.sum() + 0.5 * eq.sum()) / denom)


class LatentDiscriminator(nn.Module):
    """Context-conditioned latent discriminator (RAG-5, proposal §7.2).

    Architecture: the context ``c = (z_t, emb(s_i), env_t)`` is encoded by an
    MLP (``z_t`` mean-pooled over patches); patch attention pooling then
    scores the ``P`` patch tokens of ``g`` against the context (softmax over
    patches) and produces a pooled summary; a 2-layer MLP (hidden width)
    maps ``[pooled; context]`` to a scalar realness score — higher is more
    real. Context-matched pairs (same ``c`` for real and fake) are enforced
    by the API: a single cond dict is shared by both sides of every loss.

    Capacity guard (§7.2 RAG-5): when ``hidden >= lgf_hidden`` (the LGF head
    width, default 512), construction raises unless ``spectral_norm=True``
    (in which case a warning is issued) — D must not be able to crush the
    generator.

    Args:
        patch_dim: JEPA feature width ``d`` (384).
        cond_dim: Optional expected *total* cond width
            (``d + S_DIM + ENV_DIM``; canonical default 384+256+64 = 704).
            ``None`` → derived from the cond dict at call time (§4.5).
            When set, a mismatch raises :class:`ValueError`.
        hidden: MLP/pooling width (default 256 < LGF head 512).
        spectral_norm: Wrap linear layers with spectral normalization
            (default True, config ``models.discriminator.spectral_norm``).
        lgf_hidden: LGF head width used by the capacity guard (default 512,
            INTERFACES §3 ``models.lgf.hidden``).

    Note:
        The ``subtask_emb``/``env`` projections assume canonical widths
        (256/64) until the first call observes the actual cond dict; on a
        mismatch they are rebuilt and a warning is issued — re-create any
        optimizer that references the previous cond parameters.
    """

    def __init__(
        self,
        patch_dim: int = 384,
        cond_dim: int | None = None,
        hidden: int = 256,
        spectral_norm: bool = True,
        lgf_hidden: int = LGF_HIDDEN_DEFAULT,
    ) -> None:
        super().__init__()
        if hidden < 2:
            raise ValueError(f"hidden must be >= 2, got {hidden}")
        self.patch_dim = patch_dim
        self.hidden = hidden
        self.spectral_norm = spectral_norm
        self.cond_dim = cond_dim
        self.lgf_hidden = lgf_hidden

        # Capacity guard (§7.2 RAG-5): D must stay below the LGF head,
        # otherwise the generator can be crushed (unless spectral norm).
        if hidden >= lgf_hidden:
            if spectral_norm:
                warnings.warn(
                    f"LatentDiscriminator: hidden ({hidden}) >= lgf_hidden "
                    f"({lgf_hidden}); relying on spectral_norm to keep D from "
                    f"crushing the generator (§7.2 RAG-5 capacity guard).",
                    stacklevel=2,
                )
            else:
                raise ValueError(
                    f"LatentDiscriminator capacity guard (§7.2 RAG-5): hidden "
                    f"({hidden}) must be < lgf_hidden ({lgf_hidden}) unless "
                    f"spectral_norm=True."
                )

        # Assumed summary widths; rebuilt on first call if the cond dict
        # differs (see ``_ensure_cond_encoder``).
        self._subtask_dim = SUBTASK_DIM
        self._env_dim = ENV_DIM

        self.ctx_proj = self._sn(nn.Linear(patch_dim + SUBTASK_DIM + ENV_DIM, hidden))
        self.patch_value = self._sn(nn.Linear(patch_dim, hidden))
        self.attn_score = self._sn(nn.Linear(2 * hidden, 1))
        self.mlp = nn.Sequential(
            self._sn(nn.Linear(2 * hidden, hidden)),
            nn.GELU(),
            self._sn(nn.Linear(hidden, 1)),
        )

    def _sn(self, layer: nn.Linear) -> nn.Linear:
        """Optionally wrap a linear layer with spectral normalization."""
        if not self.spectral_norm:
            return layer
        # torch >= 2.1: parametrizations API; legacy fallback for older 2.x.
        try:
            return nn.utils.parametrizations.spectral_norm(layer)
        except AttributeError:  # pragma: no cover — torch < 2.1
            return nn.utils.spectral_norm(layer)

    # ------------------------------------------------------------------
    # cond-dict handling
    # ------------------------------------------------------------------

    def _observed_cond_dims(self, cond: dict) -> dict[str, int]:
        """Validate cond keys and read per-key feature widths.

        Args:
            cond: Cond dict (§2); must carry ``z_t``, ``subtask_emb``, ``env``.

        Returns:
            Mapping key → last-dim width.

        Raises:
            ValueError: On missing keys or wrong ranks.
        """
        missing = [k for k in COND_KEYS if k not in cond]
        if missing:
            raise ValueError(
                f"cond dict is missing required key(s) {missing}; "
                f"LatentDiscriminator requires {list(COND_KEYS)} (§4.5)"
            )
        dims: dict[str, int] = {}
        for k in COND_KEYS:
            t = cond[k]
            if t.dim() != _KEY_RANK[k]:
                raise ValueError(
                    f"cond['{k}'] must be (B, P, d) for z_t or (B, dim) for "
                    f"summary vectors (INTERFACES §2), got shape {tuple(t.shape)}"
                )
            dims[k] = int(t.shape[-1])
        if dims["z_t"] != self.patch_dim:
            raise ValueError(
                f"cond['z_t'] width {dims['z_t']} != patch_dim {self.patch_dim}"
            )
        return dims

    def _ensure_cond_encoder(self, cond: dict) -> None:
        """Validate the cond dict and rebuild projections if widths changed.

        Args:
            cond: Cond dict (§2).

        Raises:
            ValueError: On missing keys, wrong ranks, or ``cond_dim`` mismatch.
        """
        dims = self._observed_cond_dims(cond)
        if self.cond_dim is not None:
            total = sum(dims.values())
            if total != self.cond_dim:
                raise ValueError(
                    f"cond_dim={self.cond_dim} but observed total cond width "
                    f"{total} (per-key {dims})"
                )
        if dims["subtask_emb"] != self._subtask_dim or dims["env"] != self._env_dim:
            warnings.warn(
                f"LatentDiscriminator: cond widths subtask/env "
                f"({self._subtask_dim}/{self._env_dim}) -> "
                f"({dims['subtask_emb']}/{dims['env']}); cond projection "
                f"rebuilt — re-create any optimizer that references the "
                f"previous cond parameters.",
                stacklevel=3,
            )
            self._subtask_dim = dims["subtask_emb"]
            self._env_dim = dims["env"]
            ref = next(self.parameters())  # inherit the model's device/dtype
            self.ctx_proj = self._sn(
                nn.Linear(self.patch_dim + self._subtask_dim + self._env_dim, self.hidden)
            ).to(device=ref.device, dtype=ref.dtype)

    @staticmethod
    def _check_batch(cond: dict, batch: int, what: str) -> None:
        """Check that every cond tensor shares the given batch size.

        Args:
            cond: Cond dict (§2).
            batch: Expected leading batch dimension.
            what: Name used in the error message.

        Raises:
            ValueError: On a batch-size mismatch.
        """
        for k in COND_KEYS:
            if cond[k].shape[0] != batch:
                raise ValueError(
                    f"cond['{k}'] batch {cond[k].shape[0]} != {what} batch {batch}"
                )

    def _encode_context(self, cond: dict) -> torch.Tensor:
        """Encode the context vector ``(B, hidden)`` from the cond dict.

        ``z_t`` is mean-pooled over patches (§2 pooling convention).

        Args:
            cond: Cond dict with ``z_t``/``subtask_emb``/``env``.

        Returns:
            ``(B, hidden)`` context vector.
        """
        z_pool = cond["z_t"].mean(dim=1)  # (B, d)
        ctx_in = torch.cat([z_pool, cond["subtask_emb"], cond["env"]], dim=-1)
        return self.ctx_proj(ctx_in)

    # ------------------------------------------------------------------
    # scoring / losses
    # ------------------------------------------------------------------

    def forward(self, g: torch.Tensor, cond: dict) -> torch.Tensor:
        """Score realness of patch latents ``g`` under context ``cond``.

        Context-conditioned patch attention pooling: softmax attention over
        the ``P`` patch tokens of ``g`` (queries modulated by the context),
        pooled summary concatenated with the context, then a 2-layer MLP
        (hidden) → scalar (§7.2 RAG-5 architecture).

        Args:
            g: ``(B, P, d)`` patch latents to judge (real reference or
                LGF-generated candidate).
            cond: Cond dict with keys ``z_t`` (``(B, P, d)``),
                ``subtask_emb`` (``(B, S_DIM)``), ``env`` (``(B, d_e)``).

        Returns:
            ``(B,)`` realness scores — higher is more real.

        Raises:
            ValueError: On shape, batch, or cond-key/dim mismatches.
        """
        if g.dim() != 3 or g.shape[-1] != self.patch_dim:
            raise ValueError(
                f"g must have shape (B, P, {self.patch_dim}), got {tuple(g.shape)}"
            )
        self._ensure_cond_encoder(cond)
        self._check_batch(cond, g.shape[0], "g")

        ctx = self._encode_context(cond)  # (B, hidden)
        v = self.patch_value(g)  # (B, P, hidden)
        p = v.shape[1]
        ctx_exp = ctx.unsqueeze(1).expand(-1, p, -1)  # (B, P, hidden)
        score = self.attn_score(torch.cat([v, ctx_exp], dim=-1)).squeeze(-1)  # (B, P)
        w = torch.softmax(score, dim=-1)
        pooled = (w.unsqueeze(-1) * v).sum(dim=1)  # (B, hidden)
        out = self.mlp(torch.cat([pooled, ctx], dim=-1))  # (B, 1)
        return out.squeeze(-1)  # (B,)

    def d_loss(self, real: torch.Tensor, fake: torch.Tensor, cond: dict) -> torch.Tensor:
        """Discriminator hinge loss on context-matched pairs (§7.2 RAG-5).

        ``E[max(0, 1 − D(real))] + E[max(0, 1 + D(fake))]`` — the *same*
        cond dict is used for both sides (context pairing, 防 task-level
        shortcuts).

        Args:
            real: ``(B, P, d)`` real reference latents (Stage S ``z*_i``).
            fake: ``(B, P, d)`` LGF-generated latents, paired with ``real``
                per context.
            cond: Cond dict shared by both sides (same batch ``B``).

        Returns:
            Scalar hinge loss tensor.

        Raises:
            ValueError: On batch mismatch between the two sides or cond.
        """
        if real.shape[0] != fake.shape[0]:
            raise ValueError(
                f"context-matched pairs required (§7.2 RAG-5): real batch "
                f"{real.shape[0]} != fake batch {fake.shape[0]}"
            )
        d_real = self.forward(real, cond)
        d_fake = self.forward(fake, cond)
        return F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()

    def g_loss(self, fake: torch.Tensor, cond: dict) -> torch.Tensor:
        """Generator (LGF) adversarial hinge term (§7.2 RAG-5).

        ``E[max(0, 1 − D(fake))]`` — pushes generated goals toward the real
        side; weighted by ``λ_GAN`` in ``training/stage_d_rag.py`` (Wave 2).

        Args:
            fake: ``(B, P, d)`` LGF-generated latents.
            cond: Cond dict for the paired contexts.

        Returns:
            Scalar hinge loss tensor.
        """
        d_fake = self.forward(fake, cond)
        return F.relu(1.0 - d_fake).mean()

    @torch.no_grad()
    def auc(self, real: torch.Tensor, fake: torch.Tensor, cond: dict) -> float:
        """R4 audit AUC of D on context-matched held-out pairs (§8.14 V.1b).

        Scores ``real`` and ``fake`` under the same cond dict and returns the
        canonical rank AUC (INTERFACES §2:
        ``(#{pos>neg} + 0.5·#{ties}) / (n·m)``). Target: ≤ 0.65 【目標】
        (≈ indistinguishable); AUC → 1.0 means the generated distribution is
        detectably fake (§7.2).

        Args:
            real: ``(B, P, d)`` real reference latents.
            fake: ``(B, P, d)`` generated latents (same batch size — pairs
                share each context).
            cond: Cond dict shared by both sides.

        Returns:
            AUC as a Python float.

        Raises:
            ValueError: On batch mismatch between the two sides or cond.
        """
        if real.shape[0] != fake.shape[0]:
            raise ValueError(
                f"context-matched pairs required (§7.2 RAG-5): real batch "
                f"{real.shape[0]} != fake batch {fake.shape[0]}"
            )
        d_real = self.forward(real, cond)
        d_fake = self.forward(fake, cond)
        return rank_auc(d_real, d_fake)