"""JAGUAR grounding and feasibility heads (J2 grounding + J0 feasibility uplink).

- :class:`GroundingHead` (proposal §4.3, §4.8, §5.7): the J2 VLM decomposer
  anchors sub-task nouns to patch regions of the frozen V-JEPA latent grid
  (e.g. "cup" → table region). Noun embeddings (VLM text encoder) act as
  cross-attention queries over patch tokens; the softmax over patches yields
  soft region masks Ω_r consumed by the spatially decomposed energy (§4.2/§5.3)
  and the Verify–Repair residual signal (§5.7).
- :class:`FeasibilityHead` (proposal §4.7, §5.8): the J0 uplink. A shallow MLP
  over SONIC tracker internal state (CoM / support polygon, commanded-vs-
  executed token deviation, pelvis height/posture) predicts the feasibility
  report m_t = [balance_margin, envelope_shortfall, tracking_error] at ~10 Hz.
  Trained by supervising from tracker internal state without modifying the
  tracker itself (Stage C, plan P6.4). The uplink feeds the J1 predictor as a
  context token, the energy feasibility term (§5.3 term 3), and a summary to
  the J2 verifier. Safety reflex (margin < δ_min → <50 ms stabilization) lives
  in the J0 runtime, not in this module.

Interface contract: INTERFACES.md §4.6. Torch-gated tests: ``tests/test_heads.py``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["GroundingHead", "FeasibilityHead"]


def _pick_num_heads(hidden: int, preferred: int = 4) -> int:
    """Largest divisor of ``hidden`` that is ``<= preferred`` (fallback 1).

    Keeps ``nn.MultiheadAttention`` happy for arbitrary hidden widths while
    preserving the contracted constructor signature.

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


class GroundingHead(nn.Module):
    """Ground sub-task noun embeddings to patch regions (soft masks Ω_r).

    Cross-attention with noun embeddings as queries and patch tokens as
    keys/values; the attention weights are softmaxed over patches and
    returned directly as soft region weights (proposal §4.3: "cup" → table
    region; §5.7: grounding maps nouns to patch regions {Ω_r}). Each noun's
    mask sums to 1 over the P patches; normalization across regions (Σ_r ω_r=1)
    is the caller's responsibility (INTERFACES.md §4.2).

    Args:
        patch_dim: V-JEPA patch feature width ``d`` (384 for ViT-L).
        num_patches: Number of patches ``P`` (576 = (384/16)² at 384px).
        text_dim: Width of the VLM text-encoder noun embeddings.
        hidden: Internal cross-attention width.
    """

    def __init__(
        self,
        patch_dim: int = 384,
        num_patches: int = 576,
        text_dim: int = 256,
        hidden: int = 256,
    ) -> None:
        super().__init__()
        self.patch_dim = patch_dim
        self.num_patches = num_patches
        self.text_dim = text_dim
        self.hidden = hidden
        self.query_proj = nn.Linear(text_dim, hidden)
        self.key_proj = nn.Linear(patch_dim, hidden)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden,
            num_heads=_pick_num_heads(hidden),
            dropout=0.0,
            batch_first=True,
        )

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
            soft region masks Ω_r (non-negative, sum to 1 along ``P``).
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


class FeasibilityHead(nn.Module):
    """J0 feasibility uplink: tracker state → [margin, envelope, tracking] (B,3).

    Shallow MLP mapping SONIC tracker internal state to the feasibility report
    ``m_t = (margin_t, env_t, err_t)`` of proposal §5.8:

    - ``balance_margin``: normalized distance from CoM to the support-polygon
      boundary (``dist(CoM, ∂Support) / scale``);
    - ``envelope_shortfall``: reachability shortfall of the workspace envelope
      under the current posture (squat/kneel/crawl change the envelope — SONIC
      supports pelvis heights 0.3–0.8 m);
    - ``tracking_error``: ‖commanded token − executed token‖ budget (what the
      SONIC critically-damped spring filtered out, §4.7).

    Supervised from tracker internal state at ~10 Hz during training (Stage C,
    plan P6.4); the tracker itself is not modified (§4.7). At inference the output
    feeds the J1 predictor context, the energy feasibility term (§5.3) and the
    J2 verifier summary. Exact supervise field names pending server-side
    SONIC inspection (plan Risk R2).

    Args:
        state_dim: Width of the tracker internal state vector.
        hidden: Hidden width of the shallow MLP.
        out_dim: Output width (3 = the feasibility report; §2 ``FEAS_DIM``).
    """

    def __init__(
        self,
        state_dim: int = 64,
        hidden: int = 128,
        out_dim: int = 3,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.hidden = hidden
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, tracker_state: torch.Tensor) -> torch.Tensor:
        """Predict the feasibility report from tracker internal state.

        Args:
            tracker_state: ``(B, state_dim)`` SONIC tracker internal state
                (CoM/support polygon, command-vs-execution deviation, pelvis
                height/posture; field layout pending Risk R2).

        Returns:
            ``(B, out_dim)`` feasibility report
            ``[balance_margin, envelope_shortfall, tracking_error]``.
        """
        if tracker_state.dim() != 2:
            raise ValueError(
                f"tracker_state must be (B, state_dim); got {tuple(tracker_state.shape)}"
            )
        return self.net(tracker_state)