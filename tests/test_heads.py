"""Grounding/feasibility head tests (proposal §4.3, §4.6–§4.7; INTERFACES.md §4.6).

Torch-gated: skipped where torch is absent (the local env has no torch;
server runs the full set). Covers GroundingHead output shape (B,n,P) +
per-noun softmax normalization, FeasibilityHead shape (B,3), input
validation, and gradient flow.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from jaguar.models.heads import (  # noqa: E402
    FeasibilityHead,
    GroundingHead,
)


def test_grounding_head_shapes_and_softmax() -> None:
    """Output is (B,n,P); each noun's mask is non-negative and sums to 1."""
    head = GroundingHead(patch_dim=32, num_patches=16, text_dim=8, hidden=16)
    torch.manual_seed(0)
    noun_embs = torch.randn(2, 3, 8)
    patch_tokens = torch.randn(2, 16, 32)
    masks = head(noun_embs, patch_tokens)
    assert masks.shape == (2, 3, 16)
    assert (masks >= 0).all()
    assert torch.allclose(masks.sum(dim=-1), torch.ones(2, 3), atol=1e-5)


def test_grounding_head_canonical_dims() -> None:
    """Contract defaults (d=384, P=576, text=256, hidden=256) produce (B,n,P)."""
    head = GroundingHead()
    torch.manual_seed(1)
    masks = head(torch.randn(1, 2, 256), torch.randn(1, 576, 384))
    assert masks.shape == (1, 2, 576)
    assert torch.allclose(masks.sum(dim=-1), torch.ones(1, 2), atol=1e-5)


def test_grounding_head_rejects_malformed_inputs() -> None:
    """Batch mismatch and wrong rank raise ValueError."""
    head = GroundingHead(patch_dim=8, num_patches=4, text_dim=4, hidden=8)
    with pytest.raises(ValueError):
        head(torch.randn(2, 1, 4), torch.randn(3, 4, 8))  # batch mismatch
    with pytest.raises(ValueError):
        head(torch.randn(2, 4), torch.randn(2, 4, 8))  # noun_embs not 3-D


def test_feasibility_head_shapes() -> None:
    """Tracker state (B,state_dim) → feasibility report (B,3) (§4.7/§5.8)."""
    head = FeasibilityHead()  # contract defaults: state_dim=64, hidden=128, out=3
    torch.manual_seed(2)
    out = head(torch.randn(5, 64))
    assert out.shape == (5, 3)
    custom = FeasibilityHead(state_dim=10, hidden=7, out_dim=3)
    assert custom(torch.randn(2, 10)).shape == (2, 3)


def test_feasibility_head_rejects_malformed_input() -> None:
    """Missing batch dim raises ValueError."""
    head = FeasibilityHead()
    with pytest.raises(ValueError):
        head(torch.randn(64))


def test_heads_gradient_flow() -> None:
    """Gradients reach the head parameters through the forward pass."""
    gh = GroundingHead(patch_dim=8, num_patches=4, text_dim=4, hidden=8)
    fh = FeasibilityHead(state_dim=6, hidden=5)
    gh.zero_grad(set_to_none=True)
    fh.zero_grad(set_to_none=True)
    masks = gh(torch.randn(2, 1, 4), torch.randn(2, 4, 8))
    feas = fh(torch.randn(2, 6))
    (masks.sum() + feas.sum()).backward()
    for param in (
        gh.query_proj.weight,
        gh.key_proj.weight,
        gh.attn.in_proj_weight,
        fh.net[0].weight,
        fh.net[2].weight,
    ):
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
    assert gh.query_proj.weight.grad.abs().sum() > 0
    assert fh.net[0].weight.grad.abs().sum() > 0