"""Frozen V-JEPA 2.1 visual encoder wrapper (proposal §4.1).

Every JAGUAR module consumes patch-level dense features from this wrapper:
``encode`` returns ``(B, P, d)`` patch latents and ``encode_pooled`` returns
``(B, d)`` global features. The encoder is always frozen (no gradients).

When the official V-JEPA 2.1 repo/weights are unavailable (or the installed
API differs — plan Risk R1), the wrapper falls back to :class:`MockVJEPA`:
a deterministic random-init ViT-style encoder with realistic shapes so the
full pipeline can be smoke-tested. Mock output is always labeled
``MOCK — pipeline check only, not research results``.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

__all__ = ["VJEPAEncoder", "MockVJEPA", "MOCK_LABEL"]

MOCK_LABEL = "MOCK — pipeline check only, not research results"


class MockVJEPA(nn.Module):
    """Deterministic random-init ViT-style encoder for pipeline smoke tests.

    Shapes follow V-JEPA 2.1 conventions (patch-16 at 384px → 576 patches,
    d=384 for ViT-L width) but content is random and seed-fixed. Outputs are
    NOT research results.

    Args:
        patch_size: Patch edge in pixels.
        resolution: Input resolution (H=W).
        dim: Feature width (384 = ViT-L).
        depth: Transformer blocks (small default keeps CPU smoke fast).
        heads: Attention heads.
        seed: Init RNG seed (deterministic across runs).
    """

    def __init__(
        self,
        patch_size: int = 16,
        resolution: int = 384,
        dim: int = 384,
        depth: int = 2,
        heads: int = 6,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.resolution = resolution
        self.dim = dim
        self.num_patches = (resolution // patch_size) ** 2
        self.patch_embed = nn.Conv2d(
            3, dim, kernel_size=patch_size, stride=patch_size
        )
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=4 * dim,
            batch_first=True,
            activation="gelu",
            dropout=0.0,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for param in self.parameters():
                if param.dtype.is_floating_point:
                    param.normal_(generator=gen, std=0.02)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images to patch latents.

        Args:
            images: ``(B, 3, H, W)`` tensor.

        Returns:
            ``(B, P, d)`` patch-level features.
        """
        x = self.patch_embed(images).flatten(2).transpose(1, 2)
        return self.norm(self.blocks(x))

    def forward_pooled(self, images: torch.Tensor) -> torch.Tensor:
        """Mean-pooled global features.

        Args:
            images: ``(B, 3, H, W)`` tensor.

        Returns:
            ``(B, d)`` global features.
        """
        return self.forward(images).mean(dim=1)


class VJEPAEncoder:
    """Frozen V-JEPA 2.1 wrapper with graceful mock fallback.

    Args:
        weights_path: Official checkpoint/repo path (``None`` → mock fallback).
        variant: ``vitl`` (default); ``vitb``/``vitg`` exist upstream.
        resolution: Input resolution (default 384; LocoMan protocol input is
            672×376 left-head cam — resize/crop handled by the data pipeline).
        views: Camera views (LocoMan main results: 1; multi-view = ablation A7).
        mock: Force the mock encoder regardless of weights availability.
        seed: Mock RNG seed.
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        variant: str = "vitl",
        resolution: int = 384,
        views: int = 1,
        mock: bool = False,
        seed: int = 0,
    ) -> None:
        self.variant = variant
        self.resolution = resolution
        self.views = views
        self.is_mock = False
        self._patch_dim: Optional[int] = None
        self._num_patches: Optional[int] = None
        model: nn.Module
        if mock:
            model = MockVJEPA(resolution=resolution, seed=seed)
            self.is_mock = True
            logger.warning("VJEPAEncoder: %s", MOCK_LABEL)
        else:
            try:
                model = self._load_official(weights_path, resolution)
            except Exception as exc:
                logger.warning(
                    "VJEPAEncoder: official load failed (%s); falling back to "
                    "MockVJEPA. %s",
                    exc,
                    MOCK_LABEL,
                )
                model = MockVJEPA(resolution=resolution, seed=seed)
                self.is_mock = True
        self._model = model
        self._model.eval()
        for param in self._model.parameters():
            param.requires_grad_(False)

    def _load_official(
        self, weights_path: Optional[str], resolution: int
    ) -> nn.Module:
        """Adapter point for the official vjepa2 API (verify on server, Risk R1).

        Args:
            weights_path: Checkpoint/repo directory.
            resolution: Input resolution.

        Returns:
            Frozen encoder module exposing patch features ``(B, P, d)``.

        Raises:
            RuntimeError: Until the server-side adapter is filled in — the
                constructor then falls back to mock with a warning.
        """
        if weights_path is None:
            raise RuntimeError("weights_path not configured")
        # TODO(server): wire to the installed facebookresearch/vjepa2 version,
        # e.g. build config for variant/resolution, load checkpoint, expose
        # .forward_features(images) -> (B, P, d); also set
        # self._patch_dim / self._num_patches after loading.
        raise RuntimeError(
            "official V-JEPA 2.1 loading is an adapter point (plan Risk R1); "
            "fill in _load_official against the installed vjepa2 version"
        )

    # -- inference ---------------------------------------------------------

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images to patch-level latents (frozen, no grad).

        Args:
            images: ``(B, 3, H, W)`` or ``(B, V, 3, H, W)`` — multi-view
                encodes each view independently and concatenates patch tokens.

        Returns:
            ``(B, P_total, d)`` patch latents.
        """
        if images.dim() == 5:
            batch, views = images.shape[:2]
            flat = images.reshape(batch * views, *images.shape[2:])
            z = self._encode_single(flat)
            return z.reshape(batch, views * z.shape[1], z.shape[2])
        return self._encode_single(images)

    def _encode_single(self, images: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, 3, H, W)`` through the underlying module."""
        if isinstance(self._model, MockVJEPA):
            return self._model(images)
        fn = getattr(self._model, "forward_features", None) or self._model.forward
        out = fn(images)
        if out.dim() == 3 and out.shape[1] == self._model_dim_guess(images):
            out = out.transpose(1, 2)
        return out

    def _model_dim_guess(self, images: torch.Tensor) -> int:
        """Heuristic dim for official-module output orientation (adapter aid)."""
        return self._patch_dim if self._patch_dim is not None else -1

    @torch.no_grad()
    def encode_pooled(self, images: torch.Tensor) -> torch.Tensor:
        """Mean-pooled global features.

        Args:
            images: ``(B, 3, H, W)`` tensor.

        Returns:
            ``(B, d)`` global features.
        """
        return self.encode(images).mean(dim=1)

    # -- metadata ----------------------------------------------------------

    @property
    def patch_dim(self) -> int:
        """Feature width ``d`` of the underlying encoder."""
        if isinstance(self._model, MockVJEPA):
            return self._model.dim
        if self._patch_dim is None:
            raise RuntimeError("official adapter must set _patch_dim (Risk R1)")
        return self._patch_dim

    @property
    def num_patches(self) -> int:
        """Number of patch tokens ``P`` per view."""
        if isinstance(self._model, MockVJEPA):
            return self._model.num_patches
        if self._num_patches is None:
            raise RuntimeError("official adapter must set _num_patches (Risk R1)")
        return self._num_patches

    @property
    def mock_label(self) -> str:
        """Reporting label (non-empty when running on the mock encoder)."""
        return MOCK_LABEL if self.is_mock else ""
