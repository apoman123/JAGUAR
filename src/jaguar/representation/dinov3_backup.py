"""DINOv3 backup encoder (proposal §4.1; plan P1.4).

JEPA-WM research found DINOv3 outperforms video encoders on realistic scenes.
If V-JEPA 2.1 weights underperform on the robot close-up domain, this is the
low-cost swap with an unchanged interface (§4.1: 「備援編碼器…接口不変」).
DINOv3 weights are NOT bundled — download on the server (README); when
weights are absent the encoder falls back to the deterministic mock (same
contract as :class:`~jaguar.representation.vjepa_encoder.MockVJEPA`, with a
distinct default seed so mock-vs-mock comparisons stay distinguishable).
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from jaguar.representation.vjepa_encoder import MOCK_LABEL, MockVJEPA

logger = logging.getLogger(__name__)

__all__ = ["DinoV3BackupEncoder"]


class DinoV3BackupEncoder:
    """Drop-in backup for :class:`VJEPAEncoder` with an identical surface.

    Args:
        weights_path: DINOv3 checkpoint path; ``None`` → mock fallback.
        resolution: Input resolution (default 384).
        views: Camera views (default 1).
        mock: ``True`` forces mock; ``False`` requires real weights (raises
            when unavailable); ``None`` (default) auto-falls back to mock.
        seed: Mock RNG seed (default 1 — distinct from the V-JEPA mock's 0).
        patch_size: Patch edge in pixels (default 16).
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        resolution: int = 384,
        views: int = 1,
        mock: Optional[bool] = None,
        seed: int = 1,
        patch_size: int = 16,
    ) -> None:
        self.resolution = resolution
        self.views = views
        self.is_mock = False
        model = None
        if mock is not True:
            if weights_path is None:
                if mock is False:
                    raise RuntimeError("mock=False but weights_path is None")
                # mock is None → auto-fallback handled below.
            else:
                try:
                    model = self._load_official(weights_path, resolution)
                except Exception as exc:
                    if mock is False:
                        raise
                    logger.warning(
                        "DinoV3BackupEncoder: official load failed (%s); mock "
                        "fallback. %s",
                        exc,
                        MOCK_LABEL,
                    )
        if model is None:
            model = MockVJEPA(
                patch_size=patch_size, resolution=resolution, seed=seed
            )
            self.is_mock = True
            if mock is None:
                logger.warning(
                    "DinoV3BackupEncoder: no weights configured — %s", MOCK_LABEL
                )
        self._model = model
        self._model.eval()
        for param in self._model.parameters():
            param.requires_grad_(False)

    def _load_official(self, weights_path: str, resolution: int) -> torch.nn.Module:
        """Adapter point for real DINOv3 weights (server-side; Risk R1 analog).

        Args:
            weights_path: Checkpoint path.
            resolution: Input resolution.

        Returns:
            Loaded DINOv3 module exposing patch features ``(B, P, d)``.

        Raises:
            RuntimeError: Always until the server-side adapter is filled in.
        """
        raise RuntimeError(
            "DINOv3 official loading is an adapter point — fill in against the "
            "installed timm/dinov3 version on the server"
        )

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images to patch-level latents (frozen, no grad).

        Args:
            images: ``(B, 3, H, W)`` or ``(B, V, 3, H, W)`` — multi-view
                encodes each view and concatenates patch tokens.

        Returns:
            ``(B, P_total, d)`` patch latents.
        """
        if images.dim() == 5:
            batch, views = images.shape[:2]
            flat = images.reshape(batch * views, *images.shape[2:])
            z = self._model(flat)
            return z.reshape(batch, views * z.shape[1], z.shape[2])
        return self._model(images)

    @torch.no_grad()
    def encode_pooled(self, images: torch.Tensor) -> torch.Tensor:
        """Mean-pooled global features.

        Args:
            images: ``(B, 3, H, W)`` tensor.

        Returns:
            ``(B, d)`` global features.
        """
        return self.encode(images).mean(dim=1)

    @property
    def patch_dim(self) -> int:
        """Feature width ``d``."""
        return self._model.dim

    @property
    def num_patches(self) -> int:
        """Number of patch tokens ``P`` per view."""
        return self._model.num_patches

    @property
    def mock_label(self) -> str:
        """Reporting label (non-empty when running on the mock encoder)."""
        return MOCK_LABEL if self.is_mock else ""
