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
        """載入官方 V-JEPA 2.1 encoder（transformers 路徑；Risk R1 已核對）。

        HF 發布（``facebook/vjepa2-vitl-fpc64-256``，MIT）自带 transformers 原生
        ``VJEPA2Model``（config.json＋model.safetensors）。encoder  consumption
        ``pixel_values_videos`` 形状 ``(B, T, C, H, W)``（frame-first）；單張影像
        以 ``T=1`` 送入，模型內部會把影格重複到 ``tubelet_size``（transformers
        5.27.1 ``VJEPA2Embeddings`` 行為，2026-12-24 查證）。patch 特徵＝encoder
        layernorm 後的骨幹 hidden states ``(B, P, d)``：``d = config.hidden_size``
        （ViT-L＝1024；提案估計的 384 實為 predictor-head 寬度——Risk R1 核對
        結果）、``P = (crop_size/patch_size)² = 256``（256px 協議解析度）。

        前處理約定：輸入 ``(B, 3, H, W)`` float、[0,1] 尺度（ defensively：若
        max > 1.5 視為 0–255 並 rescale）；雙線性 resize 到 ``crop_size`` 方形
        （偏離 processor 的 shortest-edge＋center-crop——672×376 左頭相機会有
        輕微長寬拉伸，如實記錄；crop-vs-stretch 可列 ablation）；ImageNet
        mean/std 正規化（與 ``VJEPA2VideoProcessor`` 慣例一致）。

        Args:
            weights_path: 本地 HF 發布目錄（config.json＋model.safetensors）。
            resolution: 管線宣稱的輸入解析度（僅記錄；模型以 config.crop_size
                為準，輸入一律 resize 到 crop_size）。

        Returns:
            凍結 wrapper module， exposing ``forward_features(images) -> (B, P, d)``。

        Raises:
            RuntimeError: weights_path 未配置。
            FileNotFoundError: 目錄缺少 HF 發布檔案。
        """
        if weights_path is None:
            raise RuntimeError("weights_path not configured")
        from transformers import VJEPA2Model

        model = VJEPA2Model.from_pretrained(weights_path)
        config = model.config
        patch_size = (
            config.patch_size
            if isinstance(config.patch_size, int)
            else config.patch_size[0]
        )
        crop = int(config.crop_size)
        patch_dim = int(config.hidden_size)
        # T=1 → 內部 repeat 到 tubelet_size → 1 個時序 token 組 → P = 每幀 patch 數
        num_patches = (crop // int(patch_size)) ** 2
        logger.info(
            "VJEPAEncoder: official V-JEPA 2 loaded — d=%d, P=%d, crop=%d "
            "(wrapper resolution arg=%d; model crop_size wins)",
            patch_dim, num_patches, crop, resolution,
        )

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        class _OfficialVJEPA(nn.Module):
            """Adapter：``(B, 3, H, W)`` 影像 → 骨幹 patch 特徵 ``(B, P, d)``。"""

            def __init__(self, backbone: VJEPA2Model) -> None:
                super().__init__()
                self.backbone = backbone
                self.crop = crop

            def forward_features(self, images: torch.Tensor) -> torch.Tensor:
                """Encode a batch of images to patch features.

                Args:
                    images: ``(B, 3, H, W)`` float；[0,1]（或 0–255，自動
                        rescale）。任意 H/W 雙線性 resize 到 ``crop`` 方形。

                Returns:
                    ``(B, P, d)`` layernorm 後 patch 特徵。
                """
                x = images
                if x.dim() != 4 or x.shape[1] != 3:
                    raise ValueError(f"expected (B, 3, H, W), got {tuple(x.shape)}")
                if float(x.max()) > 1.5:  # defensive：0–255 尺度
                    x = x / 255.0
                if x.shape[-2:] != (self.crop, self.crop):
                    x = nn.functional.interpolate(
                        x, size=(self.crop, self.crop), mode="bilinear",
                        align_corners=False,
                    )
                m = mean.to(device=x.device, dtype=x.dtype)
                s = std.to(device=x.device, dtype=x.dtype)
                x = (x - m) / s
                vids = x.unsqueeze(1)  # (B, T=1, 3, crop, crop) frame-first
                out = self.backbone.encoder(pixel_values_videos=vids)
                return out.last_hidden_state

        self._patch_dim = patch_dim
        self._num_patches = num_patches
        return _OfficialVJEPA(model)

    # -- device management ---------------------------------------------------

    def to(self, device) -> "VJEPAEncoder":
        """Move the underlying encoder (mock or official) to ``device``.

        Args:
            device: Target device (anything ``nn.Module.to`` accepts).

        Returns:
            Self (for chaining).
        """
        self._model.to(device)
        return self

    @property
    def device(self) -> torch.device:
        """Device of the underlying encoder parameters."""
        return next(self._model.parameters()).device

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
