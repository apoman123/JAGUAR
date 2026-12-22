"""DINOv3 backup encoder tests (plan P1.4). Torch-gated."""

import pytest

torch = pytest.importorskip("torch")

from jaguar.representation import VJEPAEncoder  # noqa: E402
from jaguar.representation.dinov3_backup import DinoV3BackupEncoder  # noqa: E402


def test_mock_fallback_shapes():
    """Auto-fallback (no weights) produces V-JEPA-shaped outputs."""
    enc = DinoV3BackupEncoder(resolution=224)
    assert enc.is_mock
    z = enc.encode(torch.randn(2, 3, 224, 224))
    assert z.shape == (2, (224 // 16) ** 2, 384)
    assert enc.patch_dim == 384
    assert enc.encode_pooled(torch.randn(1, 3, 224, 224)).shape == (1, 384)


def test_mock_false_without_weights_raises():
    """mock=False with no weights must raise (never silently fake results)."""
    with pytest.raises(RuntimeError):
        DinoV3BackupEncoder(mock=False)


def test_official_load_is_adapter_point():
    """A configured-but-unimplemented official path raises, guiding the TODO."""
    with pytest.raises(RuntimeError, match="adapter point"):
        DinoV3BackupEncoder(weights_path="/nonexistent/dinov3.pt", mock=False)


def test_seed_distinct_from_vjepa_mock():
    """Default seeds differ so the two mocks are not interchangeable."""
    imgs = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(2))
    a = DinoV3BackupEncoder(resolution=224)  # seed=1
    b = VJEPAEncoder(mock=True, resolution=224)  # seed=0
    assert not torch.allclose(a.encode(imgs), b.encode(imgs))
