"""Encoder tests (proposal §4.1). Torch-gated: skipped where torch is absent."""

import pytest

torch = pytest.importorskip("torch")

from jaguar.representation import (  # noqa: E402
    ActionEncoder,
    ProprioEncoder,
    VJEPAEncoder,
)


def test_mock_vjepa_shapes():
    """Mock encoder produces V-JEPA-shaped patch and pooled features."""
    enc = VJEPAEncoder(mock=True, resolution=224, seed=0)
    assert enc.is_mock
    imgs = torch.randn(2, 3, 224, 224)
    z = enc.encode(imgs)
    assert z.shape == (2, (224 // 16) ** 2, 384)
    assert enc.patch_dim == 384
    assert enc.num_patches == (224 // 16) ** 2
    pooled = enc.encode_pooled(imgs)
    assert pooled.shape == (2, 384)


def test_mock_deterministic():
    """Same seed → identical mock outputs across instances."""
    imgs = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(1))
    a = VJEPAEncoder(mock=True, resolution=224, seed=7)
    b = VJEPAEncoder(mock=True, resolution=224, seed=7)
    assert torch.allclose(a.encode(imgs), b.encode(imgs))


def test_frozen_no_grad():
    """Encoder parameters are frozen and outputs carry no gradient."""
    enc = VJEPAEncoder(mock=True, resolution=224)
    assert not any(p.requires_grad for p in enc._model.parameters())
    imgs = torch.randn(1, 3, 224, 224)
    z = enc.encode(imgs)
    assert not z.requires_grad


def test_multiview_concat():
    """Multi-view input concatenates patch tokens along the patch axis."""
    enc = VJEPAEncoder(mock=True, resolution=224, views=3)
    imgs = torch.randn(2, 3, 3, 224, 224)  # B=2, V=3
    z = enc.encode(imgs)
    assert z.shape == (2, 3 * (224 // 16) ** 2, 384)


def test_proprio_encoder_shapes():
    """ProprioEncoder maps (joints, base, CoM) → u_t."""
    enc = ProprioEncoder(num_joints=29, out_dim=128)
    jp = torch.randn(4, 29)
    jv = torch.randn(4, 29)
    base = torch.randn(4, 6)
    com = torch.randn(4, 3)
    u = enc(jp, jv, base, com)
    assert u.shape == (4, 128)


def test_action_encoder_shapes_and_switch():
    """ActionEncoder: full 78-dim interface and LocoMan binary-hand switch."""
    full = ActionEncoder(out_dim=128)
    assert full.action_dim == 78  # 64 SONIC + 14 finger
    a = torch.randn(4, 16, 78)
    assert full(a).shape == (4, 16, 128)

    loco = ActionEncoder(locoman_binary_hand=True, out_dim=128)
    assert loco.action_dim == 66  # 64 SONIC + 2 binary hand
    b = torch.randn(4, 16, 66)
    assert loco(b).shape == (4, 16, 128)
