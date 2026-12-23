"""Encoder tests (proposal §4.1; INTERFACES.md §4.1, §6, §7.4). Torch-gated:
skipped where torch is absent.

Covers the frozen V-JEPA mock encoders plus the proprio/action encoders:
shapes, the LocoMan binary-hand 78→66 switch, SONIC-prefix identity,
in_dim arithmetic (2*num_joints + base_dim + com_dim = 67 default),
config-first construction (W4 refactor, INTERFACES §6.3), legacy-kwargs
compatibility (§6.1 shim path used by ``training/stage_c_j1.py``), config
round-trips, save_pretrained/from_pretrained, and the
``jaguar.representation.encoders`` shim re-exports.
"""

import pytest

torch = pytest.importorskip("torch")

from jaguar.constants import (  # noqa: E402
    BINARY_HAND_DIM,
    CHUNK,
    FINGER_DIM,
    SONIC_DIM,
)
from jaguar.modeling.configuration_jaguar import (  # noqa: E402
    JaguarActionEncoderConfig,
    JaguarProprioEncoderConfig,
)
from jaguar.modeling.modeling_encoders import (  # noqa: E402
    ActionEncoder,
    ProprioEncoder,
)
from jaguar.representation import (  # noqa: E402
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
    enc = ProprioEncoder(JaguarProprioEncoderConfig(num_joints=29, out_dim=128))
    jp = torch.randn(4, 29)
    jv = torch.randn(4, 29)
    base = torch.randn(4, 6)
    com = torch.randn(4, 3)
    u = enc(jp, jv, base, com)
    assert u.shape == (4, 128)


def test_proprio_encoder_in_dim_arithmetic():
    """in_dim = 2*num_joints + base_dim + com_dim（預設 67，§4.1）."""
    default = ProprioEncoder()
    assert default.net[0].in_features == 2 * 29 + 6 + 3 == 67
    custom = ProprioEncoder(
        JaguarProprioEncoderConfig(num_joints=12, base_dim=7, com_dim=4, hidden=32, out_dim=16)
    )
    assert custom.net[0].in_features == 2 * 12 + 7 + 4 == 35
    u = custom(torch.randn(2, 12), torch.randn(2, 12), torch.randn(2, 7), torch.randn(2, 4))
    assert u.shape == (2, 16)


def test_action_encoder_shapes_and_switch():
    """ActionEncoder: full 78-dim interface and LocoMan binary-hand switch."""
    full = ActionEncoder(JaguarActionEncoderConfig(out_dim=128))
    assert full.action_dim == 78  # 64 SONIC + 14 finger
    a = torch.randn(4, 16, 78)
    assert full(a).shape == (4, 16, 128)

    loco = ActionEncoder(JaguarActionEncoderConfig(locoman_binary_hand=True, out_dim=128))
    assert loco.action_dim == 66  # 64 SONIC + 2 binary hand
    b = torch.randn(4, 16, 66)
    assert loco(b).shape == (4, 16, 128)


def test_action_encoder_binary_hand_protocol():
    """Binary-hand 模式：hand 欄位 ∈ {0,1}，SONIC 前綴寬度与 full 模式一致（§2, §7.4）."""
    loco = ActionEncoder(JaguarActionEncoderConfig(locoman_binary_hand=True, out_dim=32))
    # SONIC 前綴寬度不变：66 = 64 SONIC + 2 binary hand
    assert loco.action_dim == SONIC_DIM + BINARY_HAND_DIM == 66
    assert loco.sonic_dim == SONIC_DIM == 64
    # hand 指令二值化（closed-loop linkage switch）：欄位僅取 {0,1}
    sonic = torch.randn(2, CHUNK, SONIC_DIM)
    hand = torch.randint(0, 2, (2, CHUNK, BINARY_HAND_DIM)).float()
    out = loco(torch.cat([sonic, hand], dim=-1))
    assert out.shape == (2, CHUNK, 32)
    # SONIC-prefix identity：78→66 切換只压缩 finger 段（14→2），SONIC 段寬度不变
    full = ActionEncoder(JaguarActionEncoderConfig(out_dim=32))
    assert full.action_dim - loco.action_dim == FINGER_DIM - BINARY_HAND_DIM == 12


# ---------------------------------------------------------------------------
# W4 refactor（INTERFACES §6.1/§6.3）：config-first、legacy 相容、round-trip、shim
# ---------------------------------------------------------------------------


def test_legacy_kwargs_construction():
    """Legacy kwargs construction still works（§6.1 shim 相容；stage_c 路径）."""
    enc = ProprioEncoder(num_joints=29, base_dim=6, com_dim=3, hidden=256, out_dim=64)
    assert enc.config.num_joints == 29
    assert enc.out_dim == 64  # 重構前公開屬性保留
    u = enc(torch.randn(1, 29), torch.randn(1, 29), torch.randn(1, 6), torch.randn(1, 3))
    assert u.shape == (1, 64)

    loco = ActionEncoder(locoman_binary_hand=True, out_dim=128)
    assert loco.action_dim == 66
    assert loco(torch.randn(2, 16, 66)).shape == (2, 16, 128)


def test_mapping_construction():
    """A plain dict is accepted and expanded into the config (§6.3)."""
    enc = ProprioEncoder({"num_joints": 5, "base_dim": 6, "com_dim": 3})
    assert isinstance(enc.config, JaguarProprioEncoderConfig)
    assert enc.config.num_joints == 5


def test_config_and_kwargs_mutually_exclusive():
    """Passing both a config instance and kwargs raises ValueError."""
    with pytest.raises(ValueError):
        ProprioEncoder(JaguarProprioEncoderConfig(), out_dim=8)
    with pytest.raises(ValueError):
        ActionEncoder(JaguarActionEncoderConfig(), chunk=4)


def test_proprio_encoder_config_round_trip():
    """JaguarProprioEncoderConfig survives to_dict → from_dict (§6.2)."""
    cfg = JaguarProprioEncoderConfig(num_joints=12, base_dim=7, com_dim=4, hidden=32, out_dim=16)
    restored = JaguarProprioEncoderConfig.from_dict(cfg.to_dict())
    assert restored.num_joints == 12
    assert restored.base_dim == 7
    assert restored.com_dim == 4
    assert restored.hidden == 32
    assert restored.out_dim == 16
    assert restored.model_type == "jaguar_proprio_encoder"


def test_action_encoder_config_round_trip():
    """JaguarActionEncoderConfig survives to_dict → from_dict（含 binary-hand 旗標）."""
    cfg = JaguarActionEncoderConfig(
        sonic_dim=64, finger_dim=14, chunk=16, out_dim=32,
        locoman_binary_hand=True, binary_hand_dim=2,
    )
    restored = JaguarActionEncoderConfig.from_dict(cfg.to_dict())
    assert restored.sonic_dim == 64
    assert restored.finger_dim == 14
    assert restored.chunk == 16
    assert restored.out_dim == 32
    assert restored.locoman_binary_hand is True
    assert restored.binary_hand_dim == 2
    assert restored.model_type == "jaguar_action_encoder"


def test_encoders_save_pretrained_round_trip(tmp_path):
    """save_pretrained/from_pretrained work without Auto registration (§6.3)."""
    enc = ProprioEncoder(JaguarProprioEncoderConfig(num_joints=8, hidden=16, out_dim=8))
    torch.manual_seed(0)
    args = (torch.randn(1, 8), torch.randn(1, 8), torch.randn(1, 6), torch.randn(1, 3))
    ref = enc(*args)
    enc.save_pretrained(tmp_path / "proprio")
    enc2 = ProprioEncoder.from_pretrained(tmp_path / "proprio")
    assert torch.equal(enc.net[0].weight, enc2.net[0].weight)
    assert torch.allclose(enc2(*args), ref, atol=1e-6)

    loco = ActionEncoder(JaguarActionEncoderConfig(locoman_binary_hand=True, out_dim=8))
    a = torch.randn(1, CHUNK, 66)
    ref_a = loco(a)
    loco.save_pretrained(tmp_path / "action")
    loco2 = ActionEncoder.from_pretrained(tmp_path / "action")
    assert loco2.action_dim == 66
    assert torch.allclose(loco2(a), ref_a, atol=1e-6)


def test_representation_encoders_shim():
    """representation.encoders shim re-exports 常數与類別（§6.1, §7.4）."""
    from jaguar.representation import encoders as shim

    assert shim.SONIC_DIM is SONIC_DIM
    assert shim.FINGER_DIM is FINGER_DIM
    assert shim.CHUNK is CHUNK
    assert shim.ProprioEncoder is ProprioEncoder
    assert shim.ActionEncoder is ActionEncoder
    # 常數與 jaguar.constants 同源（torch-free 唯一 source）
    import jaguar.constants as constants

    assert shim.SONIC_DIM == constants.SONIC_DIM == 64
    assert shim.FINGER_DIM == constants.FINGER_DIM == 14
    assert shim.CHUNK == constants.CHUNK == 16