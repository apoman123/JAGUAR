"""Tests for jaguar.data.human_video (proposal §7 Stage B; plan P5.4/P10.5).

Pure numpy + HF datasets — no torch required (INTERFACES §0.3/§7.4). Synthetic
clips are MOCK — pipeline check only, not research results. The fake encoder /
tensor-like objects below duck-type the torch interfaces without importing
torch.

Covers: HumanVideoDataset synthetic shapes/fields/determinism, real-mode
error paths, latent_action_pseudo_labels in both modes (continuous delta
projection and nearest-neighbor VQ) with a tiny fake encoder, plus the W4
HF-datasets layer (canonical Features, build_synthetic_human_video,
.hf_dataset/save_to_disk/load_from_disk).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from jaguar.data.human_video import (
    HumanVideoDataset,
    build_synthetic_human_video,
    human_video_features,
    latent_action_pseudo_labels,
)

IMG_H, IMG_W = 24, 32


def _hvd(**kwargs) -> HumanVideoDataset:
    kwargs.setdefault("synthetic", True)
    return HumanVideoDataset(**kwargs)


# -- HumanVideoDataset ---------------------------------------------------------


def test_synthetic_shapes_and_fields():
    ds = _hvd(num_samples=5, T=4, frame_stride=2, image_height=IMG_H, image_width=IMG_W)
    assert len(ds) == 5
    for i in range(5):
        s = ds[i]
        assert set(s) == {"frames", "video_id", "timestamps"}
        assert s["frames"].shape == (4, 3, IMG_H, IMG_W)
        assert s["frames"].dtype == np.uint8
        assert isinstance(s["video_id"], str) and s["video_id"]
        assert s["timestamps"].shape == (4,)
        assert np.issubdtype(s["timestamps"].dtype, np.floating)


def test_synthetic_timestamps_use_frame_stride():
    ds = _hvd(num_samples=2, T=4, frame_stride=3, fps=30.0)
    ts = ds[0]["timestamps"]
    expected = np.arange(4) * 3 / 30.0
    assert np.allclose(ts, expected)


def test_synthetic_determinism():
    a = _hvd(num_samples=3, T=3, image_height=8, image_width=8)
    b = _hvd(num_samples=3, T=3, image_height=8, image_width=8)
    for i in range(3):
        sa, sb = a[i], b[i]
        assert sa["video_id"] == sb["video_id"]
        assert np.array_equal(sa["frames"], sb["frames"])
        assert np.array_equal(sa["timestamps"], sb["timestamps"])
    # Order independence.
    c = _hvd(num_samples=3, T=3, image_height=8, image_width=8)
    _ = [c[i] for i in (2, 1, 0)]
    assert np.array_equal(c[0]["frames"], a[0]["frames"])


def test_video_ids_unique_and_negative_index():
    ds = _hvd(num_samples=4, T=2, image_height=8, image_width=8)
    ids = [ds[i]["video_id"] for i in range(4)]
    assert len(set(ids)) == 4
    assert np.array_equal(ds[-1]["frames"], ds[3]["frames"])
    with pytest.raises(IndexError):
        ds[4]


def test_invalid_args():
    with pytest.raises(ValueError):
        _hvd(num_samples=0)
    with pytest.raises(ValueError):
        _hvd(T=1)
    with pytest.raises(ValueError):
        _hvd(frame_stride=0)
    with pytest.raises(ValueError):
        _hvd(fps=0.0)


def test_real_mode_validation(tmp_path):
    with pytest.raises(ValueError):
        HumanVideoDataset(synthetic=False)  # root=None
    with pytest.raises(FileNotFoundError):
        HumanVideoDataset(root=str(tmp_path / "nope"), synthetic=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        HumanVideoDataset(root=str(empty), synthetic=False)  # no manifest


def test_real_mode_manifest_and_not_implemented(tmp_path):
    root = tmp_path / "hv"
    (root / "meta").mkdir(parents=True)
    (root / "videos").mkdir()
    entries = [
        {
            "video_id": f"v{j}",
            "path": f"videos/v{j}.mp4",
            "fps": 30.0,
            "start_frame": 0,
            "n_frames": 100,
        }
        for j in range(3)
    ]
    manifest = root / "meta" / "manifest.json"
    manifest.write_text(json.dumps(entries), encoding="utf-8")
    ds = HumanVideoDataset(root=str(root), synthetic=False, num_samples=2)
    assert len(ds) == 2
    with pytest.raises(NotImplementedError):
        ds[0]
    # Fewer manifest entries than requested → clear error.
    manifest.write_text(json.dumps(entries[:1]), encoding="utf-8")
    with pytest.raises(ValueError):
        HumanVideoDataset(root=str(root), synthetic=False, num_samples=5)


# -- W4: HF datasets storage layer (INTERFACES §7.2; plan P10.5) ----------------


def test_human_video_features_schema():
    feats = human_video_features()
    assert set(feats) == {"video_id", "timestamps", "frames"}
    # frames 存储格式（本机实测决策）：Sequence(Image())——datasets 5.2.0
    # 实测无损；nested uint8 Sequence 方案实测失败（模块 docstring 记录）。
    assert feats["frames"].feature.__class__.__name__ == "Image"
    assert str(feats["timestamps"].feature.dtype) == "float64"


def test_build_synthetic_human_video_returns_datasets_dataset():
    from datasets import Dataset as HFDataset

    ds = build_synthetic_human_video(
        num_samples=4, T=3, image_height=IMG_H, image_width=IMG_W
    )
    assert isinstance(ds, HFDataset)
    assert len(ds) == 4
    assert ds.column_names == ["video_id", "timestamps", "frames"]
    # MOCK 标注（INTERFACES §7.4）
    assert "MOCK" in (ds.info.description or "")
    # 存储层解码：frames 为 PIL 序列、timestamps 为 list
    row = ds[0]
    from PIL import Image as PILImage

    assert len(row["frames"]) == 3
    assert isinstance(row["frames"][0], PILImage.Image)
    assert np.asarray(row["frames"][0]).shape == (IMG_H, IMG_W, 3)


def test_build_synthetic_human_video_determinism():
    a = build_synthetic_human_video(num_samples=3, T=3, image_height=8, image_width=8)
    b = build_synthetic_human_video(num_samples=3, T=3, image_height=8, image_width=8)
    for i in range(3):
        assert a[i]["video_id"] == b[i]["video_id"]
        assert np.array_equal(
            np.asarray(a[i]["frames"][0]), np.asarray(b[i]["frames"][0])
        )
        assert a[i]["timestamps"] == b[i]["timestamps"]


def test_wrapper_hf_dataset_property_and_numpy_contract():
    ds = _hvd(num_samples=4, T=3, image_height=IMG_H, image_width=IMG_W)
    hf = ds.hf_dataset
    from datasets import Dataset as HFDataset

    assert isinstance(hf, HFDataset)
    assert len(hf) == 4
    assert "MOCK" in (hf.info.description or "")
    assert ds.mock_label is not None and "MOCK" in ds.mock_label
    # wrapper numpy 契约 == HF 存储层视图（CHW transpose 对账）
    s, r = ds[1], hf[1]
    expected = np.stack([np.asarray(f) for f in r["frames"]]).transpose(0, 3, 1, 2)
    assert np.array_equal(s["frames"], expected)
    assert np.allclose(s["timestamps"], np.asarray(r["timestamps"], dtype=np.float64))
    assert s["video_id"] == r["video_id"]


def test_wrapper_save_and_load_from_disk(tmp_path):
    ds = _hvd(num_samples=3, T=4, frame_stride=2, fps=30.0,
              image_height=IMG_H, image_width=IMG_W)
    expected = [ds[i] for i in range(3)]
    path = str(tmp_path / "human_video_hf")
    ds.save_to_disk(path)
    loaded = HumanVideoDataset.load_from_disk(path, frame_stride=2, fps=30.0)
    assert len(loaded) == 3
    assert loaded.T == 4
    assert (loaded.image_height, loaded.image_width) == (IMG_H, IMG_W)
    assert loaded.mock_label is not None and "MOCK" in loaded.mock_label
    for i in range(3):
        s = loaded[i]
        assert np.array_equal(s["frames"], expected[i]["frames"])
        assert s["video_id"] == expected[i]["video_id"]
        assert np.allclose(s["timestamps"], expected[i]["timestamps"])
    # 缺栏位的存储 → informative error（列出观察栏位）
    from datasets import Dataset as HFDataset

    plain = HFDataset.from_list([{"y": [1]}])
    plain.save_to_disk(str(tmp_path / "plain"))
    with pytest.raises(ValueError, match="missing canonical"):
        HumanVideoDataset.load_from_disk(str(tmp_path / "plain"))


def test_real_mode_hf_dataset_raises(tmp_path):
    # real mode 无 HF dataset → RuntimeError（解码栈 server-side TODO）
    root = tmp_path / "hv"
    (root / "meta").mkdir(parents=True)
    (root / "videos").mkdir()
    entries = [
        {
            "video_id": f"v{j}",
            "path": f"videos/v{j}.mp4",
            "fps": 30.0,
            "start_frame": 0,
            "n_frames": 100,
        }
        for j in range(2)
    ]
    (root / "meta" / "manifest.json").write_text(
        json.dumps(entries), encoding="utf-8"
    )
    ds = HumanVideoDataset(root=str(root), synthetic=False, num_samples=2)
    with pytest.raises(RuntimeError):
        _ = ds.hf_dataset
    with pytest.raises(RuntimeError):
        ds.save_to_disk(str(tmp_path / "out"))


# -- latent_action_pseudo_labels (JEPA-space inverse dynamics, §7 Stage B) ------


class _ScaleEncoder:
    """Duck-typed encoder: callable object scaling the latent delta."""

    def __init__(self, scale: float):
        self.scale = scale

    def __call__(self, delta):
        return self.scale * delta


class _EncodeMethodEncoder:
    """Duck-typed encoder exposing an ``encode`` method instead of __call__."""

    def encode(self, delta):
        return delta * 0.5


class _BadShapeEncoder:
    def __call__(self, delta):
        return delta[:2, :]  # drops patches → invalid (batch/patch layout)


class _FakeTensor:
    """Minimal torch-tensor duck type (detach → cpu → numpy), no torch import."""

    def __init__(self, arr):
        self._arr = np.asarray(arr)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


def test_pseudo_labels_continuous_no_encoder():
    rng = np.random.default_rng(0)
    P, d = 6, 4
    z_t = rng.normal(size=(P, d))
    z_next = z_t + rng.normal(size=(P, d))
    out = latent_action_pseudo_labels(None, z_t, z_next)
    assert isinstance(out, np.ndarray)
    assert out.shape == (d,)  # documented choice: mean-pooled per-patch delta
    assert np.allclose(out, (z_next - z_t).mean(axis=0))
    # Determinism.
    assert np.array_equal(out, latent_action_pseudo_labels(None, z_t, z_next))


def test_pseudo_labels_continuous_batched():
    rng = np.random.default_rng(1)
    B, P, d = 3, 5, 4
    z_t = rng.normal(size=(B, P, d))
    z_next = z_t + rng.normal(size=(B, P, d))
    out = latent_action_pseudo_labels(None, z_t, z_next)
    assert out.shape == (B, d)
    assert np.allclose(out, (z_next - z_t).mean(axis=1))


def test_pseudo_labels_with_encoder():
    rng = np.random.default_rng(2)
    z_t = rng.normal(size=(6, 4))
    z_next = z_t + rng.normal(size=(6, 4))
    pooled = (z_next - z_t).mean(axis=0)
    out = latent_action_pseudo_labels(_ScaleEncoder(2.0), z_t, z_next)
    assert np.allclose(out, 2.0 * pooled)
    out2 = latent_action_pseudo_labels(_EncodeMethodEncoder(), z_t, z_next)
    assert np.allclose(out2, 0.5 * pooled)
    with pytest.raises(TypeError):
        latent_action_pseudo_labels(object(), z_t, z_next)
    with pytest.raises(ValueError):
        latent_action_pseudo_labels(_BadShapeEncoder(), z_t, z_next)


def test_pseudo_labels_codebook_mode():
    rng = np.random.default_rng(4)
    K, d = 5, 4
    codebook = rng.normal(size=(K, d)) * 3.0  # well-separated entries
    # A delta exactly equal to codebook entry k must map to index k.
    for k in range(K):
        z_t = np.zeros((4, d))
        z_next = z_t + codebook[k]  # constant per-patch delta = entry k
        idx = latent_action_pseudo_labels(None, z_t, z_next, codebook=codebook)
        assert isinstance(idx, np.ndarray)
        assert idx.dtype == np.int64
        assert int(idx) == k
    # Batched input → (B,) indices.
    B = 3
    z_t = np.zeros((B, 4, d))
    z_next = z_t + codebook[np.array([0, 2, 4])][:, None, :]
    idx = latent_action_pseudo_labels(None, z_t, z_next, codebook=codebook)
    assert idx.shape == (B,)
    assert idx.tolist() == [0, 2, 4]


def test_pseudo_labels_validation():
    rng = np.random.default_rng(5)
    z = rng.normal(size=(4, 4))
    with pytest.raises(ValueError):
        latent_action_pseudo_labels(None, z, z[:-1])  # shape mismatch
    with pytest.raises(ValueError):
        latent_action_pseudo_labels(None, z[0], z[0])  # 1-D not allowed
    bad = z.copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError):
        latent_action_pseudo_labels(None, bad, z)
    with pytest.raises(ValueError):  # codebook dim mismatch
        latent_action_pseudo_labels(None, z, z, codebook=rng.normal(size=(3, 5)))
    with pytest.raises(ValueError):  # empty codebook
        latent_action_pseudo_labels(None, z, z, codebook=np.zeros((0, 4)))


def test_pseudo_labels_tensor_like_input():
    rng = np.random.default_rng(6)
    z_t = rng.normal(size=(4, 3))
    z_next = z_t + rng.normal(size=(4, 3))
    out = latent_action_pseudo_labels(
        None, _FakeTensor(z_t), _FakeTensor(z_next)
    )
    assert np.allclose(out, (z_next - z_t).mean(axis=0))