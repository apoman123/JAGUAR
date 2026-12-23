"""Tests for jaguar.data.locoman_dataset (proposal §7 Stage C, §8.1; plan P5.1/P10.5).

Pure numpy + HF datasets — no torch required (INTERFACES §0.3/§7.4). Synthetic
data exercised here is MOCK — pipeline check only, not research results.

Covers: registry counts (36 tasks, 6 per category, harness slicing),
synthetic sample contract (field names/shapes/dtypes), determinism,
binary-hand switch (78→66), real-mode error paths, collator stacking,
plus W4 HF-datasets layers (canonical Features, build_synthetic_locoman,
load_locoman LeRobot v2.1 mapping, .hf_dataset/save_to_disk/load_from_disk,
constants re-export from jaguar.constants).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from jaguar.data.locoman_dataset import (
    BINARY_HAND_DIM,
    CATEGORIES,
    CHUNK_H,
    FINGER_DIM,
    NUM_JOINTS,
    SONIC_DIM,
    LocoManCollator,
    LocoManDataset,
    LocoManMappingError,
    LocoManTaskRegistry,
    TaskSpec,
    build_synthetic_locoman,
    load_locoman,
    locoman_features,
    map_lerobot_v21_columns,
)
from jaguar.constants import ACTION_DIM, BINARY_ACTION_DIM, CHUNK

# Small images keep the synthetic tests fast; the real contract size
# (3, 376, 672) is checked separately in test_default_image_size.
IMG_H, IMG_W = 16, 24


def _ds(**kwargs) -> LocoManDataset:
    """Synthetic dataset with small images (fast) unless overridden."""
    kwargs.setdefault("synthetic", True)
    kwargs.setdefault("image_height", IMG_H)
    kwargs.setdefault("image_width", IMG_W)
    return LocoManDataset(**kwargs)


def _write_manifest(tmp_path, tasks, name="manifest.json"):
    path = tmp_path / name
    path.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    return str(path)


# -- registry (§8.1 enumeration) ------------------------------------------------


def test_categories_tuple():
    assert CATEGORIES == (
        "lower_body",
        "upper_body",
        "postural",
        "whole_body",
        "bimanual",
        "long_horizon",
    )


def test_registry_counts_and_ids():
    reg = LocoManTaskRegistry()
    tasks = reg.tasks()
    assert len(tasks) == 36
    assert len(reg) == 36
    prefixes = {
        "lower_body": "lb",
        "upper_body": "ub",
        "postural": "pa",
        "whole_body": "wc",
        "bimanual": "bi",
        "long_horizon": "lh",
    }
    for cat in CATEGORIES:
        ids = [t.task_id for t in tasks if t.category == cat]
        assert len(ids) == 6, f"{cat} must have 6 tasks"
        assert ids == [f"{prefixes[cat]}_{j:02d}" for j in range(1, 7)]
    assert len({t.task_id for t in tasks}) == 36  # unique
    for t in tasks:
        assert isinstance(t, TaskSpec)
        assert t.n_scenes == 20  # LocoMan-Base fixed scenes (§8.1)
        assert isinstance(t.instruction, str) and t.instruction
    # tasks() returns a copy (mutating it must not affect the registry)
    tasks.clear()
    assert len(reg.tasks()) == 36


def test_harness_tasks_slicing():
    reg = LocoManTaskRegistry()
    full = reg.harness_tasks()  # default n=36 → 36 × 20 scenes = 720 trials (§8.1)
    assert len(full) == 36
    assert [t.task_id for t in full] == [t.task_id for t in reg.tasks()]
    part = reg.harness_tasks(n=12)
    assert [t.task_id for t in part] == [t.task_id for t in reg.tasks()[:12]]
    with pytest.raises(ValueError):
        reg.harness_tasks(n=0)
    with pytest.raises(ValueError):
        reg.harness_tasks(n=37)


def test_manifest_loading_and_validation(tmp_path):
    path = _write_manifest(
        tmp_path,
        [
            {"task_id": "t_a", "category": "bimanual", "instruction": "Fold the towel."},
            {
                "task_id": "t_b",
                "category": "long_horizon",
                "instruction": "Tidy up.",
                "n_scenes": 5,
            },
        ],
    )
    reg = LocoManTaskRegistry(manifest_path=path)
    tasks = reg.tasks()
    assert [t.task_id for t in tasks] == ["t_a", "t_b"]
    assert tasks[0].n_scenes == 20  # default
    assert tasks[1].n_scenes == 5

    with pytest.raises(FileNotFoundError):
        LocoManTaskRegistry(manifest_path=str(tmp_path / "missing.json"))
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        LocoManTaskRegistry(manifest_path=str(bad_json))
    bad_cat = _write_manifest(
        tmp_path,
        [{"task_id": "x", "category": "flying", "instruction": "i"}],
        name="bad_cat.json",
    )
    with pytest.raises(ValueError):
        LocoManTaskRegistry(manifest_path=bad_cat)
    dup = _write_manifest(
        tmp_path,
        [
            {"task_id": "x", "category": "postural", "instruction": "a"},
            {"task_id": "x", "category": "postural", "instruction": "b"},
        ],
        name="dup.json",
    )
    with pytest.raises(ValueError):
        LocoManTaskRegistry(manifest_path=dup)


# -- synthetic sample contract --------------------------------------------------


def test_sample_contract():
    ds = _ds(max_samples=6)
    assert len(ds) == 6
    valid_ids = {t.task_id for t in LocoManTaskRegistry().tasks()}
    for i in range(6):
        s = ds[i]
        assert set(s) == {
            "image",
            "proprio",
            "action",
            "language",
            "task_id",
            "scene_id",
            "trajectory_id",
            "subgoal_annotations",
        }
        assert s["image"].shape == (3, IMG_H, IMG_W)
        assert s["image"].dtype == np.uint8
        p = s["proprio"]
        assert set(p) == {"joints_pos", "joints_vel", "base_pose", "com"}
        assert p["joints_pos"].shape == (NUM_JOINTS,)
        assert p["joints_vel"].shape == (NUM_JOINTS,)
        assert p["base_pose"].shape == (6,)
        assert p["com"].shape == (3,)
        assert s["action"].shape == (CHUNK_H, SONIC_DIM + FINGER_DIM)  # (16, 78)
        assert s["action"].dtype == np.float32
        assert isinstance(s["language"], str) and s["language"]
        assert s["task_id"] in valid_ids
        assert isinstance(s["scene_id"], str) and s["scene_id"].startswith("scene_")
        assert isinstance(s["trajectory_id"], str) and s["trajectory_id"]
        assert s["subgoal_annotations"] is None or isinstance(
            s["subgoal_annotations"], list
        )


def test_language_matches_task_instruction():
    ds = _ds(max_samples=4)
    instr = {t.task_id: t.instruction for t in LocoManTaskRegistry().tasks()}
    for i in range(4):
        s = ds[i]
        assert s["language"] == instr[s["task_id"]]


def test_default_image_size():
    ds = _ds(image_height=376, image_width=672, max_samples=1)  # §8.1: 672×376
    assert ds[0]["image"].shape == (3, 376, 672)


def test_synthetic_determinism():
    a = _ds(max_samples=6)
    b = _ds(max_samples=6)
    for i in (0, 3, 5):
        sa, sb = a[i], b[i]
        assert np.array_equal(sa["image"], sb["image"])
        assert np.array_equal(sa["action"], sb["action"])
        for k in sa["proprio"]:
            assert np.array_equal(sa["proprio"][k], sb["proprio"][k])
        assert sa["language"] == sb["language"]
        assert sa["task_id"] == sb["task_id"]
        assert sa["scene_id"] == sb["scene_id"]
        assert sa["trajectory_id"] == sb["trajectory_id"]
        assert sa["subgoal_annotations"] == sb["subgoal_annotations"]
    # Order independence: fetching in reverse yields identical samples.
    c = _ds(max_samples=6)
    _ = [c[i] for i in range(5, -1, -1)]
    assert np.array_equal(c[0]["image"], a[0]["image"])


def test_binary_hand_switch():
    ds_full = _ds(max_samples=3)
    ds_bin = _ds(max_samples=3, locoman_binary_hand=True)
    a = ds_full[0]["action"]
    b = ds_bin[0]["action"]
    assert a.shape == (CHUNK_H, 78)  # 64 SONIC + 14 finger (§4.1)
    assert b.shape == (CHUNK_H, 66)  # 64 SONIC + 2 binary hand command
    assert ds_full.action_dim == 78
    assert ds_bin.action_dim == BINARY_HAND_DIM + SONIC_DIM
    # SONIC portion is generated from the same stream → identical prefix.
    assert np.array_equal(a[:, :SONIC_DIM], b[:, :SONIC_DIM])
    assert set(np.unique(b[:, SONIC_DIM:]).tolist()) <= {0.0, 1.0}  # binary


def test_full_length_task_assignment_and_long_horizon_annotations():
    ds = _ds()  # full synthetic length, small images
    tasks = LocoManTaskRegistry().tasks()
    # windows per trajectory = SYNTH_TRAJ_LEN - CHUNK_H + 1 = 9;
    # 2 trajectories per task → traj 0..1 = task 0, traj 2..3 = task 1, ...
    assert len(ds) == 36 * 2 * (24 - CHUNK_H + 1)  # 648
    assert ds[0]["task_id"] == tasks[0].task_id  # traj 0 → task 0
    assert ds[5]["task_id"] == tasks[0].task_id  # same traj, later window
    assert ds[18]["task_id"] == tasks[1].task_id  # traj 2 → task 1
    # long_horizon tasks are registry indices 30..35 → traj 60.. → sample ≥ 540
    s = ds[540]
    assert s["task_id"] == tasks[30].task_id
    ann = s["subgoal_annotations"]
    assert isinstance(ann, list) and len(ann) == 3
    assert {"subtask_index", "text", "frame_start", "frame_end"} <= set(ann[0])
    assert ds[0]["subgoal_annotations"] is None  # lower_body: none


def test_dataset_with_manifest_registry(tmp_path):
    path = _write_manifest(
        tmp_path,
        [
            {"task_id": "m1", "category": "postural", "instruction": "Balance."},
            {
                "task_id": "m2",
                "category": "long_horizon",
                "instruction": "Long task.",
            },
        ],
    )
    reg = LocoManTaskRegistry(manifest_path=path)
    ds = _ds(registry=reg, max_samples=20)
    assert ds[0]["task_id"] == "m1"  # traj 0 → task 0
    assert ds[18]["task_id"] == "m2"  # traj 2 → task 1 (2 % 2 tasks)
    assert isinstance(ds[18]["subgoal_annotations"], list)  # long_horizon
    assert ds[0]["subgoal_annotations"] is None


def test_length_and_bounds():
    ds = _ds(max_samples=3)
    assert len(ds) == 3
    assert np.array_equal(ds[-1]["image"], ds[2]["image"])  # negative index
    with pytest.raises(IndexError):
        ds[3]
    with pytest.raises(IndexError):
        ds[-4]
    with pytest.raises(ValueError):
        _ds(max_samples=0)


def test_max_samples_caps_full_registry():
    ds = _ds(max_samples=5)
    assert len(ds) == 5


# -- real-mode validation (Risk R3: layout documented, decoding server-side) ----


def test_real_mode_requires_root():
    with pytest.raises(ValueError):
        LocoManDataset(synthetic=False)


def test_real_mode_missing_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        LocoManDataset(root=str(tmp_path / "nope"), synthetic=False)


def test_real_mode_invalid_structure(tmp_path):
    empty = tmp_path / "empty_ds"
    empty.mkdir()
    with pytest.raises(ValueError):
        LocoManDataset(root=str(empty), synthetic=False)
    not_dir = tmp_path / "file.txt"
    not_dir.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        LocoManDataset(root=str(not_dir), synthetic=False)


def test_real_mode_valid_layout_but_decode_not_implemented(tmp_path):
    root = tmp_path / "lerobot_like"
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text("{}", encoding="utf-8")
    (root / "data" / "chunk-000" / "episode_000000.parquet").write_bytes(b"")
    ds = LocoManDataset(root=str(root), synthetic=False, max_samples=10)
    with pytest.raises(NotImplementedError):
        len(ds)
    with pytest.raises(NotImplementedError):
        ds[0]


def test_registry_type_error():
    with pytest.raises(TypeError):
        LocoManDataset(registry=object(), synthetic=True, max_samples=1)


# -- collator -------------------------------------------------------------------


def test_collator_stacking():
    ds = _ds(max_samples=4)
    samples = [ds[i] for i in range(4)]
    batch = LocoManCollator()(samples)
    assert batch["image"].shape == (4, 3, IMG_H, IMG_W)
    assert batch["image"].dtype == np.uint8
    assert batch["action"].shape == (4, CHUNK_H, 78)
    assert batch["action"].dtype == np.float32
    p = batch["proprio"]
    assert set(p) >= {"joints_pos", "joints_vel", "base_pose", "com"}
    assert p["joints_pos"].shape == (4, NUM_JOINTS)
    assert p["joints_vel"].shape == (4, NUM_JOINTS)
    assert p["base_pose"].shape == (4, 6)
    assert p["com"].shape == (4, 3)
    assert batch["language"] == [s["language"] for s in samples]
    assert batch["task_id"] == [s["task_id"] for s in samples]
    assert batch["scene_id"] == [s["scene_id"] for s in samples]
    assert batch["trajectory_id"] == [s["trajectory_id"] for s in samples]
    assert batch["subgoal_annotations"] == [s["subgoal_annotations"] for s in samples]
    assert np.array_equal(batch["image"][2], samples[2]["image"])
    assert np.array_equal(batch["action"][1], samples[1]["action"])


def test_collator_binary_hand():
    ds = _ds(max_samples=3, locoman_binary_hand=True)
    batch = LocoManCollator()([ds[i] for i in range(3)])
    assert batch["action"].shape == (3, CHUNK_H, 66)


def test_collator_errors():
    collate = LocoManCollator()
    with pytest.raises(ValueError):
        collate([])
    ds = _ds(max_samples=2)
    s = ds[0]
    # missing key
    missing = {k: v for k, v in s.items() if k != "language"}
    with pytest.raises(ValueError):
        collate([missing])
    # inconsistent image shape
    bad_img = dict(s)
    bad_img["image"] = np.zeros((3, IMG_H + 1, IMG_W), dtype=np.uint8)
    with pytest.raises(ValueError):
        collate([s, bad_img])
    # inconsistent proprio shape
    bad_prop = dict(s)
    bad_prop["proprio"] = {**s["proprio"], "joints_pos": np.zeros(5, np.float32)}
    with pytest.raises(ValueError):
        collate([s, bad_prop])
    # wrong dimensionality
    bad_dim = dict(s)
    bad_dim["action"] = s["action"][0]
    with pytest.raises(ValueError):
        collate([bad_dim])


# -- W4: HF datasets storage layer (INTERFACES §7.1; plan P10.5) ----------------


def test_constants_reexported_from_jaguar_constants():
    # INTERFACES §7.4：jaguar/constants.py 是唯一 source；模块须 import 而非重复定义。
    from jaguar.data import locoman_dataset as mod

    assert mod.SONIC_DIM == SONIC_DIM == 64
    assert mod.FINGER_DIM == FINGER_DIM == 14
    assert mod.BINARY_HAND_DIM == BINARY_HAND_DIM == 2
    assert mod.CHUNK_H == CHUNK == 16
    assert ACTION_DIM == 78 and BINARY_ACTION_DIM == 66


def test_locoman_features_schema():
    feats = locoman_features()
    assert set(feats) == {
        "image",
        "proprio",
        "action",
        "language",
        "task_id",
        "scene_id",
        "trajectory_id",
        "subgoal_annotations",
    }
    # image 为 PIL 存储（Image()）
    assert feats["image"].id is None  # Image feature；仅验证可编码
    # proprio：dict-of-Sequences，定长
    assert set(feats["proprio"]) == {"joints_pos", "joints_vel", "base_pose", "com"}
    # action：定长嵌套 Sequence(float32)
    act = feats["action"]
    assert act.length == CHUNK_H
    assert act.feature.length == SONIC_DIM + FINGER_DIM
    assert str(act.feature.feature.dtype) == "float32"
    # binary-hand 变体：66 宽
    act_bin = locoman_features(locoman_binary_hand=True)["action"]
    assert act_bin.feature.length == SONIC_DIM + BINARY_HAND_DIM


def test_build_synthetic_locoman_returns_datasets_dataset():
    ds = build_synthetic_locoman(
        image_height=IMG_H, image_width=IMG_W, max_samples=8
    )
    from datasets import Dataset as HFDataset

    assert isinstance(ds, HFDataset)
    assert len(ds) == 8
    assert ds.column_names == [
        "image",
        "proprio",
        "action",
        "language",
        "task_id",
        "scene_id",
        "trajectory_id",
        "subgoal_annotations",
    ]
    # MOCK 标注（INTERFACES §7.4）
    assert "MOCK" in (ds.info.description or "")
    # 存储层解码：image 为 PIL、action 为 (16,78)
    row = ds[0]
    from PIL import Image as PILImage

    assert isinstance(row["image"], PILImage.Image)
    assert np.asarray(row["action"]).shape == (CHUNK_H, SONIC_DIM + FINGER_DIM)
    assert row["proprio"]["joints_pos"] == pytest.approx(
        row["proprio"]["joints_pos"], rel=1e-6, abs=1e-6
    )


def test_build_synthetic_locoman_binary_hand_width():
    ds = build_synthetic_locoman(
        locoman_binary_hand=True, image_height=IMG_H, image_width=IMG_W, max_samples=2
    )
    assert np.asarray(ds[0]["action"]).shape == (CHUNK_H, SONIC_DIM + BINARY_HAND_DIM)


def test_build_synthetic_locoman_determinism():
    a = build_synthetic_locoman(image_height=8, image_width=8, max_samples=4)
    b = build_synthetic_locoman(image_height=8, image_width=8, max_samples=4)
    for i in range(4):
        ra, rb = a[i], b[i]
        assert ra["task_id"] == rb["task_id"]
        assert np.array_equal(np.asarray(ra["image"]), np.asarray(rb["image"]))
        assert np.allclose(
            np.asarray(ra["action"]), np.asarray(rb["action"]), atol=0, rtol=0
        )


def test_wrapper_hf_dataset_property_and_numpy_contract():
    ds = _ds(max_samples=4)
    hf = ds.hf_dataset
    from datasets import Dataset as HFDataset

    assert isinstance(hf, HFDataset)
    assert len(hf) == 4
    assert "MOCK" in (hf.info.description or "")
    # wrapper mock_label 属性同步标注（§7.4）
    assert ds.mock_label is not None and "MOCK" in ds.mock_label
    # numpy 契约与 HF 存储层一致（同一 row 的两种视图）
    s0, r0 = ds[0], hf[0]
    assert np.array_equal(s0["image"], np.asarray(r0["image"]).transpose(2, 0, 1))
    assert np.allclose(s0["action"], np.asarray(r0["action"], dtype=np.float32))
    for k in s0["proprio"]:
        assert np.allclose(
            s0["proprio"][k],
            np.asarray(r0["proprio"][k], dtype=np.float32),
            atol=0,
            rtol=0,
        )


def test_wrapper_save_and_load_from_disk(tmp_path):
    ds = _ds(max_samples=5)
    expected = [ds[i] for i in range(5)]
    path = str(tmp_path / "locoman_hf")
    ds.save_to_disk(path)
    loaded = LocoManDataset.load_from_disk(path, max_samples=5)
    assert len(loaded) == 5
    assert loaded.mock_label is not None and "MOCK" in loaded.mock_label
    for i in range(5):
        s = loaded[i]
        assert np.array_equal(s["image"], expected[i]["image"])
        assert np.array_equal(s["action"], expected[i]["action"])
        assert s["language"] == expected[i]["language"]
        assert s["task_id"] == expected[i]["task_id"]
        assert s["subgoal_annotations"] == expected[i]["subgoal_annotations"]
    # 缺栏位的存储 → informative error（列出观察栏位）
    from datasets import Dataset as HFDataset

    plain = HFDataset.from_list([{"x": [1, 2, 3]}])
    plain.save_to_disk(str(tmp_path / "plain"))
    with pytest.raises(ValueError, match="missing canonical"):
        LocoManDataset.load_from_disk(str(tmp_path / "plain"))


def test_real_mode_hf_dataset_raises(tmp_path):
    # real mode wrapper 无 HF dataset → RuntimeError（解码栈 server-side）
    root = tmp_path / "lerobot_like"
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text("{}", encoding="utf-8")
    (root / "data" / "chunk-000" / "episode_000000.parquet").write_bytes(b"")
    real_ds = LocoManDataset(root=str(root), synthetic=False, max_samples=10)
    with pytest.raises(RuntimeError):
        _ = real_ds.hf_dataset
    with pytest.raises(RuntimeError):
        real_ds.save_to_disk(str(tmp_path / "out"))


def test_map_lerobot_v21_columns_ok_and_failure_lists_observed():
    # 成功对账（LeRobot v2.1 候选名）
    mapping = map_lerobot_v21_columns(
        ["observation.state", "action", "timestamp", "episode_index", "task_index"]
    )
    assert mapping == {
        "action": "action",
        "observation_state": "observation.state",
        "timestamp": "timestamp",
        "episode_index": "episode_index",
        "task": "task_index",
    }
    # 失败：raise 并列出观察到的栏位（绝不猜；Risk R3）
    observed = ["weird_col_a", "weird_col_b"]
    with pytest.raises(LocoManMappingError) as exc_info:
        map_lerobot_v21_columns(observed)
    msg = str(exc_info.value)
    assert "weird_col_a" in msg and "weird_col_b" in msg
    assert "Risk R3" in msg


def test_load_locoman_local_parquet_mapping(tmp_path):
    # 本地 parquet（含 LeRobot v2.1 候选栏位名）→ 载入成功、栏位对账通过。
    import pyarrow as pa
    import pyarrow.parquet as pq

    tbl = pa.table(
        {
            "timestamp": [0.0, 0.02],
            "observation.state": pa.array([[0.0, 1.0], [2.0, 3.0]]),
            "action": pa.array([[0.0], [1.0]]),
            "episode_index": [0, 0],
            "task_index": [0, 0],
        }
    )
    pq.write_table(tbl, str(tmp_path / "episode_000000.parquet"))
    ds = load_locoman(root=str(tmp_path))
    assert set(ds.column_names) == set(tbl.column_names)
    assert ds.num_rows == 2
    # root 无 parquet → FileNotFoundError
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        load_locoman(root=str(empty))
    # root 不存在 → FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_locoman(root=str(tmp_path / "nope"))


def test_load_locoman_mapping_failure_lists_observed(tmp_path):
    # 栏位名对不上 → LocoManMappingError 且訊息列出观察栏位（不猜；Risk R3）。
    import pyarrow as pa
    import pyarrow.parquet as pq

    tbl = pa.table({"mystery_a": [1], "mystery_b": [2]})
    pq.write_table(tbl, str(tmp_path / "ep.parquet"))
    with pytest.raises(LocoManMappingError) as exc_info:
        load_locoman(root=str(tmp_path))
    msg = str(exc_info.value)
    assert "mystery_a" in msg and "mystery_b" in msg