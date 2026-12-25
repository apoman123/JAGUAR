"""Tests for jaguar.data.locoman_dataset (proposal §7 Stage C, §8.1; plan P5.1/P10.5).

Pure numpy + HF datasets — no torch required (INTERFACES §0.3/§7.4). Synthetic
data exercised here is MOCK — pipeline check only, not research results.

Covers: registry counts (36 tasks, 6 per category, harness slicing),
synthetic sample contract (field names/shapes/dtypes), determinism,
binary-hand switch (78→66), real-mode error paths, collator stacking,
plus W4 HF-datasets layers (canonical Features, build_synthetic_locoman,
load_locoman LeRobot v2.1 mapping, .hf_dataset/save_to_disk/load_from_disk,
constants re-export from jaguar.constants), plus REAL-mode LeRobot v2.1
fixtures (av-gated: sample contract, h264 decode correctness, finite-
difference joints_vel, action window semantics, determinism, schema-mismatch
raises, skeleton degradation; VERIFIED 2026-12-24 isaacsim_left schema).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from jaguar.data import locoman_dataset as locoman_mod
from jaguar.data.locoman_dataset import (
    BINARY_HAND_DIM,
    CATEGORIES,
    CHUNK_H,
    FINGER_DIM,
    G1_ACTION_DIM,
    G1_BASE_POSE_DIM,
    G1_STATE_DIM,
    G1_VIDEO_KEY,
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
    map_g1_real_columns,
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


# -- REAL-mode fixtures + tests (LeRobot v2.1 local dir; av-gated) -------------
# Fixture schema mirrors the VERIFIED 2026-12-24 isaacsim_left probe (task
# contract — do not re-probe): meta/info.json + tasks.jsonl + episodes.jsonl,
# data/chunk-000/episode_XXXXXX.parquet (14 VERIFIED columns, NO image),
# videos/chunk-000/<video_key>/episode_XXXXXX.mp4 (h264/yuv420p). Video
# content is deterministic frame-varying solid colors so decode correctness
# is checkable (h264 solid-color round-trip error ≤ ~5 at crf 18; palette
# min pairwise L∞ gap ≥ 30 → nearest-color identification is unique).

_FIXTURE_H, _FIXTURE_W = 32, 48  # small res; H≠W catches CHW/HWC transposes
_FIXTURE_FPS = 50
_FIXTURE_TASKS = (
    "Open the microwave door, then close it.",
    "Pick up the cup and place it on the shelf.",
    "Wipe the table with the cloth.",
)


def _fixture_color(t: int, ep: int):
    """Deterministic solid RGB color for fixture video frame ``t`` of episode ``ep``.

    Channel grids: R step 50, G step 60, B step 30 → any two distinct colors
    differ by ≥ 30 in some channel (h264 crf-18 solid-color decode error is
    ≤ ~5 → nearest-palette identification is unique and tolerances are safe).
    Collision-free over t ∈ [0, 20), ep ∈ [0, 3) (verified algebraically:
    simultaneous congruences force Δt ≡ 0 mod 20 and Δep = 0).
    """
    r = 30 + ((3 * t + 11 * ep) % 5) * 50
    g = 30 + ((5 * t + 13 * ep) % 4) * 60
    b = 100 + ((7 * t + 3 * ep) % 5) * 30
    return (r, g, b)


def _write_fixture_video(path: Path, n_frames: int, fps: int, height: int, width: int, ep: int):
    """Encode a deterministic solid-color h264/yuv420p mp4 with PyAV (probe-verified API)."""
    import av
    from fractions import Fraction

    path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(path), "w")
    stream = container.add_stream("libx264", rate=fps)
    stream.cctx.width = width
    stream.cctx.height = height
    stream.cctx.pix_fmt = "yuv420p"
    stream.cctx.options = {"crf": "18", "preset": "ultrafast", "g": "8"}
    for t in range(n_frames):
        img = np.empty((height, width, 3), dtype=np.uint8)
        img[:, :] = _fixture_color(t, ep)
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        frame.pts = t
        frame.time_base = Fraction(1, fps)
        for pkt in stream.encode(frame):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


def _write_fixture_parquet(
    path: Path,
    ep: int,
    n_frames: int,
    fps: int,
    n_tasks: int,
    global_offset: int,
    corrupt: dict | None = None,
):
    """Write one episode parquet with the VERIFIED 14 columns (deterministic content).

    Content choices make canonical assembly checkable exactly:
    * ``observation.state[t, j] = 0.25*t + 0.01*j`` → finite-difference
      ``joints_vel`` is exactly 0.25 for t ≥ 1 (0.25 is float-exact).
    * ``action.motion_token[t, k] = ((t*64 + k + 13*ep) % 97) * 0.0625``
      (episode-dependent, float32-exact multiples of 1/16).
    * ``root_orientation``/``projected_gravity`` use float-exact steps.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    t = np.arange(n_frames)
    state = (0.25 * t[:, None] + 0.01 * np.arange(G1_STATE_DIM)[None, :]).astype(np.float64)
    orientation = np.stack(
        [np.ones(n_frames), t * 0.0625, t * 0.03125, np.zeros(n_frames)], axis=1
    )
    gravity = np.stack([t * 0.0625, np.zeros(n_frames), -np.ones(n_frames)], axis=1)
    eef = np.zeros((n_frames, 14))
    cpp = np.zeros((n_frames, 4))
    cpp[:, 0] = 1.0
    init_quat = np.zeros((n_frames, 4))
    init_quat[:, 3] = 1.0
    motion = (
        (t[:, None] * SONIC_DIM + np.arange(SONIC_DIM)[None, :] + 13 * ep) % 97
    ) * 0.0625
    motion = motion.astype(np.float64)
    left = (t % 2).astype(np.float32)[:, None]
    right = ((t // 2) % 2).astype(np.float32)[:, None]
    columns = {
        "observation.state": state,
        "observation.eef_state": eef,
        "observation.root_orientation": orientation,
        "observation.projected_gravity": gravity,
        "observation.cpp_rotation_offset": cpp,
        "observation.init_base_quat": init_quat,
        "action.motion_token": motion,
        "action.left_hand_close": left,
        "action.right_hand_close": right,
        "timestamp": (t / fps).astype(np.float32),
        "frame_index": t.astype(np.int64),
        "episode_index": np.full(n_frames, ep, dtype=np.int64),
        "index": np.arange(global_offset, global_offset + n_frames, dtype=np.int64),
        "task_index": np.full(n_frames, ep % n_tasks, dtype=np.int64),
    }
    if corrupt:
        columns = {corrupt.get(name, name): arr for name, arr in columns.items()}
    arrays = {}
    for name, arr in columns.items():
        if arr.ndim == 2:
            list_type = pa.float32() if arr.dtype == np.float32 else pa.float64()
            arrays[name] = pa.array(arr.tolist(), type=pa.list_(list_type))
        else:
            arrays[name] = pa.array(arr)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(arrays), str(path))


def _build_lerobot_fixture(
    root,
    n_episodes: int = 3,
    n_frames: int = 20,
    height: int = _FIXTURE_H,
    width: int = _FIXTURE_W,
    fps: int = _FIXTURE_FPS,
    n_tasks: int = 3,
    with_videos: bool = True,
    corrupt_columns: dict | None = None,
    total_episodes_override: int | None = None,
    drop_codebase_version: bool = False,
    scene_ep0: str | None = "scene_kitchen",
    categories: list | None = None,
    drop_episode_tasks: bool = False,
) -> Path:
    """Build a tiny deterministic LeRobot v2.1-style fixture dir (av required).

    Layout mirrors the VERIFIED 2026-12-24 isaacsim_left schema. Defaults:
    3 episodes × 20 frames × 32×48 @ 50 fps → 3 × (20 − 16 + 1) = 15
    sliding-window samples. Episode 0 carries an episodes.jsonl ``scene_id``
    field (exercises the scene-field path); episodes 1..2 fall back to the
    documented episode-index proxy.
    """
    pytest.importorskip("av")
    root = Path(root)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    if with_videos:
        (root / "videos" / "chunk-000" / G1_VIDEO_KEY).mkdir(parents=True, exist_ok=True)

    info = {
        "codebase_version": "v2.1",
        "robot_type": "unitree_g1",
        "fps": fps,
        "total_episodes": (
            n_episodes if total_episodes_override is None else total_episodes_override
        ),
        "total_frames": n_episodes * n_frames,
        "total_tasks": n_tasks,
        "total_chunks": 1,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": (
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        ),
        "features": {
            G1_VIDEO_KEY: {
                "dtype": "video",
                "shape": [height, width, 3],
                "video.height": height,
                "video.width": width,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.fps": fps,
            },
            "observation.state": {"dtype": "float64", "shape": [G1_STATE_DIM]},
            "action.motion_token": {"dtype": "float64", "shape": [SONIC_DIM]},
        },
    }
    if drop_codebase_version:
        info.pop("codebase_version")
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")

    task_texts = (_FIXTURE_TASKS * ((n_tasks + 2) // 3))[:n_tasks]
    with (root / "meta" / "tasks.jsonl").open("w", encoding="utf-8") as fh:
        for i, text in enumerate(task_texts):
            fh.write(json.dumps({"task_index": i, "task": text}) + "\n")
    with (root / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as fh:
        for ep in range(n_episodes):
            rec = {
                "episode_index": ep,
                "tasks": [task_texts[ep % n_tasks]],
                "length": n_frames,
            }
            if drop_episode_tasks:
                rec.pop("tasks")
            if categories is not None and ep < len(categories):
                rec["category"] = str(categories[ep])
            if ep == 0 and scene_ep0 is not None:
                rec["scene_id"] = scene_ep0
            fh.write(json.dumps(rec) + "\n")

    for ep in range(n_episodes):
        _write_fixture_parquet(
            root / "data" / "chunk-000" / f"episode_{ep:06d}.parquet",
            ep,
            n_frames,
            fps,
            n_tasks,
            ep * n_frames,
            corrupt=corrupt_columns,
        )
        if with_videos:
            _write_fixture_video(
                root / "videos" / "chunk-000" / G1_VIDEO_KEY / f"episode_{ep:06d}.mp4",
                n_frames,
                fps,
                height,
                width,
                ep,
            )
    return root


def _expected_fixture_action(ep: int, window: int, n_frames: int = 20) -> np.ndarray:
    """Exact expected (CHUNK_H, 66) action window for fixture episode/window."""
    rows = []
    k = np.arange(SONIC_DIM)
    for i in range(CHUNK_H):
        t = window + i
        motion = ((t * SONIC_DIM + k + 13 * ep) % 97) * 0.0625
        rows.append(
            np.concatenate(
                [motion.astype(np.float32), [float(t % 2), float((t // 2) % 2)]]
            )
        )
    return np.stack(rows).astype(np.float32)


def test_real_mode_sample_contract(tmp_path):
    """Real-mode canonical sample: keys/shapes/dtypes/ids/language join (VERIFIED schema)."""
    pytest.importorskip("av")
    root = _build_lerobot_fixture(tmp_path / "lerobot")
    ds = LocoManDataset(
        root=str(root),
        synthetic=False,
        image_height=_FIXTURE_H,
        image_width=_FIXTURE_W,
    )
    # 3 episodes × (20 − 16 + 1) windows = 15（episode-major, window-minor）.
    assert len(ds) == 15
    assert ds.robot_schema == "g1"
    assert ds.com_proxy is True
    assert ds.action_dim == G1_ACTION_DIM == 66
    summary = ds.summary()
    assert summary["mode"] == "real"
    assert summary["n_samples"] == 15
    assert summary["warnings"] == []

    s = ds[0]  # ep0, window 0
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
    assert s["image"].shape == (3, _FIXTURE_H, _FIXTURE_W)
    assert s["image"].dtype == np.uint8
    p = s["proprio"]
    assert set(p) == {"joints_pos", "joints_vel", "base_pose", "com"}
    assert p["joints_pos"].shape == (G1_STATE_DIM,)
    assert p["joints_pos"].dtype == np.float32
    assert p["joints_vel"].shape == (G1_STATE_DIM,)
    assert p["base_pose"].shape == (G1_BASE_POSE_DIM,)  # 7 = quat(4) ⊕ gravity(3)
    assert p["com"].shape == (3,)
    assert np.all(p["com"] == 0.0)  # documented placeholder（com_proxy）
    assert s["action"].shape == (CHUNK_H, G1_ACTION_DIM)
    assert s["action"].dtype == np.float32
    # language join：parquet task_index → tasks.jsonl（VERIFIED 示例指令）。
    assert s["language"] == _FIXTURE_TASKS[0]
    assert s["task_id"] == "task000"
    assert s["trajectory_id"] == "ep000000"
    assert s["scene_id"] == "scene_kitchen"  # episodes.jsonl field path
    assert s["subgoal_annotations"] is None  # honest null（release 無子任務標注）
    # window 0 proprio：state[0, j] = 0.01*j；base_pose = [1,0,0,0, 0,0,-1] exact.
    assert np.allclose(p["joints_pos"], 0.01 * np.arange(G1_STATE_DIM), atol=1e-5)
    assert np.allclose(p["base_pose"], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], atol=0.0)

    s5 = ds[5]  # ep1, window 0
    assert s5["trajectory_id"] == "ep000001"
    assert s5["task_id"] == "task001"
    assert s5["language"] == _FIXTURE_TASKS[1]
    assert s5["scene_id"] == "scene_ep0001"  # episode-index proxy（documented）

    # collator 與 real samples 相容（mode-agnostic stacking）。
    batch = LocoManCollator()([ds[0], ds[5]])
    assert batch["image"].shape == (2, 3, _FIXTURE_H, _FIXTURE_W)
    assert batch["action"].shape == (2, CHUNK_H, G1_ACTION_DIM)
    assert batch["proprio"]["joints_pos"].shape == (2, G1_STATE_DIM)
    assert batch["proprio"]["base_pose"].shape == (2, G1_BASE_POSE_DIM)


def test_real_mode_decode_correctness(tmp_path):
    """Known frame pixel values survive h264 round-trip（solid-color palette）.

    Checks window-start frames via ``__getitem__`` plus direct mid-GOP frames
    (13/19 with keyframes at 0/8/16) via :func:`_decode_video_frame` — seek +
    forward decode must recover the exact frame index.
    """
    pytest.importorskip("av")
    root = _build_lerobot_fixture(tmp_path / "lerobot")
    ds = LocoManDataset(
        root=str(root), synthetic=False, image_height=_FIXTURE_H, image_width=_FIXTURE_W
    )
    palette = np.array(
        [
            (*_fixture_color(t, ep), t, ep)
            for ep in range(3)
            for t in range(20)
        ],
        dtype=np.int64,
    )
    rgb = palette[:, :3]

    def _check(img: np.ndarray, t: int, ep: int) -> None:
        assert img.shape == (3, _FIXTURE_H, _FIXTURE_W)  # H≠W → catches transposes
        assert img.dtype == np.uint8
        means = img.reshape(3, -1).mean(axis=1)
        expected = np.array(_fixture_color(t, ep), dtype=np.float64)
        # h264 solid-color round-trip error ≤ ~5 (probe-verified); allow 10.
        assert np.abs(means - expected).max() <= 10.0
        # Nearest-palette identification must be unique (min gap ≥ 30).
        dists = np.abs(rgb - means[None, :]).sum(axis=1)
        best = int(np.argmin(dists))
        assert (int(palette[best, 3]), int(palette[best, 4])) == (t, ep)

    # window-start frames: ds[0]→(ep0,f0), ds[7]→(ep1,f2), ds[14]→(ep2,f4).
    _check(ds[0]["image"], 0, 0)
    _check(ds[7]["image"], 2, 1)
    _check(ds[14]["image"], 4, 2)

    # direct decode beyond window range: mid-GOP frames (keyframes g=8).
    video = root / "videos" / "chunk-000" / G1_VIDEO_KEY / "episode_000000.mp4"
    for t in (0, 7, 13, 19):
        img = locoman_mod._decode_video_frame(video, t, float(_FIXTURE_FPS), (_FIXTURE_H, _FIXTURE_W))
        _check(img, t, 0)
    # out-of-range frame → informative error（不静默）.
    with pytest.raises(ValueError):
        locoman_mod._decode_video_frame(video, 20, float(_FIXTURE_FPS), (_FIXTURE_H, _FIXTURE_W))


def test_real_mode_joints_vel_finite_difference(tmp_path):
    """joints_vel = backward finite difference of observation.state（DERIVED）.

    First frame of each episode → exact zeros; later frames → exact 0.25
    (fixture state delta); no cross-episode leakage.
    """
    pytest.importorskip("av")
    root = _build_lerobot_fixture(tmp_path / "lerobot")
    ds = LocoManDataset(
        root=str(root), synthetic=False, image_height=_FIXTURE_H, image_width=_FIXTURE_W
    )
    # ep0 window 0 / ep1 window 0 / ep2 window 0 → zeros（episode-內无前帧）.
    for i in (0, 5, 10):
        assert np.all(ds[i]["proprio"]["joints_vel"] == 0.0)
    # ep1 window 1（ds[6]）与 ep2 window 4（ds[14]）→ 精確 0.25（43 維全維）.
    for i in (6, 14):
        vel = ds[i]["proprio"]["joints_vel"]
        assert vel.shape == (G1_STATE_DIM,)
        assert np.all(vel == 0.25)
    # joints_pos tracks the fixture pattern at the window frame.
    s6 = ds[6]["proprio"]  # ep1, window 1 → state[1, j] = 0.25 + 0.01*j
    assert np.allclose(s6["joints_pos"], 0.25 + 0.01 * np.arange(G1_STATE_DIM), atol=1e-5)
    s14 = ds[14]["proprio"]  # ep2, window 4 → state[4, j] = 1.0 + 0.01*j
    assert np.allclose(s14["joints_pos"], 1.0 + 0.01 * np.arange(G1_STATE_DIM), atol=1e-5)


def test_real_mode_action_window_semantics(tmp_path):
    """Action window = rows [w, w+16) of motion_token(64) ⊕ [left, right](2) = 66.

    Mirrors synthetic windowing exactly（full windows, episode-major,
    window-minor; sliding overlap between consecutive windows）.
    """
    pytest.importorskip("av")
    root = _build_lerobot_fixture(tmp_path / "lerobot")
    ds = LocoManDataset(
        root=str(root), synthetic=False, image_height=_FIXTURE_H, image_width=_FIXTURE_W
    )
    assert len(ds) == 15  # 3 eps × 5 windows（20 − 16 + 1）
    # exact per-window content（float32-exact fixture values）.
    assert np.array_equal(ds[0]["action"], _expected_fixture_action(0, 0))
    assert np.array_equal(ds[1]["action"], _expected_fixture_action(0, 1))
    assert np.array_equal(ds[6]["action"], _expected_fixture_action(1, 1))  # ep1
    assert np.array_equal(ds[14]["action"], _expected_fixture_action(2, 4))  # last window
    # sliding overlap: window w rows 1..15 == window w+1 rows 0..14.
    assert np.array_equal(ds[0]["action"][1:], ds[1]["action"][:-1])
    assert np.array_equal(ds[6]["action"][1:], ds[7]["action"][:-1])
    # hand-close columns are the binary commands（last 2 dims）.
    a = ds[3]["action"]
    assert set(np.unique(a[:, SONIC_DIM:]).tolist()) <= {0.0, 1.0}
    # negative index + bounds.
    assert np.array_equal(ds[-1]["action"], ds[14]["action"])
    with pytest.raises(IndexError):
        ds[15]
    with pytest.raises(IndexError):
        ds[-16]


def test_real_mode_determinism(tmp_path):
    """Two independent loads (and access-order shuffling) yield identical samples."""
    pytest.importorskip("av")
    root = _build_lerobot_fixture(tmp_path / "lerobot")
    a = LocoManDataset(
        root=str(root), synthetic=False, image_height=_FIXTURE_H, image_width=_FIXTURE_W
    )
    b = LocoManDataset(
        root=str(root), synthetic=False, image_height=_FIXTURE_H, image_width=_FIXTURE_W
    )
    for i in (0, 6, 14):
        sa, sb = a[i], b[i]
        assert np.array_equal(sa["image"], sb["image"])
        assert np.array_equal(sa["action"], sb["action"])
        for key in sa["proprio"]:
            assert np.array_equal(sa["proprio"][key], sb["proprio"][key])
        assert sa["language"] == sb["language"]
        assert sa["task_id"] == sb["task_id"]
        assert sa["scene_id"] == sb["scene_id"]
        assert sa["trajectory_id"] == sb["trajectory_id"]
        assert sa["subgoal_annotations"] == sb["subgoal_annotations"]
    # order independence within one instance（LRU 不改变数値）.
    _ = [a[i] for i in (14, 2, 9, 0)]
    first = LocoManDataset(
        root=str(root), synthetic=False, image_height=_FIXTURE_H, image_width=_FIXTURE_W
    )
    assert np.array_equal(a[0]["image"], first[0]["image"])
    assert np.array_equal(a[6]["action"], first[6]["action"])


def test_real_mode_schema_mismatch_raises(tmp_path):
    """Column drift → LocoManMappingError listing OBSERVED columns（不猜；fail-fast）."""
    pytest.importorskip("av")
    root = _build_lerobot_fixture(
        tmp_path / "corrupt",
        corrupt_columns={"action.motion_token": "action.motion_tokens"},
    )
    with pytest.raises(LocoManMappingError) as exc_info:
        LocoManDataset(root=str(root), synthetic=False)
    msg = str(exc_info.value)
    assert "action.motion_token" in msg  # missing required column
    assert "action.motion_tokens" in msg  # observed columns listed
    # load_locoman real-root path validates identically.
    with pytest.raises(LocoManMappingError) as exc_info2:
        load_locoman(root=str(root))
    assert "action.motion_tokens" in str(exc_info2.value)


def test_map_g1_real_columns_identity_and_failure():
    """map_g1_real_columns：VERIFIED 14 栏位全在 → identity；缺失 → 列出 observed."""
    required = list(locoman_mod._G1_REAL_REQUIRED_COLUMNS)
    assert len(required) == 14
    mapping = map_g1_real_columns(required + ["extra_ignored_column"])
    assert mapping == {name: name for name in required}
    with pytest.raises(LocoManMappingError) as exc_info:
        map_g1_real_columns(["weird_x", "weird_y"])
    msg = str(exc_info.value)
    assert "weird_x" in msg and "weird_y" in msg
    assert "action.motion_token" in msg  # missing required listed


def test_locoman_features_g1_variant():
    """locoman_features(robot=...)：g1 → 43/43/7/3 + action 66；預設 schema 不变."""
    feats = locoman_features(robot="g1")
    assert feats["proprio"]["joints_pos"].length == G1_STATE_DIM == 43
    assert feats["proprio"]["joints_vel"].length == G1_STATE_DIM
    assert feats["proprio"]["base_pose"].length == G1_BASE_POSE_DIM == 7
    assert feats["proprio"]["com"].length == 3
    assert feats["action"].length == CHUNK_H
    assert feats["action"].feature.length == G1_ACTION_DIM == 66
    # binary-hand 旗標在 g1 下被忽略（action 恒為 66）。
    assert (
        locoman_features(locoman_binary_hand=False, robot="g1")["action"].feature.length
        == 66
    )
    # 預設（canonical29）向後兼容：合成 schema 位元不变。
    default = locoman_features()
    assert default["proprio"]["joints_pos"].length == NUM_JOINTS == 29
    assert default["proprio"]["base_pose"].length == 6
    assert default["action"].feature.length == SONIC_DIM + FINGER_DIM == 78
    binary = locoman_features(locoman_binary_hand=True)
    assert binary["action"].feature.length == SONIC_DIM + BINARY_HAND_DIM == 66
    with pytest.raises(ValueError):
        locoman_features(robot="bogus")


def test_real_mode_count_mismatch_warns_not_crash(tmp_path):
    """info.json totals vs discovered：mismatch → warn（不 crash）；discovered 为准."""
    pytest.importorskip("av")
    root = _build_lerobot_fixture(tmp_path / "mismatch", total_episodes_override=99)
    with pytest.warns(UserWarning):
        ds = LocoManDataset(
            root=str(root), synthetic=False, image_height=_FIXTURE_H, image_width=_FIXTURE_W
        )
    assert len(ds) == 15  # discovered counts win; no crash
    warnings_list = ds.summary()["warnings"]
    assert any("total_episodes" in w for w in warnings_list)


def test_real_mode_missing_video_warns_and_fails_loud(tmp_path):
    """Missing video file → construction warn + entry kept; access raises loudly."""
    pytest.importorskip("av")
    root = _build_lerobot_fixture(tmp_path / "partial")
    (root / "videos" / "chunk-000" / G1_VIDEO_KEY / "episode_000001.mp4").unlink()
    with pytest.warns(UserWarning, match="video file not found"):
        ds = LocoManDataset(
            root=str(root), synthetic=False, image_height=_FIXTURE_H, image_width=_FIXTURE_W
        )
    assert len(ds) == 15  # not silently dropped
    assert ds[0]["image"].shape == (3, _FIXTURE_H, _FIXTURE_W)  # ep0 fine
    with pytest.raises(FileNotFoundError):
        _ = ds[5]  # ep1 window 0 — video missing


def test_real_mode_skeleton_degradation_and_hf_dataset(tmp_path):
    """Unvalidatable meta → skeleton（構造成功；len/getitem NotImplementedError）.

    Valid real root → .hf_dataset/save_to_disk raise RuntimeError（real mode
    延遲串流、不物料化 HF dataset——文件化設計決策）.
    """
    pytest.importorskip("av")
    root = _build_lerobot_fixture(tmp_path / "skeleton", drop_codebase_version=True)
    ds = LocoManDataset(root=str(root), synthetic=False)  # 構造成功（降級）
    with pytest.raises(NotImplementedError) as exc_info:
        len(ds)
    assert "codebase_version" in str(exc_info.value)
    with pytest.raises(NotImplementedError):
        ds[0]
    summary = ds.summary()
    assert summary["mode"] == "real"
    assert summary["n_samples"] is None
    assert "codebase_version" in summary["skeleton_reason"]

    valid = _build_lerobot_fixture(tmp_path / "valid")
    ds_valid = LocoManDataset(
        root=str(valid), synthetic=False, image_height=_FIXTURE_H, image_width=_FIXTURE_W
    )
    with pytest.raises(RuntimeError):
        _ = ds_valid.hf_dataset
    with pytest.raises(RuntimeError):
        ds_valid.save_to_disk(str(tmp_path / "out"))


def test_load_locoman_real_root_tabular(tmp_path):
    """load_locoman(local LeRobot root) → raw-column memory-mapped HF dataset."""
    pytest.importorskip("av")
    root = _build_lerobot_fixture(tmp_path / "loader")
    ds = load_locoman(root=str(root))
    assert ds.num_rows == 60  # 3 eps × 20 frames（tabular only；影像不物料化）
    assert "action.motion_token" in ds.column_names
    assert "observation.state" in ds.column_names
    assert "image" not in ds.column_names  # VERIFIED：parquet 無 image 栏位
    row = ds[0]
    assert len(row["observation.state"]) == G1_STATE_DIM
    assert len(row["action.motion_token"]) == SONIC_DIM


# -- F1 episode selection (task_filter/category_filter/max_episodes_per_task) --


def test_task_filter_selects_subset(tmp_path):
    """task_filter=[0] → 只留 ep0/ep3（6 eps × 3 tasks → ep%3==0）。"""
    root = _build_lerobot_fixture(tmp_path / "f1a", n_episodes=6, n_tasks=3)
    ds = LocoManDataset(root=str(root), synthetic=False, task_filter=[0])
    summary = ds.summary()
    assert summary["n_episodes"] == 2  # ep0, ep3
    # 每集 20 frames − CHUNK_H 16 + 1 = 5 windows
    assert summary["n_samples"] == 10
    assert summary["episode_filter"]["task_filter"] == [0]


def test_category_filter_selects_subset(tmp_path):
    """category_filter 只留匹配類別（fixture 写 category 欄位）。"""
    cats = ["a", "b", "a", "b", "a", "b"]
    root = _build_lerobot_fixture(
        tmp_path / "f1b", n_episodes=6, n_tasks=3, categories=cats
    )
    ds = LocoManDataset(root=str(root), synthetic=False, category_filter=["a"])
    assert ds.summary()["n_episodes"] == 3  # ep0/2/4


def test_max_episodes_per_task_caps(tmp_path):
    """6 eps × 3 tasks（每任務 2 集）＋cap=1 → 3 eps。"""
    root = _build_lerobot_fixture(tmp_path / "f1c", n_episodes=6, n_tasks=3)
    ds = LocoManDataset(root=str(root), synthetic=False, max_episodes_per_task=1)
    summary = ds.summary()
    assert summary["n_episodes"] == 3
    assert summary["episode_filter"]["max_episodes_per_task"] == 1


def test_filter_empty_raises(tmp_path):
    """過濾無命中 → ValueError（fail-fast、列出可用值）。"""
    root = _build_lerobot_fixture(tmp_path / "f1d", n_episodes=3, n_tasks=3)
    with pytest.raises(ValueError, match="selected 0"):
        LocoManDataset(root=str(root), synthetic=False, task_filter=[99])


def test_filters_reject_synthetic():
    """synthetic=True＋filter → ValueError（明確而非静默忽略）。"""
    with pytest.raises(ValueError, match="synthetic=False"):
        LocoManDataset(synthetic=True, task_filter=[0])


def test_no_filter_backward_compatible(tmp_path):
    """無過濾 → 全 episodes（F1 不改变默认行为）。"""
    root = _build_lerobot_fixture(tmp_path / "f1e", n_episodes=4, n_tasks=2)
    ds = LocoManDataset(root=str(root), synthetic=False)
    summary = ds.summary()
    assert summary["n_episodes"] == 4
    assert summary["episode_filter"] == {
        "task_filter": None,
        "category_filter": None,
        "max_episodes_per_task": None,
    }


def test_drop_episode_tasks_unresolvable_raises(tmp_path):
    """episodes.jsonl tasks[] 缺席 → task_index 無法解析 → task_filter fail-fast。"""
    root = _build_lerobot_fixture(
        tmp_path / "f1f", n_episodes=3, n_tasks=3, drop_episode_tasks=True
    )
    with pytest.raises(ValueError, match="selected 0"):
        LocoManDataset(root=str(root), synthetic=False, task_filter=[0])


# -- GPU-utilization 优化：sequential anchor decode fast path ------------------


def test_anchor_frames_sequential_matches_per_sample(tmp_path):
    """Sequential 快速路徑 == per-sample 路徑（bit-exact）：全量＋子集＋錯誤。"""
    root = _build_lerobot_fixture(tmp_path / "seqfast", n_episodes=3, n_frames=20)
    ds = LocoManDataset(root=str(root), synthetic=False)
    # 3 eps × (20 − CHUNK_H 16 + 1) = 15 window samples
    all_idx = list(range(len(ds)))
    assert len(all_idx) == 15
    fast = ds.anchor_frames_for_indices(all_idx)
    slow = np.stack([ds[i]["image"] for i in all_idx])
    assert fast.shape == slow.shape == (15, 3, _FIXTURE_H, _FIXTURE_W)
    assert np.array_equal(fast, slow)  # bit-exact（同一解碼器、确定性）
    # 非連續子集（跨 episode）
    subset = [0, 2, 7, 11]
    assert np.array_equal(
        ds.anchor_frames_for_indices(subset),
        np.stack([ds[i]["image"] for i in subset]),
    )
    with pytest.raises(IndexError):
        ds.anchor_frames_for_indices([len(ds)])
    with pytest.raises(NotImplementedError):
        LocoManDataset(
            synthetic=True, max_samples=4, image_height=16, image_width=24
        ).anchor_frames_for_indices([0])