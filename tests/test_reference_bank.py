"""Reference bank tests (§7 Stage S). Pure numpy＋HF datasets — runs locally.

W4/P10.6（INTERFACES §7.3）：storage 層測 save_to_disk/load_from_disk
roundtrip；npz 已退役——load() 對 .npz 路徑須 raise 附迁移说明。
"""

import numpy as np
import pytest

from jaguar.data.reference_bank import ReferenceBank, ReferenceRecord


def _synthetic_bank(n_traj=6, n_seg=3, P=4, d=8, seed=0):
    """Deterministic bank: tasks cycle mod 3, texts alternate pick/place."""
    rng = np.random.default_rng(seed)
    records = []
    for ti in range(n_traj):
        task = f"task_{ti % 3}"
        scene = f"scene_{ti % 2}"
        for si in range(n_seg):
            start = si * 20
            end = start + 20
            text = f"{'pick' if ti % 2 == 0 else 'place'} object {si}"
            records.append(
                ReferenceRecord(
                    trajectory_id=f"traj_{ti}",
                    task_id=task,
                    scene_id=scene,
                    subtask_index=si,
                    subtask_text=text,
                    start=start,
                    end=end,
                    z_context=rng.normal(size=(P, d)),
                    z_boundary=rng.normal(size=(P, d)),
                )
            )
    return ReferenceBank(records)


def test_len_and_references_for():
    """references_for returns exactly the z*_i of one sub-task type."""
    bank = _synthetic_bank()
    assert len(bank) == 18
    refs = bank.references_for("pick object 0")
    assert refs.shape == (3, 4, 8)  # traj 0, 2, 4 are 'pick'


def test_negatives_for():
    """negatives_for excludes the given sub-task text."""
    bank = _synthetic_bank()
    neg = bank.negatives_for("pick object 0")
    assert neg.shape[0] == len(bank) - 3


def test_held_out_split_stratified_and_deterministic():
    """Split keeps every task on both sides and is seed-deterministic."""
    bank = _synthetic_bank(n_traj=9, seed=1)  # 27 records, 3 tasks × 9
    train, held = bank.held_out_split(frac=0.2, stratify=("task_id",), seed=42)
    all_tasks = {r.task_id for r in bank.records}
    assert {r.task_id for r in train.records} == all_tasks
    assert {r.task_id for r in held.records} == all_tasks

    train2, held2 = bank.held_out_split(frac=0.2, stratify=("task_id",), seed=42)
    key = lambda r: (r.trajectory_id, r.subtask_index)  # noqa: E731
    assert [key(r) for r in train2.records] == [key(r) for r in train.records]

    train_keys = {key(r) for r in train.records}
    held_keys = {key(r) for r in held.records}
    assert not (train_keys & held_keys)
    assert len(train.records) + len(held.records) == len(bank)


def test_qc_sample_protocol_fields():
    """QC sheet carries proposed boundaries/texts + κ protocol (≤ n traj)."""
    bank = _synthetic_bank(n_traj=50, seed=2)
    qc = bank.qc_sample(n=200, seed=0)
    assert len(qc) == 50  # only 50 trajectories available
    for item in qc:
        assert "proposed_boundaries" in item
        assert "proposed_texts" in item
        assert "kappa" in item["annotation_protocol"]


def test_save_load_roundtrip_hf_datasets(tmp_path):
    """HF datasets roundtrip preserves metadata and latents (§7.3, W4/P10.6).

    z 以 float32 Sequence＋shape 欄位存储；reload 後 record 欄位逐一相等
    （float32 舍入在 np.allclose 默认容差内）。
    """
    bank = _synthetic_bank(seed=3)
    path = tmp_path / "bank"
    bank.save(path)
    # 存储层确实是 HF datasets 目录（save_to_disk 产物）
    assert (path / "dataset_info.json").exists()
    loaded = ReferenceBank.load(path)
    assert len(loaded) == len(bank)
    for a, b in zip(loaded.records, bank.records):
        assert a.trajectory_id == b.trajectory_id
        assert a.task_id == b.task_id
        assert a.scene_id == b.scene_id
        assert a.subtask_index == b.subtask_index
        assert a.subtask_text == b.subtask_text
        assert a.start == b.start
        assert a.end == b.end
        assert a.z_context.shape == b.z_context.shape
        assert a.z_boundary.shape == b.z_boundary.shape
        assert np.allclose(a.z_boundary, b.z_boundary)
        assert np.allclose(a.z_context, b.z_context)


def test_save_load_roundtrip_mixed_shapes_and_mock_label(tmp_path):
    """不同 (P, d) 的 z 共存＋mock 标记（可變長度 Sequence 的選擇依據）。"""
    rng = np.random.default_rng(11)
    records = [
        ReferenceRecord(
            trajectory_id=f"t{i}",
            task_id="task_0",
            scene_id="s0",
            subtask_index=0,
            subtask_text=f"text_{i}",
            start=0,
            end=10,
            z_context=rng.normal(size=(2 + i, 4)),
            z_boundary=rng.normal(size=(2 + i, 4)),
        )
        for i in range(3)
    ]
    bank = ReferenceBank(records)
    path = tmp_path / "mixed_bank"
    bank.save(path, mock=True)
    loaded = ReferenceBank.load(path)
    assert [r.z_context.shape for r in loaded.records] == [
        r.z_context.shape for r in bank.records
    ]
    import datasets

    ds = datasets.Dataset.load_from_disk(str(path))
    assert ds.info.description is not None and "MOCK" in ds.info.description


def test_save_load_roundtrip_empty_bank(tmp_path):
    """空 bank roundtrip：held-out split 可为空（datasets 5.2.0 空目录 workaround）。"""
    bank = ReferenceBank([])
    path = tmp_path / "empty_bank"
    bank.save(path)
    loaded = ReferenceBank.load(path)
    assert len(loaded) == 0
    assert loaded.records == []


def test_load_npz_raises_with_migration_note(tmp_path):
    """npz 已退役（W4/P10.6）：load() 对 .npz 路径 raise ValueError 附迁移说明。"""
    npz_path = tmp_path / "legacy_bank.npz"
    np.savez_compressed(npz_path, dummy=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="npz"):
        ReferenceBank.load(npz_path)


def test_save_npz_path_raises(tmp_path):
    """save() 同样拒绝 .npz 路径——格式退役对存/取一致（§7.3）。"""
    bank = _synthetic_bank(seed=0)
    with pytest.raises(ValueError, match="npz"):
        bank.save(tmp_path / "bank.npz")


def test_build_with_template_and_custom_namer():
    """build() names sub-tasks via template fallback or a custom VLM namer."""
    rng = np.random.default_rng(9)
    z_streams = {"t0": rng.normal(size=(60, 4, 8))}
    segments = {"t0": [(0, 20), (20, 40), (40, 60)]}
    metas = {"t0": {"task_id": "task_x", "scene_id": "s0", "instruction": "tidy the table"}}

    bank = ReferenceBank.build(z_streams, segments, metas)
    assert len(bank) == 3
    assert bank.records[0].subtask_text == "subtask 1: tidy the table"
    # boundary latent = last frame of the segment (end - 1)
    assert np.allclose(bank.records[0].z_boundary, z_streams["t0"][19])
    assert np.allclose(bank.records[0].z_context, z_streams["t0"][0])

    bank2 = ReferenceBank.build(
        z_streams, segments, metas, vlm_namer=lambda frames, instr: f"seg({len(frames)})"
    )
    assert bank2.records[1].subtask_text == "seg(20)"
