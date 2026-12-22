"""Reference bank tests (§7 Stage S). Pure numpy — runs locally."""

import numpy as np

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


def test_save_load_roundtrip(tmp_path):
    """npz roundtrip preserves metadata and latents."""
    bank = _synthetic_bank(seed=3)
    path = tmp_path / "bank.npz"
    bank.save(path)
    loaded = ReferenceBank.load(path)
    assert len(loaded) == len(bank)
    for a, b in zip(loaded.records, bank.records):
        assert a.subtask_text == b.subtask_text
        assert a.trajectory_id == b.trajectory_id
        assert np.allclose(a.z_boundary, b.z_boundary)
        assert np.allclose(a.z_context, b.z_context)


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
