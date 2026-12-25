"""Stage S reference latent bank: R = {(z_context, s_i, z*_i)} (§7 Stage S, v0.10).

For each segmented sub-task, the latent at the segment boundary is the
*correct reference latent goal* (the proposer's preprocessing idea): LGF
trains against these (RAG-1) and Stage V audits against held-out ones
(R1/R2). Automatic segmentation is the weakest link — human QC (κ≥0.7) is
the guard, with fallback to a human-annotated subset (500 trajectories).

Storage (W4/P10.6, INTERFACES §7.3): HuggingFace ``datasets`` directory —
:meth:`ReferenceBank.save` / :meth:`ReferenceBank.load` map to
``Dataset.save_to_disk`` / ``Dataset.load_from_disk``; the legacy ``.npz``
format is retired. In-memory logic (build / split / QC / RAG accessors)
keeps its numpy internals and signatures unchanged (§7.3).
"""

from __future__ import annotations

import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import datasets
import numpy as np

__all__ = ["ReferenceRecord", "ReferenceBank"]

# A VLM namer maps (segment latents, task instruction) → sub-task text.
VlmNamer = Callable[[np.ndarray, str], str]

# Synthetic 产出 MOCK 标签（INTERFACES §7.4；与 data/ 兄弟模块同一字串）。
MOCK_LABEL = "MOCK — pipeline check only, not research results"

# Canonical HF datasets row schema（INTERFACES §7.3）：ReferenceRecord 欄位＋
# z 陣列 flatten 為 ``Sequence(float32)``＋shape 欄位（``z_*_shape``）。
# 實測選擇（datasets 5.2.0，本機驗證）：可變長度 Sequence＋shape 欄位——
# 各 record 的 P·d 可能不同（不同 encoder 組態），float32 roundtrip 位元精确；
# 定長 Sequence 則需要全域一致的 P·d，contract 未保證此事。
_BANK_FEATURES = datasets.Features(
    {
        "trajectory_id": datasets.Value("string"),
        "task_id": datasets.Value("string"),
        "scene_id": datasets.Value("string"),
        "subtask_index": datasets.Value("int64"),
        "subtask_text": datasets.Value("string"),
        "start": datasets.Value("int64"),
        "end": datasets.Value("int64"),
        "z_context": datasets.Sequence(datasets.Value("float32")),
        "z_boundary": datasets.Sequence(datasets.Value("float32")),
        "z_context_shape": datasets.Sequence(datasets.Value("int64")),
        "z_boundary_shape": datasets.Sequence(datasets.Value("int64")),
    }
)


@dataclass
class ReferenceRecord:
    """One sub-task reference: context latent, text, and boundary reference goal.

    Attributes:
        trajectory_id: Source trajectory identifier.
        task_id: LocoMan task identifier.
        scene_id: Scene identifier (20 fixed scenes per task in the harness).
        subtask_index: Position of the sub-task within the trajectory.
        subtask_text: Sub-task text ``s_i`` (VLM naming or template fallback).
        start: First frame of the segment.
        end: Boundary frame (exclusive end of the segment).
        z_context: ``(P, d)`` latent at the segment start.
        z_boundary: ``(P, d)`` latent at the achieved state (= reference goal
            ``z*_i``; convention: last frame of the segment, ``end - 1``).
    """

    trajectory_id: str
    task_id: str
    scene_id: str
    subtask_index: int
    subtask_text: str
    start: int
    end: int
    z_context: np.ndarray
    z_boundary: np.ndarray


class ReferenceBank:
    """Collection of sub-task reference latent goals with split/QC utilities.

    Args:
        records: Reference records (one per segmented sub-task).
    """

    def __init__(self, records: Sequence[ReferenceRecord]):
        self.records: List[ReferenceRecord] = list(records)

    def __len__(self) -> int:
        return len(self.records)

    # -- construction ------------------------------------------------------

    @classmethod
    def build(
        cls,
        z_streams: Dict[str, np.ndarray],
        segments: Dict[str, Sequence[Tuple[int, int]]],
        metas: Dict[str, dict],
        vlm_namer: Optional[VlmNamer] = None,
        named_texts: Optional[Dict[Tuple[str, int, int], str]] = None,
    ) -> "ReferenceBank":
        """Build the bank from encoded trajectory latents plus segmentation.

        Args:
            z_streams: ``{trajectory_id: (T, P, d)}`` encoded latents.
            segments: ``{trajectory_id: [(start, end), ...]}`` from
                :func:`jaguar.data.segmentation.segment_trajectories`.
            metas: ``{trajectory_id: {"task_id", "scene_id", "instruction"}}``.
            vlm_namer: Optional ``(segment_latents, instruction) -> text``;
                ``None`` falls back to a deterministic template
                (``"subtask {i+1}: {instruction}"``) for smoke tests.
            named_texts: Optional pre-computed ``{(traj_id, start, end): text}``
                (stage_s VLM keyframe naming, E3) — takes precedence over the
                ``vlm_namer`` hook; segments missing from it fall back to the
                hook/template.

        Returns:
            Populated :class:`ReferenceBank`.

        Raises:
            KeyError: If a segment references an unknown trajectory.
        """
        records: List[ReferenceRecord] = []
        for traj_id, segs in segments.items():
            if traj_id not in z_streams:
                raise KeyError(f"trajectory {traj_id!r} has no latent stream")
            z = np.asarray(z_streams[traj_id])
            meta = metas[traj_id]
            instruction = meta.get("instruction", "")
            T = z.shape[0]
            for i, (s, e) in enumerate(segs):
                if named_texts is not None and (traj_id, s, e) in named_texts:
                    text = named_texts[(traj_id, s, e)]  # stage_s VLM naming (E3)
                elif callable(vlm_namer):
                    text = vlm_namer(z[s:e], instruction)  # legacy 2-arg hook
                else:
                    # vlm_namer None 或 name_segment 协议对象（stage_s E3）且
                    # named_texts 缺 key：naming 是 stage_s 的職責（vlm_stats
                    # 已計數）；build 不再誤呼叫、落模板 fallback（誠實——
                    # 2026-12-25 修复：先前會 TypeError crash 整個 build）。
                    text = (
                        f"subtask {i + 1}: {instruction}"
                        if instruction
                        else f"subtask_{i + 1}"
                    )
                boundary_idx = min(max(e - 1, s), T - 1)
                records.append(
                    ReferenceRecord(
                        trajectory_id=traj_id,
                        task_id=meta["task_id"],
                        scene_id=meta["scene_id"],
                        subtask_index=i,
                        subtask_text=text,
                        start=int(s),
                        end=int(e),
                        z_context=z[s],
                        z_boundary=z[boundary_idx],
                    )
                )
        return cls(records)

    # -- splitting ----------------------------------------------------------

    def held_out_split(
        self,
        frac: float = 0.1,
        stratify: Tuple[str, ...] = ("task_id",),
        seed: int = 0,
    ) -> Tuple["ReferenceBank", "ReferenceBank"]:
        """Deterministic stratified split: (train, held-out-for-Stage-V).

        Groups by the ``stratify`` keys so every group with ≥2 records keeps
        ≥1 record on the train side; the held-out side feeds the R1/R2 audit
        (§8.14 V.1b).

        Args:
            frac: Held-out fraction (per group, rounded).
            stratify: Record attribute names forming the group key.
            seed: RNG seed (deterministic splits).

        Returns:
            ``(train_bank, heldout_bank)``.
        """
        rng = np.random.default_rng(seed)
        groups: Dict[tuple, List[int]] = defaultdict(list)
        for idx, r in enumerate(self.records):
            key = tuple(getattr(r, k) for k in stratify)
            groups[key].append(idx)
        train_idx: List[int] = []
        eval_idx: List[int] = []
        for key in sorted(groups, key=repr):
            idxs = list(groups[key])
            rng.shuffle(idxs)
            n_eval = int(round(len(idxs) * frac))
            if len(idxs) >= 2:
                n_eval = min(n_eval, len(idxs) - 1)
            eval_idx.extend(idxs[:n_eval])
            train_idx.extend(idxs[n_eval:])
        rng.shuffle(train_idx)
        rng.shuffle(eval_idx)
        return (
            ReferenceBank([self.records[i] for i in train_idx]),
            ReferenceBank([self.records[i] for i in eval_idx]),
        )

    # -- RAG accessors -------------------------------------------------------

    def references_for(self, subtask_text: str) -> np.ndarray:
        """Reference goals ``z*_i`` for one sub-task type (RAG-1 positives).

        Args:
            subtask_text: Exact sub-task text.

        Returns:
            ``(n, P, d)`` array of boundary latents.

        Raises:
            KeyError: If no record carries this sub-task text.
        """
        zs = [r.z_boundary for r in self.records if r.subtask_text == subtask_text]
        if not zs:
            raise KeyError(f"no references for subtask {subtask_text!r}")
        return np.stack(zs)

    def negatives_for(self, exclude_text: str) -> np.ndarray:
        """References of *other* sub-tasks (RAG-2 negatives).

        Args:
            exclude_text: Sub-task text to exclude.

        Returns:
            ``(n, P, d)`` array (empty-shaped ``(0,)`` when nothing remains).
        """
        zs = [r.z_boundary for r in self.records if r.subtask_text != exclude_text]
        return np.stack(zs) if zs else np.zeros((0,))

    # -- human QC ------------------------------------------------------------

    def qc_sample(
        self, n: int = 200, seed: int = 0
    ) -> List[dict]:
        """Export the human QC sheet (§7 Stage S: 200 traj × 2 annotators).

        Each entry carries the proposed boundaries/texts for one trajectory
        plus the annotation protocol. Pass criterion: boundary P/R and text
        correctness agreed by 2 annotators with Cohen's κ ≥ 0.7; on failure,
        fall back to the human-annotated subset (500 trajectories).

        Args:
            n: Maximum trajectories to sample.
            seed: Sampling seed.

        Returns:
            List of QC sheet entries (≤ ``n``).
        """
        rng = np.random.default_rng(seed)
        by_traj: Dict[str, List[ReferenceRecord]] = defaultdict(list)
        for r in self.records:
            by_traj[r.trajectory_id].append(r)
        ids = list(by_traj.keys())
        rng.shuffle(ids)
        out: List[dict] = []
        for tid in ids[:n]:
            rs = sorted(by_traj[tid], key=lambda r: r.subtask_index)
            out.append(
                {
                    "trajectory_id": tid,
                    "task_id": rs[0].task_id,
                    "scene_id": rs[0].scene_id,
                    "proposed_boundaries": [r.end for r in rs],
                    "proposed_texts": [r.subtask_text for r in rs],
                    "n_segments": len(rs),
                    "annotation_protocol": (
                        "boundary P/R vs human segmentation + text correctness;"
                        " 2 annotators; Cohen kappa >= 0.7 to pass"
                    ),
                }
            )
        return out

    # -- persistence (HF datasets；INTERFACES §7.3，W4/P10.6) ------------------

    def save(self, path: str | Path, mock: bool = False) -> None:
        """Save the bank as a HuggingFace ``datasets`` directory (§7.3).

        Row schema：ReferenceRecord 標量欄位＋``z_context``/``z_boundary``
        flatten 為 ``Sequence(float32)``＋``z_context_shape``/
        ``z_boundary_shape`` shape 欄位（原 ``(P, d)``）。

        Args:
            path: Destination directory（已存在時先清空——重存语义與舊 npz
                覆寫一致；datasets ``save_to_disk`` 不會清除殘留 shard）。
            mock: 標記為 synthetic 产出（``info.description``＝MOCK_LABEL，
                INTERFACES §7.4）。
        """
        path = Path(path)
        if path.suffix == ".npz":
            raise ValueError(
                f"{path}: .npz 格式已退役（W4/P10.6，INTERFACES §7.3）——"
                "請改存 HuggingFace datasets 目錄（save_to_disk）。"
            )
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {
                "trajectory_id": r.trajectory_id,
                "task_id": r.task_id,
                "scene_id": r.scene_id,
                "subtask_index": int(r.subtask_index),
                "subtask_text": r.subtask_text,
                "start": int(r.start),
                "end": int(r.end),
                "z_context": np.asarray(r.z_context, dtype=np.float32).ravel().tolist(),
                "z_boundary": np.asarray(r.z_boundary, dtype=np.float32).ravel().tolist(),
                "z_context_shape": list(np.asarray(r.z_context).shape),
                "z_boundary_shape": list(np.asarray(r.z_boundary).shape),
            }
            for r in self.records
        ]
        ds = _records_to_dataset(rows)
        if mock:
            ds.info.description = MOCK_LABEL
        ds.save_to_disk(str(path))

    @classmethod
    def load(cls, path: str | Path) -> "ReferenceBank":
        """Load a bank saved by :meth:`save` from an HF datasets directory.

        Args:
            path: Directory written by ``Dataset.save_to_disk``.

        Returns:
            Reconstructed :class:`ReferenceBank`（z 陣列還原為 ``(P, d)``
            float32 ndarray；列顺序與存檔一致）。

        Raises:
            ValueError: 若 ``path`` 為 ``.npz`` 檔（格式已退役，
                W4/P10.6，INTERFACES §7.3）——附迁移说明。
            FileNotFoundError: 若 ``path`` 不存在。
        """
        path = Path(path)
        if path.suffix == ".npz":
            raise ValueError(
                f"{path}: .npz 格式已退役（W4/P10.6，INTERFACES §7.3）。"
                "迁移：以舊 npz 重跑 Stage S（build_reference_bank_from_dataset"
                " → save_stage_s_outputs）改存 HF datasets 目錄；下游"
                " ReferenceBank.load 現在只接受 save_to_disk 產出的目錄。"
            )
        if not path.exists():
            raise FileNotFoundError(f"reference bank directory not found: {path}")
        # 空 bank（0 列）實測（datasets 5.2.0）：save_to_disk 只寫
        # state.json＋dataset_info.json、無 arrow shard，load_from_disk 會
        # IndexError——此處偵測空目錄直接回傳空 bank（held-out split 可能為空）。
        if (path / "dataset_info.json").exists() and not any(path.glob("*.arrow")):
            return cls([])
        ds = datasets.Dataset.load_from_disk(str(path))
        records: List[ReferenceRecord] = []
        for row in ds:
            zc = np.asarray(row["z_context"], dtype=np.float32).reshape(
                tuple(row["z_context_shape"])
            )
            zb = np.asarray(row["z_boundary"], dtype=np.float32).reshape(
                tuple(row["z_boundary_shape"])
            )
            records.append(
                ReferenceRecord(
                    trajectory_id=row["trajectory_id"],
                    task_id=row["task_id"],
                    scene_id=row["scene_id"],
                    subtask_index=int(row["subtask_index"]),
                    subtask_text=row["subtask_text"],
                    start=int(row["start"]),
                    end=int(row["end"]),
                    z_context=zc,
                    z_boundary=zb,
                )
            )
        return cls(records)


def _records_to_dataset(rows: List[dict]) -> datasets.Dataset:
    """Build a schema-fixed :class:`datasets.Dataset` from bank rows.

    空 bank 走 ``from_dict`` 空欄位路徑：datasets 5.2.0 的
    ``from_list([], features=...)`` 會因 empty table 推論失敗而 raise
    （本機實測），空列 dict 則可正常 build＋save。

    Args:
        rows: 已 flatten 的 row dicts（見 :meth:`ReferenceBank.save`）。

    Returns:
        Schema 固定為 :data:`_BANK_FEATURES` 的 Dataset。
    """
    if rows:
        return datasets.Dataset.from_list(rows, features=_BANK_FEATURES)
    return datasets.Dataset.from_dict(
        {name: [] for name in _BANK_FEATURES}, features=_BANK_FEATURES
    )
