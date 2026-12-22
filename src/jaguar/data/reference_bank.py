"""Stage S reference latent bank: R = {(z_context, s_i, z*_i)} (§7 Stage S, v0.10).

For each segmented sub-task, the latent at the segment boundary is the
*correct reference latent goal* (the proposer's preprocessing idea): LGF
trains against these (RAG-1) and Stage V audits against held-out ones
(R1/R2). Automatic segmentation is the weakest link — human QC (κ≥0.7) is
the guard, with fallback to a human-annotated subset (500 trajectories).
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["ReferenceRecord", "ReferenceBank"]

# A VLM namer maps (segment latents, task instruction) → sub-task text.
VlmNamer = Callable[[np.ndarray, str], str]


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
                if vlm_namer is None:
                    text = (
                        f"subtask {i + 1}: {instruction}"
                        if instruction
                        else f"subtask_{i + 1}"
                    )
                else:
                    text = vlm_namer(z[s:e], instruction)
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

    # -- persistence ----------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Save the bank to a compressed ``.npz`` (arrays + JSON metadata).

        Args:
            path: Destination file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = [
            {
                "trajectory_id": r.trajectory_id,
                "task_id": r.task_id,
                "scene_id": r.scene_id,
                "subtask_index": r.subtask_index,
                "subtask_text": r.subtask_text,
                "start": r.start,
                "end": r.end,
            }
            for r in self.records
        ]
        np.savez_compressed(
            path,
            z_boundary=np.stack([r.z_boundary for r in self.records]),
            z_context=np.stack([r.z_context for r in self.records]),
            meta_json=np.array(json.dumps(meta)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ReferenceBank":
        """Load a bank saved by :meth:`save`.

        Args:
            path: Source ``.npz`` file.

        Returns:
            Reconstructed :class:`ReferenceBank`.
        """
        data = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        records = [
            ReferenceRecord(
                trajectory_id=m["trajectory_id"],
                task_id=m["task_id"],
                scene_id=m["scene_id"],
                subtask_index=m["subtask_index"],
                subtask_text=m["subtask_text"],
                start=m["start"],
                end=m["end"],
                z_context=zc,
                z_boundary=zb,
            )
            for m, zc, zb in zip(
                meta, data["z_context"], data["z_boundary"]
            )
        ]
        return cls(records)
