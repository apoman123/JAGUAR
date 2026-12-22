"""LocoMan dataset loader + task registry (proposal §7 Stage C, §8.1; plan P5.1).

Data source (proposal §7 Stage C): the LocoMan benchmark — 14,510 G1
teleoperation trajectories (released training split: 36 tasks × ~500
episodes ≈ 18,000 episodes / 10.86M frames @ 50 Hz, LeRobot v2.1 format,
CC BY 4.0). Its action space is *isomorphic* to JAGUAR's J1→J0 interface
(SONIC 64-dim motion tokens + hand command), so LocoMan trajectories feed
Stage C training directly (action space isomorphism, §7 Stage C).

Observations (proposal §8.1): left head camera RGB 672×376 → ``image`` is
``(3, 376, 672)`` uint8 (H=376, W=672; config defaults ``data.image_h`` /
``data.image_w``), plus robot state: 29-DoF modified G1 joint positions /
velocities, base pose (6), CoM estimate (3) (§4.1 proprio encoder inputs).

Action width (proposal §4.1, §8.1): the full interface is 78-dim = 64 SONIC
+ 14 finger dims. The LocoMan protocol simplifies the hands to closed-loop
linkages driven by a binary open/close command, so
``locoman_binary_hand=True`` yields 64 + 2 = 66-dim actions (§4.1; the
matching switch on ``ActionEncoder`` uses ``binary_hand_dim=2``).

Harness (proposal §8.1): LocoMan-Base = 36 tasks × 20 fixed initial scenes
= 720 trials per method; ``LocoManTaskRegistry.harness_tasks`` enumerates
the 36 tasks (6 per category) consumed by the eval harness (§8.1).

Expected LeRobot directory layout for the real dataset (documented
best-effort — **Risk R3**: the exact LocoManBench release schema, including
field names and whether Long-Horizon subgoal timestamps are included, must
be verified server-side before use; see the TODO comments below):

    root/
      meta/info.json                             # dataset metadata (features, fps, ...)
      meta/episodes.jsonl                        # per-episode metadata
      data/chunk-000/episode_000000.parquet      # per-episode frame tables
      videos/chunk-000/observation.images.head/episode_000000.mp4

The real path validates this layout and then raises ``NotImplementedError``
on access: frame decoding needs the server-side stack (lerobot/pyarrow +
video decoder) and the unverified field mapping (Risk R3). For local
pipeline checks use ``synthetic=True`` — deterministic MOCK data
(MOCK — pipeline check only, not research results).

Pure numpy/stdlib only: no torch import at module level (INTERFACES §0.3);
torch conversion of collated batches is the trainer's job.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "CATEGORIES",
    "TaskSpec",
    "LocoManTaskRegistry",
    "LocoManDataset",
    "LocoManCollator",
]

# --------------------------------------------------------------------------
# Canonical constants (INTERFACES §2; proposal §4.1, §8.1)
# --------------------------------------------------------------------------

CATEGORIES: Tuple[str, ...] = (
    "lower_body",
    "upper_body",
    "postural",
    "whole_body",
    "bimanual",
    "long_horizon",
)

SONIC_DIM = 64
FINGER_DIM = 14
BINARY_HAND_DIM = 2
CHUNK_H = 16  # action chunk (1.6 s @ ~10 token/s, §4.1)
NUM_JOINTS = 29  # modified Unitree G1 (LocoMan config, §8.1)
BASE_POSE_DIM = 6
COM_DIM = 3
DEFAULT_IMAGE_H = 376  # data.image_h (left head camera 672×376, §8.1)
DEFAULT_IMAGE_W = 672  # data.image_w

N_HARNESS_TASKS = 36  # LocoMan-Base task count (§8.1)
N_HARNESS_SCENES = 20  # fixed initial scenes per task (§8.1)

# Synthetic-mode constants (deterministic smoke data; MOCK only).
SYNTH_SEED = 20261222
SYNTH_TRAJS_PER_TASK = 2
SYNTH_TRAJ_LEN = 24  # frames per synthetic trajectory (≥ CHUNK_H + 1)

MOCK_LABEL = "MOCK — pipeline check only, not research results"

# Synthetic task-id prefixes per category (INTERFACES §4.11: lb/ub/pa/wc/bi/lh).
_CATEGORY_PREFIX = {
    "lower_body": "lb",
    "upper_body": "ub",
    "postural": "pa",
    "whole_body": "wc",
    "bimanual": "bi",
    "long_horizon": "lh",
}

# Placeholder synthetic instructions (6 per category). The real instructions
# come from the LocoManBench release metadata — TODO(R3): verify on the
# server; do not treat these strings as the benchmark's actual task text.
_SYNTH_INSTRUCTIONS: Dict[str, Tuple[str, ...]] = {
    "lower_body": (
        "Squat down to pick up the cup from the low shelf.",
        "Kneel beside the table and place the block on the floor.",
        "Walk to the doorway, then crouch to inspect the box.",
        "Step over the obstacle and pick up the toy from the ground.",
        "Squat to open the low cabinet and take out the bottle.",
        "Crouch down and put the shoes by the door.",
    ),
    "upper_body": (
        "Reach up and place the bowl on the high shelf.",
        "Stand and wipe the whiteboard with the cloth.",
        "Raise both arms to hang the picture on the wall.",
        "Reach to the top drawer and fetch the tool.",
        "Reach overhead to hand the cup to the person standing nearby.",
        "Push the high cabinet door closed with both hands.",
    ),
    "postural": (
        "Maintain balance while leaning forward to touch the table.",
        "Shift your weight side to side to recover from a push.",
        "Hold a single-leg stance while handing over the pen.",
        "Rotate the torso to look behind, then face front again.",
        "Stay balanced while the base is bumped from the side.",
        "Transition from sitting to standing without using your hands.",
    ),
    "whole_body": (
        "Crawl under the table and stand up on the other side.",
        "Pick and carry the box from the floor to the table.",
        "Duck under the barrier and reach the object behind it.",
        "Lie down, then get up and walk to the chair.",
        "Move from the sofa to the table while carrying the plate.",
        "Squat, grasp the heavy crate, and lift it onto the bench.",
    ),
    "bimanual": (
        "Carry the laundry basket with both hands to the shelf.",
        "Unscrew the bottle cap using both hands.",
        "Fold the towel with both hands and place it on the shelf.",
        "Lift the sofa cushion with both hands and put it back.",
        "Hold the box steady with one hand while taping it with the other.",
        "Hand the book from the left hand to the right hand.",
    ),
    "long_horizon": (
        "Clean the table: wipe the spill, fold the cloth, and return it to the basket.",
        "Prepare snacks: take the plate from the cabinet, put crackers on it, and serve it on the table.",
        "Tidy the living room: pick up the toys, put them in the box, and close the lid.",
        "Laundry routine: collect the clothes, put them in the washer, and add detergent.",
        "Set the table: lay the placemat, place the bowl and chopsticks, and pour water.",
        "Wrap the gift: put the box in the paper, tape it, and place it under the tree.",
    ),
}

_REAL_DECODE_MSG = (
    "Real LeRobot loading is not implemented: the LocoManBench release field "
    "mapping must be verified server-side (proposal Risk R3), and parquet/video "
    "decoding requires the server-side stack (lerobot/pyarrow + video decoder). "
    "Use synthetic=True for local pipeline checks (MOCK — pipeline check only, "
    "not research results)."
)


# --------------------------------------------------------------------------
# Task registry (§8.1 LocoMan-Base enumeration)
# --------------------------------------------------------------------------


@dataclass
class TaskSpec:
    """One LocoMan task definition (proposal §8.1).

    Attributes:
        task_id: Unique task identifier (e.g. ``"lb_01"`` for the synthetic
            registry; real ids come from the release metadata — TODO R3).
        category: One of :data:`CATEGORIES`.
        instruction: Natural-language task instruction.
        n_scenes: Number of fixed initial scenes per task in the harness
            (LocoMan-Base default: 20, §8.1).
    """

    task_id: str
    category: str
    instruction: str
    n_scenes: int = 20


class LocoManTaskRegistry:
    """Enumerates the LocoMan task suite (proposal §8.1; plan P5.1).

    With ``manifest_path=None`` builds a deterministic synthetic registry of
    36 tasks (6 per category; ids ``lb_01..lh_06``) with placeholder
    instructions — MOCK, pipeline check only. With a manifest path, loads a
    JSON manifest of the expected form::

        {"tasks": [{"task_id": str, "category": str,
                    "instruction": str, "n_scenes": int (optional, default 20)},
                   ...]}

    TODO(R3): the actual LocoManBench release task-listing schema is not
    verified; this manifest is our own intermediate format. On the server,
    generate it from the release metadata and validate field names.

    Args:
        manifest_path: Path to a JSON task manifest, or ``None`` for the
            deterministic synthetic 36-task registry.

    Raises:
        FileNotFoundError: If ``manifest_path`` does not exist.
        ValueError: If the manifest is malformed (bad JSON, missing keys,
            unknown category, duplicate task id).
    """

    def __init__(self, manifest_path: Optional[str] = None):
        self.manifest_path = manifest_path
        if manifest_path is None:
            self._tasks: List[TaskSpec] = _synthetic_tasks()
        else:
            self._tasks = _load_manifest(Path(manifest_path))

    def tasks(self) -> List[TaskSpec]:
        """Return the full task list (copy; order is category-major)."""
        return list(self._tasks)

    def harness_tasks(self, n: int = N_HARNESS_TASKS) -> List[TaskSpec]:
        """Deterministic slice of the first ``n`` tasks for the harness.

        LocoMan-Base enumerates 36 tasks × 20 scenes = 720 trials (§8.1);
        this returns the task axis (category-major registry order).

        Args:
            n: Number of tasks to return (default 36).

        Returns:
            List of ``n`` :class:`TaskSpec` (first ``n`` in registry order).

        Raises:
            ValueError: If ``n`` is out of range ``[1, len(tasks)]``.
        """
        n = int(n)
        if n < 1:
            raise ValueError(f"harness_tasks: n must be >= 1, got {n}")
        if n > len(self._tasks):
            raise ValueError(
                f"harness_tasks: n={n} exceeds registry size {len(self._tasks)}"
            )
        return list(self._tasks[:n])

    def __len__(self) -> int:
        return len(self._tasks)


def _synthetic_tasks() -> List[TaskSpec]:
    """Deterministic synthetic 36-task registry (MOCK — placeholders only)."""
    tasks: List[TaskSpec] = []
    for category in CATEGORIES:
        prefix = _CATEGORY_PREFIX[category]
        for j, instruction in enumerate(_SYNTH_INSTRUCTIONS[category], start=1):
            tasks.append(
                TaskSpec(
                    task_id=f"{prefix}_{j:02d}",
                    category=category,
                    instruction=instruction,
                    n_scenes=N_HARNESS_SCENES,
                )
            )
    return tasks


def _load_manifest(path: Path) -> List[TaskSpec]:
    """Load and validate a JSON task manifest (see :class:`LocoManTaskRegistry`).

    Args:
        path: Manifest file path.

    Returns:
        Validated list of :class:`TaskSpec`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: On malformed content.
    """
    if not path.is_file():
        raise FileNotFoundError(f"task manifest not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"task manifest is not valid JSON ({path}): {exc}") from exc
    if not isinstance(payload, dict) or "tasks" not in payload:
        raise ValueError(
            f"task manifest ({path}) must be a JSON object with a 'tasks' list"
        )
    entries = payload["tasks"]
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"task manifest ({path}): 'tasks' must be a non-empty list")
    tasks: List[TaskSpec] = []
    seen = set()
    for j, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"manifest entry {j} is not an object")
        for key in ("task_id", "category", "instruction"):
            if key not in entry:
                raise ValueError(f"manifest entry {j} missing key '{key}'")
        category = entry["category"]
        if category not in CATEGORIES:
            raise ValueError(
                f"manifest entry {j}: unknown category '{category}' "
                f"(expected one of {CATEGORIES})"
            )
        task_id = str(entry["task_id"])
        if task_id in seen:
            raise ValueError(f"manifest entry {j}: duplicate task_id '{task_id}'")
        seen.add(task_id)
        n_scenes = int(entry.get("n_scenes", N_HARNESS_SCENES))
        if n_scenes < 1:
            raise ValueError(f"manifest entry {j}: n_scenes must be >= 1")
        tasks.append(
            TaskSpec(
                task_id=task_id,
                category=category,
                instruction=str(entry["instruction"]),
                n_scenes=n_scenes,
            )
        )
    return tasks


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------


class LocoManDataset:
    """LocoMan teleoperation dataset (proposal §7 Stage C, §8.1; plan P5.1).

    Two modes:

    * ``synthetic=True`` — deterministic MOCK samples for local pipeline
      checks (MOCK — pipeline check only, not research results). Length:
      ``n_tasks × SYNTH_TRAJS_PER_TASK × (SYNTH_TRAJ_LEN − CHUNK_H + 1)``
      sliding windows (648 for the default 36-task registry), capped by
      ``max_samples``. Per-sample RNG is seeded from
      ``(SYNTH_SEED, split, trajectory, window)``, so samples are identical
      across runs and independent of access order.
    * Real mode (``synthetic=False``) — LeRobot-format loader. Validates the
      expected directory layout (module docstring) and raises
      ``NotImplementedError`` on access until the field mapping is verified
      server-side (Risk R3). Expected sample fields either way::

          {"image": (3, H, W) uint8,
           "proprio": {"joints_pos": (29,), "joints_vel": (29,),
                       "base_pose": (6,), "com": (3,)},
           "action": (16, 78) float32  # (16, 66) if locoman_binary_hand
           "language": str, "task_id": str, "scene_id": str,
           "trajectory_id": str, "subgoal_annotations": list | None}

    Args:
        root: Dataset root directory. Required unless ``synthetic=True``.
        registry: :class:`LocoManTaskRegistry` (or duck-typed object with
            ``.tasks()``); ``None`` → default synthetic 36-task registry.
        split: Split name (``"train"``/``"val"``/``"test"``/...); used only
            to seed synthetic generation so splits are disjoint-ish.
        synthetic: Generate deterministic MOCK samples (local checks).
        locoman_binary_hand: LocoMan protocol switch (§4.1, §8.1): hands are
            closed-loop linkages with a binary command → action width 66
            instead of 78.
        max_samples: Cap the number of exposed samples (``None`` → all).
        image_height: Sample image height (default 376 = ``data.image_h``).
        image_width: Sample image width (default 672 = ``data.image_w``).

    Raises:
        ValueError: Invalid arguments, or a real-mode root that is missing /
            not a LeRobot-like directory.
        FileNotFoundError: If a real-mode ``root`` does not exist.
        TypeError: If ``registry`` does not expose ``.tasks()``.
    """

    def __init__(
        self,
        root: Optional[str] = None,
        registry: Optional[Any] = None,
        split: str = "train",
        synthetic: bool = False,
        locoman_binary_hand: bool = False,
        max_samples: Optional[int] = None,
        image_height: int = DEFAULT_IMAGE_H,
        image_width: int = DEFAULT_IMAGE_W,
    ):
        if not isinstance(split, str) or not split:
            raise ValueError(f"split must be a non-empty string, got {split!r}")
        if image_height < 1 or image_width < 1:
            raise ValueError(
                f"image_height/image_width must be >= 1, got "
                f"({image_height}, {image_width})"
            )
        if max_samples is not None:
            max_samples = int(max_samples)
            if max_samples < 1:
                raise ValueError(f"max_samples must be >= 1 or None, got {max_samples}")

        if registry is None:
            registry = LocoManTaskRegistry()
        if not hasattr(registry, "tasks"):
            raise TypeError("registry must expose a .tasks() -> list[TaskSpec] method")
        self.registry = registry
        self._tasks: List[TaskSpec] = list(registry.tasks())
        if not self._tasks:
            raise ValueError("registry returned an empty task list")

        self.split = split
        self.synthetic = bool(synthetic)
        self.locoman_binary_hand = bool(locoman_binary_hand)
        self.max_samples = max_samples
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.mock_label: Optional[str] = MOCK_LABEL if self.synthetic else None

        if self.synthetic:
            # Synthetic index space: trajectory-major, window-minor.
            self._n_windows = SYNTH_TRAJ_LEN - CHUNK_H + 1
            self._n_trajs = len(self._tasks) * SYNTH_TRAJS_PER_TASK
            total = self._n_trajs * self._n_windows
            if max_samples is not None:
                total = min(total, max_samples)
            self._n_samples = total
            self._episodes: List[Path] = []
        else:
            if root is None:
                raise ValueError(
                    "root is required unless synthetic=True "
                    "(synthetic mode generates MOCK smoke data)"
                )
            root_path = Path(root)
            if not root_path.exists():
                raise FileNotFoundError(f"LocoMan dataset root not found: {root_path}")
            if not root_path.is_dir():
                raise ValueError(f"LocoMan dataset root must be a directory: {root_path}")
            meta_dir = root_path / "meta"
            data_dir = root_path / "data"
            video_dir = root_path / "videos"
            if not meta_dir.is_dir() or not (data_dir.is_dir() or video_dir.is_dir()):
                raise ValueError(
                    f"{root_path} does not look like a LeRobot dataset: expected "
                    "'meta/' plus 'data/' (or 'videos/') subdirectories. Expected "
                    "layout: meta/info.json, meta/episodes.jsonl, "
                    "data/chunk-XXX/episode_XXXXXX.parquet, "
                    "videos/chunk-XXX/<camera>/episode_XXXXXX.mp4 "
                    "(TODO Risk R3: verify the actual LocoManBench release "
                    "layout/field names server-side)."
                )
            # TODO(R3): episode discovery + field mapping must be calibrated
            # against the actual LocoManBench release (LeRobot v2.1 field
            # names, observation/action keys, subgoal timestamp availability
            # for Long-Horizon tasks). Do not assume the layout above is exact.
            episodes = sorted(root_path.glob("data/**/episode_*.parquet"))
            if not episodes:
                raise ValueError(
                    f"no episode parquet files found under {data_dir} "
                    "(expected data/chunk-XXX/episode_XXXXXX.parquet)"
                )
            self._episodes = episodes
            self._n_samples = -1  # unknown until metadata decoding (R3)

    # -- mapping helpers ---------------------------------------------------

    @property
    def action_dim(self) -> int:
        """Action width: 78 (64 SONIC + 14 finger) or 66 (binary hand)."""
        return SONIC_DIM + (BINARY_HAND_DIM if self.locoman_binary_hand else FINGER_DIM)

    # -- container protocol --------------------------------------------------

    def __len__(self) -> int:
        if self.synthetic:
            return self._n_samples
        raise NotImplementedError(_REAL_DECODE_MSG)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if not self.synthetic:
            raise NotImplementedError(_REAL_DECODE_MSG)
        n = self._n_samples
        i = int(index)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f"index {index} out of range for {n} samples")
        return self._synthetic_sample(i)

    # -- synthetic generation (MOCK) -----------------------------------------

    def _synthetic_sample(self, index: int) -> Dict[str, Any]:
        """Deterministic MOCK sample for local pipeline checks.

        RNG streams are derived per (trajectory, window) via
        ``np.random.SeedSequence``, so the result depends only on
        ``(SYNTH_SEED, split, index)`` — never on call order or history.

        Args:
            index: Sample index in ``[0, len(self))``.

        Returns:
            Sample dict matching the contract in the class docstring.
        """
        traj_idx, win = divmod(index, self._n_windows)
        task = self._tasks[(traj_idx // SYNTH_TRAJS_PER_TASK) % len(self._tasks)]
        split_crc = zlib.crc32(self.split.encode("utf-8"))

        # Scene id: stable per trajectory (20 fixed scenes per §8.1).
        traj_rng = np.random.default_rng(
            np.random.SeedSequence(entropy=[SYNTH_SEED, split_crc, traj_idx])
        )
        scene_id = f"scene_{int(traj_rng.integers(0, N_HARNESS_SCENES)):02d}"

        rng = np.random.default_rng(
            np.random.SeedSequence(entropy=[SYNTH_SEED, split_crc, traj_idx, win])
        )

        # Image: uniform noise placeholder (MOCK — not naturalistic frames).
        image = rng.integers(
            0, 256, size=(3, self.image_height, self.image_width), dtype=np.uint8
        )

        # Proprioception: modified G1 (29-DoF) + base pose + CoM (§4.1).
        joints_pos = rng.normal(0.0, 0.1, NUM_JOINTS).astype(np.float32)
        joints_vel = rng.normal(0.0, 0.05, NUM_JOINTS).astype(np.float32)
        base_pos = rng.normal(0.0, 0.1, 3)
        base_rpy = rng.normal(0.0, 0.05, 3)
        base_pose = np.concatenate([base_pos, base_rpy]).astype(np.float32)
        com = (np.array([0.0, 0.0, 0.75]) + rng.normal(0.0, 0.03, COM_DIM)).astype(
            np.float32
        )  # standing CoM ≈ 0.75 m (G1)

        # Action chunk: 64 SONIC motion tokens + hand dims (§4.1).
        sonic = rng.normal(0.0, 1.0, (CHUNK_H, SONIC_DIM)).astype(np.float32)
        if self.locoman_binary_hand:
            # LocoMan protocol: binary open/close linkage command (§4.1, §8.1).
            hand = rng.integers(0, 2, (CHUNK_H, BINARY_HAND_DIM)).astype(np.float32)
        else:
            hand = rng.normal(0.0, 0.5, (CHUNK_H, FINGER_DIM)).astype(np.float32)
        action = np.concatenate([sonic, hand], axis=1)

        # Subgoal annotations: only Long-Horizon tasks in synthetic mode.
        # TODO(R3): whether the real release includes Long-Horizon subgoal
        # timestamps is unverified — if it does, Stage S annotation effort is
        # reduced (§7 Stage S); verify on the server.
        if task.category == "long_horizon":
            bounds = np.linspace(0, SYNTH_TRAJ_LEN, 4).astype(int)
            subgoal_annotations: Optional[List[Dict[str, Any]]] = [
                {
                    "subtask_index": j,
                    "text": f"{task.instruction} (synthetic subgoal {j + 1}/3)",
                    "frame_start": int(bounds[j]),
                    "frame_end": int(bounds[j + 1]),
                }
                for j in range(3)
            ]
        else:
            subgoal_annotations = None

        traj_in_task = traj_idx % SYNTH_TRAJS_PER_TASK
        return {
            "image": image,
            "proprio": {
                "joints_pos": joints_pos,
                "joints_vel": joints_vel,
                "base_pose": base_pose,
                "com": com,
            },
            "action": action,
            "language": task.instruction,
            "task_id": task.task_id,
            "scene_id": scene_id,
            "trajectory_id": f"synth_{task.task_id}_t{traj_in_task:02d}",
            "subgoal_annotations": subgoal_annotations,
        }


# --------------------------------------------------------------------------
# Collator
# --------------------------------------------------------------------------


class LocoManCollator:
    """Stacks :class:`LocoManDataset` samples into batched ndarrays.

    Pure numpy (INTERFACES §0.3): torch conversion of the returned arrays is
    the trainer's job. String fields (``language``, ``task_id``,
    ``scene_id``, ``trajectory_id``) stay python lists, and
    ``subgoal_annotations`` passes through as a list (entries may be
    ``None``).

    Raises:
        ValueError: On an empty list, missing/inconsistent keys, or shape
            mismatches between samples.
    """

    _REQUIRED_KEYS = (
        "image",
        "proprio",
        "action",
        "language",
        "task_id",
        "scene_id",
        "trajectory_id",
        "subgoal_annotations",
    )
    _PROPRIO_KEYS = ("joints_pos", "joints_vel", "base_pose", "com")

    def __call__(self, samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Collate a list of sample dicts into batched ndarrays.

        Args:
            samples: List of dicts as returned by ``LocoManDataset.__getitem__``.

        Returns:
            Batch dict: ``image`` (B,3,H,W) uint8; ``proprio`` dict of
            stacked arrays (B,...); ``action`` (B,16,A) float32; string
            fields as lists; ``subgoal_annotations`` as a list.

        Raises:
            ValueError: On empty input, missing keys, or inconsistent shapes.
        """
        samples = list(samples)
        if not samples:
            raise ValueError("LocoManCollator: cannot collate an empty sample list")
        for i, s in enumerate(samples):
            missing = [k for k in self._REQUIRED_KEYS if k not in s]
            if missing:
                raise ValueError(f"LocoManCollator: sample {i} missing keys {missing}")
            if not isinstance(s["proprio"], dict):
                raise ValueError(f"LocoManCollator: sample {i} 'proprio' must be a dict")

        images = [np.asarray(s["image"]) for s in samples]
        self._check_stackable(images, "image", ndim=3)
        image = np.stack(images)

        proprio: Dict[str, np.ndarray] = {}
        for key in self._PROPRIO_KEYS:
            if any(key not in s["proprio"] for s in samples):
                raise ValueError(
                    f"LocoManCollator: proprio '{key}' missing in some samples"
                )
            proprio[key] = np.stack([np.asarray(s["proprio"][key]) for s in samples])
        extra_keys = set().union(*(set(s["proprio"]) for s in samples))
        for key in sorted(extra_keys - set(self._PROPRIO_KEYS)):
            if all(key in s["proprio"] for s in samples):
                proprio[key] = np.stack([np.asarray(s["proprio"][key]) for s in samples])

        actions = [np.asarray(s["action"]) for s in samples]
        self._check_stackable(actions, "action", ndim=2)
        action = np.stack(actions)

        return {
            "image": image,
            "proprio": proprio,
            "action": action,
            "language": [str(s["language"]) for s in samples],
            "task_id": [str(s["task_id"]) for s in samples],
            "scene_id": [str(s["scene_id"]) for s in samples],
            "trajectory_id": [str(s["trajectory_id"]) for s in samples],
            "subgoal_annotations": [s["subgoal_annotations"] for s in samples],
        }

    @staticmethod
    def _check_stackable(shapes_src: Sequence[np.ndarray], name: str, ndim: int) -> None:
        """Validate uniform dimensionality/tail shapes before stacking."""
        shapes = [a.shape for a in shapes_src]
        for shp in shapes:
            if len(shp) != ndim:
                raise ValueError(
                    f"LocoManCollator: '{name}' must be {ndim}-D, got shape {shp}"
                )
        tail = shapes[0][1:]
        for shp in shapes[1:]:
            if shp[1:] != tail:
                raise ValueError(
                    f"LocoManCollator: inconsistent '{name}' tail shapes: {shapes}"
                )