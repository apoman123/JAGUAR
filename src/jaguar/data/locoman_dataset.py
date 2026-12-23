"""LocoMan dataset loader + task registry (proposal §7 Stage C, §8.1; plan P5.1/P10.5).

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

W4 重構（INTERFACES §7.1）：存储/交换层为 HuggingFace ``datasets``
格式（torch-free；datasets/pillow 不拉 torch）。核心原则：

* ``locoman_features()`` — canonical Features：``image`` 用 ``Image()``
  （PIL/PNG 存储），``proprio`` 为 dict-of-Sequences（float32 定长），
  ``action`` 为定长嵌套 ``Sequence(Sequence(float32, 78/66), 16)``，
  字符串栏位 ``Value("string")``，``subgoal_annotations`` 可空标注列。
* ``build_synthetic_locoman(...)`` — 确定性合成 ``datasets.Dataset``
  （SeedSequence；MOCK 标在 dataset info description）。
* ``load_locoman(hub_id="Zhutengjie/LocoMan", config=None, root=None)`` —
  官方 Hub repo 已查证存在（2026-12-22：public、parquet、LeRobot v2.1
  标签；configs ``default``＝MuJoCo、``isaacsim_left``＝Isaac Sim）。
  回传「载入了 LeRobot 原始列并通过栏位映射验证」的 ``datasets.Dataset``；
  映射失败时 raise 并列出实际观察到的栏位——**绝不猜栏位名**
  （Risk R3：精确栏位名待 server 端查证）。
* :class:`LocoManDataset` — 薄 wrapper：持 ``datasets.Dataset``＋config，
  ``__getitem__`` 回传**原有 numpy sample 契约**（INTERFACES §4.11：
  image uint8 (3,H,W)（PIL→np＋CHW transpose）、proprio dict of arrays、
  action (16,78/66) float32、字符串栏位、subgoal_annotations list|None）。
  另附 ``.hf_dataset`` property 与 ``save_to_disk``/``load_from_disk``。

Expected LeRobot directory layout for a local real dataset (documented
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

Pure numpy/stdlib + datasets/pillow only: no torch import at module level
(INTERFACES §0.3/§7.4); torch conversion of collated batches is the
trainer's job.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence as TypingSequence, Tuple

import datasets
import numpy as np
from datasets import Dataset as HFDataset
from datasets import load_dataset

# Canonical action-space constants — 唯一 source：jaguar.constants
# （INTERFACES §7.4；此处 re-export 以维持向后兼容 import）。
from jaguar.constants import (
    ACTION_DIM,
    BINARY_ACTION_DIM,
    BINARY_HAND_DIM,
    CHUNK,
    FINGER_DIM,
    SONIC_DIM,
)

__all__ = [
    "CATEGORIES",
    "TaskSpec",
    "LocoManTaskRegistry",
    "LocoManDataset",
    "LocoManCollator",
    "locoman_features",
    "build_synthetic_locoman",
    "load_locoman",
    "map_lerobot_v21_columns",
    "LocoManMappingError",
    "LOCOMAN_HUB_ID",
    # 常數 re-export（向後兼容）
    "SONIC_DIM",
    "FINGER_DIM",
    "BINARY_HAND_DIM",
    "ACTION_DIM",
    "BINARY_ACTION_DIM",
    "CHUNK_H",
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

CHUNK_H = CHUNK  # 别名：action chunk（1.6 s @ ~10 token/s，§4.1）；source = jaguar.constants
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

# Official HF Hub repo（2026-12-22 查证：public、parquet、LeRobot v2.1 tags；
# configs：``default``＝MuJoCo 4,549 eps / ``isaacsim_left``＝Isaac Sim 500 eps）。
LOCOMAN_HUB_ID = "Zhutengjie/LocoMan"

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
# Canonical HF datasets Features（INTERFACES §7.1）
# --------------------------------------------------------------------------

# Wrapper 契约的 canonical 栏位（locoman_features 的 keys）。
_CANONICAL_COLUMNS = (
    "image",
    "proprio",
    "action",
    "language",
    "task_id",
    "scene_id",
    "trajectory_id",
    "subgoal_annotations",
)


def locoman_features(locoman_binary_hand: bool = False) -> datasets.Features:
    """Canonical LocoMan Features（INTERFACES §7.1；proposal §7 Stage C）.

    存储层设计（datasets 5.2.0 实测，2026-12-24）：

    * ``image``：``datasets.Image()`` — PIL/PNG 存储；wrapper ``__getitem__``
      解码回 numpy uint8 并 transpose 成 CHW (3,H,W)。
    * ``proprio``：dict-of-Sequences，各键定长 float32
      （joints_pos 29 / joints_vel 29 / base_pose 6 / com 3，§4.1）。
    * ``action``：定长嵌套 ``Sequence(Sequence(Value("float32"), width), 16)``，
      width＝78（一般）或 66（LocoMan binary-hand，§4.1）。
    * ``language``/``task_id``/``scene_id``/``trajectory_id``：``Value("string")``。
    * ``subgoal_annotations``：可空标注列（list of struct | None）。注意
      datasets 5.2.0 的 ``Sequence(dict)`` 编码路径会失败（encode_nested_example
      对 dict feature 要求 object），故用 ``datasets.List(dict)``（实测可行）。

    Args:
        locoman_binary_hand: LocoMan 协议开关（§4.1）：手部二值命令 →
            action 宽度 66（否则 78）。

    Returns:
        :class:`datasets.Features` 物件（``locoman_features()`` 的规范 schema）。
    """
    action_width = BINARY_ACTION_DIM if locoman_binary_hand else ACTION_DIM
    return datasets.Features(
        {
            "image": datasets.Image(),
            "proprio": {
                "joints_pos": datasets.Sequence(datasets.Value("float32"), length=NUM_JOINTS),
                "joints_vel": datasets.Sequence(datasets.Value("float32"), length=NUM_JOINTS),
                "base_pose": datasets.Sequence(datasets.Value("float32"), length=BASE_POSE_DIM),
                "com": datasets.Sequence(datasets.Value("float32"), length=COM_DIM),
            },
            "action": datasets.Sequence(
                datasets.Sequence(datasets.Value("float32"), length=action_width),
                length=CHUNK_H,
            ),
            "language": datasets.Value("string"),
            "task_id": datasets.Value("string"),
            "scene_id": datasets.Value("string"),
            "trajectory_id": datasets.Value("string"),
            "subgoal_annotations": datasets.List(
                {
                    "subtask_index": datasets.Value("int64"),
                    "text": datasets.Value("string"),
                    "frame_start": datasets.Value("int64"),
                    "frame_end": datasets.Value("int64"),
                }
            ),
        }
    )


# --------------------------------------------------------------------------
# Synthetic dataset builder（MOCK；确定性）
# --------------------------------------------------------------------------


def _synthetic_row(
    index: int,
    n_windows: int,
    tasks: List[TaskSpec],
    split: str,
    image_height: int,
    image_width: int,
    binary_hand: bool,
    seed: int = SYNTH_SEED,
) -> Dict[str, Any]:
    """Generate one deterministic MOCK row in canonical (HF) form.

    RNG 流与旧版 numpy sample 生成一致（SeedSequence 派生自
    ``(seed, split_crc, traj_idx, win)``），因此 image/proprio/action 的
    数值与重构前逐位相同——保证合成資料的跨版本可重現性。

    Args:
        index: 样本索引（trajectory-major, window-minor）。
        n_windows: 每轨迹的 sliding-window 数（SYNTH_TRAJ_LEN - CHUNK_H + 1）。
        tasks: registry 任务列表。
        split: split 名（参与 seed 派生，令各 split 不相混）。
        image_height: 合成影像高 H。
        image_width: 合成影像宽 W。
        binary_hand: binary-hand 模式（hand 维度 2，§4.1）。
        seed: 基础 seed（默认 SYNTH_SEED）。

    Returns:
        Canonical row dict（image 为 PIL Image；数值为 python list/标量）。
    """
    traj_idx, win = divmod(index, n_windows)
    task = tasks[(traj_idx // SYNTH_TRAJS_PER_TASK) % len(tasks)]
    split_crc = zlib.crc32(split.encode("utf-8"))

    # Scene id: stable per trajectory (20 fixed scenes per §8.1).
    traj_rng = np.random.default_rng(
        np.random.SeedSequence(entropy=[seed, split_crc, traj_idx])
    )
    scene_id = f"scene_{int(traj_rng.integers(0, N_HARNESS_SCENES)):02d}"

    rng = np.random.default_rng(
        np.random.SeedSequence(entropy=[seed, split_crc, traj_idx, win])
    )

    # Image: uniform noise placeholder (MOCK — not naturalistic frames).
    image_chw = rng.integers(
        0, 256, size=(3, image_height, image_width), dtype=np.uint8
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
    if binary_hand:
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
        # HF Image() 存储用 HWC PIL；wrapper 解码后 transpose 回 CHW。
        "image": _chw_to_pil(image_chw),
        "proprio": {
            "joints_pos": joints_pos.tolist(),
            "joints_vel": joints_vel.tolist(),
            "base_pose": base_pose.tolist(),
            "com": com.tolist(),
        },
        "action": action.tolist(),
        "language": task.instruction,
        "task_id": task.task_id,
        "scene_id": scene_id,
        "trajectory_id": f"synth_{task.task_id}_t{traj_in_task:02d}",
        "subgoal_annotations": subgoal_annotations,
    }


def _chw_to_pil(arr_chw: np.ndarray) -> Any:
    """CHW uint8 → PIL RGB image（HF ``Image()`` 存储用）。

    Args:
        arr_chw: ``(3, H, W)`` uint8 ndarray。

    Returns:
        ``PIL.Image.Image``（mode="RGB"）。
    """
    from PIL import Image as PILImage

    return PILImage.fromarray(np.transpose(arr_chw, (1, 2, 0)), mode="RGB")


def build_synthetic_locoman(
    registry: Optional[Any] = None,
    split: str = "train",
    seed: int = SYNTH_SEED,
    locoman_binary_hand: bool = False,
    image_height: int = DEFAULT_IMAGE_H,
    image_width: int = DEFAULT_IMAGE_W,
    max_samples: Optional[int] = None,
) -> HFDataset:
    """Deterministic synthetic LocoMan ``datasets.Dataset``（MOCK）.

    与重构前 :class:`LocoManDataset` synthetic 模式同一 index space 与同一
    RNG 派生规则（:func:`_synthetic_row`），故逐样本数值不变：

    * 长度＝``n_tasks × SYNTH_TRAJS_PER_TASK × (SYNTH_TRAJ_LEN − CHUNK_H + 1)``
      sliding windows（默认 36-task registry → 648），以 ``max_samples`` 截断。
    * MOCK 标注写在 ``dataset.info.description``（INTERFACES §7.4）。

    注意：预先生成全部列（materialize）——默认 376×672 尺寸 × 648 样本
    约数百 MB 内存/磁盘 cache；本機測試請用小尺寸影像或 ``max_samples``。

    Args:
        registry: :class:`LocoManTaskRegistry`（或 duck-typed ``.tasks()``）；
            ``None`` → 默认合成 36-task registry。
        split: split 名（参与 seed 派生）。
        seed: 基础 seed（SeedSequence entropy 之一）。
        locoman_binary_hand: binary-hand 模式 → action 宽度 66（§4.1）。
        image_height: 合成影像高（默认 376 = ``data.image_h``）。
        image_width: 合成影像宽（默认 672 = ``data.image_w``）。
        max_samples: 样本上限（``None`` → 全部）。

    Returns:
        :class:`datasets.Dataset`，features＝:func:`locoman_features`，
        ``info.description``＝MOCK_LABEL。

    Raises:
        TypeError: 若 ``registry`` 未暴露 ``.tasks()``。
        ValueError: registry 空任务列表或参数非法。
    """
    if registry is None:
        registry = LocoManTaskRegistry()
    if not hasattr(registry, "tasks"):
        raise TypeError("registry must expose a .tasks() -> list[TaskSpec] method")
    tasks: List[TaskSpec] = list(registry.tasks())
    if not tasks:
        raise ValueError("registry returned an empty task list")
    if image_height < 1 or image_width < 1:
        raise ValueError(
            f"image_height/image_width must be >= 1, got ({image_height}, {image_width})"
        )
    if max_samples is not None:
        max_samples = int(max_samples)
        if max_samples < 1:
            raise ValueError(f"max_samples must be >= 1 or None, got {max_samples}")

    n_windows = SYNTH_TRAJ_LEN - CHUNK_H + 1
    n_trajs = len(tasks) * SYNTH_TRAJS_PER_TASK
    total = n_trajs * n_windows
    if max_samples is not None:
        total = min(total, max_samples)

    rows = [
        _synthetic_row(
            i, n_windows, tasks, split, image_height, image_width,
            locoman_binary_hand, seed=seed,
        )
        for i in range(total)
    ]
    ds = HFDataset.from_list(rows, features=locoman_features(locoman_binary_hand))
    # MOCK 標注（INTERFACES §7.4：synthetic 产出必须标记）。
    ds.info.description = MOCK_LABEL
    ds.info.builder_name = "jaguar.data.locoman_dataset.build_synthetic_locoman"
    return ds


# --------------------------------------------------------------------------
# Hub loader + LeRobot v2.1 column mapping（INTERFACES §7.1；Risk R3）
# --------------------------------------------------------------------------


class LocoManMappingError(ValueError):
    """LeRobot v2.1 → canonical 栏位映射失败（Risk R3）。

    错误訊息必列出「期望栏位（候选名）」与「实际观察到的栏位」——
    映射失败时绝不猜栏位名（INTERFACES §7.1）。
    """


# LeRobot v2.1 候選栏位名（best-effort；**Risk R3：待 server 端查证**）。
# 每个 canonical 栏位给出一组候选名；运行时以实际观察栏位对账，
# 对不上就 raise（列出观察栏位），不做模糊匹配、不猜。
_LEROBOT_V21_CANDIDATE_COLUMNS: Dict[str, Tuple[str, ...]] = {
    "action": ("action", "actions"),
    "observation_state": ("observation.state", "state"),
    "timestamp": ("timestamp", "observation.timestamp"),
    "episode_index": ("episode_index", "episode_id"),
    "task": ("task_index", "task"),
}


def map_lerobot_v21_columns(columns: TypingSequence[str]) -> Dict[str, str]:
    """Validate observed LeRobot v2.1 columns against candidate names.

    Risk R3：LocoManBench release 的精确栏位名未经 server 查证；本函数
    只接受上表候选名，任何缺失都会 raise :class:`LocoManMappingError`
    并列出实际观察到的栏位（绝不猜栏位名，INTERFACES §7.1）。

    Args:
        columns: 观察到的栏位名（如 ``dataset.column_names``）。

    Returns:
        Mapping ``canonical_name -> observed_column_name``（仅含成功对账
        的栏位；全部候选都对上时为完整映射）。

    Raises:
        LocoManMappingError: 任一 canonical 栏位找不到候选名——
            訊息含期望候选与实际观察栏位清单。
    """
    observed = [str(c) for c in columns]
    mapping: Dict[str, str] = {}
    missing: List[str] = []
    for canonical, candidates in _LEROBOT_V21_CANDIDATE_COLUMNS.items():
        for cand in candidates:
            if cand in observed:
                mapping[canonical] = cand
                break
        else:
            missing.append(f"{canonical} (candidates: {list(candidates)})")
    if missing:
        raise LocoManMappingError(
            "LeRobot v2.1 → canonical column mapping failed for the LocoMan "
            "release (Risk R3: exact release column names are unverified "
            "server-side; never guess). Missing: " + "; ".join(missing)
            + f" | Observed columns: {observed}"
        )
    return mapping


def load_locoman(
    hub_id: str = LOCOMAN_HUB_ID,
    config: Optional[str] = None,
    root: Optional[str] = None,
    split: str = "train",
) -> HFDataset:
    """Load the LocoMan release as a raw ``datasets.Dataset``（skeleton）.

    官方 Hub repo：``Zhutengjie/LocoMan``（2026-12-22 查证：public、
    parquet、LeRobot v2.1 标签、10M–100M rows；configs ``default``＝
    MuJoCo 4,549 eps / ``isaacsim_left``＝Isaac Sim 500 eps）。

    行为（INTERFACES §7.1 skeleton）：

    1. ``root`` 给了本地目录 → 收集 ``**/*.parquet`` 以 parquet builder 载入；
       否则从 Hub ``load_dataset(hub_id, config, split)`` 载入。
    2. 以 :func:`map_lerobot_v21_columns` 对账栏位；失败 raise
       :class:`LocoManMappingError`（列出观察栏位）。
    3. 回传**原始 LeRobot 列**的 ``datasets.Dataset``。canonical 化
       （影像由 videos 解码、action chunk 切窗、proprio 拆分）依赖
       Risk R3 查证后的映射与 server 端解码栈——TODO(R3)，不在本机猜。

    Args:
        hub_id: HF Hub repo id（默认 ``Zhutengjie/LocoMan``）。
        config: Hub dataset config 名（如 ``"default"``/``"isaacsim_left"``；
            本地 ``root`` 模式忽略）。
        root: 本地 LeRobot-parquet 目录（优先于 Hub）。
        split: Hub split 名（本地 parquet 模式固定 ``"train"``）。

    Returns:
        载入了 LeRobot 原始列、且栏位映射验证通过的 ``datasets.Dataset``。

    Raises:
        FileNotFoundError: ``root`` 不存在或找不到 parquet 档案。
        RuntimeError: Hub 载入失败（网路/权限；訊息含 Risk R3 提示）。
        LocoManMappingError: 栏位映射失败（列出观察栏位）。
    """
    if root is not None:
        root_path = Path(root)
        if not root_path.exists():
            raise FileNotFoundError(f"LocoMan root not found: {root_path}")
        files = sorted(str(p) for p in root_path.rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(
                f"no parquet files found under {root_path} (expected LeRobot "
                "episode parquets, e.g. data/chunk-XXX/episode_XXXXXX.parquet)"
            )
        try:
            ds = load_dataset("parquet", data_files=files, split="train")
        except Exception as exc:  # noqa: BLE001 — surface as informative error
            raise RuntimeError(f"failed to load local parquet files: {exc}") from exc
    else:
        try:
            ds = load_dataset(hub_id, name=config, split=split)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"failed to load '{hub_id}' from the HF Hub (config={config!r}, "
                f"split={split!r}): {exc}. Risk R3 note: verify network access "
                "and the repo/config names server-side; exact column names "
                "remain unverified (never guess)."
            ) from exc

    # 栏位对账（Risk R3）：失败 raise 并列出观察栏位。
    map_lerobot_v21_columns(ds.column_names)
    return ds


# --------------------------------------------------------------------------
# Dataset wrapper（numpy sample 契约不变；INTERFACES §4.11/§7.1）
# --------------------------------------------------------------------------


class LocoManDataset:
    """LocoMan teleoperation dataset (proposal §7 Stage C, §8.1; plan P5.1/P10.5).

    W4 重構後＝HF ``datasets.Dataset`` 的薄 wrapper：存储层是 canonical
    Features（:func:`locoman_features`），但 ``__getitem__`` 回传**原有
    numpy sample 契约**（INTERFACES §4.11 保留）::

        {"image": (3, H, W) uint8,          # PIL 解码 → np → CHW transpose
         "proprio": {"joints_pos": (29,), "joints_vel": (29,),
                     "base_pose": (6,), "com": (3,)},   # float32 arrays
         "action": (16, 78) float32,        # (16, 66) if locoman_binary_hand
         "language": str, "task_id": str, "scene_id": str,
         "trajectory_id": str, "subgoal_annotations": list | None}

    Two modes:

    * ``synthetic=True`` — deterministic MOCK rows via
      :func:`build_synthetic_locoman`（MOCK — pipeline check only, not
      research results；MOCK 标注同时写在 wrapper ``mock_label`` 属性与
      ``hf_dataset.info.description``）。长度：
      ``n_tasks × SYNTH_TRAJS_PER_TASK × (SYNTH_TRAJ_LEN − CHUNK_H + 1)``
      sliding windows（648 for the default 36-task registry），capped by
      ``max_samples``。Per-sample RNG is seeded from
      ``(SYNTH_SEED, split, trajectory, window)``, so samples are identical
      across runs and independent of access order.
    * Real mode (``synthetic=False``) — LeRobot-format loader. Validates the
      expected directory layout (module docstring) and raises
      ``NotImplementedError`` on access until the field mapping is verified
      server-side (Risk R3). Hub loading is available via
      :func:`load_locoman`（skeleton；栏位映射失败会列出观察栏位）。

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
            # HF datasets 存储层（确定性 MOCK；MOCK 标在 info.description）。
            self._hf = build_synthetic_locoman(
                registry=registry,
                split=split,
                seed=SYNTH_SEED,
                locoman_binary_hand=self.locoman_binary_hand,
                image_height=self.image_height,
                image_width=self.image_width,
                max_samples=max_samples,
            )
            self._n_samples = len(self._hf)
            self._episodes: List[Path] = []
        else:
            self._hf = None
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

    # -- HF datasets 存储层 ---------------------------------------------------

    @property
    def hf_dataset(self) -> HFDataset:
        """The underlying canonical ``datasets.Dataset`` (INTERFACES §7.1).

        Raises:
            RuntimeError: 若为 real mode（解码栈 server-side，Risk R3）。
        """
        if self._hf is None:
            raise RuntimeError(
                ".hf_dataset is not available in real mode (the LeRobot decode/"
                "mapping stack is server-side, Risk R3); use load_locoman() or "
                "synthetic=True."
            )
        return self._hf

    def save_to_disk(self, path: str) -> None:
        """Persist the underlying HF dataset via ``Dataset.save_to_disk``.

        Args:
            path: 目标目录。

        Raises:
            RuntimeError: real mode（无 HF dataset）。
        """
        self.hf_dataset.save_to_disk(str(path))

    @classmethod
    def load_from_disk(
        cls,
        path: str,
        registry: Optional[Any] = None,
        split: str = "train",
        locoman_binary_hand: bool = False,
        max_samples: Optional[int] = None,
    ) -> "LocoManDataset":
        """Rebuild a wrapper around a previously saved HF dataset.

        Args:
            path: ``save_to_disk`` 产出的目录。
            registry: registry（``None`` → 默认合成 registry；仅用于契约栏位）。
            split: split 名（记录用）。
            locoman_binary_hand: action 宽度开关（须与存储一致，§4.1）。
            max_samples: 样本上限（``None`` → 全部）。

        Returns:
            重建的 :class:`LocoManDataset` wrapper（synthetic 旗标由存储的
            ``info.description`` 是否含 MOCK 标注推断）。

        Raises:
            ValueError: 存储的栏位与 canonical schema 不符。
            FileNotFoundError: 目录不存在。
        """
        path_obj = Path(path)
        if not path_obj.exists():
            raise FileNotFoundError(f"dataset path not found: {path_obj}")
        hf = HFDataset.load_from_disk(str(path_obj))
        missing = [k for k in _CANONICAL_COLUMNS if k not in hf.column_names]
        if missing:
            raise ValueError(
                f"saved dataset at {path} is missing canonical LocoMan columns "
                f"{missing} (observed: {hf.column_names})"
            )
        obj = cls.__new__(cls)
        obj.registry = registry if registry is not None else LocoManTaskRegistry()
        if not hasattr(obj.registry, "tasks"):
            raise TypeError("registry must expose a .tasks() -> list[TaskSpec] method")
        obj._tasks = list(obj.registry.tasks())
        obj.split = split
        desc = hf.info.description or ""
        obj.mock_label = desc if "MOCK" in desc else None
        obj.synthetic = obj.mock_label is not None
        obj.locoman_binary_hand = bool(locoman_binary_hand)
        obj.max_samples = int(max_samples) if max_samples is not None else None
        obj.image_height = DEFAULT_IMAGE_H
        obj.image_width = DEFAULT_IMAGE_W
        obj._hf = hf
        obj._episodes = []
        n = hf.num_rows
        if obj.max_samples is not None:
            n = min(n, obj.max_samples)
        obj._n_samples = n
        return obj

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
        return _hf_row_to_sample(self._hf[i])

    # -- synthetic generation (MOCK) -----------------------------------------
    # 生成逻辑已移至 build_synthetic_locoman/_synthetic_row（HF 存储层）；
    # wrapper 只做 row → numpy 契约转换（_hf_row_to_sample）。


def _hf_row_to_sample(row: Dict[str, Any]) -> Dict[str, Any]:
    """Convert one canonical HF row to the legacy numpy sample contract.

    契约转换（INTERFACES §4.11 保留）：

    * ``image``：PIL（HWC）→ ``np.asarray`` uint8 → transpose (2,0,1) →
      CHW ``(3, H, W)``。
    * ``proprio``：dict-of-Sequences → 各键 float32 ndarray。
    * ``action``：嵌套 list → ``(16, 78/66)`` float32 ndarray。
    * 字符串栏位原样（python str）。
    * ``subgoal_annotations``：list[dict] | None 原样。

    Args:
        row: ``datasets.Dataset`` 的一列 row（decode=True 形态）。

    Returns:
        旧版 numpy sample dict（训练/harness 消费者契约不变）。
    """
    img = row["image"]
    if getattr(img, "mode", None) != "RGB":
        img = img.convert("RGB")  # 防御：存储为 grayscale/palette 时先转 RGB
    image = np.transpose(np.asarray(img, dtype=np.uint8), (2, 0, 1))
    proprio = {
        key: np.asarray(value, dtype=np.float32)
        for key, value in row["proprio"].items()
    }
    action = np.asarray(row["action"], dtype=np.float32)
    return {
        "image": image,
        "proprio": proprio,
        "action": action,
        "language": str(row["language"]),
        "task_id": str(row["task_id"]),
        "scene_id": str(row["scene_id"]),
        "trajectory_id": str(row["trajectory_id"]),
        "subgoal_annotations": row["subgoal_annotations"],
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

    def __call__(self, samples: TypingSequence[Dict[str, Any]]) -> Dict[str, Any]:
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
    def _check_stackable(shapes_src: TypingSequence[np.ndarray], name: str, ndim: int) -> None:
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