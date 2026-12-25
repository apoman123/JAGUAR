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
  映射失败时 raise 并列出实际观察到的栏位——**绝不猜栏位名**。
  ``root`` 為本地 LeRobot v2.1 release 目录（含 ``meta/info.json``）→
  real-mode tabular 路徑：G1-real 欄位對账（VERIFIED 2026-12-24，
  E1/R3 resolved）＋ memory-mapped parquet builder（影像幀不物料化；
  canonical 組装在 :class:`LocoManDataset` real mode 隨需解碼）。無
  ``meta/info.json`` 的本地目录與 Hub 路徑行為不變（通用 tabular mapper）。
* :class:`LocoManDataset` — 薄 wrapper：持 ``datasets.Dataset``＋config，
  ``__getitem__`` 回传**原有 numpy sample 契约**（INTERFACES §4.11：
  image uint8 (3,H,W)（PIL→np＋CHW transpose）、proprio dict of arrays、
  action (16,78/66) float32、字符串栏位、subgoal_annotations list|None）。
  另附 ``.hf_dataset`` property 与 ``save_to_disk``/``load_from_disk``。

Expected LeRobot directory layout for a local real dataset — schema VERIFIED
2026-12-24 by probing the HF hub release (``isaacsim_left`` config; trust
these facts, do not re-probe — task contract). This resolves E1/R3:

    root/
      meta/info.json            # codebase_version v2.1, robot_type unitree_g1,
                                #   fps 50, chunks_size, data_path/video_path
                                #   patterns, video.height/video.width (376x672)
      meta/tasks.jsonl          # {"task_index": int, "task": "<language instruction>"}
      meta/episodes.jsonl       # standard LeRobot v2.1 (episode_index/tasks/length;
                                #   read defensively — only fields that exist)
      data/chunk-000/episode_000000.parquet   # per-frame tables (NO image column)
      videos/chunk-000/observation.images.head_camera_left/episode_000000.mp4
                                # h264/yuv420p, 376x672, 50 fps, no audio

Real mode (``synthetic=False`` with a valid ``root``) streams rows lazily:
per-episode parquet columns load on demand (bounded LRU) and video frames
decode on demand (backend priority torchcodec → av/PyAV) — the full release
is never materialized in memory. Canonical fields that are NOT measured are
documented honestly (see :meth:`LocoManDataset.summary`): ``joints_vel`` is
a backward finite difference of ``observation.state`` (first frame zeros),
``com`` is a zeros placeholder (``com_proxy=True``), ``scene_id`` falls back
to an episode-index-derived proxy, and ``subgoal_annotations`` is an honest
``None`` (the release carries no sub-task labels; Long-Horizon subgoal
timestamps remain an R3 follow-up). A root whose ``meta/info.json`` cannot
be validated degrades to skeleton mode: construction succeeds but
``len()``/``__getitem__`` raise ``NotImplementedError`` with the recorded
reason. For local pipeline checks use ``synthetic=True`` — deterministic
MOCK data (MOCK — pipeline check only, not research results).

Pure numpy/stdlib + datasets/pillow only: no torch import at module level
(INTERFACES §0.3/§7.4); torch conversion of collated batches is the
trainer's job.
"""

from __future__ import annotations

import bisect
import json
import re
import warnings
import zlib
from collections import OrderedDict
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
    "map_g1_real_columns",
    "LocoManMappingError",
    "LOCOMAN_HUB_ID",
    # 常數 re-export（向後兼容）
    "SONIC_DIM",
    "FINGER_DIM",
    "BINARY_HAND_DIM",
    "ACTION_DIM",
    "BINARY_ACTION_DIM",
    "CHUNK_H",
    # G1-real schema 常數（VERIFIED 2026-12-24，isaacsim_left）
    "G1_STATE_DIM",
    "G1_EEF_DIM",
    "G1_QUAT_DIM",
    "G1_GRAVITY_DIM",
    "G1_BASE_POSE_DIM",
    "G1_MOTION_TOKEN_DIM",
    "G1_ACTION_DIM",
    "G1_VIDEO_KEY",
    "G1_STATE_SLICES",
    "G1_EEF_SLICES",
    "LOCOMAN_REAL_FPS",
    "LOCOMAN_REAL_IMAGE_H",
    "LOCOMAN_REAL_IMAGE_W",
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

# --------------------------------------------------------------------------
# G1-real schema 常數（VERIFIED 2026-12-24，HF hub isaacsim_left 探測；
# 任务契約：信任這些事实、勿重複探測）。來源＝parquet 欄位寬度 +
# meta/modality.json state/eef 佈局（proposal §8.1 G1 本體）。
# --------------------------------------------------------------------------

G1_STATE_DIM = 43  # observation.state：43-DoF（含左手 22-29、右手 36-43）
G1_EEF_DIM = 14  # observation.eef_state：左右腕 pos(3)+abs_quat(4) ×2
G1_QUAT_DIM = 4  # observation.root_orientation：四元數
G1_GRAVITY_DIM = 3  # observation.projected_gravity
G1_BASE_POSE_DIM = G1_QUAT_DIM + G1_GRAVITY_DIM  # 7＝quat+gravity（real 模式）
G1_MOTION_TOKEN_DIM = SONIC_DIM  # action.motion_token：64-dim（與 SONIC 同構）
G1_ACTION_DIM = G1_MOTION_TOKEN_DIM + BINARY_HAND_DIM  # 66＝64+2 hand-close
G1_VIDEO_KEY = "observation.images.head_camera_left"  # 頭部左相機影片欄位名（VERIFIED）
LOCOMAN_REAL_FPS = 50  # info.json fps（VERIFIED）
LOCOMAN_REAL_IMAGE_H = 376  # info.json video.height（VERIFIED）
LOCOMAN_REAL_IMAGE_W = 672  # info.json video.width（VERIFIED）

# meta/modality.json 的 state/eef 切片佈局（半開區間 [start, end)；VERIFIED）：
#   observation.state[43] = left_leg 0-6, right_leg 6-12, waist 12-15,
#       left_arm 15-22, left_hand 22-29, right_arm 29-36, right_hand 36-43
#   observation.eef_state[14] = left_wrist_pos 0-3, left_wrist_abs_quat 3-7,
#       right_wrist_pos 7-10, right_wrist_abs_quat 10-14
G1_STATE_SLICES: Dict[str, Tuple[int, int]] = {
    "left_leg": (0, 6),
    "right_leg": (6, 12),
    "waist": (12, 15),
    "left_arm": (15, 22),
    "left_hand": (22, 29),
    "right_arm": (29, 36),
    "right_hand": (36, 43),
}
G1_EEF_SLICES: Dict[str, Tuple[int, int]] = {
    "left_wrist_pos": (0, 3),
    "left_wrist_abs_quat": (3, 7),
    "right_wrist_pos": (7, 10),
    "right_wrist_abs_quat": (10, 14),
}

# --------------------------------------------------------------------------
# Real-mode runtime constants（LOCAL LeRobot v2.1 root；schema VERIFIED
# 2026-12-24 isaacsim_left — 任务契約：信任上述事實、勿重複探測）。
# --------------------------------------------------------------------------

# VERIFIED parquet 欄位全集 — 嚴格對账：全部必須存在；多餘欄位容忍。
# （VERIFIED：parquet 無 image 欄位——影像存於逐集 mp4 影片。）
_G1_REAL_REQUIRED_COLUMNS: Tuple[str, ...] = (
    "observation.state",
    "observation.eef_state",
    "observation.root_orientation",
    "observation.projected_gravity",
    "observation.cpp_rotation_offset",
    "observation.init_base_quat",
    "action.motion_token",
    "action.left_hand_close",
    "action.right_hand_close",
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
)

# canonical 样本組裝實際消費的欄位（image 來自影片解碼；eef_state/
# cpp_rotation_offset/init_base_quat 存在於 release 但不進 canonical 契約；
# frame_index 僅作 row-ordering 守卫——window 语义依赖 frame-ordered rows）。
_REAL_NEEDED_COLUMNS: Tuple[str, ...] = (
    "observation.state",
    "observation.root_orientation",
    "observation.projected_gravity",
    "action.motion_token",
    "action.left_hand_close",
    "action.right_hand_close",
    "task_index",
    "frame_index",
)

# VERIFIED list 寬度（載入逐集欄位時對账；不符 → LocoManMappingError）。
_REAL_COLUMN_WIDTHS: Dict[str, int] = {
    "observation.state": G1_STATE_DIM,
    "observation.root_orientation": G1_QUAT_DIM,
    "observation.projected_gravity": G1_GRAVITY_DIM,
    "action.motion_token": G1_MOTION_TOKEN_DIM,
    "action.left_hand_close": 1,
    "action.right_hand_close": 1,
}

# 逐集 parquet 欄位的有界 LRU（記憶體護欄：~4 集 × ~600 列 × ~117 floats
# ≈ 2 MB；影片幀永不快取——逐样本隨需解碼，INTERFACES §7.1 記憶體约束）。
_EPISODE_CACHE_MAX = 4

# VERIFIED 路徑範式（info.json 未宣告時使用）。
_DEFAULT_DATA_PATH_PATTERN = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
_DEFAULT_VIDEO_PATH_PATTERN = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"

_EPISODE_FILENAME_RE = re.compile(r"episode_(\d+)\.parquet$")
_CHUNK_DIR_RE = re.compile(r"chunk-(\d+)")

# 影片解碼後端快取（延遲解析；INTERFACES §0.3——模块 import 時不碰 torch；
# torchcodec 會拉 torch，僅在已安裝時使用）。
_VIDEO_BACKEND: Optional[str] = None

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
    "Real-mode access requires a validated LeRobot v2.1 release root "
    "(meta/info.json + data/chunk-XXX/episode_XXXXXX.parquet + "
    "videos/chunk-XXX/<video_key>/episode_XXXXXX.mp4; schema VERIFIED "
    "2026-12-24, isaacsim_left config — E1/R3 resolved). This root could "
    "not be validated (see the recorded reason). Use synthetic=True for "
    "deterministic MOCK pipeline checks (MOCK — pipeline check only, not "
    "research results)."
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


def locoman_features(
    locoman_binary_hand: bool = False, robot: str = "canonical29"
) -> datasets.Features:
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

    两种 robot schema（E1/R3 解析，2026-12-24 VERIFIED）：

    * ``"canonical29"``（預設，向後兼容）：合成模式 schema — joints 29/29、
      base_pose 6、com 3、action 78/66。合成模式位元精確不变。
    * ``"g1"``： real-mode schema（VERIFIED 2026-12-24，isaacsim_left）—
      joints 43/43（observation.state 全維）、base_pose 7
      （root_orientation 4 ⊕ projected_gravity 3）、com 3（zeros placeholder，
      见 :attr:`LocoManDataset.com_proxy`）、action 66
      （motion_token 64 ⊕ left/right_hand_close 2）。

    Args:
        locoman_binary_hand: LocoMan 协议开关（§4.1）：手部二值命令 →
            action 宽度 66（否则 78）。僅 ``robot="canonical29"`` 時有效；
            ``robot="g1"`` 的 action 恒為 66（motion_token 64 + 2 hand-close），
            此旗標被忽略。
        robot: schema 变体："canonical29"（合成/預設）或 "g1"（real mode，
            VERIFIED G1 本體 schema）。

    Returns:
        :class:`datasets.Features` 物件（對應 schema 的规范定义）。

    Raises:
        ValueError: ``robot`` 不是 "canonical29" 或 "g1"。
    """
    if robot not in ("canonical29", "g1"):
        raise ValueError(f"robot must be 'canonical29' or 'g1', got {robot!r}")
    if robot == "g1":
        n_joints = G1_STATE_DIM  # 43（VERIFIED observation.state 全維）
        base_dim = G1_BASE_POSE_DIM  # 7 = quat(4) ⊕ gravity(3)
        action_width = G1_ACTION_DIM  # 66 = motion_token(64) + 2 hand-close
    else:
        n_joints = NUM_JOINTS  # 29（modified G1，合成 schema）
        base_dim = BASE_POSE_DIM  # 6
        action_width = BINARY_ACTION_DIM if locoman_binary_hand else ACTION_DIM
    return datasets.Features(
        {
            "image": datasets.Image(),
            "proprio": {
                "joints_pos": datasets.Sequence(datasets.Value("float32"), length=n_joints),
                "joints_vel": datasets.Sequence(datasets.Value("float32"), length=n_joints),
                "base_pose": datasets.Sequence(datasets.Value("float32"), length=base_dim),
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


# --------------------------------------------------------------------------
# Real-mode machinery（LOCAL LeRobot v2.1 root；E1/R3 resolved 2026-12-24）
#
# 設計（INTERFACES §7.1/§7.4；proposal §7 Stage C）：real mode 延遲串流——
# 逐集 parquet 欄位以有界 LRU 載入、影片幀於 __getitem__ 隨需解碼
# （h264 keyframe seek + forward decode，correctness over speed）；完整
# release（chunk-000 ≈ 1,000 集 × ~600 幀）永不整体物料化於記憶體。
# --------------------------------------------------------------------------


class _RealUnusable(Exception):
    """Internal：meta/ 檔案無法驗證 → skeleton 降級（構造成功）。

    於 :meth:`LocoManDataset._build_real_state` 內部抛出：``meta/info.json``
    / ``meta/tasks.jsonl`` 無法驗證時，constructor 仍然成功，但
    ``len()``/``__getitem__`` 會 raise ``NotImplementedError`` 並附記錄原因
    （pipeline 檢查的优雅降級；server 端 real run 不应触發此路徑）。
    """


@dataclass
class _RealEpisodeEntry:
    """單一 discovered episode（parquet + video 配對；E1/R3 resolved）."""

    episode_index: int
    chunk: int
    parquet_path: Path
    video_path: Optional[Path]  # None = 影片檔缺席（construction 時已 warn）
    n_frames: int
    n_windows: int  # max(n_frames - CHUNK_H + 1, 0)（mirrors synthetic windowing）
    scene_id: str  # episodes.jsonl 欄位存在時用之；否則 episode-index proxy
    # F1 episode-selection fields（2026-12-24）：task_index 经 episodes.jsonl
    # tasks[] 語言字串反映射 tasks.jsonl（語言字串為可靠橋樑——task_id 的
    # "taskN" 為 1-based、不直等於 task_index）；task_id/category 直接取自
    # episodes.jsonl 欄位（None＝欄位缺席）。
    task_index: Optional[int] = None
    task_id: Optional[str] = None
    category: Optional[str] = None


@dataclass
class _RealState:
    """已驗證的 real-mode 索引（或 skeleton 降級記錄）。"""

    entries: List[_RealEpisodeEntry]
    cum_offsets: List[int]  # 每集 window 起點偏移（len == n_entries + 1）
    total_windows: int
    fps: float
    tasks: Dict[int, str]  # task_index → language instruction（tasks.jsonl）
    video_key: str
    expected_hw: Optional[Tuple[int, int]]  # (H, W) per info.json video dims
    warnings: List[str]
    skeleton_reason: Optional[str]
    col_cache: "OrderedDict[int, Dict[str, np.ndarray]]"  # 有界 LRU（_EPISODE_CACHE_MAX）


def map_g1_real_columns(columns: TypingSequence[str]) -> Dict[str, str]:
    """對账 observed 栏位與 VERIFIED G1-real schema（E1/R3 resolved）。

    VERIFIED 2026-12-24（isaacsim_left 探測；任務契約：信任事實、勿重探）：
    :data:`_G1_REAL_REQUIRED_COLUMNS` 的 14 個栏位全部必須存在；多餘栏位
    容忍（忽略）。嚴格對账、不模糊匹配、不猜栏位名（INTERFACES §7.1
    纪律；:func:`map_lerobot_v21_columns` 保留為 Hub/legacy 通用 tabular
    mapper，行為不变）。

    Args:
        columns: 觀察到的栏位名（如 parquet schema names / column_names）。

    Returns:
        ``canonical -> observed`` 映射；VERIFIED 名下為 identity
        （canonical 名即 observed 名）。

    Raises:
        LocoManMappingError: 任一必需栏位缺失——訊息列出缺失栏位與
            實際觀察到的栏位清單（不猜）。
    """
    observed = [str(c) for c in columns]
    observed_set = set(observed)
    missing = [c for c in _G1_REAL_REQUIRED_COLUMNS if c not in observed_set]
    if missing:
        raise LocoManMappingError(
            "G1-real column mapping failed against the VERIFIED 2026-12-24 "
            "isaacsim_left schema (E1/R3 resolved; never guess field names). "
            f"Missing required columns: {missing} | Observed columns: {observed}"
        )
    return {name: name for name in _G1_REAL_REQUIRED_COLUMNS}


def _warn_once(warn_sink: List[str], message: str) -> None:
    """记录警告到 sink 並發出 UserWarning（construction 時彙整於 summary）。"""
    if message not in warn_sink:
        warn_sink.append(message)
    warnings.warn(message, stacklevel=4)


def _parse_real_info(root_path: Path) -> Dict[str, Any]:
    """解析並驗證 ``meta/info.json``（VERIFIED v2.x 佈局）。

    Args:
        root_path: LeRobot dataset root。

    Returns:
        info.json 的 dict 內容。

    Raises:
        _RealUnusable: 檔案缺失/非合法 JSON/非 object/``codebase_version``
            缺失或非 v2.x（VERIFIED release 為 'v2.1'）。
    """
    info_path = root_path / "meta" / "info.json"
    if not info_path.is_file():
        raise _RealUnusable(
            f"{info_path} not found — cannot validate the LeRobot v2.1 layout "
            "(VERIFIED release carries meta/info.json)"
        )
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise _RealUnusable(f"{info_path} is not readable/valid JSON: {exc}") from exc
    if not isinstance(info, dict):
        raise _RealUnusable(f"{info_path} must contain a JSON object")
    version = info.get("codebase_version")
    if not isinstance(version, str) or not version.startswith("v2"):
        raise _RealUnusable(
            f"{info_path}: 'codebase_version' {version!r} missing or not LeRobot "
            "v2.x (VERIFIED release: 'v2.1')"
        )
    return info


def _real_fps(info: Dict[str, Any], warn_sink: List[str]) -> float:
    """info.json 的 fps（缺失/非法 → VERIFIED 50 + warn）。"""
    raw = info.get("fps")
    try:
        fps = float(raw)
        if fps <= 0.0:
            raise ValueError("fps must be > 0")
        return fps
    except (TypeError, ValueError):
        _warn_once(
            warn_sink,
            f"info.json 'fps' {raw!r} unusable — assuming VERIFIED {LOCOMAN_REAL_FPS}",
        )
        return float(LOCOMAN_REAL_FPS)


def _parse_real_tasks(root_path: Path, warn_sink: List[str]) -> Dict[int, str]:
    """解析 ``meta/tasks.jsonl`` → {task_index: language instruction}。

    VERIFIED 格式：每行 ``{"task_index": int, "task": "<language instruction>"}``。
    非法行 warn + skip（defensive）；檔案缺失或無效記錄 → _RealUnusable
    （language join 為 canonical 契約必需，不得捏造）。

    Raises:
        _RealUnusable: tasks.jsonl 缺失或無任何有效記錄。
    """
    tasks_path = root_path / "meta" / "tasks.jsonl"
    if not tasks_path.is_file():
        raise _RealUnusable(
            f"{tasks_path} not found — language instructions cannot be joined "
            "(VERIFIED release carries meta/tasks.jsonl)"
        )
    tasks: Dict[int, str] = {}
    for lineno, line in enumerate(tasks_path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            _warn_once(warn_sink, f"tasks.jsonl line {lineno}: malformed JSON — skipped")
            continue
        if not isinstance(rec, dict) or "task_index" not in rec or "task" not in rec:
            _warn_once(warn_sink, f"tasks.jsonl line {lineno}: missing task_index/task — skipped")
            continue
        try:
            task_index = int(rec["task_index"])
        except (TypeError, ValueError):
            _warn_once(warn_sink, f"tasks.jsonl line {lineno}: task_index not int — skipped")
            continue
        tasks[task_index] = str(rec["task"])
    if not tasks:
        raise _RealUnusable(f"{tasks_path}: no valid task records found")
    return tasks


def _parse_real_episodes_jsonl(root_path: Path, warn_sink: List[str]) -> Dict[int, Dict[str, Any]]:
    """Defensive 解析 ``meta/episodes.jsonl`` → {episode_index: record}。

    任務契約：只讀存在的欄位（standard v2.1：episode_index/tasks/length）；
    檔案可缺（length 退回 parquet metadata；scene_id 用 episode-index proxy）。
    非法行 warn + skip。
    """
    path = root_path / "meta" / "episodes.jsonl"
    records: Dict[int, Dict[str, Any]] = {}
    if not path.is_file():
        _warn_once(
            warn_sink,
            "meta/episodes.jsonl not found — episode lengths fall back to parquet "
            "metadata; scene_id becomes episode-index-derived",
        )
        return records
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            _warn_once(warn_sink, f"episodes.jsonl line {lineno}: malformed JSON — skipped")
            continue
        if not isinstance(rec, dict) or "episode_index" not in rec:
            _warn_once(warn_sink, f"episodes.jsonl line {lineno}: missing episode_index — skipped")
            continue
        try:
            episode_index = int(rec["episode_index"])
        except (TypeError, ValueError):
            _warn_once(warn_sink, f"episodes.jsonl line {lineno}: episode_index not int — skipped")
            continue
        records[episode_index] = rec  # 保留原始 record；僅讀存在欄位
    return records


def _resolve_video_key(info: Dict[str, Any], warn_sink: List[str]) -> str:
    """自 info.json features 解析影片欄位名（VERIFIED 預設 fallback）。"""
    features = info.get("features")
    video_keys: List[str] = []
    if isinstance(features, dict):
        for key, feat in features.items():
            if isinstance(feat, dict) and feat.get("dtype") == "video":
                video_keys.append(str(key))
    if G1_VIDEO_KEY in video_keys:
        return G1_VIDEO_KEY
    if len(video_keys) == 1:
        return video_keys[0]
    if video_keys:
        _warn_once(
            warn_sink,
            f"multiple video features {sorted(video_keys)} and VERIFIED key "
            f"{G1_VIDEO_KEY!r} absent — using {sorted(video_keys)[0]!r}",
        )
        return sorted(video_keys)[0]
    _warn_once(
        warn_sink,
        f"no video features declared in info.json — assuming VERIFIED key {G1_VIDEO_KEY!r}",
    )
    return G1_VIDEO_KEY


def _resolve_video_dims(info: Dict[str, Any], video_key: str) -> Optional[Tuple[int, int]]:
    """(H, W) per info.json video.height/width（defensive 多佈局；VERIFIED 376×672）。"""

    def _pair(h: Any, w: Any) -> Optional[Tuple[int, int]]:
        try:
            hi, wi = int(h), int(w)
        except (TypeError, ValueError):
            return None
        return (hi, wi) if hi > 0 and wi > 0 else None

    features = info.get("features")
    if isinstance(features, dict):
        feat = features.get(video_key)
        if isinstance(feat, dict):
            got = _pair(feat.get("video.height"), feat.get("video.width"))
            if got is not None:
                return got
            shape = feat.get("shape")
            if isinstance(shape, (list, tuple)) and len(shape) >= 2:
                got = _pair(shape[0], shape[1])
                if got is not None:
                    return got
    return _pair(info.get("video.height"), info.get("video.width"))


def _discover_real_episodes(
    root_path: Path,
    info: Dict[str, Any],
    episode_paths: Sequence[Path],
    warn_sink: List[str],
    video_key: str,
    tasks: Optional[Dict[int, str]] = None,
) -> List[_RealEpisodeEntry]:
    """Discovered episode parquets → sorted :class:`_RealEpisodeEntry` 串列。

    - length：episodes.jsonl 'length'（存在時）→ 否則 parquet metadata
      num_rows（footer-only read）。
    - video：info.json video_path 範式（VERIFIED 預設 fallback）配對；
      檔案缺席 → warn + 保留 entry（存取時 image decode 会 raise
      FileNotFoundError——不静默丢資料）。
    - scene_id：episodes.jsonl scene 欄位（scene_id/scene/scene_index）
      存在時用之；否則 ``scene_ep{index:04d}`` proxy（documented）。
    - chunk：目錄名 chunk-(\\d+) → 否則 episode_index // chunks_size。
    """
    chunks_raw = info.get("chunks_size", 1000)
    try:
        chunks_size = max(int(chunks_raw), 1)
    except (TypeError, ValueError):
        _warn_once(warn_sink, f"info.json 'chunks_size' {chunks_raw!r} unusable — assuming 1000")
        chunks_size = 1000
    video_pattern = str(info.get("video_path", _DEFAULT_VIDEO_PATH_PATTERN))
    ep_records = _parse_real_episodes_jsonl(root_path, warn_sink)
    # F1：tasks[] 語言字串 → task_index 反映射（語言字串為可靠橋樑；
    # 重複字串取第一个 index，documented）。
    reverse_tasks: Dict[str, int] = {}
    if tasks:
        for _idx, _text in tasks.items():
            reverse_tasks.setdefault(_text, _idx)

    entries: List[_RealEpisodeEntry] = []
    for path in sorted(episode_paths):
        match = _EPISODE_FILENAME_RE.search(path.name)
        if match is None:
            _warn_once(warn_sink, f"{path.name}: episode_index not parseable — skipped")
            continue
        episode_index = int(match.group(1))
        chunk_match = _CHUNK_DIR_RE.search(str(path.parent))
        chunk = int(chunk_match.group(1)) if chunk_match else episode_index // chunks_size

        record = ep_records.get(episode_index, {})
        length = record.get("length")
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            length = None
        if length is None:
            try:
                import pyarrow.parquet as pq

                length = int(pq.ParquetFile(str(path)).metadata.num_rows)
            except Exception as exc:  # noqa: BLE001 — surface as informative error
                raise ValueError(
                    f"cannot read row count of {path} (episodes.jsonl 'length' absent): {exc}"
                ) from exc

        # video 配對：info.json 範式（KeyError → VERIFIED 預設範式）
        try:
            rel = video_pattern.format(
                episode_chunk=chunk, video_key=video_key, episode_index=episode_index
            )
        except (KeyError, IndexError, ValueError):
            rel = _DEFAULT_VIDEO_PATH_PATTERN.format(
                episode_chunk=chunk, video_key=video_key, episode_index=episode_index
            )
        candidate = root_path / rel
        video_path: Optional[Path] = candidate if candidate.is_file() else None
        if video_path is None:
            _warn_once(
                warn_sink,
                f"episode {episode_index:06d}: video file not found ({rel}) — "
                "image decode will fail at access",
            )

        # scene_id：episodes.jsonl 欄位存在時用之；否則 episode-index proxy
        scene_id: Optional[str] = None
        for key in ("scene_id", "scene", "scene_index"):
            if record.get(key) is not None:
                scene_id = str(record[key])
                break
        if scene_id is None:
            scene_id = f"scene_ep{episode_index:04d}"

        n_windows = max(length - CHUNK_H + 1, 0)
        if n_windows == 0:
            _warn_once(
                warn_sink,
                f"episode {episode_index:06d}: {length} frames < CHUNK_H {CHUNK_H} — "
                "no full action windows (contributes 0 samples)",
            )
        # F1：task 欄位解析（tasks[] → task_index 反映射；task_id/category
        # 直取）。無法解析 → None（task_filter 時 filter 阶段 warn+排除；
        # 不過滤路徑不受影響）。
        task_index: Optional[int] = None
        task_id_raw = record.get("task_id")
        task_id = (
            str(task_id_raw)
            if isinstance(task_id_raw, str) and task_id_raw
            else None
        )
        category_raw = record.get("category")
        category = (
            str(category_raw) if isinstance(category_raw, str) and category_raw else None
        )
        tasks_list = record.get("tasks")
        if isinstance(tasks_list, list) and tasks_list:
            for _t in tasks_list:
                if isinstance(_t, str) and _t in reverse_tasks:
                    task_index = reverse_tasks[_t]
                    break
        entries.append(
            _RealEpisodeEntry(
                episode_index=episode_index,
                chunk=chunk,
                parquet_path=path,
                video_path=video_path,
                n_frames=length,
                n_windows=n_windows,
                scene_id=scene_id,
                task_index=task_index,
                task_id=task_id,
                category=category,
            )
        )
    entries.sort(key=lambda e: e.episode_index)
    return entries


def _filter_entries(
    entries: List[_RealEpisodeEntry],
    task_filter: Optional[Sequence[int]],
    category_filter: Optional[Sequence[str]],
    max_episodes_per_task: Optional[int],
    warn_sink: List[str],
) -> List[_RealEpisodeEntry]:
    """F1 episode selection：task_filter／category_filter／per-task cap。

    过滤顺序：task_filter → category_filter → max_episodes_per_task（cap 在
    前兩層之後套用，按 task_index 分組、episode 序保留前 N 集；task_index
    無法解析的集各自一組）。所有过滤計數寫入 warn_sink（誠實紀律）。

    Args:
        entries: discovered entries（已按 episode_index 排序）。
        task_filter: 保留 ``task_index`` 在此集合的集（None/空 → 不按任務
            过滤）；task_index None（無法解析）→ warn＋排除。
        category_filter: 保留 ``category`` 在此集合的集（None/空 → 不过滤）；
            category None → warn＋排除。
        max_episodes_per_task: 每任務最多保留 N 集（episode 序）；None → 不_cap。

    Returns:
        过滤后的 list（**非空**；空結果 → ValueError，列出可用值）。

    Raises:
        ValueError: 過濾後為空集（fail-fast——不静默丢資料；訊息列出
            可用的 task_index/category 供修正）。
    """
    if not entries:
        return entries
    if not task_filter and not category_filter and max_episodes_per_task is None:
        return entries
    kept = entries
    if task_filter:
        wanted = {int(t) for t in task_filter}
        before = len(kept)
        unresolved = sum(1 for e in kept if e.task_index is None)
        if unresolved:
            _warn_once(
                warn_sink,
                f"{unresolved} episode(s) have unresolved task_index — "
                "excluded by task_filter (episodes.jsonl tasks[] missing?)",
            )
        kept = [
            e for e in kept if e.task_index is not None and e.task_index in wanted
        ]
        _warn_once(
            warn_sink,
            f"task_filter {sorted(wanted)}: {before} → {len(kept)} episodes",
        )
    if category_filter:
        wanted_c = {str(c) for c in category_filter}
        before = len(kept)
        no_category = sum(1 for e in kept if e.category is None)
        if no_category:
            _warn_once(
                warn_sink,
                f"{no_category} episode(s) have no category field — excluded "
                "by category_filter",
            )
        kept = [
            e for e in kept if e.category is not None and e.category in wanted_c
        ]
        _warn_once(
            warn_sink,
            f"category_filter {sorted(wanted_c)}: {before} → {len(kept)} episodes",
        )
    if max_episodes_per_task is not None:
        cap = int(max_episodes_per_task)
        counts: Dict[object, int] = {}
        capped: List[_RealEpisodeEntry] = []
        for e in kept:
            key: object = e.task_index if e.task_index is not None else ("ep", e.episode_index)
            counts[key] = counts.get(key, 0) + 1
            if counts[key] <= cap:
                capped.append(e)
        _warn_once(
            warn_sink,
            f"max_episodes_per_task={cap}: {len(kept)} → {len(capped)} episodes",
        )
        kept = capped
    if not kept:
        avail_t = sorted({e.task_index for e in entries if e.task_index is not None})
        avail_c = sorted({e.category for e in entries if e.category is not None})
        raise ValueError(
            f"episode filter selected 0 of {len(entries)} episodes — available "
            f"task_index={avail_t[:40]}{'...' if len(avail_t) > 40 else ''} "
            f"category={avail_c}"
        )
    return kept


def _parquet_schema_names(parquet_file: Any) -> List[str]:
    """Parquet 檔的**頂層**栏位名（防御 pyarrow 版本差异）。

    pyarrow 27 實測：``ParquetFile.schema.names`` 對巢狀（list）栏位回傳
    展平後的葉名（如 'element'）；``schema_arrow.names`` 才是頂層栏位名。
    旧版 pyarrow 無 ``schema_arrow`` 時退回 ``.schema.names``。
    """
    schema_arrow = getattr(parquet_file, "schema_arrow", None)
    if schema_arrow is not None:
        return list(schema_arrow.names)
    return list(parquet_file.schema.names)


def _validate_first_episode_columns(parquet_path: Path) -> None:
    """Fail-fast：對账第一集 parquet schema 與 VERIFIED G1-real 栏位。

    Raises:
        LocoManMappingError: 栏位缺失（訊息列出 observed 栏位——不猜）。
        ValueError: schema 無法讀取（corrupt parquet）。
    """
    import pyarrow.parquet as pq

    try:
        names = _parquet_schema_names(pq.ParquetFile(str(parquet_path)))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"cannot read parquet schema of {parquet_path}: {exc}") from exc
    map_g1_real_columns(names)


def _verify_real_counts(
    info: Dict[str, Any], entries: Sequence[_RealEpisodeEntry], warn_sink: List[str]
) -> None:
    """info.json totals vs discovered（任務契約：warn on mismatch、不 crash）。"""
    total_episodes = info.get("total_episodes")
    if isinstance(total_episodes, int) and not isinstance(total_episodes, bool):
        if total_episodes != len(entries):
            _warn_once(
                warn_sink,
                f"info.json total_episodes={total_episodes} != discovered "
                f"{len(entries)} episode parquets",
            )
    total_frames = info.get("total_frames")
    if isinstance(total_frames, int) and not isinstance(total_frames, bool):
        discovered = sum(e.n_frames for e in entries)
        if total_frames != discovered:
            _warn_once(
                warn_sink,
                f"info.json total_frames={total_frames} != discovered {discovered} "
                "frames across episodes",
            )


def _load_episode_columns(parquet_path: Path) -> Dict[str, np.ndarray]:
    """載入一集 parquet 的 needed 栏位 → {name: ndarray}。

    list 栏位 → ``(n_frames, width)`` float64（VERIFIED 固定寬度，
    :data:`_REAL_COLUMN_WIDTHS`）；scalar 栏位保留 native dtype。rows 必須
    frame-ordered（``frame_index`` 严格递增；LeRobot v2.1 保證，違反 →
    ValueError）。栏位漂移 → LocoManMappingError（列出 observed）。
    """
    import pyarrow.parquet as pq

    parquet_file = pq.ParquetFile(str(parquet_path))
    observed = _parquet_schema_names(parquet_file)
    missing = [c for c in _REAL_NEEDED_COLUMNS if c not in observed]
    if missing:
        raise LocoManMappingError(
            f"{parquet_path}: episode columns drifted from the VERIFIED G1-real "
            f"schema. Missing: {missing} | Observed columns: {observed}"
        )
    table = parquet_file.read(columns=list(_REAL_NEEDED_COLUMNS))
    n_rows = table.num_rows
    out: Dict[str, np.ndarray] = {}
    for name in _REAL_NEEDED_COLUMNS:
        column = table.column(name)
        if name in _REAL_COLUMN_WIDTHS:
            width = _REAL_COLUMN_WIDTHS[name]
            flat = column.combine_chunks().flatten().to_numpy(zero_copy_only=False)
            arr = np.asarray(flat, dtype=np.float64)
            try:
                arr = arr.reshape(n_rows, width)
            except ValueError as exc:
                raise ValueError(
                    f"{parquet_path}: column '{name}' is not a fixed width-{width} "
                    f"list column: {exc}"
                ) from exc
        else:
            arr = np.asarray(column.to_numpy(zero_copy_only=False))
        out[name] = arr
    if n_rows > 1:
        frame_index = out.get("frame_index")
        if frame_index is not None and not np.all(np.diff(frame_index) > 0):
            raise ValueError(
                f"{parquet_path}: frame_index not strictly increasing — rows are not "
                "frame-ordered (LeRobot v2.1 violation)"
            )
    return out


def _resolve_video_backend() -> str:
    """解析影片解碼後端：優先序 torchcodec → av（PyAV）。

    延遲解析保持模块 torch-free import（INTERFACES §0.3）：torchcodec（會
    拉 torch）已安裝時優先；PyAV 為 torch-free fallback。結果快取於
    :data:`_VIDEO_BACKEND`。

    Returns:
        ``"torchcodec"`` 或 ``"av"``。

    Raises:
        RuntimeError: 兩者皆未安裝——訊息含安裝指引（pip install av；
            pyproject extra ``[video]``）。
    """
    global _VIDEO_BACKEND
    if _VIDEO_BACKEND is not None:
        return _VIDEO_BACKEND
    try:
        import torchcodec  # noqa: F401  # lazy — pulls torch（server-side only）

        _VIDEO_BACKEND = "torchcodec"
    except ImportError:
        try:
            import av  # noqa: F401

            _VIDEO_BACKEND = "av"
        except ImportError:
            raise RuntimeError(
                "LocoMan real-mode video decoding requires a video backend. "
                "Install PyAV (bundles ffmpeg):  pip install av   — or torchcodec "
                "(torch-based):  pip install torchcodec.  "
                "(pyproject extra:  pip install -e '.[video]')"
            )
    return _VIDEO_BACKEND


def _decode_frame_torchcodec(video_path: Path, frame_index: int) -> np.ndarray:
    """torchcodec 单幀解碼 → ndarray（orientation 由 caller 依 expected dims 判別）。

    Best-effort 路徑：torchcodec 未安裝於本機任二 venv（無法本地驗證；
    下方 av 路徑才是 probe-verified 的參考實作）。torchcodec 拉 torch 為
    lazy import（INTERFACES §0.3）。
    """
    from torchcodec.decoders import VideoDecoder  # lazy：torch dependency

    decoder = VideoDecoder(str(video_path))
    frame = decoder[frame_index]
    data = getattr(frame, "data", frame)  # torch.Tensor
    if hasattr(data, "cpu"):
        data = data.cpu().numpy()
    return np.asarray(data)


def _decode_frame_av(video_path: Path, frame_index: int, fps: float) -> np.ndarray:
    """av/PyAV 单幀解碼 → ``(H, W, 3)`` uint8（HWC rgb24）。

    方法（correctness over speed；probe-verified 語義，av 19.1）：向後 seek
    至目標幀之前（含）的 keyframe——offset 以 stream ``time_base`` pts 單位
    給定（``frame_index / rate / time_base``；**非**秒/微秒——probe 實測
    秒制 seek 落點錯誤）——再向前解碼，以 ``round(pts * time_base * rate)``
    回收每幀 index，取第一個 recovered index >= target 的幀（必須精確等於
    target；跳號 → ValueError）。pts/time_base/rate 不可用的串流退回從第 0
    幀線性解碼（較慢、恒正確）。

    Args:
        video_path: episode mp4 路徑。
        frame_index: 目標幀 index（episode-local、0-based）。
        fps: rate 不可用時的 fallback fps。

    Returns:
        ``(H, W, 3)`` uint8 ndarray（rgb24）。

    Raises:
        ValueError: 目標幀超出影片長度或 decode index 跳號。
    """
    import av

    arr: Optional[np.ndarray] = None
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        tb = stream.time_base
        rate = float(stream.average_rate or stream.base_rate or 0.0) or float(fps)
        if tb is not None and rate > 0.0:
            if frame_index > 0:
                target_pts = int(round(frame_index / rate / float(tb)))
                container.seek(target_pts, backward=True, any_frame=False, stream=stream)
            for candidate in container.decode(stream):
                if candidate.pts is None:
                    break  # pts 不可用 → 下方線性 fallback
                idx = int(round(float(candidate.pts * tb) * rate))
                if idx < frame_index:
                    continue
                if idx > frame_index:
                    raise ValueError(
                        f"{video_path}: frame_index {frame_index} skipped during decode "
                        f"(recovered index jumped to {idx})"
                    )
                arr = candidate.to_ndarray(format="rgb24")
                break
    if arr is None:
        # 線性 fallback（無法 seek / pts 缺失）：從第 0 幀解碼計數
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            for n, candidate in enumerate(container.decode(stream)):
                if n == frame_index:
                    arr = candidate.to_ndarray(format="rgb24")
                    break
        if arr is None:
            raise ValueError(f"{video_path}: frame_index {frame_index} beyond end of video")
    return arr


def _normalize_frame_orientation(
    arr: Any, expected_hw: Optional[Tuple[int, int]], video_path: Path
) -> np.ndarray:
    """解碼幀 → CHW uint8 方向归一（per-frame 與 sequential 路徑共用）。

    orientation 以 ``expected_hw``（info.json video dims；缺省時 constructor
    dims）判別 HWC/CHW 並統一 transpose 為 CHW（语义與原
    :func:`_decode_video_frame` 尾部一致——2026-12-25 GPU 优化时抽取为
    shared helper，保证两条解码路径 bit-identical 输出）。

    Args:
        arr: decoded frame（HWC 或 CHW）。
        expected_hw: ``(H, W)`` 或 None。
        video_path: 错误訊息用。

    Returns:
        ``(3, H, W)`` uint8 contiguous ndarray。

    Raises:
        ValueError: ndim 非 3 或 shape 與 expected dims 不一致。
    """
    arr = np.asarray(arr)
    if arr.ndim != 3:
        raise ValueError(
            f"{video_path}: decoded frame has unexpected ndim {arr.ndim} shape {arr.shape}"
        )
    if expected_hw is not None:
        h, w = int(expected_hw[0]), int(expected_hw[1])
        if arr.shape[-1] == 3 and (arr.shape[0], arr.shape[1]) == (h, w):
            arr = np.transpose(arr, (2, 0, 1))  # HWC → CHW
        elif (arr.shape[1], arr.shape[2]) == (h, w):
            pass  # 已是 CHW
        else:
            raise ValueError(
                f"{video_path}: decoded frame shape {arr.shape} inconsistent with "
                f"expected video dims {(h, w)} (info.json video.height/width)"
            )
    elif arr.shape[0] != 3 and arr.shape[-1] == 3:
        arr = np.transpose(arr, (2, 0, 1))  # 假設 HWC → CHW
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _decode_episode_anchor_frames_av(
    video_path: Path, needed: Sequence[int], fps: float
) -> Dict[int, np.ndarray]:
    """Sequential 快速路徑：單一 av.open＋一遍解碼 → {frame_index: HWC uint8}。

    GPU-utilization 优化（2026-12-25）：per-sample 路徑
    (:func:`_decode_frame_av`) 每幀一次 open+seek——對整集 anchor frames 是
    O(T) 次容器開啟；本函數一次開啟＋一遍順序解碼收齊所有_needed 幀
    （pts 回收語義相同：``round(pts * tb * rate)``；跳號越過 needed 幀 →
    該幀缺席 → ValueError（誠實）；pts 不可用 → 從 0 線性計數 fallback）。
    解碼在最後一個 needed 幀收齊後即停（省尾部）。

    Args:
        video_path: episode mp4 路徑。
        needed: 要收的 frame indices（episode-local、0-based；自動去重排序）。
        fps: rate 不可用時的 fallback fps。

    Returns:
        {frame_index: ``(H, W, 3)`` rgb24 uint8}。

    Raises:
        ValueError: av 解碼異常/needed 幀超出影片長度/pts 中途失效。
    """
    import av

    needed_set = {int(n) for n in needed}
    if not needed_set:
        return {}
    last_needed = max(needed_set)
    collected: Dict[int, np.ndarray] = {}
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        tb = stream.time_base
        rate = float(stream.average_rate or stream.base_rate or 0.0) or float(fps)
        pts_mode = tb is not None and rate > 0.0
        if pts_mode:
            first_needed = min(needed_set)
            if first_needed > 0:
                target_pts = int(round(first_needed / rate / float(tb)))
                container.seek(
                    target_pts, backward=True, any_frame=False, stream=stream
                )
        if pts_mode:
            for candidate in container.decode(stream):
                if candidate.pts is None:
                    raise ValueError(
                        f"{video_path}: pts unavailable mid-stream — sequential "
                        "fast path refuses (per-frame path would linearly restart)"
                    )
                idx = int(round(float(candidate.pts * tb) * rate))
                if idx in needed_set:
                    collected[idx] = candidate.to_ndarray(format="rgb24")
                if idx >= last_needed:
                    break
        else:
            for n, candidate in enumerate(container.decode(stream)):
                if n in needed_set:
                    collected[n] = candidate.to_ndarray(format="rgb24")
                if n >= last_needed:
                    break
    missing = needed_set - set(collected)
    if missing:
        raise ValueError(
            f"{video_path}: frames {sorted(missing)} beyond end of video "
            "(sequential decode stopped early)"
        )
    return collected


def _decode_video_frame(
    video_path: Path,
    frame_index: int,
    fps: float,
    expected_hw: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """解碼单幀 → uint8 CHW ``(3, H, W)``（canonical image 契約）。

    後端優先序 torchcodec → av（PyAV）；皆未安裝 → RuntimeError（含安裝
    指引）。orientation 以 ``expected_hw``（info.json video dims；缺省時
    constructor dims）判別 HWC/CHW 並統一 transpose 為 CHW。

    Args:
        video_path: episode mp4 路徑。
        frame_index: 目標幀 index（episode-local、0-based）。
        fps: fallback fps（info.json fps）。
        expected_hw: ``(H, W)``；None 時假設解碼輸出為 HWC。

    Returns:
        ``(3, H, W)`` uint8 contiguous ndarray。

    Raises:
        RuntimeError: 無可用解碼後端。
        ValueError: 解碼輸出 shape 與 expected dims 不一致/目標幀超出長度。
    """
    backend = _resolve_video_backend()
    if backend == "torchcodec":
        arr = _decode_frame_torchcodec(video_path, frame_index)
    else:
        arr = _decode_frame_av(video_path, frame_index, fps)
    return _normalize_frame_orientation(arr, expected_hw, video_path)


def load_locoman(
    hub_id: str = LOCOMAN_HUB_ID,
    config: Optional[str] = None,
    root: Optional[str] = None,
    split: str = "train",
) -> HFDataset:
    """Load the LocoMan release as a raw ``datasets.Dataset``.

    官方 Hub repo：``Zhutengjie/LocoMan``（2026-12-22 查证：public、
    parquet、LeRobot v2.1 标签、10M–100M rows；configs ``default``＝
    MuJoCo 4,549 eps / ``isaacsim_left``＝Isaac Sim 500 eps）。

    行为（INTERFACES §7.1；E1/R3 resolved 2026-12-24）：

    1. ``root`` 為本地 LeRobot v2.1 release 目录（含 ``meta/info.json``）
       → real-mode tabular 路徑（:func:`_load_locoman_real_root`）：驗證
       info.json＋episode discovery＋G1-real 欄位對账（VERIFIED
       2026-12-24）→ 回传原始栏位的 memory-mapped parquet builder
       dataset。**設計選擇（文件化）**：影像幀不在此物料化（記憶體護欄，
       INTERFACES §7.1）；canonical 組裝（video decode、action 切窗、
       proprio 拆分）在 :class:`LocoManDataset` real mode 隨需串流。
    2. ``root`` 為其他本地目录（無 ``meta/info.json``）→ 收集
       ``**/*.parquet`` 以 parquet builder 載入（legacy/generic 路徑，
       行為不變）。
    3. 否則從 Hub ``load_dataset(hub_id, config, split)`` 載入（行為不變）。
    4. 欄位對账：real-root 路徑用 :func:`map_g1_real_columns`（VERIFIED
       G1 schema）；generic/Hub 路徑用 :func:`map_lerobot_v21_columns`。
       失敗 raise :class:`LocoManMappingError`（列出觀察栏位——不猜）。

    Args:
        hub_id: HF Hub repo id（默认 ``Zhutengjie/LocoMan``）。
        config: Hub dataset config 名（如 ``"default"``/``"isaacsim_left"``；
            本地 ``root`` 模式忽略）。
        root: 本地 LeRobot 目录（优先于 Hub；含 ``meta/info.json`` 時走
            real-mode tabular 路徑）。
        split: Hub split 名（本地 parquet 模式固定 ``"train"``）。

    Returns:
        载入了 LeRobot 原始列、且栏位映射验证通过的 ``datasets.Dataset``。

    Raises:
        FileNotFoundError: ``root`` 不存在或找不到 parquet 档案。
        ValueError: real-root 的 ``meta/info.json`` 無法驗證或無可解析
            episode。
        RuntimeError: Hub/本地 parquet 载入失败。
        LocoManMappingError: 栏位映射失败（列出观察栏位）。
    """
    if root is not None:
        root_path = Path(root)
        if not root_path.exists():
            raise FileNotFoundError(f"LocoMan root not found: {root_path}")
        if (root_path / "meta" / "info.json").is_file():
            # 本地 LeRobot v2.1 release root → real-mode tabular 路徑。
            return _load_locoman_real_root(root_path)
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

    # 栏位对账（generic/Hub 路徑；Risk R3 候選名——行為不變）：失败 raise
    # 并列出观察栏位。
    map_lerobot_v21_columns(ds.column_names)
    return ds


def _load_locoman_real_root(root_path: Path) -> HFDataset:
    """本地 LeRobot v2.1 release root → tabular（raw-column）HF dataset.

    Real-mode 設計選擇（文件化；INTERFACES §7.1 記憶體約束）：回传
    **原始欄位**的 memory-mapped parquet builder dataset（列延遲載入；
    影像幀不物料化——canonical 組装在 :class:`LocoManDataset` real mode
    隨需解碼）。驗證链：info.json（v2.x）→ episode discovery（video 配對
    ＋warnings）→ 第一集 schema 對账（:func:`map_g1_real_columns`；漂移 →
    LocoManMappingError 列出 observed）→ info.json totals 對账（warn on
    mismatch、不 crash）。

    Args:
        root_path: LeRobot dataset root（含 ``meta/info.json``）。

    Returns:
        原始 LeRobot 栏位、G1-real 欄位驗證通過的 ``datasets.Dataset``。

    Raises:
        ValueError: ``meta/info.json`` 無法驗證或無可解析 episode。
        FileNotFoundError: 找不到 episode parquet。
        LocoManMappingError: 栏位對账失敗（列出 observed——不猜）。
        RuntimeError: parquet builder 載入失敗。
    """
    warn_sink: List[str] = []
    try:
        info = _parse_real_info(root_path)
    except _RealUnusable as exc:
        raise ValueError(str(exc)) from exc
    video_key = _resolve_video_key(info, warn_sink)
    episode_paths = sorted(root_path.glob("data/**/episode_*.parquet"))
    if not episode_paths:
        raise FileNotFoundError(
            f"no episode parquet files found under {root_path / 'data'} "
            "(expected data/chunk-XXX/episode_XXXXXX.parquet)"
        )
    entries = _discover_real_episodes(
        root_path, info, episode_paths, warn_sink, video_key
    )
    if not entries:
        raise ValueError(
            f"no parseable episode parquet files under {root_path / 'data'}"
        )
    _validate_first_episode_columns(entries[0].parquet_path)
    _verify_real_counts(info, entries, warn_sink)
    files = [str(entry.parquet_path) for entry in entries]
    try:
        ds = load_dataset("parquet", data_files=files, split="train")
    except Exception as exc:  # noqa: BLE001 — surface as informative error
        raise RuntimeError(
            f"failed to load local LeRobot episode parquets under "
            f"{root_path}: {exc}"
        ) from exc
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

    Real mode (G1 schema, VERIFIED 2026-12-24 isaacsim_left) widths:
    joints 43/43, base_pose 7 (root_orientation 4 ⊕ projected_gravity 3),
    com 3 (zeros placeholder — ``com_proxy``), action (16, 66); ``image``
    comes from on-demand video decode instead of PIL storage.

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
    * Real mode (``synthetic=False``) — local LeRobot v2.1 release directory
      (``root=``). Validates ``meta/info.json``/``meta/tasks.jsonl`` and the
      VERIFIED G1-real parquet columns (E1/R3 resolved 2026-12-24), then
      streams canonical samples lazily: per-episode parquet columns via a
      bounded LRU (:data:`_EPISODE_CACHE_MAX`) and h264 video frames decoded
      on demand in ``__getitem__`` (backend priority torchcodec → av/PyAV) —
      the full release is never materialized in memory (INTERFACES §7.1).
      Schema = ``"g1"``; DERIVED/PROXY fields are documented in
      :meth:`summary` (``com_proxy`` flag; honest ``subgoal_annotations``
      null). Column drift raises :class:`LocoManMappingError` listing
      observed columns (never guess). A root whose meta files cannot be
      validated degrades to skeleton mode: construction succeeds,
      ``len()``/``__getitem__`` raise ``NotImplementedError`` with the
      recorded reason. Hub/generic loading is available via
      :func:`load_locoman`.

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
            Real mode: fallback expected dims only — info.json video dims
            win when declared (VERIFIED release: 376×672).
        image_width: Sample image width (default 672 = ``data.image_w``).
            Real mode: fallback expected dims only (see ``image_height``).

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
        task_filter: Optional[Sequence[int]] = None,
        category_filter: Optional[Sequence[str]] = None,
        max_episodes_per_task: Optional[int] = None,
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
        # F1 episode selection（real mode only——synthetic 無 episode 概念，
        # 明確 raise 而非静默忽略；honesty §7.4）。
        if (
            task_filter is not None
            or category_filter is not None
            or max_episodes_per_task is not None
        ):
            if self.synthetic:
                raise ValueError(
                    "task_filter/category_filter/max_episodes_per_task require "
                    "synthetic=False (real-mode episode selection, F1)"
                )
        self._task_filter: Optional[List[int]] = (
            [int(t) for t in task_filter] if task_filter else None
        )
        self._category_filter: Optional[List[str]] = (
            [str(c) for c in category_filter] if category_filter else None
        )
        if max_episodes_per_task is not None:
            max_episodes_per_task = int(max_episodes_per_task)
            if max_episodes_per_task < 1:
                raise ValueError(
                    f"max_episodes_per_task must be >= 1 or None, got "
                    f"{max_episodes_per_task}"
                )
        self._max_episodes_per_task = max_episodes_per_task
        self.mock_label: Optional[str] = MOCK_LABEL if self.synthetic else None
        # Schema per mode（任務 item 4）：synthetic → canonical29（位元精確
        # 不变）；real → g1（VERIFIED 2026-12-24 isaacsim_left）。
        self.robot_schema: str = "canonical29" if self.synthetic else "g1"
        # Honesty flag（INTERFACES §7.4）：real mode 的 ``com`` 為 zeros
        # placeholder（運動學 CoM 推導不在 pilot 範圍）；synthetic com 為
        # MOCK 噪聲（由 mock_label 標注）。詳見 :meth:`summary`。
        self.com_proxy: bool = not self.synthetic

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
            self._real: Optional[_RealState] = None  # synthetic：無串流狀態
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
                    "layout (VERIFIED 2026-12-24, isaacsim_left): meta/info.json, "
                    "meta/tasks.jsonl, meta/episodes.jsonl, "
                    "data/chunk-XXX/episode_XXXXXX.parquet, "
                    "videos/chunk-XXX/<video_key>/episode_XXXXXX.mp4."
                )
            episodes = sorted(root_path.glob("data/**/episode_*.parquet"))
            if not episodes:
                raise ValueError(
                    f"no episode parquet files found under {data_dir} "
                    "(expected data/chunk-XXX/episode_XXXXXX.parquet)"
                )
            self._episodes = episodes
            # Real-mode 索引：驗證 meta/* + discovery（E1/R3 resolved
            # 2026-12-24）。meta 檔無法驗證 → skeleton 降級（構造成功；
            # len()/__getitem__ raise NotImplementedError 附記錄原因）。
            # 栏位漂移 → LocoManMappingError（fail-fast；不猜栏位名）。
            self._real = self._build_real_state(root_path, episodes)
            if self._real.skeleton_reason is not None:
                self._n_samples = -1  # len()/__getitem__ raise（原因已記錄）
            else:
                total = self._real.total_windows
                self._n_samples = (
                    min(total, self.max_samples)
                    if self.max_samples is not None
                    else total
                )

    # -- real-mode streaming（E1/R3 resolved；lazy + bounded memory）----------

    def _build_real_state(self, root_path: Path, episode_paths: List[Path]) -> _RealState:
        """Validate meta/* files and build the lazy real-mode index.

        ``meta/info.json``/``meta/tasks.jsonl`` unusable → skeleton
        degradation（reason recorded；``len()``/``__getitem__`` raise
        ``NotImplementedError``）。第一集 parquet 栏位漂移 →
        :class:`LocoManMappingError` 直接抛出（fail-fast；不猜栏位名）。

        Args:
            root_path: LeRobot dataset root。
            episode_paths: discovered ``data/**/episode_*.parquet``（非空）。

        Returns:
            :class:`_RealState`——``skeleton_reason=None`` 時為可用索引。
        """
        warn_sink: List[str] = []
        try:
            info = _parse_real_info(root_path)
            video_key = _resolve_video_key(info, warn_sink)
            tasks = _parse_real_tasks(root_path, warn_sink)
            entries = _discover_real_episodes(
                root_path, info, episode_paths, warn_sink, video_key, tasks
            )
            if not entries:
                raise _RealUnusable(
                    f"no parseable episode parquet files under "
                    f"{root_path / 'data'} (expected data/chunk-XXX/"
                    "episode_XXXXXX.parquet)"
                )
            # F1：count 驗證用全量（info.json 描述全数据集）→ 再套 episode
            # selection；schema drift fail-fast 驗證移到你實際使用的第一集
            # （过滤後）——both guarantees preserved。
            _verify_real_counts(info, entries, warn_sink)
            entries = _filter_entries(
                entries,
                task_filter=self._task_filter,
                category_filter=self._category_filter,
                max_episodes_per_task=self._max_episodes_per_task,
                warn_sink=warn_sink,
            )
            _validate_first_episode_columns(entries[0].parquet_path)
            fps = _real_fps(info, warn_sink)
            dims = _resolve_video_dims(info, video_key)
        except _RealUnusable as exc:
            return _RealState(
                entries=[],
                cum_offsets=[0],
                total_windows=0,
                fps=0.0,
                tasks={},
                video_key="",
                expected_hw=None,
                warnings=warn_sink + [str(exc)],
                skeleton_reason=str(exc),
                col_cache=OrderedDict(),
            )
        # Expected frame dims：info.json video dims 優先；constructor dims
        # 為文件化 fallback（VERIFIED release：376×672）。
        expected_hw = (
            dims if dims is not None else (self.image_height, self.image_width)
        )
        cum: List[int] = [0]
        for entry in entries:
            cum.append(cum[-1] + entry.n_windows)
        return _RealState(
            entries=entries,
            cum_offsets=cum,
            total_windows=cum[-1],
            fps=fps,
            tasks=tasks,
            video_key=video_key,
            expected_hw=expected_hw,
            warnings=warn_sink,
            skeleton_reason=None,
            col_cache=OrderedDict(),
        )

    def _episode_columns(self, entry: _RealEpisodeEntry) -> Dict[str, np.ndarray]:
        """Bounded-LRU access to one episode's parquet columns.

        記憶體護欄（INTERFACES §7.1）：最多 :data:`_EPISODE_CACHE_MAX` 集
        （~4 集 × ~600 列 × ~117 floats ≈ 2 MB）；影片幀永不快取——逐
        样本隨需解碼。

        Args:
            entry: the episode whose columns are needed.

        Returns:
            ``{column: ndarray}`` for :data:`_REAL_NEEDED_COLUMNS`。

        Raises:
            LocoManMappingError: 栏位漂移（列出 observed——不猜）。
            ValueError: parquet 無法讀取/rows 非 frame-ordered。
        """
        assert self._real is not None
        cache = self._real.col_cache
        key = entry.episode_index
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        cols = _load_episode_columns(entry.parquet_path)
        cache[key] = cols
        while len(cache) > _EPISODE_CACHE_MAX:
            cache.popitem(last=False)
        return cols

    def _real_getitem(self, index: int) -> Dict[str, Any]:
        """Real mode：index → (episode, window) → 隨需解碼/組裝 sample。

        Index 语义 mirrors synthetic（episode-major, window-minor）：每集
        window ``w`` 覆蓋 action rows ``[w, w+CHUNK_H)``（完整窗、不
        padding——``n_frames - CHUNK_H + 1``，與合成模式
        ``SYNTH_TRAJ_LEN - CHUNK_H + 1`` 同语义）；``image``＝
        ``frame_index == w`` 的影片幀（chunk 開始時的觀察）。

        HONESTY（INTERFACES §7.4；DERIVED/PROXY 非量測——詳見
        :meth:`summary`）：``joints_vel`` 為向後有限差分（首幀 zeros；
        per-frame delta @ fps）；``base_pose`` 為 quat⊕gravity 7-dim
        proxy；``com`` 為 zeros placeholder（``com_proxy``）；
        ``scene_id`` 為 episode-index proxy（episodes.jsonl 欄位存在時
        除外）；``subgoal_annotations`` 為 honest ``None``。

        Args:
            index: sample index（支援負索引）。

        Returns:
            numpy sample dict（INTERFACES §4.11 契約；real schema＝G1：
            proprio 43/43/7/3、action (16, 66)、image (3, H, W) uint8）。

        Raises:
            IndexError: index 超出範圍。
            FileNotFoundError: 該集影片檔缺席（construction 時已 warn）。
            LocoManMappingError: 該集栏位漂移（列出 observed）。
            KeyError: parquet ``task_index`` 不在 meta/tasks.jsonl。
            ValueError: 資料完整性違規（row order/長度不符）。
        """
        state = self._real
        assert state is not None and state.skeleton_reason is None
        n = self._n_samples
        i = int(index)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f"index {index} out of range for {n} samples")
        pos = bisect.bisect_right(state.cum_offsets, i) - 1
        entry = state.entries[pos]
        window = i - state.cum_offsets[pos]
        cols = self._episode_columns(entry)
        states = cols["observation.state"]  # (T, 43) float64
        if window + CHUNK_H > states.shape[0]:
            raise ValueError(
                f"episode {entry.episode_index:06d}: window {window} + CHUNK_H "
                f"{CHUNK_H} exceeds {states.shape[0]} parquet rows "
                "(episodes.jsonl 'length' disagrees with the parquet?)"
            )
        if entry.video_path is None:
            raise FileNotFoundError(
                f"episode {entry.episode_index:06d}: video file missing (warned "
                f"at construction); cannot decode image for frame {window}"
            )
        image = _decode_video_frame(
            entry.video_path, window, state.fps, state.expected_hw
        )
        joints_pos = np.asarray(states[window], dtype=np.float32)
        if window == 0:
            # DERIVED：首幀無 episode 內前帧 → zeros（文件化為推導值；
            # 非量測速度）。
            joints_vel = np.zeros(G1_STATE_DIM, dtype=np.float32)
        else:
            joints_vel = np.asarray(
                states[window] - states[window - 1], dtype=np.float32
            )
        base_pose = np.concatenate(
            [
                np.asarray(
                    cols["observation.root_orientation"][window], dtype=np.float32
                ),
                np.asarray(
                    cols["observation.projected_gravity"][window], dtype=np.float32
                ),
            ]
        )
        com = np.zeros(COM_DIM, dtype=np.float32)  # PLACEHOLDER（com_proxy）
        motion = np.asarray(
            cols["action.motion_token"][window : window + CHUNK_H], dtype=np.float32
        )
        left = np.asarray(
            cols["action.left_hand_close"][window : window + CHUNK_H],
            dtype=np.float32,
        ).reshape(CHUNK_H, 1)
        right = np.asarray(
            cols["action.right_hand_close"][window : window + CHUNK_H],
            dtype=np.float32,
        ).reshape(CHUNK_H, 1)
        action = np.concatenate([motion, left, right], axis=1)
        task_index = int(cols["task_index"][window])
        if task_index not in state.tasks:
            raise KeyError(
                f"task_index {task_index} (episode {entry.episode_index:06d}, "
                f"frame {window}) not in meta/tasks.jsonl "
                f"(known: {sorted(state.tasks)})"
            )
        return {
            "image": image,
            "proprio": {
                "joints_pos": joints_pos,
                "joints_vel": joints_vel,
                "base_pose": base_pose,
                "com": com,
            },
            "action": action,
            "language": state.tasks[task_index],
            "task_id": f"task{task_index:03d}",
            "scene_id": entry.scene_id,
            "trajectory_id": f"ep{entry.episode_index:06d}",
            # Honest null：release 無子任務標注（Long-Horizon subgoal
            # timestamps 為 R3 follow-up）。
            "subgoal_annotations": None,
        }

    def trajectory_index_groups(self) -> dict[str, list[int]]:
        """Group sample indices by trajectory_id — decode-free (R6 pilot).

        Real mode uses the episode cumulative window offsets
        (``cum_offsets``; len == n_episodes + 1) — no video decode, no
        parquet access. Synthetic mode (or skeleton-degraded real mode)
        falls back to the duck-typed full scan (small deterministic sets).

        Returns:
            Mapping ``trajectory_id -> ascending sample indices``.
        """
        state = self._real
        if state is not None and state.skeleton_reason is None:
            groups: dict[str, list[int]] = {}
            offs = state.cum_offsets
            # max_samples 截斷：cum_offsets 涵蓋全部集數，clamp 到實際
            # 有效樣本數（否則 group 會含 >= len(dataset) 的索引）。
            limit = int(state.total_windows)
            n = getattr(self, "_n_samples", limit)
            if isinstance(n, int) and 0 <= n < limit:
                limit = int(n)
            for e, entry in enumerate(state.entries):
                start = int(offs[e])
                end = int(offs[e + 1]) if e + 1 < len(offs) else limit
                end = min(end, limit)
                if end > start:
                    groups[f"ep{entry.episode_index:06d}"] = list(range(start, end))
            return groups
        groups = {}
        for i in range(len(self)):
            groups.setdefault(self[i]["trajectory_id"], []).append(i)
        return groups

    def anchor_frames_for_indices(self, index_list: Sequence[int]) -> np.ndarray:
        """Real-mode 快速路徑：順序解碼 anchor（window 起始）幀。

        ``dataset[i]["image"]``（window sample ``w``）＝ ``frame_index == w``
        的影片幀（:meth:`_real_getitem` 語義）。Per-sample 路徑每幀一次
        open+seek；本方法每個 episode span **一次 av.open＋一遍順序解碼**
        收齊所需 anchor 幀，輸出與
        ``np.stack([self[i]["image"] for i in index_list])`` **bit-identical**
        （fixture-tested）。Stage S 用此重疊 CPU decode 與 GPU encode
        （GPU-utilization 优化，2026-12-25 使用者指示）。

        Args:
            index_list: sample indices（任意 order；輸出依此 order；支援負索引）。

        Returns:
            ``(N, 3, H, W)`` uint8 contiguous ndarray。

        Raises:
            NotImplementedError: synthetic 模式或 skeleton 降級。
            RuntimeError: av（PyAV）未安裝。
            IndexError: index 超出範圍。
            FileNotFoundError: 該集影片檔缺席。
            ValueError: 解碼不一致（跳號/超長）。
        """
        if self.synthetic:
            raise NotImplementedError(
                "anchor_frames_for_indices is real-mode only (synthetic "
                "samples come from the HF store — no video)"
            )
        reason = self._real_access_reason()
        if reason is not None:
            raise NotImplementedError(f"{_REAL_DECODE_MSG}\nRecorded reason: {reason}")
        state = self._real
        assert state is not None
        try:
            import av  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "anchor_frames_for_indices requires av (PyAV) — install the "
                "[video] extra"
            ) from exc
        n = self._n_samples
        idxs: List[int] = []
        for i in index_list:
            ii = int(i) + n if int(i) < 0 else int(i)
            if not 0 <= ii < n:
                raise IndexError(f"index {i} out of range for {n} samples")
            idxs.append(ii)
        offs = state.cum_offsets
        spans: Dict[int, List[int]] = {}
        for i in idxs:
            pos = bisect.bisect_right(offs, i) - 1
            spans.setdefault(pos, []).append(i)
        out: Dict[int, np.ndarray] = {}
        for pos, idx_group in spans.items():
            entry = state.entries[pos]
            if entry.video_path is None:
                raise FileNotFoundError(
                    f"episode {entry.episode_index:06d}: video file missing "
                    "(warned at construction)"
                )
            base = int(offs[pos])
            needed = sorted({i - base for i in idx_group})
            frames_hwc = _decode_episode_anchor_frames_av(
                entry.video_path, needed, state.fps
            )
            for i in idx_group:
                out[i] = _normalize_frame_orientation(
                    frames_hwc[i - base], state.expected_hw, entry.video_path
                )
        return np.stack([out[i] for i in idxs], axis=0)

    def summary(self) -> Dict[str, Any]:
        """Honest result metadata/summary（INTERFACES §7.4 誠實紀律）.

        Reports mode, schema, sample count and — for real mode — every
        DERIVED/PROXY field, construction warnings and any skeleton
        degradation reason. JSON-friendly（no ndarrays）。

        Returns:
            metadata dict。
        """
        out: Dict[str, Any] = {
            "mode": "synthetic" if self.synthetic else "real",
            "robot_schema": self.robot_schema,
            "mock_label": self.mock_label,
            "com_proxy": self.com_proxy,
        }
        if self.synthetic:
            out["n_samples"] = self._n_samples
            out["action_width"] = self.action_dim
            return out
        state = self._real
        if state is None or state.skeleton_reason is not None:
            out["n_samples"] = None
            out["skeleton_reason"] = (
                state.skeleton_reason
                if state is not None
                else "real-mode state not built"
            )
            out["warnings"] = list(state.warnings) if state is not None else []
            return out
        out.update(
            {
                "n_samples": self._n_samples,
                "n_episodes": len(state.entries),
                # F1 episode-selection state（誠實回報：过滤參數＋選後集數；
                # 过滤計數明細在 warnings）。
                "episode_filter": {
                    "task_filter": self._task_filter,
                    "category_filter": self._category_filter,
                    "max_episodes_per_task": self._max_episodes_per_task,
                },
                "total_frames": sum(e.n_frames for e in state.entries),
                "fps": state.fps,
                "video_key": state.video_key,
                "image_hw": list(state.expected_hw) if state.expected_hw else None,
                "action_width": self.action_dim,
                "proprio_dims": {
                    "joints_pos": G1_STATE_DIM,
                    "joints_vel": G1_STATE_DIM,
                    "base_pose": G1_BASE_POSE_DIM,
                    "com": COM_DIM,
                },
                "warnings": list(state.warnings),
                "derived_fields": {
                    "joints_vel": (
                        "backward finite difference of observation.state within "
                        "the episode (first frame zeros; per-frame delta @ fps) "
                        "— DERIVED, not measured"
                    ),
                    "base_pose": (
                        "concat(root_orientation[4], projected_gravity[3]) — "
                        "7-dim proxy for base pose (not the synthetic 6-dim "
                        "pos+rpy)"
                    ),
                    "com": (
                        "zeros(3) placeholder (com_proxy=True) — kinematic CoM "
                        "derivation out of pilot scope"
                    ),
                    "scene_id": (
                        "episodes.jsonl scene field when present, else "
                        "episode-index-derived proxy (scene_epNNNN)"
                    ),
                    "subgoal_annotations": (
                        "None — the release carries no sub-task labels "
                        "(Long-Horizon subgoal timestamps: R3 follow-up)"
                    ),
                },
            }
        )
        return out

    # -- HF datasets 存储层 ---------------------------------------------------

    @property
    def hf_dataset(self) -> HFDataset:
        """The underlying canonical ``datasets.Dataset`` (INTERFACES §7.1).

        Raises:
            RuntimeError: real mode（延遲串流；無 HF dataset 物料化）。
        """
        if self._hf is None:
            raise RuntimeError(
                ".hf_dataset is not available in real mode: real mode streams "
                "rows lazily (per-episode parquet LRU + on-demand video "
                "decode) and never materializes an HF dataset (memory guard, "
                "INTERFACES §7.1). Use load_locoman(root=...) for a tabular "
                "raw-column HF view, or synthetic=True for the HF-backed MOCK "
                "dataset."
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
        # 存储的 dataset 必為 synthetic（real mode 永不物料化 HF dataset）——
        # real-mode 串流狀態由此路径不存在（文件化設計決策）。
        obj.robot_schema = "canonical29"
        obj.com_proxy = False
        obj._real = None
        n = hf.num_rows
        if obj.max_samples is not None:
            n = min(n, obj.max_samples)
        obj._n_samples = n
        return obj

    # -- mapping helpers ---------------------------------------------------

    @property
    def action_dim(self) -> int:
        """Action width per schema.

        Real/G1 mode → 66（motion_token 64 + 2 hand-close，VERIFIED
        2026-12-24；``locoman_binary_hand`` 不影響）。Synthetic → 78
        （64 SONIC + 14 finger）或 66（``locoman_binary_hand``，§4.1）。
        """
        if not self.synthetic:
            return G1_ACTION_DIM
        return SONIC_DIM + (BINARY_HAND_DIM if self.locoman_binary_hand else FINGER_DIM)

    # -- container protocol --------------------------------------------------

    def _real_access_reason(self) -> Optional[str]:
        """Skeleton 降級原因（可用時回傳 ``None``）。"""
        state = self._real
        if state is None:
            return "real-mode state not built"
        return state.skeleton_reason

    def __len__(self) -> int:
        if self.synthetic:
            return self._n_samples
        reason = self._real_access_reason()
        if reason is not None:
            raise NotImplementedError(f"{_REAL_DECODE_MSG}\nRecorded reason: {reason}")
        return self._n_samples

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if not self.synthetic:
            reason = self._real_access_reason()
            if reason is not None:
                raise NotImplementedError(f"{_REAL_DECODE_MSG}\nRecorded reason: {reason}")
            return self._real_getitem(int(index))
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