"""Human egocentric video dataset + latent-action pseudo-labels (proposal §7 Stage B; plan P5.4/P10.5).

Stage B learns *latent actions* from unlabeled human video via inverse
dynamics in the frozen V-JEPA 2.1 patch-latent space (§7 Stage B, N8/G6),
then aligns them to the SONIC whole-body token interface (§4.1). This module
provides the data-side pieces:

* :class:`HumanVideoDataset` — egocentric clip loader. W4 重構（INTERFACES
  §7.2）：存储层为 HuggingFace ``datasets`` 格式——clip 级 rows
  （``video_id``/``timestamps``/``frames``）。real videos need the
  server-side decode stack; ``synthetic=True`` gives deterministic MOCK
  clips — MOCK — pipeline check only, not research results.
* :func:`latent_action_pseudo_labels` — JEPA-space inverse-dynamics utility
  producing pseudo action labels between consecutive latents ``z_t`` /
  ``z_next`` (the training head itself lives in ``training/stage_b``)。
  接口不变（numpy in/out，INTERFACES §7.2）。

Frames 存储格式（本机实测决策，datasets 5.2.0 + pillow 13.0.0，2026-12-24）：

* **选用** ``Sequence(Image())``（PIL/PNG 逐帧存储）：实测 encode/decode
  round-trip 无损（uint8 逐位一致），且与 LocoMan 的 ``image`` 栏位同为
  ``Image()`` 家族——解码语义一致、无 shape 栏位冗余。
* 候选方案「nested uint8 Sequence＋shape 栏位」在 datasets 5.2.0 实测
  **失败**（``Dataset.from_list`` 对嵌套 list 报
  ``TypeError: int() argument ... not 'list'``），故弃用。

``__getitem__`` 回传旧版 numpy 契约（INTERFACES §4.11 保留）：
``{"frames": (T,3,H,W) uint8, "video_id": str, "timestamps": (T,) float64}``
——PIL (H,W,C) → np → stack → CHW transpose。

Real mode（视频解码）维持 server TODO；synthetic mode 建真
``datasets.Dataset``（MOCK，标在 ``info.description``）。

Pure numpy/stdlib + datasets/pillow only: no torch import at module level
(INTERFACES §0.3/§7.4); the ``encoder`` argument is duck-typed (anything
callable on latents, or ``None`` → raw delta).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import datasets
import numpy as np
from datasets import Dataset as HFDataset

__all__ = [
    "HumanVideoDataset",
    "human_video_features",
    "build_synthetic_human_video",
    "latent_action_pseudo_labels",
]

MOCK_LABEL = "MOCK — pipeline check only, not research results"

SYNTH_SEED = 20261223  # distinct from LocoMan synthetic seed
DEFAULT_IMAGE_H = 224
DEFAULT_IMAGE_W = 224

# Canonical clip 级栏位（human_video_features 的 keys；wrapper 契约对账用）。
_CANONICAL_COLUMNS = ("video_id", "timestamps", "frames")


# --------------------------------------------------------------------------
# Canonical HF datasets Features + synthetic builder（INTERFACES §7.2）
# --------------------------------------------------------------------------


def human_video_features() -> datasets.Features:
    """Canonical human-video clip-level Features（INTERFACES §7.2）.

    存储格式决策（模块 docstring 有完整实测记录）：frames 用
    ``Sequence(Image())``（datasets 5.2.0 实测无损；nested uint8
    Sequence 方案实测失败）。timestamps 为 clip-relative 秒
    （float64，k·frame_stride/fps）。

    Returns:
        :class:`datasets.Features`：``video_id`` string、
        ``timestamps`` Sequence(float64)、``frames`` Sequence(Image())。
    """
    return datasets.Features(
        {
            "video_id": datasets.Value("string"),
            "timestamps": datasets.Sequence(datasets.Value("float64")),
            "frames": datasets.Sequence(datasets.Image()),
        }
    )


def build_synthetic_human_video(
    num_samples: int = 64,
    T: int = 8,
    frame_stride: int = 2,
    fps: float = 30.0,
    image_height: int = DEFAULT_IMAGE_H,
    image_width: int = DEFAULT_IMAGE_W,
    seed: int = SYNTH_SEED,
) -> HFDataset:
    """Deterministic synthetic human-video ``datasets.Dataset``（MOCK）.

    Per-clip RNG is seeded from ``(seed, clip_index)``（SeedSequence），與
    重构前 wrapper 生成逻辑同一派生规则——样本数值跨运行/跨版本一致。
    MOCK 标注写在 ``dataset.info.description``（INTERFACES §7.4）。

    Args:
        num_samples: clip 数。
        T: 每 clip 帧数。
        frame_stride: clip 内取样 stride。
        fps: timestamp 基准率（Hz）。
        image_height: 帧高（默认 224）。
        image_width: 帧宽（默认 224）。
        seed: 基础 seed。

    Returns:
        :class:`datasets.Dataset`，features＝:func:`human_video_features`，
        ``info.description``＝MOCK_LABEL。

    Raises:
        ValueError: 参数非法（num_samples/T/frame_stride/fps/尺寸）。
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    if frame_stride < 1:
        raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")
    if T < 2:
        raise ValueError(f"T must be >= 2, got {T}")
    if image_height < 1 or image_width < 1:
        raise ValueError(
            f"image_height/image_width must be >= 1, got "
            f"({image_height}, {image_width})"
        )
    if not fps > 0:
        raise ValueError(f"fps must be > 0, got {fps}")

    rows: List[Dict[str, Any]] = []
    for i in range(int(num_samples)):
        rng = np.random.default_rng(np.random.SeedSequence(entropy=[seed, i]))
        # MOCK frames: uniform noise placeholders (not naturalistic video).
        # 生成順序維持旧版 (T, 3, H, W) CHW 流 → transpose 成 HWC 存储，
        # 令 wrapper 解碼回 CHW 後數值與重构前逐位一致。
        frames_chw = rng.integers(
            0, 256, size=(T, 3, image_height, image_width), dtype=np.uint8
        )
        frames_hwc = np.transpose(frames_chw, (0, 2, 3, 1))
        rows.append(
            {
                "video_id": f"synth_clip_{i:04d}",
                "timestamps": (np.arange(T) * frame_stride / fps).tolist(),
                "frames": [_pil_from_hwc(fr) for fr in frames_hwc],
            }
        )
    ds = HFDataset.from_list(rows, features=human_video_features())
    # MOCK 標注（INTERFACES §7.4）。
    ds.info.description = MOCK_LABEL
    ds.info.builder_name = "jaguar.data.human_video.build_synthetic_human_video"
    return ds


def _pil_from_hwc(frame_hwc: np.ndarray) -> Any:
    """(H, W, 3) uint8 → PIL RGB image（HF ``Image()`` 存储用）。"""
    from PIL import Image as PILImage

    return PILImage.fromarray(frame_hwc, mode="RGB")


class HumanVideoDataset:
    """Egocentric human-video clip dataset (proposal §7 Stage B; plan P5.4/P10.5).

    W4 重構後＝HF ``datasets.Dataset`` 的薄 wrapper：存储层为 clip 级 rows
    （:func:`human_video_features`；frames＝``Sequence(Image())``），
    ``__getitem__`` 回传**原有 numpy 契约**（INTERFACES §4.11 保留）：
    ``{"frames": (T, 3, H, W) uint8, "video_id": str,
    "timestamps": (T,) float64}``。

    Synthetic mode (``synthetic=True``) builds a real
    :func:`build_synthetic_human_video` ``datasets.Dataset`` of deterministic
    MOCK clips — MOCK — pipeline check only, not research results. Per-clip
    RNG is seeded from ``(SYNTH_SEED, clip_index)``, so samples are identical
    across runs and independent of access order.

    Real mode (``synthetic=False``) validates the root layout and raises
    ``NotImplementedError`` on access: video decoding (mp4 → frames) and the
    egocentric-source manifest format are server-side concerns (analogous to
    Risk R3 for LocoMan — do not assume a schema without verification).

    Args:
        root: Dataset root directory (real mode only; ``None`` in synthetic).
        synthetic: Generate deterministic MOCK clips (local checks).
        num_samples: Number of clips (synthetic length; real length comes
            from the server-side manifest — TODO).
        frame_stride: Stride between sampled frames within a clip.
        T: Number of frames per clip.
        image_height: Clip frame height (default 224).
        image_width: Clip frame width (default 224).
        fps: Timestamp base rate in Hz (timestamps are clip-relative
            seconds: ``k * frame_stride / fps``).

    Raises:
        ValueError: Invalid arguments, or a real-mode root that is missing /
            not a directory / has an invalid manifest.
        FileNotFoundError: If a real-mode ``root`` does not exist.
    """

    def __init__(
        self,
        root: Optional[str] = None,
        synthetic: bool = False,
        num_samples: int = 64,
        frame_stride: int = 2,
        T: int = 8,
        image_height: int = DEFAULT_IMAGE_H,
        image_width: int = DEFAULT_IMAGE_W,
        fps: float = 30.0,
    ):
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")
        if frame_stride < 1:
            raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")
        if T < 2:
            raise ValueError(f"T must be >= 2, got {T}")
        if image_height < 1 or image_width < 1:
            raise ValueError(
                f"image_height/image_width must be >= 1, got "
                f"({image_height}, {image_width})"
            )
        if not fps > 0:
            raise ValueError(f"fps must be > 0, got {fps}")

        self.synthetic = bool(synthetic)
        self.num_samples = int(num_samples)
        self.frame_stride = int(frame_stride)
        self.T = int(T)
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.fps = float(fps)
        self.mock_label: Optional[str] = MOCK_LABEL if self.synthetic else None

        if self.synthetic:
            # HF datasets 存储层（确定性 MOCK；MOCK 标在 info.description）。
            self._hf = build_synthetic_human_video(
                num_samples=self.num_samples,
                T=self.T,
                frame_stride=self.frame_stride,
                fps=self.fps,
                image_height=self.image_height,
                image_width=self.image_width,
                seed=SYNTH_SEED,
            )
            self.root = None
        else:
            self._hf = None
            if root is None:
                raise ValueError(
                    "root is required unless synthetic=True "
                    "(synthetic mode generates MOCK smoke clips)"
                )
            root_path = Path(root)
            if not root_path.exists():
                raise FileNotFoundError(f"human-video root not found: {root_path}")
            if not root_path.is_dir():
                raise ValueError(f"human-video root must be a directory: {root_path}")
            # Expected layout: root/meta/manifest.json (JSON list of clips) +
            # root/videos/** (mp4 files). TODO: the egocentric-source schema
            # must be verified server-side (analogous to Risk R3 for LocoMan);
            # do not assume this manifest format without checking.
            manifest_path = root_path / "meta" / "manifest.json"
            if not manifest_path.is_file():
                raise ValueError(
                    f"missing clip manifest {manifest_path}: expected a JSON "
                    "list of {'video_id', 'path', 'fps', 'start_frame', "
                    "'n_frames'} entries (schema unverified — TODO)"
                )
            try:
                entries = json.loads(manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"manifest {manifest_path} is not valid JSON: {exc}"
                ) from exc
            if not isinstance(entries, list) or not entries:
                raise ValueError(
                    f"manifest {manifest_path} must be a non-empty JSON list"
                )
            for j, entry in enumerate(entries):
                if not isinstance(entry, dict):
                    raise ValueError(f"manifest entry {j} is not an object")
                for key in ("video_id", "path", "fps", "start_frame", "n_frames"):
                    if key not in entry:
                        raise ValueError(f"manifest entry {j} missing key '{key}'")
            if len(entries) < num_samples:
                raise ValueError(
                    f"manifest has {len(entries)} clips < num_samples="
                    f"{num_samples}"
                )
            self.root = str(root_path)

    # -- HF datasets 存储层 ---------------------------------------------------

    @property
    def hf_dataset(self) -> HFDataset:
        """The underlying canonical ``datasets.Dataset`` (INTERFACES §7.2).

        Raises:
            RuntimeError: 若为 real mode（解码栈 server-side TODO）。
        """
        if self._hf is None:
            raise RuntimeError(
                ".hf_dataset is not available in real mode (the video decode "
                "stack is server-side, schema unverified TODO); use "
                "synthetic=True for local pipeline checks."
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
        frame_stride: int = 2,
        fps: float = 30.0,
        **kwargs: Any,
    ) -> "HumanVideoDataset":
        """Rebuild a wrapper around a previously saved HF dataset.

        ``T``/``image_height``/``image_width``/``num_samples`` 由存储的
        dataset 推断（frames 长度/形状/列数）；``frame_stride``/``fps``
        仅影响 timestamp 语义记录，需与产生端一致。

        Args:
            path: ``save_to_disk`` 产出的目录。
            frame_stride: 记录用 stride（默认 2）。
            fps: timestamp 基准率（默认 30.0）。
            **kwargs: 接受并忽略额外参数（向前兼容）。

        Returns:
            重建的 :class:`HumanVideoDataset` wrapper。

        Raises:
            FileNotFoundError: 目录不存在。
            ValueError: 存储的栏位与 canonical schema 不符。
        """
        path_obj = Path(path)
        if not path_obj.exists():
            raise FileNotFoundError(f"dataset path not found: {path_obj}")
        hf = HFDataset.load_from_disk(str(path_obj))
        missing = [k for k in _CANONICAL_COLUMNS if k not in hf.column_names]
        if missing:
            raise ValueError(
                f"saved dataset at {path} is missing canonical human-video "
                f"columns {missing} (observed: {hf.column_names})"
            )
        obj = cls.__new__(cls)
        desc = hf.info.description or ""
        obj.mock_label = desc if "MOCK" in desc else None
        obj.synthetic = obj.mock_label is not None
        obj._hf = hf
        obj.num_samples = hf.num_rows
        obj.frame_stride = int(frame_stride)
        obj.fps = float(fps)
        first = hf[0]
        obj.T = len(first["frames"])
        h, w = np.asarray(first["frames"][0]).shape[:2]
        obj.image_height = int(h)
        obj.image_width = int(w)
        obj.root = None
        return obj

    # -- container protocol --------------------------------------------------

    def __len__(self) -> int:
        # Length is the requested clip count in both modes; in real mode it
        # is validated against the manifest at construction. Frame decoding
        # (``__getitem__``) remains server-side.
        return self.num_samples

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Return one clip.

        Args:
            index: Clip index in ``[0, len(self))`` (negatives allowed).

        Returns:
            ``{"frames": (T, 3, H, W) uint8, "video_id": str,
            "timestamps": (T,) float64}`` — timestamps are clip-relative
            seconds ``k * frame_stride / fps``.

        Raises:
            IndexError: If ``index`` is out of range.
            NotImplementedError: In real mode (decode stack is server-side).
        """
        if not self.synthetic:
            raise NotImplementedError(
                "Real video decoding is not implemented: the decode stack "
                "(mp4 reader + manifest) is a server-side concern with an "
                "unverified schema (TODO). Use synthetic=True for local "
                "checks (MOCK — pipeline check only, not research results)."
            )
        n = self.num_samples
        i = int(index)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f"index {index} out of range for {n} clips")
        return _hf_row_to_clip(self._hf[i])


def _hf_row_to_clip(row: Dict[str, Any]) -> Dict[str, Any]:
    """Convert one canonical HF row to the legacy numpy clip contract.

    契约转换（INTERFACES §4.11 保留）：frames（PIL HWC 序列）→
    ``np.stack`` → transpose (0, 2, 3, 1) → ``(T, 3, H, W)`` uint8；
    timestamps → float64 ndarray；video_id 原样 str。

    Args:
        row: ``datasets.Dataset`` 的一列 row（decode=True 形态）。

    Returns:
        旧版 numpy clip dict（training/stage_b 消费者契约不变）。
    """
    frames = np.stack([np.asarray(f) for f in row["frames"]])  # (T, H, W, C)
    frames = np.transpose(frames, (0, 3, 1, 2)).astype(np.uint8)  # (T, 3, H, W)
    timestamps = np.asarray(row["timestamps"], dtype=np.float64)
    return {
        "frames": frames,
        "video_id": str(row["video_id"]),
        "timestamps": timestamps,
    }


def latent_action_pseudo_labels(
    encoder: Optional[Callable[[np.ndarray], np.ndarray]],
    z_t: np.ndarray,
    z_next: np.ndarray,
    codebook: Optional[np.ndarray] = None,
) -> np.ndarray:
    """JEPA-space inverse-dynamics pseudo labels (proposal §7 Stage B).

    Computes a pseudo "latent action" between consecutive frozen-encoder
    latents ``z_t`` and ``z_next`` (each ``(P, d)`` patch latents). The
    actual Stage B training head (VQ/continuous projection + SONIC alignment)
    lives in ``training/stage_b``; this is the data-side utility.
    接口不变：numpy in/out（INTERFACES §7.2）。

    Two modes (documented choice for the continuous case):

    * ``codebook=None`` — continuous delta projection. The per-patch delta
      ``z_next − z_t`` is passed through ``encoder`` if given (e.g. a learned
      projection or the raw latents), then **mean-pooled over patches** to a
      single ``(d,)`` vector. Choice rationale: Stage B aligns latent actions
      to SONIC's per-timestep token interface (§4.1), which is a single
      vector per step, so pooling matches the downstream token granularity;
      per-patch deltas are preserved by callers that need spatial detail.
    * ``codebook`` given — nearest-neighbor VQ assignment: the pooled delta
      is quantized to the closest codebook row (L2, numpy argmin over
      ``(K, d)`` codebook), returning the integer code index.

    Args:
        encoder: Duck-typed callable mapping latents ``(…, P, d) -> (…, P, d')``
            (e.g. a projection head; the patch/batch layout must be kept), or
            ``None`` → use the raw delta ``z_next − z_t``.
        z_t: ``(P, d)`` or batched ``(B, P, d)`` latent(s) at step t.
        z_next: Same shape as ``z_t``; latent(s) at step t+1.
        codebook: ``(K, d)`` codebook for VQ mode, or ``None`` for the
            continuous mode.

    Returns:
        ``(d,)`` (or ``(B, d)``) float64 continuous pseudo-label
        (``codebook=None``), or ``()``-shaped (or ``(B,)``) int64 VQ code
        index (``codebook`` given).

    Raises:
        ValueError: If ``z_t``/``z_next`` shapes mismatch, are not 2-D/3-D,
            contain non-finite values, the encoder output layout is invalid,
            or the codebook shape/content is invalid.
        TypeError: If ``encoder`` is neither callable nor ``None``.
    """
    z_t = _to_float_array(z_t, "z_t")
    z_next = _to_float_array(z_next, "z_next")
    if z_t.ndim not in (2, 3):
        raise ValueError(
            f"z_t must be (P, d) or (B, P, d), got shape {z_t.shape}"
        )
    if z_t.shape != z_next.shape:
        raise ValueError(f"z_t/z_next shape mismatch: {z_t.shape} vs {z_next.shape}")
    if not (np.isfinite(z_t).all() and np.isfinite(z_next).all()):
        raise ValueError("z_t/z_next contain non-finite values")

    delta = z_next - z_t
    if encoder is not None:
        # Duck-typed: any callable, or an object exposing a callable
        # ``encode`` (INTERFACES §0.3 — no torch import).
        fn = getattr(encoder, "encode", None)
        if not callable(fn):
            fn = encoder if callable(encoder) else None
        if fn is None:
            raise TypeError(
                "encoder must be callable, expose a callable 'encode' "
                "method (duck-typed), or be None"
            )
        delta = _to_float_array(fn(delta), "encoder output")
        if delta.ndim != z_t.ndim or delta.shape[:-1] != z_t.shape[:-1]:
            raise ValueError(
                f"encoder output must keep the (batch, P) layout of the input "
                f"(feature dim may change): got {delta.shape} for {z_t.shape}"
            )

    # Documented choice (codebook=None): mean-pool the per-patch delta over
    # the patch axis → a single vector per timestep, matching SONIC's
    # per-timestep token granularity (§4.1, §7 Stage B).
    pooled = delta.mean(axis=-2)

    if codebook is None:
        return pooled

    codebook = _to_float_array(codebook, "codebook")
    if codebook.ndim != 2 or codebook.shape[0] < 1:
        raise ValueError(f"codebook must be (K>=1, d), got shape {codebook.shape}")
    if codebook.shape[1] != pooled.shape[-1]:
        raise ValueError(
            f"codebook dim {codebook.shape[1]} != pseudo-label dim "
            f"{pooled.shape[-1]}"
        )
    if not np.isfinite(codebook).all():
        raise ValueError("codebook contains non-finite values")
    # Nearest-neighbor VQ assignment (L2; numpy broadcasting/argmin — no
    # torch, cdist-style): (..., K) distances → argmin over codebook axis.
    dists = np.linalg.norm(pooled[..., None, :] - codebook, axis=-1)
    return np.asarray(np.argmin(dists, axis=-1), dtype=np.int64)


def _to_float_array(x: Any, name: str) -> np.ndarray:
    """Convert duck-typed input (numpy array or torch-like tensor) to float64.

    Torch tensors are detected via ``hasattr(x, "detach")`` and converted
    with ``.detach().cpu().numpy()`` (INTERFACES §0.3 — no torch import).

    Args:
        x: Input array-like.
        name: Argument name (for error messages).

    Returns:
        ``(…, d)`` float64 ndarray.

    Raises:
        ValueError: If ``x`` is not numeric.
    """
    if hasattr(x, "detach"):  # torch tensor duck type
        x = x.detach().cpu().numpy()
    arr = np.asarray(x)
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{name} must be numeric, got dtype {arr.dtype}")
    return arr.astype(np.float64)