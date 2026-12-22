"""Human egocentric video dataset + latent-action pseudo-labels (proposal §7 Stage B; plan P5.4).

Stage B learns *latent actions* from unlabeled human video via inverse
dynamics in the frozen V-JEPA 2.1 patch-latent space (§7 Stage B, N8/G6),
then aligns them to the SONIC whole-body token interface (§4.1). This module
provides the data-side pieces:

* :class:`HumanVideoDataset` — egocentric clip loader (real videos need the
  server-side decode stack; ``synthetic=True`` gives deterministic MOCK
  clips — MOCK — pipeline check only, not research results).
* :func:`latent_action_pseudo_labels` — JEPA-space inverse-dynamics utility
  producing pseudo action labels between consecutive latents ``z_t`` /
  ``z_next`` (the training head itself lives in ``training/stage_b``).

Pure numpy/stdlib only: no torch import at module level (INTERFACES §0.3);
the ``encoder`` argument is duck-typed (anything callable on latents, or
``None`` → raw delta).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

__all__ = ["HumanVideoDataset", "latent_action_pseudo_labels"]

MOCK_LABEL = "MOCK — pipeline check only, not research results"

SYNTH_SEED = 20261223  # distinct from LocoMan synthetic seed
DEFAULT_IMAGE_H = 224
DEFAULT_IMAGE_W = 224


class HumanVideoDataset:
    """Egocentric human-video clip dataset (proposal §7 Stage B; plan P5.4).

    Synthetic mode (``synthetic=True``) generates deterministic MOCK clips
    for local pipeline checks — MOCK — pipeline check only, not research
    results. Per-clip RNG is seeded from ``(SYNTH_SEED, clip_index)``, so
    samples are identical across runs and independent of access order.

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
            self.root = None
        else:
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

        rng = np.random.default_rng(np.random.SeedSequence(entropy=[SYNTH_SEED, i]))
        # MOCK frames: uniform noise placeholders (not naturalistic video).
        frames = rng.integers(
            0, 256, size=(self.T, 3, self.image_height, self.image_width), dtype=np.uint8
        )
        timestamps = (np.arange(self.T) * self.frame_stride / self.fps).astype(
            np.float64
        )
        return {
            "frames": frames,
            "video_id": f"synth_clip_{i:04d}",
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