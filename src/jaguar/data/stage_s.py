"""Stage S pipeline orchestration (proposal §7 Stage S).

Wires the pieces: LocoMan dataset → frozen-encoder latents → change-point
segmentation → :class:`ReferenceBank` build → held-out split → QC sheet
export. This module is pure orchestration — the heavy lifting lives in
``segmentation.py`` / ``reference_bank.py`` / ``locoman_dataset.py``
(lazy imports; torch is only needed for encoding, which is server-side).

Honest note (§7 Stage S): automatic segmentation is the weakest link — the
QC sheet (κ≥0.7 protocol) is the guard; on failure fall back to the
human-annotated subset (500 trajectories).
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

__all__ = ["build_reference_bank_from_dataset", "save_stage_s_outputs", "_to_numpy"]

MOCK_LABEL = "MOCK — pipeline check only, not research results"


def _to_numpy(z: Any, dtype: Any = np.float64) -> np.ndarray:
    """Convert torch tensors (or array-likes) to numpy with the given dtype.

    Args:
        z: Tensor or ndarray from an encoder.
        dtype: Target numpy dtype (default float64 — backward-compatible for
            all existing consumers). Stage S passes **float32**: the encoder
            outputs fp32, so an fp64 cast adds zero information while doubling
            z_streams memory (~355→~178 GB at 350 eps); segmentation
            upcasts to fp64 internally (segmentation.py L52), so its math
            stays bit-identical (2026-12-25 silent-death diagnosis).

    Returns:
        Numpy array view/copy.
    """
    if hasattr(z, "detach"):
        return z.detach().cpu().numpy().astype(dtype)
    return np.asarray(z, dtype=dtype)


def _csv_int_list(value):
    """Comma-separated int string → list[int]; None/empty/"null" → None (F1)."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in ("none", "null"):
        return None
    return [int(part) for part in text.split(",") if part.strip()]


def _csv_str_list(value):
    """Comma-separated string → list[str]; None/empty/"null" → None (F1)."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in ("none", "null"):
        return None
    return [part.strip() for part in text.split(",") if part.strip()]


def _optional_int(value):
    """None/empty/"null" → None; else int(value) (F1)."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in ("none", "null"):
        return None
    return int(text)


def build_reference_bank_from_dataset(
    cfg: Any,
    encoder: Optional[Any] = None,
    vlm_namer: Optional[Callable[[np.ndarray, str], str]] = None,
    dataset: Optional[Any] = None,
    max_trajs: Optional[int] = None,
    encode_chunk: int = 64,
) -> dict:
    """Run the full Stage S pipeline over a LocoMan dataset.

    Args:
        cfg: Merged config (keys: ``data.*``, ``representation.*``,
            ``segmentation.*``, ``reference_bank.*`` — see configs/stage_s.yaml).
        encoder: Duck-typed encoder exposing ``.encode((B,3,H,W))``; built
            from config when ``None`` (torch required for the real/mock
            V-JEPA wrapper).
        vlm_namer: ``(segment_latents, instruction) -> subtask text``;
            ``None`` → built from ``stage_s.vlm_namer.*`` (endpoint
            configured?); no endpoint → deterministic template fallback.
            Legacy 2-arg hooks keep working; namers with ``name_segment``
            get keyframe naming (E3).
        dataset: Pre-built :class:`LocoManDataset`; built from config when
            ``None``.
        max_trajs: Cap on trajectories processed (None = all).
        encode_chunk: Frames per encoder call (memory guard).

    Returns:
        Dict with ``bank``, ``train``, ``heldout`` (ReferenceBanks), ``qc``
        (list of QC sheet entries), ``n_trajectories``, ``n_segments``,
        ``encoder_mock``, ``vlm_naming`` (enabled/named/failed counts).
    """
    from jaguar.data.locoman_dataset import LocoManDataset, LocoManTaskRegistry
    from jaguar.data.reference_bank import ReferenceBank
    from jaguar.data.segmentation import segment_trajectories

    if dataset is None:
        dataset = LocoManDataset(
            root=cfg.get("data.root"),
            registry=LocoManTaskRegistry(),
            synthetic=bool(cfg.get("data.synthetic", False)),
            locoman_binary_hand=bool(cfg.get("data.locoman_binary_hand", False)),
            # F1 episode selection（36-task 子集／分層抽樣／每任務上限；
            # None → 全量）。RAM-aware cap：z_streams 全量驻留内存
            # （~1.05MB/frame fp32），全量 1000 eps ≈ 410GB——pilot 用
            # max_episodes_per_task 控制（streaming 重构為後續項）。
            task_filter=_csv_int_list(cfg.get("data.task_filter")),
            category_filter=_csv_str_list(cfg.get("data.category_filter")),
            max_episodes_per_task=_optional_int(
                cfg.get("data.max_episodes_per_task")
            ),
        )
    if encoder is None:
        from jaguar.representation import VJEPAEncoder

        encoder = VJEPAEncoder(
            weights_path=cfg.get("representation.weights_path"),
            variant=cfg.get("representation.encoder_variant", "vitl"),
            resolution=int(cfg.get("representation.resolution", 384)),
            views=int(cfg.get("representation.views", 1)),
            mock=bool(cfg.get("representation.mock", False)),
            seed=int(cfg.get("representation.seed", 0)),
        )

    # Sub-task naming (E3): endpoint configured → OpenAI-compatible VLM
    # namer (stage_s.vlm_namer.*); not configured → None → template fallback.
    if vlm_namer is None:
        from jaguar.data.vlm_namer import build_vlm_namer_from_cfg

        vlm_namer = build_vlm_namer_from_cfg(cfg)

    # Group sample indices by trajectory (first-appearance order).
    # Fast path: trajectory_index_groups() is decode-free (real-mode
    # cum_offsets — R6 pilot)；duck-typed fallback otherwise.
    fast = getattr(dataset, "trajectory_index_groups", None)
    if callable(fast):
        traj_indices: dict[str, list[int]] = {
            str(k): list(v) for k, v in fast().items()
        }
    else:
        traj_indices = {}
        for i in range(len(dataset)):
            sample = dataset[i]
            traj_indices.setdefault(sample["trajectory_id"], []).append(i)
    traj_ids = list(traj_indices.keys())
    if max_trajs is not None:
        traj_ids = traj_ids[:max_trajs]

    seg_kwargs = dict(
        method=cfg.get("segmentation.method", "cusum"),
        min_seg=int(cfg.get("segmentation.min_seg", 8)),
        threshold_scale=float(cfg.get("segmentation.threshold_scale", 4.0)),
        slack_scale=float(cfg.get("segmentation.slack_scale", 1.0)),
        window=int(cfg.get("segmentation.window", 30)),
    )

    z_streams: dict[str, np.ndarray] = {}
    segments: dict[str, list[tuple[int, int]]] = {}
    metas: dict[str, dict] = {}
    # named_texts: VLM keyframe naming results (E3); ReferenceBank consumes.
    # Legacy 2-arg hooks (no name_segment) keep flowing through build()'s
    # vlm_namer parameter untouched.
    _frame_namer = vlm_namer if hasattr(vlm_namer, "name_segment") else None
    named_texts: dict[tuple[str, int, int], str] = {}
    vlm_stats = {"enabled": _frame_namer is not None, "named": 0, "failed": 0}
    #  lazily import torch: the module stays torch-free at import time
    #  (INTERFACES §0.3); the encode path needs torch for real/mock V-JEPA
    #  wrappers, duck-typed numpy encoders still work when torch is absent.
    try:
        import torch as _torch
    except ImportError:
        _torch = None
    #  Real data + ViT-L encode is too slow on CPU → GPU when available
    #  (only for the internally built encoder; passed-in encoders are the
    #  caller's device responsibility — R6 pilot. hasattr guards keep
    #  duck-typed numpy fakes working on GPU machines).
    if (
        _torch is not None
        and encoder is not None
        and hasattr(encoder, "to")
        and _torch.cuda.is_available()
    ):
        encoder.to(_torch.device("cuda"))
    # -- GPU-utilization 优化（2026-12-25 使用者指示）----------------------------
    # (1) 快速解碼：``dataset.anchor_frames_for_indices``——每 episode 一次
    #     av.open＋一遍順序解碼（vs per-sample open+seek；輸出 bit-identical、
    #     fixture-tested）。Fallback：per-sample 路徑（synthetic/duck-typed
    #     fakes raise NotImplementedError → one-strike 安全降級）。
    # (2) Prefetch：2-worker pool 解碼 k+1（av 在 libavcodec 內釋放 GIL），
    #     與 k 的 GPU encode 重疊。
    # (3) VLM naming：4-worker pool（endpoint 16 slots）；關鍵幀 **copy**
    #     （view 會讓每-trajectory frame stack 被 future 引用至收集時——
    #     350 eps 下 ~124GB 風險）；結果 loop 後收集（誠實 named/failed）。
    _fast_decode = hasattr(dataset, "anchor_frames_for_indices")
    _decode_pool = ThreadPoolExecutor(max_workers=2) if _fast_decode else None
    _name_pool = (
        ThreadPoolExecutor(max_workers=4) if _frame_namer is not None else None
    )
    _decode_futures: dict = {}
    _name_futures: dict = {}
    try:
        for k, tid in enumerate(traj_ids):
            idxs = sorted(traj_indices[tid])
            first = dataset[idxs[0]]
            metas[tid] = {
                "task_id": first["task_id"],
                "scene_id": first["scene_id"],
                "instruction": first["language"],
            }
            frames = None
            if _fast_decode and _decode_pool is not None:
                try:
                    if tid in _decode_futures:
                        frames = _decode_futures.pop(tid).result()
                    else:
                        frames = dataset.anchor_frames_for_indices(idxs)
                except (
                    NotImplementedError,
                    RuntimeError,
                    ValueError,
                    FileNotFoundError,
                ):
                    frames = None  # 降級 per-sample 路徑（誠實失敗）
                    _fast_decode = False
                if _fast_decode and k + 1 < len(traj_ids):
                    nxt = traj_ids[k + 1]
                    _decode_futures[nxt] = _decode_pool.submit(
                        dataset.anchor_frames_for_indices,
                        sorted(traj_indices[nxt]),
                    )
            if frames is None:
                frames = np.stack([dataset[i]["image"] for i in idxs])  # (T,3,H,W) uint8
            latents = []
            for start in range(0, frames.shape[0], encode_chunk):
                chunk = frames[start : start + encode_chunk]
                if _torch is not None:
                    batch = _torch.as_tensor(chunk, dtype=_torch.float32).div_(255.0)
                    dev = getattr(encoder, "device", None)  # duck-typed fakes lack it
                    if dev is not None:
                        batch = batch.to(dev)
                else:
                    batch = chunk.astype(np.float32) / 255.0
                # fp32 storage (2026-12-25): encoder outputs fp32 — fp64 cast
                # doubled z_streams memory for zero information (~355 GB at
                # 350 eps; the run died silently near peak). Segmentation
                # upcasts to fp64 internally → bit-identical math.
                latents.append(_to_numpy(encoder.encode(batch), dtype=np.float32))
            z = np.concatenate(latents, axis=0)  # (T,P,d)
            z_streams[tid] = z
            segs = segment_trajectories(z, **seg_kwargs)
            segments[tid] = [(s.start, s.end) for s in segs]
            # 進度心跳（2026-12-25：静默 loop 使近peak死亡无法定位——現在
            # 每 25 trajs 記一行位置）。
            if (k + 1) % 25 == 0 or k + 1 == len(traj_ids):
                print(
                    f"[stage_s] {k + 1}/{len(traj_ids)} trajectories encoded",
                    flush=True,
                )
            # VLM naming (E3): 3 keyframes per segment (start/middle/end);
            # failure → template fallback + count (honest — summary/QC guard).
            if _frame_namer is not None:
                instruction = metas[tid]["instruction"]
                for i, (s, e) in enumerate(segments[tid]):
                    kf = sorted(
                        {
                            max(s, 0),
                            (s + e) // 2,
                            min(max(e - 1, s), frames.shape[0] - 1),
                        }
                    )
                    if _name_pool is not None:
                        kf_frames = [np.ascontiguousarray(frames[j]) for j in kf]
                        _name_futures[(tid, s, e)] = _name_pool.submit(
                            _frame_namer.name_segment,
                            kf_frames,
                            instruction=instruction,
                            trajectory_id=tid,
                            start=s,
                            end=e,
                            segment_index=i,
                        )
                    else:
                        try:
                            text = _frame_namer.name_segment(
                                [frames[j] for j in kf],
                                instruction=instruction,
                                trajectory_id=tid,
                                start=s,
                                end=e,
                                segment_index=i,
                            )
                            named_texts[(tid, s, e)] = text
                            vlm_stats["named"] += 1
                        except Exception:  # noqa: BLE001 — naming failure degrades to template, counted
                            vlm_stats["failed"] += 1
        # 收集并行 naming 結果（誠實計數；缺 key 由 ReferenceBank.build
        # 模板 fallback）。
        for key, fut in _name_futures.items():
            try:
                named_texts[key] = fut.result()
                vlm_stats["named"] += 1
            except Exception:  # noqa: BLE001 — naming failure degrades to template, counted
                vlm_stats["failed"] += 1
    finally:
        if _decode_pool is not None:
            for fut in _decode_futures.values():
                fut.cancel()
            _decode_pool.shutdown(wait=False)
        if _name_pool is not None:
            _name_pool.shutdown(wait=True)

    bank = ReferenceBank.build(
        z_streams, segments, metas, vlm_namer=vlm_namer, named_texts=named_texts
    )
    stratify = tuple(cfg.get("reference_bank.stratify", ["task_id"]))
    train_bank, heldout_bank = bank.held_out_split(
        frac=float(cfg.get("reference_bank.held_out_frac", 0.1)),
        stratify=stratify,
        seed=int(cfg.get("reference_bank.seed", 0)),
    )
    qc = bank.qc_sample(
        n=int(cfg.get("reference_bank.qc_n", 200)),
        seed=int(cfg.get("reference_bank.seed", 0)),
    )
    return {
        "bank": bank,
        "train": train_bank,
        "heldout": heldout_bank,
        "qc": qc,
        "n_trajectories": len(z_streams),
        "n_segments": len(bank),
        "encoder_mock": bool(getattr(encoder, "is_mock", False)),
        "vlm_naming": vlm_stats,
    }


def save_stage_s_outputs(result: dict, out_dir: str | Path) -> dict:
    """Persist Stage S outputs (bank HF datasets dirs + QC json + summary).

    W4/P10.6（INTERFACES §7.3）：reference bank 改存 HuggingFace
    ``datasets`` 目錄（``save_to_disk``），``.npz`` 格式退役；qc_sheet.json
    與 stage_s_summary.json 不變。

    Args:
        result: Output of :func:`build_reference_bank_from_dataset`.
        out_dir: Destination directory (created).

    Returns:
        Dict of written paths（bank 三筆為 HF 目錄路徑）。
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mock = bool(result.get("encoder_mock", False))
    paths = {
        "bank": out / "reference_bank",
        "train": out / "reference_bank_train",
        "heldout": out / "reference_bank_heldout",
        "qc": out / "qc_sheet.json",
        "summary": out / "stage_s_summary.json",
    }
    # mock encoder 产出標 MOCK（INTERFACES §7.4）；held-out 可能為空 list。
    result["bank"].save(paths["bank"], mock=mock)
    result["train"].save(paths["train"], mock=mock)
    result["heldout"].save(paths["heldout"], mock=mock)
    with open(paths["qc"], "w", encoding="utf-8") as fh:
        json.dump(result["qc"], fh, ensure_ascii=False, indent=2)
    summary = {
        "n_trajectories": result["n_trajectories"],
        "n_segments": result["n_segments"],
        "encoder_mock": result["encoder_mock"],
        "qc_protocol": "2 annotators; boundary P/R + text correctness; kappa >= 0.7",
        "storage": "huggingface datasets (save_to_disk; npz retired, W4/P10.6)",
    }
    if "vlm_naming" in result:
        summary["vlm_naming"] = result["vlm_naming"]
    if result["encoder_mock"]:
        summary["label"] = MOCK_LABEL
    with open(paths["summary"], "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    return {k: str(v) for k, v in paths.items()}
