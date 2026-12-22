"""Stage A — representation foundation: encoder domain-gap assessment.

Proposal §7 Stage A: 「不重預訓練。直接复用 V-JEPA 2.1（MIT）權重；若域差大,
用開源人類影片做轻量 adapter 適配」. This module implements the assessment
and the optional adaptation (plan P6.2):

* (a) **Domain-classifier probe** — a small classifier trained on *frozen*
  encoder features distinguishes robot close-up imagery from natural
  imagery. Low held-out accuracy (≈ majority baseline) means the frozen
  features are domain-agnostic → small domain gap; high accuracy means the
  domain is encoded in the features → adapter recommended.
* (b) **Feature separability** — pure-numpy distance statistics (between-
  vs within-domain mean pairwise L2 on pooled features) plus a
  leave-one-out nearest-centroid accuracy.
* (c) **Optional LoRA-level adapter** — a low-rank residual adapter on the
  frozen features, trained by moment-matching robot-domain statistics onto
  natural-domain statistics (documented 【目標】 heuristic — no threshold
  claims). Off by default (``stage_a.train_adapter=false``).
* (d) **DINOv3 backup switch test** — when
  ``representation.backup_encoder="dinov3"``, the same assessment runs on
  the backup encoder (§4.1 接口不變 swap) and is reported side-by-side.

Outputs: report JSON + metrics JSONL under ``training.output_dir``
(see :func:`jaguar.training.common.stage_report_path`); adapter weights via
:func:`jaguar.utils.save_checkpoint` when enabled.

Data honesty (plan P6.2 / Risk R3 analog): synthetic mode generates
deterministic MOCK placeholder domains (grayish low-contrast "robot" vs
full-range decorrelated "natural") — MOCK — pipeline check only, not
research results. Real two-domain image loading is a server-side TODO
(:func:`load_domain_images` raises ``NotImplementedError``; the decoder +
domain layout convention are unverified).

Torch discipline (INTERFACES §0.3): the module imports without torch. Pure
numpy logic (synthetic domains, separability, report assembly, config
parsing) is locally testable; encoder/probe/adapter training are
torch-gated (:class:`stage_a_run` raises ``ImportError`` without torch).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from jaguar.config import Config
from jaguar.training.common import (
    MOCK_LABEL,
    apply_overrides,
    stage_checkpoint_path,
    stage_metrics_path,
    stage_output_dir,
    stage_report_path,
)
from jaguar.utils import MetricsLogger, get_logger, save_checkpoint, set_seed

__all__ = [
    "DOMAIN_NATURAL",
    "DOMAIN_ROBOT",
    "DOMAIN_GAP_THRESHOLDS",
    "StageAConfig",
    "assemble_stage_a_report",
    "build_robot_adapter",
    "feature_separability_np",
    "generate_synthetic_domains",
    "load_domain_images",
    "nearest_centroid_accuracy_loo",
    "rank_auc_np",
    "read_stage_a_config",
    "stage_a_run",
    "train_domain_probe",
    "train_robot_adapter",
]

DOMAIN_ROBOT = "robot_closeup"
DOMAIN_NATURAL = "natural"
DOMAINS = (DOMAIN_ROBOT, DOMAIN_NATURAL)

# 【目標】占位門檻——pilot 校準前不得聲稱達成/未達成（INTERFACES §0.5 誠實紀律）。
# probe 准确率接近多數類基線 ⇒ 域差小；gap_ratio 高 ⇒ 兩域在凍結特徵空間可分。
DOMAIN_GAP_THRESHOLDS = {
    "probe_acc_max": 0.60,   # 【目標】probe val accuracy 上限（低於≈域差小）
    "gap_ratio_min": 1.20,   # 【目標】可分性 ratio 下限（高於≈域差大）
}


# -- pure numpy logic (torch-free; locally testable) --------------------------


def _as_config(cfg: Any) -> Config:
    """Coerce mapping/None to Config (local helper)."""
    return cfg if isinstance(cfg, Config) else Config(cfg or {})


def _json_default(obj: Any) -> Any:
    """Coerce numpy scalars/arrays for JSON serialization (report writer)."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _write_json(path: Path, obj: Any) -> None:
    """Write ``obj`` as pretty JSON, creating parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=_json_default)


def generate_synthetic_domains(
    n_per_domain: int = 32,
    image_h: int = 64,
    image_w: int = 64,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Deterministic MOCK placeholder images for the two assessment domains.

    Statistics stand in for the real domains (§7 Stage A): ``robot_closeup``
    is grayish/low-contrast (channels correlated, narrow level range) and
    ``natural`` is full-range decorrelated RGB. These are NOT real images —
    MOCK — pipeline check only, not research results. Per-sample RNG is
    seeded from ``(seed, domain_index)`` so runs are deterministic and
    order-independent.

    Args:
        n_per_domain: Images per domain.
        image_h: Image height.
        image_w: Image width.
        seed: Base RNG seed.

    Returns:
        ``{DOMAIN_ROBOT: (n,3,H,W) uint8, DOMAIN_NATURAL: (n,3,H,W) uint8}``.

    Raises:
        ValueError: If ``n_per_domain``/dimensions are < 1.
    """
    if n_per_domain < 1:
        raise ValueError(f"n_per_domain must be >= 1, got {n_per_domain}")
    if image_h < 1 or image_w < 1:
        raise ValueError(
            f"image dims must be >= 1, got ({image_h}, {image_w})"
        )
    out: dict[str, np.ndarray] = {}
    for di, name in enumerate(DOMAINS):
        rng = np.random.default_rng(np.random.SeedSequence(entropy=[int(seed), di]))
        imgs = []
        for _ in range(n_per_domain):
            if name == DOMAIN_ROBOT:
                # 機器人近景 PLACEHOLDER：灰階為主（通道相關）+ 低對比雜訊
                level = float(rng.integers(96, 152))
                img = np.full((3, image_h, image_w), level, dtype=np.float64)
                img += np.linspace(-10.0, 10.0, image_w)[None, None, :]
                img += rng.normal(0.0, 4.0, size=(3, image_h, image_w))
            else:
                # 自然影像 PLACEHOLDER：全動態range、通道去相關
                img = rng.integers(0, 256, size=(3, image_h, image_w)).astype(
                    np.float64
                )
                img += np.linspace(-20.0, 20.0, image_h)[None, :, None]
            imgs.append(np.clip(img, 0.0, 255.0).astype(np.uint8))
        out[name] = np.stack(imgs)
    return out


def load_domain_images(root: Any) -> dict[str, np.ndarray]:
    """Load real two-domain image sets (server-side TODO — Risk R3 analog).

    Expected layout: ``<root>/robot_closeup/**`` and ``<root>/natural/**``
    image files. The decoder stack (PIL/cv2) and the domain-layout
    convention are unverified server-side concerns — do not assume a schema
    without checking (same discipline as :class:`HumanVideoDataset` real
    mode).

    Args:
        root: Dataset root directory (reserved for the server adapter).

    Returns:
        Never returns — see Raises.

    Raises:
        NotImplementedError: Always, until the server-side adapter is
            filled in. Synthetic mode provides MOCK placeholders locally.
    """
    raise NotImplementedError(
        "Real domain-image loading is a server-side TODO (decoder + domain "
        "layout convention unverified — Risk R3 analog). Expected layout: "
        "<root>/robot_closeup/**, <root>/natural/**. Use synthetic mode "
        "(data.synthetic=true) for local checks (MOCK — pipeline check only, "
        "not research results)."
    )


def _pool_features(z: Any) -> np.ndarray:
    """Pool features to ``(n, d)``: mean over the patch axis when 3-D.

    Args:
        z: ``(n, d)`` pooled or ``(n, P, d)`` patch-level features.

    Returns:
        ``(n, d)`` float64 array.

    Raises:
        ValueError: If the array is not 2-D/3-D.
    """
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 3:
        z = z.mean(axis=1)  # patch mean-pool → (n, d)
    if z.ndim != 2:
        raise ValueError(f"features must be (n, d) or (n, P, d), got {z.shape}")
    return z


def _mean_pairwise_l2(a: np.ndarray, b: np.ndarray, rng: np.random.Generator,
                      max_pairs: int = 4096) -> float:
    """Mean pairwise L2 distance between two sample sets (pair-sampled).

    Args:
        a: ``(n, d)`` features.
        b: ``(m, d)`` features.
        rng: Generator for pair sampling (deterministic).
        max_pairs: Cap on sampled pairs (cost guard).

    Returns:
        Mean L2 distance (float).
    """
    n_pairs = int(min(max_pairs, a.shape[0] * b.shape[0]))
    if n_pairs <= 0:
        raise ValueError("empty feature sets")
    ia = rng.integers(0, a.shape[0], size=n_pairs)
    ib = rng.integers(0, b.shape[0], size=n_pairs)
    dists = np.linalg.norm(a[ia] - b[ib], axis=1)
    return float(dists.mean())


def nearest_centroid_accuracy_loo(z: Any, labels: Any) -> float:
    """Leave-one-out nearest-centroid binary accuracy (pure numpy).

    For each sample, centroids of both classes are computed *excluding*
    the sample itself; the nearest centroid decides. Honest small-sample
    estimator (no train/test split needed).

    Args:
        z: ``(n, d)`` or ``(n, P, d)`` features.
        labels: ``(n,)`` binary labels (0/1).

    Returns:
        Accuracy in ``[0, 1]`` (float).

    Raises:
        ValueError: If labels are not binary, or a class has < 2 samples
            (LOO centroid undefined).
    """
    z = _pool_features(z)
    labels = np.asarray(labels).ravel().astype(np.int64)
    if labels.shape[0] != z.shape[0]:
        raise ValueError(f"label/feature count mismatch: {labels.shape} vs {z.shape}")
    classes = np.unique(labels)
    if classes.size != 2 or not set(classes.tolist()) <= {0, 1}:
        raise ValueError(f"binary labels (0/1) required, got {classes.tolist()}")
    n = z.shape[0]
    idx = np.arange(n)
    correct = 0
    for i in range(n):
        keep = idx != i
        c0 = z[(labels == 0) & keep].mean(axis=0)
        c1 = z[(labels == 1) & keep].mean(axis=0)
        d0 = float(np.linalg.norm(z[i] - c0))
        d1 = float(np.linalg.norm(z[i] - c1))
        pred = 0 if d0 <= d1 else 1
        correct += int(pred == labels[i])
    return correct / n


def rank_auc_np(pos: Any, neg: Any) -> float:
    """Rank AUC per the INTERFACES §2 convention (pure numpy).

    ``rank_auc = (#{pos > neg} + 0.5 · #{tie}) / (n_pos · n_neg)`` — same
    definition as ``eval.svp_metrics.rank_auc`` / the discriminator
    contract, kept local to avoid cross-wave import coupling.

    Args:
        pos: Positive-class scores (1-D).
        neg: Negative-class scores (1-D).

    Returns:
        AUC in ``[0, 1]`` (float).

    Raises:
        ValueError: If either side is empty.
    """
    pos = np.asarray(pos, dtype=np.float64).ravel()
    neg = np.asarray(neg, dtype=np.float64).ravel()
    if pos.size == 0 or neg.size == 0:
        raise ValueError("rank_auc requires non-empty pos/neg score arrays")
    diff = pos[:, None] - neg[None, :]
    return float(
        (np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (pos.size * neg.size)
    )


def feature_separability_np(z_robot: Any, z_natural: Any, seed: int = 0,
                            max_pairs: int = 4096) -> dict:
    """Domain-separability statistics on frozen features (pure numpy).

    Pools patch features (mean over P) when 3-D, then computes within- and
    between-domain mean pairwise L2 distances (§2 distance convention note:
    the per-patch ``latent_distance`` convention applies to ``(P, d)``
    streams; distribution-level domain statistics use plain L2 on pooled
    features) and a leave-one-out nearest-centroid accuracy.

    Args:
        z_robot: Robot-close-up features ``(n, d)`` or ``(n, P, d)``.
        z_natural: Natural-image features ``(m, d)`` or ``(m, P, d)``.
        seed: Pair-sampling RNG seed (deterministic).
        max_pairs: Pair cap per statistic (cost guard).

    Returns:
        Dict with ``gap_ratio`` (between / mean-within; > 1 ⇒ domains
        separable), ``within_robot``, ``within_natural``, ``between``,
        ``centroid_accuracy_loo``, ``n_robot``, ``n_natural``,
        ``feature_dim``.

    Raises:
        ValueError: If either set is empty.
    """
    zr = _pool_features(z_robot)
    zn = _pool_features(z_natural)
    if zr.shape[0] < 2 or zn.shape[0] < 2:
        raise ValueError(
            f"need >= 2 samples per domain, got ({zr.shape[0]}, {zn.shape[0]})"
        )
    rng = np.random.default_rng(seed)
    within_r = _mean_pairwise_l2(zr, zr, rng, max_pairs)
    within_n = _mean_pairwise_l2(zn, zn, rng, max_pairs)
    between = _mean_pairwise_l2(zr, zn, rng, max_pairs)
    denom = max(1e-12, 0.5 * (within_r + within_n))
    labels = np.concatenate([np.zeros(zr.shape[0]), np.ones(zn.shape[0])])
    z_all = np.concatenate([zr, zn], axis=0)
    return {
        "gap_ratio": between / denom,
        "within_robot": within_r,
        "within_natural": within_n,
        "between": between,
        "centroid_accuracy_loo": nearest_centroid_accuracy_loo(z_all, labels),
        "n_robot": int(zr.shape[0]),
        "n_natural": int(zn.shape[0]),
        "feature_dim": int(zr.shape[1]),
    }


@dataclass
class StageAConfig:
    """Resolved ``stage_a.*`` module-local config (defaults documented here).

    The ``stage_a`` namespace is not part of INTERFACES §3 — these defaults
    are canonical for this module and overridable via dotted keys.
    """

    n_per_domain: int = 32
    image_h: int = 64
    image_w: int = 64
    encode_chunk: int = 32
    probe_hidden: int = 0      # 0 → linear probe (standard separability read)
    probe_epochs: int = 20
    probe_lr: float = 1.0e-3
    probe_val_frac: float = 0.25
    train_adapter: bool = False
    adapter_rank: int = 8
    adapter_epochs: int = 10
    adapter_lr: float = 1.0e-3


def read_stage_a_config(cfg: Any) -> StageAConfig:
    """Read and validate ``stage_a.*`` config keys.

    Args:
        cfg: Config or mapping.

    Returns:
        Validated :class:`StageAConfig`.

    Raises:
        ValueError: If any value is out of range.
    """
    cfg = _as_config(cfg)
    sa = StageAConfig(
        n_per_domain=int(cfg.get("stage_a.n_per_domain", 32)),
        image_h=int(cfg.get("stage_a.image_h", 64)),
        image_w=int(cfg.get("stage_a.image_w", 64)),
        encode_chunk=int(cfg.get("stage_a.encode_chunk", 32)),
        probe_hidden=int(cfg.get("stage_a.probe_hidden", 0)),
        probe_epochs=int(cfg.get("stage_a.probe_epochs", 20)),
        probe_lr=float(cfg.get("stage_a.probe_lr", 1.0e-3)),
        probe_val_frac=float(cfg.get("stage_a.probe_val_frac", 0.25)),
        train_adapter=bool(cfg.get("stage_a.train_adapter", False)),
        adapter_rank=int(cfg.get("stage_a.adapter_rank", 8)),
        adapter_epochs=int(cfg.get("stage_a.adapter_epochs", 10)),
        adapter_lr=float(cfg.get("stage_a.adapter_lr", 1.0e-3)),
    )
    if sa.n_per_domain < 2:
        raise ValueError(f"stage_a.n_per_domain must be >= 2, got {sa.n_per_domain}")
    if sa.image_h < 1 or sa.image_w < 1:
        raise ValueError("stage_a.image_h/image_w must be >= 1")
    if sa.encode_chunk < 1:
        raise ValueError(f"stage_a.encode_chunk must be >= 1, got {sa.encode_chunk}")
    if sa.probe_epochs < 1:
        raise ValueError(f"stage_a.probe_epochs must be >= 1, got {sa.probe_epochs}")
    if not 0.0 < sa.probe_val_frac < 1.0:
        raise ValueError(
            f"stage_a.probe_val_frac must be in (0, 1), got {sa.probe_val_frac}"
        )
    if sa.probe_lr <= 0 or sa.adapter_lr <= 0:
        raise ValueError("stage_a probe_lr/adapter_lr must be > 0")
    if sa.adapter_rank < 1:
        raise ValueError(f"stage_a.adapter_rank must be >= 1, got {sa.adapter_rank}")
    if sa.adapter_epochs < 1:
        raise ValueError(
            f"stage_a.adapter_epochs must be >= 1, got {sa.adapter_epochs}"
        )
    return sa


def assemble_stage_a_report(
    *,
    seed: int,
    mock: bool,
    encoder_mock: bool,
    synthetic: bool,
    separability: dict,
    probe: dict,
    adapter: Optional[dict] = None,
    backup: Optional[dict] = None,
    thresholds: Optional[dict] = None,
    n_robot: int = 0,
    n_natural: int = 0,
    duration_s: Optional[float] = None,
) -> dict:
    """Assemble the Stage A domain-gap report dict (pure; JSON-safe).

    Honesty rules (INTERFACES §0.5): thresholds are emitted with explicit
    【目標】 markers and the report carries a ``pending pilot calibration``
    status — no pass/fail claim on uncalibrated thresholds. Mock runs are
    labeled ``MOCK — pipeline check only, not research results``.

    Args:
        seed: Run seed.
        mock: Whether ``--mock`` was requested.
        encoder_mock: Whether the encoder fell back to mock.
        synthetic: Whether domains were synthetic placeholders.
        separability: Output of :func:`feature_separability_np`.
        probe: Output of :func:`train_domain_probe`.
        adapter: Optional adapter-training summary.
        backup: Optional DINOv3 backup-encoder assessment.
        thresholds: Domain-gap thresholds (default
            :data:`DOMAIN_GAP_THRESHOLDS`).
        n_robot: Number of robot-domain images used.
        n_natural: Number of natural-domain images used.
        duration_s: Wall-clock duration, if measured.

    Returns:
        JSON-safe report dict.
    """
    thresholds = thresholds or DOMAIN_GAP_THRESHOLDS
    is_mock = bool(mock or encoder_mock or synthetic)
    report = {
        "stage": "a",
        "name": "domain_gap_assessment",
        "mock": is_mock,
        "seed": int(seed),
        "data_source": (
            "synthetic placeholders (MOCK)" if synthetic else "real (server)"
        ),
        "n_robot": int(n_robot),
        "n_natural": int(n_natural),
        "separability": separability,
        "probe": probe,
        "interpretation_rule": (
            "probe val_accuracy ≈ majority baseline ⇒ small domain gap "
            "(frozen features domain-agnostic); high accuracy / high "
            "gap_ratio ⇒ domains separable in feature space ⇒ adapter "
            "recommended (§7 Stage A)"
        ),
        "thresholds": {
            key: {"value": float(val), "status": "[目標] pending pilot calibration"}
            for key, val in thresholds.items()
        },
        "status": "[目標] thresholds pending pilot calibration — no pass/fail claim",
    }
    if adapter is not None:
        report["adapter"] = adapter
    if backup is not None:
        report["backup_encoder"] = backup
    if is_mock:
        report["label"] = MOCK_LABEL
    if duration_s is not None:
        report["duration_s"] = float(duration_s)
    return report


# -- torch-gated pieces (lazy imports) ----------------------------------------


def build_robot_adapter(dim: int, rank: int = 8, seed: int = 0) -> Any:
    """Low-rank residual adapter on frozen features (LoRA-level; plan P6.2).

    ``out = z + up(down(z))`` applied to the last (feature) axis — works on
    pooled ``(n, d)`` and patch ``(n, P, d)`` features. ``down`` is
    small-normal init, ``up`` is zero-init so the adapter starts as the
    identity map (standard LoRA convention; global torch seed governs
    :func:`set_seed` reproducibility).

    Args:
        dim: Feature width ``d``.
        rank: Low-rank projection rank.
        seed: Reserved for future per-adapter RNG (global seeding applies).

    Returns:
        A torch ``nn.Module`` (factory-local class — torch imported lazily).

    Raises:
        ImportError: If torch is unavailable.
        ValueError: If ``dim``/``rank`` < 1.
    """
    import torch.nn as nn

    dim = int(dim)
    rank = int(rank)
    if dim < 1 or rank < 1:
        raise ValueError(f"dim/rank must be >= 1, got ({dim}, {rank})")

    class _RobotDomainAdapter(nn.Module):
        """Low-rank residual adapter: ``z + up(down(z))`` on the feature axis."""

        def __init__(self) -> None:
            super().__init__()
            self.down = nn.Linear(dim, rank, bias=False)
            self.up = nn.Linear(rank, dim, bias=False)
            nn.init.normal_(self.down.weight, std=0.01)
            nn.init.zeros_(self.up.weight)  # 殘差起步為 identity（LoRA 慣例）

        def forward(self, z: Any) -> Any:  # (..., d) → (..., d)
            return z + self.up(self.down(z))

    return _RobotDomainAdapter()


def train_domain_probe(
    z_robot: Any,
    z_natural: Any,
    hidden: int = 0,
    epochs: int = 20,
    lr: float = 1.0e-3,
    val_frac: float = 0.25,
    seed: int = 0,
) -> dict:
    """Train a domain-classifier probe on frozen features (torch-gated).

    Linear (``hidden=0``) or MLP probe predicting the domain label from
    pooled encoder features, trained with Adam + BCE-with-logits on a
    deterministic train/val split. Low held-out accuracy ⇒ the frozen
    features do not separate the domains ⇒ small domain gap (§7 Stage A).

    Args:
        z_robot: Robot-close-up features ``(n, d)`` or ``(n, P, d)``.
        z_natural: Natural-image features ``(m, d)`` or ``(m, P, d)``.
        hidden: MLP hidden width (0 → linear probe).
        epochs: Full-batch training epochs.
        lr: Adam learning rate.
        val_frac: Held-out fraction (deterministic permutation).
        seed: Split RNG seed.

    Returns:
        Dict: ``val_accuracy``, ``val_auc`` (None when the val split is
        single-class), ``train_loss_history``, ``n_train``, ``n_val``,
        ``majority_baseline``.

    Raises:
        ImportError: If torch is unavailable.
        ValueError: If the split leaves no training samples.
    """
    import torch
    import torch.nn as nn

    zr = _pool_features(z_robot)
    zn = _pool_features(z_natural)
    z = np.concatenate([zr, zn], axis=0)
    y = np.concatenate([np.zeros(zr.shape[0]), np.ones(zn.shape[0])])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(z))
    z, y = z[perm], y[perm]
    n_val = max(1, int(round(val_frac * len(z))))
    z_val, y_val = z[:n_val], y[:n_val]
    z_tr, y_tr = z[n_val:], y[n_val:]
    if z_tr.shape[0] < 1:
        raise ValueError("not enough samples for a probe train/val split")

    xt = torch.from_numpy(z_tr).float()
    yt = torch.from_numpy(y_tr).float().unsqueeze(1)
    xv = torch.from_numpy(z_val).float()
    dim = z.shape[1]
    if hidden > 0:
        probe: Any = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
    else:
        probe = nn.Linear(dim, 1)  # single logit — binary BCE target is (N,1)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    history: list[float] = []
    for _ in range(int(epochs)):
        probe.train()
        opt.zero_grad()
        loss = loss_fn(probe(xt), yt)
        loss.backward()
        opt.step()
        history.append(float(loss.detach()))
    probe.eval()
    with torch.no_grad():
        scores = torch.sigmoid(probe(xv)).squeeze(1).numpy().astype(np.float64)
    preds = (scores >= 0.5).astype(np.int64)
    val_acc = float((preds == y_val.astype(np.int64)).mean())
    pos_scores = scores[y_val == 1]
    neg_scores = scores[y_val == 0]
    val_auc = (
        rank_auc_np(pos_scores, neg_scores)
        if pos_scores.size and neg_scores.size
        else None
    )
    majority = float(max((y == 0).mean(), (y == 1).mean()))
    return {
        "val_accuracy": val_acc,
        "val_auc": val_auc,
        "train_loss_history": history,
        "n_train": int(z_tr.shape[0]),
        "n_val": int(n_val),
        "majority_baseline": majority,
        "hidden": int(hidden),
    }


def train_robot_adapter(
    adapter: Any,
    z_robot: Any,
    z_natural: Any,
    epochs: int = 10,
    lr: float = 1.0e-3,
) -> dict:
    """Train the low-rank adapter by moment matching (torch-gated).

    Objective: align pooled robot-domain statistics (per-dim mean/std) to
    the natural-domain statistics — a lightweight domain-adaptation
    heuristic. 【目標】 note: this is a placeholder objective for the
    pipeline; the production recipe (open-source human video, §7 Stage A)
    is server-side.

    Args:
        adapter: Module from :func:`build_robot_adapter`.
        z_robot: Robot features ``(n, d)`` or ``(n, P, d)``.
        z_natural: Natural features ``(m, d)`` or ``(m, P, d)`` (anchor).
        epochs: Full-batch training epochs.
        lr: Adam learning rate.

    Returns:
        Dict: ``losses`` (per-epoch float list) and ``state_dict`` (CPU
        tensors) for checkpointing.

    Raises:
        ImportError: If torch is unavailable.
    """
    import torch

    zr = torch.from_numpy(_pool_features(z_robot)).float()
    zn = torch.from_numpy(_pool_features(z_natural)).float()
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr)
    losses: list[float] = []
    for _ in range(int(epochs)):
        opt.zero_grad()
        adapted = adapter(zr)
        loss = torch.mean((adapted.mean(0) - zn.mean(0)) ** 2) + torch.mean(
            (adapted.std(0) - zn.std(0)) ** 2
        )
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    state = {k: v.detach().cpu() for k, v in adapter.state_dict().items()}
    return {"losses": losses, "state_dict": state}


def _encode_images(encoder: Any, images: np.ndarray, chunk: int = 32,
                   device: str = "cpu") -> np.ndarray:
    """Encode uint8 images through a frozen encoder (numpy → torch → numpy).

    WAVE-1 convention: dataset/collator outputs are numpy; the trainer-side
    code does the torch conversion (float32, /255) inside the loop.

    Args:
        encoder: Duck-typed encoder exposing ``.encode((B,3,H,W))``.
        images: ``(n, 3, H, W)`` uint8 array.
        chunk: Images per encoder call (memory guard).
        device: Torch device string for the batch.

    Returns:
        ``(n, P, d)`` float32 numpy features.

    Raises:
        ImportError: If torch is unavailable.
        ValueError: If ``images`` is not 4-D.
    """
    import torch

    images = np.asarray(images)
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"images must be (n, 3, H, W), got {images.shape}")
    outs = []
    for start in range(0, images.shape[0], int(chunk)):
        batch = images[start : start + int(chunk)].astype(np.float32) / 255.0
        x = torch.from_numpy(batch).to(device)
        z = encoder.encode(x)
        outs.append(z.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


# -- stage entry point ---------------------------------------------------------


def stage_a_run(cfg: Any, mock: bool = False, **overrides: Any) -> dict:
    """Run Stage A: encoder domain-gap assessment (+ optional adapter).

    Contract (INTERFACES §4.13): ``stage_a_run(cfg, mock=False,
    **overrides) -> dict``. Pipeline:

    1. Resolve config (``mock=True`` forces ``data.synthetic`` +
       ``representation.mock``; ``**overrides`` are dotted keys).
    2. Load domains — synthetic MOCK placeholders, or real images
       (server-side TODO → ``NotImplementedError``).
    3. Encode both domains with the frozen encoder (torch-gated; mock
       fallback per ``representation.mock``).
    4. Feature-separability statistics (numpy) + domain-classifier probe
       (torch-gated).
    5. Optional LoRA-level adapter (``stage_a.train_adapter``) trained by
       moment matching; checkpoint via :func:`save_checkpoint`.
    6. Optional DINOv3 backup-encoder assessment when
       ``representation.backup_encoder="dinov3"`` (§4.1 swap test).
    7. Write report JSON + metrics JSONL under ``training.output_dir``.

    Args:
        cfg: Merged config (``training.*``, ``data.*``, ``representation.*``,
            ``stage_a.*``).
        mock: Force synthetic domains + mock encoder (pipeline check).
        **overrides: Dotted-key overrides (same convention as ``--set``).

    Returns:
        Summary dict with ``losses`` (probe/adapter), ``checkpoint_path``
        (adapter or None), ``metrics_path``, ``report_path``, ``probe``,
        ``separability``, ``adapter``, ``backup_encoder``, ``encoder_mock``,
        ``label`` (MOCK when applicable), ``duration_s``.

    Raises:
        NotImplementedError: Real (non-synthetic) domain images requested —
            server-side TODO.
        ImportError: torch unavailable (encoder/probe/adapter are gated).
        ValueError: Invalid config.
    """
    t0 = time.time()
    ov: dict = {}
    if mock:
        # --mock 語義對齊 scripts/_common.finalize_cfg
        ov.update({"data.synthetic": True, "representation.mock": True})
    ov.update(overrides)
    cfg2 = apply_overrides(cfg, ov)
    sa = read_stage_a_config(cfg2)
    seed = int(cfg2.get("training.seed", cfg2.get("seed", 0)) or 0)
    set_seed(seed)
    logger = get_logger("jaguar.training.a")
    paths = {
        "dir": stage_output_dir(cfg2, "a"),
        "report": stage_report_path(cfg2, "a", "domain_gap_report.json"),
        "metrics": stage_metrics_path(cfg2, "a"),
        "checkpoint": stage_checkpoint_path(cfg2, "a", "adapter"),
    }
    metrics = MetricsLogger(paths["metrics"])

    # 1)  domains（pure numpy；real mode → server TODO）
    synthetic = bool(cfg2.get("data.synthetic", False))
    if synthetic:
        domains = generate_synthetic_domains(
            sa.n_per_domain, sa.image_h, sa.image_w, seed=seed
        )
        data_note = MOCK_LABEL
    else:
        domains = load_domain_images(cfg2.get("data.root"))  # raises
        data_note = None

    # 2)  encoder（torch-gated）
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "stage_a_run requires torch (encoder/probe/adapter are "
            "torch-gated); install torch server-side"
        ) from exc
    from jaguar.representation import VJEPAEncoder

    encoder = VJEPAEncoder(
        weights_path=cfg2.get("representation.weights_path"),
        variant=str(cfg2.get("representation.encoder_variant", "vitl")),
        resolution=int(cfg2.get("representation.resolution", 384)),
        views=int(cfg2.get("representation.views", 1)),
        mock=bool(cfg2.get("representation.mock", False)),
        seed=int(cfg2.get("representation.seed", 0)),
    )
    z_robot = _encode_images(encoder, domains[DOMAIN_ROBOT], chunk=sa.encode_chunk)
    z_natural = _encode_images(encoder, domains[DOMAIN_NATURAL], chunk=sa.encode_chunk)
    logger.info(
        "stage A encoded %d robot / %d natural images (P=%d, d=%d, mock=%s)",
        z_robot.shape[0], z_natural.shape[0], z_robot.shape[1],
        z_robot.shape[2], encoder.is_mock,
    )

    # 3)  separability（numpy）+ domain-classifier probe（torch）
    separability = feature_separability_np(z_robot, z_natural, seed=seed)
    probe = train_domain_probe(
        z_robot,
        z_natural,
        hidden=sa.probe_hidden,
        epochs=sa.probe_epochs,
        lr=sa.probe_lr,
        val_frac=sa.probe_val_frac,
        seed=seed,
    )
    metrics.log(
        step=0,
        gap_ratio=separability["gap_ratio"],
        centroid_accuracy=separability["centroid_accuracy_loo"],
        probe_val_accuracy=probe["val_accuracy"],
        probe_val_auc=probe["val_auc"],
    )

    # 4)  optional LoRA-level adapter（robot 域資料；moment matching）
    adapter_summary = None
    checkpoint_path = None
    if sa.train_adapter:
        adapter = build_robot_adapter(
            dim=int(z_robot.shape[-1]), rank=sa.adapter_rank, seed=seed
        )
        ad = train_robot_adapter(
            adapter, z_robot, z_natural, epochs=sa.adapter_epochs, lr=sa.adapter_lr
        )
        # adapter 後的可分性（pooled robot 特徵 → adapter → numpy）
        zr_pooled = _pool_features(z_robot)
        adapted = adapter(torch.from_numpy(zr_pooled).float())
        z_robot_adapted = adapted.detach().cpu().numpy().astype(np.float32)
        sep_after = feature_separability_np(z_robot_adapted, z_natural, seed=seed)
        # save_checkpoint returns None (fire-and-forget writer) — capture the
        # path ourselves; the test contract expects summary["checkpoint_path"].
        save_checkpoint(
            paths["checkpoint"],
            {"adapter": ad["state_dict"]},
            metadata={"stage": "a", "kind": "robot_domain_adapter",
                      "config": cfg2.to_dict()},
        )
        checkpoint_path = str(paths["checkpoint"])
        adapter_summary = {
            "losses": ad["losses"],
            "rank": sa.adapter_rank,
            "separability_before": separability,
            "separability_after": sep_after,
            "checkpoint_path": checkpoint_path,
            "objective": "moment matching (mean/std) — 【目標】 placeholder recipe",
        }
        metrics.log(step=1, adapter_final_loss=ad["losses"][-1] if ad["losses"] else None,
                    gap_ratio_after=sep_after["gap_ratio"])
        logger.info(
            "stage A adapter trained: final loss=%.6f, gap_ratio %.3f → %.3f",
            ad["losses"][-1] if ad["losses"] else float("nan"),
            separability["gap_ratio"], sep_after["gap_ratio"],
        )

    # 5)  DINOv3 備援切換測試（§4.1 接口不變 swap；representation.backup_encoder）
    backup_summary = None
    backup_name = str(cfg2.get("representation.backup_encoder") or "").lower()
    if backup_name == "dinov3":
        from jaguar.representation import DinoV3BackupEncoder

        backup_enc = DinoV3BackupEncoder(
            weights_path=cfg2.get("representation.backup_weights_path"),
            resolution=int(cfg2.get("representation.resolution", 384)),
            views=int(cfg2.get("representation.views", 1)),
            mock=True if cfg2.get("representation.mock", False) else None,
        )
        zb_robot = _encode_images(backup_enc, domains[DOMAIN_ROBOT],
                                  chunk=sa.encode_chunk)
        zb_natural = _encode_images(backup_enc, domains[DOMAIN_NATURAL],
                                    chunk=sa.encode_chunk)
        backup_probe = train_domain_probe(
            zb_robot, zb_natural, hidden=sa.probe_hidden, epochs=sa.probe_epochs,
            lr=sa.probe_lr, val_frac=sa.probe_val_frac, seed=seed,
        )
        backup_summary = {
            "encoder": "dinov3",
            "is_mock": bool(backup_enc.is_mock),
            "separability": feature_separability_np(zb_robot, zb_natural, seed=seed),
            "probe": backup_probe,
            "note": (
                "backup-encoder switch test (§4.1); mock features use seed=1 "
                "(distinct from the V-JEPA mock) — comparisons are indicative"
            ),
        }
        metrics.log(step=2, backup_probe_val_accuracy=backup_probe["val_accuracy"])

    # 6)  report + summary
    is_mock = bool(mock or encoder.is_mock or synthetic)
    losses = list(probe["train_loss_history"])
    if adapter_summary is not None:
        losses += list(adapter_summary["losses"])
    report = assemble_stage_a_report(
        seed=seed,
        mock=bool(mock),
        encoder_mock=bool(encoder.is_mock),
        synthetic=synthetic,
        separability=separability,
        probe=probe,
        adapter=adapter_summary,
        backup=backup_summary,
        n_robot=int(z_robot.shape[0]),
        n_natural=int(z_natural.shape[0]),
        duration_s=time.time() - t0,
    )
    _write_json(paths["report"], report)
    logger.info("stage A report written: %s", paths["report"])
    if is_mock:
        logger.warning("stage A ran on MOCK data/features — %s", MOCK_LABEL)

    return {
        "stage": "a",
        "mock": is_mock,
        "label": MOCK_LABEL if is_mock else None,
        "data_note": data_note,
        "status": report["status"],
        "seed": seed,
        "losses": losses,
        "probe": probe,
        "separability": separability,
        "adapter": adapter_summary,
        "backup_encoder": backup_summary,
        "encoder_mock": bool(encoder.is_mock),
        "checkpoint_path": checkpoint_path,
        "metrics_path": str(paths["metrics"]),
        "report_path": str(paths["report"]),
        "duration_s": time.time() - t0,
    }