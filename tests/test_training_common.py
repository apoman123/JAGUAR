"""Tests for jaguar.training.common (plan P6.1; INTERFACES §4.13).

Two tiers (INTERFACES §0.3):
* Pure-logic tests (schedule math, config parsing, path resolution,
  BaseTrainer construction) run WITHOUT torch on the local box.
* Training-loop tests are torch-gated via ``pytest.importorskip("torch")``
  inside each test (the file itself must not skip the pure tier).

Synthetic data is MOCK — pipeline check only, not research results.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from jaguar.config import Config
from jaguar.training.common import (
    BaseTrainer,
    TrainingConfig,
    apply_overrides,
    compute_lr,
    read_training_config,
    stage_checkpoint_path,
    stage_metrics_path,
    stage_output_dir,
    stage_report_path,
)

# -- pure: schedule math -------------------------------------------------------


def test_compute_lr_constant():
    for step in (0, 5, 99):
        assert compute_lr(step, 100, 1e-3, schedule="constant") == 1e-3


def test_compute_lr_warmup_cosine_endpoints():
    base, warm, total, floor_ratio = 1.0, 10, 100, 0.1
    floor = base * floor_ratio
    # 暖啟線性 Ramp：step 0 → base/warm；step warm-1 → base
    assert compute_lr(0, total, base, warm, "cosine", floor_ratio) == pytest.approx(
        base / warm
    )
    assert compute_lr(warm - 1, total, base, warm, "cosine", floor_ratio) == pytest.approx(
        base
    )
    # decay 起點（progress=0）→ base；終點（step ≥ total）→ floor
    assert compute_lr(warm, total, base, warm, "cosine", floor_ratio) == pytest.approx(
        base, abs=1e-6
    )
    assert compute_lr(total, total, base, warm, "cosine", floor_ratio) == pytest.approx(
        floor, abs=1e-9
    )
    assert compute_lr(total + 50, total, base, warm, "cosine", floor_ratio) == pytest.approx(
        floor, abs=1e-9
    )
    # 半程單調下降且居於 floor 與 base 之間
    prev = base
    for step in range(warm, total + 1, 7):
        lr = compute_lr(step, total, base, warm, "cosine", floor_ratio)
        assert floor - 1e-9 <= lr <= prev + 1e-9
        prev = lr
    # cosine 中點公式核對（progress=0.5 → floor + (base-floor)/2）
    mid = warm + (total - warm) // 2
    progress = (mid - warm) / (total - warm)
    expected = floor + (base - floor) * 0.5 * (1 + math.cos(math.pi * progress))
    assert compute_lr(mid, total, base, warm, "cosine", floor_ratio) == pytest.approx(
        expected
    )


def test_compute_lr_linear():
    base, warm, total = 2.0, 0, 50
    assert compute_lr(0, total, base, warm, "linear") == pytest.approx(base)
    assert compute_lr(total, total, base, warm, "linear") == pytest.approx(0.0, abs=1e-9)
    assert compute_lr(25, total, base, warm, "linear") == pytest.approx(1.0)


def test_compute_lr_edge_cases():
    # total<=0 → 直接 base；min_lr_ratio=0.5 → floor 為 base/2
    assert compute_lr(0, 0, 0.5) == 0.5
    assert compute_lr(10, 10, 1.0, 0, "linear", 0.5) == pytest.approx(0.5)
    # 退化：warmup >= total → 暖啟後落 floor
    assert compute_lr(10, 5, 1.0, 10, "cosine", 0.25) == pytest.approx(0.25)


def test_compute_lr_invalid():
    with pytest.raises(ValueError):
        compute_lr(0, 10, 1.0, schedule="quadratic")
    with pytest.raises(ValueError):
        compute_lr(-1, 10, 1.0)
    with pytest.raises(ValueError):
        compute_lr(0, 10, 1.0, 0, "cosine", 1.0)


# -- pure: config parsing -------------------------------------------------------


def test_read_training_config_defaults_match_interfaces():
    """Defaults must match INTERFACES §3 / configs/base.yaml."""
    tc = read_training_config(Config({}))
    assert tc.lr == 1.0e-4
    assert tc.batch_size == 32
    assert tc.epochs == 100
    assert tc.seed == 0
    assert tc.output_dir == "outputs"
    assert tc.ddp is False
    assert tc.warmup_epochs == 0
    assert tc.schedule == "cosine"
    assert tc.grad_accum_steps == 1
    assert tc.max_grad_norm == 1.0
    assert tc.amp is True


def test_read_training_config_from_nested_and_overrides():
    cfg = Config({"training": {"lr": 5e-4, "epochs": 7}})
    tc = read_training_config(cfg)
    assert tc.lr == 5e-4
    assert tc.epochs == 7
    tc2 = read_training_config(apply_overrides(cfg, {"training.epochs": 3}))
    assert tc2.epochs == 3


def test_read_training_config_validation():
    with pytest.raises(ValueError):
        read_training_config(Config({"training": {"lr": 0}}))
    with pytest.raises(ValueError):
        read_training_config(Config({"training": {"batch_size": 0}}))
    with pytest.raises(ValueError):
        read_training_config(Config({"training": {"epochs": 0}}))
    with pytest.raises(ValueError):
        read_training_config(Config({"training": {"schedule": "expo"}}))
    with pytest.raises(ValueError):
        read_training_config(Config({"training": {"grad_accum_steps": 0}}))


def test_apply_overrides_does_not_mutate_source():
    cfg = Config({"training": {"lr": 1e-4}, "myflag": True})
    out = apply_overrides(cfg, {"training.lr": 9e-4, "new.deep.key": 1})
    assert cfg.get("training.lr") == 1e-4  # 原 config 未被改動
    assert out.get("training.lr") == 9e-4
    assert out.get("new.deep.key") == 1
    # bare alias → training namespace（seed 映射 training.seed，非頂層）
    out2 = apply_overrides(cfg, {"seed": 42})
    assert out2.get("training.seed") == 42
    # 非 alias 的頂層既有鍵可直接覆蓋
    out3 = apply_overrides(cfg, {"myflag": False})
    assert out3.get("myflag") is False
    assert cfg.get("myflag") is True


def test_apply_overrides_aliases_and_errors():
    cfg = Config({"training": {"epochs": 100}})
    # bare alias → training namespace
    out = apply_overrides(cfg, {"epochs": 2, "output_dir": "tmp_out"})
    assert out.get("training.epochs") == 2
    assert out.get("training.output_dir") == "tmp_out"
    with pytest.raises(ValueError):
        apply_overrides(cfg, {"": 1})
    with pytest.raises(ValueError):
        apply_overrides(cfg, {"not_a_key": 1})


# -- pure: stage path logic ------------------------------------------------------


def test_stage_paths(tmp_path):
    cfg = Config({"training": {"output_dir": str(tmp_path / "out")}})
    assert stage_output_dir(cfg, "a") == tmp_path / "out" / "stage_a"
    assert stage_metrics_path(cfg, "b") == tmp_path / "out" / "stage_b" / "metrics.jsonl"
    assert (
        stage_report_path(cfg, "a", "domain_gap_report.json")
        == tmp_path / "out" / "stage_a" / "domain_gap_report.json"
    )
    assert stage_checkpoint_path(cfg, "b", "last") == tmp_path / "out" / "stage_b" / "last.pt"
    # default output_dir
    assert stage_output_dir(Config({}), "c") == Path("outputs") / "stage_c"


# -- pure: BaseTrainer construction (no torch) -----------------------------------


def test_base_trainer_construction_without_torch(tmp_path):
    """__init__ must not import torch (INTERFACES §0.3)."""
    cfg = Config({"training": {"output_dir": str(tmp_path), "epochs": 3}})
    trainer = BaseTrainer(cfg, stage="t", **{"training.lr": 5e-4})
    assert trainer.tc.lr == 5e-4
    assert trainer.tc.epochs == 3
    assert trainer.stage == "t"
    assert trainer.output_dir == tmp_path / "stage_t"
    assert trainer.metrics_path == tmp_path / "stage_t" / "metrics.jsonl"
    assert trainer.global_step == 0
    assert trainer.epoch == 0
    assert trainer.history == []
    assert trainer.is_main is True
    # metrics dir created by MetricsLogger (pure pathlib)
    assert trainer.metrics_path.parent.is_dir()


def test_base_trainer_compute_loss_not_implemented(tmp_path):
    trainer = BaseTrainer(Config({"training": {"output_dir": str(tmp_path)}}), stage="t")
    with pytest.raises(NotImplementedError):
        trainer.compute_loss({})


def test_base_trainer_lr_at_matches_compute_lr(tmp_path):
    cfg = Config({"training": {"output_dir": str(tmp_path), "lr": 1e-3,
                               "schedule": "cosine"}})
    trainer = BaseTrainer(cfg, stage="t")
    assert trainer.lr_at(0, total_steps=100, warmup_steps=0) == pytest.approx(1e-3)
    assert trainer.lr_at(100, total_steps=100, warmup_steps=0) == pytest.approx(0.0, abs=1e-9)


def test_base_trainer_fit_requires_torch_or_model(tmp_path):
    """fit without torch must fail with ImportError; without model, ValueError."""
    trainer = BaseTrainer(Config({"training": {"output_dir": str(tmp_path)}}), stage="t")
    try:
        import torch  # noqa: F401
    except ImportError:
        with pytest.raises((ImportError, ModuleNotFoundError)):
            trainer.fit([])
    else:
        with pytest.raises(ValueError):
            trainer.fit([])


# -- torch-gated: training loop ---------------------------------------------------


def _tiny_setup(tmp_path, epochs=3, accum=2, batch_size=4, n=16):
    """Build a tiny linear-regression trainer + dataloader (MOCK data)."""
    torch = pytest.importorskip("torch")
    from torch.utils.data import TensorDataset

    class _TinyTrainer(BaseTrainer):
        def compute_loss(self, batch):
            x, y = batch
            return torch.nn.functional.mse_loss(self.model(x), y)

    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 4, generator=g)
    y = x @ torch.tensor([[1.0], [-2.0], [0.5], [1.5]]) + 0.1 * torch.randn(n, 1, generator=g)
    dataset = TensorDataset(x, y)
    model = torch.nn.Linear(4, 1)
    cfg = Config({
        "training": {
            "output_dir": str(tmp_path),
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": 1e-2,
            "grad_accum_steps": accum,
            "log_every": 1,
            "save_every": 1,
        }
    })
    trainer = _TinyTrainer(cfg, model=model, stage="t")
    dataloader = trainer.build_dataloader(dataset, shuffle=False)
    return trainer, dataloader


def test_fit_smoke_end_to_end(tmp_path):
    trainer, dataloader = _tiny_setup(tmp_path)
    summary = trainer.fit(dataloader)
    # 3 epochs × ceil(4 batches / accum 2) = 6 optimizer steps
    assert len(summary["losses"]) == 3
    assert all(math.isfinite(x) for x in summary["losses"])
    assert summary["global_step"] == 6
    assert summary["stage"] == "t"
    assert Path(summary["checkpoint_path"]).is_file()
    assert Path(summary["metrics_path"]).is_file()
    lines = Path(summary["metrics_path"]).read_text().strip().splitlines()
    assert len(lines) >= 3
    record = json.loads(lines[-1])
    assert "step" in record and "time" in record
    # CPU 上 AMP 自動关闭
    assert trainer._amp_enabled is False
    # loss 应下降（简单凸问题；MOCK pipeline check）
    assert summary["losses"][-1] < summary["losses"][0]


def test_checkpoint_resume_continues_epochs(tmp_path):
    trainer, dataloader = _tiny_setup(tmp_path, epochs=2)
    summary1 = trainer.fit(dataloader)
    ckpt = summary1["checkpoint_path"]
    assert trainer.global_step == 4  # 2 epochs × 2 steps

    # 新 trainer（同 seed/架构）resume 后应接续跑剩余 epochs
    from jaguar.training.common import BaseTrainer as BT

    class _TinyTrainer2(BT):
        def compute_loss(self, batch):
            torch = pytest.importorskip("torch")
            x, y = batch
            return torch.nn.functional.mse_loss(self.model(x), y)

    torch = pytest.importorskip("torch")
    x = torch.randn(16, 4)
    y = torch.randn(16, 1)
    from torch.utils.data import TensorDataset

    model2 = torch.nn.Linear(4, 1)
    trainer2 = _TinyTrainer2(
        Config({"training": {"output_dir": str(tmp_path), "epochs": 4,
                             "batch_size": 4, "lr": 1e-2, "grad_accum_steps": 2}}),
        model=model2, stage="t",
    )
    dl2 = trainer2.build_dataloader(TensorDataset(x, y), shuffle=False)
    trainer2.resume(ckpt)
    assert trainer2.epoch == 2  # checkpoint epoch 1 → next epoch 2
    summary2 = trainer2.fit(dl2, max_epochs=4)
    assert len(summary2["losses"]) == 2  # epochs 2 and 3 only
    assert summary2["global_step"] == 8
    # checkpoint metadata 携带 stage/config
    from jaguar.utils import load_checkpoint

    bundle = load_checkpoint(ckpt)
    assert bundle["metadata"]["stage"] == "t"
    assert "model" in bundle["state"]


def test_fit_empty_dataloader_raises(tmp_path):
    pytest.importorskip("torch")  # fit() 是 torch-gated；空批次檢查需先過 setup
    trainer, _ = _tiny_setup(tmp_path, epochs=1)
    with pytest.raises(ValueError):
        trainer.fit([])


def test_grad_accumulation_step_count(tmp_path):
    """accum=4 with 4 batches/epoch → 1 optimizer step per epoch."""
    trainer, dataloader = _tiny_setup(tmp_path, epochs=2, accum=4)
    summary = trainer.fit(dataloader)
    assert summary["global_step"] == 2


def test_build_dataloader_respects_batch_size(tmp_path):
    torch = pytest.importorskip("torch")
    from torch.utils.data import TensorDataset

    dataset = TensorDataset(torch.randn(10, 2), torch.randn(10, 1))
    trainer = BaseTrainer(
        Config({"training": {"output_dir": str(tmp_path), "batch_size": 3}}), stage="t"
    )
    dl = trainer.build_dataloader(dataset)
    sizes = [len(b[0]) for b in dl]
    assert sizes == [3, 3, 3, 1]