# JAGUAR — 人形機器人 Loco-Manipulation 三層式潛在規劃架構（實作代碼庫）

> 本目錄是 `JAGUAR_loco_manipulation_proposal.md`（v0.14）的代碼實作。
> 任務清單與進度勾選：`IMPLEMENTATION_PLAN.md`；跨模块接口契約：`INTERFACES.md`
> （平行實作的协调文件——簽名/shape/config namespaces 以它為準）。

## 1. 架構總覽（提案 § → 代碼）

三層 System 2/1/0（§2.6/§4）：

- **J2 / System 2**（0.5–2 Hz）：VLM 分解器（LGD 三階段訓練）＋ LGF latent goal flow
  （RAG 五項訓練）＋ grounding head＋Verify–Repair＋進度監控（N7）——產出 sub-task
  文字鏈與 patch 級 latent goal 鏈。**LLM 不輸出 latent code**（§4.8 澄清框）。
- **J1 / System 1**（5–10 Hz 重規劃）：latent 後果 predictor（M=4 ensemble）＋空間分解
  風險感知能量（Prop 0：V-JEPA 2-AC 能量為其特例）＋**自適應雙速規劃器**（v0.14：
  預設快路徑＝直接推論＋單一 latent 速查 ~40–60ms；風險/能量/包絡/contact-rich 訊號
  gate 升速＝32 候選＋CEM-L2 <100ms）＋門控 TTA＋優勢蒸餾。
- **J0 / System 0**（50 Hz+）：GEAR-SONIC 執行器＋雙向可行性接口（margin/包絡/追蹤
  誤差上行）＋安全反射。
- 共用表徵層：凍結 V-JEPA 2.1（patch 級密集特徵）＋proprio/action encoders（78-dim
  ＝64 SONIC＋14 手指；LocoMan binary-hand 開關）。

```
~/JAGUAR/
├── JAGUAR_loco_manipulation_proposal.md   # 提案 v0.14（源頭文件）
├── IMPLEMENTATION_PLAN.md                 # 任務清單＋checkbox 進度（勾選紀律）
├── INTERFACES.md                          # 跨模块接口契約（平行實作協調）
├── configs/                               # base＋各 stage/eval/ablation YAML
├── scripts/                               # run_stage_*.py、run_eval_locoman.py、
│                                          # run_stage_v.py、server_smoke.py
├── src/jaguar/
│   ├── constants.py                       # torch-free 動作空間常數（SONIC_DIM/FINGER_DIM/CHUNK…）
│   ├── representation/                    # §4.1 V-JEPA wrapper（mock 降級）、encoders shim、DINOv3 備援
│   ├── modeling/                          # §4.2–4.8 transformers style（INTERFACES §6）：
│   │                                      # configuration_jaguar（9 個 PretrainedConfig＋复合
│   │                                      # JaguarConfig）＋ modeling_*（PreTrainedModel；
│   │                                      # energy＝torch-tolerant 例外 §6.4）
│   ├── planner/                           # §4.4/§4.8 adaptive_planner（雙速）、cem、verify_repair
│   ├── tta/                               # §4.5–4.6 gated_tta、advantage_distill
│   ├── data/                              # §7 Stage S segmentation、reference_bank、locoman_dataset、
│   │                                      # human_video、stage_s（编排）——全部 HF datasets format（§7）
│   ├── training/                          # §7 stage_a/b/c/d_lgd/d_rag/e＋common
│   └── eval/                              # §8 svp_metrics（M1–M8）、stage_v（R1–R4/G1/G2）、
│                                          # locoman_harness（720 trials）、baselines
└── tests/                                 # 純 numpy 子集（本機可跑）＋torch-gated（server）
```

## 2. 快速開始

### 本機（開發機，無 torch——只跑純 numpy 邏輯）

```bash
cd ~/JAGUAR
uv venv .venv
uv pip install --python .venv/bin/python numpy pytest pyyaml datasets pillow
.venv/bin/python -m pytest tests/          # 純 numpy 子集（含 datasets 測試；torch-gated 項 SKIP）
.venv/bin/python scripts/server_smoke.py   # 驗證清單（torch 項 SKIP；全模組落地後 MISSING 應為 0）
```

### Server（完整環境）

```bash
cd ~/JAGUAR
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"     # torch/transformers/datasets 等全依賴
# Blackwell（sm_120）若 pypi 預設 wheel 不支援，改用 cu128+ 索引：
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python scripts/server_smoke.py --with-pytest   # 一鍵驗證：無 FAIL 才開始訓練
```

## 3. 權重與資料下載（server 端；Risk 備註见 INTERFACES/plan §5）

| 項目 | 來源 | 備註 |
|---|---|---|
| V-JEPA 2.1 | HF `facebook/vjepa2-vitl-fpc64-256`（MIT；已下載至 server `weights/`，E1 接線中） | **Risk R1**：patch 特徵 API 需與安裝版本核對（`vjepa_encoder._load_official` adapter point；未接上前自動降級 MockVJEPA 並標 MOCK）；注意：官方 ViT-L 為 **256 解析度**（num_patches=256、pred_hidden=384） |
| GEAR-SONIC | NVlabs/GR00T-WholeBodyControl | **Risk R2**：tracker 內部狀態欄位名（feasibility head 的 supervise 訊號） |
| Qwen2.5-VL 7B | — | LGD-1 SFT 骨幹；显存需求 8×A100/H100 級 |
| LocoMan（LocoManBench） | HF `Zhutengjie/LocoMan`（parquet／LeRobot v2.1；configs：`default`＝MuJoCo 4,549 eps、`isaacsim_left`＝500 eps） | **Risk R3**：確切欄位映射／Long-Horizon 子目標時間戳待 server 查证（`load_locoman`／`map_lerobot_v21_columns` 骨架已落地；映射失敗會 raise 並列出 observed 欄位——不猜） |
| Isaac Sim / LocoMan 評測環境 | — | harness real-mode adapter point（mock 動力學先行） |

## 4. 執行順序（＝提案 §11 M1–M12）

```bash
python scripts/run_stage_s.py            # 1. Stage S：切分＋reference bank＋QC 表
python scripts/run_stage_a.py            # 2. Stage A：encoder 域差評估（＋可選 adapter）
python scripts/run_stage_b.py            # 3. Stage B：人類影片 latent action 預訓練
python scripts/run_stage_c.py            # 4. Stage C：J1（predictor＋energy＋flow＋feasibility）
python scripts/run_stage_d.py --phase lgd   # 5a. LGD：分解器三階段
python scripts/run_stage_d.py --phase rag   # 5b. RAG：LGF 五項（暖啟動排程）
python scripts/run_stage_v.py            # 6. Stage V：G1/G2 Hard Gate（不成立其他免談）
python scripts/run_eval_locoman.py       # 7. LocoMan-Base 720-trial 評測＋基線漂移檢查
python scripts/run_stage_e.py            # 8. Stage E：真機自我改進（硬件端執行）
```

所有 script 支援：`--mock`（合成煙霧，產出標 MOCK）、`--config a.yaml b.yaml`（深度合并）、
`--set key=value`（覆盖，如 `--set training.lr=3e-4`）、`--seed N`、`--ddp`。

## 5. 配置体系

`configs/base.yaml`（defaults 與 INTERFACES.md §3 namespaces 一致）→ stage/eval config →
`--set` 覆盖；深度合并。`configs/ablations.yaml` 是 A1–A14 的命名覆盖集＋判据。

## 6. 測試與驗證

- `tests/`：本機跑純 numpy 子集（segmentation/reference bank/CEM/gate/metrics/...）；
  torch-gated 測試用 `pytest.importorskip("torch")`，本機 SKIP、server 跑。
- `scripts/server_smoke.py`：PASS/FAIL/SKIP/MISSING 清單式驗證（env/imports/numpy/torch/
  pytest）；exit 0＝無硬失敗。整合進度可直接看 MISSING 項減少。

## 7. 紀律（誠實性——提案 §8.11/§12.5）

1. **MOCK 標記**：任何合成/mock 產出都標 `MOCK — pipeline check only, not research results`。
2. **【目標】門檻**：gate 門檻（τ_E/τ_V/τ_m）、Stage V 閾值（R1–R4）、能量權重（λ/μ/ν）
   全部是占位目標值——**pilot 校准前不得声称通过**；鎖定後把數值寫進本 README＋timestamp
   （預注册紀律）。
3. **負結果如实報告**：ablation 假設不成立時照實寫（降级路徑見提案 §9/§8.9）。

## 8. 硬件與延遲預算（§4.9）

訓練：8×A100/H100 級（Stage C/D）；onboard 目標：Jetson Thor。延遲：J1 快路徑 ~40–60ms、
升速路徑 <100ms（対標 GR00T 2 Turbo 124ms）、J0 50Hz+（SONIC C++ inference）。

## 9. 已知 Adapter Points（server 端 TODO 汇总）

- `representation/vjepa_encoder.py::_load_official`（官方 API 核對，Risk R1）
- `representation/dinov3_backup.py::_load_official`（DINOv3 權重）
- `data/locoman_dataset.py::map_lerobot_v21_columns` 確切欄位映射（Risk R3；loader 骨架已落地）
- `scripts/run_eval_locoman.py::build_policy("jaguar")`（三層堆疊組裝＋checkpoint 接线）
- `eval/locoman_harness.py` real dynamics（Isaac Sim/G1 配置）
- `configs/stage_e.yaml` e-stop 硬件整合點

## 10. 文件导航

| 文件 | 內容 |
|---|---|
| `JAGUAR_loco_manipulation_proposal.md` | 提案 v0.14（架構、數學 §5、訓練 §7、評測 §8、時程 §11） |
| `IMPLEMENTATION_PLAN.md` | 10 Phase 任務清單＋checkbox 進度＋風險登記 |
| `INTERFACES.md` | 模块契約（簽名/shape/config namespaces/呼叫慣例＋modeling §6／HF datasets §7） |
| `humanoid_loco_manipulation_survey_2026.html` | 領域 survey（40+ 工作） |
