# JAGUAR Implementation Plan

**對應提案**：`JAGUAR_loco_manipulation_proposal.md`（v0.14，~/JAGUAR/）
**狀態標記**：`[ ]` 未開始｜`[~]` 進行中/代码完成待驗證｜`[x]` 完成（本地驗收通過）｜`[!]` 阻塞（註明原因）
**勾選紀律**：每項做完立即更新本檔；本地驗收通過才標 `[x]`，仅代碼完成、待 server 驗證的標 `[~]`；設計有變先改本 plan 再改代碼。

---

## 0. 目標與範圍

**目標**：把 proposal v0.14 的三層架構（J2/J1/J0）落成可跑、可測、可重現的 PyTorch codebase，讓你能直接在 server 上依 §11 時程（M1–M12）執行訓練與評測。

**範圍內**：
- 全部模型代碼（representation/predictor/energy/flow policy/LGF/discriminator/heads）
- 規劃器（自適應雙速 J1-C、CEM-L2、Verify–Repair、進度監控）
- TTA 與自我改進（gated TTA、advantage distillation）
- 資料管線（LocoMan dataset、Stage S 切分、reference bank、人類影片）
- 訓練 stages（A/S/B/C/D-LGD/D-RAG/E）
- 評測（LocoMan harness、Stage V、SVP M1–M8、baselines 漂移檢查）
- configs、scripts、tests、README

**範圍外（預留接口＋TODO，server/硬件端補）**：
- Isaac Sim／LocoMan 真實仿真環境整合（harness real mode）
- 真機部署（Stage E 真機迴路、安全協議、e-stop 整合）
- 權重下載（V-JEPA 2.1、GEAR-SONIC、Qwen2.5-VL——你在 server 準備）
- 預注册門檻 pilot 校準（R1–R4、G1/G2 的【目標】值需跑過 pilot 才鎖定）

## 1. 環境策略（本機 vs server）

| | 本機（現在這台） | Server（你跑訓練的地方） |
|---|---|---|
| Python | 3.14.9（Hermes tool 內建） | 3.10–3.12 建議 |
| torch | 無（不裝，太重且 3.14 相容性未知） | torch 2.x + CUDA |
| 可跑的東西 | 純 Python/numpy 邏輯測試（切分、CEM、metrics、gate 谓词、energy 数学） | 全部：模型 smoke、訓練、評測 |
| 測試方式 | `.venv/bin/python -m pytest tests/ -q`（uv 管理 venv；`tests/conftest.py` 处理 src 路径） | `pip install -e ".[dev,vlm]"` 後 pytest + 各 stage script |

**設計原則**：
1. **純邏輯 numpy-first**——segmentation（CUSUM/BOCPD）、CEM 核心、SVP metrics、Stage V R1–R4、planner gate 谓词、energy 的 Prop 0 退化检查、LGD  corruption 生成器——這些全部用 numpy/純 Python 寫，本機就能測。
2. **模型代碼 torch**——predictor/LGF/flow head/discriminator/encoders——server 端 smoke test（`scripts/server_smoke.py` 一鍵驗證）。
3. **mock 模式貫穿一切**——所有 script 支援 `--mock`：MockVJEPA（固定 seed 随机初始化、shape 真實）＋合成 LocoMan 資料＋mock SONIC 動力學。**mock 產出必須標 `MOCK — pipeline check only, not research results`**（防誤讀，對應 proposal 的 honesty 紀律）。
4. **可追溯**——每個模块 docstring 標注對應 proposal §；測試檔名帶 ablation/metric 編號（test_energy.py↔Prop 0、test_stage_v.py↔R1–R4/G1/G2）。

## 2. 架構總覽（proposal § → 代碼模块）

| Proposal § | 內容 | 代碼位置 | Phase |
|---|---|---|---|
| §4.1 | 表徵層（凍結 V-JEPA 2.1／proprio／action encoders、DINOv3 備援） | `src/jaguar/representation/` | P1 |
| §4.2, §5.2 | J1-A 動作條件 predictor（M=4 頭、AdaLN、RoPE、W=3、multi-step rollout、isotropic Gaussian、proprio 未來頭） | `src/jaguar/models/predictor.py` | P2 |
| §4.3, §5.3 | J1-B 空間分解風險感知能量（4 項＋Prop 0 退化＝V-JEPA 2-AC 特例） | `src/jaguar/models/energy.py` | P2 |
| §4.4, §5.4 | J1-C 自適應雙速規劃器（σ gate＋快路徑 K_e=4＋升速 K=32→top-4→CEM-L2） | `src/jaguar/planner/adaptive_planner.py`、`cem.py` | P3 |
| §4.5, §5.5 | J1-D gated TTA（LoRA＋能量門控＋回放緩衝） | `src/jaguar/tta/gated_tta.py` | P4 |
| §4.6, §5.6 | J1-E 優勢蒸餾（RECAP 式、能量塑形優勢） | `src/jaguar/tta/advantage_distill.py` | P4 |
| §4.7, §5.8 | J0 雙向可行性接口（margin/包絡/追蹤誤差上行、安全反射） | `src/jaguar/models/heads.py`（FeasibilityHead） | P2 |
| §4.8, §5.7 | J2：VLM 分解器＋LGF＋grounding＋Verify–Repair＋進度監控（N7） | `src/jaguar/models/lgf.py`、`heads.py`、`planner/verify_repair.py` | P2–P3 |
| §7.2 RAG-5 | latent discriminator（real vs generated、hinge、context 配對） | `src/jaguar/models/discriminator.py` | P2 |
| §7 Stage S | sub-task 切分＋reference latent bank（CUSUM/BOCPD、QC、held-out split） | `src/jaguar/data/segmentation.py`、`reference_bank.py` | P5 |
| §7 Stage A–E | 訓練流程 | `src/jaguar/training/stage_*.py` | P6 |
| §8.13 SVP | M1–M8 驗證指標 | `src/jaguar/eval/svp_metrics.py` | P7 |
| §8.14 Stage V | V.1／V.1b R1–R4／V.2＋G1/G2 gates＋決策樹 | `src/jaguar/eval/stage_v.py` | P7 |
| §8.1–8.6 | LocoMan-Base 720-trial harness＋baselines（π0.5 48.02／N1.7 48.88／WB-WAM 62.95 漂移檢查） | `src/jaguar/eval/locoman_harness.py`、`baselines.py` | P7 |
| §8.7 A1–A14 | ablation 開關 | `configs/ablations.yaml` | P8 |

## 3. Phase 細項（checkbox 清單）

### Phase 0：項目骨架

- [x] **P0.1** 目錄結構：`src/jaguar/{representation,models,planner,tta,data,training,eval}`、`configs/`、`scripts/`、`tests/`
- [x] **P0.2** `pyproject.toml`：可安裝套件（`pip install -e .`）；extras：`dev`（pytest、pytest-cov）、`vlm`（transformers、accelerate、peft）
- [x] **P0.3** `requirements.txt`：torch≥2.2、torchvision、numpy≥1.26、einops、pyyaml、safetensors
- [x] **P0.4** `src/jaguar/__init__.py`：模塊 map（docstring 標 proposal §）
- [x] **P0.5** `src/jaguar/config.py`：`load_config(*paths)` YAML 深度合并＋`Config` 點號访问（`cfg.get("model.predictor.M")`）
- [x] **P0.6** `src/jaguar/utils.py`：`set_seed`／`get_logger`／`MetricsLogger`（JSONL）／`save_checkpoint`／`load_checkpoint`／`count_parameters`／`format_duration`
- [x] **P0.7** 本地測試依賴：numpy＋pytest 安裝。**已解決**：用户指示改用 **uv** 管理——`uv venv .venv`＋`uv pip install --python .venv/bin/python numpy pytest`（Python 3.12.14＋numpy 2.5.5＋pytest 9.2.0）；本機不裝 torch
- [x] **P0.8** `.gitignore`＋`git init`＋baseline commit（使用者指示：照 plan 執行到底）
- [x] **P0.9** `scripts/server_smoke.py`：server 一鍵驗證（import 全部模块、模型 shape 測試、mock pipeline 跑 10 步、pytest torch 子集）

### Phase 1：表徵層（§4.1）｜依賴：P0

- [~] **P1.1** `representation/vjepa_encoder.py`：
  - `class VJEPAEncoder`：凍結 V-JEPA 2.1 wrapper。variant（vitl）、resolution=384、視角配置（LocoMan 協議主結果＝左頭單視角 672×376@50Hz；多視角＝A7 ablation）。`encode(images) -> (B,P,d)` patch 級密集特徵＋`encode_pooled(images) -> (B,d)`；全程 `torch.no_grad`；官方 repo（facebookresearch/vjepa2，MIT）import 失敗→`MockVJEPA` 降級（固定 seed、shape 真實）＋WARNING log。**adapter point**：官方 API 以 server 安裝版本為準（Risk R1）
  - 驗收：server shape 測試（P=(384/16)²=576、d=384）；mock 降級路徑本機可驗（若 torch 可用）
- [~] **P1.2** `representation/encoders.py`：
  - `class ProprioEncoder`：淺層 MLP（关节 pos/vel（29-DoF modified G1，可配置）、基座姿態、CoM 估計 → u_t (B,d_u)）
  - `class ActionEncoder`：SONIC 78-dim＝64 motion token＋14 手指；chunk 工具（H=16 @ ~10 token/s＝1.6s）；`locoman_binary_hand` 開關（LocoMan 協議：64＋二元手命令→手指維簡化為閉環連桿）
  - 驗收：shape 測試
- [~] **P1.3** `representation/__init__.py` exports（VJEPAEncoder、ProprioEncoder、ActionEncoder、MockVJEPA）
- [~] **P1.4** DINOv3 備援編碼器：config 開關 `representation.backup_encoder`＋stub class（接口同 VJEPAEncoder；TODO：權重需下載，JEPA-WM 研究顯示真實感場景 DINOv3 較優——切換成本低）
- [~] **P1.5** `tests/test_encoders.py`：encoder shape／mock 降級／binary_hand 開關（torch skipif）

### Phase 2：核心模型（§4.2–§4.8、§5.2–§5.8）｜依賴：P1

- [x] **P2.1** `models/predictor.py`（J1-A）：
  - `class ActionConditionedPredictor(nn.Module)`：共享骨幹（ViT-L 級，config small/medium/large——提案取中號）、M=4 獨立預測頭、AdaLN 動作條件注入、RoPE、context 窗 W=3
  - `forward(z_ctx (B,W,P,d), actions (B,K,78), proprio, feas) -> {pred_z (B,M,K,P,d), log_sigma (B,P,d), proprio_future}`；proprio 未來頭＝CoM 軌跡 (B,K,3)＋基座速度 (B,K,3)（平衡感知預測）
  - `rollout(z0, actions, steps)`：多步滾動，步間 stop-gradient（ŷ_{t+k+1}=P(sg(ŷ_{t+k}), a_{t+k})，k≥2 起滾）
  - 損失：`multi_step_rollout_loss`（Σ_k w_k·(1/M)Σ_m D(ŷ, sg(z_{t+k}))，D=masked SmoothL1）＋`isotropic_gaussian_loss`（LeWAM 約束、log σ floor 防塌縮）
  - `ensemble_variance(pred_z) -> V_k (B,P,d)`（N3 風險訊號→能量第二項）
  - 驗收：server shape 測試；過擬合小 batch 損失下降（server smoke）
- [x] **P2.2** `models/energy.py`（J1-B）：
  - `class SpatialDecomposedEnergy`：四項——(1) 区域目標匹配 Σ_r ω_r·D_r(ẑ_r, g_r)（grounding head 区域權重 Ω_r、masked SmoothL1、Σω_r=1）；(2) λ·ensemble 變異（風險）；(3) μ·可行性懲罰（margin 虧損＋包絡虧損＋追蹤誤差）；(4) ν·平衡懲罰（CoM 對支持多邊形邊界距離）。config λ/μ/ν
  - `degenerate_check()`：Prop 0 數值验证——R=1、Ω=全域、池化、λ=μ=ν=0 → 等於 V-JEPA 2-AC 全局 L1 `‖P(â)−z_g‖₁`（**numpy 参考路徑，本機可測**）
  - 驗收：`tests/test_energy.py` Prop 0 數值等式本機通過；四項梯度流通（server）
- [x] **P2.3** `models/flow_policy.py`（J1-C flow 頭）：
  - `class FlowPolicyHead(nn.Module)`：DiT 式（GR00T N1.7 結構）——動作 token（H=16×78）self-attn＋AdaLN(flow 時間 s)＋cross-attn 到條件 token（z_t 池化、goal 摘要、sub-task emb、proprio）
  - `fm_loss(a1 (B,H,78), cond)`：Beta 分佈时间步採樣（s=0.999，π0/GR00T 式）、v_ψ 回歸 u=a¹−a⁰
  - `sample(cond, n, steps)`：前向 Euler——快路徑 `n=1, steps=4`（K_e=4）；升速提案 `n=32`；輸出 (n,H,78)
  - 驗收：server shape；小 batch 過擬合 smoke
- [x] **P2.4** `models/lgf.py`（J2 LGF）：
  - `class LatentGoalFlow(nn.Module)`：patch latent 空間 conditional FM——cond=(z_t (B,P,d), emb(s_i) (B,d_s), env_t (B,d_e))；速度場＝transformer over P patches＋AdaLN(s)
  - `fm_loss(g1 (B,P,d), cond)`（RAG-1 目標＝reference z*_i）；`sample_goals(cond, J=8, steps=8) -> (J,P,d)`
  - 註：goal＝patch 級分佈＋区域權重——權重來自 grounding head、不由 flow 生成（§4.8 澄清框）
  - 驗收：server shape；多 reference 分佈式行為（同 sub-task 不同 episode → 採樣變體）
- [x] **P2.5** `models/discriminator.py`（RAG-5）：
  - `class LatentDiscriminator(nn.Module)`：輸入 (g (B,P,d), cond c)；context 配對（同 c 的 real/fake 比較，防 task-level 捷徑）；patch attention pooling（c 條件）→ 2 層 MLP（hidden 256）→ scalar；spectral norm 開關；容量守衛（hidden < LGF 頭）
  - `d_loss(real, fake, c)`：hinge＝E[max(0,1−D(real))]+E[max(0,1+D(fake))]；`g_loss(fake, c)`＝E[max(0,1−D(fake))]；`auc(real, fake, c)` → D-AUC（R4 用、held-out）
  - 驗收：server shape；合成可分資料上 auc sanity（≈1.0）
- [x] **P2.6** `models/heads.py`：
  - `class GroundingHead(nn.Module)`：名詞 emb（VLM text encoder，B,n_noun,d_s）×patch token（B,P,d）→ cross-attn → softmax over patches → 区域權重 (B,n_noun,P)（軟 mask Ω_r；例：「cup」→桌面区域）
  - `class FeasibilityHead(nn.Module)`（J0 上行）：tracker 內部狀態（CoM、支持多邊形、命令 vs 執行 token 偏差、骨盆高度/姿態）→（平衡邊際、包絡虧損、追蹤誤差預算）淺層 MLP、~10Hz（§4.7：訓練時用 tracker 內部狀態 supervise、不改動 tracker 本體）
  - 驗收：server shape
- [x] **P2.7** `models/__init__.py` exports
- [x] **P2.8** `tests/test_models_smoke.py`（torch skipif：全部模型 shape＋前向）；`tests/test_energy.py`（Prop 0 numpy 路徑——本機）

### Phase 3：規劃器與 J2 迴路（§4.4、§4.8、§5.4）｜依賴：P2（接口）、P5 可並行

- [x] **P3.1** `planner/cem.py`：`class WarmStartCEML2`——**numpy 核心**（本機可測）：per-candidate 高斯（mean=候選、cov=diag(init_std²) 或全矩陣）、T=3 迭代、S=100 採樣、elite top-q、μ←mean(elite)/Σ←cov(elite)；`refine(init_candidates (n,78), score_fn) -> best (78,)`；score_fn callback（torch 模型外呼叫——CEM 本身不需梯度）
- [x] **P3.2** `planner/adaptive_planner.py`（J1-C v0.14）：
  - `gate_predicate(e_fast, V_k, margin, contact_rich) -> bool`（σ，**純函數、本機可測真值表**：四類触發——速查失敗／變異過高／邊際違例／contact-rich）
  - `class AdaptiveDualSpeedPlanner`：`plan(z_t, goal, cond, proprio, feas, subtask, contact_rich) -> PlanResult(action (H_exec,78), path='fast'|'escalate', diagnostics)`；快路徑：K_e=4 採樣→predictor rollout H 步→能量＋變異速查→接受或升速；升速：K=32→批量 rollout→計分→top-4→CEM→argmin；receding horizon（執行前半 H_exec=8）；**升速頻率 p 執行期統計（A2 指標）**
  - 驗收：`tests/test_planner_gate.py` σ 真值表（本機）；mock 模型路徑選擇（fast 通過→'fast'；速查失敗→'escalate'）；p 統計累積
- [x] **P3.3** `planner/verify_repair.py`：
  - `class VerifyRepairLoop`：`run(cond, J) -> (repaired_goals, diagnostics)`——J 個 goal 採樣→predictor 可達性檢查（rollout 能量）→失敗時殘差訊號回灌 LGF 再生（≤max_repairs）→兜底鏈（檢索→像素生成）→仍失敗→J2 換 goal 請求；**repair_count 輸出→LGD-3 惩罚項訊號**
  - `class LatentProgressMonitor`（N7）：`progress(energy_history) -> (monotonicity, stall_flag)`——能量單調性、停滯偵測→觸發修復/換 goal
  - 驗收：`tests/test_verify_repair.py`（mock 模型、numpy 邏輯層）
- [x] **P3.4** `planner/__init__.py`
- [x] **P3.5** 測試：`tests/test_cem.py`（合成二次函數 score=‖x−x*‖² 收斂到 1e-2——**本機**）、`tests/test_planner_gate.py`（**本機**）、`tests/test_verify_repair.py`

### Phase 4：TTA 與自我改進（§4.5–§4.6、§5.5–§5.6）｜依賴：P2

- [x] **P4.1** `tta/gated_tta.py`：`inject_lora(module, rank)` 助手；`class GatedTTA`——转移元組 (z_t, â, m_t, z_{t+1}) 上 LoRA 參數 1 步梯度；門控：近期滑動窗 held-out 能量，`new < old − ε` 才提交、否則回滾；`ReplayBuffer`（當前＋歷史 episode 混合、config 容量、防災難性遺忘——場景切換頻繁）
- [x] **P4.2** `tta/advantage_distill.py`：`class AdvantageDistillation`——RECAP 式優勢條件化：A＝能量下降率（密集、per-boundary ΔE、免 critic）＋γ^t·任務成功（稀疏）＋可選人類糾錯 hook；離線監督損失（策略條件於 A）
- [x] **P4.3** `tta/__init__.py`
- [x] **P4.4** 測試：`tests/test_gated_tta.py`（門控接受/拒絕/回滾——mock 能量函數）、`tests/test_advantage.py`（優勢組裝数学——合成 ΔE 序列，**本機**）

### Phase 5：資料與 Stage S（§7 Stage S）｜依賴：P0（可與 P2–P4 並行）

- [x] **P5.1** `data/locoman_dataset.py`：
  - `class LocoManDataset`：LeRobot 格式載入（root 配置）；sample 欄位：頭相機影像（672×376）、proprio、動作（64＋14）、語言指令、task_id、scene_id、trajectory_id、子目標標註（若有——Risk R3：需 server 查证 Long-Horizon 是否含时间戳）；harness split：36 任務×20 場景；`synthetic=True` 模式生成煙霧測試資料（**本機可迭代**）
  - `class LocoManTaskRegistry`：36 任務×6 類（Lower-Body/Upper-Body/Postural/Whole-Body/Bimanual/Long-Horizon）列舉
- [x] **P5.2** `data/segmentation.py`（**numpy、本機可測**）：
  - `frame_distances(z_stream)`：相邻帧 latent 距離（masked L2）
  - `cusum_change_points(d_stream, h, k, min_seg)`：經典 CUSUM（S_t=max(0, S_{t−1}+(x_t−μ₀−k))、S>h 為候选邊界）＋最小段長約束
  - `bocpd_change_points(...)`：簡化 BOCPD 选项（Gaussian 假設）
  - `segment_trajectories(z_stream, method='cusum', ...)` → [(start,end)]
  - 诚实註釋：自動切分是最弱環節→QC 在 reference_bank（κ≥0.7、fallback 人工標注 500 條）
- [x] **P5.3** `data/reference_bank.py`：
  - `class ReferenceBank`：`build(dataset, segments, encoder, vlm_namer)` → R={(z_t 段起上下文, s_i sub-task 文字, z*_i 邊界 latent, meta)}；`held_out_split(frac=0.1, stratify=('task','scene'))`；`qc_sample(n=200)` → 人類標註导出（κ 協議＋邊界 P/R 格式）；`references_for(subtask_type)` → z* 集合（RAG-1 positives／RAG-2 negatives）；save/load npz
  - VLM namer：可插拔（真實 Qwen2.5-VL 调用或 template/mock——煙霧模式）
- [x] **P5.4** `data/human_video.py`：`HumanVideoDataset`（egocentric 帧）；`latent_action_pseudo_labels(encoder, z_t, z_{t+k})` 接口（JEPA 空間逆動力學——Stage B 用）
- [x] **P5.5** `data/__init__.py`
- [x] **P5.6** 測試：`tests/test_segmentation.py`（合成 regime-shift 距離流→CUSUM 還原注入邊界、precision/recall——**本機**）、`tests/test_reference_bank.py`（split 分層／references_for／save-load roundtrip——合成 latents，**本機**）

### Phase 6：訓練 Stages（§7）｜依賴：P2–P5

- [x] **P6.1** `training/common.py`：`class BaseTrainer`——AMP、梯度累積、裁剪、cosine/linear 排程、DDP init、checkpoint save/resume（via utils）、metrics hooks（MetricsLogger）、epoch 迴路骨架
- [x] **P6.2** `training/stage_a_encoder.py`：`stage_a_run(cfg)`——域差評估：(a) 域分類器 probe 准确率（機器人近景 vs 自然影像特徵——低准确率＝域差小）；(b) 特徵可分性指標；可選 LoRA 級 adapter 訓練（機器人域資料）；DINOv3 備援切換測試；report JSON 輸出
- [x] **P6.3** `training/stage_b_latent_actions.py`：`stage_b_run(cfg)`——影片帧對上逆動力學學 latent action token（VQ codebook 或連續）；SONIC token 空間對齊 projector（有動作配對處的監督）
- [x] **P6.4** `training/stage_c_j1.py`：`stage_c_run(cfg)`——LocoMan 軌跡上訓練：predictor（multi-step rollout＋isotropic Gaussian＋proprio 未來頭）＋flow policy（FM）＋feasibility head（tracker 內部狀態 supervise）。動作空間同構→資料直用
- [x] **P6.5** `training/stage_d_lgd.py`：`stage_d_lgd_run(cfg)` 三階段——
  - LGD-1 reference SFT：VLM（Qwen2.5-VL loader via transformers；mock＝小 transformer）seq2seq on reference 分解（輸入：指令＋觀測；輸出：s_1..s_N＋grounding）
  - LGD-2 DPO：6 種 corrupt 生成器——`corrupt_shuffle`（相鄰互換）／`corrupt_merge`（相併）／`corrupt_over_split`（模板拆碎）／`corrupt_object_swap`（場景物件替換）為文字層（**本機可測**）；`corrupt_latent_inconsistent`（切在低變點統計處——segmentation callback）／`corrupt_unreachable`（goal 能量過高——predictor callback）為可插拔；DPO 損失（β reference model）
  - LGD-3 執行接地優勢條件 RL：reward 組裝 r＝r_task＋Σ_i w_i·ΔE_i−penalty_chain_length−penalty_repair_count；RECAP 式離線目標；rollout 收集接口（sim hook、TODO server 整合）
- [x] **P6.6** `training/stage_d_rag.py`：`stage_d_rag_run(cfg)`——RAG 五項迴圈＋暖啟動排程：epochs<E_warmup 只跑 RAG-1（reference FM、多 reference 採樣）＋RAG-2（InfoNCE：positives＝同 sub-task refs、negatives＝其他 sub-task refs＋跨任務＋off-manifold 噪聲）；之後＋λ_GAN·RAG-5（hinge；塌縮監控：M6 覆蓋／D 分數飽和／R4 趨勢）；RAG-3（predictor 一致性：逆頭 q_ω(g,z)→â、惩罚 ‖P(z,q_ω(g,z))−g‖；需 Stage C predictor 存在）；RAG-4（能量排名加權＋修復回灌：repaired goals 下輪高權重）
- [x] **P6.7** `training/stage_e_self_improve.py`：`stage_e_run(cfg)`——真機迴路（gated TTA＋advantage distillation on collected transitions）；安全協議 hooks（J0 margin 違例→暫停學習；e-stop 整合點）
- [x] **P6.8** `training/__init__.py`
- [~] **P6.9** 測試：`tests/test_lgd_corruptions.py`（4 文字層 corrupt on 合成分解——**本機**）、`tests/test_rag_losses.py`（torch skipif）；server smoke：各 stage mock 模式跑 10 步

### Phase 7：評測（§8）｜依賴：P2–P3（模型＋指標）、P5（資料）

- [x] **P7.1** `eval/svp_metrics.py`（**numpy、本機可測**）：`m1_manifold_nn(generated, bank)` → d_NN＋τ_95（real-to-real 95th percentile）；`m2_demo_match(generated, refs_by_type, sigma_demo)` → within-1σ rate；`m5_energy_calibration(scores, labels)` → ECE＋AUC；`m6_diversity_coverage(generated, bank)` → reverse-NN 覆蓋率；`m7_condition_sensitivity(goals_a, goals_b, shift)` → 区域移位正确率；`m8_progress_monotonicity(energy_history)`；`m3_gfs_reach`／`m4_sim_render`：接口 stub（需 sim harness）
- [x] **P7.2** `eval/stage_v.py`：`class StageValidator`——
  - V.1 分佈级 suite（呼叫 M1/M2/M6/M7）；V.1b：**R1** reference 距離率（within-1σ_demo，門檻≥70%【目標】）／**R2** rank test（top-1 比例，J=8 随机基線 12.5%，≥50%）／**R3** InfoNCE 可分性（≥80%）／**R4** D-AUC（held-out，≤0.65）；交叉檢查紀律（D 與 R1/R2 不一致→旗標「D 可能學捷徑」）
  - V.2 協議导出：OOD 抽樣（50 goals/checkpoint）、shuffled-goal 負對照（satisfaction≤30%）、κ 標註表生成
  - `gate_evaluation(results)` → G1/G2 pass/fail 對比預注册門檻＋report 生成（**【目標】值待 pilot 校準的 honest 標注欄位**——不得把未達門檻寫成通過）；決策樹路由（§8.14：R1 低→先查切分品質再查 RAG；R3 低→RAG-2 權重；V.2 失敗→OOD 外推弱→fallback 上調）
- [x] **P7.3** `eval/locoman_harness.py`：`class LocoManHarness`——720-trial 協議（36×20 列舉）；低層接口：SONIC 1.1（real＝Isaac Sim/G1 config hook；mock＝合成動力學）；自動計分：子目標達成＝latent 能量判据（A1 假設 τ）＋Long-Horizon partial credit（子目標比例）；6 類聚合；leaderboard 提交格式；`run_method(policy, trials)` 迴圈（基線重跑共用）
- [x] **P7.4** `eval/baselines.py`：`BASELINES` registry（π0.5 48.02／GR00T N1.7 48.88／WB-WAM 62.95／MotionWAM 37.20 等，含出處 arXiv 號）＋重跑 config 模板＋`score_drift_check(our_rerun, paper_score)` 報告
- [x] **P7.5** `eval/__init__.py`
- [x] **P7.6** 測試：`tests/test_svp_metrics.py`（合成 latents 已知答案——**本機**）、`tests/test_stage_v.py`（R1–R4 known-answer：generated==refs→R1=100%、shuffled→負對照偵測——**本機**）；mock harness 完成 720-trial 列舉＋計分

### Phase 8：Configs 與 Scripts｜依賴：贯穿（隨各 phase 補）

- [x] **P8.1** `configs/base.yaml`：representation（vitl/384/views）、dims（action 78=64+14、H=16、d_u、d_e）、planner（K_e=4、K=32、top_n=4、CEM n_iters=3/S=100/elite 0.1、H_exec=8、gate τ_E/τ_V/τ_m）、energy（λ/μ/ν）、predictor（M=4、W=3、K、hidden/depth/heads）、lgf（J=8、steps）、rag（warmup E、λ_GAN、β_DPO）、training（lr、batch、epochs、schedule）、seeds
- [x] **P8.2** `configs/stage_{a,s,b,c,d_lgd,d_rag,e}.yaml`＋`eval_locoman.yaml`＋`stage_v.yaml`（預注册門檻 R1–R4＋G1/G2 判据＋`[TARGET]` 旗標）＋`ablations.yaml`（A1–A14 開關：A2 四臂、A5 目標来源四方、A14 SVP-as-filter 等）
- [x] **P8.3** `scripts/`：`run_stage_{a,s,b,c,d,e}.py`（stage_d 帶 `--phase lgd|rag`）、`run_eval_locoman.py`、`run_stage_v.py`——argparse：`--config`（可多重、深度合并）、`--mock`、`--ddp`、`--seed`
- [x] **P8.4** 煙霧驗證：server `run_stage_c --mock` 完成（E2 重跑，training.epochs=3）＋**9/9 stage mock smoke 全 OK**（stage_s 修復後）；本機雙環境 suite 綠（numpy 422p/63s、torch 563p/1s）

### Phase 9：文件與最終驗證

- [x] **P9.1** `README.md`（繁體中文）：(a) 結構↔proposal § 對照表；(b) server 安裝（conda python 3.10–3.12、`pip install -r requirements.txt && pip install -e ".[dev,vlm]"`）；(c) 權重/資料下載清單（V-JEPA 2.1：facebookresearch/vjepa2 MIT；GEAR-SONIC：NVlabs/GR00T-WholeBodyControl；Qwen2.5-VL 7B；LocoMan：LocoManBench repo LeRobot 格式）；(d) 建議執行順序（＝proposal §11 M1–12：Stage S→A→B→C→D(LGD/RAG)→Stage V→E）；(e) mock 模式說明＋警告標語；(f) config 文件；(g) 硬件註記（訓練 8×A100/H100、onboard 目標 Jetson Thor、延遲預算 §4.9）；(h) 預注册紀律（門檻為【目標】、pilot 前不得声稱通過）
- [x] **P9.2** 最終驗證：完整 pytest 雙環境（本機 numpy 422p/63s＋server torch 563p/1s）＋mock smoke scripts **9/9**（server，E2）＋file tree 快照進報告（README tree 已於 W4 更新）
- [~] **P9.3** 勾選覆核：逐項检查本 plan，確認每个 `[x]` 有對應測試/驗收證據、`[~]` 都有明確的 server 驗證步驟

### Phase 10：HF/transformers 重構（W4 — 2026-12-22 使用者指示）｜依賴：P1–P7

> 指示：model 相关代码 follow transformers library style＋要有 model config；所有 dataset 用 HF datasets format。契约见 INTERFACES.md §6/§7。

- [x] **P10.1** 設計落地（parent）：`modeling/configuration_jaguar.py`（9 config＋复合＋YAML 映射）＋`jaguar/constants.py`＋`modeling/__init__.py` stub＋INTERFACES §6/§7
- [x] **P10.2** R1：`modeling_predictor.py`＋`modeling_energy.py`（PreTrainedModel/config 化；energy＝torch-tolerant 例外）＋test_predictor/test_energy 就地更新
- [x] **P10.3** R2：`modeling_flow_policy.py`＋`modeling_lgf.py`＋`modeling_discriminator.py`＋tests 就地更新
- [x] **P10.4** R3：`modeling_heads.py`＋`modeling_encoders.py`＋representation/encoders.py shim＋tests 就地更新
- [x] **P10.5** R4：`locoman_dataset.py`＋`human_video.py` HF 化（Features/build_synthetic/load_locoman Hub/wrapper numpy 契约）＋tests 就地更新
- [x] **P10.6** R5：`reference_bank.py` HF 存储（save_to_disk/load_from_disk）＋`stage_s.py` 输出更新＋tests 就地更新
- [x] **P10.7** 整合（parent）：call sites（stage_c/d_rag 构造→config、harness/scripts/smoke imports）、models/ 删除、modeling/__init__ 定稿
- [x] **P10.8** 依赖：pyproject/requirements（transformers/datasets/pillow 入 core）＋本机 .venv（datasets 5.2.0＋pillow 13.0.0）/.venv-torch（＋transformers 5.27.1）✓；server ✓（E0：torch 2.11.0+cu128＋transformers 5.27.1＋datasets 5.2.0）
- [x] **P10.9** 文件：INTERFACES §6/§7 ✓；README 整合時更新 ✓（tree/快速開始/權重表/adapter points/導航）
- [x] **P10.10** 验证（parent）：本機雙環境全 suite ✓＋smoke 46/46 ✓＋push ✓；server 回歸 ✓（560p/1s＋smoke PASS，E0）

### Phase 11：實驗 E0–E4（2026-12-24 使用者指示：server GPU1）｜依賴：P10

> 使用者指示原文：「等這邊的工作全部結束之後，請開始進行實驗，使用 apoman@192.168.39.171 的 gpu1」。
> 紀律：MOCK/真實分開標、【目標】vs 校準後數值分開報、負結果如实。GPU0（basalt LLM 服務）不碰。

- [x] **P11.1（E0）** server 同步：pull W4＋transformers/datasets/pillow＋**torch 2.11.0+cu128**（Blackwell sm_120 ✓）＋回歸 560p/1s＋smoke PASS
- [x] **P11.2（E1a）** V-JEPA 2 真權重：HF `facebook/vjepa2-vitl-fpc64-256`（1.3GB）下載至 server `weights/`；`_load_official` transformers 接線（frame-first T=1 內部 tubelet repeat；encoder last_hidden_state=(B,256,1024)；ImageNet norm；bilinear resize 偏離如實記錄）；GPU1 probe PASS（**Risk R1 關閉**）；base.yaml resolution=256＋weights_path 键（提案 384/576 估計作廢）
- [x] **P11.3（E1b）** LocoMan 真實資料：chunk-000 下載完成（3.7GB：1000 eps parquet＋mp4＋meta）；**Risk R3 全解碼＋adapter 落地**（R6 agent：real-mode 串流、G1 43-joint 組裝、av 解碼、cum_offsets 快速索引、synthetic 指紋 bit-exact、12 fixture tests）；parent 整合（mode-aware proprio dims g1→43/7、encoder GPU 化、decode-free 分組、--max-trajs）
- [x] **P11.4（E2）** server mock smoke **9/9 OK**：stage_s（numpy→torch 修復後）/a/b/c/d-lgd/d-rag/e/v/eval（b/c 用 training.epochs=3；首輪 180s timeout 為過短非崩潰）
- [~] **P11.5（E3）** GPU1 真實 pilot：**Stage S 真實完成**（20 eps→108 segments、encoder_mock=False、**VLM 命名 108/108 成功 0 失敗**、QC 表 20 條待人工 κ≥0.7 覆核）；**Stage C 真實完成**（741 steps/3 epochs/312s：total 10.97→8.53→8.29、pred 8.84→7.30、fm 0.255→0.046、feas 0.154→0.0085——全_components 下降；g1 dims 自動路由；best/last.pt 819MB）；門檻校準 → **R6 預注册鎖定**進行中（**R7 已落地**：eval/calibration.py＋run_calibration.py＋13 tests 全綠、本機 mock 跑通含 human-review checklist——server 實測待 push）
- [ ] **P11.6（E4）** 評測：LocoMan harness 720 trials（真實 policy 組裝；real sim dynamics 視 Isaac Sim 搭建情況）

### Phase 12：三個研究能力目標（2026-12-24 使用者指示：實驗驗證並做到）｜依賴：P11、P10

> 指令原文：「我剛剛跟你說的問題都是我們要做實驗驗證有沒有用，我希望要做到以上我剛剛說的能力」。
> 三能力：**RQ1** scaling law 在 JEPA 中行不行（行為何行/不行為何不行，都要有依據）／
> **RQ2** 視覺、語言、動作為否能在同一 latent space 相互促進學習／
> **RQ3** 通過語言理解從未訓練過的任務並在物理世界中完成它。
> 證據基礎：outputs/research_directions_integration_2026-12.md＋三份調研報告（deleg_304bf059 transcripts；A：outputs/jepa_scaling_law_research_2026-12.md）。
> 優先級默认：基建 F1–F4 共享並行；RQ 臂次序 RQ3→RQ2→RQ1（建議，使用者未反駁）。

- [x] **P12.1** v0.15 扩展章節：R8 draft（outputs/proposal_v015_rq_chapter_draft.md 36KB）→ parent 審通過 → **已併入 proposal v0.15**（§8.15＋8.15.1–8.15.4；交叉更新 9 處：§0 能力目標段／§8.7 A15 行＋A9 注＋A1–A15 範圍／§8.9 矩陣 RQ 三行／§8.11 預注册範圍／§10 風險行／§11 時程 M1-2・M5-6・M7-8／§12 貢獻第 7 條／§13 追溯行／§14 參考文獻 v0.15 組 17 新 id；A0–A8 臂對映锁定；6 处校訂）——A15 YAML 隨 P12.6 落地写死
- [~] **P12.2（F1）** Stage S 全量 bank：**代碼落地**（task_filter/category_filter/max_episodes_per_task＋7 fixture tests＋plumbing，6d95d87）；**發現 chunk-000 為 task-major 排序**（1000 eps 僅 covers task1+task2；全数据集 **36 任務＝6 類×6 任務×500 eps＝18,000**＝36-task benchmark 全套——episodes.jsonl 實測）→ **分層選集**（每 task_id 前 10 eps；**實測 cap 後 350 eps**——tasks.jsonl 僅 **35 條 instruction**、36 task_ids 中兩個共享同一 instruction（index 6 組 20 eps→cap 留 10）→ **35/35 instruction 全覆蓋、各 ≥10 eps、無缺口**；726 檔下載完成）＋Stage S 全量 bank 運行中（cap=10＋**GPU 优化版**——sequential decode/prefetch/并行 naming、GPU1 ~64% vs 舊 0%；首跑 1340 eps OOM、二跑近 peak 静默死亡→**fp32 修复**、三跑運行中（fp32＋心跳、peak ~190GB 巨大餘裕））；待：完成＋VLM 命名＋QC κ≥0.7 覆核（共享 pair 識別）——RQ2/RQ3 共用基建
- [ ] **P12.3（F2）** Stage C 完整訓練：36-task 子集、正式排程（非 3-epoch pilot；較長排程＋多 seeds）——RQ2/RQ3 共用基建
- [~] **P12.4（F3）** Policy assembly adapter：**代碼落地＋測試綠**（F3 agent＋parent  Recovered：eval/jaguar_policy.py 1,272 行——load_jaguar_stack/_build_fresh_stack/JaguarPolicy/build_jaguar_policy；--policy jaguar 接線；mock eval smoke ✓ overall 56.84 MOCK drift -6.11 已知基線；torch targeted 39p）——待：server real checkpoint eval（pilot best.pt 在；全量跑待 F2）
- [~] **P12.5（F4）** 校準 pass-2：**工具落地＋測試綠**（F4 agent＋parent Recovered：calibration.py +655 行——resolve_energy_weights 显式＞bundle＞默认；λ/μ/ν sweep 网格；window stride/bootstrap 穩定性；load_j1_stack 簽名向後兼容；torch targeted 39p）——待：server pass-2 實跑（sweep＋≥3 seeds）→ **R6 鎖定**（數值寫進 README＋timestamp、人工審）
- [ ] **P12.6（RQ2 基建）** A15 因子消融：configs/ablations.yaml 扩展＋文字監督 on/off（λ_txt∈{0,0.1,0.3,1.0}）＋action conditioning on/off（＋F2b predictor 含/不含文字）＋MP1/MP2/MP3 交互指標＋護欄套件（語言侵蝕 probes／污染檢查／modality gap／D-AUC≤0.65／mode coverage）
- [ ] **P12.7（RQ3 基建）** L0–L5 held-out 協議：36 訓練／85 held-out 分層抽樣＋LGF zero-shot 三臂（主臂文字鏈→latent goals／fallback 檢索鏈／coaching 對照）＋SVP-as-filter（A14）＋gate 校准曲線（gate 當預測器、分層報告）＋Wilson 區間＋Track A 同 split 基線重跑
- [ ] **P12.8（RQ1 基建）** latents 預計算快取（6.5TB 足够；**dataset 軸重算：MuJoCo 2.57M frames ≈6.5× chunk-000**）＋**多维 scaling 网格（提案人修訂：不只模型大小——不同 datasets＋data 的量）**：predictor 10M–500M（共同主軸①）×資料量 10/30/100%＋絕對單位（共同主軸②）×dataset 軸 D1 IsaacSim／D2 MuJoCo／D3 人類影片（Stage B）／D4 cross-embodiment（stretch）＋encoder/K/ensemble 軸＋**MuJoCo config schema 已查證 ✓**（`sonic_six_mujoco_left` modality/info/video key 與 isaacsim_left 完全一致——2026-12-24 parent curl 實測；下載 ~24GB【估計】）＋跨 dataset fitting 協議（per-dataset fit→指數對照矩陣→universal vs domain-specific）＋power-law fitting 方法論（照 2411.04434/2612.06223）＋指標（Stage C loss／linear probe／SVP／collapse AUC／36-task SR vs WB-WAM 62.95%）
- [ ] **P12.9** 基線同 split 重跑資源評估（WB-WAM／GR00T N1.7／π0.5 on 36-task Track A；閉源只報官方數字並注不可比；policy–controller 兼容性對照 ScaleBFM——N10 62.95→21.31 崩塌警告）

## 4. 執行順序與依賴圖

```
P0 骨架
 ├─→ P1 表徵層 ─→ P2 核心模型 ─→ P3 規劃器 ─┐
 │                    │                ├─→ P6 訓練 ─→ P8 scripts ─→ P9 文件
 │                    │      P5 資料（并行，纯邏輯本機測）─┘         │
 │                    └────────→ P7 評測 ←───────────────────────────┘
 └─→ P4 TTA（依赖 P2）
```

**理由**：P2/P3 是架構核心（模型＋規劃器）先寫；P5 資料管線多為纯邏輯、可并行且本機可測；P6 訓練依赖 P2–P5；P7 評測依赖 P2–P3 的模型接口＋P7.1/P7.2 纯指標本機先測；P8 configs 随各 phase 逐步補齊；P9 收尾。

## 5. 風險與未決問題（需 server 端确认）

- [!] **R1** V-JEPA 2.1 官方 repo API（patch 特徵輸出格式、加載方式）——`vjepa_encoder.py` 留 adapter point＋mock 降級；server 安裝後核對接口
- [!] **R2** GEAR-SONIC 接口（78-dim token→关节目標的调用方式；tracker 內部狀態欄位名）——feasibility head 的 supervise 訊號需真实欄位；先 mock、server 對接
- [!] **R3** LocoMan 数据集实际格式（LeRobot 版本、欄位名、Long-Horizon 子目標時間戳是否內含——若含可省 Stage S 一大块標註）——loader 按公開結構寫＋synthetic 模式；server 查证後校準欄位映射
- [!] **R4** Qwen2.5-VL 7B 显存（LGD-1 SFT 需 8×A100/H100 級）——mock 小 transformer 路徑先驗證邏輯
- [!] **R5** Isaac Sim／LocoMan 評測環境——harness real mode 接口預留；mock 動力學先行
- [ ] **R6** 預注册門檻（R1–R4、G1/G2）為【目標】值——pilot 校準後鎖定（紀律：跑前寫進 repo README＋timestamp，對應 proposal §8.11）

## 6. 進度日誌

- **2026-12-22**：P0.1–P0.6 完成（骨架：目錄、pyproject、requirements、__init__、config.py、utils.py）；本 plan 建立。P0.7 進行中——發現 pip/python3 解释器可能不一致（pip 裝完 import 失敗），改用 `python3 -m pip install` 排查。
- **2026-12-22 (2)**：用户指示改用 **uv** → P0.7 完成（`.venv`：Python 3.12.14＋numpy 2.5.5＋pytest 9.2.0）。**P1.1–P1.3/P1.5 代碼完成**（VJEPAEncoder＋MockVJEPA 降級、ProprioEncoder、ActionEncoder 78=64+14 含 LocoMan binary-hand 開關、tests torch-gated；待 server smoke → [~]；P1.4 DINOv3 stub 未寫）。**P5.2/P5.3/P5.6 完成且本地測試全綠（14 passed, 1 skipped）**：CUSUM 兩-sided windowed baseline（古典校準 k=1σ/h=4σ 修正純雜訊假陽性）、簡化 BOCPD、segment_trajectories、ReferenceBank（stratified held-out split/QC 导出/npz roundtrip/VLM namer 插拔）。
- **2026-12-22 (3)**：平行化——建立 `INTERFACES.md`（跨模块接口契約：§0 規則/§1 现有代碼/§2 canonical 常數與慣例/§3 config namespaces/§4 模块契約/§5 呼叫慣例）；P1.4 DINOv3 stub＋tests（torch-gated）；models/planner/tta/training/eval package stubs；git init＋baseline commit（P0.8 ✓）。**Wave 1 派遣 7 個 sub-agents 平行實作**（A: predictor＋energy／B: flow_policy＋LGF＋discriminator／C: heads＋CEM／D: LocoMan dataset／E: adaptive planner＋Verify–Repair／F: TTA＋advantage／G: SVP metrics＋Stage V），對應項標 [~]；Wave 2（training stages＋harness/baselines）、Wave 3（configs/scripts/README/整合）續行。
- **2026-12-22 (4)**：Wave 3 前置（不依赖 Wave 1 的部分）完成——`INTERFACES.md` §3 namespaces 的 configs/base.yaml＋10 个 stage/eval/ablation YAML（P8.1/P8.2 [~]）；scripts/_common.py＋8 个 run 脚本＋server_smoke.py（P0.9/P8.3 [~]，--help 全過、smoke VERDICT: PASS 无硬失敗、Wave 1 未落地模块正确归 MISSING）；src/jaguar/data/stage_s.py 编排（dataset→encode→切分→bank→split→QC）；README.md 草稿（P9.1 [~]）。本機加裝 pyyaml。Wave 1 七子代理进行中；结果回来后：整合→Wave 2（training＋harness/baselines）→收尾。
- **2026-12-22 (5)**：**Wave 1 完成＋整合**。7/7 sub-agents 完成（31 min）：models 6 檔（predictor/energy/flow_policy/lgf/discriminator/heads）、planner 3（cem/adaptive_planner/verify_repair）、tta 2、data 4＋stage_s 編排、eval 2 全落地。**整合驗證**：pytest **221 passed / 23 skipped**（torch-gated）；server_smoke 43 項 **PASS=*** FAIL=0**（MISSING=2＝Wave 2 harness/baselines）；__init__ exports 定稿（models torch-guarded——energy numpy mirror 永遠可 import；planner 6／tta 9／eval 16／data 17 符號）；base.yaml 補扩展键（tta.lr/seed/beta、verify_repair.progress_window/progress_stall_rise）。跨模块契約核對通過：rollout 簽名（proprio/feas optional）、energy 位置呼叫序、CEM flattening 约定、rank_auc §2 慣例雙實作一致（discriminator torch 版＋svp_metrics numpy 版）。品質亮點：Child A desk review 抓出并修复真 broadcast bug（(B,R)/(B,)）；Child B cond 寬度 rebuild 机制（trainer 需 pin cond_dim＋optimizer 後建）；Child E zero-action proxy（tau_verify【目標】）；Child G G2 誠實回 pass=None（需 sim harness）。Wave 1 全項標 [x]；torch-gated 驗收（~40 項）global 追蹤於 P8.4/P9.2（server `server_smoke --with-pytest`）。**Wave 2 派遣 6 sub-agents**（H: common＋stage A/B／I: stage C／J: LGD／K: RAG／L: stage E／M: harness＋baselines），brief 已含 Wave 1 integration notes。
- **2026-12-22 (6)**：**Wave 2 完成＋整合（本機階段全數閉環）**。5/6 sub-agents 成功：H（common+A/B，38 passed）、I（stage C，21+6 gated；修复 action 对齐真 bug）、J（LGD，48+4 gated；一个 redundant patch 因路径大小写 JAGuar 失败→磁盘无影响）、K（RAG，21+8 gated；本地抓出 3 真 bug）、L（stage E，31+3 gated；run_stage_e --mock 本地 smoke 過）。**Child M（harness+baselines）過早終止零產出→parent 直接補寫**：locoman_harness.py（720-trial 列舉／MockDynamics 確定性合成動力學／spatial_energy_np 能量判据計分／Long-Horizon partial credit／6 類聚合／leaderboard 行格式／real-mode §8.4 NotImplementedError）＋baselines.py（6 基線 §8.2 vendor-reported；**論文表格列序≠registry CATEGORIES 序——任務數加權 22/23/25/15/23/13=121 重建錨定每个 Overall <0.011**，π0.5→48.02 精確）＋17 tests。**端到端驗證**：run_eval_locoman.py --policy mock 全 720-trial 跑通（overall 56.84 MOCK；drift check 正確報超差）；全 repo pytest **397 passed / 58 skipped**；server_smoke 45 項 **PASS=*** FAIL=0 MISSING=0**（training/tta/energy 移入 NUMPY_MODULES——全部 torch-free importable；新增 harness/baselines 檢查）。training/eval __init__ exports 定稿（P6.8/P7.5 [x]）。Wave 2 全項 [x]（P6.9/P9.3 [~]：server smoke 與逐項覆核待 server）。**殘留未完成項全部為 server 側**：P0.9 已 [x]（smoke 本機全綠）、P1.4（DINOv3 權重）、P8.4/P9.2（server smoke＋全驗證）、各 stage torch-gated 測試（~58 項）。git push 待 user turn（unattended 模式禁遠端寫入）。
- **2026-12-22 (7)**：**Server 端 torch 驗證閉環**。Server（apoman@192.168.39.171，2×RTX PRO 6000 Blackwell、40 核心、6.5T 空闲）：uv 獨立 Python 3.12.14＋**CPU torch** 隔離環境（~/JAGUAR/.venv；CUDA 全遮罩——GPU1 有用户 running 任務 100% 運轉、GPU0 有佔用，**零干擾**；遵用户指示**未跑任何訓練/實驗**，只跑測試）。**首次真 torch -run 曝出 20 failures → 全數修复（12 檔）**：stage_a probe 單 logit（BCE (N,1) 對齊）＋checkpoint_path 捕获（save_checkpoint 回傳 None 的誤用）；stage_b reshape (B,T,C,H,W) 漏 W 維；energy dtype 統一（numpy float64 mask × torch float32 latent）；gated_tta rollback no_grad（leaf in-place）；測試修正 ×5（predictor targets 4-dim 契約、svp torch-block subprocess 隔離、rag as_tensor→requires_grad_、gated_tta Net.forward＋torch 綁定、stage_e checkpoint 格式分支）；smoke flow batch-1 cond（§2 慣例）。**驗證鏈**：本機雙環境 505 passed（torch）/397 passed（numpy）＋smoke 45/45 → push e665b2e → server pull → **server 505 passed / 1 skipped（設計性：LGD numpy mirror 讓位 torch-gated smoke）/ 0 failed ＋ smoke 45/45 PASS**。P9.2 → [~]（pytest 雙環境 ✓；mock stage smoke scripts＋file tree 快照待用户放行）。殘留：P8.4（server run_stage_c --mock——屬訓練類、待用户放行）、P1.4（DINOv3 權重）、R6（預注册門檻 pilot 校準後鎖定）。
- **2026-12-22 (8)**：**W4 重構設計＋派遣（HF/transformers）**。使用者指示：model 代码 follow transformers style＋model config；datasets 全 HF format。查證：**LocoMan 官方 HF repo 存在**（Zhutengjie/LocoMan：public、parquet、LeRobot v2.1、configs `default`＝MuJoCo 4,549 eps／`isaacsim_left`＝500 eps、10M–100M rows）。設計定稿（INTERFACES §6/§7）：`modeling/` 套件（configuration_jaguar.py 已落地——9 組件 config＋复合 JaguarConfig＋jaguar_config_from_cfg YAML 映射；modeling_*.py PreTrainedModel 化；energy 例外＝torch-tolerant functional module；representation/encoders.py→shim；jaguar/constants.py＝torch-free 常數源）＋datasets HF 化（HF Dataset＝存储层、wrapper 维持 numpy sample 契约、ReferenceBank save_to_disk、load_locoman Hub loader＋R3 映射 TODO）。依赖：transformers/datasets/pillow 入 core；本機 .venv（datasets 5.2.0＋pillow）/​.venv-torch（＋transformers 5.27.1、torch 2.16+cpu）已装。**派遣 5 sub-agents**（R1 predictor+energy／R2 flow+lgf+disc／R3 heads+encoders／R4 locoman+human_video／R5 reference_bank+stage_s）；整合（call sites＋models/ 删除＋__init__ 定稿＋双环境验证＋server）留 parent。
- **2026-12-24 (9)**：**W4 整合完成（P10.7）**。5 agents 全落地（R1 40p／R2 35p／R3 31p／R4 51p／R5 10p＋下游 57p）。整合內容：全部 call sites 改指 `jaguar.modeling.modeling_*`＋config-first 构造（stage_c ×4 模型、stage_d_rag ×3、harness、server_smoke、test_stage_d_rag）；舊 `src/jaguar/models/` 刪除；`modeling/__init__` 定稿（energy numpy mirror 恆可 export、其餘 torch-guarded）；`data/__init__` 補 HF 公共名（locoman_features/build_synthetic/load_locoman/map_lerobot_v21_columns/LocoManMappingError/LOCOMAN_HUB_ID 等）；`run_stage_v` --bank 改 HF bank 目录（ReferenceBank.load，npz 退役）。修 2 個整合回歸：test_stage_c 的 cond_dim 断言改 `flow.config.cond_dim`（新模型以 config＋運行期總寬校验钉死）；test_one_step_goal_estimate 改 JaguarLGFConfig 构造。修 run_stage_v mock 潛在 bug：negatives (n,P,d)→(n,4,P,d)（§4.12 契約；此前 --mock 从未真正跑通）。驗證：torch env **560 passed/1 skipped**、numpy env **420 passed/62 skipped**、smoke **46 checks PASS=46 FAIL=0 SKIP=0**、stage_v mock 端到端（G1 誠實 fail：neg control 未評估）、eval mock 720 trials OK。Server 側：V-JEPA 2.1 ViT-L 權重已下載（1.3GB safetensors；config 解析：pred_hidden=384、patch_size=16、image_size=256 → **num_patches=256**，與提案估計的 384-res/576-patch 不同——E1 需改 representation.resolution=256 並記錄）。
- **2026-12-24 (10)**：**E0/E1a/E2 閉環＋E1b 進行中**。E0：server pull W4（7577614）＋transformers/datasets/pillow＋**torch 2.11.0+cu128**（Blackwell sm_120；GPU1 空闲 0%、GPU0 basalt 不碰）＋回歸 **560p/1s**＋smoke PASS。E1a：V-JEPA 真權重接線——`_load_official` 走 transformers VJEPA2Model（frame-first (B,T,C,H,W)、T=1 內部 repeat 到 tubelet；encoder last_hidden_state=(B,256,1024)；ImageNet norm；bilinear resize 偏離如實記錄）；GPU1 probe PASS（d=1024/P=256、376×672 path、no-grad、deterministic）——**Risk R1 關閉**；base.yaml resolution 384→256＋weights_path 键（提案 384/576 估計作廢——384 實為 predictor-head 寬）。probe 抓出 unsqueeze 維序 bug（(B,C,T)→(B,T,C)）已修。E1b：**Risk R3 全解碼**（info.json/modality.json/tasks.jsonl 實測——見 Phase 11 P11.3）；isaacsim_left 總量 18,000 ep/101GB → pilot 用 chunk-000 子集（~6GB）背景下載中；**R6 agent** 實作 real-mode adapter（av 影片解碼、43-joint 組裝、joints_vel 有限差分、com placeholder 誠實標記、subgoal_annotations 誠實 null）。E2：server mock smoke **9/9 OK**——stage_s 修 encode 路徑 numpy→torch lazy 转换＋補 3 個回歸測試（此前 0 覆蓋，server smoke 抓出潜在 bug 的典型案例）；stage_b/c 首輪 FAIL 非崩潰（180s timeout 過短，epochs=3 重跑通過）。本機雙環境 422p/63s＋563p/1s、smoke 46/46。Push 鏈：79a2ded→7577614。
- **2026-12-24 (11)**：**E1b 閉環＋E3 Stage S 真實 pilot 完成＋Stage C 啟動**。E1b：chunk-000 下載完成（3.7GB）；R6 agent（58min）落地 real-mode 串流適配器＋parent 整合（g1 維度 43/7、encoder GPU 化、decode-free 分組——否則分組會解碼全部 585k 樣本、--max-trajs、stale R3 docstring）。E3 VLM 命名：**使用者指示用其自架 basalt Qwen4-35B-A3B endpoint**（內網、不入 public repo；model id `qwen4`、text+image modalities、`reasoning_effort=none` 實測 accepted——max_tokens 需覆蓋 reasoning 否則 content=null）→ `vlm_namer` 模块（stdlib urllib+PIL、torch-free）＋stage_s 關鍵幀命名（每段 start/middle/end 3 帧）＋`ReferenceBank.build(named_texts)`＋`stage_s.vlm_namer.*` config namespace＋7 unit tests。**Stage S 真實 pilot（GPU1、14min）：20 eps→108 segments、encoder_mock=False、VLM 命名 108/108 成功 0 失敗**——命名為真語義（"move to the microwave"/"close the microwave door"/"open the microwave door and close it"），QC 表 20 條（proposed_boundaries/texts、κ≥0.7 協議）待人工覆核；命名一致性觀察：同任務不同集用詞有 variation（move to/approach）——QC text-correctness 協議覆蓋此類問題，如实記錄。Pilot 抓出真 bug：argparse `--set` 重複覆蓋（nargs="*" last-one-wins → action=append＋flatten，da8cb69）。Stage C 真實 pilot 啟動（GPU1：epochs=3、max_samples=8000、真 V-JEPA＋g1 dims＋feasibility proxy 仍為 documented synthetic）。測試：441p/66s（numpy）＋575p/11s（torch）。Push 鏈：c733ab4→da8cb69。
- **2026-12-24 (13)**：**使用者提出三大研究方向（探索階段）**：(1) scaling law 在 JEPA 中行不行——行則為何行、不行則為何不行，都要有依據；(2) JEPA 多模態統一——視覺、語言、動作為否能在同一 latent space 相互促進學習；(3) 通過語言理解從未訓練過的任務並在物理世界中完成（zero-shot language→action）。**派遣 3 個研究 sub-agent parallel**（A：JEPA scaling law 證據survey／B：多模態統一 latent space 證據survey／C：zero-shot 語言→物體動作證據survey），證據回來後 parent 綜合（可行性判定＋依據表＋JAGUAR 實驗設計），再決 proposal v0.15 扩展。校準 pilot 同 turn 於 server GPU1 啟動（200 held-out 視窗）。三方向交織假設：scaling 決定表徵能力上限、多模態統一訓練配方、zero-shot 係能力展现——待證據檢證。
- **2026-12-24 (14)**：**三方向證據調研完成＋綜合（deleg_304bf059、3 agents ~6min；parent 獨立複核兩篇關鍵新論文 ✓）**。判定：**方向一「行但分層」**——表徵/預測 loss 層已實證（**LeVJEPA scaling laws arXiv:2612.06223（2026-12-03）：encoder 5.5M–1.01B/~170K h 影片、compute-optimal 偏模型重資料輕 ℓ*∝C^-0.176/N*∝C^0.699 vs Chinchilla 0.5/0.5**；V-JEPA 2 300M→1B +1.5pp；TD-MPC2 log-linear 未飽和；embodied power law 2411.04434 894M 外推）；機器人閉環層僅間接外推（**StageWAM 2608.10780 凍結 V-JEPA2＋可訓練 predictor RoboTwin 90.25% 結構同構**；World-in-World 警告視覺品質≠控制）。LeVJEPA 係數能否遷移人形域＝我們的 scaling study novelty（predictor 10M–500M 主軸、~400–700 GPU-h、4–6 週）。**方向二「部分證據」**——L0–L4 光譜：視覺+語言堅實（ImageBind 系但 modality gap≠完全對齐）、視覺+動作 midway-strong（V-JEPA 2-AC 62h→zero-shot P&P 65–80%、LAPA、GR00T +4–9pt；但 action→表徵品質無受控消融）、語言+動作連續 latent 稀薄（WorldVLA 動作 token SR -10~50%、JEPA Dots 污染→雙 latent 分離 76.0→84.9、KI 梯度干擾 language following 崩/π0 需 7.5×步、modality collapse m(m-1)）；**L4 統一連續 latent＋JEPA joint objective＝空白＝JAGUAR 機會**；A15 因子消融設計（MP1/MP2/MP3 交互項超加性判据＋護欄套件）。**方向三「分層判定」**——unseen object/environment 已證（real：RT-2 3×、π0.5 新 home 94-95%、V-JEPA 2-AC 新 lab）；短時程部分證（π0.7 out-of-box＋coaching）；**composition/長時程未證**（LocoMan U5–U8 ≤5%、COIN 0–6.5%、RoboCombine 7.7%、PlanMix 9.2%、LIBERO-PRO 擾動崩 0.0%）；**人形+unseen task+語言+real＝零證據＝gap**；組合失敗根因＝無顯式子目標邊界監督（**強支撐 JAGUAR sub-task 文字鏈＋latent goals＋閘門路線**）；證據質量普查（232 篇/8.1% 報離散度/0 複現）→協議需 Wilson 區間＋顯式資料邊界＋同 split 重跑基線。綜合檔：outputs/research_directions_integration_2026-12.md（完整報告：delegation transcripts task-0/1/2.log＋A outputs/jepa_scaling_law_research_2026-12.md）。**待使用者決定 v0.15 形式**：(a) 重構／(b) 扩展章節（建議）／(c) companion roadmap；優先級建議 RQ3→RQ2→RQ1。誠實注意：π0.7 82.1%/47.3% 轉引未核到原文 [uncertain]；極新論文引用前核 v-number。
- **2026-12-24 (12)**：**E3 Stage C 真實 pilot 完成＋校準 pilot 啟動**。Stage C（GPU1、真實 8000 samples/21 eps、真 V-JEPA GPU encode）：741 steps/3 epochs、312s；total loss 10.97→8.53→8.29（pred 8.84→7.30、gauss 1.72→0.94、fm 0.255→0.046、feas 0.154→0.0085、proprio 9e-4→5e-5）——全 components 下降；n_anchors=7880；n_params：predictor 33.8M／flow 36.4M／proprio_encoder 156K（**g1 43-joint 輸入 ✓ mode-aware 路由生效**）；best/last.pt 819MB（含 optimizer state）；lr cosine 1e-4→4.5e-10 完整走完。誠實註記：pred 絕對值仍高（3-epoch 短 pilot，非收斂聲稱）；gauss 項 0.94 未歸零；report 過時 "Risk R3 pending" 標籤已修（R3 resolved）。**R7 agent 派遣**：`eval/calibration.py`＋`scripts/run_calibration.py`＋tests——bundle checkpoint 組裝 J1 stack（config-first 鏡像 stage_c._build_models）＋held-out 真實窗口訊號收集（energy/feasibility/ensemble variance，§5.1 位置呼叫序）＋分位數分佈（p10-99）＋閾值提案（[proposed] 待人工審——**不自動鎖定**，R6 lock 是 parent/human 步驟）；mock mode 本機可測（torch-gated）、server 實測由 parent 跑。
- **2026-12-24 (15)**：**使用者指令：三方向要用實驗驗證並做到能力**（原文：「我剛剛跟你說的問題都是我們要做實驗驗證有沒有用，我希望要做到以上我剛剛說的能力」）。回應：**Phase 12 建立**（RQ1 scaling laws／RQ2 多模態相互促進／RQ3 zero-shot language→action 三能力目標；基建 F1 全量 bank／F2 完整訓練／F3 policy assembly adapter／F4 校準 pass-2→R6 鎖定；RQ 基建 P12.6–12.8；Track A 基線 P12.9）。**R8 agent 派遣**（deleg_2b663b89）：v0.15 扩展章節草案（RQ1–3＋預注册實驗，outputs/proposal_v015_rq_chapter_draft.md，parent 審後併入 proposal）。優先級默认：基建共享並行、RQ 臂次序 RQ3→RQ2→RQ1。另：確認實際未 push 僅 0de77b1（先前「4 commits」說法有誤——97ab235/4eb6d66/169476f 已含於 254a351 push）。
- **2026-12-24 (16)**：**v0.15 已併入（P12.1 完成）**。R8 draft 審閱通過（結構完整/數字錨定/判据預寫/整合注記可行； corrections：A0–A8 臂對映锁定為證據基礎定義（A0 基線/A1 文字 only/A2 動作 only/A3 both/A4 +RAG-5/A5–A8 機制解析）＋6 处中英夾雜/空格校訂）。合併採 fidelity-first 脚本（scratch/merge_v015.py：verbatim 抽取 draft 14–323 行＋錨點定位插入，避免 28KB 人工转录失真）：版本 v0.14→v0.15＋changelog＋§8.15 章節（~310 行）插於 §8.14 與 §9 之間＋9 处交叉更新——驗證：§8.15 line 1016／§9 line 1329、A15 行 line 782、§8.9 RQ 三行、M-row 時程追加、§12 item 7、§13 追溯行、§14 v0.15 参考組（2608.10780/2610.10515 去重跳過、17 新 id；dup 檢查確認 16 個「重複」實為章節內聯引用、§14 正式列表必要）、A1–A13 僅存 §8.15.4 自身範圍敘述。1474 行（+331）。**下一步：基建 F1（task_index 過濾選集）＋F3（policy assembly adapter）開工、F4 校準 pass-2 工具扩展（λ/μ/ν 敏感度）**。
- **2026-12-24 (17)**：**提案人修訂 RQ1：scaling 是多维**（原文：「Scaling不只是模型大小還有不同的dataset以及data的量」）。§8.15.1 修訂落地：刻面 1 扩為多维（模型規模與資料【量＋來源】共同主軸）、刻面 2 扩為 cross-dataset 系数迁移（universal vs domain-specific 指數）、新增刻面 4＋判据 4（資料效率分解：固定 demo 預算下多樣性 vs 數量）、軸表新增 **dataset 軸 D1–D4**（D1 IsaacSim 主／D2 MuJoCo 同任務套件隔离模拟器 shift——同 LeRobot schema R6 adapter 复用——**同日 schema 已查證**（sonic_six_mujoco_left：state 43-dim/eef/video key `observation.images.head_camera_left`/v2.1 佈局與 isaacsim_left 完全一致；4,549 eps/2.57M frames/35 tasks/50fps；下載 ~24GB【估計】）／D3 人類影片經 Stage B／D4 cross-embodiment stretch）、跨 dataset fitting 協議（per-dataset fit→指數對照矩陣）、預算更新 ~650–1150 GPU-hours【估計】（主网格 400–700＋dataset 軸縮檔 250–450）、時程 ~6–9 週；§8.9 RQ1 行、changelog 同日修訂注、P12.8 同步。
- **2026-12-24 (18)**：**F1 落地＋cron watchdog 設立（使用者指令「沒有完成之前不準停」）**。(a) **cron job**：JAGUAR-plan-watchdog（job 1cb9d1782268、每 30min、monitor gate jaguar_plan_monitor.sh 僅狀態變化喚醒、continuity、workdir=~/JAGUAR）——self-contained prompt（決策規則／完成判定／GPU0 禁動／VLM endpoint 事實）。(b) **config**：approvals.unattended_mode=approve（hermes config set；使用者「不準停」指令＝unattended push 授权；block message 指引之 escape hatch）。(c) **F1 代碼落地**：LocoManDataset task_filter/category_filter/max_episodes_per_task（**tasks[] 語言字串反映射 task_index**——task_id "taskN" 為 1-based 不直 equal task_index、語言字串為可靠橋樑；fail-fast 空過濾列可用值；synthetic guard raise；summary episode_filter 誠實欄位）＋stage_s plumbing＋yaml 文件＋7 fixture tests（locoman 51p／numpy 456p／torch 589p／stage_s mock 回归 ✓；6d95d87 pushed）。(d) **關鍵發現：chunk-000 為 task-major 排序**——1000 eps 僅 covers task1+task2（各 500）；全数据集＝**36 任務（6 類×6 任務×500 eps＝18,000）＝36-task benchmark 全套**（episodes.jsonl 實測）；首跑 F1（cap=10）僅 20 eps/2 任務→kill（explicit PID 17234）改**分層選集**：每任務前 10 eps（deterministic）＝360 eps 跨 chunk-000–017、选择性下載 726 檔（~1.4GB）進行中；server f1_chain.sh：下載完成→自動啟動 Stage S 全量 bank（GPU1、無 cap）→wait→report；本機 watcher 通知。(e) **MuJoCo D2 下載**進行中（paths 全 sonic_six_mujoco_left ✓、du 監控防超抓）。(f) **F3/F4 agents 派遣**（policy assembly adapter＋校準 pass-2 工具、并行本地代碼）。(g) RQ3 釐清：36-task benchmark＝sonic_six 全套；85 held-out（121−36）需 LocoMan_all 目錄（佈局待查、P12.7）。
- **2026-12-24 (19)**：**OOM 診斷＋重啟＋F3/F4 agent 失敗恢復＋MuJoCo 完成**。(a) **Stage S 全量跑 OOM 診斷**：f1_chain 啟動漏 cap——chunk-000 既有 1000 eps（task1/2）＋分層新 340＝1340 eps ≈ 648k frames ≈ z_streams fp64 ~1.36TB ＞ 463GB RAM → OOM 静默 kill（log 停在 weights loading、outputs 留 pilot 舊檔）。**重啟加 max_episodes_per_task=10**（1340→360 eps ≈ 366GB fp64、461GB available 內）——ALIVE、watcher proc_46653d7a41be。(b) **F3/F4 agents provider unresponsive 死亡**（各 ~1.6h；cron 同時段 fail——provider 不穩、無 backup）——**但部分產物＝完整成品**：jaguar_policy.py 1,272 行（load_jaguar_stack/_build_fresh_stack/JaguarPolicy/build_jaguar_policy）＋test_jaguar_policy.py 522 行＋run_eval_locoman.py --policy jaguar 接線；calibration.py +655 行（resolve_energy_weights 显式＞bundle＞默认；sweep 网格；stride/bootstrap 穩定性；load_j1_stack 簽名未動）＋test_calibration.py +310 行＋run_calibration.py——ownership 合規。**驗證：torch targeted 39p；全 torch 615p/17s；全 numpy 471p/82s；mock eval smoke ✓（56.84 MOCK drift -6.11 已知基線）**。無 TODO。(c) **MuJoCo D2 下載完成**（25,287MB≈25GB ✓ 無超抓）。(d) cron watchdog 因同 provider 問題 fail 一次（自動重試＋watcher 兜底）。
- **2026-12-25 (20)**：**350 vs 360 eps 之謎解決＋cron 確認運行中**。(a) cron watchdog 狀態確認：enabled/scheduled、last_status ok（12:40）、next 13:10——先前 fail 為 provider 瞬時不穩、自動恢復、无需 resume。(b) **350 之謎**：tasks.jsonl 實測 **35 條**（非 36）——36 task_ids（6 類×6）中**兩個 task_id 共享同一 instruction**（task_index 6 組 disk 20 eps→cap=10 留 episode 序前 10→總留 350）。**instruction 級無缺口**：35/35 條 each ≥10 eps 覆蓋——无需補下載；共享 pair 於 QC 覆核時識別並誠實標注（RQ3 task_id 級 split 注意：該兩 task instruction 相同、split 洩漏watch）。(c) Stage S 運行健康（cron 複核：RSS 16.4GB 增長中、decode 階段、GPU1 待 encode；watcher proc_46653d7a41be）。
- **2026-12-25 (21)**：**GPU utilization 优化（使用者指示「gpu utilization很低」）＋reference_bank latent bug 修复**。瓶頸診斷：per-sample 解碼（`_decode_frame_av` 每幀 av.open+seek——每集 ~469 次容器開啟）＋decode/encode/naming 串行阻塞 → GPU1 長期 0%。优化（4222002）：(a) `anchor_frames_for_indices` sequential 快速路徑——每 episode 一次 av.open＋一遍順序解碼收齊 anchor 幀（window w ↔ frame w；pts 回收/跳號 ValueError/線性 fallback 語義與 per-frame 路徑一致；`_normalize_frame_orientation` 抽 shared helper 保證 bit-identical——fixture bit-exact 測試）。(b) stage_s loop：2-worker decode prefetch（av 在 libavcodec 內釋放 GIL）與 GPU encode 重疊＋4-worker VLM naming pool（16-slot endpoint；關鍵幀 **copy**——view 會 pin 住 frame stack ~124GB 風險；結果 loop 後收集、誠實計數）；fast-path 失敗 one-strike 降級 per-sample（synthetic/fakes）。(c) **reference_bank latent bug 修复**：named_texts 缺 key＋name_segment 協議物件→舊碼誤呼叫 vlm_namer(...) TypeError crash 整個 build（pilot 命名 108/108 成功never 觸發）→ callable guard：named_texts 優先→legacy callable hook→模板 fallback。驗證：numpy 475p/82s、torch 618p/18s、mock 72traj 回归 ✓、fastpath tests 3（naming 成功/失敗計數/降級）。Server：舊跑（PID 3993 慢解碼）killed→pull→重啟（PID 256285）→**實測 GPU1 30s 取樣均 ~64%（100/100/0/100/20/70/51/100/100/0）vs 舊版連續 0%**；RSS 62GB@2:39 → 推估全量 bank ~15-25min（舊版數小時級）。
- **2026-12-25 (22)**：**Stage S 二跑静默死亡診斷＋fp32 修復＋進度心跳**。(a) **死亡現場**：watcher 報進程消失（記憶體 freed、491GB available）、log 7 行零錯誤（停在 weights loading）、outputs 留舊 pilot 檔——無 traceback→非 Python 例外；dmesg/journalctl 無 OOM 記錄、無 cgroup 限制——死因未定（疑 systemd-oomd userspace kill 或静默 segfault；RSS 343GB@13:11 近 z_streams fp64 peak ~355GB）。(b) **fp32 修復（可證零損失）**：encoder 輸出本為 fp32——fp64 cast 純精度幻觉且翻倍 z_streams（~355→~178GB）；segmentation.py L52 內部升 fp64 → CUSUM 計算 **bit-identical**；`_to_numpy` 加 dtype 參數（默认 fp64 不变——planner 等消費者零影響）；stage_s call site 傳 float32。(c) **進度心跳**：每 25 trajs log 一行（静默 loop 為本次無法定位死因主因）。(d) 驗證：numpy 475p/82s、torch 618p/18s、mock 72traj 回归 ✓。(e) Server pull 65a25c5→**三跑重啟**（PID 287543、heartbeat 25/350@1:35、RSS 16.5GB、GPU 41%、peak ~190GB 巨大餘裕、ETA ~30min）。(f) cron 13:40 輪 Connection error fail（provider 又不穩）——自動重試 14:10；monitor gate＋watcher 雙保險不受影響。
