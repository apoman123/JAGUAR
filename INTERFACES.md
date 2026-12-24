# JAGUAR 接口契約（INTERFACES.md）

> 平行實作的協調文件（owner：主 agent）。Sub-agent 嚴格按此文件的簽名/shape/語義寫代碼；
> 跨模块依赖以本文件為準，不以彼此實作為準。若實作需要改簽名 → 記入報告的
> `contract_deviations`，由主 agent 裁決。
> 對應提案：`JAGUAR_loco_manipulation_proposal.md`（v0.14）；任務清單：`IMPLEMENTATION_PLAN.md`。

## 0. 全局規則

1. **Ownership**：sub-agent 只建立/修改自己負責的檔案（含自己的測試檔）。禁止觸碰：
   `IMPLEMENTATION_PLAN.md`、本文件、任何 `__init__.py`、他人模块/測試、`configs/`、`scripts/`、
   `README.md`、`pyproject.toml`、`requirements.txt`。git 操作由主 agent 執行。
2. **環境**：`cd /home/apoman123/JAGUAR`；測試用 `.venv/bin/python -m pytest`
   （uv venv：Python 3.12.14、numpy 2.5.5、pytest 9.2.0、**無 torch**）。不要安裝任何套件。
3. **torch 紀律**：模块必須能在無 torch 的本機被 import——`import torch` 放在需要它的
   函式/类别/method 內部（lazy import），或把純邏輯函數留在 torch-free 路徑；
   torch-gated 測試檔頂部用 `pytest.importorskip("torch")`。
   planner/CEM/metrics/dataset 優先用 duck-typing（numpy in / numpy out；對 torch tensor
   用 `hasattr(x, "detach")` 檢查後 `.detach().cpu().numpy()` 转换，不 import torch）。
4. **只跑自己的測試**：`.venv/bin/python -m pytest tests/test_<你的檔案>.py -v`
   （全 suite 由主 agent 整合時跑，避免並行時 collection 互相干扰）。
5. **誠實紀律**：報告真實 pytest 數字（不得捏造）；mock 產出標
   `MOCK — pipeline check only, not research results`；門檻值（【目標】占位）不得寫成已達成。
6. **風格**：`from __future__ import annotations`；Google-style docstring（一行摘要 +
   Args/Returns/Raises）；type hints；docstring 標對應提案 §；Python 3.10+ 相容。
7. **先讀**：本文件 → `IMPLEMENTATION_PLAN.md` 你負責的項 → 提案相關 §（用 search/read
   定位，提案 177KB 不要整份讀）→ 你依赖的現有代碼（§1）。

## 1. 现有代碼（唯讀；已測試、已 commit）

- `src/jaguar/config.py`：`load_config(*paths) -> Config`（YAML 深度合并；`cfg.get("a.b")` 點號访问；`cfg.to_dict()`）
- `src/jaguar/utils.py`：`set_seed`、`get_logger`、`MetricsLogger`（JSONL）、`save_checkpoint`、`load_checkpoint`、`count_parameters`、`format_duration`
- `src/jaguar/representation/vjepa_encoder.py`：
  - `VJEPAEncoder(weights_path=None, variant="vitl", resolution=384, views=1, mock=False, seed=0)`：
    `.encode(images (B,3,H,W) | (B,V,3,H,W)) -> (B,P,d)`；`.encode_pooled -> (B,d)`；`.patch_dim`；`.num_patches`；`.is_mock`；`.mock_label`。凍結、no_grad。官方載入 = adapter point（`_load_official` raises → mock 降級）。
  - `MockVJEPA(patch_size=16, resolution=384, dim=384, depth=2, heads=6, seed=0)`、`MOCK_LABEL`
- `src/jaguar/representation/encoders.py`：
  - `ProprioEncoder(num_joints=29, base_dim=6, com_dim=3, hidden=256, out_dim=256)`：
    `forward(joints_pos (B,29), joints_vel (B,29), base_pose (B,6), com (B,3)) -> (B,out_dim)`
  - `ActionEncoder(sonic_dim=64, finger_dim=14, chunk=16, out_dim=256, locoman_binary_hand=False, binary_hand_dim=2)`：
    `.action_dim`（78 或 66）；`forward(actions (B,H,action_dim)) -> (B,H,out_dim)`
  - 常數：`SONIC_DIM=64`、`FINGER_DIM=14`、`CHUNK=16`
- `src/jaguar/representation/dinov3_backup.py`：`DinoV3BackupEncoder`（接口同 VJEPAEncoder；mock seed=1 与 V-JEPA mock 区分）
- `src/jaguar/data/segmentation.py`：`Segment(start,end)`、`frame_distances(z (T,P,d)|(T,d)) -> (T-1,)`、
  `cusum_change_points`、`bocpd_change_points`、`segment_trajectories`
- `src/jaguar/data/reference_bank.py`：`ReferenceRecord`、`ReferenceBank`
  （`.build(z_streams, segments, metas, vlm_namer=None)`、`.held_out_split(frac, stratify, seed)`、
  `.references_for(text)`、`.negatives_for(text)`、`.qc_sample(n, seed)`、`.save(path)`、`.load(path)`）

## 2. Canonical 常數與慣例

| 常數 | 值 | 說明 |
|---|---|---|
| `PATCH_DIM` (d) | 384 | ViT-L 特徵寬 |
| `NUM_PATCHES` (P) | 576 | 384px ÷ 16 patch → 24×24 |
| `ACTION_DIM` | 78 | 64 SONIC + 14 finger（LocoMan binary-hand：66） |
| `CHUNK_H` | 16 | 動作 chunk（1.6s @ ~10 token/s） |
| `K_HORIZON` | 8 | predictor/驗證 rollout 步數（config 可調 8–16） |
| `M_ENSEMBLE` | 4 | predictor 頭數（N3 風險） |
| `W_CTX` | 3 | predictor context 窗 |
| `J_GOALS` | 8 | LGF 采樣數（Verify–Repair 候選） |
| `H_EXEC` | 8 | receding horizon 執行步數 |
| `PROPrio_DIM / FEAS_DIM / SUBTASK_DIM / ENV_DIM` | 256 / 3 / 256 / 64 | 預設寬（config 可調） |

- **距離慣例**：`latent_distance(z1, z2)` = 對 P 個 patch 的 per-patch L2 norm 再對 P 取 mean
  （与 `frame_distances` 一致）。区域感知版本：per-patch 距離先乘区域權重再平均。
- **AUC 慣例**：`rank_auc(pos_scores, neg_scores) = (#{pos>neg} + 0.5·#{tie}) / (n_pos·n_neg)`。
- **閾值默认（【目標】占位，pilot 校準後鎖定）**：gate `tau_e=1.0, tau_v=0.5, tau_m=0.1`；
  能量權重 `lam=mu=nu=1.0`；Stage V `r1_min=0.70, r2_min=0.50, r3_min=0.80, r4_max=0.65`。
- **cond dict 慣例**（flow policy / LGF / discriminator 共用鍵）：
  `{"z_t": (B,P,d), "goal": (B,P,d), "subtask_emb": (B,S_DIM), "proprio": (B,d_u), "env": (B,d_e)}`
  ——各模块只用自己需要的鍵（見 §4）；缺失鍵 = 调用错误。
- **批次慣例**：所有模型前向接受 leading batch 維 B；單樣推理由调用方 B=1。

## 3. Config key namespaces（YAML；`load_config` 合并）

```yaml
representation: {encoder_variant: vitl, resolution: 384, views: 1, backup_encoder: null, mock: false, seed: 0}
models:
  predictor: {hidden: 512, depth: 6, heads: 8, M: 4, context_window: 3, horizon: 8, adaln: true, use_rope: true}
  energy: {lam: 1.0, mu: 1.0, nu: 1.0, dist: l1}
  flow_policy: {hidden: 512, depth: 6, heads: 8, euler_steps: 4, beta_s: 0.999}
  lgf: {hidden: 512, depth: 6, heads: 8, J: 8, steps: 8}
  discriminator: {hidden: 256, spectral_norm: true}
planner: {h_exec: 8, horizon: 8, k_fast_n: 1, k_esc_n: 32, top_n: 4, euler_steps: 4,
          cem_iters: 3, cem_samples: 100, cem_elite_frac: 0.1, init_std: 0.05,
          tau_e: 1.0, tau_v: 0.5, tau_m: 0.1, contact_rich_subtasks: []}
verify_repair: {max_repairs: 2}
tta: {epsilon: 0.05, window: 20, lora_rank: 8, lora_alpha: 16, replay_capacity: 10000, gamma: 0.9}
data: {root: null, synthetic: false, image_h: 376, image_w: 672, locoman_binary_hand: false, frame_stride: 2}
training: {lr: .0.0, batch_size: 32, epochs: 100, seed: 0, output_dir: outputs, ddp: false, warmup_epochs: 0}
rag: {warmup_epochs: 10, lambda_gan: 0.1, beta_dpo: 0.1}
lgd: {phases: [sft, dpo, rl]}
eval: {n_scenes: 20, harness_tasks: 36, drift_tol: 2.0}
stage_v: {r1_min: 0.70, r2_min: 0.50, r3_min: 0.80, r4_max: 0.65, neg_control_max: 0.30}
```
（模块代碼用 `cfg.get("<namespace>.<key>", <default>)` 讀取；default 必须与本文件一致。）

## 4. 模块契約（owner 在標題；簽名為硬性契約）

### 4.1 `models/predictor.py`（owner: A｜P2.1｜§4.2, §5.2）

```python
class ActionConditionedPredictor(nn.Module):   # torch module
    def __init__(self, patch_dim=384, num_patches=576, action_dim=78, proprio_dim=256,
                 feas_dim=3, hidden=512, depth=6, heads=8, M=4, context_window=3,
                 horizon=8, use_rope=True, adaln=True)
    # forward(z_ctx (B,W,P,d), actions (B,K,action_dim), proprio (B,K,proprio_dim),
    #         feas (B,K,feas_dim)) -> dict:
    #   "pred_z": (B,M,K,P,d)  各頭各步預測
    #   "log_sigma": (B,K,P,d) isotropic Gaussian 尺度（LeWAM 約束；防塌縮）
    #   "com_traj": (B,K,3)    CoM 軌跡（平衡感知預測）
    #   "base_vel": (B,K,3)    基座速度
    # rollout(z0 (B,P,d), actions (B,K,action_dim), steps=None|K, proprio=None, feas=None)
    #   -> (B,M,steps,P,d)；步間 stop-gradient（§5.2：ŷ_{t+k+1}=P(sg(ŷ),a)）；steps 默认=horizon
    @staticmethod
    def ensemble_variance(pred_z)  # (B,M,...) -> (B,...) 對 M 頭變異（N3 風險訊號）

def multi_step_rollout_loss(pred_z (B,M,K,P,d), targets_z (B,K,P,d), weights=None|（K,)） -> Tensor
    # Σ_k w_k · (1/M) Σ_m SmoothL1(pred, sg(target))；w_k 默认幾何衰減或等權（docstring 說明）
def isotropic_gaussian_loss(log_sigma, pred_z, targets_z, sigma_floor=-5.0) -> Tensor
    # Gaussian NLL：err²/(2σ²) + log σ，σ=exp(clamp(log_sigma, min=sigma_floor))
```
實作要點：共享骨幹（transformer over patches；RoPE；AdaLN 注入動作/proprio/feas 條件）；
M 個獨立輸出頭共享骨幹；proprio 未來頭（CoM/基座速度）為淺層 regressor。

### 4.2 `models/energy.py`（owner: A｜P2.2｜§4.3, §5.3, Proposition 0）

```python
class SpatialDecomposedEnergy(nn.Module):
    def __init__(self, lam=1.0, mu=1.0, nu=1.0, dist="l1")   # dist ∈ {"l1","smooth_l1","l2"}
    # 位置簽名（planner 以位置參數呼叫——順序為硬性契約）：
    def forward(self, pred_z (B,P,d), goal (B,P,d), region_weights (B,R,P),
                ensemble_var=None (B,P,d), feasibility=None (B,3), balance=None (B,1)) -> (B,)
    # term1 区域目標匹配：Σ_r ω_r · masked_dist(pred_z, goal; Ω_r)，ω 每樣本 Σ_r=1（softmax 正規化由调用方负责）
    #        dist="l1" 時 per-patch = mean_d |pred−goal|；區域內加權平均
    # term2：lam · mean(ensemble_var)（風險；ensemble_var=None 時跳過）
    # term3：mu · feasibility 惩罚（margin 虧損 + envelope 虧損 + tracking error；feasibility=None 跳過）
    # term4：nu · balance 惩罚（CoM 邊際距離；balance=None 跳過）

def spatial_energy_np(pred_z (P,d), goal (P,d), region_weights (R,P), lam=0.0, mu=0.0, nu=0.0,
                      ensemble_var=None, feasibility=None, balance=None, dist="l1") -> float
    # torch forward 的純 numpy 鏡像（本機 Prop 0 測試用；數值必须一致）
def vjepa2ac_l1_energy_np(pred_z (P,d), z_g (P,d)) -> float
    # = mean(|pred_z − z_g|)（全局 L1；Prop 0 退化目標）
```
**Prop 0 精確退化条件**（测试必過）：R=1、region_weights=[[1.0]]、dist="l1"、lam=mu=nu=0
→ `spatial_energy_np(...) == vjepa2ac_l1_energy_np(pred_z, goal)`（數值相等，tol 1e-9）。

### 4.3 `models/flow_policy.py`（owner: B｜P2.3｜§4.4, §5.4(i)）

```python
class FlowPolicyHead(nn.Module):
    def __init__(self, action_dim=78, chunk=16, cond_dim=None, hidden=512, depth=6, heads=8,
                 beta_s=0.999)   # cond_dim=None → 由 cond dict 鍵推導
    # fm_loss(a1 (B,H,action_dim), cond: dict) -> Tensor
    #   s ~ Beta 加權分佈（π0/GR00T 式，s 參數=beta_s）；a^s = s·a1 + (1−s)·ε；v_ψ 回归 u = a1 − ε
    #   條件注入：cond dict 各鍵編碼後 cross-attention（DiT 式；AdaLN 注入 flow 時間 s）
    @torch.no_grad()
    def sample(self, cond: dict, n=1, steps=4) -> Tensor (n,H,action_dim)
    #   前向 Euler 從雜訊積分；快路徑 n=1,steps=4（K_e=4）；升速提案 n=32
```
cond 使用鍵：`z_t, goal, subtask_emb, proprio, env`（全部五鍵；實作可池化/拼接）。

### 4.4 `models/lgf.py`（owner: B｜P2.4｜§4.8, §5.7, §7.2 RAG-1）

```python
class LatentGoalFlow(nn.Module):
    def __init__(self, patch_dim=384, num_patches=576, subtask_dim=256, env_dim=64,
                 hidden=512, depth=6, heads=8)
    # fm_loss(g1 (B,P,d), z_t (B,P,d), subtask_emb (B,subtask_dim), env (B,env_dim)) -> Tensor
    #   目標 g1 = Stage S reference z*_i（多 reference 時由调用方抽樣——模塊內不做抽樣）
    @torch.no_grad()
    def sample_goals(self, z_t (B,P,d), subtask_emb (B,subtask_dim), env (B,env_dim),
                     J=8, steps=8) -> Tensor (B,J,P,d)
```
注意：区域權重（region weights）**不由 flow 生成**——来自 GroundingHead（§4.6）；
本模块只生成 patch 級目標分佈。RAG-2 對比損失、RAG-3/4/5 在 training/stage_d_rag.py（Wave 2）。

### 4.5 `models/discriminator.py`（owner: B｜P2.5｜§7.2 RAG-5）

```python
class LatentDiscriminator(nn.Module):
    def __init__(self, patch_dim=384, cond_dim=None, hidden=256, spectral_norm=True)
    # forward(g (B,P,d), cond: dict) -> (B,) 真实度分數（越高越 real）
    #   條件式：cond 鍵 z_t/subtask_emb/env → context 配對（同 c 比較 real/fake；防 task-level 捷徑）
    #   架构：context-conditioned patch attention pooling → 2 层 MLP(hidden) → scalar；容量守衛 hidden<LGf 頭
    def d_loss(self, real (B,P,d), fake (B,P,d), cond: dict) -> Tensor
    #   hinge：E[max(0,1−D(real))] + E[max(0,1+D(fake))]
    def g_loss(self, fake (B,P,d), cond: dict) -> Tensor   # E[max(0,1−D(fake))]
    @torch.no_grad()
    def auc(self, real, fake, cond) -> float   # rank_auc 慣例（§2）；R4 指標
```

### 4.6 `models/heads.py`（owner: C｜P2.6｜§4.3, §4.7）

```python
class GroundingHead(nn.Module):
    def __init__(self, patch_dim=384, num_patches=576, text_dim=256, hidden=256)
    # forward(noun_embs (B,n,text_dim), patch_tokens (B,P,d)) -> (B,n,P)
    #   cross-attn（名詞 emb 為 query）→ softmax over patches → 区域權重（軟 mask Ω_r；例 "cup"→桌面区域）
class FeasibilityHead(nn.Module):
    def __init__(self, state_dim=64, hidden=128, out_dim=3)
    # forward(tracker_state (B,state_dim)) -> (B,3)
    #   [balance_margin, envelope_shortfall, tracking_error]（§4.7 J0 上行；訓練時用 tracker 內部狀態 supervise）
```

### 4.7 `planner/cem.py`（owner: C｜P3.1｜§5.4(iii)）——**純 numpy，禁止 import torch**

```python
class WarmStartCEML2:
    def __init__(self, n_iters=3, n_samples=100, elite_frac=0.1, init_std=0.05,
                 seed=0, full_cov=False)
    def refine(self, init_candidates (n,D) ndarray, score_fn) -> ndarray (D,)
    # score_fn: (m,D) -> (m,) 成本（越低越好）；per-candidate 高斯（mean=候選、
    # cov=init_std²·I 或 full_cov）；T=n_iters 迭代： mixture 采樣 n_samples →
    # 計分 → elite top-q（q=ceil(elite_frac·n_samples)）→ μ←mean(elite)、Σ←cov(elite)；
    # 回传全域最低成本采樣（含初始化候選）；seed 决定论
```

### 4.8 `planner/adaptive_planner.py`（owner: E｜P3.2｜§4.4 v0.14, §5.4）——**模塊級禁止 import torch**

```python
def gate_predicate(e_fast: float, var_k: float, margin: float, contact_rich: bool,
                   tau_e=1.0, tau_v=0.5, tau_m=0.1) -> bool
    # σ = 1 iff e_fast > tau_e OR var_k > tau_v OR margin < tau_m OR contact_rich（純函數）

@dataclass
class PlanResult:
    action: ndarray      # (H_exec, D)
    path: str            # "fast" | "escalate"
    diagnostics: dict    # {"e_fast", "var_k", "margin", "n_candidates", ...}

class AdaptiveDualSpeedPlanner:
    def __init__(self, flow_policy, predictor, energy_fn, cem, cfg: dict)
    # cfg 鍵見 §3 planner namespace；duck-typed：flow_policy.sample(cond,n,steps)、
    # predictor.rollout(z0,actions,steps)、energy_fn 位置簽名（§4.2 forward 順序）、cem.refine
    def plan(self, z_t (P,d), goal (P,d), region_weights (R,P), cond: dict,
             proprio (d_u,), feas (3,), balance (1,), contact_rich=False) -> PlanResult
    # 快路徑：sample(cond, n=k_fast_n, steps=euler_steps) → 單 chunk → predictor.rollout(horizon)
    #   → ensemble_variance → energy_fn 位置呼叫 → gate_predicate → 通過執行前 h_exec 步
    # 升速：sample(cond, n=k_esc_n) → 批次 rollout+能量計分 → top_n → cem.refine(top_n, score_fn)
    #   → 最佳 chunk 前 h_exec 步
    # tensor→numpy：hasattr(x,"detach") 檢查转换（不 import torch）；numpy mock 直接可用
    @property
    def escalation_rate(self) -> float   # n_escalations / n_cycles（A2 指標 p 的估計）
```

### 4.9 `planner/verify_repair.py`（owner: E｜P3.3｜§4.8, §5.7, N7）——模塊級禁止 import torch

```python
class VerifyRepairLoop:
    def __init__(self, lgf, predictor, energy_fn, grounding_head=None,
                 retrieval_fallback=None, pixel_fallback=None, max_repairs=2, cfg: dict|None=None)
    def run(self, z_t (P,d), subtask_emb (S,), env (E,), J=8, region_weights=None,
            feasibility=None, balance=None) -> dict
    # {"goals": (J',P,d) 接受的目標, "repair_count": int, "fallbacks_used": list[str],
    #  "escalate_to_j2": bool}
    # 驗證判据 = energy-based 可達性代理（docstring 注明：精确判据待 Stage V 校準——【目標】）
    # 修復迴路：失敗 → LGF 随机再生（≤max_repairs）→ retrieval_fallback(z_t, subtask_emb)→(P,d)|None
    #   → pixel_fallback 同 → 都失敗 → escalate_to_j2=True
    # repair_count 必須回传（LGD-3 惩罚項訊號，§7.1）

class LatentProgressMonitor:   # N7
    def progress(self, energy_history (T,)) -> tuple[float, bool]   # (monotonicity, stall_flag)
    # monotonicity = 下降步比例；stall = 近期窗口能量不降反升超阈值
```

### 4.10 `tta/gated_tta.py` + `tta/advantage_distill.py`（owner: F｜P4.1–P4.2｜§4.5–§4.6, §5.5–§5.6）

```python
# gated_tta.py
def energy_gate_accept(new_energy: float, old_energy: float, epsilon: float) -> bool
    # new < old − ε（純函數）
class ReplayBuffer:            # numpy transitions（防遺忘：當前+歷史混合）
    def __init__(self, capacity=10000, seed=0)
    def add(self, transition: dict) -> None    # {"z_t","action","margin","z_next", "episode_id"}
    def sample(self, n: int, current_frac=0.5) -> dict   # 各鍵 ndarray；current_frac 当前 episode 比例
def inject_lora(module, rank=8, alpha=16, dropout=0.0):  # lazy torch import；回傳同 module
class GatedTTA:
    def __init__(self, predictor, energy_fn, cfg: dict)   # cfg：tta namespace
    def _should_accept(self, window_new, window_old) -> bool   # numpy 邏輯（本機可測）
    def update(self, transition: dict) -> dict   # torch 路徑：LoRA 1 步梯度 + 門控 + 回滾；回傳決策 dict
# advantage_distill.py
def assemble_advantage(energy_decreases (K,) ndarray, task_success: bool|None,
                       gamma=0.9, human_correction: float|None=None) -> ndarray (K,)
    # 密集能量下降率 + γ^t·success（稀疏）+ 可選人類糾錯 hook（§4.6：免 critic）
class AdvantageDistillation:
    def __init__(self, policy, cfg: dict)
    def loss(self, batch: dict) -> Tensor   # RECAP 式優勢條件離線監督（torch-gated）
```

### 4.11 `data/locoman_dataset.py` + `data/human_video.py`（owner: D｜P5.1, P5.4｜§7, §8.1）

```python
# locoman_dataset.py
CATEGORIES = ("lower_body", "upper_body", "postural", "whole_body", "bimanual", "long_horizon")
@dataclass
class TaskSpec:
    task_id: str; category: str; instruction: str; n_scenes: int = 20
class LocoManTaskRegistry:
    def __init__(self, manifest_path: str|None = None)   # None → 合成 36 任務（每類 6 個；
        # 合成 task_id 前綴：lb/ub/pa/wc/bi/lh + "_01".."_06"）
    def tasks(self) -> list[TaskSpec]
    def harness_tasks(self, n=36) -> list[TaskSpec]
class LocoManDataset:
    def __init__(self, root: str|None = None, registry=None, split="train",
                 synthetic=False, locoman_binary_hand=False, max_samples=None)
    # real 路徑：LeRobot 格式——docstring 記載預期目錄結構；Risk R3：欄位映射待 server 查证（TODO 注釋）
    # synthetic=True：决定论 RNG 生成（本機測試用）
    def __len__(self) -> int
    def __getitem__(self, i) -> dict
    # {"image": (3,H,W) uint8, "proprio": {"joints_pos": (29,), "joints_vel": (29,),
    #   "base_pose": (6,), "com": (3,)}, "action": (16,78) float32（binary_hand→(16,66)）,
    #   "language": str, "task_id": str, "scene_id": str, "trajectory_id": str,
    #   "subgoal_annotations": list|None}
class LocoManCollator:   # batch dict → 堆叠 ndarray（torch 转换由 trainer 负责）
    def __call__(self, samples: list[dict]) -> dict
# human_video.py
class HumanVideoDataset:   # egocentric；synthetic 模式决定论生成
    def __init__(self, root=None, synthetic=False, num_samples=64, frame_stride=2, T=8)
    def __len__; def __getitem__(i) -> {"frames": (T,3,H,W) uint8, "video_id": str, "timestamps": (T,)}
def latent_action_pseudo_labels(encoder, z_t (P,d), z_next (P,d), codebook=None) -> ndarray
    # JEPA 空間逆動力學接口：codebook=None → 連續 delta 投影；有 codebook → 最近邻 VQ 索引
    # （實際訓練頭在 training/stage_b——此為資料侧 utility；encoder 参数 duck-typed）
```

### 4.12 `eval/svp_metrics.py` + `eval/stage_v.py`（owner: G｜P7.1–P7.2, P7.6｜§8.13, §8.14）——**純 numpy**

```python
# svp_metrics.py
def rank_auc(pos (n,), neg (m,)) -> float          # §2 慣例（canonical；stage_v/discriminator 共用此定義）
def m1_manifold_nn(generated (n,P,d), bank (m,P,d)) -> dict   # {"d_nn": (n,), "tau_95": float}
    # tau_95 = real-to-real NN 距離 95th percentile
def m2_demo_match(generated (n,P,d), refs_by_type: dict[str, (m,P,d)], sigma_demo: dict[str,float]) -> dict
    # {"within_1sigma_rate": float, "per_type": dict}
def m5_energy_calibration(scores (n,), labels (n,) bool) -> dict   # {"ece": float, "auc": float}
def m6_diversity_coverage(generated (n,P,d), bank (m,P,d)) -> dict  # {"reverse_nn_coverage": float, ...}
def m7_condition_sensitivity(goals_a (n,P,d), goals_b (n,P,d), shift_desc=None) -> dict
    # {"region_shift_accuracy": float}（條件移位後目標应跟隨移位）
def m8_progress_monotonicity(energy_history (T,)) -> dict  # {"monotonicity": float, "stall": bool}
def m3_gfs_reach(*args, **kwargs): raise NotImplementedError("需仿真 harness（M3）")
def m4_sim_render(*args, **kwargs): raise NotImplementedError("需仿真 harness（M4）")
# 距離一律用 §2 latent_distance 慣例。

# stage_v.py
PREREGISTERED = {"r1_min": 0.70, "r2_min": 0.50, "r3_min": 0.80, "r4_max": 0.65,
                 "neg_control_max": 0.30}   # 【目標】——report 必带 "pending pilot calibration" 旗標
def r1_reference_distance_rate(gen (n,P,d), held_out_refs (n,P,d), sigma_demo (n,) | float,
                               region_weights=None) -> float      # paired within-1σ 比例
def r2_rank_test(true_refs (n,P,d), gen_goals (n,J,P,d), region_weights=None) -> float
    # true ref 在 J 個采樣中 region-aware 相似度 top-1 比例（J=8 随机基線 12.5%）
def r3_info_nce_accuracy(gen (n,P,d), positives (n,P,d), negatives (n,k,P,d)) -> float
    # sim(g,pos) > 全部 sim(g,neg) 的比例
def r4_discriminator_auc(scores_real (n,), scores_fake (n,)) -> float   # Delegate rank_auc
def gate_evaluation(results: dict) -> dict
    # G1/G2 pass-fail vs PREREGISTERED + 決策樹路由字串（§8.14：R1 低→先查 Stage S 切分品質再查 RAG；
    # R3 低→RAG-2 对比權重不足；V.2 失敗→OOD 外推弱→fallback 上調）
    # + honest 標注欄位："status": "[TARGET] pending pilot calibration"（不得把未達門檻寫成通過）
class StageValidator:
    def __init__(self, cfg: dict|None=None)
    def v1_suite(self, generated, bank, refs_by_type, sigma_demo) -> dict   # 呼叫 svp_metrics M1/M2/M6/M7
    def v1b(self, gen, held_out_refs, sigma_demo, gen_goals_J, positives, negatives,
            scores_real, scores_fake) -> dict   # R1–R4
    def v2_export(self, n_ood=50, seed=0) -> dict   # OOD 抽樣清单 + shuffled-goal 負對照表（≤0.30）+ κ 標註表
    def report(self, results: dict) -> dict   # 汇总 + gate_evaluation + honest 標注
```
本地測試 known-answer：generated==refs → r1=1.0、r2=1.0；shuffled → 負對照偵測；
m8 單調序列 monotonicity=1.0、停滯序列 stall=True。

### 4.13 训练契约（Wave 2 owners：H/I/J/K/L｜§7）

每个 stage 模块暴露：`def stage_X_run(cfg, mock=False, **overrides) -> dict`（回傳摘要：
losses、checkpoint 路徑、MetricsLogger 路徑）。`training/common.py`（owner H）提供
`BaseTrainer`（AMP、梯度累積、裁剪、cosine 排程、DDP init、checkpoint save/resume via
`utils`、metrics hooks、epoch 迴路骨架）。stage_d_lgd 的 corrupt 生成器必須 torch-free
（本機可測）；其余訓練代碼 torch lazy import。

### 4.14 評測 harness 契約（Wave 2 owner：M｜§8.1–8.6）

```python
# eval/locoman_harness.py
class LocoManHarness:
    def __init__(self, registry=None, n_scenes=20, mock_dynamics=True, seed=0)
    # mock_dynamics：决定论合成動力學（標 MOCK）；real：Isaac Sim/G1 adapter point（TODO server）
    def trials(self) -> list[dict]     # 36 tasks × 20 scenes = 720 enumeration（task_id/scene_id/instruction）
    def score_trial(self, trial, trajectory) -> dict   # 子目標達成 = latent 能量判据（A1 τ【目標】）
        # + long_horizon partial credit（子目標比例）
    def run_method(self, policy, trials=None) -> dict  # per-trial + 6 類聚合 + Overall + leaderboard row
# eval/baselines.py
BASELINES: dict  # {"pi0.5": {"overall": 48.02, "arxiv": "2504.16054"}, "gr00t_n1.7": {"overall": 48.88, ...},
                 # "wb_wam": {"overall": 62.95, ...}, "motion_wam": {"overall": 37.20, ...}, ...}（提案 §8 數值）
def score_drift_check(our_score: float, baseline_name: str, tol=None) -> dict  # vs 論文分；tol 默认 cfg eval.drift_tol=2.0
```

## 5. 跨模块呼叫慣例（整合時遵守）

1. **energy_fn 位置呼叫順序**（planner/verify_repair → energy）：
   `energy_fn(pred_z, goal, region_weights, ensemble_var, feasibility, balance)`。
2. **planner duck-typing**：`flow_policy.sample(cond, n=, steps=)`、`predictor.rollout(z0, actions, steps=)`、
   `cem.refine(cands, score_fn)`——mock 对象回傳 numpy 即可跑通（本機測試）。
3. **cond dict** 鍵慣例見 §2；各模块只用自己宣告的鍵。
4. **Stage S → RAG/Stage V 資料流**：`segmentation.segment_trajectories` → `ReferenceBank.build`
   → `held_out_split`（train 給 RAG-1/2；held-out 給 Stage V R1/R2）→ `qc_sample`（人類 QC）。
5. **數值一致性**：torch 實作與 numpy 鏡像（energy）在随机輸入上必須數值一致
   （torch-gated 測試驗證；tol 1e-5）。

---

## 6. Modeling 契約（W4 重構：transformers style — 2026-12-22 使用者指示）

> 指示：model 相关代码 follow HuggingFace transformers library style、要有 model config。
> §4 的模块契约**类别名/方法签名/回传形状不变**；本节规定组织方式与构造方式的迁移。
> 整合完成后 `src/jaguar/models/` 删除。

### 6.1 套件组织（transformers 惯例）

```
src/jaguar/
├── constants.py                     # torch-free 動作空間常數（唯一 source）
└── modeling/
    ├── configuration_jaguar.py      # 9 個 PretrainedConfig＋複合 JaguarConfig
    │                                # ＋jaguar_config_from_cfg（YAML models.* 映射）
    ├── modeling_predictor.py        # ActionConditionedPredictor(PreTrainedModel)
    ├── modeling_energy.py           # SpatialDecomposedEnergy（torch-tolerant 例外 §6.4）
    ├── modeling_flow_policy.py      # FlowPolicyHead(PreTrainedModel)
    ├── modeling_lgf.py              # LatentGoalFlow(PreTrainedModel)
    ├── modeling_discriminator.py    # LatentDiscriminator(PreTrainedModel)
    ├── modeling_heads.py            # GroundingHead / FeasibilityHead(PreTrainedModel)
    └── modeling_encoders.py         # ProprioEncoder / ActionEncoder(PreTrainedModel)
```

- `representation/encoders.py` → 常數自 `jaguar.constants` re-export＋類別 re-export shim（向後兼容；模块本就 torch-gated，無回歸）。
- Import 迁移：`jaguar.models.predictor` → `jaguar.modeling.modeling_predictor`（其余类推）。
- `modeling/__init__.py` exports 由 parent 於整合時定稿（agent 期間直接 import 子模块）。

### 6.2 Config 契约（全部已落地于 configuration_jaguar.py）

| Config 类 | model_type | 字段（默认＝现构造子默认） |
|---|---|---|
| JaguarPredictorConfig | jaguar_predictor | patch_dim=384, num_patches=576, action_dim=78, proprio_dim=256, feas_dim=3, hidden=512, depth=6, heads=8, M=4, context_window=3, horizon=8, use_rope=True, adaln=True |
| JaguarEnergyConfig | jaguar_energy | lam=1.0, mu=1.0, nu=1.0, dist="l1" |
| JaguarFlowPolicyConfig | jaguar_flow_policy | action_dim=78, chunk=16, cond_dim=None, hidden=512, depth=6, heads=8, beta_s=0.999 |
| JaguarLGFConfig | jaguar_lgf | patch_dim=384, num_patches=576, subtask_dim=256, env_dim=64, hidden=512, depth=6, heads=8, J=8, steps=8（J/steps＝採樣預設） |
| JaguarDiscriminatorConfig | jaguar_discriminator | patch_dim=384, cond_dim=None, hidden=256, spectral_norm=True, lgf_hidden=512 |
| JaguarGroundingHeadConfig | jaguar_grounding_head | patch_dim=384, num_patches=576, text_dim=256, hidden=256 |
| JaguarFeasibilityHeadConfig | jaguar_feasibility_head | state_dim=64, hidden=128, out_dim=3 |
| JaguarProprioEncoderConfig | jaguar_proprio_encoder | num_joints=29, base_dim=6, com_dim=3, hidden=256, out_dim=256 |
| JaguarActionEncoderConfig | jaguar_action_encoder | sonic_dim=64, finger_dim=14, chunk=16, out_dim=256, locoman_binary_hand=False, binary_hand_dim=2 |
| **JaguarConfig**（复合） | jaguar | 上述 9 个子 config（收 dict 或实例；to_dict/from_dict round-trip 已验证） |

- 验证规则（hidden%heads、beta_s>0、正值）随构造子迁入 config `__init__`。
- `jaguar_config_from_cfg(cfg)`：YAML `models.*` → JaguarConfig（缺 key 用默认）；
  planner/tta/representation namespace 不是 model config（维持 YAML 驱动）。
  注意：`models.flow_policy.euler_steps` 属 planner namespace、**不**映射进 flow config。

### 6.3 PreTrainedModel 惯例

- 构造：`XxxModel(config: XxxConfig)`——config 第一位置参数；不再收散落 kwargs。
- `_init_weights(module)`：自定义初始化（ada_ln zero-init、RoPE freq、lora_B zero-init 等）放这里。
- `save_pretrained`/`from_pretrained` 继承可用（无需 Auto 注册）。
- 自定义方法保留且签名不变：`rollout`、`ensemble_variance`、`sample`、`sample_goals`
  （J/steps 改允许 None → fallback `config.J`/`config.steps`）、`fm_loss`、`d_loss/g_loss/auc`、
  模块级损失函数（`multi_step_rollout_loss`、`isotropic_gaussian_loss`）。
- forward 回传形状/键不变（§4 契约）；planner/training duck-typing 呼叫不受影响。
- cond 宽度 rebuild 机制保留（flow/disc：config.cond_dim=None → canonical 宽度；
  观察到不同宽度时 rebuild＋UserWarning——trainer 建 optimizer 前需 warm-up call 或 pin cond_dim）。

### 6.4 Energy 例外

`SpatialDecomposedEnergy` 无可学习参数＋numpy mirror 契约（§0.3 torch-tolerant）——
**不**改 PreTrainedModel；维持 kwargs API（lam/mu/nu/dist）＋可选接受 config（duck-typed）。
`JaguarEnergyConfig` 仅供复合 config 序列化。numpy mirror 函数
（`spatial_energy_np`、`vjepa2ac_l1_energy_np`、`DIST_OPTIONS`）位置与行为不变。

---

## 7. HF Datasets 契約（W4 重構 — 2026-12-22 使用者指示）

> 指示：所有 dataset 用 HuggingFace datasets format。依赖：`datasets>=3.0`＋`pillow>=10`。
> 核心原则：**HF Dataset 是存储/交换层；wrapper 维持 numpy sample 契约**
> （training/harness 消费者的 `__getitem__` 回传不变）。

### 7.1 LocoMan（data/locoman_dataset.py）

- Canonical Features（`locoman_features()`）：
  - `image`: `Image()`（PIL 存储；wrapper `__getitem__` 转回 numpy uint8 (3,H,W)）
  - `proprio`: dict of Sequences——joints_pos(29)/joints_vel(29)/base_pose(6)/com(3)
  - `action`: Sequence(Sequence(Value("float32"), length=78), length=16)（binary-hand 模式 66）
  - `language`/`task_id`/`scene_id`/`trajectory_id`: Value("string")
  - `subgoal_annotations`: 可空标注栏位
- `build_synthetic_locoman(...) -> datasets.Dataset`：确定性（SeedSequence）、标 MOCK。
- `load_locoman(hub_id="Zhutengjie/LocoMan", config=None, root=None)`：
  - **HF Hub 官方 repo 已查证存在**（2026-12-22：public、parquet、LeRobot v2.1 标签、
    10M–100M rows；configs：`default`＝MuJoCo 4,549 eps/2.57M frames、
    `isaacsim_left`＝Isaac Sim 500 eps；另有 121 任務 50Hz CSV raw trajectories）。
  - LeRobot v2.1 欄位映射＝Risk R3 server 查证 TODO（observed columns 对账后填 mapping；
    映射失败时 raise 并列出实际栏位——不猜）。
- `LocoManDataset` class：wrapper（持 `datasets.Dataset`＋config）；`__getitem__` 回传
  现有 numpy sample 契约（不变）；`.hf_dataset` property；`save_to_disk`/`load_from_disk`。
- `LocoManCollator`/`LocoManTaskRegistry`/`TaskSpec` 不变。

### 7.2 Human Video（data/human_video.py）

- 同模式：clip 级 rows（video_id/timestamps/frames）；frames 存储格式以本机实测
  `datasets` 5.x 支援为准（候选：Sequence(Image()) 或 nested uint8 Sequence＋shape 栏位）。
- `latent_action_pseudo_labels` 接口不变（numpy in/out）。
- real mode（视频解码）维持 server TODO；synthetic mode 建真 datasets.Dataset（MOCK）。

### 7.3 Reference Bank（data/reference_bank.py）

- `ReferenceRecord` dataclass 不变（内存列代表）。
- 存储层改 HF：`save(path_dir)` → `datasets.Dataset.save_to_disk`；`load` → `load_from_disk`；
  z 数组＝flattened Sequence(float32)＋shape 栏位。npz 格式退役（stage_s 输出同步更新）。
- `build/split/qc_sample/references_for` 邏輯與簽名不變（內部 numpy）。
- **Sub-task naming（E3，2026-12-24）**：`stage_s.vlm_namer.*`
  （endpoint/model/temperature/max_tokens/timeout_s/retries/reasoning_effort/
  api_key_env）→ `OpenAICompatibleVlmNamer`（OpenAI-compatible
  `/chat/completions`；segment 關鍵幀→PNG data-URI；temperature 0＋
  reasoning_effort=none——user-hosted Qwen4 endpoint 實測 accepted）。
  endpoint 未配置 → 模板 fallback；呼叫失敗 → 模板＋summary 計數
  （`vlm_naming.enabled/named/failed`，誠實紀律 §7.4）。`ReferenceBank.build`
  新增 `named_texts={(traj_id,start,end): text}` 參數（優先於 vlm_namer
  hook；legacy 2-arg hook 向後兼容）。public repo 不 committing 內網 endpoint。

### 7.4 通用规则

- 所有 synthetic 产出标 MOCK（datasets metadata 或 wrapper 属性）。
- torch-free：datasets/pillow 不拉 torch；data/ 模块维持 §0.3 契约（本机可测）。
- `jaguar/constants.py`＝SONIC_DIM/FINGER_DIM/ACTION_DIM/CHUNK/BINARY_* 唯一 source；
  representation/encoders.py 与 datasets 皆 import/re-export 自彼。
