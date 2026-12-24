# JAGUAR：JEPA-Augmented Goal-conditioned Unified Action Reasoning
## 人形機器人 Loco-Manipulation 三層式潛在規劃架構 —— 研究提案

版本：v0.15｜日期：2026-12-24｜基礎：`humanoid_loco_manipulation_survey_2026.html`（同日整理）｜產物路徑：~/JAGUAR/

**v0.15 更新日誌**（提案人指令 2026-12-24：「我剛剛跟你說的問題都是我們要做實驗驗證有沒有用，我希望要做到以上我剛剛說的能力」）：三个研究方向从文獻調研判定升级為**預注册实验的能力目標**——新增 **§8.15 研究問題與預注册實驗：三个能力目標**：RQ1 JEPA scaling law（latents 快取＋predictor 10M–500M 主軸网格＋power-law 拟合與外推驗證、檢驗 LeVJEPA 係數迁移、~400–700 GPU-hours）；RQ2 視覺/語言/動作同一 latent space 相互促進（A15 λ_txt×action-conditioning 因子消融＋護欄套件＋交互項超加性判据、填補 L4「統一連續 latent＋JEPA 式 joint objective」空白）；RQ3 zero-shot language→action（36-train/85 held-out L0–L5 分层協議＋LGF 三臂＋SVP-as-filter＋gate 校准曲線、L3 composition >20% real＝領域貢獻目標）。證據基礎：outputs/research_directions_integration_2026-12.md＋三份調研報告（deleg_304bf059；關鍵論文 2612.06223/2608.10780 已 parent 複核）；所有數字錨定證據、[uncertain]/[極新] 標注、負結果路徑預寫。交叉更新：§0 能力目標段、§8.7 A15 行（A1–A15）、§8.9 矩陣 RQ 三行、§8.11 預注册範圍、§10 風險行、§11 時程、§12 貢獻第 7 條、§13 追溯、§14 参考文献。對應 IMPLEMENTATION_PLAN Phase 12（P12.1–P12.9）。**（同日修訂）**依提案人指令「Scaling不只是模型大小還有不同的dataset以及data的量」，§8.15.1 扩展為**多维 scaling**：資料量（絕對單位＋任務數/demos-per-task 兩線）與資料來源/dataset 軸（D1 IsaacSim／D2 MuJoCo／D3 人類影片／D4 cross-embodiment）升為共同主軸；刻面 2 扩為 cross-dataset 系数迁移（universal vs domain-specific）；新增刻面 4＋判据 4（資料效率分解：量 vs 多樣性）；預算更新 ~650–1150 GPU-hours【估計】、時程 ~6–9 週。

**v0.14 更新日誌**（提案人提問「我們一定要候選動作嗎？GR00T N1.7 的 System 1 看起來是直接推論未來 action trajectories」）：查證確認 GR00T N1（N1.7 沿用同機制）S1 = DiT＋flow matching、K=4 Euler 步直接推論 H=16 chunk（63.9ms/chunk@L40）、無候選池無驗證無搜尋——提案人讀法正確。v0.13 的 always-on generate-and-test 有兩個真實問題：(a) 每個週期 32 候選 rollout 對簡單階段是算力浪費；(b) 與雙过程理論「System 1 預設快而儉」矛盾。故 §4.4 改為**自適應雙速規劃器**：預設快路徑＝flow 頭直接推論＋單一 latent 後果速查（~40–60ms，貼近 GR00T 量級）；升速路徑＝候選搜尋＋CEM（風險/能量/包絡/contact-rich 四類訊號觸發，<100ms）。「透過 latents 看後果」Requirement 兩條路徑都保留。§4.9 延遲表、§5.4 數學（自適應 gate＋期望复杂度 ~1/5）、三速表、A2（改四臂）、H4、W2、§9 N2 重定位（signal-gated 自适应算力分配）、v0.13 框修訂註同步更新。

**v0.13 更新日誌**（提案人提問「System 1 是什麼？LGF 怎麼跟 System 1 好像一樣？System 1 不是 flow matching action expert 嗎？」）：§4.4 新增澄清框「LGF ≠ J1 flow 策略頭」——同一個數學（conditional flow matching）但不同層、不同分佈、不同消費者；System 1 不是單一 flow action expert，而是四步混合規劃器（flow 提案＋predictor latent 後果驗證＋能量＋CEM）；附完整數據流鏈（誰產什麼、誰消費什麼）。

**v0.12 更新日誌**（提案人提問「System 2 是 LLM 嗎？latent code 怎麼產生？」）：§4.8 新增「System 2 組成與 latent code 產生機制」澄清框——System 2 非單一 LLM，而是三組件（VLM 分解器＋LGF 目標合成器＋grounding/J0 包絡）以「sub-task 文字」為介面；LLM 不輸出 latent code；五步產生流程；三個替代方案（LLM 投影頭/像素生成/檢索）誠實對比與不採用理由。

**v0.11 更新日誌**（提案人：discriminator 也要判斷 latent code 是 real 還是 generated）：新增 **RAG-5 latent 級對抗真實性（§7.2）**——條件式 discriminator D 判斷 goal latent 真偽（real＝Stage S reference bank、generated＝LGF 採樣、context 配對），hinge 損失＋FM/對比暖啟動排程＋模式塌縮三重監控（M6 覆蓋／D 分數飽和／R4 趨勢）；D 复用為 Stage V 审计指标 **R4（D-AUC，held-out，目標 ≤0.65≈不可区分，§8.14 V.1b）** 並與 R1/R2 交叉检查；D 也审计像素兜底路徑（編碼生成影像的可detectability）。§7.1 加「文字層 GAN 拒绝／latent 層 GAN 採用」的層級一致性註（離散輸出不穩、連續輸出穩）。§8.9 H2、§8.14 Wave 1、§11 M3–4、§13 同步更新。

**v0.10 更新日誌**（提案人两个想法 formalize）：(1) **Stage S 训练集前处理**——sub-task 切分＋sub-task 边界**正確 reference latents z*_i** 当 LGF 參考目標（§7 新 Stage S 列）；驗證升级為 reference 級 R1–R3（§8.14 V.1b），**decode-to-image 降级为可選 diagnostic**（提案人：重建影像违背 JEPA 初衷）；(2) **两个新训练方法**——§7.1 **LGD**（Latent-Grounded Decomposition：reference SFT → 对抗偏好（DPO 式、6 种合成负例含 2 种 JEPA-native）→ 执行接地优势条件 RL（能量差做 per-sub-task credit＋latent 粒度惩罚））；§7.2 **RAG**（Reference-Anchored Goal Flow：reference 监督 FM → JEPA 对比 InfoNCE → predictor 一致性 → 能量加权/修复回灌）。§4.8 来源表、§5.7、§8.9 H2、§8.14、§11 时程（M1–6）、§12.2、§13 同步更新。

**v0.9 更新日誌**（Stage V Hard Gate）：依提案人要求把「驗證 subgoal latents 有效」定為**第一實驗階段**——新增 §8.14 Stage V（波次设计：Wave 1 不需 J1／Wave 2 需 J1；gate G1/G2；预注册门槛；失败决策树＋Pivot；提案人的 decode-to-image 點子 formalize 为 V.2 主視覺审计，加 decoder 驗證 V.0a、NN 检索交叉检查 V.0b、Wave 2 sim-render 升级）；§11 时间线重排（M1–2 preliminary LGF＋V.0 pilot；M3–4 Wave 1＋G1；M5–6 Wave 2＋G2，G2 过才跑全量评测）；§8.9 H2 列、§8.13 指引、§12.6 同步更新。

**v0.8 更新日誌**：新增 §8.13「Subgoal latent 有效性驗證協議（SVP）」——回答提案人質疑「LGF 生成的目標 latent 怎麼驗證有效、不是幻覺」：有效性定義 V1–V5、外部錨點層級（破循環性）、指標套件 M1–M8（manifold NN/Fréchet latent 距離、demo 匹配、goal-following success、能量-現實校準、負對照判別力、多樣性、條件敏感、進度曲線）、指標自對抗紀律、online/offline 分層；§8.7 新增 A14（SVP-as-filter ablation）；§8.9 H2 列、§8.12、§12.4、§4.8 指引、§13 同步更新。

**v0.7 更新日誌**：§4.8 新增「latent 來源鏈」对照表——明確回答「J2 目標 latent 從哪來、是否真實影像」：輸入端＝真實影像編碼；LGF 訓練目標＝真實 achieved-state latents（LocoMan 遥操作终態＋人類影片 pseudo-labels）；推斷期目標＝latent 空間合成（無像素生成），经 Verify–Repair 與真機成功率雙重錨定；像素生成僅為 novel 場景兜底且必過驗證。

**v0.6 更新日誌**（A 級會議組合）：依提案人要求把投稿範圍扩展到 NeurIPS/ICLR/ICML/AAAI/ECCV/ICCV 等——§8.11 投稿事实更新（RSS 2027 两阶段 shepherding 制與姓名公開、dual submission「重疊數天即違規」、CoRL 2027 估算 ~5/27、ICLR 2027 已過 9/25）；原「CoRL 2027 主目標」经时程核验过于乐观，改为**会场组合矩阵＋推荐主链 AAAI 2028→RSS 2028＋激进替代 ICLR 2028（含单发风险取舍）＋CoRL 2027 LBR checkpoint**；§11 M7–12 加入投稿节点。

**v0.5 更新日誌**（CoRL/RSS 投稿對標）：新增 §8.9 Claim–Evidence Matrix（每個主張钉到實驗＋预注册判据＋失敗降級路徑）、§8.10 前人實驗方法論參考清單（10 個工作的具體實驗設計→我們採用什麼）、§8.11 嚴謹性與可復现性 checklist＋投稿策略（RSS/CoRL 2026 cycle 規定已查證）、§8.12 threats to validity 預寫；§8.7 新增 A13（目標鏈長度 scaling）；§11 時程加入預注册里程碑；§12 新增方法論嚴謹性贡献。

**v0.4 更新日誌**：新增 §2.7「System 0/1/2 工作優缺點比較與 JAGUAR 頭對頭分析」——逐工作優劣表（11 項）、家族共性弱點 W1–W6、九條「弱點→改善機制→novelty→驗證 ablation」頭對頭表、novelty 定位聲明（供論文使用）、建設性借用清單；survey §7.5 同步加入共性弱點速覽。

**v0.3 更新日誌**：(1) 新增 §2.6「System 0/1/2（fast/slow、tri-system）架構全景」——補齊 Helix 02（S0/S1/S2 三層）、GR00T N1→N1.7、GR00T 2 部署堆疊、FiS、Hume、Video2Act、DualVLN、OpenHelix、SuperServo、Curr-0 等，並誠實澄清 π0 歸屬（monolithic；System 1/2 明確框架見 Hi Robot，π0.5 為內化階層）；(2) §1.2 備註、§9 N5、§10 風險表、§13 追溯矩陣、§14 參考文獻同步更新。

**v0.2 更新日誌**：(1) 新增 §5 formal 數學表述（問題定義、损失函数、能量函数、规划器、TTA、自我改進、复杂度分析）；(2) §8 评估全面重写——改用 **LocoMan 统一基准（arXiv:2612.01678）** 做同基准、同数据集的 SOTA 比较，含等数据/等算力公平协议与 12 组 ablation（A1–A12）；(3) 基线身份与开源状态更新（WB-WAM/MotionWAM/OpenWAM；GR00T 2 权重截至 2026-12-22 尚未发布）；(4) 全文重新编号（原 §5–§13 → §6–§14）。

所有引用工作之 arXiv 编号与数据均出自公开论文/官方页面；标注【目标】者为提案设定值、非既有结果；标注【设计依据】者为推理而非定理。

---

### 0. 一句話摘要

沿用已被 GR00T 2（"Think Slow, Move Fast"）與 Figure Helix（System 1/2）驗證成熟的**三層式架構**，但把三個核心換掉：

- **System 2（皮質層，0.5–2 Hz）**：VLM 把工作拆成 sub-task 後，不生成像素級目標影像，而是用「潛在目標流（Latent Goal Flow, LGF）」模型**直接在 JEPA 表徵空間合成一串可達成的 latent goals**（目標是分佈而非單點），並經「生成–驗證–修復」迴路確保每個 goal 物理可達。
- **System 1（小腦層，5–10 Hz 重規劃）**：不同於 GR00T 2 的 world-action model 用擴散模型「生成未來影片」來推理，我們的 System 1 用**動作條件式 latent 世界模型（JEPA-WM 家族）直接在表徵空間看『當前動作對未來造成什麼結果』**，配上「攤銷式提案 + 暖啟動搜尋 + 潛在能量驗證」的混合規劃器、空間分解的風險感知能量函數、與門控測試時自適應（gated TTA）。
- **System 0（脊髓層，50 Hz+）**：直接採用已開源的 **GEAR-SONIC** 全身控制器（NVIDIA，2026-02 release checkpoints），但新增**雙向可行性接口**——控制器把平衡邊際、工作空間包絡、追蹤誤差往上回報，成為 System 1 預測器的上下文與 System 2 目標驗證的依據。

**評估承諾（v0.2 新增）**：全部模擬比較在 **LocoMan 統一基準**（同数据集、同協議、同初始場景、720 trials/方法）上進行，直接对标已公開的 SOTA 分數（現記分線：WB-WAM 62.95%）；所有方法以等数据（Track A）與 declared 預訓練（Track B）雙軌比較；12 组 pre-registered ablation 逐項驗證每個 design choice。

**能力目標（v0.15 新增，提案人指令 2026-12-24）**：三个研究方向定為**預注册实验的能力目標**——RQ1 JEPA scaling law 行不行（刻面化：power-law 成立／係數可迁移／閉環传导）、RQ2 視覺/語言/動作同一 latent space 相互促進（交互項超加性判据）、RQ3 通過語言理解從未訓練過的任務並在物理世界完成（L0–L5 分层、L3 composition >20% real＝領域貢獻門檻）——各有預注册判据與預寫負結果路徑（§8.15）。

命名由來：Jaguar（美洲豹）＝敏捷、全身協調、爆發性移動中精確出擊，貼合 loco-manipulation 的本質。

---

### 1. 動機與問題定義

#### 1.1 問題

人形 loco-manipulation 要求機器人在**維持動態平衡、移動基座的同時**執行灵巧操作（走動抓取、蹲下收拾、腳部操作）。現有方法两大缺陷（引自 WholeBodyVLA, arXiv:2512.11047 的問題意識）：

1. 模組化方法（RL 步態 + 獨立操作策略）缺乏 **manipulation-aware locomotion**——移動控制器不知道手在做什麼，操作策略不知道基座會怎麼動；
2. 端到端方法要嘛只輸出上肢動作（GR00T N1 系列、π0 系列本質是桌面操作 VLA），要嘛用影片生成做全身規劃（GR00T 2、WB-WAM），計算昂貴且失敗模式難除錯（DreamZero 論文自承：失敗多來自影片生成誤差）。

#### 1.2 架構現狀：为什么 System 0/1/2 值得沿用

| 系統 | GR00T 2（2026.11） | Figure Helix（2025.02） | GR00T N1（2025.03） | 本提案 JAGUAR |
|---|---|---|---|---|
| 慢層 | 推理模型選任務、視覺操縱（WAM API） | System 2：語義推理（VLM） | System 2：VLM 場景理解 | **J2：任務拆解 + latent goal 合成 + 驗證** |
| 中層 | GR00T 2 Lightning：影片+動作擴散（WAM），124ms onboard | System 1：直覺式視覺動作反應（高頻） | System 1：擴散/flow 動作頭 | **J1：latent 世界模型 + 混合規劃（不生成影片）** |
| 快層 | SONIC 全身控制器，50Hz 執行 token（獨立 Jetson Orin NX） | （低層控制） | （低層控制） | **J0：GEAR-SONIC + 雙向可行性接口** |
| 接口 | 78-dim 全身 token（SONIC 論文：64-dim motion token + 14-dim 手指） | — | — | 沿用 SONIC token 接口，**外加 margin feedback 上行通道** |

備註（誠實起見）：GR00T N1 論文原文是 dual-system（System 1 快動作頭 / System 2 慢 VLM）；GR00T 2 在實際部署上疊了推理模型，形成事實上的三層；Helix（2025.02）是 System 1/2 雙層、並已於 2026.01 升級為 **Helix 02 的 S0/S1/S2 三層**（S0@1kHz 全身控制基礎模型）——工業界目前最完整的 tri-system 參照。提案人要求的「System 0/1/2」三分法與 GR00T 2 的實際部署堆疊及 Helix 02 一致，本提案採用之；dual/tri-system 工作的完整全景與 π0 歸屬澄清見 §2.6。另一佐證：LocoMan 基準（§8.1）的標準協議就是「高層 VLA 輸出 64-dim SONIC token → SONIC 1.1 低層執行」的兩層堆疊，與我們 J1→J0 接口同構。

#### 1.3 核心假設（本提案的賭註）

- **H1（表徵即後果）**：對「動作→後果」的推理，在 JEPA 表徵空間做比在像素空間做更好——預測更便宜（LeWAM：每個 action chunk 270 GFLOPs vs π0.5 的 3,604 GFLOPs；V-JEPA 2-AC 每動作 16 秒 vs Cosmos 影片規劃 4 分鐘）、可除錯（能量 landscape 可視覺化）、且足以支撐閉環控制（V-JEPA 2-AC zero-shot Franka 已驗證）。
- **H2（目標可以是 latent 的）**：sub-goal 不需要是影像；在 achieved-state 上訓練的 latent 目標生成器，能合成「物理可達、視角一致、語義正確」的潛在目標序列。
- **H3（身體狀態應該反饋給規劃）**：loco-manipulation 的瓶颈是「移動控制器不知道操作後果」；把 System 0 的可行性資訊（平衡邊際等）注入 J1/J2，比單純堆資料（WholeBodyVLA 的解法）更直接。
- **H4（規劃可以被攤銷）**：世界模型規劃（CEM）與攤銷策略（BC/flow policy）可以互補——策略提案、模型驗證、搜尋精修，在 <100ms 內同時拿到兩者的好處。

#### 1.4 範圍限定與平台對齊（v0.2 更新）

- 本提案聚焦**雙臂人形**的 loco-manipulation。模擬評估平台直接採用 **LocoMan 的 modified Unitree G1 配置**（29-DoF + 兩隻 7-DoF 三指手〔手簡化為固定閉環連桿+二元開合命令〕、頭部 ZED 2i 相機），以保證 sim-to-real 一致性；真機實驗用對應實體平台（LocoMan 已驗證 zero-shot sim-to-real）。
- 不重做全身控制基礎模型（用 GEAR-SONIC 開源權重，且 LocoMan 協議本身就以 SONIC 為低層控制器）、不重做影片理解骨幹（用 V-JEPA 2.1 開源權重，MIT 授權）。四足、輪式不在範圍。
- 真機需要 G1 一台 + Jetson Thor（或工作站 RTX 5090/4090）。

---

### 2. 前期工作比較：優勢、劣勢、我們借用什麼

#### 2.1 JEPA / latent 規劃家族（System 1 的直接血統）

| 工作 | 核心idea | 優勢 | 劣勢 / 限制 | 我們借用 |
|---|---|---|---|---|
| **V-JEPA 2-AC**（arXiv:2506.09985, Meta） | 凍結 V-JEPA 2 編碼器 + 動作條件 predictor，用 CEM 在 latent 空間做 MPC，目標=image goal | 62 小時無標註資料即 zero-shot 部署新實驗室 Franka；規劃比 Cosmos 快 15 倍；能量 landscape 平滑局部凸、可視覺化除錯 | ① 每動作仍需 16 秒（800 樣本 CEM）；② 只支援影像目標、需人工給 sub-goal 影像；③ 只有 7-DoF 末端動作，無全身/導航；④ 對相機位置敏感（無標定、靠手動試）；⑤ 凍結編碼器、無測試時適應；⑥ 自承長時程誤差累積 | 整體框架（凍結encoder+AC predictor+latent MPC）、能量函數原型（§5.3 對其做一般化）、CEM 規劃器 |
| **JEPA-WM 系統性研究**（arXiv:2512.24497, Meta FAIR+INRIA+ENS+NYU, LeCun 合著） | 把 JEPA-WM 家族形式化，消融架構/目標/規劃器 | 給出可操作配方：本體感受輸入有幫助、multi-step rollout loss 優於單步、AdaLN 動作條件平均最佳、context W=3 足夠、CEM-L2 最穩、梯度法在 contact-rich 會卡 local minima、**規模在模擬無增益但真實資料有增益**、真實感場景 DINOv3 編碼器優於影片編碼器 | 是「配方研究」非完整系統；任務是桌面/導航級；未處理目標生成 | 全部設計決策的實證依據（predictor 規模、loss、條件注入、規劃器選擇） |
| **AdaJEPA**（arXiv:2606.32026, NYU+AMI Labs, LeCun 合著） | MPC 閉環內做測試時適應：執行後用觀察到的轉移當自監督訊號更新模型再規劃 | 直接對付分佈移動導致的規劃失敗；每個重規劃步只需 1 步梯度 | ① 只驗證 goal-reaching 任務；② 無穩定性機制（持續適應可能漂移/災難性遺忘）；③ 無全身、無語言、無目標生成 | TTA 的自監督訊號設計（§5.5）；我們加上「能量改善門控 + 轉移回放」 |
| **LeWAM**（arXiv:2610.12818） | 端到端 JEPA：下一 latent 狀態預測 + 動作 flow matching 聯合訓練；isotropic Gaussian latent 約束；單模型同時支援策略執行與規劃 | 規劃快 32.3 倍；contact-rich 28.6%→89.7%、長時程 10.9%→46.2%；真機上與 Diffusion Policy、π0.5 相當但計算省 13.3 倍；證明「凍結 V-JEPA 2.1 encoder」與「從頭訓 encoder」效果相當 | ① 靠遥操作示範逐任務套件訓練，無 web-scale/人類影片預訓練；② 目標仍是 image goal 或無目標 BC；③ 非人形全身；④ Gaussian 約束可能限制表徵表達力 | flow-matching 動作頭（攤銷提案器，§5.4）、latent 約束思路、GFLOPs 效率基準 |
| **RoboJEPA**（arXiv:2610.10515） | 机器人 latent 世界模型的**規模化研究**：如何随模型規模/資料/算力扩展 | 補上領域缺的「規模化原則」——知道該把算力花在哪 | 研究導向，無完整 loco-manipulation 系統；未驗證人形全身任務 | 規模化原則用於 J1 predictor 的規模決策 + ablation A9 |
| **DINO-WM / PLDM / LeWM**（Zhou 2024; Sobal 2025; Maes 2026） | DINOv2 表徵世界模型 / latent diffusion 規劃 / 端到端 latent WM | 家族對照組；DINO 系編碼器在真實感場景強 | 均僅模擬驗證（LeWAM 論文語），無真機全身 | 作為 ablation 對照；DINOv3 當 encoder 備援 |
| **JEPA-WAM**（arXiv:2608.09381; stage 版 2608.10780） | 在預訓練 V-JEPA 空間建 latent WAM：共享 predictor 耦合作用轉移預測與連續動作生成；stage-level 版預測「下一階段」latent 目標 | LIBERO-Plus 79.2%（無大規模策略預訓練最佳）、套 π0.5 達 86.3%；RoboTwin 2.0 90.25%；證明 JEPA 表徵可直接塑造動作骨幹 | ① 桌面雙臂操作，非人形 loco-manipulation；② 無測試時適應；③ stage 目標靠規則推斷而非合成 | 「共享 predictor 同時監督轉移與動作」的耦合設計；stage-level 目標概念（我們升級为合成的 latent goal，§5.7） |

#### 2.2 像素生成 WAM / 混合路線（System 1 的競爭方案）

| 工作 | 核心idea | 優勢 | 劣勢（相對於我們的 latent 路線） | 借鏡 |
|---|---|---|---|---|
| **GR00T 2 / DreamZero**（arXiv:2602.15922; research.nvidia.com/labs/gear/gr00t-2） | 影片+動作擴散 transformer 联合去噪；40 萬小時人類影片預訓練；X-adaptability；Lightning/Turbo 2B onboard 124ms + SONIC 50Hz | 物理先驗最豐富（直接學影片動態）；跨具身迁移強（zero-shot 40%、5-shot 95%）；真機 RL 自我改進 88–96% | ① 影片去噪計算昂貴，onboard 只能靠砍到 2B + 高壓縮編碼；② 失敗模式在影片生成端（DreamZero 自承），除錯要看影片；③ 目標仍是語言指令，無顯式 sub-goal 序列；④ 規劃與執行耦合在單一擴散模型，難做「驗證–修復」；⑤ **權重截至 2026-12-22 尚未發布、授權未公布**（見 §8.4） | 延遲基準（124ms）、token 接口、真機 RL 設定、Turbo 的任務組（當我們的對照組） |
| **WB-WAM**（arXiv:2609.34199; wb-wam.github.io; 開源 WB-WaM/WB-WAM-Official） | 影片生成式 WAM + **显式全身動作監督**（body/root/dexterous hand 共享物理動作空間）；三階段：異質預訓練 → PICO 重定向示範 → 机器人任務適配 | **LocoMan 基準現記分 SOTA：62.95% overall**；程式碼開源；是「預測未來」路線在人形上最强的公開證據 | ① 影片去噪計算；② 反應式執行，**無顯式目標鏈**（長時程类别 42.04% 是其最弱項之一）；③ 無測試時適應；④ 姿勢適應（51.00%）與全身協調（55.67%）仍不穩 | 最近的競爭對手：我們用「latent 後果預測」取代「影片生成」、加目標鏈（J2）與雙向接口（J0）；其弱項类别正是我们的设计目标（§8.2） |
| **π0.7**（arXiv:2604.15483） | world model 當 subgoal image provider：視覺未來目標進 prompt，VLA 學動作 | 產業龍頭背書「WM+VLA 融合」方向；zero-shot 跨具身折衣；82.1%/47.3% | ① subgoal 仍是**像素影像**——生成成本、視角不一致、可達性無保證；② 無全身 loco-manipulation 驗證；③ 閉源（openpi 未收錄） | 「WM 供目標」的抽象思路；我們把「影像目標」換成「latent 目標」（§5.7 LGF） |
| **Cosmos / GR00T-Dreams** | 世界基礎模型生成合成軌跡資料 | 合成資料管線成熟、開源 | 是**資料工具**不是控制架構；4 分鐘/動作級規劃速度不適合閉環 | 合成資料管線（Stage C 用）；GR00T 2 同期開源的 SimFoundry real-to-sim 管線亦可利用 |

#### 2.3 人形 loco-manipulation 專屬工作（架構對照組）

| 工作 | 核心idea | 優勢 | 劣勢 | 借鏡 |
|---|---|---|---|---|
| **WholeBodyVLA**（arXiv:2512.11047, ICLR 2026） | 從無動作標註的 egocentric 影片學統一 latent actions（LAM）；VLM 出 latent action tokens（~10Hz）→ 雙臂動作 + locomotion 指令；底層 LMO RL 50Hz | 大空間閉環 loco-manipulation；資料效率（免標註） | ① 平台是 **Agibot X2**（與 LocoMan/G1 協議不同本體，無法直接同基準比較，見 §8.4）；② 目標空間是顯式動作/指令，無 latent 目標序列；③ 無世界模型後果預測（reactive）；④ manipulation-aware locomotion 靠資料堆疊而非結構性反饋 | latent action 學習（Stage B）；LMO 式雙層執行概念（移植為 G1 上的 reimplemented baseline，§8.4） |
| **SONIC + GR00T N1.5**（arXiv:2511.07820, Science Robotics） | VLA 輸出 78-dim 全身 token（64-dim universal motion token + 14-dim 手指），SONIC 42M tracker 50Hz 執行；五任務含腳踩踏板、單腿平衡投擲，平均 75% | 開源權重（GEAR-SONIC, 2026-02 release）；token 接口已被證明可承載全身技能；OOD 動作追蹤 99.6%；**LocoMan 整個基準即以 SONIC 为低層控制器、64-dim token 为動作空間** | ① 上層 VLA（N1.5）是桌面操作模型，**無顯式目標/後果推理**；② 接口單向（只收指令、不回報可行性）；③ 複雜序列任務（可樂入桶）僅 60% | **System 0 直接沿用**；token 接口；五任務組（真機互補套件，§8.6） |
| **Humanoid-VLA**（arXiv:2502.14795）/ **Psi0/Ψ0**（RSS'26）/ **HAF-VLA** | language-motion 預對齊 / egocentric 影片預訓練+遥操作 post-train / 分層 action-flow + stage embedding | 各自證明人類影片對人形控制有效 | 皆為「感知→動作」直接映射，無世界模型、無目標序列、無 TTA；Ψ0 在 LocoMan 上仅 27.28%（姿勢適應 11.00%、雙臂協調 8.70%——egocentric 影片預訓練未轉移到全身姿勢變化） | 人類影片預訓練策略（Stage B）；stage embedding 概念（我們的 stage = latent goal 切換點） |
| **Helix**（figure.ai/news/helix） | System 1（高頻反應）+ System 2（VLM 推理），首個全上半身高頻連續控制 VLA | 架構成熟度工業驗證 | 閉源；上半部控制為主；無目標生成/世界模型 | 雙層頻率分工設計（我們的 0.5–2Hz / 5–10Hz / 50Hz 三速） |

#### 2.4 缺口分析（Gap Analysis）→ 提案的 six 個著力點

- **G1 目標生成缺口**：latent 規劃家族（V-JEPA 2-AC、AdaJEPA、LeWAM）全部**假設目標已存在**（人工給影像 goal）；人形工作（WholeBodyVLA、SONIC+N1.5、WB-WAM）只有語言指令、無顯式目標序列。**没有人做「從語言自動合成一串可驗證的 latent goals」**。
- **G2 規劃速度–品質缺口**：CEM 類世界模型規劃 16 秒/動作（V-JEPA 2-AC），攤銷策略快但無模型接地；**没有人形全身任務上的「攤銷提案+暖啟動搜尋+能量驗證」混合規劃**。
- **G3 長時程缺口**：V-JEPA 2-AC 明確承认自回歸誤差累積與搜索空間爆炸；**沒有風險感知（uncertainty-penalized）latent 規劃 + subgoal 重錨定的系統性處理**。WB-WAM 長時程 42.04% 印證此缺口在 SOTA 上仍_open。
- **G4 測試時適應缺口**：AdaJEPA 只在 goal-reaching 验证、無穩定門控；**沒有人形 loco-manipulation 上的門控 TTA**。
- **G5 接口缺口**：SONIC/HOVER/WholeBodyVLA 的控制接口全是單向命令流；**「身體可行性狀態（平衡邊際、工作空間包絡）上行反饋給規劃層」在 loco-manipulation 文獻中不存在**。WB-WAM 姿勢適應/全身協調的弱項（51.00/55.67）印證身体状態未被規劃层消费。
- **G6 資料缺口**：人形遥操作資料極稀缺（GR00T 2 的 G1 遥操作僅 275 小時）；無標註影片的 latent action 學習 exists（WholeBodyVLA、GO-1）但**未在密集 JEPA 表徵空間、未對齊全身 token 接口**。LocoMan 数据集（14,510 條 G1 遥操作軌跡、SONIC token 動作空間、CC BY 4.0）部分緩解此缺口，且與我們的接口完全同構。

**評測基建note（v0.2）**：评测碎片化的缺口已被部分填補——LocoMan（arXiv:2612.01678, 2026-12-01, CC BY 4.0）提供首个统一的大规模全身人形 loco-manipulation 数据集+基准（§8.1）。本提案的评估全面採用它，因此 G1–G6 是方法論缺口而非評測缺口；我們仍新增 T7 干擾任務與除錯協議（§8.6/§8.8）作为評測贡献。

#### 2.5 人形 WAM 競合格局（LocoMan 排行榜生態，v0.2 新增）

LocoMan 排行榜上除了 VLA 基線（π0.5、GR00T N1.7）外，已有三個 WAM 系方法提交，加上未上榜但同路線的工作，構成我們最直接的競爭圈：

| 工作 | 路线 | 状态 | 与 JAGUAR 的路线差异 |
|---|---|---|---|
| **WB-WAM**（2609.34199） | 影片生成 WAM + 全身動作監督 | LocoMan SOTA 62.95%；開源 | 我們不生成影片；加目標鏈/TTA/雙向接口 |
| **MotionWAM**（2606.09215） | 雙 DiT「基礎 WAM」：Video DiT 預訓練於 egocentric 人類+人形影片；Motion DiT 以 embodiment tags 在異質 G1 資料上 co-train，預測离散 motion token index + 連續末端值 | 37.20%；即時性導向 | 它仍以影片生成为監督主體；我们的後果預測纯 latent，且動作空間直接对齐 SONIC token |
| **OpenWAM**（openwam.stanford.edu） | 開放可組合 WAM 框架：因果機器人影片基礎 + 可配置互動程序 + 區域動態模型 | 30.85%；框架導向 | 框架层互補關係：OpenWAM 的「可組合動態模型」概念可借鏡为 J1 predictor 的模块化实验平台 |
| **WholeBodyWAM**（2609.16644 / 2609.18197） | 從大規模異質運動資源學可迁移的全身動態先驗，再_target robot 訓練 | 未見於排行榜表 | 其「運動先驗→世界模型」思路与我們 Stage B（人類影片 latent action 預訓練）相通，但他們用動作資源、我們用 JEPA 表徵空間 |

**定位判斷**：排行榜现有方法全部是「反應式」的（observation → action，無顯式目標序列、無後果驗證、無測試時適應）。JAGUAR 的差异化不在「換一個更大的模型」，而在**決策結構**：目標鏈（J2）+ 後果驗證（J1 能量）+ 身體反饋（J0 接口）。這使得我們可以與它們錯位竞争——即使總分接近，我们在 long-horizon / whole-body coordination / 分佈移動三个維度应有结构性优势（§8.7 的 ablation 就是為了驗證這個判斷）。

#### 2.6 System 0/1/2（fast/slow、tri-system）架構全景（v0.3 新增）

提案人要求補齊採用 System 0/1/2（或 dual-system fast/slow）架構的工作。查證後先做一個**誠實澄清**，再給全景表——因為「誰採用 System 0/1/2」這個歸屬本身有精確度問題，論文引用時會被审稿人检验。

**（a）π0 歸屬澄清（重要）**

- π0 論文（arXiv:2410.24164）**沒有**使用 System 1/2 標籤。其架構為「pre-trained VLM backbone（PaliGemma）+ flow-matching action expert」，且 action expert 與 VLM 在同一 transformer 內、逐層 attends to VLM tokens。VLA 生命週期 survey（arXiv:2611.18372）因此把 π0 與 RT-2、OpenVLA 並列為 **monolithic**（單一網路：觀察→動作），與 **dual-system**（GR00T N1、CogACT：慢 VLM 與快動作模組之間傳遞單一 latent）和 **hierarchical**（Hi Robot、HAMSTER、MemER 等：显式可解讀中介）三分。
- PI 生態中**明確**使用 System 1/2 框架的是 **Hi Robot**（pi.website/research/hirobot, 2025.02）：π0 作為「instinctual, reactive **System 1**」、上層同 backbone 的 VLM 作為「deliberative **System 2**」，two-level inference（System 2 拆解任務、「whisper」subtask 給 π0），明引 Kahneman 框架。
- **π0.5**（arXiv:2504.16054; pi.website/blog/pi05）把階層**內化**進單一模型：先自回歸產生高層 subtask token（System 2 式 chain-of-thought），再由 flow-matching action expert 产生连续動作（System 1 式）；官方描述為「the same model is used for both the high-level decisions and low-level motor control」。
- **结论**：π0 血統是 fast/slow 分工的重要**思想前驅**，但严格意義的 System 0/1/2 三層代表是 Helix 02、GR00T 2 部署堆疊等（下表）。本提案叙述引用 π 系列時，建議用「Hi Robot（明确 S1/S2）/ π0.5（內化階層）」的准确表述，避免被指歸屬錯誤。

**（b）全景表：dual / tri-system 工作**

| 工作 | 時間/来源 | 分層與頻率 | 域 | 備註 |
|---|---|---|---|---|
| **Figure Helix** | 2025.02, figure.ai | S2：7B 開源 VLM @7–9Hz → 单一 continuous latent；S1：80M cross-attention visuomotor transformer @200Hz | 人形上半身（35-DoF） | 端到端訓練（梯度经 latent 通道回传 S2）；~500h 遥操作 + hindsight 語言標註；双嵌入式 GPU 异步推理；合成「task completion」動作作终止判据 |
| **Figure Helix 02** | 2026.01.27, figure.ai | **S0：10M 參數 @1kHz**（平衡/接触/全身協調；1,000+ 小時重定向人類动作、200K+ 并行仿真 + domain randomization、直接 sim-to-real）；**S1：@200Hz「all sensors in, all joints out」**（頭/掌相機、指尖觸覺、全身本體感 → 全身关节目標）；S2：慢速語義推理 → semantic latents | 人形**全身** loco-manipulation（Figure 03） | **目前最接近 JAGUAR 的工業 tri-system**；官方語「pixels to torque」；首次依賴 palm camera + 觸覺的神經策略；閉源 |
| **GR00T N1 → N1.7** | 2025.03–2026, NVIDIA | S2：VLM（N1.6 改 Cosmos-Reason-2B variant、native resolution）；S1：diffusion transformer（N1.6 放大 2x） | 人形/雙臂 | 論文明確「dual-system architecture」表述；N1.6 已於 Unitree G1 / YAM / Agibot Genie-1 验证 loco-manipulation；N1.7 為当前開源版（Apache 2.0 代码、NVIDIA Open Model License 權重） |
| **GR00T 2 部署堆疊** | 2026.11, NVIDIA | 推理模型（Slow，選任務/視覺操縱）→ Lightning/Turbo WAM（Move Fast, 124ms @Jetson AGX Thor）→ SONIC @50Hz（獨立 Jetson Orin NX） | 人形全身 | Jim Fan（CoRL 2026，媒體記錄）："You need to own System 1, untethered and free of the tyranny of conference Wi-Fi"——支持我們開源 S0（GEAR-SONIC）的选擇 |
| **Fast-in-Slow（FiS）** | NeurIPS 2025 | S1 **嵌入** S2 內部（部分參數共享、非獨立模型）；异步频率比 1:n；S1 輸入：低延遲 2D + 机器人狀態 + 3D point cloud；dual-aware co-training | 桌面操作 | 10 任務平均 69%（+8% vs CogACT、+14% vs π0）；chunk=8 時 117.7Hz、chunk=1 時 21.9Hz |
| **Hume** | arXiv:2505.21432 | S2：value-guided thinking（VLA backbone + value-query head，取樣多個候選動作、按 state-action value 揀選）@低頻；S1：reactive visuomotor + cascaded action denoising @异步 | 桌面灵巧操作 | 「先想後動」的 value 導变體；多 benchmark + 真機優於 SOTA |
| **Video2Act** | arXiv:2512.03044 | S2：影片擴散模型（抽取前景邊界 + 幀間運動變化作條件）@低頻；S1：DiT 動作頭@高頻；异步 1:n | 桌面操作 | 6 任務平均 54.6%；+7.7% 模擬 / +21.7% 真機 vs SOTA（RDT、π0） |
| **DualVLN** | ICLR 2026 | S2：7B VLM 全域規劃 @2Hz（image-grounded reasoning 預測 mid-term waypoint goals）；S1：轻量多模态 DiT @30Hz | 導航（VLN，域外） | fast/slow 解耦可遷移出 manipulation 的佐證 |
| **OpenHelix** | arXiv:2505.03912 | 開源 dual-system VLA（MLLM prompt-tuning + 动作解碼） | 桌面操作 | 附系统性實證比較——設計取捨参考 |
| **SuperServo** | arXiv:2612.28275（2026.12） | S2：基礎模型（Skydive）**直接**規劃 timed 3D waypoints、執行中可修正（**無獨立 S1**）；**S0：精確軌跡追蹤 @500Hz** | 雙臂操作 | 論題「How Can Precise System 0 Empower System 2?」：執行越精確→下一觀測越符合計画→S2 可规划更远、决策间隔更長；實測任务时间 −75%（19.85s vs 78.58s）、放置 settling 0.264mm vs 0.516mm、抗 10N 側向扰动、stops/commands 减少。注意：「S2 响应越快→规划更远」是**作者詮釋、非已證普遍定律** |
| **Curr-0**（Current Robotics） | 2026.06（媒體報道） | Tri-System 人形基礎模型：unify locomotion + dexterous manipulation | 人形 | 單一媒體来源，待官方技術報告查證 |
| 中文產業圈「System 0」話語 | Baike 條目 | 人形三層技術架構最底層、类比「小脑」；指「全身運動基礎模型」（real-time whole-body motion control） | 人形產業 | 術語在中文圈已流通；引用時以官方技術文件為準 |

**（c）频率阶梯（与 JAGUAR 对照）**

| 层 | 文獻频率带 | JAGUAR 对应 | 粒度差异说明 |
|---|---|---|---|
| S2（慢） | ~0.5–9 Hz（Helix 7–9Hz；DualVLN 2Hz；推理模型更低） | J2：0.5–2 Hz | 我們多一層「可验证性」：LGF + Verify–Repair |
| S1（中/快） | ~22–200 Hz（FiS 21.9–117.7Hz；Helix S1 200Hz；DualVLN 30Hz） | J1：5–10 Hz **重規劃**，輸出 1.6s token chunks | 粒度不同：JAGUAR J1 規劃 SONIC token（動作意圖）、不直接出关节目標——关节級高频由 J0 承担 |
| S0（快/反射） | 50 Hz–1 kHz（SONIC 50Hz；SuperServo 500Hz；Helix 02 S0 1kHz） | J0：GEAR-SONIC @50Hz 全身追蹤 + G1 内層控制 | Helix 02 S0 直接输出关节級指令（1kHz）；SONIC 输出全身動作、由 G1 控制栈执行——我們在其上加可行性上行通道（N5） |

**（d）對 JAGUAR 的四點含義**

1. **Helix 02 是最接近的工業參照，也是必須正視的竞品**：同為 S0/S1/S2、同做全身 loco-manipulation、同以「人類動作先驗」训 S0。但結構差异明确：(a) 其 S0 **單向**下達（無可行性上行回報）→ N5 雙向接口仍為空白；(b) 其 S1 是**反應式** visuomotor（無後果預測、無能量驗證、無搜尋）→ N2/N3 仍成立；(c) 其 S2 輸出**不可验证**的 semantic latents（無 LGF、無 Verify–Repair、無進度監控）→ N1/N7 仍成立；(d) 閉源、無 LocoMan 同基準可比性。已同步写入 §10 風險表——「三層架構」本身不再是 novelty，**層间流什麼**才是。
2. **SuperServo 為 H3 提供獨立實證**：「精確的 System 0 讓 System 2 規劃得更遠、停頓更少」與我們「身体状態進入規劃迴路」的设计同向——它從執行精度角度支持 H3；我們的 A6（接口开關）與 A11（重規劃率 × horizon）給出 loco-manipulation 版本的量化。引用時保留「作者詮釋」限定。
3. **GR00T N1 血統的准确表述**：N1 論文从 2025.03 就明确「dual-system architecture（System 2 VLM + System 1 diffusion transformer）」，N1.6 已是「Cosmos-Reason-2B + 2x DiT」且宣稱 loco-manipulation 統一策略——引用 NVIDIA 系時用此表述，不要與 GR00T 2 的三層部署堆疊混稱。
4. **π 系列的准确引用方式**：見（a）。fast/slow 分工的思想源流引 Hi Robot/π0.5，三層架构的工業先例引 Helix 02/GR00T 2。

#### 2.7 System 0/1/2 工作優缺點比較與 JAGUAR 頭對頭分析（v0.4 新增）

依提案人要求：逐項比較 §2.6 家族工作的優缺點、與 JAGUAR 頭對頭比較、並明確指出我們改善他們的哪些缺點、我們的 novelty 在哪裡。

**（a）逐工作優缺點比較**

| 工作 | 優勢（我們該學的） | 劣勢 / 限制（證據） | 對 JAGUAR 的含义 |
|---|---|---|---|
| **Figure Helix**（2025.02） | 端到端訓練（梯度经 latent 通道回传 S2）；~500h 資料（<5% 於先前 VLA 資料集）即 zero-shot 泛化到數千物體；异步双 GPU 部署；架构简单（open VLM + 小 transformer） | 仅上半身（locomotion 是另一套 RL 控制器、未统一）；S2→S1 是单一 continuous latent（带宽瓶颈、空間細節丢失）；「task completion」合成動作当终止判据（hacky）；閉源；S1 純反應式 | 异步部署 + 端到端梯度設計可借用；單-latent 接口是我們 N1「空間分解目標接口」的直接对照；终止判据 ideas 由 N7（latent 能量判据）升級承接 |
| **Figure Helix 02**（2026.01） | 全身「pixels to torque」統一系統；S0 以人類動作先驗訓練 @1kHz（非手工 reward）；S1 全傳感器（掌相機+觸覺）；200K+ 并行仿真直接 sim-to-real | **最接近的工業竞品但**：閉源、無公開基準分數（LocoMan 無法同基準跑）；S0 單向（平衡/接触信息不上行）；S1 反應式（無後果預測/驗證/搜尋）；S2 输出不可验证 semantic latent（無目標可達性檢查、無進度判据）；無 TTA/自我改進 | §2.6(d)1 的四點結構差异；A6 ablation 是**全 landscape 唯一能量化「雙向接口」價值**的實驗——Helix 02 閉源做不到這個对比 |
| **GR00T N1→N1.7** | 開源（Apache 2.0 代码 + Open Model License 權重）；論文自述 dual-system；資料金字塔方法論（真機+人類影片+合成）；N1.6 已於 G1/YAM/Agibot Genie-1 驗證 loco-manipulation；生態最大 | S1 是 diffusion transformer = 反應式映射（無世界模型）；S2→S1 單 latent 接口；以 manipulation 為主、locomotion 靠底層 token 層；無目標序列；無 TTA；授權非完全寬容 | N2/N3 給 S1「後果預測」能力；N1 給目標層可验证結構；Stage B 借用其資料金字塔思路（但用人類影片 latent action 預訓練取代合成資料） |
| **GR00T 2 堆疊**（2026.11） | WAM 影片+動作联合預測 = 物理先驗最豐富；X-adaptability（人類影片→機器人）；5-demo→95% 快速適配；真機 RL 自我改進 88–96%；onboard 124ms；生態持續開源（Human-1M-100K、SimFoundry、UMI 硬件設計） | 影片去噪計算昂貴（故只能 2B Turbo onboard）；失敗多在影片生成端（DreamZero 自承）——除錯要看影片；無顯式 subgoal 序列；規劃耦合在單一擴散模型（無 verify-repair）；**權重截至 12-22 未發布、授權未公布**（前例担忧：Flora 非商業授權）；50-task zero-shot 分數是 Sharpa 雙臂協議、與人形 loco-manipulation 不可比 | N2 的 latent 後果預測直接回应「影片生成貴+失敗在生成端」（270 vs 3,604 GFLOPs 级）；Stage E 借用其真機 RL 設定但用能量塑形優勢取代任務獎勵（N6）；K-shot 協議借用其 1/5-demo 先例 |
| **Fast-in-Slow（FiS）**（NeurIPS 2025） | 統一雙系統（S1 嵌入 S2、部分參數共享，S1 可 leveraging VLM 預訓練知識）；异步频率比 1:n + dual-aware co-training；異質模態輸入（S1 加 3D point cloud）；117.7Hz（chunk=8） | 桌面操作域（無 locomotion/平衡）；联合訓練有參數干擾風險；單 latent 條件；無世界模型/目標鏈/TTA | 异步频率設計直接用于 J1/J2 解耦；「S1 用 3D 資訊」結論支持 J1 加深度通道為扩展；其 +14% vs π0 印證频率分离价值 |
| **Hume**（arXiv:2505.21432） | value-guided S2 thinking（value-query head 取樣候選、按 state-action value 揀選）=「先想後動」；cascaded denoising S1 | 桌面灵巧操作；物理域 value 估計品質是瓶颈（value ≠ 動態預測）；低頻候選取樣慢；無 locomotion；無 TTA | 能量函數本質是「物理版 value」——A2 的 best-of-N 驗證與 Hume 式 value 揀選同構，可作实验对比（動態判据 vs value 判据） |
| **Video2Act**（arXiv:2512.03044） | 从 VDM 显式抽取 motion-aware 表徵（前景邊界+幀間運動變化），運動表徵物理一致；异步雙系統降 VDM 成本 | 桌面；影片擴散仍貴；motion 特徵仅作條件、無显式規劃/驗證；無目標鏈；無 TTA | 其「motion-aware 表徵」思路與我們的 CoM/平衡感知預測頭（Ψ 項）同構，可作 A3 对比 |
| **DualVLN**（ICLR 2026） | 雙通道目標（pixel goal + latent goal）指導 S1；可解釋局部導航；長時程規劃稳健 | 導航域（無 manipulation/平衡）；pixel goal 有生成成本與視角一致性問題（正是 §4.8 方案 A 被我們批評的問題） | 其「雙通道目標」是我們 LGF 混合兜底（LGF 為主、像素生成為輔）的直接参考 |
| **OpenHelix**（arXiv:2505.03912） | 開源 dual-system + 系統性實證比較——設計取捨参考库 | 研究/比較導向、非前沿系統；桌面；無世界模型/目標鏈/TTA | 作 related work 的設計取捨参考；其實證方法論可借用為 ablation 組織方式 |
| **SuperServo**（arXiv:2612.28275） | 直接回答「精確 S0 → S2 規劃更遠」命題；500Hz 精確追蹤；任務時間 −75%、抗 10N 扰动；證明「無獨立 S1」可行 | 雙臂操作（非人形全身）；S0 仍單向（追蹤 waypoint、不回报可行性）；「S2 响应快→規劃遠」是作者詮釋、非已證定律；無目標鏈/驗證/TTA | H3 的獨立實證；A6（接口开關）+ A11（重規劃率×horizon）就是其人形 loco-manipulation 版命題；其 500Hz 追蹤精度可作 J0 可行性頭的監督訊號 |
| **Curr-0**（2026.06） | 声称 tri-system unify locomotion + dexterous manipulation | 單一媒體来源、查無技術報告——当作「術語趋势」而非「比較对象」 | 僅術語流通證據；找到官方報告前不引用為對比对象 |

**（b）家族的六個共性弱點**（landscape 整体——我們的改善靶點）

- **W1 單向接口**：S0/低層只向下執行，平衡邊際、工作空間包絡、追蹤誤差不上行（Helix 02 S0、SONIC、SuperServo S0 皆然）。高層「假設身体永遠稳定」而規劃。
- **W2 反應式 S1，或昂貴的像素預測**：多數 S1 是 observation→action 映射（Helix、GR00T、FiS、Video2Act），無法「先看後動」；能預測未來的（GR00T 2、WB-WAM）靠像素影片生成——貴、且失敗发生在生成端。
- **W3 不可验证的目标**：S2 输出單 latent（Helix）、語言（GR00T 2/FiS）、pixel/3D waypoint（DualVLN/SuperServo）——皆無可達性保證、無量化進度判据，失敗時無從歸因。
- **W4 凍結部署**：整個 landscape 無一工作做測試時適應；分佈移動（移動物體、光照、桌高）只能重訓。
- **W5 自我改進靠外部訊號**：GR00T 2 真機 RL 靠任務獎勵；RECAP 靠 value function + 人類糾錯；無模型內生的密集改進訊號。
- **W6 接口带宽瓶颈**：S2→S1 普遍传單一 latent 或一句語言指令，空間細節（哪個区域、手放哪、基座放哪）被压缩成無結構向量。

**（c）與 JAGUAR 頭對頭：他們弱點 → 我們改善 → 验证**

| # | 他们的弱點（证据） | JAGUAR 的改善机制 | Novelty | 验证 |
|---|---|---|---|---|
| 1 | W1 單向接口（Helix 02 S0 / SONIC / SuperServo S0） | 可行性估計頭 ~10Hz 上行 margin/包絡/追蹤誤差，進能量函數與目標驗證（§4.7、§5.8） | **N5** | A6（接口开關；平衡違規 −30% 假設） |
| 2 | W2 反應式 S1 / 像素預測貴（Helix S1、GR00T S1、FiS；GR00T 2 影片端） | latent 後果 predictor + 空間分解能量驗證 + **自適應雙速規劃器**（預設直接推論＋單一 latent 速查、訊號 gate 升速候選搜尋＋CEM；§4.4、§5.4）；無像素生成、快路徑 ~40–60ms/升速路徑 <100ms | **N2** | A2（延遲×成功率×難度分桶四臂帕累托）、A1 |
| 3 | W2′ 長時程預測漂移（GR00T 2 / WB-WAM 自承） | ensemble 方差進能量（風險感知）+ subgoal 重錨定（§5.9 P1） | **N3** | A3（方差–失敗率相关性） |
| 4 | W3 不可验证目標（全 landscape：單 latent/語言/pixel waypoint） | LGF 在 patch 空間合成空間分解 latent 目標鏈（可達 by construction、視角一致）+ Verify–Repair 迴路 + latent 能量進度判据（§4.8、§5.7） | **N1+N7** | A5（oracle 上界对比）、A12 |
| 5 | W4 凍結部署（全 landscape 無 TTA） | 門控 TTA：能量改善門控 + 轉移回放（§4.5、§5.5） | **N4** | A4（含無門控負对照） |
| 6 | W5 自我改進靠任務獎勵/critic（GR00T 2、RECAP） | 能量下降率 = 模型內生密集優勢、免 critic 的優勢條件蒸餾（§4.6、§5.6） | **N6** | Stage E 真機前后对比 |
| 7 | W6 接口带宽瓶颈（Helix 單 latent、GR00T N1 latent） | J2→J1 接口 = 区域權重 patch 目標 + sub-task 文字 + 可行性包絡（結構化、可验证、空間定位） | **N1 配套** | A1（区域分解 vs 全局 L1） |
| 8 | 閉源/不可比（Helix 02；GR00T 2 權重未发布） | 開源權重 + LocoMan 同基準同協議（720 trials）+ data manifest | 評測贡献（§12.4） | §8 全節 |
| 9 | 人類影片先驗未對齐全身 token（Ψ0 在 LocoMan 崩盤：Postural 11.00 / Bimanual 8.70） | 密集 JEPA 空間 latent action 預訓練 + 對齐 SONIC 全身 token 接口（§7 Stage B） | **N8** | A8 |

**（d）我們的 novelty 在哪裡（定位聲明，供論文使用）**

1. **三層架構本身已不是 novelty**：Helix 02（2026.01）、GR00T 2 堆疊（2026.11）、Curr-0（声称）都有 S0/S1/S2；學界 FiS/Hume/Video2Act 已把 fast/slow 分工系統化。論文若以「我們也有三層」為卖點，必被审稿人质疑新穎性。
2. **JAGUAR 的 novelty 在「層间流什麼」與決策結構**——一句話：**別人讓「三層」更快更稳，我們讓「層间流動的東西」可預測（N2/N3）、可验证（N1/N7）、可反饋（N5）、可適應（N4/N6）。**
3. 三个無法被抄襲的对比武器：(i) **A6 是全 landscape 唯一能量化「雙向接口」價值**的實驗——Helix 02/SuperServo 閉源或單向，做不到這個对比；(ii) **LocoMan 同基準 720 trials**——Helix 02 無公開分數、GR00T 2 權重未发布；(iii) **除錯协议（§8.8）**——影片路线除錯要看生成影片，我们的能量/区域/方差記錄是結構化的，可量化「除錯所需时间」。
4. **誠實邊界**：若审稿人主张「Helix 02 已做全身 + S0 基礎模型 + 全傳感器」，我们的回应是 §2.6(d) 結構对比 + 本節（c）表逐條对应 + ablation 數據；同時我們主动借用其強組件（端到端訓練、异步部署、人類動作先驗训 S0 的方法論），使 JAGUAR 是 Helix 02 的「超集改善」而非「平行替代品」。

**（e）我們主动從他們借用什麼**（建設性借用清单）

- **Helix**：端到端訓練（梯度经 latent 通道回传 S2）；异步雙程序部署；「self-termination」概念 → 由 N7 以 latent 能量判据承接（取代像素判別）
- **FiS**：异步频率比 1:n 與 dual-aware co-training → J1/J2 频率解耦直接用；S1 的 3D 模態輸入 → J1 深度通道扩展候选
- **Hume**：value-guided 候選揀選 → 能量函數 = 物理版 value；A2 的 best-of-N 可與 Hume 式 value 揀選做對照实验
- **GR00T 2**：真機 RL 自我改進設定 → Stage E；1/5-demo few-shot 協議 → §8.3 K-shot；人類影片+UMI+遥操作混合資料設計 → Stage B/C
- **SuperServo**：精確 S0 命題 → H3 獨立實證；500Hz 追蹤精度 → J0 可行性頭監督訊號
- **WB-WAM / MotionWAM**：全身動作監督 / embodiment tags → Stage C 資料與動作空間設計
- **DualVLN**：pixel + latent 雙通道目標 → LGF 混合兜底（方案 A）設計参考
- **OpenHelix**：實證比較方法論 → ablation 組織方式

---

### 3. 總體架構

```
                        語言指令："把桌子收拾乾淨"
                              │
          ┌───────────────────▼───────────────────┐
          │  J2 / System 2（皮質層，0.5–2 Hz）      │
          │  VLM 拆解 → sub-task 序列 s₁…sₙ        │
          │  Latent Goal Flow → latent goals       │
          │     g₁…gₙ（JEPA patch-space 分佈）     │
          │  Generate–Verify–Repair 迴路           │
          │  Latent 進度監控（無像素）              │
          └───────────────────┬───────────────────┘
     sub-task 文字 emb + goal gᵢ + 可行性包絡(envelope)
                              │
          ┌───────────────────▼───────────────────┐
          │  J1 / System 1（小腦層，5–10 Hz 重規劃） │
          │  凍結 V-JEPA 2.1 encoder ← 三視角 RGB   │
          │  + 本體感受編碼器（关节/CoM/姿態）       │
          │  動作條件 latent predictor（M-heads）   │
          │  → 空間分解、風險感知能量函數            │
          │  混合規劃器：flow 提案 + 暖啟動 CEM     │
          │     + best-of-N 驗證                    │
          │  門控 TTA（LoRA）+ 優勢條件蒸餾          │
          └───────────────────┬───────────────────┘
   全身動作 token（78-dim，1.6s chunk）      ▲ margin/包絡/追踪誤差
          ┌───────────────────▼───────────────┐  │
          │  J0 / System 0（脊髓層，50 Hz+）    │──┘
          │  GEAR-SONIC tracker（開源權重）      │
          │  雙向可行性接口【novelty】           │
          │  安全反射 + 临界阻尼彈簧過濾         │
          └───────────────────┬───────────────┘
                              │ 关节目標
                    G1 硬件（LocoMan 对齐配置）
```

三速分工（借 Helix/GR00T 2 的頻率結構，【巧思】在於每層「知道自己是什麼」）：

| 層 | 頻率 | 算力位置 | 輸出 | 失敗模式與兜底 |
|---|---|---|---|---|
| J2 | 0.5–2 Hz | 工作站 GPU 或 onboard（GR00T 2 的 agentic control 證明 onboard 推理模型可行） | sub-task 文字 + latent goal 序列 + 修復請求 | VLM 幻覺 → Verify–Repair 迴路擋下 |
| J1 | 5–10 Hz 重規劃 | 工作站 RTX 5090 級（目標 onboard Jetson Thor，延遲預算見 §4.9） | 78-dim 全身 token chunk | **自適應雙速（v0.14）**：快路徑速查通過→直接執行（~40–60ms）；風險/能量/包絡/contact-rich 訊號觸發→升速候選搜尋＋CEM（<100ms）；連續失敗→向 J2 要求換 goal |
| J0 | 50–200 Hz | onboard（SONIC 已驗證 C++ inference；GR00T 2 的實際部署是 Thor 跑中高層、Orin NX 跑 SONIC） | 关节目標 + 上行可行性報告 | 追蹤誤差超預算 → 安全反射（<50ms 切換穩定化策略）+ e-stop |

---

### 4. 模組詳細設計

#### 4.1 表徵層（三個系統共用）

- **視覺編碼器**：凍結 **V-JEPA 2.1**（MIT 授權；2026-03-16 發布；ViT-B/L/G/G、384 解析度、密集時序一致特徵——Dense Predictive Loss + Deep Self-Supervision 訓練）。輸入三視角（頭部 + 雙腕，対齐 GR00T 2 的輸入配置），對應 V-JEPA 2-AC「單目、無標定、相機敏感」的弱點做雙重緩解：多視角 + 訓練時隨機視角增廣。注意：LocoMan 協議的標準觀測是**左頭相機單視角 672×376 @50Hz**——為保持同基準可比，主結果用單視角訓練，多視角列為 ablation A7（見 §8.7）。
- **備援編碼器**：DINOv3（JEPA-WM 研究發現真實感場景下 DINOv3 優於影片編碼器；若 V-JEPA 2.1 權重在我們場景域上表現不佳，可低成本切換——接口不變）。
- **本體感受編碼器**：淺層 MLP，輸入关节位置/速度、基座姿態、CoM 估計（SONIC tracker 內部狀態）。JEPA-WM 研究：本體感受輸入對規劃有幫助。
- **動作編碼器**：SONIC 的 64-dim universal motion token 為離散化單位（LocoMan 協議：64-dim token + 二元手命令；我們的完整接口為 78-dim = 64 + 14-dim 手指关节，在 LocoMan 上手命令簡化為閉環連桿）；chunk 級動作 = 一串 token（1.6s chunk @ ~10 token/s，対齐 GR00T 2 Lightning 的規劃粒度）。另設「latent action token」通道承接 Stage B 的無標註影片學習。
- 【巧思】**密集特徵是全程硬幣的兩面**：V-JEPA 2.1 的賣點就是 temporally consistent dense features——這讓「patch 級目標能量」（§5.3）與「区域分解驗證」（§5.7）成为可能，这是 V-JEPA 2（全局池化特徵）做不到的。我們是 JEPA-WAM「空間結構化 joint current-future target」思路在**人形全身 + 規劃**場景的延伸。

#### 4.2 J1-A：動作條件式 latent 動態預測器（數學见 §5.2）

- **架構**：共享骨幹（ViT-L 級；JEPA-WM 研究：模擬中規模不增益、RoboJEPA 关注規模化原則、真機任務有增益 → 取中號）+ **M=4 個預測頭 ensemble**（共享骨幹、獨立頭，成本近似單頭）。動作條件用 **AdaLN**（JEPA-WM 研究：AdaLN 平均最佳）；位置編碼 RoPE；context 窗 W=3（研究：過長反而差）。
- **輸出**：未來 K 步的 **patch 級 latent**（密集，非全局池化）+ 短時本體感受未來（CoM 軌跡、基座速度）——後者是「平衡感知預測」，讓規劃器能預見「這個抓取動作會讓機器人站不穩」。
- **損失**：multi-step rollout loss（研究結論：優於單步），2 步滾動起；目標端 stop-gradient；isotropic Gaussian 約束借 LeWAM（防 latent 塌縮、保持能量可算）。
- **風險感知【Novelty N3】**：ensemble M 頭的預測方差作为不確定性訊號，直接進能量函數（§5.3）。V-JEPA 2-AC 自承長時程誤差累積是限制，但沒有處理機制；我們把「不確定性」变成規劃的一等公民。
- **訓練資料**：见 §7 Stage B/C（含 LocoMan 数据集——动作空间同構，可直接用）。凍結 encoder 只训 predictor/編解碼器，計算可控。
- 劣勢自白：凍結 encoder 對機器人近景/特寫域可能存在域差 → 緩解：(i) 輕量 adapter（LoRA 級，Stage C 一併训）；(ii) DINOv3 備援；(iii) LeWAM 已證明凍結 V-JEPA 2.1 與從頭訓 encoder 真機效果相當，域差風險可控。

#### 4.3 J1-B：空間分解的風險感知能量函數（數學见 §5.3）【Novelty N2】

目標 g 不是单一向量，而是**帶權重的 patch 分佈**（由 J2 的 grounding head 把 sub-task 名詞錨定到 patch 区域，例如「cup」→ 桌面区域、「shelf」→ 空間位置）。能量四項：区域目標匹配 + ensemble 方差（風險）+ 可行性（J0 報告）+ 平衡（CoM 頭）。V-JEPA 2-AC 的全局 L1 能量是我們的特例（λ=μ=ν=0、單区域、池化特徵時退化回去，§5.3 Proposition 0）。

#### 4.4 J1-C：自適應雙速規劃器（v0.14 修訂；數學见 §5.4）【Novelty N2/G2】

**提案人提問（v0.14）：「我們一定要候選動作嗎？GR00T N1.7 的 System 1 應該沒有候選動作，而是 inference 未來的 action trajectories。」**——查證屬實：GR00T N1（N1.7 沿用同機制）的 S1＝DiT 變體＋flow matching，從雜訊 **K=4 步前向 Euler 積分直接推論出 H=16 動作 chunk**（63.9ms/chunk@L40、支撐 120Hz 閉環），cross-attention 讀 System 2 的 token——**無候選池、無外部驗證、無搜尋**。v0.13 的 always-on generate-and-test（每週期 32 候選＋top-4＋CEM）確實與工業標準模式不同，且提案人的疑問點出兩個真實問題：(a) 每個週期 rollout 32 個候選，對簡單階段是算力浪費；(b)「System 1 每週期做昂貴搜尋」與双过程理論的定位矛盾（Kahneman/Hi Robot 明引：System 1 預設應快而儉，困難訊號出現時才換 System 2 介入）。因此改为**自適應雙速**：

**快路徑（預設，预计 70–90% 週期【估計，A2 实測】）**：
1. flow 頭**直接推論**（GR00T N1.7 式：從雜訊 K=4 Euler 步 → 一個動作 chunk，~5–10ms）；
2. **單一 latent 後果速查**：predictor 滾動這一個 chunk H 步＋能量檢查（~3–5ms）——這就是提案人最初要求的「透過 latents 看動作對未來的後果」，純 latent 無像素；
3. 通過（能量收斂＋風險低＋包絡 OK）→ 直接執行。**合計延遲 ~40–60ms（含編碼），貼近 GR00T N1.7 的 63.9ms 量級**。

**升速路徑（訊號觸發，预计 10–30% 週期【估計，A2 实測】）＝v0.13 的四步**，算力花刀口上：
1. **攤銷提案**：flow 頭一次前向採樣 K=32 個候選 chunk（~5–10ms）；
2. **向量化驗證**：predictor 對 32 個候選批量滾動 H 步（H≈8–16，对应 1.6s 內），算能量，取 top-4（~20–30ms）。這一步就是「看動作對未來的後果」——純 latent、無像素、可視化；
3. **暖啟動 CEM 精修**：對 top-4 各跑少量 CEM-L2 迭代（~15–25ms；研究：CEM-L2 最穩、梯度法在 contact-rich 失效；暖啟動把所需樣本數從 800 級降到 ~100 級）；
4. **執行與記錄**：執行最佳 chunk 的前半（receding horizon），转移寫入 TTA 回放緩衝（§4.5）與蒸餾緩衝（§7 Stage E）。

**升速觸發訊號**（皆為設計中既有的訊號、不需新传感器）：
1. 快路徑速查失敗（能量不收斂或過高）；
2. predictor ensemble 變異過高（N3 風險訊號——不確定這個動作後果）；
3. J0 包絡/邊際違例（平衡邊際趨限，§4.7 上行通道）；
4. contact-rich 階段（VLM sub-task 類型＝抓取/放置，或 force/torque 特徵）。
升速後連續失敗 → 向 J2 要求換 goal（或 Verify–Repair 修復 gᵢ，§4.8）。

**為什麼不全面改成 GR00T N1.7 式（永遠直接推論）？** 攤銷策略沒有模型接地——failure tails（看起來合理但實際失敗的動作）是 documented 問題，contact-rich 的人形 loco-manipulation 正是 failure tails 集中處。快路徑保留「單一 latent 速查」作为最小接地，風險訊號出現時升速到完整搜尋。**為什麼不保留 v0.13 的 always-on generate-and-test？** 它每個週期都花完整預算，且與双过程理論「System 1 快而儉」的定位矛盾。自適應版把預設延遲压到直接推論量級、把算力集中到困難時刻。這也是一個更乾淨的 novelty 故事：**signal-gated 自適應算力分配**——GR00T N1.7 永遠直接推論（無接地）、V-JEPA 2-AC 永遠昂貴取樣（16s/動作）、Hume 永遠 value 揀選，我們用風險/能量訊號 gate。

**LGF ≠ J1 flow 策略頭（v0.13 澄清，答提案人「LGF 怎麼跟 System 1 好像一樣？System 1 不是 flow action expert 嗎？」）**：

兩者都用 **conditional flow matching**——這正是混淆源。但 flow matching 是「生成工具」（從學到的條件分佈中採樣的方法），不是「層級標籤」。兩個模块在不同層、建模不同分佈、消費者不同：

| | LGF（System 2/J2） | Flow 策略頭（System 1/J1，§4.4 step 1） |
|---|---|---|
| 層級與頻率 | J2：0.5–2 Hz，**每個 sub-task 叫一次** | J1：5–10 Hz，**每個重規劃週期叫一次** |
| 條件 | (當前 latent z_t, sub-task 文字 emb, J0 包絡) | (當前 latent, **goal g**, sub-task 文字 emb) |
| 輸出 | **goal latent 分佈 g**（patch 級＋区域權重）＝「要達成什麼」 | **78-dim 動作 chunk**（SONIC token 序列）＝「現在做什麼」 |
| 建模的分佈 | p(未來目標狀態 \| 狀態, 語義 sub-task) | p(動作序列 \| 狀態, goal) |
| 消費者 | J1：能量目標＋flow 頭條件 | predictor 驗證 → CEM 精修 → J0 執行 |
| 訓練 | RAG 五項（§7.2） | Stage C flow 損失＋Stage E 蒸餾 |

**System 1 是「flow matching action expert」嗎？——不全是。** 那是 GR00T N2/π0 式的觀點（System 1＝fast action expert）。我們的 J1 是**四步混合規劃器**（§4.4）：①flow 頭提案 32 個候選 chunk → ②**predictor 在 latent 空間滾動 32 個候選的後果＋能量計分、取 top-4——這才是提案人最初要求的「透過 latents 看動作對未來的後果」、純 latent 無像素** → ③暖啟動 CEM 精修 → ④執行與記錄。flow 頭只是 step 1 的提案机制；System 1 的靈魂是 step 2 的 latent 後果驗證——這也是與 GR00T N2（WAM 推論影片）的本質区别。

**v0.14 修訂**（提案人追問「我們一定要候選動作嗎？GR00T N1.7 看起來直接推論 trajectories」）：查證屬實——GR00T N1（N1.7 沿用）S1＝DiT＋flow matching、K=4 Euler 步直接推論 H=16 chunk（63.9ms/chunk@L40）、無候選池無驗證無搜尋。§4.4 因此改為**自適應雙速**：預設快路徑＝flow 頭直接推論＋單一 latent 後果速查（貼近 GR00T N1.7 模式、~40–60ms）；候選搜尋＋CEM 变成**升速路徑**（風險/能量/包絡/contact-rich 訊號觸發）。「透過 latents 看後果」Requirement 在兩條路徑都保留（快路徑＝1 次 rollout 速查）。

**完整數據流鏈（誰產什麼、誰消費什麼）**：

```
任務指令 → J2 VLM 拆解 → sub-task 文字 sᵢ
sᵢ → LGF（J2）→ goal latent gᵢ（「要達成什麼」）
gᵢ + z_t → J1 flow 頭 → 32 個候选動作 chunk（「現在做什麼」）
候选 → J1 predictor latent rollout＋能量 → top-4 → CEM 精修 → 最佳 chunk
chunk → J0 SONIC（50Hz）→ 关节；J0 上行通道（邊際/包絡）→ J1/J2
能量收斂失敗 → 向 J2 要求換 goal（或 Verify–Repair 修復 gᵢ）
```

**一句話版**：**LGF 在表徵空間畫「目標」（System 2、每 sub-task 一次）；J1 flow 頭畫「動作」（System 1、每重規劃週期）；兩者用「goal g」 bridging——flow 頭的提案還要過 predictor 後果驗證＋能量＋CEM 才成為被執行的動作。**

【巧思】三個組件互为兜底：策略頭提供分佈先驗（解決 CEM 慢）、predictor 提供接地驗證（解決攤銷策略無模型接地）、CEM 提供 contact-rich moment 的局部精修（解決梯度法 local minima 與策略頭尾部失敗）。**v0.14：三元組件由 signal-gated 自適應算力分配組織**——預設快路徑只用「策略頭＋單一速查」，升速路徑才動用完整「搜尋＋精修」。**這個组合在現存文獻仍無对应物**：GR00T N1.7 永遠直接推論（無接地）、V-JEPA 2-AC 永遠昂貴取樣（16s/動作）、Hume 永遠 value 揀選——我們用風險訊號 gate、算力只在刀口上花。A2 四臂用「延遲×成功率×難度分桶帕累托曲線」直接验证。

#### 4.5 J1-D：門控測試時自適應（gated TTA，數學见 §5.5）【Novelty N4/G4】

- **機制**（AdaJEPA 升级版）：執行 chunk 後，觀察到的下一狀態轉移作為自監督樣本，對 **LoRA 適配器**（掛在 predictor 與本體/動作編碼器上；骨幹與視覺 encoder 凍結）做 1 步梯度更新——AdaJEPA 已驗證「1 步梯度/重規劃」有效。
- **門控【novelty，AdaJEPA 没有】**：更新接受前，在近期轉移滑動窗上計算 held-out 能量；只有「新能量 < 舊能量 − ε」才提交更新，否則回滾。防止持續適應在噪聲數據上漂移（AdaJEPA 未讨论此失敗模式）。ablation A4 含「無門控 TTA」负面对照。
- **回放緩衝【novelty】**：跨 episode 保留轉移樣本池，TTA 時混合當前 episode 與回放樣本，抑制災難性遺忘（人形任務場景切換頻繁——同一個模型要應付「收拾桌子」與「開冰箱」兩種動態）。
- 验证場景（ablation A4）：移動物體、光照變化、桌面高度改變（SONIC 协议：24–30 英寸隨機）——這些是 V-JEPA 2-AC「zero-shot 但凍結」的已知軟肋，也是 LocoMan「unseen-task generalization」评测軸的實體版。

#### 4.6 J1-E：自我改進迴路（能量作為優勢訊號，數學见 §5.6）【Novelty N6】

- 借 RECAP（π*0.6, arXiv:2511.14759）的「優勢條件化」框架：把線上 RL 轉為條件監督學習，避免傳統 RL 的不穩定。
- 【novelty 差異點】RECAP/GR00T 2 的優勢来自**任務獎勵/人類糾錯**（RECAP 需訓練 value function 解 credit assignment）；我們的優勢 = **JEPA 能量下降率**（世界模型內生密集訊號，免 critic）+ 稀疏任務成功 + 可選人類糾錯的混合。含義：機器人在没有任務標註的自主練習中，也能靠「預測後果與目標的距離縮小」获得密集改進訊號——這是 WAM/JEPA 路線與 RL post-training 路線的融合點，現存工作都没做 energy-shaped advantage。

#### 4.7 J0 / System 0：SONIC + 雙向可行性接口（數學见 §5.8）【Novelty N5/G5】

- **執行器**：GEAR-SONIC 開源權重（NVlabs/GR00T-WholeBodyControl repo，2026-02-19 release：pretrained checkpoints、C++ inference、VR 遥操作、文件；HuggingFace nvidia/GEAR-SONIC）。42M 參數 motion tracker，700 小時動捕/100M+ 幀訓練，OOD 成功率 99.6%、真機 99.2%。接收 J1 的 token，50Hz 輸出关节目標。**LocoMan 基準即以 SONIC（1.1 版）为低層控制器**——我们的 J0 與基准協議天然一致。
- **雙向接口【核心 novelty】**：SONIC 原生接口是單向的（收 token、出关节）。我們在其上掛一個轻量「可行性估計頭」（訓練時用 tracker 內部狀態 supervise，不改動 tracker 本體）：
  - **平衡邊際**：CoM 與支持多邊形邊界的標準化距離；
  - **工作空間包絡**：當前姿態下手臂可達範圍（蹲/跪/爬行時不同——SONIC 支援骨盆高度 0.3–0.8m 與肘膝移動；LocoMan 的姿勢適應类 25 個任務正是蹲/跪/低处操作）；
  - **追蹤誤差預算**：token 命令与实际執行的偏差（SONIC 用临界阻尼彈簧過濾不現實命令，我們把「過濾掉了什麼」也回報）。
  上行通道以 ~10Hz 進 J1 預測器作為上下文 token、進能量函數的可行性項、並摘要後進 J2 的驗證器。
- **安全反射**：邊際越限 → <50ms 內切換預訓練穩定化策略（蹲低/原地站立），同時通知 J1 降速、J2 標記 goal 不可達。物理層保留 SONIC 原有的临界阻尼彈簧與 e-stop。
- 【巧思】這是把「manipulation-aware locomotion」從**資料問題**（WholeBodyVLA 的解：堆 manipulation-aware 影片）变成**結構問題**（規劃层显式消費身体状態）。兩條路互补：我們的 Stage B 照樣用無標註影片學 latent actions，但接口層多了這個反饋迴路。

#### 4.8 J2 / System 2：任務拆解 + Latent Goal Flow（數學见 §5.7）【Novelty N1/G1】

**輸入**：語言指令 + 當前三視角觀測（基准協議下為左頭相機）+ J0 包絡摘要。**骨幹**：開源 VLM（Qwen2.5-VL 7B 級）。

**輸出三件套**：sub-task 序列 s₁…sₙ（文字）、每個 sub-task 的 latent goal gᵢ、以及 grounding（名詞→patch 区域）。

**System 2 的組成與 latent code 產生機制（v0.12 澄清，答提案人「System 2 是 LLM 嗎？latent code 怎麼產生？」）**：

System 2 **不是單一 LLM**，而是三組件＋一個介面：

| 組件 | 模型 | 訓練方式 | 職責 |
|---|---|---|---|
| 分解器 | 開源 VLM（Qwen2.5-VL 7B 級，語言＋視覺） | LGD 三階段（§7.1） | 任務拆解 → sub-task 文字序列＋grounding（名詞→patch 区域） |
| 目標合成器 | **LGF**（flow-matching 模型，凍結 JEPA 空間上的小頭） | RAG 五項（§7.2） | (z_t, sub-task 文字, 包絡) → patch 級 latent goal 分佈 |
| 可行性摘要 | J0 上行通道（可行性估計頭） | §4.7 | 包絡/邊際摘要，進 LGF 條件與 J2 驗證器 |

**兩者的介面是 sub-task 文字——LLM 不碰 latent code。** 完整產生流程（五步）：

1. VLM 收 (ℓ, 觀測, 包絡摘要) → 輸出 s₁…sₙ（文字）＋grounding；
2. sᵢ 過 text encoder → emb(sᵢ)，與當前 latent z_t、J0 包絡 env_t 合成條件 c；
3. LGF 從 g⁰ ~ N(0, I)（或 achieved-state 先驗）出發，把學到的速度場 v_ω(g^s, s | c) 從 s=0 積分到 s=1（§5.7 formal 式）→ 得到目標 latent；
4. 輸出**不是單一 code，而是 patch 級分佈＋区域權重**——取樣 J 個候選 {g^(j)} 交給 Verify–Repair 篩選/修復；
5. 訓練目標與判別結構來自 Stage S reference bank（RAG-1/2）、動態耦合靠 RAG-3、真实性靠 RAG-5 discriminator。

**為什麼不讓 LLM 直接輸出 latent code？** 三個替代方案（誠實對比）：

| 替代方案 | 做法 | 不採用的理由 |
|---|---|---|
| LLM hidden states → 投影頭 → latent | VLM 掛線性頭回归 JEPA latent | VLM hidden states 為語言訓練、非視覺表徵空間的几何；投影頭是新學習映射、自帶誤差；點估計丢分佈語義（多 episode 變體被 collapse） |
| LLM 生成目標影像 → 編碼 | text-to-image → V-JEPA 編碼 | 秒級成本、視角不一致、可達性無保證——已降级為 novel 場景兜底（上表方案 A） |
| 記憶檢索 | 不生成 | 兜底 1（方案 B） |

**我們的选择**：文字当 LLM↔LGF 的介面——可解釋、LGD 可直接訓練（LLM 擅長的就是語言推理），連續分佈生成交給懂 JEPA manifold 几何的 LGF（毫秒級、視角一致、分佈式）。

**一句話版**：**System 2 ＝ LLM-based VLM（用文字思考、LGD 訓）＋ LGF（在表徵空間畫目標、RAG 訓）；兩者用「sub-task 文字」 bridging，LLM 從不輸出 latent code。**

**Latent Goal Flow（LGF）——目標合成器**【核心 novelty，提案人邀请的「更好的方法」】：

| 方案 | 做法 | 優 | 劣 |
|---|---|---|---|
| A. 像素生成再編碼（π0.7 式） | text-to-image 生成 subgoal 影像 → V-JEPA encoder 編碼成 latent | leveraging world knowledge、直觀 | 生成成本（秒級）；視角與機器人相機不一致→編碼域差（V-JEPA 2-AC 對相機敏感）；幻動物體/幾何→不可達目標；像素偽影進 encoder |
| B. 記憶檢索 | 從 achieved-state 庫檢索相似歷史目標 latent | 保證可達、便宜 | 只覆蓋見過的情境；新物體/新環境失效 |
| **C. LGF（我們）** | **flow matching 模型直接在 JEPA patch latent 空間生成未來目標分佈**：條件 =（當前 latent z, sub-task 文字 emb, J0 包絡），輸出 = gᵢ 的分佈（patch 級目標 + 区域權重） | 無像素生成、毫秒級；**可達性 by construction**（訓練目標全部來自實際達成過的狀態轉移）；視角天然一致（同一 encoder 空間）；分佈式輸出讓驗證器可取樣多個候選 | 需要 achieved-state 转移資料（Stage D 解决；LocoMan 的 14,510 條遥操作軌跡即天然 achieved-state 來源）；新模式塌縮風險（多樣性正則+驗證器取樣緩解）；novel 場景外推弱 |

**Latent 來源鏈（v0.7 補：预答审稿人「J2 目標 latent 從哪來、是否真實影像？」）**

| Latent | 來源 | 真實影像？ |
|---|---|---|
| **當前 latent z**（LGF 條件／J1 預測起點） | 機器人真實相機畫面（LocoMan 協議：左頭相機；設計支援頭＋雙腕三視角）→ 凍結 V-JEPA 2.1 編碼 | **是**——純編碼、無生成 |
| **LGF 訓練目標** | **sub-task 边界 reference latents z*_i（Stage S 切分，v0.10）**：LocoMan 14,510 條真機遥操作軌跡（＋人類 egocentric 影片 pseudo-labels）的 sub-task 边界状态经冻结 encoder 编码——即「正確 reference latent goal」（提案人前处理想法，§7.2 RAG） | **是**——目標分佈從「實際達成過的狀態」學得、且有明確 reference 錨點 |
| **推斷期目標 gᵢ** | LGF flow matching 在 latent 空間直接採樣（g⁰ ~ 雜訊/achieved-state 先驗，速度場積分），條件 =（z, sub-task 文字, 包絡）；**無像素生成、無影像編碼**；輸出為 patch 級分佈＋区域權重（非單一 code） | **否**——但三重錨定：訓練分佈来自真實達成狀態＋Verify–Repair 迴路（J1 predictor 用真實轉移訓練）＋真機严格二值成功率為最终裁決（§8.12） |
| 兜底 1：檢索 | episodic memory latent 最近邻＝歷史真實達成狀態 latent | **是** |
| 兜底 2：像素生成（僅 novel 場景、LGF 外推失效） | text-to-image 生成 subgoal 影像 → V-JEPA 編碼 → latent，**必過驗證迴路** | 合成影像——唯一使用「影像」的路徑，定位為降級选项 |

一句話版：**輸入端是真實影像編碼；輸出端目標是 latent 空間合成（不是影像），但訓練分佈来自真實達成狀態、并经驗證迴路與真機成功率雙重錨定；唯一「影像」路徑是 novel 場景兜底且必過驗證。** 為何不以「生成影像→編碼」為主路：視角不一致（生成影像視角≠機器人相機→編碼器域差，V-JEPA 2-AC 相機敏感性實測）＋生成成本（秒級）＋幻覺 unreachable 目標——見上方对比表。目標 latent 有效性的系統性驗證協議（manifold 隸属/demo 匹配/goal-following success/能量-現實校準/负对照）見 **§8.13 SVP（v0.8 新增）**。

- **混合兜底**：LGF 不確定度高（分佈方差大/驗證能量持續高）且場景 novel 時，降級到方案 A（像素生成）但**必須過驗證迴路**；或降級到方案 B 檢索最相近 goal。三級降級寫進 J2 的狀態機。ablation A5 以「oracle goal（人工給定）」為上界、以「像素生成再編碼」為對照。
- **Generate–Verify–Repair 迴路**【novelty】：候選 gᵢ 交給 J1 predictor 在提議的子策略下滾動，能量超閾 → 「修復」：把失敗訊號（哪個区域距離不縮小、哪步預測發散）作为额外條件回灌 LGF 重生成；連續 R 次修復失敗 → 報告人類或改用檢索 goal。這是**世界模型與目標生成器的閉環**，V-JEPA 2-AC（人工給 goal）、π0.7（生成即用）、WB-WAM（無目標）都没有。
- **Latent 進度監控**【novelty N7】：sub-task 切換不靠像素判別，靠「當前 latent 與 gᵢ 的区域能量是否低於閾值」——毫秒級、無視覺模型開銷。語义-free 的進度追踪，避免 VLM 週期性「看圖問進度」的成本。
- **Episodic memory**：達成過的 (z, a, g) 三元組入庫，供檢索兜底与 Stage E 蒸餾采樣。

#### 4.9 频率、延遲與算力預算（onboard 可行性；复杂度分析见 §5.9）

| 計算項 | 目標延遲 | 依據 |
|---|---|---|
| V-JEPA 2.1 編碼（3 視角，1 次/重規劃） | ~30–50ms（RTX 5090 級）/ Jetson Thor 上實測待定 | V-JEPA 2.1 ViT-L 300M @384；GR00T 2 Turbo 整體 onboard 124ms 可参照 |
| Predictor 滾動驗證（升速路徑：32 候選 × 8 步批量 ~20–30ms；**快路徑：1 候選 × 8 步 ~3–5ms**） | ~3–30ms（視路徑） | 小型 transformer、無擴散去噪迭代（対比：GR00T 2 每個 chunk 要去噪影片+動作） |
| Flow 頭（快路徑：K=4 Euler 步直接推論 1 chunk；升速路徑：K=32 採樣） | ~5–10ms | LeWAM 級 flow 頭；GR00T N1.7 实测 63.9ms/chunk@L40（含 DiT 前向） |
| 暖啟動 CEM（**僅升速路徑**：top-4 × ~100 樣本 × 3 迭代） | ~15–25ms（僅升速路徑） | 樣本數比 V-JEPA 2-AC（800）降一個量級 |
| **J1 重規劃合計** | **快路徑 ~40–60ms / 升速路徑 <100ms（目標）→ 10–20Hz 可行** | 対標 GR00T 2 Turbo onboard 124ms；快路徑貼近 GR00T N1.7 的 63.9ms 量級 |
| J2（VLM + LGF） | 0.5–2Hz，可非同步 | GR00T 2 agentic control 已證 onboard 推理模型可行 |
| J0 | 50Hz+，SONIC 已驗證 | GEAR-SONIC C++ inference 開源；GR00T 2 實際部署：Turbo 在 Jetson AGX Thor 124ms/預測、SONIC 在獨立 Jetson Orin NX 50Hz |

關鍵論點：**我們比 GR00T 2/WB-WAM 省掉影片去噪這個最貴的組件**（LeWAM 的 GFLOPs 対比：270 vs 3,604 是 JEPA vs 大 VLA 的差距；影片擴散更贵），把省下的算力換成「驗證 + 精修 + TTA」——用同样的 onboard 預算买到更强的閉環品質。這是 H1 假設的經濟學基礎，ablation A11 給出延遲–成功率帕累托實測。**v0.14 补充**：自適應雙速進一步压低**平均**延遲——預設快路徑（~40–60ms、预计 70–90% 週期）買接近实时的閉環，升速路徑（<100ms、预计 10–30% 週期）买robustness；期望算力低于 v0.13 的 always-on generate-and-test（§5.4 期望复杂度 ~1/5；A2 实測升速頻率 p 與帕累托）。

---

### 5. Formal 數學表述（v0.2 新增）

> 符號慣例：凍結量標明 frozen；stop-gradient 記 sg(·)；$D(\cdot,\cdot)$ 為 patch 級距離（masked L2 或 Smooth-L1）；期望取遍訓練分佈。所有命題（Proposition）標【设计依据】——是設計推理與可驗證預言，不是對訓練後模型的定理。

#### 5.0 符號表

| 符號 | 含義 |
|---|---|
| $x_t=(x_t^1,x_t^2,x_t^3,\;p_t)$ | 觀測：三視角 RGB（基准協議下為左頭單視角）+ 本體感受 $p_t$（关节、基座姿態、CoM） |
| $z_t=E_\phi(x_t)\in\mathbb{R}^{P\times d}$ | patch 級 latent（$E_\phi$：凍結 V-JEPA 2.1 encoder，$P$ 個 patch） |
| $a_t\in\mathcal{A}\subset\mathbb{R}^{78}$ | 全身動作 token（64-dim SONIC motion token + 14-dim 手指；LocoMan 協議：64-dim + 二元手命令） |
| $\hat{a}_{1:H}$ | 候選動作 chunk（horizon $H$ 步） |
| $\ell,\;s_i$ | 語言指令、第 $i$ 個 sub-task |
| $g=\{(g_r,\omega_r,\tau_r)\}_{r=1}^R$ | 空間分解 latent goal：区域目標 $g_r$、權重 $\omega_r$（$\sum_r\omega_r=1$）、容差 $\tau_r$ |
| $m_t$ | System 0 可行性報告（平衡邊際、包絡、追蹤誤差，§5.8） |
| $P_\theta^{(1:M)}$ | 動作條件 predictor 的 $M$ 頭 ensemble |
| $q_\psi$ / $G_\omega$ | 攤銷 flow 策略 / LGF 目標生成器 |
| $c_t=(z_t,\;\mathrm{emb}(s_i),\;\mathrm{env}_t)$ | 策略/目標生成的条件 |

#### 5.1 问题定义：目標鏈式 goal-conditioned POMDP

人形 loco-manipulation 定義為元組 $(\mathcal{S},\mathcal{X},\mathcal{A},\mathcal{T},\mathcal{G},r)$：

- $\mathcal{S}$：隱狀態（机器人全狀態 + 物體狀態 + 環境）；$\mathcal{X}$：觀測空間（§5.0）；$\mathcal{A}$：token 動作空間；$\mathcal{T}$：轉移（含 SONIC 低層動態，追蹤誤差有界，假設 A3）。
- **目標鏈** $\mathcal{G}$：J2 給出的有序 latent goal 序列 $\langle g_1,\dots,g_N\rangle$，$g_i=\{(g_{i,r},\omega_{i,r},\tau_{i,r})\}_r$。與 flat goal-conditioned RL（單一 $g$）的差別：目標是**時變序列**，且每个 $g_i$ 由生成器合成、经可達性驗證。
- **目標**：最大化子目標達成指示的折扣和
$$\pi^\star=\arg\max_\pi\;\mathbb{E}_\pi\Big[\sum_{i=1}^{N}\gamma^{t_i}\,\mathbb{1}\big\{\textstyle\sum_r \omega_{i,r}\,D_r\big(z_{t_i,r},\,g_{i,r}\big)\le\tau_{i,r}\big\}\Big],$$
其中 $t_i$ 為子目標 $i$ 的完成時刻（由 §5.7 進度監控判別）。稀疏指示函數在 J1-E 中被能量塑形項替換为密集reward（§5.6），這是規劃层與學習层的接口。

**假設**【设计依据】：
- **A1（encoder 充分性）**：存在阈值 $\tau$ 使 latent 距離能判定目標達成（誤差由 P3/§5.9 約束）；
- **A2（predictor 局部 Lipschitz）**：單步預測在 latent 度量下 Lipschitz 常數 $L$ 有界（支撐誤差累积分析 P1）；
- **A3（低層可追蹤）**：SONIC 對 token 的追蹤誤差 $\|a_t^{\text{cmd}}-a_t^{\text{exec}}\|\le\epsilon_0$ almost surely（實證錨點：SONIC 真機 MPJPE-L 25.7mm、成功率 99.2%）。

#### 5.2 表徵与預測层（J1-A）

凍結編碼：$z_t=E_\phi(x_t)$。本體/動作編碼：$u_t=E^{\mathrm{prop}}_\theta(p_t)$，$b_t=E^{\mathrm{act}}_\theta(a_t)$。預測器（AdaLN 條件注入，借 JEPA-WM 研究結論）：

$$\hat{z}^{(m)}_{t+k}=P^{(m)}_\theta\big(z_t,\;u_t,\;b_{t:t+k},\;m_{t:t+k}\big),\qquad m=1..M,\;k=1..K.$$

**多步滾動損失**（JEPA-WM 研究：multi-step 優於單步；此處自 $k=2$ 起滚）：

$$\mathcal{L}_{\mathrm{pred}}=\sum_{k=1}^{K}w_k\,\frac{1}{M}\sum_{m=1}^{M}D\big(\hat{z}^{(m)}_{t+k},\;\mathrm{sg}(z_{t+k})\big),\qquad \hat{z}_{t+k+1}=P_\theta\big(\mathrm{sg}(\hat{z}_{t+k}),\,a_{t+k}\big)\ \text{when rolling}.$$

**平衡感知頭**：$\hat{c}_{t+k}=P^{\mathrm{prop}}_\theta(\cdot)$ 預測 CoM 軌跡，$\mathcal{L}_{\mathrm{bal}}=\|\hat{c}_{t+k}-c_{t+k}\|^2+\text{hinge}(\delta_{\min}-\mathrm{margin})$。

**Gaussian latent 約束**（借 LeWAM 的 isotropic Gaussian constraint，防塌縮、保能量可算）：對 latent 加正則項
$$\mathcal{L}_{\mathrm{G}}=\mathbb{E}\big[\|\mu_z\|^2+\|\sigma_z\|^2-\log\sigma_z^2\big]$$
（变分下界形式；实現可用等价的方差惩罚）。

**Ensemble 方差**（風險訊號，進 §5.3 能量）：
$$V_{t+k}=\frac{1}{M}\sum_{m=1}^{M}\big\|\hat{z}^{(m)}_{t+k}-\bar{z}_{t+k}\big\|^2,\qquad \bar{z}_{t+k}=\tfrac{1}{M}\textstyle\sum_m\hat{z}^{(m)}_{t+k}.$$

#### 5.3 空間分解、風險感知能量函數（J1-B）【Novelty N2/N3 的形式化】

$$\boxed{\;\mathcal{E}(\hat{a}_{1:H};z_t,g,m_t)=\sum_{k=1}^{H}\gamma^{k}\Big[\underbrace{\textstyle\sum_{r}\omega_r\,D_r\big(\mathrm{PRED}_k(z_t,\hat{a}_{1:H})[\Omega_r],\;g_r\big)}_{\text{区域目標匹配}}+\underbrace{\lambda V_k}_{\text{風險}}+\underbrace{\mu\,\Phi(\hat{a}_k,m_k)}_{\text{可行性}}+\underbrace{\nu\,\Psi(\hat{c}_k)}_{\text{平衡}}\Big]\;}$$

其中 $\Omega_r$ 为区域 $r$ 的 patch 掩码（grounding head 产出），$D_r$ 只在掩码内计算距離；$\Phi$ 为 J0 報告的 hinge 違約函數（§5.8）；$\Psi$ 为 CoM 越界惩罚；$\gamma$ 為折扣。

**Proposition 0（一般性）**【设计依据】：取 $R=1$、$\Omega_1=$ 全域、特徵全局池化、$\lambda=\mu=\nu=0$，则 $\mathcal{E}$ 退化為 V-JEPA 2-AC 的能量 $\|P(\hat{a})-z_g\|_1$。即我们的能量函數是其严格一般化，额外三項各有獨立 ablation（A1/A3/A6）支撑。

#### 5.4 自適應雙速規劃器（J1-C）【Novelty N2/G2 的形式化，v0.14 修訂】

**(0) 自適應 gate（v0.14）**：触發谓词 $\sigma(z_t,g,m_t,V_k)=\mathbb{1}\big[\mathcal{E}(\hat{a}_{\mathrm{fast}})>\tau_E\ \vee\ V_k>\tau_V\ \vee\ \mathrm{margin}(m_t)<\tau_m\ \vee\ \mathrm{contact\text{-}rich}(s_i)\big]$，其中 $\hat{a}_{\mathrm{fast}}$ 为快路徑直接推論的 chunk、$V_k$ 为 predictor ensemble 變異（N3 風險訊號）、margin 为 J0 平衡邊際（§4.7）。

**快路徑（預設，$\sigma=0$）**：$\hat{a}\sim q_\psi(\cdot\mid c_t)$（單樣本、$K_e=4$ Euler 步，GR00T N1.7 量級）→ 單一 latent 速查 $\mathcal{E}(\hat{a};z_t,g,m_t)\le\tau_E$ 且 $V_k\le\tau_V$ → 執行；速查失敗 → 升速。

**升速路徑（$\sigma=1$，即 v0.13 四步）**：

**(i) 攤銷提案（conditional flow matching，借 LeWAM）**：$a^0\sim\mathcal{N}(0,I)$，$a^s=s\,a^1+(1-s)\,a^0$，$s\in[0,1]$；速度場 $v_\psi$ 回归 $u=a^1-a^0$：
$$\mathcal{L}_{\mathrm{FM}}=\mathbb{E}_{a^0,a^1,s}\big\|v_\psi(a^s,s\mid c_t)-(a^1-a^0)\big\|^2,\qquad \hat{a}^{(i)}\sim q_\psi(\cdot\mid c_t),\ i=1..K.$$

**(ii) 驗證**：$S_i=\mathcal{E}(\hat{a}^{(i)};z_t,g,m_t)$，取 top-$n$（$n=4$）。

**(iii) 暖啟動 CEM-L2**（JEPA-WM 研究：CEM-L2 最穩）：以 top-$n$ 候選初始化高斯 $\mathcal{N}(\mu_j^{(0)},\Sigma_j^{(0)})$，迭代 $T$ 輪：取樣 $S$ 條 → 選精英集（top-$q$）→ $\mu\leftarrow\mathrm{mean}(\mathcal{E}_t)$，$\Sigma\leftarrow\mathrm{cov}(\mathcal{E}_t)$。

**(iv) 選擇與執行**：
$$\hat{a}^\star=\arg\min_{\hat{a}\in\{\hat{a}^{(i)}\}\cup\{\text{CEM 精修集}\}}\mathcal{E}(\hat{a}),$$
执行前 $H_{\mathrm{exec}}<H$ 步（receding horizon），重規劃频率 $f\in[5,10]$ Hz。

**复杂度**：每重規劃週期 FLOPs $\approx C_{\mathrm{enc}}+K\,C_{\mathrm{FM}}+(n+T\!\cdot\!S)\,H\,C_{P}$；对比纯 CEM 的 $T\!\cdot\!S\!\cdot\!H\,C_P$（V-JEPA 2-AC：$S=800$、16s/動作）。暖啟動的取樣數優勢由 A2 實測（P2）。**v0.14 期望复杂度（自適應雙速）**：設升速頻率 $p$（A2 实測、预计 0.1–0.3），每重規劃週期 FLOPs ≈ $C_{\mathrm{enc}}+(1-p)(C_{\mathrm{FM}}+H\,C_P)+p\,(K\,C_{\mathrm{FM}}+(n+T\cdot S)\,H\,C_P)$；取 $p\approx0.2$、$K=32$、$n=4$、$T=3$、$S=100$：变动部分 ≈ $7.2\,C_{\mathrm{FM}}+61.6\,H\,C_P$ vs v0.13 always-on 的 $32\,C_{\mathrm{FM}}+304\,H\,C_P$——**约 1/5**，同時保留升速路徑的 robustness。A2 四臂实測 $p$ 與帕累托。

#### 5.5 門控測試時自適應（J1-D）【Novelty N4 的形式化】

转移樣本 $(z_t,\hat{a},m_t,z_{t+1})$（执行后观察），TTA 損失只更新 LoRA 參數 $\theta'$：
$$\mathcal{L}_{\mathrm{TTA}}(\theta')=D\big(P_{\theta'}(z_t,\hat{a},m_t),\;\mathrm{sg}(z_{t+1})\big).$$

**門控規則**（核心 novelty；$W$ 為 held-out 滑動窗，$\varepsilon>0$）：
$$\theta\leftarrow\begin{cases}\theta' & \text{if } \mathcal{E}_W(\theta')\le\mathcal{E}_W(\theta)-\varepsilon\\ \theta & \text{otherwise（回滾）}\end{cases}$$

**回放混合**：樣本自 $\mathcal{B}_{\mathrm{cur}}\cup\mathcal{B}_{\mathrm{rep}}$ 以比例 $\rho$ 混合采樣（抗災難性遺忘）。A4 的负对照：無門控 TTA 与「擾乱更新」（對随机 buffer 做更新）——預言無門控版在噪聲下會回退。

#### 5.6 優勢條件自我改進（J1-E）【Novelty N6 的形式化】

每條候選/軌跡 $i$ 的優勢（模型內生密集訊號 + 稀疏項）：
$$A_i=\underbrace{\textstyle\sum_k\big(\mathcal{E}_k-\mathcal{E}_{k+1}\big)}_{\text{能量下降率}}+\beta_s\,\mathbb{1}\{\text{success}\}+\beta_h\,\mathbb{1}\{\text{human correction}\}.$$

優勢條件化蒸餾（RECAP 式權重，免 critic——与 RECAP 需訓練 value function 的差別所在）：
$$w_i=\frac{\exp(A_i/\beta)}{\sum_j\exp(A_j/\beta)},\qquad \mathcal{L}_{\mathrm{distill}}=\sum_i w_i\,\mathcal{L}_{\mathrm{FM}}(\hat{a}^{(i)}\mid c).$$

#### 5.7 System 2：拆解、目標合成、验证–修復（J2）【Novelty N1/N7 的形式化】

**拆解**：$(s_1..s_N,\ \mathrm{grounding})=f_{\mathrm{VLM}}(\ell,x_t)$；grounding 把名詞映射到 patch 区域 $\{\Omega_r\}$。

**LGF（目標生成器，patch-latent 空间的 conditional flow matching）**：目標 g^1 来自 **Stage S sub-task 边界 reference latents z*_i**（同一 sub-task 类型多条 reference＝合法变体，§7.2 RAG）；g^0 ~ N(0,I)（或 achieved-state 先验）；
$$\mathcal{L}_{\mathrm{LGF}}=\mathbb{E}_{g^0,g^1,s}\big\|v_\omega(g^s,s\mid z_t,\mathrm{emb}(s_i),\mathrm{env}_t)-(g^1-g^0)\big\|^2,\qquad g^s=s\,g^1+(1-s)\,g^0.$$
「目標為分佈」的操作含義：采樣 $\{g^{(j)}\}_{j=1}^J$ 供驗證器取多候選（§5.4 的 $g$ 實参）。

**Verify–Repair**：對候選目標 $g^{(j)}$，用 J1 predictor 在提議子策略 $\hat{a}^{\mathrm{sub}}(g^{(j)})$ 下滾動，
$$r^{(j)}=\mathcal{E}\big(\hat{a}^{\mathrm{sub}}(g^{(j)});\,z_t,\,g^{(j)},\,m_t\big).$$
若 $\min_j r^{(j)}>\tau_v$：修復條件 $c'=c_t\cup\{\rho_r\}_r$（$\rho_r$ = 区域 $r$ 的殘差向量，指示「哪個区域距離不縮小」），重生成；$R$ 次失败 → 降級檢索（episodic memory 最近邻）或像素生成（必過驗證）。

**進度監控（無像素）**：sub-task $i\to i+1$ 当且仅当
$$\textstyle\sum_r\omega_{i,r}\,D_r\big(z_{t+k,r},\,g_{i,r}\big)<\tau_{i,r}\quad\text{持續 }L\text{ consecutive steps}.$$

**Episodic memory**：$\mathcal{M}=\{(z,a,g,\mathrm{outcome})\}$；檢索以 latent 最近邻。

#### 5.8 System 0 接口（J0）【Novelty N5 的形式化】

可行性報告 $m_t=(\mathrm{margin}_t,\ \mathrm{env}_t,\ \mathrm{err}_t)$：
- $\mathrm{margin}_t=\mathrm{dist}\big(\mathrm{CoM}_t,\ \partial\,\mathrm{Support}_t\big)/\mathrm{scale}$（标准化平衡邊際）；
- $\mathrm{env}_t$：当前姿態下可达工作空間的参数化（蹲/跪/爬对应不同包絡）；
- $\mathrm{err}_t=\|a_t^{\mathrm{cmd}}-a_t^{\mathrm{exec}}\|$（token 追蹤誤差）。

能量中的可行性項：
$$\Phi(\hat{a}_k,m_k)=\mathrm{hinge}(\delta_{\min}-\mathrm{margin})+\mathrm{hinge}\big(\hat{a}_k\notin\mathrm{env}\big)+\mathrm{hinge}(\mathrm{err}_{\max}-\mathrm{err}).$$

**安全反射**：$\mathrm{margin}<\delta_{\min}$ → <50ms 切穩定化策略；物理层保留 SONIC 临界阻尼彈簧 + e-stop。

#### 5.9 误差与复杂度分析【设计依据，非定理】

- **P1（誤差累積）**：若單步預測在 latent 度量下 $L$-Lipschitz（A2），则 $k$ 步誤差 $\epsilon_k\le L^k\epsilon_1+\epsilon_{\mathrm{model}}$。設計含義：(i) multi-step loss 直接压 $\epsilon_{\mathrm{model}}$；(ii) 風險項 $\lambda V_k$ 代理 $L$ 的估計；(iii) **subgoal 重錨定**——每个 $g_i$ 边界重新編碼真实觀測，把 $k$ 重置，誤差累積被限制在子目標内。这是對 V-JEPA 2-AC「長時程限制」的结构性回答。可驗證預言：A3 中 $V_k$ 与長時程失敗率應正相關。
- **P2（取樣效率）**：若提案分佈 $q_\psi$ 與 CEM 精英区域的重疊（TV 距離度量）为 $\kappa$，暖啟動把有效取樣数降为 $O(1/\kappa)$ 級。V-JEPA 2-AC 無先验取樣 $S=800$、16s/動作；我们目标 $S\approx100$、<100ms/重規劃。A2 給出實測帕累托。
- **P3（目標可判別性）**：若 encoder 對「達成/未達成」狀態對的間距有邊際 $\eta$（V-JEPA 2-AC 觀察到能量 landscape 平滑局部凸，是支持性证据），阈值 $\tau$ 的誤報率有界，latent 進度監控（§5.7）才可靠。可驗證預言：A1/A5 中区域能量分佈應呈双峰。
- **P4（計算账）**：每重規劃週期 $\approx C_{\mathrm{enc}}+K C_{\mathrm{FM}}+(n+TS)HC_P$（§5.4）。对比锚点：LeWAM 270 GFLOPs/chunk vs π0.5 3,604；GR00T 2 Turbo onboard 124ms（含影片去噪）；WB-WAM/MotionWAM 同屬影片生成路线，去噪成本同量級。我們的赌註：省下去噪成本換驗證+精修+TTA，总延遲相近而閉環品質更高——A11 是这条主張的直接检验。

---

### 6. 與三個指定工作（AdaJEPA / LeWAM / RoboJEPA）的繼承與超越

| | AdaJEPA | LeWAM | RoboJEPA | JAGUAR 的繼承與差異 |
|---|---|---|---|---|
| 繼承 | MPC 閉環內自監督適應、「1 步梯度/重規劃」的實用性（§5.5） | flow-matching 動作頭（§5.4）、latent 約束（§5.2）、GFLOPs 效率观、凍結 V-JEPA 2.1 骨幹的可行性 | latent WM 規模化原則（predictor 规模决策 + A9） | 三者核心機制全部吸收进 J1，并在 §5 给出统一形式化 |
| 它們的天花板 | 只 goal-reaching、無穩定門控、無全身 | 逐任務套件 BC、image goal、非人形 | 研究導向、無 loco-manipulation 系統 | — |
| 我們的超越 | 門控（§5.5，能量改善才提交）+ 回放緩衝 + 人形全身 + 与規劃器/目標生成器耦合 | 加上：web-scale/人類影片預訓練（Stage A/B）、latent goal（非 image goal，§5.7）、語言條件、全身 token 接口、真機 RL 自我改進（§5.6） | 用其原则决定 predictor 規模；把規模化問題从「模擬」推到「真機 loco-manipulation」（A9） | — |

---

### 7. 資料與訓練管線（五階段）

| 階段 | 內容 | 資料来源（授權備註） | 產出 |
|---|---|---|---|
| **A. 表徵基礎** | 不重預訓練。直接复用 V-JEPA 2.1（MIT）權重；若域差大，用開源人類影片做轻量 adapter 適配 | Human-1M-100K（NVIDIA 開源 100k 小時 egocentric，HF，2026.11 已发布）；Ego4D（需查授權） | 凍結 encoder + 域適配報告 |
| **B. Latent action 預訓練** | 無標註影片上学「latent actions」（inverse dynamics in JEPA space）：從 egocentric 人類影片學全身動作表徵，對齊 SONIC token 空間。借 WholeBodyVLA/GO-1 思路，但目标是**密集 JEPA patch 空間 + 全身 token 接口**（G6 的解） | Human-1M-100K；AgiBot World 人類示範子集（IROS 2025 開源） | latent action 編碼器；動作先驗 |
| **S. Sub-task 切分與 reference latent bank**（v0.10 新增，提案人「訓練集前处理」想法） | 前处理 LocoMan 軌跡（＋人類影片子集）：凍結 encoder 编全部帧 → latent 變點偵測（CUSUM/BOCPD）→ 候选边界 → VLM sub-task 命名 → 对齐 LocoMan Long-Horizon 子目標結構/任務指令（若数据集提供；**需查证 CSV 是否含子目標时间戳**）→ 人工 QC（200 軌跡×2 annotator、κ≥0.7、邊界 P/R 对人類切分子集）。输出：**reference bank R = {(z_t, s_i, z*_i)}**（sub-task 边界 latent＝正確 reference latent goal）＋reference 分解集＋Stage V held-out split。**弱环节诚实**：自动切分是最弱环节——QC 不过则退回人工标注子集（500 軌跡仍可 seed LGD-1/RAG-1） | LocoMan 14,510 軌跡（CC BY 4.0）；人類影片子集（Stage B 来源） | reference bank R；reference 分解集；切分 QC 报告 |
| **C. 動作條件 post-training** | 真機/仿真遥操作 + 本體感受，训 predictor/能量/策略頭/TTA 適配器。多步滾動 loss、AdaLN、W=3（JEPA-WM 配方）。**主訓練集 = LocoMan LeRobot v2.1**（動作空間同構，见下） | **LocoMan 数据集（CC BY 4.0）：14,510 條 G1 遥操作軌跡、121 任務、301 物體、42.37h @400Hz；released 訓練集 36 任務 18,000 episodes / 10.86M 幀 @50Hz（Isaac Sim+3DGS）或 MuJoCo 版 4,549 episodes**；AgiBot World 人形雙臂子集；DROID（Franka，操作先驗迁移）；自採「humanoid-UMI」补充（NVIDIA 已開源 UMI 夾爪/DexUMI 穿戴手硬件設計，2026.11） | J1 全套權重 |
| **D. J2 訓練（LGD＋RAG，v0.10）** | 分解器：**LGD 三階段**（§7.1：reference SFT → 对抗偏好 → 執行接地優勢 RL）；LGF：**RAG 四項**（§7.2：reference 监督 FM → JEPA 对比 → predictor 一致性 → 能量加权）；grounding head（名詞→patch，用開源 grounding 資料初始化）。訓練目標＝Stage S reference bank R（held-out split 保留给 Stage V） | Stage S reference bank R；VLM 開權重 | J2 全套（LGD/RAG 權重） |
| **E. 真機自我改進** | 优势條件蒸餾（能量下降率 + 稀疏成功 + 人類糾錯，§5.6）；best-of-N 回灌；門控 TTA 線上运行 | 部署資料（回放緩衝） | 持續改進的策略頭 |

**資料规模估算（誠實）**：LocoMan released 训练集（36 任務 × 500 episodes × 50Hz）已足够 Stage C 主訓練；若需全 121 任務覆蓋，其 CSV 軌跡（14,573 條 recordings）已公開，等 LocoMan-All 评测发布。真機補充采集目标 ~50–100 小時（humanoid-UMI + 遥操作），対照 GR00T 2 用 275h G1 遥操作、SONIC+N1.5 每任務 200–3,900 條軌跡即達 60–95% 的经验，此规模合理。

**System 0 不需訓練**：GEAR-SONIC 權重開源（2026-02-19 release）；我們只训可行性估計頭（用 tracker 內部狀態 supervise，數小時級）。LocoMan 评测環境自帶 SONIC 1.1，低層完全一致。

#### 7.1 訓練方法一：LGD——Latent-Grounded Decomposition（v0.10 新增；提案人要求：規範 System 2 的 sub-task 分解品質）

**问题**：怎么知道一个分解 s_1..s_N 是「好」的？好的判据＝每个 sub-task 可被 J1 执行、粒度恰当（不过粗/不过细）、sub-task 边界在 latent 空间有可侦测的状态变化、链条执行能完成任务。提案人想用「RL 或 GAN 相关机制」——先诚实比较机制，再给混合设计：

| 机制 | 优点 | 缺点（对本题） | 判定 |
|---|---|---|---|
| 纯 RL（任务成功当 reward） | 直接、不需人工 prior | 稀疏奖励＋N 步 credit assignment；online RL 不稳；sim rollout 贵 | 当 phase 3 的信号源、不单独用 |
| 纯 GAN（判别器辨分解好坏） | 对抗、不需显式 reward | 分解是离散文本——判别器梯度传不进生成器（REINFORCE 高方差）；结构化输出的 GAN 模式塌缩是 documented 问题；「好坏」定义本身需要资料来源 | **不用 vanilla GAN** |
| **对抗偏好（DPO 式）＋合成负例** | 稳、免训判别器；负例可便宜合成；保留「对抗」精神 | 需要正例来源（Stage S reference 分解） | **当 phase 2** |
| **優勢條件離線 RL（RECAP 式）** | 稳（离线）；sim rollout 便宜；能量差提供 per-sub-task 密集 credit | 依赖仿真保真度 | **当 phase 3** |

> **層級一致性註（v0.11）**：上表「不用 vanilla GAN」的判定针对**文字层**（分解）输出——离散输出梯度难传导＋模式塌缩。在 **latent 层**（goal 真实性）结论反转：连续输出的 GAN 是稳定的，提案人「discriminator 判断 latent code 是 real 还是 generated」的直觉正是采用为 **RAG-5（§7.2）**。两层对抗机制互补：文字层＝偏好（DPO 式、无 discriminator）；latent 层＝discriminator（真 GAN）。

**三阶段设计**：

- **LGD-1 Reference SFT**：分解器在 Stage S reference 分解上训练（输入：任务指令 ℓ＋初始观测；输出：s_1..s_N＋grounding），标准 seq2seq 损失——教粒度/格式 prior。资料：121 任務×多 demos＋人類影片 pseudo-分解。
- **LGD-2 对抗偏好（GAN 替代）**：preference pairs (y+, y−)，y− = y+ 的合成 corrupt：
  1. 顺序打乱（相邻 sub-task 互换）；
  2. 合并（两个相邻 sub-task 合一——过粗）；
  3. 过分割（一个 sub-task 拆成琐碎步骤——过细）；
  4. 物件替换（名詞换成场景中另一物件）；
  5. **Latent 不一致切分**（切在无 latent 变化的点——JEPA-native 负例：边界在表征空间无可观测状态变化＝无意义切分）；
  6. **不可达目标切分**（sub-task 的 reference goal predictor 能量过高）。
  损失（DPO 式，免判别器训练、稳定）：
  $$\mathcal{L}_{\mathrm{LGD2}}=-\mathbb{E}_x\log\sigma\big(\beta[\log\pi_\theta(y^+|x)-\log\pi_\theta(y^-|x)]-\beta[\log\pi_{\mathrm{ref}}(y^+|x)-\log\pi_{\mathrm{ref}}(y^-|x)]\big)$$
- **LGD-3 执行接地的优势条件 RL**：分解 → J1 在 Isaac Sim 执行链条（LocoMan harness、并行 rollout）→ 奖励：
  - r_task：任务成功（二值；Long-Horizon 给 partial credit，LocoMan 协议）；
  - **per-sub-task credit＝JEPA 能量差**：每个边界 i 处 ΔE_i = E(z at boundary_{i−1}) − E(z at boundary_i)（朝 g_i）——密集奖励、解分解 credit assignment（与 N6 呼应；**novelty：能量差当 per-sub-task 分解 credit**）；
  - **latent 空间粒度惩罚**（全部在表征空间算、不用像素）：goal tightness（sub-task 内 LGF 分佈 spread，低＝well-posed）；goal separation（相邻 sub-task goal latent margin，高＝边界清晰）；boundary detectability（切点处 latent 变化，来自 Stage S）；链长惩罚；Verify–Repair 次数惩罚（repair 多＝分解 ill-posed）。
  - 训练：RECAP 式优势条件离线目标（稳），收集 (分解, 轨迹, return) 元组；备选 PPO＋sim rollout（预算允许时，预注册选择）。

**对应提案人双要求**：(a) System 2 规划能力好 ← phase 1 prior＋phase 2 对抗＋phase 3 执行接地；(b) 充分利用 JEPA 表徵 ← phase 2 负例 5/6 与 phase 3 的 credit/惩罚全在 latent/能量空间计算，不用任何像素判断。

#### 7.2 訓練方法二：RAG——Reference-Anchored Goal Flow（v0.10 新增；提案人要求：reference latents＋充分利用 JEPA 表徵＋不重建影像）

**核心变化（提案人想法，formalize）**：Stage S 前处理给出**正確 reference latent goal**——sub-task 边界状态 z*_i 经冻结 encoder 编码。LGF 训练从「从 achieved states 学分布」升级为「reference 监督＋JEPA 对比」，且全程**不做影像重建**——提案人说得对：把 latent 解码成影像来验证/训练，会重新引入 JEPA 明确拒绝的像素重建（在表征空间预测、不重建不可预测细节）；decode-to-image 降级为可選人类-facing diagnostic（非 gating，§8.14 V.0）。

**四项设计**：

- **RAG-1 Reference 监督 flow matching**：目标 g^1 = z*_i（从该 sub-task 类型的 reference 集合采样；**同一 sub-task 类型有多条 reference**——不同 episode＝合法变体；flow matching 天然建模分佈式目标，点回归会把变体 collapse 掉——这是选 flow 而非 MSE 的原因）；条件 =（z_t, sub-task 文字, 边界上下文）。损失＝conditional FM（§5.7）。
- **RAG-2 JEPA-native 对比（InfoNCE）**：positives＝同 (状态上下文, sub-task) 的 reference（同 sub-task 类型的不同 episode 是天然 positives，加 augmentation views）；negatives＝同 episode 其他 sub-task 的 reference＋跨任務 reference＋off-manifold 噪声：
  $$\mathcal{L}_{\mathrm{RAG2}}=-\mathbb{E}\log\frac{\exp(\mathrm{sim}(g,z^+)/\tau)}{\sum_j\exp(\mathrm{sim}(g,z^-_j)/\tau)}$$
  **这是「充分利用 JEPA 表徵能力」的关键**：goal 空间直接继承 encoder 的判别结构——goal 不只「像真的」（manifold），还要「分得开」（sub-task 间可判别）；对比正是 JEPA/I-JEPA/V-JEPA 家族的原生训练语言。
- **RAG-3 Predictor 一致性辅助损失**：goal 应在动态模型的**可达映像**内：训一个小 latent 空间逆头 q_ω(g, z_t) → â，惩罚 ‖P(z_t, q_ω(g, z_t)) − g‖（P = J1 predictor，冻结或 LoRA）。效果：(i) Verify–Repair 前就过滤掉不可达 goal（比 rollout 验证便宜）；(ii) goal 生成与_world model 耦合——goal 是「动态一致」的，不只是「manifold 像真的」。
- **RAG-4 能量加权/修复回灌**：LGF 样本按 predictor 能量排名加权；Verify–Repair 迴路修复过的 goal 在下一轮 RAG 训练中获更高权重——把运行时迴路闭合进训练（与 N6/§4.8 呼应）。
- **RAG-5 latent 级对抗真实性（discriminator GAN，v0.11 新增，提案人想法：discriminator 判断 latent code 是 real 还是 generated）**：加一个**条件式 discriminator D_ω**——
  - **样本**：real＝reference bank z*_i（同 context c = (z_t, emb(s_i), env)）；generated＝LGF 采样 g^(j)。**Context 配对**（同 c）——D 判的是「这个 sub-task/状态下的合理 goal 吗」，不是全局任务真实性（防 D 学 task-level 捷径）；
  - **架构**：冻结 JEPA 特征上的小头（patch attention pooling → 2 层 MLP → scalar），D 容量 < LGF 头容量（或谱归一化）防 D 压垮生成器；
  - **损失**：hinge 变体（稳）；LGF 对抗项 L_GAN = E[max(0, 1 − D(g, c))] 把 generated 往 real 侧推；
  - **排程（预注册）**：先只训 RAG-1/2（FM 暖启动、把样本拉到 manifold 附近），再加 λ_GAN·L_GAN 对抗精修——纯 GAN 从零训会塌，暖启动是标准做法；
  - **模式塌缩三重监控**：(i) M6 reverse coverage（生成 goal 对 bank 的覆盖）；(ii) D 分数饱和检测（generated 上 D 分数饱和到 1 → 梯度死，降 λ 或刷新 D）；(iii) R4 AUC 趋势；
  - **D 复用为审计指标（R4，§8.14 V.1b）**：held-out 上 real vs generated 的 D-AUC——目标 ≤0.65【目標】（≈不可区分）；AUC → 1.0＝生成分佈可被detectably 识别为假。D 是「学出来的分布度量」，与 FLD（特征统计量）互补；
  - **跨路徑审计**：训好的 D 也应用于检索 goal（应真实→低 AUC）与像素兜底 goal（编码生成影像→若 D 能识别「generated」，像素兜底路徑也要收紧验证——新诊断）；
  - **Honest 边界**：D 度量的是「V-JEPA 特征空间里的不可区分性」、不是 ground-truth 真实性——goal 可能骗过 D 但语义错，所以 R1/R2 reference 锚点＋OOD 人类审计保留；D 是自对抗套件里又一个指标、不是替代品。

**Reference bank 的品质是 RAG 的天花板**：切分烂→reference 烂→goal 烂。所以 Stage S 人工 QC（κ≥0.7）＋Stage V 的 R1–R4（§8.14 V.1b）构成双保险；R1（reference 距离率）持续低时先查切分品质、再查 RAG 训练。

**对应提案人双要求**：好的 latent goals ← RAG-1 reference＋RAG-4 修复回灌＋**RAG-5 对抗真实性**；充分利用 JEPA 表徵 ← RAG-2 对比（继承 encoder 判别结构）＋RAG-3 predictor 一致性（与世界模型耦合）＋RAG-5（D 在冻结 JEPA 特征上训）；不重建影像 ← 五项全在表征空间。

---

### 8. 評估計畫：同基準、同数据集、SOTA 比較（v0.2 全面重写）

#### 8.1 統一基準：LocoMan（同数据集、同協議）

採用 **LocoMan**（arXiv:2612.01678，2026-12-01 提交，CC BY 4.0；GitHub：LocoManBench/LocoMan；项目頁：zhutengjie.github.io/LocoMan_page）——首个大规模全身人形 loco-manipulation 数据集+基准，也是目前唯一能让所有方法站在同一基准线上比较的公開協議：

- **任務覆盖**：121 任務、六大类——Lower-Body Control（22：踢球、跨障碍、踩踏板）、Upper-Body Manipulation（23：抓小物、開門/抽屜/盖子）、Postural Adaptation（25：蹲/跪/弯腰操作）、Whole-Body Coordination（15：踏板垃圾桶投棄、跪地捡物）、Bimanual Coordination（23：雙臂搬大物、同時雙臂操作）、Long-Horizon Execution（13：飲料入冰箱、馬桶疏通类多子目標序列）。301 個物體。
- **平台與動作空間（與 JAGUAR 完全同構）**：modified 29-DoF Unitree G1 + 兩隻 7-DoF 三指手（簡化為閉環連桿）、頭部 ZED 2i；MuJoCo 物理 2000Hz、記錄 400Hz；**低層控制器 = SONIC，高層動作空間 = 64-dim SONIC motion token + 二元手命令**——即我們 J1→J0 接口本身。
- **已发布评测 harness**：LocoMan-Base = 36 任務 × 每任務 20 個固定初始場景 = **每方法 720 trials**；Isaac Sim 渲染（3DGS 背景）+ MuJoCo 物理 + SONIC 1.1；自動計分（长時程任务给子目標完成比例的 partial credit）；支援 replay。**LocoMan-All（全 121 任務排行榜）官方标注 coming soon**——我們先在 Base 上比，All 发布後補全量。
- **訓練資料（LeRobot v2.1 格式）**：Isaac Sim+3DGS 默认版 36 任務 / 18,000 episodes / 10,860,688 幀 @50Hz（MuJoCo 版 4,549 episodes / 2.57M 幀）；觀測 = 左頭相機 RGB 672×376 + 机器人狀態；動作 = SONIC token；含語言指令。
- **四條评测軸**（官方下游設計）：① 策略能力評估；② 高/低層策略整合；③ sim-to-real 迁移（论文已展示对应實體任務的 zero-shot 迁移）；④ unseen-task 泛化（新物體/新目標组合）。我们的主張逐軸映射：①→总分与类别分；②→J0 接口 ablation A6；③→真機套件 §8.6；④→TTA ablation A4 + zero-shot 報告。

#### 8.2 SOTA 基線矩陣（同数据集，LocoMan 論文 Table 3 公開分數）

| 方法 | 类型 | Lower-Body | Postural | Whole-Body Coord. | Upper-Body | Bimanual | Long-Horizon | **Overall** |
|---|---|---|---|---|---|---|---|---|
| π0.5 | VLA | 75.45 | 39.20 | 40.00 | 58.26 | 42.61 | 19.28 | 48.02 |
| GR00T N1.7 | VLA | 87.50 | 38.20 | 31.00 | 53.26 | 42.61 | 28.03 | 48.88 |
| Ψ0（Psi0, RSS'26） | VLA（egocentric 預訓練） | 80.23 | 11.00 | 22.33 | 25.87 | 8.70 | 10.08 | 27.28 |
| MotionWAM | 雙 DiT WAM | 71.36 | 24.80 | 34.67 | 36.52 | 32.83 | 15.10 | 37.20 |
| OpenWAM | 可組合 WAM 框架 | 79.09 | 11.80 | 24.67 | 32.39 | 17.83 | 13.32 | 30.85 |
| **WB-WAM（現記分 SOTA）** | 影片生成 WAM+全身監督 | 85.68 | 51.00 | 55.67 | 73.91 | 59.78 | 42.04 | **62.95** |

**讀表（我们的竞争定位）**：
- VLA 基線（π0.5/N1.7）Lower-Body 强（75–87）但 Whole-Body Coordination 弱（31–40）——印證 manipulation-aware locomotion 缺口（G5）；
- WB-WAM（SOTA）靠全身動作監督把 Whole-Body Coordination 拉到 55.67，但 Long-Horizon 42.04、Postural 51.00 仍是最弱两類——正是 J2 目標鏈（Long-Horizon）與 J0 雙向接口（Postural/平衡）的結構性目標；
- Ψ0 的崩盤（Postural 11.00、Bimanual 8.70）說明 egocentric 影片預訓練不自动_transfer 到全身姿勢變化——Stage B 的 JEPA 表徵對齊（A8）要回答的就是這個問題。

**我们的目标【目标，非结果】**：LocoMan-All 協議下 Overall ≥ 68%（超 WB-WAM ~5pt），类别目标：Postural ≥ 60、Whole-Body Coord ≥ 62、Long-Horizon ≥ 50、Bimanual ≥ 62。达成判定以 §8.5 統計協議為準。

**誠實備註**：(i) Table 3 分數是 LocoMan 作者内部协议（overall 为 121 任務平均）的產物，已发布 harness 是 36-task Base——**两个 split 的分數不可直接互比**；我們的做法：在 released harness 下**重跑所有基線**做 like-for-like 比較，同時引用论文分數作参考線，分開報告、绝不混用。(ii) 基線可復现性：WB-WAM 有官方代码（WB-WaM/WB-WAM-Official）、OpenWAM 是開放框架、π0.5/GR00T N1.7 權重公開；MotionWAM 只有项目頁（代碼可用性待查）——若某基線無法在 harness 内重跑，我們報告「引用分數 vs 我們重跑分」两列並注明差异来源。

#### 8.3 同数据集公平协议（等数据、等算力）

- **Track A（等数据，隔離架構贡献）**：所有方法（JAGUAR 与基線）在**完全相同的 LocoMan LeRobot v2.1 訓練集**（默认 Isaac Sim+3DGS 版：36 任務/18,000 episodes/10.86M 幀）上 fine-tune；相同觀測（左頭 RGB 672×376 + 机器人狀態）、相同動作空間（64-dim SONIC token + 手命令）、相同語言指令；**禁止任何外部資料**。
- **Track B（declared 預訓練，反映部署现实）**：允許使用開源預訓練（V-JEPA 2.1 MIT、Human-1M-100K、GEAR-SONIC 權重、AgiBot World、DROID），但**所有外部資料必须列进 data manifest**；基線獲得同等機會。誠實标注既有不对称：GR00T N1.7/π0.5/WB-WAM 自带专有预训练——Track A 隔離我們的架構增量，Track B 回答「部署時谁强」。双軌都報告。
- **K-shot 等样本协议**（adaptation 實驗）：每任務 $K\in\{1,5,20\}$ 條示範，先例 = GR00T 2 的協議（1 demo→71%、5 demos→95%）；等 fine-tune 預算（参考其 30 分鐘 LoRA / 單張 RTX 5090）。
- **等算力報告格式**：重規劃延遲 median + p95、GFLOPs/action chunk（対標 LeWAM 270 vs π0.5 3,604 的報告格式）、fine-tune GPU-minutes、onboard 硬件配置（参考 GR00T 2 實際部署：Turbo @ Jetson AGX Thor 124ms、SONIC @ 獨立 Jetson Orin NX 50Hz）。

#### 8.4 条件性與不可直接比較基線（誠實处理）

| 系統 | 狀態（2026-12-22 查证） | 处理 |
|---|---|---|
| **GR00T 2 / Turbo（Lightning）** | 权重承諾「December 2026」，**截至 12-22 未發布**（HF 無条目、Isaac-GR00T repo 停在 N1.7）、**授權未公布**（前例担忧：Flora 以「開源」语言发布但用非商業研究授權） | **条件性基線**：权重+授權允許研究使用後重跑（里程碑 M11 复查）。过渡期引用厂商數字并明確標注「vendor-reported、無獨立驗證」：popcorn 48/48、清桌面 93%、zero-shot 40%→5-shot 95%（注意：50-task zero-shot 協議是 Sharpa 雙臂机器人任務組，**不是**人形 loco-manipulation，不可与 LocoMan 分數互比） |
| **WholeBodyVLA** | ICLR 2026，開源，但平台是 **Agibot X2**（不同本體/手/相机），無法在 LocoMan G1 協議直接跑 | (i) 定性比较；(ii) 把其 LAM/LMO 概念移植到 G1，做「WB-VLA-G1」reimplemented baseline（明確標注為重現）；(iii) 只在共享任務語义（大空間箱体任務）上对比 |
| **SONIC+GR00T N1.5 真機五任務套件** | 開源可復现 | 保留为真機互補套件（§8.6），与 LocoMan 真機评测并行 |
| **V-JEPA 2-AC / AdaJEPA / LeWAM** | 桌面级、非 loco-manipulation | 不作 headline 对比；作为 J1 组件基線进入 ablation（A1 的 V-JEPA 2-AC 式能量、A2 的纯 CEM、A4 的無門控 TTA） |

#### 8.5 指标与統計协议

- **主指标**：六类别成功率 + Long-Horizon 子目標完成比例 + Overall；LocoMan-Base 每方法 720 trials → 报告 Wilson 95% CI；类别子集 ≥100 trials 才下结论。
- **真機指标**：每任務 ≥20 trials（SONIC 協議），严格二值、no partial credit；另报 sim-to-real gap（sim 成功率 − 真機成功率）、每 episode 平衡違規次数。
- **系统指标**：重規劃延遲 median/p95、GFLOPs/chunk、TTA 前後的分佈移動成功率差（移動物體/光照/桌高 24–30 英寸）、unseen-task 軸的 zero-shot 率、K-shot 曲線（K=1/5/20）。
- **预注册纪律**：所有 ablation 假設在开跑前写进 repo README（防 HARKing）；负结果照实报告。

#### 8.6 真機互補套件（LocoMan 真機评测 + 可比厂商任務）

- **主套件**：LocoMan 对应實體任務的 zero-shot sim-to-real 协议（论文已验证此路径可行）——與模擬結果同源，直接支撑 §8.2 目標。
- **可比套件 A**：SONIC+N1.5 真機五任務（apple-to-plate 90%、carrot 75%、scrub 95%、踩踏板開蓋 70%、可樂入桶 60%、電鑽搬箱 70%；平均 75%）——【目標】平均 ≥85%、可樂入桶 ≥75%。
- **可比套件 B**：GR00T 2 Lightning 任務（爆米花奉客、清桌面、清潑灑）——厂商数字对比（条件性，见 §8.4）。
- **新增任务 T7：干擾恢復 loco-manipulation**（操作中被人为推挤）——无現成基准，我们的评测贡献；协议：标准化推力 Profile + ≥30 trials。

#### 8.7 Ablation 研究計畫（A1–A15，每條含假設/协议/预期）

> 协议通用：在 LocoMan-Base harness（或对应类别子集，≥100 trials）上跑；报告 CI；假設先注册。每条 ablation 对应一个 design choice / novelty，形成「设计→证据」闭环。

| # | Ablation | 验证对象 | 假設（预注册） | 预期/判定 |
|---|---|---|---|---|
| **A1** | 空間分解能量 vs 全局 L1（V-JEPA 2-AC 式） | N2 / §5.3 | 区域分解在 Whole-Body Coordination + Bimanual + Postural 三类上 +5–10pt，Lower-Body 中性 | 若全局能量在全部类别持平，N2 降级为「仅效率主张」 |
| **A2** | 规划器四臂（v0.14）：纯 CEM（S=800）vs 纯攤銷直接推論（GR00T N1.7 式、無 latent 檢查）vs always-on generate-and-test（v0.13 式、每週期 32 候選）vs **自適應雙速（v0.14、ours）**；K∈{8,32,128}、T∈{0,3,10} | N2/G2 / §5.4、P2 | 自適應 ≈ 直接推論延遲（簡單任務分桶）＋≈ generate-and-test 成功率（困難任務分桶）→ 帕累托占优；升速頻率 p 实測（预计 0.1–0.3） | 帕累托曲線（延遲×成功率×難度分桶）；自適應不在前沿上→H4 修正/退回 always-on |
| **A3** | 風險 ensemble M∈{1,2,4,8} | N3 / §5.2、P1 | 增益集中在 Long-Horizon（13 任務）與 Postural；$V_k$ 与長時程失敗率正相關 | 相关性不成立则風險項降权或移除 |
| **A4** | 無 TTA vs 無門控 TTA vs 門控 TTA（+擾乱更新负对照） | N4 / §5.5 | 無門控版在噪聲下回退；門控版 ≥ 無 TTA 恒成立 | 無門控回退幅度即門控的價值；若無門控也不回退，门控简化 |
| **A5** | 目標生成：oracle goal（人工给定上界）vs LGF vs 像素生成再編碼（π0.7 式）vs 檢索 | N1 / §5.7 | LGF 在已见类别接近 oracle（差 ≤5pt）；視角一致性指标上勝像素生成 | LGF 距 oracle >10pt 则混合兜底权重上调 |
| **A6** | J0 雙向接口开/關 | N5/G5 / §5.8 | Postural（25）+ Whole-Body Coord（15）平衡違規次数下降 ≥30% | 违规不降则接口信息量不足，需重训可行性头 |
| **A7** | 相机配置：左头单视（基准协议）vs 头部+双腕多视 | §4.1、V-JEPA 2-AC 相机敏感性 | 多视在遮挡类任务（Bimanual）+3–5pt | 单视即够则简化 onboard 算力 |
| **A8** | Stage B latent action 預訓練（Human-1M-100K）开/關 | G6 / §7 | Upper-Body Manipulation + Bimanual 增益（VLA 基線在 Bimanual 均仅 42.61，是公共弱項） | 无增益则 Stage B 预算转投 Stage C |
| **A9** | Predictor 规模 ViT-B/L/G（RoboJEPA 式规模化，人形 loco-manipulation 版） | RoboJEPA 继承 / §5.9 P4 | 模擬增益平緩、真機增益明显（JEPA-WM 研究结论的再验证） | 若模擬也增益，规模决策重估；RQ1（v0.15）为其 power-law 拟合 law 版本（§8.15.1） |
| **A10** | 資料預算：25%/50%/100% LocoMan 訓練集 | §7 資料效率 | 数据效率曲線優於 WB-WAM 报告的效率曲线（其项目頁有 data efficiency 研究） | 曲線交叉点即我们的資料效率主张边界 |
| **A11** | Chunk horizon H∈{0.8s,1.6s,2.4s} × 重規劃率 f∈{5,10,20}Hz | §4.9、P4 | 存在 (H,f) 组合在 <100ms 预算内达成功率平台期 | 参考點：GR00T 2 Turbo ~1Hz 規劃 1.6s chunks |
| **A12** | J2 组件：Verify–Repair 开/關；進度監控 vs VLM 週期判別 | N1/N7 / §5.7 | VR 提升 Long-Horizon（13 任務）≥5pt；進度監控在等成功率下降延遲 | Long-Horizon 无增益则检查 LGF 质量而非 VR 迴路 |
| **A13**（v0.5 新增） | 目標鏈長度 scaling：sub-task 數 N∈{2,4,6,8}（用 LocoMan Long-Horizon 子目標組合合成），對照「單一長目標＋同一規劃器」版本 | N1/J2 壓力测试 / §5.7 | 成功率×N 衰減曲線平緩；J2 目標鏈显著優於單一長目標版 | 衰減快於對照版 → J2 價值限於短鏈，誠實标注適用边界 |
| **A14**（v0.8 新增） | **SVP-as-filter ablation**：(a) 全執行 LGF 目標 vs (b) 只執行通過 SVP online 過濾（M1 manifold＋M6 多樣性＋M7 條件敏感）的目標，失敗者触發修復/fallback | N1/SVP 有效性 / §8.13 | (b) 成功率 ≥ (a)，且 (b) 的 invalid-goal 執行次數显著更少 | (b) 不優於 (a) → SVP 降级为 diagnostic tool（誠實报告） |
| **A15**（v0.15 新增） | **多模態因子消融（RQ2/§8.15.2）**：F1 文字監督 λ_txt∈{0,0.1,0.3,1.0} × F2 action conditioning on/off（8 cells）＋F2b predictor 含/不含文字（嵌套子集）；臂 A0–A8 對映見 §8.15.2 | RQ2/MP1–MP3、L4 空白地帶 | 文字監督與動作條件化各自正向（MP1/MP2 Δ>0）；交互項 I 超加性（相互促進成立） | I 95% CI 不跨 0 且 >0【目標】；護欄過線（D-AUC≤0.65／污染檢查／語言侵蝕 probes）；I CI 跨 0 → 降級「無干擾/單向受益」；F2b 差 → 复现污染、强化 LGF/RAG-2 設計 |

#### 8.8 可除錯性與解釋协议（H1 的可验证主张）

H1 的卖点是「latent 推理可除錯」。预定义除錯协议：每次失败记录 (i) 能量收敛曲线、(ii) 哪個 patch 区域距離不缩小、(iii) ensemble 方差峰值、(iv) TTA 门控拒绝次数——并量化「除錯所需时间」vs 影片生成 WAM（看生成影片找失败帧；GR00T 2 的「Not a single pixel is real」自我描述说明影片路线的除錯依赖生成质量）。**若我们的可除錯性优势不成立，H1 需修正**——这条负结果判定写进实验设计。

#### 8.9 Claim–Evidence Matrix（v0.5 新增：rigor 核心——無主張無證據、無證據無主張）

RSS 2026 CFP 明文要求主論文「self-contained，含 expert 验证 central claims 所需的全部材料」；CoRL/RSS 审稿都会系统性检查「每个主张是否有对应实验」。下表把本提案的每个假設（H1–H4）、每个 novelty（N1–N8）与系统级目标钉到具体实验、预注册判据与失败降级路徑。論文写作時每个 subsection 回答矩阵的一行；rebuttal 時矩阵即「哪个实验支持哪个主张」的直接答案。

| 主張 | 类型 | 验证实验 | 预注册成功判据 | 失败降级路徑 |
|---|---|---|---|---|
| **H1 表徵即後果**（latent 推理比像素更便宜、可除錯） | 假設 | A2（延遲×成功率帕累托）＋GFLOPs 账＋§8.8 除錯时间 | 成功率与视频 WAM 相当且延遲 ≤1/5；除錯时间可量化报告 | 降级为「效率主张」：N2 保留延遲优势、去掉「可除錯」措辞 |
| **H2 latent 目標可合成且可達** | 假設 | **Stage V gate G1/G2（§8.14，第一實驗階段、Hard gate）**＋**LGD/RAG 訓練（§7.1–7.2）＋V.1b R1–R3**＋A5（oracle/LGF/像素生成/檢索四方对比）＋A13＋SVP M1–M8（§8.13）＋A14 | Stage V 全门槛（§8.14，【目標】值 pilot 校准后锁定）；**R1 ≥70%／R2 ≥50%／R3 ≥80%／R4 D-AUC ≤0.65【目標】**；LGF 在已见类别距 oracle ≤5pt；M3 GFS-reach ≥ 真實 demo 终態 baseline；M5 AUC ≥0.9；A14 (b)≥(a) | G1/G2 失败→§8.14 决策树（Pivot 检索/像素 goal、主线 N1 暂停）；混合兜底权重上调；若 M3 显示 LGF GFS < 像素生成目標 → N1 主张证伪（预注册） |
| **H3 身体反馈进规划迴路** | 假設 | A6（接口开關）＋A11（重規劃率×horizon） | 平衡違規 −30%；Postural/Whole-Body 类 ≥+5pt | N5 降级为「诊断工具」；H3 转为探索性发现报告 |
| **H4 規劃可攤銷** | 假設 | A2（纯 CEM/纯攤銷/always-on generate-and-test/自適應雙速四臂） | 自適應點在帕累托前沿上（延遲≈直接推論、成功率≈generate-and-test） | 退回纯 CEM（接受成本）或纯攤銷（放弃驗證主张）或 always-on generate-and-test（接受延遲） |
| **N1–N8** | Novelty | A1–A15＋Stage E 真機对比（对应见 §9 表「验证」列） | 各条预注册判据（§8.7） | §9 表每条已写降级路徑 |
| **系统目标**：LocoMan Overall ≥68% 等 | 目标 | §8.1–8.2 协议（720 trials、双 split） | §8.2 类别目标 | 按负结果如实报告（§12.5）；贡献转向「recipe＋数据集＋ablation 证据」 |
| **路线对比主张**：latent ≥ 视频 WAM（同预算） | 比较主张 | A1/A2＋同 harness 重跑（WB-WAM 等）＋§8.8 | 同 harness 下 Overall 不劣于 WB-WAM 且延遲/算力优 | 改写为「特定预算下的互补结论」（诚实负结果） |
| **RQ1 JEPA scaling laws（機器人域）**（v0.15 新增） | 能力目標（預注册，§8.15.1） | latents 快取＋**多维网格：predictor 10M–500M（共同主軸①）× 資料量＋dataset 軸 D1–D4（共同主軸②：IsaacSim/MuJoCo/人類影片/cross-embodiment）**＋encoder/K/ensemble 軸；fit 照 2411.04434/2612.06223 | power-law R²【目標：pilot 後鎖定】＋外推验证落區間；N*/T* vs LeVJEPA 0.699/0.342；cross-dataset 指數一致性（CI 一致→universal law／不一致→domain-specific）【目標】；刻面 4 多樣性≥數量【目標】 | law 不成立/係數不迁移/SR 脱钩/各 dataset 指數不一致 → 邊界負結果（填補 [gap]：JEPA 機器人失敗案例系統研究無公開論文） |
| **RQ2 多模態相互促進（L4 空白）**（v0.15 新增） | 能力目標（預注册，§8.15.2） | A15 因子消融（λ_txt×action conditioning＋F2b）＋護欄套件 | 交互項 I（DiD）95% CI 不跨 0 且 >0【目標】；MP1/MP2 Δ>0；護欄過線 | I CI 跨 0 → 「無干擾/單向受益」；F2b 差 → 复现污染、强化文字放 LGF/RAG-2 設計 |
| **RQ3 zero-shot language→action（人形 composition）**（v0.15 新增） | 能力目標（預注册，§8.15.3） | 36-train/85 held-out L0–L5 分层＋LGF 三臂＋SVP-as-filter（A14）＋gate 校准曲線＋Track A 同 split 基線 | L3 composition >20% real【目標】；主臂≥fallback【目標】；A14 (b)≥(a)【目標】 | L3–L5 全崩 → 能力邊界負結果＋根因歸因；检索臂胜 → N1 降級 |

使用纪律：(i) 实验开始前，假設＋判据写入 repo README（commit timestamp 存证）；(ii) 论文章节开头句引用矩阵行号；(iii)  exploratory 与 confirmatory 实验明确区分（§8.12 多重比较条款）。

#### 8.10 前人的实验怎么做（方法論参考清单，v0.5 新增）

以下细节均出自各工作论文/官方页面的实验章节（查证日期 2026-12-22）。「我们采用」列是 JAGUAR 的具体落地。

| 前人工作 | 他们的实验怎么做（具体） | 我们采用 |
|---|---|---|
| **LocoMan**（2612.01678） | 121 任務/六类；每任務 20 个固定初始场景 = 每方法 **720 trials**；自动计分，Long-Horizon 给子目標比例 partial credit；四条评测轴（能力/高低层整合/sim-to-real/unseen-task）；双 leaderboard（Base 已发布、All coming soon）；支援 replay；384 个 3DGS 场景池保证方法间视觉可比 | 全 harness 採用；A1–A15 全部在此协议；T7 干扰任务仿其「标准化 Profile＋固定 trial 数」格式 |
| **SONIC**（2511.07820） | 三轴 scaling 各自独立曲线（参数 1.2M→42M、幀数 4M→100M、算力 2K→21K GPU-hours）；baseline 在 MuJoCo **同协议重测**并明示跨数据集比较非严格公平；双指标（成功率＋MPJPE-L，另 E_acc/E_vel）；三个测试集（test-content 6,998 clips OOD／test-repetition／PHUMA 68k 跨管线）；失败判据量化（root 或 EE 高度偏差 >0.25m、或 root 朝向 >1 rad）；真機 123 条动作序列；任务表 10–20 trials 严格二值；对照 specialist baseline（OpenHomie：98.5% vs 43.0% survival）；6 个 evaluation checkpoints 报 ±1 std | A9 scaling 曲线采三轴格式；双指标扩展为「成功率＋平衡違規次数」；真機 ≥20 trials 严格二值；失败判据量化写入协议；多 checkpoint ±std |
| **V-JEPA 2-AC**（2506.09985） | 每任务 10 trials＋permutations（物体位置/起始姿势）；**两个独立实验室**；对比 Octo 与 Cosmos；blocking/non-blocking 双模式取 best-of-two 并如实标注；规划成本对比（16s/动作 vs Cosmos 4min，单张 RTX 4090）；能量 landscape 可视化（平滑局部凸作为证据）；sub-goal 切换协议（4/10/4 步）；相机位置敏感性定量分析（附录）；明确 limitations 节 | permutation trials＋多环境；能量 landscape 图为标准除錯产物；A7 承接相机敏感性；best-of-two 汇报惯例（我们用于 TTA 开關对比） |
| **LeWAM**（2610.12818） | 真機每任务 **30 trials**（分数式报告，如 19/30）；GFLOPs/action chunk 记账（270.2 vs 3603.6）＋倒数格式（chunks per TFLOP，13.3×）；仿真 3 任务 vs Diffusion Policy（Transport +16pp）；held-out episode 可解释性分析（重建物体与粗略运动） | GFLOPs/chunk 为标准报告列（§8.3）；真機 30 trials/任务；可解释性协议并入 §8.8 |
| **JEPA-WM 系统研究**（2512.24497） | 「组件×环境」矩阵消融（架构×目标×规划器）跨 8 环境（Maze/Wall/Push-T/Metaworld×2/Robocasa×2/DROID）；6 checkpoints ±std；多规划器配置（CEM-L2/GD/Adam/Nevergrad）含失败模式记录（梯度法 contact-rich 卡 local minima）；结论结构「findings → recommended recipe」 | A1–A15 按「组件×LocoMan 类别」矩阵组织；实验后写「findings → recipe」小节（论文第二贡献） |
| **GR00T 2**（GEAR 页/CoRL 2026） | 50 unseen tasks：zero-shot 40%（40/50 至少成功一次）→1-shot 71%→5-shot 95%（37/50 全成功），30 分钟 LoRA/单张 RTX 5090、每任务 <3min 数据；per-task post-training 图；**诚实标注输的地方**（Lightning「trails on 5 of 6 Dexter tasks, ties on the sixth」）；延遲最佳化量化（median −66–86%、2.9–7.2×；38ms RTX 5090/124ms Thor）；失败归因分析（DreamZero：失败多在影片生成端，Figure 16 生成-执行对齐）；多 benchmark 榜（RoboCasa365/RoboLab/RoboDojo/MolmoSpaces） | K-shot 协议（§8.3）；「诚实标注输的地方」写法（vs WB-WAM/GR00T 2 per-task 胜负表）；延遲 median＋p95；失败归因并入 §8.8 |
| **π0.5**（2504.16054） | 同任务多变体对比（π0.5 vs π0-FAST+Flow vs 不同训练量的 π0，如「盤子入水槽」≈91/55/41/19%）；资料量×成功率曲线；高层推理 7 条件消融 | A10 资料预算曲线采此格式；「训练量为自变量」的消融设计 |
| **DreamZero**（2602.15922） | 以**研究问题组织**（Q1 zero-shot？Q2 unseen tasks？Q3 cross-embodiment？）；task progress 分数（不仅二值成功率）；定性失败分析（生成误差 vs 动作预测） | 论文以研究问题格式组织（每节回答一个 Q）；task progress 为辅助指标 |
| **FiS**（NeurIPS 2025） | 频率协调消融（horizon 1,2,4,…,n：「S2 的理解能有效指导 S1 几步」）；仿真＋真機双报告（真機 68% vs π0 59%） | A11（H×f 网格）承此设计 |
| **Helix**（figure.ai） | 评测排除训练涉 items（**防 contamination**）；auto-labeling VLM 生成 hindsight 指令；zero-shot 评测上千 novel objects | 防 contamination 审计（LocoMan 任务-物体 split 检查）；novel object 泛化列入 unseen-task 轴 |

**这些做法的公因式**（= 我们的协议底线）：(i) 固定 trial 数＋permutation/随机化；(ii) 双指标（成功率＋过程指标）；(iii) best-of-two/失败案例诚实报告；(iv) 比较公平性局限明示；(v) 延遲与算力为一等指标；(vi) 失败归因分析；(vii) uncut rollout 视频作补充材料。

#### 8.11 严谨性与可复现性 checklist＋投稿策略（v0.5 新增）

**投稿事实（查证日期 2026-12-22；标注 [已查证]/[估算]）**：
- **RSS 2026** [已查证，已办：悉尼 2026/7/13–17]：≤8 页（不含参考文献，「ceiling not a floor」）；**double-blind**（自引风格违规、submission 含外部链接、图含实验室 logo 均可 desk reject）；主论文须 self-contained（expert 可验证 central claims）；补充材料（视频/证明，≤100MB zip）截止 = 论文截止后一周；一页 rebuttal；dual submission 红线；arXiv preprint 允许但匿名风险自担；**AI 生成文本：作者对全部内容负全责**。时程：abstract 1/23、全文 1/30、补充材料 2/6、rebuttal 3/27、接收 4/27。
- **RSS 2027** [CFP 2026-12-04 发布；会议已查证：雅典 2027/7/6–11]：**改为两阶段 shepherding 制**——extended abstract 先行、通过者获 shepherded「Extension Charter」再交全文；**接收论文将公开审稿人与 chair 姓名**（偏离传统双盲）；官方理由：「在预期 LLM 使用下保留人类参与和监督」；dual submission 措辞更严（**「与另一会场同时处于审稿状态——即使只重叠数天——即违规」**，投 RSS 前须先正式撤回他投）。全文 deadline 第三方估算 ~2027/4/17、Stage 1 时间说法不一——**以官方 CFP 为准**。
- **CoRL** [2026 已查证：deadline 2026/5/28、会议 Austin 2026/11/9–12]：initial submission 8 页、camera-ready 可加第 9 页回应审稿（PMLR 系）。**CoRL 2027** [估算]：deadline 未公布，第三方估算 ~2027/5/27–28、会议 ~2027/11/8–11。
- **ICLR 2027** [已查证]：abstract 2026/9/18、全文 2026/9/25、决定 2026/12/16——**本 cycle 已过**；会议 2027/4/26–30（加州）。下一窗口 ICLR 2028 [估算 ~2027/9 底]。
- **NeurIPS/ICML/AAAI/ECCV/ICCV/ICRA/IROS**：2027/2028 CFP 多未发布，行事历按历史周期模式 [估算]，CFP 发布后逐项复核。

**我们的执行标准（checklist）**：
1. **预注册**：A1–A15＋H1–H4＋RQ1–RQ3 判据（§8.15）的假設与成功判据在实验开始前写入 repo README（commit timestamp 存证）；exploratory 与 confirmatory 明确区分。
2. **统计协议**：真機 ≥20 trials/任务（严格二值，SONIC 式）或 30 trials/任务（LeWAM 式分数报告）；仿真类别子集 ≥100 trials、LocoMan 全量 720 trials；Wilson 95% CI；≥3 训练 seeds＋多 evaluation checkpoints 报 ±std（SONIC/JEPA-WM 惯例）；初始场景钉死为 LocoMan 每任务 20 场景。
3. **公平比较**：所有基线在 released harness 重跑（Track A 同数据）；引用分數与重跑分數分列；best-of-two 式报告明示；调参预算对各方法相等（同 GPU-hours、搜索空间公开）。
4. **可复现包**：代码＋checkpoints＋训练配置＋data manifest（Track B 外部资料逐项）＋仿真环境版本（Isaac Sim/MuJoCo/SONIC 1.1 精确版本）＋硬件描述（Jetson Thor/Orin NX/RTX 5090）＋LocoMan harness 版本锁定。
5. **补充材料计划**：uncut autonomous rollout 视频（GR00T 2/LocoMan 惯例）；能量 landscape 与区域距离图；P1–P4 的扩展证明；ablation 原始数据表。
6. **double-blind 合规**（投 RSS 时）：submission 无外部链接、自引中性化（"In previous work…"）、图无 logo；arXiv 发布时机决策（在审期间发布 = 接受匿名风险）。
7. **AI 辅助治理**（RSS 明文政策）：本提案由 AI 辅助起草；**最终论文作者对全部内容负全责**——所有引用、数字、开源状态（尤其 GR00T 2 权重、LocoMan-All 发布等快速变化项）提交前须人工独立复核。
8. **Limitations 节预写**（§8.12 直接转写）：sim-to-real gap、encoder 域差、LGF 外推、单平台（G1）、算力预算、时效性主张。

**投稿策略与会场组合（v0.6 修订：覆盖 A 级/顶会）**

提案人希望尝试 A 级/顶会（NeurIPS、ICLR、ICML、AAAI、ECCV、ICCV 等）。v0.5 的「主目标 CoRL 2027」经时程核验过于乐观（CoRL 2027 deadline 估算 ~2027/5 底 = M4–5，当时只有仿真初步结果），修订如下。前提假设：**项目 2027 年 1 月启动（M1 = 2027/1）**，若提前/延后启动，整个行事历平移。

**会场适配 × 行事历矩阵**（★ = 推荐，◎ = 备选，△ = 高风险/不推荐，✗ = 放弃本 cycle）：

| 会场 [deadline 依据] | 预计窗口 → 里程碑 | 与 JAGUAR 适配 | 判定 |
|---|---|---|---|
| RSS 2027 [已查证会议 2027/7/6–11；两阶段制；Stage 2 估算 ~2027/4/17、Stage 1 说法不一] | Stage 1 ~2026/12–2027/1 → M0–1；Stage 2 ~2027/4 → M3–4 | 项目刚启动无结果；即使 Stage 1 开放也只够 extended abstract | ✗（除非 Stage 1 仍开放且投 ongoing-work 摘要） |
| IROS 2027 [估算 ~2027/3]／ICCV 2027 [估算 ~2027/3] | M3 | 太早；ICCV 为视觉会场、系统论文不适配 | ✗ |
| CoRL 2027 [估算 ~2027/5/27–28；会议 ~2027/11] | M4–5 | M5–6 首次全量评测勉强赶上；仅仿真无真機、风险高 | △ 仅当 M3–5 大幅提前 |
| NeurIPS 2027 [估算 ~2027/5 中] | M4–5 | 与 CoRL 同窗口；ML A 级但仅仿真内容偏薄 | △ 高风险备选 |
| CoRL 2027 LBR [时程依官方，历史约夏季] | M7–8 | 初步结果（A1–A3＋首次 720 trials）＋benchmark 贡献；非 archival、与主投不冲突 | ◎ checkpoint |
| AAAI 2028 [估算 ~2027/8 中] | M7–8 | 仿真＋A1–A15 大部分完成；「world model＋goal-conditioned planning」通用 AI 框架 | ◎ **主链第一站** |
| ICLR 2028 [估算 ~2027/9 底；ICLR 2027 已过 2026/9/25] | M8–9 | **学习线最适配**：JEPA 表徵学习＋systematic recipe（JEPA-WM 血统常出现于 ICLR）；仿真＋真機第一波 | ◎ 激进替代 |
| ICRA 2028 [估算 ~2027/9] | M9 | 单盲、机器人系统框架；与 ICLR 2028 同窗口（二选一） | △ 备选 |
| RSS 2028 [估算 Stage 1 ~2027/12、全文 ~2028/4、会议 ~2028/7；两阶段制] | M12–19 | **完整故事**（720 trials＋真機＋A1–A15＋排行榜），匹配 M11–12 写作期 | ★ **主链第二站** |
| ICML 2028 [估算 ~2028/1 底] | M13 | 与 RSS 2028 Stage 1 同窗口，且 RSS 条款「重疊數天即違規」→ 实质互斥；若强调 scaling/recipe 分析（A9、findings→recipe）选 ICML | ◎ 备选（与 RSS 二选一） |
| ECCV 2028 [估算 ~2028/3 初] | M15 | 需拆出「JEPA dense features」表徵论文——贡献被 split | △ 不推荐 |
| CoRL 2028 [估算 ~2028/5]／NeurIPS 2028 [估算 ~2028/5]／IROS 2028 [估算 ~2028/3]／RSS 2029 | M15+ | 兜底 | 兜底 |

**推荐组合（sequential chain，两条路线二选一）**：
- **主链（推荐——两个连续窗口都留得住）：AAAI 2028（~2027/8，M7–8）→ RSS 2028（Stage 1 估算 ~2027/12，M12）**。AAAI 投仿真＋ablation；其决定 ~2027/11 在 RSS Stage 1 之前——被拒则来得及补真機结果修稿转投 RSS；接收则 RSS 2028 投完整系统故事（或直接扩展期刊/CoRL）。两窗口审稿期不重叠，符合 RSS「重疊數天即違規」条款。
- **激进替代（单发赌注）：ICLR 2028（~2027/9，M8–9）**。JEPA recipe 框架最适配，但决定 ~2028/1 底——届时 RSS 2028 Stage 1（~2027/12）已过、ICML 2028（~2028/1）与 ICLR 审稿期重叠（dual submission 违规）。**被拒则下一站直接跳 CoRL 2028/RSS 2029**。仅当团队想优先 ML 会场、且接受单发风险时选此路线。
- **checkpoint 线（不占主投）：CoRL 2027 LBR（~2027 夏）＋ LocoMan-Base 排行榜＋开源代码/技术报告**—— early 建立学术声誉；LBR 通常非 archival（依当年政策核实）。
- **ECCV/ICCV 诚实评估**：JAGUAR 是机器人系统＋ planning 方法论文，与视觉会场评审文化不适配（且 ECCV 在 CCF 目录为 B 级）；唯一可行角度是拆出「JEPA dense features/影片表徵学习 for robot planning」独立表徵论文——贡献被 split、主线被稀释，**不推荐**。

**合规红线与匿名策略**：
- **平行投稿禁止**：RSS 2027 FAQ 明文「Having the same core work under review at RSS and another venue simultaneously—even for a brief overlap of a few days—is a violation…must officially withdraw your submission from the other conference before submitting it to RSS」；NeurIPS/ICLR/ICML 亦有 dual submission 政策（历史惯例）。→ **每个窗口只投一个主会场**，被拒修订后转下一窗口。
- **RSS 两阶段新流程的影响**：「先投 extended abstract、review 期间发展」成为合法路径——未来 cycle 若 Stage 1 够早，「仿真初步结果＋摘要」策略值得考虑；**接收论文将公开审稿人/chair 姓名**，双盲合规要求可能变化——投稿时复核。
- **arXiv 时机**：决定前不挂论文 PDF 上 arXiv（RSS 明文匿名风险自担；ICLR/NeurIPS 明文允许但 review 期间曝光仍有风险）；代码、排行榜结果、非论文形态技术报告可早发。
- **AI 辅助文本**：RSS 2027 官方对两阶段制的说明即点名「preserve human involvement and oversight, despite the expected use of LLMs」；政策上作者对 AI 生成文本负全责——本提案由 AI 辅助起草，最终论文所有内容须人工复核（checklist 第 7 条）。

#### 8.12 Threats to validity（v0.5 预写，供论文 limitations 节转写）

**内部效度**
- 基线重跑漂移（其内部协议 vs released harness）→ 引用/重跑分数分列＋差异来源标注（协议/split/硬件）。
- 超参调优不对称（我们更熟悉 JAGUAR）→ 等调参预算＋搜索空间公开＋开源包邀请第三方复现。
- 仿真-真機 gap → 双报告（LocoMan 仿真协议＋真機子集）；sim-to-real gap 为显式指标（§8.5）。
- 我们代码的 bug vs 方法真实能力 → 开源＋replay 支持（LocoMan harness）＋可第三方验证。

**构思效度（construct validity）**
- 成功判据过松/过紧 → LocoMan 自动计分（含 partial credit）与 SONIC 严格二值**双标准分列**。
- task progress vs 二值成功率误导 → 两者都报（DreamZero 格式）。
- LocoMan-Base（36 任務）或不能代表全 121 → 结论限定 split；All 发布后补跑并复核类别结论。
- 能量函数作为「成功判据」可能被 hack（策略学会降能量而不完成任务）→ verify-repair 迴路＋真機严格二值成功率为最终裁决；**系统缓解 = §8.13 SVP（M4 能量-现实校準＋M5 负对照＋M3 真实观测锚定）**。

**外部效度**
- 单平台（G1）→ 泛化边界明示；可选扩展：H1-2 或 YAM 臂子集实验。
- 3DGS 场景池分布 → unseen-task 轴用 LocoMan 新物体/新目标组合协议。
- 时效性主张（GR00T 2 权重、LocoMan-All、V-JEPA 2.1 权重渠道）→ M11 复查＋版本锁定。

**统计结论效度**
- 多重比较（14 个 ablation × 多类别）→ 预注册区分 confirmatory vs exploratory；exploratory 结果不作强结论。
- 真機小样本（20–30 trials/任务）→ CI 宽度报告；**<5pt 的差异不做过度解读**（明文写入论文）。
- 多种子成本 → 3 seeds＋多 checkpoint ±std 为妥协方案（SONIC/JEPA-WM 惯例）。

#### 8.13 Subgoal latent 有效性驗證協議（SVP：Subgoal Validity Protocol，v0.8 新增）

**問題**：提案人質疑——「LGF 目標都是 latent 空間合成的，怎麼驗證它們有效、不是幻覺？」這是我們路線**獨有的新问题**：V-JEPA 2-AC 用人工給定的影像 goal、π0.7 用生成影像（可目視檢查）、WB-WAM 無 goal——它們都不需要驗證「合成的目標」；**只有目標在 latent 空間合成的路線（LGF）必須系統性回答這個問題**。且有 inherent 循環性風險：LGF 生成目標（trained on achieved latents）、Verify–Repair 用 J1 predictor 能量驗證（trained on real transitions）、距離計算用 V-JEPA encoder——三者皆為學習模型，若共享失敗模式，驗證會自我確認。§8.12 已把「能量函數可能被 hack」列為構念效度威胁；SVP 是它的系統性答案。

**有效性定義**——subgoal latent g 對狀態 z 中的 sub-task s 有效，当且仅当同時滿足五條：

- **V1 manifold 有效**：g 是某個真實可達成狀態的 latent（ε-邻近；encoder 端、資料錨定）；
- **V2 語義有效**：g 所指示的狀態 satisfies sub-task s（以 NN 真實影像的人工/偵測器判斷、或 demo 匹配为准）；
- **V3 可達**：存在 System 0 可行動作序列使 z → g（predictor 能量＋真實 rollout 双重确认）；
- **V4  progresivo（進步性）**：沿 g 執行時，**真實觀測上**的 to-g 距離下降、且與任務進度相关；
- **V5 非退化**：不可平凡满足（goal ≠ 當前狀態），且 condition-sensitive（改 s 會改 g）。

**外部錨點層級**（破循環性，由強而弱）：
1. **真機嚴格二值成功率**（最终裁決；昂貴、稀疏）；
2. **真實觀測→encoder 距離**：V-JEPA 訓練於海量網路影片、**非我們的机器人資料**——與 LGF/predictor 的訓練分佈部分独立（注意：是「部分」不是「绝对」，見 honestly 边界）；cheap、dense；
3. **人工對 NN 真實影像的判斷**（人類知覺、非任何模型；抽樣制）；
4. **跨模型家族一致性**（VLM 对 final frame 的判斷 vs 能量預測；DINOv3 vs V-JEPA 距離一致性——**disagreement 是金礦**：定位世界模型哪里錯）；
5. **负对照**（model-agnostic：若系統與指標對假目標表現「錯誤」、指標才有判別力）。

**指標套件**（記号：B = held-out achieved-state latent bank；{g^(j)}_{j=1..J} = LGF 对 (z, s) 的 J 個採樣）：

| # | 指標 | 定義 | 驗證 | 成本 |
|---|---|---|---|---|
| M1 | Manifold NN 距離＋Fréchet latent 距離 | d_NN(g) = min_{z*∈B} ‖g − z*‖（区域对齐）；與 real-to-real NN 距離分佈对比（閾值 τ = 真實分佈 95th percentile）；FLD = {g} 與 B 的 Fréchet 距離（latent 版 FID） | V1 | 低（latent 空間、每 episode） |
| M2 | Demo 匹配率 | 對有已知拆解的 held-out demo：g 与实际终態 z* 的 region-wise 距離，対比同一 sub-task 的 **between-demo variability σ_demo**；报「within-1σ rate」——生成目標应与「一個真實 demo 的目标」一样典型 | V1+V2 | 低 |
| M3 | **Goal-following success（GFS）** | 閉環朝 g 執行；**reached** iff ‖E(真实结束帧) − g‖ ≤ τ_reach（**encoder 算在真實觀測上——錨點 #2**）；**satisfied** iff sub-task 判据成立（偵測器/人工/VLM 对 final frame）；GFS-reach 与 GFS-satisfy **分开报** | V3+V4 | 高（真實 rollout；每 checkpoint 抽樣 50–100 goals） |
| M4 | 能量-現實校準 | 收集 (predictor 能量, 真實 reached-or-not) 對 → reliability diagram＋ECE；校準漂移 → 重校準或收紧 fallback 閾值 | 循環性监控 | 中（週期性） |
| M5 | **负对照判別力** | (a) shuffled goal（換 sub-task 的目標）：GFS 应跌回 chance；(b) 扰动 dose-response：GFS 随扰动幅度 graceful 退化（陡→目標承載精确資訊；平→目標只是寬鬆提示）；(c) 當前狀態目標：应無進度；指標判別力 = valid vs control 的分離 AUC【目標 ≥0.9】 | V5＋指標自驗證 | 中 |
| M6 | 多樣性/覆盖 | B 被 {g} 的 reverse-NN 覆盖（bank 中有多少比例的項有生成目標在 ε 内）；分佈 spread；mode collapse 警报 | V5（非退化） | 低 |
| M7 | 條件敏感度 | text edit test（「pick up the cup」→「pick up the bowl」）：目標区域是否移動到被 edited 名詞的 grounding 区域 | V2+V5 | 低 |
| M8 | 進度曲線 | 真實觀測上的 to-g 距離軌跡；stall rate；距離下降与任務進度的 Spearman 相关 | V4 | 低（rollout 时顺带记录） |

**两个必须讲清的区分**：
- **Reached ≠ satisfied**：站在杯子旁（cup 区域 latent 變化）≠ 抓起杯子。所以 M3 分开报 reach 与 satisfy；satisfy 判据用 real-world 标准（LocoMan auto-detector/人工/VLM final-frame），**不用能量**。
- **有效 ≠ 充分**：subgoal 有效是任務成功的必要非充分条件。失敗歸因拆成兩個率：「goal-reaching rate」×「goal-reached⇒task-success rate」——前者低＝目標無效/不可達；後者低＝任務拆解錯。這個拆解本身就是驗證工具。

**Online/offline 分層**：
- **Online（每 episode、predictor-free）**：M1＋M6＋M7——生成目標 off-manifold/塌縮/條件不敏感時，**執行前**就触發修復或 fallback（喂进 §4.8 的 Verify–Repair 狀態機，但现在多了 encoder 端檢查、降低循環性）；
- **Offline（每 checkpoint）**：M3＋M5 深度审计（抽樣 50–100 goals）；M4 週期性校準；M2/M8 統計汇总。

**指標自對抗紀律**（方法論核心）：驗證必須對自己的指標 adversarial——不是「用了 M1–M8」就算數，還要**量指標本身的判別力**（M5：它們会不会標出无效目標？valid vs control AUC ≥0.9【目標】为过線）。無判別力的指標降级为 diagnostic tool 并诚实报告。

**与 fallback 链的联动**：SVP 結果校準 LGF 不確定度閾值——M1/M6 online 檢查失败率高 = LGF 外推失效，fallback 链（LGF → 檢索 → 像素生成）应提前触发；**檢索/像素生成的目標同樣过 M3/M5 审计（不豁免驗證）**。

**實驗與證據链**：
- 所有 LocoMan runs 記錄 M1/M6/M7/M8（cheap、per-episode）；
- **A5 加 validity 欄**：M1/M2/M3 对比 LGF vs oracle vs 像素生成 vs 檢索——**若 LGF 目標的 GFS 低於像素生成目標，N1「更好的方法」主张被证伪**（预注册的 falsification 判据）；
- A13 按鏈位置記錄 SVP（链前段/後段的目標有效性可能系统不同）；
- **A14（新增，§8.7）**：SVP-as-filter ablation——(a) 全執行 LGF 目標 vs (b) 只執行通過 SVP online 過濾（M1＋M6＋M7）的目標：驗證机器是否**提升**成功率（而非只描述）；(b) 不優於 (a) → SVP 降级为 diagnostic tool（诚实报告）；
- 人工 spot-check 协议：50 goals × 3 annotators 判斷「NN 真實影像是否 satisfy sub-task」，报一致率（Cohen's κ）——錨點 #3 的量化。

**Honest 边界**：(i) V-JEPA encoder 與 LGF 訓練分佈**并非完全独立**（LGF 訓練目標也是它編碼的產物）——錨點 #2 的独立性是「部分」，這就是錨點 #1（真機）必须存在的原因；(ii) M3 的 satisfy 判据依赖偵測器/人工品質，以 κ 报告；(iii) SVP 有真實計算成本，以 online-cheap/offline-deep 分層控制。

**与 Stage V 的关系（v0.9）**：SVP 是「指標套件」（V1–V5 定義、M1–M8）；§8.14 Stage V 把这些指標組織成「**第一實驗階段＋Hard gate＋失败决策树**」的實驗计划。提案人要求：Stage V 不通過，其余实验免谈。

#### 8.14 Stage V：Subgoal Latent 有效性 Gate 實驗（v0.9 新增——第一實驗階段、Hard Gate）

**定位（提案人要求）**：實驗计划的**第一個 stage** 就是驗證「LGF 生成的 subgoal latents 有效」。這個 stage 不成立，其他全部免談——A1–A14、720-trial 全量评测、真機实验全部暂停，走下方失败决策树。Stage V 是后续所有实验的门票。

**波次设计**（关键观察：LGF 訓練只需要凍結 encoder＋LocoMan achieved states＋語言標註——皆為公開資料、**不需机器人**，所以 preliminary LGF 可在 M2 就训出来，让 Stage V 先于 J1 跑第一波）：

- **Wave 1（M3–4，不需 J1；gate G1）**：V.0 基建驗證（僅限可選 diagnostic）→ V.1 分佈级检查＋**V.1b reference 级检查（R1–R4，主审计，v0.10/v0.11）** → V.2 人類审计（僅 OOD 子集＋切分 QC；decode-to-image 依提案人 JEPA 初衷論點降级為可選 diagnostic）。**早期 kill switch**：goal 连 reference 都對不上，就不必投資 J2。
- **Wave 2（M5–6，需 J1；gate G2）**：V.3 功能性检查（GFS＋sim-render）→ V.4 校準。
- **Gate 逻辑**：G1 不过 → 诊断＋修复或 Pivot；G1 过、G2 不过 → J2/主线暂停、走决策树；两者都过 → A1–A14 全量计划开跑。

**V.0 視覺化基建驗證（含提案人點子的 formalize）**：

- **v0.10 起主审计换成提案人的新想法（reference latents，见 §7.2 RAG＋下方 V.1b）**：Stage S 前处理给 sub-task 边界**正確 reference latents z*_i**——驗證变成「LGF goal vs reference latent」的直接比较，**不需影像重建**。提案人判断正确：把 latent 解码成影像来验证会重新引入 JEPA 明确拒绝的像素重建（违背初衷）。
- 提案人 v0.9 的原始點子（decode-to-image：把 goal latent 解碼成影像、人看是否對應 subgoal，如「蘋果放進藍籃子」）**降级為可選人类-facing diagnostic**（非 gating）：部分 reviewer/利害關係人偏好视觉证据，可当沟通工具；若使用，必须先过 V.0a decoder 驗證。
- **但有一个必须先过的坑：decoder 本身要驗證**。JEPA latents 本来就不为像素重建而设计（这正是 JEPA 的卖点），解碼器是新模型、有自己的误差——decoder 烂会让好 goal 看起来烂，审计就变成在量 decoder 的错。所以：
  - **V.0a decoder 重建验证**：在 held-out 真實 achieved states 上，decoder 从真实 latent 重建真实影像的保真度（LPIPS/FID）；加 2AFC 人类测试（「哪张是真实的？」重建 vs 真实）——人类准确率 ≤60%【目標】才允许用该 decoder 做审计。门槛在 pilot 中校准后预注册。
  - **V.0b NN 检索展示（grounding 交叉检查，无需 decoder）**：对每个 goal，从 achieved-state bank 取最近邻**真实影像**展示——「这个 goal 最像哪个真实场景？」真实像素、零新模型；与 decode 判断交叉对比（一致性 ≥85%【目標】），分歧的 goal 单独人工复判。
- v0.10 后的审计层级：**主审计＝reference 级（V.1b R1–R3，量化、免人类、无重建）**；人类-facing＝NN 真实影像展示（V.0b，真实像素、检索非生成、不违背 JEPA）＋Wave 2 sim-render（端到端真实性）；decode-to-image＝可選 diagnostic（可沟通但非 gating，若用须过 V.0a）。

**V.1 分佈级检查（cheap、每 episode、Wave 1）**：M1（manifold NN＋FLD）、M2（demo 匹配）、M6（多樣性/覆盖）、M7（條件敏感）。预注册门槛【目標，pilot 校准后锁定】：≥90% 生成目标 d_NN ≤ τ_95（real-to-real 95th percentile）；FLD ≤ 1.5× real-to-real FLD；M2 within-1σ rate ≥70%；M6 bank 覆盖 ≥80%；M7 区域移位正确率 ≥90%。

**V.1b Reference 级检查（v0.10 新增，Wave 1 主审计；提案人 reference-latent 想法的量化）**——用 Stage S held-out 切分数据的正確 reference z*_i：
- **R1 reference 距离率**：LGF goal 与 held-out reference z*_i 的 region-aware 距离落在 within-1σ_demo 内的比例（σ_demo＝同 sub-task 类型 reference 间的变异性）。门槛 ≥70%【目標】。
- **R2 rank test**：true reference 在 J 個 LGF 采样中按 region-aware 相似度排 top-1 的比例（J=8 时随机基线 12.5%）。门槛 ≥50%【目標】。
- **R3 对比可分性**：LGF embedding 对 reference 结构的 InfoNCE 准确率（positives＝同 sub-task reference、negatives＝其他 sub-task reference）。门槛 ≥80%【目標】。
- **R4 Discriminator AUC（v0.11 新增，提案人想法）**：RAG-5 的条件式 discriminator D 在 **held-out** real vs generated goal latents 上的 AUC——目标 ≤0.65【目標】（≈不可区分）；AUC → 1.0＝生成分佈可被识别为假。**交叉检查纪律**：D-AUC 与 R1/R2 不一致时（D 说「真」但 reference 距离差）→ D 可能学了捷径，先查再下结论（自对抗纪律扩展到指标间互验）。
R1–R4 是**量化、免人类、无重建**的主审计——直接回答提案人「生成的 goal 对不对」，且完全在 JEPA 表征空间内（不违背初衷）。

**V.2 人類审计（Wave 1；v0.10 范围收窄——主审计已移至 V.1b reference 级）**：
- **范围收窄到两个没有 reference 的场景**：(i) OOD/novel 子集（LGF 外推弱、无 reference 可用）——每 checkpoint 抽 50 goals，3 annotators 判断「NN 真实影像是否 satisfy subgoal」（NN 展示＝真实影像、非重建、不违背 JEPA）；(ii) Stage S 切分 QC（边界 P/R 人工复核，κ≥0.7【目標】）。
- 原全量人類审计（1,800 goals 双审计）**由 V.1b R1–R3 取代**（量化、免人类、无重建）——人力只花在 reference 覆盖不到的地方。
- 原 decode-to-image 审计：降级為可選 diagnostic（见 V.0），非 gating。
- **负对照保留（判别力检查）**：shuffled goal 的 NN 影像，人类 satisfaction 应 ≤30%【目標】——若人类对假目标也说「对」，审计失效。
- VLM 代理：OOD 子集大规模筛查，报 VLM-人类一致率（≥80%【目標】），不替代人类审计。

**V.3 功能性检查（Wave 2，需 J1）**：
- M3 GFS：闭环朝 g 执行；reached 用真实结束帧（仿真阶段＝Isaac Sim 渲染帧）的 encoder 距离；satisfied 用 LocoMan auto-detector/人工。门槛【目標】：GFS-reach ≥70% 且与 oracle-goal GFS-reach 差距 ≤10pt；GFS-satisfy ≥60%。
- **Sim-render 审计（比 decode 更忠实的视觉检查，Wave 2 主力）**：不是解码 latent，而是**让真实规划器在仿真里朝 g 执行、渲染最终真实帧**，人/VLM 判 satisfy——走完整管线（LGF→J1→J0→仿真），把「goal 看起来对」升级成「朝这个 goal 做出来的结果对」。与 V.2 的 decode/NN 审计交叉对比。
- M5 负对照（判别力 AUC ≥0.9【目標】）＋ dose-response（扰动幅度 vs GFS 下降的 Spearman ≤ −0.7【目標】）；M8 进度曲线（stall rate、与任务进度相关）。

**V.4 校準（Wave 2）**：M4 能量-现实 reliability diagram＋ECE ≤0.1【目標】；漂移 → predictor 重校准或收紧 fallback 阈值，重测后才算 G2 过。

**Gate 决策树（失败怎么办，预注册）**：
- **G1 失败（Wave 1）**：
  - V.1 manifold/FLD 失败 → LGF mode collapse 或 OOD：检查训练分佈/多样性正则，重训 LGF；
  - V.1b R1（reference 距离率）持续低 → **先查 Stage S 切分品质（边界 P/R/κ），再查 RAG 训练**（reference 采样/增广/对比权重）；R3 低 → RAG-2 对比权重不足；
  - V.1b 过、V.2（OOD 人类审计）失败 → 语义错位集中在新颖场景（LGF 外推弱，已知）：fallback 链权重上调、修 grounding；
  - V.0 decoder 失败（仅当使用 decode diagnostic）→ 审计基建问题（非 LGF 问题）：换 decoder，重跑；
  - 修复后仍失败 → **Pivot 决策点**：转检索/像素 goal 路线（H2 重定位）；J1 用 oracle goals 继续验证（contingency）；**主线 N1「latent goal 合成」主张暂停**——对「其他都免谈」的忠实执行：主系统故事停摆。
- **G2 失败（Wave 2）**：
  - V.3 GFS 失败但 V.2 过 → 「看起来对、做不到」：goal 语义 vs 执行脱节，或 predictor 不可靠 → 先跑 M4 校准分离原因；
  - V.4 校准失败 → predictor 重校准（Stage C 回炉），重测 V.3；
  - 同 Pivot 决策点。
- **Contingency 的诚实说明**：「J1 用 oracle goals 继续」不是为了绕过硬 gate，而是为了**区分「LGF 失败」与「J1 规划失败」两个假设**——如果连 oracle goals 都规划不好，问题在 J1 不在 LGF，这个归因对论文和后续投入都重要。主故事线（N1）仍然停摆，符合提案人的 gate 意图。

**时间线嵌入**：见 §11（M1–2 preliminary LGF＋V.0 pilot＋预注册；M3–4 Wave 1＋G1；M5–6 Wave 2＋G2，G2 过才开始全量评测；M7–8 以 G2 已过为前提）。

**成本**：V.1/V.2 主要是标注成本（~1,800 goals × 3 annotators × 2 审计 ≈ 万级判断，VLM 初筛＋人类复核可压到千级）；V.3 是仿真 rollout 成本（每 checkpoint 50–100 goals）；decoder 训练一次（小模型）。相对 A1–A14 全计划，Stage V 预算 <15%【估算】，但它是所有后续实验的门票——这个比例划算。

### 8.15 研究問題與預注册實驗：三个能力目標（v0.15 新增）

本节把提案人的三个研究方向从「文獻調研判定」升级为「**实验验证并做到**」的能力目標：

- **RQ1（scaling）**：scaling law 在 JEPA 中行不行——行为何行、不行为何不行，都要有依据；
- **RQ2（多模态统一）**：视觉、语言、动作在**同一 latent space 相互促进学习**；
- **RQ3（zero-shot）**：通过语言理解**从未训练过的任务**并在物理世界完成它。

三者复用既有基建（Stage S reference bank、Stage C predictor 訓練、§8.13 SVP、§8.14 Stage V gate、
§8.7 ablation 協議、LocoMan harness），不新建平行系統。**執行優先級【估計，資源現實】**：
RQ3 held-out 協議先行（最便宜——harness/bank/VLM 命名已就緒、novelty gap 最強：人形 composition ≤5% 未證）
→ RQ2 因子消融（中等成本、L4 空白）→ RQ1 scaling study（**多维**：模型×資料量×資料來源/dataset；主网格 400–700＋dataset 軸 ~250–450 GPU-hours【估計】、週級）。
此次序对应 IMPLEMENTATION_PLAN Phase 12（P12.6–P12.8）的 RQ 臂次序建議。

#### 8.15.1 RQ1：JEPA 的 scaling law 行不行？

**（a）能力目標（「做到」的分层定义）**

「行」不是单一命题——scaling 是**多维**的：模型大小只是其中一轴（提案人指令 2026-12-24：
「Scaling不只是模型大小還有不同的dataset以及data的量」）。拆成四个可验收刻面（facets）：

1. **刻面 1——power-law 成立（多维）**：在机器人域（action-conditioned、人形 loco-manipulation
   latents）上，Stage C predictor 的 loss 對 (模型規模 N, 資料量 D_qty, 資料來源/多樣性 D_src,
   預測 horizon K, ensemble M, 算力 C) 是否存在可拟合的 power law；**模型規模與資料（量＋來源）
   為共同主軸**，非只有 N。验收＝拟合 R² 与 MAPE 达报告标准＋**外推验证**（用小規模网格拟合、
   预测大規模档位，实测落在预测区间内）。
2. **刻面 2——系数可迁移（跨域＋跨 dataset）**：两个迁移问题——(i) LeVJEPA
   （arXiv:2612.06223 [極新——camera-ready 前复核 v-number]）的 compute-optimal 系数（模型重、
   資料輕）在人形域是否复现或系统性偏离；(ii) **cross-dataset**：不同 dataset（模拟器域
   IsaacSim vs MuJoCo、合成 vs 人類影片、embodiment）拟合出的 law 指数是否一致（universal
   law）还是 domain-specific 系数——偏离/不一致本身即是结果。
3. **刻面 3——閉環傳導**：predictor 規模增益是否传导到 36-task 成功率（对照 Track A 同 split
   重跑的 WB-WAM 基線；現記分 SOTA 62.95% 是全 121 任務协议的參考線、**不可直接互比**，§8.2 誠實備註）。
4. **刻面 4——資料效率分解（量 vs 多樣性）**：固定 demo 預算下，任務/環境/物體多樣性與原始
   數量的邊際報酬分解（2410.18647 协议）——回答「資料量」該以什麼單位計
   （demos？tasks？environments？hours？），並檢驗「多樣性 > demo 數量」在人形域是否成立。

**（b）为什么行／为何不行（机制分析，证据锚定）**

行（表徵/預測 loss 層——已实证）：
- LeVJEPA（arXiv:2612.06223 [極新]）：第一篇系統性 JEPA scaling law 論文——encoder 5.5M–1.01B、
  ~170,000 小時影片，導出兩條 power law（收斂訓練＋nominal one-pass）；test loss 對下游
  （影像辨識/影片理解/機器人 LIBERO probe）強相關；compute-optimal 偏向**模型大、資料少**：
  ℓ*-E ∝ C^-0.176、N* ∝ C^0.699、T* ∝ C^0.342（對照 Chinchilla 約 ~0.5/0.5）；fresh-data 極限
  T* ∝ N*^0.489、主 law T* ∝ N*^0.812；拟合 MAPE 0.66%（参考基准，非我们门槛）。
- V-JEPA 2（arXiv:2506.09985）：encoder 300M→1B（ViT-L→ViT-g）六任務平均 +1.5pp；資料 2M→22M videos
  持續增益（離散 ablation、非拟合 law）。I-JEPA（arXiv:2301.08243）Table 5 同向。
- TD-MPC2（arXiv:2310.16828）：decoder-free 世界模型 1M→317M 參數、80 任務分數 16.0→70.6
  （≈log-linear、未飽和）；317M 僅 33 GPU-days（RTX 3090）——規模化不需要集群。
- 世界模型/策略側（arXiv:2411.04434, ICML 2025）：embodied pre-training 存在 Kaplan 型 power law
  （WM-Token-256：N_opt∝C^0.49/D_opt∝C^0.51；WM-Token-540：0.62/0.37；BC-CNN：0.66/0.34），
  且 **894M 外推驗證成功**——我們的 fit 方法論直接照此。
- 結構同構佐證：StageWAM（arXiv:2608.10780 [極新]）凍結 V-JEPA2 encoder＋可訓練 JEPA predictor
  在 RoboTwin 2.0 達 90.25%（clean 91.42/rand 89.08），移除 JEPA 分支掉最多（87.23%）——
  與 JAGUAR「凍結 latents＋訓練 predictor」同構。
- 機制：latent prediction 避開像素級 noise floor、容量花在語義；SSL 文獻中表徵品質對規模的邊際報酬多為正。

谨慎（為何可能不行——全部有量化或文献依据）：
- **collapse 取決於模型/資料比值**（arXiv:2209.15007：非对比方法模型相对資料過小會部分 dimensional collapse；
  PCA 奇异值 AUC 可度量且與下游性能線性相關 R²=0.950；arXiv:2110.09348：InfoNCE 低秩投影機偏置）。
  LeVJEPA 的 fresh-data T*∝N*^0.489 恰是「模型必須 grow faster than data」的反面印證。
- **EMA teacher×規模的定量交互＝文獻空白**：LeVJEPA 用 EMA 但未做 decay×模型規模 ablation [uncertain]。
- **域遷移未驗證**：LeVJEPA 系数来自網路影片域（egocentric/人類影片）；人形本體感覺＋全身動力学的
  latents 統計不同——law 可能不成立。**這正是我們的 scaling study 機會：否定了也是結果。**
- **視覺品質≠控制成功**（arXiv:2510.18135 World-in-World）：loss 下降不必等於任務成功；
  同文警告後訓練（action-observation 資料）scaling 比升級預訓練生成器更有效。
- **規模本身不保證**：TD-MPC 前代（無 ensemble/保守設計）多任務隨規模變差（19→~7）——需要演算法配套
  （對應我們的 N3 風險項/A3）。
- CLIP 系瓶頸效應（arXiv:2212.07143）：小模型加資料不加 samples-seen → 性能不變甚至退化。
- 機器人域 JEPA 失敗案例的系統性研究：**未找到公開論文** [gap]。

**（c）實驗設計**

前提槓桿：凍結 V-JEPA 2 encoder（d=1024、P=256@256px）→ **latents 預計算快取**
（disk 6.5TB 綽綽有餘：每百萬幀原始 fp16 ~0.5TB、可壓到 <0.2TB）；訓練時只跑 predictor——
這是能做 scaled study 而不需集群的關鍵。

| 軸 | 档位 | 依据 |
|---|---|---|
| **predictor 規模（共同主軸①：模型維）** | ~10M/50M/150M/300M/500M 五檔；兩階段協議：先固定資料與步數測 L(N,D)、再固定 FLOPs 重跑拟合 compute-optimal | 2612.06223 兩條 law 設計；2411.04434 Frontier/Parametric fit 方法 |
| **資料量 D_qty（共同主軸②：資料維）** | 10%/30%/100% 三檔，**同時記錄絕對單位**（episodes/frames/hours——「量」的單位本身是刻面 4 的受試物）；**任務數 vs 每任務 demos 兩條線都掃** | arXiv:2410.18647：環境/物體多樣性 > demo 數量（多樣化 env-object pairs → 新場景 ~90%） |
| **資料來源/dataset 軸 D_src（v0.15 修訂新增，提案人指令）** | **D1** LocoMan-IsaacSim（主——現有基建）；**D2** LocoMan-MuJoCo（`sonic_six_mujoco_left`：4,549 eps/2.57M frames/35 tasks/50fps——同任務套件隔离模拟器/域 shift；**schema 已查證（2026-12-24 parent curl 實測）**：state 43-dim 切片／eef_state／video key `observation.images.head_camera_left`／LeRobot v2.1 佈局與 isaacsim_left 完全一致 → R6 adapter 直接复用；parquet 欄位與影片解碼實測下載後跟進）；**D3**＋人類影片（Human-1M-100K，經 Stage B——A8 共享基建；資料來源 shift，無 proprio/action → latent action proxy）；**D4** cross-embodiment（DROID/OXE 子集——stretch：需 mapping layer，誠實标注） | 跨 dataset 系数迁移（刻面 2）；RT-X 正遷移（+50%/3×）與 World-in-World 域警告都指向「dataset 是 scaling 維」 |
| 凍結 encoder 規模 | V-JEPA 1 公開 checkpoint（ViT-L/16、ViT-H/14、ViT-g/16）＋V-JEPA 2 ViT-g，4 檔；測上游表徵品質是否改變 law 截距/指數 | I-JEPA Table 5、V-JEPA 2 ablation；注意 latents 維度不同→統一 projection-to-1024、projection 計入計算 |
| 預測 horizon | K=1/4/8/16 幀 | H-JEPA 多時間尺度論證；2510.18135 可控性發現 |
| ensemble M | 2/4/8；測風險能量校準隨規模的變化 | JAGUAR 特有（空間分解風險能量），無文獻先例→novelty；呼應 A3 |

固定協議：同一 train/val/test 分割、同一 latents 快取、同一 optimizer/LR schedule、每配置 ≥3 seeds；
C 軸＝predictor FLOPs（6ND 近似）＋實測 GPU-hours；36-task benchmark 用統一評估腳本盲測。
**跨 dataset 協議**：per-dataset 各自 fit law → 系数對照矩陣（指數±CI）→ universal vs
domain-specific 判定（判据 2）；dataset 軸网格可先跑縮档位版（3 sizes）控制成本【估計】。

指標：Stage C loss（latent prediction MSE＋cosine）；linear probe（凍結 latents 任務探針，
I-JEPA/CLIP 協議）；SVP/collapse AUC（奇异值譜/有效秩，2209.15007 協議）＋ensemble 分歧度；
36-task 成功率（对照 Track A 同 split 基線）；power-law MAPE。

**（d）預注册指标与判据**

- **判据 1（刻面 1）**：主軸网格 power-law 拟合 R²【目標：pilot 後鎖定；参考 2612.06223 報告 MAPE 0.66%
  作為「可拟合」的可达性参考，非我们门槛】；**外推验证**＝fit 於 10–150M 档位→預測 300/500M，
  实测 loss 落在预测区间【目標】。不成立→「機器人域 JEPA predictor 無 Kaplan 型 law」负结果如实报告。
- **判据 2（刻面 2，跨域＋跨 dataset）**：报告 **per-dataset**（IsaacSim/MuJoCo/人類影片混合）拟合的
  N*/T* 指數 vs LeVJEPA（0.699/0.342）vs Chinchilla（~0.5）——結論三选一：复现／系统性偏离
  （给新系数）／不成立；**cross-dataset 指數一致性检验**【目標】：各 dataset 指數在 CI 内一致→
  「universal law」主張；不一致→ domain-specific 系数（誠實边界）。两者都是可发表结果。
- **判据 3（刻面 3）**：規模→SR 传导曲线；若 loss 降但 SR 平（2510.18135 模式）→ honest 报告
  「表徵層 law 與閉環成功脱钩」，N 主张降级。
- **判据 4（刻面 4，資料效率分解）**：固定 demo 預算下，多樣性优先資料構造（更多 tasks/
  environments/objects）vs 數量优先（同任務更多 demos）的 SR/loss 邊際報酬曲線——多樣性优先
  ≥ 數量优先【目標】；回答「資料量」該以什麼單位計。
- **護欄**：collapse 曲面（有效秩/AUC vs 規模）每档必报；保留「encoder 微調（LoRA 級）vs 凍結」对照组
  ——若冻結 encoder 天花板壓制大 predictor（表徵好≠控制好用），规模决策重估。
- **负结果纪律**：law 不成立/系数不迁移/collapse 在大規模出現——全部照实报告（§8.5 预注册纪律、§12.5）；
  「第一份機器人域 JEPA scaling 负证据」本身填补 [gap]（JEPA 機器人失敗案例系統性研究無公開論文）。

**（e）資源預算与時程**

硬體：2×RTX PRO 6000 Blackwell（96GB），GPU1 實驗用。latents 預計算 ~2 GPU × 3–5 天
[uncertain：取決於 LocoMan 實際幀數；**dataset 軸重算**：MuJoCo 2.57M frames ≈ 6.5× chunk-000
→ ~2–4 GPU-days；人類影片（100k clips）經 Stage B IDM proxy]；150M predictor、cached latents、
batch 1024 → ~4–8 GPU-hours/run；主网格 5 sizes × 3 seeds × 2 協議 ≈ 90 runs ≈ **400–700 GPU-hours**；
dataset 軸（縮档位版：3 datasets × 3 sizes × 3 seeds × 2 資料檔 ≈ 54 runs）≈ **~250–450 GPU-hours
【估計】**；encoder 規模軸（4 檔 × 3 seeds，需重算 latents）額外 ~1–2 週。
**總計 ~650–1150 GPU-hours、~6–9 週可在現有硬體完成，無需集群**（成本控制杆：dataset 軸先縮
檔位、判据 2 信号明确后再扩）。
時程对应 §11：latents 快取基建可與 Stage A/B 並行（M2–4）；主网格在 Stage C 完整訓練（F2）後跑（M5–6 起）。
瓶颈诚实：36-task 評估的機器時間可能比訓練更貴，需平行化排程。

**（f）風險与誠實預期**

- 域遷移失敗（law 不成立）＝有意義的负结果，但论文叙事要从「我们发现 law」预备为「我们界定边界」。
- 凍結 encoder 天花板：若 V-JEPA 2 latents 對 G1 本體動態編碼不足，scaled predictor 也救不了（LoRA 对照组分离原因）。
- 2612.06223/2608.10780 極新且無獨立複現（呼應 2611.35605 普查教訓，見 §8.15.4）——引用前复核 v-number。
- Dataset 軸特有：MuJoCo config schema drift（**已查證 2026-12-24**：`sonic_six_mujoco_left` modality.json/info.json 與 isaacsim_left 一致——state 43-dim/eef/video key/佈局相同；parquet 欄位與影片解碼實測下載後跟進）；人類影片無 proprio/action → latent action proxy 品質決定 D3 臂有效性
  （A8 共享風險）；D4 mapping layer 工作量易低估——超出則 D4 降級為 future work。

#### 8.15.2 RQ2：多模态统一——视觉、语言、动作在同一 latent space 相互促进

**（a）能力目標（分层定义）**

「相互促進」的 operationalization 是三个可测命题：
- **MP1（文字→）**：文字監督改善視覺表徵/預測/控制（Δ>0，相對 λ_txt=0 臂）；
- **MP2（動作→）**：動作條件/動作監督改善預測表徵（Δ>0＋action-sensitivity 指標）；
- **MP3（交互）**：**交互項 I 超加性＝相互促進成立的判据**——两因子同时开启的增益 > 各自单独增益之和
  （difference-in-differences），且 95% CI 不跨 0。

「同一空間」按證據密度光譜分層定位（RQ2 的novelty 坐標）：
L0 串接/條件化（多）→ L1 shared embedding（視覺+語言強：ImageBind 無音訊監督下 zero-shot ESC top-1
**66.9%**（有監督 AudioCLIP 68.6%）；MSR-VTT 文字→影片檢索 R@1：audio-only 6.8% → audio+video **36.8%**
——涌現跨模態能力；但 modality gap 理論系證明「同一空間」≠「完全對齐」）→ L2 條件化共享 latent
（JEPA 式證據集中層：V-JEPA 2-AC 僅 <62 小時無標記 robot 影片（Droid）post-train → zero-shot 抓取操作
約 65–80%（reach 100%）；能量最小化規劃比影片生成快一個数量级）→ L3 統一 tokenizer
（WorldVLA/Magma：有雙向促進數字也有目標不匹配報警）→ **L4 統一連續 latent＋JEPA 式 joint objective
＝空白地帶＝JAGUAR 機會**（我們的 A15 就是打這一層）。

**（b）为什么行／为何不行（机制分析，证据锚定）**

行（雙向促進的现有数字）：
- 語言→表徵/控制：CLIPred（PMLR v322, 2026-02）語言監督＋JEPA jointly training 勝過單獨/序列；
  OTTER 拿掉語言 token ~-10%；π0.5 OOD follow 94-95% vs no-WD 80%；CLIP-RT（arXiv:2411.00508）
  語言作為訓練訊號收集示範可行。
- 動作→表徵：LAPA 純影片 latent actions 戰勝真實動作標籤預訓練；GR00T +4.2~8.8pt；RT-X +50%/3×
  （arXiv:2310.08864）。
- 結構印證（文獻×JAGUAR 設計交織，integration 表）：JEPA Dots（arXiv:2611.24062 [極新]）的
  「指令應影響動作選擇、不應改變固定動作在相同觀察下的預測後果」——指令直接條件化 world prediction
  使預測被污染，雙 latent 分離後 **76.0→84.9**——直接支持 JAGUAR 把文字放在 LGF（合成 goal）＋RAG-2（對齐）
  而非灌進 J1 predictor 的既有設計。

不行/谨慎（全部有量化证据的反面机制）：
- **梯度干擾**：Knowledge Insulation（Physical Intelligence）——隨機初始化 action expert 的梯度干擾
  預訓練 VLM backbone→語言跟隨崩；解法 stop-gradient＋VLM co-training；items-in-drawer：ours 95% completion/
  84% language rate vs joint-training 74/69、π0 58/70；π0 需 7.5× 步。JAGUAR 凍結 encoder 已避開一大半，
  但 J1/J2 新 head 對共享 predictor 的梯度仍需隔离設計。
- **模態崩潰**：polysemantic neurons 随模态数 m(m-1) 二次增長→弱模態被擠出（ICML 2025，
  PMLR v267 "A Closer Look at Multimodal Representation Collapse"）；對比損失不移除 modality-specific
  資訊→對齐停滯（IB 論文，PMLR v267）。
- **目標不匹配**：離散語言 token 與連續 latent/動作回歸的損失幾何不同——WorldVLA 動作 token SR -10~50%；
  JEPA 的 L1/L2 預測目標與對比目標的梯度方向可能相互拉扯（CLIPred 的 loss-weighting 敏感是直接先例）。
- **語言污染動力學**（JEPA Dots，arXiv:2611.24062 [極新]）：圖省事把 sub-task 文字直接條件化 world prediction
  → 模型用「指令」捷徑解釋狀態變化、破壞 dynamics 預測的動作一致性。
- **gap**：「action 改善視覺表徵品質本身」缺乏受控消融（V-JEPA 2 未報）——JAGUAR A15/A2 臂可產出該證據。

**（c）實驗設計（A15 因子消融）**

因子网格：**F1 文字監督 λ_txt ∈ {0, 0.1, 0.3, 1.0} × F2 action conditioning on/off**（8 cells）
＋**F2b predictor 含/不含文字**（嵌套子集）→ 臂 A0–A8（A0＝基線 λ0×off、A1＝文字 only λ0.3×off、A2＝動作 only λ0×on、A3＝both、A4＝A3＋RAG-5、A5–A8＝機制解析：λ grid／text-dropout／negative 組成／F2b——正式 cell 對映 P12.6 落地時写死於 configs/ablations.yaml）；
每臂 ≥3 seeds、Stage C 完整訓練排程（F2 基建）、cached latents 复用（與 RQ1 共享基建）。
文字监督落点遵循既有設計：RAG-2 InfoNCE 對齐＋LGF 條件（**不灌進 J1 predictor**——JEPA Dots 教訓）；
F2b 是「predictor 直接吃文字」的對照臂，用于定量复现污染效应。

護欄套件（每臂必报，防止「促进」以崩潰為代價）：
- **modality gap**（視覺/語言/動作 embedding 幾何）；
- **D-AUC ≤0.65**（复用 RAG-5/R4 协议——语言侧生成可辨別性）；
- **mode coverage**（M6——文字條件下的目標分佈覆蓋，防语言.token 挤掉動作變体）；
- **語言侵蝕 probes**（INT-ACT 式 paraphrase/negation 擾動：SR 随语义扰动的退化斜率——语义承载检验）；
- **污染檢查**（換指令、固定觀察→predictor 預測 latent 應不漂移；JEPA Dots 原则的直接测试）；
- 每目標梯度範數監控（CLIPred loss-weighting 敏感先例；Knowledge Insulation 的 stop-gradient 需求）。

**（d）預注册指标与判据**

- **MP3（主判据）**：交互項 I ＝ [SR(λ_txt>0, action on) − SR(λ_txt=0, action on)] −
  [SR(λ_txt>0, action off) − SR(λ_txt=0, action off)]（difference-in-differences，36-task SR 或 Stage C loss
  双指标各报）；**成立判据＝I 的 95% CI 不跨 0 且 I>0【目標】**；≥3 seeds＋checkpoint ±std（SONIC/JEPA-WM 惯例）。
- **MP1/MP2**：各方向 Δ>0 且 CI 不跨 0【目標】；MP2 附 action-sensitivity（預測誤差對動作扰动的响应）。
- **護欄過線**：D-AUC ≤0.65；污染檢查「換指令預測不漂移」达標；語言侵蝕 probes 退化在预注册容限内
  【目標，pilot 校准后锁定】。護欄不過→该臂判「促進不成立（以崩潰為代價）」，不进主结论。
- **负结果纪律**：I 的 CI 跨 0→「相互促進」降级为「無干擾/單向受益」，如实报告——L4 空白地帶的
  负结果同样是领域知识（现有证据：雙向促進数字存在但 L4＋JEPA 式 joint objective 无人做受控消融）。

**（e）資源預算与時程**

硬體同上（GPU1 實驗用）。成本【估計】：A15 9 臂 × 3 seeds = 27 runs；Stage C 规模、cached latents
→ 参考 RQ1 单位成本（150M predictor ~4–8 GPU-h/run）≈ **110–220 GPU-hours**＋评估机器时间；
F2b 嵌套子集另计。時程：依赖 F2（Stage C 完整訓練）；可在 M5–6 与 RQ1 主网格排队共用 GPU1，
A15 先行小网格（λ_txt∈{0,0.3,1.0}×on/off）pilot 校准護欄容限后再补全 4 档。

**（f）風險与誠實預期**

- 三目標（FM＋InfoNCE＋predictor loss）同時優化時弱目標可能被擠出（ICML 2025 理論＋M3-JEPA 動機）
  → 梯度範數監控＋λ_txt 掃描是缓解，不是消除。
- 若 F2b（predictor 含文字）显著差于分离设计→复现 JEPA Dots 污染结论，反而强化我们「文字放 LGF/RAG-2」
  的设计决策（文獻×JAGUAR 交織印證的第 2 條）。
- ThinkJEPA（NeurIPS 2026 poster 150698）僅摘要級 [uncertain]；Qwen-RobotWorld（arXiv:2606.17030）
  厂商自報 [uncertain]——引用时標注，不作判据锚点。

#### 8.15.3 RQ3：通过语言理解从未训练过的任务并在物理世界完成（zero-shot language→action）

**（a）能力目標（L0–L5 分层＋领域贡献门槛）**

预注册分层 taxonomy（每级独立报告，禁止跨级混报）：

| 層级 | 定义 | 現状（證據錨點） |
|---|---|---|
| L0 | seen task（36-task 訓練集内） | sanity check：应接近 §8.2 主结果水平 |
| L1 | unseen object instance（同任務、新物體） | 已證明（real）：RT-2（arXiv:2307.15818）~6,000 真機軌跡、最佳較次佳基線 >3×；π0.5、OpenVLA |
| L2 | object-goal combination（新目标组合） | 部分證明：LocoMan unseen-task 軸 object generalization（Table 6：object generalization 最佳 40.00、composition ≤5.00） |
| L3 | **composition（多子目標任務鏈）** | **未證明＝gap**：LocoMan U5–U8 所有策略 ≤5%（WB-WAM 1.25、π0.5 3.75、GR00T 5.00、MotionWAM 0.00；Overall 6.25–22.50）；COIN（arXiv:2604.16886）CogACT 19.0/1.5、π0 16.1/6.5、GR00T N1 16.7/0.0；RoboCombine 重組 7.7%、PlanMix 9.2%；LIBERO-PRO（arXiv:2510.03827）>90% 模型受控擾動下崩到 0.0% |
| L4 | unseen environment（新環境） | 已證明（real，桌面級）：π0.5 新 home（unseen 3 廚房+3 臥室、10 trials/任務）；V-JEPA 2-AC 新 lab |
| L5 | unseen task（語言新指令、从未训练的任务） | 部分證明（條件性）：π0.7（arXiv:2604.15483）out-of-the-box 短時程任務＋跨具身折衣匹配人類遥操作首試（85.6/80 vs 人類 90.9/80.6）；但同文明確：長時程任務直接 prompt 失敗、需語言 coaching（≈交互式 few-shot）。π0.7 的 82.1%/47.3% [uncertain——本輪抓取正文未找到，引用前回查原文圖表] |

**领域贡献门槛【目標】**：人形＋unseen task＋語言＋real robot 目前**零證據＝gap**；
JAGUAR 若做出 **L3 級（composition）>20% real** 數字即是领域贡献（integration 判定原文）。
短時程 L5 参照 SayCan（value function 約束 LLM 提案、真機 74% 執行）为早期锚点。

**（b）为什么行／为何不行（机制分析，证据锚定）**

行（结构性支撑——組合失敗根因正是 JAGUAR 設計要解的）：
- PlanMix 三因子根因：已完成技能不早停、後继技能不早触发、handoff 狀態 OOD；RoboCombine start-state gap
  ＝**沒有顯式子目標表示與邊界監督**——正是 JAGUAR sub-task 文字鏈＋latent goal 序列＋Stage V 閘門
  要結構性解決的問題（文獻側強支撐，integration 表第 3 條）。
- LocoMan 42.37h 资料量级可行：V-JEPA 2-AC 62h Droid→zero-shot 規劃可行（印證表第 4 條）。
- coaching 机制有先例：π0.7 長時程需語言 coaching——我们的 coaching 臂直接对标。

不行/谨慎：
- **composition 是已知深坑**：上表 L3 数字全部 ≤5%（人形）/≤9.2%（桌面）——直接 prompt 長時程失敗是
  π0.7 同文明確结论；「zero-shot」宣称本身有方法論問題（web 污染：「unseen」不可嚴格核验，arXiv:2602.22001）。
- **可行性過濾能提升 zero-shot 成功率無先例驗證**——SayCan 是早期證據但不同机制；
  「latent goal 可行性過濾（SVP-as-filter）提升 zero-shot 成功率」＝**JAGUAR 自己的实验责任（A14）**。
- **證據質量警告**（arXiv:2611.35605 普查：232 篇、僅 8.1% 報離散度、0 篇獨立複現）→ 我们的协议必须
  Wilson 区间＋显式資料邊界聲明＋同 split 重跑基線（Track A）＋閉源基線只報官方數字並標注不可比。

**（c）實驗設計（held-out 協議）**

- **切法**：訓練集＝36-task benchmark 全集（replay/自動計分基建直接复用）；held-out＝其余 **85 任務**，
  按 6 类分层抽样核对每类覆盖（若某类在 36 中缺失，held-out 结论按类报告、不外推）。
  协议对照诚实：WB-WAM 62.95 / GR00T N1.7 48.88 / π0.5 48.02 是全 121 任務 × 20 配置协议的数字——
  JAGUAR 用 36-train 协议，**必須用相同 split 重跑三个基線（Track A 等数据）**，不得直接拿旧榜分数当对照。
- **规模**：≥20 配置/任務（LocoMan 每任務 20 固定初始場景协议）；real ≥10 trials/任務（真機子集）。
- **LGF zero-shot 三臂**：
  1. **主臂**：新指令→VLM 分解（LGD 訓練）→sub-task 文字鏈→LGF 合成 latent goals→J1 執行→Stage V/SVP 查核；
  2. **fallback 臂**：檢索鏈（episodic memory 最近邻 goal）——量測「生成 vs 检索」在 held-out 上的差距；
  3. **coaching 對照臂**：執行中語言 coaching（交互式 few-shot）——对标 π0.7 长时程结论，
     回答「zero-shot 纯自主」与「允许 coaching」的边界在哪。
- **SVP-as-filter（A14）**：(a) 全執行 LGF 目標 vs (b) 只執行通過 SVP online 過濾（M1＋M6＋M7）的目标，
  失敗者触發修復/fallback；判据 (b)≥(a)＋invalid-goal 執行次數显著更少；(b) 不優於 (a)→SVP 降级为
  diagnostic tool（誠實报告）。**注**：「可行性過濾提升 zero-shot 成功率」無先例——這是我們的实验责任，
  不是可以引用的結論。
- **gate 校准曲线**：把 Stage V gates/SVP metrics 当预测器评估——reliability diagram＋分層 AUC 报告
  （gate predicts「此 goal 任務會成功」vs 實際結果）；**若 gate 在 L3/L5 失去判別力，本身是論文級發現**
  （generation-time 验证机器的能力边界）。
- **統計与污染紀律**：所有分層 SR 報 Wilson 95% CI；显式資料邊界聲明（哪些任務/物體进过訓練，
  Helix 式排除训练涉 items 审计——LocoMan 任務-物體 split 检查）；闭源基線（π0.7）只報官方數字並標注不可比。
- **失败归因**（§8.13 拆解直接复用）：「goal-reaching rate」×「goal-reached⇒task-success rate」——
  前者低＝LGF/goal 無效；後者低＝分解或执行錯。

**（d）預注册指标与判据**

- **分层 SR＋区间（主指标）**：L0–L5 每级独立报告 Wilson 95% CI；类别子集 ≥100 trials 才下结论（§8.5）。
- **领域贡献门槛**：L3（composition）>20% real【目標】；L5 短時程 out-of-the-box SR 対照 SayCan 74% 锚点
  （不同域、只作参考線）。
- **三臂对比**：主臂 ≥ fallback 臂【目標】（若检索臂胜→LGF 生成在 held-out 无价值，N1 主张降级）；
  coaching 臂与主臂的差距量化「自主 zero-shot」的真实边界。
- **A14 判据**：(b)≥(a)【目標】。
- **gate 校准**：分层 AUC 报告＋「L3/L5 判別力是否保持」的预注册问题句（答案无论正反都报告）。
- **负结果纪律**：若 L3–L5 全崩（复现 ≤5% 模式）→ 报告为「人形 composition 能力边界」负结果＋
  根因归因分解；配合 PlanMix/RoboCombine 根因对照（我們有無子目標邊界監督的差異即可量化對比——
  主臂 vs 無鏈基線的 L3 差距就是「顯式子目標表示」的价值）。

**（e）資源預算与時程**

最便宜的一个（integration 優先級建議第一）：harness（LocoMan replay/自動計分）、Stage S reference bank、
VLM 命名管线均已就緒。**成本【估計】**：仿真评估 85 任務 × ≥20 配置 × 3 臂 ≈ 数千 trials 级
（harness 吞吐量 pilot 校准后给 GPU/機器時預算）；真機子集 ≥10 trials/任務 × 抽样子集；
训练增量小（复用 F2 Stage C  checkpoints，LGD/LGF 已训）。時程：協議設計与 split 凍結可自 M1–2 開始；
held-out 评估在 Stage V G1/G2 通過後与全量评测（M5–6）合排；真機臂对齊 §11 M9–11 真機輪次。

**（f）風險与誠實預期**

- **污染风险**：「unseen」不可嚴格核验（arXiv:2602.22001）——显式資料邊界聲明＋split 审计是协议义务，
  不是附加项。
- **sim-to-real**：LocoMan 論文已展示对应實體任務的 zero-shot 迁移路径可行（§8.6 主套件同源），
  但 gap 是显式指标、不假设消失。
- **policy–controller 兼容性（N10 警告）**：更换低层控制器可致 SOTA 崩塌——**62.95→21.31**
  （ScaleBFM 对照；IMPLEMENTATION_PLAN P12.9）。我们的协议钉死 SONIC 1.1 低层（与基准一致），
  任何控制器变动必须重跑、不得外推。
- **LGF 循环性**：LGF/Verify–Repair/encoder 三者皆学习模型、可能共享失败模式自我确认（§8.13 已列）——
  外部錨點層級（真機二值成功率为最终裁决）＋gate 校准曲线是本 RQ 的破循环机制。
- **证据质量普查教训**（2611.35605：232 篇仅 8.1% 報離散度、0 篇独立複現）：我们的每个数字带 CI、
  每个「unseen」带边界声明——这也是论文的方法论贡献点。

#### 8.15.4 跨 RQ 共同纪律

1. **预注册**：RQ1–RQ3 假設与判据在实验开始前写入 repo README（commit timestamp 存证，§8.11 checklist 第 1 条
   的范围从 A1–A13 扩展到 A1–A15＋RQ 判据）；exploratory 与 confirmatory 明确区分。
2. **统计**：Wilson 95% CI、≥3 seeds＋多 checkpoint ±std、类别子集 ≥100 trials、真機严格二值——
   全部沿用 §8.5/§8.11 既有协议，不为 RQ 另设宽松标准。
3. **负结果纪律**：三个 RQ 的每个判据都预写了失败路径（§8.15.1(d)/2(d)/3(d)）；负结果照实报告并
   计入贡献（§12.5 模式）。
4. **極新文献复核**：arXiv:2612.06223、2608.10780、2611.24062、2610.10515（＋2612.01678 LocoMan、
   2612.30380 組合泛化诊断）camera-ready 前逐一复核 v-number 与关键数字；π0.7 82.1%/47.3% [uncertain]；
   厂商自報（GR00T N1.7 EgoScale、Qwen-RobotWorld）標 uncertain；2026 新作無獨立複现（2611.35605 普查）。
5. **资源现实**：全部实验在 2×RTX PRO 6000 Blackwell（GPU1 實驗用）＋LocoMan harness 内排程；
   RQ 臂次序 RQ3→RQ2→RQ1；基建 F1–F4（Stage S 全量 bank、Stage C 完整訓練、policy assembly adapter、
   校準 pass-2）共享并行。

---

### 9. Novelty 總表（每條 ↔ 最近前期工作 ↔ 差异 ↔ 验证 ablation）

| # | Novelty | 最近工作 | 差异一句話 | 验证 |
|---|---|---|---|---|
| N1 | Latent Goal Flow：JEPA patch 空間的目标分佈合成（可達 by construction、視角一致、毫秒級） | π0.7（像素 subgoal）、V-JEPA 2-AC（人工 image goal） | 目標从「生成的影像」变成「合成的潜在分佈」，且自带可達性 | A5 |
| N2 | **自適應雙速規劃器（v0.14）**：預設直接推論＋單一 latent 後果速查、訊號 gate 升速攤銷提案＋暖啟動 CEM＋能量驗證；空間分解目標能量（§5.3–5.4，V-JEPA 2-AC 能量的严格一般化） | GR00T N1.7（永遠直接推論、無接地）、V-JEPA 2-AC（永遠昂貴取樣 16s/動作）、LeWAM（纯攤銷+image goal）、Hume（永遠 value 揀選）、GR00T 2/WB-WAM（擴散去噪） | 首次把「signal-gated 自適應算力分配」用人形全身規劃：預設快而儉（~40–60ms、貼近 GR00T N1.7 的 63.9ms 量級）、風險訊號出現才付搜尋算力（<100ms）——三元組合（策略先驗×模型接地×局部搜尋）仍在、但由 gate 組織 | A1、A2（四臂帕累托） |
| N3 | 風險感知 latent 規劃：predictor ensemble 方差進能量 | V-JEPA 2-AC（自承長時程誤差累積但無機制） | 不確定性成为規劃一等公民 | A3 |
| N4 | 門控 TTA：能量改善門控 + 轉移回放（§5.5） | AdaJEPA（無門控、無回放、goal-reaching only） | 測試時適應从「敢更新」升級到「更新前問值不值」 | A4 |
| N5 | J0 雙向可行性接口：平衡邊際/包絡/追蹤誤差上行，進能量與目標驗證（§5.8） | SONIC（單向 token）、WholeBodyVLA（靠資料堆 manipulation-aware locomotion）、Helix 02 S0（@1kHz 動作先驗、單向下達、無可行性上行回報，§2.6） | 把 locomotion-manipulation 耦合从資料問題变結構問題 | A6 |
| N6 | 能量 shaped advantage 的自我改進蒸餾（免 critic，§5.6） | RECAP/π*0.6（需 value function）、GR00T 2（真機任務 RL） | 世界模型內生密集訊號驱动策略改进，無標註自主練習可行 | Stage E 前后对比（真機） |
| N7 | Latent 進度監控：無像素的 sub-task 切换判据（§5.7） | GR00T 2（推理模型看圖调度）、VLM 週期性判別 | 毫秒級、無視覺開銷的語义-free 進度追踪 | A12 |
| N8 | 密集 JEPA 空間的無標註 latent action 預訓練，對齊全身 token 接口 | WholeBodyVLA（latent actions→显式動作/指令）、GO-1、DreamZero（人類影片→WAM）、WholeBodyWAM（運動先驗→WAM） | 人類影片先驗直接落进「預測後果」的表徵空間，而非動作映射 | A8 |

---

### 10. 風險與緩解

| 風險 | 概率 | 影响 | 緩解 |
|---|---|---|---|
| V-JEPA 2.1 對機器人近景域差 | 中 | 預測能量不可靠 | 輕量 adapter；DINOv3 備援（JEPA-WM 研究支持）；多視角增廣 |
| LGF 模式塌縮（目標分佈退化的單點） | 中 | 目標缺乏多樣性、修復迴路失效 | 多樣性正則；驗證器取樣多候選；檢索/像素生成兩級兜底（A5 监测） |
| 長時程 latent 漂移 | 高（文獻已知） | Long-Horizon 類任務失敗 | 風險懲罰 + 每个 sub-goal 重錨定（P1）+ 進度監控提前切 stage |
| 人形遥操作資料不足 | 低（LocoMan 已提供 14,510 軌跡） | Stage C 覆盖率 | LocoMan 主訓練集 + humanoid-UMI 自採补充（NVIDIA 開源硬件設計） |
| Onboard 延遲不達標（Jetson Thor） | 中 | 只能工作站部署，限制应用叙事 | 降级路径：减 ensemble 頭数/縮 predictor；GR00T 2 的推理最佳化手段（延遲降 66–86%）同類可用 |
| 真機安全（動態 loco-manipulation） | 低但致命 | 硬件損傷/人員風險 | margin 反射 <50ms + 吊掛 + e-stop；先在仿真跑满干擾套件 |
| V-JEPA 2.1 權重发布渠道變動（HF release issue 仍 open） | 低 | 骨幹依赖 | MIT 授權、repo 已含 checkpoints 指引；最坏情况退回 V-JEPA 2（權重確定公開發布） |
| **GR00T 2 权重未发布/授權不明**（v0.2 新增） | 高（截至 12-22 已确认未发布） | 最强竞品缺席同基準比較 | 条件性基線（§8.4）：M11 复查；过渡期厂商数字明确标注 vendor-reported |
| **LocoMan-All（121 任務榜）尚未发布**（v0.2 新增） | 确定（官方 coming soon） | 全量比较延后 | 先在 Base（36 任務/720 trials）建立 like-for-like 结果；All 发布後補跑并双 split 分开报告 |
| **基线重跑与论文分数漂移**（v0.2 新增） | 中 | 比较被质疑 | 所有基線在 released harness 重跑；引用分數与重跑分數分列；差异来源注明（协议/split/硬件） |
| **§5 数学假设（A1–A3、P1–P4）对训练后模型未验证**（v0.2 新增） | 中 | 理论主张被审稿人挑战 | 全部标注【设计依据】；每条配实证检查（能量双峰性→P3、方差-失败率相关→P1/P3、取樣效率→P2/A2） |
| 「latent vs 影片」路线之争被 GR00T 2/WB-WAM 開源压制 | 中 | 审稿人质疑动机 | §4.9 算力经济学 + §8.8 可除錯性协议给出可量化对比；WB-WAM 的类别弱項（Long-Horizon 42.04、Postural 51.00）是明确的差异化空间 |
| **Helix 02 工業 tri-system 先發**（v0.3 新增） | 中 | 「三層架構」叙事被工業界先做、novelty 被稀釋 | §2.6 差异分析：我們的 novelty 不在「有無三層」而在**層间流什麼**——雙向可行性接口（N5）、latent 目標鏈（N1）、後果驗證（N2/N3）、TTA（N4）皆為 Helix 02 所無；且 Helix 閉源、無法上 LocoMan 同基準比較 |
| **Composition zero-shot 全崩（RQ3 L3 ≤5% 模式复现）**（v0.15 新增） | 高（現行文獻受控量測全部 ≤5%：LocoMan U5–U8/COIN/RoboCombine/PlanMix） | RQ3 主主張降級 | 預注册負結果路徑：報告「人形 composition 能力邊界」＋根因歸因分解（goal-reaching×success）；主臂 vs 無鏈基線的 L3 差距＝顯式子目標表示的價值量化（§8.15.3） |

---

### 11. 時程與里程碑（12 個月）

| 月份 | 里程碑 | 交付/验收 |
|---|---|---|
| M1–2 | 環境與資料：LocoMan harness 整合（LocoManBench repo、LeRobot 訓練集、replay/自動計分）；**基線重跑脚手架**（π0.5、GR00T N1.7、WB-WAM-Official）；GEAR-SONIC 權重適配；可行性估計頭原型；**Stage S sub-task 切分管线＋reference bank v0（提案人前处理想法，§7 S 列）＋preliminary LGF/RAG v0（reference 上训练）＋Stage V 门槛预注册** | LocoMan-Base 720-trial 协议在我們環境复现；基線重跑分與論文分对比表（漂移檢查）；**A1–A14＋H1–H4＋Stage V G1/G2 判据预注册完成（§8.11/§8.14，repo README＋timestamp）**；reference bank v0＋切分 QC 抽样报告；preliminary LGF v0；RQ3 held-out split 凍結＋協議預注册（§8.15） |
| M3–4 | Stage A/B：encoder 域差评估；latent action 預訓練；**LGD-1 reference SFT＋LGD-2 对抗偏好；RAG-1/2/5（reference FM＋JEPA 对比＋latent discriminator GAN 暖启动）**；**Stage V Wave 1（V.1 分佈级＋V.1b reference 级 R1–R4 主审计＋V.2 OOD/切分 QC 人类审计）→ gate G1 决策** | B 階段動作先驗在 A8 框架下初測有效；reference bank v1＋切分 κ 报告；**G1 报告（過→继续；不過→§8.14 决策树）** |
| M5–6 | Stage C：predictor + 能量 + 混合規劃器；**LGD-3 執行接地優勢 RL（需 J1）；RAG-3 predictor 一致性＋RAG-4 能量加权（需 predictor）**；**Stage V Wave 2（V.3 GFS＋sim-render＋V.4 校準）→ gate G2 决策；G2 通過後才开跑首次 LocoMan-Base 全量评测（720 trials）** | **G2 报告**；A1–A3、A7、A9、A11 ablation 完成；Overall 达到 WB-WAM 分数的 90%+【阶段目标】；G2 未过→§8.14 降级路徑（主线暂停、J1 以 oracle goals 归因验证）；RQ 基建：A15 小网格 pilot（護欄容限校准）＋RQ1 latents 快取基建（§8.15） |
| M7–8 | （**G2 已過**为前提）J2 全量＝**LGD -trained 分解器＋RAG-trained LGF**＋Verify–Repair；進度監控；**CoRL 2027 LBR 投稿（时程依官方）＋ AAAI 2028 投稿（预计 ~2027/8，主链第一站，§8.11）** | A5、A12 完成；Long-Horizon 类 ≥45%【阶段目标】；LBR 短论文＋LocoMan-Base 排行榜上榜；RQ1 主网格（400–700 GPU-hours，§8.15.1） |
| M9–10 | 門控 TTA + 優勢蒸餾；真機第一輪；（激进替代线）ICLR 2028 投稿（预计 ~2027/9 底，取舍见 §8.11） | A4、A6、A8、A10 完成；真機安全協議通過；unseen-task 軸 TTA 增益 ≥10pt |
| M11 | 真機第二輪（LocoMan 真機子集 + SONIC 五任務 + 可樂入桶類）；**GR00T 2 权重/授權复查**（若已发布且授權允許→补跑 Turbo 基線） | §8.6 目标达成度报告；T7 干擾任務协议落地 |
| M12 | LocoMan-All 补跑（若排行榜发布）；论文撰写与开源（代码、checkpoint、任务套件、data manifest）；**RSS 2028 Stage 1 投稿（预计 ~2027/12，主链第二站，§8.11）** | 完整系统故事（仿真 720 trials＋真機＋A1–A15＋排行榜）成稿；LocoMan-Base/All 排行榜提交 |

**算力預算**：Stage B/C 各需 8×A100/H100 級 ×1–2 週（凍結 encoder，只训 predictor/頭，対 SONIC 的 21k GPU 小時轻一个量級）；仿真评测（720 trials × 多方法 × 多 ablation）以 Isaac Sim+MuJoCo 集群排程；真機端 Jetson Thor（G1 可選配）或工作站 RTX 5090。

---

### 12. 预期贡献（论文叙事）

1. **架构贡献**：首个「latent goal 序列 + 後果式 latent 規劃 + 雙向身體接口」的人形 loco-manipulation 三層架构，直接回应 manipulation-aware locomotion 缺口（用結構而非資料），并与 §2.5 的反應式 WAM 競品形成决策結構上的错位竞争。
2. **方法贡献**：LGF（N1）、混合規劃器（N2）、風險感知能量（N3）、門控 TTA（N4）、能量 advantage 蒸餾（N6）、**LGD/RAG 兩個訓練方法（§7.1–7.2，v0.10：对抗偏好＋執行接地優勢 RL 規範分解品質；reference 对比＋predictor 一致性訓練 latent goals）**——每个都有 pre-registered ablation（A1–A14）支撑，且 §5 给出统一形式化（V-JEPA 2-AC 能量作为特例的严格一般化、误差/复杂度分析）。
3. **系統贡献**：onboard 可运行的全身 latent 規劃（<100ms 目標），与 GR00T 2 Turbo/WB-WAM 同延迟带但计算路径完全不同，给出两条路线的算力/品質/可除錯性对比数据。
4. **评测贡献（v0.2 强化）**：**首个在 LocoMan 统一基准上对 latent 规划路线 vs 视频生成 WAM 路线的系统性同基准比较**（等数据 Track A / declared 預訓練 Track B 双軌、720 trials、K-shot 协议、data manifest），加 T7 干擾任務与除錯协议；目标：Overall 超越現記分 SOTA（WB-WAM 62.95%）【目标】。v0.8 加 **SVP subgoal latent 有效性驗證协议（§8.13）**——「生成目標」路線的首个系統性驗證机器（manifold 隶属/demo 匹配/goal-following success/能量-現實校準/负对照判別力/指標自對抗紀律），填補 V-JEPA 2-AC（人工 goal）、π0.7（生成即用）、WB-WAM（無目標）均未处理的驗證空白。
5. **负结果风险声明**：若 H1 不成立（latent 规划在全身任务上显著劣于影片 WAM），我们的能量/延遲/除錯数据本身就是有价值的路线对比证据。
6. **方法論嚴謹性贡献（v0.5）**：Claim–Evidence Matrix＋预注册＋双标准统计协议＋threats-to-validity 预写（§8.9–8.12）——负结果、降级路徑与比较公平性局限全部可报告、可验证，直接对应 RSS「self-contained、expert 可验证 central claims」的要求；「findings → recipe」小节（§8.10）使 ablation 本身成为社区可用知识。v0.9 加 **Stage V 有效性 Hard Gate（§8.14）**——「验证生成目标有效」定为第一实验阶段、不过则全线暂停（提案人要求），含波次设计、预注册门槛与失败决策树；提案人的 decode-to-image 审计点子 formalize（加 decoder 验证、NN 交叉检查、负对照、sim-render 升级）。
7. **三个能力目標預注册实验体系（v0.15）**：第一份機器人域 JEPA scaling study（RQ1：latents 快取＋predictor 网格＋power-law 拟合/外推验证）＋L4 多模態受控消融（RQ2/A15：交互項超加性判据＋護欄套件）＋人形 composition held-out 協議（RQ3：L0–L5 分层＋LGF 三臂＋gate 校准曲線）——分层判据、預寫負結果路徑、證據質量紀律（Wilson CI＋显式資料邊界）全部預注册（§8.15）。

---

### 13. 需求追溯矩阵（提案人的要求 → proposal 章节）

| 要求 | 落实章节 |
|---|---|
| 沿用 System 0/1/2 成熟架构（GR00T N2 / Figure 式） | §1.2 架构对照表、§3 总架构 |
| JEPA 为其中一主轴 | §4.1–4.6（J1 全程 JEPA-WM 家族）、§5.2–5.6、§9 N1–N8 |
| Goal-conditioned latent planning | §5.1 问题定义、§5.3 能量函數、§5.4 混合規劃器 |
| System 2 拆 sub-task、生成目标 states 得到 latent goal 序列 | §4.8、§5.7（LGF + Verify–Repair + 進度監控） |
| Latent goal 不限于影像生成作法，提出更好方法 | §4.8 方案 A/B/C 对比表（LGF 为推荐）、§5.7 |
| System 1 看 latents 中动作的後果，而非 inference 影片 | §4.2–4.4、§5.2–5.4、§5.9 P4；§4.9 算力经济学 |
| 借鉴 previous works 但有 novelty；比较优劣、找改进点 | §2.1–2.5 比较表 + Gap 分析、§6、§9 |
| **与現在 SOTA 同基準比较、同 datasets**（v0.2 新增） | §8.1 LocoMan 统一基准、§8.2 SOTA 矩阵（WB-WAM 62.95% 等公开分數）、§8.3 等数据/等算力协议、§8.4 条件性基線处理 |
| **Ablation studies**（v0.2 新增） | §8.7 A1–A12（假设/协议/预期/负结果判定，pre-registered） |
| **Formal 數學 formulation**（v0.2 新增） | §5 全节：问题定义（5.1）、损失（5.2/5.5/5.6/5.7）、能量函数（5.3）、规划器与复杂度（5.4/5.9）、接口（5.8） |
| 越细节越好、每个 design 有巧思与 novelty | §4 各模块【巧思】【Novelty】标注、§9 總表（含验证 ablation 列） |
| 优势劣勢都要考虑 | 每个前期工作表的「劣勢」栏、§10 风险表、各模块「劣勢自白」、§8.2/§8.4 诚实标注 |
| **補齊 System 0/1/2 相關工作（含 π0 歸屬澄清）**（v0.3 新增） | §2.6 全景表 + 频率阶梯 + 四点含義、§1.2 備註、§9 N5、§10 風險表、§14 |
| **System 0/1/2 工作優缺點比較、與 JAGUAR 頭對頭、novelty 說明**（v0.4 新增） | §2.7：(a) 逐工作優劣表、(b) 共性弱點 W1–W6、(c) 頭對頭改善表（9 條，弱點→机制→novelty→验证）、(d) novelty 定位聲明、(e) 借用清单 |
| **CoRL/RSS 級嚴謹性與實驗完整性（含前人實驗方法論參考）**（v0.5 新增） | §8.9 Claim–Evidence Matrix、§8.10 前人方法論参考（10 工作）、§8.11 checklist＋投稿策略、§8.12 threats to validity、§8.7 A13、§11 預注册里程碑、§12.6 |
| **A 級會議組合策略（NeurIPS/ICLR/ICML/AAAI/ECCV/ICCV 等）**（v0.6 新增） | §8.11 投稿事实更新（RSS 2027 两阶段制/姓名公開、CoRL 2027 估算、ICLR 2027 已過）＋会场组合矩阵＋推荐主链 AAAI 2028→RSS 2028＋ICLR 2028 取舍＋合规红线、§11 M7–12 投稿节点 |
| **Subgoal latent 有效性驗證方法（SVP）**（v0.8 新增，提案人質疑「生成的目標怎麼驗證有效」） | §8.13 SVP（V1–V5 定義、外部錨點層級、M1–M8 指標、自對抗紀律、online/offline 分層、falsification 判据）、§8.7 A14、§8.9 H2 列、§8.12 缓解、§12.4、§4.8 指引 |
| **Stage V 有效性 Hard Gate（第一實驗階段）**（v0.9 新增，提案人要求「先驗證有效、不成立其他免談」） | §8.14（波次设计、V.0–V.4、预注册门槛、Gate 决策树＋Pivot、decode-to-image formalize＋decoder 驗證＋NN 交叉检查＋sim-render）、§11 时间线重排（M1–6）、§8.9 H2、§8.13 指引、§12.6 |
| **Stage S 前处理＋LGD/RAG 两个训练方法＋latent discriminator**（v0.10/v0.11 新增，提案人想法：reference latents＋RL/GAN 机制规范分解＋discriminator 判 real/generated） | §7 S 列＋§7.1 LGD＋§7.2 RAG（含 RAG-5 discriminator GAN）、§8.14 V.1b（R1–R4 主审计、decode 降级）、§4.8 来源表、§5.7、§8.9 H2、§11 时程（M1–6）、§12.2 |
| **System 2 组成澄清**（v0.12，提案人问「System 2 是 LLM 吗？latent code 怎么产生？」） | §4.8 澄清框：三组件＋文字介面、五步产生流程、三替代方案对比（投影头/像素生成/检索）、一句话版 |
| **LGF ≠ J1 flow 策略頭澄清**（v0.13，提案人问「System 1 是什麼？LGF 跟 System 1 好像一樣？」） | §4.4 澄清框：同一数学不同層/分佈/消費者对比表、J1 四步混合規劃器（flow 頭只是提案、靈魂是 latent 後果驗證）、完整數據流鏈、一句话版 |
| **自適應雙速規劃器**（v0.14，提案人问「我們一定要候選動作嗎？GR00T N1.7 直接推論 trajectories」） | §4.4 重写（快路徑＋升速路徑＋四類触發訊號＋兩個為什麼）、§4.9 延遲表（快/升速雙路徑）、§5.4（自適應 gate＋期望复杂度 ~1/5）、三速表 J1 列、A2 四臂、H4、W2、§9 N2 重定位（signal-gated 自適應算力分配）、v0.13 框 v0.14 修訂註 |
| **三个能力目標要用实验做到**（v0.15，提案人指令 2026-12-24：「我剛剛跟你說的問題都是我們要做實驗驗證有沒有用，我希望要做到以上我剛剛說的能力」） | §8.15（RQ1 scaling／RQ2 多模態相互促進／RQ3 zero-shot，預注册判据）＋IMPLEMENTATION_PLAN Phase 12（P12.1–P12.9：基建 F1–F4＋RQ 基建） |

---

### 14. 关键参考文献

**JEPA / latent 规划**
- V-JEPA 2 / 2-AC：arXiv:2506.09985；V-JEPA 2.1：arXiv:2603.14482（MIT，facebookresearch/vjepa2）
- JEPA-WM 系统研究：arXiv:2512.24497（facebookresearch/jepa-wms）
- AdaJEPA：arXiv:2606.32026（NYU + AMI Labs）；LeWAM：arXiv:2610.12818；RoboJEPA：arXiv:2610.10515
- JEPA-WAM：arXiv:2608.09381；stage 版：arXiv:2608.10780；I-JEPA：arXiv:2301.08243

**人形 loco-manipulation 基准与竞品（v0.2 新增）**
- **LocoMan 数据集与基准**：arXiv:2612.01678（CC BY 4.0）；GitHub：LocoManBench/LocoMan；项目頁：zhutengjie.github.io/LocoMan_page
- **WB-WAM**（LocoMan 现記分 SOTA 62.95%）：arXiv:2609.34199；wb-wam.github.io；GitHub：WB-WaM/WB-WAM-Official
- **MotionWAM**：arXiv:2606.09215；dit4dit.github.io/MotionWAM
- **OpenWAM**：openwam.stanford.edu
- **WholeBodyWAM**：arXiv:2609.16644 / 2609.18197

**NVIDIA 生态与开發资源**
- SONIC：arXiv:2511.07820（Science Robotics）；GEAR-SONIC 開源：NVlabs/GR00T-WholeBodyControl（2026-02-19 release）、HF nvidia/GEAR-SONIC
- GR00T N1：arXiv:2503.14734；GR00T 2：research.nvidia.com/labs/gear/gr00t-2（权重承诺 2026-12，截至 12-22 未发布）；DreamZero：arXiv:2602.15922
- Human-1M-100K（HF，2026-11 发布）、SimFoundry 1.0、UMI 夾爪/DexUMI 硬件設計（NVIDIA CoRL 2026 同期開源）

**System 0/1/2 架構全景（v0.3 新增）**
- Hi Robot（明确 System 1/2：π0=System 1、VLM=System 2）：pi.website/research/hirobot（2025.02）
- π0：arXiv:2410.24164（monolithic——VLM backbone + flow-matching action expert 同一 transformer）；π0.5：pi.website/blog/pi05（內化 high-level subtask token → low-level flow expert 階層）
- Figure Helix：figure.ai/news/helix（2025.02，S2@7–9Hz / S1@200Hz）；**Helix 02：figure.ai/news/helix-02（2026.01，S0@1kHz / S1@200Hz / S2 慢推理）**
- Fast-in-Slow（FiS）：NeurIPS 2025，fast-in-slow.github.io；Hume：arXiv:2505.21432；Video2Act：arXiv:2512.03044；DualVLN：ICLR 2026；OpenHelix：arXiv:2505.03912
- **SuperServo**（Precise System 0 empowers System 2）：arXiv:2612.28275（2026.12）
- VLA Life-Cycle Survey（monolithic / dual-system / hierarchical 三分类）：arXiv:2611.18372
- GR00T N1.6：research.nvidia.com/labs/gear/gr00t-n1_6（Cosmos-Reason-2B VLM + 2x DiT）；N1.7：github.com/NVIDIA/Isaac-GR00T

**VLA 主线**
- π0.5：arXiv:2504.16054；π*0.6/RECAP：arXiv:2511.14759；π0.7：arXiv:2604.15483
- WholeBodyVLA：arXiv:2512.11047（ICLR 2026，Agibot X2）；Humanoid-VLA：arXiv:2502.14795；Psi0/Ψ0：RSS'26（GitHub physical-superintelligence-lab/Psi0）；HAF-VLA：humanoidvla.github.io
- Helix：figure.ai/news/helix；Gemini Robotics：arXiv:2503.20020

**資料集**
- AgiBot World：arXiv:2503.06669（IROS 2025）；Open X-Embodiment：arXiv:2310.08864；DROID；LocoMan（见上）

**领域 survey**
- arXiv:2501.02116（IEEE，2026.06 更新）

---

*提案人：（署名）｜技術整理：Jarvis｜本文件中所有前期工作数据均来自公开论文/官方页面（见 survey 与 §14；开源状态查证日期 2026-12-22）；标注【目标】的指标为提案设定值、标注【设计依据】的命题为推理而非定理，均非既有结果。*

**三个能力目標：scaling／多模態／zero-shot 證據（v0.15 新增）**
- LeVJEPA scaling laws：arXiv:2612.06223 [極新——camera-ready 前複核 v-number]（encoder 5.5M–1.01B/~170K h 影片；compute-optimal 模型重/資料輕：ℓ*∝C^-0.176、N*∝C^0.699）
- JEPA Dots（雙 latent 分離、語言污染動力學、76.0→84.9）：arXiv:2611.24062 [極新]
- embodied pre-training power law（894M 外推验证）：arXiv:2411.04434（ICML 2025）；TD-MPC2：arXiv:2310.16828；模仿學習「多樣性 > demo 數」：arXiv:2410.18647
- collapse×規模：arXiv:2209.15007、arXiv:2110.09348；CLIP 瓶頸效應：arXiv:2212.07143；視覺品質≠控制成功（World-in-World）：arXiv:2510.18135
- 多模態統一/侵蝕：CLIPred（PMLR v322, UniReps 2025）；Knowledge Insulation：arXiv:2505.23705（NeurIPS 2025）；INT-ACT：arXiv:2506.09930；modality collapse：PMLR v267（ICML 2025）；WorldVLA：arXiv:2506.21539；Magma：arXiv:2502.13130；LUMOS：arXiv:2503.10370；CLIP-RT：arXiv:2411.00508
- zero-shot/組合泛化：RT-2：arXiv:2307.15818（CoRL 2023）；SayCan：arXiv:2204.01691；π0.7：arXiv:2604.15483；Executable but Not Composable：arXiv:2612.30380 [極新]；COIN：arXiv:2604.16886；LIBERO-PRO：arXiv:2510.03827；RoboCombine：arXiv:2610.15425
- 證據質量：轉移學習普查（232 篇/8.1% 報離散度/0 複現）：arXiv:2611.35605；full-stack transfer 立場：arXiv:2602.22001
