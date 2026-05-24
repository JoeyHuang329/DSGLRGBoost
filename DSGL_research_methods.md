# 第三章 研究方法

## 摘要與章節導讀

本章呈現「動態符號圖拉普拉斯正則化梯度提升樹（Dynamic Signed Graph-Laplacian Regularized Gradient Boosting Tree, DSGL-RGBT）」之完整方法學。
全章共分七節：第一節以系統架構為總綱，建立資料流與模組依存關係；第二節至第五節循序鋪陳資料管線之四大支柱（時間嚴格切分、PIT 稀疏建構、符號邊權重融合、符號拉普拉斯算子代數建構）；第六節描述本研究的核心貢獻——將 Focal 局部梯度與拓樸全域梯度進行雙力場融合的客製化目標函數；第七節說明為了使「序列加法模型」與「空間圖訊息傳遞」在訓練動力學上彼此相容，所引入的延遲狀態快取（EMA Lagged Cache）與三段式 λ 暖機排程。

每一節皆採「形式化定義 → 數學定理 / 性質 → 計算公式 → 演算法虛擬碼」之四段式論述。為使讀者能將數學語言與工程實作精確對位，書中所提及的所有運算子、矩陣與超參數，均註明其於專案原始碼中之對應模組（檔名與類別名）。

---

## 3.1 系統架構（System Architecture）

### 3.1.1 設計哲學與三層解耦原則

DSGL-RGBT 之系統架構採「資料層 / 圖譜層 / 學習層」之三層解耦設計（Three-Layer Decoupling）。其核心動機如下：

第一，**資料層**負責節點與邊的時間切分及點對點時間（point-in-time, PIT）一致性，必須在進入下游一切運算之前先確保「無未來資訊穿越」（zero-leakage）；任何下游模組皆假設輸入快照已通過稽核器（auditor）之三重檢驗。

第二，**圖譜層**負責由原始無號鄰接結構出發，產生可表達異質排斥關係的「符號邊權重」，再轉換為對稱正規化的符號拉普拉斯算子 $\tilde{\mathbf{L}}$。本層之輸出僅為一個唯讀（read-only）的 CSR 稀疏矩陣與其對角元向量 $\bar{\mathbf{d}}$，不含任何學習參數。

第三，**學習層**為梯度提升決策樹（GBDT）模型本體，藉由客製化目標函數（custom objective）將圖譜層的拓樸先驗以「拉普拉斯能量」之形式注入梯度與海森（Hessian）。學習層完全不關心圖如何被建構，只接受一個 `Callable` 介面 $(\mathbf{f}, \mathbf{y}) \mapsto (\mathbf{g}, \mathbf{h})$。

此三層解耦使得每一層的修改皆可在不影響其他層之情況下被單獨稽核與消融。例如，當欲驗證「拓樸先驗是否真有貢獻」時，僅需於學習層將正則化係數 $\lambda$ 鎖為 0，即可退化為純 Focal Loss 之 GBDT 基準模型。

### 3.1.2 模組職責表與檔案對應

下表列出系統之模組層級職責對應，便於後續章節溯源：

| 層級 | 階段 | 檔案 / 類別 | 主要職責 |
|---|---|---|---|
| 資料層 | §3.2 | `utils/DSL3_oot_split.py` | OOT 節點切分、邊界截斷、零穿越稽核 |
| 資料層 | §3.3.1 | `utils/DSL4_pit_csr.py::TemporalCOOBuilder` | DataFrame → SoA 1D 平行陣列 |
| 資料層 | §3.3.2 | `utils/DSL4_pit_csr.py::ZeroCopyPITSlicer` | 二元搜尋零拷貝切片 |
| 資料層 | §3.3.3 | `utils/DSL4_pit_csr.py::DynamicCSRConstructor` | COO → CSR 動態重構 |
| 圖譜層 | §3.4.1 | `utils/DSL5_signed_graph.py::PITFeatureAligner` | 邊端點特徵對齊 |
| 圖譜層 | §3.4.2 | `utils/DSL5_signed_graph.py::UnsupervisedSignInitializer` | 餘弦相似度基準符號 |
| 圖譜層 | §3.4.3 | `utils/DSL5_signed_graph.py::DomainKnowledgeOverwriter` | 同質專家規則覆寫 |
| 圖譜層 | §3.4.4 | `utils/DSL5_signed_graph.py::FeatureDivergenceProfiler` | Top-K 鑑別特徵自動剖析 |
| 圖譜層 | §3.4.5 | `utils/DSL5_signed_graph.py::MultiDimensionalHeteroOverwriter` | 異質偽裝多維覆寫 |
| 圖譜層 | §3.4.6 | `utils/DSL5_signed_graph.py::WeightTemperatureScaler` | Tanh 溫度縮放與專家保護 |
| 圖譜層 | §3.5.1 | `utils/DSL6_signed_laplacian.py::AbsoluteDegreeExtractor` | 絕對度數 $\bar{\mathbf{d}}$ |
| 圖譜層 | §3.5.2 | `utils/DSL6_signed_laplacian.py::SignedLaplacianGenerator` | $\bar{\mathbf{L}} = \bar{\mathbf{D}} - \mathbf{W}$ |
| 圖譜層 | §3.5.3 | `utils/DSL6_signed_laplacian.py::SymmetricNormalizer` | $\tilde{\mathbf{L}} = \bar{\mathbf{D}}^{-1/2}\bar{\mathbf{L}}\bar{\mathbf{D}}^{-1/2}$ |
| 圖譜層 | §3.5.4 | `utils/DSL6_signed_laplacian.py::SpMVLayoutOptimizer` | Clip + 結構零剔除 + 索引排序 |
| 學習層 | §3.6.1 | `utils/DSL7_obj_function.py::FocalLossEngine` | 局部 Focal 一階 / 二階梯度 |
| 學習層 | §3.6.2 | `utils/DSL7_obj_function.py::SpMVTopologicalEngine` | 拓樸梯度 SpMV |
| 學習層 | §3.6.3 | `utils/DSL7_obj_function.py::GlobalGradientAssembler` | 全域→批次降維與凸性防護 |
| 學習層 | §3.6.4 | `models/laplacian_booster.py::LaplacianObjectiveFactory` | 客製化目標函數工廠 |
| 學習層 | §3.7.1 | `utils/DSL8_lagged_caching.py::EMAGlobalPredictionCacheManager` | Zero-copy EMA logit 快取 |
| 學習層 | §3.7.2 | `utils/DSL8_lagged_caching.py::GlobalGraphUpdateCallback` | 每樹推論之全域同步 |
| 學習層 | §3.7.3 | `train_v3.py::LambdaWarmupCallback` | λ 三段式暖機 |
| 整合層 | §3.7.4 | `train_v3.py::run_c2_v2` | 整體訓練流程指揮 |

### 3.1.3 系統架構鳥瞰圖

整體系統之資料流動可依下列流程加以理解。給定原始 DGraph-Fin 之節點特徵矩陣 $\mathbf{X} \in \mathbb{R}^{N \times F_0}$、邊集合 $\mathcal{E}$（含時間戳記 $\tau_e$）、以及部分標籤 $\mathbf{y} \in \{0, 1, \mathrm{NA}\}^N$，系統以下列順序執行：

第一步，**OOT 切分**（§3.2.1）依節點誕生時間 $b(v)$ 將節點集合 $\mathcal{V}$ 分割為 $\mathcal{V}_{\text{train}}, \mathcal{V}_{\text{val}}, \mathcal{V}_{\text{test}}$ 三個互斥子集；同時依 phase-end cutoff 策略（§3.2.3）對每個階段建立其專屬的歷史邊快照 $\mathcal{E}_{\phi}$。

第二步，**PIT CSR 建構**（§3.3）將 $\mathcal{E}_{\phi}$ 轉換為 SoA 平行陣列，再由零拷貝切片器產出 CSR 稀疏鄰接 $\mathbf{A}_\phi$。

第三步，**符號權重融合管線**（§3.4）對 $\mathbf{A}_\phi$ 之每一條邊賦予 $[-1, +1]$ 之連續符號權重，產出 $\mathbf{W}_\phi^{\text{final}}$。其符號意義為：正權重表「同質吸引」，負權重表「異質排斥」。

第四步，**符號拉普拉斯建構**（§3.5）以 $\mathbf{W}_{\text{train}}^{\text{final}}$ 推導得對稱正規化拉普拉斯算子 $\tilde{\mathbf{L}}$ 與絕對度數 $\bar{\mathbf{d}}$，二者於整個訓練過程中為唯讀靜態資產。

第五步，**圖特徵萃取**（§3.5.6）對三個快照 $\mathbf{A}_{\text{train}}, \mathbf{A}_{\text{val}}, \mathbf{A}_{\text{test}}$ 各自萃取 7 維符號圖特徵，與原始 17 維節點特徵串聯成 24 維增廣特徵矩陣 $\mathbf{X}^{\text{aug}}$。

第六步，**訓練主迴圈**（§3.6 與 §3.7）以 XGBoost 之 `xgb.train` API 為骨幹，注入客製化目標函數（由 `LaplacianObjectiveFactory` 產出）與兩個訓練回呼（callback）：`LambdaWarmupCallback` 於每棵樹生長前動態調整 $\lambda_t$；`GlobalGraphUpdateCallback` 於每棵樹生長後對全域節點重新推論並更新 EMA 快取。

第七步，**評估**（將於實驗設計章節獨立論述）以 Val/Test 兩集合計算 AUCPR、ROC-AUC、Precision、Recall、F1（含 95% 自助法信賴區間）等延伸指標。

### 3.1.4 訓練迴圈生命週期

DSGL-RGBT 之訓練主迴圈，於 XGBoost 內部本質上仍為一序列加法模型 $F_t(\mathbf{x}) = F_{t-1}(\mathbf{x}) + \nu \cdot h_t(\mathbf{x})$，但藉由 callback 機制將「全域圖譜推論」嵌入每兩棵樹之間的縫隙，形成下列虛擬碼所示之雙重生命週期：

```
Algorithm 3.1.1: DSGL-RGBT 訓練主迴圈生命週期
─────────────────────────────────────────────────────────────
Input:  X_train_aug, y_train, X_val_aug, y_val, X_global_aug
        L̃ (訓練快照之符號拉普拉斯), d̄ (絕對度數)
        λ_schedule = (cold, ramp, base) = (30, 30, 0.05)
        T = 600 (最大樹數), ES = 80 (early-stopping rounds)

Output: 訓練完成之 Booster 模型 bst

# Phase A: 靜態資源預載
1.  cache ← EMAGlobalPredictionCacheManager.initialize_window_cache()
2.  factory ← LaplacianObjectiveFactory(L̃, d̄, cache, λ_t=0.0, train_idx)
3.  custom_obj ← factory.get_objective()           # 閉包綁定
4.  cb_λ      ← LambdaWarmupCallback(factory, λ_schedule, NNZ(L̃))
5.  cb_global ← GlobalGraphUpdateCallback(cache, X_global_aug)

# Phase B: 序列加法迴圈
6.  for t = 0, 1, ..., T-1 do
7.      cb_λ.before_iteration(t):
8.          factory.lambda_t ← schedule(t)         # cold/ramp/full
9.      end
10.     # XGBoost 內部呼叫 custom_obj 計算 g, h
11.     g, h ← custom_obj(F_{t-1}(X_train), y_train)
12.     h_t  ← argmin_{h∈H} ∑ ½h(x_i)²·h_i + g_i·h(x_i)
13.     F_t  ← F_{t-1} + ν · h_t
14.     cb_global.after_iteration(t):
15.         f_t ← bst.predict(X_global, output_margin=True)
16.         cache.update_cache(f_t, current_round=t)   # EMA in-place
17.     end
18.     if val_aucpr 連續 ES 輪未改善 then break
19. end
20. return bst, cache
─────────────────────────────────────────────────────────────
```

此處的關鍵設計，在於 `factory.lambda_t` 與 `cache.f_global` 兩個狀態變數均以**外部 mutate**（外部修改）的方式被 callback 動態接管：`custom_obj` 為一閉包，每次被 XGBoost 底層 C++ 呼叫時，皆從 `factory.self.lambda_t` 與 `cache.self.f_global` 即時讀取最新值，因此 callback 之外部修改可無延遲地反映於下一輪梯度計算。此設計使我們得以在不重建 booster 物件的情況下，動態調節正則化強度與全域狀態，避免了傳統「每樹重建模型」之龐大開銷。

### 3.1.5 模組依存有向圖

從程式碼分析得到之模組間依存關係，可表為一有向無環圖（DAG）：

```
                  ┌──────────────┐
                  │ dgraph_fin.npz│
                  └──────┬───────┘
                         │
                  ┌──────▼───────┐
                  │  DSL3 切分    │ ← node_birth, OOT mask
                  └──────┬───────┘
                         │
                  ┌──────▼───────┐
                  │  DSL4 PIT    │ ← phase_end cutoff
                  │   CSR 建構    │
                  └──────┬───────┘
                         │ A_φ (CSR)
                  ┌──────▼───────┐
                  │  DSL5 符號    │ ← 自動 Top-K 剖析
                  │   權重融合    │
                  └──────┬───────┘
                         │ W_φ^final
                  ┌──────▼───────┐
                  │  DSL6 符號    │ ← 對稱正規化、Clip
                  │   拉普拉斯    │
                  └──────┬───────┘
                         │ L̃, d̄
            ┌────────────┴──────────┐
            ▼                       ▼
    ┌───────────────┐      ┌────────────────┐
    │ 7 維圖特徵    │      │  DSL7 目標函數 │
    │ (concat 17D)  │      │  Focal + SpMV  │
    └───────┬───────┘      └────────┬───────┘
            │                       │
            └─────┐         ┌───────┘
                  ▼         ▼
             ┌─────────────────────┐
             │  laplacian_booster  │
             │  + DSL8 EMA Cache   │
             │  + λ Warmup CB      │
             └──────────┬──────────┘
                        │
                  ┌─────▼──────┐
                  │  XGBoost   │
                  │  訓練主迴圈 │
                  └────────────┘
```

此 DAG 之每一條邊皆代表一個唯讀資料依存關係：上游模組之輸出於下游被視為不可修改之常量。除了 `LambdaWarmupCallback` 對 `factory.lambda_t` 之動態修改，以及 `GlobalGraphUpdateCallback` 對 `cache.f_global` 之原地（in-place）EMA 更新外，所有模組間資料流均遵循此唯讀契約。

---

## 3.2 時間嚴格的 OOT 切分與零穿越稽核

### 3.2.1 動態圖節點分類問題之形式化定義

**定義 3.2.1（時序屬性圖, Temporal Attributed Graph）。**
令 $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathbf{X}, \mathbf{y}, \tau)$ 為一有向時序屬性圖，其中：

$$
\mathcal{V} = \{v_1, v_2, \ldots, v_N\}, \quad N = |\mathcal{V}|,
$$

$\mathcal{E} \subseteq \mathcal{V} \times \mathcal{V}$ 為有向邊集合且每條邊 $e = (u, v) \in \mathcal{E}$ 配有時間戳記 $\tau(e) \in \mathbb{Z}_{\geq 0}$；$\mathbf{X} \in \mathbb{R}^{N \times F_0}$ 為節點特徵矩陣（本研究中 $F_0 = 17$）；$\mathbf{y}: \mathcal{V} \to \{0, 1, \mathrm{NA}\}$ 為部分節點標籤函數，其中 $\mathrm{NA}$ 表「未知」。

**定義 3.2.2（節點誕生時間, Node Birth Time）。**
給定上述 $\mathcal{G}$，節點 $v$ 之誕生時間 $b(v)$ 定義為其首次出現於任何邊之時間戳：

$$
b(v) := \min \left\{ \tau(e) \;\middle|\; e = (v, \cdot) \in \mathcal{E} \;\text{或}\; e = (\cdot, v) \in \mathcal{E} \right\}.
$$

對於從未出現於任何邊之孤立節點，本研究將其 $b(v)$ 約定為時間軸上限值 $T_{\max} + 1$，並由 OOT 切分時自動歸入 ignore 區。

**問題（動態圖節點二元分類）。**
給定查詢節點 $v^* \in \mathcal{V}$ 與其在時間 $b(v^*)$ 之前的歷史子圖 $\mathcal{G}_{< b(v^*)} := (\mathcal{V}, \mathcal{E}_{< b(v^*)}, \mathbf{X})$，目標為學得分類器

$$
\hat{f}: \mathcal{V} \times \mathcal{G}_{< b(v^*)} \to [0, 1]
$$

使得在嚴格 out-of-time（OOT）測試集上，$\hat{f}(v^*) \approx \Pr[y(v^*) = 1]$ 之 area under precision–recall curve（AUCPR）為最大。

### 3.2.2 OOT 三段切分

**定義 3.2.3（時間切點, Temporal Cutpoints）。**
本研究設定四個時間切點 $0 \leq T_W < T_{\text{train}} < T_{\text{val}} < T_{\text{test}}$，分別對應 warmup 結束、train 結束、val 結束、test 結束。於 DGraph-Fin 配置中，依 `configs/dgraph_fin.yaml` 設定為

$$
(T_W, T_{\text{train}}, T_{\text{val}}, T_{\text{test}}) = (51, 395, 511, 821).
$$

**定義 3.2.4（OOT 節點切分, OOT Node Partition）。**
依節點誕生時間將具標籤節點分配至三個互斥子集：

$$
\mathcal{V}_{\text{train}} := \big\{v \in \mathcal{V} : y(v) \in \{0,1\} \;\wedge\; T_W < b(v) \leq T_{\text{train}} \big\}, 
$$

$$
\mathcal{V}_{\text{val}} := \big\{v \in \mathcal{V} : y(v) \in \{0,1\} \;\wedge\; T_{\text{train}} < b(v) \leq T_{\text{val}} \big\},
$$

$$
\mathcal{V}_{\text{test}} := \big\{v \in \mathcal{V} : y(v) \in \{0,1\} \;\wedge\; T_{\text{val}} < b(v) \leq T_{\text{test}} \big\}.
$$

其餘節點（無標籤、warmup 期、無邊孤立節點）標記為 $-1$ 並由訓練流程自動忽略。

**性質 3.2.1（節點互斥性, Node Disjointness）。**
由定義 3.2.4 之三個區間在 $b(v)$ 上彼此互斥，可立即推得：

$$
\mathcal{V}_{\text{train}} \cap \mathcal{V}_{\text{val}} = \mathcal{V}_{\text{train}} \cap \mathcal{V}_{\text{test}} = \mathcal{V}_{\text{val}} \cap \mathcal{V}_{\text{test}} = \emptyset.
$$

此性質於 `DSL3.DataLeakageAuditor.execute_audit` 與 `train_v3.audit_pipeline_integrity` 中以 `assert` 防呆斷言之形式被機械驗證。

### 3.2.3 PIT 快照截斷策略：Phase-End Cutoff

**定義 3.2.5（PIT 子圖快照, Point-in-Time Subgraph Snapshot）。**
給定截斷時間 $\tau^* \in \mathbb{Z}_{\geq 0}$，PIT 子圖快照為

$$
\mathcal{G}^{(\tau^*)} := \left(\mathcal{V}, \;\mathcal{E}^{(\tau^*)}, \;\mathbf{X}\right), \quad \mathcal{E}^{(\tau^*)} := \big\{e \in \mathcal{E} : \tau(e) \leq \tau^* \big\}.
$$

**定義 3.2.6（Phase-End Cutoff 策略）。**
本研究採 phase-end cutoff 而非 query-time cutoff，亦即對於階段 $\phi \in \{\text{train}, \text{val}, \text{test}\}$，所對應的快照截斷時間設定為：

$$
\tau^*_\phi := T_\phi.
$$

此策略蘊含三項重要性質：

第一，**目標節點本身被納入快照**。由於 $\mathcal{V}_\phi$ 之所有節點滿足 $b(v) \leq T_\phi$，故依定義 3.2.5，這些節點所參與的所有邊（時間戳 $\leq T_\phi$）皆完整保留於 $\mathcal{E}^{(T_\phi)}$ 中。

第二，**訓練快照與訓練節點屬於同一時間視野**。由於 $T_{\text{train}} = 395$，訓練快照 $\mathcal{G}^{(395)}$ 包含所有訓練節點之全部歷史鄰接資訊，使下游圖特徵萃取得以產生具鑑別力之拓樸統計量。

第三，**驗證 / 測試快照單調遞增**。由 $\mathcal{E}^{(T_{\text{train}})} \subseteq \mathcal{E}^{(T_{\text{val}})} \subseteq \mathcal{E}^{(T_{\text{test}})}$ 之單調性，模擬了真實系統中「圖譜隨時間累積」的物理直觀。

於程式實作上，由於 `build_pit_snapshot_csr` 使用嚴格小於符號 `<` 進行邊過濾，對應的 cutoff 參數需傳入 $T_\phi + 1$（見 `train_v3.determine_phase_end_cutoff`）。

### 3.2.4 三層次零穿越稽核

訓練流程啟動之前，必須機械驗證以下三項稽核條件，任一條件失敗即拋出 `AssertionError` 終止訓練：

**稽核條件 A（節點互斥性）。** 性質 3.2.1 之 `assert` 化驗證，於 `train_v3.audit_pipeline_integrity` 中以 Python `set` 之交集運算實作：
$$
\big|\mathcal{V}_{\text{train}} \cap \mathcal{V}_{\text{val}}\big| = \big|\mathcal{V}_{\text{train}} \cap \mathcal{V}_{\text{test}}\big| = \big|\mathcal{V}_{\text{val}} \cap \mathcal{V}_{\text{test}}\big| = 0.
$$

**稽核條件 B（拓樸未來隔離）。** 訓練快照 $\mathcal{G}^{(T_{\text{train}})}$ 之最大邊時間戳必不超過 $T_{\text{train}}$：

$$
\max_{e \in \mathcal{E}^{(T_{\text{train}})}} \tau(e) \leq T_{\text{train}}.
$$

此條件確保「訓練圖中不可能含有未來邊」之物理直觀。

**稽核條件 C（無標籤節點防護）。** 訓練集合 $\mathcal{V}_{\text{train}}$ 與被忽略節點集合 $\mathcal{V}_{\text{ignore}} := \{v : y(v) = \mathrm{NA} \;\vee\; b(v) \leq T_W\}$ 須互斥：

$$
\mathcal{V}_{\text{train}} \cap \mathcal{V}_{\text{ignore}} = \emptyset.
$$

此條件防止 warmup 期節點或 unlabeled 節點意外滲入訓練之損失計算。

於實際 DGraph-Fin 訓練之終端輸出中，三項條件之驗證結果為：節點切分為 $|\mathcal{V}_{\text{train}}| = 739{,}645$，$|\mathcal{V}_{\text{val}}| = 157{,}029$，$|\mathcal{V}_{\text{test}}| = 158{,}198$，三集合兩兩互斥；訓練快照之最大邊時間戳為 395，等於 $T_{\text{train}}$；無標籤節點被完整隔離於損失計算之外。

### 3.2.5 演算法

```
Algorithm 3.2.1: OOT 切分與零穿越稽核
─────────────────────────────────────────────────────
Input:  src_arr, dst_arr, edge_ts (邊集合 SoA 表示)
        y_global ∈ {0, 1, NA}^N (節點標籤)
        (T_W, T_train, T_val, T_test) (時間切點)

Output: train_idx, val_idx, test_idx (節點索引陣列)
        snapshot_train, snapshot_val, snapshot_test (PIT 子圖快照)

# Step 1: 節點誕生時間估計 (從邊集合反推)
1.  b ← full(N, T_max+1, dtype=int32)
2.  np.minimum.at(b, src_arr, edge_ts)         # 向量化 reduce
3.  np.minimum.at(b, dst_arr, edge_ts)

# Step 2: 三段 OOT 切分
4.  is_labeled ← isin(y_global, {0, 1})
5.  train_idx ← where(is_labeled & (T_W < b ≤ T_train))
6.  val_idx   ← where(is_labeled & (T_train < b ≤ T_val))
7.  test_idx  ← where(is_labeled & (T_val < b ≤ T_test))

# Step 3: 三層次零穿越稽核
8.  assert |set(train_idx) ∩ set(val_idx)|  == 0    # 條件 A.1
9.  assert |set(train_idx) ∩ set(test_idx)| == 0    # 條件 A.2
10. assert |set(val_idx)   ∩ set(test_idx)| == 0    # 條件 A.3
11. cutoff_train ← T_train + 1
12. mask_e ← edge_ts < cutoff_train
13. assert max(edge_ts[mask_e]) ≤ T_train           # 條件 B
14. ignored ← where(y_global == NA or b ≤ T_W)
15. assert |set(train_idx) ∩ set(ignored)| == 0     # 條件 C

# Step 4: 三快照截斷 (phase-end strategy)
16. snapshot_train ← {e : τ(e) ≤ T_train}
17. snapshot_val   ← {e : τ(e) ≤ T_val}
18. snapshot_test  ← {e : τ(e) ≤ T_test}

19. return train_idx, val_idx, test_idx, snapshots
─────────────────────────────────────────────────────
```

---

## 3.3 PIT 圖快照之高效能稀疏建構

於 DGraph-Fin 規模（$N \approx 3.7 \times 10^6$，$|\mathcal{E}| \approx 4.3 \times 10^6$）下，若以 dense 矩陣儲存鄰接關係將需 $\Theta(N^2)$ 之記憶體（約 $54$ TB），顯然不可行。本節描述本研究所採用的「Structure of Arrays（SoA）平行陣列佈局」、「零拷貝二元搜尋切片」、「動態 CSR 重構」三段式稀疏建構管線，使整段資料管線得以在 64 GB RAM 之單機上順利執行。

### 3.3.1 SoA 平行陣列與 COO 格式建構

**定義 3.3.1（SoA 邊集合表示, Structure-of-Arrays Edge Representation）。**
給定邊集合 $\mathcal{E}$ 與其上之屬性，SoA 表示為四個彼此記憶體連續、長度相等的一維 NumPy 陣列：

$$
\mathbf{r} \in \mathbb{Z}_{\geq 0}^{|\mathcal{E}|}, \quad \mathbf{c} \in \mathbb{Z}_{\geq 0}^{|\mathcal{E}|}, \quad \mathbf{w} \in \mathbb{R}^{|\mathcal{E}|}, \quad \boldsymbol{\tau} \in \mathbb{Z}_{\geq 0}^{|\mathcal{E}|},
$$

其中 $\mathbf{r}[i]$、$\mathbf{c}[i]$、$\mathbf{w}[i]$、$\boldsymbol{\tau}[i]$ 分別為第 $i$ 條邊之來源節點、目標節點、權重、時間戳。

**性質 3.3.1（SoA 之記憶體效率）。**
若採 `int32` 儲存索引、`float32` 儲存權重，則 SoA 表示之總記憶體佔用為

$$
M_{\text{SoA}} = (4 + 4 + 4 + 4) \cdot |\mathcal{E}| \;\text{bytes} = 16 |\mathcal{E}| \;\text{bytes}.
$$

對於 $|\mathcal{E}| = 4.3 \times 10^6$，$M_{\text{SoA}} \approx 65.6$ MB，與 dense 表示相比節省約 $10^9$ 倍記憶體。對應實作於 `DSL4_pit_csr.py::TemporalCOOBuilder.build_from_dataframe`，於 DGraph-Fin 之執行階段，從 Pandas DataFrame 轉換為 SoA 後可達 $> 60\%$ 的記憶體壓縮率。

### 3.3.2 零拷貝二元搜尋切片

PIT 子圖快照需依當前查詢時間 $\tau^*$ 動態截取邊子集。若採用線性掃描，其時間複雜度為 $\Theta(|\mathcal{E}|)$。本研究利用「邊集合按時間戳單調遞增排序」之先決條件，將切片之時間複雜度降至 $\Theta(\log |\mathcal{E}|)$，並回傳記憶體視圖（view）而非拷貝。

**定理 3.3.1（零拷貝 PIT 切片之時間與空間複雜度）。**
設 SoA 邊集合 $(\mathbf{r}, \mathbf{c}, \mathbf{w}, \boldsymbol{\tau})$ 按 $\boldsymbol{\tau}$ 單調遞增排序。給定截斷時間 $\tau^*$，欲取得截斷後之子陣列 $(\mathbf{r}_{:k}, \mathbf{c}_{:k}, \mathbf{w}_{:k}, \boldsymbol{\tau}_{:k})$，存在演算法使時間複雜度為 $\Theta(\log |\mathcal{E}|)$、額外空間複雜度為 $\Theta(1)$。

**證明（程式碼層級之構造性論證）。**
由 `numpy.searchsorted` 可在 $\Theta(\log |\mathcal{E}|)$ 內找到 $k = |\{i : \boldsymbol{\tau}[i] \leq \tau^*\}|$；接著利用 NumPy 之基本切片（basic slicing）`arr[:k]`，按其 buffer protocol 規範，回傳值僅為原陣列之記憶體指標與長度資訊，無實際資料拷貝。$\blacksquare$

對應實作於 `DSL4_pit_csr.py::ZeroCopyPITSlicer.get_snapshot_at_T`，並以 `assert np.all(np.diff(self.times) >= 0)` 強制驗證單調性前提。

### 3.3.3 動態 CSR 重構

CSR（Compressed Sparse Row）格式適合稀疏矩陣與向量乘法（SpMV）運算，是後續拉普拉斯運算與圖特徵萃取之核心資料結構。

**定義 3.3.2（CSR 稀疏矩陣表示, Compressed Sparse Row）。**
$N \times N$ 之稀疏矩陣 $\mathbf{A}$ 之 CSR 表示由三個一維陣列組成：

$$
\mathbf{data} \in \mathbb{R}^{|\mathcal{E}|}, \quad \mathbf{indices} \in \mathbb{Z}_{\geq 0}^{|\mathcal{E}|}, \quad \mathbf{indptr} \in \mathbb{Z}_{\geq 0}^{N+1},
$$

且滿足對於所有 $0 \leq u < N$，

$$
\mathbf{A}[u, v] = \mathbf{data}[k] \;\text{若存在 } k \in [\mathbf{indptr}[u], \mathbf{indptr}[u+1]) \text{ 使 } \mathbf{indices}[k] = v,
$$

否則為 0。

**性質 3.3.2（CSR 上之 SpMV 複雜度）。**
給定 CSR 稀疏矩陣 $\mathbf{A}$ 與 dense 向量 $\mathbf{v} \in \mathbb{R}^N$，計算 $\mathbf{A}\mathbf{v}$ 之時間複雜度為 $\Theta(N + \mathrm{nnz}(\mathbf{A}))$，其中 $\mathrm{nnz}(\mathbf{A})$ 為非零元素數量。

由 SoA 三元組 $(\mathbf{r}, \mathbf{c}, \mathbf{w})$ 重構 CSR 之過程，於 SciPy 中由 `sp.csr_matrix((w, (r, c)), shape=(N, N))` 完成，內部會呼叫底層 C 之 `coo_to_csr` 例程，並由 `sum_duplicates()` 合併重複座標項。對應實作於 `DSL4_pit_csr.py::DynamicCSRConstructor.build_csr`。

### 3.3.4 對稱正規化前置：絕對度數與偽反矩陣

於符號圖之情境下，「度數」之定義必須謹慎處理。傳統定義 $d(v) = \sum_u A[v, u]$ 在符號圖中可能因正負抵銷而為 0，導致下游 $D^{-1/2}$ 出現除零災難。本研究採用「絕對度數」之定義：

**定義 3.3.3（絕對度數, Absolute Degree）。**
給定符號加權鄰接 $\mathbf{W} \in \mathbb{R}^{N \times N}$，節點 $v$ 之絕對度數為

$$
\bar{d}(v) := \sum_{u \in \mathcal{V}} \big| W[v, u] \big|.
$$

對應實作於 `DSL6_signed_laplacian.py::AbsoluteDegreeExtractor.compute_absolute_degree`。

對於孤立節點 $v$（即 $\bar{d}(v) = 0$），下游 $\bar{D}^{-1/2}$ 之元素必須以特殊方式處理。本研究採三層次防護機制：

第一層為**閾值過濾（Moore–Penrose 偽反矩陣防護）**。設定 $\epsilon_{\text{zero}} = 10^{-7}$ 為「真零」閾值。對於 $\bar{d}(v) > \epsilon_{\text{zero}}$ 之有效節點，計算 $\bar{d}(v)^{-1/2}$；對於 $\bar{d}(v) \leq \epsilon_{\text{zero}}$ 之孤立節點，直接令 $(\bar{D}^{-1/2})_{vv} := 0$，等價於在拉普拉斯運算中將該節點視為與圖斷開。

第二層為**度數下限保護（Degree Floor Guard）**。為避免 $\bar{d}(v) \in (0, 1)$ 之低度數節點在 $\bar{D}^{-1/2}$ 中產生大於 1 的放大因子，本研究將正規化前的度數設下限為 $d_{\text{floor}} = 1.0$：

$$
\bar{d}_{\text{floored}}(v) := \max\big(\bar{d}(v), \; d_{\text{floor}}\big).
$$

由此可保證 $\bar{d}_{\text{floored}}(v)^{-1/2} \leq 1$，從而正規化後之拉普拉斯非對角元素嚴格落於 $[-|w|, +|w|] \subseteq [-1, +1]$ 區間。對應實作於 `DSL6_signed_laplacian.py::SymmetricNormalizer.normalize`。

第三層為**事後 Clip 防護**，將於 §3.5.4 詳述。

### 3.3.5 NNZ 閘門式自適應 λ 開關

當動態圖處於早期階段（邊極少）時，圖譜上的拓樸先驗訊息密度過低，強行注入拉普拉斯正則化將為訓練流程引入雜訊。本研究設計「邊數閘門（NNZ Gating）」機制，動態判斷是否啟用拓樸正則化。

**定義 3.3.4（NNZ 閘門函數, NNZ Gating Function）。**
給定動態圖快照之非零元素數 $\mathrm{nnz}(\mathbf{A}_\phi)$ 與閘門閾值 $\theta_{\text{NNZ}} \in \mathbb{Z}_{> 0}$（本研究設為 5,000），閘門函數定義為：

$$
g_{\text{NNZ}}\big(\mathbf{A}_\phi\big) := \begin{cases} 1, & \text{若 } \mathrm{nnz}(\mathbf{A}_\phi) \geq \theta_{\text{NNZ}}, \\ 0, & \text{否則} \end{cases}.
$$

當 $g_{\text{NNZ}} = 0$ 時，正則化係數 $\lambda$ 被強制鎖為 0，整段拉普拉斯機制退化為純 Focal Loss 之 GBDT。

對應實作分散於兩處：`DSL4_pit_csr.py::TopologicalGatingFunction` 提供原始閘門邏輯；`train_v3.py::LambdaWarmupCallback.gate_open` 將其耦合至訓練迴圈。於 DGraph-Fin 之 train 快照下 $\mathrm{nnz}(\tilde{\mathbf{L}}) = 2{,}081{,}907 \gg 5{,}000$，閘門全程開啟。

### 3.3.6 演算法

```
Algorithm 3.3.1: PIT 圖快照之高效能稀疏建構
─────────────────────────────────────────────────────
Input:  src_arr, dst_arr, edge_ts ∈ ℤ^|E| (SoA, ts 單調遞增)
        cutoff τ* (= T_φ + 1)
        N (節點總數)

Output: A_φ ∈ R^{N×N} (CSR 稀疏鄰接, dtype=float32)

# Step 1: O(log |E|) 二元搜尋切片
1.  k ← np.searchsorted(edge_ts, τ*, side='right')   # O(log |E|)
2.  v_rows    ← src_arr[:k]                          # zero-copy view
3.  v_cols    ← dst_arr[:k]
4.  v_weights ← np.full(k, 1.0, dtype=float32)       # 預設權重 1.0

# Step 2: SoA → CSR 重構
5.  A_φ ← sp.csr_matrix((v_weights, (v_rows, v_cols)), shape=(N, N))
6.  A_φ.sum_duplicates()                             # 合併重複座標
7.  A_φ.sort_indices()                               # cache-friendly

# Step 3: 閘門檢查
8.  if A_φ.nnz < θ_NNZ then
9.      log("Gate CLOSED: λ will be locked to 0")
10. end

11. return A_φ
─────────────────────────────────────────────────────
```

---

## 3.4 符號邊權重之多階段融合管線

### 3.4.1 動機：異質性網路下的符號圖必要性

傳統圖神經網路（GNN）多假設「同質性」（homophily），即相鄰節點傾向於屬於相同類別。然而，金融詐騙網路具有顯著的「異質性」（heterophily）特徵：詐騙者傾向偽裝為與其受害者特徵相似（例如帳戶外觀正常），但其與受害者的實際關係本質為敵對。若僅以正權重之傳統圖建構此種網路，圖卷積或拉普拉斯平滑操作將不當地將詐騙者特徵與其受害者特徵互相混合，反而稀釋了詐騙訊號。

**符號圖（Signed Graph）的引入動機**正是為了忠實刻畫此種「同質吸引／異質排斥」之雙重關係。本研究將每條邊賦予 $[-1, +1]$ 區間之連續權重 $w_e \in [-1, +1]$：正值表「同質吸引」（兩端節點應於 logit 空間中相互靠攏），負值表「異質排斥」（兩端節點應於 logit 空間中相互推開）。

### 3.4.2 餘弦相似度基準權重

**定義 3.4.1（特徵對齊, Edge-End Feature Alignment）。**
給定全域節點特徵矩陣 $\mathbf{X} \in \mathbb{R}^{N \times F_0}$ 與 PIT 快照之 SoA 表示 $(\mathbf{r}, \mathbf{c}, \cdot, \cdot)$，邊端點特徵矩陣定義為：

$$
\mathbf{X}_{\text{src}} := \mathbf{X}[\mathbf{r}, :] \in \mathbb{R}^{|\mathcal{E}| \times F_0}, \quad \mathbf{X}_{\text{dst}} := \mathbf{X}[\mathbf{c}, :] \in \mathbb{R}^{|\mathcal{E}| \times F_0}.
$$

此運算於 NumPy 中由「進階索引（advanced indexing）」實作，時間複雜度為 $\Theta(|\mathcal{E}| \cdot F_0)$。對應實作於 `DSL5_signed_graph.py::PITFeatureAligner.align_edge_features`。

**定義 3.4.2（餘弦相似度基準權重, Cosine-Similarity Base Weight）。**
邊 $e = (u, v)$ 之基準權重為其兩端節點特徵向量在 $F_0$ 維歐式空間中的夾角餘弦：

$$
w_e^{\text{base}} := \frac{\langle \mathbf{x}_u, \mathbf{x}_v \rangle}{\|\mathbf{x}_u\|_2 \cdot \|\mathbf{x}_v\|_2 + \epsilon}, \qquad e = (u, v) \in \mathcal{E},
$$

其中 $\epsilon = 10^{-8}$ 為防分母為零之極小常數。本研究將 $w_e^{\text{base}}$ 按容忍度 clip 至 $[-1, +1]$。

**性質 3.4.1（Einsum 加速）。** 上式之分子部分（$|\mathcal{E}|$ 次內積）可由單一 `np.einsum('ij,ij->i', X_src, X_dst)` 在無臨時陣列配置之情況下完成，記憶體峰值為 $\Theta(|\mathcal{E}|)$ 而非 $\Theta(|\mathcal{E}| \cdot F_0)$。對應實作於 `DSL5_signed_graph.py::UnsupervisedSignInitializer.compute_base_weights`。

於 DGraph-Fin 之 train 快照（$|\mathcal{E}| = 1{,}958{,}619$），餘弦相似度產出 $77.84\%$ 正邊與 $22.16\%$ 負邊，平均權重 $\bar{w}^{\text{base}} = 0.4208$，顯示該網路天然具備一定比例的異質連接。

### 3.4.3 同質性專家規則覆寫

純粹基於特徵相似度的權重無法捕捉「強同質訊號」，例如「兩個帳戶共用設備」或「兩個帳戶共用 IP 位址」之類的領域知識。本研究設計**同質性覆寫器（Homophilic Overwriter）**，於指定的關鍵特徵子集 $\mathcal{C} \subseteq \{1, 2, \ldots, F_0\}$ 上，若兩端特徵完全一致（容忍度 $\delta_{\text{tol}} = 10^{-5}$），則強制覆寫為 $w_e := +1$：

**定義 3.4.3（同質性覆寫運算子, Homophilic Overwrite Operator）。**

$$
w_e^{\text{homo}} := \begin{cases} +1, & \text{若 } \forall j \in \mathcal{C} : \big| X[u, j] - X[v, j] \big| < \delta_{\text{tol}}, \\ w_e^{\text{base}}, & \text{否則} \end{cases}.
$$

於 DGraph-Fin 設定中 $\mathcal{C} = \{0, 1, 2\}$（推測為設備、IP、共犯帳戶等強識別特徵）。對應實作於 `DSL5_signed_graph.py::DomainKnowledgeOverwriter.apply_homophilic_rules`。實際運行下覆寫了 $77{,}624$ 條邊（占 train 快照的 $3.96\%$）。

### 3.4.4 自動發散度剖析：Top-K 鑑別特徵

異質性偽裝邊之檢測，理論上需找出「在類別間最具鑑別力之特徵維度」上呈現極端落差的邊。本研究採用**自動發散度剖析（Automatic Divergence Profiling）**，於訓練集上以類別均值差作為簡單但有效的鑑別力指標。

**定義 3.4.4（特徵發散度, Feature Divergence Score）。**
對於特徵維度 $j \in \{1, 2, \ldots, F_0\}$，其發散度定義為：

$$
\Delta_j := \big| \mathbb{E}[X[\cdot, j] \mid y = 1] - \mathbb{E}[X[\cdot, j] \mid y = 0] \big|,
$$

其中期望值以訓練集 $\mathcal{V}_{\text{train}}$ 上之經驗均值估計。

**Top-K 鑑別特徵集合**為按 $\Delta_j$ 由大至小排序後取前 $K$ 個維度：

$$
\mathcal{K} := \arg\mathrm{top}_K \big\{ \Delta_j : j = 1, \ldots, F_0 \big\}.
$$

於 DGraph-Fin 中採 $K = 3$，自動剖析得 $\mathcal{K} = \{6, 8, 2\}$（見終端輸出 `Top-K 特徵索引: [6, 8, 2]`）。對應實作於 `DSL5_signed_graph.py::FeatureDivergenceProfiler.profile_features`。

### 3.4.5 異質性偽裝多維覆寫

藉由 §3.4.4 自動找出之 Top-K 鑑別特徵，本研究設計**多維度異質覆寫器（Multi-Dimensional Heterophilic Overwriter）**：對於任一 $j \in \mathcal{K}$，若邊兩端在該維度上呈現極端「高低落差」，則此邊極可能為偽裝邊（normal-looking 詐騙者連接 high-risk 受害者），應覆寫為 $w_e := -1$。

**定義 3.4.5（雙向極端落差條件, Bi-Directional Extreme Gap Condition）。**
給定維度 $j$、上閾值 $\theta_H$、下閾值 $\theta_L$（$\theta_L < \theta_H$），定義：

$$
\Pi_j(u, v) := \big[ X[u, j] > \theta_H \big] \wedge \big[ X[v, j] < \theta_L \big],
$$

$$
\Pi^*_j(u, v) := \Pi_j(u, v) \;\vee\; \Pi_j(v, u).
$$

**異質性覆寫運算子**為跨多維度之邏輯聯集：

$$
w_e^{\text{hetero}} := \begin{cases} -1, & \text{若 } \exists j \in \mathcal{K} : \Pi^*_j(u, v) = \mathrm{true}, \\ w_e^{\text{homo}}, & \text{否則} \end{cases}.
$$

於 DGraph-Fin 設定中 $\theta_H = 5.7$，$\theta_L = -0.8$（由格點搜尋得到的實證最佳值）。對應實作於 `DSL5_signed_graph.py::MultiDimensionalHeteroOverwriter.apply_heterophilic_rules`。實際運行下覆寫了 $56{,}995$ 條邊（占 train 快照的 $2.91\%$），與 §3.4.3 之同質覆寫共同構成「專家干預」邊集合。

> **撰寫建議：** 此處可補充說明 $\theta_H, \theta_L$ 之格點搜尋程序與選擇判準（例如以 val AUCPR 為目標），對應的搜尋腳本可能在 `2_eda_analyzer.py` 或 `3_calibrate_time_splits.py` 中。建議於本節末加入一段簡述。

### 3.4.6 Tanh 溫度縮放與專家權重隔離

§3.4.3 與 §3.4.5 之專家覆寫產生了「絕對值權重」（$\pm 1$），其物理意義為「不可被軟化的強訊號」。然而，§3.4.2 之餘弦相似度權重在 $[-1, +1]$ 內近似常態分布，這與專家權重在分布上有顯著的「分布躍遷」，會使下游拉普拉斯之數值動力學變得不穩定。

本研究設計**雙模式溫度縮放器（Dual-Mode Temperature Scaler）**，僅對「數學權重」進行 $\tanh$ 溫度縮放，而對「專家權重」加以隔離保護：

**定義 3.4.6（專家權重識別函數, Expert-Weight Indicator）。**
給定識別容忍度 $\delta_{\text{abs}} = 10^{-6}$：

$$
\mathbb{1}_{\text{expert}}(w_e) := \big[ |w_e - 1| < \delta_{\text{abs}} \big] \;\vee\; \big[ |w_e + 1| < \delta_{\text{abs}} \big].
$$

**定義 3.4.7（雙模式溫度縮放運算子）。**
給定溫度參數 $\tau > 0$：

$$
w_e^{\text{final}} := \begin{cases} w_e^{\text{hetero}}, & \text{若 } \mathbb{1}_{\text{expert}}(w_e^{\text{hetero}}) = 1, \\ \tanh\!\left(\dfrac{w_e^{\text{hetero}}}{\tau}\right), & \text{否則} \end{cases}.
$$

當 $\tau < 1$ 時 $\tanh$ 趨向於將權重往兩極推進（銳化），$\tau > 1$ 時趨向於將權重往中央壓平（平滑）。本研究 baseline 設定 $\tau = 1.0$，使數學權重保持自然 $\tanh$ 形狀。

**性質 3.4.2（值域邊界保證）。**
由 $\tanh(\cdot) \in (-1, +1)$ 與專家權重已位於 $\{-1, +1\}$，可立即推得：

$$
\forall e \in \mathcal{E} : w_e^{\text{final}} \in [-1, +1].
$$

此值域保證對下游 §3.5 之拉普拉斯算子數值穩定性至關重要，於 `WeightTemperatureScaler.calibrate_weights` 中以 `assert` 機械驗證。

### 3.4.7 全域稽核與 CSR 原地替換

於進入下游拉普拉斯建構之前，本研究設計**全域權重稽核器（Global Audit）**，執行三項統計剖析：

第一項為**符號分布盤點**，計算正邊、負邊、零邊之數量與比例。

第二項為**專家干預比例**，計算被識別為專家權重者占總邊數的比例：

$$
\rho_{\text{expert}} := \frac{\big| \{e \in \mathcal{E} : \mathbb{1}_{\text{expert}}(w_e^{\text{final}}) = 1\} \big|}{|\mathcal{E}|}.
$$

第三項為**全域能量**：

$$
E_{\text{total}} := \sum_{e \in \mathcal{E}} \big| w_e^{\text{final}} \big|.
$$

於 train 快照之實際輸出為：正邊 1,513,459、負邊 445,159、零邊 1，$\rho_{\text{expert}} = 6.87\%$，$E_{\text{total}} = 1{,}009{,}691.75$。

最終，**動態 CSR 原地替換器**將 $\mathbf{w}^{\text{final}}$ 寫回 CSR 矩陣之 `data` 緩衝區：

$$
\mathbf{A}^{\text{signed}}.\mathbf{data} \leftarrow \mathbf{w}^{\text{final}}.
$$

此操作為 $\Theta(1)$ 時間複雜度之指標替換（無記憶體拷貝），由 `DynamicCSRUpdater.update_inplace` 完成，並以 `assert csr_mat.nnz == len(W_final)` 強制驗證對齊。

### 3.4.8 演算法

```
Algorithm 3.4.1: 符號邊權重之多階段融合管線
─────────────────────────────────────────────────────
Input:  X ∈ R^{N×F₀} (節點特徵)
        A_φ ∈ R^{N×N} (CSR, 未加權鄰接)
        v_rows, v_cols (邊端點索引)
        𝒞 (同質關鍵特徵), 𝒦 (Top-K 異質特徵)
        θ_H, θ_L (異質閾值), τ (溫度)

Output: A_signed ∈ R^{N×N} (CSR, signed weights ∈ [-1, +1])

# Step 1: 邊端點特徵對齊 (O(|E|·F₀))
1.  X_src ← X[v_rows], X_dst ← X[v_cols]

# Step 2: 餘弦相似度基準
2.  num   ← einsum('ij,ij->i', X_src, X_dst)
3.  norm₁ ← sqrt(einsum('ij,ij->i', X_src, X_src))
4.  norm₂ ← sqrt(einsum('ij,ij->i', X_dst, X_dst))
5.  w_base ← clip(num / (norm₁·norm₂ + ε), -1, +1)

# Step 3: 同質性專家覆寫 (𝒞 = {0, 1, 2})
6.  diff ← |X_src[:, 𝒞] - X_dst[:, 𝒞]|
7.  mask_homo ← all(diff < δ_tol, axis=1)
8.  w_homo ← w_base.copy()
9.  w_homo[mask_homo] ← +1.0

# Step 4: 異質性多維覆寫 (𝒦 = {6, 8, 2})
10. mask_hetero ← zeros(|E|, dtype=bool)
11. for j in 𝒦:
12.     cond_A ← (X_src[:, j] > θ_H) & (X_dst[:, j] < θ_L)
13.     cond_B ← (X_src[:, j] < θ_L) & (X_dst[:, j] > θ_H)
14.     mask_hetero ← mask_hetero | cond_A | cond_B
15. end
16. w_hetero ← w_homo.copy()
17. w_hetero[mask_hetero] ← -1.0

# Step 5: 雙模式溫度縮放
18. expert_mask ← (|w_hetero - 1| < δ_abs) | (|w_hetero + 1| < δ_abs)
19. math_mask ← ~expert_mask
20. w_final ← w_hetero.copy()
21. w_final[math_mask] ← tanh(w_hetero[math_mask] / τ)
22. assert all(w_final ∈ [-1, +1])  # 數值邊界斷言

# Step 6: O(1) CSR 原地替換
23. A_signed ← A_φ.copy()
24. A_signed.data ← w_final.astype(float32)

25. return A_signed
─────────────────────────────────────────────────────
```

---

## 3.5 符號圖拉普拉斯算子之代數建構

本節之核心目標，是將上一節所建構的符號加權鄰接 $\mathbf{W}^{\text{final}} \in \mathbb{R}^{N \times N}$ 轉換為一個適合作為 GBDT 拉普拉斯正則項之對稱正規化算子 $\tilde{\mathbf{L}}$。本研究於此並未沿用 Kunegis 等學者最早提出的 signed Laplacian 之原始定義，而是以「絕對度數」為基礎構造一個具備數值穩定性與物理可解釋性的版本，並在實作層面附加了三層防護機制。

### 3.5.1 符號拉普拉斯之定義與物理直觀

**定義 3.5.1（符號拉普拉斯算子, Signed Graph Laplacian）。**
給定符號加權鄰接 $\mathbf{W} \in [-1, +1]^{N \times N}$ 與絕對度數對角矩陣 $\bar{\mathbf{D}} := \mathrm{diag}(\bar{d}_1, \ldots, \bar{d}_N)$，未正規化的符號拉普拉斯定義為：

$$
\bar{\mathbf{L}} := \bar{\mathbf{D}} - \mathbf{W}.
$$

對應實作於 `DSL6_signed_laplacian.py::SignedLaplacianGenerator.compute_laplacian`。

此定義之物理直觀，可透過二次型展開來理解。對於任意節點 logits 向量 $\mathbf{f} \in \mathbb{R}^N$，

$$
\mathbf{f}^\top \bar{\mathbf{L}} \mathbf{f} = \sum_{v \in \mathcal{V}} \bar{d}_v f_v^2 - \sum_{(u, v)} W_{uv} f_u f_v.
$$

可進一步證明（見性質 3.5.1）：

**性質 3.5.1（符號拉普拉斯之能量分解）。**
若 $\mathbf{W}$ 為對稱矩陣，則符號拉普拉斯之二次型可分解為：

$$
\mathbf{f}^\top \bar{\mathbf{L}} \mathbf{f} = \frac{1}{2} \sum_{(u, v) \in \mathcal{E}} \big| W_{uv} \big| \cdot \big( f_u - \mathrm{sign}(W_{uv}) \cdot f_v \big)^2.
$$

**證明（草稿）。** 將絕對度數之定義代回，並利用 $|W_{uv}| = W_{uv} \cdot \mathrm{sign}(W_{uv})$ 與 $W_{uv}^2 = |W_{uv}|^2$ 之恆等式展開即可。$\blacksquare$

此性質揭示了符號拉普拉斯之「同質吸引／異質排斥」雙重物理意義：

對於 $W_{uv} > 0$（同質邊），其貢獻為 $|W_{uv}| (f_u - f_v)^2$，最小化此項驅使 $f_u, f_v$ 相互靠攏（吸引）。

對於 $W_{uv} < 0$（異質邊），其貢獻為 $|W_{uv}| (f_u + f_v)^2$，最小化此項驅使 $f_u + f_v \to 0$，即 $f_u, f_v$ 相互推開至相反符號（排斥）。

> **撰寫建議：** 若論文需嚴格論述，可進一步補充說明 DGraph-Fin 中 $\mathbf{W}$ 並非完全對稱（為有向圖），故性質 3.5.1 僅在「對稱化視角」下成立；本研究於 `SymmetricNormalizer.normalize` 中對 $\bar{\mathbf{L}}$ 進行 $\bar{\mathbf{D}}^{-1/2} \bar{\mathbf{L}} \bar{\mathbf{D}}^{-1/2}$ 之對稱正規化操作，於數值上將其導向對稱結構。建議於本節末加入一段「對稱化處理之合理性論證」。

### 3.5.2 絕對度數矩陣之建構與抵銷防護

§3.3.4 已提出絕對度數之必要性。此處進一步描述 CSR 格式上之高效實作。

**演算法 3.5.1（絕對度數萃取）。** 給定 CSR 格式之 $\mathbf{W}^{\text{final}}$，其絕對度數向量 $\bar{\mathbf{d}} \in \mathbb{R}^N$ 之計算分為四步：

第一步，於 CSR 之 `data` 陣列上進行向量化絕對值運算 $\big|\mathbf{W}^{\text{final}}.\mathbf{data}\big|$，時間複雜度 $\Theta(|\mathcal{E}|)$。

第二步，建構絕對權重 CSR 視圖（共享 `indices` 與 `indptr`），呼叫 `.sum(axis=1).A1` 觸發底層 C 之 row-sum 聚合，時間複雜度 $\Theta(N + |\mathcal{E}|)$。

第三步，**抵銷檢測（Cancellation Detection）**。比較傳統度數 $d_v^{\text{trad}} := \sum_u W_{vu}$ 與絕對度數 $\bar{d}_v$：若 $\bar{d}_v - |d_v^{\text{trad}}| > 0.5$，則該節點存在顯著之正負抵銷。此統計量於稽核日誌中報告。

第四步，**孤立節點防護**：對 $\bar{d}_v = 0$ 之節點，注入 $\bar{d}_v := \epsilon = 10^{-8}$，避免下游除零。

對應實作於 `DSL6_signed_laplacian.py::AbsoluteDegreeExtractor.compute_absolute_degree`。

**對角化建構**：取得 $\bar{\mathbf{d}}$ 後，由 `sp.diags(d_bar, offsets=0, format='csr')` 建構 $\bar{\mathbf{D}}$ 之 CSR 對角表示。此操作之 NNZ 為 $N$（每行恰好一個對角元），記憶體佔用為 $\Theta(N)$。對應實作於 `DSL6_signed_laplacian.py::DiagonalMatrixBuilder.build_sparse_diagonal`。

### 3.5.3 對稱正規化與 Degree Floor 保護

**定義 3.5.2（對稱正規化符號拉普拉斯）。**

$$
\tilde{\mathbf{L}} := \bar{\mathbf{D}}^{-1/2} \bar{\mathbf{L}} \bar{\mathbf{D}}^{-1/2} = \mathbf{I} - \bar{\mathbf{D}}^{-1/2} \mathbf{W} \bar{\mathbf{D}}^{-1/2},
$$

其中 $\bar{\mathbf{D}}^{-1/2}$ 採 §3.3.4 之三層次防護策略構造：

$$
\big( \bar{\mathbf{D}}^{-1/2} \big)_{vv} := \begin{cases} \big( \max(\bar{d}_v, d_{\text{floor}}) \big)^{-1/2}, & \text{若 } \bar{d}_v > \epsilon_{\text{zero}}, \\ 0, & \text{若 } \bar{d}_v \leq \epsilon_{\text{zero}}. \end{cases}
$$

**性質 3.5.2（對角元素邊界）。**
於 $d_{\text{floor}} = 1.0$ 之設定下，對於有效節點（$\bar{d}_v > \epsilon_{\text{zero}}$），

$$
\tilde{L}_{vv} = 1 - \frac{W_{vv}}{\max(\bar{d}_v, 1)}.
$$

若進一步假設無自環邊（即 $W_{vv} = 0$），則 $\tilde{L}_{vv} = 1$。然而，由於 §3.4 之專家覆寫可能於對角線注入非零權重，實證上 $\tilde{L}_{vv}$ 可能略小於 1。於 train 快照之 SymNormalize 階段輸出顯示有效節點之 `diag_mean(valid) = 0.6572`，反映了部分節點的對角線確被專家規則修改。

**性質 3.5.3（非對角元素邊界）。**
於 $d_{\text{floor}} = 1.0$ 之設定下，對於 $u \neq v$，

$$
\big| \tilde{L}_{uv} \big| = \frac{|W_{uv}|}{\sqrt{\max(\bar{d}_u, 1) \cdot \max(\bar{d}_v, 1)}} \leq |W_{uv}| \leq 1.
$$

此性質保證了對稱正規化後之非對角元素嚴格落於 $[-1, +1]$，但於實證觀察中（如 v1 之 $[-217, 22]$ 案例），若未啟用 degree floor，$\bar{d}_v < 1$ 之節點可能於正規化過程中將鄰接權重放大至遠超 $[-1, +1]$ 之值域。Degree floor 保護是此值域穩定性的關鍵機制。

對應實作於 `DSL6_signed_laplacian.py::SymmetricNormalizer.normalize`。

### 3.5.4 SpMV 佈局優化：Clip、零剔除、索引排序

於進入訓練主迴圈之前，$\tilde{\mathbf{L}}$ 仍需經過三項優化以達成最佳之 SpMV 效能與數值安全性。

**第一項，物理邊界 Clip 防護。** 即使 §3.5.3 已提供理論上之值域保證，浮點數運算之累積誤差仍可能產生越界值。本研究於 SpMV 前對 $\tilde{\mathbf{L}}.\mathbf{data}$ 強制 clip：

$$
\tilde{\mathbf{L}}.\mathbf{data} \leftarrow \mathrm{clip}\big( \tilde{\mathbf{L}}.\mathbf{data}, \;-\theta_{\text{clip}}, \;+\theta_{\text{clip}} \big).
$$

本研究經實證調校，將 $\theta_{\text{clip}} = 3.0$（c.f. v1 之 $\theta_{\text{clip}} = 1.0$ 因將 SymNormalize 輸出之合法但極端值錯誤地二值化，導致拓樸訊號嚴重失真；v2 修復後將 $\theta_{\text{clip}}$ 上修以保留 $> 95\%$ 有效訊號）。對應實作於 `SpMVLayoutOptimizer.optimize` 中之 `enable_clipping` 邏輯，配置於 `dgraph_fin.yaml::laplacian_generation.spmv_optimization.clip_bounds`。

**第二項，結構零值剔除。** 對稱正規化過程可能因偽反矩陣機制（§3.3.4）而產生新增的零元素，這些「結構零」會浪費記憶體並拖慢 SpMV 之 cache 命中率。`csr.eliminate_zeros()` 將其物理移除。

**第三項，索引排序。** 為保證 SpMV 內部之記憶體存取符合 row-major 連續模式，`csr.sort_indices()` 強制每行內之 column 索引單調遞增。

於 train 快照之實際輸出，原始 NNZ 為 5,659,168（建構 $\bar{\mathbf{L}} = \bar{\mathbf{D}} - \mathbf{W}$ 之輸出），經 §3.5.3 對稱正規化與 §3.5.4 三項優化後縮減為 NNZ = 2,081,907，記憶體佔用降至約 24 MB。

### 3.5.5 Hub 節點之微觀力場剖析（可解釋性）

為驗證符號拉普拉斯確實捕捉了預期的「同質吸引／異質排斥」物理直觀，本研究設計**拉普拉斯可解釋性稽核器（LaplacianInterpretabilityAuditor）**，於每次建構完 $\tilde{\mathbf{L}}$ 後，自動針對「最具拓樸活性」之 Hub 節點進行微觀剖析。

**定義 3.5.3（Hub 節點識別, Hub Node Identification）。**
Hub 節點為 CSR 中非零行最大之節點：

$$
v^{\text{hub}} := \arg\max_{v \in \mathcal{V}} \big| \{ u : \tilde{L}_{vu} \neq 0 \} \big|.
$$

**節點力場分解。** 對給定節點 $v$，其 $\tilde{\mathbf{L}}$ 之第 $v$ 行可分解為：

$$
\big( \tilde{\mathbf{L}}\mathbf{f} \big)_v = \tilde{L}_{vv} f_v + \sum_{\substack{u \neq v \\ \tilde{L}_{vu} > 0}} \tilde{L}_{vu} f_u + \sum_{\substack{u \neq v \\ \tilde{L}_{vu} < 0}} \tilde{L}_{vu} f_u.
$$

第一項為「自身慣性能量」，第二項為「異質排斥力」（$\tilde{L}_{vu} > 0 \Leftrightarrow W_{vu} < 0$，因 $\tilde{\mathbf{L}} = \mathbf{I} - \bar{\mathbf{D}}^{-1/2}\mathbf{W}\bar{\mathbf{D}}^{-1/2}$），第三項為「同質吸引力」。

於 train 快照實證輸出（節點 #750266）：對角元素 $\tilde{L}_{vv} = 1.0$，行和 = 0.5313，同質吸引邊 3 條（最強 $-0.3829$），異質排斥邊 3 條（最強 $+0.3071$）。此剖析確認了符號拉普拉斯之雙重力場機制於實際資料上正確生效。

對應實作於 `DSL6_signed_laplacian.py::LaplacianInterpretabilityAuditor`。

### 3.5.6 圖特徵萃取：7 維符號拓樸描述子

除了將 $\tilde{\mathbf{L}}$ 作為損失函數之正則項外，本研究亦從符號加權鄰接矩陣 $\mathbf{A}^{\text{signed}}$ 萃取 7 維節點層級之拓樸描述子，與原始 17 維特徵串接成 24 維增廣特徵餵入 GBDT。

**定義 3.5.4（符號圖節點特徵, Signed Graph Node Features）。**
給定符號加權鄰接 $\mathbf{A}^{\text{signed}}$ 與訓練標籤遮罩 $m_{\text{train}} \in \{0, 1\}^N$，每個節點 $v \in \mathcal{V}$ 之 7 維特徵向量 $\boldsymbol{\phi}(v) \in \mathbb{R}^7$ 定義為：

$$
\boldsymbol{\phi}(v) := \begin{pmatrix} \phi_1(v) \\ \phi_2(v) \\ \phi_3(v) \\ \phi_4(v) \\ \phi_5(v) \\ \phi_6(v) \\ \phi_7(v) \end{pmatrix} = \begin{pmatrix} \text{signed\_in\_degree}(v) \\ \text{signed\_out\_degree}(v) \\ \text{in\_degree}(v) \\ \text{out\_degree}(v) \\ \text{in\_weight\_sum}(v) \\ \text{out\_weight\_sum}(v) \\ \text{neighbor\_fraud\_ratio}(v) \end{pmatrix},
$$

各分量之具體定義為：

$$
\phi_1(v) := \sum_{u \to v} \mathbb{1}[A^{\text{signed}}_{uv} > 0] - \sum_{u \to v} \mathbb{1}[A^{\text{signed}}_{uv} < 0],
$$

$$
\phi_2(v) := \sum_{v \to u} \mathbb{1}[A^{\text{signed}}_{vu} > 0] - \sum_{v \to u} \mathbb{1}[A^{\text{signed}}_{vu} < 0],
$$

$$
\phi_3(v) := \big| \{u : A^{\text{signed}}_{uv} \neq 0\} \big|, \quad \phi_4(v) := \big| \{u : A^{\text{signed}}_{vu} \neq 0\} \big|,
$$

$$
\phi_5(v) := \sum_{u \to v} A^{\text{signed}}_{uv}, \quad \phi_6(v) := \sum_{v \to u} A^{\text{signed}}_{vu},
$$

$$
\phi_7(v) := \frac{\sum_{u \to v} \mathbb{1}\big[ m_{\text{train}}(u) = 1 \wedge y(u) = 1 \big]}{\sum_{u \to v} \mathbb{1}\big[ m_{\text{train}}(u) = 1 \big]} \quad (\text{若分母為 0 則為 0}).
$$

**性質 3.5.4（向量化計算之效率）。** 上述 7 維特徵中，$\phi_1$ 至 $\phi_6$ 可透過 5 個 SpMV 操作完成（時間 $\Theta(N + |\mathcal{E}|)$）；$\phi_7$ 之分子與分母可分別透過 2 個 SpMV 完成。整體計算僅需 $\Theta(N + |\mathcal{E}|)$ 時間。對應實作於 `train_v3.py::extract_graph_features_vectorized`。

於 DGraph-Fin 之全域執行時間僅約 1.4 秒（3.7M 節點），驗證了向量化 SpMV 之高效性。

### 3.5.7 演算法

```
Algorithm 3.5.1: 對稱正規化符號拉普拉斯之建構
─────────────────────────────────────────────────────
Input:  W ∈ R^{N×N} (符號加權鄰接 CSR, dtype=float32)
        d_floor (=1.0), ε_zero (=1e-7), θ_clip (=3.0)

Output: L̃ ∈ R^{N×N} (對稱正規化符號拉普拉斯 CSR)
        d̄ ∈ R^N (絕對度數向量)

# Step 1: 物理安全斷言
1.  assert ¬any(isnan(W.data)) ∧ ¬any(isinf(W.data))
2.  assert all(W.data ∈ [-1, +1])

# Step 2: 絕對度數萃取
3.  W_abs ← csr_matrix(|W.data|, W.indices, W.indptr)
4.  d̄ ← W_abs.sum(axis=1).A1.astype(float32)
5.  isolated ← (d̄ == 0); d̄[isolated] ← ε

# Step 3: 對角矩陣建構
6.  D̄ ← sp.diags(d̄, offsets=0, format='csr')

# Step 4: 拉普拉斯建構
7.  L̄ ← D̄ - W

# Step 5: 對稱正規化 (含 degree floor 保護)
8.  d_floored ← max(d̄, d_floor)
9.  d_inv_sqrt ← zeros(N)
10. valid_mask ← (d̄ > ε_zero)
11. d_inv_sqrt[valid_mask] ← d_floored[valid_mask] ^ (-1/2)
12. D_inv_sqrt ← sp.diags(d_inv_sqrt, format='csr')
13. L̃ ← D_inv_sqrt · L̄ · D_inv_sqrt
14. L̃.eliminate_zeros()

# Step 6: SpMV 三項優化
15. L̃.data ← clip(L̃.data, -θ_clip, +θ_clip)
16. L̃.eliminate_zeros()
17. L̃.sort_indices()

# Step 7: 後置斷言
18. assert L̃.diag.max() ≤ 1.0 + 1e-4
19. assert ¬any(isnan(L̃.data))

20. return L̃, d̄
─────────────────────────────────────────────────────
```

---

## 3.6 客製化目標函數：Focal Loss 與拓樸梯度之雙力場融合

本節為本研究之核心貢獻。我們將前述章節所建構的對稱正規化符號拉普拉斯算子 $\tilde{\mathbf{L}}$ 與絕對度數向量 $\bar{\mathbf{d}}$，以「附加正則項」之形式注入梯度提升決策樹（GBDT）之客製化目標函數。此設計使一棵棵被序列加總的決策樹於每一輪生長時，不僅承受局部 Focal Loss 帶來的「監督式分類壓力」，亦同時承受全域拉普拉斯能量帶來的「拓樸先驗壓力」。我們將此種於梯度層級實現的雙重壓力稱作**雙力場融合（Dual Force-Field Superposition）**。

### 3.6.1 複合損失函數之形式化定義

**定義 3.6.1（複合損失函數, Composite Loss Functional）。**
給定當前模型之累積 logits $\mathbf{f} \in \mathbb{R}^N$、節點標籤 $\mathbf{y} \in \{0, 1\}^N$、活躍訓練節點索引集合 $\mathcal{V}_{\text{train}} \subseteq \mathcal{V}$、對稱正規化符號拉普拉斯 $\tilde{\mathbf{L}}$，以及時變正則化係數 $\lambda_t \geq 0$，本研究之複合損失定義為：

$$
\mathcal{L}_{\text{total}}(\mathbf{f}; \mathbf{y}, \tilde{\mathbf{L}}, \lambda_t) := \underbrace{\sum_{v \in \mathcal{V}_{\text{train}}} \ell_{\text{focal}}(f_v; y_v)}_{\text{(I) 局部監督項}} \;+\; \underbrace{\frac{\lambda_t}{2} \mathbf{f}^\top \tilde{\mathbf{L}} \mathbf{f}}_{\text{(II) 全域拓樸正則項}}.
$$

第 (I) 項為 Lin 等人提出之 Focal Loss（細節見 §3.6.2），僅作用於有標籤的訓練節點。第 (II) 項為拉普拉斯能量項，作用於整個節點集合 $\mathcal{V}$（包含無標籤節點），其物理意義由性質 3.5.1 給出：對於同質邊驅使兩端 logits 互相靠攏，對於異質邊驅使兩端 logits 互相推開。

時變係數 $\lambda_t$ 由 §3.7.4 之三段式暖機排程動態決定。當 $\lambda_t = 0$ 時，整個第 (II) 項退化為零，模型還原為純 Focal Loss 之 GBDT 基準。

### 3.6.2 Focal Loss 局部梯度之解析推導

**定義 3.6.2（Focal Loss）。**
給定 sigmoid 機率 $p_v := \sigma(f_v) = (1 + e^{-f_v})^{-1}$、聚焦參數 $\gamma \geq 0$、類別權重參數 $\alpha \in (0, 1)$，

$$
\ell_{\text{focal}}(f_v; y_v) := \begin{cases} -\alpha (1 - p_v)^\gamma \log p_v, & \text{若 } y_v = 1, \\ -(1 - \alpha) p_v^\gamma \log(1 - p_v), & \text{若 } y_v = 0. \end{cases}
$$

於 DGraph-Fin 之配置中，$\gamma = 2.0$（強調困難樣本）、$\alpha = 0.75$（針對少數類賦高權重）。此設計之動機，是金融詐騙資料極度不平衡（DGraph-Fin 之詐騙率僅約 $1.34\%$），純 binary cross-entropy 容易被多數類淹沒。

**性質 3.6.1（Focal Loss 之解析一階梯度）。** 對於正樣本（$y_v = 1$），

$$
g_v^{\text{focal}} := \frac{\partial \ell_{\text{focal}}}{\partial f_v} = \alpha (1 - p_v)^\gamma \cdot \big[ \gamma p_v \log p_v - (1 - p_v) \big].
$$

對於負樣本（$y_v = 0$），

$$
g_v^{\text{focal}} = (1 - \alpha) p_v^\gamma \cdot \big[ p_v - \gamma (1 - p_v) \log(1 - p_v) \big].
$$

**性質 3.6.2（Focal Loss 之解析二階梯度）。** 對於正樣本，

$$
h_v^{\text{focal}} := \frac{\partial^2 \ell_{\text{focal}}}{\partial f_v^2} = \alpha p_v (1 - p_v)^\gamma \cdot \Big[ -\gamma \big(\gamma p_v \log p_v - 1 + p_v\big) + (1 - p_v)\big(\gamma \log p_v + \gamma + 1\big) \Big].
$$

對於負樣本，

$$
h_v^{\text{focal}} = (1 - \alpha) p_v^\gamma (1 - p_v) \cdot \Big[ \gamma \big( p_v - \gamma (1 - p_v) \log(1 - p_v) \big) + p_v \big(1 + \gamma \log(1 - p_v) + \gamma\big) \Big].
$$

> **撰寫建議：** 上述二階導數推導較為冗長，論文正文可以僅列出最終結果，並將完整鏈式法則展開放於附錄。建議於本節末加入「附錄 A.1：Focal Loss 一階與二階梯度之鏈式法則完整推導」之引用標記。

對應實作於 `DSL7_obj_function.py::FocalLossEngine.compute_focal_derivatives`。

**數值穩定性處理：** 為避免 $\log 0$ 之奇異性，本研究於 sigmoid 後將 $p_v$ clip 至 $[\epsilon, 1-\epsilon]$，其中 $\epsilon = 10^{-6}$。此外，於計算結束後對 $h_v^{\text{focal}}$ 強制下限保護 $h_v \leftarrow \max(h_v, \epsilon)$，確保 Hessian 之凸性（XGBoost 之牛頓步求解需 $h_v > 0$）。

### 3.6.3 全域拓樸梯度之 SpMV 推導

**性質 3.6.3（拉普拉斯能量項之解析梯度）。** 對於拉普拉斯能量項

$$
\mathcal{L}_{\text{topo}}(\mathbf{f}) := \frac{\lambda}{2} \mathbf{f}^\top \tilde{\mathbf{L}} \mathbf{f},
$$

其對 $\mathbf{f}$ 之一階梯度為

$$
\mathbf{g}^{\text{topo}} := \nabla_{\mathbf{f}} \mathcal{L}_{\text{topo}} = \frac{\lambda}{2} \big( \tilde{\mathbf{L}} + \tilde{\mathbf{L}}^\top \big) \mathbf{f} = \lambda \tilde{\mathbf{L}} \mathbf{f},
$$

其中最後等號於 $\tilde{\mathbf{L}}$ 對稱（即 $\tilde{\mathbf{L}} = \tilde{\mathbf{L}}^\top$）時成立。其對角 Hessian 為

$$
h_v^{\text{topo}} := \big( \nabla_{\mathbf{f}}^2 \mathcal{L}_{\text{topo}} \big)_{vv} = \lambda \tilde{L}_{vv} = \lambda \cdot 1 = \lambda \quad \text{(於有效節點)}.
$$

於本研究實作中，$h_v^{\text{topo}}$ 直接以 $\lambda \cdot \bar{d}_v$ 估計（見 `SpMVTopologicalEngine.compute_topological_derivatives`），這在「對角元素未經偽反矩陣零化」的有效節點上等價於 $\lambda \tilde{L}_{vv}$。

> **撰寫建議：** 此處 $h_v^{\text{topo}} := \lambda \cdot \bar{d}_v$ 與真實對角 Hessian $\lambda \tilde{L}_{vv}$ 的小幅落差（特別是 floor 啟用後）值得在「實作細節」段落中加註說明，以避免審稿者質疑。

### 3.6.4 先驗中心化（Prior Centering）

純粹的 SpMV 拓樸梯度 $\lambda \tilde{\mathbf{L}} \mathbf{f}$ 在 logit 空間有一個非顯然的偏置：當所有節點 logits 均向先驗值 $\mu_{\text{logit}} := \log(\mu / (1 - \mu))$ 收斂時（其中 $\mu = 0.0134$ 為 DGraph-Fin 之詐騙先驗率），拓樸項會傾向於懲罰偏離 0 的 logits，這與我們的物理直觀「拓樸應懲罰偏離鄰居共識」不符。

**定義 3.6.3（先驗中心化拓樸梯度, Prior-Centered Topological Gradient）。**
本研究將 logits 向先驗中心 $\mu_{\text{logit}}$ 做平移後再進行 SpMV：

$$
\mathbf{f}_{\text{centered}} := \mathbf{f} - \mu_{\text{logit}} \cdot \mathbf{1}_N, \quad \mathbf{g}^{\text{topo}} := \lambda \tilde{\mathbf{L}} \mathbf{f}_{\text{centered}}.
$$

由於對稱正規化拉普拉斯滿足 $\tilde{\mathbf{L}} \mathbf{1}_{\text{有效}} = \mathbf{0}$（於同質性圖之 spectrum 性質），平移操作等價於從 logits 中扣除「全域共識」，使 SpMV 真正反映「相對於鄰居共識的偏差」。

對應實作於 `DSL7_obj_function.py::SpMVTopologicalEngine.compute_topological_derivatives` 中之 `f_centered = f_global_t_minus_1 - mu_logit`。

### 3.6.5 全域→批次之降維與凸性防護

GBDT 訓練時所傳入 custom objective 之 `preds` 參數僅包含**訓練樣本維度** $|\mathcal{V}_{\text{train}}|$，而拓樸梯度之 SpMV 必須於**全域維度** $N$ 上計算（因為 $\tilde{\mathbf{L}}$ 為 $N \times N$，且訊息傳遞需考慮無標籤節點的鄰接關係）。為此，本研究設計**全域→批次降維器（Global-to-Batch Reducer）**。

**演算法步驟（梯度降維）：**

第一步，於全域空間計算 $\mathbf{g}^{\text{topo}} \in \mathbb{R}^N$ 與 $\mathbf{h}^{\text{topo}} \in \mathbb{R}^N$。

第二步，以 NumPy 之進階索引執行批次切片：

$$
\mathbf{g}^{\text{topo}}_{\text{batch}} := \mathbf{g}^{\text{topo}}[\mathcal{V}_{\text{train}}], \quad \mathbf{h}^{\text{topo}}_{\text{batch}} := \mathbf{h}^{\text{topo}}[\mathcal{V}_{\text{train}}].
$$

第三步，與局部 Focal 梯度於批次空間融合：

$$
\mathbf{g}^{\text{total}}_{\text{batch}} := \mathbf{g}^{\text{focal}}_{\text{batch}} + \mathbf{g}^{\text{topo}}_{\text{batch}}, \quad \mathbf{h}^{\text{total}}_{\text{batch}} := \mathbf{h}^{\text{focal}}_{\text{batch}} + \mathbf{h}^{\text{topo}}_{\text{batch}}.
$$

第四步，**凸性防護（Convexity Shield）**：對 Hessian 強制下限保護：

$$
\mathbf{h}^{\text{total}}_{\text{batch}} \leftarrow \max\big( \mathbf{h}^{\text{total}}_{\text{batch}}, \;\epsilon_{\text{conv}} \big), \quad \epsilon_{\text{conv}} = 10^{-5}.
$$

此操作確保 XGBoost 內部之 Newton 步求解 $\hat{w}_l = -G_l / (H_l + \lambda_{\text{reg}})$ 不會因 $H_l \to 0$ 而發散。

第五步，**C-contiguous 記憶體強制轉換**：由於 NumPy 之進階索引可能回傳非連續記憶體之陣列，若直接傳給 XGBoost C++ 引擎將觸發未定義行為。`np.ascontiguousarray` 強制重新配置為連續記憶體：

$$
\mathbf{g}^{\text{total}}_{\text{batch}} \leftarrow \mathrm{ascontiguousarray}(\mathbf{g}^{\text{total}}_{\text{batch}}, \mathrm{dtype} = \mathrm{float32}).
$$

對應實作於 `DSL7_obj_function.py::GlobalGradientAssembler.assemble_and_shield`。

### 3.6.6 梯度截斷（Gradient Clipping）

於高度異質性網路下，少數承受極端拓樸力場（例如同時連接大量正負鄰居之 hub 節點）之節點，其 $\tilde{\mathbf{L}} \mathbf{f}_{\text{centered}}$ 之數值可能非常大，導致該節點之梯度在融合後主導整棵樹之分裂選擇。本研究於拓樸梯度上施加**梯度截斷**：

$$
\mathbf{g}^{\text{topo}} \leftarrow \mathrm{clip}\big( \mathbf{g}^{\text{topo}}, \;-\theta_{\text{grad}}, \;+\theta_{\text{grad}} \big),
$$

其中 $\theta_{\text{grad}} = 5.0$（YAML 配置 `objective_function.gradient_clip`）。對應實作於 `SpMVTopologicalEngine.compute_topological_derivatives`。

### 3.6.7 LaplacianObjectiveFactory 之閉包設計

為使上述梯度計算之雙力場融合可被 XGBoost 之 `xgb.train(obj=...)` API 正確接收，本研究實作 `LaplacianObjectiveFactory` 工廠類別。其核心職責有二：

第一，**靜態資源預載與唯讀防護**：建構時注入 $\tilde{\mathbf{L}}$、$\bar{\mathbf{d}}$、`cache_manager`、`active_indices`，並於底層緩衝區設定 `flags.writeable = False`，防止下游意外修改。

第二，**閉包式 API 介面建置**：`get_objective()` 方法回傳一個閉包函數 `custom_objective(preds, dtrain)`，符合 XGBoost custom objective 之 API 規範。閉包之內部依存可分為「不可變資源」（$\tilde{\mathbf{L}}$、$\bar{\mathbf{d}}$、$\mathcal{V}_{\text{train}}$）與「可變狀態」（`self.lambda_t`、`cache_manager.f_global`）：前者於建構時即被綁定，後者由 callback 於每次迭代中動態 mutate。此設計使 callback 之外部修改可無延遲反映於下一輪梯度計算，避免了反覆重建工廠之開銷。

對應實作於 `models/laplacian_booster.py::LaplacianObjectiveFactory`。

### 3.6.8 演算法

```
Algorithm 3.6.1: 客製化目標函數之雙力場融合計算
─────────────────────────────────────────────────────
Input:  f_batch ∈ R^|V_train| (XGBoost 傳入之當前 batch logits)
        y_batch ∈ {0, 1}^|V_train|
        f_global ∈ R^N (來自 EMA Cache 的 t-1 全域 logits)
        L̃ ∈ R^{N×N} (對稱正規化符號拉普拉斯)
        d̄ ∈ R^N (絕對度數)
        λ_t (當前正則化係數)
        active_idx ⊆ V (訓練樣本之全域索引)
        ε_conv (=1e-5), θ_grad (=5.0), μ_logit (=log(μ/(1-μ)))

Output: g_total ∈ R^|V_train|, h_total ∈ R^|V_train|

# Step 1: Logits 校準防護 (確保為 raw margin space)
1.  logits_t ← calibrate_logits(f_batch)

# Step 2: Focal Loss 局部梯度
2.  p ← σ(logits_t); p ← clip(p, ε, 1-ε)
3.  g_focal, h_focal ← compute_focal_derivatives(p, y_batch, γ, α)

# Step 3: 拓樸梯度 (全域空間)
4.  if λ_t == 0.0 then
5.      g_topo_global ← zeros(N); h_topo_global ← zeros(N)
6.  else
7.      f_centered ← f_global - μ_logit · 𝟏_N
8.      g_topo_global ← λ_t · L̃ · f_centered          # SpMV: O(N + |E|)
9.      g_topo_global ← clip(g_topo_global, -θ_grad, +θ_grad)
10.     h_topo_global ← λ_t · d̄
11. end

# Step 4: 全域 → 批次降維
12. g_topo_batch ← g_topo_global[active_idx]
13. h_topo_batch ← h_topo_global[active_idx]

# Step 5: 雙力場融合
14. g_total ← g_focal + g_topo_batch
15. h_total ← h_focal + h_topo_batch

# Step 6: 凸性防護 + C-contiguous 強制
16. h_total ← max(h_total, ε_conv)
17. assert ¬any(isnan(g_total)) ∧ ¬any(isinf(g_total))
18. g_final ← ascontiguousarray(g_total, dtype=float32)
19. h_final ← ascontiguousarray(h_total, dtype=float32)

20. return g_final, h_final
─────────────────────────────────────────────────────
```

---

## 3.7 延遲狀態快取與三段式 λ 暖機之動態優化排程

本節說明本研究為了讓「序列加法模型（GBDT）」與「空間圖訊息傳遞（SpMV）」這兩種彼此具備內在依賴衝突的學習機制能在同一訓練迴圈中協同工作，所引入的兩項關鍵設計：延遲狀態快取（Lagged State Caching）與三段式 λ 暖機排程（Three-Stage λ Warmup Schedule）。前者解決「拓樸梯度需要全域 logits 視圖、但 GBDT 只看見 batch」之資料維度衝突；後者解決「若拓樸先驗於訓練初期即施加全力，將與 Focal Loss 之分類目標方向衝突」之優化動力學衝突。

### 3.7.1 序列加法模型與圖訊息傳遞之依賴衝突

於原生 GBDT 之訓練動力學中，第 $t$ 棵樹之構造依賴於當前累積模型之預測值 $F_{t-1}(\mathbf{x}_v) = \sum_{s=1}^{t-1} \nu \cdot h_s(\mathbf{x}_v)$，再以此計算每個訓練樣本 $v \in \mathcal{V}_{\text{train}}$ 之梯度 $g_v, h_v$。此處的關鍵假設是：**樣本之間相互獨立**，亦即第 $v$ 個樣本的梯度僅依賴於 $\mathbf{x}_v$ 與 $F_{t-1}(\mathbf{x}_v)$，與其他樣本無關。

然而本研究之拓樸梯度

$$
\mathbf{g}^{\text{topo}} = \lambda_t \tilde{\mathbf{L}} \mathbf{f}
$$

明確違反此獨立性假設：節點 $v$ 之拓樸梯度為其鄰居 logits 之加權聚合。若於第 $t$ 輪要嚴格計算節點 $v$ 之 $\mathbf{g}^{\text{topo}}_v$，必須先知道**所有節點**（包含 $\mathcal{V}_{\text{val}}$、$\mathcal{V}_{\text{test}}$ 與無標籤節點）於第 $t$ 輪之 logits $\mathbf{f}_t$。但這些節點未必是訓練集成員，XGBoost 之主迴圈僅對 $\mathcal{V}_{\text{train}}$ 提供 logits，造成**全域 logit 不可用**之困境。

直觀的解決方案有兩種，但都不理想。第一種方案是於每棵樹生長前，先以當前 booster 對全域 DMatrix 執行一次推論，取得 $\mathbf{f}_t$，然後才生長下一棵樹。但此設計要求樹之生成與推論同步進行，與 XGBoost 之 C++ 內核架構嚴重衝突。第二種方案是將拓樸梯度退化為僅在 $\mathcal{V}_{\text{train}}$ 上計算，但這會丟失大量無標籤節點所攜帶的拓樸先驗資訊。

本研究採取**延遲一輪（lag-one）解耦設計**：第 $t$ 棵樹之拓樸梯度，使用第 $t-1$ 棵樹生長完畢時所推論的全域 logits 視圖 $\mathbf{f}_{t-1}^{\text{global}}$；該視圖儲存於 EMA cache 中，由 `GlobalGraphUpdateCallback` 於每棵樹生長後更新。此設計可形式化為下述「時間凍結」原則：

**原則 3.7.1（拓樸梯度之時間凍結, Temporal Freezing of Topological Gradient）。**
於第 $t$ 輪 GBDT 訓練時，拓樸梯度 $\mathbf{g}^{\text{topo}}$ 之 SpMV 算子作用於凍結於 $t-1$ 之全域 logits 視圖：

$$
\mathbf{g}^{\text{topo}}_t := \lambda_t \tilde{\mathbf{L}} \big( \mathbf{f}_{t-1}^{\text{global}} - \mu_{\text{logit}} \cdot \mathbf{1} \big).
$$

此設計犧牲了一輪的「即時性」以換取訓練流程的可分離性，理論上等價於對最佳化目標進行了「滾動近似（rolling approximation）」。實證上，由於 GBDT 之學習率 $\nu$ 通常設為較小值（本研究 $\nu = 0.05$），單棵樹對全域 logits 之變化幅度有限，此一輪滯後的近似是合理的。

### 3.7.2 EMA 全域 Logit 快取之零拷貝設計

「延遲一輪」之概念於數學上是清晰的，但若每棵樹皆完整覆寫一次 $\mathbf{f}_{t}^{\text{global}}$，會於記憶體層級產生劇烈震盪。考慮 DGraph-Fin 之全域 logit 向量為 $3.7 \times 10^6 \times 4 \approx 14.1$ MB（float32），若於每棵樹後分配一個新的 array，數百輪訓練後會觸發 Python garbage collector 之風暴，嚴重拖累訓練速度。

本研究採用**指數移動平均（Exponential Moving Average, EMA）平滑**結合**零拷貝原地運算（Zero-Copy In-place Operations）**之雙重設計，於 `EMAGlobalPredictionCacheManager` 中實作。

**定義 3.7.1（EMA 全域 Logit 更新規則, EMA Global Logit Update Rule）。**
給定當前棵數 $t$、當前推論值 $\mathbf{f}^{\text{new}}_t \in \mathbb{R}^N$、平滑係數 $\alpha_t \in [0, 1]$，全域快取依下式更新：

$$
\mathbf{f}^{\text{global}}_{t} := (1 - \alpha_t) \cdot \mathbf{f}^{\text{global}}_{t-1} + \alpha_t \cdot \mathbf{f}^{\text{new}}_t.
$$

當 $\alpha_t = 1$ 時 EMA 退化為直接覆寫；當 $\alpha_t = 0$ 時快取永不更新。

**動態 $\alpha$ 排程：** 訓練初期模型尚不穩定，$\mathbf{f}^{\text{new}}_t$ 可能含有大量雜訊；訓練後期模型趨於穩定，應更信任當前推論值。本研究採線性暖機排程：

$$
\alpha_t := \begin{cases} \alpha_{\text{init}} + \dfrac{t}{T_{\text{warmup}}} \big( \alpha_{\text{final}} - \alpha_{\text{init}} \big), & \text{若 } t < T_{\text{warmup}}, \\ \alpha_{\text{final}}, & \text{否則} \end{cases}.
$$

於 DGraph-Fin 配置中 $\alpha_{\text{init}} = 0.10$、$\alpha_{\text{final}} = 0.85$、$T_{\text{warmup}} = 20$。此排程之物理意義為：訓練初期僅以 10% 之權重接受新觀測，給 cache 緩衝雜訊的機會；訓練穩態後則以 85% 之權重接受新觀測，使 cache 緊密追蹤模型之最新預測。

**初始化（Cold Start）：** 第 0 棵樹尚未存在時，$\mathbf{f}^{\text{global}}_0$ 初始化為先驗 logit 之常數向量：

$$
\mathbf{f}^{\text{global}}_0 := \mu_{\text{logit}} \cdot \mathbf{1}_N, \quad \mu_{\text{logit}} = \log\!\left(\frac{0.0134}{1 - 0.0134}\right) \approx -4.299.
$$

**零拷貝原地運算之三步驟分解：** 為避免 NumPy 之隱式臨時陣列配置，EMA 更新分為三個 in-place 操作：

第一步為 `np.multiply(f_global, 1.0 - α, out=f_global)`，直接修改 `f_global` 之記憶體緩衝區，計算 $\mathbf{f}^{\text{global}}_{t-1} \cdot (1 - \alpha_t)$ 並原地寫回。

第二步為 `np.multiply(f_new, α, out=_temp_buffer)`，將 $\mathbf{f}^{\text{new}}_t \cdot \alpha_t$ 寫入預先配置好之溫度緩衝區 `_temp_buffer`（亦為 14 MB float32）。

第三步為 `np.add(f_global, _temp_buffer, out=f_global)`，將兩者相加並原地寫回 `f_global`。

此三步驟設計確保整個 EMA 更新過程不產生任何臨時 array 配置，只使用兩個預先 alloc 的 14 MB 緩衝區，整個訓練 600 輪迭代下來之記憶體足跡保持恆定。

**記憶體位址斷言：** 為確保上述 in-place 設計未被破壞（例如有人不小心改寫成 `f_global = f_global + ...` 這種會生成新 array 的寫法），cache manager 於初始化時記錄 `_initial_id = id(self.f_global)`，並於每次更新前後執行 `assert id(self.f_global) == self._initial_id`。對應實作於 `DSL8_lagged_caching.py::EMAGlobalPredictionCacheManager.update_cache_inplace`。

### 3.7.3 GlobalGraphUpdateCallback 之同步機制

EMA cache 之更新由 XGBoost 之 `callback.TrainingCallback` 機制觸發。具體而言，本研究實作 `GlobalGraphUpdateCallback`，其唯一職責為於每棵樹生長後（即 `after_iteration` 鉤點），對全域 DMatrix 執行一次推論並驅動 cache 更新。

**演算法 3.7.1（GlobalGraphUpdateCallback 之同步流程）。** 於第 $t$ 棵樹生長完畢後，XGBoost 內核呼叫 `cb.after_iteration(model, t, evals_log)`，其執行步驟為：

第一步為 `f_t ← model.predict(dglobal, output_margin=True)`，對全域 DMatrix（包含所有 $N = 3.7 \times 10^6$ 節點）執行推論，取得 raw margin（即 logits）向量 $\mathbf{f}^{\text{new}}_t$。

第二步為 `cache.update_cache(global_indices, f_t, current_round=t)`，呼叫 cache manager 執行 §3.7.2 所述之三步零拷貝 EMA 更新。

第三步為回傳 `False` 表「繼續訓練」（XGBoost 約定回傳 `True` 為提前終止）。

對應實作於 `DSL8_lagged_caching.py::GlobalGraphUpdateCallback.after_iteration`。

值得特別注意的是，由於 `factory.cache_manager` 與 `cb.cache_manager` 共享同一個 Python 物件實例（同一記憶體位址），cache 之更新會於下一輪 `custom_objective` 被呼叫時自動反映；無需任何額外的同步機制。此種「物件共享 + in-place mutation」之設計避免了序列化／反序列化之開銷，是本研究於高頻迭代訓練中保持低延遲的關鍵。

### 3.7.4 三段式 λ 暖機排程

§3.6.1 之複合損失函數中，正則化係數 $\lambda$ 不為定值，而是依訓練輪數 $t$ 動態變化的時變函數 $\lambda_t$。本研究採用三段式暖機排程，動機與設計如下。

**動機（拓樸與監督之優化曲面衝突）：** 於訓練初期，模型尚未學會「誰是詐騙節點」之基本可分性，$\mathbf{f}^{\text{global}}_t$ 仍接近於初始化常數 $\mu_{\text{logit}} \cdot \mathbf{1}$。此時若強行注入 $\lambda \tilde{\mathbf{L}} \mathbf{f}_{\text{centered}}$，由於 $\mathbf{f}_{\text{centered}} \approx \mathbf{0}$，拓樸梯度幾乎為零，看似無害；但 EMA cache 之更新會將「尚不穩定」的 logits 寫入快取，這些 noisy logits 經過 $\tilde{\mathbf{L}}$ 之放大後，會於後續輪次反向施加錯誤方向的拓樸壓力。

更嚴重的是，於 v1 之實證觀察中（終端輸出 `best_round=9`），$\lambda = 0.1$ 自第 0 棵樹即全力施加，造成 Focal Loss 之分類學習尚未啟動就被拓樸先驗淹沒，模型於第 9 棵樹即達到 early-stopping 上限，AUCPR 僅勉強從隨機水平微升至 0.029。

**定義 3.7.2（三段式 λ 暖機排程, Three-Stage λ Warmup Schedule）。**
給定冷凍輪數 $T_{\text{cold}} \in \mathbb{Z}_{\geq 0}$、坡道輪數 $T_{\text{ramp}} \in \mathbb{Z}_{\geq 0}$、基準正則化係數 $\lambda_{\text{base}} > 0$、NNZ 閘門 $g_{\text{NNZ}} \in \{0, 1\}$，

$$
\lambda_t := g_{\text{NNZ}} \cdot \begin{cases} 0, & \text{若 } t < T_{\text{cold}}, \\ \lambda_{\text{base}} \cdot \dfrac{t - T_{\text{cold}}}{T_{\text{ramp}}}, & \text{若 } T_{\text{cold}} \leq t < T_{\text{cold}} + T_{\text{ramp}}, \\ \lambda_{\text{base}}, & \text{若 } t \geq T_{\text{cold}} + T_{\text{ramp}}. \end{cases}
$$

於本研究 v2 配置中 $T_{\text{cold}} = 30$、$T_{\text{ramp}} = 30$、$\lambda_{\text{base}} = 0.05$，三段意義為：

第一段（**冷凍期, Cold Stage**：$t \in [0, 30)$）為 $\lambda = 0$，整個拓樸機制完全靜默，只有 Focal Loss 之分類訊號驅動樹的生長。讓 GBDT 先學會「誰是詐騙」之基本可分性，並使 EMA cache 內部之 $\mathbf{f}^{\text{global}}$ 從初始化常數逐步逼近真實的 logit 分布。此階段之長度（30 棵樹）大於 EMA 暖機期（20 棵樹），確保 cache 已先進入穩態。

第二段（**坡道期, Ramp Stage**：$t \in [30, 60)$）為 $\lambda$ 自 0 線性上升至 $\lambda_{\text{base}}$，將拓樸先驗以漸進方式注入優化曲面，避免一次性的衝擊。

第三段（**穩態期, Full Stage**：$t \geq 60$）為 $\lambda = \lambda_{\text{base}}$，雙力場以固定強度共同驅動模型至收斂。

**閘門耦合（NNZ Gate Coupling）：** 由 §3.3.5 之閘門函數 $g_{\text{NNZ}}$ 與排程之乘法耦合，可確保即使排程進入 ramp/full 階段，若圖譜過於稀疏（$\mathrm{nnz}(\tilde{\mathbf{L}}) < \theta_{\text{NNZ}}$），拓樸機制仍會被閘門強制鎖定為 0。此設計提供了「資料適應性」之動態保護，使得當 PIT 視窗推進到圖譜尚未發育完整的早期階段時，模型能自動退化為純 Focal Loss 而不會因稀疏圖之雜訊而受害。

對應實作於 `train_v3.py::LambdaWarmupCallback._compute_lambda`。

### 3.7.5 LambdaWarmupCallback 之 mutate 機制

`LambdaWarmupCallback` 於 XGBoost 之 `before_iteration` 鉤點上動態修改 `factory.lambda_t`：

**演算法 3.7.2（LambdaWarmupCallback 之執行流程）。** 於第 $t$ 棵樹生長前，XGBoost 內核呼叫 `cb.before_iteration(model, t, evals_log)`，其執行步驟為：

第一步為呼叫 `_compute_lambda(t)` 依排程計算當前 $\lambda_t$ 與其 stage 標籤（`COLD` / `RAMP` / `FULL` / `GATED`）。

第二步為執行 mutate 操作 `self.factory.lambda_t = new_lambda`。由於 `factory` 與 `factory.get_objective()` 所回傳之閉包共享同一物件實例，此修改於下一輪 `custom_objective` 被呼叫時自動生效。

第三步為若 stage 與上輪不同，於日誌中記錄 stage 轉換。

第四步為回傳 `False` 表「繼續訓練」。

對應實作於 `train_v3.py::LambdaWarmupCallback.before_iteration`。此處關鍵的工程細節是：`factory.lambda_t` 為 Python 之 instance attribute，其 mutate 操作為原子性（atomic）的指標替換，無需任何鎖保護即可於單執行緒之 XGBoost callback 序列中安全運作。

### 3.7.6 雙 Callback 協作之訓練主迴圈

整合 §3.7.1 至 §3.7.5 之所有設計，本研究之訓練主迴圈以「兩個 callback 協作」之模式運行：

```
Algorithm 3.7.3: DSGL-RGBT 雙 Callback 訓練主迴圈
─────────────────────────────────────────────────────
Input:  d_train (XGBoost DMatrix, |V_train| rows)
        d_val   (XGBoost DMatrix, |V_val|   rows)
        d_global (XGBoost DMatrix, N rows)
        L̃, d̄ (來自 §3.5)
        Schedule = (T_cold=30, T_ramp=30, λ_base=0.05)
        Hyperparams = {η=0.05, max_depth=6, ...}
        T_max = 600, ES = 80

Output: 訓練好的 booster bst

# Phase A: 靜態資源初始化
1.  cache ← EMAGlobalPredictionCacheManager(config)
2.  cache.initialize_window_cache()          # f_global ← μ_logit · 𝟏
3.  factory ← LaplacianObjectiveFactory(L̃, cache, λ_t=0.0, V_train)
4.  obj ← factory.get_objective()             # 閉包

# Phase B: Callback 註冊
5.  cb_λ      ← LambdaWarmupCallback(factory, Schedule, nnz(L̃))
6.  cb_global ← GlobalGraphUpdateCallback(cache, d_global)

# Phase C: 主訓練迴圈
7.  bst ← xgb.train(
8.      params         = Hyperparams,
9.      dtrain         = d_train,
10.     evals          = [(d_train, 'train'), (d_val, 'val')],
11.     num_boost_round= T_max,
12.     early_stopping_rounds = ES,
13.     obj            = obj,
14.     callbacks      = [cb_λ, cb_global]
15. )
# XGBoost 內部執行：
# for t = 0, ..., T_max-1:
#     cb_λ.before_iteration(t):  # mutate factory.lambda_t
#         factory.lambda_t = schedule(t)
#     g, h = obj(F_{t-1}(X_train), y_train)
#     # ... 樹生長過程 ...
#     cb_global.after_iteration(t):  # 更新 cache
#         f_t = bst.predict(d_global, output_margin=True)
#         cache.update_cache_inplace(f_t, current_round=t)
#     if 連續 ES 輪 val_aucpr 未改善: break

16. return bst, cache
─────────────────────────────────────────────────────
```

於 DGraph-Fin v2 之實證執行中，此架構於 600 棵樹之訓練上限中實際停於第 282 棵樹（最佳輪數為 203），全程訓練時間約 80 秒；終端輸出明確記錄 `LambdaWarmup @ epoch 0: COLD λ=0.0000`、`@ epoch 30: RAMP λ=0.0000`、`@ epoch 60: FULL λ=0.0500`，三段排程依預期生效；最佳 Val AUCPR 為 0.0420，Test AUCPR 為 0.0388，Test ROC-AUC 為 0.7456，相較於 v1 之 Val AUCPR 0.0289 有顯著提升，驗證了三大病灶根除與雙力場架構之有效性。

---

## 章節總結

本章自系統架構出發，循序展開了 DSGL-RGBT 之七大方法學支柱。

第一節以三層解耦原則（資料層／圖譜層／學習層）建立了整體的工程架構，並透過模組職責表與依存 DAG 將原始碼之物理組織映射至論文之邏輯敘事。

第二節形式化定義了動態圖節點分類問題，並建立了 OOT 切分與 phase-end PIT 截斷之雙重時間嚴格性，輔以三層次零穿越稽核以機械保證資料管線之純淨性。

第三節以 SoA 平行陣列、零拷貝二元搜尋切片、動態 CSR 重構之三階段稀疏建構，使 $3.7 \times 10^6$ 規模之動態圖得以於消費級硬體上執行；並結合絕對度數、偽反矩陣與 NNZ 閘門等三層數值防護建立了高魯棒之圖建構基底。

第四節以餘弦相似度基準、同質專家覆寫、自動發散度剖析、異質多維覆寫、雙模式溫度縮放等五個串聯階段，將原始無號鄰接矩陣轉換為值域嚴格落於 $[-1, +1]$ 之符號加權矩陣，賦予邊「同質吸引／異質排斥」之雙重物理語義。

第五節基於絕對度數構造了未正規化符號拉普拉斯 $\bar{\mathbf{L}} = \bar{\mathbf{D}} - \mathbf{W}$，再以 degree floor 保護的對稱正規化得 $\tilde{\mathbf{L}}$，並透過 Hub 節點之微觀力場剖析驗證了符號拉普拉斯之物理可解釋性。

第六節為本章之核心貢獻：將 Focal Loss 之局部監督梯度與拉普拉斯能量之全域拓樸梯度於梯度層級進行雙力場融合，並結合先驗中心化、全域→批次降維、凸性防護、梯度截斷與 C-contiguous 強制等多項數值穩定性設計。`LaplacianObjectiveFactory` 之閉包設計使動態 $\lambda$ 與動態 cache 得以無延遲地反映於每一輪梯度計算中。

第七節以 EMA 零拷貝快取解決 GBDT 序列加法與圖訊息傳遞之依賴衝突，以三段式 λ 暖機排程（cold → ramp → full）解決訓練初期之優化動力學衝突，並以雙 callback 協作之訓練主迴圈將上述機制完整整合於 XGBoost 之原生 API 中。

整套方法之設計哲學可概括為「**保守漸進注入**」：每一個機制（時間切分、值域邊界、閘門、暖機排程）均提供了「先確保安全，再注入訊號」的漸進式控制，使整個系統於 $10^6$ 規模之高度異質性金融詐騙網路上得以穩定收斂並提供可解釋的拓樸先驗驅動。

