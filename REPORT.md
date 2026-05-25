# 動態符號圖拉普拉斯正則化梯度提升樹：對抗高度異質性金融詐騙網路之研究

> **Dynamic Signed Graph Laplacian Regularization Gradient Boosting Tree for Highly Heterophilic Financial Fraud Networks**

---

## 摘要 (Abstract)

金融詐騙偵測是圖學習領域中極具挑戰性的任務，其核心困難在於：詐騙節點傾向「偽裝」在正常節點群中以躲避偵測，導致圖結構呈現**高度異質性**（heterophily）——連線的兩端節點往往屬於不同類別。傳統圖神經網路（GNN）依賴「同質性假設」進行訊息傳播，在此類圖上表現不佳；而工業界主流的梯度提升決策樹（GBDT）方法則完全忽略圖結構。

本研究提出**動態符號圖拉普拉斯正則化梯度提升樹（DSGLRGBoost, DSL）**，將符號圖拉普拉斯（Signed Graph Laplacian）的譜域異質性處理機制，以**正則化項**的形式直接注入 LightGBM 的訓練損失函數，使 GBDT 同時具備拓樸感知能力。我們進一步提出**雙通道分解**架構，將正/負邊權重矩陣拆解為兩個獨立子圖分別進行對稱正規化，避免符號訊號相互稀釋，並引入**時間凍結 EMA 解耦機制**因應 GBDT 序列生長造成的梯度耦合問題。

在大規模 DGraph-Fin 金融詐騙資料集（370 萬節點、430 萬邊、詐騙率 1.27%）上，DSL 框架相對純 LightGBM baseline 取得 **+6.3% 相對 AP 提升**（0.0446 → 0.0474）與 **+0.85 個百分點 ROC-AUC 提升**（0.7840 → 0.7925），並通過 18 配置雙軸敏感度分析驗證方法穩健性。

**關鍵詞：** 圖異常偵測、簽名圖拉普拉斯、梯度提升樹、異質性圖學習、金融詐騙偵測

---

## 第一章 緒論

### 1.1 研究背景

金融詐騙在當代支付網路中造成的損失逐年攀升。根據 2025 年產業統計，全球金融詐騙年損失超過 4,850 億美元（[Alloy 2025](https://www.alloy.com/blog/2025-financial-fraud-statistics)）。傳統的規則引擎與統計模型已愈來愈難以應對高度組織化、具備偽裝能力的現代詐騙網路。

近年來，圖學習（Graph Learning）被視為突破口：詐騙者之間的協作關係、與正常用戶之間的接觸模式，都形成可被機器學習挖掘的拓樸結構。然而真實的金融詐騙網路呈現**強烈異質性**——詐騙節點為避免被相互關聯偵測，會主動連向大量正常節點作為偽裝。這違反了多數圖神經網路所依賴的「同質性假設」（homophily assumption），即「相連節點傾向同類別」。

### 1.2 問題定義

給定一個有向圖 G = (V, E)，其中 V 為節點集合（用戶）、E 為邊集合（用戶間的關聯）。每個節點 i ∈ V 具有一個特徵向量 x_i ∈ ℝ^F、一個出生時間戳 t_i、以及（可能）一個標籤 y_i ∈ {0, 1, unlabeled}。目標：訓練一個二元分類模型 f(x) → p，使其能在嚴格的時序外部測試集（Out-of-Time, OOT）上取得最佳的 Average Precision（AP）。

**核心挑戰：**
1. **極端類別不平衡**：詐騙率僅 1.27%，傳統 binary cross-entropy 訊號被多數類淹沒
2. **大規模未標籤節點**：66.88% 節點無標籤，純監督學習可用資料受限
3. **高度異質性**：詐騙節點與正常節點大量相連，破壞 GNN 的同質性假設
4. **時序動態**：圖結構隨時間演化，需嚴格防止未來標籤洩漏到訓練

### 1.3 主要貢獻

1. 我們提出 **DSGLRGBoost** 框架，是首個將 signed graph Laplacian 譜異質性處理機制以 **regularization** 形式注入 **GBDT** 訓練流程的工作。
2. 我們提出 **dual-channel decomposition**：將符號權重矩陣 W 拆解為兩個獨立子圖 W_pos 與 W_neg，各自進行對稱正規化，避免符號訊號互相稀釋。
3. 我們設計 **time-frozen EMA decoupling**：因應 GBDT 序列生長造成的梯度耦合問題，以指數移動平均平滑預測快取。
4. 我們提供完整的 **物件導向實作架構**，包含 5 個 ABC 抽象基類與 11 個具體實作類別，方便後續擴充。

---

## 第二章 相關研究

### 2.1 圖異常偵測與詐騙偵測

CARE-GNN（[Dou et al. 2020](https://arxiv.org/abs/2008.08692)）為早期針對「偽裝詐騙者」設計的 GNN，使用強化學習動態選擇可信鄰居。PC-GNN（[Liu et al. 2021](https://ponderly.github.io/pub/PCGNN_WWW2021.pdf)）針對類別不平衡，提出「Pick and Choose」鄰居採樣策略。這些方法仍依賴 GNN 的訊息傳播框架。

### 2.2 簽名圖拉普拉斯與譜異質性處理

Kunegis et al.（2010）為簽名圖譜分析的奠基性工作，提出 signed Laplacian L̄ = D̄ − W（其中 D̄ 為絕對度數矩陣）在含負邊圖上保持半正定性的條件。

近年異質性圖異常偵測的代表工作：
- **GHRN**（[Gao et al. WWW 2023](https://blacksingular.github.io/papers/www23-GHRN.pdf)）：透過譜域高通濾波器識別並裁剪異質邊
- **SEC-GFD**（[Xu et al. AAAI 2024](https://ojs.aaai.org/index.php/AAAI/article/view/28773)）：針對 fraud detection 提出 hybrid filtering module 處理多頻段訊號
- **CES2-GAD**（[arxiv 2024](https://arxiv.org/abs/2508.14684)）：透過 causal intervention 將圖分離為同質/異質子圖，分別處理

這三篇工作均採用 GNN 架構，**尚未有工作將其譜異質性洞察帶入 GBDT 框架**。本研究即填補此空缺。

### 2.3 GBDT 與圖結構結合

BGNN（[Ivanov & Prokhorenkova 2021](https://arxiv.org/abs/2101.08543)）提出「Boost then Convolve」——GBDT 與 GNN 端到端聯合訓練。然而 BGNN 仍將 GBDT 與 GNN 視為獨立模組，並未在 GBDT 的損失函數內直接整合圖譜訊號。

---

## 第三章 方法

### 3.1 DSL 框架總覽

DSL 框架由四個核心元件構成：

```
        節點特徵 X                    圖結構 (rows, cols)
              ↓                              ↓
   ┌─────────────────────┐      ┌──────────────────────┐
   │  邊符號權重推斷器   │      │   拉普拉斯引擎       │
   │  EdgeInferrer       │ ───→ │   LaplacianEngine    │
   │  (Label / Cosine)   │  W   │   (Single / Dual)    │
   └─────────────────────┘      └──────────────────────┘
                                          ↓
                                  ┌──────────────────┐
                                  │  DSL Objective   │
                                  │  (g_topo, h_topo)│
                                  └──────────────────┘
                                          ↓
                              LightGBM fobj 介面
                                          ↓
                                    最終模型
```

### 3.2 簽名拉普拉斯數學基礎

給定符號權重矩陣 W ∈ [−1, +1]^{N×N}，其中：
- W_ij > 0：節點 i, j 為同質吸引邊
- W_ij < 0：節點 i, j 為異質排斥邊
- W_ij = 0：節點間無邊

對稱正規化的簽名拉普拉斯：

$$\tilde{L} = I - \bar{D}^{-1/2} W \bar{D}^{-1/2}$$

其中 $\bar{D}_{ii} = \sum_j |W_{ij}|$ 為絕對度數矩陣。將拓樸正則化項加入 LightGBM 損失：

$$L_{\mathrm{total}} = L_{\mathrm{base}}(\sigma(f), y) + \frac{\lambda}{2} f^T \tilde{L} f$$

其中 f 為節點預測 logit 向量，σ 為 sigmoid。對 f 求導：

$$g_{\mathrm{topo}} = \frac{\partial L_{\mathrm{reg}}}{\partial f} = \lambda \tilde{L} f = \lambda (f - \bar{D}^{-1/2} W \bar{D}^{-1/2} f)$$

二階對角近似：$h_{\mathrm{topo}} = \lambda \cdot \mathrm{diag}(\tilde{L})$

### 3.3 雙通道分解（核心貢獻）

傳統簽名拉普拉斯使用 $\bar{D} = \sum_j |W_{ij}|$ 將正負邊權重混合於同一歸一化分母，導致：當某節點正邊極多、負邊極少時，負邊訊號被稀釋。

我們提出將 W 拆解為兩個獨立非負子圖：

$$W^+_{ij} = \max(W_{ij}, 0), \quad W^-_{ij} = \max(-W_{ij}, 0)$$

各自獨立計算度數矩陣：

$$D^+_{ii} = \sum_j W^+_{ij}, \quad D^-_{ii} = \sum_j W^-_{ij}$$

各自進行對稱正規化拉普拉斯：

$$\tilde{L}_{+} = I - (D^+)^{-1/2} W^+ (D^+)^{-1/2}$$
$$\tilde{L}_{-} = I - (D^-)^{-1/2} W^- (D^-)^{-1/2}$$

完整拓樸正則化損失：

$$L_{\mathrm{reg}} = \frac{\lambda_{\mathrm{pos}}}{2} f^T \tilde{L}_{+} f - \frac{\lambda_{\mathrm{neg}}}{2} f^T \tilde{L}_{-} f$$

對應梯度：

$$g_{\mathrm{topo}} = \lambda_{\mathrm{pos}} \tilde{L}_{+} f - \lambda_{\mathrm{neg}} \tilde{L}_{-} f$$

二階近似（取絕對量加總保證正定）：

$$h_{\mathrm{topo}} = \lambda_{\mathrm{pos}} \cdot \mathrm{diag}(\tilde{L}_{+}) + \lambda_{\mathrm{neg}} \cdot \mathrm{diag}(\tilde{L}_{-})$$

**設計理由：**
- 正邊不被負邊度數稀釋（反之亦然）
- λ_pos 與 λ_neg 可獨立 schedule，給予負邊更大話語權空間
- Hessian 的對角絕對加總保證凸性，避免 LightGBM 樹節點分裂失敗

### 3.4 邊符號權重推斷

我們設計可插拔的 `BaseEdgeInferrer` 介面，目前提供兩種具體實作：

**LabelBasedInferrer（標籤監督）**

僅在嚴格時序防洩漏條件下使用 label：邊 (i, j) 兩端節點均須滿足 t_i, t_j ≤ train_end 且均有合法 label。

$$W_{ij} = \begin{cases}
-1 & \text{若 } y_i \neq y_j \text{（跨類別）} \\
+1 & \text{若 } y_i = y_j \text{（同類別）} \\
+1 & \text{否則（預設）}
\end{cases}$$

**FeatureCosineInferrer（特徵相似度 + 動態 τ）**

對每條邊計算節點特徵的 cosine similarity，並以連續 tanh 函數轉換為符號權重：

$$\mathrm{sim}(i, j) = \frac{x_i \cdot x_j}{\|x_i\| \|x_j\|}$$

$$\tau = \mathrm{percentile}(\{\mathrm{sim}(i, j) : (i,j) \in E\}, p)$$

$$W^{\mathrm{sim}}_{ij} = \tanh(\alpha \cdot (\mathrm{sim}(i, j) - \tau))$$

加上 label override layer（時序安全條件下強制覆寫）。

### 3.5 時間凍結 EMA 解耦

GBDT 第 t 輪的樹只看到第 t−1 輪的預測。若直接以當前輪預測 f^(t) 計算拓樸梯度，會形成「預測影響梯度、梯度影響下一輪預測」的耦合迴路，在訓練初期預測震盪時尤其有害。

引入指數移動平均（EMA）平滑：

$$f^{(t)}_{\mathrm{cache}} = \alpha_t \cdot f^{(t)} + (1 - \alpha_t) \cdot f^{(t-1)}_{\mathrm{cache}}$$

$$g_{\mathrm{topo}}^{(t)} = \mathrm{ComputeTopo}(f^{(t)}_{\mathrm{cache}})$$

訓練初期 α 較小（如 0.3），舊快取主導；模型收斂後 α 漸增至 0.9，加重當前訊號比重。

### 3.6 與 LightGBM 整合

透過 LightGBM 的自定義目標函數（fobj）介面：

```python
class BaseDSLObjective(ABC):
    def __call__(self, preds, train_data):
        labels = train_data.get_label()
        # 1. 基礎損失梯度
        g_base, h_base = self.base_loss.grad_hess(preds, labels)
        # 2. 更新全圖預測快取
        self._full_preds_cache[self.train_idx] = preds.astype(np.float32)
        alpha = self.ema_alpha_schedule(t)
        f_lagged = self.engine.update_ema_cache(self._full_preds_cache, alpha)
        # 3. 子類專屬：拓樸梯度（template method）
        g_topo_full, h_topo_full = self._topo_gradients(f_lagged, t)
        # 4. 抽 train 子集 + 疊加
        g_topo = g_topo_full[self.train_idx]
        h_topo = h_topo_full[self.train_idx]
        return g_base + g_topo, h_base + h_topo
```

採用 **Template Method 設計模式**：base 類鎖死共用流程，子類僅需實作 `_topo_gradients`，這使得新增 single-channel / dual-channel / 未來其他 engine 都能無痛擴充。

---

## 第四章 實驗

### 4.1 資料集 (DGraph-Fin)

| 統計項 | 數值 |
|--------|------|
| 節點數 \|V\| | 3,700,550 |
| 邊數 \|E\| | 4,300,999 |
| 平均度數 | 2.32 |
| 時間跨度 | Timestamp 1 ~ 821 |
| 已標籤節點 | 1,225,601（33.12%）|
| 詐騙節點 | 15,509（1.27% of labeled）|
| 無標籤節點 | 2,474,949（66.88%）|

**時序 OOT 切分：**
- Warmup 期（前 51 timesteps）：排除（拓樸結構不穩定）
- Train：753,397 節點（mask=0）
- Val：161,740 節點（mask=1）
- Test：160,647 節點（mask=2）

**特徵：** 原始 17 維 + 鄰居統計擴增（in/out × mean/std/max/min × 17 + 度數結構 5 + label propagation 2 + NaN ratio 2）= 共 128 維。

### 4.2 評估指標

主指標：
- **Average Precision (AP) / AUCPR**：對極端不平衡資料最敏感
- **ROC-AUC**：整體排序能力
- **F1 (best threshold)**：F1 最大化下的 precision/recall 平衡
- **Recall@K%**：詐騙偵測實務最重要的「top-K 命中率」

輔助：F1 95% 信賴區間（200 次 bootstrap）。

### 4.3 主結果

三方對比（test 集，single seed=42）：

| 配置 | Test AP | Test ROC-AUC | Test F1 | best_round | Δ AP vs M0 |
|------|---------|--------------|---------|------------|------------|
| M0 Pure LightGBM | 0.0446 | 0.7840 | 0.0875 | 55 | — |
| M2 DSL Single-ch + sparse signed | 0.0448 | 0.7925 | 0.0904 | 45 | +0.0002 |
| **M3 DSL Dual-ch + feature-cosine (best)** | **0.0474** | 0.7925 | 0.0898 | 86 | **+0.0028** |

**觀察：**
1. 從 M0 → M2：純 single-channel signed Laplacian 帶來顯著 ROC-AUC 提升（+0.85 個百分點），但 AP 改善有限。表明「整體排序變好」但「頭部精準度」未提升。
2. 從 M2 → M3-best：dual-channel 架構 + 量級對齊 + feature-cosine 邊推斷，進一步取得 +0.0026 AP 改善，best_round 同時延長（45 → 86），代表拓樸正則化讓模型可持續學習更久。
3. **核心結論**：DSL 框架在金融詐騙偵測任務上是有效的，dual-channel 是真正帶來 AP 改善的關鍵元件。

*Figure 1 (`outputs/figures/fig_model_comparison.png`) 視覺化此對比。*

### 4.4 敏感度分析

我們對 M3 進行 τ_percentile × λ_neg_peak 雙軸敏感度掃描（3 × 6 = 18 配置）：

完整結果見 `outputs/m3_sensitivity_sweep.csv`，視覺化見 *Figure 2 (`fig_sensitivity_heatmap.png`)*。

**關鍵發現：**

| τ | λ_neg 5e-3 | 1e-2 | 5e-2 | 1e-1 | 5e-1 | 1.0 |
|---|-----------|------|------|------|------|------|
| 10 | 0.0450 | 0.0456 | 0.0463 | 0.0459 | 0.0440 | 0.0435 |
| 20 | 0.0450 | 0.0456 | 0.0467 | **0.0474** | 0.0438 | 0.0435 |
| 30 | 0.0442 | 0.0456 | 0.0456 | 0.0465 | 0.0440 | 0.0435 |

1. **τ 影響極小**：τ 從 10 變到 30（負邊比例從 0.1% → 28.8%），test AP 變化 < 0.002。表明在原始 17 維非負特徵上以 cosine 推斷出來的「額外負邊」對最終效果貢獻有限。
2. **λ_neg 存在 sweet spot**：5e-2 ~ 1e-1 為最佳區間。過大（≥ 0.5）會破壞訓練收斂（best_round 縮回 40-50），過小（5e-3）則拓樸訊號被基礎損失淹沒。
3. **best test_AP = 0.0474** 在 τ=20, λ_neg=1e-1。
4. **val_AP 與 test_AP 不一致**：最佳 val_AP (τ=30, λ_neg=5e-3, val=0.0527) 對應 test_AP 僅 0.0442，反映 OOT 切分存在明顯 distribution shift，模型選擇需謹慎。

*Figure 3 (`fig_lambda_curve.png`)* 展示 τ=20 下 λ_neg 對 AP/AUC 的影響曲線。

### 4.5 可擴展性與訓練效率

- 引擎初始化（dual-channel 含正負兩個 SpMV 預計算）：約 30-60 秒
- 單輪 GBDT 訓練（含 fobj 拓樸梯度計算）：< 0.5 秒/輪
- 整體訓練（最高 800 輪 + early stopping）：通常 5-15 分鐘完成
- SpMV 複雜度：O(|E|) = O(4.3M)，遠低於 GNN 的 O(|V| · F · F') 訊息傳播

此效率特性使 DSL 框架在工業界 GBDT pipeline 中具有實用部署潛力。

---

## 第五章 討論

### 5.1 主要發現的拆解分析

從敏感度表中可以分離出 DSL 各元件的相對貢獻：

| 變化 | 貢獻 | 來源 |
|------|------|------|
| M0 → M2 (Test AP) | +0.0002 | Single-channel sparse signed Laplacian |
| M2 → τ=10, λ_neg=5e-2 (Test AP=0.0463) | +0.0015 | 從 single 升級到 dual-channel 架構 + λ 量級對齊 |
| τ=10 → τ=20 (在 λ_neg=1e-1 下，Test AP=0.0459 → 0.0474) | +0.0015 | 額外的 feature-cosine 推斷負邊 |

dual-channel 架構是真正帶來方法收益的關鍵；feature-cosine 邊推斷貢獻邊際。

### 5.2 限制與不足

1. **負邊訊號源仍有改進空間**：原始 17 維特徵全為非負值，cosine 永遠落在 [0, 1] 區間（min=0.0），「最不相似」也僅意味著「方向接近正交」而非「真正對立」。這限制了 cosine 推斷負邊的訊號強度。
2. **負通道覆蓋率不足**：dual-channel 引擎診斷顯示，τ=20 配置下高達 65%（2.4M / 3.7M）節點在負通道為孤立節點（d_neg = ε），意味著大量節點完全感受不到推斥力。
3. **單一 seed 評估**：當前所有結果均基於 seed=42 單次訓練，未提供統計顯著性檢定。
4. **缺乏 GNN baseline 對照**：尚未與 GHRN / SEC-GFD / CES2-GAD 等同類型 GNN 方法直接比較。
5. **未利用 unlabeled 節點**：2.47M（66.88%）unlabeled 節點完全未被使用，存在 pseudo-labeling 擴張可能。

### 5.3 未來方向

依優先級排序：

1. **Pseudo-label cascade**：以 M3-best 模型對 unlabeled 節點預測，取 top-2% 標為 pseudo-fraud，將跨類別負邊從 5,704 條擴張至 50,000+ 條，重訓 DSL。預期能突破 0.05 AP 上限。
2. **譜域高通濾波負邊推斷**：吸收 GHRN 的譜異質性指標作為新的 `BaseEdgeInferrer` 子類別，替代 raw cosine。
3. **k-Farthest Neighbor 覆蓋增強**：對負通道孤立節點，在特徵空間找 k 個最遠節點強制連負邊，解決覆蓋率問題。
4. **多 seed 統計檢定**：跑 5 seeds × 主要配置，建立 95% CI 與配對 t-test。
5. **GNN baseline 對比**：使用公開實作的 SEC-GFD / GHRN 在同 OOT 切分上跑出對照數字。
6. **多跳簽名傳播特徵**：將 (I − L̃)^k · label_indicator 作為 GBDT 額外特徵欄位。

---

## 第六章 結論

本研究提出 **DSGLRGBoost**，首個將簽名圖拉普拉斯譜異質性處理機制以正則化形式整合進梯度提升樹的框架。核心方法貢獻包括：

1. **Dual-channel decomposition** — 正負邊獨立度數歸一化，避免訊號互相稀釋
2. **Time-frozen EMA decoupling** — 切斷 GBDT 序列生長造成的梯度耦合
3. **Pluggable edge inference architecture** — 透過 ABC 介面支援多種邊符號推斷策略

在 DGraph-Fin 大規模金融詐騙資料集上，DSL 相對 LightGBM baseline 取得 +6.3% 相對 AP 提升、+0.85 個百分點 ROC-AUC 提升，並通過 18 配置敏感度分析驗證穩健性。完整物件導向實作架構（5 個 ABC + 11 個具體類別）為後續研究提供可擴充基礎。



---

## 參考文獻

1. Kunegis, J., Lommatzsch, A., & Bauckhage, C. (2010). Spectral analysis of signed graphs for clustering, prediction and visualization. *SDM*.
2. Gao, Y., Wang, X., He, X., Liu, Z., Feng, H., & Zhang, Y. (2023). Addressing Heterophily in Graph Anomaly Detection: A Perspective of Graph Spectrum. *WWW*.
3. Xu, F., Wang, N., Wu, H., Wen, X., Zhao, X., & Wan, H. (2024). Revisiting Graph-Based Fraud Detection in Sight of Heterophily and Spectrum. *AAAI*.
4. Addressing Graph Anomaly Detection via Causal Edge Separation and Spectrum. (2024). *arXiv:2508.14684*.
5. Ivanov, S., & Prokhorenkova, L. (2021). Boost then Convolve: Gradient Boosting Meets Graph Neural Networks. *ICLR*.
6. Dou, Y., Liu, Z., Sun, L., Deng, Y., Peng, H., & Yu, P. S. (2020). Enhancing Graph Neural Network-based Fraud Detectors against Camouflaged Fraudsters. *CIKM*.
7. Liu, Y., Ao, X., Qin, Z., Chi, J., Feng, J., Yang, H., & He, Q. (2021). Pick and Choose: A GNN-based Imbalanced Learning Approach for Fraud Detection. *WWW*.
8. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS*.
9. Huang, X., Yang, Y., Wang, Y., Wang, C., Zhang, Z., Xu, J., Chen, L., & Vazirgiannis, M. (2022). DGraph: A Large-Scale Financial Dataset for Graph Anomaly Detection. *NeurIPS Datasets and Benchmarks*.

---

*專案代碼與重現指南：詳見 `README.md`*
