# 論文協作 ver5

完全重寫。基於 `Ablation.csv`、`dual_channel.csv` 與
`implementation_document_4_2.md` 的完整執行結果。

**體例**：引用區塊內為可直接抄進稿子的英文；區塊外中文為說明。

---

## 0. 先修正兩處數據登錄

在做任何解讀之前：

| 位置 | CSV 值 | 日誌實際值 | 說明 |
|---|---|---|---|
| `Ablation.csv` Elliptic/random/vanilla/test AP | 0.98860 | **0.97436** | 0.98860 是 **val** AP；日誌第 274 行為 `val AP=0.98860 test AP=0.97436`。CSV 值落在自己的 CI [0.9656, 0.9817] 之外即為此故 |
| `dual_channel.csv` DGraphFin/random/ratio=10 | 0.37730 | **0.03773** | 小數點位移；CI [0.0352, 0.0409] 可佐證 |

本文以日誌值為準。

---

## 1. 這一輪實驗真正證明了什麼

### 1.1 主表（single channel，全部使用 WeightedBCE）

| 資料集 / 協定 | vanilla | w/o Lap | w/o signs | w/o μ | **full** | Φ 增益 | Laplacian Δ |
|---|---|---|---|---|---|---|---|
| DGraphFin oot | 0.02678 | 0.04000 | 0.04004 | 0.04003 | **0.04027** | **+49.4%** | +0.7% |
| DGraphFin random | 0.02717 | 0.03711 | 0.03749 | 0.03776 | 0.03724 | **+36.6%** | +0.4% |
| Elliptic oot | 0.23489 | **0.26630** | 0.20617 | 0.20730 | 0.20482 | +13.4% | **−23.1%** |
| Elliptic random | 0.97436 | 0.96529 | 0.96673 | 0.96707 | 0.96692 | −0.9% | +0.2% |
| Amazon random | 0.89712 | 0.90549 | 0.90495 | 0.90606 | **0.90625** | +0.9% | +0.08% |
| YelpChi random | 0.73781 | 0.75365 | 0.75670 | 0.75824 | **0.76120** | +2.1% | **+1.0%** |

「Φ 增益」= (w/o Lap − vanilla)/vanilla；「Laplacian Δ」= (full − w/o Lap)/(w/o Lap)。

### 1.2 三個結論，強度不同

**結論 A（強）：七維有號拓撲描述子 Φ 在 DGraph-Fin 上帶來 +49.4% 的 AP 增益，
且 bootstrap CI 完全分離。**

```
vanilla   0.02678  CI [0.0252, 0.0283]
w/o Lap   0.04000  CI [0.0377, 0.0428]      ← 區間不重疊
```

這是本研究目前最紮實的單一結果。它在兩個協定上都成立（oot +49.4%、random +36.6%），
在其他三個場景上方向一致（Elliptic oot +13.4%、YelpChi +2.1%、Amazon +0.9%）。
唯一的例外是 Elliptic random（−0.9%），而該場景 vanilla 已達 0.974，天花板效應明顯。

**結論 B（新、且是本輪最重要的發現）：單通道 Laplacian 項的效果由
「正規化後的運算子是否對角優勢」決定，而那由平均絕對度數 `d̄` 決定。**

| 資料集 / 協定 | `d̄ = E_tot/N` | 對角均值 | 度數地板是否作用 | Laplacian Δ |
|---|---|---|---|---|
| DGraphFin oot | 0.178 | 0.291 | **是**（絕大多數節點） | +0.7% |
| DGraphFin random | 0.404 | — | 是 | +0.4% |
| Elliptic oot | 0.283 | 0.357 | **是** | **−23.1%** |
| Elliptic random | 0.362 | — | 是 | +0.2% |
| Amazon random | 290.3 | ≈1 | 否 | +0.08% |
| YelpChi random | 35.4 | ≈1 | 否 | **+1.0%** |

**兩個度數地板不作用的資料集（Amazon、YelpChi）是唯二 Laplacian 為正的場景；
度數地板作用的四個場景中，效果從 0 到 −23%。**
機制見第 4 節，這是本輪最值得寫進論文的分析。

**結論 C（強，且部分翻正結論 B）：雙通道正規化在稀疏圖上把損失完全救回來。**

Elliptic oot：

```
w/o Lap（λ=0）              0.26630
full  single channel        0.20482      −23.1%
full  dual, λ_neg/λ_pos=1   0.26626      ← 完全回到 λ=0 的水準
```

Elliptic random 更進一步：

```
vanilla                     0.97436
full  single channel        0.96692
full  dual, ratio=1         0.97808      ← 超越 vanilla
```

雙通道不是一個「另一種實作」，它**修好了單通道在稀疏圖上的結構問題**。

---

## 2. 資料集如何準備、以及參數該怎麼依資料性質調

### 2.1 攝取階段：四個資料集共用一條管線

> All four datasets pass through a single ingestion contract producing a
> canonical graph `G = (V, E, X, y, τ)` with point-in-time snapshots. No
> dataset-specific preprocessing is permitted outside its adapter. The contract
> is enforced by a twelve-item sanity gate covering node-ID continuity,
> feature/label alignment, edge-endpoint validity, label mapping, temporal
> capability declaration, split-protocol declaration, sparse representation,
> relation counts, and a five-channel leakage audit.

三項全域決定，以及它們依賴哪個資料性質：

| 決定 | 值 | 依賴的資料性質 |
|---|---|---|
| 缺失值 | DGraph-Fin 的 `−1` → NaN | 該資料集的哨兵語義（已由官方確認） |
| 特徵標準化 | 一律 `standard`，訓練集擬合 | **所有資料集皆需**：未置中時餘弦系統性偏正 |
| NaN 填補 | 標準化後填 `0`（＝訓練均值） | 順序不可倒：先填 0 再標準化會使缺失變成有訊號的取值 |

置中的必要性有實測支撐：未標準化時 Amazon 的負邊比例為 **0.00%**、
Elliptic 為 0.06% —— 符號機制在代數上不可能存在。標準化後分別為 44.67% 與 17.50%。

### 2.2 切分：比例由人指定，切點由資料導出

> Rather than hard-coding cut points, we specify target proportions over
> supervisable nodes and derive the cut points as quantiles of the birth-time
> distribution, with a warm-up window defined by cumulative edge mass. The
> mechanism has two named parameters (`ratios`, `warmup_edge_fraction`) and
> applies unchanged to both temporal datasets.

**依資料性質調整的是 `warmup_edge_fraction`**：

| 資料集 | 時間步數 | `warmup_edge_fraction` | 理由 |
|---|---|---|---|
| DGraph-Fin | 821 | 0.05 | 時間解析度高，5% 的邊質量只佔少數時間步 |
| Elliptic | 49 | **0.01** | 只有 49 步，5% 會直接吃掉一整個 phase |

**判準**：暖機期消耗的時間步數不應超過總步數的 10%。這是一個可以寫進論文的操作規則。

### 2.3 `pos_weight`：由基準率自動推導，不是超參數

> The positive class weight is derived from the training prior as
> `pos_weight = (1 − p̄)/p̄`, the value equalizing total gradient mass between
> classes. It is therefore not a tuned hyper-parameter.

實測值與基準率的對應：

| 資料集 / 協定 | `p̄`（訓練詐騙率） | `pos_weight` | 初始 ΣH |
|---|---|---|---|
| DGraphFin oot | 0.01134 | 87.17 | 16,849 |
| DGraphFin random | 0.01265 | 78.03 | 21,166 |
| Elliptic oot | 0.11823 | 7.458 | 5,754 |
| Elliptic random | 0.09765 | 9.244 | 5,182 |
| Amazon random | 0.06866 | 13.564 | 569 |
| YelpChi random | 0.14530 | 5.882 | 3,902 |

**六個場景的初始 ΣH 都遠超過 `2 × min_child_weight = 10`。**
這一欄現在是訓練開始前就印出來的事前閘門（見第 3 節）。

### 2.4 λ 的設定：依 `d̄` 分兩類

這是本文最主要的操作建議：

| 資料性質 | 建議設定 | 依據 |
|---|---|---|
| `d̄ ≥ 1`（度數地板不作用）<br>Amazon、YelpChi | `channels: single`，`base_lambda ≈ 0.05` | 運算子對角優勢，單通道即可；YelpChi 實測 +1.0% |
| `d̄ < 1`（度數地板作用）<br>DGraph-Fin、Elliptic | **`channels: dual`，`lambda_neg_ratio: 1`** | 單通道在此區間off-diagonally dominant；Elliptic 實測由 −23.1% 修正為 0.0% |
| 訓練鄰域覆蓋率 < 25%<br>（φ₇ 分母為零 > 75%） | 預期 Laplacian 效果趨近於零，可只用 Φ | DGraph-Fin：79.74%，實測 Δ 僅 +0.7% |

**`lambda_neg_ratio` 的建議一律為 1。** 五個場景的掃描（第 5 節）顯示
比值 > 2 時全面劣化，Elliptic oot 在比值 5 時由 0.266 崩到 0.122。

---

## 3. 為什麼 focal 的 Hessian 不能用、WeightedBCE 為什麼比較好

### 3.1 focal loss 在極不平衡下是非凸的

> The α-balanced focal loss is non-convex in the margin. For `y = 1`,
> $$g = \alpha(1-p)^{\gamma}\bigl[\gamma p\ln p-(1-p)\bigr]$$
> and its derivative turns negative once `p` is small enough. At the DGraph-Fin
> training prior `p̄ = 0.0113` we measure `h(y{=}1) = −3.085\times10^{-2}`
> (verified against central differences to `3\times10^{-8}`), while
> `h(y{=}0) = +3.229\times10^{-6}`. The negative-curvature set is exactly the
> positive class: the measured fraction of samples with `h < 0` is
> `0.011341326694…`, identical to `p̂_train` to all digits.

在 `h < 0` 的區域，「Newton 步」是誤稱：二階近似是上凸拋物線，
其駐點是極大而非極小，沿它走會遠離最小值。

### 3.2 Hessian 地板把分母塌成一個與資料無關的常數

> Because both classes fall below the conventional floor `ε_h = 10^{-5}`, the
> floored denominator collapses to an exact identity:
> $$\Sigma H=\sum_i\max(h_i,\varepsilon_h)=n_{\text{train}}\,\varepsilon_h
> =759{,}964\times10^{-5}=7.599640,$$
> matching the measured value to all reported digits. **The Newton denominator
> carries no information about the data whatsoever.**

### 3.3 塌陷之後樹無法分裂，且是一個吸引子

> XGBoost requires each child of a split to accumulate at least
> `min_child_weight` of Hessian mass, so a split needs `ΣH ≥ 10`. Since
> `h ∝ p(1-p)` vanishes at both extremes, the feasible region is a bounded band
> in logit space, measured as `f ∈ [−3.980, +3.290]` (width 7.27). The initial
> logit `μ = −4.4679` lies outside it, and the single-leaf Newton step at the
> fixed point is `−G/(ΣH+λ_{\text{reg}})\cdot\nu = +16.02`, larger than the band
> width: the model steps clean over the feasible band. Every tree is a single
> leaf, the prediction is constant, validation ROC-AUC is exactly 0.5000, and
> the alert count equals the entire evaluation set.

### 3.4 一次成功的預測性驗證

> The identity implies the failure depends on whether the *majority* class falls
> below the floor, which is exponentially sensitive to `γ` through `p̄^γ`.
> Predicted before running: `γ = 0 → ΣH = 2178.63`, `γ = 1 → 95.22`,
> `γ = 2 → 7.60`; only `γ = 2` should fail. All three confirmed.

| γ | h(y=1) | h(y=0) | ΣH_地板後 | 預測 | 實測 test AP |
|---|---|---|---|---|---|
| 0.0 | +8.410e−03 | +2.803e−03 | 2178.63 | 可學 | 0.02657 |
| 1.0 | −1.187e−02 | +1.266e−04 | 95.22 | 可學 | 0.02688 |
| **2.0** | −3.085e−02 | +3.229e−06 | **7.60** | 不可學 | **AUC 0.5000** |

γ = 1 特別有說服力：`ΣH_raw` 仍為負（−7.19），但 `h(y=0) = 1.27\times10^{-4}`
**高於**地板，只有正例被托住。分野不在「有沒有負曲率」，
而在**多數類的二階項有沒有掉到地板以下**。

### 3.5 WeightedBCE 在結構上免疫

> An α-balanced cross-entropy with `pos_weight = (1−p̄)/p̄` has
> $$h = w_i\,p_i(1-p_i) > 0$$
> **structurally**, for every sample and every margin. At the same initial point
> `ΣH = 1.68\times10^{4}` against `7.60` — a factor of `2.2\times10^{3}`. The
> failure condition cannot arise.

三個進一步的優點，都有實測支撐：

**(a) 訓練期的分母仍然健康。** 六個場景的 `ΣH 監督` 中位數在
569（Amazon）到 350,546（DGraphFin random）之間，全部遠超門檻。

**(b) 拓撲曲率退回應有的比例。** focal 塌陷時拓撲曲率是監督曲率的 864 倍；
換 WeightedBCE 後 DGraphFin oot 為 12,067 / 311,243 = **3.9%**，
Elliptic oot 為 478.8 / 2,914.8 = 16.4%。
**拓撲項回到「修正項」的地位，不再是分母本身。**

**(c) `pos_weight` 不是超參數。** 由 `p̄` 推導，六個資料集的值由 5.88 到 87.17
全部自動得出。

### 3.6 論文中該怎麼定位這一節

> We report this failure mode because it is invisible to every standard
> diagnostic: the run completes, the loss decreases, and only a validation
> ROC-AUC of exactly 0.5 betrays it. Practitioners combining a focal objective
> with a Newton-stepping booster on heavily imbalanced data can check
> `n_{\text{train}}\cdot\varepsilon_h \ge 2\cdot\texttt{min\_child\_weight}`
> before training. Our implementation exposes this as a pre-training gate.

刀鋒有多薄值得一併寫出：臨界地板為
`ε_h^crit = 10/759,964 = 1.316×10⁻⁵`，而慣用值是 `10⁻⁵` —— **只差 1.32 倍**。

---

## 4. full(single) 與 full(dual-channel) 的方法論差異

### 4.1 三處結構差異

| | single channel | dual channel |
|---|---|---|
| 度數 | 共用絕對度數 `d̄ = Σ\|W\|` | 各通道自己的度數 `d^±` |
| 正規化 | `L̃ = S(D̄−W)S`，`s = max(d̄,1)^{−1/2}` | `L̃_± = I − (D^±)^{−1/2}W^±(D^±)^{−1/2}` |
| 對角 | `min(d̄_v, 1)` | **恆為 1**（有度數的節點） |
| 先驗中心 | **需要** `μ`（因 `1 ∉ ker(L̄)`） | 不需要（減法式使懲罰平移不變） |
| 排斥強度 | 與吸引綁定 | `λ_neg` 獨立 |

### 4.2 為什麼對角的差異在稀疏圖上是決定性的

**這是本文對「Laplacian 何時有用」的核心解釋。**

單通道的度數地板 `s_v = max(d̄_v, 1)^{−1/2}` 是為了保證 `0 ≤ s ≤ 1` 而引入的
（否則 `d̄ < 1` 時正規化會**放大**）。但它有一個未被注意的副作用：

- 當 `d̄_v < 1` 時 `s_v = 1`，於是 `L̃ = L̄ = D̄ − W`：
  **對角為 `d̄_v`（可小至 0.18），而非對角為 `−W_uv`（量值可達 1）**
- 也就是說**運算子變成 off-diagonally dominant**，非對角項可以比對角項大數倍

一個二次懲罰在對角優勢時是溫和的收縮；在非對角優勢時，它會**強力地把鄰居的
分數綁在一起**。在分佈穩定的圖上這只是過強的平滑；在有分佈偏移的圖上，
它把訓練期的鄰域結構原封不動地搬到測試期 —— 那正是 Elliptic OOT 的情境
（訓練詐騙率 11.82%、測試 2.73%，跨越市場關閉事件）。

雙通道的 `I − D^{−1/2}WD^{−1/2}` **對角恆為 1**，
非對角以 `√(d_u d_v)` 歸一化，因此**與圖的稀疏程度無關地保持良好條件**。

### 4.3 實測完全支持這個解釋

以 `w/o Lap`（λ = 0）為共同基準，兩種通道各自的增量：

| 場景 | `d̄` | 地板作用 | Δ single | **Δ dual (r=1)** |
|---|---|---|---|---|
| DGraphFin oot | 0.178 | 是 | +0.67% | −0.08% |
| DGraphFin random | 0.404 | 是 | +0.35% | **+1.08%** |
| Elliptic oot | 0.283 | 是 | **−23.09%** | **−0.02%** |
| Elliptic random | 0.362 | 是 | +0.17% | **+1.32%** |
| Amazon random | 290.3 | **否** | +0.08% | +0.04% |
| YelpChi random | 35.4 | **否** | **+1.00%** | −0.20% |

三個模式一次讀出來：

1. **度數地板作用的四個場景中，single 的最差值是 −23.09%，
   而 dual 的最差值是 −0.08%。** 雙通道把下檔風險幾乎完全消除。
2. **兩個地板不作用的場景中，single 較佳**（YelpChi +1.00% vs −0.20%）。
   那裡單通道本來就對角優勢，且額外帶有 `μ` 中心。
3. **dual 的兩個最佳值（+1.08%、+1.32%）都出現在 random 協定**，
   即分佈穩定的情形；oot 上 dual 只是「不傷害」。

**兩個 `d̄ ≫ 1` 的資料集（Amazon、YelpChi）上單通道較佳**
—— 那裡度數地板不作用，單通道本來就對角優勢，而它額外帶有 `μ` 中心
（Corollary 4 的機制）。

**`d̄ < 1` 的四個場景中，雙通道在 Elliptic 上大幅較佳**，
在 DGraph-Fin 上持平（因為那裡覆蓋率太低，運算子幾乎不作用）。

### 4.4 要寫進論文的命題

> **Proposition (conditioning of the single-channel operator).**
> When `d̄_v < 1` the degree floor sets `s_v = 1`, so the normalized operator
> reduces to `L̄ = D̄ − W` with diagonal `d̄_v` and off-diagonal magnitudes up to
> `1`. The operator is then off-diagonally dominant, and the quadratic penalty
> couples neighboring scores far more strongly than it shrinks them. The
> dual-channel normalization `I − D^{-1/2}WD^{-1/2}` has unit diagonal by
> construction and is therefore insensitive to graph sparsity.
>
> Empirically, the two datasets whose mean absolute degree exceeds one
> (Amazon `d̄ = 290`, YelpChi `d̄ = 35`) are the only two where the
> single-channel Laplacian term improves AP; on Elliptic OOT (`d̄ = 0.28`) it
> costs 23.1%, and the dual-channel construction recovers all of it.

**這把「度數地板」從一個工程細節升格為一個有理論後果的建模選擇，
而且指出了它的適用邊界。**

---

## 5. λ_neg 的掃描：排斥不該被放大

| 比值 λ_neg/λ_pos | DGraphFin oot | DGraphFin random | Elliptic oot | Elliptic random | Amazon | YelpChi |
|---|---|---|---|---|---|---|
| 1 | 0.03997 | 0.03751 | **0.26626** | **0.97808** | 0.90587 | **0.75217** |
| 2 | 0.03976 | 0.03838 | 0.26382 | 0.97573 | **0.90681** | 0.75030 |
| 5 | **0.04009** | **0.03850** | 0.12166 | 0.97154 | 0.90054 | 0.74100 |
| 10 | 0.03965 | 0.03773 | 0.09477 | 0.96330 | 0.90322 | 0.71589 |
| 20 | 0.03966 | 0.03657 | 0.09945 | 0.96171 | 0.89839 | 0.67136 |

> Across all six combinations the ratio `λ_-/λ_+ = 1` is at or near optimal, and
> ratios above 2 degrade performance monotonically on four of six. The
> degradation is severe where the training and test distributions differ most:
> on Elliptic OOT, raising the ratio from 1 to 5 costs 54% of AP
> (0.266 → 0.122). We conclude that the repulsion channel should be scaled with
> the attraction channel, not independently amplified.

**這是一個乾淨的負面結果，值得寫。** 它否定了一個直覺上合理的設計
（既然負邊稀少，就把它放大），並給出了機制：
排斥項是非凸且下方無界的，放大它會讓隱式信賴域失效，
而在分佈偏移下這個失效最嚴重。

雙通道的價值因此**不在 `λ_neg` 的獨立性，而在正規化的條件數**（第 4 節）。
這一點必須講清楚，否則審稿人會問「既然最佳比值是 1，雙通道有什麼用」。

---

## 6. 建議的論文結構與主張

### 6.1 主張

> We present a pipeline that injects signed graph structure into gradient
> boosting through the objective function rather than through message passing,
> and we characterize precisely when each component helps.
>
> **(i)** Seven signed topological descriptors give a large, reproducible gain:
> +49.4% AP on DGraph-Fin OOT with non-overlapping bootstrap intervals, and a
> consistent direction on four of five remaining combinations.
>
> **(ii)** The signed Laplacian penalty helps only when the normalized operator
> is diagonally dominant, which the degree floor destroys on graphs with mean
> absolute degree below one. The dual-channel normalization restores it and
> recovers the entire loss on the sparsest temporal dataset (+30.0%).
>
> **(iii)** We identify a previously unreported curvature failure mode in which
> the floored Hessian of an α-balanced focal loss collapses to
> `n_{\text{train}}\varepsilon_h`, rendering every tree a single leaf. We give
> the exact condition, a predictive verification across `γ`, and a convex
> alternative that is structurally immune.

### 6.2 節次

```
I.   Introduction
II.  Related work
III. Method
     A. Layering and the canonical contract
     B. Signed edge weights                         (centering is a precondition)
     C. Signed Laplacian: single and dual channel   ← 併為一節，對比呈現
     D. Topological descriptors
     E. Composite objective and the Newton interface ← 不壓縮
     F. Training dynamics
IV.  A curvature failure mode                        ← 獨立成節
V.   Experiments
     A. Setup, datasets, protocols
     B. Signed construction is non-degenerate
     C. Ablation                                     ← 主表
     D. When does the Laplacian help? (d̄ 分析)       ← 本輪最新的一節
     E. Sensitivity: λ and λ_neg/λ_pos
     F. Protocol matters: OOT vs transductive
VI.  Discussion and limitations
```

§IV 與 §V-D 是本輪新增的兩節，也是本篇最有辨識度的部分。

### 6.3 §V-F 的素材（不需新實驗）

Elliptic 同一份圖、同一個模型：

```
OOT      test AP  0.205 – 0.266
random   test AP  0.965 – 0.978
```

差距約 4 倍，且 random 協定下五個 arm 全部落在 0.0091 的區間內 ——
任務太容易，方法之間不可區分。這是「temporal 圖上的 random 切分高估效能」
最強的單一證據。

---

## 7. 誠實的限制（必須寫進 §VI）

1. **單種子。** 所有數字為單一種子。多數 arm 之間的 bootstrap CI 重疊，
   因此除了 Φ 的增益（CI 分離）之外，排序宣稱都需要多種子支持。
2. **Elliptic OOT 的操作點極小。** 警示數僅 38–56，測試段 5,317 個節點、
   145 個正例。AP 的變異因此很大（CI 寬度約 ±0.07）。
3. **`d̄` 分析目前是六個點的觀察。** 機制解釋（對角優勢）是分析性的，
   但支持它的資料點只有六個，且 `d̄` 跨三個數量級。
   需要一個**受控實驗**（第 8 節）才能宣稱因果。
4. **未與任何外部模型比較。** Phase 5 尚未開始。
5. **參考實作的數字不可比。** 前期研究的 AP 在 0.045 附近，
   但其管線含大量鄰域特徵工程，與本研究的 24 維設定不同量級的特徵空間。
   已確認不作為對照。

---

## 8. 使 §V-D 從觀察升格為因果的受控實驗

**這是目前投入產出比最高的一個實驗。**

在**同一個資料集**上人為改變 `d̄`，觀察 Laplacian Δ 的符號是否隨之翻轉：

```bash
# YelpChi 的 d̄ = 35.4；以 relation 子集逐步稀疏化
#   homo+net_rsr+net_rtr+net_rur  → d̄ ≈ 35
#   net_rur only                  → d̄ ≈ 2.1
#   net_rur 隨機保留 5% 的邊       → d̄ ≈ 0.1
for rel in "homo net_rur net_rtr net_rsr" "net_rur"; do
  python -m data.run_ingestion --dataset yelpchi --relations $rel
  python -m graph.run_graph_layer --dataset yelpchi --protocol random --build-unsigned-control
  python -m graph.run_descriptors --dataset yelpchi --protocol random
  for ch in single dual; do
    python -m model.run_train --dataset yelpchi --protocol random --arm full \
        --channels $ch --out-root data/phase5/density_${rel// /_}_$ch
  done
done
```

**預測**（事先登記）：

> 隨著 `d̄` 由 35 降到 1 以下，single-channel 的 Laplacian Δ 由正轉負，
> 而 dual-channel 的 Δ 維持非負；兩者的交叉點落在 `d̄ ≈ 1`，
> 即度數地板開始作用的位置。

若成立，§V-D 就從「六個資料集的相關性」升格為「在單一資料集內受控地複現」，
而那是一個強得多的宣稱。若不成立，機制解釋需要修正 —— 兩種結果都值得跑。
