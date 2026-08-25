# 論文協作 ver2

接續 `docs/論文協作.md`。本版把新整併的三個模組
（可注入基礎損失、雙通道 Laplacian、邊符號來源）納入論文結構，
並據此**再修一次主張的形狀**。

**體例同前**：引用區塊內是可直接抄進稿子的英文；區塊外的中文是給您的說明。

---

# 第一部分：新模組如何改變論文的骨架

## 1.1 一個發現改變了兩件事

`WeightedBCE` 的二階項 `h = w·p(1−p) > 0` 是**結構上**恆成立的。
在 DGraph-Fin OOT 的初始點實測：

| 損失 | h(y=1) | h(y=0) | ΣH | 可分裂 |
|---|---|---|---|---|
| focal γ=2（真實 Hessian + 地板） | −3.085e−02 → 1e−5 | 3.229e−06 → 1e−5 | **7.60** | ✗ |
| WeightedBCE（pos_weight = 87.2） | +9.774e−01 | +1.121e−02 | **16,849** | ✓ |

相差 **2,217 倍**。這件事改變了論文的兩處：

**(a) 失效模式的定位從「我們的問題」變成「focal loss 的性質」。**
原本第 §IV-C 節讀起來像在坦白一個 bug；現在它可以寫成一個
**對社群有用的一般性結果**：α-balanced focal loss 的真實 Hessian 在極不平衡下
為負，把它接到 Newton 型 GBDT 上會在特定但不罕見的參數組合下
產生一個**完全靜默**的失效。而凸的加權交叉熵沒有這個問題。

**(b) 基礎損失變成一個 ablation 軸，而不是一個隱式假設。**
論文可以同時報告 `weighted_bce` 與 `focal`，並指出後者需要額外的
二階項處置才能使用。這比只報告一個設定要誠實，也更有資訊量。

## 1.2 主張的形狀（第三次修正）

| 版本 | 主張 | 為什麼被修正 |
|---|---|---|
| 初版 | 有號 Laplacian 正則化帶來增益 | λ 掃描：五個健康場景零個顯著為正 |
| ver1 | 拓撲先驗買的是分佈偏移下的穩健性 | Elliptic OOT 的 CI 與 λ=0 大幅重疊 |
| **ver2** | **見下** | — |

> **建議的 ver2 主張**
>
> 我們提出一個把有號圖結構注入梯度提升的完整管線，其中
> **(i) 七維有號拓撲描述子是一個廉價且跨資料集穩定的特徵擴充**；
> **(ii) 有號 Laplacian 正則化項在單通道配置下未觀察到顯著增益**，
> 而雙通道配置（正負邊各自歸一化、λ_neg 獨立）是唯一觀察到小幅一致增益的配置
> ⟨PENDING：待 5.3 的二維掃描確認⟩；
> **(iii) 過程中辨識出一個此前未被記載的曲率失效模式**，
> 它與資料集的基準率、focal 的 γ、Hessian 地板與 `min_child_weight` 之間
> 存在一個聯合可行性條件。

第 (iii) 項現在**是一個獨立的貢獻**，不是一段自白。

## 1.3 一個外部的旁證

前期研究在 DGraph-Fin OOT 上的三組數字（不同管線、不同切分，
因此只看模式不看絕對值）：

```
M0 純 LightGBM baseline           AP = 0.0446
M2 單通道 + 稀疏 label 邊          AP = 0.0448   (+0.4%)
M3 雙通道 + 特徵餘弦負邊 + 掃描    AP = 0.0474   (+6.3%)
```

**單通道幾乎沒有增益，雙通道有小幅但一致的增益。**
這與我們的 λ 掃描（單通道五場景零個顯著為正）互相印證，
而且指出了增益若存在，位置在哪裡。

論文中可以這樣用：不引用他們的絕對數字（管線不同、且他們做了鄰域特徵擴增），
但把「單通道無增益、雙通道有小幅增益」寫成一個**獨立複現的模式**。

---

# 第二部分：方法段的增補

## 2.1 §III-E 增補：基礎損失是一個選擇

在原本的 §III-E（複合目標與 Newton 介面）之後插入：

> **The base loss is a modeling choice with a feasibility condition.**
> Newton boosting requires a positive second-order term. For an α-balanced
> focal loss this is not automatic: the loss is non-convex in the margin and
> `h(y{=}1, p) < 0` whenever `p` is small. At the DGraph-Fin base rate
> `p̄ = 0.0113` we measure `h(y{=}1) = −3.09×10⁻²` and
> `h(y{=}0) = +3.23×10⁻⁶`; both fall below the conventional floor
> `ε_h = 10⁻⁵`, so the floored denominator degenerates to
> `ΣH = n_train · ε_h`, a quantity carrying no information about the data.
>
> An α-balanced cross-entropy with `pos_weight = (1−p̄)/p̄` has
> `h = w_i\,p_i(1-p_i) > 0` structurally, giving `ΣH = 1.68×10⁴` at the same
> point — a factor of 2.2×10³. We therefore treat the base loss as an injectable
> component and report both; when focal is used, the second-order term must be
> replaced by a positive proxy (we use `max(h, w_i p_i(1-p_i))`, which reduces
> to the true Newton step wherever `h > 0`).

**中文說明**：`pos_weight = (1−p̄)/p̄` 這個選擇是有原則的 ——
它使正負兩類的總梯度質量相等，而且**由訓練先驗自動推導**，
不是又一個魔術數字。`87.2`（oot）與 `78.0`（random）都是它算出來的。

## 2.2 §III-C 增補：雙通道

在單通道運算子之後、descriptors 之前插入一個小節：

> **Dual-channel normalization.** Under a single channel, positive and negative
> edges share the absolute degree `d̄ = Σ|W|`, so every repulsive edge is
> attenuated by the popularity of the node it touches: holding the far endpoint
> fixed, a node with thirty attractive edges attenuates its single repulsive
> edge by `√31 ≈ 5.6` relative to a node with none. The attenuation is
> node-dependent, so no global coefficient can compensate for it.
>
> The dual-channel variant splits the signed graph into two subgraphs, each
> normalized by its own degree:
> $$\tilde{\mathbf L}_\pm = \mathbf I - (\mathbf D^\pm)^{-1/2}\mathbf W^\pm(\mathbf D^\pm)^{-1/2},
> \qquad R(\mathbf f)=\tfrac{\lambda_+}{2}\mathbf f^\top\tilde{\mathbf L}_+\mathbf f
> -\tfrac{\lambda_-}{2}\mathbf f^\top\tilde{\mathbf L}_-\mathbf f .$$
> Subtracting the negative channel's Dirichlet energy makes that term
> translation-invariant — an edge asks for separation without prescribing where
> the separation is centered — and therefore, unlike the single-channel
> construction whose row-sum identity places `1 ∉ ker(L̄)`, the dual-channel
> penalty requires no explicit prior center.
>
> The same choice makes the penalty non-convex and unbounded below for any
> `λ_- > 0`. Finiteness in training is maintained by the constant curvature that
> forms an implicit trust region, by coefficient warm-starting, by the lagged
> cache, and by early stopping. The curvature handed to the booster must be the
> positive surrogate `λ_+ + λ_-`: the true diagonal curvature is the constant
> `λ_+ − λ_-`, which is negative whenever `λ_- > λ_+` and cannot be consumed by
> a Newton-stepping learner.

**中文說明**：這一段把「為什麼要雙通道」（稀釋是節點相依的）、
「它換來什麼」（平移不變，不需要 μ）、「它付出什麼」（非凸、下方無界）
三件事一次講完。最後那句關於正代理的話是必須的 ——
不寫，實作與式子就對不起來。

## 2.3 §III-B 增補：符號的來源

> **Where signs come from.** We treat the sign source as an ablation axis rather
> than a fixed component. Three sources are compared: *label*, which sets an
> edge to `−1` when its endpoints carry different training labels and `+1` when
> they agree; *cosine-percentile*, `w = tanh(κ(cos − τ_p))` with `τ_p` the
> `p`-th percentile of the training-snapshot cosine distribution; and *hybrid*,
> which uses the cosine score and overrides it where labels are available.
>
> The label source is subject to the same gate as the label-propagation
> descriptor: an edge is eligible only if **both** endpoints lie in the training
> mask. Note that this is strictly stronger than a birth-time cutoff, since a
> node born before the training boundary may still be unsupervisable.
> Graphs built with label overrides may be used for the training-time
> regularizer but not for extracting inference-time descriptors; our layering
> makes this automatic, since `L̃` is built once from the training snapshot while
> `Φ` is extracted per phase.

**中文說明**：最後那段限制很重要。`hybrid` 的圖攜帶訓練標籤，
若拿去抽 `Φ` 就是把答案送進推論時的特徵。我們的分層剛好使它不會發生，
但這件事必須寫出來，否則審稿人會問。

---

# 第三部分：實驗段的增補

## 3.1 §IV-C 改寫：從「我們的 bug」到「一個一般性的失效模式」

原本的標題是 *A curvature failure mode in focal-loss Newton boosting*。
內容保留（恆等式、曲率帶、跨越、γ 的預測性驗證、1.32 倍的刀鋒），
但**在結尾加一段解方**，讓這一節從診斷變成貢獻：

> **The failure is a property of the loss, not of the method.** Replacing the
> focal objective with an α-balanced cross-entropy removes the condition
> entirely: `h = w_i p_i(1-p_i)` is positive by construction, and at the same
> initial point `ΣH = 1.68×10⁴` against `7.60`. We therefore adopt the weighted
> cross-entropy as the default base loss and retain focal as an ablation,
> subject to the positive-curvature proxy described in Section III-E.
>
> We report the condition because it is not visible in any standard metric: the
> run completes, the loss decreases, and only a validation ROC-AUC of exactly
> 0.5 — together with an alert count equal to the entire evaluation set —
> betrays it. Practitioners combining focal objectives with Newton-stepping
> boosters on heavily imbalanced data can check the condition before training
> from `n_train · ε_h ≥ 2·min_child_weight` alone.

**中文說明**：最後那句是這一節對讀者的實際價值 ——
一條**不用跑就能檢查**的條件。我們已經把它做成 `curvature_at_prior()`，
在訓練開始前就印出來。

## 3.2 §IV-D 的表（仍待重跑，但欄位已定）

修好曲率之後的 ablation 表，**欄位增加兩欄**：

| arm | base loss | channels | test AP | ΣH_sup | ΣH_topo |
|---|---|---|---|---|---|
| vanilla | wbce | — | ⟨PENDING⟩ | | |
| w/o Laplacian | wbce | — | ⟨PENDING⟩ | | |
| w/o signs | wbce | single | ⟨PENDING⟩ | | |
| w/o μ | wbce | single | ⟨PENDING⟩ | | |
| full (single) | wbce | single | ⟨PENDING⟩ | | |
| **full (dual)** | wbce | dual | ⟨PENDING⟩ | | |
| full (focal, floor) | focal | single | 退化 | −0.15 | 0 |

最後一列**建議保留**，作為失效模式在主表中的一個具體位置 ——
它讓讀者一眼看到那不是假設而是實際發生過的事。

**登記中的可證偽預測**（`docs/論文債_ver5.md` 第 27 節）：

> ⟨PREDICTION⟩ After the curvature correction, `w/o Laplacian` and
> `full (single)` will be indistinguishable within bootstrap CIs on DGraph-Fin
> OOT, and the entire gain over `vanilla` will be attributable to `Φ`.
> If the prediction holds, the single-channel Laplacian term contributes nothing
> on this dataset and the gain reported in preliminary work was an artifact of
> the collapsed denominator.

## 3.3 §IV-E 新增：雙通道與 λ_neg

> Figure 2 sweeps the ratio `λ_-/λ_+ ∈ {1, 2, 5, 10, 20}` at fixed `λ_+`.
> The single-channel construction is the special case in which the two channels
> share a degree; the dual-channel construction decouples them.

**中文說明**：這一節現在是**唯一還可能翻正主張 (ii) 的地方**。
判讀規則先寫死，避免事後找解釋：

- `dual` 的最佳值若與 `single` 的最佳值 CI 分離 → 雙通道是獨立貢獻，單獨成節
- 若不分離 → 誠實報告「兩種通道配置不可區分」，
  並把 §V-D 的 dual-channel 由主張降級為已檢驗的設計選項

**兩種結果都要寫。** 第二種也是結果 —— 它把一個看似顯然有道理的設計
（分開歸一化）證明為不必要，那本身有價值。

## 3.4 §IV-F 新增：符號來源

> Table IV compares the three sign sources at matched `λ`. The label source
> covers only edges whose endpoints both lie in the training mask
> (⟨PENDING⟩% of edges on DGraph-Fin OOT), and its default value for
> ineligible edges determines the global character of the graph: setting it to
> `+1` renders the negative-edge ratio negligible and the signed construction
> nearly inert.

**中文說明**：最後那句是從參考實作的 M2 讀出來的教訓 ——
他們的 `default_value = +1.0` 使負邊比例極低，那正是 M2 沒有增益的原因。
我們的預設改為 `0.0`。這個對照本身可以放進 Table IV 當一列。

---

# 第四部分：現在能寫、還不能寫

| 句子 | 狀態 |
|---|---|
| 「focal loss 在極不平衡 + Newton GBDT 下有一個靜默的曲率失效」 | ✅ 可寫，恆等式 + 預測性驗證 + 解方齊全 |
| 「加權交叉熵在結構上免疫於該失效」 | ✅ 可寫，`h > 0` 是恆等式 |
| 「七維描述子是廉價且穩定的特徵擴充」 | ✅ 可寫，四資料集 |
| 「單通道 Laplacian 正則化未觀察到顯著增益」 | ✅ 可寫，五場景 λ 掃描 |
| 「雙通道帶來小幅一致增益」 | ❌ 待 5.3 的二維掃描 |
| 「符號來源的選擇影響增益」 | ❌ 待 T1 接上 CLI 後的 ablation |
| 「拓撲先驗買的是分佈偏移下的穩健性」 | ⚠️ Elliptic OOT 的 CI 重疊，需多種子 |

---

# 第五部分：三件事的順序

1. **修正後的六場景 × 五 arm ablation**（`docs/雙通道整併規劃.md` 5.2）
   → 定 §IV-D 的表，並檢驗那個登記中的預測。
2. **雙通道 × λ_neg 二維掃描**（5.3）
   → 決定主張 (ii) 是翻正還是降級。
3. **≥5 種子**
   → 決定 §IV-E、§IV-F 的任何排序宣稱能不能寫。

第 1 項之前，先做 `docs/雙通道整併規劃.md` 第 7 節那個追問：
**參考實作的 AP 高出近一倍，是不是來自鄰域特徵擴增？**
若是，那反而支持我們「增益來自描述子而非正則化項」的觀察，
只是他們的描述子更豐富 —— 而那會直接影響 §IV-D 的解讀方式。
