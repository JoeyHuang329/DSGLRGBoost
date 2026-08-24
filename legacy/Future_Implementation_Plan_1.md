# Future Implementation Plan — Phase 3 到 Phase 8（重構版）

取代 `IMPLEMENTATION_PLAN.md` 的 Phase 3–8。前一版寫於裁決之前，
它的每一個驗收數字都建立在「切分點固定、特徵未標準化、`-1` 不視為缺失」
這三個前提上；三者全部被推翻，因此計畫需要重寫而不是修補。

**與前一版最大的結構差異**：前一版是「先重現初步實驗，再擴展」。
本版改為「**先建立新基準，再談增益**」—— 因為舊基準已經作廢，
若仍以 `AP 0.0275 → 0.0388` 為目標，會變成朝著一個不再存在的數字調參。

---

## Phase 3 — 建立新基準（**新增的階段**）

前一版沒有這個階段。它存在的理由是：三項裁決（缺失值、標準化、切分機制）
使初步實驗的所有數字失效，而 Phase 4 之後的每一個判斷都需要一個參照點。

### 3.1 四個資料集 × 兩種協定的完整 ingestion + graph layer

```bash
for ds in dgraphfin elliptic; do
  python -m data.run_ingestion --dataset $ds --split-protocol both
  for p in oot random; do
    python -m graph.run_graph_layer --dataset $ds --protocol $p --build-unsigned-control
  done
done
for ds in amazon yelpchi; do
  python -m data.run_ingestion --dataset $ds
  python -m graph.run_graph_layer --dataset $ds --protocol random --build-unsigned-control
done
```

**驗收**（全部來自 `graph_report.json`，不需要模型）：

| 檢查 | 判準 |
|---|---|
| 退化閘門 | 四個資料集的訓練快照負邊比例都通過 `min_negative_ratio` |
| 譜界 | `symmetrize_w` 下 `λ_max ≤ 2` 全部成立 |
| Theorem 1 | 相對誤差 `< 1e-6` 全部成立 |
| Eq.(14) | `symmetrize_w` 下成立；unsigned 對照列和歸零 |
| 取消質量 | `|{v : κ_v > 0.5}|` 顯著大於零 —— 否則該資料集不支撐 signed 主張 |

**這一步的產出就是論文的 Table I。** 它同時決定了哪些資料集有資格進入
Phase 5 的 signed/unsigned ablation：**通不過退化閘門的資料集沒有資格**，
因為在那裡兩個 arm 在數學上趨於相同，比較不構成證據。

### 3.2 若 Amazon / YelpChi 通不過退化閘門

依序嘗試，每一步都必須進報告：

1. 檢查 `report.signed_weights.fit.centered` —— 標準化是否真的生效
2. 改用 `profiling_metric: cohen_d`，放寬 `heterophilic_override.quantile_p`
3. 啟用 `signed_graph.cos_shift`，並在論文中說明位移的依據

**若三步都不行，正確的結論是「本方法要求特徵具備足夠的異質訊號，
這兩個資料集不滿足」**，而不是把 `cos_shift.quantile_p` 調到讓比例好看為止。
這一句話寫進論文比一個湊出來的數字有價值得多。

---

## Phase 4 — Learning Layer（原 Phase 3）

### 4.1 七維 descriptor（§IV-C）— `graph/descriptors.py`

```
φ₁ = (A⁺)ᵀ1 − (A⁻)ᵀ1      φ₂ = 列向形式
φ₃ = (A⁺)ᵀ1 + (A⁻)ᵀ1      φ₄ = 列向形式
φ₅ = Aᵀ1                   φ₆ = A1
φ₇ = Bᵀ(y ⊙ m_train) ⊘ Bᵀm_train,  B = 1[A ≠ 0]
```

**刻意的不對稱**：`Φ` 依 phase 各自從當時的快照抽取，`L̃` 只由 train 快照建立
且全程 read-only。前者是推論時輸入，必須追蹤部署當下的圖；後者是訓練時的
正則化先驗，永遠不在推論時被評估。

**新增的注意事項**（前一版沒有）：`random` 協定下三個 phase 共用完整圖，
因此 `Φ_train = Φ_val = Φ_test`。這不是 bug，是 transductive 的必然結果，
但它使 descriptor 在 random 協定下**不具備時間資訊**，
所有關於「拓撲隨時間演化」的敘述在該協定下都不成立。報告中需標記。

**驗收**：三個 split 上 descriptor 的均值都不得為零（那次靜默失敗的指紋）。
`φ₇` 的分母為零比例需單獨報告 —— 在 `symmetrize_w` 下這個比例會下降，
因為受害者樞紐重新進入了鄰域統計。

### 4.2 複合目標與 Newton 介面（§IV-D）— `model/objective.py`

與前一版相同，但補三點：

- **裁剪門檻需重新論證。** 前一版說「`θ_grad = 5.0` 是惰性的，因為
  `‖L̃x‖_∞ ≤ 2‖x‖_∞ ≲ 20`，乘上 `λ = 0.05` 後要到 100 才觸發」。
  這個論證依賴 Theorem 2，而 Theorem 2 只在 `symmetrize_w` 下成立。
  若有人切回 `row`，裁剪就不再是保險絲而是常規計算的一部分。
  **實作時必須從 `operator.npz` 讀 `spectral_bound` 並斷言它成立**，
  而不是假設它成立。
- **`μ` 從 `ingestion_report.json` 的 `prior.mu_from_train` 讀取**，
  不得自行重算，也不得沿用 `-4.299`。
- 中央差分驗證解析梯度；訓練索引與設計矩陣列序一致的斷言。

### 4.3 訓練動態（§IV-E）— `model/trainer.py`

與前一版相同：每輪執行順序、EMA 快取（含陣列身分斷言）、增量刷新、三段式課程。

**新增**：`λ_base = 0.05` 的校準論證依賴 `spec(L̃) ⊆ [0,2]`。
在通過 Phase 3 驗收的資料集上這個界成立，因此 `λ_base` 可以**跨資料集共用**
—— 這是一個可以寫進論文的結果（「不需要逐資料集調 λ」），
但前提是 Phase 3 的譜界檢查全部通過。若某個資料集不通過，
它的 `λ_base` 必須單獨校準並在論文中說明。

---

## Phase 5 — Ablation（原 Phase 4 前半）

四個單因子 arm，每一個都只動一層：

| Arm | 介入 | 一行嗎 |
|---|---|---|
| Vanilla | `λ_t ≡ 0` 且不加 `Φ` | ✓ |
| w/o Laplacian | `λ_t ≡ 0`，保留 `Φ` | ✓ |
| w/o signs | `W → \|W\|` | ✓（`build_unsigned_control` 已實作） |
| w/o μ | `μ = 0` | ✓ |
| Full | — | — |

`w/o signs` 仍是全篇最重要的單一結果，但**它的可解釋性現在取決於 Phase 3 的
退化閘門**：只有在負邊比例顯著的資料集上，這個 arm 才有資訊量。
在 Phase 3 通不過的資料集上，應明確報告「兩個 arm 統計上不可區分，
原因是該資料集的符號機制退化，而非方法無效」。

`w/o μ` 的 AP 與 ROC-AUC 分離是 Corollary 4 的可證偽預測。實作時同時輸出
「相同 precision 下的 recall」與「警示總數」，因為機制的證據在操作點而非排序指標。

**不再以舊數字為目標。** 前一版列了 `0.0275 / 0.0284 / 0.0232 / 0.0375 / 0.0388`。
那組數字產生於作廢的前提，改為只要求**方向性**：

- `w/o signs` < `Vanilla`（符號語義是前提而非增強）
- `Full` > `w/o Laplacian` > `Vanilla`
- `w/o μ` 的 ROC-AUC 可能高於 `Full`，但 AP 與 Recall@1% 較低

方向不成立比數字不同更值得警覺。

---

## Phase 6 — Baseline（原 Phase 4 後半，**擴大**）

前一版寫「六個 GNN baseline 必須跑在同一個 OOT 協定下」。現況需要修正兩點：

**(a) 兩種協定都要跑。** 既有文獻（CARE-GNN、PC-GNN 等）是在 random/transductive
協定下發表的，且多半在**抽樣的子圖**上。本研究跑整張圖，因此數字與原論文不可直接
比對 —— 這一點必須在論文中講明，否則會被讀成「重現失敗」。
兩種協定並存讓對照關係清楚：random 協定與文獻對齊，OOT 協定是本研究的主張。

**(b) baseline 直接讀 `data/processed/<dataset>/<protocol>/`。** 這是 ingestion 層
存在的全部理由。任何 baseline 若自帶 preprocessing，比較就失效。
實作時建議提供 `baselines/loader.py`，把 canonical artefacts 轉成 PyG / DGL 的
`Data` 物件，並斷言節點劃分與 `splits.npz` 逐位元相同。

六個 baseline：GCN、GraphSAGE、GAT、CARE-GNN、PC-GNN、TGAT。
TGAT 只在 OOT 協定下有意義（它需要 edge timestamp）。

---

## Phase 7 — 跨資料集的兩條主張（原 Phase 5 + 6，**合併重寫**）

前一版把 Elliptic（regime change）與 Amazon/YelpChi（static）分成兩個階段。
合併的理由是：兩者其實在回答**同一個問題的兩面** —— 方法在什麼條件下有效。

### 7.1 條件一：符號機制必須非退化

由 Phase 3 的退化閘門決定哪些資料集有資格。這本身就是一個結果：
**「本方法要求特徵置中後仍具備異質訊號」是一個可檢驗的適用範圍宣告**，
比「我們在四個資料集上都有效」更誠實，也更有用。

### 7.2 條件二：時間分佈是否發生 regime change

Elliptic 的市場關閉（第 43 步）提供了一個天然實驗。新的切分機制使
val/test 邊界落在第 42 步（實測，見 README 第 4 節），關閉後三個 time step
自然落入測試段。

**但論證的方向必須反過來寫**：不是「我們把切點設在事件前所以能觀察到 regime
change」，而是「切點由與事件無關的機制導出，事後檢視發現它落在事件之前，
因此測試段涵蓋了 regime change」。前者是 p-hacking，後者不是。
證據是 `report.split.cut_point_derivation`（機制不含事件資訊）
加上 `report.split.label_drift`（事後觀察到的漂移）。

### 7.3 dual-channel 變體

初步實驗的 dual-channel 結果是在 companion configuration（LightGBM backbone、
128 engineered features、五個種子）下做的，**經過特徵工程，因此與主線實驗不可比**。
本階段只參考其**模型設計**：

- 正規化軸：共享絕對度數 `D̄` vs 各通道自有度數 `D^±`
- 排斥形式軸：有界的 `‖h_u + h_v‖²` vs 減法式 `−(f_u − f_v)²`

需要注意的性質：減法式使懲罰項平移不變（因此不需要顯式先驗中心），
但同時使其非凸且下方無界；訓練的有限性靠常數曲率形成的隱式信賴域、
係數暖啟動、延遲快取與早停共同維持。給 booster 的曲率必須用正的代理
`λ_pos + λ_neg`，因為真實對角曲率 `λ_pos − λ_neg` 在 `λ_neg > λ_pos` 時為負。

**不沿用初步實驗的任何數字**（`0.105 / 0.094 / 0.206` 等），全部重測。

### 7.4 Multi-relation（Amazon / YelpChi，可能也含 DGraph-Fin）

- R1 relation-specific：每個關係各建一個運算子
- R2 union graph：合併去重（已實作，`multiplicity` 記錄重數）
- R3 relation-weighted：以係數加權合併

DGraph-Fin 有 11 種 edge_type 但語義未知（見 `docs/實作債.md` B3）。
若語義可得，R1/R3 在 DGraph-Fin 上也成立。

---

## Phase 8 — 參數敏感度（**新增的階段**）

前一版沒有。它存在的理由是 `configs` 已經把所有影響負邊比例的參數
標記為 `[SIGN]` 並集中匯出，掃描的成本因此極低，而收益很高：
**它把「負邊比例是怎麼來的」從一個需要辯護的問題變成一張圖**。

建議的掃描（每個資料集 × 兩種協定）：

| 軸 | 範圍 | 想回答的問題 |
|---|---|---|
| `features.normalize` | `none` / `standard` / `robust` | 置中的效果有多大 |
| `temperature_tau` | 0.5 / 1.0 / 2.0 | 符號的銳利度是否影響增益 |
| `heterophilic_override.quantile_p` | 0.005 / 0.01 / 0.05 | 專家覆寫的強度 |
| `heterophilic_override.enabled` | on / off | 覆寫是否必要 |
| `homophilic_override.enabled` | on / off | 同左（僅 DGraph-Fin） |
| `laplacian.degree_mode` | 三種 | 見 README 第 6 節的性質矩陣 |

輸出：`負邊比例 → 測試 AP` 的散布圖。若增益與負邊比例單調相關，
那是支持核心主張的**直接證據**，比單一組數字強得多。
`sign_sensitive_parameters()` 的輸出已在每份報告中，掃描腳本只需收集它們。

---

## Phase 9 — 論文素材自動化（原 Phase 8）

- `scripts/make_dataset_table.py`：由 `ingestion_report.json` + `graph_report.json`
  生成 Table I，含 N / E / F / 詐騙率 / 切點 / 負邊比例 / `E_tot` / 譜界
- `scripts/make_ablation_table.py`：Table II
- `scripts/make_baseline_table.py`：Table III，兩種協定各一欄
- `scripts/make_debt_appendix.py`：由 `RESOLVED_DECISIONS` 與 `docs/實作債.md`
  生成附錄，說明每一個資料語義決策及其依據

每個表格附生成時的 framework version 與 raw file checksum。

---

## 執行順序

| Phase | 內容 | 前置 | 主要風險 |
|---|---|---|---|
| 3 | 建立新基準 | Phase 1–2（已完成） | Amazon/YelpChi 通不過退化閘門 |
| 4 | Descriptors + 目標 + 訓練 | 3 | descriptor 全零；裁剪門檻的論證依賴譜界 |
| 5 | Ablation | 4 | 在退化的資料集上做 signed/unsigned 比較 |
| 6 | Baseline（兩種協定） | 4 | baseline 自帶 preprocessing |
| 7 | 跨資料集主張 | 5, 6 | regime-change 的論證方向寫反成 p-hacking |
| 8 | 參數敏感度 | 5 | — |
| 9 | 表格自動化 | 7, 8 | — |

Phase 5 與 6 可並行；Phase 8 可在 5 完成後隨時開始。

---

## 貫穿全程的三條紀律

**每一層只能透過唯讀資產與相鄰層通訊。** `λ_t ≡ 0` 讓系統精確退化為
「加了增強特徵與 Focal Loss 的梯度提升」，`W → |W|` 讓它退化為無號情形，
兩者都不擾動其他任何東西。若某次修改讓這兩個開關不再是單行改動，
那是分層被破壞的訊號。

**時間性錯誤不會拋例外，只會讓指標變好看。** 每一條時間性質都要有一個
執行期斷言。前兩層已建立這個習慣（filtration 用集合差集、containment 逐 phase
統計、birth time 雙實作交叉驗證、譜界違反即中斷），後續應延續。

**任何需要統計量的操作都只能看訓練資訊。** `m_train` 是唯一合法來源，
且同一個遮罩套用於三個 snapshot。這一條在 Phase 4 的 `φ₇` 上會再被考驗一次。
