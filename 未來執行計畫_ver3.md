# 未來執行計畫 ver3

取代 `Future_Implementation_Plan.md` 的前瞻部分。該檔案自本版起只保留
**裁決紀錄**；所有前瞻規劃集中於此。

## 現況

| Phase | 內容 | 狀態 |
|---|---|---|
| 1 | Signed edge weights | ✅ 已完成，四資料集實測 |
| 2 | Signed Laplacian | ✅ 已完成，四資料集實測 |
| 3 | 七維描述子 | ✅ 程式完成，**真實資料未跑** |
| 4 | 複合目標 + 訓練 + 評估 | ✅ 程式完成，**真實資料未跑** |
| 5 | Baseline | ⬜ 契約已定義，未實作 |
| 6 | 跨資料集的兩條主張 | ⬜ |
| 7 | 參數敏感度 | ⬜ |
| 8 | dual-channel 變體 | ⬜ |
| 9 | 論文素材自動化 | ⬜ |

Phase 5 之前必須先結清 `docs/實作債.md` 的 F 節（三項，全是「真實資料上沒跑過」）。

---

## Phase 5 — Baseline（重構自原 Phase 4 後半）

原計畫寫「六個 GNN baseline 必須跑在同一個 OOT 協定下」。三處需要修正。

### 5.1 兩種協定都要跑，而且理由不同

| 協定 | 為什麼要跑 | 論文中的位置 |
|---|---|---|
| `random` | 既有文獻（CARE-GNN、PC-GNN 等）在此協定下發表，不跑就無法對照 | 主表的一組欄位，標記 transductive |
| `oot` | 本研究的核心主張是時間上的泛化 | 主表的另一組欄位 |

**必須在論文中講明**：本研究跑整張圖，而多數原論文是在抽樣的子圖上發表的，
因此數字與原論文不可直接比對。不講明會被讀成「重現失敗」。

### 5.2 實作路徑

新增 `model/run_baseline.py` 與 `model/baselines/{gcn,sage,gat,caregnn,pcgnn,tgat}.py`。
契約已定義於 `model/baselines/__init__.py`：

```python
fit(X_aug, labels, idx, graph) -> None
predict_margin(X_aug) -> ndarray(N,)      # logit 尺度
```

三條不可妥協的規則（已寫在該檔的 docstring 裡）：

1. **baseline 直接讀 `data/processed/<ds>/<protocol>/`。** 任何自帶
   preprocessing 的 baseline 都使比較失效 —— 這正是 ingestion 層存在的全部理由。
   建議提供 `model/baselines/loader.py`，把 canonical artefacts 轉成 PyG / DGL 的
   `Data` 物件，並**斷言節點劃分與 `splits.npz` 逐位元相同**。
2. **指標一律用 `model/metrics.py`。** Recall@k% 有兩種讀法且會給出不同數字。
3. **門檻在驗證集上選、套用到測試集。**

### 5.3 TGAT 的特殊性

TGAT 需要 edge timestamp，因此只在 `oot` 協定下有意義。
在 `random` 協定下三個 phase 共用完整圖，TGAT 的時間注意力會看到未來的邊 ——
那不是 TGAT 的問題，是協定的問題。`model/baselines/__init__.py` 的
`TEMPORAL_ONLY_BASELINES` 已記錄這一點。

### 5.4 驗收

不要求本方法勝過所有 baseline。方法文件自己的表述是
「重點不是我們在 AP 上獲勝，而是要多少代價才能與領先者不可區分」——
DSGLRGBoost 不做任何鄰域特徵聚合，圖只影響目標函數，且全程 CPU。
若結果落在領先群的 bootstrap 變異之內，那就是要報告的結果。

**必須同時報告成本**：所有 GNN baseline 需要 GPU；本方法的拓撲先驗
只花一次稀疏矩陣向量積 / 每輪。這是本篇的工程主張。

---

## Phase 6 — 跨資料集的兩條主張（重構自原 Phase 5 + 6）

原計畫把 Elliptic（regime change）與 Amazon/YelpChi（static）分成兩階段。
合併，因為兩者回答的是同一個問題的兩面：**方法在什麼條件下有效**。

### 6.1 條件一：符號機制必須非退化

已由 Phase 1–2 的基準結清：四個資料集全部通過。這本身就是一個結果 ——
**「本方法要求特徵置中後仍具備異質訊號」是一個可檢驗的適用範圍宣告**，
比「我們在四個資料集上都有效」更誠實也更有用。

要補的一張圖：負邊比例（27.95% / 17.50% / 44.67% / 44.19%）
對測試增益的散布圖。若增益與負邊比例單調相關，那是支持核心主張的直接證據。

### 6.2 條件二：時間分佈是否發生 regime change

Elliptic 的市場關閉（第 43 步）提供天然實驗。新的切分機制使
`T_val = 43`，關閉後的第 44–49 步落入測試段。

**論證方向必須反過來寫**：不是「我們把切點設在事件前所以能觀察到 regime
change」，而是「切點由與事件無關的機制導出，事後檢視發現它落在事件之前，
因此測試段涵蓋了 regime change」。前者是 p-hacking，後者不是。
證據是 `report.split.cut_point_derivation`（機制不含事件資訊）
加上 `report.split.label_drift`（事後觀察到的漂移：訓練段 11.82%、
驗證段 8.75%、測試段 2.73%）。

**同時必須誠實報告**：Elliptic 的測試段只有 5,317 個節點、145 個詐騙節點，
AP 的 bootstrap 變異會很大。這是維持 `[0.70, 0.15, 0.15]`（裁決 1 選項 A）
的已知代價。

### 6.3 Multi-relation

- **Amazon / YelpChi**：R1 (per-relation) / R2 (union) / R3 (relation-weighted)。
  ingestion 已完整保留 `relation_id`，per-relation CSR 也已輸出（N ≤ 100 萬）。
- **DGraph-Fin**：取決於裁決 5 的結果（見 `docs/執行指示_ver3.md`）。
  `per_relation_max_nodes = 1e6` 使 per-relation CSR 未輸出，
  需要時從 `canonical_edges.npz` 的 `edge_type` 重建。

---

## Phase 7 — 參數敏感度

`configs` 已把所有影響負邊比例的參數標記 `[SIGN]` 並由
`sign_sensitive_parameters()` 集中匯出，掃描成本因此極低。
`model/run_train.py` 也已提供 `--base-lambda` / `--cold-rounds` /
`--ramp-rounds` / `--nnz-gate` 四個覆寫作為掃描入口。

| 軸 | 範圍 | 想回答的問題 |
|---|---|---|
| `features.normalize` | none / standard / robust | 置中的效果有多大（已知 none 會使三個資料集退化） |
| `signed_graph.temperature_tau` | 0.5 / 1.0 / 2.0 | 符號的銳利度是否影響增益 |
| `heterophilic_override.quantile_p` | 0.005 / 0.01 / 0.05 | 專家覆寫的強度（同時回答裁決 6） |
| `heterophilic_override.enabled` | on / off | 覆寫是否必要（三個資料集上已知 ρ_exp = 0，理應無差異） |
| `laplacian.degree_mode` | row / symmetric_degree / symmetrize_w | 見 README 第 6 節的性質矩陣 |
| `regularization_schedule.base_lambda` | 0.01 / 0.05 / 0.1 | 已知 λ ≡ 0.1 自第一輪全力施加會早停 |
| `regularization_schedule.cold_rounds` | 0 / 15 / 30 | 課程是否必要 |

**最有價值的一張圖**：負邊比例 → 測試 AP。
`degree_mode` 那一軸則直接回應方法文件 §IV-B.5 自己提出的疑慮。

---

## Phase 8 — dual-channel 變體（重構自原 Phase 5.3）

初步實驗的 dual-channel 結果是在 companion configuration
（LightGBM backbone、128 engineered features、五個種子）下做的，
**經過特徵工程，與主線實驗不可比**。本階段只參考其模型設計，數字全部重測。

2 × 2 因子：

- **正規化軸**：共享絕對度數 `D̄` vs 各通道自有度數 `D^±`
- **排斥形式軸**：有界的 `‖h_u + h_v‖²` vs 減法式 `−(f_u − f_v)²`

實作要點（方法文件 §V-D）：減法式使懲罰項平移不變（因此不需要顯式先驗中心），
但同時使其非凸且下方無界；訓練的有限性靠常數曲率形成的隱式信賴域、
係數暖啟動、延遲快取與早停共同維持。
**給 booster 的曲率必須用正的代理 `λ_pos + λ_neg`**，
因為真實對角曲率 `λ_pos − λ_neg` 在 `λ_neg > λ_pos` 時為負，
Newton 步進學習器無法接受。

`model/backends.py` 的 `BACKEND_REGISTRY` 已預留 `lightgbm` 的位置。

---

## Phase 9 — 論文素材自動化

- `scripts/make_dataset_table.py` → Table I
  （N / E / F / 詐騙率 / 切點 / 負邊比例 / `E_tot` / 譜界 / κ>0.5 節點數）
- `scripts/make_ablation_table.py` → Table II（五個 arm × 四資料集 × 兩協定）
- `scripts/make_baseline_table.py` → Table III（兩種協定各一組欄位）
- `scripts/make_debt_appendix.py` → 由 `RESOLVED_DECISIONS`、
  `GRAPH_RESOLVED_DECISIONS` 與 `docs/實作債.md` 生成附錄

每個表格附生成時的 framework version 與 raw file checksum，
使審稿人可驗證數字對應的是哪一份原始資料。

**新增的一項**：`scripts/make_paper_debt_checklist.py` ——
把 `docs/論文債.md` 的 16 節轉成一張「論文中是否已補寫」的勾選表。
目前有 16 節待補，漏掉任何一節都會使實作與方法文件對不起來。

---

## 執行順序

| 步驟 | 內容 | 阻擋於 | 主要風險 |
|---|---|---|---|
| 0 | 重跑 graph layer（產生對照運算子） | — | — |
| 1 | Phase 3 真實資料 | 0 | 描述子退化（程式會擋） |
| 2 | Phase 4 單 arm 資源確認 | 1 | 記憶體；`incremental_refresh` 退回 |
| 3 | Phase 4 五 arm ablation | 2 | 方向不成立 |
| 4 | 裁決 5、6 | 1 | — |
| 5 | Phase 5 baseline | 3 | baseline 自帶 preprocessing |
| 6 | Phase 6 跨資料集 | 3, 5 | regime-change 論證方向寫反 |
| 7 | Phase 7 敏感度 | 3 | — |
| 8 | Phase 8 dual-channel | 3 | 沿用初步實驗的數字 |
| 9 | Phase 9 表格 | 6, 7 | — |

步驟 5 與 7 可並行；步驟 8 可在步驟 3 之後隨時開始。

---

## 三條貫穿全程的紀律

**每一層只能透過唯讀資產與相鄰層通訊。** 這是 ablatability 的來源：
`λ_t ≡ 0` 讓系統**精確**退化為「加了增強特徵與 Focal Loss 的梯度提升」，
`W → |W|` 讓它退化為無號情形，兩者都不擾動其他任何東西。
若某次修改讓這兩個開關不再是單行改動，那是分層被破壞的訊號，
應該回頭修分層而不是繼續往前。

**時間性錯誤不會拋例外，只會讓指標變好看。** 目前的執行期閘門：
filtration 用集合差集驗證、containment 逐 phase 統計、
birth time 雙實作交叉驗證、`oot ⇒ pit` 的耦合斷言、譜界違反即中斷、
描述子退化即中斷、phase 不變性與快照策略互相驗證。後續層應延續這個習慣。

**任何需要統計量的操作都只能看訓練資訊。** feature normalization、
判別維度剖析、class prior、φ₇、門檻選擇 —— 五者皆然。
`m_train` 是唯一合法來源，且同一個遮罩套用於三個 snapshot。
