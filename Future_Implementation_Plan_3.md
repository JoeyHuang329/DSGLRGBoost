# Future Implementation Plan（裁決紀錄）

**本檔案自 ver3 起只保留裁決紀錄。所有前瞻規劃移至 `未來執行計畫_ver3.md`。**

理由是這份文件被改寫過三次，每次都是因為前提被推翻；把「已經決定的事」
與「還沒做的事」放在同一份檔案裡，會讓讀者分不清哪些是承諾、哪些是選項。

---

## 一、已完成的階段

| Phase | 內容 | 狀態 | 產出 |
|---|---|---|---|
| 0 | 資料語義裁決（13 項） | ✅ | `data/canonical/constants.py :: RESOLVED_DECISIONS` |
| 1 | Signed edge weights | ✅ 四資料集實測 | `data/graph/<ds>/<protocol>/signed/` |
| 2 | Signed Laplacian | ✅ 四資料集實測 | `.../operator.npz` |
| 3 | 七維描述子 | ✅ 程式完成 | `.../descriptors/` |
| 4 | 複合目標 + 訓練 + 評估 | ✅ 程式完成 | `data/model/<ds>/<protocol>/` |

Phase 3、4 的程式通過 14 項自我測試，但**真實資料上尚未執行**。

---

## 二、第一批裁決（13 項，ver1）

| 決策 | 結果 |
|---|---|
| DGraph-Fin 的 `-1` | 缺失值哨兵。轉 NaN → 標準化 → 填 0（＝訓練集平均） |
| DGraph-Fin 切分來源 | 原論文的 random 70/15/15 與 OOT 並存，**兩份產物都保留** |
| 切分點（兩個 temporal 資料集） | 不再硬編碼，由 `preprocessing/cutpoints.py` 依資料導出 |
| Elliptic `τ(e)` | `max(t_u, t_v)`，以滿足 OOT 為原則 |
| Elliptic birth time | 統一走 Eq.(2)；節點自帶 Time step 僅作交叉比對 |
| Elliptic 切分比例 | 維持 `[0.70, 0.15, 0.15]`（選項 A），測試段小是已知代價 |
| Elliptic `wallets_*` 子圖 | 不納入，僅交易與時序資料 |
| `homo` 關係 | 保留，與文獻對齊 |
| 靜態切分比例 | 不固定，由 `configs/<dataset>.yaml` 維護 |
| Credit Card | 整份移至 `legacy/datasets/creditcard/` |
| 先驗率 | 一律用該協定切分的 training split 實測值，`μ` 算式不變 |
| 特徵標準化 | 啟用 |
| `edge_type` 語義 | 未公開；命題本身需修正（見下） |

---

## 三、第二批裁決（graph layer，6 項，ver2）

見 `graph/constants.py :: GRAPH_RESOLVED_DECISIONS`。摘要：

| 決策 | 結果 | 依據 |
|---|---|---|
| `degree_mode` | `symmetrize_w` | 只有它讓 Theorem 1 / 2、Eq.(14)、unsigned 對照四項同時成立 |
| `critical_features` | 只在 DGraph-Fin 啟用 | 其餘資料集無依據，前一版誤植且無症狀 |
| `hetero_thresholds` | 一律 quantile | `(5.7, -0.8)` 是未標準化尺度上的常數 |
| `profiling_metric` | mean_diff 為主 | cohen_d 選出的 K 略異但下游影響 0.03% |
| 非負特徵備援 | 不需要 | 標準化已解決；`cos_shift` 保留但停用 |
| NaN 填補 | zero（＝訓練集平均） | 順序：`-1` → NaN → 標準化 → 填 0 |

---

## 四、`edge_type` 的命題修正（裁決 3）

官方對 DGraph 的說明只有一句：*"A node represents a Finvolution user,
and an edge from one user to another means that the user regards the other one
as the emergency contact."* 沒有任何關於 `edge_type` 語義的說明。

**兩點結論**：

1. **命題本身需要修正。** `edge_type` 是資料集作者取的欄位名，
   資料本身只提供 11 個相異整數值。論文中應表述為
   「邊帶有一個取值於 11 個相異整數的未公開屬性」，而非逕自稱為關係型別。
2. **不需要知道語義也能量測行為。** `graph/run_descriptors.py` 會逐值統計
   負邊比例、能量佔比與邊數佔比。range 小 → 視為單一關係無損失；
   range 顯著 → 那本身就是「該屬性攜帶語義」的證據，構成 R1 / R3 的動機。
   實際處置待該稽核跑完後決定（見 `docs/執行指示_ver3.md` 裁決 5）。

**順帶一個對論文有價值的觀察**：DGraph-Fin 比起典型的金融交易網路，
更接近「金融情境下的社交網路」—— 邊是緊急聯絡人登記，不是資金流動。
這解釋了為什麼 94.90% 的詐騙節點只連到良性使用者，
也解釋了為什麼異質性在此如此強烈。與 Elliptic（真正的資金流）的對比
應該被明確寫出來，因為兩者的異質性來源完全不同。

---

## 五、已作廢的目標數字

初步實驗的 `0.0275 / 0.0284 / 0.0232 / 0.0375 / 0.0388`（測試 AP）
與 `77.84% / 22.16%`、`E_tot = 1,009,691.75` 全部產生於三個已被推翻的前提：
切分點固定、特徵未標準化、`-1` 不視為缺失。

**它們不再是目標。** 朝著一個不存在的數字調參是最容易犯的錯。
新基準見 `docs/論文債.md` 第 9 節，驗收改為只看方向性。

---

## 五之二、第三批裁決（ver3，執行後）

| 決策 | 結果 |
|---|---|
| `edge_type` 的處置（裁決 5） | **視為單一關係**。實測各值的負邊比例 range 僅 0.0139（oot）／0.0067（random），遠低於 0.05 的門檻。論文中一句話帶過，並修正表述為「取值於 11 個相異整數的未公開屬性」 |
| Elliptic 的 `hetero_quantile_p`（裁決 6） | 主線維持 0.01；0.05 進 Phase 7 敏感度掃描。診斷顯示門檻偏嚴（ρ_exp 0→0.0084）但對符號分佈影響很小 |
| 對照運算子是否預設產生（裁決 7） | **維持顯式**。改以 README 的完整指令清單處理，並加指紋機制擋下不同步的情形 |
| baseline 名單（裁決 8） | 七個：GCN、GraphSAGE、GAT、CARE-GNN、PC-GNN、TGAT、**SLGNN**。兩種協定都跑（TGAT 僅 oot） |

**SLGNN 是名單中最重要的一個**：它與本方法共用有號 Laplacian 這個構件，
差別在於它把符號用在**訊息傳遞**上，本方法把符號用在**目標函數**上。
兩者的對照直接回答「符號語義的價值是否必須透過 message passing 才能取得」。

---

## 六、前瞻規劃

見 `未來執行計畫_ver3.md`（Phase 5–9）與 `docs/執行指示_ver3.md`（下一步要跑什麼）。
