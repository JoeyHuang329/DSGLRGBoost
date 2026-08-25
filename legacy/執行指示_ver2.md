# 執行指示 ver3

接續 `docs/執行指示.md`（ver1，該版的裁決已全部完成）。

本版對應的狀態：**Phase 1–4 的程式碼全部完成，14 項自我測試通過，
但 Phase 3 與 Phase 4 在真實資料上一次都還沒跑過。**

三個部分：**本批次做了什麼**、**您要跑什麼**、**要裁決什麼**。

---

## 第一部分：本批次做了什麼

### 1.1 新增的檔案

```
graph/descriptors.py        七維描述子 + 三道檢查 + 關係型別稽核
graph/run_descriptors.py    Phase 3 的 CLI
model/metrics.py            六個指標；Recall@k% 的定義寫死在此
model/objective.py          複合目標；focal 導數已對中央差分驗證到 3e-8
model/backends.py           XGBoost / Stump 後端；預留 LightGBM 與 GNN 接口
model/trainer.py            EMA 快取、課程排程、增量刷新
model/run_train.py          Phase 4 的 CLI，五個 arm
model/selftest_model.py     14 項測試
model/baselines/__init__.py Phase 5 的接入契約（尚未實作任何 baseline）
```

### 1.2 順帶修掉的三件事

**置中警告全面誤報。** 四個資料集都已 `normalize=standard`，卻全部印出
「未置中」。根因是 float32 在數十萬列上的均值累加誤差可達 1e-2，
而判準是絕對值 `< 1e-3`。已改為 float64 累加 + 相對判準（`|mean|/std < 0.05`）。
**您上一批報告中的那五行警告可以忽略。**

**`operator_unsigned.npz` 沒有落地。** graph layer 建了對照運算子卻只印診斷、
不存檔，導致 Phase 4 的 `w/o signs` 會被迫在模型層重建 —— 那就不再是
「一行介入」。已在 `--build-unsigned-control` 時一併寫出。
**這表示 graph layer 需要重跑一次**（見下方步驟 1）。

**graph layer 的註記表過期。** 六個 `<<REVIEW:GRAPH_*>>` 都已裁決，
卻仍每次執行都印出來。已改為 `GRAPH_RESOLVED_DECISIONS`，隨報告輸出。

### 1.3 從您的基準報告讀出來的三件事

**四個資料集全部脫離退化區。** 負邊比例 27.95% / 17.50% / 44.67% / 44.19%，
譜界全部成立（1.18 ~ 1.99）。標準化的裁決是對的，`cos_shift` 不需要啟用。

**專家覆寫率 ρ_exp 在三個資料集上恰為零。** 只有 DGraph-Fin 有
`critical_features` 的依據。**這是好消息**：新基準的符號幾乎完全由餘弦決定，
不依賴任何人工規則，「符號是從特徵證據推論出來的」這個宣稱因此更乾淨。
論文中應把它當成結果報告，而不是當成規則沒生效的瑕疵。

**`profiling_metric` 的問題可以結案了。** mean_diff 與 cohen_d 在 DGraph-Fin 上
選出的 K 第三維不同（16 vs 2），在 Elliptic 上是同一組不同排序，
但 `E_tot` 只差 0.03%、負邊比例完全相同。報告 mean_diff、附 cohen_d 作穩健性檢查即可。

---

## 第二部分：您要跑什麼

### 步驟 1：重跑 graph layer（只為了產生對照運算子）

```bash
for ds in dgraphfin elliptic; do
  for p in oot random; do
    python -m graph.run_graph_layer --dataset $ds --protocol $p --build-unsigned-control
  done
done
for ds in amazon yelpchi; do
  python -m graph.run_graph_layer --dataset $ds --protocol random --build-unsigned-control
done
```

確認 `data/graph/<ds>/<protocol>/operator_unsigned.npz` 存在，
且置中警告不再出現。ingestion **不需要**重跑。

### 步驟 2：Phase 3 — 描述子

```bash
for ds in dgraphfin elliptic; do
  for p in oot random; do
    python -m graph.run_descriptors --dataset $ds --protocol $p
  done
done
for ds in amazon yelpchi; do
  python -m graph.run_descriptors --dataset $ds --protocol random
done
```

**要看的三件事**：

1. `(a) 描述子非退化：PASS` —— 若 FAIL 程式會直接中斷。
2. `(b) phase 不變性` —— oot 應為 `False`，random 應為 `True`。
   若 oot 出現 `True`，代表時間截斷沒有生效，程式會拋錯。
3. **關係型別稽核**（只有 DGraph-Fin 有）：印出各 `edge_type` 值的負邊比例
   range。這是裁決 3 的證據，請把這一行貼給我。

### 步驟 3：Phase 4 — 先跑一個 arm 確認資源

```bash
python -m model.run_train --dataset dgraphfin --protocol oot \
    --arm full --verify-derivatives
```

**要看的四件事**：

| 檢查 | 期望 | 不符時 |
|---|---|---|
| 峰值 RSS | < 1 GB（方法文件的宣稱） | 記錄實際值，改寫論文的宣稱 |
| `incremental_refresh` | `true` | 若為 `false`，xgboost 的 `iteration_range` 語義與預期不同，訓練會慢 200 倍 |
| `best_round` | 落在 60 與 400 之間且有餘裕 | 太早 → 力場來不及作用；太晚 → 被輪數上限截斷 |
| `clip_events` | 0 | 非 0 代表浮點誤差已威脅半正定性，要追查而非放寬界限 |

### 步驟 4：五個 arm 的完整 ablation

```bash
for ds in dgraphfin elliptic; do
  for p in oot random; do
    python -m model.run_train --dataset $ds --protocol $p --arm all
  done
done
for ds in amazon yelpchi; do
  python -m model.run_train --dataset $ds --protocol random --arm all
done
```

**驗收只看方向，不看數字**：

- `w/o signs` < `vanilla`
- `full` > `w/o Laplacian` > `vanilla`
- `w/o μ` 的 ROC-AUC 可能高於 `full`，但 AP 與 Recall@1% 較低

程式會自己印出這三行的 ✓ / ✗。**方向不成立比數字不同更值得警覺。**

初步實驗的 `0.0275 / 0.0284 / 0.0232 / 0.0375 / 0.0388` 產生於三個已被推翻的
前提，不再是目標。朝著一個不存在的數字調參是這個階段最容易犯的錯。

### 步驟 5：若方向不成立

依序檢查，**不要先動超參數**：

1. `report.arms.<arm>.trainer.objective.max_abs_topological_gradient`
   —— 三個帶拓撲的 arm 應該 > 0，`vanilla` 與 `wo_laplacian` 應該 = 0。
   若全部是 0，力場根本沒開（多半是 `g_nnz = 0`，即訓練快照邊數低於 θ_NNZ）。
2. `report.arms.full.trainer.schedule.first_round_with_lambda`
   —— 應該等於 `cold_rounds`。若是 `null`，同上。
3. `best_round` 是否小於 `cold_rounds`
   —— 若是，模型在力場開啟前就早停了，需要調長 `early_stopping_rounds`
   或縮短 `cold_rounds`。
4. 最後才考慮 `base_lambda`。

**注意一個容易誤判的現象**：AP 只看排序。若基學習器太弱或輪數太少，
不同 arm 的 AP 可能**逐位元相同**，即使拓撲梯度峰值差了十倍。
自我測試中就遇到過（full = 0.307 vs wo_mu = 3.084，AP 完全相同）。
因此判斷「λ 是否真的有作用」要看拓撲梯度峰值，不是看 AP。

---

## 第三部分：要裁決的四件事

### 裁決 5（阻擋 Phase 5）：`edge_type` 的處置

步驟 2 會印出各值的負邊比例 range。兩種結果、兩種做法：

| 結果 | 做法 |
|---|---|
| range 小（< 0.05） | 論文中一句話：「該屬性的 11 個取值在異質性行為上無顯著差異，因此以單一關係處理」。結案 |
| range 顯著（> 0.1） | 這是「該屬性攜帶語義」的證據，即使語義未公開。展開 R1 / R3 configuration，並把這個觀察寫成一個獨立段落 |

**無論哪一種，論文的表述都必須修正**：`edge_type` 是資料集作者取的欄位名，
資料本身只提供 11 個相異整數。應表述為「邊帶有一個取值於 11 個相異整數的
未公開屬性」，而非逕自稱為關係型別。

### 裁決 6：Elliptic 的 ρ_exp = 0 是資料的性質還是門檻的產物

異質覆寫在 Elliptic 的 174,856 條邊上一次都沒觸發。診斷方式：

```bash
python -m graph.run_graph_layer --dataset elliptic --protocol oot \
    --hetero-quantile-p 0.05
```

若觸發數從 0 跳到合理量級 → 門檻太嚴，需要為 Elliptic 單獨設定；
若仍是 0 → 該資料集沒有極值型偽裝，這本身是一個可報告的結果。

### 裁決 7：`wo_signs` 的對照運算子要不要預設產生

目前需要顯式加 `--build-unsigned-control`，忘記加會在 Phase 4 拿到
`FileNotFoundError`。改為預設的成本是一次額外的運算子建構
（DGraph-Fin 上約數秒與一份 5.78M nnz 的 CSR）。

我的傾向是**維持顯式**，因為「對照組要不要建」本來就該是一個明確的決定；
但若您覺得踩坑的成本更高，改預設也完全合理。

### 裁決 8（可延後至 Phase 5）：baseline 的協定覆蓋

`model/baselines/` 已定義契約但尚未實作任何 baseline。需要決定：
六個 baseline（GCN、GraphSAGE、GAT、CARE-GNN、PC-GNN、TGAT）
是否都要跑兩種協定？TGAT 只在 oot 下有意義（它需要 edge timestamp），
其餘五個兩種都能跑，但工作量翻倍。

---

## 附：三條貫穿全程的紀律（未變）

**每一層只能透過唯讀資產與相鄰層通訊。** 本批次的 `w/o signs` 就是這條紀律的
考驗：它必須是一行介入。這也是為什麼對照運算子要落地而不是在模型層重建。

**時間性錯誤不會拋例外，只會讓指標變好看。** Phase 3 的 phase 不變性檢查
是這條紀律的新成員：它在 oot 協定下若發現三個 phase 的 Φ 相同，會直接拋錯。

**任何需要統計量的操作都只能看訓練資訊。** Phase 3 的 φ₇ 與 Phase 4 的門檻選擇
都是這條紀律的考驗點：前者只吃 `splits.npz` 的 `m_train`，
後者在驗證集上選定後套用到測試集。
