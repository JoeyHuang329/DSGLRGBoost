# DSGLRGBoost-TANET

四層管線，**四層皆已實作**：

```
Raw → Adapter → Canonical Graph → Audit → Split → PIT Snapshot     ← data/
    → (X, E) → W ∈ [-1,+1]^{N×N} → L̃                              ← graph/
    → Descriptors Φ = [φ₁..φ₇]                                      ← graph/descriptors.py
    → X_aug = [X ‖ Φ] → 複合目標 → Newton 注入 → 評估                 ← model/
```

四層都已在四個資料集 × 兩種協定上跑過。Phase 1–2 定稿：所有數學恆等式、
譜界、能量分解四資料集全數通過。

**但 Phase 4 的數字目前不可解讀**，因此新增了 **Phase 4.5（參數設定與除錯）**
作為進入 baseline 比較之前的閘門。原因：DGraph-Fin OOT 上 `λ ≡ 0` 的兩個 arm
是退化模型（AUC 恰為 0.5000、警示數等於全部測試節點），
而 λ 掃描顯示 λ → 0 時系統不會平滑退化到 vanilla，反而崩潰到 AUC 0.38。
機制假說與逐步驗證協定見 `docs/執行指示_ver4.md`。

設計文件請依序讀：

| 文件 | 內容 |
|---|---|
| `docs/執行指示_ver4.md` | **從這裡開始**：Phase 4.5 要跑什麼、七個步驟 |
| `未來執行計畫_ver4.md` | Phase 4.5 到 Phase 9 的完整規劃 |
| `docs/執行指示_ver3.md` | 上一輪（裁決 5–8 已完成） |
| `Future_Implementation_Plan.md` | 裁決紀錄（19 項） |
| `docs/執行指示.md` | ver1，已完成，保留作紀錄 |
| `docs/論文債.md` | 尚未寫進方法文件的方法。**這批修復產生了 8 節新內容，不補寫就對不起來** |
| `docs/實作債.md` | 尚未解決的實作債（取代前一版 `REVIEW_REGISTRY` 的角色） |
| `docs/LEGACY_CODE_AUDIT.md` | 舊版 DS3x / DS4x 的稽核 |
| `docs/INGESTION_README.md` | Ingestion 層的技術細節 |
| `graph/README.md` | Phase 1 + 2 的技術細節 |

---

## 1. 執行

```bash
pip install numpy scipy pandas pyarrow pyyaml xgboost
```

### 1.1 完整管線（四個資料集）

**`--build-unsigned-control` 不是選用旗標。** 少了它，`operator_unsigned.npz`
不會產生，Phase 4 的 `w/o signs` arm 會直接失敗。以下每一條 graph layer 指令
都必須帶它。

```bash
# ---------- Step 1：Ingestion ----------
# temporal 資料集兩種協定都跑；產物落在 <root>/<dataset>/<protocol>/
python -m data.run_ingestion --dataset dgraphfin --split-protocol both
python -m data.run_ingestion --dataset elliptic  --split-protocol both
python -m data.run_ingestion --dataset amazon      # 靜態，只有 random
python -m data.run_ingestion --dataset yelpchi

# ---------- Step 2：Graph layer（Phase 1 + 2）----------
for ds in dgraphfin elliptic; do
  for p in oot random; do
    python -m graph.run_graph_layer --dataset $ds --protocol $p --build-unsigned-control
  done
done
for ds in amazon yelpchi; do
  python -m graph.run_graph_layer --dataset $ds --protocol random --build-unsigned-control
done

# ---------- Step 3：Descriptors（Phase 3）----------
for ds in dgraphfin elliptic; do
  for p in oot random; do
    python -m graph.run_descriptors --dataset $ds --protocol $p
  done
done
for ds in amazon yelpchi; do
  python -m graph.run_descriptors --dataset $ds --protocol random
done

# ---------- Step 4：Training + Ablation（Phase 4）----------
for ds in dgraphfin elliptic; do
  for p in oot random; do
    python -m model.run_train --dataset $ds --protocol $p --arm all
  done
done
for ds in amazon yelpchi; do
  python -m model.run_train --dataset $ds --protocol random --arm all
done
```

### 1.2 單一組合、含導數驗證

```bash
python -m model.run_train --dataset dgraphfin --protocol oot \
    --arm full --verify-derivatives
```

### 1.3 參數掃描（Phase 7 的入口）

```bash
for lam in 0.001 0.005 0.01 0.05; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm full \
      --base-lambda $lam --out-root data/model_sweep/lambda_$lam
done

python -m graph.run_graph_layer --dataset elliptic --protocol oot \
    --hetero-quantile-p 0.05 --build-unsigned-control   # ← 診斷跑也要帶
```

**診斷跑會覆蓋主線產物。** 換了任何 `[SIGN]` 參數重跑 graph layer，
`signed/` 與 `operator.npz` 都會被覆蓋，而 `descriptors/` 會變成不同步。
換參數請一律指定不同的 `--out-root`，或跑完後把 Step 2–4 整條重跑。
運算子現在帶指紋，signed 與 unsigned 若來自不同次執行，Phase 4 會直接拋錯。

### 1.4 自我測試（不需要真實資料，也不需要 xgboost）

```bash
python -m data.selftest_ingestion    # ingestion 契約與迴歸測試
python -m graph.selftest_graph       # 12 項數學性質與實作契約
python -m model.selftest_model       # 16 項目標／訓練／描述子性質
```

### 1.5 輸出佈局

```
data/processed/<dataset>/<protocol>/{features,labels,splits,snapshots,ingestion_report}
data/graph/<dataset>/<protocol>/{signed/,descriptors/,operator.npz,
                                 operator_unsigned.npz,graph_report.json,
                                 descriptor_report.json}
data/model/<dataset>/<protocol>/training_report.json
```

協定進入路徑，是因為同一個資料集在 `oot` 與 `random` 下的 splits、snapshots、
prior 全都不同，混在同一個目錄裡會讓下游無從分辨自己讀到的是哪一種
—— 而兩者的差異正是實驗要比較的東西。

## 2. 設定：`configs/base.yaml` + `configs/<dataset>.yaml`

三層合併，後者覆蓋前者：`base.yaml` → `<dataset>.yaml` → CLI。實作在
`common/config.py`，ingestion 與 graph layer 讀同一份。

**會影響負邊比例的參數在 yaml 中一律標記 `[SIGN]`**，並由
`sign_sensitive_parameters()` 匯出到每一份報告，使「這次的負邊比例是哪些旋鈕造成的」
永遠可以回溯。清單：

```
features.normalize                              ← 影響最大：置中決定餘弦能否為負
features.nan_fill
signed_graph.temperature_tau
signed_graph.cos_shift.{enabled,quantile_p,kappa}
signed_graph.homophilic_override.{enabled,critical_features,delta}
signed_graph.heterophilic_override.{enabled,top_k,profiling_metric,
                                    threshold_mode,thresholds,quantile_p}
graph_construction.relations
```

要跑完整參數組時，掃這幾個 key 即可；其餘參數不會改變符號分佈。

---

## 3. 十三項裁決

| 決策 | 結果 |
|---|---|
| DGraph-Fin 的 `-1` | 缺失值哨兵。轉 NaN → 標準化 → 填 0（＝訓練集平均） |
| DGraph-Fin 切分來源 | 原論文的 random 70/15/15 與 OOT 並存 |
| 切分點（兩個 temporal 資料集） | 不再硬編碼，改由資料導出 |
| Elliptic `τ(e)` | `max(t_u, t_v)`，以滿足 OOT 為原則 |
| Elliptic birth time | 統一走 Eq.(2)，節點自帶 Time step 僅作交叉比對 |
| `homo` 關係 | 保留，與文獻對齊 |
| 靜態切分比例 | 不固定，由 `configs/<dataset>.yaml` 維護 |
| Credit Card | 整份移至 `legacy/datasets/creditcard/` |
| 先驗率 | 一律用新切分的 training split 實測值，`μ` 算式不變 |
| 特徵標準化 | 啟用 |

裁決紀錄以機器可讀形式存於 `data/canonical/constants.py :: RESOLVED_DECISIONS`，
隨每份報告輸出。

---

## 4. 新的切分機制

魔術數字的問題不只是「不能搬到第三個資料集」，還在於 train/val/test 的大小
**完全由時間軸的形狀決定**，不由「我想要多少比例的監督樣本」決定。
Elliptic 上 `(0,34,39,49)` 給出 29,894 / 5,486 / 11,184，驗證集只有訓練集的 18%，
詐騙率由 11.6% 掉到 5.7% —— 這個漂移是切點的副產物，卻很容易被讀成 regime change。

改為：**比例由人指定（可與他人論文對齊），切點由資料導出**。

1. `T_warm` = 累積邊質量首次達 `warmup_edge_fraction` 的時間步。暖機期的目的是讓圖
   累積到足以支撐拓撲統計的臨界質量，「累積了多少邊」是這件事的直接量度。
2. 三個切點 = 在 `b(v) > T_warm` 的可監督節點上取 birth time 的分位數。
3. 同一時間步的節點整批落在同一 phase，落差照實記入報告，不做修飾。

實測（形狀近似的合成資料）：

| 資料集 | 導出切點 | 實際比例 |
|---|---|---|
| DGraph-Fin 形 | `(109, 390, 489, 821)` | 0.700 / 0.150 / 0.149 |
| Elliptic 形 | `(1, 35, 42, 49)` | 0.706 / 0.148 / 0.146 |

Elliptic 的 val/test 邊界落在第 42 步，恰在市場關閉（第 43 步）之前，
使「關閉後三個 time step」自然落入測試段。**但這是機制的產物，不是預先安排的**
—— 論證時必須引 `report.split.label_drift` 的實測值。

---

## 5. 本批次修掉的十個問題

**最嚴重的一個：OOT 曾退化為全圖快照。** `base.yaml` 寫 `snapshot_policy: null`
表示「依協定自動決定」，但 `get_path` 看到鍵存在就回傳 `None`，於是 OOT 協定
不做時間截斷、`cut_points` 連帶為 `None`、時間檢查因為「沒有切點可比」全部回報 N/A
—— 洩漏稽核照樣印出 PASS。這是本專案至今最接近
「時間性錯誤不會拋例外，只會讓指標變好看」的一次實例。修法有四層：
`null` 視同未設定、`oot ⇒ pit` 寫成執行期斷言、時間檢查在該情形回 FAIL 而非 N/A、
selftest 新增迴歸測試。**`0.2.0` 之前產生的 OOT 產物必須重跑**，
graph layer 已加版本閘門會直接拒絕。

以下是原本的八個：

前一版在四個資料集上跑過之後暴露的問題，按嚴重程度：

**退化偵測的判準是錯的。** 舊版以「特徵是否含負值」判斷符號機制會不會退化。
Amazon 的特徵**含**負值，實測負邊比例仍是 0.00%，於是完全沒觸發警告。
真正決定符號分佈的是餘弦的分佈，而餘弦能否取負取決於特徵是否**置中**。
改為以實測負邊比例判定，預設違反即中斷。

**Theorem 2 在 `row` 模式下實測失守。** DGraph-Fin `λ_max = 7.13`、
Elliptic `5.29`，遠超界值 2。這不是浮點誤差，是 `W = Wᵀ` 的前提在有向圖上不成立。
後果不只是界不好看：`spec(L̃) ⊆ [0,2]` 是 `λ_base` 得以一次校準的唯一根據。
預設改為 `symmetrize_w`，違反時預設中斷。

**`cos_shift` 的預設值製造了假的結果。** `quantile_p = 0.5`（中位數）使正負邊
恰好各半 —— YelpChi 實測 0.5000 / 0.5000。那是設定造成的，不是資料的性質。
預設停用；啟用時報告中明記「`quantile_p` 直接等於目標正邊比例」。

**資料集特有的常數被誤植。** `critical_features = (0,1,2)` 與
`hetero_thresholds = (5.7,-0.8)` 是 DGraph-Fin 的 domain assumption 與尺度常數，
卻被當成全域預設，在 Amazon 與 Elliptic 上分別觸發了 0.62% 與 5.38% 的邊。
這類錯誤不會有任何症狀。改為 `base.yaml` 預設停用／走 quantile。

其餘四項（列和容差、Eq.(14) 在 `symmetric_degree` 下的失效、輸出目錄、
EMPTY-BY-DESIGN 豁免路徑）見 `docs/實作債.md` 第 D 節。

---

## 6. `degree_mode` 的性質矩陣

實測，同一組 signed weights：

| 模式 | Theorem 1 | Theorem 2 | Eq.(14) | unsigned 對照列和歸零 | 受害者樞紐 |
|---|---|---|---|---|---|
| `row` | ✗ | ✗ (7.13) | ✓ | ✓ | 排除 |
| `symmetric_degree` | ✓ | ✓ | ✗ | ✗ | 納入 |
| `symmetrize_w` | ✓ | ✓ | ✓ | ✓ | 納入 |

只有 `symmetrize_w` 讓四項同時成立，因此為預設。
`symmetric_degree` 使 Theorem 1 在**非對稱** `W` 上仍嚴格成立（實測相對誤差 1.2e-09），
這是方法文件沒有的結果，證明見 `docs/論文債.md` 第 3 節。

---

## 7. 自我測試

```
python -m data.selftest_ingestion   # 合成資料集，含兩協定並存測試
python -m graph.selftest_graph      # 12 項數學性質與實作契約
```

`graph` 的 T12 直接把上表跑出來並斷言：`row` 的 Theorem 1/2 必須不成立，
`symmetrize_w` 的四項必須全成立。**這個測試會在有人把預設值改回去時失敗**，
這正是它存在的理由。

---

## 8. Phase 3 / Phase 4 的關鍵設計

**描述子的行列成對。** φ₁–φ₄ 分為行與列兩組，因為在有向圖上「指名了誰」與
「被誰指名」是兩件事，而後者正是受害者樞紐的訊號。只保留一組的話，
受害者樞紐在特徵空間中會與孤立節點無法區分。

**λ_t ≡ 0 時整條拓撲分支短路。** 連稀疏乘積都不算。這使 `vanilla` 與
`w/o Laplacian` 兩個 arm 精確退化為「加了 Focal Loss 的梯度提升」。

**拓撲梯度：先全域 SpMV，再降到 batch。** 順序不可調換 —— 先降維再乘會漏掉
不在 batch 中的鄰居。自我測試 M5 直接反證了錯誤順序給出不同結果。

**θ_grad 是保險絲不是計算。** `model/objective.py` 會從 `operator.npz` 的報告
讀出 `spectral_bound` 並斷言它成立；違反時直接拋錯，因為那代表
「裁剪不會觸發」的論證已失效。

**EMA 快取的陣列身分斷言。** 防的不是數值錯誤而是重構：把就地更新換成
rebinding，數值完全相同但延遲語義與記憶體行為都變了。

**AP 是排序指標。** 基學習器太弱或輪數太少時，不同 arm 的 AP 可能逐位元相同，
即使拓撲梯度峰值差了十倍。因此每個 arm 都額外記錄拓撲梯度峰值與裁剪次數，
使「λ 是否真的有作用」可以獨立於指標被驗證。
