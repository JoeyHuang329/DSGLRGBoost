# 未來執行計畫 ver4

取代 `未來執行計畫_ver3.md` 與 `docs/驗收與問題清單.md`（後者已刪除）。
本版依 `implementation_document.md` 的**真實執行結果**重寫。

---

## 0. 現況與本版的核心判斷

| Phase | 內容 | 狀態 |
|---|---|---|
| 1–2 | Signed weights + Laplacian | ✅ 定稿。所有恆等式、譜界、能量分解四資料集全數通過 |
| 3 | 七維描述子 | ✅ 已跑，三道檢查全數通過 |
| 4 | 複合目標 + 訓練 + 評估 | ✅ 已跑，**但結果不可解讀** |
| **4.5** | **參數設定與除錯** | ⬜ **新增，阻擋 Phase 5** |
| 5 | Baseline（七個） | ⬜ |
| 6 | 跨資料集的兩條主張 | ⬜ |
| 7 | 參數敏感度 | ⬜ |
| 8 | dual-channel 變體 | ⬜ |
| 9 | 論文素材自動化 | ⬜ |

**核心判斷**：Phase 4 的數字目前**不能拿去和任何外部模型比較**，
因為在 DGraph-Fin 上，`λ ≡ 0` 的兩個 arm（vanilla、w/o Laplacian）
是退化模型 —— 它們不是「比較弱的基準」，而是**根本沒有學習**。
拿一個沒有學習的東西當基準，任何「拓撲增益」都是虛假的。

進入 Phase 5 之前必須先確定：**這個模型在沒有圖的時候能不能學**。
這就是 Phase 4.5。

---

# Phase 4.5 — Parameter Setting and Bug Fix

## 4.5.0 為什麼需要這個階段：三個互相矛盾的觀察

真實執行結果中有三件事同時成立，而它們無法用同一個「方法有效」的故事解釋：

**觀察 A：DGraph-Fin OOT 上，沒有圖就完全學不起來。**

```
[vanilla]      λ≡0   best_round=0   AUC=0.5000   alerts=161,891（＝全部測試節點）
[wo_laplacian] λ≡0   best_round=0   AUC=0.5000   alerts=161,891
[wo_signs]     λ=.05 best_round=366 AUC=0.7398   test AP=0.0346
```

相同的 24 維特徵、相同的樹參數，唯一差別是 λ。加了圖就從 AUC 0.5 跳到 0.74。
**這個「增益」太大了，大到不像是正則化項該有的效果。**

**觀察 B：λ 的最佳值比預設值小一個數量級，而且兩端都會崩潰。**

| λ_base | best_round | test AP | test AUC | 備註 |
|---|---|---|---|---|
| 0.001 | 30 | 0.0203 | 0.5184 | 第 50 輪 AUC 掉到 **0.3825**（比亂猜還差） |
| **0.005** | **188** | **0.0391** | **0.7647** | 最佳 |
| 0.01 | 336 | 0.0366 | 0.7448 | |
| 0.05 | 46 | 0.0330 | 0.7173 | 預設值；λ 一到全強度就退化 |

λ 太小會崩潰（AUC < 0.5），這是正則化係數不該有的行為 ——
一個真正的「小修正項」在 λ → 0 時應該平滑退化到 vanilla，而不是變得更糟。
**除非 λ 在做的事不只是正則化。**

**觀察 C：其他三個資料集上 vanilla 都學得起來，而且加了拓撲反而變差。**

| 場景 | vanilla | w/o Lap | full |
|---|---|---|---|
| elliptic random | 0.9748 | **0.9770** | 0.9734 |
| amazon random | 0.8927 | **0.9181** | 0.9138 |
| yelpchi random | 0.7299 | 0.7410 | 0.7341 |

三個觀察合起來只能導向一個結論：**DGraph-Fin 上發生的事，
與 Elliptic / Amazon / YelpChi 上發生的事，不是同一件事。**
在弄清楚是哪一件事之前，Phase 5 的比較沒有意義。

---

## 4.5.1 機制假說：Newton 分母的塌陷

以下是目前唯一能同時解釋 A、B、C 的假說。它由三個可獨立驗證的環節構成。

### 環節 1：focal loss 對「難正例」的二階項為負

focal loss 在 margin 上是**非凸的**。對 `y = 1` 的樣本：

$$g = \alpha(1-p)^{\gamma}\bigl[\gamma p \ln p - (1-p)\bigr]$$

在 `p` 很小時，`\gamma p \ln p` 這一項使 `\partial g/\partial p` 變號，二階項轉負。
實測（已由中央差分驗證到 3e-8，見自我測試 M1、M15）：

| 資料集 | 基準率 p | h(y=1) | h(y=0) |
|---|---|---|---|
| **DGraph-Fin** | 0.0113 | **−3.085e−02** | +3.228e−06 |
| Elliptic | 0.1182 | +1.140e−01 | +3.098e−03 |
| YelpChi | 0.1453 | +1.670e−01 | +5.493e−03 |

**只有 DGraph-Fin 落在負曲率區。** 這是 A / C 分歧的第一個候選解釋。

### 環節 2：Hessian 地板把 ΣH 從負值壓成個位數

`ε_h = 1e-5` 的地板把每個負曲率樣本壓到 1e-5：

| 資料集 | ΣH（真實） | ΣH（地板後） |
|---|---|---|
| **DGraph-Fin OOT** | **−263.4** | **7.60** |
| DGraph-Fin random | −344.8 | 8.58 |
| Elliptic OOT | +507.1 | 507.12 |
| YelpChi | +532.3 | 532.28 |

方法文件把 `ε_h` 描述為數值衛生。**它不是。** 在 DGraph-Fin 上它決定了
Newton 分母的整個量級 —— 從 −263 變成 7.6，兩者相差的不只是符號。

### 環節 3：ΣH ≈ 7.6 使 `min_child_weight = 5` 封死所有分裂

XGBoost 的 `min_child_weight` 要求**每一個子節點**的 Hessian 總和達標。
一次分裂需要兩側各 ≥ 5，即總量至少 10。而

    ΣH = 7.60，再乘 subsample 0.8 → 6.08

**沒有任何分裂是合法的。** 每棵樹退化為單一葉子，預測恆為常數，
ROC-AUC 恆為 0.5，門檻掉到分數下界因而警示全部節點 ——
這正是觀察 A 的三個指紋。

而拓撲曲率 `λ · L̃_vv` 加進來時：

| λ_base | ΣH_拓撲（DGraph-Fin OOT 訓練集） | 相對監督曲率 |
|---|---|---|
| 0.001 | 131 | 17× |
| 0.005 | 657 | 86× |
| 0.05 | **6,566** | **864×** |

**Newton 分母幾乎完全由圖提供。** 這解釋了觀察 A：加了圖之後樹才「解鎖」，
而那不是拓撲先驗的貢獻，是**曲率補足**的副作用。

也解釋了觀察 B 的兩端：λ 太小（0.001）曲率補不夠、力也不夠，
落在一個既不能分裂又被推偏的壞區間（AUC 0.38 < 0.5）；
λ 太大（0.05）曲率過度阻尼，葉值 `−G/(H+λ_reg)` 被壓縮，
模型學得慢且早早收斂到次佳點。

### 這個假說若成立，論文的主張必須改寫

目前的敘事是「拓撲先驗在強基準之上取得增益」。若假說成立，
DGraph-Fin 上的敘事其實是「拓撲項修好了一個壞掉的監督目標」。
**後者不是一個壞結果**，但它是一個完全不同的結果，
而且它會被任何認真的審稿人在第一輪就問出來。

---

## 4.5.2 關鍵參數清單：預期哪些參數會單獨或組合地影響結果

分四組。**組內耦合、組間也耦合**，因此掃描順序不能任意。

### A 組：決定 Newton 分母能否支撐分裂（**最高優先**）

| 參數 | 目前值 | 預期影響 | 與誰耦合 |
|---|---|---|---|
| `focal_gamma` | 2.0 | γ 越大，簡單負例梯度越小、難正例負曲率越深 | 與基準率 p 強耦合 |
| `focal_alpha` | 0.75 | 放大正例權重，同時放大負曲率的絕對值 | γ |
| `hessian_floor` ε_h | 1e-5 | 決定塌陷後的 ΣH 量級 | min_child_weight |
| `hessian_mode` | floor | **新增**。`focal_curvature` 以 `w·p(1−p)` 為下界，實測可把 ΣH 提高一個數量級 | ε_h |
| `min_child_weight` | 5 | 分裂的硬門檻。ΣH < 2×它 ⇒ 不可能分裂 | ΣH 的一切來源 |
| `subsample` | 0.8 | 再乘 0.8，使實際可用的 ΣH 更低 | min_child_weight |
| `base_score` = μ | −4.4679 | 決定初始 p，也就決定落在曲率的哪一段 | 基準率、切分協定 |

**組合效應**：`(γ, α, p) → h 的符號` → `ε_h → ΣH` → `ΣH vs min_child_weight×2/subsample`
是一條單向的因果鏈。鏈上任何一環都能單獨造成觀察 A，
因此**必須逐環驗證，不能一次調多個**。

### B 組：拓撲項的兩個角色（**λ 的身分問題**）

λ 同時出現在 Newton 步的分子與分母：

$$w_{\text{leaf}} = -\frac{G_{\text{sup}} + \lambda\,(\tilde{L}f)}{H_{\text{sup}} + \lambda\,\tilde{L}_{vv} + \lambda_{\text{reg}}}$$

| 參數 | 目前值 | 角色 |
|---|---|---|
| `base_lambda` | 0.05 | 同時是力與阻尼 |
| `lambda_hessian_scale` | 1.0 | **新增**。只縮放分母那一項 |
| `cold_rounds` / `ramp_rounds` | 30 / 30 | 決定力何時進場 |
| `nnz_gate` | 5000 | 整輪關閉的閘門 |
| `rho_init` / `rho_final` | 0.10 / 0.85 | 延遲快取的追蹤偏差 |

**單獨掃 λ 無法辨識增益來自力還是來自阻尼。** 這是 Phase 4.5 必須拆開的第二件事。

### C 組：早停與輪數（已知會製造假結果）

| 參數 | 目前值 | 已觀察到的問題 |
|---|---|---|
| `min_rounds_before_early_stop` | cold+ramp = 60 | 已加，但 vanilla 在 100 輪內仍未學習 |
| `early_stopping_rounds` | 40 | 與校準高原長度同量級 |
| `num_rounds` | 400 | `w/o signs` 跑到 366 才收斂，餘裕不足 |
| `learning_rate` | 0.02 | 決定高原長度 |

### D 組：符號建構（已在 Phase 1–2 定稿，此處只作為協變數）

負邊比例、`ρ_exp`、`degree_mode`。**Phase 4.5 期間全部凍結**，
否則無法歸因。它們的敏感度屬於 Phase 7。

---

## 4.5.3 驗證協定：如何一步一步證實或否定假說

**紀律：每一步只改一件事，且每一步都有一個能否定假說的結果。**
若某一步的結果否定了假說，就停在那裡重新診斷，不要往下走。

所有實驗都在 **DGraph-Fin OOT + `vanilla` arm** 上做。
理由：vanilla 沒有圖，因此它是唯一能單獨檢驗「監督目標本身能不能學」的配置。
用 `full` 做這件事會把兩個問題混在一起。

---

### 步驟 1（診斷，不改參數）：確認 ΣH 的實測值

```bash
python -m model.run_train --dataset dgraphfin --protocol oot --arm vanilla \
    --num-rounds 20 --out-root data/phase45/step1
python -c "import json;r=json.load(open('data/phase45/step1/dgraphfin/oot/training_report.json'));\
print(json.dumps(r['arms']['vanilla']['trainer']['objective']['hessian_health'],ensure_ascii=False,indent=2))"
```

**預期**（若假說成立）：

- `median_negative_raw_fraction` ≈ 0.011（＝正例比例，全部正例都是負曲率）
- `median_sum_raw` 為負，約 −263
- `median_sum_supervised` ≈ 7.6
- `min_sum_final` < 10 → 程式會印出「任何分裂都不合法」的警告

**否定條件**：若 `median_sum_supervised` 遠大於 10，
則分裂不是被 `min_child_weight` 擋住的，假說的環節 3 錯誤 ——
改去查 XGBoost 的實際樹結構（`booster.trees_to_dataframe()` 的葉數）。

**這一步不需要新程式**，`hessian_health` 已內建於 `model/objective.py`。

---

### 步驟 2（單因子）：只放寬 `min_child_weight`

```bash
for mcw in 5 1 0.1; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm vanilla \
      --num-rounds 200 --min-child-weight $mcw --out-root data/phase45/step2_mcw$mcw
done
```

**預期**：`mcw = 0.1` 時 vanilla 開始學習（AUC 明顯脫離 0.5）。

**否定條件**：三個值都停在 AUC = 0.5 → 分裂不是被 `min_child_weight` 擋住的。
此時跳到步驟 3，因為問題出在 ΣH 本身而不是門檻。

**這一步需要新增 `--min-child-weight` CLI 參數**（見 4.5.5 的待辦 T1）。

---

### 步驟 3（單因子）：只換 `hessian_mode`

```bash
for mode in floor focal_curvature abs; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm vanilla \
      --num-rounds 200 --hessian-mode $mode --out-root data/phase45/step3_$mode
done
```

`focal_curvature` 以同權重的 logloss 曲率 `w·p(1−p)` 為下界，
實測在合成資料上把 ΣH 提高 11 倍（自我測試 M15）。

**預期**：`focal_curvature` 使 vanilla 學習，且 `median_sum_supervised` 由 7.6 升到 70 量級。

**否定條件**：ΣH 上升但 AUC 仍為 0.5 → 曲率不是瓶頸，
問題在梯度的方向性（所有樣本梯度同號使增益為負）。
此時去看步驟 4。

---

### 步驟 4（單因子）：只改 `focal_gamma`

```bash
for g in 2.0 1.0 0.0; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm vanilla \
      --num-rounds 200 --focal-gamma $g --out-root data/phase45/step4_g$g
done
```

`γ = 0` 就是 α 加權的交叉熵，二階項恆為正，沒有非凸問題。

**預期**：`γ = 0` 時 vanilla 一定學得起來（這是最強的對照，
因為它把整個非凸性拿掉）。若連 `γ = 0` 都學不起來，
問題與 focal loss 無關，假說整體錯誤 —— 去查資料本身
（特徵標準化後是否仍有判別訊息、`X_aug` 是否對齊）。

**這是整個 Phase 4.5 的關鍵否定實驗。**

---

### 步驟 5（拆解 λ 的兩個角色）

在步驟 2–4 找到「vanilla 能學」的設定之後，才做這一步。

```bash
BASE="--dataset dgraphfin --protocol oot --arm full --num-rounds 300 <步驟2-4 的修正>"
# 5a：力與阻尼同步（現況）
python -m model.run_train $BASE --base-lambda 0.005 --lambda-hess-scale 1.0 \
    --out-root data/phase45/step5_both
# 5b：只有力，沒有阻尼
python -m model.run_train $BASE --base-lambda 0.005 --lambda-hess-scale 0.0 \
    --out-root data/phase45/step5_force_only
# 5c：只有阻尼，沒有力（λ 進分母、不進分子）
python -m model.run_train $BASE --base-lambda 0.0 --lambda-hess-absolute 0.005 \
    --out-root data/phase45/step5_damping_only
```

**四種可能的結果，四種不同的論文結論**：

| 結果 | 解讀 | 論文怎麼寫 |
|---|---|---|
| 5b ≈ 5a，5c ≈ vanilla | 增益來自**力**，阻尼無關 | 拓撲先驗有效，維持原主張 |
| 5c ≈ 5a，5b ≈ vanilla | 增益來自**阻尼** | 「拓撲增益」其實是曲率正則化，主張必須改寫 |
| 5a > 5b 且 5a > 5c | 兩者都需要，有交互作用 | 需要一段解釋為何 Newton 步的兩端都要 λ |
| 三者皆 ≈ vanilla | 修好監督目標後圖就沒用了 | 誠實報告：DGraph-Fin 上拓撲無增益 |

**第四種結果不是失敗。** 它與觀察 C（其他三個資料集上拓撲也無增益）
以及 Elliptic OOT 的正面結果一起，恰好支持
「拓撲先驗買的是分佈偏移下的穩健性」這個更精確的主張。

---

### 步驟 6：在修正後的設定上重跑完整 λ 掃描

```bash
for lam in 0 0.001 0.002 0.005 0.01 0.02 0.05 0.1; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm full \
      --base-lambda $lam <步驟2-4 的修正> --out-root data/phase45/step6_lam$lam
done
```

**驗收條件**：λ → 0 時測試 AP 必須**平滑收斂到 vanilla 的值**。

目前的 λ = 0.001 給出 AUC 0.5184（比 vanilla 的 0.5 好不了多少）
而 λ = 0.005 給出 0.7647 —— 這種懸崖式的行為說明 λ 目前不是一個正則化係數。
**修好之後這條曲線應該是單峰且連續的。若仍是懸崖，假說沒修對。**

---

### 步驟 7：四個資料集 × 兩種協定的一致性檢查

用步驟 6 選出的設定重跑全部六個場景，確認：

1. **沒有任何 arm 被標記 `is_degenerate`**
2. 每個場景的 `hessian_health.min_sum_final` ≥ 2 × `min_child_weight`
3. `force_balance.median_topo_over_supervised_negative` 落在 0.1 ~ 10
4. Elliptic OOT 的 `full` 仍是最佳 arm（這是唯一的正面結果，不能修壞）
5. bootstrap CI：`full` 與次佳 arm 的區間是否重疊

第 4 點是回歸測試。目前 Elliptic OOT 的 `full` 是 0.2085
（CI [0.1609, 0.2689]），而 `w/o signs` 是 0.1844（CI [0.1441, 0.2368]）——
**兩個區間大幅重疊**，因此嚴格來說目前那個結果也還沒有統計顯著性。
Phase 4.5 之後必須以多種子重跑才能宣稱。

---

## 4.5.4 數學上必須補齊的推導

Phase 4.5 不只是調參，它要求三段方法文件目前沒有的推導。
**這三段是進入 Phase 5 的前提，因為審稿人會問。**

### 推導 1：focal loss 的二階項與其非凸區間

必須明確寫出 `h(y, p)` 的封閉式，並解出使 `h < 0` 的 `p` 區間，
說明該區間與資料集基準率的關係。目前的實作（`model/objective.py`）
已有封閉式且經中央差分驗證，但方法文件完全沒有提到非凸性。

要回答的問題：**在 `h < 0` 的區域，「Newton 步」這個詞還有意義嗎？**
答案是沒有 —— 那裡的二階近似是一個上凸的拋物線，其極值是極大而非極小。
因此 `ε_h` 不是衛生措施，它是**把 Newton 步改成別的東西**的那個開關。

### 推導 2：三種 Hessian 處置的比較

`floor` / `focal_curvature` / `abs` 三者對應三種不同的代理曲率。
需要說明各自保證了什麼：

- `floor`：不保證任何東西，只保證分母為正。實際上退化為固定步長的梯度下降，
  步長 `1/ε_h` 極大，由 `learning_rate` 與 `reg_lambda` 事後壓制。
- `focal_curvature`：以同權重 logloss 的曲率 `w·p(1−p)` 為下界，
  在 `h > 0` 的區域退化為真實 Newton，在 `h < 0` 的區域給出一個**正的、
  與樣本難度相稱的**曲率。這是三者中唯一有原則的。
- `abs`：`|h|`，在負曲率區給出與真實曲率同量級但符號翻轉的步長。無理論依據。

### 推導 3：λ 在 Newton 步中的雙重角色

寫出葉值的完整式子，指出 λ 同時進分子與分母，並討論兩個極限：

- `λ → 0`：分子的拓撲力消失，但分母的拓撲阻尼也消失。
  **若監督曲率本身不足以支撐分裂，λ → 0 不會退化到 vanilla，
  而會退化到「連 vanilla 都不如」的狀態** —— 這正是實測 λ=0.001 時 AUC 0.38 的解釋。
- `λ → ∞`：葉值 → `−(L̃f)/L̃_vv`，與監督訊號完全無關，模型變成純粹的圖平滑器。

這段推導直接產生 `lambda_hessian_scale` 這個可分離的旋鈕，
也是步驟 5 之所以是一個乾淨的識別實驗的理由。

---

## 4.5.5 Phase 4.5 的程式待辦

| 編號 | 內容 | 狀態 |
|---|---|---|
| T1 | `--min-child-weight`、`--focal-gamma`、`--focal-alpha`、`--learning-rate`、`--max-depth` 的 CLI 覆寫 | ✅ 已完成 |
| T2 | `--lambda-hess-absolute`：`--base-lambda 0` 時仍可施加阻尼（純阻尼對照） | ✅ 已完成 |
| T3 | `hessian_health` 診斷 | ✅ 已完成 |
| T4 | `lambda_hessian_scale` | ✅ 已完成 |
| T5 | `hessian_mode`（floor / focal_curvature / abs） | ✅ 已完成 |
| T6 | 多種子（`--seed` 已有，需要 `--n-seeds` 與彙總） | ⬜ 步驟 7 需要 |
| T7 | `scripts/phase45_sweep.py`：把步驟 1–6 包成一支腳本並輸出比較表 | ⬜ |

T1–T5 已完成，步驟 1–6 現在可以直接跑。
T6、T7 建議在步驟 4 有結論之後再做，以免為一個可能被推翻的假說先建基礎設施。

---

## 4.5.6 Phase 4.5 的退出條件

全部滿足才能進入 Phase 5：

1. **DGraph-Fin OOT 的 vanilla 學得起來**（AUC 顯著 > 0.5，未被標記退化）
2. **λ → 0 時 full 平滑收斂到 vanilla**（步驟 6 的曲線單峰且連續）
3. **步驟 5 的四種結果中確定是哪一種**，並據此決定論文主張的形狀
4. 六個場景的 `hessian_health` 與 `force_balance` 全部落在合理範圍
5. 推導 1–3 已寫入 `docs/論文債.md`（**已完成，見該檔第 21–23 節**）

---

# Phase 5 — Baseline（七個）

**前置：Phase 4.5 全部退出條件滿足。**

七個 baseline：GCN、GraphSAGE、GAT、CARE-GNN、PC-GNN、TGAT、**SLGNN**。
契約已定義於 `model/baselines/__init__.py`。

三條不可妥協的規則：

1. baseline 直接讀 `data/processed/<ds>/<protocol>/`，不得自帶 preprocessing
2. 指標一律用 `model/metrics.py`（Recall@k% 有兩種讀法）
3. 門檻在驗證集上選、套用到測試集

**兩種協定都要跑。** random 與既有文獻對齊（並註明本研究跑整張圖、
原論文多為抽樣子圖，數字不可直接比對）；oot 是本研究的主張。
TGAT 只在 oot 下有意義。

**SLGNN 是名單中最重要的一個**：它與本方法共用有號 Laplacian 這個構件，
差別在於它把符號用在**訊息傳遞**上，本方法把符號用在**目標函數**上。
對照它可以直接回答「符號語義的價值是否必須透過 message passing 才能取得」。
比較時必須讓 SLGNN 沿用本專案 Phase 1 的 signed weights，
否則比較的是兩件不同的事（它原始設定用於已標註極性的網路）。

---

# Phase 6 — 跨資料集的兩條主張

### 6.1 條件一：符號機制非退化

已由 Phase 1–2 結清。四個資料集的訓練快照負邊比例
27.95% / 17.50% / 44.67% / 44.19%，全部通過退化閘門。

### 6.2 條件二：分佈是否發生偏移

**目前證據最強的一組數字**（Elliptic，同一份圖、同一個模型）：

| 協定 | 測試 AP 範圍（五個 arm） |
|---|---|
| oot | 0.119 ~ 0.209 |
| random | 0.973 ~ 0.977 |

差距近 5 倍，且 random 下五個 arm 全擠在 0.0036 的區間內 —— 任務太容易，
所有方法不可區分。這是「temporal 資料集上的 random 切分會高估效能」
的最強單一證據。

**論證方向必須反過來寫**：切點由與事件無關的機制導出（`T_val = 43`
恰在市場關閉步），事後檢視才發現它落在事件之前。前者是 p-hacking，後者不是。

**但必須先做多種子**：目前 Elliptic OOT 的 `full`（0.2085，CI [0.1609, 0.2689]）
與 `w/o signs`（0.1844，CI [0.1441, 0.2368]）**區間大幅重疊**。
單種子的點估計不足以支撐任何 arm 之間的排序。

### 6.3 Multi-relation

- Amazon / YelpChi：R1 / R2 / R3 三種 configuration
- DGraph-Fin：**視為單一關係**。實測 11 個 `edge_type` 值的負邊比例
  range 僅 0.0139（oot）／0.0067（random），遠低於 0.05 的門檻

---

# Phase 7 — 參數敏感度

Phase 4.5 處理的是「參數是否讓模型合法」，Phase 7 處理「參數如何影響結果」。
兩者不可合併：在模型還會退化的區間掃描敏感度，掃出來的是 bug 的地形圖。

掃描軸（`configs` 已把影響負邊比例的參數標記 `[SIGN]`）：

| 軸 | 範圍 | 問題 |
|---|---|---|
| `features.normalize` | none / standard / robust | 已知 none 會使三個資料集退化 |
| `temperature_tau` | 0.5 / 1.0 / 2.0 | 符號銳利度 |
| `heterophilic_override.quantile_p` | 0.005 / 0.01 / 0.05 | Elliptic 上 0.05 使 ρ_exp 由 0 升到 0.0084 |
| `laplacian.degree_mode` | 三種 | 性質矩陣 |
| `base_lambda` × `lambda_hessian_scale` | 二維 | Phase 4.5 步驟 5 的延伸 |

**最有價值的一張圖**：負邊比例 → 測試 AP。

---

# Phase 8 — dual-channel 變體

初步實驗的 dual-channel 是在 companion configuration（LightGBM、
128 engineered features、五種子）下做的，**與主線不可比**，數字全部重測。
只參考模型設計：正規化軸（`D̄` vs `D^±`）× 排斥形式軸（有界 vs 減法式）。

減法式使懲罰項平移不變（不需要顯式先驗中心），但非凸且下方無界；
**給 booster 的曲率必須用正的代理 `λ_pos + λ_neg`** ——
這與 Phase 4.5 的推導 1 是同一個問題的兩個實例，
屆時應該共用同一套 `hessian_mode` 機制。

---

# Phase 9 — 論文素材自動化

- `scripts/make_dataset_table.py` → Table I
- `scripts/make_ablation_table.py` → Table II（含退化標記與 bootstrap CI）
- `scripts/make_baseline_table.py` → Table III（兩協定各一組欄位）
- `scripts/make_debt_appendix.py` → 由三個 `RESOLVED_DECISIONS` 與 `docs/實作債.md` 生成
- `scripts/make_paper_debt_checklist.py` → `docs/論文債.md` 的 23 節勾選表

---

## 執行順序

| 步驟 | 內容 | 阻擋於 | 風險 |
|---|---|---|---|
| 4.5-1 | ΣH 診斷 | — | — |
| 4.5-2~4 | 單因子否定實驗 | 4.5-1 | 三個都否定 ⇒ 假說錯，重新診斷 |
| 4.5-5 | 拆解 λ 的兩個角色 | 4.5-4 | 結果可能推翻論文主張的形狀 |
| 4.5-6 | λ 掃描（修正後） | 4.5-5 | — |
| 4.5-7 | 六場景一致性 + 多種子 | 4.5-6 | Elliptic 的正面結果可能失去顯著性 |
| 5 | Baseline | 4.5 全部退出條件 | baseline 自帶 preprocessing |
| 6 | 跨資料集主張 | 5 | regime-change 論證方向寫反 |
| 7 | 敏感度 | 4.5-7 | — |
| 8 | dual-channel | 4.5-7 | 沿用初步實驗數字 |
| 9 | 表格 | 6, 7 | — |

---

## 三條貫穿全程的紀律

**每一層只能透過唯讀資產與相鄰層通訊。** `λ ≡ 0` 應讓系統**精確**退化為
「加了增強特徵與 Focal Loss 的梯度提升」。
**目前這一條被違反了** —— λ ≡ 0 時系統退化成一個不會學習的常數預測器，
而那不是分層的問題，是監督目標本身的問題。Phase 4.5 就是為了修好它。

**時間性錯誤不會拋例外，只會讓指標變好看。** 現有的執行期閘門：
filtration 集合差集、containment 逐 phase 統計、birth time 雙實作交叉驗證、
`oot ⇒ pit` 耦合斷言、譜界違反即中斷、描述子退化即中斷、
phase 不變性互相驗證、運算子指紋、退化模型偵測、ΣH 健康度。

**任何需要統計量的操作都只能看訓練資訊。** `m_train` 是唯一合法來源，
且同一個遮罩套用於三個 snapshot。
