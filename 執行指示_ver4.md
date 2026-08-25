# 執行指示 ver4

接續 `docs/執行指示_ver3.md`（裁決 5–8 已全部完成）。

**本版只有一件事：Phase 4.5。** 在它結清之前，不要跑 baseline，
也不要調任何超參數去追一個好看的數字。

---

## 零、為什麼要停下來

您的 λ 掃描結果是這一版存在的理由：

| λ_base | best_round | test AP | test AUC |
|---|---|---|---|
| 0.001 | 30 | 0.0203 | **0.5184**，第 50 輪一度掉到 **0.3825** |
| **0.005** | 188 | **0.0391** | 0.7647 |
| 0.01 | 336 | 0.0366 | 0.7448 |
| 0.05 | 46 | 0.0330 | 0.7173 |

**正則化係數在 λ → 0 時應該平滑退化到 vanilla，而不是變得比亂猜還差。**
出現懸崖，代表 λ 在做的事不只是正則化。

配合另外兩個事實：

- DGraph-Fin OOT 的 `vanilla` 與 `w/o Laplacian`（λ ≡ 0）**完全沒有學習** ——
  `best_round=0`、AUC 恰為 0.5000、警示數 161,891 等於全部測試節點
- 其他三個資料集的 vanilla 都學得起來，而且加了拓撲反而略差

三者合起來只能導向一個結論：**DGraph-Fin 上發生的事與其他三個資料集不同**，
而在弄清楚是哪件事之前，跟 GCN / SLGNN 比較沒有意義。

---

## 一、我算出來的機制假說

三個環節，每一個都可獨立否定。完整推導見 `docs/論文債.md` 第 21–23 節。

**環節 1：focal loss 對難正例的二階項為負。**
已由中央差分驗證到 3e-8：

| 資料集 | 基準率 | h(y=1) |
|---|---|---|
| **DGraph-Fin** | 0.0113 | **−3.085e−02** |
| Elliptic | 0.1182 | +1.140e−01 |
| YelpChi | 0.1453 | +1.670e−01 |

**只有 DGraph-Fin 落在負曲率區。** 這就是 A/C 分歧的第一個候選解釋。

**環節 2：`ε_h = 1e-5` 的地板把 ΣH 從 −263.4 壓成 7.60。**
方法文件把 `ε_h` 描述為數值衛生，但在 DGraph-Fin 上它決定了整個 Newton
分母的量級。

**環節 3：ΣH = 7.60 使 `min_child_weight = 5` 封死所有分裂。**
一次分裂需要兩側各 ≥ 5（總量 ≥ 10），而 7.60 再乘 `subsample = 0.8`
只剩 6.08。每棵樹退化為單一葉子 → 預測恆為常數 → AUC 恆為 0.5 →
門檻掉到下界 → 警示全部節點。**這正是您看到的三個指紋。**

而拓撲曲率 `λ·L̃_vv` 在 λ = 0.05 時是 **6,566**，是監督曲率的 864 倍。
**Newton 分母幾乎完全由圖提供** —— 這解釋了為什麼加了圖就從 AUC 0.5
跳到 0.74，也解釋了 λ 太小時為何崩潰（曲率補不夠、力也不夠）。

若假說成立，DGraph-Fin 上的敘事其實是
**「拓撲項修好了一個壞掉的監督目標」**，而不是
「拓撲先驗在強基準之上取得增益」。後者不是失敗，但它是完全不同的結果。

---

## 二、您要跑什麼

七個步驟，**每一步只改一件事**。完整說明見 `未來執行計畫_ver4.md` 的 4.5.3。
全部在 **DGraph-Fin OOT + `vanilla` arm** 上做 —— vanilla 沒有圖，
是唯一能單獨檢驗「監督目標本身能不能學」的配置。

### 步驟 1：診斷，不改任何參數

```bash
python -m model.run_train --dataset dgraphfin --protocol oot --arm vanilla \
    --num-rounds 20 --out-root data/phase45/step1

python -c "import json;r=json.load(open('data/phase45/step1/dgraphfin/oot/training_report.json'));\
print(json.dumps(r['arms']['vanilla']['trainer']['objective']['hessian_health'],ensure_ascii=False,indent=2))"
```

程式現在會直接印出這一行：

```
ΣH 監督=7.6  拓撲=0.0  負曲率比例=0.011  （min_child_weight=5，分裂需每側 ≥ 該值）
[警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
```

**若這行警告出現 → 環節 2、3 成立，往下走。
若 ΣH 遠大於 10 → 假說的環節 3 錯了**，分裂不是被 `min_child_weight` 擋住的，
改去查樹結構（`booster.trees_to_dataframe()` 的葉數）。

### 步驟 2：只放寬 `min_child_weight`

```bash
for mcw in 5 1 0.1; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm vanilla \
      --num-rounds 200 --min-child-weight $mcw --out-root data/phase45/step2_mcw$mcw
done
```

**預期**：`0.1` 時 vanilla 開始學習（AUC 明顯脫離 0.5）。
**否定**：三個都停在 0.5 → 跳到步驟 3。

### 步驟 3：只換 `hessian_mode`

```bash
for mode in floor focal_curvature abs; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm vanilla \
      --num-rounds 200 --hessian-mode $mode --out-root data/phase45/step3_$mode
done
```

`focal_curvature` 以同權重 logloss 的曲率 `w·p(1−p)` 為下界，
是三者中唯一有原則的（在 `h > 0` 區退化為真實 Newton）。
自我測試 M15 已驗證它能把 ΣH 提高一個數量級。

### 步驟 4：只改 `focal_gamma` —— **關鍵否定實驗**

```bash
for g in 2.0 1.0 0.0; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm vanilla \
      --num-rounds 200 --focal-gamma $g --out-root data/phase45/step4_g$g
done
```

`γ = 0` 就是 α 加權交叉熵，二階項恆為正，非凸性整個消失。

**若連 `γ = 0` 都學不起來，整個假說錯誤** —— 問題與 focal loss 無關，
要去查資料本身（標準化後是否仍有判別訊息、`X_aug` 是否對齊）。
這是 Phase 4.5 最重要的一次否定機會，請務必跑。

### 步驟 5：拆解 λ 的兩個角色

在步驟 2–4 找到「vanilla 能學」的設定之後才做。把該設定填進 `<FIX>`：

```bash
BASE="--dataset dgraphfin --protocol oot --arm full --num-rounds 300 <FIX>"

python -m model.run_train $BASE --base-lambda 0.005 --lambda-hess-scale 1.0 \
    --out-root data/phase45/step5_both          # 力 + 阻尼（現況）
python -m model.run_train $BASE --base-lambda 0.005 --lambda-hess-scale 0.0 \
    --out-root data/phase45/step5_force_only    # 只有力
python -m model.run_train $BASE --base-lambda 0.0 --lambda-hess-absolute 0.005 \
    --out-root data/phase45/step5_damping_only  # 只有阻尼
```

**四種可能結果對應四種不同的論文結論**：

| 結果 | 解讀 |
|---|---|
| 只有力 ≈ 兩者 | 增益來自力，維持原主張 |
| 只有阻尼 ≈ 兩者 | 「拓撲增益」其實是曲率正則化，**主張必須改寫** |
| 兩者 > 各自 | 有交互作用，需要一段解釋 |
| 三者皆 ≈ vanilla | 修好監督目標後圖就沒用了 |

**第四種不是失敗。** 它與其他三個資料集的觀察（拓撲一致地略微有害）
以及 Elliptic OOT 的正面結果一起，恰好支持
「拓撲先驗買的是分佈偏移下的穩健性」這個更精確的主張。

### 步驟 6：修正後重跑 λ 掃描

```bash
for lam in 0 0.001 0.002 0.005 0.01 0.02 0.05 0.1; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm full \
      --base-lambda $lam <FIX> --out-root data/phase45/step6_lam$lam
done
```

**驗收**：λ → 0 時測試 AP 必須平滑收斂到 vanilla。
曲線單峰且連續。**若仍是懸崖，假說沒修對。**

### 步驟 7：六個場景一致性 + 多種子

用步驟 6 選出的設定重跑全部六個場景，確認五件事
（見 `未來執行計畫_ver4.md` 的 4.5.3 步驟 7）。其中第 4 點是回歸測試：
**Elliptic OOT 的 `full` 仍須是最佳 arm** —— 那是目前唯一的正面結果，不能修壞。

---

## 三、您可能會問的三個問題

**Q：可不可以直接把 `min_child_weight` 調小就好？**

可以讓 vanilla 學起來，但那不回答「為什麼只有 DGraph-Fin 需要調」。
步驟 2–4 三個單因子實驗的目的是**歸因**，不是修好。歸因清楚了，
論文才寫得出來；否則審稿人問「你們為什麼在這個資料集上用不同的參數」
就答不上來。

**Q：`focal_gamma` 與 `min_child_weight` 都是 TABLE I 的值，能改嗎？**

能，但改動必須進論文債並在論文中說明。已記於 `docs/實作債.md` 的 O1、O2。
我的傾向是優先改 `hessian_mode`（它是新增的處置，不是既定設定的修改），
其次改 `min_child_weight`，最後才動 focal 的參數。

**Q：Elliptic OOT 那個好結果還算數嗎？**

算數，但**還不具備統計顯著性**。`full` = 0.2085（CI [0.1609, 0.2689]）
與 `w/o signs` = 0.1844（CI [0.1441, 0.2368]）區間大幅重疊。
需要多種子重跑才能宣稱排序。已記於 `docs/實作債.md` 的 N3。

---

## 四、Phase 4.5 的退出條件

全部滿足才進 Phase 5：

1. DGraph-Fin OOT 的 vanilla 學得起來（AUC 顯著 > 0.5，未被標記退化）
2. λ → 0 時 full 平滑收斂到 vanilla
3. 步驟 5 的四種結果中確定是哪一種，並據此決定論文主張的形狀
4. 六個場景的 `hessian_health` 與 `force_balance` 全部落在合理範圍
5. 推導 1–3 已寫入論文債（**已完成**，`docs/論文債.md` 第 21–23 節）

---

## 五、本批次的程式變更

| 變更 | 用途 |
|---|---|
| `hessian_health` 診斷 | 步驟 1；每輪記錄負曲率比例與 ΣH 的四種來源 |
| `--hessian-mode` | 步驟 3；`floor` / `focal_curvature` / `abs` |
| `--min-child-weight` `--focal-gamma` `--focal-alpha` `--learning-rate` `--max-depth` | 步驟 2、4 |
| `--lambda-hess-scale` | 步驟 5b（只有力） |
| `--lambda-hess-absolute` | 步驟 5c（只有阻尼） |
| 自我測試 M15 / M16 | focal Hessian 為負的確認；λ 兩角色可分離的驗證 |

三份自我測試（ingestion 全項、graph 12 項、model **16 項**）全數通過。
