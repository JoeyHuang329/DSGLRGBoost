# Step 4：Training + Ablation（Phase 4）

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for ds in dgraphfin elliptic; do
  for p in oot random; do
    python -m model.run_train --dataset $ds --protocol $p --arm all
  done
done
for ds in amazon yelpchi; do
  python -m model.run_train --dataset $ds --protocol random --arm all
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        ΣH 監督=-0.1  拓撲=0.0  負曲率比例=0.011  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
  [wo_laplacian] X_aug=(3700550, 24)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        ΣH 監督=-0.1  拓撲=0.0  負曲率比例=0.011  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
  [wo_signs] X_aug=(3700550, 24)  operator=unsigned  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03129  AUC=0.7319
      round   75  λ=0.0500  ρ=0.85  val AP=0.03101  AUC=0.7198
      round  100  λ=0.0500  ρ=0.85  val AP=0.03128  AUC=0.7137
      round  125  λ=0.0500  ρ=0.85  val AP=0.03130  AUC=0.7139
      round  150  λ=0.0500  ρ=0.85  val AP=0.03172  AUC=0.7172
      round  175  λ=0.0500  ρ=0.85  val AP=0.03227  AUC=0.7227
      round  200  λ=0.0500  ρ=0.85  val AP=0.03299  AUC=0.7289
      round  225  λ=0.0500  ρ=0.85  val AP=0.03367  AUC=0.7346
      round  250  λ=0.0500  ρ=0.85  val AP=0.03407  AUC=0.7399
      round  275  λ=0.0500  ρ=0.85  val AP=0.03444  AUC=0.7442
      round  300  λ=0.0500  ρ=0.85  val AP=0.03474  AUC=0.7477
      round  325  λ=0.0500  ρ=0.85  val AP=0.03492  AUC=0.7503
      round  350  λ=0.0500  ρ=0.85  val AP=0.03497  AUC=0.7522
      round  375  λ=0.0500  ρ=0.85  val AP=0.03506  AUC=0.7535
      round  400  λ=0.0500  ρ=0.85  val AP=0.03505  AUC=0.7544
        ΣH 監督=8,887.9  拓撲=12,066.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0323, 0.0371]
        best_round=366  val AP=0.03505  test AP=0.03462  test AUC=0.7398  alerts=16,799
  [wo_mu] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.02884  AUC=0.7029
        ΣH 監督=1,496.5  拓撲=3,016.7  負曲率比例=0.005  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0240, 0.0273]
        best_round=33  val AP=0.02508  test AP=0.02546  test AUC=0.6659  alerts=30,432
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03201  AUC=0.7357
      round   75  λ=0.0500  ρ=0.85  val AP=0.03112  AUC=0.7247
        ΣH 監督=1,821.0  拓撲=5,631.1  負曲率比例=0.005  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0308, 0.0355]
        best_round=46  val AP=0.03087  test AP=0.03296  test AUC=0.7173  alerts=12,964
[3/3] 方向性驗收
      ! _degenerate_arms: 以下 arm 未學到任何鑑別力，其數字不得進入比較表
        → ['vanilla', 'wo_laplacian']
      ! signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ! laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.02644  AUC=0.7168
      round   75  λ=0.0000  ρ=0.85  val AP=0.02708  AUC=0.7185
      round  100  λ=0.0000  ρ=0.85  val AP=0.02879  AUC=0.7205
      round  125  λ=0.0000  ρ=0.85  val AP=0.02905  AUC=0.7216
      round  150  λ=0.0000  ρ=0.85  val AP=0.02902  AUC=0.7224
      round  175  λ=0.0000  ρ=0.85  val AP=0.02908  AUC=0.7233
        ΣH 監督=16,330.6  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0272, 0.0331]
        best_round=157  val AP=0.02899  test AP=0.02917  test AUC=0.7235  alerts=16,810
  [wo_laplacian] X_aug=(3700550, 24)  operator=none  λ_base=0.0  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.03469  AUC=0.7653
      round   75  λ=0.0000  ρ=0.85  val AP=0.03581  AUC=0.7706
      round  100  λ=0.0000  ρ=0.85  val AP=0.03658  AUC=0.7728
      round  125  λ=0.0000  ρ=0.85  val AP=0.03708  AUC=0.7740
      round  150  λ=0.0000  ρ=0.85  val AP=0.03762  AUC=0.7754
      round  175  λ=0.0000  ρ=0.85  val AP=0.03824  AUC=0.7766
      round  200  λ=0.0000  ρ=0.85  val AP=0.03903  AUC=0.7775
      round  225  λ=0.0000  ρ=0.85  val AP=0.03948  AUC=0.7781
      round  250  λ=0.0000  ρ=0.85  val AP=0.03975  AUC=0.7783
      round  275  λ=0.0000  ρ=0.85  val AP=0.04002  AUC=0.7787
      round  300  λ=0.0000  ρ=0.85  val AP=0.04017  AUC=0.7790
      round  325  λ=0.0000  ρ=0.85  val AP=0.04022  AUC=0.7791
      round  350  λ=0.0000  ρ=0.85  val AP=0.04032  AUC=0.7792
      round  375  λ=0.0000  ρ=0.85  val AP=0.04031  AUC=0.7794
        ΣH 監督=16,828.6  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0367, 0.0432]
        best_round=345  val AP=0.04032  test AP=0.03954  test AUC=0.7769  alerts=12,325
  [wo_signs] X_aug=(3700550, 24)  operator=unsigned  λ_base=0.05  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03354  AUC=0.7584
      round   75  λ=0.0500  ρ=0.85  val AP=0.03305  AUC=0.7527
        ΣH 監督=18,200.9  拓撲=10,094.9  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0306, 0.0352]
        best_round=49  val AP=0.03299  test AP=0.03263  test AUC=0.7473  alerts=16,780
  [wo_mu] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03266  AUC=0.7514
        ΣH 監督=19,203.6  拓撲=4,559.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0296, 0.0341]
        best_round=32  val AP=0.03135  test AP=0.03173  test AUC=0.7363  alerts=20,226
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03197  AUC=0.7496
        ΣH 監督=15,503.0  拓撲=4,559.0  負曲率比例=0.001  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0291, 0.0335]
        best_round=32  val AP=0.03115  test AP=0.03066  test AUC=0.7165  alerts=26,693
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(203769, 182)  operator=none  λ_base=0.0  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.70467  AUC=0.9337
      round   50  λ=0.0000  ρ=0.85  val AP=0.62546  AUC=0.9391
      round   75  λ=0.0000  ρ=0.85  val AP=0.78534  AUC=0.9576
      round  100  λ=0.0000  ρ=0.85  val AP=0.84152  AUC=0.9638
      round  125  λ=0.0000  ρ=0.85  val AP=0.86589  AUC=0.9660
      round  150  λ=0.0000  ρ=0.85  val AP=0.87716  AUC=0.9670
      round  175  λ=0.0000  ρ=0.85  val AP=0.88109  AUC=0.9670
      round  200  λ=0.0000  ρ=0.85  val AP=0.88341  AUC=0.9672
      round  225  λ=0.0000  ρ=0.85  val AP=0.88415  AUC=0.9672
      round  250  λ=0.0000  ρ=0.85  val AP=0.88465  AUC=0.9671
        ΣH 監督=682.1  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0925, 0.1546]
        best_round=241  val AP=0.88477  test AP=0.11935  test AUC=0.8669  alerts=68
  [wo_laplacian] X_aug=(203769, 189)  operator=none  λ_base=0.0  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.69079  AUC=0.9324
      round   50  λ=0.0000  ρ=0.85  val AP=0.72933  AUC=0.9475
      round   75  λ=0.0000  ρ=0.85  val AP=0.81435  AUC=0.9591
      round  100  λ=0.0000  ρ=0.85  val AP=0.85420  AUC=0.9638
      round  125  λ=0.0000  ρ=0.85  val AP=0.86957  AUC=0.9653
      round  150  λ=0.0000  ρ=0.85  val AP=0.88059  AUC=0.9665
      round  175  λ=0.0000  ρ=0.85  val AP=0.88313  AUC=0.9668
      round  200  λ=0.0000  ρ=0.85  val AP=0.88487  AUC=0.9668
      round  225  λ=0.0000  ρ=0.85  val AP=0.88545  AUC=0.9669
      round  250  λ=0.0000  ρ=0.85  val AP=0.88618  AUC=0.9669
      round  275  λ=0.0000  ρ=0.85  val AP=0.88683  AUC=0.9667
      round  300  λ=0.0000  ρ=0.85  val AP=0.88718  AUC=0.9665
        ΣH 監督=590.4  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.1401, 0.2397]
        best_round=292  val AP=0.88718  test AP=0.18195  test AUC=0.8934  alerts=32
  [wo_signs] X_aug=(203769, 189)  operator=unsigned  λ_base=0.05  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.66146  AUC=0.9291
      round   50  λ=0.0500  ρ=0.85  val AP=0.80080  AUC=0.9521
      round   75  λ=0.0500  ρ=0.85  val AP=0.85675  AUC=0.9632
      round  100  λ=0.0500  ρ=0.85  val AP=0.87029  AUC=0.9652
      round  125  λ=0.0500  ρ=0.85  val AP=0.87844  AUC=0.9666
      round  150  λ=0.0500  ρ=0.85  val AP=0.88187  AUC=0.9668
      round  175  λ=0.0500  ρ=0.85  val AP=0.88286  AUC=0.9665
      round  200  λ=0.0500  ρ=0.85  val AP=0.88425  AUC=0.9669
      round  225  λ=0.0500  ρ=0.85  val AP=0.88525  AUC=0.9669
      round  250  λ=0.0500  ρ=0.85  val AP=0.88573  AUC=0.9664
      round  275  λ=0.0500  ρ=0.85  val AP=0.88642  AUC=0.9661
      round  300  λ=0.0500  ρ=0.85  val AP=0.88699  AUC=0.9653
        ΣH 監督=789.5  拓撲=478.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.1497, 0.2423]
        best_round=297  val AP=0.88699  test AP=0.19099  test AUC=0.9111  alerts=36
  [wo_mu] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.63037  AUC=0.9262
      round   50  λ=0.0500  ρ=0.85  val AP=0.81627  AUC=0.9571
      round   75  λ=0.0500  ρ=0.85  val AP=0.86260  AUC=0.9633
      round  100  λ=0.0500  ρ=0.85  val AP=0.87322  AUC=0.9650
      round  125  λ=0.0500  ρ=0.85  val AP=0.87755  AUC=0.9657
      round  150  λ=0.0500  ρ=0.85  val AP=0.88105  AUC=0.9663
      round  175  λ=0.0500  ρ=0.85  val AP=0.88324  AUC=0.9664
      round  200  λ=0.0500  ρ=0.85  val AP=0.88531  AUC=0.9669
      round  225  λ=0.0500  ρ=0.85  val AP=0.88631  AUC=0.9670
      round  250  λ=0.0500  ρ=0.85  val AP=0.88684  AUC=0.9668
      round  275  λ=0.0500  ρ=0.85  val AP=0.88657  AUC=0.9661
        ΣH 監督=925.1  拓撲=478.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.1317, 0.2159]
        best_round=245  val AP=0.88670  test AP=0.16816  test AUC=0.8982  alerts=20
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.64605  AUC=0.9287
      round   50  λ=0.0500  ρ=0.85  val AP=0.79106  AUC=0.9519
      round   75  λ=0.0500  ρ=0.85  val AP=0.85084  AUC=0.9623
      round  100  λ=0.0500  ρ=0.85  val AP=0.87059  AUC=0.9646
      round  125  λ=0.0500  ρ=0.85  val AP=0.87807  AUC=0.9653
      round  150  λ=0.0500  ρ=0.85  val AP=0.88033  AUC=0.9655
      round  175  λ=0.0500  ρ=0.85  val AP=0.88221  AUC=0.9657
      round  200  λ=0.0500  ρ=0.85  val AP=0.88379  AUC=0.9658
      round  225  λ=0.0500  ρ=0.85  val AP=0.88529  AUC=0.9659
      round  250  λ=0.0500  ρ=0.85  val AP=0.88572  AUC=0.9654
      round  275  λ=0.0500  ρ=0.85  val AP=0.88653  AUC=0.9653
      round  300  λ=0.0500  ρ=0.85  val AP=0.88692  AUC=0.9650
        ΣH 監督=750.3  拓撲=478.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.1619, 0.2761]
        best_round=284  val AP=0.88692  test AP=0.21294  test AUC=0.9074  alerts=32
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✓ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(203769, 182)  operator=none  λ_base=0.0  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.95707  AUC=0.9918
      round   50  λ=0.0000  ρ=0.85  val AP=0.97116  AUC=0.9948
      round   75  λ=0.0000  ρ=0.85  val AP=0.97751  AUC=0.9961
      round  100  λ=0.0000  ρ=0.85  val AP=0.98038  AUC=0.9967
      round  125  λ=0.0000  ρ=0.85  val AP=0.98228  AUC=0.9970
      round  150  λ=0.0000  ρ=0.85  val AP=0.98375  AUC=0.9973
      round  175  λ=0.0000  ρ=0.85  val AP=0.98472  AUC=0.9976
      round  200  λ=0.0000  ρ=0.85  val AP=0.98546  AUC=0.9977
      round  225  λ=0.0000  ρ=0.85  val AP=0.98605  AUC=0.9979
      round  250  λ=0.0000  ρ=0.85  val AP=0.98674  AUC=0.9980
      round  275  λ=0.0000  ρ=0.85  val AP=0.98719  AUC=0.9981
      round  300  λ=0.0000  ρ=0.85  val AP=0.98781  AUC=0.9982
        ΣH 監督=666.1  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9666, 0.9823]
        best_round=298  val AP=0.98781  test AP=0.97481  test AUC=0.9945  alerts=634
  [wo_laplacian] X_aug=(203769, 189)  operator=none  λ_base=0.0  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.95501  AUC=0.9921
      round   50  λ=0.0000  ρ=0.85  val AP=0.97210  AUC=0.9952
      round   75  λ=0.0000  ρ=0.85  val AP=0.97937  AUC=0.9965
      round  100  λ=0.0000  ρ=0.85  val AP=0.98261  AUC=0.9970
      round  125  λ=0.0000  ρ=0.85  val AP=0.98429  AUC=0.9973
      round  150  λ=0.0000  ρ=0.85  val AP=0.98539  AUC=0.9975
      round  175  λ=0.0000  ρ=0.85  val AP=0.98599  AUC=0.9976
      round  200  λ=0.0000  ρ=0.85  val AP=0.98654  AUC=0.9978
      round  225  λ=0.0000  ρ=0.85  val AP=0.98699  AUC=0.9979
      round  250  λ=0.0000  ρ=0.85  val AP=0.98746  AUC=0.9980
      round  275  λ=0.0000  ρ=0.85  val AP=0.98803  AUC=0.9981
      round  300  λ=0.0000  ρ=0.85  val AP=0.98857  AUC=0.9982
        ΣH 監督=665.3  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9692, 0.9843]
        best_round=299  val AP=0.98857  test AP=0.97699  test AUC=0.9949  alerts=638
  [wo_signs] X_aug=(203769, 189)  operator=unsigned  λ_base=0.05  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95583  AUC=0.9921
      round   50  λ=0.0500  ρ=0.85  val AP=0.97289  AUC=0.9952
      round   75  λ=0.0500  ρ=0.85  val AP=0.97880  AUC=0.9963
      round  100  λ=0.0500  ρ=0.85  val AP=0.98089  AUC=0.9966
      round  125  λ=0.0500  ρ=0.85  val AP=0.98258  AUC=0.9970
      round  150  λ=0.0500  ρ=0.85  val AP=0.98354  AUC=0.9972
      round  175  λ=0.0500  ρ=0.85  val AP=0.98458  AUC=0.9974
      round  200  λ=0.0500  ρ=0.85  val AP=0.98573  AUC=0.9976
      round  225  λ=0.0500  ρ=0.85  val AP=0.98648  AUC=0.9978
      round  250  λ=0.0500  ρ=0.85  val AP=0.98738  AUC=0.9980
      round  275  λ=0.0500  ρ=0.85  val AP=0.98791  AUC=0.9981
      round  300  λ=0.0500  ρ=0.85  val AP=0.98832  AUC=0.9982
        ΣH 監督=851.4  拓撲=487.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9660, 0.9826]
        best_round=299  val AP=0.98832  test AP=0.97466  test AUC=0.9938  alerts=637
  [wo_mu] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95669  AUC=0.9920
      round   50  λ=0.0500  ρ=0.85  val AP=0.97326  AUC=0.9953
      round   75  λ=0.0500  ρ=0.85  val AP=0.97834  AUC=0.9963
      round  100  λ=0.0500  ρ=0.85  val AP=0.98093  AUC=0.9967
      round  125  λ=0.0500  ρ=0.85  val AP=0.98256  AUC=0.9970
      round  150  λ=0.0500  ρ=0.85  val AP=0.98396  AUC=0.9972
      round  175  λ=0.0500  ρ=0.85  val AP=0.98473  AUC=0.9974
      round  200  λ=0.0500  ρ=0.85  val AP=0.98546  AUC=0.9976
      round  225  λ=0.0500  ρ=0.85  val AP=0.98601  AUC=0.9976
      round  250  λ=0.0500  ρ=0.85  val AP=0.98669  AUC=0.9978
      round  275  λ=0.0500  ρ=0.85  val AP=0.98720  AUC=0.9979
      round  300  λ=0.0500  ρ=0.85  val AP=0.98758  AUC=0.9980
        ΣH 監督=915.1  拓撲=487.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9648, 0.9819]
        best_round=297  val AP=0.98758  test AP=0.97354  test AUC=0.9936  alerts=621
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95503  AUC=0.9921
      round   50  λ=0.0500  ρ=0.85  val AP=0.97313  AUC=0.9953
      round   75  λ=0.0500  ρ=0.85  val AP=0.97916  AUC=0.9962
      round  100  λ=0.0500  ρ=0.85  val AP=0.98086  AUC=0.9965
      round  125  λ=0.0500  ρ=0.85  val AP=0.98179  AUC=0.9966
      round  150  λ=0.0500  ρ=0.85  val AP=0.98246  AUC=0.9967
      round  175  λ=0.0500  ρ=0.85  val AP=0.98282  AUC=0.9967
      round  200  λ=0.0500  ρ=0.85  val AP=0.98355  AUC=0.9969
      round  225  λ=0.0500  ρ=0.85  val AP=0.98410  AUC=0.9970
      round  250  λ=0.0500  ρ=0.85  val AP=0.98478  AUC=0.9971
      round  275  λ=0.0500  ρ=0.85  val AP=0.98525  AUC=0.9972
      round  300  λ=0.0500  ρ=0.85  val AP=0.98559  AUC=0.9973
        ΣH 監督=810.4  拓撲=487.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9642, 0.9815]
        best_round=298  val AP=0.98559  test AP=0.97337  test AUC=0.9937  alerts=628
[3/3] 方向性驗收
      ✓ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(11944, 25)  operator=none  λ_base=0.0  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.90938  AUC=0.9901
      round   50  λ=0.0000  ρ=0.85  val AP=0.91547  AUC=0.9913
        ΣH 監督=148.7  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.83 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.8775, 0.9363]
        best_round=35  val AP=0.91523  test AP=0.89266  test AUC=0.9873  alerts=270
  [wo_laplacian] X_aug=(11944, 32)  operator=none  λ_base=0.0  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.91670  AUC=0.9910
      round   50  λ=0.0000  ρ=0.85  val AP=0.91650  AUC=0.9918
      round   75  λ=0.0000  ρ=0.85  val AP=0.94198  AUC=0.9921
        ΣH 監督=143.8  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.83 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.8865, 0.9407]
        best_round=54  val AP=0.94141  test AP=0.91806  test AUC=0.9867  alerts=264
  [wo_signs] X_aug=(11944, 32)  operator=unsigned  λ_base=0.05  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91892  AUC=0.9919
      round   50  λ=0.0500  ρ=0.85  val AP=0.91558  AUC=0.9906
        ΣH 監督=144.2  拓撲=161.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.83 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.8781, 0.9326]
        best_round=35  val AP=0.91271  test AP=0.90784  test AUC=0.9851  alerts=265
  [wo_mu] X_aug=(11944, 32)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91211  AUC=0.9909
      round   50  λ=0.0500  ρ=0.85  val AP=0.93869  AUC=0.9916
      round   75  λ=0.0500  ρ=0.85  val AP=0.93297  AUC=0.9911
        ΣH 監督=172.5  拓撲=232.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.83 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.8667, 0.9309]
        best_round=47  val AP=0.93274  test AP=0.89074  test AUC=0.9795  alerts=275
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.05  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91773  AUC=0.9917
      round   50  λ=0.0500  ρ=0.85  val AP=0.93935  AUC=0.9922
      round   75  λ=0.0500  ρ=0.85  val AP=0.93866  AUC=0.9920
        ΣH 監督=132.2  拓撲=238.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.83 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.8822, 0.9392]
        best_round=54  val AP=0.93930  test AP=0.91384  test AUC=0.9872  alerts=262
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(45954, 32)  operator=none  λ_base=0.0  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.54349  AUC=0.8605
      round   50  λ=0.0000  ρ=0.85  val AP=0.60532  AUC=0.8744
      round   75  λ=0.0000  ρ=0.85  val AP=0.63002  AUC=0.8810
      round  100  λ=0.0000  ρ=0.85  val AP=0.65084  AUC=0.8863
      round  125  λ=0.0000  ρ=0.85  val AP=0.66339  AUC=0.8910
      round  150  λ=0.0000  ρ=0.85  val AP=0.67508  AUC=0.8943
      round  175  λ=0.0000  ρ=0.85  val AP=0.68845  AUC=0.8985
      round  200  λ=0.0000  ρ=0.85  val AP=0.69529  AUC=0.9010
      round  225  λ=0.0000  ρ=0.85  val AP=0.70179  AUC=0.9036
      round  250  λ=0.0000  ρ=0.85  val AP=0.70754  AUC=0.9053
      round  275  λ=0.0000  ρ=0.85  val AP=0.71611  AUC=0.9080
      round  300  λ=0.0000  ρ=0.85  val AP=0.72071  AUC=0.9097
        ΣH 監督=1,418.5  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7131, 0.7462]
        best_round=299  val AP=0.72071  test AP=0.72994  test AUC=0.9145  alerts=2,963
  [wo_laplacian] X_aug=(45954, 39)  operator=none  λ_base=0.0  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.59024  AUC=0.8725
      round   50  λ=0.0000  ρ=0.85  val AP=0.62752  AUC=0.8852
      round   75  λ=0.0000  ρ=0.85  val AP=0.64529  AUC=0.8905
      round  100  λ=0.0000  ρ=0.85  val AP=0.66547  AUC=0.8964
      round  125  λ=0.0000  ρ=0.85  val AP=0.67779  AUC=0.9006
      round  150  λ=0.0000  ρ=0.85  val AP=0.68573  AUC=0.9029
      round  175  λ=0.0000  ρ=0.85  val AP=0.69734  AUC=0.9064
      round  200  λ=0.0000  ρ=0.85  val AP=0.70729  AUC=0.9098
      round  225  λ=0.0000  ρ=0.85  val AP=0.71597  AUC=0.9123
      round  250  λ=0.0000  ρ=0.85  val AP=0.72420  AUC=0.9147
      round  275  λ=0.0000  ρ=0.85  val AP=0.73073  AUC=0.9169
      round  300  λ=0.0000  ρ=0.85  val AP=0.73762  AUC=0.9191
        ΣH 監督=1,393.4  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7245, 0.7560]
        best_round=299  val AP=0.73762  test AP=0.74100  test AUC=0.9211  alerts=2,711
  [wo_signs] X_aug=(45954, 39)  operator=unsigned  λ_base=0.05  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59229  AUC=0.8729
      round   50  λ=0.0500  ρ=0.85  val AP=0.63692  AUC=0.8878
      round   75  λ=0.0500  ρ=0.85  val AP=0.65563  AUC=0.8939
      round  100  λ=0.0500  ρ=0.85  val AP=0.66831  AUC=0.8974
      round  125  λ=0.0500  ρ=0.85  val AP=0.68161  AUC=0.9006
      round  150  λ=0.0500  ρ=0.85  val AP=0.69042  AUC=0.9032
      round  175  λ=0.0500  ρ=0.85  val AP=0.70130  AUC=0.9068
      round  200  λ=0.0500  ρ=0.85  val AP=0.71119  AUC=0.9103
      round  225  λ=0.0500  ρ=0.85  val AP=0.71870  AUC=0.9131
      round  250  λ=0.0500  ρ=0.85  val AP=0.72622  AUC=0.9158
      round  275  λ=0.0500  ρ=0.85  val AP=0.73457  AUC=0.9186
      round  300  λ=0.0500  ρ=0.85  val AP=0.74155  AUC=0.9209
        ΣH 監督=1,518.3  拓撲=917.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7274, 0.7594]
        best_round=299  val AP=0.74155  test AP=0.74396  test AUC=0.9233  alerts=2,629
  [wo_mu] X_aug=(45954, 39)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59143  AUC=0.8722
      round   50  λ=0.0500  ρ=0.85  val AP=0.62215  AUC=0.8844
      round   75  λ=0.0500  ρ=0.85  val AP=0.64358  AUC=0.8906
      round  100  λ=0.0500  ρ=0.85  val AP=0.66772  AUC=0.8967
      round  125  λ=0.0500  ρ=0.85  val AP=0.67928  AUC=0.9005
      round  150  λ=0.0500  ρ=0.85  val AP=0.69123  AUC=0.9041
      round  175  λ=0.0500  ρ=0.85  val AP=0.70141  AUC=0.9073
      round  200  λ=0.0500  ρ=0.85  val AP=0.71280  AUC=0.9112
      round  225  λ=0.0500  ρ=0.85  val AP=0.72053  AUC=0.9134
      round  250  λ=0.0500  ρ=0.85  val AP=0.72788  AUC=0.9160
      round  275  λ=0.0500  ρ=0.85  val AP=0.73565  AUC=0.9189
      round  300  λ=0.0500  ρ=0.85  val AP=0.74189  AUC=0.9211
        ΣH 監督=1,668.8  拓撲=917.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7335, 0.7649]
        best_round=299  val AP=0.74189  test AP=0.75016  test AUC=0.9237  alerts=2,644
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.05  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59295  AUC=0.8733
      round   50  λ=0.0500  ρ=0.85  val AP=0.64103  AUC=0.8861
      round   75  λ=0.0500  ρ=0.85  val AP=0.64946  AUC=0.8876
      round  100  λ=0.0500  ρ=0.85  val AP=0.66168  AUC=0.8897
      round  125  λ=0.0500  ρ=0.85  val AP=0.67379  AUC=0.8928
      round  150  λ=0.0500  ρ=0.85  val AP=0.68362  AUC=0.8951
      round  175  λ=0.0500  ρ=0.85  val AP=0.69762  AUC=0.8988
      round  200  λ=0.0500  ρ=0.85  val AP=0.70663  AUC=0.9013
      round  225  λ=0.0500  ρ=0.85  val AP=0.71184  AUC=0.9025
      round  250  λ=0.0500  ρ=0.85  val AP=0.71784  AUC=0.9044
      round  275  λ=0.0500  ρ=0.85  val AP=0.72278  AUC=0.9060
      round  300  λ=0.0500  ρ=0.85  val AP=0.72908  AUC=0.9079
        ΣH 監督=1,274.9  拓撲=917.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7176, 0.7482]
        best_round=299  val AP=0.72908  test AP=0.73408  test AUC=0.9135  alerts=2,661
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/yelpchi/random/training_report.json

BASE="--dataset dgraphfin --protocol oot --arm full --num-rounds 300"

python -m model.run_train --dataset dgraphfin --protocol oot --arm full --num-rounds 300 --base-lambda 0.005 --lambda-hess-scale 1.0 \
    --out-root data/phase45/step5_both          # 力 + 阻尼（現況）
python -m model.run_train --dataset dgraphfin --protocol oot --arm full --num-rounds 300 --base-lambda 0.005 --lambda-hess-scale 0.0 \
    --out-root data/phase45/step5_force_only    # 只有力
python -m model.run_train --dataset dgraphfin --protocol oot --arm full --num-rounds 300 --base-lambda 0.0 --lambda-hess-absolute 0.005 \
    --out-root data/phase45/step5_damping_only  # 只有阻尼

for lam in 0 0.001 0.002 0.005 0.01 0.02 0.05 0.1; do
  python -m model.run_train --dataset dgraphfin --protocol random --arm full \
      --base-lambda $lam --num-rounds 300 --out-root data/phase45/step6_lam$lam
done

# 步驟 1：診斷，不改任何參數

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python -c "import json;r=json.load(open('data/phase45/step1/dgraphfin/oot/training_report.json'));\
print(json.dumps(r['arms']['vanilla']['trainer']['objective']['hessian_health'],ensure_ascii=False,indent=2))"
{
  "rounds": 20,
  "median_negative_raw_fraction": 0.011341326694422367,
  "median_sum_raw": -0.14629178214271266,
  "median_sum_supervised": -0.14629178214271266,
  "median_sum_topological": 0.0,
  "median_sum_final": 7.599640000000001,
  "min_sum_final": 7.599640000000001,
  "hessian_mode": "floor",
  "lambda_hessian_scale": 1.0,
  "lambda_hessian_absolute": null,
  "interpretation": "ΣH 是 Newton 分母的總量。min_child_weight 要求每個子節點的 Hessian 總和達標，因此 ΣH < 2 × min_child_weight 時任何分裂都不合法，每棵樹退化為單一葉子、預測恆為常數、ROC-AUC 永遠是 0.5。median_sum_topological 遠大於 median_sum_supervised 時，Newton 分母幾乎完全由圖提供 —— 此時『拓撲增益』有一部分是『圖讓樹得以分裂』，而不是拓撲先驗本身的貢獻。"
}

# 步驟 2：只放寬 min_child_weight

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for mcw in 5 1 0.1; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm vanilla \
      --num-rounds 200 --min-child-weight $mcw --out-root data/phase45/step2_mcw$mcw
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        ΣH 監督=-0.1  拓撲=0.0  負曲率比例=0.011  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
[3/3] 方向性驗收
      ! _degenerate_arms: 以下 arm 未學到任何鑑別力，其數字不得進入比較表
        → ['vanilla']
      ! signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ! laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step2_mcw5/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01495  AUC=0.5651
      round   50  λ=0.0000  ρ=0.85  val AP=0.01474  AUC=0.5612
        ΣH 監督=16,262.7  拓撲=0.0  負曲率比例=0.002  （min_child_weight=1，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0136, 0.0149]
        best_round=0  val AP=0.01469  test AP=0.01429  test AUC=0.5354  alerts=97,292
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step2_mcw1/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01061  AUC=0.3880
      round   50  λ=0.0000  ρ=0.85  val AP=0.01078  AUC=0.3806
      round   75  λ=0.0000  ρ=0.85  val AP=0.02238  AUC=0.6743
      round  100  λ=0.0000  ρ=0.85  val AP=0.02580  AUC=0.6971
      round  125  λ=0.0000  ρ=0.85  val AP=0.02642  AUC=0.7005
      round  150  λ=0.0000  ρ=0.85  val AP=0.02612  AUC=0.6999
        ΣH 監督=24,160.8  拓撲=0.0  負曲率比例=0.003  （min_child_weight=0.1，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0240, 0.0269]
        best_round=120  val AP=0.02604  test AP=0.02543  test AUC=0.6784  alerts=36,734
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step2_mcw0.1/dgraphfin/oot/training_report.json

# 步驟 3：只換 hessian_mode

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for mode in floor focal_curvature abs; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm vanilla \
      --num-rounds 200 --hessian-mode $mode --out-root data/phase45/step3_$mode
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        ΣH 監督=-0.1  拓撲=0.0  負曲率比例=0.011  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
[3/3] 方向性驗收
      ! _degenerate_arms: 以下 arm 未學到任何鑑別力，其數字不得進入比較表
        → ['vanilla']
      ! signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ! laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step3_floor/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.02823  AUC=0.7236
      round   50  λ=0.0000  ρ=0.85  val AP=0.02805  AUC=0.7229
        ΣH 監督=7,411.4  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0251, 0.0283]
        best_round=7  val AP=0.02794  test AP=0.02670  test AUC=0.7057  alerts=25,328
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step3_focal_curvature/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.02841  AUC=0.7229
      round   50  λ=0.0000  ρ=0.85  val AP=0.02803  AUC=0.7217
        ΣH 監督=7,077.3  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0251, 0.0283]
        best_round=7  val AP=0.02796  test AP=0.02675  test AUC=0.7054  alerts=25,598
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step3_abs/dgraphfin/oot/training_report.json

# 步驟 4：只改 focal_gamma —— 關鍵否定實驗

for g in 2.0 1.0 0.0; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm vanilla \
      --num-rounds 200 --focal-gamma $g --out-root data/phase45/step4_g$g
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        ΣH 監督=-0.1  拓撲=0.0  負曲率比例=0.011  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
[3/3] 方向性驗收
      ! _degenerate_arms: 以下 arm 未學到任何鑑別力，其數字不得進入比較表
        → ['vanilla']
      ! signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ! laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step4_g2.0/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.02865  AUC=0.7252
      round   50  λ=0.0000  ρ=0.85  val AP=0.02811  AUC=0.7231
        ΣH 監督=7,026.2  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0253, 0.0285]
        best_round=13  val AP=0.02790  test AP=0.02688  test AUC=0.7072  alerts=25,006
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step4_g1.0/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.02818  AUC=0.7226
      round   50  λ=0.0000  ρ=0.85  val AP=0.02788  AUC=0.7221
        ΣH 監督=4,032.1  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0250, 0.0281]
        best_round=5  val AP=0.02779  test AP=0.02657  test AUC=0.7054  alerts=27,207
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step4_g0.0/dgraphfin/oot/training_report.json

====

# 步驟 6.1：修正後重跑 λ 掃描

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lam in 0 0.001 0.002 0.005 0.01 0.02 0.05 0.1; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm full \
      --base-lambda $lam --num-rounds 300 --out-root data/phase45/step6_lam$lam
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        ΣH 監督=-0.1  拓撲=0.0  負曲率比例=0.011  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
[3/3] 方向性驗收
      ! _degenerate_arms: 以下 arm 未學到任何鑑別力，其數字不得進入比較表
        → ['full']
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ! laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ! corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.001  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0007  ρ=0.85  val AP=0.01053  AUC=0.3825
        ΣH 監督=10,958.1  拓撲=48.3  負曲率比例=0.011  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0194, 0.0225]
        best_round=30  val AP=0.01884  test AP=0.02028  test AUC=0.5184  alerts=17,040
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.001/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.002  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0013  ρ=0.85  val AP=0.01038  AUC=0.3801
        ΣH 監督=1,232.0  拓撲=96.5  負曲率比例=0.011  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0103, 0.0112]
        best_round=30  val AP=0.01035  test AP=0.01070  test AUC=0.3858  alerts=152,485
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.002/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0033  ρ=0.85  val AP=0.02343  AUC=0.7200
      round   75  λ=0.0050  ρ=0.85  val AP=0.03134  AUC=0.7629
      round  100  λ=0.0050  ρ=0.85  val AP=0.03707  AUC=0.7780
      round  125  λ=0.0050  ρ=0.85  val AP=0.03853  AUC=0.7814
      round  150  λ=0.0050  ρ=0.85  val AP=0.03980  AUC=0.7834
      round  175  λ=0.0050  ρ=0.85  val AP=0.03984  AUC=0.7837
      round  200  λ=0.0050  ρ=0.85  val AP=0.04021  AUC=0.7841
      round  225  λ=0.0050  ρ=0.85  val AP=0.04000  AUC=0.7839
        ΣH 監督=20,208.8  拓撲=1,206.7  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0368, 0.0418]
        best_round=188  val AP=0.03996  test AP=0.03911  test AUC=0.7647  alerts=22,025
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.005/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.01  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0067  ρ=0.85  val AP=0.02678  AUC=0.7317
      round   75  λ=0.0100  ρ=0.85  val AP=0.03016  AUC=0.7348
      round  100  λ=0.0100  ρ=0.85  val AP=0.03097  AUC=0.7347
      round  125  λ=0.0100  ρ=0.85  val AP=0.03175  AUC=0.7358
      round  150  λ=0.0100  ρ=0.85  val AP=0.03184  AUC=0.7357
      round  175  λ=0.0100  ρ=0.85  val AP=0.03357  AUC=0.7419
      round  200  λ=0.0100  ρ=0.85  val AP=0.03463  AUC=0.7494
      round  225  λ=0.0100  ρ=0.85  val AP=0.03551  AUC=0.7560
      round  250  λ=0.0100  ρ=0.85  val AP=0.03601  AUC=0.7611
      round  275  λ=0.0100  ρ=0.85  val AP=0.03641  AUC=0.7635
      round  300  λ=0.0100  ρ=0.85  val AP=0.03682  AUC=0.7643
        ΣH 監督=13,606.5  拓撲=2,413.3  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0346, 0.0394]
        best_round=299  val AP=0.03682  test AP=0.03658  test AUC=0.7457  alerts=20,113
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.01/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.02  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0133  ρ=0.85  val AP=0.03181  AUC=0.7368
      round   75  λ=0.0200  ρ=0.85  val AP=0.03199  AUC=0.7304
      round  100  λ=0.0200  ρ=0.85  val AP=0.03335  AUC=0.7346
      round  125  λ=0.0200  ρ=0.85  val AP=0.03417  AUC=0.7392
      round  150  λ=0.0200  ρ=0.85  val AP=0.03488  AUC=0.7423
      round  175  λ=0.0200  ρ=0.85  val AP=0.03501  AUC=0.7441
      round  200  λ=0.0200  ρ=0.85  val AP=0.03534  AUC=0.7453
      round  225  λ=0.0200  ρ=0.85  val AP=0.03592  AUC=0.7463
      round  250  λ=0.0200  ρ=0.85  val AP=0.03590  AUC=0.7463
        ΣH 監督=8,188.1  拓撲=4,826.6  負曲率比例=0.001  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0321, 0.0368]
        best_round=231  val AP=0.03575  test AP=0.03426  test AUC=0.7253  alerts=16,317
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.02/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03201  AUC=0.7357
      round   75  λ=0.0500  ρ=0.85  val AP=0.03112  AUC=0.7247
        ΣH 監督=1,821.0  拓撲=5,631.1  負曲率比例=0.005  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0308, 0.0355]
        best_round=46  val AP=0.03087  test AP=0.03296  test AUC=0.7173  alerts=12,964
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.05/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.1  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0667  ρ=0.85  val AP=0.03024  AUC=0.7270
      round   75  λ=0.1000  ρ=0.85  val AP=0.02914  AUC=0.7113
        ΣH 監督=447.7  拓撲=8,446.6  負曲率比例=0.008  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        [注意] 拓撲曲率是監督曲率的 19 倍：Newton 分母幾乎完全由圖提供，『拓撲增益』有一部分是『圖讓樹得以分裂』。
        bootstrap AP 95% CI = [0.0288, 0.0332]
        best_round=39  val AP=0.02894  test AP=0.03081  test AUC=0.7067  alerts=16,651
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.1/dgraphfin/oot/training_report.json

====

# 步驟 6.2：修正後重跑 λ 掃描

for g in 2.0 1.0 0.0; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm vanilla \
      --num-rounds 200 --focal-gamma $g --out-root data/phase45/step4_g$g
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        ΣH 監督=-0.1  拓撲=0.0  負曲率比例=0.011  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
[3/3] 方向性驗收
      ! _degenerate_arms: 以下 arm 未學到任何鑑別力，其數字不得進入比較表
        → ['vanilla']
      ! signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ! laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step4_g2.0/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.02865  AUC=0.7252
      round   50  λ=0.0000  ρ=0.85  val AP=0.02811  AUC=0.7231
        ΣH 監督=7,026.2  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0253, 0.0285]
        best_round=13  val AP=0.02790  test AP=0.02688  test AUC=0.7072  alerts=25,006
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step4_g1.0/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.02818  AUC=0.7226
      round   50  λ=0.0000  ρ=0.85  val AP=0.02788  AUC=0.7221
        ΣH 監督=4,032.1  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0250, 0.0281]
        best_round=5  val AP=0.02779  test AP=0.02657  test AUC=0.7054  alerts=27,207
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step4_g0.0/dgraphfin/oot/training_report.json
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ BASE="--dataset dgraphfin --protocol oot --arm full --num-rounds 300 <FIX>"
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python -m model.run_train $BASE --base-lambda 0.005 --lambda-hess-scale 1.0 \
    --out-root data/phase45/step5_both          # 力 + 阻尼（現況）
usage: run_train.py [-h] --dataset DATASET [--protocol {oot,random}] [--arm {vanilla,wo_laplacian,wo_signs,wo_mu,full,all}] [--config-dir CONFIG_DIR]
                    [--processed-root PROCESSED_ROOT] [--graph-root GRAPH_ROOT] [--out-root OUT_ROOT] [--backend {xgboost,stump}] [--num-rounds NUM_ROUNDS]
                    [--early-stopping-rounds EARLY_STOPPING_ROUNDS] [--seed SEED] [--base-lambda BASE_LAMBDA] [--cold-rounds COLD_ROUNDS] [--ramp-rounds RAMP_ROUNDS]
                    [--lambda-hess-scale LAMBDA_HESS_SCALE] [--min-child-weight MIN_CHILD_WEIGHT] [--focal-gamma FOCAL_GAMMA] [--focal-alpha FOCAL_ALPHA]
                    [--learning-rate LEARNING_RATE] [--max-depth MAX_DEPTH] [--lambda-hess-absolute LAMBDA_HESS_ABSOLUTE] [--hessian-mode {floor,focal_curvature,abs}]
                    [--nnz-gate NNZ_GATE] [--verify-derivatives] [--dry-run] [--strict]
run_train.py: error: unrecognized arguments: <FIX>
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ BASE="--dataset dgraphfin --protocol oot --arm full --num-rounds 300 <FIX>"

python -m model.run_train $BASE --base-lambda 0.005 --lambda-hess-scale 1.0 \
    --out-root data/phase45/step5_both          # 力 + 阻尼（現況）
python -m model.run_train $BASE --base-lambda 0.005 --lambda-hess-scale 0.0 \
    --out-root data/phase45/step5_force_only    # 只有力
python -m model.run_train $BASE --base-lambda 0.0 --lambda-hess-absolute 0.005 \
    --out-root data/phase45/step5_damping_only  # 只有阻尼
usage: run_train.py [-h] --dataset DATASET [--protocol {oot,random}] [--arm {vanilla,wo_laplacian,wo_signs,wo_mu,full,all}] [--config-dir CONFIG_DIR]
                    [--processed-root PROCESSED_ROOT] [--graph-root GRAPH_ROOT] [--out-root OUT_ROOT] [--backend {xgboost,stump}] [--num-rounds NUM_ROUNDS]
                    [--early-stopping-rounds EARLY_STOPPING_ROUNDS] [--seed SEED] [--base-lambda BASE_LAMBDA] [--cold-rounds COLD_ROUNDS] [--ramp-rounds RAMP_ROUNDS]
                    [--lambda-hess-scale LAMBDA_HESS_SCALE] [--min-child-weight MIN_CHILD_WEIGHT] [--focal-gamma FOCAL_GAMMA] [--focal-alpha FOCAL_ALPHA]
                    [--learning-rate LEARNING_RATE] [--max-depth MAX_DEPTH] [--lambda-hess-absolute LAMBDA_HESS_ABSOLUTE] [--hessian-mode {floor,focal_curvature,abs}]
                    [--nnz-gate NNZ_GATE] [--verify-derivatives] [--dry-run] [--strict]
run_train.py: error: unrecognized arguments: <FIX>
usage: run_train.py [-h] --dataset DATASET [--protocol {oot,random}] [--arm {vanilla,wo_laplacian,wo_signs,wo_mu,full,all}] [--config-dir CONFIG_DIR]
                    [--processed-root PROCESSED_ROOT] [--graph-root GRAPH_ROOT] [--out-root OUT_ROOT] [--backend {xgboost,stump}] [--num-rounds NUM_ROUNDS]
                    [--early-stopping-rounds EARLY_STOPPING_ROUNDS] [--seed SEED] [--base-lambda BASE_LAMBDA] [--cold-rounds COLD_ROUNDS] [--ramp-rounds RAMP_ROUNDS]
                    [--lambda-hess-scale LAMBDA_HESS_SCALE] [--min-child-weight MIN_CHILD_WEIGHT] [--focal-gamma FOCAL_GAMMA] [--focal-alpha FOCAL_ALPHA]
                    [--learning-rate LEARNING_RATE] [--max-depth MAX_DEPTH] [--lambda-hess-absolute LAMBDA_HESS_ABSOLUTE] [--hessian-mode {floor,focal_curvature,abs}]
                    [--nnz-gate NNZ_GATE] [--verify-derivatives] [--dry-run] [--strict]
run_train.py: error: unrecognized arguments: <FIX>
usage: run_train.py [-h] --dataset DATASET [--protocol {oot,random}] [--arm {vanilla,wo_laplacian,wo_signs,wo_mu,full,all}] [--config-dir CONFIG_DIR]
                    [--processed-root PROCESSED_ROOT] [--graph-root GRAPH_ROOT] [--out-root OUT_ROOT] [--backend {xgboost,stump}] [--num-rounds NUM_ROUNDS]
                    [--early-stopping-rounds EARLY_STOPPING_ROUNDS] [--seed SEED] [--base-lambda BASE_LAMBDA] [--cold-rounds COLD_ROUNDS] [--ramp-rounds RAMP_ROUNDS]
                    [--lambda-hess-scale LAMBDA_HESS_SCALE] [--min-child-weight MIN_CHILD_WEIGHT] [--focal-gamma FOCAL_GAMMA] [--focal-alpha FOCAL_ALPHA]
                    [--learning-rate LEARNING_RATE] [--max-depth MAX_DEPTH] [--lambda-hess-absolute LAMBDA_HESS_ABSOLUTE] [--hessian-mode {floor,focal_curvature,abs}]
                    [--nnz-gate NNZ_GATE] [--verify-derivatives] [--dry-run] [--strict]
run_train.py: error: unrecognized arguments: <FIX>
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ BASE="--dataset dgraphfin --protocol oot --arm full --num-rounds 300 <FIX>"

python -m model.run_train $BASE --base-lambda 0.005 --lambda-hess-scale 1.0 \
    --out-root data/phase45/step5_both     
usage: run_train.py [-h] --dataset DATASET [--protocol {oot,random}] [--arm {vanilla,wo_laplacian,wo_signs,wo_mu,full,all}] [--config-dir CONFIG_DIR]
                    [--processed-root PROCESSED_ROOT] [--graph-root GRAPH_ROOT] [--out-root OUT_ROOT] [--backend {xgboost,stump}] [--num-rounds NUM_ROUNDS]
                    [--early-stopping-rounds EARLY_STOPPING_ROUNDS] [--seed SEED] [--base-lambda BASE_LAMBDA] [--cold-rounds COLD_ROUNDS] [--ramp-rounds RAMP_ROUNDS]
                    [--lambda-hess-scale LAMBDA_HESS_SCALE] [--min-child-weight MIN_CHILD_WEIGHT] [--focal-gamma FOCAL_GAMMA] [--focal-alpha FOCAL_ALPHA]
                    [--learning-rate LEARNING_RATE] [--max-depth MAX_DEPTH] [--lambda-hess-absolute LAMBDA_HESS_ABSOLUTE] [--hessian-mode {floor,focal_curvature,abs}]
                    [--nnz-gate NNZ_GATE] [--verify-derivatives] [--dry-run] [--strict]
run_train.py: error: unrecognized arguments: <FIX>
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python -m model.run_train --dataset dgraphfin --protocol oot --arm full --num-rounds 300 --base-lambda 0.005 --lambda-hess-scale 1.0 \
    --out-root data/phase45/step5_both          # 力 + 阻尼（現況）
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0033  ρ=0.85  val AP=0.02343  AUC=0.7200
      round   75  λ=0.0050  ρ=0.85  val AP=0.03134  AUC=0.7629
      round  100  λ=0.0050  ρ=0.85  val AP=0.03707  AUC=0.7780
      round  125  λ=0.0050  ρ=0.85  val AP=0.03853  AUC=0.7814
      round  150  λ=0.0050  ρ=0.85  val AP=0.03980  AUC=0.7834
      round  175  λ=0.0050  ρ=0.85  val AP=0.03984  AUC=0.7837
      round  200  λ=0.0050  ρ=0.85  val AP=0.04021  AUC=0.7841
      round  225  λ=0.0050  ρ=0.85  val AP=0.04000  AUC=0.7839
        ΣH 監督=20,208.8  拓撲=1,206.7  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0368, 0.0418]
        best_round=188  val AP=0.03996  test AP=0.03911  test AUC=0.7647  alerts=22,025
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step5_both/dgraphfin/oot/training_report.json
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lam in 0 0.001 0.002 0.005 0.01 0.02 0.05 0.1; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm full \
      --base-lambda $lam <FIX> --out-root data/phase45/step6_lam$lam
done
-bash: FIX: No such file or directory
-bash: FIX: No such file or directory
-bash: FIX: No such file or directory
-bash: FIX: No such file or directory
-bash: FIX: No such file or directory
-bash: FIX: No such file or directory
-bash: FIX: No such file or directory
-bash: FIX: No such file or directory
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$   python -m model.run_train --dataset dgraphfin --protocol oot --arm full \
      --base-lambda $lam --num-rounds 300 --out-root data/phase45/step6_lam$lam
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.1  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0667  ρ=0.85  val AP=0.03024  AUC=0.7270
      round   75  λ=0.1000  ρ=0.85  val AP=0.02914  AUC=0.7113
        ΣH 監督=447.7  拓撲=8,446.6  負曲率比例=0.008  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        [注意] 拓撲曲率是監督曲率的 19 倍：Newton 分母幾乎完全由圖提供，『拓撲增益』有一部分是『圖讓樹得以分裂』。
        bootstrap AP 95% CI = [0.0288, 0.0332]
        best_round=39  val AP=0.02894  test AP=0.03081  test AUC=0.7067  alerts=16,651
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.1/dgraphfin/oot/training_report.json
-bash: syntax error near unexpected token `done'
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lam in 0 0.001 0.002 0.005 0.01 0.02 0.05 0.1; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm full \
      --base-lambda $lam --num-rounds 300 --out-root data/phase45/step6_lam$lam
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        ΣH 監督=-0.1  拓撲=0.0  負曲率比例=0.011  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
[3/3] 方向性驗收
      ! _degenerate_arms: 以下 arm 未學到任何鑑別力，其數字不得進入比較表
        → ['full']
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ! laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ! corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.001  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0007  ρ=0.85  val AP=0.01053  AUC=0.3825
        ΣH 監督=10,958.1  拓撲=48.3  負曲率比例=0.011  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0194, 0.0225]
        best_round=30  val AP=0.01884  test AP=0.02028  test AUC=0.5184  alerts=17,040
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.001/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.002  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0013  ρ=0.85  val AP=0.01038  AUC=0.3801
        ΣH 監督=1,232.0  拓撲=96.5  負曲率比例=0.011  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0103, 0.0112]
        best_round=30  val AP=0.01035  test AP=0.01070  test AUC=0.3858  alerts=152,485
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.002/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0033  ρ=0.85  val AP=0.02343  AUC=0.7200
      round   75  λ=0.0050  ρ=0.85  val AP=0.03134  AUC=0.7629
      round  100  λ=0.0050  ρ=0.85  val AP=0.03707  AUC=0.7780
      round  125  λ=0.0050  ρ=0.85  val AP=0.03853  AUC=0.7814
      round  150  λ=0.0050  ρ=0.85  val AP=0.03980  AUC=0.7834
      round  175  λ=0.0050  ρ=0.85  val AP=0.03984  AUC=0.7837
      round  200  λ=0.0050  ρ=0.85  val AP=0.04021  AUC=0.7841
      round  225  λ=0.0050  ρ=0.85  val AP=0.04000  AUC=0.7839
        ΣH 監督=20,208.8  拓撲=1,206.7  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0368, 0.0418]
        best_round=188  val AP=0.03996  test AP=0.03911  test AUC=0.7647  alerts=22,025
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.005/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.01  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0067  ρ=0.85  val AP=0.02678  AUC=0.7317
      round   75  λ=0.0100  ρ=0.85  val AP=0.03016  AUC=0.7348
      round  100  λ=0.0100  ρ=0.85  val AP=0.03097  AUC=0.7347
      round  125  λ=0.0100  ρ=0.85  val AP=0.03175  AUC=0.7358
      round  150  λ=0.0100  ρ=0.85  val AP=0.03184  AUC=0.7357
      round  175  λ=0.0100  ρ=0.85  val AP=0.03357  AUC=0.7419
      round  200  λ=0.0100  ρ=0.85  val AP=0.03463  AUC=0.7494
      round  225  λ=0.0100  ρ=0.85  val AP=0.03551  AUC=0.7560
      round  250  λ=0.0100  ρ=0.85  val AP=0.03601  AUC=0.7611
      round  275  λ=0.0100  ρ=0.85  val AP=0.03641  AUC=0.7635
      round  300  λ=0.0100  ρ=0.85  val AP=0.03682  AUC=0.7643
        ΣH 監督=13,606.5  拓撲=2,413.3  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0346, 0.0394]
        best_round=299  val AP=0.03682  test AP=0.03658  test AUC=0.7457  alerts=20,113
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.01/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.02  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0133  ρ=0.85  val AP=0.03181  AUC=0.7368
      round   75  λ=0.0200  ρ=0.85  val AP=0.03199  AUC=0.7304
      round  100  λ=0.0200  ρ=0.85  val AP=0.03335  AUC=0.7346
      round  125  λ=0.0200  ρ=0.85  val AP=0.03417  AUC=0.7392
      round  150  λ=0.0200  ρ=0.85  val AP=0.03488  AUC=0.7423
      round  175  λ=0.0200  ρ=0.85  val AP=0.03501  AUC=0.7441
      round  200  λ=0.0200  ρ=0.85  val AP=0.03534  AUC=0.7453
      round  225  λ=0.0200  ρ=0.85  val AP=0.03592  AUC=0.7463
      round  250  λ=0.0200  ρ=0.85  val AP=0.03590  AUC=0.7463
        ΣH 監督=8,188.1  拓撲=4,826.6  負曲率比例=0.001  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0321, 0.0368]
        best_round=231  val AP=0.03575  test AP=0.03426  test AUC=0.7253  alerts=16,317
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.02/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03201  AUC=0.7357
      round   75  λ=0.0500  ρ=0.85  val AP=0.03112  AUC=0.7247
        ΣH 監督=1,821.0  拓撲=5,631.1  負曲率比例=0.005  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0308, 0.0355]
        best_round=46  val AP=0.03087  test AP=0.03296  test AUC=0.7173  alerts=12,964
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.05/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.1  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0667  ρ=0.85  val AP=0.03024  AUC=0.7270
      round   75  λ=0.1000  ρ=0.85  val AP=0.02914  AUC=0.7113
        ΣH 監督=447.7  拓撲=8,446.6  負曲率比例=0.008  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        [注意] 拓撲曲率是監督曲率的 19 倍：Newton 分母幾乎完全由圖提供，『拓撲增益』有一部分是『圖讓樹得以分裂』。
        bootstrap AP 95% CI = [0.0288, 0.0332]
        best_round=39  val AP=0.02894  test AP=0.03081  test AUC=0.7067  alerts=16,651
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.1/dgraphfin/oot/training_report.json
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ ^C
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lam in 0 0.001 0.002 0.005 0.01 0.02 0.05 0.1; do
  python -m model.run_train --dataset dgraphfin --protocol random --arm full \
      --base-lambda $lam --num-rounds 300 --out-root data/phase45/step6_lam$lam
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.0  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.03469  AUC=0.7653
      round   75  λ=0.0000  ρ=0.85  val AP=0.03581  AUC=0.7706
      round  100  λ=0.0000  ρ=0.85  val AP=0.03658  AUC=0.7728
      round  125  λ=0.0000  ρ=0.85  val AP=0.03708  AUC=0.7740
      round  150  λ=0.0000  ρ=0.85  val AP=0.03762  AUC=0.7754
      round  175  λ=0.0000  ρ=0.85  val AP=0.03824  AUC=0.7766
      round  200  λ=0.0000  ρ=0.85  val AP=0.03903  AUC=0.7775
      round  225  λ=0.0000  ρ=0.85  val AP=0.03948  AUC=0.7781
      round  250  λ=0.0000  ρ=0.85  val AP=0.03975  AUC=0.7783
      round  275  λ=0.0000  ρ=0.85  val AP=0.04002  AUC=0.7787
      round  300  λ=0.0000  ρ=0.85  val AP=0.04017  AUC=0.7790
        ΣH 監督=17,098.6  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0363, 0.0426]
        best_round=297  val AP=0.04017  test AP=0.03911  test AUC=0.7765  alerts=12,476
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.001  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0007  ρ=0.85  val AP=0.03494  AUC=0.7658
      round   75  λ=0.0010  ρ=0.85  val AP=0.03556  AUC=0.7701
      round  100  λ=0.0010  ρ=0.85  val AP=0.03614  AUC=0.7717
      round  125  λ=0.0010  ρ=0.85  val AP=0.03660  AUC=0.7729
      round  150  λ=0.0010  ρ=0.85  val AP=0.03749  AUC=0.7744
      round  175  λ=0.0010  ρ=0.85  val AP=0.03813  AUC=0.7756
      round  200  λ=0.0010  ρ=0.85  val AP=0.03880  AUC=0.7765
      round  225  λ=0.0010  ρ=0.85  val AP=0.03919  AUC=0.7772
      round  250  λ=0.0010  ρ=0.85  val AP=0.03969  AUC=0.7776
      round  275  λ=0.0010  ρ=0.85  val AP=0.03991  AUC=0.7780
      round  300  λ=0.0010  ρ=0.85  val AP=0.04008  AUC=0.7783
        ΣH 監督=16,502.4  拓撲=390.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0363, 0.0426]
        best_round=298  val AP=0.04008  test AP=0.03907  test AUC=0.7736  alerts=10,967
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.001/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.002  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0013  ρ=0.85  val AP=0.03490  AUC=0.7657
      round   75  λ=0.0020  ρ=0.85  val AP=0.03520  AUC=0.7685
      round  100  λ=0.0020  ρ=0.85  val AP=0.03593  AUC=0.7699
      round  125  λ=0.0020  ρ=0.85  val AP=0.03632  AUC=0.7711
      round  150  λ=0.0020  ρ=0.85  val AP=0.03713  AUC=0.7723
      round  175  λ=0.0020  ρ=0.85  val AP=0.03779  AUC=0.7737
      round  200  λ=0.0020  ρ=0.85  val AP=0.03835  AUC=0.7746
      round  225  λ=0.0020  ρ=0.85  val AP=0.03892  AUC=0.7754
      round  250  λ=0.0020  ρ=0.85  val AP=0.03934  AUC=0.7759
      round  275  λ=0.0020  ρ=0.85  val AP=0.03964  AUC=0.7763
      round  300  λ=0.0020  ρ=0.85  val AP=0.03972  AUC=0.7766
        ΣH 監督=16,044.2  拓撲=781.5  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0359, 0.0424]
        best_round=294  val AP=0.03972  test AP=0.03877  test AUC=0.7699  alerts=9,664
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.002/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0033  ρ=0.85  val AP=0.03467  AUC=0.7635
      round   75  λ=0.0050  ρ=0.85  val AP=0.03456  AUC=0.7630
        ΣH 監督=18,034.4  拓撲=879.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0316, 0.0359]
        best_round=45  val AP=0.03443  test AP=0.03333  test AUC=0.7551  alerts=13,331
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.005/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.01  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0067  ρ=0.85  val AP=0.03413  AUC=0.7617
      round   75  λ=0.0100  ρ=0.85  val AP=0.03325  AUC=0.7546
        ΣH 監督=17,119.5  拓撲=2,149.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0306, 0.0351]
        best_round=51  val AP=0.03328  test AP=0.03246  test AUC=0.7412  alerts=22,274
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.01/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.02  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0133  ρ=0.85  val AP=0.03300  AUC=0.7567
        ΣH 監督=16,882.0  拓撲=1,953.9  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0296, 0.0339]
        best_round=33  val AP=0.03226  test AP=0.03133  test AUC=0.7331  alerts=22,724
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.02/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03197  AUC=0.7496
        ΣH 監督=15,503.0  拓撲=4,559.0  負曲率比例=0.001  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0291, 0.0335]
        best_round=32  val AP=0.03115  test AP=0.03066  test AUC=0.7165  alerts=26,693
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.05/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.1  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0667  ρ=0.85  val AP=0.03151  AUC=0.7424
        ΣH 監督=14,299.8  拓撲=7,815.4  負曲率比例=0.001  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0284, 0.0327]
        best_round=30  val AP=0.03062  test AP=0.02996  test AUC=0.7078  alerts=19,637
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.1/dgraphfin/random/training_report.json

====

# 步驟 6.3：修正後重跑 λ 掃描

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$   python -m model.run_train --dataset dgraphfin --protocol oot --arm full \
      --base-lambda $lam --num-rounds 300 --out-root data/phase45/step6_lam$lam
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.1  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0667  ρ=0.85  val AP=0.03024  AUC=0.7270
      round   75  λ=0.1000  ρ=0.85  val AP=0.02914  AUC=0.7113
        ΣH 監督=447.7  拓撲=8,446.6  負曲率比例=0.008  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        [注意] 拓撲曲率是監督曲率的 19 倍：Newton 分母幾乎完全由圖提供，『拓撲增益』有一部分是『圖讓樹得以分裂』。
        bootstrap AP 95% CI = [0.0288, 0.0332]
        best_round=39  val AP=0.02894  test AP=0.03081  test AUC=0.7067  alerts=16,651
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.1/dgraphfin/oot/training_report.json
-bash: syntax error near unexpected token `done'
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lam in 0 0.001 0.002 0.005 0.01 0.02 0.05 0.1; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm full \
      --base-lambda $lam --num-rounds 300 --out-root data/phase45/step6_lam$lam
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        ΣH 監督=-0.1  拓撲=0.0  負曲率比例=0.011  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
[3/3] 方向性驗收
      ! _degenerate_arms: 以下 arm 未學到任何鑑別力，其數字不得進入比較表
        → ['full']
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ! laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ! corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.001  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0007  ρ=0.85  val AP=0.01053  AUC=0.3825
        ΣH 監督=10,958.1  拓撲=48.3  負曲率比例=0.011  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0194, 0.0225]
        best_round=30  val AP=0.01884  test AP=0.02028  test AUC=0.5184  alerts=17,040
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.001/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.002  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0013  ρ=0.85  val AP=0.01038  AUC=0.3801
        ΣH 監督=1,232.0  拓撲=96.5  負曲率比例=0.011  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0103, 0.0112]
        best_round=30  val AP=0.01035  test AP=0.01070  test AUC=0.3858  alerts=152,485
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.002/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0033  ρ=0.85  val AP=0.02343  AUC=0.7200
      round   75  λ=0.0050  ρ=0.85  val AP=0.03134  AUC=0.7629
      round  100  λ=0.0050  ρ=0.85  val AP=0.03707  AUC=0.7780
      round  125  λ=0.0050  ρ=0.85  val AP=0.03853  AUC=0.7814
      round  150  λ=0.0050  ρ=0.85  val AP=0.03980  AUC=0.7834
      round  175  λ=0.0050  ρ=0.85  val AP=0.03984  AUC=0.7837
      round  200  λ=0.0050  ρ=0.85  val AP=0.04021  AUC=0.7841
      round  225  λ=0.0050  ρ=0.85  val AP=0.04000  AUC=0.7839
        ΣH 監督=20,208.8  拓撲=1,206.7  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0368, 0.0418]
        best_round=188  val AP=0.03996  test AP=0.03911  test AUC=0.7647  alerts=22,025
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.005/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.01  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0067  ρ=0.85  val AP=0.02678  AUC=0.7317
      round   75  λ=0.0100  ρ=0.85  val AP=0.03016  AUC=0.7348
      round  100  λ=0.0100  ρ=0.85  val AP=0.03097  AUC=0.7347
      round  125  λ=0.0100  ρ=0.85  val AP=0.03175  AUC=0.7358
      round  150  λ=0.0100  ρ=0.85  val AP=0.03184  AUC=0.7357
      round  175  λ=0.0100  ρ=0.85  val AP=0.03357  AUC=0.7419
      round  200  λ=0.0100  ρ=0.85  val AP=0.03463  AUC=0.7494
      round  225  λ=0.0100  ρ=0.85  val AP=0.03551  AUC=0.7560
      round  250  λ=0.0100  ρ=0.85  val AP=0.03601  AUC=0.7611
      round  275  λ=0.0100  ρ=0.85  val AP=0.03641  AUC=0.7635
      round  300  λ=0.0100  ρ=0.85  val AP=0.03682  AUC=0.7643
        ΣH 監督=13,606.5  拓撲=2,413.3  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0346, 0.0394]
        best_round=299  val AP=0.03682  test AP=0.03658  test AUC=0.7457  alerts=20,113
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.01/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.02  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0133  ρ=0.85  val AP=0.03181  AUC=0.7368
      round   75  λ=0.0200  ρ=0.85  val AP=0.03199  AUC=0.7304
      round  100  λ=0.0200  ρ=0.85  val AP=0.03335  AUC=0.7346
      round  125  λ=0.0200  ρ=0.85  val AP=0.03417  AUC=0.7392
      round  150  λ=0.0200  ρ=0.85  val AP=0.03488  AUC=0.7423
      round  175  λ=0.0200  ρ=0.85  val AP=0.03501  AUC=0.7441
      round  200  λ=0.0200  ρ=0.85  val AP=0.03534  AUC=0.7453
      round  225  λ=0.0200  ρ=0.85  val AP=0.03592  AUC=0.7463
      round  250  λ=0.0200  ρ=0.85  val AP=0.03590  AUC=0.7463
        ΣH 監督=8,188.1  拓撲=4,826.6  負曲率比例=0.001  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0321, 0.0368]
        best_round=231  val AP=0.03575  test AP=0.03426  test AUC=0.7253  alerts=16,317
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.02/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03201  AUC=0.7357
      round   75  λ=0.0500  ρ=0.85  val AP=0.03112  AUC=0.7247
        ΣH 監督=1,821.0  拓撲=5,631.1  負曲率比例=0.005  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0308, 0.0355]
        best_round=46  val AP=0.03087  test AP=0.03296  test AUC=0.7173  alerts=12,964
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.05/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.1  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0667  ρ=0.85  val AP=0.03024  AUC=0.7270
      round   75  λ=0.1000  ρ=0.85  val AP=0.02914  AUC=0.7113
        ΣH 監督=447.7  拓撲=8,446.6  負曲率比例=0.008  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 7.60 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        [注意] 拓撲曲率是監督曲率的 19 倍：Newton 分母幾乎完全由圖提供，『拓撲增益』有一部分是『圖讓樹得以分裂』。
        bootstrap AP 95% CI = [0.0288, 0.0332]
        best_round=39  val AP=0.02894  test AP=0.03081  test AUC=0.7067  alerts=16,651
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.1/dgraphfin/oot/training_report.json
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ ^C
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lam in 0 0.001 0.002 0.005 0.01 0.02 0.05 0.1; do
  python -m model.run_train --dataset dgraphfin --protocol random --arm full \
      --base-lambda $lam --num-rounds 300 --out-root data/phase45/step6_lam$lam
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.0  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.03469  AUC=0.7653
      round   75  λ=0.0000  ρ=0.85  val AP=0.03581  AUC=0.7706
      round  100  λ=0.0000  ρ=0.85  val AP=0.03658  AUC=0.7728
      round  125  λ=0.0000  ρ=0.85  val AP=0.03708  AUC=0.7740
      round  150  λ=0.0000  ρ=0.85  val AP=0.03762  AUC=0.7754
      round  175  λ=0.0000  ρ=0.85  val AP=0.03824  AUC=0.7766
      round  200  λ=0.0000  ρ=0.85  val AP=0.03903  AUC=0.7775
      round  225  λ=0.0000  ρ=0.85  val AP=0.03948  AUC=0.7781
      round  250  λ=0.0000  ρ=0.85  val AP=0.03975  AUC=0.7783
      round  275  λ=0.0000  ρ=0.85  val AP=0.04002  AUC=0.7787
      round  300  λ=0.0000  ρ=0.85  val AP=0.04017  AUC=0.7790
        ΣH 監督=17,098.6  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0363, 0.0426]
        best_round=297  val AP=0.04017  test AP=0.03911  test AUC=0.7765  alerts=12,476
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.001  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0007  ρ=0.85  val AP=0.03494  AUC=0.7658
      round   75  λ=0.0010  ρ=0.85  val AP=0.03556  AUC=0.7701
      round  100  λ=0.0010  ρ=0.85  val AP=0.03614  AUC=0.7717
      round  125  λ=0.0010  ρ=0.85  val AP=0.03660  AUC=0.7729
      round  150  λ=0.0010  ρ=0.85  val AP=0.03749  AUC=0.7744
      round  175  λ=0.0010  ρ=0.85  val AP=0.03813  AUC=0.7756
      round  200  λ=0.0010  ρ=0.85  val AP=0.03880  AUC=0.7765
      round  225  λ=0.0010  ρ=0.85  val AP=0.03919  AUC=0.7772
      round  250  λ=0.0010  ρ=0.85  val AP=0.03969  AUC=0.7776
      round  275  λ=0.0010  ρ=0.85  val AP=0.03991  AUC=0.7780
      round  300  λ=0.0010  ρ=0.85  val AP=0.04008  AUC=0.7783
        ΣH 監督=16,502.4  拓撲=390.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0363, 0.0426]
        best_round=298  val AP=0.04008  test AP=0.03907  test AUC=0.7736  alerts=10,967
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.001/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.002  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0013  ρ=0.85  val AP=0.03490  AUC=0.7657
      round   75  λ=0.0020  ρ=0.85  val AP=0.03520  AUC=0.7685
      round  100  λ=0.0020  ρ=0.85  val AP=0.03593  AUC=0.7699
      round  125  λ=0.0020  ρ=0.85  val AP=0.03632  AUC=0.7711
      round  150  λ=0.0020  ρ=0.85  val AP=0.03713  AUC=0.7723
      round  175  λ=0.0020  ρ=0.85  val AP=0.03779  AUC=0.7737
      round  200  λ=0.0020  ρ=0.85  val AP=0.03835  AUC=0.7746
      round  225  λ=0.0020  ρ=0.85  val AP=0.03892  AUC=0.7754
      round  250  λ=0.0020  ρ=0.85  val AP=0.03934  AUC=0.7759
      round  275  λ=0.0020  ρ=0.85  val AP=0.03964  AUC=0.7763
      round  300  λ=0.0020  ρ=0.85  val AP=0.03972  AUC=0.7766
        ΣH 監督=16,044.2  拓撲=781.5  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0359, 0.0424]
        best_round=294  val AP=0.03972  test AP=0.03877  test AUC=0.7699  alerts=9,664
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.002/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0033  ρ=0.85  val AP=0.03467  AUC=0.7635
      round   75  λ=0.0050  ρ=0.85  val AP=0.03456  AUC=0.7630
        ΣH 監督=18,034.4  拓撲=879.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0316, 0.0359]
        best_round=45  val AP=0.03443  test AP=0.03333  test AUC=0.7551  alerts=13,331
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.005/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.01  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0067  ρ=0.85  val AP=0.03413  AUC=0.7617
      round   75  λ=0.0100  ρ=0.85  val AP=0.03325  AUC=0.7546
        ΣH 監督=17,119.5  拓撲=2,149.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0306, 0.0351]
        best_round=51  val AP=0.03328  test AP=0.03246  test AUC=0.7412  alerts=22,274
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.01/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.02  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0133  ρ=0.85  val AP=0.03300  AUC=0.7567
        ΣH 監督=16,882.0  拓撲=1,953.9  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0296, 0.0339]
        best_round=33  val AP=0.03226  test AP=0.03133  test AUC=0.7331  alerts=22,724
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.02/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03197  AUC=0.7496
        ΣH 監督=15,503.0  拓撲=4,559.0  負曲率比例=0.001  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0291, 0.0335]
        best_round=32  val AP=0.03115  test AP=0.03066  test AUC=0.7165  alerts=26,693
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.05/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.1  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0667  ρ=0.85  val AP=0.03151  AUC=0.7424
        ΣH 監督=14,299.8  拓撲=7,815.4  負曲率比例=0.001  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.58 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.0284, 0.0327]
        best_round=30  val AP=0.03062  test AP=0.02996  test AUC=0.7078  alerts=19,637
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.1/dgraphfin/random/training_report.json
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lam in 0 0.001 0.002 0.005 0.01 0.02 0.05 0.1; do
  python -m model.run_train --dataset elliptic --protocol oot --arm full \
      --base-lambda $lam --num-rounds 300 --out-root data/phase45/step6_lam$lam
done
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.0  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.69079  AUC=0.9324
      round   50  λ=0.0000  ρ=0.85  val AP=0.72933  AUC=0.9475
      round   75  λ=0.0000  ρ=0.85  val AP=0.81435  AUC=0.9591
      round  100  λ=0.0000  ρ=0.85  val AP=0.85420  AUC=0.9638
      round  125  λ=0.0000  ρ=0.85  val AP=0.86957  AUC=0.9653
      round  150  λ=0.0000  ρ=0.85  val AP=0.88059  AUC=0.9665
      round  175  λ=0.0000  ρ=0.85  val AP=0.88313  AUC=0.9668
      round  200  λ=0.0000  ρ=0.85  val AP=0.88487  AUC=0.9668
      round  225  λ=0.0000  ρ=0.85  val AP=0.88545  AUC=0.9669
      round  250  λ=0.0000  ρ=0.85  val AP=0.88618  AUC=0.9669
      round  275  λ=0.0000  ρ=0.85  val AP=0.88683  AUC=0.9667
      round  300  λ=0.0000  ρ=0.85  val AP=0.88718  AUC=0.9665
        ΣH 監督=590.4  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.1401, 0.2397]
        best_round=292  val AP=0.88718  test AP=0.18195  test AUC=0.8934  alerts=32
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.001  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0003  ρ=0.85  val AP=0.69121  AUC=0.9324
      round   50  λ=0.0010  ρ=0.85  val AP=0.73216  AUC=0.9480
      round   75  λ=0.0010  ρ=0.85  val AP=0.82007  AUC=0.9600
      round  100  λ=0.0010  ρ=0.85  val AP=0.85496  AUC=0.9640
      round  125  λ=0.0010  ρ=0.85  val AP=0.86993  AUC=0.9649
      round  150  λ=0.0010  ρ=0.85  val AP=0.87987  AUC=0.9658
      round  175  λ=0.0010  ρ=0.85  val AP=0.88189  AUC=0.9659
      round  200  λ=0.0010  ρ=0.85  val AP=0.88332  AUC=0.9660
      round  225  λ=0.0010  ρ=0.85  val AP=0.88423  AUC=0.9663
      round  250  λ=0.0010  ρ=0.85  val AP=0.88569  AUC=0.9663
      round  275  λ=0.0010  ρ=0.85  val AP=0.88651  AUC=0.9662
      round  300  λ=0.0010  ρ=0.85  val AP=0.88719  AUC=0.9661
        ΣH 監督=595.4  拓撲=9.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.1495, 0.2559]
        best_round=289  val AP=0.88719  test AP=0.19326  test AUC=0.8971  alerts=35
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.001/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.002  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0005  ρ=0.85  val AP=0.69168  AUC=0.9324
      round   50  λ=0.0020  ρ=0.85  val AP=0.72620  AUC=0.9472
      round   75  λ=0.0020  ρ=0.85  val AP=0.81093  AUC=0.9591
      round  100  λ=0.0020  ρ=0.85  val AP=0.84963  AUC=0.9630
      round  125  λ=0.0020  ρ=0.85  val AP=0.86614  AUC=0.9645
      round  150  λ=0.0020  ρ=0.85  val AP=0.87915  AUC=0.9658
      round  175  λ=0.0020  ρ=0.85  val AP=0.88154  AUC=0.9660
      round  200  λ=0.0020  ρ=0.85  val AP=0.88317  AUC=0.9661
      round  225  λ=0.0020  ρ=0.85  val AP=0.88414  AUC=0.9662
      round  250  λ=0.0020  ρ=0.85  val AP=0.88507  AUC=0.9661
      round  275  λ=0.0020  ρ=0.85  val AP=0.88603  AUC=0.9661
      round  300  λ=0.0020  ρ=0.85  val AP=0.88676  AUC=0.9660
        ΣH 監督=602.2  拓撲=19.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.1460, 0.2479]
        best_round=299  val AP=0.88676  test AP=0.18952  test AUC=0.8984  alerts=27
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.002/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.005  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.67447  AUC=0.9317
      round   50  λ=0.0050  ρ=0.85  val AP=0.70796  AUC=0.9451
      round   75  λ=0.0050  ρ=0.85  val AP=0.81393  AUC=0.9597
      round  100  λ=0.0050  ρ=0.85  val AP=0.86096  AUC=0.9648
      round  125  λ=0.0050  ρ=0.85  val AP=0.87700  AUC=0.9660
      round  150  λ=0.0050  ρ=0.85  val AP=0.88195  AUC=0.9664
      round  175  λ=0.0050  ρ=0.85  val AP=0.88337  AUC=0.9664
      round  200  λ=0.0050  ρ=0.85  val AP=0.88536  AUC=0.9667
      round  225  λ=0.0050  ρ=0.85  val AP=0.88657  AUC=0.9670
      round  250  λ=0.0050  ρ=0.85  val AP=0.88744  AUC=0.9671
      round  275  λ=0.0050  ρ=0.85  val AP=0.88822  AUC=0.9670
      round  300  λ=0.0050  ρ=0.85  val AP=0.88867  AUC=0.9671
        ΣH 監督=619.3  拓撲=47.9  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.1497, 0.2506]
        best_round=299  val AP=0.88867  test AP=0.19168  test AUC=0.9007  alerts=55
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.005/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.01  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0025  ρ=0.85  val AP=0.64813  AUC=0.9301
      round   50  λ=0.0100  ρ=0.85  val AP=0.72865  AUC=0.9473
      round   75  λ=0.0100  ρ=0.85  val AP=0.83401  AUC=0.9624
      round  100  λ=0.0100  ρ=0.85  val AP=0.87136  AUC=0.9665
      round  125  λ=0.0100  ρ=0.85  val AP=0.88103  AUC=0.9673
      round  150  λ=0.0100  ρ=0.85  val AP=0.88294  AUC=0.9673
      round  175  λ=0.0100  ρ=0.85  val AP=0.88472  AUC=0.9673
      round  200  λ=0.0100  ρ=0.85  val AP=0.88612  AUC=0.9675
      round  225  λ=0.0100  ρ=0.85  val AP=0.88703  AUC=0.9676
      round  250  λ=0.0100  ρ=0.85  val AP=0.88780  AUC=0.9676
      round  275  λ=0.0100  ρ=0.85  val AP=0.88840  AUC=0.9673
      round  300  λ=0.0100  ρ=0.85  val AP=0.88880  AUC=0.9672
        ΣH 監督=636.8  拓撲=95.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.1504, 0.2471]
        best_round=299  val AP=0.88880  test AP=0.19182  test AUC=0.9059  alerts=38
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.01/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.02  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0050  ρ=0.85  val AP=0.69406  AUC=0.9326
      round   50  λ=0.0200  ρ=0.85  val AP=0.74354  AUC=0.9476
      round   75  λ=0.0200  ρ=0.85  val AP=0.84351  AUC=0.9620
      round  100  λ=0.0200  ρ=0.85  val AP=0.86968  AUC=0.9654
      round  125  λ=0.0200  ρ=0.85  val AP=0.87863  AUC=0.9659
      round  150  λ=0.0200  ρ=0.85  val AP=0.88130  AUC=0.9660
      round  175  λ=0.0200  ρ=0.85  val AP=0.88243  AUC=0.9658
      round  200  λ=0.0200  ρ=0.85  val AP=0.88367  AUC=0.9659
      round  225  λ=0.0200  ρ=0.85  val AP=0.88474  AUC=0.9661
      round  250  λ=0.0200  ρ=0.85  val AP=0.88527  AUC=0.9662
      round  275  λ=0.0200  ρ=0.85  val AP=0.88596  AUC=0.9658
      round  300  λ=0.0200  ρ=0.85  val AP=0.88619  AUC=0.9653
        ΣH 監督=670.6  拓撲=191.5  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.1447, 0.2425]
        best_round=289  val AP=0.88619  test AP=0.18737  test AUC=0.9011  alerts=41
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.02/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.64605  AUC=0.9287
      round   50  λ=0.0500  ρ=0.85  val AP=0.79106  AUC=0.9519
      round   75  λ=0.0500  ρ=0.85  val AP=0.85084  AUC=0.9623
      round  100  λ=0.0500  ρ=0.85  val AP=0.87059  AUC=0.9646
      round  125  λ=0.0500  ρ=0.85  val AP=0.87807  AUC=0.9653
      round  150  λ=0.0500  ρ=0.85  val AP=0.88033  AUC=0.9655
      round  175  λ=0.0500  ρ=0.85  val AP=0.88221  AUC=0.9657
      round  200  λ=0.0500  ρ=0.85  val AP=0.88379  AUC=0.9658
      round  225  λ=0.0500  ρ=0.85  val AP=0.88529  AUC=0.9659
      round  250  λ=0.0500  ρ=0.85  val AP=0.88572  AUC=0.9654
      round  275  λ=0.0500  ρ=0.85  val AP=0.88653  AUC=0.9653
      round  300  λ=0.0500  ρ=0.85  val AP=0.88692  AUC=0.9650
        ΣH 監督=750.3  拓撲=478.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.1619, 0.2761]
        best_round=284  val AP=0.88692  test AP=0.21294  test AUC=0.9074  alerts=32
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.05/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.1  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0250  ρ=0.85  val AP=0.68847  AUC=0.9320
      round   50  λ=0.1000  ρ=0.85  val AP=0.82980  AUC=0.9577
      round   75  λ=0.1000  ρ=0.85  val AP=0.86574  AUC=0.9630
      round  100  λ=0.1000  ρ=0.85  val AP=0.87508  AUC=0.9641
      round  125  λ=0.1000  ρ=0.85  val AP=0.87868  AUC=0.9646
      round  150  λ=0.1000  ρ=0.85  val AP=0.88095  AUC=0.9647
      round  175  λ=0.1000  ρ=0.85  val AP=0.88204  AUC=0.9647
      round  200  λ=0.1000  ρ=0.85  val AP=0.88258  AUC=0.9644
      round  225  λ=0.1000  ρ=0.85  val AP=0.88281  AUC=0.9641
      round  250  λ=0.1000  ρ=0.85  val AP=0.88347  AUC=0.9641
      round  275  λ=0.1000  ρ=0.85  val AP=0.88368  AUC=0.9637
      round  300  λ=0.1000  ρ=0.85  val AP=0.88469  AUC=0.9638
        ΣH 監督=851.6  拓撲=957.5  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.1126, 0.1850]
        best_round=299  val AP=0.88469  test AP=0.14518  test AUC=0.8839  alerts=16
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.1/elliptic/oot/training_report.json

====

# 步驟 6.4：修正後重跑 λ 掃描

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lam in 0 0.001 0.002 0.005 0.01 0.02 0.05 0.1; do
  python -m model.run_train --dataset elliptic --protocol random --arm full \
      --base-lambda $lam --num-rounds 300 --out-root data/phase45/step6_lam$lam
done
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.0  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.95501  AUC=0.9921
      round   50  λ=0.0000  ρ=0.85  val AP=0.97210  AUC=0.9952
      round   75  λ=0.0000  ρ=0.85  val AP=0.97937  AUC=0.9965
      round  100  λ=0.0000  ρ=0.85  val AP=0.98261  AUC=0.9970
      round  125  λ=0.0000  ρ=0.85  val AP=0.98429  AUC=0.9973
      round  150  λ=0.0000  ρ=0.85  val AP=0.98539  AUC=0.9975
      round  175  λ=0.0000  ρ=0.85  val AP=0.98599  AUC=0.9976
      round  200  λ=0.0000  ρ=0.85  val AP=0.98654  AUC=0.9978
      round  225  λ=0.0000  ρ=0.85  val AP=0.98699  AUC=0.9979
      round  250  λ=0.0000  ρ=0.85  val AP=0.98746  AUC=0.9980
      round  275  λ=0.0000  ρ=0.85  val AP=0.98803  AUC=0.9981
      round  300  λ=0.0000  ρ=0.85  val AP=0.98857  AUC=0.9982
        ΣH 監督=665.3  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9692, 0.9843]
        best_round=299  val AP=0.98857  test AP=0.97699  test AUC=0.9949  alerts=638
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.001  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0003  ρ=0.85  val AP=0.95502  AUC=0.9921
      round   50  λ=0.0010  ρ=0.85  val AP=0.97228  AUC=0.9953
      round   75  λ=0.0010  ρ=0.85  val AP=0.97906  AUC=0.9965
      round  100  λ=0.0010  ρ=0.85  val AP=0.98259  AUC=0.9970
      round  125  λ=0.0010  ρ=0.85  val AP=0.98407  AUC=0.9973
      round  150  λ=0.0010  ρ=0.85  val AP=0.98524  AUC=0.9975
      round  175  λ=0.0010  ρ=0.85  val AP=0.98576  AUC=0.9976
      round  200  λ=0.0010  ρ=0.85  val AP=0.98636  AUC=0.9978
      round  225  λ=0.0010  ρ=0.85  val AP=0.98667  AUC=0.9979
      round  250  λ=0.0010  ρ=0.85  val AP=0.98730  AUC=0.9980
      round  275  λ=0.0010  ρ=0.85  val AP=0.98779  AUC=0.9981
      round  300  λ=0.0010  ρ=0.85  val AP=0.98866  AUC=0.9983
        ΣH 監督=667.4  拓撲=9.7  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9696, 0.9846]
        best_round=298  val AP=0.98866  test AP=0.97737  test AUC=0.9951  alerts=620
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.001/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.002  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0005  ρ=0.85  val AP=0.95496  AUC=0.9921
      round   50  λ=0.0020  ρ=0.85  val AP=0.97147  AUC=0.9952
      round   75  λ=0.0020  ρ=0.85  val AP=0.97841  AUC=0.9964
      round  100  λ=0.0020  ρ=0.85  val AP=0.98221  AUC=0.9970
      round  125  λ=0.0020  ρ=0.85  val AP=0.98367  AUC=0.9972
      round  150  λ=0.0020  ρ=0.85  val AP=0.98491  AUC=0.9975
      round  175  λ=0.0020  ρ=0.85  val AP=0.98562  AUC=0.9977
      round  200  λ=0.0020  ρ=0.85  val AP=0.98635  AUC=0.9978
      round  225  λ=0.0020  ρ=0.85  val AP=0.98684  AUC=0.9980
      round  250  λ=0.0020  ρ=0.85  val AP=0.98756  AUC=0.9981
      round  275  λ=0.0020  ρ=0.85  val AP=0.98832  AUC=0.9982
      round  300  λ=0.0020  ρ=0.85  val AP=0.98904  AUC=0.9984
        ΣH 監督=672.9  拓撲=19.5  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9703, 0.9850]
        best_round=297  val AP=0.98904  test AP=0.97789  test AUC=0.9952  alerts=635
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.002/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.005  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.95508  AUC=0.9921
      round   50  λ=0.0050  ρ=0.85  val AP=0.97225  AUC=0.9951
      round   75  λ=0.0050  ρ=0.85  val AP=0.97848  AUC=0.9963
      round  100  λ=0.0050  ρ=0.85  val AP=0.98137  AUC=0.9969
      round  125  λ=0.0050  ρ=0.85  val AP=0.98322  AUC=0.9973
      round  150  λ=0.0050  ρ=0.85  val AP=0.98427  AUC=0.9975
      round  175  λ=0.0050  ρ=0.85  val AP=0.98565  AUC=0.9977
      round  200  λ=0.0050  ρ=0.85  val AP=0.98669  AUC=0.9979
      round  225  λ=0.0050  ρ=0.85  val AP=0.98735  AUC=0.9980
      round  250  λ=0.0050  ρ=0.85  val AP=0.98795  AUC=0.9981
      round  275  λ=0.0050  ρ=0.85  val AP=0.98890  AUC=0.9983
      round  300  λ=0.0050  ρ=0.85  val AP=0.98961  AUC=0.9984
        ΣH 監督=716.3  拓撲=48.7  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9695, 0.9846]
        best_round=298  val AP=0.98961  test AP=0.97746  test AUC=0.9948  alerts=645
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.005/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.01  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0025  ρ=0.85  val AP=0.95577  AUC=0.9922
      round   50  λ=0.0100  ρ=0.85  val AP=0.97163  AUC=0.9951
      round   75  λ=0.0100  ρ=0.85  val AP=0.97823  AUC=0.9963
      round  100  λ=0.0100  ρ=0.85  val AP=0.98084  AUC=0.9967
      round  125  λ=0.0100  ρ=0.85  val AP=0.98262  AUC=0.9971
      round  150  λ=0.0100  ρ=0.85  val AP=0.98386  AUC=0.9973
      round  175  λ=0.0100  ρ=0.85  val AP=0.98490  AUC=0.9975
      round  200  λ=0.0100  ρ=0.85  val AP=0.98595  AUC=0.9977
      round  225  λ=0.0100  ρ=0.85  val AP=0.98700  AUC=0.9979
      round  250  λ=0.0100  ρ=0.85  val AP=0.98771  AUC=0.9981
      round  275  λ=0.0100  ρ=0.85  val AP=0.98855  AUC=0.9982
      round  300  λ=0.0100  ρ=0.85  val AP=0.98946  AUC=0.9984
        ΣH 監督=734.6  拓撲=97.4  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9692, 0.9845]
        best_round=299  val AP=0.98946  test AP=0.97725  test AUC=0.9947  alerts=645
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.01/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.02  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0050  ρ=0.85  val AP=0.95565  AUC=0.9922
      round   50  λ=0.0200  ρ=0.85  val AP=0.97201  AUC=0.9952
      round   75  λ=0.0200  ρ=0.85  val AP=0.97889  AUC=0.9964
      round  100  λ=0.0200  ρ=0.85  val AP=0.98125  AUC=0.9968
      round  125  λ=0.0200  ρ=0.85  val AP=0.98291  AUC=0.9971
      round  150  λ=0.0200  ρ=0.85  val AP=0.98403  AUC=0.9974
      round  175  λ=0.0200  ρ=0.85  val AP=0.98508  AUC=0.9975
      round  200  λ=0.0200  ρ=0.85  val AP=0.98599  AUC=0.9977
      round  225  λ=0.0200  ρ=0.85  val AP=0.98679  AUC=0.9979
      round  250  λ=0.0200  ρ=0.85  val AP=0.98774  AUC=0.9981
      round  275  λ=0.0200  ρ=0.85  val AP=0.98847  AUC=0.9982
      round  300  λ=0.0200  ρ=0.85  val AP=0.98900  AUC=0.9983
        ΣH 監督=758.3  拓撲=194.9  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9679, 0.9838]
        best_round=299  val AP=0.98900  test AP=0.97619  test AUC=0.9943  alerts=632
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.02/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95503  AUC=0.9921
      round   50  λ=0.0500  ρ=0.85  val AP=0.97313  AUC=0.9953
      round   75  λ=0.0500  ρ=0.85  val AP=0.97916  AUC=0.9962
      round  100  λ=0.0500  ρ=0.85  val AP=0.98086  AUC=0.9965
      round  125  λ=0.0500  ρ=0.85  val AP=0.98179  AUC=0.9966
      round  150  λ=0.0500  ρ=0.85  val AP=0.98246  AUC=0.9967
      round  175  λ=0.0500  ρ=0.85  val AP=0.98282  AUC=0.9967
      round  200  λ=0.0500  ρ=0.85  val AP=0.98355  AUC=0.9969
      round  225  λ=0.0500  ρ=0.85  val AP=0.98410  AUC=0.9970
      round  250  λ=0.0500  ρ=0.85  val AP=0.98478  AUC=0.9971
      round  275  λ=0.0500  ρ=0.85  val AP=0.98525  AUC=0.9972
      round  300  λ=0.0500  ρ=0.85  val AP=0.98559  AUC=0.9973
        ΣH 監督=810.4  拓撲=487.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9642, 0.9815]
        best_round=298  val AP=0.98559  test AP=0.97337  test AUC=0.9937  alerts=628
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.05/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.1  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0250  ρ=0.85  val AP=0.95709  AUC=0.9921
      round   50  λ=0.1000  ρ=0.85  val AP=0.97252  AUC=0.9950
      round   75  λ=0.1000  ρ=0.85  val AP=0.97531  AUC=0.9955
      round  100  λ=0.1000  ρ=0.85  val AP=0.97726  AUC=0.9957
      round  125  λ=0.1000  ρ=0.85  val AP=0.97751  AUC=0.9958
      round  150  λ=0.1000  ρ=0.85  val AP=0.97765  AUC=0.9956
      round  175  λ=0.1000  ρ=0.85  val AP=0.97867  AUC=0.9957
      round  200  λ=0.1000  ρ=0.85  val AP=0.97967  AUC=0.9958
      round  225  λ=0.1000  ρ=0.85  val AP=0.98028  AUC=0.9959
      round  250  λ=0.1000  ρ=0.85  val AP=0.98088  AUC=0.9959
      round  275  λ=0.1000  ρ=0.85  val AP=0.98146  AUC=0.9960
      round  300  λ=0.1000  ρ=0.85  val AP=0.98186  AUC=0.9961
        ΣH 監督=873.3  拓撲=974.3  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9608, 0.9794]
        best_round=299  val AP=0.98186  test AP=0.97055  test AUC=0.9929  alerts=627
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.1/elliptic/random/training_report.json

====

# 步驟 6.5：修正後重跑 λ 掃描

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lam in 0 0.001 0.002 0.005 0.01 0.02 0.05 0.1; do
  python -m model.run_train --dataset amazon --protocol random --arm full \
      --base-lambda $lam --num-rounds 300 --out-root data/phase45/step6_lam$lam
done
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.0  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.91670  AUC=0.9910
      round   50  λ=0.0000  ρ=0.85  val AP=0.91650  AUC=0.9918
      round   75  λ=0.0000  ρ=0.85  val AP=0.94198  AUC=0.9921
        ΣH 監督=143.8  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.83 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.8865, 0.9407]
        best_round=54  val AP=0.94141  test AP=0.91806  test AUC=0.9867  alerts=264
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.001  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0003  ρ=0.85  val AP=0.91528  AUC=0.9910
      round   50  λ=0.0010  ρ=0.85  val AP=0.91699  AUC=0.9919
        ΣH 監督=146.0  拓撲=3.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.83 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.8756, 0.9371]
        best_round=35  val AP=0.91613  test AP=0.90498  test AUC=0.9868  alerts=264
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.001/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.002  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0005  ρ=0.85  val AP=0.91528  AUC=0.9910
      round   50  λ=0.0020  ρ=0.85  val AP=0.91634  AUC=0.9921
        ΣH 監督=145.2  拓撲=6.4  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.83 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.8814, 0.9388]
        best_round=35  val AP=0.91660  test AP=0.91141  test AUC=0.9867  alerts=260
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.002/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.005  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.91618  AUC=0.9910
      round   50  λ=0.0050  ρ=0.85  val AP=0.91800  AUC=0.9924
        ΣH 監督=143.3  拓撲=16.1  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.83 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.8793, 0.9372]
        best_round=35  val AP=0.91851  test AP=0.90948  test AUC=0.9864  alerts=264
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.005/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.01  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0025  ρ=0.85  val AP=0.91586  AUC=0.9910
      round   50  λ=0.0100  ρ=0.85  val AP=0.91783  AUC=0.9920
      round   75  λ=0.0100  ρ=0.85  val AP=0.93979  AUC=0.9922
      round  100  λ=0.0100  ρ=0.85  val AP=0.93943  AUC=0.9924
        ΣH 監督=132.6  拓撲=47.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.83 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.8860, 0.9403]
        best_round=74  val AP=0.93926  test AP=0.91583  test AUC=0.9872  alerts=265
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.01/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.02  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0050  ρ=0.85  val AP=0.91678  AUC=0.9914
      round   50  λ=0.0200  ρ=0.85  val AP=0.94204  AUC=0.9922
      round   75  λ=0.0200  ρ=0.85  val AP=0.94253  AUC=0.9925
      round  100  λ=0.0200  ρ=0.85  val AP=0.94261  AUC=0.9926
      round  125  λ=0.0200  ρ=0.85  val AP=0.94187  AUC=0.9924
        ΣH 監督=125.2  拓撲=95.5  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.83 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.8897, 0.9418]
        best_round=97  val AP=0.94196  test AP=0.91833  test AUC=0.9875  alerts=266
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.02/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.05  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91773  AUC=0.9917
      round   50  λ=0.0500  ρ=0.85  val AP=0.93935  AUC=0.9922
      round   75  λ=0.0500  ρ=0.85  val AP=0.93866  AUC=0.9920
        ΣH 監督=132.2  拓撲=238.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.83 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.8822, 0.9392]
        best_round=54  val AP=0.93930  test AP=0.91384  test AUC=0.9872  alerts=262
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.05/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.1  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0250  ρ=0.85  val AP=0.91950  AUC=0.9919
      round   50  λ=0.1000  ρ=0.85  val AP=0.93874  AUC=0.9925
      round   75  λ=0.1000  ρ=0.85  val AP=0.94016  AUC=0.9923
        ΣH 監督=130.5  拓撲=477.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        [警告] ΣH 最低曾降到 8.83 < 2 × min_child_weight = 10：該輪任何分裂都不合法，樹退化為單一葉子。
        bootstrap AP 95% CI = [0.8932, 0.9427]
        best_round=52  val AP=0.94002  test AP=0.92041  test AUC=0.9873  alerts=266
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.1/amazon/random/training_report.json

====

# 步驟 6.6：修正後重跑 λ 掃描

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lam in 0 0.001 0.002 0.005 0.01 0.02 0.05 0.1; do
  python -m model.run_train --dataset yelpchi --protocol random --arm full \
      --base-lambda $lam --num-rounds 300 --out-root data/phase45/step6_lam$lam
done
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.0  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.59024  AUC=0.8725
      round   50  λ=0.0000  ρ=0.85  val AP=0.62752  AUC=0.8852
      round   75  λ=0.0000  ρ=0.85  val AP=0.64529  AUC=0.8905
      round  100  λ=0.0000  ρ=0.85  val AP=0.66547  AUC=0.8964
      round  125  λ=0.0000  ρ=0.85  val AP=0.67779  AUC=0.9006
      round  150  λ=0.0000  ρ=0.85  val AP=0.68573  AUC=0.9029
      round  175  λ=0.0000  ρ=0.85  val AP=0.69734  AUC=0.9064
      round  200  λ=0.0000  ρ=0.85  val AP=0.70729  AUC=0.9098
      round  225  λ=0.0000  ρ=0.85  val AP=0.71597  AUC=0.9123
      round  250  λ=0.0000  ρ=0.85  val AP=0.72420  AUC=0.9147
      round  275  λ=0.0000  ρ=0.85  val AP=0.73073  AUC=0.9169
      round  300  λ=0.0000  ρ=0.85  val AP=0.73762  AUC=0.9191
        ΣH 監督=1,393.4  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7245, 0.7560]
        best_round=299  val AP=0.73762  test AP=0.74100  test AUC=0.9211  alerts=2,711
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0/yelpchi/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.001  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0003  ρ=0.85  val AP=0.59039  AUC=0.8726
      round   50  λ=0.0010  ρ=0.85  val AP=0.62832  AUC=0.8852
      round   75  λ=0.0010  ρ=0.85  val AP=0.65096  AUC=0.8918
      round  100  λ=0.0010  ρ=0.85  val AP=0.66812  AUC=0.8969
      round  125  λ=0.0010  ρ=0.85  val AP=0.67989  AUC=0.9009
      round  150  λ=0.0010  ρ=0.85  val AP=0.68859  AUC=0.9033
      round  175  λ=0.0010  ρ=0.85  val AP=0.69779  AUC=0.9061
      round  200  λ=0.0010  ρ=0.85  val AP=0.70990  AUC=0.9101
      round  225  λ=0.0010  ρ=0.85  val AP=0.71716  AUC=0.9123
      round  250  λ=0.0010  ρ=0.85  val AP=0.72511  AUC=0.9145
      round  275  λ=0.0010  ρ=0.85  val AP=0.73052  AUC=0.9164
      round  300  λ=0.0010  ρ=0.85  val AP=0.73683  AUC=0.9185
        ΣH 監督=1,388.1  拓撲=18.4  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7247, 0.7559]
        best_round=299  val AP=0.73683  test AP=0.74109  test AUC=0.9211  alerts=2,668
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.001/yelpchi/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.002  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0005  ρ=0.85  val AP=0.59050  AUC=0.8726
      round   50  λ=0.0020  ρ=0.85  val AP=0.62795  AUC=0.8853
      round   75  λ=0.0020  ρ=0.85  val AP=0.64796  AUC=0.8915
      round  100  λ=0.0020  ρ=0.85  val AP=0.66546  AUC=0.8963
      round  125  λ=0.0020  ρ=0.85  val AP=0.67633  AUC=0.9001
      round  150  λ=0.0020  ρ=0.85  val AP=0.68617  AUC=0.9027
      round  175  λ=0.0020  ρ=0.85  val AP=0.69619  AUC=0.9060
      round  200  λ=0.0020  ρ=0.85  val AP=0.70851  AUC=0.9099
      round  225  λ=0.0020  ρ=0.85  val AP=0.71533  AUC=0.9119
      round  250  λ=0.0020  ρ=0.85  val AP=0.72278  AUC=0.9142
      round  275  λ=0.0020  ρ=0.85  val AP=0.72853  AUC=0.9162
      round  300  λ=0.0020  ρ=0.85  val AP=0.73414  AUC=0.9179
        ΣH 監督=1,382.7  拓撲=36.7  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7229, 0.7542]
        best_round=299  val AP=0.73414  test AP=0.73930  test AUC=0.9206  alerts=2,647
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.002/yelpchi/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.005  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.59086  AUC=0.8726
      round   50  λ=0.0050  ρ=0.85  val AP=0.63021  AUC=0.8856
      round   75  λ=0.0050  ρ=0.85  val AP=0.64793  AUC=0.8907
      round  100  λ=0.0050  ρ=0.85  val AP=0.66529  AUC=0.8953
      round  125  λ=0.0050  ρ=0.85  val AP=0.67681  AUC=0.8991
      round  150  λ=0.0050  ρ=0.85  val AP=0.68695  AUC=0.9021
      round  175  λ=0.0050  ρ=0.85  val AP=0.69734  AUC=0.9052
      round  200  λ=0.0050  ρ=0.85  val AP=0.70986  AUC=0.9092
      round  225  λ=0.0050  ρ=0.85  val AP=0.71777  AUC=0.9113
      round  250  λ=0.0050  ρ=0.85  val AP=0.72489  AUC=0.9134
      round  275  λ=0.0050  ρ=0.85  val AP=0.73094  AUC=0.9154
      round  300  λ=0.0050  ρ=0.85  val AP=0.73830  AUC=0.9177
        ΣH 監督=1,369.2  拓撲=91.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7267, 0.7578]
        best_round=299  val AP=0.73830  test AP=0.74306  test AUC=0.9212  alerts=2,641
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.005/yelpchi/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.01  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0025  ρ=0.85  val AP=0.59197  AUC=0.8728
      round   50  λ=0.0100  ρ=0.85  val AP=0.63316  AUC=0.8863
      round   75  λ=0.0100  ρ=0.85  val AP=0.64928  AUC=0.8911
      round  100  λ=0.0100  ρ=0.85  val AP=0.66628  AUC=0.8957
      round  125  λ=0.0100  ρ=0.85  val AP=0.67870  AUC=0.8997
      round  150  λ=0.0100  ρ=0.85  val AP=0.68844  AUC=0.9022
      round  175  λ=0.0100  ρ=0.85  val AP=0.69881  AUC=0.9052
      round  200  λ=0.0100  ρ=0.85  val AP=0.70974  AUC=0.9083
      round  225  λ=0.0100  ρ=0.85  val AP=0.71634  AUC=0.9104
      round  250  λ=0.0100  ρ=0.85  val AP=0.72436  AUC=0.9127
      round  275  λ=0.0100  ρ=0.85  val AP=0.73172  AUC=0.9150
      round  300  λ=0.0100  ρ=0.85  val AP=0.73807  AUC=0.9171
        ΣH 監督=1,347.8  拓撲=183.5  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7271, 0.7586]
        best_round=299  val AP=0.73807  test AP=0.74355  test AUC=0.9208  alerts=2,527
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.01/yelpchi/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.02  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0050  ρ=0.85  val AP=0.59487  AUC=0.8733
      round   50  λ=0.0200  ρ=0.85  val AP=0.63927  AUC=0.8868
      round   75  λ=0.0200  ρ=0.85  val AP=0.64971  AUC=0.8902
      round  100  λ=0.0200  ρ=0.85  val AP=0.66395  AUC=0.8939
      round  125  λ=0.0200  ρ=0.85  val AP=0.67688  AUC=0.8976
      round  150  λ=0.0200  ρ=0.85  val AP=0.68858  AUC=0.9005
      round  175  λ=0.0200  ρ=0.85  val AP=0.69894  AUC=0.9036
      round  200  λ=0.0200  ρ=0.85  val AP=0.70889  AUC=0.9064
      round  225  λ=0.0200  ρ=0.85  val AP=0.71611  AUC=0.9082
      round  250  λ=0.0200  ρ=0.85  val AP=0.72437  AUC=0.9104
      round  275  λ=0.0200  ρ=0.85  val AP=0.73118  AUC=0.9125
      round  300  λ=0.0200  ρ=0.85  val AP=0.73695  AUC=0.9144
        ΣH 監督=1,321.0  拓撲=367.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7260, 0.7563]
        best_round=299  val AP=0.73695  test AP=0.74203  test AUC=0.9192  alerts=2,859
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.02/yelpchi/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.05  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59295  AUC=0.8733
      round   50  λ=0.0500  ρ=0.85  val AP=0.64103  AUC=0.8861
      round   75  λ=0.0500  ρ=0.85  val AP=0.64946  AUC=0.8876
      round  100  λ=0.0500  ρ=0.85  val AP=0.66168  AUC=0.8897
      round  125  λ=0.0500  ρ=0.85  val AP=0.67379  AUC=0.8928
      round  150  λ=0.0500  ρ=0.85  val AP=0.68362  AUC=0.8951
      round  175  λ=0.0500  ρ=0.85  val AP=0.69762  AUC=0.8988
      round  200  λ=0.0500  ρ=0.85  val AP=0.70663  AUC=0.9013
      round  225  λ=0.0500  ρ=0.85  val AP=0.71184  AUC=0.9025
      round  250  λ=0.0500  ρ=0.85  val AP=0.71784  AUC=0.9044
      round  275  λ=0.0500  ρ=0.85  val AP=0.72278  AUC=0.9060
      round  300  λ=0.0500  ρ=0.85  val AP=0.72908  AUC=0.9079
        ΣH 監督=1,274.9  拓撲=917.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7176, 0.7482]
        best_round=299  val AP=0.72908  test AP=0.73408  test AUC=0.9135  alerts=2,661
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.05/yelpchi/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.1  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0250  ρ=0.85  val AP=0.59891  AUC=0.8743
      round   50  λ=0.1000  ρ=0.85  val AP=0.64655  AUC=0.8858
      round   75  λ=0.1000  ρ=0.85  val AP=0.65186  AUC=0.8850
      round  100  λ=0.1000  ρ=0.85  val AP=0.66172  AUC=0.8858
      round  125  λ=0.1000  ρ=0.85  val AP=0.67082  AUC=0.8879
      round  150  λ=0.1000  ρ=0.85  val AP=0.67781  AUC=0.8894
      round  175  λ=0.1000  ρ=0.85  val AP=0.68700  AUC=0.8917
      round  200  λ=0.1000  ρ=0.85  val AP=0.69311  AUC=0.8931
      round  225  λ=0.1000  ρ=0.85  val AP=0.69754  AUC=0.8944
      round  250  λ=0.1000  ρ=0.85  val AP=0.70334  AUC=0.8961
      round  275  λ=0.1000  ρ=0.85  val AP=0.70744  AUC=0.8973
      round  300  λ=0.1000  ρ=0.85  val AP=0.71296  AUC=0.8992
        ΣH 監督=1,233.8  拓撲=1,835.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.6983, 0.7315]
        best_round=299  val AP=0.71296  test AP=0.71563  test AUC=0.9041  alerts=2,705
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase45/step6_lam0.1/yelpchi/random/training_report.json