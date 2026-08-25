# 5.2 修正後的完整 ablation（六場景 × 五 arm）

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for ds in dgraphfin elliptic; do for p in oot random; do
  python -m model.run_train --dataset $ds --protocol $p --arm all \
      --out-root data/phase46/ablation
done; done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 5 個 arm
        base_loss=WeightedBCE(pos_weight=87.1731)  凸=True  初始 ΣH≈16,849.2  （需 ≥ 10）
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.02797  AUC=0.7231
      round   50  λ=0.0000  ρ=0.85  val AP=0.02825  AUC=0.7241
      round   75  λ=0.0000  ρ=0.85  val AP=0.02815  AUC=0.7239
        ΣH 監督=300,854.7  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0252, 0.0283]
        best_round=55  val AP=0.02815  test AP=0.02678  test AUC=0.7055  alerts=25,182
        base_loss=WeightedBCE(pos_weight=87.1731)  凸=True  初始 ΣH≈16,849.2  （需 ≥ 10）
  [wo_laplacian] X_aug=(3700550, 24)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.04063  AUC=0.7878
      round   50  λ=0.0000  ρ=0.85  val AP=0.04112  AUC=0.7891
      round   75  λ=0.0000  ρ=0.85  val AP=0.04157  AUC=0.7897
      round  100  λ=0.0000  ρ=0.85  val AP=0.04182  AUC=0.7896
      round  125  λ=0.0000  ρ=0.85  val AP=0.04195  AUC=0.7894
      round  150  λ=0.0000  ρ=0.85  val AP=0.04194  AUC=0.7892
      round  175  λ=0.0000  ρ=0.85  val AP=0.04180  AUC=0.7888
        ΣH 監督=307,210.4  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0377, 0.0428]
        best_round=157  val AP=0.04177  test AP=0.04000  test AUC=0.7667  alerts=18,370
        base_loss=WeightedBCE(pos_weight=87.1731)  凸=True  初始 ΣH≈16,849.2  （需 ≥ 10）
  [wo_signs] X_aug=(3700550, 24)  operator=unsigned  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.04063  AUC=0.7878
      round   50  λ=0.0333  ρ=0.85  val AP=0.04105  AUC=0.7890
      round   75  λ=0.0500  ρ=0.85  val AP=0.04150  AUC=0.7893
      round  100  λ=0.0500  ρ=0.85  val AP=0.04157  AUC=0.7887
      round  125  λ=0.0500  ρ=0.85  val AP=0.04167  AUC=0.7886
      round  150  λ=0.0500  ρ=0.85  val AP=0.04175  AUC=0.7885
      round  175  λ=0.0500  ρ=0.85  val AP=0.04164  AUC=0.7881
        ΣH 監督=311,242.5  拓撲=12,066.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0377, 0.0429]
        best_round=144  val AP=0.04161  test AP=0.04004  test AUC=0.7673  alerts=10,438
        base_loss=WeightedBCE(pos_weight=87.1731)  凸=True  初始 ΣH≈16,849.2  （需 ≥ 10）
  [wo_mu] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.04063  AUC=0.7878
      round   50  λ=0.0333  ρ=0.85  val AP=0.04121  AUC=0.7892
      round   75  λ=0.0500  ρ=0.85  val AP=0.04150  AUC=0.7894
      round  100  λ=0.0500  ρ=0.85  val AP=0.04159  AUC=0.7890
      round  125  λ=0.0500  ρ=0.85  val AP=0.04170  AUC=0.7889
      round  150  λ=0.0500  ρ=0.85  val AP=0.04176  AUC=0.7887
      round  175  λ=0.0500  ρ=0.85  val AP=0.04166  AUC=0.7882
        ΣH 監督=311,352.3  拓撲=12,066.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0377, 0.0428]
        best_round=152  val AP=0.04164  test AP=0.04003  test AUC=0.7670  alerts=11,694
        base_loss=WeightedBCE(pos_weight=87.1731)  凸=True  初始 ΣH≈16,849.2  （需 ≥ 10）
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.04063  AUC=0.7878
      round   50  λ=0.0333  ρ=0.85  val AP=0.04119  AUC=0.7889
      round   75  λ=0.0500  ρ=0.85  val AP=0.04153  AUC=0.7891
      round  100  λ=0.0500  ρ=0.85  val AP=0.04154  AUC=0.7887
      round  125  λ=0.0500  ρ=0.85  val AP=0.04158  AUC=0.7886
      round  150  λ=0.0500  ρ=0.85  val AP=0.04150  AUC=0.7882
      round  175  λ=0.0500  ρ=0.85  val AP=0.04154  AUC=0.7879
        ΣH 監督=308,065.3  拓撲=12,066.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0378, 0.0432]
        best_round=137  val AP=0.04156  test AP=0.04027  test AUC=0.7668  alerts=14,238
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✓ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/ablation/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 5 個 arm
        base_loss=WeightedBCE(pos_weight=78.0273)  凸=True  初始 ΣH≈21,166.0  （需 ≥ 10）
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.02708  AUC=0.7213
      round   50  λ=0.0000  ρ=0.85  val AP=0.02762  AUC=0.7231
      round   75  λ=0.0000  ρ=0.85  val AP=0.02836  AUC=0.7233
      round  100  λ=0.0000  ρ=0.85  val AP=0.02835  AUC=0.7233
      round  125  λ=0.0000  ρ=0.85  val AP=0.02849  AUC=0.7232
      round  150  λ=0.0000  ρ=0.85  val AP=0.02865  AUC=0.7236
      round  175  λ=0.0000  ρ=0.85  val AP=0.02892  AUC=0.7237
      round  200  λ=0.0000  ρ=0.85  val AP=0.02871  AUC=0.7240
        ΣH 監督=350,545.6  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0259, 0.0301]
        best_round=170  val AP=0.02846  test AP=0.02717  test AUC=0.7199  alerts=18,442
        base_loss=WeightedBCE(pos_weight=78.0273)  凸=True  初始 ΣH≈21,166.0  （需 ≥ 10）
  [wo_laplacian] X_aug=(3700550, 24)  operator=none  λ_base=0.0  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.03672  AUC=0.7732
      round   50  λ=0.0000  ρ=0.85  val AP=0.03725  AUC=0.7745
      round   75  λ=0.0000  ρ=0.85  val AP=0.03756  AUC=0.7754
      round  100  λ=0.0000  ρ=0.85  val AP=0.03791  AUC=0.7763
      round  125  λ=0.0000  ρ=0.85  val AP=0.03821  AUC=0.7769
      round  150  λ=0.0000  ρ=0.85  val AP=0.03844  AUC=0.7773
      round  175  λ=0.0000  ρ=0.85  val AP=0.03828  AUC=0.7776
      round  200  λ=0.0000  ρ=0.85  val AP=0.03839  AUC=0.7778
        ΣH 監督=330,445.6  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0347, 0.0400]
        best_round=163  val AP=0.03843  test AP=0.03711  test AUC=0.7740  alerts=12,372
        base_loss=WeightedBCE(pos_weight=78.0273)  凸=True  初始 ΣH≈21,166.0  （需 ≥ 10）
  [wo_signs] X_aug=(3700550, 24)  operator=unsigned  λ_base=0.05  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.03672  AUC=0.7732
      round   50  λ=0.0333  ρ=0.85  val AP=0.03712  AUC=0.7745
      round   75  λ=0.0500  ρ=0.85  val AP=0.03722  AUC=0.7757
      round  100  λ=0.0500  ρ=0.85  val AP=0.03792  AUC=0.7767
      round  125  λ=0.0500  ρ=0.85  val AP=0.03812  AUC=0.7771
      round  150  λ=0.0500  ρ=0.85  val AP=0.03831  AUC=0.7774
      round  175  λ=0.0500  ρ=0.85  val AP=0.03848  AUC=0.7776
      round  200  λ=0.0500  ρ=0.85  val AP=0.03884  AUC=0.7778
      round  225  λ=0.0500  ρ=0.85  val AP=0.03893  AUC=0.7778
      round  250  λ=0.0500  ρ=0.85  val AP=0.03897  AUC=0.7778
        ΣH 監督=334,619.4  拓撲=19,538.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0348, 0.0406]
        best_round=233  val AP=0.03897  test AP=0.03749  test AUC=0.7729  alerts=11,765
        base_loss=WeightedBCE(pos_weight=78.0273)  凸=True  初始 ΣH≈21,166.0  （需 ≥ 10）
  [wo_mu] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.03672  AUC=0.7732
      round   50  λ=0.0333  ρ=0.85  val AP=0.03719  AUC=0.7746
      round   75  λ=0.0500  ρ=0.85  val AP=0.03751  AUC=0.7756
      round  100  λ=0.0500  ρ=0.85  val AP=0.03791  AUC=0.7765
      round  125  λ=0.0500  ρ=0.85  val AP=0.03786  AUC=0.7767
      round  150  λ=0.0500  ρ=0.85  val AP=0.03845  AUC=0.7772
      round  175  λ=0.0500  ρ=0.85  val AP=0.03844  AUC=0.7774
      round  200  λ=0.0500  ρ=0.85  val AP=0.03875  AUC=0.7775
      round  225  λ=0.0500  ρ=0.85  val AP=0.03893  AUC=0.7777
      round  250  λ=0.0500  ρ=0.85  val AP=0.03883  AUC=0.7775
        ΣH 監督=335,425.1  拓撲=19,538.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0351, 0.0409]
        best_round=233  val AP=0.03890  test AP=0.03776  test AUC=0.7736  alerts=12,133
        base_loss=WeightedBCE(pos_weight=78.0273)  凸=True  初始 ΣH≈21,166.0  （需 ≥ 10）
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.03672  AUC=0.7732
      round   50  λ=0.0333  ρ=0.85  val AP=0.03711  AUC=0.7745
      round   75  λ=0.0500  ρ=0.85  val AP=0.03739  AUC=0.7758
      round  100  λ=0.0500  ρ=0.85  val AP=0.03729  AUC=0.7766
      round  125  λ=0.0500  ρ=0.85  val AP=0.03753  AUC=0.7774
      round  150  λ=0.0500  ρ=0.85  val AP=0.03781  AUC=0.7779
      round  175  λ=0.0500  ρ=0.85  val AP=0.03781  AUC=0.7781
      round  200  λ=0.0500  ρ=0.85  val AP=0.03816  AUC=0.7782
      round  225  λ=0.0500  ρ=0.85  val AP=0.03836  AUC=0.7783
      round  250  λ=0.0500  ρ=0.85  val AP=0.03863  AUC=0.7785
      round  275  λ=0.0500  ρ=0.85  val AP=0.03856  AUC=0.7784
        ΣH 監督=326,772.1  拓撲=19,538.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0348, 0.0404]
        best_round=249  val AP=0.03860  test AP=0.03724  test AUC=0.7721  alerts=9,949
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✓ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/ablation/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 5 個 arm
        base_loss=WeightedBCE(pos_weight=7.45784)  凸=True  初始 ΣH≈5,753.6  （需 ≥ 10）
  [vanilla] X_aug=(203769, 182)  operator=none  λ_base=0.0  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.84612  AUC=0.9626
      round   50  λ=0.0000  ρ=0.85  val AP=0.87374  AUC=0.9676
      round   75  λ=0.0000  ρ=0.85  val AP=0.88155  AUC=0.9699
      round  100  λ=0.0000  ρ=0.85  val AP=0.88327  AUC=0.9703
      round  125  λ=0.0000  ρ=0.85  val AP=0.88607  AUC=0.9708
      round  150  λ=0.0000  ρ=0.85  val AP=0.88783  AUC=0.9711
      round  175  λ=0.0000  ρ=0.85  val AP=0.89013  AUC=0.9715
      round  200  λ=0.0000  ρ=0.85  val AP=0.89156  AUC=0.9716
      round  225  λ=0.0000  ρ=0.85  val AP=0.89280  AUC=0.9719
      round  250  λ=0.0000  ρ=0.85  val AP=0.89341  AUC=0.9721
      round  275  λ=0.0000  ρ=0.85  val AP=0.89471  AUC=0.9720
      round  300  λ=0.0000  ρ=0.85  val AP=0.89491  AUC=0.9720
        ΣH 監督=2,789.4  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.1832, 0.2999]
        best_round=284  val AP=0.89491  test AP=0.23489  test AUC=0.9123  alerts=42
        base_loss=WeightedBCE(pos_weight=7.45784)  凸=True  初始 ΣH≈5,753.6  （需 ≥ 10）
  [wo_laplacian] X_aug=(203769, 189)  operator=none  λ_base=0.0  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.82064  AUC=0.9573
      round   50  λ=0.0000  ρ=0.85  val AP=0.86323  AUC=0.9654
      round   75  λ=0.0000  ρ=0.85  val AP=0.87719  AUC=0.9674
      round  100  λ=0.0000  ρ=0.85  val AP=0.88453  AUC=0.9678
      round  125  λ=0.0000  ρ=0.85  val AP=0.88644  AUC=0.9683
      round  150  λ=0.0000  ρ=0.85  val AP=0.88798  AUC=0.9685
      round  175  λ=0.0000  ρ=0.85  val AP=0.88811  AUC=0.9687
      round  200  λ=0.0000  ρ=0.85  val AP=0.88922  AUC=0.9692
      round  225  λ=0.0000  ρ=0.85  val AP=0.88990  AUC=0.9691
      round  250  λ=0.0000  ρ=0.85  val AP=0.89063  AUC=0.9688
      round  275  λ=0.0000  ρ=0.85  val AP=0.89244  AUC=0.9688
      round  300  λ=0.0000  ρ=0.85  val AP=0.89321  AUC=0.9688
        ΣH 監督=2,585.9  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.2060, 0.3383]
        best_round=299  val AP=0.89321  test AP=0.26630  test AUC=0.9219  alerts=45
        base_loss=WeightedBCE(pos_weight=7.45784)  凸=True  初始 ΣH≈5,753.6  （需 ≥ 10）
  [wo_signs] X_aug=(203769, 189)  operator=unsigned  λ_base=0.05  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.81812  AUC=0.9559
      round   50  λ=0.0500  ρ=0.85  val AP=0.85474  AUC=0.9639
      round   75  λ=0.0500  ρ=0.85  val AP=0.86747  AUC=0.9635
      round  100  λ=0.0500  ρ=0.85  val AP=0.87790  AUC=0.9643
      round  125  λ=0.0500  ρ=0.85  val AP=0.88247  AUC=0.9648
      round  150  λ=0.0500  ρ=0.85  val AP=0.88314  AUC=0.9643
      round  175  λ=0.0500  ρ=0.85  val AP=0.88438  AUC=0.9644
      round  200  λ=0.0500  ρ=0.85  val AP=0.88491  AUC=0.9640
      round  225  λ=0.0500  ρ=0.85  val AP=0.88584  AUC=0.9641
      round  250  λ=0.0500  ρ=0.85  val AP=0.88638  AUC=0.9636
      round  275  λ=0.0500  ρ=0.85  val AP=0.88697  AUC=0.9629
      round  300  λ=0.0500  ρ=0.85  val AP=0.88702  AUC=0.9624
        ΣH 監督=2,914.8  拓撲=478.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.1569, 0.2660]
        best_round=290  val AP=0.88702  test AP=0.20617  test AUC=0.9131  alerts=55
        base_loss=WeightedBCE(pos_weight=7.45784)  凸=True  初始 ΣH≈5,753.6  （需 ≥ 10）
  [wo_mu] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.81708  AUC=0.9555
      round   50  λ=0.0500  ρ=0.85  val AP=0.85010  AUC=0.9625
      round   75  λ=0.0500  ρ=0.85  val AP=0.86819  AUC=0.9641
      round  100  λ=0.0500  ρ=0.85  val AP=0.87775  AUC=0.9642
      round  125  λ=0.0500  ρ=0.85  val AP=0.88284  AUC=0.9646
      round  150  λ=0.0500  ρ=0.85  val AP=0.88350  AUC=0.9638
      round  175  λ=0.0500  ρ=0.85  val AP=0.88481  AUC=0.9641
      round  200  λ=0.0500  ρ=0.85  val AP=0.88558  AUC=0.9641
      round  225  λ=0.0500  ρ=0.85  val AP=0.88612  AUC=0.9640
      round  250  λ=0.0500  ρ=0.85  val AP=0.88728  AUC=0.9639
      round  275  λ=0.0500  ρ=0.85  val AP=0.88798  AUC=0.9635
      round  300  λ=0.0500  ρ=0.85  val AP=0.88806  AUC=0.9628
        ΣH 監督=3,005.9  拓撲=478.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.1573, 0.2692]
        best_round=288  val AP=0.88806  test AP=0.20730  test AUC=0.9095  alerts=56
        base_loss=WeightedBCE(pos_weight=7.45784)  凸=True  初始 ΣH≈5,753.6  （需 ≥ 10）
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.81707  AUC=0.9555
      round   50  λ=0.0500  ρ=0.85  val AP=0.85498  AUC=0.9639
      round   75  λ=0.0500  ρ=0.85  val AP=0.86840  AUC=0.9637
      round  100  λ=0.0500  ρ=0.85  val AP=0.87821  AUC=0.9647
      round  125  λ=0.0500  ρ=0.85  val AP=0.88265  AUC=0.9651
      round  150  λ=0.0500  ρ=0.85  val AP=0.88328  AUC=0.9648
      round  175  λ=0.0500  ρ=0.85  val AP=0.88442  AUC=0.9651
      round  200  λ=0.0500  ρ=0.85  val AP=0.88501  AUC=0.9647
      round  225  λ=0.0500  ρ=0.85  val AP=0.88636  AUC=0.9650
      round  250  λ=0.0500  ρ=0.85  val AP=0.88714  AUC=0.9646
      round  275  λ=0.0500  ρ=0.85  val AP=0.88781  AUC=0.9642
      round  300  λ=0.0500  ρ=0.85  val AP=0.88794  AUC=0.9636
        ΣH 監督=2,926.2  拓撲=478.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.1576, 0.2619]
        best_round=288  val AP=0.88794  test AP=0.20482  test AUC=0.9149  alerts=38
[3/3] 方向性驗收
      ✓ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/ablation/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 5 個 arm
        base_loss=WeightedBCE(pos_weight=9.24356)  凸=True  初始 ΣH≈5,182.1  （需 ≥ 10）
  [vanilla] X_aug=(203769, 182)  operator=none  λ_base=0.0  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.97242  AUC=0.9956
      round   50  λ=0.0000  ρ=0.85  val AP=0.97444  AUC=0.9960
      round   75  λ=0.0000  ρ=0.85  val AP=0.97582  AUC=0.9962
      round  100  λ=0.0000  ρ=0.85  val AP=0.97796  AUC=0.9966
      round  125  λ=0.0000  ρ=0.85  val AP=0.98023  AUC=0.9971
      round  150  λ=0.0000  ρ=0.85  val AP=0.98180  AUC=0.9974
      round  175  λ=0.0000  ρ=0.85  val AP=0.98347  AUC=0.9976
      round  200  λ=0.0000  ρ=0.85  val AP=0.98491  AUC=0.9978
      round  225  λ=0.0000  ρ=0.85  val AP=0.98590  AUC=0.9980
      round  250  λ=0.0000  ρ=0.85  val AP=0.98709  AUC=0.9982
      round  275  λ=0.0000  ρ=0.85  val AP=0.98804  AUC=0.9983
      round  300  λ=0.0000  ρ=0.85  val AP=0.98860  AUC=0.9984
        ΣH 監督=3,798.7  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9656, 0.9817]
        best_round=299  val AP=0.98860  test AP=0.97436  test AUC=0.9946  alerts=641
        base_loss=WeightedBCE(pos_weight=9.24356)  凸=True  初始 ΣH≈5,182.1  （需 ≥ 10）
  [wo_laplacian] X_aug=(203769, 189)  operator=none  λ_base=0.0  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.97687  AUC=0.9962
      round   50  λ=0.0000  ρ=0.85  val AP=0.97650  AUC=0.9962
        ΣH 監督=9,080.7  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9554, 0.9740]
        best_round=22  val AP=0.97669  test AP=0.96529  test AUC=0.9932  alerts=607
        base_loss=WeightedBCE(pos_weight=9.24356)  凸=True  初始 ΣH≈5,182.1  （需 ≥ 10）
  [wo_signs] X_aug=(203769, 189)  operator=unsigned  λ_base=0.05  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.97691  AUC=0.9962
      round   50  λ=0.0500  ρ=0.85  val AP=0.97612  AUC=0.9961
        ΣH 監督=9,080.7  拓撲=219.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9571, 0.9750]
        best_round=26  val AP=0.97647  test AP=0.96673  test AUC=0.9935  alerts=618
        base_loss=WeightedBCE(pos_weight=9.24356)  凸=True  初始 ΣH≈5,182.1  （需 ≥ 10）
  [wo_mu] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.97692  AUC=0.9962
      round   50  λ=0.0500  ρ=0.85  val AP=0.97654  AUC=0.9962
        ΣH 監督=9,073.3  拓撲=231.4  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9576, 0.9753]
        best_round=27  val AP=0.97695  test AP=0.96707  test AUC=0.9936  alerts=616
        base_loss=WeightedBCE(pos_weight=9.24356)  凸=True  初始 ΣH≈5,182.1  （需 ≥ 10）
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.97693  AUC=0.9962
      round   50  λ=0.0500  ρ=0.85  val AP=0.97621  AUC=0.9961
        ΣH 監督=9,080.7  拓撲=219.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9573, 0.9751]
        best_round=26  val AP=0.97670  test AP=0.96692  test AUC=0.9935  alerts=617
[3/3] 方向性驗收
      ✓ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/ablation/elliptic/random/training_report.json
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for ds in amazon yelpchi; do
  python -m model.run_train --dataset $ds --protocol random --arm all \
      --out-root data/phase46/ablation
done
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 5 個 arm
        base_loss=WeightedBCE(pos_weight=13.564)  凸=True  初始 ΣH≈569.0  （需 ≥ 10）
  [vanilla] X_aug=(11944, 25)  operator=none  λ_base=0.0  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.89722  AUC=0.9876
      round   50  λ=0.0000  ρ=0.85  val AP=0.90031  AUC=0.9879
      round   75  λ=0.0000  ρ=0.85  val AP=0.92462  AUC=0.9881
      round  100  λ=0.0000  ρ=0.85  val AP=0.92447  AUC=0.9879
      round  125  λ=0.0000  ρ=0.85  val AP=0.92390  AUC=0.9874
        ΣH 監督=1,077.4  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.8784, 0.9346]
        best_round=94  val AP=0.92390  test AP=0.89712  test AUC=0.9848  alerts=282
        base_loss=WeightedBCE(pos_weight=13.564)  凸=True  初始 ΣH≈569.0  （需 ≥ 10）
  [wo_laplacian] X_aug=(11944, 32)  operator=none  λ_base=0.0  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.90808  AUC=0.9900
      round   50  λ=0.0000  ρ=0.85  val AP=0.90851  AUC=0.9899
        ΣH 監督=1,261.6  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.8716, 0.9315]
        best_round=35  val AP=0.90949  test AP=0.90549  test AUC=0.9823  alerts=270
        base_loss=WeightedBCE(pos_weight=13.564)  凸=True  初始 ΣH≈569.0  （需 ≥ 10）
  [wo_signs] X_aug=(11944, 32)  operator=unsigned  λ_base=0.05  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.90979  AUC=0.9901
      round   50  λ=0.0500  ρ=0.85  val AP=0.93674  AUC=0.9905
      round   75  λ=0.0500  ρ=0.85  val AP=0.93689  AUC=0.9906
        ΣH 監督=1,189.2  拓撲=238.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.8731, 0.9316]
        best_round=68  val AP=0.93539  test AP=0.90495  test AUC=0.9790  alerts=273
        base_loss=WeightedBCE(pos_weight=13.564)  凸=True  初始 ΣH≈569.0  （需 ≥ 10）
  [wo_mu] X_aug=(11944, 32)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.90891  AUC=0.9901
      round   50  λ=0.0500  ρ=0.85  val AP=0.90972  AUC=0.9898
      round   75  λ=0.0500  ρ=0.85  val AP=0.93032  AUC=0.9899
      round  100  λ=0.0500  ρ=0.85  val AP=0.93156  AUC=0.9895
      round  125  λ=0.0500  ρ=0.85  val AP=0.93459  AUC=0.9890
      round  150  λ=0.0500  ρ=0.85  val AP=0.93278  AUC=0.9879
        ΣH 監督=1,115.5  拓撲=238.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.8755, 0.9321]
        best_round=120  val AP=0.93277  test AP=0.90606  test AUC=0.9769  alerts=295
        base_loss=WeightedBCE(pos_weight=13.564)  凸=True  初始 ΣH≈569.0  （需 ≥ 10）
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.05  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.90975  AUC=0.9901
      round   50  λ=0.0500  ρ=0.85  val AP=0.93613  AUC=0.9904
      round   75  λ=0.0500  ρ=0.85  val AP=0.93584  AUC=0.9903
        ΣH 監督=1,207.0  拓撲=238.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.8740, 0.9326]
        best_round=62  val AP=0.93606  test AP=0.90625  test AUC=0.9820  alerts=290
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✓ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/ablation/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 5 個 arm
        base_loss=WeightedBCE(pos_weight=5.88207)  凸=True  初始 ΣH≈3,902.3  （需 ≥ 10）
  [vanilla] X_aug=(45954, 32)  operator=none  λ_base=0.0  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.62428  AUC=0.8813
      round   50  λ=0.0000  ρ=0.85  val AP=0.64167  AUC=0.8857
      round   75  λ=0.0000  ρ=0.85  val AP=0.64913  AUC=0.8888
      round  100  λ=0.0000  ρ=0.85  val AP=0.66293  AUC=0.8922
      round  125  λ=0.0000  ρ=0.85  val AP=0.67556  AUC=0.8962
      round  150  λ=0.0000  ρ=0.85  val AP=0.69039  AUC=0.9006
      round  175  λ=0.0000  ρ=0.85  val AP=0.69953  AUC=0.9033
      round  200  λ=0.0000  ρ=0.85  val AP=0.70728  AUC=0.9062
      round  225  λ=0.0000  ρ=0.85  val AP=0.71380  AUC=0.9084
      round  250  λ=0.0000  ρ=0.85  val AP=0.72030  AUC=0.9107
      round  275  λ=0.0000  ρ=0.85  val AP=0.72695  AUC=0.9128
      round  300  λ=0.0000  ρ=0.85  val AP=0.73235  AUC=0.9145
        ΣH 監督=5,267.4  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7213, 0.7533]
        best_round=299  val AP=0.73235  test AP=0.73781  test AUC=0.9180  alerts=2,642
        base_loss=WeightedBCE(pos_weight=5.88207)  凸=True  初始 ΣH≈3,902.3  （需 ≥ 10）
  [wo_laplacian] X_aug=(45954, 39)  operator=none  λ_base=0.0  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.64674  AUC=0.8889
      round   50  λ=0.0000  ρ=0.85  val AP=0.66679  AUC=0.8948
      round   75  λ=0.0000  ρ=0.85  val AP=0.67243  AUC=0.8973
      round  100  λ=0.0000  ρ=0.85  val AP=0.67988  AUC=0.8995
      round  125  λ=0.0000  ρ=0.85  val AP=0.69076  AUC=0.9037
      round  150  λ=0.0000  ρ=0.85  val AP=0.69950  AUC=0.9062
      round  175  λ=0.0000  ρ=0.85  val AP=0.71104  AUC=0.9098
      round  200  λ=0.0000  ρ=0.85  val AP=0.72084  AUC=0.9130
      round  225  λ=0.0000  ρ=0.85  val AP=0.72871  AUC=0.9155
      round  250  λ=0.0000  ρ=0.85  val AP=0.73596  AUC=0.9174
      round  275  λ=0.0000  ρ=0.85  val AP=0.74311  AUC=0.9198
      round  300  λ=0.0000  ρ=0.85  val AP=0.74844  AUC=0.9216
        ΣH 監督=5,206.2  拓撲=0.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7376, 0.7674]
        best_round=299  val AP=0.74844  test AP=0.75365  test AUC=0.9248  alerts=2,997
        base_loss=WeightedBCE(pos_weight=5.88207)  凸=True  初始 ΣH≈3,902.3  （需 ≥ 10）
  [wo_signs] X_aug=(45954, 39)  operator=unsigned  λ_base=0.05  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.64722  AUC=0.8892
      round   50  λ=0.0500  ρ=0.85  val AP=0.66810  AUC=0.8955
      round   75  λ=0.0500  ρ=0.85  val AP=0.67740  AUC=0.8992
      round  100  λ=0.0500  ρ=0.85  val AP=0.68811  AUC=0.9024
      round  125  λ=0.0500  ρ=0.85  val AP=0.70100  AUC=0.9065
      round  150  λ=0.0500  ρ=0.85  val AP=0.70859  AUC=0.9090
      round  175  λ=0.0500  ρ=0.85  val AP=0.71861  AUC=0.9123
      round  200  λ=0.0500  ρ=0.85  val AP=0.72557  AUC=0.9151
      round  225  λ=0.0500  ρ=0.85  val AP=0.73329  AUC=0.9177
      round  250  λ=0.0500  ρ=0.85  val AP=0.74083  AUC=0.9199
      round  275  λ=0.0500  ρ=0.85  val AP=0.74725  AUC=0.9220
      round  300  λ=0.0500  ρ=0.85  val AP=0.75362  AUC=0.9240
        ΣH 監督=5,541.3  拓撲=917.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7418, 0.7707]
        best_round=299  val AP=0.75362  test AP=0.75670  test AUC=0.9259  alerts=2,749
        base_loss=WeightedBCE(pos_weight=5.88207)  凸=True  初始 ΣH≈3,902.3  （需 ≥ 10）
  [wo_mu] X_aug=(45954, 39)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.64717  AUC=0.8890
      round   50  λ=0.0500  ρ=0.85  val AP=0.66619  AUC=0.8947
      round   75  λ=0.0500  ρ=0.85  val AP=0.67350  AUC=0.8981
      round  100  λ=0.0500  ρ=0.85  val AP=0.68164  AUC=0.9006
      round  125  λ=0.0500  ρ=0.85  val AP=0.69311  AUC=0.9043
      round  150  λ=0.0500  ρ=0.85  val AP=0.70180  AUC=0.9070
      round  175  λ=0.0500  ρ=0.85  val AP=0.71268  AUC=0.9105
      round  200  λ=0.0500  ρ=0.85  val AP=0.72243  AUC=0.9140
      round  225  λ=0.0500  ρ=0.85  val AP=0.73034  AUC=0.9164
      round  250  λ=0.0500  ρ=0.85  val AP=0.73861  AUC=0.9189
      round  275  λ=0.0500  ρ=0.85  val AP=0.74426  AUC=0.9209
      round  300  λ=0.0500  ρ=0.85  val AP=0.75210  AUC=0.9234
        ΣH 監督=5,604.6  拓撲=917.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7428, 0.7724]
        best_round=299  val AP=0.75210  test AP=0.75824  test AUC=0.9265  alerts=2,503
        base_loss=WeightedBCE(pos_weight=5.88207)  凸=True  初始 ΣH≈3,902.3  （需 ≥ 10）
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.05  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.64721  AUC=0.8890
      round   50  λ=0.0500  ρ=0.85  val AP=0.66860  AUC=0.8948
      round   75  λ=0.0500  ρ=0.85  val AP=0.67614  AUC=0.8977
      round  100  λ=0.0500  ρ=0.85  val AP=0.68486  AUC=0.9000
      round  125  λ=0.0500  ρ=0.85  val AP=0.69781  AUC=0.9044
      round  150  λ=0.0500  ρ=0.85  val AP=0.71013  AUC=0.9082
      round  175  λ=0.0500  ρ=0.85  val AP=0.71972  AUC=0.9116
      round  200  λ=0.0500  ρ=0.85  val AP=0.72939  AUC=0.9145
      round  225  λ=0.0500  ρ=0.85  val AP=0.73680  AUC=0.9168
      round  250  λ=0.0500  ρ=0.85  val AP=0.74395  AUC=0.9190
      round  275  λ=0.0500  ρ=0.85  val AP=0.74919  AUC=0.9209
      round  300  λ=0.0500  ρ=0.85  val AP=0.75489  AUC=0.9228
        ΣH 監督=5,410.5  拓撲=917.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7457, 0.7751]
        best_round=299  val AP=0.75489  test AP=0.76120  test AUC=0.9267  alerts=2,755
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✓ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/ablation/yelpchi/random/training_report.json


# 5.3 雙通道 × λ_neg 的二維掃描

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lnr in 1 2 5 10 20; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm full \
      --channels dual --lambda-neg-ratio $lnr --base-lambda 0.005 \
      --num-rounds 300 --out-root data/phase46/dual_lnr$lnr
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=87.1731)  凸=True  初始 ΣH≈16,849.2  （需 ≥ 10）
        dual-channel：正邊 2,586,696 / 負邊 997,096  排斥曾被稀釋的節點 90,569
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.04063  AUC=0.7878
      round   50  λ=0.0033  ρ=0.85  val AP=0.04122  AUC=0.7890
      round   75  λ=0.0050  ρ=0.85  val AP=0.04156  AUC=0.7895
      round  100  λ=0.0050  ρ=0.85  val AP=0.04180  AUC=0.7894
      round  125  λ=0.0050  ρ=0.85  val AP=0.04181  AUC=0.7893
      round  150  λ=0.0050  ρ=0.85  val AP=0.04185  AUC=0.7892
      round  175  λ=0.0050  ρ=0.85  val AP=0.04174  AUC=0.7888
        ΣH 監督=307,627.4  拓撲=4,583.4  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0377, 0.0427]
        best_round=158  val AP=0.04172  test AP=0.03997  test AUC=0.7670  alerts=13,426
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr1/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=87.1731)  凸=True  初始 ΣH≈16,849.2  （需 ≥ 10）
        dual-channel：正邊 2,586,696 / 負邊 997,096  排斥曾被稀釋的節點 90,569
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.04063  AUC=0.7878
      round   50  λ=0.0033  ρ=0.85  val AP=0.04140  AUC=0.7890
      round   75  λ=0.0050  ρ=0.85  val AP=0.04159  AUC=0.7896
      round  100  λ=0.0050  ρ=0.85  val AP=0.04173  AUC=0.7894
      round  125  λ=0.0050  ρ=0.85  val AP=0.04184  AUC=0.7895
      round  150  λ=0.0050  ρ=0.85  val AP=0.04191  AUC=0.7893
      round  175  λ=0.0050  ρ=0.85  val AP=0.04178  AUC=0.7890
        ΣH 監督=307,625.2  拓撲=6,079.5  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0374, 0.0425]
        best_round=148  val AP=0.04177  test AP=0.03976  test AUC=0.7667  alerts=19,838
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr2/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=87.1731)  凸=True  初始 ΣH≈16,849.2  （需 ≥ 10）
        dual-channel：正邊 2,586,696 / 負邊 997,096  排斥曾被稀釋的節點 90,569
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.04063  AUC=0.7878
      round   50  λ=0.0033  ρ=0.85  val AP=0.04090  AUC=0.7888
      round   75  λ=0.0050  ρ=0.85  val AP=0.04145  AUC=0.7897
      round  100  λ=0.0050  ρ=0.85  val AP=0.04172  AUC=0.7900
      round  125  λ=0.0050  ρ=0.85  val AP=0.04169  AUC=0.7899
      round  150  λ=0.0050  ρ=0.85  val AP=0.04157  AUC=0.7898
        ΣH 監督=308,575.7  拓撲=10,567.9  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0377, 0.0429]
        best_round=114  val AP=0.04159  test AP=0.04009  test AUC=0.7680  alerts=17,616
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr5/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=87.1731)  凸=True  初始 ΣH≈16,849.2  （需 ≥ 10）
        dual-channel：正邊 2,586,696 / 負邊 997,096  排斥曾被稀釋的節點 90,569
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.04063  AUC=0.7878
      round   50  λ=0.0033  ρ=0.85  val AP=0.04090  AUC=0.7889
      round   75  λ=0.0050  ρ=0.85  val AP=0.04130  AUC=0.7896
      round  100  λ=0.0050  ρ=0.85  val AP=0.04131  AUC=0.7895
      round  125  λ=0.0050  ρ=0.85  val AP=0.04159  AUC=0.7897
      round  150  λ=0.0050  ρ=0.85  val AP=0.04157  AUC=0.7897
      round  175  λ=0.0050  ρ=0.85  val AP=0.04162  AUC=0.7896
      round  200  λ=0.0050  ρ=0.85  val AP=0.04162  AUC=0.7894
        ΣH 監督=303,536.8  拓撲=18,048.4  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0373, 0.0423]
        best_round=178  val AP=0.04161  test AP=0.03965  test AUC=0.7668  alerts=15,589
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr10/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=87.1731)  凸=True  初始 ΣH≈16,849.2  （需 ≥ 10）
        dual-channel：正邊 2,586,696 / 負邊 997,096  排斥曾被稀釋的節點 90,569
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.04063  AUC=0.7878
      round   50  λ=0.0033  ρ=0.85  val AP=0.04105  AUC=0.7893
      round   75  λ=0.0050  ρ=0.85  val AP=0.04132  AUC=0.7899
      round  100  λ=0.0050  ρ=0.85  val AP=0.04163  AUC=0.7901
      round  125  λ=0.0050  ρ=0.85  val AP=0.04182  AUC=0.7903
      round  150  λ=0.0050  ρ=0.85  val AP=0.04190  AUC=0.7901
      round  175  λ=0.0050  ρ=0.85  val AP=0.04194  AUC=0.7899
      round  200  λ=0.0050  ρ=0.85  val AP=0.04183  AUC=0.7896
        ΣH 監督=299,803.3  拓撲=33,009.5  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0372, 0.0425]
        best_round=161  val AP=0.04178  test AP=0.03966  test AUC=0.7673  alerts=17,826
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr20/dgraphfin/oot/training_report.json
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lnr in 1 2 5 10 20; do
  python -m model.run_train --dataset dgraphfin --protocol random --arm full \
      --channels dual --lambda-neg-ratio $lnr --base-lambda 0.005 \
      --num-rounds 300 --out-root data/phase46/dual_lnr$lnr
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=78.0273)  凸=True  初始 ΣH≈21,166.0  （需 ≥ 10）
        dual-channel：正邊 5,846,816 / 負邊 2,147,704  排斥曾被稀釋的節點 264,847
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.03672  AUC=0.7732
      round   50  λ=0.0033  ρ=0.85  val AP=0.03730  AUC=0.7745
      round   75  λ=0.0050  ρ=0.85  val AP=0.03737  AUC=0.7754
      round  100  λ=0.0050  ρ=0.85  val AP=0.03791  AUC=0.7764
      round  125  λ=0.0050  ρ=0.85  val AP=0.03802  AUC=0.7769
      round  150  λ=0.0050  ρ=0.85  val AP=0.03834  AUC=0.7773
      round  175  λ=0.0050  ρ=0.85  val AP=0.03834  AUC=0.7776
      round  200  λ=0.0050  ρ=0.85  val AP=0.03856  AUC=0.7777
      round  225  λ=0.0050  ρ=0.85  val AP=0.03854  AUC=0.7780
        ΣH 監督=329,218.3  拓撲=5,919.7  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0350, 0.0405]
        best_round=186  val AP=0.03854  test AP=0.03751  test AUC=0.7741  alerts=12,143
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr1/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=78.0273)  凸=True  初始 ΣH≈21,166.0  （需 ≥ 10）
        dual-channel：正邊 5,846,816 / 負邊 2,147,704  排斥曾被稀釋的節點 264,847
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.03672  AUC=0.7732
      round   50  λ=0.0033  ρ=0.85  val AP=0.03720  AUC=0.7746
      round   75  λ=0.0050  ρ=0.85  val AP=0.03740  AUC=0.7753
      round  100  λ=0.0050  ρ=0.85  val AP=0.03763  AUC=0.7763
      round  125  λ=0.0050  ρ=0.85  val AP=0.03788  AUC=0.7769
      round  150  λ=0.0050  ρ=0.85  val AP=0.03836  AUC=0.7773
      round  175  λ=0.0050  ρ=0.85  val AP=0.03851  AUC=0.7776
      round  200  λ=0.0050  ρ=0.85  val AP=0.03878  AUC=0.7780
      round  225  λ=0.0050  ρ=0.85  val AP=0.03896  AUC=0.7783
      round  250  λ=0.0050  ρ=0.85  val AP=0.03915  AUC=0.7785
      round  275  λ=0.0050  ρ=0.85  val AP=0.03929  AUC=0.7787
      round  300  λ=0.0050  ρ=0.85  val AP=0.03931  AUC=0.7788
        ΣH 監督=324,559.3  拓撲=8,079.8  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0357, 0.0417]
        best_round=293  val AP=0.03931  test AP=0.03838  test AUC=0.7754  alerts=12,108
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr2/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=78.0273)  凸=True  初始 ΣH≈21,166.0  （需 ≥ 10）
        dual-channel：正邊 5,846,816 / 負邊 2,147,704  排斥曾被稀釋的節點 264,847
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.03672  AUC=0.7732
      round   50  λ=0.0033  ρ=0.85  val AP=0.03705  AUC=0.7743
      round   75  λ=0.0050  ρ=0.85  val AP=0.03704  AUC=0.7749
      round  100  λ=0.0050  ρ=0.85  val AP=0.03741  AUC=0.7754
      round  125  λ=0.0050  ρ=0.85  val AP=0.03746  AUC=0.7759
      round  150  λ=0.0050  ρ=0.85  val AP=0.03750  AUC=0.7762
      round  175  λ=0.0050  ρ=0.85  val AP=0.03788  AUC=0.7765
      round  200  λ=0.0050  ρ=0.85  val AP=0.03812  AUC=0.7769
      round  225  λ=0.0050  ρ=0.85  val AP=0.03824  AUC=0.7772
      round  250  λ=0.0050  ρ=0.85  val AP=0.03813  AUC=0.7773
      round  275  λ=0.0050  ρ=0.85  val AP=0.03832  AUC=0.7773
        ΣH 監督=322,983.9  拓撲=14,560.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0359, 0.0419]
        best_round=254  val AP=0.03833  test AP=0.03850  test AUC=0.7750  alerts=12,421
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr5/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=78.0273)  凸=True  初始 ΣH≈21,166.0  （需 ≥ 10）
        dual-channel：正邊 5,846,816 / 負邊 2,147,704  排斥曾被稀釋的節點 264,847
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.03672  AUC=0.7732
      round   50  λ=0.0033  ρ=0.85  val AP=0.03715  AUC=0.7741
      round   75  λ=0.0050  ρ=0.85  val AP=0.03713  AUC=0.7746
      round  100  λ=0.0050  ρ=0.85  val AP=0.03739  AUC=0.7752
      round  125  λ=0.0050  ρ=0.85  val AP=0.03748  AUC=0.7756
      round  150  λ=0.0050  ρ=0.85  val AP=0.03761  AUC=0.7757
      round  175  λ=0.0050  ρ=0.85  val AP=0.03777  AUC=0.7760
      round  200  λ=0.0050  ρ=0.85  val AP=0.03792  AUC=0.7762
      round  225  λ=0.0050  ρ=0.85  val AP=0.03794  AUC=0.7762
      round  250  λ=0.0050  ρ=0.85  val AP=0.03787  AUC=0.7758
        ΣH 監督=320,131.8  拓撲=25,360.9  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0352, 0.0409]
        best_round=219  val AP=0.03783  test AP=0.03773  test AUC=0.7730  alerts=12,518
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr10/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=78.0273)  凸=True  初始 ΣH≈21,166.0  （需 ≥ 10）
        dual-channel：正邊 5,846,816 / 負邊 2,147,704  排斥曾被稀釋的節點 264,847
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.03672  AUC=0.7732
      round   50  λ=0.0033  ρ=0.85  val AP=0.03703  AUC=0.7740
      round   75  λ=0.0050  ρ=0.85  val AP=0.03689  AUC=0.7740
        ΣH 監督=321,527.6  拓撲=24,263.9  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0343, 0.0398]
        best_round=49  val AP=0.03691  test AP=0.03657  test AUC=0.7707  alerts=15,722
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr20/dgraphfin/random/training_report.json

DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lnr in 1 2 5 10 20; do
  python -m model.run_train --dataset elliptic --protocol oot --arm full \
      --channels dual --lambda-neg-ratio $lnr --base-lambda 0.005 \
      --num-rounds 300 --out-root data/phase46/dual_lnr$lnr
done
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=7.45784)  凸=True  初始 ΣH≈5,753.6  （需 ≥ 10）
        dual-channel：正邊 287,948 / 負邊 61,764  排斥曾被稀釋的節點 14,243
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.005  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.82107  AUC=0.9573
      round   50  λ=0.0050  ρ=0.85  val AP=0.86767  AUC=0.9641
      round   75  λ=0.0050  ρ=0.85  val AP=0.87725  AUC=0.9651
      round  100  λ=0.0050  ρ=0.85  val AP=0.88523  AUC=0.9660
      round  125  λ=0.0050  ρ=0.85  val AP=0.88613  AUC=0.9663
      round  150  λ=0.0050  ρ=0.85  val AP=0.88718  AUC=0.9659
      round  175  λ=0.0050  ρ=0.85  val AP=0.88701  AUC=0.9654
      round  200  λ=0.0050  ρ=0.85  val AP=0.88703  AUC=0.9650
      round  225  λ=0.0050  ρ=0.85  val AP=0.88799  AUC=0.9649
      round  250  λ=0.0050  ρ=0.85  val AP=0.88807  AUC=0.9644
      round  275  λ=0.0050  ρ=0.85  val AP=0.88857  AUC=0.9637
      round  300  λ=0.0050  ρ=0.85  val AP=0.88805  AUC=0.9623
        ΣH 監督=2,763.0  拓撲=194.4  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.2031, 0.3438]
        best_round=275  val AP=0.88805  test AP=0.26626  test AUC=0.9153  alerts=44
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr1/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=7.45784)  凸=True  初始 ΣH≈5,753.6  （需 ≥ 10）
        dual-channel：正邊 287,948 / 負邊 61,764  排斥曾被稀釋的節點 14,243
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.005  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.82110  AUC=0.9573
      round   50  λ=0.0050  ρ=0.85  val AP=0.86947  AUC=0.9642
      round   75  λ=0.0050  ρ=0.85  val AP=0.87705  AUC=0.9662
      round  100  λ=0.0050  ρ=0.85  val AP=0.88515  AUC=0.9678
      round  125  λ=0.0050  ρ=0.85  val AP=0.88631  AUC=0.9675
      round  150  λ=0.0050  ρ=0.85  val AP=0.88797  AUC=0.9677
      round  175  λ=0.0050  ρ=0.85  val AP=0.88841  AUC=0.9675
      round  200  λ=0.0050  ρ=0.85  val AP=0.88891  AUC=0.9673
      round  225  λ=0.0050  ρ=0.85  val AP=0.88940  AUC=0.9671
      round  250  λ=0.0050  ρ=0.85  val AP=0.88954  AUC=0.9666
        ΣH 監督=3,070.9  拓撲=248.3  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.2000, 0.3361]
        best_round=243  val AP=0.88947  test AP=0.26382  test AUC=0.9133  alerts=59
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr2/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=7.45784)  凸=True  初始 ΣH≈5,753.6  （需 ≥ 10）
        dual-channel：正邊 287,948 / 負邊 61,764  排斥曾被稀釋的節點 14,243
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.005  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.82457  AUC=0.9572
      round   50  λ=0.0050  ρ=0.85  val AP=0.86479  AUC=0.9621
      round   75  λ=0.0050  ρ=0.85  val AP=0.87343  AUC=0.9633
      round  100  λ=0.0050  ρ=0.85  val AP=0.87066  AUC=0.9637
        ΣH 監督=7,029.1  拓撲=410.3  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0934, 0.1598]
        best_round=83  val AP=0.86811  test AP=0.12166  test AUC=0.8725  alerts=78
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr5/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=7.45784)  凸=True  初始 ΣH≈5,753.6  （需 ≥ 10）
        dual-channel：正邊 287,948 / 負邊 61,764  排斥曾被稀釋的節點 14,243
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.005  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.82043  AUC=0.9552
      round   50  λ=0.0050  ρ=0.85  val AP=0.86381  AUC=0.9608
      round   75  λ=0.0050  ρ=0.85  val AP=0.87713  AUC=0.9637
      round  100  λ=0.0050  ρ=0.85  val AP=0.87579  AUC=0.9628
        ΣH 監督=7,329.7  拓撲=680.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0769, 0.1172]
        best_round=70  val AP=0.87567  test AP=0.09477  test AUC=0.8582  alerts=95
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr10/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=7.45784)  凸=True  初始 ΣH≈5,753.6  （需 ≥ 10）
        dual-channel：正邊 287,948 / 負邊 61,764  排斥曾被稀釋的節點 14,243
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.005  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.81809  AUC=0.9547
      round   50  λ=0.0050  ρ=0.85  val AP=0.85568  AUC=0.9615
      round   75  λ=0.0050  ρ=0.85  val AP=0.86759  AUC=0.9623
      round  100  λ=0.0050  ρ=0.85  val AP=0.85907  AUC=0.9594
        ΣH 監督=7,116.7  拓撲=1,220.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.0802, 0.1226]
        best_round=73  val AP=0.85840  test AP=0.09945  test AUC=0.8584  alerts=159
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr20/elliptic/oot/training_report.json
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lnr in 1 2 5 10 20; do
  python -m model.run_train --dataset elliptic --protocol random --arm full \
      --channels dual --lambda-neg-ratio $lnr --base-lambda 0.005 \
      --num-rounds 300 --out-root data/phase46/dual_lnr$lnr
done
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=9.24356)  凸=True  初始 ΣH≈5,182.1  （需 ≥ 10）
        dual-channel：正邊 384,174 / 負邊 84,536  排斥曾被稀釋的節點 19,253
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.005  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.97689  AUC=0.9962
      round   50  λ=0.0050  ρ=0.85  val AP=0.97799  AUC=0.9965
      round   75  λ=0.0050  ρ=0.85  val AP=0.97948  AUC=0.9968
      round  100  λ=0.0050  ρ=0.85  val AP=0.98063  AUC=0.9970
      round  125  λ=0.0050  ρ=0.85  val AP=0.98235  AUC=0.9973
      round  150  λ=0.0050  ρ=0.85  val AP=0.98408  AUC=0.9976
      round  175  λ=0.0050  ρ=0.85  val AP=0.98513  AUC=0.9978
      round  200  λ=0.0050  ρ=0.85  val AP=0.98635  AUC=0.9980
      round  225  λ=0.0050  ρ=0.85  val AP=0.98721  AUC=0.9982
      round  250  λ=0.0050  ρ=0.85  val AP=0.98827  AUC=0.9983
      round  275  λ=0.0050  ρ=0.85  val AP=0.98894  AUC=0.9984
      round  300  λ=0.0050  ρ=0.85  val AP=0.98925  AUC=0.9985
        ΣH 監督=3,975.9  拓撲=199.9  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9703, 0.9850]
        best_round=298  val AP=0.98925  test AP=0.97808  test AUC=0.9954  alerts=630
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr1/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=9.24356)  凸=True  初始 ΣH≈5,182.1  （需 ≥ 10）
        dual-channel：正邊 384,174 / 負邊 84,536  排斥曾被稀釋的節點 19,253
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.005  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.97688  AUC=0.9962
      round   50  λ=0.0050  ρ=0.85  val AP=0.97833  AUC=0.9966
      round   75  λ=0.0050  ρ=0.85  val AP=0.97961  AUC=0.9968
      round  100  λ=0.0050  ρ=0.85  val AP=0.98064  AUC=0.9970
      round  125  λ=0.0050  ρ=0.85  val AP=0.98185  AUC=0.9972
      round  150  λ=0.0050  ρ=0.85  val AP=0.98315  AUC=0.9975
      round  175  λ=0.0050  ρ=0.85  val AP=0.98408  AUC=0.9976
      round  200  λ=0.0050  ρ=0.85  val AP=0.98479  AUC=0.9977
      round  225  λ=0.0050  ρ=0.85  val AP=0.98562  AUC=0.9978
      round  250  λ=0.0050  ρ=0.85  val AP=0.98661  AUC=0.9980
      round  275  λ=0.0050  ρ=0.85  val AP=0.98699  AUC=0.9981
      round  300  λ=0.0050  ρ=0.85  val AP=0.98709  AUC=0.9981
        ΣH 監督=3,940.6  拓撲=254.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9678, 0.9831]
        best_round=298  val AP=0.98709  test AP=0.97573  test AUC=0.9948  alerts=612
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr2/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=9.24356)  凸=True  初始 ΣH≈5,182.1  （需 ≥ 10）
        dual-channel：正邊 384,174 / 負邊 84,536  排斥曾被稀釋的節點 19,253
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.005  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.97702  AUC=0.9962
      round   50  λ=0.0050  ρ=0.85  val AP=0.97722  AUC=0.9964
      round   75  λ=0.0050  ρ=0.85  val AP=0.97894  AUC=0.9967
      round  100  λ=0.0050  ρ=0.85  val AP=0.97999  AUC=0.9968
      round  125  λ=0.0050  ρ=0.85  val AP=0.98150  AUC=0.9970
      round  150  λ=0.0050  ρ=0.85  val AP=0.98221  AUC=0.9971
      round  175  λ=0.0050  ρ=0.85  val AP=0.98231  AUC=0.9971
      round  200  λ=0.0050  ρ=0.85  val AP=0.98249  AUC=0.9971
      round  225  λ=0.0050  ρ=0.85  val AP=0.98252  AUC=0.9972
      round  250  λ=0.0050  ρ=0.85  val AP=0.98287  AUC=0.9972
      round  275  λ=0.0050  ρ=0.85  val AP=0.98309  AUC=0.9973
      round  300  λ=0.0050  ρ=0.85  val AP=0.98298  AUC=0.9973
        ΣH 監督=3,852.1  拓撲=417.1  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9630, 0.9796]
        best_round=270  val AP=0.98298  test AP=0.97154  test AUC=0.9933  alerts=646
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr5/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=9.24356)  凸=True  初始 ΣH≈5,182.1  （需 ≥ 10）
        dual-channel：正邊 384,174 / 負邊 84,536  排斥曾被稀釋的節點 19,253
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.005  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.97710  AUC=0.9963
      round   50  λ=0.0050  ρ=0.85  val AP=0.97619  AUC=0.9961
        ΣH 監督=8,978.8  拓撲=309.9  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9528, 0.9726]
        best_round=26  val AP=0.97593  test AP=0.96330  test AUC=0.9927  alerts=608
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr10/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=9.24356)  凸=True  初始 ΣH≈5,182.1  （需 ≥ 10）
        dual-channel：正邊 384,174 / 負邊 84,536  排斥曾被稀釋的節點 19,253
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.005  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.97610  AUC=0.9962
      round   50  λ=0.0050  ρ=0.85  val AP=0.97478  AUC=0.9958
        ΣH 監督=8,959.2  拓撲=492.7  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.9511, 0.9711]
        best_round=24  val AP=0.97416  test AP=0.96171  test AUC=0.9924  alerts=601
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr20/elliptic/random/training_report.json
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lnr in 1 2 5 10 20; do
  python -m model.run_train --dataset amazon --protocol random --arm full \
      --channels dual --lambda-neg-ratio $lnr --base-lambda 0.005 \
      --num-rounds 300 --out-root data/phase46/dual_lnr$lnr
done
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=13.564)  凸=True  初始 ΣH≈569.0  （需 ≥ 10）
        dual-channel：正邊 6,000,984 / 負邊 4,844,430  排斥曾被稀釋的節點 1,324
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.005  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.90784  AUC=0.9900
      round   50  λ=0.0050  ρ=0.85  val AP=0.90990  AUC=0.9902
        ΣH 監督=1,263.7  拓撲=32.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.8721, 0.9321]
        best_round=35  val AP=0.90990  test AP=0.90587  test AUC=0.9823  alerts=264
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr1/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=13.564)  凸=True  初始 ΣH≈569.0  （需 ≥ 10）
        dual-channel：正邊 6,000,984 / 負邊 4,844,430  排斥曾被稀釋的節點 1,324
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.005  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.90782  AUC=0.9900
      round   50  λ=0.0050  ρ=0.85  val AP=0.93193  AUC=0.9903
      round   75  λ=0.0050  ρ=0.85  val AP=0.93319  AUC=0.9905
      round  100  λ=0.0050  ρ=0.85  val AP=0.93037  AUC=0.9905
        ΣH 監督=1,134.0  拓撲=71.7  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.8748, 0.9330]
        best_round=74  val AP=0.93042  test AP=0.90681  test AUC=0.9835  alerts=277
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr2/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=13.564)  凸=True  初始 ΣH≈569.0  （需 ≥ 10）
        dual-channel：正邊 6,000,984 / 負邊 4,844,430  排斥曾被稀釋的節點 1,324
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.005  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.90867  AUC=0.9901
      round   50  λ=0.0050  ρ=0.85  val AP=0.93453  AUC=0.9906
        ΣH 監督=1,244.9  拓撲=118.2  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.8670, 0.9315]
        best_round=41  val AP=0.93537  test AP=0.90054  test AUC=0.9831  alerts=287
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr5/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=13.564)  凸=True  初始 ΣH≈569.0  （需 ≥ 10）
        dual-channel：正邊 6,000,984 / 負邊 4,844,430  排斥曾被稀釋的節點 1,324
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.005  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.90838  AUC=0.9901
      round   50  λ=0.0050  ρ=0.85  val AP=0.91022  AUC=0.9903
      round   75  λ=0.0050  ρ=0.85  val AP=0.93435  AUC=0.9907
      round  100  λ=0.0050  ρ=0.85  val AP=0.93454  AUC=0.9901
        ΣH 監督=1,103.9  拓撲=262.7  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.8711, 0.9293]
        best_round=81  val AP=0.93271  test AP=0.90322  test AUC=0.9843  alerts=283
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr10/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=13.564)  凸=True  初始 ΣH≈569.0  （需 ≥ 10）
        dual-channel：正邊 6,000,984 / 負邊 4,844,430  排斥曾被稀釋的節點 1,324
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.005  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.90978  AUC=0.9903
      round   50  λ=0.0050  ρ=0.85  val AP=0.93481  AUC=0.9911
        ΣH 監督=1,247.3  拓撲=388.7  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.8613, 0.9285]
        best_round=39  val AP=0.93563  test AP=0.89839  test AUC=0.9840  alerts=284
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr20/amazon/random/training_report.json
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lnr in 1 2 5 10 20; do
  python -m model.run_train --dataset yelpchi --protocol random --arm full \
      --channels dual --lambda-neg-ratio $lnr --base-lambda 0.005 \
      --num-rounds 300 --out-root data/phase46/dual_lnr$lnr
done
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=5.88207)  凸=True  初始 ΣH≈3,902.3  （需 ≥ 10）
        dual-channel：正邊 4,293,660 / 負邊 3,400,298  排斥曾被稀釋的節點 3,513
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.005  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.64671  AUC=0.8889
      round   50  λ=0.0050  ρ=0.85  val AP=0.66661  AUC=0.8946
      round   75  λ=0.0050  ρ=0.85  val AP=0.66971  AUC=0.8965
      round  100  λ=0.0050  ρ=0.85  val AP=0.67800  AUC=0.8990
      round  125  λ=0.0050  ρ=0.85  val AP=0.68949  AUC=0.9025
      round  150  λ=0.0050  ρ=0.85  val AP=0.70080  AUC=0.9061
      round  175  λ=0.0050  ρ=0.85  val AP=0.71074  AUC=0.9092
      round  200  λ=0.0050  ρ=0.85  val AP=0.72129  AUC=0.9125
      round  225  λ=0.0050  ρ=0.85  val AP=0.72882  AUC=0.9145
      round  250  λ=0.0050  ρ=0.85  val AP=0.73549  AUC=0.9162
      round  275  λ=0.0050  ρ=0.85  val AP=0.74039  AUC=0.9181
      round  300  λ=0.0050  ρ=0.85  val AP=0.74545  AUC=0.9199
        ΣH 監督=5,201.8  拓撲=177.7  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7364, 0.7664]
        best_round=299  val AP=0.74545  test AP=0.75217  test AUC=0.9234  alerts=2,847
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr1/yelpchi/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=5.88207)  凸=True  初始 ΣH≈3,902.3  （需 ≥ 10）
        dual-channel：正邊 4,293,660 / 負邊 3,400,298  排斥曾被稀釋的節點 3,513
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.005  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.64682  AUC=0.8890
      round   50  λ=0.0050  ρ=0.85  val AP=0.66803  AUC=0.8953
      round   75  λ=0.0050  ρ=0.85  val AP=0.67163  AUC=0.8972
      round  100  λ=0.0050  ρ=0.85  val AP=0.67693  AUC=0.8989
      round  125  λ=0.0050  ρ=0.85  val AP=0.68829  AUC=0.9026
      round  150  λ=0.0050  ρ=0.85  val AP=0.70040  AUC=0.9062
      round  175  λ=0.0050  ρ=0.85  val AP=0.71167  AUC=0.9099
      round  200  λ=0.0050  ρ=0.85  val AP=0.71942  AUC=0.9125
      round  225  λ=0.0050  ρ=0.85  val AP=0.72638  AUC=0.9146
      round  250  λ=0.0050  ρ=0.85  val AP=0.73229  AUC=0.9161
      round  275  λ=0.0050  ρ=0.85  val AP=0.73639  AUC=0.9177
      round  300  λ=0.0050  ρ=0.85  val AP=0.74235  AUC=0.9196
        ΣH 監督=5,169.3  拓撲=263.6  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7346, 0.7649]
        best_round=299  val AP=0.74235  test AP=0.75030  test AUC=0.9229  alerts=2,725
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr2/yelpchi/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=5.88207)  凸=True  初始 ΣH≈3,902.3  （需 ≥ 10）
        dual-channel：正邊 4,293,660 / 負邊 3,400,298  排斥曾被稀釋的節點 3,513
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.005  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.64665  AUC=0.8889
      round   50  λ=0.0050  ρ=0.85  val AP=0.66552  AUC=0.8941
      round   75  λ=0.0050  ρ=0.85  val AP=0.66908  AUC=0.8953
      round  100  λ=0.0050  ρ=0.85  val AP=0.67467  AUC=0.8970
      round  125  λ=0.0050  ρ=0.85  val AP=0.68468  AUC=0.9009
      round  150  λ=0.0050  ρ=0.85  val AP=0.69392  AUC=0.9036
      round  175  λ=0.0050  ρ=0.85  val AP=0.70555  AUC=0.9073
      round  200  λ=0.0050  ρ=0.85  val AP=0.71384  AUC=0.9098
      round  225  λ=0.0050  ρ=0.85  val AP=0.71955  AUC=0.9119
      round  250  λ=0.0050  ρ=0.85  val AP=0.72529  AUC=0.9137
      round  275  λ=0.0050  ρ=0.85  val AP=0.73133  AUC=0.9155
      round  300  λ=0.0050  ρ=0.85  val AP=0.73455  AUC=0.9164
        ΣH 監督=5,067.6  拓撲=521.1  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.7250, 0.7559]
        best_round=298  val AP=0.73455  test AP=0.74100  test AUC=0.9195  alerts=2,762
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr5/yelpchi/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=5.88207)  凸=True  初始 ΣH≈3,902.3  （需 ≥ 10）
        dual-channel：正邊 4,293,660 / 負邊 3,400,298  排斥曾被稀釋的節點 3,513
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.005  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.64519  AUC=0.8884
      round   50  λ=0.0050  ρ=0.85  val AP=0.66445  AUC=0.8936
      round   75  λ=0.0050  ρ=0.85  val AP=0.66864  AUC=0.8956
      round  100  λ=0.0050  ρ=0.85  val AP=0.67569  AUC=0.8974
      round  125  λ=0.0050  ρ=0.85  val AP=0.67729  AUC=0.8984
      round  150  λ=0.0050  ρ=0.85  val AP=0.68524  AUC=0.9006
      round  175  λ=0.0050  ρ=0.85  val AP=0.69111  AUC=0.9023
      round  200  λ=0.0050  ρ=0.85  val AP=0.69519  AUC=0.9037
      round  225  λ=0.0050  ρ=0.85  val AP=0.70056  AUC=0.9051
      round  250  λ=0.0050  ρ=0.85  val AP=0.70342  AUC=0.9056
      round  275  λ=0.0050  ρ=0.85  val AP=0.70460  AUC=0.9057
      round  300  λ=0.0050  ρ=0.85  val AP=0.70529  AUC=0.9051
        ΣH 監督=4,883.1  拓撲=950.4  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.6999, 0.7314]
        best_round=296  val AP=0.70529  test AP=0.71589  test AUC=0.9063  alerts=2,704
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr10/yelpchi/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 1 個 arm
        base_loss=WeightedBCE(pos_weight=5.88207)  凸=True  初始 ΣH≈3,902.3  （需 ≥ 10）
        dual-channel：正邊 4,293,660 / 負邊 3,400,298  排斥曾被稀釋的節點 3,513
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.005  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0013  ρ=0.85  val AP=0.64347  AUC=0.8878
      round   50  λ=0.0050  ρ=0.85  val AP=0.66046  AUC=0.8929
      round   75  λ=0.0050  ρ=0.85  val AP=0.66276  AUC=0.8937
      round  100  λ=0.0050  ρ=0.85  val AP=0.66536  AUC=0.8945
      round  125  λ=0.0050  ρ=0.85  val AP=0.66301  AUC=0.8946
        ΣH 監督=5,740.5  拓撲=1,809.0  負曲率比例=0.000  （min_child_weight=5，分裂需每側 ≥ 該值）
        bootstrap AP 95% CI = [0.6542, 0.6892]
        best_round=109  val AP=0.66248  test AP=0.67136  test AUC=0.8988  alerts=3,318
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/phase46/dual_lnr20/yelpchi/random/training_report.json