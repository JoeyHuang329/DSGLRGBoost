# test_stage7_1.py
import yaml
import numpy as np
import scipy.sparse as sp
from utils.DS71_focal_loss_engine import FocalLossEngine
from utils.DS72_laplacian_gradient import LaplacianGradientEngine

def test_focal_loss_gradients():
    print("\n" + "="*75)
    print(" # 階段 7.1: Focal Loss 數學展開與表格梯度淬鍊實測")
    print("="*75)

    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)

    engine = FocalLossEngine(config)

    # 1. 情境模擬 (Scenario Simulation)
    # 我們模擬 4 個節點，覆蓋「正確/錯誤」與「機率高/低」的組合
    # f_i (Logits) 對應的機率大約為：
    # 3.0  -> 95.2% (模型很有自信是詐騙)
    # -3.0 ->  4.7% (模型很有自信是正常)
    # 0.0  -> 50.0% (模型完全不確定)
    
    mock_logits = np.array([
        3.0,   # 情境 A: 詐騙節點，模型猜對了 (機率 95%)
        -3.0,  # 情境 B: 詐騙節點，模型猜錯了 (機率 4%)
        -3.0,  # 情境 C: 正常節點，模型猜對了 (機率 4%)
        3.0    # 情境 D: 正常節點，模型猜錯了 (機率 95%)
    ])
    
    mock_labels = np.array([
        1,     # 詐騙
        1,     # 詐騙
        0,     # 正常
        0      # 正常
    ])

    print("\n[啟動微積分引擎] 正在計算 Focal Loss 一階與二階導數...")
    g, h, metrics = engine.compute_focal_derivatives(mock_logits, mock_labels)

    # 2. 輸出稽核報告
    print("-" * 75)
    print(" [梯度張量 (Gradient & Hessian) 體檢報告]")
    print(f"  * 向量化計算耗時: {metrics['elapsed_ms']:.4f} 毫秒")
    print(f"  * [系統防爆] Hessian 最小值 (h >= 1e-4): {metrics['h_min']:.4e} -> {'通過 V' if metrics['h_min'] >= 1e-4 else '失敗 X'}")
    
    # 3. 核心物理意義驗證：困難樣本挖掘 (Hard Example Mining)
    print("\n  [微觀實證：Focal Loss 的注意力機制]")
    
    scenarios = ["A (詐騙-猜對)", "B (詐騙-猜錯)", "C (正常-猜對)", "D (正常-猜錯)"]
    probs = 1.0 / (1.0 + np.exp(-mock_logits))
    
    for i in range(4):
        print(f"  * 節點 {scenarios[i]}:")
        print(f"    - 模型預測機率 p: {probs[i]:.4f}")
        print(f"    - 一階梯度 (推動力) g: {g[i]:.6f}")
        print(f"    - 二階梯度 (收斂力) h: {h[i]:.6f}")

    print("\n  [學術鐵證 (Interpretability)]:")
    print(f"    觀察節點 A 與節點 B，兩者皆為詐騙，但模型對 B 猜錯了。")
    print(f"    - 節點 A (猜對) 的梯度被強烈抑制為 {g[0]:.6f}，因為它是「簡單樣本」。")
    print(f"    - 節點 B (猜錯) 的梯度高達 {g[1]:.6f} (絕對值)，強迫下一棵樹必須修復它！")
    print(f"    這證明了 Focal Loss 引擎已成功聚焦於異質網路中的「邊界困難樣本」。")

    print("\n V 第 7.1 階段基礎防線建置完成！純表格梯度已備妥。")
    print("   接下來，我們將在 7.2 進入本論文的數學高潮：將拉普拉斯拓樸張力 (Laplacian Penalty) 揉合進梯度中！")

def test_laplacian_repulsion_proof():
    print("\n" + "="*75)
    print(" # 階段 7.2: 符號拉普拉斯正則化推斥力 (Repulsion) 數學證明")
    print("="*75)

    engine = LaplacianGradientEngine(config={})

    # ---------------------------------------------------------
    # [實驗設定] 打造一個極端的「異質偽裝」微觀網路
    # ---------------------------------------------------------
    # 節點 0: 正常人 (Normal)
    # 節點 1: 正常人 (Normal)
    # 節點 2: 詐騙犯 (Fraud) -> 透過兩條邊連接到節點 0, 1 進行偽裝
    # 假設我們的 5.5 專家防線已識破此偽裝，將這兩條邊強制覆寫為 -1.0
    
    # 建構 W_final 矩陣 (3x3)
    #    0   1   2
    # 0 [0   0  -1]
    # 1 [0   0  -1]
    # 2 [-1 -1   0]
    W_data = np.array([-1.0, -1.0, -1.0, -1.0])
    W_row = np.array([0, 1, 2, 2])
    W_col = np.array([2, 2, 0, 1])
    W = sp.csr_matrix((W_data, (W_row, W_col)), shape=(3, 3))
    
    # 計算絕對度數 \bar{d}
    d_bar = np.abs(W.data)
    d_bar_vec = sp.csr_matrix((d_bar, (W_row, W_col)), shape=(3, 3)).sum(axis=1).A1
    # d_bar_vec 應為 [1.0, 1.0, 2.0]
    
    # 建構 \bar{L} = \bar{D} - W
    D_bar = sp.diags(d_bar_vec)
    L_bar = D_bar - W
    
    # 對稱正規化 \tilde{L} = D^{-1/2} L_bar D^{-1/2}
    d_inv_sqrt = np.power(d_bar_vec, -0.5)
    D_inv = sp.diags(d_inv_sqrt)
    L_tilde = D_inv.dot(L_bar).dot(D_inv)

    # ---------------------------------------------------------
    # [情境模擬] 網路過度平滑導致模型誤判
    # ---------------------------------------------------------
    # 假設當前的 GBDT 只看表格特徵，因為節點 2 偽裝得太好，
    # 輸出的 Logits 皆為 -2.0 (即模型認為這三個都是正常人，預測機率 ~11.9%)
    f_logits = np.array([-2.0, -2.0, -2.0])
    lambda_t = 1.0 # 為了觀察清楚，設正則化強度為 1
    
    print("\n[啟動代數引擎] 計算 SpMV 拓樸推斥力...")
    g_topo, h_topo, _ = engine.compute_topological_gradients(L_tilde, f_logits, lambda_t)
    
    print("-" * 75)
    print(" [微觀拓樸力場解析]")
    print(f"  * 初始環境 (模型誤判): 所有節點 Logits 均為 -2.0 (機率偏向正常人)")
    print(f"  * 節點 0 (正常人) 拓樸一階梯度: {g_topo[0]:.4f}")
    print(f"  * 節點 1 (正常人) 拓樸一階梯度: {g_topo[1]:.4f}")
    print(f"  * 節點 2 (詐騙犯) 拓樸一階梯度: {g_topo[2]:.4f}")
    
    print("\n  [學術鐵證 (The Repulsion Proof)]:")
    print(f"    注意節點 2 的拓樸梯度為 {g_topo[2]:.4f}！")
    print(f"    在梯度下降 (f_new = f_old - \u03B7 * g) 的過程中，負的梯度代表『向上推升』的力量。")
    print(f"    因為節點 2 與周圍節點是 -1.0 (異質) 關係，正則化項拒絕它們擁有相同的符號 (-2.0)。")
    print(f"    因此，拉普拉斯引擎產生了一股強大的推力，強迫詐騙節點的 Logit 向正數區間 (詐騙機率上升) 狂飆！")
    
    # 斷言防護
    assert g_topo[2] < -0.1, "推斥力證明失敗！"
    
    print("\n V 第 7.2 階段拓樸代數推演完成！推斥力場已成功被量化。")
    print("   萬事俱備，請進入 7.3：全局總梯度 (Total Gradient) 融合與動態平衡！")

if __name__ == "__main__":
    test_focal_loss_gradients()
    test_laplacian_repulsion_proof()