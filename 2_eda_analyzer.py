# eda_analyzer.py
import os
import matplotlib
matplotlib.use('Agg') # 強制使用非互動式後端
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from data_loaders.dgraph_loader import DGraphFinLoader
import time
from scipy.sparse import csr_matrix, diags, eye
from scipy.sparse.csgraph import connected_components
from sklearn.decomposition import PCA

class DGraphEDAAnalyzer:
    def __init__(self, loader: DGraphFinLoader):
        self.loader = loader
        # 取得特徵矩陣與標籤
        self.X = self.loader.get_node_features()
        self.y = self.loader.get_labels()
        # 確保報告資料夾存在
        self.output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'report'))
        os.makedirs(self.output_dir, exist_ok=True)
        
    def plot_structural_zero_topography(self, sample_size: int = 5000):
        """
        [階段 2.2 實作] 結構性零值膨脹拓樸繪製
        證明資料中充滿了被預先填補的 0 (或特定常數)，為樹模型優勢定錨。
        """
        print("\n[階段 2.2] 啟動結構性零值膨脹掃描...")
        
        # 1. 偵測每個特徵的「零值 (或常數值) 比例」
        # DGraph-Fin 常常用 0 或是 -1 來代表缺失
        zero_ratios = (self.X == 0).mean()
        minus_one_ratios = (self.X == -1).mean()
        
        # 合併計算「無效資訊」比例 (Sparsity Ratio)
        sparsity_ratios = zero_ratios + minus_one_ratios
        
        print("# 特徵稀疏度盤點 (Top 5 最稀疏特徵):")
        top_sparse = sparsity_ratios.sort_values(ascending=False).head(5)
        for feat, ratio in top_sparse.items():
            print(f"  - {feat}: 稀疏率 {ratio:.2%}")

        # 2. 繪製零值熱力圖 (Zero-Value Heatmap)
        # 隨機抽取特定數量的樣本以利視覺化
        np.random.seed(42)
        sample_indices = np.random.choice(self.X.index, size=sample_size, replace=False)
        X_sample = self.X.loc[sample_indices].copy()
        
        # 將資料二值化：0 或 -1 標記為 True (代表該特徵實質缺失/空洞)，其餘為 False
        is_sparse_matrix = (X_sample == 0) | (X_sample == -1)
        
        plt.figure(figsize=(16, 8))
        # 使用 seaborn heatmap 模擬 missingno 效果
        sns.heatmap(is_sparse_matrix, 
                    cmap=["#1f77b4", "#f5f5f5"], # 藍色代表有實質數值，灰白色代表稀疏/零值
                    cbar=False, 
                    yticklabels=False)
        
        plt.title('Structural Sparsity Topography (White = Zero/-1, Blue = Valid Value)', fontsize=16)
        plt.xlabel('Features (feat_0 to feat_16)', fontsize=12)
        plt.ylabel(f'Sampled Nodes (N={sample_size})', fontsize=12)
        
        # 在圖表上方加入整體稀疏度文字
        global_sparsity = sparsity_ratios.mean()
        plt.figtext(0.15, 0.85, f'Global Feature Sparsity (Zero-Inflation): {global_sparsity:.2%}', 
                    fontsize=12, color='red', weight='bold')
        
        output_path = os.path.join(self.output_dir, 'structural_zero_topography.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close() # 記得關閉畫布釋放記憶體
        print(f"  # 結構性零值地形圖已儲存至: {output_path}")
    
    def profile_graph_topology_vectorized(self):
        """
        [階段 2.3 實作] 極速圖論探勘與星狀結構偵測
        禁用 NetworkX，全 Numpy/SciPy 實作。
        """
        print("\n[階段 2.3] 啟動極速圖論探勘與星狀結構偵測...")
        edges = self.loader.get_temporal_edges()
        num_nodes = len(self.X)

        # ---------------------------------------------------------
        # 1. 極速度數盤點 (Vectorized Degree Counting)
        # ---------------------------------------------------------
        t0 = time.perf_counter()
        # 直接利用 bincount，時間複雜度嚴格為 O(|E|)
        out_degrees = np.bincount(edges['source'].values, minlength=num_nodes)
        in_degrees = np.bincount(edges['target'].values, minlength=num_nodes)
        t1 = time.perf_counter()
        print(f"  # 節點度數 (In/Out Degree) 計算完成 | 耗時: {(t1-t0)*1000:.2f} 毫秒")

        # ---------------------------------------------------------
        # 2. 孤島與主體分析 (Connected Components via SciPy C++ Backend)
        # ---------------------------------------------------------
        t0 = time.perf_counter()
        # 建立稀疏矩陣 (僅做連通性分析，權重皆設為 1)
        adj_csr = csr_matrix(
            (np.ones(len(edges), dtype=np.int8), (edges['source'].values, edges['target'].values)), 
            shape=(num_nodes, num_nodes)
        )
        
        # 呼叫底層 C++ 瞬間算出連通分量
        n_components, labels = connected_components(csgraph=adj_csr, directed=False, return_labels=True)
        t1 = time.perf_counter()
        
        component_sizes = np.bincount(labels)
        giant_size = component_sizes.max()
        
        print(f"  # 連通分量 (Connected Components) 運算完成 | 耗時: {(t1-t0)*1000:.2f} 毫秒")
        print(f"  # 發現 {n_components:,} 個獨立連通分量 (孤島群)。")
        print(f"  # 最大主體 (Giant Component) 包含 {giant_size:,} 個節點 ({giant_size/num_nodes:.2%})")

        # ---------------------------------------------------------
        # 3. 星狀異常偵測 (Star-Topology Detection)
        # ---------------------------------------------------------
        # 定義極端閾值：Top 1% 為極端高
        out_99 = np.percentile(out_degrees, 99)
        in_99 = np.percentile(in_degrees, 99)
        
        # 金融圖的入出度中位數通常極低 (0 或 1)
        out_median = np.median(out_degrees)
        in_median = np.median(in_degrees)

        # 業務邏輯 A：水房派發 (高出低入) - 將資金打給大量下游
        mask_distributor = (out_degrees >= out_99) & (in_degrees <= in_median)
        
        # 業務邏輯 B：集中帳戶 (高入低出) - 大量免洗帳戶匯入同一帳戶
        mask_collector = (in_degrees >= in_99) & (out_degrees <= out_median)
        
        star_nodes_mask = mask_distributor | mask_collector
        star_indices = np.where(star_nodes_mask)[0]
        print(f"\n  # [星狀結構偵測] 篩選出 {len(star_indices):,} 個極端星狀中心節點。")

        # ---------------------------------------------------------
        # 4. 交叉比對真實詐騙標籤 (The Factual Evidence)
        # ---------------------------------------------------------
        y_vals = self.y.values
        # 僅計算有給定明確標籤 (Class 0 或 1) 的星狀節點
        labeled_star_mask = star_nodes_mask & ((y_vals == 0) | (y_vals == 1))
        labeled_stars = np.where(labeled_star_mask)[0]

        if len(labeled_stars) > 0:
            fraud_stars = (y_vals[labeled_stars] == 1).sum()
            star_fraud_ratio = fraud_stars / len(labeled_stars)
            
            # 全域基準詐騙率 (來自 1.6 節的 1.27%) <- 1.34%
            global_mask = (y_vals == 0) | (y_vals == 1)
            global_fraud_ratio = (y_vals[global_mask] == 1).sum() / global_mask.sum()

            print(f"  # 星狀中心節點的已知標籤數: {len(labeled_stars):,}")
            print(f"  # 星狀中心詐騙率: {star_fraud_ratio:.2%} (全域平均為 {global_fraud_ratio:.2%})")
            
            if star_fraud_ratio > global_fraud_ratio:
                multiplier = star_fraud_ratio / global_fraud_ratio
                print(f"  # X [事實鐵證] 具備「星狀特徵」的節點，其詐騙風險是全局平均的 {multiplier:.1f} 倍！")
                print("  # [工程決策] 這為後續 XGBoost 對高風險節點放大 Hessian (Instance Weighting) 提供了完美的數學背書。")

    def quantify_heterophily_vectorized(self):
        """
        [階段 2.4 實作] 向量化異質性量化與同質性假設擊潰
        利用 SpMV 瞬間算出詐騙節點的「偽裝度 (正常鄰居比例)」。
        """
        print("\n[階段 2.4] 啟動向量化異質性量化 (SpMV Heterophily Profiling)...")
        t0 = time.perf_counter()

        edges = self.loader.get_temporal_edges()
        num_nodes = len(self.X)
        y_vals = self.y.values

        # ---------------------------------------------------------
        # 1. 建構無向/對稱鄰接矩陣 A_sym (確保捕捉雙向鄰居)
        # ---------------------------------------------------------
        # 先建構有向矩陣 A
        A_directed = csr_matrix(
            (np.ones(len(edges), dtype=np.int8), (edges['source'].values, edges['target'].values)), 
            shape=(num_nodes, num_nodes)
        )
        # 轉為無向矩陣，並將大於 0 的權重設為 1 (避免雙向邊被重複計算為 2)
        A_sym = A_directed + A_directed.T
        A_sym.data = np.ones_like(A_sym.data) 
        
        # ---------------------------------------------------------
        # 2. 特徵標籤向量化 (Vectorizing Indicator Vectors)
        # ---------------------------------------------------------
        # 建立指示向量：1 代表符合條件，0 代表不符合
        y_normal = (y_vals == 0).astype(np.float32)  # 正常節點向量
        y_known = ((y_vals == 0) | (y_vals == 1)).astype(np.float32) # 有明確標籤的節點向量

        # ---------------------------------------------------------
        # 3. SpMV 瞬間計算鄰居狀態 (The Magic of O(|E|))
        # ---------------------------------------------------------
        # A_sym dot Y 瞬間算出每個節點周圍的「正常鄰居數」與「已知標籤鄰居數」
        v_normal_neighbors = A_sym.dot(y_normal)
        v_known_neighbors = A_sym.dot(y_known)

        # 計算異質性比例 (正常鄰居 / 已知鄰居)
        # 加上微小值 epsilon 避免除以零 (針對孤立點或周圍全都是 Unlabeled 的節點)
        epsilon = 1e-8
        heterophily_ratio = v_normal_neighbors / (v_known_neighbors + epsilon)

        t1 = time.perf_counter()
        print(f"  # 矩陣乘法與鄰居狀態解析完成 | 耗時: {(t1-t0)*1000:.2f} 毫秒")

        # ---------------------------------------------------------
        # 4. 針對詐騙節點進行偽裝度分群證明
        # ---------------------------------------------------------
        # 提取所有詐騙節點 (y == 1) 且至少有一個已知鄰居的索引
        fraud_mask = (y_vals == 1) & (v_known_neighbors > 0)
        fraud_heterophily = heterophily_ratio[fraud_mask]

        # 統計極端異質性比例
        total_valid_frauds = len(fraud_heterophily)
        high_hetero_count = (fraud_heterophily >= 0.8).sum()
        extreme_hetero_count = (fraud_heterophily == 1.0).sum()

        print(f"\n  # [偽裝度解析] 有效詐騙節點總數 (具備已知鄰居): {total_valid_frauds:,}")
        print(f"  # [致命鐵證] 有 {high_hetero_count:,} 個詐騙節點 ({high_hetero_count/total_valid_frauds:.2%})，其周圍有 80% 以上是正常人！")
        print(f"  # [完美偽裝] 甚至有 {extreme_hetero_count:,} 個詐騙節點 ({extreme_hetero_count/total_valid_frauds:.2%})，周遭 100% 全都是正常人！")

        # ---------------------------------------------------------
        # 5. 繪製異質性直方圖 (供報告使用)
        # ---------------------------------------------------------
        plt.figure(figsize=(10, 6))
        sns.histplot(fraud_heterophily, bins=10, color='darkred', stat='percent', kde=False)
        plt.axvline(fraud_heterophily.mean(), color='black', linestyle='dashed', linewidth=2, label=f'Mean: {fraud_heterophily.mean():.1%}')
        
        plt.title('Heterophily Distribution of Fraud Nodes (DGraph-Fin)', fontsize=14, pad=15)
        plt.xlabel('Ratio of Normal Neighbors (Heterophily Degree)', fontsize=12)
        plt.ylabel('Percentage of Fraud Nodes (%)', fontsize=12)
        plt.xticks(np.arange(0, 1.1, 0.1), [f"{i*10}%" for i in range(11)])
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'heterophily_distribution.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close() # 記得關閉畫布釋放記憶體
        
        print(f"  # 異質性直方圖繪製完畢。輸出檔案: {output_path}")

    def simulate_oversmoothing_and_zerowash(self):
        """
        [階段 2.5 實作] 「特徵洗白與結構零值」的微觀實證
        模擬 GNN 聚合，證明極端特徵如何被海量 0 值洗白。
        """
        print("\n[階段 2.5] 啟動「特徵洗白與結構零值」微觀實證...")
        t0 = time.perf_counter()

        edges = self.loader.get_temporal_edges()
        num_nodes = len(self.X)
        y_vals = self.y.values
        X_matrix = self.X.values

        # ---------------------------------------------------------
        # 1. 模擬 GNN 第一層聚合 (X_agg = D^-1 * A * X)
        # ---------------------------------------------------------
        # 建構無向鄰接矩陣 A
        A = csr_matrix(
            (np.ones(len(edges), dtype=np.float32), (edges['source'].values, edges['target'].values)), 
            shape=(num_nodes, num_nodes)
        )
        A = A + A.T
        A.data = np.ones_like(A.data)

        # 加上自環 (Self-loop)，這是 GCN 的標準做法 A_tilde = A + I
        I = eye(num_nodes, dtype=np.float32, format='csr')
        A_tilde = A + I

        # 計算度數矩陣的倒數 D_tilde^-1
        d_tilde = np.array(A_tilde.sum(axis=1)).flatten()
        d_tilde_inv = 1.0 / np.maximum(d_tilde, 1e-12) # 避免除以零
        D_tilde_inv = diags(d_tilde_inv, format='csr')

        # 執行均值聚合 (Mean Aggregation)
        # X_agg = D_tilde^-1 * A_tilde * X
        print("  # 正在執行全域矩陣聚合運算 (GNN Mean Aggregation)...")
        X_agg = D_tilde_inv.dot(A_tilde.dot(X_matrix))

        # ---------------------------------------------------------
        # 2. 追蹤極端特徵的「洗白」現象
        # ---------------------------------------------------------
        # 尋找一個在詐騙節點上具有顯著極端值的特徵 (假設我們找 Variance 最大的特徵)
        fraud_mask = (y_vals == 1)
        normal_mask = (y_vals == 0)
        
        # 找出詐騙節點平均值大於正常節點最多的特徵索引
        feat_diff = np.abs(X_matrix[fraud_mask].mean(axis=0) - X_matrix[normal_mask].mean(axis=0))
        target_feat_idx = np.argmax(feat_diff)
        target_feat_name = self.X.columns[target_feat_idx]

        # 擷取聚合前後的特徵分佈
        orig_fraud_feat = X_matrix[fraud_mask, target_feat_idx]
        agg_fraud_feat = X_agg[fraud_mask, target_feat_idx]

        print(f"\n  # [特徵追蹤] 鎖定最具鑑別度之特徵: {target_feat_name}")
        print(f"  # 聚合前 (純表格特徵): 詐騙節點均值 = {orig_fraud_feat.mean():.4f}, 最大值 = {orig_fraud_feat.max():.4f}")
        print(f"  # 聚合後 (GNN 洗白後): 詐騙節點均值 = {agg_fraud_feat.mean():.4f}, 最大值 = {agg_fraud_feat.max():.4f}")
        
        signal_loss = (orig_fraud_feat.mean() - agg_fraud_feat.mean()) / orig_fraud_feat.mean()
        print(f"  # X [毀滅性打擊] GNN 的同質性聚合導致詐騙特徵訊號衰減了 {signal_loss:.2%}！")

        # ---------------------------------------------------------
        # 3. 視覺化降維對比 (PCA: X vs X_agg)
        # ---------------------------------------------------------
        print("  # 正在進行 PCA 降維與決策邊界視覺化...")
        # 為了視覺化清晰與運算速度，我們抽樣 10000 個正常節點與所有詐騙節點
        np.random.seed(42)
        sampled_normal_idx = np.random.choice(np.where(normal_mask)[0], size=10000, replace=False)
        sampled_fraud_idx = np.where(fraud_mask)[0]
        sample_indices = np.concatenate([sampled_normal_idx, sampled_fraud_idx])
        
        y_sample = y_vals[sample_indices]
        
        # 執行 PCA
        pca = PCA(n_components=2)
        X_pca_orig = pca.fit_transform(X_matrix[sample_indices])
        X_pca_agg = pca.fit_transform(X_agg[sample_indices])

        # 繪圖
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        
        # 圖一：原始特徵空間 (樹模型所見)
        sns.scatterplot(x=X_pca_orig[y_sample==0, 0], y=X_pca_orig[y_sample==0, 1], color='lightgray', label='Normal', alpha=0.5, s=15, ax=axes[0])
        sns.scatterplot(x=X_pca_orig[y_sample==1, 0], y=X_pca_orig[y_sample==1, 1], color='red', label='Fraud', alpha=0.8, s=25, ax=axes[0])
        axes[0].set_title("Original Tabular Feature Space ($X$)\n(Sharper Boundaries for Tree Splits)", fontsize=14)
        axes[0].set_xlabel("PCA Component 1")
        axes[0].set_ylabel("PCA Component 2")
        axes[0].grid(True, alpha=0.3)

        # 圖二：GNN 聚合後的特徵空間
        sns.scatterplot(x=X_pca_agg[y_sample==0, 0], y=X_pca_agg[y_sample==0, 1], color='lightgray', label='Normal', alpha=0.5, s=15, ax=axes[1])
        sns.scatterplot(x=X_pca_agg[y_sample==1, 0], y=X_pca_agg[y_sample==1, 1], color='red', label='Fraud', alpha=0.8, s=25, ax=axes[1])
        axes[1].set_title("GNN Aggregated Feature Space ($X_{agg}$)\n(Oversmoothing & Zero-Wash Effect)", fontsize=14)
        axes[1].set_xlabel("PCA Component 1")
        axes[1].set_ylabel("PCA Component 2")
        axes[1].grid(True, alpha=0.3)

        plt.suptitle("Micro-Simulation: Why Traditional GNNs Fail in Highly Heterophilic Fraud Networks", fontsize=16, weight='bold')
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'gnn_oversmoothing_pca.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close() # 記得關閉畫布釋放記憶體

        print(f"  # GNN 模擬圖已儲存至: {output_path}")
        t1 = time.perf_counter()
        print(f"  # 階段 2.5 執行完畢 | 總耗時: {(t1-t0):.2f} 秒")

if __name__ == "__main__":
    # 整合第一階段：執行載入器
    config = {'raw_data_path': 'data/raw/dgraphfin.npz'}
    loader = DGraphFinLoader(config)
    loader.execute_pipeline()
    
    # 執行第二階段 EDA
    analyzer = DGraphEDAAnalyzer(loader)
    analyzer.plot_structural_zero_topography()
    analyzer.profile_graph_topology_vectorized()
    analyzer.quantify_heterophily_vectorized()
    analyzer.simulate_oversmoothing_and_zerowash()