# 4_reverse_engineer_masks.py
import numpy as np
import pandas as pd
import os

def reverse_engineer_masks(file_path="data/raw/dgraphfin.npz"):
    print("="*70)
    print(" 啟動 DGraph-Fin 官方 Mask 規則反向工程勘探")
    print("="*70)

    if not os.path.exists(file_path):
        print(f"[錯誤] 找不到檔案: {file_path}")
        return

    # 1. 載入資料
    with np.load(file_path, allow_pickle=True) as data:
        y = data['y']
        edge_index = data['edge_index']
        train_mask = data['train_mask']
        valid_mask = data['valid_mask']
        test_mask = data['test_mask']
        
    # 定義輔助變數
    num_nodes = y.shape[0]
    masks = {
        "Train": train_mask,
        "Valid": valid_mask,
        "Test": test_mask
    }

    # ---------------------------------------------------------
    # 猜測一：資料集切分比例 (Split Ratio)
    # ---------------------------------------------------------
    print("\n[線索 1] 節點數量與切分比例猜測")
    total_masked_nodes = sum(len(m) for m in masks.values())
    print(f"被納入 Mask 的總節點數: {total_masked_nodes:,} (佔全圖 {total_masked_nodes/num_nodes:.2%})")
    
    for name, mask in masks.items():
        ratio = len(mask) / total_masked_nodes
        print(f"  * {name.ljust(5)} | 數量: {len(mask):>8,} | 比例: {ratio:.4f} (約 {ratio*100:.0f}%)")
    print("  -> # 推測：官方採用了非常標準的 70% / 15% / 15% 比例進行切分。")

    # ---------------------------------------------------------
    # 猜測二：分層抽樣檢驗 (Stratified Split by Label)
    # ---------------------------------------------------------
    print("\n[線索 2] 標籤分佈與分層抽樣猜測")
    # 檢視 Mask 內是否只包含有標籤的節點 (0=正常, 1=詐騙, 其他可能是背景/未標記)
    all_mask_labels = y[np.concatenate(list(masks.values()))]
    unique_labels, counts = np.unique(all_mask_labels, return_counts=True)
    print(f"所有 Mask 中包含的標籤種類: {unique_labels}")
    
    for name, mask in masks.items():
        labels = y[mask]
        fraud_cnt = (labels == 1).sum()
        normal_cnt = (labels == 0).sum()
        total_valid = fraud_cnt + normal_cnt
        fraud_ratio = fraud_cnt / total_valid if total_valid > 0 else 0
        
        print(f"  * {name.ljust(5)} | 正常(0): {normal_cnt:>7,} | 詐騙(1): {fraud_cnt:>5,} | 詐騙率: {fraud_ratio:.6%}")
    
    print("  -> # 推測：")
    print("     如果三者的「詐騙率」精確到小數點後好幾位都一模一樣，那絕對是調用了 sklearn 的 train_test_split(stratify=y)。")
    print("     如果詐騙率有微小浮動，那就是純隨機抽樣 (Uniform Random)。")

    # ---------------------------------------------------------
    # 猜測三：拓樸特徵 (Degree) 抽樣檢驗
    # ---------------------------------------------------------
    print("\n[線索 3] 圖結構度數分佈猜測 (Degree Distribution)")
    # 計算每個節點的全局 In-degree 和 Out-degree
    df_edges = pd.DataFrame(edge_index, columns=['src', 'dst'])
    out_degree = df_edges.groupby('src').size()
    in_degree = df_edges.groupby('dst').size()
    
    degree_df = pd.DataFrame({'node_id': np.arange(num_nodes)})
    degree_df['out_deg'] = degree_df['node_id'].map(out_degree).fillna(0)
    degree_df['in_deg'] = degree_df['node_id'].map(in_degree).fillna(0)
    degree_df['total_deg'] = degree_df['out_deg'] + degree_df['in_deg']

    for name, mask in masks.items():
        mask_degrees = degree_df.iloc[mask]['total_deg']
        mean_deg = mask_degrees.mean()
        median_deg = mask_degrees.median()
        max_deg = mask_degrees.max()
        print(f"  * {name.ljust(5)} | 平均度數: {mean_deg:>6.2f} | 中位數: {median_deg:>4.0f} | 最大度數: {max_deg:>6.0f}")
        
    print("  -> # 推測：如果三者的平均與中位數度數非常接近，再次印證這只是個不具結構偏好的『盲目隨機抽樣』。")
    print("="*70)

if __name__ == "__main__":
    reverse_engineer_masks()