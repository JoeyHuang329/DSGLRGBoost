import os
import json
import hashlib
import numpy as np

def compute_checksum(file_path):
    """計算檔案的 MD5 Checksum 以確保原始資料一致性"""
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        # 分塊讀取，避免大檔案撐爆記憶體
        for chunk in iter(lambda: f.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def generate_dgraphfin_manifest():
    """
    萃取 DGraph-Fin 資料集的 metadata 並匯出為 manifest JSON。
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, '..', 'dgraphfin.npz')
    output_path = os.path.join(current_dir, '..', 'processed', 'dgraphfin_manifest.json')
    
    print(f"正在分析資料集: {dataset_path} ...")
    
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"找不到指定的資料檔: {dataset_path}")

    # 1. 檔案 Checksum
    file_checksum = compute_checksum(dataset_path)
    
    # 2. 載入資料 (設定 allow_pickle=True 以防萬一)
    with np.load(dataset_path, allow_pickle=True) as data:
        # 解析 Node 與 Feature
        features = data['x']
        num_nodes = features.shape[0]
        feature_dim = features.shape[1]
        feature_dtype = str(features.dtype)
        
        # 解析 Label 與分佈
        labels = data['y']
        unique_labels, counts = np.unique(labels, return_counts=True)
        label_distribution = {str(int(k)): int(v) for k, v in zip(unique_labels, counts)}
        
        # 解析 Edge
        edges = data['edge_index']
        num_edges = edges.shape[0]
        
        # 解析官方 Split
        train_mask_len = len(data['train_mask'])
        valid_mask_len = len(data['valid_mask'])
        test_mask_len = len(data['test_mask'])

    # 3. 組合 Manifest
    manifest = {
        "dataset_name": "DGraph-Fin Fraud Dataset",
        "version": "1.0",
        "source": "DGraph",
        "raw_file_checksum": file_checksum,
        "topology": {
            "node_count": int(num_nodes),
            "edge_count_total": int(num_edges),
            "edge_counts_by_relation": {"all_edges": int(num_edges)}, # 後續可依 edge_type 展開
            "is_directed": True,           # 金融互動通常具有明確的方向性
            "has_edge_type": True,
            "relation_type": "multi-relation"
        },
        "node_attributes": {
            "feature_dim": int(feature_dim),
            "feature_dtype": feature_dtype,
            "has_explicit_entity_semantics": True # 通常代表 User / Account
        },
        "supervision": {
            "label_type": "multiclass_with_background", # 0,1為監督目標, 2,3為背景
            "label_distribution": label_distribution,
            "has_official_split": True,
            "official_split_counts": {
                "train": int(train_mask_len),
                "valid": int(valid_mask_len),
                "test": int(test_mask_len)
            }
        },
        "temporal": {
            "has_edge_timestamp": True,
            "temporal_capability": "native" # 具備最完整的原生時間維度
        }
    }

    # 4. 確保輸出目錄存在並寫入 JSON
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=4, ensure_ascii=False)
        
    print(f"Manifest 產生成功！已儲存至: {output_path}")
    print(json.dumps(manifest, indent=2))

if __name__ == '__main__':
    generate_dgraphfin_manifest()