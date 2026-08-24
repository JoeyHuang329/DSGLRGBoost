import os
import json
import hashlib
import numpy as np
import scipy.io
import scipy.sparse as sp

def compute_checksum(file_path):
    """計算檔案的 MD5 Checksum 以確保原始資料一致性"""
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        # 分塊讀取，避免大檔案撐爆記憶體
        for chunk in iter(lambda: f.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def generate_amazon_manifest():
    """
    根據 DSGLRGBoost Ingestion Contract，
    萃取 Amazon.mat 的 metadata 並匯出為 manifest JSON。
    """
    # 根據腳本位置推導 Amazon.mat 路徑
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, '..', 'Amazon.mat')
    output_path = os.path.join(current_dir, '..', 'processed', 'amazon_manifest.json')
    
    print(f"正在分析資料集: {dataset_path} ...")
    
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"找不到指定的資料檔: {dataset_path}")

    # 1. 檔案 Checksum
    file_checksum = compute_checksum(dataset_path)
    
    # 2. 載入資料
    mat = scipy.io.loadmat(dataset_path)
    
    # 解析 Node 與 Feature
    features = mat['features']
    num_nodes = features.shape[0]
    feature_dim = features.shape[1]
    feature_dtype = str(features.dtype)
    
    # 解析 Label 與分佈
    # EDA 顯示 label 的 shape 是 (1, 11944)，需要 flatten
    labels = mat['label'].flatten()
    unique_labels, counts = np.unique(labels, return_counts=True)
    # 將 float64 轉為 int 字串作為 JSON 的 key
    label_distribution = {str(int(k)): int(v) for k, v in zip(unique_labels, counts)}
    
    # 解析 Edge 數量與關係 (Multi-relation)
    relation_keys = ['homo', 'net_upu', 'net_usu', 'net_uvu']
    edge_counts_by_relation = {}
    total_edges = 0
    
    for r_key in relation_keys:
        if r_key in mat:
            nnz = int(mat[r_key].nnz)
            edge_counts_by_relation[r_key] = nnz
            total_edges += nnz

    # 3. 組合 Manifest (根據 Ingestion Contract)
    manifest = {
        "dataset_name": "Amazon Fraud Dataset",
        "version": "1.0",
        "source": "Literature (YelpChi/Amazon unified format)",
        "raw_file_checksum": file_checksum,
        "topology": {
            "node_count": int(num_nodes),
            "edge_count_total": int(total_edges),
            "edge_counts_by_relation": edge_counts_by_relation,
            "is_directed": False,          # Amazon 通常做為無向圖處理，依據矩陣對稱性而定
            "has_edge_type": True,         # 具有 4 種 relation
            "relation_type": "multi-relation"
        },
        "node_attributes": {
            "feature_dim": int(feature_dim),
            "feature_dtype": feature_dtype,
            "has_explicit_entity_semantics": True # 具備 User, Product 等語義
        },
        "supervision": {
            "label_type": "binary",
            "label_distribution": label_distribution,
            "has_official_split": False    # 無官方 Temporal / Random Split
        },
        "temporal": {
            "has_edge_timestamp": False,
            "temporal_capability": "unavailable" # 依據規範，標記為靜態
        }
    }

    # 4. 確保輸出目錄存在並寫入 JSON
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=4, ensure_ascii=False)
        
    print(f"Manifest 產生成功！已儲存至: {output_path}")
    print(json.dumps(manifest, indent=2))

if __name__ == '__main__':
    generate_amazon_manifest()