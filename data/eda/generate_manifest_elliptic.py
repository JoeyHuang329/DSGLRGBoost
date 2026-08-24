import os
import json
import hashlib
import pandas as pd

def compute_checksum(file_path):
    """計算檔案的 MD5 Checksum 以確保原始資料一致性"""
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        # 分塊讀取，避免大檔案撐爆記憶體
        for chunk in iter(lambda: f.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def generate_elliptic_manifest():
    """
    根據 DSGLRGBoost Ingestion Contract，
    萃取 Elliptic++ Dataset (txs) 的 metadata 並匯出為 manifest JSON。
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(current_dir, '..', 'Elliptic++ Dataset')
    output_path = os.path.join(current_dir, '..', 'processed', 'elliptic_manifest.json')
    
    print(f"正在分析資料集: {dataset_dir} ...")
    
    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(f"找不到指定的資料夾: {dataset_dir}")

    files_to_check = {
        "classes": "txs_classes.csv",
        "edgelist": "txs_edgelist.csv",
        "features": "txs_features.csv"
    }

    checksums = {}
    
    # 1. 解析 Classes 與分佈
    classes_path = os.path.join(dataset_dir, files_to_check["classes"])
    checksums["txs_classes.csv"] = compute_checksum(classes_path)
    df_classes = pd.read_csv(classes_path)
    class_col = df_classes.columns[1] if len(df_classes.columns) > 1 else df_classes.columns[-1]
    num_nodes = len(df_classes)
    label_distribution = {str(k): int(v) for k, v in df_classes[class_col].value_counts(dropna=False).to_dict().items()}

    # 2. 解析 Edgelist
    edges_path = os.path.join(dataset_dir, files_to_check["edgelist"])
    checksums["txs_edgelist.csv"] = compute_checksum(edges_path)
    df_edges = pd.read_csv(edges_path)
    num_edges = len(df_edges)

    # 3. 解析 Features 與時間步
    features_path = os.path.join(dataset_dir, files_to_check["features"])
    checksums["txs_features.csv"] = compute_checksum(features_path)
    # 使用 nrows=5 先快速探測結構，避免每次建 manifest 都把 20 萬筆 184 維的特徵載入記憶體
    df_features_sample = pd.read_csv(features_path, nrows=5)
    
    # 扣除 col 0 (txId) 與 col 1 (Time step)
    feature_dim = len(df_features_sample.columns) - 2 
    
    # 若需精確找出時間極值，仍需讀取特定欄位
    time_col_name = df_features_sample.columns[1]
    df_time = pd.read_csv(features_path, usecols=[time_col_name])
    time_series = pd.to_numeric(df_time[time_col_name], errors='coerce')
    time_min = int(time_series.min())
    time_max = int(time_series.max())

    # 4. 組合 Manifest
    manifest = {
        "dataset_name": "Elliptic Bitcoin Dataset (txs)",
        "version": "Elliptic++",
        "source": "Elliptic / Kaggle",
        "raw_file_checksums": checksums,
        "topology": {
            "node_count": num_nodes,
            "edge_count_total": num_edges,
            "edge_counts_by_relation": {"txs_txs": num_edges},
            "is_directed": True,          # 資金流動具備明確方向性
            "has_edge_type": False,       # 針對 txs 子圖而言是單一關係
            "relation_type": "single-relation"
        },
        "node_attributes": {
            "feature_dim": feature_dim,
            "feature_dtype": "float32",   # Ingestion 後統一轉型
            "has_explicit_entity_semantics": True # Transaction ID
        },
        "supervision": {
            "label_type": "multiclass_with_unsupervised", # 1: Fraud, 2: Benign, 3: Unknown
            "label_distribution": label_distribution,
            "has_official_split": False   # 官方無給定明確 array mask，通常依照 time step 切分
        },
        "temporal": {
            "has_edge_timestamp": False,  # 時間是掛在 Node 上 (Time step)
            "node_time_step_range": [time_min, time_max],
            "temporal_capability": "native" # 直接支援 OOT 切分
        }
    }

    # 5. 確保輸出目錄存在並寫入 JSON
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=4, ensure_ascii=False)
        
    print(f"Manifest 產生成功！已儲存至: {output_path}")
    print(json.dumps(manifest, indent=2))

if __name__ == '__main__':
    generate_elliptic_manifest()