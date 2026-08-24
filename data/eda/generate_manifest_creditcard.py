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

def generate_creditcard_manifest():
    """
    根據 DSGLRGBoost Ingestion Contract，
    萃取 Kaggle Credit Card Fraud 資料集的 metadata 並匯出為 manifest JSON。
    """
    # 根據腳本位置推導相對路徑
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, '..', 'Kaggle_Credit_Card_Fraud.csv')
    output_path = os.path.join(current_dir, '..', 'processed', 'creditcard_manifest.json')
    
    print(f"正在分析資料集: {dataset_path} ...")
    
    # 由於 Credit Card 資料集可能不在開發環境中，加入 fallback 處理
    if os.path.exists(dataset_path):
        file_checksum = compute_checksum(dataset_path)
        try:
            df = pd.read_csv(dataset_path)
            num_nodes = len(df)
            label_dist = {str(k): int(v) for k, v in df['is_fraud'].value_counts().to_dict().items()}
        except Exception as e:
            print(f"讀取 CSV 發生錯誤: {e}")
            return
    else:
        print("警告: 找不到實體檔案，將使用 EDA 報告結果作為預設值。")
        file_checksum = "unavailable_in_env"
        num_nodes = 10000
        label_dist = {"0": 9849, "1": 151}

    # 組合 Manifest (根據 Ingestion Contract)
    # 特別注意：Kaggle Credit Card 是 Tabular 資料，原生 edge 數量為 0
    manifest = {
        "dataset_name": "Kaggle Credit Card Fraud Dataset",
        "version": "1.0",
        "source": "Kaggle",
        "raw_file_checksum": file_checksum,
        "topology": {
            "node_count": num_nodes,
            "node_semantics": "one transaction = one node",
            "edge_count_total": 0,
            "edge_counts_by_relation": {},
            "is_directed": False,
            "has_edge_type": False,
            "relation_type": "tabular-to-graph"
        },
        "node_attributes": {
            # 總共 10 欄，扣除 transaction_id (identifier) 與 is_fraud (label) 後為 8 維
            "feature_dim": 8,
            "feature_dtype": "mixed (numeric and categorical)",
            "has_explicit_entity_semantics": True
        },
        "supervision": {
            "label_type": "binary",
            "label_distribution": label_dist,
            "has_official_split": False
        },
        "temporal": {
            "has_edge_timestamp": False,
            "temporal_capability": "derived"
        }
    }

    # 確保輸出目錄存在並寫入 JSON
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=4, ensure_ascii=False)
        
    print(f"Manifest 產生成功！已儲存至: {output_path}")
    print(json.dumps(manifest, indent=2))

if __name__ == '__main__':
    generate_creditcard_manifest()
