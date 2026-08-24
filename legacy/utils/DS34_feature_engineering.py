# utils/feature_engineering.py
import pandas as pd
import numpy as np
from typing import Dict, Any

class TopologicalFeatureExtractor:
    """
    動態拓樸特徵萃取器。
    嚴格依賴已截斷的「歷史子圖快照 (Snapshot)」，動態計算節點在特定時間點的拓樸屬性。
    """
    def __init__(self, config: Dict[str, Any], total_nodes: int):
        self.config = config
        self.total_nodes = total_nodes
        self.types = config.get('feature_engineering', {}).get('degree_types', ['in', 'out'])

    def compute_historical_degrees(self, snapshot_edges: pd.DataFrame, phase: str) -> pd.DataFrame:
        """
        基於時間快照，重新計算歷史入度、出度與總度數。
        """
        print(f"\n[Feature Eng] 啟動時序度數重置程序 | 基準快照: {phase.upper()}")
        
        # 1. 計算出度 (Out-degree: 節點作為 source 的次數)
        out_deg_series = snapshot_edges['source'].value_counts()
        # 強制對齊全局節點索引 (未出現在邊界列表中的節點，度數補 0)
        out_deg = out_deg_series.reindex(range(self.total_nodes), fill_value=0).astype(np.int32)
        
        # 2. 計算入度 (In-degree: 節點作為 target 的次數)
        in_deg_series = snapshot_edges['target'].value_counts()
        in_deg = in_deg_series.reindex(range(self.total_nodes), fill_value=0).astype(np.int32)
        
        # 3. 組裝特徵 DataFrame
        degree_features = pd.DataFrame(index=range(self.total_nodes))
        
        if 'out' in self.types:
            degree_features[f'hist_out_degree_{phase}'] = out_deg
        if 'in' in self.types:
            degree_features[f'hist_in_degree_{phase}'] = in_deg
        if 'total' in self.types:
            degree_features[f'hist_total_degree_{phase}'] = out_deg + in_deg
            
        print(f"  * 成功萃取 {degree_features.shape[1]} 維歷史拓樸特徵 (已對齊 {self.total_nodes:,} 個節點)")
        
        # 4. 統計微觀稽核 (抽查最大度數的衰減情況)
        max_out = degree_features[f'hist_out_degree_{phase}'].max()
        max_in = degree_features[f'hist_in_degree_{phase}'].max()
        print(f"  * 當前快照最大出度: {max_out:,} | 最大入度: {max_in:,}")
        
        return degree_features