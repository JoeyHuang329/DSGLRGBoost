import os
import gc
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from .base_loader import BaseTemporalGraphLoader
import matplotlib.pyplot as plt
import seaborn as sns

class DGraphFinLoader(BaseTemporalGraphLoader):
    """
    DGraph-Fin 資料集專用載入器 (完整第一階段實作)。
    負責解析 .npz 檔案、記憶體降階、時序單調排序、拓樸對齊與基礎 EDA 報告。
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.raw_data_path = self.config.get('raw_data_path', 'data/raw/dgraphfin.npz')
        self._raw_nodes = pd.DataFrame()
        self._raw_edges = pd.DataFrame()
        self.output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'report'))
        os.makedirs(self.output_dir, exist_ok=True)

    def _reduce_mem_usage(self, df: pd.DataFrame, name: str = "DataFrame") -> pd.DataFrame:
        """記憶體強制降階函數"""
        start_mem = df.memory_usage().sum() / 1024**2
        
        for col in df.columns:
            col_type = df[col].dtype
            if col_type == 'object':
                df[col] = df[col].astype('category')
                continue
            if col_type != object:
                c_min = df[col].min()
                c_max = df[col].max()
                if str(col_type)[:3] == 'int':
                    if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                        df[col] = df[col].astype(np.int8)
                    elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                        df[col] = df[col].astype(np.int16)
                    elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                        df[col] = df[col].astype(np.int32)
                else:
                    df[col] = df[col].astype(np.float32)
                        
        end_mem = df.memory_usage().sum() / 1024**2
        print(f"[{name}] 記憶體優化: {start_mem:.2f} MB -> {end_mem:.2f} MB")
        return df

    def load_raw_data(self) -> None:
        """[1.3] 載入原始 NPZ 並進行記憶體優化"""
        print(f"\n[階段 1.3] 正在載入原始資料: {self.raw_data_path}")
        if not os.path.exists(self.raw_data_path):
            raise FileNotFoundError(f"找不到檔案：{self.raw_data_path}")

        data = np.load(self.raw_data_path, allow_pickle=True)
        
        x_data = data.get('x', np.array([]))
        y_data = data.get('y', np.array([]))
        
        feature_cols = [f'feat_{i}' for i in range(x_data.shape[1])]
        self._raw_nodes = pd.DataFrame(x_data, columns=feature_cols)
        self._raw_nodes['label'] = y_data
        
        del x_data, y_data
        
        edge_index = data.get('edge_index', np.array([[], []]))
        edge_time = data.get('edge_timestamp', np.array([]))
        
        # 修正切片方式：提取整條 Column
        self._raw_edges = pd.DataFrame({
            'source': edge_index[:, 0],
            'target': edge_index[:, 1],
            'timestamp': edge_time
        })
        
        del edge_index, edge_time, data
        gc.collect() 
        
        self._raw_nodes = self._reduce_mem_usage(self._raw_nodes, "Node Features")
        self._raw_edges = self._reduce_mem_usage(self._raw_edges, "Temporal Edges")

    def enforce_time_sorting(self) -> None:
        """[1.4 & 1.5] 全局時序嚴格單調排序、拓樸對齊與孤立點掃描"""
        print("\n[階段 1.4] 執行時序單調性重建與重映射...")
        num_nodes = len(self._raw_nodes)
        self.config.setdefault('dataset', {})['total_nodes'] = num_nodes

        # 計算節點誕生時間軸
        src_min = self._raw_edges.groupby('source')['timestamp'].min()
        dst_min = self._raw_edges.groupby('target')['timestamp'].min()
        node_birth_time = pd.concat([src_min, dst_min]).groupby(level=0).min()
        
        max_ts = self._raw_edges['timestamp'].max()
        all_nodes_time = pd.Series(max_ts + 1, index=np.arange(num_nodes))
        all_nodes_time.update(node_birth_time)

        # 排序與重映射矩陣
        sort_idx = all_nodes_time.sort_values(kind='mergesort').index
        remapping = np.zeros(num_nodes, dtype=np.int32)
        remapping[sort_idx] = np.arange(num_nodes)

        # 節點特徵重排
        self._raw_nodes = self._raw_nodes.iloc[sort_idx].reset_index(drop=True)
        
        print("\n[階段 1.5] 啟動拓樸一致性檢驗與孤立點掃描...")
        self._raw_edges['source'] = remapping[self._raw_edges['source'].values]
        self._raw_edges['target'] = remapping[self._raw_edges['target'].values]
        
        invalid_mask = (self._raw_edges['source'] >= num_nodes) | (self._raw_edges['target'] >= num_nodes)
        if invalid_mask.sum() > 0:
            self._raw_edges = self._raw_edges[~invalid_mask]
            
        self._raw_edges = self._raw_edges.sort_values(by='timestamp').reset_index(drop=True)
        
        print("[Loader] 正在精確計算與對齊節點誕生時間 (Node Birth Times)...")
        
        # 1. 分別計算節點作為發起方 (source) 與接收方 (target) 的最早時間
        min_src_time = self._raw_edges.groupby('source')['timestamp'].min()
        min_dst_time = self._raw_edges.groupby('target')['timestamp'].min()
        
        # 2. 合併兩者並取絕對最小值 (確保抓到該節點的"初次曝光"時間)
        birth_series = pd.concat([min_src_time, min_dst_time], axis=1).min(axis=1)
        
        # 3. 【致命臭蟲修復區】絕對不能直接拿 birth_series.values！
        # 必須以總節點數為基底建立陣列，將算出的時間映射到正確的 Node ID 索引上。
        total_nodes = self.config['dataset']['total_nodes']
        node_birth_times = np.full(total_nodes, np.inf) 
        
        # 透過 Pandas 的 Index (即 Node ID) 精確賦值
        node_birth_times[birth_series.index] = birth_series.values
        
        # 存回實例變數
        self._node_birth_times = node_birth_times

        connected_nodes = np.unique(np.concatenate([
            self._raw_edges['source'].values, 
            self._raw_edges['target'].values
        ]))
        
        orphan_mask = np.ones(num_nodes, dtype=bool)
        orphan_mask[connected_nodes] = False
        self._raw_nodes['is_orphan'] = orphan_mask

        del connected_nodes, orphan_mask, sort_idx, remapping, all_nodes_time
        gc.collect()

    def generate_factual_report(self) -> None:
        """[1.6] 基礎複雜度探勘與事實報告生成"""
        print("\n" + "="*50)
        print("DGraph-Fin 資料集身分證 (Dataset ID Card)")
        print("="*50)
        
        # 1. 拓樸規模證據
        V = len(self._raw_nodes)
        E = len(self._raw_edges)
        avg_degree = (E * 2) / V if V > 0 else 0
        min_ts, max_ts = self._raw_edges['timestamp'].min(), self._raw_edges['timestamp'].max()
        
        print(f"[拓樸規模]")
        print(f"  * 總節點數 |V|: {V:,}")
        print(f"  * 總邊數 |E|: {E:,}")
        print(f"  * 平均度數 (Avg Degree): {avg_degree:.2f}")
        print(f"  * 時間跨度: Timestamp {min_ts} ~ {max_ts}")
        print(f"  * 孤立節點佔比: {self._raw_nodes['is_orphan'].mean():.2%}")

        # 2. 極端不平衡證據與缺失狀況
        # 在 DGraph-Fin 中，通常標籤為 0 (正常), 1 (詐騙)，其餘 (如 2, 3) 視為 Unlabeled/Background
        y = self._raw_nodes['label']
        fraud_count = (y == 1).sum()
        normal_count = (y == 0).sum()
        labeled_count = fraud_count + normal_count
        unlabeled_count = V - labeled_count
        
        print(f"\n[標籤分佈與極端不平衡]")
        print(f"  * 無標籤/背景節點 (Unlabeled): {unlabeled_count:,} ({unlabeled_count/V:.2%})")
        if labeled_count > 0:
            fraud_ratio = fraud_count / labeled_count
            print(f"  * 正常節點 (Class 0): {normal_count:,}")
            print(f"  * 詐騙節點 (Class 1): {fraud_count:,}")
            print(f"  ** 詐騙類別佔比 (Fraud Ratio): {fraud_ratio:.2%} (相對於已知標籤)")
        
        # 3. 特徵缺失值報告
        feature_cols = [c for c in self._raw_nodes.columns if c.startswith('feat_')]
        missing_feats = self._raw_nodes[feature_cols].isnull().sum().sum()
        total_feats = V * len(feature_cols)
        
        print(f"\n[特徵缺失報告]")
        print(f"  * 特徵矩陣缺失率: {missing_feats / total_feats:.4%}")
        print("="*50 + "\n")

    def get_node_features(self) -> pd.DataFrame:
        return self._raw_nodes.drop(columns=['label', 'is_orphan'])

    def get_temporal_edges(self) -> pd.DataFrame:
        return self._raw_edges

    def get_labels(self) -> pd.Series:
        return self._raw_nodes['label']
    
    def track_temporal_distribution(self):
        """
        [階段 2.1 實作] 追蹤標籤隨時間的動態分佈，偵測爆發性攻擊週期。
        """
        print("\n[階段 2.1] 啟動時序動態標籤分佈追蹤...")
        
        # 1. 準備資料：篩選出有標籤的節點 (Class 0 與 1)
        # 備註：我們需要回到 1.4 節計算出的 node_birth_time
        labeled_mask = self._raw_nodes['label'].isin([0, 1])
        temp_df = self._raw_nodes[labeled_mask].copy()
        
        # 為了計算分佈，我們需要將「誕生時間」附加回節點。
        # 在 1.4 節中，我們已經根據 node_birth_time 進行了排序
        # 這裡我們直接利用重映射後的邊界列表來反推每個節點的物理 timestamp
        node_timestamps = self._raw_edges.groupby('target')['timestamp'].min()
        temp_df['birth_timestamp'] = self._node_birth_times[temp_df.index]

        # 2. 以時間戳為單位進行聚合
        temporal_stats = temp_df.groupby('birth_timestamp')['label'].agg([
            ('normal_count', lambda x: (x == 0).sum()),
            ('fraud_count', lambda x: (x == 1).sum()),
            ('total_count', 'count')
        ]).reset_index()

        # 計算瞬時詐騙率
        temporal_stats['fraud_ratio'] = temporal_stats['fraud_count'] / temporal_stats['total_count']

        # 3. 視覺化分析
        fig, ax1 = plt.subplots(figsize=(14, 6))

        # 繪製正常與詐騙樣本數量 (堆疊長條圖)
        sns.lineplot(data=temporal_stats, x='birth_timestamp', y='total_count', ax=ax1, label='Total Labeled Nodes', color='gray', alpha=0.3)
        ax1.set_ylabel('Node Count')
        ax1.set_xlabel('Global Timestamp')

        # 建立雙軸繪製詐騙率 (這才是偵測 Bursty Attacks 的關鍵)
        ax2 = ax1.twinx()
        sns.lineplot(data=temporal_stats, x='birth_timestamp', y='fraud_ratio', ax=ax2, color='red', label='Instantaneous Fraud Ratio')
        ax2.set_ylabel('Fraud Ratio (%)', color='red')
        
        # 標註爆發性攻擊閾值 (例如大於全局平均 2 倍處)
        avg_ratio = temporal_stats['fraud_ratio'].mean()
        ax2.axhline(avg_ratio, color='red', linestyle='--', alpha=0.5)
        ax2.text(0, avg_ratio, f' Global Avg: {avg_ratio:.2%}', color='red', va='bottom')

        plt.title('Temporal Label Distribution & Bursty Attack Detection (DGraph-Fin)')
        plt.grid(True, alpha=0.2)
        output_path = os.path.join(self.output_dir, 'temporal_label_distribution.png')
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  # 時序標籤分佈圖已儲存至: {output_path}")

        # 4. 產出事實洞察
        bursty_periods = temporal_stats[temporal_stats['fraud_ratio'] > avg_ratio * 2]
        print(f"  # 偵測到 {len(bursty_periods)} 個潛在爆發攻擊時點。")
        print(f"  # 系統預熱建議：前 {int(temporal_stats['birth_timestamp'].min() + 50)} 個 Time Steps 拓樸結構較不穩定。\n")
        
        return temporal_stats

    def execute_pipeline(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """覆寫並整合第一階段所有流程"""
        self.load_raw_data()
        self.enforce_time_sorting()
        self.generate_factual_report() # 插入 1.6 事實報告
        
        self._node_features = self.get_node_features()
        self._temporal_edges = self.get_temporal_edges()
        self._labels = self.get_labels()
        
        self._audit_data_integrity()
        self.track_temporal_distribution() # 修正這裡：拿掉前方的底線
        return self._node_features, self._temporal_edges, self._labels