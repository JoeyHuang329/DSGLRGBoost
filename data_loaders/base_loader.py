import abc
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any

class BaseTemporalGraphLoader(abc.ABC):
    """
    動態圖譜資料載入器的抽象基底類別 (Abstract Base Class)。
    強制規範所有金融圖譜資料集 (如 DGraph-Fin, Elliptic) 必須實作的方法，
    確保主訓練迴圈 (train.py) 的 API 呼叫絕對一致。
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化 Loader。
        接收來自 configs/ 下的 YAML 設定檔轉換而成的字典。
        """
        self.config = config

        # 資料容器預配置
        # 注意：pd.Series() 不指定 dtype 在 pandas ≥ 1.5 會拋 FutureWarning，
        # 明確宣告型別維持工業級程式碼的整潔性。
        self._node_features: pd.DataFrame = pd.DataFrame()
        self._temporal_edges: pd.DataFrame = pd.DataFrame()
        self._labels: pd.Series = pd.Series(dtype='float32')

    @abc.abstractmethod
    def load_raw_data(self) -> None:
        """
        [契約 1] 載入原始資料。
        開發者必須實作讀取 CSV, Numpy, 或 Parquet 檔案的邏輯，
        並在此階段完成記憶體優化 (如 float64 降階為 float32)。
        """
        pass

    @abc.abstractmethod
    def enforce_time_sorting(self) -> None:
        """
        [契約 2] 強制時序單調排序 (Critical 防穿越防線)。
        開發者必須根據 timestamp 或 time_step 對 DataFrame 進行排序，
        並重置 Index (reset_index) 確保物理層面的單調遞增。
        """
        pass

    @abc.abstractmethod
    def get_node_features(self) -> pd.DataFrame:
        """
        [契約 3] 萃取節點特徵矩陣。
        確保回傳的 DataFrame Index 與全局 Node ID 嚴格對齊。
        """
        pass

    @abc.abstractmethod
    def get_temporal_edges(self) -> pd.DataFrame:
        """
        [契約 4] 萃取時序邊界列表。
        強制回傳至少包含 ['source', 'target', 'timestamp'] 欄位的 DataFrame。
        """
        pass

    @abc.abstractmethod
    def get_labels(self) -> pd.Series:
        """
        [契約 5] 萃取標籤。
        回傳節點標籤 (通常 0 為正常, 1 為詐騙，或處理 Unlabeled 狀態)。
        """
        pass

    def execute_pipeline(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """
        標準化資料處理管線 (Template Method Pattern)。
        此方法『不允許』被子類別覆寫。它鎖死了資料處理的先後順序，
        確保在獲取特徵與邊界前，絕對已經執行過時間排序。
        """
        print("[Loader] 啟動資料載入管線...")
        
        # 1. 載入與降階
        self.load_raw_data()
        
        # 2. 強制防穿越排序
        self.enforce_time_sorting()
        
        # 3. 獲取標準化資料結構
        self._node_features = self.get_node_features()
        self._temporal_edges = self.get_temporal_edges()
        self._labels = self.get_labels()

        # 4. 自動化稽核與防呆斷言 (Assertion Defense)
        self._audit_data_integrity()

        print("[Loader] 資料載入與時序稽核完成。")
        return self._node_features, self._temporal_edges, self._labels

    def _audit_data_integrity(self) -> None:
        """
        內部防護網：在資料交給 train.py 之前進行物理檢查。
        """
        assert not self._node_features.empty, "錯誤：節點特徵矩陣為空！"
        assert not self._temporal_edges.empty, "錯誤：時序邊界列表為空！"
        assert 'source' in self._temporal_edges.columns, "邊界列表缺少 'source' 欄位"
        assert 'target' in self._temporal_edges.columns, "邊界列表缺少 'target' 欄位"
        assert 'timestamp' in self._temporal_edges.columns, "邊界列表缺少致命的 'timestamp' 欄位"
        
        # 檢查 Index 單調性 (防穿越底線)
        if not self._temporal_edges['timestamp'].is_monotonic_increasing:
            raise ValueError("嚴重錯誤：時間戳未呈現單調遞增，有未來資訊穿越風險！")