import numpy as np
import tracemalloc
import threading
import time
from typing import Dict, List
from sklearn.metrics import average_precision_score, roc_auc_score

# 嘗試載入 pynvml 以支援 GPU VRAM 監控
try:
    import pynvml
    HAS_PYNVML = True
except ImportError:
    HAS_PYNVML = False
    print("[Warning] 未偵測到 pynvml，GPU VRAM 監控功能將被停用。")

class MetricsEvaluator:
    """
    評估管線：統一標準化評估，強制綁定 AUCPR 為核心指標，
    並支援實務導向的 Recall@K 評估。
    """
    def __init__(self, top_k_ratios: List[float] = [0.01, 0.05]):
        """
        :param top_k_ratios: 定義實務上關注的 Top K 比例 (預設為前 1% 與前 5%)
        """
        self.top_k_ratios = top_k_ratios

    def compute_comprehensive_metrics(self, y_true: np.ndarray, y_pred_prob: np.ndarray) -> Dict[str, float]:
        """
        計算全方位評估指標。
        """
        if len(y_true) == 0 or len(np.unique(y_true)) < 2:
            return {"AUCPR": 0.0, "ROC_AUC": 0.0}
            
        # 1. 核心排序指標
        aucpr = average_precision_score(y_true, y_pred_prob)
        roc_auc = roc_auc_score(y_true, y_pred_prob)
        
        metrics = {
            "AUCPR": float(aucpr),
            "ROC_AUC": float(roc_auc)
        }
        
        # 2. 實務導向指標：Recall@K
        total_positives = np.sum(y_true == 1)
        if total_positives == 0:
            for k in self.top_k_ratios:
                metrics[f"Recall@{int(k*100)}%"] = 0.0
            return metrics
            
        # 依預測機率由大到小排序
        sorted_indices = np.argsort(y_pred_prob)[::-1]
        sorted_y_true = y_true[sorted_indices]
        
        n_samples = len(y_true)
        for k in self.top_k_ratios:
            top_k_count = max(1, int(n_samples * k))
            top_k_y_true = sorted_y_true[:top_k_count]
            
            # 在 Top K 中成功抓到的詐騙節點數量 / 總詐騙節點數量
            recall_at_k = np.sum(top_k_y_true == 1) / total_positives
            metrics[f"Recall@{int(k*100)}%"] = float(recall_at_k)
            
        return metrics


class HardwareProfiler:
    """
    跨框架記憶體探針。
    整合 tracemalloc (針對 CPU/RAM) 與 pynvml (針對 GPU/VRAM)，
    在每個模型推論與訓練的迴圈前後掛載，精確記錄「峰值記憶體 (Peak Memory)」。
    """
    def __init__(self, device_id: int = 0, poll_interval: float = 0.05):
        self.device_id = device_id
        self.poll_interval = poll_interval
        self.has_gpu = False
        
        if HAS_PYNVML:
            try:
                pynvml.nvmlInit()
                self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)
                self.has_gpu = True
            except pynvml.NVMLError as e:
                print(f"[Profiler] 初始化 GPU {self.device_id} 失敗: {e}")

        # 背景輪詢相關狀態
        self._stop_event = threading.Event()
        self.peak_gpu_memory = 0.0
        self.monitor_thread = None

    def _monitor_gpu(self):
        """背景執行緒：以極高頻率捕捉 GPU 記憶體峰值。"""
        while not self._stop_event.is_set():
            try:
                info = pynvml.nvmlDeviceGetMemoryInfo(self.gpu_handle)
                used_mb = info.used / (1024 ** 2)
                if used_mb > self.peak_gpu_memory:
                    self.peak_gpu_memory = used_mb
            except:
                pass
            time.sleep(self.poll_interval)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    def start(self):
        """啟動記憶體追蹤探針"""
        # 啟動 CPU 記憶體追蹤
        tracemalloc.start()
        
        # 啟動 GPU 峰值監控執行緒
        if self.has_gpu:
            self.peak_gpu_memory = 0.0
            self._stop_event.clear()
            self.monitor_thread = threading.Thread(target=self._monitor_gpu, daemon=True)
            self.monitor_thread.start()

    def stop(self) -> Dict[str, float]:
        """停止追蹤並回傳峰值與當前記憶體狀態"""
        # 取得 CPU 峰值與當前記憶體
        current_cpu, peak_cpu = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        metrics = {
            "Peak_RAM_MB": float(peak_cpu / (1024 ** 2)),
            "Current_RAM_MB": float(current_cpu / (1024 ** 2))
        }
        
        # 停止並收集 GPU 峰值記憶體
        if self.has_gpu:
            self._stop_event.set()
            if self.monitor_thread and self.monitor_thread.is_alive():
                self.monitor_thread.join(timeout=1.0)
            
            try:
                info = pynvml.nvmlDeviceGetMemoryInfo(self.gpu_handle)
                current_gpu_mb = info.used / (1024 ** 2)
                # 確保峰值不會低於最終取得的當前值
                peak_gpu_mb = max(self.peak_gpu_memory, current_gpu_mb)
                metrics["Peak_VRAM_MB"] = float(peak_gpu_mb)
                metrics["Current_VRAM_MB"] = float(current_gpu_mb)
            except:
                metrics["Peak_VRAM_MB"] = 0.0
                metrics["Current_VRAM_MB"] = 0.0
        else:
            metrics["Peak_VRAM_MB"] = 0.0
            metrics["Current_VRAM_MB"] = 0.0
            
        return metrics