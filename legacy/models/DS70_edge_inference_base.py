"""
DS70_edge_inference_base.py — 邊符號權重推斷器抽象基類
========================================================
所有邊權重推斷策略的共同介面。

設計動機：
  論文要做多種負邊推斷策略的 ablation：
    - 純 label-based（強訊號但量少）
    - feature cosine（量多但訊號弱）
    - hybrid（label 覆寫 cosine）
    - 未來可能：structural asymmetry / k-NN / random
  把策略 polymorphic 化，能在 experiments 裡乾淨地切換。
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import numpy as np


class BaseEdgeInferrer(ABC):
    """
    邊權重推斷器抽象基類。

    所有子類在 __init__ 收齊建構參數（邊索引、節點資訊、超參），
    再呼叫 infer() 一次性產出權重向量。

    回傳的權重應落在 [-1, +1] 區間。
    """

    @abstractmethod
    def infer(self) -> np.ndarray:
        """
        Returns
        -------
        weights : np.ndarray, shape (n_edges,), dtype float32
            連續或離散符號邊權重，值域 [-1, +1]。
        """
        ...

    @abstractmethod
    def report(self, weights: np.ndarray) -> Dict[str, Any]:
        """
        診斷報表（在 infer 後呼叫，回傳統計資訊）。
        子類自行決定要記錄什麼。
        """
        ...

    def print_report(self, weights: np.ndarray) -> None:
        """格式化印出 report() 的結果。"""
        info = self.report(weights)
        print(f"\n[{self.__class__.__name__}] 邊權重推斷摘要:")
        for k, v in info.items():
            if isinstance(v, float):
                print(f"  {k:24s}: {v:.4f}")
            else:
                print(f"  {k:24s}: {v}")
