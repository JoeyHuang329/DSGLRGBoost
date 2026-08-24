"""
DSGLRGBoost Graph Layer
=======================

    (X, E) -> W in [-1,+1]^{N x N} -> L_tilde

本層沒有任何可學習參數（方法文件 §III 的分層宣告）。它只透過唯讀資產與相鄰層溝通：
向上讀 ingestion 的 canonical artefacts，向下交付 signed 快照與運算子。
"""

from .config import GraphLayerConfig, LaplacianConfig, SignedWeightConfig  # noqa: F401
from .operator import (  # noqa: F401
    SignedLaplacian,
    SignedLaplacianOperator,
    build_unsigned_control,
    verify_energy_decomposition,
)
from .signed_weights import (  # noqa: F401
    SignedWeightBuilder,
    SignedWeights,
    compare_with_reference,
)

__all__ = [
    "GraphLayerConfig", "SignedWeightConfig", "LaplacianConfig",
    "SignedWeightBuilder", "SignedWeights", "compare_with_reference",
    "SignedLaplacianOperator", "SignedLaplacian",
    "verify_energy_decomposition", "build_unsigned_control",
]
