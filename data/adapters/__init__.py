"""
adapters/__init__.py
====================
Regulation §3：每一個資料集只允許有一個 adapter。此註冊表即該規則的實作。
"""

from typing import Dict, Type

from .amazon import AmazonAdapter
from .base import BaseAdapter, compute_checksum
from .creditcard import CreditCardAdapter
from .dgraphfin import DGraphFinAdapter
from .elliptic import EllipticAdapter
from .yelpchi import YelpChiAdapter

ADAPTER_REGISTRY: Dict[str, Type[BaseAdapter]] = {
    "dgraphfin": DGraphFinAdapter,
    "elliptic": EllipticAdapter,
    "amazon": AmazonAdapter,
    "yelpchi": YelpChiAdapter,
    "creditcard": CreditCardAdapter,
}

#: Regulation §20 / §22 的建議執行順序
EXECUTION_ORDER = ["dgraphfin", "elliptic", "amazon", "yelpchi", "creditcard"]


def get_adapter(name: str) -> Type[BaseAdapter]:
    if name not in ADAPTER_REGISTRY:
        raise KeyError(f"未知的資料集 '{name}'；可用：{list(ADAPTER_REGISTRY)}")
    return ADAPTER_REGISTRY[name]


__all__ = ["ADAPTER_REGISTRY", "EXECUTION_ORDER", "get_adapter",
           "BaseAdapter", "compute_checksum",
           "DGraphFinAdapter", "EllipticAdapter", "AmazonAdapter",
           "YelpChiAdapter", "CreditCardAdapter"]
