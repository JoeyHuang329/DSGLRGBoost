"""
adapters/amazon.py
==================
Stage 3 —— static multi-relation 泛化驗證 (Ingestion Regulation §20)。

EDA / manifest 事實::

    features (11944, 25) csc     label (1, 11944)，{0: 11123, 1: 821}
    homo     nnz 8,796,784       net_upu nnz   351,216
    net_usu  nnz 7,132,958       net_uvu nnz 2,073,474

Regulation §4：11,944 個 Amazon entity 直接視為 node；四個矩陣視為不同
relation view，不得在 ingestion 階段混成一張普通 adjacency。
"""

from __future__ import annotations

from .matbase import MatMultiRelationAdapter


class AmazonAdapter(MatMultiRelationAdapter):

    name = "amazon"
    version = "1.0"
    source = "Literature (YelpChi/Amazon unified format, McAuley & Leskovec)"
    mat_file = "Amazon.mat"
    relation_keys = ("homo", "net_upu", "net_usu", "net_uvu")
    union_view_keys = ("homo",)
    entity_semantics = (
        "node = 一位 Amazon 使用者 (reviewer)；"
        "U-P-U 同一商品下的共評關係、U-S-U 一週內評分等級相同、U-V-U 評分文字 TF-IDF 相似度前 5%"
    )
    default_files = {"mat": "Amazon.mat"}
