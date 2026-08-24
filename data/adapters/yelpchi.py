"""
adapters/yelpchi.py
===================
Stage 4 —— static multi-relation + feature sparsity 驗證 (Regulation §20)。

EDA / manifest 事實::

    features (45954, 32) csc     label (1, 45954)，{0: 39277, 1: 6677}
    homo     nnz 7,693,958       net_rur nnz    98,630
    net_rtr  nnz 1,147,232       net_rsr nnz 6,805,486

注意 EDA 報告中 YelpChi 的 features 稀疏度顯示為 99.9%，與 Amazon 的
58.4% 落差極大；這會直接影響 Methodology §IV-A 的 cosine similarity 分佈
(近乎正交的特徵對會把大量邊推向 w≈0)，是 static 實驗必須單獨檢視的現象。
"""

from __future__ import annotations

from .matbase import MatMultiRelationAdapter


class YelpChiAdapter(MatMultiRelationAdapter):

    name = "yelpchi"
    version = "1.0"
    source = "Literature (YelpChi/Amazon unified format, Rayana & Akoglu)"
    mat_file = "YelpChi.mat"
    relation_keys = ("homo", "net_rur", "net_rtr", "net_rsr")
    union_view_keys = ("homo",)
    entity_semantics = (
        "node = 一則 Yelp 評論；"
        "R-U-R 同一使用者發表、R-T-R 同一商家同一月份、R-S-R 同一商家同一星等"
    )
    default_files = {"mat": "YelpChi.mat"}
