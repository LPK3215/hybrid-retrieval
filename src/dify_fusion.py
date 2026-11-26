"""dify_fusion.py —— 复刻 Dify 的线性加权融合（weight_rerank.py 核心算法的去壳版）。

口径核实自 Dify 仓库 main @2026-11-26 的 core/rag/rerank/weight_rerank.py：

    score = vector_weight × cosine(query_vec, doc_vec)
          + keyword_weight × cos_tfidf(query_terms, doc_terms)

- 关键词侧是 jieba 抽词后的 **TF-IDF 余弦**（源码方法注释误写为 BM25，实现不是）；
- IDF 基于当前候选集估计：log((1 + N) / (1 + df)) + 1；
- query 与每个 doc 各自算 TF-IDF 向量后取交集做余弦；
- 两路分数同量纲（都是 0~1 的相似度），因此可以直接线性加权。

本模块只依赖 jieba，不接任何模型服务：向量分数由调用方从 VectorIndex 检索取得。
默认权重各 0.5（Dify 在检索设置里暴露两个权重，缺省口径即各半）。
"""

import math
from collections import Counter

import jieba


def extract_keywords(text: str) -> list[str]:
    """jieba 抽词（与 Dify jieba_keyword_table_handler 同一路数，去停用词从简）。"""
    return [t for t in jieba.lcut(text) if t.strip()]


def tfidf_cosines(query_terms: list[str], doc_terms_list: list[list[str]]) -> list[float]:
    """query 与候选集内每个 doc 的 TF-IDF 余弦，IDF 由候选集估计。"""
    total = len(doc_terms_list)
    if total == 0:
        return []

    all_terms = set()
    for terms in doc_terms_list:
        all_terms.update(terms)

    idf = {
        term: math.log((1 + total) / (1 + sum(1 for terms in doc_terms_list if term in terms))) + 1
        for term in all_terms
    }

    def _vec(terms):
        counts = Counter(terms)
        return {t: c * idf[t] for t, c in counts.items() if t in idf}

    q_vec = _vec(query_terms)
    out = []
    for terms in doc_terms_list:
        d_vec = _vec(terms)
        common = set(q_vec) & set(d_vec)
        numerator = sum(q_vec[t] * d_vec[t] for t in common)
        denominator = math.sqrt(sum(v * v for v in q_vec.values())) * math.sqrt(
            sum(v * v for v in d_vec.values())
        )
        out.append(numerator / denominator if denominator else 0.0)
    return out


def weighted_scores(
    query: str,
    vector_scores: list[float],
    doc_terms_list: list[list[str]],
    vector_weight: float = 0.5,
    keyword_weight: float = 0.5,
) -> list[float]:
    """按 Dify 口径融合两路分数；doc_terms_list[i] 与 vector_scores[i] 一一对应。"""
    kw = tfidf_cosines(extract_keywords(query), doc_terms_list)
    return [
        vector_weight * v + keyword_weight * k
        for v, k in zip(vector_scores, kw, strict=True)
    ]
