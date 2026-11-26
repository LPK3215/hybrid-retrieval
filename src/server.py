"""server.py —— 混合检索工具网关。

端点：
  GET  /                  → 前端单页（static/index.html）
  GET  /api/health        → 索引状态与模型信息
  GET  /api/queries       → 标注测试集（供前端匹配 gold、实时算指标）
  POST /api/search        → {"q","mode","top_k"} → 命中块 + 时延
  POST /api/regression    → 参考问题回归：逐题 R@k/通过与否 + 汇总（质量闭环）
  GET  /api/runs          → runs/ 下最近一次 bench summary
  GET  /api/blocks        → 块抽样（doc_id / section / 前 200 字）

模式：vector / bm25 / rrf / rrf_rerank / weighted（Dify 式线性加权）。重排模型首次请求时懒加载。
"""

import json
import time
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config, corpus, metrics
from .index import BM25Index, VectorIndex
from .retriever import HybridRetriever

app = FastAPI(title="混合检索工具网关", version="1.0.0", docs_url=None, redoc_url=None)

_retr = None
_reranker = None


def get_retriever() -> HybridRetriever:
    global _retr
    if _retr is None:
        vi = VectorIndex()
        try:
            bi = BM25Index.load()
        except FileNotFoundError:
            blocks = corpus.load_blocks()["blocks"]
            bi = BM25Index([b["block_id"] for b in blocks], [b["text"] for b in blocks])
        _retr = HybridRetriever(vi, bi)
    return _retr


def load_blocks_map():
    return {b["block_id"]: b for b in corpus.load_blocks()["blocks"]}


@app.get("/api/health")
def health():
    r = get_retriever()
    return {
        "status": "ok",
        "blocks": r.vi.count(),
        "embed_model": config.EMBED_MODEL,
        "rerank_model": config.RERANK_MODEL,
        "loaded_at": datetime.now().isoformat(timespec="seconds"),
    }


@app.get("/api/queries")
def queries():
    return json.loads(config.QUERIES_PATH.read_text(encoding="utf-8"))


@app.get("/api/blocks")
def blocks(doc_id: str = "", limit: int = 20):
    all_blocks = corpus.load_blocks()["blocks"]
    picked = [b for b in all_blocks if not doc_id or b["doc_id"] == doc_id]
    return {
        "total": len(all_blocks),
        "doc_ids": sorted({b["doc_id"] for b in all_blocks}),
        "blocks": [
            {
                "block_id": b["block_id"],
                "doc_id": b["doc_id"],
                "section": b["section"],
                "text": b["text"][:200],
            }
            for b in picked[:limit]
        ],
    }


@app.get("/api/docs")
def docs():
    """语料文档清单（供分段面板选择要处理的文档）。"""
    return {
        "docs": [
            {"doc_id": d[0], "doc_path": d[1], "chars": len(d[2])}
            for d in corpus.load_corpus()
        ]
    }


@app.post("/api/split")
def split(payload: dict):
    """参数化实时切块预览：不重建索引，只按给定参数对原文现场切分并返回各块。

    与 Dify 知识库的「分段设置 → 预览」同一交互：改块长/重叠立刻重切、逐块可见。
    """
    doc_id = (payload.get("doc_id") or "").strip()
    size = max(40, min(int(payload.get("chunk_size", 500)), 4000))
    overlap = max(0, min(int(payload.get("overlap", 50)), size - 1))

    docs = corpus.load_corpus()
    picked = [d for d in docs if not doc_id or d[0] == doc_id]
    if not picked:
        return {"error": f"unknown doc_id: {doc_id}"}

    blocks = []
    for did, dpath, text in picked:
        for i, (section, chunk) in enumerate(corpus.split_text(text, size, overlap)):
            blocks.append(
                {
                    "block_id": f"{did}-{i:04d}",
                    "doc_id": did,
                    "doc_path": dpath,
                    "section": section,
                    "chars": len(chunk),
                    "text": chunk,
                }
            )
    return {
        "chunk_size": size,
        "overlap": overlap,
        "doc_count": len(picked),
        "count": len(blocks),
        "blocks": blocks,
    }


@app.post("/api/search")
def search(payload: dict):
    q = (payload.get("q") or "").strip()
    if not q:
        return {"error": "empty query"}
    mode = payload.get("mode", "rrf")
    if mode not in ("vector", "bm25", "rrf", "rrf_rerank", "weighted"):
        return {"error": f"unknown mode: {mode}"}
    top_k = max(1, min(int(payload.get("top_k", 5)), 50))

    r = get_retriever()
    global _reranker
    if mode == "rrf_rerank":
        if _reranker is None:
            _reranker = config.build_reranker()
        r.reranker = _reranker
    elif r.reranker is not None:
        r.reranker = None  # 单路/融合模式不挂重排，避免无效加载

    kw = dict(
        vector_weight=float(payload.get("vector_weight", 0.5)),
        keyword_weight=float(payload.get("keyword_weight", 0.5)),
    )
    thr = payload.get("score_threshold")
    if thr is not None:
        kw["score_threshold"] = float(thr)

    t0 = time.perf_counter()
    hits = r.search(q, mode=mode, top_k=top_k, **kw)
    lat_ms = round((time.perf_counter() - t0) * 1000, 1)

    bmap = load_blocks_map()
    out = []
    for h in hits:
        b = bmap.get(h["block_id"], {})
        out.append(
            {
                "block_id": h["block_id"],
                "rank": h["rank"],
                "score": h["score"],
                "source": h["source"],
                "doc_id": b.get("doc_id", ""),
                "section": b.get("section", ""),
                "text": b.get("text", "")[:420],
            }
        )
    return {"q": q, "mode": mode, "top_k": top_k, "lat_ms": lat_ms, "results": out}


@app.post("/api/regression")
def regression(payload: dict):
    """参考问题回归：对标注集全部 query 跑指定模式，逐题报 R@k/通过与否，并给汇总。

    通过判据与 Dify 一致：该题的全部 gold 分段都进前 k（R@k = 1）。
    改完分块/检索设置后一键重跑，对比 pass_rate 即质量是否回退。
    """
    mode = payload.get("mode", "rrf")
    if mode not in ("vector", "bm25", "rrf", "rrf_rerank", "weighted"):
        raise HTTPException(400, f"bad mode: {mode}")
    top_k = max(1, min(int(payload.get("top_k", 10)), 20))
    queries = json.loads(config.QUERIES_PATH.read_text(encoding="utf-8"))["queries"]

    r = get_retriever()
    global _reranker
    if mode == "rrf_rerank":
        if _reranker is None:
            _reranker = config.build_reranker()
        r.reranker = _reranker
    elif r.reranker is not None:
        r.reranker = None

    rows = []
    lats = []
    mrrs, ndcgs = [], []
    for q in queries:
        t0 = time.perf_counter()
        hits = r.search(q["text"], mode=mode, top_k=top_k)
        lats.append(round((time.perf_counter() - t0) * 1000, 1))
        gold = set(q["gold"])
        hit_gold = gold & {h["block_id"] for h in hits[:top_k]}
        recall = len(hit_gold) / len(gold) if gold else None
        mrrs.append(metrics.mrr_at_k(q["gold"], hits, top_k))
        ndcgs.append(metrics.ndcg_at_k(q["gold"], hits, top_k))
        rows.append({
            "id": q["id"],
            "type": q.get("type", "unknown"),
            "text": q["text"],
            "gold_count": len(gold),
            "hit_count": len(hit_gold),
            "recall_at_10": round(recall, 4) if recall is not None else None,
            "passed": len(hit_gold) == len(gold),
            "lat_ms": lats[-1],
        })

    n = len(rows)
    passed = sum(1 for x in rows if x["passed"])
    return {
        "mode": mode,
        "top_k": top_k,
        "n": n,
        "passed": passed,
        "pass_rate": round(passed / n, 4) if n else 0.0,
        "mrr": round(sum(mrrs) / len(mrrs), 4) if mrrs else None,
        "ndcg_at_10": round(sum(ndcgs) / len(ndcgs), 4) if ndcgs else None,
        "lat_p50_ms": sorted(lats)[len(lats) // 2] if lats else None,
        "queries": rows,
    }


@app.get("/api/runs")
def runs():
    """汇总 runs/ 下最近一次 bench 的 summary（供前端展示基线数字）。"""
    runs_dir = config.RUNS_DIR
    out = []
    if runs_dir.exists():
        for d in sorted(runs_dir.iterdir(), reverse=True):
            s = d / "summary.json"
            if s.exists():
                out.append({"dir": d.name, "summary": json.loads(s.read_text(encoding="utf-8"))})
    return {"runs": out[:5]}


@app.get("/")
def index_page():
    return FileResponse(config.STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")
