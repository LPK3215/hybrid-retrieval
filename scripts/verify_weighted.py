"""verify_weighted.py —— weighted 臂端到端冒烟。

单题对照 rrf vs weighted 的 top5 召回，人工核对 gold 是否命中；
另打印 weighted 分数构成（向量分 / 关键词分），确认融合口径生效。
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src import config, corpus  # noqa: E402
from src.index import BM25Index, VectorIndex  # noqa: E402
from src.retriever import HybridRetriever  # noqa: E402


def main():
    blocks = corpus.load_blocks()["blocks"]
    print("blocks:", len(blocks))
    vi = VectorIndex()
    bi = BM25Index.load()
    r = HybridRetriever(vi, bi)

    qs = json.loads(config.QUERIES_PATH.read_text(encoding="utf-8"))["queries"]
    q = qs[0]
    print("Q:", q["text"], "| gold:", q["gold"])

    for mode in ("rrf", "weighted"):
        hits = r.search(q["text"], mode=mode, top_k=5)
        mark = ["*" if h["block_id"] in q["gold"] else " " for h in hits]
        print(f"[{mode}]")
        for tag, h in zip(mark, hits):
            print(f"  {tag} {h['block_id']}  {h['score']:.4f}  ({h['source']})")

    # 分数构成：同一候选在 weighted 内部的两路分量
    from src.dify_fusion import extract_keywords, tfidf_cosines  # noqa: E402

    cand_k = 20
    v_hits = dict(r._vector(q["text"], cand_k, None))
    b_hits = dict(r._bm25(q["text"], cand_k, 0.0))
    bids = list(dict.fromkeys([*v_hits, *b_hits]))
    texts = [r.bi.texts[r.bi.block_ids.index(b)] for b in bids]
    tokens = [r.bi.tokens[r.bi.block_ids.index(b)] for b in bids]
    kw = tfidf_cosines(extract_keywords(q["text"]), tokens)
    print("[components] block  vector  keyword  fused(0.5/0.5)")
    for b, t, k in sorted(zip(bids, [v_hits.get(x, 0.0) for x in bids], kw),
                          key=lambda x: -(0.5 * x[1] + 0.5 * x[2]))[:8]:
        print(f"  {b}  {t:.4f}  {k:.4f}  {0.5 * t + 0.5 * k:.4f}")


if __name__ == "__main__":
    main()
