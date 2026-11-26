"""verify_parent_child.py —— 父子分段对照实验（child 粒度 vs 父块回填）。

同一索引、同一测试集，只改「命中后返回什么」：
  普通组：直接返回 child 块；
  PC 组 ：child 命中映射回父块（同文档相邻 child 贪心聚合，上限 1500 字），
          gold 同步换算到父块口径后算指标。
指标：Recall@3/5/10、MRR@10、nDCG@10，并按精确词 / 语义改写分组打印。
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src import config, corpus, metrics  # noqa: E402
from src.index import BM25Index, VectorIndex  # noqa: E402
from src.parent_child import ParentChildRetriever  # noqa: E402
from src.retriever import HybridRetriever  # noqa: E402


def evaluate(name, per_query):
    recalls = {k: [] for k in (3, 5, 10)}
    mrrs, ndcgs = [], []
    for q in per_query:
        hits = q["_hits"]
        gold = set(q["_gold"])
        if not gold:
            continue
        for k in recalls:
            top = [h["block_id"] for h in hits[:k]]
            recalls[k].append(len(gold & set(top)) / len(gold))
        mrrs.append(metrics.mrr_at_k(list(gold), hits, 10))
        ndcgs.append(metrics.ndcg_at_k(list(gold), hits, 10))
    n = len(mrrs)
    print(
        f"{name:<10} n={n}  R@3={sum(recalls[3]) / n:.3f}  R@5={sum(recalls[5]) / n:.3f}"
        f"  R@10={sum(recalls[10]) / n:.3f}  MRR={sum(mrrs) / n:.3f}  nDCG={sum(ndcgs) / n:.3f}"
    )
    # 分类型
    for t in ("exact", "semantic"):
        sub = [q for q in per_query if q["type"] == t]
        if not sub:
            continue
        r10 = [len(set(q["_gold"]) & {h["block_id"] for h in q["_hits"][:10]}) / len(set(q["_gold"]))
               for q in sub if q["_gold"]]
        print(f"  {name:<10} [{t}] n={len(r10)}  R@10={sum(r10) / len(r10):.3f}")


def main():
    blocks = corpus.load_blocks()["blocks"]
    vi = VectorIndex()
    bi = BM25Index.load()
    base = HybridRetriever(vi, bi)
    pc = ParentChildRetriever(base, blocks, parent_size=1500)

    qs = json.loads((config.DATA_DIR / "queries_50.json").read_text(encoding="utf-8"))["queries"]
    print(f"blocks={len(blocks)} parents={len(pc.parents)} queries={len(qs)}")

    plain, pc_rows = [], []
    for q in qs:
        row = dict(q)
        row["_hits"] = base.search(q["text"], mode="rrf", top_k=10)
        row["_gold"] = q["gold"]
        plain.append(row)

        prow = dict(q)
        prow["_hits"] = pc.search(q["text"], mode="rrf", top_k=10)
        prow["_gold"] = sorted(pc.gold_parents(q["gold"]))
        pc_rows.append(prow)

    evaluate("child-rrf", plain)
    evaluate("pc-rrf", pc_rows)

    # 样例：一题看父块回填效果（文本长度、覆盖的 child）
    sample = qs[0]
    hits = pc.search(sample["text"], mode="rrf", top_k=3)
    print("\nsample:", sample["text"], "| child gold:", sample["gold"])
    for h in hits:
        p = pc.parent_map[h["block_id"]]
        print(
            f"  #{h['rank']} {h['block_id']} score={h['score']:.4f} "
            f"len={h['parent_text_len']}字 via={h['child_hit']} children={len(p['child_ids'])}"
        )


if __name__ == "__main__":
    main()
