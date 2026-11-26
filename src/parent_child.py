"""parent_child.py —— 父子分段：小块建索引检索，命中后回填父块全文。

动机（对齐 Dify「父子分段」选项）：
  检索用小块（粒度细、语义聚焦、召回准），生成用大块（上下文完整、不断章）。
  本实现复用现有 child 索引，不重建：把同文档内相邻 child 贪心聚成父块，
  检索命中 child 后按映射回填所属父块，父块之间按最高子分排序去重。
"""


def group_parents(blocks, parent_size=1500):
    """把有序 blocks 聚成父块。

    返回 (parents, child_to_parent)：
      parents = [{"block_id": "parent-NNNN", "doc_id", "doc_path", "section",
                  "text": child 原文拼接, "child_ids": [...]}]
      child_to_parent = {child block_id: parent block_id}
    """
    parents = []
    child_to_parent = {}
    cur = None
    last_doc = None
    for b in blocks:
        text = b["text"]
        if (
            cur is None
            or b["doc_id"] != last_doc
            or len(cur["text"]) + 2 + len(text) > parent_size
        ):
            cur = {
                "block_id": f"parent-{len(parents):04d}",
                "doc_id": b["doc_id"],
                "doc_path": b.get("doc_path", ""),
                "section": b.get("section", ""),
                "text": text,
                "child_ids": [b["block_id"]],
            }
            parents.append(cur)
            last_doc = b["doc_id"]
        else:
            cur["text"] += "\n\n" + text
            cur["child_ids"].append(b["block_id"])
        child_to_parent[b["block_id"]] = cur["block_id"]
    return parents, child_to_parent


class ParentChildRetriever:
    """在既有混合检索之上包一层父块回填，不改索引、不改主链路。"""

    def __init__(self, base_retriever, blocks, parent_size=1500):
        self.base = base_retriever
        self.parents, self.child_to_parent = group_parents(blocks, parent_size)
        self.parent_map = {p["block_id"]: p for p in self.parents}

    def search(self, q, mode="rrf", top_k=10, **kw):
        """先按常规检索 child，再把命中映射回父块去重。

        返回 list[dict]：parent block_id / score / rank / source，
        附带 child_hits（该父块下原始 child 命中及分数）。
        """
        child_hits = self.base.search(q, mode=mode, top_k=max(top_k * 3, 20), **kw)
        best = {}
        for h in child_hits:
            pid = self.child_to_parent.get(h["block_id"])
            if pid is None:
                continue
            if pid not in best or h["score"] > best[pid]["score"]:
                best[pid] = h
        ranked = sorted(best.values(), key=lambda h: -h["score"])[:top_k]
        out = []
        for i, h in enumerate(ranked, 1):
            pid = self.child_to_parent[h["block_id"]]
            out.append(
                {
                    "block_id": pid,
                    "score": round(h["score"], 4),
                    "rank": i,
                    "source": h.get("source", mode),
                    "parent_text_len": len(self.parent_map[pid]["text"]),
                    "child_hit": h["block_id"],
                }
            )
        return out

    def gold_parents(self, gold_child_ids):
        """把 child 粒度的 gold 换算成 parent 集合，供 PC 口径评测。"""
        return {self.child_to_parent[g] for g in gold_child_ids if g in self.child_to_parent}
