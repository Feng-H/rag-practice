#!/usr/bin/env python3
"""第 2 阶段：Advanced RAG —— 把每个环节都换成更强的组件。

    查询改写 → 混合检索(稠密+稀疏) → RRF 融合 → 重排 → small-to-big

运行：python stages/s2_advanced.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.pipeline import KnowledgeBase
from rag.retrieve import LexicalReranker, MultiQueryExpander
from rag.store import rrf_fuse

# 刻意选了含专有名词（Leiden）和抽象表述（怎么切）的两类问题
QUERIES = [
    "Leiden 算法在 GraphRAG 里做什么？",
    "资料太长切不动的时候该怎么处理？",
]


def main() -> None:
    kb = KnowledgeBase.build(with_graph=False)
    print(kb.summary())

    for q in QUERIES:
        print("\n" + "=" * 74)
        print(f"问题：{q}")
        print("=" * 74)

        dense = kb.store.search(kb.embedder.encode_one(q), 5)
        sparse = kb.bm25.search(q, 5)
        print("\n[稠密] " + " | ".join(f"{s.chunk.doc_id}({s.score:.2f})" for s in dense))
        print("[稀疏] " + " | ".join(f"{s.chunk.doc_id}({s.score:.2f})" for s in sparse))

        hybrid = rrf_fuse([dense, sparse], 60, 10)
        print("[融合] " + " | ".join(f"{s.chunk.doc_id}({s.score:.3f})" for s in hybrid[:5]))

        reranked = LexicalReranker().rerank(q, hybrid, 5)
        print("[重排] " + " | ".join(f"{s.chunk.doc_id}({s.score:.3f})" for s in reranked))

        expanded = MultiQueryExpander(kb.llm, kb.hybrid).expand(q)
        print(f"\n[改写] {len(expanded)} 条查询：")
        for e in expanded:
            print(f"   · {e[:60]}")

        ans = kb.ask_advanced(q)
        print(f"\n[small-to-big] 送入生成器的上下文：")
        for c in ans.contexts:
            print(f"   · {c.id}  {len(c.text)} 字  《{c.title}》")
        print(f"\n[答案/{ans.mode}] {ans.text[:300]}")
        for line in ans.trace:
            print(f"   · {line}")

    print("\n" + "=" * 74)
    print("思考题：")
    print("  · 稀疏检索在哪类问题上赢？稠密在哪类问题上赢？")
    print("  · RRF 为什么不用归一化分数再相加？（提示：BM25 分数无上界）")
    print("  · 重排器只有 top-20 候选可用，召回阶段漏掉的还能救回来吗？")


if __name__ == "__main__":
    main()
