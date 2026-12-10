#!/usr/bin/env python3
"""第 1 阶段：Naive RAG —— 一条最朴素的流水线。

    分块 → 向量化 → top-k 检索 → 拼 prompt → 生成

运行：python stages/s1_naive.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import SETTINGS
from rag.generate import build_context_block
from rag.pipeline import KnowledgeBase

QUESTION = "GraphRAG 用什么算法做社区发现？"


def main() -> None:
    kb = KnowledgeBase.build(with_graph=False)
    print("=" * 70)
    print("索引概况")
    print("=" * 70)
    print(kb.summary())

    print("\n" + "=" * 70)
    print("1) 分块结果（3 个样例，注意父子结构 parent_id）")
    print("=" * 70)
    for c in kb.chunks[3:6]:
        print(f"- id={c.id}  parent={c.parent_id}  {len(c.text)} 字")
        print(f"  {c.text[:80]}…")

    print("\n" + "=" * 70)
    print("2) 向量相似度：哈希向量只有「字面」相似度")
    print("=" * 70)
    pairs = [
        ("检索增强生成", "RAG"),
        ("检索增强生成", "检索增强生成"),
        ("分块大小", "chunk 长度"),
        ("Leiden 算法", "社区发现"),
    ]
    for a, b in pairs:
        va, vb = kb.embedder.encode_one(a), kb.embedder.encode_one(b)
        print(f"  cos({a!r}, {b!r}) = {float(va @ vb):+.3f}")
    print("  ↑ 换成 RAG_EMBED_BACKEND=fastembed 后，前两行的差距会明显缩小")

    print("\n" + "=" * 70)
    print(f"3) 检索 top-5：{QUESTION}")
    print("=" * 70)
    hits = kb.store.search(kb.embedder.encode_one(QUESTION), SETTINGS.top_k)
    for i, sc in enumerate(hits, 1):
        print(f"  [{i}] {sc.score:.3f}  {sc.chunk.title}  ({sc.chunk.id})")
        print(f"      {sc.chunk.text[:70]}…")

    print("\n" + "=" * 70)
    print("4) 拼给 LLM 的 prompt（这就是 RAG 的「G」）")
    print("=" * 70)
    print(build_context_block([s.chunk for s in hits], max_chars=600))

    print("\n" + "=" * 70)
    print("5) 生成结果")
    print("=" * 70)
    ans = kb.ask_naive(QUESTION)
    print(f"模式：{ans.mode}")
    print(ans.text)
    print("\n思考题：")
    print("  · 把 top_k 改成 1 和 10，答案分别怎么变？为什么？")
    print("  · 如果答案错了，是检索错了还是生成错了？怎么单独验证？")


if __name__ == "__main__":
    main()
