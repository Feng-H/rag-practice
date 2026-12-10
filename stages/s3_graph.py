#!/usr/bin/env python3
"""第 3 阶段：GraphRAG —— 实体图 + 社区摘要 + 局部/全局两种检索。

运行：python stages/s3_graph.py

对照实验（本脚本会打印）：
  同一个多跳问题，纯向量检索漏了哪一半？图检索补上了什么？
  同一个全局问题，向量 top-k 为什么答不了？
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.pipeline import KnowledgeBase

MULTI_HOP = "Self-RAG 的反思令牌思想，和哪篇工作的主动检索思路一脉相承？"
GLOBAL_Q = "这批资料整体上可以分成哪几个技术方向？"


def show(title: str) -> None:
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def main() -> None:
    kb = KnowledgeBase.build(with_graph=True, graph_extractor="auto")
    assert kb.graph is not None
    g = kb.graph

    show("1) 图谱概况")
    print(g.stats())
    print("\n核心实体（度 = 出现在多少个 chunk 里）：")
    for e in g.top_entities(12):
        print(f"  {e.name:<16} {e.type:<4} 度={e.degree:<3} 例：{g.entities[e.name].chunk_ids[:2]}")

    show("2) 社区（label propagation 的结果，相当于 GraphRAG 的社区摘要）")
    for c in g.communities[:6]:
        print(f"  [{c.id}] {c.size} 实体 / {len(c.chunk_ids)} 块")
        print(f"      实体：{'、'.join(c.entities[:8])}")
        print(f"      摘要：{c.summary[:100]}…")

    show("3) Mermaid 图（粘贴到支持 mermaid 的编辑器里可以看）")
    print(g.to_mermaid(18))

    show(f"4) 多跳问题：{MULTI_HOP}")
    dense = kb.hybrid.search(MULTI_HOP, 3)
    print("  纯检索 top-3：")
    for s in dense:
        print(f"    {s.chunk.doc_id:<18} {s.score:.3f}  {s.chunk.text[:50]}…")
    print("\n  图上匹配到的实体：", [n for n, _ in g.match_entities(MULTI_HOP)][:8])
    local = g.local_search(MULTI_HOP, 3)
    print("  图邻域 top-3：")
    for s in local:
        print(f"    {s.chunk.doc_id:<18} {s.score:.3f}  {s.chunk.text[:50]}…")
    print("\n  → 注意 04-self-rag 与 11-flare 是否同时出现在上下文里（多跳需要两个文档）")

    show(f"5) 全局问题：{GLOBAL_Q}")
    print("  纯向量 top-3（都是局部片段，答不出「整体」）：")
    for s in kb.hybrid.search(GLOBAL_Q, 3):
        print(f"    {s.chunk.doc_id:<18} {s.score:.3f}  {s.chunk.text[:50]}…")
    print("\n  社区摘要 top-3（先「map」再汇总，这才是全局问题的解法）：")
    for s in g.global_search(GLOBAL_Q, 3):
        print(f"    {s.chunk.title:<22} {s.score:.3f}")
        print(f"      {s.chunk.text[:110]}…")

    show("6) 端到端对比")
    for stage in ("naive", "advanced", "graph"):
        ans = kb.ask(GLOBAL_Q, stage=stage)
        print(f"\n  [{stage}] {ans.text[:220]}")
        print(f"      引用文档：{sorted({c.doc_id for c in ans.contexts})}")

    print("\n思考题：")
    print("  · 社区数量和 chunk 数量的比例，说明了什么？切太细/太粗会怎样？")
    print("  · 如果语料每天新增 100 篇，图要怎么增量更新？全量重建代价多大？")
    print("  · 无 LLM 时用共现建图，和 LLM 抽关系的图，哪个更适合问答？为什么？")


if __name__ == "__main__":
    main()
