#!/usr/bin/env python3
"""第 4 阶段：Agentic RAG —— 检索变成工具，控制流交给 agent。

运行：python stages/s4_agentic.py

观察重点：
  1. 不同问题类型走不同工具（路由）
  2. 覆盖度不足时自动补检索（自检 / Self-RAG 的 ISREL 简化版）
  3. 不可答问题被拒答，而不是硬编一个答案
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.pipeline import KnowledgeBase

QUESTIONS = [
    ("事实型", "GraphRAG 用哪个算法做社区发现？"),
    ("多跳型", "Self-RAG 的反思令牌思想，和哪篇工作的主动检索思路一脉相承？"),
    ("全局型", "从 2020 到 2024 年，RAG 的演进主线是什么？"),
    ("不可答", "阿里巴巴的 Qwen 模型在这批资料里的召回率是多少？"),
]


def main() -> None:
    kb = KnowledgeBase.build(with_graph=True)
    print(kb.summary())
    print(f"Agent 类型：{'ReAct（LLM 驱动）' if kb.llm.available else 'Scripted（规则驱动，无 LLM）'}")

    for kind, q in QUESTIONS:
        print("\n" + "=" * 74)
        print(f"[{kind}] {q}")
        print("=" * 74)
        ans = kb.ask_agentic(q)
        print(f"\n答案（{ans.mode}）：{ans.text[:260]}")
        print("\n控制流轨迹：")
        for line in ans.trace:
            print("  " + line.replace("\n", "\n  "))

    print("\n" + "=" * 74)
    print("思考题：")
    print("  · 如果把 max_rounds 调大，覆盖度会一直涨吗？什么时候该停？")
    print("  · 工具调用次数与延迟/成本是线性关系，怎么给 agent 设预算？")
    print("  · 配了 LLM 之后，把 ask_agentic(kind='react') 打开，对比规则路由的差异。")


if __name__ == "__main__":
    main()
