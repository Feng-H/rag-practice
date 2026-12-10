#!/usr/bin/env python3
"""命令行入口。

    python cli.py info
    python cli.py ask "GraphRAG 用什么算法做社区发现？" --stage graph --trace
    python cli.py eval
    python cli.py ablate
    python cli.py graph --format mermaid
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag.config import SETTINGS
from rag.evaluate import evaluate_stage, format_rows, format_table, format_type_table, load_qa
from rag.generate import build_context_block
from rag.pipeline import STAGES, KnowledgeBase

QA_PATH = SETTINGS.data_dir / "eval" / "qa.jsonl"


def _kb(with_graph: bool = True) -> KnowledgeBase:
    return KnowledgeBase.build(SETTINGS, with_graph=with_graph)


def cmd_info(args) -> None:
    kb = _kb()
    print(kb.summary())
    print(f"\n语料：{SETTINGS.data_dir / 'corpus'}")
    for doc_id, title, text in kb.docs:
        print(f"  - {doc_id:<22} {title}  ({len(text)} 字)")


def cmd_ask(args) -> None:
    kb = _kb()
    ans = kb.ask(args.question, stage=args.stage)
    print(f"\n问题：{args.question}")
    print(f"阶段：{args.stage}  生成模式：{ans.mode}\n")
    print("答案：")
    print(ans.text)
    if args.trace:
        print("\n轨迹：")
        for line in ans.trace:
            print("  " + line.replace("\n", "\n  "))
    if args.show_context:
        print("\n引用上下文：")
        print(build_context_block(ans.contexts, max_chars=2500))


def cmd_eval(args) -> None:
    kb = _kb()
    items = load_qa(QA_PATH)
    stages = args.stages.split(",") if args.stages else list(STAGES)
    results = {}
    for stage in stages:
        stage = stage.strip()
        result = evaluate_stage(lambda q, s=stage: kb.ask(q, stage=s), items, args.k)
        results[stage] = result["summary"]
        if args.rows:
            print(f"\n===== {stage} 逐题明细 =====")
            print(format_rows(result))
    print(f"\n评测集：{QA_PATH}（{len(items)} 题，k={args.k}）")
    print(format_table(results))
    print("\n按题型（hit@k / kw）：")
    print(format_type_table(results))
    print("\n指标说明：hit@k=任一 gold 文档进入 top-k；mrr=首个命中的倒数名次；"
          "ndcg@k=排序质量；kw=答案关键词覆盖；cite=引用命中 gold 的比例；abstain=不可答题正确拒答率")


def cmd_ablate(args) -> None:
    """消融实验：一次只改一个变量，看指标怎么动。"""
    items = load_qa(QA_PATH)
    kb = _kb()
    configs: dict[str, callable] = {
        "dense-only(naive)": lambda q: kb.ask_naive(q),
        "hybrid": lambda q: kb.ask_advanced(q, use_multiquery=False, use_rerank=False, use_parent=False),
        "+multiquery": lambda q: kb.ask_advanced(q, use_multiquery=True, use_rerank=False, use_parent=False),
        "+rerank": lambda q: kb.ask_advanced(q, use_multiquery=False, use_rerank=True, use_parent=False),
        "+parent(small2big)": lambda q: kb.ask_advanced(q, use_multiquery=False, use_rerank=False, use_parent=True),
        "advanced(all)": lambda q: kb.ask_advanced(q),
        "graph": lambda q: kb.ask_graph(q),
        "agentic": lambda q: kb.ask_agentic(q),
    }
    results = {}
    for name, fn in configs.items():
        results[name] = evaluate_stage(fn, items, args.k)["summary"]
    print(f"消融实验（{len(items)} 题，k={args.k}）")
    print(format_table(results))


def cmd_graph(args) -> None:
    kb = _kb()
    if not kb.graph:
        sys.exit("图未构建")
    if args.format == "mermaid":
        print(kb.graph.to_mermaid(args.max_nodes))
    elif args.format == "json":
        out = SETTINGS.index_dir / "graph.json"
        kb.graph.save(out)
        print(f"已写入 {out}")
    else:
        print("图谱统计：" + str(kb.graph.stats()))
        print("\n核心实体：")
        for e in kb.graph.top_entities(15):
            print(f"  {e.name:<18} {e.type:<4} 度={e.degree}")
        print("\n社区：")
        for c in kb.graph.communities[:8]:
            print(f"  [{c.id}] {c.size:>2} 实体 / {len(c.chunk_ids):>2} 块 | {c.summary[:80]}")


def cmd_demo(args) -> None:
    kb = _kb()
    print(kb.summary())
    print("输入问题开始对话，空行退出。可用 --stage 切换阶段。\n")
    while True:
        try:
            q = input(f"[{args.stage}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        ans = kb.ask(q, stage=args.stage)
        print(f"\n{ans.text}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 学习仓库 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("info", help="查看语料与索引概况")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("ask", help="单次提问")
    p.add_argument("question")
    p.add_argument("--stage", default="advanced", choices=STAGES)
    p.add_argument("--trace", action="store_true", help="打印 agent 轨迹/检索统计")
    p.add_argument("--show-context", action="store_true", help="打印引用上下文")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval", help="跑评测集，对比各阶段")
    p.add_argument("--stages", default="", help="逗号分隔，如 naive,advanced,graph,agentic")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--rows", action="store_true", help="打印逐题明细")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("ablate", help="组件消融实验")
    p.add_argument("--k", type=int, default=5)
    p.set_defaults(func=cmd_ablate)

    p = sub.add_parser("graph", help="查看/导出图谱")
    p.add_argument("--format", default="stats", choices=["stats", "mermaid", "json"])
    p.add_argument("--max-nodes", type=int, default=40)
    p.set_defaults(func=cmd_graph)

    p = sub.add_parser("demo", help="交互式问答")
    p.add_argument("--stage", default="advanced", choices=STAGES)
    p.set_defaults(func=cmd_demo)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
