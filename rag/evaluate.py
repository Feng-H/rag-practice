"""评测：RAG 的"体感"不可靠，必须量化。

两层指标：
1. 检索层  —— recall@k / MRR / nDCG@k（检索没召回，生成再好也没用）
2. 生成层  —— 关键词覆盖、引用命中率、拒答正确率（RAGAS 的轻量替代）

设计要点：同一套问题、同一份语料、同一个 LLM，只换检索策略，
才能把差异归因到「阶段」而不是「随机性」。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from .chunk import Chunk
from .generate import Answer, NO_ANSWER


@dataclass
class QAItem:
    id: str
    question: str
    gold_docs: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    type: str = "single"  # single | multi | global | unanswerable
    note: str = ""

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"


def load_qa(path: Path) -> list[QAItem]:
    items: list[QAItem] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        d = json.loads(line)
        items.append(
            QAItem(
                id=d["id"],
                question=d["question"],
                gold_docs=d.get("gold_docs", []),
                keywords=d.get("keywords", []),
                type=d.get("type", "single"),
                note=d.get("note", ""),
            )
        )
    return items


# ---------------------------------------------------------------- 检索指标


def _ranked_doc_ids(contexts: list[Chunk], k: int) -> list[str]:
    ids: list[str] = []
    for c in contexts[:k]:
        if c.doc_id not in ids:
            ids.append(c.doc_id)
    return ids


def retrieval_metrics(contexts: list[Chunk], gold_docs: list[str], k: int = 5) -> dict:
    if not gold_docs:
        return {"hit": None, "mrr": None, "ndcg": None}
    ranked = _ranked_doc_ids(contexts, k)
    gold = set(gold_docs)
    hit = 1.0 if gold & set(ranked) else 0.0
    mrr = 0.0
    for rank, doc in enumerate(ranked, start=1):
        if doc in gold:
            mrr = 1.0 / rank
            break
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked, start=1) if d in gold)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return {"hit": hit, "mrr": mrr, "ndcg": dcg / idcg if idcg else 0.0}


# ---------------------------------------------------------------- 生成指标


def answer_metrics(answer: Answer, item: QAItem) -> dict:
    text = answer.text or ""
    if item.type == "unanswerable":
        refused = NO_ANSWER in text or "未提及" in text or "没有" in text[:40]
        return {"kw": None, "cite": None, "abstain": 1.0 if refused else 0.0}
    kw = 0.0
    if item.keywords:
        kw = sum(1 for k in item.keywords if k.lower() in text.lower()) / len(item.keywords)
    cite = None
    cited = answer.citations()
    if cited and item.gold_docs:
        gold = set(item.gold_docs)
        ok = 0
        for num in cited:
            idx = int(num) - 1
            if 0 <= idx < len(answer.contexts) and answer.contexts[idx].doc_id in gold:
                ok += 1
        cite = ok / len(cited)
    return {"kw": kw, "cite": cite, "abstain": None}


def evaluate_stage(ask, items: list[QAItem], k: int = 5) -> dict:
    rows = []
    for item in items:
        try:
            ans = ask(item.question)
        except Exception as e:  # 单条失败不应毁掉整轮评测
            ans = Answer(f"<error: {e}>", [], mode="error")
        rows.append((item, ans, retrieval_metrics(ans.contexts, item.gold_docs, k), answer_metrics(ans, item)))
    return {"rows": rows, "summary": _summarize(rows)}


def _avg(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _summarize(rows) -> dict:
    by_type: dict[str, list] = {}
    for item, ans, ret, gen in rows:
        by_type.setdefault(item.type, []).append((ret, gen))
    summary = {
        "hit@k": _avg([r["hit"] for _, _, r, _ in rows]),
        "mrr": _avg([r["mrr"] for _, _, r, _ in rows]),
        "ndcg@k": _avg([r["ndcg"] for _, _, r, _ in rows]),
        "kw": _avg([g["kw"] for _, _, _, g in rows]),
        "cite": _avg([g["cite"] for _, _, _, g in rows]),
        "abstain": _avg([g["abstain"] for _, _, _, g in rows]),
        "n": len(rows),
        "by_type": {
            t: {
                "n": len(v),
                "hit@k": _avg([r["hit"] for r, _ in v]),
                "kw": _avg([g["kw"] for _, g in v]),
            }
            for t, v in by_type.items()
        },
    }
    return summary


def format_table(results: dict[str, dict]) -> str:
    """把 {stage: summary} 渲染成对齐的对比表。"""
    cols = ["hit@k", "mrr", "ndcg@k", "kw", "cite", "abstain"]
    width = max(12, max(len(s) for s in results) + 2)
    head = f"{'阶段':<{width}}" + "".join(f"{c:>9}" for c in cols)
    lines = [head, "-" * len(head)]
    for stage, summary in results.items():
        cells = []
        for c in cols:
            v = summary.get(c)
            cells.append(f"{v:>9.3f}" if isinstance(v, float) else f"{'-':>9}")
        lines.append(f"{stage:<{width}}" + "".join(cells))
    return "\n".join(lines)


def format_type_table(results: dict[str, dict]) -> str:
    """按题型拆开看：RAG 的短板往往只出现在某一类问题上。"""
    types = ["single", "multi", "global", "unanswerable"]
    head = f"{'阶段':<16}" + "".join(f"{t:>16}" for t in types)
    lines = [head, "-" * len(head)]
    for stage, summary in results.items():
        cells = []
        for t in types:
            d = summary.get("by_type", {}).get(t)
            if not d:
                cells.append(f"{'-':>16}")
                continue
            hit = "-" if d["hit@k"] is None else f"{d['hit@k']:.2f}"
            kw = "-" if d["kw"] is None else f"{d['kw']:.2f}"
            cells.append(f"{hit}/{kw} (n={d['n']})".rjust(16))
        lines.append(f"{stage:<16}" + "".join(cells))
    return "\n".join(lines)


def format_rows(result: dict, max_width: int = 46) -> str:
    """逐题明细，用于定位"哪一类问题掉分"。"""
    lines = []
    for item, ans, ret, gen in result["rows"]:
        hit = "-" if ret["hit"] is None else f"{ret['hit']:.0f}"
        mrr = "-" if ret["mrr"] is None else f"{ret['mrr']:.2f}"
        kw = "-" if gen["kw"] is None else f"{gen['kw']:.2f}"
        text = (ans.text or "").replace("\n", " ")
        lines.append(
            f"[{item.type:<11}] hit={hit} mrr={mrr} kw={kw} | {item.question[:34]}\n"
            f"    → {text[:max_width]}…"
        )
    return "\n".join(lines)
