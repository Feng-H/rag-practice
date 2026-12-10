"""Agentic RAG：把「检索」变成 agent 的一个工具，由它自己决定何时、检索什么、够不够。

与 Advanced RAG 的本质区别：
- Advanced RAG 是固定流水线：改写 → 检索 → 重排 → 生成（路径写死）
- Agentic RAG 是控制流：模型选择工具、多轮检索、自我评估、必要时放弃检索

本文件实现两种控制器：
- ReActAgent  : 有 LLM 时的 Thought/Action/Observation 循环（Yao et al., 2023）
- ScriptedAgent: 无 LLM 时的规则路由 + 覆盖度自检（对应 Adaptive-RAG / Self-RAG 的思想）
两者共享同一套 Tool，因此可以直接对比「控制流」带来的差异。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from .chunk import Chunk
from .generate import Answer, answer_question, extractive_answer
from .graph import GraphIndex
from .llm import BaseLLM
from .retrieve import HybridRetriever, MultiQueryExpander, ParentExpander
from .store import tokenize


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[[str], tuple[str, list[Chunk]]]  # (observation 文本, 命中的上下文)


class Toolbelt:
    """工具集：每个工具返回「给模型看的文本」+「给生成用的上下文」。"""

    def __init__(
        self,
        retriever: HybridRetriever,
        graph: GraphIndex | None,
        expander: ParentExpander | None = None,
        top_k: int = 5,
    ):
        self.retriever = retriever
        self.graph = graph
        self.expander = expander
        self.top_k = top_k
        self.used: list[tuple[str, str]] = []  # (tool, input) 审计日志

    # -- 工具实现 -----------------------------------------------------
    def search_knowledge(self, query: str) -> tuple[str, list[Chunk]]:
        hits = self.retriever.search(query, self.top_k)
        chunks = self.expander.expand(hits.chunks) if self.expander else [s.chunk for s in hits]
        obs = "\n".join(f"[{i}] 《{c.title}》{c.text[:160]}…" for i, c in enumerate(chunks, 1))
        return obs or "无结果", chunks

    def graph_local(self, query: str) -> tuple[str, list[Chunk]]:
        if not self.graph:
            return "图索引未启用", []
        hits = self.graph.local_search(query, self.top_k)
        obs = "\n".join(f"- {s.chunk.title}: {s.chunk.text[:140]}…" for s in hits) or "图中无匹配实体"
        return obs, [s.chunk for s in hits]

    def graph_global(self, query: str) -> tuple[str, list[Chunk]]:
        if not self.graph:
            return "图索引未启用", []
        hits = self.graph.global_search(query, 5)
        obs = "\n".join(f"- {s.chunk.title}: {s.chunk.text}" for s in hits) or "无社区摘要"
        return obs, [s.chunk for s in hits]

    def list_entities(self, query: str = "") -> tuple[str, list[Chunk]]:
        if not self.graph:
            return "图索引未启用", []
        names = [f"{e.name}({e.type},度{e.degree})" for e in self.graph.top_entities(15)]
        return "核心实体：" + "、".join(names), []

    def registry(self) -> dict[str, Tool]:
        tools = {
            "search_knowledge": Tool("search_knowledge", "混合检索知识库（语义+关键词），回答事实性问题", self.search_knowledge),
            "graph_local": Tool("graph_local", "沿实体关系做邻域检索，回答多跳/关联类问题", self.graph_local),
            "graph_global": Tool("graph_global", "匹配社区摘要，回答全局/主题/趋势类问题", self.graph_global),
            "list_entities": Tool("list_entities", "列出图谱中的核心实体，用于了解知识库覆盖面", self.list_entities),
        }
        return tools


# ---------------------------------------------------------------- 控制器


def merge_contexts(a: list[Chunk], b: list[Chunk]) -> list[Chunk]:
    """按 chunk id 去重合并，保持「先来的排前面」的检索顺序。"""
    seen = {c.id for c in a}
    return a + [c for c in b if c.id not in seen]


@dataclass
class AgentTrace:
    steps: list[dict] = field(default_factory=list)

    def add(self, **kw) -> None:
        self.steps.append(kw)

    def render(self) -> str:
        out = []
        for i, s in enumerate(self.steps, 1):
            head = f"{i:02d}. [{s.get('phase','')}]"
            if s.get("thought"):
                head += f" 思考: {s['thought']}"
            if s.get("action"):
                head += f" 行动: {s['action']}({s.get('input','')})"
            if s.get("observation"):
                head += f"\n    观察: {s['observation']}"
            out.append(head)
        return "\n".join(out)


class ScriptedAgent:
    """无 LLM 的规则控制器：查询分类 → 选工具 → 覆盖度自检 → 补检索。"""

    name = "scripted"

    MULTI_HOP = (
        "谁提出", "的作者", "关系", "关联", "先后", "继承", "影响", "对比", "区别", "为什么",
        "一脉相承", "思想", "借鉴", "承袭", "哪些工作", "演进", "主线",
    )
    GLOBAL = ("整体", "总结", "综述", "主题", "趋势", "主线", "演进", "主要讲", "概括", "全景", "哪些方向")
    SMALL_TALK = ("你好", "谢谢", "你是谁", "hi", "hello")

    def __init__(
        self,
        belt: Toolbelt,
        llm: BaseLLM,
        expander: MultiQueryExpander | None = None,
        known_terms: set[str] | None = None,
    ):
        self.belt, self.llm, self.expander = belt, llm, expander
        self.known_terms = known_terms

    def route(self, question: str) -> str:
        if any(k in question for k in self.SMALL_TALK) and len(question) < 12:
            return "no_retrieval"
        if any(k in question for k in self.GLOBAL):
            return "graph_global"
        if any(k in question for k in self.MULTI_HOP):
            return "graph_local"
        return "search_knowledge"

    def answer(self, question: str, max_rounds: int = 2) -> Answer:
        trace = AgentTrace()
        tool = self.route(question)
        trace.add(phase="route", thought=f"问题类型 → {tool}", action=tool, input=question)

        if tool == "no_retrieval":
            if self.llm.available:
                text = self.llm.complete(question, system="你是友好的助手。")
                return Answer(text, [], mode="llm", trace=[trace.render()])
            return Answer("（闲聊，无需检索）你好，我是这套 RAG 学习仓库的助教。", [], mode="no-retrieval", trace=[trace.render()])

        obs, contexts = self.belt.registry()[tool].fn(question)
        self.belt.used.append((tool, question))
        trace.add(phase="act", observation=obs[:300])

        # 多跳问题：图上走一遍之后再用混合检索补一遍原文，
        # 图给「关联」、向量给「原文细节」，两者互补（真实 agent 也会这么做）
        if tool == "graph_local":
            obs2, more = self.belt.search_knowledge(question)
            contexts = merge_contexts(contexts, more)
            self.belt.used.append(("search_knowledge", question))
            trace.add(phase="act", action="search_knowledge", input=question, observation=obs2[:200])

        # 覆盖度自检：查询里的实词有多少出现在上下文里（Self-RAG 的 ISREL 简化版）
        for r in range(max_rounds):
            coverage = self._coverage(question, contexts)
            trace.add(phase="check", thought=f"第{r+1}轮上下文覆盖度 {coverage:.2f}")
            if coverage >= 0.6:
                break
            sub_queries = self._fallback_queries(question, contexts)
            trace.add(phase="rewrite", thought="覆盖不足，补检索", action="search_knowledge", input=" | ".join(sub_queries))
            for q in sub_queries:
                _, more = self.belt.search_knowledge(q)
                contexts = merge_contexts(contexts, more)
                self.belt.used.append(("search_knowledge", q))

        answer = answer_question(question, contexts, self.llm, known_terms=self.known_terms)
        answer.trace = [trace.render(), *answer.trace]
        return answer

    @staticmethod
    def _coverage(question: str, contexts: list[Chunk]) -> float:
        q = {t for t in tokenize(question) if len(t) >= 2}
        if not q or not contexts:
            return 0.0
        ctx = set()
        for c in contexts:
            ctx |= set(tokenize(c.text))
        return len(q & ctx) / len(q)

    def _fallback_queries(self, question: str, contexts: list[Chunk]) -> list[str]:
        queries: list[str] = []
        if self.expander:
            queries.extend(self.expander.expand(question)[1:2])
        # 用未覆盖的关键词 + 上下文里的高权重实体再检一次
        q_toks = {t for t in tokenize(question) if len(t) >= 2}
        ctx_toks = set()
        for c in contexts:
            ctx_toks |= set(tokenize(c.text))
        missing = [t for t in q_toks if t not in ctx_toks]
        if missing:
            queries.append(" ".join(missing))
        return queries[:2] or [question]


class ReActAgent:
    """LLM 驱动的 ReAct：模型自己选工具，多轮直到能回答。"""

    name = "react"
    MAX_STEPS = 5

    def __init__(self, belt: Toolbelt, llm: BaseLLM, known_terms: set[str] | None = None):
        self.belt, self.llm = belt, llm
        self.known_terms = known_terms

    def _prompt(self, question: str, scratchpad: str) -> str:
        tools = "\n".join(f"- {t.name}: {t.description}" for t in self.belt.registry().values())
        return f"""你可以使用以下工具：
{tools}

按如下格式推理（每步只做一件事）：
Thought: 我需要做什么
Action: 工具名
Action Input: 工具输入
（系统会返回 Observation）

当你信息足够时输出：
Thought: 可以回答了
Final Answer: 用中文作答，并用 [编号] 标注依据

问题：{question}

{scratchpad}"""

    def answer(self, question: str) -> Answer:
        trace = AgentTrace()
        scratchpad, contexts = "", []
        for step in range(self.MAX_STEPS):
            try:
                out = self.llm.complete(self._prompt(question, scratchpad))
            except Exception as e:
                ans = extractive_answer(question, contexts, known_terms=self.known_terms)
                ans.trace = [trace.render(), f"LLM 失败：{e}"]
                return ans
            final = re.search(r"Final Answer:\s*(.+)", out, re.S)
            if final:
                trace.add(phase="final", thought="信息足够", observation=final.group(1)[:200])
                return Answer(final.group(1).strip(), contexts, mode="llm", trace=[trace.render()])
            action = re.search(r"Action:\s*(\w+)", out)
            act_input = re.search(r"Action Input:\s*(.+)", out)
            if not action:
                scratchpad += f"\n{out}\nObservation: 请按格式输出 Action 或 Final Answer。\n"
                continue
            name = action.group(1).strip()
            query = (act_input.group(1).strip() if act_input else question).strip('" ')
            tools = self.belt.registry()
            if name not in tools:
                scratchpad += f"\n{out}\nObservation: 无此工具，可用 {list(tools)}\n"
                continue
            obs, found = tools[name].fn(query)
            contexts = merge_contexts(contexts, found)
            self.belt.used.append((name, query))
            trace.add(phase=f"step{step+1}", action=name, input=query, observation=obs[:240])
            scratchpad += f"\n{out}\nObservation: {obs[:1200]}\n"
        ans = answer_question(question, contexts, self.llm, known_terms=self.known_terms)
        ans.trace = [trace.render(), *ans.trace]
        return ans

def build_agent(
    kind: str,
    belt: Toolbelt,
    llm: BaseLLM,
    expander: MultiQueryExpander | None = None,
    known_terms: set[str] | None = None,
):
    if kind == "react" and llm.available:
        return ReActAgent(belt, llm, known_terms)
    return ScriptedAgent(belt, llm, expander, known_terms)
