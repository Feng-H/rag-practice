"""把四个阶段组装成统一入口。

所有阶段共享同一份语料、同一套 chunk、同一个 LLM 与向量后端 ——
这是能做公平对比的前提。差别只在「检索什么、检索几次、谁来控制」。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from .agent import Toolbelt, build_agent
from .chunk import Chunk, build_chunks
from .config import SETTINGS, Settings
from .embed import Embedder, get_embedder
from .generate import Answer, answer_question
from .graph import GraphIndex, LLMExtractor, RuleExtractor
from .llm import BaseLLM, get_llm
from .retrieve import HybridRetriever, LexicalReranker, MultiQueryExpander, ParentExpander
from .store import BM25Index, ScoredChunk, VectorStore, rrf_fuse, tokenize

STAGES = ("naive", "advanced", "graph", "agentic")


def load_documents(corpus_dir: Path) -> list[tuple[str, str, str]]:
    """返回 [(doc_id, title, text)]。title 取首个 Markdown 标题。"""
    docs = []
    for path in sorted(corpus_dir.glob("*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        m = re.search(r"^#\s+(.+)$", text, re.M)
        title = m.group(1).strip() if m else path.stem
        docs.append((path.stem, title, text))
    return docs


@dataclass
class KnowledgeBase:
    settings: Settings
    docs: list[tuple[str, str, str]]
    chunks: list[Chunk]
    embedder: Embedder
    store: VectorStore
    bm25: BM25Index
    llm: BaseLLM
    graph: GraphIndex | None = None

    # -- 构建 ---------------------------------------------------------
    @classmethod
    def build(
        cls,
        settings: Settings = SETTINGS,
        corpus_dir: Path | None = None,
        with_graph: bool = True,
        graph_extractor: str = "auto",
    ) -> "KnowledgeBase":
        corpus_dir = corpus_dir or (settings.data_dir / "corpus")
        docs = load_documents(corpus_dir)
        if not docs:
            raise FileNotFoundError(f"语料目录为空：{corpus_dir}")
        chunks: list[Chunk] = []
        for doc_id, title, text in docs:
            chunks.extend(build_chunks(doc_id, title, text, settings.chunk_size, settings.chunk_overlap))

        embedder = get_embedder(settings)
        matrix = embedder.encode([c.text for c in chunks])
        store = VectorStore()
        store.add(chunks, matrix)
        bm25 = BM25Index()
        bm25.add(chunks)
        llm = get_llm(settings)

        kb = cls(settings, docs, chunks, embedder, store, bm25, llm)
        if with_graph:
            if graph_extractor == "llm" or (graph_extractor == "auto" and llm.available):
                extractor = LLMExtractor(llm)
            else:
                extractor = RuleExtractor()
            kb.graph = GraphIndex(chunks, extractor, embedder=embedder)
        return kb

    # -- 组件（惰性构造，避免无谓开销） -------------------------------
    @property
    def hybrid(self) -> HybridRetriever:
        return HybridRetriever(self.store, self.bm25, self.embedder, self.settings.rrf_k)

    @property
    def parent_expander(self) -> ParentExpander:
        by_parent: dict[str, list[Chunk]] = {}
        for c in self.chunks:
            if c.parent_id:
                by_parent.setdefault(c.parent_id, []).append(c)
        return ParentExpander(by_parent)

    @property
    def belt(self) -> Toolbelt:
        return Toolbelt(self.hybrid, self.graph, self.parent_expander, self.settings.top_k)

    @cached_property
    def vocab(self) -> set[str]:
        """语料词表：用于「问题里的词根本不在语料中 → 拒答」这类判断。"""
        toks: set[str] = set()
        for c in self.chunks:
            toks |= set(tokenize(c.text))
        return toks

    # -- 四个阶段 -----------------------------------------------------
    def ask_naive(self, question: str, k: int | None = None) -> Answer:
        """Naive RAG：向量 top-k → 直接塞进 prompt → 生成。"""
        k = k or self.settings.top_k
        hits = self.store.search(self.embedder.encode_one(question), k)
        return answer_question(question, [s.chunk for s in hits], self.llm, known_terms=self.vocab)

    def ask_advanced(
        self,
        question: str,
        k: int | None = None,
        use_multiquery: bool = True,
        use_rerank: bool = True,
        use_parent: bool = True,
    ) -> Answer:
        """Advanced RAG：多查询改写 → 混合检索 → RRF → 重排 → small-to-big。"""
        k = k or self.settings.top_k
        queries = MultiQueryExpander(self.llm, self.hybrid).expand(question) if use_multiquery else [question]
        # 宽召回：每条查询都取稠密+稀疏的并集，不截断。
        # 重排阶段才做「严精排」，而且一律以**原始问题**打分 ——
        # 这样改写出来的子查询只贡献召回，不会因为自己分数高而把偏题的块顶上来。
        if use_rerank:
            pool: dict[str, ScoredChunk] = {}
            for q in queries:
                for sc in self.hybrid.candidates(q, self.settings.candidate_k):
                    pool.setdefault(sc.chunk.id, sc)
            candidates = list(pool.values())
            fused = LexicalReranker(self.embedder).rerank(question, candidates, k).chunks
        else:
            # 没有重排器时必须走 RRF：稠密余弦和 BM25 分数不可比，
            # 直接按原始分排序会让 BM25（无上界）单方面霸榜。
            rankings = [self.hybrid.search(q, self.settings.candidate_k).chunks for q in queries]
            weights = [1.0] + [0.5] * (len(rankings) - 1)
            fused = rrf_fuse(rankings, self.settings.rrf_k, k, weights=weights)
            candidates = [sc for r in rankings for sc in r]
        contexts = self.parent_expander.expand(fused) if use_parent else [s.chunk for s in fused]
        ans = answer_question(question, contexts, self.llm, known_terms=self.vocab)
        ans.trace.append(f"改写查询 {len(queries)} 条 → 宽召回 {len(candidates)} 块 → 重排 {len(fused)} → 父块 {len(contexts)}")
        return ans

    GLOBAL_HINTS = ("整体", "总结", "综述", "主题", "趋势", "演进", "主线", "哪些方向", "全景", "概括")

    def ask_graph(self, question: str, k: int | None = None) -> Answer:
        """GraphRAG：全局问题走「社区摘要为主」，具体问题走「实体邻域为主」，
        两者都用向量/关键词检索兜底（图上没命中时不至于空手而归）。

        这正是 GraphRAG 论文区分 Global Search 与 Local Search 的原因：
        用社区摘要回答「整体讲了什么」，用实体邻域回答「A 和 B 什么关系」。
        """
        k = k or self.settings.top_k
        if not self.graph:
            raise RuntimeError("图索引未构建：KnowledgeBase.build(with_graph=True)")
        is_global = any(h in question for h in self.GLOBAL_HINTS)
        local = self.graph.local_search(question, k)
        # 全局问题要多看几个社区（覆盖不同主题）；具体问题只需要 2 个当背景
        glob = self.graph.global_search(question, 5 if is_global else 2)
        dense = self.hybrid.search(question, k * 2).chunks
        if is_global:
            rankings, weights, mode = [glob, local, dense], [1.0, 0.5, 0.3], "global"
        else:
            # 具体问题：向量是主力，图只做「关系补充」，避免噪声实体挤出正确命中
            rankings, weights, mode = [dense, local, glob], [1.0, 0.8, 0.3], "local"
        fused = rrf_fuse(rankings, self.settings.rrf_k, k, weights=weights)
        contexts = [s.chunk for s in fused]
        ans = answer_question(question, contexts, self.llm, known_terms=self.vocab)
        ans.trace.append(
            f"{mode} search：局部 {len(local)} / 社区 {len(glob)} / 向量 {len(dense)} → 融合 {len(fused)}"
        )
        return ans

    def ask_agentic(self, question: str, kind: str = "auto") -> Answer:
        """Agentic RAG：工具化检索 + 多轮控制 + 自检。"""
        belt = self.belt
        expander = MultiQueryExpander(self.llm, self.hybrid)
        agent = build_agent(kind if kind != "auto" else "react", belt, self.llm, expander, known_terms=self.vocab)
        ans = agent.answer(question)
        if belt.used:
            ans.trace.append("工具调用：" + "；".join(f"{t}({q[:20]})" for t, q in belt.used))
        return ans

    def ask(self, question: str, stage: str = "advanced", **kw) -> Answer:
        if stage == "naive":
            return self.ask_naive(question, **kw)
        if stage == "advanced":
            return self.ask_advanced(question, **kw)
        if stage == "graph":
            return self.ask_graph(question, **kw)
        if stage == "agentic":
            return self.ask_agentic(question, **kw)
        raise ValueError(f"未知阶段 {stage}，可选 {STAGES}")

    # -- 信息 ---------------------------------------------------------
    def summary(self) -> str:
        dims = self.store.matrix.shape if len(self.store) else (0, self.embedder.dim)
        lines = [
            f"文档 {len(self.docs)} 篇 / chunk {len(self.chunks)} 个 / 向量维度 {dims[1]}",
            f"向量后端 {getattr(self.embedder, 'name', '?')} / LLM {'已启用' if self.llm.available else '离线（抽取式降级）'}",
        ]
        if self.graph:
            lines.append("图谱 " + " / ".join(f"{k}={v}" for k, v in self.graph.stats().items()))
        return "\n".join(lines)
