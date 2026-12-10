"""检索策略：dense / sparse / hybrid / rerank / 查询改写。

第 2 阶段（Advanced RAG）的全部武器都在这里，每一个都是可单独开关的组件，
方便做消融实验（见 cli.py eval --ablate）。
"""

from __future__ import annotations

from dataclasses import dataclass

from .chunk import Chunk
from .embed import Embedder
from .llm import BaseLLM
from .store import BM25Index, ScoredChunk, VectorStore, rrf_fuse, tokenize


@dataclass
class SearchResult:
    chunks: list[ScoredChunk]

    @property
    def texts(self) -> list[str]:
        return [c.chunk.text for c in self.chunks]

    def __iter__(self):
        return iter(self.chunks)

    def __len__(self) -> int:
        return len(self.chunks)


class Retriever:
    """统一检索接口。所有高级检索器都实现 search(query, k)。"""

    name = "base"

    def search(self, query: str, k: int = 5) -> SearchResult:
        raise NotImplementedError


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, store: VectorStore, embedder: Embedder):
        self.store, self.embedder = store, embedder

    def search(self, query: str, k: int = 5) -> SearchResult:
        return SearchResult(self.store.search(self.embedder.encode_one(query), k))


class SparseRetriever(Retriever):
    name = "sparse"

    def __init__(self, bm25: BM25Index):
        self.bm25 = bm25

    def search(self, query: str, k: int = 5) -> SearchResult:
        return SearchResult(self.bm25.search(query, k))


class HybridRetriever(Retriever):
    """稠密召回语义、稀疏召回字面，RRF 融合。实践中几乎总是优于单路。"""

    name = "hybrid"

    def __init__(self, store: VectorStore, bm25: BM25Index, embedder: Embedder, rrf_k: int = 60):
        self.dense = DenseRetriever(store, embedder)
        self.sparse = SparseRetriever(bm25)
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 5) -> SearchResult:
        cand = max(k * 4, 20)
        d = self.dense.search(query, cand).chunks
        s = self.sparse.search(query, cand).chunks
        return SearchResult(rrf_fuse([d, s], self.rrf_k, k))


class LexicalReranker:
    """轻量重排器：查询词覆盖率 + 字符 bigram 重合度 + 原始分。

    真正的生产环境会用 bge-reranker / Cohere Rerank（cross-encoder），
    但这里的实现能让你直观看到「召回宽松 + 精排严格」的两段式收益。
    """

    def __init__(self, embedder: Embedder | None = None):
        self.embedder = embedder

    def rerank(self, query: str, candidates: list[ScoredChunk], k: int = 5) -> SearchResult:
        q_toks = set(tokenize(query))
        q_bigrams = {query[i : i + 2] for i in range(len(query) - 1)}
        scored: list[ScoredChunk] = []
        for sc in candidates:
            c_toks = set(tokenize(sc.chunk.text))
            coverage = len(q_toks & c_toks) / max(1, len(q_toks))
            text = sc.chunk.text
            c_bigrams = {text[i : i + 2] for i in range(len(text) - 1)}
            jaccard = len(q_bigrams & c_bigrams) / max(1, len(q_bigrams | c_bigrams))
            # 长度只做微调系数，不能当基础分：否则任何 240 字左右的块都能白拿 0.2
            length_factor = 0.85 + 0.15 / (1.0 + abs(len(text) - 240) / 800)
            final = (0.65 * coverage + 0.35 * jaccard) * length_factor
            scored.append(ScoredChunk(sc.chunk, final, "rerank"))
        scored.sort(key=lambda s: (-s.score, s.chunk.id))
        return SearchResult(scored[:k])


class MultiQueryExpander:
    """查询改写。

    有 LLM：让模型生成 3 个不同视角的子查询（Multi-Query / Query Expansion）。
    无 LLM：用伪相关反馈（Rocchio 思路）—— 先从初检结果里挖出高权重术语拼进查询。
    """

    def __init__(self, llm: BaseLLM, base: Retriever | None = None):
        self.llm, self.base = llm, base

    def expand(self, query: str) -> list[str]:
        if self.llm.available:
            try:
                raw = self.llm.complete_json(
                    f"把下面的问题改写成 3 个检索式，覆盖不同表述角度，只输出 JSON 字符串数组。\n问题：{query}",
                    system="你是检索查询改写专家。只输出 JSON 数组。",
                )
                extra = [str(x) for x in raw if str(x).strip()][:3]
                return [query, *extra]
            except Exception:
                pass
        return [query] + self._pseudo_relevance_feedback(query)

    def _pseudo_relevance_feedback(self, query: str, n_terms: int = 6) -> list[str]:
        if self.base is None:
            return []
        top = self.base.search(query, 5).chunks
        if not top:
            return []
        q_toks = set(tokenize(query))
        freq: dict[str, float] = {}
        for rank, sc in enumerate(top):
            weight = 1.0 / (rank + 1)
            # 注意：这里必须用 sorted，否则 set 的遍历顺序受哈希种子影响，
            # 同一份代码两次运行的检索结果会不同（评测就没法复现了）。
            for tok in sorted(set(tokenize(sc.chunk.text))):
                if tok in q_toks or len(tok) < 2:
                    continue
                freq[tok] = freq.get(tok, 0.0) + weight
        terms = [t for t, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:n_terms]]
        return [" ".join(terms)] if terms else []


class QueryDecomposer:
    """把复合问题拆成子问题（多跳问题的第一步）。无 LLM 时按标点/并列词粗拆。"""

    def __init__(self, llm: BaseLLM):
        self.llm = llm

    def decompose(self, question: str) -> list[str]:
        if self.llm.available:
            try:
                raw = self.llm.complete_json(
                    f"把问题拆成 2-3 个可以独立检索的子问题，只输出 JSON 字符串数组。\n问题：{question}",
                    system="你是问题分解器，只输出 JSON 数组。",
                )
                return [str(x) for x in raw if str(x).strip()] or [question]
            except Exception:
                pass
        parts = [p.strip() for p in question.replace("？", "?").split("?") if p.strip()]
        for sep in ("，", "并且", "以及", "同时", "，并"):
            expanded: list[str] = []
            for p in parts:
                expanded.extend(x.strip() for x in p.split(sep) if x.strip())
            parts = expanded
        return parts or [question]


class ParentExpander:
    """Small-to-big：用子块命中，然后把同一 parent（整节）喂给 LLM。"""

    def __init__(self, chunk_by_parent: dict[str, list[Chunk]]):
        self.by_parent = chunk_by_parent

    def expand(self, hits: list[ScoredChunk], max_chars: int = 1600) -> list[Chunk]:
        seen: set[str] = set()
        out: list[Chunk] = []
        for sc in hits:
            pid = sc.chunk.parent_id
            if not pid or pid in seen:
                if pid is None:
                    out.append(sc.chunk)
                continue
            seen.add(pid)
            merged = "\n".join(c.text for c in self.by_parent.get(pid, [sc.chunk]))
            out.append(
                Chunk(
                    id=pid,
                    text=merged[:max_chars],
                    doc_id=sc.chunk.doc_id,
                    title=sc.chunk.title,
                    order=sc.chunk.order,
                    parent_id=None,
                    meta={"expanded_from": sc.chunk.id},
                )
            )
        return out
