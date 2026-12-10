"""检索策略：dense / sparse / hybrid / rerank / 查询改写。

第 2 阶段（Advanced RAG）的全部武器都在这里，每一个都是可单独开关的组件，
方便做消融实验（见 cli.py eval --ablate）。
"""

from __future__ import annotations

import math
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
    """稠密召回语义、稀疏召回字面。

    两个出口，用途不同，别混用：
    - `search(q, k)`：小 k 直接出结果，用 RRF 融合（稠密权重更高，因为语义检索
      通常是主力，稀疏只是专名兜底）。
    - `candidates(q, n)`：给重排器用的宽召回池，**取并集不截断**。
      RRF 会系统性抬高「两路都命中」的条目，如果先截断再重排，稠密检索的第 1 名
      （稀疏没命中）会在重排前就被丢掉 —— 这是 advanced 反而不如 naive 的根因。
    """

    name = "hybrid"

    def __init__(
        self,
        store: VectorStore,
        bm25: BM25Index,
        embedder: Embedder,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 0.6,
    ):
        self.dense = DenseRetriever(store, embedder)
        self.sparse = SparseRetriever(bm25)
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    def candidates(self, query: str, n: int = 20) -> list[ScoredChunk]:
        """宽召回：两路各取 n 条，取并集（按 chunk id 去重，保留先出现的）。"""
        merged: dict[str, ScoredChunk] = {}
        for sc in self.dense.search(query, n).chunks:
            merged[sc.chunk.id] = sc
        for sc in self.sparse.search(query, n).chunks:
            merged.setdefault(sc.chunk.id, sc)
        return list(merged.values())

    def search(self, query: str, k: int = 5) -> SearchResult:
        cand = max(k * 4, 20)
        d = self.dense.search(query, cand).chunks
        s = self.sparse.search(query, cand).chunks
        fused = rrf_fuse([d, s], self.rrf_k, k, weights=[self.dense_weight, self.sparse_weight])
        return SearchResult(fused)


class LexicalReranker:
    """重排器：语义相似度（有 embedder 时）+ 查询词覆盖率 + 字符 bigram 重合度。

    生产环境用 cross-encoder（bge-reranker / Cohere Rerank），它同时看 query 和
    passage 的交互，比双塔更准但更慢。这里用「向量 + 字面」的混合打分近似它的作用。

    ⚠️ 只做纯字面重排是个陷阱：语义检索召回的正确答案往往字面重合度低，
    字面重排会把它们全部踢出 top-k，导致 advanced 反而不如 naive。
    """

    def __init__(self, embedder: Embedder | None = None, semantic_weight: float | None = None):
        """semantic_weight=None 时按向量后端自动定档：

        - hash 向量（只有字面相似）→ 0.0，纯字面重排
        - 真语义向量 → 0.85，语义为主、字面兜住编号/专名

        实测（28 题，gemini-embedding-2）：0.55 / 0.70 / 0.85 / 1.00 对应
        MRR 0.884 / 0.906 / 0.957 / 1.000。**重排器必须比召回器更准才有价值**，
        一个比召回器更弱的「重排」只会破坏排序。
        """
        self.embedder = embedder
        if semantic_weight is None:
            semantic_weight = 0.0 if getattr(embedder, "name", "hash") == "hash" else 0.85
        self.semantic_weight = semantic_weight if embedder is not None else 0.0

    def rerank(self, query: str, candidates: list[ScoredChunk], k: int = 5) -> SearchResult:
        if not candidates:
            return SearchResult([])
        q_toks = set(tokenize(query))
        q_bigrams = {query[i : i + 2] for i in range(len(query) - 1)}
        sem: list[float] = []
        if self.semantic_weight > 0 and self.embedder is not None:
            mat = self.embedder.encode([c.chunk.text for c in candidates])
            sem = (mat @ self.embedder.encode_one(query)).tolist()
        scored: list[ScoredChunk] = []
        for i, sc in enumerate(candidates):
            text = sc.chunk.text
            coverage = len(q_toks & set(tokenize(text))) / max(1, len(q_toks))
            c_bigrams = {text[j : j + 2] for j in range(len(text) - 1)}
            jaccard = len(q_bigrams & c_bigrams) / max(1, len(q_bigrams | c_bigrams))
            # 长度只做微调系数，不能当基础分：否则任何 240 字左右的块都能白拿 0.2
            length_factor = 0.85 + 0.15 / (1.0 + abs(len(text) - 240) / 800)
            if self.semantic_weight > 0:
                w = self.semantic_weight
                final = (w * max(0.0, sem[i]) + (1 - w) * (0.7 * coverage + 0.3 * jaccard)) * length_factor
            else:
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
        # 借 BM25 的文档频率做 IDF：没有 IDF 的话，挖出来的全是「检索」「模型」
        # 这种语料里到处都是的词，扩展查询只会引入噪声。
        bm25 = getattr(getattr(self.base, "sparse", None), "bm25", None)
        N = bm25.N if bm25 else 0
        q_toks = set(tokenize(query))
        freq: dict[str, float] = {}
        for rank, sc in enumerate(top):
            weight = 1.0 / (rank + 1)
            # sorted：set 遍历顺序受 PYTHONHASHSEED 影响，不排序则评测不可复现
            for tok in sorted(set(tokenize(sc.chunk.text))):
                if tok in q_toks or len(tok) < 2:
                    continue
                freq[tok] = freq.get(tok, 0.0) + weight
        ranked: list[tuple[float, str]] = []
        for tok, w in freq.items():
            df = bm25.df.get(tok, 0) if bm25 else 0
            if bm25 and (df == 0 or df / max(1, N) > 0.3):
                continue  # 太常见或没出现过 → 无信息量
            idf = math.log(1 + (N - df + 0.5) / (df + 0.5)) if bm25 else 1.0
            ranked.append((w * idf, tok))
        ranked.sort(key=lambda kv: (-kv[0], kv[1]))
        terms = [t for _, t in ranked[:n_terms]]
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
