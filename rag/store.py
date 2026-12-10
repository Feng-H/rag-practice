"""索引层：稠密向量（numpy 暴力检索）+ 稀疏 BM25 + RRF 融合。

教学目的：不依赖向量数据库，把 FAISS/HNSW 藏起来的那层数学摊开看。
真实项目里把 VectorStore 换成 Milvus/pgvector 即可，接口不变。
"""

from __future__ import annotations

import math
import pickle
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import jieba
import numpy as np

from .chunk import Chunk

STOPWORDS = set(
    """的 了 和 是 在 我 有 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着 没有 看 好 自己 这
    我们 他们 它 他 她 但 而 与 及 或 对 中 被 把 从 为 以 于 其 该 此 这些 那些 之 则 并 等
    可以 通过 以及 进行 使用 需要 这种 一种 如果 因为 所以 而是 不是 就是 还是 已经 并且
    资料 问题 答案 内容 部分 情况 方式 时候 结果 这个 那个 其中 因此 然而 例如 比如
    一是 二是 也就是说 同时 另外 此外 什么 怎么 如何 为什么 哪些 哪种 这样 那样 一篇
    两个 三个 更多 大幅 显著 往往 通常 一般 主要 一种 两者 二者 各自 分别 直接 然后
    the a an of to in and or is are for on with as by that this be it""".split()
)


def tokenize(text: str) -> list[str]:
    """中文用 jieba 搜索模式，英文数字保留原样。"""
    out: list[str] = []
    for tok in jieba.cut_for_search(text.lower()):
        tok = tok.strip()
        if not tok or tok in STOPWORDS:
            continue
        if len(tok) == 1 and not tok.isalnum():
            continue
        out.append(tok)
    return out


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    source: str = "dense"

    def __repr__(self) -> str:  # 便于交互式观察
        return f"<{self.source} {self.score:.4f} {self.chunk.id} {self.chunk.text[:24]}…>"


class VectorStore:
    """暴力余弦检索。O(N·d)，N 在几万以内完全够用，也便于看清原理。"""

    def __init__(self, dim: int = 0):
        self.dim = dim
        self.chunks: list[Chunk] = []
        self.matrix: np.ndarray = np.zeros((0, dim), dtype=np.float32)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if not len(chunks):
            return
        if self.matrix.shape[0] == 0:
            # 维度以实际向量为准：Matryoshka 截断 / 换模型时声明值可能不准
            self.dim = vectors.shape[1]
            self.matrix = np.zeros((0, self.dim), dtype=np.float32)
        self.chunks.extend(chunks)
        self.matrix = np.vstack([self.matrix, vectors.astype(np.float32)])

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[ScoredChunk]:
        if not self.chunks:
            return []
        scores = self.matrix @ query_vec.astype(np.float32)
        k = min(k, len(self.chunks))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        return [ScoredChunk(self.chunks[i], float(scores[i]), "dense") for i in idx]

    def __len__(self) -> int:
        return len(self.chunks)


class BM25Index:
    """Okapi BM25 —— 稀疏检索的经典基线，对术语/编号/专有名词命中极准。"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.chunks: list[Chunk] = []
        self.df: Counter = Counter()
        self.tfs: list[Counter] = []
        self.lengths: list[int] = []
        self.avg_len: float = 0.0
        self.N: int = 0

    def add(self, chunks: list[Chunk]) -> None:
        for c in chunks:
            toks = tokenize(c.text)
            self.chunks.append(c)
            self.tfs.append(Counter(toks))
            self.lengths.append(len(toks))
            self.df.update(set(toks))
        self.N = len(self.chunks)
        self.avg_len = sum(self.lengths) / max(1, self.N)

    def search(self, query: str, k: int = 5) -> list[ScoredChunk]:
        q_toks = tokenize(query)
        if not q_toks or not self.N:
            return []
        scores = np.zeros(self.N, dtype=np.float32)
        for tok in q_toks:
            df = self.df.get(tok, 0)
            if df == 0:
                continue
            idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
            for i, tf in enumerate(self.tfs):
                f = tf.get(tok, 0)
                if not f:
                    continue
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                scores[i] += idf * f * (self.k1 + 1) / (f + norm)
        k = min(k, self.N)
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        return [ScoredChunk(self.chunks[i], float(scores[i]), "sparse") for i in idx if scores[i] > 0]

    def __len__(self) -> int:
        return self.N


def rrf_fuse(
    rankings: list[list[ScoredChunk]],
    k: int = 60,
    top_k: int = 5,
    weights: list[float] | None = None,
) -> list[ScoredChunk]:
    """Reciprocal Rank Fusion：只看名次不看分数，天然解决稠密/稀疏分数量纲不一致。

    score(d) = Σ w_i / (k + rank_i(d))
    weights 用来表达「哪一路更可信」：全局问题就给社区摘要更高权重。
    """
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = {}
    lookup: dict[str, Chunk] = {}
    sources: dict[str, set[str]] = {}
    for weight, ranking in zip(weights, rankings):
        for rank, sc in enumerate(ranking, start=1):
            cid = sc.chunk.id
            lookup[cid] = sc.chunk
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank)
            sources.setdefault(cid, set()).add(sc.source)
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    return [
        ScoredChunk(lookup[cid], score, "+".join(sorted(sources[cid])))
        for cid, score in ordered
    ]


def save_index(path: Path, chunks: list[Chunk], matrix: np.ndarray, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump({"chunks": chunks, "matrix": matrix, "meta": meta}, f)


def load_index(path: Path) -> tuple[list[Chunk], np.ndarray, dict]:
    with path.open("rb") as f:
        data = pickle.load(f)
    return data["chunks"], data["matrix"], data["meta"]
