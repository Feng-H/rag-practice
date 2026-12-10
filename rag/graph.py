"""GraphRAG：实体图 + 社区发现 + 社区摘要 + 局部/全局检索。

一条 RAG 的两种失效模式，图结构各自对症：
- 「多跳问题」：A 的作者是谁 → 那人还提了什么 → 需要跨越多个 chunk 串联
- 「全局问题」：这批资料整体在讲什么主题/趋势 → 向量 top-k 天生答不了

GraphRAG 的流程（Edge et al., 2024）：
  chunk → LLM 抽实体/关系 → 建图 → Leiden 层次社区 → 社区摘要
        → global search（摘要做 map-reduce）/ local search（实体邻域扩展）

本实现用 label propagation 替代 Leiden（无第三方图库依赖），
抽取器在无 LLM 时降级为「共现 + 词性规则」，保证可离线跑通。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

from .chunk import Chunk, split_sentences
from .llm import BaseLLM
from .store import ScoredChunk, tokenize

# ---------------------------------------------------------------- 数据结构


@dataclass
class Entity:
    name: str
    type: str = "术语"
    chunk_ids: list[str] = field(default_factory=list)

    @property
    def degree(self) -> int:
        return len(self.chunk_ids)


@dataclass
class Edge:
    source: str
    target: str
    relation: str = "共现"
    weight: float = 1.0
    chunk_ids: list[str] = field(default_factory=list)


@dataclass
class Community:
    id: int
    entities: list[str]
    chunk_ids: list[str]
    summary: str = ""

    @property
    def size(self) -> int:
        return len(self.entities)


# ---------------------------------------------------------------- 抽取器

METHOD_HINTS = ("RAG", "检索", "融合", "索引", "重排", "改写", "分块", "向量", "图", "链", "智能体", "Agent", "编码")
ALGO_WORDS = (
    "Leiden", "Louvain", "PageRank", "HNSW", "IVF", "PQ", "BM25", "DPR", "BART", "BERT",
    "RRF", "label propagation", "余弦", "双编码器", "交叉编码器", "倒排",
)
ORG_WORDS = ("微软", "谷歌", "Google", "OpenAI", "Meta", "阿里", "字节", "腾讯", "清华", "北大", "斯坦福", "CMU")
METRIC_WORDS = ("召回率", "准确率", "忠实度", "F1", "nDCG", "MRR", "延迟", "成本")
TASK_WORDS = ("问答", "多跳", "摘要", "分类", "生成", "推理", "评测")

# 实体候选的额外停用词：这些词高频但无区分度，进图只会制造噪声。
# 换成 LLM 抽取时就不需要这份表（模型会自己忽略它们）。
ENTITY_STOPWORDS = set(
    """一次 人于 不同 正是 属于 作为 是否 上下 下文 多个 保留 类似 包括 由于 从而 进而 用于 分为
    提供 形成 实现 导致 使得 表示 认为 发现 效果 代价 优势 局限 意义 核心 关键 步骤 阶段 方向 做法
    流程 目标 输入 输出 要求 规则 数量 大小 次数 情况 时候 结果 内容 部分 一篇 两个 三个 更多 大幅
    显著 往往 通常 一般 主要 两者 二者 各自 分别 直接 然后 同时 另外 此外 例如 比如 也就是说 一是
    二是 这个 那个 其中 因此 然而 需要 可以 通过 使用 进行 以及 或者 如果 因为 所以 但是 而且 并且
    已经 还是 不是 就是 没有 什么 怎么 如何 为什么 哪些 哪种 这样 那样 我们 他们 你们 它们 自己
    这些 那些 一种 这种 一般 工作 开放 基于 等人在 年起 目标 应用 场景 每个 不要 一句 一步
    当前 两种 三层 三档 四种 三类 一点 一些 一样 一定 一脉 中常 常规 正常 足够 不够""".split()
)
ASCII_KEEP = {"llm", "rag", "kg", "ppr", "ann", "api", "sql", "hnsw", "ivf", "rrf"}


def guess_type(name: str) -> str:
    if any(w.lower() in name.lower() for w in ALGO_WORDS):
        return "算法"
    if any(w in name for w in ORG_WORDS):
        return "机构"
    if any(w in name for w in METRIC_WORDS):
        return "指标"
    if any(w in name for w in TASK_WORDS):
        return "任务"
    if any(w in name for w in METHOD_HINTS):
        return "方法"
    return "术语"


class RuleExtractor:
    """无 LLM 的降级抽取器：词频 + 大写缩写 + 领域后缀，边 = 同句共现。"""

    name = "rule"

    def __init__(self, min_freq: int = 2, max_entities: int = 200):
        self.min_freq, self.max_entities = min_freq, max_entities

    def extract(self, chunks: list[Chunk]) -> tuple[dict[str, Entity], list[Edge]]:
        freq: Counter = Counter()
        for c in chunks:
            # sorted 保证跨进程可复现（set 遍历顺序受 PYTHONHASHSEED 影响）
            freq.update(sorted({t for t in tokenize(c.text) if len(t) >= 2 or t.isupper()}))
        # 纯数字/纯标点/过长短语/无区分度词过滤
        def ok(t: str, f: int) -> bool:
            return (
                f >= self.min_freq
                and not t.isdigit()
                and len(t) <= 12
                and t not in ENTITY_STOPWORDS
                and not re.fullmatch(r"[0-9.\-_]+", t)
                and not (t.isascii() and t.islower() and len(t) <= 3 and t not in ASCII_KEEP)
            )

        ranked = [(t, f) for t, f in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0])) if ok(t, f)]
        # 先放「有类型」的专名（HippoRAG、Leiden、BM25 这类方法/算法名），
        # 再按词频补足。否则高频泛词会把低频但关键的专名挤出候选集。
        typed = [t for t, _ in ranked if guess_type(t) != "术语"]
        generic = [t for t, _ in ranked]
        candidates = list(dict.fromkeys(typed + generic))[: self.max_entities]

        entities: dict[str, Entity] = {}
        for name in candidates:
            entities[name] = Entity(name, guess_type(name))

        edges: dict[tuple[str, str], Edge] = {}
        cand_set = set(candidates)
        for c in chunks:
            for sent in split_sentences(c.text):
                toks = {t for t in tokenize(sent) if t in cand_set}
                for name in toks:
                    if c.id not in entities[name].chunk_ids:
                        entities[name].chunk_ids.append(c.id)
                ordered = sorted(toks)
                for i in range(len(ordered)):
                    for j in range(i + 1, len(ordered)):
                        key = (ordered[i], ordered[j])
                        if key not in edges:
                            edges[key] = Edge(ordered[i], ordered[j], "共现", 0.0, [])
                        edges[key].weight += 1.0
                        if c.id not in edges[key].chunk_ids:
                            edges[key].chunk_ids.append(c.id)
        return entities, list(edges.values())


class LLMExtractor:
    """LLM 抽取：类型更准、能给出关系谓词（"提出""基于""改进"），GraphRAG 论文的做法。"""

    name = "llm"

    def __init__(self, llm: BaseLLM, batch_size: int = 4):
        self.llm, self.batch_size = llm, batch_size

    def extract(self, chunks: list[Chunk]) -> tuple[dict[str, Entity], list[Edge]]:
        entities: dict[str, Entity] = {}
        edges: dict[tuple[str, str, str], Edge] = {}
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            payload = "\n\n".join(f"[{c.id}] {c.text}" for c in batch)
            prompt = f"""从下列资料中抽取实体与关系。

资料：
{payload}

输出 JSON：{{"entities":[{{"name":"实体名","type":"方法|算法|机构|指标|任务|术语","chunk_id":"来源块ID"}}],
"relations":[{{"source":"实体A","target":"实体B","relation":"提出|基于|改进|评测|属于|对比","chunk_id":"来源块ID"}}]}}
要求：实体名用资料中的原始表述，最多 12 个实体、10 条关系。"""
            try:
                data = self.llm.complete_json(prompt, system="你是知识图谱抽取器，只输出 JSON。")
            except Exception:
                continue
            for e in data.get("entities", []) if isinstance(data, dict) else []:
                name = str(e.get("name", "")).strip()
                if not name:
                    continue
                ent = entities.setdefault(name, Entity(name, str(e.get("type") or guess_type(name))))
                cid = str(e.get("chunk_id", "")).strip()
                if cid and cid not in ent.chunk_ids:
                    ent.chunk_ids.append(cid)
            for r in data.get("relations", []) if isinstance(data, dict) else []:
                src, dst = str(r.get("source", "")).strip(), str(r.get("target", "")).strip()
                if not src or not dst or src == dst:
                    continue
                rel = str(r.get("relation", "关联")).strip() or "关联"
                key = (src, dst, rel)
                if key not in edges:
                    edges[key] = Edge(src, dst, rel, 0.0, [])
                edges[key].weight += 1.0
                cid = str(r.get("chunk_id", "")).strip()
                if cid and cid not in edges[key].chunk_ids:
                    edges[key].chunk_ids.append(cid)
        return entities, list(edges.values())


# ---------------------------------------------------------------- 图索引


class GraphIndex:
    def __init__(self, chunks: list[Chunk], extractor, embedder=None):
        self.chunks = chunks
        self.chunk_by_id = {c.id: c for c in chunks}
        self.extractor = extractor
        self.embedder = embedder
        self.entities: dict[str, Entity] = {}
        self.edges: list[Edge] = []
        self.adj: dict[str, list[tuple[str, Edge]]] = defaultdict(list)
        self.communities: list[Community] = []
        self.community_of: dict[str, int] = {}
        self._summary_vecs = None
        self._build()

    # -- 构建 ---------------------------------------------------------
    def _build(self) -> None:
        self.entities, self.edges = self.extractor.extract(self.chunks)
        for e in self.edges:
            # 关系里出现的实体也要建节点（LLM 抽取时可能没单独列 entities）
            for name in (e.source, e.target):
                if name not in self.entities:
                    self.entities[name] = Entity(name, guess_type(name))
        self._reweight_edges()
        for e in self.edges:
            self.adj[e.source].append((e.target, e))
            self.adj[e.target].append((e.source, e))
        self._detect_communities()
        self._summarize_communities()

    def _reweight_edges(self, top_k: int = 6) -> None:
        """共现图的通病：高频词两两相连，形成一张几乎全连接的图，社区发现只会
        塌成一个巨无霸社区。两步修正：
        1) PMI 重加权 —— 只在「一起出现得比随机更频繁」时才认为有真实关联；
        2) 每节点保留最强的 top_k 条边 —— 控制密度，避免枢纽节点吞并全图。
        """
        freq = {name: max(1, len(set(ent.chunk_ids))) for name, ent in self.entities.items()}
        total = sum(e.weight for e in self.edges) or 1.0
        scored: list[Edge] = []
        for e in self.edges:
            pmi = math.log((e.weight + 1e-9) * total / (freq.get(e.source, 1) * freq.get(e.target, 1)))
            if pmi <= 0:
                continue
            e.weight = round(pmi, 4)
            scored.append(e)
        per_node: Counter = Counter()
        kept: list[Edge] = []
        for e in sorted(scored, key=lambda x: (-x.weight, x.source, x.target)):
            if per_node[e.source] >= top_k or per_node[e.target] >= top_k:
                continue
            per_node[e.source] += 1
            per_node[e.target] += 1
            kept.append(e)
        self.edges = kept

    def _detect_communities(self, max_iter: int = 30) -> None:
        """加权标签传播（LPA）：每轮取邻居标签权重和最大的标签，直到稳定。

        Leiden/Louvain 优化模块度，LPA 只看局部多数，社区略粗但实现 20 行，
        对"把同一主题的实体聚到一起"这个目的足够。
        """
        labels = {name: i for i, name in enumerate(sorted(self.entities))}
        for _ in range(max_iter):
            changed = False
            for name in sorted(self.entities):
                weights: Counter = Counter()
                for nbr, edge in self.adj.get(name, []):
                    weights[labels[nbr]] += edge.weight
                if not weights:
                    continue
                best = max(weights.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                if best != labels[name]:
                    labels[name] = best
                    changed = True
            if not changed:
                break
        groups: dict[int, list[str]] = defaultdict(list)
        for name, lab in labels.items():
            groups[lab].append(name)
        self.communities = []
        for cid, (_, members) in enumerate(sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[1][0]))):
            chunk_ids: list[str] = []
            for name in members:
                for c in self.entities[name].chunk_ids:
                    if c not in chunk_ids:
                        chunk_ids.append(c)
                self.community_of[name] = cid
            self.communities.append(Community(cid, members, chunk_ids))

    def _summarize_communities(self) -> None:
        """社区摘要：LLM 可用时生成自然语言主题摘要；否则用中心度最高的句子拼。"""
        for comm in self.communities:
            texts = [self.chunk_by_id[c].text for c in comm.chunk_ids if c in self.chunk_by_id]
            if not texts:
                continue
            if getattr(self.extractor, "name", "") == "llm" and hasattr(self.extractor, "llm"):
                try:
                    comm.summary = self.extractor.llm.complete(
                        f"实体：{'、'.join(comm.entities[:15])}\n资料：{''.join(texts)[:2000]}\n"
                        "用 2-3 句话总结这个社区共同讲述的主题，只输出摘要。",
                        system="你是知识图谱社区摘要器。",
                    )
                    continue
                except Exception:
                    pass
            comm.summary = self._extractive_summary(comm, texts)

    def _extractive_summary(self, comm: Community, texts: list[str]) -> str:
        member_set = set(comm.entities)
        scored: list[tuple[float, str]] = []
        for text in texts:
            for sent in split_sentences(text):
                if len(sent) < 10:
                    continue
                hits = len({t for t in tokenize(sent)} & member_set)
                scored.append((hits / math.sqrt(len(sent)), sent))
        scored.sort(key=lambda x: (-x[0], x[1]))
        top = [s for _, s in scored[:3]]
        return f"围绕「{'、'.join(comm.entities[:5])}」：{''.join(top)}"

    # -- 检索 ---------------------------------------------------------
    def match_entities(self, query: str, min_specificity: float = 0.3) -> list[tuple[str, float]]:
        """实体链接：字面包含 > 分词命中，按长度加权（长实体更具体）。

        min_specificity 过滤枢纽节点：「检索」「模型」这类高度数的泛词几乎会在
        任何查询里命中，让它们当种子等于随机返回 chunk。
        """
        q_toks = set(tokenize(query))
        q_lower = query.lower()
        matched: list[tuple[str, float]] = []
        for name in self.entities:
            if self._specificity(name) < min_specificity:
                continue
            if name in q_lower:
                matched.append((name, 1.0 + len(name) / 20))
            elif name in q_toks:
                matched.append((name, 0.6))
        return sorted(matched, key=lambda kv: -kv[1])

    def local_search(self, query: str, k: int = 5, hops: int = 2, decay: float = 0.5) -> list[ScoredChunk]:
        """实体邻域扩展：从命中实体出发 BFS，按 衰减^跳数 × 边权 给 chunk 打分。

        关键细节：种子权重除以 log(度数)，否则「检索」这类枢纽实体会把它的几十个
        chunk 全部顶到前面，淹没「分块」「Leiden」这类真正有区分度的具体实体。
        这与 HippoRAG 用 Personalized PageRank 做度数归一化是同一个道理。
        """
        seeds = [(name, score * self._specificity(name)) for name, score in self.match_entities(query)]
        if not seeds:
            return []
        scores: dict[str, float] = defaultdict(float)
        visited = {name for name, _ in seeds}
        frontier = deque((name, w, 0) for name, w in seeds)
        while frontier:
            name, weight, depth = frontier.popleft()
            for cid in self.entities.get(name, Entity(name)).chunk_ids:
                scores[cid] += weight
            if depth >= hops:
                continue
            for nbr, edge in self.adj.get(name, []):
                if nbr in visited:
                    continue
                visited.add(nbr)
                step = weight * decay * min(1.0, edge.weight / 2.0) * self._specificity(nbr)
                frontier.append((nbr, step, depth + 1))
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [
            ScoredChunk(self.chunk_by_id[cid], score, "graph-local")
            for cid, score in ranked
            if cid in self.chunk_by_id
        ]

    def _specificity(self, name: str) -> float:
        """节点越「专有」越可信：度数越高越像泛词。"""
        degree = len(self.entities.get(name, Entity(name)).chunk_ids)
        return 1.0 / (1.0 + math.log1p(degree))

    def global_search(self, query: str, k: int = 3) -> list[ScoredChunk]:
        """全局检索：不匹配 chunk，而是匹配「社区摘要」，天然覆盖跨文档主题。

        有 embedder 时用「向量相似 + 字面重合」混合打分：纯字面匹配对
        「这批资料整体讲了什么」这类抽象问题是命中不了的。
        """
        q_toks = set(tokenize(query))
        q_vec = None
        if self.embedder is not None:
            if self._summary_vecs is None:
                texts = [c.summary or " " for c in self.communities]
                self._summary_vecs = self.embedder.encode(texts) if texts else None
            q_vec = self.embedder.encode_one(query)
        scored: list[ScoredChunk] = []
        for pos, comm in enumerate(self.communities):
            if not comm.summary:
                continue
            s_toks = set(tokenize(comm.summary + " " + " ".join(comm.entities)))
            lexical = len(q_toks & s_toks) / max(1, len(q_toks)) if s_toks else 0.0
            semantic = float(self._summary_vecs[pos] @ q_vec) if (q_vec is not None and self._summary_vecs is not None) else 0.0
            score = 0.5 * semantic + 0.5 * lexical
            if score <= 0:
                continue
            # 大社区略占优（覆盖更广），但不过度
            score *= 1.0 + 0.1 * math.log1p(comm.size)
            pseudo = Chunk(
                id=f"community::{comm.id}",
                text=comm.summary,
                doc_id=f"community-{comm.id}",
                title=f"社区 {comm.id}（{comm.size} 个实体）",
                order=comm.id,
                meta={"entities": comm.entities[:12], "n_chunks": len(comm.chunk_ids)},
            )
            scored.append(ScoredChunk(pseudo, score, "graph-global"))
        scored.sort(key=lambda s: (-s.score, s.chunk.id))
        return scored[:k]

    # -- 工具 ---------------------------------------------------------
    def stats(self) -> dict:
        return {
            "entities": len(self.entities),
            "edges": len(self.edges),
            "communities": len(self.communities),
            "avg_degree": round(2 * len(self.edges) / max(1, len(self.entities)), 2),
            "largest_community": max((c.size for c in self.communities), default=0),
        }

    def top_entities(self, n: int = 10) -> list[Entity]:
        return sorted(self.entities.values(), key=lambda e: (-e.degree, e.name))[:n]

    def to_mermaid(self, max_nodes: int = 40) -> str:
        keep = {e.name for e in self.top_entities(max_nodes)}
        lines = ["graph LR"]
        for e in self.top_entities(max_nodes):
            lines.append(f'    {self._nid(e.name)}["{e.name}<br/>({e.type})"]')
        for edge in sorted(self.edges, key=lambda x: -x.weight):
            if edge.source in keep and edge.target in keep:
                lines.append(
                    f"    {self._nid(edge.source)} -->|{edge.relation} {edge.weight:.0f}| {self._nid(edge.target)}"
                )
        return "\n".join(lines)

    @staticmethod
    def _nid(name: str) -> str:
        # 不用内置 hash()：它受 PYTHONHASHSEED 影响，导出的图每次都不一样
        digest = hashlib.blake2b(name.encode("utf-8"), digest_size=4).hexdigest()
        return "n" + digest

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "entities": [e.__dict__ for e in self.entities.values()],
                    "edges": [e.__dict__ for e in self.edges],
                    "communities": [c.__dict__ for c in self.communities],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
