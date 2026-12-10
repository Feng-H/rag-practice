# rag-practice：从 Naive RAG 到 GraphRAG 到 Agentic RAG

一套**能跑、能改、能量化对比**的 RAG 学习仓库。15 篇中文语料、65 个 chunk、18 道评测题，
四个阶段共用同一份语料和同一套指标，因此你能看清「加了什么组件 → 哪个指标动了」。

```
Naive RAG  →  Advanced RAG  →  GraphRAG  →  Agentic RAG
向量top-k      混合+重排+改写    图+社区摘要    工具化+多轮+自检
```

## 30 秒上手

```bash
python3 -m venv .venv && .venv/bin/pip install numpy jieba

.venv/bin/python cli.py info                                  # 看语料和索引
.venv/bin/python cli.py ask "GraphRAG 用什么算法做社区发现？" --stage graph --trace
.venv/bin/python cli.py eval                                  # 四阶段横向对比
.venv/bin/python cli.py ablate                                # 单组件消融

.venv/bin/python stages/s1_naive.py     # 逐阶段教学脚本
.venv/bin/python stages/s2_advanced.py
.venv/bin/python stages/s3_graph.py
.venv/bin/python stages/s4_agentic.py
```

**不需要 API Key**：默认走「哈希向量 + 抽取式回答」的离线模式，整条流水线可验证。
想要真正的语义向量和自然语言生成，复制 `.env.example` 为 `.env` 填上任意 OpenAI 兼容端点即可：

```bash
cp .env.example .env
# RAG_BASE_URL=https://api.deepseek.com/v1
# RAG_MODEL=deepseek-chat
# RAG_API_KEY=sk-...
# 想要真语义向量（约 100MB 模型，CPU 可跑）：
# .venv/bin/pip install fastembed  &&  RAG_EMBED_BACKEND=fastembed
```

## 当前基线（离线模式，18 题，k=5）

```
阶段              hit@k      mrr   ndcg@k       kw     cite  abstain
naive           0.867    0.511    0.551    0.314    0.406    1.000
advanced        0.933    0.728    0.723    0.461    0.496    1.000
graph           0.933    0.750    0.702    0.451    0.476    1.000
agentic         0.933    0.711    0.721    0.451    0.479    1.000
```

按题型拆开，才能看出每个阶段的真实价值：

```
阶段              single        multi         global
naive        0.80/0.22      1.00/0.50      -/0.33
advanced     0.90/0.32      1.00/0.80      -/0.33
graph        0.90/0.32      1.00/0.70      -/0.50
agentic      0.90/0.32      1.00/0.70      -/0.50
```

读法：
- **Advanced** 主要赢在排序（MRR 0.511 → 0.728）：混合检索 + 重排让「对的块排得更前」。
- **Graph** 主要赢在**全局问题**（0.33 → 0.50）：社区摘要能回答「整体讲了什么」，这是向量 top-k 的结构性盲区。
- **Agentic** 的价值不在分数，而在**可控性**：路由、多轮补检索、拒答、可审计轨迹。
- 所有阶段 abstain=1.0，说明拒答逻辑独立于检索策略——它属于生成层的约束，不是检索层的产物。

> 这些数字是**离线降级模式**（哈希向量 + 抽取式答案）下的结果，用于横向比较，不代表生产水平。
> 接上真 LLM 后 `kw` 会明显上升，但相对排序关系基本不变。

## 学习路线

| 阶段 | 要解决的问题 | 新增组件 | 代码 | 验收标准 |
|---|---|---|---|---|
| **1 Naive** | 让模型能引用外部知识 | 分块、向量化、top-k、prompt 拼装 | `rag/chunk.py` `rag/store.py` `rag/generate.py` | 能说清「答案错了是检索错还是生成错」 |
| **2 Advanced** | 检索不准、排序不好、上下文太碎 | BM25 混合、RRF、重排、查询改写、small-to-big | `rag/retrieve.py` | MRR 明显上升；能解释每个组件的边际收益 |
| **3 Graph** | 多跳关联、全局概括 | 实体/关系抽取、社区发现、社区摘要、局部/全局检索 | `rag/graph.py` | 多跳题两个文档同时进上下文；全局题能给出主题级回答 |
| **4 Agentic** | 检索几次、检索什么、够不够 | 工具化、路由、ReAct 循环、覆盖度自检、拒答 | `rag/agent.py` | 不同题型走不同工具；轨迹可审计；不可答题拒答 |

配套阅读：[`docs/00-roadmap.md`](docs/00-roadmap.md) 有完整演进逻辑，
`docs/01` ~ `docs/05` 是每阶段的原理 + 代码对照 + 实验 + 自测题。

## 目录

```
rag/
  config.py    配置（.env / 环境变量）
  llm.py       LLM 抽象：OpenAI 兼容端点 + 离线降级
  embed.py     向量后端：哈希 / fastembed / OpenAI
  chunk.py     分块：定长 / 句子对齐 / 章节父子结构
  store.py     向量库 + BM25 + RRF 融合
  retrieve.py  稠密/稀疏/混合检索、重排、查询改写、问题分解、small-to-big
  generate.py  带引用的生成 + 抽取式兜底 + 拒答
  graph.py     实体图、PMI 重加权、社区发现、社区摘要、局部/全局检索
  agent.py     工具集、ReAct、规则路由 agent、覆盖度自检
  evaluate.py  recall@k / MRR / nDCG / 关键词覆盖 / 引用命中 / 拒答
  pipeline.py  四阶段统一入口（同一份语料，公平对比）
stages/        四个教学脚本，逐步打印中间产物
data/corpus/   15 篇 RAG 技术笔记（语料本身就是学习材料）
data/eval/     18 道评测题（单跳 / 多跳 / 全局 / 不可答）
```

## 建议的 7 天节奏

| 天 | 做什么 | 产出 |
|---|---|---|
| 1 | 读 `docs/00`，跑 `s1_naive.py`，改 `chunk_size` 从 160 到 800，看 `eval` 怎么动 | 一段「分块对召回的影响」的笔记 |
| 2 | 读 `docs/01`，手写一遍 20 行 BM25，对比稠密检索的胜负场景 | 两种检索的失败样例各 3 条 |
| 3 | 跑 `ablate`，逐个开关注释掉组件，记录每个组件的边际收益 | 一张消融表 |
| 4 | 读 `docs/03`，跑 `s3_graph.py`，改 `top_k`（每节点保留边数）和社区算法 | 社区数与效果的关系曲线 |
| 5 | 读 `docs/04`，跑 `s4_agentic.py`，给 agent 加一个新工具（如 `read_doc(doc_id)`） | 新工具的调用轨迹 |
| 6 | 读 `docs/05`，自己加 5 道评测题（含 1 道不可答），重跑全量对比 | 扩充后的评测集 |
| 7 | 接真 LLM（`fastembed` + 任一模型），对比离线/在线差异 | 两套指标对照表 |

## 三个容易踩的坑

1. **只调 top-k 不建评测集**。没有评测集，所有「感觉变好了」都是幻觉。先花半天做 30 道题。
2. **把 chunk 切得太碎**。检索命中率高但答案碎片化，模型拼不起来；优先「结构优先 + 父子块」。
3. **没有拒答能力**。语料外的问题会得到自信的胡编，这比答不出更伤。

## 下一步可以自己加的东西

- 真 reranker（`bge-reranker-base` cross-encoder）替换 `LexicalReranker`
- 用 `fastembed` 或 OpenAI embedding 替换哈希向量
- HNSW / IVF 索引替换暴力检索（见 `docs/06-papers.md`）
- RAGAS 四指标（faithfulness / context precision / recall）接进来
- 把 `RuleExtractor` 换成 LLM 抽取，对比图的质量
