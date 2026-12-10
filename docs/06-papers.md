# 06 · 阅读清单与选型速查

按「读的顺序」排列，每篇都标了它解决什么问题、对应本仓库哪个模块。

## 第一梯队：必读（构成 RAG 的骨架）

| 论文 | 年份 | 解决什么 | 对应模块 |
|---|---|---|---|
| Lewis et al. *Retrieval-Augmented Generation* | 2020 | RAG 的原始定义：检索器 + 生成器端到端 | `pipeline.ask_naive` |
| Karpukhin et al. *Dense Passage Retrieval* | 2020 | 双编码器稠密检索 + in-batch negatives | `embed.py` |
| Izacard & Grave *Fusion-in-Decoder* | 2021 | 多段落如何融合进生成器 | `generate.py` |
| Yao et al. *ReAct* | 2023 | 推理与工具调用交替 | `agent.ReActAgent` |
| Edge et al. *From Local to Global (GraphRAG)* | 2024 | 实体图 + 社区摘要 + 局部/全局检索 | `graph.py` |

## 第二梯队：自适应检索（「何时检索」这条线）

| 论文 | 年份 | 核心机制 | 本仓库对应 |
|---|---|---|---|
| Jiang et al. *FLARE* | 2023 | 低置信时主动检索，用生成的句子当查询 | `ScriptedAgent` 的补检索 |
| Asai et al. *Self-RAG* | 2024 | 反思令牌（Retrieve/ISREL/ISSUP/ISUSE） | 覆盖度自检 |
| Yan et al. *CRAG* | 2024 | 独立 T5 评估器 + 纠正/联网兜底 | `_rare_terms` 拒答 |
| Jeong et al. *Adaptive-RAG* | 2024 | 按问题复杂度选「不检索/单步/多步」 | `ScriptedAgent.route` |

## 第三梯队：图与结构化检索

| 论文 | 年份 | 核心机制 |
|---|---|---|
| Guo et al. *LightRAG* | 2024 | 双层关键词检索 + 增量更新，成本远低于 GraphRAG |
| Gutiérrez et al. *HippoRAG* | 2024 | 知识图谱 + Personalized PageRank 做单步多跳 |
| Trivedi et al. *IRCoT* | 2023 | 检索与思维链交替，用推理结论当查询 |
| Traag et al. *Leiden* | 2019 | 层次化社区发现（GraphRAG 用的就是它） |

## 第四梯队：评测与工程

| 论文 / 资料 | 年份 | 用途 |
|---|---|---|
| Es et al. *RAGAS* | 2023 | faithfulness / context precision / recall 等四指标 |
| Liu et al. *Lost in the Middle* | 2023 | 长上下文的位置偏差（U 形曲线） |
| Malkov & Yashunin *HNSW* | 2018 | 图索引，召回/延迟/内存的权衡 |
| Jégou et al. *Product Quantization* | 2011 | 向量压缩，亿级检索的内存解法 |
| Cormack et al. *RRF* | 2009 | 多路召回融合（本仓库 `store.rrf_fuse`） |

## 选型速查表

### 检索方式怎么选

| 场景 | 推荐 | 理由 |
|---|---|---|
| 单跳事实问答 | 混合检索 + 重排 | 便宜、够用，hit@k 能到 0.95+ |
| 专有名词/编号/代码 | **必须加 BM25** | 稠密向量对罕见 token 不敏感 |
| 多跳关联 | 图检索（局部）或 IRCoT | 需要跨块串联 |
| 全局概括 | 社区摘要（GraphRAG / LightRAG） | 向量 top-k 结构上做不到 |
| 问题类型混杂 | Agentic 路由 | 不同题型走不同路径 |
| 语料每天更新 | 向量库 + 增量更新；慎用全量图重建 | 图索引成本高 |

### 索引怎么选

| 规模 | 方案 | 备注 |
|---|---|---|
| < 10 万 | 暴力检索 / HNSW | 暴力检索在本仓库就是 `VectorStore`，够用 |
| 10 万 ~ 1000 万 | HNSW | 内存换延迟 |
| > 1000 万 / 内存敏感 | IVF-PQ / HNSW + 量化 | 有损，需测召回率 |
| 需要元数据过滤 | pgvector / Qdrant / Milvus | 先过滤再检索，避免后过滤丢召回 |

### 分块怎么选

| 文档类型 | 策略 |
|---|---|
| 结构化文档（Markdown/HTML） | 按标题切，保留父子结构（本仓库做法） |
| 对话/日志 | 按时间窗 + 语义边界 |
| 表格/代码 | 不要跨行切，整表/整函数为一块 |
| 法律/合同 | 按条款切，必须保留条款号 |

**通用原则**：先按结构切，再在结构内按句子边界滑窗；重叠 10%~20%；
最终块大小必须用评测集验证，不能拍脑袋。

## 论文读法建议

1. **先读摘要 + 实验表格**，搞清楚「它在哪个数据集上赢了多少」，再决定要不要读方法。
2. **只读你当前阶段需要的**。Naive 阶段读 GraphRAG 会看不懂「为什么需要社区摘要」——
   因为你还没遇到那个失败案例。
3. **读完立刻在本仓库改代码验证**。比如读完 Self-RAG，把 `ScriptedAgent` 的
   覆盖度阈值从 0.6 改成 0.4/0.8，看 `eval` 怎么动——比读三遍论文有用。
4. **每篇论文都问三个问题**：它假设了什么？假设什么时候失效？代价是什么？

## 不在本仓库范围内但值得知道

- **多模态 RAG**：图片/表格/PDF 版式解析（ColPali、LayoutLM）
- **RAG vs 长上下文**：上下文窗口到 1M 后 RAG 还有没有价值（答案：有，成本 + 溯源）
- **RAG vs 微调**：知识型用 RAG，风格/格式型用微调，二者可叠加
- **GraphRAG 的替代**：RAPTOR（层次聚类摘要树）、MemoRAG（记忆式检索）
