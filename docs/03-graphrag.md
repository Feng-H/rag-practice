# 03 · GraphRAG：当答案不在任何一个块里

## 两类向量检索答不了的问题

| 类型 | 例子 | 为什么 top-k 不行 |
|---|---|---|
| **多跳** | "Self-RAG 的反思令牌思想，和哪篇工作一脉相承？" | 答案需要 A→B 的关联，A 和 B 不在同一块 |
| **全局** | "这批资料整体可以分成哪几个方向？" | 答案不在任何块里，是所有块的上位概括 |

GraphRAG（Edge et al., Microsoft, 2024）的答案是：**把语料变成图，再给图加一层「社区摘要」**。

## 索引管线

```
chunk ──LLM 抽取──→ 实体 + 关系 ──建图──→ 图 ──社区发现──→ 社区 ──LLM 摘要──→ 社区摘要
```

对应代码 `rag/graph.py`：

| 步骤 | 实现 | 说明 |
|---|---|---|
| 抽取 | `RuleExtractor` / `LLMExtractor` | 无 LLM 时降级为「词频 + 类型规则 + 同句共现」 |
| 重加权 | `GraphIndex._reweight_edges` | **PMI + 每节点 top-k 剪枝**，否则图会塌成一个巨无霸社区 |
| 社区发现 | `_detect_communities` | 加权标签传播（LPA）替代 Leiden，20 行实现 |
| 社区摘要 | `_summarize_communities` | 有 LLM 用 LLM；否则取「中心度最高的句子」 |
| 局部检索 | `local_search` | 实体链接 → 2 跳 BFS → 按 `衰减^跳数 × 边权 × 具体度` 打分 |
| 全局检索 | `global_search` | 问题 ↔ 社区摘要（向量 + 字面混合），选 top-5 社区 |

## 两个非显然的实现细节

### 细节 1：共现图必须重加权，否则社区发现失效

第一次实现的输出是：

```
entities=120  edges=1735  communities=1  largest=120
```

**全部 120 个实体塌成一个社区**。原因：共现图的度分布极不均匀，「检索」出现在 39 个块里，
它和几乎所有实体都相连，标签传播一轮就全图同化。

修正两步（`_reweight_edges`）：

```
PMI(i,j) = log( (w_ij × W_total) / (freq_i × freq_j) )
```

只保留 PMI > 0 的边（一起出现得比随机更频繁），再对每个节点只保留最强的 6 条边：

```
entities=200  edges=575  communities=28  largest=18
```

社区数量从 1 变成 28，这才是可用的图。

### 细节 2：实体链接要做「具体度」归一化

`local_search` 的种子权重是：

```
specificity(name) = 1 / (1 + log(1 + degree))
```

不加这个，「检索」这类枢纽实体会把它的 39 个 chunk 全顶到前面，淹没 `leiden`、`ppr`
这些真正有区分度的实体。**这和 HippoRAG 用 Personalized PageRank 做度数归一化是同一个道理。**

顺带还加了一道门槛：`specificity < 0.3` 的实体直接不当种子。

## 局部 vs 全局：两种查询模式

```
问题："HippoRAG 用什么算法在图上做多跳传播？"
  → local search：匹配到 hipporag / ppr → 邻域扩展 → 08-hipporag 的原文块
  → 轨迹：local search：局部 3 / 社区 2 / 向量 10 → 融合 5

问题："这批资料整体上可以分成哪几个技术方向？"
  → global search：匹配社区摘要 → 5 个社区各给一段主题概述
  → 轨迹：global search：局部 5 / 社区 5 / 向量 10 → 融合 5
```

`KnowledgeBase.ask_graph` 用关键词判断走哪种模式（`GLOBAL_HINTS`），
有 LLM 时这个判断交给 agent 做（第 4 阶段）。

## 实测对比

```
问题：这批资料整体上可以分成哪几个技术方向？

[naive]   - 全局问题：这批资料整体在讲什么主题、有哪些阵营、趋势如何 → 没有任何单个块包含答案。[1]
          局限在于：检索只做一次、段落按定长切分...[2] 向量 top-k 检索的隐含假设是...
          ← 全是「关于全局问题的讨论」，不是答案本身

[graph]   围绕「augmented、generation、retrieval、search、主题」：- Local Search（局部搜索）...
          围绕「agentic、crag、flare、large、rag」：Self-RAG 把评估能力内化进生成器...
          围绕「chunk、llm、成本、抽取、指标」：索引阶段要为每个 chunk 调用 LLM 抽取...
          ← 5 个社区的主题级概述，这才是「整体」该有的样子
```

指标上（哈希向量）：全局题型 `kw` 从 naive 的 0.56 升到 graph 的 0.67。
换成 gemini-embedding-2 后，graph 在全局题的 `kw` 反而不如 naive（0.56 vs 0.67）——
因为强向量让 naive 也能直接召回「讨论全局问题」的那篇文档。
**这提醒你：图的优势依赖「语料规模 > 单次召回能力」这个前提。**

## 成本与工程现实

| 项 | GraphRAG | 向量索引 |
|---|---|---|
| 建索引 | 每块 1 次 LLM 抽取 + 每社区 1 次摘要 | 每块 1 次 embedding |
| 更新 | 图要增量合并/重建社区 | 追加向量即可 |
| 查询 | 局部：图遍历；全局：多次 LLM map-reduce | 一次向量检索 |
| 适用 | 多跳、全局、关系型问题 | 单跳事实型问题 |

这就是 LightRAG 的动机：用「双层关键词检索 + 增量更新」把成本压下来。

## 自测题

1. 为什么用 PMI 而不是原始共现次数当边权？（提示：高频词的随机共现）
2. 标签传播（LPA）和 Leiden 的本质差别是什么？LPA 会有什么病态结果？
3. 社区摘要如果只用「中心度最高的句子」，会漏掉什么信息？
4. 全局检索为什么必须对社区摘要做向量化，而不能只用关键词匹配？
5. 如果语料每天新增 100 篇，你的图更新策略是什么？社区要不要重算？

## 延伸

- Edge et al., 2024, *From Local to Global: A Graph RAG Approach to Query-Focused Summarization*
- Guo et al., 2024, *LightRAG: Simple and Fast Retrieval-Augmented Generation*
- Gutiérrez et al., 2024, *HippoRAG: Neurobiologically Inspired Long-Term Memory for LLMs*
- Traag et al., 2019, *From Louvain to Leiden*（社区发现算法本身）
- 本仓库 `data/corpus/06-graphrag.md`、`07-lightrag.md`、`08-hipporag.md`
