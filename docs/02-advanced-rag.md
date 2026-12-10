# 02 · Advanced RAG：把每个环节都换成更强的组件

Naive RAG 的瓶颈不在「有没有检索」，而在**召回不全、排序不准、上下文太碎**。
Advanced RAG 的工程共识是：**宽召回 + 严精排 + 结构化上下文**。

## 组件清单与对应代码

| 组件 | 解决什么 | 代码位置 |
|---|---|---|
| BM25 稀疏检索 | 专有名词、编号、罕见术语查不到 | `store.BM25Index` |
| RRF 融合 | 稠密/稀疏分数量纲不可比 | `store.rrf_fuse` |
| 重排 | top-k 里对的有但排太后 | `retrieve.LexicalReranker` |
| 查询改写 | 口语化问题与文档用词不一致 | `retrieve.MultiQueryExpander` |
| 问题分解 | 复合问题一次检索覆盖不到 | `retrieve.QueryDecomposer` |
| small-to-big | 子块检索准但上下文不全 | `retrieve.ParentExpander` |

## 1. 混合检索：为什么必须两路

- 稠密（向量）：`检索器` ≈ `retriever` ≈ `召回模块` —— 语义相近就命中
- 稀疏（BM25）：`Leiden`、`HNSW`、`T5-large` —— 字面精确匹配，专名几乎必中

本仓库实测（`stages/s2_advanced.py`）：

```
问题：Leiden 算法在 GraphRAG 里做什么？
[稠密] 07-lightrag(0.26) | 08-hipporag(0.24) | 07-lightrag(0.20) | ... | 06-graphrag(0.17)
[稀疏] 06-graphrag(6.90) | 01-rag-origin(4.33) | 06-graphrag(4.25) | ...
[融合] 06-graphrag 排到第一
```

**BM25 一个人就把正确答案顶到第一**。稠密检索反而被「算法/检索/图」这些泛词带偏。

## 2. RRF：为什么用名次不用分数

```
score(d) = Σ w_i / (k + rank_i(d))     k 常取 60
```

- BM25 分数无上界（本例 6.9），余弦在 [0,1]，直接相加等于让 BM25 独裁
- 归一化（min-max / z-score）对异常值敏感，且两路分布形状不同
- 名次是**序数**，跨路可比；`k=60` 让头部名次的差异不被过度放大

实现见 `rag/store.py:rrf_fuse`，支持 `weights`：全局问题给社区摘要更高权重。

## 3. 重排：两段式的第二段

```
召回 20 条（宽） → 重排取 5 条（严） → 生成
```

生产用 cross-encoder（`bge-reranker`）：把「问题+段落」拼一起过一遍模型，逐对打分。
本仓库的 `LexicalReranker` 是它的可解释替身：

```
final = (0.65 × 查询词覆盖率 + 0.35 × 字符 bigram Jaccard) × 长度微调
```

**注意长度项只能当系数，不能当基础分**——否则任何 240 字左右的块都能白拿 0.2 分，
重排就退化成「按长度排序」。这个坑在 `rag/retrieve.py` 的注释里标出来了。

实测：`+rerank` 让 MRR 从 0.711 升到 0.728，nDCG 从 0.669 升到 0.723。
**重排是性价比最高的单个改动。**

## 4. 查询改写：两种实现

| 有 LLM | 无 LLM |
|---|---|
| 让模型生成 3 个不同表述的子查询 | 伪相关反馈（Rocchio 思路）：从初检 top-5 里挖高权重词，拼成新查询 |

伪相关反馈的实测输出：

```
原查询：Leiden 算法在 GraphRAG 里做什么？
扩展：  检索 权重 知识 结构 rag 一次
```

**这个扩展其实是有害的**（`+multiquery` 让 hit@k 从 0.933 掉到 0.867）。
原因：哈希向量下，扩展词只是引入噪声。这正好说明一个反直觉的事实：

> 查询改写不是免费的午餐。没有语义向量/LLM 时，PRF 往往负收益。

代码里用 `weights = [1.0] + [0.5] * (n-1)` 压制扩展查询的权重，才把损失拉回来。

## 5. small-to-big：检索用小块，生成用大块

```
子块（句子对齐，320 字）→ 检索精度高
父块（整节，~800 字）  → 喂给 LLM 上下文完整
```

`ParentExpander.expand()` 把命中的子块替换成同 parent 的合并文本。
代价：上下文变长，可能引入噪声，需要配合 `max_chars` 截断。

## 消融实验：每个组件值多少

```bash
.venv/bin/python cli.py ablate
```

```
阶段                      hit@k      mrr   ndcg@k       kw     cite
dense-only(naive)       0.867    0.511    0.551    0.314    0.406
hybrid                  0.933    0.711    0.669    0.422    0.443
+multiquery             0.867    0.644    0.664    0.412    0.432   ← 负收益
+rerank                 0.933    0.728    0.723    0.461    0.496   ← 最大收益
+parent(small2big)      0.933    0.711    0.669    0.422    0.443
advanced(all)           0.933    0.728    0.723    0.461    0.496
```

结论：
1. **hybrid 是基础**（hit@k +0.066）
2. **rerank 是增益最大的单点**（MRR +0.017, nDCG +0.054）
3. **PRF 改写在本设置下是负收益** —— 这类结论只有做消融才知道

## 分块实验（用第 1 阶段的语料）

```bash
RAG_CHUNK_SIZE=160 .venv/bin/python cli.py eval --stages naive
# naive  hit@k 0.933  mrr 0.528  kw 0.373

RAG_CHUNK_SIZE=800 .venv/bin/python cli.py eval --stages naive
# naive  hit@k 0.867  mrr 0.511  kw 0.314
```

小块检索更准（0.867 → 0.933）。但注意：这是**离线抽取式生成**下的结论，
真实 LLM 对碎片上下文更敏感，最优块大小会右移。**任何分块结论都必须绑定生成模型。**

## 自测题

1. RRF 的 `k` 取 1 和取 1000，融合结果有什么差别？
2. 为什么重排只能救回「召回列表里已有的」，救不回「召回漏掉的」？
3. small-to-big 的父块如果跨了主题（一节讲两件事），会引入什么问题？
4. 查询改写、问题分解、HyDE 三者的输入输出分别是什么？能组合吗？
5. 如果 `hit@5=0.95` 但 `ndcg@5=0.5`，说明什么？该加什么组件？

## 延伸

- Cormack et al., 2009, *Reciprocal Rank Fusion*
- Nogueira & Cho, 2019, *Passage Re-ranking with BERT*
- Gao et al., 2022, *Precise Zero-Shot Dense Retrieval (HyDE)*
- 本仓库 `data/corpus/14-rag-engineering.md`、`15-vector-index.md`
