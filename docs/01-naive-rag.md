# 01 · Naive RAG：最小可用闭环

## 它到底是什么

```
文档 → 分块 → 向量化 → 建索引
问题 → 向量化 → top-k 检索 → 拼 prompt → LLM 生成
```

RAG 论文（Lewis et al., 2020）的原始形态比这复杂（RAG-Sequence / RAG-Token、端到端微调检索器），
但工程上 90% 的系统就是上面这条链。理解它的**每一个失败点**，比记住论文细节更有用。

## 对应代码

| 环节 | 文件 | 关键函数 |
|---|---|---|
| 分块 | `rag/chunk.py` | `chunk_section` → `chunk_sentence` → `build_chunks` |
| 向量化 | `rag/embed.py` | `HashEmbedder.encode_one` |
| 索引/检索 | `rag/store.py` | `VectorStore.search`（余弦 + argpartition） |
| 拼 prompt | `rag/generate.py` | `build_context_block` / `build_prompt` |
| 生成 | `rag/generate.py` | `answer_question` |
| 串起来 | `rag/pipeline.py` | `KnowledgeBase.ask_naive` |

## 三个必须亲手验证的点

### 1. 分块是隐形的超参数

`chunk_size=320, overlap=60` 是默认值。改它，看 `eval` 的 `hit@k` 和 `kw` 怎么变：

```bash
RAG_CHUNK_SIZE=160 .venv/bin/python cli.py eval --stages naive
```

实测（gemini 向量，28 题）：

```
chunk=160   hit@k 1.000  mrr 1.000  ndcg 0.974  kw 0.571
chunk=320   hit@k 1.000  mrr 1.000  ndcg 0.991  kw 0.532
chunk=800   hit@k 1.000  mrr 1.000  ndcg 0.991  kw 0.532   ← 本文档每节都不到 800 字，等价于 320
```

- 块太小 → 检索命中率不变但排序略乱（ndcg 0.991 → 0.974），答案碎片化
- 块太大 → 一个块混多个主题，向量被稀释，检索精度下降
- 注意：本语料「按章节切 + 句子滑窗」，所以 800 不会真的产生 800 字的块
- 本仓库用「章节 = 父块，句子对齐窗口 = 子块」，第 2 阶段的 small-to-big 会用到这个结构

### 2. 向量只是「相似度函数」，不是「理解」

`stages/s1_naive.py` 会打印：

```
哈希向量：  cos('检索增强生成', 'RAG') = +0.000   ← 字面不重合就是 0
gemini：    cos('检索增强生成', 'RAG') = +0.758   ← 语义相近
```

哈希向量只有**字面相似度**，真语义模型才有「意思相近」。这不是「实现偷懒」，
而是故意留出的对比位：**向量质量决定了语义召回的天花板**。

天花板有多高？同一个仓库换向量后：

```
                  hash            gemini
naive hit@k      0.870     →      1.000
naive mrr        0.616     →      1.000
```

单跳检索直接打满。这意味着**在强向量模型下，「更好的检索」这件事本身可能已经不是瓶颈了**——
详见 `docs/07-embedding.md`。

### 3. 答案错了，先分清是哪一层的锅

这是 RAG 调试的第一原则：

```python
ans = kb.ask_naive(q)
print([c.doc_id for c in ans.contexts])   # 检索层：gold 文档在不在？
print(ans.text)                            # 生成层：答案有没有用上上下文？
```

- gold 文档不在 contexts 里 → **检索层问题**（分块/向量/查询写法）
- gold 在 contexts 里但答案错 → **生成层问题**（prompt/模型/上下文太长）
- 两者都对但答案还是错 → 评测集本身有问题（gold 标错了）

## 常见失败案例（本仓库语料里真实存在）

| 现象 | 例子 | 根因 |
|---|---|---|
| 专有名词查不到 | "HippoRAG 用什么算法" 召回 06-graphrag | 哈希向量对缩写不敏感；需要稀疏检索 |
| 口语化问题查不到 | "资料太长切不动怎么办" 召回 Flare | 查询和文档用词不一致；需要查询改写或语义向量 |
| 全局问题答不了 | "整体分成哪几个方向" 全是片段 | top-k 结构上无法产生全局视角 |
| 跨文档问题只答一半 | "Self-RAG 和 FLARE 的关系" 只召回一篇 | 单次检索 + 单一向量空间 |

后两个案例正是第 3、4 阶段存在的理由。

## 自测题

1. `VectorStore.search` 里为什么用 `argpartition` 而不是全排序？（复杂度）
2. 为什么 `HashEmbedder` 要用 `blake2b` 而不是 Python 内置 `hash()`？（`PYTHONHASHSEED`）
3. 余弦相似度前为什么必须做 L2 归一化？
4. 如果把 `top_k` 从 5 调到 20，`hit@k` 和 `kw` 分别会怎么变？为什么 `kw` 可能反而下降？
5. 写出「检索错」和「生成错」各一条可自动检测的信号。

## 延伸

- Lewis et al., 2020, *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*
- Karpukhin et al., 2020, *Dense Passage Retrieval*（本仓库 `data/corpus/02-dpr.md`）
- 工程上第一件事：**建评测集**，见 `docs/05-evaluation.md`
