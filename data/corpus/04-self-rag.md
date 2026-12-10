# Self-RAG：让模型自己决定要不要检索

## 动机
固定 top-k 检索有两个毛病：简单问题检索是浪费，复杂问题检索一次不够；而且模型无法判断检索到的段落到底相不相关。Self-RAG 由 Asai 等人提出（ICLR 2024），核心是让模型生成「反思令牌（reflection tokens）」，在生成过程中自我评判。

## 四类反思令牌
- Retrieve：是否需要检索（Yes / No / Continue）。
- ISREL：检索到的段落与问题是否相关（Relevant / Irrelevant）。
- ISSUP：段落是否支持当前要生成的陈述（Fully / Partially / No support）。
- ISUSE：最终回答整体是否有用（1-5 分）。

## 训练与推理
先用 GPT-4 标注这些令牌，蒸馏出一个 critic 模型；再用 critic 生成的令牌数据训练生成器，使生成器自己能输出反思令牌。推理时通过阈值控制：Retrieve 令牌概率高才去检索；ISREL 判定不相关就丢弃该段落；ISSUP 判定无支持就重新生成。

## 意义
Self-RAG 把「检索」从流水线的前置步骤变成了生成过程的一部分，是自适应检索（adaptive retrieval）的代表作。它与 FLARE 的「低置信时主动检索」、Adaptive-RAG 的「按问题复杂度选策略」属于同一思想谱系：**检索的时机和次数应该由模型判断，而不是写死**。
