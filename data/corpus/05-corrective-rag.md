# CRAG：纠正式检索增强

## 核心问题
如果检索结果本身就是错的，生成器再强也只会「自信地胡说」。CRAG（Corrective Retrieval Augmented Generation）由 Shi-Qi Yan 等人于 2024 年提出，思路是先评估检索质量，再决定怎么纠正。

## 三段式流程
1. 检索评估器：一个轻量 T5 模型给「问题-段落」对打相关性分，把结果分为 Correct（正确）、Incorrect（错误）、Ambiguous（模糊）三档。
2. 纠正动作：
   - Correct：对段落做 decompose-then-recompose，切成知识条（strips），过滤无关句子后重组成精炼上下文。
   - Incorrect：丢弃检索结果，改为联网搜索（web search）补充。
   - Ambiguous：两者结合，既用内部知识也用外部搜索。
3. 生成：用纠正后的上下文生成答案。

## 工程价值
CRAG 的评估器很小（T5-large 量级），可以插在任意 RAG 系统前面，属于「即插即用」的模块化设计。它把「检索质量评估」显式化：与其盲目增大 top-k，不如先判断这一批结果值不值得用。

## 与 Self-RAG 的区别
Self-RAG 把评估能力内化进生成器（同一模型输出反思令牌），CRAG 把评估外置成独立小模型 + 外部搜索工具。前者耦合紧、推理成本低；后者模块化、可替换检索源，更像工程方案。
