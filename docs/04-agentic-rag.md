# 04 · Agentic RAG：把检索变成工具，把控制流交给模型

## 分水岭在哪

```
Advanced RAG：改写 → 检索 → 重排 → 生成         （路径写死）
Agentic RAG ：模型自己决定 何时检索 / 检索什么 / 够不够 / 要不要拒答
```

代码对照 `rag/agent.py`：

| 概念 | 实现 |
|---|---|
| 工具集 | `Toolbelt`：`search_knowledge` / `graph_local` / `graph_global` / `list_entities` |
| 工具契约 | `Tool.fn(query) -> (给模型看的文本, 给生成用的上下文)` |
| ReAct 循环 | `ReActAgent.answer`：Thought → Action → Observation → … → Final Answer |
| 规则控制器 | `ScriptedAgent`：路由 + 覆盖度自检 + 补检索（无 LLM 时的替身） |
| 轨迹 | `AgentTrace`：每步 phase/thought/action/observation，可审计 |

**关键设计**：两种控制器共享同一套 `Toolbelt`。这样「控制流」和「工具能力」是正交的，
可以单独替换、单独评测。

## 1. 路由（Adaptive-RAG 的简化版）

```python
if 闲聊:            → no_retrieval
elif 全局类关键词:   → graph_global      # 整体/总结/趋势/主线
elif 多跳类关键词:   → graph_local       # 关系/谁提出/一脉相承
else:              → search_knowledge  # 默认混合检索
```

实测轨迹：

```
[多跳型] Self-RAG 的反思令牌思想，和哪篇工作的主动检索思路一脉相承？
  01. [route] 问题类型 → graph_local
  02. [act]   图邻域：命中 04-self-rag + 11-flare
  03. [act]   search_knowledge 补充原文细节
  04. [check] 覆盖度 0.58 → 不足
  05. [rewrite] 补检索：模型 判断 生成 flare 复杂 过程
  06. [check] 覆盖度 0.75 → 通过
```

注意第 03 步：**图给关联，向量给原文细节**。真实 agent 也会这么做——工具是互补的，不是互斥的。

## 2. 自检（Self-RAG 的 ISREL 简化版）

```python
coverage = |查询实词 ∩ 上下文实词| / |查询实词|
if coverage < 0.6: 换关键词补检索（最多 2 轮）
```

这是最廉价的相关性信号，不需要 LLM。Self-RAG 用训练出来的反思令牌做同一件事，
CRAG 用独立的 T5 评估器做同一件事——**三者是同一思想的不同成本档位**：

| 方案 | 成本 | 精度 | 是否需要训练 |
|---|---|---|---|
| 词覆盖度（本仓库） | ~0 | 低（同义词会误判） | 否 |
| CRAG 的 T5 评估器 | 一次小模型前向 | 中 | 需要标注 |
| Self-RAG 反思令牌 | 与生成同一次前向 | 高 | 需要 critic 蒸馏 |

## 3. 拒答

`rag/generate.py:_rare_terms` 用词性做闸门：

- 中文只保留 **3 字以上的名词**（阿里巴巴、知识图谱）
- 英文/数字 token 直接保留（Qwen、GPT-4）
- 成语/短语（一脉相承、切不动）被词性过滤掉

如果这些「专有名词」一个都没出现在上下文里 → 直接拒答。

实测：

```
[不可答] 阿里巴巴的 Qwen 模型在这批资料里的召回率是多少？
  答案：资料中未提及相关信息。   ← abstain = 1.0
```

反面案例（早期版本没有词性闸门）：

```
问题：资料太长切不动的时候该怎么处理？
答案：资料中未提及相关信息。   ← 因为「太长切」不在语料词表里，误判为缺失实体
```

**拒答规则过严比过松更危险**：用户问了个正常问题却被拒，体验直接崩。

## 4. 有 LLM 时的 ReAct

```python
out = llm.complete(prompt_with_tools)
# 解析 "Action: search_knowledge" / "Action Input: ..." → 执行 → 拼 Observation
# 直到 "Final Answer:" 或达到 MAX_STEPS=5
```

设计要点：
- **最大步数**：`MAX_STEPS = 5`，防死循环
- **工具白名单**：不在 `registry()` 里的工具名直接拒绝
- **失败兜底**：LLM 报错时降级为抽取式，不让整个流程崩
- **上下文累积**：`merge_contexts` 按 chunk id 去重，保留检索顺序

## 5. Agentic 的真实收益与代价

| 收益 | 代价 |
|---|---|
| 不同问题走不同路径（路由） | 延迟不确定（1~N 次检索 + N 次 LLM） |
| 信息不足时自动补检索 | token 成本不确定 |
| 可拒答、可放弃检索 | 错误沿轨迹累积 |
| 轨迹可审计、可回放 | 需要可观测性基础设施（日志、trace、预算） |

本仓库实测：agentic 的 `hit@k` 和 advanced 持平，但**多了一次可解释的决策过程**。
（哈希向量：0.957 / 0.721；gemini：1.000 / 0.935 —— 检索饱和后 agent 的分数优势消失，
它买到的只有可控性。）
分数不是 agent 的价值所在，**可控性和可维护性**才是。

## 自测题

1. ReAct 和 IRCoT 都是多轮检索，行动空间有什么区别？哪个更省 token？
2. 覆盖度自检在什么情况下会误判？（提示：同义词、代词、否定）
3. 如果 agent 第 3 步检索错了，第 4 步还有机会纠正吗？怎么设计纠错机制？
4. 怎么给 agent 设预算？（提示：最大步数、最大 token、最大延迟，超限时降级到什么？）
5. 为什么要把「给模型看的文本」和「给生成用的上下文」分开返回？

## 延伸

- Yao et al., 2023, *ReAct: Synergizing Reasoning and Acting in Language Models*
- Asai et al., 2024, *Self-RAG: Learning to Retrieve, Generate and Critique*
- Yan et al., 2024, *Corrective Retrieval Augmented Generation (CRAG)*
- Jeong et al., 2024, *Adaptive-RAG*
- Trivedi et al., 2023, *IRCoT: Interleaving Retrieval with Chain-of-Thought*
- 本仓库 `data/corpus/09-react.md` ~ `12-adaptive-rag.md`
