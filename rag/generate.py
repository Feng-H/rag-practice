"""生成层：把检索到的上下文拼成提示词，产出带引用的答案。

两个路径：
- LLM 路径   ：标准 RAG prompt，要求只用给定资料、标注 [n] 引用
- 抽取式兜底：无 Key 时按查询词覆盖度选句，保证整条流水线可验证

抽取式兜底不是"假 RAG"，它对应真实场景里的 extractive QA（如早期的
DrQA / BERT-SQuAD 方案），也能用来判断「答案没生成好」到底是检索的锅还是生成的锅。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .chunk import Chunk, split_sentences
from .llm import BaseLLM
from .store import tokenize

SYSTEM_PROMPT = """你是一个严谨的知识库问答助手。规则：
1. 只能依据【资料】回答，不得使用资料外的常识编造。
2. 每个关键结论后用 [编号] 标注来源，编号对应资料序号。
3. 若资料不足以回答，直接说"资料中未提及"，并说明缺什么。
4. 回答用中文，先给结论，再给 1-3 句依据。"""

NO_ANSWER = "资料中未提及相关信息。"

# 拒答判定时不算「实体」的词：疑问词、指代词。否则「分成/哪几个」这种词
# 也会被当成「语料里没有的实体」，把合法的全局问题误判成不可答。
QUESTION_WORDS = set(
    """哪几 哪几个 哪些 哪种 什么 怎么 如何 多少 几个 是否 为什么 这批 这些 那些 那种
    整体 大概 主要 分别 区别 不同 做法 做法 情况 方向 主线 演进 趋势 主题 总结 概括""".split()
)


def _rare_terms(question: str, known_terms: set[str]) -> list[str]:
    """问题里「语料词表之外、且看起来像专有名词」的词。

    用词性做一道闸门：中文只保留 3 字以上的名词（阿里巴巴、知识图谱），
    英文/数字 token 直接保留（Qwen、GPT-4）。这样「一脉相承」「切不动」这类
    成语/短语不会被误判成缺失实体，拒答逻辑才不至于把正常问题拒掉。
    """
    import jieba.posseg as posseg

    out: list[str] = []
    for pair in posseg.cut(question):
        word, flag = pair.word.strip(), pair.flag
        if not word or word in known_terms or word in QUESTION_WORDS:
            continue
        if word.isascii() and any(ch.isalnum() for ch in word) and len(word) >= 2:
            out.append(word.lower())
        elif flag.startswith("n") and len(word) >= 3:
            out.append(word)
    return out


@dataclass
class Answer:
    text: str
    contexts: list[Chunk] = field(default_factory=list)
    mode: str = "extractive"
    trace: list[str] = field(default_factory=list)

    def citations(self) -> list[str]:
        return sorted(set(re.findall(r"\[(\d+)\]", self.text)), key=int)

    def __str__(self) -> str:
        return self.text


def build_context_block(contexts: list[Chunk], max_chars: int = 6000) -> str:
    lines, used = [], 0
    for i, c in enumerate(contexts, start=1):
        snippet = c.text.strip()
        if used + len(snippet) > max_chars:
            break
        lines.append(f"[{i}] 《{c.title}》\n{snippet}")
        used += len(snippet)
    return "\n\n".join(lines)


def build_prompt(question: str, contexts: list[Chunk]) -> str:
    return f"""【资料】
{build_context_block(contexts)}

【问题】{question}

请依据资料作答，并用 [编号] 标注引用。"""


def _extractive_score(question: str, sentence: str) -> float:
    q = set(tokenize(question))
    s = set(tokenize(sentence))
    if not q or not s:
        return 0.0
    overlap = len(q & s) / len(q)
    # 长度惩罚：过短的句子信息量低
    return overlap * min(1.0, len(sentence) / 40)


def extractive_answer(
    question: str,
    contexts: list[Chunk],
    max_sentences: int = 5,
    known_terms: set[str] | None = None,
) -> Answer:
    """每个上下文取一句最优句，而不是全局取 top-N 句。

    原因：全局取 top-N 时，高分句往往集中在同一个 chunk 里，多文档问题就只能
    答出一半。按上下文分散取样，天然提升多跳问题的覆盖率。
    """
    if not contexts:
        return Answer(NO_ANSWER, contexts, mode="extractive", trace=["无检索结果"])

    # 拒答判定：问题里的「专有名词」一个都没出现在上下文里 → 拒答
    if known_terms is not None:
        rare = _rare_terms(question, known_terms)
        if rare:
            ctx_tokens: set[str] = set()
            for c in contexts:
                ctx_tokens |= set(tokenize(c.text))
            if not any(t in ctx_tokens for t in rare):
                return Answer(
                    NO_ANSWER,
                    contexts,
                    mode="extractive",
                    trace=[f"关键实体 {rare} 不在语料中 → 拒答"],
                )

    scored: list[tuple[float, int, str]] = []
    for idx, c in enumerate(contexts, start=1):
        if c.doc_id.startswith("community-"):
            # 社区摘要本身就是一段「已归纳好的答案」，直接参与拼装（对应 GraphRAG 的 map 阶段）
            scored.append((0.7 - 0.03 * idx, idx, c.text[:160]))
            continue
        for sent in split_sentences(c.text):
            if len(sent) < 8:
                continue
            scored.append((_extractive_score(question, sent), idx, sent))
    scored.sort(key=lambda x: -x[0])

    picked: list[tuple[float, int, str]] = []
    per_ctx: Counter = Counter()
    seen: set[str] = set()
    for cand in scored:
        if cand[0] <= 0:
            break
        key = re.sub(r"\W", "", cand[2])
        if key in seen:  # 不同 chunk 常有重复句子（重叠切块导致），去重后答案更干净
            continue
        if per_ctx[cand[1]] >= 2:  # 同一上下文最多取 2 句，留出跨文档覆盖的空间
            continue
        seen.add(key)
        per_ctx[cand[1]] += 1
        picked.append(cand)
        if len(picked) >= max_sentences:
            break
    if not picked:
        return Answer(NO_ANSWER, contexts, mode="extractive", trace=["无句子命中查询词"])
    body = " ".join(f"{sent}[{idx}]" for _, idx, sent in picked)
    return Answer(
        body,
        contexts,
        mode="extractive",
        trace=[f"抽取式选句 {len(picked)} 句（覆盖 {len(per_ctx)} 个上下文），最高分 {picked[0][0]:.3f}"],
    )


def answer_question(
    question: str,
    contexts: list[Chunk],
    llm: BaseLLM,
    mode: str = "auto",
    known_terms: set[str] | None = None,
) -> Answer:
    """mode: auto | llm | extractive"""
    use_llm = llm.available and mode in ("auto", "llm")
    if not use_llm:
        ans = extractive_answer(question, contexts, known_terms=known_terms)
        if mode == "llm":
            ans.trace.append("LLM 未配置，已降级为抽取式")
        return ans
    try:
        text = llm.chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, contexts)},
            ],
            temperature=0.0,
        )
    except Exception as e:  # 网络/额度问题不应让整个流程崩溃
        ans = extractive_answer(question, contexts, known_terms=known_terms)
        ans.trace.append(f"LLM 调用失败，降级抽取式：{e}")
        return ans
    return Answer(text, contexts, mode="llm")
