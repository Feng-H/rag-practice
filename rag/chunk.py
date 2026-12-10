"""分块（chunking）。

分块是 RAG 里最被低估的一环：块太大→噪声多、向量被稀释；块太小→语义不完整、
跨块推理断裂。这里给出三种粒度，供第 2 阶段做对比实验：
1. chunk_fixed   : 定长滑窗（最朴素）
2. chunk_sentence: 句子边界对齐（保证不切断语义单元）
3. chunk_section : 按 Markdown 标题切分（保留文档结构，作为 parent）
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_SENT_END = re.compile(r"(?<=[。！？；!?;])|(?<=\.)\s+|\n{2,}")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_END.split(text) if p and p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


@dataclass
class Chunk:
    id: str
    text: str
    doc_id: str
    title: str
    order: int
    parent_id: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.title}#{self.order}"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "doc_id": self.doc_id,
            "title": self.title,
            "order": self.order,
            "parent_id": self.parent_id,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


def chunk_fixed(text: str, size: int = 320, overlap: int = 60) -> list[str]:
    text = text.strip()
    if not text:
        return []
    step = max(1, size - overlap)
    return [text[i : i + size] for i in range(0, len(text), step) if text[i : i + size].strip()]


def chunk_sentence(text: str, size: int = 320, overlap: int = 60) -> list[str]:
    """按句子累积到 size，回退 overlap 个字符对应的整句作为重叠。"""
    sents = split_sentences(text)
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for sent in sents:
        if buf and buf_len + len(sent) > size:
            chunks.append("".join(buf))
            # 保留尾部句子作为重叠
            while buf and buf_len > overlap:
                buf_len -= len(buf.pop(0))
        buf.append(sent)
        buf_len += len(sent)
    if buf:
        chunks.append("".join(buf))
    return [c.strip() for c in chunks if c.strip()]


def chunk_section(text: str) -> list[tuple[str, str]]:
    """按 Markdown 标题切分，返回 [(section_title, section_text)]。"""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    title, buf = "", []
    for line in lines:
        if line.startswith("#"):
            if buf and "".join(buf).strip():
                sections.append((title, buf))
            title, buf = line.lstrip("#").strip(), []
        else:
            buf.append(line)
    if buf and "".join(buf).strip():
        sections.append((title, buf))
    return [(t, "\n".join(b).strip()) for t, b in sections if "\n".join(b).strip()]


def build_chunks(doc_id: str, title: str, text: str, size: int = 320, overlap: int = 60) -> list[Chunk]:
    """带父子结构的切分：section = parent，句子对齐的窗口 = child。

    父块给 LLM 提供上下文，子块给向量检索提供精度 —— 这是
    "small-to-big" / parent-document retrieval 的核心技巧。
    """
    chunks: list[Chunk] = []
    for s_idx, (sec_title, sec_text) in enumerate(chunk_section(text)):
        parent_id = f"{doc_id}::s{s_idx}"
        for c_idx, piece in enumerate(chunk_sentence(sec_text, size, overlap)):
            chunks.append(
                Chunk(
                    id=f"{parent_id}::c{c_idx}",
                    text=piece,
                    doc_id=doc_id,
                    title=sec_title or title,
                    order=len(chunks),
                    parent_id=parent_id,
                    meta={"section_index": s_idx},
                )
            )
    if not chunks:  # 没有标题的纯文本文档
        for c_idx, piece in enumerate(chunk_sentence(text, size, overlap)):
            chunks.append(Chunk(f"{doc_id}::c{c_idx}", piece, doc_id, title, c_idx))
    return chunks
