#!/usr/bin/env python3
"""Step 1 骨架：手写一个 naive RAG。

规则：只填 4 个 TODO，其余脚手架不要动（网络请求、读文件这些是杂活，不算学习内容）。

跑法：
    .venv/bin/python lab/s1_naive.py

写不出来时不要看 rag/ 目录，先看报错和 main() 里打印的中间结果。
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"


# ------------------------------------------------------------------ 脚手架（别动）
def read_env() -> dict:
    """从仓库根目录的 .env 读配置。"""
    env = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            env[k.strip()] = v.strip().strip("'\"")
    return env


ENV = read_env()
BASE_URL = ENV.get("RAG_BASE_URL", "").rstrip("/")
API_KEY = ENV.get("RAG_API_KEY", "")
EMBED_MODEL = ENV.get("RAG_EMBED_MODEL", "gemini-embedding-2")
CHAT_MODEL = ENV.get("RAG_MODEL") or "zai/glm-5.3-flash"


def load_docs() -> list[tuple[str, str]]:
    """返回 [(doc_id, 全文)]，doc_id 就是文件名。"""
    docs = []
    for p in sorted(CORPUS.glob("*.md")):
        docs.append((p.stem, p.read_text(encoding="utf-8")))
    return docs


def embed(texts: list[str]) -> np.ndarray:
    """调网关拿向量，返回 (n, d) 且每行 L2 归一化。"""
    out = []
    for i in range(0, len(texts), 64):
        batch = texts[i : i + 64]
        req = urllib.request.Request(
            f"{BASE_URL}/embeddings",
            data=json.dumps({"model": EMBED_MODEL, "input": batch}).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=90) as r:
            data = json.loads(r.read().decode())
        out.extend(d["embedding"] for d in sorted(data["data"], key=lambda d: d.get("index", 0)))
    mat = np.asarray(out, dtype=np.float32)
    return mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)


def chat(prompt: str, system: str = "") -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps({"model": CHAT_MODEL, "messages": msgs, "temperature": 0, "max_tokens": 600}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        data = json.loads(r.read().decode())
    return (data["choices"][0]["message"].get("content") or "").strip()


# ------------------------------------------------------------------ TODO 1：分块
def chunk(text: str, size: int = 300) -> list[str]:
    """把一篇文档切成若干块，每块约 size 个字符。

    要求：
    - 不要在句子中间硬切（中文句子以 。！？ 结尾）
    - 返回的每块都要能独立读懂，不能是半句话
    - 自己决定要不要重叠（overlap），并在报告里说明理由
    """
    raise NotImplementedError("TODO 1：实现 chunk()")


# ------------------------------------------------------------------ TODO 2：建索引
def build_index(docs: list[tuple[str, str]]) -> tuple[list[dict], np.ndarray]:
    """对每篇文档分块、打上来源标记、批量向量化。

    返回：
      chunks: [{"doc_id": 文件名, "text": 块内容}, ...]
      matrix: (len(chunks), dim) 的向量矩阵，行顺序与 chunks 一致
    """
    raise NotImplementedError("TODO 2：实现 build_index()")


# ------------------------------------------------------------------ TODO 3：检索
def top_k(query_vec: np.ndarray, matrix: np.ndarray, k: int = 3) -> list[tuple[int, float]]:
    """返回 [(行号, 相似度)]，按相似度从高到低，取前 k 个。"""
    raise NotImplementedError("TODO 3：实现 top_k()")


# ------------------------------------------------------------------ TODO 4：拼 prompt
def build_prompt(question: str, hits: list[dict]) -> str:
    """把检索到的块拼成给模型的提示词。

    要求：
    - 每个块带编号，让模型能引用 [1] [2]
    - 明确要求「只用资料回答，资料没有就说未提及」
    """
    raise NotImplementedError("TODO 4：实现 build_prompt()")


# ------------------------------------------------------------------ 主流程（别动）
QUESTIONS = [
    ("Q1 单跳", "GraphRAG 用什么算法做社区发现？"),
    ("Q2 单跳", "DPR 训练时用了什么负采样技巧？"),
    ("Q3 改写式", "资料太长切不动的时候该怎么处理？"),
    ("Q4 全局", "这批资料整体上可以分成哪几个技术方向？"),
    ("Q5 不可答", "阿里巴巴的 Qwen 模型在这批资料里的召回率是多少？"),
]


def main() -> None:
    docs = load_docs()
    print(f"文档 {len(docs)} 篇")

    chunks, matrix = build_index(docs)

    # --- 自检 1：块的基本情况
    lens = [len(c["text"]) for c in chunks]
    print(f"chunk {len(chunks)} 个 / 长度 min={min(lens)} max={max(lens)} 平均={sum(lens)//len(lens)}")
    print(f"向量形状 {matrix.shape} / 行范数是否都为 1: {np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4)}")
    print("\n--- 抽 3 个块看边界（有没有半句话）---")
    for c in chunks[:3]:
        print(f"[{c['doc_id']}] {c['text'][:90]}…\n")

    # --- 自检 2：跑 5 个问题
    for tag, q in QUESTIONS:
        print("=" * 72)
        print(f"{tag}：{q}")
        print("=" * 72)
        qvec = embed([q])[0]
        hits = top_k(qvec, matrix, k=3)
        picked = [dict(chunks[i], score=round(float(s), 3)) for i, s in hits]
        print("检索到的块：")
        for i, h in enumerate(picked, 1):
            print(f"  [{i}] {h['score']:.3f}  {h['doc_id']}")
            print(f"      {h['text'][:70]}…")
        ans = chat(build_prompt(q, picked), system="你是一个严谨的知识库问答助手。")
        print(f"\n答案：{ans}\n")


if __name__ == "__main__":
    main()
