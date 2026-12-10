"""向量化后端。

三个实现，用来对比「向量质量」对 RAG 的影响：
- HashEmbedder   : 字符 n-gram 哈希，零依赖、可离线、中文可用（默认）
- FastEmbedder   : fastembed + bge-small-zh，真正的语义向量（pip install fastembed）
- OpenAIEmbedder : text-embedding-3-small（需要 API Key）

三者接口一致：encode(list[str]) -> (n, dim) 的 L2 归一化矩阵。
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

from .config import SETTINGS, Settings

_CJK = re.compile(r"[\u4e00-\u9fff]")
_TOKEN = re.compile(r"[a-zA-Z0-9_]+")


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...

    def encode_one(self, text: str) -> np.ndarray: ...


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


class HashEmbedder:
    """Signed feature hashing over 字符 1/2/3-gram + 英文/数字 token。

    为什么用字符 n-gram：中文无需分词也能工作，且对同义词之外的
    形态变化（"检索器"/"检索"）天然有一定召回。缺点是只有字面相似度，
    这正是后面要引入语义向量的原因。
    """

    name = "hash"

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        text = _normalize(text)
        feats: list[str] = []
        for n in (1, 2, 3):
            for i in range(len(text) - n + 1):
                gram = text[i : i + n]
                if n == 1 and not _CJK.match(gram):
                    continue
                feats.append(gram)
        feats.extend(t.lower() for t in _TOKEN.findall(text))
        return feats

    def _hash(self, feat: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dim, (1.0 if (value >> 63) & 1 else -1.0)

    def encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        feats = self._features(text)
        if not feats:
            return vec
        # 次线性 tf：抑制高频字符（的/是/在）的支配
        counts: dict[str, int] = {}
        for f in feats:
            counts[f] = counts.get(f, 0) + 1
        for feat, c in counts.items():
            idx, sign = self._hash(feat)
            vec[idx] += sign * (1.0 + np.log(c))
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.encode_one(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class FastEmbedder:
    name = "fastembed"

    def __init__(self, model: str = "BAAI/bge-small-zh-v1.5"):
        from fastembed import TextEmbedding  # 延迟导入

        self.model = TextEmbedding(model_name=model)
        self.dim = 512

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = np.vstack([np.asarray(v, dtype=np.float32) for v in self.model.embed(texts)])
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-9)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, model: str = "text-embedding-3-small", api_key: str = "", base_url: str = ""):
        import json as _json
        import urllib.request

        self._json, self._urllib = _json, urllib.request
        self.model = model
        self.api_key = api_key or SETTINGS.api_key
        self.base_url = (base_url or SETTINGS.base_url or "https://api.openai.com/v1").rstrip("/")
        self.dim = 1536

    def encode(self, texts: list[str]) -> np.ndarray:
        req = self._urllib.Request(
            f"{self.base_url}/embeddings",
            data=self._json.dumps({"model": self.model, "input": texts}).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with self._urllib.urlopen(req, timeout=60) as resp:
            data = self._json.loads(resp.read().decode())
        vecs = np.asarray([d["embedding"] for d in data["data"]], dtype=np.float32)
        self.dim = vecs.shape[1]
        return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


def get_embedder(settings: Settings = SETTINGS) -> Embedder:
    backend = settings.embed_backend.lower()
    if backend == "fastembed":
        return FastEmbedder(settings.embed_model)
    if backend == "openai":
        return OpenAIEmbedder(settings.embed_model, settings.api_key, settings.base_url)
    return HashEmbedder(settings.embed_dim)
