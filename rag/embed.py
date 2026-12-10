"""向量化后端。

三个实现，用来对比「向量质量」对 RAG 的影响：
- HashEmbedder   : 字符 n-gram 哈希，零依赖、可离线、中文可用（默认）
- FastEmbedder   : fastembed + bge-small-zh，真正的语义向量（pip install fastembed）
- OpenAIEmbedder : text-embedding-3-small（需要 API Key）

三者接口一致：encode(list[str]) -> (n, dim) 的 L2 归一化矩阵。
"""

from __future__ import annotations

import hashlib
import json
import pickle
import re
import time
import urllib.request
from pathlib import Path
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


class HTTPEmbedder:
    """OpenAI 兼容 /embeddings 端点（OpenAI、Gemini 网关、Ollama、vLLM 都能用）。

    工程上三个细节缺一不可，否则大规模建索引会很难受：
    1. 批量：一次 64 条，而不是一条一请求
    2. 重试：网关偶发 429/5xx 时指数退避
    3. 磁盘缓存：评测要反复重建索引，缓存能把成本从 O(次) 降到 O(1)
    """

    name = "http"
    batch_size = 64
    max_retries = 4

    def __init__(
        self,
        model: str,
        api_key: str = "",
        base_url: str = "",
        dimensions: int = 0,
        cache_path: Path | None = None,
        timeout: int = 60,
    ):
        self.model = model
        self.api_key = api_key or SETTINGS.api_key
        self.base_url = (base_url or SETTINGS.base_url).rstrip("/")
        self.dimensions = dimensions
        self.timeout = timeout
        self.dim = dimensions or 3072
        self.cache_path = cache_path
        self._cache: dict[str, np.ndarray] = {}
        if cache_path and cache_path.exists():
            try:
                self._cache = pickle.loads(cache_path.read_bytes())
            except Exception:
                self._cache = {}

    # -- 缓存 ---------------------------------------------------------
    def _key(self, text: str) -> str:
        h = hashlib.blake2b(digest_size=12)
        h.update(f"{self.model}|{self.dimensions}|{text}".encode("utf-8"))
        return h.hexdigest()

    def save_cache(self) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_bytes(pickle.dumps(self._cache))

    # -- 请求 ---------------------------------------------------------
    def _post(self, texts: list[str]) -> np.ndarray:
        payload: dict = {"model": self.model, "input": texts}
        if self.dimensions:
            payload["dimensions"] = self.dimensions
        body = json.dumps(payload).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                f"{self.base_url}/embeddings",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                rows = sorted(data["data"], key=lambda d: d.get("index", 0))
                return np.asarray([r["embedding"] for r in rows], dtype=np.float32)
            except Exception as e:  # 网络抖动 / 限流 / 5xx
                last_err = e
                time.sleep(min(2 ** attempt, 8) * 0.5)
        raise RuntimeError(f"embedding 请求失败（{self.model} @ {self.base_url}）：{last_err}")

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        keys = [self._key(t) for t in texts]
        missing = [(i, t, k) for i, (t, k) in enumerate(zip(texts, keys)) if k not in self._cache]
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start : start + self.batch_size]
            vecs = self._post([t for _, t, _ in batch])
            for (_, _, key), vec in zip(batch, vecs):
                self._cache[key] = vec
        self.dim = next(iter(self._cache.values())).shape[0]
        mat = np.vstack([self._cache[k] for k in keys])
        if missing:
            self.save_cache()
        return mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


class OpenAIEmbedder(HTTPEmbedder):
    name = "openai"

    def __init__(self, model: str = "text-embedding-3-small", api_key: str = "", base_url: str = "", **kw):
        super().__init__(model, api_key, base_url or "https://api.openai.com/v1", **kw)


class GeminiEmbedder(HTTPEmbedder):
    """gemini-embedding-2：原生 3072 维，支持 Matryoshka 截断（dimensions 参数）。

    截断到 1024 维能省 2/3 存储，召回损失很小 —— 想试就把 RAG_EMBED_DIM=1024。
    """

    name = "gemini"

    def __init__(self, model: str = "gemini-embedding-2", api_key: str = "", base_url: str = "", **kw):
        super().__init__(model, api_key, base_url, **kw)


def get_embedder(settings: Settings = SETTINGS) -> Embedder:
    """backend: hash（默认，零依赖）| gemini | openai | fastembed"""
    backend = settings.embed_backend.lower()
    if backend == "fastembed":
        return FastEmbedder(settings.embed_model)
    if backend in {"gemini", "openai"}:
        if not settings.base_url:
            raise RuntimeError(f"backend={backend} 需要 RAG_BASE_URL 指向 OpenAI 兼容的 /v1 端点")
        cls = GeminiEmbedder if backend == "gemini" else OpenAIEmbedder
        return cls(
            settings.embed_model,
            settings.api_key,
            settings.base_url,
            dimensions=settings.embed_dim,
            cache_path=settings.index_dir / "embed_cache.pkl",
        )
    return HashEmbedder(settings.hash_dim)
