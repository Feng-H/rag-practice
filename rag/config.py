"""全局配置：从环境变量 / .env 读取，所有模块共用一份 Settings。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """极简 .env 解析（避免引入 python-dotenv）。已存在的环境变量优先。"""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key and value and key not in os.environ:
            os.environ[key] = value


_load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    # LLM（OpenAI 兼容）
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    temperature: float = 0.0
    max_tokens: int = 1024

    # 向量
    embed_backend: str = "hash"  # hash | gemini | openai | fastembed
    embed_model: str = "BAAI/bge-small-zh-v1.5"
    embed_dim: int = 0  # 0 = 模型原生维度；HTTP 后端可用它做 Matryoshka 截断
    hash_dim: int = 1024  # 仅 HashEmbedder 使用

    # 检索
    top_k: int = 5
    candidate_k: int = 20
    rrf_k: int = 60

    # 分块
    chunk_size: int = 320
    chunk_overlap: int = 60

    # 路径
    data_dir: Path = field(default_factory=lambda: ROOT / "data")
    index_dir: Path = field(default_factory=lambda: ROOT / ".index")

    @property
    def llm_enabled(self) -> bool:
        return bool(self.base_url and self.model)

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        return cls(
            base_url=env.get("RAG_BASE_URL", "").rstrip("/"),
            api_key=env.get("RAG_API_KEY", ""),
            model=env.get("RAG_MODEL", ""),
            temperature=float(env.get("RAG_TEMPERATURE", 0.0)),
            max_tokens=int(env.get("RAG_MAX_TOKENS", 1024)),
            embed_backend=env.get("RAG_EMBED_BACKEND", "hash"),
            embed_model=env.get("RAG_EMBED_MODEL", "BAAI/bge-small-zh-v1.5"),
            embed_dim=int(env.get("RAG_EMBED_DIM", 0)),
            top_k=int(env.get("RAG_TOP_K", 5)),
            chunk_size=int(env.get("RAG_CHUNK_SIZE", 320)),
            chunk_overlap=int(env.get("RAG_CHUNK_OVERLAP", 60)),
        )


SETTINGS = Settings.from_env()
