"""rag-practice：从 Naive RAG 到 GraphRAG 到 Agentic RAG 的最小可运行实现。"""

from .config import SETTINGS, Settings
from .pipeline import STAGES, KnowledgeBase, load_documents

__all__ = ["SETTINGS", "Settings", "KnowledgeBase", "STAGES", "load_documents"]
__version__ = "0.1.0"
