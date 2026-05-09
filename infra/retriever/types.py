"""
infra/retriever/types.py — RAG 域类型

跨 store / embedder / reranker / retriever 各模块共享的数据结构。
保持 vendor-neutral：DashScope/OpenAI/本地模型未来都能复用同一组类型。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

# 文档来源枚举（chromadb metadata.source 字段对齐）
DocSource = Literal["k8s_docs", "session"]


@dataclass(frozen=True)
class Document:
    """
    入库的最小单位。

    id 用 SHA256 截断，重复入库时 chroma upsert 自然覆盖（去重语义）。
    text 控制在 8KB 以内（embedding API 单条上限约 8192 token）。
    """
    id: str
    text: str
    source: DocSource
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Retrieved:
    """ChromaStore.search 的原始召回结果，带向量距离。"""
    document: Document
    distance: float  # cosine distance，越小越近


@dataclass(frozen=True)
class RankedResult:
    """Reranker 重排后的最终结果，带相关性分数。"""
    document: Document
    rerank_score: float  # 越大越相关


@dataclass
class RetrieverConfig:
    """
    Retriever 全局配置。

    db_path 必填；其余字段都有默认值。
    api_key 缺失时工厂返回 None（见 __init__.py:create_retriever_if_enabled）。
    """
    db_path: Path
    collection_name: str = "runbook"
    embedding_model: str = "text-embedding-v3"
    embedding_dim: int = 1024
    rerank_model: str = "gte-rerank"
    rerank_top_n: int = 20    # 召回阶段返回多少给 reranker
    final_top_k: int = 5      # 最终返回给调用方多少
    api_key: Optional[str] = None
    api_base: str = "https://dashscope.aliyuncs.com/api/v1"
    request_timeout: float = 30.0
