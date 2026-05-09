"""
infra/retriever — RAG 知识检索层

对外 API:
  - Retriever                  : 主入口，提供 ingest/search/ingest_session 三种调用
  - create_retriever_if_enabled: 工厂，按环境变量决定是否启用 RAG

环境变量:
  DASHSCOPE_API_KEY              DashScope 认证（必填，缺失则 RAG 自动降级关闭）
  K8S_AGENT_RAG_DISABLED         显式关闭开关（"true" 关闭）
  K8S_AGENT_RAG_DB_PATH          chromadb 持久化目录，默认 ~/.k8s-agent/runbook.db
  K8S_AGENT_RAG_EMBEDDING_MODEL  默认 text-embedding-v3
  K8S_AGENT_RAG_RERANK_MODEL     默认 gte-rerank
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from infra.retriever.retriever import Retriever
from infra.retriever.types import (
    Document, DocSource, RankedResult, Retrieved, RetrieverConfig,
)

__all__ = [
    "Retriever",
    "Document",
    "DocSource",
    "RankedResult",
    "Retrieved",
    "RetrieverConfig",
    "create_retriever_if_enabled",
]


def create_retriever_if_enabled() -> Optional[Retriever]:
    """
    按环境变量构造 Retriever；任一前置条件不满足时返回 None。

    None 是合法的"RAG 未启用"信号，调用方应按 None 走降级路径
    （不注册 search_runbook 工具、不做自动入库）。
    """
    if os.environ.get("K8S_AGENT_RAG_DISABLED", "").lower() == "true":
        return None

    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        return None

    db_path = Path(
        os.environ.get(
            "K8S_AGENT_RAG_DB_PATH",
            str(Path.home() / ".k8s-agent" / "runbook.db"),
        )
    ).expanduser()

    config = RetrieverConfig(
        db_path=db_path,
        embedding_model=os.environ.get(
            "K8S_AGENT_RAG_EMBEDDING_MODEL", "text-embedding-v3"
        ),
        rerank_model=os.environ.get(
            "K8S_AGENT_RAG_RERANK_MODEL", "gte-rerank"
        ),
        api_key=api_key,
    )
    return Retriever(config)
