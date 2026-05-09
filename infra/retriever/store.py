"""
infra/retriever/store.py — chromadb 持久化向量存储

单 collection 设计：所有文档（k8s_docs / session）共存，用 metadata.source 区分。
search 时可按 source 过滤；不过滤就是混合检索。
"""
from __future__ import annotations

import logging
import os

# 必须在 import chromadb 之前设置：彻底禁用 posthog telemetry，
# 避免 "capture() takes 1 positional argument but 3 were given" 噪音
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")

# chromadb posthog 客户端在线程里 print 错误，把它的 logger 调成 ERROR 抑制噪音
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)
logging.getLogger("posthog").setLevel(logging.CRITICAL)

from typing import Any, Optional

import chromadb
from chromadb.config import Settings

from infra.retriever.types import Document, Retrieved, RetrieverConfig


class ChromaStore:
    """
    包 chromadb PersistentClient 的薄封装。

    cosine 距离对齐 DashScope embedding 默认；hnsw 参数走默认值（适合 < 1M 向量规模）。
    """

    def __init__(self, config: RetrieverConfig):
        self._cfg = config
        config.db_path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(config.db_path),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=config.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ── 写 ─────────────────────────────────────────────────────────────────────

    def add(self, docs: list[Document], embeddings: list[list[float]]) -> None:
        """
        upsert 写入：相同 doc.id 会覆盖旧条目（去重）。

        embeddings 顺序需与 docs 对齐。
        """
        if not docs:
            return
        if len(docs) != len(embeddings):
            raise ValueError(f"docs ({len(docs)}) 与 embeddings ({len(embeddings)}) 数量不匹配")

        self._collection.upsert(
            ids=[d.id for d in docs],
            embeddings=embeddings,
            documents=[d.text for d in docs],
            metadatas=[{"source": d.source, **d.metadata} for d in docs],
        )

    # ── 读 ─────────────────────────────────────────────────────────────────────

    def search(self, query_embedding: list[float], top_n: int,
               where: Optional[dict[str, Any]] = None) -> list[Retrieved]:
        """向量检索 top_n 条。where 是 chromadb metadata 过滤条件。"""
        if top_n <= 0:
            return []

        # chromadb 的 query 在空 collection 上会报错，预先检查
        if self._collection.count() == 0:
            return []

        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_n, self._collection.count()),
            where=where,
        )

        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        out: list[Retrieved] = []
        for i, doc_id in enumerate(ids):
            meta = dict(metadatas[i] or {})
            source = meta.pop("source", "k8s_docs")  # 兼容缺失
            out.append(Retrieved(
                document=Document(
                    id=doc_id,
                    text=documents[i] or "",
                    source=source,  # type: ignore[arg-type]
                    metadata=meta,
                ),
                distance=float(distances[i]),
            ))
        return out

    # ── 管理 ───────────────────────────────────────────────────────────────────

    def count(self, source: Optional[str] = None) -> int:
        """返回总条目数；指定 source 时按 metadata 过滤计数。"""
        if source is None:
            return self._collection.count()
        # chromadb 无原生 count(where)，用 get(where) + len 兜底
        result = self._collection.get(where={"source": source})
        return len(result.get("ids", []))

    def list_documents(self, source: Optional[str] = None,
                       limit: int = 100) -> list[Document]:
        """列出文档（不带向量），用于 CLI runbook list 命令。"""
        where = {"source": source} if source else None
        result = self._collection.get(where=where, limit=limit)
        ids = result.get("ids", [])
        documents = result.get("documents", [])
        metadatas = result.get("metadatas", [])

        out: list[Document] = []
        for i, doc_id in enumerate(ids):
            meta = dict(metadatas[i] or {})
            src = meta.pop("source", "k8s_docs")
            out.append(Document(
                id=doc_id,
                text=documents[i] or "",
                source=src,  # type: ignore[arg-type]
                metadata=meta,
            ))
        return out

    def delete(self, doc_id: str) -> None:
        """按 id 删除单条。"""
        self._collection.delete(ids=[doc_id])

    def clear(self, source: Optional[str] = None) -> int:
        """删除全部或指定 source 的所有文档。返回删除条数。"""
        if source is None:
            n = self._collection.count()
            # chromadb 不提供 clear，用 delete 删除整个 collection 然后重建
            self._client.delete_collection(self._cfg.collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self._cfg.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            return n
        else:
            ids = self._collection.get(where={"source": source}).get("ids", [])
            if ids:
                self._collection.delete(ids=ids)
            return len(ids)
