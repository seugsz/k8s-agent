"""
infra/retriever/retriever.py — Retriever facade

把 embedder / store / reranker 串成一条流水线：
  ingest:  texts → embed → store.add
  search:  query → embed → store.search top_n → rerank → top_k

调用方只用 Retriever.ingest() / .search() / .ingest_session()，不直接接触底层组件。
"""
from __future__ import annotations

from typing import Callable, Optional

from infra.retriever.embedder import DashScopeEmbedder, BATCH_SIZE as EMBED_BATCH_SIZE
from infra.retriever.reranker import DashScopeReranker
from infra.retriever.store import ChromaStore
from infra.retriever.types import (
    Document, RankedResult, Retrieved, RetrieverConfig,
)

ProgressFn = Callable[[int, int], None]  # (done, total)


class Retriever:
    """RAG 检索 facade。"""

    def __init__(self, config: RetrieverConfig):
        self._cfg = config
        self._store = ChromaStore(config)
        self._embedder = DashScopeEmbedder(config)
        self._reranker = DashScopeReranker(config)

    # ── 入库 ───────────────────────────────────────────────────────────────────

    def ingest(self, docs: list[Document],
               progress: Optional[ProgressFn] = None) -> int:
        """
        批量入库：embed → store.add。

        progress(done, total) 在每个 embedding 批次完成后回调，
        让长任务（如 K8s 文档全量入库 1000+ 条）能向用户展示进度。

        失败抛异常给调用方决定容错。
        """
        if not docs:
            return 0
        total = len(docs)

        # 分批处理，每批结束都既 embed 又 store.add，避免一次性持有所有 embedding
        for start in range(0, total, EMBED_BATCH_SIZE):
            chunk = docs[start : start + EMBED_BATCH_SIZE]
            embs = self._embedder.embed_batch([d.text for d in chunk])
            self._store.add(chunk, embs)
            if progress:
                progress(min(start + len(chunk), total), total)
        return total

    def ingest_session(self, memory) -> int:
        """
        从 SessionMemory 提炼有效经验入库（仅 notes 非空 + status 非空的资源）。

        失败时静默吞异常并返回 0——入库失败不应影响主流程。
        """
        # 局部 import 避免 infra/retriever 反向依赖 memory 层
        from infra.retriever.ingest.session import session_to_documents
        try:
            docs = session_to_documents(memory)
            return self.ingest(docs)
        except Exception:
            return 0

    # ── 检索 ───────────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        source_filter: Optional[str] = None,
    ) -> list[RankedResult]:
        """
        检索流水线。

        失败时返回空列表（API 故障不应中断主诊断流程）。
        """
        try:
            qvec = self._embedder.embed_one(query)
            where = {"source": source_filter} if source_filter else None
            recalled: list[Retrieved] = self._store.search(
                qvec, top_n=self._cfg.rerank_top_n, where=where,
            )
            if not recalled:
                return []

            ranked_items = self._reranker.rerank(
                query, [r.document.text for r in recalled],
            )
            k = top_k or self._cfg.final_top_k
            return [
                RankedResult(
                    document=recalled[item.index].document,
                    rerank_score=item.relevance_score,
                )
                for item in ranked_items[:k]
            ]
        except Exception:
            return []

    # ── 管理（CLI 暴露用）─────────────────────────────────────────────────────

    @property
    def store(self) -> ChromaStore:
        """让 CLI 直接访问 store 做 list/stats/clear 等操作。"""
        return self._store

    @property
    def config(self) -> RetrieverConfig:
        return self._cfg
