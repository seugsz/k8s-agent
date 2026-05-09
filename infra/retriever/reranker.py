"""
infra/retriever/reranker.py — DashScope gte-rerank client

把 query + N 个候选文档发给 reranker，返回按 relevance_score 降序排列的索引。
"""
from __future__ import annotations

from dataclasses import dataclass

import httpx

from infra.retriever.types import RetrieverConfig

RERANK_PATH = "/services/rerank/text-rerank/text-rerank"


@dataclass(frozen=True)
class RerankItem:
    """Reranker 返回的单条结果。"""
    index: int            # 在输入 documents 列表中的位置
    relevance_score: float


class DashScopeReranker:
    """包 DashScope rerank REST API。"""

    def __init__(self, config: RetrieverConfig):
        if not config.api_key:
            raise ValueError("DASHSCOPE_API_KEY 未配置")
        self._cfg = config
        self._client = httpx.Client(
            base_url=config.api_base,
            timeout=config.request_timeout,
            headers={
                "Authorization": f"Bearer {config.api_key}",
                "Content-Type": "application/json",
            },
        )

    def rerank(self, query: str, documents: list[str]) -> list[RerankItem]:
        """
        对 documents 重排，返回按 relevance_score 降序的 RerankItem 列表。

        documents 数量上限按 DashScope 文档约为 500，本项目实际只传 top_n=20，远低于上限。
        """
        if not documents:
            return []

        payload = {
            "model": self._cfg.rerank_model,
            "input": {"query": query, "documents": documents},
            "parameters": {
                "top_n": len(documents),     # 让 reranker 全部返回，不丢弃
                "return_documents": False,    # 不需要回传 doc 文本，省带宽
            },
        }
        response = self._client.post(RERANK_PATH, json=payload)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            body = e.response.text[:500] if e.response is not None else ""
            raise RuntimeError(
                f"DashScope rerank HTTP {e.response.status_code} "
                f"on {len(documents)} documents: {body}"
            ) from e

        body = response.json()

        if "code" in body and body.get("code"):
            raise RuntimeError(f"DashScope rerank error: {body.get('code')} {body.get('message','')}")

        results = body.get("output", {}).get("results", [])
        return [
            RerankItem(index=int(r["index"]), relevance_score=float(r["relevance_score"]))
            for r in results
        ]
