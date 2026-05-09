"""
infra/retriever/embedder.py — DashScope text-embedding-v3 client

不引入 dashscope SDK，直接 httpx 调 REST。
单条 embedding 上限 8192 token，批量上限 25 条 / 请求——超过自动分批。
"""
from __future__ import annotations

import httpx

from infra.retriever.types import RetrieverConfig

EMBEDDING_PATH = "/services/embeddings/text-embedding/text-embedding"
BATCH_SIZE = 25  # DashScope 文档上限


class DashScopeEmbedder:
    """
    包 DashScope embedding REST API。

    单实例复用 httpx.Client（连接池）。失败时抛异常给 Retriever 层捕获。
    """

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

    def embed_one(self, text: str) -> list[float]:
        """单条 embedding。"""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        批量 embedding，自动按 BATCH_SIZE 分批。

        返回顺序与输入对齐。
        """
        if not texts:
            return []

        all_vecs: list[list[float]] = []
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i : i + BATCH_SIZE]
            all_vecs.extend(self._call_once(batch))
        return all_vecs

    # ── 内部 ────────────────────────────────────────────────────────────────────

    def _call_once(self, batch: list[str]) -> list[list[float]]:
        payload = {
            "model": self._cfg.embedding_model,
            "input": {"texts": batch},
            "parameters": {"dimension": self._cfg.embedding_dim},
        }
        response = self._client.post(EMBEDDING_PATH, json=payload)
        response.raise_for_status()
        body = response.json()

        # DashScope 错误码在 200 响应里也可能出现
        if "code" in body and body.get("code"):
            raise RuntimeError(f"DashScope embedding error: {body.get('code')} {body.get('message','')}")

        items = body.get("output", {}).get("embeddings", [])
        # items 形如 [{"text_index": 0, "embedding": [...]}, ...]
        items_sorted = sorted(items, key=lambda x: x.get("text_index", 0))
        return [item["embedding"] for item in items_sorted]
