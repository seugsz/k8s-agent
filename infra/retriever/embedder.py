"""
infra/retriever/embedder.py — DashScope text-embedding-v3 client

走 DashScope 的 OpenAI 兼容协议（/compatible-mode/v1/embeddings），
比原生 /api/v1 协议参数形态更稳定、错误信息更清晰、与社区工具链一致。

单条 token 上限约 8192；超过会先截断到 ~32000 字符（约 8000 token）。
批量 25 条 / 请求——超过自动分批。
"""
from __future__ import annotations

import httpx

from infra.retriever.types import RetrieverConfig

# OpenAI 兼容路径：base_url 末尾 /api/v1 → /compatible-mode/v1
COMPAT_PATH = "/embeddings"
BATCH_SIZE = 10  # 兼容模式批量上限实测 10 条最稳，超过偶有 400
MAX_TEXT_CHARS = 32000  # ~8000 token，留 buffer 给 8192 上限


class DashScopeEmbedder:
    """
    包 DashScope embedding REST API（OpenAI 兼容协议）。

    单实例复用 httpx.Client（连接池）。失败时把 DashScope 返回的 error 消息
    抛出来，方便定位（避免裸 raise_for_status 吞掉 body）。
    """

    def __init__(self, config: RetrieverConfig):
        if not config.api_key:
            raise ValueError("DASHSCOPE_API_KEY 未配置")
        self._cfg = config
        # 把 /api/v1 base_url 改成 /compatible-mode/v1
        compat_base = config.api_base.replace("/api/v1", "/compatible-mode/v1")
        self._client = httpx.Client(
            base_url=compat_base,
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
        批量 embedding，自动按 BATCH_SIZE 分批 + 长文本截断。

        返回顺序与输入对齐。
        """
        if not texts:
            return []

        # 截断超长文本，并把空字符串替换为占位（DashScope 拒绝空 input）
        safe_texts = [self._safe_text(t) for t in texts]

        all_vecs: list[list[float]] = []
        for i in range(0, len(safe_texts), BATCH_SIZE):
            batch = safe_texts[i : i + BATCH_SIZE]
            try:
                all_vecs.extend(self._call_once(batch))
            except httpx.HTTPStatusError as e:
                # 把 DashScope 错误细节暴露出来（默认 raise_for_status 不带 body）
                body = e.response.text[:500] if e.response is not None else ""
                raise RuntimeError(
                    f"DashScope embedding HTTP {e.response.status_code} on batch "
                    f"[{i}..{i+len(batch)}], first text len={len(batch[0])}: {body}"
                ) from e
        return all_vecs

    # ── 内部 ────────────────────────────────────────────────────────────────────

    @staticmethod
    def _safe_text(text: str) -> str:
        """避免空串和超长文本被 API 拒绝。"""
        text = text.strip()
        if not text:
            return "[empty]"
        if len(text) > MAX_TEXT_CHARS:
            return text[:MAX_TEXT_CHARS]
        return text

    def _call_once(self, batch: list[str]) -> list[list[float]]:
        # OpenAI 兼容格式：text-embedding-v3 默认 1024 维，无需显式传 dimensions
        payload = {
            "model": self._cfg.embedding_model,
            "input": batch,
            "encoding_format": "float",
        }
        response = self._client.post(COMPAT_PATH, json=payload)
        response.raise_for_status()
        body = response.json()

        items = body.get("data", [])
        # 按 index 字段重排，确保顺序与输入对齐
        items_sorted = sorted(items, key=lambda x: x.get("index", 0))
        return [item["embedding"] for item in items_sorted]
