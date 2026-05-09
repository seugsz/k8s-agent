"""
infra/retriever/ingest/session.py — 把 SessionMemory 的 working_memory 提炼为 Document

入库过滤规则：
  - notes 非空且 ≥ 10 字符（确保有真实诊断结论而非占位符）
  - status 非空（确保 Claude 真的观察过这个资源）

doc.id 用 text 的 SHA256 截断 → 同一资源同样的诊断不会重复入库（chroma upsert 覆盖语义）。
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

from infra.retriever.types import Document


def session_to_documents(memory) -> list[Document]:
    """
    扫描 memory.working_memory.resources，把"高质量"条目转成 Document 列表。

    返回的 docs 直接传给 Retriever.ingest()。
    """
    wm = getattr(memory, "working_memory", None) or {}
    resources = wm.get("resources", {})
    if not resources:
        return []

    now = _now_iso()
    docs: list[Document] = []
    for r in resources.values():
        if not _is_high_quality(r):
            continue
        text = _format_resource_doc(r)
        doc_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        docs.append(Document(
            id=doc_id,
            text=text,
            source="session",
            metadata={
                "session_id": memory.session_id,
                "kind": r["kind"],
                "namespace": r["namespace"],
                "name": r["name"],
                "status": r.get("status", ""),
                "ingested_at": now,
            },
        ))
    return docs


# ── 内部 ────────────────────────────────────────────────────────────────────

def _is_high_quality(resource: dict[str, Any]) -> bool:
    """过滤噪音：notes 太短或 status 缺失的条目不入库。"""
    notes = (resource.get("notes") or "").strip()
    status = (resource.get("status") or "").strip()
    return len(notes) >= 10 and bool(status)


def _format_resource_doc(r: dict[str, Any]) -> str:
    """渲染为 markdown 文档，便于 Claude 召回时阅读。"""
    parts = [
        f"## {r['kind']} {r['namespace']}/{r['name']}",
        f"**Status**: {r['status']}",
    ]
    events = r.get("key_events") or []
    if events:
        parts.append(
            "**Events**:\n" + "\n".join(f"- {e}" for e in events[-5:])
        )
    logs = r.get("key_logs") or []
    if logs:
        parts.append(
            "**Logs**:\n" + "\n".join(f"- {ln}" for ln in logs[-5:])
        )
    parts.append(f"**Diagnosis**: {r['notes']}")
    return "\n\n".join(parts)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
