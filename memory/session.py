"""
memory/session.py — 三层会话记忆管理

三层:
  long_term     : Claude 提炼的持久摘要（每 SUMMARIZE_EVERY 轮触发）
  working_memory: 结构化资源快照（从 memory-update block 自动更新）
  short_term    : 最近 SHORT_TERM_TURNS 轮原始 messages（传给 API 用）

持久化通过 infra.store.SessionStore 完成，本类不直接操作文件系统。
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from infra.store import SessionStore, default_store
from core.validation import validate_session_data

SHORT_TERM_TURNS = 6
SUMMARIZE_EVERY = 5
MAX_KEY_EVENTS = 10
MAX_KEY_LOGS = 20
MAX_OPEN_QUESTIONS = 10


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _empty_data(session_id: str, model: str) -> dict:
    return {
        "metadata": {
            "session_id": session_id,
            "created_at": _now_iso(),
            "updated_at": _now_iso(),
            "turn_count": 0,
            "model": model,
            "cluster_context": "",
        },
        "long_term": {"summary": "", "last_summarized_at_turn": 0},
        "working_memory": {
            "resources": {},
            "open_questions": [],
            "cluster_context": "",
        },
        "short_term": [],
    }


class SessionMemory:
    """
    会话记忆的读写接口。

    调用方（agent 层）通过此类读写记忆，
    不需要知道 JSON 格式或文件路径。
    """

    def __init__(self, session_id: str, model: str = "claude-opus-4-6",
                 store: SessionStore = default_store):
        self.session_id = session_id
        self._store = store

        if store.exists(session_id):
            raw = store.load(session_id)
            validated, err = validate_session_data(raw)
            if err:
                # Schema 不匹配（旧版本）：保留原始数据，只补缺字段
                self._data = self._migrate(raw, model)
            else:
                self._data = raw
        else:
            self._data = _empty_data(session_id, model)
            self._flush()

    # ── Factories ──────────────────────────────────────────────────────────────

    @classmethod
    def new(cls, model: str = "claude-opus-4-6",
            store: SessionStore = default_store) -> "SessionMemory":
        return cls(str(uuid.uuid4()), model, store)

    @classmethod
    def resume(cls, session_id: str,
               store: SessionStore = default_store) -> "SessionMemory":
        if not store.exists(session_id):
            raise FileNotFoundError(f"Session '{session_id}' not found.")
        return cls(session_id, store=store)

    @classmethod
    def list_sessions(cls, store: SessionStore = default_store) -> list[dict]:
        return store.list_all()

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def turn_count(self) -> int:
        return self._data["metadata"]["turn_count"]

    @property
    def model(self) -> str:
        return self._data["metadata"]["model"]

    @property
    def short_term(self) -> list[dict]:
        return self._data["short_term"]

    @property
    def long_term_summary(self) -> str:
        return self._data["long_term"]["summary"]

    @property
    def working_memory(self) -> dict:
        return self._data["working_memory"]

    def to_dict(self) -> dict:
        return self._data.copy()

    # ── Short-term ─────────────────────────────────────────────────────────────

    def append_messages(self, messages: list[dict]) -> None:
        self._data["short_term"].extend(messages)
        self._prune_short_term()
        self._flush()

    def _prune_short_term(self) -> None:
        st = self._data["short_term"]
        user_idxs = [
            i for i, m in enumerate(st)
            if m["role"] == "user" and isinstance(m.get("content"), str)
        ]
        while len(user_idxs) > SHORT_TERM_TURNS:
            drop = user_idxs.pop(0)
            st.pop(drop)
            if drop < len(st) and st[drop]["role"] == "assistant":
                st.pop(drop)
            user_idxs = [
                i for i, m in enumerate(st)
                if m["role"] == "user" and isinstance(m.get("content"), str)
            ]
        self._data["short_term"] = self._drop_orphan_tool_pairs(st)

    @staticmethod
    def _drop_orphan_tool_pairs(st: list[dict]) -> list[dict]:
        """
        确保 short_term 里的 tool_use / tool_result 成对出现。

        Anthropic API 要求：每个 tool_result block 必须有对应的 tool_use
        在紧接的前一条 assistant 消息里。跨会话 resume 或 prune 后可能出现孤立
        的 tool_result（user msg with list content）没有对应 tool_use，
        或者 assistant msg 里有 tool_use 但下一条 user msg 不是 tool_result。
        这两种情况都会导致 400 BadRequest，这里将整个"tool 对"一起删除。
        """
        clean: list[dict] = []
        i = 0
        while i < len(st):
            msg = st[i]
            role = msg.get("role")
            content = msg.get("content")

            # assistant 消息含 tool_use block（content 是 list）
            if role == "assistant" and isinstance(content, list):
                has_tool_use = any(
                    (isinstance(b, dict) and b.get("type") == "tool_use") or
                    (hasattr(b, "type") and b.type == "tool_use")
                    for b in content
                )
                if has_tool_use:
                    # 必须紧跟一条 user tool_result
                    if (i + 1 < len(st)
                            and st[i + 1].get("role") == "user"
                            and isinstance(st[i + 1].get("content"), list)):
                        clean.append(msg)
                        clean.append(st[i + 1])
                        i += 2
                    else:
                        # 孤立 tool_use，丢弃
                        i += 1
                else:
                    clean.append(msg)
                    i += 1

            # user 消息 content 是 list → tool_result，但前面没有 tool_use
            elif role == "user" and isinstance(content, list):
                prev = clean[-1] if clean else None
                if (prev and prev.get("role") == "assistant"
                        and isinstance(prev.get("content"), list)
                        and any(
                            (isinstance(b, dict) and b.get("type") == "tool_use") or
                            (hasattr(b, "type") and b.type == "tool_use")
                            for b in prev["content"]
                        )):
                    clean.append(msg)
                else:
                    # 孤立 tool_result，丢弃
                    pass
                i += 1

            else:
                clean.append(msg)
                i += 1

        return clean

    # ── Working memory ─────────────────────────────────────────────────────────

    def upsert_resource(self, kind: str, name: str, namespace: str, *,
                        status: str = "", key_events: Optional[list[str]] = None,
                        key_logs: Optional[list[str]] = None, notes: str = "") -> None:
        key = f"{namespace}/{kind.lower()}/{name}"
        existing = self._data["working_memory"]["resources"].get(key, {})
        merged_events = list(dict.fromkeys(
            (existing.get("key_events") or []) + (key_events or [])
        ))[-MAX_KEY_EVENTS:]
        merged_logs = (
            (existing.get("key_logs") or []) + (key_logs or [])
        )[-MAX_KEY_LOGS:]
        self._data["working_memory"]["resources"][key] = {
            "kind": kind, "name": name, "namespace": namespace,
            "status": status or existing.get("status", ""),
            "key_events": merged_events,
            "key_logs": merged_logs,
            "last_seen_at_turn": self.turn_count,
            "notes": notes or existing.get("notes", ""),
        }
        self._flush()

    def set_open_questions(self, questions: list[str]) -> None:
        self._data["working_memory"]["open_questions"] = questions[:MAX_OPEN_QUESTIONS]
        self._flush()

    def set_cluster_context(self, ctx: str) -> None:
        self._data["working_memory"]["cluster_context"] = ctx
        self._data["metadata"]["cluster_context"] = ctx
        self._flush()

    # ── Long-term ──────────────────────────────────────────────────────────────

    def update_long_term(self, summary: str) -> None:
        self._data["long_term"]["summary"] = summary
        self._data["long_term"]["last_summarized_at_turn"] = self.turn_count
        self._flush()

    def needs_summarization(self) -> bool:
        last = self._data["long_term"]["last_summarized_at_turn"]
        return (self.turn_count - last) >= SUMMARIZE_EVERY

    # ── Turn bookkeeping ───────────────────────────────────────────────────────

    def increment_turn(self) -> None:
        self._data["metadata"]["turn_count"] += 1
        self._data["metadata"]["updated_at"] = _now_iso()
        self._flush()

    # ── Internal ───────────────────────────────────────────────────────────────

    def _flush(self) -> None:
        self._store.save(self.session_id, self._data)

    @staticmethod
    def _migrate(raw: dict, model: str) -> dict:
        """向前兼容：对缺字段的旧格式数据补默认值。"""
        meta = raw.get("metadata", {})
        meta.setdefault("model", model)
        meta.setdefault("cluster_context", "")
        raw.setdefault("long_term", {"summary": "", "last_summarized_at_turn": 0})
        wm = raw.setdefault("working_memory", {})
        wm.setdefault("resources", {})
        wm.setdefault("open_questions", [])
        wm.setdefault("cluster_context", "")
        raw.setdefault("short_term", [])
        return raw
