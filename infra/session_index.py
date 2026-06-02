"""
infra/session_index.py — 会话元数据索引（sqlite）

为什么需要它:
  迁移到 LangGraph checkpointer 后，对话与 State 按 thread_id 存进
  checkpoints.sqlite。但 SqliteSaver 不便「列出所有会话 + 元数据」
  （turn_count / updated_at / cluster_context），而 CLI --list-sessions
  和 server GET /sessions 需要这张表格。

  本模块在同一个 ~/.k8s-agent 目录下维护一张轻量索引表，门面每轮结束后 upsert，
  list_all() 按 updated_at 倒序返回，喂给现有渲染逻辑（字段对齐旧 SessionStore
  metadata：session_id / turn_count / updated_at / cluster_context / model /
  created_at）。

纯标准库 sqlite3，不依赖 langgraph / langchain。
"""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

INDEX_DIR = Path.home() / ".k8s-agent"
INDEX_PATH = INDEX_DIR / "session_index.sqlite"

_lock = threading.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionIndex:
    """会话元数据索引。线程安全（单连接 + 锁 + check_same_thread=False）。"""

    def __init__(self, db_path: Path = INDEX_PATH):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with _lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_index (
                    session_id      TEXT PRIMARY KEY,
                    model           TEXT NOT NULL DEFAULT '',
                    created_at      TEXT NOT NULL DEFAULT '',
                    updated_at      TEXT NOT NULL DEFAULT '',
                    turn_count      INTEGER NOT NULL DEFAULT 0,
                    cluster_context TEXT NOT NULL DEFAULT ''
                )
                """
            )
            self._conn.commit()

    # ── 写 ──────────────────────────────────────────────────────────────────────

    def create(self, session_id: str, model: str, cluster_context: str = "") -> None:
        """新会话：插入索引行（created_at = updated_at = now）。已存在则忽略。"""
        now = _now_iso()
        with _lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO session_index
                    (session_id, model, created_at, updated_at, turn_count, cluster_context)
                VALUES (?, ?, ?, ?, 0, ?)
                """,
                (session_id, model, now, now, cluster_context),
            )
            self._conn.commit()

    def touch(
        self,
        session_id: str,
        *,
        turn_count: int,
        cluster_context: str | None = None,
        model: str | None = None,
    ) -> None:
        """每轮结束后更新 turn_count / updated_at（可选 cluster_context / model）。

        若行不存在（如迁移遗漏）则补插一行。
        """
        now = _now_iso()
        with _lock:
            cur = self._conn.execute(
                "SELECT cluster_context, model, created_at FROM session_index WHERE session_id = ?",
                (session_id,),
            )
            row = cur.fetchone()
            if row is None:
                self._conn.execute(
                    """
                    INSERT INTO session_index
                        (session_id, model, created_at, updated_at, turn_count, cluster_context)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (session_id, model or "", now, now, turn_count, cluster_context or ""),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE session_index
                       SET turn_count = ?, updated_at = ?, cluster_context = ?, model = ?
                     WHERE session_id = ?
                    """,
                    (
                        turn_count,
                        now,
                        cluster_context if cluster_context is not None else row["cluster_context"],
                        model if model is not None else row["model"],
                        session_id,
                    ),
                )
            self._conn.commit()

    # ── 读 ──────────────────────────────────────────────────────────────────────

    def get(self, session_id: str) -> dict | None:
        with _lock:
            cur = self._conn.execute(
                "SELECT * FROM session_index WHERE session_id = ?", (session_id,)
            )
            row = cur.fetchone()
        return dict(row) if row else None

    def list_all(self) -> list[dict]:
        """所有会话元数据，updated_at 倒序（最新在前）。字段对齐旧 metadata。"""
        with _lock:
            cur = self._conn.execute(
                "SELECT * FROM session_index ORDER BY updated_at DESC"
            )
            return [dict(r) for r in cur.fetchall()]

    def exists(self, session_id: str) -> bool:
        return self.get(session_id) is not None


# 默认单例
default_index = SessionIndex()
