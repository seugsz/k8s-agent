"""
infra/store.py — 会话 JSON 持久化

纯 IO 层：读写磁盘，不包含业务逻辑。
SessionMemory 通过此类操作磁盘，不直接操作文件系统。
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Optional

SESSIONS_DIR = Path.home() / ".k8s-agent" / "sessions"
_lock = threading.Lock()


class SessionStore:
    def __init__(self, base_dir: Path = SESSIONS_DIR):
        self._dir = base_dir
        self._dir.mkdir(parents=True, exist_ok=True)

    def path(self, session_id: str) -> Path:
        return self._dir / f"{session_id}.json"

    def exists(self, session_id: str) -> bool:
        return self.path(session_id).exists()

    def load(self, session_id: str) -> dict:
        p = self.path(session_id)
        if not p.exists():
            raise FileNotFoundError(f"Session '{session_id}' not found in {self._dir}")
        return json.loads(p.read_text(encoding="utf-8"))

    def save(self, session_id: str, data: dict) -> None:
        """Atomic write via tmp file."""
        p = self.path(session_id)
        tmp = p.with_suffix(".tmp")
        with _lock:
            tmp.write_text(
                json.dumps(data, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            tmp.replace(p)

    def list_all(self) -> list[dict]:
        """Return metadata dicts for all sessions, newest first."""
        result = []
        for p in sorted(self._dir.glob("*.json"),
                        key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                result.append(data.get("metadata", {}))
            except Exception:
                pass
        return result

    def delete(self, session_id: str) -> None:
        p = self.path(session_id)
        if p.exists():
            p.unlink()


# 默认单例，供 memory 层使用
default_store = SessionStore()
