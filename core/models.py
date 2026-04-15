"""
core/models.py — 领域数据模型

所有数据类都是不可变的值对象，不依赖任何 IO 层。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class ToolResult:
    """kubectl 执行结果（从 executor 返回的原始数据归一化后的形态）。"""
    stdout: str
    stderr: str
    returncode: int

    @property
    def is_error(self) -> bool:
        return self.returncode != 0

    @property
    def is_timeout(self) -> bool:
        return self.returncode == -1 and "timed out" in self.stderr.lower()

    def format(self, max_bytes: int = 524_288) -> str:
        """
        转成供 Claude tool_result content 使用的字符串。
        超过 max_bytes 时截断。
        """
        parts: list[str] = []
        stdout = self.stdout.rstrip()
        stderr = self.stderr.rstrip()

        if stdout:
            parts.append(stdout)
        if stderr:
            parts.append(f"[stderr]: {stderr}")
        if self.is_error:
            parts.append(f"[exit code: {self.returncode}]")

        content = "\n".join(parts) if parts else "(no output)"

        if len(content.encode()) > max_bytes:
            content = content.encode()[:max_bytes].decode(errors="ignore") + \
                      "\n[output truncated]"
        return content


@dataclass
class DispatchResult:
    """工具派发的最终结果，包含 Claude 可用的内容和错误标志。"""
    content: str
    is_error: bool
    tool_name: str
    status: str   # success | error | safety_rejected | validation_error


@dataclass
class SessionSnapshot:
    """用于 API 响应的会话摘要（只读视图）。"""
    session_id: str
    turn_count: int
    model: str
    cluster_context: str
    created_at: str
    updated_at: str
    working_memory: dict
    long_term_summary: str
