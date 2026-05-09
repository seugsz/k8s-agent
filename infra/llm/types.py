"""
infra/llm/types.py — Vendor-neutral 域类型

跨 provider 通用的内容块、消息、流事件、调用结果定义。
所有 provider 实现都返回这些类型，agent 层不再直接接触 anthropic SDK 类型。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Union


# ── 内容块（assistant 输出 / 用户工具结果）────────────────────────────────────

@dataclass(frozen=True)
class TextBlock:
    text: str


@dataclass(frozen=True)
class ToolCallBlock:
    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class ThinkingBlock:
    text: str
    signature: str | None = None  # Anthropic encrypted thinking 的签名


ContentBlock = Union[TextBlock, ToolCallBlock, ThinkingBlock]


@dataclass(frozen=True)
class ToolResultBlock:
    """user 消息中包裹 tool_result 的 content 项。"""
    tool_use_id: str
    content: str
    is_error: bool = False


# ── 一条对话消息 ────────────────────────────────────────────────────────────

@dataclass
class Message:
    """
    Vendor-neutral 消息。

    content 三种形态：
      - str                          : 普通用户文本输入
      - list[ContentBlock]           : assistant 输出（含 text / tool_use / thinking）
      - list[ToolResultBlock]        : 工具调用回执（user 角色）
    """
    role: Literal["user", "assistant"]
    content: Union[str, list[ContentBlock], list[ToolResultBlock]]


# ── 工具规格 ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ToolSpec:
    """
    Vendor-neutral 工具定义。

    各 provider 在调用时把它转成自家格式（Anthropic / OpenAI 都用 JSON Schema）。
    """
    name: str
    description: str
    input_schema: dict[str, Any]


# ── Cache 分段 ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CacheSegment:
    """
    System prompt 的可缓存切片。

    cacheable=True 表示此段在多轮间不变，provider 可在此段尾部打 cache 标记。
    Anthropic prefix cache 按段落定位，要求 cacheable=True 的段必须在前面，
    且累计 ≥ 1024 tokens 才会真正命中 cache。
    """
    text: str
    cacheable: bool = False


# ── Token 用量 ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0      # Anthropic prompt cache 命中读出 token
    cache_creation_tokens: int = 0  # 首次 cache 写入 token


# ── 调用结果 ─────────────────────────────────────────────────────────────────

@dataclass
class CompletionResult:
    """
    一次 LLM 调用的最终结果（流式与非流式共用）。

    raw 字段保留 SDK 原始 response，便于调试 / provider 专有字段访问。
    """
    content: list[ContentBlock]
    usage: Usage
    stop_reason: str
    raw: Any = None


# ── 流式事件（归一化）────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolCallStart:
    id: str
    name: str


@dataclass(frozen=True)
class ToolCallDelta:
    id: str
    partial_json: str  # JSON 参数的增量片段，调用方需要累积拼接


@dataclass(frozen=True)
class ToolCallEnd:
    id: str


@dataclass(frozen=True)
class ThinkingDelta:
    text: str


@dataclass(frozen=True)
class MessageEnd:
    """流的最后一个事件，携带 stop_reason + 完整 usage。"""
    stop_reason: str
    usage: Usage
    content: list[ContentBlock] = field(default_factory=list)


StreamEvent = Union[
    TextDelta, ToolCallStart, ToolCallDelta, ToolCallEnd,
    ThinkingDelta, MessageEnd,
]
