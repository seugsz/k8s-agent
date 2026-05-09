"""
infra/llm — LLM 抽象层

本包对外提供：
  - LLMProvider Protocol + Capability 标志
  - 域类型（ContentBlock/Message/ToolSpec/StreamEvent/CompletionResult/...）
  - create_provider_for_role(role) 工厂
  - AnthropicProvider 内置实现

迁移期还导出旧 `LLMClient` / `LLMConfig`（来自 _legacy.py），
让现有 `from infra.llm import LLMClient` 继续工作；新代码请用 LLMProvider。
"""
from __future__ import annotations

# ── 域类型 ──────────────────────────────────────────────────────────────────
from infra.llm.types import (
    CacheSegment,
    CompletionResult,
    ContentBlock,
    Message,
    MessageEnd,
    StreamEvent,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
    ToolCallBlock,
    ToolCallDelta,
    ToolCallEnd,
    ToolCallStart,
    ToolResultBlock,
    ToolSpec,
    Usage,
)

# ── Protocol & 调用参数 ────────────────────────────────────────────────────
from infra.llm.protocol import (
    CallParams,
    Capability,
    LLMProvider,
    ThinkingMode,
    collect_final,
)

# ── Provider 工厂 ───────────────────────────────────────────────────────────
from infra.llm.factory import create_provider_for_role
from infra.llm.providers.anthropic import AnthropicConfig, AnthropicProvider

# ── Legacy 兼容（迁移期保留）────────────────────────────────────────────────
from infra.llm._legacy import LLMClient, LLMConfig

__all__ = [
    # Domain types
    "CacheSegment", "CompletionResult", "ContentBlock", "Message", "MessageEnd",
    "StreamEvent", "TextBlock", "TextDelta", "ThinkingBlock", "ThinkingDelta",
    "ToolCallBlock", "ToolCallDelta", "ToolCallEnd", "ToolCallStart",
    "ToolResultBlock", "ToolSpec", "Usage",
    # Protocol
    "CallParams", "Capability", "LLMProvider", "ThinkingMode", "collect_final",
    # Factory & providers
    "AnthropicConfig", "AnthropicProvider", "create_provider_for_role",
    # Legacy
    "LLMClient", "LLMConfig",
]
