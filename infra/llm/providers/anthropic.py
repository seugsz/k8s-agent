"""
infra/llm/providers/anthropic.py — Anthropic Claude provider

实现 LLMProvider Protocol，包装 anthropic SDK 的 messages.stream / messages.create。
负责把 vendor-neutral 的 CallParams / Message / ToolSpec 转成 anthropic 调用参数，
把 anthropic 返回的 events / response 转成域类型。

认证方式（互斥，按优先级）:
  1. auth_token  → Authorization: Bearer <token>   适用于内部代理 / 网关
  2. api_key     → x-api-key: <key>                标准 Anthropic API

环境变量:
  ANTHROPIC_AUTH_TOKEN   Bearer token（适用于代理/网关）
  ANTHROPIC_API_KEY      标准 API key
  ANTHROPIC_BASE_URL     自定义 endpoint
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import anthropic

from infra.llm.protocol import CallParams, Capability, ThinkingMode
from infra.llm.types import (
    CacheSegment, CompletionResult, ContentBlock, Message, MessageEnd,
    StreamEvent, TextBlock, TextDelta, ThinkingBlock, ThinkingDelta,
    ToolCallBlock, ToolCallDelta, ToolCallEnd, ToolCallStart, ToolResultBlock,
    ToolSpec, Usage,
)

DEFAULT_MODEL = "claude-opus-4-6"


@dataclass
class AnthropicConfig:
    """Anthropic 连接配置。"""
    model: str = DEFAULT_MODEL
    api_key: Optional[str] = None
    auth_token: Optional[str] = None
    base_url: Optional[str] = None

    @classmethod
    def from_env(cls, model: str = DEFAULT_MODEL, **overrides) -> "AnthropicConfig":
        cfg = cls(
            model=model,
            api_key=os.environ.get("ANTHROPIC_API_KEY"),
            auth_token=os.environ.get("ANTHROPIC_AUTH_TOKEN"),
            base_url=os.environ.get("ANTHROPIC_BASE_URL"),
        )
        for k, v in overrides.items():
            if v is not None and hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg

    def validate(self) -> None:
        if self.api_key and self.auth_token:
            raise ValueError(
                "api_key 和 auth_token 互斥，只能设置其中一个。\n"
                "  - 标准 Anthropic API → 使用 ANTHROPIC_API_KEY\n"
                "  - 内部代理 / 网关   → 使用 ANTHROPIC_AUTH_TOKEN"
            )
        if not self.api_key and not self.auth_token:
            raise ValueError(
                "未配置认证信息，请设置以下环境变量之一：\n"
                "  ANTHROPIC_API_KEY    — 标准 Anthropic API key\n"
                "  ANTHROPIC_AUTH_TOKEN — 代理 / 网关 Bearer token"
            )

    def summary(self) -> str:
        auth = (
            f"auth_token=***{self.auth_token[-4:]}" if self.auth_token
            else f"api_key=***{self.api_key[-4:]}" if self.api_key
            else "NO AUTH"
        )
        url = self.base_url or "https://api.anthropic.com (default)"
        return f"model={self.model}  {auth}  base_url={url}"


class AnthropicProvider:
    """
    LLMProvider 实现：包装 anthropic SDK。

    capabilities = PROMPT_CACHE | NATIVE_THINKING | TOOL_RESULT_IS_ERROR
                  | PARALLEL_TOOL_CALLS | STREAM
    """

    name = "anthropic"
    capabilities = (
        Capability.PROMPT_CACHE
        | Capability.NATIVE_THINKING
        | Capability.TOOL_RESULT_IS_ERROR
        | Capability.PARALLEL_TOOL_CALLS
        | Capability.STREAM
    )

    def __init__(self, config: AnthropicConfig):
        config.validate()
        self.config = config
        self.model = config.model

        kwargs: dict[str, Any] = {}
        if config.api_key:
            kwargs["api_key"] = config.api_key
        if config.auth_token:
            kwargs["auth_token"] = config.auth_token
        if config.base_url:
            kwargs["base_url"] = config.base_url

        self._client = anthropic.Anthropic(**kwargs)

    # ── 公开 API ──────────────────────────────────────────────────────────────

    def stream(self, params: CallParams) -> Iterator[StreamEvent]:
        """归一化的流式事件迭代器。最后必 yield 一个 MessageEnd。"""
        kwargs = self._build_kwargs(params)
        with self._client.messages.stream(**kwargs) as anthropic_stream:
            # 累积 tool_use block 的 input json 片段，用于在 content_block_stop 时 yield ToolCallEnd
            current_tool_id: Optional[str] = None

            for event in anthropic_stream:
                etype = getattr(event, "type", None)

                if etype == "content_block_start":
                    block = event.content_block
                    btype = getattr(block, "type", None)
                    if btype == "tool_use":
                        current_tool_id = block.id
                        yield ToolCallStart(id=block.id, name=block.name)
                    # text / thinking 不需要 start 事件——直接通过 delta 流出

                elif etype == "content_block_delta":
                    delta = event.delta
                    dtype = getattr(delta, "type", None)
                    if dtype == "text_delta":
                        yield TextDelta(text=delta.text)
                    elif dtype == "input_json_delta":
                        # tool_use 的 input 参数增量
                        if current_tool_id:
                            yield ToolCallDelta(
                                id=current_tool_id,
                                partial_json=delta.partial_json,
                            )
                    elif dtype == "thinking_delta":
                        yield ThinkingDelta(text=delta.thinking)

                elif etype == "content_block_stop":
                    if current_tool_id:
                        yield ToolCallEnd(id=current_tool_id)
                        current_tool_id = None

            # 流结束后取完整结果，构造 MessageEnd（含完整 content + usage）
            final = anthropic_stream.get_final_message()
            yield MessageEnd(
                stop_reason=final.stop_reason or "",
                usage=_usage_from_anthropic(final.usage),
                content=_content_from_anthropic(final.content),
            )

    def complete(self, params: CallParams) -> CompletionResult:
        """非流式调用，用于 summarizer 等无工具的纯文本任务。"""
        kwargs = self._build_kwargs(params)
        response = self._client.messages.create(**kwargs)
        return CompletionResult(
            content=_content_from_anthropic(response.content),
            usage=_usage_from_anthropic(response.usage),
            stop_reason=response.stop_reason or "",
            raw=response,
        )

    # ── 内部：CallParams → anthropic kwargs ───────────────────────────────────

    def _build_kwargs(self, params: CallParams) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": params.max_tokens,
            "system": _system_to_anthropic(params.system),
            "messages": [_message_to_anthropic(m) for m in params.messages],
        }

        if params.tools:
            kwargs["tools"] = [_tool_to_anthropic(t) for t in params.tools]

        if params.thinking == ThinkingMode.AUTO:
            kwargs["thinking"] = {"type": "adaptive"}
        # ThinkingMode.OFF 或 None → 不传 thinking 字段

        # temperature 仅在显式偏离默认值时传，避免破坏 cache
        if params.temperature != 1.0:
            kwargs["temperature"] = params.temperature

        return kwargs


# ── 转换函数（vendor-neutral ↔ anthropic）────────────────────────────────────

def _system_to_anthropic(system: str | list[CacheSegment]) -> Any:
    """
    str        → 直接返回字符串
    segments  → 返回 anthropic content blocks list，cacheable=True 段加 cache_control
    """
    if isinstance(system, str):
        return system

    blocks: list[dict[str, Any]] = []
    for seg in system:
        block: dict[str, Any] = {"type": "text", "text": seg.text}
        if seg.cacheable:
            block["cache_control"] = {"type": "ephemeral"}
        blocks.append(block)
    return blocks


def _tool_to_anthropic(tool: ToolSpec) -> dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.input_schema,
    }


def _message_to_anthropic(msg: Message) -> dict[str, Any]:
    """Message → anthropic API 接受的 dict 格式。"""
    content = msg.content
    if isinstance(content, str):
        return {"role": msg.role, "content": content}

    # list[ContentBlock] 或 list[ToolResultBlock]
    items: list[dict[str, Any]] = []
    for item in content:
        if isinstance(item, TextBlock):
            items.append({"type": "text", "text": item.text})
        elif isinstance(item, ToolCallBlock):
            items.append({
                "type": "tool_use",
                "id": item.id,
                "name": item.name,
                "input": item.input,
            })
        elif isinstance(item, ThinkingBlock):
            block: dict[str, Any] = {"type": "thinking", "thinking": item.text}
            if item.signature:
                block["signature"] = item.signature
            items.append(block)
        elif isinstance(item, ToolResultBlock):
            entry: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": item.tool_use_id,
                "content": item.content,
            }
            if item.is_error:
                entry["is_error"] = True
            items.append(entry)
        elif isinstance(item, dict):
            # 容忍调用方直接传 anthropic 风格 dict（短期兼容 short_term 中已存的格式）
            items.append(item)
        else:
            raise TypeError(f"Unsupported content item type: {type(item).__name__}")

    return {"role": msg.role, "content": items}


def _content_from_anthropic(blocks: Any) -> list[ContentBlock]:
    """anthropic response.content → list[ContentBlock]"""
    result: list[ContentBlock] = []
    for b in blocks:
        btype = getattr(b, "type", None)
        if btype == "text":
            result.append(TextBlock(text=b.text))
        elif btype == "tool_use":
            result.append(ToolCallBlock(id=b.id, name=b.name, input=dict(b.input)))
        elif btype == "thinking":
            result.append(ThinkingBlock(
                text=getattr(b, "thinking", ""),
                signature=getattr(b, "signature", None),
            ))
        # 其他类型（如 redacted_thinking）暂时忽略，需要时再扩展
    return result


def _usage_from_anthropic(usage: Any) -> Usage:
    if usage is None:
        return Usage()
    return Usage(
        input_tokens=getattr(usage, "input_tokens", 0) or 0,
        output_tokens=getattr(usage, "output_tokens", 0) or 0,
        cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        cache_creation_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
    )
