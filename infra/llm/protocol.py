"""
infra/llm/protocol.py — LLMProvider Protocol + 调用参数

所有 provider 实现一个相同接口（stream / complete），agent 层只依赖此抽象。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, Flag, auto
from typing import Iterator, Protocol, runtime_checkable

from infra.llm.types import (
    CacheSegment, CompletionResult, Message, StreamEvent, ToolSpec,
)


class Capability(Flag):
    """
    Provider 能力标志。

    调用方根据 capabilities 协商：例如不支持 PROMPT_CACHE 的 provider 上，
    可以把 list[CacheSegment] 合并为单字符串再传入。
    """
    NONE                  = 0
    PROMPT_CACHE          = auto()  # 系统提示前缀缓存（Anthropic / OpenAI 自动 / DeepSeek）
    NATIVE_THINKING       = auto()  # Claude adaptive / o1 / DeepSeek-R1 等
    TOOL_RESULT_IS_ERROR  = auto()  # tool_result 支持 is_error 字段（仅 Anthropic）
    PARALLEL_TOOL_CALLS   = auto()  # 一次回复中并行返回多个 tool_use
    STREAM                = auto()  # 流式响应


class ThinkingMode(Enum):
    """
    思考模式抽象。

    AUTO 在不支持 NATIVE_THINKING 的 provider 上**静默忽略**（用户已确认）。
    """
    OFF = "off"
    AUTO = "auto"


@dataclass
class CallParams:
    """
    一次 LLM 调用的全部参数。

    system 既可以是 str（简单场景）也可以是 list[CacheSegment]（让 provider
    决定哪些段落参与 prefix cache）。
    """
    system: str | list[CacheSegment]
    messages: list[Message]
    tools: list[ToolSpec] = field(default_factory=list)
    max_tokens: int = 8192
    thinking: ThinkingMode | None = None
    temperature: float = 1.0


@runtime_checkable
class LLMProvider(Protocol):
    """
    所有 provider 必须实现的接口。

    属性:
        name           : provider 名（"anthropic" / "openai" / ...）
        model          : 使用的模型 ID
        capabilities   : 该 provider 的能力位

    方法:
        stream(params) -> Iterator[StreamEvent]
            归一化的流式事件迭代器。最后一个事件必须是 MessageEnd。
            实现层用 try/finally 包住底层 SDK 的 context manager，
            对调用方暴露纯迭代器（统一接口形状）。

        complete(params) -> CompletionResult
            同步一次性调用，用于无需流式的场景（如 summarizer）。
    """

    name: str
    model: str
    capabilities: Capability

    def stream(self, params: CallParams) -> Iterator[StreamEvent]: ...

    def complete(self, params: CallParams) -> CompletionResult: ...


def collect_final(events: Iterator[StreamEvent]) -> CompletionResult:
    """
    把流式事件汇总成 CompletionResult。

    对应当前 anthropic SDK 的 stream.get_final_message() 心智模型——
    yield 完所有事件后，调用方可以用此辅助函数拿到完整结果。

    使用：
        events_list = list(provider.stream(params))     # 已逐 event 处理过
        # 但调用方通常已经收集了 content_blocks 自己组装；
        # 此函数从 MessageEnd 中读 content 字段（provider 在最后塞入完整 content）。

    设计取舍：调用方有两种用法
      1. 边迭代边消费 TextDelta / ToolCallEnd 用于 UI；最后从 MessageEnd 拿汇总结果
      2. 不关心流式 → list(stream()) 后用此 helper 抽取 MessageEnd
    """
    from infra.llm.types import MessageEnd  # 局部 import 避免循环依赖

    last_message_end: MessageEnd | None = None
    for event in events:
        if isinstance(event, MessageEnd):
            last_message_end = event

    if last_message_end is None:
        raise RuntimeError(
            "Stream ended without MessageEnd event — provider implementation bug."
        )

    return CompletionResult(
        content=list(last_message_end.content),
        usage=last_message_end.usage,
        stop_reason=last_message_end.stop_reason,
    )
