"""
tests/test_langchain_adapter.py — ProviderChatModel 单测

用假的 LLMProvider 喂脚本化事件，验证三个最易翻车的转换：
  1. _stream 产出正确的 AIMessageChunk（text / tool_call_chunks / usage / thinking_blocks）
  2. _lc_to_callparams 往返：thinking signature、system CacheSegment、并行 tool_result
  3. _generate 非流式路径

不需要真实 anthropic API。
"""
from __future__ import annotations

import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from infra.llm.langchain_adapter import ProviderChatModel, _lc_messages_to_provider
from infra.llm.protocol import CallParams, Capability
from infra.llm.types import (
    CacheSegment,
    CompletionResult,
    MessageEnd,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ToolCallBlock,
    ToolCallDelta,
    ToolCallStart,
    Usage,
)


class FakeProvider:
    """脚本化 LLMProvider：stream 吐预设事件，complete 吐预设结果。"""

    name = "fake"
    model = "fake-model"
    capabilities = Capability.STREAM

    def __init__(self, stream_events=None, complete_result=None):
        self._events = stream_events or []
        self._complete = complete_result
        self.last_params: CallParams | None = None

    def stream(self, params: CallParams):
        self.last_params = params
        yield from self._events

    def complete(self, params: CallParams) -> CompletionResult:
        self.last_params = params
        return self._complete


# ── _stream 组装 ────────────────────────────────────────────────────────────────

def test_stream_text_and_tool_and_usage():
    events = [
        TextDelta(text="Hello "),
        TextDelta(text="world"),
        ToolCallStart(id="t1", name="kubectl_run"),
        ToolCallDelta(id="t1", partial_json='{"command":'),
        ToolCallDelta(id="t1", partial_json='"get pods"}'),
        MessageEnd(
            stop_reason="tool_use",
            usage=Usage(input_tokens=10, output_tokens=5,
                        cache_read_tokens=7, cache_creation_tokens=3),
            content=[
                TextBlock(text="Hello world"),
                ToolCallBlock(id="t1", name="kubectl_run", input={"command": "get pods"}),
            ],
        ),
    ]
    model = ProviderChatModel(provider=FakeProvider(stream_events=events))

    chunks = list(model._stream([HumanMessage("hi")]))
    merged = chunks[0].message
    for c in chunks[1:]:
        merged = merged + c.message

    assert merged.content == "Hello world"
    assert len(merged.tool_calls) == 1
    assert merged.tool_calls[0]["name"] == "kubectl_run"
    assert merged.tool_calls[0]["args"] == {"command": "get pods"}
    assert merged.usage_metadata["input_tokens"] == 10
    assert merged.usage_metadata["input_token_details"]["cache_read"] == 7
    assert merged.usage_metadata["input_token_details"]["cache_creation"] == 3


def test_stream_preserves_thinking_signature():
    events = [
        TextDelta(text="answer"),
        MessageEnd(
            stop_reason="end_turn",
            usage=Usage(input_tokens=1, output_tokens=1),
            content=[
                ThinkingBlock(text="let me think", signature="sig-abc"),
                TextBlock(text="answer"),
            ],
        ),
    ]
    model = ProviderChatModel(provider=FakeProvider(stream_events=events))
    chunks = list(model._stream([HumanMessage("q")]))
    merged = chunks[0].message
    for c in chunks[1:]:
        merged = merged + c.message

    tb = merged.additional_kwargs["thinking_blocks"]
    assert tb == [{"thinking": "let me think", "signature": "sig-abc"}]


# ── 出向转换 ────────────────────────────────────────────────────────────────────

def test_system_segments_reach_callparams():
    """system_segments（bind 传入）应原样进 CallParams.system，prompt cache 不丢。"""
    model = ProviderChatModel(provider=FakeProvider())
    segs = [CacheSegment(text="rules", cacheable=True),
            CacheSegment(text="ctx", cacheable=False)]
    params = model._lc_to_callparams([HumanMessage("hi")], system_segments=segs)
    assert params.system == segs


def test_system_falls_back_to_string():
    model = ProviderChatModel(provider=FakeProvider())
    params = model._lc_to_callparams([SystemMessage("be nice"), HumanMessage("hi")])
    assert params.system == "be nice"


def test_thinking_roundtrip_into_provider_message():
    """AIMessage 含 thinking_blocks → provider 消息里 thinking 块带 signature 且排在最前。"""
    ai = AIMessage(
        content="visible text",
        tool_calls=[{"name": "kubectl_run", "args": {"command": "get pods"},
                     "id": "t1", "type": "tool_call"}],
        additional_kwargs={"thinking_blocks": [{"thinking": "reasoning", "signature": "S1"}]},
    )
    msgs = _lc_messages_to_provider([HumanMessage("q"), ai])
    assistant = msgs[1]
    blocks = assistant.content
    assert blocks[0]["type"] == "thinking"
    assert blocks[0]["signature"] == "S1"
    assert blocks[1] == {"type": "text", "text": "visible text"}
    assert blocks[2]["type"] == "tool_use"
    assert blocks[2]["input"] == {"command": "get pods"}


def test_parallel_tool_results_coalesce():
    """连续多条 ToolMessage 合并为一条 user Message 的多个 tool_result，顺序保留。"""
    ai = AIMessage(
        content="",
        tool_calls=[
            {"name": "kubectl_run", "args": {"command": "get pods"}, "id": "a", "type": "tool_call"},
            {"name": "kubectl_run", "args": {"command": "get svc"}, "id": "b", "type": "tool_call"},
        ],
    )
    tm1 = ToolMessage(content="pods output", tool_call_id="a", status="success")
    tm2 = ToolMessage(content="boom", tool_call_id="b", status="error")
    msgs = _lc_messages_to_provider([HumanMessage("q"), ai, tm1, tm2])

    # [user, assistant, user(tool_results)]
    assert len(msgs) == 3
    results = msgs[2].content
    assert msgs[2].role == "user"
    assert len(results) == 2
    assert results[0]["tool_use_id"] == "a"
    assert "is_error" not in results[0]
    assert results[1]["tool_use_id"] == "b"
    assert results[1]["is_error"] is True


# ── _generate 非流式 ─────────────────────────────────────────────────────────────

def test_generate_non_streaming():
    result = CompletionResult(
        content=[TextBlock(text="done"),
                 ToolCallBlock(id="t9", name="kubectl_run", input={"command": "version"})],
        usage=Usage(input_tokens=2, output_tokens=4),
        stop_reason="tool_use",
    )
    model = ProviderChatModel(provider=FakeProvider(complete_result=result))
    chat_result = model._generate([HumanMessage("v")])
    ai = chat_result.generations[0].message
    assert ai.content == "done"
    assert ai.tool_calls[0]["name"] == "kubectl_run"
    assert ai.usage_metadata["output_tokens"] == 4
