"""
infra/llm/langchain_adapter.py — 把 LLMProvider 包成 LangChain BaseChatModel

为什么需要它:
  LangGraph 的图节点用 LangChain 的 BaseChatModel 接口调用模型（invoke/stream），
  消息用 LangChain 的 BaseMessage。而本项目的 vendor-neutral LLMProvider
  说的是 CallParams / Message / ContentBlock 那套域类型。

  本模块是两者之间的「双向翻译膜」：
    出向 (LangChain → provider)  : _lc_to_callparams
    入向 (provider → LangChain)  : _stream / _generate 里组装 AIMessage(Chunk)

设计约束（见 DESIGN 计划文档）:
  1. 不引入 langchain-anthropic / ChatAnthropic —— 复用 AnthropicProvider。
  2. system prompt 必须以 list[CacheSegment] 形态直达 provider（prompt cache 不丢）：
     调用方用 model.bind(system_segments=[...]) 在调用时传入，
     适配器从 **kwargs 读取，绝不把它压成 SystemMessage 字符串。
  3. thinking signature 必须能穿过 State 持久化并在下一轮回程重新注入，
     否则 Anthropic 会 400。存放在 AIMessage.additional_kwargs["thinking_blocks"]。
  4. 并行工具：多个 ToolMessage 合并为一条 user Message 的多个 tool_result block，
     顺序对齐前一条 assistant 的 tool_use 顺序。
"""
from __future__ import annotations

from typing import Any, Iterator, Optional, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.ai import InputTokenDetails, UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import ConfigDict, Field

from infra.llm.protocol import CallParams, LLMProvider, ThinkingMode
from infra.llm.types import (
    CacheSegment,
    MessageEnd,
    Message as ProviderMessage,
    StreamEvent,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
    ToolCallBlock,
    ToolCallDelta,
    ToolCallStart,
    Usage,
)


class ProviderChatModel(BaseChatModel):
    """
    BaseChatModel 实现，内部委托给一个 LLMProvider。

    用法:
        model = ProviderChatModel(provider=anthropic_provider)
        bound = model.bind_tools(tool_specs)             # ToolSpec 直通
        resp  = bound.bind(system_segments=segments).invoke(messages)

    bind_tools / bind(system_segments=...) 都通过 Runnable 的 kwargs 透传机制
    把参数带到 _stream / _generate 的 **kwargs，避免修改 pydantic 字段。
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    provider: Any = Field(...)  # LLMProvider（Protocol，pydantic 不做校验）
    max_tokens: int = 8192
    thinking: ThinkingMode = ThinkingMode.AUTO
    temperature: float = 1.0

    # ── BaseChatModel 必需 ──────────────────────────────────────────────────────

    @property
    def _llm_type(self) -> str:
        prov_name = getattr(self.provider, "name", "provider")
        return f"provider-chat::{prov_name}"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "provider": getattr(self.provider, "name", "?"),
            "model": getattr(self.provider, "model", "?"),
            "max_tokens": self.max_tokens,
        }

    # ── 工具绑定 ────────────────────────────────────────────────────────────────

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any):
        """
        接收本项目的 list[ToolSpec]（调用方只会传 build_tool_specs 的结果）。

        透传到 _generate/_stream 的 kwargs["tools"]，不修改实例字段。
        ToolSpec 是 frozen dataclass，原样带过去由 _lc_to_callparams 直接放进
        CallParams.tools（provider 自己转成 anthropic 格式）。
        """
        return self.bind(tools=list(tools), **kwargs)

    # ── 同步生成（非流式，供 chat() 用）──────────────────────────────────────────

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        params = self._lc_to_callparams(messages, **kwargs)
        result = self.provider.complete(params)
        ai = _content_blocks_to_ai_message(result.content, result.usage)
        return ChatResult(generations=[ChatGeneration(message=ai)])

    # ── 流式生成 ────────────────────────────────────────────────────────────────

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        params = self._lc_to_callparams(messages, **kwargs)

        # 我们的 ToolCallDelta 只带 id，不带 index；LangChain 的 tool_call_chunks
        # 按 index 合并。这里维护 id→index 映射，在 ToolCallStart 时分配。
        tool_id_to_index: dict[str, int] = {}

        for event in self.provider.stream(params):  # type: ignore[attr-defined]
            chunk = self._event_to_chunk(event, tool_id_to_index, run_manager)
            if chunk is not None:
                yield chunk

    # ── 入向：单个 StreamEvent → ChatGenerationChunk ──────────────────────────────

    def _event_to_chunk(
        self,
        event: StreamEvent,
        tool_id_to_index: dict[str, int],
        run_manager: Optional[CallbackManagerForLLMRun],
    ) -> Optional[ChatGenerationChunk]:
        if isinstance(event, TextDelta):
            if run_manager:
                run_manager.on_llm_new_token(event.text)
            return ChatGenerationChunk(message=AIMessageChunk(content=event.text))

        if isinstance(event, ToolCallStart):
            idx = len(tool_id_to_index)
            tool_id_to_index[event.id] = idx
            return ChatGenerationChunk(message=AIMessageChunk(
                content="",
                tool_call_chunks=[{
                    "name": event.name,
                    "args": "",
                    "id": event.id,
                    "index": idx,
                    "type": "tool_call_chunk",
                }],
            ))

        if isinstance(event, ToolCallDelta):
            idx = tool_id_to_index.get(event.id, 0)
            return ChatGenerationChunk(message=AIMessageChunk(
                content="",
                tool_call_chunks=[{
                    "name": None,
                    "args": event.partial_json,
                    "id": event.id,
                    "index": idx,
                    "type": "tool_call_chunk",
                }],
            ))

        if isinstance(event, ThinkingDelta):
            # thinking 增量不进 content 通道（否则污染 CLI 打印的可见文本）。
            # 完整的 thinking（含 signature）在 MessageEnd 里统一拿到。
            return None

        if isinstance(event, MessageEnd):
            return self._message_end_chunk(event, tool_id_to_index)

        # ToolCallEnd 等：无需向 LangChain 发增量
        return None

    def _message_end_chunk(
        self, end: MessageEnd, tool_id_to_index: dict[str, int]
    ) -> ChatGenerationChunk:
        """
        MessageEnd 是权威来源：补全 thinking_blocks（含 signature）、usage、stop_reason。

        tool_calls 不在这里重发 —— 流式阶段的 ToolCallStart + ToolCallDelta 合并后
        已经是完整的 tool_call；若在此处按相同 index 再发一次，LangChain 会把 name/args
        字符串拼接（"kubectl_runkubectl_run" / 损坏的 JSON）。只有当某个 tool block
        在流式阶段从未出现过（罕见的非标准 provider）时，才在此补发。

        content 留空：文本增量已通过 TextDelta 逐块发出。
        """
        import json

        thinking_blocks = [
            {"thinking": b.text, "signature": b.signature}
            for b in end.content
            if isinstance(b, ThinkingBlock)
        ]

        tool_call_chunks = []
        for b in _tool_blocks(end.content):
            if b.id in tool_id_to_index:
                continue  # 已流式发出，跳过避免重复拼接
            idx = len(tool_id_to_index)
            tool_id_to_index[b.id] = idx
            tool_call_chunks.append({
                "name": b.name,
                "args": json.dumps(b.input),
                "id": b.id,
                "index": idx,
                "type": "tool_call_chunk",
            })

        additional_kwargs: dict[str, Any] = {}
        if thinking_blocks:
            additional_kwargs["thinking_blocks"] = thinking_blocks

        msg = AIMessageChunk(
            content="",
            additional_kwargs=additional_kwargs,
            tool_call_chunks=tool_call_chunks,
            usage_metadata=_usage_to_metadata(end.usage),
            response_metadata={"stop_reason": end.stop_reason},
        )
        return ChatGenerationChunk(message=msg)

    # ── 出向：LangChain messages → CallParams ─────────────────────────────────────

    def _lc_to_callparams(self, messages: list[BaseMessage], **kwargs: Any) -> CallParams:
        system = self._extract_system(messages, kwargs)
        provider_messages = _lc_messages_to_provider(messages)
        tools = kwargs.get("tools", [])
        return CallParams(
            system=system,
            messages=provider_messages,
            tools=list(tools),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
            thinking=kwargs.get("thinking", self.thinking),
            temperature=kwargs.get("temperature", self.temperature),
        )

    @staticmethod
    def _extract_system(
        messages: list[BaseMessage], kwargs: dict[str, Any]
    ) -> str | list[CacheSegment]:
        """
        system_segments（来自 model.bind(system_segments=...)）优先 —— 这是
        prompt cache 存活的唯一路径。否则降级：把所有 SystemMessage 文本拼成
        单个非缓存字符串。
        """
        segments = kwargs.get("system_segments")
        if segments:
            return list(segments)

        sys_texts = [
            m.content for m in messages
            if isinstance(m, SystemMessage) and isinstance(m.content, str)
        ]
        return "\n\n".join(sys_texts)


# ── 模块级转换辅助 ──────────────────────────────────────────────────────────────

def _tool_blocks(content: list) -> list[ToolCallBlock]:
    return [b for b in content if isinstance(b, ToolCallBlock)]


def _usage_to_metadata(usage: Usage) -> UsageMetadata:
    """provider Usage → LangChain UsageMetadata（保留 cache read/creation 明细）。"""
    return UsageMetadata(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.input_tokens + usage.output_tokens,
        input_token_details=InputTokenDetails(
            cache_read=usage.cache_read_tokens,
            cache_creation=usage.cache_creation_tokens,
        ),
    )


def _content_blocks_to_ai_message(content: list, usage: Usage) -> AIMessage:
    """provider 的 list[ContentBlock] → 一条完整 AIMessage（非流式路径）。"""
    import json

    text = "".join(b.text for b in content if isinstance(b, TextBlock))
    tool_calls = [
        {"name": b.name, "args": b.input, "id": b.id, "type": "tool_call"}
        for b in _tool_blocks(content)
    ]
    thinking_blocks = [
        {"thinking": b.text, "signature": b.signature}
        for b in content
        if isinstance(b, ThinkingBlock)
    ]
    additional_kwargs: dict[str, Any] = {}
    if thinking_blocks:
        additional_kwargs["thinking_blocks"] = thinking_blocks

    return AIMessage(
        content=text,
        tool_calls=tool_calls,
        additional_kwargs=additional_kwargs,
        usage_metadata=_usage_to_metadata(usage),
    )


def _lc_messages_to_provider(messages: list[BaseMessage]) -> list[ProviderMessage]:
    """
    LangChain 消息列表 → list[ProviderMessage]。

    关键点:
      - SystemMessage 已在 _extract_system 处理，这里跳过。
      - 连续的 ToolMessage 合并成一条 user Message（多个 tool_result block），
        顺序保留，满足 Anthropic「一个 assistant 回合的所有 tool_result 必须
        放在紧随其后的同一条 user 消息里」的要求。
      - AIMessage 还原 thinking（含 signature，排在 text/tool_use 之前）+ text + tool_use。
    """
    out: list[ProviderMessage] = []
    i = 0
    n = len(messages)
    while i < n:
        m = messages[i]

        if isinstance(m, SystemMessage):
            i += 1
            continue

        if isinstance(m, ToolMessage):
            # 收集连续 ToolMessage → 一条 user Message
            results: list[dict[str, Any]] = []
            while i < n and isinstance(messages[i], ToolMessage):
                tm = messages[i]
                entry: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": tm.tool_call_id,
                    "content": _stringify(tm.content),
                }
                if getattr(tm, "status", None) == "error":
                    entry["is_error"] = True
                results.append(entry)
                i += 1
            out.append(ProviderMessage(role="user", content=results))
            continue

        if isinstance(m, HumanMessage):
            out.append(ProviderMessage(role="user", content=_stringify(m.content)))
            i += 1
            continue

        if isinstance(m, AIMessage):
            out.append(ProviderMessage(role="assistant", content=_ai_to_blocks(m)))
            i += 1
            continue

        # 其它类型（罕见）：尽力转成字符串 user 消息
        out.append(ProviderMessage(role="user", content=_stringify(m.content)))
        i += 1

    return out


def _ai_to_blocks(m: AIMessage) -> list[dict[str, Any]]:
    """
    AIMessage → anthropic 风格 content block dict 列表。

    AnthropicProvider._message_to_anthropic 容忍 dict 形态 content item，
    所以这里直接发 dict，省去重复造 ContentBlock 实例。

    顺序：thinking（含 signature）→ text → tool_use。
    """
    blocks: list[dict[str, Any]] = []

    for tb in m.additional_kwargs.get("thinking_blocks", []):
        block: dict[str, Any] = {"type": "thinking", "thinking": tb.get("thinking", "")}
        if tb.get("signature"):
            block["signature"] = tb["signature"]
        blocks.append(block)

    text = _stringify(m.content)
    if text:
        blocks.append({"type": "text", "text": text})

    for tc in m.tool_calls:
        blocks.append({
            "type": "tool_use",
            "id": tc["id"],
            "name": tc["name"],
            "input": tc["args"],
        })

    return blocks


def _stringify(content: Any) -> str:
    """LangChain 消息 content 可能是 str 或 list[block]；归一成纯文本字符串。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)
    return str(content) if content is not None else ""
