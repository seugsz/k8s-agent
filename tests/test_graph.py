"""
tests/test_graph.py — agent/graph.py 图拓扑与节点集成测试

用假 LLMProvider（脚本化按轮吐不同响应）+ MemorySaver，全程不碰真实 API / kubectl。
ToolDispatcher 通过 monkeypatch run_kubectl 隔离。

验证:
  1. 单非工具轮：agent → memory_update → summarize → END，返回文本
  2. 单工具轮：agent → tools → memory_update → agent → ... → END
  3. memory_update：解析 ```memory-update``` block 写入 working_memory state
  4. after_memory_update 回边：工具轮后回 agent，终止轮进 summarize
  5. checkpointer：同 thread_id 跨 invoke 累积 turn_count / messages
"""
from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

import agent.graph as graphmod
from agent.graph import build_graph, empty_working_memory
from infra.llm.protocol import Capability
from infra.llm.types import (
    CompletionResult, MessageEnd, TextBlock, TextDelta,
    ToolCallBlock, ToolCallStart, ToolCallDelta, Usage,
)


class ScriptedProvider:
    """按调用次序逐轮吐预设响应。

    stream() 与 complete() 共用同一个 turn 计数器并从同一脚本取数：
    agent 节点用 invoke（→ _generate → complete），所以 complete 必须honor脚本。
    complete 从该轮的 MessageEnd 取 content/usage/stop_reason。
    """

    name = "scripted"
    model = "scripted-model"
    capabilities = Capability.STREAM

    def __init__(self, turns: list[list]):
        self._turns = turns
        self._i = 0

    def _next(self) -> list:
        evs = self._turns[self._i]
        self._i += 1
        return evs

    def stream(self, params):
        yield from self._next()

    def complete(self, params) -> CompletionResult:
        evs = self._next()
        end = [e for e in evs if isinstance(e, MessageEnd)][-1]
        return CompletionResult(content=list(end.content), usage=end.usage,
                                stop_reason=end.stop_reason)


class DummySummarizer:
    """summarize 节点用，永远返回固定摘要，不消耗主脚本。"""

    name = "dummy-sum"
    model = "dummy-sum"
    capabilities = Capability.NONE if hasattr(Capability, "NONE") else Capability.STREAM

    def stream(self, params):
        yield MessageEnd(stop_reason="end_turn", usage=Usage(),
                         content=[TextBlock(text="SUMMARY")])

    def complete(self, params) -> CompletionResult:
        return CompletionResult(content=[TextBlock(text="SUMMARY")],
                                usage=Usage(), stop_reason="end_turn")


def _text_turn(text: str) -> list:
    return [
        TextDelta(text=text),
        MessageEnd(stop_reason="end_turn", usage=Usage(input_tokens=1, output_tokens=1),
                   content=[TextBlock(text=text)]),
    ]


def _tool_turn(text: str, tool_id: str, command: str) -> list:
    return [
        TextDelta(text=text),
        ToolCallStart(id=tool_id, name="kubectl_run"),
        ToolCallDelta(id=tool_id, partial_json='{"command":"%s"}' % command),
        MessageEnd(
            stop_reason="tool_use", usage=Usage(input_tokens=1, output_tokens=1),
            content=[TextBlock(text=text),
                     ToolCallBlock(id=tool_id, name="kubectl_run", input={"command": command})],
        ),
    ]


def _init_state(session_id="s-test") -> dict:
    return {
        "messages": [], "working_memory": empty_working_memory(),
        "long_term_summary": "", "last_summarized_turn": 0,
        "turn_count": 1, "session_id": session_id, "model": "scripted-model",
        "tool_index": 0,
    }


@pytest.fixture(autouse=True)
def _fake_kubectl(monkeypatch):
    """隔离真实 kubectl：run_kubectl 返回固定成功结果。"""
    from core.models import ToolResult
    monkeypatch.setattr(
        "agent.tools.run_kubectl",
        lambda cmd, **kw: ToolResult(stdout=f"output of: {cmd}", stderr="", returncode=0),
    )


def _invoke(graph, state, cfg):
    out = state | {"messages": [HumanMessage(state_q := "q")] }
    return graph.invoke(out, cfg)


# ── 1. 单非工具轮 ────────────────────────────────────────────────────────────────

def test_single_text_turn():
    provider = ScriptedProvider([_text_turn("Hello, here is your answer.")])
    graph = build_graph(provider, summarizer_provider=DummySummarizer(), checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "t1"}}
    out = graph.invoke(_init_state() | {"messages": [HumanMessage("hi")]}, cfg)
    last = out["messages"][-1]
    assert isinstance(last, AIMessage)
    assert "answer" in last.content


# ── 2 + 4. 单工具轮 + 回边 ──────────────────────────────────────────────────────

def test_tool_turn_loops_back_then_finalizes():
    provider = ScriptedProvider([
        _tool_turn("Let me check.", "tA", "get pods"),   # 轮1：调工具
        _text_turn("All pods are healthy."),             # 轮2：终结
    ])
    graph = build_graph(provider, summarizer_provider=DummySummarizer(), checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "t2"}}
    out = graph.invoke(_init_state() | {"messages": [HumanMessage("check pods")]}, cfg)

    kinds = [type(m).__name__ for m in out["messages"]]
    # 应包含 Human, AI(tool), Tool, AI(final)
    assert "ToolMessage" in kinds
    assert isinstance(out["messages"][-1], AIMessage)
    assert "healthy" in out["messages"][-1].content
    # provider 被调用两次（工具轮 + 终结轮）
    assert provider._i == 2


# ── 3. memory_update 写入 working_memory ─────────────────────────────────────────

def test_memory_update_populates_working_memory():
    mem_block = (
        "Diagnosis:\n"
        "```memory-update\n"
        "resource: pod/default/nginx-abc\n"
        "status: CrashLoopBackOff\n"
        "events:\n"
        "  - Back-off restarting failed container\n"
        "notes: container exits with code 1\n"
        "```\n"
    )
    provider = ScriptedProvider([_text_turn(mem_block)])
    graph = build_graph(provider, summarizer_provider=DummySummarizer(), checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "t3"}}
    out = graph.invoke(_init_state() | {"messages": [HumanMessage("diagnose nginx")]}, cfg)

    resources = out["working_memory"]["resources"]
    assert "default/pod/nginx-abc" in resources, resources
    r = resources["default/pod/nginx-abc"]
    assert r["status"] == "CrashLoopBackOff"
    assert any("Back-off" in e for e in r["key_events"])
    assert "code 1" in r["notes"]


# ── 5. checkpointer 跨 invoke 累积 ──────────────────────────────────────────────

def test_checkpointer_accumulates_across_invokes():
    provider = ScriptedProvider([_text_turn("first"), _text_turn("second")])
    graph = build_graph(provider, summarizer_provider=DummySummarizer(), checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "t4"}}

    graph.invoke(_init_state() | {"messages": [HumanMessage("q1")]}, cfg)
    # 第二轮：turn_count 递增，messages 累积（add_messages append）
    out2 = graph.invoke({"messages": [HumanMessage("q2")], "turn_count": 2}, cfg)

    human_count = sum(1 for m in out2["messages"] if isinstance(m, HumanMessage))
    assert human_count == 2
    assert out2["turn_count"] == 2
