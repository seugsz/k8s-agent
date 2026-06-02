"""
tests/test_migration.py — 旧 short_term dict → LangChain 消息 的反向转换测试

只测纯函数 _short_term_to_lc / _assistant_to_ai（不碰 checkpointer / 文件系统）。
验证迁移能忠实还原 user / assistant(text+tool_use+thinking) / tool_result。
"""
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from scripts.migrate_sessions_to_checkpoint import _short_term_to_lc


def test_user_text():
    msgs = _short_term_to_lc([{"role": "user", "content": "list pods"}])
    assert len(msgs) == 1
    assert isinstance(msgs[0], HumanMessage)
    assert msgs[0].content == "list pods"


def test_assistant_text_and_tool_use():
    short = [{
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Let me check."},
            {"type": "tool_use", "id": "t1", "name": "kubectl_run",
             "input": {"command": "get pods"}},
        ],
    }]
    msgs = _short_term_to_lc(short)
    assert isinstance(msgs[0], AIMessage)
    assert msgs[0].content == "Let me check."
    assert msgs[0].tool_calls[0]["name"] == "kubectl_run"
    assert msgs[0].tool_calls[0]["args"] == {"command": "get pods"}
    assert msgs[0].tool_calls[0]["id"] == "t1"


def test_assistant_thinking_preserved():
    short = [{
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "reason", "signature": "S1"},
            {"type": "text", "text": "answer"},
        ],
    }]
    msgs = _short_term_to_lc(short)
    tb = msgs[0].additional_kwargs["thinking_blocks"]
    assert tb == [{"thinking": "reason", "signature": "S1"}]


def test_tool_result_to_tool_message():
    short = [{
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "pods output"},
            {"type": "tool_result", "tool_use_id": "t2", "content": "err",
             "is_error": True},
        ],
    }]
    msgs = _short_term_to_lc(short)
    assert len(msgs) == 2
    assert all(isinstance(m, ToolMessage) for m in msgs)
    assert msgs[0].tool_call_id == "t1"
    assert msgs[0].status == "success"
    assert msgs[1].tool_call_id == "t2"
    assert msgs[1].status == "error"


def test_full_conversation_order():
    short = [
        {"role": "user", "content": "diagnose"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "checking"},
            {"type": "tool_use", "id": "a", "name": "kubectl_run",
             "input": {"command": "get pods"}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "a", "content": "out"},
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
    ]
    msgs = _short_term_to_lc(short)
    kinds = [type(m).__name__ for m in msgs]
    assert kinds == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
