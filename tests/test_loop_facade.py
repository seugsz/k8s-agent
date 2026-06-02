"""
tests/test_loop_facade.py — K8sAgent 门面集成测试

用 monkeypatch 把以下三处替换为测试替身，全程不碰真实 API / kubectl / 用户主目录：
  - agent.loop._get_checkpointer  → 临时文件 SqliteSaver
  - agent.loop.create_provider_for_role → ScriptedProvider
  - agent.loop.default_index / agent.graph 间接用到的 → 临时 SessionIndex
  - agent.loop._seed_cluster_context → 固定值
  - agent.loop.create_retriever_if_enabled → None

验证:
  new_session 种入初始 state；chat 累积 turn_count；to_dict() 形态；
  list_sessions 读索引；resume_session 恢复同一会话。
"""
from __future__ import annotations

import sqlite3
import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

import agent.loop as loopmod
from agent.loop import K8sAgent
from infra.session_index import SessionIndex
from infra.llm.protocol import Capability
from infra.llm.types import CompletionResult, MessageEnd, TextBlock, TextDelta, Usage


class ScriptedProvider:
    name = "scripted"
    model = "scripted-model"
    capabilities = Capability.STREAM

    class _Client:
        api_key = "sk-test"

    def __init__(self):
        self._client = self._Client()

    def stream(self, params):
        yield TextDelta(text="answer")
        yield MessageEnd(stop_reason="end_turn", usage=Usage(input_tokens=2, output_tokens=1),
                         content=[TextBlock(text="answer")])

    def complete(self, params) -> CompletionResult:
        return CompletionResult(content=[TextBlock(text="answer")],
                                usage=Usage(input_tokens=2, output_tokens=1),
                                stop_reason="end_turn")


@pytest.fixture
def wired(tmp_path, monkeypatch):
    # 临时 checkpointer
    conn = sqlite3.connect(str(tmp_path / "cp.sqlite"), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    monkeypatch.setattr(loopmod, "_checkpointer", saver)
    monkeypatch.setattr(loopmod, "_get_checkpointer", lambda: saver)

    # 临时 index（同时替换 loop 与 session_index 模块的单例引用）
    idx = SessionIndex(tmp_path / "idx.sqlite")
    monkeypatch.setattr(loopmod, "default_index", idx)

    # provider / retriever / cluster seed
    monkeypatch.setattr(loopmod, "create_provider_for_role",
                        lambda *a, **k: ScriptedProvider())
    monkeypatch.setattr(loopmod, "create_retriever_if_enabled", lambda: None)
    monkeypatch.setattr(loopmod, "_seed_cluster_context", lambda: "test-cluster")
    return idx


def test_new_session_and_chat(wired):
    agent = K8sAgent.new_session(model="scripted-model")
    assert agent.turn_count == 0
    reply = agent.chat("hello")
    assert reply == "answer"
    assert agent.turn_count == 1

    # working_memory / to_dict 形态
    d = agent.mem.to_dict()
    assert d["metadata"]["session_id"] == agent.session_id
    assert d["metadata"]["turn_count"] == 1
    assert d["metadata"]["cluster_context"] == "test-cluster"
    assert d["metadata"]["model"] == "scripted-model"
    assert d["short_term"] == []


def test_turn_count_accumulates(wired):
    agent = K8sAgent.new_session(model="scripted-model")
    agent.chat("q1")
    agent.chat("q2")
    assert agent.turn_count == 2


def test_list_sessions(wired):
    a1 = K8sAgent.new_session(model="scripted-model")
    a1.chat("q")
    a2 = K8sAgent.new_session(model="scripted-model")
    sessions = K8sAgent.list_sessions()
    ids = {s["session_id"] for s in sessions}
    assert a1.session_id in ids and a2.session_id in ids


def test_resume_session(wired):
    a1 = K8sAgent.new_session(model="scripted-model")
    a1.chat("first")
    sid = a1.session_id

    resumed = K8sAgent.resume_session(sid)
    assert resumed.session_id == sid
    assert resumed.turn_count == 1  # 从 checkpoint 恢复
    # 继续对话累积
    resumed.chat("second")
    assert resumed.turn_count == 2


def test_resume_missing_raises(wired):
    with pytest.raises(FileNotFoundError):
        K8sAgent.resume_session("nonexistent-id")


def test_chat_streaming(wired):
    agent = K8sAgent.new_session(model="scripted-model")
    chunks = list(agent.chat_streaming("hi"))
    assert "answer" in "".join(chunks)
    assert agent.turn_count == 1
