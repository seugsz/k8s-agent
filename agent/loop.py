"""
agent/loop.py — K8sAgent 门面（LangGraph 编排）

历史:
  本文件曾是手写的 ReAct while 循环。现已迁移到 LangGraph：
  真正的编排在 agent/graph.py，本文件只保留一个瘦门面 K8sAgent，
  使 app/cli.py 与 app/server.py 几乎零改动。

K8sAgent 保留的公开 API（被 cli / server 依赖）:
  类方法 : new_session / resume_session / list_sessions
  方法   : chat / chat_streaming
  属性   : session_id / turn_count / max_iterations / llm / mem
  mem 子门面: working_memory / long_term_summary / to_dict()

持久化:
  对话历史 + working_memory + long_term_summary 存进 LangGraph SqliteSaver
  （~/.k8s-agent/checkpoints.sqlite），按 thread_id=session_id 隔离。
  会话元数据（turn_count / updated_at / cluster_context）另存 session_index
  供 list_sessions 渲染。
"""
from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Optional

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError

from infra.llm import LLMProvider, create_provider_for_role
from infra.kubectl import run_kubectl
from infra.retriever import create_retriever_if_enabled
from infra.session_index import default_index
from agent.graph import build_graph, empty_working_memory
from observe.metrics import recorder

CHECKPOINT_PATH = Path.home() / ".k8s-agent" / "checkpoints.sqlite"
DEFAULT_MODEL = "claude-opus-4-6"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── 进程级共享 checkpointer ───────────────────────────────────────────────────
# graph 本身无状态、按 thread_id 隔离会话，可全进程复用；checkpointer 持有
# 一个长连接的 sqlite3.Connection（check_same_thread=False + 内部锁，适配
# server 的线程池场景）。

_checkpointer: Optional[SqliteSaver] = None


def _get_checkpointer() -> SqliteSaver:
    global _checkpointer
    if _checkpointer is None:
        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(CHECKPOINT_PATH), check_same_thread=False)
        _checkpointer = SqliteSaver(conn)
        _checkpointer.setup()
    return _checkpointer


def _seed_cluster_context() -> str:
    """开新会话时探测当前 kube context（失败不致命）。"""
    try:
        result = run_kubectl("config current-context", timeout=5)
        ctx = result.stdout.strip()
        if ctx and not result.is_error:
            return ctx
    except Exception:
        pass
    return ""


# ── K8sAgent 门面 ─────────────────────────────────────────────────────────────

class K8sAgent:
    """ReAct 对话门面，编排委托给 LangGraph（agent/graph.py）。"""

    def __init__(
        self,
        session_id: str,
        provider: LLMProvider,
        *,
        max_iterations: int = 20,
        retriever=None,
        summarizer_provider: Optional[LLMProvider] = None,
        initial_state: Optional[dict] = None,
    ):
        self._session_id = session_id
        self.llm = provider  # 保留 .llm，CLI /reset 用 agent.llm._client.api_key
        self.max_iterations = max_iterations
        self._checkpointer = _get_checkpointer()
        self._graph = build_graph(
            provider,
            retriever=retriever,
            summarizer_provider=summarizer_provider,
            checkpointer=self._checkpointer,
        )
        # recursion_limit ≈ 2*max_iterations + buffer（一轮工具 = agent+tools+memory_update 多个超步）
        self._cfg = {
            "configurable": {"thread_id": session_id},
            "recursion_limit": 2 * max_iterations + 2,
        }
        self.mem = _MemFacade(self._graph, self._cfg, session_id, provider.model)

        # 新会话：种入初始 state（仅当该 thread 尚无 checkpoint）
        if initial_state is not None and self._graph.get_state(self._cfg).values == {}:
            self._graph.update_state(self._cfg, initial_state)

    # ── 工厂方法 ──────────────────────────────────────────────────────────────

    @classmethod
    def new_session(
        cls,
        model: str = DEFAULT_MODEL,
        max_iterations: int = 20,
        api_key: Optional[str] = None,
        auth_token: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> "K8sAgent":
        provider = create_provider_for_role(
            "main", model_override=model,
            api_key=api_key, auth_token=auth_token, base_url=base_url,
        )
        summarizer = create_provider_for_role("summarizer", model_override=provider.model)
        retriever = create_retriever_if_enabled()
        session_id = str(uuid.uuid4())
        cluster_ctx = _seed_cluster_context()

        initial = {
            "messages": [],
            "working_memory": empty_working_memory(cluster_ctx),
            "long_term_summary": "",
            "last_summarized_turn": 0,
            "turn_count": 0,
            "session_id": session_id,
            "model": provider.model,
            "tool_index": 0,
        }
        default_index.create(session_id, provider.model, cluster_ctx)
        return cls(
            session_id, provider,
            max_iterations=max_iterations, retriever=retriever,
            summarizer_provider=summarizer, initial_state=initial,
        )

    @classmethod
    def resume_session(
        cls,
        session_id: str,
        max_iterations: int = 20,
        api_key: Optional[str] = None,
        auth_token: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> "K8sAgent":
        cp = _get_checkpointer()
        cfg = {"configurable": {"thread_id": session_id}}
        if cp.get(cfg) is None:
            raise FileNotFoundError(f"Session '{session_id}' not found.")

        # model 从 session_index 取（不依赖 checkpoint 内部结构）；缺失则回退默认
        idx = default_index.get(session_id) or {}
        model = idx.get("model") or DEFAULT_MODEL

        provider = create_provider_for_role(
            "main", model_override=model,
            api_key=api_key, auth_token=auth_token, base_url=base_url,
        )
        summarizer = create_provider_for_role("summarizer", model_override=provider.model)
        retriever = create_retriever_if_enabled()
        return cls(
            session_id, provider,
            max_iterations=max_iterations, retriever=retriever,
            summarizer_provider=summarizer,
        )

    @classmethod
    def list_sessions(cls) -> list[dict]:
        """会话元数据列表（newest first），字段对齐旧 SessionStore metadata。"""
        return default_index.list_all()

    @classmethod
    def working_memory_view(cls, session_id: str):
        """
        从 checkpointer 读某会话的 working_memory，包成 _WorkingMemView。

        供 RAG --ingest-session 用（session_to_documents / ingest_session 只读
        .working_memory + .session_id）。会话不存在时抛 FileNotFoundError。
        """
        from agent.graph import _WorkingMemView
        cp = _get_checkpointer()
        cfg = {"configurable": {"thread_id": session_id}}
        tup = cp.get_tuple(cfg)
        if tup is None:
            raise FileNotFoundError(f"Session '{session_id}' not found.")
        values = tup.checkpoint.get("channel_values", {})
        wm = values.get("working_memory") or empty_working_memory()
        return _WorkingMemView(session_id, wm)

    # ── 公开属性 ──────────────────────────────────────────────────────────────

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def turn_count(self) -> int:
        return int(self._state().get("turn_count", 0))

    # ── 公开对话 API ──────────────────────────────────────────────────────────

    def chat(self, user_message: str) -> str:
        """同步对话，返回完整 assistant 回复。"""
        next_turn = self.turn_count + 1
        recorder.set_session_turns(next_turn)
        with recorder.turn(self._session_id, next_turn) as t:
            cfg = self._cfg_with_turn_ctx(t)
            try:
                out = self._graph.invoke(self._turn_input(user_message, next_turn), cfg)
            except GraphRecursionError:
                self._touch_index(next_turn)
                return "已达最大工具调用次数，结果可能不完整。"
        self._touch_index(next_turn)
        return _final_text(out["messages"])

    def chat_streaming(self, user_message: str) -> Generator[str, None, None]:
        """流式对话，yield 文本 chunk 及工具调用标记。"""
        next_turn = self.turn_count + 1
        recorder.set_session_turns(next_turn)
        with recorder.turn(self._session_id, next_turn) as t:
            cfg = self._cfg_with_turn_ctx(t)
            try:
                yield from self._stream_turn(user_message, next_turn, cfg)
            except GraphRecursionError:
                yield "\n\n已达最大工具调用次数，结果可能不完整。"
        self._touch_index(next_turn)

    # ── 内部 ──────────────────────────────────────────────────────────────────

    def _stream_turn(self, user_message: str, next_turn: int, cfg) -> Generator[str, None, None]:
        seen_tool_ids: set[str] = set()
        for mode, chunk in self._graph.stream(
            self._turn_input(user_message, next_turn), cfg,
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                msg_chunk, meta = chunk
                if meta.get("langgraph_node") == "agent":
                    text = _chunk_text(msg_chunk)
                    if text:
                        yield text
            elif mode == "updates":
                # agent 节点产出含 tool_calls 的 AIMessage → 发工具标记
                agent_upd = chunk.get("agent")
                if agent_upd:
                    for m in agent_upd.get("messages", []):
                        if isinstance(m, AIMessage) and m.tool_calls:
                            for tc in m.tool_calls:
                                if tc["id"] in seen_tool_ids:
                                    continue
                                seen_tool_ids.add(tc["id"])
                                cmd = tc["args"].get("command", tc["name"]) \
                                    if isinstance(tc.get("args"), dict) else tc["name"]
                                yield f"\n\n> 🔧 `kubectl {cmd}`\n\n"

    def _turn_input(self, user_message: str, next_turn: int) -> dict:
        # add_messages 只 append messages；turn_count 用 last-writer-wins 覆盖
        return {"messages": [HumanMessage(user_message)], "turn_count": next_turn}

    def _cfg_with_turn_ctx(self, t) -> dict:
        cfg = dict(self._cfg)
        cfg["configurable"] = dict(self._cfg["configurable"])
        cfg["configurable"]["turn_ctx"] = t
        return cfg

    def _state(self) -> dict:
        return self._graph.get_state(self._cfg).values or {}

    def _touch_index(self, turn: int) -> None:
        st = self._state()
        wm = st.get("working_memory") or {}
        default_index.touch(
            self._session_id,
            turn_count=int(st.get("turn_count", turn)),
            cluster_context=wm.get("cluster_context", ""),
            model=st.get("model"),
        )


# ── mem 子门面（兼容旧 agent.mem.* 访问）──────────────────────────────────────

class _MemFacade:
    """
    兼容旧 SessionMemory 的只读访问面：
      .working_memory / .long_term_summary / .to_dict()
    数据从 LangGraph State + session_index 实时读取。
    """

    def __init__(self, graph, cfg: dict, session_id: str, model: str):
        self._graph = graph
        self._cfg = cfg
        self._session_id = session_id
        self._model = model

    def _state(self) -> dict:
        return self._graph.get_state(self._cfg).values or {}

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def working_memory(self) -> dict:
        return self._state().get("working_memory") or empty_working_memory()

    @property
    def long_term_summary(self) -> str:
        return self._state().get("long_term_summary", "") or ""

    def to_dict(self) -> dict:
        """重组旧 SessionStore dict 形态（cli /session 与 server 只读 metadata）。"""
        st = self._state()
        idx = default_index.get(self._session_id) or {}
        wm = st.get("working_memory") or empty_working_memory()
        return {
            "metadata": {
                "session_id": self._session_id,
                "created_at": idx.get("created_at", ""),
                "updated_at": idx.get("updated_at", ""),
                "turn_count": int(st.get("turn_count", 0)),
                "model": st.get("model") or self._model,
                "cluster_context": wm.get("cluster_context", ""),
            },
            "long_term": {
                "summary": st.get("long_term_summary", "") or "",
                "last_summarized_at_turn": int(st.get("last_summarized_turn", 0)),
            },
            "working_memory": wm,
            "short_term": [],  # 历史在 checkpointer，cli/server 不读此字段
        }


# ── 模块级 helper ─────────────────────────────────────────────────────────────

def _final_text(messages: list) -> str:
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            return _ai_text(m)
    return ""


def _ai_text(m: AIMessage) -> str:
    if isinstance(m.content, str):
        return m.content
    if isinstance(m.content, list):
        return "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in m.content
            if not (isinstance(item, dict) and item.get("type") == "tool_use")
        )
    return ""


def _chunk_text(msg_chunk) -> str:
    content = getattr(msg_chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
            if isinstance(item, (str, dict))
        )
    return ""
