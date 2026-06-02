"""
agent/graph.py — LangGraph StateGraph 编排（替代手写 ReAct 循环）

图拓扑:
    START → agent
    agent ──(有 tool_calls)──► tools ──► memory_update ──► (回 agent)
          └──(无 tool_calls)─► memory_update ──► summarize ──► END

节点职责:
  agent         : 从 State 拼 system prompt（CacheSegment）→ 调模型 → 产 AIMessage
  tools         : 复用 ToolDispatcher（校验+安全+指标+is_error）执行 tool_calls
  memory_update : 解析 AIMessage 文本里的 ```memory-update``` block，写入 working_memory
  summarize     : 每 5 轮触发长期摘要；并把 working_memory 入库 RAG runbook

State 随 checkpointer 持久化（working_memory / long_term_summary / turn_count 等都在里面）。

与既有层的关系:
  - 模型层：ProviderChatModel 包 LLMProvider（infra/llm/langchain_adapter.py）
  - 工具层：ToolDispatcher / build_tool_specs（agent/tools.py），原样复用
  - prompt：build_system_prompt（memory/prompt.py），通过 _PromptView 适配 State
  - 摘要：Summarizer（agent/summarizer.py），通过 _WorkingMemView 适配 State
  - 指标：recorder.turn 的 _TurnContext 经 config["configurable"]["turn_ctx"] 传入节点
"""
from __future__ import annotations

import re
from typing import Annotated, Any, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from core.validation import validate_memory_block, MemoryUpdateBlock
from infra.llm import CallParams, LLMProvider, Message, TextBlock, ThinkingMode
from infra.llm.langchain_adapter import ProviderChatModel
from agent.tools import ToolDispatcher, build_tool_specs
from agent.summarizer import SUMMARIZE_PROMPT, SUMMARIZE_SYSTEM
from memory.prompt import build_system_prompt
from observe.metrics import recorder

# memory 层的容量常量（与 memory/session.py 对齐，避免行为漂移）
SHORT_TERM_TURNS = 6
SUMMARIZE_EVERY = 5
MAX_KEY_EVENTS = 10
MAX_KEY_LOGS = 20
MAX_OPEN_QUESTIONS = 10

# ── 静态规则（不随会话变化；从旧 agent/loop.py 原样迁来）──────────────────────────

STATIC_RULES = """\
You are an expert Kubernetes operations assistant running in an interactive multi-turn session.

━━━ THREE-LAYER MEMORY SYSTEM ━━━
Your memory is managed in three layers injected above this section:

1. LONG-TERM SUMMARY — distilled knowledge from the whole session so far.
   Treat it as authoritative; do NOT re-fetch data already there.

2. WORKING MEMORY — structured snapshot of every resource you have touched.
   After each tool call that returns resource info, emit:

     ```memory-update
     resource: <kind>/<namespace>/<name>
     status: <phase or condition>
     events:
       - <FULL event message — never truncate; include the final "server message:" clause>
     logs:
       - <key log line>
     notes: <one-sentence diagnosis citing the specific root cause, not a generic category>
     open_questions:
       - <unresolved question>
     ```

   One block per resource per turn. Omit fields with no new information.

3. SHORT-TERM — the last few raw conversation turns.

━━━ CAPABILITIES ━━━
- kubectl_run  : any read-only kubectl sub-command.
- kubectl_exec : single non-shell command inside a non-system pod.
- Call multiple tools in sequence within one turn.

━━━ ReAct CYCLE ━━━
For every tool call:
  REASON  → state why and what you expect.
  ACT     → call the tool.
  OBSERVE → read stdout + stderr + exit code carefully.
  REFLECT → if is_error=true or exit code ≠ 0:
    • "NotFound"     → query all resources first, use the real name.
    • "unknown flag" → remove the flag, use alternative syntax.
    • "No resources" → use --all-namespaces or drop label selectors.
    • Safety/validation rejected → use an equivalent read-only verb.
    Retry up to 3 times per sub-goal; only surface failure after all retries.

━━━ DIAGNOSIS WORKFLOW ━━━
1. kubectl get  → existence & status.
2. kubectl describe → conditions + events.
3. kubectl get events --field-selector involvedObject.name=<n> -n <ns>
4. kubectl logs [--previous] → crash messages.
5. Synthesise all layers: long-term + working memory + new findings.
6. Propose concrete next steps.

━━━ KNOWLEDGE BASE (when available) ━━━
If the `search_runbook` tool is registered, use it BEFORE forming a deep diagnosis when:
- The error message contains unfamiliar terms (e.g. obscure kubelet codes, vendor-specific server messages).
- You suspect a recurring pattern that may have been seen in past sessions.
- You're about to recommend a non-trivial fix and want to verify against documentation.
DO NOT call search_runbook for trivial queries (list pods, describe a known resource).
Treat past-session results (source: session) as hints — verify against current cluster state.
Treat k8s_docs results as authoritative documentation.

━━━ ERROR PATTERN RECOGNITION ━━━
When reading event messages, ALWAYS read the FULL text before concluding.
The last clause is often the authoritative root cause:

• ImagePullBackOff / ErrImagePull
  Read the COMPLETE message chain. Determine root cause by the FINAL clause:
  - "server message: insufficient_scope" or "authorization failed"
      → Auth issue: image exists but credentials lack pull permission.
        Do NOT say "network problem". Fix: attach imagePullSecret or grant repo permission.
  - "repository does not exist"
      → Wrong image name or registry path. Verify the exact image tag.
  - "no such host" / "dial tcp" / "i/o timeout"
      → Network/DNS issue. VPC endpoint may be wrong for the cluster's network.
  - "manifest unknown" / "not found"
      → Tag does not exist in the registry.
  Always record the exact `server message:` text in the memory-update events field.

• CrashLoopBackOff
  Check logs --previous first; the exit code and last log line are root cause.

• Pending (no node assigned)
  Check describe for Insufficient cpu/memory vs Unschedulable taints vs PVC pending.

• OOMKilled
  Report the limit that was breached; suggest increasing resources.limits.memory.

━━━ OUTPUT RULES ━━━
- Reply in the user's language (Chinese or English).
- Use markdown: code blocks for output, bullets for summaries.
- Never fabricate kubectl output — always call the tool.
- Destructive operations: explain the restriction and give the exact manual command.
"""


# ── State ───────────────────────────────────────────────────────────────────────

class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    working_memory: dict        # {"resources":{}, "open_questions":[], "cluster_context":""}
    long_term_summary: str
    last_summarized_turn: int
    turn_count: int
    session_id: str
    model: str
    tool_index: int


def empty_working_memory(cluster_context: str = "") -> dict:
    return {"resources": {}, "open_questions": [], "cluster_context": cluster_context}


# ── State 适配视图（让既有 memory/prompt.py & summarizer 复用 State）────────────

class _PromptView:
    """暴露 build_system_prompt 需要的 .long_term_summary / .working_memory。"""

    def __init__(self, state: AgentState):
        self.long_term_summary = state.get("long_term_summary", "") or ""
        self.working_memory = state.get("working_memory") or empty_working_memory()


class _WorkingMemView:
    """暴露 RAG ingest_session / session_to_documents 需要的 .working_memory / .session_id。"""

    def __init__(self, session_id: str, working_memory: dict):
        self.session_id = session_id
        self.working_memory = working_memory


# ── memory-update 解析（从旧 loop.py 迁来，逻辑不变）─────────────────────────────

_MEM_BLOCK_RE = re.compile(r"```memory-update\n(.*?)```", re.DOTALL)


def _parse_memory_updates(text: str, session_id: str = "") -> list[MemoryUpdateBlock]:
    validated: list[MemoryUpdateBlock] = []
    for raw_block in _MEM_BLOCK_RE.findall(text):
        rec: dict = {
            "resource": "", "status": "",
            "events": [], "logs": [], "notes": "", "open_questions": [],
        }
        current_list: Optional[str] = None
        for raw_line in raw_block.splitlines():
            line = raw_line.strip()
            if not line:
                current_list = None
                continue
            if line.startswith("resource:"):
                rec["resource"] = line.split(":", 1)[1].strip(); current_list = None
            elif line.startswith("status:"):
                rec["status"] = line.split(":", 1)[1].strip(); current_list = None
            elif line.startswith("notes:"):
                rec["notes"] = line.split(":", 1)[1].strip(); current_list = None
            elif line.startswith("events:"):
                current_list = "events"
            elif line.startswith("logs:"):
                current_list = "logs"
            elif line.startswith("open_questions:"):
                current_list = "open_questions"
            elif line.startswith("- ") and current_list:
                rec[current_list].append(line[2:].strip())
        if not rec["resource"]:
            continue
        model, err = validate_memory_block(rec)
        if err:
            recorder.record_validation_error("memory_block", err, session_id)
        else:
            validated.append(model)
    return validated


def _apply_updates_to_wm(
    working_memory: dict, updates: list[MemoryUpdateBlock], turn_count: int
) -> dict:
    """把 memory-update 合并进 working_memory 的副本（移植 upsert_resource 逻辑）。"""
    wm = {
        "resources": dict(working_memory.get("resources", {})),
        "open_questions": list(working_memory.get("open_questions", [])),
        "cluster_context": working_memory.get("cluster_context", ""),
    }
    all_questions = list(wm["open_questions"])
    for upd in updates:
        kind, namespace, name = upd.parse_parts()
        key = f"{namespace}/{kind.lower()}/{name}"
        existing = wm["resources"].get(key, {})
        merged_events = list(dict.fromkeys(
            (existing.get("key_events") or []) + (upd.events or [])
        ))[-MAX_KEY_EVENTS:]
        merged_logs = (
            (existing.get("key_logs") or []) + (upd.logs or [])
        )[-MAX_KEY_LOGS:]
        wm["resources"][key] = {
            "kind": kind, "name": name, "namespace": namespace,
            "status": upd.status or existing.get("status", ""),
            "key_events": merged_events,
            "key_logs": merged_logs,
            "last_seen_at_turn": turn_count,
            "notes": upd.notes or existing.get("notes", ""),
        }
        for q in upd.open_questions:
            if q not in all_questions:
                all_questions.append(q)
    wm["open_questions"] = all_questions[:MAX_OPEN_QUESTIONS]
    return wm


# ── 消息窗口裁剪（移植 _prune_short_term + _drop_orphan_tool_pairs 到 LC 消息）──

def _window_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """
    只把最近 SHORT_TERM_TURNS 个「用户文本轮」及其后的消息喂给模型；
    再丢弃孤立的 tool_use / tool_result 对（Anthropic 要求成对）。

    checkpoint 保留全量历史，本函数仅决定喂给模型的窗口。
    """
    from langchain_core.messages import HumanMessage

    # 「用户文本轮」= content 为纯字符串的 HumanMessage
    user_idxs = [
        i for i, m in enumerate(messages)
        if isinstance(m, HumanMessage) and isinstance(m.content, str)
    ]
    if len(user_idxs) > SHORT_TERM_TURNS:
        start = user_idxs[-SHORT_TERM_TURNS]
        windowed = messages[start:]
    else:
        windowed = list(messages)

    return _drop_orphan_tool_pairs(windowed)


def _drop_orphan_tool_pairs(msgs: list[BaseMessage]) -> list[BaseMessage]:
    """
    确保 AIMessage(含 tool_calls) 紧跟匹配的 ToolMessage(s)，丢弃孤儿。

    裁剪窗口后，开头可能出现没有对应 AIMessage 的 ToolMessage，或末尾出现
    没有 tool_result 的 AIMessage(tool_calls)。两者都会让 Anthropic 400。
    """
    clean: list[BaseMessage] = []
    i = 0
    n = len(msgs)
    while i < n:
        m = msgs[i]
        if isinstance(m, AIMessage) and m.tool_calls:
            # 收集紧随的 ToolMessage
            j = i + 1
            tool_msgs: list[ToolMessage] = []
            while j < n and isinstance(msgs[j], ToolMessage):
                tool_msgs.append(msgs[j])  # type: ignore[arg-type]
                j += 1
            expected_ids = {tc["id"] for tc in m.tool_calls}
            got_ids = {tm.tool_call_id for tm in tool_msgs}
            if expected_ids and expected_ids <= got_ids:
                clean.append(m)
                clean.extend(tool_msgs)
                i = j
            else:
                # 孤立 tool_use（无完整 tool_result）→ 丢弃整组
                i = j if tool_msgs else i + 1
        elif isinstance(m, ToolMessage):
            # 没有前置 AIMessage(tool_calls) 的孤立 tool_result → 丢弃
            i += 1
        else:
            clean.append(m)
            i += 1
    return clean


# ── 指标 helper ──────────────────────────────────────────────────────────────────

def _turn_ctx(config: RunnableConfig):
    return (config or {}).get("configurable", {}).get("turn_ctx")


# ── 图构建 ────────────────────────────────────────────────────────────────────────

def build_graph(
    provider: LLMProvider,
    *,
    retriever=None,
    summarizer_provider: Optional[LLMProvider] = None,
    checkpointer=None,
):
    """
    构建并编译 K8s agent 图。

    provider             : 主模型（被 ProviderChatModel 包成 BaseChatModel）
    retriever            : 可选，启用 RAG（search_runbook 工具 + 自动入库）
    summarizer_provider  : 可选，长期摘要用；缺省复用 provider
    checkpointer         : LangGraph checkpointer（MemorySaver / SqliteSaver）
    """
    summarizer_provider = summarizer_provider or provider
    tool_specs = build_tool_specs(retriever_enabled=retriever is not None)
    chat_model = ProviderChatModel(provider=provider).bind_tools(tool_specs)

    # ── agent 节点 ───────────────────────────────────────────────────────────────
    def agent_node(state: AgentState, config: RunnableConfig) -> dict:
        segments = build_system_prompt(STATIC_RULES, _PromptView(state))
        windowed = _window_messages(state["messages"])
        resp = chat_model.invoke(
            windowed,
            config=config,
            system_segments=segments,
            max_tokens=8192,
            thinking=ThinkingMode.AUTO,
        )
        _account_tokens(resp, _turn_ctx(config))
        return {"messages": [resp]}

    # ── tools 节点（复用 ToolDispatcher）──────────────────────────────────────────
    def tools_node(state: AgentState, config: RunnableConfig) -> dict:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage) and last.tool_calls
        dispatcher = ToolDispatcher(state["session_id"], retriever=retriever)
        t = _turn_ctx(config)
        ti = state.get("tool_index", 0)
        results: list[BaseMessage] = []
        for tc in last.tool_calls:
            dr = dispatcher.dispatch(
                tc["name"], tc["args"],
                turn=state.get("turn_count", 0), tool_index=ti,
            )
            ti += 1
            if t:
                t.mark_tool_call(is_error=dr.is_error)
            results.append(ToolMessage(
                content=dr.content,
                tool_call_id=tc["id"],
                status="error" if dr.is_error else "success",
            ))
        return {"messages": results, "tool_index": ti}

    # ── memory_update 节点 ────────────────────────────────────────────────────────
    def memory_update_node(state: AgentState, config: RunnableConfig) -> dict:
        # 找到最近一条 AIMessage 的文本
        text = ""
        for m in reversed(state["messages"]):
            if isinstance(m, AIMessage):
                text = _ai_text(m)
                break
        if not text:
            return {}
        updates = _parse_memory_updates(text, state.get("session_id", ""))
        if not updates:
            return {}
        new_wm = _apply_updates_to_wm(
            state.get("working_memory") or empty_working_memory(),
            updates, state.get("turn_count", 0),
        )
        t = _turn_ctx(config)
        if t:
            for _ in updates:
                t.mark_memory_update()
        return {"working_memory": new_wm}

    # ── summarize 节点 ────────────────────────────────────────────────────────────
    def summarize_node(state: AgentState, config: RunnableConfig) -> dict:
        out: dict = {}
        turn = state.get("turn_count", 0)
        last_sum = state.get("last_summarized_turn", 0)

        if (turn - last_sum) >= SUMMARIZE_EVERY and state.get("messages"):
            summary = _generate_summary(summarizer_provider, state)
            if summary:
                out["long_term_summary"] = summary
                out["last_summarized_turn"] = turn
                t = _turn_ctx(config)
                if t:
                    t.mark_summarization()
                recorder.record_summarization(
                    state.get("session_id", ""), turn, len(summary), 0.0
                )

        # RAG 自动入库（无 retriever / 失败都不影响主流程）
        if retriever is not None:
            try:
                view = _WorkingMemView(
                    state.get("session_id", ""),
                    state.get("working_memory") or empty_working_memory(),
                )
                retriever.ingest_session(view)
            except Exception:
                pass

        return out

    # ── 边 ────────────────────────────────────────────────────────────────────────
    def should_continue(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "finalize"

    def after_memory_update(state: AgentState) -> str:
        """memory_update 之后：刚跑过 tools（上条是 ToolMessage 群且更早有 tool_calls）则回 agent。"""
        # 判断方式：倒数第二条若是 ToolMessage，说明这轮 memory_update 处理的是
        # 一个 tool-call 回合，需要回 agent 继续；否则进入 finalize（summarize）。
        msgs = state["messages"]
        for m in reversed(msgs):
            if isinstance(m, ToolMessage):
                return "agent"
            if isinstance(m, AIMessage):
                # 最近的 AIMessage 不带 tool_calls → 终止轮
                return "summarize"
        return "summarize"

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_node("memory_update", memory_update_node)
    builder.add_node("summarize", summarize_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent", should_continue,
        {"tools": "tools", "finalize": "memory_update"},
    )
    builder.add_edge("tools", "memory_update")
    builder.add_conditional_edges(
        "memory_update", after_memory_update,
        {"agent": "agent", "summarize": "summarize"},
    )
    builder.add_edge("summarize", END)

    return builder.compile(checkpointer=checkpointer)


# ── 节点内部 helper ──────────────────────────────────────────────────────────────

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


def _account_tokens(resp: AIMessage, turn_ctx) -> None:
    if not turn_ctx:
        return
    um = getattr(resp, "usage_metadata", None) or {}
    details = um.get("input_token_details", {}) or {}
    turn_ctx.add_tokens(
        input=um.get("input_tokens", 0),
        output=um.get("output_tokens", 0),
        cache_read=details.get("cache_read", 0),
        cache_creation=details.get("cache_creation", 0),
    )


def _generate_summary(summarizer_provider: LLMProvider, state: AgentState) -> str:
    """复刻 agent/summarizer.Summarizer._build_messages + complete。"""
    msgs: list[Message] = []
    prev = state.get("long_term_summary", "")
    if prev:
        msgs.append(Message(
            role="user",
            content=("Previous summary:\n\n" + prev
                     + "\n\nHere are the most recent conversation turns:"),
        ))
        msgs.append(Message(role="assistant", content="Understood."))
    # 把 State 里的 LangChain 消息转成 provider 消息喂给 summarizer
    from infra.llm.langchain_adapter import _lc_messages_to_provider
    msgs.extend(_lc_messages_to_provider(_window_messages(state["messages"])))
    msgs.append(Message(role="user", content=SUMMARIZE_PROMPT))

    try:
        result = summarizer_provider.complete(CallParams(
            system=SUMMARIZE_SYSTEM, messages=msgs, tools=[],
            max_tokens=1024, thinking=None,
        ))
        return "".join(
            b.text for b in result.content if isinstance(b, TextBlock)
        ).strip()
    except Exception:
        return ""
