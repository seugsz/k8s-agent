"""
agent/loop.py — K8sAgent ReAct 对话循环

编排层，负责:
  1. 维护多轮对话状态（调 memory 层）
  2. 动态构建 system prompt（调 memory/prompt 层）
  3. 调用 LLM Provider（调 infra/llm 层）
  4. 派发工具调用（调 agent/tools 层）
  5. 解析 memory-update block（调 core/validation 层）
  6. 触发长期摘要（调 agent/summarizer 层）
  7. 记录指标（调 observe/metrics 层）

不依赖任何具体 LLM SDK：只通过 LLMProvider Protocol + 域类型与模型交互。
"""
from __future__ import annotations

import re
from typing import Any, Generator, Iterable, Optional

from core.validation import validate_memory_block, MemoryUpdateBlock
from infra.llm import (
    CallParams, ContentBlock, LLMProvider, Message, MessageEnd,
    TextBlock, TextDelta, ThinkingBlock, ThinkingMode,
    ToolCallBlock, ToolCallStart, ToolResultBlock, Usage,
    create_provider_for_role,
)
from infra.kubectl import run_kubectl
from infra.retriever import Retriever, create_retriever_if_enabled
from memory.session import SessionMemory
from memory.prompt import build_system_prompt
from agent.tools import ToolDispatcher, build_tool_specs
from agent.summarizer import Summarizer
from observe.metrics import recorder

# ── 静态规则（不随会话变化）────────────────────────────────────────────────────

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

# ── memory-update 解析 ────────────────────────────────────────────────────────

_MEM_BLOCK_RE = re.compile(r"```memory-update\n(.*?)```", re.DOTALL)


def _parse_memory_updates(text: str, session_id: str = "") -> list[MemoryUpdateBlock]:
    """从 assistant 回复里提取并验证所有 memory-update block。"""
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
                current_list = None; continue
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


def _apply_memory_updates(
    memory: SessionMemory,
    updates: list[MemoryUpdateBlock],
    turn_ctx=None,
) -> None:
    all_questions = list(memory.working_memory.get("open_questions", []))
    for upd in updates:
        kind, namespace, name = upd.parse_parts()
        memory.upsert_resource(
            kind=kind, name=name, namespace=namespace,
            status=upd.status,
            key_events=upd.events,
            key_logs=upd.logs,
            notes=upd.notes,
        )
        if turn_ctx:
            turn_ctx.mark_memory_update()
        for q in upd.open_questions:
            if q not in all_questions:
                all_questions.append(q)
    if all_questions:
        memory.set_open_questions(all_questions)


# ── 域类型 ↔ 持久化 dict 的转换 ───────────────────────────────────────────────

def _blocks_to_dict_list(blocks: Iterable[ContentBlock]) -> list[dict]:
    """
    list[ContentBlock] → list[dict]，写入 short_term 前调用。

    JSON 友好；与现有 short_term tool_result dict 形态对齐；
    跨 session resume 后能再次喂回 provider（AnthropicProvider 接受 dict 形态 content item）。
    """
    out: list[dict] = []
    for b in blocks:
        if isinstance(b, TextBlock):
            out.append({"type": "text", "text": b.text})
        elif isinstance(b, ToolCallBlock):
            out.append({
                "type": "tool_use",
                "id": b.id,
                "name": b.name,
                "input": b.input,
            })
        elif isinstance(b, ThinkingBlock):
            d: dict = {"type": "thinking", "thinking": b.text}
            if b.signature:
                d["signature"] = b.signature
            out.append(d)
    return out


def _to_provider_message(raw: dict) -> Message:
    """short_term 中的 dict → Message（content 透传，由 provider 负责适配）。"""
    return Message(role=raw["role"], content=raw["content"])


# ── K8sAgent ──────────────────────────────────────────────────────────────────

class K8sAgent:
    """
    ReAct 对话循环。

    依赖注入: memory, llm 都可以在测试中替换为 mock，
    不需要真实的 kubectl 或 LLM API。
    """

    def __init__(
        self,
        memory: SessionMemory,
        llm: LLMProvider,
        max_iterations: int = 20,
        retriever: Optional[Retriever] = None,
    ):
        self.mem = memory
        self.llm = llm
        self.max_iterations = max_iterations
        self.retriever = retriever
        self._dispatcher = ToolDispatcher(memory.session_id, retriever=retriever)
        self._tool_specs = build_tool_specs(retriever_enabled=retriever is not None)
        self._summarizer = Summarizer(create_provider_for_role(
            "summarizer",
            model_override=llm.model,  # 缺省 summarizer 跟随主模型
        ))
        self._seed_cluster_context()

    # ── 工厂方法 ──────────────────────────────────────────────────────────────

    @classmethod
    def new_session(
        cls,
        model: str = "claude-opus-4-6",
        max_iterations: int = 20,
        # 认证参数（均可由同名环境变量提供，显式传参优先级更高）
        api_key: Optional[str] = None,
        auth_token: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> "K8sAgent":
        llm = create_provider_for_role(
            "main",
            model_override=model,
            api_key=api_key,
            auth_token=auth_token,
            base_url=base_url,
        )
        mem = SessionMemory.new(model=llm.model)
        retriever = create_retriever_if_enabled()
        return cls(mem, llm, max_iterations, retriever=retriever)

    @classmethod
    def resume_session(
        cls,
        session_id: str,
        max_iterations: int = 20,
        api_key: Optional[str] = None,
        auth_token: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> "K8sAgent":
        mem = SessionMemory.resume(session_id)
        llm = create_provider_for_role(
            "main",
            model_override=mem.model,
            api_key=api_key,
            auth_token=auth_token,
            base_url=base_url,
        )
        retriever = create_retriever_if_enabled()
        return cls(mem, llm, max_iterations, retriever=retriever)

    # ── 公开 API ──────────────────────────────────────────────────────────────

    @property
    def session_id(self) -> str:
        return self.mem.session_id

    @property
    def turn_count(self) -> int:
        return self.mem.turn_count

    def chat(self, user_message: str) -> str:
        """同步对话，返回完整 assistant 回复。"""
        self._start_turn(user_message)
        with recorder.turn(self.session_id, self.mem.turn_count) as t:
            return self._run_loop(t)

    def chat_streaming(self, user_message: str) -> Generator[str, None, None]:
        """流式对话，yield 文本 chunk。"""
        self._start_turn(user_message)
        with recorder.turn(self.session_id, self.mem.turn_count) as t:
            yield from self._run_loop_streaming(t)

    # ── 内部：开始新轮次 ──────────────────────────────────────────────────────

    def _start_turn(self, user_message: str) -> None:
        self.mem.increment_turn()
        self.mem.append_messages([{"role": "user", "content": user_message}])
        recorder.set_session_turns(self.mem.turn_count)

    def _build_call_params(self, messages: list[dict]) -> CallParams:
        return CallParams(
            system=build_system_prompt(STATIC_RULES, self.mem),
            messages=[_to_provider_message(m) for m in messages],
            tools=self._tool_specs,
            max_tokens=8192,
            thinking=ThinkingMode.AUTO,
        )

    # ── 内部：非流式 ReAct 循环 ───────────────────────────────────────────────

    def _run_loop(self, turn_ctx) -> str:
        new_msgs: list[dict] = []
        tool_index = 0

        for _ in range(self.max_iterations):
            # 把流跑完，从 MessageEnd 拿到完整 content + usage
            final: Optional[MessageEnd] = None
            for event in self.llm.stream(self._build_call_params(self.mem.short_term + new_msgs)):
                if isinstance(event, MessageEnd):
                    final = event
            assert final is not None, "stream ended without MessageEnd"

            self._account_tokens(final.usage, turn_ctx)
            content = final.content
            full_text = "\n".join(b.text for b in content if isinstance(b, TextBlock))
            tool_blocks = [b for b in content if isinstance(b, ToolCallBlock)]

            new_msgs.append({"role": "assistant", "content": _blocks_to_dict_list(content)})
            self._process_memory_updates(full_text, turn_ctx)

            if not tool_blocks:
                self.mem.append_messages(new_msgs)
                self._summarizer.maybe_update(self.mem, turn_ctx)
                self._maybe_ingest_to_runbook()
                return full_text

            tool_results, tool_index = self._execute_tools(tool_blocks, tool_index, turn_ctx)
            new_msgs.append({"role": "user", "content": tool_results})

        self.mem.append_messages(new_msgs)
        return "已达最大工具调用次数，结果可能不完整。"

    # ── 内部：流式 ReAct 循环 ─────────────────────────────────────────────────

    def _run_loop_streaming(self, turn_ctx) -> Generator[str, None, None]:
        new_msgs: list[dict] = []
        tool_index = 0

        for _ in range(self.max_iterations):
            final: Optional[MessageEnd] = None
            for event in self.llm.stream(self._build_call_params(self.mem.short_term + new_msgs)):
                if isinstance(event, TextDelta):
                    yield event.text
                elif isinstance(event, MessageEnd):
                    final = event
            assert final is not None, "stream ended without MessageEnd"

            self._account_tokens(final.usage, turn_ctx)
            content = final.content
            full_text = "".join(b.text for b in content if isinstance(b, TextBlock))
            tool_blocks = [b for b in content if isinstance(b, ToolCallBlock)]

            new_msgs.append({"role": "assistant", "content": _blocks_to_dict_list(content)})
            self._process_memory_updates(full_text, turn_ctx)

            if not tool_blocks:
                self.mem.append_messages(new_msgs)
                self._summarizer.maybe_update(self.mem, turn_ctx)
                self._maybe_ingest_to_runbook()
                return

            for block in tool_blocks:
                cmd = block.input.get("command", block.name)
                yield f"\n\n> 🔧 `kubectl {cmd}`\n\n"

            tool_results, tool_index = self._execute_tools(tool_blocks, tool_index, turn_ctx)
            new_msgs.append({"role": "user", "content": tool_results})

        # 达到 max_iterations 退出 — 不入库（避免半成品）
        self.mem.append_messages(new_msgs)
        self._summarizer.maybe_update(self.mem, turn_ctx)

    # ── 内部：工具执行 ────────────────────────────────────────────────────────

    def _execute_tools(
        self, tool_blocks: list[ToolCallBlock], tool_index: int, turn_ctx
    ) -> tuple[list[dict], int]:
        results: list[dict] = []
        for block in tool_blocks:
            dr = self._dispatcher.dispatch(
                block.name, block.input,
                turn=self.mem.turn_count,
                tool_index=tool_index,
            )
            turn_ctx.mark_tool_call(is_error=dr.is_error)
            tool_index += 1
            entry: dict = {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": dr.content,
            }
            if dr.is_error:
                entry["is_error"] = True
            results.append(entry)
        return results, tool_index

    # ── 内部：辅助 ────────────────────────────────────────────────────────────

    def _process_memory_updates(self, text: str, turn_ctx) -> None:
        if text:
            updates = _parse_memory_updates(text, self.session_id)
            if updates:
                _apply_memory_updates(self.mem, updates, turn_ctx)

    def _maybe_ingest_to_runbook(self) -> None:
        """
        主循环自然结束时把当前 session 的 working_memory 入库。
        无 retriever / 入库失败都不影响主流程（Retriever.ingest_session 内部已 try/except）。
        """
        if self.retriever is not None:
            self.retriever.ingest_session(self.mem)

    @staticmethod
    def _account_tokens(usage: Usage, turn_ctx) -> None:
        turn_ctx.add_tokens(
            input=usage.input_tokens,
            output=usage.output_tokens,
            cache_read=usage.cache_read_tokens,
            cache_creation=usage.cache_creation_tokens,
        )

    def _seed_cluster_context(self) -> None:
        if self.mem.working_memory.get("cluster_context"):
            return
        try:
            result = run_kubectl("config current-context", timeout=5)
            ctx = result.stdout.strip()
            if ctx and not result.is_error:
                self.mem.set_cluster_context(ctx)
        except Exception:
            pass


