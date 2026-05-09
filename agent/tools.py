"""
agent/tools.py — 工具定义与派发

包含:
  ALL_TOOLS / ALL_TOOL_SPECS : kubectl 工具集（始终注册）
  RAG_TOOL / RAG_TOOL_SPEC   : search_runbook 工具（仅当 retriever 启用时注册）
  build_tool_specs(retriever): 按是否启用 RAG 动态构建 ToolSpec 列表
  ToolDispatcher             : 封装 验证 → 安全检查/RAG 路由 → 执行 → 指标 流水线
"""
from __future__ import annotations

from typing import Any, Optional

from core.models import DispatchResult
from core.safety import SafetyError, check_kubectl_command, check_exec_command
from core.validation import validate_tool_input
from infra.kubectl import run_kubectl, run_kubectl_exec
from infra.llm import ToolSpec
from observe.metrics import recorder

# ── kubectl tool schemas ───────────────────────────────────────────────────────

KUBECTL_RUN_TOOL: dict[str, Any] = {
    "name": "kubectl_run",
    "description": (
        "Run a kubectl command to inspect or query Kubernetes resources. "
        "Only read-only verbs: get, describe, logs, top, explain, version, "
        "api-resources, api-versions, cluster-info, config view/get-contexts/current-context. "
        "Do NOT include the leading 'kubectl'. "
        "Examples: 'get pods -n default', 'describe deployment/nginx -n prod'."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "kubectl sub-command without the leading 'kubectl'.",
            }
        },
        "required": ["command"],
    },
}

KUBECTL_EXEC_TOOL: dict[str, Any] = {
    "name": "kubectl_exec",
    "description": (
        "Execute a single command inside a running pod. "
        "Cannot exec into kube-system/kube-public/kube-node-lease. "
        "Shell interpreters (bash/sh/python) and network tools (curl/wget/nc) are blocked."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "pod": {"type": "string", "description": "Pod name."},
            "namespace": {"type": "string", "description": "Namespace (default: 'default')."},
            "container": {"type": "string", "description": "Container name (optional)."},
            "command": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Command as list, e.g. ['cat', '/etc/hosts'].",
            },
        },
        "required": ["pod", "command"],
    },
}

ALL_TOOLS: list[dict[str, Any]] = [KUBECTL_RUN_TOOL, KUBECTL_EXEC_TOOL]

ALL_TOOL_SPECS: list[ToolSpec] = [
    ToolSpec(name=t["name"], description=t["description"], input_schema=t["input_schema"])
    for t in ALL_TOOLS
]

# ── RAG tool schema (仅当 retriever 启用时注册到主循环)────────────────────────

SEARCH_RUNBOOK_TOOL: dict[str, Any] = {
    "name": "search_runbook",
    "description": (
        "Search the runbook knowledge base for relevant K8s documentation, "
        "kubectl reference, or past diagnostic experiences. "
        "Use this BEFORE deep diagnosis when you encounter an unfamiliar error "
        "message, a non-trivial root cause analysis, or a complex error pattern "
        "(e.g. ImagePullBackOff with unusual server message, CrashLoopBackOff "
        "with strange exit code). "
        "Do NOT call for trivial queries like 'list pods' or 'get nodes'. "
        "Returns top-K most relevant snippets with source attribution; "
        "results from past sessions are hints (verify against current cluster), "
        "k8s_docs are authoritative."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Concrete question or error signature. "
                    "Examples: 'ImagePullBackOff insufficient_scope ACR', "
                    "'pod CrashLoopBackOff exit code 137', "
                    "'kubectl logs --previous flag usage'."
                ),
                "minLength": 1,
                "maxLength": 2048,
            },
            "source": {
                "type": "string",
                "enum": ["k8s_docs", "session", "any"],
                "description": "Filter by knowledge source. Default 'any' searches both.",
            },
            "top_k": {
                "type": "integer",
                "description": "Max results to return. Default 5.",
                "minimum": 1,
                "maximum": 10,
            },
        },
        "required": ["query"],
    },
}

SEARCH_RUNBOOK_TOOL_SPEC: ToolSpec = ToolSpec(
    name=SEARCH_RUNBOOK_TOOL["name"],
    description=SEARCH_RUNBOOK_TOOL["description"],
    input_schema=SEARCH_RUNBOOK_TOOL["input_schema"],
)


def build_tool_specs(retriever_enabled: bool) -> list[ToolSpec]:
    """
    根据 retriever 是否启用决定 tools 列表。

    主循环用此函数为每个会话构造一次 tool list，避免每轮调用都重判。
    """
    if retriever_enabled:
        return [*ALL_TOOL_SPECS, SEARCH_RUNBOOK_TOOL_SPEC]
    return ALL_TOOL_SPECS


# ── Tool dispatcher ────────────────────────────────────────────────────────────

class ToolDispatcher:
    """
    封装单次工具调用的完整生命周期:
      1. Pydantic schema 验证
      2. 安全检查（kubectl）/ retriever 调度（search_runbook）
      3. 执行
      4. 指标记录

    retriever 注入：仅当主循环启用 RAG 时传入；search_runbook 工具调用会路由到此。
    """

    def __init__(self, session_id: str, retriever=None):
        self.session_id = session_id
        self._retriever = retriever  # 类型: Optional[infra.retriever.Retriever]

    def dispatch(
        self,
        tool_name: str,
        raw_input: dict,
        *,
        turn: int,
        tool_index: int = 0,
        retry_of: Optional[int] = None,
    ) -> DispatchResult:
        """
        执行一次工具调用，返回 DispatchResult。

        DispatchResult.is_error=True 时，agent 层应在 tool_result 里设置 is_error=True，
        触发 Claude 的 ReAct 反思和重试。
        """
        cmd_preview = self._preview(tool_name, raw_input)

        with recorder.tool(self.session_id, turn, tool_name, cmd_preview, retry_of) as tc:

            # Step 1: schema 验证
            validated, val_err = validate_tool_input(tool_name, raw_input)
            if val_err:
                recorder.record_validation_error("tool_input", val_err, self.session_id)
                tc.finish(validation_error=True)
                return DispatchResult(
                    content=f"[VALIDATION ERROR] {val_err}",
                    is_error=True,
                    tool_name=tool_name,
                    status="validation_error",
                )

            # Step 2 + 3: 路由到具体处理器
            if tool_name == "kubectl_run":
                result = self._run(validated.command, tc)
            elif tool_name == "kubectl_exec":
                result = self._exec(validated, tc)
            elif tool_name == "search_runbook":
                result = self._search_runbook(validated, tc)
            else:
                tc.finish(is_error=True)
                return DispatchResult(
                    content=f"[ERROR] Unknown tool: {tool_name}",
                    is_error=True, tool_name=tool_name, status="error",
                )

        return result

    # ── Private helpers ────────────────────────────────────────────────────────

    def _run(self, command: str, tc) -> DispatchResult:
        try:
            check_kubectl_command(command)
        except SafetyError as e:
            tc.finish(safety_rejected=True)
            return DispatchResult(
                content=f"[SAFETY REJECTED] {e}\nHint: only read-only verbs are allowed.",
                is_error=True, tool_name="kubectl_run", status="safety_rejected",
            )
        tool_result = run_kubectl(command)
        tc.finish(exit_code=tool_result.returncode, is_error=tool_result.is_error)
        return DispatchResult(
            content=tool_result.format(),
            is_error=tool_result.is_error,
            tool_name="kubectl_run",
            status="error" if tool_result.is_error else "success",
        )

    def _exec(self, validated, tc) -> DispatchResult:
        try:
            check_exec_command(validated.pod, validated.namespace, validated.command)
        except SafetyError as e:
            tc.finish(safety_rejected=True)
            return DispatchResult(
                content=f"[SAFETY REJECTED] {e}",
                is_error=True, tool_name="kubectl_exec", status="safety_rejected",
            )
        tool_result = run_kubectl_exec(
            validated.pod, validated.command,
            namespace=validated.namespace,
            container=validated.container,
        )
        tc.finish(exit_code=tool_result.returncode, is_error=tool_result.is_error)
        return DispatchResult(
            content=tool_result.format(),
            is_error=tool_result.is_error,
            tool_name="kubectl_exec",
            status="error" if tool_result.is_error else "success",
        )

    def _search_runbook(self, validated, tc) -> DispatchResult:
        """
        调 retriever.search()，把结果格式化为 markdown 返回给 Claude。

        retriever 缺失时降级；API 故障时 Retriever 内部已捕获返回空列表。
        """
        if self._retriever is None:
            tc.finish(is_error=True)
            return DispatchResult(
                content="[RAG NOT CONFIGURED] search_runbook is unavailable in this session.",
                is_error=True, tool_name="search_runbook", status="error",
            )

        source_filter = None if validated.source == "any" else validated.source
        results = self._retriever.search(
            validated.query,
            top_k=validated.top_k,
            source_filter=source_filter,
        )
        tc.finish()  # 默认 success；空结果不算 error（让 Claude 自己决定）

        if not results:
            content = (
                f"# Runbook search: {validated.query!r}\n\n"
                "No relevant entries found in the runbook. "
                "Proceed with diagnosis using cluster state."
            )
            return DispatchResult(
                content=content, is_error=False,
                tool_name="search_runbook", status="success",
            )

        sections = [f"# Runbook search: {validated.query!r}\n"]
        for i, r in enumerate(results, 1):
            sections.append(
                f"## Result {i} (source: {r.document.source}, score: {r.rerank_score:.3f})"
            )
            # 元数据中的 url / heading 等加在文本前帮助 Claude 定位来源
            meta = r.document.metadata
            if meta.get("url"):
                sections.append(f"_Source URL: {meta['url']}_")
            elif meta.get("session_id"):
                sections.append(
                    f"_Past session: {meta.get('kind','?')} "
                    f"{meta.get('namespace','?')}/{meta.get('name','?')}_"
                )
            # 单条文档截断到 2000 字以防 context 爆炸
            text = r.document.text
            if len(text) > 2000:
                text = text[:2000] + "\n[truncated]"
            sections.append(text)
            sections.append("")  # 分段空行

        return DispatchResult(
            content="\n".join(sections),
            is_error=False,
            tool_name="search_runbook",
            status="success",
        )

    @staticmethod
    def _preview(tool_name: str, raw_input: dict) -> str:
        if tool_name == "kubectl_run":
            return str(raw_input.get("command", ""))[:120]
        elif tool_name == "kubectl_exec":
            cmd = raw_input.get("command", [])
            return " ".join(cmd)[:120] if isinstance(cmd, list) else str(cmd)[:120]
        elif tool_name == "search_runbook":
            return str(raw_input.get("query", ""))[:120]
        return tool_name
