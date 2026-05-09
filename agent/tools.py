"""
agent/tools.py — 工具定义与派发

包含:
  ALL_TOOLS          : 原始 dict 列表（向后兼容，旧代码可能引用）
  ALL_TOOL_SPECS     : vendor-neutral ToolSpec 列表，主循环直接传给 LLMProvider
  ToolDispatcher     : 封装 验证 → 安全检查 → 执行 → 指标 的完整流水线
"""
from __future__ import annotations

from typing import Any, Optional

from core.models import DispatchResult
from core.safety import SafetyError, check_kubectl_command, check_exec_command
from core.validation import validate_tool_input
from infra.kubectl import run_kubectl, run_kubectl_exec
from infra.llm import ToolSpec
from observe.metrics import recorder

# ── Claude tool schemas ────────────────────────────────────────────────────────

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

# Vendor-neutral 形态：直接传给 LLMProvider.stream / complete
ALL_TOOL_SPECS: list[ToolSpec] = [
    ToolSpec(name=t["name"], description=t["description"], input_schema=t["input_schema"])
    for t in ALL_TOOLS
]


# ── Tool dispatcher ────────────────────────────────────────────────────────────

class ToolDispatcher:
    """
    封装单次工具调用的完整生命周期:
      1. Pydantic schema 验证
      2. 安全检查（allowlist / blocklist）
      3. 执行（infra/kubectl.py）
      4. 指标记录（observe/metrics.py）

    与 agent 解耦：agent/loop.py 只调用 dispatcher.dispatch()，
    不关心 kubectl/safety/validation 的细节。
    """

    def __init__(self, session_id: str):
        self.session_id = session_id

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

            # Step 2 + 3: 安全检查 + 执行
            if tool_name == "kubectl_run":
                result = self._run(validated.command, tc)
            elif tool_name == "kubectl_exec":
                result = self._exec(validated, tc)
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

    @staticmethod
    def _preview(tool_name: str, raw_input: dict) -> str:
        if tool_name == "kubectl_run":
            return str(raw_input.get("command", ""))[:120]
        elif tool_name == "kubectl_exec":
            cmd = raw_input.get("command", [])
            return " ".join(cmd)[:120] if isinstance(cmd, list) else str(cmd)[:120]
        return tool_name
