"""
core/validation.py — Pydantic schemas for all data boundaries

Validates:
  1. Tool inputs from Claude (kubectl_run, kubectl_exec)
  2. memory-update blocks parsed from assistant replies
  3. Session JSON loaded from disk
  4. Tool result shape returned by executor
"""

from __future__ import annotations

import re
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


# ─────────────────────────────────────────────────────────────────────────────
# 1. Tool input schemas
# ─────────────────────────────────────────────────────────────────────────────

# Kubernetes name component: lower-alphanum + hyphens, no leading/trailing hyphen
_K8S_NAME_RE = re.compile(r"^[a-z0-9]([a-z0-9\-\.]*[a-z0-9])?$")
# Command string: printable ASCII, no shell metacharacters
_SAFE_CMD_RE = re.compile(r"^[^\x00-\x1f;&|`$<>\\]+$")


class KubectlRunInput(BaseModel):
    """Input schema for the kubectl_run tool."""
    command: str = Field(..., min_length=1, max_length=2048)

    @field_validator("command")
    @classmethod
    def no_shell_injection(cls, v: str) -> str:
        if not _SAFE_CMD_RE.match(v):
            raise ValueError(
                f"command contains disallowed characters (shell metacharacters or control chars): {v!r}"
            )
        return v.strip()


class KubectlExecInput(BaseModel):
    """Input schema for the kubectl_exec tool."""
    pod: str = Field(..., min_length=1, max_length=253)
    namespace: str = Field(default="default", min_length=1, max_length=63)
    container: Optional[str] = Field(default=None, max_length=253)
    command: list[str] = Field(..., min_length=1, max_length=32)

    @field_validator("pod", "namespace")
    @classmethod
    def valid_k8s_name(cls, v: str) -> str:
        if not _K8S_NAME_RE.match(v):
            raise ValueError(
                f"{v!r} is not a valid Kubernetes resource name "
                "(must be lowercase alphanumeric + hyphens/dots)"
            )
        return v

    @field_validator("command")
    @classmethod
    def non_empty_tokens(cls, v: list[str]) -> list[str]:
        for token in v:
            if not token.strip():
                raise ValueError("command tokens must be non-empty strings")
            if not _SAFE_CMD_RE.match(token):
                raise ValueError(
                    f"command token contains disallowed characters: {token!r}"
                )
        return v

    @field_validator("container")
    @classmethod
    def valid_container_name(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not _K8S_NAME_RE.match(v):
            raise ValueError(f"container name {v!r} is not a valid Kubernetes name")
        return v


class SearchRunbookInput(BaseModel):
    """Input schema for the search_runbook RAG tool."""
    query: str = Field(..., min_length=1, max_length=2048)
    source: Literal["k8s_docs", "session", "any"] = "any"
    top_k: int = Field(default=5, ge=1, le=10)

    @field_validator("query")
    @classmethod
    def strip_query(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("query must not be empty")
        return v


def validate_tool_input(tool_name: str, raw: dict) -> tuple[Any, Optional[str]]:
    """
    Validate tool input from Claude.

    Returns:
        (validated_model, None)   on success
        (None, error_message)     on validation failure
    """
    try:
        if tool_name == "kubectl_run":
            return KubectlRunInput(**raw), None
        elif tool_name == "kubectl_exec":
            return KubectlExecInput(**raw), None
        elif tool_name == "search_runbook":
            return SearchRunbookInput(**raw), None
        else:
            return None, f"Unknown tool: {tool_name}"
    except Exception as e:
        return None, f"Input validation failed for {tool_name}: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# 2. Memory-update block schema
# ─────────────────────────────────────────────────────────────────────────────

_RESOURCE_RE = re.compile(
    r"^[a-zA-Z][a-zA-Z0-9]*/[a-z0-9][a-z0-9\-\.]{0,251}/[a-z0-9][a-z0-9\-\.]{0,251}$"
    r"|"
    r"^[a-zA-Z][a-zA-Z0-9]*/[a-z0-9][a-z0-9\-\.]{0,251}$"
)


class MemoryUpdateBlock(BaseModel):
    """Parsed and validated memory-update block from an assistant reply."""
    resource: str = Field(..., description="kind/namespace/name or kind/name")
    status: str = Field(default="", max_length=256)
    events: list[str] = Field(default_factory=list, max_length=20)
    logs: list[str] = Field(default_factory=list, max_length=30)
    notes: str = Field(default="", max_length=1024)
    open_questions: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("resource")
    @classmethod
    def valid_resource_path(cls, v: str) -> str:
        v = v.strip()
        if not _RESOURCE_RE.match(v):
            raise ValueError(
                f"resource {v!r} must be 'kind/namespace/name' or 'kind/name' "
                "(lowercase k8s names)"
            )
        return v

    @field_validator("events", "logs", "open_questions")
    @classmethod
    def strip_items(cls, v: list[str]) -> list[str]:
        return [item.strip() for item in v if item.strip()]

    def parse_parts(self) -> tuple[str, str, str]:
        """Return (kind, namespace, name)."""
        parts = self.resource.split("/")
        if len(parts) == 3:
            return parts[0], parts[1], parts[2]
        return parts[0], "default", parts[1]


def validate_memory_block(raw: dict) -> tuple[Optional[MemoryUpdateBlock], Optional[str]]:
    try:
        return MemoryUpdateBlock(**raw), None
    except Exception as e:
        return None, str(e)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Session JSON schema (for disk load validation)
# ─────────────────────────────────────────────────────────────────────────────

class SessionMetadata(BaseModel):
    session_id: str
    created_at: str
    updated_at: str
    turn_count: int = Field(ge=0)
    model: str
    cluster_context: str = ""


class LongTerm(BaseModel):
    summary: str = ""
    last_summarized_at_turn: int = Field(default=0, ge=0)


class ResourceSnapshot(BaseModel):
    kind: str
    name: str
    namespace: str
    status: str = ""
    key_events: list[str] = Field(default_factory=list)
    key_logs: list[str] = Field(default_factory=list)
    last_seen_at_turn: int = Field(default=0, ge=0)
    notes: str = ""


class WorkingMemory(BaseModel):
    resources: dict[str, ResourceSnapshot] = Field(default_factory=dict)
    open_questions: list[str] = Field(default_factory=list)
    cluster_context: str = ""


class SessionData(BaseModel):
    metadata: SessionMetadata
    long_term: LongTerm = Field(default_factory=LongTerm)
    working_memory: WorkingMemory = Field(default_factory=WorkingMemory)
    short_term: list[dict] = Field(default_factory=list)


def validate_session_data(raw: dict) -> tuple[Optional[SessionData], Optional[str]]:
    """Validate a session dict loaded from disk. Returns (model, None) or (None, error)."""
    try:
        return SessionData(**raw), None
    except Exception as e:
        return None, f"Session schema validation failed: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# 4. Executor result schema
# ─────────────────────────────────────────────────────────────────────────────

class ExecutorResult(BaseModel):
    stdout: str = ""
    stderr: str = ""
    returncode: int

    @model_validator(mode="after")
    def check_output_size(self) -> "ExecutorResult":
        MAX = 512 * 1024  # 512 KB
        if len(self.stdout) > MAX:
            self.stdout = self.stdout[:MAX] + "\n[output truncated at 512 KB]"
        if len(self.stderr) > MAX:
            self.stderr = self.stderr[:MAX] + "\n[stderr truncated at 512 KB]"
        return self


def validate_executor_result(raw: dict) -> ExecutorResult:
    """Validate and normalise the dict returned by run_kubectl / run_kubectl_exec."""
    return ExecutorResult(
        stdout=raw.get("stdout", ""),
        stderr=raw.get("stderr", ""),
        returncode=raw.get("returncode", -1),
    )
