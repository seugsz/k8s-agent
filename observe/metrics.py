"""
observe/metrics.py — 双轨指标系统

轨道 1: 本地 JSONL (~/.k8s-agent/metrics.jsonl)
轨道 2: Prometheus (prometheus_client) — 暴露 /metrics 端点

指标:
  k8s_agent_turn_latency_seconds      Histogram  每轮对话端到端耗时
  k8s_agent_tool_calls_total          Counter    工具调用次数 (tool, status)
  k8s_agent_tool_retries_total        Counter    工具调用重试次数
  k8s_agent_tokens_total              Counter    token 消耗 (direction)
  k8s_agent_memory_updates_total      Counter    working memory 更新次数
  k8s_agent_summarizations_total      Counter    长期摘要触发次数
  k8s_agent_session_turns             Gauge      当前活跃会话最大轮次
  k8s_agent_validation_errors_total   Counter    验证失败次数 (layer)
"""

from __future__ import annotations

import json
import time
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

METRICS_DIR = Path.home() / ".k8s-agent"
METRICS_FILE = METRICS_DIR / "metrics.jsonl"
_file_lock = threading.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_jsonl(record: dict) -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=str)
    with _file_lock:
        with METRICS_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


# ── Prometheus (optional) ──────────────────────────────────────────────────────

try:
    from prometheus_client import Counter, Histogram, Gauge
    _PROM_AVAILABLE = True
except ImportError:
    _PROM_AVAILABLE = False

if _PROM_AVAILABLE:
    _prom_turn_latency = Histogram(
        "k8s_agent_turn_latency_seconds", "End-to-end latency per turn",
        buckets=[0.5, 1, 2, 5, 10, 20, 30, 60, 120],
    )
    _prom_tool_calls = Counter(
        "k8s_agent_tool_calls_total", "Total tool invocations", ["tool", "status"],
    )
    _prom_tool_retries = Counter(
        "k8s_agent_tool_retries_total", "Tool call retries",
    )
    _prom_tokens = Counter(
        "k8s_agent_tokens_total", "Token consumption", ["direction"],
    )
    _prom_memory_updates = Counter(
        "k8s_agent_memory_updates_total", "Working memory upserts",
    )
    _prom_summarizations = Counter(
        "k8s_agent_summarizations_total", "Long-term summary triggers",
    )
    _prom_session_turns = Gauge(
        "k8s_agent_session_turns", "Turn count of most recently active session",
    )
    _prom_validation_errors = Counter(
        "k8s_agent_validation_errors_total", "Validation failures by layer", ["layer"],
    )


# ── Event dataclasses ──────────────────────────────────────────────────────────

@dataclass
class TurnEvent:
    session_id: str
    turn: int
    latency_seconds: float
    tool_calls: int
    tool_errors: int
    tool_retries: int
    input_tokens: int
    output_tokens: int
    memory_updates: int
    summarization_triggered: bool
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    event: str = "turn_complete"
    timestamp: str = field(default_factory=_now_iso)


@dataclass
class ToolEvent:
    session_id: str
    turn: int
    tool: str
    status: str
    latency_seconds: float
    command_preview: str
    exit_code: Optional[int] = None
    retry_of: Optional[int] = None
    event: str = "tool_call"
    timestamp: str = field(default_factory=_now_iso)


@dataclass
class ValidationErrorEvent:
    layer: str
    detail: str
    session_id: str = ""
    event: str = "validation_error"
    timestamp: str = field(default_factory=_now_iso)


@dataclass
class SummarizationEvent:
    session_id: str
    turn: int
    summary_length: int
    latency_seconds: float
    event: str = "summarization"
    timestamp: str = field(default_factory=_now_iso)


# ── Recorder ──────────────────────────────────────────────────────────────────

class MetricsRecorder:

    @contextmanager
    def turn(self, session_id: str, turn_num: int):
        ctx = _TurnContext(session_id, turn_num, self)
        try:
            yield ctx
        finally:
            ctx._finalize()

    @contextmanager
    def tool(self, session_id: str, turn_num: int, tool_name: str,
             command_preview: str, retry_of: Optional[int] = None):
        ctx = _ToolContext(session_id, turn_num, tool_name, command_preview, retry_of, self)
        try:
            yield ctx
        finally:
            ctx._finalize()

    def record_validation_error(self, layer: str, detail: str, session_id: str = "") -> None:
        _write_jsonl(asdict(ValidationErrorEvent(layer=layer, detail=detail, session_id=session_id)))
        if _PROM_AVAILABLE:
            _prom_validation_errors.labels(layer=layer).inc()

    def record_summarization(self, session_id: str, turn: int,
                              summary_length: int, latency: float) -> None:
        _write_jsonl(asdict(SummarizationEvent(
            session_id=session_id, turn=turn,
            summary_length=summary_length, latency_seconds=round(latency, 3),
        )))
        if _PROM_AVAILABLE:
            _prom_summarizations.inc()

    def record_memory_update(self) -> None:
        if _PROM_AVAILABLE:
            _prom_memory_updates.inc()

    def set_session_turns(self, turns: int) -> None:
        if _PROM_AVAILABLE:
            _prom_session_turns.set(turns)

    @staticmethod
    def tail(n: int = 50) -> list[dict]:
        if not METRICS_FILE.exists():
            return []
        lines = METRICS_FILE.read_text(encoding="utf-8").splitlines()
        records = []
        for line in lines[-n:]:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return records

    @staticmethod
    def session_summary(session_id: str) -> dict:
        if not METRICS_FILE.exists():
            return {}
        totals: dict = {
            "turns": 0, "total_latency_s": 0.0,
            "tool_calls": 0, "tool_errors": 0, "tool_retries": 0,
            "input_tokens": 0, "output_tokens": 0,
            "memory_updates": 0, "summarizations": 0,
        }
        for line in METRICS_FILE.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("session_id") != session_id:
                continue
            evt = r.get("event", "")
            if evt == "turn_complete":
                totals["turns"] += 1
                totals["total_latency_s"] += r.get("latency_seconds", 0)
                totals["tool_calls"] += r.get("tool_calls", 0)
                totals["tool_errors"] += r.get("tool_errors", 0)
                totals["tool_retries"] += r.get("tool_retries", 0)
                totals["input_tokens"] += r.get("input_tokens", 0)
                totals["output_tokens"] += r.get("output_tokens", 0)
                totals["memory_updates"] += r.get("memory_updates", 0)
                if r.get("summarization_triggered"):
                    totals["summarizations"] += 1
        if totals["turns"]:
            totals["avg_latency_s"] = round(totals["total_latency_s"] / totals["turns"], 2)
            totals["tool_error_rate"] = round(
                totals["tool_errors"] / max(totals["tool_calls"], 1), 3
            )
        return totals


class _TurnContext:
    def __init__(self, session_id, turn, recorder):
        self._session_id = session_id
        self._turn = turn
        self._recorder = recorder
        self._start = time.perf_counter()
        self._tool_calls = 0
        self._tool_errors = 0
        self._tool_retries = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._cache_read_tokens = 0
        self._cache_creation_tokens = 0
        self._memory_updates = 0
        self._summarization = False

    def add_tokens(self, *, input: int = 0, output: int = 0,
                   cache_read: int = 0, cache_creation: int = 0) -> None:
        self._input_tokens += input
        self._output_tokens += output
        self._cache_read_tokens += cache_read
        self._cache_creation_tokens += cache_creation
        if _PROM_AVAILABLE:
            if input: _prom_tokens.labels(direction="input").inc(input)
            if output: _prom_tokens.labels(direction="output").inc(output)
            if cache_read: _prom_tokens.labels(direction="cache_read").inc(cache_read)
            if cache_creation: _prom_tokens.labels(direction="cache_creation").inc(cache_creation)

    def mark_tool_call(self, is_error: bool, is_retry: bool = False) -> None:
        self._tool_calls += 1
        if is_error: self._tool_errors += 1
        if is_retry: self._tool_retries += 1

    def mark_memory_update(self) -> None:
        self._memory_updates += 1
        self._recorder.record_memory_update()

    def mark_summarization(self) -> None:
        self._summarization = True

    def _finalize(self) -> None:
        latency = round(time.perf_counter() - self._start, 3)
        _write_jsonl(asdict(TurnEvent(
            session_id=self._session_id, turn=self._turn,
            latency_seconds=latency,
            tool_calls=self._tool_calls, tool_errors=self._tool_errors,
            tool_retries=self._tool_retries,
            input_tokens=self._input_tokens, output_tokens=self._output_tokens,
            cache_read_tokens=self._cache_read_tokens,
            cache_creation_tokens=self._cache_creation_tokens,
            memory_updates=self._memory_updates,
            summarization_triggered=self._summarization,
        )))
        if _PROM_AVAILABLE:
            _prom_turn_latency.observe(latency)
            _prom_session_turns.set(self._turn)


class _ToolContext:
    def __init__(self, session_id, turn, tool_name, command_preview, retry_of, recorder):
        self._session_id = session_id
        self._turn = turn
        self._tool_name = tool_name
        self._command_preview = command_preview[:120]
        self._retry_of = retry_of
        self._recorder = recorder
        self._start = time.perf_counter()
        self._status = "success"
        self._exit_code: Optional[int] = None

    def finish(self, *, exit_code=None, is_error=False,
               safety_rejected=False, validation_error=False) -> None:
        self._exit_code = exit_code
        if validation_error: self._status = "validation_error"
        elif safety_rejected: self._status = "safety_rejected"
        elif is_error: self._status = "error"
        else: self._status = "success"

    def _finalize(self) -> None:
        latency = round(time.perf_counter() - self._start, 3)
        _write_jsonl(asdict(ToolEvent(
            session_id=self._session_id, turn=self._turn,
            tool=self._tool_name, status=self._status,
            latency_seconds=latency,
            command_preview=self._command_preview,
            exit_code=self._exit_code, retry_of=self._retry_of,
        )))
        if _PROM_AVAILABLE:
            _prom_tool_calls.labels(tool=self._tool_name, status=self._status).inc()
            if self._retry_of is not None:
                _prom_tool_retries.inc()


recorder = MetricsRecorder()
