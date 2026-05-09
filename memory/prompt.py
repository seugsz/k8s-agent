"""
memory/prompt.py — 动态 system prompt 拼装

唯一知道 prompt 格式的模块。
agent 层调用 build_system_prompt(static_rules, memory) 得到分段后的 system prompt。

返回 list[CacheSegment] 而非单个字符串，由调用方决定：
  - 主循环传给 provider.stream(CallParams(system=segments))，让支持 prefix cache
    的 provider（如 Anthropic）在不变的段尾打 cache 标记
  - 不需要 cache 的场景（如 summarizer）调 segments_to_text() 合并成字符串

组成:
  [static_rules]           — 规则/工具说明/ReAct 指令（不变，cacheable=True）
  [LONG-TERM SUMMARY]      — 5 轮一变（cacheable=False）
  [WORKING MEMORY]         — 每轮可能变（cacheable=False）
"""
from __future__ import annotations

from infra.llm import CacheSegment
from memory.session import SessionMemory


def build_system_prompt(static_rules: str, memory: SessionMemory) -> list[CacheSegment]:
    """
    动态拼装 system prompt 为可缓存分段列表。

    Args:
        static_rules: 不变的规则文本（来自 agent/loop.py 的 STATIC_RULES 常量）
        memory: 当前会话记忆对象

    Returns:
        分段列表。第一段（static_rules）标记 cacheable=True 以利用 prefix cache，
        后续动态段标记 cacheable=False。
    """
    segments: list[CacheSegment] = [CacheSegment(text=static_rules, cacheable=True)]

    if memory.long_term_summary:
        segments.append(CacheSegment(
            text=(
                "━━━ LONG-TERM SESSION SUMMARY ━━━\n"
                "Distilled knowledge from earlier in this session. "
                "Treat as authoritative — do NOT re-fetch data already captured here.\n\n"
                + memory.long_term_summary
            ),
            cacheable=False,
        ))

    wm_text = _render_working_memory(memory)
    if wm_text:
        segments.append(CacheSegment(text=wm_text, cacheable=False))

    return segments


def segments_to_text(segments: list[CacheSegment]) -> str:
    """合并分段为单字符串（不需要 cache 的 provider 或调用场景使用）。"""
    return "\n\n".join(seg.text for seg in segments)


# ── 内部：工作记忆渲染 ────────────────────────────────────────────────────────

def _render_working_memory(memory: SessionMemory) -> str:
    """渲染工作记忆段，无内容时返回空字符串。"""
    wm = memory.working_memory
    lines: list[str] = []

    if wm.get("cluster_context"):
        lines.append(f"Cluster context : {wm['cluster_context']}")

    if wm["resources"]:
        lines.append("\nObserved resources this session:")
        for r in wm["resources"].values():
            lines.append(
                f"  [{r['kind']}] {r['namespace']}/{r['name']}"
                f"  status={r['status'] or '?'}"
                f"  (turn {r['last_seen_at_turn']})"
            )
            for e in r.get("key_events", [])[-5:]:
                lines.append(f"    event: {e}")
            for ln in r.get("key_logs", [])[-5:]:
                lines.append(f"    log  : {ln}")
            if r.get("notes"):
                lines.append(f"    notes: {r['notes']}")

    if wm.get("open_questions"):
        lines.append("\nOpen questions:")
        for q in wm["open_questions"]:
            lines.append(f"  ❓ {q}")

    if not lines:
        return ""

    return (
        "━━━ WORKING MEMORY (auto-updated each turn) ━━━\n"
        "Structured resource snapshot. "
        "Prefer this over re-fetching unless the user asks for a refresh.\n\n"
        + "\n".join(lines)
    )
