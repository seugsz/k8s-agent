"""
memory/prompt.py — 动态 system prompt 拼装

唯一知道 prompt 格式的模块。
agent 层调用 build_system_prompt(static_rules, memory) 得到完整 system prompt。

组成:
  [static_rules]           — 规则/工具说明/ReAct 指令（不变）
  [LONG-TERM SUMMARY]      — Claude 提炼的持久摘要（有则注入）
  [WORKING MEMORY]         — 结构化资源快照（有则注入）
"""
from __future__ import annotations
from memory.session import SessionMemory


def build_system_prompt(static_rules: str, memory: SessionMemory) -> str:
    """
    动态拼装 system prompt。

    Args:
        static_rules: 不变的规则文本（来自 agent/loop.py 的 STATIC_RULES 常量）
        memory: 当前会话记忆对象

    Returns:
        拼装完成的完整 system prompt 字符串
    """
    parts: list[str] = [static_rules]

    # ── 长期摘要 ────────────────────────────────────────────────────────────────
    if memory.long_term_summary:
        parts.append(
            "━━━ LONG-TERM SESSION SUMMARY ━━━\n"
            "Distilled knowledge from earlier in this session. "
            "Treat as authoritative — do NOT re-fetch data already captured here.\n\n"
            + memory.long_term_summary
        )

    # ── 工作记忆 ────────────────────────────────────────────────────────────────
    wm = memory.working_memory
    wm_lines: list[str] = []

    if wm.get("cluster_context"):
        wm_lines.append(f"Cluster context : {wm['cluster_context']}")

    if wm["resources"]:
        wm_lines.append("\nObserved resources this session:")
        for r in wm["resources"].values():
            wm_lines.append(
                f"  [{r['kind']}] {r['namespace']}/{r['name']}"
                f"  status={r['status'] or '?'}"
                f"  (turn {r['last_seen_at_turn']})"
            )
            for e in r.get("key_events", [])[-5:]:
                wm_lines.append(f"    event: {e}")
            for ln in r.get("key_logs", [])[-5:]:
                wm_lines.append(f"    log  : {ln}")
            if r.get("notes"):
                wm_lines.append(f"    notes: {r['notes']}")

    if wm.get("open_questions"):
        wm_lines.append("\nOpen questions:")
        for q in wm["open_questions"]:
            wm_lines.append(f"  ❓ {q}")

    if wm_lines:
        parts.append(
            "━━━ WORKING MEMORY (auto-updated each turn) ━━━\n"
            "Structured resource snapshot. "
            "Prefer this over re-fetching unless the user asks for a refresh.\n\n"
            + "\n".join(wm_lines)
        )

    return "\n\n".join(parts)
