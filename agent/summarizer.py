"""
agent/summarizer.py — 长期摘要触发器

职责:
  - 判断是否需要触发摘要（memory.needs_summarization()）
  - 调用 LLM 生成新摘要
  - 更新 memory 并记录指标

与 agent/loop.py 解耦：loop 在每轮结束时调用 summarizer.maybe_update()，
不需要知道摘要的生成逻辑。
"""
from __future__ import annotations

import time
from typing import Optional

from infra.llm import LLMClient
from memory.session import SessionMemory
from observe.metrics import recorder

SUMMARIZE_PROMPT = """\
Please update the long-term session summary.

Write a concise (≤400 words) structured summary covering:
- Cluster / namespace scope of this session
- Resources examined (kind, name, namespace, observed status)
- Problems found and their root causes (if determined)
- Actions taken or suggested
- Outstanding open questions

Be precise: include actual resource names, namespaces, error messages, metrics.
Omit conversational fluff.

Respond with ONLY the summary text — no preamble, no markdown headers.
"""

SUMMARIZE_SYSTEM = "You are a precise technical summarizer. Output only the summary."


class Summarizer:
    """
    按需触发长期摘要生成。

    设计为无状态——每次调用 maybe_update() 都是幂等的：
    如果不需要摘要，直接返回；如果需要，生成并持久化。
    """

    def __init__(self, llm: LLMClient):
        self._llm = llm

    def maybe_update(
        self,
        memory: SessionMemory,
        turn_ctx=None,
    ) -> bool:
        """
        如果满足触发条件，生成并保存新的长期摘要。

        Args:
            memory: 当前会话记忆对象
            turn_ctx: MetricsRecorder 的 turn context（用于标记 summarization 事件）

        Returns:
            True  — 触发了摘要更新
            False — 不需要更新
        """
        if not memory.needs_summarization() or not memory.short_term:
            return False

        t0 = time.perf_counter()
        try:
            msgs = self._build_messages(memory)
            response = self._llm.create(
                system=SUMMARIZE_SYSTEM,
                messages=msgs,
                max_tokens=1024,
            )
            summary_text = "".join(
                b.text for b in response.content if hasattr(b, "text")
            ).strip()

            if not summary_text:
                return False

            memory.update_long_term(summary_text)
            latency = round(time.perf_counter() - t0, 3)

            if turn_ctx:
                turn_ctx.mark_summarization()
            recorder.record_summarization(
                memory.session_id, memory.turn_count, len(summary_text), latency
            )
            return True

        except Exception:
            # 摘要生成失败是非致命的，不影响主流程
            return False

    @staticmethod
    def _build_messages(memory: SessionMemory) -> list[dict]:
        msgs: list[dict] = []
        if memory.long_term_summary:
            msgs.append({
                "role": "user",
                "content": (
                    "Previous summary:\n\n"
                    + memory.long_term_summary
                    + "\n\nHere are the most recent conversation turns:"
                ),
            })
            msgs.append({"role": "assistant", "content": "Understood."})
        msgs.extend(memory.short_term)
        msgs.append({"role": "user", "content": SUMMARIZE_PROMPT})
        return msgs
