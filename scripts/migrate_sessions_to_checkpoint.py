"""
scripts/migrate_sessions_to_checkpoint.py — 旧 JSON 会话 → LangGraph checkpointer

一次性迁移工具（非运行时）。把 ~/.k8s-agent/sessions/*.json 里的会话:
  - short_term（anthropic 风格 dict 消息）→ LangChain 消息
  - working_memory / long_term / metadata → 种入 graph State + session_index

用法:
  python -m scripts.migrate_sessions_to_checkpoint          # 迁移全部
  python -m scripts.migrate_sessions_to_checkpoint --dry-run

幂等：已存在 checkpoint 的会话默认跳过（--force 覆盖）。
旧 JSON 不删除（保留以备回滚）。
"""
from __future__ import annotations

import argparse
import sys
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from infra.store import default_store
from infra.session_index import default_index
from agent.loop import _get_checkpointer, DEFAULT_MODEL
from agent.graph import build_graph, empty_working_memory


def _short_term_to_lc(short_term: list[dict]) -> list:
    """anthropic 风格 dict 消息列表 → LangChain 消息列表。

    形态（见 memory/session.py）:
      {"role":"user", "content": "<str>"}                      → HumanMessage
      {"role":"assistant", "content":[{type:text|tool_use|thinking}...]} → AIMessage
      {"role":"user", "content":[{type:tool_result,...}...]}   → ToolMessage(s)
    """
    out: list = []
    for msg in short_term:
        role = msg.get("role")
        content = msg.get("content")

        if role == "user" and isinstance(content, str):
            out.append(HumanMessage(content))

        elif role == "user" and isinstance(content, list):
            # tool_result 群 → 多条 ToolMessage
            for item in content:
                if isinstance(item, dict) and item.get("type") == "tool_result":
                    out.append(ToolMessage(
                        content=_tr_content(item.get("content", "")),
                        tool_call_id=item.get("tool_use_id", ""),
                        status="error" if item.get("is_error") else "success",
                    ))

        elif role == "assistant":
            out.append(_assistant_to_ai(content))

    return out


def _assistant_to_ai(content: Any) -> AIMessage:
    if isinstance(content, str):
        return AIMessage(content)

    text_parts: list[str] = []
    tool_calls: list[dict] = []
    thinking_blocks: list[dict] = []
    for item in content or []:
        if not isinstance(item, dict):
            continue
        t = item.get("type")
        if t == "text":
            text_parts.append(item.get("text", ""))
        elif t == "tool_use":
            tool_calls.append({
                "name": item.get("name", ""),
                "args": item.get("input", {}),
                "id": item.get("id", ""),
                "type": "tool_call",
            })
        elif t == "thinking":
            tb: dict = {"thinking": item.get("thinking", "")}
            if item.get("signature"):
                tb["signature"] = item["signature"]
            thinking_blocks.append(tb)

    kwargs: dict = {"content": "".join(text_parts)}
    if tool_calls:
        kwargs["tool_calls"] = tool_calls
    if thinking_blocks:
        kwargs["additional_kwargs"] = {"thinking_blocks": thinking_blocks}
    return AIMessage(**kwargs)


def _tr_content(c: Any) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in c
        )
    return str(c)


def migrate_one(session_id: str, data: dict, *, force: bool, dry_run: bool) -> str:
    cp = _get_checkpointer()
    cfg = {"configurable": {"thread_id": session_id}}

    if not force and cp.get(cfg) is not None:
        return "skip (already migrated)"

    meta = data.get("metadata", {})
    model = meta.get("model") or DEFAULT_MODEL
    wm = data.get("working_memory") or empty_working_memory()
    wm.setdefault("resources", {})
    wm.setdefault("open_questions", [])
    wm.setdefault("cluster_context", meta.get("cluster_context", ""))
    long_term = data.get("long_term", {})

    state = {
        "messages": _short_term_to_lc(data.get("short_term", [])),
        "working_memory": wm,
        "long_term_summary": long_term.get("summary", "") or "",
        "last_summarized_turn": int(long_term.get("last_summarized_at_turn", 0)),
        "turn_count": int(meta.get("turn_count", 0)),
        "session_id": session_id,
        "model": model,
        "tool_index": 0,
    }

    if dry_run:
        return (f"would migrate ({len(state['messages'])} msgs, "
                f"turn={state['turn_count']}, model={model})")

    # 用一个最小 graph（无 provider 调用，只 update_state）种入 checkpoint
    graph = build_graph(_NullProvider(model), checkpointer=cp)
    graph.update_state(cfg, state)
    default_index.create(session_id, model, wm.get("cluster_context", ""))
    default_index.touch(session_id, turn_count=state["turn_count"],
                        cluster_context=wm.get("cluster_context", ""), model=model)
    return f"migrated ({len(state['messages'])} msgs, turn={state['turn_count']})"


class _NullProvider:
    """仅用于 build_graph 构造（迁移只调 update_state，不会触发模型）。"""
    name = "null"
    capabilities = 0

    def __init__(self, model: str):
        self.model = model

    def stream(self, params):  # pragma: no cover - 迁移路径不调用
        raise RuntimeError("migration graph must not call the model")

    def complete(self, params):  # pragma: no cover
        raise RuntimeError("migration graph must not call the model")


def main() -> None:
    ap = argparse.ArgumentParser(description="Migrate old JSON sessions to LangGraph checkpointer")
    ap.add_argument("--dry-run", action="store_true", help="只打印将要迁移的内容")
    ap.add_argument("--force", action="store_true", help="覆盖已迁移的会话")
    ap.add_argument("--session", default=None, help="只迁移指定 session_id")
    args = ap.parse_args()

    metas = default_store.list_all()
    if args.session:
        metas = [m for m in metas if m.get("session_id") == args.session]
    if not metas:
        print("没有找到旧 JSON 会话。")
        return

    print(f"发现 {len(metas)} 个旧会话{'（dry-run）' if args.dry_run else ''}：\n")
    ok = 0
    for m in metas:
        sid = m.get("session_id")
        if not sid:
            continue
        try:
            data = default_store.load(sid)
            result = migrate_one(sid, data, force=args.force, dry_run=args.dry_run)
            print(f"  {sid[:8]}…  {result}")
            if result.startswith(("migrated", "would")):
                ok += 1
        except Exception as e:
            print(f"  {sid[:8]}…  ERROR: {e}", file=sys.stderr)

    print(f"\n完成：{ok}/{len(metas)}"
          f"{'（dry-run，未写入）' if args.dry_run else ' 已写入 checkpointer'}")


if __name__ == "__main__":
    main()
