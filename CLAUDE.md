# CLAUDE.md

Guidance for Claude Code when working in this repo. Read [`DESIGN.md`](DESIGN.md)
for the full "why" behind each decision; this file is the operational quick-reference.

## What this is

A natural-language Kubernetes ops assistant powered by Claude. It turns plain
questions into **read-only** `kubectl` commands, executes them safely, and
explains results. The ReAct loop is orchestrated with **LangGraph**; the model
layer is vendor-neutral behind an `LLMProvider` Protocol; an optional RAG layer
recalls past diagnoses + K8s docs.

## Commands

```bash
pip install -r requirements.txt          # deps (Python 3.13)

# Run (CLI)
python main.py "查看所有 pod"             # one-off, streams by default
python main.py                           # interactive REPL
python main.py --resume <id>             # resume a session
python main.py --list-sessions

# Run (HTTP)
python main.py serve --port 8080         # or: uvicorn app.server:app --reload

# Test — no real API / kubectl / DashScope needed (fake provider + MemorySaver)
pytest tests/
pytest tests/test_graph.py -k recursion  # single test
```

There is no Makefile / pyproject / lint config. Tests are plain `pytest`.

## Architecture (layering)

Strict one-way dependency: `core ← infra ← memory ← agent ← app`. `observe/` is
cross-cutting (any layer may import it).

```
core/      zero-dep domain models, safety allowlist/blocklist, Pydantic validation
infra/     external IO: kubectl, session_index (sqlite), llm/ (Provider Protocol), retriever/ (RAG)
memory/    prompt assembly (build_system_prompt → list[CacheSegment])
agent/     LangGraph orchestration: graph.py (StateGraph), loop.py (K8sAgent facade), tools.py
observe/   metrics (JSONL + optional Prometheus)
app/       cli.py (Click), server.py (FastAPI + SSE)
scripts/   one-off migration tool
_legacy/   archived v1 single-file impl — DO NOT touch or import
```

## Critical rules

1. **LangGraph/langchain imports are confined to exactly 3 files**:
   `agent/graph.py`, `agent/loop.py`, `infra/llm/langchain_adapter.py`. Do NOT
   import langgraph/langchain anywhere in `core/`, `infra/retriever/`,
   `infra/llm/` (except the adapter), `observe/`, or `memory/`. The adapter
   (`ProviderChatModel`) is the only bridge between LangChain and `LLMProvider`.

2. **Never break prompt cache.** The system prompt must reach the provider as
   `list[CacheSegment]` via `bind(system_segments=...)`. Never collapse it into a
   LangChain `SystemMessage` string, and never put dynamic content (timestamps,
   UUIDs) into `STATIC_RULES` in `agent/graph.py`. The first segment
   (`STATIC_RULES`, ~1100 tokens) is `cacheable=True`; everything dynamic is
   `cacheable=False`. See DESIGN §5.

3. **Safety is non-negotiable.** Only read-only kubectl verbs are allowed
   (`core/safety.py` allowlist). All command execution goes through
   `ToolDispatcher` (`agent/tools.py`): validate → safety → exec → metrics.
   Don't add a path that bypasses it. Destructive verbs must stay blocked.

4. **`is_error` drives ReAct reflection.** `ToolDispatcher` returns
   `is_error=True` on validation failure / safety block / non-zero exit / RAG
   misconfig. The tools node maps it to `ToolMessage(status="error")`; the
   adapter translates that to anthropic `tool_result.is_error`. Keep this chain
   intact.

5. **State lives in the LangGraph checkpointer**, not JSON files. `AgentState`
   (messages / working_memory / long_term_summary / turn_count …) is persisted by
   `SqliteSaver` at `~/.k8s-agent/checkpoints.sqlite`, keyed by
   `thread_id=session_id`. `session_index.sqlite` holds list-sessions metadata.
   `memory/session.py` + `infra/store.py` are **legacy** (type hints + migration
   script only) — don't build new runtime logic on them.

6. **thinking signatures must round-trip.** AIMessage thinking blocks live in
   `additional_kwargs["thinking_blocks"]`; the adapter re-injects them
   (order: thinking → text → tool_use) on the return trip. Dropping them → Anthropic 400.

## Graph topology (`agent/graph.py`)

```
START → agent
agent ──(tool_calls)──► tools ──► memory_update ──► (back to agent)
      └──(no calls)───► memory_update ──► summarize ──► END
```

- `agent`: builds CacheSegment prompt, windows messages, calls model
- `tools`: reuses `ToolDispatcher`
- `memory_update`: parses ```memory-update``` blocks → merges into `working_memory`
- `summarize`: every 5 turns → long-term summary; also auto-ingests to RAG (natural-end path only)

Tool-call budget is `recursion_limit ≈ 2*max_iterations`; overflow raises
`GraphRecursionError`, which the facade catches as a "result may be incomplete" reply.

## Conventions

- Comments and docstrings in this repo are in **Chinese**; match the surrounding style.
- Adding a tool: define a `ToolSpec`, route it in `ToolDispatcher`, add a Pydantic
  input schema in `core/validation.py`. Gate optional tools in `build_tool_specs`.
- RAG is optional: absent `DASHSCOPE_API_KEY`, `create_retriever_if_enabled()`
  returns `None`, `search_runbook` isn't registered, and the summarize node skips
  ingest. Don't assume a retriever exists.
- Model routing is via env vars (`K8S_AGENT_MAIN_*` / `K8S_AGENT_SUMMARIZER_*`),
  not config files. Per-provider auth env (`ANTHROPIC_*`) keeps its native names.

## Gotchas

- `checkpoints.sqlite` keeps every superstep + full message history (window is a
  view, not a prune) — it grows; expected for a single-user CLI.
- chromadb 0.5.x emits posthog telemetry noise; `infra/retriever/store.py`
  silences it via env var + logger level **before** import. Keep that ordering.
- DashScope: embedding uses the OpenAI-compatible endpoint, rerank uses the native
  endpoint (no compatible-mode equivalent). HTTP errors are wrapped to surface the
  response body — don't replace with a bare `raise_for_status()`.
- The git default branch is `main`; current work is on `feat/langgraph-migration`.
