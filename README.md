# K8s Agent

A natural-language Kubernetes operations assistant powered by Claude.
It translates your plain-language questions into `kubectl` commands, executes them safely, and explains the results.

The ReAct loop is orchestrated with **LangGraph**; the model layer stays
vendor-neutral behind an `LLMProvider` Protocol, and an optional RAG layer lets
the agent consult past sessions and the official Kubernetes docs. See
[`DESIGN.md`](DESIGN.md) for the full architecture rationale.

## Features

- **Natural language input** — ask in English, Chinese, or any language Claude understands
- **kubectl-based** — works with all CRDs without any special configuration
- **Safety layer** — only read-only verbs (`get`, `describe`, `logs`, `top`, `exec`, …) are allowed; destructive operations are blocked
- **Multi-turn sessions** — conversation + three-layer memory persist across runs (LangGraph SqliteSaver checkpointer); resume any session by id
- **Optional RAG runbook** — semantic recall over past diagnoses + K8s docs via `search_runbook` (enabled when `DASHSCOPE_API_KEY` is set)
- **Pluggable models** — main and summarizer roles route independently via env vars
- **Dual mode** — CLI for quick queries / interactive REPL, or HTTP service for integration
- **Streaming** — responses stream as they are generated
- **Observability** — per-turn JSONL metrics + optional Prometheus endpoint (tokens, cache hits, tool errors, retries)

## Setup

```bash
cd k8s-agent
pip install -r requirements.txt
export ANTHROPIC_API_KEY="sk-ant-..."

# Optional: enable the RAG runbook layer
export DASHSCOPE_API_KEY="sk-..."
```

Make sure `kubectl` is in your `PATH` and configured to reach your cluster (`~/.kube/config`).

State is stored under `~/.k8s-agent/`:

```
~/.k8s-agent/
  checkpoints.sqlite     # LangGraph State (conversation + three-layer memory), per session
  session_index.sqlite   # session metadata (for --list-sessions)
  metrics.jsonl          # per-event metrics (append-only)
  runbook.db/            # chromadb persistence (RAG), only when enabled
```

## CLI mode

The top-level entry point is `main.py` (a thin Click wrapper over `app.cli`).

```bash
# Ask a question (streams by default)
python main.py "查看所有命名空间下的 pod"
python main.py "describe the nginx deployment in the prod namespace"

# Disable streaming (wait for full response)
python main.py --no-stream "list all nodes and their status"

# Use a different model / cap tool iterations
python main.py --model claude-opus-4-6 "what CRDs are installed?"
python main.py --max-iterations 30 "diagnose the crashlooping pod in default"
```

Running with no query argument starts an interactive REPL.

### Sessions

```bash
python main.py --list-sessions         # list all sessions (newest first)
python main.py --resume <session-id>   # resume a session's REPL with full history
```

### RAG runbook (requires `DASHSCOPE_API_KEY`)

```bash
python main.py --ingest-k8s-docs /path/to/kubernetes/website  # bulk-ingest official docs
python main.py --ingest-session <session-id>                  # ingest one session's findings
python main.py --runbook stats                                # source distribution
python main.py --runbook list                                 # list entries (first 50)
python main.py --runbook clear                                # wipe all (irreversible, confirms)
```

Sessions that finish naturally are auto-ingested into the runbook, so the agent
gets better at recurring error patterns over time.

## HTTP service mode

```bash
python main.py serve --host 0.0.0.0 --port 8080 --reload
# or directly:
uvicorn app.server:app --host 0.0.0.0 --port 8080 --reload
```

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/metrics` | Prometheus metrics (when `prometheus_client` is installed) |
| `GET` | `/metrics/recent` | Recent metric events (JSON) |
| `GET` | `/sessions` | List all sessions |
| `POST` | `/sessions` | Create a session |
| `GET` | `/sessions/{id}` | Session info (metadata + memory) |
| `GET` | `/sessions/{id}/metrics` | Per-session metrics |
| `DELETE` | `/sessions/{id}` | Delete a session |
| `POST` | `/sessions/{id}/chat` | Multi-turn chat → full JSON response |
| `POST` | `/sessions/{id}/chat/stream` | Multi-turn chat → SSE stream |
| `POST` | `/query` | One-off query (fresh session) → full JSON response |
| `POST` | `/query/stream` | One-off query → SSE stream |

### Example requests

```bash
# One-off full response
curl -s -X POST http://localhost:8080/query \
  -H "Content-Type: application/json" \
  -d '{"query": "列出所有 pod，显示哪些不健康"}' | jq .

# Streaming (SSE)
curl -N -X POST http://localhost:8080/query/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "describe the kube-dns deployment"}'

# Multi-turn: create a session, then chat against it
SID=$(curl -s -X POST http://localhost:8080/sessions -d '{}' -H 'Content-Type: application/json' | jq -r .session_id)
curl -s -X POST http://localhost:8080/sessions/$SID/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "诊断 default 命名空间里 crashloop 的 pod"}' | jq .
```

## Configuration (environment variables)

| Variable | Purpose |
|----------|---------|
| `ANTHROPIC_API_KEY` / `ANTHROPIC_AUTH_TOKEN` / `ANTHROPIC_BASE_URL` | Anthropic credentials / gateway |
| `K8S_AGENT_MAIN_PROVIDER` / `K8S_AGENT_MAIN_MODEL` | main-role provider & model (default: anthropic) |
| `K8S_AGENT_SUMMARIZER_PROVIDER` / `K8S_AGENT_SUMMARIZER_MODEL` | summarizer role (falls back to main) |
| `DASHSCOPE_API_KEY` | enables the RAG runbook (embedding + rerank) |
| `K8S_AGENT_RAG_DISABLED` | explicit RAG kill switch |
| `K8S_AGENT_RAG_DB_PATH` / `K8S_AGENT_RAG_EMBEDDING_MODEL` / `K8S_AGENT_RAG_RERANK_MODEL` | RAG overrides |

## Safety rules

Allowed verbs: `get`, `describe`, `logs`, `top`, `exec`, `explain`, `version`, `api-resources`, `api-versions`, `cluster-info`, `config view/get-contexts/current-context`

Blocked: `delete`, `apply`, `create`, `patch`, `edit`, `scale`, `drain`, `cordon`, `taint`, `rollout`, `run`, …

Protected namespaces for exec: `kube-system`, `kube-public`, `kube-node-lease`

## Project structure

```
k8s-agent/
├── main.py            # top-level entry (CLI + `serve`)
├── core/              # zero-dep domain models, safety rules, Pydantic validation
├── infra/             # external IO
│   ├── kubectl.py     #   subprocess kubectl wrappers
│   ├── session_index.py  # session metadata index (sqlite)
│   ├── llm/           #   vendor-neutral LLMProvider Protocol + AnthropicProvider
│   │   └── langchain_adapter.py  # ProviderChatModel: bridge to LangGraph
│   └── retriever/     #   RAG layer (chromadb + DashScope embed/rerank)
├── memory/            # prompt assembly (build_system_prompt → CacheSegments)
├── agent/             # LangGraph orchestration
│   ├── graph.py       #   StateGraph: agent / tools / memory_update / summarize
│   ├── loop.py        #   K8sAgent facade (sessions, chat, streaming)
│   └── tools.py       #   tool specs + ToolDispatcher (validate → safety → exec → metrics)
├── observe/           # metrics (JSONL + optional Prometheus)
├── app/               # cli.py (Click REPL/RAG cmds) + server.py (FastAPI + SSE)
├── scripts/           # one-off ops (migrate old JSON sessions → checkpointer)
└── _legacy/           # archived v1 single-file implementation (not built)
```

## Testing

```bash
pytest tests/          # graph integration (fake provider + MemorySaver),
                       # adapter, loop facade, migration — no real API/kubectl needed
```
