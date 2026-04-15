# K8s Agent

A natural-language Kubernetes operations assistant powered by Claude.  
It translates your plain-language questions into `kubectl` commands, executes them safely, and explains the results.

## Features

- **Natural language input** — ask in English, Chinese, or any language Claude understands
- **kubectl-based** — works with all CRDs without any special configuration
- **Safety layer** — only read-only verbs (`get`, `describe`, `logs`, `top`, `exec`, …) are allowed; destructive operations are blocked
- **Dual mode** — CLI for quick queries or HTTP service for integration
- **Streaming** — responses stream as they are generated

## Setup

```bash
cd k8s-agent
pip install -r requirements.txt
export ANTHROPIC_API_KEY="sk-ant-..."
```

Make sure `kubectl` is in your `PATH` and configured to reach your cluster (`~/.kube/config`).

## CLI mode

```bash
# Ask a question (streams by default)
python cli.py "查看所有命名空间下的 pod"
python cli.py "describe the nginx deployment in the prod namespace"
python cli.py "show me the logs of the last 100 lines of pod my-app-xyz"

# Disable streaming (wait for full response)
python cli.py --no-stream "list all nodes and their status"

# Use a different model
python cli.py --model claude-opus-4-6 "what CRDs are installed?"
```

## HTTP service mode

```bash
uvicorn server:app --host 0.0.0.0 --port 8080 --reload
```

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/query` | Single query → full JSON response |
| `POST` | `/query/stream` | Single query → SSE stream |

### Example requests

```bash
# Full response
curl -s -X POST http://localhost:8080/query \
  -H "Content-Type: application/json" \
  -d '{"query": "列出所有 pod，显示哪些不健康"}' | jq .

# Streaming (SSE)
curl -N -X POST http://localhost:8080/query/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "describe the kube-dns deployment"}'
```

## Safety rules

Allowed verbs: `get`, `describe`, `logs`, `top`, `exec`, `explain`, `version`, `api-resources`, `api-versions`, `cluster-info`, `config view/get-contexts/current-context`

Blocked: `delete`, `apply`, `create`, `patch`, `edit`, `scale`, `drain`, `cordon`, `taint`, `rollout`, `run`, …

Protected namespaces for exec: `kube-system`, `kube-public`, `kube-node-lease`

## File structure

```
k8s-agent/
├── requirements.txt   # Python dependencies
├── safety.py          # Command allowlist / blocklist
├── executor.py        # subprocess kubectl wrappers
├── tools.py           # Claude tool schemas
├── agent.py           # Core agent loop (Claude API)
├── cli.py             # CLI entry point (Click)
└── server.py          # HTTP service (FastAPI + SSE)
```
