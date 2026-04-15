"""
app/server.py — FastAPI HTTP 服务

Run:
  uvicorn app.server:app --host 0.0.0.0 --port 8080 --reload

Endpoints:
  GET  /health
  GET  /metrics                           Prometheus 指标
  GET  /metrics/recent                    最近 N 条 JSONL 记录
  GET  /sessions                          列出所有持久化会话
  POST /sessions                          创建新会话
  GET  /sessions/{id}                     查看会话状态 + 记忆
  GET  /sessions/{id}/metrics             该会话聚合指标
  DELETE /sessions/{id}                   从内存卸载
  POST /sessions/{id}/chat                完整回复
  POST /sessions/{id}/chat/stream         SSE 流式回复
  POST /query                             无状态单次查询
  POST /query/stream                      无状态单次查询 SSE
"""

import asyncio
import os
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse, PlainTextResponse
from pydantic import BaseModel

from agent.loop import K8sAgent
from memory.session import SessionMemory
from observe.metrics import recorder, _PROM_AVAILABLE

app = FastAPI(
    title="K8s Agent",
    description="Layered K8s assistant: three-layer memory · ReAct · Prometheus",
    version="1.0.0",
)

_cache: dict[str, K8sAgent] = {}


def _api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY is not set.")
    return key


def _get_or_load(session_id: str) -> K8sAgent:
    if session_id in _cache:
        return _cache[session_id]
    try:
        agent = K8sAgent.resume_session(session_id, api_key=_api_key())
        _cache[session_id] = agent
        return agent
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")


# ── Models ─────────────────────────────────────────────────────────────────────

class CreateSessionRequest(BaseModel):
    model: str = "claude-opus-4-6"
    max_iterations: int = 20

class CreateSessionResponse(BaseModel):
    session_id: str
    model: str

class SessionInfoResponse(BaseModel):
    session_id: str
    turn_count: int
    model: str
    cluster_context: str
    created_at: str
    updated_at: str
    working_memory: dict
    long_term_summary: str

class ChatRequest(BaseModel):
    query: str

class ChatResponse(BaseModel):
    session_id: str
    query: str
    answer: str
    turn: int

class QueryRequest(BaseModel):
    query: str
    model: str = "claude-opus-4-6"
    max_iterations: int = 20

class QueryResponse(BaseModel):
    query: str
    answer: str
    session_id: str


# ── Health ─────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "cached_sessions": len(_cache),
            "prometheus_available": _PROM_AVAILABLE}


# ── Prometheus ─────────────────────────────────────────────────────────────────

@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics():
    if not _PROM_AVAILABLE:
        raise HTTPException(status_code=503,
                            detail="prometheus_client not installed. pip install prometheus_client")
    from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
    return PlainTextResponse(generate_latest().decode(), media_type=CONTENT_TYPE_LATEST)


@app.get("/metrics/recent")
async def recent_metrics(n: int = Query(default=50, ge=1, le=1000)):
    return {"records": recorder.tail(n)}


# ── Sessions ───────────────────────────────────────────────────────────────────

@app.get("/sessions")
async def list_sessions():
    return {"sessions": SessionMemory.list_sessions()}


@app.post("/sessions", response_model=CreateSessionResponse)
async def create_session(req: CreateSessionRequest = CreateSessionRequest()):
    agent = K8sAgent.new_session(api_key=_api_key(), model=req.model,
                                  max_iterations=req.max_iterations)
    _cache[agent.session_id] = agent
    return CreateSessionResponse(session_id=agent.session_id, model=req.model)


@app.get("/sessions/{session_id}", response_model=SessionInfoResponse)
async def get_session(session_id: str):
    agent = _get_or_load(session_id)
    meta = agent.mem.to_dict()["metadata"]
    return SessionInfoResponse(
        session_id=session_id, turn_count=agent.turn_count, model=meta["model"],
        cluster_context=meta.get("cluster_context", ""),
        created_at=meta["created_at"], updated_at=meta["updated_at"],
        working_memory=agent.mem.working_memory,
        long_term_summary=agent.mem.long_term_summary,
    )


@app.get("/sessions/{session_id}/metrics")
async def session_metrics(session_id: str):
    _get_or_load(session_id)
    return {"session_id": session_id, "metrics": recorder.session_summary(session_id)}


@app.delete("/sessions/{session_id}")
async def unload_session(session_id: str):
    _get_or_load(session_id)
    _cache.pop(session_id, None)
    return {"unloaded": session_id, "note": "session persisted on disk"}


# ── Chat ────────────────────────────────────────────────────────────────────────

@app.post("/sessions/{session_id}/chat", response_model=ChatResponse)
async def session_chat(session_id: str, req: ChatRequest):
    agent = _get_or_load(session_id)
    loop = asyncio.get_event_loop()
    answer = await loop.run_in_executor(None, agent.chat, req.query)
    return ChatResponse(session_id=session_id, query=req.query,
                        answer=answer, turn=agent.turn_count)


@app.post("/sessions/{session_id}/chat/stream")
async def session_chat_stream(session_id: str, req: ChatRequest):
    agent = _get_or_load(session_id)
    return _sse_response(agent, req.query)


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    agent = K8sAgent.new_session(api_key=_api_key(), model=req.model,
                                  max_iterations=req.max_iterations)
    loop = asyncio.get_event_loop()
    answer = await loop.run_in_executor(None, agent.chat, req.query)
    return QueryResponse(query=req.query, answer=answer, session_id=agent.session_id)


@app.post("/query/stream")
async def query_stream(req: QueryRequest):
    agent = K8sAgent.new_session(api_key=_api_key(), model=req.model,
                                  max_iterations=req.max_iterations)
    return _sse_response(agent, req.query)


def _sse_response(agent: K8sAgent, query_text: str) -> StreamingResponse:
    async def event_gen():
        loop = asyncio.get_event_loop()
        queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

        def producer():
            try:
                for chunk in agent.chat_streaming(query_text):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        loop.run_in_executor(None, producer)
        while True:
            chunk = await queue.get()
            if chunk is None:
                yield "event: done\ndata: \n\n"; break
            yield f"data: {chunk.replace(chr(10), chr(92)+'n')}\n\n"

    return StreamingResponse(
        event_gen(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
