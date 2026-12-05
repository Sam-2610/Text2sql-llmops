import json
import os
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import (CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge,
                               Histogram, generate_latest)
from pydantic import BaseModel, Field

from llmops.config import Settings, load_settings
from llmops.evaluation.metrics import extract_sql, run_sql
from llmops.logger import get_logger
from llmops.prompts import build_prompt
from llmops.serving.backends import Backend, PromptTooLong, make_backend

log = get_logger("llmops.serving")


class GenerateRequest(BaseModel):
    context: str = Field(min_length=1, max_length=8000)
    question: str = Field(min_length=1, max_length=1000)


class GenerateResponse(BaseModel):
    request_id: str
    sql: str
    executes: bool
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    artifact: str


class FeedbackRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=32)
    rating: Literal["up", "down"]
    corrected_sql: str | None = Field(default=None, max_length=4000)


def append_jsonl(path: Path, record: dict, lock: threading.Lock) -> None:
    try:
        with lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
    except OSError:
        log.warning("could not write %s", path)   # logging must never break serving


def build_metrics(artifact: str) -> SimpleNamespace:
    reg = CollectorRegistry()   # one registry per app, so tests can create many apps
    m = SimpleNamespace(
        registry=reg,
        http=Counter("t2s_http_requests_total", "HTTP requests",
                     ["path", "status"], registry=reg),
        latency=Histogram("t2s_request_seconds", "Request time: queue plus generation",
                          buckets=(1, 2, 4, 6, 8, 10, 15, 20, 30, 60), registry=reg),
        queue=Histogram("t2s_queue_seconds", "Time spent waiting for the model",
                        buckets=(0.01, 0.1, 0.5, 1, 2, 5, 10, 30, 60), registry=reg),
        prompt_tokens=Histogram("t2s_prompt_tokens", "Prompt length in tokens",
                                buckets=(64, 128, 256, 512, 1024, 1536, 2048), registry=reg),
        completion_tokens=Histogram("t2s_completion_tokens", "Answer length in tokens",
                                    buckets=(8, 16, 32, 64, 128, 200), registry=reg),
        sql=Counter("t2s_sql_total", "Generated SQL by whether it runs",
                    ["executes"], registry=reg),
        feedback=Counter("t2s_feedback_total", "User feedback", ["rating"], registry=reg),
        in_flight=Gauge("t2s_in_flight_requests", "Requests currently being handled",
                        registry=reg),
        info=Gauge("t2s_model_info", "Which model artifact is serving",
                   ["artifact"], registry=reg),
    )
    m.info.labels(artifact=artifact).set(1)
    return m


def create_app(backend: Backend | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    cfg = settings.serving
    backend = backend or make_backend(cfg)
    metrics = build_metrics(cfg.artifact)
    lock = threading.Lock()  
    queue_state = SimpleNamespace(pending=0, guard=threading.Lock())        # one llama.cpp generation at a time
    app = FastAPI(title="text2sql-llmops")
    data_dir = Path(os.environ.get("LLMOPS_DATA_DIR", "data/runtime"))
    io_lock = threading.Lock()

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        response = await call_next(request)
        route = request.scope.get("route")
        path = route.path if route else "unmatched"   # fixed label values: no explosion
        metrics.http.labels(path=path, status=str(response.status_code)).inc()
        return response

    @app.get("/health")
    def health():
        return {"status": "ok", "backend": cfg.backend, "artifact": cfg.artifact}

    @app.get("/metrics", include_in_schema=False)
    def metrics_endpoint():
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/generate", response_model=GenerateResponse)
    def generate(req: GenerateRequest):
        # load shedding: refuse early instead of letting the queue grow without limit
        with queue_state.guard:
            if queue_state.pending >= cfg.max_pending:
                raise HTTPException(status_code=429, detail="server busy, try again shortly",
                                    headers={"Retry-After": "10"})
            queue_state.pending += 1
        try:
            request_id = uuid.uuid4().hex[:12]
            prompt = build_prompt(req.context, req.question)

            with metrics.in_flight.track_inprogress():
                t0 = time.perf_counter()
                try:
                    with lock:
                        t1 = time.perf_counter()
                        result = backend.complete(prompt, cfg.max_new_tokens)
                except PromptTooLong:
                    raise HTTPException(status_code=413,
                                        detail="schema + question too long for the context window")
                t2 = time.perf_counter()
        finally:
            with queue_state.guard:
                queue_state.pending -= 1

        sql = extract_sql(result.text)
        executes = bool(sql) and run_sql(req.context, sql).valid
        latency_ms = int((t2 - t0) * 1000)

        metrics.latency.observe(t2 - t0)
        metrics.queue.observe(t1 - t0)
        metrics.prompt_tokens.observe(result.prompt_tokens)
        metrics.completion_tokens.observe(result.completion_tokens)
        metrics.sql.labels(executes=str(executes).lower()).inc()

        log.info(json.dumps({
            "event": "generate", "request_id": request_id, "artifact": cfg.artifact,
            "executes": executes, "queue_ms": int((t1 - t0) * 1000),
            "gen_ms": int((t2 - t1) * 1000), "latency_ms": latency_ms,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "context_chars": len(req.context), "question_chars": len(req.question),
        }))
        append_jsonl(data_dir / "requests.jsonl", {
            "ts": time.time(), "request_id": request_id, "context": req.context,
            "question": req.question, "sql": sql, "executes": executes,
            "latency_ms": latency_ms, "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
        }, io_lock)
        return GenerateResponse(
            request_id=request_id, sql=sql, executes=executes, latency_ms=latency_ms,
            prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
            artifact=cfg.artifact)

    @app.post("/feedback", status_code=202)
    def feedback(req: FeedbackRequest):
        metrics.feedback.labels(rating=req.rating).inc()
        append_jsonl(data_dir / "feedback.jsonl", {"ts": time.time(), **req.model_dump()}, io_lock)
        return {"status": "recorded"}

    return app