import json
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException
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


def create_app(backend: Backend | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    cfg = settings.serving
    backend = backend or make_backend(cfg)
    lock = threading.Lock()          # one llama.cpp generation at a time
    app = FastAPI(title="text2sql-llmops")

    @app.get("/health")
    def health():
        return {"status": "ok", "backend": cfg.backend, "artifact": cfg.artifact}

    @app.post("/generate", response_model=GenerateResponse)
    def generate(req: GenerateRequest):
        request_id = uuid.uuid4().hex[:12]
        prompt = build_prompt(req.context, req.question)

        t0 = time.perf_counter()
        try:
            with lock:
                t1 = time.perf_counter()
                result = backend.complete(prompt, cfg.max_new_tokens)
        except PromptTooLong:
            raise HTTPException(status_code=413,
                                detail="schema + question too long for the context window")
        t2 = time.perf_counter()

        sql = extract_sql(result.text)
        executes = bool(sql) and run_sql(req.context, sql).valid
        latency_ms = int((t2 - t0) * 1000)

        # sizes and timings only: schemas and questions may contain sensitive data
        log.info(json.dumps({
            "event": "generate", "request_id": request_id, "artifact": cfg.artifact,
            "executes": executes, "queue_ms": int((t1 - t0) * 1000),
            "gen_ms": int((t2 - t1) * 1000), "latency_ms": latency_ms,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "context_chars": len(req.context), "question_chars": len(req.question),
        }))
        return GenerateResponse(
            request_id=request_id, sql=sql, executes=executes, latency_ms=latency_ms,
            prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
            artifact=cfg.artifact)

    return app