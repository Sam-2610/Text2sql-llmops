from fastapi.testclient import TestClient

from llmops.config import load_settings
from llmops.serving.app import create_app
from llmops.serving.backends import Completion, PromptTooLong, StubBackend

CTX = "CREATE TABLE t(a INT); INSERT INTO t VALUES (1),(2),(3);"


def client(backend=None):
    return TestClient(create_app(backend or StubBackend(), load_settings()))


def test_health():
    r = client().get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_generate_returns_executable_sql():
    r = client().post("/generate", json={"context": CTX, "question": "How many rows?"})
    body = r.json()
    assert r.status_code == 200
    assert body["sql"] == "SELECT COUNT(*) FROM t"
    assert body["executes"] is True
    assert body["latency_ms"] >= 0 and len(body["request_id"]) == 12


def test_generated_sql_that_does_not_run_is_flagged():
    class Bad:
        def complete(self, prompt, max_tokens):
            return Completion("SELECT nope FROM missing;", 10, 5)

    body = client(Bad()).post("/generate", json={"context": CTX, "question": "q"}).json()
    assert body["executes"] is False


def test_empty_question_rejected():
    r = client().post("/generate", json={"context": CTX, "question": ""})
    assert r.status_code == 422


def test_oversized_context_rejected():
    r = client().post("/generate", json={"context": "x" * 8001, "question": "q"})
    assert r.status_code == 422


def test_prompt_too_long_returns_413():
    class TooLong:
        def complete(self, prompt, max_tokens):
            raise PromptTooLong("too big")

    r = client(TooLong()).post("/generate", json={"context": CTX, "question": "q"})
    assert r.status_code == 413