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

def test_metrics_endpoint_counts_requests():
    c = client()
    c.post("/generate", json={"context": CTX, "question": "How many rows?"})
    c.post("/generate", json={"context": CTX, "question": ""})       # rejected: 422
    text = c.get("/metrics").text
    assert 'path="/generate",status="200"' in text
    assert 'path="/generate",status="422"' in text
    assert 't2s_sql_total{executes="true"} 1.0' in text


def test_stub_can_inject_bad_sql():
    body = client(StubBackend(bad_rate=1.0)).post(
        "/generate", json={"context": CTX, "question": "q"}).json()
    assert body["executes"] is False

def test_overload_returns_429():
    settings = load_settings()
    settings.serving.max_pending = 0                      # admit nothing
    c = TestClient(create_app(StubBackend(), settings))
    r = c.post("/generate", json={"context": CTX, "question": "q"})
    assert r.status_code == 429
    assert r.headers["retry-after"] == "10"

def test_feedback_recorded():
    c = client()
    r = c.post("/feedback", json={"request_id": "abc", "rating": "down",
                                  "corrected_sql": "SELECT 1"})
    assert r.status_code == 202
    assert c.post("/feedback", json={"request_id": "abc", "rating": "meh"}).status_code == 422
    assert 't2s_feedback_total{rating="down"} 1.0' in c.get("/metrics").text


def test_generate_writes_request_log(tmp_path):
    c = client()
    c.post("/generate", json={"context": CTX, "question": "How many rows?"})
    lines = (tmp_path / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and '"executes": true' in lines[0]