# text2sql-llmops

An end-to-end LLMOps pipeline around a fine-tuned Llama 3.2 3B model that turns a question plus a database schema into SQL: evaluate, register, serve, monitor, collect feedback, detect drift.

|                    |                                                                                                                                        |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------- |
| Model              | [Sam-2610/Llama-3.2-3B-Text2SQL-GGUF](https://huggingface.co/Sam-2610/Llama-3.2-3B-Text2SQL-GGUF) (Q4_K_M, pinned revision `d7693dfd`) |
| Execution accuracy | 66.7% on a 150-question eval set                                                                                                       |
| Valid SQL          | 98%                                                                                                                                    |
| Serving            | FastAPI, pluggable backend (`stub` / `llamacpp`), Docker                                                                               |
| Monitoring         | Prometheus + Grafana                                                                                                                   |

## How it fits together

```
eval harness + golden tests ──► MLflow runs ──► registry/models.yaml
                                                     │ (pinned artifact)
                                                     ▼
client ──► FastAPI /generate ──► backend (llama.cpp) ──► SQL, checked by executing it
              │        │
              │        └─► /metrics ──► Prometheus ──► Grafana
              ├─► data/runtime/requests.jsonl ──► scripts/drift_check.py
              └─► /feedback ──► feedback.jsonl ──► scripts/feedback_to_eval.py ──► new eval cases
```

## What is in it

- **Evaluation.** A harness scores execution accuracy and valid-SQL rate; every run is logged to MLflow. Golden tests pin the exact prompt format.
- **Model registry.** `registry/models.yaml` pins the model by Hugging Face revision, so the server and the container always load the same weights.
- **CI.** GitHub Actions runs the tests and builds the Docker image. A separate eval-gate workflow checks a candidate model against the accuracy bar before it can be promoted.
- **Serving.** `POST /generate` returns the SQL, whether it executes against the supplied schema, latency and token counts. Load shedding returns `429` with `Retry-After` once `max_pending` requests are queued. The Docker image downloads the model from the registry at start.
- **Monitoring.** `GET /metrics` exposes request latency (queue vs generation), token histograms, valid/invalid SQL counts, in-flight requests, feedback counts and the serving artifact. `docker-compose.yml` starts the API with Prometheus and Grafana.
- **Feedback loop.** `POST /feedback` takes a thumbs up/down and an optional corrected SQL. `scripts/feedback_to_eval.py` turns corrections that actually execute into new eval cases.
- **Drift check.** `scripts/drift_check.py` compares recent traffic (valid-SQL rate, prompt and question length, p95 latency, thumbs-down rate) with a committed baseline and exits non-zero on drift.

## Quick start

Needs Docker. `llama.cpp` runs in the container, so no local compiler is needed.

```bash
docker compose up -d --build
curl -s localhost:8000/health
curl -s -X POST localhost:8000/generate -H "Content-Type: application/json" \
  -d '{"context":"CREATE TABLE t(a INT); INSERT INTO t VALUES (1),(2);","question":"How many rows?"}'
```

The default backend is set in the serving config (`stub` needs no model download; `llamacpp` downloads the pinned GGUF on first start). Prometheus and Grafana ports are in `docker-compose.yml`.

## Development

```bash
python -m pytest -q                 # 29 tests
python scripts/loadgen.py           # generate traffic
python scripts/drift_check.py --make-baseline   # after a clean run
python scripts/drift_check.py       # exit code 1 on drift
python scripts/feedback_to_eval.py  # corrections -> data/feedback_cases.json
```

Eval run (scores a model on `data/eval/test.json`, logs to MLflow):

```bash
python -m llmops.evaluation.run_eval
```

Promotion gate (fails if accuracy is below the bar): `python scripts/check_gate.py`, also run by `.github/workflows/eval-gate.yml`.

## API

| Route            | Purpose                                                              |
| ---------------- | -------------------------------------------------------------------- |
| `POST /generate` | `{context, question}` returns SQL, `executes`, latency, token counts |
| `POST /feedback` | `{request_id, rating: up/down, corrected_sql?}`                      |
| `GET /health`    | status, backend, artifact                                            |
| `GET /metrics`   | Prometheus metrics                                                   |

## Project layout

```text
configs/config.yaml           settings (serving backend, limits, artifact)
data/eval/test.json           eval set
data/preds/                   saved predictions per variant (baseline, tuned, fp16, q8_0, q4_k_m)
registry/models.yaml          pinned model artifact (HF revision)
registry/drift_baseline.json  committed drift baseline
src/llmops/
  evaluation/                 metrics (execution accuracy, valid SQL) and eval runner
  serving/                    FastAPI app, backends (stub / llamacpp), entrypoint
  gate.py, registry.py        promotion gate and registry loading
  prompts.py, config.py       prompt format and settings
scripts/                      eval, GGUF, load test, drift check, feedback-to-eval helpers
monitoring/                   Prometheus config, alert rules, Grafana dashboards
deploy/space/                 Hugging Face Space bundle
tests/                        unit tests and prompt golden fixture
.github/workflows/            ci.yml, eval-gate.yml, deploy.yml
Dockerfile, docker-compose.yml
```

## Status and limits

- The deploy workflow for a Hugging Face Docker Space is in `.github/workflows/deploy.yml`. The public Space is not live yet because the account's CPU Space quota is 0; the pipeline is otherwise complete.
- Accuracy is measured on 150 questions, so treat 66.7% as an estimate with a wide margin, not a benchmark.
- The drift check compares simple traffic statistics. It detects input and quality shifts, not their cause.
- Request logs contain user schemas and questions. Review `data/runtime/` before sharing it.
