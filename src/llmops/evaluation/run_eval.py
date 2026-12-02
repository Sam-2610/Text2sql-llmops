import json
from typing import Callable

import mlflow

from llmops.evaluation.metrics import EVAL_VERSION, aggregate, score_example
from llmops.logger import get_logger

log = get_logger(__name__)

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "text2sql"
EVAL_PATH = "data/eval/test.json"


def load_eval_set(path: str = EVAL_PATH, n: int | None = None) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    return rows[:n] if n else rows


def latency_metrics(latency: list[dict]) -> dict:
    """Per-query latency records -> summary numbers (percentiles, not just the mean)."""
    secs = sorted(x["seconds"] for x in latency)
    n = len(secs)
    total = sum(secs)
    return {
        "latency_mean_s": total / n,
        "latency_p50_s": secs[n // 2],
        "latency_p95_s": secs[min(n - 1, int(0.95 * n))],
        "completion_tokens_per_s": sum(x["completion_tokens"] for x in latency) / total,
    }


def evaluate(
    generate_fn: Callable[[dict], str],
    n: int | None,
    run_name: str,
    params: dict | None = None,
    tags: dict | None = None,
    experiment: str = EXPERIMENT,
    extra_metrics: dict | None = None,
) -> dict:
    data = load_eval_set(n=n)
    scores = []
    for ex in data:
        s = score_example(ex["context"], ex["sql"], generate_fn(ex))
        s["group"] = ex["group"]
        scores.append(s)
    metrics = {**aggregate(scores), **(extra_metrics or {})}
    log.info("%s -> %s", run_name, metrics)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({**(params or {}), "eval_samples": len(data),
                           "eval_file": EVAL_PATH, "eval_version": EVAL_VERSION})
        mlflow.set_tags(tags or {})
        mlflow.log_metrics(metrics)
    return metrics


def evaluate_from_results(results_path: str, n: int | None, run_name: str,
                          params: dict | None = None, tags: dict | None = None,
                          experiment: str = EXPERIMENT) -> dict:
    """Score saved model replies (JSON with a 'raw' list in test-set order, and
    optionally a 'latency' list with one record per query)."""
    with open(results_path, encoding="utf-8") as f:
        saved = json.load(f)
    raw = saved["raw"]
    data = load_eval_set(n=n)
    assert len(raw) >= len(data), f"{results_path}: {len(raw)} replies for {len(data)} questions"
    latency = saved.get("latency")
    extra = latency_metrics(latency[: len(data)]) if latency else None
    it = iter(raw)
    return evaluate(lambda ex: next(it), n, run_name, params, tags, experiment, extra)