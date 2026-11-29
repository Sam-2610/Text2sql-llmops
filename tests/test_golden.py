import json
from pathlib import Path

import pytest

from llmops.evaluation.metrics import aggregate, score_example
from llmops.evaluation.run_eval import load_eval_set

DATA = Path("data")


def _score(results_file: str) -> dict:
    raw = json.loads((DATA / "preds" / results_file).read_text(encoding="utf-8"))["raw"]
    rows = load_eval_set(str(DATA / "eval" / "test.json"))
    assert len(raw) == len(rows)
    scores = []
    for ex, r in zip(rows, raw):
        s = score_example(ex["context"], ex["sql"], r)
        s["group"] = ex["group"]
        scores.append(s)
    return aggregate(scores)


@pytest.mark.parametrize("file,acc,valid", [
    ("baseline_results.json", 0.53, 0.87),
    ("tuned_results.json", 0.69, 0.99),
])
def test_reproduces_original_numbers(file, acc, valid):
    m = _score(file)
    assert m["n_skipped"] == 0, f"unexpected skipped references: {m}"
    # the originals were reported as whole percents, so allow +/- 0.6 points
    assert abs(m["execution_accuracy"] - acc) <= 0.006, m
    assert abs(m["valid_sql_rate"] - valid) <= 0.006, m