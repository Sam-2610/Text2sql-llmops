import json

import pytest
from pydantic import ValidationError

from llmops.config import EvalConfig, load_settings
from llmops.gate import gate_checks, score_results

CFG = EvalConfig(min_execution_accuracy=0.65, min_valid_sql_rate=0.97)


def passed(metrics: dict) -> bool:
    return all(c.passed for c in gate_checks(metrics, CFG))


def test_gate_passes_on_good_metrics():
    assert passed({"execution_accuracy": 0.667, "valid_sql_rate": 0.98})


def test_gate_fails_when_accuracy_drops():
    assert not passed({"execution_accuracy": 0.60, "valid_sql_rate": 0.98})


def test_gate_fails_when_valid_rate_drops():
    assert not passed({"execution_accuracy": 0.70, "valid_sql_rate": 0.90})


def test_committed_q4_results_pass_the_configured_gate():
    test = json.load(open("data/eval/test.json", encoding="utf-8"))
    raw = json.load(open("data/preds/q4_k_m_results.json", encoding="utf-8"))["raw"]
    checks = gate_checks(score_results(test, raw), load_settings().eval)
    assert all(c.passed for c in checks), [(c.name, c.value, c.threshold) for c in checks]


def test_config_rejects_unknown_keys():
    with pytest.raises(ValidationError):
        EvalConfig(min_valid_sql_rat=0.97)    # a typo must fail loudly