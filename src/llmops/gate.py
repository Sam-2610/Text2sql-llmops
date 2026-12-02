from dataclasses import dataclass

from llmops.evaluation.metrics import aggregate, score_example


@dataclass
class Check:
    name: str
    value: float
    threshold: float

    @property
    def passed(self) -> bool:
        return self.value >= self.threshold


def score_results(test: list[dict], raw: list[str]) -> dict:
    """Score saved model replies against the benchmark (same scorer as everywhere else)."""
    assert len(raw) == len(test), f"{len(raw)} answers for {len(test)} questions"
    scores = []
    for ex, reply in zip(test, raw):
        s = score_example(ex["context"], ex["sql"], reply)
        s["group"] = ex["group"]
        scores.append(s)
    return aggregate(scores)


def gate_checks(metrics: dict, cfg) -> list[Check]:
    return [
        Check("execution accuracy", metrics["execution_accuracy"], cfg.min_execution_accuracy),
        Check("valid SQL rate", metrics["valid_sql_rate"], cfg.min_valid_sql_rate),
    ]