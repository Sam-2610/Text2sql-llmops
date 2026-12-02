import re
import sqlite3
import time
from dataclasses import dataclass

EVAL_VERSION = "local_v2"


@dataclass
class SqlResult:
    valid: bool
    rows: list | None


def run_sql(context: str, query: str, timeout_s: float = 5.0) -> SqlResult:
    """Run a query against a fresh in-memory DB built from the schema/context."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(context)
        deadline = time.monotonic() + timeout_s
        conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        return SqlResult(True, conn.execute(query).fetchall())
    except Exception:
        return SqlResult(False, None)
    finally:
        conn.close()


def extract_sql(text: str) -> str:
    """Pull the SQL out of a model reply (handles ```sql fences and extra chatter)."""
    m = re.search(r"```(?:sql)?\s*(.*?)(?:```|$)", text, re.S | re.I)
    if m:
        text = m.group(1)
    m = re.search(r"\b(select|with)\b", text, re.I)
    if m:
        text = text[m.start():]
    return text.split(";")[0].strip()


def _norm(rows: list) -> list:
    return [tuple(round(v, 4) if isinstance(v, float) else v for v in row) for row in rows]


def results_match(gold_rows: list, pred_rows: list, ordered: bool) -> bool:
    g, p = _norm(gold_rows), _norm(pred_rows)
    if ordered:
        return g == p
    key = lambda r: tuple(map(repr, r))
    return sorted(g, key=key) == sorted(p, key=key)


def score_example(context: str, gold_sql: str, raw_pred: str) -> dict:
    """raw_pred is the model's raw reply; the SQL is extracted here."""
    gold = run_sql(context, gold_sql)
    if not gold.valid:
        return {"skipped": True, "valid": False, "correct": False}
    pred = run_sql(context, extract_sql(raw_pred))
    correct = (
        pred.valid
        and gold.rows is not None
        and pred.rows is not None
        and results_match(
            gold.rows, pred.rows, ordered="order by" in gold_sql.lower()
        )
    )
    return {"skipped": False, "valid": pred.valid, "correct": bool(correct)}


def _summarize(items: list[dict]) -> dict:
    scored = [s for s in items if not s["skipped"]]
    n = len(scored)
    if n == 0:
        raise ValueError("No scorable examples: every reference query failed to run")
    return {
        "execution_accuracy": sum(s["correct"] for s in scored) / n,
        "valid_sql_rate": sum(s["valid"] for s in scored) / n,
        "n_scored": n,
        "n_skipped": len(items) - n,
    }


def aggregate(scores: list[dict]) -> dict:
    out = _summarize(scores)
    for g in ("easy", "medium", "hard"):
        items = [s for s in scores if s.get("group") == g]
        if items:
            sub = _summarize(items)
            out[f"accuracy_{g}"] = sub["execution_accuracy"]
            out[f"valid_{g}"] = sub["valid_sql_rate"]
    return out