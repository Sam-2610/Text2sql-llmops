"""Turn thumbs-down corrections into new eval cases (same format as the eval set)."""
import argparse
import json
from pathlib import Path

from llmops.evaluation.metrics import run_sql


def load(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default="data/runtime/requests.jsonl")
    ap.add_argument("--feedback", default="data/runtime/feedback.jsonl")
    ap.add_argument("--out", default="data/feedback_cases.json")
    a = ap.parse_args()

    reqs = {r["request_id"]: r for r in load(a.requests)}
    out_path = Path(a.out)
    cases = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else []
    seen = {(c["question"], c["context"]) for c in cases}

    added = skipped = 0
    for f in load(a.feedback):
        r = reqs.get(f["request_id"])
        sql = (f.get("corrected_sql") or "").strip()
        if f["rating"] != "down" or not sql or r is None:
            continue
        key = (r["question"], r["context"])
        if key in seen or not run_sql(r["context"], sql).valid:
            skipped += 1          # duplicate, or the correction doesn't even run
            continue
        cases.append({"question": r["question"], "context": r["context"], "sql": sql,
                      "complexity": "user feedback", "group": "feedback"})
        seen.add(key)
        added += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"added {added}, skipped {skipped}, total {len(cases)} -> {out_path}")


if __name__ == "__main__":
    main()