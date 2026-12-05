"""Compare recent serving logs with a baseline. Exit 1 on drift."""
import argparse
import json
import statistics
import sys
from pathlib import Path


def load(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def stats(rows):
    lat = [r["latency_ms"] for r in rows]
    return {
        "n": len(rows),
        "executes_rate": sum(bool(r["executes"]) for r in rows) / len(rows),
        "median_prompt_tokens": statistics.median(r["prompt_tokens"] for r in rows),
        "median_question_chars": statistics.median(len(r["question"]) for r in rows),
        "p95_latency_ms": statistics.quantiles(lat, n=20)[-1] if len(lat) > 1 else lat[0],
    }


def problems(cur, base, down_rate):
    out = []
    if cur["executes_rate"] < base["executes_rate"] - 0.10:
        out.append(f"valid-SQL rate {cur['executes_rate']:.2f} vs baseline {base['executes_rate']:.2f}")
    for k in ("median_prompt_tokens", "median_question_chars"):
        if abs(cur[k] - base[k]) > 0.3 * base[k]:
            out.append(f"{k} {cur[k]:.0f} vs baseline {base[k]:.0f} (input drift)")
    if cur["p95_latency_ms"] > max(1.5 * base["p95_latency_ms"], base["p95_latency_ms"] + 200):
        out.append(f"p95 latency {cur['p95_latency_ms']:.0f} ms vs baseline {base['p95_latency_ms']:.0f} ms")
    if down_rate is not None and down_rate > 0.30:
        out.append(f"thumbs-down rate {down_rate:.2f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default="data/runtime/requests.jsonl")
    ap.add_argument("--feedback", default="data/runtime/feedback.jsonl")
    ap.add_argument("--baseline", default="registry/drift_baseline.json")
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--make-baseline", action="store_true")
    a = ap.parse_args()

    rows = load(a.requests)[-a.window:]
    if len(rows) < a.min_n:
        print(f"only {len(rows)} requests (need {a.min_n}), skipping")
        return 0
    cur = stats(rows)
    if a.make_baseline:
        Path(a.baseline).write_text(json.dumps(cur, indent=2), encoding="utf-8")
        print("baseline written:", cur)
        return 0

    base = json.loads(Path(a.baseline).read_text(encoding="utf-8"))
    fb = load(a.feedback)
    down = sum(f["rating"] == "down" for f in fb) / len(fb) if len(fb) >= 10 else None
    found = problems(cur, base, down)
    print(json.dumps(cur))
    for p in found:
        print("DRIFT:", p)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())