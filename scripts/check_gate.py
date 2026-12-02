import json
import os
import sys

from llmops.config import load_settings
from llmops.gate import gate_checks, score_results

results_path = sys.argv[1]
test = json.load(open("data/eval/test.json", encoding="utf-8"))
saved = json.load(open(results_path, encoding="utf-8"))

metrics = score_results(test, saved["raw"])
checks = gate_checks(metrics, load_settings().eval)

lines = ["| check | value | threshold | result |", "|---|---|---|---|"]
for c in checks:
    lines.append(f"| {c.name} | {c.value:.3f} | {c.threshold:.2f} | "
                 f"{'pass' if c.passed else 'FAIL'} |")
lines.append(f"\nquestions scored: {metrics['n_scored']} (skipped {metrics['n_skipped']})")

secs = sorted(x["seconds"] for x in saved.get("latency", []))
if secs:
    p50 = secs[len(secs) // 2]
    p95 = secs[min(len(secs) - 1, int(0.95 * len(secs)))]
    lines.append(f"latency on this machine: p50 {p50:.1f}s, p95 {p95:.1f}s (reported, not gated)")

summary = "\n".join(lines)
print(summary)
if os.getenv("GITHUB_STEP_SUMMARY"):
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
        f.write(summary + "\n")

sys.exit(0 if all(c.passed for c in checks) else 1)