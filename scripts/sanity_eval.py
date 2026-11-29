from llmops.evaluation.run_eval import evaluate

N = None
SANITY_EXPERIMENT = "text2sql-sanity"   # keeps test runs out of the real experiment

oracle = lambda ex: ex["sql"]       # returns the gold answer -> should score ~100%
broken = lambda ex: "SELECT 1"      # nonsense -> should score ~0%

oracle_metrics = evaluate(oracle, N, "sanity-oracle",
                          tags={"type": "sanity"}, experiment=SANITY_EXPERIMENT)
broken_metrics = evaluate(broken, N, "sanity-broken",
                          tags={"type": "sanity"}, experiment=SANITY_EXPERIMENT)

print("oracle:", oracle_metrics)
print("broken:", broken_metrics)

assert oracle_metrics["execution_accuracy"] == 1.0, "oracle should score 100%"
assert broken_metrics["execution_accuracy"] < 0.1, "broken model should score near 0%"
print("Sanity checks passed")