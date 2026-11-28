import mlflow

from llmops.evaluation.run_eval import EXPERIMENT, TRACKING_URI

# Reuse the same tracking URI and experiment name as run_eval.py,
# so a change there (sqlite vs ./mlruns) applies here automatically.
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT)

runs = [
    ("baseline-llama3.2-3b", 0.53, 0.87, {"finetuned": False}),
    ("qlora-v1", 0.69, 0.99, {
        "finetuned": True,
        "method": "QLoRA",
        "train_examples": 600,
        "gpu": "T4",
        "train_minutes": 16,
    }),
]

for name, acc, valid, extra in runs:
    with mlflow.start_run(run_name=name):
        mlflow.log_params({
            "base_model": "Llama-3.2-3B-Instruct",
            "eval_samples": 150,
            **extra,
        })
        mlflow.set_tags({
            "source": "colab_backfill",
            "eval_version": "colab_v0",   # different scoring method than local_v1
        })
        mlflow.log_metrics({"execution_accuracy": acc, "valid_sql_rate": valid})

print("Backfilled", len(runs), "runs into experiment:", EXPERIMENT)