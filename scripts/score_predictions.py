from llmops.evaluation.run_eval import evaluate_from_results

# facts taken from utils.generate and the training notebook
COMMON = {"base_model": "Llama-3.2-3B-Instruct", "decoding": "greedy",
          "max_new_tokens": 200, "gen_batch_size": 8}
TAGS = {"source": "colab_generation", "eval_version": "local_v2"}
TRAIN_PARAMS = {
    "method": "QLoRA", "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "learning_rate": 2e-4, "epochs": 3, "batch_size": 4, "grad_accum": 4,
    "max_length": 1024, "seed": 42, "train_examples": 600,
}

evaluate_from_results("data/preds/baseline_results.json", None, "baseline-v2",
                      params={**COMMON, "finetuned": False}, tags=TAGS)
evaluate_from_results("data/preds/tuned_results.json", None, "qlora-v1-v2",
                      params={**COMMON, "finetuned": True, **TRAIN_PARAMS}, tags=TAGS)