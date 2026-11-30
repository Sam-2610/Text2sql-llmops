from pathlib import Path

from llmops.evaluation.run_eval import evaluate_from_results

TRAIN = {
    "base_model": "Llama-3.2-3B-Instruct", "finetuned": True, "method": "QLoRA",
    "lora_r": 16, "lora_alpha": 32, "learning_rate": 2e-4, "epochs": 3,
    "train_examples": 600, "seed": 42,
}

# the shipped candidate: Q4_K_M GGUF, run on CPU in WSL
evaluate_from_results(
    "data/preds/q4_k_m_results.json", None, "gguf-q4_k_m",
    params={**TRAIN, "artifact": "gguf", "quant": "Q4_K_M",
            "merge": "adapter merged into fp16 base",
            "runtime": "llama-cpp-python, WSL2 Ubuntu, CPU", "n_threads": 8,
            "decoding": "greedy", "max_new_tokens": 200,
            "prompt": "llmops.prompts.build_prompt"},
    tags={"source": "wsl_cpu_generation", "artifact_type": "gguf",
          "gguf_sha256": "b19060933001b8703a1761afe230aa4419a1b4f153706fdb55a1c4e1a3ae1d90"},
)

# optional: the merged fp16 model, so the artifact chain is complete in MLflow
merged = Path("data/preds/merged_fp16_results.json")
if merged.exists():
    evaluate_from_results(
        str(merged), None, "merged-fp16",
        params={**TRAIN, "artifact": "merged_fp16", "runtime": "transformers fp16, Colab T4",
                "decoding": "greedy", "max_new_tokens": 200},
        tags={"source": "colab_generation", "artifact_type": "merged_fp16"},
    )