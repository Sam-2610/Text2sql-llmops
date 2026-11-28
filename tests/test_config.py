from llmops.config import load_settings


def test_config_loads():
    s = load_settings()
    assert s.model.hf_repo == "Sam-2610/Llama-3.2-3B-Text2SQL-QLoRA"
    assert 0 < s.eval.min_execution_accuracy <= 1