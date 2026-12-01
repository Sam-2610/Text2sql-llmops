import re

import yaml

from llmops.config import load_settings


def test_registry_entries_are_pinned_and_pass_the_gate():
    reg = yaml.safe_load(open("registry/models.yaml", encoding="utf-8"))
    gate = load_settings().eval.min_execution_accuracy
    assert reg["models"], "registry is empty"
    for m in reg["models"]:
        assert re.fullmatch(r"[0-9a-f]{64}", m["sha256"]), "sha256 must be 64 hex chars"
        assert re.fullmatch(r"[0-9a-f]{40}", m["hf_revision"]), "paste the HF revision hash"
        assert m["eval"]["execution_accuracy"] >= gate, f"{m['name']} is below the gate"