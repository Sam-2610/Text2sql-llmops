import json
from pathlib import Path

from llmops.prompts import build_prompt


def test_prompt_matches_hf_template():
    cases = json.loads(Path("tests/fixtures/prompt_golden.json").read_text(encoding="utf-8"))
    assert len(cases) == 3
    for c in cases:
        assert build_prompt(c["context"], c["question"]) == c["expected"]


def test_prompt_structure():
    p = build_prompt("CREATE TABLE t(a INT);", "How many rows?")
    assert p.startswith("<|begin_of_text|>")
    assert p.count("<|begin_of_text|>") == 1   # guards against the double-BOS bug we hit
    assert p.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")