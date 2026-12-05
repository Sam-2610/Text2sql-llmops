import pytest


@pytest.fixture(autouse=True)
def _runtime_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LLMOPS_DATA_DIR", str(tmp_path))