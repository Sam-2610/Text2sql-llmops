import hashlib
from pathlib import Path

import yaml

REGISTRY_PATH = "registry/models.yaml"


def load_registry(path: str = REGISTRY_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_entry(name: str, path: str = REGISTRY_PATH) -> dict:
    for m in load_registry(path)["models"]:
        if m["name"] == name:
            return m
    raise KeyError(f"model {name!r} is not in the registry")


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_model(name: str, dest_dir: str) -> Path:
    """Download the pinned file from the Hub and verify its SHA-256."""
    from huggingface_hub import hf_hub_download   # imported lazily

    entry = get_entry(name)
    existing = Path(dest_dir) / entry["file"]
    if existing.exists() and sha256_of(existing) == entry["sha256"]:
        return existing                            # already here and verified

    path = Path(hf_hub_download(repo_id=entry["hf_repo"], filename=entry["file"],
                                revision=entry["hf_revision"], local_dir=dest_dir))
    if sha256_of(path) != entry["sha256"]:
        path.unlink()
        raise RuntimeError(f"hash mismatch for {name}: refusing to use the download")
    return path