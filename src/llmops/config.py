import os
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")   # unknown or misspelled keys fail loudly

    hf_repo: str
    base_model: str
    max_new_tokens: int = 256
    temperature: float = 0.0


class ServingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = "0.0.0.0"
    port: int = 8000
    backend: str = "stub"             # "stub" or "llamacpp"
    gguf_path: str = ""
    artifact: str = "stub"            # name reported in responses and logs
    n_ctx: int = 2048
    n_threads: int = 4
    max_new_tokens: int = 200
    max_pending: int = 4          # requests admitted at once: 1 running + the rest waiting


class EvalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    num_samples: int = 150
    min_execution_accuracy: float = 0.65
    min_valid_sql_rate: float = 0.97


class Settings(BaseSettings):
    # secrets come from environment / .env, never from YAML
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    hf_token: str = ""

    model: ModelConfig
    serving: ServingConfig
    eval: EvalConfig


def _apply_env_overrides(raw: dict) -> dict:
    """LLMOPS_BACKEND, LLMOPS_GGUF_PATH, ... override the YAML per environment."""
    serving = raw.setdefault("serving", {})
    for key, cast in (("backend", str), ("gguf_path", str), ("artifact", str),
                      ("n_ctx", int), ("n_threads", int)):
        value = os.getenv(f"LLMOPS_{key.upper()}")
        if value:
            serving[key] = cast(value)
    return raw


def load_settings(path: str = "configs/config.yaml") -> Settings:
    with open(Path(path), encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Settings(**_apply_env_overrides(raw))