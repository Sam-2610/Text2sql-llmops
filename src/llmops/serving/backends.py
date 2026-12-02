import re
from dataclasses import dataclass
from typing import Protocol

from llmops.config import ServingConfig


class PromptTooLong(Exception):
    pass


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int


class Backend(Protocol):
    def complete(self, prompt: str, max_tokens: int) -> Completion: ...


class StubBackend:
    """Fake model for tests and for machines that can't run llama.cpp.
    Returns a valid query against the first table in the schema."""

    def complete(self, prompt: str, max_tokens: int) -> Completion:
        m = re.search(r"CREATE TABLE\s+(\w+)", prompt, re.I)
        sql = f"SELECT COUNT(*) FROM {m.group(1)};" if m else "SELECT 1;"
        return Completion(sql, len(prompt) // 4, len(sql) // 4)


class LlamaCppBackend:
    def __init__(self, gguf_path: str, n_ctx: int, n_threads: int):
        from llama_cpp import Llama   # imported here: only Linux environments need it
        self._llm = Llama(model_path=gguf_path, n_ctx=n_ctx,
                          n_threads=n_threads, verbose=False)

    def complete(self, prompt: str, max_tokens: int) -> Completion:
        ids = self._llm.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)
        if len(ids) + max_tokens > self._llm.n_ctx():
            raise PromptTooLong(f"{len(ids)} prompt tokens")
        out = self._llm.create_completion(prompt=ids, max_tokens=max_tokens,
                                          temperature=0.0, stop=["<|eot_id|>"],
                                          stream=False)
        if not isinstance(out, dict):
            raise TypeError("Expected a non-streaming completion response")
        text = out["choices"][0]["text"].strip()
        usage = out.get("usage")
        prompt_tokens = usage["prompt_tokens"] if usage else len(ids)
        completion_tokens = (
            usage["completion_tokens"]
            if usage
            else len(self._llm.tokenize(text.encode("utf-8"), add_bos=False, special=True))
        )
        return Completion(text, prompt_tokens, completion_tokens)


def make_backend(cfg: ServingConfig) -> Backend:
    if cfg.backend == "llamacpp":
        return LlamaCppBackend(cfg.gguf_path, cfg.n_ctx, cfg.n_threads)
    if cfg.backend == "stub":
        return StubBackend()
    raise ValueError(f"unknown backend: {cfg.backend!r}")