import json
import sys
import time
from typing import cast

from llama_cpp import Llama

from llmops.prompts import build_prompt

model_path, out_path = sys.argv[1], sys.argv[2]
n_threads = int(sys.argv[3]) if len(sys.argv) > 3 else 8

test = json.load(open("data/eval/test.json", encoding="utf-8"))
llm = Llama(model_path=model_path, n_ctx=2048, n_threads=n_threads, verbose=False)

raw, latency = [], []
for i, ex in enumerate(test, 1):
    ids = llm.tokenize(build_prompt(ex["context"], ex["question"]).encode("utf-8"),
                       add_bos=False, special=True)
    t0 = time.time()
    out = cast(dict, llm.create_completion(prompt=ids, max_tokens=200, temperature=0.0,
                                          stop=["<|eot_id|>"], stream=False))
    dt = time.time() - t0
    raw.append(out["choices"][0]["text"].strip())
    latency.append({"seconds": round(dt, 2),
                    "prompt_tokens": out["usage"]["prompt_tokens"],
                    "completion_tokens": out["usage"]["completion_tokens"]})
    if i % 10 == 0:
        print(f"{i}/{len(test)}  last query {dt:.1f}s", flush=True)

json.dump({"raw": raw, "latency": latency, "model": model_path},
          open(out_path, "w", encoding="utf-8"))
print("saved", out_path)