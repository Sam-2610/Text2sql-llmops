import json
import sys
import time

import httpx

URL = "http://127.0.0.1:8000"
n = int(sys.argv[1]) if len(sys.argv) > 1 else 5

test = json.load(open("data/eval/test.json", encoding="utf-8"))
print(httpx.get(f"{URL}/health").json())

for ex in test[::30][:n]:          # spread across the benchmark
    t0 = time.time()
    r = httpx.post(f"{URL}/generate", timeout=120,
                   json={"context": ex["context"], "question": ex["question"]})
    wall = time.time() - t0
    body = r.json()
    print(f"\nQ     : {ex['question']}")
    print(f"gold  : {ex['sql']}")
    print(f"model : {body.get('sql')}")
    print(f"executes={body.get('executes')}  server={body.get('latency_ms')} ms  "
          f"wall={wall:.1f}s  artifact={body.get('artifact')}")