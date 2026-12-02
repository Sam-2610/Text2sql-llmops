import argparse
import json
import random
import threading
import time

import httpx

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8000")
parser.add_argument("--n", type=int, default=60)
parser.add_argument("--concurrency", type=int, default=3)
parser.add_argument("--bad", type=float, default=0.05,
                    help="fraction of deliberately invalid requests (they should return 422)")
args = parser.parse_args()

test = json.load(open("data/eval/test.json", encoding="utf-8"))
counts = {"ok": 0, "client_error": 0, "other": 0}
lock = threading.Lock()


def worker(items):
    with httpx.Client(timeout=300) as client:
        for ex in items:
            body = {"context": ex["context"], "question": ex["question"]}
            if random.random() < args.bad:
                body["question"] = ""
            status = client.post(f"{args.url}/generate", json=body).status_code
            key = "ok" if status == 200 else "client_error" if 400 <= status < 500 else "other"
            with lock:
                counts[key] += 1


random.seed(0)
sample = [random.choice(test) for _ in range(args.n)]
chunks = [sample[i::args.concurrency] for i in range(args.concurrency)]
threads = [threading.Thread(target=worker, args=(c,)) for c in chunks]

t0 = time.time()
for t in threads:
    t.start()
for t in threads:
    t.join()
print(counts, f"in {time.time() - t0:.0f}s")