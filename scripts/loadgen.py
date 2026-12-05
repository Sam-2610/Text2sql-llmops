import argparse
import json
import random
import threading
import time

import httpx

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--bad", type=float, default=0.0)

    args = parser.parse_args()

    if args.n <= 0:
        parser.error("--n must be greater than 0")

    if args.concurrency <= 0:
        parser.error("--concurrency must be greater than 0")

    if not 0 <= args.bad <= 1:
        parser.error("--bad must be between 0 and 1")

    # Check API availability
    try:
        httpx.get(
            f"{args.url}/health",
            timeout=5
        ).raise_for_status()

    except httpx.HTTPError as e:
        raise SystemExit(
            f"API not reachable at {args.url}: {e}"
        )

    test = json.load(open("data/eval/test.json", encoding="utf-8"))
    counts = {"ok": 0, "client_error": 0, "other": 0}
    lock = threading.Lock()

    def worker(items):
        with httpx.Client(timeout=300) as client:
            for ex in items:
                body = {"context": ex["context"], "question": ex["question"]}
                if random.random() < args.bad:
                    body["question"] = ""
                try:
                    status = client.post(f"{args.url}/generate", json=body).status_code
                except httpx.HTTPError:
                    status = 0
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

if __name__ == "__main__":
    main()