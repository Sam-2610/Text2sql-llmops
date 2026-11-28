import sqlite3
from collections import Counter

from llmops.evaluation.run_eval import load_eval_set

errors, examples = Counter(), {}
for ex in load_eval_set(n=150):
    conn = sqlite3.connect(":memory:")
    stage = "context"
    try:
        conn.executescript(ex["sql_context"])
        stage = "query"
        conn.execute(ex["sql"]).fetchall()
    except Exception as e:
        key = f"[{stage}] {type(e).__name__}: {str(e)[:70]}"
        errors[key] += 1
        examples.setdefault(key, ex["sql"][:140].replace("\n", " "))
    finally:
        conn.close()

for key, count in errors.most_common():
    print(count, key, "\n    e.g.", examples[key])