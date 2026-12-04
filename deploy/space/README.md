---
title: Text2SQL (Llama 3.2 3B, GGUF)
emoji: 🗄️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
pinned: false
license: llama3.2
short_description: Question + schema in, one SQLite query out
---

# Text2SQL service

Llama-3.2-3B fine-tuned with QLoRA to write one SQLite query from a schema and a question,
served as a quantized GGUF (Q4_K_M) with llama.cpp on a shared CPU.

Try it at `/docs`: open `POST /generate`, click "Try it out", and send

    {"context": "CREATE TABLE t(a INT); INSERT INTO t VALUES (1),(2);",
     "question": "How many rows?"}

The first request after the Space wakes up is slow, because the model is downloaded at startup.
Expect several seconds per answer on this hardware.

Measured on 150 held-out questions: 66.7% execution accuracy, 98% valid SQL
(model card: https://huggingface.co/Sam-2610/Llama-3.2-3B-Text2SQL-GGUF).
Valid SQL is not always correct SQL, so check the query before running it on real data.

Code: https://github.com/Sam-2610/Text2sql-llmops

Built with Llama. Llama 3.2 is licensed under the Llama 3.2 Community License,
Copyright (c) Meta Platforms, Inc. All Rights Reserved.
