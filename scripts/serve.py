import os
import sys

from llmops.registry import fetch_model

name = os.environ["LLMOPS_ARTIFACT"]                  # registry name, e.g. text2sql-q4_k_m
os.environ["LLMOPS_GGUF_PATH"] = str(fetch_model(name, "/models"))
port = os.environ.get("PORT", "8000")

# replace this process with uvicorn so stop signals reach the server directly
os.execvp(sys.executable, [sys.executable, "-m", "uvicorn", "llmops.serving.main:app",
                           "--host", "0.0.0.0", "--port", port])