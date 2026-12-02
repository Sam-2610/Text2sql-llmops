import os
import sys

from llmops.registry import fetch_model

if os.environ.get("LLMOPS_BACKEND", "llamacpp") != "stub":
    name = os.environ["LLMOPS_ARTIFACT"]                   # registry name
    os.environ["LLMOPS_GGUF_PATH"] = str(fetch_model(name, "/models"))

port = os.environ.get("PORT", "8000")

# replace this process with uvicorn so stop signals reach the server directly
os.execvp(sys.executable, [sys.executable, "-m", "uvicorn", "llmops.serving.main:app",
                           "--host", "0.0.0.0", "--port", port])