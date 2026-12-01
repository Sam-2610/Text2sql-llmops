import sys

from llmops.registry import fetch_model

name = sys.argv[1] if len(sys.argv) > 1 else "text2sql-q4_k_m"
dest = sys.argv[2] if len(sys.argv) > 2 else "models"
print("ready:", fetch_model(name, dest))