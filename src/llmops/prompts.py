SYSTEM = (
    "You are an expert in SQLite. Given a database schema, write one SQLite query "
    "that answers the question. Output only the SQL query."
)

# fixed on purpose: a prompt must not change with the clock
PROMPT_DATE = "30 Nov 2026"


def build_prompt(context: str, question: str) -> str:
    """Llama-3.2 chat format written out by hand, so serving needs no tokenizer download."""
    user = f"Schema:\n{context}\n\nQuestion: {question}".strip()
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\n"
        f"Cutting Knowledge Date: December 2023\nToday Date: {PROMPT_DATE}\n\n{SYSTEM}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )