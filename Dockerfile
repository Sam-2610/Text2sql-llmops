FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app/src
WORKDIR /app

# dependencies first: this layer is cached until requirements change
COPY requirements-serve.lock .
RUN pip install --only-binary=llama-cpp-python \
      --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
      -r requirements-serve.lock \
    && python -c "import prometheus_client; print('Prometheus client installed')"
# code last: it changes most often
COPY src ./src
COPY configs ./configs
COPY registry ./registry
COPY scripts/serve.py ./scripts/serve.py

# run as a normal user, not root
RUN useradd -m -u 1000 app && mkdir /models && chown app /models /app
USER app

ENV LLMOPS_BACKEND=llamacpp \
    LLMOPS_ARTIFACT=text2sql-q4_k_m \
    LLMOPS_N_THREADS=2

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["python", "scripts/serve.py"]