# Resolve Python dependencies in a separate stage to keep build tooling out of runtime.
FROM python:3.12-slim-bookworm AS python-deps
WORKDIR /build
# google-colab-cli pins jupyter-kernel-client from its official Git repository.
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN python -m pip wheel --wheel-dir=/wheels --no-cache-dir -r requirements.txt

FROM python:3.12-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/localcolab \
    LOCALCOLAB_DATA_DIR=/data \
    LOCALCOLAB_CACHE_DIR=/cache \
    COLAB_CONFIG_PATH=/home/localcolab/.config/colab-cli/sessions.json \
    PYTHON_KEYRING_BACKEND=app.colab.keyring_backend.PersistentFileKeyring \
    RES_OPTIONS="single-request-reopen timeout:2 attempts:3"

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates openssh-client tini \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system localcolab \
    && useradd --system --gid localcolab --home-dir /home/localcolab --create-home localcolab \
    && install -d -o localcolab -g localcolab -m 0700 /data /data/jobs /data/ssh /cache /home/localcolab/.config /home/localcolab/.config/colab-cli /home/localcolab/.config/localcolab

COPY --from=python-deps /wheels /wheels
RUN python -m pip install --no-index --no-deps /wheels/*.whl \
    && rm -rf /wheels
WORKDIR /app
COPY backend/ ./backend/
COPY frontend/ ./frontend/
ENV PYTHONPATH=/app/backend
RUN chown -R localcolab:localcolab /app
EXPOSE 8765
HEALTHCHECK --interval=20s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/healthz', timeout=3).read()" || exit 1
ENTRYPOINT ["/usr/bin/tini", "--", "python", "-m", "app.entrypoint"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8765", "--proxy-headers"]
