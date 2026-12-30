FROM ollama/ollama:latest AS ollama
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    COLLEGEDIMAG_DATA_DIR=/var/lib/collegedimag/workspace \
    OLLAMA_MODELS=/var/lib/collegedimag/models \
    OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 \
    OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 texlive-latex-recommended texlive-fonts-recommended \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ollama /bin/ollama /usr/bin/ollama
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama
WORKDIR /app
COPY pyproject.toml README.md ./
COPY collegedimag ./collegedimag
RUN pip install .
COPY app.py ./
COPY .streamlit/config.toml .streamlit/config.toml
COPY deploy/start.sh deploy/start.sh
RUN useradd --create-home --uid 10001 student && mkdir -p /var/lib/collegedimag \
    && chown -R student:student /app /var/lib/collegedimag
USER student
EXPOSE 8501
CMD ["sh", "deploy/start.sh"]
