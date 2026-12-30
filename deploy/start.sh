#!/bin/sh
set -eu
if [ -z "${COLLEGEDIMAG_PASSWORD:-}" ]; then
    echo 'Set COLLEGEDIMAG_PASSWORD in the hosting service secrets before starting.' >&2
    exit 1
fi
ollama serve &
model_pid=$!
web_pid=''
pull_pid=''
cleanup() {
    kill "$model_pid" 2>/dev/null || true
    if [ -n "$web_pid" ]; then kill "$web_pid" 2>/dev/null || true; fi
    if [ -n "$pull_pid" ]; then kill "$pull_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 0' INT TERM
python - <<'PY'
import time
from urllib.request import urlopen
for attempt in range(60):
    try:
        with urlopen('http://127.0.0.1:11434/api/tags', timeout=1):
            break
    except OSError:
        time.sleep(1)
else:
    raise SystemExit('Ollama did not start.')
PY
(
    for model in embeddinggemma gemma3:4b; do
        completed=0
        for attempt in 1 2 3; do
            if ollama pull "$model"; then completed=1; break; fi
            sleep 5
        done
        if [ "$completed" != 1 ]; then
            echo "Model download failed: $model. Restart the service to resume." >&2
            exit 1
        fi
    done
) &
pull_pid=$!
python -m streamlit run app.py --server.address 0.0.0.0 --server.port "${PORT:-8501}" \
    --server.headless true --browser.gatherUsageStats false &
web_pid=$!
wait "$web_pid"
