#!/bin/sh
# Run with Ollama already running in another Terminal.
# A failed pull stops setup immediately; verification never waits indefinitely.
set -eu
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$PROJECT_DIR"
if [ ! -x data/runtime/ollama ]; then
    sh scripts/install_ollama.sh
fi
export OLLAMA_HOST=http://127.0.0.1:11434
data/runtime/ollama list >/dev/null
for model in embeddinggemma gemma3:4b; do
    attempt=1
    until data/runtime/ollama pull "$model"; do
        if [ "$attempt" -ge 3 ]; then
            echo "Download failed for $model. Check the network, then rerun this script to resume." >&2
            exit 1
        fi
        attempt=$((attempt + 1))
        sleep 5
    done
done
exec .venv/bin/python -u scripts/verify_local.py
