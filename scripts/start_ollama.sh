#!/bin/sh
# Run from any directory; keep the server in this Terminal until Ctrl-C.
set -eu
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_MODELS="$PROJECT_DIR/data/models"
export OLLAMA_NO_CLOUD=1
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_NUM_PARALLEL=1
if [ "${COLLEGEDIMAG_CPU_ONLY:-0}" = 1 ]; then
    export LLAMA_ARG_DEVICE=none
    export LLAMA_ARG_N_GPU_LAYERS=0
    export MTMD_BACKEND_DEVICE=none
fi
mkdir -p "$OLLAMA_MODELS"
if [ ! -x "$PROJECT_DIR/data/runtime/ollama" ]; then
    echo 'Install the project Ollama runtime first; see README.md.' >&2
    exit 1
fi
exec "$PROJECT_DIR/data/runtime/ollama" serve
