#!/bin/sh
# Download a pinned official runtime; refuse to fill an almost-full disk.
set -eu
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
if [ -x "$PROJECT_DIR/data/runtime/ollama" ]; then
    echo 'Project Ollama runtime is already installed.'
    exit 0
fi
"$PROJECT_DIR/.venv/bin/python" - "$PROJECT_DIR" <<'PY'
import shutil
import sys
free = shutil.disk_usage(sys.argv[1]).free
if free < 6 * 1024**3:
    sys.exit(f"Only {free / 1024**3:.2f} GiB free. Free at least 6 GiB before installing local models.")
PY
mkdir -p "$PROJECT_DIR/data/runtime"
cd "$PROJECT_DIR/data/runtime"
curl -fL -C - --retry 3 --retry-all-errors --connect-timeout 20 \
    https://github.com/ollama/ollama/releases/download/v0.40.22/ollama-darwin.tgz \
    -o ollama-darwin.tgz
printf '%s\n' '52d17a0e4611b998c30aab437361a93503e0a9d0c9dc89e8f7eec21794aaa042  ollama-darwin.tgz' | shasum -a 256 -c -
tar -xzf ollama-darwin.tgz
test -x ollama
echo 'Runtime installed. Start it with: sh scripts/start_ollama.sh'
