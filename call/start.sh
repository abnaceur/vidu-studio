#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
  echo "Run npm run setup:call to install the local voice and recognition models." >&2
  exit 1
fi
# CUDA dependencies live apart from the CPU environment. Never pass these to Codex.
gpu="$PWD/.work/call/accel"
if [[ "${CALL_GPU:-auto}" != "off" && -d "$gpu/onnxruntime" ]] && command -v nvidia-smi >/dev/null; then
  export LD_LIBRARY_PATH="$gpu/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PYTHONPATH="$gpu${PYTHONPATH:+:$PYTHONPATH}"
fi
# Spawned speech workers need only their model modules. Starting the package
# keeps the web server, provider and browser imports in the parent process.
exec .venv/bin/python -u -m call "$@"
