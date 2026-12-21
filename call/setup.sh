#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
gpu=false
if [[ "${1:-}" == "--gpu" ]]; then
  gpu=true
elif [[ $# -gt 0 ]]; then
  echo "Usage: bash call/setup.sh [--gpu]" >&2
  exit 2
fi
if [[ ! -x .venv/bin/python ]]; then
  "${PYTHON:-python3}" -m venv .venv
fi
py=.venv/bin/python
"$py" -m pip install --disable-pip-version-check -r call/requirements.txt
"$py" call/tools/models.py
if [[ "$gpu" == true ]]; then
  if ! command -v nvidia-smi >/dev/null; then
    echo "CPU setup is complete. GPU mode requires an NVIDIA driver and CUDA 12 libraries." >&2
    exit 1
  fi
  "$py" -m pip install --disable-pip-version-check --no-deps --target .work/call/accel onnxruntime-gpu==1.23.2 nvidia-cudnn-cu12==9.10.2.21
fi
if ! command -v codex >/dev/null && ! command -v claude >/dev/null; then
  echo "Install the Codex CLI or Claude Code to enable AI setup and calls."
fi
if ! "$py" -c 'from call.brave import executable; raise SystemExit(not executable())'; then
  echo "Install Brave or set BRAVE_PATH to its executable to enable page reading and screen sharing."
fi
if [[ ! -f "${CALL_STUDIO_DIR:-.work/studio}/workspace.sqlite3" ]]; then
  echo "Run npm run admin:setup to set the local administrator email and password."
fi
echo "Start with npm start and open http://127.0.0.1:1122/admin"
