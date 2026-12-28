#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -c 'import faultline, streamlit' || { echo "Install the project with its ui extra first."; exit 1; }
.venv/bin/uvicorn faultline.api.app:app --app-dir backend --host 127.0.0.1 --port 8000 &
api_pid=$!
cleanup() { kill "$api_pid" 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
sleep 1
kill -0 "$api_pid" 2>/dev/null || { wait "$api_pid"; exit 1; }
.venv/bin/streamlit run streamlit_app.py
