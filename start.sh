#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"
ELECTRON_DIR="$ROOT_DIR/electron"

MODE="desktop"
if [[ "${1:-}" == "--dev" ]]; then
  MODE="dev"
elif [[ "${1:-}" == "--web" ]]; then
  MODE="web"
elif [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<EOF
Usage: ./start.sh [--dev | --web]
  (default)  Build the frontend and launch macOS Electron Desktop App
  --dev      Run FastAPI backend + Vite HMR + Electron dev concurrently
  --web      Start FastAPI + Vite and open CollabChat in your browser
EOF
  exit 0
fi

PIDS=()

cleanup() {
  for pid in "${PIDS[@]:-}"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" >/dev/null 2>&1; then
      kill -TERM "$pid" >/dev/null 2>&1 || true
    fi
  done
}
trap cleanup EXIT INT TERM

start_backend() {
  if [[ -x "$BACKEND_DIR/.venv/bin/uvicorn" ]]; then
    (
      cd "$BACKEND_DIR"
      "$BACKEND_DIR/.venv/bin/uvicorn" collabchat_backend.main:app --host 127.0.0.1 --port 8765
    ) &
  else
    (
      cd "$BACKEND_DIR"
      uv run uvicorn collabchat_backend.main:app --host 127.0.0.1 --port 8765
    ) &
  fi
  PIDS+=("$!")
}

wait_for_url() {
  local url="$1"
  local retries="${2:-60}"
  for _ in $(seq 1 "$retries"); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.5
  done
  return 1
}

if [[ "$MODE" == "dev" ]]; then
  echo "Starting CollabChat in DEV mode (FastAPI + Vite + Electron)..."
  start_backend
  (
    cd "$FRONTEND_DIR"
    npm run dev
  ) &
  PIDS+=("$!")

  wait_for_url "http://127.0.0.1:8765/api/health" 60 || true
  wait_for_url "http://127.0.0.1:5173" 60

  cd "$ELECTRON_DIR"
  COLLABCHAT_DEV=1 npm run dev
elif [[ "$MODE" == "web" ]]; then
  echo "Starting CollabChat in WEB mode..."
  start_backend
  (
    cd "$FRONTEND_DIR"
    npm run dev
  ) &
  PIDS+=("$!")

  wait_for_url "http://127.0.0.1:5173" 60
  if command -v open >/dev/null 2>&1; then
    open "http://127.0.0.1:5173"
  fi
  wait
else
  # Always built: it takes seconds, and an old bundle would hide UI changes.
  echo "Building frontend bundle..."
  (
    cd "$FRONTEND_DIR"
    npm run build
  )
  echo "Launching CollabChat Desktop App..."
  cd "$ELECTRON_DIR"
  npm start
fi
