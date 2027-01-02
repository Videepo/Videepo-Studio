#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIND_HOST="${1:-127.0.0.1}"
PORT="${2:-8190}"

if [[ -f "$ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ROOT/.env"
  set +a
fi

PY_BIN="$ROOT/backend/.venv/bin/python"
if [[ ! -x "$PY_BIN" ]]; then
  echo "Backend venv not found at $PY_BIN. Run: ./scripts/setup-videepo.sh --mode gpu-agent" >&2
  exit 1
fi

TOKEN_FILE="$ROOT/data/secrets/gpu_agent.token"
if [[ -z "${VIDEEPO_GPU_AGENT_TOKEN:-}" && -f "$TOKEN_FILE" ]]; then
  export VIDEEPO_GPU_AGENT_TOKEN="$(tr -d '\r\n' < "$TOKEN_FILE")"
fi

if [[ -z "${VIDEEPO_GPU_AGENT_TOKEN:-}" ]]; then
  echo "VIDEEPO_GPU_AGENT_TOKEN is not set and $TOKEN_FILE was not found." >&2
  exit 1
fi

cd "$ROOT/backend"
echo "Starting Videepo GPU Agent on ${BIND_HOST}:${PORT}..."
exec "$PY_BIN" -m uvicorn gpu_agent:app --host "$BIND_HOST" --port "$PORT"
