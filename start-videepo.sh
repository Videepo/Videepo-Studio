#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -f "$ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ROOT/.env"
  set +a
fi

DATA_ROOT="${VIDEEPO_DATA_ROOT:-$ROOT/data}"
CACHE_ROOT="${VIDEEPO_CACHE_ROOT:-$DATA_ROOT/cache}"
TMP_DIR="$DATA_ROOT/tmp"
mkdir -p "$CACHE_ROOT/huggingface" "$CACHE_ROOT/torch" "$CACHE_ROOT/pip" "$CACHE_ROOT/npm" "$TMP_DIR"

export HF_HOME="${HF_HOME:-$CACHE_ROOT/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$CACHE_ROOT/torch}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$CACHE_ROOT/pip}"
export NPM_CONFIG_CACHE="${NPM_CONFIG_CACHE:-$CACHE_ROOT/npm}"
export TMPDIR="${TMPDIR:-$TMP_DIR}"

PY_BIN="$ROOT/backend/.venv/bin/python"
if [[ ! -x "$PY_BIN" ]]; then
  echo "Backend venv not found at $PY_BIN. Run: ./scripts/setup-videepo.sh" >&2
  exit 1
fi

HOST_BIND="${VIDEEPO_HOST:-127.0.0.1}"
PORT_BIND="${VIDEEPO_PORT:-8788}"
COMFY_URL="${VIDEEPO_COMFY_URL:-http://127.0.0.1:8189}"
VISION_URL="${VIDEEPO_VISION_URL:-http://127.0.0.1:11434}"

echo "Checking Vision VLM endpoint ($VISION_URL)..."
if curl -fsS --max-time 2 "${VISION_URL%/}/v1/models" >/dev/null 2>&1; then
  echo "  Vision VLM online."
else
  echo "  Vision VLM offline (optional; run 'cd backend && .venv/bin/python -m app.doctor' for tier setup)."
fi

cleanup() {
  [[ -n "${BE_PID:-}" ]] && kill "$BE_PID" 2>/dev/null || true
  [[ -n "${FE_PID:-}" ]] && kill "$FE_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting Videepo Backend on http://${HOST_BIND}:${PORT_BIND}..."
(cd "$ROOT/backend" && exec "$PY_BIN" -m uvicorn app.main:app --host "$HOST_BIND" --port "$PORT_BIND") &
BE_PID=$!

echo "Starting Videepo Frontend on http://127.0.0.1:5178..."
(cd "$ROOT/frontend" && exec npm run dev) &
FE_PID=$!

echo ""
echo "Videepo Studio is launching!"
echo "  UI:      http://127.0.0.1:5178"
echo "  API:     http://${HOST_BIND}:${PORT_BIND}/docs"
echo "  ComfyUI: $COMFY_URL"
echo "Press Ctrl+C to stop both services."

wait "$BE_PID" "$FE_PID"
