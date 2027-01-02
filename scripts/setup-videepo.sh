#!/usr/bin/env bash
# Videepo Studio — Turnkey Tier-Aware Setup & Bootstrapper (Linux / macOS)
#
# Usage:
#   ./scripts/setup-videepo.sh
#   ./scripts/setup-videepo.sh --with-blender
#   ./scripts/setup-videepo.sh --mode gpu-agent --with-blender --systemd-user
#   ./scripts/setup-videepo.sh --tier tier_b --comfy-root ~/ComfyUI --download-models --required-only

set -euo pipefail

MODE="single"
COMFY_ROOT=""
TIER="auto"
COMFY_URL=""
VISION_URL=""
WITH_BLENDER=0
DOWNLOAD_MODELS=0
REQUIRED_ONLY=0
AUTO_YES=0
SKIP_FRONTEND=0
SKIP_PIP=0
SYSTEMD_USER=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="${2:-single}"; shift 2 ;;
    --comfy-root) COMFY_ROOT="${2:-}"; shift 2 ;;
    --tier) TIER="${2:-auto}"; shift 2 ;;
    --comfy-url) COMFY_URL="${2:-}"; shift 2 ;;
    --vision-url) VISION_URL="${2:-}"; shift 2 ;;
    --with-blender|--install-blender) WITH_BLENDER=1; shift ;;
    --download-models) DOWNLOAD_MODELS=1; shift ;;
    --required-only) REQUIRED_ONLY=1; shift ;;
    --yes|-y) AUTO_YES=1; shift ;;
    --skip-frontend) SKIP_FRONTEND=1; shift ;;
    --skip-pip) SKIP_PIP=1; shift ;;
    --systemd-user) SYSTEMD_USER=1; shift ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "$MODE" != "single" && "$MODE" != "gpu-agent" ]]; then
  echo "Invalid --mode '$MODE' (expected: single or gpu-agent)" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_DIR="$REPO_ROOT/backend"
FRONTEND_DIR="$REPO_ROOT/frontend"
VENV_DIR="$BACKEND_DIR/.venv"
VENV_PY="$VENV_DIR/bin/python"

echo "============================================================"
echo "  Videepo Studio — Turnkey Tier-Aware Setup ($MODE mode)"
echo "  Repo Root: $REPO_ROOT"
echo "============================================================"

# 1. Verify Python 3.10+
PY_BIN=""
for cand in python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >/dev/null 2>&1; then
      PY_BIN="$(command -v "$cand")"
      break
    fi
  fi
done
if [[ -z "$PY_BIN" ]]; then
  echo "ERROR: Python 3.10+ is required on PATH (Python 3.12 recommended)." >&2
  exit 1
fi
PY_VER="$("$PY_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "[1/5] Python $PY_VER detected ($PY_BIN)."

# 2. Backend venv & pip install
if [[ ! -x "$VENV_PY" ]]; then
  echo "[2/5] Creating backend virtual environment at $VENV_DIR ..."
  "$PY_BIN" -m venv "$VENV_DIR"
else
  echo "[2/5] Using existing backend virtual environment ($VENV_DIR)."
fi

if [[ "$SKIP_PIP" -eq 0 ]]; then
  echo "      Installing/updating backend Python dependencies..."
  "$VENV_PY" -m pip install --upgrade pip --quiet
  "$VENV_PY" -m pip install -r "$BACKEND_DIR/requirements.txt"
else
  echo "      Skipping pip install (--skip-pip)."
fi

# 3. Frontend dependencies or GPU-Agent token
if [[ "$MODE" == "single" && "$SKIP_FRONTEND" -eq 0 ]]; then
  if command -v npm >/dev/null 2>&1; then
    echo "[3/5] Installing frontend Node dependencies..."
    (
      cd "$FRONTEND_DIR"
      if [[ -f "package-lock.json" ]]; then
        npm ci
      else
        npm install
      fi
    )
  else
    echo "[3/5] WARNING: Node.js / npm not found on PATH — install Node 22+ to run the frontend UI."
  fi
elif [[ "$MODE" == "gpu-agent" ]]; then
  echo "[3/5] GPU-Agent mode: skipping frontend npm install."
  SECRETS_DIR="$REPO_ROOT/data/secrets"
  TOKEN_FILE="$SECRETS_DIR/gpu_agent.token"
  if [[ ! -f "$TOKEN_FILE" ]]; then
    mkdir -p "$SECRETS_DIR"
    "$VENV_PY" -c "import secrets, pathlib; p=pathlib.Path(r'$TOKEN_FILE'); p.write_text(secrets.token_hex(32), encoding='utf-8')"
    chmod 600 "$TOKEN_FILE"
    echo "      Generated local GPU Agent auth token at data/secrets/gpu_agent.token (value kept hidden)."
  else
    echo "      Preserving existing GPU Agent token at data/secrets/gpu_agent.token."
  fi
else
  echo "[3/5] Skipping frontend install (--skip-frontend)."
fi

# 4. Run Tier-Aware Doctor + Setup Generator
echo "[4/5] Running Videepo Tier-Aware GPU Doctor & Setup Generator..."
DOC_ARGS=(-m app.doctor --setup --tier "$TIER")
[[ -n "$COMFY_ROOT" ]] && DOC_ARGS+=(--comfy-root "$COMFY_ROOT")
[[ -n "$COMFY_URL" ]] && DOC_ARGS+=(--comfy-url "$COMFY_URL")
[[ -n "$VISION_URL" ]] && DOC_ARGS+=(--vision-url "$VISION_URL")
[[ "$WITH_BLENDER" -eq 1 ]] && DOC_ARGS+=(--install-blender)
[[ "$DOWNLOAD_MODELS" -eq 1 ]] && DOC_ARGS+=(--download-models)
[[ "$REQUIRED_ONLY" -eq 1 ]] && DOC_ARGS+=(--required-only)
[[ "$AUTO_YES" -eq 1 ]] && DOC_ARGS+=(--yes)

DOC_EXIT=0
(cd "$BACKEND_DIR" && "$VENV_PY" "${DOC_ARGS[@]}") || DOC_EXIT=$?

# Optional Linux systemd --user unit templates (written into data/generated/, non-invasive)
if [[ "$SYSTEMD_USER" -eq 1 ]]; then
  GEN_DIR="$REPO_ROOT/data/generated"
  mkdir -p "$GEN_DIR"
  if [[ "$MODE" == "gpu-agent" ]]; then
    UNIT_FILE="$GEN_DIR/videepo-gpu-agent.service"
    cat > "$UNIT_FILE" <<EOF
[Unit]
Description=Videepo Studio Split-Host GPU Agent
After=network-online.target

[Service]
Type=simple
WorkingDirectory=$REPO_ROOT
EnvironmentFile=-$REPO_ROOT/.env
ExecStart=$REPO_ROOT/start-gpu-agent.sh
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
    echo "      Wrote systemd --user template: $UNIT_FILE"
    echo "      Install with: mkdir -p ~/.config/systemd/user && cp '$UNIT_FILE' ~/.config/systemd/user/ && systemctl --user daemon-reload && systemctl --user enable --now videepo-gpu-agent.service"
  else
    UNIT_FILE="$GEN_DIR/videepo-studio.service"
    cat > "$UNIT_FILE" <<EOF
[Unit]
Description=Videepo Studio Backend API
After=network-online.target

[Service]
Type=simple
WorkingDirectory=$BACKEND_DIR
EnvironmentFile=-$REPO_ROOT/.env
ExecStart=$VENV_PY -m uvicorn app.main:app --host 127.0.0.1 --port 8185
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
    echo "      Wrote systemd --user template: $UNIT_FILE"
    echo "      Install with: mkdir -p ~/.config/systemd/user && cp '$UNIT_FILE' ~/.config/systemd/user/ && systemctl --user daemon-reload && systemctl --user enable --now videepo-studio.service"
  fi
fi

# 5. Summary
echo ""
echo "[5/5] Setup Complete!"
echo "      Generated tier scripts : $REPO_ROOT/data/generated"
echo "      Portable config        : $REPO_ROOT/.env"
if [[ "$MODE" == "gpu-agent" ]]; then
  echo "      Start GPU Agent        : ./start-gpu-agent.sh"
else
  echo "      Start Videepo Studio   : ./start-videepo.sh"
fi
echo "      Re-check readiness     : cd backend && ./.venv/bin/python -m app.doctor"
if [[ "$DOC_EXIT" -ne 0 ]]; then
  echo "      Note: Doctor reported one or more pending items above (follow 'Recommended Next Steps')."
fi
exit 0
