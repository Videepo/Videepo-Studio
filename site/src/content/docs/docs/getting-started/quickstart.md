---
title: Quickstart & Installation
description: Turnkey tier-aware installation for Windows, Linux, and Split-Host GPU Agents alongside ComfyUI.
---

## Prerequisites

- **Python 3.12+**
- **Node.js 22+** & `npm`
- **FFmpeg** (`ffmpeg` and `ffprobe` available on your `PATH`)
- **ComfyUI** running on `http://127.0.0.1:8189` (or set `VIDEEPO_COMFY_URL` in `.env`)

---

## Turnkey Tier-Aware Setup (Windows & Linux)

Videepo's setup script automatically detects your GPU VRAM class (**Tier S / A / B / C**), writes a portable `.env` (never clobbering existing secrets), and generates tier-tuned ComfyUI launch flags, Vision VLM helpers, Custom-Node installers, and a model manifest inside `data/generated/`.

### Windows PowerShell

```powershell
git clone https://github.com/Videepo/Videepo-Studio.git
cd Videepo-Studio

# 1. Auto-detect GPU tier, install venv + frontend, and generate tier scripts
.\scripts\setup-videepo.ps1

# Optional flags:
#   -WithBlender       Download & SHA-256 verify portable Blender 4.3.2 LTS (Track B 3D IK + Holdout)
#   -DownloadModels    Interactive opt-in downloader for your tier's Hugging Face checkpoints
#   -Mode gpu-agent    Headless GPU worker setup for split-host / K3s deployments

# 2. Launch Backend (127.0.0.1:8788) + Frontend (127.0.0.1:5178)
.\start-videepo.ps1
```

### Linux / macOS

```bash
git clone https://github.com/Videepo/Videepo-Studio.git
cd Videepo-Studio

# 1. Auto-detect GPU tier, install venv + frontend, and generate tier scripts
./scripts/setup-videepo.sh --with-blender

# 2. Launch Backend (127.0.0.1:8788) + Frontend (127.0.0.1:5178)
./start-videepo.sh
```

Open **`http://127.0.0.1:5178`** in your browser. Open **Studio Settings → 4. GPU Doctor** (or run `python -m app.doctor` from `backend/`) anytime for a 10-gate readiness check with copy-paste fixes.

---

## Key Environment Variables (`.env`)

All paths default portably under `./data/` and can be customized via `.env` (see `.env.example` in the repo root):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `VIDEEPO_DATA_ROOT` | `./data` | Root directory for SQLite DB, projects, model caches, and encrypted vault |
| `VIDEEPO_COMFY_ROOT` | `./data/comfy` | Root ComfyUI directory (`input/`, `output/`, `models/loras/`) |
| `VIDEEPO_COMFY_URL` | `http://127.0.0.1:8189` | Target ComfyUI HTTP/WebSocket endpoint |
| `VIDEEPO_TOOLS_DIR` | `./data/tools` | Portable tools directory (including optional Blender 4.3.2 LTS) |
| `VIDEEPO_VISION_URL` | `http://127.0.0.1:11434` | Local Vision VLM endpoint (Ollama on Tier A/B or vLLM on Tier S) |
| `VIDEEPO_VISION_MODEL` | `qwen3-vl-32b-nvfp4` | Active Vision Director model (`qwen3-vl:8b` on Tier A/B Ollama) |
| `VIDEEPO_TIER_OVERRIDE` | `auto` | Optional manual override (`tier_s`, `tier_a`, `tier_b`, `tier_c`) |
| `VIDEEPO_OFFLINE` | `false` | Set `1` / `true` to enforce 100% air-gapped local operation |

---

## Vision Director Backend by Tier

- **Tier A / B (10 – 48 GB VRAM):** Install [Ollama](https://ollama.com) and run `ollama pull qwen3-vl:8b`. Videepo automatically passes `keep_alive: 0` between waves so Vision releases 100% of VRAM before ComfyUI renders.
- **Tier S (64 – 96+ GB VRAM):** Launch the persistent local `Qwen3-VL 32B NVFP4` container (`restart: unless-stopped`, `--gpu-memory-utilization 0.32`) with `.\scripts\manage-vllm-vision.ps1 start` — plus 1-click wake/status directly from the Videepo top bar.
