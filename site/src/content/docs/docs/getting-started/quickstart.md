---
title: Quickstart & Installation
description: Install and launch Videepo Studio locally on Windows or via Docker alongside ComfyUI.
---

## Prerequisites

- **Python 3.12+**
- **Node.js 22+** & `npm`
- **FFmpeg** (`ffmpeg` and `ffprobe` available on your `PATH`)
- **ComfyUI** running on `http://127.0.0.1:8189` (or set `VIDEEPO_COMFY_URL` to your local/LAN ComfyUI endpoint)

---

## Windows Native Setup (Recommended for Single-Workstation GPUs)

```powershell
git clone https://github.com/Videepo/Videepo-Studio.git
cd videepo

# 1. Create Python virtual environment & install backend dependencies
python -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt

# 2. Install React 19 / Vite frontend packages
cd frontend
npm ci
cd ..

# 3. Launch Backend (127.0.0.1:8788) + Frontend (127.0.0.1:5178)
.\start-videepo.ps1
```

Open **`http://127.0.0.1:5178`** in your browser. If you need custom loopback ports, pass `-BackendPort` and `-FrontendPort`:

```powershell
.\start-videepo.ps1 -BackendPort 8798 -FrontendPort 5188
```

---

## Key Environment Variables

All paths default portably under `./data/` and can be customized via environment variables:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `VIDEEPO_DATA_ROOT` | `./data` | Root directory for SQLite DB, projects, model caches, and encrypted vault |
| `VIDEEPO_COMFY_URL` | `http://127.0.0.1:8189` | Target ComfyUI HTTP/WebSocket endpoint |
| `VIDEEPO_COMFY_INPUT_DIR` | `./data/comfy/input` | Shared ComfyUI `input/` folder for zero-copy frame handoff |
| `VIDEEPO_COMFY_OUTPUT_DIR` | `./data/comfy/output` | Shared ComfyUI `output/` folder |
| `VIDEEPO_COMFY_LORAS_DIR` | `./data/comfy/loras` | ComfyUI `models/loras/` folder for dynamic LoRA discovery |
| `VIDEEPO_VISION_URL` | `http://127.0.0.1:11434` | Local `Qwen3-VL` vLLM OpenAI-compatible endpoint |
| `VIDEEPO_OFFLINE` | `false` | Set `1` / `true` to enforce 100% air-gapped local operation (blocks outbound web/API calls) |

---

## Optional Local `Qwen3-VL 32B` Vision Director Container

If you have a `24–48 GB+` NVIDIA GPU with Docker Desktop / WSL2 GPU support, you can spin up the lazy-waking local Vision Director container:

```powershell
.\scripts\manage-vllm-vision.ps1 start
```

Videepo automatically wakes `videepo-vision-vllm` during analysis or Director Chat turns and parks it back to `0 MB` active VRAM before heavy ComfyUI video diffusion waves.
