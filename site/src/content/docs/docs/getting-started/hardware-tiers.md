---
title: Hardware & VRAM Tiers
description: How Videepo Studio adapts launch flags, quantization, VRAM handoffs, and Vision VLM backends across Tier S, A, B, and C hardware.
---

Videepo's `hardware_scheduler` and `gpu_bootstrap` doctor automatically probe your GPU (via ComfyUI `/system_stats` or `nvidia-smi`, including CUDA compute capability) and configure the optimal execution tier.

## Tier Breakdown

### Tier S — Workstation (`64 – 96+ GB VRAM`, e.g., RTX PRO 6000 Blackwell)
- **Residency:** Dual-warm residency (`FLUX+LTX Warm`) keeps keyframe and video backbones hot alongside `Qwen3-VL 32B NVFP4` (`vLLM --gpu-memory-utilization 0.32`).
- **Models:** Native FP8 / NVFP4 across `FLUX.2 [dev]`, `MiniMax H3` (requires `>= 48 GB` VRAM + Blackwell `SM 10.0+`), `LTX-2.3 22B`, `Wan 2.2 Fun VACE 14B`, `Qwen-Image-Edit-2511`, `SAM 3.1`, and `SeedVR2 7B Sharp`.
- **ComfyUI Flags:** `--highvram --listen 127.0.0.1 --port 8189`

### Tier A — Enthusiast (`24 – 48 GB VRAM`, e.g., RTX 3090 / 4090 / 5090)
- **Wave Batching:** Full-precision / FP8 ComfyUI pipelines across `FLUX.2 [dev]`, `LTX-2.3 22B`, `Wan 2.2 Fun VACE 14B`, `SAM 3.1`, and `SeedVR2` with automatic `/free` handoff on engine switches.
- **Vision Director:** Local Ollama `qwen3-vl:8b` with automatic `keep_alive: 0` VRAM release between waves.
- **ComfyUI Flags:** `--listen 127.0.0.1 --port 8189`

### Tier B — Consumer GPU (`10 – 16 GB VRAM`, e.g., RTX A2000 12 GB / RTX 3060 12 GB / RTX 4060 Ti 16 GB)
- **Wave Batching & VRAM Safety:** Single-lane Wave-Batched GGUF execution with Tiled VAE decoding so 22B video models render cleanly without OOM crashes.
- **Required ComfyUI Flags:** `--reserve-vram 2.5 --disable-cuda-malloc --listen 127.0.0.1 --port 8189` (generated automatically in `data/generated/launch-comfyui.{ps1,sh}`).
- **Required Custom Node:** `ComfyUI-GGUF` (`UnetLoaderGGUF`).
- **Recommended Models:** `FLUX.2 Klein 9B` (Q6_K GGUF, 4-step distilled), `LTX-2.3 22B` (Q3_K_M GGUF + standalone Video/Audio VAEs), and `Qwen-Image-Edit-2511` (Q3_K_M GGUF).
- **CPU Offloads & Vision:** `faster-whisper` (`int8` CPU) and `TransNetV2` / `DINOv2` ONNX run on system RAM (`0 MB` VRAM); Ollama `qwen3-vl:8b` unloads immediately between phases.

### Tier C — Zero-GPU / Laptop (`0 GB Local VRAM`)
- **Cloud & Remote Slots:** Routes diffusion slots to optional cloud APIs (Gemini, fal.ai, Replicate, WaveSpeed) or a remote LAN ComfyUI host while NLE editing, proxies, and CPU Flow-VFX run locally.

---

## Verifying Your Tier

Run the built-in 10-gate Doctor anytime from `backend/`:

```bash
python -m app.doctor
```

Or open **Studio Settings → 4. GPU Doctor** inside the web app to inspect live PASS/WARN/FAIL status, preview any tier's blueprint, and copy exact remediation commands.
