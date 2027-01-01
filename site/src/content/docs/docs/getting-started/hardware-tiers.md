---
title: Hardware & VRAM Tiers
description: How Videepo Studio adapts batching, VRAM handoffs, and model selection across 16 GB, 24 GB, and 32–48 GB+ GPUs.
---

Videepo's `hardware_scheduler` automatically probes your local GPU (via ComfyUI `/system_stats` or `nvidia-smi`) and classifies your workstation into an optimal wave-batching tier.

## Tier Breakdown

### Tier 1 — 16 GB VRAM (Enthusiast Single GPU)
- **Wave Batching:** Strict sequential wave execution—Videepo renders all queued stylized keyframes first, calls ComfyUI `/free` to flush diffusion weights, and only then loads the video diffusion backbone.
- **Recommended Models:** Quantized `FLUX.2` or `Qwen-Image-Edit` for keyframes; quantized `LTX-2.3` or `Wan 2.2` for video clips.
- **CPU Offloads:** `faster-whisper` (`int8` CPU) and `TransNetV2` / `DINOv2` ONNX run on system RAM (`0 MB` GPU VRAM).
- **Vision Director:** Optional Frontier API spillover (Gemini / OpenAI) keeps 100% of local VRAM dedicated to ComfyUI.

### Tier 2 — 24 GB VRAM (Prosumer Studio — e.g., RTX 3090 / 4090)
- **Wave Batching:** Full-precision / FP8 ComfyUI pipelines across `FLUX.2 [dev]`, `LTX-2.3 22B`, `Wan 2.2 Fun VACE 14B`, `MiniMax H3`, `SAM 3.1`, and `SeedVR2 7B Sharp` with automatic `/free` handoff on engine switches.
- **Long Shots:** Supports `MiniMax H3` 124-frame presets and invisible 22-frame cosine auto-tiling for arbitrary shot lengths.

### Tier 3 — 32 GB to 48 GB+ VRAM (Workstation / RTX 5090 / RTX PRO 6000)
- **Dual-Warm Residency (`FLUX+LTX Warm`):** Keeps keyframe and video backbones resident simultaneously for zero-flush single-shot iteration.
- **Local Vision & LoRA Distillation:** Runs local `Qwen3-VL 32B NVFP4` (`videepo-vision-vllm`) and local `ostris/ai-toolkit` or `kohya-ss/musubi-tuner` character/series style LoRA training directly on the workstation.
