# Third-Party Model Weights & Runtime Engines

Videepo Studio is a **directorial orchestration harness and NLE workbench**. This repository contains **zero** AI model weights and does not bundle ComfyUI or vLLM binaries.

Instead, Videepo communicates over local/LAN HTTP and WebSocket APIs with external engines installed by the user. If you use Videepo in commercial production, please review the upstream license terms of every model weight you choose to load:

| Capability | Supported Engine / Model Family | Typical Upstream Weight License Family |
| :--- | :--- | :--- |
| **Keyframe Restyle** | **FLUX.2 [dev]** | Black Forest Labs Non-Commercial `[dev]` License (use commercial/pro weights or Frontier APIs for commercial jobs where required) |
| **Keyframe Edit** | **Qwen-Image-Edit** | Apache-2.0 (Alibaba Qwen team; verify exact checkpoint card) |
| **Video & Lip-Sync** | **LTX-2.3 22B** | Lightricks LTX Open Weights License (verify revenue/commercial tiers on the Hugging Face model card) |
| **Bidirectional Video / Control** | **Wan 2.2 Fun VACE 14B** | Apache-2.0 (Wan-Video / Alibaba) |
| **Reference-to-Video & Auto-Tiling** | **MiniMax H3** + community LoRAs | Verify upstream checkpoint and LoRA model cards |
| **Open-Vocabulary Alpha Layers** | **SAM 3.1** (Segment Anything) | Apache-2.0 (Meta) |
| **Temporal Video Upscaling** | **SeedVR2 7B** / **Real-ESRGAN** | Verify respective Hugging Face / GitHub checkpoint licenses |
| **Local Vision Director** | **Qwen3-VL 32B** (via vLLM) | Apache-2.0 |
| **Shot Detection & Audio** | **TransNetV2**, **DINOv2**, **faster-whisper** | MIT / Apache-2.0 |
