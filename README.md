<p align="center">
  <img src="docs/media/videepo-hero-banner.svg" alt="Videepo Studio — Local-First AI Video-to-Video & Episodic VFX Directorial Harness" width="100%" />
</p>

<p align="center">
  <a href="https://videepo.com"><strong>Website &amp; Live Overview</strong></a> ·
  <a href="https://videepo.com/docs"><strong>Documentation</strong></a> ·
  <a href="#quickstart"><strong>Quickstart</strong></a> ·
  <a href="#system-architecture"><strong>Architecture</strong></a> ·
  <a href="#hardware-vram-tiers"><strong>VRAM Tiers</strong></a> ·
  <a href="./COMMERCIAL_LICENSE.md"><strong>Commercial Licensing</strong></a>
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0%20%2B%20Commercial-7c3aed?style=flat-square" alt="License: AGPL-3.0 + Commercial" /></a>
  <img src="https://img.shields.io/badge/ComfyUI-Local--First-10b981?style=flat-square" alt="ComfyUI Local-First" />
  <img src="https://img.shields.io/badge/Backend-Python%203.12%20%C2%B7%20FastAPI-0ea5e9?style=flat-square" alt="Python 3.12 FastAPI" />
  <img src="https://img.shields.io/badge/Frontend-React%2019%20%C2%B7%20TypeScript-d946ef?style=flat-square" alt="React 19 TypeScript" />
</p>

**Videepo Studio** is a local-first **AI Video-to-Video & Episodic VFX Directorial Harness** powered by ComfyUI. Instead of wrangling brittle one-shot node graphs that lose character identity, drift off the audio clock, or ghost across scene cuts, Videepo turns multi-model diffusion into a deterministic **3-pane NLE & 6-swimlane production studio** built for entire scenes, shorts, and multi-episode series.

<p align="center">
  <img src="docs/media/demo-steamboat-sizzle-reel.gif" alt="5-Act Videepo Studio Sizzle Reel: 1928 Public Domain Steamboat Willie split-wipe, 4-style motion-locked montage, SAM 3.1 3D-pose-locked Einar cast replacement (Charge CC-BY 4.0), holographic helm prop swap, content-aware garment style shifts, and 3D exploded live alpha-track breakdown" width="660" height="495" />
  <br />
  <sub><strong>5-Act Continuous NLE &amp; Layering Sizzle Reel:</strong> <strong>Act I</strong> Source/Target Split-Wipe (1928 Public Domain <em>Steamboat Willie</em> → 35mm practical miniature) → <strong>Act II</strong> 1:1 motion-locked 4-style montage (<code>90s Cel Anime</code>, <code>Claymation</code>, <code>Industrial Cyber-Mech</code>, <code>8-Bit Pixel Art</code>) → <strong>Act III</strong> <code>SAM 3.1</code> + 3D-pose-locked cast replacement (<code>G1</code> auto clean-plate + full-color Einar from Blender Studio's <em>Charge</em> <code>CC-BY 4.0</code> + <code>G3</code> captain's cap fix) → <strong>Act IV</strong> <code>G4</code> 3D cyan holographic helm prop swap &amp; <code>G5</code> content-aware garment style-shifts → <strong>Act V</strong> X-Ray 3D exploded breakdown of all 5 live moving NLE tracks (<code>V1</code>, <code>G1</code>, <code>G3</code>, <code>G4</code>, <code>G5</code>).</sub>
</p>

---

## Why a Directorial Harness Instead of Raw Node Graphs?

| Production Bottleneck | Raw One-Off Node Workflows | Videepo Studio Harness |
| :--- | :--- | :--- |
| **Temporal & Audio Clock** | VFR drift, dropped frames, misaligned lip-sync across cuts | **PTS/CFR Frame-Exact Lock**, OTIO frame ranges, dialogue-gated **LTX-2.3** audio lip-sync & 1:1 master audio remux |
| **Character & Form Continuity** | Every shot re-invents armor, faces, or creature proportions | **Series Character Style Bible** with multi-form sheets, DINOv2 sightings triage, and **3-anchor transformation choreography** |
| **Foreground / VFX Layering** | Whole-frame restyle melts background plates or text overlays | **Multi-Track NLE (`V1` / `G1` / `G2+` / `A1`)** with **SAM 3.1** WebM-Alpha cast/prop/garment replacement, `G1` auto clean-plates, & rapid **Multi-Style Shift Beats** |
| **Long Shots & Reverse Locks** | Hard 81/121-frame ceilings or visible seam pops | **Invisible Auto-Tiling** (`MiniMax H3` 22-frame AddGuide bridge + optical-flow seam morph) & **Reverse-Pass** last-frame anchoring |
| **Quality Assurance at Scale** | Babysitting seeds one clip at a time until 3 AM | **VLM Director Chat** (`Qwen3-VL 32B` + optional Frontier), **Calibration Dojo**, & **Overnight Autonomous Campaigns** with Morning Reports |

---

## Studio Workspaces & Feature Highlights

### 1. Dual Workspace: Multi-Track Alpha NLE + 6-Swimlane Shot Canvas
- **NLE Editor View:** Continuous timeline with zero-flicker dual-deck **Source / Target Split-Wipe Monitor**, rapid **Multi-Style Shift Drawer** (`full_frame` style montages, `sam3_mask` selective garment/object style-shifts, and `sam3_replace` cast/prop swaps with automatic `G1` clean-plate inpainting & `mask_source="composite"` upper-track stacking), non-destructive take slicing, `540p` edit proxies, per-track eye/mute toggles (`V1` Source, `G1` Generated, `G2+` Transparent Alpha Overlays, `A1` Waveform), and `OTIO` / `FCPXML` / `EDL` export.
- **6-Swimlane Orchestration View:** Virtualized 2D shot canvas mapping *Source Video → Source Chunks → Extracted Keyframes → Stylized Keyframes → Rendered Video Takes → Chronological Master Merge*.
- **Mobile PWA Director Review Deck:** Installable touch-friendly review deck for scrubbing takes, live-compositing `G2+` alpha layers, and approving shots from a phone or tablet on your LAN.

<p align="center">
  <img src="docs/media/demo-nle-steamboat-workbench.gif" alt="Videepo Studio Multi-Track NLE Editor scrubbing live dual-deck Split-Wipe across Steamboat Willie Shots #0000 and #0001" width="900" />
  <br />
  <sub><strong>Multi-Track NLE Workbench:</strong> Zero-flicker dual-deck Split-Wipe scrubbing across <code>Shot #0000</code> and cut-jumping to <code>Shot #0001</code> above <code>G2+</code>, <code>G1</code>, <code>V1</code>, and <code>A1</code> timeline tracks.</sub>
</p>

### 2. Pluggable Multi-Engine ComfyUI & Vision Routing
- **Keyframe Engines:** **FLUX.2 [dev]** (default), **Qwen-Image-Edit**, direct hero-frame PNG overrides, Pure Generate (`ignore_source`) plates, and optional Frontier escalation.
- **Video Engines:**
  - **LTX-2.3 22B** — IC-LoRA Union Control, dialogue-gated audio lip-sync conditioning, stage-2 dual-anchor pinning, and optional 2× spatial upscaler (`8n+1` padding).
  - **Wan 2.2 Fun VACE 14B** — Canny/Depth trajectory guidance + motion-guided **Bidirectional FLF2V Bridges** (`4n+1` padding).
  - **MiniMax H3 (`ref2va`)** — Multi-anchor transformation pipeline, LightX2V turbo presets, and Phase A/B invisible long-shot auto-tiling.
- **Finishing, Pose Routing & Compositing:** Native ComfyUI **SAM 3.1** prompt-to-alpha extraction with **AI Content-Aware Object & Sub-Part Masking** (target-minus-occluder mask algebra, CIELAB `3×3` Color Guided-Filter seam snapping, optical-flow edge stabilization, and intrinsic scene lighting/AO preservation), `Qwen-Image-Edit` `denoise=1.0` clean-plate synthesis, **Multi-Tool Pose & 3D-Blocking Router** (`SDPose-OOD` whole-body keypoints, `SAM3DBody` 3D mesh/hand locks, and headless **Blender 3D IK + Holdout** camera-calibrated prop contact), **SeedVR2 7B Sharp** temporal video upscaling, pure-NumPy Monge-Kantorovich Linear (`MKL`) shot-continuity color matching, and automatic `/free` VRAM handoff between model families.

<p align="center">
  <img src="docs/media/demo-character-bible-studio.gif" alt="Videepo Studio Character Sheet Studio with Primary and Alternate (N) looks on Blender Foundation Charge (CC-BY 4.0)" width="900" />
  <br />
  <sub><strong>Series Character Style Bible (<code>Primary</code> &amp; <code>Alternate (N)</code> Looks):</strong> Graphic-novel restyle locking Einar's brass bionic arm on Blender Studio's <em>Charge</em> (<code>CC-BY 4.0</code>) with multi-angle turnaround generation.</sub>
</p>

### 3. Integrated VLM Director Chat, Calibration Dojo & Overnight Campaigns
- **Grounded Director Chat:** Runs locally on **Qwen3-VL 32B** (lazy wake when ComfyUI is idle, automatic VRAM spillover to optional Frontier providers). Sees your active anchor sheets and clip contact strips, and executes dependency-gated **Action Chains (`Run Chain`)**.
- **Calibration Dojo:** Benchmarks multi-chunk model/parameter matrices automatically and grades temporal stability, character identity, and artifact freedom.
- **Autonomous Overnight Campaigns & Series Playbook:** Server-side batch runner with bounded retries, 2-stage Playbook Scout & calibrated Render Auditor, 1-click **Save Lesson** series distillation, and `ai-toolkit` / `musubi-tuner` LoRA training integration.

<p align="center">
  <img src="docs/media/demo-swimlanes-director-dojo.gif" alt="Videepo Studio 6-Swimlane Canvas, Grounded Qwen3-VL Director Chat Action Cards, and Calibration Dojo" width="900" />
  <br />
  <sub><strong>6-Swimlane Pipeline, VLM Director Chat &amp; Calibration Dojo:</strong> Scrolling from scene/motion grounding to merged cuts, executing 2-step Director Chat action cards, and launching sandboxed model calibration.</sub>
</p>

---

## System Architecture

```mermaid
flowchart LR
    Src["Source Video / Episode"] --> Intake["TransNetV2 Cut Detect · Whisper · Sharpness Scout"]
    Intake --> Bible["Series Character Bible & Multi-Form Style Sheets"]
    Bible --> Router["VRAM-Aware Engine Router (/free Handoff)"]
    Router --> Comfy["ComfyUI (:8189) — FLUX.2 · LTX-2.3 · Wan 2.2 · MiniMax H3 · SAM 3.1 · SeedVR2"]
    Router --> VLM["Local Qwen3-VL 32B (:11434) / Optional Frontier Director"]
    Comfy --> NLE["Multi-Track NLE (V1 Source + G1 Render + G2+ Alpha + A1 Audio)"]
    VLM --> QA["Director Chat · Calibration Dojo · Overnight Campaign QA"]
    QA --> NLE
    NLE --> Export["CFR-Locked Master Mux + OTIO/FCPXML + SHA-256 Manifest"]
```

---

## Hardware & VRAM Tiers

Videepo automatically probes your GPU (via ComfyUI `/system_stats` or `nvidia-smi`) and tailors ComfyUI launch flags, wave batching, model quantization, and Vision VLM handoffs across four classes:

| Tier | Local GPU VRAM | Recommended Operating Profile |
| :--- | :--- | :--- |
| **Tier S — Workstation** | **64 – 96+ GB VRAM** | Dual-warm residency (`FLUX+LTX Warm`), FP8/NVFP4 native (`FLUX.2 [dev]`, `MiniMax H3`, `LTX-2.3 22B`), always-ready local `Qwen3-VL 32B NVFP4` vLLM container (`--gpu-memory-utilization 0.32`), and local `ai-toolkit` / `musubi-tuner` LoRA training. |
| **Tier A — Enthusiast** | **24 – 48 GB VRAM** | Wave-batched FP8 (`FLUX.2 [dev]`, `LTX-2.3 22B`, `Wan 2.2 VACE 14B`, `SAM 3.1`, `SeedVR2`) with automatic `/free` + Ollama `keep_alive: 0` VRAM handoff between phases. |
| **Tier B — Consumer GPU** | **10 – 16 GB VRAM** | Single-lane Wave-Batched GGUF (`--reserve-vram 2.5 --disable-cuda-malloc`, `ComfyUI-GGUF`, `FLUX.2 Klein 9B` Q6_K, `LTX-2.3` Q3_K_M + Tiled VAE, `Qwen-Image-Edit` Q3_K_M, Ollama `qwen3-vl:8b`) plus CPU `faster-whisper` & ONNX `TransNetV2`. |
| **Tier C — Zero-GPU / Laptop** | **0 GB Local VRAM** | Routes diffusion slots to optional Frontier/Cloud APIs or a remote LAN ComfyUI while NLE editing, proxy scrubbing, and CPU Flow-VFX run locally. |

---

## Quickstart

### Prerequisites
- **Python 3.12+**, **Node.js 22+**, and **FFmpeg** on your system `PATH`
- A running **ComfyUI** instance (`http://127.0.0.1:8189` by default; configurable via `.env`)

### 1. One-Command Turnkey Setup (Windows or Linux)

The setup script creates the virtual environment, installs dependencies, detects your GPU VRAM tier (`Tier S / A / B / C`), writes a portable `.env`, and generates tier-tuned ComfyUI, Vision VLM, Custom-Node, and Model Manifest helpers in `data/generated/`:

```powershell
# Windows PowerShell
git clone https://github.com/Videepo/Videepo-Studio.git
cd Videepo-Studio
.\scripts\setup-videepo.ps1                    # Add -WithBlender for 3D IK + Holdout, -DownloadModels for weights
```

```bash
# Linux / macOS
git clone https://github.com/Videepo/Videepo-Studio.git
cd Videepo-Studio
./scripts/setup-videepo.sh                     # Add --with-blender and/or --download-models
```

### 2. Run GPU Doctor & Launch Videepo Studio

```powershell
# Inspect 10-gate GPU, VRAM flag, custom-node, model, Vision VLM & Blender readiness anytime:
cd backend; .\.venv\Scripts\python.exe -m app.doctor; cd ..

# Launch Backend (127.0.0.1:8788) + Frontend (127.0.0.1:5178):
.\start-videepo.ps1                            # Linux: ./start-videepo.sh
```

Open **`http://127.0.0.1:5178`** in your browser and inspect **Studio Settings → 4. GPU Doctor** for live copy-paste remediation commands (FastAPI interactive OpenAPI docs are served at `http://127.0.0.1:8788/docs`).

### 3. Container / Split Control-Plane + GPU Worker Mode
Videepo also supports running a lightweight stateless Linux/Kubernetes web control plane backed by PostgreSQL 16 while delegating diffusion, LoRA training, Vision VLM wake/sleep, and Headless Blender 3D IK + Holdout blocking to a dedicated GPU host (`.\scripts\setup-videepo.ps1 -Mode gpu-agent -WithBlender` + `.\start-gpu-agent.ps1` / `./start-gpu-agent.sh`):
- Container build: [`Dockerfile`](./Dockerfile)
- Portable environment template: [`.env.example`](./.env.example)
- Kubernetes & remote GPU firewall runbook: [`deploy/k8s/README.md`](./deploy/k8s/README.md)

---

## Licensing & Sustainability

Videepo Studio is dual-licensed to guarantee permanent open-source availability for creators while sustaining active engineering:

- **Community Open-Source Edition (`GNU AGPLv3`):** Free forever under [LICENSE](./LICENSE) for individuals, researchers, indie creators, and organizations complying with AGPLv3 terms.
- **Commercial Enterprise License:** Available for studios and businesses—specifically organizations above **$500,000 USD in annual gross revenue or funding**—that integrate Videepo into proprietary internal pipelines, deploy client-facing hosted portals without AGPLv3 copyleft obligations, or require enterprise SLAs. See **[COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md)** or contact `licensing@videepo.com`.

Third-party diffusion and vision model weights loaded through ComfyUI or vLLM are governed by their respective upstream licenses—see [THIRD_PARTY_MODELS.md](./THIRD_PARTY_MODELS.md). Demo clips and documentation media use public-domain **1928 *Steamboat Willie*** footage and open-licensed **Blender Studio (*Charge*, `CC-BY 4.0`)** footage—see [MEDIA_ATTRIBUTION.md](./MEDIA_ATTRIBUTION.md).

---

> **Official Links Notice:** Official Videepo resources live exclusively at **[videepo.com](https://videepo.com)** and **[github.com/Videepo/Videepo-Studio](https://github.com/Videepo/Videepo-Studio)**. Videepo has no cryptocurrency, token, or paid Discord server.
