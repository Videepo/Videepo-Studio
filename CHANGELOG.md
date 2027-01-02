# Changelog

All notable public changes to **Videepo Studio** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and public releases use semantic versioning.

## [0.9.29] - 2027-01-01

### Added
- **Turnkey Tier-Aware GPU Setup & Doctor (`Tier S / A / B / C`):**
  - Cross-platform one-command bootstrappers (`scripts/setup-videepo.ps1` for Windows, `scripts/setup-videepo.sh` for Linux/macOS with optional `--mode gpu-agent`, `--with-blender`, `--download-models`, and `--systemd-user` unit templates).
  - Read-only 10-gate diagnostics engine and CLI (`python -m app.doctor [--json] [--setup] [--install-blender] [--download-models]`) that auto-generates non-clobbering `.env` configuration plus tier-tuned ComfyUI, Vision VLM, Custom-Node, and Model Manifest scripts in `data/generated/`.
  - Opt-in SHA-256-verified portable Blender 4.3.2 LTS installer (`--install-blender`) with archive path-traversal guards.
  - Opt-in resumable Hugging Face tier model downloader (`--download-models`) with disk-space preflight and license confirmation.
  - Authenticated `GET /api/v1/system/doctor` endpoint (with optional `?tier_override=` preview) and **Studio Settings → 4. GPU Doctor** UI tab with copy-paste remediation commands.
- **Portable Configuration & Linux Launchers:**
  - Added `.env.example` and automatic `.env` loading in `backend/app/config.py` (never overriding explicit process environment variables).
  - Added Linux/macOS launcher twins (`start-videepo.sh`, `start-gpu-agent.sh`) alongside parameterized PowerShell launchers (`start-videepo.ps1`, `start-gpu-agent.ps1`).
- **Consumer 10–16 GB GPU (`Tier B`) Low-VRAM Harness:**
  - Auto-detection of VRAM and CUDA compute capability (`hardware_scheduler.py`) with Blackwell `SM 10.0+` gating for MiniMax H3 NVFP4.
  - Quantized GGUF workflow routing (`workflows.py`) for `FLUX.2 Klein 9B` (4-step distilled), `LTX-2.3 22B` (Q3_K_M + Tiled VAE), and `Qwen-Image-Edit-2511` (Q3_K_M), plus automatic `--reserve-vram 2.5 --disable-cuda-malloc` advisories.
  - Dual Vision VLM backend support in `vision.py` for Ollama (`qwen3-vl:8b` with `keep_alive: 0` VRAM handoff on Tier A/B) and vLLM (`qwen3-vl-32b-nvfp4` on Tier S).
- **Hybrid Dual-Transport Headless Blender Track B (`3D IK + ShaderNodeHoldout`):**
  - Camera-calibrated 3D prop/mannequin blocking (`backend/app/blender_blocking.py`, `backend/app/blender_scripts/track_b_blocking.py`) running locally when Blender 4.x is installed or offloading transparently to `videepo-gpu-agent` (`/blender/render-blocking`) in split-host deployments.
  - Exposed `blocking_mode` (`auto`, `blender_3d`, `motion_guide_2d`), `occluder_mask_prompt`, and `prop_shape` across `POST /api/v1/projects/{project_id}/nle/layers/style-shift`, Director Chat action cards, and the NLE Style Shift Drawer.
- **Persistent Vision VLM & 1-Click Remote Wake/Sleep:**
  - Updated `scripts/docker-compose.vision-vllm.yaml` to `restart: unless-stopped` with portable environment variables.
  - Added `/vision/{status,wake,sleep}` on `videepo-gpu-agent`, authenticated `POST /api/v1/system/vision/{wake,sleep}` API routes, and a 1-click wake/status indicator in the studio top bar.
- **Documentation & CI Coverage:**
  - Updated `README.md` and the docs site (`Quickstart`, `Hardware & VRAM Tiers`) for turnkey setup and `Tier S / A / B / C` profiles.
  - Added `test_gpu_bootstrap.py`, `test_vision_gpu_agent.py`, and `test_blender_blocking.py` to `.github/workflows/ci.yml`.

### Fixed
- Replaced `cv2.fitEllipse` with pure-NumPy 2nd central moments in `blender_blocking.py` to prevent `SIGILL` crashes on virtual CPUs without AVX2.

### Security
- Enforced `Depends(auth.get_current_user)` on `GET /api/v1/system/doctor`, `POST /api/v1/system/vision/wake`, and `POST /api/v1/system/vision/sleep` with regression coverage in `backend/tests/test_security_hardening.py`.
- Added Zip path-traversal validation and PEP 706 `tarfile.extractall(..., filter="data")` defense-in-depth to portable Blender archive extraction.

## [0.9.25] - 2027-01-01

### Added
- Initial public open-source release of **Videepo Studio** (GNU AGPLv3 + Commercial Enterprise dual license):
  - Multi-track Alpha NLE Editor (`V1` / `G1` / `G2+` / `A1`), 6-Swimlane Shot Canvas, and Mobile PWA Director Review Deck.
  - Pluggable ComfyUI orchestration (`FLUX.2 [dev]`, `Qwen-Image-Edit-2511`, `LTX-2.3 22B`, `Wan 2.2 Fun VACE 14B`, `MiniMax H3`, `SAM 3.1`, `SeedVR2 7B Sharp`) with automatic `/free` VRAM handoffs.
  - Series Character Style Bible, DINOv2 sightings triage, multi-style profile catalog, EEAAO style-shift beats, and `sam3_replace` object/character replacement with automatic `G1` clean-plate inpainting.
  - VLM Director Chat, Calibration Dojo, Overnight Autonomous Campaigns, and local `ai-toolkit` / `musubi-tuner` LoRA distillation.
  - Security hardening baseline: remote bearer-token auth (`VIDEEPO_API_TOKEN`), CSRF origin guard, portable AEAD secret vault (`enc1:`), pure-NumPy MKL color matching, and split-host K8s/PostgreSQL support.
