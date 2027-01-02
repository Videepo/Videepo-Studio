# Videepo Finishing Pipeline Plan: 4K Intake, 4:3 → 16:9 Outpaint, 4K Upscale & RIFE FPS
*Saved for future implementation — designed to plug directly into Videepo's Phase 1 Named Export Presets (`export_presets`) and SHA-256/CFR manifest pipeline.*

## 1. End-to-End Finishing Order
1. **Raw Source (4K / 1080p / 480p, any FPS)** → Smart 720p CFR Proxy Intake (original master preserved untouched).
2. **Restyle & Approve** in native aspect (`960×720` 4:3 or `1280×720` 16:9 @ `16 fps`).
3. **Optional 4:3 → 16:9 Widescreen Outpaint** (executed ONLY on approved final takes, locking center `960×720` pixels bit-exact).
4. **720p → 4K Upscale** (`Real-ESRGAN 4x-UltraSharp` fast/zero-hallucination OR `SeedVR2` cinema temporal diffusion upscaler).
5. **Scene-Cut-Aware RIFE FPS (`16 → 24 / 30 / 60 fps`)** executed per-chunk prior to final concat so hard cuts never ghost.
6. **Final Master Mux** with original untouched audio, CFR lock, A/V sync audit (`<= 60ms`), and SHA-256 `<output>.manifest.json`.

## 2. Planned Modules
- `backend/app/widescreen_outpaint.py`: Hybrid static/slow-pan (Frontier/FLUX.2 Fill `f0` + optical-flow wing propagation) & dynamic-motion (masked LTX-2.3 / Wan 2.2 VACE outer 160px pillars), plus `smart_crop_outpaint_16_9` option for tight close-ups.
- `backend/app/upscaler.py`: Tiled `realesrgan_4x` + subtle 35mm film grain re-injection, and `seedvr2_video` ComfyUI temporal video upscaler.
- `backend/app/frame_interp.py`: Per-chunk RIFE v4 interpolation (`24 / 30 / 60 fps`) with strict CFR enforcement.

## 3. Schema & UI Extensions
- Add nullable overrideable fields to `export_presets` (`Base < Episode < Character` precedence): `aspect_mode`, `upscale_engine`, `target_fps`, `film_grain_strength`.
- Expose compact finishing toggles (`16:9 Outpaint`, `4K Upscale`, `24/30fps RIFE`) directly inside `NLEEditorWorkspace.tsx`'s Export Preset popover.

## 4. Recommended Implementation Order
1. Per-chunk **RIFE (`16 → 24/30 fps`)** + **Real-ESRGAN 4K Upscale** (fastest win for Episode 1 master export).
2. **SeedVR2 Cinema 4K Upscaler** ComfyUI integration.
3. **4:3 → 16:9 Hybrid Outpaint** (validated on a 5-shot static/pan/action Chrono Vanguard sample batch first).
