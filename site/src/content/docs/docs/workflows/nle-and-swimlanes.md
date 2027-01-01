---
title: NLE Editor & 6 Swimlanes
description: Working across Videepo's Multi-Track Alpha NLE Editor, 6-Swimlane Shot Canvas, and Mobile PWA Review Deck.
---

Videepo Studio gives directors two synchronized views over the exact same project database and OTIO frame clock:

## 1. Multi-Track Alpha NLE Editor (`Editor` Tab)

Designed for editorial flow, layered VFX compositing, and real-time Source vs. Target inspection:

- **Track `V1` (Source Master & 540p Proxy):** Displays original cuts aligned to rational presentation timestamps (`PTS`). Clicking any `V1` tile opens the **Source & Analysis Inspector**.
- **Track `G1` (Primary Generated Video):** Active rendered take for each chunk, pre-buffered via dual hidden video decks so keyboard scrubbing across chunk boundaries produces **zero frame flicker**.
- **Tracks `G2+` (Transparent WebM-Alpha Overlays & Selective Style-Shift Stack):** Extract or replace foreground characters, headwear, props, or individual garments into independent alpha layers using:
  - **Native ComfyUI `SAM 3.1` Open-Vocabulary Prompt-to-Alpha** (type a plain-English subject description to generate a temporally locked alpha matte).
  - **Rapid Multi-Style Shift Drawer & Content-Aware Sub-Part Masking (`full_frame`, `sam3_mask`, `sam3_replace`):** Cut sub-second multi-style montages (`ripple_wipe`, `match_cut`), auto-synthesize `G1` clean plates via `Qwen-Image-Edit` (`denoise=1.0`), swap cast or props with **Multi-Tool Pose & 3D-Blocking Routing** (`SDPose-OOD`, `SAM3DBody`, or headless Blender 3D IK + `Holdout` occlusion), and restyle individual garments behind crossing arms/beards using **Content-Aware Target-Minus-Occluder Masking** (`CIELAB` `3×3` Color Guided-Filter seam snapping + intrinsic cloth-fold/rim-light preservation).
  - **Auto-Corner YUV Chroma Key with Despill** (for green/blue-screen isolation renders).
- **Track `A1` (Master Audio Waveform):** Original untouched dialogue/music stream with mute toggle and dialogue-segment markers.
- **Non-Destructive OTIO Slicing & Revisions:** Trim, split, or extend chunk takes against master `source_in_frame` / `source_out_frame` ranges with append-only revision history and `OTIO`, `FCPXML`, or `EDL` timeline export.

![Multi-Track NLE Workbench dual-deck Split-Wipe across Steamboat Willie Shots #0000 and #0001](/media/demo-nle-steamboat-workbench.gif)

---

## 2. 6-Swimlane Shot Canvas (`Swimlanes` Tab)

Designed for deep per-shot debugging, multi-take comparison, and batch queue orchestration:

1. **Lane 1 — Source Video:** Drag-and-drop upload or local file attach, neural `TransNetV2` (or `PySceneDetect`) shot splitting, and `faster-whisper` transcription.
2. **Lane 2 — Source Chunks:** Individual cut anchors with original synced audio and `Shift+Click` multi-selection.
3. **Lane 3 — Source Keyframes:** Sharpness-scouted reference frames with frame-offset picker (including `-1` last-frame indexing) and Lightbox (`Hold Space` to toggle Source vs. Stylized).
4. **Lane 4 — Stylized Keyframes:** Multi-take `FLUX.2 [dev]` / `Qwen-Image-Edit` history, Character Style Sheet bindings, and Pure Generate (`ignore_source`) mode.
5. **Lane 5 — Rendered Chunks:** Multi-take video generation (`LTX-2.3`, `Wan 2.2 VACE`, `MiniMax H3`), pure-NumPy `MKL` shot-continuity color matching, and mid-render `/interrupt`.
6. **Lane 6 — Chronological Master Merge:** Full-episode or selected-range CFR master mux with SHA-256 verification manifest and synchronized Split-Wipe review.

![6-Swimlane Shot Canvas, Grounded Director Chat Action Cards, and Calibration Dojo](/media/demo-swimlanes-director-dojo.gif)
