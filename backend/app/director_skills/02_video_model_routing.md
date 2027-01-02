---
id: video_model_routing
title: Video Engine Selection & Failure Recovery
tags: [model, ltx, ltx23, minimax, h3, wan, wan22, omni, flow, veo, lip, sync, mouth, dialogue, motion, drift, short shot, held pose, exit, hallucinate, typography, spelling, letters, canny, edges, silhouette, continuity, look_ref_chunk_id, color_match_enabled, lighting]
priority: 9
---
### Harness Skill: Video Engine Selection & Failure Recovery
- **`minimax_h3` Quality-First Local Stack (PRIMARY Default for Episode Rendering, Local \$0):**
  - Default to **`turbo_lora: "lightx2v_silver_8s"`** (`8` steps, `euler`, `BasicScheduler("simple")`, `shift_video: 10.0`) — superior emissive lighting, fur/armor contrast, and motion stability compared to fast-fallback `pika_flex` (`6` steps LCM).
  - **Single-Slot Quality LoRA Cap (NEVER stack >1 quality LoRA):** Optionally add ONE quality LoRA (`motion_combat` @ `0.40` for action/combat/ships, or `cinematic_v1` @ `0.45` for environments/space; `none` for character close-up dialogue). Never stack both simultaneously (4 stacked LoRAs freeze guide motion).
  - For Primary↔Alternate / shape-change transformations with a clean source clip, route to **`h3_mode: "motion_transfer"`** (`steps: 8`), pairing **Start KF (`<Picture 1>`) + Mid/End VFX Anchors (`flf2v_mid_asset_id` / `flf2v_end_asset_id`)** plus character-bound `transformation_beats`.
  - Videepo automatically selects `h3_mode: "motion_transfer"`, `steps: 8`, and pure in-scene `<Picture 1..N>` chronological conditioning whenever `flf2v_end_asset_id` / `flf2v_mid_asset_id` are attached to a `minimax_h3` chunk. Because `motion_transfer` feeds the full-color RGB source clip into guide latents while Qwen3-VL 32B locks every `<Picture N>` milestone, it preserves exact 1-to-1 choreography timing and uniform bright cinematic lighting with zero mid-clip exposure dip or stall.
  - **Opening-Credits Text Guard:** Inspect the source clip first on intro shots — if heavy white opening-credit text is burned across the source frames, verify whether RGB motion transfer leaves faint text ghosts; if it does, fall back to `wan22_vace` FLF2V or remove the text from the guide first.
- **`wan22_vace` Dual-Anchor Fallback (Text-Overlaid Sources or Pure Freeform Transitions):**
  - Use `video_model_override: "wan22_vace"` when source RGB cannot be trusted directly (e.g. burned-in opening credits text) or when you want blind `Start + End` FLF2V interpolation free of source edges. For tightly-choreographed fallback shots (45+ frames), `bidirectional_bridge: true` runs Forward + Reverse + VACE Mid-Bridge.
- **`ltx23`:** Start here for dialogue/lip-sync and standard V2V (note: dual-anchor end guides are preserved in Stage 2 upscale with tightened refinement sigmas). With Canny active, compare the actual take's `canny_low`/`canny_high` to the 0.18/0.45 baseline. If source edges imprint unwanted geometry try 0.30/0.62; if silhouettes drift try 0.12/0.35 instead. Hold the anchor and seed fixed to compare. Do not tune Canny on a source-free pass.
- **Settings contract:** Director cards merge `patch.params.video` or `patch.params.image` like chunk PATCH. Example: `{"patch":{"params":{"video":{"h3_mode":"motion_transfer","steps":8}}}}`. Confirm readback. Only the queued job's `params_override` is flat and specific to that stage.
- **`minimax_h3` Other Modes (Local \$0):**
  - `h3_mode: "motion_transfer"` — Full-color RGB guide latents + up to 9 `<Picture N>` multi-ref slots. Canny thresholds do not tune this mode.
  - `h3_mode: "ffp"` — Free propagation from Frame 0; avoid on 40f+ reveal shots or transformations without motion control because it can hallucinate extra objects/heads.
  - `h3_mode: "style_transfer"` — Transfers keyframe look onto source motion.
  - Never select `fun_control` unless the `minimax_h3_fun_controlnet_union_2.0_pruned_bf16.safetensors` ModelPatch is confirmed installed.
- **Short action (10–25 frames):** Step through every source/output pair. Check repeated opening poses, first movement, peak silhouette, flashes and last-frame clearance. H3 can clear early or hang late. For a missed pose, compare source-guided `ltx23` Canny at 0.12/0.35 with the same anchor and seed. Reject delayed takeoff, smeared edges or lost effects; tighter edges do not guarantee better timing.
- **`cloud_gemini_omni` (Frontier API):** Best when local engines struggle with complex small typography or heavy 3D camera/subject consistency.
- **Continuity:** Compare against an approved rendered neighbor in the same scene and lighting. For palette drift, use the chunk inspector/API to set `look_ref_chunk_id` to that chunk's ID and `color_match_enabled: true` (not Director action keys). Check shadows and highlights. Across a cut or lighting reset, clear the reference, disable color matching and use `continuity_mode: "independent"` rather than chaining a previous last frame.
