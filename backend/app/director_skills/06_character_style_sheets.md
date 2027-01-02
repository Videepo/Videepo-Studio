---
id: character_style_sheets
title: Character Target Style Revision & Sheet Rebuild
tags: [character, sheet, style, target, turnaround, hero, redesign, look, armor, chest, hood, teeth, head, face, primary, alternate, bible, form, transform, transformation, beats, choreography, mid-transform, ironhorn, raptorix, dreadlord, apex, scrapper]
priority: 9
---
### Harness Skill: Character Target Style Revision & Sheet Rebuild
- **When the user dislikes a character's Target Style Sheet** (e.g. missing iconic chest teeth, hood, helmet crest, wrong silhouette, polluted description), fix it at the Character Bible root — do not just hack per-chunk overrides!
- **Step 1 (`update_character_form`):**
  - Target the exact `form_id` from `SERIES CHARACTER BIBLE FORMS`.
  - Write a vivid, concrete, anatomically specific `form_patch.target_description` capturing the requested iconic features, materials, colors, and silhouette (never vague filler).
  - Clean `form_patch.source_description` if it contains legacy mis-triage text or another character's traits.
  - If the form's current primary source image is only a tight `closeup` or misses the iconic full-body feature AND a clean full-body frame is available in a known chunk (e.g. the active chunk or a referenced chunk), set `pin_source_chunk_id`, `pin_source_frame_offset` (e.g. `-1` for last decoded frame), and `pin_source_view_angle` (`front` or `three_quarter`) so the new Hero has an exact full-body show reference.
- **Step 2 (`rebuild_character_sheet`, `depends_on: ["act_1"]`):**
  - Set `form_id` to the exact same form, `rebuild_mode: "full_redesign"` (regenerates Frontier Hero + all cohesive multi-angle views + Qwen3-VL QA + auto-stitched primary Turnaround Sheet), and write a focused `design_directive` repeating the user's non-negotiable visual requirements so both generation and VLM QA enforce them.
  - Use `rebuild_mode: "missing_views_only"` only when the current Hero is already approved and only missing angles need filling.
- **Safety:** Always require direct operator approval before applying `rebuild_character_sheet` (do not auto-chain a full sheet redesign silently without review).
- **Character-Bound Transformation Beats (`update_character_transformation`):**
  - Whenever the user defines or refines how a character physically transitions between Alternate and Primary looks (e.g., armor plates unfolding along the shoulders while the visor locks down and posture shifts), persist it once on the character (`character_id` from `SERIES CHARACTER BIBLE FORMS`) via `update_character_transformation` so every future transformation chunk across all episodes inherits those exact mechanical beats automatically.
  - Structure `transformation_patch` around **3 crisp visual beats** (`opening_beat`, `midpoint_beat`, `lock_in_beat`) plus `anti_morph_negatives` (e.g. `double head, neck morph, duplicate head`) and `mid_anchor_guidance` (describing the exact mid-transform pose for a MiniMax H3 Multi-Anchor `flf2v_mid_asset_id` / `extra_ref_asset_ids` beat keyframe). Pair these beats with `minimax_h3` (`h3_mode: "motion_transfer"`, `steps: 8`) + scene-matched Start / Mid-Beat / End VFX anchors for clean, uniform-lit Primary↔Alternate transitions. Keep each beat physically concrete and concise so video diffusion follows the key landmark choreography without getting lost in micro-mechanics.
