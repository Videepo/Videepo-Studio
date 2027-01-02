---
name: videepo-pose-and-layer-routing
description: >-
  Selects and orchestrates the highest-fidelity pose-control, clean-plate, 3D blocking,
  and multi-layer SAM 3.1 WebM Alpha workflow in Videepo Studio across Qwen-Image-Edit-2511,
  FLUX.2, SDPose-OOD, SAM3DBody, Headless Blender 3D IK + Holdout, Wan 2.2 Fun VACE 14B,
  and MiniMax H3 (FFP vs FunControlNet Union 2.0). Use whenever performing character/cast
  replacement, object/prop replacement, multi-style montages, or selective garment layering.
---

# Videepo Multi-Tool Pose, Clean-Plate & Layer Routing Guide

Use this decision matrix (`backend/app/pose_router.py`) whenever replacing characters/props, shifting art styles, or stacking `SAM 3.1` `yuva420p` WebM Alpha layers (`G2`–`G5`) over a `G1` base render.

## 1. Clean-Plate Inpainting (`G1` Subject/Prop Removal)

- **Preferred Local Route — `Qwen-Image-Edit-2511` at `denoise = 1.0` directly on Raw Frame 0:**
  - Do **not** feed OpenCV Telea-blurred frames into `Qwen-Image-Edit-2511` at `denoise < 1.0` (partial denoising preserves Telea smudge silhouettes, while `denoise < 0.90` on raw frames leaves ghost remnants of high-contrast center subjects).
  - Run `build_qwen_keyframe_workflow(..., denoise=1.0)` directly on the **unedited raw Frame 0** (`FluxKontextMultiReferenceLatentMethod` `index_timestep_zero`), which achieves `~0.97+` edge alignment on unmasked background details while completely removing the target character or prop.
  - Propagate temporally across the shot via `MiniMax H3 FFP` and composite strictly inside the dilated + feathered `SAM 3.1` removal mask with CIELAB border-ring matching (`_match_lab_to_unmasked_ring`) so unmasked `G1` pixels remain razor-sharp.

## 2. Full-Frame Multi-Style Shifts (`full_frame`)

- **Sparse 2D / Line-Art Source Animation:**
  - Never feed sparse 2D ink lines directly into `FLUX.2 ReferenceLatent` for heavy 3D material restyles (e.g., Cyber-Mech VFX), as `FLUX.2` can drift background architecture (e.g., turning a wooden boat helm into a car cockpit, `edge_alignment ~ 0.34`).
  - **Anchor from the 3D-shaded `G1` base render** using **`Qwen-Image-Edit-2511` (`denoise = 0.84–0.88`)**, which preserves `~0.68+` edge alignment on props and character silhouettes while transforming surface materials completely.
  - Gate generated keyframes with `media.compute_edge_alignment_score >= 0.58` before running `MiniMax H3 FFP`.

## 3. Source Pose Extraction (`SDPose-OOD` vs `SAM3DBody`)

| Source Subject Type | Tool | Checkpoint | Critical Rule |
| :--- | :--- | :--- | :--- |
| **Cartoon / Anime / Mascot / Stylized Creature** | **`SDPose-OOD`** | `sdpose_wholebody_fp16.safetensors` | Extracts 134 wholebody + hand + face keypoints on non-human cartoons. **Always retarget limb proportions** before driving a human replacement (never feed raw cartoon limb ratios directly as human skeleton sticks). |
| **Live-Action / Realistic Human** | **`SAM3DBody`** | `sam_3d_body_dinov3_bf16.safetensors` | Pair with `SAM3_VideoTrack` to recover true 3D MHR meshes, 21-finger hand poses, surface normals/depth, and `.glb`/`.bvh` rigs. Also run post-render to verify 3D foot-plant & hand-grip coherence. |

## 4. Cast & Prop Replacement Architecture (`Track A` vs `Track B` vs `Track C`)

1. **Track B (Highest Quality for Cross-Proportion Swaps & Physical Prop Grip/Occlusion) — Headless Blender 3D IK + Holdout -> `Qwen-Edit-2511` -> `MiniMax H3 FFP`:**
   - **When to use:** Replacing a cartoon/differently-proportioned character with a realistic human (or vice versa), or whenever hands physically grip/turn a 3D prop (steering wheel, cockpit yoke, weapon, doorway).
   - **Workflow:**
     1. Calibrate camera & 3D prop ellipse (`world_to_camera_view`) in headless `blender --background --factory-startup --python ...`.
     2. Drive 2-bone analytical IK arms onto the moving 3D prop handles, ground boots on the floor plane with a soft contact shadow, and render Eevee RGBA (`~0.14s/frame`) with `ShaderNodeHoldout` on foreground prop geometry (`wheel_holdout`).
     3. Anchor Frame 0 *in-scene* with `Qwen-Image-Edit-2511` (`denoise=1.0`, `image1` = 3D blocked composite, `image2` = Character Vault Hero sheet) matching the scene's directional key light and film grain.
     4. Propagate temporally via `MiniMax H3 FFP` over the 48f+ 3D blocking composite, then extract `SAM 3.1` `yuva420p` WebM Alpha refined by Blender's 3D Z-holdout mask.
2. **Track A (Zero-3D-Dependency Fallback) — Python 2.5D Retargeted Mannequin -> `Wan 2.2 Fun VACE 14B` / `MiniMax H3 FFP`:**
   - **When to use:** Headless Blender is unavailable or the subject has no complex 3D prop wrap-around occlusion.
   - Prefer `MiniMax H3 FFP` over `Wan 2.2 VACE` when preserving subtle Frame-0 coat/beard micro-contrast is critical (`VACE` internal Canny conversion can slightly darken midtone fabric contrast after frame 8).
3. **Track C (Same-Silhouette Masked Structural Edit) — `MiniMax H3 FunControlNet Union 2.0` (`MiniMaxH3FunControlNetApply`):**
   - **When to use:** Same-proportion structural edits with `source_video` + `mask` + **dense** `control_video` (Canny or `SAM3DBody` surface normals/depth).
   - **Hard Guardrail:** **Never** pass sparse rainbow OpenPose stick figures on a black canvas as `control_video` to `MiniMaxH3FunControlNetApply`—sparse black-canvas sticks cause Frame-0 shadow crush and lower-leg dropout.

## 5. Stacked Prop & Garment Edits (`G3` / `G4` / `G5`)

- Always chain upper-track edits (`G3` headwear, `G4` interactive glowing props, `G5` garment-only style shifts) from the **locked in-scene Frame 0 & motion clip** of the lower cast track (`mask_source="composite"`):
  - This guarantees 1:1 fold alignment, zero body scale jump during hat swaps, and authentic interactive lighting (e.g., a `G4` glowing holographic prop casting cyan rim-light onto the `G3` character's beard and metallic arm).

## 5. Content-Aware Sub-Object & Garment Masking (`backend/app/object_masking.py`)

When restyling clothing, headwear, or attached sub-parts (`sam3_mask` with `mask_source="composite"`):
1. **Never rely on single-prompt raw `SAM 3.1` blobs or HSV color-key exclusions** (which leave Swiss-cheese holes over metallic joints and cut collars with unnatural bounding boxes).
2. **Positive Target − Semantic Occluders Algebra:** Track BOTH the positive garment (`"jacket, coat, parka, sleeve"`) AND negative foreground occluders (`"bionic mechanical arm"`, `"beard, face, hat, hand"`, `"trousers"`) via `SAM 3.1`, then combine with `object_masking.combine_target_and_occluder_mattes(...)`.
3. **CIELAB RGB-Guided Edge Snapping + Flow Stabilization:** Use `guided_filter_alpha(..., edge_mode="sharp")` against the composite RGB frame so edges snap to 1px fabric/armor seams, paired with `stabilize_alpha_temporally` to prevent boundary boil.
4. **1:1 Frame-Index Lock & Intrinsic Relighting:** Render garment beats across the exact matching frame indices (`0.0` frame offset), pre-tint the H3 motion guide strictly inside the refined garment mask so `MiniMax H3 FFP` never pulls hues back toward the old cloth color, and apply `apply_intrinsic_garment_lighting` to preserve 3D fold shading, occluder contact AO, and interactive scene rim-light.
