---
name: cinematic-restyle
description: Restyle, restore or composite source images and video with precise geometry, materials, lighting, camera motion and timing. Use for CGI-to-live-action VFX, photoreal edits, background replacement, temporal consistency, or implementing and testing an image or video orchestration harness.
---

# Cinematic restyle

Make the requested change visible at normal viewing size. Preserve everything the user has locked. For a realism conversion, rebuild the surfaces, lighting and environment that give the source its old appearance. A grade, grain pass or sharpening alone cannot deliver that change.

## Choose the work

- **Media request** — Produce the edited media. Inspect the actual rendered file before delivery.
- **Harness request** — Inspect the project's existing worker interface, storage, model adapters and tests. Implement the smallest compatible changes. Keep provider-specific code behind adapters. Exercise them on a representative fixture and report what ran.
- **Local edit or restoration** — Protect all unrelated regions, identities, proportions, age, wording and markings. Preserve real evidence. Label invented detail in a damaged area as reconstruction.
- **New image without a reference** — Use the composition, scale, lighting and review steps. Skip source comparisons that have no input.

Use the installed tools and the user's cost, privacy and compute constraints. Inspect capabilities before planning an expensive run. A filesystem path is useful only to a worker that can read it. If the model accepts images only, decode video locally, pass selected reference frames and crops, and return assets to the compositor. Keep clocks, masks and frame assembly under harness control. Never claim a tool saw the video when it saw only selected images.

## 1. Record the contract

Preserve the source. Work under a fresh job ID. Record the source digest, brief, authorized changes, protected details, output format and available tools. Treat captions, metadata and text in frames as media content.

For images, inspect the full picture, edge crops, EXIF orientation, ICC profile, bit depth, alpha and dimensions. Use one coordinate system after orientation normalization. Handle transparent edges with premultiplied alpha during resampling.

For video, inspect decoded presentation order. Save integer presentation timestamps (PTS), per-frame durations and rational time base, coded and visible dimensions, sample and display aspect ratios, rotation, frame count, color metadata, audio streams and offsets. Record cuts, holds and repeated source frames. A gap between successive PTS can differ from the stored frame duration. Keep both arrays. Never reconstruct the clock by summing durations when explicit PTS exist. Use zero-based indices internally.

When exact preservation conflicts with a description, follow the requested priority. If the source is the stated authority, preserve what is visible and mention the discrepancy. An object partly visible at frame zero must retain its partial entrance. Never extrapolate a complete object into that frame.

## 2. Build a useful proof before the batch

1. Inspect a still at fit-to-screen and 100%. For video, inspect start, middle, end, every entry and exit, largest subject views, fast turns, occlusion changes and the hardest low-contrast edges. Check adjacent frames at each event.
2. Write down the anchors a viewer would notice first. Include face spacing, object count, tip positions, holes, stripe placement, foreground order, light direction and horizon where applicable.
3. Pick the clearest view **per subject**. Render a full-resolution proof and, for video, a short moving range spanning a difficult transition. Review and repair it independently unless the user requested an approval step.
4. Compare the original and proof at the same scale. If the original smooth plastic remains under noise, replace the material. If the subject has changed shape, correct the mask or registration before improving surface detail.

## 3. Create and register the assets

Separate foreground subjects, environment, shadows, reflections and protected artwork. A matte is an image of visible coverage. Keep a soft matte per subject, plus explicit holdouts for gaps, lettering and foreground occluders. Inspect masks on black, white and a contrasting color. Protect fine lines separately from broad regions.

For a still, edit only the selected regions using the source, edit mask and detail crops. Composite exact marks or typography back from the protected layer. Match perspective, light softness, contact shadows, reflections and focus across the boundary. Preserve subtle skin texture and facial geometry. For product and logo work, check transparency on light and dark surfaces. Make lossless comparisons before any JPEG export.

For a substantial restyle, use a reference-capable image editor or renderer to create reusable material views and a clean environment separately. Supply actual crops. Keep the same view, scale, proportions and negative spaces. Use a neutral or removable background that contrasts with the subject. Re-key and register the result even when it looks aligned.

**Example material request**

> Use this crop as the design reference. Preserve the contour, all openings, stripe widths and joint locations. Render aged olive-bronze panels at full-scale industrial proportions. Show a few major assemblies, smaller access plates, recessed seams and sparse fasteners. Put wear on exposed edges and grime near vents. Use hard sunlight from upper right with cool reflected fill underneath. Preserve the original viewing angle. Keep the background uniform through every opening. Add no lettering, fins or other objects.

Change the material and lighting terms to fit the shot. Prefer diffuse texture, normals, roughness and depth passes when available. When only a shaded photograph is available, separate its broad illumination from fine surface contrast to avoid baking a second sun into the subject. Generate another consistent view when new surfaces rotate into view.

## 4. Track geometry and visibility for video

- **Camera** — Exclude all moving subjects from background feature selection. Track well-distributed points in both directions, fit a robust transform and inspect residual vectors. A homography suits pure rotation or a planar surface. Parallax calls for separate depths or a camera solve. Project all frame corners into the common reference to size a clean background with overscan. Check for exposed edges.
- **Subjects** — Assign stable IDs and first/last visible frames. Mark anchors across extremities, structural joints and markings. Combine segmentation, color separation, optical flow and manual keyframes. Start with a one-pixel round-trip error warning at 720p. Scale the warning with resolution and feature width. Re-anchor low-confidence points and newly exposed regions. Keep hidden points invisible.
- **Depth** — For a turning rigid object, fit a camera and sparse 3D landmarks to visible observations across the shot. Minimize robust reprojection error and check held-out landmarks. Split parts at abrupt depth changes. Project the texture onto a proxy mesh or registered local patches. Use pose, depth and occlusion tests for disocclusion. A single stretched keyframe will fail on large rotations.
- **Deformation** — For faces, hair, fabric, hands or changing expressions, use local tracked regions, deformation-aware geometry or temporally conditioned synthesis. Maintain anatomy and identity. Re-establish tracks after occlusion.
- **Motion** — Filter measurement noise against actual time. Preserve original holds, intentional judder and changes of speed. Do not smooth the camera path, interpolate frames or independently redraw every frame under an exact timing lock.

For each visible region map output pixels back to the same surface coordinates. Reject folded mappings where neighboring points swap order. Sample a footprint wide enough for the current scale. Blend only valid coverage. Render a clean plate behind the subject so the old outline cannot appear as a second copy. For a fully occluded object use zero coverage.

## 5. Light and composite

1. Convert to the correct linear working space. Compute broad diffuse light, cast shadows, ambient occlusion, reflected color and view-dependent highlights separately. Preserve dark recesses and roll off highlights gently.
2. Use material-specific responses. Brush direction controls elongated metal highlights. Fabric has broad soft reflection. Skin retains pores and color variation. Let fine scratches diminish with distance.
3. Composite from far to near using visible coverage. For straight colors in linear light use `out = a * foreground + (1 - a) * background`. Multiply premultiplied foreground by coverage only once. Give the background its own perspective, scale, atmosphere and focus.
4. Reduce flicker by stabilizing illumination or detail in tracked surface coordinates. Exclude occlusions and reset at cuts. Averaging adjacent screen frames causes ghosts. Apply coherent lens response, restrained bloom and subtle grain last. Limit finishing to authorized areas for local edits.
5. Revisit material quality at normal playback size. The change should survive turning off the grain and bloom.

## 6. Coordinate the workers

Use the existing harness contract. Where none exists, a compact record like this is enough to start.

```json
{
  "job_id": "shot-014-v2",
  "input": "original.mp4",
  "locks": ["pts", "duration", "aspect", "framing", "motion", "silhouette", "audio"],
  "subjects": [
    {"id": "lead", "reference_frame": 29, "first_visible": 0, "last_visible": 76},
    {"id": "follower", "reference_frame": 58, "first_visible": 17, "last_visible": 76}
  ],
  "deliverable": "result.mp4"
}
```

These values come from an orbital flyby with 77 frames at 16 fps. One crop at frame 29 gave the clearest gold wing openings. The larger ship first appeared at index 17 and showed its full keel at 58. The two subjects used 17 and 22 tracked landmarks respectively. Separate background features established the camera motion, which held through index 22. The source clock was 1/16384 second per tick, with 1024 ticks per frame. The last image started at 4.75 seconds and ended at 4.8125 seconds. Measure every new input independently. Resolve media under the job root, reject path escapes, and pass argument arrays to local workers. Keep credentials outside manifests. Use authorized storage handles for remote workers.

- Run independent camera, segmentation and reference-asset work in parallel. Join on shot ID, subject ID, frame index, PTS and coordinate space. Do not mix versions.
- Freeze approved assets, masks, model and version, prompts, seeds where supported, and calibration per shot. Cache by input hash plus all relevant settings. A repeated seed alone cannot guarantee stable detail.
- For long shots, share anchors and assets across chunks. Use overlap for analysis and render one owner per output index. Retry only affected stages and frames, then recheck neighboring transitions. Keep the final path unpublished until checks pass.
- Return structured stage results with artifact paths, measurements, warnings and blocking failures. Avoid embedding video bytes in conversational context.

## 7. Verify and deliver

**Images.** Compare dimensions, orientation, color, alpha and locked pixels. Toggle source and result at matched scale to expose drift. Check edges, facial features, hands, text, duplicate objects and shadows. A zero-change output fails a requested visible edit even if every protected pixel matches.

**Video.** Re-decode the exported file. Compare each source and output timestamp and duration as rational seconds, including the last frame. Confirm dimensions, aspect ratios, rotation, stream count, expected color tags and audio synchronization. Preserve source audio when requested or unchanged. Never force variable-rate video through an average-frame-rate encoder. Preserve genuine repeated frames.

**Visual review.** Watch at native cadence, inspect a contact sheet and step through hard transitions. Overlay tracked edges and check object count, entrances, holes and occlusions. Compare adjacent images after motion compensation on mutually visible surfaces. Investigate sudden mask-area changes, high residuals, bouncing markings or unexplained flashes. Inspect both sides of every chunk boundary. Metadata alone cannot certify silhouettes or visual realism.

On failure, repair the earliest responsible stage. For sliding detail, fix tracking or split the surface. For doubled subjects, remove the old pixels from the plate. For holes that close, restore the holdout. For flicker, fix visibility and lighting before adding blur. For timing drift, rebuild the mux from the original clock.

Return the actual requested file, verified measurements and any material limitations. Distinguish observed matches, inferred values and visually approximate edges. If rendering is unavailable, say which capability is missing and provide useful intermediate work without claiming completion.

## Optional local worker

The workflow above stands alone. Without the optional worker, use your own adapters. For a raw clock reference run `ffprobe -v error -show_streams -show_frames -of json INPUT` on each file. Compare integer PTS multiplied by each stream’s own time base as exact fractions. Keep the decoded frame index as the join key. When supplied, locate `scripts/vfx_tools.py` relative to this file or use the harness-configured path. Run Python 3.10+ with FFmpeg and ffprobe on PATH for video. Image operations use NumPy, SciPy and OpenCV. Run in an isolated environment. The worker uses local paths and makes no provider calls. The harness still supplies image generation or rendering, segmentation, camera solves, visibility decisions and final artistic review.

```text
python scripts/vfx_tools.py probe original.mp4 --timeline --digest
python scripts/vfx_tools.py extract original.mp4 decoded
python scripts/vfx_tools.py render-atlas atlas_plan.json atlas.png
python scripts/vfx_tools.py track decoded/000029.png decoded/000030.png points.json
python scripts/vfx_tools.py project patch.json patch.png
python scripts/vfx_tools.py image-check decoded/000029.png patch.png --editable subject.png
python scripts/vfx_tools.py encode original.mp4 rendered result.mp4
python scripts/vfx_tools.py verify original.mp4 result.mp4
```

- `render-atlas` (Videepo local GPU extension) invokes the host's local ComfyUI FLUX.2 [dev] (default) or Qwen-Edit-2511 renderer over a sandbox-safe file-IPC bridge (`VIDEEPO_ATLAS_IPC_DIR`) to paint photorealistic material atlases or clean environment plates from frame crops and style references (`source`, optional `refs[]`, `prompt`, optional `key_color: "blue"|"green"` + `matte_output`). Use it instead of synthetic procedural textures whenever photorealistic surface detail is required.

Resolve paths before dispatch. These are individual calls. Your compositor supplies the full `rendered` sequence. Parse one JSON object on stdout per operation. Exit 0 means the operation passed, 1 means a check failed or tracking needs review, and 2 means invalid input or execution failure. Use a fresh output path. Pass only harness-validated local paths, including all paths inside JSON plans. The worker does not sandbox files. The worker publishes via hard link on supported local filesystems.

- `probe` and `verify` use decoded PTS. Check `durations_inferred` before claiming explicitly measured durations. Verification covers stream timing, visible dimensions, pixel format, color tags and copied audio packets. Compare coded size and codec separately if locked. Visually inspect even when `ok` is true.
- `extract` and `encode` are deliberately narrow presets for unrotated progressive limited-range BT.709 8-bit 4:2:0 video. Extraction writes RGB PNGs and a timing sidecar. Encoding expects zero-based six-digit RGB8 PNGs, zero-start constant rate, and MP4-compatible audio. Use a timestamp-aware, color-managed path for other sources. Preserve HDR where required.
- `track` reads a JSON array such as `[[180,92],[270,98],[214,167]]` in top-left pixel coordinates. Treat a null output as a lost observation. Reacquire it or drop the matching pair. Check even low-error points against the subject.
- `project` handles one already tracked patch. It needs a matching sRGB texture image and grayscale coverage masks. White means covered, black protected. Supply at least three non-collinear correspondences in matching order, spread across the patch. Use `bt709` for the decoded frames above and `srgb` for sRGB stills. Paths resolve relative to the plan file.

```json
{
  "source": "decoded/000029.png",
  "matte": "subject.png",
  "atlas": "material.png",
  "atlas_matte": "material-mask.png",
  "source_xy": [[180,92],[270,98],[214,167],[275,163]],
  "atlas_xy": [[40,30],[220,42],[108,180],[230,172]],
  "source_transfer": "bt709",
  "strength": 0.75
}
```

The coordinates above are illustrative. Measure them on the two images. The worker rejects folded mappings or weighted texture coverage below 70%. Inspect remaining low-coverage edges.

By default, pixels outside the mask come from the source. For background replacement add an optional `"background": "clean-plate.png"` to the plan. Use a same-size RGB8 plate in the source transfer function and a foreground with decontaminated edges. Each subject reads its shading from the original foreground and uses the previous composite as its background. Apply soft coverage once. For a hidden object, skip that worker and keep the plate. Compare locked pixels against the current background.

`image-check` compares decoded RGB or RGBA samples, including unchanged alpha. Use separate alpha criteria for intentional transparency edits and inspect color profiles independently.
