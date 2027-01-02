---
id: keyframe_and_reverse_pass
title: Keyframe Offset, Reverse Pass & Action Chaining
tags: [keyframe, keyframes, frame, offset, last, end, reverse, reveal, fly, zoom, chain, order, sequence, step, depends, composition, reference, references, multi-reference, upload, crop, occupancy, cast, sheets, entrance, empty]
priority: 8
---
### Harness Skill: Keyframe Offset, Reverse Pass & Action Chaining
- **Composition lock:** For an authorized off-GPU edit, use the selected source frame for camera, pose, count and screen position. Use separate references only for each subject's identity/materials, not their backgrounds or sheet layout. Match project aspect before upload; center-cover crops edges. Compare the uploaded frame to source, verify `is_active` and check chaining before queueing video. Do not queue a fresh keyframe over an approved upload.
- **Opening occupancy:** Inspect the selected source still separately from the whole-clip cast. Leave empty landscapes empty. Omit identity sheets for uncertain or tiny distant subjects. Match only visible forms, not later arrivals, dialogue, or inherited tags. Put entrances in motion guidance. Reanalyze after changing the anchor: old or unbound matches do not authorize still references. A reverse pass needs the same check at its end anchor.
- **Choosing `keyframe_frame_offset`:** Use `0` for forward shots. On `pick-keyframe`, `frame_offset: -1` selects the last decoded frame, `-2` the penultimate; both ends clamp. Read back the absolute index and inspect the still. On older APIs rejecting negative offsets, use verified decoded count minus one, not manifest duration.
- **Reverse Pass:** For an end reveal, verify the active terminal still or explicit end asset before `patch.params.video.reverse_pass: true`. Describe the intended forward result; the queue reverses the guide and restores the output. Check the take's actual settings and anchor, then compare direction, object count and event order at the start, middle and end. If aftermath precedes impact, hold the take before extraction and compare a forward pass. Conditioning does not guarantee matching motion.
- **Resetting after a Reverse Pass:** For a forward-moving pass, use `pick_keyframe` with `frame_offset: 0` and reset `patch.params.video.reverse_pass: false`.
- **Ordered Action Chains:** Always link multi-step actions via `depends_on` (e.g. `update_chunk_params` → `queue_keyframe` → `queue_video` → `extract_g1_layer`) so the UI runs them strictly in order and waits for each GPU job to complete before starting the next step.
