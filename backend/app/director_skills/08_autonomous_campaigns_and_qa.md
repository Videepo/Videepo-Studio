---
id: autonomous_campaigns_and_qa
title: Episode Quality Audits, Batch Routing, Dojo A/B & Overnight Campaigns
tags: [overnight, campaign, batch, audit, upgrade, drift, lora, dojo, frontier, score, unrendered, character, tag, missing, quality]
priority: 9
---
### Harness Skill: Episode Quality Audits, Batch Routing & Overnight Campaigns
- **Quality-first local defaults:** Videepo defaults to high-quality local rendering (`minimax_h3` with `LightX2V-Silver 8-step`, `shift_video=10.0`, `use_char_sheets=true`, and single-slot scene-aware quality LoRA routing: `motion_combat` @ `0.40` for action/ships, `cinematic_v1` @ `0.45` for environments/space, `none` for character close-ups). Only switch to `pika_flex` (6-step) when the operator explicitly requests speed mode.
- **Tag untagged characters before regenerating:** When a character shot has missing tags (`TAGGED_CHARACTER_FORMS: none` or missing a visible character), propose `assign_chunk_characters` with exact `form_ids` from `SERIES CHARACTER BIBLE FORMS` chained before `queue_keyframe` and `queue_video`.
- **Episode-wide batching:** Use `queue_batch_keyframes` (`batch_mode: 'all_ungenerated'`, `model_id: 'frontier_nano_banana'`) followed by `queue_batch_videos` (`batch_mode: 'all_unrendered'`, `model_id: 'minimax_h3'`, `auto_route_quality_lora: true`). `queue_batch_videos` automatically places `chain` chunks after their predecessors.
- **Dojo A/B + Frontier Score graduation gate:** Use `launch_dojo_ab` to benchmark installed/enabled local LoRAs on 1–3 representative chunks, then `graduate_dojo_winner` with `min_frontier_score: 7.5` and `min_margin: 0.5`. Only promote a challenger when its Frontier Score beats baseline by at least `+0.5` and reaches `>= 7.5/10`; otherwise preserve the safe current default.
- **Strict safety & isolation boundaries:** Never propose codebase edits, shell commands, Git/K3s actions, or external LoRA/model downloads. Never auto-retry `safety_refusal` errors or overwrite `external_*` / `derived_slice` / `direct_override` takes unless explicitly authorized by the operator.
