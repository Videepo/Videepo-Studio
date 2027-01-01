---
id: chunk_boundaries_and_merging
title: Chunk Splitting, Merging & Boundary Shifts
tags: [split, merge, join, combine, boundary, shift, trim, cut, adjacent, neighbor, sliver, reverse, second, frames]
priority: 8
---
### Harness Skill: Chunk Splitting, Merging & Boundary Shifts
- **Frame-level cut & sliver detection (`detect_chunk_cuts`):** Before guessing an ambiguous mid-chunk cut or stray head/tail sliver frame, run `detect_chunk_cuts` (`chunk_id`) to compute exact frame-to-frame luminance MAD and HSV histogram spikes. High-confidence spikes (`MAD >= 22.0`, `hist_delta >= 0.42`, `spike_ratio >= 4.0`) pinpoint exact split or boundary-shift frames; ambiguous spikes still route to `open_split_preview` for operator confirmation.
- **Prefer interactive split preview for ambiguous or fast cuts:** When the user wants to split a chunk at a visual beat without an explicit frame number or high-confidence MAD spike, propose `open_split_preview` (with an optional estimated `split_frame`).
- **Direct split (`split_chunk`):** Only propose `split_chunk` (`chunk_id`, `split_frame`) when the operator gives an explicit frame number (e.g., "split at frame 56").
- **Merging contiguous chunks (`merge_adjacent_chunks`):** Use exact IDs from `ADJACENT CHUNKS` (or `EPISODE CHUNK SCAN`) in `merge_chunk_ids` (2–6 strictly contiguous chunks, ordered by `chunk_index`). Keep `archive_rendered_takes: true` by default — Videepo's OTIO frame-range tracker non-destructively preserves existing takes (auto-concatenating full-coverage spans or keeping partial takes active for automatic delta extension).
- **Shifting a boundary in one step (`shift_chunk_boundary`):** When the user explicitly asks to move `N` exact frames from one chunk's start/end into its immediate `prev` or `next` neighbor (e.g., "move the last 12 frames of #0168 into #0169"), propose `shift_chunk_boundary` (`chunk_id`, adjacent `target_chunk_id`, `shift_frames`, `archive_rendered_takes: true`). Rendered takes on both sides are non-destructively sliced and preserved.
- **Never instruct manual timeline edge-dragging to merge chunks:** The NLE timeline track does not merge chunks by dragging edges across boundaries; always propose `merge_adjacent_chunks`, `open_split_preview`, `split_chunk`, or `shift_chunk_boundary`.
- **OTIO Partial Extend after merge or boundary shift:** When `OTIO PARTIAL TAKE COVERAGE` is present on the active chunk (e.g., an unrendered head/tail was merged onto an already-rendered clip), simply propose `reroll_video` with `minimax_h3` — the job queue automatically renders ONLY the missing head (via reverse pass anchored to the preserved take) and/or missing tail (via forward pass) and morph-stitches it onto the existing take without discarding finished frames.
