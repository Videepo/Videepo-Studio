---
title: Character Bible & Transformations
description: Enforcing multi-episode character consistency, multi-form style sheets, and 3-anchor transformation bridges.
---

One of the hardest problems in AI video-to-video production is keeping a recurring cast—especially characters with **multiple physical forms, outfits, or mechanical transformations**—consistent across hundreds of shots.

## Hierarchical World & Cast Bible

Videepo organizes references at the **Series** level (`Series → Character / Vehicle / Prop → Forms → Media Bank`) so multiple episodes share a single source of truth:

- **`Primary` & `Alternate (N)` Looks:** Every new entry starts with a **`Primary`** look, and additional variations automatically number as **`Alternate (1)`**, **`Alternate (2)`**, and so on—fully editable to any custom look name.
- **Source Bank vs. Target Style Bank:** Separate original CGI/animation crops (`source`) from restyled cinema turnarounds and hero portraits (`target`).
- **DINOv2 + HDBSCAN Sightings Triage:** Videepo automatically detects, embeds, and clusters character appearances across an episode so you can confirm cast tags in bulk inside the **Character Triage Modal**.
- **Series Style DNA Distillation:** Distill approved hero frames into a positive-only **Visual Style Profile** shared across `FLUX.2`, `LTX-2.3`, and `Wan 2.2`.

![Character Sheet Studio with Primary and Alternate (N) looks on Blender Studio Charge (CC-BY 4.0)](/media/demo-character-bible-studio.gif)

---

## Multi-Anchor Transformations & Reverse-Pass Locks

When a character transforms mid-shot (or when a cut must land cleanly on a specific outgoing pose):

1. **Dual-Anchor & 3-Anchor Choreography:** Bind Form A to the incoming keyframe (`frame 0`) and Form B to the outgoing keyframe (`frame -1`), optionally persisting mechanical transformation beats once on the character record so every future transformation shot inherits the choreography.
2. **Motion-Guided Bidirectional Bridges (`Wan 2.2 VACE` & `MiniMax H3`):** Combines locked start/end stylized anchors with source depth/Canny motion trajectories so the transformation follows exact camera and limb timing.
3. **Reverse-Pass (`Last-Frame Anchor`):** Available across `MiniMax H3`, `LTX-2.3`, the Right Inspector, and Director Chat—renders backward from a locked terminal frame and trims model padding before reversing back to forward playback.
