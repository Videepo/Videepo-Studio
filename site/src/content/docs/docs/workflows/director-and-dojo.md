---
title: VLM Director, Dojo & Campaigns
description: Automating visual critique, parameter benchmarking, and overnight episode rendering in Videepo Studio.
---

## Integrated VLM Director Chat

Located in the Right Inspector, **Director Chat** is grounded directly in your active chunk's source clip strip, rendered take strip, and bound Character Style Sheets:

- **Local-First Inference:** Runs against local `Qwen3-VL 32B` with lazy wake when ComfyUI is idle, or spills over automatically to configured Frontier vision providers when VRAM is busy.
- **Episode-Wide Scanning:** Ask the Director to scan an entire episode for specific action beats, framing issues, or transformation cuts and jump straight to candidate cards in one click.
- **Dependency-Gated Action Chains (`Run Chain`):** The Director proposes concrete, inspectable action cards (e.g., *Adjust Keyframe Offset → Queue Stylized Keyframe → Queue Reverse-Pass Video → Extract G2 Alpha Layer*) and executes them sequentially as upstream jobs succeed.

---

## Calibration Dojo

Before committing 200 chunks to an overnight batch, open **Dojo** from the top bar:

- Select 2–4 representative hero shots (close-up dialogue, wide action, transformation).
- Sweep engines, LoRA stacks, guidance scales, and Canny/control weights automatically.
- Compare synchronized playback alongside calibrated VLM rubric scores (**Character Identity**, **Artifact-Free**, **Temporal Stability**) and promote the winning preset to your project defaults.

---

## Overnight Autonomous Campaigns & Series Playbook

- **Server-Side Campaign Runner:** Continues running safely on the backend even if you close your browser tab, enforcing bounded retries and budget ceilings.
- **2-Stage Playbook Scout & Render Auditor:** Flags anatomical drift or lighting mismatches, applies learned fixes from your Git-friendly **Harness Skills** (`backend/app/director_skills/`) and private **Series Playbook** (`series_lessons`), and summarizes everything in a **Morning Report Banner**.
