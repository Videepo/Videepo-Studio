"""
Transformation Beat Generator, Scheduled LoRA Weight Curves & Bounded Retry Engine (Phase 3).

Implements V4/V6/V7/V8/V16 transformation orchestration:
- Resolves Start Anchor, 3–5 Intermediate Beats, and End Anchor frame indices.
- Keeps Character Identity LoRA steady while ramping Transformation LoRA weights up
  through mid-transition beats and back down at target mode lock-in.
- Applies stage-calibrated drift thresholds (tight at anchors, looser on mid-beats)
  with bounded retries (`max_retries`, `retry_weight_delta`) and Decision-Model Triage escalation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


DEFAULT_TRANSFORM_CURVE = [0.10, 0.45, 0.75, 0.55, 0.15]


def compute_lora_weight_schedule(
    beat_count: int = 4,
    *,
    character_lora: str = "",
    character_weight: float = 0.85,
    transform_lora: str = "",
    transform_curve: Optional[List[float]] = None,
) -> List[Dict[str, Any]]:
    """
    Build per-stage LoRA stacks for:
      [start_anchor, beat_1, ..., beat_N, end_anchor]
    Character LoRA stays steady; Transformation LoRA follows the bell-shaped curve.
    """
    n_beats = max(3, min(5, int(beat_count)))
    total_stages = n_beats + 2  # start + beats + end

    curve = list(transform_curve or DEFAULT_TRANSFORM_CURVE)
    # Resample curve cleanly to `total_stages` points
    if len(curve) != total_stages:
        resampled: List[float] = []
        for i in range(total_stages):
            pos = i * (len(curve) - 1) / max(1, total_stages - 1)
            lo = int(pos)
            hi = min(len(curve) - 1, lo + 1)
            frac = pos - lo
            val = curve[lo] * (1.0 - frac) + curve[hi] * frac
            resampled.append(round(float(val), 3))
        curve = resampled

    stages: List[Dict[str, Any]] = []
    for idx in range(total_stages):
        if idx == 0:
            stage_name = "start_anchor"
            stage_kind = "anchor"
        elif idx == total_stages - 1:
            stage_name = "end_anchor"
            stage_kind = "anchor"
        else:
            stage_name = f"beat_{idx}"
            stage_kind = "beat"

        loras: List[Dict[str, Any]] = []
        if character_lora:
            loras.append({"lora_name": character_lora, "strength": round(float(character_weight), 3), "role": "character"})
        t_weight = round(float(max(0.0, min(1.2, curve[idx]))), 3)
        if transform_lora and t_weight > 0.01:
            loras.append({"lora_name": transform_lora, "strength": t_weight, "role": "transformation"})

        stages.append(
            {
                "stage_index": idx,
                "stage_name": stage_name,
                "stage_kind": stage_kind,
                "character_weight": round(float(character_weight), 3),
                "transform_weight": t_weight,
                "loras": loras,
            }
        )
    return stages


def build_transform_beat_plan(
    profile: Dict[str, Any],
    *,
    frame_count: int = 65,
) -> Dict[str, Any]:
    """
    Resolve a declarative `transform_profile` into a concrete per-beat ComfyUI execution plan
    with frame indices, beat prompts, scheduled LoRA stacks, and stage-calibrated drift gates.
    """
    loras_cfg = profile.get("loras") or {}
    beats_cfg = profile.get("beats") or {}
    val_cfg = profile.get("validation") or {}
    anchors_cfg = profile.get("anchors") or {}

    beat_count = max(3, min(5, int(beats_cfg.get("count") or 4)))
    beat_prompts = list(beats_cfg.get("prompts") or [])
    anchor_max_drift = float(val_cfg.get("anchor_max_drift", 0.15))
    beat_max_drift = float(val_cfg.get("beat_max_drift", 0.35))
    max_retries = int(val_cfg.get("max_retries", 2))
    retry_weight_delta = float(val_cfg.get("retry_weight_delta", -0.05))

    schedule = compute_lora_weight_schedule(
        beat_count=beat_count,
        character_lora=str(loras_cfg.get("character_lora") or ""),
        character_weight=float(loras_cfg.get("character_weight", 0.85)),
        transform_lora=str(loras_cfg.get("transform_lora") or ""),
        transform_curve=loras_cfg.get("transform_curve"),
    )

    total_stages = len(schedule)
    max_f = max(1, int(frame_count) - 1)
    planned_stages: List[Dict[str, Any]] = []

    for i, st in enumerate(schedule):
        fi = int(round(i * max_f / max(1, total_stages - 1)))
        is_anchor = st["stage_kind"] == "anchor"
        if st["stage_name"] == "start_anchor":
            prompt = f"Canonical start mode locked ({profile.get('direction', 'alternate_to_primary').split('_to_')[0]})"
            anchor_ref = anchors_cfg.get("start")
        elif st["stage_name"] == "end_anchor":
            parts = str(profile.get("direction", "alternate_to_primary")).split("_to_")
            prompt = f"Canonical target mode locked ({parts[-1]})"
            anchor_ref = anchors_cfg.get("end")
        else:
            b_idx = i - 1
            prompt = (
                beat_prompts[b_idx]
                if b_idx < len(beat_prompts)
                else f"Intermediate mechanical transformation stage {b_idx + 1} of {beat_count}"
            )
            anchor_ref = None

        planned_stages.append(
            {
                **st,
                "frame_index": fi,
                "prompt": prompt,
                "anchor_ref": anchor_ref,
                "max_drift": anchor_max_drift if is_anchor else beat_max_drift,
                "max_retries": max_retries,
                "retry_weight_delta": retry_weight_delta,
            }
        )

    return {
        "profile_id": profile.get("id"),
        "profile_name": profile.get("name"),
        "character_slug": profile.get("character_slug"),
        "direction": profile.get("direction", "alternate_to_primary"),
        "frame_count": frame_count,
        "beat_count": beat_count,
        "stages": planned_stages,
    }


def simulate_bounded_retry_gate(
    stage_plan: Dict[str, Any],
    observed_drifts: List[float],
    base_seed: int = 100,
) -> Dict[str, Any]:
    """
    Deterministic bounded-retry state machine (V8/V11):
    Evaluates a stage against `max_drift`, stepping seed and applying `retry_weight_delta`
    up to `max_retries` before escalating with full diagnostic metadata for Decision-Model Triage.
    """
    max_drift = float(stage_plan["max_drift"])
    max_retries = int(stage_plan.get("max_retries", 2))
    delta = float(stage_plan.get("retry_weight_delta", -0.05))
    cur_t_weight = float(stage_plan.get("transform_weight", 0.5))

    attempts: List[Dict[str, Any]] = []
    passed = False
    for attempt_idx in range(max_retries + 1):
        drift = float(observed_drifts[min(attempt_idx, len(observed_drifts) - 1)])
        seed = base_seed + attempt_idx * 17
        ok = drift <= max_drift
        attempts.append(
            {
                "attempt": attempt_idx,
                "seed": seed,
                "transform_weight": round(cur_t_weight, 3),
                "drift_score": round(drift, 4),
                "passed": ok,
            }
        )
        if ok:
            passed = True
            break
        cur_t_weight = max(0.0, round(cur_t_weight + delta, 3))

    return {
        "stage_name": stage_plan["stage_name"],
        "stage_kind": stage_plan["stage_kind"],
        "max_drift": max_drift,
        "passed": passed,
        "escalated": not passed,
        "retry_count": max(0, len(attempts) - 1),
        "final_drift": attempts[-1]["drift_score"],
        "final_transform_weight": attempts[-1]["transform_weight"],
        "attempts": attempts,
    }
