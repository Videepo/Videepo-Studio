from __future__ import annotations

from typing import Any, Dict, List, Optional


ARCHETYPE_LABELS: Dict[str, str] = {
    "target_redesign_closeup": "Redesign Close-Up",
    "dialogue_closeup": "Dialogue Close-Up",
    "same_scene_chain": "Same-Scene Chain",
    "static_character": "Static Character",
    "multi_char_hero": "Multi-Char Hero",
    "establishing_env": "Establishing / Env",
    "standard": "Standard Shot",
}


def classify_chunk_archetype(
    chunk: Dict[str, Any],
    analysis: Optional[Dict[str, Any]] = None,
    forms_meta: Optional[List[Dict[str, Any]]] = None,
    prev_chunk_same_scene: bool = False,
) -> Dict[str, Any]:
    """
    Deterministic Shot-Archetype Auto-Router & Difficulty Triage Classifier.

    Returns:
        {
            "archetype": str,
            "label": str,
            "difficulty": "easy" | "medium" | "hard",
            "recommend_static_bg_lock": bool,
            "recommend_frontier_kf": bool,
            "recommend_hq_stage1": bool,
            "recommend_same_scene_chain": bool,
            "reasons": [str, ...],
        }
    """
    an = analysis or {}
    forms = forms_meta or []
    scene_type = str(an.get("scene_type") or "").strip().lower()
    camera_motion = str(an.get("camera_motion") or "").strip().lower()
    motion_intensity = str(an.get("motion_intensity") or "").strip().lower()
    scene_desc = str(an.get("scene_description") or "").lower()
    dialogue_segs = chunk.get("dialogue_segments") or []
    has_dialogue = bool(dialogue_segs) or bool((chunk.get("dialogue_text") or "").strip())

    form_count = len(forms)
    has_redesign = any(str(f.get("geometry_mode") or "silhouette_lock") == "target_redesign" for f in forms)

    # Detect close-up from recommended_sheets detected_angle or scene_description
    recs = an.get("recommended_sheets") or []
    detected_angles = [
        str(r.get("detected_angle") or "").strip().lower()
        for r in recs
        if isinstance(r, dict) and r.get("status") != "dismissed"
    ]
    is_closeup = (
        any(a in ("closeup", "front") for a in detected_angles)
        or "close-up" in scene_desc
        or "closeup" in scene_desc
        or "macro" in scene_desc
    )
    has_fx_keywords = any(
        w in scene_desc
        for w in ("beam", "laser", "plasma", "explosion", "lightning", "scanning", "transform", "fireball")
    )

    reasons: List[str] = []
    recommend_static_bg_lock = camera_motion == "static_locked" and scene_type == "character_shot" and not has_fx_keywords
    recommend_frontier_kf = False
    recommend_hq_stage1 = False
    recommend_same_scene_chain = bool(
        prev_chunk_same_scene and str(chunk.get("continuity_mode") or "chain") == "chain"
    )

    # Primary archetype priority
    if has_redesign and is_closeup:
        archetype = "target_redesign_closeup"
        recommend_frontier_kf = True
        recommend_hq_stage1 = True
        reasons.append("Target Sheet Redesign close-up → Frontier KF + softened video Canny")
    elif form_count >= 3:
        archetype = "multi_char_hero"
        recommend_frontier_kf = True
        recommend_hq_stage1 = True
        reasons.append(f"{form_count} characters in frame → Frontier KF recommended")
    elif has_dialogue and scene_type == "character_shot":
        archetype = "dialogue_closeup"
        recommend_hq_stage1 = True
        reasons.append("Dialogue character shot → 48 kHz audio lip-sync + 640×512 HQ Stage-1")
    elif recommend_same_scene_chain:
        archetype = "same_scene_chain"
        reasons.append("Shares scene_index with previous chunk → auto-chain last rendered frame")
    elif recommend_static_bg_lock:
        archetype = "static_character"
        reasons.append("Locked-off camera character shot → eligible for Static Background Plate Lock")
    elif scene_type in ("empty_environment", "establishing", "space_or_fx"):
        archetype = "establishing_env"
        reasons.append(f"Environment/FX shot ({scene_type})")
    else:
        archetype = "standard"

    if recommend_static_bg_lock and archetype != "static_character":
        reasons.append("Static camera → Static Background Plate Lock available")
    if recommend_same_scene_chain and archetype != "same_scene_chain":
        reasons.append("Same-scene continuation → will auto-chain from previous rendered clip")

    # Difficulty triage score for Phase 3 Auto-Pilot Easy Queue
    if form_count >= 3 or has_fx_keywords or (has_redesign and is_closeup):
        difficulty = "hard"
    elif motion_intensity in ("high", "intense") or form_count == 2 or scene_type == "space_or_fx":
        difficulty = "medium"
    else:
        difficulty = "easy"

    return {
        "archetype": archetype,
        "label": ARCHETYPE_LABELS.get(archetype, "Standard Shot"),
        "difficulty": difficulty,
        "recommend_static_bg_lock": recommend_static_bg_lock,
        "recommend_frontier_kf": recommend_frontier_kf,
        "recommend_hq_stage1": recommend_hq_stage1,
        "recommend_same_scene_chain": recommend_same_scene_chain,
        "reasons": reasons,
    }
