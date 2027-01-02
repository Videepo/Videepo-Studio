"""Structured episode quality audit & quality-first per-shot routing for Director & Campaigns."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from . import db

ACTION_KEYWORDS = (
    "battle", "combat", "fight", "chase", "charge", "run", "fly", "flight",
    "shoot", "laser", "blast", "explod", "crash", "fire", "attack", "transform",
    "leap", "jump", "dodge", "speed", "slam", "smash", "impact", "pounce",
)

PROTECTED_VIDEO_MODELS = (
    "external_chatgpt",
    "external_vfx",
    "hybrid_v9_4anc",
    "astra_vfx",
    "derived_slice",
)


def recommend_h3_quality_lora(
    scene_type: Optional[str],
    motion_intensity: Optional[str],
    scene_description: Optional[str] = "",
) -> Tuple[str, float]:
    """
    Quality-first MiniMax H3 single-slot quality LoRA routing (never stacks >1 quality LoRA):
      - High motion / vehicles & ships / action keywords -> motion_combat @ 0.40
      - Environments & space VFX -> cinematic_v1 @ 0.45
      - Dialogue / close-ups / moderate character shots -> none (cleanest identity lock)
    """
    st = str(scene_type or "").strip().lower()
    mot = str(motion_intensity or "").strip().lower()
    desc = str(scene_description or "").strip().lower()
    if mot == "high" or st == "vehicle_or_ship" or any(w in desc for w in ACTION_KEYWORDS):
        return "motion_combat", 0.40
    if st in ("empty_environment", "space_or_fx", "establishing_wide"):
        return "cinematic_v1", 0.45
    return "none", 0.45


def audit_episode_quality(conn, project_id: str, max_candidates: int = 30) -> Dict[str, Any]:
    """
    Return a deterministic, structured quality & completion audit for a project:
      - Exact completion & active model breakdown
      - Unrendered chunk queues split into missing_kf_non_chain, ready_to_render, chain_pending
      - Ranked upgrade candidates: critical/warning drift markers, legacy wan22_vace/ltx23,
        non-Frontier keyframes, and untagged character shots.
    """
    proj = conn.execute("SELECT id, name, default_video_model, default_image_model FROM projects WHERE id = ?", (project_id,)).fetchone()
    if not proj:
        raise KeyError(f"Project not found: {project_id}")

    all_chunks = [
        dict(r)
        for r in conn.execute(
            """
            SELECT
                c.id, c.chunk_index, c.scene_index, c.original_frame_count,
                c.processing_policy, c.continuity_mode, c.direct_override_asset_id,
                c.video_model_override, c.image_model_override,
                (SELECT kt.id FROM keyframe_takes kt WHERE kt.chunk_id = c.id AND kt.is_active = 1 ORDER BY kt.version DESC LIMIT 1) AS active_kf_id,
                (SELECT kt.model_id FROM keyframe_takes kt WHERE kt.chunk_id = c.id AND kt.is_active = 1 ORDER BY kt.version DESC LIMIT 1) AS active_kf_model,
                (SELECT vt.id FROM video_takes vt WHERE vt.chunk_id = c.id AND vt.is_active = 1 ORDER BY vt.version DESC LIMIT 1) AS active_vid_id,
                (SELECT vt.model_id FROM video_takes vt WHERE vt.chunk_id = c.id AND vt.is_active = 1 ORDER BY vt.version DESC LIMIT 1) AS active_vid_model,
                (SELECT COUNT(*) FROM chunk_character_forms ccf WHERE ccf.chunk_id = c.id) AS char_form_count,
                ca.scene_type, ca.motion_intensity, ca.scene_description
            FROM chunks c
            LEFT JOIN chunk_analyses ca ON ca.chunk_id = c.id
            WHERE c.project_id = ?
            ORDER BY c.chunk_index ASC
            """,
            (project_id,),
        ).fetchall()
    ]

    total_chunks = len(all_chunks)
    render_chunks = [c for c in all_chunks if (c.get("processing_policy") or "render") == "render"]
    passthrough_chunks = total_chunks - len(render_chunks)
    with_kf = sum(1 for c in render_chunks if c.get("active_kf_id"))
    with_vid = sum(1 for c in render_chunks if c.get("active_vid_id"))

    model_breakdown: Dict[str, int] = {}
    for c in render_chunks:
        vm = c.get("active_vid_model")
        if vm:
            model_breakdown[vm] = model_breakdown.get(vm, 0) + 1

    # Unrendered queues
    missing_kf_non_chain: List[Dict[str, Any]] = []
    ready_to_render: List[Dict[str, Any]] = []
    chain_pending: List[Dict[str, Any]] = []

    for c in render_chunks:
        if c.get("active_vid_id"):
            continue
        ql, qs = recommend_h3_quality_lora(c.get("scene_type"), c.get("motion_intensity"), c.get("scene_description"))
        item = {
            "chunk_id": c["id"],
            "chunk_index": int(c["chunk_index"]),
            "scene_index": int(c["scene_index"]),
            "frames": int(c.get("original_frame_count") or 0),
            "continuity_mode": c.get("continuity_mode") or "chain",
            "has_kf": bool(c.get("active_kf_id")),
            "recommended_quality_lora": ql,
            "recommended_quality_strength": qs,
        }
        if c.get("active_kf_id"):
            ready_to_render.append(item)
        elif (c.get("continuity_mode") or "chain") == "chain" and int(c["chunk_index"]) > 0:
            chain_pending.append(item)
        else:
            missing_kf_non_chain.append(item)

    # Open drift markers joined to live chunks
    drift_rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT dm.chunk_id, dm.severity, dm.drift_score, dm.failure_pattern, dm.diagnosis
            FROM drift_markers dm
            WHERE dm.project_id = ? AND dm.status = 'open'
            ORDER BY CASE dm.severity WHEN 'critical' THEN 0 WHEN 'high' THEN 1 ELSE 2 END, dm.drift_score DESC
            """,
            (project_id,),
        ).fetchall()
    ]
    drift_by_cid: Dict[str, Dict[str, Any]] = {}
    for dr in drift_rows:
        cid = str(dr["chunk_id"])
        if cid not in drift_by_cid:
            drift_by_cid[cid] = dr

    critical_drift: List[Dict[str, Any]] = []
    legacy_wan: List[Dict[str, Any]] = []
    legacy_ltx: List[Dict[str, Any]] = []
    non_frontier_kfs: List[Dict[str, Any]] = []
    untagged_char_shots: List[Dict[str, Any]] = []

    for c in render_chunks:
        cid = c["id"]
        vm = str(c.get("active_vid_model") or "")
        kfm = str(c.get("active_kf_model") or "")
        protected = vm in PROTECTED_VIDEO_MODELS
        has_ovr = bool(c.get("direct_override_asset_id")) or kfm == "direct_override"
        entry_base = {
            "chunk_id": cid,
            "chunk_index": int(c["chunk_index"]),
            "scene_index": int(c["scene_index"]),
            "frames": int(c.get("original_frame_count") or 0),
            "video_model": vm or None,
            "kf_model": kfm or None,
            "has_direct_override": has_ovr,
            "char_form_count": int(c.get("char_form_count") or 0),
            "scene_type": c.get("scene_type") or "",
        }

        if cid in drift_by_cid and not protected:
            dm = drift_by_cid[cid]
            if dm["severity"] in ("critical", "high"):
                critical_drift.append(
                    {
                        **entry_base,
                        "severity": dm["severity"],
                        "drift_score": round(float(dm.get("drift_score") or 0.0), 3),
                        "failure_pattern": dm.get("failure_pattern") or "unknown",
                        "diagnosis": str(dm.get("diagnosis") or "")[:120],
                    }
                )

        if vm == "wan22_vace":
            legacy_wan.append(entry_base)
        elif vm == "ltx23":
            legacy_ltx.append(entry_base)

        if kfm and kfm not in ("gemini-nano-banana-3", "frontier_nano_banana", "direct_override") and not protected:
            non_frontier_kfs.append(entry_base)

        if (c.get("scene_type") or "") == "character_shot" and int(c.get("char_form_count") or 0) == 0:
            untagged_char_shots.append(entry_base)

    critical_drift.sort(key=lambda x: x["drift_score"], reverse=True)
    legacy_ltx.sort(key=lambda x: (x["char_form_count"], -x["frames"]), reverse=True)

    return {
        "project_id": project_id,
        "project_name": proj["name"],
        "summary": {
            "total_chunks": total_chunks,
            "render_policy_chunks": len(render_chunks),
            "passthrough_chunks": passthrough_chunks,
            "with_keyframe": with_kf,
            "with_video": with_vid,
            "unrendered_total": len(missing_kf_non_chain) + len(ready_to_render) + len(chain_pending),
            "missing_kf_non_chain_count": len(missing_kf_non_chain),
            "ready_to_render_count": len(ready_to_render),
            "chain_pending_count": len(chain_pending),
            "critical_drift_count": len(critical_drift),
            "legacy_wan22_count": len(legacy_wan),
            "legacy_ltx23_count": len(legacy_ltx),
            "non_frontier_kf_count": len(non_frontier_kfs),
            "untagged_character_shot_count": len(untagged_char_shots),
            "model_breakdown": dict(sorted(model_breakdown.items(), key=lambda kv: kv[1], reverse=True)),
        },
        "unrendered": {
            "missing_kf_non_chain": missing_kf_non_chain[:max_candidates],
            "ready_to_render": ready_to_render[:max_candidates],
            "chain_pending": chain_pending[:max_candidates],
        },
        "upgrade_candidates": {
            "critical_drift": critical_drift[:max_candidates],
            "legacy_wan22_vace": legacy_wan[:max_candidates],
            "legacy_ltx23": legacy_ltx[:max_candidates],
            "non_frontier_kfs": non_frontier_kfs[:max_candidates],
            "untagged_character_shots": untagged_char_shots[:max_candidates],
        },
    }


def format_audit_for_director(audit: Dict[str, Any]) -> str:
    s = audit["summary"]
    mb = ", ".join(f"{k}={v}" for k, v in (s.get("model_breakdown") or {}).items()) or "none"
    lines = [
        f"EPISODE QUALITY AUDIT ({audit['project_name']}):",
        f"- Completion: {s['with_video']}/{s['render_policy_chunks']} render chunks rendered "
        f"({s['passthrough_chunks']} passthrough) | {s['with_keyframe']} with active KF | "
        f"{s['unrendered_total']} unrendered ({s['ready_to_render_count']} ready, "
        f"{s['missing_kf_non_chain_count']} missing KF, {s['chain_pending_count']} chain-pending)",
        f"- Active Video Models: {mb}",
        f"- Upgrade Pool: {s['critical_drift_count']} critical drift | {s['legacy_wan22_count']} wan22_vace | "
        f"{s['legacy_ltx23_count']} ltx23 | {s['non_frontier_kf_count']} non-Frontier KFs | "
        f"{s['untagged_character_shot_count']} untagged character shots",
    ]
    crit = (audit.get("upgrade_candidates") or {}).get("critical_drift") or []
    if crit:
        top_c = ", ".join(
            f"#{c['chunk_index']:04d}(id={c['chunk_id']},v={c['video_model']},kf={c['kf_model']},drift={c['drift_score']})"
            for c in crit[:8]
        )
        lines.append(f"- Top Critical Drift: {top_c}")
    wan = (audit.get("upgrade_candidates") or {}).get("legacy_wan22_vace") or []
    if wan:
        top_w = ", ".join(f"#{c['chunk_index']:04d}(id={c['chunk_id']},{c['frames']}f)" for c in wan[:6])
        lines.append(f"- Legacy Wan 2.2 VACE: {top_w}")
    unr = audit.get("unrendered") or {}
    miss = unr.get("missing_kf_non_chain") or []
    if miss:
        lines.append(
            "- Missing Keyframes (non-chain): "
            + ", ".join(f"#{c['chunk_index']:04d}(id={c['chunk_id']})" for c in miss[:10])
        )
    return "\n".join(lines)
