from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request

from .. import astra_client, db, media
from ..models import (
    AstraApplyEscalationRequest,
    AstraApplyFixRequest,
    AstraCharacterArchitectRequest,
    AstraDiagnoseOutputRequest,
    AstraDirectSceneRequest,
    AstraEscalateChunkRequest,
)
from .chunks import _hydrate_chunks, _resynthesize_chunk_analysis

router = APIRouter(prefix="/api/v1", tags=["astra"])


def _hydrate_report(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    out["payload"] = db.parse_json_col(out.pop("payload_json", "{}"), {})
    return out


@router.get("/projects/{project_id}/astra/reports")
async def list_astra_reports(
    project_id: str,
    chunk_id: Optional[str] = None,
    form_id: Optional[str] = None,
    report_type: Optional[str] = None,
    limit: int = 50,
):
    with db.db_conn() as conn:
        exists = conn.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="Project not found")
        sql = "SELECT * FROM astra_reports WHERE project_id = ?"
        params: List[Any] = [project_id]
        if chunk_id:
            sql += " AND chunk_id = ?"
            params.append(chunk_id)
        if form_id:
            sql += " AND form_id = ?"
            params.append(form_id)
        if report_type:
            sql += " AND report_type = ?"
            params.append(report_type)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, min(limit, 200)))
        rows = conn.execute(sql, params).fetchall()
        return [_hydrate_report(dict(r)) for r in rows]


@router.post("/projects/{project_id}/astra/escalate-chunk")
async def enqueue_astra_escalate_chunk(
    project_id: str,
    body: AstraEscalateChunkRequest,
    request: Request,
):
    health = await astra_client.check_astra_health()
    if not health.get("available"):
        raise HTTPException(status_code=400, detail=health.get("error") or "GPT-6.3 Astra (Codex CLI) not available")

    with db.db_conn() as conn:
        chunk = conn.execute(
            "SELECT id, chunk_index FROM chunks WHERE id = ? AND project_id = ?",
            (body.chunk_id, project_id),
        ).fetchone()
        if not chunk:
            raise HTTPException(status_code=404, detail="Chunk not found")
        cidx = int(chunk["chunk_index"])

    jm = request.app.state.job_manager
    job = await jm.enqueue_job(
        project_id=project_id,
        job_type="astra",
        model_id=astra_client.ASTRA_MODEL_ID,
        chunk_id=body.chunk_id,
        chunk_index=cidx,
        stage_label=f"Astra Escalate #{cidx:04d} (Audio+Video)",
        payload={
            "sub_type": "escalate_chunk",
            "chunk_id": body.chunk_id,
            "reasoning_effort": body.reasoning_effort,
            "apply_keyframe_offset": body.apply_keyframe_offset,
        },
    )
    return {"job": job}


@router.post("/projects/{project_id}/astra/direct-scene")
async def enqueue_astra_direct_scene(
    project_id: str,
    body: AstraDirectSceneRequest,
    request: Request,
):
    health = await astra_client.check_astra_health()
    if not health.get("available"):
        raise HTTPException(status_code=400, detail=health.get("error") or "GPT-6.3 Astra (Codex CLI) not available")

    with db.db_conn() as conn:
        if body.chunk_ids:
            ph = ",".join("?" for _ in body.chunk_ids)
            rows = conn.execute(
                f"SELECT id, chunk_index, scene_index FROM chunks WHERE project_id = ? AND id IN ({ph}) ORDER BY chunk_index ASC",
                [project_id] + body.chunk_ids,
            ).fetchall()
        elif body.scene_index is not None:
            rows = conn.execute(
                "SELECT id, chunk_index, scene_index FROM chunks WHERE project_id = ? AND scene_index = ? ORDER BY chunk_index ASC",
                (project_id, body.scene_index),
            ).fetchall()
        else:
            raise HTTPException(status_code=400, detail="Provide scene_index or chunk_ids")

    if not rows:
        raise HTTPException(status_code=404, detail="No matching chunks found for scene direction")

    # Enforce agreed subscription quota safety guardrail: max 8 chunks per Astra scene direction call
    if len(rows) > astra_client.MAX_SCENE_CHUNKS:
        raise HTTPException(
            status_code=400,
            detail=f"Astra Scene Director is capped at {astra_client.MAX_SCENE_CHUNKS} chunks per call to protect your subscription quota (selected {len(rows)}). Select ≤{astra_client.MAX_SCENE_CHUNKS} chunks and retry.",
        )

    chunk_ids = [r["id"] for r in rows]
    scene_idx = int(rows[0]["scene_index"])
    c_start = int(rows[0]["chunk_index"])
    c_end = int(rows[-1]["chunk_index"])

    jm = request.app.state.job_manager
    job = await jm.enqueue_job(
        project_id=project_id,
        job_type="astra",
        model_id=astra_client.ASTRA_MODEL_ID,
        chunk_id=chunk_ids[0],
        chunk_index=c_start,
        stage_label=f"Astra Scene Director S{scene_idx} (#{c_start:04d}–#{c_end:04d})",
        payload={
            "sub_type": "direct_scene",
            "scene_index": scene_idx,
            "chunk_ids": chunk_ids,
            "reasoning_effort": body.reasoning_effort,
            "apply_continuity_links": body.apply_continuity_links,
            "apply_keyframe_offsets": body.apply_keyframe_offsets,
        },
    )
    return {"job": job, "chunk_count": len(chunk_ids)}


@router.post("/projects/{project_id}/astra/diagnose-output")
async def enqueue_astra_diagnose_output(
    project_id: str,
    body: AstraDiagnoseOutputRequest,
    request: Request,
):
    health = await astra_client.check_astra_health()
    if not health.get("available"):
        raise HTTPException(status_code=400, detail=health.get("error") or "GPT-6.3 Astra (Codex CLI) not available")

    with db.db_conn() as conn:
        chunk = conn.execute(
            "SELECT id, chunk_index FROM chunks WHERE id = ? AND project_id = ?",
            (body.chunk_id, project_id),
        ).fetchone()
        if not chunk:
            raise HTTPException(status_code=404, detail="Chunk not found")
        if body.video_take_id:
            vtake = conn.execute(
                "SELECT id, file_path FROM video_takes WHERE id = ? AND chunk_id = ?",
                (body.video_take_id, body.chunk_id),
            ).fetchone()
        else:
            vtake = conn.execute(
                "SELECT id, file_path FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                (body.chunk_id,),
            ).fetchone()
        if not vtake or not Path(vtake["file_path"]).is_file():
            raise HTTPException(status_code=400, detail="Chunk has no rendered output clip to diagnose yet")
        cidx = int(chunk["chunk_index"])
        vtid = vtake["id"]

    jm = request.app.state.job_manager
    job = await jm.enqueue_job(
        project_id=project_id,
        job_type="astra",
        model_id=astra_client.ASTRA_MODEL_ID,
        chunk_id=body.chunk_id,
        chunk_index=cidx,
        stage_label=f"Astra Output QA #{cidx:04d}",
        payload={
            "sub_type": "diagnose_output",
            "chunk_id": body.chunk_id,
            "video_take_id": vtid,
            "reasoning_effort": body.reasoning_effort,
        },
    )
    return {"job": job}


@router.post("/projects/{project_id}/astra/apply-fix")
async def apply_astra_qa_fix(project_id: str, body: AstraApplyFixRequest, request: Request):
    """
    1-Click Apply Recommended Fix from a saved Astra Output QA report.
    Updates prompt/negative overrides, Canny thresholds, stage1_mode, color match,
    and/or source keyframe offset cleanly on the chunk.
    """
    with db.db_conn() as conn:
        rrow = conn.execute(
            "SELECT * FROM astra_reports WHERE id = ? AND project_id = ? AND report_type = 'output_qa'",
            (body.report_id, project_id),
        ).fetchone()
        if not rrow:
            raise HTTPException(status_code=404, detail="Astra Output QA report not found")
        report = _hydrate_report(dict(rrow))
        chunk_id = report.get("chunk_id")
        if not chunk_id:
            raise HTTPException(status_code=400, detail="Report has no associated chunk")

        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
        an = db.row_to_dict(conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone())
        if not proj or not chunk:
            raise HTTPException(status_code=404, detail="Project or chunk not found")

    fix = (report.get("payload") or {}).get("recommended_fix") or {}
    stage = body.apply_stage or fix.get("apply_stage") or "both"
    applied_changes: List[str] = []

    # Optional source keyframe offset adjustment
    suggested_kf = fix.get("suggested_keyframe_offset")
    if suggested_kf is not None and stage in ("keyframe", "both"):
        clip_str = (
            chunk.get("source_clip_raw_path")
            if chunk.get("source_clip_raw_path") and Path(chunk["source_clip_raw_path"]).is_file()
            else chunk.get("source_clip_av_path")
        )
        if clip_str and Path(clip_str).is_file():
            dst_png = Path(proj["work_dir"]) / "source_keyframes" / f"chunk_{int(chunk['chunk_index']):04d}_src.png"
            clamped, _ = await asyncio.to_thread(media.extract_specific_frame, Path(clip_str), int(suggested_kf), dst_png)
            with db.db_conn() as conn:
                conn.execute(
                    "UPDATE chunks SET source_keyframe_path = ?, keyframe_frame_offset = ? WHERE id = ?",
                    (str(dst_png), clamped, chunk_id),
                )
            applied_changes.append(f"Keyframe -> #{clamped}")

    with db.db_conn() as conn:
        chunk_params = db.parse_json_col(chunk.get("params_json"), {})
        vid_params = dict(chunk_params.get("video", {}))
        sets: List[str] = []
        vals: List[Any] = []

        if stage in ("keyframe", "both"):
            if body.auto_render and chunk.get("direct_override_asset_id"):
                sets.append("direct_override_asset_id = NULL")
                applied_changes.append("Unpinned direct override")
            sp_rep = (fix.get("suggested_style_prompt_replace") or "").strip()
            sp_add = (fix.get("suggested_style_prompt_append") or "").strip()
            sn_add = (fix.get("suggested_style_neg_append") or "").strip()
            if sp_rep:
                sets.append("style_prompt_override = ?")
                vals.append(sp_rep)
                applied_changes.append("Replaced Keyframe prompt (cleaned conflicts)")
            elif sp_add:
                base = (
                    chunk.get("style_prompt_override")
                    or (an.get("recommended_prompt") if an else None)
                    or proj.get("default_style_prompt")
                    or ""
                ).strip()
                if sp_add.lower() not in base.lower():
                    sets.append("style_prompt_override = ?")
                    vals.append(f"{base} {sp_add}".strip())
                    applied_changes.append("Updated Keyframe prompt")
            if sn_add:
                base_n = (
                    chunk.get("style_neg_override")
                    or (an.get("recommended_neg_prompt") if an else None)
                    or proj.get("default_style_neg")
                    or ""
                ).strip()
                if sn_add.lower() not in base_n.lower():
                    sets.append("style_neg_override = ?")
                    vals.append(f"{sn_add}, {base_n}".strip(", "))
                    applied_changes.append("Updated Keyframe negative")

        if stage in ("clip", "both"):
            vp_rep = (fix.get("suggested_video_prompt_replace") or "").strip()
            vp_add = (fix.get("suggested_video_prompt_append") or "").strip()
            vn_add = (fix.get("suggested_video_neg_append") or "").strip()
            if vp_rep:
                sets.append("video_prompt_override = ?")
                vals.append(vp_rep)
                applied_changes.append("Replaced Clip prompt (cleaned conflicts)")
            elif vp_add:
                base_v = (
                    chunk.get("video_prompt_override")
                    or (an.get("recommended_video_prompt") if an else None)
                    or proj.get("default_video_prompt")
                    or ""
                ).strip()
                if vp_add.lower() not in base_v.lower():
                    sets.append("video_prompt_override = ?")
                    vals.append(f"{base_v} {vp_add}".strip())
                    applied_changes.append("Updated Clip prompt")
            if vn_add:
                base_vn = (
                    chunk.get("video_neg_override")
                    or (an.get("recommended_video_neg_prompt") if an else None)
                    or proj.get("default_video_neg")
                    or ""
                ).strip()
                if vn_add.lower() not in base_vn.lower():
                    sets.append("video_neg_override = ?")
                    vals.append(f"{vn_add}, {base_vn}".strip(", "))
                    applied_changes.append("Updated Clip negative")

            if fix.get("suggested_canny_low") is not None:
                vid_params["canny_low"] = max(0.05, min(0.8, float(fix["suggested_canny_low"])))
                applied_changes.append(f"canny_low={vid_params['canny_low']:.2f}")
            if fix.get("suggested_canny_high") is not None:
                vid_params["canny_high"] = max(0.15, min(0.95, float(fix["suggested_canny_high"])))
                applied_changes.append(f"canny_high={vid_params['canny_high']:.2f}")
            if fix.get("suggested_stage1_mode") in ("dev", "distilled"):
                vid_params["stage1_mode"] = fix["suggested_stage1_mode"]
                applied_changes.append(f"mode={vid_params['stage1_mode']}")
            if fix.get("enable_color_match") is not None:
                sets.append("color_match_enabled = ?")
                vals.append(1 if fix["enable_color_match"] else 0)
                applied_changes.append(f"color_match={'on' if fix['enable_color_match'] else 'off'}")

        chunk_params["video"] = vid_params
        sets.append("params_json = ?")
        vals.append(json.dumps(chunk_params))

        if sets:
            vals.append(chunk_id)
            conn.execute(f"UPDATE chunks SET {', '.join(sets)} WHERE id = ?", vals)

        updated_chunk = _hydrate_chunks(project_id, conn, chunk_id)[0]

    queued_jobs: List[Dict[str, Any]] = []
    if body.auto_render:
        jm = request.app.state.job_manager
        batch_id = db.new_id("batch")
        cidx = int(updated_chunk["chunk_index"])
        kf_job_id: Optional[str] = None
        if stage in ("keyframe", "both"):
            kf_job = await jm.enqueue_job(
                project_id=project_id,
                batch_id=batch_id,
                job_type="keyframe",
                model_id=updated_chunk.get("image_model_override") or proj.get("default_image_model"),
                chunk_id=chunk_id,
                chunk_index=cidx,
                stage_label=f"Astra Fix KF #{cidx:04d}",
                payload={"force": True},
            )
            kf_job_id = kf_job["id"]
            queued_jobs.append(kf_job)
        if stage in ("clip", "both"):
            vid_payload: Dict[str, Any] = {"force": True}
            if kf_job_id:
                vid_payload["depends_on_job_id"] = kf_job_id
            vid_job = await jm.enqueue_job(
                project_id=project_id,
                batch_id=batch_id,
                job_type="video",
                model_id=updated_chunk.get("video_model_override") or proj.get("default_video_model"),
                chunk_id=chunk_id,
                chunk_index=cidx,
                stage_label=f"Astra Fix Clip #{cidx:04d}",
                payload=vid_payload,
            )
            queued_jobs.append(vid_job)

    return {"applied_changes": applied_changes, "chunk": updated_chunk, "jobs": queued_jobs}


@router.post("/projects/{project_id}/astra/apply-escalation-and-render")
async def apply_astra_escalation_and_render(
    project_id: str,
    body: AstraApplyEscalationRequest,
    request: Request,
):
    """
    1-Click Apply Astra Escalation Recommendations & Auto-Process Swimlane 3 (Keyframe -> Clip):
      1) Applies Astra's recommended source keyframe offset (if different & enabled)
      2) Enables grounded Keyframe + Clip prompts and clears stale manual overrides (if enabled)
      3) Re-synthesizes grounded prompts cleanly
      4) Enqueues sequential Swimlane 3 Keyframe -> Clip jobs (Clip depends on Keyframe completion)
    """
    with db.db_conn() as conn:
        rrow = conn.execute(
            "SELECT * FROM astra_reports WHERE id = ? AND project_id = ? AND report_type = 'chunk_escalation'",
            (body.report_id, project_id),
        ).fetchone()
        if not rrow:
            raise HTTPException(status_code=404, detail="Astra escalation report not found")
        report = _hydrate_report(dict(rrow))
        chunk_id = report.get("chunk_id")
        if not chunk_id:
            raise HTTPException(status_code=400, detail="Report has no associated chunk")

        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
        if not proj or not chunk:
            raise HTTPException(status_code=404, detail="Project or chunk not found")

    data = report.get("payload") or {}
    cidx = int(chunk["chunk_index"])
    applied_changes: List[str] = []

    rec_kf = data.get("recommended_keyframe_offset")
    if body.apply_keyframe_offset and isinstance(rec_kf, int):
        clamped_target = max(0, min(int(chunk["original_frame_count"]) - 1, rec_kf))
        if clamped_target != int(chunk.get("keyframe_frame_offset", 0)):
            clip_str = (
                chunk.get("source_clip_raw_path")
                if chunk.get("source_clip_raw_path") and Path(chunk["source_clip_raw_path"]).is_file()
                else chunk.get("source_clip_av_path")
            )
            if clip_str and Path(clip_str).is_file():
                dst_png = Path(proj["work_dir"]) / "source_keyframes" / f"chunk_{cidx:04d}_src.png"
                clamped, _ = await asyncio.to_thread(
                    media.extract_specific_frame, Path(clip_str), clamped_target, dst_png
                )
                with db.db_conn() as conn:
                    conn.execute(
                        "UPDATE chunks SET source_keyframe_path = ?, keyframe_frame_offset = ? WHERE id = ?",
                        (str(dst_png), clamped, chunk_id),
                    )
                applied_changes.append(f"Keyframe -> #{clamped}")

    with db.db_conn() as conn:
        if body.auto_render and chunk.get("direct_override_asset_id"):
            conn.execute(
                "UPDATE chunks SET direct_override_asset_id = NULL WHERE id = ?",
                (chunk_id,),
            )
            applied_changes.append("Unpinned direct override")

        if body.clear_manual_overrides:
            conn.execute(
                """
                UPDATE chunks
                SET style_prompt_override = NULL, style_neg_override = NULL,
                    video_prompt_override = NULL, video_neg_override = NULL
                WHERE id = ?
                """,
                (chunk_id,),
            )
            applied_changes.append("Enabled Astra grounded prompts")

        conn.execute(
            """
            UPDATE chunk_analyses
            SET use_grounded_prompt = 1, use_grounded_video_prompt = 1
            WHERE chunk_id = ?
            """,
            (chunk_id,),
        )
        _resynthesize_chunk_analysis(conn, project_id, chunk_id)
        updated_chunk = _hydrate_chunks(project_id, conn, chunk_id)[0]

    queued_jobs: List[Dict[str, Any]] = []
    if body.auto_render:
        jm = request.app.state.job_manager
        batch_id = db.new_id("batch")
        kf_job = await jm.enqueue_job(
            project_id=project_id,
            batch_id=batch_id,
            job_type="keyframe",
            model_id=updated_chunk.get("image_model_override") or proj.get("default_image_model"),
            chunk_id=chunk_id,
            chunk_index=cidx,
            stage_label=f"Astra Auto-KF #{cidx:04d}",
            payload={"force": True},
        )
        vid_job = await jm.enqueue_job(
            project_id=project_id,
            batch_id=batch_id,
            job_type="video",
            model_id=updated_chunk.get("video_model_override") or proj.get("default_video_model"),
            chunk_id=chunk_id,
            chunk_index=cidx,
            stage_label=f"Astra Auto-Clip #{cidx:04d}",
            payload={"force": True, "depends_on_job_id": kf_job["id"]},
        )
        queued_jobs.extend([kf_job, vid_job])
        applied_changes.append("Queued KF -> Clip")

    return {"applied_changes": applied_changes, "chunk": updated_chunk, "jobs": queued_jobs}


@router.post("/projects/{project_id}/astra/character-architect")
async def enqueue_astra_character_architect(
    project_id: str,
    body: AstraCharacterArchitectRequest,
    request: Request,
):
    health = await astra_client.check_astra_health()
    if not health.get("available"):
        raise HTTPException(status_code=400, detail=health.get("error") or "GPT-6.3 Astra (Codex CLI) not available")

    with db.db_conn() as conn:
        frow = conn.execute(
            """
            SELECT cf.id, cf.name AS form_name, c.name AS character_name
            FROM character_forms cf JOIN characters c ON c.id = cf.character_id
            WHERE cf.id = ?
            """,
            (body.form_id,),
        ).fetchone()
        if not frow:
            raise HTTPException(status_code=404, detail="Character form not found")
        label = f"{frow['character_name']} ({frow['form_name']})"

    jm = request.app.state.job_manager
    job = await jm.enqueue_job(
        project_id=project_id,
        job_type="astra",
        model_id=astra_client.ASTRA_MODEL_ID,
        stage_label=f"Astra Character Architect: {label}",
        payload={
            "sub_type": "character_architect",
            "form_id": body.form_id,
            "mode": body.mode,
            "sample_chunk_id": body.sample_chunk_id,
            "reasoning_effort": body.reasoning_effort,
            "apply_descriptions": body.apply_descriptions,
        },
    )
    return {"job": job}
