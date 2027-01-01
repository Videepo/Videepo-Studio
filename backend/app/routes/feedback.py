from __future__ import annotations

import json
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from .. import db, director_feedback
from . import chunks as chunks_routes

router = APIRouter(prefix="/api/v1", tags=["director-feedback"])


class DirectorFeedbackCreateRequest(BaseModel):
    user_note: str = Field(..., min_length=1, max_length=2000)
    quick_tags: List[str] = Field(default_factory=list)
    frame_index: Optional[int] = Field(default=None, ge=0)


class DirectorFeedbackApplyRequest(BaseModel):
    apply_tags: bool = True
    apply_prompts: bool = True
    apply_knobs: bool = True
    save_taste_rule: bool = False
    auto_render: bool = False
    render_stage_override: Optional[Literal["none", "keyframe", "video", "both"]] = None


class VisionQARequest(BaseModel):
    stage: Literal["auto", "keyframe", "video"] = "auto"


class AutopilotEasyRequest(BaseModel):
    limit: int = Field(default=10, ge=0, le=200)
    auto_enable_static_bg_lock: bool = True
    include_keyframes: bool = True
    include_videos: bool = True
    regenerate_keyframes: bool = True


@router.post("/projects/{project_id}/chunks/{chunk_id}/director-feedback")
async def create_director_feedback(project_id: str, chunk_id: str, body: DirectorFeedbackCreateRequest):
    try:
        return await director_feedback.propose_director_feedback(
            project_id=project_id,
            chunk_id=chunk_id,
            user_note=body.user_note.strip(),
            quick_tags=body.quick_tags,
            frame_index=body.frame_index,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Director feedback triage failed: {exc}")


@router.get("/projects/{project_id}/chunks/{chunk_id}/director-feedback")
async def list_director_feedback(project_id: str, chunk_id: str):
    with db.db_conn() as conn:
        rows = conn.execute(
            """
            SELECT * FROM chunk_director_feedback
            WHERE project_id = ? AND chunk_id = ?
            ORDER BY created_at DESC
            LIMIT 20
            """,
            (project_id, chunk_id),
        ).fetchall()
    items: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["quick_tags"] = db.parse_json_col(d.pop("quick_tags_json", "[]"), [])
        d["proposal"] = db.parse_json_col(d.pop("proposal_json", "{}"), {})
        d["applied_changes"] = db.parse_json_col(d.pop("applied_changes_json", "null"), None)
        items.append(d)
    return {"items": items}


@router.post("/projects/{project_id}/chunks/{chunk_id}/director-feedback/{feedback_id}/apply")
async def apply_director_feedback(
    project_id: str,
    chunk_id: str,
    feedback_id: str,
    body: DirectorFeedbackApplyRequest,
    request: Request,
):
    with db.db_conn() as conn:
        row = conn.execute(
            "SELECT * FROM chunk_director_feedback WHERE id = ? AND project_id = ? AND chunk_id = ?",
            (feedback_id, project_id, chunk_id),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Feedback proposal not found")
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        chunk_row = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
        if not proj or not chunk_row:
            raise HTTPException(status_code=404, detail="Project or chunk not found")

        proposal = db.parse_json_col(row["proposal_json"], {})
        result = director_feedback.apply_chunk_fix_plan(
            conn,
            project_id,
            chunk_id,
            proposal,
            apply_tags=body.apply_tags,
            apply_prompts=body.apply_prompts,
            apply_knobs=body.apply_knobs,
            save_taste_rule=body.save_taste_rule,
        )
        now = db.utc_now()
        conn.execute(
            """
            UPDATE chunk_director_feedback
            SET status = 'applied', applied_changes_json = ?, applied_at = ?
            WHERE id = ?
            """,
            (json.dumps(result["applied_changes"]), now, feedback_id),
        )
        hydrated_chunk = chunks_routes._hydrate_chunks(project_id, conn, chunk_id)[0]

    queued_jobs: List[Dict[str, Any]] = []
    stage = body.render_stage_override or result["render_stage"]
    if body.auto_render and stage in ("keyframe", "video", "both"):
        job_manager = request.app.state.job_manager
        batch_id = db.new_id("batch")
        cidx = int(hydrated_chunk["chunk_index"])
        if stage in ("keyframe", "both"):
            kf_model = hydrated_chunk.get("image_model_override") or proj.get("default_image_model")
            queued_jobs.append(
                await job_manager.enqueue_job(
                    project_id=project_id,
                    batch_id=batch_id,
                    job_type="keyframe",
                    model_id=kf_model,
                    chunk_id=chunk_id,
                    chunk_index=cidx,
                    stage_label=f"Director Fix KF #{cidx:04d} ({kf_model})",
                    payload={"model_id": kf_model, "params_override": {}, "ignore_direct_override": False},
                )
            )
        if stage in ("video", "both"):
            vid_model = hydrated_chunk.get("video_model_override") or proj.get("default_video_model")
            queued_jobs.append(
                await job_manager.enqueue_job(
                    project_id=project_id,
                    batch_id=batch_id,
                    job_type="video",
                    model_id=vid_model,
                    chunk_id=chunk_id,
                    chunk_index=cidx,
                    stage_label=f"Director Fix Clip #{cidx:04d} ({vid_model})",
                    payload={"model_id": vid_model, "params_override": {}},
                )
            )

    return {
        "feedback_id": feedback_id,
        "status": "applied",
        "applied_changes": result["applied_changes"],
        "render_stage": stage,
        "queued_jobs": queued_jobs,
        "chunk": hydrated_chunk,
    }


@router.post("/projects/{project_id}/chunks/{chunk_id}/vision-qa")
async def run_chunk_vision_qa_endpoint(project_id: str, chunk_id: str, body: VisionQARequest):
    try:
        qa = await director_feedback.run_chunk_vision_qa(project_id, chunk_id, stage=body.stage)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Vision QA failed: {exc}")
    with db.db_conn() as conn:
        hydrated_chunk = chunks_routes._hydrate_chunks(project_id, conn, chunk_id)[0]
    return {"qa": qa, "chunk": hydrated_chunk}


def _collect_easy_chunks(conn, project_id: str) -> Dict[str, Any]:
    hydrated = chunks_routes._hydrate_chunks(project_id, conn)
    # Pre-fetch target media counts per character form so Easy Batch holds any chunk
    # referencing a form that has 0 target style images.
    tgt_counts = {
        r["form_id"]: int(r["n"])
        for r in conn.execute(
            "SELECT form_id, COUNT(*) AS n FROM character_media WHERE bank = 'target' GROUP BY form_id"
        ).fetchall()
    }
    easy_ready: List[Dict[str, Any]] = []
    held_count = 0
    held_prereqs_count = 0
    rendered_count = 0
    skipped_policy_count = 0
    for c in hydrated:
        policy = c.get("processing_policy") or "render"
        if policy != "render" or c.get("source_link") or (c.get("source_segments") or []):
            skipped_policy_count += 1
            continue
        if c.get("video_takes") and any(vt.get("is_active") for vt in c["video_takes"]):
            rendered_count += 1
            continue
        # Pre-flight guards: require completed analysis and >=1 target style image on every attached form
        if not c.get("analysis"):
            held_count += 1
            held_prereqs_count += 1
            continue
        fids = c.get("character_form_ids") or []
        if any(tgt_counts.get(fid, 0) == 0 for fid in fids):
            held_count += 1
            held_prereqs_count += 1
            continue
        sa = c.get("shot_archetype") or {}
        if sa.get("difficulty") == "easy":
            easy_ready.append(c)
        else:
            held_count += 1
    return {
        "easy_ready": easy_ready,
        "easy_ready_count": len(easy_ready),
        "easy_chunk_ids": [c["id"] for c in easy_ready],
        "easy_chunk_indices": [int(c["chunk_index"]) for c in easy_ready],
        "held_medium_hard_count": held_count,
        "held_missing_prereqs_count": held_prereqs_count,
        "already_rendered_count": rendered_count,
        "skipped_policy_count": skipped_policy_count,
    }


@router.get("/projects/{project_id}/autopilot-easy/preview")
async def preview_autopilot_easy(project_id: str):
    with db.db_conn() as conn:
        if not conn.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone():
            raise HTTPException(status_code=404, detail="Project not found")
        info = _collect_easy_chunks(conn, project_id)
    info.pop("easy_ready", None)
    return info


@router.post("/projects/{project_id}/jobs/autopilot-easy")
async def queue_autopilot_easy_batch(project_id: str, body: AutopilotEasyRequest, request: Request):
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        info = _collect_easy_chunks(conn, project_id)
        targets = info["easy_ready"]
        if body.limit > 0:
            targets = targets[: body.limit]

        # Optionally pre-enable static_bg_lock on recommended static-camera Easy chunks
        if body.auto_enable_static_bg_lock:
            for c in targets:
                sa = c.get("shot_archetype") or {}
                if sa.get("recommend_static_bg_lock"):
                    params_obj = dict(c.get("params") or {})
                    vp = dict(params_obj.get("video") or {})
                    if "static_bg_lock" not in vp:
                        vp["static_bg_lock"] = True
                        params_obj["video"] = vp
                        conn.execute(
                            "UPDATE chunks SET params_json = ? WHERE id = ?",
                            (json.dumps(params_obj), c["id"]),
                        )

    if not targets:
        return {"batch_id": None, "queued_chunks": 0, "queued_jobs": 0, "chunk_indices": []}

    batch_id = db.new_id("batch")
    job_manager = request.app.state.job_manager
    queued: List[Dict[str, Any]] = []

    for c in targets:
        cid = c["id"]
        cidx = int(c["chunk_index"])
        sa = c.get("shot_archetype") or {}
        has_active_kf = any(bool(kt.get("is_active")) for kt in (c.get("keyframe_takes") or []))
        needs_kf = (
            body.include_keyframes
            and not sa.get("recommend_same_scene_chain")
            and (body.regenerate_keyframes or not has_active_kf)
        )
        if needs_kf:
            kf_model = c.get("image_model_override") or proj.get("default_image_model")
            queued.append(
                await job_manager.enqueue_job(
                    project_id=project_id,
                    batch_id=batch_id,
                    job_type="keyframe",
                    model_id=kf_model,
                    chunk_id=cid,
                    chunk_index=cidx,
                    stage_label=f"Easy Batch KF #{cidx:04d} ({kf_model})",
                    payload={"model_id": kf_model, "params_override": {}, "ignore_direct_override": False},
                )
            )
        if body.include_videos:
            vid_model = c.get("video_model_override") or proj.get("default_video_model")
            queued.append(
                await job_manager.enqueue_job(
                    project_id=project_id,
                    batch_id=batch_id,
                    job_type="video",
                    model_id=vid_model,
                    chunk_id=cid,
                    chunk_index=cidx,
                    stage_label=f"Easy Batch Clip #{cidx:04d} ({vid_model})",
                    payload={"model_id": vid_model, "params_override": {}},
                )
            )

    return {
        "batch_id": batch_id,
        "queued_chunks": len(targets),
        "queued_jobs": len(queued),
        "chunk_indices": [int(c["chunk_index"]) for c in targets],
        "held_medium_hard_count": info["held_medium_hard_count"],
    }
