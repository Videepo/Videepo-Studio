from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request

from .. import auth, config, db, dojo_engine
from ..models import QueueAnalysisRequest, QueueAutopilotRequest, QueueKeyframesRequest, QueueVideosRequest

router = APIRouter(prefix="/api/v1", tags=["jobs"])


@router.get("/projects/{project_id}/jobs")
async def list_jobs(project_id: str, limit: int = 100):
    with db.db_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM jobs WHERE project_id = ? ORDER BY created_at DESC LIMIT ?",
            (project_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]


@router.post("/projects/{project_id}/jobs/analyze")
async def queue_analysis_jobs(project_id: str, body: QueueAnalysisRequest, request: Request):
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")

        if body.mode in ("single", "selected"):
            if not body.chunk_ids:
                raise HTTPException(status_code=400, detail="chunk_ids required for single/selected mode")
            placeholders = ",".join("?" for _ in body.chunk_ids)
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE project_id = ? AND id IN ({placeholders}) ORDER BY chunk_index ASC",
                [project_id, *body.chunk_ids],
            ).fetchall()
        elif body.mode == "all_unanalyzed":
            rows = conn.execute(
                """
                SELECT c.* FROM chunks c
                LEFT JOIN chunk_analyses ca ON ca.chunk_id = c.id AND ca.status = 'completed'
                WHERE c.project_id = ? AND ca.id IS NULL
                  AND COALESCE(c.processing_policy, 'render') = 'render'
                ORDER BY c.chunk_index ASC
                """,
                (project_id,),
            ).fetchall()
        else:
            if body.preserve_astra_analyses:
                rows = conn.execute(
                    """
                    SELECT c.* FROM chunks c
                    LEFT JOIN chunk_analyses ca ON ca.chunk_id = c.id AND ca.status = 'completed'
                    WHERE c.project_id = ?
                      AND COALESCE(c.processing_policy, 'render') = 'render'
                      AND (
                        ca.id IS NULL
                        OR (LOWER(COALESCE(ca.model_used, '')) NOT LIKE '%gpt-%'
                            AND LOWER(COALESCE(ca.model_used, '')) NOT LIKE '%astra%')
                      )
                    ORDER BY c.chunk_index ASC
                    """,
                    (project_id,),
                ).fetchall()
                skipped_astra = conn.execute(
                    """
                    SELECT COUNT(*) AS n FROM chunks c
                    JOIN chunk_analyses ca ON ca.chunk_id = c.id AND ca.status = 'completed'
                    WHERE c.project_id = ?
                      AND (LOWER(COALESCE(ca.model_used, '')) LIKE '%gpt-%'
                           OR LOWER(COALESCE(ca.model_used, '')) LIKE '%astra%')
                    """,
                    (project_id,),
                ).fetchone()
                skipped_astra_count = int(skipped_astra["n"]) if skipped_astra else 0
            else:
                rows = conn.execute(
                    "SELECT * FROM chunks WHERE project_id = ? AND COALESCE(processing_policy, 'render') = 'render' ORDER BY chunk_index ASC",
                    (project_id,),
                ).fetchall()
                skipped_astra_count = 0

    if not rows:
        return {
            "batch_id": None,
            "queued_count": 0,
            "skipped_astra_count": skipped_astra_count if body.mode == "all" else 0,
            "jobs": [],
        }

    batch_id = db.new_id("batch")
    job_manager = request.app.state.job_manager
    vmodel = body.vision_model or proj.get("vision_model") or config.DEFAULT_VISION_MODEL
    quality = body.quality or proj.get("vision_analysis_quality") or config.DEFAULT_VISION_QUALITY
    queued: List[Dict[str, Any]] = []

    for r in rows:
        c = dict(r)
        job = await job_manager.enqueue_job(
            project_id=project_id,
            batch_id=batch_id,
            job_type="analyze",
            model_id=vmodel,
            chunk_id=c["id"],
            chunk_index=c["chunk_index"],
            stage_label=f"Queued analysis #{c['chunk_index']:04d} ({quality})",
            payload={"vision_model": vmodel, "quality": quality},
        )
        queued.append(job)

    return {
        "batch_id": batch_id,
        "queued_count": len(queued),
        "skipped_astra_count": skipped_astra_count if body.mode == "all" else 0,
        "jobs": queued,
    }


@router.post("/projects/{project_id}/jobs/keyframes")
async def queue_keyframe_jobs(project_id: str, body: QueueKeyframesRequest, request: Request):
    req_user = auth.get_current_user(request)
    if (
        body.model_id
        and str(body.model_id).startswith(("frontier_", "cloud_"))
        and not auth.user_can_use_frontier(req_user)
    ):
        raise HTTPException(
            status_code=403,
            detail="This account is Local GPU Only. Choose a local model (FLUX.2 / Qwen) or ask the Studio Owner for Frontier budget.",
        )
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")

        if body.mode in ("single", "selected"):
            if not body.chunk_ids:
                raise HTTPException(status_code=400, detail="chunk_ids required for single/selected mode")
            placeholders = ",".join("?" for _ in body.chunk_ids)
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE project_id = ? AND id IN ({placeholders}) ORDER BY chunk_index ASC",
                [project_id, *body.chunk_ids],
            ).fetchall()
        else:
            # all_ungenerated: skip continuation sub-chunks set to 'chain', direct video slicing links, and credits/master-intro policies
            rows = conn.execute(
                """
                SELECT c.* FROM chunks c
                LEFT JOIN keyframe_takes kt ON kt.chunk_id = c.id AND kt.is_active = 1
                LEFT JOIN chunk_source_links sl ON sl.child_chunk_id = c.id AND sl.derive_mode = 'slice_video'
                WHERE c.project_id = ? AND kt.id IS NULL AND sl.id IS NULL
                  AND COALESCE(c.processing_policy, 'render') = 'render'
                  AND (c.sub_chunk_index = 0 OR c.continuity_mode = 'independent')
                ORDER BY c.chunk_index ASC
                """,
                (project_id,),
            ).fetchall()

    if not rows:
        return {"batch_id": None, "queued_count": 0, "jobs": []}

    batch_id = db.new_id("batch")
    job_manager = request.app.state.job_manager
    queued: List[Dict[str, Any]] = []

    for r in rows:
        c = dict(r)
        model_id = body.model_id or c.get("image_model_override") or proj.get("default_image_model")
        job = await job_manager.enqueue_job(
            project_id=project_id,
            batch_id=batch_id,
            job_type="keyframe",
            model_id=model_id,
            chunk_id=c["id"],
            chunk_index=c["chunk_index"],
            stage_label=f"Queued keyframe #{c['chunk_index']:04d} ({model_id})",
            payload={
                "model_id": model_id,
                "explicit_model": bool(body.model_id or c.get("image_model_override")),
                "local_fallback": body.local_fallback,
                "params_override": body.params_override or {},
                "ignore_direct_override": body.ignore_direct_override,
            },
        )
        queued.append(job)

    return {"batch_id": batch_id, "queued_count": len(queued), "jobs": queued}


@router.post("/projects/{project_id}/jobs/videos")
async def queue_video_jobs(project_id: str, body: QueueVideosRequest, request: Request):
    req_user = auth.get_current_user(request)
    if (
        body.model_id
        and (str(body.model_id).startswith(("frontier_", "cloud_")) or str(body.model_id) == "astra_vfx")
        and not auth.user_can_use_frontier(req_user)
    ):
        raise HTTPException(
            status_code=403,
            detail="This account is Local GPU Only. Choose a local model (LTX-2.3 / Wan 2.2) or ask the Studio Owner for Frontier budget.",
        )
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")

        if body.mode in ("single", "selected"):
            if not body.chunk_ids:
                raise HTTPException(status_code=400, detail="chunk_ids required for single/selected mode")
            placeholders = ",".join("?" for _ in body.chunk_ids)
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE project_id = ? AND id IN ({placeholders}) ORDER BY chunk_index ASC",
                [project_id, *body.chunk_ids],
            ).fetchall()
        elif body.mode == "all_unrendered":
            rows = conn.execute(
                """
                SELECT c.* FROM chunks c
                LEFT JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1
                LEFT JOIN chunk_source_links sl ON sl.child_chunk_id = c.id AND sl.derive_mode = 'slice_video'
                WHERE c.project_id = ? AND vt.id IS NULL AND sl.id IS NULL
                  AND COALESCE(c.processing_policy, 'render') = 'render'
                ORDER BY c.chunk_index ASC
                """,
                (project_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE project_id = ? AND COALESCE(processing_policy, 'render') = 'render' ORDER BY chunk_index ASC",
                (project_id,),
            ).fetchall()

    if not rows:
        return {"batch_id": None, "queued_count": 0, "jobs": []}

    pipe_cfg = db.parse_json_col(proj.get("pipeline_config_json"), {})
    auto_route = bool(pipe_cfg.get("auto_route_presets", False))

    # Build render plan per chunk (resolving Scene-Type Auto-Routing when enabled & no manual override)
    plan: List[Dict[str, Any]] = []
    with db.db_conn() as conn:
        for r in rows:
            c = dict(r)
            explicit_model = body.model_id or c.get("video_model_override")
            routed_preset = None
            if auto_route and not explicit_model:
                an_row = conn.execute(
                    "SELECT scene_type, motion_intensity, mid_chunk_entrances_json FROM chunk_analyses WHERE chunk_id = ?",
                    (c["id"],),
                ).fetchone()
                an = dict(an_row) if an_row else None
                if an:
                    an["mid_chunk_entrances"] = db.parse_json_col(an.get("mid_chunk_entrances_json"), [])
                routed_preset = dojo_engine.resolve_auto_route_preset(
                    conn, project_id, "video", c, an, allow_smart_fallback=True
                )

            model_id = explicit_model or (routed_preset["model_id"] if routed_preset else None) or proj.get("default_video_model")
            p_override = dict(body.params_override or {})
            extra_payload: Dict[str, Any] = {}
            label_tag = model_id
            if routed_preset:
                merged_p = {k: v for k, v in (routed_preset.get("params") or {}).items() if k != "seed"}
                merged_p["anchor_mode"] = routed_preset.get("anchor_mode") or merged_p.get("anchor_mode", "start_only")
                merged_p["anchor_strength"] = float(routed_preset.get("anchor_strength") or merged_p.get("anchor_strength", 0.75))
                merged_p.update(p_override)
                p_override = merged_p
                if routed_preset.get("prompt_append"):
                    extra_payload["auto_route_prompt_append"] = routed_preset["prompt_append"]
                if routed_preset.get("neg_prompt_append"):
                    extra_payload["auto_route_neg_append"] = routed_preset["neg_prompt_append"]
                extra_payload["auto_route_preset_name"] = routed_preset["name"]
                label_tag = f"Auto:{routed_preset['name']} ({model_id})"

            plan.append(
                {
                    "chunk": c,
                    "model_id": model_id,
                    "params_override": p_override,
                    "extra_payload": extra_payload,
                    "label_tag": label_tag,
                }
            )

    # VRAM-friendly grouping: when Auto-Routing mixes models across a bulk batch, group by model_id (ltx23 first)
    if auto_route and len(plan) > 1:
        order_rank = {"ltx23": 0, "wan22_vace": 1}
        plan.sort(key=lambda item: (order_rank.get(str(item["model_id"]), 9), int(item["chunk"]["chunk_index"])))

    batch_id = db.new_id("batch")
    job_manager = request.app.state.job_manager
    queued: List[Dict[str, Any]] = []

    for item in plan:
        c = item["chunk"]
        payload = {
            "model_id": item["model_id"],
            "explicit_model": bool(body.model_id or c.get("video_model_override")),
            "params_override": item["params_override"],
        }
        payload.update(item["extra_payload"])
        job = await job_manager.enqueue_job(
            project_id=project_id,
            batch_id=batch_id,
            job_type="video",
            model_id=item["model_id"],
            chunk_id=c["id"],
            chunk_index=c["chunk_index"],
            stage_label=f"Queued video #{c['chunk_index']:04d} ({item['label_tag']})",
            payload=payload,
        )
        queued.append(job)

    return {"batch_id": batch_id, "queued_count": len(queued), "jobs": queued, "auto_routed": auto_route}


@router.post("/projects/{project_id}/jobs/autopilot")
async def queue_autopilot_job(project_id: str, body: QueueAutopilotRequest, request: Request):
    """Queue a single chronological hands-off Autopilot pipeline (Analyze -> KF -> Clip -> Astra QA + 1x Retry)."""
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        if body.mode == "selected":
            if not body.chunk_ids:
                raise HTTPException(status_code=400, detail="chunk_ids required for selected mode")
            ph = ",".join("?" for _ in body.chunk_ids)
            rows = conn.execute(
                f"SELECT id, chunk_index FROM chunks WHERE project_id = ? AND id IN ({ph}) ORDER BY chunk_index ASC",
                [project_id, *body.chunk_ids],
            ).fetchall()
        elif body.mode == "scene":
            if body.scene_index is None:
                raise HTTPException(status_code=400, detail="scene_index required for scene mode")
            rows = conn.execute(
                "SELECT id, chunk_index FROM chunks WHERE project_id = ? AND scene_index = ? ORDER BY chunk_index ASC",
                (project_id, int(body.scene_index)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT c.id, c.chunk_index FROM chunks c
                LEFT JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1
                LEFT JOIN chunk_source_links sl ON sl.child_chunk_id = c.id AND sl.derive_mode = 'slice_video'
                WHERE c.project_id = ? AND vt.id IS NULL AND sl.id IS NULL
                  AND COALESCE(c.processing_policy, 'render') = 'render'
                ORDER BY c.chunk_index ASC
                """,
                (project_id,),
            ).fetchall()

    if not rows:
        return {"queued": False, "chunk_count": 0, "job": None}

    cids = [r["id"] for r in rows]
    c_start = int(rows[0]["chunk_index"])
    c_end = int(rows[-1]["chunk_index"])
    span = f"#{c_start:04d}" if len(rows) == 1 else f"#{c_start:04d}–#{c_end:04d}"
    job = await request.app.state.job_manager.enqueue_job(
        project_id=project_id,
        job_type="autopilot",
        model_id=body.quality_profile,
        chunk_id=cids[0] if len(cids) == 1 else None,
        chunk_index=c_start if len(cids) == 1 else None,
        stage_label=f"Autopilot ({body.quality_profile}) {span} ({len(cids)} chunk{'s' if len(cids) != 1 else ''})",
        payload={
            "chunk_ids": cids,
            "quality_profile": body.quality_profile,
            "auto_retry_limit": body.auto_retry_limit,
            "qa_pass_threshold": body.qa_pass_threshold,
        },
    )
    return {"queued": True, "chunk_count": len(cids), "job": job}


@router.post("/jobs/{job_id}/stop")
async def stop_job(job_id: str, request: Request):
    job_manager = request.app.state.job_manager
    return await job_manager.cancel_job(job_id)


@router.post("/projects/{project_id}/jobs/stop-all")
async def stop_all_jobs(project_id: str, request: Request, job_type: Optional[str] = None):
    job_manager = request.app.state.job_manager
    stopped = await job_manager.cancel_all(project_id=project_id, job_type=job_type)
    return {"stopped_count": stopped}
