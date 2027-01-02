from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from .. import characters_service, db, episode_intake, escalation_engine, recursive_cast, self_improvement
from ..models import (
    ApplyMasterIntroRequest,
    DirectorInboxResolveRequest,
    EpisodeIntakeRequest,
    MicroDojoValidateRequest,
    PublishMasterIntroRequest,
    RecursiveCastConvergeRequest,
    ShotEscalationCheckRequest,
)

router = APIRouter(prefix="/api/v1", tags=["series_v2"])


# ---------------------------------------------------------------------------
# Milestone A: Multi-Episode Intake, Series Pool & Season Master Intro Vault
# ---------------------------------------------------------------------------


@router.post("/projects/{project_id}/intake/analyze")
async def run_project_intake_pass(project_id: str, body: EpisodeIntakeRequest, request: Request):
    try:
        res = await episode_intake.run_episode_intake_pass(
            project_id,
            detect_credits=body.detect_credits,
            apply_master_intro=body.apply_master_intro,
            sync_series_cast=body.sync_series_cast,
            use_vision_ocr=body.use_vision_ocr,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Project not found")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub:
        await ws_hub.broadcast("project_updated", {"project_id": project_id, "reason": "intake_completed"})
    return res


@router.get("/projects/{project_id}/series-pool")
async def get_project_series_pool(project_id: str):
    with db.db_conn() as conn:
        try:
            return episode_intake.get_series_pool_summary(conn, project_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found")


@router.get("/projects/{project_id}/intro/masters")
async def list_project_series_intros(project_id: str):
    with db.db_conn() as conn:
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        sname = characters_service.get_project_series_name(conn, project_id)
        return {"series_name": sname, "master_intros": episode_intake.list_series_intros(conn, sname)}


@router.post("/projects/{project_id}/intro/publish-master")
async def publish_project_master_intro(project_id: str, body: PublishMasterIntroRequest, request: Request):
    try:
        saved = await asyncio.to_thread(
            episode_intake.publish_season_master_intro,
            project_id,
            body.chunk_ids,
            season_num=body.season_num,
            name=body.name,
            allow_source_fallback=body.allow_source_fallback,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Project not found")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Master Intro publish failed: {exc}")

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub:
        await ws_hub.broadcast("project_updated", {"project_id": project_id, "reason": "master_intro_published"})
    return {"master_intro": saved}


@router.post("/projects/{project_id}/intro/apply-master")
async def apply_project_master_intro(project_id: str, body: ApplyMasterIntroRequest, request: Request):
    try:
        res = await asyncio.to_thread(
            episode_intake.match_and_apply_master_intro,
            project_id,
            master_intro_id=body.master_intro_id,
            min_score=body.min_score,
            materialize_takes=body.materialize_takes,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Project not found")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Master Intro apply failed: {exc}")

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub and res.get("matched"):
        await ws_hub.broadcast("project_updated", {"project_id": project_id, "reason": "master_intro_applied"})
    return res


@router.post("/projects/{project_id}/intro/scan-upgrades")
async def scan_project_intro_upgrades(project_id: str, min_score: float = 0.88):
    """Scan this episode's body chunks against unlinked/non-unique Master Intro placeholders."""
    from .. import intro_matcher
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        series_name = proj.get("series_name") or "Default Series"
    return await asyncio.to_thread(
        intro_matcher.scan_cross_episode_intro_upgrades,
        series_name,
        project_id,
        None,
        95.0,
        min_score,
    )


@router.get("/media/series-intros/{intro_id}")
async def stream_series_master_intro(intro_id: str):
    with db.db_conn() as conn:
        row = conn.execute("SELECT file_path FROM series_intros WHERE id = ?", (intro_id,)).fetchone()
    if not row or not row["file_path"] or not Path(row["file_path"]).is_file():
        raise HTTPException(status_code=404, detail="Season Master Intro media not found")
    return FileResponse(path=str(row["file_path"]), media_type="video/mp4")


# ---------------------------------------------------------------------------
# Milestone B: 3-Tier Escalation Ladder & Plain-English Director Inbox
# ---------------------------------------------------------------------------


@router.get("/projects/{project_id}/director-inbox")
async def get_project_director_inbox(
    project_id: str,
    status: str = "open",
    include_series_pool: bool = True,
):
    with db.db_conn() as conn:
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        return escalation_engine.list_director_inbox(
            conn,
            project_id,
            include_series_pool=include_series_pool,
            status_filter=status,
        )


@router.post("/director-inbox/{item_id}/resolve")
async def resolve_inbox_item(item_id: str, body: DirectorInboxResolveRequest, request: Request):
    # Handle Living Master Intro cross-episode upgrade cards directly
    with db.db_conn() as conn:
        ibox = db.row_to_dict(conn.execute("SELECT * FROM director_inbox WHERE id = ?", (item_id,)).fetchone())
    if ibox and ibox.get("category") == "master_intro_upgrade":
        from .. import intro_matcher
        payload = db.parse_json_col(ibox.get("payload_json"), {})
        intro_cid = payload.get("intro_chunk_id") or ibox.get("chunk_id")
        parent_cid = payload.get("parent_chunk_id")
        opt = body.option_id
        outcome: Dict[str, Any] = {"option_id": opt}
        with db.db_conn() as conn:
            if opt == "accept_upgrade" and intro_cid and parent_cid:
                intro_matcher.upsert_source_link(
                    conn,
                    child_chunk_id=intro_cid,
                    parent_chunk_id=parent_cid,
                    offset_frames=int(payload.get("offset_frames") or 0),
                    speed_ratio=float(payload.get("speed_ratio") or 1.0),
                    derive_mode="slice_video",
                    audio_mode="keep_child",
                    match_score=float(payload.get("match_score") or 0.90),
                )
                outcome["linked"] = True
            elif opt == "mark_unique_to_intro" and intro_cid:
                conn.execute("UPDATE chunks SET intro_unique = 1 WHERE id = ?", (intro_cid,))
                outcome["intro_unique"] = True
            conn.execute(
                "UPDATE director_inbox SET status = ?, selected_option_id = ?, resolution_note = ?, resolved_at = ? WHERE id = ?",
                ("dismissed" if opt == "reject_keep_placeholder" else "resolved", opt, body.note or "", db.utc_now(), item_id),
            )
            updated_item = db.row_to_dict(conn.execute("SELECT * FROM director_inbox WHERE id = ?", (item_id,)).fetchone())
        if opt == "accept_upgrade" and intro_cid:
            try:
                outcome["derived"] = await asyncio.to_thread(intro_matcher.derive_child_from_parent, intro_cid)
            except ValueError as wait_exc:
                outcome["pending_parent_render"] = str(wait_exc)
        ws_hub = getattr(request.app.state, "ws_hub", None)
        if ws_hub and updated_item:
            pid = updated_item["project_id"]
            await ws_hub.broadcast("director_inbox_updated", {"project_id": pid, "item_id": item_id})
            await ws_hub.broadcast("project_updated", {"project_id": pid, "reason": "master_intro_upgrade"})
        return {"item": updated_item, "outcome": outcome}

    jm = getattr(request.app.state, "job_manager", None)
    try:
        res = await escalation_engine.resolve_director_inbox_card(
            item_id,
            option_id=body.option_id,
            custom_name=body.custom_name,
            target_form_id=body.target_form_id,
            note=body.note,
            job_manager=jm,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Director Inbox item not found")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub:
        pid = res["item"]["project_id"]
        await ws_hub.broadcast("director_inbox_updated", {"project_id": pid, "item_id": item_id})
        await ws_hub.broadcast("characters_updated", {"project_id": pid})
        await ws_hub.broadcast("project_updated", {"project_id": pid, "reason": "inbox_resolved"})
    return res


@router.post("/director-inbox/{item_id}/dismiss")
async def dismiss_inbox_item(item_id: str, request: Request):
    with db.db_conn() as conn:
        row = conn.execute("SELECT project_id FROM director_inbox WHERE id = ?", (item_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Director Inbox item not found")
        pid = row["project_id"]
        conn.execute(
            "UPDATE director_inbox SET status = 'dismissed', resolved_at = ? WHERE id = ?",
            (db.utc_now(), item_id),
        )
    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub:
        await ws_hub.broadcast("director_inbox_updated", {"project_id": pid, "item_id": item_id})
    return {"dismissed": True, "item_id": item_id}


@router.post("/projects/{project_id}/escalation/check-shot")
async def check_shot_escalation(project_id: str, body: ShotEscalationCheckRequest, request: Request):
    jm = getattr(request.app.state, "job_manager", None)
    try:
        res = await escalation_engine.run_three_tier_shot_escalation(
            project_id,
            body.chunk_id,
            qa_threshold=body.qa_threshold,
            allow_frontier_rescue=body.allow_frontier_rescue,
            job_manager=jm,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub and res.get("inbox_card"):
        await ws_hub.broadcast("director_inbox_updated", {"project_id": project_id, "chunk_id": body.chunk_id})
    return res


# ---------------------------------------------------------------------------
# Milestone C: Web-Grounded Recursive Cast Loop & Local Self-Improvement
# ---------------------------------------------------------------------------


@router.post("/projects/{project_id}/characters/recursive-converge")
async def run_project_recursive_cast(project_id: str, body: RecursiveCastConvergeRequest, request: Request):
    jm = getattr(request.app.state, "job_manager", None)
    try:
        res = await recursive_cast.run_recursive_cast_convergence(
            project_id,
            include_series_pool=body.include_series_pool,
            max_passes=body.max_passes,
            min_cluster_size=body.min_cluster_size,
            auto_generate_sheets=body.auto_generate_sheets,
            use_web_search=body.use_web_search,
            job_manager=jm,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Project not found")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub:
        await ws_hub.broadcast("characters_updated", {"project_id": project_id})
        await ws_hub.broadcast("sightings_updated", {"project_id": project_id})
        await ws_hub.broadcast("director_inbox_updated", {"project_id": project_id})
    return res


@router.get("/projects/{project_id}/self-improvement/status")
async def get_project_self_improvement_status(project_id: str):
    with db.db_conn() as conn:
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        return self_improvement.get_self_improvement_status(conn, project_id)


@router.post("/projects/{project_id}/self-improvement/distill-lora")
async def distill_project_idle_lora(
    project_id: str,
    request: Request,
    form_id: Optional[str] = None,
    target_model: str = "flux2_dev",
    queue_if_idle: bool = True,
):
    jm = getattr(request.app.state, "job_manager", None)
    res = await self_improvement.prepare_or_queue_idle_lora_distillation(
        project_id,
        form_id=form_id,
        target_model=target_model,
        queue_if_idle=queue_if_idle,
        job_manager=jm,
    )
    return res


@router.post("/projects/{project_id}/self-improvement/micro-dojo")
async def run_project_micro_dojo_gate(project_id: str, body: MicroDojoValidateRequest):
    with db.db_conn() as conn:
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        return self_improvement.evaluate_micro_dojo_gate(
            conn,
            project_id,
            body.chunk_ids,
        )


@router.post("/projects/{project_id}/self-improvement/series-style-lora")
async def prepare_project_series_style_lora(project_id: str, target_model: str = "flux2_dev"):
    with db.db_conn() as conn:
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        return self_improvement.prepare_series_style_lora_bundle(conn, project_id, target_model=target_model)


@router.post("/projects/{project_id}/self-improvement/train-series-style-lora")
async def train_project_series_style_lora(
    project_id: str,
    request: Request,
    target_model: str = "flux2_dev",
    steps: int = 1200,
):
    with db.db_conn() as conn:
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        bundle = self_improvement.prepare_series_style_lora_bundle(conn, project_id, target_model=target_model)
    if not bundle.get("prepared"):
        return {"queued": False, **bundle}
    if not ((bundle.get("trainers") or {}).get("ai_toolkit") or {}).get("installed"):
        return {"queued": False, "reason": "ai-toolkit trainer is not installed.", **bundle}

    jm = request.app.state.job_manager
    job = await jm.enqueue_job(
        project_id=project_id,
        job_type="train_lora",
        model_id=target_model,
        stage_label=f"Train Series Style LoRA ({bundle['series_name']} · {bundle['image_count']} character views)",
        payload={
            "series_lora_id": bundle["adapter_id"],
            "target_model": target_model,
            "steps": max(200, min(3000, int(steps))),
            "rank": 16,
            "learning_rate": 1e-4,
            "resolution": 1024,
            "trigger_word": bundle["trigger_word"],
            "auto_bind": True,
        },
    )
    return {"queued": True, "job": job, **bundle}


@router.post("/projects/{project_id}/self-improvement/export-dpo")
async def export_project_dpo_pairs(project_id: str):
    with db.db_conn() as conn:
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        return self_improvement.export_dpo_preference_dataset(conn, project_id)


@router.delete("/taste-lessons/{lesson_id}")
async def delete_taste_lesson(lesson_id: str):
    with db.db_conn() as conn:
        cur = conn.execute("DELETE FROM taste_lessons WHERE id = ?", (lesson_id,))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Taste lesson not found")
    return {"deleted": True, "id": lesson_id}


@router.get("/projects/{project_id}/self-improvement/training-pairs")
async def list_project_training_pairs(project_id: str, limit: int = 200):
    """List live proposed training pairs for visual director review before LoRA training."""
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        sname = proj.get("series_name") or "Default Series"
        rows = conn.execute(
            """
            SELECT tp.*, c.chunk_index
            FROM training_pairs tp
            LEFT JOIN chunks c ON c.id = tp.chunk_id
            WHERE tp.series_name = ? OR tp.project_id = ?
            ORDER BY tp.created_at DESC
            LIMIT ?
            """,
            (sname, project_id, max(1, min(500, limit))),
        ).fetchall()
    items: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        src_p = Path(d.get("source_path") or "")
        tgt_p = Path(d.get("target_path") or "")
        d["has_source"] = src_p.is_file()
        d["has_target"] = tgt_p.is_file()
        d["source_url"] = f"/api/v1/media/training-pair/{d['id']}/source" if d["has_source"] else None
        d["target_url"] = f"/api/v1/media/training-pair/{d['id']}/target" if d["has_target"] else None
        items.append(d)
    return {"series_name": sname, "count": len(items), "items": items}


@router.get("/media/training-pair/{pair_id}/{side}")
async def stream_training_pair_image(pair_id: str, side: str):
    if side not in ("source", "target"):
        raise HTTPException(status_code=400, detail="side must be source or target")
    with db.db_conn() as conn:
        row = conn.execute("SELECT source_path, target_path FROM training_pairs WHERE id = ?", (pair_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Training pair not found")
    fp = Path(row[f"{side}_path"] or "")
    if not fp.is_file():
        raise HTTPException(status_code=404, detail="Training pair image file missing")
    return FileResponse(fp)


@router.delete("/self-improvement/training-pairs/{pair_id}")
async def delete_training_pair(pair_id: str):
    with db.db_conn() as conn:
        conn.execute("DELETE FROM training_pairs WHERE id = ?", (pair_id,))
    return {"deleted": True, "pair_id": pair_id}


@router.post("/projects/{project_id}/self-improvement/training-pairs/prune")
async def prune_stale_training_pairs(project_id: str):
    """Remove training_pairs whose target file is missing on disk or points to an inactive keyframe."""
    pruned = 0
    with db.db_conn() as conn:
        rows = conn.execute("SELECT id, chunk_id, pair_kind, target_path FROM training_pairs").fetchall()
        for r in rows:
            tp = r["target_path"] or ""
            drop = not tp or not Path(tp).is_file()
            if not drop and r["pair_kind"] == "keyframe" and r["chunk_id"]:
                kt = conn.execute("SELECT is_active FROM keyframe_takes WHERE file_path = ? LIMIT 1", (tp,)).fetchone()
                if kt is not None and int(kt["is_active"]) == 0:
                    drop = True
            if drop:
                conn.execute("DELETE FROM training_pairs WHERE id = ?", (r["id"],))
                pruned += 1
        remaining = conn.execute("SELECT COUNT(*) FROM training_pairs").fetchone()[0]
    return {"pruned": pruned, "remaining": remaining}
