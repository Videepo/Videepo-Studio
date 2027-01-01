"""
Drift Markers, Decision-Model Triage & Character Second-Pass API Routes (Phase 2 + Phase 4 backend).
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from .. import db, drift_evaluator

router = APIRouter(prefix="/api/v1", tags=["drift"])


class DriftScanRequest(BaseModel):
    chunk_ids: Optional[List[str]] = None
    sample_frames: int = 12


class DriftMarkerUpdateRequest(BaseModel):
    status: str  # 'open' | 'accepted' | 'resolved'


class CharacterSecondPassRequest(BaseModel):
    form_id: str
    mode: str = "keyframe_and_video"  # 'keyframe_only' | 'video_only' | 'keyframe_and_video'
    chunk_ids: Optional[List[str]] = None
    use_frontier_anchors: bool = True


@router.get("/projects/{project_id}/drift-markers")
def get_project_drift_markers(project_id: str, status: Optional[str] = None) -> Dict[str, Any]:
    with db.db_conn() as conn:
        markers = drift_evaluator.list_project_markers(conn, project_id, status=status)
    return {
        "project_id": project_id,
        "count": len(markers),
        "open_count": sum(1 for m in markers if m["status"] == "open"),
        "markers": markers,
    }


@router.post("/projects/{project_id}/drift-markers/scan")
async def scan_project_drift_markers(project_id: str, body: DriftScanRequest) -> Dict[str, Any]:
    def _run():
        with db.db_conn() as conn:
            return drift_evaluator.scan_project_rendered_chunks(
                conn,
                project_id,
                chunk_ids=body.chunk_ids,
                sample_frames=max(4, min(int(body.sample_frames), 32)),
            )

    return await asyncio.to_thread(_run)


@router.patch("/drift-markers/{marker_id}")
def update_drift_marker(marker_id: str, body: DriftMarkerUpdateRequest) -> Dict[str, Any]:
    if body.status not in ("open", "accepted", "resolved"):
        raise HTTPException(status_code=400, detail="status must be 'open', 'accepted', or 'resolved'")
    now = db.utc_now()
    with db.db_conn() as conn:
        row = conn.execute("SELECT * FROM drift_markers WHERE id = ?", (marker_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Drift marker not found")
        conn.execute(
            "UPDATE drift_markers SET status = ?, updated_at = ? WHERE id = ?",
            (body.status, now, marker_id),
        )
        updated = conn.execute("SELECT * FROM drift_markers WHERE id = ?", (marker_id,)).fetchone()
    return drift_evaluator._format_marker(dict(updated))


async def _enqueue_drift_jobs(
    jm: Any,
    *,
    project_id: str,
    chunk_ids: List[str],
    job_type: str,
    model_id: Optional[str],
    params_override: Dict[str, Any],
) -> List[Dict[str, Any]]:
    if not chunk_ids:
        return []
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        ph = ",".join("?" for _ in chunk_ids)
        rows = conn.execute(
            f"SELECT * FROM chunks WHERE project_id = ? AND id IN ({ph}) ORDER BY chunk_index ASC",
            [project_id, *chunk_ids],
        ).fetchall()
    if not rows:
        return []
    batch_id = db.new_id("batch")
    queued: List[Dict[str, Any]] = []
    for r in rows:
        c = dict(r)
        cidx = int(c["chunk_index"])
        if job_type == "keyframe":
            eff_model = model_id or c.get("image_model_override") or proj.get("default_image_model") or "flux2_dev"
            label = f"Drift Fix KF #{cidx:04d} ({eff_model})"
            payload = {"model_id": eff_model, "params_override": dict(params_override or {}), "ignore_direct_override": False}
        else:
            eff_model = model_id or c.get("video_model_override") or proj.get("default_video_model") or "ltx23"
            label = f"Drift Fix Clip #{cidx:04d} ({eff_model})"
            payload = {"model_id": eff_model, "explicit_model": bool(model_id), "params_override": dict(params_override or {})}
        job = await jm.enqueue_job(
            project_id=project_id,
            batch_id=batch_id,
            job_type=job_type,
            model_id=eff_model,
            chunk_id=c["id"],
            chunk_index=cidx,
            stage_label=label,
            payload=payload,
        )
        queued.append(job)
    return queued


@router.post("/drift-markers/{marker_id}/apply-fix")
async def apply_drift_marker_fix(marker_id: str, request: Request) -> Dict[str, Any]:
    """
    1-click Decision-Model Triage action: applies the marker's recommended fix and
    queues the targeted keyframe/video/Local-Flow-VFX retry job.
    """
    with db.db_conn() as conn:
        row = conn.execute("SELECT * FROM drift_markers WHERE id = ?", (marker_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Drift marker not found")
        marker = drift_evaluator._format_marker(dict(row))

    fix = marker.get("recommended_fix") or {}
    action = str(fix.get("action") or "rerun_video_stabilized")
    params_patch = dict(fix.get("params_patch") or {})
    project_id = marker["project_id"]
    chunk_id = marker["chunk_id"]
    jm = request.app.state.job_manager

    jobs: List[Dict[str, Any]] = []
    if action == "rerun_keyframe_pixel_locked":
        model_id = str(params_patch.pop("model_id", "frontier_nano_banana"))
        jobs = await _enqueue_drift_jobs(
            jm,
            project_id=project_id,
            chunk_ids=[chunk_id],
            job_type="keyframe",
            model_id=model_id,
            params_override=params_patch,
        )
    elif action == "route_local_flow_vfx":
        params_patch.pop("model_id", None)
        params_patch["render_mode"] = "local_flow_vfx"
        jobs = await _enqueue_drift_jobs(
            jm,
            project_id=project_id,
            chunk_ids=[chunk_id],
            job_type="video",
            model_id="ltx23",
            params_override=params_patch,
        )
    else:
        model_id = str(params_patch.pop("model_id", "ltx23"))
        if marker.get("seed") is not None:
            params_patch["seed"] = int(marker["seed"]) + int(marker.get("retry_count") or 0) + 11
        jobs = await _enqueue_drift_jobs(
            jm,
            project_id=project_id,
            chunk_ids=[chunk_id],
            job_type="video",
            model_id=model_id,
            params_override=params_patch,
        )

    with db.db_conn() as conn:
        conn.execute(
            "UPDATE drift_markers SET retry_count = retry_count + 1, updated_at = ? WHERE id = ?",
            (db.utc_now(), marker_id),
        )

    return {
        "marker_id": marker_id,
        "action": action,
        "queued_count": len(jobs),
        "jobs": jobs,
    }


@router.post("/projects/{project_id}/character-second-pass")
async def trigger_character_second_pass(
    project_id: str,
    body: CharacterSecondPassRequest,
    request: Request,
) -> Dict[str, Any]:
    """
    V17 Character Second Pass: flag a specific Character Bible form and queue a targeted
    improved pass across all chunks (or selected chunks) featuring that character.
    """
    with db.db_conn() as conn:
        form_row = conn.execute(
            "SELECT cf.id, cf.name, c.name AS char_name FROM character_forms cf JOIN characters c ON c.id = cf.character_id WHERE cf.id = ?",
            (body.form_id,),
        ).fetchone()
        if not form_row:
            raise HTTPException(status_code=404, detail="Character form not found")

        sql = """
            SELECT c.id, c.chunk_index
            FROM chunks c
            JOIN chunk_character_forms ccf ON ccf.chunk_id = c.id
            WHERE c.project_id = ? AND ccf.form_id = ?
        """
        params: List[Any] = [project_id, body.form_id]
        if body.chunk_ids:
            ph = ",".join("?" for _ in body.chunk_ids)
            sql += f" AND c.id IN ({ph})"
            params.extend(body.chunk_ids)
        sql += " ORDER BY c.chunk_index ASC"
        target_chunks = [dict(r) for r in conn.execute(sql, tuple(params)).fetchall()]

    if not target_chunks:
        raise HTTPException(status_code=400, detail="No chunks in this project are tagged with that character form")

    cids = [c["id"] for c in target_chunks]
    jm = request.app.state.job_manager
    queued: List[Dict[str, Any]] = []

    if body.mode in ("keyframe_only", "keyframe_and_video"):
        kf_model = "frontier_nano_banana" if body.use_frontier_anchors else "flux2_dev"
        queued.extend(
            await _enqueue_drift_jobs(
                jm,
                project_id=project_id,
                chunk_ids=cids,
                job_type="keyframe",
                model_id=kf_model,
                params_override={},
            )
        )
    if body.mode in ("video_only", "keyframe_and_video"):
        queued.extend(
            await _enqueue_drift_jobs(
                jm,
                project_id=project_id,
                chunk_ids=cids,
                job_type="video",
                model_id=None,
                params_override={"deflicker": True},
            )
        )

    return {
        "project_id": project_id,
        "form_id": body.form_id,
        "character_label": f"{form_row['char_name']} — {form_row['name']}",
        "target_chunk_count": len(cids),
        "queued_jobs": len(queued),
        "jobs": queued,
    }
