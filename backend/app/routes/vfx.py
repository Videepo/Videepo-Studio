from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

import aiofiles
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from .. import db, frontier, media, restyle_vfx
from ..models import QueueLocalVfxRequest, QueueVfxRestyleRequest, VfxContractRequest, VfxVerifyRequest
from .chunks import _hydrate_chunks

router = APIRouter(prefix="/api/v1", tags=["vfx"])


@router.get("/vfx/capabilities")
async def get_vfx_capabilities():
    return await asyncio.to_thread(restyle_vfx.get_capabilities)


@router.post("/chunks/{chunk_id}/vfx/contract")
async def get_chunk_vfx_contract(chunk_id: str, body: VfxContractRequest = VfxContractRequest()):
    with db.db_conn() as conn:
        chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
        if not chunk:
            raise HTTPException(status_code=404, detail="Chunk not found")
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (chunk["project_id"],)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        try:
            contract = restyle_vfx.build_shot_contract(
                conn,
                proj,
                chunk,
                custom_brief=body.custom_brief,
                include_timeline=body.include_timeline,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to build shot contract: {exc}") from exc
    return contract


@router.post("/chunks/{chunk_id}/vfx/verify")
async def verify_chunk_vfx_take(chunk_id: str, body: VfxVerifyRequest = VfxVerifyRequest()):
    with db.db_conn() as conn:
        chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
        if not chunk:
            raise HTTPException(status_code=404, detail="Chunk not found")
        if body.take_id:
            vt = db.row_to_dict(
                conn.execute(
                    "SELECT * FROM video_takes WHERE id = ? AND chunk_id = ?",
                    (body.take_id, chunk_id),
                ).fetchone()
            )
        else:
            vt = db.row_to_dict(
                conn.execute(
                    "SELECT * FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                    (chunk_id,),
                ).fetchone()
            )
        if not vt:
            raise HTTPException(status_code=404, detail="No rendered video take found for this chunk")

    src_str = chunk.get("source_clip_av_path") or chunk.get("source_clip_raw_path")
    if not src_str or not Path(src_str).is_file():
        raise HTTPException(status_code=404, detail="Source clip file missing on disk")
    out_str = vt.get("file_path")
    if not out_str or not Path(out_str).is_file():
        raise HTTPException(status_code=404, detail="Rendered take file missing on disk")

    try:
        report = await asyncio.to_thread(restyle_vfx.verify_video_take, Path(src_str), Path(out_str))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Verification failed: {exc}") from exc

    # Persist latest verification snapshot onto video_takes.params_json
    with db.db_conn() as conn:
        params = db.parse_json_col(vt.get("params_json"), {})
        params["vfx_verify"] = {
            "ok": report["ok"],
            "timing_ok": report["timing_ok"],
            "geometry_ok": report["geometry_ok"],
            "color_ok": report["color_ok"],
            "audio_ok": report["audio_ok"],
            "frames_compared": report["frames_compared"],
            "issues": report["issues"],
            "summary": report["summary"],
            "checked_at": db.utc_now(),
        }
        conn.execute(
            "UPDATE video_takes SET params_json = ? WHERE id = ?",
            (json.dumps(params), vt["id"]),
        )
        hydrated = _hydrate_chunks(chunk["project_id"], conn, chunk_id_filter=chunk_id)[0]

    return {
        "take_id": vt["id"],
        "version": vt["version"],
        "verification": report,
        "chunk": hydrated,
    }


@router.post("/chunks/{chunk_id}/video-takes/upload")
async def upload_external_video_take(
    chunk_id: str,
    request: Request,
    file: UploadFile = File(...),
    source_label: str = Form("external_vfx"),
):
    """
    1-click import of an externally rendered video take (e.g. ChatGPT Astra web or external VFX pass).
    Normalizes to exact chunk frame count/resolution/FPS with BT.709 color tags, stream-copies
    original chunk audio when present, verifies with vfx_tools.verify, and activates as next take.
    """
    with db.db_conn() as conn:
        chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
        if not chunk:
            raise HTTPException(status_code=404, detail="Chunk not found")
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (chunk["project_id"],)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        row = conn.execute(
            "SELECT COALESCE(MAX(version), 0) AS max_v FROM video_takes WHERE chunk_id = ?",
            (chunk_id,),
        ).fetchone()
        next_ver = int(row["max_v"]) + 1

    work_dir = Path(proj["work_dir"])
    cidx = int(chunk["chunk_index"])
    out_dir = work_dir / "takes" / f"chunk_{cidx:04d}" / "video"
    out_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(file.filename or "clip.mp4").suffix.lower() or ".mp4"
    if ext not in (".mp4", ".mov", ".mkv", ".webm", ".avi"):
        ext = ".mp4"
    raw_upload = out_dir / f"upload_tmp_{db.new_id('up')}{ext}"
    dst_mp4 = out_dir / f"take_{next_ver:03d}.mp4"

    try:
        async with aiofiles.open(raw_upload, "wb") as f:
            while True:
                buf = await file.read(1024 * 1024)
                if not buf:
                    break
                await f.write(buf)

        src_clip_str = chunk.get("source_clip_av_path") or chunk.get("source_clip_raw_path")
        src_clip_path = Path(src_clip_str) if src_clip_str and Path(src_clip_str).is_file() else None
        src_ep_str = proj.get("source_video_path")
        src_ep_path = Path(src_ep_str) if src_ep_str and Path(src_ep_str).is_file() else None

        await asyncio.to_thread(
            media.finalize_rendered_chunk,
            raw_upload,
            src_ep_path,
            float(chunk.get("start_sec") or 0.0),
            float(chunk.get("duration_sec") or 0.0),
            int(chunk.get("original_frame_count") or 1),
            int(proj.get("width") or 960),
            int(proj.get("height") or 720),
            float(proj.get("effective_fps") or 16.0),
            dst_mp4,
            14,
            None,
            0.0,
            False,
            "mkl",
            src_clip_path,
        )

        verification: Dict[str, Any] = {}
        if src_clip_path is not None:
            try:
                verification = await asyncio.to_thread(restyle_vfx.verify_video_take, src_clip_path, dst_mp4)
            except Exception as exc:
                verification = {"ok": False, "summary": f"Verification error: {exc}", "issues": {"error": str(exc)}}
    finally:
        raw_upload.unlink(missing_ok=True)

    clean_source = "google_flow" if str(source_label or "").strip().lower() == "google_flow" else "external_vfx"
    take_id = db.new_id("vt")
    params_obj: Dict[str, Any] = {
        "source": clean_source,
        "original_filename": file.filename or "clip.mp4",
    }
    if verification:
        params_obj["vfx_verify"] = {
            "ok": bool(verification.get("ok")),
            "timing_ok": bool(verification.get("timing_ok")),
            "geometry_ok": bool(verification.get("geometry_ok")),
            "color_ok": bool(verification.get("color_ok")),
            "audio_ok": bool(verification.get("audio_ok")),
            "frames_compared": int(verification.get("frames_compared") or 0),
            "issues": verification.get("issues") or {},
            "summary": verification.get("summary") or "",
            "checked_at": db.utc_now(),
        }

    with db.db_conn() as conn:
        auto_kf_id = restyle_vfx.ensure_keyframe_take_from_video(
            conn,
            work_dir,
            chunk,
            dst_mp4,
            source_type="external_vfx",
            model_id="external_vfx",
            prompt_used=f"Extracted from imported clip ({file.filename or 'clip.mp4'})",
        )
        conn.execute("UPDATE video_takes SET is_active = 0 WHERE chunk_id = ?", (chunk_id,))
        conn.execute(
            """
            INSERT INTO video_takes (
                id, chunk_id, version, model_id, file_path, keyframe_take_id,
                prompt_used, neg_prompt_used, params_json, is_favorite, is_active, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                take_id,
                chunk_id,
                next_ver,
                clean_source,
                str(dst_mp4),
                auto_kf_id,
                f"Imported {'Google Flow' if clean_source == 'google_flow' else 'external'} clip ({file.filename or 'clip.mp4'})",
                "",
                json.dumps(params_obj),
                0,
                1,
                db.utc_now(),
            ),
        )
        # Mark downstream chained sub-chunk stale if it chains from this chunk
        conn.execute(
            """
            UPDATE chunks
            SET continuity_stale = 1
            WHERE project_id = ? AND scene_index = ? AND sub_chunk_index = ? AND continuity_mode = 'chain'
            """,
            (chunk["project_id"], chunk["scene_index"], int(chunk["sub_chunk_index"]) + 1),
        )
        hydrated = _hydrate_chunks(chunk["project_id"], conn, chunk_id_filter=chunk_id)[0]

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub:
        await ws_hub.broadcast("chunk_updated", {"project_id": chunk["project_id"], "chunk_id": chunk_id})

    return {
        "take_id": take_id,
        "version": next_ver,
        "verification": verification,
        "chunk": hydrated,
    }


@router.post("/projects/{project_id}/jobs/vfx-restyle")
async def queue_vfx_restyle_jobs(project_id: str, body: QueueVfxRestyleRequest, request: Request):
    caps = await asyncio.to_thread(restyle_vfx.get_capabilities)
    if not caps["local_worker_ready"]:
        raise HTTPException(
            status_code=400,
            detail="Local cinematic-restyle worker missing required tools (ffmpeg/ffprobe/scipy/cv2).",
        )
    vfx_cap = frontier.resolve_capability_provider("code_vfx")
    if not vfx_cap.get("available"):
        raise HTTPException(
            status_code=400,
            detail="Frontier Code-VFX is disabled or unauthenticated. Check ⚙ Studio Settings -> Frontier Providers, or use Local Flow-VFX.",
        )
    vfx_provider = str(vfx_cap.get("provider") or "openai")
    if vfx_provider == "openai" and not caps["astra_codex_ready"]:
        raise HTTPException(
            status_code=400,
            detail="Subscription GPT-6.3 Astra (`codex` CLI + `codex login`) is required for OpenAI Code-VFX, or switch Code-VFX to Google Gemini in Studio Settings.",
        )

    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        placeholders = ",".join("?" for _ in body.chunk_ids)
        rows = conn.execute(
            f"SELECT * FROM chunks WHERE project_id = ? AND id IN ({placeholders}) ORDER BY chunk_index ASC",
            [project_id, *body.chunk_ids],
        ).fetchall()

    if not rows:
        raise HTTPException(status_code=404, detail="No matching chunks found")

    batch_id = db.new_id("batch")
    job_manager = request.app.state.job_manager
    queued: List[Dict[str, Any]] = []
    eff_model_id = "gemini_vfx" if vfx_provider == "google" else "astra_vfx"
    eff_label = "Gemini Code-VFX" if vfx_provider == "google" else "Astra Code-VFX"
    for r in rows:
        c = dict(r)
        job = await job_manager.enqueue_job(
            project_id=project_id,
            batch_id=batch_id,
            job_type="vfx_restyle",
            model_id=eff_model_id,
            chunk_id=c["id"],
            chunk_index=c["chunk_index"],
            stage_label=f"Queued {eff_label} #{c['chunk_index']:04d}",
            payload={
                "custom_brief": body.custom_brief,
                "timeout_sec": body.timeout_sec,
                "vfx_provider": vfx_provider,
                "vfx_model": vfx_cap.get("model"),
            },
        )
        queued.append(job)

    return {"batch_id": batch_id, "queued_count": len(queued), "jobs": queued}


@router.post("/projects/{project_id}/jobs/local-vfx")
async def queue_local_vfx_jobs(project_id: str, body: QueueLocalVfxRequest, request: Request):
    """Queue 100% local zero-subscription Flow-VFX jobs (FLUX.2/Qwen key states + bidirectional DIS optical flow)."""
    caps = await asyncio.to_thread(restyle_vfx.get_capabilities)
    if not caps["local_worker_ready"]:
        raise HTTPException(
            status_code=400,
            detail="Local VFX worker missing required tools (ffmpeg/ffprobe/scipy/cv2).",
        )

    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        placeholders = ",".join("?" for _ in body.chunk_ids)
        rows = conn.execute(
            f"SELECT * FROM chunks WHERE project_id = ? AND id IN ({placeholders}) ORDER BY chunk_index ASC",
            [project_id, *body.chunk_ids],
        ).fetchall()

    if not rows:
        raise HTTPException(status_code=404, detail="No matching chunks found")

    batch_id = db.new_id("batch")
    job_manager = request.app.state.job_manager
    queued: List[Dict[str, Any]] = []
    for r in rows:
        c = dict(r)
        job = await job_manager.enqueue_job(
            project_id=project_id,
            batch_id=batch_id,
            job_type="local_vfx",
            model_id="local_vfx",
            chunk_id=c["id"],
            chunk_index=c["chunk_index"],
            stage_label=f"Queued Local Flow-VFX #{c['chunk_index']:04d} (0 cloud tokens)",
            payload={
                "model_id": body.model_id,
                "max_keys": body.max_keys,
                "steps": body.steps,
                "reuse_active_keyframe": body.reuse_active_keyframe,
                "quality_preset": body.quality_preset,
                "custom_brief": body.custom_brief,
            },
        )
        queued.append(job)

    return {"batch_id": batch_id, "queued_count": len(queued), "jobs": queued}
