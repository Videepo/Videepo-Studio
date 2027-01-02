from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse

from .. import db, timeline_export, transcriber
from ..models import MergeCreateRequest, TimelineExportRequest

router = APIRouter(prefix="/api/v1", tags=["merges"])


def _format_merge(row: Dict[str, Any]) -> Dict[str, Any]:
    d = dict(row)
    d["chunk_indices"] = db.parse_json_col(d.pop("chunk_indices_json", "[]"), [])
    d["video_take_ids"] = db.parse_json_col(d.pop("video_take_ids_json", "[]"), [])
    d["is_contiguous"] = bool(d.get("is_contiguous", 0))
    return d


@router.get("/projects/{project_id}/merges")
async def list_merges(project_id: str):
    with db.db_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM merges WHERE project_id = ? ORDER BY created_at DESC",
            (project_id,),
        ).fetchall()
        return [_format_merge(dict(r)) for r in rows]


@router.post("/projects/{project_id}/merges")
async def create_merge(project_id: str, body: MergeCreateRequest, request: Request):
    with db.db_conn() as conn:
        proj = conn.execute("SELECT id, name FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")

        if body.scope in ("selected", "custom"):
            if not body.chunk_ids:
                raise HTTPException(status_code=400, detail="Select at least one rendered chunk to merge")
            placeholders = ",".join("?" for _ in body.chunk_ids)
            rows = conn.execute(
                f"""
                SELECT c.id, c.chunk_index FROM chunks c
                LEFT JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1
                WHERE c.project_id = ? AND c.id IN ({placeholders})
                  AND (vt.id IS NOT NULL OR COALESCE(c.processing_policy, 'render') = 'passthrough_credits')
                ORDER BY c.chunk_index ASC
                """,
                [project_id, *body.chunk_ids],
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT c.id, c.chunk_index FROM chunks c
                LEFT JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1
                WHERE c.project_id = ?
                  AND (vt.id IS NOT NULL OR COALESCE(c.processing_policy, 'render') = 'passthrough_credits')
                ORDER BY c.chunk_index ASC
                """,
                (project_id,),
            ).fetchall()

        if not rows:
            raise HTTPException(status_code=400, detail="No rendered video chunks found in selection")

        ordered_ids = [r["id"] for r in rows]
        ordered_indices = [int(r["chunk_index"]) for r in rows]
        count_row = conn.execute("SELECT COUNT(*) AS n FROM merges WHERE project_id = ?", (project_id,)).fetchone()
        next_num = (int(count_row["n"]) + 1) if count_row else 1

    if body.name and body.name.strip():
        merge_name = body.name.strip()
    elif body.scope == "all_rendered":
        merge_name = f"Cut v{next_num} (All {len(ordered_indices)} rendered)"
    else:
        lo, hi = ordered_indices[0], ordered_indices[-1]
        merge_name = f"Spot Cut v{next_num} (#{lo:04d}–#{hi:04d}, {len(ordered_indices)} chunks)"

    job_manager = request.app.state.job_manager
    job = await job_manager.enqueue_job(
        project_id=project_id,
        job_type="merge",
        stage_label=f"Queued merge: {merge_name}",
        payload={"chunk_ids": ordered_ids, "name": merge_name, "crf": body.crf},
    )
    return {"job": job, "chunk_indices": ordered_indices}


@router.delete("/merges/{merge_id}")
async def delete_merge(merge_id: str):
    with db.db_conn() as conn:
        row = conn.execute(
            "SELECT m.*, p.work_dir FROM merges m JOIN projects p ON p.id = m.project_id WHERE m.id = ?",
            (merge_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Merge not found")
        d = dict(row)
        conn.execute("DELETE FROM merges WHERE id = ?", (merge_id,))

    for key in ("rendered_path", "source_ref_path"):
        try:
            fp = Path(d[key])
            if fp.resolve().is_relative_to(Path(d["work_dir"]).resolve()):
                fp.unlink(missing_ok=True)
        except Exception:
            pass
    return {"deleted": True, "merge_id": merge_id}


def _slugify(name: str) -> str:
    s = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in (name or "videepo_cut").strip())
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_") or "videepo_cut"


@router.post("/projects/{project_id}/merges/export-timeline")
async def export_project_timeline(project_id: str, body: TimelineExportRequest):
    """
    Export rendered chunks (+ optional V1 source ref, optional V3 alternate takes, and
    A1 uncut master audio) as spec-compliant `.otio`, `.fcpxml` (v1.10), or `.edl` (CMX 3600)
    for DaVinci Resolve, Final Cut Pro, Premiere Pro, or Blender VSE.
    """
    with db.db_conn() as conn:
        proj_row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj_row:
            raise HTTPException(status_code=404, detail="Project not found")
        proj = dict(proj_row)

        merge_row: Optional[Dict[str, Any]] = None
        if body.scope == "merge" and body.merge_id:
            mr = conn.execute(
                "SELECT * FROM merges WHERE id = ? AND project_id = ?",
                (body.merge_id, project_id),
            ).fetchone()
            if not mr:
                raise HTTPException(status_code=404, detail="Merge not found")
            merge_row = _format_merge(dict(mr))
            target_indices = [int(i) for i in merge_row["chunk_indices"]]
            if not target_indices:
                raise HTTPException(status_code=400, detail="Merge contains no chunks")
            ph = ",".join("?" for _ in target_indices)
            rows = conn.execute(
                f"""
                SELECT c.*, vt.id AS take_id, vt.version AS take_version, vt.model_id AS take_model_id,
                       vt.file_path AS rendered_path, vt.params_json AS take_params_json,
                       ca.scene_type AS analysis_scene_type
                FROM chunks c
                JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1
                LEFT JOIN chunk_analyses ca ON ca.chunk_id = c.id
                WHERE c.project_id = ? AND c.chunk_index IN ({ph})
                ORDER BY c.chunk_index ASC
                """,
                [project_id, *target_indices],
            ).fetchall()
        elif body.scope == "selected":
            if not body.chunk_ids:
                raise HTTPException(status_code=400, detail="Select at least one rendered chunk to export")
            ph = ",".join("?" for _ in body.chunk_ids)
            rows = conn.execute(
                f"""
                SELECT c.*, vt.id AS take_id, vt.version AS take_version, vt.model_id AS take_model_id,
                       vt.file_path AS rendered_path, vt.params_json AS take_params_json,
                       ca.scene_type AS analysis_scene_type
                FROM chunks c
                JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1
                LEFT JOIN chunk_analyses ca ON ca.chunk_id = c.id
                WHERE c.project_id = ? AND c.id IN ({ph})
                ORDER BY c.chunk_index ASC
                """,
                [project_id, *body.chunk_ids],
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT c.*, vt.id AS take_id, vt.version AS take_version, vt.model_id AS take_model_id,
                       vt.file_path AS rendered_path, vt.params_json AS take_params_json,
                       ca.scene_type AS analysis_scene_type
                FROM chunks c
                LEFT JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1
                LEFT JOIN chunk_analyses ca ON ca.chunk_id = c.id
                WHERE c.project_id = ?
                  AND (vt.id IS NOT NULL OR COALESCE(c.processing_policy, 'render') = 'passthrough_credits')
                ORDER BY c.chunk_index ASC
                """,
                (project_id,),
            ).fetchall()

        if not rows:
            raise HTTPException(status_code=400, detail="No rendered video chunks available to export")

        items: List[Dict[str, Any]] = []
        for r in rows:
            rd = dict(r)
            alt_path: Optional[str] = None
            alt_ver: Optional[int] = None
            if body.include_alt_takes:
                alt = conn.execute(
                    """
                    SELECT file_path, version FROM video_takes
                    WHERE chunk_id = ? AND is_active = 0
                    ORDER BY is_favorite DESC, version DESC
                    LIMIT 1
                    """,
                    (rd["id"],),
                ).fetchone()
                if alt:
                    alt_path = alt["file_path"]
                    alt_ver = int(alt["version"])
            src_clip_fallback = rd.get("source_clip_av_path") or rd.get("source_clip_raw_path") or ""
            items.append(
                {
                    "chunk_index": int(rd["chunk_index"]),
                    "scene_index": int(rd["scene_index"]),
                    "start_sec": float(rd["start_sec"]),
                    "end_sec": float(rd["end_sec"]),
                    "duration_sec": float(rd["duration_sec"]),
                    "original_frame_count": int(rd["original_frame_count"]),
                    "source_clip_path": src_clip_fallback,
                    "rendered_path": rd["rendered_path"] or src_clip_fallback,
                    "take_id": rd["take_id"] or "passthrough_credits",
                    "take_version": int(rd["take_version"] or 0),
                    "model_id": rd["take_model_id"] or "passthrough_credits",
                    "params": db.parse_json_col(rd.get("take_params_json"), {}),
                    "scene_type": rd.get("analysis_scene_type") or "",
                    "dialogue_text": rd.get("dialogue_text") or "",
                    "alt_rendered_path": alt_path,
                    "alt_take_version": alt_ver,
                }
            )

    tl_name = (
        (body.name or "").strip()
        or (merge_row["name"] if merge_row else None)
        or f"{proj['name']} ({len(items)} chunks)"
    )
    fps = float(proj.get("effective_fps") or 16.0)
    width = int(proj.get("width") or 960)
    height = int(proj.get("height") or 720)
    src_ep = proj.get("source_video_path")

    if body.format == "otio":
        content = timeline_export.build_otio_json(
            timeline_name=tl_name,
            items=items,
            fps=fps,
            width=width,
            height=height,
            source_episode_path=src_ep,
            include_source_track=body.include_source_track,
            include_alt_takes=body.include_alt_takes,
            preserve_episode_timecode=body.preserve_episode_timecode,
        )
        ext = "otio"
        mime = "application/json"
    elif body.format == "edl":
        content = timeline_export.build_edl_str(
            timeline_name=tl_name,
            items=items,
            fps=fps,
            preserve_episode_timecode=body.preserve_episode_timecode,
        )
        ext = "edl"
        mime = "text/plain; charset=utf-8"
    else:
        content = timeline_export.build_fcpxml_str(
            timeline_name=tl_name,
            items=items,
            fps=fps,
            width=width,
            height=height,
            source_episode_path=src_ep,
            include_source_track=body.include_source_track,
            include_alt_takes=body.include_alt_takes,
            preserve_episode_timecode=body.preserve_episode_timecode,
        )
        ext = "fcpxml"
        mime = "application/xml"

    export_dir = Path(proj["work_dir"]) / "merges" / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    slug = _slugify(tl_name)
    out_file = export_dir / f"{slug}.{ext}"
    out_file.write_text(content, encoding="utf-8")

    return FileResponse(
        path=str(out_file),
        media_type=mime,
        filename=f"{slug}.{ext}",
    )


@router.get("/merges/{merge_id}/subtitles.srt")
async def download_merge_subtitles_srt(merge_id: str):
    """Build and download a time-shifted `.srt` subtitle file synced 1:1 to a merged cut."""
    with db.db_conn() as conn:
        mrow = conn.execute("SELECT * FROM merges WHERE id = ?", (merge_id,)).fetchone()
        if not mrow:
            raise HTTPException(status_code=404, detail="Merge not found")
        merge = _format_merge(dict(mrow))
        indices = [int(i) for i in merge["chunk_indices"]]
        if not indices:
            raise HTTPException(status_code=400, detail="Merge contains no chunks")
        ph = ",".join("?" for _ in indices)
        rows = conn.execute(
            f"""
            SELECT id, chunk_index, duration_sec, dialogue_text, dialogue_segments_json
            FROM chunks
            WHERE project_id = ? AND chunk_index IN ({ph})
            ORDER BY chunk_index ASC
            """,
            [merge["project_id"], *indices],
        ).fetchall()

    ordered_chunks = []
    for r in rows:
        d = dict(r)
        d["dialogue_segments"] = db.parse_json_col(d.pop("dialogue_segments_json", "[]"), [])
        ordered_chunks.append(d)

    srt_content = transcriber.build_subset_srt(ordered_chunks)
    if not srt_content.strip():
        raise HTTPException(status_code=404, detail="No dialogue transcript found for the chunks in this merge")

    slug = _slugify(merge["name"])
    return PlainTextResponse(
        content=srt_content,
        headers={"Content-Disposition": f'attachment; filename="{slug}.srt"'},
    )
