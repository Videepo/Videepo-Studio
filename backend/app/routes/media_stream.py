from __future__ import annotations

import asyncio
import mimetypes
from pathlib import Path
from typing import Iterator, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

from .. import config, db, media

router = APIRouter(prefix="/api/v1/media", tags=["media"])


def _iter_file_range(file_path: Path, start: int, end: int, chunk_size: int = 256 * 1024) -> Iterator[bytes]:
    with file_path.open("rb") as f:
        f.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            data = f.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


def serve_video_range(request: Request, file_path: Path) -> StreamingResponse | FileResponse:
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"Media file not found: {file_path.name}")

    file_size = file_path.stat().st_size
    content_type, _ = mimetypes.guess_type(str(file_path))
    if not content_type:
        content_type = "video/mp4"

    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(
            path=str(file_path),
            media_type=content_type,
            headers={"Accept-Ranges": "bytes"},
        )

    try:
        units, rng = range_header.strip().split("=", 1)
        if units != "bytes":
            raise ValueError("Unsupported range unit")
        start_s, end_s = rng.split("-", 1)
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else file_size - 1
    except Exception:
        raise HTTPException(status_code=416, detail="Invalid Range header")

    if start >= file_size or end < start:
        raise HTTPException(status_code=416, detail="Range not satisfiable")
    end = min(end, file_size - 1)
    content_length = end - start + 1

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(content_length),
    }
    return StreamingResponse(
        _iter_file_range(file_path, start, end),
        status_code=206,
        media_type=content_type,
        headers=headers,
    )


def _resolve(raw: Optional[str]) -> Optional[Path]:
    return config.resolve_storage_path(raw)


@router.get("/source/{project_id}")
async def stream_source_video(project_id: str, request: Request):
    with db.db_conn() as conn:
        row = conn.execute("SELECT source_video_path FROM projects WHERE id = ?", (project_id,)).fetchone()
    p = _resolve(row["source_video_path"]) if row and row["source_video_path"] else None
    if not p:
        raise HTTPException(status_code=404, detail="Project has no source video")
    return serve_video_range(request, p)


@router.get("/chunk-source/{chunk_id}")
async def stream_chunk_source(chunk_id: str, request: Request):
    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT c.*, p.source_video_path, p.work_dir
            FROM chunks c
            JOIN projects p ON p.id = c.project_id
            WHERE c.id = ?
            """,
            (chunk_id,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Chunk not found")
    d = dict(row)

    av_p = _resolve(d.get("source_clip_av_path"))
    if av_p and av_p.is_file():
        return serve_video_range(request, av_p)

    raw_p = _resolve(d.get("source_clip_raw_path"))
    if not raw_p or not raw_p.is_file():
        raise HTTPException(status_code=404, detail="Chunk source video missing on disk")

    work_dir_p = _resolve(d["work_dir"]) or Path(d["work_dir"])
    dst_av = work_dir_p / "chunks" / f"chunk_{chunk_id}_av.mp4"
    src_ep = _resolve(d["source_video_path"]) if d.get("source_video_path") else None
    resolved = await asyncio.to_thread(
        media.ensure_chunk_av_clip,
        src_ep,
        raw_p,
        float(d["start_sec"]),
        float(d["duration_sec"]),
        dst_av,
    )
    if resolved == dst_av:
        with db.db_conn() as conn:
            conn.execute("UPDATE chunks SET source_clip_av_path = ? WHERE id = ?", (str(dst_av), chunk_id))
    return serve_video_range(request, resolved)


@router.get("/chunk-keyframe/{chunk_id}")
async def get_chunk_source_keyframe(chunk_id: str):
    with db.db_conn() as conn:
        row = conn.execute("SELECT source_keyframe_path FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
    if not row or not row["source_keyframe_path"]:
        raise HTTPException(status_code=404, detail="Source keyframe not found")
    p = _resolve(row["source_keyframe_path"])
    if not p or not p.is_file():
        raise HTTPException(status_code=404, detail="Source keyframe file missing on disk")
    return FileResponse(str(p), media_type="image/png", headers={"Cache-Control": "no-cache"})


@router.get("/keyframe-take/{take_id}")
async def get_keyframe_take_image(take_id: str):
    with db.db_conn() as conn:
        row = conn.execute("SELECT file_path FROM keyframe_takes WHERE id = ?", (take_id,)).fetchone()
    if not row or not row["file_path"]:
        raise HTTPException(status_code=404, detail="Keyframe take not found")
    p = _resolve(row["file_path"])
    if not p or not p.is_file():
        raise HTTPException(status_code=404, detail="Keyframe take file missing on disk")
    return FileResponse(str(p), media_type="image/png", headers={"Cache-Control": "no-cache"})


@router.get("/video-take/{take_id}/poster")
async def get_video_take_poster(take_id: str):
    """Return cached Frame 0 JPEG of a rendered video take for Swimlane 3 & Mobile tiles."""
    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT vt.id, vt.file_path, p.work_dir
            FROM video_takes vt
            JOIN chunks c ON c.id = vt.chunk_id
            JOIN projects p ON p.id = c.project_id
            WHERE vt.id = ?
            """,
            (take_id,),
        ).fetchone()
    if not row or not row["file_path"]:
        raise HTTPException(status_code=404, detail="Video take not found")
    vid_path = _resolve(row["file_path"])
    if not vid_path or not vid_path.is_file():
        raise HTTPException(status_code=404, detail="Video take file missing on disk")

    work_dir_p = _resolve(row["work_dir"]) or Path(row["work_dir"])
    poster_dir = work_dir_p / "rendered_clips" / "poster_cache"
    poster_path = poster_dir / f"{take_id}_f0.jpg"

    needs_extract = (
        not poster_path.is_file()
        or poster_path.stat().st_size < 100
        or poster_path.stat().st_mtime < vid_path.stat().st_mtime
    )
    if needs_extract:
        def _extract() -> None:
            import subprocess
            poster_dir.mkdir(parents=True, exist_ok=True)
            tmp_out = poster_dir / f"{take_id}_f0.tmp.jpg"
            subprocess.check_call(
                [
                    media.find_ffmpeg(),
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(vid_path),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "3",
                    str(tmp_out),
                ]
            )
            tmp_out.replace(poster_path)

        try:
            await asyncio.to_thread(_extract)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to extract video poster: {exc}")

    return FileResponse(
        str(poster_path),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.get("/video-take/{take_id}")
async def stream_video_take(take_id: str, request: Request):
    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT vt.id, vt.file_path, c.chunk_index, c.start_sec, c.duration_sec,
                   p.source_video_path, p.work_dir
            FROM video_takes vt
            JOIN chunks c ON c.id = vt.chunk_id
            JOIN projects p ON p.id = c.project_id
            WHERE vt.id = ?
            """,
            (take_id,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Video take not found")
    d = dict(row)
    vid_path = _resolve(d["file_path"])
    if not vid_path or not vid_path.is_file():
        raise HTTPException(status_code=404, detail="Video take file missing on disk")

    has_aud = await asyncio.to_thread(media.has_audio_stream, vid_path)
    src_ep = _resolve(d.get("source_video_path"))
    if not has_aud and src_ep and src_ep.is_file():
        work_dir_p = _resolve(d["work_dir"]) or Path(d["work_dir"])
        cached_av = work_dir_p / "rendered_clips" / "av_cache" / f"{take_id}_av.mp4"
        resolved = await asyncio.to_thread(
            media.ensure_chunk_av_clip,
            src_ep,
            vid_path,
            float(d["start_sec"]),
            float(d["duration_sec"]),
            cached_av,
        )
        return serve_video_range(request, resolved)

    return serve_video_range(request, vid_path)


@router.get("/asset/{asset_id}")
async def get_asset_image(asset_id: str):
    with db.db_conn() as conn:
        row = conn.execute("SELECT file_path FROM assets WHERE id = ?", (asset_id,)).fetchone()
    if not row or not row["file_path"]:
        raise HTTPException(status_code=404, detail="Asset not found")
    p = _resolve(row["file_path"])
    if not p or not p.is_file():
        raise HTTPException(status_code=404, detail="Asset file missing on disk")
    ctype, _ = mimetypes.guess_type(str(p))
    return FileResponse(str(p), media_type=ctype or "image/png")


@router.get("/character-media/{media_id}")
async def get_character_media_image(media_id: str):
    with db.db_conn() as conn:
        row = conn.execute("SELECT file_path FROM character_media WHERE id = ?", (media_id,)).fetchone()
    if not row or not row["file_path"]:
        raise HTTPException(status_code=404, detail="Character media not found")
    p = _resolve(row["file_path"])
    if not p or not p.is_file():
        raise HTTPException(status_code=404, detail="Character media file missing on disk")
    ctype, _ = mimetypes.guess_type(str(p))
    return FileResponse(str(p), media_type=ctype or "image/png", headers={"Cache-Control": "no-cache"})


@router.get("/sighting/{sighting_id}")
async def get_sighting_image(sighting_id: str, mode: str = "crop"):
    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT s.crop_path, s.full_frame_path, c.source_keyframe_path
            FROM character_sightings s
            LEFT JOIN chunks c ON c.id = s.chunk_id
            WHERE s.id = ?
            """,
            (sighting_id,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Sighting not found")
    if mode == "full":
        path_str = row["full_frame_path"] or row["source_keyframe_path"] or row["crop_path"]
    else:
        path_str = row["crop_path"] or row["full_frame_path"] or row["source_keyframe_path"]
    if not path_str:
        raise HTTPException(status_code=404, detail="Sighting image not found")
    p = _resolve(path_str)
    if not p or not p.is_file():
        raise HTTPException(status_code=404, detail="Sighting image missing on disk")
    ctype, _ = mimetypes.guess_type(str(p))
    return FileResponse(str(p), media_type=ctype or "image/png", headers={"Cache-Control": "no-cache"})


@router.get("/merge/{merge_id}/{variant}")
async def stream_merge_video(merge_id: str, variant: str, request: Request):
    if variant not in ("rendered", "source_ref"):
        raise HTTPException(status_code=400, detail="variant must be 'rendered' or 'source_ref'")
    col = "rendered_path" if variant == "rendered" else "source_ref_path"
    with db.db_conn() as conn:
        row = conn.execute(f"SELECT {col} AS fp FROM merges WHERE id = ?", (merge_id,)).fetchone()
    p = _resolve(row["fp"]) if row and row["fp"] else None
    if not p:
        raise HTTPException(status_code=404, detail="Merge not found")
    return serve_video_range(request, p)


@router.get("/dojo-trial/{trial_id}")
async def get_dojo_trial_media(trial_id: str, request: Request, chunk_id: Optional[str] = None):
    with db.db_conn() as conn:
        row = conn.execute("SELECT stage, outputs_json FROM dojo_trials WHERE id = ?", (trial_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Dojo trial not found")
    outputs = db.parse_json_col(row["outputs_json"], [])
    chosen = None
    if chunk_id:
        chosen = next((o for o in outputs if o.get("chunk_id") == chunk_id), None)
    if not chosen and outputs:
        chosen = outputs[0]
    if not chosen or not chosen.get("output_path"):
        raise HTTPException(status_code=404, detail="Dojo trial output missing")
    p = _resolve(chosen["output_path"])
    if not p or not p.is_file():
        raise HTTPException(status_code=404, detail="Dojo trial output file missing on disk")
    if row["stage"] == "video":
        return serve_video_range(request, p)
    ctype, _ = mimetypes.guess_type(str(p))
    return FileResponse(str(p), media_type=ctype or "image/png", headers={"Cache-Control": "no-cache"})


@router.get("/dojo-trial/{trial_id}/sheet")
async def get_dojo_trial_sheet(trial_id: str):
    with db.db_conn() as conn:
        row = conn.execute("SELECT comparison_sheet_path FROM dojo_trials WHERE id = ?", (trial_id,)).fetchone()
    if not row or not row["comparison_sheet_path"]:
        raise HTTPException(status_code=404, detail="Comparison sheet not found")
    p = _resolve(row["comparison_sheet_path"])
    if not p or not p.is_file():
        raise HTTPException(status_code=404, detail="Comparison sheet missing on disk")
    return FileResponse(str(p), media_type="image/jpeg", headers={"Cache-Control": "no-cache"})
