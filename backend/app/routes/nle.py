from __future__ import annotations

import asyncio
import json
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .. import characters_service, config, db, media, style_shift

router = APIRouter(prefix="/api/v1", tags=["nle"])


class NleClipItem(BaseModel):
    id: str
    chunk_id: str
    chunk_index: int
    scene_index: int = 1
    video_take_id: Optional[str] = None
    in_frame: int = Field(..., ge=0)
    out_frame: int = Field(..., gt=0)
    source_frames: int = Field(..., gt=0)
    label: str = ""
    transition_in_type: Literal["none", "cross_dissolve"] = "none"
    transition_in_frames: int = Field(default=0, ge=0, le=48)


class NleLayerItem(BaseModel):
    id: str
    track: str = "G2"
    label: str = "Isolated Layer"
    source_chunk_id: Optional[str] = None
    source_chunk_index: Optional[int] = None
    file_name: str
    start_frame: int = Field(..., ge=0)
    dur_frames: int = Field(..., gt=0)
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    visible: bool = True
    mode: str = "subject_matte"


class NleRevisionCommitRequest(BaseModel):
    summary: str = Field(default="Edit cut", max_length=200)
    sync_lock: Optional[bool] = None
    items: List[NleClipItem]
    layers: Optional[List[NleLayerItem]] = None


class NleExtractLayerRequest(BaseModel):
    chunk_id: str
    video_take_id: Optional[str] = None
    in_frame: int = Field(default=0, ge=0)
    out_frame: Optional[int] = None
    start_frame: int = Field(default=0, ge=0)
    track: str = "G2"
    mode: Literal["subject_matte", "luma_vfx", "chroma_key", "sam3_prompt"] = "subject_matte"
    threshold: float = Field(default=0.22, ge=0.02, le=0.85)
    feather_px: int = Field(default=4, ge=0, le=20)
    key_color: str = "0x00FF00"
    mask_prompt: Optional[str] = None
    label: Optional[str] = None


class NleStyleShiftBeat(BaseModel):
    start_frame: int = Field(..., ge=0)
    end_frame: int = Field(..., gt=0)
    style_profile_id: str = ""
    reuse_base: bool = False


class NleStyleShiftRequest(BaseModel):
    chunk_id: str
    video_take_id: Optional[str] = None
    in_frame: Optional[int] = Field(default=None, ge=0)
    out_frame: Optional[int] = Field(default=None, gt=0)
    start_frame: Optional[int] = Field(default=None, ge=0)
    track: str = "G2"
    output_target: Literal["layer", "video_take"] = "layer"
    scope: Literal["full_frame", "sam3_mask", "sam3_replace"] = "sam3_mask"
    mask_prompt: Optional[str] = None
    source_mask_prompt: Optional[str] = None
    target_mask_prompt: Optional[str] = None
    replacement_prompt: Optional[str] = None
    replacement_character_form_id: Optional[str] = None
    auto_clean_plate: bool = True
    clean_plate_dilate_px: int = Field(default=16, ge=4, le=48)
    blocking_mode: Literal["auto", "blender_3d", "motion_guide_2d"] = "auto"
    occluder_mask_prompt: Optional[str] = None
    prop_shape: Literal["auto", "wheel", "box", "cylinder"] = "auto"
    mask_source: Literal["base_render", "source_clip", "composite"] = "base_render"
    threshold: float = Field(default=0.40, ge=0.05, le=0.95)
    feather_px: int = Field(default=3, ge=0, le=20)
    dilate_px: int = Field(default=1, ge=-10, le=12)
    transition: Literal["hard_cut", "flash_pop", "ripple_wipe"] = "hard_cut"
    transition_frames: int = Field(default=4, ge=1, le=16)
    beats: List[NleStyleShiftBeat] = Field(default_factory=list)
    label: Optional[str] = None


class NleStyleShiftMaskPreviewRequest(BaseModel):
    chunk_id: str
    video_take_id: Optional[str] = None
    in_frame: int = Field(default=0, ge=0)
    out_frame: Optional[int] = Field(default=None, gt=0)
    mask_prompt: str = Field(..., min_length=1, max_length=240)
    mask_source: Literal["base_render", "source_clip", "composite"] = "base_render"
    threshold: float = Field(default=0.40, ge=0.05, le=0.95)


class NleRenderRevisionRequest(BaseModel):
    name: Optional[str] = None
    crf: int = Field(default=16, ge=10, le=28)


def _fps_to_rational(fps: float) -> tuple[int, int]:
    if abs(fps - 29.97) < 0.05:
        return 30000, 1001
    if abs(fps - 23.976) < 0.05:
        return 24000, 1001
    if abs(fps - 59.94) < 0.05:
        return 60000, 1001
    frac = Fraction(max(1.0, float(fps))).limit_denominator(1001)
    return int(frac.numerator), int(frac.denominator)


def _proxy_dir(work_dir: Path) -> Path:
    return work_dir / "nle_cache" / "proxies"


def _take_proxy_path(work_dir: Path, take_id: str) -> Path:
    return _proxy_dir(work_dir) / f"take_{take_id}_540p.mp4"


def _source_proxy_path(work_dir: Path, chunk_id: str) -> Path:
    return _proxy_dir(work_dir) / f"src_{chunk_id}_540p.mp4"


def _waveform_cache_path(work_dir: Path) -> Path:
    return work_dir / "nle_cache" / "waveform_peaks.json"


def _layers_dir(work_dir: Path) -> Path:
    return work_dir / "nle_cache" / "layers"


def _build_initial_timeline(conn, project_id: str) -> Dict[str, Any]:
    """Bootstrap V1 clip items from the project's chunks & active video takes (exact integer frames)."""
    c_rows = conn.execute(
        """
        SELECT c.id, c.chunk_index, c.scene_index, c.original_frame_count, c.start_sec, c.duration_sec,
               (SELECT vt.id FROM video_takes vt WHERE vt.chunk_id = c.id AND vt.is_active = 1 ORDER BY vt.version DESC LIMIT 1) AS active_take_id
        FROM chunks c
        WHERE c.project_id = ?
        ORDER BY c.chunk_index ASC
        """,
        (project_id,),
    ).fetchall()

    items: List[Dict[str, Any]] = []
    for r in c_rows:
        n_frames = max(1, int(r["original_frame_count"] or 1))
        items.append({
            "id": f"clip_{r['id']}",
            "chunk_id": r["id"],
            "chunk_index": int(r["chunk_index"]),
            "scene_index": int(r["scene_index"] or 1),
            "video_take_id": r["active_take_id"],
            "in_frame": 0,
            "out_frame": n_frames,
            "source_frames": n_frames,
            "label": f"#{int(r['chunk_index']):04d}",
            "transition_in_type": "none",
            "transition_in_frames": 0,
        })
    return {"version": 1, "items": items}


def _ensure_sequence(conn, proj: Dict[str, Any]) -> tuple[Dict[str, Any], Dict[str, Any]]:
    project_id = proj["id"]
    seq = db.row_to_dict(
        conn.execute("SELECT * FROM edit_sequences WHERE project_id = ?", (project_id,)).fetchone()
    )
    if seq and seq.get("current_revision_id"):
        rev = db.row_to_dict(
            conn.execute("SELECT * FROM edit_revisions WHERE id = ?", (seq["current_revision_id"],)).fetchone()
        )
        if rev:
            return seq, rev

    now = db.utc_now()
    fps_num, fps_den = _fps_to_rational(float(proj.get("effective_fps") or 16.0))
    seq_id = seq["id"] if seq else db.new_id("eseq")
    rev_id = db.new_id("erev")
    timeline = _build_initial_timeline(conn, project_id)

    if not seq:
        conn.execute(
            """
            INSERT INTO edit_sequences (
                id, project_id, name, fps_num, fps_den, sync_lock, current_revision_id, created_at, updated_at
            ) VALUES (?, ?, 'Main Cut', ?, ?, 1, ?, ?, ?)
            """,
            (seq_id, project_id, fps_num, fps_den, rev_id, now, now),
        )
    else:
        conn.execute(
            "UPDATE edit_sequences SET current_revision_id = ?, updated_at = ? WHERE id = ?",
            (rev_id, now, seq_id),
        )

    conn.execute(
        """
        INSERT INTO edit_revisions (
            id, sequence_id, project_id, parent_revision_id, revision_num, summary, timeline_json, created_at
        ) VALUES (?, ?, ?, NULL, 1, 'Initial episode cut', ?, ?)
        """,
        (rev_id, seq_id, project_id, json.dumps(timeline), now),
    )
    seq = db.row_to_dict(conn.execute("SELECT * FROM edit_sequences WHERE id = ?", (seq_id,)).fetchone())
    rev = db.row_to_dict(conn.execute("SELECT * FROM edit_revisions WHERE id = ?", (rev_id,)).fetchone())
    return seq, rev


def _serialize_sequence_state(conn, proj: Dict[str, Any], seq: Dict[str, Any], rev: Dict[str, Any]) -> Dict[str, Any]:
    work_dir = Path(proj["work_dir"])
    rev_num = int(rev["revision_num"])
    total_revs = int(
        conn.execute("SELECT COUNT(*) AS n FROM edit_revisions WHERE sequence_id = ?", (seq["id"],)).fetchone()["n"]
    )
    can_undo = bool(rev.get("parent_revision_id"))
    child_row = conn.execute(
        "SELECT id FROM edit_revisions WHERE sequence_id = ? AND parent_revision_id = ? ORDER BY revision_num DESC LIMIT 1",
        (seq["id"], rev["id"]),
    ).fetchone()
    can_redo = child_row is not None

    # Compute proxy & waveform readiness counts
    active_takes = [
        r["id"]
        for r in conn.execute(
            """
            SELECT vt.id FROM video_takes vt
            JOIN chunks c ON c.id = vt.chunk_id
            WHERE c.project_id = ? AND vt.is_active = 1
            """,
            (proj["id"],),
        ).fetchall()
    ]
    chunk_ids = [
        r["id"]
        for r in conn.execute("SELECT id FROM chunks WHERE project_id = ?", (proj["id"],)).fetchall()
    ]
    proxied_takes = sum(1 for tid in active_takes if _take_proxy_path(work_dir, tid).is_file())
    proxied_sources = sum(1 for cid in chunk_ids if _source_proxy_path(work_dir, cid).is_file())
    has_waveform = _waveform_cache_path(work_dir).is_file()

    timeline = db.parse_json_col(rev.get("timeline_json"), {"version": 1, "items": [], "layers": []})
    items = timeline.get("items") or []
    # Normalize any legacy G1 transparent overlay layers to G2 (since G1 is now Primary Generated Video)
    layers = [
        {**ly, "track": "G2" if str(ly.get("track") or "G2").upper() == "G1" else str(ly.get("track") or "G2").upper()}
        for ly in (timeline.get("layers") or [])
    ]

    # Compute total editorial frames & sync drift vs original chunk catalog
    orig_total_frames = int(
        conn.execute(
            "SELECT COALESCE(SUM(original_frame_count), 0) AS s FROM chunks WHERE project_id = ?",
            (proj["id"],),
        ).fetchone()["s"]
        or 0
    )
    edit_total_frames = sum(max(1, int(it["out_frame"]) - int(it["in_frame"])) for it in items)

    return {
        "sequence": {
            "id": seq["id"],
            "project_id": seq["project_id"],
            "name": seq["name"],
            "fps_num": int(seq["fps_num"]),
            "fps_den": int(seq["fps_den"]),
            "fps": round(float(seq["fps_num"]) / max(1.0, float(seq["fps_den"])), 4),
            "sync_lock": bool(seq.get("sync_lock", 1)),
            "current_revision_id": seq["current_revision_id"],
            "updated_at": seq["updated_at"],
        },
        "revision": {
            "id": rev["id"],
            "revision_num": rev_num,
            "parent_revision_id": rev.get("parent_revision_id"),
            "summary": rev.get("summary") or "",
            "created_at": rev["created_at"],
            "items": items,
            "layers": layers,
            "edit_total_frames": edit_total_frames,
            "orig_total_frames": orig_total_frames,
            "sync_delta_frames": edit_total_frames - orig_total_frames,
        },
        "can_undo": can_undo,
        "can_redo": can_redo,
        "revision_count": total_revs,
        "has_waveform": has_waveform,
        "proxy_stats": {
            "rendered_takes": len(active_takes),
            "proxied_takes": proxied_takes,
            "source_chunks": len(chunk_ids),
            "proxied_sources": proxied_sources,
        },
    }


@router.get("/projects/{project_id}/nle/sequence")
async def get_nle_sequence(project_id: str):
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        seq, rev = _ensure_sequence(conn, proj)
        return _serialize_sequence_state(conn, proj, seq, rev)


@router.post("/projects/{project_id}/nle/revisions")
async def commit_nle_revision(project_id: str, body: NleRevisionCommitRequest):
    if not body.items:
        raise HTTPException(status_code=400, detail="Timeline must contain at least one clip")

    cleaned_items: List[Dict[str, Any]] = []
    for it in body.items:
        if it.out_frame <= it.in_frame:
            raise HTTPException(status_code=400, detail=f"Invalid clip trim range for {it.label or it.id}")
        dur = it.out_frame - it.in_frame
        trans_f = min(int(it.transition_in_frames), max(0, dur // 2)) if it.transition_in_type != "none" else 0
        cleaned_items.append({
            "id": it.id,
            "chunk_id": it.chunk_id,
            "chunk_index": int(it.chunk_index),
            "scene_index": int(it.scene_index),
            "video_take_id": it.video_take_id,
            "in_frame": int(it.in_frame),
            "out_frame": int(it.out_frame),
            "source_frames": max(int(it.source_frames), int(it.out_frame)),
            "label": it.label or f"#{int(it.chunk_index):04d}",
            "transition_in_type": it.transition_in_type if trans_f > 0 else "none",
            "transition_in_frames": trans_f,
        })

    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        seq, cur_rev = _ensure_sequence(conn, proj)
        max_num = int(
            conn.execute(
                "SELECT COALESCE(MAX(revision_num), 0) AS m FROM edit_revisions WHERE sequence_id = ?",
                (seq["id"],),
            ).fetchone()["m"]
            or 0
        )
        cur_tl = db.parse_json_col(cur_rev.get("timeline_json"), {"version": 1, "items": [], "layers": []})
        next_layers = [ly.model_dump() for ly in body.layers] if body.layers is not None else (cur_tl.get("layers") or [])

        new_rev_id = db.new_id("erev")
        now = db.utc_now()
        conn.execute(
            """
            INSERT INTO edit_revisions (
                id, sequence_id, project_id, parent_revision_id, revision_num, summary, timeline_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_rev_id,
                seq["id"],
                project_id,
                cur_rev["id"],
                max_num + 1,
                body.summary.strip() or "Edit cut",
                json.dumps({"version": 1, "items": cleaned_items, "layers": next_layers}),
                now,
            ),
        )
        new_sync_lock = int(seq.get("sync_lock", 1)) if body.sync_lock is None else (1 if body.sync_lock else 0)
        conn.execute(
            "UPDATE edit_sequences SET current_revision_id = ?, sync_lock = ?, updated_at = ? WHERE id = ?",
            (new_rev_id, new_sync_lock, now, seq["id"]),
        )
        seq = db.row_to_dict(conn.execute("SELECT * FROM edit_sequences WHERE id = ?", (seq["id"],)).fetchone())
        rev = db.row_to_dict(conn.execute("SELECT * FROM edit_revisions WHERE id = ?", (new_rev_id,)).fetchone())
        return _serialize_sequence_state(conn, proj, seq, rev)


@router.post("/projects/{project_id}/nle/undo")
async def undo_nle_revision(project_id: str):
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        seq, cur_rev = _ensure_sequence(conn, proj)
        parent_id = cur_rev.get("parent_revision_id")
        if not parent_id:
            return _serialize_sequence_state(conn, proj, seq, cur_rev)
        parent_rev = db.row_to_dict(conn.execute("SELECT * FROM edit_revisions WHERE id = ?", (parent_id,)).fetchone())
        if not parent_rev:
            return _serialize_sequence_state(conn, proj, seq, cur_rev)
        conn.execute(
            "UPDATE edit_sequences SET current_revision_id = ?, updated_at = ? WHERE id = ?",
            (parent_id, db.utc_now(), seq["id"]),
        )
        seq = db.row_to_dict(conn.execute("SELECT * FROM edit_sequences WHERE id = ?", (seq["id"],)).fetchone())
        return _serialize_sequence_state(conn, proj, seq, parent_rev)


@router.post("/projects/{project_id}/nle/redo")
async def redo_nle_revision(project_id: str):
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        seq, cur_rev = _ensure_sequence(conn, proj)
        child_rev = db.row_to_dict(
            conn.execute(
                "SELECT * FROM edit_revisions WHERE sequence_id = ? AND parent_revision_id = ? ORDER BY revision_num DESC LIMIT 1",
                (seq["id"], cur_rev["id"]),
            ).fetchone()
        )
        if not child_rev:
            return _serialize_sequence_state(conn, proj, seq, cur_rev)
        conn.execute(
            "UPDATE edit_sequences SET current_revision_id = ?, updated_at = ? WHERE id = ?",
            (child_rev["id"], db.utc_now(), seq["id"]),
        )
        seq = db.row_to_dict(conn.execute("SELECT * FROM edit_sequences WHERE id = ?", (seq["id"],)).fetchone())
        return _serialize_sequence_state(conn, proj, seq, child_rev)


@router.post("/projects/{project_id}/nle/sync-chunks")
async def sync_nle_with_chunks(project_id: str):
    """Refresh active video_take_id references on the current cut without losing trims/splits/dissolves."""
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        seq, cur_rev = _ensure_sequence(conn, proj)
        timeline = db.parse_json_col(cur_rev.get("timeline_json"), {"version": 1, "items": []})
        items = list(timeline.get("items") or [])

        active_take_by_chunk = {
            r["chunk_id"]: r["id"]
            for r in conn.execute(
                """
                SELECT vt.chunk_id, vt.id FROM video_takes vt
                JOIN chunks c ON c.id = vt.chunk_id
                WHERE c.project_id = ? AND vt.is_active = 1
                """,
                (project_id,),
            ).fetchall()
        }
        valid_chunks = {
            r["id"]: dict(r)
            for r in conn.execute(
                "SELECT id, chunk_index, scene_index, original_frame_count FROM chunks WHERE project_id = ?",
                (project_id,),
            ).fetchall()
        }

        updated_items: List[Dict[str, Any]] = []
        seen_cids = set()
        for it in items:
            cid = it.get("chunk_id")
            if cid not in valid_chunks:
                continue
            seen_cids.add(cid)
            c = valid_chunks[cid]
            new_it = dict(it)
            if not new_it.get("video_take_id") and cid in active_take_by_chunk:
                new_it["video_take_id"] = active_take_by_chunk[cid]
            new_it["chunk_index"] = int(c["chunk_index"])
            new_it["scene_index"] = int(c["scene_index"] or 1)
            updated_items.append(new_it)

        # Append any brand-new chunks (e.g. after catalog split) at the end
        for cid, c in sorted(valid_chunks.items(), key=lambda kv: int(kv[1]["chunk_index"])):
            if cid in seen_cids:
                continue
            nf = max(1, int(c["original_frame_count"] or 1))
            updated_items.append({
                "id": f"clip_{cid}",
                "chunk_id": cid,
                "chunk_index": int(c["chunk_index"]),
                "scene_index": int(c["scene_index"] or 1),
                "video_take_id": active_take_by_chunk.get(cid),
                "in_frame": 0,
                "out_frame": nf,
                "source_frames": nf,
                "label": f"#{int(c['chunk_index']):04d}",
                "transition_in_type": "none",
                "transition_in_frames": 0,
            })

        max_num = int(
            conn.execute(
                "SELECT COALESCE(MAX(revision_num), 0) AS m FROM edit_revisions WHERE sequence_id = ?",
                (seq["id"],),
            ).fetchone()["m"]
            or 0
        )
        new_rev_id = db.new_id("erev")
        now = db.utc_now()
        conn.execute(
            """
            INSERT INTO edit_revisions (
                id, sequence_id, project_id, parent_revision_id, revision_num, summary, timeline_json, created_at
            ) VALUES (?, ?, ?, ?, ?, 'Synced latest rendered takes', ?, ?)
            """,
            (new_rev_id, seq["id"], project_id, cur_rev["id"], max_num + 1, json.dumps({"version": 1, "items": updated_items}), now),
        )
        conn.execute(
            "UPDATE edit_sequences SET current_revision_id = ?, updated_at = ? WHERE id = ?",
            (new_rev_id, now, seq["id"]),
        )
        seq = db.row_to_dict(conn.execute("SELECT * FROM edit_sequences WHERE id = ?", (seq["id"],)).fetchone())
        rev = db.row_to_dict(conn.execute("SELECT * FROM edit_revisions WHERE id = ?", (new_rev_id,)).fetchone())
        return _serialize_sequence_state(conn, proj, seq, rev)


@router.get("/projects/{project_id}/nle/waveform")
async def get_nle_waveform(project_id: str):
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
    src = Path(proj["source_video_path"]) if proj.get("source_video_path") else None
    if not src or not src.is_file():
        return {"duration_sec": 0.0, "levels": {"l0": {"bins_per_sec": 20, "peaks": []}, "l1": {"bins_per_sec": 5, "peaks": []}, "l2": {"bins_per_sec": 1, "peaks": []}}}
    cache = _waveform_cache_path(Path(proj["work_dir"]))
    return await asyncio.to_thread(media.compute_audio_waveform_peaks, src, cache)


@router.post("/projects/{project_id}/nle/backfill-proxies")
async def backfill_nle_proxies(project_id: str, include_sources: bool = True, max_items: int = 80):
    """
    Generate missing 540p short-GOP edit proxies (-g 6 -bf 0 +faststart) and precompute
    master audio waveform peaks for instant NLE scrubbing.
    """
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        takes = [
            dict(r)
            for r in conn.execute(
                """
                SELECT vt.id, vt.file_path FROM video_takes vt
                JOIN chunks c ON c.id = vt.chunk_id
                WHERE c.project_id = ? AND vt.is_active = 1
                ORDER BY c.chunk_index ASC
                """,
                (project_id,),
            ).fetchall()
        ]
        chunks = [
            dict(r)
            for r in conn.execute(
                "SELECT id, source_clip_av_path, source_clip_raw_path FROM chunks WHERE project_id = ? ORDER BY chunk_index ASC",
                (project_id,),
            ).fetchall()
        ]

    work_dir = Path(proj["work_dir"])
    eff_fps = float(proj.get("effective_fps") or 16.0)

    # 1. Precompute master audio waveform
    src_ep = Path(proj["source_video_path"]) if proj.get("source_video_path") else None
    if src_ep and src_ep.is_file():
        await asyncio.to_thread(media.compute_audio_waveform_peaks, src_ep, _waveform_cache_path(work_dir))

    # 2. Generate missing proxies (bounded per call so HTTP stays snappy)
    created_takes = 0
    created_sources = 0
    errors = 0
    budget = max(1, min(300, int(max_items)))

    def _run_batch():
        nonlocal created_takes, created_sources, errors
        done = 0
        for t in takes:
            if done >= budget:
                break
            src = Path(t["file_path"])
            dst = _take_proxy_path(work_dir, t["id"])
            if dst.is_file() or not src.is_file():
                continue
            try:
                media.generate_edit_proxy(src, dst, max_height=540, target_fps=eff_fps)
                created_takes += 1
                done += 1
            except Exception:
                errors += 1

        if include_sources:
            for c in chunks:
                if done >= budget:
                    break
                sp = c.get("source_clip_raw_path") or c.get("source_clip_av_path")
                if not sp:
                    continue
                src = Path(sp)
                dst = _source_proxy_path(work_dir, c["id"])
                if dst.is_file() or not src.is_file():
                    continue
                try:
                    media.generate_edit_proxy(src, dst, max_height=540, target_fps=eff_fps)
                    created_sources += 1
                    done += 1
                except Exception:
                    errors += 1

    await asyncio.to_thread(_run_batch)

    with db.db_conn() as conn:
        seq, rev = _ensure_sequence(conn, proj)
        state = _serialize_sequence_state(conn, proj, seq, rev)

    return {
        "created_takes": created_takes,
        "created_sources": created_sources,
        "errors": errors,
        "state": state,
    }


@router.get("/media/nle-proxy/take/{take_id}")
async def serve_nle_take_proxy(take_id: str):
    """Serve fast 540p short-GOP edit proxy if available, else fall back cleanly to full-res take."""
    with db.db_conn() as conn:
        row = db.row_to_dict(
            conn.execute(
                """
                SELECT vt.file_path, p.work_dir
                FROM video_takes vt
                JOIN chunks c ON c.id = vt.chunk_id
                JOIN projects p ON p.id = c.project_id
                WHERE vt.id = ?
                """,
                (take_id,),
            ).fetchone()
        )
    if not row:
        raise HTTPException(status_code=404, detail="Take not found")
    proxy = _take_proxy_path(Path(row["work_dir"]), take_id)
    target = proxy if proxy.is_file() else Path(row["file_path"])
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Take file not found")
    return FileResponse(str(target), media_type="video/mp4")


@router.get("/media/nle-proxy/source/{chunk_id}")
async def serve_nle_source_proxy(chunk_id: str):
    """Serve fast 540p short-GOP source edit proxy if available, else fall back cleanly to source clip."""
    with db.db_conn() as conn:
        row = db.row_to_dict(
            conn.execute(
                """
                SELECT c.source_clip_av_path, c.source_clip_raw_path, p.work_dir
                FROM chunks c
                JOIN projects p ON p.id = c.project_id
                WHERE c.id = ?
                """,
                (chunk_id,),
            ).fetchone()
        )
    if not row:
        raise HTTPException(status_code=404, detail="Chunk not found")
    proxy = _source_proxy_path(Path(row["work_dir"]), chunk_id)
    fallback = row.get("source_clip_av_path") or row.get("source_clip_raw_path") or ""
    target = proxy if proxy.is_file() else Path(fallback)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Source clip not found")
    return FileResponse(str(target), media_type="video/mp4")


@router.post("/projects/{project_id}/nle/layers/extract")
async def extract_nle_transparent_layer(project_id: str, body: NleExtractLayerRequest):
    """
    Extract a transparent WebM VP9 Alpha (`yuva420p`) layer from a chunk/take and place it
    onto a G2+ overlay track in a new non-destructive edit revision.
    """
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        chunk = db.row_to_dict(
            conn.execute("SELECT * FROM chunks WHERE id = ? AND project_id = ?", (body.chunk_id, project_id)).fetchone()
        )
        if not chunk:
            raise HTTPException(status_code=404, detail="Chunk not found")

        src_path: Optional[Path] = None
        if body.video_take_id is not None:
            # Never substitute different footage when the edit pinned a specific take.
            vt = conn.execute(
                "SELECT file_path FROM video_takes WHERE id = ? AND chunk_id = ?",
                (body.video_take_id, body.chunk_id),
            ).fetchone()
            if not vt or not Path(vt["file_path"]).is_file():
                raise HTTPException(status_code=404, detail="Selected video take unavailable for this chunk")
            src_path = Path(vt["file_path"])
        else:
            vt_act = conn.execute(
                "SELECT file_path FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                (body.chunk_id,),
            ).fetchone()
            if vt_act and Path(vt_act["file_path"]).is_file():
                src_path = Path(vt_act["file_path"])
        if src_path is None:
            sp = chunk.get("source_clip_av_path") or chunk.get("source_clip_raw_path")
            if sp and Path(sp).is_file():
                src_path = Path(sp)
        if src_path is None:
            raise HTTPException(status_code=400, detail="No video file available for this chunk")

        seq, cur_rev = _ensure_sequence(conn, proj)

    work_dir = Path(proj["work_dir"])
    fps = float(seq["fps_num"]) / max(1.0, float(seq["fps_den"]))
    layer_id = db.new_id("gly")
    fname = f"{layer_id}_c{int(chunk['chunk_index']):04d}_{body.mode}.webm"
    dst_webm = _layers_dir(work_dir) / fname

    if body.mode == "sam3_prompt":
        from .. import comfy_client, workflows as wf_mod

        prompt_txt = str(body.mask_prompt or "").strip() or "foreground subject"
        comfy_url = str(proj.get("comfy_url") or config.DEFAULT_COMFY_URL)
        client = comfy_client.ComfyClient(base_url=comfy_url)
        tag = f"sam3_{layer_id[-8:]}"
        matte_tmp = _layers_dir(work_dir) / f"{layer_id}_matte.tmp.mp4"
        try:
            vid_rel = await client.stage_input_file_async(src_path, f"videepo_stage/{tag}_src.mp4")
            det_thresh = float(body.threshold) if 0.05 <= float(body.threshold) <= 0.90 and float(body.threshold) != 0.22 else 0.40
            graph = wf_mod.build_sam3_video_mask_workflow(
                src_video_rel=vid_rel,
                mask_prompt=prompt_txt,
                output_prefix=f"videepo_stage/{tag}_matte",
                fps=fps,
                threshold=det_thresh,
                max_objects=12,
                detect_interval=1,
            )
            entry = await client.queue_and_wait(graph, timeout_sec=600)
            out9 = (entry.get("outputs") or {}).get("9") or {}
            saved_list = out9.get("images") or out9.get("videos") or []
            if not saved_list:
                raise HTTPException(status_code=500, detail="SAM3 workflow returned no matte video output")
            matte_path = await client.fetch_output_file_async(saved_list[0], matte_tmp)
            _, n_frames = await asyncio.to_thread(
                media.apply_matte_video_to_webm,
                src_path,
                matte_path,
                dst_webm,
                in_frame=body.in_frame,
                out_frame=body.out_frame,
                fps=fps,
                feather_px=min(4, int(body.feather_px)),
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"SAM3 prompt segmentation failed: {exc}")
        finally:
            try:
                matte_tmp.unlink(missing_ok=True)
            except Exception:
                pass
    else:
        _, n_frames = await asyncio.to_thread(
            media.extract_transparent_layer_webm,
            src_path,
            dst_webm,
            mode=body.mode,
            in_frame=body.in_frame,
            out_frame=body.out_frame,
            fps=fps,
            threshold=body.threshold,
            feather_px=body.feather_px,
            key_color=body.key_color,
        )

    mode_labels = {
        "subject_matte": "Subject Matte",
        "luma_vfx": "Luma VFX",
        "chroma_key": "Chroma Key",
        "sam3_prompt": f"SAM3 ({str(body.mask_prompt or 'Object').strip()[:28]})",
    }
    label = (body.label or f"#{int(chunk['chunk_index']):04d} {mode_labels.get(body.mode, body.mode)}").strip()
    target_track = str(body.track or "G2").strip().upper()
    if not target_track.startswith("G") or target_track == "G1":
        target_track = "G2"
    new_layer = {
        "id": layer_id,
        "track": target_track,
        "label": label,
        "source_chunk_id": body.chunk_id,
        "source_chunk_index": int(chunk["chunk_index"]),
        "file_name": fname,
        "start_frame": max(0, int(body.start_frame)),
        "dur_frames": max(1, int(n_frames)),
        "opacity": 1.0,
        "visible": True,
        "mode": body.mode,
    }

    with db.db_conn() as conn:
        state = publish_nle_layer_revision(
            conn,
            proj,
            body.chunk_id,
            new_layer,
            summary=f"Extracted {target_track} transparent layer: {label}",
        )
        return {"layer": new_layer, "state": state}


def publish_nle_layer_revision(
    conn,
    proj: Dict[str, Any],
    chunk_id: str,
    new_layer: Dict[str, Any],
    *,
    summary: str,
    update_chunk_video_take_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Commit a new non-destructive NLE edit revision adding/replacing `new_layer` on its target track.
    When `update_chunk_video_take_id` is supplied (e.g. `sam3_replace` with `auto_clean_plate=True`),
    atomically updates that chunk's `G1` clip item to point at the clean-plate take in the same undoable revision.
    """
    project_id = proj["id"]
    target_track = str(new_layer.get("track") or "G2").strip().upper()
    if not target_track.startswith("G") or target_track == "G1":
        target_track = "G2"
    new_layer["track"] = target_track

    seq, cur_rev = _ensure_sequence(conn, proj)
    cur_tl = db.parse_json_col(cur_rev.get("timeline_json"), {"version": 1, "items": [], "layers": []})
    items = [
        ({**it, "video_take_id": update_chunk_video_take_id} if (update_chunk_video_take_id and it.get("chunk_id") == chunk_id) else dict(it))
        for it in (cur_tl.get("items") or [])
    ]
    layers = [
        ly for ly in (cur_tl.get("layers") or [])
        if not (
            ly.get("source_chunk_id") == chunk_id
            and (
                str(ly.get("track") or "G2").upper() == target_track
                or (target_track == "G2" and str(ly.get("track") or "").upper() == "G1")
            )
        )
    ]
    layers.append(new_layer)
    max_num = int(
        conn.execute(
            "SELECT COALESCE(MAX(revision_num), 0) AS m FROM edit_revisions WHERE sequence_id = ?",
            (seq["id"],),
        ).fetchone()["m"]
        or 0
    )
    new_rev_id = db.new_id("erev")
    now = db.utc_now()
    conn.execute(
        """
        INSERT INTO edit_revisions (
            id, sequence_id, project_id, parent_revision_id, revision_num, summary, timeline_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            new_rev_id,
            seq["id"],
            project_id,
            cur_rev["id"],
            max_num + 1,
            summary[:200],
            json.dumps({"version": 1, "items": items, "layers": layers}),
            now,
        ),
    )
    conn.execute(
        "UPDATE edit_sequences SET current_revision_id = ?, updated_at = ? WHERE id = ?",
        (new_rev_id, now, seq["id"]),
    )
    seq = db.row_to_dict(conn.execute("SELECT * FROM edit_sequences WHERE id = ?", (seq["id"],)).fetchone())
    rev = db.row_to_dict(conn.execute("SELECT * FROM edit_revisions WHERE id = ?", (new_rev_id,)).fetchone())
    return _serialize_sequence_state(conn, proj, seq, rev)


def _resolve_chunk_timeline_window(conn, proj: Dict[str, Any], chunk: Dict[str, Any]) -> Dict[str, Any]:
    """Locate a chunk's current NLE timeline placement (`start_frame`, `in_frame`, `out_frame`, `video_take_id`)."""
    seq, cur_rev = _ensure_sequence(conn, proj)
    tl = db.parse_json_col(cur_rev.get("timeline_json"), {"version": 1, "items": []})
    cursor_f = 0
    for it in tl.get("items") or []:
        in_f = int(it.get("in_frame") or 0)
        out_f = int(it.get("out_frame") or max(1, int(chunk.get("original_frame_count") or 1)))
        if it.get("chunk_id") == chunk["id"]:
            return {
                "start_frame": cursor_f,
                "in_frame": in_f,
                "out_frame": out_f,
                "video_take_id": it.get("video_take_id"),
                "fps": float(seq["fps_num"]) / max(1.0, float(seq["fps_den"])),
            }
        cursor_f += max(1, out_f - in_f)
    return {
        "start_frame": 0,
        "in_frame": 0,
        "out_frame": max(1, int(chunk.get("original_frame_count") or 1)),
        "video_take_id": None,
        "fps": float(seq["fps_num"]) / max(1.0, float(seq["fps_den"])),
    }


@router.post("/projects/{project_id}/nle/layers/style-shift")
async def queue_nle_style_shift_layer(project_id: str, body: NleStyleShiftRequest, request: Request):
    """
    Queue an EEAAO Style-Shift or True Object/Character Replacement job:
      - `full_frame`   : rapid beat montage across the whole frame
      - `sam3_mask`    : in-place style shift on a SAM3-tracked object/clothing/character
      - `sam3_replace` : G1 clean-plate subject removal + silhouette-free replacement + target-side SAM3 alpha on G2/G3/G4
    """
    eff_source_mask_prompt = str(body.source_mask_prompt or body.mask_prompt or "").strip()
    eff_replacement_prompt = str(body.replacement_prompt or "").strip()
    eff_replacement_form_id = str(body.replacement_character_form_id or "").strip() or None

    if body.scope == "sam3_mask" and not eff_source_mask_prompt:
        raise HTTPException(status_code=400, detail="SAM3 mask scope requires a concrete mask_prompt (e.g. 'red jacket')")
    if body.scope == "sam3_replace":
        if not eff_source_mask_prompt:
            raise HTTPException(
                status_code=400,
                detail="SAM3 replacement requires source_mask_prompt (the object/character to remove from G1)",
            )
        if not eff_replacement_prompt and not eff_replacement_form_id:
            raise HTTPException(
                status_code=400,
                detail="SAM3 replacement requires replacement_prompt or replacement_character_form_id",
            )

    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        chunk = db.row_to_dict(
            conn.execute("SELECT * FROM chunks WHERE id = ? AND project_id = ?", (body.chunk_id, project_id)).fetchone()
        )
        if not chunk:
            raise HTTPException(status_code=404, detail="Chunk not found")

        sname = characters_service.get_project_series_name(conn, project_id)
        default_sp = characters_service.ensure_default_style_profile(conn, sname, project_id=project_id)
        valid_styles = {
            r["id"]: r["name"]
            for r in conn.execute("SELECT id, name FROM style_profiles WHERE series_name = ?", (sname,)).fetchall()
        }

        rep_char_name: Optional[str] = None
        if eff_replacement_form_id:
            frow = conn.execute(
                """
                SELECT cf.id, cf.name AS form_name, c.name AS char_name
                FROM character_forms cf
                JOIN characters c ON c.id = cf.character_id
                WHERE cf.id = ? AND c.series_name = ?
                """,
                (eff_replacement_form_id, sname),
            ).fetchone()
            if not frow:
                raise HTTPException(status_code=400, detail=f"Unknown replacement_character_form_id: {eff_replacement_form_id}")
            rep_char_name = f"{frow['char_name']} ({frow['form_name']})"

        placement = _resolve_chunk_timeline_window(conn, proj, chunk)
        clip_in = int(body.in_frame if body.in_frame is not None else placement["in_frame"])
        clip_out = int(body.out_frame if body.out_frame is not None else placement["out_frame"])
        if clip_out <= clip_in:
            raise HTTPException(status_code=400, detail=f"Invalid frame range [{clip_in}, {clip_out})")
        total_f = clip_out - clip_in
        tl_start = int(body.start_frame if body.start_frame is not None else placement["start_frame"])
        vid_take_id = body.video_take_id if body.video_take_id is not None else placement.get("video_take_id")

        active_sp = proj.get("active_style_profile_id") or default_sp
        raw_beats = [b.model_dump() for b in body.beats]
        if not raw_beats and body.scope == "sam3_replace":
            raw_beats = [{"start_frame": 0, "end_frame": total_f, "style_profile_id": active_sp, "reuse_base": False}]
        try:
            norm_beats = style_shift.normalize_style_shift_beats(
                raw_beats,
                total_f,
                base_style_id=active_sp,
                fill_gaps_with_base=(body.scope == "full_frame"),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        for b in norm_beats:
            if not b.get("reuse_base") and b["style_profile_id"] not in valid_styles:
                raise HTTPException(status_code=400, detail=f"Unknown style_profile_id: {b['style_profile_id']}")

    target_track = str(body.track or "G2").strip().upper()
    if not target_track.startswith("G") or target_track == "G1":
        target_track = "G2"
    out_target = body.output_target if body.scope == "full_frame" else "layer"
    eff_target_mask_prompt = (
        style_shift.resolve_default_target_mask_prompt(
            body.target_mask_prompt,
            eff_replacement_prompt,
            rep_char_name,
        )
        if body.scope == "sam3_replace"
        else None
    )

    jm = getattr(request.app.state, "job_manager", None)
    if not jm:
        raise HTTPException(status_code=503, detail="Job manager unavailable")

    cidx = int(chunk["chunk_index"])
    alt_names = list(dict.fromkeys(
        valid_styles.get(b["style_profile_id"], "Style") for b in norm_beats if not b.get("reuse_base")
    ))
    style_summary = " / ".join(alt_names[:3]) if alt_names else "Style Shift"
    if body.scope == "sam3_replace":
        rep_short = (rep_char_name or eff_replacement_prompt or "Replacement").strip()[:26]
        auto_label = (body.label or f"#{cidx:04d} Replace → {rep_short}").strip()
    elif body.scope == "sam3_mask":
        auto_label = (body.label or f"#{cidx:04d} {eff_source_mask_prompt[:20]} → {style_summary[:28]}").strip()
    else:
        auto_label = (body.label or f"#{cidx:04d} EEAAO {style_summary[:34]}").strip()

    job = await jm.enqueue_job(
        project_id=project_id,
        job_type="style_shift_layer",
        model_id="minimax_h3",
        chunk_id=body.chunk_id,
        chunk_index=cidx,
        stage_label=f"Queued {'Replace' if body.scope == 'sam3_replace' else 'Style Shift'} #{cidx:04d}: {auto_label[:50]}",
        payload={
            "chunk_id": body.chunk_id,
            "video_take_id": vid_take_id,
            "in_frame": clip_in,
            "out_frame": clip_out,
            "start_frame": tl_start,
            "track": target_track,
            "output_target": out_target,
            "scope": body.scope,
            "mask_prompt": eff_source_mask_prompt or None,
            "source_mask_prompt": eff_source_mask_prompt or None,
            "target_mask_prompt": eff_target_mask_prompt,
            "replacement_prompt": eff_replacement_prompt or None,
            "replacement_character_form_id": eff_replacement_form_id,
            "auto_clean_plate": bool(body.auto_clean_plate),
            "clean_plate_dilate_px": int(body.clean_plate_dilate_px),
            "blocking_mode": body.blocking_mode,
            "occluder_mask_prompt": (body.occluder_mask_prompt or "").strip() or None,
            "prop_shape": body.prop_shape,
            "mask_source": body.mask_source,
            "threshold": float(body.threshold),
            "feather_px": int(body.feather_px),
            "dilate_px": int(body.dilate_px),
            "transition": body.transition,
            "transition_frames": int(body.transition_frames),
            "beats": norm_beats,
            "label": auto_label,
        },
    )
    return {
        "job": job,
        "chunk_id": body.chunk_id,
        "scope": body.scope,
        "track": target_track,
        "output_target": out_target,
        "target_mask_prompt": eff_target_mask_prompt,
        "auto_clean_plate": bool(body.auto_clean_plate),
        "clean_plate_dilate_px": int(body.clean_plate_dilate_px),
        "blocking_mode": body.blocking_mode,
        "occluder_mask_prompt": (body.occluder_mask_prompt or "").strip() or None,
        "prop_shape": body.prop_shape,
        "beats": norm_beats,
    }


@router.post("/projects/{project_id}/nle/layers/style-shift/preview-mask")
async def preview_nle_style_shift_mask(project_id: str, body: NleStyleShiftMaskPreviewRequest):
    """
    Run native ComfyUI SAM3.1 tracking on the selected clip slice and return a 6-frame visual
    contact strip PNG so the user can confirm mask lock before launching multi-beat renders.
    """
    from .. import comfy_client, workflows as wf_mod

    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        chunk = db.row_to_dict(
            conn.execute("SELECT * FROM chunks WHERE id = ? AND project_id = ?", (body.chunk_id, project_id)).fetchone()
        )
        if not chunk:
            raise HTTPException(status_code=404, detail="Chunk not found")
        seq, cur_rev = _ensure_sequence(conn, proj)
        cur_tl = db.parse_json_col(cur_rev.get("timeline_json"), {"version": 1, "items": [], "layers": []})
        placement = _resolve_chunk_timeline_window(conn, proj, chunk)

        src_path: Optional[Path] = None
        if body.mask_source in ("base_render", "composite"):
            if body.video_take_id:
                vt = conn.execute(
                    "SELECT file_path FROM video_takes WHERE id = ? AND chunk_id = ?",
                    (body.video_take_id, body.chunk_id),
                ).fetchone()
                if vt and Path(vt["file_path"]).is_file():
                    src_path = Path(vt["file_path"])
            if src_path is None:
                vt_act = conn.execute(
                    "SELECT file_path FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                    (body.chunk_id,),
                ).fetchone()
                if vt_act and Path(vt_act["file_path"]).is_file():
                    src_path = Path(vt_act["file_path"])
        if src_path is None:
            sp = chunk.get("source_clip_raw_path") or chunk.get("source_clip_av_path")
            if sp and Path(sp).is_file():
                src_path = Path(sp)
        if src_path is None:
            raise HTTPException(status_code=400, detail="No video available for mask preview")

    work_dir = Path(proj["work_dir"])
    fps = float(seq["fps_num"]) / max(1.0, float(seq["fps_den"]))
    width, height = int(proj["width"]), int(proj["height"])
    total_src = max(1, int(chunk.get("original_frame_count") or 1))
    clip_in = max(0, int(body.in_frame))
    clip_out = int(body.out_frame) if (body.out_frame and int(body.out_frame) > clip_in) else total_src

    preview_id = db.new_id("mprev")
    layers_dir = _layers_dir(work_dir)
    layers_dir.mkdir(parents=True, exist_ok=True)
    seg_tmp = layers_dir / f"{preview_id}_seg.tmp.mp4"
    matte_tmp = layers_dir / f"{preview_id}_matte.tmp.mp4"
    strip_name = f"{preview_id}_c{int(chunk['chunk_index']):04d}.png"
    strip_path = layers_dir / strip_name

    comfy_url = str(proj.get("comfy_url") or config.DEFAULT_COMFY_URL)
    client = comfy_client.ComfyClient(base_url=comfy_url)
    try:
        if body.mask_source == "composite" and (cur_tl.get("layers") or []):
            raw_base = await asyncio.to_thread(
                style_shift.read_video_frames,
                src_path,
                target_size=(width, height),
                in_frame=clip_in,
                out_frame=clip_out,
            )
            comp_frames = await asyncio.to_thread(
                style_shift.composite_nle_layers_over_base,
                raw_base,
                cur_tl.get("layers") or [],
                layers_dir=layers_dir,
                chunk_tl_start=int(placement.get("start_frame") or 0),
                target_track=None,
            )
            await asyncio.to_thread(style_shift.write_bgr_frames_to_mp4, comp_frames, seg_tmp, fps=fps)
            n_frames = len(comp_frames)
        else:
            _, n_frames = await asyncio.to_thread(
                style_shift.slice_source_segment,
                src_path,
                seg_tmp,
                start_frame=clip_in,
                end_frame=clip_out,
                width=width,
                height=height,
                fps=fps,
            )
        vid_rel = await client.stage_input_file_async(seg_tmp, f"videepo_stage/{preview_id}_src.mp4")
        graph = wf_mod.build_sam3_video_mask_workflow(
            src_video_rel=vid_rel,
            mask_prompt=body.mask_prompt.strip(),
            output_prefix=f"videepo_stage/{preview_id}_matte",
            fps=fps,
            threshold=float(body.threshold),
            max_objects=12,
            detect_interval=1,
        )
        entry = await client.queue_and_wait(graph, timeout_sec=600)
        out9 = (entry.get("outputs") or {}).get("9") or {}
        saved_list = out9.get("images") or out9.get("videos") or []
        if not saved_list:
            raise HTTPException(status_code=500, detail="SAM3 workflow returned no matte output")
        matte_path = await client.fetch_output_file_async(saved_list[0], matte_tmp)
        src_frames = await asyncio.to_thread(style_shift.read_video_frames, seg_tmp)
        matte_frames = await asyncio.to_thread(style_shift.read_video_frames, matte_path)
        await asyncio.to_thread(style_shift.build_mask_preview_strip, src_frames, matte_frames, strip_path, num_tiles=6)
        return {
            "preview_file": strip_name,
            "preview_url": f"/api/v1/media/nle-layer-preview/{project_id}/{strip_name}",
            "mask_prompt": body.mask_prompt.strip(),
            "frame_count": n_frames,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"SAM3 mask preview failed: {exc}")
    finally:
        for p in (seg_tmp, matte_tmp):
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass


@router.get("/media/nle-layer-preview/{project_id}/{filename}")
async def serve_nle_layer_preview(project_id: str, filename: str):
    """Serve a SAM3 mask preview contact strip PNG strictly inside work_dir/nle_cache/layers."""
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid preview filename")
    with db.db_conn() as conn:
        proj = conn.execute("SELECT work_dir FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        base_dir = _layers_dir(Path(proj["work_dir"])).resolve()
        target = (base_dir / filename).resolve()
        if not target.is_relative_to(base_dir) or not target.is_file():
            raise HTTPException(status_code=404, detail="Mask preview not found")
    return FileResponse(str(target), media_type="image/png")


@router.get("/media/nle-layer/{project_id}/{filename}")
async def serve_nle_layer_media(project_id: str, filename: str):
    """Serve a transparent WebM VP9 Alpha layer clip strictly inside work_dir/nle_cache/layers."""
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".webm"):
        raise HTTPException(status_code=400, detail="Invalid layer filename")
    with db.db_conn() as conn:
        proj = conn.execute("SELECT work_dir FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        base_dir = _layers_dir(Path(proj["work_dir"])).resolve()
        target = (base_dir / filename).resolve()
        if not target.is_relative_to(base_dir) or not target.is_file():
            raise HTTPException(status_code=404, detail="Layer clip not found")
    return FileResponse(str(target), media_type="video/webm")


@router.post("/projects/{project_id}/nle/render-revision")
async def render_nle_revision(project_id: str, body: NleRenderRevisionRequest, request: Request):
    """
    Render the current non-destructive NLE edit revision (honoring trim in/out, razor splits,
    custom clip order, take swaps, and cross-dissolves) into a Merge output with untouched
    A1 master audio remuxed cleanly.
    """
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        seq, rev = _ensure_sequence(conn, proj)
        timeline = db.parse_json_col(rev.get("timeline_json"), {"version": 1, "items": []})
        items = timeline.get("items") or []
        if not items:
            raise HTTPException(status_code=400, detail="Timeline has no clips to render")

        take_map = {
            r["id"]: r["file_path"]
            for r in conn.execute(
                """
                SELECT vt.id, vt.file_path FROM video_takes vt
                JOIN chunks c ON c.id = vt.chunk_id
                WHERE c.project_id = ?
                """,
                (project_id,),
            ).fetchall()
        }
        chunk_map = {
            r["id"]: dict(r)
            for r in conn.execute(
                "SELECT id, chunk_index, source_clip_av_path, source_clip_raw_path FROM chunks WHERE project_id = ?",
                (project_id,),
            ).fetchall()
        }

    work_dir = Path(proj["work_dir"])
    w = int(proj.get("width") or 1280)
    h = int(proj.get("height") or 720)
    fps = float(seq["fps_num"]) / max(1.0, float(seq["fps_den"]))
    merge_id = db.new_id("mrg")
    out_dir = work_dir / "merges"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / f"{merge_id}_rev{int(rev['revision_num'])}.mp4"
    tmp_dir = work_dir / "nle_cache" / f"render_{merge_id}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg = media.find_ffmpeg()
    src_ep = Path(proj["source_video_path"]) if proj.get("source_video_path") else None

    def _render_sync() -> float:
        seg_files: List[tuple[Path, int, int]] = []  # (path, dur_frames, trans_in_frames)
        for idx, it in enumerate(items):
            tid = it.get("video_take_id")
            cid = it["chunk_id"]
            src_path: Optional[Path] = None
            if tid and tid in take_map and Path(take_map[tid]).is_file():
                src_path = Path(take_map[tid])
            elif cid in chunk_map:
                sp = chunk_map[cid].get("source_clip_av_path") or chunk_map[cid].get("source_clip_raw_path")
                if sp and Path(sp).is_file():
                    src_path = Path(sp)
            if not src_path:
                continue
            in_f = max(0, int(it["in_frame"]))
            out_f = max(in_f + 1, int(it["out_frame"]))
            dur_f = out_f - in_f
            seg_out = tmp_dir / f"seg_{idx:04d}.mp4"
            vf = (
                f"trim=start_frame={in_f}:end_frame={out_f},"
                f"setpts=N/({fps:.4f}*TB),"
                f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1"
            )
            cmd = [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(src_path),
                "-vf", vf,
                "-r", f"{fps:.4f}",
                "-frames:v", str(dur_f),
                "-an",
                "-c:v", "libx264", "-crf", str(int(body.crf)), "-pix_fmt", "yuv420p",
                str(seg_out),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not seg_out.is_file():
                raise RuntimeError(f"Segment {idx} trim failed: {proc.stderr[:220]}")
            tf = int(it.get("transition_in_frames") or 0) if it.get("transition_in_type") == "cross_dissolve" else 0
            seg_files.append((seg_out, dur_f, tf))

        if not seg_files:
            raise RuntimeError("No valid video clips found to render")

        # Assemble segments (apply pairwise xfade when cross-dissolve is set, otherwise fast concat)
        has_xfade = any(tf > 0 for _, _, tf in seg_files[1:])
        vid_only = tmp_dir / "video_only.mp4"

        if not has_xfade or len(seg_files) == 1:
            concat_txt = tmp_dir / "concat.txt"
            concat_txt.write_text(
                "\n".join(f"file '{p.as_posix()}'" for p, _, _ in seg_files) + "\n",
                encoding="utf-8",
            )
            cmd = [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                "-c:v", "copy", "-movflags", "+faststart",
                str(vid_only),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Concat failed: {proc.stderr[:220]}")
            total_frames = sum(d for _, d, _ in seg_files)
        else:
            # Progressive pairwise xfade/concat so large timelines never overflow filtergraph limits
            cur_path, cur_frames, _ = seg_files[0]
            for s_idx, (nxt_path, nxt_frames, tf) in enumerate(seg_files[1:], start=1):
                merged_step = tmp_dir / f"step_{s_idx:04d}.mp4"
                eff_tf = min(tf, max(0, cur_frames - 2), max(0, nxt_frames - 2))
                if eff_tf > 0:
                    offset_s = float(cur_frames - eff_tf) / fps
                    dur_s = float(eff_tf) / fps
                    cmd = [
                        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(cur_path), "-i", str(nxt_path),
                        "-filter_complex", f"[0:v][1:v]xfade=transition=fade:duration={dur_s:.4f}:offset={offset_s:.4f},format=yuv420p[v]",
                        "-map", "[v]", "-an",
                        "-c:v", "libx264", "-crf", str(int(body.crf)), "-pix_fmt", "yuv420p",
                        str(merged_step),
                    ]
                    cur_frames = cur_frames + nxt_frames - eff_tf
                else:
                    c_txt = tmp_dir / f"c_{s_idx:04d}.txt"
                    c_txt.write_text(f"file '{cur_path.as_posix()}'\nfile '{nxt_path.as_posix()}'\n", encoding="utf-8")
                    cmd = [
                        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                        "-f", "concat", "-safe", "0", "-i", str(c_txt),
                        "-c:v", "copy", str(merged_step),
                    ]
                    cur_frames = cur_frames + nxt_frames
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f"Transition step {s_idx} failed: {proc.stderr[:220]}")
                cur_path = merged_step
            cur_path.replace(vid_only)
            total_frames = cur_frames

        # Composite visible G2+ transparent WebM-Alpha layers over G1/V1 in track order (G2 -> G3 -> G4...)
        def _track_order(ly: Dict[str, Any]) -> int:
            t = str(ly.get("track") or "G2").upper()
            try:
                return int(t[1:]) if t.startswith("G") else 2
            except Exception:
                return 2

        visible_layers = sorted(
            [
                ly for ly in (timeline.get("layers") or [])
                if ly.get("visible", True) and ly.get("file_name") and (_layers_dir(work_dir) / str(ly["file_name"])).is_file()
            ],
            key=_track_order,
        )
        if visible_layers:
            cur_comp = vid_only
            for l_idx, ly in enumerate(visible_layers):
                l_path = _layers_dir(work_dir) / str(ly["file_name"])
                l_start_s = float(max(0, int(ly.get("start_frame") or 0))) / fps
                l_dur_s = float(max(1, int(ly.get("dur_frames") or 1))) / fps
                l_op = max(0.0, min(1.0, float(ly.get("opacity", 1.0))))
                comp_out = tmp_dir / f"comp_g1_{l_idx:03d}.mp4"
                fc = (
                    f"[1:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
                    f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=0x00000000,"
                    f"format=rgba,colorchannelmixer=aa={l_op:.3f},"
                    f"setpts=PTS+{l_start_s:.4f}/TB[ov];"
                    f"[0:v][ov]overlay=0:0:eof_action=pass:enable='between(t,{l_start_s:.4f},{l_start_s + l_dur_s:.4f})',format=yuv420p[v]"
                )
                cmd = [
                    ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(cur_comp),
                    "-c:v", "libvpx-vp9", "-i", str(l_path),
                    "-filter_complex", fc,
                    "-map", "[v]", "-an",
                    "-c:v", "libx264", "-crf", str(int(body.crf)), "-pix_fmt", "yuv420p",
                    str(comp_out),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode == 0 and comp_out.is_file():
                    cur_comp = comp_out
            if cur_comp != vid_only:
                cur_comp.replace(vid_only)

        # Mux untouched A1 master audio (never truncate A1 prematurely when picture is shorter; copy A1 cleanly)
        if src_ep and src_ep.is_file() and media.has_audio_stream(src_ep):
            cmd = [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(vid_only),
                "-i", str(src_ep),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart",
                str(out_mp4),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                vid_only.replace(out_mp4)
        else:
            vid_only.replace(out_mp4)

        return round(float(total_frames) / fps, 3)

    try:
        dur_sec = await asyncio.to_thread(_render_sync)
    finally:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

    merge_name = (body.name or f"NLE Cut Rev #{int(rev['revision_num'])}").strip()
    chunk_indices = [int(it["chunk_index"]) for it in items]
    take_ids = [it["video_take_id"] for it in items if it.get("video_take_id")]
    now = db.utc_now()
    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO merges (
                id, project_id, name, chunk_indices_json, video_take_ids_json,
                is_contiguous, rendered_path, source_ref_path, duration_sec, created_at
            ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
            """,
            (
                merge_id,
                project_id,
                merge_name,
                json.dumps(chunk_indices),
                json.dumps(take_ids),
                str(out_mp4),
                str(src_ep or ""),
                dur_sec,
                now,
            ),
        )
        m_row = db.row_to_dict(conn.execute("SELECT * FROM merges WHERE id = ?", (merge_id,)).fetchone())

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub:
        await ws_hub.broadcast("project_updated", {"project_id": project_id, "reason": "nle_revision_rendered"})

    return {"merge": m_row, "duration_sec": dur_sec, "revision_num": int(rev["revision_num"])}
