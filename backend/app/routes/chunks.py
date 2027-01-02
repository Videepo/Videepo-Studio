from __future__ import annotations

import asyncio
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiofiles
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from .. import characters_service, chunk_coalesce, chunk_split, config, cut_detector, db, intro_matcher, media, vfx_distillation, vision
from ..models import (
    CaptureStyleRefRequest,
    ChunkAnalysisUpdateRequest,
    ChunkBulkUpdateRequest,
    ChunkCoalesceApplyRequest,
    ChunkCoalescePreviewRequest,
    ChunkMergeAdjacentRequest,
    ChunkUpdateRequest,
    IntroMatcherScanRequest,
    PickKeyframeFrameRequest,
    SheetRecommendationActionRequest,
    SourceLinkBatchRequest,
    SourceLinkPatchRequest,
    SourceLinkSyncAllRequest,
    TakePatchRequest,
)

router = APIRouter(prefix="/api/v1", tags=["chunks"])


def _hydrate_chunks(project_id: str, conn, chunk_id_filter: str | None = None) -> List[Dict[str, Any]]:
    if chunk_id_filter:
        c_rows = conn.execute(
            "SELECT * FROM chunks WHERE project_id = ? AND id = ? ORDER BY chunk_index ASC",
            (project_id, chunk_id_filter),
        ).fetchall()
    else:
        c_rows = conn.execute(
            "SELECT * FROM chunks WHERE project_id = ? ORDER BY chunk_index ASC",
            (project_id,),
        ).fetchall()

    if not c_rows:
        return []

    chunk_ids = [r["id"] for r in c_rows]
    placeholders = ",".join("?" for _ in chunk_ids)

    sheet_rows = conn.execute(
        f"SELECT chunk_id, asset_id, slot FROM chunk_character_sheets WHERE chunk_id IN ({placeholders}) ORDER BY slot ASC",
        chunk_ids,
    ).fetchall()
    sheets_by_chunk: Dict[str, List[str]] = {cid: [] for cid in chunk_ids}
    for sr in sheet_rows:
        sheets_by_chunk[sr["chunk_id"]].append(sr["asset_id"])

    form_rows = conn.execute(
        f"SELECT chunk_id, form_id, slot, style_profile_id FROM chunk_character_forms WHERE chunk_id IN ({placeholders}) ORDER BY slot ASC",
        chunk_ids,
    ).fetchall()
    forms_by_chunk: Dict[str, List[str]] = {cid: [] for cid in chunk_ids}
    form_styles_by_chunk: Dict[str, Dict[str, str]] = {cid: {} for cid in chunk_ids}
    for fr in form_rows:
        forms_by_chunk[fr["chunk_id"]].append(fr["form_id"])
        if fr["style_profile_id"]:
            form_styles_by_chunk[fr["chunk_id"]][fr["form_id"]] = fr["style_profile_id"]

    kf_rows = conn.execute(
        f"SELECT * FROM keyframe_takes WHERE chunk_id IN ({placeholders}) ORDER BY version DESC",
        chunk_ids,
    ).fetchall()
    kf_by_chunk: Dict[str, List[Dict[str, Any]]] = {cid: [] for cid in chunk_ids}
    for kr in kf_rows:
        kd = dict(kr)
        kd["params"] = db.parse_json_col(kd.pop("params_json", "{}"), {})
        kd["sheet_ids"] = db.parse_json_col(kd.pop("sheet_ids_json", "[]"), [])
        kd["is_favorite"] = bool(kd["is_favorite"])
        kd["is_active"] = bool(kd["is_active"])
        kf_by_chunk[kd["chunk_id"]].append(kd)

    vid_rows = conn.execute(
        f"SELECT * FROM video_takes WHERE chunk_id IN ({placeholders}) ORDER BY version DESC",
        chunk_ids,
    ).fetchall()
    vid_by_chunk: Dict[str, List[Dict[str, Any]]] = {cid: [] for cid in chunk_ids}
    for vr in vid_rows:
        vd = dict(vr)
        vd["params"] = db.parse_json_col(vd.pop("params_json", "{}"), {})
        vd["is_favorite"] = bool(vd["is_favorite"])
        vd["is_active"] = bool(vd["is_active"])
        vid_by_chunk[vd["chunk_id"]].append(vd)

    an_rows = conn.execute(
        f"SELECT * FROM chunk_analyses WHERE chunk_id IN ({placeholders})",
        chunk_ids,
    ).fetchall()
    an_by_chunk: Dict[str, Dict[str, Any]] = {}
    for ar in an_rows:
        ad = dict(ar)
        ad["recommended_sheets"] = db.parse_json_col(ad.pop("recommended_sheets_json", "[]"), [])
        ad["unregistered_characters"] = db.parse_json_col(ad.pop("unregistered_characters_json", "[]"), [])
        ad["mid_chunk_entrances"] = db.parse_json_col(ad.pop("mid_chunk_entrances_json", "[]"), [])
        ad["use_grounded_prompt"] = bool(ad.get("use_grounded_prompt", 1))
        ad["use_grounded_video_prompt"] = bool(ad.get("use_grounded_video_prompt", 1))
        an_by_chunk[ad["chunk_id"]] = ad

    idx_rows = conn.execute("SELECT id, chunk_index FROM chunks WHERE project_id = ?", (project_id,)).fetchall()
    chunk_index_by_id = {r["id"]: int(r["chunk_index"]) for r in idx_rows}

    # Hydrate Phase-1 Intro Source Links (child -> parent chunk, including cross-episode series parents)
    link_rows = conn.execute(
        f"""
        SELECT l.*,
               pc.chunk_index AS parent_chunk_index,
               pc.original_frame_count AS parent_frame_count,
               pc.duration_sec AS parent_duration_sec,
               pp.name AS parent_project_name,
               (SELECT vt.id FROM video_takes vt WHERE vt.chunk_id = l.parent_chunk_id AND vt.is_active = 1 ORDER BY vt.version DESC LIMIT 1) AS parent_active_take_id,
               (SELECT kt.id FROM keyframe_takes kt WHERE kt.chunk_id = l.parent_chunk_id AND kt.is_active = 1 ORDER BY kt.version DESC LIMIT 1) AS parent_active_kf_id
        FROM chunk_source_links l
        JOIN chunks pc ON pc.id = l.parent_chunk_id
        JOIN projects pp ON pp.id = l.parent_project_id
        WHERE l.child_chunk_id IN ({placeholders})
        """,
        chunk_ids,
    ).fetchall()
    link_by_child: Dict[str, Dict[str, Any]] = {}
    for lr in link_rows:
        ld = dict(lr)
        active_pt = ld.get("parent_active_take_id")
        synced_pt = ld.get("source_parent_take_id")
        ld["parent_has_render"] = bool(active_pt)
        ld["parent_has_keyframe"] = bool(ld.get("parent_active_kf_id"))
        ld["is_synced"] = bool(synced_pt and active_pt and synced_pt == active_pt)
        ld["is_stale"] = bool(synced_pt and active_pt and synced_pt != active_pt)
        ld["ready_to_derive"] = bool(
            (ld["derive_mode"] == "slice_video" and active_pt and not ld["is_synced"])
            or (ld["derive_mode"] == "look_ref_rerender" and (active_pt or ld["parent_has_keyframe"]) and not ld["is_synced"])
        )
        link_by_child[ld["child_chunk_id"]] = ld

    # Also expose how many child chunks derive from each parent chunk (so Parent cards can show a link indicator)
    parent_ref_rows = conn.execute(
        f"""
        SELECT parent_chunk_id, COUNT(*) AS n
        FROM chunk_source_links
        WHERE parent_chunk_id IN ({placeholders})
        GROUP BY parent_chunk_id
        """,
        chunk_ids,
    ).fetchall()
    derived_children_count = {r["parent_chunk_id"]: int(r["n"]) for r in parent_ref_rows}

    segs_by_chunk: Dict[str, List[Dict[str, Any]]] = {}
    try:
        seg_rows = conn.execute(
            f"""
            SELECT s.*, p.chunk_index AS parent_chunk_index,
                   (SELECT vt.id FROM video_takes vt WHERE vt.chunk_id = s.parent_chunk_id AND vt.is_active = 1 ORDER BY vt.version DESC LIMIT 1) AS parent_active_take_id
            FROM chunk_source_segments s
            JOIN chunks p ON p.id = s.parent_chunk_id
            WHERE s.child_chunk_id IN ({placeholders})
            ORDER BY s.segment_order ASC
            """,
            chunk_ids,
        ).fetchall()
        for sr in seg_rows:
            sd = dict(sr)
            sd["parent_has_render"] = bool(sd.get("parent_active_take_id"))
            sd["is_synced"] = bool(sd.get("source_parent_take_id") and sd.get("source_parent_take_id") == sd.get("parent_active_take_id"))
            segs_by_chunk.setdefault(sd["child_chunk_id"], []).append(sd)
    except Exception:
        pass

    from .. import shot_archetype

    all_form_ids = sorted({fid for fids in forms_by_chunk.values() for fid in fids})
    form_meta_by_id: Dict[str, Dict[str, Any]] = {}
    if all_form_ids:
        fph = ",".join("?" for _ in all_form_ids)
        for fr in conn.execute(
            f"SELECT id, form_type, geometry_mode FROM character_forms WHERE id IN ({fph})",
            all_form_ids,
        ).fetchall():
            form_meta_by_id[fr["id"]] = dict(fr)

    scene_by_cidx = {int(r["chunk_index"]): int(r["scene_index"]) for r in c_rows}

    out: List[Dict[str, Any]] = []
    for cr in c_rows:
        cd = dict(cr)
        cid = cd["id"]
        # Display the same effective grid the queue prepares, including legacy splits.
        n = int(cd['original_frame_count'])
        cd['wan_length'] = media.next_wan_4n_plus_1(n)
        cd['ltx_length'] = media.next_ltx_8n_plus_1(n)
        cd["params"] = db.parse_json_col(cd.pop("params_json", "{}"), {})
        cd["continuity_stale"] = bool(cd.get("continuity_stale", 0))
        cd["color_match_enabled"] = bool(cd.get("color_match_enabled", 0))
        cd["color_match_method"] = cd.get("color_match_method") or None
        cd["control_mode"] = cd.get("control_mode") or None
        cd["dialogue_text"] = cd.get("dialogue_text") or ""
        cd["dialogue_segments"] = db.parse_json_col(cd.pop("dialogue_segments_json", "[]"), [])
        cd["processing_policy"] = cd.get("processing_policy") or "render"
        cd["policy_reason"] = cd.get("policy_reason") or ""
        cd["intro_unique"] = bool(cd.get("intro_unique", 0))
        cd["master_intro_id"] = cd.get("master_intro_id") or None
        cd["master_intro_offset_sec"] = float(cd.get("master_intro_offset_sec") or 0.0)
        cd["look_ref_chunk_index"] = chunk_index_by_id.get(cd.get("look_ref_chunk_id"))
        cd["character_sheet_ids"] = sheets_by_chunk.get(cid, [])
        cd["character_form_ids"] = forms_by_chunk.get(cid, [])
        cd["style_profile_id"] = cd.get("style_profile_id") or None
        cd["character_form_style_overrides"] = form_styles_by_chunk.get(cid, {})
        cd["analysis"] = an_by_chunk.get(cid)
        cd["keyframe_takes"] = kf_by_chunk.get(cid, [])
        cd["video_takes"] = vid_by_chunk.get(cid, [])
        act_vt = next((vt for vt in cd["video_takes"] if vt.get("is_active")), None)
        from .. import otio_ranges
        cd["partial_coverage"] = otio_ranges.compute_chunk_take_coverage(cd, act_vt)
        cd["source_link"] = link_by_child.get(cid)
        cd["source_segments"] = segs_by_chunk.get(cid, [])
        cd["derived_children_count"] = derived_children_count.get(cid, 0)
        cidx_val = int(cd["chunk_index"])
        prev_same_scene = (
            cidx_val > 0
            and scene_by_cidx.get(cidx_val - 1) == int(cd["scene_index"])
        )
        f_metas = [form_meta_by_id[fid] for fid in cd["character_form_ids"] if fid in form_meta_by_id]
        cd["shot_archetype"] = shot_archetype.classify_chunk_archetype(
            cd,
            analysis=cd["analysis"],
            forms_meta=f_metas,
            prev_chunk_same_scene=prev_same_scene,
        )
        out.append(cd)
    return out


def _apply_chunk_patch(conn, chunk_id: str, body: ChunkUpdateRequest) -> str:
    row = conn.execute("SELECT project_id, params_json FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Chunk not found")
    project_id = row["project_id"]

    patch = body.model_dump(exclude_unset=True)
    sheet_ids = patch.pop("character_sheet_ids", None)
    form_ids = patch.pop("character_form_ids", None)
    form_style_overrides = patch.pop("character_form_style_overrides", None)
    params_patch = patch.pop("params", None)

    sets: List[str] = []
    vals: List[Any] = []
    for k, v in patch.items():
        if k in ("color_match_enabled", "intro_unique"):
            sets.append(f"{k} = ?")
            vals.append(1 if v else 0)
            continue
        if k in ("color_match_method", "control_mode", "style_profile_id"):
            sets.append(f"{k} = ?")
            vals.append(v if (v is not None and str(v).strip() != "") else None)
            continue
        if k == "dialogue_text":
            sets.append("dialogue_text = ?")
            vals.append(str(v or "").strip())
            continue
        # Convert empty strings on optional overrides to NULL so project defaults take over cleanly
        if k.endswith("_override") or k.endswith("_asset_id") or k == "look_ref_chunk_id":
            v = v if (v is not None and str(v).strip() != "") else None
            if k == "look_ref_chunk_id" and v == chunk_id:
                v = None
        sets.append(f"{k} = ?")
        vals.append(v)

    if params_patch is not None:
        existing = db.parse_json_col(row["params_json"], {})
        for section in ("image", "video"):
            if section in params_patch and isinstance(params_patch[section], dict):
                merged = dict(existing.get(section, {}))
                merged.update(params_patch[section])
                existing[section] = merged
        sets.append("params_json = ?")
        vals.append(json.dumps(existing))

    if sets:
        vals.append(chunk_id)
        conn.execute(f"UPDATE chunks SET {', '.join(sets)} WHERE id = ?", vals)

    if sheet_ids is not None:
        conn.execute("DELETE FROM chunk_character_sheets WHERE chunk_id = ?", (chunk_id,))
        for slot_idx, aid in enumerate(sheet_ids[:2], start=1):
            conn.execute(
                "INSERT INTO chunk_character_sheets (chunk_id, asset_id, slot) VALUES (?, ?, ?)",
                (chunk_id, aid, slot_idx),
            )

    if form_ids is not None:
        prev_rows = conn.execute(
            "SELECT form_id, style_profile_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
            (chunk_id,),
        ).fetchall()
        prev_form_ids = [r["form_id"] for r in prev_rows]
        preserved_styles = {r["form_id"]: r["style_profile_id"] for r in prev_rows if r["style_profile_id"]}
        if form_style_overrides:
            for fid_k, sp_v in form_style_overrides.items():
                clean_sp = (sp_v or "").strip() or None
                if clean_sp:
                    preserved_styles[fid_k] = clean_sp
                else:
                    preserved_styles.pop(fid_k, None)
        new_form_ids = list(dict.fromkeys(form_ids))[:6]
        conn.execute("DELETE FROM chunk_character_forms WHERE chunk_id = ?", (chunk_id,))
        for slot_idx, fid in enumerate(new_form_ids, start=1):
            conn.execute(
                "INSERT INTO chunk_character_forms (chunk_id, form_id, slot, style_profile_id) VALUES (?, ?, ?, ?)",
                (chunk_id, fid, slot_idx, preserved_styles.get(fid)),
            )
        if new_form_ids != prev_form_ids:
            try:
                characters_service.reconcile_chunk_sightings(conn, chunk_id)
            except Exception:
                pass
        try:
            _resynthesize_chunk_analysis(conn, project_id, chunk_id, bind_to_current_anchor=True)
        except Exception:
            pass
    elif form_style_overrides is not None:
        for fid_k, sp_v in form_style_overrides.items():
            clean_sp = (sp_v or "").strip() or None
            conn.execute(
                "UPDATE chunk_character_forms SET style_profile_id = ? WHERE chunk_id = ? AND form_id = ?",
                (clean_sp, chunk_id, fid_k),
            )

    return project_id


@router.get("/projects/{project_id}/chunks")
async def list_chunks(project_id: str):
    with db.db_conn() as conn:
        exists = conn.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="Project not found")
        return _hydrate_chunks(project_id, conn)


@router.patch("/chunks/{chunk_id}")
async def update_chunk(chunk_id: str, body: ChunkUpdateRequest):
    with db.db_conn() as conn:
        project_id = _apply_chunk_patch(conn, chunk_id, body)
        hydrated = _hydrate_chunks(project_id, conn, chunk_id)
        return hydrated[0]


@router.post("/projects/{project_id}/chunks/bulk-update")
async def bulk_update_chunks(project_id: str, body: ChunkBulkUpdateRequest):
    updated_ids: List[str] = []
    with db.db_conn() as conn:
        for cid in body.chunk_ids:
            _apply_chunk_patch(conn, cid, body.patch)
            updated_ids.append(cid)
        return {"updated_count": len(updated_ids), "chunks": _hydrate_chunks(project_id, conn)}


@router.get("/chunks/{chunk_id}/detect-cuts")
async def detect_chunk_cuts_endpoint(chunk_id: str, save_strip: bool = True):
    """Run frame-level MAD + HSV histogram cut and head/tail sliver detection on a chunk."""
    with db.db_conn() as conn:
        row = conn.execute("SELECT project_id FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Chunk not found")
        project_id = str(row["project_id"])
    try:
        return await asyncio.to_thread(
            cut_detector.analyze_chunk_boundaries,
            project_id,
            chunk_id,
            save_diagnostic_strip=save_strip,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Cut analysis failed: {exc}") from exc


@router.post("/chunks/{chunk_id}/pick-keyframe")
async def pick_chunk_keyframe(chunk_id: str, body: PickKeyframeFrameRequest):
    """Resolve signed offsets against the selected clip and persist only the absolute index."""
    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT c.*, p.work_dir FROM chunks c
            JOIN projects p ON p.id = c.project_id
            WHERE c.id = ?
            """,
            (chunk_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Chunk not found")
        d = dict(row)

    # Prefer source_clip_raw_path (exact 1:1 original_frame_count frame space, even on split chunks
    # where source_clip_av_path may be transcoded at a higher playback fps).
    clip_str = (
        d.get("source_clip_raw_path")
        if d.get("source_clip_raw_path") and Path(d["source_clip_raw_path"]).is_file()
        else d.get("source_clip_av_path")
    )
    if not clip_str or not Path(clip_str).is_file():
        raise HTTPException(status_code=404, detail="Source chunk clip missing on disk")

    dst_png = Path(d["work_dir"]) / "source_keyframes" / f"chunk_{int(d['chunk_index']):04d}_src.png"
    clamped, _ = await asyncio.to_thread(
        media.extract_specific_frame, Path(clip_str), body.frame_offset, dst_png
    )

    with db.db_conn() as conn:
        conn.execute(
            "UPDATE chunks SET source_keyframe_path = ?, keyframe_frame_offset = ? WHERE id = ?",
            (str(dst_png), clamped, chunk_id),
        )
        return _hydrate_chunks(d["project_id"], conn, chunk_id)[0]


@router.post("/chunks/{chunk_id}/keyframe-override/upload")
async def upload_direct_keyframe_override(chunk_id: str, file: UploadFile = File(...)):
    """Upload a custom pre-rendered hero frame directly into Swimlane 4 as a new active take."""
    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT c.*, p.work_dir, p.width, p.height
            FROM chunks c JOIN projects p ON p.id = c.project_id
            WHERE c.id = ?
            """,
            (chunk_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Chunk not found")
        d = dict(row)
        ver_row = conn.execute(
            "SELECT COALESCE(MAX(version), 0) AS max_v FROM keyframe_takes WHERE chunk_id = ?",
            (chunk_id,),
        ).fetchone()
        next_version = int(ver_row["max_v"]) + 1 if ver_row else 1

    cidx = int(d["chunk_index"])
    out_dir = Path(d["work_dir"]) / "styled_keyframes" / f"chunk_{cidx:04d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_tmp = out_dir / f"upload_{next_version:03d}.tmp"
    dst_png = out_dir / f"take_{next_version:03d}.png"

    async with aiofiles.open(raw_tmp, "wb") as out_f:
        await out_f.write(await file.read())

    try:
        size = (int(d["width"]), int(d["height"]))
        with Image.open(raw_tmp) as source:
            img = ImageOps.fit(source.convert("RGB"), size, method=Image.Resampling.LANCZOS)
        img.save(dst_png)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")
    finally:
        raw_tmp.unlink(missing_ok=True)

    take_id = db.new_id("kft")
    with db.db_conn() as conn:
        conn.execute("UPDATE keyframe_takes SET is_active = 0 WHERE chunk_id = ?", (chunk_id,))
        conn.execute(
            """
            INSERT INTO keyframe_takes (
                id, chunk_id, version, model_id, file_path, prompt_used, neg_prompt_used,
                params_json, sheet_ids_json, source_type, is_favorite, is_active, created_at
            ) VALUES (?, ?, ?, 'direct_override', ?, 'Direct uploaded hero frame', '', '{}', '[]', 'direct_override', 1, 1, ?)
            """,
            (take_id, chunk_id, next_version, str(dst_png), db.utc_now()),
        )
        return _hydrate_chunks(d["project_id"], conn, chunk_id)[0]


@router.patch("/keyframe-takes/{take_id}")
async def patch_keyframe_take(take_id: str, body: TakePatchRequest):
    with db.db_conn() as conn:
        row = conn.execute(
            "SELECT kt.chunk_id, c.project_id FROM keyframe_takes kt JOIN chunks c ON c.id = kt.chunk_id WHERE kt.id = ?",
            (take_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Keyframe take not found")
        chunk_id, project_id = row["chunk_id"], row["project_id"]

        if body.is_active is True:
            conn.execute("UPDATE keyframe_takes SET is_active = 0 WHERE chunk_id = ?", (chunk_id,))
            conn.execute("UPDATE keyframe_takes SET is_active = 1 WHERE id = ?", (take_id,))
        if body.is_favorite is not None:
            conn.execute(
                "UPDATE keyframe_takes SET is_favorite = ? WHERE id = ?",
                (1 if body.is_favorite else 0, take_id),
            )
        return _hydrate_chunks(project_id, conn, chunk_id)[0]


@router.delete("/keyframe-takes/{take_id}")
async def delete_keyframe_take(take_id: str):
    with db.db_conn() as conn:
        row = conn.execute(
            "SELECT kt.*, c.project_id, p.work_dir FROM keyframe_takes kt JOIN chunks c ON c.id = kt.chunk_id JOIN projects p ON p.id = c.project_id WHERE kt.id = ?",
            (take_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Keyframe take not found")
        d = dict(row)
        conn.execute("DELETE FROM keyframe_takes WHERE id = ?", (take_id,))
        # Ensure latest remaining take becomes active if we deleted the active take
        if d["is_active"]:
            latest = conn.execute(
                "SELECT id FROM keyframe_takes WHERE chunk_id = ? ORDER BY version DESC LIMIT 1",
                (d["chunk_id"],),
            ).fetchone()
            if latest:
                conn.execute("UPDATE keyframe_takes SET is_active = 1 WHERE id = ?", (latest["id"],))
        # Delete file only if managed inside project's work_dir
        try:
            fp = Path(d["file_path"])
            if fp.resolve().is_relative_to(Path(d["work_dir"]).resolve()):
                fp.unlink(missing_ok=True)
        except Exception:
            pass
        return _hydrate_chunks(d["project_id"], conn, d["chunk_id"])[0]


@router.patch("/video-takes/{take_id}")
async def patch_video_take(take_id: str, body: TakePatchRequest):
    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT vt.chunk_id, vt.model_id, c.project_id, c.chunk_index, c.original_frame_count
            FROM video_takes vt
            JOIN chunks c ON c.id = vt.chunk_id
            WHERE vt.id = ?
            """,
            (take_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Video take not found")
        chunk_id, project_id = row["chunk_id"], row["project_id"]

        if body.is_active is True:
            conn.execute("UPDATE video_takes SET is_active = 0 WHERE chunk_id = ?", (chunk_id,))
            conn.execute("UPDATE video_takes SET is_active = 1 WHERE id = ?", (take_id,))
            try:
                an = conn.execute(
                    "SELECT scene_type, motion_intensity, camera_motion FROM chunk_analyses WHERE chunk_id = ?",
                    (chunk_id,),
                ).fetchone()
                vfx_distillation.record_router_feedback(
                    conn,
                    project_id=project_id,
                    chunk_id=chunk_id,
                    chunk_index=row["chunk_index"],
                    selected_take_id=take_id,
                    selected_model_id=str(row["model_id"] or ""),
                    scene_type=str(an["scene_type"] or "") if an else "",
                    motion_intensity=str(an["motion_intensity"] or "") if an else "",
                    camera_motion=str(an["camera_motion"] or "") if an else "",
                    frame_count=int(row["original_frame_count"] or 0),
                )
            except Exception:
                pass
        if body.is_favorite is not None:
            conn.execute(
                "UPDATE video_takes SET is_favorite = ? WHERE id = ?",
                (1 if body.is_favorite else 0, take_id),
            )
        return _hydrate_chunks(project_id, conn, chunk_id)[0]


@router.delete("/video-takes/{take_id}")
async def delete_video_take(take_id: str):
    with db.db_conn() as conn:
        row = conn.execute(
            "SELECT vt.*, c.project_id, p.work_dir FROM video_takes vt JOIN chunks c ON c.id = vt.chunk_id JOIN projects p ON p.id = c.project_id WHERE vt.id = ?",
            (take_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Video take not found")
        d = dict(row)
        conn.execute("DELETE FROM video_takes WHERE id = ?", (take_id,))
        if d["is_active"]:
            latest = conn.execute(
                "SELECT id FROM video_takes WHERE chunk_id = ? ORDER BY version DESC LIMIT 1",
                (d["chunk_id"],),
            ).fetchone()
            if latest:
                conn.execute("UPDATE video_takes SET is_active = 1 WHERE id = ?", (latest["id"],))
        try:
            fp = Path(d["file_path"])
            if fp.resolve().is_relative_to(Path(d["work_dir"]).resolve()):
                fp.unlink(missing_ok=True)
        except Exception:
            pass
        return _hydrate_chunks(d["project_id"], conn, d["chunk_id"])[0]


def _resynthesize_chunk_analysis(
    conn,
    project_id: str,
    chunk_id: str,
    *,
    bind_to_current_anchor: bool = False,
) -> None:
    proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
    chunk_row = conn.execute(
        "SELECT keyframe_frame_offset FROM chunks WHERE id = ?", (chunk_id,)
    ).fetchone()
    chunk_offset = int((chunk_row["keyframe_frame_offset"] if chunk_row else 0) or 0)
    an = db.row_to_dict(conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone())
    if not proj:
        return

    # 1) Synchronize recommended_sheets_json with live attached chunk_character_forms & triage confirmations
    attached_rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT cf.id AS form_id, cf.name AS form_name, c.name AS char_name
            FROM chunk_character_forms ccf
            JOIN character_forms cf ON cf.id = ccf.form_id
            JOIN characters c ON c.id = cf.character_id
            WHERE ccf.chunk_id = ?
            ORDER BY ccf.slot ASC
            """,
            (chunk_id,),
        ).fetchall()
    ]
    if not an:
        if not (bind_to_current_anchor and attached_rows):
            return
        conn.execute(
            """
            INSERT INTO chunk_analyses (
                id, chunk_id, project_id, status, scene_type, scene_description,
                lighting_and_setting, recommended_sheets_json, unregistered_characters_json,
                mid_chunk_entrances_json, recommended_prompt, recommended_neg_prompt,
                use_grounded_prompt, model_used, analyzed_at
            ) VALUES (?, ?, ?, 'completed', 'character_shot', '', '', '[]', '[]', '[]', '', '', 1, 'manual', ?)
            """,
            (db.new_id("anl"), chunk_id, project_id, db.utc_now()),
        )
        an = db.row_to_dict(conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone())
        if not an:
            return
    attached_by_id = {r["form_id"]: f"{r['char_name']} — {r['form_name']}" for r in attached_rows}
    # Legacy sheets live outside chunk_character_forms. Re-synthesis runs even
    # on Accept, so do not revoke their existing, anchor-bound approval.
    attached_assets = {
        r['asset_id'] for r in conn.execute(
            'SELECT asset_id FROM chunk_character_sheets WHERE chunk_id = ?', (chunk_id,)
        ).fetchall()
    }

    sighting_rows = [
        dict(r)
        for r in conn.execute(
            "SELECT label, predicted_form_id, resolved_form_id, triage_status FROM character_sightings WHERE chunk_id = ?",
            (chunk_id,),
        ).fetchall()
    ]
    rejected_pred_ids = {
        r["predicted_form_id"]
        for r in sighting_rows
        if r.get("triage_status") == "rejected" and r.get("predicted_form_id")
    }
    existing_form_ids = {
        r["id"] for r in conn.execute("SELECT id FROM character_forms").fetchall()
    }

    old_recs = db.parse_json_col(an.get("recommended_sheets_json"), [])
    synced_recs: List[Dict[str, Any]] = []
    seen_rec_ids: set[str] = set()
    for rec in old_recs:
        if not isinstance(rec, dict):
            continue
        aid = str(rec.get("asset_id") or rec.get("form_id") or "")
        if not aid:
            continue
        # Drop stale form IDs that were deleted/merged away
        if aid.startswith("frm_") and aid not in existing_form_ids:
            continue
        rec_copy = dict(rec)
        if aid in attached_by_id:
            rec_copy["asset_id"] = aid
            rec_copy["form_id"] = aid
            rec_copy["name"] = attached_by_id[aid]
            if bind_to_current_anchor:
                rec_copy["status"] = "accepted"
                rec_copy["anchor_offset"] = chunk_offset
                rec_copy["operator_assigned"] = True
                bb = rec_copy.get("bbox_2d")
                if isinstance(bb, (list, tuple)) and len(bb) == 4:
                    try:
                        if (float(bb[2]) - float(bb[0])) * (float(bb[3]) - float(bb[1])) < 60_000:
                            rec_copy.pop("bbox_2d", None)
                    except Exception:
                        rec_copy.pop("bbox_2d", None)
            elif rec_copy.get("status") not in ("auto_applied", "accepted"):
                rec_copy["status"] = "accepted"
        elif aid in rejected_pred_ids and rec_copy.get("status") != "dismissed":
            rec_copy["status"] = "dismissed"
        elif aid not in attached_assets and rec_copy.get("status") in ("auto_applied", "accepted"):
            rec_copy["status"] = "dismissed"
        synced_recs.append(rec_copy)
        seen_rec_ids.add(aid)

    for r in attached_rows:
        fid = r["form_id"]
        if fid not in seen_rec_ids:
            entry: Dict[str, Any] = {
                "asset_id": fid,
                "form_id": fid,
                "name": attached_by_id[fid],
                "confidence": 1.0,
                "reason": "Operator-assigned on current anchor" if bind_to_current_anchor else "Confirmed in Character Triage",
                "status": "accepted",
                "anchor_offset": chunk_offset,
            }
            if bind_to_current_anchor:
                entry["operator_assigned"] = True
            synced_recs.append(entry)
            seen_rec_ids.add(fid)

    # 2) Synchronize unregistered_characters_json — remove any unknown already resolved/discarded in Triage
    unreviewed_labels = {
        str(r.get("label") or "").strip().lower()
        for r in sighting_rows
        if r.get("triage_status") == "unreviewed" and str(r.get("label") or "").strip()
    }
    resolved_labels = {
        str(r.get("label") or "").strip().lower()
        for r in sighting_rows
        if r.get("triage_status") != "unreviewed" and str(r.get("label") or "").strip()
    }
    old_unreg = db.parse_json_col(an.get("unregistered_characters_json"), [])
    synced_unreg: List[Dict[str, Any]] = []
    for item in old_unreg:
        if not isinstance(item, dict):
            continue
        lbl_norm = str(item.get("label") or "").strip().lower()
        if lbl_norm and lbl_norm in resolved_labels and lbl_norm not in unreviewed_labels:
            continue
        synced_unreg.append(item)

    scene_type = an["scene_type"]
    if attached_rows and (
        scene_type == "empty_environment"
        or (bind_to_current_anchor and scene_type in ("establishing", "space_or_fx", ""))
    ):
        scene_type = "character_shot"

    # 3) Scrub dismissed/removed character names from scene_description so stale tag names never poison prompts
    scene_desc_clean = str(an.get("scene_description") or "")
    attached_char_names = {str(r["char_name"]).strip().lower() for r in attached_rows if r.get("char_name")}
    old_entrances = db.parse_json_col(an.get("mid_chunk_entrances_json"), [])
    if bind_to_current_anchor and attached_rows and isinstance(old_entrances, list):
        attached_norm = {fid.casefold() for fid in attached_by_id} | {nm.casefold() for nm in attached_by_id.values()} | {cn.casefold() for cn in attached_char_names}
        synced_entrances = [
            item for item in old_entrances
            if not (
                isinstance(item, dict)
                and any(
                    str(item.get(k) or "").strip().casefold() in attached_norm
                    for k in ("form_id", "asset_id", "label")
                )
            )
        ]
    else:
        synced_entrances = old_entrances if isinstance(old_entrances, list) else []
    dismissed_char_names: set[str] = set()
    for rec in synced_recs:
        if rec.get("status") == "dismissed":
            raw_rname = str(rec.get("name") or "")
            base_cname = raw_rname.split("—")[0].split("(")[0].strip()
            if base_cname and base_cname.lower() not in attached_char_names:
                dismissed_char_names.add(base_cname)
    if dismissed_char_names and scene_desc_clean:
        import re as _re
        replacement_name = attached_rows[0]["char_name"] if len(attached_rows) == 1 else "the character"
        for dname in sorted(dismissed_char_names, key=len, reverse=True):
            scene_desc_clean = _re.sub(
                rf"\b{_re.escape(dname)}\b",
                replacement_name,
                scene_desc_clean,
                flags=_re.IGNORECASE,
            )

    sheets, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(conn, chunk_id)
    pos, neg = vision.synthesize_grounded_prompts(
        scene_type=scene_type,
        scene_description=scene_desc_clean,
        lighting_and_setting=an["lighting_and_setting"],
        accepted_sheets=sheets,
        default_style_prompt=proj.get("default_style_prompt") or config.DEFAULT_STYLE_PROMPT,
        default_style_neg=proj.get("default_style_neg") or config.DEFAULT_STYLE_NEG,
    )
    vid_pos, vid_neg, advisory = vision.synthesize_grounded_video_prompts(
        scene_type=scene_type,
        scene_description=scene_desc_clean,
        lighting_and_setting=an["lighting_and_setting"],
        camera_motion=an.get("camera_motion", "static_locked"),
        motion_description=an.get("motion_description", ""),
        motion_intensity=an.get("motion_intensity", "moderate"),
        mid_chunk_entrances=synced_entrances,
        accepted_sheets=sheets,
        default_video_prompt=proj.get("default_video_prompt") or config.DEFAULT_VIDEO_PROMPT,
        default_video_neg=proj.get("default_video_neg") or config.DEFAULT_VIDEO_NEG,
    )
    conn.execute(
        """
        UPDATE chunk_analyses
        SET scene_type = ?,
            scene_description = ?,
            recommended_sheets_json = ?,
            unregistered_characters_json = ?,
            mid_chunk_entrances_json = ?,
            recommended_prompt = ?, recommended_neg_prompt = ?,
            recommended_video_prompt = ?, recommended_video_neg_prompt = ?, video_advisory = ?
        WHERE chunk_id = ?
        """,
        (
            scene_type,
            scene_desc_clean,
            json.dumps(synced_recs),
            json.dumps(synced_unreg),
            json.dumps(synced_entrances),
            pos,
            neg,
            vid_pos,
            vid_neg,
            advisory,
            chunk_id,
        ),
    )


@router.patch("/chunks/{chunk_id}/analysis")
async def update_chunk_analysis(chunk_id: str, body: ChunkAnalysisUpdateRequest):
    patch = body.model_dump(exclude_unset=True)
    with db.db_conn() as conn:
        chunk = conn.execute("SELECT project_id FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        if not chunk:
            raise HTTPException(status_code=404, detail="Chunk not found")
        project_id = chunk["project_id"]

        existing = conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone()
        if not existing:
            # Create manual analysis record if user edits before running VLM
            conn.execute(
                """
                INSERT INTO chunk_analyses (
                    id, chunk_id, project_id, status, scene_type, scene_description,
                    lighting_and_setting, recommended_sheets_json, unregistered_characters_json,
                    recommended_prompt, recommended_neg_prompt, use_grounded_prompt,
                    model_used, analyzed_at
                ) VALUES (?, ?, ?, 'completed', ?, ?, ?, '[]', '[]', ?, ?, ?, 'manual', ?)
                """,
                (
                    db.new_id("anl"),
                    chunk_id,
                    project_id,
                    patch.get("scene_type", "empty_environment"),
                    patch.get("scene_description", ""),
                    patch.get("lighting_and_setting", ""),
                    patch.get("recommended_prompt", ""),
                    patch.get("recommended_neg_prompt", ""),
                    1 if patch.get("use_grounded_prompt", True) else 0,
                    db.utc_now(),
                ),
            )
        else:
            sets: List[str] = []
            vals: List[Any] = []
            for k, v in patch.items():
                if k in ("use_grounded_prompt", "use_grounded_video_prompt"):
                    sets.append(f"{k} = ?")
                    vals.append(1 if v else 0)
                else:
                    sets.append(f"{k} = ?")
                    vals.append(v)
            if sets:
                vals.append(chunk_id)
                conn.execute(f"UPDATE chunk_analyses SET {', '.join(sets)} WHERE chunk_id = ?", vals)

        # Auto re-synthesize grounded Lane 4 & Lane 5 prompts whenever scene/motion metadata changes
        if any(
            k in patch
            for k in ("scene_type", "scene_description", "lighting_and_setting", "camera_motion", "motion_description", "motion_intensity")
        ) and not any(k in patch for k in ("recommended_prompt", "recommended_video_prompt")):
            _resynthesize_chunk_analysis(conn, project_id, chunk_id)

        return _hydrate_chunks(project_id, conn, chunk_id)[0]


@router.post("/chunks/{chunk_id}/analysis/recommendation")
async def act_on_sheet_recommendation(chunk_id: str, body: SheetRecommendationActionRequest):
    with db.db_conn() as conn:
        chunk = conn.execute("SELECT project_id FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        if not chunk:
            raise HTTPException(status_code=404, detail="Chunk not found")
        project_id = chunk["project_id"]

        an = conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone()
        if not an:
            raise HTTPException(status_code=404, detail="No analysis found for this chunk")

        recs = db.parse_json_col(an["recommended_sheets_json"], [])
        is_form_id = body.asset_id.startswith("frm_")
        for r in recs:
            if r.get("asset_id") == body.asset_id or r.get("form_id") == body.asset_id:
                r["status"] = "accepted" if body.action == "accept" else "dismissed"
                if r.get("form_id"):
                    is_form_id = True

        if is_form_id:
            cur_forms = [
                row["form_id"]
                for row in conn.execute(
                    "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                    (chunk_id,),
                ).fetchall()
            ]
            if body.action == "accept":
                if body.asset_id not in cur_forms:
                    cur_forms = (cur_forms + [body.asset_id])[:3]
            else:
                cur_forms = [fid for fid in cur_forms if fid != body.asset_id]
            conn.execute("DELETE FROM chunk_character_forms WHERE chunk_id = ?", (chunk_id,))
            for slot_idx, fid in enumerate(cur_forms[:3], start=1):
                conn.execute(
                    "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, ?)",
                    (chunk_id, fid, slot_idx),
                )
            # Keep triage sightings in sync
            conn.execute(
                "UPDATE character_sightings SET triage_status = ?, resolved_form_id = ? WHERE chunk_id = ? AND predicted_form_id = ?",
                (
                    "confirmed" if body.action == "accept" else "rejected",
                    body.asset_id if body.action == "accept" else None,
                    chunk_id,
                    body.asset_id,
                ),
            )
        else:
            cur_sheets = [
                row["asset_id"]
                for row in conn.execute(
                    "SELECT asset_id FROM chunk_character_sheets WHERE chunk_id = ? ORDER BY slot ASC",
                    (chunk_id,),
                ).fetchall()
            ]
            if body.action == "accept":
                if body.asset_id not in cur_sheets:
                    cur_sheets = (cur_sheets + [body.asset_id])[:2]
            else:
                cur_sheets = [sid for sid in cur_sheets if sid != body.asset_id]

            conn.execute("DELETE FROM chunk_character_sheets WHERE chunk_id = ?", (chunk_id,))
            for slot_idx, sid in enumerate(cur_sheets[:2], start=1):
                conn.execute(
                    "INSERT INTO chunk_character_sheets (chunk_id, asset_id, slot) VALUES (?, ?, ?)",
                    (chunk_id, sid, slot_idx),
                )

        conn.execute(
            "UPDATE chunk_analyses SET recommended_sheets_json = ? WHERE chunk_id = ?",
            (json.dumps(recs), chunk_id),
        )
        _resynthesize_chunk_analysis(conn, project_id, chunk_id)
        return _hydrate_chunks(project_id, conn, chunk_id)[0]


@router.post("/projects/{project_id}/analysis/accept-all")
async def accept_all_recommendations(project_id: str, min_confidence: float = 0.65):
    accepted_chunks = 0
    with db.db_conn() as conn:
        rows = conn.execute(
            "SELECT chunk_id, recommended_sheets_json FROM chunk_analyses WHERE project_id = ?",
            (project_id,),
        ).fetchall()
        for row in rows:
            cid = row["chunk_id"]
            recs = db.parse_json_col(row["recommended_sheets_json"], [])
            cur_assets = [
                r["asset_id"]
                for r in conn.execute(
                    "SELECT asset_id FROM chunk_character_sheets WHERE chunk_id = ? ORDER BY slot ASC",
                    (cid,),
                ).fetchall()
            ]
            cur_forms = [
                r["form_id"]
                for r in conn.execute(
                    "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                    (cid,),
                ).fetchall()
            ]
            changed = False
            for rec in recs:
                if rec.get("status") == "suggested" and float(rec.get("confidence", 0)) >= min_confidence:
                    rid = rec.get("form_id") or rec.get("asset_id")
                    if rid and rid.startswith("frm_"):
                        if rid not in cur_forms and len(cur_forms) < 3:
                            cur_forms.append(rid)
                            rec["status"] = "accepted"
                            changed = True
                            conn.execute(
                                "UPDATE character_sightings SET triage_status = 'confirmed', resolved_form_id = ? WHERE chunk_id = ? AND predicted_form_id = ?",
                                (rid, cid, rid),
                            )
                    elif rid and rid not in cur_assets and len(cur_assets) < 2:
                        cur_assets.append(rid)
                        rec["status"] = "accepted"
                        changed = True
            if changed:
                accepted_chunks += 1
                conn.execute("DELETE FROM chunk_character_sheets WHERE chunk_id = ?", (cid,))
                for slot_idx, sid in enumerate(cur_assets[:2], start=1):
                    conn.execute(
                        "INSERT INTO chunk_character_sheets (chunk_id, asset_id, slot) VALUES (?, ?, ?)",
                        (cid, sid, slot_idx),
                    )
                conn.execute("DELETE FROM chunk_character_forms WHERE chunk_id = ?", (cid,))
                for slot_idx, fid in enumerate(cur_forms[:3], start=1):
                    conn.execute(
                        "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, ?)",
                        (cid, fid, slot_idx),
                    )
                conn.execute(
                    "UPDATE chunk_analyses SET recommended_sheets_json = ? WHERE chunk_id = ?",
                    (json.dumps(recs), cid),
                )
                _resynthesize_chunk_analysis(conn, project_id, cid)
    return {"accepted_chunks": accepted_chunks}


@router.post("/chunks/{chunk_id}/capture-style-ref")
async def capture_chunk_style_ref(chunk_id: str, body: CaptureStyleRefRequest):
    """
    Extract a frame from a chunk's active rendered video clip (or active stylized keyframe
    fallback) and save it directly into the project's Style Refs library for reuse across cuts.
    """
    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT c.*, p.work_dir
            FROM chunks c JOIN projects p ON p.id = c.project_id
            WHERE c.id = ?
            """,
            (chunk_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Chunk not found")
        d = dict(row)
        vid = conn.execute(
            "SELECT * FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
            (chunk_id,),
        ).fetchone()
        kf = conn.execute(
            "SELECT * FROM keyframe_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
            (chunk_id,),
        ).fetchone()

    cidx = int(d["chunk_index"])
    asset_id = db.new_id("asset")
    assets_dir = Path(d["work_dir"]) / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    dst_png = assets_dir / f"{asset_id}.png"

    picked_label = ""
    if vid and Path(vid["file_path"]).is_file():
        picked, total = await asyncio.to_thread(
            media.extract_clip_reference_frame,
            Path(vid["file_path"]),
            dst_png,
            body.frame_mode,
            body.frame_offset,
        )
        picked_label = f"f{picked}"
        default_desc = f"Photorealistic lighting, color grading, and visual style captured from Chunk #{cidx:04d} rendered clip (frame {picked}/{total})"
    elif kf and Path(kf["file_path"]).is_file():
        import shutil
        shutil.copy2(Path(kf["file_path"]), dst_png)
        picked_label = "kf"
        default_desc = f"Photorealistic lighting, color grading, and visual style captured from Chunk #{cidx:04d} stylized keyframe"
    else:
        raise HTTPException(status_code=400, detail="Chunk has no rendered clip or stylized keyframe to capture")

    name = (body.name or f"chunk_{cidx:04d}_look_{picked_label}").strip()
    desc = body.description.strip() or default_desc
    now = db.utc_now()

    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO assets (id, project_id, kind, name, file_path, description, is_sheet, role, created_at)
            VALUES (?, ?, 'style_ref', ?, ?, ?, 0, 'style', ?)
            """,
            (asset_id, d["project_id"], name, str(dst_png), desc, now),
        )
        created = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
        out = dict(created)
        out["is_sheet"] = bool(out.get("is_sheet", 0))
        return out


async def _enqueue_reanalyze_for_chunks(
    request: Request,
    project_id: str,
    chunk_ids: List[str],
    preserve_astra_analyses: bool = True,
) -> Dict[str, Any]:
    if not chunk_ids:
        return {"reanalyze_batch_id": None, "reanalyze_queued": 0, "skipped_astra_count": 0}

    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            return {"reanalyze_batch_id": None, "reanalyze_queued": 0, "skipped_astra_count": 0}

        placeholders = ",".join("?" for _ in chunk_ids)
        if preserve_astra_analyses:
            rows = conn.execute(
                f"""
                SELECT c.* FROM chunks c
                LEFT JOIN chunk_analyses ca ON ca.chunk_id = c.id AND ca.status = 'completed'
                WHERE c.project_id = ? AND c.id IN ({placeholders})
                  AND (
                    ca.id IS NULL
                    OR (LOWER(COALESCE(ca.model_used, '')) NOT LIKE '%gpt-%'
                        AND LOWER(COALESCE(ca.model_used, '')) NOT LIKE '%astra%')
                  )
                ORDER BY c.chunk_index ASC
                """,
                [project_id, *chunk_ids],
            ).fetchall()
            skipped_row = conn.execute(
                f"""
                SELECT COUNT(*) AS n FROM chunks c
                JOIN chunk_analyses ca ON ca.chunk_id = c.id AND ca.status = 'completed'
                WHERE c.project_id = ? AND c.id IN ({placeholders})
                  AND (LOWER(COALESCE(ca.model_used, '')) LIKE '%gpt-%'
                       OR LOWER(COALESCE(ca.model_used, '')) LIKE '%astra%')
                """,
                [project_id, *chunk_ids],
            ).fetchone()
            skipped_astra_count = int(skipped_row["n"]) if skipped_row else 0
        else:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE project_id = ? AND id IN ({placeholders}) ORDER BY chunk_index ASC",
                [project_id, *chunk_ids],
            ).fetchall()
            skipped_astra_count = 0

    if not rows:
        return {"reanalyze_batch_id": None, "reanalyze_queued": 0, "skipped_astra_count": skipped_astra_count}

    batch_id = db.new_id("batch")
    job_manager = request.app.state.job_manager
    vmodel = proj.get("vision_model") or config.DEFAULT_VISION_MODEL
    quality = proj.get("vision_analysis_quality") or config.DEFAULT_VISION_QUALITY
    queued = 0
    for r in rows:
        c = dict(r)
        await job_manager.enqueue_job(
            project_id=project_id,
            batch_id=batch_id,
            job_type="analyze",
            model_id=vmodel,
            chunk_id=c["id"],
            chunk_index=c["chunk_index"],
            stage_label=f"Queued analysis #{c['chunk_index']:04d} ({quality})",
            payload={"vision_model": vmodel, "quality": quality},
        )
        queued += 1

    return {
        "reanalyze_batch_id": batch_id,
        "reanalyze_queued": queued,
        "skipped_astra_count": skipped_astra_count,
    }


@router.post("/projects/{project_id}/chunks/coalesce-preview")
async def preview_coalesce_chunks(project_id: str, body: ChunkCoalescePreviewRequest):
    """
    Dry-run preview of coalescing unrendered multi-subchunk scenes under a larger
    max_chunk_frames cap without modifying any files or database rows.
    """
    with db.db_conn() as conn:
        try:
            plan = chunk_coalesce.plan_coalesce_scenes(
                conn,
                project_id,
                new_max_chunk_frames=body.new_max_chunk_frames,
                exclude_scene_indices=body.exclude_scene_indices,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found")
        plan["active_jobs_blocking"] = chunk_coalesce.has_active_project_jobs(conn, project_id)
        return plan


@router.post("/projects/{project_id}/chunks/coalesce")
async def apply_coalesce_chunks(project_id: str, body: ChunkCoalesceApplyRequest, request: Request):
    """
    Non-destructively coalesce multi-subchunk scenes with 0 rendered video takes under a larger
    max_chunk_frames cap, re-cutting clean combined clips and preserving all rendered takes,
    keyframes, character tags, and merges.
    """
    with db.db_conn() as conn:
        try:
            plan = chunk_coalesce.plan_coalesce_scenes(
                conn,
                project_id,
                new_max_chunk_frames=body.new_max_chunk_frames,
                exclude_scene_indices=body.exclude_scene_indices,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Project not found")
        if chunk_coalesce.has_active_project_jobs(conn, project_id):
            raise HTTPException(
                status_code=409,
                detail="Cannot coalesce chunks while jobs are queued or running for this project.",
            )

    try:
        res = await asyncio.to_thread(
            chunk_coalesce.execute_chunk_groups_merge,
            project_id,
            plan["groups"],
            body.new_max_chunk_frames,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except KeyError:
        raise HTTPException(status_code=404, detail="Project not found")
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Chunk coalescing failed: {exc}")

    reanalyze_info = {"reanalyze_batch_id": None, "reanalyze_queued": 0, "skipped_astra_count": 0}
    if body.auto_reanalyze_modified and res["modified_chunk_ids"]:
        reanalyze_info = await _enqueue_reanalyze_for_chunks(
            request,
            project_id,
            res["modified_chunk_ids"],
            preserve_astra_analyses=body.preserve_astra_analyses,
        )

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub is not None:
        await ws_hub.broadcast(
            "project_updated",
            {"project_id": project_id, "reason": "chunks_coalesced"},
        )

    return {
        **res,
        "new_max_chunk_frames": body.new_max_chunk_frames,
        "scenes_coalesced": plan["scenes_coalesced"],
        "scenes_locked_rendered": plan["scenes_locked_rendered"],
        "locked_scene_indices": plan["locked_scene_indices"],
        **reanalyze_info,
    }


@router.post("/projects/{project_id}/chunks/merge-adjacent")
async def merge_adjacent_chunks(project_id: str, body: ChunkMergeAdjacentRequest, request: Request):
    """
    Manually merge 2-6 contiguous unrendered chunks (including across false scene boundaries)
    into a single clean chunk, preserving lead keyframe, character tags, and merges.
    """
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        if chunk_coalesce.has_active_project_jobs(conn, project_id):
            raise HTTPException(
                status_code=409,
                detail="Cannot merge chunks while jobs are queued or running for this project.",
            )
        try:
            validated = chunk_coalesce.validate_manual_merge_selection(
                conn,
                project_id,
                body.chunk_ids,
                archive_rendered_takes=body.archive_rendered_takes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    try:
        res = await asyncio.to_thread(
            chunk_coalesce.execute_chunk_groups_merge,
            project_id,
            [validated["group"]],
            None,
            body.archive_rendered_takes,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Adjacent chunk merge failed: {exc}")

    reanalyze_info = {"reanalyze_batch_id": None, "reanalyze_queued": 0, "skipped_astra_count": 0}
    if body.auto_reanalyze and res["modified_chunk_ids"]:
        reanalyze_info = await _enqueue_reanalyze_for_chunks(
            request,
            project_id,
            res["modified_chunk_ids"],
            preserve_astra_analyses=body.preserve_astra_analyses,
        )

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub is not None:
        await ws_hub.broadcast(
            "project_updated",
            {"project_id": project_id, "reason": "chunks_merged"},
        )

    return {
        **res,
        "merged_chunk_id": validated["group"]["lead_chunk_id"],
        "warning": validated.get("warning"),
        **reanalyze_info,
    }


class ChunkSplitRequest(BaseModel):
    split_frame: int = Field(..., ge=4)
    preserve_part_a_takes: bool = True


@router.get("/projects/{project_id}/chunks/{chunk_id}/split-preview")
async def preview_chunk_split(
    project_id: str,
    chunk_id: str,
    split_frame: Optional[int] = None,
):
    """
    Detect candidate hard-cut frames via MAD and return a side-by-side visual
    before/after preview at `split_frame` (or the top detected cut frame).
    """
    try:
        preview = await asyncio.to_thread(
            chunk_split.build_split_preview,
            project_id,
            chunk_id,
            split_frame,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Split preview failed: {exc}")

    with db.db_conn() as conn:
        preview["active_jobs_blocking"] = chunk_coalesce.has_active_project_jobs(conn, project_id)
    return preview


@router.post("/projects/{project_id}/chunks/{chunk_id}/split")
async def split_chunk_at_frame(
    project_id: str,
    chunk_id: str,
    body: ChunkSplitRequest,
    request: Request,
):
    """
    Atomically split a single chunk into two frame-exact chunks at `body.split_frame`,
    preserving downstream timeline indices, jobs, sightings, and merges.
    """
    try:
        res = await asyncio.to_thread(
            chunk_split.execute_chunk_split,
            project_id,
            chunk_id,
            body.split_frame,
            body.preserve_part_a_takes,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Chunk split failed: {exc}")

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub is not None:
        await ws_hub.broadcast(
            "project_updated",
            {"project_id": project_id, "reason": "chunk_split"},
        )

    return res


@router.post("/projects/{project_id}/intro-matcher/scan")
async def scan_intro_source_matches(project_id: str, body: IntroMatcherScanRequest):
    """
    Phase 1: Two-stage CPU visual subsequence scan (0 VRAM) matching selected intro chunks
    against the rest of the episode AND optionally sibling episodes in the same series.
    """
    try:
        return await asyncio.to_thread(
            intro_matcher.scan_source_matches,
            project_id,
            body.chunk_ids,
            body.extra_project_ids,
            body.min_score,
            body.strong_threshold,
            intro_matcher.DEFAULT_SPEEDS,
            body.include_series_pool,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Project not found")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Intro source match scan failed: {exc}")


@router.post("/projects/{project_id}/source-links/batch")
async def batch_upsert_source_links(project_id: str, body: SourceLinkBatchRequest, request: Request):
    """Save accepted child->parent source links from the Intro Matcher review modal."""
    saved = 0
    with db.db_conn() as conn:
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        for item in body.links:
            try:
                intro_matcher.upsert_source_link(
                    conn,
                    child_chunk_id=item.child_chunk_id,
                    parent_chunk_id=item.parent_chunk_id,
                    offset_frames=item.offset_frames,
                    speed_ratio=item.speed_ratio,
                    derive_mode=item.derive_mode,
                    audio_mode=item.audio_mode,
                    match_score=item.match_score,
                )
                saved += 1
            except (KeyError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc))

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub is not None:
        await ws_hub.broadcast("project_updated", {"project_id": project_id, "reason": "source_links_updated"})
    return {"project_id": project_id, "saved_count": saved}


@router.patch("/chunks/{chunk_id}/source-link")
async def patch_chunk_source_link(chunk_id: str, body: SourceLinkPatchRequest, request: Request):
    """Manually link or adjust offset_frames / speed_ratio / derive_mode / audio_mode on a chunk."""
    with db.db_conn() as conn:
        child = conn.execute("SELECT id, project_id FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        if not child:
            raise HTTPException(status_code=404, detail="Chunk not found")
        existing = conn.execute("SELECT * FROM chunk_source_links WHERE child_chunk_id = ?", (chunk_id,)).fetchone()
        parent_id = body.parent_chunk_id or (existing["parent_chunk_id"] if existing else None)
        if not parent_id:
            raise HTTPException(status_code=400, detail="parent_chunk_id is required to create a new source link")
        try:
            intro_matcher.upsert_source_link(
                conn,
                child_chunk_id=chunk_id,
                parent_chunk_id=parent_id,
                offset_frames=body.offset_frames if body.offset_frames is not None else (int(existing["offset_frames"]) if existing else 0),
                speed_ratio=body.speed_ratio if body.speed_ratio is not None else (float(existing["speed_ratio"]) if existing else 1.0),
                derive_mode=body.derive_mode or (existing["derive_mode"] if existing else "slice_video"),
                audio_mode=body.audio_mode or (existing["audio_mode"] if existing else "keep_child"),
                match_score=body.match_score if body.match_score is not None else (float(existing["match_score"]) if existing else 0.0),
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        hydrated = _hydrate_chunks(child["project_id"], conn, chunk_id_filter=chunk_id)

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub is not None:
        await ws_hub.broadcast("chunk_updated", {"project_id": child["project_id"], "chunk_id": chunk_id})
    return hydrated[0]


@router.delete("/chunks/{chunk_id}/source-link")
async def delete_chunk_source_link(chunk_id: str, request: Request):
    """Unlink a chunk from its parent source chunk(s)."""
    with db.db_conn() as conn:
        child = conn.execute("SELECT id, project_id FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        if not child:
            raise HTTPException(status_code=404, detail="Chunk not found")
        conn.execute("DELETE FROM chunk_source_links WHERE child_chunk_id = ?", (chunk_id,))
        conn.execute("DELETE FROM chunk_source_segments WHERE child_chunk_id = ?", (chunk_id,))
        hydrated = _hydrate_chunks(child["project_id"], conn, chunk_id_filter=chunk_id)

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub is not None:
        await ws_hub.broadcast("chunk_updated", {"project_id": child["project_id"], "chunk_id": chunk_id})
    return hydrated[0]


@router.put("/chunks/{chunk_id}/source-segments")
async def put_chunk_source_segments(chunk_id: str, body: Dict[str, Any], request: Request):
    """Save ordered multi-parent source segments for a child chunk (with optional crossfade)."""
    segs = body.get("segments") if isinstance(body, dict) else None
    if not isinstance(segs, list) or len(segs) == 0:
        raise HTTPException(status_code=400, detail="segments must be a non-empty list")
    try:
        intro_matcher.upsert_source_segments(chunk_id, segs)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    with db.db_conn() as conn:
        child = conn.execute("SELECT project_id FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        if not child:
            raise HTTPException(status_code=404, detail="Chunk not found")
        hydrated = _hydrate_chunks(child["project_id"], conn, chunk_id_filter=chunk_id)
    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub is not None:
        await ws_hub.broadcast("chunk_updated", {"project_id": child["project_id"], "chunk_id": chunk_id})
    return hydrated[0]


@router.post("/chunks/{chunk_id}/source-link/derive")
async def derive_chunk_from_source_link(chunk_id: str, request: Request):
    """Slice video or pull look-ref keyframe immediately from the linked Parent chunk."""
    try:
        res = await asyncio.to_thread(intro_matcher.derive_child_from_parent, chunk_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Parent derivation failed: {exc}")

    with db.db_conn() as conn:
        child = conn.execute("SELECT project_id FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        pid = child["project_id"] if child else None
        hydrated = _hydrate_chunks(pid, conn, chunk_id_filter=chunk_id) if pid else []

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub is not None and pid:
        await ws_hub.broadcast("chunk_updated", {"project_id": pid, "chunk_id": chunk_id})
    return {"derivation": res, "chunk": hydrated[0] if hydrated else None}


@router.post("/projects/{project_id}/source-links/sync-all")
async def sync_all_project_source_links(project_id: str, body: SourceLinkSyncAllRequest, request: Request):
    """Batch-derive all linked chunks whose Parent has a ready or updated render."""
    with db.db_conn() as conn:
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")

    res = await asyncio.to_thread(
        intro_matcher.sync_all_ready_links,
        project_id,
        body.only_stale_or_unsynced,
    )
    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub is not None and res["synced_count"] > 0:
        await ws_hub.broadcast("project_updated", {"project_id": project_id, "reason": "source_links_synced"})
    return res


@router.get("/media/intro-match-preview/{project_id}/{filename}")
async def serve_intro_match_preview(project_id: str, filename: str):
    """Serve a cached 2x2 intro-vs-parent verification JPEG strictly inside work_dir/match_cache."""
    if "/" in filename or "\\" in filename or ".." in filename or not filename.startswith("preview_") or not filename.endswith(".jpg"):
        raise HTTPException(status_code=400, detail="Invalid preview filename")
    with db.db_conn() as conn:
        proj = conn.execute("SELECT work_dir FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        cache_dir = (Path(proj["work_dir"]) / "match_cache").resolve()
        target = (cache_dir / filename).resolve()
        if not target.is_relative_to(cache_dir) or not target.is_file():
            raise HTTPException(status_code=404, detail="Preview image not found")
    return FileResponse(str(target), media_type="image/jpeg")


def _build_flow_handoff_payload(chunk_id: str) -> Dict[str, Any]:
    """Assemble prompt + ordered reference asset paths for 1-click Google Flow handoff."""
    with db.db_conn() as conn:
        chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
        if not chunk:
            raise HTTPException(status_code=404, detail="Chunk not found")
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (chunk["project_id"],)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")

        an = db.row_to_dict(conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone())
        active_kf = db.row_to_dict(
            conn.execute(
                "SELECT id, file_path FROM keyframe_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                (chunk_id,),
            ).fetchone()
        )
        direct_asset = None
        if chunk.get("direct_override_asset_id"):
            direct_asset = db.row_to_dict(
                conn.execute("SELECT id, name, file_path FROM assets WHERE id = ?", (chunk["direct_override_asset_id"],)).fetchone()
            )
        flf_asset = None
        if chunk.get("flf2v_end_asset_id"):
            flf_asset = db.row_to_dict(
                conn.execute("SELECT id, name, file_path FROM assets WHERE id = ?", (chunk["flf2v_end_asset_id"],)).fetchone()
            )
        sheet_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT a.id, a.name, a.file_path
                FROM chunk_character_sheets ccs
                JOIN assets a ON a.id = ccs.asset_id
                WHERE ccs.chunk_id = ?
                ORDER BY ccs.slot ASC LIMIT 3
                """,
                (chunk_id,),
            ).fetchall()
        ]

    # Build clean Flow prompt
    base_prompt = (chunk.get("video_prompt_override") or "").strip()
    if not base_prompt and an and an.get("use_grounded_video_prompt", 1) and (an.get("recommended_video_prompt") or "").strip():
        base_prompt = str(an["recommended_video_prompt"]).strip()
    if not base_prompt:
        base_prompt = (proj.get("default_video_prompt") or config.DEFAULT_VIDEO_PROMPT or "").strip()

    extra_bits: List[str] = []
    if an:
        cm = str(an.get("camera_motion") or "").strip()
        md = str(an.get("motion_description") or "").strip()
        ls = str(an.get("lighting_and_setting") or "").strip()
        if cm and cm.lower() not in base_prompt.lower():
            extra_bits.append(f"Camera: {cm}.")
        if md and md.lower() not in base_prompt.lower():
            extra_bits.append(f"Action: {md}.")
        if ls and ls.lower() not in base_prompt.lower():
            extra_bits.append(f"Lighting & setting: {ls}.")
    dlg = str(chunk.get("dialogue_text") or "").strip()
    if dlg:
        extra_bits.append(f'Spoken dialogue timing cue (mouth movement only, keep background audio clean): "{dlg}"')

    flow_prompt = " ".join([base_prompt] + extra_bits).strip()

    # Collect ordered assets
    assets: List[Dict[str, Any]] = []
    start_path: Optional[Path] = None
    start_url: Optional[str] = None
    start_label = "Start Frame"
    if direct_asset and Path(direct_asset["file_path"]).is_file():
        start_path = Path(direct_asset["file_path"])
        start_url = f"/api/v1/media/asset/{direct_asset['id']}"
        start_label = f"Start Frame ({direct_asset['name']})"
    elif active_kf and Path(active_kf["file_path"]).is_file():
        start_path = Path(active_kf["file_path"])
        start_url = f"/api/v1/media/keyframe/{active_kf['id']}"
        start_label = "Start Frame (Active Keyframe)"
    elif chunk.get("source_frame0_path") and Path(chunk["source_frame0_path"]).is_file():
        start_path = Path(chunk["source_frame0_path"])
        start_url = f"/api/v1/media/chunk/{chunk_id}/source-frame"
        start_label = "Start Frame (Source Frame 0)"

    if start_path:
        assets.append({
            "role": "start_frame",
            "label": start_label,
            "filename": f"01_start_frame{start_path.suffix.lower() or '.png'}",
            "url": start_url,
            "_path": start_path,
        })

    if flf_asset and Path(flf_asset["file_path"]).is_file():
        ep = Path(flf_asset["file_path"])
        assets.append({
            "role": "end_frame",
            "label": f"End Frame ({flf_asset['name']})",
            "filename": f"02_end_frame{ep.suffix.lower() or '.png'}",
            "url": f"/api/v1/media/asset/{flf_asset['id']}",
            "_path": ep,
        })

    for idx, sr in enumerate(sheet_rows, start=1):
        sp = Path(sr["file_path"])
        if not sp.is_file():
            continue
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(sr.get("name") or f"char_{idx}")).strip("_").lower()[:32] or f"char_{idx}"
        assets.append({
            "role": "character_sheet",
            "label": f"Character Ingredient: {sr['name']}",
            "filename": f"ref_{idx:02d}_{slug}{sp.suffix.lower() or '.png'}",
            "url": f"/api/v1/media/asset/{sr['id']}",
            "_path": sp,
        })

    src_clip_str = chunk.get("source_clip_av_path") or chunk.get("source_clip_raw_path")
    if src_clip_str and Path(src_clip_str).is_file():
        cp = Path(src_clip_str)
        if cp.stat().st_size <= 25 * 1024 * 1024:
            assets.append({
                "role": "source_clip",
                "label": "Original Source Clip (Timing Reference)",
                "filename": "source_clip.mp4",
                "url": f"/api/v1/media/chunk/{chunk_id}/source-clip",
                "_path": cp,
            })

    w = int(proj.get("width") or 1280)
    h = int(proj.get("height") or 720)
    aspect_ratio = "9:16" if h > w else "16:9"
    dur_sec = float(chunk.get("duration_sec") or 0.0)
    cidx = int(chunk["chunk_index"])

    return {
        "chunk_id": chunk_id,
        "chunk_index": cidx,
        "project_name": proj.get("name") or "Videepo",
        "width": w,
        "height": h,
        "aspect_ratio": aspect_ratio,
        "fps": float(proj.get("effective_fps") or 16.0),
        "original_frame_count": int(chunk.get("original_frame_count") or 0),
        "duration_sec": round(dur_sec, 2),
        "recommended_flow_mode": "Frames to Video" if any(a["role"] == "end_frame" for a in assets) else "Frames to Video (Start) or Ingredients to Video",
        "flow_prompt": flow_prompt,
        "flow_url": "https://labs.google/fx/tools/flow",
        "zip_url": f"/api/v1/chunks/{chunk_id}/flow-handoff.zip",
        "assets": assets,
    }


@router.get("/chunks/{chunk_id}/flow-handoff")
async def get_chunk_flow_handoff(chunk_id: str):
    """Return a ready-to-paste Google Flow prompt and asset manifest for this chunk."""
    data = _build_flow_handoff_payload(chunk_id)
    public_assets = [{k: v for k, v in a.items() if k != "_path"} for a in data["assets"]]
    return {**data, "assets": public_assets}


@router.get("/chunks/{chunk_id}/flow-handoff.zip")
async def download_chunk_flow_handoff_zip(chunk_id: str):
    """Stream a single ZIP packet containing Start/End frames, Character Sheets, and flow_prompt.txt for Google Flow."""
    data = _build_flow_handoff_payload(chunk_id)
    cidx = int(data["chunk_index"])

    def _make_zip_bytes() -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            instructions = (
                f"VIDEEPO -> GOOGLE FLOW HANDOFF PACKET\n"
                f"Project: {data['project_name']}\n"
                f"Chunk: #{cidx:04d} ({data['original_frame_count']} frames @ {data['fps']}fps · {data['duration_sec']}s)\n"
                f"Aspect Ratio: {data['aspect_ratio']} ({data['width']}x{data['height']})\n"
                f"Recommended Flow Mode: {data['recommended_flow_mode']}\n"
                f"Google Flow URL: {data['flow_url']}\n"
                f"\n"
                f"=== PROMPT (COPY & PASTE INTO GOOGLE FLOW) ===\n"
                f"{data['flow_prompt']}\n"
                f"\n"
                f"=== QUICK WORKFLOW ===\n"
                f"1. Open Google Flow ({data['flow_url']}).\n"
                f"2. Upload 01_start_frame as Start Frame (plus 02_end_frame or ref_*.png Ingredients if included).\n"
                f"3. Paste the prompt above and generate with Veo.\n"
                f"4. Download the generated MP4 and drop it onto Videepo's 'Import Google Flow MP4' zone.\n"
                f"   Videepo will automatically trim to {data['original_frame_count']} frames, scale to {data['width']}x{data['height']}, and remux your original episode audio 1:1!\n"
            )
            zf.writestr("00_flow_prompt.txt", instructions)
            for asset in data["assets"]:
                p: Path = asset["_path"]
                if p.is_file():
                    zf.write(str(p), arcname=asset["filename"])
        return buf.getvalue()

    zip_bytes = await asyncio.to_thread(_make_zip_bytes)
    fname = f"videepo_chunk_{cidx:04d}_flow_packet.zip"
    return StreamingResponse(
        io.BytesIO(zip_bytes),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )
