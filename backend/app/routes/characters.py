from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiofiles
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

from .. import characters_service, config, db, embedder, media, style_catalog, vision, workflows
from ..models import (
    AutoBuildSheetsRequest,
    CaptureChunkMediaRequest,
    CharacterCreate,
    CharacterFormCreate,
    CharacterFormMergeRequest,
    CharacterFormMoveRequest,
    CharacterFormStyleUpdate,
    CharacterFormUpdate,
    CharacterMediaPatchRequest,
    CharacterMergeRequest,
    CharacterUpdate,
    ProjectCastToggleRequest,
    ScoutSourceShotsRequest,
    SightingBBoxUpdateRequest,
    SightingLocateBoxesRequest,
    SightingManualCreateRequest,
    SightingResolveRequest,
    StudioFuseRegionRequest,
    StudioGenerateHeroRequest,
    StudioGenerateViewsRequest,
    StyleProfileCreate,
    StyleProfilePresetSeedRequest,
    StyleProfileUpdate,
    TrainLoraRequest,
)
from .chunks import _resynthesize_chunk_analysis

router = APIRouter(prefix="/api/v1", tags=["characters"])


def _char_storage_dir(series_name: str, form_id: str) -> Path:
    slug = "".join(ch if ch.isalnum() else "_" for ch in series_name.lower()).strip("_") or "default_series"
    d = config.PROJECTS_DIR / "_character_vault" / slug / form_id
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Stage A: Series Characters Bible, Forms, Cast & Media Banks
# ---------------------------------------------------------------------------


@router.get("/projects/{project_id}/characters")
async def list_project_characters(project_id: str):
    with db.db_conn() as conn:
        exists = conn.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="Project not found")
        return characters_service.hydrate_series_characters(conn, project_id)


@router.get("/style-presets")
async def list_builtin_style_presets():
    return {"presets": style_catalog.list_builtin_presets()}


@router.post("/projects/{project_id}/style-profiles/seed-presets")
async def seed_style_profile_presets(project_id: str, body: StyleProfilePresetSeedRequest):
    with db.db_conn() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        series_name = characters_service.get_project_series_name(conn, project_id)
        characters_service.ensure_default_style_profile(conn, series_name, project_id=project_id)
        before_ids = {
            r["id"]
            for r in conn.execute("SELECT id FROM style_profiles WHERE series_name = ?", (series_name,)).fetchall()
        }
        keys = body.preset_keys or [p["preset_key"] for p in style_catalog.list_builtin_presets()]
        seeded = []
        for i, pkey in enumerate(keys):
            try:
                sp = style_catalog.seed_preset_into_series(
                    conn,
                    series_name,
                    pkey,
                    project_id=project_id,
                    activate=bool(body.activate_last and i == len(keys) - 1),
                )
                seeded.append(sp)
            except KeyError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
        after_ids = {
            r["id"]
            for r in conn.execute("SELECT id FROM style_profiles WHERE series_name = ?", (series_name,)).fetchall()
        }
        bible = characters_service.hydrate_series_characters(conn, project_id)
        return {
            "created_count": len(after_ids - before_ids),
            "profiles": seeded,
            "seeded": seeded,
            "bible": bible,
        }


@router.post("/projects/{project_id}/style-profiles")
async def create_style_profile(project_id: str, body: StyleProfileCreate):
    with db.db_conn() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        series_name = characters_service.get_project_series_name(conn, project_id)
        characters_service.ensure_default_style_profile(conn, series_name, project_id=project_id)
        sp_id = db.new_id("sty")
        now = db.utc_now()
        conn.execute(
            """
            INSERT INTO style_profiles (
                id, series_name, name, description, prompt_prefix, neg_prompt,
                is_default, preset_key, default_use_char_sheets, accent_color,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?)
            """,
            (
                sp_id,
                series_name,
                body.name.strip(),
                body.description.strip(),
                body.prompt_prefix.strip(),
                body.neg_prompt.strip(),
                (body.preset_key or "").strip() or None,
                1 if body.default_use_char_sheets else 0,
                (body.accent_color or "#8b5cf6").strip(),
                now,
                now,
            ),
        )
        if body.activate:
            conn.execute("UPDATE projects SET active_style_profile_id = ?, updated_at = ? WHERE id = ?", (sp_id, now, project_id))
        bible = characters_service.hydrate_series_characters(conn, project_id)
        created = dict(conn.execute("SELECT * FROM style_profiles WHERE id = ?", (sp_id,)).fetchone())
        created["is_default"] = bool(created["is_default"])
        created["default_use_char_sheets"] = bool(created.get("default_use_char_sheets", 1))
        return {"style_profile": created, "bible": bible}


@router.patch("/style-profiles/{profile_id}")
async def update_style_profile(profile_id: str, body: StyleProfileUpdate):
    patch = body.model_dump(exclude_unset=True)
    with db.db_conn() as conn:
        row = conn.execute("SELECT * FROM style_profiles WHERE id = ?", (profile_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Style profile not found")
        sets, vals = [], []
        for k, v in patch.items():
            if k == "default_use_char_sheets":
                sets.append("default_use_char_sheets = ?")
                vals.append(1 if v else 0)
                continue
            sets.append(f"{k} = ?")
            vals.append(v.strip() if isinstance(v, str) else v)
        if sets:
            sets.append("updated_at = ?")
            vals.append(db.utc_now())
            vals.append(profile_id)
            conn.execute(f"UPDATE style_profiles SET {', '.join(sets)} WHERE id = ?", vals)
        updated = dict(conn.execute("SELECT * FROM style_profiles WHERE id = ?", (profile_id,)).fetchone())
        updated["is_default"] = bool(updated["is_default"])
        updated["default_use_char_sheets"] = bool(updated.get("default_use_char_sheets", 1))
        return updated


@router.delete("/style-profiles/{profile_id}")
async def delete_style_profile(profile_id: str):
    with db.db_conn() as conn:
        row = conn.execute("SELECT * FROM style_profiles WHERE id = ?", (profile_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Style profile not found")
        if row["is_default"]:
            raise HTTPException(status_code=400, detail="Cannot delete the default Target Art Style profile")
        fallback = conn.execute(
            "SELECT id FROM style_profiles WHERE series_name = ? AND id != ? ORDER BY is_default DESC, created_at ASC LIMIT 1",
            (row["series_name"], profile_id),
        ).fetchone()
        fallback_id = fallback["id"] if fallback else None
        if fallback_id:
            conn.execute("UPDATE projects SET active_style_profile_id = ? WHERE active_style_profile_id = ?", (fallback_id, profile_id))
            conn.execute("UPDATE character_media SET style_profile_id = ? WHERE style_profile_id = ?", (fallback_id, profile_id))
        conn.execute("UPDATE chunks SET style_profile_id = NULL WHERE style_profile_id = ?", (profile_id,))
        conn.execute("UPDATE chunk_character_forms SET style_profile_id = NULL WHERE style_profile_id = ?", (profile_id,))
        conn.execute("UPDATE character_forms SET default_style_profile_id = NULL WHERE default_style_profile_id = ?", (profile_id,))
        conn.execute("DELETE FROM style_profiles WHERE id = ?", (profile_id,))
    return {"deleted": True, "id": profile_id, "fallback_style_profile_id": fallback_id}


@router.post("/projects/{project_id}/style-profiles/{profile_id}/activate")
async def activate_style_profile(project_id: str, profile_id: str):
    with db.db_conn() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        sp = conn.execute("SELECT * FROM style_profiles WHERE id = ?", (profile_id,)).fetchone()
        if not sp:
            raise HTTPException(status_code=404, detail="Style profile not found")
        conn.execute(
            "UPDATE projects SET active_style_profile_id = ?, updated_at = ? WHERE id = ?",
            (profile_id, db.utc_now(), project_id),
        )
        return characters_service.hydrate_series_characters(conn, project_id)


@router.post("/projects/{project_id}/characters")
async def create_character(project_id: str, body: CharacterCreate):
    with db.db_conn() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        series_name = (body.series_name or "").strip() or characters_service.get_project_series_name(conn, project_id)
        now = db.utc_now()
        char_id = db.new_id("chr")
        conn.execute(
            """
            INSERT INTO characters (id, series_name, entity_category, name, faction, notes, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                char_id,
                series_name,
                body.entity_category,
                body.name.strip(),
                body.faction.strip(),
                body.notes.strip(),
                now,
                now,
            ),
        )
        form_id: Optional[str] = None
        init_fname = (body.initial_form_name or "Primary").strip() if body.initial_form_name is not None else ""
        if init_fname:
            form_id = db.new_id("frm")
            conn.execute(
                """
                INSERT INTO character_forms (
                    id, character_id, name, form_type, source_description, source_style_notes, target_description,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    form_id,
                    char_id,
                    init_fname,
                    body.initial_form_type,
                    body.source_description.strip() or f"{body.name.strip()} ({init_fname})",
                    body.source_style_notes.strip(),
                    body.target_description.strip() or f"{body.name.strip()} ({init_fname})",
                    now,
                    now,
                ),
            )
            if body.add_to_active_cast:
                conn.execute(
                    "INSERT INTO project_cast (project_id, form_id) VALUES (?, ?) ON CONFLICT DO NOTHING",
                    (project_id, form_id),
                )
        bible = characters_service.hydrate_series_characters(conn, project_id)
        return {"character_id": char_id, "form_id": form_id, "bible": bible}


@router.patch("/characters/{character_id}")
async def update_character(character_id: str, body: CharacterUpdate):
    patch = body.model_dump(exclude_unset=True)
    with db.db_conn() as conn:
        row = conn.execute("SELECT * FROM characters WHERE id = ?", (character_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Character not found")
        sets: List[str] = []
        vals: List[Any] = []
        for k, v in patch.items():
            if k == "transformation_beats":
                cleaned = characters_service.normalize_transformation_beats(v)
                sets.append("transformation_beats_json = ?")
                vals.append(json.dumps(cleaned))
                continue
            sets.append(f"{k} = ?")
            vals.append(v.strip() if isinstance(v, str) else v)
        if sets:
            sets.append("updated_at = ?")
            vals.append(db.utc_now())
            vals.append(character_id)
            conn.execute(f"UPDATE characters SET {', '.join(sets)} WHERE id = ?", vals)
        updated = dict(conn.execute("SELECT * FROM characters WHERE id = ?", (character_id,)).fetchone())
        updated["transformation_beats"] = characters_service.parse_transformation_beats(
            updated.get("transformation_beats_json")
        )
        return updated


@router.delete("/characters/{character_id}")
async def delete_character(character_id: str):
    with db.db_conn() as conn:
        row = conn.execute("SELECT id FROM characters WHERE id = ?", (character_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Character not found")
        conn.execute("DELETE FROM characters WHERE id = ?", (character_id,))
    return {"deleted": True, "id": character_id}


@router.post("/characters/{character_id}/forms")
async def create_character_form(character_id: str, body: CharacterFormCreate, project_id: Optional[str] = None):
    with db.db_conn() as conn:
        crow = conn.execute("SELECT * FROM characters WHERE id = ?", (character_id,)).fetchone()
        if not crow:
            raise HTTPException(status_code=404, detail="Character not found")
        now = db.utc_now()
        form_id = db.new_id("frm")
        eff_name = (body.name or "").strip()
        if not eff_name:
            existing_forms = conn.execute(
                "SELECT name, form_type FROM character_forms WHERE character_id = ?",
                (character_id,),
            ).fetchall()
            eff_name = characters_service.next_alternate_look_name(existing_forms)
        default_desc = f"{crow['name']} ({eff_name})"
        clean_tgt_desc = characters_service.sanitize_target_description(body.target_description) or default_desc
        conn.execute(
            """
            INSERT INTO character_forms (
                id, character_id, name, form_type, source_description, source_style_notes, target_description,
                geometry_mode, lora_flux_name, lora_video_name, lora_trigger, lora_strength,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                form_id,
                character_id,
                eff_name,
                body.form_type,
                body.source_description.strip() or default_desc,
                body.source_style_notes.strip(),
                clean_tgt_desc,
                body.geometry_mode,
                (body.lora_flux_name or "").strip() or None,
                (body.lora_video_name or "").strip() or None,
                body.lora_trigger.strip(),
                float(body.lora_strength),
                now,
                now,
            ),
        )
        if project_id and body.add_to_active_cast:
            conn.execute(
                "INSERT INTO project_cast (project_id, form_id) VALUES (?, ?) ON CONFLICT DO NOTHING",
                (project_id, form_id),
            )
        created = dict(conn.execute("SELECT * FROM character_forms WHERE id = ?", (form_id,)).fetchone())
        return created


@router.patch("/character-forms/{form_id}")
async def update_character_form(form_id: str, body: CharacterFormUpdate):
    patch = body.model_dump(exclude_unset=True)
    target_style_id = (patch.pop("style_profile_id", None) or "").strip() or None
    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT cf.*, c.series_name
            FROM character_forms cf JOIN characters c ON c.id = cf.character_id
            WHERE cf.id = ?
            """,
            (form_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Character form not found")

        default_sp_row = conn.execute(
            "SELECT id FROM style_profiles WHERE series_name = ? ORDER BY is_default DESC, created_at ASC LIMIT 1",
            (row["series_name"],),
        ).fetchone()
        default_style_id = default_sp_row["id"] if default_sp_row else None

        style_fields = ("target_description", "geometry_mode", "lora_flux_name", "lora_video_name", "lora_trigger", "lora_strength")
        style_patch = {k: patch[k] for k in style_fields if k in patch}

        # When editing a specific non-default style pack, store style fields in character_form_styles
        # without clobbering the default style's legacy columns on character_forms.
        if target_style_id and style_patch:
            characters_service.upsert_form_style_settings(
                conn, form_id, target_style_id, style_patch, default_style_id=default_style_id
            )
            if target_style_id != default_style_id:
                for k in style_fields:
                    patch.pop(k, None)

        sets: List[str] = []
        vals: List[Any] = []
        for k, v in patch.items():
            if k in ("lora_flux_name", "lora_video_name", "default_style_profile_id"):
                v = (v or "").strip() or None
            elif k == "target_description" and isinstance(v, str):
                v = characters_service.sanitize_target_description(v)
            elif isinstance(v, str):
                v = v.strip()
            sets.append(f"{k} = ?")
            vals.append(v)
        if sets:
            sets.append("updated_at = ?")
            vals.append(db.utc_now())
            vals.append(form_id)
            conn.execute(f"UPDATE character_forms SET {', '.join(sets)} WHERE id = ?", vals)
        updated = dict(conn.execute("SELECT * FROM character_forms WHERE id = ?", (form_id,)).fetchone())
        return updated


@router.put("/character-forms/{form_id}/styles/{style_profile_id}")
async def upsert_character_form_style(form_id: str, style_profile_id: str, body: CharacterFormStyleUpdate):
    patch = body.model_dump(exclude_unset=True)
    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT cf.id, c.series_name
            FROM character_forms cf JOIN characters c ON c.id = cf.character_id
            WHERE cf.id = ?
            """,
            (form_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Character form not found")
        sp = conn.execute("SELECT id FROM style_profiles WHERE id = ?", (style_profile_id,)).fetchone()
        if not sp:
            raise HTTPException(status_code=404, detail="Style profile not found")
        default_sp_row = conn.execute(
            "SELECT id FROM style_profiles WHERE series_name = ? ORDER BY is_default DESC, created_at ASC LIMIT 1",
            (row["series_name"],),
        ).fetchone()
        default_style_id = default_sp_row["id"] if default_sp_row else None
        return characters_service.upsert_form_style_settings(
            conn, form_id, style_profile_id, patch, default_style_id=default_style_id
        )


@router.delete("/character-forms/{form_id}")
async def delete_character_form(form_id: str):
    with db.db_conn() as conn:
        row = conn.execute("SELECT id FROM character_forms WHERE id = ?", (form_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Character form not found")
        conn.execute("DELETE FROM character_forms WHERE id = ?", (form_id,))
    return {"deleted": True, "id": form_id}


@router.get("/projects/{project_id}/characters/duplicates")
async def list_duplicate_characters(project_id: str):
    with db.db_conn() as conn:
        exists = conn.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="Project not found")
        groups = characters_service.detect_duplicate_characters(conn, project_id)
        return {"groups": groups, "count": len(groups)}


@router.post("/characters/merge")
async def merge_characters_endpoint(body: CharacterMergeRequest):
    with db.db_conn() as conn:
        try:
            res = characters_service.merge_characters(
                conn,
                target_character_id=body.target_character_id,
                source_character_ids=body.source_character_ids,
                new_name=body.new_name,
                auto_combine_matching_looks=body.auto_combine_matching_looks,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        # Refresh chunk_analyses labels/IDs on any chunks referencing the merged character's forms
        crows = conn.execute(
            """
            SELECT DISTINCT ccf.chunk_id FROM chunk_character_forms ccf
            JOIN character_forms cf ON cf.id = ccf.form_id
            JOIN chunks c ON c.id = ccf.chunk_id
            WHERE c.project_id = ? AND cf.character_id = ?
            """,
            (body.project_id, body.target_character_id),
        ).fetchall()
        for cr in crows:
            _resynthesize_chunk_analysis(conn, body.project_id, cr["chunk_id"])
        bible = characters_service.hydrate_series_characters(conn, body.project_id)
        dups = characters_service.detect_duplicate_characters(conn, body.project_id)
        return {"result": res, "bible": bible, "duplicates": dups}


@router.post("/character-forms/merge")
async def merge_character_forms_endpoint(body: CharacterFormMergeRequest):
    with db.db_conn() as conn:
        try:
            res = characters_service.merge_forms(
                conn,
                target_form_id=body.target_form_id,
                source_form_ids=body.source_form_ids,
                new_name=body.new_name,
                new_form_type=body.new_form_type,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        crows = conn.execute(
            """
            SELECT DISTINCT ccf.chunk_id FROM chunk_character_forms ccf
            JOIN chunks c ON c.id = ccf.chunk_id
            WHERE c.project_id = ? AND ccf.form_id = ?
            """,
            (body.project_id, body.target_form_id),
        ).fetchall()
        for cr in crows:
            _resynthesize_chunk_analysis(conn, body.project_id, cr["chunk_id"])
        bible = characters_service.hydrate_series_characters(conn, body.project_id)
        dups = characters_service.detect_duplicate_characters(conn, body.project_id)
        return {"result": res, "bible": bible, "duplicates": dups}


@router.post("/character-forms/{form_id}/move")
async def move_character_form_endpoint(form_id: str, body: CharacterFormMoveRequest):
    with db.db_conn() as conn:
        try:
            moved = characters_service.move_form_to_character(
                conn,
                form_id=form_id,
                target_character_id=body.target_character_id,
                form_type=body.form_type,
                new_name=body.new_name,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        bible = characters_service.hydrate_series_characters(conn, body.project_id)
        return {"form": moved, "bible": bible}


@router.post("/projects/{project_id}/cast/toggle")
async def toggle_project_cast(project_id: str, body: ProjectCastToggleRequest):
    with db.db_conn() as conn:
        exists = conn.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="Project not found")
        f_exists = conn.execute("SELECT 1 FROM character_forms WHERE id = ?", (body.form_id,)).fetchone()
        if not f_exists:
            raise HTTPException(status_code=404, detail="Character form not found")
        if body.active:
            conn.execute(
                "INSERT INTO project_cast (project_id, form_id) VALUES (?, ?) ON CONFLICT DO NOTHING",
                (project_id, body.form_id),
            )
        else:
            conn.execute(
                "DELETE FROM project_cast WHERE project_id = ? AND form_id = ?",
                (project_id, body.form_id),
            )
        return characters_service.hydrate_series_characters(conn, project_id)


@router.post("/character-forms/{form_id}/media/upload")
async def upload_character_media(
    form_id: str,
    file: UploadFile = File(...),
    bank: str = Form("target"),
    view_angle: str = Form("three_quarter"),
    is_sheet: bool = Form(False),
    set_primary: bool = Form(False),
    style_profile_id: Optional[str] = Form(None),
):
    if bank not in ("source", "target"):
        raise HTTPException(status_code=400, detail="bank must be 'source' or 'target'")
    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT cf.id, c.series_name
            FROM character_forms cf JOIN characters c ON c.id = cf.character_id
            WHERE cf.id = ?
            """,
            (form_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Character form not found")
        series_name = row["series_name"]
        eff_style_id = (
            (style_profile_id or "").strip() or characters_service.ensure_default_style_profile(conn, series_name)
            if bank == "target"
            else None
        )

    media_id = db.new_id("cmed")
    dst_dir = _char_storage_dir(series_name, form_id) / bank
    dst_dir.mkdir(parents=True, exist_ok=True)
    raw_tmp = dst_dir / f"{media_id}.tmp"
    dst_png = dst_dir / f"{media_id}.png"

    async with aiofiles.open(raw_tmp, "wb") as out_f:
        await out_f.write(await file.read())
    try:
        with Image.open(raw_tmp) as im:
            im.convert("RGB").save(dst_png, format="PNG")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")
    finally:
        raw_tmp.unlink(missing_ok=True)

    vec = await asyncio.to_thread(embedder.compute_image_embedding, dst_png)
    now = db.utc_now()
    with db.db_conn() as conn:
        if bank == "target" and eff_style_id:
            has_primary = conn.execute(
                "SELECT 1 FROM character_media WHERE form_id = ? AND bank = 'target' AND style_profile_id = ? AND is_primary = 1",
                (form_id, eff_style_id),
            ).fetchone()
            make_primary = set_primary or not has_primary
            if make_primary:
                conn.execute(
                    "UPDATE character_media SET is_primary = 0 WHERE form_id = ? AND bank = 'target' AND style_profile_id = ?",
                    (form_id, eff_style_id),
                )
        else:
            has_primary = conn.execute(
                "SELECT 1 FROM character_media WHERE form_id = ? AND bank = ? AND is_primary = 1",
                (form_id, bank),
            ).fetchone()
            make_primary = set_primary or not has_primary
            if make_primary:
                conn.execute(
                    "UPDATE character_media SET is_primary = 0 WHERE form_id = ? AND bank = ?",
                    (form_id, bank),
                )
        conn.execute(
            """
            INSERT INTO character_media (
                id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, embedding_json, style_profile_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'uploaded', ?, ?, ?)
            """,
            (
                media_id,
                form_id,
                bank,
                view_angle,
                str(dst_png),
                1 if make_primary else 0,
                1 if (is_sheet or view_angle == "turnaround_sheet") else 0,
                json.dumps(vec) if vec else None,
                eff_style_id,
                now,
            ),
        )
        created = dict(conn.execute("SELECT * FROM character_media WHERE id = ?", (media_id,)).fetchone())
        created["is_primary"] = bool(created["is_primary"])
        created["is_sheet"] = bool(created["is_sheet"])
        created.pop("embedding_json", None)
        return created


@router.post("/character-forms/{form_id}/media/capture")
async def capture_chunk_to_character_media(form_id: str, body: CaptureChunkMediaRequest):
    """Capture a frame from any chunk (source keyframe, stylized keyframe, or rendered clip) into Source or Target bank."""
    with db.db_conn() as conn:
        frow = conn.execute(
            """
            SELECT cf.id, c.series_name
            FROM character_forms cf JOIN characters c ON c.id = cf.character_id
            WHERE cf.id = ?
            """,
            (form_id,),
        ).fetchone()
        if not frow:
            raise HTTPException(status_code=404, detail="Character form not found")
        series_name = frow["series_name"]

        chunk = conn.execute("SELECT * FROM chunks WHERE id = ?", (body.chunk_id,)).fetchone()
        if not chunk:
            raise HTTPException(status_code=404, detail="Chunk not found")
        cd = dict(chunk)
        kf = conn.execute(
            "SELECT file_path FROM keyframe_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
            (body.chunk_id,),
        ).fetchone()
        vid = conn.execute(
            "SELECT file_path FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
            (body.chunk_id,),
        ).fetchone()

    media_id = db.new_id("cmed")
    dst_dir = _char_storage_dir(series_name, form_id) / body.bank
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_png = dst_dir / f"{media_id}.png"

    if body.source_type == "rendered_clip":
        if not vid or not Path(vid["file_path"]).is_file():
            raise HTTPException(status_code=400, detail="Chunk has no active rendered video clip")
        await asyncio.to_thread(
            media.extract_clip_reference_frame,
            Path(vid["file_path"]),
            dst_png,
            body.frame_mode,
            body.frame_offset,
        )
    elif body.source_type == "styled_keyframe":
        if not kf or not Path(kf["file_path"]).is_file():
            raise HTTPException(status_code=400, detail="Chunk has no active stylized keyframe")
        shutil.copy2(Path(kf["file_path"]), dst_png)
    else:
        src_kf = cd.get("source_keyframe_path")
        if body.frame_mode != "first" or body.frame_offset > 0:
            clip_p = cd.get("source_clip_av_path") or cd.get("source_clip_raw_path")
            if clip_p and Path(clip_p).is_file():
                await asyncio.to_thread(
                    media.extract_clip_reference_frame,
                    Path(clip_p),
                    dst_png,
                    body.frame_mode,
                    body.frame_offset,
                )
            elif src_kf and Path(src_kf).is_file():
                shutil.copy2(Path(src_kf), dst_png)
            else:
                raise HTTPException(status_code=400, detail="Source chunk media missing")
        elif src_kf and Path(src_kf).is_file():
            shutil.copy2(Path(src_kf), dst_png)
        else:
            raise HTTPException(status_code=400, detail="Source keyframe missing")

    if body.crop_bbox:
        clean_box = vision.sanitize_bbox_2d(body.crop_bbox)
        if not clean_box:
            dst_png.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Invalid crop_bbox (expected [x1, y1, x2, y2] in 0..1000)")
        cropped = await asyncio.to_thread(vision.crop_sighting_bbox, dst_png, clean_box, dst_png, 0.04)
        if not cropped:
            dst_png.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Failed to crop selected frame region")

    vec = await asyncio.to_thread(embedder.compute_image_embedding, dst_png)
    now = db.utc_now()
    with db.db_conn() as conn:
        eff_style_id = (
            (body.style_profile_id or "").strip()
            or characters_service.ensure_default_style_profile(conn, series_name, project_id=cd.get("project_id"))
            if body.bank == "target"
            else None
        )
        if body.bank == "target" and eff_style_id:
            has_primary = conn.execute(
                "SELECT 1 FROM character_media WHERE form_id = ? AND bank = 'target' AND style_profile_id = ? AND is_primary = 1",
                (form_id, eff_style_id),
            ).fetchone()
            make_primary = body.set_primary or not has_primary
            if make_primary:
                conn.execute(
                    "UPDATE character_media SET is_primary = 0 WHERE form_id = ? AND bank = 'target' AND style_profile_id = ?",
                    (form_id, eff_style_id),
                )
        else:
            has_primary = conn.execute(
                "SELECT 1 FROM character_media WHERE form_id = ? AND bank = ? AND is_primary = 1",
                (form_id, body.bank),
            ).fetchone()
            make_primary = body.set_primary or not has_primary
            if make_primary:
                conn.execute(
                    "UPDATE character_media SET is_primary = 0 WHERE form_id = ? AND bank = ?",
                    (form_id, body.bank),
                )
        conn.execute(
            """
            INSERT INTO character_media (
                id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, source_chunk_id, embedding_json, style_profile_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 0, 'captured', ?, ?, ?, ?)
            """,
            (
                media_id,
                form_id,
                body.bank,
                body.view_angle,
                str(dst_png),
                1 if make_primary else 0,
                body.chunk_id,
                json.dumps(vec) if vec else None,
                eff_style_id,
                now,
            ),
        )
        created = dict(conn.execute("SELECT * FROM character_media WHERE id = ?", (media_id,)).fetchone())
        created["is_primary"] = bool(created["is_primary"])
        created["is_sheet"] = bool(created["is_sheet"])
        created.pop("embedding_json", None)
        return created


@router.patch("/character-media/{media_id}")
async def patch_character_media(media_id: str, body: CharacterMediaPatchRequest):
    patch = body.model_dump(exclude_unset=True)
    with db.db_conn() as conn:
        row = conn.execute("SELECT * FROM character_media WHERE id = ?", (media_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Character media not found")
        cur = dict(row)
        target_bank = patch.get("bank") or cur["bank"]
        if patch.get("is_primary") is True:
            conn.execute(
                "UPDATE character_media SET is_primary = 0 WHERE form_id = ? AND bank = ?",
                (cur["form_id"], target_bank),
            )
        sets: List[str] = []
        vals: List[Any] = []
        for k, v in patch.items():
            if k in ("is_primary", "is_sheet"):
                sets.append(f"{k} = ?")
                vals.append(1 if v else 0)
            else:
                sets.append(f"{k} = ?")
                vals.append(v)
        if sets:
            vals.append(media_id)
            conn.execute(f"UPDATE character_media SET {', '.join(sets)} WHERE id = ?", vals)
        updated = dict(conn.execute("SELECT * FROM character_media WHERE id = ?", (media_id,)).fetchone())
        updated["is_primary"] = bool(updated["is_primary"])
        updated["is_sheet"] = bool(updated["is_sheet"])
        updated.pop("embedding_json", None)
        return updated


@router.delete("/character-media/{media_id}")
async def delete_character_media(
    media_id: str,
    reason_tag: Optional[str] = None,
    note: str = "",
):
    from .. import taste_memory

    learned: Dict[str, Any] = {}
    with db.db_conn() as conn:
        row = conn.execute("SELECT * FROM character_media WHERE id = ?", (media_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Character media not found")
        d = dict(row)
        # Tier 1 + Tier 4: Silently archive deleted Target Bank views into `_rejected/`,
        # log a `(winner, loser)` DPO preference pair, and update Taste Memory rules!
        try:
            learned = taste_memory.archive_rejected_media_and_learn(
                conn,
                d,
                reason_tag=reason_tag,
                note=note,
            )
        except Exception:
            learned = {}
        conn.execute("DELETE FROM character_media WHERE id = ?", (media_id,))
        if d["is_primary"]:
            nxt = conn.execute(
                "SELECT id FROM character_media WHERE form_id = ? AND bank = ? ORDER BY created_at DESC LIMIT 1",
                (d["form_id"], d["bank"]),
            ).fetchone()
            if nxt:
                conn.execute("UPDATE character_media SET is_primary = 1 WHERE id = ?", (nxt["id"],))
        # Only unlink files inside our managed _character_vault folder
        try:
            fp = Path(d["file_path"])
            vault = (config.PROJECTS_DIR / "_character_vault").resolve()
            if fp.resolve().is_relative_to(vault):
                fp.unlink(missing_ok=True)
        except Exception:
            pass
    return {"deleted": True, "id": media_id, "taste_learned": learned}


# ---------------------------------------------------------------------------
# Stage B: Google Photos-Style Unknowns & Recommendations Triage Inbox
# ---------------------------------------------------------------------------


def _hydrate_sighting_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    bbox_raw = db.parse_json_col(d.pop("bbox_json", None), None)
    bbox = vision.sanitize_bbox_2d(bbox_raw) if bbox_raw else None
    d["bbox"] = bbox
    full_p = d.get("full_frame_path") or ""
    crop_p = d.get("crop_path") or ""
    d["has_crop"] = bool(bbox and crop_p and crop_p != full_p)
    return d


@router.get("/projects/{project_id}/sightings")
async def list_project_sightings(project_id: str):
    with db.db_conn() as conn:
        exists = conn.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="Project not found")

        rows = conn.execute(
            """
            SELECT s.*, cf.name AS predicted_form_name, c.name AS predicted_character_name,
                   rf.name AS resolved_form_name, rc.name AS resolved_character_name
            FROM character_sightings s
            LEFT JOIN character_forms cf ON cf.id = s.predicted_form_id
            LEFT JOIN characters c ON c.id = cf.character_id
            LEFT JOIN character_forms rf ON rf.id = s.resolved_form_id
            LEFT JOIN characters rc ON rc.id = rf.character_id
            WHERE s.project_id = ?
            ORDER BY s.chunk_index ASC, s.created_at ASC
            """,
            (project_id,),
        ).fetchall()

        unknown_unreviewed: List[Dict[str, Any]] = []
        rec_unreviewed: List[Dict[str, Any]] = []
        all_unreviewed_by_chunk: Dict[str, List[Dict[str, Any]]] = {}
        frame_siblings: Dict[str, List[Dict[str, Any]]] = {}
        resolved_count = 0
        unboxed_count = 0

        for r in rows:
            d = dict(r)
            vec = db.parse_json_col(d.pop("embedding_json", None), None)
            _hydrate_sighting_dict(d)

            # Build lightweight sibling reference for overlay boxes on the same frame
            if d["triage_status"] in ("unreviewed", "confirmed"):
                frame_siblings.setdefault(d["chunk_id"], []).append(
                    {
                        "id": d["id"],
                        "chunk_id": d["chunk_id"],
                        "chunk_index": d["chunk_index"],
                        "label": d["label"],
                        "description": d["description"],
                        "predicted_form_id": d.get("predicted_form_id"),
                        "predicted_character_name": d.get("predicted_character_name"),
                        "predicted_form_name": d.get("predicted_form_name"),
                        "resolved_form_id": d.get("resolved_form_id"),
                        "resolved_character_name": d.get("resolved_character_name"),
                        "resolved_form_name": d.get("resolved_form_name"),
                        "confidence": d["confidence"],
                        "triage_status": d["triage_status"],
                        "bbox": d["bbox"],
                    }
                )

            if d["triage_status"] != "unreviewed":
                resolved_count += 1
                continue

            if not d["bbox"]:
                unboxed_count += 1

            all_unreviewed_by_chunk.setdefault(d["chunk_id"], []).append(d)
            d["_embedding"] = vec
            if d.get("predicted_form_id"):
                rec_unreviewed.append(d)
            else:
                unknown_unreviewed.append(d)

        # Annotate how many unreviewed detections share the same chunk frame
        for lst in (unknown_unreviewed, rec_unreviewed):
            for item in lst:
                item["frame_sighting_count"] = len(all_unreviewed_by_chunk.get(item["chunk_id"], []))

        # Visually cluster unknown sightings (using per-crop embeddings when boxed!)
        clusters_raw = embedder.cluster_sightings(
            [
                {
                    "id": u["id"],
                    "label": u["label"],
                    "embedding": u.get("_embedding"),
                    "item": u,
                }
                for u in unknown_unreviewed
            ]
        )

        unknown_clusters: List[Dict[str, Any]] = []
        for cl in clusters_raw:
            items: List[Dict[str, Any]] = []
            for m in cl["members"]:
                it = dict(m["item"])
                it.pop("_embedding", None)
                items.append(it)
            unknown_clusters.append(
                {
                    "cluster_id": cl["cluster_id"],
                    "representative_label": cl["representative_label"],
                    "count": len(items),
                    "sightings": items,
                }
            )

        clean_recs: List[Dict[str, Any]] = []
        for rec in rec_unreviewed:
            rc = dict(rec)
            rc.pop("_embedding", None)
            clean_recs.append(rc)

        # Multi-Character Frames view: chunks with 2+ unreviewed sightings (or 1 unreviewed + confirmed sibling)
        multi_character_frames: List[Dict[str, Any]] = []
        for cid, u_list in all_unreviewed_by_chunk.items():
            sibs = frame_siblings.get(cid, [])
            if len(u_list) >= 2 or len(sibs) >= 2:
                clean_items = []
                for it in u_list:
                    ci = dict(it)
                    ci.pop("_embedding", None)
                    clean_items.append(ci)
                multi_character_frames.append(
                    {
                        "chunk_id": cid,
                        "chunk_index": int(u_list[0]["chunk_index"]),
                        "unreviewed_count": len(clean_items),
                        "total_frame_sightings": len(sibs),
                        "sightings": clean_items,
                    }
                )
        multi_character_frames.sort(key=lambda x: x["chunk_index"])

        return {
            "unknown_clusters": unknown_clusters,
            "review_recommendations": clean_recs,
            "multi_character_frames": multi_character_frames,
            "frame_siblings": frame_siblings,
            "counts": {
                "unknowns": len(unknown_unreviewed),
                "unknown_clusters": len(unknown_clusters),
                "recommendations": len(clean_recs),
                "multi_char_frames": len(multi_character_frames),
                "unboxed_count": unboxed_count,
                "total_unreviewed": len(unknown_unreviewed) + len(clean_recs),
                "resolved": resolved_count,
            },
        }


@router.post("/projects/{project_id}/sightings/resolve")
async def resolve_sightings(project_id: str, body: SightingResolveRequest):
    """
    Google Photos-style resolution with explicit Keep / Source Bank / Discard / Reassign controls:
      - confirm: True (accept predicted_form_id)
      - reassign: Wrong character -> replace predicted_form_id with target_form_id cleanly
      - reject: False (dismiss predicted_form_id and remove from chunk if present)
      - create_character: create new Character + Form from unknown cluster
      - create_form: add new Form/Transformation/Accessory under existing Character
      - merge_into_form: assign unknown sightings to an existing Character Form
      - ignore: mark sighting(s) ignored (e.g. background clutter / hallucination)
    Supports explicit `source_bank_sighting_ids` and atomic `discard_sighting_ids`.
    """
    if not body.sighting_ids and not body.discard_sighting_ids:
        raise HTTPException(status_code=400, detail="Provide at least one sighting_id or discard_sighting_id")

    with db.db_conn() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        series_name = characters_service.get_project_series_name(conn, project_id)

        discarded_count = 0
        affected_chunks: List[str] = []

        # Process explicit atomic discards first (e.g. hallucinations marked in a cluster)
        discard_ids = [sid for sid in (body.discard_sighting_ids or []) if sid not in (body.sighting_ids or [])]
        if discard_ids:
            dph = ",".join("?" for _ in discard_ids)
            d_rows = conn.execute(
                f"SELECT * FROM character_sightings WHERE project_id = ? AND id IN ({dph})",
                [project_id] + discard_ids,
            ).fetchall()
            for dr in d_rows:
                conn.execute("UPDATE character_sightings SET triage_status = 'ignored' WHERE id = ?", (dr["id"],))
                discarded_count += 1
                if dr["chunk_id"] and dr["chunk_id"] not in affected_chunks:
                    affected_chunks.append(dr["chunk_id"])

        sightings: List[Dict[str, Any]] = []
        if body.sighting_ids:
            ph = ",".join("?" for _ in body.sighting_ids)
            s_rows = conn.execute(
                f"SELECT * FROM character_sightings WHERE project_id = ? AND id IN ({ph})",
                [project_id] + body.sighting_ids,
            ).fetchall()
            sightings = [dict(r) for r in s_rows]

        if not sightings and discarded_count == 0:
            raise HTTPException(status_code=404, detail="No matching sightings found")

        now = db.utc_now()
        resolved_form_id: Optional[str] = None
        added_src = 0

        if sightings:
            if body.action == "ignore":
                for s in sightings:
                    conn.execute(
                        "UPDATE character_sightings SET triage_status = 'ignored' WHERE id = ?",
                        (s["id"],),
                    )
                    discarded_count += 1
                    if s["chunk_id"] and s["chunk_id"] not in affected_chunks:
                        affected_chunks.append(s["chunk_id"])
            elif body.action == "reject":
                for s in sightings:
                    conn.execute(
                        "UPDATE character_sightings SET triage_status = 'rejected' WHERE id = ?",
                        (s["id"],),
                    )
                    if s.get("predicted_form_id"):
                        conn.execute(
                            "DELETE FROM chunk_character_forms WHERE chunk_id = ? AND form_id = ?",
                            (s["chunk_id"], s["predicted_form_id"]),
                        )
                    if s["chunk_id"] and s["chunk_id"] not in affected_chunks:
                        affected_chunks.append(s["chunk_id"])
            else:
                # Resolve target form_id
                if body.action == "confirm":
                    resolved_form_id = body.target_form_id or sightings[0].get("predicted_form_id")
                    if not resolved_form_id:
                        raise HTTPException(status_code=400, detail="Sighting has no predicted_form_id to confirm")
                elif body.action in ("merge_into_form", "reassign"):
                    if not body.target_form_id:
                        raise HTTPException(status_code=400, detail=f"target_form_id required for {body.action}")
                    resolved_form_id = body.target_form_id
                elif body.action == "create_character":
                    cname = (body.character_name or sightings[0].get("label") or "").strip()
                    if not cname:
                        raise HTTPException(status_code=400, detail="character_name required")
                    fname = (body.form_name or "Primary").strip()
                    sdesc = (body.source_description or sightings[0].get("description") or f"{cname} ({fname})").strip()
                    tdesc = (
                        body.target_description.strip()
                        if body.target_description and body.target_description.strip()
                        else workflows.sanitize_studio_subject_description(sdesc, fallback=f"{cname} ({fname})")
                    )
                    char_id = db.new_id("chr")
                    resolved_form_id = db.new_id("frm")
                    conn.execute(
                        "INSERT INTO characters (id, series_name, entity_category, name, faction, notes, created_at, updated_at) VALUES (?, ?, ?, ?, ?, '', ?, ?)",
                        (char_id, series_name, body.entity_category, cname, body.faction.strip(), now, now),
                    )
                    conn.execute(
                        """
                        INSERT INTO character_forms (
                            id, character_id, name, form_type, source_description, target_description, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (resolved_form_id, char_id, fname, body.form_type, sdesc, tdesc, now, now),
                    )
                elif body.action == "create_form":
                    if not body.character_id:
                        raise HTTPException(status_code=400, detail="character_id required for create_form")
                    crow = conn.execute("SELECT name FROM characters WHERE id = ?", (body.character_id,)).fetchone()
                    if not crow:
                        raise HTTPException(status_code=404, detail="Character not found")
                    raw_fn = (body.form_name or "").strip()
                    if not raw_fn:
                        existing_forms = conn.execute(
                            "SELECT name, form_type FROM character_forms WHERE character_id = ?",
                            (body.character_id,),
                        ).fetchall()
                        fname = characters_service.next_alternate_look_name(existing_forms)
                    else:
                        fname = raw_fn
                    sdesc = (body.source_description or sightings[0].get("description") or f"{crow['name']} ({fname})").strip()
                    tdesc = (
                        body.target_description.strip()
                        if body.target_description and body.target_description.strip()
                        else workflows.sanitize_studio_subject_description(sdesc, fallback=f"{crow['name']} ({fname})")
                    )
                    resolved_form_id = db.new_id("frm")
                    conn.execute(
                        """
                        INSERT INTO character_forms (
                            id, character_id, name, form_type, source_description, target_description, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (resolved_form_id, body.character_id, fname, body.form_type, sdesc, tdesc, now, now),
                    )

                assert resolved_form_id is not None
                conn.execute(
                    "INSERT INTO project_cast (project_id, form_id) VALUES (?, ?) ON CONFLICT DO NOTHING",
                    (project_id, resolved_form_id),
                )

                # Add chosen sightings (preferring cropped regions!) to Source Reference Bank
                if body.add_to_source_bank:
                    explicit_sb = set(body.source_bank_sighting_ids) if body.source_bank_sighting_ids is not None else None
                    sb_candidates = [s for s in sightings if explicit_sb is None or s["id"] in explicit_sb]
                    max_saves = len(sb_candidates) if explicit_sb is not None else 4
                    dst_dir = _char_storage_dir(series_name, resolved_form_id) / "source"
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    has_primary = conn.execute(
                        "SELECT 1 FROM character_media WHERE form_id = ? AND bank = 'source' AND is_primary = 1",
                        (resolved_form_id,),
                    ).fetchone()
                    seen_src_paths = set()
                    for s in sb_candidates:
                        if added_src >= max_saves:
                            break
                        cp = Path(s["crop_path"])
                        if not cp.is_file() or str(cp) in seen_src_paths:
                            continue
                        seen_src_paths.add(str(cp))
                        mid = db.new_id("cmed")
                        dst_png = dst_dir / f"{mid}.png"
                        shutil.copy2(cp, dst_png)
                        from .. import source_cutout
                        source_cutout.extract_clean_source_cutout(dst_png, dst_png)
                        vec = embedder.compute_image_embedding(dst_png) or db.parse_json_col(s.get("embedding_json"), None)
                        if source_cutout.find_duplicate_source_media(conn, resolved_form_id, dst_png, vec):
                            dst_png.unlink(missing_ok=True)
                            source_cutout.raw_backup_path_for(dst_png).unlink(missing_ok=True)
                            continue
                        is_prim = 1 if (not has_primary and added_src == 0) else 0
                        view_angle = (s.get("suggested_angle") or "").strip() or "three_quarter"
                        q_score = s.get("quality_score")
                        conn.execute(
                            """
                            INSERT INTO character_media (
                                id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, source_chunk_id, embedding_json, quality_score, created_at
                            ) VALUES (?, ?, 'source', ?, ?, ?, 0, 'triage', ?, ?, ?, ?)
                            """,
                            (mid, resolved_form_id, view_angle, str(dst_png), is_prim, s["chunk_id"], json.dumps(vec) if vec else None, q_score, now),
                        )
                        added_src += 1

                # Mark sightings resolved & back-propagate form attachment onto chunks
                for s in sightings:
                    conn.execute(
                        "UPDATE character_sightings SET triage_status = 'confirmed', resolved_form_id = ? WHERE id = ?",
                        (resolved_form_id, s["id"]),
                    )
                    if body.back_propagate:
                        cid = s["chunk_id"]
                        # On reassign, cleanly remove the wrong predicted_form_id from the chunk first
                        if body.action == "reassign" and s.get("predicted_form_id") and s["predicted_form_id"] != resolved_form_id:
                            conn.execute(
                                "DELETE FROM chunk_character_forms WHERE chunk_id = ? AND form_id = ?",
                                (cid, s["predicted_form_id"]),
                            )
                        existing_forms = [
                            r["form_id"]
                            for r in conn.execute(
                                "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                                (cid,),
                            ).fetchall()
                        ]
                        if resolved_form_id not in existing_forms and len(existing_forms) < 3:
                            next_slot = len(existing_forms) + 1
                            conn.execute(
                                "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                                (cid, resolved_form_id, next_slot),
                            )
                    if s["chunk_id"] and s["chunk_id"] not in affected_chunks:
                        affected_chunks.append(s["chunk_id"])

        # Zero-cost re-synthesis of grounded prompts on affected chunks
        for cid in affected_chunks:
            _resynthesize_chunk_analysis(conn, project_id, cid)

        bible = characters_service.hydrate_series_characters(conn, project_id)
        return {
            "resolved_count": len(sightings),
            "discarded_count": discarded_count,
            "source_bank_added": added_src,
            "resolved_form_id": resolved_form_id,
            "affected_chunk_ids": affected_chunks,
            "bible": bible,
        }


@router.patch("/sightings/{sighting_id}/bbox")
async def update_sighting_bbox(sighting_id: str, body: SightingBBoxUpdateRequest):
    """Manually draw or refine a sighting's 2D bounding box [x1, y1, x2, y2] (0-1000) and re-crop it."""
    clean_bbox = vision.sanitize_bbox_2d(body.bbox)
    if not clean_bbox:
        raise HTTPException(status_code=400, detail="Bounding box is too small or invalid (expected [x1, y1, x2, y2] in 0-1000)")

    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT s.*, p.work_dir, c.source_keyframe_path
            FROM character_sightings s
            JOIN projects p ON p.id = s.project_id
            LEFT JOIN chunks c ON c.id = s.chunk_id
            WHERE s.id = ?
            """,
            (sighting_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Sighting not found")
        sd = dict(row)

    frame_str = sd.get("full_frame_path") or sd.get("source_keyframe_path") or sd.get("crop_path")
    frame_path = Path(frame_str) if frame_str else None
    if not frame_path or not frame_path.is_file():
        raise HTTPException(status_code=404, detail="Source keyframe image not found on disk")

    crops_dir = Path(sd["work_dir"]) / "sighting_crops"
    crop_dst = crops_dir / f"{sighting_id}.png"
    cropped = await asyncio.to_thread(vision.crop_sighting_bbox, frame_path, clean_bbox, crop_dst)
    if not cropped or not cropped.is_file():
        raise HTTPException(status_code=400, detail="Failed to crop bounding box from frame")

    emb = await asyncio.to_thread(embedder.compute_image_embedding, cropped)
    with db.db_conn() as conn:
        conn.execute(
            """
            UPDATE character_sightings
            SET bbox_json = ?, full_frame_path = ?, crop_path = ?,
                embedding_json = COALESCE(?, embedding_json)
            WHERE id = ?
            """,
            (json.dumps(clean_bbox), str(frame_path), str(cropped), json.dumps(emb) if emb else None, sighting_id),
        )
        updated = dict(conn.execute("SELECT * FROM character_sightings WHERE id = ?", (sighting_id,)).fetchone())
        updated.pop("embedding_json", None)
        return _hydrate_sighting_dict(updated)


@router.post("/projects/{project_id}/sightings/manual")
async def create_manual_sighting(project_id: str, body: SightingManualCreateRequest):
    """
    User-drawn bounding box on a chunk keyframe (e.g. splitting a multi-character frame or tagging a missed character).
    Optionally assigns it directly to `target_form_id`, saves the tight crop to Source Ref Bank, and updates the chunk.
    """
    clean_bbox = vision.sanitize_bbox_2d(body.bbox)
    if not clean_bbox:
        raise HTTPException(status_code=400, detail="Bounding box is too small or invalid")

    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        chunk = db.row_to_dict(
            conn.execute("SELECT * FROM chunks WHERE id = ? AND project_id = ?", (body.chunk_id, project_id)).fetchone()
        )
        if not proj or not chunk:
            raise HTTPException(status_code=404, detail="Project or chunk not found")
        series_name = characters_service.get_project_series_name(conn, project_id)

    frame_str = chunk.get("source_keyframe_path")
    frame_path = Path(frame_str) if frame_str else None
    if not frame_path or not frame_path.is_file():
        raise HTTPException(status_code=404, detail="Chunk source keyframe missing on disk")

    sgt_id = db.new_id("sgt")
    crops_dir = Path(proj["work_dir"]) / "sighting_crops"
    crop_dst = crops_dir / f"{sgt_id}.png"
    cropped = await asyncio.to_thread(vision.crop_sighting_bbox, frame_path, clean_bbox, crop_dst)
    if not cropped or not cropped.is_file():
        raise HTTPException(status_code=400, detail="Failed to crop bounding box")

    emb = await asyncio.to_thread(embedder.compute_image_embedding, cropped)
    now = db.utc_now()
    triage_status = "confirmed" if body.target_form_id else "unreviewed"

    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO character_sightings (
                id, project_id, chunk_id, chunk_index, crop_path, full_frame_path, bbox_json,
                embedding_json, predicted_form_id, confidence, label, description,
                triage_status, resolved_form_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sgt_id,
                project_id,
                body.chunk_id,
                int(chunk["chunk_index"]),
                str(cropped),
                str(frame_path),
                json.dumps(clean_bbox),
                json.dumps(emb) if emb else None,
                body.target_form_id,
                1.0 if body.target_form_id else 0.0,
                body.label.strip(),
                body.description.strip(),
                triage_status,
                body.target_form_id,
                now,
            ),
        )
        if body.target_form_id:
            conn.execute(
                "INSERT INTO project_cast (project_id, form_id) VALUES (?, ?) ON CONFLICT DO NOTHING",
                (project_id, body.target_form_id),
            )
            if body.add_to_source_bank:
                dst_dir = _char_storage_dir(series_name, body.target_form_id) / "source"
                dst_dir.mkdir(parents=True, exist_ok=True)
                has_primary = conn.execute(
                    "SELECT 1 FROM character_media WHERE form_id = ? AND bank = 'source' AND is_primary = 1",
                    (body.target_form_id,),
                ).fetchone()
                mid = db.new_id("cmed")
                dst_png = dst_dir / f"{mid}.png"
                shutil.copy2(cropped, dst_png)
                from .. import source_cutout
                source_cutout.extract_clean_source_cutout(dst_png, dst_png)
                cut_emb = embedder.compute_image_embedding(dst_png) or emb
                conn.execute(
                    """
                    INSERT INTO character_media (
                        id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, source_chunk_id, embedding_json, created_at
                    ) VALUES (?, ?, 'source', 'three_quarter', ?, ?, 0, 'triage', ?, ?, ?)
                    """,
                    (mid, body.target_form_id, str(dst_png), 0 if has_primary else 1, body.chunk_id, json.dumps(cut_emb) if cut_emb else None, now),
                )
            if body.back_propagate:
                # Clear legacy chunk_character_sheets when attaching modern Character Bible forms
                conn.execute("DELETE FROM chunk_character_sheets WHERE chunk_id = ?", (body.chunk_id,))
                existing_forms = [
                    r["form_id"]
                    for r in conn.execute(
                        "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                        (body.chunk_id,),
                    ).fetchall()
                ]
                if body.target_form_id not in existing_forms and len(existing_forms) < 3:
                    conn.execute(
                        "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                        (body.chunk_id, body.target_form_id, len(existing_forms) + 1),
                    )
                _resynthesize_chunk_analysis(conn, project_id, body.chunk_id)

        created = dict(conn.execute("SELECT * FROM character_sightings WHERE id = ?", (sgt_id,)).fetchone())
        created.pop("embedding_json", None)
        return _hydrate_sighting_dict(created)


@router.post("/projects/{project_id}/sightings/locate-boxes")
async def enqueue_locate_sighting_boxes(
    project_id: str,
    body: SightingLocateBoxesRequest,
    request: Request,
):
    """Queue a fast local Vision grounding pass to populate 2D bounding boxes & tight crops for existing unboxed sightings."""
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        sql = "SELECT COUNT(*) AS n, COUNT(DISTINCT chunk_id) AS frames FROM character_sightings WHERE project_id = ? AND triage_status = 'unreviewed'"
        params: List[Any] = [project_id]
        if body.sighting_ids:
            ph = ",".join("?" for _ in body.sighting_ids)
            sql += f" AND id IN ({ph})"
            params.extend(body.sighting_ids)
        if body.only_missing:
            sql += " AND (bbox_json IS NULL OR bbox_json = '')"
        row = conn.execute(sql, params).fetchone()
        n = int(row["n"]) if row else 0
        frames = int(row["frames"]) if row else 0

    if n == 0:
        return {"job": None, "target_count": 0, "unique_frames": 0}

    jm = request.app.state.job_manager
    vmodel = proj.get("vision_model") or config.DEFAULT_VISION_MODEL
    job = await jm.enqueue_job(
        project_id=project_id,
        job_type="locate_boxes",
        model_id=vmodel,
        stage_label=f"Locate boxes for {n} sighting(s) across {frames} frame(s)",
        payload={"sighting_ids": body.sighting_ids, "only_missing": body.only_missing},
    )
    return {"job": job, "target_count": n, "unique_frames": frames}


@router.post("/projects/{project_id}/characters/cutout-source-bank")
async def batch_cutout_series_source_bank(project_id: str, restitch_source_sheets: bool = True):
    """
    Batch-isolate every Source Reference Bank crop across the project's series onto a clean
    neutral studio backdrop (preserving *_raw.png originals), refresh DINOv2 embeddings,
    and re-stitch multi-angle Source Reference Sheets.
    """
    from .. import source_cutout

    with db.db_conn() as conn:
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        series_name = characters_service.get_project_series_name(conn, project_id)

    def _run() -> Dict[str, Any]:
        with db.db_conn() as conn:
            return source_cutout.cutout_all_source_bank_for_series(
                conn,
                series_name,
                restitch_source_sheets=restitch_source_sheets,
                allow_download=True,
            )

    summary = await asyncio.to_thread(_run)
    return summary


@router.post("/projects/{project_id}/characters/dedupe-source-bank")
async def batch_dedupe_series_source_bank(project_id: str, restitch_source_sheets: bool = True):
    """
    Detect and delete exact/near-duplicate Source Reference Bank crops across the project's
    series (dHash + DINOv2), keeping the sharpest crop per duplicate cluster and re-stitching
    affected Source Reference Sheets.
    """
    from .. import source_cutout

    with db.db_conn() as conn:
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        series_name = characters_service.get_project_series_name(conn, project_id)

    def _run() -> Dict[str, Any]:
        with db.db_conn() as conn:
            return source_cutout.deduplicate_source_bank_for_series(
                conn,
                series_name,
                restitch_source_sheets=restitch_source_sheets,
            )

    summary = await asyncio.to_thread(_run)
    return summary


@router.post("/projects/{project_id}/characters/audit-source-bank")
async def batch_audit_and_prune_source_bank(
    project_id: str,
    max_per_angle: int = 2,
    max_per_form: int = 8,
    rerun_island_cutout: bool = True,
    restitch_source_sheets: bool = True,
):
    """
    Run Connected-Component Island Pruning + local Qwen3-VL Quality Audit across the series'
    Source Reference Bank: removes crops with burnt-in credit text, overlapping bystander
    characters, or heavy clutter, enforces max 2 crops/angle (8/form), and re-stitches Source Sheets.
    """
    from .. import source_cutout

    try:
        return await source_cutout.audit_and_prune_source_bank_for_series(
            project_id,
            max_per_angle=max(1, min(4, int(max_per_angle))),
            max_per_form=max(2, min(16, int(max_per_form))),
            rerun_island_cutout=rerun_island_cutout,
            restitch_source_sheets=restitch_source_sheets,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/projects/{project_id}/characters/auto-build-sheets")
async def enqueue_auto_build_cast_sheets(
    project_id: str,
    body: AutoBuildSheetsRequest,
    request: Request,
):
    """
    Queue the 6-stage Autonomous Cast Sheet Builder job:
      1) Source Bank capture & hygiene (Auto-Scout + Island Cutout + VLM Audit)
      2) Frontier Hero generation for forms missing a Target Hero
      3) Local ComfyUI Cohesive Multi-Angle generation for missing views
      4) Automatic local Qwen3-VL Evaluator Pass 1
      5) Bounded Frontier Fix/Redo (max 1 rescue per failing view)
      6) Final Evaluator Pass 2 -> Auto-Accept + Turnaround Stitch OR Escalate to Director Inbox
    """
    with db.db_conn() as conn:
        proj = conn.execute("SELECT id, name FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        bible = characters_service.hydrate_series_characters(conn, project_id)

    target_count = (
        len(body.form_ids)
        if body.form_ids
        else sum(
            len(c["forms"])
            for c in bible["characters"]
            if not body.characters_only or (c.get("entity_category") or "character") == "character"
        )
    )
    jm = request.app.state.job_manager
    job = await jm.enqueue_job(
        project_id=project_id,
        job_type="sheet_autopilot",
        model_id="frontier_nano_banana" if body.allow_frontier else body.local_view_model,
        stage_label=f"Auto-Build Cast Sheets ({target_count} form(s) · Frontier Hero + Local Views + QA)",
        payload={
            "form_ids": body.form_ids,
            "characters_only": body.characters_only,
            "run_source_scout": body.run_source_scout,
            "allow_frontier": body.allow_frontier,
            "local_view_model": body.local_view_model,
            "local_candidates_per_angle": body.local_candidates_per_angle,
            "pass_threshold": body.pass_threshold,
            "evaluate_existing_views": body.evaluate_existing_views,
            "force_regenerate_hero": body.force_regenerate_hero,
            "replace_existing_views": body.replace_existing_views,
            "custom_hero_directive": body.custom_hero_directive,
        },
    )
    return {"job": job, "target_form_count": target_count}


# ---------------------------------------------------------------------------
# Stage C: Native Local Character Sheet Studio (0-GPU stitch + Local ComfyUI)
# ---------------------------------------------------------------------------


@router.post("/character-forms/{form_id}/studio/assemble-source-sheet")
async def assemble_source_reference_sheet(form_id: str):
    """Zero-GPU Pillow stitch of Source Ref Bank frames into a labeled Source Reference Sheet."""
    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT cf.*, c.name AS character_name, c.series_name
            FROM character_forms cf JOIN characters c ON c.id = cf.character_id
            WHERE cf.id = ?
            """,
            (form_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Character form not found")
        fd = dict(row)
        m_rows = conn.execute(
            "SELECT * FROM character_media WHERE form_id = ? AND bank = 'source' AND is_sheet = 0 ORDER BY is_primary DESC, created_at ASC",
            (form_id,),
        ).fetchall()
        items = [dict(r) for r in m_rows]
    if not items:
        raise HTTPException(status_code=400, detail="Add at least 1 frame to the Source Reference Bank first")

    media_id = db.new_id("cmed")
    dst_dir = _char_storage_dir(fd["series_name"], form_id) / "source"
    out_png = dst_dir / f"{media_id}_source_sheet.png"
    await asyncio.to_thread(
        characters_service.assemble_sheet_collage,
        items,
        f"{fd['character_name']} — {fd['name']} (SOURCE REF SHEET)",
        out_png,
        subtitle=f"{len(items[:6])} source captures · used by Swimlane 3.5 for exact source matching",
    )
    vec = await asyncio.to_thread(embedder.compute_image_embedding, out_png)
    now = db.utc_now()
    with db.db_conn() as conn:
        conn.execute("UPDATE character_media SET is_primary = 0 WHERE form_id = ? AND bank = 'source'", (form_id,))
        conn.execute(
            """
            INSERT INTO character_media (
                id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, embedding_json, created_at
            ) VALUES (?, ?, 'source', 'turnaround_sheet', ?, 1, 1, 'studio_stitched', ?, ?)
            """,
            (media_id, form_id, str(out_png), json.dumps(vec) if vec else None, now),
        )
        created = dict(conn.execute("SELECT * FROM character_media WHERE id = ?", (media_id,)).fetchone())
        created["is_primary"] = bool(created["is_primary"])
        created["is_sheet"] = bool(created["is_sheet"])
        created.pop("embedding_json", None)
        return created


@router.post("/character-forms/{form_id}/studio/stitch-target-sheet")
async def stitch_target_turnaround_sheet(form_id: str, style_profile_id: Optional[str] = None):
    """Zero-GPU Pillow stitch of approved Target Bank angle views into a labeled Target Turnaround Sheet."""
    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT cf.*, c.name AS character_name, c.series_name
            FROM character_forms cf JOIN characters c ON c.id = cf.character_id
            WHERE cf.id = ?
            """,
            (form_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Character form not found")
        fd = dict(row)
        default_style_id = characters_service.ensure_default_style_profile(conn, fd["series_name"])
        eff_style_id = (style_profile_id or "").strip() or default_style_id
        if eff_style_id == default_style_id:
            m_rows = conn.execute(
                """
                SELECT * FROM character_media
                WHERE form_id = ? AND bank = 'target' AND is_sheet = 0
                  AND (style_profile_id = ? OR style_profile_id IS NULL)
                ORDER BY is_primary DESC, created_at ASC
                """,
                (form_id, eff_style_id),
            ).fetchall()
        else:
            m_rows = conn.execute(
                """
                SELECT * FROM character_media
                WHERE form_id = ? AND bank = 'target' AND is_sheet = 0
                  AND style_profile_id = ?
                ORDER BY is_primary DESC, created_at ASC
                """,
                (form_id, eff_style_id),
            ).fetchall()
        items = [dict(r) for r in m_rows]
    if not items:
        raise HTTPException(status_code=400, detail="Generate or upload at least 1 Target Bank angle view first")

    media_id = db.new_id("cmed")
    dst_dir = _char_storage_dir(fd["series_name"], form_id) / "target"
    out_png = dst_dir / f"{media_id}_target_turnaround.png"
    await asyncio.to_thread(
        characters_service.assemble_sheet_collage,
        items,
        f"{fd['character_name']} — {fd['name']} (TARGET STYLE TURNAROUND)",
        out_png,
        subtitle=f"{len(items[:6])} cohesive views · local Videepo Character Sheet Studio",
    )
    vec = await asyncio.to_thread(embedder.compute_image_embedding, out_png)
    now = db.utc_now()
    with db.db_conn() as conn:
        if eff_style_id == default_style_id:
            conn.execute(
                "UPDATE character_media SET is_primary = 0 WHERE form_id = ? AND bank = 'target' AND (style_profile_id = ? OR style_profile_id IS NULL)",
                (form_id, eff_style_id),
            )
        else:
            conn.execute(
                "UPDATE character_media SET is_primary = 0 WHERE form_id = ? AND bank = 'target' AND style_profile_id = ?",
                (form_id, eff_style_id),
            )
        conn.execute(
            """
            INSERT INTO character_media (
                id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, embedding_json, style_profile_id, created_at
            ) VALUES (?, ?, 'target', 'turnaround_sheet', ?, 1, 1, 'studio_stitched', ?, ?, ?)
            """,
            (media_id, form_id, str(out_png), json.dumps(vec) if vec else None, eff_style_id, now),
        )
        created = dict(conn.execute("SELECT * FROM character_media WHERE id = ?", (media_id,)).fetchone())
        created["is_primary"] = bool(created["is_primary"])
        created["is_sheet"] = bool(created["is_sheet"])
        created.pop("embedding_json", None)
        return created


@router.get("/projects/{project_id}/character-forms/{form_id}/studio/preview-prompt")
async def studio_preview_prompt(project_id: str, form_id: str, style_profile_id: Optional[str] = None):
    """Return the exact auto-built Hero prompt, negative prompt, and active overarching mode directive for Sheet Studio."""
    with db.db_conn() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        frow = conn.execute(
            """
            SELECT cf.*, c.name AS character_name, c.series_name, c.entity_category
            FROM character_forms cf JOIN characters c ON c.id = cf.character_id
            WHERE cf.id = ?
            """,
            (form_id,),
        ).fetchone()
        if not frow:
            raise HTTPException(status_code=404, detail="Character form not found")
        fd = dict(frow)
        default_style_id = characters_service.ensure_default_style_profile(conn, fd["series_name"])
        eff_style_id = (style_profile_id or "").strip() or characters_service.ensure_default_style_profile(
            conn, fd["series_name"], project_id=project_id
        )
        sp_row = conn.execute("SELECT * FROM style_profiles WHERE id = ?", (eff_style_id,)).fetchone()
        sp_prefix = (sp_row["prompt_prefix"] if sp_row else "") or ""
        sp_neg = (sp_row["neg_prompt"] if sp_row else "") or ""
        sp_is_default = bool(sp_row and int(sp_row["is_default"] or 0))
        form_style_cfg = characters_service.get_form_style_settings(
            conn, fd, eff_style_id, default_style_id=default_style_id
        )

    base_bible = proj["default_style_prompt"] or config.DEFAULT_STYLE_PROMPT
    if sp_prefix.strip():
        style_bible = sp_prefix.strip() if not sp_is_default else f"{sp_prefix.strip()}. {base_bible}"
    else:
        style_bible = base_bible
    mode_bucket, overarching = workflows.get_overarching_studio_directive(
        fd["name"], fd["form_type"], fd.get("entity_category") or "character"
    )
    hero_prompt = workflows.build_studio_hero_prompt(
        character_name=fd["character_name"],
        form_name=fd["name"],
        form_type=fd["form_type"],
        target_description=form_style_cfg.get("target_description") or fd.get("source_description") or "",
        style_bible=style_bible,
        lora_trigger=form_style_cfg.get("lora_trigger") or "",
        entity_category=fd.get("entity_category") or "character",
        style_is_default=sp_is_default,
    )
    base_neg = sp_neg.strip() or proj["default_style_neg"] or config.DEFAULT_STYLE_NEG
    neg_prompt = (
        f"{base_neg}, {workflows.STUDIO_CLEAN_NEG_APPEND}, {workflows.STUDIO_CREATURE_NEG_APPEND}"
        if mode_bucket == "creature_look"
        else f"{base_neg}, {workflows.STUDIO_CLEAN_NEG_APPEND}"
    )
    return {
        "mode_bucket": mode_bucket,
        "overarching_directive": overarching,
        "hero_prompt": hero_prompt,
        "negative_prompt": neg_prompt,
    }


@router.post("/projects/{project_id}/character-forms/{form_id}/studio/generate-hero")
async def studio_generate_hero(project_id: str, form_id: str, body: StudioGenerateHeroRequest, request: Request):
    """Stage C Step 1: Enqueue 1-4 local ComfyUI FLUX.2/Qwen Hero Concept candidates from a Source Ref."""
    with db.db_conn() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        frow = conn.execute(
            """
            SELECT cf.*, c.name AS character_name, c.series_name, c.entity_category
            FROM character_forms cf JOIN characters c ON c.id = cf.character_id
            WHERE cf.id = ?
            """,
            (form_id,),
        ).fetchone()
        if not frow:
            raise HTTPException(status_code=404, detail="Character form not found")
        fd = dict(frow)

        src_path: Optional[str] = None
        if body.source_media_id:
            mrow = conn.execute("SELECT file_path FROM character_media WHERE id = ?", (body.source_media_id,)).fetchone()
            if mrow:
                src_path = mrow["file_path"]
        elif body.source_chunk_id:
            crow = conn.execute("SELECT source_keyframe_path FROM chunks WHERE id = ?", (body.source_chunk_id,)).fetchone()
            if crow:
                src_path = crow["source_keyframe_path"]
        else:
            mrow = conn.execute(
                "SELECT file_path FROM character_media WHERE form_id = ? AND bank = 'source' ORDER BY is_primary DESC, created_at DESC LIMIT 1",
                (form_id,),
            ).fetchone()
            if mrow:
                src_path = mrow["file_path"]

        style_ref_path: Optional[str] = None
        if body.style_ref_media_id:
            sr_row = conn.execute("SELECT file_path FROM character_media WHERE id = ?", (body.style_ref_media_id,)).fetchone()
            if sr_row and Path(sr_row["file_path"]).is_file():
                style_ref_path = sr_row["file_path"]

    if not src_path or not Path(src_path).is_file():
        raise HTTPException(
            status_code=400,
            detail="No Source Reference image selected. Upload or capture a source frame into the Source Bank first.",
        )

    with db.db_conn() as conn:
        default_style_id = characters_service.ensure_default_style_profile(conn, fd["series_name"])
        eff_style_id = (body.style_profile_id or "").strip() or characters_service.ensure_default_style_profile(
            conn, fd["series_name"], project_id=project_id
        )
        sp_row = conn.execute("SELECT * FROM style_profiles WHERE id = ?", (eff_style_id,)).fetchone()
        sp_prefix = (sp_row["prompt_prefix"] if sp_row else "") or ""
        sp_neg = (sp_row["neg_prompt"] if sp_row else "") or ""
        sp_is_default = bool(sp_row and int(sp_row["is_default"] or 0))
        form_style_cfg = characters_service.get_form_style_settings(
            conn, fd, eff_style_id, default_style_id=default_style_id
        )

    base_bible = proj["default_style_prompt"] or config.DEFAULT_STYLE_PROMPT
    if sp_prefix.strip():
        style_bible = sp_prefix.strip() if not sp_is_default else f"{sp_prefix.strip()}. {base_bible}"
    else:
        style_bible = base_bible
    angle_directive = workflows.VIEW_ANGLE_DIRECTIVES.get(body.view_angle, "")
    raw_hero_prompt = (body.prompt or "").strip() or workflows.build_studio_hero_prompt(
        character_name=fd["character_name"],
        form_name=fd["name"],
        form_type=fd["form_type"],
        target_description=form_style_cfg.get("target_description") or fd.get("source_description") or "",
        style_bible=style_bible,
        lora_trigger=form_style_cfg.get("lora_trigger") or "",
        entity_category=fd.get("entity_category") or "character",
        has_style_ref=bool(style_ref_path),
        style_is_default=sp_is_default,
    )
    prompt_text = f"{angle_directive} {raw_hero_prompt}".strip() if angle_directive else raw_hero_prompt
    mode_bucket, _ = workflows.get_overarching_studio_directive(
        fd["name"], fd["form_type"], fd.get("entity_category") or "character"
    )
    base_neg = (body.negative_prompt or "").strip() or sp_neg.strip() or proj["default_style_neg"] or config.DEFAULT_STYLE_NEG
    neg_text = (
        f"{base_neg}, {workflows.STUDIO_CLEAN_NEG_APPEND}, {workflows.STUDIO_CREATURE_NEG_APPEND}"
        if mode_bucket == "creature_look"
        else f"{base_neg}, {workflows.STUDIO_CLEAN_NEG_APPEND}"
    )

    jm = request.app.state.job_manager
    batch_id = db.new_id("batch")
    jobs = []
    for i in range(body.count):
        j = await jm.enqueue_job(
            project_id=project_id,
            batch_id=batch_id,
            job_type="sheet_studio",
            model_id=body.model_id,
            stage_label=f"Sheet Studio Hero {i + 1}/{body.count}: {fd['character_name']} ({fd['name']})",
            payload={
                "stage": "hero",
                "form_id": form_id,
                "style_profile_id": eff_style_id,
                "source_path": src_path,
                "extra_ref_path": style_ref_path,
                "view_angle": body.view_angle,
                "prompt": prompt_text,
                "negative_prompt": neg_text,
                "model_id": body.model_id,
                "seed": int(body.seed) + i * 101,
                "steps": int(body.steps),
                "guidance": float(body.guidance),
                "width": int(body.width),
                "height": int(body.height),
            },
        )
        jobs.append(j)
    return {"batch_id": batch_id, "queued_count": len(jobs), "jobs": jobs}



@router.post("/projects/{project_id}/character-forms/{form_id}/studio/generate-views")
async def studio_generate_views(project_id: str, form_id: str, body: StudioGenerateViewsRequest, request: Request):
    """Stage C Step 2: Enqueue cohesive multi-angle views anchored to the locked Hero Concept via ReferenceLatent."""
    with db.db_conn() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        frow = conn.execute(
            """
            SELECT cf.*, c.name AS character_name, c.series_name, c.entity_category
            FROM character_forms cf JOIN characters c ON c.id = cf.character_id
            WHERE cf.id = ?
            """,
            (form_id,),
        ).fetchone()
        if not frow:
            raise HTTPException(status_code=404, detail="Character form not found")
        fd = dict(frow)

        hero_row = conn.execute("SELECT file_path FROM character_media WHERE id = ?", (body.hero_media_id,)).fetchone()
        if not hero_row or not Path(hero_row["file_path"]).is_file():
            raise HTTPException(status_code=404, detail="Hero anchor media not found")
        hero_path = hero_row["file_path"]

        src_path: Optional[str] = None
        if body.source_media_id:
            srow = conn.execute("SELECT file_path FROM character_media WHERE id = ?", (body.source_media_id,)).fetchone()
            if srow and Path(srow["file_path"]).is_file():
                src_path = srow["file_path"]

    with db.db_conn() as conn:
        default_style_id = characters_service.ensure_default_style_profile(conn, fd["series_name"])
        eff_style_id = (body.style_profile_id or "").strip() or characters_service.ensure_default_style_profile(
            conn, fd["series_name"], project_id=project_id
        )
        sp_row = conn.execute("SELECT * FROM style_profiles WHERE id = ?", (eff_style_id,)).fetchone()
        sp_prefix = (sp_row["prompt_prefix"] if sp_row else "") or ""
        sp_neg = (sp_row["neg_prompt"] if sp_row else "") or ""
        sp_is_default = bool(sp_row and int(sp_row["is_default"] or 0))
        form_style_cfg = characters_service.get_form_style_settings(
            conn, fd, eff_style_id, default_style_id=default_style_id
        )

    base_bible = proj["default_style_prompt"] or config.DEFAULT_STYLE_PROMPT
    if sp_prefix.strip():
        style_bible = sp_prefix.strip() if not sp_is_default else f"{sp_prefix.strip()}. {base_bible}"
    else:
        style_bible = base_bible
    mode_bucket, _ = workflows.get_overarching_studio_directive(
        fd["name"], fd["form_type"], fd.get("entity_category") or "character"
    )
    base_neg = (body.negative_prompt or "").strip() or sp_neg.strip() or proj["default_style_neg"] or config.DEFAULT_STYLE_NEG
    neg_text = (
        f"{base_neg}, {workflows.STUDIO_CLEAN_NEG_APPEND}, {workflows.STUDIO_CREATURE_NEG_APPEND}"
        if mode_bucket == "creature_look"
        else f"{base_neg}, {workflows.STUDIO_CLEAN_NEG_APPEND}"
    )

    jm = request.app.state.job_manager
    batch_id = db.new_id("batch")
    jobs = []
    for idx, angle in enumerate(body.views):
        if body.prompt and body.prompt.strip():
            directive = workflows.VIEW_ANGLE_DIRECTIVES.get(angle, "")
            prompt_text = f"{directive} {body.prompt.strip()}"
        else:
            prompt_text = workflows.build_studio_view_prompt(
                character_name=fd["character_name"],
                form_name=fd["name"],
                form_type=fd["form_type"],
                view_angle=angle,
                target_description=form_style_cfg.get("target_description") or fd.get("source_description") or "",
                style_bible=style_bible,
                has_source_ref=bool(src_path),
                lora_trigger=form_style_cfg.get("lora_trigger") or "",
                entity_category=fd.get("entity_category") or "character",
            )
        w = int(body.width)
        h = int(body.height)
        if angle == "turnaround_sheet":
            w = max(w, 1344)
            h = min(h, 768)

        j = await jm.enqueue_job(
            project_id=project_id,
            batch_id=batch_id,
            job_type="sheet_studio",
            model_id=body.model_id,
            stage_label=f"Sheet Studio [{angle}]: {fd['character_name']} ({fd['name']})",
            payload={
                "stage": "view",
                "form_id": form_id,
                "style_profile_id": eff_style_id,
                "source_path": hero_path,
                "extra_ref_path": src_path,
                "view_angle": angle,
                "is_sheet": angle == "turnaround_sheet",
                "prompt": prompt_text,
                "negative_prompt": neg_text,
                "model_id": body.model_id,
                "seed": int(body.seed) + idx * 73,
                "steps": int(body.steps),
                "guidance": float(body.guidance),
                "width": w,
                "height": h,
            },
        )
        jobs.append(j)
    return {"batch_id": batch_id, "queued_count": len(jobs), "jobs": jobs}


@router.post("/projects/{project_id}/character-forms/{form_id}/studio/fuse-region")
async def studio_fuse_region(project_id: str, form_id: str, body: StudioFuseRegionRequest, request: Request):
    """
    Non-destructive Target Gallery Region Fuse (Kitbash):
    Keeps `base_media_id` (image 1) body/aesthetic/lighting intact and grafts ONLY the cropped liked segment
    from `donor_media_id` (`donor_bbox`, image 2) onto it using local FLUX.2/Qwen or Frontier Nano Banana,
    with optional soft-feathered pixel lock outside `base_bbox`.
    """
    clean_donor_box = vision.sanitize_bbox_2d(body.donor_bbox)
    if not clean_donor_box:
        raise HTTPException(status_code=400, detail="Invalid donor_bbox (expected [x1, y1, x2, y2] in 0..1000)")
    clean_base_box = vision.sanitize_bbox_2d(body.base_bbox) if body.base_bbox else None

    with db.db_conn() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        frow = conn.execute(
            """
            SELECT cf.*, c.name AS character_name, c.series_name, c.entity_category
            FROM character_forms cf JOIN characters c ON c.id = cf.character_id
            WHERE cf.id = ?
            """,
            (form_id,),
        ).fetchone()
        if not frow:
            raise HTTPException(status_code=404, detail="Character form not found")
        fd = dict(frow)

        base_row = conn.execute("SELECT * FROM character_media WHERE id = ?", (body.base_media_id,)).fetchone()
        if not base_row or not Path(base_row["file_path"]).is_file():
            raise HTTPException(status_code=404, detail="Base target image not found")
        donor_row = conn.execute("SELECT * FROM character_media WHERE id = ?", (body.donor_media_id,)).fetchone()
        if not donor_row or not Path(donor_row["file_path"]).is_file():
            raise HTTPException(status_code=404, detail="Donor image not found")

        eff_style_id = (body.style_profile_id or "").strip() or characters_service.ensure_default_style_profile(
            conn, fd["series_name"], project_id=project_id
        )
        sp_row = conn.execute("SELECT * FROM style_profiles WHERE id = ?", (eff_style_id,)).fetchone()
        sp_neg = (sp_row["neg_prompt"] if sp_row else "") or ""

    tmp_dir = config.DATA_ROOT / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    donor_crop_path = tmp_dir / f"fuse_donor_{db.new_id('crop')}.png"
    cropped = await asyncio.to_thread(
        vision.crop_sighting_bbox,
        Path(donor_row["file_path"]),
        clean_donor_box,
        donor_crop_path,
        0.04,
    )
    if not cropped or not donor_crop_path.is_file():
        raise HTTPException(status_code=400, detail="Failed to crop donor region")

    region_txt = body.region_label.strip() or "selected region"
    view_angle = str(base_row["view_angle"] or "three_quarter")
    donor_angle = str(donor_row["view_angle"] or "")
    is_cross_angle = bool(donor_angle and donor_angle != view_angle)
    angle_label = view_angle.replace("_", " ")
    orient_clause = (
        " This is a strict rear back view seen from directly behind (facing away from the camera, showing only the rear armor/helmet)."
        if view_angle == "back"
        else f" Preserve image 1's exact {angle_label} camera angle and body orientation."
    )
    if is_cross_angle:
        base_fuse_prompt = (
            f"Edit image 1 strictly by re-rendering ONLY the {region_txt} of the subject in image 1 so its "
            f"exact sculptural design, panel seams, materials, eyes/optics, and colors match image 2, "
            f"accurately rotated and projected into image 1's exact {angle_label} camera angle and perspective "
            f"(never pasting image 2 flatly at the wrong angle).{orient_clause} "
            f"Keep the rest of image 1 — body, torso, arms, legs, posture, proportions, colors, weathered materials, "
            f"camera angle, and neutral dark-grey studio cyclorama lighting — strictly unchanged. "
            f"Blend the weathered material finish, color tone, and lighting seamlessly across the seam so it looks like "
            f"one unified live-action cinematic VFX studio render. Sharp focus, clean single subject."
        )
    else:
        base_fuse_prompt = (
            f"Edit image 1 strictly by replacing ONLY the {region_txt} of the subject in image 1 "
            f"with the exact sculpt, geometry, silhouette, and fine mechanical details shown in image 2.{orient_clause} "
            f"Keep the rest of image 1 — body, torso, arms, legs, posture, proportions, colors, weathered materials, "
            f"camera angle, and neutral dark-grey studio cyclorama lighting — strictly unchanged. "
            f"Blend the weathered material finish, color tone, and lighting seamlessly across the seam so it looks like "
            f"one unified live-action cinematic VFX studio render. Sharp focus, clean single subject."
        )
    note_txt = (body.custom_prompt or "").strip()
    prompt_text = f"{base_fuse_prompt} Director edit note: {note_txt}" if note_txt else base_fuse_prompt
    base_neg = sp_neg.strip() or proj["default_style_neg"] or config.DEFAULT_STYLE_NEG
    neg_text = f"{base_neg}, {workflows.STUDIO_CLEAN_NEG_APPEND}"

    jm = request.app.state.job_manager
    batch_id = db.new_id("batch")
    job = await jm.enqueue_job(
        project_id=project_id,
        batch_id=batch_id,
        job_type="sheet_studio",
        model_id=body.model_id,
        stage_label=f"Sheet Studio Fuse [{region_txt}]: {fd['character_name']} ({fd['name']})",
        payload={
            "stage": "fuse",
            "form_id": form_id,
            "style_profile_id": eff_style_id,
            "source_path": base_row["file_path"],
            "extra_ref_path": str(donor_crop_path),
            "cleanup_extra_ref": True,
            "base_bbox": clean_base_box,
            "lock_outside_base_bbox": bool(body.lock_outside_base_bbox and clean_base_box),
            "view_angle": view_angle,
            "is_sheet": False,
            "prompt": prompt_text,
            "negative_prompt": neg_text,
            "model_id": body.model_id,
            "seed": int(body.seed),
            "steps": int(body.steps),
            "guidance": float(body.guidance),
            "width": int(body.width),
            "height": int(body.height),
        },
    )
    return {"batch_id": batch_id, "job": job}


# ---------------------------------------------------------------------------
# Stage D: One-Click Captioned LoRA Dataset Export (ZIP)
# ---------------------------------------------------------------------------


@router.get("/character-forms/{form_id}/lora-dataset/export")
async def export_form_lora_dataset(form_id: str):
    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT cf.name AS form_name, c.name AS character_name, c.series_name
            FROM character_forms cf JOIN characters c ON c.id = cf.character_id
            WHERE cf.id = ?
            """,
            (form_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Character form not found")
        slug = "".join(
            ch if ch.isalnum() else "_" for ch in f"{row['character_name']}_{row['form_name']}".lower()
        ).strip("_")
        out_dir = _char_storage_dir(row["series_name"], form_id) / "lora_datasets"
        out_zip = out_dir / f"{slug}_lora_dataset.zip"
        try:
            zip_path, count = characters_service.export_lora_dataset_zip(conn, form_id, out_zip)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    return FileResponse(
        path=str(zip_path),
        media_type="application/zip",
        filename=f"{slug}_lora_dataset_{count}imgs.zip",
    )


@router.post("/character-forms/{form_id}/train-lora")
async def queue_form_lora_training(
    form_id: str,
    body: TrainLoraRequest,
    request: Request,
    project_id: Optional[str] = None,
):
    """Queue a Stage D local Character LoRA training job (ai-toolkit / musubi-tuner) inside JobManager."""
    from .. import lora_trainer

    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT cf.*, c.name AS character_name, c.series_name
            FROM character_forms cf
            JOIN characters c ON c.id = cf.character_id
            WHERE cf.id = ?
            """,
            (form_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Character form not found")
        tgt_cnt = conn.execute(
            "SELECT COUNT(*) AS n FROM character_media WHERE form_id = ? AND bank = 'target'",
            (form_id,),
        ).fetchone()
        if not tgt_cnt or int(tgt_cnt["n"]) == 0:
            raise HTTPException(status_code=400, detail="Add at least 1 Target Style Bank image before training a LoRA")

        pid = project_id
        if not pid:
            p_row = conn.execute(
                "SELECT id FROM projects WHERE series_name = ? ORDER BY updated_at DESC LIMIT 1",
                (row["series_name"],),
            ).fetchone() or conn.execute("SELECT id FROM projects ORDER BY updated_at DESC LIMIT 1").fetchone()
            if not p_row:
                raise HTTPException(status_code=400, detail="No project available to attach training job")
            pid = p_row["id"]

    tstatus = lora_trainer.get_trainer_status()
    is_img = body.target_model in lora_trainer.IMAGE_LORA_MODELS
    trainer_key = "ai_toolkit" if is_img else "musubi_tuner"
    if not tstatus[trainer_key]["installed"]:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{trainer_key} is not installed at {tstatus[trainer_key]['dir']}. "
                f"Run scripts\\setup-lora-trainers.ps1 first."
            ),
        )

    job_manager = request.app.state.job_manager
    job = await job_manager.enqueue_job(
        project_id=pid,
        job_type="train_lora",
        model_id=body.target_model,
        stage_label=f"Queued {body.target_model} LoRA: {row['character_name']} ({row['name']})",
        payload={
            "form_id": form_id,
            "target_model": body.target_model,
            "steps": int(body.steps),
            "rank": int(body.rank),
            "learning_rate": float(body.learning_rate),
            "resolution": int(body.resolution),
            "trigger_word": body.trigger_word,
            "auto_bind": bool(body.auto_bind),
        },
    )
    return {"job": job, "trainer": trainer_key}


@router.post("/projects/{project_id}/characters/reindex-embeddings")
async def reindex_character_embeddings(project_id: str, force: bool = False):
    """Upgrade/recompute DINOv2 ONNX visual embeddings for the series vault & unreviewed sightings."""
    def _run():
        with db.db_conn() as conn:
            exists = conn.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone()
            if not exists:
                raise HTTPException(status_code=404, detail="Project not found")
            return characters_service.reindex_project_embeddings(conn, project_id, force=force)

    return await asyncio.to_thread(_run)


@router.post("/projects/{project_id}/characters/scout-shots")
async def queue_scout_source_shots(project_id: str, body: ScoutSourceShotsRequest, request: Request):
    """
    Milestone 2 Auto-Scout: Scan episode chunks locally with sharpness/blackout filtering +
    local Vision (qwen3-vl-32b-nvfp4) to auto-fill high-confidence (>=0.85) missing Source Bank
    angle slots and route uncertain/unknown shots straight to Triage Inbox.
    """
    with db.db_conn() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        c_cnt = conn.execute("SELECT COUNT(*) AS n FROM chunks WHERE project_id = ?", (project_id,)).fetchone()
        if not c_cnt or int(c_cnt["n"]) == 0:
            raise HTTPException(status_code=400, detail="Project has no split chunks to scout yet")

    jm = request.app.state.job_manager
    scope_lbl = f"{len(body.form_ids)} selected look(s)" if body.form_ids else "all active cast"
    job = await jm.enqueue_job(
        project_id=project_id,
        job_type="scout_shots",
        model_id=proj["vision_model"] or config.DEFAULT_VISION_MODEL,
        stage_label=f"Queued Auto-Scout Source Shots ({scope_lbl})",
        payload={
            "form_ids": list(body.form_ids or []),
            "chunk_ids": list(body.chunk_ids or []),
            "frames_per_chunk": int(body.frames_per_chunk),
            "auto_fill_threshold": float(body.auto_fill_threshold),
            "triage_min_threshold": float(body.triage_min_threshold),
            "max_chunks": int(body.max_chunks),
            "auto_stitch_source_sheets": bool(body.auto_stitch_source_sheets),
        },
    )
    return {"job": job}
