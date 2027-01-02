"""
Declarative Profiles, Named Export Presets (with 3-tier override precedence),
and Local Watch-Folder Ingestion API Routes (Phase 1).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import dataset_curator, db, profile_engine, transform_pipeline
from ..watch_folder import watch_service

router = APIRouter(prefix="/api/v1", tags=["profiles"])


class ExportPresetCreate(BaseModel):
    name: str
    scope_type: str = "base"  # 'base' | 'episode' | 'character'
    scope_id: str = ""
    parent_preset_id: Optional[str] = None
    resolution: Optional[str] = None
    codec: Optional[str] = None
    crf: Optional[int] = None
    fps_mode: Optional[str] = None
    audio_codec: Optional[str] = None
    destination_dir: Optional[str] = None
    verify_checksum: bool = True
    is_default: bool = False


class TransformProfileCreate(BaseModel):
    name: str
    character_form_id: Optional[str] = None
    character_slug: str = ""
    direction: str = "alternate_to_primary"
    version: int = 1
    anchors: Dict[str, Any] = {}
    loras: Dict[str, Any] = {}
    beats: Dict[str, Any] = {}
    validation: Dict[str, Any] = {}
    export: Dict[str, Any] = {}
    is_default: bool = False


class WatchToggleRequest(BaseModel):
    enabled: bool


@router.get("/export-presets")
def get_export_presets(scope_type: Optional[str] = None) -> Dict[str, Any]:
    with db.db_conn() as conn:
        presets = profile_engine.list_export_presets(conn, scope_type=scope_type)
    return {"count": len(presets), "presets": presets}


@router.post("/export-presets")
def create_export_preset(body: ExportPresetCreate) -> Dict[str, Any]:
    if body.scope_type not in ("base", "episode", "character"):
        raise HTTPException(status_code=400, detail="scope_type must be 'base', 'episode', or 'character'")
    pid = f"exp_{db.new_id()[:12]}"
    now = db.utc_now()
    with db.db_conn() as conn:
        if body.is_default and body.scope_type == "base":
            conn.execute("UPDATE export_presets SET is_default = 0 WHERE scope_type = 'base'")
        conn.execute(
            """
            INSERT INTO export_presets (
                id, name, scope_type, scope_id, parent_preset_id,
                resolution, codec, crf, fps_mode, audio_codec, destination_dir,
                verify_checksum, is_default, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid,
                body.name,
                body.scope_type,
                body.scope_id,
                body.parent_preset_id,
                body.resolution,
                body.codec,
                body.crf,
                body.fps_mode,
                body.audio_codec,
                body.destination_dir,
                1 if body.verify_checksum else 0,
                1 if body.is_default else 0,
                now,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM export_presets WHERE id = ?", (pid,)).fetchone()
    return dict(row)


@router.delete("/export-presets/{preset_id}")
def delete_export_preset(preset_id: str) -> Dict[str, Any]:
    with db.db_conn() as conn:
        cur = conn.execute("DELETE FROM export_presets WHERE id = ?", (preset_id,))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Export preset not found")
    return {"deleted": True, "id": preset_id}


@router.get("/export-presets/resolve")
def resolve_export_preset_endpoint(
    base_preset: Optional[str] = None,
    project_id: Optional[str] = None,
    character_form_id: Optional[str] = None,
) -> Dict[str, Any]:
    with db.db_conn() as conn:
        return profile_engine.resolve_export_preset(
            conn,
            base_preset_id=base_preset,
            project_id=project_id,
            character_form_id=character_form_id,
        )


@router.get("/transform-profiles")
def get_transform_profiles() -> Dict[str, Any]:
    with db.db_conn() as conn:
        profiles = profile_engine.list_transform_profiles(conn)
    return {"count": len(profiles), "profiles": profiles}


@router.post("/transform-profiles")
def create_transform_profile(body: TransformProfileCreate) -> Dict[str, Any]:
    pid = f"tpf_{db.new_id()[:12]}"
    now = db.utc_now()
    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO transform_profiles (
                id, name, character_form_id, character_slug, direction, version,
                anchors_json, loras_json, beats_json, validation_json, export_json,
                yaml_path, is_default, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?)
            """,
            (
                pid,
                body.name,
                body.character_form_id,
                body.character_slug,
                body.direction,
                body.version,
                json.dumps(body.anchors),
                json.dumps(body.loras),
                json.dumps(body.beats),
                json.dumps(body.validation),
                json.dumps(body.export),
                1 if body.is_default else 0,
                now,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM transform_profiles WHERE id = ?", (pid,)).fetchone()
        prof = profile_engine._format_transform_profile(dict(row))
        yp = profile_engine.export_profile_to_yaml(prof)
        conn.execute("UPDATE transform_profiles SET yaml_path = ? WHERE id = ?", (str(yp), pid))
        prof["yaml_path"] = str(yp)
    return prof


@router.post("/transform-profiles/sync-yaml")
def sync_transform_profiles_yaml() -> Dict[str, Any]:
    with db.db_conn() as conn:
        return profile_engine.sync_yaml_profiles_dir(conn)


@router.get("/watch-folder/status")
def get_watch_folder_status() -> Dict[str, Any]:
    return watch_service.status()


@router.post("/watch-folder/toggle")
def toggle_watch_folder(body: WatchToggleRequest) -> Dict[str, Any]:
    if body.enabled:
        watch_service.start()
    else:
        watch_service.stop()
    return watch_service.status()


@router.post("/watch-folder/scan-now")
async def scan_watch_folder_now() -> Dict[str, Any]:
    return await asyncio.to_thread(watch_service.scan_once, True)


# Phase 3: Transformation Beat Plan & Automated LoRA Dataset Curation
class BeatPlanRequest(BaseModel):
    frame_count: int = 65


class CurateCharLoraRequest(BaseModel):
    trigger_word: str = ""
    min_sharpness: float = 45.0


class CurateTransformLoraRequest(BaseModel):
    character_slug: str
    direction: str = "alternate_to_primary"
    clip_paths: List[str]
    trigger_word: str = ""
    frames_per_clip: int = 7
    min_sharpness: float = 45.0


@router.post("/transform-profiles/{profile_id}/plan")
def build_transform_profile_plan(profile_id: str, body: BeatPlanRequest) -> Dict[str, Any]:
    with db.db_conn() as conn:
        row = conn.execute("SELECT * FROM transform_profiles WHERE id = ?", (profile_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Transform profile not found")
        prof = profile_engine._format_transform_profile(dict(row))
    return transform_pipeline.build_transform_beat_plan(prof, frame_count=max(9, int(body.frame_count)))


@router.post("/lora-curation/character/{form_id}")
async def curate_character_lora_endpoint(form_id: str, body: CurateCharLoraRequest) -> Dict[str, Any]:
    def _run():
        with db.db_conn() as conn:
            return dataset_curator.curate_character_lora_dataset(
                conn,
                form_id=form_id,
                trigger_word=body.trigger_word,
                min_sharpness=body.min_sharpness,
            )

    try:
        return await asyncio.to_thread(_run)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/lora-curation/transformation")
async def curate_transformation_lora_endpoint(body: CurateTransformLoraRequest) -> Dict[str, Any]:
    from pathlib import Path

    paths = [Path(p) for p in body.clip_paths]
    return await asyncio.to_thread(
        dataset_curator.curate_transformation_lora_dataset,
        character_slug=body.character_slug,
        direction=body.direction,
        clip_paths=paths,
        trigger_word=body.trigger_word,
        frames_per_clip=body.frames_per_clip,
        min_sharpness=body.min_sharpness,
    )
