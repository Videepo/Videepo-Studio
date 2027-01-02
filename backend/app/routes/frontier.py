from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from .. import auth, characters_service, config, db, frontier, hardware_scheduler, lora_registry
from ..models import (
    FrontierDistillStyleRequest,
    FrontierSettingsPatchRequest,
    FrontierTestConnectionRequest,
)

router = APIRouter(prefix="/api/v1", tags=["frontier"])

SCHEMA_STYLE_DISTILL: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "style_summary": {"type": "string"},
        "positive_prompt_prefix": {"type": "string"},
        "negative_prompt": {"type": "string"},
    },
    "required": ["style_summary", "positive_prompt_prefix", "negative_prompt"],
}


def _local_engine_info() -> Dict[str, Any]:
    return {
        "comfy_url": config.DEFAULT_COMFY_URL,
        "comfy_input_dir": str(config.DEFAULT_COMFY_INPUT_DIR),
        "comfy_output_dir": str(config.DEFAULT_COMFY_OUTPUT_DIR),
        "comfy_loras_dir": str(config.DEFAULT_COMFY_LORAS_DIR),
        "vision_url": config.DEFAULT_VISION_URL,
        "vision_model": config.DEFAULT_VISION_MODEL,
        "vllm_container": config.VLLM_VISION_CONTAINER,
        "ai_toolkit_dir": str(config.AI_TOOLKIT_DIR),
        "musubi_tuner_dir": str(config.MUSUBI_TUNER_DIR),
        "env_offline_locked": bool(config.VIDEEPO_OFFLINE),
    }


@router.get("/system/settings")
async def get_studio_settings(request: Request, user: Dict[str, Any] = Depends(auth.get_current_user)):
    cfg = frontier.get_frontier_settings()
    f_health = await frontier.check_frontier_health(force_codex=False)
    jm = getattr(request.app.state, "job_manager", None)
    vram_gb = float((jm.get_vram_status().get("gpu_vram_total_gb") if jm else None) or 0.0)
    gpu_name = None
    if vram_gb <= 0.0:
        gpu_name, vram_gb = hardware_scheduler.probe_local_nvidia_gpu_sync()
    hw_cfg = cfg.get("hardware") or {}
    hw_tier = hardware_scheduler.classify_hardware_tier(
        vram_gb,
        gpu_name=gpu_name,
        tier_override=str(hw_cfg.get("tier_override") or "auto"),
        wave_batching_pref=str(hw_cfg.get("wave_batching") or "auto"),
    )
    is_adm = user.get("role") == "admin"
    return {
        "frontier": cfg if is_adm else {"enabled": cfg.get("enabled", False)},
        "frontier_health": f_health,
        "local_engines": _local_engine_info() if is_adm else {"env_offline_locked": bool(config.VIDEEPO_OFFLINE)},
        "hardware_tier": hw_tier,
    }


@router.patch("/system/settings")
async def patch_studio_settings(
    body: FrontierSettingsPatchRequest,
    request: Request,
    admin: Dict[str, Any] = Depends(auth.require_admin),
):
    patch_dict = body.model_dump(exclude_none=True)
    updated = frontier.update_frontier_settings(patch_dict)
    f_health = await frontier.check_frontier_health(force_codex=False)
    jm = getattr(request.app.state, "job_manager", None)
    vram_gb = float((jm.get_vram_status().get("gpu_vram_total_gb") if jm else None) or 0.0)
    gpu_name = None
    if vram_gb <= 0.0:
        gpu_name, vram_gb = hardware_scheduler.probe_local_nvidia_gpu_sync()
    hw_cfg = updated.get("hardware") or {}
    hw_tier = hardware_scheduler.classify_hardware_tier(
        vram_gb,
        gpu_name=gpu_name,
        tier_override=str(hw_cfg.get("tier_override") or "auto"),
        wave_batching_pref=str(hw_cfg.get("wave_batching") or "auto"),
    )
    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub:
        await ws_hub.broadcast("settings_updated", {"frontier": f_health, "hardware_tier": hw_tier})
    return {
        "frontier": updated,
        "frontier_health": f_health,
        "local_engines": _local_engine_info(),
        "hardware_tier": hw_tier,
    }


@router.post("/system/frontier/test")
async def test_frontier_connection(
    body: FrontierTestConnectionRequest,
    admin: Dict[str, Any] = Depends(auth.require_admin),
):
    try:
        return await frontier.test_frontier_provider(body.provider, temp_api_key=body.temp_api_key)
    except frontier.FrontierNotConfiguredError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/system/frontier/usage")
async def get_frontier_usage(limit: int = 25):
    return frontier.get_frontier_usage_summary(limit_recent=limit)


class LocalLoraPatchRequest(BaseModel):
    filename: str
    role: str = "quality"
    enabled: bool = True
    label: Optional[str] = None
    is_default_turbo: Optional[bool] = None
    default_sampler: Optional[str] = None
    default_scheduler: Optional[str] = None
    default_steps: Optional[int] = None
    default_shift_video: Optional[float] = None
    default_strength: Optional[float] = None
    notes: Optional[str] = None


@router.get("/system/loras")
async def get_local_loras(comfy_url: Optional[str] = None):
    """Discover installed local ComfyUI LoRAs and reconcile with the operator allowlist registry."""
    return await lora_registry.discover_comfy_loras(comfy_url=comfy_url)


@router.patch("/system/loras")
async def patch_local_lora(
    body: LocalLoraPatchRequest,
    admin: Dict[str, Any] = Depends(auth.require_admin),
):
    """Tag role, quality-first defaults, or enable/disable an installed local ComfyUI LoRA."""
    try:
        updated = lora_registry.upsert_lora_entry(
            filename=body.filename,
            role=body.role,
            enabled=body.enabled,
            label=body.label,
            is_default_turbo=body.is_default_turbo,
            default_sampler=body.default_sampler,
            default_scheduler=body.default_scheduler,
            default_steps=body.default_steps,
            default_shift_video=body.default_shift_video,
            default_strength=body.default_strength,
            notes=body.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"lora": updated, "registry": await lora_registry.discover_comfy_loras()}


@router.post("/projects/{project_id}/frontier/distill-style")
async def distill_frontier_style_dna(project_id: str, body: FrontierDistillStyleRequest, request: Request):
    """
    Inspect approved Target Style Bank Heroes/Sheets (e.g. from Nano Banana or locked FLUX.2 Heroes)
    via the active Frontier `vision_director` and distill a crisp, positive-only Target Style Profile
    so local FLUX.2 / Qwen-Edit / LTX-2.3 / Wan 2.2 reproduce the same production aesthetic.
    """
    with db.db_conn() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        series_name = characters_service.get_project_series_name(conn, project_id)

        sql = """
            SELECT cm.file_path, cf.name AS form_name, c.name AS char_name
            FROM character_media cm
            JOIN character_forms cf ON cf.id = cm.form_id
            JOIN characters c ON c.id = cf.character_id
            WHERE c.series_name = ? AND cm.bank = 'target'
        """
        params: List[Any] = [series_name]
        if body.form_ids:
            ph = ",".join("?" for _ in body.form_ids)
            sql += f" AND cf.id IN ({ph})"
            params.extend(body.form_ids)
        sql += " ORDER BY cm.is_primary DESC, cm.is_sheet DESC, cm.created_at DESC LIMIT 6"
        rows = conn.execute(sql, params).fetchall()

    sample_paths: List[Path] = []
    labels: List[str] = []
    for r in rows:
        fp = Path(r["file_path"])
        if fp.is_file():
            sample_paths.append(fp)
            labels.append(f"{r['char_name']} ({r['form_name']})")
        if len(sample_paths) >= 4:
            break

    if not sample_paths:
        raise HTTPException(
            status_code=400,
            detail="No Target Style images found yet. Generate or upload at least 1 Target Hero/Sheet first.",
        )

    prompt = (
        "You are a Lead VFX Art Director distilling a unified Visual Style DNA spec for local FLUX.2 [dev], "
        "Qwen-Image-Edit, LTX-2.3, and Wan 2.2 models from these approved target character renders "
        f"({', '.join(labels)}).\n"
        "RULES:\n"
        "1. `positive_prompt_prefix` MUST be 45-75 words, 100% POSITIVE-ONLY (STRICTLY ZERO negative words like "
        "'NO', 'NEVER', 'without', 'not', 'superhero', 'cartoon', or 'armor' unless describing the actual visible finish). "
        "Describe only the shared surface craftsmanship, micro-texture roughness, seam density, joint recession, "
        "cinematography lens, and studio/film lighting aesthetic.\n"
        "2. `negative_prompt` should list concise comma-separated defect/anti-style tokens (30-50 words) for models that use CFG negative prompts.\n"
        "3. `style_summary` is a 1-2 sentence human-readable description of the distilled look."
    )

    try:
        res = await frontier.run_frontier_vision_director(
            prompt=prompt,
            schema=SCHEMA_STYLE_DISTILL,
            image_paths=sample_paths,
            project_id=project_id,
            is_automation=False,
        )
    except (frontier.FrontierNotConfiguredError, frontier.FrontierBudgetExceededError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    sp_id = db.new_id("sty")
    now = db.utc_now()
    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO style_profiles (
                id, series_name, name, description, prompt_prefix, neg_prompt, is_default, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
            """,
            (
                sp_id,
                series_name,
                body.profile_name.strip(),
                res["style_summary"].strip(),
                res["positive_prompt_prefix"].strip(),
                res["negative_prompt"].strip(),
                now,
                now,
            ),
        )
        if body.activate:
            conn.execute("UPDATE projects SET active_style_profile_id = ?, updated_at = ? WHERE id = ?", (sp_id, now, project_id))
        created = dict(conn.execute("SELECT * FROM style_profiles WHERE id = ?", (sp_id,)).fetchone())

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub:
        await ws_hub.broadcast("characters_updated", {"project_id": project_id, "style_profile_id": sp_id})

    return {"style_profile": created, "sampled_subjects": labels}
