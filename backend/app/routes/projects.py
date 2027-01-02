from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import aiofiles
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from .. import astra_client, auth, blender_blocking, config, db, episode_audit, episode_intake, frontier, gpu_agent_client, gpu_bootstrap, hardware_scheduler, importer, media, model_cache, pose_router, transcriber, workflows
from . import media_stream
from ..comfy_client import ComfyClient
from ..vision import VisionClient
from ..models import (
    AttachSourceRequest,
    ProcessSourceRequest,
    ProjectCreate,
    ProjectImportRequest,
    ProjectUpdate,
    TranscribeProjectRequest,
)

router = APIRouter(prefix="/api/v1", tags=["projects"])


def _hydrate_project(row: Dict[str, Any], conn) -> Dict[str, Any]:
    pid = row["id"]
    counts = conn.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM chunks WHERE project_id = ?) AS chunk_count,
            (SELECT COUNT(*) FROM chunk_analyses WHERE project_id = ? AND status = 'completed') AS analyzed_count,
            (SELECT COUNT(DISTINCT c.id) FROM chunks c JOIN keyframe_takes kt ON kt.chunk_id = c.id AND kt.is_active = 1 WHERE c.project_id = ?) AS keyframes_done,
            (SELECT COUNT(DISTINCT c.id) FROM chunks c JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1 WHERE c.project_id = ?) AS videos_done,
            (SELECT COUNT(*) FROM assets WHERE project_id = ? AND kind = 'character_sheet') AS sheet_count,
            (SELECT COUNT(*) FROM merges WHERE project_id = ?) AS merge_count,
            (SELECT COUNT(*) FROM chunks WHERE project_id = ? AND processing_policy = 'passthrough_credits') AS credits_chunks,
            (SELECT COUNT(*) FROM chunks WHERE project_id = ? AND processing_policy = 'reuse_master_intro') AS reused_intro_chunks,
            (SELECT COUNT(*) FROM director_inbox WHERE project_id = ? AND status = 'open') AS inbox_open_count
        """,
        (pid, pid, pid, pid, pid, pid, pid, pid, pid),
    ).fetchone()
    out = dict(row)
    out["vision_auto_analyze"] = bool(out.get("vision_auto_analyze", 1))
    out["auto_transcribe"] = bool(out.get("auto_transcribe", 0))
    out["color_match_method"] = out.get("color_match_method") or config.DEFAULT_COLOR_MATCH_METHOD
    out["control_mode"] = out.get("control_mode") or config.DEFAULT_CONTROL_MODE
    out["whisper_model"] = out.get("whisper_model") or config.DEFAULT_WHISPER_MODEL
    out["source_meta"] = db.parse_json_col(out.pop("source_meta_json", "{}"), {})
    out["pipeline_config"] = db.parse_json_col(out.pop("pipeline_config_json", "{}"), {})
    out["intake_summary"] = db.parse_json_col(out.pop("intake_summary_json", "{}"), {})
    tr_row = conn.execute(
        "SELECT status, model_used, language, duration_sec, srt_path, updated_at FROM project_transcripts WHERE project_id = ?",
        (pid,),
    ).fetchone()
    out["transcript_status"] = dict(tr_row) if tr_row else None
    out["stats"] = dict(counts) if counts else {}
    return out


@router.get("/system/live")
async def get_system_live():
    """Lightweight Kubernetes livenessProbe endpoint (zero external GPU/DB/NFS blocking calls)."""
    return {"status": "alive", "utc": db.utc_now()}


@router.get("/system/ready")
async def get_system_ready(request: Request):
    """
    Kubernetes readinessProbe endpoint:
      - Immediately returns 503 once SIGTERM rollout draining begins so K3s shifts traffic in 0ms.
      - Verifies DB pool connectivity (`SELECT 1`) and `DATA_ROOT` mount presence.
      - Never blocks on ComfyUI/vLLM GPU availability so rebooting the Windows GPU host never takes down the UI.
    """
    jm = getattr(request.app.state, "job_manager", None)
    if jm is not None and jm.is_draining:
        raise HTTPException(status_code=503, detail="Pod draining for rolling update")
    try:
        with db.db_conn() as conn:
            conn.execute("SELECT 1").fetchone()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database not ready: {exc}")
    if not config.DATA_ROOT.exists():
        raise HTTPException(status_code=503, detail="Data volume missing")
    return {
        "status": "ready",
        "db_engine": "postgres" if db.is_postgres() else "sqlite",
        "worker_enabled": bool(config.ENABLE_GPU_WORKER),
        "gpu_leader": bool(jm and jm.is_gpu_leader),
        "draining": False,
    }


_HEALTH_CACHE: Dict[str, Any] = {"ts": 0.0, "payload": None}
_HEALTH_CACHE_TTL_SEC = 15.0


@router.get("/system/health")
async def get_system_health(
    request: Request,
    force: bool = False,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    now_mono = time.monotonic()
    if not force and _HEALTH_CACHE["payload"] is not None and (now_mono - _HEALTH_CACHE["ts"]) < _HEALTH_CACHE_TTL_SEC:
        return _HEALTH_CACHE["payload"]
    client = ComfyClient(config.DEFAULT_COMFY_URL)
    comfy_info: Dict[str, Any] = {"online": False, "url": config.DEFAULT_COMFY_URL}
    comfy_nodes: set[str] = set()
    avail_models: Dict[str, List[str]] = {}
    sys_info: Dict[str, Any] = {}
    try:
        stats = await client.check_health()
        sys_info = stats.get("system") or {}
        devs = stats.get("devices") or []
        gpu = devs[0] if devs else {}
        comfy_nodes = await client.get_available_nodes()
        avail_models = await client.get_available_models()
        comfy_info = {
            "online": True,
            "url": config.DEFAULT_COMFY_URL,
            "comfyui_version": sys_info.get("comfyui_version"),
            "pytorch_version": sys_info.get("pytorch_version"),
            "gpu_name": gpu.get("name"),
            "vram_total_gb": round(float(gpu.get("vram_total", 0)) / (1024**3), 1) if gpu else 0.0,
            "vram_free_gb": round(float(gpu.get("vram_free", 0)) / (1024**3), 1) if gpu else 0.0,
            "gguf_available": ("UnetLoaderGGUF" in comfy_nodes),
        }
    except Exception as exc:
        comfy_info["error"] = str(exc)

    legacy_dir = Path(config.DEFAULT_LEGACY_IMPORT_WORKDIR) if config.DEFAULT_LEGACY_IMPORT_WORKDIR else None
    vision_info = await VisionClient(config.DEFAULT_VISION_URL, config.DEFAULT_VISION_MODEL).check_health()
    astra_info = await astra_client.check_astra_health()
    frontier_info = await frontier.check_frontier_health()
    jm = getattr(request.app.state, "job_manager", None)
    vram_residency = jm.get_vram_status() if jm else None
    f_cfg = frontier.get_frontier_settings()
    hw_cfg = f_cfg.get("hardware") or {}
    det_vram = float(comfy_info.get("vram_total_gb") or 0.0)
    det_gpu_name = comfy_info.get("gpu_name")
    smi_details = await asyncio.to_thread(hardware_scheduler.probe_local_nvidia_gpu_details_sync)
    det_compute_cap = smi_details.get("compute_cap")
    if det_vram <= 0.0:
        det_vram = float(smi_details.get("vram_gb") or 0.0)
        det_gpu_name = det_gpu_name or smi_details.get("name")
    hw_tier = hardware_scheduler.classify_hardware_tier(
        det_vram,
        gpu_name=det_gpu_name,
        compute_cap=det_compute_cap,
        tier_override=str(hw_cfg.get("tier_override") or "auto"),
        wave_batching_pref=str(hw_cfg.get("wave_batching") or "auto"),
    )
    tier_b_models = workflows.resolve_tier_b_model_plan(avail_models) if avail_models else {}
    low_vram_warnings: List[str] = []
    if comfy_info.get("online"):
        argv_list = [str(a) for a in (sys_info.get("argv") or [])]
        pt_ver = str(sys_info.get("pytorch_version") or "")
        if hw_tier["tier"] == "tier_b" and not any("--reserve-vram" in a for a in argv_list):
            low_vram_warnings.append(
                "ComfyUI is running without --reserve-vram on a Tier B (10-16 GB) GPU; launch with "
                "'--reserve-vram 2.5 --disable-cuda-malloc' to prevent 22B GGUF video OOM crashes."
            )
        if "+cu12" in pt_ver and str(sys_info.get("comfyui_version") or "").startswith("0.5"):
            low_vram_warnings.append(
                f"ComfyUI {sys_info.get('comfyui_version')} detected PyTorch {pt_ver} (< cu130); "
                "comfy_kitchen CUDA/Triton kernels are disabled until upgraded to a cu130 build."
            )
        if det_vram > 0.0 and config.VDA_MIN_FREE_VRAM_GB >= det_vram:
            low_vram_warnings.append(
                f"VDA_MIN_FREE_VRAM_GB ({config.VDA_MIN_FREE_VRAM_GB:.1f} GB) exceeds detected VRAM ({det_vram:.1f} GB); "
                "Video Depth Anything will be skipped in favor of CPU Depth Anything V2 ONNX."
            )
    comfy_info["tier_b_models"] = tier_b_models
    comfy_info["low_vram_warnings"] = low_vram_warnings

    h3_nodes = ("MiniMaxH3ReferenceToVideo" in comfy_nodes and "MiniMaxH3AddGuide" in comfy_nodes)
    h3_vram_ok = det_vram >= 48.0
    h3_cc_ok = (det_compute_cap is None) or (float(det_compute_cap) >= 10.0)
    h3_blocked_reason: Optional[str] = None
    if not h3_nodes:
        h3_blocked_reason = "MiniMax H3 core nodes not installed in ComfyUI (requires >= 0.37.0)"
    elif not h3_vram_ok or not h3_cc_ok:
        cc_txt = f", SM {det_compute_cap:.1f}" if det_compute_cap is not None else ""
        h3_blocked_reason = f"Requires >=48 GB VRAM + Blackwell NVFP4 SM 10.0+ (detected {det_vram:.1f} GB{cc_txt})"

    eff_default_image_model = config.DEFAULT_IMAGE_MODEL
    if (
        hw_tier["tier"] == "tier_b"
        and (tier_b_models.get("flux2_klein_9b") or {}).get("available")
    ):
        eff_default_image_model = "flux2_klein_9b"

    harness_profile = await hardware_scheduler.resolve_environment_harness_profile(
        comfy_url=config.DEFAULT_COMFY_URL,
        vision_url=config.DEFAULT_VISION_URL,
        vision_model=config.DEFAULT_VISION_MODEL,
        comfy_info=comfy_info,
        vision_info=vision_info,
        avail_models=avail_models,
        comfy_nodes=comfy_nodes,
        hw_tier=hw_tier,
    )

    local_blender = await asyncio.to_thread(blender_blocking.probe_local_blender_sync)
    remote_blender = (
        await asyncio.to_thread(gpu_agent_client.get_remote_blender_status_sync, force=force)
        if (not local_blender.get("available") and gpu_agent_client.is_configured())
        else {"available": False, "configured": gpu_agent_client.is_configured(), "transport": "gpu_agent"}
    )
    blender_info = {
        "available": bool(local_blender.get("available") or remote_blender.get("available")),
        "transport": "local" if local_blender.get("available") else ("gpu_agent" if remote_blender.get("available") else "none"),
        "version": local_blender.get("version") or remote_blender.get("version"),
        "local_available": bool(local_blender.get("available")),
        "remote_available": bool(remote_blender.get("available")),
    }
    pose_layering_caps = pose_router.summarize_pose_and_layer_capabilities(
        avail_models,
        comfy_nodes,
        gpu_vram_gb=det_vram,
        remote_blender_ready=bool(remote_blender.get("available")),
    )

    payload = {
        "status": "ok",
        "cluster": {
            "db_engine": "postgres" if db.is_postgres() else "sqlite",
            "worker_enabled": bool(config.ENABLE_GPU_WORKER),
            "gpu_leader": bool(jm and jm.is_gpu_leader),
            "draining": bool(jm and jm.is_draining),
            "gpu_agent_configured": bool(config.GPU_AGENT_URL),
            "gpu_worker_online": bool(comfy_info.get("online")),
        },
        "comfyui": comfy_info,
        "hardware_tier": hw_tier,
        "harness_profile": harness_profile,
        "vram_residency": vram_residency,
        "vision": vision_info,
        "astra": astra_info,
        "frontier": frontier_info,
        "wave1": model_cache.get_wave1_capabilities(),
        "wave2": model_cache.get_wave2_capabilities(comfy_nodes),
        "minimax_h3": {
            "nodes_present": h3_nodes,
            "available": bool(h3_nodes and h3_vram_ok and h3_cc_ok),
            "blocked_reason": h3_blocked_reason,
            "fun_controlnet_node": ("MiniMaxH3FunControlNetApply" in comfy_nodes),
        },
        "blender": blender_info,
        "pose_layering": pose_layering_caps,
        "models": workflows.MODEL_CATALOG,
        "defaults": {
            "image_model": eff_default_image_model,
            "video_model": config.DEFAULT_VIDEO_MODEL,
            "vision_url": config.DEFAULT_VISION_URL,
            "vision_model": config.DEFAULT_VISION_MODEL,
            "legacy_import_workdir": config.DEFAULT_LEGACY_IMPORT_WORKDIR,
            "legacy_import_available": bool(legacy_dir and (legacy_dir / "manifest.json").is_file()),
        },
    }
    _HEALTH_CACHE["payload"] = payload
    _HEALTH_CACHE["ts"] = time.monotonic()
    return payload


@router.post("/system/free-vram")
async def free_system_vram(
    request: Request,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    """Manually unload cached ComfyUI & Vision models to reclaim GPU VRAM."""
    jm = request.app.state.job_manager
    await jm.flush_all_vram(config.DEFAULT_COMFY_URL)
    return await get_system_health(request, force=True, user=user)


@router.post("/system/vision/wake")
async def wake_system_vision(
    request: Request,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    """Trigger local or remote GPU-agent wake/start for the managed Vision vLLM container."""
    vc = VisionClient(config.DEFAULT_VISION_URL, config.DEFAULT_VISION_MODEL)
    action = "noop"
    cstate = await asyncio.to_thread(vc._docker_container_state)
    if cstate in ("exited", "created"):
        import subprocess as _sp

        await asyncio.to_thread(_sp.run, ["docker", "start", config.VLLM_VISION_CONTAINER], capture_output=True, timeout=30)
        action = "local_docker_start"
    elif cstate == "running":
        action = "local_already_running"
    elif gpu_agent_client.is_configured():
        r_wake = await asyncio.to_thread(gpu_agent_client.wake_remote_vision_sync, 2.0)
        if not isinstance(r_wake, dict) or not r_wake.get("ok"):
            raise HTTPException(status_code=502, detail="Remote GPU agent could not wake Vision vLLM")
        action = f"gpu_agent:{r_wake.get('action') or 'wake'}"
    else:
        woke = await vc.ensure_awake()
        action = "http_wake" if woke else "unavailable"

    _HEALTH_CACHE["payload"] = None
    _HEALTH_CACHE["ts"] = 0.0
    health = await get_system_health(request, force=True, user=user)
    return {"ok": True, "action": action, "health": health}


@router.post("/system/vision/sleep")
async def sleep_system_vision(
    request: Request,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    """Sleep or park the managed Vision vLLM container (locally or via GPU Agent) to release GPU VRAM."""
    vc = VisionClient(config.DEFAULT_VISION_URL, config.DEFAULT_VISION_MODEL)
    await vc.unload_vram()
    _HEALTH_CACHE["payload"] = None
    _HEALTH_CACHE["ts"] = 0.0
    health = await get_system_health(request, force=True, user=user)
    return {"ok": True, "health": health}


@router.get("/system/doctor")
async def get_system_doctor(
    tier_override: Optional[str] = None,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    """Read-only 10-gate GPU & service readiness doctor across Tier S / A / B / C."""
    f_cfg = frontier.get_frontier_settings()
    hw_cfg = f_cfg.get("hardware") or {}
    eff_override = (tier_override or hw_cfg.get("tier_override") or "auto").strip().lower()
    if eff_override not in ("auto", "tier_s", "tier_a", "tier_b", "tier_c"):
        eff_override = "auto"
    return await asyncio.to_thread(
        gpu_bootstrap.run_doctor_sync,
        tier_override=eff_override,
    )


@router.get("/projects/{project_id}/audit")
async def get_project_quality_audit(
    project_id: str,
    max_candidates: int = 30,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(status_code=403, detail="Access denied")
        try:
            return episode_audit.audit_episode_quality(conn, project_id, max_candidates=max(5, min(100, max_candidates)))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/projects")
async def list_projects(user: Dict[str, Any] = Depends(auth.get_current_user)):
    with db.db_conn() as conn:
        if user.get("role") == "admin":
            rows = conn.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM projects
                WHERE owner_user_id = ?
                   OR id IN (SELECT project_id FROM project_shares WHERE user_id = ?)
                ORDER BY updated_at DESC
                """,
                (user["id"], user["id"]),
            ).fetchall()
        return [_hydrate_project(dict(r), conn) for r in rows]


@router.post("/projects")
async def create_project(body: ProjectCreate, user: Dict[str, Any] = Depends(auth.get_current_user)):
    pid = db.new_id("proj")
    if user.get("role") == "admin" and user["id"] == "usr_admin":
        work_dir = config.PROJECTS_DIR / pid
    else:
        work_dir = config.DATA_DIR / "users" / user["id"] / "projects" / pid
    for sub in ("source", "chunks", "source_keyframes", "styled_keyframes", "rendered_clips", "assets", "merges"):
        (work_dir / sub).mkdir(parents=True, exist_ok=True)
    now = db.utc_now()

    resolved_threshold = (
        float(body.threshold)
        if body.threshold is not None
        else (0.5 if body.detector == "transnetv2" else 3.0)
    )
    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO projects (
                id, name, description, source_video_path, source_mode, source_meta_json,
                work_dir, width, height, effective_fps, detector, threshold, min_scene_frames,
                max_chunk_frames, default_image_model, default_video_model,
                default_style_prompt, default_style_neg, default_video_prompt, default_video_neg,
                comfy_url, vision_url, vision_model, pipeline_config_json, external_pipeline_id,
                color_match_method, control_mode, whisper_model, auto_transcribe,
                created_at, updated_at
            ) VALUES (?, ?, ?, NULL, 'none', '{}', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '{}', ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid,
                body.name,
                body.description,
                str(work_dir),
                media.snap16(body.width),
                media.snap16(body.height),
                body.effective_fps,
                body.detector,
                resolved_threshold,
                body.min_scene_frames,
                body.max_chunk_frames,
                body.default_image_model,
                body.default_video_model,
                body.default_style_prompt,
                body.default_style_neg,
                body.default_video_prompt,
                body.default_video_neg,
                body.comfy_url,
                config.DEFAULT_VISION_URL,
                config.DEFAULT_VISION_MODEL,
                body.external_pipeline_id,
                body.color_match_method,
                body.control_mode,
                body.whisper_model,
                1 if body.auto_transcribe else 0,
                now,
                now,
            ),
        )
        # Seed default presets
        conn.execute(
            "INSERT INTO prompt_presets (id, project_id, kind, name, prompt, negative_prompt, created_at) VALUES (?, ?, 'keyframe', ?, ?, ?, ?)",
            (db.new_id("pre"), pid, "Cinematic VFX Photoreal", body.default_style_prompt, body.default_style_neg, now),
        )
        conn.execute(
            "INSERT INTO prompt_presets (id, project_id, kind, name, prompt, negative_prompt, created_at) VALUES (?, ?, 'video', ?, ?, ?, ?)",
            (db.new_id("pre"), pid, "IMAX Temporal Stability", body.default_video_prompt, body.default_video_neg, now),
        )
        if body.series_name and body.series_name != "Default Series":
            conn.execute("UPDATE projects SET series_name = ? WHERE id = ?", (body.series_name.strip(), pid))
        conn.execute(
            "UPDATE projects SET owner_user_id = ?, project_mode = ? WHERE id = ?",
            (user["id"], body.project_mode, pid),
        )
        episode_intake.infer_episode_identity_sync(conn, pid)
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
        return _hydrate_project(dict(row), conn)


@router.post("/projects/import")
async def import_project(
    body: ProjectImportRequest,
    admin: Dict[str, Any] = Depends(auth.require_admin),
):
    try:
        summary = await asyncio.to_thread(
            importer.import_existing_workspace,
            body.name,
            body.work_dir,
            body.default_image_model,
            body.default_video_model,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    with db.db_conn() as conn:
        episode_intake.infer_episode_identity_sync(conn, summary["project_id"])
        episode_intake.detect_end_credits_chunks(conn, summary["project_id"], auto_apply=True)
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (summary["project_id"],)).fetchone()
        proj = _hydrate_project(dict(row), conn)
    return {"project": proj, "import_summary": summary}


@router.get("/projects/{project_id}")
async def get_project(project_id: str, user: Dict[str, Any] = Depends(auth.get_current_user)):
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(status_code=403, detail="Access denied")
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Project not found")
        return _hydrate_project(dict(row), conn)


@router.patch("/projects/{project_id}")
async def update_project(
    project_id: str,
    body: ProjectUpdate,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(status_code=403, detail="Access denied")
    patch = body.model_dump(exclude_unset=True)
    if not patch:
        return await get_project(project_id, user=user)

    sets: List[str] = []
    vals: List[Any] = []
    for k, v in patch.items():
        if k == "pipeline_config":
            sets.append("pipeline_config_json = ?")
            vals.append(json.dumps(v))
        elif k == "vision_auto_analyze":
            sets.append("vision_auto_analyze = ?")
            vals.append(1 if v else 0)
        elif k == "auto_transcribe":
            sets.append("auto_transcribe = ?")
            vals.append(1 if v else 0)
        elif k in ("width", "height") and v is not None:
            sets.append(f"{k} = ?")
            vals.append(media.snap16(int(v)))
        else:
            sets.append(f"{k} = ?")
            vals.append(v)
    sets.append("updated_at = ?")
    vals.append(db.utc_now())
    vals.append(project_id)

    with db.db_conn() as conn:
        res = conn.execute(f"UPDATE projects SET {', '.join(sets)} WHERE id = ?", vals)
        if res.rowcount == 0:
            raise HTTPException(status_code=404, detail="Project not found")
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return _hydrate_project(dict(row), conn)


@router.delete("/projects/{project_id}")
async def delete_project(
    project_id: str,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(status_code=403, detail="Access denied")
        row = conn.execute("SELECT work_dir FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Project not found")
        work_dir = Path(row["work_dir"])
        conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))

    # Only delete directories inside Videepo's managed PROJECTS_DIR
    try:
        if work_dir.resolve().is_relative_to(config.PROJECTS_DIR.resolve()):
            shutil.rmtree(work_dir, ignore_errors=True)
    except Exception:
        pass
    return {"deleted": True, "project_id": project_id}


@router.post("/projects/{project_id}/source/upload")
async def upload_source_video(
    project_id: str,
    file: UploadFile = File(...),
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(status_code=403, detail="Access denied")
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Project not found")
        work_dir = Path(row["work_dir"])

    src_dir = work_dir / "source"
    src_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "source.mp4").name
    dst = src_dir / safe_name

    async with aiofiles.open(dst, "wb") as out_f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            await out_f.write(chunk)

    try:
        meta = await asyncio.to_thread(media.probe_video, dst)
    except Exception as exc:
        dst.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid video file: {exc}")

    with db.db_conn() as conn:
        proj_row = conn.execute("SELECT project_mode FROM projects WHERE id = ?", (project_id,)).fetchone()
        chunk_cnt = conn.execute("SELECT COUNT(*) AS c FROM chunks WHERE project_id = ?", (project_id,)).fetchone()["c"]
        pmode = (proj_row["project_mode"] if proj_row else "restyle") or "restyle"
        src_w = int(meta.get("width") or 0)
        src_h = int(meta.get("height") or 0)
        if chunk_cnt == 0 and src_w > 0 and src_h > 0:
            if pmode == "upscale_only":
                pw, ph = media.snap16(src_w), media.snap16(src_h)
            else:
                pw, ph = media.compute_720p_proxy_dims(src_w, src_h)
            conn.execute(
                """
                UPDATE projects
                SET source_video_path = ?, source_mode = 'uploaded', source_meta_json = ?,
                    width = ?, height = ?, updated_at = ?
                WHERE id = ?
                """,
                (str(dst), json.dumps(meta), pw, ph, db.utc_now(), project_id),
            )
        else:
            conn.execute(
                """
                UPDATE projects
                SET source_video_path = ?, source_mode = 'uploaded', source_meta_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (str(dst), json.dumps(meta), db.utc_now(), project_id),
            )
        episode_intake.infer_episode_identity_sync(conn, project_id)
        updated = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return _hydrate_project(dict(updated), conn)


@router.post("/projects/{project_id}/source/attach")
async def attach_source_video(
    project_id: str,
    body: AttachSourceRequest,
    admin: Dict[str, Any] = Depends(auth.require_admin),
):
    src_path = Path(body.file_path.strip().strip('"')).resolve()
    if not src_path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {src_path}")
    try:
        meta = await asyncio.to_thread(media.probe_video, src_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot probe video: {exc}")

    with db.db_conn() as conn:
        res = conn.execute(
            """
            UPDATE projects
            SET source_video_path = ?, source_mode = 'attached', source_meta_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (str(src_path), json.dumps(meta), db.utc_now(), project_id),
        )
        if res.rowcount == 0:
            raise HTTPException(status_code=404, detail="Project not found")
        episode_intake.infer_episode_identity_sync(conn, project_id)
        updated = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return _hydrate_project(dict(updated), conn)


@router.delete("/projects/{project_id}/source")
async def remove_source_video(
    project_id: str,
    clear_chunks: bool = True,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(status_code=403, detail="Access denied")
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Project not found")
        proj = dict(row)
        # Only delete file from disk if it was uploaded into project's managed source/ folder
        if proj.get("source_mode") == "uploaded" and proj.get("source_video_path"):
            p = Path(proj["source_video_path"])
            try:
                if p.resolve().is_relative_to(Path(proj["work_dir"]).resolve()):
                    p.unlink(missing_ok=True)
            except Exception:
                pass
        conn.execute(
            "UPDATE projects SET source_video_path = NULL, source_mode = 'none', source_meta_json = '{}', updated_at = ? WHERE id = ?",
            (db.utc_now(), project_id),
        )
        if clear_chunks:
            conn.execute("DELETE FROM chunks WHERE project_id = ?", (project_id,))
        updated = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return _hydrate_project(dict(updated), conn)


@router.post("/projects/{project_id}/process")
async def process_source_video(
    project_id: str,
    body: ProcessSourceRequest,
    request: Request,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(status_code=403, detail="Access denied")
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Project not found")
        if not row["source_video_path"]:
            raise HTTPException(status_code=400, detail="Upload or attach a source video first")

    job_manager = request.app.state.job_manager
    det = body.detector or row["detector"] or "adaptive"
    det_label = "TransNetV2 neural shot detection" if det == "transnetv2" else "PySceneDetect"
    job = await job_manager.enqueue_job(
        project_id=project_id,
        job_type="split",
        stage_label=f"Queued for {det_label} & FFmpeg splitting...",
        payload=body.model_dump(exclude_none=True),
    )
    return {"job": job}


@router.post("/projects/{project_id}/transcribe")
async def queue_project_transcription(
    project_id: str,
    body: TranscribeProjectRequest,
    request: Request,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    """Queue a CPU-only (0 VRAM) faster-whisper dialogue transcription job for the project."""
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(status_code=403, detail="Access denied")
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Project not found")
        if not row["source_video_path"]:
            raise HTTPException(status_code=400, detail="Upload or attach a source video first")
        model_size = body.model_size or row["whisper_model"] or config.DEFAULT_WHISPER_MODEL

    job_manager = request.app.state.job_manager
    job = await job_manager.enqueue_job(
        project_id=project_id,
        job_type="transcribe",
        model_id=model_size,
        stage_label=f"Queued faster-whisper ({model_size})...",
        payload={"model_size": model_size, "language": body.language, "force": body.force},
    )
    return {"job": job}


@router.get("/projects/{project_id}/transcript")
async def get_project_transcript(
    project_id: str,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(status_code=403, detail="Access denied")
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        tr = conn.execute(
            "SELECT * FROM project_transcripts WHERE project_id = ?",
            (project_id,),
        ).fetchone()
        if not tr:
            return {"available": False, "project_id": project_id, "segments": [], "full_text": ""}
        d = dict(tr)
        d["available"] = True
        d["segments"] = db.parse_json_col(d.pop("segments_json", "[]"), [])
        return d


@router.get("/projects/{project_id}/transcript.srt")
async def download_project_transcript_srt(
    project_id: str,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(status_code=403, detail="Access denied")
        proj = conn.execute("SELECT name FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        tr = conn.execute(
            "SELECT srt_path, segments_json FROM project_transcripts WHERE project_id = ?",
            (project_id,),
        ).fetchone()
        if not tr:
            raise HTTPException(status_code=404, detail="No transcript available for this project")
        srt_p = Path(tr["srt_path"]) if tr["srt_path"] else None
        if srt_p and srt_p.is_file():
            slug = "".join(c if c.isalnum() else "_" for c in proj["name"]).strip("_") or "episode"
            return FileResponse(path=str(srt_p), media_type="text/plain; charset=utf-8", filename=f"{slug}.srt")
        segs = db.parse_json_col(tr["segments_json"], [])
        srt_text = transcriber.segments_to_srt(segs)
        return PlainTextResponse(
            content=srt_text,
            headers={"Content-Disposition": 'attachment; filename="episode.srt"'},
        )


class UpscaleRequest(BaseModel):
    engine: Literal["seedvr2_7b_sharp", "realesrgan_anime", "ultrasharp_4x"] = "seedvr2_7b_sharp"
    target_preset: Literal["1080p", "1440p", "4k", "2x"] = "1080p"
    color_correction: Literal["lab", "wavelet", "adain", "none"] = "lab"
    merge_id: Optional[str] = None


def _compute_upscale_target_dims(src_w: int, src_h: int, preset: str) -> tuple[int, int]:
    w = max(16, int(src_w or 1280))
    h = max(16, int(src_h or 720))
    if preset == "2x":
        return media.snap16(w * 2), media.snap16(h * 2)
    target_short = {"1080p": 1080, "1440p": 1440, "4k": 2160}.get(preset, 1080)
    short_side = min(w, h)
    scale = float(target_short) / float(short_side)
    return media.snap16(int(round(w * scale))), media.snap16(int(round(h * scale)))


@router.post("/projects/{project_id}/upscale")
async def start_project_upscale(
    project_id: str,
    body: UpscaleRequest,
    request: Request,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(status_code=403, detail="Access denied")
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        proj = dict(proj)
        source_label = "Source Video"
        source_path = proj.get("source_video_path") or ""
        if body.merge_id:
            mrow = conn.execute(
                "SELECT id, name, rendered_path FROM merges WHERE id = ? AND project_id = ?",
                (body.merge_id, project_id),
            ).fetchone()
            if not mrow or not mrow["rendered_path"]:
                raise HTTPException(status_code=404, detail="Merged export not found")
            source_path = mrow["rendered_path"]
            source_label = f"Export: {mrow['name']}"
        if not source_path or not Path(source_path).is_file():
            raise HTTPException(status_code=400, detail="Upload a source video first")

        meta = await asyncio.to_thread(media.probe_video, Path(source_path))
        tw, th = _compute_upscale_target_dims(int(meta.get("width") or proj["width"]), int(meta.get("height") or proj["height"]), body.target_preset)
        run_id = db.new_id("up")
        now = db.utc_now()
        conn.execute(
            """
            INSERT INTO upscale_runs (
                id, project_id, source_label, source_path, output_path, engine,
                target_preset, target_width, target_height, color_correction,
                status, created_at
            ) VALUES (?, ?, ?, ?, '', ?, ?, ?, ?, ?, 'queued', ?)
            """,
            (run_id, project_id, source_label, source_path, body.engine, body.target_preset, tw, th, body.color_correction, now),
        )
        run_row = dict(conn.execute("SELECT * FROM upscale_runs WHERE id = ?", (run_id,)).fetchone())

    job_manager = request.app.state.job_manager
    job = await job_manager.enqueue_job(
        project_id=project_id,
        job_type="upscale",
        model_id=body.engine,
        stage_label=f"Queued {body.engine} upscale ({tw}×{th})...",
        payload={
            "run_id": run_id,
            "engine": body.engine,
            "target_preset": body.target_preset,
            "target_width": tw,
            "target_height": th,
            "color_correction": body.color_correction,
            "source_path": source_path,
        },
    )
    return {"run": run_row, "job": job}


@router.get("/projects/{project_id}/upscales")
async def list_project_upscales(
    project_id: str,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(status_code=403, detail="Access denied")
        rows = conn.execute(
            "SELECT * FROM upscale_runs WHERE project_id = ? ORDER BY created_at DESC LIMIT 50",
            (project_id,),
        ).fetchall()
    return {"items": [dict(r) for r in rows]}


@router.get("/projects/{project_id}/upscales/{run_id}/video")
async def stream_upscale_video(
    project_id: str,
    run_id: str,
    request: Request,
    download: bool = False,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(status_code=403, detail="Access denied")
        row = conn.execute(
            "SELECT * FROM upscale_runs WHERE id = ? AND project_id = ?",
            (run_id, project_id),
        ).fetchone()
    if not row or not row["output_path"]:
        raise HTTPException(status_code=404, detail="Upscaled video not found")
    p = Path(row["output_path"])
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Upscaled video file missing on disk")
    if download:
        return FileResponse(path=str(p), media_type="video/mp4", filename=p.name)
    return media_stream.serve_video_range(request, p)


@router.delete("/projects/{project_id}/upscales/{run_id}")
async def delete_project_upscale(
    project_id: str,
    run_id: str,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(status_code=403, detail="Access denied")
        row = conn.execute(
            "SELECT output_path FROM upscale_runs WHERE id = ? AND project_id = ?",
            (run_id, project_id),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Upscale run not found")
        out_p = Path(row["output_path"]) if row["output_path"] else None
        conn.execute("DELETE FROM upscale_runs WHERE id = ?", (run_id,))
    if out_p and out_p.is_file():
        try:
            out_p.unlink()
        except Exception:
            pass
    return {"deleted": True, "id": run_id}
