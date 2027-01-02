from __future__ import annotations

import hmac
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

import httpx
from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from app import blender_blocking, config, creator_quality, hardware_scheduler, lora_trainer, media

app = FastAPI(title="Videepo Windows GPU Agent", version="0.1.0")

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_JOBS_LOCK = threading.Lock()
_LORA_JOBS: Dict[str, Dict[str, Any]] = {}


def _agent_work_root() -> Path:
    root = Path(os.environ.get("VIDEEPO_GPU_AGENT_WORKDIR", str(config.DATA_ROOT / "gpu_agent_jobs")))
    root.mkdir(parents=True, exist_ok=True)
    return root


def verify_agent_auth(request: Request) -> None:
    expected = (os.environ.get("VIDEEPO_GPU_AGENT_TOKEN") or config.GPU_AGENT_TOKEN or "").strip()
    client_host = (request.client.host if request.client else "") or ""
    is_loopback = client_host in ("127.0.0.1", "::1", "localhost")
    if not expected:
        if is_loopback:
            return
        raise HTTPException(
            status_code=403,
            detail="VIDEEPO_GPU_AGENT_TOKEN must be configured on gpu_agent for remote LAN requests",
        )
    provided = (request.headers.get("x-videepo-agent-token") or "").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-Videepo-Agent-Token")


def _vision_local_url() -> str:
    return (os.environ.get("VIDEEPO_GPU_AGENT_VISION_URL") or "http://127.0.0.1:11434").strip().rstrip("/")


def _probe_vision_vllm_sync() -> Dict[str, Any]:
    cname = config.VLLM_VISION_CONTAINER
    cstate: Optional[str] = None
    restart_policy: Optional[str] = None
    try:
        proc = subprocess.run(
            ["docker", "inspect", "--format", "{{.State.Status}}|{{.HostConfig.RestartPolicy.Name}}", cname],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            raw = (proc.stdout or "").strip()
            parts = raw.split("|", 1)
            cstate = parts[0].strip().lower() or None
            restart_policy = parts[1].strip().lower() if len(parts) > 1 else None
    except Exception:
        cstate = None

    v_url = _vision_local_url()
    models = []
    api_up = False
    is_sleeping = False
    try:
        with httpx.Client(timeout=2.5) as client:
            r = client.get(f"{v_url}/v1/models")
            if r.status_code == 200:
                api_up = True
                models = [m.get("id") for m in ((r.json() or {}).get("data") or []) if m.get("id")]
                try:
                    sr = client.get(f"{v_url}/is_sleeping", timeout=2.0)
                    if sr.status_code == 200:
                        is_sleeping = bool((sr.json() or {}).get("is_sleeping", False))
                except Exception:
                    is_sleeping = False
    except Exception:
        api_up = False

    ready = bool(api_up and models and not is_sleeping)
    starting = bool(cstate == "running" and not api_up)
    parked = bool(cstate in ("exited", "created"))
    return {
        "container": cname,
        "container_state": cstate,
        "restart_policy": restart_policy,
        "available": bool(cstate is not None or api_up),
        "ready": ready,
        "starting": starting,
        "sleeping": bool(is_sleeping or parked),
        "models": models,
        "url": v_url,
    }


@app.get("/health", dependencies=[Depends(verify_agent_auth)])
def get_agent_health() -> Dict[str, Any]:
    gpu_name, vram_gb = hardware_scheduler.probe_local_nvidia_gpu_sync()
    trainer = lora_trainer.get_trainer_status(local_only=True)
    loras_dir = config.DEFAULT_COMFY_LORAS_DIR
    lora_count = (
        sum(1 for p in loras_dir.rglob("*.safetensors") if p.is_file())
        if loras_dir.is_dir()
        else 0
    )
    return {
        "status": "ok",
        "gpu_name": gpu_name,
        "vram_total_gb": vram_gb,
        "comfy_loras_dir": str(loras_dir),
        "installed_lora_count": lora_count,
        "trainer": trainer,
        "blender": blender_blocking.probe_local_blender_sync(),
        "vision": _probe_vision_vllm_sync(),
    }


@app.get("/vision/status", dependencies=[Depends(verify_agent_auth)])
def get_vision_status() -> Dict[str, Any]:
    return _probe_vision_vllm_sync()


@app.post("/vision/wake", dependencies=[Depends(verify_agent_auth)])
def wake_vision_vllm(payload: Optional[Dict[str, Any]] = Body(default=None)) -> Dict[str, Any]:
    """Wake sleeping vLLM or start the parked `videepo-vision-vllm` Docker container on the GPU host."""
    wait_sec = max(0.0, min(60.0, float((payload or {}).get("wait_sec") or 0.0)))
    st = _probe_vision_vllm_sync()
    if st["ready"]:
        return {"ok": True, "action": "already_ready", **st}

    v_url = _vision_local_url()
    cname = config.VLLM_VISION_CONTAINER
    action = "none"

    if st["container_state"] == "running" and not st["starting"] and st["sleeping"]:
        try:
            with httpx.Client(timeout=45.0) as client:
                wr = client.post(f"{v_url}/wake_up")
                if wr.status_code < 400:
                    action = "http_wake_up"
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"vLLM /wake_up failed: {exc}")
    elif st["container_state"] in ("exited", "created"):
        proc = subprocess.run(["docker", "start", cname], capture_output=True, text=True, timeout=30, check=False)
        if proc.returncode != 0:
            raise HTTPException(status_code=500, detail=f"docker start {cname} failed: {(proc.stderr or '')[:240]}")
        action = "docker_start"
    elif st["starting"]:
        action = "already_starting"
    else:
        raise HTTPException(status_code=404, detail=f"Managed Vision container '{cname}' not found on GPU host")

    if wait_sec > 0.0:
        deadline = time.monotonic() + wait_sec
        while time.monotonic() < deadline:
            cur = _probe_vision_vllm_sync()
            if cur["ready"]:
                return {"ok": True, "action": action, **cur}
            time.sleep(2.0)

    final_st = _probe_vision_vllm_sync()
    return {"ok": True, "action": action, **final_st}


@app.post("/vision/sleep", dependencies=[Depends(verify_agent_auth)])
def sleep_vision_vllm() -> Dict[str, Any]:
    """Release Vision GPU VRAM (native /sleep on Linux; `docker stop` on Windows Docker Desktop WSL2)."""
    st = _probe_vision_vllm_sync()
    cname = config.VLLM_VISION_CONTAINER
    v_url = _vision_local_url()
    if st["container_state"] in ("exited", "created"):
        return {"ok": True, "action": "already_parked", **st}

    action = "none"
    if os.name != "nt" and st["ready"]:
        try:
            with httpx.Client(timeout=30.0) as client:
                sr = client.post(f"{v_url}/sleep?level=1")
                if sr.status_code < 400:
                    action = "http_sleep"
        except Exception:
            action = "none"

    if action == "none":
        if st["container_state"] == "running":
            proc = subprocess.run(["docker", "stop", cname], capture_output=True, text=True, timeout=30, check=False)
            if proc.returncode != 0:
                raise HTTPException(status_code=500, detail=f"docker stop {cname} failed: {(proc.stderr or '')[:240]}")
            action = "docker_stop"
        else:
            return {"ok": True, "action": "not_running", **st}

    return {"ok": True, "action": action, **_probe_vision_vllm_sync()}


@app.get("/lora/status", dependencies=[Depends(verify_agent_auth)])
def get_lora_status() -> Dict[str, Any]:
    return lora_trainer.get_trainer_status(local_only=True)


@app.post("/lora/train", dependencies=[Depends(verify_agent_auth)])
async def start_lora_train(
    dataset_zip: UploadFile = File(...),
    slug: str = Form(...),
    trigger: str = Form(...),
    target_model: str = Form("flux2_dev"),
    steps: int = Form(1000),
    rank: int = Form(16),
    learning_rate: float = Form(1e-4),
    resolution: int = Form(1024),
    owner_user_id: str = Form("usr_admin"),
) -> Dict[str, Any]:
    clean_slug = "".join(ch if ch.isalnum() else "_" for ch in slug.lower()).strip("_") or "character"
    safe_owner = owner_user_id.strip() if _SAFE_ID_RE.match(owner_user_id.strip()) else "usr_admin"

    agent_job_id = f"aglora_{uuid.uuid4().hex[:12]}"
    job_dir = _agent_work_root() / agent_job_id
    dataset_dir = job_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    zip_path = job_dir / "dataset.zip"
    zip_bytes = await dataset_zip.read()
    zip_path.write_bytes(zip_bytes)

    extracted_images = 0
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                fname = Path(member.filename).name
                if not fname or fname.startswith("."):
                    continue
                ext = Path(fname).suffix.lower()
                if ext not in (".png", ".jpg", ".jpeg", ".webp", ".txt"):
                    continue
                dst_file = dataset_dir / fname
                with zf.open(member, "r") as src_f:
                    dst_file.write_bytes(src_f.read())
                if ext in (".png", ".jpg", ".jpeg", ".webp"):
                    extracted_images += 1
    finally:
        zip_path.unlink(missing_ok=True)

    if extracted_images == 0:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Uploaded dataset_zip contained zero training images")

    cancel_ev = threading.Event()
    job_state: Dict[str, Any] = {
        "id": agent_job_id,
        "status": "running",
        "progress_current": 0,
        "progress_total": max(1, int(steps)),
        "stage_label": "Queued on Windows GPU Agent...",
        "result": None,
        "error": None,
        "_cancel_event": cancel_ev,
    }
    with _JOBS_LOCK:
        _LORA_JOBS[agent_job_id] = job_state

    dataset_info = {
        "slug": clean_slug,
        "trigger": trigger.strip() or f"vdp_{clean_slug}",
        "dataset_dir": str(dataset_dir),
        "image_count": extracted_images,
    }

    def _progress_cb(cur: int, tot: int, label: str) -> None:
        with _JOBS_LOCK:
            st = _LORA_JOBS.get(agent_job_id)
            if st is not None:
                st["progress_current"] = int(cur)
                st["progress_total"] = max(1, int(tot))
                st["stage_label"] = str(label)

    def _runner() -> None:
        try:
            res = lora_trainer.run_lora_training(
                job_dir=job_dir,
                dataset_info=dataset_info,
                target_model=target_model,
                steps=int(steps),
                rank=int(rank),
                learning_rate=float(learning_rate),
                resolution=int(resolution),
                progress_cb=_progress_cb,
                cancel_event=cancel_ev,
                owner_user_id=safe_owner,
                local_only=True,
            )
            with _JOBS_LOCK:
                job_state["status"] = "completed"
                job_state["progress_current"] = job_state["progress_total"]
                job_state["stage_label"] = "Completed"
                job_state["result"] = res
        except InterruptedError as exc:
            with _JOBS_LOCK:
                job_state["status"] = "canceled"
                job_state["stage_label"] = "Canceled"
                job_state["error"] = str(exc)
        except Exception as exc:
            with _JOBS_LOCK:
                job_state["status"] = "failed"
                job_state["stage_label"] = "Failed"
                job_state["error"] = str(exc)

    threading.Thread(target=_runner, name=f"lora-{agent_job_id}", daemon=True).start()
    return {
        "id": agent_job_id,
        "status": "running",
        "extracted_images": extracted_images,
    }


@app.get("/lora/jobs/{agent_job_id}", dependencies=[Depends(verify_agent_auth)])
def get_lora_job(agent_job_id: str) -> Dict[str, Any]:
    with _JOBS_LOCK:
        st = _LORA_JOBS.get(agent_job_id)
        if st is None:
            raise HTTPException(status_code=404, detail="GPU agent LoRA job not found")
        return {k: v for k, v in st.items() if not k.startswith("_")}


@app.post("/lora/jobs/{agent_job_id}/cancel", dependencies=[Depends(verify_agent_auth)])
def cancel_lora_job(agent_job_id: str) -> Dict[str, Any]:
    with _JOBS_LOCK:
        st = _LORA_JOBS.get(agent_job_id)
        if st is None:
            raise HTTPException(status_code=404, detail="GPU agent LoRA job not found")
        ev: Optional[threading.Event] = st.get("_cancel_event")
        if ev is not None:
            ev.set()
        return {"id": agent_job_id, "canceling": True}


@app.post("/media/deflicker", dependencies=[Depends(verify_agent_auth)])
async def run_media_deflicker(
    video: UploadFile = File(...),
    fps: float = Form(16.0),
    strength: float = Form(0.55),
    restore_micro_detail: bool = Form(False),
) -> FileResponse:
    tmp_dir = Path(tempfile.mkdtemp(prefix="vdp_ag_deflicker_"))
    in_mp4 = tmp_dir / "in.mp4"
    out_mp4 = tmp_dir / "out.mp4"
    try:
        in_mp4.write_bytes(await video.read())
        creator_quality.apply_optical_flow_deflicker_video(
            in_mp4,
            out_mp4,
            float(fps),
            strength=float(strength),
            restore_micro_detail=bool(restore_micro_detail),
        )
        if not out_mp4.is_file():
            raise RuntimeError("Deflicker produced no output video")
        return FileResponse(
            path=str(out_mp4),
            media_type="video/mp4",
            filename="deflickered.mp4",
            background=BackgroundTask(shutil.rmtree, tmp_dir, True),
        )
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"GPU agent deflicker failed: {exc}")


@app.post("/media/static-bg-lock", dependencies=[Depends(verify_agent_auth)])
async def run_media_static_bg_lock(
    rendered_video: UploadFile = File(...),
    source_video: UploadFile = File(...),
    fps: float = Form(16.0),
) -> FileResponse:
    tmp_dir = Path(tempfile.mkdtemp(prefix="vdp_ag_bglock_"))
    ren_mp4 = tmp_dir / "rendered.mp4"
    src_mp4 = tmp_dir / "source.mp4"
    out_mp4 = tmp_dir / "out.mp4"
    try:
        ren_mp4.write_bytes(await rendered_video.read())
        src_mp4.write_bytes(await source_video.read())
        media.apply_static_bg_plate_lock(
            ren_mp4,
            src_mp4,
            out_mp4,
            float(fps),
        )
        if not out_mp4.is_file():
            raise RuntimeError("Static BG Plate Lock produced no output video")
        return FileResponse(
            path=str(out_mp4),
            media_type="video/mp4",
            filename="bglocked.mp4",
            background=BackgroundTask(shutil.rmtree, tmp_dir, True),
        )
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"GPU agent static-bg-lock failed: {exc}")


@app.post("/blender/render-blocking", dependencies=[Depends(verify_agent_auth)])
async def run_blender_render_blocking(spec: Dict[str, Any] = Body(...)) -> FileResponse:
    """
    Execute Headless Blender 4.x Track B 3D IK + ShaderNodeHoldout blocking on the GPU host
    and return a compressed ZIP containing `holdout_rgba/`, `full_rgba/`, `joints_3d_2d.json`,
    and `render_meta.json`.
    """
    width = int(spec.get("width") or 960)
    height = int(spec.get("height") or 720)
    frame_count = int(spec.get("frame_count") or 1)
    if width < 64 or width > 2048 or height < 64 or height > 2048:
        raise HTTPException(status_code=400, detail="Invalid blocking resolution bounds (64..2048)")
    if frame_count < 1 or frame_count > 240:
        raise HTTPException(status_code=400, detail="Invalid blocking frame_count bounds (1..240)")

    probe = blender_blocking.probe_local_blender_sync()
    if not probe.get("available"):
        raise HTTPException(status_code=503, detail="Headless Blender binary not installed on GPU agent host")

    tmp_dir = Path(tempfile.mkdtemp(prefix="vdp_ag_blender_", dir=str(_agent_work_root())))
    render_dir = tmp_dir / "render"
    bundle_zip = tmp_dir / "blender_blocking_bundle.zip"
    try:
        blender_blocking.run_blender_blocking_local_sync(
            spec,
            render_dir,
            blender_bin=probe["path"],
            timeout_sec=240,
        )
        blender_blocking.pack_blocking_outputs_to_zip(render_dir, bundle_zip)
        if not bundle_zip.is_file():
            raise RuntimeError("Blender blocking produced no ZIP bundle")
        return FileResponse(
            path=str(bundle_zip),
            media_type="application/zip",
            filename="blender_blocking_bundle.zip",
            background=BackgroundTask(shutil.rmtree, tmp_dir, True),
        )
    except HTTPException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"GPU agent Blender blocking failed: {exc}")
