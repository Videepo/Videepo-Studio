from __future__ import annotations

import hmac
import os
import re
import shutil
import tempfile
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from app import config, creator_quality, hardware_scheduler, lora_trainer, media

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
    }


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
