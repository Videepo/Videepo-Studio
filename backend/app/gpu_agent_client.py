from __future__ import annotations

import io
import os
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import httpx

from . import config


def get_agent_url() -> str:
    return (os.environ.get("VIDEEPO_GPU_AGENT_URL") or config.GPU_AGENT_URL or "").strip().rstrip("/")


def get_agent_token() -> str:
    return (os.environ.get("VIDEEPO_GPU_AGENT_TOKEN") or config.GPU_AGENT_TOKEN or "").strip()


def is_configured() -> bool:
    return bool(get_agent_url())


def _headers() -> Dict[str, str]:
    tok = get_agent_token()
    return {"X-Videepo-Agent-Token": tok} if tok else {}


def check_agent_health_sync(timeout: float = 4.0) -> Dict[str, Any]:
    url = get_agent_url()
    if not url:
        return {"online": False, "configured": False}
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.get(f"{url}/health", headers=_headers())
            resp.raise_for_status()
            data = resp.json()
            data["online"] = True
            data["configured"] = True
            data["url"] = url
            return data
    except Exception as exc:
        return {"online": False, "configured": True, "url": url, "error": str(exc)}


def get_remote_trainer_status_sync(timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    url = get_agent_url()
    if not url:
        return None
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.get(f"{url}/lora/status", headers=_headers())
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict):
                data["remote_gpu_agent"] = url
                return data
    except Exception:
        return None
    return None


def _build_dataset_zip_bytes(dataset_dir: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(dataset_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".txt"):
                zf.write(p, arcname=p.name)
    return buf.getvalue()


def run_remote_lora_training_sync(
    dataset_info: Dict[str, Any],
    target_model: str = "flux2_dev",
    steps: int = 1000,
    rank: int = 16,
    learning_rate: float = 1e-4,
    resolution: int = 1024,
    owner_user_id: str = "usr_admin",
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    url = get_agent_url()
    if not url:
        raise RuntimeError("VIDEEPO_GPU_AGENT_URL is not configured")

    dataset_dir = Path(dataset_info["dataset_dir"])
    zip_bytes = _build_dataset_zip_bytes(dataset_dir)
    files = {"dataset_zip": ("dataset.zip", zip_bytes, "application/zip")}
    data = {
        "slug": str(dataset_info["slug"]),
        "trigger": str(dataset_info["trigger"]),
        "target_model": str(target_model),
        "steps": str(int(steps)),
        "rank": str(int(rank)),
        "learning_rate": str(float(learning_rate)),
        "resolution": str(int(resolution)),
        "owner_user_id": str(owner_user_id or "usr_admin"),
    }

    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{url}/lora/train", headers=_headers(), files=files, data=data)
        resp.raise_for_status()
        started = resp.json()
        agent_job_id = started["id"]

    if progress_cb:
        progress_cb(0, max(1, int(steps)), "Uploaded dataset to Windows GPU Agent...")

    while True:
        if cancel_event and cancel_event.is_set():
            try:
                with httpx.Client(timeout=10.0) as client:
                    client.post(f"{url}/lora/jobs/{agent_job_id}/cancel", headers=_headers())
            except Exception:
                pass
            raise InterruptedError("Remote LoRA training stopped by user")

        time.sleep(1.5)
        with httpx.Client(timeout=20.0) as client:
            poll = client.get(f"{url}/lora/jobs/{agent_job_id}", headers=_headers())
            poll.raise_for_status()
            st = poll.json()

        cur = int(st.get("progress_current") or 0)
        tot = max(1, int(st.get("progress_total") or steps))
        lbl = str(st.get("stage_label") or "Training on GPU Agent...")
        if progress_cb:
            progress_cb(cur, tot, lbl)

        status = str(st.get("status") or "running")
        if status == "completed":
            res = st.get("result")
            if not isinstance(res, dict):
                raise RuntimeError("GPU agent completed LoRA job without result metadata")
            return res
        if status == "canceled":
            raise InterruptedError(str(st.get("error") or "LoRA training canceled"))
        if status == "failed":
            raise RuntimeError(str(st.get("error") or "Remote GPU agent LoRA training failed"))


def offload_deflicker_sync(
    src_mp4: Path,
    dst_mp4: Path,
    fps: float,
    strength: float = 0.55,
    restore_micro_detail: bool = False,
) -> bool:
    """
    Offload CPU/RAM-intensive optical-flow deflicker to `videepo-gpu-agent` on the remote GPU worker
    so 4 GiB K3s control-plane workers stay `< 300 MiB` RAM. Returns True on success.
    """
    url = get_agent_url()
    if not url or not src_mp4.is_file():
        return False
    files = {"video": (src_mp4.name, src_mp4.read_bytes(), "video/mp4")}
    data = {
        "fps": str(float(fps)),
        "strength": str(float(strength)),
        "restore_micro_detail": "true" if restore_micro_detail else "false",
    }
    with httpx.Client(timeout=240.0) as client:
        resp = client.post(f"{url}/media/deflicker", headers=_headers(), files=files, data=data)
        resp.raise_for_status()
        dst_mp4.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst_mp4.with_suffix(".ag.tmp.mp4")
        tmp.write_bytes(resp.content)
        tmp.replace(dst_mp4)
    return dst_mp4.is_file() and dst_mp4.stat().st_size > 1024


def offload_static_bg_lock_sync(
    rendered_mp4: Path,
    source_mp4: Path,
    dst_mp4: Path,
    fps: float,
) -> bool:
    """Offload OpenCV Static Background Plate Lock onto `videepo-gpu-agent`. Returns True on success."""
    url = get_agent_url()
    if not url or not rendered_mp4.is_file() or not source_mp4.is_file():
        return False
    files = {
        "rendered_video": (rendered_mp4.name, rendered_mp4.read_bytes(), "video/mp4"),
        "source_video": (source_mp4.name, source_mp4.read_bytes(), "video/mp4"),
    }
    data = {"fps": str(float(fps))}
    with httpx.Client(timeout=240.0) as client:
        resp = client.post(f"{url}/media/static-bg-lock", headers=_headers(), files=files, data=data)
        resp.raise_for_status()
        dst_mp4.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst_mp4.with_suffix(".agbg.tmp.mp4")
        tmp.write_bytes(resp.content)
        tmp.replace(dst_mp4)
    return dst_mp4.is_file() and dst_mp4.stat().st_size > 1024


_REMOTE_BLENDER_CACHE: Dict[str, Any] = {"ts": 0.0, "status": None}
_REMOTE_BLENDER_TTL_SEC = 30.0


def get_remote_blender_status_sync(timeout: float = 4.0, *, force: bool = False) -> Dict[str, Any]:
    """Query `videepo-gpu-agent` `/health` for remote Headless Blender readiness (cached 30s)."""
    url = get_agent_url()
    if not url:
        return {"available": False, "configured": False, "transport": "gpu_agent"}
    now = time.monotonic()
    if (
        not force
        and _REMOTE_BLENDER_CACHE["status"] is not None
        and (now - _REMOTE_BLENDER_CACHE["ts"]) < _REMOTE_BLENDER_TTL_SEC
    ):
        return dict(_REMOTE_BLENDER_CACHE["status"])
    health = check_agent_health_sync(timeout=timeout)
    b_info = health.get("blender") if isinstance(health.get("blender"), dict) else {}
    res = {
        "available": bool(health.get("online") and b_info.get("available")),
        "configured": True,
        "online": bool(health.get("online")),
        "version": b_info.get("version"),
        "path": b_info.get("path"),
        "url": url,
        "transport": "gpu_agent",
    }
    _REMOTE_BLENDER_CACHE["ts"] = now
    _REMOTE_BLENDER_CACHE["status"] = res
    return dict(res)


def offload_blender_blocking_sync(
    spec: Dict[str, Any],
    out_dir: Path,
    timeout: float = 240.0,
) -> bool:
    """
    Offload Headless Blender Track B 3D IK + Holdout blocking to `videepo-gpu-agent` so K3s pods
    stay lean and CPU-only while Eevee Next renders on the workstation GPU at ~0.14s/frame.
    """
    from . import blender_blocking

    url = get_agent_url()
    if not url:
        return False
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(f"{url}/blender/render-blocking", headers=_headers(), json=spec)
        resp.raise_for_status()
        blender_blocking.unpack_blocking_zip(resp.content, out_dir)
    return (out_dir / "render_meta.json").is_file()


def get_remote_vision_status_sync(timeout: float = 4.0) -> Optional[Dict[str, Any]]:
    """Query `videepo-gpu-agent` `/vision/status` for remote managed Vision vLLM container state."""
    url = get_agent_url()
    if not url:
        return None
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.get(f"{url}/vision/status", headers=_headers())
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict):
                data["remote_gpu_agent"] = url
                return data
    except Exception:
        return None
    return None


def wake_remote_vision_sync(wait_sec: float = 0.0, timeout: float = 45.0) -> Optional[Dict[str, Any]]:
    """Ask `videepo-gpu-agent` to wake or start the managed Vision vLLM container on the GPU host."""
    url = get_agent_url()
    if not url:
        return None
    try:
        with httpx.Client(timeout=max(timeout, wait_sec + 15.0)) as client:
            resp = client.post(f"{url}/vision/wake", headers=_headers(), json={"wait_sec": float(wait_sec)})
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict):
                data["remote_gpu_agent"] = url
                return data
    except Exception:
        return None
    return None


def sleep_remote_vision_sync(timeout: float = 45.0) -> Optional[Dict[str, Any]]:
    """Ask `videepo-gpu-agent` to sleep/park the managed Vision vLLM container on the GPU host."""
    url = get_agent_url()
    if not url:
        return None
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(f"{url}/vision/sleep", headers=_headers())
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict):
                data["remote_gpu_agent"] = url
                return data
    except Exception:
        return None
    return None
