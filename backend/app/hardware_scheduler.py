from __future__ import annotations

import subprocess
from typing import Any, Dict, List, Optional, Tuple

from . import db

# Wave phase order for 12-48 GB GPUs so models load once per phase instead of thrashing per chunk
JOB_WAVE_PHASE_ORDER: Dict[str, int] = {
    "split": 0,
    "transcribe": 0,
    "astra": 0,
    "vision_wave": 1,
    "analyze": 1,
    "locate_boxes": 1,
    "scout_shots": 1,
    "keyframe": 2,
    "sheet_studio": 2,
    "video": 3,
    "local_vfx": 3,
    "vfx_restyle": 3,
    "autopilot": 3,
    "dojo": 3,
    "merge": 4,
    "train_lora": 5,
}


def probe_local_nvidia_gpu_sync() -> Tuple[Optional[str], float]:
    """Fallback `nvidia-smi` probe when ComfyUI container is offline or sleeping."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 2:
                mib = float(parts[1])
                return parts[0], round(mib / 1024.0, 1)
    except Exception:
        pass
    return None, 0.0


def classify_hardware_tier(
    vram_total_gb: float,
    *,
    gpu_name: Optional[str] = None,
    tier_override: str = "auto",
    wave_batching_pref: str = "auto",
) -> Dict[str, Any]:
    """
    Classify local hardware into Tier S / A / B / C and select the optimal model residency
    and wave-batching strategy:
      - `tier_s` (>= 60 GB): Dual-Warm Residency (`FLUX.2` + `LTX-2.3` warm together)
      - `tier_a` (20-59 GB): Wave-Batched Phase Execution (All Vision -> All KF -> All Video)
      - `tier_b` (8-19 GB):  Wave-Batched + Quantized Offload (FP8/GGUF + Tiled VAE + aggressive VLM sleep)
      - `tier_c` (< 8 GB / 0 GB): Zero-GPU External Provider Mode + Local CPU Flow-VFX ($0 cloud video!)
    """
    ov = (tier_override or "auto").strip().lower()
    if ov in ("tier_s", "tier_a", "tier_b", "tier_c"):
        tier = ov
    elif vram_total_gb >= 60.0:
        tier = "tier_s"
    elif vram_total_gb >= 20.0:
        tier = "tier_a"
    elif vram_total_gb >= 8.0:
        tier = "tier_b"
    else:
        tier = "tier_c"

    wb_pref = (wave_batching_pref or "auto").strip().lower()
    if wb_pref == "on":
        wave_batched = True
    elif wb_pref == "off":
        wave_batched = False
    else:
        wave_batched = tier in ("tier_a", "tier_b")

    specs = {
        "tier_s": {
            "label": "Tier S · Workstation (64–96+ GB)",
            "strategy": "dual_warm_residency",
            "keep_flux_ltx_warm": True,
            "keep_vision_warm_with_flux": True,
            "recommended_quantization": "FP8 / NVFP4 Native",
            "summary": "FLUX.2 + LTX-2.3 stay co-resident in VRAM; Qwen3-VL coexists with FLUX.2.",
        },
        "tier_a": {
            "label": "Tier A · Enthusiast (24–48 GB)",
            "strategy": "wave_batched_phases",
            "keep_flux_ltx_warm": False,
            "keep_vision_warm_with_flux": False,
            "recommended_quantization": "FP8",
            "summary": "Wave-Batched Phase Execution runs all Vision -> all Keyframes -> all Videos to cut model-swap overhead by 95%.",
        },
        "tier_b": {
            "label": "Tier B · Consumer GPU (10–16 GB)",
            "strategy": "wave_batched_quantized_offload",
            "keep_flux_ltx_warm": False,
            "keep_vision_warm_with_flux": False,
            "recommended_quantization": "FP8 / GGUF Q4_K_M + Tiled VAE",
            "summary": "Wave-Batched Phase Execution + immediate VLM unload & single-model VRAM exclusivity.",
        },
        "tier_c": {
            "label": "Tier C · Zero-GPU / Laptop (0 GB Local VRAM)",
            "strategy": "cloud_slots_plus_cpu_flow_vfx",
            "keep_flux_ltx_warm": False,
            "keep_vision_warm_with_flux": False,
            "recommended_quantization": "Cloud Serverless / Remote RunPod + CPU Flow-VFX",
            "summary": "Routes heavy diffusion slots to fal.ai / Replicate / WaveSpeedAI / Nano Banana / Remote ComfyUI while running Flow-VFX & Intro/Credits editing locally on CPU.",
        },
    }[tier]

    return {
        "tier": tier,
        "tier_override": ov,
        "detected_gpu_name": gpu_name or ("No Local NVIDIA GPU Detected" if vram_total_gb < 1.0 else "Local GPU"),
        "detected_vram_gb": round(float(vram_total_gb), 1),
        "wave_batched_enabled": wave_batched,
        **specs,
    }


def select_next_wave_batched_job_id(
    conn,
    *,
    warm_model_id: Optional[str] = None,
    vision_currently_awake: bool = False,
) -> Optional[str]:
    """
    Inspect all `status = 'queued'` jobs whose dependencies are satisfied, and select the
    next job ID that minimizes GPU model unloads/reloads:
      1) If a specific model (`flux2_dev`, `ltx23`, `wan22_vace`, `qwen_edit_2511`) is already warm
         in ComfyUI VRAM, drain remaining queued jobs for that exact `model_id` first!
      2) If vLLM Vision is currently awake, drain remaining Vision jobs (`analyze`, `locate_boxes`, `scout_shots`) first!
      3) Otherwise advance strictly by Wave Phase (`0: Split/Transcribe` -> `1: Vision` -> `2: Keyframes/Sheets` -> `3: Video` -> `4: Merge` -> `5: Idle LoRA`).
    """
    rows = [
        dict(r)
        for r in conn.execute(
            "SELECT id, job_type, model_id, chunk_index, payload_json, created_at FROM jobs WHERE status = 'queued' ORDER BY created_at ASC"
        ).fetchall()
    ]
    if not rows:
        return None

    # Filter out jobs waiting on an incomplete `depends_on_job_id`
    queued_ids = {r["id"] for r in rows}
    ready: List[Dict[str, Any]] = []
    for r in rows:
        payload = db.parse_json_col(r.get("payload_json"), {})
        dep_id = payload.get("depends_on_job_id")
        if dep_id and dep_id in queued_ids:
            # Dependency hasn't run yet!
            continue
        ready.append(r)

    if not ready:
        return rows[0]["id"]

    if vision_currently_awake:
        vis_jobs = [r for r in ready if JOB_WAVE_PHASE_ORDER.get(r["job_type"], 3) == 1]
        if vis_jobs:
            return vis_jobs[0]["id"]

    if warm_model_id:
        same_model = [
            r
            for r in ready
            if (r.get("model_id") or "") == warm_model_id
            and r["job_type"] in ("keyframe", "sheet_studio", "video")
        ]
        if same_model:
            return same_model[0]["id"]

    ready.sort(
        key=lambda r: (
            JOB_WAVE_PHASE_ORDER.get(str(r["job_type"]), 3),
            str(r.get("model_id") or ""),
            int(r["chunk_index"]) if r.get("chunk_index") is not None else 0,
            str(r["created_at"]),
        )
    )
    return ready[0]["id"]
