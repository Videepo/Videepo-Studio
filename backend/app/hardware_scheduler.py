from __future__ import annotations

import asyncio
import subprocess
from typing import Any, Dict, List, Optional, Set, Tuple

from . import config, db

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


def probe_local_nvidia_gpu_details_sync() -> Dict[str, Any]:
    """Query local NVIDIA GPU name, total VRAM (GiB), and CUDA compute capability via nvidia-smi."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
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
                cc: Optional[float] = None
                if len(parts) >= 3:
                    try:
                        cc = float(parts[2])
                    except ValueError:
                        cc = None
                return {"name": parts[0], "vram_gb": round(mib / 1024.0, 1), "compute_cap": cc}
    except Exception:
        pass
    return {"name": None, "vram_gb": 0.0, "compute_cap": None}


def probe_local_nvidia_gpu_sync() -> Tuple[Optional[str], float]:
    """Fallback `nvidia-smi` probe when ComfyUI container is offline or sleeping."""
    det = probe_local_nvidia_gpu_details_sync()
    return det["name"], float(det["vram_gb"])


def classify_hardware_tier(
    vram_total_gb: float,
    *,
    gpu_name: Optional[str] = None,
    compute_cap: Optional[float] = None,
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
            "recommended_image_model": "flux2_dev",
            "recommended_ltx_stage1_mode": "dev",
            "recommended_vision_concurrency": 3,
            "summary": "FLUX.2 + LTX-2.3 stay co-resident in VRAM; Qwen3-VL coexists with FLUX.2.",
        },
        "tier_a": {
            "label": "Tier A · Enthusiast (24–48 GB)",
            "strategy": "wave_batched_phases",
            "keep_flux_ltx_warm": False,
            "keep_vision_warm_with_flux": False,
            "recommended_quantization": "FP8",
            "recommended_image_model": "flux2_dev",
            "recommended_ltx_stage1_mode": "dev",
            "recommended_vision_concurrency": 2,
            "summary": "Wave-Batched Phase Execution runs all Vision -> all Keyframes -> all Videos to cut model-swap overhead by 95%.",
        },
        "tier_b": {
            "label": "Tier B · Consumer GPU (10–16 GB)",
            "strategy": "wave_batched_quantized_offload",
            "keep_flux_ltx_warm": False,
            "keep_vision_warm_with_flux": False,
            "recommended_quantization": "GGUF (FLUX.2 Klein 9B + LTX-2.3 Q3/Q4 Distilled) + Tiled VAE",
            "recommended_image_model": "flux2_klein_9b",
            "recommended_ltx_stage1_mode": "distilled",
            "recommended_vision_concurrency": 1,
            "summary": "Single-lane Wave-Batched GGUF execution with FLUX.2 Klein 9B 4-step keyframes, LTX-2.3 Distilled 2-stage HD, Tiled VAE, and immediate Ollama VRAM unload.",
        },
        "tier_c": {
            "label": "Tier C · Zero-GPU / Laptop (0 GB Local VRAM)",
            "strategy": "cloud_slots_plus_cpu_flow_vfx",
            "keep_flux_ltx_warm": False,
            "keep_vision_warm_with_flux": False,
            "recommended_quantization": "Cloud Serverless / Remote RunPod + CPU Flow-VFX",
            "recommended_image_model": "flux2_klein_9b",
            "recommended_ltx_stage1_mode": "distilled",
            "recommended_vision_concurrency": 1,
            "summary": "Routes heavy diffusion slots to fal.ai / Replicate / WaveSpeedAI / Nano Banana / Remote ComfyUI while running Flow-VFX & Intro/Credits editing locally on CPU.",
        },
    }[tier]

    return {
        "tier": tier,
        "tier_override": ov,
        "detected_gpu_name": gpu_name or ("No Local NVIDIA GPU Detected" if vram_total_gb < 1.0 else "Local GPU"),
        "detected_vram_gb": round(float(vram_total_gb), 1),
        "detected_compute_cap": compute_cap,
        "blackwell_nvfp4_supported": bool(compute_cap is not None and compute_cap >= 10.0),
        "wave_batched_enabled": wave_batched,
        **specs,
    }


def build_harness_profile(
    hw_tier: Dict[str, Any],
    *,
    strict_local_only: bool = False,
    frontier_image_available: bool = False,
    frontier_vision_available: bool = False,
    vision_provider: str = "unknown",
    vision_online: bool = False,
    minimax_h3_available: bool = False,
    tier_b_models: Optional[Dict[str, Any]] = None,
    avail_models: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    """
    Build the first-run optimized autonomous harness profile for the detected environment.
    Automatically adapts keyframe/video engines, Character Sheet Studio settings, QA mode,
    batch sizes, and GPU VRAM handoff across Tier S / A / B / C and across BOTH
    Ollama and vLLM Vision backends.
    """
    tier = str(hw_tier.get("tier") or "tier_b").lower()
    vram_gb = float(hw_tier.get("detected_vram_gb") or 0.0)
    provider = str(vision_provider or "unknown").lower()
    if provider not in ("ollama", "vllm", "openai_compat", "offline", "unknown"):
        provider = "unknown"

    allow_frontier_img = (not strict_local_only) and bool(frontier_image_available)
    allow_frontier_vis = (not strict_local_only) and bool(frontier_vision_available)
    allow_frontier = bool(allow_frontier_img or allow_frontier_vis)

    tbm = tier_b_models or {}
    klein_avail = bool((tbm.get("flux2_klein_9b") or {}).get("available"))
    has_flux2_dev_fp8 = bool((tbm.get("flux2_dev") or {}).get("available"))
    if not has_flux2_dev_fp8 and avail_models:
        all_unets = [
            str(x).lower()
            for x in (
                list(avail_models.get("diffusion_models") or [])
                + list(avail_models.get("unet") or [])
                + list(avail_models.get("checkpoints") or [])
            )
        ]
        has_flux2_dev_fp8 = any("flux2_dev" in m or "flux2-dev" in m for m in all_unets)

    prefer_klein_local = bool(
        (tier == "tier_b" and (klein_avail or not has_flux2_dev_fp8))
        or (klein_avail and not has_flux2_dev_fp8)
    )
    sheet_local_view_model = "flux2_klein_9b" if prefer_klein_local else "flux2_dev"

    # Keyframe engine selection
    if tier == "tier_c" and allow_frontier_img:
        default_keyframe_model = "frontier_nano_banana"
    elif tier == "tier_s" and allow_frontier_img:
        default_keyframe_model = "frontier_nano_banana"
    elif prefer_klein_local:
        default_keyframe_model = "flux2_klein_9b"
    else:
        default_keyframe_model = "flux2_dev"

    # Video engine selection
    if tier == "tier_s" and minimax_h3_available:
        default_video_model = "minimax_h3"
    else:
        default_video_model = "ltx23"

    ltx_stage1_mode = str(hw_tier.get("recommended_ltx_stage1_mode") or ("distilled" if tier in ("tier_b", "tier_c") else "dev"))

    # Visual QA mode & Frontier call cap
    if not allow_frontier_vis:
        qa_mode = "local_only"
        frontier_call_cap = 0
    elif tier == "tier_c" and not vision_online:
        qa_mode = "frontier_only"
        frontier_call_cap = 25
    else:
        qa_mode = "hybrid"
        frontier_call_cap = 25 if tier in ("tier_s", "tier_c") else 15

    # Character Style Sheet settings per tier
    if tier == "tier_b":
        sheet_target_angles = ["front", "three_quarter", "side"]
        sheet_candidates_per_angle = 1
        sheet_max_local_iterations = 2
        wave_a_batch_size = 4
        wave_b_batch_size = 2
        qa_sample_per_batch = 2
    elif tier == "tier_a":
        sheet_target_angles = ["front", "three_quarter", "side", "back", "closeup"]
        sheet_candidates_per_angle = 2
        sheet_max_local_iterations = 2
        wave_a_batch_size = 8
        wave_b_batch_size = 4
        qa_sample_per_batch = 3
    elif tier == "tier_c":
        sheet_target_angles = ["front", "three_quarter", "side", "back", "closeup"]
        sheet_candidates_per_angle = 1
        sheet_max_local_iterations = 1
        wave_a_batch_size = 6
        wave_b_batch_size = 3
        qa_sample_per_batch = 3
    else:  # tier_s
        sheet_target_angles = ["front", "three_quarter", "side", "back", "closeup"]
        sheet_candidates_per_angle = 2
        sheet_max_local_iterations = 2
        wave_a_batch_size = 15
        wave_b_batch_size = 6
        qa_sample_per_batch = 3

    exclusive_gpu_handoff = bool(
        tier in ("tier_a", "tier_b")
        or not bool(hw_tier.get("keep_vision_warm_with_flux", False))
        or (vram_gb > 0.0 and vram_gb < 24.0)
    )
    vision_concurrency = 1 if (provider == "ollama" or tier == "tier_b") else int(hw_tier.get("recommended_vision_concurrency") or 2)

    mode_suffix = "cloud" if tier == "tier_c" else ("local" if not allow_frontier else ("frontier" if tier == "tier_s" else "hybrid"))
    profile_id = f"{tier}_{mode_suffix}"
    prov_label = {"ollama": "Ollama", "vllm": "vLLM", "openai_compat": "OpenAI-Compat", "offline": "Vision Offline"}.get(provider, "Auto VLM")
    label = (
        f"{tier.upper().replace('_', ' ')} · {mode_suffix.title()} "
        f"({prov_label} + {default_keyframe_model} + {default_video_model})"
    )
    rationale = (
        f"Auto-selected {profile_id} for {hw_tier.get('detected_gpu_name') or tier} "
        f"({vram_gb:.1f} GB VRAM, Vision={prov_label}, Frontier={'ON' if allow_frontier else 'OFF'}): "
        f"keyframes={default_keyframe_model}, video={default_video_model}"
        + (f" ({ltx_stage1_mode})" if default_video_model == "ltx23" else "")
        + f", QA={qa_mode}, sheet angles={len(sheet_target_angles)}."
    )

    return {
        "profile_id": profile_id,
        "label": label,
        "rationale": rationale,
        "tier": tier,
        "detected_gpu_name": hw_tier.get("detected_gpu_name"),
        "detected_vram_gb": vram_gb,
        "vision_provider": provider,
        "vision_online": bool(vision_online),
        "strict_local_only": bool(strict_local_only),
        "allow_frontier": allow_frontier,
        "allow_frontier_sheets": allow_frontier_img,
        "default_keyframe_model": default_keyframe_model,
        "default_video_model": default_video_model,
        "ltx_stage1_mode": ltx_stage1_mode,
        "qa_mode": qa_mode,
        "frontier_call_cap": frontier_call_cap,
        "sheet_local_view_model": sheet_local_view_model,
        "sheet_target_angles": sheet_target_angles,
        "sheet_candidates_per_angle": sheet_candidates_per_angle,
        "sheet_max_local_iterations": sheet_max_local_iterations,
        "sheet_pass_threshold": 7.8,
        "wave_a_batch_size": wave_a_batch_size,
        "wave_b_batch_size": wave_b_batch_size,
        "qa_sample_per_batch": qa_sample_per_batch,
        "exclusive_gpu_handoff": exclusive_gpu_handoff,
        "vision_concurrency": vision_concurrency,
        "minimax_h3_available": bool(minimax_h3_available),
    }


async def resolve_environment_harness_profile(
    *,
    comfy_url: str = "",
    vision_url: str = "",
    vision_model: str = "",
    comfy_info: Optional[Dict[str, Any]] = None,
    vision_info: Optional[Dict[str, Any]] = None,
    avail_models: Optional[Dict[str, List[str]]] = None,
    comfy_nodes: Optional[Set[str]] = None,
    hw_tier: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Live first-run environment detector: probes GPU tier, installed ComfyUI models/nodes,
    active Vision runtime (Ollama OR vLLM), and Frontier availability to return the
    optimized harness profile for this host. Reuses pre-fetched health dicts when provided.
    """
    from . import frontier, workflows
    from .comfy_client import ComfyClient
    from .vision import VisionClient

    eff_comfy_url = comfy_url or config.DEFAULT_COMFY_URL
    eff_vision_url = vision_url or config.DEFAULT_VISION_URL
    eff_vision_model = vision_model or config.DEFAULT_VISION_MODEL

    c_info = dict(comfy_info or {})
    c_nodes: Set[str] = set(comfy_nodes or set())
    c_models: Dict[str, List[str]] = dict(avail_models or {})

    if not c_info and eff_comfy_url:
        try:
            client = ComfyClient(eff_comfy_url)
            stats = await client.check_health()
            devs = stats.get("devices") or []
            gpu = devs[0] if devs else {}
            c_info = {
                "online": True,
                "gpu_name": gpu.get("name"),
                "vram_total_gb": round(float(gpu.get("vram_total", 0)) / (1024**3), 1) if gpu else 0.0,
            }
            if not c_nodes:
                c_nodes = await client.get_available_nodes()
            if not c_models:
                _m = client.get_available_models()
                if asyncio.iscoroutine(_m):
                    _m = await _m
                if isinstance(_m, dict):
                    c_models = _m
        except Exception:
            c_info = {"online": False}

    v_info = dict(vision_info or {})
    if not v_info and eff_vision_url:
        try:
            v_info = await VisionClient(eff_vision_url, eff_vision_model).check_health()
        except Exception:
            v_info = {"online": False, "provider": "offline"}

    f_cfg = frontier.get_frontier_settings()
    strict_local = bool(f_cfg.get("strict_local_only"))
    hw_cfg = f_cfg.get("hardware") or {}

    if hw_tier is None:
        det_vram = float(c_info.get("vram_total_gb") or 0.0)
        det_gpu_name = c_info.get("gpu_name")
        smi = await asyncio.to_thread(probe_local_nvidia_gpu_details_sync)
        det_cc = smi.get("compute_cap")
        if det_vram <= 0.0:
            det_vram = float(smi.get("vram_gb") or 0.0)
            det_gpu_name = det_gpu_name or smi.get("name")
        hw_tier = classify_hardware_tier(
            det_vram,
            gpu_name=det_gpu_name,
            compute_cap=det_cc,
            tier_override=str(hw_cfg.get("tier_override") or "auto"),
            wave_batching_pref=str(hw_cfg.get("wave_batching") or "auto"),
        )

    det_vram_f = float(hw_tier.get("detected_vram_gb") or 0.0)
    det_cc_f = hw_tier.get("detected_compute_cap")
    h3_nodes = ("MiniMaxH3ReferenceToVideo" in c_nodes and "MiniMaxH3AddGuide" in c_nodes)
    h3_available = bool(
        h3_nodes
        and det_vram_f >= 48.0
        and (det_cc_f is None or float(det_cc_f) >= 10.0)
    )

    tier_b_models = workflows.resolve_tier_b_model_plan(c_models) if c_models else {}
    fr_img = bool(frontier.resolve_capability_provider("image_edit").get("available")) if not strict_local else False
    fr_vis = bool(frontier.resolve_capability_provider("vision_judge").get("available")) if not strict_local else False
    v_prov = str(v_info.get("provider") or ("offline" if not v_info.get("online") else "vllm"))

    return build_harness_profile(
        hw_tier,
        strict_local_only=strict_local,
        frontier_image_available=fr_img,
        frontier_vision_available=fr_vis,
        vision_provider=v_prov,
        vision_online=bool(v_info.get("online")),
        minimax_h3_available=h3_available,
        tier_b_models=tier_b_models,
        avail_models=c_models,
    )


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
