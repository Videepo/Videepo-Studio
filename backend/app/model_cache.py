from __future__ import annotations

import importlib.util
import shutil
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from . import config

_DOWNLOAD_LOCKS: Dict[str, threading.Lock] = {}
_LOCK_GUARD = threading.Lock()

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "dinov2_small_onnx": {
        "local_name": "dinov2_small_int8.onnx",
        "sources": [
            ("onnx-community/dinov2-small-ONNX", "onnx/model_int8.onnx"),
            ("onnx-community/dinov2-small-ONNX", "onnx/model.onnx"),
            ("sefaburak/dinov2-small-onnx", "dinov2_vits14.onnx"),
        ],
        "description": "DINOv2-Small ONNX (CPU visual identity embeddings, 384-dim, 0 VRAM)",
    },
    "transnetv2_onnx": {
        "local_name": "transnetv2.onnx",
        "sources": [
            ("elya5/transnetv2", "transnetv2.onnx"),
            ("PersaltoAI/Enrich", "transnetv2.onnx"),
        ],
        "description": "TransNetV2 ONNX (CPU neural shot boundary detector, 0 VRAM)",
    },
    "depth_anything_v2_small_onnx": {
        "local_name": "depth_anything_v2_small_int8.onnx",
        "sources": [
            ("onnx-community/depth-anything-v2-small", "onnx/model_int8.onnx"),
            ("onnx-community/depth-anything-v2-small", "onnx/model.onnx"),
        ],
        "description": "Depth Anything V2 Small ONNX (CPU temporally smoothed V2V depth control, 0 VRAM)",
    },
    "video_depth_anything_vits": {
        "local_name": "video_depth_anything_vits.pth",
        "sources": [
            ("depth-anything/Video-Depth-Anything-Small", "video_depth_anything_vits.pth"),
        ],
        "description": "Video Depth Anything Small (Apache-2.0, temporally consistent V2V disparity via GPU Docker worker)",
    },
    "rmbg_14_onnx": {
        "local_name": "rmbg_14_quantized.onnx",
        "sources": [
            ("briaai/RMBG-1.4", "onnx/model_quantized.onnx"),
            ("briaai/RMBG-1.4", "onnx/model.onnx"),
        ],
        "description": "RMBG-1.4 Quantized ONNX (CPU foreground matting for clean Source Bank cutouts, 0 VRAM)",
    },
}


def _get_lock(key: str) -> threading.Lock:
    with _LOCK_GUARD:
        if key not in _DOWNLOAD_LOCKS:
            _DOWNLOAD_LOCKS[key] = threading.Lock()
        return _DOWNLOAD_LOCKS[key]


def get_model_path(key: str) -> Path:
    spec = MODEL_SPECS[key]
    return config.MODELS_DIR / str(spec["local_name"])


def is_model_cached(key: str) -> bool:
    p = get_model_path(key)
    return p.is_file() and p.stat().st_size > 1024


def ensure_model_file(key: str, allow_download: bool = True) -> Optional[Path]:
    """
    Return path to a cached ONNX model in `config.MODELS_DIR`.
    Lazily downloads from Hugging Face on first use (atomic .tmp -> rename) unless
    `allow_download=False` or `config.VIDEEPO_OFFLINE` is set.
    Returns None cleanly if unavailable so callers can gracefully fall back.
    """
    dst = get_model_path(key)
    if dst.is_file() and dst.stat().st_size > 1024:
        return dst
    if not allow_download or config.VIDEEPO_OFFLINE:
        return None

    spec = MODEL_SPECS[key]
    lock = _get_lock(key)
    with lock:
        if dst.is_file() and dst.stat().st_size > 1024:
            return dst
        try:
            from huggingface_hub import hf_hub_download
        except Exception:
            return None

        dst.parent.mkdir(parents=True, exist_ok=True)
        for repo_id, filename in spec["sources"]:
            try:
                cached = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                )
                src = Path(cached)
                if src.is_file() and src.stat().st_size > 1024:
                    tmp = dst.with_suffix(dst.suffix + ".tmp")
                    shutil.copy2(src, tmp)
                    tmp.replace(dst)
                    return dst
            except Exception:
                continue
    return None


def _has_pkg(mod_name: str) -> bool:
    try:
        return importlib.util.find_spec(mod_name) is not None
    except Exception:
        return False


def get_wave1_capabilities() -> Dict[str, Any]:
    """Read-only status summary of Wave 1 local pure-Python / CPU-ONNX capabilities."""
    has_ort = _has_pkg("onnxruntime")
    has_hdbscan = _has_pkg("fast_hdbscan") or _has_pkg("sklearn")
    has_whisper = _has_pkg("faster_whisper")
    dino_cached = is_model_cached("dinov2_small_onnx")
    transnet_cached = is_model_cached("transnetv2_onnx")
    return {
        "models_dir": str(config.MODELS_DIR),
        "offline_mode": bool(config.VIDEEPO_OFFLINE),
        "color_matcher": {
            "available": True,
            "methods": ["mkl", "hm-mvgd-hm", "reinhard"],
            "default": config.DEFAULT_COLOR_MATCH_METHOD,
        },
        "dinov2_onnx": {
            "runtime_available": has_ort,
            "model_cached": dino_cached,
            "model_path": str(get_model_path("dinov2_small_onnx")),
            "hdbscan_available": has_hdbscan,
        },
        "transnetv2_onnx": {
            "runtime_available": has_ort,
            "model_cached": transnet_cached,
            "model_path": str(get_model_path("transnetv2_onnx")),
        },
        "timeline_export": {
            "available": True,
            "formats": ["otio", "fcpxml", "edl"],
        },
        "faster_whisper": {
            "available": has_whisper,
            "default_model": config.DEFAULT_WHISPER_MODEL,
            "device": config.DEFAULT_WHISPER_DEVICE,
            "compute_type": config.DEFAULT_WHISPER_COMPUTE_TYPE,
        },
    }


def get_wave2_capabilities(comfy_nodes: Optional[set[str]] = None) -> Dict[str, Any]:
    """Read-only status summary of Wave 2 + Pilot 1 + Open-Creator capabilities."""
    from . import control_maps, creator_quality, lora_trainer, som_detector

    nodes = comfy_nodes or set()
    has_ort = _has_pkg("onnxruntime")
    has_pyiqa = _has_pkg("pyiqa")
    depth_cached = is_model_cached("depth_anything_v2_small_onnx")
    vda_caps = control_maps.get_vda_capabilities()
    avail_modes = ["canny", "depth", "canny_depth"] if has_ort else ["canny"]
    if vda_caps.get("available"):
        avail_modes.extend(["vda_depth", "vda_canny_depth"])
    return {
        "depth_anything_v2_onnx": {
            "runtime_available": has_ort,
            "model_cached": depth_cached,
            "model_path": str(get_model_path("depth_anything_v2_small_onnx")),
            "control_modes": avail_modes,
            "default_control_mode": config.DEFAULT_CONTROL_MODE,
        },
        "video_depth_anything": vda_caps,
        "comfy_core_upgrades": {
            "nag_guidance": "NAGuidance" in nodes,
            "ltx_context_windows": "LTXVContextWindows" in nodes,
            "wan_context_windows": "WanContextWindowsManual" in nodes,
            "normalize_latent_start": "NormalizeVideoLatentStart" in nodes,
        },
        "dojo_perceptual_qa": {
            "optical_flow_warp": True,
            "ssim": True,
            "pyiqa_available": has_pyiqa,
            "auto_prune_supported": True,
        },
        "open_creator_upgrades": creator_quality.probe_open_creator_comfy_nodes(nodes),
        "som_detector": som_detector.get_som_detector_status(),
        "source_cutout": {
            "runtime_available": has_ort,
            "model_cached": is_model_cached("rmbg_14_onnx"),
            "model_path": str(get_model_path("rmbg_14_onnx")),
            "device": "cpu (0 VRAM)",
        },
        "lora_trainers": lora_trainer.get_trainer_status(),
    }
