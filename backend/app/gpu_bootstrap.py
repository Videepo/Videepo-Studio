"""
Cross-Platform Tier-Aware GPU Bootstrap, Model Manifest, Portable Blender Installer & Doctor Engine.

Single source of truth powering:
  1. `python -m app.doctor` CLI (diagnostics, `--setup` launcher/env generation, `--download-models`, `--install-blender`)
  2. `scripts/setup-videepo.ps1` (Windows) & `scripts/setup-videepo.sh` (Linux)
  3. `GET /api/v1/system/doctor` & Studio Settings -> GPU Doctor UI tab

Empirically calibrated across all 4 Videepo hardware tiers:
  - Tier S (64-96+ GB): Dual-warm residency, FP8/NVFP4 native, MiniMax H3 + vLLM Qwen3-VL 32B
  - Tier A (24-48 GB):  Wave-batched FP8 (FLUX.2 [dev] + LTX-2.3 + Ollama/vLLM Vision)
  - Tier B (10-16 GB):  Wave-batched GGUF (`--reserve-vram 2.5 --disable-cuda-malloc`, FLUX.2 Klein 9B,
                        LTX-2.3 Q3_K_M + Tiled VAE, Qwen-Image-Edit Q3_K_M, Ollama qwen3-vl:8b)
  - Tier C (0 GB):      Cloud slots + local CPU Flow-VFX / NLE
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import httpx

from . import blender_blocking, config, gpu_agent_client, hardware_scheduler, media, pose_router, workflows


BLENDER_432_ARTIFACTS: Dict[str, Dict[str, Any]] = {
    "windows": {
        "version": "4.3.2",
        "filename": "blender-4.3.2-windows-x64.zip",
        "folder_name": "blender-4.3.2-windows-x64",
        "binary_rel": "blender.exe",
        "sha256": "933a62a770c941e316535f893629ff106ddd2aa5a956f0081ec557439073d4f6",
        "size_mb": 340,
        "mirrors": [
            "https://mirrors.ocf.berkeley.edu/blender/release/Blender4.3/blender-4.3.2-windows-x64.zip",
            "https://ftp.nluug.nl/pub/graphics/blender/release/Blender4.3/blender-4.3.2-windows-x64.zip",
            "https://download.blender.org/release/Blender4.3/blender-4.3.2-windows-x64.zip",
        ],
    },
    "linux": {
        "version": "4.3.2",
        "filename": "blender-4.3.2-linux-x64.tar.xz",
        "folder_name": "blender-4.3.2-linux-x64",
        "binary_rel": "blender",
        "sha256": "4da1c956673c0485e63054e563ee69198cc8f80d8157dd7592dffc8a6a5592e6",
        "size_mb": 355,
        "mirrors": [
            "https://mirrors.ocf.berkeley.edu/blender/release/Blender4.3/blender-4.3.2-linux-x64.tar.xz",
            "https://ftp.nluug.nl/pub/graphics/blender/release/Blender4.3/blender-4.3.2-linux-x64.tar.xz",
            "https://download.blender.org/release/Blender4.3/blender-4.3.2-linux-x64.tar.xz",
        ],
    },
}


CUSTOM_NODES_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "comfyui_gguf",
        "name": "ComfyUI-GGUF",
        "node_class": "UnetLoaderGGUF",
        "repo_url": "https://github.com/city96/ComfyUI-GGUF.git",
        "required_tiers": ["tier_b"],
        "optional_tiers": ["tier_a"],
        "purpose": "Loads Q3_K_M / Q6_K quantized GGUF diffusion UNets inside 12 GB VRAM.",
    },
    {
        "id": "comfyui_vhs",
        "name": "ComfyUI-VideoHelperSuite",
        "node_class": "VHS_VideoCombine",
        "repo_url": "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git",
        "required_tiers": [],
        "optional_tiers": ["tier_b", "tier_a", "tier_s"],
        "purpose": "Video frame utilities & optional helper nodes.",
    },
    {
        "id": "comfyui_sam3",
        "name": "ComfyUI-SAM3 (Segment Anything 3.1)",
        "node_class": "SAM3_VideoTrack",
        "repo_url": "https://github.com/PozzettiAndrea/ComfyUI-SAM3.git",
        "required_tiers": [],
        "optional_tiers": ["tier_b", "tier_a", "tier_s"],
        "purpose": "Open-vocabulary video tracking for G2+ transparent WebM Alpha & sam3_replace.",
    },
    {
        "id": "comfyui_sdpose",
        "name": "ComfyUI-SDPose-OOD",
        "node_class": "SDPoseKeypointExtractor",
        "repo_url": "https://github.com/TJU-IDVLab/SDPose-OOD.git",
        "required_tiers": [],
        "optional_tiers": ["tier_b", "tier_a", "tier_s"],
        "purpose": "134-keypoint pose extraction on cartoons, anime, and stylized characters.",
    },
]


MODEL_MANIFEST_CATALOG: Dict[str, List[Dict[str, Any]]] = {
    "tier_b": [
        {
            "id": "flux2_klein_9b_gguf",
            "label": "FLUX.2 Klein 9B (Q6_K GGUF)",
            "role": "keyframe",
            "subfolder": "unet",
            "filename": workflows.FLUX2_KLEIN_9B_GGUF,
            "match_tokens": ["flux-2-klein-9b", "flux2-klein-9b", "klein-9b"],
            "bucket": "gguf_unets",
            "size_gb": 7.6,
            "required": True,
            "license_family": "FLUX.2 Klein Non-Commercial / Open Weights",
            "hf_repo": "unsloth/FLUX.2-klein-9B-GGUF",
            "hf_file": "flux-2-klein-9b-Q6_K.gguf",
        },
        {
            "id": "flux2_klein_clip",
            "label": "Qwen3 8B Text Encoder (FP8)",
            "role": "keyframe_clip",
            "subfolder": "text_encoders",
            "filename": workflows.FLUX2_KLEIN_9B_CLIP,
            "match_tokens": ["qwen_3_8b", "qwen3_8b"],
            "bucket": "text_encoders",
            "size_gb": 8.2,
            "required": True,
            "license_family": "Apache-2.0",
            "hf_repo": "Comfy-Org/flux2-klein-9b",
            "hf_file": "split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors",
        },
        {
            "id": "flux2_vae",
            "label": "FLUX.2 VAE",
            "role": "keyframe_vae",
            "subfolder": "vae",
            "filename": workflows.FLUX2_VAE,
            "match_tokens": ["flux2-vae", "flux2_vae"],
            "bucket": "vaes",
            "size_gb": 0.3,
            "required": True,
            "license_family": "FLUX.2 Open Weights",
            "hf_repo": "Comfy-Org/flux2-dev",
            "hf_file": "split_files/vae/flux2-vae.safetensors",
        },
        {
            "id": "ltx23_gguf",
            "label": "LTX-2.3 22B Video (Q3_K_M GGUF)",
            "role": "video",
            "subfolder": "unet",
            "filename": workflows.LTX23_GGUF,
            "match_tokens": ["ltx-2.3-22b", "ltx2.3-22b"],
            "bucket": "gguf_unets",
            "size_gb": 10.0,
            "required": True,
            "license_family": "Lightricks LTX Open Weights",
            "hf_repo": "unsloth/LTX-2.3-GGUF",
            "hf_file": "ltx-2.3-22b-dev-Q3_K_M.gguf",
        },
        {
            "id": "ltx23_text_enc",
            "label": "Gemma 3 12B Text Encoder (FP8)",
            "role": "video_clip",
            "subfolder": "text_encoders",
            "filename": workflows.LTX23_TEXT_ENC,
            "match_tokens": ["gemma_3_12b", "gemma-3-12b"],
            "bucket": "text_encoders",
            "size_gb": 12.0,
            "required": True,
            "license_family": "Gemma Terms of Use",
            "hf_repo": "Comfy-Org/ltx-2",
            "hf_file": "split_files/text_encoders/gemma_3_12B_it_fp8_scaled.safetensors",
        },
        {
            "id": "ltx23_connectors",
            "label": "LTX-2.3 Embeddings Connectors",
            "role": "video_clip",
            "subfolder": "text_encoders",
            "filename": workflows.LTX23_CONNECTORS,
            "match_tokens": ["embeddings_connectors"],
            "bucket": "text_encoders",
            "size_gb": 1.0,
            "required": True,
            "license_family": "Lightricks LTX Open Weights",
            "hf_repo": "Lightricks/LTX-2.3",
            "hf_file": "ltx-2.3-22b-dev_embeddings_connectors.safetensors",
        },
        {
            "id": "ltx23_vvae",
            "label": "LTX-2.3 Video VAE",
            "role": "video_vae",
            "subfolder": "vae",
            "filename": workflows.LTX23_VIDEO_VAE,
            "match_tokens": ["ltx-2.3-22b-dev_video_vae", "ltx23_video_vae"],
            "bucket": "vaes",
            "size_gb": 1.3,
            "required": True,
            "license_family": "Lightricks LTX Open Weights",
            "hf_repo": "Lightricks/LTX-2.3",
            "hf_file": "ltx-2.3-22b-dev_video_vae.safetensors",
        },
        {
            "id": "ltx23_avae",
            "label": "LTX-2.3 Audio VAE",
            "role": "audio_vae",
            "subfolder": "vae",
            "filename": workflows.LTX23_AUDIO_VAE,
            "match_tokens": ["ltx-2.3-22b-dev_audio_vae", "ltx23_audio_vae"],
            "bucket": "vaes",
            "size_gb": 0.2,
            "required": True,
            "license_family": "Lightricks LTX Open Weights",
            "hf_repo": "Lightricks/LTX-2.3",
            "hf_file": "ltx-2.3-22b-dev_audio_vae.safetensors",
        },
        {
            "id": "qwen_edit_gguf",
            "label": "Qwen-Image-Edit-2511 (Q3_K_M GGUF)",
            "role": "clean_plate_anchor",
            "subfolder": "unet",
            "filename": workflows.QWEN_GGUF,
            "match_tokens": ["qwen-image-edit-2511", "qwen_image_edit_2511"],
            "bucket": "gguf_unets",
            "size_gb": 9.2,
            "required": False,
            "license_family": "Apache-2.0",
            "hf_repo": "unsloth/Qwen-Image-Edit-2511-GGUF",
            "hf_file": "qwen-image-edit-2511-Q3_K_M.gguf",
        },
        {
            "id": "sam3_multiplex",
            "label": "SAM 3.1 Multiplex Video Matting (FP16)",
            "role": "layering_mask",
            "subfolder": "checkpoints",
            "filename": "sam3.1_multiplex_fp16.safetensors",
            "match_tokens": ["sam3", "sam_3"],
            "bucket": "checkpoints",
            "size_gb": 1.6,
            "required": False,
            "license_family": "Apache-2.0",
            "hf_repo": "facebook/sam3",
            "hf_file": "sam3.1_multiplex_fp16.safetensors",
        },
    ],
    "tier_a": [
        {
            "id": "flux2_dev_fp8",
            "label": "FLUX.2 [dev] (FP8 Mixed)",
            "role": "keyframe",
            "subfolder": "diffusion_models",
            "filename": workflows.FLUX2_UNET,
            "match_tokens": ["flux2_dev", "flux2-dev"],
            "bucket": "diffusion_models",
            "size_gb": 33.0,
            "required": True,
            "license_family": "FLUX.2 [dev] Non-Commercial",
            "hf_repo": "Comfy-Org/flux2-dev",
            "hf_file": "split_files/diffusion_models/flux2_dev_fp8mixed.safetensors",
        },
        {
            "id": "flux2_vae",
            "label": "FLUX.2 VAE",
            "role": "keyframe_vae",
            "subfolder": "vae",
            "filename": workflows.FLUX2_VAE,
            "match_tokens": ["flux2-vae", "flux2_vae"],
            "bucket": "vaes",
            "size_gb": 0.3,
            "required": True,
            "license_family": "FLUX.2 Open Weights",
            "hf_repo": "Comfy-Org/flux2-dev",
            "hf_file": "split_files/vae/flux2-vae.safetensors",
        },
        {
            "id": "ltx23_fp8",
            "label": "LTX-2.3 22B (FP8 Checkpoint)",
            "role": "video",
            "subfolder": "checkpoints",
            "filename": workflows.LTX23_CKPT,
            "match_tokens": ["ltx-2.3-22b"],
            "bucket": "checkpoints",
            "size_gb": 27.1,
            "required": True,
            "license_family": "Lightricks LTX Open Weights",
            "hf_repo": "Lightricks/LTX-2.3",
            "hf_file": "ltx-2.3-22b-dev-fp8.safetensors",
        },
        {
            "id": "qwen_edit_fp8",
            "label": "Qwen-Image-Edit-2511 (FP8)",
            "role": "clean_plate_anchor",
            "subfolder": "diffusion_models",
            "filename": workflows.QWEN_UNET,
            "match_tokens": ["qwen_image_edit_2511", "qwen-image-edit-2511"],
            "bucket": "diffusion_models",
            "size_gb": 19.1,
            "required": False,
            "license_family": "Apache-2.0",
            "hf_repo": "Comfy-Org/Qwen-Image-Edit_ComfyUI",
            "hf_file": "split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors",
        },
        {
            "id": "sam3_multiplex",
            "label": "SAM 3.1 Multiplex Video Matting (FP16)",
            "role": "layering_mask",
            "subfolder": "checkpoints",
            "filename": "sam3.1_multiplex_fp16.safetensors",
            "match_tokens": ["sam3", "sam_3"],
            "bucket": "checkpoints",
            "size_gb": 1.6,
            "required": False,
            "license_family": "Apache-2.0",
            "hf_repo": "facebook/sam3",
            "hf_file": "sam3.1_multiplex_fp16.safetensors",
        },
    ],
    "tier_s": [
        {
            "id": "flux2_dev_fp8",
            "label": "FLUX.2 [dev] (FP8 Mixed)",
            "role": "keyframe",
            "subfolder": "diffusion_models",
            "filename": workflows.FLUX2_UNET,
            "match_tokens": ["flux2_dev", "flux2-dev"],
            "bucket": "diffusion_models",
            "size_gb": 33.0,
            "required": True,
            "license_family": "FLUX.2 [dev] Non-Commercial",
            "hf_repo": "Comfy-Org/flux2-dev",
            "hf_file": "split_files/diffusion_models/flux2_dev_fp8mixed.safetensors",
        },
        {
            "id": "flux2_vae",
            "label": "FLUX.2 VAE",
            "role": "keyframe_vae",
            "subfolder": "vae",
            "filename": workflows.FLUX2_VAE,
            "match_tokens": ["flux2-vae", "flux2_vae"],
            "bucket": "vaes",
            "size_gb": 0.3,
            "required": True,
            "license_family": "FLUX.2 Open Weights",
            "hf_repo": "Comfy-Org/flux2-dev",
            "hf_file": "split_files/vae/flux2-vae.safetensors",
        },
        {
            "id": "ltx23_fp8",
            "label": "LTX-2.3 22B (FP8 Checkpoint)",
            "role": "video",
            "subfolder": "checkpoints",
            "filename": workflows.LTX23_CKPT,
            "match_tokens": ["ltx-2.3-22b"],
            "bucket": "checkpoints",
            "size_gb": 27.1,
            "required": True,
            "license_family": "Lightricks LTX Open Weights",
            "hf_repo": "Lightricks/LTX-2.3",
            "hf_file": "ltx-2.3-22b-dev-fp8.safetensors",
        },
        {
            "id": "minimax_h3_unet",
            "label": "MiniMax H3 Ref2VA (FP8)",
            "role": "video_hero",
            "subfolder": "diffusion_models",
            "filename": workflows.MINIMAX_H3_UNET,
            "match_tokens": ["minimax_h3"],
            "bucket": "diffusion_models",
            "size_gb": 19.5,
            "required": False,
            "license_family": "Verify Upstream Model Card",
            "hf_repo": "",
            "hf_file": "",
        },
        {
            "id": "qwen_edit_fp8",
            "label": "Qwen-Image-Edit-2511 (FP8)",
            "role": "clean_plate_anchor",
            "subfolder": "diffusion_models",
            "filename": workflows.QWEN_UNET,
            "match_tokens": ["qwen_image_edit_2511", "qwen-image-edit-2511"],
            "bucket": "diffusion_models",
            "size_gb": 19.1,
            "required": False,
            "license_family": "Apache-2.0",
            "hf_repo": "Comfy-Org/Qwen-Image-Edit_ComfyUI",
            "hf_file": "split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors",
        },
        {
            "id": "sam3_multiplex",
            "label": "SAM 3.1 Multiplex Video Matting (FP16)",
            "role": "layering_mask",
            "subfolder": "checkpoints",
            "filename": "sam3.1_multiplex_fp16.safetensors",
            "match_tokens": ["sam3", "sam_3"],
            "bucket": "checkpoints",
            "size_gb": 1.6,
            "required": False,
            "license_family": "Apache-2.0",
            "hf_repo": "facebook/sam3",
            "hf_file": "sam3.1_multiplex_fp16.safetensors",
        },
    ],
    "tier_c": [],
}


TIER_BLUEPRINTS: Dict[str, Dict[str, Any]] = {
    "tier_s": {
        "tier": "tier_s",
        "label": "Tier S · Workstation (64–96+ GB VRAM)",
        "comfyui_flags": ["--highvram", "--listen", "127.0.0.1", "--port", "8189"],
        "vision_engine": "vllm",
        "vision_model": "qwen3-vl-32b-nvfp4",
        "vision_setup_cmd": "docker compose -f scripts/docker-compose.vision-vllm.yaml up -d",
        "default_image_model": "flux2_dev",
        "default_video_model": "minimax_h3",
        "notes": "Dual-warm residency: ComfyUI + Qwen3-VL 32B NVFP4 (--gpu-memory-utilization 0.32) coexist cleanly.",
    },
    "tier_a": {
        "tier": "tier_a",
        "label": "Tier A · Enthusiast (24–48 GB VRAM)",
        "comfyui_flags": ["--listen", "127.0.0.1", "--port", "8189"],
        "vision_engine": "ollama",
        "vision_model": "qwen3-vl:8b",
        "vision_setup_cmd": "ollama pull qwen3-vl:8b",
        "default_image_model": "flux2_dev",
        "default_video_model": "ltx23",
        "notes": "Wave-batched FP8 execution with automatic Ollama VRAM unload (keep_alive: 0) between phases.",
    },
    "tier_b": {
        "tier": "tier_b",
        "label": "Tier B · Consumer GPU (10–16 GB VRAM)",
        "comfyui_flags": ["--reserve-vram", "2.5", "--disable-cuda-malloc", "--listen", "127.0.0.1", "--port", "8189"],
        "vision_engine": "ollama",
        "vision_model": "qwen3-vl:8b",
        "vision_setup_cmd": "ollama pull qwen3-vl:8b",
        "default_image_model": "flux2_klein_9b",
        "default_video_model": "ltx23",
        "notes": "Single-lane Wave-Batched GGUF + Tiled VAE + --reserve-vram 2.5 prevents 22B video OOMs on 12 GB GPUs.",
    },
    "tier_c": {
        "tier": "tier_c",
        "label": "Tier C · Zero-GPU / Laptop (0 GB Local VRAM)",
        "comfyui_flags": [],
        "vision_engine": "frontier",
        "vision_model": "frontier_api",
        "vision_setup_cmd": "Configure Gemini / OpenAI / fal.ai keys in Studio Settings -> Providers",
        "default_image_model": "frontier_nano_banana",
        "default_video_model": "local_cpu_flow",
        "notes": "Routes heavy diffusion slots to cloud APIs or a remote LAN ComfyUI while NLE & Flow-VFX run on CPU.",
    },
}


def get_tier_blueprint(tier: str) -> Dict[str, Any]:
    key = (tier or "tier_b").strip().lower()
    bp = dict(TIER_BLUEPRINTS.get(key) or TIER_BLUEPRINTS["tier_b"])
    bp["models"] = list(MODEL_MANIFEST_CATALOG.get(bp["tier"], []))
    bp["custom_nodes"] = [
        {**n, "required": bp["tier"] in n["required_tiers"]}
        for n in CUSTOM_NODES_CATALOG
        if bp["tier"] in n["required_tiers"] or bp["tier"] in n["optional_tiers"]
    ]
    return bp


def _probe_comfy_sync(comfy_url: str, timeout: float = 4.0) -> Dict[str, Any]:
    base = comfy_url.rstrip("/")
    out: Dict[str, Any] = {
        "online": False,
        "url": base,
        "system": {},
        "devices": [],
        "nodes": set(),
        "models": {},
    }
    try:
        with httpx.Client(timeout=timeout) as client:
            r_stats = client.get(f"{base}/system_stats")
            r_stats.raise_for_status()
            stats = r_stats.json() or {}
            out["online"] = True
            out["system"] = stats.get("system") or {}
            out["devices"] = stats.get("devices") or []

            # Fetch object_info for live node & model discovery
            r_obj = client.get(f"{base}/object_info", timeout=10.0)
            if r_obj.status_code == 200:
                obj = r_obj.json() or {}
                out["nodes"] = set(obj.keys())

                def _combo(node_name: str, field: str) -> List[str]:
                    node = obj.get(node_name) or {}
                    inp = ((node.get("input") or {}).get("required") or {}).get(field)
                    if isinstance(inp, list) and inp:
                        first = inp[0]
                        if isinstance(first, list):
                            return [str(x) for x in first]
                        if first == "COMBO" and len(inp) > 1 and isinstance(inp[1], dict):
                            opts = inp[1].get("options")
                            if isinstance(opts, list):
                                return [str(x) for x in opts]
                    return []

                out["models"] = {
                    "checkpoints": _combo("CheckpointLoaderSimple", "ckpt_name"),
                    "diffusion_models": _combo("UNETLoader", "unet_name"),
                    "gguf_unets": _combo("UnetLoaderGGUF", "unet_name"),
                    "text_encoders": _combo("CLIPLoader", "clip_name"),
                    "vaes": _combo("VAELoader", "vae_name"),
                    "model_patches": _combo("ModelPatchLoader", "name"),
                }
    except Exception as exc:
        out["error"] = str(exc)
    return out


def _probe_vision_sync(vision_url: str, expected_model: str, timeout: float = 3.0) -> Dict[str, Any]:
    base = vision_url.rstrip("/")
    info: Dict[str, Any] = {
        "online": False,
        "provider": "unknown",
        "url": base,
        "models": [],
        "expected_model": expected_model,
        "sleeping": False,
        "starting": False,
    }
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.get(f"{base}/v1/models")
            if r.status_code == 200:
                data = r.json() or {}
                models = [m.get("id") for m in (data.get("data") or []) if m.get("id")]
                info["online"] = True
                info["models"] = models
                # Detect Ollama vs vLLM
                try:
                    ro = client.get(f"{base}/api/tags", timeout=1.5)
                    if ro.status_code == 200:
                        info["provider"] = "ollama"
                        tags = [m.get("name") for m in ((ro.json() or {}).get("models") or []) if m.get("name")]
                        if tags:
                            info["models"] = list(dict.fromkeys([*models, *tags]))
                        return info
                except Exception:
                    pass
                info["provider"] = "vllm"
                try:
                    rs = client.get(f"{base}/is_sleeping", timeout=1.5)
                    if rs.status_code == 200:
                        info["sleeping"] = bool((rs.json() or {}).get("is_sleeping", False))
                except Exception:
                    pass
                return info
    except Exception as exc:
        info["error"] = str(exc)

    if gpu_agent_client.is_configured():
        r_vis = gpu_agent_client.get_remote_vision_status_sync(timeout=3.0)
        if isinstance(r_vis, dict) and r_vis.get("available"):
            info["provider"] = "vllm"
            info["remote_gpu_agent"] = True
            info["starting"] = bool(r_vis.get("starting"))
            info["sleeping"] = bool(r_vis.get("sleeping"))
            if r_vis.get("container_state") in ("exited", "created"):
                info["online"] = True
    return info


def _match_model_in_inventory(item: Dict[str, Any], avail_models: Dict[str, List[str]], comfy_root: Optional[Path] = None) -> bool:
    tokens = [t.lower() for t in (item.get("match_tokens") or [item["filename"]])]
    bucket = item.get("bucket") or ""
    pools = list(avail_models.get(bucket) or [])
    if bucket == "gguf_unets":
        pools.extend(avail_models.get("diffusion_models") or [])
    for candidate in pools:
        low = str(candidate).lower()
        if any(tok in low for tok in tokens):
            return True
    if comfy_root and comfy_root.is_dir():
        sub = comfy_root / "models" / item["subfolder"]
        if sub.is_dir():
            for p in sub.iterdir():
                if p.is_file() and any(tok in p.name.lower() for tok in tokens):
                    return True
    return False


def run_doctor_sync(
    *,
    comfy_url: Optional[str] = None,
    vision_url: Optional[str] = None,
    tier_override: Optional[str] = None,
    comfy_root: Optional[Path] = None,
    gpu_probe_override: Optional[Dict[str, Any]] = None,
    comfy_probe_override: Optional[Dict[str, Any]] = None,
    vision_probe_override: Optional[Dict[str, Any]] = None,
    blender_probe_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute the 10-gate Videepo GPU & Service Readiness Doctor across Tier S / A / B / C.
    Safe and read-only — never mutates files, containers, or active GPU jobs.
    """
    eff_comfy_url = (comfy_url or config.DEFAULT_COMFY_URL).rstrip("/")
    eff_vision_url = (vision_url or config.DEFAULT_VISION_URL).rstrip("/")
    eff_comfy_root = comfy_root or config.COMFY_ROOT
    eff_tier_ov = (tier_override or os.environ.get("VIDEEPO_TIER_OVERRIDE") or "auto").strip().lower()

    comfy = comfy_probe_override if comfy_probe_override is not None else _probe_comfy_sync(eff_comfy_url)
    smi = gpu_probe_override if gpu_probe_override is not None else hardware_scheduler.probe_local_nvidia_gpu_details_sync()

    # Prefer ComfyUI device telemetry if ComfyUI is reachable (critical on split K3s -> GPU host!)
    det_vram = 0.0
    det_gpu_name = smi.get("name")
    det_cc = smi.get("compute_cap")
    if comfy.get("online") and comfy.get("devices"):
        dev0 = comfy["devices"][0]
        vram_bytes = float(dev0.get("vram_total") or 0.0)
        if vram_bytes > 0:
            det_vram = round(vram_bytes / (1024**3), 1)
        det_gpu_name = dev0.get("name") or det_gpu_name
    if det_vram <= 0.0:
        det_vram = float(smi.get("vram_gb") or 0.0)

    hw_tier = hardware_scheduler.classify_hardware_tier(
        det_vram,
        gpu_name=det_gpu_name,
        compute_cap=det_cc,
        tier_override=eff_tier_ov,
    )
    tier_id = hw_tier["tier"]
    blueprint = get_tier_blueprint(tier_id)
    vision = (
        vision_probe_override
        if vision_probe_override is not None
        else _probe_vision_sync(eff_vision_url, blueprint["vision_model"])
    )

    if blender_probe_override is not None:
        blender_st = blender_probe_override
    else:
        lb = blender_blocking.probe_local_blender_sync()
        if lb.get("available"):
            blender_st = lb
        elif gpu_agent_client.is_configured():
            blender_st = gpu_agent_client.get_remote_blender_status_sync()
        else:
            blender_st = lb

    checks: List[Dict[str, Any]] = []
    next_commands: List[str] = []

    def _add(cid: str, title: str, status: str, detail: str, fix: str = "") -> None:
        checks.append({"id": cid, "title": title, "status": status, "detail": detail, "fix": fix})
        if fix and status in ("fail", "warn") and fix not in next_commands:
            next_commands.append(fix)

    # 1. Python & FFmpeg/VP9 Alpha
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 10)
    ffmpeg_bin = media.find_ffmpeg()
    ffprobe_bin = media.find_ffprobe()
    ff_ok = bool(ffmpeg_bin and shutil.which(ffmpeg_bin) or (ffmpeg_bin and Path(ffmpeg_bin).is_file()))
    _add(
        "runtime",
        "Python & FFmpeg/VP9 Runtime",
        "pass" if (py_ok and ff_ok) else "fail",
        f"Python {py_ver} · FFmpeg={'ok' if ff_ok else 'missing'} · FFprobe={'ok' if ffprobe_bin else 'missing'}",
        "" if (py_ok and ff_ok) else "Install Python 3.12+ and FFmpeg (with libvpx-vp9) on PATH.",
    )

    # 2. GPU & Hardware Tier
    _add(
        "gpu_tier",
        "GPU & Auto Hardware Tier",
        "pass" if tier_id != "tier_c" else "warn",
        f"{hw_tier['detected_gpu_name']} ({hw_tier['detected_vram_gb']} GB VRAM) -> {hw_tier['label']} [{hw_tier['strategy']}]",
        "" if tier_id != "tier_c" else "No local NVIDIA GPU detected — configure Cloud Slots or a remote ComfyUI URL in Studio Settings.",
    )

    # 3. Disk Space on DATA_ROOT
    try:
        config.DATA_ROOT.mkdir(parents=True, exist_ok=True)
        du = shutil.disk_usage(str(config.DATA_ROOT))
        free_gb = round(du.free / (1024**3), 1)
        min_warn = 20.0 if tier_id != "tier_c" else 5.0
        _add(
            "disk_space",
            "Storage Free Space",
            "pass" if free_gb >= min_warn else "warn",
            f"{free_gb} GB free on {config.DATA_ROOT}",
            "" if free_gb >= min_warn else f"Free at least {int(min_warn)} GB or set VIDEEPO_DATA_ROOT / VIDEEPO_CACHE_ROOT in .env to a larger SSD.",
        )
    except Exception as exc:
        _add("disk_space", "Storage Free Space", "warn", f"Could not inspect disk usage: {exc}")

    # 4. ComfyUI Connectivity & Tier-Specific Launch Flags
    if tier_id == "tier_c":
        _add(
            "comfyui",
            "ComfyUI Engine",
            "pass" if comfy.get("online") else "warn",
            f"Online at {eff_comfy_url}" if comfy.get("online") else "Offline (optional on Tier C Cloud/CPU mode)",
        )
    elif comfy.get("online"):
        sys_info = comfy.get("system") or {}
        argv_str = " ".join(str(a) for a in (sys_info.get("argv") or []))
        c_ver = sys_info.get("comfyui_version") or "unknown"
        pt_ver = sys_info.get("pytorch_version") or "unknown"
        flag_warn = (tier_id == "tier_b" and "--reserve-vram" not in argv_str)
        rec_flags = " ".join(blueprint["comfyui_flags"])
        _add(
            "comfyui",
            "ComfyUI Engine & VRAM Flags",
            "warn" if flag_warn else "pass",
            (
                f"ComfyUI {c_ver} (PyTorch {pt_ver}) online at {eff_comfy_url}"
                + (" — missing --reserve-vram on 12 GB Tier B!" if flag_warn else "")
            ),
            f"Restart ComfyUI with: python main.py {rec_flags}" if flag_warn else "",
        )
    else:
        rec_flags = " ".join(blueprint["comfyui_flags"])
        _add(
            "comfyui",
            "ComfyUI Engine & VRAM Flags",
            "fail",
            f"Unreachable at {eff_comfy_url} ({comfy.get('error') or 'not running'})",
            f"Start ComfyUI with: python main.py {rec_flags}",
        )

    # 5. Required & Optional ComfyUI Custom Nodes
    avail_nodes = set(comfy.get("nodes") or ())
    missing_nodes: List[Dict[str, Any]] = []
    req_nodes_missing: List[str] = []
    for node_def in blueprint["custom_nodes"]:
        present = bool(comfy.get("online") and node_def["node_class"] in avail_nodes)
        if not present:
            missing_nodes.append(node_def)
            if node_def["required"]:
                req_nodes_missing.append(node_def["name"])
    if tier_id == "tier_c":
        _add("custom_nodes", "ComfyUI Custom Nodes", "pass", "Not required for Tier C local CPU/Cloud mode.")
    elif not comfy.get("online"):
        _add("custom_nodes", "ComfyUI Custom Nodes", "warn", "Skipped until ComfyUI is online.")
    elif req_nodes_missing:
        _add(
            "custom_nodes",
            "ComfyUI Custom Nodes",
            "fail",
            f"Missing required node(s) for {tier_id}: {', '.join(req_nodes_missing)}",
            "Run generated install-comfy-nodes script in data/generated/ (or install ComfyUI-GGUF into ComfyUI/custom_nodes).",
        )
    elif missing_nodes:
        opt_names = ", ".join(n["name"] for n in missing_nodes)
        _add(
            "custom_nodes",
            "ComfyUI Custom Nodes",
            "warn",
            f"Core nodes ready; optional nodes missing: {opt_names}",
            f"Run data/generated/install-comfy-nodes script to install optional node(s): {opt_names}.",
        )
    else:
        _add("custom_nodes", "ComfyUI Custom Nodes", "pass", "All tier required and optional custom nodes detected.")

    # 6. Tier Model Coverage
    avail_models = comfy.get("models") or {}
    missing_models: List[Dict[str, Any]] = []
    req_models_missing: List[str] = []
    for mdef in blueprint["models"]:
        found = _match_model_in_inventory(mdef, avail_models, eff_comfy_root if eff_comfy_root.is_dir() else None)
        if not found:
            missing_models.append(mdef)
            if mdef.get("required"):
                req_models_missing.append(mdef["label"])
    if tier_id == "tier_c":
        _add("tier_models", "Tier Model Weights", "pass", "No local diffusion weights required on Tier C.")
    elif req_models_missing:
        total_req_gb = round(sum(float(m["size_gb"]) for m in missing_models if m.get("required")), 1)
        _add(
            "tier_models",
            "Tier Model Weights",
            "fail",
            f"Missing {len(req_models_missing)} required model(s) (~{total_req_gb} GB): {', '.join(req_models_missing[:4])}",
            "Run: python -m app.doctor --download-models --required-only",
        )
    elif missing_models:
        opt_gb = round(sum(float(m["size_gb"]) for m in missing_models), 1)
        _add(
            "tier_models",
            "Tier Model Weights",
            "warn",
            f"All required {tier_id} models present; {len(missing_models)} optional model(s) available (~{opt_gb} GB).",
            "Run: python -m app.doctor --download-models  (optional layering/clean-plate upgrades)",
        )
    else:
        _add("tier_models", "Tier Model Weights", "pass", f"All required and optional {tier_id} models present.")

    # 7. Vision VLM Readiness
    if tier_id == "tier_c":
        _add(
            "vision_vlm",
            "Vision VLM Director",
            "pass" if vision.get("online") else "warn",
            f"Online ({vision.get('provider')})" if vision.get("online") else "Configure Frontier Vision API in Studio Settings.",
        )
    elif vision.get("online"):
        v_models = ", ".join((vision.get("models") or [])[:3]) or blueprint["vision_model"]
        state_note = " (parked / auto-wakes)" if vision.get("sleeping") else ""
        _add(
            "vision_vlm",
            "Vision VLM Director",
            "pass",
            f"{vision.get('provider', 'vlm').upper()} online at {eff_vision_url}{state_note} · models: {v_models}",
        )
    elif vision.get("starting"):
        _add(
            "vision_vlm",
            "Vision VLM Director",
            "warn",
            f"Vision container is starting up at {eff_vision_url} (loading weights).",
        )
    else:
        _add(
            "vision_vlm",
            "Vision VLM Director",
            "warn",
            f"Offline at {eff_vision_url} (recommended for {tier_id}: {blueprint['vision_engine']} {blueprint['vision_model']}).",
            blueprint["vision_setup_cmd"],
        )

    # 8. Headless Blender 4.x (Track B 3D IK + Holdout)
    if blender_st.get("available"):
        _add(
            "blender_3d",
            "Headless Blender (Track B 3D IK + Holdout)",
            "pass",
            f"Blender {blender_st.get('version') or '4.x'} ready via {blender_st.get('transport', 'local')}",
        )
    else:
        _add(
            "blender_3d",
            "Headless Blender (Track B 3D IK + Holdout)",
            "warn",
            "Not installed (optional — sam3_replace falls back cleanly to Track A 2D silhouette-free guide).",
            "Run: python -m app.doctor --install-blender",
        )

    # 9. Split-Host GPU Agent (only when configured)
    if gpu_agent_client.is_configured():
        ag_h = gpu_agent_client.check_agent_health_sync(timeout=3.0)
        _add(
            "gpu_agent",
            "Split-Host GPU Agent",
            "pass" if ag_h.get("online") else "fail",
            (
                f"Online at {ag_h.get('url')} ({ag_h.get('gpu_name')}, Blender={bool((ag_h.get('blender') or {}).get('available'))})"
                if ag_h.get("online")
                else f"Configured ({ag_h.get('url')}) but unreachable: {ag_h.get('error')}"
            ),
            "" if ag_h.get("online") else "Start videepo-gpu-agent on the GPU host via start-gpu-agent.ps1 / start-gpu-agent.sh.",
        )
    else:
        _add(
            "gpu_agent",
            "Deployment Topology",
            "pass",
            "Single-Host Workstation mode (all services talk locally — no GPU agent needed).",
        )

    # 10. Local Path / .env Hygiene
    env_file = config.VIDEEPO_ROOT / ".env"
    if env_file.is_file() or bool(os.environ.get("VIDEEPO_DATABASE_URL")):
        _add("env_config", "Portable .env Configuration", "pass", f"Active ({'.env loaded' if env_file.is_file() else 'container env'})")
    else:
        _add(
            "env_config",
            "Portable .env Configuration",
            "warn",
            "No local .env file yet (using default paths under ./data).",
            "Run: python -m app.doctor --setup",
        )

    n_pass = sum(1 for c in checks if c["status"] == "pass")
    n_warn = sum(1 for c in checks if c["status"] == "warn")
    n_fail = sum(1 for c in checks if c["status"] == "fail")

    return {
        "os": platform.system(),
        "tier": tier_id,
        "hardware_tier": hw_tier,
        "blueprint": blueprint,
        "summary": {
            "pass": n_pass,
            "warn": n_warn,
            "fail": n_fail,
            "ready": (n_fail == 0),
        },
        "checks": checks,
        "missing_models": missing_models,
        "missing_nodes": missing_nodes,
        "blender": blender_st,
        "next_commands": next_commands,
    }


def merge_dotenv_file(env_path: Path, updates: Dict[str, str]) -> Path:
    """
    Safely write/update `.env` without clobbering existing non-empty user values or secret tokens.
    """
    existing_lines: List[str] = []
    existing_keys: Dict[str, str] = {}
    if env_path.is_file():
        existing_lines = env_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line in existing_lines:
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                existing_keys[k.strip()] = v.strip()

    to_append: List[str] = []
    for k, v in updates.items():
        if k not in existing_keys or existing_keys[k] == "":
            to_append.append(f"{k}={v}")

    if not existing_lines:
        header = [
            "# Generated by Videepo Studio Setup (`python -m app.doctor --setup`)",
            "# Safe to edit — re-running setup preserves existing non-empty values.",
            "",
        ]
        env_path.write_text("\n".join(header + to_append) + "\n", encoding="utf-8")
    elif to_append:
        out_lines = list(existing_lines)
        if out_lines and out_lines[-1].strip():
            out_lines.append("")
        out_lines.append("# Added by Videepo Setup")
        out_lines.extend(to_append)
        env_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return env_path


def generate_tier_artifacts(
    *,
    tier: str,
    repo_root: Optional[Path] = None,
    comfy_root: Optional[Path] = None,
    comfy_url: str = "http://127.0.0.1:8189",
    vision_url: str = "http://127.0.0.1:11434",
    write_dotenv: bool = True,
) -> Dict[str, str]:
    """Generate portable `.env` plus tier-tuned ComfyUI, Vision, Custom-Node, and Model manifests in `data/generated/`."""
    root = (repo_root or config.VIDEEPO_ROOT).resolve()
    bp = get_tier_blueprint(tier)
    gen_dir = root / "data" / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    eff_comfy_root = (comfy_root or config.COMFY_ROOT).resolve()

    written: Dict[str, str] = {}
    if write_dotenv:
        env_updates = {
            "VIDEEPO_COMFY_URL": comfy_url,
            "VIDEEPO_COMFY_ROOT": str(eff_comfy_root),
            "VIDEEPO_VISION_URL": vision_url,
            "VIDEEPO_VISION_MODEL": bp["vision_model"],
            "VIDEEPO_TIER_OVERRIDE": "auto",
            "VIDEEPO_TOOLS_DIR": str(root / "data" / "tools"),
        }
        env_p = merge_dotenv_file(root / ".env", env_updates)
        written["dotenv"] = str(env_p)

    flags_str = " ".join(bp["comfyui_flags"])
    # 1. ComfyUI Launchers (Windows + Linux)
    ps_comfy = gen_dir / "launch-comfyui.ps1"
    ps_comfy.write_text(
        "\n".join([
            f"# Auto-generated ComfyUI launcher for {bp['label']}",
            "$ErrorActionPreference = 'Stop'",
            f"$ComfyDir = if ($env:VIDEEPO_COMFY_ROOT) {{ $env:VIDEEPO_COMFY_ROOT }} else {{ '{eff_comfy_root}' }}",
            "$Py = Join-Path $ComfyDir '.venv\\Scripts\\python.exe'",
            "if (-not (Test-Path $Py)) { $Py = 'python' }",
            "Push-Location $ComfyDir",
            f"& $Py main.py {flags_str}",
            "Pop-Location",
        ]) + "\n",
        encoding="utf-8",
    )
    written["launch_comfyui_ps1"] = str(ps_comfy)

    sh_comfy = gen_dir / "launch-comfyui.sh"
    sh_comfy.write_text(
        "\n".join([
            "#!/usr/bin/env bash",
            f"# Auto-generated ComfyUI launcher for {bp['label']}",
            "set -euo pipefail",
            f'COMFY_DIR="${{VIDEEPO_COMFY_ROOT:-{eff_comfy_root.as_posix()}}}"',
            'PY="$COMFY_DIR/.venv/bin/python"',
            '[[ -x "$PY" ]] || PY="python3"',
            'cd "$COMFY_DIR"',
            f'exec "$PY" main.py {flags_str}',
        ]) + "\n",
        encoding="utf-8",
    )
    written["launch_comfyui_sh"] = str(sh_comfy)

    # 2. Vision Setup Helpers
    vis_sh = gen_dir / "setup-vision.sh"
    vis_ps = gen_dir / "setup-vision.ps1"
    if bp["vision_engine"] == "ollama":
        vis_cmd = f"ollama pull {bp['vision_model']}"
    elif bp["vision_engine"] == "vllm":
        vis_cmd = "docker compose -f scripts/docker-compose.vision-vllm.yaml up -d"
    else:
        vis_cmd = "echo 'Tier C uses Frontier Vision API configured in Studio Settings -> Providers.'"
    vis_sh.write_text(f"#!/usr/bin/env bash\nset -euo pipefail\n{vis_cmd}\n", encoding="utf-8")
    vis_ps.write_text(f"$ErrorActionPreference = 'Stop'\n{vis_cmd}\n", encoding="utf-8")
    written["setup_vision_sh"] = str(vis_sh)
    written["setup_vision_ps1"] = str(vis_ps)

    # 3. Custom Nodes Installer
    node_sh_lines = [
        "#!/usr/bin/env bash",
        f"# Auto-generated ComfyUI custom nodes setup for {bp['label']}",
        "set -euo pipefail",
        f'NODES_DIR="${{VIDEEPO_COMFY_ROOT:-{eff_comfy_root.as_posix()}}}/custom_nodes"',
        'mkdir -p "$NODES_DIR"',
    ]
    node_ps_lines = [
        f"# Auto-generated ComfyUI custom nodes setup for {bp['label']}",
        "$ErrorActionPreference = 'Stop'",
        f"$NodesDir = Join-Path (if ($env:VIDEEPO_COMFY_ROOT) {{ $env:VIDEEPO_COMFY_ROOT }} else {{ '{eff_comfy_root}' }}) 'custom_nodes'",
        "New-Item -ItemType Directory -Force -Path $NodesDir | Out-Null",
    ]
    for nd in bp["custom_nodes"]:
        folder = Path(nd["repo_url"]).stem
        node_sh_lines.append(
            f'[[ -d "$NODES_DIR/{folder}" ]] || git clone --depth 1 "{nd["repo_url"]}" "$NODES_DIR/{folder}"'
        )
        node_ps_lines.append(
            f"if (-not (Test-Path (Join-Path $NodesDir '{folder}'))) {{ git clone --depth 1 '{nd['repo_url']}' (Join-Path $NodesDir '{folder}') }}"
        )
    nodes_sh = gen_dir / "install-comfy-nodes.sh"
    nodes_ps = gen_dir / "install-comfy-nodes.ps1"
    nodes_sh.write_text("\n".join(node_sh_lines) + "\n", encoding="utf-8")
    nodes_ps.write_text("\n".join(node_ps_lines) + "\n", encoding="utf-8")
    written["install_nodes_sh"] = str(nodes_sh)
    written["install_nodes_ps1"] = str(nodes_ps)

    # 4. Model Manifest JSON
    manifest_p = gen_dir / "models-manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "tier": bp["tier"],
                "label": bp["label"],
                "comfyui_flags": bp["comfyui_flags"],
                "vision_engine": bp["vision_engine"],
                "vision_model": bp["vision_model"],
                "license_notice": "Review THIRD_PARTY_MODELS.md before commercial use.",
                "models": bp["models"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    written["models_manifest"] = str(manifest_p)
    return written


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def install_portable_blender_sync(
    tools_dir: Optional[Path] = None,
    *,
    platform_key: Optional[str] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Download, SHA-256 verify, and extract official portable Blender 4.3.2 LTS into `tools_dir`
    (zero admin privileges, zero PATH pollution).
    """
    log = log_cb or (lambda _m: None)
    pkey = (platform_key or ("windows" if os.name == "nt" else "linux")).lower()
    spec = BLENDER_432_ARTIFACTS.get(pkey)
    if not spec:
        raise ValueError(f"Unsupported platform for portable Blender auto-install: {pkey}")

    target_root = (tools_dir or config.TOOLS_DIR).resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    install_dir = target_root / spec["folder_name"]
    exe_path = install_dir / spec["binary_rel"]
    if exe_path.is_file():
        probe = blender_blocking.probe_local_blender_sync(explicit_path=str(exe_path))
        return {"installed": True, "already_present": True, **probe}

    archive_path = target_root / f".{spec['filename']}.part"
    expected_sha = spec["sha256"].lower()
    downloaded = False
    last_err = ""

    for url in spec["mirrors"]:
        log(f"Downloading Blender {spec['version']} LTS ({spec['size_mb']} MB) from {url} ...")
        try:
            with httpx.Client(timeout=httpx.Timeout(600.0, connect=20.0), follow_redirects=True) as client:
                with client.stream("GET", url, headers={"User-Agent": "Videepo-Setup/1.0"}) as resp:
                    if resp.status_code != 200:
                        last_err = f"HTTP {resp.status_code} from {url}"
                        continue
                    ctype = (resp.headers.get("content-type") or "").lower()
                    if "text/html" in ctype:
                        last_err = f"Received HTML challenge page from {url}"
                        continue
                    with archive_path.open("wb") as out_f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            out_f.write(chunk)
            got_sha = _sha256_file(archive_path)
            if got_sha != expected_sha:
                archive_path.unlink(missing_ok=True)
                last_err = f"SHA-256 mismatch from {url}: got {got_sha}, expected {expected_sha}"
                continue
            downloaded = True
            log(f"Verified SHA-256 checksum: {got_sha}")
            break
        except Exception as exc:
            archive_path.unlink(missing_ok=True)
            last_err = f"{url}: {exc}"

    if not downloaded:
        raise RuntimeError(
            f"Could not download & verify Blender {spec['version']} LTS ({last_err}). "
            "Download manually from https://www.blender.org/download/lts/4-3/ and set VIDEEPO_BLENDER_BIN in .env."
        )

    log(f"Extracting {spec['filename']} into {target_root} ...")
    try:
        resolved_root = target_root.resolve()
        if spec["filename"].endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as zf:
                for member in zf.infolist():
                    dest = (resolved_root / member.filename).resolve()
                    if not (dest == resolved_root or resolved_root in dest.parents):
                        raise RuntimeError(f"Unsafe zip member path blocked: {member.filename}")
                zf.extractall(resolved_root)
        else:
            with tarfile.open(archive_path, "r:xz") as tf:
                try:
                    tf.extractall(resolved_root, filter="data")
                except TypeError:
                    for member in tf.getmembers():
                        dest = (resolved_root / member.name).resolve()
                        if not (dest == resolved_root or resolved_root in dest.parents):
                            raise RuntimeError(f"Unsafe tar member path blocked: {member.name}")
                    tf.extractall(resolved_root)
    finally:
        archive_path.unlink(missing_ok=True)

    if not exe_path.is_file():
        raise RuntimeError(f"Extraction finished but expected binary missing: {exe_path}")
    probe = blender_blocking.probe_local_blender_sync(explicit_path=str(exe_path))
    return {"installed": True, "already_present": False, **probe}


def download_tier_models_sync(
    *,
    tier: str,
    comfy_root: Path,
    required_only: bool = True,
    dry_run: bool = False,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Opt-in resumable downloader for official Hugging Face tier checkpoints with disk-space preflight.
    Writes atomically via `.part` files and skips already-present weights.
    """
    log = log_cb or (lambda _m: None)
    bp = get_tier_blueprint(tier)
    models_root = comfy_root.resolve() / "models"
    models_root.mkdir(parents=True, exist_ok=True)

    candidates = [
        m
        for m in bp["models"]
        if (not required_only or m.get("required")) and m.get("hf_repo") and m.get("hf_file")
    ]
    pending: List[Dict[str, Any]] = []
    skipped: List[str] = []
    for m in candidates:
        dst = models_root / m["subfolder"] / m["filename"]
        if dst.is_file() and dst.stat().st_size > 1024 * 1024:
            skipped.append(m["filename"])
        else:
            pending.append({**m, "dst": dst})

    total_gb = round(sum(float(m["size_gb"]) for m in pending), 1)
    free_gb = round(shutil.disk_usage(str(models_root)).free / (1024**3), 1)
    if dry_run:
        return {
            "dry_run": True,
            "tier": bp["tier"],
            "pending_count": len(pending),
            "pending_gb": total_gb,
            "free_gb": free_gb,
            "enough_disk": free_gb >= (total_gb + 5.0),
            "skipped": skipped,
            "pending": [
                {
                    "filename": m["filename"],
                    "subfolder": m["subfolder"],
                    "size_gb": m["size_gb"],
                    "license_family": m["license_family"],
                    "url": f"https://huggingface.co/{m['hf_repo']}/resolve/main/{m['hf_file']}",
                }
                for m in pending
            ],
        }

    if pending and free_gb < (total_gb + 3.0):
        raise RuntimeError(
            f"Insufficient free disk space on {models_root}: need ~{total_gb + 3.0:.1f} GB, have {free_gb:.1f} GB."
        )

    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    headers = {"User-Agent": "Videepo-ModelSetup/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    downloaded: List[str] = []
    errors: List[Dict[str, str]] = []
    for m in pending:
        dst: Path = m["dst"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_suffix(dst.suffix + ".part")
        url = f"https://huggingface.co/{m['hf_repo']}/resolve/main/{m['hf_file']}"
        log(f"Downloading {m['label']} (~{m['size_gb']} GB, {m['license_family']}) -> {dst} ...")
        try:
            resume_pos = part.stat().st_size if part.is_file() else 0
            req_hdrs = dict(headers)
            mode = "wb"
            if resume_pos > 0:
                req_hdrs["Range"] = f"bytes={resume_pos}-"
                mode = "ab"
            with httpx.Client(timeout=httpx.Timeout(1800.0, connect=30.0), follow_redirects=True) as client:
                with client.stream("GET", url, headers=req_hdrs) as resp:
                    if resp.status_code == 416:
                        pass
                    elif resp.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    else:
                        if resp.status_code == 200 and mode == "ab":
                            mode = "wb"
                        with part.open(mode) as f:
                            for chunk in resp.iter_bytes(chunk_size=2 * 1024 * 1024):
                                f.write(chunk)
            part.replace(dst)
            downloaded.append(m["filename"])
        except Exception as exc:
            errors.append({"filename": m["filename"], "url": url, "error": str(exc)})

    return {
        "dry_run": False,
        "tier": bp["tier"],
        "downloaded": downloaded,
        "skipped": skipped,
        "errors": errors,
    }
