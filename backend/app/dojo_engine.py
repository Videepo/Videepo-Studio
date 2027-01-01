from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import db, embedder, workflows

# ---------------------------------------------------------------------------
# Built-in Starter Matrix Templates (1 batched Astra call per entire sweep!)
# ---------------------------------------------------------------------------

MATRIX_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "flux_guidance_sweep": {
        "id": "flux_guidance_sweep",
        "name": "FLUX.2 Guidance & Detail Sweep",
        "stage": "keyframe",
        "description": "Compares 3 FLUX.2 guidance/step points (Creative 3.0 vs Balanced 4.0 vs Tight 5.2) with locked seed.",
        "variants": [
            {"label": "A: FLUX.2 Creative (g=3.0)", "model_id": "flux2_dev", "params": {"steps": 28, "guidance": 3.0}},
            {"label": "B: FLUX.2 Balanced (g=4.0)", "model_id": "flux2_dev", "params": {"steps": 28, "guidance": 4.0}},
            {"label": "C: FLUX.2 Tight Detail (g=5.2, 34s)", "model_id": "flux2_dev", "params": {"steps": 34, "guidance": 5.2}},
        ],
    },
    "image_model_showdown": {
        "id": "image_model_showdown",
        "name": "FLUX.2 [dev] vs Qwen-Edit-2511 Showdown",
        "stage": "keyframe",
        "description": "Head-to-head comparison between FLUX.2 [dev] and Qwen-Image-Edit-2511 on the same benchmark chunk(s).",
        "variants": [
            {"label": "A: FLUX.2 [dev] (28s, g=4.0)", "model_id": "flux2_dev", "params": {"steps": 28, "guidance": 4.0}},
            {"label": "B: FLUX.2 High-Step (36s, g=4.5)", "model_id": "flux2_dev", "params": {"steps": 36, "guidance": 4.5}},
            {"label": "C: Qwen-Edit-2511 (30s, cfg=4.5)", "model_id": "qwen_edit_2511", "params": {"steps": 30, "cfg": 4.5, "denoise": 1.0}},
        ],
    },
    "ltx_control_modality_showdown": {
        "id": "ltx_control_modality_showdown",
        "name": "LTX-2.3 Control Modality: Canny vs Depth vs Hybrid",
        "stage": "video",
        "description": "Head-to-head comparison of Canny edges vs Depth Anything V2 ONNX vs Depth+Canny Hybrid on your existing LTX-2.3 IC-LoRA Union model.",
        "variants": [
            {
                "label": "A: LTX-2.3 Canny Edges (0.18/0.45)",
                "model_id": "ltx23",
                "params": {"stage1_mode": "dev", "stage1_steps": 25, "stage1_cfg": 3.0, "control_mode": "canny", "canny_low": 0.18, "canny_high": 0.45},
            },
            {
                "label": "B: LTX-2.3 Depth Anything V2 (3D Parallax)",
                "model_id": "ltx23",
                "params": {"stage1_mode": "dev", "stage1_steps": 25, "stage1_cfg": 3.0, "control_mode": "depth", "ic_lora_strength": 1.0, "guide_strength": 1.0},
            },
            {
                "label": "C: LTX-2.3 Depth+Canny Hybrid",
                "model_id": "ltx23",
                "params": {"stage1_mode": "dev", "stage1_steps": 25, "stage1_cfg": 3.0, "control_mode": "canny_depth", "canny_low": 0.22, "canny_high": 0.55},
            },
        ],
    },
    "ltx_vda_depth_showdown": {
        "id": "ltx_vda_depth_showdown",
        "name": "Pilot 1: Canny vs DAV2 CPU vs Video Depth Anything (GPU)",
        "stage": "video",
        "description": "4-way A/B benchmark testing temporally consistent Video Depth Anything (Small, GPU Docker worker) and VDA+Canny Hybrid against Canny and DAV2 CPU Depth on LTX-2.3.",
        "variants": [
            {
                "label": "A: Canny Baseline (0.18/0.45)",
                "model_id": "ltx23",
                "params": {"stage1_mode": "dev", "stage1_steps": 25, "stage1_cfg": 3.0, "control_mode": "canny", "canny_low": 0.18, "canny_high": 0.45},
            },
            {
                "label": "B: DAV2 ONNX Depth (CPU)",
                "model_id": "ltx23",
                "params": {"stage1_mode": "dev", "stage1_steps": 25, "stage1_cfg": 3.0, "control_mode": "depth", "ic_lora_strength": 1.0, "guide_strength": 1.0},
            },
            {
                "label": "C: VDA-Small Temporal Depth (GPU)",
                "model_id": "ltx23",
                "params": {"stage1_mode": "dev", "stage1_steps": 25, "stage1_cfg": 3.0, "control_mode": "vda_depth", "ic_lora_strength": 1.0, "guide_strength": 1.0},
            },
            {
                "label": "D: VDA-Small + Canny Hybrid (GPU)",
                "model_id": "ltx23",
                "params": {"stage1_mode": "dev", "stage1_steps": 25, "stage1_cfg": 3.0, "control_mode": "vda_canny_depth", "canny_low": 0.22, "canny_high": 0.55, "ic_lora_strength": 1.0, "guide_strength": 1.0},
            },
        ],
    },
    "ltx_distilled_nag_vs_dev": {
        "id": "ltx_distilled_nag_vs_dev",
        "name": "LTX-2.3 Distilled + NAG vs Full Dev",
        "stage": "video",
        "description": "Tests ComfyUI core NAGuidance on fast 8-step Distilled LTX-2.3 (restoring negative-prompt steering at cfg=1.0) against 25-step Full Dev.",
        "variants": [
            {
                "label": "A: Distilled + NAG Balanced (5.0)",
                "model_id": "ltx23",
                "params": {"stage1_mode": "distilled", "use_nag": True, "nag_scale": 5.0, "nag_alpha": 0.5, "nag_tau": 1.5},
            },
            {
                "label": "B: Distilled + NAG Strong (8.0)",
                "model_id": "ltx23",
                "params": {"stage1_mode": "distilled", "use_nag": True, "nag_scale": 8.0, "nag_alpha": 0.65, "nag_tau": 1.5},
            },
            {
                "label": "C: Full Dev Baseline (25s STG)",
                "model_id": "ltx23",
                "params": {"stage1_mode": "dev", "stage1_steps": 25, "stage1_cfg": 3.0},
            },
        ],
    },
    "ltx_canny_calibration": {
        "id": "ltx_canny_calibration",
        "name": "LTX-2.3 Canny & IC-LoRA Control Calibration",
        "stage": "video",
        "description": "Tests loose vs balanced vs strict Canny edge filtering + IC-LoRA strength to minimize ghosting and preserve motion.",
        "variants": [
            {
                "label": "A: Loose Organic (0.14/0.38, ic=0.85)",
                "model_id": "ltx23",
                "params": {"stage1_mode": "dev", "stage1_steps": 25, "stage1_cfg": 3.0, "canny_low": 0.14, "canny_high": 0.38, "ic_lora_strength": 0.85, "guide_strength": 0.90},
            },
            {
                "label": "B: Balanced Default (0.18/0.45, ic=1.0)",
                "model_id": "ltx23",
                "params": {"stage1_mode": "dev", "stage1_steps": 25, "stage1_cfg": 3.0, "canny_low": 0.18, "canny_high": 0.45, "ic_lora_strength": 1.0, "guide_strength": 1.0},
            },
            {
                "label": "C: Strict Clean Sky (0.28/0.60, ic=1.0)",
                "model_id": "ltx23",
                "params": {"stage1_mode": "dev", "stage1_steps": 25, "stage1_cfg": 3.2, "canny_low": 0.28, "canny_high": 0.60, "ic_lora_strength": 1.0, "guide_strength": 0.95},
            },
        ],
    },
    "video_model_showdown": {
        "id": "video_model_showdown",
        "name": "LTX-2.3 vs MiniMax H3 FFP vs Wan 2.2 VACE",
        "stage": "video",
        "description": "Compares quality and speed across LTX-2.3 Dev, MiniMax H3 FFP v1.0, and Wan 2.2 Fun VACE 14B.",
        "variants": [
            {
                "label": "A: LTX-2.3 Dev (25s, cfg=3.0)",
                "model_id": "ltx23",
                "params": {"stage1_mode": "dev", "stage1_steps": 25, "stage1_cfg": 3.0, "canny_low": 0.20, "canny_high": 0.48},
            },
            {
                "label": "B: MiniMax H3 FFP v1.0 (LightX2V 8s, Multi-Ref)",
                "model_id": "minimax_h3",
                "params": {"h3_mode": "ffp", "turbo_lora": "lightx2v_silver_8s", "steps": 8, "shift_video": 10.0, "task_lora_strength": 1.0, "quality_lora": "none", "quality_lora_strength": 0.45, "use_char_sheets": True, "lms_repair_pass": False, "megapixels": 0.65},
            },
            {
                "label": "C: Wan 2.2 Fun VACE 14B",
                "model_id": "wan22_vace",
                "params": {
                    "steps": 20,
                    "high_end_step": 10,
                    "wan_shift": 8.0,
                    "cfg": 5.0,
                    "vace_strength": 0.80,
                    "canny_low": 0.24,
                    "canny_high": 0.55,
                    "pin_frame0": True,
                    "stabilize_exposure": True,
                },
            },
        ],
    },
    "minimax_h3_mode_showdown": {
        "id": "minimax_h3_mode_showdown",
        "name": "MiniMax H3 Suite: FFP vs FFP+LMS vs Style vs Motion",
        "stage": "video",
        "description": "Benchmarks Alissonerdx MiniMax H3 LoRAs (FFP v1.0, FFP + LMS Repair Pass, Style Transfer v1.0, and Motion Transfer v1.0) on your RTX PRO 6000.",
        "variants": [
            {
                "label": "A: H3 LightX2V 8s FFP (Clean Default)",
                "model_id": "minimax_h3",
                "params": {"h3_mode": "ffp", "turbo_lora": "lightx2v_silver_8s", "steps": 8, "shift_video": 10.0, "task_lora_strength": 1.0, "quality_lora": "none", "quality_lora_strength": 0.45, "use_char_sheets": True, "lms_repair_pass": False, "megapixels": 0.65},
            },
            {
                "label": "B: H3 LightX2V 8s + DaSiWa Combat (0.40)",
                "model_id": "minimax_h3",
                "params": {"h3_mode": "ffp", "turbo_lora": "lightx2v_silver_8s", "steps": 8, "shift_video": 10.0, "task_lora_strength": 1.0, "quality_lora": "motion_combat", "quality_lora_strength": 0.40, "use_char_sheets": True, "lms_repair_pass": False, "megapixels": 0.65},
            },
            {
                "label": "C: H3 LightX2V 8s + Cinematic V1 (0.50)",
                "model_id": "minimax_h3",
                "params": {"h3_mode": "ffp", "turbo_lora": "lightx2v_silver_8s", "steps": 8, "shift_video": 10.0, "task_lora_strength": 1.0, "quality_lora": "cinematic_v1", "quality_lora_strength": 0.50, "use_char_sheets": True, "lms_repair_pass": False, "megapixels": 0.65},
            },
            {
                "label": "D: H3 LightX2V 8s Motion Transfer (Multi-Ref)",
                "model_id": "minimax_h3",
                "params": {"h3_mode": "motion_transfer", "turbo_lora": "lightx2v_silver_8s", "steps": 8, "shift_video": 10.0, "task_lora_strength": 1.0, "quality_lora": "none", "quality_lora_strength": 0.45, "use_char_sheets": True, "lms_repair_pass": False, "megapixels": 0.65},
            },
        ],
    },
    "multi_anchor_showdown": {
        "id": "multi_anchor_showdown",
        "name": "Multi-Keyframe Anchor Showdown (Start vs Start+End)",
        "stage": "video",
        "description": "Benchmarks single Start keyframe vs FLUX.2-chained Start+End anchors on both LTX-2.3 and Wan 2.2 in 1 batched Astra call.",
        "variants": [
            {
                "label": "A: LTX-2.3 Start-Only",
                "model_id": "ltx23",
                "params": {"stage1_mode": "dev", "stage1_steps": 25, "stage1_cfg": 3.0, "canny_low": 0.18, "canny_high": 0.45, "anchor_mode": "start_only"},
            },
            {
                "label": "B: LTX-2.3 Start+End (0.75)",
                "model_id": "ltx23",
                "params": {"stage1_mode": "dev", "stage1_steps": 25, "stage1_cfg": 3.0, "canny_low": 0.18, "canny_high": 0.45, "anchor_mode": "start_end", "anchor_strength": 0.75},
            },
            {
                "label": "C: Wan 2.2 Start-Only",
                "model_id": "wan22_vace",
                "params": {
                    "steps": 20,
                    "high_end_step": 10,
                    "wan_shift": 8.0,
                    "cfg": 5.0,
                    "vace_strength": 0.80,
                    "canny_low": 0.24,
                    "canny_high": 0.55,
                    "pin_frame0": True,
                    "stabilize_exposure": True,
                    "anchor_mode": "start_only",
                },
            },
            {
                "label": "D: Wan 2.2 Start+End Ref (0.65)",
                "model_id": "wan22_vace",
                "params": {
                    "steps": 20,
                    "high_end_step": 10,
                    "wan_shift": 8.0,
                    "cfg": 5.0,
                    "vace_strength": 0.80,
                    "canny_low": 0.24,
                    "canny_high": 0.55,
                    "pin_frame0": True,
                    "stabilize_exposure": True,
                    "anchor_mode": "start_end",
                    "anchor_strength": 0.65,
                },
            },
        ],
    },
    "wan_lighting_fix": {
        "id": "wan_lighting_fix",
        "name": "Wan 2.2 Lighting & Exposure Calibration",
        "stage": "video",
        "description": "Benchmarks Wan 2.2 shift (8.0 vs 5.0), 2-frame Pin F0 anchor, temporal exposure lock, and fixed Dual-Ref Start+End in 1 Astra call.",
        "variants": [
            {
                "label": "A: Wan Shift 8.0 + Pin F0",
                "model_id": "wan22_vace",
                "params": {
                    "steps": 20,
                    "high_end_step": 10,
                    "wan_shift": 8.0,
                    "cfg": 5.0,
                    "vace_strength": 0.80,
                    "canny_low": 0.24,
                    "canny_high": 0.55,
                    "pin_frame0": True,
                    "stabilize_exposure": False,
                    "anchor_mode": "start_only",
                },
            },
            {
                "label": "B: Wan Shift 5.0 + Pin F0",
                "model_id": "wan22_vace",
                "params": {
                    "steps": 20,
                    "high_end_step": 10,
                    "wan_shift": 5.0,
                    "cfg": 5.0,
                    "vace_strength": 0.80,
                    "canny_low": 0.24,
                    "canny_high": 0.55,
                    "pin_frame0": True,
                    "stabilize_exposure": False,
                    "anchor_mode": "start_only",
                },
            },
            {
                "label": "C: Wan Shift 8.0 + Pin F0 + ExpLock",
                "model_id": "wan22_vace",
                "params": {
                    "steps": 20,
                    "high_end_step": 10,
                    "wan_shift": 8.0,
                    "cfg": 5.0,
                    "vace_strength": 0.80,
                    "canny_low": 0.24,
                    "canny_high": 0.55,
                    "pin_frame0": True,
                    "stabilize_exposure": True,
                    "anchor_mode": "start_only",
                },
            },
            {
                "label": "D: Wan Fixed Dual-Ref Start+End",
                "model_id": "wan22_vace",
                "params": {
                    "steps": 20,
                    "high_end_step": 10,
                    "wan_shift": 8.0,
                    "cfg": 5.0,
                    "vace_strength": 0.80,
                    "canny_low": 0.24,
                    "canny_high": 0.55,
                    "pin_frame0": True,
                    "stabilize_exposure": True,
                    "anchor_mode": "start_end",
                    "anchor_strength": 0.65,
                },
            },
        ],
    },
}


def _load_font(size: int = 15):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Strict Parameter Clamping & Delta Hygiene
# ---------------------------------------------------------------------------


def default_params_for_model(stage: str, model_id: str) -> Dict[str, Any]:
    bucket = "image" if stage == "keyframe" else "video"
    for spec in workflows.MODEL_CATALOG.get(bucket, []):
        if spec["id"] == model_id:
            return dict(spec.get("default_params") or {})
    return {}


def clamp_dojo_params(stage: str, model_id: str, raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Sanitize and clamp model parameters into safe, verified ComfyUI bounds."""
    base = default_params_for_model(stage, model_id)
    src = dict(base)
    if isinstance(raw, dict):
        src.update({k: v for k, v in raw.items() if v is not None})

    out: Dict[str, Any] = {}
    if "seed" in src:
        try:
            out["seed"] = max(1, min(2_147_483_647, int(src["seed"])))
        except (TypeError, ValueError):
            out["seed"] = int(base.get("seed", 42))

    if stage == "keyframe":
        if model_id == "qwen_edit_2511":
            out["steps"] = max(16, min(42, int(src.get("steps", 30))))
            out["cfg"] = round(max(2.5, min(7.0, float(src.get("cfg", 4.5)))), 2)
            out["denoise"] = round(max(0.65, min(1.0, float(src.get("denoise", 1.0)))), 2)
        else:
            out["steps"] = max(18, min(42, int(src.get("steps", 28))))
            out["guidance"] = round(max(2.0, min(6.5, float(src.get("guidance", 4.0)))), 2)
        return out

    # Video stage
    anchor_mode = str(src.get("anchor_mode", "start_only")).strip().lower()
    if anchor_mode not in ("auto", "start_only", "start_end", "start_mid_end"):
        anchor_mode = "start_only"
    anchor_strength = round(max(0.35, min(0.95, float(src.get("anchor_strength", 0.75)))), 2)
    ctrl_mode = str(src.get("control_mode", "canny")).strip().lower()
    if ctrl_mode not in ("canny", "depth", "canny_depth", "vda_depth", "vda_canny_depth"):
        ctrl_mode = "canny"
    cw_mode = str(src.get("context_windows", "auto")).strip().lower()
    if cw_mode not in ("auto", "on", "off"):
        cw_mode = "auto"

    if model_id == "minimax_h3":
        h3_mode = str(src.get("h3_mode", "ffp")).strip().lower()
        if h3_mode not in ("ffp", "motion_transfer", "style_transfer", "fun_control"):
            h3_mode = "ffp"
        turbo_lora = workflows.resolve_minimax_h3_turbo_lora(src.get("turbo_lora"))
        raw_q = str(src.get("quality_lora", "none")).strip().lower()
        quality_lora = raw_q if raw_q in ("none", "motion_combat", "cinematic_v1") else "none"
        default_steps = 8 if turbo_lora == "lightx2v_silver_8s" else 6
        default_shift_v = 10.0 if turbo_lora == "lightx2v_silver_8s" else 12.0
        steps = max(4, min(12, int(src.get("steps", default_steps)))) if turbo_lora == "lightx2v_silver_8s" else (8 if int(src.get("steps", 6)) >= 8 else 6)
        rsize = "max" if str(src.get("ref_image_size", "match")).strip().lower() == "max" else "match"
        out.update(
            {
                "h3_mode": h3_mode,
                "turbo_lora": turbo_lora,
                "steps": steps,
                "shift_video": round(max(4.0, min(20.0, float(src.get("shift_video", default_shift_v)))), 2),
                "shift_audio": round(max(1.0, min(10.0, float(src.get("shift_audio", 3.0)))), 2),
                "task_lora_strength": round(max(0.40, min(1.25, float(src.get("task_lora_strength", 1.0)))), 2),
                "quality_lora": quality_lora,
                "quality_lora_strength": round(max(0.0, min(1.0, float(src.get("quality_lora_strength", 0.45)))), 2),
                "ref_image_size": rsize,
                "use_char_sheets": bool(src.get("use_char_sheets", True)),
                "lms_repair_pass": bool(src.get("lms_repair_pass", False)),
                "megapixels": round(max(0.35, min(1.50, float(src.get("megapixels", 0.65)))), 2),
            }
        )
        return out

    if model_id == "wan22_vace":
        steps = max(14, min(30, int(src.get("steps", 20))))
        high_end = max(6, min(steps - 3, int(src.get("high_end_step", 10))))
        wan_shift = round(max(4.0, min(12.0, float(src.get("wan_shift", 8.0)))), 2)
        clow = round(max(0.10, min(0.45, float(src.get("canny_low", 0.24)))), 2)
        chigh = round(max(clow + 0.12, min(0.80, float(src.get("canny_high", 0.55)))), 2)
        out.update(
            {
                "steps": steps,
                "high_end_step": high_end,
                "wan_shift": wan_shift,
                "cfg": round(max(3.0, min(7.0, float(src.get("cfg", 5.0)))), 2),
                "vace_strength": round(max(0.50, min(1.0, float(src.get("vace_strength", 0.80)))), 2),
                "canny_low": clow,
                "canny_high": chigh,
                "control_mode": ctrl_mode,
                "context_windows": cw_mode,
                "pin_frame0": bool(src.get("pin_frame0", True)),
                "stabilize_exposure": bool(src.get("stabilize_exposure", True)),
                "normalize_latent_start": bool(src.get("normalize_latent_start", True)),
                "anchor_mode": anchor_mode,
                "anchor_strength": anchor_strength,
            }
        )
        return out

    # LTX-2.3
    mode = str(src.get("stage1_mode", "dev")).strip().lower()
    if mode not in ("dev", "distilled"):
        mode = "dev"
    clow = round(max(0.08, min(0.42, float(src.get("canny_low", 0.18)))), 2)
    chigh = round(max(clow + 0.12, min(0.80, float(src.get("canny_high", 0.45)))), 2)
    out.update(
        {
            "stage1_mode": mode,
            "stage1_steps": max(15, min(36, int(src.get("stage1_steps", 25)))),
            "stage1_cfg": round(max(1.8, min(5.0, float(src.get("stage1_cfg", 3.0)))), 2),
            "use_nag": bool(src.get("use_nag", True)),
            "nag_scale": round(max(1.0, min(15.0, float(src.get("nag_scale", 5.0)))), 2),
            "nag_alpha": round(max(0.1, min(1.0, float(src.get("nag_alpha", 0.5)))), 2),
            "nag_tau": round(max(1.0, min(4.0, float(src.get("nag_tau", 1.5)))), 2),
            "control_mode": ctrl_mode,
            "context_windows": cw_mode,
            "two_stage_upscale": bool(src.get("two_stage_upscale", True)),
            "ic_lora_strength": round(max(0.55, min(1.20, float(src.get("ic_lora_strength", 1.0)))), 2),
            "guide_strength": round(max(0.55, min(1.20, float(src.get("guide_strength", 1.0)))), 2),
            "canny_low": clow,
            "canny_high": chigh,
            "frame0_s1_strength": round(max(0.50, min(1.0, float(src.get("frame0_s1_strength", 0.9)))), 2),
            "frame0_s2_strength": round(max(0.60, min(1.0, float(src.get("frame0_s2_strength", 1.0)))), 2),
            "anchor_mode": anchor_mode,
            "anchor_strength": anchor_strength,
        }
    )
    return out


# ---------------------------------------------------------------------------
# Zero-Cost Local Objective Metrics (OpenCV / NumPy)
# ---------------------------------------------------------------------------


def _edge_iou(bgr_a: np.ndarray, bgr_b: np.ndarray) -> float:
    """Compute dilated Canny edge alignment IoU in [0, 1] between two frames."""
    h, w = 240, 320
    ga = cv2.cvtColor(cv2.resize(bgr_a, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(cv2.resize(bgr_b, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    ea = cv2.Canny(ga, 60, 140)
    eb = cv2.Canny(gb, 60, 140)
    kernel = np.ones((3, 3), np.uint8)
    da = cv2.dilate(ea, kernel, iterations=1) > 0
    db = cv2.dilate(eb, kernel, iterations=1) > 0
    union = int(np.logical_or(da, db).sum())
    if union == 0:
        return 1.0
    inter = int(np.logical_and(da, db).sum())
    return round(float(inter) / float(union), 3)


def _frame_sharpness(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    val = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return round(min(100.0, val / 15.0), 1)


def _frame_ssim(bgr_a: np.ndarray, bgr_b: np.ndarray) -> float:
    """Fast grayscale structural similarity (SSIM) in [-1, 1] at 240x180."""
    ga = cv2.cvtColor(cv2.resize(bgr_a, (240, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(cv2.resize(bgr_b, (240, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(ga, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(gb, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = cv2.GaussianBlur(ga * ga, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(gb * gb, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(ga * gb, (11, 11), 1.5) - mu1_mu2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
    return round(float(np.clip(np.mean(num / den), 0.0, 1.0)), 3)


def _compute_flow_warp_error(bgr_frames: Sequence[np.ndarray]) -> float:
    """
    Motion-compensated temporal flicker via OpenCV DIS Optical Flow (0 VRAM, CPU).
    Warps frame t onto frame t+1 using dense optical flow and measures mean photometric
    residual (0..255). Smooth camera pans score near 0 while genuine texture shimmer spikes.
    """
    if len(bgr_frames) < 2:
        return 0.0
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    w, h = 240, 180
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    errors: List[float] = []
    prev_small = cv2.resize(bgr_frames[0], (w, h), interpolation=cv2.INTER_AREA)
    prev_gray = cv2.cvtColor(prev_small, cv2.COLOR_BGR2GRAY)
    for fr in bgr_frames[1:]:
        cur_small = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
        cur_gray = cv2.cvtColor(cur_small, cv2.COLOR_BGR2GRAY)
        # Flow from cur -> prev so remap pulls prev pixels into cur coordinates
        flow = dis.calc(cur_gray, prev_gray, None)
        map_x = (grid_x + flow[:, :, 0]).astype(np.float32)
        map_y = (grid_y + flow[:, :, 1]).astype(np.float32)
        warped_prev = cv2.remap(prev_small, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        err = float(np.abs(cur_small.astype(np.float32) - warped_prev.astype(np.float32)).mean())
        errors.append(err)
        prev_small = cur_small
        prev_gray = cur_gray
    return round(float(np.mean(errors)), 2) if errors else 0.0


_PYIQA_LOCK = None
_PYIQA_METRICS: Dict[str, Any] = {}
_PYIQA_DISABLED: bool = False


def _get_pyiqa_metric(name: str) -> Any:
    """Lazy CPU-only pyiqa metric loader (0 VRAM contention with ComfyUI/vLLM)."""
    global _PYIQA_LOCK, _PYIQA_DISABLED
    import os
    import threading
    from . import config

    if _PYIQA_DISABLED or config.VIDEEPO_OFFLINE or os.environ.get("VIDEEPO_DISABLE_PYIQA", "") == "1":
        return None
    if name in _PYIQA_METRICS:
        return _PYIQA_METRICS[name]
    if _PYIQA_LOCK is None:
        _PYIQA_LOCK = threading.Lock()
    with _PYIQA_LOCK:
        if name in _PYIQA_METRICS:
            return _PYIQA_METRICS[name]
        try:
            import pyiqa
            import torch

            metric = pyiqa.create_metric(name, device=torch.device("cpu"))
            _PYIQA_METRICS[name] = metric
            return metric
        except Exception:
            _PYIQA_DISABLED = True
            return None


def _bgr_to_torch_tensor(bgr: np.ndarray, max_dim: int = 384):
    import torch

    h, w = bgr.shape[:2]
    if max(h, w) > max_dim:
        sc = float(max_dim) / float(max(h, w))
        bgr = cv2.resize(bgr, (max(16, int(w * sc)), max(16, int(h * sc))), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)


def _compute_pyiqa_scores(
    ren_bgr: np.ndarray,
    src_bgr: Optional[np.ndarray] = None,
    use_neural_iqa: bool = True,
) -> Dict[str, float]:
    """Compute optional CPU-only pyiqa MUSIQ (aesthetic/technical quality) & LPIPS perceptual distance."""
    if not use_neural_iqa:
        return {}
    scores: Dict[str, float] = {}
    try:
        import torch

        with torch.no_grad():
            ren_t = _bgr_to_torch_tensor(ren_bgr, max_dim=384)
            musiq = _get_pyiqa_metric("musiq")
            if musiq is not None:
                val = float(musiq(ren_t).item())
                scores["musiq_score"] = round(max(0.0, min(100.0, val)), 2)
            if src_bgr is not None:
                lpips_m = _get_pyiqa_metric("lpips")
                if lpips_m is not None:
                    src_resized = cv2.resize(src_bgr, (ren_bgr.shape[1], ren_bgr.shape[0]), interpolation=cv2.INTER_AREA)
                    src_t = _bgr_to_torch_tensor(src_resized, max_dim=384)
                    val_l = float(lpips_m(ren_t, src_t).item())
                    scores["lpips_distance"] = round(max(0.0, val_l), 3)
    except Exception:
        pass
    return scores


def compute_composite_local_score(stage: str, metrics: Dict[str, Any]) -> float:
    """
    Deterministic 0.0-10.0 local composite quality score for Dojo ranking and catastrophic
    trial auto-pruning (saves GPT-6.3 Astra VLM quota when a render collapses).
    """
    if not metrics:
        return 5.0
    parts: List[Tuple[float, float]] = []  # (score_0_10, weight)

    edge_iou = metrics.get("edge_iou")
    if isinstance(edge_iou, (int, float)):
        # Healthy restyled V2V typically lands around 0.25..0.75 dilated edge IoU
        parts.append((min(10.0, max(0.0, (float(edge_iou) / 0.55) * 8.5)), 1.4))

    sharp = metrics.get("sharpness")
    if isinstance(sharp, (int, float)):
        parts.append((min(10.0, max(0.0, (float(sharp) / 35.0) * 8.5)), 1.0))

    musiq = metrics.get("musiq_score")
    if isinstance(musiq, (int, float)):
        # MUSIQ ~20..80 -> 0..10
        parts.append((min(10.0, max(0.0, ((float(musiq) - 18.0) / 58.0) * 10.0)), 1.5))

    if stage == "keyframe":
        dino_sem = metrics.get("dino_semantic_sim")
        if isinstance(dino_sem, (int, float)):
            parts.append((min(10.0, max(0.0, float(dino_sem) * 10.0)), 1.5))
        lpips_d = metrics.get("lpips_distance")
        if isinstance(lpips_d, (int, float)):
            parts.append((min(10.0, max(0.0, (1.0 - float(lpips_d)) * 10.0)), 1.0))
    else:
        dino_c = metrics.get("dino_subject_consistency")
        if isinstance(dino_c, (int, float)):
            # 0.65 -> 3.0, 0.95 -> 9.8
            parts.append((min(10.0, max(0.0, ((float(dino_c) - 0.50) / 0.48) * 10.0)), 2.2))
        dino_a = metrics.get("dino_anchor_retention")
        if isinstance(dino_a, (int, float)):
            parts.append((min(10.0, max(0.0, ((float(dino_a) - 0.45) / 0.50) * 10.0)), 1.6))
        warp = metrics.get("flow_warp_error")
        if isinstance(warp, (int, float)):
            # <= 3.0 excellent (9.5+), >= 22.0 severe flicker/morphing (1.0)
            parts.append((min(10.0, max(0.0, 10.0 - (float(warp) / 2.4))), 2.0))
        c_stab = metrics.get("color_stability")
        if isinstance(c_stab, (int, float)):
            parts.append((min(10.0, max(0.0, float(c_stab) * 10.0)), 1.2))
        flash = metrics.get("opening_flash_delta")
        if isinstance(flash, (int, float)):
            parts.append((min(10.0, max(0.0, 10.0 - max(0.0, float(flash) - 3.0) * 0.45)), 1.0))

    if not parts:
        return 5.0
    total_w = sum(w for _, w in parts)
    return round(sum(s * w for s, w in parts) / max(total_w, 1e-6), 2)


def should_auto_prune_trial(
    stage: str,
    agg_metrics: Dict[str, Any],
    threshold: float = 3.5,
) -> Tuple[bool, str]:
    """
    Determine whether a candidate Dojo trial is catastrophically broken locally and should
    be pruned before spending a GPT-6.3 Astra multimodal call.
    """
    if threshold <= 0.0 or not agg_metrics:
        return False, ""
    lscore = agg_metrics.get("local_quality_score")
    if not isinstance(lscore, (int, float)):
        lscore = compute_composite_local_score(stage, agg_metrics)
    if float(lscore) < float(threshold):
        reasons = [f"local_quality_score={lscore:.2f} < {threshold:.2f}"]
        if isinstance(agg_metrics.get("flow_warp_error"), (int, float)) and agg_metrics["flow_warp_error"] > 18.0:
            reasons.append(f"high flow_warp_error={agg_metrics['flow_warp_error']}")
        if isinstance(agg_metrics.get("dino_subject_consistency"), (int, float)) and agg_metrics["dino_subject_consistency"] < 0.65:
            reasons.append(f"low dino_subject_consistency={agg_metrics['dino_subject_consistency']}")
        if isinstance(agg_metrics.get("opening_flash_delta"), (int, float)) and agg_metrics["opening_flash_delta"] > 18.0:
            reasons.append(f"severe opening_flash_delta={agg_metrics['opening_flash_delta']}")
        return True, "; ".join(reasons)
    return False, ""


def compute_keyframe_metrics(
    source_kf: Path,
    rendered_kf: Path,
    use_neural_iqa: bool = True,
) -> Dict[str, Any]:
    """Compute objective structural, tonal, DINOv2 semantic, and optional pyiqa metrics for a keyframe."""
    if not source_kf.is_file() or not rendered_kf.is_file():
        return {}
    src = cv2.imread(str(source_kf))
    ren = cv2.imread(str(rendered_kf))
    if src is None or ren is None:
        return {}
    src_lab = cv2.cvtColor(cv2.resize(src, (320, 240)), cv2.COLOR_BGR2LAB).astype(np.float32)
    ren_lab = cv2.cvtColor(cv2.resize(ren, (320, 240)), cv2.COLOR_BGR2LAB).astype(np.float32)
    luma_shift = round(float(abs(ren_lab[:, :, 0].mean() - src_lab[:, :, 0].mean())), 2)
    hsv = cv2.cvtColor(cv2.resize(ren, (320, 240)), cv2.COLOR_BGR2HSV)
    chroma = round(float(hsv[:, :, 1].mean()) / 255.0, 3)
    out: Dict[str, Any] = {
        "edge_iou": _edge_iou(src, ren),
        "ssim_score": _frame_ssim(src, ren),
        "sharpness": _frame_sharpness(ren),
        "luma_shift": luma_shift,
        "chroma_richness": chroma,
    }
    try:
        src_dino = embedder.compute_dinov2_embedding_from_rgb(cv2.cvtColor(src, cv2.COLOR_BGR2RGB), allow_download=False)
        ren_dino = embedder.compute_dinov2_embedding_from_rgb(cv2.cvtColor(ren, cv2.COLOR_BGR2RGB), allow_download=False)
        if src_dino is not None and ren_dino is not None:
            out["dino_semantic_sim"] = round(embedder.cosine_sim(src_dino, ren_dino), 3)
    except Exception:
        pass
    out.update(_compute_pyiqa_scores(ren, src_bgr=src, use_neural_iqa=use_neural_iqa))
    out["local_quality_score"] = compute_composite_local_score("keyframe", out)
    return out


def _sample_video_frames(video_path: Path, count: int = 5) -> List[np.ndarray]:
    if not video_path.is_file():
        return []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    frames: List[np.ndarray] = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            return []
        n = min(count, total)
        indices = [0] if n == 1 else sorted({int(round(i * (total - 1) / float(n - 1))) for i in range(n)})
        for fi in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                frames.append(bgr)
    finally:
        cap.release()
    return frames


def compute_video_metrics(
    source_clip: Path,
    rendered_clip: Path,
    use_neural_iqa: bool = True,
) -> Dict[str, Any]:
    """
    Compute objective structure, DIS optical-flow motion-compensated temporal flicker,
    opening flash delta, DINOv2 subject consistency, and optional pyiqa MUSIQ quality.
    """
    src_frames = _sample_video_frames(source_clip, count=5)
    ren_frames = _sample_video_frames(rendered_clip, count=8)
    if not ren_frames:
        return {}

    edge_scores: List[float] = []
    ssim_scores: List[float] = []
    if src_frames:
        pair_n = min(len(src_frames), len(ren_frames))
        for i in range(pair_n):
            ri = int(round(i * (len(ren_frames) - 1) / float(max(1, pair_n - 1))))
            si = int(round(i * (len(src_frames) - 1) / float(max(1, pair_n - 1))))
            edge_scores.append(_edge_iou(src_frames[si], ren_frames[ri]))
            ssim_scores.append(_frame_ssim(src_frames[si], ren_frames[ri]))

    flicker_diffs: List[float] = []
    lab_drifts: List[float] = []
    luma_means: List[float] = []
    prev_small = None
    prev_lab_mean = None
    for fr in ren_frames:
        small = cv2.resize(fr, (240, 180), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_mean = lab.reshape(-1, 3).mean(axis=0)
        luma_means.append(float(lab_mean[0]))
        if prev_small is not None:
            diff = float(np.abs(small.astype(np.float32) - prev_small.astype(np.float32)).mean())
            flicker_diffs.append(diff)
            lab_drifts.append(float(np.linalg.norm(lab_mean - prev_lab_mean)))
        prev_small = small
        prev_lab_mean = lab_mean

    avg_flicker = round(float(np.mean(flicker_diffs)), 2) if flicker_diffs else 0.0
    avg_lab_drift = round(float(np.mean(lab_drifts)), 2) if lab_drifts else 0.0
    color_stability = round(max(0.0, min(1.0, 1.0 - (avg_lab_drift / 30.0))), 3)
    avg_sharp = round(float(np.mean([_frame_sharpness(fr) for fr in ren_frames[:4]])), 1)
    flow_warp = _compute_flow_warp_error(ren_frames)

    # Opening exposure flash delta (comparing opening 2 samples vs clip-body median L*)
    if len(luma_means) >= 4:
        body_med = float(np.median(luma_means[2:]))
        opening_flash = round(max(abs(luma_means[0] - body_med), abs(luma_means[1] - body_med)), 2)
    else:
        opening_flash = 0.0

    metrics: Dict[str, Any] = {
        "edge_iou": round(float(np.mean(edge_scores)), 3) if edge_scores else 0.0,
        "ssim_score": round(float(np.mean(ssim_scores)), 3) if ssim_scores else 0.0,
        "temporal_flicker": avg_flicker,
        "flow_warp_error": flow_warp,
        "opening_flash_delta": opening_flash,
        "color_stability": color_stability,
        "sharpness": avg_sharp,
    }
    # VBench-style DINOv2 temporal subject consistency & Frame-0 anchor retention (CPU ONNX, 0 VRAM)
    try:
        dino_vecs = []
        for fr in ren_frames:
            v = embedder.compute_dinov2_embedding_from_rgb(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), allow_download=False)
            if v is None:
                dino_vecs = []
                break
            dino_vecs.append(v)
        if len(dino_vecs) >= 2:
            adj_sims = [embedder.cosine_sim(dino_vecs[i], dino_vecs[i + 1]) for i in range(len(dino_vecs) - 1)]
            anchor_sims = [embedder.cosine_sim(dino_vecs[0], dino_vecs[i]) for i in range(1, len(dino_vecs))]
            metrics["dino_subject_consistency"] = round(float(np.mean(adj_sims)), 3)
            metrics["dino_anchor_retention"] = round(float(np.mean(anchor_sims)), 3)
    except Exception:
        pass

    # Optional CPU pyiqa MUSIQ score on representative mid-clip frame
    mid_fr = ren_frames[len(ren_frames) // 2]
    metrics.update(_compute_pyiqa_scores(mid_fr, src_bgr=None, use_neural_iqa=use_neural_iqa))
    metrics["local_quality_score"] = compute_composite_local_score("video", metrics)
    return metrics


def aggregate_local_metrics(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    valid = [m for m in items if isinstance(m, dict) and m]
    if not valid:
        return {}
    keys = sorted({k for m in valid for k in m.keys()})
    agg: Dict[str, Any] = {}
    for k in keys:
        vals = [float(m[k]) for m in valid if isinstance(m.get(k), (int, float))]
        if vals:
            agg[k] = round(sum(vals) / len(vals), 3)
    return agg


# ---------------------------------------------------------------------------
# Anchored Multi-Chunk Comparison Sheet Composers for GPT-6.3 Astra
# ---------------------------------------------------------------------------


def _fit_tile(pil_img: Image.Image, w: int, h: int) -> Image.Image:
    im = pil_img.convert("RGB")
    im.thumbnail((w, h), Image.Resampling.LANCZOS)
    bg = Image.new("RGB", (w, h), (8, 10, 16))
    bg.paste(im, ((w - im.size[0]) // 2, (h - im.size[1]) // 2))
    return bg


def _sample_pil_frames(video_path: Path, n: int = 4) -> List[Image.Image]:
    bgrs = _sample_video_frames(video_path, count=n)
    return [Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)) for b in bgrs]


def build_dojo_pairwise_sheet(
    stage: str,
    benchmark_entries: List[Dict[str, Any]],
    out_path: Path,
    champion_label: Optional[str] = None,
    candidate_label: str = "NEW CANDIDATE",
    n_video_frames: int = 4,
) -> Path:
    """
    Build an anchored multi-chunk comparison sheet for GPT-6.3 Astra:
      - Keyframe stage: per chunk row = [ORIGINAL SOURCE] | [CURRENT CHAMPION (optional)] | [NEW CANDIDATE]
      - Video stage: per chunk block = Row 1 SOURCE (T1..T4), Row 2 CHAMPION (optional), Row 3 CANDIDATE
    Each entry dict: {chunk_index, source_path, champion_path (optional), candidate_path}
    """
    has_champ = any(e.get("champion_path") and Path(e["champion_path"]).is_file() for e in benchmark_entries)
    font = _load_font(15)
    pad = 8
    header_h = 26

    if stage == "keyframe":
        cols = 3 if has_champ else 2
        tile_w, tile_h = 440, 310
        row_h = header_h + tile_h
        canvas_w = cols * tile_w + (cols + 1) * pad
        canvas_h = len(benchmark_entries) * (row_h + pad) + pad
        canvas = Image.new("RGB", (canvas_w, max(120, canvas_h)), (12, 15, 24))
        draw = ImageDraw.Draw(canvas)

        for r_idx, entry in enumerate(benchmark_entries):
            cidx = int(entry["chunk_index"])
            y0 = pad + r_idx * (row_h + pad)
            slots: List[Tuple[str, Tuple[int, int, int], Optional[Path]]] = [
                (f"CHUNK #{cidx:04d} — ORIGINAL SOURCE", (24, 62, 86), Path(entry["source_path"])),
            ]
            if has_champ:
                slots.append(
                    (
                        f"CURRENT CHAMPION ({champion_label or 'Best'})",
                        (26, 78, 52),
                        Path(entry["champion_path"]) if entry.get("champion_path") else None,
                    )
                )
            slots.append(
                (
                    candidate_label,
                    (78, 36, 98),
                    Path(entry["candidate_path"]) if entry.get("candidate_path") else None,
                )
            )
            for c_idx, (title, bar_col, img_p) in enumerate(slots):
                x0 = pad + c_idx * (tile_w + pad)
                draw.rectangle([x0, y0, x0 + tile_w, y0 + header_h], fill=bar_col)
                draw.text((x0 + 8, y0 + 5), title[:48], fill=(242, 246, 255), font=font)
                if img_p and img_p.is_file():
                    with Image.open(img_p) as im:
                        canvas.paste(_fit_tile(im, tile_w, tile_h), (x0, y0 + header_h))
                else:
                    draw.rectangle([x0, y0 + header_h, x0 + tile_w, y0 + row_h], fill=(20, 20, 28))
    else:
        n_frames = max(4, min(8, int(n_video_frames)))
        tile_w, tile_h = (240, 160) if n_frames >= 7 else (300, 200)
        has_target_kf = any(e.get("target_kf_path") and Path(e["target_kf_path"]).is_file() for e in benchmark_entries)
        rows_per_chunk = (3 if has_champ else 2) + (1 if has_target_kf else 0)
        row_h = header_h + tile_h
        chunk_gap = 14
        canvas_w = n_frames * tile_w + (n_frames + 1) * pad
        canvas_h = len(benchmark_entries) * (rows_per_chunk * (row_h + pad) + chunk_gap) + pad
        canvas = Image.new("RGB", (canvas_w, max(160, canvas_h)), (12, 15, 24))
        draw = ImageDraw.Draw(canvas)

        y_cursor = pad
        for entry in benchmark_entries:
            cidx = int(entry["chunk_index"])
            if has_target_kf:
                tkf_p = Path(entry["target_kf_path"]) if entry.get("target_kf_path") else None
                end_p = Path(entry["end_anchor_path"]) if entry.get("end_anchor_path") else None
                draw.rectangle([pad, y_cursor, canvas_w - pad, y_cursor + header_h], fill=(92, 58, 16))
                draw.text(
                    (pad + 10, y_cursor + 5),
                    f"CHUNK #{cidx:04d} — TARGET STYLIZED KEYFRAME (Judge Look/Identity Against This!)",
                    fill=(255, 248, 225),
                    font=font,
                )
                if tkf_p and tkf_p.is_file():
                    with Image.open(tkf_p) as im:
                        canvas.paste(_fit_tile(im, tile_w, tile_h), (pad, y_cursor + header_h))
                if end_p and end_p.is_file():
                    with Image.open(end_p) as im:
                        canvas.paste(_fit_tile(im, tile_w, tile_h), (pad + tile_w + pad, y_cursor + header_h))
                y_cursor += row_h + pad

            row_specs: List[Tuple[str, Tuple[int, int, int], Optional[Path]]] = [
                (f"CHUNK #{cidx:04d} — ORIGINAL SOURCE (Judge Motion & Silhouette Against This)", (24, 62, 86), Path(entry["source_path"])),
            ]
            if has_champ:
                row_specs.append(
                    (
                        f"CHUNK #{cidx:04d} — CURRENT CHAMPION ({champion_label or 'Best'})",
                        (26, 78, 52),
                        Path(entry["champion_path"]) if entry.get("champion_path") else None,
                    )
                )
            row_specs.append(
                (
                    f"CHUNK #{cidx:04d} — {candidate_label}",
                    (78, 36, 98),
                    Path(entry["candidate_path"]) if entry.get("candidate_path") else None,
                )
            )
            for label, bar_col, clip_p in row_specs:
                draw.rectangle([pad, y_cursor, canvas_w - pad, y_cursor + header_h], fill=bar_col)
                draw.text((pad + 10, y_cursor + 5), label[:95], fill=(242, 246, 255), font=font)
                frames = _sample_pil_frames(clip_p, n=n_frames) if (clip_p and clip_p.is_file()) else []
                for fi in range(n_frames):
                    x0 = pad + fi * (tile_w + pad)
                    if fi < len(frames):
                        canvas.paste(_fit_tile(frames[fi], tile_w, tile_h), (x0, y_cursor + header_h))
                y_cursor += row_h + pad
            y_cursor += chunk_gap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.jpg")
    canvas.save(tmp, format="JPEG", quality=88)
    tmp.replace(out_path)
    return out_path


def build_dojo_matrix_sheet(
    stage: str,
    chunk_sources: List[Dict[str, Any]],
    variant_rows: List[Dict[str, Any]],
    out_path: Path,
) -> Path:
    """
    Build a batched Matrix Sweep sheet comparing ORIGINAL SOURCE against 2-4 variants in ONE image
    so GPT-6.3 Astra ranks all candidates in a single subscription call.
    chunk_sources: [{chunk_id, chunk_index, source_path}]
    variant_rows:  [{variant_id, label, outputs_by_chunk: {chunk_id: path}}]
    """
    font = _load_font(14)
    pad = 8
    header_h = 25

    if stage == "keyframe":
        cols = 1 + len(variant_rows)
        tile_w = 340 if cols <= 4 else 280
        tile_h = int(tile_w * 0.72)
        row_h = header_h + tile_h
        canvas_w = cols * tile_w + (cols + 1) * pad
        canvas_h = len(chunk_sources) * (row_h + pad) + pad
        canvas = Image.new("RGB", (canvas_w, max(120, canvas_h)), (12, 15, 24))
        draw = ImageDraw.Draw(canvas)

        for r_idx, src in enumerate(chunk_sources):
            cid = src["chunk_id"]
            cidx = int(src["chunk_index"])
            y0 = pad + r_idx * (row_h + pad)
            # Column 0: Original source
            x0 = pad
            draw.rectangle([x0, y0, x0 + tile_w, y0 + header_h], fill=(24, 62, 86))
            draw.text((x0 + 8, y0 + 5), f"SOURCE #{cidx:04d}", fill=(242, 246, 255), font=font)
            sp = Path(src["source_path"])
            if sp.is_file():
                with Image.open(sp) as im:
                    canvas.paste(_fit_tile(im, tile_w, tile_h), (x0, y0 + header_h))

            for v_idx, vr in enumerate(variant_rows):
                vx = pad + (v_idx + 1) * (tile_w + pad)
                draw.rectangle([vx, y0, vx + tile_w, y0 + header_h], fill=(56, 36, 92))
                draw.text((vx + 8, y0 + 5), vr["label"][:36], fill=(242, 246, 255), font=font)
                op = vr["outputs_by_chunk"].get(cid)
                if op and Path(op).is_file():
                    with Image.open(op) as im:
                        canvas.paste(_fit_tile(im, tile_w, tile_h), (vx, y0 + header_h))
    else:
        n_frames = 3
        tile_w, tile_h = 280, 185
        row_h = header_h + tile_h
        has_target_kf = any(s.get("target_kf_path") and Path(s["target_kf_path"]).is_file() for s in chunk_sources)
        rows_per_chunk = 1 + len(variant_rows) + (1 if has_target_kf else 0)
        chunk_gap = 14
        canvas_w = n_frames * tile_w + (n_frames + 1) * pad
        canvas_h = len(chunk_sources) * (rows_per_chunk * (row_h + pad) + chunk_gap) + pad
        canvas = Image.new("RGB", (canvas_w, max(160, canvas_h)), (12, 15, 24))
        draw = ImageDraw.Draw(canvas)

        y_cursor = pad
        for src in chunk_sources:
            cid = src["chunk_id"]
            cidx = int(src["chunk_index"])
            if has_target_kf:
                tkf_p = Path(src["target_kf_path"]) if src.get("target_kf_path") else None
                draw.rectangle([pad, y_cursor, canvas_w - pad, y_cursor + header_h], fill=(92, 58, 16))
                draw.text(
                    (pad + 10, y_cursor + 5),
                    f"CHUNK #{cidx:04d} — TARGET STYLIZED KEYFRAME (Target Look & Identity)",
                    fill=(255, 248, 225),
                    font=font,
                )
                if tkf_p and tkf_p.is_file():
                    with Image.open(tkf_p) as im:
                        canvas.paste(_fit_tile(im, tile_w, tile_h), (pad, y_cursor + header_h))
                y_cursor += row_h + pad

            row_specs: List[Tuple[str, Tuple[int, int, int], Optional[Path]]] = [
                (f"CHUNK #{cidx:04d} — ORIGINAL SOURCE (Motion & Silhouette)", (24, 62, 86), Path(src["source_path"])),
            ]
            for vr in variant_rows:
                op = vr["outputs_by_chunk"].get(cid)
                row_specs.append((f"CHUNK #{cidx:04d} — {vr['label']}", (56, 36, 92), Path(op) if op else None))
            for label, bar_col, clip_p in row_specs:
                draw.rectangle([pad, y_cursor, canvas_w - pad, y_cursor + header_h], fill=bar_col)
                draw.text((pad + 10, y_cursor + 5), label[:95], fill=(242, 246, 255), font=font)
                frames = _sample_pil_frames(clip_p, n=n_frames) if (clip_p and clip_p.is_file()) else []
                for fi in range(n_frames):
                    x0 = pad + fi * (tile_w + pad)
                    if fi < len(frames):
                        canvas.paste(_fit_tile(frames[fi], tile_w, tile_h), (x0, y_cursor + header_h))
                y_cursor += row_h + pad
            y_cursor += chunk_gap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.jpg")
    canvas.save(tmp, format="JPEG", quality=87)
    tmp.replace(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Cross-Run Dojo Playbook (Zero-Cost Lesson Distillation & Retrieval)
# ---------------------------------------------------------------------------


def _diff_params_str(base_p: Dict[str, Any], cand_p: Dict[str, Any]) -> str:
    diffs = []
    for k, v in cand_p.items():
        if k == "seed":
            continue
        if base_p.get(k) != v:
            diffs.append(f"{k}={v} (was {base_p.get(k)})")
    return ", ".join(diffs) if diffs else "same params"


def distill_dojo_lessons(conn, session_id: str, global_default: bool = True) -> List[Dict[str, Any]]:
    """
    Zero-cost deterministic distillation of completed Dojo trials into persistent `dojo_lessons`.
    Captures both proven wins (`worked`) and reverted dead ends (`avoid`) tagged by shot type & motion.
    """
    srow = conn.execute("SELECT * FROM dojo_sessions WHERE id = ?", (session_id,)).fetchone()
    if not srow:
        return []
    sess = dict(srow)
    chunk_ids = db.parse_json_col(sess.get("chunk_ids_json"), [])
    scene_type = "any"
    motion_intensity = "any"
    if chunk_ids:
        ph = ",".join("?" for _ in chunk_ids)
        arows = conn.execute(
            f"SELECT scene_type, motion_intensity FROM chunk_analyses WHERE chunk_id IN ({ph})",
            chunk_ids,
        ).fetchall()
        stypes = [r["scene_type"] for r in arows if r["scene_type"]]
        mlevels = [r["motion_intensity"] for r in arows if r["motion_intensity"]]
        if stypes:
            scene_type = max(set(stypes), key=stypes.count)
        if mlevels:
            motion_intensity = max(set(mlevels), key=mlevels.count)

    trows = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM dojo_trials WHERE session_id = ? ORDER BY stage ASC, iteration_index ASC",
            (session_id,),
        ).fetchall()
    ]
    if not trows:
        return []

    created: List[Dict[str, Any]] = []
    now = db.utc_now()
    proj_id_col = None if global_default else sess["project_id"]

    # Group by stage (handles stage='both')
    by_stage: Dict[str, List[Dict[str, Any]]] = {}
    for tr in trows:
        by_stage.setdefault(tr["stage"], []).append(tr)

    for stg, group in by_stage.items():
        if sess["mode"] == "matrix_sweep":
            sorted_g = sorted(group, key=lambda x: float(x.get("weighted_score") or 0.0), reverse=True)
            best = sorted_g[0]
            worst = sorted_g[-1]
            best_p = db.parse_json_col(best.get("params_json"), {})
            delta = round(float(best["weighted_score"]) - float(worst["weighted_score"]), 2)
            amode = str(best.get("anchor_mode") or best_p.get("anchor_mode") or "start_only")
            if delta >= 0.25:
                summary = (
                    f"Matrix winner '{best['variant_label']}' ({best['model_id']}, anchor={amode}) "
                    f"scored {best['weighted_score']:.1f}/10 (+{delta:.1f} over '{worst['variant_label']}'). "
                    f"Key note: {(best.get('astra_critique') or '')[:140]}"
                ).strip()
                lid = db.new_id("les")
                conn.execute(
                    """
                    INSERT INTO dojo_lessons (
                        id, project_id, stage, model_id, scene_type, motion_intensity, anchor_mode,
                        outcome, summary, params_snapshot_json, score_delta, best_score, source_session_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'worked', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        lid, proj_id_col, stg, best["model_id"], scene_type, motion_intensity, amode,
                        summary, json.dumps(best_p), delta, float(best["weighted_score"]), session_id, now,
                    ),
                )
                created.append({"id": lid, "outcome": "worked", "summary": summary})
        else:
            baseline = group[0]
            base_p = db.parse_json_col(baseline.get("params_json"), {})
            base_score = float(baseline.get("weighted_score") or 0.0)
            best_so_far = baseline

            for tr in group[1:]:
                tr_p = db.parse_json_col(tr.get("params_json"), {})
                tr_score = float(tr.get("weighted_score") or 0.0)
                amode = str(tr.get("anchor_mode") or tr_p.get("anchor_mode") or "start_only")
                diff_txt = _diff_params_str(db.parse_json_col(best_so_far.get("params_json"), {}), tr_p)
                if tr.get("prompt_append"):
                    diff_txt += f"; +prompt='{tr['prompt_append'][:60]}'"

                if tr["decision"] == "champion":
                    delta = round(tr_score - float(best_so_far.get("weighted_score") or base_score), 2)
                    summary = (
                        f"Improved {tr['model_id']} to {tr_score:.1f}/10 (+{delta:.1f}) via {diff_txt}. "
                        f"{(tr.get('hypothesis') or '')[:120]}"
                    ).strip()
                    lid = db.new_id("les")
                    conn.execute(
                        """
                        INSERT INTO dojo_lessons (
                            id, project_id, stage, model_id, scene_type, motion_intensity, anchor_mode,
                            outcome, summary, params_snapshot_json, score_delta, best_score, source_session_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'worked', ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            lid, proj_id_col, stg, tr["model_id"], scene_type, motion_intensity, amode,
                            summary, json.dumps(tr_p), delta, tr_score, session_id, now,
                        ),
                    )
                    created.append({"id": lid, "outcome": "worked", "summary": summary})
                    best_so_far = tr
                elif tr["decision"] == "reverted":
                    delta = round(tr_score - float(best_so_far.get("weighted_score") or base_score), 2)
                    summary = (
                        f"Avoid on {tr['model_id']} ({scene_type}/{motion_intensity}): {diff_txt} was reverted "
                        f"({tr_score:.1f}/10 vs champion {float(best_so_far['weighted_score']):.1f}). "
                        f"Issue: {(tr.get('astra_critique') or '')[:130]}"
                    ).strip()
                    lid = db.new_id("les")
                    conn.execute(
                        """
                        INSERT INTO dojo_lessons (
                            id, project_id, stage, model_id, scene_type, motion_intensity, anchor_mode,
                            outcome, summary, params_snapshot_json, score_delta, best_score, source_session_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'avoid', ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            lid, proj_id_col, stg, tr["model_id"], scene_type, motion_intensity, amode,
                            summary, json.dumps(tr_p), delta, float(best_so_far["weighted_score"]), session_id, now,
                        ),
                    )
                    created.append({"id": lid, "outcome": "avoid", "summary": summary})

            # If baseline itself was strong (>= 6.0) and never beaten, still record a benchmark anchor
            if not created and base_score >= 5.5:
                amode = str(baseline.get("anchor_mode") or base_p.get("anchor_mode") or "start_only")
                summary = (
                    f"Baseline {baseline['model_id']} ({scene_type}/{motion_intensity}, anchor={amode}) "
                    f"achieved {base_score:.1f}/10. {(baseline.get('astra_critique') or '')[:140]}"
                ).strip()
                lid = db.new_id("les")
                conn.execute(
                    """
                    INSERT INTO dojo_lessons (
                        id, project_id, stage, model_id, scene_type, motion_intensity, anchor_mode,
                        outcome, summary, params_snapshot_json, score_delta, best_score, source_session_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'worked', ?, ?, 0.0, ?, ?, ?)
                    """,
                    (
                        lid, proj_id_col, stg, baseline["model_id"], scene_type, motion_intensity, amode,
                        summary, json.dumps(base_p), base_score, session_id, now,
                    ),
                )
                created.append({"id": lid, "outcome": "worked", "summary": summary})

    return created


def fetch_relevant_playbook(
    conn,
    project_id: str,
    stage: str,
    model_id: Optional[str] = None,
    scene_type: Optional[str] = None,
    motion_intensity: Optional[str] = None,
    limit: int = 8,
) -> List[Dict[str, Any]]:
    """Retrieve the highest-signal Global + Project Dojo lessons matching the current stage/model/shot."""
    rows = conn.execute(
        """
        SELECT * FROM dojo_lessons
        WHERE stage = ? AND (project_id IS NULL OR project_id = ?)
        ORDER BY created_at DESC LIMIT 80
        """,
        (stage, project_id),
    ).fetchall()

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for r in rows:
        d = dict(r)
        d["params_snapshot"] = db.parse_json_col(d.pop("params_snapshot_json", "{}"), {})
        rel = 1.0
        if model_id and d["model_id"] == model_id:
            rel += 3.0
        if scene_type and d["scene_type"] == scene_type:
            rel += 2.0
        elif d["scene_type"] == "any":
            rel += 0.5
        if motion_intensity and d["motion_intensity"] == motion_intensity:
            rel += 1.5
        elif d["motion_intensity"] == "any":
            rel += 0.3
        if d["outcome"] == "avoid":
            rel += 0.5  # Prevent repeating known dead ends
        rel += min(1.5, float(d.get("best_score") or 0.0) / 10.0)
        scored.append((rel, d))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:limit]]


# ---------------------------------------------------------------------------
# Scene-Type Auto-Routing ("Set It and Forget It" Production Resolver)
# ---------------------------------------------------------------------------


def resolve_auto_route_preset(
    conn,
    project_id: str,
    stage: str,
    chunk: Dict[str, Any],
    analysis: Optional[Dict[str, Any]],
    allow_smart_fallback: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Pick the highest-priority auto-routable Calibration Preset matching a chunk's Swimlane 2
    analysis (scene_type, motion_intensity, mid_chunk_entrances, original_frame_count).
    When `allow_smart_fallback=True` and no explicit rule matches on video stage, automatically
    routes short (<=32f) character/action shots to the highest-scoring calibrated Wan 2.2 preset
    if one exists.
    """
    rows = conn.execute(
        """
        SELECT * FROM calibration_presets
        WHERE stage = ? AND auto_route_enabled = 1 AND (project_id = ? OR project_id IS NULL)
        ORDER BY created_at DESC
        """,
        (stage, project_id),
    ).fetchall()
    if not rows:
        return None

    an_scene = str((analysis or {}).get("scene_type") or "character_shot").lower()
    an_motion = str((analysis or {}).get("motion_intensity") or "moderate").lower()
    entrances = (analysis or {}).get("mid_chunk_entrances")
    if isinstance(entrances, str):
        entrances = db.parse_json_col(entrances, [])
    has_mid_entrance = bool(entrances)
    frame_count = int(chunk.get("original_frame_count") or 0)

    candidates: List[Tuple[int, int, Dict[str, Any]]] = []
    for r in rows:
        d = dict(r)
        d["params"] = db.parse_json_col(d.pop("params_json", "{}"), {})
        rules = db.parse_json_col(d.pop("route_rules_json", "{}"), {})
        d["route_rules"] = rules
        d["auto_route_enabled"] = bool(d.get("auto_route_enabled", 0))

        scene_types = [str(x).lower() for x in (rules.get("scene_types") or []) if x]
        motion_levels = [str(x).lower() for x in (rules.get("motion_intensities") or []) if x]
        min_frames = int(rules.get("min_frames") or 0)
        req_mid = bool(rules.get("require_mid_entrance", False))
        priority = int(rules.get("priority") or 10)

        if scene_types and "*" not in scene_types and an_scene not in scene_types:
            continue
        if motion_levels and "*" not in motion_levels and an_motion not in motion_levels:
            continue
        if min_frames > 0 and frame_count < min_frames:
            continue
        if req_mid and not has_mid_entrance:
            continue

        # Higher specificity breaks priority ties (specific scene + motion beats wildcard fallback)
        specificity = 0
        if scene_types and "*" not in scene_types:
            specificity += 2
        if motion_levels and "*" not in motion_levels:
            specificity += 2
        if req_mid:
            specificity += 3
        if min_frames > 0:
            specificity += 1
        if d.get("project_id") == project_id:
            specificity += 1

        candidates.append((priority, specificity, d))

    if not candidates:
        if allow_smart_fallback and stage == "video" and frame_count <= 32 and an_scene == "character_shot" and an_motion in ("moderate", "high"):
            wan_row = conn.execute(
                """
                SELECT * FROM calibration_presets
                WHERE stage = 'video' AND model_id = 'wan22_vace' AND (project_id = ? OR project_id IS NULL)
                ORDER BY COALESCE(best_score, 0) DESC, created_at DESC LIMIT 1
                """,
                (project_id,),
            ).fetchone()
            if wan_row:
                d = dict(wan_row)
                d["params"] = db.parse_json_col(d.pop("params_json", "{}"), {})
                d["route_rules"] = db.parse_json_col(d.pop("route_rules_json", "{}"), {})
                d["auto_route_enabled"] = bool(d.get("auto_route_enabled", 0))
                return d
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2]


def evaluate_and_graduate_dojo_session(
    conn,
    session_id: str,
    *,
    min_frontier_score: float = 7.5,
    min_margin: float = 0.5,
    apply_to_project_defaults: bool = True,
    save_as_preset: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate a completed Dojo session using Frontier Scores and graduate the winner
    ONLY when it satisfies BOTH:
      1. winner_frontier_score >= min_frontier_score (default 7.5/10)
      2. (winner_frontier_score - baseline_frontier_score) >= min_margin (default +0.5)
    Otherwise keeps the current safe default untouched.
    """
    sess = conn.execute("SELECT * FROM dojo_sessions WHERE id = ?", (session_id,)).fetchone()
    if not sess:
        raise KeyError(f"Dojo session not found: {session_id}")
    sess_d = dict(sess)
    trials = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM dojo_trials WHERE session_id = ? AND weighted_score IS NOT NULL ORDER BY iteration_index ASC, created_at ASC",
            (session_id,),
        ).fetchall()
    ]
    if not trials:
        return {
            "graduated": False,
            "session_id": session_id,
            "winner_trial_id": None,
            "winner_label": None,
            "winner_frontier_score": None,
            "baseline_frontier_score": None,
            "margin": None,
            "preset_id": None,
            "reason": "No Frontier-scored trials found in this Dojo session.",
        }

    baseline = trials[0]
    baseline_score = round(float(baseline["weighted_score"]), 2)
    best = max(trials, key=lambda t: float(t["weighted_score"]))
    winner_score = round(float(best["weighted_score"]), 2)
    margin = round(winner_score - baseline_score, 2)

    if best["id"] == baseline["id"] and len(trials) > 1:
        return {
            "graduated": False,
            "session_id": session_id,
            "winner_trial_id": best["id"],
            "winner_label": best.get("variant_label") or "",
            "winner_frontier_score": winner_score,
            "baseline_frontier_score": baseline_score,
            "margin": 0.0,
            "preset_id": None,
            "reason": f"Baseline '{baseline.get('variant_label') or 'Trial 1'}' already led ({baseline_score}/10 Frontier score); keeping current default.",
        }

    if winner_score < float(min_frontier_score):
        return {
            "graduated": False,
            "session_id": session_id,
            "winner_trial_id": best["id"],
            "winner_label": best.get("variant_label") or "",
            "winner_frontier_score": winner_score,
            "baseline_frontier_score": baseline_score,
            "margin": margin,
            "preset_id": None,
            "reason": f"Top trial Frontier score {winner_score}/10 is below graduation threshold {min_frontier_score}/10; keeping current default.",
        }

    if len(trials) > 1 and margin < float(min_margin):
        return {
            "graduated": False,
            "session_id": session_id,
            "winner_trial_id": best["id"],
            "winner_label": best.get("variant_label") or "",
            "winner_frontier_score": winner_score,
            "baseline_frontier_score": baseline_score,
            "margin": margin,
            "preset_id": None,
            "reason": f"Top trial margin (+{margin}) over baseline ({baseline_score}/10) is below required +{min_margin}; keeping current default.",
        }

    params = db.parse_json_col(best.get("params_json"), {})
    now = db.utc_now()
    project_id = sess_d["project_id"]
    proj = dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
    actions_taken: List[str] = []

    if apply_to_project_defaults:
        pipe_cfg = db.parse_json_col(proj.get("pipeline_config_json"), {})
        cal_defaults = dict(pipe_cfg.get("calibrated_defaults") or {})
        cal_defaults[best["stage"]] = {
            "model_id": best["model_id"],
            "params": params,
            "prompt_append": best.get("prompt_append") or "",
            "neg_prompt_append": best.get("neg_prompt_append") or "",
            "source_dojo_session_id": session_id,
        }
        pipe_cfg["calibrated_defaults"] = cal_defaults
        if best["stage"] == "keyframe":
            conn.execute(
                "UPDATE projects SET default_image_model = ?, pipeline_config_json = ?, updated_at = ? WHERE id = ?",
                (best["model_id"], json.dumps(pipe_cfg), now, project_id),
            )
        else:
            conn.execute(
                "UPDATE projects SET default_video_model = ?, pipeline_config_json = ?, updated_at = ? WHERE id = ?",
                (best["model_id"], json.dumps(pipe_cfg), now, project_id),
            )
        actions_taken.append(f"Updated project {best['stage']} default to {best['model_id']}")

    preset_id: Optional[str] = None
    if save_as_preset:
        preset_id = db.new_id("cal")
        pname = f"{sess_d['name']} · {best.get('variant_label') or best['model_id']} (Frontier {winner_score}/10)"
        conn.execute(
            """
            INSERT INTO calibration_presets (
                id, project_id, name, stage, model_id, params_json,
                prompt_append, neg_prompt_append, anchor_mode, anchor_strength,
                auto_route_enabled, route_rules_json, source_dojo_session_id, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, '{}', ?, ?, ?)
            """,
            (
                preset_id,
                project_id,
                pname[:120],
                best["stage"],
                best["model_id"],
                json.dumps(params),
                best.get("prompt_append") or "",
                best.get("neg_prompt_append") or "",
                str(best.get("anchor_mode") or params.get("anchor_mode") or "start_only"),
                float(params.get("anchor_strength") or 0.75),
                session_id,
                str(best.get("astra_critique") or "")[:500],
                now,
            ),
        )
        actions_taken.append(f"Saved preset '{pname[:80]}'")

    return {
        "graduated": True,
        "session_id": session_id,
        "winner_trial_id": best["id"],
        "winner_label": best.get("variant_label") or best["model_id"],
        "winner_model_id": best["model_id"],
        "winner_params": params,
        "winner_frontier_score": winner_score,
        "baseline_frontier_score": baseline_score,
        "margin": margin,
        "preset_id": preset_id,
        "actions_taken": actions_taken,
        "reason": f"Graduated '{best.get('variant_label') or best['model_id']}' (Frontier score {winner_score}/10, +{margin} over baseline {baseline_score}/10).",
    }
