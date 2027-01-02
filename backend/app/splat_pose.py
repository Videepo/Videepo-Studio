from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from PIL import Image

from . import config, db


ANGLE_TO_YAW_DEG: Dict[str, float] = {
    "front": 0.0,
    "three_quarter": 45.0,
    "side": 90.0,
    "back": 180.0,
    "closeup": 0.0,
    "top": 0.0,
}


def detect_splat_and_pose_capabilities(comfy_url: str = config.DEFAULT_COMFY_URL) -> Dict[str, Any]:
    """
    Probe live ComfyUI `/object_info` for native Gaussian Splat (`RenderSplat`, `TransformSplat`,
    `TripoSplatConditioning`), 3D (`Hunyuan3Dv2Conditioning`), Pose (`SDPoseKeypointExtractor`),
    and LoRA (`LoraLoaderModelOnly`) nodes.
    """
    base = (comfy_url or config.DEFAULT_COMFY_URL).rstrip("/")
    out: Dict[str, Any] = {
        "comfy_reachable": False,
        "has_render_splat": False,
        "has_transform_splat": False,
        "has_tripo_splat": False,
        "has_hunyuan3d": False,
        "has_sdpose": False,
        "has_lora_loader": False,
        "installed_loras": [],
    }
    try:
        with urllib.request.urlopen(f"{base}/object_info", timeout=4.0) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        out["comfy_reachable"] = True
        out["has_render_splat"] = "RenderSplat" in info
        out["has_transform_splat"] = "TransformSplat" in info
        out["has_tripo_splat"] = "TripoSplatConditioning" in info
        out["has_hunyuan3d"] = "Hunyuan3Dv2Conditioning" in info
        out["has_sdpose"] = "SDPoseKeypointExtractor" in info
        out["has_lora_loader"] = "LoraLoaderModelOnly" in info
        if "LoraLoaderModelOnly" in info:
            req = (info["LoraLoaderModelOnly"].get("input") or {}).get("required") or {}
            ln = req.get("lora_name")
            if isinstance(ln, list) and ln and isinstance(ln[0], list):
                out["installed_loras"] = list(ln[0])
    except Exception:
        pass
    return out


def build_render_splat_orthographic_workflow(
    splat_file_name: str,
    *,
    view_angle: str = "side",
    width: int = 1024,
    height: int = 1024,
    render_style: str = "clay",
    background: str = "#808080",
    filename_prefix: str = "videepo_splat_ortho",
) -> Dict[str, Any]:
    """
    Build a ComfyUI API workflow that loads a `.ply` Gaussian Splat via `File3DToSplat`,
    rotates it to the exact orthographic yaw angle (`front=0°`, `three_quarter=45°`,
    `side=90°`, `back=180°`) via `TransformSplat`, and renders a clean `clay`/`depth`/`color`
    guide via `RenderSplat` for FLUX.2 multi-reference conditioning!
    """
    ang = (view_angle or "side").strip().lower()
    yaw = float(ANGLE_TO_YAW_DEG.get(ang, 90.0))
    pitch = 75.0 if ang == "top" else 0.0
    style = render_style if render_style in ("color", "clay", "depth", "normal") else "clay"

    return {
        "1": {
            "class_type": "Load3D",
            "inputs": {
                "model_file": splat_file_name,
            },
        },
        "2": {
            "class_type": "File3DToSplat",
            "inputs": {
                "file3d": ["1", 0],
            },
        },
        "3": {
            "class_type": "TransformSplat",
            "inputs": {
                "splat": ["2", 0],
                "translate_x": 0.0,
                "translate_y": 0.0,
                "translate_z": 0.0,
                "rotate_x": pitch,
                "rotate_y": yaw,
                "rotate_z": 0.0,
                "scale_x": 1.0,
                "scale_y": 1.0,
                "scale_z": 1.0,
            },
        },
        "4": {
            "class_type": "RenderSplat",
            "inputs": {
                "splat": ["3", 0],
                "width": int(width),
                "height": int(height),
                "frames": 1,
                "splat_scale": 1.0,
                "sharpen": 2.0,
                "headlight_shading": 0.6 if style == "clay" else 0.0,
                "opacity_threshold": 0.02,
                "render_style": style,
                "background": background,
            },
        },
        "5": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["4", 0],
                "filename_prefix": filename_prefix,
            },
        },
    }


def generate_neutral_silhouette_posture_guide(
    reference_image_path: Path,
    output_path: Path,
    *,
    size: int = 1024,
) -> Optional[Path]:
    """
    Zero-weight local structural posture guide: extracts a clean, character-agnostic
    neutral-grey clay-like edge & silhouette posture template from an approved turnaround view
    of the same `form_type` (e.g. an approved upright Primary `side` view) so FLUX.2 inherits
    an upright, non-hunched anatomical posture without copying the donor character's colors!
    """
    if not reference_image_path.is_file():
        return None
    try:
        arr = np.fromfile(str(reference_image_path), dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        # Soft bilateral smoothing -> neutral clay luminance + crisp structural contour lines
        smooth = cv2.bilateralFilter(gray, 9, 60, 60)
        edges = cv2.Canny(smooth, 55, 145)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
        # Composite soft neutral clay shading (0.55) with dark contour lines on neutral #808080 backdrop
        clay = np.clip(smooth.astype(np.float32) * 0.55 + 128.0 * 0.45, 0, 255).astype(np.uint8)
        clay[edges > 0] = np.clip(clay[edges > 0].astype(np.int32) - 70, 20, 255).astype(np.uint8)
        rgb = cv2.cvtColor(clay, cv2.COLOR_GRAY2RGB)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(output_path, format="PNG")
        return output_path
    except Exception:
        return None


def find_approved_posture_donor_for_angle(
    conn: Any,
    *,
    series_name: str,
    form_type: str,
    view_angle: str,
    exclude_form_id: str,
    target_locomotion: str = "",
) -> Optional[Path]:
    """
    Find the highest-scored approved Target Bank view of the same `(series_name, form_type, view_angle)`
    AND matching locomotion class (e.g. quadruped vs biped_dino vs humanoid) so a bipedal T-Rex is NEVER
    used as a posture guide for a quadruped rhinoceros!
    """
    from . import workflows

    if not form_type or not view_angle:
        return None
    rows = conn.execute(
        """
        SELECT cm.file_path, c.name AS char_name, cf.name AS form_name, cf.target_description
        FROM character_media cm
        JOIN character_forms cf ON cf.id = cm.form_id
        JOIN characters c ON c.id = cf.character_id
        WHERE lower(c.series_name) = lower(?)
          AND lower(cf.form_type) = lower(?)
          AND lower(cm.view_angle) = lower(?)
          AND cm.bank = 'target'
          AND cm.is_sheet = 0
          AND cm.form_id != ?
          AND COALESCE(cm.quality_score, 8.0) >= 8.0
        ORDER BY COALESCE(cm.quality_score, 8.0) DESC, cm.created_at DESC
        LIMIT 10
        """,
        (series_name, form_type, view_angle, exclude_form_id),
    ).fetchall()
    for row in rows:
        if not row["file_path"] or not Path(row["file_path"]).is_file():
            continue
        if target_locomotion and (form_type or "").lower() in ("creature", "alternate"):
            donor_loco = workflows.detect_creature_locomotion(
                row["char_name"], row["form_name"], row["target_description"] or "", form_type
            )
            if donor_loco != target_locomotion:
                continue
        return Path(row["file_path"])
    return None


def resolve_posture_guide_for_angle(
    conn: Any,
    *,
    form_id: str,
    series_name: str,
    form_type: str,
    view_angle: str,
    character_name: str = "",
    form_name: str = "",
    target_description: str = "",
) -> Optional[Path]:
    """
    Tier 3 Structural Posture Resolver:
      1. If this form already has a cached orthographic Splat render for `view_angle`, use it.
      2. Otherwise, if another approved character of the same `form_type` AND locomotion class
         has a high-scoring `view_angle` (e.g. `side` or `back`), synthesize a color-stripped
         neutral clay silhouette posture guide so FLUX.2 keeps proper anatomy without color contamination.
    """
    from . import workflows

    slug = "".join(ch if ch.isalnum() else "_" for ch in (series_name or "default").lower()).strip("_") or "default"
    guide_dir = config.PROJECTS_DIR / "_character_vault" / slug / form_id / "pose_guides"
    splat_cached = guide_dir / f"splat_{view_angle.lower()}.png"
    if splat_cached.is_file():
        return splat_cached

    if view_angle.lower() not in ("side", "back", "front"):
        return None
    target_loco = (
        workflows.detect_creature_locomotion(character_name, form_name, target_description, form_type)
        if (form_type or "").lower() in ("creature", "alternate")
        else ""
    )
    donor = find_approved_posture_donor_for_angle(
        conn,
        series_name=series_name,
        form_type=form_type,
        view_angle=view_angle,
        exclude_form_id=form_id,
        target_locomotion=target_loco,
    )
    if not donor:
        return None
    out_p = guide_dir / f"posture_{view_angle.lower()}.png"
    return generate_neutral_silhouette_posture_guide(donor, out_p)
