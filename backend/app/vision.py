from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import httpx
from PIL import Image, ImageDraw, ImageFont

from . import config, workflows

SCENE_TYPES = (
    "empty_environment",
    "space_or_fx",
    "character_shot",
    "vehicle_or_ship",
    "fade_or_dark",
)

CAMERA_MOTIONS = (
    "static_locked",
    "pan_left",
    "pan_right",
    "tilt_up",
    "tilt_down",
    "zoom_in",
    "zoom_out",
    "tracking_follow",
    "handheld_shake",
    "cut_or_flash",
)

MOTION_INTENSITIES = ("minimal", "moderate", "high")

QUALITY_PROFILES: Dict[str, Dict[str, Any]] = {
    "fast": {
        "short_frames": 4,
        "long_frames": 4,
        "contact_max_dim": 1024,
        "keyframe_max_dim": 768,
        "filmstrip_max_dim": 960,
        "tile_w": 300,
        "tile_h": 210,
    },
    "balanced": {
        "short_frames": 4,
        "long_frames": 6,
        "contact_max_dim": 1280,
        "keyframe_max_dim": 896,
        "filmstrip_max_dim": 1152,
        "tile_w": 320,
        "tile_h": 225,
    },
    "high": {
        "short_frames": 6,
        "long_frames": 8,
        "contact_max_dim": 1440,
        "keyframe_max_dim": 960,
        "filmstrip_max_dim": 1440,
        "tile_w": 340,
        "tile_h": 240,
    },
}

CAMERA_MOTION_PHRASES: Dict[str, str] = {
    "static_locked": "steady locked-off 35mm cinema camera",
    "pan_left": "smooth horizontal camera pan to the left",
    "pan_right": "smooth horizontal camera pan to the right",
    "tilt_up": "smooth vertical camera tilt upward",
    "tilt_down": "smooth vertical camera tilt downward",
    "zoom_in": "smooth cinematic camera push-in",
    "zoom_out": "smooth cinematic camera pull-back",
    "tracking_follow": "fluid cinematic tracking camera following the subject",
    "handheld_shake": "dynamic cinematic action camera with subtle natural shake",
    "cut_or_flash": "dramatic transitional flash/cut motion",
}


def _load_font(size: int = 16):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _encode_image_b64(img_path: Path, max_dim: int = 960, quality: int = 88) -> str:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def sanitize_bbox_2d(raw: Any) -> Optional[List[int]]:
    """
    Validate and clamp a 2D bounding box into normalized [x1, y1, x2, y2] in [0, 1000].
    Accepts either 0-1000 integer/float coords or 0.0-1.0 float coords.
    Returns None if malformed or degenerate.
    """
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        vals = [float(v) for v in raw]
    except (TypeError, ValueError):
        return None
    if max(vals) <= 1.0 and min(vals) >= 0.0 and (vals[2] - vals[0]) > 0.0 and (vals[3] - vals[1]) > 0.0:
        vals = [v * 1000.0 for v in vals]
    x1, y1, x2, y2 = [int(round(max(0.0, min(1000.0, v)))) for v in vals]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    if (x2 - x1) < 15 or (y2 - y1) < 15:
        return None
    return [x1, y1, x2, y2]


def bbox_iou(a: Optional[List[int]], b: Optional[List[int]]) -> float:
    """Compute Intersection-over-Union in [0.0, 1.0] for two normalized [x1, y1, x2, y2] boxes."""
    ca = sanitize_bbox_2d(a)
    cb = sanitize_bbox_2d(b)
    if not ca or not cb:
        return 0.0
    ix1 = max(ca[0], cb[0])
    iy1 = max(ca[1], cb[1])
    ix2 = min(ca[2], cb[2])
    iy2 = min(ca[3], cb[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = float(iw * ih)
    if inter <= 0.0:
        return 0.0
    area_a = float(max(1, (ca[2] - ca[0]) * (ca[3] - ca[1])))
    area_b = float(max(1, (cb[2] - cb[0]) * (cb[3] - cb[1])))
    return inter / max(1.0, area_a + area_b - inter)


def is_low_detail_background_crop(frame_path: Path, bbox_2d: Optional[List[int]]) -> bool:
    """
    Fast CPU OpenCV guard: returns True if the cropped region has flat/near-zero
    edge energy and low internal contrast compared to the frame (e.g., empty canyon air/sky).
    """
    clean = sanitize_bbox_2d(bbox_2d)
    if not clean or not frame_path.is_file():
        return False
    try:
        import numpy as np

        arr = np.fromfile(str(frame_path), dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return False
        h, w = bgr.shape[:2]
        x1 = max(0, min(w - 1, int(round(clean[0] * w / 1000.0))))
        y1 = max(0, min(h - 1, int(round(clean[1] * h / 1000.0))))
        x2 = max(x1 + 1, min(w, int(round(clean[2] * w / 1000.0))))
        y2 = max(y1 + 1, min(h, int(round(clean[3] * h / 1000.0))))
        crop = bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return True
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        lap_crop = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
        lap_full = max(1.0, float(cv2.Laplacian(gray_full, cv2.CV_64F).var()))
        std_crop = float(np.std(gray_crop))
        # Flat empty sky/rock patch: very low Laplacian energy AND very low tonal variance
        return lap_crop < min(14.0, lap_full * 0.12) and std_crop < 14.0
    except Exception:
        return False


def needs_bbox_grounding_refinement(bbox: Optional[List[int]]) -> bool:
    """
    Detect boxes from the busy 3-image Lane 2 analysis pass that benefit from a fast
    single-image grounding refinement pass:
      - Missing box (`None`)
      - Small/distant subject (`< 22%` width or height in 0-1000 space)
      - Suspiciously rough multiples-of-10 estimate (e.g. [480, 200, 560, 350])
    """
    clean = sanitize_bbox_2d(bbox)
    if not clean:
        return True
    x1, y1, x2, y2 = clean
    if (x2 - x1) < 220 or (y2 - y1) < 220:
        return True
    if all((v % 10) == 0 for v in clean):
        return True
    return False


def crop_sighting_bbox(
    frame_path: Path,
    bbox_2d: List[int],
    dst_path: Path,
    pad_ratio: float = 0.12,
) -> Optional[Path]:
    """
    Crop a normalized [x1, y1, x2, y2] (0-1000) character region from frame_path
    with clean padding and save as PNG. Returns dst_path on success.
    """
    clean = sanitize_bbox_2d(bbox_2d)
    if not clean or not frame_path.is_file():
        return None
    x1, y1, x2, y2 = clean
    with Image.open(frame_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        px1 = int(round(x1 * w / 1000.0))
        py1 = int(round(y1 * h / 1000.0))
        px2 = int(round(x2 * w / 1000.0))
        py2 = int(round(y2 * h / 1000.0))
        bw = max(1, px2 - px1)
        bh = max(1, py2 - py1)
        pad_x = int(round(bw * pad_ratio))
        pad_y = int(round(bh * pad_ratio))
        cx1 = max(0, px1 - pad_x)
        cy1 = max(0, py1 - pad_y)
        cx2 = min(w, px2 + pad_x)
        cy2 = min(h, py2 + pad_y)
        if (cx2 - cx1) < 8 or (cy2 - cy1) < 8:
            return None
        crop = rgb.crop((cx1, cy1, cx2, cy2))
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst_path.with_suffix(".tmp.png")
        crop.save(tmp, format="PNG")
        tmp.replace(dst_path)
    return dst_path


def build_character_contact_sheet(
    sheets: List[Dict[str, Any]],
    cache_dir: Path,
) -> Optional[Path]:
    """
    Assemble a crisp, labeled visual contact-sheet collage of the project's
    Character Style Sheets ([#1] name, [#2] name, ...) so the VLM can visually
    match subjects in each keyframe and filmstrip against actual designs.
    """
    valid = [s for s in sheets if s.get("file_path") and Path(s["file_path"]).is_file()]
    if not valid:
        return None

    sig_parts = []
    for s in valid:
        p = Path(s["file_path"])
        st = p.stat()
        sig_parts.append(f"{s['id']}:{s['name']}:{st.st_mtime_ns}:{st.st_size}")
    digest = hashlib.sha256("|".join(sig_parts).encode("utf-8")).hexdigest()[:16]

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"contact_sheet_{digest}.jpg"
    if out_path.is_file():
        return out_path

    cols = min(4, max(2, len(valid)))
    rows = (len(valid) + cols - 1) // cols
    cell_w = 340
    header_h = 34
    img_h = 260
    cell_h = header_h + img_h
    pad = 10

    canvas_w = cols * cell_w + (cols + 1) * pad
    canvas_h = rows * cell_h + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 21, 32))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(16)

    for idx, s in enumerate(valid):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + pad)

        draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=(10, 12, 18), outline=(72, 84, 120), width=2)
        draw.rectangle([x0, y0, x0 + cell_w, y0 + header_h], fill=(42, 34, 78))
        tag = f"[#{idx + 1}] {s['name']}"
        if len(tag) > 36:
            tag = tag[:35] + "…"
        draw.text((x0 + 8, y0 + 8), tag, fill=(240, 244, 255), font=font)

        try:
            with Image.open(s["file_path"]) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((cell_w - 8, img_h - 8), Image.Resampling.LANCZOS)
                iw, ih = rgb.size
                px = x0 + (cell_w - iw) // 2
                py = y0 + header_h + (img_h - ih) // 2
                canvas.paste(rgb, (px, py))
        except Exception:
            pass

    tmp = out_path.with_suffix(".tmp.jpg")
    canvas.save(tmp, format="JPEG", quality=90)
    tmp.replace(out_path)
    return out_path


def build_temporal_filmstrip(
    clip_path: Path,
    cache_dir: Path,
    chunk_index: int,
    duration_sec: float,
    quality: str = "high",
) -> Optional[Path]:
    """
    Extract evenly spaced chronological frames from a Swimlane 2 video chunk and
    tile them into a labeled temporal motion filmstrip (left-to-right, top-to-bottom)
    so the VLM sees the entire motion arc, camera movement, and mid-chunk entrances
    in a single pass.
    """
    if not clip_path.is_file():
        return None

    prof = QUALITY_PROFILES.get(quality, QUALITY_PROFILES["high"])
    target_n = prof["long_frames"] if duration_sec >= 2.5 else prof["short_frames"]

    st = clip_path.stat()
    sig = f"{chunk_index}:{quality}:{target_n}:{st.st_mtime_ns}:{st.st_size}"
    digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"filmstrip_{chunk_index:04d}_{quality}_{digest}.jpg"
    if out_path.is_file():
        return out_path

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return None
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 16.0)
        if total_frames <= 1:
            return None

        n_samples = min(target_n, total_frames)
        if n_samples == 1:
            indices = [0]
        else:
            indices = sorted(
                {int(round(i * (total_frames - 1) / float(n_samples - 1))) for i in range(n_samples)}
            )

        sampled: List[Tuple[int, float, Image.Image]] = []
        for fi in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t_sec = fi / max(fps, 1.0)
            sampled.append((fi, t_sec, Image.fromarray(rgb)))
    finally:
        cap.release()

    if len(sampled) < 2:
        return None

    count = len(sampled)
    cols = 4 if count >= 7 else (3 if count >= 5 else 2)
    rows = (count + cols - 1) // cols
    tile_w = int(prof["tile_w"])
    header_h = 28
    tile_h = int(prof["tile_h"])
    cell_h = header_h + tile_h
    pad = 8

    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = rows * cell_h + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (14, 17, 26))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(14)

    for idx, (fi, t_sec, pil_img) in enumerate(sampled):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (cell_h + pad)

        draw.rectangle([x0, y0, x0 + tile_w, y0 + cell_h], fill=(8, 10, 15), outline=(65, 85, 120), width=2)
        bar_color = (22, 62, 82) if idx == 0 else ((28, 72, 54) if idx == count - 1 else (30, 38, 62))
        draw.rectangle([x0, y0, x0 + tile_w, y0 + header_h], fill=bar_color)

        role_tag = "START" if idx == 0 else ("END" if idx == count - 1 else f"T{idx + 1}/{count}")
        label = f"[{role_tag}] F{fi} · {t_sec:.2f}s"
        draw.text((x0 + 7, y0 + 6), label, fill=(235, 245, 255), font=font)

        thumb = pil_img.copy()
        thumb.thumbnail((tile_w - 6, tile_h - 6), Image.Resampling.LANCZOS)
        iw, ih = thumb.size
        px = x0 + (tile_w - iw) // 2
        py = y0 + header_h + (tile_h - ih) // 2
        canvas.paste(thumb, (px, py))

    tmp = out_path.with_suffix(".tmp.jpg")
    canvas.save(tmp, format="JPEG", quality=88)
    tmp.replace(out_path)
    return out_path


def _is_outer_space_context(desc: str, env: str) -> bool:
    """Return True only when a space_or_fx description actually depicts outer space / cosmic scenes (not daylight terrain)."""
    blob = f"{desc} {env}".lower()
    outdoor_terrain = ("canyon", "cliff", "river", "waterfall", "ravine", "desert", "mountain", "forest", "jungle", "daylight", "sunlight", "sandstone")
    space_cues = ("outer space", "deep space", "starfield", "stars", "planet", "orbit", "cosmos", "nebula", "wormhole", "spacecraft", "starship", "galaxy")
    if any(w in blob for w in outdoor_terrain) and not any(w in blob for w in ("outer space", "deep space", "starfield", "nebula", "wormhole")):
        return False
    return any(w in blob for w in space_cues)


def synthesize_grounded_prompts(
    scene_type: str,
    scene_description: str,
    lighting_and_setting: str,
    accepted_sheets: List[Dict[str, Any]],
    default_style_prompt: str,
    default_style_neg: str,
    *,
    style_is_default: bool = True,
) -> Tuple[str, str]:
    """
    Build an anti-hallucination positive & negative prompt for Swimlane 4 grounded
    in the literal Swimlane 3.5 scene inventory so empty landscapes/space never
    hallucinate armored knights, robots, or people.
    """
    desc = (scene_description or "").strip()
    env = (lighting_and_setting or "").strip()
    env_clause = f" Setting & lighting: {env}." if env else ""
    custom_style = (default_style_prompt or "").strip() if not style_is_default else ""

    if scene_type == "empty_environment":
        if custom_style:
            pos = (
                f"TARGET ART STYLE: {custom_style} Restyle this source landscape frame strictly "
                f"into the target art style depicting ONLY what is already visible: {desc}{env_clause} "
                "Keep the scene strictly empty and faithful to the original composition—do NOT add "
                "any characters, people, figures, creatures, buildings, structures, or vehicles."
            )
        else:
            pos = (
                "Restyle this source landscape frame into ultra-photorealistic 35mm IMAX "
                f"live-action location photography depicting ONLY what is already visible: {desc}"
                f"{env_clause} Replace all stylized or flat terrain, grass, dirt, rocks, cliffs, "
                "mountains, water, and sky with hyper-detailed real-world natural textures, "
                "atmospheric haze, physically accurate sunlight, natural shadows, rich theatrical "
                "color grading, and subtle film grain. Keep the scene strictly empty and faithful "
                "to the original composition—do NOT add any characters, people, figures, "
                "creatures, buildings, structures, or vehicles."
            )
        neg = (
            "person, human, knight, warrior, soldier, character, creature, monster, figure, statue, "
            "building, city, road, vehicle, added objects, "
            + default_style_neg
        )
        return pos, neg

    if scene_type == "space_or_fx":
        if _is_outer_space_context(desc, env):
            if custom_style:
                pos = (
                    f"TARGET ART STYLE: {custom_style} Restyle this source space/VFX frame strictly "
                    f"into the target art style depicting ONLY what is already visible: {desc}{env_clause} "
                    "Preserve exact spatial layout—do NOT invent any humanoid figures, characters, "
                    "landscapes, or extra ships not present in the original frame."
                )
            else:
                pos = (
                    "Restyle this source space/VFX frame into ultra-photorealistic IMAX "
                    f"cinema visual effects depicting ONLY what is already visible: {desc}{env_clause} "
                    "Upgrade starfields, planetary atmospheres, volumetric energy/wormhole glow, "
                    "explosions, and any visible spacecraft surfaces with feature-film VFX "
                    "realism, physically plausible specular reflections, anamorphic 35mm lens optics, "
                    "and subtle film grain. Preserve exact spatial layout—do NOT invent any humanoid "
                    "figures, characters, landscapes, or extra ships not present in the original frame."
                )
            neg = (
                "person, human, face, character, creature, grass, trees, "
                "landscape, added figures, added objects, "
                + default_style_neg
            )
        else:
            if custom_style:
                pos = (
                    f"TARGET ART STYLE: {custom_style} Restyle this source frame strictly into the "
                    f"target art style depicting ONLY what is already visible: {desc}{env_clause} "
                    "Preserve exact spatial layout—do NOT invent stars, outer space, spacecraft, "
                    "humanoid figures, or extra objects."
                )
            else:
                pos = (
                    "Restyle this source frame into ultra-photorealistic IMAX live-action "
                    f"cinema visual effects depicting ONLY what is already visible: {desc}{env_clause} "
                    "Upgrade only the existing terrain, surfaces, lighting, and translucent or atmospheric "
                    "effects with feature-film VFX realism, natural textures, balanced exposure, "
                    "anamorphic 35mm lens optics, and subtle film grain. Preserve exact spatial layout—do NOT "
                    "invent stars, outer space, spacecraft, humanoid figures, or extra objects."
                )
            neg = (
                "starfield, outer space, night sky, spacecraft, portal glow, person, human, "
                "added figures, added objects, "
                + default_style_neg
            )
        return pos, neg

    if scene_type == "vehicle_or_ship":
        if custom_style:
            pos = (
                f"TARGET ART STYLE: {custom_style} Restyle this source frame strictly into the "
                f"target art style depicting ONLY what is already visible: {desc}{env_clause} "
                "Preserve exact silhouette and framing. Do NOT add any people, characters, or unrelated objects."
            )
        else:
            pos = (
                "Restyle this source frame into ultra-photorealistic IMAX live-action "
                f"film VFX depicting ONLY what is already visible: {desc}{env_clause} Upgrade the "
                "visible spacecraft/vehicle with hyper-detailed weathered metallic hull paneling, "
                "rivets, subtle grime, realistic specular reflections, dramatic volumetric lighting, "
                "and 35mm cinema film grain while preserving exact silhouette and framing. "
                "Do NOT add any people, characters, or unrelated objects."
            )
        neg = (
            "person, human, face, character, added figures, added vehicles, "
            + default_style_neg
        )
        return pos, neg

    if scene_type == "fade_or_dark":
        if custom_style:
            pos = (
                f"TARGET ART STYLE: {custom_style} Restyle this dark transitional source frame "
                f"preserving the exact darkness, mood, and minimal visible elements: {desc}{env_clause} "
                "Do NOT hallucinate bright objects, people, or characters in dark areas."
            )
        else:
            pos = (
                "Restyle this dark transitional source frame into photorealistic 35mm cinema film "
                f"preserving the exact darkness, mood, and minimal visible elements: {desc}{env_clause} "
                "Do NOT hallucinate bright objects, people, or characters in dark areas."
            )
        neg = "person, human, character, added objects, bright hallucinated details, " + default_style_neg
        return pos, neg

    if accepted_sheets:
        desc_lc = desc.lower()
        closeup_cues = (
            "close-up",
            "closeup",
            "extreme close",
            "over-the-shoulder",
            "over the shoulder",
            "from behind",
            "viewed from the side",
            "side profile",
            "head and shoulders",
            "tight shot",
        )
        is_closeup = any(c in desc_lc for c in closeup_cues)
        eff_sheets = accepted_sheets
        closeup_lock = ""
        if is_closeup:
            # Close-Up Framing Guard: trim full-body turnaround anatomy (legs/knees/shins/feet)
            # so FLUX.2 does not zoom out into a full-body turnaround portrait on tight shots.
            closeup_lock = (
                "STRICT CLOSE-UP / PARTIAL-BODY CROP LOCK: Keep the exact tight camera zoom, "
                "crop boundaries, and facing angle of image 1 — do NOT zoom out, turn the character "
                "around, or draw lower body, waist, legs, or feet. Use the character reference ONLY "
                "for visible head, face, headwear, and upper-body surface materials and colors. "
            )
            trimmed_sheets: List[Dict[str, Any]] = []
            for sh in accepted_sheets:
                sh_copy = dict(sh)
                raw_d = str(sh_copy.get("description") or "")
                if len(raw_d) > 260:
                    # Keep the first sentence/clause (identity + helmet/head/upper materials)
                    cut = raw_d.split(";")[0].strip()
                    if len(cut) < 60:
                        cut = raw_d[:260].rsplit(" ", 1)[0].strip()
                    sh_copy["description"] = cut
                trimmed_sheets.append(sh_copy)
            eff_sheets = trimmed_sheets
        base_multi = workflows.build_multiref_style_prompt(
            eff_sheets, default_style_prompt, style_is_default=style_is_default
        )
        if desc:
            pos = (
                f"{closeup_lock}"
                f"Scene content to preserve strictly (exact scale, position, and count): {desc}{env_clause} "
                f"{base_multi} Do NOT add extra characters, background figures, or objects beyond what is described above."
            )
        else:
            pos = f"{closeup_lock}{base_multi}"
        return pos, "extra characters, duplicate figures, hallucinated background figures, " + default_style_neg

    if desc:
        if custom_style:
            pos = (
                f"TARGET ART STYLE: {custom_style} Restyle this source frame strictly into the "
                f"target art style depicting ONLY what is already visible: {desc}{env_clause} "
                "Keep exact character count, scale, pose, camera angle, background, and composition "
                "strictly identical. Do NOT invent extra characters, background figures, or unrelated objects."
            )
        else:
            pos = (
                "Restyle this source frame into an ultra-photorealistic IMAX live-action "
                f"movie still depicting ONLY what is already visible: {desc}{env_clause} "
                "Keep exact character count, scale, pose, camera angle, background, and composition "
                "strictly identical. Upgrade surfaces, materials, lighting, and scenery to "
                "feature-film live-action cinema realism with 35mm optics and subtle "
                "film grain. Do NOT invent extra characters, background figures, or unrelated objects."
            )
        return pos, "extra characters, duplicate figures, added objects, " + default_style_neg

    return default_style_prompt, default_style_neg


def synthesize_grounded_video_prompts(
    scene_type: str,
    scene_description: str,
    lighting_and_setting: str,
    camera_motion: str,
    motion_description: str,
    motion_intensity: str,
    mid_chunk_entrances: List[Dict[str, str]],
    accepted_sheets: List[Dict[str, Any]],
    default_video_prompt: str,
    default_video_neg: str,
) -> Tuple[str, str, str]:
    """
    Build a motion-grounded positive & negative prompt for Swimlane 5 (LTX-2.3 / Wan 2.2)
    plus a zero-cost deterministic directorial Render Advisory badge.
    """
    desc = (scene_description or "").strip()
    env = (lighting_and_setting or "").strip()
    mot = (motion_description or "").strip()
    cam_phrase = CAMERA_MOTION_PHRASES.get(camera_motion, CAMERA_MOTION_PHRASES["static_locked"])

    # Keep mid-shot entrance metadata in the advisory & auto-anchor trigger, NOT in the global
    # video prompt — LTX-2.3 ignores frame timestamps ("at T6/8") and hallucinates entering subjects
    # prematurely at ~2s if they are named in the global prompt. Let the verified End Anchor + Canny
    # guide the reveal at its exact frame!
    entrance_clause = ""

    # Deterministic 0ms Render Advisory
    advisory = ""
    if mid_chunk_entrances:
        labels = ", ".join(e.get("label", "subject") for e in mid_chunk_entrances[:2])
        advisory = (
            f"Mid-chunk entrance ({labels}): Frame 0 lacks a subject that enters mid-clip — "
            "use LTX-2.3 Full Dev (25s) or inspect Lane 3 frame offset."
        )
    elif scene_type == "fade_or_dark":
        advisory = "Dark/fade opening frame — check Lane 3 frame offset before video rendering."
    elif scene_type == "empty_environment" and motion_intensity == "minimal":
        advisory = "Low-motion empty landscape — LTX-2.3 Distilled (8-step) renders ~3× faster with clean stability."
    elif scene_type == "character_shot" and motion_intensity == "high":
        advisory = "High-motion character shot — keep LTX-2.3 Full Dev (25s STG + 2× Upscaler) for max fidelity."
    elif scene_type == "space_or_fx":
        advisory = "Space/VFX shot — moderate Canny (0.15–0.40) preserves crisp ship silhouettes & volumetric glow."
    elif motion_intensity == "minimal":
        advisory = "Minimal motion shot — lower Canny thresholds or Distilled mode can preserve subtle micro-detail."

    if scene_type == "empty_environment" and not mid_chunk_entrances:
        pos = (
            f"Ultra-photorealistic 35mm IMAX live-action location cinematography shot with a {cam_phrase}. "
            f"Scene: {desc} Motion: {mot or 'Subtle natural atmospheric motion, gentle wind in vegetation and drifting light.'} "
            f"{('Lighting & environment: ' + env + '. ') if env else ''}"
            "Matching the exact visual look and lighting of the reference image with rock-solid temporal stability and subtle film grain. "
            "Keep the landscape strictly empty throughout the entire clip—do NOT introduce any characters, people, figures, or vehicles."
        )
        neg = (
            "person, human, knight, character entering frame, animal, monster, statue, building, vehicle, morphing, flickering, "
            + default_video_neg
        )
        return pos, neg, advisory

    if scene_type == "space_or_fx" and not mid_chunk_entrances:
        if _is_outer_space_context(desc, env):
            pos = (
                f"Ultra-photorealistic IMAX sci-fi blockbuster VFX footage shot with a {cam_phrase}. "
                f"Scene: {desc} Motion: {mot or 'Smooth cinematic spacecraft glide and swirling volumetric energy.'} "
                f"{('Lighting: ' + env + '. ') if env else ''}"
                "Hyper-detailed metallic hull reflections, crisp starfield, volumetric portal/plasma glow, matching the reference frame with rock-solid temporal stability. "
                "Do NOT introduce humanoid figures, characters, or unrelated terrain."
            )
            neg = (
                "person, human, character, face, grass, trees, landscape, morphing, flicker, "
                + default_video_neg
            )
        else:
            pos = (
                f"Ultra-photorealistic IMAX live-action VFX film footage shot with a {cam_phrase}. "
                f"Scene: {desc} Motion: {mot or 'Smooth natural motion matching the source foreground effects while keeping the background terrain rock-steady.'} "
                f"{('Lighting: ' + env + '. ') if env else ''}"
                "Physically accurate natural surfaces, translucent foreground motion, and subtle 35mm film grain matching the reference frame with rock-solid temporal stability. "
                "Do NOT introduce starfields, outer space, spacecraft, humanoid figures, or unrelated objects."
            )
            neg = (
                "starfield, outer space, night sky, spacecraft, portal glow, person, human, character, morphing, flicker, "
                + default_video_neg
            )
        return pos, neg, advisory

    if scene_type == "vehicle_or_ship" and not mid_chunk_entrances:
        pos = (
            f"Ultra-photorealistic IMAX film footage shot with a {cam_phrase}. "
            f"Scene: {desc} Motion: {mot or 'Smooth steady mechanical vehicle motion.'} "
            f"{('Lighting: ' + env + '. ') if env else ''}"
            "Crisp bolted metallic hull panels, rivets, specular reflections, and volumetric lighting matching the reference image with zero geometry wobble. "
            "Do NOT introduce people or characters."
        )
        neg = "person, human, character, morphing, wobble, flicker, " + default_video_neg
        return pos, neg, advisory

    if scene_type == "fade_or_dark":
        pos = (
            f"Photorealistic 35mm cinema film transition shot with a {cam_phrase}. "
            f"Scene: {desc} Motion: {mot or 'Smooth dark atmospheric fade.'} "
            "Preserve exact dark tones without hallucinating bright figures."
        )
        neg = "person, human, bright hallucinated objects, flicker, " + default_video_neg
        return pos, neg, advisory

    # character_shot (or any shot with mid_chunk_entrances)
    sheet_details = ""
    if accepted_sheets:
        descs = [s.get("description") or s.get("name", "") for s in accepted_sheets if s.get("description") or s.get("name")]
        if descs:
            sheet_details = f" Subject craftsmanship: {'; '.join(descs)}."

    pos = (
        f"Ultra-photorealistic IMAX live-action feature-film footage shot with a {cam_phrase}. "
        f"Scene: {desc or 'Faithfully match the reference image.'}{sheet_details} "
        f"Motion across shot: {mot or 'Natural continuous physical motion faithful to the source guide.'}{entrance_clause} "
        f"{('Lighting & setting: ' + env + '. ') if env else ''}"
        "Cinema-grade VFX realism, crisp physically accurate materials, fine micro-textures, natural shadows, "
        "and subtle 35mm film grain matching the reference frame with rock-solid temporal stability. "
        "Do NOT add extra characters, hallucinated figures, or morphing artifacts."
    )
    neg = "extra characters, hallucinated background figures, morphing, wobble, flicker, " + default_video_neg
    return pos, neg, advisory


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise RuntimeError(f"Vision model returned non-JSON output: {text[:300]}")


def _norm_sheet_label(text: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def resolve_matched_sheet(
    match_obj: Dict[str, Any],
    valid_sheets: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Resolve a VLM `matched_characters` entry safely against `valid_sheets`.
    Prefers human-readable `sheet_name` / `sheet_num` over opaque hex UUIDs (`frm_...`),
    and cross-checks against any unambiguous full sheet name mentioned in `reason` so
    transposed hex IDs or slot numbers can never mis-assign a character.
    """
    if not isinstance(match_obj, dict) or not valid_sheets:
        return None

    id_map: Dict[str, Dict[str, Any]] = {}
    num_map: Dict[int, Dict[str, Any]] = {}
    norm_name_map: Dict[str, Dict[str, Any]] = {}
    for idx, s in enumerate(valid_sheets, start=1):
        sid = str(s.get("id") or "").strip()
        if sid:
            id_map[sid] = s
        fid = str(s.get("form_id") or "").strip()
        if fid and fid not in id_map:
            id_map[fid] = s
        num_map[idx] = s
        nn = _norm_sheet_label(s.get("name"))
        if nn:
            norm_name_map[nn] = s

    # 1) Exact sheet_name match
    raw_name = str(match_obj.get("sheet_name") or match_obj.get("name") or "").strip()
    by_name = norm_name_map.get(_norm_sheet_label(raw_name)) if raw_name else None

    # 2) Numeric slot match (#1..#N)
    by_num = None
    raw_num = match_obj.get("sheet_num")
    if raw_num is not None:
        m_num = re.search(r"\d+", str(raw_num))
        if m_num:
            by_num = num_map.get(int(m_num.group(0)))

    # 3) Legacy / opaque asset_id or form_id match
    raw_id = str(match_obj.get("asset_id") or match_obj.get("form_id") or "").strip()
    by_id = id_map.get(raw_id) or (norm_name_map.get(_norm_sheet_label(raw_id)) if raw_id else None)
    if by_id is None and raw_id:
        m_id_num = re.fullmatch(r"#?(\d+)", raw_id)
        if m_id_num:
            by_id = num_map.get(int(m_id_num.group(1)))

    # 4) Unambiguous full sheet name quoted in `reason`
    reason_norm = f" {_norm_sheet_label(match_obj.get('reason'))} "
    reason_hits: List[Dict[str, Any]] = []
    if reason_norm.strip():
        for nn, s in sorted(norm_name_map.items(), key=lambda kv: len(kv[0]), reverse=True):
            if len(nn) >= 5 and f" {nn} " in reason_norm:
                if all(s["id"] != h["id"] for h in reason_hits):
                    reason_hits.append(s)
    by_reason = reason_hits[0] if len(reason_hits) == 1 else None

    cand = by_name or by_num or by_id or by_reason
    if cand is None:
        return None

    # Cross-check: if `reason` unambiguously names a DIFFERENT registered sheet and does NOT
    # mention the candidate's character prefix, trust the sheet explicitly named in `reason`!
    if by_reason is not None and by_reason["id"] != cand["id"]:
        cand_name_raw = str(cand.get("name") or "")
        cand_char = cand_name_raw.split("—", 1)[0].strip() if "—" in cand_name_raw else cand_name_raw
        cand_char_norm = _norm_sheet_label(cand_char)
        if not cand_char_norm or f" {cand_char_norm} " not in reason_norm:
            cand = by_reason

    return cand


class VisionClient:
    """
    Local vLLM / OpenAI-compatible Vision-Language Model client for Swimlane 2 analysis.
    Performs unified single-pass analysis of:
      1) Labeled Character Reference Contact Sheet
      2) Source Keyframe (Frame 0)
      3) Temporal Motion Filmstrip (source video chunk)
    and supports explicit vLLM sleep/wake and container-park VRAM release for clean
    sharing with ComfyUI on the RTX Pro 6000.
    """

    _OLLAMA_CACHE: Dict[str, bool] = {}

    def __init__(
        self,
        base_url: str = config.DEFAULT_VISION_URL,
        model: str = config.DEFAULT_VISION_MODEL,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._served_model: Optional[str] = None

    async def _is_ollama_endpoint(self, client: httpx.AsyncClient) -> bool:
        """Detect Ollama backend via GET /api/tags (cached per base_url)."""
        if self.base_url in VisionClient._OLLAMA_CACHE:
            return VisionClient._OLLAMA_CACHE[self.base_url]
        try:
            resp = await client.get(f"{self.base_url}/api/tags", timeout=2.0)
            is_ol = resp.status_code == 200 and isinstance(resp.json(), dict) and "models" in resp.json()
            VisionClient._OLLAMA_CACHE[self.base_url] = is_ol
            return is_ol
        except Exception:
            return False

    async def _chat_json_request(
        self,
        client: httpx.AsyncClient,
        *,
        served_model: str,
        system_prompt: Optional[str] = None,
        user_text: str,
        user_parts_oai: List[Dict[str, Any]],
        images_b64: List[str],
        temperature: float = 0.1,
        max_tokens: int = 1536,
        keep_alive: str | int = "3m",
        error_prefix: str = "Vision API",
    ) -> str:
        """
        Unified JSON chat completion helper supporting both:
          - Ollama (`/api/chat` with `think: false`, `num_ctx: 12288`, `num_predict >= 4096` so
            Qwen3 thinking models never exhaust the token budget before emitting JSON, and explicit `keep_alive`)
          - vLLM / OpenAI-compatible (`/v1/chat/completions` preserving prefix-caching layout)
        """
        if await self._is_ollama_endpoint(client):
            ol_msgs: List[Dict[str, Any]] = []
            if system_prompt:
                ol_msgs.append({"role": "system", "content": system_prompt})
            ol_user: Dict[str, Any] = {"role": "user", "content": user_text}
            if images_b64:
                ol_user["images"] = images_b64
            ol_msgs.append(ol_user)
            # Qwen3-VL on Ollama uses `qwen3-vl-thinking` which ignores `think: false` and can
            # burn 1,500-4,000 thinking tokens (plus spill to CPU at num_ctx=12288 on 12GB GPUs).
            # Closing `<think>` and prefilling `{` drops latency from 240s timeouts to ~6-10s
            # while keeping KV cache inside 12GB VRAM (`num_ctx=8192`).
            ol_temp = max(float(temperature), 0.15)
            is_qwen3_ol = "qwen3" in (served_model or "").lower()
            if is_qwen3_ol:
                ol_msgs.append({"role": "assistant", "content": "<think>\n</think>\n{"})
                ol_payload: Dict[str, Any] = {
                    "model": served_model,
                    "stream": False,
                    "keep_alive": keep_alive,
                    "options": {
                        "temperature": ol_temp,
                        "repeat_penalty": 1.05,
                        "num_ctx": 8192,
                        "num_predict": max(int(max_tokens), 1024),
                    },
                    "messages": ol_msgs,
                }
            else:
                ol_payload = {
                    "model": served_model,
                    "stream": False,
                    "think": False,
                    "format": "json",
                    "keep_alive": keep_alive,
                    "options": {
                        "temperature": ol_temp,
                        "repeat_penalty": 1.05,
                        "num_ctx": 8192,
                        "num_predict": max(int(max_tokens), 2048),
                    },
                    "messages": ol_msgs,
                }
            resp = await client.post(f"{self.base_url}/api/chat", json=ol_payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"{error_prefix} (Ollama) HTTP {resp.status_code}: {resp.text[:400]}")
            data = resp.json()
            raw_content = ((data.get("message") or {}).get("content")) or ""
            if is_qwen3_ol and raw_content and not raw_content.lstrip().startswith("{"):
                raw_content = "{" + raw_content
            return raw_content

        oai_msgs: List[Dict[str, Any]] = []
        if system_prompt:
            oai_msgs.append({"role": "system", "content": system_prompt})
        oai_msgs.append({"role": "user", "content": user_parts_oai})
        oai_payload: Dict[str, Any] = {
            "model": served_model,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "response_format": {"type": "json_object"},
            "messages": oai_msgs,
        }
        resp = await client.post(f"{self.base_url}/v1/chat/completions", json=oai_payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"{error_prefix} HTTP {resp.status_code}: {resp.text[:400]}")
        data = resp.json()
        choices = data.get("choices") or []
        return (((choices[0].get("message") or {}).get("content")) if choices else "") or ""

    async def _resolve_served_model(self, client: httpx.AsyncClient) -> str:
        """Resolve the served vLLM model id via OpenAI-compatible GET /v1/models."""
        if self._served_model:
            return self._served_model

        try:
            resp = await client.get(f"{self.base_url}/v1/models", timeout=4.0)
            if resp.status_code == 200:
                data = resp.json()
                models = [m.get("id") for m in (data.get("data") or []) if m.get("id")]
                if self.model in models:
                    self._served_model = self.model
                elif models:
                    self._served_model = models[0]
                else:
                    self._served_model = self.model
                return self._served_model
        except Exception:
            pass

        return self._served_model or self.model

    def _is_local_managed_vllm(self) -> bool:
        return bool(
            config.VLLM_VISION_CONTAINER
            and ("127.0.0.1" in self.base_url or "localhost" in self.base_url)
        )

    def _docker_container_state(self) -> Optional[str]:
        if not self._is_local_managed_vllm():
            return None
        try:
            r = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Status}}", config.VLLM_VISION_CONTAINER],
                capture_output=True,
                text=True,
                timeout=4,
            )
            if r.returncode == 0:
                return (r.stdout or "").strip().lower()
        except Exception:
            pass
        return None

    async def check_health(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "online": False,
            "url": self.base_url,
            "model": self.model,
            "available_models": [],
        }
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                resp = await client.get(f"{self.base_url}/v1/models")
                if resp.status_code == 200:
                    data = resp.json()
                    models = [m.get("id") for m in (data.get("data") or []) if m.get("id")]
                    self._served_model = self.model if self.model in models else (models[0] if models else self.model)
                    info["online"] = True
                    is_ollama = await self._is_ollama_endpoint(client)
                    info["provider"] = "ollama" if is_ollama else "vllm"
                    info["available_models"] = models
                    info["served_model"] = self._served_model
                    info["model_ready"] = bool(models)
                    info.pop("error", None)
                    if is_ollama:
                        info["sleep_mode_supported"] = True
                        loaded_now = False
                        try:
                            ps = await client.get(f"{self.base_url}/api/ps", timeout=2.0)
                            if ps.status_code == 200:
                                loaded_now = bool((ps.json() or {}).get("models"))
                        except Exception:
                            pass
                        info["sleeping"] = not loaded_now
                        return info
                    try:
                        sresp = await client.get(f"{self.base_url}/is_sleeping", timeout=2.0)
                        if sresp.status_code == 200:
                            sdata = sresp.json()
                            info["sleep_mode_supported"] = True
                            info["sleeping"] = bool(sdata.get("is_sleeping", False))
                        else:
                            info["sleep_mode_supported"] = False
                            info["sleeping"] = False
                    except Exception:
                        info["sleep_mode_supported"] = False
                        info["sleeping"] = False
                    return info
        except Exception as exc:
            info["error"] = str(exc)

        # If managed local vLLM container is intentionally parked (0 VRAM for ComfyUI), surface as sleeping/wakeable
        cstate = await asyncio.to_thread(self._docker_container_state)
        if cstate == "exited":
            info["online"] = True
            info["provider"] = "vllm"
            info["available_models"] = [config.DEFAULT_VISION_MODEL]
            info["served_model"] = config.DEFAULT_VISION_MODEL
            info["model_ready"] = True
            info["sleep_mode_supported"] = True
            info["sleeping"] = True
            info.pop("error", None)
            return info
        if cstate == "running":
            info["provider"] = "vllm"
            info["starting"] = True
            info["sleep_mode_supported"] = True
            info["sleeping"] = False
            return info

        # Remote K3s -> Windows GPU Agent container-state fallback (when local Docker CLI is unavailable)
        from . import gpu_agent_client

        if cstate is None and gpu_agent_client.is_configured():
            r_vis = await asyncio.to_thread(gpu_agent_client.get_remote_vision_status_sync)
            if isinstance(r_vis, dict) and r_vis.get("available"):
                info["provider"] = "vllm"
                info["remote_gpu_agent"] = True
                info["sleep_mode_supported"] = True
                r_state = str(r_vis.get("container_state") or "").lower()
                if r_state in ("exited", "created"):
                    info["online"] = True
                    info["available_models"] = [config.DEFAULT_VISION_MODEL]
                    info["served_model"] = config.DEFAULT_VISION_MODEL
                    info["model_ready"] = True
                    info["sleeping"] = True
                    info.pop("error", None)
                    return info
                if r_vis.get("starting") or r_state == "running":
                    info["online"] = False
                    info["starting"] = True
                    info["sleeping"] = False
                    info.pop("error", None)
                    return info

        return info

    async def ensure_awake(self) -> bool:
        """
        Ensure Vision server is ready before inference:
        - Ollama: always lazy-loads cleanly on demand (returns True immediately without calling /wake_up)
        - Native vLLM sleep mode (Linux): POST /wake_up
        - Windows WSL2 container-park mode: `docker start videepo-vision-vllm` + poll /v1/models
        """
        try:
            async with httpx.AsyncClient(timeout=90.0) as client:
                if await self._is_ollama_endpoint(client):
                    return True
                try:
                    sresp = await client.get(f"{self.base_url}/is_sleeping", timeout=3.0)
                    if sresp.status_code == 200:
                        if bool(sresp.json().get("is_sleeping", False)):
                            wresp = await client.post(f"{self.base_url}/wake_up", timeout=90.0)
                            return wresp.status_code < 400
                        return True
                except Exception:
                    pass
                # Check if managed vLLM container is parked (exited) or starting locally or via GPU Agent
                cstate = await asyncio.to_thread(self._docker_container_state)
                need_poll = False
                if cstate in ("exited", "created"):
                    await asyncio.to_thread(
                        subprocess.run,
                        ["docker", "start", config.VLLM_VISION_CONTAINER],
                        capture_output=True,
                        timeout=30,
                    )
                    need_poll = True
                elif cstate == "running":
                    need_poll = True
                elif cstate is None:
                    from . import gpu_agent_client

                    if gpu_agent_client.is_configured():
                        r_wake = await asyncio.to_thread(gpu_agent_client.wake_remote_vision_sync, 0.0)
                        if isinstance(r_wake, dict) and r_wake.get("ok"):
                            if r_wake.get("ready"):
                                return True
                            need_poll = True

                if need_poll:
                    deadline = time.monotonic() + 360.0
                    while time.monotonic() < deadline:
                        try:
                            r = await client.get(f"{self.base_url}/v1/models", timeout=3.0)
                            if r.status_code == 200:
                                models = [m.get("id") for m in (r.json().get("data") or []) if m.get("id")]
                                if models:
                                    self._served_model = self.model if self.model in models else models[0]
                                return True
                        except Exception:
                            pass
                        await asyncio.sleep(2.0)
                    return False
                return True
        except Exception:
            return False

    async def ensure_ready_for_inference(
        self,
        comfy_url: str = "",
        *,
        exclusive_gpu: bool = False,
        check_comfy_idle: bool = True,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Provider-agnostic Vision readiness & GPU handoff helper supporting BOTH Ollama and vLLM:
          - Verifies Vision endpoint is reachable via `check_health()` (auto-detects `ollama` vs `vllm`).
          - When ComfyUI shares the GPU (`exclusive_gpu=True` or vLLM is sleeping):
            - If `check_comfy_idle=True`, refuses to interrupt an active ComfyUI render.
            - Releases ComfyUI VRAM (`POST /free`) cleanly before Vision runs.
          - For vLLM: wakes sleeping server via `ensure_awake()` (`/wake_up` or container start).
          - For Ollama: never calls `/wake_up`; Ollama auto-loads the model on the `/api/chat` call.
        Returns `(ready, health_dict)`.
        """
        health = await self.check_health()
        if not health.get("online"):
            return False, health

        provider = str(health.get("provider") or "vllm")
        eff_comfy = (comfy_url or "").rstrip("/")
        need_comfy_free = bool(eff_comfy and (exclusive_gpu or health.get("sleeping")))

        if need_comfy_free:
            if check_comfy_idle:
                comfy_busy = False
                try:
                    async with httpx.AsyncClient(timeout=3.0) as c:
                        qr = await c.get(f"{eff_comfy}/queue")
                        if qr.status_code == 200:
                            qd = qr.json()
                            comfy_busy = bool(qd.get("queue_running") or qd.get("queue_pending"))
                except Exception:
                    comfy_busy = False
                if comfy_busy:
                    return False, {**health, "busy_reason": "comfyui_busy"}
            try:
                async with httpx.AsyncClient(timeout=15.0) as c:
                    await c.post(f"{eff_comfy}/free", json={"unload_models": True, "free_memory": True})
                await asyncio.sleep(0.5)
            except Exception:
                pass

        if provider != "ollama" and health.get("sleeping"):
            woke = await self.ensure_awake()
            if not woke:
                return False, {**health, "busy_reason": "vllm_wake_failed"}
            health = await self.check_health()
            if health.get("sleeping"):
                return False, {**health, "busy_reason": "vllm_still_sleeping"}

        return True, health

    async def chat_json(
        self,
        *,
        prompt: str,
        system_prompt: Optional[str] = None,
        image_paths: Optional[List[Path]] = None,
        images_b64: Optional[List[str]] = None,
        max_dim: int = 896,
        quality: int = 86,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        keep_alive: str | int = "2m",
        timeout_sec: float = 120.0,
        error_prefix: str = "Vision API",
    ) -> Dict[str, Any]:
        """
        Provider-agnostic JSON vision completion supporting BOTH Ollama (`/api/chat`)
        and vLLM / OpenAI-compatible (`/v1/chat/completions`) endpoints.
        """
        encoded: List[str] = list(images_b64 or [])
        for img_p in (image_paths or []):
            if img_p and Path(img_p).is_file():
                encoded.append(await asyncio.to_thread(_encode_image_b64, Path(img_p), max_dim, quality))

        user_parts_oai: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for b64 in encoded:
            user_parts_oai.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_sec, connect=15.0)) as client:
            served_model = await self._resolve_served_model(client)
            raw = await self._chat_json_request(
                client,
                served_model=served_model,
                system_prompt=system_prompt,
                user_text=prompt,
                user_parts_oai=user_parts_oai,
                images_b64=encoded,
                temperature=temperature,
                max_tokens=max_tokens,
                keep_alive=keep_alive,
                error_prefix=error_prefix,
            )
        return _extract_json_object(raw)

    async def unload_vram(self) -> None:
        """
        Release Vision GPU VRAM back to ComfyUI / LoRA trainers:
        - Ollama: POST /api/generate {"model": ..., "keep_alive": 0} for all loaded models (instant 0 MB VRAM!)
        - Native vLLM sleep (Linux): POST /sleep?level=1
        - Windows WSL2 fallback when cuMem sleep is unavailable: `docker stop videepo-vision-vllm` (0 MB VRAM!)
        """
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                if await self._is_ollama_endpoint(client):
                    loaded_names: List[str] = []
                    try:
                        ps = await client.get(f"{self.base_url}/api/ps", timeout=3.0)
                        if ps.status_code == 200:
                            for m in ((ps.json() or {}).get("models") or []):
                                mn = m.get("name") or m.get("model")
                                if mn and mn not in loaded_names:
                                    loaded_names.append(str(mn))
                    except Exception:
                        pass
                    if self._served_model and self._served_model not in loaded_names:
                        loaded_names.append(self._served_model)
                    elif self.model and self.model not in loaded_names:
                        loaded_names.append(self.model)
                    for mname in loaded_names:
                        try:
                            await client.post(
                                f"{self.base_url}/api/generate",
                                json={"model": mname, "keep_alive": 0},
                                timeout=15.0,
                            )
                        except Exception:
                            pass
                    return
                slept = False
                # On Windows Docker Desktop (WSL2), CUDA cuMem sleep is unavailable and /sleep
                # can return 200 OK without actually releasing GPU VRAM; stop our managed container cleanly.
                use_http_sleep = not (os.name == "nt" and self._is_local_managed_vllm())
                if use_http_sleep:
                    try:
                        sresp = await client.get(f"{self.base_url}/is_sleeping", timeout=3.0)
                        if sresp.status_code == 200 and bool(sresp.json().get("is_sleeping", False)):
                            return
                    except Exception:
                        pass
                    try:
                        r = await client.post(f"{self.base_url}/sleep?level=1", timeout=45.0)
                        if r.status_code < 400:
                            slept = True
                    except Exception:
                        pass
                if not slept:
                    cstate = await asyncio.to_thread(self._docker_container_state)
                    if cstate == "running":
                        await asyncio.to_thread(
                            subprocess.run,
                            ["docker", "stop", config.VLLM_VISION_CONTAINER],
                            capture_output=True,
                            timeout=30,
                        )
                    elif cstate is None:
                        from . import gpu_agent_client

                        if gpu_agent_client.is_configured():
                            await asyncio.to_thread(gpu_agent_client.sleep_remote_vision_sync)
        except Exception:
            pass

    async def analyze_keyframe(
        self,
        keyframe_path: Path,
        sheets: List[Dict[str, Any]],
        contact_sheet_path: Optional[Path] = None,
        filmstrip_path: Optional[Path] = None,
        prev_scene_hint: Optional[str] = None,
        dialogue_hint: Optional[str] = None,
        quality: str = "high",
        keep_alive: str | int = "3m",
    ) -> Dict[str, Any]:
        """
        Unified single-pass analysis of source keyframe + temporal chunk filmstrip
        + character contact sheet.
        """
        if not keyframe_path.is_file():
            raise FileNotFoundError(f"Keyframe not found: {keyframe_path}")

        prof = QUALITY_PROFILES.get(quality, QUALITY_PROFILES["high"])
        valid_sheets = [s for s in sheets if s.get("file_path") and Path(s["file_path"]).is_file()]
        catalog_lines = []
        for idx, s in enumerate(valid_sheets, start=1):
            sheet_flag = "turnaround sheet" if s.get("is_sheet") else "single ref"
            catalog_lines.append(
                f"  [#{idx}] name=\"{s['name']}\" ({sheet_flag}, role={s.get('role', 'character')}): "
                f"{s.get('description') or s['name']}"
            )
        catalog_text = "\n".join(catalog_lines) if catalog_lines else "  (No character sheets registered in this project yet.)"

        has_contact = contact_sheet_path is not None and contact_sheet_path.is_file()
        has_filmstrip = filmstrip_path is not None and filmstrip_path.is_file()

        img_desc_lines: List[str] = []
        img_num = 1
        if has_contact:
            img_desc_lines.append(
                f"- IMAGE {img_num}: Labeled Character Reference Contact Sheet showing registered project characters ([#1], [#2], ...)."
            )
            img_num += 1
        kf_num = img_num
        img_desc_lines.append(
            f"- IMAGE {kf_num}: TARGET SOURCE KEYFRAME (opening still frame of this chunk)."
        )
        img_num += 1
        fs_num = None
        if has_filmstrip:
            fs_num = img_num
            img_desc_lines.append(
                f"- IMAGE {fs_num}: TEMPORAL MOTION FILMSTRIP showing chronological frames from START to END across this video chunk (read left-to-right, top-to-bottom)."
            )

        image_instructions = "You are given the following images:\n" + "\n".join(img_desc_lines)

        prev_clause = (
            f"\nContinuity hint from the immediately preceding chunk of the SAME continuous scene: {prev_scene_hint}\n"
            "(Use only if the current frame is motion-blurred; never invent characters clearly absent here.)\n"
            if prev_scene_hint
            else ""
        )
        dialogue_clean = (dialogue_hint or "").strip()
        dialogue_clause = (
            f'\nSpoken Dialogue Heard During This Chunk: "{dialogue_clean}"\n'
            "(If a speaking character is visible on screen, note natural jaw/mouth/speaking delivery in `motion_description`; "
            "NEVER invent a character if the speaker is off-screen.)\n"
            if dialogue_clean
            else ""
        )

        contact_b64: Optional[str] = None
        if has_contact and contact_sheet_path:
            contact_b64 = _encode_image_b64(contact_sheet_path, max_dim=int(prof["contact_max_dim"]), quality=88)
        kf_b64 = _encode_image_b64(keyframe_path, max_dim=int(prof["keyframe_max_dim"]), quality=88)
        fs_b64: Optional[str] = None
        if has_filmstrip and filmstrip_path:
            fs_b64 = _encode_image_b64(filmstrip_path, max_dim=int(prof["filmstrip_max_dim"]), quality=86)

        async with httpx.AsyncClient(timeout=600.0) as client:
            served_model = await self._resolve_served_model(client)
            if True:
                # Structure messages for vLLM --enable-prefix-caching:
                # 1) Static system rules + JSON schema
                # 2) Static cast catalog + Image 1 (Canonical Cast Contact Sheet)
                # 3) Per-chunk dynamic hints + Image 2 (Keyframe) + Image 3 (Filmstrip)
                system_rules = f"""You are a precise VFX Continuity Supervisor inspecting a source CGI video chunk before photorealistic keyframe restyling AND video-to-video rendering.
Your job is to prevent AI hallucinations (such as inventing armored knights, humans, or robots in empty landscapes or space), match accurate Character Style Sheets, and describe exact camera & subject motion across the chunk.

Rules:
1. Classify `scene_type` (based on TARGET SOURCE KEYFRAME) strictly as one of:
   - "empty_environment": empty landscape, grass field, desert plateau, cliffs, sky, water, interior with NO characters or vehicles.
   - "space_or_fx": deep space, starfield, wormhole/portal, energy blast, explosion, abstract VFX (with or without starship, NO characters).
   - "vehicle_or_ship": shot focused primarily on a spaceship, pod, or vehicle with NO characters.
   - "character_shot": one or more characters/creatures are visibly present in TARGET SOURCE KEYFRAME (even if small in the distance).
   - "fade_or_dark": mostly solid black/near-black transition frame.
2. Write `scene_description` as a strictly literal 1-2 sentence description of ONLY what is visibly present in TARGET SOURCE KEYFRAME (mention subject scale and screen position, or explicitly state "Empty landscape with no characters present").
3. For `matched_characters`, ONLY include registered sheets/forms from the catalog that are ACTUALLY visible in TARGET SOURCE KEYFRAME. Return the exact integer `sheet_num` (1, 2, ...) and exact `sheet_name` from the catalog (matching both the number and name), realistic `confidence` (0.0-1.0), `detected_angle` (one of "front", "three_quarter", "side", "back", "closeup"), tight `bbox_2d` as `[x1, y1, x2, y2]` in 0-1000 normalized image coordinates around THAT specific character in TARGET SOURCE KEYFRAME, and concise visual `reason`. Max 6 characters (ordered largest/foreground first); `[]` if none visible.
4. If a character IS clearly visible in TARGET SOURCE KEYFRAME but does NOT match any registered sheet, list it under `unregistered_characters` with a tight `bbox_2d` (`[x1, y1, x2, y2]` in 0-1000 normalized coordinates) around THAT specific character. If multiple distinct characters appear, return a SEPARATE entry with its OWN distinct `bbox_2d` for each character.
5. Examine TEMPORAL MOTION FILMSTRIP (if provided, chronological START -> END) to determine `camera_motion` (strictly one of {list(CAMERA_MOTIONS)}), literal 1-2 sentence `motion_description`, `motion_intensity` ("minimal"|"moderate"|"high"), and `mid_chunk_entrances` (ONLY subjects absent in START keyframe that enter later; describe whole characters, never disembodied limbs). If no filmstrip is provided, use "static_locked", "moderate", "", and [].

Respond with ONLY valid JSON matching this exact schema:
{{
  "scene_type": "empty_environment|space_or_fx|vehicle_or_ship|character_shot|fade_or_dark",
  "scene_description": "string",
  "lighting_and_setting": "string",
  "matched_characters": [
    {{"sheet_num": 1, "sheet_name": "Exact Name From Catalog", "confidence": 0.92, "detected_angle": "front|three_quarter|side|back|closeup", "bbox_2d": [120, 180, 480, 860], "reason": "string"}}
  ],
  "unregistered_characters": [
    {{"label": "string", "description": "string", "bbox_2d": [520, 210, 880, 910]}}
  ],
  "camera_motion": "static_locked|pan_left|pan_right|tilt_up|tilt_down|zoom_in|zoom_out|tracking_follow|handheld_shake|cut_or_flash",
  "motion_description": "string",
  "motion_intensity": "minimal|moderate|high",
  "mid_chunk_entrances": [
    {{"label": "string", "description": "string"}}
  ]
}}"""
                user_parts: List[Dict[str, Any]] = [
                    {"type": "text", "text": f"Registered Project Character/Style Sheets:\n{catalog_text}\n"},
                ]
                if contact_b64:
                    user_parts.append({"type": "text", "text": "IMAGE 1 — Labeled Character Reference Contact Sheet ([#1], [#2], ...):"})
                    user_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{contact_b64}"}})
                dynamic_text = f"\n{image_instructions}\n{prev_clause}{dialogue_clause}\nAnalyze the TARGET SOURCE KEYFRAME and TEMPORAL MOTION FILMSTRIP below and output ONLY the JSON object."
                user_parts.append({"type": "text", "text": dynamic_text})
                user_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{kf_b64}"}})
                if fs_b64:
                    user_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{fs_b64}"}})

                ol_imgs = [x for x in (contact_b64, kf_b64, fs_b64) if x]
                ol_user_text = f"Registered Project Character/Style Sheets:\n{catalog_text}\n\n{dynamic_text}"
                content = await self._chat_json_request(
                    client,
                    served_model=served_model,
                    system_prompt=system_rules,
                    user_text=ol_user_text,
                    user_parts_oai=user_parts,
                    images_b64=ol_imgs,
                    temperature=0.1,
                    max_tokens=1536,
                    keep_alive=keep_alive,
                    error_prefix="Vision vLLM API",
                )

        parsed = _extract_json_object(content)

        scene_type = str(parsed.get("scene_type", "empty_environment")).strip().lower()
        if scene_type not in SCENE_TYPES:
            scene_type = "character_shot" if parsed.get("matched_characters") else "empty_environment"

        camera_motion = str(parsed.get("camera_motion", "static_locked")).strip().lower()
        if camera_motion not in CAMERA_MOTIONS:
            camera_motion = "static_locked"

        motion_intensity = str(parsed.get("motion_intensity", "moderate")).strip().lower()
        if motion_intensity not in MOTION_INTENSITIES:
            motion_intensity = "moderate"

        recs: List[Dict[str, Any]] = []
        seen_ids = set()
        for m in (parsed.get("matched_characters") or []):
            if not isinstance(m, dict):
                continue
            sheet = resolve_matched_sheet(m, valid_sheets)
            if not sheet or sheet["id"] in seen_ids:
                continue
            seen_ids.add(sheet["id"])
            conf = max(0.0, min(1.0, float(m.get("confidence", 0.0))))
            if conf < 0.35:
                continue
            raw_angle = str(m.get("detected_angle") or "three_quarter").strip().lower()
            if raw_angle not in ("front", "three_quarter", "side", "back", "closeup"):
                raw_angle = "three_quarter"
            recs.append({
                "asset_id": sheet["id"],
                "form_id": sheet.get("form_id"),
                "name": sheet["name"],
                "confidence": round(conf, 3),
                "detected_angle": raw_angle,
                "bbox_2d": sanitize_bbox_2d(m.get("bbox_2d") or m.get("bbox")),
                "reason": str(m.get("reason") or "").strip(),
                "status": "suggested",
            })

        recs.sort(key=lambda x: x["confidence"], reverse=True)
        recs = recs[:6]

        unreg: List[Dict[str, Any]] = []
        for u in (parsed.get("unregistered_characters") or []):
            if isinstance(u, dict) and u.get("label"):
                unreg.append({
                    "label": str(u["label"]).strip(),
                    "description": str(u.get("description") or "").strip(),
                    "bbox_2d": sanitize_bbox_2d(u.get("bbox_2d") or u.get("bbox")),
                })

        entrances: List[Dict[str, str]] = []
        for e in (parsed.get("mid_chunk_entrances") or []):
            if isinstance(e, dict) and e.get("label"):
                entrances.append({
                    "label": str(e["label"]).strip(),
                    "description": str(e.get("description") or "").strip(),
                })

        return {
            "scene_type": scene_type,
            "scene_description": str(parsed.get("scene_description") or "").strip(),
            "lighting_and_setting": str(parsed.get("lighting_and_setting") or "").strip(),
            "recommended_sheets": recs,
            "unregistered_characters": unreg,
            "camera_motion": camera_motion,
            "motion_description": str(parsed.get("motion_description") or "").strip(),
            "motion_intensity": motion_intensity,
            "mid_chunk_entrances": entrances,
        }

    async def identify_som_boxes(
        self,
        som_image_path: Path,
        detections: List[Dict[str, Any]],
        targets: List[Dict[str, Any]],
    ) -> Dict[str, int]:
        """
        Phase B Set-of-Mark (SoM) Identification:
        Given an image with numbered detector boxes `[1]`, `[2]`, `[3]`... drawn on it,
        ask Qwen3-VL ONLY to match each target ID to its exact distinct `mark_id` (or null).
        Eliminates coordinate guessing and guarantees 1-to-1 non-overlapping assignment.
        """
        if not som_image_path.is_file() or not detections or not targets:
            return {}

        box_lines = [
            f"  - [{d['mark_id']}] detector_hint={d.get('detector_label') or 'subject'} box={d['bbox_2d']}"
            for d in detections
        ]
        target_lines = [
            f'  - id="{t["id"]}" | label="{str(t.get("label") or "").strip()}" | description="{str(t.get("description") or "").strip()}"'
            for t in targets
        ]
        prompt = (
            "You are inspecting a frame where a local object detector has already drawn numbered boxes [1], [2], [3]...\n"
            "Match each target below to the SINGLE numbered box that tightly encloses THAT exact character/subject.\n"
            "Rules:\n"
            "- Each numbered box can be assigned to AT MOST ONE target (never assign two different characters to the same box!).\n"
            "- Pay close attention to color, species, and spatial clues (left side, right side, foreground, background).\n"
            "- If NONE of the numbered boxes accurately encloses a target, set `mark_id` to `null` so we can localize it separately.\n\n"
            "Numbered boxes visible in the image:\n"
            + "\n".join(box_lines)
            + "\n\nTargets to match:\n"
            + "\n".join(target_lines)
            + '\n\nRespond with ONLY valid JSON:\n{"matches": [{"id": "<target_id>", "mark_id": 1}]}'
        )
        img_b64 = _encode_image_b64(som_image_path, max_dim=1024, quality=92)
        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                served_model = await self._resolve_served_model(client)
                txt = await self._chat_json_request(
                    client,
                    served_model=served_model,
                    user_text=prompt,
                    user_parts_oai=[
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    ],
                    images_b64=[img_b64],
                    temperature=0.0,
                    max_tokens=384,
                    keep_alive="2m",
                    error_prefix="Vision SoM API",
                )
                parsed = _extract_json_object(txt)
        except Exception:
            return {}

        valid_ids = {str(t["id"]) for t in targets}
        valid_marks = {int(d["mark_id"]) for d in detections}
        used_marks: set[int] = set()
        assigned: Dict[str, int] = {}
        for item in (parsed.get("matches") or []):
            if not isinstance(item, dict):
                continue
            sid = str(item.get("id") or "").strip()
            raw_m = item.get("mark_id")
            if sid not in valid_ids or raw_m is None:
                continue
            try:
                mid = int(raw_m)
            except (TypeError, ValueError):
                continue
            if mid in valid_marks and mid not in used_marks:
                assigned[sid] = mid
                used_marks.add(mid)
        return assigned

    async def locate_sighting_boxes(
        self,
        keyframe_path: Path,
        targets: List[Dict[str, Any]],
        keep_alive: str | int = "2m",
        use_som_detector: bool = True,
    ) -> Dict[str, Optional[List[int]]]:
        """
        Hybrid Phase B + Phase A 2D spatial grounding pass:
          1) Phase B (when local CPU GroundingDINO-Tiny is cached): Detect tight non-overlapping
             subject boxes FIRST with NMS, draw Set-of-Mark `[1]`, `[2]` badges, and let Qwen3-VL
             pick distinct 1-to-1 `mark_id`s (zero coordinate guessing, zero duplicate boxes).
          2) Phase A fallback (for any target not covered by a SoM box or when offline):
             Single-image Qwen3-VL grounding with Collision Guard (`IoU > 0.70`) & Empty-Background
             retry using per-target isolation + exclusion zones.
        Returns {sighting_id: [x1, y1, x2, y2] | None} in 0-1000 coords.
        """
        if not keyframe_path.is_file() or not targets:
            return {}

        out: Dict[str, Optional[List[int]]] = {}
        remaining_targets: List[Dict[str, Any]] = list(targets)

        # Phase B: Local CPU GroundingDINO-Tiny + Set-of-Mark Numbered Identification
        if use_som_detector:
            try:
                from . import som_detector

                if som_detector._is_model_cached_locally():
                    phrases: List[str] = []
                    for t in targets:
                        p_list, _ = som_detector._extract_target_phrases_and_hints(t)
                        for p in p_list:
                            if p not in phrases:
                                phrases.append(p)
                    dets = await asyncio.to_thread(
                        som_detector.detect_subjects_cpu,
                        keyframe_path,
                        query_phrases=phrases or None,
                        score_threshold=0.23,
                        iou_threshold=0.55,
                        max_boxes=max(8, len(targets) * 2),
                        allow_download=False,
                    )
                    if dets:
                        som_tmp = keyframe_path.parent / f".som_{keyframe_path.stem}_{os.getpid()}.png"
                        try:
                            await asyncio.to_thread(som_detector.render_som_annotated_image, keyframe_path, dets, som_tmp)
                            mark_matches = await self.identify_som_boxes(som_tmp, dets, targets)
                            det_by_mark = {int(d["mark_id"]): d["bbox_2d"] for d in dets}
                            for sid, mid in mark_matches.items():
                                box = det_by_mark.get(mid)
                                if box and not is_low_detail_background_crop(keyframe_path, box):
                                    out[sid] = box
                        finally:
                            som_tmp.unlink(missing_ok=True)
                        remaining_targets = [t for t in targets if str(t["id"]) not in out]
            except Exception:
                remaining_targets = list(targets)

        if not remaining_targets:
            return out

        target_lines = []
        for t in remaining_targets:
            tid = str(t["id"])
            lbl = str(t.get("label") or "").strip()
            desc = str(t.get("description") or "").strip()
            target_lines.append(f'  - id="{tid}" | label="{lbl}" | description="{desc}"')

        already_claimed = [b for b in out.values() if b]
        avoid_pre_clause = (
            f"- Other characters already occupy these boxes — DO NOT overlap them: {json.dumps(already_claimed)}\n"
            if already_claimed
            else ""
        )

        prompt = (
            "You are a precise 2D visual grounding assistant inspecting ONLY this single still frame.\n"
            "Locate each listed character/subject in the ACTUAL visible pixels of this image.\n"
            "Rules:\n"
            "- Return a tight bounding box `bbox_2d` as `[x1, y1, x2, y2]` in 0-1000 normalized image coordinates "
            "(where [0, 0] is top-left and [1000, 1000] is bottom-right).\n"
            "- Enclose the subject's ACTUAL visible body/head/silhouette tightly. NEVER place a box on empty air, "
            "background rock/sky, or the gap between two characters.\n"
            "- Measure exact coordinates from the image pixels (do NOT guess rough multiples of 10).\n"
            f"{avoid_pre_clause}"
            "- If a listed target is clearly NOT present in this frame, return `null` for its `bbox_2d`.\n\n"
            "Targets to locate:\n"
            + "\n".join(target_lines)
            + '\n\nRespond with ONLY valid JSON (integers 0-1000, or null if absent):\n{"boxes": [{"id": "<target_id>", "bbox_2d": [x1, y1, x2, y2]}]}'
        )

        img_b64 = _encode_image_b64(keyframe_path, max_dim=1024, quality=92)
        async with httpx.AsyncClient(timeout=180.0) as client:
            served_model = await self._resolve_served_model(client)
            content = await self._chat_json_request(
                client,
                served_model=served_model,
                user_text=prompt,
                user_parts_oai=[
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
                images_b64=[img_b64],
                temperature=0.0,
                max_tokens=512,
                keep_alive=keep_alive,
                error_prefix="Vision locate-boxes vLLM API",
            )

        parsed = _extract_json_object(content)
        valid_ids = {str(t["id"]) for t in remaining_targets}
        for item in (parsed.get("boxes") or []):
            if not isinstance(item, dict):
                continue
            sid = str(item.get("id") or "").strip()
            if sid not in valid_ids:
                continue
            out[sid] = sanitize_bbox_2d(item.get("bbox_2d") or item.get("bbox"))

        # Phase A Collision & Empty-Background Guard:
        # If 2+ distinct targets collapsed onto the same overlapping box (IoU > 0.70)
        # OR a box landed on empty flat background, re-query each affected target
        # individually with explicit exclusion zones so distinct characters never collide.
        target_by_id = {str(t["id"]): t for t in targets}
        collided_ids: set[str] = set()
        id_list = [str(t["id"]) for t in targets if out.get(str(t["id"]))]
        for i in range(len(id_list)):
            for j in range(i + 1, len(id_list)):
                if bbox_iou(out.get(id_list[i]), out.get(id_list[j])) > 0.70:
                    collided_ids.add(id_list[i])
                    collided_ids.add(id_list[j])

        empty_bg_ids = {
            sid for sid, box in out.items()
            if box and is_low_detail_background_crop(keyframe_path, box)
        }
        retry_ids = [str(t["id"]) for t in targets if str(t["id"]) in (collided_ids | empty_bg_ids)]
        if retry_ids:
            claimed_boxes: List[Tuple[str, List[int]]] = [
                (sid, box) for sid, box in out.items() if box and sid not in collided_ids
            ]
            async with httpx.AsyncClient(timeout=180.0) as client:
                served_model = await self._resolve_served_model(client)
                for sid in retry_ids:
                    t = target_by_id[sid]
                    lbl = str(t.get("label") or "").strip()
                    desc = str(t.get("description") or "").strip()
                    avoid_list = [b for other_id, b in claimed_boxes if other_id != sid]
                    avoid_clause = (
                        "\nIMPORTANT: Other characters already occupy these boxes — DO NOT return any box "
                        f"overlapping them: {json.dumps(avoid_list)}"
                        if avoid_list
                        else ""
                    )
                    single_prompt = (
                        "You are a precise 2D visual grounding assistant inspecting ONLY this single still frame.\n"
                        f'Locate ONLY this ONE specific subject: label="{lbl}" | description="{desc}".\n'
                        "Pay close attention to spatial clues in the description (e.g., 'left side', 'right side', 'foreground', 'background') "
                        "and exact species/color/shape.\n"
                        "- Return a tight bounding box `bbox_2d` as `[x1, y1, x2, y2]` in 0-1000 normalized coordinates.\n"
                        "- NEVER box empty air, sky, or a different character."
                        f"{avoid_clause}\n"
                        "- If this specific subject is NOT visibly present in this frame, return `null`.\n\n"
                        'Respond with ONLY valid JSON:\n{"bbox_2d": [x1, y1, x2, y2]}'
                    )
                    try:
                        s_txt = await self._chat_json_request(
                            client,
                            served_model=served_model,
                            user_text=single_prompt,
                            user_parts_oai=[
                                {"type": "text", "text": single_prompt},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                            ],
                            images_b64=[img_b64],
                            temperature=0.0,
                            max_tokens=220,
                            keep_alive=keep_alive,
                            error_prefix="Vision single-box API",
                        )
                        s_parsed = _extract_json_object(s_txt)
                        new_box = sanitize_bbox_2d(s_parsed.get("bbox_2d") or s_parsed.get("bbox"))
                        if new_box and not is_low_detail_background_crop(keyframe_path, new_box):
                            out[sid] = new_box
                            claimed_boxes.append((sid, new_box))
                        elif sid in empty_bg_ids and not new_box:
                            out[sid] = None
                    except Exception:
                        pass
        return out
