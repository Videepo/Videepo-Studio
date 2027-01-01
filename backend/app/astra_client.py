from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config, media

ASTRA_MODEL_ID = "gpt-6.3-astra"
MAX_SCENE_CHUNKS = 8

_HEALTH_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}


def _load_font(size: int = 15):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def find_codex_executable() -> Optional[str]:
    if os.name == "nt":
        for name in ("codex.cmd", "codex.exe", "codex"):
            found = shutil.which(name)
            if found:
                return found
    else:
        found = shutil.which("codex")
        if found:
            return found
    return None


def check_codex_cli_health_sync(force: bool = False) -> Dict[str, Any]:
    """Read-only health & readiness check for subscription-backed GPT-6.3 Astra via Codex CLI."""
    import time

    now = time.time()
    if not force and _HEALTH_CACHE["data"] is not None and (now - _HEALTH_CACHE["ts"]) < 60.0:
        return dict(_HEALTH_CACHE["data"])

    exe = find_codex_executable()
    auth_path = Path.home() / ".codex" / "auth.json"
    auth_present = auth_path.is_file()
    version = None
    error = None

    if exe:
        try:
            res = subprocess.run(
                [exe, "--version"],
                capture_output=True,
                text=True,
                timeout=6,
                stdin=subprocess.DEVNULL,
            )
            if res.returncode == 0:
                version = (res.stdout or res.stderr).strip()
            else:
                error = (res.stderr or res.stdout).strip()[:200]
        except Exception as exc:
            error = str(exc)
    else:
        error = "Codex CLI not installed on PATH"

    info: Dict[str, Any] = {
        "available": bool(exe and auth_present and version),
        "cli_installed": bool(exe),
        "cli_version": version,
        "auth_present": auth_present,
        "model": ASTRA_MODEL_ID,
        "transport": "codex_subscription",
        "native_video_tool": False,
        "input_mode": "multimodal_filmstrip_plus_audio_envelope",
        "max_scene_chunks": MAX_SCENE_CHUNKS,
    }
    if error:
        info["error"] = error
    elif not auth_present:
        info["error"] = "Codex login required (`codex login`)"

    _HEALTH_CACHE["ts"] = now
    _HEALTH_CACHE["data"] = info
    return dict(info)


async def check_codex_cli_health(force: bool = False) -> Dict[str, Any]:
    return await asyncio.to_thread(check_codex_cli_health_sync, force)


def check_astra_health_sync(force: bool = False) -> Dict[str, Any]:
    """
    Backwards-compatible readiness check for the active Frontier `vision_director`
    (Codex CLI Subscription, Google Gemini Pro API, or OpenAI API).
    """
    codex_info = check_codex_cli_health_sync(force=force)
    try:
        from .frontier import registry as frontier_registry

        cfg = frontier_registry.get_frontier_settings()
        f_state = frontier_registry._check_provider_readiness_sync(cfg, codex_info)
        vis = (f_state.get("capabilities") or {}).get("vision_director") or {}
        if f_state.get("strict_local_only"):
            out = dict(codex_info)
            out["available"] = False
            out["error"] = "Strict Local-Only Mode enabled in Studio Settings"
            return out
        if vis.get("available"):
            out = dict(codex_info)
            out["available"] = True
            out["provider"] = vis.get("provider")
            out["model"] = vis.get("model") or codex_info["model"]
            out["transport"] = vis.get("transport") or codex_info["transport"]
            out["label"] = vis.get("label") or "Frontier Director"
            out.pop("error", None)
            return out
        if (cfg.get("routing") or {}).get("vision_director") == "disabled":
            out = dict(codex_info)
            out["available"] = False
            out["error"] = "Frontier Director disabled in Studio Settings"
            return out
    except Exception:
        pass
    return codex_info


async def check_astra_health(force: bool = False) -> Dict[str, Any]:
    return await asyncio.to_thread(check_astra_health_sync, force)


def extract_audio_envelope_summary(clip_path: Optional[Path], duration_sec: float = 0.0) -> str:
    """
    Zero-cost (<40ms) local acoustic timeline via FFmpeg + NumPy so GPT-6.3 Astra knows
    exact loudness peaks, speech-band energy, and quiet moments even when codex exec
    inspects visual filmstrips.
    """
    if not clip_path or not clip_path.is_file():
        return "No audio stream available."
    if not media.has_audio_stream(clip_path):
        return "Clip has no audio track."

    sr = 8000
    try:
        cmd = [
            media.find_ffmpeg(),
            "-v",
            "error",
            "-i",
            str(clip_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "f32le",
            "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=10, stdin=subprocess.DEVNULL)
        if res.returncode != 0 or not res.stdout:
            return "Audio track present but unreadable."
        samples = np.frombuffer(res.stdout, dtype=np.float32)
        if samples.size < 160:
            return "Audio track nearly silent."
    except Exception:
        return "Audio track present (envelope unavailable)."

    total_rms = float(np.sqrt(np.mean(samples**2)) + 1e-9)
    total_db = 20.0 * float(np.log10(total_rms))
    win = max(1, int(sr * 0.25))  # 250ms buckets
    n_buckets = max(1, samples.size // win)
    bucket_dbs: List[tuple[float, float]] = []
    for i in range(n_buckets):
        seg = samples[i * win : (i + 1) * win]
        rms = float(np.sqrt(np.mean(seg**2)) + 1e-9)
        db_val = 20.0 * float(np.log10(rms))
        bucket_dbs.append((i * 0.25, db_val))

    peaks = [t for t, d in bucket_dbs if d > max(total_db + 4.0, -18.0)]
    quiet = [t for t, d in bucket_dbs if d < -42.0]

    # Simple spectral centroid check for vocal/dialogue energy (300-3400Hz)
    fft = np.abs(np.fft.rfft(samples[: min(samples.size, sr * 10)]))
    freqs = np.fft.rfftfreq(min(samples.size, sr * 10), d=1.0 / sr)
    speech_mask = (freqs >= 300) & (freqs <= 3400)
    speech_ratio = float(np.sum(fft[speech_mask]) / (np.sum(fft) + 1e-9))

    dur_label = f"{duration_sec:.2f}s" if duration_sec > 0 else f"{samples.size / sr:.2f}s"
    parts = [f"Audio ({dur_label}): avg {total_db:.1f} dBFS"]
    if total_db < -42.0:
        parts.append("mostly silent/ambient")
    elif speech_ratio > 0.58:
        parts.append("strong mid-band vocal/dialogue energy")
    else:
        parts.append("broadband SFX/music energy")
    if peaks:
        pts = ", ".join(f"{t:.2f}s" for t in peaks[:5])
        parts.append(f"loud peak(s) at {pts}")
    if quiet and len(quiet) < n_buckets:
        parts.append(f"{len(quiet) * 0.25:.1f}s quiet sections")
    return "; ".join(parts) + "."


def build_qa_comparison_filmstrip(
    source_clip_path: Path,
    rendered_clip_path: Path,
    out_path: Path,
    num_samples: int = 6,
) -> Path:
    """
    Build a synchronized Source (LEFT) vs Rendered (RIGHT) chronological comparison
    filmstrip so GPT-6.3 Astra can spot mid-clip temporal defects, hallucinated objects,
    flicker, identity drift, and motion mismatches with timestamp precision.
    """
    cap_s = cv2.VideoCapture(str(source_clip_path))
    cap_r = cv2.VideoCapture(str(rendered_clip_path))
    if not cap_s.isOpened() or not cap_r.isOpened():
        cap_s.release()
        cap_r.release()
        raise RuntimeError("Failed to open source or rendered clip for QA comparison")

    try:
        ns = int(cap_s.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        nr = int(cap_r.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        fps_s = float(cap_s.get(cv2.CAP_PROP_FPS) or 16.0)
        fps_r = float(cap_r.get(cv2.CAP_PROP_FPS) or 16.0)
        count = max(2, min(num_samples, ns, nr))

        pairs: list[tuple[int, int, Image.Image, Image.Image]] = []
        for i in range(count):
            frac = i / float(max(1, count - 1))
            fi_s = min(ns - 1, int(round(frac * (ns - 1))))
            fi_r = min(nr - 1, int(round(frac * (nr - 1))))
            cap_s.set(cv2.CAP_PROP_POS_FRAMES, fi_s)
            cap_r.set(cv2.CAP_PROP_POS_FRAMES, fi_r)
            ok_s, bgr_s = cap_s.read()
            ok_r, bgr_r = cap_r.read()
            if ok_s and ok_r:
                pairs.append(
                    (
                        fi_s,
                        fi_r,
                        Image.fromarray(cv2.cvtColor(bgr_s, cv2.COLOR_BGR2RGB)),
                        Image.fromarray(cv2.cvtColor(bgr_r, cv2.COLOR_BGR2RGB)),
                    )
                )
    finally:
        cap_s.release()
        cap_r.release()

    if not pairs:
        raise RuntimeError("Could not sample synchronized frames from clips")

    tile_w = 340
    tile_h = 240
    hdr_h = 26
    pad = 10
    cols = 2  # Left = Source, Right = Rendered
    rows = len(pairs)
    canvas_w = cols * tile_w + 3 * pad
    canvas_h = rows * (hdr_h + tile_h) + (rows + 1) * pad + 34
    canvas = Image.new("RGB", (canvas_w, canvas_h), (14, 17, 26))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(16)
    lbl_font = _load_font(13)

    draw.rectangle([0, 0, canvas_w, 34], fill=(20, 26, 44))
    draw.text((pad, 8), "LEFT: ORIGINAL SOURCE CHUNK", fill=(125, 211, 252), font=title_font)
    draw.text((pad * 2 + tile_w, 8), "RIGHT: RENDERED OUTPUT CHUNK", fill=(110, 231, 183), font=title_font)

    for r_idx, (fi_s, fi_r, im_s, im_r) in enumerate(pairs):
        y0 = 34 + pad + r_idx * (hdr_h + tile_h + pad)
        for c_idx, (im, tag, bar_col) in enumerate(
            [
                (im_s, f"SRC · F{fi_s} ({fi_s / fps_s:.2f}s)", (22, 54, 76)),
                (im_r, f"OUT · F{fi_r} ({fi_r / fps_r:.2f}s)", (20, 68, 52)),
            ]
        ):
            x0 = pad + c_idx * (tile_w + pad)
            draw.rectangle([x0, y0, x0 + tile_w, y0 + hdr_h + tile_h], fill=(8, 10, 15), outline=(65, 80, 115), width=2)
            draw.rectangle([x0, y0, x0 + tile_w, y0 + hdr_h], fill=bar_col)
            draw.text((x0 + 8, y0 + 5), tag, fill=(240, 246, 255), font=lbl_font)
            thumb = im.copy()
            thumb.thumbnail((tile_w - 6, tile_h - 6), Image.Resampling.LANCZOS)
            iw, ih = thumb.size
            canvas.paste(thumb, (x0 + (tile_w - iw) // 2, y0 + hdr_h + (tile_h - ih) // 2))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.jpg")
    canvas.save(tmp, format="JPEG", quality=88)
    tmp.replace(out_path)
    return out_path


def build_scene_storyboard(
    chunks: Sequence[Dict[str, Any]],
    out_path: Path,
) -> Path:
    """
    Build a labeled multi-chunk Scene Storyboard (START, MID, END per chunk, up to 8 chunks)
    so GPT-6.3 Astra can direct an entire contiguous scene in ONE single subscription call.
    """
    rows_data: List[tuple[int, float, List[tuple[str, Image.Image]]]] = []
    for ch in list(chunks)[:MAX_SCENE_CHUNKS]:
        cidx = int(ch["chunk_index"])
        dur = float(ch.get("duration_sec") or 0.0)
        clip_str = ch.get("source_clip_av_path") or ch.get("source_clip_raw_path")
        kf_str = ch.get("source_keyframe_path")
        frames: List[tuple[str, Image.Image]] = []

        if clip_str and Path(clip_str).is_file():
            cap = cv2.VideoCapture(str(clip_str))
            if cap.isOpened():
                try:
                    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
                    picks = [("START", 0), ("MID", max(0, n // 2)), ("END", max(0, n - 1))]
                    for tag, fi in picks:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                        ok, bgr = cap.read()
                        if ok:
                            frames.append((f"{tag} F{fi}", Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
                finally:
                    cap.release()
        if not frames and kf_str and Path(kf_str).is_file():
            with Image.open(kf_str) as im:
                frames.append(("KF", im.convert("RGB").copy()))
        if frames:
            rows_data.append((cidx, dur, frames))

    if not rows_data:
        raise RuntimeError("No readable chunk frames for scene storyboard")

    tile_w = 290
    tile_h = 200
    hdr_h = 26
    pad = 8
    cols = 3
    rows = len(rows_data)
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = rows * (hdr_h + tile_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (14, 17, 26))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(13)

    for r_idx, (cidx, dur, frames) in enumerate(rows_data):
        y0 = pad + r_idx * (hdr_h + tile_h + pad)
        for c_idx, (tag, im) in enumerate(frames[:3]):
            x0 = pad + c_idx * (tile_w + pad)
            draw.rectangle([x0, y0, x0 + tile_w, y0 + hdr_h + tile_h], fill=(9, 11, 16), outline=(65, 82, 118), width=2)
            draw.rectangle([x0, y0, x0 + tile_w, y0 + hdr_h], fill=(32, 42, 74))
            draw.text((x0 + 7, y0 + 5), f"Chunk #{cidx:04d} ({dur:.1f}s) · {tag}", fill=(235, 244, 255), font=font)
            thumb = im.copy()
            thumb.thumbnail((tile_w - 6, tile_h - 6), Image.Resampling.LANCZOS)
            iw, ih = thumb.size
            canvas.paste(thumb, (x0 + (tile_w - iw) // 2, y0 + hdr_h + (tile_h - ih) // 2))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.jpg")
    canvas.save(tmp, format="JPEG", quality=86)
    tmp.replace(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Strict JSON Schemas for GPT-6.3 Astra Structured Outputs
# ---------------------------------------------------------------------------

SCHEMA_CHUNK_ESCALATION: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "scene_type": {
            "type": "string",
            "enum": ["empty_environment", "space_or_fx", "character_shot", "vehicle_or_ship", "fade_or_dark"],
        },
        "scene_description": {"type": "string"},
        "lighting_and_setting": {"type": "string"},
        "audio_cues": {"type": "string"},
        "recommended_keyframe_offset": {"type": "integer"},
        "keyframe_offset_reason": {"type": "string"},
        "matched_characters": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "asset_id": {"type": "string"},
                    "confidence": {"type": "number"},
                    "detected_angle": {
                        "type": "string",
                        "enum": ["front", "three_quarter", "side", "back", "closeup"],
                    },
                    "reason": {"type": "string"},
                },
                "required": ["asset_id", "confidence", "detected_angle", "reason"],
            },
        },
        "unregistered_characters": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"label": {"type": "string"}, "description": {"type": "string"}},
                "required": ["label", "description"],
            },
        },
        "camera_motion": {
            "type": "string",
            "enum": [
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
            ],
        },
        "motion_description": {"type": "string"},
        "motion_intensity": {"type": "string", "enum": ["minimal", "moderate", "high"]},
        "mid_chunk_entrances": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"label": {"type": "string"}, "description": {"type": "string"}},
                "required": ["label", "description"],
            },
        },
        "director_notes": {"type": "string"},
    },
    "required": [
        "scene_type",
        "scene_description",
        "lighting_and_setting",
        "audio_cues",
        "recommended_keyframe_offset",
        "keyframe_offset_reason",
        "matched_characters",
        "unregistered_characters",
        "camera_motion",
        "motion_description",
        "motion_intensity",
        "mid_chunk_entrances",
        "director_notes",
    ],
}

SCHEMA_SCENE_DIRECTOR: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "scene_lighting_bible": {"type": "string"},
        "color_palette_guidance": {"type": "string"},
        "director_summary": {"type": "string"},
        "chunk_plans": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "chunk_index": {"type": "integer"},
                    "scene_type": {
                        "type": "string",
                        "enum": ["empty_environment", "space_or_fx", "character_shot", "vehicle_or_ship", "fade_or_dark"],
                    },
                    "scene_description": {"type": "string"},
                    "lighting_and_setting": {"type": "string"},
                    "motion_description": {"type": "string"},
                    "camera_motion": {
                        "type": "string",
                        "enum": [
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
                        ],
                    },
                    "motion_intensity": {"type": "string", "enum": ["minimal", "moderate", "high"]},
                    "recommended_keyframe_offset": {"type": "integer"},
                    "look_ref_chunk_index": {"type": ["integer", "null"]},
                    "color_match_recommended": {"type": "boolean"},
                    "recommended_video_mode": {"type": "string", "enum": ["dev", "distilled"]},
                    "canny_low": {"type": "number"},
                    "canny_high": {"type": "number"},
                    "director_note": {"type": "string"},
                },
                "required": [
                    "chunk_index",
                    "scene_type",
                    "scene_description",
                    "lighting_and_setting",
                    "motion_description",
                    "camera_motion",
                    "motion_intensity",
                    "recommended_keyframe_offset",
                    "look_ref_chunk_index",
                    "color_match_recommended",
                    "recommended_video_mode",
                    "canny_low",
                    "canny_high",
                    "director_note",
                ],
            },
        },
    },
    "required": ["scene_lighting_bible", "color_palette_guidance", "director_summary", "chunk_plans"],
}

SCHEMA_OUTPUT_QA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "overall_verdict": {"type": "string", "enum": ["pass", "minor_issues", "needs_rerender"]},
        "quality_score": {"type": "integer", "minimum": 1, "maximum": 10},
        "summary": {"type": "string"},
        "defects": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "timestamp_sec": {"type": "number"},
                    "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                    "category": {
                        "type": "string",
                        "enum": [
                            "hallucinated_object",
                            "canny_edge_artifact",
                            "character_identity_loss",
                            "temporal_flicker",
                            "motion_mismatch",
                            "lighting_or_color_drift",
                            "prompt_ambiguity",
                        ],
                    },
                    "description": {"type": "string"},
                },
                "required": ["timestamp_sec", "severity", "category", "description"],
            },
        },
        "recommended_fix": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "fix_summary": {"type": "string"},
                "apply_stage": {"type": "string", "enum": ["none", "keyframe", "clip", "both"]},
                "suggested_keyframe_offset": {"type": ["integer", "null"]},
                "suggested_style_prompt_replace": {"type": ["string", "null"]},
                "suggested_style_prompt_append": {"type": "string"},
                "suggested_style_neg_append": {"type": "string"},
                "suggested_video_prompt_replace": {"type": ["string", "null"]},
                "suggested_video_prompt_append": {"type": "string"},
                "suggested_video_neg_append": {"type": "string"},
                "suggested_canny_low": {"type": ["number", "null"]},
                "suggested_canny_high": {"type": ["number", "null"]},
                "suggested_stage1_mode": {"type": ["string", "null"], "enum": ["dev", "distilled", None]},
                "enable_color_match": {"type": ["boolean", "null"]},
            },
            "required": [
                "fix_summary",
                "apply_stage",
                "suggested_keyframe_offset",
                "suggested_style_prompt_replace",
                "suggested_style_prompt_append",
                "suggested_style_neg_append",
                "suggested_video_prompt_replace",
                "suggested_video_prompt_append",
                "suggested_video_neg_append",
                "suggested_canny_low",
                "suggested_canny_high",
                "suggested_stage1_mode",
                "enable_color_match",
            ],
        },
    },
    "required": ["overall_verdict", "quality_score", "summary", "defects", "recommended_fix"],
}

SCHEMA_CHARACTER_ARCHITECT: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "source_description": {"type": "string"},
        "target_description": {"type": "string"},
        "recommended_lora_trigger": {"type": "string"},
        "consistency_score": {"type": "integer"},
        "sheet_critique": {"type": "string"},
        "weak_angles": {
            "type": "array",
            "items": {"type": "string"},
        },
        "angle_captions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "view_angle": {"type": "string"},
                    "caption": {"type": "string"},
                },
                "required": ["view_angle", "caption"],
            },
        },
    },
    "required": [
        "source_description",
        "target_description",
        "recommended_lora_trigger",
        "consistency_score",
        "sheet_critique",
        "weak_angles",
        "angle_captions",
    ],
}


async def run_codex_cli_json(
    prompt: str,
    schema: Dict[str, Any],
    image_paths: Sequence[Path],
    model_id: str = ASTRA_MODEL_ID,
    reasoning_effort: str = "medium",
    timeout_sec: float = 180.0,
    cancel_event: Optional[asyncio.Event] = None,
) -> Dict[str, Any]:
    """
    Invoke GPT-6.3 Astra via the sanctioned subscription-backed `codex exec` CLI in an
    isolated read-only ephemeral workspace with strict JSON Schema output enforcement.
    Never touches raw auth files, never modifies repo files, and cleanly supports cancellation.
    """
    exe = find_codex_executable()
    if not exe:
        raise RuntimeError("Codex CLI is not installed on PATH. Install `@openai/codex` and sign in with `codex login`.")
    if not (Path.home() / ".codex" / "auth.json").is_file():
        raise RuntimeError("Codex subscription login not found (`~/.codex/auth.json`). Run `codex login` first.")

    td = Path(tempfile.mkdtemp(prefix="videepo_astra_"))
    try:
        schema_path = td / "schema.json"
        out_path = td / "out.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")

        staged_imgs: List[Path] = []
        for idx, img_p in enumerate(image_paths):
            if img_p and img_p.is_file():
                ext = img_p.suffix.lower() if img_p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else ".png"
                dst = td / f"input_{idx + 1:02d}{ext}"
                shutil.copy2(img_p, dst)
                staged_imgs.append(dst)

        cmd = [
            exe,
            "exec",
            "-m",
            model_id or ASTRA_MODEL_ID,
            "-c",
            f'model_reasoning_effort="{reasoning_effort}"',
            "-s",
            "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "-C",
            str(td),
            "--output-schema",
            str(schema_path),
            "-o",
            str(out_path),
        ]
        for sp in staged_imgs:
            cmd.extend(["-i", str(sp)])
        cmd.append("-")

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        async def _communicate():
            return await proc.communicate(input=prompt.encode("utf-8"))

        comm_task = asyncio.create_task(_communicate())
        cancel_task = asyncio.create_task(cancel_event.wait()) if cancel_event else None

        try:
            if cancel_task:
                done, _ = await asyncio.wait(
                    {comm_task, cancel_task},
                    timeout=timeout_sec,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if cancel_task in done:
                    proc.kill()
                    await proc.wait()
                    comm_task.cancel()
                    raise InterruptedError("Astra request canceled by user")
                if comm_task not in done:
                    proc.kill()
                    await proc.wait()
                    raise TimeoutError(f"GPT-6.3 Astra timed out after {int(timeout_sec)}s")
                stdout_b, stderr_b = comm_task.result()
            else:
                stdout_b, stderr_b = await asyncio.wait_for(comm_task, timeout=timeout_sec)
        finally:
            if cancel_task and not cancel_task.done():
                cancel_task.cancel()

        if proc.returncode != 0:
            err_txt = (stderr_b or stdout_b or b"").decode("utf-8", errors="replace").strip()
            # Surface clean quota/rate-limit message without raw headers
            if "rate limit" in err_txt.lower() or "429" in err_txt or "quota" in err_txt.lower():
                raise RuntimeError("Codex subscription rate limit or quota reached. Wait for window reset or use local qwen3-vl:32b.")
            raise RuntimeError(f"Codex Astra exited with code {proc.returncode}: {err_txt[-400:]}")

        if not out_path.is_file():
            raise RuntimeError("Codex Astra returned without writing structured output file.")

        raw = out_path.read_text(encoding="utf-8").strip()
        return json.loads(raw)
    finally:
        shutil.rmtree(td, ignore_errors=True)


async def run_astra_json(
    prompt: str,
    schema: Dict[str, Any],
    image_paths: Sequence[Path],
    reasoning_effort: str = "medium",
    timeout_sec: float = 180.0,
    cancel_event: Optional[asyncio.Event] = None,
    is_automation: bool = False,
) -> Dict[str, Any]:
    """
    Unified Frontier `vision_director` entrypoint.
    Routes through `frontier.run_frontier_vision_director` (Codex CLI Subscription, Gemini Pro API, or OpenAI API)
    while honoring Studio Settings routing, monthly budget soft-caps, and automation guardrails.
    """
    from .frontier import registry as frontier_registry

    return await frontier_registry.run_frontier_vision_director(
        prompt=prompt,
        schema=schema,
        image_paths=image_paths,
        reasoning_effort=reasoning_effort,
        timeout_sec=timeout_sec,
        cancel_event=cancel_event,
        is_automation=is_automation,
    )


# ---------------------------------------------------------------------------
# Videepo Calibration Dojo — Anchored Pairwise & Batched Matrix Astra Judges
# ---------------------------------------------------------------------------

DOJO_RUBRIC_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "photorealism": {"type": "number", "minimum": 1, "maximum": 10},
        "structure_fidelity": {"type": "number", "minimum": 1, "maximum": 10},
        "character_consistency": {"type": "number", "minimum": 1, "maximum": 10},
        "artifact_freedom": {"type": "number", "minimum": 1, "maximum": 10},
        "temporal_stability": {"type": "number", "minimum": 1, "maximum": 10},
    },
    "required": [
        "photorealism",
        "structure_fidelity",
        "character_consistency",
        "artifact_freedom",
        "temporal_stability",
    ],
}

DOJO_TRIAL_JUDGE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "winner": {"type": "string", "enum": ["candidate", "champion", "tie"]},
        "candidate_scores": DOJO_RUBRIC_SCHEMA,
        "primary_defect": {"type": "string"},
        "critique": {"type": "string"},
        "stop_recommended": {"type": "boolean"},
        "next_proposal": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "hypothesis": {"type": "string"},
                "model_id": {"type": ["string", "null"]},
                "steps": {"type": ["integer", "null"]},
                "guidance": {"type": ["number", "null"]},
                "cfg": {"type": ["number", "null"]},
                "denoise": {"type": ["number", "null"]},
                "stage1_mode": {"type": ["string", "null"], "enum": ["dev", "distilled", None]},
                "stage1_steps": {"type": ["integer", "null"]},
                "stage1_cfg": {"type": ["number", "null"]},
                "canny_low": {"type": ["number", "null"]},
                "canny_high": {"type": ["number", "null"]},
                "ic_lora_strength": {"type": ["number", "null"]},
                "guide_strength": {"type": ["number", "null"]},
                "frame0_s1_strength": {"type": ["number", "null"]},
                "frame0_s2_strength": {"type": ["number", "null"]},
                "two_stage_upscale": {"type": ["boolean", "null"]},
                "vace_strength": {"type": ["number", "null"]},
                "high_end_step": {"type": ["integer", "null"]},
                "wan_shift": {"type": ["number", "null"]},
                "pin_frame0": {"type": ["boolean", "null"]},
                "stabilize_exposure": {"type": ["boolean", "null"]},
                "anchor_mode": {"type": ["string", "null"], "enum": ["start_only", "start_end", "start_mid_end", None]},
                "anchor_strength": {"type": ["number", "null"]},
                "control_mode": {"type": ["string", "null"], "enum": ["canny", "depth", "canny_depth", "vda_depth", "vda_canny_depth", None]},
                "seed": {"type": ["integer", "null"]},
                "prompt_append": {"type": ["string", "null"]},
                "neg_prompt_append": {"type": ["string", "null"]},
            },
            "required": [
                "hypothesis",
                "model_id",
                "steps",
                "guidance",
                "cfg",
                "denoise",
                "stage1_mode",
                "stage1_steps",
                "stage1_cfg",
                "canny_low",
                "canny_high",
                "ic_lora_strength",
                "guide_strength",
                "frame0_s1_strength",
                "frame0_s2_strength",
                "two_stage_upscale",
                "vace_strength",
                "high_end_step",
                "wan_shift",
                "pin_frame0",
                "stabilize_exposure",
                "anchor_mode",
                "anchor_strength",
                "control_mode",
                "seed",
                "prompt_append",
                "neg_prompt_append",
            ],
        },
    },
    "required": [
        "winner",
        "candidate_scores",
        "primary_defect",
        "critique",
        "stop_recommended",
        "next_proposal",
    ],
}

DOJO_MATRIX_JUDGE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "winner_label": {"type": "string"},
        "overall_summary": {"type": "string"},
        "rankings": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "label": {"type": "string"},
                    "scores": DOJO_RUBRIC_SCHEMA,
                    "strengths": {"type": "string"},
                    "defects": {"type": "string"},
                },
                "required": ["label", "scores", "strengths", "defects"],
            },
        },
    },
    "required": ["winner_label", "overall_summary", "rankings"],
}


def normalize_qa_score(raw: Any, default: float = 8.0) -> float:
    """Normalize an Astra Output QA quality_score strictly onto a 1.0–10.0 scale (handles 0–100 drift)."""
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if val > 10.0:
        val = val / 10.0
    return round(max(1.0, min(10.0, val)), 1)


def compute_weighted_dojo_score(stage: str, scores: Dict[str, Any]) -> float:
    """Compute a deterministic weighted 1-10 quality score from the 5-axis rubric."""
    p = float(scores.get("photorealism", 5.0))
    s = float(scores.get("structure_fidelity", 5.0))
    c = float(scores.get("character_consistency", 5.0))
    a = float(scores.get("artifact_freedom", 5.0))
    t = float(scores.get("temporal_stability", 5.0))
    if stage == "keyframe":
        val = 0.28 * p + 0.27 * s + 0.20 * c + 0.25 * a
    else:
        val = 0.22 * p + 0.22 * s + 0.16 * c + 0.22 * a + 0.18 * t
    return round(max(1.0, min(10.0, val)), 2)


async def astra_judge_dojo_trial(
    stage: str,
    comparison_sheet: Path,
    candidate_model: str,
    candidate_params: Dict[str, Any],
    candidate_prompt_append: str,
    candidate_neg_append: str,
    candidate_metrics: Dict[str, Any],
    champion_context: Optional[Dict[str, Any]],
    history_notes: List[str],
    allow_param_tuning: bool,
    allow_prompt_tuning: bool,
    allow_model_switching: bool,
    target_style_summary: str = "",
    playbook_lessons: Optional[List[str]] = None,
    reasoning_effort: str = "medium",
    cancel_event: Optional[asyncio.Event] = None,
    director_feedback: str = "",
    lock_seed: bool = True,
    base_prompt_preview: str = "",
) -> Dict[str, Any]:
    """
    Anchored Keyframe-Aware GPT-6.3 Astra pairwise judge for a Calibration Dojo iteration.
    Compares NEW CANDIDATE against ORIGINAL SOURCE (motion/silhouette) and TARGET STYLIZED KEYFRAME (look/identity),
    leverages the persistent Cross-Run Playbook, and proposes at most 2-3 bounded knob deltas.
    """
    champ_block = (
        f"CURRENT CHAMPION:\n  model={champion_context['model_id']}\n  weighted_score={champion_context['weighted_score']}\n"
        f"  params={json.dumps(champion_context['params'])}\n  prompt_append={champion_context.get('prompt_append', '')!r}\n"
        f"  neg_prompt_append={champion_context.get('neg_prompt_append', '')!r}\n"
        f"  local_metrics={json.dumps(champion_context.get('local_metrics') or {})}"
        if champion_context
        else "CURRENT CHAMPION: None yet (this is Iteration 1 baseline — set winner='candidate')."
    )
    hist_block = "\n".join(f"  - {h}" for h in history_notes[-6:]) if history_notes else "  (None yet)"
    play_block = (
        "\n".join(f"  * {p}" for p in (playbook_lessons or [])[:8])
        if playbook_lessons
        else "  (No prior playbook lessons yet.)"
    )
    style_block = (
        f"\nTARGET CREATIVE STYLE & CHARACTER INTENT (DO NOT penalize intentional redesigns matching this or the TARGET STYLIZED KEYFRAME!):\n  {target_style_summary}\n"
        if target_style_summary
        else ""
    )

    allowed_knobs: List[str] = []
    if allow_param_tuning:
        if stage == "keyframe":
            allowed_knobs.append("Keyframe params: FLUX.2 (steps 18-42, guidance 2.0-6.5); Qwen-Edit (steps 16-42, cfg 2.5-7.0, denoise 0.65-1.0)")
        else:
            allowed_knobs.append(
                "Video params: LTX-2.3 (stage1_mode dev|distilled, stage1_steps 15-36, stage1_cfg 1.8-5.0, "
                "control_mode canny|depth|canny_depth|vda_depth|vda_canny_depth, canny_low 0.08-0.42, canny_high 0.25-0.80, "
                "ic_lora_strength 0.55-1.20, guide_strength 0.55-1.20, "
                "frame0_s1_strength 0.50-1.0, frame0_s2_strength 0.60-1.0, two_stage_upscale true|false, "
                "anchor_mode start_only|start_end|start_mid_end, anchor_strength 0.45-0.90); "
                "Wan 2.2 VACE (steps 14-30, high_end_step 6-24, wan_shift 4.0-12.0, cfg 3.0-7.0, vace_strength 0.50-1.0, "
                "control_mode canny|depth|canny_depth|vda_depth|vda_canny_depth, canny_low 0.10-0.45, canny_high 0.25-0.80, "
                "pin_frame0 true|false, stabilize_exposure true|false, anchor_mode start_only|start_end|start_mid_end, anchor_strength 0.45-0.85)"
            )
        if not lock_seed:
            allowed_knobs.append(
                "Seed variation ENABLED (`lock_seed=false`): for anatomical hallucinations (extra limbs, duplicate heads, phantom objects), "
                "you MAY propose a new integer `seed` (e.g. seed + 101) alongside structure/anchor/negative-prompt edits to escape a bad noise basin."
            )
        else:
            allowed_knobs.append("Seed LOCKED (`lock_seed=true`): return null for `seed`.")
    else:
        allowed_knobs.append("Parameter tuning DISABLED: return null for all numeric/boolean parameter fields.")

    if allow_prompt_tuning:
        allowed_knobs.append("Prompt tuning ENABLED: you may provide short, surgical `prompt_append` / `neg_prompt_append` strings (<=25 words each).")
    else:
        allowed_knobs.append("Prompt tuning DISABLED: return null for prompt_append and neg_prompt_append.")

    if allow_model_switching:
        models_str = "flux2_dev | qwen_edit_2511" if stage == "keyframe" else "ltx23 | wan22_vace"
        allowed_knobs.append(f"Model switching ENABLED: you may propose switching `model_id` among [{models_str}].")
    else:
        allowed_knobs.append("Model switching DISABLED: return null for model_id.")

    split_rule = (
        "- SPLIT RUBRIC FOR VIDEO: Judge `structure_fidelity` & `temporal_stability` against ORIGINAL SOURCE (motion timing, head/body rotation, camera move, silhouette). "
        "Judge `photorealism`, `character_consistency`, & `artifact_freedom` against the TARGET STYLIZED KEYFRAME & TARGET STYLE INTENT (do NOT penalize a photoreal/biomechanical redesign that faithfully matches the Target Stylized Keyframe!).\n"
        if stage == "video"
        else "- Judge photorealism, structural faithfulness to ORIGINAL SOURCE pose/framing, character design fidelity, and freedom from artifacts.\n"
    )

    feedback_clean = (director_feedback or "").strip()
    feedback_block = ""
    if feedback_clean:
        if champion_context is None:
            feedback_block = (
                "\nHUMAN DIRECTOR CRITIQUE ON THIS PARENT BASELINE (MANDATORY DEFECT TARGET):\n"
                f"  \"{feedback_clean}\"\n"
                "  INSTRUCTIONS:\n"
                "  1. The human director liked this parent render overall EXCEPT for the defect above.\n"
                "  2. Penalize `artifact_freedom` / `structure_fidelity` appropriately on this parent baseline so a truly fixed candidate can cleanly beat its score.\n"
                "  3. Design `next_proposal` specifically to eliminate this defect while preserving the parent's strong lighting, materials, and composition.\n"
                "     (For extra limbs / anatomy hallucinations: tighten structure/anchors such as `start_end`/`start_mid_end`, add targeted negative terms like `extra limb, extra arm, duplicate limbs`, and propose a fresh `seed` if seed variation is enabled.)\n"
            )
        else:
            feedback_block = (
                "\nHUMAN DIRECTOR CRITIQUE (MANDATORY FIX VERIFICATION):\n"
                f"  \"{feedback_clean}\"\n"
                "  INSTRUCTIONS:\n"
                "  1. Inspect EVERY sampled frame closely to verify whether this exact defect is RESOLVED in NEW CANDIDATE vs CURRENT CHAMPION.\n"
                "  2. A candidate that genuinely eliminates the director's flagged defect while preserving look/motion MUST be chosen as `winner='candidate'` over a champion that still exhibits the defect.\n"
                "  3. Do NOT claim the defect is resolved unless every sampled frame is clean; if it persists, explain where you still see it and propose a stronger concrete fix.\n"
            )

    base_prompt_block = (
        f"\nACTIVE CHUNK BASE PROMPT FED TO LOCAL MODEL (your `prompt_append` is appended AFTER this):\n  \"{base_prompt_preview[:480]}\"\n"
        if (base_prompt_preview or "").strip()
        else ""
    )

    prompt = (
        f"You are the Lead VFX Calibration Judge for a local ComfyUI {stage.upper()} model Dojo.\n"
        "Inspect the attached comparison sheet carefully:\n"
        f"{split_rule}"
        "- Be strict and realistic on the 1-10 rubric (5=mediocre/noticeable defects, 7=good, 8.5+=theatrical IMAX VFX).\n"
        "- If CURRENT CHAMPION is shown, pick `winner='candidate'` ONLY if NEW CANDIDATE is genuinely better overall with fewer defects.\n"
        "- For `next_proposal`, change AT MOST 2-3 parameters/clauses targeting the #1 remaining defect. NEVER repeat an already-tried reverted experiment or known Playbook dead end.\n"
        "- For unused fields in `next_proposal`, return null.\n"
        f"{feedback_block}"
        f"{base_prompt_block}"
        f"{style_block}\n"
        f"{champ_block}\n\n"
        f"NEW CANDIDATE:\n  model={candidate_model}\n  params={json.dumps(candidate_params)}\n"
        f"  prompt_append={candidate_prompt_append!r}\n  neg_prompt_append={candidate_neg_append!r}\n"
        f"  local_metrics={json.dumps(candidate_metrics)}\n\n"
        f"CROSS-RUN PLAYBOOK (PROVEN WINS & KNOWN DEAD ENDS FROM PAST SESSIONS):\n{play_block}\n\n"
        f"CURRENT SESSION TRIAL HISTORY:\n{hist_block}\n\n"
        "ALLOWED MUTATION SCOPE:\n" + "\n".join(f"  * {x}" for x in allowed_knobs)
    )

    result = await run_astra_json(
        prompt=prompt,
        schema=DOJO_TRIAL_JUDGE_SCHEMA,
        image_paths=[comparison_sheet],
        reasoning_effort=reasoning_effort,
        timeout_sec=180.0,
        cancel_event=cancel_event,
        is_automation=True,
    )
    result["weighted_score"] = compute_weighted_dojo_score(stage, result.get("candidate_scores") or {})
    return result


async def astra_judge_dojo_matrix(
    stage: str,
    matrix_sheet: Path,
    variant_summaries: List[Dict[str, Any]],
    target_style_summary: str = "",
    reasoning_effort: str = "medium",
    cancel_event: Optional[asyncio.Event] = None,
) -> Dict[str, Any]:
    """
    Single-call batched Keyframe-Aware GPT-6.3 Astra judge for Matrix A/B/C/D Sweep mode.
    Ranks all 2-4 variants against ORIGINAL SOURCE (and TARGET STYLIZED KEYFRAME for video) in ONE Astra call.
    """
    lines = []
    for vs in variant_summaries:
        lines.append(
            f"  - label={vs['label']!r} | model={vs['model_id']} | render_sec={vs['render_seconds']:.1f}s | "
            f"params={json.dumps(vs['params'])} | local_metrics={json.dumps(vs.get('local_metrics') or {})}"
        )

    style_block = (
        f"\nTARGET CREATIVE STYLE & CHARACTER INTENT:\n  {target_style_summary}\n"
        if target_style_summary
        else ""
    )
    split_rule = (
        "For VIDEO variants: judge motion timing, camera movement, and silhouette against ORIGINAL SOURCE; "
        "judge photorealism, materials, and character identity against the TARGET STYLIZED KEYFRAME (never penalize intentional style upgrades matching the keyframe!). "
        "Also watch carefully for any mid-clip popping or unnatural morphing on multi-anchor variants.\n"
        if stage == "video"
        else ""
    )

    prompt = (
        f"You are the Lead VFX Calibration Judge evaluating a batched {stage.upper()} Matrix Sweep.\n"
        "Inspect the attached comparison sheet showing ORIGINAL SOURCE alongside each labeled Variant across the benchmark chunk(s).\n"
        f"{split_rule}"
        f"{style_block}"
        "Score EVERY listed variant strictly on the 1-10 5-axis rubric (5=mediocre/defects, 7=good, 8.5+=theatrical VFX), "
        "return one entry in `rankings` per variant using the EXACT `label` string below, and set `winner_label` to the single best variant.\n\n"
        "VARIANTS TO RANK:\n" + "\n".join(lines)
    )

    result = await run_astra_json(
        prompt=prompt,
        schema=DOJO_MATRIX_JUDGE_SCHEMA,
        image_paths=[matrix_sheet],
        reasoning_effort=reasoning_effort,
        timeout_sec=180.0,
        cancel_event=cancel_event,
        is_automation=True,
    )
    for r in result.get("rankings") or []:
        r["weighted_score"] = compute_weighted_dojo_score(stage, r.get("scores") or {})
    return result
