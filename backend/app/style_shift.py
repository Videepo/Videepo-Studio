"""
EEAAO Rapid Style-Shift & SAM3 Selective Within-Frame Layering Engine (Phase 3).

Supports two unified modes over existing Timeline tracks (`G1`, `G2`, `G3+`) and `minimax_h3` `ffp` 1:1 motion lock:
  1. `full_frame` — Rapid multiverse style-montage beats (`hard_cut`, `flash_pop`, `ripple_wipe`)
     with zero-GPU frame reuse for beats matching the base render.
  2. `sam3_mask` — Open-vocabulary SAM3.1 object/clothing/character matte tracking combined with
     motion-locked style beat renders, morphological edge polish, ripple-wipe entry, and transparent
     WebM VP9 Alpha (`yuva420p`) publishing onto `G2`/`G3`.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import media


VALID_SCOPES = ("full_frame", "sam3_mask", "sam3_replace")
VALID_TRANSITIONS = ("hard_cut", "flash_pop", "ripple_wipe")


def normalize_style_shift_beats(
    raw_beats: Sequence[Dict[str, Any]],
    total_frames: int,
    *,
    base_style_id: Optional[str] = None,
    fill_gaps_with_base: bool = False,
) -> List[Dict[str, Any]]:
    """
    Validate, clamp, sort, and optionally gap-fill style-shift beats within `[0, total_frames)`.
    Raises `ValueError` on empty or overlapping beat ranges.
    """
    n_tot = max(1, int(total_frames))
    if not raw_beats:
        raise ValueError("At least one style beat is required")

    cleaned: List[Dict[str, Any]] = []
    for idx, b in enumerate(raw_beats):
        sf = max(0, min(n_tot, int(b.get("start_frame", 0))))
        raw_ef = b.get("end_frame")
        ef = n_tot if raw_ef is None else max(0, min(n_tot, int(raw_ef)))
        if ef <= sf:
            raise ValueError(f"Beat #{idx + 1} has empty frame range [{sf}, {ef})")
        sp_id = str(b.get("style_profile_id") or "").strip()
        reuse_base = bool(b.get("reuse_base", False))
        if not sp_id and not reuse_base:
            if base_style_id:
                sp_id = base_style_id
            else:
                raise ValueError(f"Beat #{idx + 1} is missing style_profile_id")
        cleaned.append(
            {
                "start_frame": sf,
                "end_frame": ef,
                "style_profile_id": sp_id or (base_style_id or ""),
                "reuse_base": reuse_base,
            }
        )

    cleaned.sort(key=lambda x: (x["start_frame"], x["end_frame"]))
    for i in range(1, len(cleaned)):
        if cleaned[i]["start_frame"] < cleaned[i - 1]["end_frame"]:
            raise ValueError(
                f"Overlapping beats: [{cleaned[i - 1]['start_frame']}, {cleaned[i - 1]['end_frame']}) "
                f"and [{cleaned[i]['start_frame']}, {cleaned[i]['end_frame']})"
            )

    if not fill_gaps_with_base:
        return cleaned

    filled: List[Dict[str, Any]] = []
    cursor = 0
    for b in cleaned:
        if b["start_frame"] > cursor:
            filled.append(
                {
                    "start_frame": cursor,
                    "end_frame": b["start_frame"],
                    "style_profile_id": base_style_id or b["style_profile_id"],
                    "reuse_base": True,
                }
            )
        filled.append(b)
        cursor = b["end_frame"]
    if cursor < n_tot:
        filled.append(
            {
                "start_frame": cursor,
                "end_frame": n_tot,
                "style_profile_id": base_style_id or filled[-1]["style_profile_id"],
                "reuse_base": True,
            }
        )
    return filled


def build_quick_flash_beats(
    total_frames: int,
    style_profile_ids: Sequence[str],
    *,
    beat_frames: int = 8,
    base_style_id: Optional[str] = None,
    bookend_frames: int = 0,
) -> List[Dict[str, Any]]:
    """
    Generate an EEAAO rapid multiverse flash beat sequence across `[0, total_frames)`.
    Optionally bookends the start/end with `bookend_frames` of `reuse_base=True`.
    """
    n_tot = max(1, int(total_frames))
    styles = [str(s).strip() for s in style_profile_ids if str(s).strip()]
    if not styles:
        raise ValueError("Provide at least one style_profile_id for flash beats")
    step = max(2, int(beat_frames))
    bk = max(0, min(int(bookend_frames), max(0, (n_tot - step) // 2)))

    beats: List[Dict[str, Any]] = []
    if bk > 0 and base_style_id:
        beats.append(
            {
                "start_frame": 0,
                "end_frame": bk,
                "style_profile_id": base_style_id,
                "reuse_base": True,
            }
        )

    cur = bk
    end_limit = n_tot - bk if (bk > 0 and base_style_id) else n_tot
    idx = 0
    while cur < end_limit:
        nxt = min(end_limit, cur + step)
        sid = styles[idx % len(styles)]
        beats.append(
            {
                "start_frame": cur,
                "end_frame": nxt,
                "style_profile_id": sid,
                "reuse_base": bool(base_style_id and sid == base_style_id),
            }
        )
        cur = nxt
        idx += 1

    if bk > 0 and base_style_id and end_limit < n_tot:
        beats.append(
            {
                "start_frame": end_limit,
                "end_frame": n_tot,
                "style_profile_id": base_style_id,
                "reuse_base": True,
            }
        )
    return beats


def read_video_frames(
    mp4_path: Path,
    *,
    target_size: Optional[Tuple[int, int]] = None,
    in_frame: int = 0,
    out_frame: Optional[int] = None,
) -> List[np.ndarray]:
    """Decode BGR frames `[in_frame .. out_frame)` from a video file, resizing cleanly if requested."""
    if not mp4_path.is_file():
        raise FileNotFoundError(f"Video file not found: {mp4_path}")
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {mp4_path}")
    frames: List[np.ndarray] = []
    start = max(0, int(in_frame))
    end = int(out_frame) if (out_frame is not None and int(out_frame) > start) else None
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx >= start:
                if end is not None and idx >= end:
                    break
                if target_size is not None:
                    tw, th = int(target_size[0]), int(target_size[1])
                    if frame.shape[1] != tw or frame.shape[0] != th:
                        frame = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
                frames.append(frame)
            idx += 1
    finally:
        cap.release()
    return frames


def slice_source_segment(
    src_mp4: Path,
    dst_mp4: Path,
    *,
    start_frame: int,
    end_frame: int,
    width: int,
    height: int,
    fps: float,
) -> Tuple[Path, int]:
    """Extract exact `[start_frame .. end_frame)` frames from `src_mp4` to a clean H.264 MP4."""
    frames = read_video_frames(
        src_mp4,
        target_size=(int(width), int(height)),
        in_frame=int(start_frame),
        out_frame=int(end_frame),
    )
    if not frames:
        raise RuntimeError(f"No frames decoded in [{start_frame}, {end_frame}) from {src_mp4}")
    expected = max(1, int(end_frame) - int(start_frame))
    while len(frames) < expected:
        frames.append(frames[-1].copy())
    frames = frames[:expected]
    write_bgr_frames_to_mp4(frames, dst_mp4, fps=fps)
    return dst_mp4, len(frames)


def _apply_flash_pop(frame: np.ndarray, intensity: float = 0.42, shift_px: int = 6) -> np.ndarray:
    """Apply a crisp 1-2 frame EEAAO energy flash + subtle horizontal RGB chromatic aberration punch."""
    out = frame.astype(np.float32)
    h, w = out.shape[:2]
    shift = max(1, min(int(shift_px), w // 24))
    # Subtle R/B horizontal split for kinetic multiverse cut energy
    b_chan = np.roll(out[:, :, 0], -shift, axis=1)
    r_chan = np.roll(out[:, :, 2], shift, axis=1)
    out[:, :, 0] = out[:, :, 0] * 0.5 + b_chan * 0.5
    out[:, :, 2] = out[:, :, 2] * 0.5 + r_chan * 0.5
    # Bright highlight lift
    out = out * (1.0 - intensity) + 255.0 * intensity
    return np.clip(out, 0, 255).astype(np.uint8)


def _ripple_wipe_blend(
    prev_frame: np.ndarray,
    next_frame: np.ndarray,
    progress: float,
) -> np.ndarray:
    """Blend `prev_frame` -> `next_frame` via a crisp sinusoidal ripple wave sweeping top-to-bottom."""
    h, w = next_frame.shape[:2]
    p = max(0.0, min(1.0, float(progress)))
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    wave = 0.035 * np.sin(xs * (4.0 * math.pi) + p * 2.5 * math.pi)
    front = p * 1.14 - 0.07 + wave
    # Crisp 0.06 normalized feather band across wave front
    mask = np.clip((front - ys) / 0.06 + 0.5, 0.0, 1.0)
    mask3 = mask[:, :, None]
    blended = prev_frame.astype(np.float32) * (1.0 - mask3) + next_frame.astype(np.float32) * mask3
    # Subtle luminous energy shimmer along the active wave front
    band = np.exp(-((ys - front) / 0.022) ** 2) * (1.0 - abs(2.0 * p - 1.0))
    shimmer = band[:, :, None] * 65.0
    return np.clip(blended + shimmer, 0, 255).astype(np.uint8)


def compose_beat_rgb_frames(
    beats: Sequence[Dict[str, Any]],
    beat_frames_by_idx: Dict[int, List[np.ndarray]],
    total_frames: int,
    width: int,
    height: int,
    *,
    base_frames: Optional[List[np.ndarray]] = None,
    transition: str = "hard_cut",
    transition_frames: int = 4,
) -> Tuple[List[np.ndarray], List[int]]:
    """
    Assemble all beat frame lists into a single `total_frames`-long BGR frame list and
    apply the chosen transition (`hard_cut`, `flash_pop`, or `ripple_wipe`) at beat boundaries.
    Returns `(composed_frames, boundary_frame_indices)`.
    """
    n_tot = max(1, int(total_frames))
    tw, th = int(width), int(height)
    trans = transition if transition in VALID_TRANSITIONS else "hard_cut"
    t_len = max(1, min(12, int(transition_frames)))

    def _fit(fr: np.ndarray) -> np.ndarray:
        if fr.shape[1] != tw or fr.shape[0] != th:
            return cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA)
        return fr.copy()

    # Initialize canvas with base_frames (if available) or neutral black
    out: List[np.ndarray] = []
    for i in range(n_tot):
        if base_frames and i < len(base_frames):
            out.append(_fit(base_frames[i]))
        elif base_frames:
            out.append(_fit(base_frames[-1]))
        else:
            out.append(np.zeros((th, tw, 3), dtype=np.uint8))

    # Track per-beat raw overlay frames for ripple blending across boundaries
    prev_beat_last_style: Optional[str] = None
    boundaries: List[int] = []
    beat_owner: List[int] = [-1] * n_tot

    for b_idx, beat in enumerate(beats):
        sf = max(0, min(n_tot, int(beat["start_frame"])))
        ef = max(sf, min(n_tot, int(beat["end_frame"])))
        b_style = str(beat.get("style_profile_id") or "")
        if b_idx > 0 and b_style != prev_beat_last_style:
            boundaries.append(sf)
        prev_beat_last_style = b_style

        src_list = beat_frames_by_idx.get(b_idx)
        if not src_list and beat.get("reuse_base") and base_frames:
            src_list = [base_frames[min(f, len(base_frames) - 1)] for f in range(sf, ef)]
        if not src_list:
            continue

        # Capture pre-overwrite frames for ripple transition at beat entry
        pre_slice = [out[f].copy() for f in range(sf, ef)]
        for offset, f_idx in enumerate(range(sf, ef)):
            fr = src_list[min(offset, len(src_list) - 1)]
            out[f_idx] = _fit(fr)
            beat_owner[f_idx] = b_idx

        # Apply transition at beat boundary when changing from a previous style
        if sf in boundaries:
            if trans == "flash_pop":
                out[sf] = _apply_flash_pop(out[sf], intensity=0.45, shift_px=7)
                if sf + 1 < ef:
                    out[sf + 1] = _apply_flash_pop(out[sf + 1], intensity=0.20, shift_px=3)
            elif trans == "ripple_wipe":
                span = min(t_len, ef - sf)
                for k in range(span):
                    prog = (k + 1) / float(span + 1)
                    prev_ref = pre_slice[k] if k < len(pre_slice) else out[max(0, sf - 1)]
                    # Use previous beat's last frame if pre_slice was empty/black
                    if base_frames is None and sf > 0:
                        prev_ref = out[sf - 1]
                    out[sf + k] = _ripple_wipe_blend(prev_ref, out[sf + k], prog)

    return out, boundaries


def build_refined_alpha_sequence(
    matte_frames: Sequence[np.ndarray],
    *,
    total_frames: int,
    target_size: Tuple[int, int],
    feather_px: int = 3,
    dilate_px: int = 1,
    active_frame_flags: Optional[Sequence[bool]] = None,
    transition: str = "hard_cut",
    transition_frames: int = 4,
    beat_entry_frames: Optional[Sequence[int]] = None,
) -> List[np.ndarray]:
    """
    Convert SAM3 grayscale matte frames into refined uint8 `[0..255]` alpha planes with
    morphological dilation/erosion, feathering, inactive-beat zeroing, and optional
    object-scoped ripple-wipe entry transitions.
    """
    n_tot = max(1, int(total_frames))
    tw, th = int(target_size[0]), int(target_size[1])
    trans = transition if transition in VALID_TRANSITIONS else "hard_cut"
    t_len = max(1, min(16, int(transition_frames)))
    entries = sorted(set(int(e) for e in (beat_entry_frames or [])))

    # Map every frame `t` to its ripple progress if inside `[entry .. entry + t_len)`
    ripple_prog_by_frame: Dict[int, float] = {}
    if trans == "ripple_wipe":
        for entry in entries:
            for k in range(t_len):
                tf = entry + k
                if 0 <= tf < n_tot:
                    ripple_prog_by_frame[tf] = (k + 1) / float(t_len + 1)

    dil = int(dilate_px)
    fth = max(0, min(20, int(feather_px)))
    k_morph = None
    if dil != 0:
        ks = abs(dil) * 2 + 1
        k_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))

    alphas: List[np.ndarray] = []
    for t in range(n_tot):
        if active_frame_flags is not None and t < len(active_frame_flags) and not active_frame_flags[t]:
            alphas.append(np.zeros((th, tw), dtype=np.uint8))
            continue

        if matte_frames:
            raw = matte_frames[min(t, len(matte_frames) - 1)]
        else:
            alphas.append(np.full((th, tw), 255, dtype=np.uint8))
            continue

        if raw.ndim == 3:
            gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        else:
            gray = raw.copy()
        if gray.shape[1] != tw or gray.shape[0] != th:
            gray = cv2.resize(gray, (tw, th), interpolation=cv2.INTER_LINEAR)

        if k_morph is not None:
            if dil > 0:
                gray = cv2.dilate(gray, k_morph, iterations=1)
            else:
                gray = cv2.erode(gray, k_morph, iterations=1)

        if fth > 0:
            bk = fth * 2 + 1
            gray = cv2.GaussianBlur(gray, (bk, bk), 0)

        if t in ripple_prog_by_frame:
            p = ripple_prog_by_frame[t]
            ys_nz = np.where(gray > 24)[0]
            if ys_nz.size > 0:
                y0, y1 = int(ys_nz.min()), int(ys_nz.max())
            else:
                y0, y1 = 0, th - 1
            span_y = max(1, y1 - y0)
            ys = np.arange(th, dtype=np.float32)[:, None]
            xs = np.linspace(0.0, 1.0, tw, dtype=np.float32)[None, :]
            wave_px = span_y * 0.06 * np.sin(xs * (4.0 * math.pi) + p * 2.5 * math.pi)
            front_y = y0 + p * span_y + wave_px
            band_px = max(4.0, span_y * 0.08)
            curtain = np.clip((front_y - ys) / band_px + 0.5, 0.0, 1.0)
            gray = np.clip(gray.astype(np.float32) * curtain, 0, 255).astype(np.uint8)

        alphas.append(gray)
    return alphas


def write_bgr_frames_to_mp4(
    bgr_frames: Sequence[np.ndarray],
    dst_mp4: Path,
    *,
    fps: float = 16.0,
    audio_source: Optional[Path] = None,
) -> Path:
    """Encode BGR uint8 frames to H.264 MP4 (`yuv420p`), optionally remuxing audio from `audio_source`."""
    if not bgr_frames:
        raise ValueError("Cannot write empty frame sequence to MP4")
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_mp4.with_suffix(".shift.tmp.mp4")
    h, w = bgr_frames[0].shape[:2]
    ffmpeg = media.find_ffmpeg()

    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}",
        "-r", f"{float(fps):.4f}",
        "-i", "pipe:0",
    ]
    has_audio_fn = getattr(media, "has_audio_stream", getattr(media, "video_has_audio", lambda _p: False))
    has_audio = bool(audio_source and audio_source.is_file() and has_audio_fn(audio_source))
    if has_audio:
        cmd.extend(["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"])
    else:
        cmd.extend(["-an"])
    cmd.extend([
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "fast",
        "-movflags", "+faststart",
        str(tmp),
    ])

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in bgr_frames:
            if fr.shape[1] != w or fr.shape[0] != h:
                fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0 or not tmp.is_file():
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg style-shift MP4 encode failed: {stderr[:260]}")
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dst_mp4)
    return dst_mp4


def encode_rgba_frames_to_webm_alpha(
    bgr_frames: Sequence[np.ndarray],
    alpha_frames: Sequence[np.ndarray],
    dst_webm: Path,
    *,
    fps: float = 16.0,
) -> Tuple[Path, int]:
    """Encode aligned BGR + grayscale alpha sequences into transparent WebM VP9 Alpha (`yuva420p`)."""
    if not bgr_frames:
        raise ValueError("Cannot encode empty RGBA frame sequence")
    dst_webm.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_webm.with_suffix(".shift.tmp.webm")
    h, w = bgr_frames[0].shape[:2]
    ffmpeg = media.find_ffmpeg()

    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgba",
        "-s", f"{w}x{h}",
        "-r", f"{float(fps):.4f}",
        "-i", "pipe:0",
        "-an",
        "-c:v", "libvpx-vp9",
        "-pix_fmt", "yuva420p",
        "-auto-alt-ref", "0",
        "-b:v", "0", "-crf", "26",
        "-deadline", "realtime", "-cpu-used", "6",
        str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    written = 0
    try:
        for i, bgr in enumerate(bgr_frames):
            if bgr.shape[1] != w or bgr.shape[0] != h:
                bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if alpha_frames:
                al = alpha_frames[min(i, len(alpha_frames) - 1)]
                if al.ndim == 3:
                    al = cv2.cvtColor(al, cv2.COLOR_BGR2GRAY)
                if al.shape[1] != w or al.shape[0] != h:
                    al = cv2.resize(al, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                al = np.full((h, w), 255, dtype=np.uint8)
            rgba = np.dstack([rgb, al])
            proc.stdin.write(rgba.tobytes())
            written += 1
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0 or not tmp.is_file():
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg WebM Alpha encode failed: {stderr[:260]}")
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dst_webm)
    return dst_webm, written


def build_mask_preview_strip(
    src_frames: Sequence[np.ndarray],
    matte_frames: Sequence[np.ndarray],
    dst_png: Path,
    *,
    num_tiles: int = 6,
) -> Path:
    """
    Create a compact horizontal contact strip showing SAM3 mask lock (magenta tint + bright
    contour outline) sampled evenly across the clip so operators can verify object lock.
    """
    if not src_frames:
        raise ValueError("Cannot build mask preview strip from empty frames")
    dst_png.parent.mkdir(parents=True, exist_ok=True)
    n = len(src_frames)
    k = max(1, min(int(num_tiles), n))
    sample_indices = [int(round(i * (n - 1) / max(1, k - 1))) for i in range(k)] if k > 1 else [0]

    tile_w = 240
    h0, w0 = src_frames[0].shape[:2]
    tile_h = max(80, int(round(tile_w * h0 / max(1, w0))))
    tiles: List[np.ndarray] = []

    for f_idx in sample_indices:
        fr = cv2.resize(src_frames[f_idx], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        if matte_frames:
            m_raw = matte_frames[min(f_idx, len(matte_frames) - 1)]
            if m_raw.ndim == 3:
                m_raw = cv2.cvtColor(m_raw, cv2.COLOR_BGR2GRAY)
            m = cv2.resize(m_raw, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)
            mask_f = (m.astype(np.float32) / 255.0)[:, :, None]
            # Dim non-masked background slightly & tint masked region vivid magenta
            bg = fr.astype(np.float32) * 0.45
            tint = np.zeros_like(fr, dtype=np.float32)
            tint[:, :, 0] = 230.0  # B
            tint[:, :, 1] = 70.0   # G
            tint[:, :, 2] = 245.0  # R
            fg = fr.astype(np.float32) * 0.62 + tint * 0.38
            vis = np.clip(bg * (1.0 - mask_f) + fg * mask_f, 0, 255).astype(np.uint8)
            _, bin_m = cv2.threshold(m, 90, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(bin_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, (255, 230, 80), 2)
        else:
            vis = fr
        cv2.rectangle(vis, (0, 0), (54, 18), (15, 18, 30), -1)
        cv2.putText(vis, f"f{f_idx}", (5, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 244, 255), 1, cv2.LINE_AA)
        tiles.append(vis)

    strip = np.hstack(tiles)
    tmp = dst_png.with_suffix(".tmp.png")
    cv2.imwrite(str(tmp), strip)
    tmp.replace(dst_png)
    return dst_png


# ---------------------------------------------------------------------------
# Phase 4: True Object & Character Replacement (`sam3_replace`) Helpers
# ---------------------------------------------------------------------------

def resolve_default_target_mask_prompt(
    target_mask_prompt: Optional[str],
    replacement_prompt: Optional[str],
    replacement_character_name: Optional[str] = None,
) -> str:
    """
    Choose the concrete SAM 3.1 prompt used to extract the NEW replacement subject/object
    from the rendered replacement beat clip.
    """
    explicit = str(target_mask_prompt or "").strip()
    if explicit:
        return explicit
    cname = str(replacement_character_name or "").strip()
    rprompt = str(replacement_prompt or "").strip()
    if cname and not rprompt:
        return cname
    if rprompt:
        # Keep the concise leading noun phrase (first clause, max 120 chars) for SAM 3.1 open-vocab focus
        first_clause = rprompt.split(".")[0].split(",")[0].strip()
        return (first_clause or rprompt)[:120]
    return "foreground replacement subject"


def dilate_matte_frames(
    matte_frames: Sequence[np.ndarray],
    *,
    dilate_px: int = 16,
    target_size: Optional[Tuple[int, int]] = None,
    threshold: int = 64,
) -> List[np.ndarray]:
    """
    Convert SAM3 grayscale matte frames into generously dilated binary uint8 (`0` or `255`) masks
    for clean-plate subject removal so protruding ears, tails, spokes, and cast edges are fully covered.
    """
    d_px = max(0, min(64, int(dilate_px)))
    kernel = (
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_px * 2 + 1, d_px * 2 + 1))
        if d_px > 0
        else None
    )
    out: List[np.ndarray] = []
    for raw in matte_frames:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw.copy()
        if target_size is not None:
            tw, th = int(target_size[0]), int(target_size[1])
            if gray.shape[1] != tw or gray.shape[0] != th:
                gray = cv2.resize(gray, (tw, th), interpolation=cv2.INTER_LINEAR)
        _, binary = cv2.threshold(gray, int(threshold), 255, cv2.THRESH_BINARY)
        if kernel is not None:
            binary = cv2.dilate(binary, kernel, iterations=1)
        out.append(binary)
    return out


def inpaint_video_frames_telea(
    bgr_frames: Sequence[np.ndarray],
    dilated_mattes: Sequence[np.ndarray],
    *,
    inpaint_radius: int = 7,
) -> List[np.ndarray]:
    """
    Erase the source subject from every frame using OpenCV Telea inpainting inside the dilated
    mask so neither the clean-plate anchor keyframe nor the H3 clean-plate motion guide retains
    any trace of the old subject's silhouette, ears, or spokes.
    """
    if not bgr_frames:
        return []
    rad = max(3, min(21, int(inpaint_radius)))
    out: List[np.ndarray] = []
    for i, fr in enumerate(bgr_frames):
        h, w = fr.shape[:2]
        if dilated_mattes:
            m = dilated_mattes[min(i, len(dilated_mattes) - 1)]
            if m.ndim == 3:
                m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
            if m.shape[1] != w or m.shape[0] != h:
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            _, m_bin = cv2.threshold(m, 64, 255, cv2.THRESH_BINARY)
            if int(m_bin.max()) > 0:
                out.append(cv2.inpaint(fr, m_bin, rad, cv2.INPAINT_TELEA))
            else:
                out.append(fr.copy())
        else:
            out.append(fr.copy())
    return out


def _match_lab_to_unmasked_ring(
    base_bgr: np.ndarray,
    clean_bgr: np.ndarray,
    dilated_mask: np.ndarray,
) -> np.ndarray:
    """
    Match `clean_bgr`'s CIELAB luminance & chroma statistics inside `dilated_mask` to the
    surrounding unmasked border ring of `base_bgr` so monochrome, sepia, or stylized plates
    never exhibit color/saturation patches inside the inpainted region.
    """
    _, m_in = cv2.threshold(dilated_mask, 64, 255, cv2.THRESH_BINARY)
    if int(m_in.max()) == 0:
        return clean_bgr
    ring_outer = cv2.dilate(m_in, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)), iterations=1)
    ring_mask = (ring_outer > 0) & (m_in == 0)
    in_mask = m_in > 0
    if int(ring_mask.sum()) < 64 or int(in_mask.sum()) < 16:
        return clean_bgr

    base_lab = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    clean_lab = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    out_lab = clean_lab.copy()
    for ch in range(3):
        ref_vals = base_lab[:, :, ch][ring_mask]
        src_vals = clean_lab[:, :, ch][in_mask]
        ref_mean, ref_std = float(ref_vals.mean()), float(ref_vals.std())
        src_mean, src_std = float(src_vals.mean()), max(1e-3, float(src_vals.std()))
        # Clamp L contrast scaling gently; match a/b chroma tightly so monochrome plates stay monochrome
        scale = (
            max(0.65, min(1.35, ref_std / src_std))
            if ch == 0
            else max(0.0, min(1.25, ref_std / src_std))
        )
        out_lab[:, :, ch] = (clean_lab[:, :, ch] - src_mean) * scale + ref_mean
    out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)


def composite_clean_plate_over_base(
    base_frames: Sequence[np.ndarray],
    clean_frames: Sequence[np.ndarray],
    dilated_mattes: Sequence[np.ndarray],
    *,
    feather_px: int = 6,
) -> List[np.ndarray]:
    """
    Blend the rendered clean-plate frames strictly inside the dilated+feathered removal mask
    (matching CIELAB luminance/chroma to the surrounding unmasked ring) while keeping 100%
    of unmasked background pixels razor-sharp identical to `base_frames`.
    """
    if not base_frames:
        return [f.copy() for f in clean_frames]
    fth = max(0, min(24, int(feather_px)))
    out: List[np.ndarray] = []
    for i, base in enumerate(base_frames):
        h, w = base.shape[:2]
        clean = clean_frames[min(i, len(clean_frames) - 1)] if clean_frames else base
        if clean.shape[1] != w or clean.shape[0] != h:
            clean = cv2.resize(clean, (w, h), interpolation=cv2.INTER_AREA)
        if dilated_mattes:
            m = dilated_mattes[min(i, len(dilated_mattes) - 1)]
            if m.ndim == 3:
                m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
            if m.shape[1] != w or m.shape[0] != h:
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            clean_matched = _match_lab_to_unmasked_ring(base, clean, m)
            if fth > 0:
                bk = fth * 2 + 1
                m_f = cv2.GaussianBlur(m, (bk, bk), 0)
            else:
                m_f = m
            alpha = (m_f.astype(np.float32) / 255.0)[:, :, None]
            blended = base.astype(np.float32) * (1.0 - alpha) + clean_matched.astype(np.float32) * alpha
            out.append(np.clip(blended, 0, 255).astype(np.uint8))
        else:
            out.append(clean.copy())
    return out


def describe_mask_placement(matte_frame: Optional[np.ndarray]) -> str:
    """
    Summarize a binary/grayscale mask's screen placement as clear natural-language spatial
    coordinates so the replacement keyframe model inserts the new object/character cleanly
    into the empty clean-plate region without needing any old-subject pixels.
    """
    if matte_frame is None:
        return "the center of the frame"
    gray = cv2.cvtColor(matte_frame, cv2.COLOR_BGR2GRAY) if matte_frame.ndim == 3 else matte_frame
    h, w = gray.shape[:2]
    ys, xs = np.where(gray > 64)
    if xs.size == 0 or ys.size == 0:
        return "the center of the frame"
    x0_pct = int(round(100.0 * float(xs.min()) / max(1, w)))
    x1_pct = int(round(100.0 * float(xs.max()) / max(1, w)))
    y0_pct = int(round(100.0 * float(ys.min()) / max(1, h)))
    y1_pct = int(round(100.0 * float(ys.max()) / max(1, h)))
    cx = 0.5 * (x0_pct + x1_pct)
    cy = 0.5 * (y0_pct + y1_pct)
    horiz = "left" if cx < 38 else ("right" if cx > 62 else "center")
    vert = "upper" if cy < 38 else ("lower" if cy > 62 else "middle")
    pos_label = "center" if (horiz == "center" and vert == "middle") else f"{vert}-{horiz}"
    return (
        f"the {pos_label} region of the frame "
        f"(horizontal {x0_pct}%–{x1_pct}%, vertical {y0_pct}%–{y1_pct}%)"
    )


def _mask_centroid_and_size(matte: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
    gray = cv2.cvtColor(matte, cv2.COLOR_BGR2GRAY) if matte.ndim == 3 else matte
    ys, xs = np.where(gray > 64)
    if xs.size < 4:
        return None
    cx = float(xs.mean())
    cy = float(ys.mean())
    bw = max(8.0, float(xs.max() - xs.min() + 1))
    bh = max(8.0, float(ys.max() - ys.min() + 1))
    return cx, cy, bw, bh


def build_silhouette_free_motion_guide(
    clean_plate_frames: Sequence[np.ndarray],
    anchor_replacement_frame: np.ndarray,
    source_mattes: Sequence[np.ndarray],
    *,
    anchor_index: int = 0,
) -> List[np.ndarray]:
    """
    Build a silhouette-free motion guide video for `sam3_replace` so MiniMax H3 `motion_transfer`
    follows the coarse trajectory (2D pan, bounce, scale) of the removed subject while seeing
    ZERO pixels or edges of the old subject's silhouette (e.g., no round mouse ears or wooden spokes).

    Works by computing the pixel delta between `anchor_replacement_frame` and `clean_plate_frames[anchor_index]`
    (isolating ONLY the newly inserted replacement object/character), then smoothly translating/scaling
    that replacement patch along the source mask's coarse centroid/size trajectory onto each clean-plate frame.
    """
    if not clean_plate_frames:
        return []
    h, w = clean_plate_frames[0].shape[:2]
    anc_idx = max(0, min(len(clean_plate_frames) - 1, int(anchor_index)))

    anc_rep = anchor_replacement_frame
    if anc_rep.shape[1] != w or anc_rep.shape[0] != h:
        anc_rep = cv2.resize(anc_rep, (w, h), interpolation=cv2.INTER_AREA)
    anc_clean = clean_plate_frames[anc_idx]
    if anc_clean.shape[1] != w or anc_clean.shape[0] != h:
        anc_clean = cv2.resize(anc_clean, (w, h), interpolation=cv2.INTER_AREA)

    # Extract soft foreground matte of the NEW replacement object by diffing against the clean plate
    diff = np.max(np.abs(anc_rep.astype(np.int16) - anc_clean.astype(np.int16)), axis=2).astype(np.uint8)
    _, fg_bin = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    fg_mask = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, k_close)
    fg_mask = cv2.dilate(fg_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
    fg_soft = cv2.GaussianBlur(fg_mask, (9, 9), 0).astype(np.float32) / 255.0

    # Measure coarse centroid/scale trajectory from source_mattes (ignoring fine contour details)
    n_tot = len(clean_plate_frames)
    traj: List[Optional[Tuple[float, float, float, float]]] = []
    for t in range(n_tot):
        if source_mattes:
            m = source_mattes[min(t, len(source_mattes) - 1)]
            if m.shape[1] != w or m.shape[0] != h:
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            traj.append(_mask_centroid_and_size(m))
        else:
            traj.append(None)

    ref_geom = traj[anc_idx] or next((g for g in traj if g is not None), None)
    if ref_geom is None or float(fg_soft.max()) < 0.05:
        # Static fallback: clean plate on frame 0+ with anchor replacement at frame 0
        return [anc_rep.copy() if t == anc_idx else clean_plate_frames[t].copy() for t in range(n_tot)]

    ref_cx, ref_cy, ref_bw, ref_bh = ref_geom
    last_valid = ref_geom
    out: List[np.ndarray] = []
    for t in range(n_tot):
        cp = clean_plate_frames[t]
        if cp.shape[1] != w or cp.shape[0] != h:
            cp = cv2.resize(cp, (w, h), interpolation=cv2.INTER_AREA)
        g = traj[t] or last_valid
        last_valid = g
        cx, cy, bw, bh = g

        # Clamp scale change gently to avoid extreme distortion from partial occlusion
        sx = max(0.75, min(1.35, bw / max(8.0, ref_bw)))
        sy = max(0.75, min(1.35, bh / max(8.0, ref_bh)))
        s_uni = 0.5 * (sx + sy)
        tx = cx - s_uni * ref_cx
        ty = cy - s_uni * ref_cy
        M = np.array([[s_uni, 0.0, tx], [0.0, s_uni, ty]], dtype=np.float32)

        warped_rgb = cv2.warpAffine(anc_rep, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        warped_alpha = cv2.warpAffine(fg_soft, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        a3 = warped_alpha[:, :, None]
        comp = cp.astype(np.float32) * (1.0 - a3) + warped_rgb.astype(np.float32) * a3
        out.append(np.clip(comp, 0, 255).astype(np.uint8))

    return out


def sam3_visual_noun_for_cast(entity_category: Optional[str] = None) -> str:
    """Return an open-vocabulary visual noun for SAM 3.1 when a Cast Member form is selected without an explicit visual prompt."""
    cat = str(entity_category or "character").strip().lower()
    if cat == "ship":
        return "vehicle, ship"
    if cat == "prop":
        return "object, prop"
    if cat == "base":
        return "structure, building"
    return "person, character"


def read_webm_rgba_frames(
    webm_path: Path,
    *,
    target_size: Tuple[int, int],
) -> List[np.ndarray]:
    """Decode a VP9 WebM Alpha (`yuva420p`) clip via libvpx-vp9 into `(H, W, 4)` RGBA uint8 frames."""
    if not webm_path.is_file():
        return []
    tw, th = int(target_size[0]), int(target_size[1])
    ffmpeg = media.find_ffmpeg()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-c:v",
        "libvpx-vp9",
        "-i",
        str(webm_path),
        "-vf",
        f"scale={tw}:{th}:flags=bicubic,format=rgba",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return []
    frame_bytes = tw * th * 4
    n_frames = len(proc.stdout) // frame_bytes
    if n_frames <= 0:
        return []
    arr = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape((n_frames, th, tw, 4))
    return [arr[i].copy() for i in range(n_frames)]


def _track_rank(track_name: str) -> int:
    t = str(track_name or "G2").strip().upper()
    if t.startswith("G") and t[1:].isdigit():
        return int(t[1:])
    return 2


def composite_nle_layers_over_base(
    base_frames: Sequence[np.ndarray],
    layers: Sequence[Dict[str, Any]],
    *,
    layers_dir: Path,
    chunk_tl_start: int = 0,
    target_track: Optional[str] = None,
) -> List[np.ndarray]:
    """
    Alpha-composite all visible NLE overlay layers below `target_track` (e.g. `G2` when rendering
    `G3` or `G4`) onto `base_frames` so stacked object/clothing/hat operations see prior `G2+` swaps.
    """
    if not base_frames:
        return []
    out = [f.copy() for f in base_frames]
    h, w = out[0].shape[:2]
    n_tot = len(out)
    max_rank = _track_rank(target_track) if target_track else 999

    eligible = sorted(
        [
            ly
            for ly in (layers or [])
            if ly.get("visible", True)
            and ly.get("file_name")
            and _track_rank(str(ly.get("track") or "G2")) < max_rank
            and (layers_dir / str(ly["file_name"])).is_file()
        ],
        key=lambda x: _track_rank(str(x.get("track") or "G2")),
    )
    for ly in eligible:
        l_start = int(ly.get("start_frame") or 0)
        l_dur = max(1, int(ly.get("dur_frames") or 1))
        # Overlap with [chunk_tl_start, chunk_tl_start + n_tot)
        ov_s = max(chunk_tl_start, l_start)
        ov_e = min(chunk_tl_start + n_tot, l_start + l_dur)
        if ov_e <= ov_s:
            continue
        rgba_list = read_webm_rgba_frames(layers_dir / str(ly["file_name"]), target_size=(w, h))
        if not rgba_list:
            continue
        op = max(0.0, min(1.0, float(ly.get("opacity", 1.0))))
        for tl_f in range(ov_s, ov_e):
            b_idx = tl_f - chunk_tl_start
            l_idx = min(len(rgba_list) - 1, tl_f - l_start)
            rgba = rgba_list[l_idx]
            bgr_ov = rgba[:, :, [2, 1, 0]].astype(np.float32)
            alpha = (rgba[:, :, 3].astype(np.float32) / 255.0)[:, :, None] * op
            out[b_idx] = np.clip(out[b_idx].astype(np.float32) * (1.0 - alpha) + bgr_ov * alpha, 0, 255).astype(
                np.uint8
            )
    return out
