from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps, PngImagePlugin
from scenedetect import AdaptiveDetector, ContentDetector, SceneManager, open_video

from . import shot_detector, vfx_tools


def find_ffmpeg() -> str:
    return vfx_tools.resolve_binary("ffmpeg")


def find_ffprobe() -> str:
    return vfx_tools.resolve_binary("ffprobe")


def snap16(v: int) -> int:
    return max(16, int(round(v / 16.0)) * 16)


def compute_720p_proxy_dims(src_w: int, src_h: int) -> Tuple[int, int]:
    """Compute a 16-aligned ~720p working proxy resolution matching the source aspect ratio.

    - 1920x1080 / 3840x2160 (16:9) -> 1280x720
    - 1440x1080 (4:3) -> 960x720
    - 1080x1920 (9:16) -> 720x1280
    - Sources already <= 720p on the short side are preserved (snapped to 16).
    """
    w = max(16, int(src_w or 960))
    h = max(16, int(src_h or 720))
    short_side = min(w, h)
    if short_side <= 720:
        return snap16(w), snap16(h)
    scale = 720.0 / float(short_side)
    return snap16(int(round(w * scale))), snap16(int(round(h * scale)))


def snap32(v: int) -> int:
    return max(32, int(round(v / 32.0)) * 32)


def snap64(v: int) -> int:
    return max(64, int(round(v / 64.0)) * 64)


def compute_h3_dims(target_w: int, target_h: int, megapixels: float = 0.65) -> Tuple[int, int]:
    """Compute MiniMax H3 dimensions divisible by 32 minimizing aspect-ratio distortion near target megapixels."""
    tw = max(32, int(target_w))
    th = max(32, int(target_h))
    mp = max(0.25, min(2.25, float(megapixels)))
    target_area = mp * 1_000_000.0
    target_ar = float(tw) / float(th)
    scale = (target_area / float(tw * th)) ** 0.5
    base_w = snap32(max(256, min(2048, int(round(tw * scale)))))
    base_h = snap32(max(256, min(2048, int(round(th * scale)))))

    best_w, best_h = base_w, base_h
    best_score = float("inf")
    for dw in range(-4, 5):
        cw = base_w + dw * 32
        if cw < 256 or cw > 2048:
            continue
        for dh in range(-4, 5):
            ch = base_h + dh * 32
            if ch < 256 or ch > 2048:
                continue
            area_err = abs(float(cw * ch) - target_area) / target_area
            if area_err > 0.25:
                continue
            ar_err = abs((float(cw) / float(ch)) - target_ar) / target_ar
            # Strongly prioritize exact aspect ratio (eliminates stretch/snap) while staying near target MP
            score = ar_err * 20.0 + area_err
            if score < best_score:
                best_score = score
                best_w, best_h = cw, ch
    return best_w, best_h


def next_h3_17n_plus_5(n: int) -> int:
    """Snap frame count up to MiniMax H3's required 17k + 5 frame grid (5, 22, 39, 56, 73, 90, ...)."""
    if n <= 5:
        return 5
    rem = (n - 5) % 17
    return n if rem == 0 else n + (17 - rem)


def compute_ltx_stage1_dims(target_w: int, target_h: int) -> Tuple[int, int]:
    """Compute Stage-1 dimensions divisible by 64 (approx half of target for 2x spatial upscaler)."""
    w = snap64(max(256, int(round(target_w / 2.0))))
    h = snap64(max(256, int(round(target_h / 2.0))))
    return w, h


def next_wan_4n_plus_1(n: int) -> int:
    if n <= 1:
        return 1
    rem = (n - 1) % 4
    return n if rem == 0 else n + (4 - rem)


def next_ltx_8n_plus_1(n: int) -> int:
    if n <= 9:
        return 9
    return ((n - 1 + 7) // 8) * 8 + 1


def has_audio_stream(video_path: Path) -> bool:
    if not video_path.is_file():
        return False
    ffmpeg = find_ffmpeg()
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(video_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return "Audio:" in (proc.stderr or "")


def probe_video(video_path: Path) -> Dict[str, Any]:
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 960)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    finally:
        cap.release()
    duration = total_frames / max(fps, 1e-6)
    return {
        "fps": round(fps, 4),
        "total_frames": max(total_frames, 1),
        "width": width,
        "height": height,
        "duration": round(duration, 4),
        "has_audio": has_audio_stream(video_path),
        "file_size_bytes": video_path.stat().st_size,
        "filename": video_path.name,
    }


def detect_scenes(
    video_path: Path,
    detector: str,
    threshold: float,
    min_scene_frames: int,
    duration: float,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> List[Tuple[float, float]]:
    if detector == "transnetv2":
        tn_res = shot_detector.detect_scenes_transnetv2(
            video_path,
            threshold=threshold,
            min_scene_frames=min_scene_frames,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
        if tn_res is not None:
            return tn_res[0]
        # Offline/unavailable fallback to AdaptiveDetector with sensible threshold
        threshold = 3.0 if float(threshold) <= 1.0 else float(threshold)

    video = open_video(str(video_path))
    sm = SceneManager()
    if detector == "content":
        sm.add_detector(ContentDetector(threshold=threshold, min_scene_len=min_scene_frames))
    else:
        sm.add_detector(AdaptiveDetector(adaptive_threshold=threshold, min_scene_len=min_scene_frames))
    sm.detect_scenes(video, show_progress=False)
    scenes = sm.get_scene_list(start_in_scene=True)
    if not scenes:
        return [(0.0, max(duration, 0.5))]
    out: List[Tuple[float, float]] = []
    for s_tc, e_tc in scenes:
        s_s, e_s = float(s_tc.seconds), float(e_tc.seconds)
        if e_s > s_s + 0.04:
            out.append((s_s, e_s))
    return out or [(0.0, max(duration, 0.5))]


def subsplit_scenes(
    scenes: List[Tuple[float, float]],
    target_fps: float,
    max_chunk_frames: int,
) -> List[Dict[str, Any]]:
    # Phase C: max_chunk_frames <= 0 preserves pure TransNetV2 camera shots with zero artificial sub-splitting
    pure_camera_shots = int(max_chunk_frames or 0) <= 0
    max_sec = (max_chunk_frames / max(target_fps, 1.0)) if not pure_camera_shots else 1e9
    chunks: List[Dict[str, Any]] = []
    idx = 0
    for scene_idx, (s_s, e_s) in enumerate(scenes):
        dur = e_s - s_s
        if dur <= 0.04:
            continue
        parts = 1 if pure_camera_shots else max(1, int(math.ceil(dur / max_sec)))
        part_dur = dur / parts
        for p_idx in range(parts):
            cs = s_s + p_idx * part_dur
            ce = e_s if p_idx == parts - 1 else s_s + (p_idx + 1) * part_dur
            chunks.append(
                {
                    "chunk_index": idx,
                    "scene_index": scene_idx,
                    "sub_chunk_index": p_idx,
                    "sub_chunk_count": parts,
                    "start_sec": round(cs, 4),
                    "end_sec": round(ce, 4),
                    "duration_sec": round(ce - cs, 4),
                }
            )
            idx += 1
    return chunks


def extract_frames_rgb(clip_path: Path) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open clip: {clip_path}")
    frames: List[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return frames


def _frame_laplacian_sharpness(rgb: np.ndarray) -> float:
    small = cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def pick_best_keyframe(
    frames_rgb: List[np.ndarray],
    transition_probs: Optional[List[float]] = None,
) -> Tuple[np.ndarray, int]:
    """
    Blur- & transition-aware keyframe picker that preserves Frame-0 anchoring whenever
    Frame 0 is clean:
      1) If Frame 0 has valid brightness (18..245), low transition probability (< 0.30),
         and sharpness >= 65% of the sharpest valid frame in the opening 12 frames
         (or the opening is uniformly flat), keep Frame 0 so Frame-0 V2V pinning stays active.
      2) Otherwise (fade-in from black, dissolve frame, or heavy opening motion blur),
         pick the sharpest, lowest-motion, lowest-transition valid frame in the opening
         window—or across the full clip if the entire opening is dark.
    """
    n = len(frames_rgb)
    if n == 0:
        raise ValueError("Cannot pick keyframe from empty frame list")
    if n == 1:
        return frames_rgb[0], 0

    def _score_range(end_idx: int) -> List[Dict[str, float]]:
        lim = max(1, min(n, end_idx))
        gray_small = [
            cv2.cvtColor(cv2.resize(frames_rgb[i], (160, 120), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
            for i in range(lim)
        ]
        entries: List[Dict[str, float]] = []
        for i in range(lim):
            f = frames_rgb[i]
            mean_l = float(f.mean())
            std_l = float(f.std())
            sharp = _frame_laplacian_sharpness(f)
            if i == 0:
                motion = float(np.abs(gray_small[1] - gray_small[0]).mean()) if lim > 1 else 0.0
            elif i == lim - 1:
                motion = float(np.abs(gray_small[i] - gray_small[i - 1]).mean())
            else:
                motion = 0.5 * (
                    float(np.abs(gray_small[i] - gray_small[i - 1]).mean())
                    + float(np.abs(gray_small[i + 1] - gray_small[i]).mean())
                )
            tprob = float(transition_probs[i]) if (transition_probs is not None and i < len(transition_probs)) else 0.0
            valid = (18.0 <= mean_l <= 245.0)
            # Composite clarity: rewards sharpness, penalizes mid-transition dissolves and high motion blur
            quality = (sharp + 10.0) * (1.0 - min(0.92, max(0.0, tprob))) / (1.0 + 0.04 * motion)
            entries.append(
                {
                    "idx": float(i),
                    "mean": mean_l,
                    "std": std_l,
                    "sharp": sharp,
                    "motion": motion,
                    "tprob": tprob,
                    "valid": 1.0 if valid else 0.0,
                    "quality": quality,
                }
            )
        return entries

    open_lim = min(n, 12)
    open_entries = _score_range(open_lim)
    valid_open = [e for e in open_entries if e["valid"] > 0.5]

    if valid_open:
        f0 = open_entries[0]
        max_sharp = max(e["sharp"] for e in valid_open)
        f0_is_clean = (
            f0["valid"] > 0.5
            and f0["tprob"] < 0.30
            and (max_sharp < 25.0 or f0["sharp"] >= 0.65 * max_sharp)
        )
        if f0_is_clean:
            return frames_rgb[0], 0
        best = max(valid_open, key=lambda e: e["quality"])
        bi = int(best["idx"])
        return frames_rgb[bi], bi

    # Entire opening window was dark/overexposed (fade-in): scan full clip
    all_entries = _score_range(n)
    valid_all = [e for e in all_entries if e["valid"] > 0.5]
    if valid_all:
        best = max(valid_all, key=lambda e: e["quality"])
        bi = int(best["idx"])
        return frames_rgb[bi], bi

    best_idx = max(range(n), key=lambda i: float(frames_rgb[i].mean()) + float(frames_rgb[i].std()))
    return frames_rgb[best_idx], best_idx


def extract_specific_frame(clip_path: Path, frame_offset: int, dst_png: Path) -> Tuple[int, int]:
    """Extract a specific 0-based frame from clip_path to dst_png. Returns (clamped_offset, total_frames)."""
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open clip: {clip_path}")
    try:
        # Chunk manifests and container headers can both disagree with EOF.
        # Count without retaining a frame array, then decode the requested frame.
        total = 0
        while cap.grab():
            total += 1
        if not total:
            raise RuntimeError(f"Could not decode any frames from {clip_path}")
        resolved_offset = total + frame_offset if frame_offset < 0 else frame_offset
        clamped = max(0, min(resolved_offset, total - 1))
        cap.release()
        cap = cv2.VideoCapture(str(clip_path))
        for _ in range(clamped):
            if not cap.grab():
                raise RuntimeError(f"Could not advance to frame {clamped} in {clip_path}")
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"Could not decode frame {clamped} from {clip_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        dst_png.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst_png.with_suffix(".tmp.png")
        Image.fromarray(rgb).save(tmp)
        tmp.replace(dst_png)
        return clamped, total
    finally:
        cap.release()


def chat_clip_strip(video_path: Path, work_dir: Path) -> tuple[Path, list[int]] | None:
    """Cache five evenly spaced decoded frames (or all if shorter), never trusting a header count."""
    def samples(total: int) -> list[int]:
        return sorted({round(i * (total - 1) / 4) for i in range(5)})

    try:
        stat = video_path.stat()
        key = f'v1:{video_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ino}'
        dst = work_dir / 'chat_strips' / (hashlib.sha256(key.encode()).hexdigest() + '.png')
        if dst.is_file() and not dst.is_symlink():
            try:
                with Image.open(dst) as cached:
                    count = int(cached.info.get('decoded_frames', '0'))
                    cached.load()
                    if count > 0:
                        return dst, samples(count)
            except (OSError, ValueError, Image.DecompressionBombError):
                pass  # Rebuild damaged cache entries from the take.

        cap = cv2.VideoCapture(str(video_path))
        try:
            count = 0
            while cap.grab():
                count += 1
        finally:
            cap.release()
        if not count:
            return None

        indices = samples(count)
        strip = Image.new('RGB', (256 * len(indices), 216), '#101421')
        draw = ImageDraw.Draw(strip)
        cap = cv2.VideoCapture(str(video_path))
        try:
            for i in range(count):
                if not cap.grab():
                    return None
                if i not in indices:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    return None
                rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                x = indices.index(i) * 256
                strip.paste(ImageOps.pad(rgb, (254, 192)), (x + 1, 0))
                draw.text((x + 8, 194), f'F{i}', fill='white', font_size=16)
        finally:
            cap.release()
        if video_path.stat().st_mtime_ns != stat.st_mtime_ns:
            return None
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(f'.{uuid4().hex}.png')
        info = PngImagePlugin.PngInfo()
        info.add_text('decoded_frames', str(count))
        try:
            strip.save(tmp, pnginfo=info)
            tmp.replace(dst)
        finally:
            tmp.unlink(missing_ok=True)
        return dst, indices
    except (cv2.error, OSError, ValueError):
        return None  # Optional visual evidence must not break a text review.


def extract_last_frame(video_path: Path, dst_png: Path) -> Path:
    frames = extract_frames_rgb(video_path)
    if not frames:
        raise RuntimeError(f"Video has 0 frames: {video_path}")
    dst_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_png.with_suffix(".tmp.png")
    Image.fromarray(frames[-1]).save(tmp)
    tmp.replace(dst_png)
    return dst_png


def extract_clip_reference_frame(
    clip_path: Path,
    dst_png: Path,
    frame_mode: str = "last",
    frame_offset: int = 0,
) -> Tuple[int, int]:
    """
    Extract a reference frame from a rendered (or source) clip using mode:
    'first', 'middle', 'last', or 'custom' (0-based frame_offset).
    Returns (picked_frame_index, total_frames).
    """
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open clip: {clip_path}")
    try:
        total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1), 1)
    finally:
        cap.release()

    if frame_mode == "first":
        idx = 0
    elif frame_mode == "middle":
        idx = total // 2
    elif frame_mode == "custom":
        idx = max(0, min(int(frame_offset), total - 1))
    else:
        idx = total - 1
    return extract_specific_frame(clip_path, idx, dst_png)


COLOR_MATCH_METHODS = ("mkl", "hm-mvgd-hm", "reinhard")


def _color_match_frame_lab(
    src_rgb: np.ndarray,
    ref_mean: np.ndarray,
    ref_std: np.ndarray,
    strength: float = 0.45,
) -> np.ndarray:
    """Subtle Reinhard CIELAB color-grade transfer blended by `strength`."""
    lab = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    src_mean = lab.reshape(-1, 3).mean(axis=0)
    src_std = np.maximum(lab.reshape(-1, 3).std(axis=0), 1.0)
    # Clamp scale ratio to prevent extreme contrast amplification on flat frames
    ratio = np.clip(ref_std / src_std, 0.75, 1.35)
    matched = (lab - src_mean) * ratio + ref_mean
    blended = np.clip(lab * (1.0 - strength) + matched * strength, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(blended, cv2.COLOR_LAB2RGB)


def _hist_match_rgb_float(src_f: np.ndarray, ref_u8: np.ndarray) -> np.ndarray:
    """Fast per-channel 256-bin CDF quantile matching in RGB [0, 255] float32."""
    out = np.empty_like(src_f, dtype=np.float32)
    src_u8 = np.clip(np.rint(src_f), 0, 255).astype(np.uint8)
    bins = np.arange(256, dtype=np.float32)
    for ch in range(3):
        s_hist = np.bincount(src_u8[..., ch].ravel(), minlength=256).astype(np.float64)
        r_hist = np.bincount(ref_u8[..., ch].ravel(), minlength=256).astype(np.float64)
        s_cdf = np.cumsum(s_hist)
        s_cdf /= max(s_cdf[-1], 1.0)
        r_cdf = np.cumsum(r_hist)
        r_cdf /= max(r_cdf[-1], 1.0)
        lut = np.interp(s_cdf, r_cdf, bins).astype(np.float32)
        out[..., ch] = lut[src_u8[..., ch]]
    return out


def _mkl_transfer_rgb_float(
    src_f: np.ndarray,
    ref_mean_rgb: np.ndarray,
    ref_cov_rgb: np.ndarray,
) -> np.ndarray:
    """
    Pure-NumPy Monge-Kantorovich Linear (MKL) 3x3 covariance color transfer
    (Pitie & Kokaram, 2007) with PSD eigenvalue floor for numerical stability.
    """
    flat = src_f.reshape(-1, 3)
    src_mean = flat.mean(axis=0)
    centered = flat - src_mean
    denom = max(float(flat.shape[0] - 1), 1.0)
    cov_src = (centered.T @ centered) / denom + 1e-4 * np.eye(3, dtype=np.float32)

    eig_s, vec_s = np.linalg.eigh(cov_src.astype(np.float64))
    eig_s = np.maximum(eig_s, 1e-6)
    sqrt_s = (vec_s * np.sqrt(eig_s)) @ vec_s.T
    inv_sqrt_s = (vec_s * (1.0 / np.sqrt(eig_s))) @ vec_s.T

    mid = sqrt_s @ ref_cov_rgb.astype(np.float64) @ sqrt_s
    mid = 0.5 * (mid + mid.T)
    eig_m, vec_m = np.linalg.eigh(mid)
    eig_m = np.maximum(eig_m, 1e-6)
    sqrt_mid = (vec_m * np.sqrt(eig_m)) @ vec_m.T

    transport = (inv_sqrt_s @ sqrt_mid @ inv_sqrt_s).astype(np.float32)
    mapped = centered @ transport + ref_mean_rgb
    return mapped.reshape(src_f.shape)


def color_match_frames(
    frames: List[np.ndarray],
    ref_rgb: np.ndarray,
    method: str = "mkl",
    strength: float = 0.45,
) -> List[np.ndarray]:
    """
    Apply statistical color-grade matching against `ref_rgb` to an in-memory frame list.
    Supports pure-NumPy `mkl` (Monge-Kantorovich Linearization), `hm-mvgd-hm` (Histogram + MKL),
    and `reinhard` (fast CIELAB mean/std). Automatically guards near-black/flat fade
    frames (std < 2.0) and falls back cleanly to Reinhard CIELAB on degenerate matrices.
    """
    if not frames:
        return []
    str_clamped = max(0.0, min(1.0, float(strength)))
    if str_clamped <= 0.0:
        return list(frames)

    clean_method = str(method or "mkl").strip().lower()
    if clean_method not in COLOR_MATCH_METHODS:
        clean_method = "mkl"

    ref_u8 = np.asarray(ref_rgb, dtype=np.uint8)
    ref_lab = cv2.cvtColor(ref_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_mean = ref_lab.reshape(-1, 3).mean(axis=0)
    ref_std = np.maximum(ref_lab.reshape(-1, 3).std(axis=0), 1.0)
    ref_flat = float(ref_u8.std()) < 2.0

    ref_flat_f = ref_u8.astype(np.float32).reshape(-1, 3)
    ref_mean_rgb = ref_flat_f.mean(axis=0)
    ref_centered = ref_flat_f - ref_mean_rgb
    ref_cov_rgb = (ref_centered.T @ ref_centered) / max(float(ref_flat_f.shape[0] - 1), 1.0) + 1e-4 * np.eye(3, dtype=np.float32)

    out_frames: List[np.ndarray] = []
    for f in frames:
        if float(f.std()) < 2.0:
            # Preserve solid black / near-flat fade frames untouched
            out_frames.append(f)
            continue
        if clean_method in ("mkl", "hm-mvgd-hm") and not ref_flat:
            try:
                src_f = f.astype(np.float32)
                work_f = _hist_match_rgb_float(src_f, ref_u8) if clean_method == "hm-mvgd-hm" else src_f
                mkl_f = _mkl_transfer_rgb_float(work_f, ref_mean_rgb, ref_cov_rgb)
                if clean_method == "hm-mvgd-hm":
                    mkl_f = 0.5 * mkl_f + 0.5 * _hist_match_rgb_float(mkl_f, ref_u8)
                if np.isfinite(mkl_f).all():
                    matched_f = np.clip(mkl_f, 0.0, 255.0)
                    blended = np.clip(src_f * (1.0 - str_clamped) + matched_f * str_clamped, 0.0, 255.0).astype(np.uint8)
                    out_frames.append(blended)
                    continue
            except Exception:
                pass
        out_frames.append(_color_match_frame_lab(f, ref_mean, ref_std, strength=str_clamped))
    return out_frames


def apply_color_match_to_video(
    src_video: Path,
    ref_image_path: Path,
    dst_video: Path,
    fps: float,
    strength: float = 0.45,
    crf: int = 16,
    method: str = "mkl",
) -> Path:
    """Apply statistical color-grade match (`mkl` / `hm-mvgd-hm` / `reinhard`) against ref_image_path."""
    with Image.open(ref_image_path) as im:
        ref_rgb = np.asarray(im.convert("RGB"))

    frames = extract_frames_rgb(src_video)
    if not frames:
        raise RuntimeError(f"Cannot color-match empty video: {src_video}")
    matched_frames = color_match_frames(frames, ref_rgb, method=method, strength=strength)
    write_frames_mp4(matched_frames, dst_video, fps=fps, crf=crf)
    return dst_video


def stabilize_frames_exposure(
    frames: List[np.ndarray],
    strength: float = 0.85,
    deadband_luma: float = 1.5,
) -> List[np.ndarray]:
    """
    Edge-preserving temporal CIELAB L* exposure stabilizer operating in-memory.
    Detects and smoothly clamps transient 3D-VAE boundary exposure flashes (such as
    Wan-VACE's 4-frame opening block spike) toward the clip's stable body luminance
    trajectory without touching chroma (a*, b*) or spatial sharpness.
    """
    n = len(frames)
    if n < 3:
        return list(frames)

    # Pass 1: compute per-frame L* stats without holding all float32 LAB frames in RAM (~2.5 GB saved on 1080p)
    l_means_list: List[float] = []
    l_stds_list: List[float] = []
    for f in frames:
        l_u8 = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)[:, :, 0]
        l_means_list.append(float(l_u8.mean()))
        l_stds_list.append(max(1.0, float(l_u8.std())))
    l_means = np.array(l_means_list, dtype=np.float32)
    l_stds = np.array(l_stds_list, dtype=np.float32)

    body_start = 4 if n >= 7 else (2 if n >= 5 else 0)
    body_l = float(np.median(l_means[body_start:]))
    body_std = float(np.median(l_stds[body_start:]))

    despiked = l_means.copy()
    for i in range(min(4, n)):
        if abs(float(despiked[i]) - body_l) > 5.0:
            despiked[i] = body_l
    if n >= 5:
        for i in range(1, n - 1):
            local_med = float(np.median(despiked[max(0, i - 2) : min(n, i + 3)]))
            if abs(float(despiked[i]) - local_med) > 6.0:
                despiked[i] = local_med

    pad = np.pad(despiked, (2, 2), mode="edge")
    target_l = np.convolve(pad, np.ones(5, dtype=np.float32) / 5.0, mode="valid")

    str_clamped = max(0.0, min(1.0, float(strength)))
    out_frames: List[np.ndarray] = []
    for i, f in enumerate(frames):
        diff = float(target_l[i] - l_means[i])
        std_ratio = body_std / float(l_stds[i])
        needs_luma = abs(diff) > deadband_luma
        needs_contrast = abs(diff) > 6.0 and (std_ratio < 0.85 or std_ratio > 1.18)
        if not needs_luma and not needs_contrast:
            out_frames.append(f)
            continue

        lb = cv2.cvtColor(f, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_chan = lb[:, :, 0]
        if needs_contrast:
            scale = 1.0 + (float(np.clip(std_ratio, 0.86, 1.18)) - 1.0) * (0.65 * str_clamped)
            l_adj = (l_chan - l_means[i]) * scale + (l_means[i] + diff * str_clamped)
        else:
            l_adj = l_chan + diff * str_clamped

        lb[:, :, 0] = np.clip(l_adj, 0.0, 255.0)
        out_frames.append(cv2.cvtColor(lb.astype(np.uint8), cv2.COLOR_LAB2RGB))
    return out_frames


def stabilize_video_exposure(
    src_video: Path,
    dst_video: Path,
    fps: float,
    max_frames: Optional[int] = None,
    strength: float = 0.85,
    deadband_luma: float = 1.5,
    crf: int = 14,
) -> Path:
    """Video-file wrapper around `stabilize_frames_exposure`."""
    frames = extract_frames_rgb(src_video)
    if not frames:
        raise RuntimeError(f"Cannot stabilize exposure on empty video: {src_video}")
    if max_frames is not None and max_frames > 0:
        frames = frames[: int(max_frames)]
    out_frames = stabilize_frames_exposure(frames, strength=strength, deadband_luma=deadband_luma)
    write_frames_mp4(out_frames, dst_video, fps=fps, crf=crf)
    return dst_video


def write_frames_mp4(
    frames_rgb: List[np.ndarray],
    out_path: Path,
    fps: float,
    crf: int = 16,
) -> None:
    if not frames_rgb:
        raise RuntimeError(f"No frames to write to {out_path}")
    ffmpeg = find_ffmpeg()
    h, w = frames_rgb[0].shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.mp4")
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp),
    ]
    # Stream one frame at a time to ffmpeg stdin instead of stacking & copying the entire
    # uncompressed video into a multi-GB contiguous bytes buffer (fixes 1080p OOMKills).
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames_rgb:
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    except BrokenPipeError:
        pass
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
    stderr_bytes = proc.stderr.read() if proc.stderr else b""
    rc = proc.wait()
    if rc != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg encode failed ({out_path.name}): {stderr_bytes.decode('utf-8', 'replace')}")
    if out_path.exists():
        out_path.unlink()
    tmp.replace(out_path)


def split_source_video(
    source_path: Path,
    work_dir: Path,
    width: int,
    height: int,
    effective_fps: float,
    detector: str = "adaptive",
    threshold: float = 3.0,
    min_scene_frames: int = 17,
    max_chunk_frames: int = 161,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """
    Detect scenes with PySceneDetect, sub-split shots > max_chunk_frames,
    and extract audio-enabled browser preview chunks + source keyframes.
    """
    ffmpeg = find_ffmpeg()
    info = probe_video(source_path)
    eff_fps = info["fps"] if effective_fps <= 0 else float(effective_fps)
    target_w = snap16(width)
    target_h = snap16(height)
    source_has_audio = bool(info["has_audio"])

    if progress_cb:
        det_label = "TransNetV2 neural shot detector" if detector == "transnetv2" else f"PySceneDetect ({detector})"
        progress_cb(0, 100, f"Detecting scenes in {source_path.name} with {det_label}...")

    trans_probs_full: Optional[np.ndarray] = None
    trans_src_fps: float = float(info["fps"])
    actual_detector = detector
    if detector == "transnetv2":
        tn_res = shot_detector.detect_scenes_transnetv2(
            source_path,
            threshold=threshold,
            min_scene_frames=min_scene_frames,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
        if tn_res is not None:
            scenes, trans_probs_full, trans_src_fps = tn_res
        else:
            actual_detector = "adaptive"
            fallback_thresh = 3.0 if float(threshold) <= 1.0 else float(threshold)
            scenes = detect_scenes(source_path, "adaptive", fallback_thresh, min_scene_frames, info["duration"])
    else:
        scenes = detect_scenes(source_path, detector, threshold, min_scene_frames, info["duration"])

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Split canceled by user")

    chunks = subsplit_scenes(scenes, eff_fps, max_chunk_frames)

    chunks_dir = work_dir / "chunks"
    src_kf_dir = work_dir / "source_keyframes"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    src_kf_dir.mkdir(parents=True, exist_ok=True)

    vf = (
        f"fps={eff_fps:.6f},"
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
        f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2"
    )

    total = len(chunks)
    for idx, item in enumerate(chunks):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Split canceled by user")

        cidx = item["chunk_index"]
        if progress_cb:
            progress_cb(idx + 1, total, f"Extracting chunk {cidx:04d} ({idx + 1}/{total})")

        av_clip = chunks_dir / f"chunk_{cidx:04d}_av.mp4"
        src_kf = src_kf_dir / f"chunk_{cidx:04d}_src.png"
        tmp_av = av_clip.with_suffix(".tmp.mp4")

        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{item['start_sec']:.4f}",
            "-i", str(source_path),
            "-t", f"{item['duration_sec']:.4f}",
            "-vf", vf,
            "-c:v", "libx264", "-preset", "fast", "-crf", "16",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        ]
        if source_has_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
        else:
            cmd.append("-an")
        cmd.append(str(tmp_av))

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            tmp_av.unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg chunk extract failed for chunk_{cidx:04d}: {proc.stderr}")
        tmp_av.replace(av_clip)

        frames = extract_frames_rgb(av_clip)
        if not frames:
            raise RuntimeError(f"Chunk {cidx} decoded 0 frames: {av_clip}")
        orig_n = len(frames)
        item["original_frame_count"] = orig_n
        item["wan_length"] = next_wan_4n_plus_1(orig_n)
        item["ltx_length"] = next_ltx_8n_plus_1(orig_n)
        item["source_clip_av_path"] = str(av_clip)
        item["source_clip_raw_path"] = str(av_clip)

        chunk_tprobs: Optional[List[float]] = None
        if trans_probs_full is not None and trans_probs_full.size > 0 and orig_n > 0:
            chunk_tprobs = []
            for fi in range(orig_n):
                t_sec = float(item["start_sec"]) + (fi / max(eff_fps, 1.0))
                src_fi = max(0, min(int(trans_probs_full.size) - 1, int(round(t_sec * trans_src_fps))))
                chunk_tprobs.append(float(trans_probs_full[src_fi]))

        kf_img, kf_offset = pick_best_keyframe(frames, transition_probs=chunk_tprobs)
        tmp_kf = src_kf.with_suffix(".tmp.png")
        Image.fromarray(kf_img).save(tmp_kf)
        tmp_kf.replace(src_kf)
        item["source_keyframe_path"] = str(src_kf)
        item["keyframe_frame_offset"] = kf_offset

    return {
        "source_meta": info,
        "effective_fps": eff_fps,
        "width": target_w,
        "height": target_h,
        "detector_used": actual_detector,
        "total_scenes": len(scenes),
        "total_chunks": len(chunks),
        "chunks": chunks,
    }


def ensure_chunk_av_clip(
    source_episode: Optional[Path],
    raw_clip: Path,
    start_sec: float,
    duration_sec: float,
    dst_av_clip: Path,
) -> Path:
    """
    Lazily create an audio-enabled preview MP4 for imported legacy silent chunks
    by stream-copying video and muxing the exact audio slice from source_episode.
    """
    if dst_av_clip.is_file() and dst_av_clip.stat().st_size > 0:
        return dst_av_clip
    if not raw_clip.is_file():
        raise FileNotFoundError(f"Source chunk missing: {raw_clip}")

    if source_episode is None or not source_episode.is_file() or not has_audio_stream(source_episode):
        return raw_clip

    ffmpeg = find_ffmpeg()
    dst_av_clip.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_av_clip.with_suffix(".tmp.mp4")
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(raw_clip),
        "-ss", f"{start_sec:.4f}",
        "-t", f"{duration_sec:.4f}",
        "-i", str(source_episode),
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        "-shortest",
        str(tmp),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        return raw_clip
    tmp.replace(dst_av_clip)
    return dst_av_clip


def _require_grid_count(path: Path, expected: int) -> None:
    # Check the newly muxed MP4, not the source header or declared duration.
    cap = cv2.VideoCapture(str(path))
    try:
        actual = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if actual != expected:
        raise RuntimeError(f'Unexpected frame count: got {actual}, expected {expected}')


def write_frame_grid(
    source: Path,
    target: Path,
    count: int,
    fps: float,
    *,
    reverse: bool,
    padding: int = 0,
    size: tuple[int, int] | None = None,
    crf: int = 14,
) -> None:
    """One decoded frame per slot. Trim, optionally reverse the whole shot, then pad.

    Input -r assigns a new clock without sampling by timestamp. In particular H3's
    24 Hz model clock does not mean we want 24/16 times as many guide frames.
    """
    if count < 1 or padding < 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid frame grid')
    filters = [f'trim=end_frame={count}']
    if size:
        filters.append(f'scale={size[0]}:{size[1]}:flags=lanczos')
    if reverse:
        filters.append('reverse')
    if padding:
        filters.append(f'tpad=stop_mode=clone:stop={padding}')
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f'{target.stem}.{uuid4().hex}.tmp.mp4')
    try:
        cmd = [
            find_ffmpeg(), '-n', '-hide_banner', '-loglevel', 'error',
            '-r', f'{fps:.6f}', '-i', str(source), '-map', '0:v:0', '-an',
            '-vf', ','.join(filters), '-fps_mode', 'passthrough',
            '-c:v', 'libx264', '-crf', str(crf), '-pix_fmt', 'yuv420p', str(tmp),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode:
            raise RuntimeError(f'Frame grid encode failed: {proc.stderr}')
        _require_grid_count(tmp, count + padding)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def prepare_ltx_padded_clip(
    src_clip: Path,
    dst_padded: Path,
    stage1_w: int,
    stage1_h: int,
    fps: float,
    orig_frames: int,
    *,
    reverse: bool = False,
) -> Tuple[int, int]:
    """Pad source clip to 8*n+1 frames at exact LTX Stage-1 resolution (divisible by 64)."""
    padded_frames = next_ltx_8n_plus_1(orig_frames)
    write_frame_grid(src_clip, dst_padded, orig_frames, fps, reverse=reverse,
                     padding=padded_frames - orig_frames, size=(stage1_w, stage1_h))
    return orig_frames, padded_frames


def prepare_wan_padded_clip(
    src_clip: Path,
    dst_padded: Path,
    width: int,
    height: int,
    fps: float,
    orig_frames: int,
    *,
    reverse: bool = False,
) -> Tuple[int, int]:
    """Pad source clip to 4*n+1 frames at target Wan resolution."""
    padded_frames = next_wan_4n_plus_1(orig_frames)
    write_frame_grid(src_clip, dst_padded, orig_frames, fps, reverse=reverse,
                     padding=padded_frames - orig_frames, size=(width, height), crf=16)
    return orig_frames, padded_frames


def prepare_h3_padded_clip(
    src_clip: Path,
    dst_padded: Path,
    h3_w: int,
    h3_h: int,
    orig_frames: int,
    *,
    reverse: bool = False,
) -> Tuple[int, int]:
    """Pad source clip to MiniMax H3's 17*k+5 frame grid at 24 fps and multiple-of-32 dimensions."""
    padded_frames = next_h3_17n_plus_5(orig_frames)
    write_frame_grid(src_clip, dst_padded, orig_frames, 24, reverse=reverse,
                     padding=padded_frames - orig_frames, size=(h3_w, h3_h))
    return orig_frames, padded_frames


def plan_h3_windows(
    total_frames: int,
    window_max: int = 124,
    overlap: int = 22,
) -> List[Tuple[int, int]]:
    """
    Plan model-agnostic Editorial Shot execution windows for MiniMax H3 (17k + 5 grid).
    - Shots <= window_max run in 1 window: [(0, total_frames)].
    - Longer shots slice into overlapping <= window_max windows sharing `overlap` frames
      (default 22 = 17*1 + 5, matching MiniMaxH3AddGuide's valid multi-frame clip length).
    """
    n = max(1, int(total_frames))
    wmax = max(39, int(window_max))
    ov = min(max(5, int(overlap)), wmax - 17)
    if n <= wmax:
        return [(0, n)]
    stride = wmax - ov
    windows: List[Tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(n, start + wmax)
        windows.append((start, end))
        if end >= n:
            break
        start += stride
    return windows


def prepare_h3_window_clip(
    src_clip: Path,
    dst_padded: Path,
    h3_w: int,
    h3_h: int,
    orig_frames: int,
    win_start: int,
    win_end: int,
    *,
    reverse: bool = False,
    crf: int = 16,
) -> Tuple[int, int]:
    """Slice [win_start, win_end) from the (optionally reversed) source clip and pad to 17k+5 @ 24fps."""
    win_len = int(win_end) - int(win_start)
    if win_len < 1 or win_start < 0 or win_end > orig_frames:
        raise ValueError(f"Invalid H3 window [{win_start}, {win_end}) for {orig_frames}f shot")
    padded_frames = next_h3_17n_plus_5(win_len)
    padding = padded_frames - win_len
    filters = [f"trim=end_frame={int(orig_frames)}"]
    if reverse:
        filters.append("reverse")
    filters.append(f"trim=start_frame={int(win_start)}:end_frame={int(win_end)},setpts=PTS-STARTPTS")
    filters.append(f"scale={int(h3_w)}:{int(h3_h)}:flags=lanczos")
    if padding > 0:
        filters.append(f"tpad=stop_mode=clone:stop={padding}")

    dst_padded.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_padded.with_name(f"{dst_padded.stem}.{uuid4().hex}.tmp.mp4")
    try:
        cmd = [
            find_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
            "-r", "24.000000", "-i", str(src_clip), "-map", "0:v:0", "-an",
            "-vf", ",".join(filters), "-fps_mode", "passthrough",
            "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(tmp),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode:
            raise RuntimeError(f"H3 window encode failed: {proc.stderr}")
        _require_grid_count(tmp, padded_frames)
        tmp.replace(dst_padded)
    finally:
        tmp.unlink(missing_ok=True)
    return win_len, padded_frames


def _encode_rgb_frames_mp4(frames_rgb: List[np.ndarray], dst_mp4: Path, fps: float = 24.0, crf: int = 14) -> Path:
    if not frames_rgb:
        raise ValueError("Cannot encode empty RGB frame list")
    h, w = frames_rgb[0].shape[:2]
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_mp4.with_name(f"{dst_mp4.stem}.{uuid4().hex}.tmp.mp4")
    cmd = [
        find_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}",
        "-i", "pipe:0",
        "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(tmp),
    ]
    raw_bytes = b"".join(np.ascontiguousarray(fr, dtype=np.uint8).tobytes() for fr in frames_rgb)
    try:
        proc = subprocess.run(cmd, input=raw_bytes, capture_output=True, check=False)
        if proc.returncode:
            raise RuntimeError(f"RGB MP4 encode failed: {proc.stderr.decode('utf-8', errors='replace')}")
        tmp.replace(dst_mp4)
    finally:
        tmp.unlink(missing_ok=True)
    return dst_mp4


def extract_h3_overlap_bridge(
    prev_comfy_mp4: Path,
    prev_win_len: int,
    overlap: int,
    dst_anchor_png: Path,
    dst_prefix_mp4: Path,
    h3_w: int,
    h3_h: int,
) -> int:
    """
    Extract the final `overlap` rendered frames of Window i-1 (snapped down to a valid 17k+5
    MiniMaxH3AddGuide length such as 22 or 5 frames) so Window i gets both:
      1) A fresh <Picture 1> anchor PNG at exact frame `win_start` (eliminating long-clip drift), and
      2) A rendered multi-frame prefix video clip for MiniMaxH3AddGuide(frame_idx=0).
    """
    all_rgb = extract_frames_rgb(prev_comfy_mp4)
    if not all_rgb:
        raise RuntimeError(f"Rendered window clip has 0 decodable frames: {prev_comfy_mp4}")
    usable = all_rgb[: max(1, min(len(all_rgb), int(prev_win_len)))]
    raw_ov = max(1, min(int(overlap), len(usable)))
    # <Picture 1> anchor MUST sit at exact frame `win_start` (`len(usable) - raw_ov`)
    anchor_rgb = usable[len(usable) - raw_ov]
    if anchor_rgb.shape[1] != int(h3_w) or anchor_rgb.shape[0] != int(h3_h):
        anchor_rgb = cv2.resize(anchor_rgb, (int(h3_w), int(h3_h)), interpolation=cv2.INTER_LANCZOS4)
    # Snap optional prefix clip length to largest valid 17k+5 <= raw_ov (e.g. 22 or 5)
    if raw_ov >= 5:
        valid_ov = 5 + ((raw_ov - 5) // 17) * 17
    else:
        valid_ov = 1
    tail = usable[len(usable) - valid_ov :]
    norm_tail: List[np.ndarray] = []
    for fr in tail:
        if fr.shape[1] != int(h3_w) or fr.shape[0] != int(h3_h):
            fr = cv2.resize(fr, (int(h3_w), int(h3_h)), interpolation=cv2.INTER_LANCZOS4)
        norm_tail.append(fr)

    dst_anchor_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(anchor_rgb).save(dst_anchor_png)
    _encode_rgb_frames_mp4(norm_tail, dst_prefix_mp4, fps=24.0, crf=14)
    return valid_ov


def _morph_blend_frame_pair(a_u8: np.ndarray, b_u8: np.ndarray, w: float) -> np.ndarray:
    """
    Motion-compensated bidirectional optical-flow morph blend between overlapping tile frames `a` and `b`
    at weight `w in (0, 1)`. Eliminates double-exposure ghosting when two windows exhibit pose/camera offset,
    while reducing identically to raised-cosine linear blending when optical flow is zero.
    """
    h, w_px = a_u8.shape[:2]
    a_f = a_u8.astype(np.float32)
    b_f = b_u8.astype(np.float32)
    if float(np.mean(np.abs(a_f - b_f))) < 1.5:
        return np.clip(np.round((1.0 - w) * a_f + w * b_f), 0, 255).astype(np.uint8)

    max_dim = max(h, w_px)
    scale = min(1.0, 320.0 / float(max_dim)) if max_dim > 320 else 1.0
    sh = max(16, int(round(h * scale)))
    sw = max(16, int(round(w_px * scale)))

    ga = cv2.cvtColor(cv2.resize(a_u8, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(cv2.resize(b_u8, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    if float(np.std(ga)) < 1.0 and float(np.std(gb)) < 1.0:
        return np.clip(np.round((1.0 - w) * a_f + w * b_f), 0, 255).astype(np.uint8)

    flow_ab = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 4, 21, 3, 7, 1.5, 0)
    flow_ba = cv2.calcOpticalFlowFarneback(gb, ga, None, 0.5, 4, 21, 3, 7, 1.5, 0)

    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    acc_vx = np.zeros((sh, sw), dtype=np.float32)
    acc_vy = np.zeros((sh, sw), dtype=np.float32)
    acc_wt = np.zeros((sh, sw), dtype=np.float32)

    tx_a = np.clip(np.round(xx + float(w) * flow_ab[..., 0]).astype(np.int32), 0, sw - 1)
    ty_a = np.clip(np.round(yy + float(w) * flow_ab[..., 1]).astype(np.int32), 0, sh - 1)
    wa_splat = float(1.0 - w) * (1.0 + 0.15 * np.hypot(flow_ab[..., 0], flow_ab[..., 1]))
    np.add.at(acc_vx, (ty_a, tx_a), wa_splat * flow_ab[..., 0])
    np.add.at(acc_vy, (ty_a, tx_a), wa_splat * flow_ab[..., 1])
    np.add.at(acc_wt, (ty_a, tx_a), wa_splat)

    tx_b = np.clip(np.round(xx + float(1.0 - w) * flow_ba[..., 0]).astype(np.int32), 0, sw - 1)
    ty_b = np.clip(np.round(yy + float(1.0 - w) * flow_ba[..., 1]).astype(np.int32), 0, sh - 1)
    wb_splat = float(w) * (1.0 + 0.15 * np.hypot(flow_ba[..., 0], flow_ba[..., 1]))
    np.add.at(acc_vx, (ty_b, tx_b), wb_splat * (-flow_ba[..., 0]))
    np.add.at(acc_vy, (ty_b, tx_b), wb_splat * (-flow_ba[..., 1]))
    np.add.at(acc_wt, (ty_b, tx_b), wb_splat)

    blur_vx = cv2.GaussianBlur(acc_vx, (15, 15), 3.5)
    blur_vy = cv2.GaussianBlur(acc_vy, (15, 15), 3.5)
    blur_wt = np.maximum(cv2.GaussianBlur(acc_wt, (15, 15), 3.5), 1e-4)
    vt_x = cv2.resize(blur_vx / blur_wt, (w_px, h), interpolation=cv2.INTER_LINEAR) * (float(w_px) / float(sw))
    vt_y = cv2.resize(blur_vy / blur_wt, (w_px, h), interpolation=cv2.INTER_LINEAR) * (float(h) / float(sh))

    fy, fx = np.mgrid[0:h, 0:w_px].astype(np.float32)
    a_warp = cv2.remap(
        a_f,
        fx - float(w) * vt_x,
        fy - float(w) * vt_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    b_warp = cv2.remap(
        b_f,
        fx + float(1.0 - w) * vt_x,
        fy + float(1.0 - w) * vt_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    err_2d = cv2.GaussianBlur(np.mean(np.abs(a_warp - b_warp), axis=2), (9, 9), 2.0)
    occ = np.clip((err_2d[..., np.newaxis] - 18.0) / 45.0, 0.0, 1.0)
    sharp_w = float(0.5 * (1.0 + math.tanh(3.5 * (w - 0.5)) / math.tanh(1.75)))
    w_map = (1.0 - occ) * float(w) + occ * sharp_w
    blended = (1.0 - w_map) * a_warp + w_map * b_warp
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def stitch_overlapping_video_windows(
    window_mp4s: List[Path],
    windows: List[Tuple[int, int]],
    dst_mp4: Path,
    fps: float = 24.0,
    *,
    motion_compensate: bool = True,
) -> Path:
    """
    Seamlessly fuse rendered overlapping temporal windows into a single exact-length MP4
    using motion-compensated optical-flow morphing + raised-cosine crossfading across each shared overlap interval.
    """
    if len(window_mp4s) != len(windows) or not windows:
        raise ValueError("Mismatched window MP4s and window ranges")
    decoded: List[List[np.ndarray]] = []
    base_h, base_w = 0, 0
    for mp4_p, (ws, we) in zip(window_mp4s, windows):
        wlen = int(we) - int(ws)
        frs = extract_frames_rgb(mp4_p)
        if not frs:
            raise RuntimeError(f"Empty window MP4: {mp4_p}")
        while len(frs) < wlen:
            frs.append(frs[-1].copy())
        frs = frs[:wlen]
        if base_w == 0:
            base_h, base_w = frs[0].shape[:2]
        else:
            frs = [
                cv2.resize(f, (base_w, base_h), interpolation=cv2.INTER_LANCZOS4)
                if (f.shape[1] != base_w or f.shape[0] != base_h)
                else f
                for f in frs
            ]
        decoded.append(frs)

    stitched: List[np.ndarray] = list(decoded[0])
    prev_end = int(windows[0][1])
    for idx in range(1, len(windows)):
        ws, we = int(windows[idx][0]), int(windows[idx][1])
        cur = decoded[idx]
        ov = max(0, prev_end - ws)
        for k in range(ov):
            w = 0.5 * (1.0 - math.cos(math.pi * float(k + 1) / float(ov + 1)))
            if motion_compensate:
                stitched[ws + k] = _morph_blend_frame_pair(stitched[ws + k], cur[k], w)
            else:
                a = stitched[ws + k].astype(np.float32)
                b = cur[k].astype(np.float32)
                stitched[ws + k] = np.clip(np.round((1.0 - w) * a + w * b), 0, 255).astype(np.uint8)
        stitched.extend(cur[ov:])
        prev_end = we

    expected_total = int(windows[-1][1]) - int(windows[0][0])
    stitched = stitched[:expected_total]
    return _encode_rgb_frames_mp4(stitched, dst_mp4, fps=fps, crf=14)


def finalize_rendered_chunk(
    comfy_output_mp4: Path,
    source_episode: Optional[Path],
    start_sec: float,
    duration_sec: float,
    orig_frame_count: int,
    target_w: int,
    target_h: int,
    target_fps: float,
    dst_mp4: Path,
    crf: int = 16,
    color_ref_image: Optional[Path] = None,
    color_match_strength: float = 0.45,
    stabilize_exposure: bool = False,
    color_match_method: str = "mkl",
    source_audio_clip: Optional[Path] = None,
    frame_indexed: bool = False,
) -> Path:
    """
    Trim padded ComfyUI output back to exact orig_frame_count, normalize resolution to
    target_w x target_h @ target_fps with explicit BT.709 color-space/range/SAR metadata,
    optionally stabilize temporal CIELAB L* exposure and/or apply color-grade matching
    (`mkl` / `hm-mvgd-hm` / `reinhard`) in a SINGLE in-memory pass (zero redundant
    intermediate H.264 re-encodes), and mux original chunk audio with +faststart.

    When `source_audio_clip` is supplied and contains audio, audio packets are stream-copied
    verbatim (`-c:a copy`) and the source video's rational timescale is matched when possible
    so `vfx_tools.verify` passes exact PTS & audio-packet SHA-256 verification.
    """
    ffmpeg = find_ffmpeg()
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_mp4.with_suffix(".tmp.mp4")

    has_color_ref = color_ref_image is not None and color_ref_image.is_file()
    use_in_memory = bool(stabilize_exposure or has_color_ref)

    use_direct_clip_audio = (
        source_audio_clip is not None
        and source_audio_clip.is_file()
        and has_audio_stream(source_audio_clip)
    )
    use_episode_audio = (
        not use_direct_clip_audio
        and source_episode is not None
        and source_episode.is_file()
        and has_audio_stream(source_episode)
    )

    match_timescale: Optional[int] = None
    match_rate: Optional[str] = None
    match_sar: str = "1/1"
    if source_audio_clip is not None and source_audio_clip.is_file():
        try:
            src_probe = vfx_tools.probe(source_audio_clip, timeline=False, digest=False)
            tb_frac = vfx_tools.ratio(src_probe.get("time_base"))
            if tb_frac and tb_frac.denominator <= 2147483647:
                match_timescale = int(tb_frac.denominator)
            r_str = src_probe.get("rate")
            if r_str and r_str != "unknown":
                match_rate = str(r_str)
            sar_frac = vfx_tools.ratio(src_probe.get("sar"))
            if sar_frac and max(sar_frac.numerator, sar_frac.denominator) <= 2147483647:
                match_sar = f"{sar_frac.numerator}/{sar_frac.denominator}"
        except Exception:
            pass

    raw_bytes: Optional[bytes] = None
    if use_in_memory:
        frames = extract_frames_rgb(comfy_output_mp4)
        if not frames:
            raise RuntimeError(f"Cannot finalize empty video: {comfy_output_mp4}")
        if orig_frame_count > 0:
            frames = frames[: int(orig_frame_count)]
        if stabilize_exposure:
            frames = stabilize_frames_exposure(frames, strength=0.85)
        if has_color_ref and color_ref_image is not None:
            with Image.open(color_ref_image) as im:
                ref_rgb = np.asarray(im.convert("RGB"))
            frames = color_match_frames(
                frames,
                ref_rgb,
                method=color_match_method,
                strength=color_match_strength,
            )
        fh, fw = frames[0].shape[:2]
        stream_frames = frames
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{fw}x{fh}", "-r", match_rate or f"{target_fps:.6f}", "-i", "-",
        ]
    else:
        stream_frames = None
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            # A frame-indexed model output may carry a different clock (H3: 24 Hz).
            *(['-r', match_rate or f'{target_fps:.6f}'] if frame_indexed else []),
            "-i", str(comfy_output_mp4),
        ]

    if use_direct_clip_audio and source_audio_clip is not None:
        cmd.extend(["-i", str(source_audio_clip)])
    elif use_episode_audio:
        cmd.extend([
            "-ss", f"{start_sec:.4f}",
            "-t", f"{duration_sec:.4f}",
            "-i", str(source_episode),
        ])

    fps_expr = match_rate or f"{target_fps:.6f}"
    vf = (
        f"scale={target_w}:{target_h}:flags=lanczos+accurate_rnd:out_color_matrix=bt709:out_range=tv,"
        f"fps={fps_expr},format=yuv420p,setsar=sar={match_sar}:max=2147483647,"
        f"setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
    )
    cmd.extend([
        "-map", "0:v:0",
        "-vf", vf,
        "-frames:v", str(orig_frame_count),
        "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-movflags", "+faststart",
    ])
    if match_timescale:
        cmd.extend([
            "-video_track_timescale", str(match_timescale),
            "-movie_timescale", str(match_timescale),
        ])
    if use_direct_clip_audio:
        cmd.extend(["-map", "1:a?", "-c:a", "copy"])
    elif use_episode_audio:
        cmd.extend(["-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k"])
        if frame_indexed:
            # An episode's last AAC packet can end before the terminal image.
            # Bound the soundtrack to the picture grid, not the other way around.
            seconds = orig_frame_count / float(vfx_tools.ratio(fps_expr))
            cmd.extend(['-af', f'apad,atrim=duration={seconds:.9f}'])
        else:
            cmd.append('-shortest')
    else:
        cmd.append("-an")
    cmd.append(str(tmp))

    if stream_frames is not None:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for fr in stream_frames:
                proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
        except BrokenPipeError:
            pass
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
        stderr_b = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait()
        if rc != 0:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Finalize rendered chunk failed: {stderr_b.decode('utf-8', 'replace')}")
    else:
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0:
            tmp.unlink(missing_ok=True)
            err = proc.stderr.decode("utf-8", "replace") if isinstance(proc.stderr, bytes) else str(proc.stderr)
            raise RuntimeError(f"Finalize rendered chunk failed: {err}")
    try:
        if frame_indexed:
            _require_grid_count(tmp, orig_frame_count)
        tmp.replace(dst_mp4)
    finally:
        tmp.unlink(missing_ok=True)
    return dst_mp4


def merge_chunks_with_source_ref(
    items: List[Dict[str, Any]],
    source_episode: Optional[Path],
    target_w: int,
    target_h: int,
    target_fps: float,
    out_rendered_mp4: Path,
    out_source_ref_mp4: Path,
    crf: int = 18,
) -> Dict[str, Any]:
    """
    Merge an ordered list of chunks into:
      1) out_rendered_mp4: chronological rendered clips + original audio
         - Contiguous span -> direct 1:1 master audio remux (zero join seams)
         - Non-contiguous spot-check -> single-pass atrim+asetpts audio concat
      2) out_source_ref_mp4: matched sequenced source chunks (video-only, -an)
         for frame-locked Side-by-Side comparison.
    """
    if not items:
        raise ValueError("No chunks selected for merge")

    ordered = sorted(items, key=lambda x: int(x["chunk_index"]))
    indices = [int(x["chunk_index"]) for x in ordered]
    is_contiguous = all(indices[i + 1] == indices[i] + 1 for i in range(len(indices) - 1))

    ffmpeg = find_ffmpeg()
    out_rendered_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_source_ref_mp4.parent.mkdir(parents=True, exist_ok=True)

    rendered_concat = out_rendered_mp4.with_suffix(".concat.txt")
    source_concat = out_source_ref_mp4.with_suffix(".concat.txt")

    # Normalize rendered clips via concat demuxer (all takes share target_w x target_h @ target_fps)
    # To be completely safe even with imported legacy clips of varying encode settings, re-encode cleanly.
    ren_lines = []
    src_lines = []
    for it in ordered:
        r_path = Path(it["rendered_path"]).resolve()
        s_path = Path(it["source_clip_path"]).resolve()
        if not r_path.is_file():
            raise FileNotFoundError(f"Rendered clip missing for chunk {it['chunk_index']}: {r_path}")
        if not s_path.is_file():
            raise FileNotFoundError(f"Source clip missing for chunk {it['chunk_index']}: {s_path}")
        ren_lines.append("file '" + str(r_path).replace("'", "'\\''") + "'")
        src_lines.append("file '" + str(s_path).replace("'", "'\\''") + "'")

    rendered_concat.write_text("\n".join(ren_lines) + "\n", encoding="utf-8")
    source_concat.write_text("\n".join(src_lines) + "\n", encoding="utf-8")

    use_audio = (
        source_episode is not None
        and source_episode.is_file()
        and has_audio_stream(source_episode)
    )

    tmp_ren = out_rendered_mp4.with_suffix(".tmp.mp4")
    tmp_src = out_source_ref_mp4.with_suffix(".tmp.mp4")

    try:
        # 1. Build merged rendered video + audio
        cmd_ren = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(rendered_concat),
        ]

        if use_audio and is_contiguous:
            start_sec = float(ordered[0]["start_sec"])
            if start_sec > 0.0:
                cmd_ren.extend(["-ss", f"{start_sec:.4f}"])
            cmd_ren.extend(["-i", str(source_episode)])
            cmd_ren.extend([
                "-map", "0:v:0",
                "-vf", f"scale={target_w}:{target_h}:flags=lanczos,fps={target_fps:.6f}",
                "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k", "-shortest",
                str(tmp_ren),
            ])
        elif use_audio and not is_contiguous:
            # Non-contiguous spot-check merge: single-pass master audio atrim + concat
            cmd_ren.extend(["-i", str(source_episode)])
            filter_parts: List[str] = []
            labels: List[str] = []
            for i, it in enumerate(ordered):
                st = float(it["start_sec"])
                dur = max(0.04, float(it["duration_sec"]))
                lbl = f"a{i}"
                filter_parts.append(f"[1:a]atrim=start={st:.4f}:duration={dur:.4f},asetpts=PTS-STARTPTS[{lbl}]")
                labels.append(f"[{lbl}]")
            if len(ordered) == 1:
                filter_complex = filter_parts[0].replace("[a0]", "[aout]")
            else:
                filter_complex = ";".join(filter_parts) + f";{''.join(labels)}concat=n={len(ordered)}:v=0:a=1[aout]"
            cmd_ren.extend([
                "-filter_complex", filter_complex,
                "-map", "0:v:0",
                "-vf", f"scale={target_w}:{target_h}:flags=lanczos,fps={target_fps:.6f}",
                "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-map", "[aout]", "-c:a", "aac", "-b:a", "192k", "-shortest",
                str(tmp_ren),
            ])
        else:
            cmd_ren.extend([
                "-map", "0:v:0",
                "-vf", f"scale={target_w}:{target_h}:flags=lanczos,fps={target_fps:.6f}",
                "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-an",
                str(tmp_ren),
            ])

        proc_ren = subprocess.run(cmd_ren, capture_output=True, text=True, check=False)
        if proc_ren.returncode != 0:
            raise RuntimeError(f"FFmpeg merge (rendered) failed: {proc_ren.stderr}")
        tmp_ren.replace(out_rendered_mp4)

        # 2. Build matched sequenced source reference (video-only -an for Side-by-Side)
        cmd_src = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(source_concat),
            "-map", "0:v:0",
            "-vf", f"scale={target_w}:{target_h}:flags=lanczos,fps={target_fps:.6f}",
            "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-an",
            str(tmp_src),
        ]
        proc_src = subprocess.run(cmd_src, capture_output=True, text=True, check=False)
        if proc_src.returncode != 0:
            raise RuntimeError(f"FFmpeg merge (source ref) failed: {proc_src.stderr}")
        tmp_src.replace(out_source_ref_mp4)

        total_duration = round(sum(float(x["duration_sec"]) for x in ordered), 4)
        return {
            "is_contiguous": is_contiguous,
            "chunk_indices": indices,
            "duration_sec": total_duration,
            "rendered_path": str(out_rendered_mp4),
            "source_ref_path": str(out_source_ref_mp4),
        }
    finally:
        rendered_concat.unlink(missing_ok=True)
        source_concat.unlink(missing_ok=True)
        tmp_ren.unlink(missing_ok=True)
        tmp_src.unlink(missing_ok=True)


def compute_edge_alignment_score(src_path: Path, styled_path: Path) -> float:
    """
    Fast (<30ms) structural edge-alignment score (0.0 .. 1.0) between a source frame and its
    stylized keyframe / anchor. Uses CLAHE shadow-normalized Sobel gradient correlation so
    dark shots are scored fairly while zoom-outs, reframing, and hallucinated scenes score low.
    """
    try:
        s_img = cv2.imread(str(src_path), cv2.IMREAD_GRAYSCALE)
        t_img = cv2.imread(str(styled_path), cv2.IMREAD_GRAYSCALE)
        if s_img is None or t_img is None:
            return 1.0
        s_small = cv2.resize(s_img, (256, 192), interpolation=cv2.INTER_AREA)
        t_small = cv2.resize(t_img, (256, 192), interpolation=cv2.INTER_AREA)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        s_eq = clahe.apply(s_small)
        t_eq = clahe.apply(t_small)

        def _grad_mag(img_u8):
            gx = cv2.Sobel(img_u8, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(img_u8, cv2.CV_32F, 0, 1, ksize=3)
            mag = cv2.magnitude(gx, gy)
            mag = cv2.GaussianBlur(mag, (7, 7), 0)
            return mag.reshape(-1)

        gs = _grad_mag(s_eq)
        gt = _grad_mag(t_eq)
        gs = gs - float(gs.mean())
        gt = gt - float(gt.mean())
        denom = float(np.linalg.norm(gs) * np.linalg.norm(gt))
        if denom < 1e-6:
            return 1.0
        corr = float(np.dot(gs, gt) / denom)
        return round(max(0.0, min(1.0, corr)), 4)
    except Exception:
        return 1.0


def apply_static_bg_plate_lock(
    rendered_vid_path: Path,
    src_clip_path: Path,
    out_vid_path: Path,
    fps: float = 24.0,
    motion_thresh: int = 14,
    dilate_px: int = 28,
    feather_px: int = 21,
) -> Path:
    """
    Composite the rendered clip's moving foreground over a 100%-locked Frame-0 background plate.
    Uses source-clip temporal motion + hole-free RETR_EXTERNAL contours so the subject moves freely
    while static canyon/corridor backgrounds have zero wobble or hallucination.
    """
    ren_frames = extract_frames_rgb(rendered_vid_path)
    src_frames = extract_frames_rgb(src_clip_path)
    if len(ren_frames) < 2 or len(src_frames) < 2:
        shutil.copy2(rendered_vid_path, out_vid_path)
        return out_vid_path

    h, w = ren_frames[0].shape[:2]
    # Build temporal motion union mask from the source clip (resized to rendered WxH)
    src_gray = [
        cv2.GaussianBlur(
            cv2.cvtColor(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY),
            (5, 5),
            0,
        )
        for f in src_frames
    ]
    n_src = len(src_gray)
    # Accumulate motion against both frame 0 and frame-to-frame deltas
    union_mask = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, n_src):
        d0 = cv2.absdiff(src_gray[i], src_gray[0])
        dp = cv2.absdiff(src_gray[i], src_gray[i - 1])
        m = ((d0 >= motion_thresh) | (dp >= max(8, motion_thresh - 4))).astype(np.uint8) * 255
        union_mask = cv2.bitwise_or(union_mask, m)

    # Also include any pixels that moved meaningfully in the rendered clip near the subject
    if int(np.count_nonzero(union_mask)) < int(0.005 * h * w):
        # Almost zero source motion: keep rendered clip untouched to avoid freezing subtle micro-motion
        shutil.copy2(rendered_vid_path, out_vid_path)
        return out_vid_path

    # Fill interior holes using RETR_EXTERNAL + generous dilation + smooth Gaussian feather
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(union_mask, cv2.MORPH_CLOSE, k_close)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros((h, w), dtype=np.uint8)
    min_area = max(120, int(0.0015 * h * w))
    kept = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not kept:
        shutil.copy2(rendered_vid_path, out_vid_path)
        return out_vid_path
    cv2.drawContours(filled, kept, -1, 255, thickness=cv2.FILLED)

    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
    dilated = cv2.dilate(filled, k_dil)
    f_odd = feather_px if feather_px % 2 == 1 else feather_px + 1
    alpha = cv2.GaussianBlur(dilated.astype(np.float32) / 255.0, (f_odd, f_odd), 0)[..., None]

    bg_plate = ren_frames[0].astype(np.float32)
    out_vid_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_vid_path.with_suffix(".bglock.tmp.mp4")

    ff_bin = find_ffmpeg()
    cmd = [
        ff_bin, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.4f}",
        "-i", "-",
        "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-an",
        str(tmp_out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert proc.stdin is not None
        for idx, rf in enumerate(ren_frames):
            if idx == 0:
                comp = rf
            else:
                comp = np.clip(rf.astype(np.float32) * alpha + bg_plate * (1.0 - alpha), 0, 255).astype(np.uint8)
            proc.stdin.write(comp.tobytes())
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0 or not tmp_out.is_file():
            raise RuntimeError(f"ffmpeg static_bg_plate_lock failed (rc={ret})")
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        tmp_out.unlink(missing_ok=True)
        raise

    tmp_out.replace(out_vid_path)
    return out_vid_path


def generate_edit_proxy(
    src_mp4: Path,
    dst_proxy: Path,
    max_height: int = 540,
    target_fps: Optional[float] = None,
) -> Path:
    """
    Generate a lightweight, short-GOP, browser-friendly H.264 edit proxy (no B-frames, closed GOP,
    keyframe every 6 frames, +faststart, audio stripped) for instant frame-accurate NLE scrubbing.
    """
    if not src_mp4.is_file():
        raise FileNotFoundError(f"Source clip missing: {src_mp4}")
    dst_proxy.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_proxy.with_suffix(".proxy.tmp.mp4")
    ffmpeg = find_ffmpeg()

    vf_parts = [f"scale=-2:'min(ih,{int(max_height)})':flags=lanczos"]
    if target_fps and target_fps > 0:
        vf_parts.append(f"fps={float(target_fps):.4f}")
    vf = ",".join(vf_parts)

    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src_mp4),
        "-vf", vf,
        "-an",
        "-c:v", "libx264",
        "-profile:v", "main",
        "-pix_fmt", "yuv420p",
        "-g", "6",
        "-keyint_min", "1",
        "-sc_threshold", "0",
        "-bf", "0",
        "-refs", "1",
        "-x264-params", "open-gop=0",
        "-crf", "20",
        "-maxrate", "5M",
        "-bufsize", "5M",
        "-movflags", "+faststart",
        str(tmp),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not tmp.is_file():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"generate_edit_proxy failed: {proc.stderr[:240]}")
    tmp.replace(dst_proxy)
    return dst_proxy


def compute_audio_waveform_peaks(
    source_video: Path,
    cache_json: Path,
    bins_per_sec: int = 20,
) -> Dict[str, Any]:
    """
    Precompute a compact 3-level min/max PCM peak pyramid from the episode's master audio track
    using FFmpeg (8 kHz mono s16le -> numpy vectorized reduction). Cached as JSON so the browser
    never decodes full episode audio.
    """
    if not source_video.is_file():
        raise FileNotFoundError(f"Source video not found: {source_video}")

    cache_json.parent.mkdir(parents=True, exist_ok=True)
    src_mtime = int(source_video.stat().st_mtime)
    if cache_json.is_file():
        try:
            cached = json.loads(cache_json.read_text(encoding="utf-8"))
            if cached.get("src_mtime") == src_mtime and cached.get("levels"):
                return cached
        except Exception:
            pass

    sr = 8000
    ffmpeg = find_ffmpeg()
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-i", str(source_video),
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "s16le", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return {
            "src_mtime": src_mtime,
            "duration_sec": 0.0,
            "sample_rate": sr,
            "levels": {"l0": {"bins_per_sec": bins_per_sec, "peaks": []}, "l1": {"bins_per_sec": 5, "peaks": []}, "l2": {"bins_per_sec": 1, "peaks": []}},
        }

    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    duration_sec = float(len(samples)) / float(sr)

    def _downsample(arr: np.ndarray, bps: int) -> List[int]:
        step = max(1, int(round(sr / float(bps))))
        n_bins = max(1, int(math.ceil(len(arr) / float(step))))
        pad_len = n_bins * step - len(arr)
        if pad_len > 0:
            padded = np.concatenate([arr, np.zeros(pad_len, dtype=np.float32)])
        else:
            padded = arr
        reshaped = padded.reshape(n_bins, step)
        # Store quantized 0..100 peak amplitude per bin for ultra-compact JSON
        amp = np.maximum(np.abs(reshaped.min(axis=1)), np.abs(reshaped.max(axis=1)))
        return [int(min(100, max(0, round(float(v) * 100.0)))) for v in amp]

    result: Dict[str, Any] = {
        "src_mtime": src_mtime,
        "duration_sec": round(duration_sec, 3),
        "sample_rate": sr,
        "levels": {
            "l0": {"bins_per_sec": bins_per_sec, "peaks": _downsample(samples, bins_per_sec)},
            "l1": {"bins_per_sec": 5, "peaks": _downsample(samples, 5)},
            "l2": {"bins_per_sec": 1, "peaks": _downsample(samples, 1)},
        },
    }
    tmp = cache_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    tmp.replace(cache_json)
    return result


def extract_transparent_layer_webm(
    src_mp4: Path,
    dst_webm: Path,
    *,
    mode: str = "subject_matte",
    in_frame: int = 0,
    out_frame: Optional[int] = None,
    fps: float = 16.0,
    threshold: float = 0.22,
    feather_px: int = 4,
    key_color: str = "0x00FF00",
) -> Tuple[Path, int]:
    """
    Extract a transparent WebM VP9 Alpha (`yuva420p`) layer clip from `src_mp4` for NLE `G1`
    overlay compositing.
    Supported modes:
      - `subject_matte`: Fast OpenCV GrabCut foreground isolation (seeded on frame 0 + temporal
        border-color refinement + Gaussian edge feather) -> RGBA pipe -> VP9 yuva420p.
      - `luma_vfx`: Keep bright FX/lasers/explosions/logos, make dark background transparent
        via FFmpeg `colorkey=black` / luminance alpha.
      - `chroma_key`: FFmpeg `colorkey` against `key_color` (e.g. `0x00FF00` green or `0x0000FF` blue).
    Returns `(dst_webm, frame_count)`.
    """
    if not src_mp4.is_file():
        raise FileNotFoundError(f"Source clip not found: {src_mp4}")

    dst_webm.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_webm.with_suffix(".layer.tmp.webm")
    ffmpeg = find_ffmpeg()
    clean_mode = (mode or "subject_matte").strip().lower()

    # Fast FFmpeg filter modes: luma_vfx and chroma_key
    if clean_mode in ("luma_vfx", "chroma_key"):
        trim_f = f"trim=start_frame={max(0, int(in_frame))}"
        if out_frame is not None and out_frame > in_frame:
            trim_f += f":end_frame={int(out_frame)}"
        trim_f += f",setpts=N/({float(fps):.4f}*TB)"

        sim = max(0.02, min(0.85, float(threshold)))
        blend = max(0.01, min(0.4, float(feather_px) * 0.025))
        if clean_mode == "luma_vfx":
            key_vf = f"format=rgba,colorkey=0x000000:{sim:.3f}:{blend:.3f},format=yuva420p"
        else:
            raw_hex = str(key_color or "00FF00").strip().lstrip("#")
            if raw_hex.lower().startswith("0x"):
                raw_hex = raw_hex[2:]
            kc = f"0x{raw_hex}" if len(raw_hex) == 6 and all(c in "0123456789abcdefABCDEF" for c in raw_hex) else "0x00FF00"

            # Auto-sample actual corner backdrop color when using standard green/blue key_color,
            # since AI video models (e.g. LTX/WAN) often render #19B713 instead of pure #00FF00.
            despill_type: Optional[str] = None
            req_r = int(kc[2:4], 16)
            req_g = int(kc[4:6], 16)
            req_b = int(kc[6:8], 16)
            want_green = req_g > req_r + 40 and req_g > req_b + 40
            want_blue = req_b > req_r + 40 and req_b > req_g + 40
            if want_green or want_blue:
                despill_type = "green" if want_green else "blue"
                try:
                    _cap = cv2.VideoCapture(str(src_mp4))
                    if _cap.isOpened():
                        if in_frame > 0:
                            _cap.set(cv2.CAP_PROP_POS_FRAMES, int(in_frame))
                        _ok, _bgr = _cap.read()
                        _cap.release()
                        if _ok and _bgr is not None and _bgr.shape[0] >= 40 and _bgr.shape[1] >= 40:
                            _corners = np.concatenate([
                                _bgr[:20, :20].reshape(-1, 3),
                                _bgr[:20, -20:].reshape(-1, 3),
                                _bgr[-20:, :20].reshape(-1, 3),
                                _bgr[-20:, -20:].reshape(-1, 3),
                            ])
                            _med = np.median(_corners, axis=0).astype(int)
                            _sr, _sg, _sb = int(_med[2]), int(_med[1]), int(_med[0])
                            if want_green and (_sg > _sr + 25 and _sg > _sb + 25):
                                kc = f"0x{_sr:02X}{_sg:02X}{_sb:02X}"
                            elif want_blue and (_sb > _sr + 25 and _sb > _sg + 25):
                                kc = f"0x{_sr:02X}{_sg:02X}{_sb:02X}"
                except Exception:
                    pass

            # YUV chromakey ignores brightness/shadow shading; despill cleans edge green/blue halo
            ck_sim = max(0.05, min(0.45, float(threshold) * 0.72))
            ck_blend = max(0.02, min(0.25, float(feather_px) * 0.02))
            despill_f = f",despill=type={despill_type}:mix=0.45:expand=0.15" if despill_type else ""
            key_vf = f"format=rgba,chromakey={kc}:{ck_sim:.3f}:{ck_blend:.3f}{despill_f},format=yuva420p"

        vf = f"{trim_f},{key_vf}"
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src_mp4),
            "-vf", vf,
            "-r", f"{float(fps):.4f}",
            "-an",
            "-c:v", "libvpx-vp9",
            "-pix_fmt", "yuva420p",
            "-auto-alt-ref", "0",
            "-b:v", "0", "-crf", "28",
            "-deadline", "realtime", "-cpu-used", "6",
            str(tmp),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not tmp.is_file():
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg alpha extraction ({clean_mode}) failed: {proc.stderr[:240]}")
        tmp.replace(dst_webm)
        est_frames = max(1, (int(out_frame) - int(in_frame)) if (out_frame and out_frame > in_frame) else int(round(fps * 2)))
        return dst_webm, est_frames

    # Subject Matte mode: OpenCV GrabCut foreground isolation -> RGBA stream -> VP9 yuva420p
    cap = cv2.VideoCapture(str(src_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for matte extraction: {src_mp4}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    start_f = max(0, int(in_frame))
    end_f = min(total_src, int(out_frame)) if (out_frame and out_frame > start_f and total_src > 0) else (total_src or 120)

    # Cap working matte resolution to 720p max for fast CPU GrabCut, output stays crisp
    scale = min(1.0, 540.0 / float(max(1, h)))
    mw = max(64, int(round(w * scale)) // 2 * 2)
    mh = max(64, int(round(h * scale)) // 2 * 2)

    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgba", "-s", f"{mw}x{mh}", "-r", f"{float(fps):.4f}",
        "-i", "-",
        "-an",
        "-c:v", "libvpx-vp9",
        "-pix_fmt", "yuva420p",
        "-auto-alt-ref", "0",
        "-b:v", "0", "-crf", "28",
        "-deadline", "realtime", "-cpu-used", "6",
        str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    written = 0
    try:
        assert proc.stdin is not None
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        gc_mask: Optional[np.ndarray] = None
        rect = (int(mw * 0.12), int(mh * 0.08), int(mw * 0.76), int(mh * 0.84))
        blur_k = max(1, int(feather_px) * 2 + 1)

        if start_f > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

        idx = start_f
        while idx < end_f:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            small_bgr = cv2.resize(bgr, (mw, mh), interpolation=cv2.INTER_AREA) if (mw != w or mh != h) else bgr
            # Run GrabCut on frame 0 (3 iters), then fast 1-iter temporal refinement every 4th frame
            if gc_mask is None:
                gc_mask = np.zeros((mh, mw), np.uint8)
                cv2.grabCut(small_bgr, gc_mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
            elif (written % 4) == 0:
                cv2.grabCut(small_bgr, gc_mask, None, bgd_model, fgd_model, 1, cv2.GC_INIT_WITH_MASK)

            fg_bin = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            if blur_k >= 3:
                alpha = cv2.GaussianBlur(fg_bin, (blur_k, blur_k), 0)
            else:
                alpha = fg_bin

            rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
            rgba = np.dstack([rgb, alpha])
            proc.stdin.write(rgba.tobytes())
            written += 1
            idx += 1

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0 or not tmp.is_file() or written == 0:
            raise RuntimeError(f"VP9 alpha encode failed (rc={ret}, frames={written}): {stderr_out[:200]}")
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        tmp.unlink(missing_ok=True)
        raise
    finally:
        cap.release()

    tmp.replace(dst_webm)
    return dst_webm, written


def apply_matte_video_to_webm(
    src_mp4: Path,
    matte_mp4: Path,
    dst_webm: Path,
    *,
    in_frame: int = 0,
    out_frame: Optional[int] = None,
    fps: float = 16.0,
    feather_px: int = 2,
) -> Tuple[Path, int]:
    """
    Combine original crisp RGB `src_mp4` with a grayscale alpha matte video `matte_mp4`
    (e.g. from native ComfyUI SAM3_VideoTrack) into a transparent WebM VP9 Alpha (`yuva420p`) clip.
    """
    if not src_mp4.is_file():
        raise FileNotFoundError(f"Source clip not found: {src_mp4}")
    if not matte_mp4.is_file():
        raise FileNotFoundError(f"Matte video not found: {matte_mp4}")

    dst_webm.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_webm.with_suffix(".sam3.tmp.webm")
    ffmpeg = find_ffmpeg()

    trim_f = f"trim=start_frame={max(0, int(in_frame))}"
    if out_frame is not None and out_frame > in_frame:
        trim_f += f":end_frame={int(out_frame)}"
    trim_f += f",setpts=N/({float(fps):.4f}*TB)"

    blur_f = f",boxblur={min(8, max(1, int(feather_px)))}:1" if int(feather_px) > 0 else ""
    fc = (
        f"[0:v]{trim_f},format=rgba[rgb];"
        f"[1:v]{trim_f},format=gray{blur_f}[m0];"
        f"[m0][rgb]scale2ref[m][rgb2];"
        f"[rgb2][m]alphamerge,format=yuva420p[out]"
    )
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src_mp4),
        "-i", str(matte_mp4),
        "-filter_complex", fc,
        "-map", "[out]",
        "-r", f"{float(fps):.4f}",
        "-an",
        "-c:v", "libvpx-vp9",
        "-pix_fmt", "yuva420p",
        "-auto-alt-ref", "0",
        "-b:v", "0", "-crf", "26",
        "-deadline", "realtime", "-cpu-used", "6",
        str(tmp),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not tmp.is_file():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg SAM3 alphamerge failed: {proc.stderr[:260]}")
    tmp.replace(dst_webm)

    cap = cv2.VideoCapture(str(src_mp4))
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if cap.isOpened() else 0
    cap.release()
    est_frames = max(
        1,
        (int(out_frame) - int(in_frame))
        if (out_frame and out_frame > in_frame)
        else (total_src - int(in_frame) if total_src > int(in_frame) else int(round(fps * 2))),
    )
    return dst_webm, est_frames
