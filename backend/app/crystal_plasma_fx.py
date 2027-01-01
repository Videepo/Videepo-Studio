"""
Reusable Crystalline Electric Plasma FX module for Videepo.

Animates translucent blue-violet Plasma crystal spires with:
  1) Flowing dual-octave internal cyan-magenta plasma currents
  2) Crackling electric lightning filaments traveling along the crystal's real fracture veins
  3) Subtle volatile core luminosity pulse & soft optical bloom

Strictly masked to large Plasma crystal regions (>= min_area_px) cross-verified against
the source frame so character optics (e.g. a hero character's blue eyes) and fur/armor are
never touched. Reusable across glowing crystal cavern scenes.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from . import media


def _make_tileable_noise(h: int, w: int, scale: int, seed: int) -> np.ndarray:
    """Generate smooth tileable 2D value noise in [0, 1] at (h, w)."""
    rng = np.random.default_rng(seed)
    gh = max(4, h // scale)
    gw = max(4, w // scale)
    base = rng.random((gh, gw), dtype=np.float32)
    # Pad wrap-around before cubic upsampling so scrolling is 100% seamless
    pad = 2
    wrapped = np.pad(base, ((pad, pad), (pad, pad)), mode="wrap")
    up = cv2.resize(wrapped, ((gw + 2 * pad) * scale, (gh + 2 * pad) * scale), interpolation=cv2.INTER_CUBIC)
    crop = up[pad * scale : pad * scale + h, pad * scale : pad * scale + w]
    if crop.shape != (h, w):
        crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
    mn, mx = float(crop.min()), float(crop.max())
    return (crop - mn) / max(1e-5, mx - mn)


def detect_crystal_spire_mask(
    gen_bgr: np.ndarray,
    src_bgr: Optional[np.ndarray] = None,
    *,
    min_area_px: int = 1200,
) -> np.ndarray:
    """
    Detect glowing translucent blue-violet / magenta Plasma crystal spires.
    Uses connected-component area filtering (>= min_area_px) and optional source-frame
    cross-confirmation so small character details (e.g. glowing blue eyes, armor rim-light)
    are completely excluded.
    """
    H, W = gen_bgr.shape[:2]
    hsv_g = cv2.cvtColor(gen_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    fg = gen_bgr.astype(np.float32)
    b, g, r = fg[..., 0], fg[..., 1], fg[..., 2]

    # Blue-violet to magenta-cyan glowing crystal signature in generated frame
    # OpenCV HSV hue: cyan~90, blue~115, violet~135, magenta~155
    h_ok = (hsv_g[..., 0] >= 94.0) & (hsv_g[..., 0] <= 168.0)
    s_ok = hsv_g[..., 1] >= 48.0
    v_ok = hsv_g[..., 2] >= 75.0
    blue_dom = (b >= 115.0) & ((b - np.minimum(r, g)) >= 22.0)
    raw = (h_ok & s_ok & v_ok & blue_dom).astype(np.uint8)

    # Exclude clear twilight sky (smooth low-texture blue background with low saturation/contrast)
    # Plasma crystals have bright violet/cyan luminosity (V >= 115 or magenta tint R > G * 0.72)
    crystal_lum = (hsv_g[..., 2] >= 122.0) | ((r >= g * 0.78) & (hsv_g[..., 2] >= 85.0))
    raw = (raw & crystal_lum.astype(np.uint8))

    if src_bgr is not None:
        if src_bgr.shape[:2] != (H, W):
            src_bgr = cv2.resize(src_bgr, (W, H), interpolation=cv2.INTER_LINEAR)
        hsv_s = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        fs = src_bgr.astype(np.float32)
        # In stylized source animation, plasma crystals are bright lavender/violet-blue (R >= 95, B >= 140, H in 105..165)
        src_crys = (
            (hsv_s[..., 0] >= 102.0)
            & (hsv_s[..., 0] <= 165.0)
            & (fs[..., 0] >= 130.0)
            & (fs[..., 2] >= 85.0)
            & (hsv_s[..., 2] >= 120.0)
        ).astype(np.uint8)
        # Dilate source crystal slightly to accommodate subtle camera/restyle edge alignment
        k_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        src_crys_d = cv2.dilate(src_crys, k_s)
        raw = raw & src_crys_d

    # Morphological cleanup + connected component area filter (drops tiny eyes / specular specks!)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    cleaned = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k_open)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)

    num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    keep = np.zeros((H, W), dtype=np.float32)
    for li in range(1, num_lbl):
        if stats[li, cv2.CC_STAT_AREA] >= min_area_px:
            keep[lbls == li] = 1.0

    # Erode inward slightly so electric energy stays STRICTLY inside the crystal confines (zero edge bleed)
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    keep_in = cv2.erode(keep, k_erode)
    return cv2.GaussianBlur(keep_in, (9, 9), 2.5)


def apply_crystal_plasma_fx(
    gen_video_path: Path,
    out_video_path: Path,
    *,
    src_video_path: Optional[Path] = None,
    intensity: float = 1.0,
    seed: int = 42,
    min_area_px: int = 1200,
) -> Dict[str, object]:
    """
    Apply animated electric plasma & crackling vein arcs inside Plasma crystals
    across every frame of `gen_video_path`, preserving exact FPS, resolution, and audio.
    """
    cap_g = cv2.VideoCapture(str(gen_video_path))
    fps = cap_g.get(cv2.CAP_PROP_FPS) or 16.0
    W = int(cap_g.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap_g.get(cv2.CAP_PROP_FRAME_HEIGHT))
    g_frames = []
    while True:
        ok, fr = cap_g.read()
        if not ok:
            break
        g_frames.append(fr)
    cap_g.release()
    n = len(g_frames)
    if n == 0:
        raise RuntimeError(f"No frames read from {gen_video_path}")

    s_frames = []
    if src_video_path and Path(src_video_path).is_file():
        cap_s = cv2.VideoCapture(str(src_video_path))
        while len(s_frames) < n:
            ok, fr = cap_s.read()
            if not ok:
                break
            if fr.shape[:2] != (H, W):
                fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_LINEAR)
            s_frames.append(fr)
        cap_s.release()

    # Pre-build seamless multi-octave plasma & lightning modulation fields
    plasma_a = _make_tileable_noise(H, W, scale=48, seed=seed)
    plasma_b = _make_tileable_noise(H, W, scale=24, seed=seed + 17)
    crack_a = _make_tileable_noise(H, W, scale=14, seed=seed + 31)
    crack_b = _make_tileable_noise(H, W, scale=9, seed=seed + 53)

    # Rich Plasma crystal palette (BGR)
    CYAN_BGR = np.array([255.0, 232.0, 88.0], dtype=np.float32)
    MAGENTA_BGR = np.array([248.0, 72.0, 228.0], dtype=np.float32)
    ARC_WHITE_BGR = np.array([255.0, 245.0, 215.0], dtype=np.float32)

    out_frames = []
    crystal_px_avg = 0.0

    for i in range(n):
        fr = g_frames[i]
        s_fr = s_frames[i] if i < len(s_frames) else None
        mask = detect_crystal_spire_mask(fr, s_fr, min_area_px=min_area_px)
        crystal_px_avg += float((mask > 0.25).sum()) / max(1, n)

        if mask.max() < 0.05:
            out_frames.append(fr)
            continue

        # Time-evolving coordinates: SLOW, hypnotic diagonal drift strictly inside the crystal
        t_sec = i / max(1.0, fps)
        pa = np.roll(np.roll(plasma_a, int(-i * 2), axis=0), int(-i * 1), axis=1)
        pb = np.roll(np.roll(plasma_b, int(-i * 3), axis=0), int(i * 2), axis=1)
        swirl = np.clip(0.55 * pa + 0.45 * pb, 0.0, 1.0)
        ribbon = np.clip(1.0 - np.abs(2.0 * swirl - 1.0), 0.0, 1.0) ** 3.0

        # Layer 2: Slow, dim electric filaments creeping along the crystal's REAL internal fracture veins
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        veins = np.clip(np.sqrt(gx * gx + gy * gy) * 1.9, 0.0, 1.0)
        ca = np.roll(np.roll(crack_a, int(-i * 4), axis=0), int(-i * 2), axis=1)
        cb = np.roll(np.roll(crack_b, int(i * 3), axis=0), int(-i * 4), axis=1)
        spark_wave = np.clip(1.0 - np.abs(2.0 * (0.5 * ca + 0.5 * cb) - 1.0), 0.0, 1.0) ** 4.8
        arcs = np.clip(veins * spark_wave * 2.0 + (spark_wave ** 2.4) * 0.20, 0.0, 1.0)

        # Layer 3: Gentle slow breathing pulse (±4%)
        pulse = 1.0 + 0.04 * np.sin(t_sec * 3.2) + 0.02 * np.sin(t_sec * 6.7 + 1.1)

        # Dim, rich cyan-violet internal energy palette
        mix_c = pb[..., None]
        plasma_col = CYAN_BGR[None, None, :] * mix_c + MAGENTA_BGR[None, None, :] * (1.0 - mix_c)

        base_f = fr.astype(np.float32)
        m3 = mask[..., None] * float(intensity)

        # Subtle dim internal glow — preserves deep crystal shading without washing out to white
        plasma_add = plasma_col * (ribbon[..., None] * 0.14 * pulse) * m3
        arc_add = (CYAN_BGR[None, None, :] * 0.65 + ARC_WHITE_BGR[None, None, :] * 0.35) * (arcs[..., None] * 0.26) * m3
        bloom = cv2.GaussianBlur(arc_add + plasma_add * 0.3, (0, 0), 4.5) * 0.18 * m3

        added = plasma_add + arc_add + bloom
        comp = base_f + added * (1.0 - np.clip(base_f / 260.0, 0.0, 0.90))

        out_frames.append(np.clip(comp, 0, 255).astype(np.uint8))

    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_raw = out_video_path.with_suffix(".crystal_raw.mp4")
    vw = cv2.VideoWriter(str(tmp_raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for fr in out_frames:
        vw.write(fr)
    vw.release()

    ffmpeg = media.find_ffmpeg()
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(tmp_raw),
            "-i",
            str(gen_video_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-shortest",
            str(out_video_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    tmp_raw.unlink(missing_ok=True)
    return {
        "output_path": str(out_video_path),
        "frames": n,
        "avg_crystal_px": round(crystal_px_avg, 1),
    }
