#!/usr/bin/env python3
"""Local utilities for cinematic-restyle. Python 3.10+. Invoke with --help.

Run in an isolated job directory. All input paths must be trusted local files.
Media data stays on disk. Commands emit JSON. No model, API or network required.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from fractions import Fraction
from pathlib import Path

VERSION = "1.0"
COLOR = ("color_space", "color_primaries", "color_transfer", "color_range")


def resolve_binary(name: str) -> str:
    """Resolve ffmpeg or ffprobe across PATH, env overrides, imageio-ffmpeg, and local tool installs."""
    env_key = "FFMPEG_BIN" if name == "ffmpeg" else "FFPROBE_BIN"
    env_val = os.environ.get(env_key)
    if env_val and Path(env_val).is_file():
        return env_val

    found = shutil.which(name)
    if found:
        return found

    exe_suffix = ".exe" if os.name == "nt" else ""
    candidates: list[Path] = []

    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            for pattern in (
                os.path.join(local_app, "Programs", "ffmpeg*", "bin", f"{name}.exe"),
                os.path.join(local_app, "Microsoft", "WinGet", "Packages", "*ffmpeg*", "*", "bin", f"{name}.exe"),
                os.path.join(local_app, "*", "tools", "ffmpeg*", "bin", f"{name}.exe"),
            ):
                candidates.extend(Path(p) for p in sorted(glob.glob(pattern), reverse=True))
        for fixed in (
            Path(f"C:/ffmpeg/bin/{name}.exe"),
            Path(f"C:/Program Files/ffmpeg/bin/{name}.exe"),
        ):
            candidates.append(fixed)

    if name == "ffmpeg":
        try:
            import imageio_ffmpeg  # type: ignore

            img_ff = Path(imageio_ffmpeg.get_ffmpeg_exe())
            if img_ff.is_file():
                candidates.append(img_ff)
        except Exception:
            pass
    elif name == "ffprobe":
        # Check sibling of resolved ffmpeg if available
        ff = shutil.which("ffmpeg") or os.environ.get("FFMPEG_BIN")
        if ff:
            sib = Path(ff).parent / f"ffprobe{exe_suffix}"
            if sib.is_file():
                candidates.insert(0, sib)

    for cand in candidates:
        if cand.is_file():
            return str(cand)

    return name


def run(*args):
    cmd = [str(s) for s in args]
    if cmd and cmd[0] in ("ffmpeg", "ffprobe"):
        cmd[0] = resolve_binary(cmd[0])
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
    )
    if result.returncode or result.stderr.strip():
        raise ValueError(
            result.stderr.decode(errors="replace")[-1200:]
            or f"{args[0]} exited with code {result.returncode}"
        )
    return result.stdout


def file_path(path):
    p = Path(path).expanduser().resolve(strict=True)
    if not p.is_file():
        raise ValueError(f"Expected a regular file at {p}")
    return p


def fresh(path):
    p = Path(path).expanduser().absolute()
    if p.exists() or p.is_symlink():
        raise FileExistsError(f"Choose a new destination for {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def publish(tmp, dest):
    # Refuse a race with a concurrent worker.
    # On Windows, files created inside tempfile.TemporaryDirectory() carry a 0o700 ACL
    # owned only by the sandbox account; hard-linking preserves that restrictive ACL and
    # blocks the parent process. Creating `dest` with O_CREAT|O_EXCL inherits `dest.parent`
    # ACLs cleanly while remaining atomic against concurrent races.
    dest_path = Path(dest)
    if os.name == "nt":
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        fd = os.open(str(dest_path), flags, 0o666)
        try:
            with os.fdopen(fd, "wb") as dst_f, Path(tmp).open("rb") as src_f:
                shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)
        except Exception:
            dest_path.unlink(missing_ok=True)
            raise
        return
    try:
        os.link(tmp, dest)
    except OSError:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        fd = os.open(str(dest_path), flags, 0o666)
        try:
            with os.fdopen(fd, "wb") as dst_f, Path(tmp).open("rb") as src_f:
                shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)
        except Exception:
            dest_path.unlink(missing_ok=True)
            raise


def ratio(value):
    if value in (None, "N/A", "", "0:1", "0/0"):
        return None
    return Fraction(str(value).replace(":", "/"))


def media(path):
    p = file_path(path)
    head = json.loads(run("ffprobe", "-v", "error", "-show_streams", "-of", "json", p))
    streams = head["streams"]
    video = [v for v in streams if v["codec_type"] == "video"]
    if len(video) != 1 or video[0].get("disposition", {}).get("attached_pic"):
        raise ValueError("Choose an input with one video stream and no attached picture.")
    v = video[0]
    rows = json.loads(
        run(
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pts,duration,pkt_duration:frame_side_data=",
            "-of",
            "json",
            p,
        )
    )["frames"]
    if not rows or any("pts" not in r for r in rows):
        raise ValueError("Missing decoded frames or explicit presentation timestamps.")
    tb = ratio(v["time_base"])
    pts = [int(r["pts"]) for r in rows]
    if any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError("Non-increasing PTS. Inspect the source timeline manually.")
    start = int(v.get("start_pts", pts[0]))
    length = v.get("duration_ts")
    durations = []
    derived = 0
    for i, r in enumerate(rows):
        dt = int(r.get("duration", r.get("pkt_duration", 0)))
        if dt <= 0:
            derived += 1
            if i + 1 < len(pts):
                dt = pts[i + 1] - pts[i]
            elif length is not None:
                dt = start + int(length) - pts[i]
            if dt <= 0:
                raise ValueError("Unknown final frame duration. Use a timestamp-aware decoder.")
        durations.append(dt)
    span = pts[-1] + durations[-1] - pts[0]
    uniform = len(set(durations)) == 1 and all(
        b - a == durations[0] for a, b in zip(pts, pts[1:])
    )
    matrix = [
        d.get("displaymatrix", "").strip()
        for d in v.get("side_data_list", [])
        if d.get("side_data_type") == "Display Matrix"
    ]
    audio = [a for a in streams if a["codec_type"] == "audio"]

    def audio_start(a):
        a_pts = a.get("start_pts")
        return str(int(a_pts) * ratio(a["time_base"])) if a_pts is not None else None

    info = dict(
        width=v["width"],
        height=v["height"],
        frames=len(pts),
        coded_size=[v.get("coded_width"), v.get("coded_height")],
        codec=v.get("codec_name"),
        audio_starts=[audio_start(t) for t in audio],
        rate=str(ratio(v.get("avg_frame_rate")) or "unknown"),
        cfr=uniform,
        time_base=str(tb),
        first_pts=pts[0],
        span_ticks=span,
        duration_seconds=str(span * tb),
        duration_decimal=float(span * tb),
        durations_inferred=derived,
        stream_start=str(start * tb),
        stream_duration=str(int(length) * tb) if length is not None else None,
        sar=str(ratio(v.get("sample_aspect_ratio")) or "unknown"),
        dar=str(ratio(v.get("display_aspect_ratio")) or "unknown"),
        display_matrix=matrix,
        field_order=v.get("field_order", "unknown"),
        pixel_format=v.get("pix_fmt"),
        color={k: v.get(k) for k in COLOR},
        audio_streams=len(audio),
        extra_streams=len(streams) - 1 - len(audio),
    )
    return info, pts, durations


def probe(path, timeline=False, digest=False):
    info, pts, durations = media(path)
    if timeline:
        info.update(pts=pts, duration_ticks=durations)
    if digest:
        h = hashlib.sha256()
        with file_path(path).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        info["sha256"] = h.hexdigest()
    return info


def audio_packets(path):
    # Check payload and timestamps of every copied audio packet by stream.
    raw = json.loads(
        run(
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_data_hash",
            "sha256",
            "-show_entries",
            "stream=index,time_base,codec_name,sample_rate,channels:"
            "packet=stream_index,pts,duration,data_hash",
            "-of",
            "json",
            file_path(path),
        )
    )
    streams = {s["index"]: s for s in raw["streams"]}
    hashes = {idx: hashlib.sha256() for idx in streams}
    seen = set()
    for p in raw.get("packets", []):
        idx = p["stream_index"]
        t = ratio(streams[idx]["time_base"])
        facts = (str(int(p["pts"]) * t), str(int(p["duration"]) * t), p["data_hash"])
        hashes[idx].update(json.dumps(facts).encode())
        seen.add(idx)
    if seen != set(streams):
        raise ValueError("Could not verify the audio packets.")
    return [
        (s["codec_name"], s["sample_rate"], s["channels"], hashes[idx].hexdigest())
        for idx, s in streams.items()
    ]


def verify(source, output):
    a, ap, ad = media(source)
    b, bp, bd = media(output)
    fields = (
        "width",
        "height",
        "frames",
        "rate",
        "sar",
        "dar",
        "display_matrix",
        "stream_start",
        "stream_duration",
        "audio_streams",
        "color",
        "field_order",
        "pixel_format",
        "audio_starts",
    )
    issues = {k: [a[k], b[k]] for k in fields if a[k] != b[k]}
    unknown = [k for k in ("sar", "dar", "rate") if "unknown" in (a[k], b[k])]
    if unknown:
        issues["unknown_measurements"] = unknown
    ta, tb = ratio(a["time_base"]), ratio(b["time_base"])
    bad = [
        i
        for i, (p, q, d, e) in enumerate(zip(ap, bp, ad, bd))
        if p * ta != q * tb or d * ta != e * tb
    ]
    if bad:
        issues["timing_mismatch_at"] = bad[:20]
    if a["audio_streams"] and a["audio_streams"] == b["audio_streams"]:
        if audio_packets(source) != audio_packets(output):
            issues["audio"] = "Audio packet data or timing differs."
    if a["extra_streams"] or b["extra_streams"]:
        issues["extra_streams"] = "Verify subtitle, data and other tracks separately."
    run(
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-i",
        file_path(output),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-f",
        "null",
        "-",
    )
    return dict(
        ok=not issues,
        issues=issues,
        output=b,
        source_durations_inferred=a["durations_inferred"],
        frames_compared=min(len(ap), len(bp)),
        visual_review_required=True,
    )


def require_sdr709(a):
    if (
        a["field_order"] != "progressive"
        or a["display_matrix"]
        or a["pixel_format"] != "yuv420p"
        or a["extra_streams"]
        or any(a["color"][k] != "bt709" for k in COLOR[:3])
        or a["color"]["color_range"] != "tv"
    ):
        raise ValueError(
            "This preset needs progressive, unrotated, limited-range BT.709 yuv420p "
            "and only video/audio tracks. Use a color-managed custom path for other media."
        )


def extract(source, folder):
    info = probe(source, True)
    require_sdr709(info)
    dest = fresh(folder)
    dest.mkdir()
    run(
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-n",
        "-noautorotate",
        "-i",
        file_path(source),
        "-map",
        "0:v:0",
        "-vf",
        "scale=in_color_matrix=bt709:in_range=tv:out_range=full,format=rgb24",
        "-fps_mode",
        "passthrough",
        "-start_number",
        "0",
        dest / "%06d.png",
    )
    if len(list(dest.glob("*.png"))) != info["frames"]:
        raise ValueError("Frame extraction count mismatch. Use a fresh job directory for retry.")
    (dest / "timeline.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return dict(frames=info["frames"], folder=str(dest), timeline=str(dest / "timeline.json"))


def encode(source, folder, output):
    a = probe(source, True)
    require_sdr709(a)
    dest = fresh(output)
    if dest.suffix.lower() != ".mp4":
        raise ValueError("The preset outputs a new .mp4 file.")
    rate = ratio(a["rate"])
    tb = ratio(a["time_base"])
    if (
        not a["cfr"]
        or a["first_pts"] != 0
        or a["stream_start"] != "0"
        or rate * tb * a["duration_ticks"][0] != 1
        or a["sar"] == "unknown"
    ):
        raise ValueError("Use a timestamp-aware writer for VFR, offsets or uncertain timing.")
    sar = ratio(a["sar"])
    if max(sar.numerator, sar.denominator, tb.denominator) > 2147483647:
        raise ValueError("Rational value exceeds preset limits.")
    frames = Path(folder).resolve(strict=True)
    if not frames.is_dir() or len(list(frames.glob("*.png"))) != a["frames"]:
        raise ValueError("Folder must contain exactly one PNG per decoded input frame.")
    for i in range(a["frames"]):
        with file_path(frames / f"{i:06d}.png").open("rb") as f:
            h = f.read(26)
        if (
            h[:8] != b"\x89PNG\r\n\x1a\n"
            or h[24:26] != b"\x08\x02"
            or int.from_bytes(h[16:20], "big") != a["width"]
            or int.from_bytes(h[20:24], "big") != a["height"]
        ):
            raise ValueError(f"Expected an original-size RGB8 PNG at frame {i}.")
    filters = (
        "scale=in_range=full:out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd,"
        f"format=yuv420p,setsar=sar={sar.numerator}/{sar.denominator}:max=2147483647,"
        "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709"
    )
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        tmp = Path(td) / "render.mp4"
        run(
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-n",
            "-framerate",
            rate,
            "-start_number",
            "0",
            "-i",
            frames / "%06d.png",
            "-i",
            file_path(source),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-vf",
            filters,
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-tune",
            "grain",
            "-crf",
            "11",
            "-c:a",
            "copy",
            "-video_track_timescale",
            tb.denominator,
            "-movie_timescale",
            tb.denominator,
            "-movflags",
            "+faststart",
            tmp,
        )
        check = verify(source, tmp)
        if check["ok"]:
            publish(tmp, dest)
            check["file"] = str(dest)
        return check


def project_material(
    source,
    matte,
    atlas,
    atlas_matte,
    source_xy,
    atlas_xy,
    strength=0.92,
    source_transfer="srgb",
    background=None,
    source_detail_weight=0.20,
):
    """Return uint8 RGB with original geometry, shading and new surface detail.

    Input images are straight RGB uint8. Mattes are uint8 (0..255) or bool.
    Supply paired N×2 pixel-center coordinates in (x,y) order, origin top left.
    Use an unchanging texture, tracked landmarks and a fresh visible matte per
    frame. Split surfaces at occlusions. Supply zero coverage before entry.
    An optional background is RGB uint8 in the source transfer function.
    Supply a clean foreground layer when using a replacement background.
    `source_detail_weight` in [0, 1] controls how much high-frequency source
    luminance bleeds through (lower values ~0.15-0.25 preserve FLUX.2 micro-detail
    and speculars while keeping broad source illumination and cast shadows).
    This is a 2D inverse mapping. Use camera-projected 3D landmarks for turns.
    """
    import cv2 as cv
    import numpy as np
    from scipy.interpolate import RBFInterpolator

    if source_transfer not in ("srgb", "bt709"):
        raise ValueError("Choose srgb or bt709. Convert the atlas to sRGB first.")

    def coverage(img, mask):
        if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("Expected H×W×3 uint8 RGB")
        if mask.dtype not in (np.uint8, np.bool_) or mask.shape != img.shape[:2]:
            raise ValueError("Expected matching uint8 or bool matte")
        if min(mask.shape) < 2 or max(mask.shape) >= 32767:
            raise ValueError("Use patches of 2..32766 pixels along each axis")
        return mask.astype(np.float32) / (255 if mask.dtype == np.uint8 else 1)

    def linear(img, transfer="srgb"):
        x = img.astype(np.float32) / 255
        if transfer == "bt709":
            return np.where(x < 0.081, x / 4.5, ((x + 0.099) / 1.099) ** (1 / 0.45))
        return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

    def luminance(img):
        return img @ np.float32([0.2126, 0.7152, 0.0722])

    if not 0 <= strength <= 1:
        raise ValueError("Strength must be in [0,1]")
    sdw = float(source_detail_weight)
    if not 0 <= sdw <= 1:
        raise ValueError("source_detail_weight must be in [0,1]")
    alpha = coverage(source, matte)
    if background is not None:
        if background.dtype != np.uint8 or background.shape != source.shape:
            raise ValueError("Expected an RGB8 background matching the source dimensions.")
        output = background.copy()
    else:
        output = source.copy()
    if not alpha.any() or (strength == 0 and background is None):
        return output
    valid = coverage(atlas, atlas_matte)
    p, q = (np.asarray(x, dtype=np.float64) for x in (source_xy, atlas_xy))
    if p.ndim != 2 or p.shape[1] != 2 or p.shape != q.shape or len(p) < 3:
        raise ValueError("Need at least three paired (x,y) points")
    for points in (p, q):
        if not np.isfinite(points).all() or len(np.unique(points, axis=0)) != len(p):
            raise ValueError("Control points must be finite and distinct")
        if np.linalg.matrix_rank(points - points.mean(0)) != 2:
            raise ValueError("Choose non-collinear landmarks across the entire patch")

    # Sample an inverse thin-plate spline on a regular mesh in frame space.
    x, y, w, h = cv.boundingRect((alpha > 0).astype(np.uint8))
    rect = np.s_[max(y - 4, 0) : y + h + 4, max(x - 4, 0) : x + w + 4]
    a = alpha[rect]
    h, w = a.shape
    step = 4 if min(h, w) >= 64 else 1
    sy, sx = np.mgrid[: h + step : step, : w + step : step]
    grid = np.column_stack((sx.ravel() + rect[1].start, sy.ravel() + rect[0].start))
    size = np.ptp(p, axis=0).max()
    inverse = RBFInterpolator(p / size, q, kernel="thin_plate_spline", smoothing=0.0001)
    mesh = inverse(grid / size).astype(np.float32).reshape(*sx.shape, 2)
    yy, xx = np.mgrid[:h, :w].astype(np.float32) / step
    uv = cv.remap(mesh, xx, yy, cv.INTER_LINEAR)
    dy, dx = np.gradient(uv, axis=(0, 1))
    area = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
    if not np.isfinite(uv).all() or np.any(area[a > 0] <= 0):
        raise ValueError("Folded or mirrored projection. Repair anchors or split the patch")

    # Integrate the projected footprint. Premultiplication excludes key colors.
    tex = np.dstack((linear(atlas) * valid[..., None], valid))
    sampled = np.zeros((h, w, 4), dtype=np.float32)
    for u, v in ((0.36, 0.16), (-0.16, 0.36), (-0.36, -0.16), (0.16, -0.36)):
        sampled += cv.remap(tex, uv + dx * u + dy * v, None, cv.INTER_LINEAR) * 0.25
    confidence = sampled[..., 3]
    if np.sum(a * confidence) < 0.70 * np.sum(a):
        raise ValueError("Less than 70% weighted atlas coverage. Check registration and cutouts")
    material = sampled[..., :3] / np.maximum(confidence[..., None], 1e-5)

    # Use broad source illumination, preserve cast shadows and transfer fine relief.
    # Filter with normalized coverage so the background never lights a cutout.
    base = linear(source[rect], source_transfer)
    weight = a * confidence
    sigma = 4.0

    def blur(plane):
        return cv.GaussianBlur(plane, (0, 0), sigma)

    norm = np.maximum(blur(weight), 1e-5)
    source_y, tex_y = luminance(base), luminance(material)
    incident = blur(source_y * weight) / norm
    diffuse = blur(tex_y * weight) / norm
    light = sdw * source_y + (1.0 - sdw) * incident
    gain = np.clip(((light + 0.003) / (diffuse + 0.003)) ** 0.72, 0.1, 3.0)
    shaded = material * gain[..., None]
    # Narrow highlight shoulder, roll off overbright channels together.
    peak = shaded.max(axis=2)
    shoulder = 0.82 + 0.18 * np.tanh((peak - 0.82) / 0.18)
    shaded *= np.where(peak > 0.82, shoulder / np.maximum(peak, 1e-5), 1)[..., None]
    fg = base + (float(strength) * confidence)[..., None] * (shaded - base)
    under = base if background is None else linear(background[rect], source_transfer)
    rgb = under + a[..., None] * (fg - under)
    rgb = np.clip(rgb, 0, 1)
    srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    if source_transfer == "bt709":
        srgb = np.where(rgb < 0.018, 4.5 * rgb, 1.099 * rgb**0.45 - 0.099)
    changed = weight > 0 if background is None else a > 0
    output[rect][changed] = np.rint(srgb[changed] * 255).astype(np.uint8)
    return output


def read_pixels(path, mode):
    import cv2 as cv
    import numpy as np

    im = cv.imdecode(np.fromfile(file_path(path), dtype=np.uint8), cv.IMREAD_UNCHANGED)
    if im is None or im.dtype != np.uint8:
        raise ValueError("Supply 8-bit image files in the agreed working space.")
    if mode == "L" and im.ndim == 2:
        return im
    if im.ndim == 3 and im.shape[2] == 3 and mode in ("RGB", "either"):
        return cv.cvtColor(im, cv.COLOR_BGR2RGB)
    if im.ndim == 3 and im.shape[2] == 4 and mode == "either":
        return cv.cvtColor(im, cv.COLOR_BGRA2RGBA)
    raise ValueError("Use single-channel masks, RGB for project, and RGB or RGBA for image-check.")


def project(plan, output):
    import cv2 as cv
    import numpy as np

    spec = file_path(plan)
    job = json.loads(spec.read_text(encoding="utf-8-sig"))
    dest = fresh(output)
    if dest.suffix.lower() != ".png":
        raise ValueError("Project writes RGB PNG files.")

    def load(k, mode):
        return read_pixels(spec.parent / job[k], mode)

    src, mask = load("source", "RGB"), load("matte", "L")
    background = load("background", "RGB") if job.get("background") else None
    under = src if background is None else background
    result = project_material(
        src,
        mask,
        load("atlas", "RGB"),
        load("atlas_matte", "L"),
        job["source_xy"],
        job["atlas_xy"],
        job.get("strength", 0.92),
        job.get("source_transfer", "srgb"),
        background,
        job.get("source_detail_weight", 0.20),
    )
    changed = (under != result).any(axis=2)
    if np.any(changed & (mask == 0)):
        raise RuntimeError("A protected pixel changed.")
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        tmp = Path(td) / "patch.png"
        ok, buffer = cv.imencode(".png", cv.cvtColor(result, cv.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("PNG encoding failed.")
        tmp.write_bytes(buffer.tobytes())
        if not np.array_equal(result, read_pixels(tmp, "RGB")):
            raise ValueError("PNG round trip failed.")
        publish(tmp, dest)
    return dict(
        file=str(dest),
        underlay="source" if background is None else "background",
        covered_pixels=int((mask > 0).sum()),
        changed_pixels=int(changed.sum()),
        changed_outside=0,
        visual_review_required=True,
    )


def image_check(source, output, editable=None):
    import numpy as np

    a, b = (read_pixels(p, "either") for p in (source, output))
    if a.shape != b.shape:
        return dict(ok=False, source_shape=list(a.shape), output_shape=list(b.shape))
    delta = np.abs(a.astype(np.int16) - b)
    changed = np.any(delta != 0, axis=2)
    if editable:
        mask = read_pixels(editable, "L")
        if mask.shape != a.shape[:2]:
            raise ValueError("Editable mask dimensions differ from the source.")
        locked = mask == 0
    else:
        locked = np.zeros_like(changed)
    leaks = int((locked & changed).sum())
    alpha_changes = int((delta[..., 3] != 0).sum()) if a.shape[2] == 4 else 0
    return dict(
        ok=(leaks == 0 and alpha_changes == 0),
        size=[a.shape[1], a.shape[0]],
        mask_checked=bool(editable),
        changed_pixels=int(changed.sum()),
        changed_outside=leaks if editable else None,
        changed_alpha=alpha_changes,
        visual_review_required=True,
    )


def track_pair(before, after, points, threshold):
    """One-step LK round trip. The calling harness owns visibility and re-anchoring."""
    import cv2 as cv
    import numpy as np

    a, b = (cv.cvtColor(read_pixels(p, "RGB"), cv.COLOR_RGB2GRAY) for p in (before, after))
    if a.shape != b.shape:
        raise ValueError("Tracking frames must have the same resolution.")
    p = np.asarray(points, dtype=np.float32)
    if (
        p.ndim != 2
        or p.shape[1] != 2
        or len(p) == 0
        or not np.isfinite(p).all()
        or threshold <= 0
        or not np.isfinite(threshold)
    ):
        raise ValueError("Use a list of [x,y] points and a positive pixel threshold.")
    h, w = a.shape

    def inside(t):
        return np.isfinite(t).all(1) & (t >= 0).all(1) & (t[:, 0] < w) & (t[:, 1] < h)

    if not inside(p).all():
        raise ValueError("Start with visible in-frame features.")
    opts = dict(
        winSize=(25, 25),
        maxLevel=3,
        minEigThreshold=1e-4,
        criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 40, 0.01),
    )
    q, status, _ = cv.calcOpticalFlowPyrLK(a, b, p, None, **opts)
    back, rev, _ = cv.calcOpticalFlowPyrLK(b, a, np.where(np.isfinite(q), q, p), None, **opts)
    error = np.linalg.norm(p - back, axis=1)
    keep = inside(q) & inside(back) & (status[:, 0] > 0) & (rev[:, 0] > 0) & (error <= threshold)
    return dict(
        ok=bool(keep.all()),
        kept=int(keep.sum()),
        total=len(p),
        points=[xy.tolist() if ok else None for xy, ok in zip(q, keep)],
        roundtrip_px=[float(e) if np.isfinite(e) else None for e in error],
        visual_review_required=True,
    )


def extract_chroma_matte_and_despill(rgb, key_color="blue"):
    """Extract a soft 8-bit foreground matte (0..255) and despilled RGB8 image from a uniform blue/green backdrop."""
    import cv2 as cv
    import numpy as np

    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected HxWx3 uint8 RGB image for chroma keying.")
    key = str(key_color or "blue").strip().lower()
    if key not in ("blue", "green"):
        raise ValueError("key_color must be 'blue' or 'green'.")

    f = rgb.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    if key == "blue":
        other = np.maximum(r, g)
        dom = b - other
        # Smooth ramp: dom <= 0.08 -> solid fg (1.0), dom >= 0.34 -> solid bg (0.0)
        alpha = np.clip(1.0 - (dom - 0.08) / 0.26, 0.0, 1.0)
        # Suppress blue spill on edge pixels
        b_clean = np.minimum(b, other + 0.02)
        despilled = np.stack([r, g, np.where(dom > 0.04, b_clean, b)], axis=2)
    else:
        other = np.maximum(r, b)
        dom = g - other
        alpha = np.clip(1.0 - (dom - 0.08) / 0.26, 0.0, 1.0)
        g_clean = np.minimum(g, other + 0.02)
        despilled = np.stack([r, np.where(dom > 0.04, g_clean, g), b], axis=2)

    # Slight 1px edge cleanup without closing interior holes
    matte_u8 = np.rint(np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8)
    matte_u8 = cv.GaussianBlur(matte_u8, (3, 3), 0.6)
    rgb_u8 = np.rint(np.clip(despilled, 0.0, 1.0) * 255.0).astype(np.uint8)
    return rgb_u8, matte_u8


def _find_atlas_ipc_dir(plan_dir: Path) -> Path:
    env_dir = os.environ.get("VIDEEPO_ATLAS_IPC_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    for cand in (plan_dir / "_atlas_ipc", Path.cwd() / "_atlas_ipc"):
        if cand.is_dir():
            return cand
    raise RuntimeError(
        "Local GPU atlas bridge is not active (VIDEEPO_ATLAS_IPC_DIR not found). "
        "Run inside a Videepo Astra Code-VFX job workspace."
    )


def render_atlas(plan, output, timeout=600.0):
    """
    Request a bespoke photorealistic material atlas or clean background plate from Videepo's
    local ComfyUI GPU renderer (FLUX.2 [dev] or Qwen-Edit-2511) over a zero-network file-IPC
    bridge inside the job workspace.
    """
    spec = file_path(plan)
    job = json.loads(spec.read_text(encoding="utf-8-sig"))
    dest = fresh(output)
    if dest.suffix.lower() != ".png":
        raise ValueError("render-atlas writes RGB8 PNG files.")

    src_rel = job.get("source")
    prompt_text = str(job.get("prompt") or "").strip()
    if not src_rel:
        raise ValueError("render-atlas plan requires 'source' (path to frame or crop image).")
    if not prompt_text:
        raise ValueError("render-atlas plan requires a non-empty 'prompt'.")

    src_path = file_path(spec.parent / src_rel)
    ref_paths = [str(file_path(spec.parent / r)) for r in (job.get("refs") or [])[:3]]
    matte_out = str(fresh(spec.parent / job["matte_output"])) if job.get("matte_output") else None

    ipc_dir = _find_atlas_ipc_dir(spec.parent)
    req_id = f"atlas_{uuid.uuid4().hex[:10]}"
    req_payload = {
        "req_id": req_id,
        "source": str(src_path),
        "refs": ref_paths,
        "prompt": prompt_text,
        "negative_prompt": str(job.get("negative_prompt") or ""),
        "model": str(job.get("model") or "flux2_dev"),
        "width": job.get("width"),
        "height": job.get("height"),
        "match_source_size": bool(job.get("match_source_size", True)),
        "steps": job.get("steps"),
        "guidance": job.get("guidance"),
        "cfg": job.get("cfg"),
        "denoise": job.get("denoise"),
        "seed": job.get("seed"),
        "key_color": job.get("key_color"),
        "output": str(dest),
        "matte_output": matte_out,
    }
    req_tmp = ipc_dir / f"{req_id}.tmp"
    req_file = ipc_dir / f"{req_id}.req.json"
    res_file = ipc_dir / f"{req_id}.res.json"
    req_tmp.write_text(json.dumps(req_payload, indent=2), encoding="utf-8")
    req_tmp.replace(req_file)

    deadline = time.monotonic() + float(timeout)
    while time.monotonic() < deadline:
        if res_file.is_file():
            try:
                res = json.loads(res_file.read_text(encoding="utf-8"))
            except Exception:
                time.sleep(0.1)
                continue
            if not res.get("ok"):
                raise RuntimeError(res.get("error") or "Local GPU atlas render failed.")
            if not dest.is_file():
                raise RuntimeError(f"Atlas renderer reported ok but output is missing: {dest}")
            return {
                "file": str(dest),
                "matte_file": res.get("matte_file"),
                "model": res.get("model"),
                "size": res.get("size"),
                "elapsed_sec": res.get("elapsed_sec"),
                "visual_review_required": True,
            }
        time.sleep(0.25)
    raise TimeoutError(f"Timed out waiting {timeout}s for local GPU atlas render ({req_id}).")


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main():
    parser = Parser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    specs = {
        "probe": (probe, ["path"], "Inspect the decoded video timeline"),
        "extract": (extract, ["source", "folder"], "Decode BT.709 RGB frames, preserving PTS in a sidecar"),
        "track": (track_pair, ["before", "after", "points"], "Track [x,y] landmarks between two RGB frames"),
        "project": (project, ["plan", "output"], "Apply one registered material to a visible patch"),
        "render-atlas": (render_atlas, ["plan", "output"], "Render a photorealistic material atlas or clean plate via local GPU FLUX.2/Qwen"),
        "image-check": (image_check, ["source", "output"], "Check image shape, alpha and optional protected pixels"),
        "encode": (encode, ["source", "folder", "output"], "Encode and validate CFR BT.709 frames to MP4"),
        "verify": (verify, ["source", "output"], "Compare every timestamp, color tags and copied audio"),
    }
    for key, (op, args, purpose) in specs.items():
        sub = commands.add_parser(key, help=purpose, description=purpose)
        for name in args:
            sub.add_argument(name)
        if key == "probe":
            sub.add_argument("--timeline", action="store_true")
            sub.add_argument("--digest", action="store_true")
        if key == "track":
            sub.add_argument("--threshold", type=float, default=1.0)
        if key == "render-atlas":
            sub.add_argument("--timeout", type=float, default=600.0)
        if key == "image-check":
            sub.add_argument("--editable")
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "track":
        args["points"] = json.loads(file_path(args["points"]).read_text(encoding="utf-8-sig"))
    result = specs[command][0](**args)
    print(json.dumps({"version": VERSION, "command": command, "ok": True, **result}, allow_nan=False))
    return 0 if result.get("ok", True) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(json.dumps(dict(version=VERSION, ok=False, error=type(exc).__name__, message=str(exc))))
        sys.exit(2)
