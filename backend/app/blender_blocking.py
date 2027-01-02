"""
Hybrid Dual-Transport Headless Blender 3D IK + ShaderNodeHoldout Blocking Engine.

Supports BOTH execution modes seamlessly with zero K3s container bloat:
  1. Local execution (`transport="local"`): invokes portable/system Blender 4.x directly on
     standalone Windows/Linux workstations (Tier S or Tier B 12GB) using `pose_router.resolve_blender_binary()`.
  2. Remote GPU Agent offload (`transport="gpu_agent"`): on CPU-only K3s pods (PodSecurity: restricted),
     sends the compact JSON `BlockingSpec` (~5 KB) to `videepo-gpu-agent` on the GPU workstation
     where `BLENDER_EEVEE_NEXT` renders hardware-accelerated RGBA + `ShaderNodeHoldout` frames at ~0.14s/frame
     and returns a compressed ZIP bundle.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import pose_router


_SCRIPT_PATH = Path(__file__).resolve().parent / "blender_scripts" / "track_b_blocking.py"
_VERSION_CACHE: Dict[str, Optional[str]] = {}


@dataclass
class BlenderBlockingResult:
    transport: str
    engine_used: str
    blender_version: str
    composite_frames: List[np.ndarray]
    holdout_rgba_frames: List[np.ndarray]
    full_rgba_frames: List[np.ndarray]
    holdout_occlusion_masks: List[np.ndarray]
    joints_per_frame: List[Dict[str, List[float]]]
    render_meta: Dict[str, Any]


def probe_local_blender_sync(explicit_path: Optional[str] = None) -> Dict[str, Any]:
    """Detect local Headless Blender binary and version without polluting stdout or C: temp."""
    b_bin = pose_router.resolve_blender_binary(explicit_path=explicit_path)
    if not b_bin:
        return {"available": False, "path": None, "version": None, "transport": "local"}
    if b_bin not in _VERSION_CACHE:
        ver: Optional[str] = None
        try:
            proc = subprocess.run(
                [b_bin, "--version"],
                capture_output=True,
                text=True,
                timeout=12,
                check=False,
            )
            m = re.search(r"Blender\s+([0-9]+\.[0-9]+(?:\.[0-9]+)?)", proc.stdout or "")
            if m:
                ver = m.group(1)
        except Exception:
            ver = None
        _VERSION_CACHE[b_bin] = ver
    return {
        "available": True,
        "path": b_bin,
        "version": _VERSION_CACHE[b_bin],
        "transport": "local",
    }


def _smooth_series(vals: List[float], radius: int = 2) -> List[float]:
    n = len(vals)
    if n <= 2 or radius <= 0:
        return list(vals)
    out: List[float] = []
    for i in range(n):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        out.append(sum(vals[lo:hi]) / float(hi - lo))
    return out


def _gray_u8(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if g.shape[1] != width or g.shape[0] != height:
        g = cv2.resize(g, (width, height), interpolation=cv2.INTER_LINEAR)
    return g


def extract_subject_trajectory_from_mattes(
    source_mattes: Sequence[np.ndarray],
    width: int,
    height: int,
    *,
    frame_count: Optional[int] = None,
) -> List[Dict[str, float]]:
    """Extract temporally smoothed 2D subject centroid, width/height, head_y, and foot_y from SAM3 mattes."""
    n = int(frame_count or len(source_mattes) or 1)
    raw: List[Optional[Tuple[float, float, float, float, float, float]]] = []
    for t in range(n):
        if source_mattes:
            g = _gray_u8(source_mattes[min(t, len(source_mattes) - 1)], width, height)
            ys, xs = np.where(g > 64)
            if xs.size >= 8:
                x0, x1 = float(xs.min()), float(xs.max())
                y0, y1 = float(ys.min()), float(ys.max())
                raw.append((float(xs.mean()), float(ys.mean()), max(12.0, x1 - x0 + 1.0), max(16.0, y1 - y0 + 1.0), y0, y1))
                continue
        raw.append(None)

    default_pt = (
        width * 0.52,
        height * 0.56,
        width * 0.24,
        height * 0.62,
        height * 0.25,
        height * 0.87,
    )
    first_valid = next((r for r in raw if r is not None), default_pt)
    filled: List[Tuple[float, float, float, float, float, float]] = []
    last_v = first_valid
    for r in raw:
        if r is not None:
            last_v = r
        filled.append(last_v)

    cxs = _smooth_series([p[0] for p in filled], radius=2)
    cys = _smooth_series([p[1] for p in filled], radius=2)
    bws = _smooth_series([p[2] for p in filled], radius=2)
    bhs = _smooth_series([p[3] for p in filled], radius=2)
    heads = _smooth_series([p[4] for p in filled], radius=2)
    foots = _smooth_series([p[5] for p in filled], radius=2)

    return [
        {
            "cx": round(cxs[i], 2),
            "cy": round(cys[i], 2),
            "bw": round(bws[i], 2),
            "bh": round(bhs[i], 2),
            "head_y": round(heads[i], 2),
            "foot_y": round(foots[i], 2),
        }
        for i in range(n)
    ]


def extract_occluder_trajectory_from_mattes(
    occluder_mattes: Sequence[np.ndarray],
    width: int,
    height: int,
    *,
    frame_count: Optional[int] = None,
) -> List[Dict[str, float]]:
    """Extract smoothed 2D bounding ellipse `(cx, cy, rx, ry, angle_rad)` of a foreground prop occluder."""
    if not occluder_mattes:
        return []
    n = int(frame_count or len(occluder_mattes))
    raw: List[Optional[Tuple[float, float, float, float, float]]] = []
    for t in range(n):
        g = _gray_u8(occluder_mattes[min(t, len(occluder_mattes) - 1)], width, height)
        ys, xs = np.where(g > 64)
        if xs.size < 12:
            raw.append(None)
            continue
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        rx = max(12.0, 0.5 * (x1 - x0 + 1.0))
        ry = max(12.0, 0.5 * (y1 - y0 + 1.0))
        # Compute orientation via pure NumPy 2nd central moments (avoids OpenCV/LAPACK fitEllipse SIGILL on non-AVX2 virtual CPUs)
        dx = xs.astype(np.float64) - cx
        dy = ys.astype(np.float64) - cy
        mu20 = float((dx * dx).mean())
        mu02 = float((dy * dy).mean())
        mu11 = float((dx * dy).mean())
        raw_ang = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
        angle = max(-0.5, min(0.5, (raw_ang - math.pi * 0.5) * 0.25))
        raw.append((cx, cy, rx, ry, angle))

    first_valid = next((r for r in raw if r is not None), None)
    if first_valid is None:
        return []
    filled: List[Tuple[float, float, float, float, float]] = []
    last_v = first_valid
    for r in raw:
        if r is not None:
            last_v = r
        filled.append(last_v)

    cxs = _smooth_series([p[0] for p in filled], radius=2)
    cys = _smooth_series([p[1] for p in filled], radius=2)
    rxs = _smooth_series([p[2] for p in filled], radius=2)
    rys = _smooth_series([p[3] for p in filled], radius=2)
    angs = _smooth_series([p[4] for p in filled], radius=2)
    return [
        {
            "cx": round(cxs[i], 2),
            "cy": round(cys[i], 2),
            "rx": round(rxs[i], 2),
            "ry": round(rys[i], 2),
            "angle_rad": round(angs[i], 4),
        }
        for i in range(n)
    ]


def infer_subject_palette(replacement_prompt: str = "", character_description: str = "") -> Dict[str, Any]:
    """Derive clean PBR proxy shading colors from the target character/replacement description."""
    text = f"{replacement_prompt} {character_description}".lower()
    palette: Dict[str, Any] = {
        "torso": [0.18, 0.22, 0.26, 1.0],
        "pants": [0.10, 0.11, 0.13, 1.0],
        "boots": [0.07, 0.06, 0.05, 1.0],
        "head": [0.56, 0.40, 0.32, 1.0],
        "hat": [0.12, 0.13, 0.16, 1.0],
        "accent": [0.24, 0.28, 0.34, 1.0],
        "body_metallic": 0.06,
        "accent_metallic": 0.12,
        "accent_left_arm": False,
    }
    if any(k in text for k in ("olive", "parka", "khaki", "military", "einar")):
        palette["torso"] = [0.16, 0.19, 0.10, 1.0]
    elif any(k in text for k in ("yellow", "amber", "gold", "golden")):
        palette["torso"] = [0.76, 0.58, 0.12, 1.0]
        palette["head"] = [0.72, 0.54, 0.14, 1.0]
    elif any(k in text for k in ("green", "forest", "emerald")):
        palette["torso"] = [0.14, 0.42, 0.18, 1.0]
        palette["pants"] = [0.36, 0.25, 0.16, 1.0]
    elif any(k in text for k in ("crimson", "red", "scarlet")):
        palette["torso"] = [0.62, 0.12, 0.12, 1.0]
    elif any(k in text for k in ("blue", "navy", "cobalt", "sapphire")):
        palette["torso"] = [0.12, 0.24, 0.56, 1.0]
    elif any(k in text for k in ("purple", "amethyst", "violet")):
        palette["torso"] = [0.32, 0.14, 0.48, 1.0]

    if any(k in text for k in ("robot", "mech", "armor", "cyber", "metallic", "android")):
        palette["body_metallic"] = 0.78
        palette["accent_metallic"] = 0.88
    if any(k in text for k in ("brass", "bionic", "prosthetic", "gold arm")):
        palette["accent"] = [0.78, 0.52, 0.14, 1.0]
        palette["accent_metallic"] = 0.92
        palette["accent_left_arm"] = True
    return palette


def build_blocking_spec(
    *,
    width: int,
    height: int,
    frame_count: int,
    source_mattes: Sequence[np.ndarray],
    occluder_mattes: Sequence[np.ndarray] = (),
    prop_shape: str = "auto",
    replacement_prompt: str = "",
    character_description: str = "",
    camera_lens_mm: float = 38.0,
    eevee_samples: int = 12,
    render_engine: str = "BLENDER_EEVEE_NEXT",
) -> Dict[str, Any]:
    """Assemble a portable JSON `BlockingSpec` from live SAM 3.1 source & optional occluder mattes."""
    subj_traj = extract_subject_trajectory_from_mattes(source_mattes, width, height, frame_count=frame_count)
    occ_traj = extract_occluder_trajectory_from_mattes(occluder_mattes, width, height, frame_count=frame_count)
    has_occ = len(occ_traj) > 0

    facing = "front_center"
    if has_occ:
        facing = "front_left" if occ_traj[0]["cx"] <= subj_traj[0]["cx"] else "front_right"
    elif subj_traj[0]["cx"] > width * 0.54:
        facing = "front_left"
    elif subj_traj[0]["cx"] < width * 0.46:
        facing = "front_right"

    eff_shape = prop_shape if prop_shape in ("auto", "wheel", "box", "cylinder") else "auto"
    if eff_shape == "auto" and any(k in (replacement_prompt or "").lower() for k in ("wheel", "helm")):
        eff_shape = "wheel"

    return {
        "schema_version": "1.0",
        "width": int(width),
        "height": int(height),
        "frame_count": int(max(1, frame_count)),
        "camera_lens_mm": float(camera_lens_mm),
        "eevee_samples": int(max(4, min(32, eevee_samples))),
        "render_engine": str(render_engine or "BLENDER_EEVEE_NEXT"),
        "facing": facing,
        "has_occluder": has_occ,
        "prop_shape": eff_shape,
        "palette": infer_subject_palette(replacement_prompt, character_description),
        "subject_trajectory": subj_traj,
        "occluder_trajectory": occ_traj,
    }


def composite_blender_blocking_over_clean_plate(
    clean_plate_frames: Sequence[np.ndarray],
    holdout_rgba_frames: Sequence[np.ndarray],
    full_rgba_frames: Sequence[np.ndarray],
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Composite Blender RGBA holdout frames onto the empty `clean_plate_frames` with soft ground
    contact shadow grounding, and compute the exact pixel-accurate 3D Z-holdout occlusion mask
    (`clamp(full_alpha - holdout_alpha, 0, 255)`).
    """
    n = max(len(clean_plate_frames), len(holdout_rgba_frames))
    if n == 0:
        return [], []

    composites: List[np.ndarray] = []
    z_masks: List[np.ndarray] = []

    for i in range(n):
        cp = clean_plate_frames[min(i, len(clean_plate_frames) - 1)]
        h, w = cp.shape[:2]
        hr = holdout_rgba_frames[min(i, len(holdout_rgba_frames) - 1)]
        fr = full_rgba_frames[min(i, len(full_rgba_frames) - 1)] if full_rgba_frames else hr

        if hr.shape[1] != w or hr.shape[0] != h:
            hr = cv2.resize(hr, (w, h), interpolation=cv2.INTER_AREA)
        if fr.shape[1] != w or fr.shape[0] != h:
            fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)

        h_bgr = hr[:, :, :3]
        h_a = hr[:, :, 3] if hr.shape[2] == 4 else np.full((h, w), 255, dtype=np.uint8)
        f_a = fr[:, :, 3] if fr.shape[2] == 4 else h_a

        # Exact 3D Z-holdout mask: pixels present in full body silhouette that were occluded by foreground 3D prop!
        z_diff = np.clip(f_a.astype(np.int16) - h_a.astype(np.int16), 0, 255).astype(np.uint8)
        z_masks.append(z_diff)

        # Subtle ground contact shadow beneath feet (bottom 5% of opaque silhouette)
        comp = cp.astype(np.float32)
        ys_fg, xs_fg = np.where(h_a > 96)
        if ys_fg.size > 16:
            y_bot = int(ys_fg.max())
            foot_xs = xs_fg[ys_fg >= y_bot - max(6, int(0.04 * h))]
            if foot_xs.size > 4:
                x_mid = int(round(float(foot_xs.mean())))
                rad_x = max(14, int(round(0.65 * float(foot_xs.max() - foot_xs.min() + 12))))
                rad_y = max(5, int(round(0.018 * h)))
                sh = np.zeros((h, w), dtype=np.float32)
                cv2.ellipse(sh, (x_mid, min(h - 1, y_bot + 2)), (rad_x, rad_y), 0, 0, 360, 1.0, -1)
                sh = cv2.GaussianBlur(sh, (21, 11), 0)
                comp *= (1.0 - 0.34 * sh[:, :, None])

        alpha_f = (h_a.astype(np.float32) / 255.0)[:, :, None]
        blended = comp * (1.0 - alpha_f) + h_bgr.astype(np.float32) * alpha_f
        composites.append(np.clip(blended, 0, 255).astype(np.uint8))

    return composites, z_masks


def _load_rendered_bundle(out_dir: Path, frame_count: int) -> Tuple[List[np.ndarray], List[np.ndarray], List[Dict[str, List[float]]], Dict[str, Any]]:
    holdout_dir = out_dir / "holdout_rgba"
    full_dir = out_dir / "full_rgba"
    holdout_frames: List[np.ndarray] = []
    full_frames: List[np.ndarray] = []

    for t in range(frame_count):
        hp = holdout_dir / f"frame_{t:04d}.png"
        fp = full_dir / f"frame_{t:04d}.png"
        if not hp.is_file():
            raise RuntimeError(f"Blender blocking missing expected holdout frame: {hp.name}")
        h_img = cv2.imread(str(hp), cv2.IMREAD_UNCHANGED)
        if h_img is None:
            raise RuntimeError(f"Failed to decode Blender holdout RGBA frame: {hp.name}")
        holdout_frames.append(h_img)
        if fp.is_file():
            f_img = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
            full_frames.append(f_img if f_img is not None else h_img)
        else:
            full_frames.append(h_img)

    joints_path = out_dir / "joints_3d_2d.json"
    joints = json.loads(joints_path.read_text(encoding="utf-8")) if joints_path.is_file() else []
    meta_path = out_dir / "render_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    return holdout_frames, full_frames, joints, meta


def pack_blocking_outputs_to_zip(out_dir: Path, dst_zip: Path) -> Path:
    """Package rendered Blender PNG frames and JSON metadata into a compact ZIP for GPU-agent transport."""
    dst_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_dir in ("holdout_rgba", "full_rgba"):
            d = out_dir / rel_dir
            if d.is_dir():
                for p in sorted(d.glob("frame_*.png")):
                    zf.write(p, arcname=f"{rel_dir}/{p.name}")
        for name in ("joints_3d_2d.json", "render_meta.json"):
            p = out_dir / name
            if p.is_file():
                zf.write(p, arcname=name)
    return dst_zip


def unpack_blocking_zip(zip_bytes: bytes, out_dir: Path) -> None:
    """Safely extract a Blender blocking ZIP returned by `videepo-gpu-agent` (strict allowlist, no path traversal)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tf:
        tf.write(zip_bytes)
        tmp_zip = Path(tf.name)
    try:
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                norm = info.filename.replace("\\", "/").lstrip("/")
                parts = [p for p in norm.split("/") if p and p != "."]
                if not parts or any(p == ".." for p in parts):
                    continue
                if len(parts) == 1 and parts[0] in ("joints_3d_2d.json", "render_meta.json"):
                    dst = out_dir / parts[0]
                elif len(parts) == 2 and parts[0] in ("holdout_rgba", "full_rgba") and parts[1].endswith(".png"):
                    dst = out_dir / parts[0] / parts[1]
                else:
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_f:
                    dst.write_bytes(src_f.read())
    finally:
        tmp_zip.unlink(missing_ok=True)


def run_blender_blocking_local_sync(
    spec: Dict[str, Any],
    out_dir: Path,
    *,
    blender_bin: Optional[str] = None,
    timeout_sec: int = 240,
) -> Dict[str, Any]:
    """Run local Headless Blender (`--background --factory-startup`) and verify rendered outputs."""
    b_bin = blender_bin or pose_router.resolve_blender_binary()
    if not b_bin:
        raise FileNotFoundError("Headless Blender binary not found locally")
    if not _SCRIPT_PATH.is_file():
        raise FileNotFoundError(f"Bundled Blender script missing: {_SCRIPT_PATH}")

    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir / "blocking_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    # Keep Blender scratch temp strictly inside the job output directory (never polluting the OS system temp folder)
    tmp_env_dir = out_dir / "_blender_tmp"
    tmp_env_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TEMP"] = str(tmp_env_dir)
    env["TMP"] = str(tmp_env_dir)

    cmd = [
        b_bin,
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(_SCRIPT_PATH),
        "--",
        str(spec_path),
        str(out_dir),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        timeout=max(30, int(timeout_sec)),
        check=False,
    )
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "")[-600:]
        raise RuntimeError(f"Headless Blender exited with code {proc.returncode}: {err_tail}")

    meta_path = out_dir / "render_meta.json"
    if not meta_path.is_file():
        raise RuntimeError("Headless Blender completed without writing render_meta.json")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def execute_blocking_sync(
    spec: Dict[str, Any],
    clean_plate_frames: Sequence[np.ndarray],
    out_dir: Path,
    *,
    blender_bin: Optional[str] = None,
    allow_remote_gpu_agent: bool = True,
    timeout_sec: int = 240,
) -> Optional[BlenderBlockingResult]:
    """
    Hybrid Dual-Transport Headless Blender Track B Executor:
      1. Runs local Blender if installed on this host (`transport="local"`).
      2. Otherwise offloads the compact JSON spec to `videepo-gpu-agent` (`transport="gpu_agent"`).
      3. Returns `None` cleanly if neither transport is available so callers fall back to Track A.
    """
    from . import gpu_agent_client

    n_frames = int(spec.get("frame_count") or len(clean_plate_frames) or 1)
    transport: Optional[str] = None

    local_bin = blender_bin or pose_router.resolve_blender_binary()
    if local_bin:
        run_blender_blocking_local_sync(spec, out_dir, blender_bin=local_bin, timeout_sec=timeout_sec)
        transport = "local"
    elif allow_remote_gpu_agent and gpu_agent_client.is_configured():
        ok = gpu_agent_client.offload_blender_blocking_sync(spec, out_dir, timeout=float(timeout_sec))
        if ok:
            transport = "gpu_agent"

    if transport is None:
        return None

    holdout_rgba, full_rgba, joints, meta = _load_rendered_bundle(out_dir, n_frames)
    comp_frames, z_masks = composite_blender_blocking_over_clean_plate(
        clean_plate_frames,
        holdout_rgba,
        full_rgba,
    )
    return BlenderBlockingResult(
        transport=transport,
        engine_used=str(meta.get("engine_used") or "unknown"),
        blender_version=str(meta.get("blender_version") or ""),
        composite_frames=comp_frames,
        holdout_rgba_frames=holdout_rgba,
        full_rgba_frames=full_rgba,
        holdout_occlusion_masks=z_masks,
        joints_per_frame=joints,
        render_meta=meta,
    )
