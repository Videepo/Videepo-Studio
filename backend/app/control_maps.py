from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import config, media, model_cache

logger = logging.getLogger(__name__)

CONTROL_MODES = ("canny", "depth", "canny_depth", "vda_depth", "vda_canny_depth")
VDA_CONTROL_MODES = ("vda_depth", "vda_canny_depth")

_VDA_IMAGE_CACHE_LOCK = threading.Lock()
_VDA_IMAGE_CACHE: Dict[str, Tuple[float, bool, bool]] = {}
_VDA_IMAGE_CACHE_TTL_SEC = 15.0


class VdaCudaOomError(RuntimeError):
    """Raised when the Video Depth Anything GPU worker hits CUDA out-of-memory."""


def is_vda_mode(control_mode: Optional[str]) -> bool:
    return str(control_mode or "").strip().lower() in VDA_CONTROL_MODES


def check_vda_worker_image(image: Optional[str] = None, force_refresh: bool = False) -> Tuple[bool, bool]:
    """
    Return `(docker_available, image_present)` for the shared pinned Linux GPU Docker worker.
    Cached briefly (15s) so `/api/v1/system/health` stays fast and non-blocking.
    """
    img = (image or config.WORKER_3D_IMAGE or "videepo-3d-worker:latest").strip()
    now = time.monotonic()
    with _VDA_IMAGE_CACHE_LOCK:
        cached = _VDA_IMAGE_CACHE.get(img)
        if not force_refresh and cached is not None and (now - cached[0]) < _VDA_IMAGE_CACHE_TTL_SEC:
            return cached[1], cached[2]

    docker_exe = shutil.which("docker")
    if not docker_exe:
        with _VDA_IMAGE_CACHE_LOCK:
            _VDA_IMAGE_CACHE[img] = (now, False, False)
        return False, False

    try:
        proc = subprocess.run(
            [docker_exe, "image", "inspect", img],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        docker_ok = True
        present = proc.returncode == 0
        if not present:
            stderr_low = (proc.stderr or "").lower()
            if "cannot connect to the docker daemon" in stderr_low or "error during connect" in stderr_low:
                docker_ok = False
    except Exception:
        docker_ok, present = False, False

    with _VDA_IMAGE_CACHE_LOCK:
        _VDA_IMAGE_CACHE[img] = (now, docker_ok, present)
    return docker_ok, present


def get_vda_capabilities(force_refresh: bool = False) -> Dict[str, Any]:
    """Read-only capability report for Pilot 1 (Video Depth Anything via shared GPU Docker worker)."""
    docker_ok, image_present = check_vda_worker_image(force_refresh=force_refresh)
    model_cached = model_cache.is_model_cached("video_depth_anything_vits")
    can_obtain_weights = model_cached or (not config.VIDEEPO_OFFLINE)
    return {
        "docker_available": docker_ok,
        "image_present": image_present,
        "image": config.WORKER_3D_IMAGE,
        "model_cached": model_cached,
        "model_path": str(model_cache.get_model_path("video_depth_anything_vits")),
        "encoder": config.VDA_ENCODER,
        "input_size": config.VDA_INPUT_SIZE,
        "available": bool(docker_ok and image_present and can_obtain_weights),
        "modes": list(VDA_CONTROL_MODES),
    }


def is_vda_available(allow_download: bool = False) -> bool:
    docker_ok, image_present = check_vda_worker_image()
    if not (docker_ok and image_present):
        return False
    if model_cache.is_model_cached("video_depth_anything_vits"):
        return True
    if allow_download and not config.VIDEEPO_OFFLINE:
        return model_cache.ensure_model_file("video_depth_anything_vits", allow_download=True) is not None
    return False

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

_DEPTH_LOCK = threading.Lock()
_DEPTH_SESSION: Any = None
_DEPTH_INPUT_NAME: Optional[str] = None
_DEPTH_FAILED_ONCE: bool = False


def _get_depth_session(allow_download: bool = True) -> Tuple[Any, Optional[str]]:
    global _DEPTH_SESSION, _DEPTH_INPUT_NAME, _DEPTH_FAILED_ONCE
    if _DEPTH_SESSION is not None:
        return _DEPTH_SESSION, _DEPTH_INPUT_NAME
    if _DEPTH_FAILED_ONCE and not model_cache.is_model_cached("depth_anything_v2_small_onnx"):
        return None, None

    with _DEPTH_LOCK:
        if _DEPTH_SESSION is not None:
            return _DEPTH_SESSION, _DEPTH_INPUT_NAME
        try:
            import onnxruntime as ort
        except Exception:
            _DEPTH_FAILED_ONCE = True
            return None, None

        model_path = model_cache.ensure_model_file("depth_anything_v2_small_onnx", allow_download=allow_download)
        if model_path is None:
            _DEPTH_FAILED_ONCE = True
            return None, None

        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, min(8, os.cpu_count() or 4))
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            _DEPTH_SESSION = sess
            _DEPTH_INPUT_NAME = inp_name
            _DEPTH_FAILED_ONCE = False
            return _DEPTH_SESSION, _DEPTH_INPUT_NAME
        except Exception:
            _DEPTH_FAILED_ONCE = True
            return None, None


def is_depth_available(allow_download: bool = False) -> bool:
    sess, _ = _get_depth_session(allow_download=allow_download)
    return sess is not None


def _snap14(v: int) -> int:
    return max(14, int(round(v / 14.0)) * 14)


def estimate_depth_raw(
    rgb: np.ndarray,
    max_side: int = 392,
    allow_download: bool = True,
) -> Optional[np.ndarray]:
    """
    Estimate a raw single-frame relative disparity map (float32, higher = closer)
    using Depth Anything V2 Small INT8 ONNX on CPU (0 GPU VRAM).
    """
    sess, inp_name = _get_depth_session(allow_download=allow_download)
    if sess is None or not inp_name:
        return None

    orig_h, orig_w = rgb.shape[:2]
    scale = min(1.0, float(max_side) / float(max(orig_h, orig_w)))
    in_w = _snap14(int(round(orig_w * scale)))
    in_h = _snap14(int(round(orig_h * scale)))

    small = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_AREA)
    arr = small.astype(np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))[None, :, :, :]
    tensor = ((chw - _IMAGENET_MEAN) / _IMAGENET_STD).astype(np.float32)

    out = sess.run(None, {inp_name: tensor})[0]
    depth_map = np.asarray(out, dtype=np.float32).squeeze()
    if depth_map.ndim != 2:
        return None
    if depth_map.shape != (orig_h, orig_w):
        depth_map = cv2.resize(depth_map, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    return depth_map


def build_temporal_depth_frames(
    frames_rgb: List[np.ndarray],
    control_mode: str = "depth",
    canny_low: float = 0.22,
    canny_high: float = 0.55,
    ema_alpha: float = 0.72,
    allow_download: bool = True,
) -> Optional[List[np.ndarray]]:
    """
    Compute temporally consistent 3-channel RGB control frames for a video chunk:
      - Global clip percentile normalization (2nd..98th) eliminates per-frame depth pumping
      - Forward-backward EMA smoothing suppresses single-frame depth shimmer
      - `canny_depth` mode overlays subtle crisp high-threshold Canny silhouettes on top
        of smooth depth for mechanical armor & spacecraft structure preservation.
    Returns None cleanly if Depth Anything V2 ONNX is unavailable offline.
    """
    if not frames_rgb:
        return []
    raw_maps: List[np.ndarray] = []
    for f in frames_rgb:
        d = estimate_depth_raw(f, max_side=392, allow_download=allow_download)
        if d is None:
            return None
        raw_maps.append(d)

    stack = np.stack(raw_maps, axis=0)  # (T, H, W)
    # Global clip percentiles prevent depth scale breathing when foreground objects move
    p_lo = float(np.percentile(stack, 2.0))
    p_hi = float(np.percentile(stack, 98.0))
    denom = max(p_hi - p_lo, 1e-5)
    norm = np.clip((stack - p_lo) / denom, 0.0, 1.0).astype(np.float32)

    # Bidirectional EMA temporal smoothing (zero phase lag, preserves sharp motion)
    n = norm.shape[0]
    if n >= 3 and 0.0 < ema_alpha < 1.0:
        fwd = norm.copy()
        for t in range(1, n):
            fwd[t] = ema_alpha * norm[t] + (1.0 - ema_alpha) * fwd[t - 1]
        bwd = norm.copy()
        for t in range(n - 2, -1, -1):
            bwd[t] = ema_alpha * norm[t] + (1.0 - ema_alpha) * bwd[t + 1]
        smooth = 0.5 * (fwd + bwd)
    else:
        smooth = norm

    use_hybrid = str(control_mode).strip().lower() == "canny_depth"
    lo_u8 = max(10, min(240, int(round(float(canny_low) * 255.0))))
    hi_u8 = max(lo_u8 + 15, min(255, int(round(float(canny_high) * 255.0))))

    out_frames: List[np.ndarray] = []
    for i in range(n):
        gray = np.clip(smooth[i] * 255.0, 0.0, 255.0).astype(np.uint8)
        if use_hybrid:
            src_gray = cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(src_gray, lo_u8, hi_u8)
            # Blend 78% smooth 3D depth + 22% crisp edge silhouette (boosts crisp armor seams without poly noise)
            blended = np.clip(gray.astype(np.float32) * 0.78 + edges.astype(np.float32) * 0.35, 0.0, 255.0).astype(np.uint8)
            out_frames.append(cv2.cvtColor(blended, cv2.COLOR_GRAY2RGB))
        else:
            out_frames.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))
    return out_frames


def build_vda_control_frames(
    frames_rgb: List[np.ndarray],
    disparity_stack: np.ndarray,
    control_mode: str = "vda_depth",
    canny_low: float = 0.22,
    canny_high: float = 0.55,
) -> List[np.ndarray]:
    """
    Convert a temporally consistent Video Depth Anything disparity stack `(T, H, W)`
    (higher = closer, white = near) into 3-channel RGB control frames:
      - Clip-global 2nd..98th percentile normalization eliminates depth scale pumping
      - Skips heavy bidirectional EMA (VDA's 32-frame temporal attention already suppresses
        flicker without introducing motion-trail halos on fast armor action)
      - `vda_canny_depth` applies light bilateral pre-smoothing before Canny to suppress
        stylized low-poly facet flicker while keeping crisp structural silhouettes.
    """
    if not frames_rgb:
        return []
    stack = np.asarray(disparity_stack, dtype=np.float32)
    if stack.ndim == 2:
        stack = stack[None, :, :]
    if stack.ndim != 3 or stack.shape[0] == 0:
        raise ValueError(f"Invalid VDA disparity stack shape: {stack.shape}")

    n = min(len(frames_rgb), int(stack.shape[0]))
    stack = stack[:n]
    p_lo = float(np.percentile(stack, 2.0))
    p_hi = float(np.percentile(stack, 98.0))
    denom = max(p_hi - p_lo, 1e-5)
    norm = np.clip((stack - p_lo) / denom, 0.0, 1.0).astype(np.float32)

    use_hybrid = str(control_mode).strip().lower() == "vda_canny_depth"
    lo_u8 = max(10, min(240, int(round(float(canny_low) * 255.0))))
    hi_u8 = max(lo_u8 + 15, min(255, int(round(float(canny_high) * 255.0))))

    out_frames: List[np.ndarray] = []
    for i in range(n):
        orig_h, orig_w = frames_rgb[i].shape[:2]
        plane = norm[i]
        if plane.shape != (orig_h, orig_w):
            plane = cv2.resize(plane, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        gray = np.clip(plane * 255.0, 0.0, 255.0).astype(np.uint8)
        if use_hybrid:
            src_gray = cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2GRAY)
            denoised = cv2.bilateralFilter(src_gray, d=5, sigmaColor=40, sigmaSpace=40)
            edges = cv2.Canny(denoised, lo_u8, hi_u8)
            blended = np.clip(gray.astype(np.float32) * 0.78 + edges.astype(np.float32) * 0.35, 0.0, 255.0).astype(np.uint8)
            out_frames.append(cv2.cvtColor(blended, cv2.COLOR_GRAY2RGB))
        else:
            out_frames.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))
    return out_frames


def get_control_cache_path(
    padded_src_video: Path,
    cache_dir: Path,
    chunk_index: int,
    control_mode: str,
    canny_low: float = 0.22,
    canny_high: float = 0.55,
    vda_encoder: Optional[str] = None,
    vda_input_size: Optional[int] = None,
) -> Optional[Path]:
    """Compute the deterministic cache MP4 path for a precomputed control video."""
    mode = str(control_mode or "canny").strip().lower()
    if mode not in ("depth", "canny_depth", "vda_depth", "vda_canny_depth"):
        return None
    if not padded_src_video.is_file():
        return None
    st = padded_src_video.stat()
    if mode in VDA_CONTROL_MODES:
        enc = (vda_encoder or config.VDA_ENCODER or "vits").strip().lower()
        sz = int(vda_input_size or config.VDA_INPUT_SIZE)
        sig_str = f"{padded_src_video.name}:{st.st_mtime_ns}:{st.st_size}:{mode}:{enc}:{sz}:{canny_low:.2f}:{canny_high:.2f}"
    else:
        sig_str = f"{padded_src_video.name}:{st.st_mtime_ns}:{st.st_size}:{mode}:{canny_low:.2f}:{canny_high:.2f}"
    digest = hashlib.sha256(sig_str.encode("utf-8")).hexdigest()[:12]
    return cache_dir / f"chunk_{chunk_index:04d}_{mode}_{digest}.mp4"


def get_cached_control_video(
    padded_src_video: Path,
    cache_dir: Path,
    chunk_index: int,
    control_mode: str,
    canny_low: float = 0.22,
    canny_high: float = 0.55,
) -> Optional[Path]:
    """Return cached control MP4 path if already computed and non-empty, else None."""
    cached = get_control_cache_path(
        padded_src_video,
        cache_dir,
        chunk_index,
        control_mode,
        canny_low=canny_low,
        canny_high=canny_high,
    )
    if cached is not None and cached.is_file() and cached.stat().st_size > 1024:
        return cached
    return None


def run_vda_docker_worker(
    padded_src_video: Path,
    out_npy_path: Path,
    checkpoint_path: Path,
    encoder: Optional[str] = None,
    input_size: Optional[int] = None,
    image: Optional[str] = None,
    timeout_sec: Optional[int] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """
    Run Video Depth Anything inside an ephemeral `videepo-3d-worker` Linux GPU container.
    Guarantees 0 leaked VRAM upon container exit and supports mid-run cancellation.
    """
    docker_exe = shutil.which("docker")
    if not docker_exe:
        raise RuntimeError("Docker CLI not found in PATH")

    img = (image or config.WORKER_3D_IMAGE or "videepo-3d-worker:latest").strip()
    enc = (encoder or config.VDA_ENCODER or "vits").strip().lower()
    in_sz = int(input_size or config.VDA_INPUT_SIZE)
    max_wait = int(timeout_sec or config.VDA_TIMEOUT_SEC)

    src_abs = padded_src_video.resolve()
    out_abs = out_npy_path.resolve()
    ckpt_abs = checkpoint_path.resolve()
    out_abs.parent.mkdir(parents=True, exist_ok=True)

    cname = f"videepo-vda-{uuid.uuid4().hex[:10]}"
    cmd = [
        docker_exe,
        "run",
        "--rm",
        "--gpus",
        "all",
        "--ipc=host",
        "--name",
        cname,
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
        "-v",
        f"{src_abs.parent}:/in:ro",
        "-v",
        f"{out_abs.parent}:/out",
        "-v",
        f"{ckpt_abs.parent}:/models:ro",
        img,
        "vda",
        "--input",
        f"/in/{src_abs.name}",
        "--output",
        f"/out/{out_abs.name}",
        "--checkpoint",
        f"/models/{ckpt_abs.name}",
        "--encoder",
        enc,
        "--input-size",
        str(in_sz),
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + max_wait
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                subprocess.run([docker_exe, "kill", cname], capture_output=True, timeout=10, check=False)
                proc.kill()
                raise RuntimeError("Video Depth Anything job canceled")
            if time.monotonic() > deadline:
                subprocess.run([docker_exe, "kill", cname], capture_output=True, timeout=10, check=False)
                proc.kill()
                raise TimeoutError(f"Video Depth Anything worker timed out after {max_wait}s")
            time.sleep(0.15)
        stdout, stderr = proc.communicate(timeout=10)
    except Exception:
        if proc.poll() is None:
            subprocess.run([docker_exe, "kill", cname], capture_output=True, timeout=10, check=False)
            proc.kill()
        raise

    combined_low = f"{stdout or ''}\n{stderr or ''}".lower()
    if proc.returncode != 0:
        if "out of memory" in combined_low or "cuda error: out of memory" in combined_low:
            raise VdaCudaOomError(f"VDA GPU worker CUDA OOM: {(stderr or stdout or '').strip()[:500]}")
        raise RuntimeError(
            f"VDA GPU worker exited with code {proc.returncode}: {(stderr or stdout or '').strip()[:500]}"
        )

    if not out_abs.is_file() or out_abs.stat().st_size < 128:
        raise RuntimeError(f"VDA GPU worker succeeded without writing disparity file: {out_abs}")

    summary: Dict[str, Any] = {"ok": True}
    for line in reversed((stdout or "").splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                summary = json.loads(s)
                break
            except Exception:
                pass
    return summary


def prepare_control_video_with_meta(
    padded_src_video: Path,
    cache_dir: Path,
    chunk_index: int,
    control_mode: str,
    fps: float,
    canny_low: float = 0.22,
    canny_high: float = 0.55,
    allow_download: bool = True,
    raise_on_oom: bool = False,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[Path, bool, str]:
    """
    Prepare and cache a precomputed control video for `depth`, `canny_depth`,
    `vda_depth`, or `vda_canny_depth` modes.

    Returns `(video_path_to_stage, is_precomputed_control, effective_mode_used)`.
    Gracefully falls back:
      `vda_depth` -> `depth` (CPU DAV2 ONNX) -> `canny` (ComfyUI core Canny)
      `vda_canny_depth` -> `canny_depth` (CPU DAV2 ONNX) -> `canny`
    """
    mode = str(control_mode or "canny").strip().lower()
    if mode not in ("depth", "canny_depth", "vda_depth", "vda_canny_depth"):
        return padded_src_video, False, "canny"
    if not padded_src_video.is_file():
        return padded_src_video, False, "canny"

    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_mp4 = get_control_cache_path(
        padded_src_video,
        cache_dir,
        chunk_index,
        mode,
        canny_low=canny_low,
        canny_high=canny_high,
    )
    if cached_mp4 is not None and cached_mp4.is_file() and cached_mp4.stat().st_size > 1024:
        return cached_mp4, True, mode

    if mode in VDA_CONTROL_MODES:
        fallback_mode = "canny_depth" if mode == "vda_canny_depth" else "depth"
        docker_ok, image_present = check_vda_worker_image()
        ckpt = (
            model_cache.ensure_model_file("video_depth_anything_vits", allow_download=allow_download)
            if (docker_ok and image_present)
            else None
        )
        if docker_ok and image_present and ckpt is not None:
            tmp_npy = cache_dir / f".vda_tmp_{chunk_index:04d}_{uuid.uuid4().hex[:8]}.npy"
            try:
                run_vda_docker_worker(
                    padded_src_video=padded_src_video,
                    out_npy_path=tmp_npy,
                    checkpoint_path=ckpt,
                    cancel_event=cancel_event,
                )
                disparity_stack = np.load(str(tmp_npy))
                frames = media.extract_frames_rgb(padded_src_video)
                if frames:
                    ctrl_frames = build_vda_control_frames(
                        frames,
                        disparity_stack,
                        control_mode=mode,
                        canny_low=canny_low,
                        canny_high=canny_high,
                    )
                    if ctrl_frames and cached_mp4 is not None:
                        tmp_mp4 = cached_mp4.with_suffix(".tmp.mp4")
                        media.write_frames_mp4(ctrl_frames, tmp_mp4, fps=fps, crf=14)
                        tmp_mp4.replace(cached_mp4)
                        return cached_mp4, True, mode
            except VdaCudaOomError:
                if raise_on_oom:
                    raise
                logger.warning("VDA GPU worker hit CUDA OOM for chunk %s; falling back to %s", chunk_index, fallback_mode)
            except Exception as exc:
                if cancel_event is not None and cancel_event.is_set():
                    raise
                logger.warning("VDA GPU worker failed for chunk %s (%s); falling back to %s", chunk_index, exc, fallback_mode)
            finally:
                try:
                    if tmp_npy.exists():
                        tmp_npy.unlink()
                except Exception:
                    pass
        else:
            logger.info(
                "VDA worker unavailable (docker=%s, image=%s, ckpt=%s); falling back from %s to %s",
                docker_ok,
                image_present,
                ckpt is not None,
                mode,
                fallback_mode,
            )

        return prepare_control_video_with_meta(
            padded_src_video=padded_src_video,
            cache_dir=cache_dir,
            chunk_index=chunk_index,
            control_mode=fallback_mode,
            fps=fps,
            canny_low=canny_low,
            canny_high=canny_high,
            allow_download=allow_download,
            raise_on_oom=False,
            cancel_event=cancel_event,
        )

    frames = media.extract_frames_rgb(padded_src_video)
    if not frames:
        return padded_src_video, False, "canny"

    ctrl_frames = build_temporal_depth_frames(
        frames,
        control_mode=mode,
        canny_low=canny_low,
        canny_high=canny_high,
        allow_download=allow_download,
    )
    if not ctrl_frames or cached_mp4 is None:
        return padded_src_video, False, "canny"

    tmp_mp4 = cached_mp4.with_suffix(".tmp.mp4")
    media.write_frames_mp4(ctrl_frames, tmp_mp4, fps=fps, crf=14)
    tmp_mp4.replace(cached_mp4)
    return cached_mp4, True, mode


def prepare_control_video(
    padded_src_video: Path,
    cache_dir: Path,
    chunk_index: int,
    control_mode: str,
    fps: float,
    canny_low: float = 0.22,
    canny_high: float = 0.55,
    allow_download: bool = True,
) -> Tuple[Path, bool]:
    """
    Backward-compatible wrapper returning `(video_path_to_stage, is_precomputed_control)`.
    """
    path, is_pre, _ = prepare_control_video_with_meta(
        padded_src_video=padded_src_video,
        cache_dir=cache_dir,
        chunk_index=chunk_index,
        control_mode=control_mode,
        fps=fps,
        canny_low=canny_low,
        canny_high=canny_high,
        allow_download=allow_download,
    )
    return path, is_pre
