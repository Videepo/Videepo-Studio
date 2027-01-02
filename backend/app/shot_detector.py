from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import cv2
import numpy as np

from . import model_cache

_TN_LOCK = threading.Lock()
_TN_SESSION: Any = None
_TN_INPUT_NAME: Optional[str] = None
_TN_FAILED_ONCE: bool = False


def _get_transnet_session(allow_download: bool = True) -> Tuple[Any, Optional[str]]:
    global _TN_SESSION, _TN_INPUT_NAME, _TN_FAILED_ONCE
    if _TN_SESSION is not None:
        return _TN_SESSION, _TN_INPUT_NAME
    if _TN_FAILED_ONCE and not model_cache.is_model_cached("transnetv2_onnx"):
        return None, None

    with _TN_LOCK:
        if _TN_SESSION is not None:
            return _TN_SESSION, _TN_INPUT_NAME
        try:
            import onnxruntime as ort
        except Exception:
            _TN_FAILED_ONCE = True
            return None, None

        model_path = model_cache.ensure_model_file("transnetv2_onnx", allow_download=allow_download)
        if model_path is None:
            _TN_FAILED_ONCE = True
            return None, None

        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, min(8, os.cpu_count() or 4))
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            _TN_SESSION = sess
            _TN_INPUT_NAME = inp_name
            _TN_FAILED_ONCE = False
            return _TN_SESSION, _TN_INPUT_NAME
        except Exception:
            _TN_FAILED_ONCE = True
            return None, None


def is_transnet_available(allow_download: bool = False) -> bool:
    sess, _ = _get_transnet_session(allow_download=allow_download)
    return sess is not None


def predictions_to_scenes(
    single_frame_preds: np.ndarray,
    fps: float,
    threshold: float = 0.5,
    min_scene_frames: int = 17,
) -> List[Tuple[float, float]]:
    """
    Convert per-frame TransNetV2 single-frame cut probabilities (in [0, 1]) into
    chronological `(start_sec, end_sec)` scene intervals while enforcing `min_scene_frames`.
    """
    n = int(single_frame_preds.size)
    if n <= 0:
        return []
    safe_fps = max(float(fps), 1.0)
    # Defensive clamp: if user switched from PySceneDetect (threshold=3.0) without editing, use 0.5
    prob_thresh = float(threshold) if (0.05 <= float(threshold) <= 0.99) else 0.5
    min_len = max(1, int(min_scene_frames))

    binary = (single_frame_preds > prob_thresh).astype(np.uint8)
    # TransNetV2 marks the LAST frame of each shot as 1 (cut occurs between i and i+1).
    # Collapse contiguous runs of 1s (gradual transitions) to a single cut boundary at the end of the run.
    cut_starts: List[int] = [0]
    i = 0
    while i < n:
        if binary[i] == 1:
            j = i
            while j + 1 < n and binary[j + 1] == 1:
                j += 1
            next_start = j + 1
            if next_start < n and (next_start - cut_starts[-1]) >= min_len:
                cut_starts.append(next_start)
            i = j + 1
        else:
            i += 1

    # Merge a tiny trailing shard into the previous scene if shorter than min_scene_frames
    if len(cut_starts) > 1 and (n - cut_starts[-1]) < min_len:
        cut_starts.pop()

    scenes: List[Tuple[float, float]] = []
    for idx, s_f in enumerate(cut_starts):
        e_f = cut_starts[idx + 1] if (idx + 1 < len(cut_starts)) else n
        s_sec = s_f / safe_fps
        e_sec = e_f / safe_fps
        if e_sec > s_sec + 0.04:
            scenes.append((s_sec, e_sec))

    if not scenes:
        scenes.append((0.0, max(n / safe_fps, 0.5)))
    return scenes


def detect_scenes_transnetv2(
    video_path: Path,
    threshold: float = 0.5,
    min_scene_frames: int = 17,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    allow_download: bool = True,
) -> Optional[Tuple[List[Tuple[float, float]], np.ndarray, float]]:
    """
    Run TransNetV2 ONNX neural shot boundary detection strictly on CPU (0 VRAM).
    Returns `(scenes, all_frame_transition_probs, source_fps)` or `None` if unavailable
    so caller can seamlessly fall back to PySceneDetect.
    """
    sess, inp_name = _get_transnet_session(allow_download=allow_download)
    if sess is None or not inp_name:
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for TransNetV2: {video_path}")

    small_frames: List[np.ndarray] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        est_total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        idx = 0
        while True:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Split canceled by user")
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            small = cv2.resize(rgb, (48, 27), interpolation=cv2.INTER_AREA)
            small_frames.append(small)
            idx += 1
            if progress_cb and (idx % 250 == 0):
                progress_cb(min(idx, est_total), est_total * 2, f"TransNetV2 decoding frames ({idx}/{est_total})...")
    finally:
        cap.release()

    n_frames = len(small_frames)
    if n_frames == 0:
        return None

    frames_arr = np.stack(small_frames, axis=0)  # (N, 27, 48, 3) uint8
    # Official TransNetV2 sliding-window padding: 25 frames before start, 25+rem after end, stride=50, window=100
    no_padded_frames_start = 25
    no_padded_frames_end = 25 + (50 - (n_frames % 50 if n_frames % 50 != 0 else 50))
    start_pad = np.repeat(frames_arr[:1], no_padded_frames_start, axis=0)
    end_pad = np.repeat(frames_arr[-1:], no_padded_frames_end, axis=0)
    padded = np.concatenate([start_pad, frames_arr, end_pad], axis=0)

    n_windows = max(1, (len(padded) - 100) // 50 + 1)
    single_preds: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []

    for w_idx in range(n_windows):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Split canceled by user")
        start = w_idx * 50
        window = padded[start : start + 100]
        if len(window) < 100:
            extra = np.repeat(window[-1:], 100 - len(window), axis=0)
            window = np.concatenate([window, extra], axis=0)
        # TransNetV2 ONNX expects float32 in 0..255 range, shape (1, 100, 27, 48, 3)
        batch = window[None, :, :, :, :].astype(np.float32)
        outputs = sess.run(None, {inp_name: batch})
        s_out = np.asarray(outputs[0], dtype=np.float32).reshape(100)
        a_out = np.asarray(outputs[1], dtype=np.float32).reshape(100) if len(outputs) > 1 else s_out
        single_preds.append(s_out[25:75])
        all_preds.append(a_out[25:75])
        if progress_cb and ((w_idx + 1) % 2 == 0 or w_idx == n_windows - 1):
            progress_cb(
                n_frames + int((w_idx + 1) * n_frames / n_windows),
                n_frames * 2,
                f"TransNetV2 neural shot scan ({w_idx + 1}/{n_windows} windows)...",
            )

    single_full = np.concatenate(single_preds, axis=0)[:n_frames]
    all_full = np.concatenate(all_preds, axis=0)[:n_frames]

    scenes = predictions_to_scenes(
        single_full,
        fps=fps,
        threshold=threshold,
        min_scene_frames=min_scene_frames,
    )
    return scenes, all_full, fps
