"""
Phase B — OpenTimelineIO-inspired Master Frame Range Tracking & Non-Destructive Take Operations.

Tracks `[source_in_frame, source_out_frame)` (in project `effective_fps` master timeline frame coordinates)
independently on `chunks` (editorial shots) and `video_takes` (rendered media extents) so that:
  - Splitting a rendered chunk slices its active video take cleanly across Part A and Part B without losing GPU work.
  - Merging adjacent chunks or shifting a chunk boundary non-destructively concatenates full-coverage takes
    or preserves partial-coverage takes (`is_partial=True`) for 1-click delta rendering ("OTIO Partial Extend").
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from . import config, media


def ensure_project_frame_ranges(conn: Any, project_id: str) -> None:
    """
    Ensure every chunk and video_take in `project_id` carries contiguous master timeline
    coordinates `[source_in_frame, source_out_frame)`. Preserves already-populated partial
    take ranges (`video_takes` where both `source_in_frame` and `source_out_frame` exist).
    """
    rows = conn.execute(
        """
        SELECT id, original_frame_count, source_in_frame, source_out_frame
        FROM chunks
        WHERE project_id = ?
        ORDER BY chunk_index ASC
        """,
        (project_id,),
    ).fetchall()
    if not rows:
        return

    cur = 0
    range_by_cid: Dict[str, Tuple[int, int]] = {}
    for r in rows:
        cid = r["id"]
        n = max(1, int(r["original_frame_count"] or 1))
        in_f = cur
        out_f = cur + n
        cur = out_f
        range_by_cid[cid] = (in_f, out_f)
        if r["source_in_frame"] != in_f or r["source_out_frame"] != out_f:
            conn.execute(
                "UPDATE chunks SET source_in_frame = ?, source_out_frame = ? WHERE id = ?",
                (in_f, out_f, cid),
            )

    cids = list(range_by_cid.keys())
    ph = ",".join("?" for _ in cids)
    vt_rows = conn.execute(
        f"""
        SELECT id, chunk_id, source_in_frame, source_out_frame
        FROM video_takes
        WHERE chunk_id IN ({ph}) AND (source_in_frame IS NULL OR source_out_frame IS NULL)
        """,
        cids,
    ).fetchall()
    for vr in vt_rows:
        c_in, c_out = range_by_cid[vr["chunk_id"]]
        conn.execute(
            "UPDATE video_takes SET source_in_frame = ?, source_out_frame = ? WHERE id = ?",
            (c_in, c_out, vr["id"]),
        )


def backfill_all_projects_frame_ranges(conn: Any) -> None:
    """Idempotently backfill NULL master frame ranges across all existing projects during `init_db()`."""
    proj_rows = conn.execute(
        """
        SELECT DISTINCT project_id FROM chunks
        WHERE source_in_frame IS NULL OR source_out_frame IS NULL
        """
    ).fetchall()
    touched = {r["project_id"] for r in proj_rows if r["project_id"]}
    vt_missing = conn.execute(
        """
        SELECT DISTINCT c.project_id
        FROM video_takes vt
        JOIN chunks c ON c.id = vt.chunk_id
        WHERE vt.source_in_frame IS NULL OR vt.source_out_frame IS NULL
        """
    ).fetchall()
    for r in vt_missing:
        if r["project_id"]:
            touched.add(r["project_id"])
    for pid in sorted(touched):
        ensure_project_frame_ranges(conn, pid)


def get_chunk_frame_range(chunk: Dict[str, Any]) -> Tuple[int, int]:
    orig_n = max(1, int(chunk.get("original_frame_count") or 1))
    raw_in = chunk.get("source_in_frame")
    raw_out = chunk.get("source_out_frame")
    if raw_in is not None and raw_out is not None and int(raw_out) > int(raw_in):
        return int(raw_in), int(raw_out)
    c_in = int(raw_in) if raw_in is not None else 0
    return c_in, c_in + orig_n


def get_take_frame_range(chunk: Dict[str, Any], take: Dict[str, Any]) -> Tuple[int, int]:
    c_in, c_out = get_chunk_frame_range(chunk)
    t_in = take.get("source_in_frame")
    t_out = take.get("source_out_frame")
    if t_in is not None and t_out is not None and int(t_out) > int(t_in):
        return int(t_in), int(t_out)
    return c_in, c_out


def compute_chunk_take_coverage(
    chunk: Dict[str, Any],
    take: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Compute how much of `chunk`'s `[source_in_frame, source_out_frame)` is covered by `take`.
    Returns structured OTIO coverage metadata used by the Inspector UI, Director Chat, and Partial Extend.
    """
    if not take:
        return None
    c_in, c_out = get_chunk_frame_range(chunk)
    orig_n = max(1, c_out - c_in)
    t_in, t_out = get_take_frame_range(chunk, take)
    ov_in = max(c_in, t_in)
    ov_out = min(c_out, t_out)
    cov_frames = max(0, ov_out - ov_in)
    local_s = max(0, ov_in - c_in) if cov_frames > 0 else 0
    local_e = min(orig_n, ov_out - c_in) if cov_frames > 0 else 0
    missing_head = local_s if cov_frames > 0 else orig_n
    missing_tail = max(0, orig_n - local_e) if cov_frames > 0 else 0
    is_complete = cov_frames >= orig_n and missing_head == 0 and missing_tail == 0
    is_partial = 0 < cov_frames < orig_n
    return {
        "take_id": take.get("id"),
        "take_version": take.get("version"),
        "chunk_range": [c_in, c_out],
        "take_range": [t_in, t_out],
        "covered_local_range": [local_s, local_e],
        "take_trim_offset": max(0, ov_in - t_in),
        "covered_frames": cov_frames,
        "total_frames": orig_n,
        "missing_head_frames": missing_head,
        "missing_tail_frames": missing_tail,
        "is_complete": is_complete,
        "is_partial": is_partial,
    }


def _mux_rgb_frames_with_optional_audio(
    frames_rgb: Sequence[np.ndarray],
    dst_mp4: Path,
    fps: float,
    audio_src_mp4: Optional[Path] = None,
    crf: int = 16,
) -> Path:
    if not frames_rgb:
        raise ValueError("Cannot encode empty frame sequence")
    ffmpeg = media.find_ffmpeg()
    h, w = frames_rgb[0].shape[:2]
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_mp4.with_name(f"{dst_mp4.stem}.{uuid4().hex}.tmp.mp4")

    use_audio = (
        audio_src_mp4 is not None
        and audio_src_mp4.is_file()
        and media.has_audio_stream(audio_src_mp4)
    )
    cmd: List[str] = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
    ]
    if use_audio and audio_src_mp4 is not None:
        cmd.extend(["-i", str(audio_src_mp4)])
    cmd.extend([
        "-map", "0:v:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    ])
    if use_audio:
        sec = len(frames_rgb) / max(float(fps), 1.0)
        cmd.extend([
            "-map", "1:a:0?",
            "-c:a", "aac", "-b:a", "192k",
            "-af", f"apad,atrim=duration={sec:.6f}",
        ])
    else:
        cmd.append("-an")
    cmd.append(str(tmp))

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frames_rgb:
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
        raise RuntimeError(f"OTIO video mux failed: {stderr_b.decode('utf-8', errors='replace')}")
    tmp.replace(dst_mp4)
    return dst_mp4


def slice_video_take_for_subrange(
    take_mp4: Path,
    take_in: int,
    take_out: int,
    sub_in: int,
    sub_out: int,
    dst_mp4: Path,
    fps: float,
    audio_src_mp4: Optional[Path] = None,
    first_frame_png: Optional[Path] = None,
) -> Optional[Tuple[int, int]]:
    """
    Non-destructively slice `[sub_in, sub_out)` intersected with `[take_in, take_out)` from `take_mp4`
    into `dst_mp4` (muxing `audio_src_mp4` when full-span aligned). Optionally saves frame 0 of the slice
    to `first_frame_png` so a newly split Part B immediately gets a matching stylized keyframe.
    """
    resolved = config.resolve_storage_path(take_mp4) or take_mp4
    if not resolved.is_file():
        return None
    ov_in = max(int(take_in), int(sub_in))
    ov_out = min(int(take_out), int(sub_out))
    need = ov_out - ov_in
    if need < 1:
        return None

    frames = media.extract_frames_rgb(resolved)
    if not frames:
        return None
    offset = max(0, ov_in - int(take_in))
    sliced = frames[offset : offset + need]
    if not sliced:
        return None
    while len(sliced) < need:
        sliced.append(sliced[-1].copy())

    full_sub = (ov_in == int(sub_in) and ov_out == int(sub_out))
    _mux_rgb_frames_with_optional_audio(
        sliced,
        dst_mp4,
        fps=fps,
        audio_src_mp4=audio_src_mp4 if full_sub else None,
    )
    if first_frame_png is not None:
        first_frame_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(sliced[0]).save(first_frame_png)
    return ov_in, ov_out


def concat_contiguous_takes(
    segments: Sequence[Tuple[Path, int, int]],
    dst_mp4: Path,
    fps: float,
    target_w: int,
    target_h: int,
    audio_src_mp4: Optional[Path] = None,
) -> Optional[Tuple[int, int]]:
    """
    Non-destructively concatenate 1..N contiguous rendered take segments `[(path, seg_in, seg_out), ...]`
    into a single frame-exact MP4 covering `[segments[0].seg_in, segments[-1].seg_out)`.
    """
    if not segments:
        return None
    combined: List[np.ndarray] = []
    start_f = int(segments[0][1])
    cur_f = start_f
    for raw_p, s_in, s_out in segments:
        s_in_i, s_out_i = int(s_in), int(s_out)
        if s_in_i != cur_f or s_out_i <= s_in_i:
            return None
        resolved = config.resolve_storage_path(raw_p) or raw_p
        if not resolved.is_file():
            return None
        frs = media.extract_frames_rgb(resolved)
        if not frs:
            return None
        seg_len = s_out_i - s_in_i
        while len(frs) < seg_len:
            frs.append(frs[-1].copy())
        for fr in frs[:seg_len]:
            if fr.shape[1] != int(target_w) or fr.shape[0] != int(target_h):
                fr = cv2.resize(fr, (int(target_w), int(target_h)), interpolation=cv2.INTER_LANCZOS4)
            combined.append(fr)
        cur_f = s_out_i

    if not combined:
        return None
    full_audio = audio_src_mp4
    _mux_rgb_frames_with_optional_audio(
        combined,
        dst_mp4,
        fps=fps,
        audio_src_mp4=full_audio,
    )
    return start_f, cur_f
