from __future__ import annotations

import base64
import io
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

from . import chunk_coalesce, config, db, media, otio_ranges

MIN_EDGE_FRAMES = 4


def _probe_video_fps_and_frames(vid_path: Path) -> tuple[float, int]:
    ffprobe = media.find_ffprobe()
    out = subprocess.check_output(
        [
            ffprobe,
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=r_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(vid_path),
        ],
        text=True,
    )
    info = json.loads(out)
    stream = (info.get("streams") or [{}])[0]
    rate_str = str(stream.get("r_frame_rate") or "16/1")
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        fps = float(num) / max(1.0, float(den))
    else:
        fps = float(rate_str)
    nb_frames = int(stream.get("nb_read_frames") or 0)
    return fps, nb_frames


def _encode_frame_b64(frame_rgb: np.ndarray, max_width: int = 440, quality: int = 82) -> str:
    im = Image.fromarray(frame_rgb).convert("RGB")
    if im.width > max_width:
        ratio = max_width / float(im.width)
        im = im.resize((max_width, max(1, int(round(im.height * ratio)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def detect_cut_candidates(
    project_id: str,
    chunk_id: str,
    top_k: int = 4,
    min_edge_frames: int = MIN_EDGE_FRAMES,
) -> Dict[str, Any]:
    """
    Compute frame-to-frame Mean Absolute Difference (MAD) across a source chunk
    and return the top candidate hard-cut frame indices.
    """
    with db.db_conn() as conn:
        chunk = db.row_to_dict(
            conn.execute(
                "SELECT * FROM chunks WHERE id = ? AND project_id = ?",
                (chunk_id, project_id),
            ).fetchone()
        )
    if not chunk:
        raise KeyError(f"Chunk not found: {chunk_id}")

    src_av = Path(chunk["source_clip_av_path"])
    if not src_av.is_file():
        raise FileNotFoundError(f"Source clip missing: {src_av}")

    frames = media.extract_frames_rgb(src_av)
    total_frames = len(frames)
    if total_frames < min_edge_frames * 2:
        raise ValueError(
            f"Chunk #{int(chunk['chunk_index']):04d} only has {total_frames} frames "
            f"(minimum {min_edge_frames * 2} frames required to split)."
        )

    fps, _ = _probe_video_fps_and_frames(src_av)
    start_sec = float(chunk["start_sec"])
    end_sec = float(chunk["end_sec"])

    # Compute MAD for every transition (i-1 -> i)
    mad_scores: Dict[int, float] = {}
    prev = frames[0].astype(np.float32)
    for i in range(1, total_frames):
        cur = frames[i].astype(np.float32)
        mad_scores[i] = float(np.mean(np.abs(cur - prev)))
        prev = cur

    # Rank valid interior cut points with local non-maximum suppression (±2 frames)
    valid_indices = list(range(min_edge_frames, total_frames - min_edge_frames + 1))
    ranked = sorted(valid_indices, key=lambda idx: mad_scores.get(idx, 0.0), reverse=True)
    picked: List[int] = []
    for idx in ranked:
        if all(abs(idx - p) > 2 for p in picked):
            picked.append(idx)
        if len(picked) >= top_k:
            break

    candidates = [
        {
            "frame_idx": idx,
            "timestamp_sec": round(start_sec + idx / fps, 3),
            "mad_score": round(mad_scores.get(idx, 0.0), 2),
        }
        for idx in picked
    ]
    recommended = candidates[0]["frame_idx"] if candidates else (total_frames // 2)

    return {
        "chunk_id": chunk_id,
        "chunk_index": int(chunk["chunk_index"]),
        "scene_index": int(chunk["scene_index"]),
        "total_frames": total_frames,
        "fps": round(fps, 4),
        "start_sec": start_sec,
        "end_sec": end_sec,
        "min_split_frame": min_edge_frames,
        "max_split_frame": total_frames - min_edge_frames,
        "candidates": candidates,
        "recommended_frame": recommended,
        "_frames": frames,
        "_mad_scores": mad_scores,
    }


def build_split_preview(
    project_id: str,
    chunk_id: str,
    split_frame: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Build a visual before/after preview payload for splitting a chunk at `split_frame`
    (or the auto-detected top MAD candidate when `split_frame` is None).
    """
    det = detect_cut_candidates(project_id, chunk_id, top_k=4)
    frames: List[np.ndarray] = det.pop("_frames")
    mad_scores: Dict[int, float] = det.pop("_mad_scores")

    total_frames = det["total_frames"]
    min_f = det["min_split_frame"]
    max_f = det["max_split_frame"]
    chosen = int(det["recommended_frame"] if split_frame is None else split_frame)
    chosen = max(min_f, min(max_f, chosen))

    fps = det["fps"]
    start_sec = det["start_sec"]
    end_sec = det["end_sec"]
    dur_a = round(chosen / fps, 3)
    split_sec = round(start_sec + dur_a, 3)
    dur_b = round(max(0.05, end_sec - split_sec), 3)

    return {
        **det,
        "split_frame": chosen,
        "split_sec": split_sec,
        "mad_score": round(mad_scores.get(chosen, 0.0), 2),
        # A large adjacent difference also occurs in a whip-pan or flash. Reuse
        # already-decoded preview frames; k is the first frame of part B.
        "requires_review": True,
        "consecutive_frames": [
            {"frame_idx": i, "data_url": _encode_frame_b64(frames[i], max_width=224)}
            for i in range(max(0, chosen - 3), min(total_frames, chosen + 3))
        ],
        "part_a": {
            "frames": chosen,
            "start_sec": start_sec,
            "end_sec": split_sec,
            "duration_sec": dur_a,
            "last_frame_idx": chosen - 1,
            "last_frame_data_url": _encode_frame_b64(frames[chosen - 1]),
        },
        "part_b": {
            "frames": total_frames - chosen,
            "start_sec": split_sec,
            "end_sec": end_sec,
            "duration_sec": dur_b,
            "first_frame_idx": chosen,
            "first_frame_data_url": _encode_frame_b64(frames[chosen]),
        },
    }


def build_cut_evidence_strip(
    project_id: str,
    chunk_id: str,
    out_path: Path,
    top_k: int = 3,
) -> tuple[Optional[Path], Optional[Dict[str, Any]]]:
    """
    Render a labeled side-by-side contact strip of top MAD cut candidates
    (`f{k-1} BEFORE` | `f{k} AFTER`) for the Vision Director to confirm the exact cut frame.
    """
    try:
        det = detect_cut_candidates(project_id, chunk_id, top_k=top_k)
    except Exception:
        return None, None

    frames: List[np.ndarray] = det.pop("_frames")
    det.pop("_mad_scores", None)
    cands = det.get("candidates") or []
    if not cands:
        return None, det

    tw, th = 400, 260
    rows = len(cands)
    canvas = Image.new("RGB", (2 * tw, rows * (th + 26)), (14, 16, 24))
    draw = ImageDraw.Draw(canvas)
    for r, cand in enumerate(cands):
        fidx = int(cand["frame_idx"])
        mad = cand["mad_score"]
        ts = cand["timestamp_sec"]
        y = r * (th + 26)
        for c, (img_idx, lbl) in enumerate(
            [
                (fidx - 1, f"CANDIDATE cut@{fidx}: BEFORE f{fidx - 1:02d}"),
                (fidx, f"AFTER f{fidx:02d} ({ts:.2f}s, MAD={mad})"),
            ]
        ):
            x = c * tw
            im = Image.fromarray(frames[img_idx]).convert("RGB")
            im.thumbnail((tw - 6, th - 6))
            canvas.paste(im, (x + (tw - im.width) // 2, y + 22 + (th - im.height) // 2))
            draw.text((x + 8, y + 4), lbl[:54], fill=(240, 245, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=88)
    return out_path, det


def execute_chunk_split(
    project_id: str,
    chunk_id: str,
    split_frame: int,
    preserve_part_a_takes: bool = True,
) -> Dict[str, Any]:
    """
    Atomically split a single chunk into two frame-exact contiguous chunks at `split_frame`:
      - Part A keeps `chunk_id` and frames `[0 .. split_frame - 1]`
      - Part B gets a new `chk_*` ID at `chunk_index + 1` with frames `[split_frame .. N - 1]`
      - Downstream `chunk_index`, `scene_index`, `jobs`, `character_sightings`, `merges`,
        and `chunk_source_links` stay 100% consistent.
    """
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise KeyError(f"Project not found: {project_id}")
        if chunk_coalesce.has_active_project_jobs(conn, project_id):
            raise PermissionError("Cannot split chunks while jobs are queued or running for this project.")
        chunk = db.row_to_dict(
            conn.execute(
                "SELECT * FROM chunks WHERE id = ? AND project_id = ?",
                (chunk_id, project_id),
            ).fetchone()
        )
        if not chunk:
            raise KeyError(f"Chunk not found: {chunk_id}")

    src_av = Path(chunk["source_clip_av_path"])
    if not src_av.is_file():
        raise FileNotFoundError(f"Source clip missing: {src_av}")
    src_raw = Path(chunk["source_clip_raw_path"]) if chunk.get("source_clip_raw_path") else None

    fps, actual_total = _probe_video_fps_and_frames(src_av)
    if actual_total < MIN_EDGE_FRAMES * 2:
        raise ValueError(f"Chunk has only {actual_total} frames (minimum {MIN_EDGE_FRAMES * 2} required).")
    if split_frame < MIN_EDGE_FRAMES or split_frame > actual_total - MIN_EDGE_FRAMES:
        raise ValueError(
            f"split_frame={split_frame} out of safe range [{MIN_EDGE_FRAMES}, {actual_total - MIN_EDGE_FRAMES}]."
        )

    start_sec = float(chunk["start_sec"])
    end_sec = float(chunk["end_sec"])
    dur_a = round(split_frame / fps, 3)
    split_sec = round(start_sec + dur_a, 3)
    dur_b = round(max(0.05, end_sec - split_sec), 3)
    expected_a = split_frame
    expected_b = actual_total - split_frame
    fps_int = max(1, int(round(fps)))

    part_b_id = db.new_id("chk")
    chunks_dir = src_av.parent
    chunks_dir.mkdir(parents=True, exist_ok=True)
    suffix = db.new_id("sp")[-6:]

    a_av = chunks_dir / f"chunk_{chunk_id}_spA_{suffix}_av.mp4"
    a_raw = chunks_dir / f"chunk_{chunk_id}_spA_{suffix}_raw.mp4"
    a_kf = chunks_dir / f"chunk_{chunk_id}_spA_{suffix}_kf.png"

    b_av = chunks_dir / f"chunk_{part_b_id}_av.mp4"
    b_raw = chunks_dir / f"chunk_{part_b_id}_raw.mp4"
    b_kf = chunks_dir / f"chunk_{part_b_id}_kf.png"

    ffmpeg = media.find_ffmpeg()

    # Step 1: Frame-exact media slicing outside DB lock (monotonic PTS prevents dropped frames)
    subprocess.check_call(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src_av),
            "-vf", f"trim=start_frame=0:end_frame={split_frame},setpts=N/({fps_int}*TB)",
            "-af", f"atrim=start=0:end={dur_a},asetpts=PTS-STARTPTS",
            "-r", str(fps_int),
            "-c:v", "libx264", "-crf", "16", "-preset", "fast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            str(a_av),
        ]
    )
    subprocess.check_call(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src_av),
            "-vf", f"trim=start_frame={split_frame},setpts=N/({fps_int}*TB)",
            "-af", f"atrim=start={dur_a},asetpts=PTS-STARTPTS",
            "-r", str(fps_int),
            "-c:v", "libx264", "-crf", "16", "-preset", "fast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            str(b_av),
        ]
    )

    if src_raw and src_raw.is_file():
        subprocess.check_call(
            [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(src_raw),
                "-vf", f"trim=start_frame=0:end_frame={split_frame},setpts=N/({fps_int}*TB)",
                "-r", str(fps_int),
                "-an", "-c:v", "libx264", "-crf", "16", "-preset", "fast", "-pix_fmt", "yuv420p",
                str(a_raw),
            ]
        )
        subprocess.check_call(
            [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(src_raw),
                "-vf", f"trim=start_frame={split_frame},setpts=N/({fps_int}*TB)",
                "-r", str(fps_int),
                "-an", "-c:v", "libx264", "-crf", "16", "-preset", "fast", "-pix_fmt", "yuv420p",
                str(b_raw),
            ]
        )
    else:
        a_raw = a_av
        b_raw = b_av

    subprocess.check_call(
        [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(a_av), "-frames:v", "1", str(a_kf)]
    )
    subprocess.check_call(
        [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(b_av), "-frames:v", "1", str(b_kf)]
    )

    _, fa_actual = _probe_video_fps_and_frames(a_av)
    _, fb_actual = _probe_video_fps_and_frames(b_av)
    if fa_actual != expected_a or fb_actual != expected_b:
        for p in (a_av, a_raw, a_kf, b_av, b_raw, b_kf):
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
        raise RuntimeError(
            f"Frame-exact split verification failed: got {fa_actual}+{fb_actual}, expected {expected_a}+{expected_b}"
        )

    # Step 2: Atomic DB update + non-destructive OTIO take slicing
    with db.db_conn() as conn:
        if chunk_coalesce.has_active_project_jobs(conn, project_id):
            raise PermissionError("Cannot split chunks while jobs are queued or running for this project.")
        otio_ranges.ensure_project_frame_ranges(conn, project_id)

        cur_chunk = db.row_to_dict(
            conn.execute(
                "SELECT * FROM chunks WHERE id = ? AND project_id = ?",
                (chunk_id, project_id),
            ).fetchone()
        )
        if not cur_chunk:
            raise KeyError(f"Chunk disappeared during split: {chunk_id}")

        c_in, _ = otio_ranges.get_chunk_frame_range(cur_chunk)
        mid_f = c_in + fa_actual
        c_out = mid_f + fb_actual
        old_end_f = int(cur_chunk.get("source_out_frame") or c_out)
        delta_total_f = c_out - old_end_f

        act_vt_row = conn.execute(
            "SELECT * FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
            (chunk_id,),
        ).fetchone()
        act_vt = dict(act_vt_row) if act_vt_row else None

        all_before = conn.execute(
            "SELECT id, chunk_index FROM chunks WHERE project_id = ? ORDER BY chunk_index ASC",
            (project_id,),
        ).fetchall()
        before_count = len(all_before)
        idx_a = int(cur_chunk["chunk_index"])
        scene_a = int(cur_chunk["scene_index"])
        idx_b = idx_a + 1
        scene_b = scene_a + 1

        # Two-pass shift of downstream chunk_index to avoid UNIQUE(project_id, chunk_index) collisions
        conn.execute(
            "UPDATE chunks SET chunk_index = chunk_index + 100000 WHERE project_id = ? AND chunk_index > ?",
            (project_id, idx_a),
        )
        conn.execute(
            "UPDATE chunks SET chunk_index = chunk_index - 99999 WHERE project_id = ? AND chunk_index > 100000",
            (project_id,),
        )
        conn.execute(
            "UPDATE chunks SET scene_index = scene_index + 1 WHERE project_id = ? AND scene_index > ?",
            (project_id, scene_a),
        )
        if delta_total_f != 0:
            conn.execute(
                """
                UPDATE chunks
                SET source_in_frame = source_in_frame + ?, source_out_frame = source_out_frame + ?
                WHERE project_id = ? AND chunk_index > ? AND source_in_frame IS NOT NULL
                """,
                (delta_total_f, delta_total_f, project_id, idx_b),
            )

        # Update Part A
        kf_offset_a = int(cur_chunk.get("keyframe_frame_offset") or 0)
        if kf_offset_a >= fa_actual:
            kf_offset_a = 0
        conn.execute(
            """
            UPDATE chunks
            SET end_sec = ?,
                duration_sec = ?,
                original_frame_count = ?,
                source_in_frame = ?,
                source_out_frame = ?,
                source_clip_av_path = ?,
                source_clip_raw_path = ?,
                source_keyframe_path = ?,
                keyframe_frame_offset = ?
            WHERE id = ?
            """,
            (split_sec, dur_a, fa_actual, c_in, mid_f, str(a_av), str(a_raw), str(a_kf), kf_offset_a, chunk_id),
        )
        if not preserve_part_a_takes:
            conn.execute("UPDATE keyframe_takes SET is_active = 0 WHERE chunk_id = ?", (chunk_id,))
            conn.execute("UPDATE video_takes SET is_active = 0 WHERE chunk_id = ?", (chunk_id,))

        # Insert clean Part B inheriting non-take structural columns
        insert_row = dict(cur_chunk)
        insert_row["id"] = part_b_id
        insert_row["chunk_index"] = idx_b
        insert_row["scene_index"] = scene_b
        insert_row["sub_chunk_index"] = 0
        insert_row["sub_chunk_count"] = 1
        insert_row["start_sec"] = split_sec
        insert_row["end_sec"] = end_sec
        insert_row["duration_sec"] = dur_b
        insert_row["original_frame_count"] = fb_actual
        insert_row["source_in_frame"] = mid_f
        insert_row["source_out_frame"] = c_out
        insert_row["source_clip_av_path"] = str(b_av)
        insert_row["source_clip_raw_path"] = str(b_raw)
        insert_row["source_keyframe_path"] = str(b_kf)
        insert_row["keyframe_frame_offset"] = 0

        for reset_col, reset_val in (
            ("style_prompt", ""),
            ("style_negative_prompt", ""),
            ("video_prompt", ""),
            ("video_negative_prompt", ""),
            ("dialogue_segments_json", "[]"),
            ("params_json", "{}"),
            ("look_ref_chunk_id", None),
            ("flf2v_end_asset_id", None),
            ("keyframe_direct_asset_id", None),
            ("processing_policy", "render"),
            ("processing_policy_reason", ""),
            ("intro_unique_lock", 0),
        ):
            if reset_col in insert_row:
                insert_row[reset_col] = reset_val

        col_names = list(insert_row.keys())
        placeholders = ", ".join("?" for _ in col_names)
        conn.execute(
            f"INSERT INTO chunks ({', '.join(col_names)}) VALUES ({placeholders})",
            [insert_row[k] for k in col_names],
        )

        # Non-destructively slice active rendered video_take across Part A [c_in, mid_f) and Part B [mid_f, c_out)
        if preserve_part_a_takes and act_vt and act_vt.get("file_path"):
            t_in, t_out = otio_ranges.get_take_frame_range(cur_chunk, act_vt)
            take_p = config.resolve_storage_path(act_vt["file_path"]) or Path(act_vt["file_path"])
            if take_p.is_file():
                work_dir_p = Path(proj["work_dir"])
                out_dir_a = work_dir_p / "rendered_clips" / f"chunk_{chunk_id}_otio"
                out_dir_b = work_dir_p / "rendered_clips" / f"chunk_{part_b_id}_otio"
                dst_vt_a = out_dir_a / f"take_spA_{suffix}.mp4"
                dst_vt_b = out_dir_b / f"take_spB_{suffix}.mp4"
                dst_kf_b = work_dir_p / "styled_keyframes" / f"chunk_{part_b_id}" / f"take_spB_{suffix}.png"
                now_ts = db.utc_now()
                base_vp = db.parse_json_col(act_vt.get("params_json"), {})

                res_a = otio_ranges.slice_video_take_for_subrange(
                    take_p, t_in, t_out, c_in, mid_f, dst_vt_a, fps=fps, audio_src_mp4=a_av
                )
                conn.execute("UPDATE video_takes SET is_active = 0 WHERE chunk_id = ?", (chunk_id,))
                if res_a is not None:
                    max_va = int(
                        (conn.execute("SELECT COALESCE(MAX(version), 0) AS mv FROM video_takes WHERE chunk_id = ?", (chunk_id,)).fetchone() or {"mv": 0})["mv"]
                    )
                    conn.execute(
                        """
                        INSERT INTO video_takes (
                            id, chunk_id, version, model_id, file_path, keyframe_take_id,
                            prompt_used, neg_prompt_used, params_json, source_in_frame, source_out_frame,
                            is_favorite, is_active, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 1, ?)
                        """,
                        (
                            db.new_id("vdt"),
                            chunk_id,
                            max_va + 1,
                            act_vt.get("model_id") or "minimax_h3",
                            str(dst_vt_a),
                            act_vt.get("keyframe_take_id"),
                            act_vt.get("prompt_used") or "",
                            act_vt.get("neg_prompt_used") or "",
                            json.dumps({**base_vp, "otio_op": "split_part_a", "source_take_id": act_vt["id"]}),
                            res_a[0],
                            res_a[1],
                            now_ts,
                        ),
                    )

                res_b = otio_ranges.slice_video_take_for_subrange(
                    take_p, t_in, t_out, mid_f, c_out, dst_vt_b, fps=fps, audio_src_mp4=b_av, first_frame_png=dst_kf_b
                )
                if res_b is not None:
                    kf_b_id: Optional[str] = None
                    if res_b[0] == mid_f and dst_kf_b.is_file():
                        kf_b_id = db.new_id("kft")
                        conn.execute(
                            """
                            INSERT INTO keyframe_takes (
                                id, chunk_id, version, model_id, file_path, prompt_used, neg_prompt_used,
                                params_json, sheet_ids_json, source_type, is_favorite, is_active, created_at
                            ) VALUES (?, ?, 1, ?, ?, ?, '', '{}', '[]', 'chained', 0, 1, ?)
                            """,
                            (kf_b_id, part_b_id, act_vt.get("model_id") or "minimax_h3", str(dst_kf_b), act_vt.get("prompt_used") or "", now_ts),
                        )
                    conn.execute(
                        """
                        INSERT INTO video_takes (
                            id, chunk_id, version, model_id, file_path, keyframe_take_id,
                            prompt_used, neg_prompt_used, params_json, source_in_frame, source_out_frame,
                            is_favorite, is_active, created_at
                        ) VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, 0, 1, ?)
                        """,
                        (
                            db.new_id("vdt"),
                            part_b_id,
                            act_vt.get("model_id") or "minimax_h3",
                            str(dst_vt_b),
                            kf_b_id,
                            act_vt.get("prompt_used") or "",
                            act_vt.get("neg_prompt_used") or "",
                            json.dumps({**base_vp, "otio_op": "split_part_b", "source_take_id": act_vt["id"]}),
                            res_b[0],
                            res_b[1],
                            now_ts,
                        ),
                    )

        # Keep downstream chunk_index references aligned in jobs, sightings, and merges
        conn.execute(
            "UPDATE jobs SET chunk_index = chunk_index + 1 WHERE project_id = ? AND chunk_index > ?",
            (project_id, idx_a),
        )
        conn.execute(
            "UPDATE character_sightings SET chunk_index = chunk_index + 1 WHERE project_id = ? AND chunk_index > ?",
            (project_id, idx_a),
        )

        merge_rows = conn.execute(
            "SELECT id, chunk_indices_json FROM merges WHERE project_id = ?",
            (project_id,),
        ).fetchall()
        for mr in merge_rows:
            old_indices = db.parse_json_col(mr["chunk_indices_json"], [])
            if not old_indices:
                continue
            new_indices: List[int] = []
            for oidx in old_indices:
                oi = int(oidx)
                if oi < idx_a:
                    new_indices.append(oi)
                elif oi == idx_a:
                    new_indices.append(idx_a)
                    new_indices.append(idx_b)
                else:
                    new_indices.append(oi + 1)
            if new_indices != old_indices:
                is_contig = 1 if (
                    len(new_indices) <= 1
                    or all(new_indices[i] == new_indices[i - 1] + 1 for i in range(1, len(new_indices)))
                ) else 0
                conn.execute(
                    "UPDATE merges SET chunk_indices_json = ?, is_contiguous = ? WHERE id = ?",
                    (json.dumps(new_indices), is_contig, mr["id"]),
                )

        # Re-parent any intro/source links that pointed past split_frame on chunk_id
        now = db.utc_now()
        try:
            conn.execute(
                """
                UPDATE chunk_source_links
                SET parent_chunk_id = ?, offset_frames = offset_frames - ?,
                    source_parent_take_id = NULL, updated_at = ?
                WHERE parent_chunk_id = ? AND offset_frames >= ?
                """,
                (part_b_id, fa_actual, now, chunk_id, fa_actual),
            )
        except Exception:
            pass

        conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id))
        after_count = before_count + 1

    # Best-effort filmstrip cache cleanup
    chunk_coalesce._cleanup_stale_caches(Path(proj["work_dir"]), [idx_a, idx_b])

    return {
        "project_id": project_id,
        "split_frame": split_frame,
        "split_sec": split_sec,
        "part_a_chunk_id": chunk_id,
        "part_b_chunk_id": part_b_id,
        "part_a_index": idx_a,
        "part_b_index": idx_b,
        "part_a_frames": fa_actual,
        "part_b_frames": fb_actual,
        "before_chunk_count": before_count,
        "after_chunk_count": after_count,
    }
