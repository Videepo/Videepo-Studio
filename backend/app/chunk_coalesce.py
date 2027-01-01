from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from . import characters_service, config, db, media, otio_ranges


def has_active_project_jobs(conn, project_id: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM jobs WHERE project_id = ? AND status IN ('queued', 'running') LIMIT 1",
        (project_id,),
    ).fetchone()
    return row is not None


def _partition_subchunks(
    chunks: Sequence[Dict[str, Any]],
    max_chunk_frames: int,
) -> List[List[Dict[str, Any]]]:
    """
    Partition a contiguous run of sub-chunks into the fewest possible contiguous groups
    such that every multi-chunk group has total frames <= max_chunk_frames, while
    balancing group frame counts (minimizing max group size, then sum of squared deviations).
    """
    n = len(chunks)
    if n <= 1:
        return [list(chunks)] if n == 1 else []

    frames = [max(1, int(c.get("original_frame_count") or 1)) for c in chunks]
    prefix = [0]
    for f in frames:
        prefix.append(prefix[-1] + f)

    def span_frames(i: int, j: int) -> int:
        return prefix[j] - prefix[i]

    # Step 1: DP for minimum group count k_min[i] to partition chunks[0:i]
    # Cost tuple: (group_count, max_group_frames, sum_sq_frames)
    INF = (10**9, 10**9, 10**18)
    dp: List[Tuple[int, int, int]] = [INF] * (n + 1)
    prev: List[int] = [-1] * (n + 1)
    dp[0] = (0, 0, 0)

    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            sf = span_frames(i, j)
            # A multi-chunk group cannot exceed max_chunk_frames; a single chunk is always allowed
            if (j - i) > 1 and sf > max_chunk_frames:
                break
            g_cnt, g_max, g_sq = dp[i]
            cand = (g_cnt + 1, max(g_max, sf), g_sq + sf * sf)
            if cand < dp[j]:
                dp[j] = cand
                prev[j] = i

    groups: List[List[Dict[str, Any]]] = []
    cur = n
    while cur > 0:
        i = prev[cur]
        if i < 0:
            # Fallback shouldn't happen since single chunks are always valid
            i = cur - 1
        groups.append(list(chunks[i:cur]))
        cur = i
    groups.reverse()
    return groups


def _group_summary(scene_index: int, group: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    lead = group[0]
    absorbed = list(group[1:])
    last = group[-1]
    start_sec = float(lead["start_sec"])
    end_sec = float(last["end_sec"])
    dur_sec = max(0.05, end_sec - start_sec)
    before_frames = [int(c["original_frame_count"]) for c in group]
    after_frames = sum(before_frames)
    return {
        "scene_index": int(scene_index),
        "lead_chunk_id": lead["id"],
        "absorbed_chunk_ids": [c["id"] for c in absorbed],
        "chunk_ids": [c["id"] for c in group],
        "chunk_indices": [int(c["chunk_index"]) for c in group],
        "before_frames": before_frames,
        "after_frames": after_frames,
        "start_sec": round(start_sec, 4),
        "end_sec": round(end_sec, 4),
        "duration_sec": round(dur_sec, 4),
    }


def plan_coalesce_scenes(
    conn,
    project_id: str,
    new_max_chunk_frames: int = 161,
    exclude_scene_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    Dry-run plan for Idea 1: Coalesce multi-subchunk scenes that have 0 rendered video_takes
    under a larger max_chunk_frames cap. Never modifies any scene with rendered video takes.
    """
    proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
    if not proj:
        raise KeyError(f"Project not found: {project_id}")

    rows = conn.execute(
        "SELECT * FROM chunks WHERE project_id = ? ORDER BY chunk_index ASC",
        (project_id,),
    ).fetchall()
    chunks = [dict(r) for r in rows]
    before_count = len(chunks)

    if not chunks:
        return {
            "project_id": project_id,
            "current_max_chunk_frames": int(proj.get("max_chunk_frames") or 81),
            "new_max_chunk_frames": int(new_max_chunk_frames),
            "before_chunk_count": 0,
            "after_chunk_count": 0,
            "chunks_eliminated": 0,
            "scenes_coalesced": 0,
            "scenes_locked_rendered": 0,
            "locked_scene_indices": [],
            "groups": [],
            "modified_chunk_ids": [],
        }

    cids = [c["id"] for c in chunks]
    placeholders = ",".join("?" for _ in cids)
    vt_rows = conn.execute(
        f"SELECT DISTINCT chunk_id FROM video_takes WHERE chunk_id IN ({placeholders})",
        cids,
    ).fetchall()
    rendered_chunk_ids = {r["chunk_id"] for r in vt_rows}

    exclude_set = {int(s) for s in (exclude_scene_indices or [])}

    # Group chunks by scene_index preserving chronological order
    scenes_order: List[int] = []
    scenes_map: Dict[int, List[Dict[str, Any]]] = {}
    for c in chunks:
        sidx = int(c["scene_index"])
        if sidx not in scenes_map:
            scenes_order.append(sidx)
            scenes_map[sidx] = []
        scenes_map[sidx].append(c)

    locked_scene_indices: List[int] = []
    merge_groups: List[Dict[str, Any]] = []
    scenes_coalesced = 0
    chunks_eliminated = 0

    for sidx in scenes_order:
        cs = scenes_map[sidx]
        if len(cs) <= 1:
            continue
        if any(c["id"] in rendered_chunk_ids for c in cs):
            locked_scene_indices.append(sidx)
            continue
        if sidx in exclude_set:
            continue

        # Split into strictly contiguous chunk_index runs (defensive against manual edits)
        runs: List[List[Dict[str, Any]]] = []
        for c in cs:
            if not runs or int(c["chunk_index"]) != int(runs[-1][-1]["chunk_index"]) + 1:
                runs.append([c])
            else:
                runs[-1].append(c)

        scene_had_merge = False
        for run in runs:
            if len(run) <= 1:
                continue
            parts = _partition_subchunks(run, int(new_max_chunk_frames))
            for grp in parts:
                if len(grp) > 1:
                    merge_groups.append(_group_summary(sidx, grp))
                    chunks_eliminated += len(grp) - 1
                    scene_had_merge = True

        if scene_had_merge:
            scenes_coalesced += 1

    return {
        "project_id": project_id,
        "current_max_chunk_frames": int(proj.get("max_chunk_frames") or 81),
        "new_max_chunk_frames": int(new_max_chunk_frames),
        "before_chunk_count": before_count,
        "after_chunk_count": before_count - chunks_eliminated,
        "chunks_eliminated": chunks_eliminated,
        "scenes_coalesced": scenes_coalesced,
        "scenes_locked_rendered": len(locked_scene_indices),
        "locked_scene_indices": locked_scene_indices,
        "groups": merge_groups,
        "modified_chunk_ids": [g["lead_chunk_id"] for g in merge_groups],
    }


def validate_manual_merge_selection(
    conn,
    project_id: str,
    chunk_ids: Sequence[str],
    max_manual_frames: int = 641,
    archive_rendered_takes: bool = False,
) -> Dict[str, Any]:
    """
    Validate Idea 2: Manually merge 2-6 contiguous unrendered chunks (even across false scene cuts).
    Returns a single-group plan compatible with execute_chunk_groups_merge().
    """
    unique_ids: List[str] = []
    seen = set()
    for cid in chunk_ids:
        s = str(cid or "").strip()
        if s and s not in seen:
            seen.add(s)
            unique_ids.append(s)

    if len(unique_ids) < 2:
        raise ValueError("Select at least 2 adjacent chunks to merge.")
    if len(unique_ids) > 6:
        raise ValueError("You can merge at most 6 adjacent chunks at once.")

    placeholders = ",".join("?" for _ in unique_ids)
    rows = conn.execute(
        f"SELECT * FROM chunks WHERE project_id = ? AND id IN ({placeholders}) ORDER BY chunk_index ASC",
        [project_id, *unique_ids],
    ).fetchall()
    chunks = [dict(r) for r in rows]
    if len(chunks) != len(unique_ids):
        raise ValueError("One or more selected chunks do not belong to this project.")

    for i in range(1, len(chunks)):
        if int(chunks[i]["chunk_index"]) != int(chunks[i - 1]["chunk_index"]) + 1:
            raise ValueError(
                "Selected chunks must be strictly contiguous in the timeline "
                f"(gap between #{int(chunks[i - 1]['chunk_index']):04d} and #{int(chunks[i]['chunk_index']):04d})."
            )

    vt_rows = conn.execute(
        f"SELECT id, chunk_id FROM video_takes WHERE chunk_id IN ({placeholders})",
        unique_ids,
    ).fetchall()
    if vt_rows and not archive_rendered_takes:
        rendered_ids = {r["chunk_id"] for r in vt_rows}
        bad_labels = [f"#{int(c['chunk_index']):04d}" for c in chunks if c["id"] in rendered_ids]
        raise ValueError(
            f"Cannot merge chunks that already have rendered video takes: {', '.join(bad_labels)}."
        )

    total_frames = sum(int(c["original_frame_count"]) for c in chunks)
    if total_frames > max_manual_frames:
        raise ValueError(
            f"Combined chunk length ({total_frames} frames) exceeds the maximum safe limit of {max_manual_frames} frames."
        )

    group = _group_summary(int(chunks[0]["scene_index"]), chunks)
    warning = None
    if total_frames > 241:
        warning = (
            f"Combined chunk is {total_frames} frames ({group['duration_sec']:.1f}s), which is longer than "
            "the typical 241f LTX/Wan sweet spot."
        )

    return {
        "project_id": project_id,
        "group": group,
        "warning": warning,
    }


def cut_combined_chunk_media(
    proj: Dict[str, Any],
    lead_chunk: Dict[str, Any],
    absorbed_chunks: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Re-cut a clean combined MP4 spanning [lead.start_sec .. last.end_sec].
    Uses the master source_video_path when available, falling back to ffmpeg concat
    of existing chunk MP4 clips when the master source video is absent.
    Writes to a collision-free path `chunks/chunk_{lead_id}_av.mp4`.
    """
    ffmpeg = media.find_ffmpeg()
    work_dir = Path(proj["work_dir"])
    chunks_dir = work_dir / "chunks"
    src_kf_dir = work_dir / "source_keyframes"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    src_kf_dir.mkdir(parents=True, exist_ok=True)

    lead_id = lead_chunk["id"]
    all_chunks = [lead_chunk, *absorbed_chunks]
    start_sec = float(lead_chunk["start_sec"])
    end_sec = float(all_chunks[-1]["end_sec"])
    dur_sec = max(0.05, end_sec - start_sec)

    eff_fps = float(proj.get("effective_fps") or 16.0)
    target_w = int(proj.get("width") or 960)
    target_h = int(proj.get("height") or 720)

    vf = (
        f"fps={eff_fps:.6f},"
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
        f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2"
    )

    dst_av = chunks_dir / f"chunk_{lead_id}_av.mp4"
    tmp_av = chunks_dir / f"chunk_{lead_id}_av.tmp.mp4"

    src_video_raw = proj.get("source_video_path")
    src_video = Path(src_video_raw) if src_video_raw else None

    if src_video and src_video.is_file():
        source_has_audio = media.has_audio_stream(src_video)
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start_sec:.4f}",
            "-i", str(src_video),
            "-t", f"{dur_sec:.4f}",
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
            raise RuntimeError(f"FFmpeg combined chunk cut failed for {lead_id}: {proc.stderr}")
    else:
        # Fallback: concat existing chunk clips in order
        clip_paths: List[Path] = []
        for c in all_chunks:
            p_raw = c.get("source_clip_av_path") or c.get("source_clip_raw_path")
            p = Path(p_raw) if p_raw else None
            if not p or not p.is_file():
                raise FileNotFoundError(
                    f"Master source video is unavailable and chunk clip is missing for chunk {c['id']}."
                )
            clip_paths.append(p)

        all_have_audio = all(media.has_audio_stream(p) for p in clip_paths)
        concat_list = chunks_dir / f"concat_{lead_id}.txt"
        try:
            lines = []
            for p in clip_paths:
                escaped = str(p.resolve()).replace("'", "'\\''")
                lines.append(f"file '{escaped}'")
            concat_list.write_text("\n".join(lines), encoding="utf-8")

            cmd = [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0",
                "-i", str(concat_list),
                "-vf", vf,
                "-c:v", "libx264", "-preset", "fast", "-crf", "16",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            ]
            if all_have_audio:
                cmd.extend(["-c:a", "aac", "-b:a", "192k"])
            else:
                cmd.append("-an")
            cmd.append(str(tmp_av))
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                tmp_av.unlink(missing_ok=True)
                raise RuntimeError(f"FFmpeg concat fallback failed for {lead_id}: {proc.stderr}")
        finally:
            concat_list.unlink(missing_ok=True)

    tmp_av.replace(dst_av)

    frames = media.extract_frames_rgb(dst_av)
    if not frames:
        raise RuntimeError(f"Combined chunk {lead_id} decoded 0 frames: {dst_av}")
    orig_n = len(frames)

    # Preserve lead chunk's existing source keyframe when present on disk
    src_kf_path = lead_chunk.get("source_keyframe_path")
    kf_offset = int(lead_chunk.get("keyframe_frame_offset") or 0)
    if not src_kf_path or not Path(src_kf_path).is_file():
        dst_kf = src_kf_dir / f"chunk_{lead_id}_src.png"
        kf_img, kf_offset = media.pick_best_keyframe(frames)
        tmp_kf = dst_kf.with_suffix(".tmp.png")
        Image.fromarray(kf_img).save(tmp_kf)
        tmp_kf.replace(dst_kf)
        src_kf_path = str(dst_kf)
    else:
        kf_offset = max(0, min(kf_offset, orig_n - 1))

    return {
        "lead_chunk_id": lead_id,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "duration_sec": dur_sec,
        "original_frame_count": orig_n,
        "wan_length": media.next_wan_4n_plus_1(orig_n),
        "ltx_length": media.next_ltx_8n_plus_1(orig_n),
        "source_clip_av_path": str(dst_av),
        "source_clip_raw_path": str(dst_av),
        "source_keyframe_path": src_kf_path,
        "keyframe_frame_offset": kf_offset,
    }


def _cleanup_stale_caches(work_dir: Path, touched_old_indices: Sequence[int]) -> None:
    vision_cache = work_dir / "vision_cache"
    if vision_cache.is_dir():
        for idx in touched_old_indices:
            for p in vision_cache.glob(f"filmstrip_{int(idx):04d}_*"):
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass


def execute_chunk_groups_merge(
    project_id: str,
    groups: Sequence[Dict[str, Any]],
    update_project_max_frames: Optional[int] = None,
    archive_rendered_takes: bool = False,
) -> Dict[str, Any]:
    """
    Execute one or more planned chunk merge groups atomically and non-destructively:
      1. Cut combined MP4 media outside SQLite write lock.
      2. Inside one atomic DB transaction:
         - Re-verify no active jobs and no rendered video_takes on any touched chunk.
         - Update lead chunks, merge dialogue, union character forms & sheets (max 3),
           re-home absorbed keyframe_takes as inactive history, re-point sightings,
           character_media, look_ref_chunk_id, jobs, astra_reports, dojo_sessions.
         - Delete absorbed chunks.
         - Two-pass renumber chunks.chunk_index to 0..N-1 (avoiding UNIQUE collision).
         - Recompute sub_chunk_index & sub_chunk_count per scene_index.
         - Update jobs.chunk_index and character_sightings.chunk_index.
         - Remap merges.chunk_indices_json and merges.is_contiguous.
         - Optionally update projects.max_chunk_frames.
      3. Best-effort cleanup of stale filmstrip caches.
    """
    active_groups = [g for g in groups if g.get("absorbed_chunk_ids")]

    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise KeyError(f"Project not found: {project_id}")
        if has_active_project_jobs(conn, project_id):
            raise PermissionError("Cannot modify chunks while jobs are queued or running for this project.")

        all_rows = conn.execute(
            "SELECT * FROM chunks WHERE project_id = ? ORDER BY chunk_index ASC",
            (project_id,),
        ).fetchall()
        before_count = len(all_rows)
        chunk_by_id = {r["id"]: dict(r) for r in all_rows}

    if not active_groups:
        if update_project_max_frames is not None:
            with db.db_conn() as conn:
                conn.execute(
                    "UPDATE projects SET max_chunk_frames = ?, updated_at = ? WHERE id = ?",
                    (int(update_project_max_frames), db.utc_now(), project_id),
                )
        return {
            "project_id": project_id,
            "before_chunk_count": before_count,
            "after_chunk_count": before_count,
            "chunks_eliminated": 0,
            "groups_applied": 0,
            "modified_chunk_ids": [],
            "merges_remapped": 0,
        }

    # Step 1: Cut combined MP4s outside DB lock
    cut_results: List[Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]] = []
    touched_old_indices: List[int] = []
    for g in active_groups:
        lead_id = g["lead_chunk_id"]
        abs_ids = list(g["absorbed_chunk_ids"])
        if lead_id not in chunk_by_id:
            raise ValueError(f"Lead chunk {lead_id} no longer exists.")
        lead_c = chunk_by_id[lead_id]
        abs_cs: List[Dict[str, Any]] = []
        for aid in abs_ids:
            if aid not in chunk_by_id:
                raise ValueError(f"Absorbed chunk {aid} no longer exists.")
            abs_cs.append(chunk_by_id[aid])
        abs_cs.sort(key=lambda c: int(c["chunk_index"]))
        media_info = cut_combined_chunk_media(proj, lead_c, abs_cs)
        cut_results.append((g, lead_c, abs_cs, media_info))
        touched_old_indices.append(int(lead_c["chunk_index"]))
        touched_old_indices.extend(int(c["chunk_index"]) for c in abs_cs)

    # Step 2: Atomic DB rewrite
    merges_remapped = 0
    modified_chunk_ids: List[str] = []
    absorbed_to_lead: Dict[str, str] = {}

    with db.db_conn() as conn:
        if has_active_project_jobs(conn, project_id):
            raise PermissionError("Cannot modify chunks because a job started while preparing media.")
        otio_ranges.ensure_project_frame_ranges(conn, project_id)

        all_touched_ids: List[str] = []
        for _, lead_c, abs_cs, _ in cut_results:
            all_touched_ids.append(lead_c["id"])
            all_touched_ids.extend(c["id"] for c in abs_cs)
        t_ph = ",".join("?" for _ in all_touched_ids)
        vt_check = [
            dict(r)
            for r in conn.execute(
                f"SELECT * FROM video_takes WHERE chunk_id IN ({t_ph}) ORDER BY version ASC",
                all_touched_ids,
            ).fetchall()
        ]
        archived_takes_count = 0
        if vt_check and not archive_rendered_takes:
            raise ValueError("One or more target chunks now have rendered video takes; aborting merge.")

        fresh_ranges = {
            r["id"]: (int(r["source_in_frame"]), int(r["source_out_frame"]))
            for r in conn.execute(
                f"SELECT id, source_in_frame, source_out_frame FROM chunks WHERE id IN ({t_ph})",
                all_touched_ids,
            ).fetchall()
            if r["source_in_frame"] is not None and r["source_out_frame"] is not None
        }
        vt_by_cid: Dict[str, List[Dict[str, Any]]] = {}
        for vtr in vt_check:
            vt_by_cid.setdefault(vtr["chunk_id"], []).append(vtr)

        # Snapshot old chunk_index mapping before deletion
        old_rows = conn.execute(
            "SELECT id, chunk_index FROM chunks WHERE project_id = ?",
            (project_id,),
        ).fetchall()
        old_index_to_id = {int(r["chunk_index"]): r["id"] for r in old_rows}

        for _, lead_c, abs_cs, media_info in cut_results:
            lead_id = lead_c["id"]
            abs_ids = [c["id"] for c in abs_cs]
            abs_ph = ",".join("?" for _ in abs_ids)
            modified_chunk_ids.append(lead_id)
            for aid in abs_ids:
                absorbed_to_lead[aid] = lead_id

            # Merge dialogue text & segments chronologically
            ordered_cs = [lead_c, *abs_cs]
            dlg_parts = [str(c.get("dialogue_text") or "").strip() for c in ordered_cs]
            merged_dlg_text = " ".join(p for p in dlg_parts if p)
            merged_dlg_segs: List[Any] = []
            for c in ordered_cs:
                segs = db.parse_json_col(c.get("dialogue_segments_json"), [])
                if isinstance(segs, list):
                    merged_dlg_segs.extend(segs)

            group_in = fresh_ranges.get(lead_id, (0, int(lead_c.get("original_frame_count") or 1)))[0]
            group_out = group_in + int(media_info["original_frame_count"])

            conn.execute(
                """
                UPDATE chunks
                SET end_sec = ?,
                    duration_sec = ?,
                    original_frame_count = ?,
                    source_in_frame = ?,
                    source_out_frame = ?,
                    wan_length = ?,
                    ltx_length = ?,
                    source_clip_av_path = ?,
                    source_clip_raw_path = ?,
                    source_keyframe_path = ?,
                    keyframe_frame_offset = ?,
                    dialogue_text = ?,
                    dialogue_segments_json = ?
                WHERE id = ?
                """,
                (
                    media_info["end_sec"],
                    media_info["duration_sec"],
                    media_info["original_frame_count"],
                    group_in,
                    group_out,
                    media_info["wan_length"],
                    media_info["ltx_length"],
                    media_info["source_clip_av_path"],
                    media_info["source_clip_raw_path"],
                    media_info["source_keyframe_path"],
                    media_info["keyframe_frame_offset"],
                    merged_dlg_text,
                    json.dumps(merged_dlg_segs),
                    lead_id,
                ),
            )

            # Phase B: Non-destructively re-home & stitch/preserve existing rendered video_takes via OTIO frame ranges
            group_vts = [vt for cid_i in [lead_id, *abs_ids] for vt in vt_by_cid.get(cid_i, [])]
            if group_vts:
                # Snapshot active sub-takes mapped into their exact master sub-ranges before re-homing
                active_sub_takes: List[Tuple[Dict[str, Any], int, int]] = []
                running_f = group_in
                for idx_sub, sub_c in enumerate(ordered_cs):
                    sub_cid = sub_c["id"]
                    sub_n = int(sub_c.get("original_frame_count") or 1)
                    if idx_sub == len(ordered_cs) - 1:
                        sub_in, sub_out = running_f, max(running_f + 1, group_out)
                    else:
                        sub_in, sub_out = running_f, min(group_out, running_f + sub_n)
                    orig_sub_in, orig_sub_out = fresh_ranges.get(sub_cid, (sub_in, sub_out))
                    act_sub = next((v for v in reversed(vt_by_cid.get(sub_cid, [])) if int(v.get("is_active") or 0) == 1), None)
                    if act_sub:
                        t_raw_in = act_sub.get("source_in_frame")
                        t_raw_out = act_sub.get("source_out_frame")
                        rel_head = max(0, int(t_raw_in) - orig_sub_in) if t_raw_in is not None else 0
                        rel_len = (int(t_raw_out) - int(t_raw_in)) if (t_raw_in is not None and t_raw_out is not None) else (sub_out - sub_in)
                        mapped_in = sub_in + rel_head
                        mapped_out = min(sub_out, mapped_in + max(1, rel_len))
                        if mapped_out > mapped_in:
                            active_sub_takes.append((act_sub, mapped_in, mapped_out))
                    running_f = sub_out

                # Re-home absorbed video_takes onto lead_id as inactive history (zero file deletions!)
                conn.execute("UPDATE video_takes SET is_active = 0 WHERE chunk_id = ?", (lead_id,))
                max_vt_row = conn.execute(
                    "SELECT COALESCE(MAX(version), 0) AS mv FROM video_takes WHERE chunk_id = ?",
                    (lead_id,),
                ).fetchone()
                next_vt_ver = int((max_vt_row or {"mv": 0})["mv"] or 0)
                for aid in abs_ids:
                    for vtr in vt_by_cid.get(aid, []):
                        next_vt_ver += 1
                        conn.execute(
                            "UPDATE video_takes SET chunk_id = ?, version = ?, is_active = 0 WHERE id = ?",
                            (lead_id, next_vt_ver, vtr["id"]),
                        )

                # Find longest contiguous rendered chain across active_sub_takes
                best_chain: List[Tuple[Dict[str, Any], int, int]] = []
                cur_chain: List[Tuple[Dict[str, Any], int, int]] = []
                for item in active_sub_takes:
                    if cur_chain and cur_chain[-1][2] == item[1]:
                        cur_chain.append(item)
                    else:
                        cur_chain = [item]
                    if sum(x[2] - x[1] for x in cur_chain) > sum(x[2] - x[1] for x in best_chain):
                        best_chain = list(cur_chain)

                if len(best_chain) == 1 and (best_chain[0][2] - best_chain[0][1]) < (group_out - group_in):
                    # Single partial active take (e.g. #0169 unrendered + #0170 rendered): keep it active in-place!
                    kept_vt, k_in, k_out = best_chain[0]
                    kept_params = db.parse_json_col(kept_vt.get("params_json"), {})
                    kept_params["otio_partial_preserved"] = True
                    conn.execute(
                        "UPDATE video_takes SET is_active = 1, source_in_frame = ?, source_out_frame = ?, params_json = ? WHERE id = ?",
                        (k_in, k_out, json.dumps(kept_params), kept_vt["id"]),
                    )
                elif best_chain:
                    chain_in = best_chain[0][1]
                    chain_out = best_chain[-1][2]
                    is_full_merge = (chain_in == group_in and chain_out == group_out)
                    eff_fps = float(proj.get("effective_fps") or 16.0)
                    tw = int(proj.get("width") or 960)
                    th = int(proj.get("height") or 720)
                    next_vt_ver += 1
                    dst_concat = (
                        Path(proj["work_dir"])
                        / "rendered_clips"
                        / f"chunk_{lead_id}_otio"
                        / f"take_{next_vt_ver:03d}_merged.mp4"
                    )
                    segs_arg = [(Path(v["file_path"]), s_i, s_o) for v, s_i, s_o in best_chain if v.get("file_path")]
                    concat_res = otio_ranges.concat_contiguous_takes(
                        segs_arg,
                        dst_concat,
                        fps=eff_fps,
                        target_w=tw,
                        target_h=th,
                        audio_src_mp4=Path(media_info["source_clip_av_path"]) if is_full_merge else None,
                    )
                    if concat_res is not None:
                        lead_vt = best_chain[0][0]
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
                                lead_id,
                                next_vt_ver,
                                lead_vt.get("model_id") or "minimax_h3",
                                str(dst_concat),
                                lead_vt.get("keyframe_take_id"),
                                lead_vt.get("prompt_used") or "",
                                lead_vt.get("neg_prompt_used") or "",
                                json.dumps({
                                    "otio_op": "concat_takes" if len(best_chain) > 1 else "remux_take",
                                    "source_take_ids": [v["id"] for v, _, _ in best_chain],
                                    "is_full_coverage": is_full_merge,
                                }),
                                concat_res[0],
                                concat_res[1],
                                db.utc_now(),
                            ),
                        )
                    elif len(best_chain) == 1:
                        # If file wasn't on local disk (e.g. dry DB unit test fixture), still preserve active take row metadata
                        kept_vt, k_in, k_out = best_chain[0]
                        conn.execute(
                            "UPDATE video_takes SET is_active = 1, source_in_frame = ?, source_out_frame = ? WHERE id = ?",
                            (k_in, k_out, kept_vt["id"]),
                        )

            # Union chunk_character_forms (lead first, then absorbed, max 3 slots)
            all_ids_in_order = [lead_id, *abs_ids]
            merged_forms: List[str] = []
            for cid in all_ids_in_order:
                f_rows = conn.execute(
                    "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                    (cid,),
                ).fetchall()
                for fr in f_rows:
                    fid = fr["form_id"]
                    if fid not in merged_forms and len(merged_forms) < 3:
                        merged_forms.append(fid)
            conn.execute("DELETE FROM chunk_character_forms WHERE chunk_id = ?", (lead_id,))
            for slot, fid in enumerate(merged_forms, start=1):
                conn.execute(
                    "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, ?)",
                    (lead_id, fid, slot),
                )

            # Union chunk_character_sheets (lead first, then absorbed, max 3 slots)
            merged_sheets: List[str] = []
            for cid in all_ids_in_order:
                s_rows = conn.execute(
                    "SELECT asset_id FROM chunk_character_sheets WHERE chunk_id = ? ORDER BY slot ASC",
                    (cid,),
                ).fetchall()
                for sr in s_rows:
                    aid = sr["asset_id"]
                    if aid not in merged_sheets and len(merged_sheets) < 3:
                        merged_sheets.append(aid)
            conn.execute("DELETE FROM chunk_character_sheets WHERE chunk_id = ?", (lead_id,))
            for slot, asset_id in enumerate(merged_sheets, start=1):
                conn.execute(
                    "INSERT INTO chunk_character_sheets (chunk_id, asset_id, slot) VALUES (?, ?, ?)",
                    (lead_id, asset_id, slot),
                )

            # Re-home absorbed keyframe_takes onto lead_id as inactive history (preserve lead's active take!)
            max_ver_row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS mv FROM keyframe_takes WHERE chunk_id = ?",
                (lead_id,),
            ).fetchone()
            next_ver = int(max_ver_row["mv"] or 0)
            for aid in abs_ids:
                kt_rows = conn.execute(
                    "SELECT id FROM keyframe_takes WHERE chunk_id = ? ORDER BY version ASC",
                    (aid,),
                ).fetchall()
                for ktr in kt_rows:
                    next_ver += 1
                    conn.execute(
                        "UPDATE keyframe_takes SET chunk_id = ?, version = ?, is_active = 0 WHERE id = ?",
                        (lead_id, next_ver, ktr["id"]),
                    )

            # Re-point character_sightings, character_media, chunks.look_ref_chunk_id, jobs, astra_reports
            conn.execute(
                f"UPDATE character_sightings SET chunk_id = ? WHERE chunk_id IN ({abs_ph})",
                [lead_id, *abs_ids],
            )
            characters_service.deduplicate_chunk_sightings(conn, lead_id)
            conn.execute(
                f"UPDATE character_media SET source_chunk_id = ? WHERE source_chunk_id IN ({abs_ph})",
                [lead_id, *abs_ids],
            )
            conn.execute(
                f"""
                UPDATE chunks
                SET look_ref_chunk_id = CASE WHEN id = ? THEN NULL ELSE ? END
                WHERE project_id = ? AND look_ref_chunk_id IN ({abs_ph})
                """,
                [lead_id, lead_id, project_id, *abs_ids],
            )
            conn.execute(
                f"UPDATE jobs SET chunk_id = ? WHERE project_id = ? AND chunk_id IN ({abs_ph})",
                [lead_id, project_id, *abs_ids],
            )
            conn.execute(
                f"UPDATE astra_reports SET chunk_id = ? WHERE project_id = ? AND chunk_id IN ({abs_ph})",
                [lead_id, project_id, *abs_ids],
            )
            # Re-point any chunk_source_links referencing an absorbed parent chunk onto lead_id,
            # shifting offset_frames by the cumulative frame count preceding that absorbed sub-chunk.
            cum_frames = int(lead_c.get("original_frame_count") or 0)
            for abs_c in abs_cs:
                aid = abs_c["id"]
                conn.execute(
                    """
                    UPDATE chunk_source_links
                    SET parent_chunk_id = ?, offset_frames = offset_frames + ?, updated_at = ?
                    WHERE parent_chunk_id = ? AND child_chunk_id != ?
                    """,
                    (lead_id, cum_frames, db.utc_now(), aid, lead_id),
                )
                cum_frames += int(abs_c.get("original_frame_count") or 0)
            # Remove any self-link if a child and parent were merged together
            conn.execute(
                "DELETE FROM chunk_source_links WHERE child_chunk_id = parent_chunk_id",
            )

            # Delete absorbed chunk rows (CASCADE cleans absorbed chunk_analyses / old sheet & form links)
            conn.execute(f"DELETE FROM chunks WHERE id IN ({abs_ph})", abs_ids)

        # Update dojo_sessions.chunk_ids_json references
        if absorbed_to_lead:
            ds_rows = conn.execute(
                "SELECT id, chunk_ids_json FROM dojo_sessions WHERE project_id = ?",
                (project_id,),
            ).fetchall()
            for dsr in ds_rows:
                raw_ids = db.parse_json_col(dsr["chunk_ids_json"], [])
                if not isinstance(raw_ids, list) or not raw_ids:
                    continue
                new_ids: List[str] = []
                changed = False
                for cid in raw_ids:
                    mapped = absorbed_to_lead.get(cid, cid)
                    if mapped != cid:
                        changed = True
                    if mapped not in new_ids:
                        new_ids.append(mapped)
                if changed:
                    conn.execute(
                        "UPDATE dojo_sessions SET chunk_ids_json = ? WHERE id = ?",
                        (json.dumps(new_ids), dsr["id"]),
                    )

        # Two-pass renumber chunks.chunk_index to 0..N-1 cleanly (respecting UNIQUE(project_id, chunk_index))
        remaining = conn.execute(
            "SELECT id, scene_index, chunk_index, start_sec FROM chunks WHERE project_id = ? ORDER BY start_sec ASC, chunk_index ASC",
            (project_id,),
        ).fetchall()
        conn.execute(
            "UPDATE chunks SET chunk_index = -(chunk_index + 1000000) WHERE project_id = ?",
            (project_id,),
        )
        new_index_by_id: Dict[str, int] = {}
        by_scene: Dict[int, List[str]] = {}
        for new_idx, r in enumerate(remaining):
            cid = r["id"]
            new_index_by_id[cid] = new_idx
            conn.execute("UPDATE chunks SET chunk_index = ? WHERE id = ?", (new_idx, cid))
            sidx = int(r["scene_index"])
            by_scene.setdefault(sidx, []).append(cid)

        # Keep episode-wide chunks.[source_in_frame, source_out_frame) strictly contiguous
        cum_master_f = 0
        for r in conn.execute(
            "SELECT id, original_frame_count, source_in_frame, source_out_frame FROM chunks WHERE project_id = ? ORDER BY chunk_index ASC",
            (project_id,),
        ).fetchall():
            cid = r["id"]
            n_f = max(1, int(r["original_frame_count"] or 1))
            new_in = cum_master_f
            new_out = cum_master_f + n_f
            cum_master_f = new_out
            old_in = r["source_in_frame"]
            if old_in is not None and int(old_in) != new_in:
                shift_d = new_in - int(old_in)
                conn.execute(
                    "UPDATE video_takes SET source_in_frame = source_in_frame + ?, source_out_frame = source_out_frame + ? "
                    "WHERE chunk_id = ? AND source_in_frame IS NOT NULL AND source_out_frame IS NOT NULL",
                    (shift_d, shift_d, cid),
                )
            if old_in != new_in or r["source_out_frame"] != new_out:
                conn.execute(
                    "UPDATE chunks SET source_in_frame = ?, source_out_frame = ? WHERE id = ?",
                    (new_in, new_out, cid),
                )

        # Recompute sub_chunk_index & sub_chunk_count per scene_index
        for sidx, sc_ids in by_scene.items():
            cnt = len(sc_ids)
            for sub_i, cid in enumerate(sc_ids):
                conn.execute(
                    "UPDATE chunks SET sub_chunk_index = ?, sub_chunk_count = ? WHERE id = ?",
                    (sub_i, cnt, cid),
                )

        # Sync jobs.chunk_index & character_sightings.chunk_index
        for cid, new_idx in new_index_by_id.items():
            conn.execute(
                "UPDATE jobs SET chunk_index = ? WHERE project_id = ? AND chunk_id = ?",
                (new_idx, project_id, cid),
            )
            conn.execute(
                "UPDATE character_sightings SET chunk_index = ? WHERE project_id = ? AND chunk_id = ?",
                (new_idx, project_id, cid),
            )

        # Remap merges.chunk_indices_json via video_take_ids (primary) or old_index mapping (fallback)
        merge_rows = conn.execute(
            "SELECT id, chunk_indices_json, video_take_ids_json FROM merges WHERE project_id = ?",
            (project_id,),
        ).fetchall()
        for mr in merge_rows:
            old_indices = db.parse_json_col(mr["chunk_indices_json"], [])
            vtake_ids = db.parse_json_col(mr["video_take_ids_json"], [])
            resolved_indices: List[int] = []
            if isinstance(vtake_ids, list) and vtake_ids:
                vt_ph = ",".join("?" for _ in vtake_ids)
                vt_map_rows = conn.execute(
                    f"SELECT id, chunk_id FROM video_takes WHERE id IN ({vt_ph})",
                    vtake_ids,
                ).fetchall()
                vt_to_cid = {r["id"]: r["chunk_id"] for r in vt_map_rows}
                for vtid in vtake_ids:
                    cid = vt_to_cid.get(vtid)
                    if cid and cid in new_index_by_id:
                        resolved_indices.append(new_index_by_id[cid])
            if not resolved_indices and isinstance(old_indices, list):
                for oidx in old_indices:
                    old_cid = old_index_to_id.get(int(oidx))
                    if not old_cid:
                        continue
                    final_cid = absorbed_to_lead.get(old_cid, old_cid)
                    if final_cid in new_index_by_id:
                        nidx = new_index_by_id[final_cid]
                        if nidx not in resolved_indices:
                            resolved_indices.append(nidx)

            if resolved_indices:
                is_contig = 1 if (
                    len(resolved_indices) <= 1
                    or all(
                        resolved_indices[i] == resolved_indices[i - 1] + 1
                        for i in range(1, len(resolved_indices))
                    )
                ) else 0
                conn.execute(
                    "UPDATE merges SET chunk_indices_json = ?, is_contiguous = ? WHERE id = ?",
                    (json.dumps(resolved_indices), is_contig, mr["id"]),
                )
                if resolved_indices != old_indices:
                    merges_remapped += 1

        now = db.utc_now()
        if update_project_max_frames is not None:
            conn.execute(
                "UPDATE projects SET max_chunk_frames = ?, updated_at = ? WHERE id = ?",
                (int(update_project_max_frames), now, project_id),
            )
        else:
            conn.execute(
                "UPDATE projects SET updated_at = ? WHERE id = ?",
                (now, project_id),
            )

        after_count = len(remaining)

    # Step 3: Best-effort cache cleanup
    _cleanup_stale_caches(Path(proj["work_dir"]), touched_old_indices)

    return {
        "project_id": project_id,
        "before_chunk_count": before_count,
        "after_chunk_count": after_count,
        "chunks_eliminated": before_count - after_count,
        "groups_applied": len(cut_results),
        "modified_chunk_ids": modified_chunk_ids,
        "merges_remapped": merges_remapped,
    }


def reconcile_source_links_after_boundary_nudge(
    conn: Any,
    *,
    left_chunk_id: str,
    right_chunk_id: str,
    old_left_frames: int,
    new_left_frames: int,
) -> Dict[str, Any]:
    """
    Keep `chunk_source_links` (Parent/Child intro & cross-episode slice links) accurate
    whenever a boundary between two adjacent chunks is nudged left or right.

    - delta = new_left_frames - old_left_frames
    - delta < 0 (tail frames moved from left -> head of right):
        * Existing links on right have offset_frames += abs(delta).
        * Links on left with offset_frames >= new_left_frames are re-parented to right
          with offset_frames = offset_frames - new_left_frames and source_parent_take_id = NULL.
    - delta > 0 (head frames moved from right -> tail of left):
        * Links on right with offset_frames < delta are re-parented to left
          with offset_frames = old_left_frames + offset_frames and source_parent_take_id = NULL.
        * Remaining links on right have offset_frames -= delta.
    """
    delta = int(new_left_frames) - int(old_left_frames)
    now = db.utc_now()
    reparented = 0
    shifted = 0

    if delta < 0:
        moved = abs(delta)
        # 1. Shift existing right-chunk links forward first so newly moved links don't collide
        cur = conn.execute(
            """
            UPDATE chunk_source_links
            SET offset_frames = offset_frames + ?, source_parent_take_id = NULL, updated_at = ?
            WHERE parent_chunk_id = ?
            """,
            (moved, now, right_chunk_id),
        )
        shifted += cur.rowcount

        # 2. Re-parent links that fell past new_left_frames into right_chunk_id
        cur2 = conn.execute(
            """
            UPDATE chunk_source_links
            SET parent_chunk_id = ?, offset_frames = offset_frames - ?,
                source_parent_take_id = NULL, updated_at = ?
            WHERE parent_chunk_id = ? AND offset_frames >= ?
            """,
            (right_chunk_id, int(new_left_frames), now, left_chunk_id, int(new_left_frames)),
        )
        reparented += cur2.rowcount

    elif delta > 0:
        # 1. Re-parent early right-chunk links into the tail of left_chunk_id
        cur = conn.execute(
            """
            UPDATE chunk_source_links
            SET parent_chunk_id = ?, offset_frames = ? + offset_frames,
                source_parent_take_id = NULL, updated_at = ?
            WHERE parent_chunk_id = ? AND offset_frames < ?
            """,
            (left_chunk_id, int(old_left_frames), now, right_chunk_id, delta),
        )
        reparented += cur.rowcount

        # 2. Shift remaining right-chunk links earlier by delta
        cur2 = conn.execute(
            """
            UPDATE chunk_source_links
            SET offset_frames = MAX(0, offset_frames - ?), source_parent_take_id = NULL, updated_at = ?
            WHERE parent_chunk_id = ?
            """,
            (delta, now, right_chunk_id),
        )
        shifted += cur2.rowcount

    return {"delta_frames": delta, "reparented": reparented, "shifted": shifted}

