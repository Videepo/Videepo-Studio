from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import astra_client, config, db, media, vfx_tools, workflows
from .comfy_client import ComfyClient

SKILL_DIR = config.VIDEEPO_ROOT / "skills" / "cinematic-restyle"
SKILL_MD_PATH = SKILL_DIR / "SKILL.md"
VFX_TOOLS_SCRIPT = SKILL_DIR / "scripts" / "vfx_tools.py"

DEFAULT_LOCKS: List[str] = [
    "pts",
    "duration",
    "aspect",
    "framing",
    "motion",
    "silhouette",
]


def _slug(text: str, fallback: str = "asset") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (text or "").strip()).strip("_").lower()
    return (cleaned[:48] or fallback)


def resolve_under_root(root: Path, candidate: str | Path) -> Path:
    """Resolve a path strictly inside `root`, rejecting path traversal or symlink escapes."""
    root_resolved = Path(root).expanduser().resolve()
    cand_path = Path(candidate)
    if not cand_path.is_absolute():
        cand_path = root_resolved / cand_path
    resolved = cand_path.expanduser().resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Path escape rejected: {candidate!r} is outside job root {root_resolved}") from exc
    return resolved


def get_capabilities() -> Dict[str, Any]:
    """Read-only capability report for the cinematic-restyle local worker & provider harness."""
    ff = vfx_tools.resolve_binary("ffmpeg")
    fp = vfx_tools.resolve_binary("ffprobe")
    ffmpeg_ok = Path(ff).is_file() or bool(shutil.which(ff))
    ffprobe_ok = Path(fp).is_file() or bool(shutil.which(fp))
    scipy_ok = importlib.util.find_spec("scipy") is not None
    cv2_ok = importlib.util.find_spec("cv2") is not None
    numpy_ok = importlib.util.find_spec("numpy") is not None
    astra_health = astra_client.check_astra_health_sync(force=False)
    return {
        "skill_installed": SKILL_MD_PATH.is_file(),
        "skill_path": str(SKILL_MD_PATH),
        "vfx_tools_version": vfx_tools.VERSION,
        "vfx_tools_script": str(VFX_TOOLS_SCRIPT),
        "python_executable": sys.executable,
        "ffmpeg": {"available": ffmpeg_ok, "path": ff},
        "ffprobe": {"available": ffprobe_ok, "path": fp},
        "deps": {"numpy": numpy_ok, "cv2": cv2_ok, "scipy": scipy_ok},
        "local_worker_ready": bool(ffmpeg_ok and ffprobe_ok and scipy_ok and cv2_ok and numpy_ok),
        "astra_codex_ready": bool(astra_health.get("available")),
        "astra_model": astra_health.get("model", astra_client.ASTRA_MODEL_ID),
    }


def probe_clip_contract(
    clip_path: Path,
    *,
    include_timeline: bool = True,
    include_digest: bool = True,
) -> Dict[str, Any]:
    """Run exact rational-clock probe on a local video clip."""
    return vfx_tools.probe(clip_path, timeline=include_timeline, digest=include_digest)


def is_sdr709_compliant(probe_info: Dict[str, Any]) -> bool:
    try:
        vfx_tools.require_sdr709(probe_info)
        return True
    except ValueError:
        return False


def ensure_sdr709_master(source_clip: Path, out_mp4: Path) -> Dict[str, Any]:
    """
    Ensure a source chunk meets vfx_tools' strict progressive limited-range BT.709 yuv420p
    preset contract. If already compliant, copies/links unchanged; otherwise writes a
    near-lossless BT.709 master preserving exact frame count, SAR, CFR rate, and audio packets.
    """
    info = vfx_tools.probe(source_clip, timeline=True, digest=False)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if is_sdr709_compliant(info) and info.get("cfr") and info.get("first_pts") == 0 and info.get("stream_start") == "0":
        if source_clip.resolve() != out_mp4.resolve():
            shutil.copy2(source_clip, out_mp4)
        return {"converted": False, "path": str(out_mp4), "probe": info}

    ffmpeg = vfx_tools.resolve_binary("ffmpeg")
    rate_str = info.get("rate") if info.get("rate") not in (None, "unknown") else "16/1"
    sar_str = info.get("sar") if info.get("sar") not in (None, "unknown") else "1/1"
    sar_frac = vfx_tools.ratio(sar_str) or vfx_tools.ratio("1/1")
    tb_frac = vfx_tools.ratio(info.get("time_base")) or vfx_tools.ratio("1/16384")
    timescale = tb_frac.denominator if tb_frac and tb_frac.denominator <= 2147483647 else 16384

    vf = (
        f"scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd,"
        f"format=yuv420p,setsar=sar={sar_frac.numerator}/{sar_frac.denominator}:max=2147483647,"
        f"setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709"
    )
    tmp = out_mp4.with_suffix(".tmp.mp4")
    cmd = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-i",
        str(source_clip),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-vf",
        vf,
        "-r",
        str(rate_str),
        "-frames:v",
        str(info["frames"]),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "10",
        "-c:a",
        "copy",
        "-video_track_timescale",
        str(timescale),
        "-movie_timescale",
        str(timescale),
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    proc = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, check=False)
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        err = proc.stderr.decode("utf-8", "replace")[-800:]
        raise RuntimeError(f"Failed to prepare BT.709 master for {source_clip.name}: {err}")
    tmp.replace(out_mp4)
    new_info = vfx_tools.probe(out_mp4, timeline=True, digest=False)
    return {"converted": True, "path": str(out_mp4), "probe": new_info}


def verify_video_take(source_clip: Path, rendered_clip: Path, *, check_audio: bool = False) -> Dict[str, Any]:
    """
    Run vfx_tools.verify(source_clip, rendered_clip) and categorize results for Videepo UI/API.
    By default (`check_audio=False`), gates strictly on video timing/PTS, geometry, and BT.709
    color metadata because Videepo remuxes untouched master episode audio at final merge.
    """
    raw = vfx_tools.verify(source_clip, rendered_clip)
    raw_issues: Dict[str, Any] = dict(raw.get("issues") or {})

    timing_keys = {"frames", "rate", "stream_start", "stream_duration", "timing_mismatch_at"}
    geometry_keys = {"width", "height", "sar", "dar", "display_matrix"}
    color_keys = {"color", "field_order", "pixel_format"}
    audio_keys = {"audio_streams", "audio_starts", "audio"}

    issues = dict(raw_issues) if check_audio else {k: v for k, v in raw_issues.items() if k not in audio_keys}

    timing_ok = not any(k in issues for k in timing_keys)
    geometry_ok = not any(k in issues for k in geometry_keys)
    color_ok = not any(k in issues for k in color_keys)
    audio_ok = True if not check_audio else not any(k in raw_issues for k in audio_keys)
    passed = not issues

    if passed:
        summary = (
            f"PASS: exact rational PTS & duration match across {raw['frames_compared']} frames, "
            f"geometry & BT.709 color verified."
        )
    else:
        parts = []
        if not timing_ok:
            parts.append("timing/PTS")
        if not geometry_ok:
            parts.append("dimensions/aspect")
        if not color_ok:
            parts.append("color tags")
        if check_audio and not audio_ok:
            parts.append("audio packets")
        if "unknown_measurements" in issues:
            parts.append("unknown metadata")
        if "extra_streams" in issues:
            parts.append("extra streams")
        summary = f"CHECK ISSUES ({', '.join(parts) or ', '.join(issues.keys())}) across {raw['frames_compared']} frames."

    return {
        "ok": passed,
        "timing_ok": timing_ok,
        "geometry_ok": geometry_ok,
        "color_ok": color_ok,
        "audio_ok": audio_ok,
        "frames_compared": int(raw["frames_compared"]),
        "source_durations_inferred": int(raw["source_durations_inferred"]),
        "issues": issues,
        "output": raw["output"],
        "visual_review_required": True,
        "summary": summary,
    }


def run_track_pair(
    job_root: Path,
    before: str | Path,
    after: str | Path,
    points: Sequence[Sequence[float]],
    threshold: float = 1.0,
) -> Dict[str, Any]:
    """Sandboxed adapter around vfx_tools.track_pair."""
    b_path = resolve_under_root(job_root, before)
    a_path = resolve_under_root(job_root, after)
    return vfx_tools.track_pair(b_path, a_path, points, float(threshold))


def run_project_patch(job_root: Path, plan_path: str | Path, output_path: str | Path) -> Dict[str, Any]:
    """Sandboxed adapter around vfx_tools.project — validates every path inside plan JSON too."""
    spec = resolve_under_root(job_root, plan_path)
    out = resolve_under_root(job_root, output_path)
    plan_data = json.loads(spec.read_text(encoding="utf-8-sig"))
    for key in ("source", "matte", "atlas", "atlas_matte", "background"):
        val = plan_data.get(key)
        if val:
            resolve_under_root(job_root, spec.parent / val)
    return vfx_tools.project(spec, out)


def run_image_check(
    job_root: Path,
    source: str | Path,
    output: str | Path,
    editable: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Sandboxed adapter around vfx_tools.image_check."""
    s_path = resolve_under_root(job_root, source)
    o_path = resolve_under_root(job_root, output)
    e_path = resolve_under_root(job_root, editable) if editable else None
    return vfx_tools.image_check(s_path, o_path, e_path)


def collect_chunk_subjects(conn, project_id: str, chunk: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Gather structured subject descriptors for a chunk from:
      1) Attached Character Forms (primary target sheet + source ref + descriptions)
      2) Attached Style Refs / Vehicle Assets (e.g. Dreadship, Starcarrier)
    """
    subjects: List[Dict[str, Any]] = []
    cid = chunk["id"]
    orig_frames = max(1, int(chunk.get("original_frame_count") or 1))
    kf_offset = max(0, min(orig_frames - 1, int(chunk.get("keyframe_frame_offset") or 0)))

    # 1. Attached Character Forms
    form_rows = conn.execute(
        """
        SELECT f.id, f.name AS form_name, f.form_type, f.source_description, f.target_description,
               ch.name AS character_name
        FROM chunk_character_forms ccf
        JOIN character_forms f ON f.id = ccf.form_id
        JOIN characters ch ON ch.id = f.character_id
        WHERE ccf.chunk_id = ?
        ORDER BY ccf.slot ASC
        """,
        (cid,),
    ).fetchall()
    for fr in form_rows:
        media_rows = conn.execute(
            """
            SELECT bank, view_angle, file_path, is_primary
            FROM character_media
            WHERE form_id = ?
            ORDER BY is_primary DESC, created_at ASC
            """,
            (fr["id"],),
        ).fetchall()
        target_ref = next((m["file_path"] for m in media_rows if m["bank"] == "target" and Path(m["file_path"]).is_file()), None)
        source_ref = next((m["file_path"] for m in media_rows if m["bank"] == "source" and Path(m["file_path"]).is_file()), None)
        label = f"{fr['character_name']} ({fr['form_name']})" if fr["form_name"] else fr["character_name"]
        subjects.append(
            {
                "id": _slug(label, fr["id"]),
                "kind": "character_form",
                "form_id": fr["id"],
                "name": label,
                "form_type": fr["form_type"],
                "reference_frame": kf_offset,
                "first_visible": 0,
                "last_visible": orig_frames - 1,
                "target_description": fr["target_description"] or "",
                "source_description": fr["source_description"] or "",
                "target_ref_path": target_ref,
                "source_ref_path": source_ref,
            }
        )

    # 2. Attached Assets (style_ref / vehicle / character_sheet)
    asset_rows = conn.execute(
        """
        SELECT a.id, a.name, a.kind, a.role, a.description, a.file_path
        FROM chunk_character_sheets ccs
        JOIN assets a ON a.id = ccs.asset_id
        WHERE ccs.chunk_id = ?
        ORDER BY ccs.slot ASC
        """,
        (cid,),
    ).fetchall()
    for ar in asset_rows:
        fp = ar["file_path"] if ar["file_path"] and Path(ar["file_path"]).is_file() else None
        subjects.append(
            {
                "id": _slug(ar["name"], ar["id"]),
                "kind": ar["kind"],
                "asset_id": ar["id"],
                "name": ar["name"],
                "role": ar["role"] or "",
                "reference_frame": kf_offset,
                "first_visible": 0,
                "last_visible": orig_frames - 1,
                "target_description": ar["description"] or "",
                "target_ref_path": fp,
            }
        )

    return subjects


def build_restyle_brief(
    project: Dict[str, Any],
    chunk: Dict[str, Any],
    subjects: List[Dict[str, Any]],
    analysis: Optional[Dict[str, Any]] = None,
    custom_brief: Optional[str] = None,
) -> str:
    """Build a crisp, shot-specific cinematic-restyle directorial brief for local or external handoff."""
    cidx = int(chunk["chunk_index"])
    n_frames = int(chunk.get("original_frame_count") or 0)
    fps = float(project.get("effective_fps") or 16.0)
    w = int(project.get("width") or 960)
    h = int(project.get("height") or 720)

    lines = [
        f"Restyle Videepo Chunk #{cidx:04d} (Scene S{int(chunk.get('scene_index') or 0)}) into photorealistic live-action cinema following the cinematic-restyle methodology.",
        f"Locked Contract: exact {n_frames} frames @ {fps:g} fps ({w}x{h}), exact PTS/duration clock, framing, camera motion, silhouette, and untouched audio.",
        "Preserve every character/vehicle silhouette, count, entrance/exit timing, negative-space openings, lip/mouth motion, and action beats exactly.",
    ]
    if analysis:
        if analysis.get("scene_description"):
            lines.append(f"Scene: {analysis['scene_description']}")
        if analysis.get("motion_description"):
            lines.append(f"Motion: {analysis['motion_description']}")
        if analysis.get("lighting_and_setting"):
            lines.append(f"Lighting/Setting: {analysis['lighting_and_setting']}")

    if subjects:
        lines.append("Locked Subject Material References:")
        for s in subjects:
            desc = (s.get("target_description") or s.get("source_description") or "").strip()
            lines.append(f"- {s['name']} [{s['id']}]: {desc or 'Use attached material reference image.'}")

    user_prompt = (
        (custom_brief or "").strip()
        or (chunk.get("video_prompt_override") or "").strip()
        or (chunk.get("style_prompt_override") or "").strip()
        or (project.get("default_video_prompt") or "").strip()
    )
    if user_prompt:
        lines.append(f"Directorial Style Brief: {user_prompt}")

    lines.append(
        "Execution Rules: Work in linear light with clean material/background separation, tracked landmarks (reject folded maps and <70% coverage), "
        "exact rational-clock BT.709 output, and run vfx_tools.py verify before publishing result.mp4."
    )
    return "\n".join(lines)


def build_shot_contract(
    conn,
    project: Dict[str, Any],
    chunk: Dict[str, Any],
    *,
    custom_brief: Optional[str] = None,
    locks: Optional[Sequence[str]] = None,
    include_timeline: bool = True,
) -> Dict[str, Any]:
    """Build the full cinematic-restyle Shot Contract JSON for a Videepo chunk."""
    src_str = chunk.get("source_clip_av_path") or chunk.get("source_clip_raw_path")
    if not src_str or not Path(src_str).is_file():
        raise FileNotFoundError(f"Source clip not found for chunk #{chunk['chunk_index']:04d}")
    src_path = Path(src_str)

    probe_info = probe_clip_contract(src_path, include_timeline=include_timeline, include_digest=True)
    subjects = collect_chunk_subjects(conn, project["id"], chunk)

    an_row = conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (chunk["id"],)).fetchone()
    analysis = dict(an_row) if an_row else None

    kf_row = conn.execute(
        "SELECT * FROM keyframe_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
        (chunk["id"],),
    ).fetchone()
    active_kf_path = kf_row["file_path"] if kf_row and kf_row["file_path"] and Path(kf_row["file_path"]).is_file() else None

    cidx_int = int(chunk["chunk_index"])
    work_dir_p = Path(project["work_dir"]) if project.get("work_dir") else None

    # Resolve frame-0 continuity chaining when no explicit active keyframe exists on this chunk:
    # 1) If continuity_mode == "chain" (even across a false scene_index split) OR look_ref_chunk_id is set,
    #    extract the previous/referenced chunk's last rendered video frame and stage it as styled_keyframe.png!
    chained_kf_source: Optional[str] = None
    if active_kf_path is None and work_dir_p is not None:
        source_chunk_id: Optional[str] = None
        if chunk.get("look_ref_chunk_id"):
            source_chunk_id = str(chunk["look_ref_chunk_id"])
            chained_kf_source = "look_ref_chunk"
        elif str(chunk.get("continuity_mode") or "chain") == "chain" and cidx_int > 0:
            prev_row = conn.execute(
                "SELECT id FROM chunks WHERE project_id = ? AND chunk_index = ?",
                (project["id"], cidx_int - 1),
            ).fetchone()
            if prev_row:
                source_chunk_id = str(prev_row["id"])
                chained_kf_source = "prev_chunk_chain"
        if source_chunk_id:
            prev_vt = conn.execute(
                "SELECT file_path FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                (source_chunk_id,),
            ).fetchone()
            if prev_vt and prev_vt["file_path"] and Path(prev_vt["file_path"]).is_file():
                from . import media as _media
                chained_dst = (
                    work_dir_p
                    / "styled_keyframes"
                    / f"chunk_{cidx_int:04d}_{str(chunk['id'])[-6:]}"
                    / "chained_from_prev.png"
                )
                try:
                    extracted = _media.extract_last_frame(Path(prev_vt["file_path"]), chained_dst)
                    if extracted and Path(extracted).is_file():
                        active_kf_path = str(extracted)
                except Exception:
                    pass

    vt_row = conn.execute(
        "SELECT * FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
        (chunk["id"],),
    ).fetchone()
    active_vt_path = vt_row["file_path"] if vt_row and vt_row["file_path"] and Path(vt_row["file_path"]).is_file() else None

    # Collect user-approved pre-rendered anchors (End Anchor + any frontier_f<N>*.png interim anchors)
    # so Frontier Code-VFX (Astra/Gemini) AND Local Flow-VFX v4 reuse them directly instead of repainting!
    import re as _re
    pre_anchors_by_idx: Dict[int, Dict[str, Any]] = {}
    n_frames_est = int((probe_info or {}).get("frames") or chunk.get("original_frame_count") or 0)
    if work_dir_p:
        anc_dir = work_dir_p / "anchor_keyframes" / f"chunk_{cidx_int:04d}"
        if anc_dir.is_dir():
            pat = _re.compile(r"^frontier_f(\d+).*\.png$", _re.IGNORECASE)
            # Sort oldest -> newest so newer v2 plates overwrite older ones for the same frame_idx
            for fp in sorted(anc_dir.glob("frontier_f*.png"), key=lambda p: p.stat().st_mtime):
                m = pat.match(fp.name)
                if not m:
                    continue
                fidx = int(m.group(1))
                if n_frames_est > 0 and fidx >= n_frames_est:
                    continue
                pre_anchors_by_idx[fidx] = {"frame_idx": fidx, "path": str(fp), "role": "interim_anchor"}
    flf_id = chunk.get("flf2v_end_asset_id")
    if flf_id:
        arow = conn.execute("SELECT file_path FROM assets WHERE id = ?", (flf_id,)).fetchone()
        if arow and arow["file_path"] and Path(arow["file_path"]).is_file():
            end_idx = max(0, n_frames_est - 1) if n_frames_est > 0 else 0
            pre_anchors_by_idx[end_idx] = {"frame_idx": end_idx, "path": str(arow["file_path"]), "role": "end_anchor"}
    pre_rendered_anchors = [pre_anchors_by_idx[k] for k in sorted(pre_anchors_by_idx.keys())]

    job_id = f"vfx-{cidx_int:04d}-{db.new_id('j')[-6:]}"
    brief = build_restyle_brief(project, chunk, subjects, analysis=analysis, custom_brief=custom_brief)

    return {
        "schema_version": "cinematic-restyle/1.0",
        "job_id": job_id,
        "project_id": project["id"],
        "chunk_id": chunk["id"],
        "chunk_index": cidx_int,
        "scene_index": int(chunk.get("scene_index") or 0),
        "input": src_path.name,
        "input_path": str(src_path),
        "source_sha256": probe_info.get("sha256"),
        "sdr709_compliant": is_sdr709_compliant(probe_info),
        "locks": list(locks) if locks else list(DEFAULT_LOCKS),
        "timeline": probe_info,
        "subjects": subjects,
        "active_keyframe_path": active_kf_path,
        "active_video_take_path": active_vt_path,
        "pre_rendered_anchors": pre_rendered_anchors,
        "deliverable": "result.mp4",
        "brief": brief,
        "vfx_tools": {
            "version": vfx_tools.VERSION,
            "python": sys.executable,
            "script": str(VFX_TOOLS_SCRIPT),
            "skill": str(SKILL_MD_PATH),
        },
    }


def stage_vfx_workspace(
    job_dir: Path,
    contract: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Stage an isolated, self-contained job directory for a cinematic-restyle worker:
      - source.mp4 (exact source chunk; converted to BT.709 compliant master if legacy source lacked color tags)
      - source_original.mp4 (untouched original chunk if conversion occurred)
      - styled_keyframe.png (if active stylized keyframe exists)
      - refs/<id>.png (material/character references)
      - contract.json (relative paths only, zero credentials)
    """
    job_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = job_dir / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    src_path = Path(contract["input_path"])
    raw_copy = job_dir / "source_original.mp4"
    shutil.copy2(src_path, raw_copy)

    master_res = ensure_sdr709_master(raw_copy, job_dir / "source.mp4")

    staged_kf: Optional[str] = None
    kf_src = contract.get("active_keyframe_path")
    if kf_src and Path(kf_src).is_file():
        dst_kf = job_dir / "styled_keyframe.png"
        shutil.copy2(kf_src, dst_kf)
        staged_kf = "styled_keyframe.png"

    staged_pre_anchors: List[Dict[str, Any]] = []
    raw_pre = contract.get("pre_rendered_anchors") or []
    if raw_pre:
        pre_dir = job_dir / "pre_rendered_anchors"
        pre_dir.mkdir(parents=True, exist_ok=True)
        for pa in raw_pre:
            src_pa = Path(str(pa.get("path") or ""))
            if not src_pa.is_file():
                continue
            fidx = int(pa.get("frame_idx") or 0)
            rel_pa = f"pre_rendered_anchors/anchor_f{fidx:04d}.png"
            shutil.copy2(src_pa, job_dir / rel_pa)
            staged_pre_anchors.append(
                {
                    "frame_idx": fidx,
                    "file": rel_pa,
                    "role": str(pa.get("role") or "interim_anchor"),
                }
            )

    staged_subjects: List[Dict[str, Any]] = []
    for subj in contract.get("subjects") or []:
        entry = {
            "id": subj["id"],
            "name": subj["name"],
            "kind": subj["kind"],
            "reference_frame": subj.get("reference_frame", 0),
            "first_visible": subj.get("first_visible", 0),
            "last_visible": subj.get("last_visible", 0),
            "target_description": subj.get("target_description", ""),
        }
        t_ref = subj.get("target_ref_path")
        if t_ref and Path(t_ref).is_file():
            ext = Path(t_ref).suffix.lower() or ".png"
            rel_name = f"refs/{subj['id']}_target{ext}"
            shutil.copy2(t_ref, job_dir / rel_name)
            entry["target_ref"] = rel_name
        s_ref = subj.get("source_ref_path")
        if s_ref and Path(s_ref).is_file():
            ext = Path(s_ref).suffix.lower() or ".png"
            rel_name = f"refs/{subj['id']}_source{ext}"
            shutil.copy2(s_ref, job_dir / rel_name)
            entry["source_ref"] = rel_name
        staged_subjects.append(entry)

    staged_contract = {
        "schema_version": contract["schema_version"],
        "job_id": contract["job_id"],
        "input": "source.mp4",
        "source_bt709_normalized": bool(master_res["converted"]),
        "source_sha256": contract.get("source_sha256"),
        "locks": contract["locks"],
        "subjects": staged_subjects,
        "styled_keyframe": staged_kf,
        "pre_rendered_anchors": staged_pre_anchors,
        "deliverable": "result.mp4",
        "brief": contract["brief"],
        "timeline": {
            k: v
            for k, v in (master_res["probe"] or {}).items()
            if k not in ("pts", "duration_ticks")
        },
    }
    contract_file = job_dir / "contract.json"
    contract_file.write_text(json.dumps(staged_contract, indent=2), encoding="utf-8")

    # Stage standalone copies of SKILL.md and vfx_tools.py directly inside job_dir
    # so sandboxed `codex exec -s workspace-write -C <job_dir>` needs zero reads outside job_dir.
    if SKILL_MD_PATH.is_file():
        shutil.copy2(SKILL_MD_PATH, job_dir / "SKILL.md")
    vfx_core_src = Path(__file__).resolve().parent / "vfx_tools.py"
    if vfx_core_src.is_file():
        shutil.copy2(vfx_core_src, job_dir / "vfx_tools.py")

    return {
        "job_dir": str(job_dir),
        "contract_path": str(contract_file),
        "source_path": str(job_dir / "source.mp4"),
        "original_source_path": str(raw_copy),
        "staged_contract": staged_contract,
    }


def _tail_meaningful_log_line(log_path: Path) -> str:
    """Return a short, human-readable last status line from astra_vfx.log without blocking."""
    try:
        if not log_path.is_file():
            return ""
        data = log_path.read_bytes()
        if not data:
            return ""
        tail = data[-4096:].decode("utf-8", errors="replace")
        for line in reversed(tail.splitlines()):
            s = line.strip()
            if not s or s.startswith("{") or s.startswith("[") or len(s) < 4:
                continue
            if len(s) > 90:
                s = s[:87] + "..."
            return s
    except Exception:
        pass
    return ""


def _snap_atlas_dim(val: int, min_v: int = 256, max_v: int = 1536) -> int:
    clamped = max(min_v, min(max_v, int(val)))
    return max(min_v, int(round(clamped / 16.0)) * 16)


def execute_comfy_atlas_request(
    job_dir: Path,
    req_data: Dict[str, Any],
    *,
    comfy_url: str = config.DEFAULT_COMFY_URL,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    atlas_index: int = 1,
) -> Dict[str, Any]:
    """
    Execute one local GPU material-atlas / clean-plate render request on ComfyUI
    (FLUX.2 [dev] default or Qwen-Image-Edit-2511), enforcing strict job-root path
    containment and optional chroma-key matte extraction + despill.
    """
    import cv2 as cv
    import numpy as np
    from PIL import Image

    t0 = time.monotonic()
    src_path = resolve_under_root(job_dir, req_data["source"])
    if not src_path.is_file():
        raise FileNotFoundError(f"Atlas source image not found: {src_path}")

    ref_paths: List[Path] = []
    for rp in (req_data.get("refs") or [])[:3]:
        resolved_ref = resolve_under_root(job_dir, rp)
        if not resolved_ref.is_file():
            raise FileNotFoundError(f"Atlas reference image not found: {resolved_ref}")
        ref_paths.append(resolved_ref)

    out_path = resolve_under_root(job_dir, req_data["output"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    matte_out_path = resolve_under_root(job_dir, req_data["matte_output"]) if req_data.get("matte_output") else None
    if matte_out_path is not None:
        matte_out_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(src_path) as src_im:
        orig_w, orig_h = src_im.size

    req_w = req_data.get("width")
    req_h = req_data.get("height")
    gen_w = _snap_atlas_dim(int(req_w) if req_w else orig_w)
    gen_h = _snap_atlas_dim(int(req_h) if req_h else orig_h)
    match_source_size = bool(req_data.get("match_source_size", True))
    final_w = int(req_w) if req_w else (orig_w if match_source_size else gen_w)
    final_h = int(req_h) if req_h else (orig_h if match_source_size else gen_h)

    model_id = str(req_data.get("model") or "flux2_dev").strip().lower()
    if model_id not in ("flux2_dev", "qwen_edit_2511"):
        model_id = "flux2_dev"

    prompt_text = str(req_data.get("prompt") or "").strip()
    neg_prompt = str(req_data.get("negative_prompt") or "").strip()
    seed = int(req_data["seed"]) if req_data.get("seed") is not None else 42

    client = ComfyClient(comfy_url)
    stage_tag = f"videepo/vfx_atlas/{job_dir.name}/{uuid.uuid4().hex[:8]}"
    src_rel = client.stage_input_file(src_path, f"{stage_tag}/src{src_path.suffix or '.png'}")
    ref_rels = [
        client.stage_input_file(rp, f"{stage_tag}/ref_{idx}{rp.suffix or '.png'}")
        for idx, rp in enumerate(ref_paths)
    ]
    out_prefix = f"videepo/vfx_atlas/{job_dir.name}/atlas_{atlas_index:02d}_{uuid.uuid4().hex[:6]}"

    if model_id == "qwen_edit_2511":
        steps = int(req_data["steps"]) if req_data.get("steps") is not None else 28
        cfg = float(req_data["cfg"]) if req_data.get("cfg") is not None else 4.5
        denoise = float(req_data["denoise"]) if req_data.get("denoise") is not None else 1.0
        graph = workflows.build_qwen_keyframe_workflow(
            input_image_rel=src_rel,
            output_prefix=out_prefix,
            pos_prompt=prompt_text,
            neg_prompt=neg_prompt or config.DEFAULT_STYLE_NEG,
            width=gen_w,
            height=gen_h,
            steps=steps,
            cfg=cfg,
            seed=seed,
            denoise=denoise,
            ref_image2_rel=ref_rels[0] if len(ref_rels) >= 1 else None,
            ref_image3_rel=ref_rels[1] if len(ref_rels) >= 2 else None,
        )
        save_node_id = "16"
    else:
        steps = int(req_data["steps"]) if req_data.get("steps") is not None else 28
        guidance = float(req_data["guidance"]) if req_data.get("guidance") is not None else 4.0
        graph = workflows.build_flux2_edit_workflow(
            src_image_rel=src_rel,
            prompt_text=prompt_text,
            output_prefix=out_prefix,
            width=gen_w,
            height=gen_h,
            steps=steps,
            guidance=guidance,
            seed=seed,
            char_ref_rels=ref_rels,
        )
        save_node_id = "17"

    if progress_cb:
        progress_cb(2, 5, f"Astra Code-VFX: {model_id} painting GPU material atlas #{atlas_index} ({gen_w}x{gen_h})...")

    async def _run_comfy() -> Path:
        cancel_async = asyncio.Event()

        async def _watch_cancel() -> None:
            while not cancel_async.is_set():
                if cancel_event and cancel_event.is_set():
                    cancel_async.set()
                    break
                await asyncio.sleep(0.25)

        async def _on_prog(val: int, max_v: int, _label: str) -> None:
            if progress_cb and max_v > 0:
                progress_cb(
                    2,
                    5,
                    f"Astra Code-VFX: {model_id} GPU atlas #{atlas_index} (step {val}/{max_v})...",
                )

        watcher = asyncio.create_task(_watch_cancel())
        try:
            hist = await client.queue_and_wait(
                graph,
                on_progress=_on_prog,
                cancel_event=cancel_async,
                timeout_sec=480,
            )
        finally:
            cancel_async.set()
            watcher.cancel()
            try:
                await watcher
            except BaseException:
                pass

        outputs = hist.get("outputs", {})
        node_out = outputs.get(save_node_id) or next(
            (v for v in outputs.values() if isinstance(v, dict) and v.get("images")),
            None,
        )
        if not node_out or not node_out.get("images"):
            raise RuntimeError(f"ComfyUI {model_id} returned no saved atlas image.")
        raw_atlas_dl = out_path.with_suffix(".comfy_raw.png")
        saved_path = await client.fetch_output_file_async(node_out["images"][0], raw_atlas_dl)
        if not saved_path.is_file():
            raise FileNotFoundError(f"ComfyUI saved atlas image missing on disk: {saved_path}")
        return saved_path

    saved_comfy_png = asyncio.run(_run_comfy())

    try:
        with Image.open(saved_comfy_png) as out_im:
            rgb_im = out_im.convert("RGB")
            if rgb_im.size != (final_w, final_h):
                rgb_im = rgb_im.resize((final_w, final_h), Image.Resampling.LANCZOS)
            rgb_np = np.asarray(rgb_im, dtype=np.uint8)
    finally:
        if saved_comfy_png.name.endswith(".comfy_raw.png"):
            saved_comfy_png.unlink(missing_ok=True)

    matte_written: Optional[str] = None
    key_color = req_data.get("key_color")
    if key_color:
        rgb_np, matte_u8 = vfx_tools.extract_chroma_matte_and_despill(rgb_np, key_color=str(key_color))
        if matte_out_path is not None:
            ok_m, m_buf = cv.imencode(".png", matte_u8)
            if not ok_m:
                raise RuntimeError("Failed to encode atlas matte PNG.")
            matte_out_path.write_bytes(m_buf.tobytes())
            matte_written = str(matte_out_path)
    elif matte_out_path is not None:
        # Full opaque matte when no chroma key requested
        matte_u8 = np.full((final_h, final_w), 255, dtype=np.uint8)
        ok_m, m_buf = cv.imencode(".png", matte_u8)
        if not ok_m:
            raise RuntimeError("Failed to encode full atlas matte PNG.")
        matte_out_path.write_bytes(m_buf.tobytes())
        matte_written = str(matte_out_path)

    ok_img, img_buf = cv.imencode(".png", cv.cvtColor(rgb_np, cv.COLOR_RGB2BGR))
    if not ok_img:
        raise RuntimeError("Failed to encode final atlas PNG.")
    out_path.write_bytes(img_buf.tobytes())

    return {
        "ok": True,
        "file": str(out_path),
        "matte_file": matte_written,
        "model": model_id,
        "size": [final_w, final_h],
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def _poll_atlas_ipc_once(
    job_dir: Path,
    ipc_dir: Path,
    handled_ids: set[str],
    *,
    comfy_url: str,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    atlas_executor: Optional[Callable[..., Dict[str, Any]]] = None,
) -> float:
    """Process any pending `*.req.json` atlas requests in `ipc_dir`. Returns GPU seconds spent."""
    spent = 0.0
    if not ipc_dir.is_dir():
        return spent
    exec_fn = atlas_executor or execute_comfy_atlas_request
    for req_file in sorted(ipc_dir.glob("*.req.json")):
        req_id = req_file.name[: -len(".req.json")]
        if req_id in handled_ids:
            continue
        res_file = ipc_dir / f"{req_id}.res.json"
        if res_file.is_file():
            handled_ids.add(req_id)
            continue
        handled_ids.add(req_id)
        t0 = time.monotonic()
        try:
            req_data = json.loads(req_file.read_text(encoding="utf-8-sig"))
            res_payload = exec_fn(
                job_dir,
                req_data,
                comfy_url=comfy_url,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                atlas_index=len(handled_ids),
            )
        except Exception as exc:
            res_payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        spent += time.monotonic() - t0
        res_tmp = ipc_dir / f"{req_id}.res.tmp"
        res_tmp.write_text(json.dumps(res_payload, indent=2), encoding="utf-8")
        res_tmp.replace(res_file)
    return spent


def run_astra_vfx_restyle_sync(
    job_dir: Path,
    staged_info: Dict[str, Any],
    *,
    timeout_sec: int = 1200,
    comfy_url: str = config.DEFAULT_COMFY_URL,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    atlas_executor: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Execute the modular cinematic-restyle local VFX compositor stage using subscription-backed
    `codex exec -m gpt-6.3-astra -s workspace-write` inside an isolated job directory.

    Redirects stdin/stdout/stderr through disk files (`astra_vfx_prompt.txt`, `astra_vfx.log`)
    to prevent Windows pipe-buffer deadlocks, and bridges `vfx_tools.py render-atlas` requests
    to Videepo's local ComfyUI GPU (FLUX.2 [dev] / Qwen-Edit-2511) over a zero-network file-IPC
    channel (`_atlas_ipc/`).
    """
    codex_exe = astra_client.find_codex_executable()
    if not codex_exe:
        raise RuntimeError("Codex CLI (`codex`) is not installed on PATH.")
    if not (Path.home() / ".codex" / "auth.json").is_file():
        raise RuntimeError("Codex CLI is not signed in (`codex login` required).")

    py_exe = sys.executable
    local_vfx_cli = job_dir / "vfx_tools.py"
    vfx_cli = "vfx_tools.py" if local_vfx_cli.is_file() else str(VFX_TOOLS_SCRIPT)
    skill_ref = "./SKILL.md" if (job_dir / "SKILL.md").is_file() else str(SKILL_MD_PATH)

    ipc_dir = job_dir / "_atlas_ipc"
    ipc_dir.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb(1, 5, "Launching Astra Code-VFX worker (local FLUX.2 GPU atlas bridge ready)")

    prompt = (
        f"You are executing a local `cinematic-restyle` VFX job inside the current working directory (`{job_dir}`).\n"
        f"First read `{skill_ref}` and `./contract.json`.\n\n"
        f"Available local VFX worker CLI (zero-network inside sandbox, JSON stdout):\n"
        f"  \"{py_exe}\" \"{vfx_cli}\" probe source.mp4 --timeline --digest\n"
        f"  \"{py_exe}\" \"{vfx_cli}\" extract source.mp4 decoded\n"
        f"  \"{py_exe}\" \"{vfx_cli}\" render-atlas <atlas_plan.json> <atlas_out.png>\n"
        f"  \"{py_exe}\" \"{vfx_cli}\" track <before.png> <after.png> <points.json> [--threshold 1.0]\n"
        f"  \"{py_exe}\" \"{vfx_cli}\" project <plan.json> <out.png>\n"
        f"  \"{py_exe}\" \"{vfx_cli}\" image-check <source.png> <out.png> [--editable <mask.png>]\n"
        f"  \"{py_exe}\" \"{vfx_cli}\" encode source.mp4 rendered result.mp4\n"
        f"  \"{py_exe}\" \"{vfx_cli}\" verify source.mp4 result.mp4\n\n"
        "IMPORTANT — Local RTX GPU Photorealistic Atlas Renderer (`render-atlas`) & Cinema Realism Rules:\n"
        "You have direct access to the host's local FLUX.2 [dev] (default, 28 steps) and Qwen-Edit-2511 GPU image editor via `render-atlas`!\n"
        "Do NOT fall back to crude procedural OpenCV rectangles/noise OR leak raw low-poly CGI surfaces into the final render.\n"
        "Strict Cinema Realism Rules (mandatory for visible photorealism):\n"
        "- FULL MATERIAL REPLACEMENT: Replace 90-100% of every visible low-poly CGI surface (hull, turrets, characters, ground, sky/planet, explosions, battle damage/breaches, debris) with FLUX.2-painted atlases. NEVER blend >10% raw CGI pixels back over a painted surface (no `0.5*atlas + 0.4*raw`!), NEVER desaturate FLUX.2's rich weathered tones back to flat gray, and NEVER apply a global post-blur over sharp FLUX.2 rivets/micro-detail.\n"
        "- MULTI-STATE KEY-EVENT ATLASES: Whenever a shot has a major state change (e.g. hull intact -> peak explosion -> scorched breached hull; closed bay -> deployed turret; moving character pose), render a dedicated FLUX.2 atlas for EACH distinct state (e.g. `start_atlas.png`, `peak_fx_atlas.png`, `damaged_end_atlas.png`) so damaged/moving regions never drop back to raw low-poly polygons.\n"
        "- HIGH-RES ATLAS DETAIL: Request `\"width\": 1280, \"height\": 960` (with `\"match_source_size\": true` or native resampling) and `\"steps\": 28` for hero plates so panel seams, bolts, scorching, and metallic micro-relief stay tack-sharp.\n"
        "- BROAD-LIGHT RELIGHTING ONLY: When using `vfx_tools.py project`, use `\"strength\": 0.92` to `1.0` and `\"source_detail_weight\": 0.15` (so macro cast shadows and flashes transfer without re-injecting flat Gouraud shading onto FLUX.2 speculars).\n"
        "Example `atlas_plan.json`:\n"
        "```json\n"
        "{\n"
        "  \"source\": \"decoded/000000.png\",\n"
        "  \"refs\": [\"refs/subject_target.png\"],\n"
        "  \"prompt\": \"Use image 1 as the exact geometric design reference. Preserve exact contour, all openings, panel joints, and viewing angle. Paint ultra-photorealistic live-action cinematic VFX IMAX film surfaces matching the weathered materials in image 2, with crisp panel seams, bolts, micro-scratches, grime, and dramatic specular highlights...\",\n"
        "  \"model\": \"flux2_dev\",\n"
        "  \"width\": 1280,\n"
        "  \"height\": 960,\n"
        "  \"match_source_size\": true,\n"
        "  \"steps\": 28,\n"
        "  \"guidance\": 4.0,\n"
        "  \"seed\": 42\n"
        "}\n"
        "```\n"
        "(Optional: add `\"key_color\": \"blue\"` + `\"matte_output\": \"atlases/subject_matte.png\"` for isolated cutouts.)\n\n"
        "Requirements:\n"
        "1. Work strictly inside this job directory.\n"
        "2. Inspect `source.mp4`, `styled_keyframe.png` (if present), any `pre_rendered_anchors` listed in `contract.json`, and all reference images in `refs/`.\n"
        "   IMPORTANT: If `contract.json` lists `pre_rendered_anchors` (user-approved live-action plates for specific `frame_idx` frames) or `styled_keyframe.png` (frame 0), REUSE those exact files directly as your locked plates for those frames instead of repainting them from scratch!\n"
        "3. Generate photorealistic FLUX.2 material atlas(es) for every major surface & state via `vfx_tools.py render-atlas`, build a full-resolution proof first, verify ZERO raw low-poly CGI bleed-back and sharp micro-detail, then render all frames into `rendered/%06d.png` (exact RGB8 original dimensions).\n"
        "4. Encode `result.mp4` with `vfx_tools.py encode source.mp4 rendered result.mp4` and verify `ok: true` with `vfx_tools.py verify source.mp4 result.mp4`.\n"
        "5. Keep the final summary concise and list atlases rendered, measurements, any repairs made, and confirmation of `result.mp4`."
    )

    prompt_file = job_dir / "astra_vfx_prompt.txt"
    prompt_file.write_text(prompt, encoding="utf-8")
    log_file = job_dir / "astra_vfx.log"
    out_last_msg = job_dir / "astra_vfx_summary.txt"

    env = os.environ.copy()
    ff_bin = Path(vfx_tools.resolve_binary("ffmpeg"))
    fp_bin = Path(vfx_tools.resolve_binary("ffprobe"))
    env["FFMPEG_BIN"] = str(ff_bin)
    env["FFPROBE_BIN"] = str(fp_bin)
    env["VIDEEPO_ATLAS_IPC_DIR"] = str(ipc_dir)

    # Grant sandboxed workspace-write access to Python venv, base interpreter, and ffmpeg/ffprobe tool dirs
    add_dir_args: List[str] = []
    seen_dirs: set[str] = set()
    for d in (
        Path(sys.executable).resolve().parent.parent,
        Path(sys.base_prefix).resolve(),
        ff_bin.parent if ff_bin.is_file() else None,
        fp_bin.parent if fp_bin.is_file() else None,
    ):
        if d and d.is_dir():
            key = str(d)
            if key not in seen_dirs:
                seen_dirs.add(key)
                add_dir_args.extend(["--add-dir", key])

    # Attach visual references (styled keyframe + up to 3 subject refs) directly via -i
    image_args: List[str] = []
    kf_file = job_dir / "styled_keyframe.png"
    if kf_file.is_file():
        image_args.extend(["-i", str(kf_file)])
    refs_dir = job_dir / "refs"
    if refs_dir.is_dir():
        for ref_p in sorted(refs_dir.glob("*"))[:3]:
            if ref_p.is_file() and ref_p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                image_args.extend(["-i", str(ref_p)])

    cmd = [
        codex_exe,
        "exec",
        "-m",
        astra_client.ASTRA_MODEL_ID,
        "-s",
        "workspace-write",
        "--skip-git-repo-check",
        "-C",
        str(job_dir),
        *add_dir_args,
        *image_args,
        "-o",
        str(out_last_msg),
        "-",
    ]

    handled_atlas_ids: set[str] = set()
    gpu_busy_sec = 0.0

    with prompt_file.open("rb") as pf, log_file.open("wb") as lf:
        proc = subprocess.Popen(
            cmd,
            stdin=pf,
            stdout=lf,
            stderr=subprocess.STDOUT,
            cwd=str(job_dir),
            env=env,
        )

        start_ts = time.monotonic()
        last_stage_ts = start_ts
        while proc.poll() is None:
            if cancel_event and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise InterruptedError("Astra Code-VFX job canceled by user.")

            # Bridge any pending local GPU FLUX.2/Qwen atlas render requests from the sandbox
            gpu_busy_sec += _poll_atlas_ipc_once(
                job_dir,
                ipc_dir,
                handled_atlas_ids,
                comfy_url=comfy_url,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                atlas_executor=atlas_executor,
            )

            elapsed = time.monotonic() - start_ts
            if (elapsed - gpu_busy_sec) > timeout_sec:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise TimeoutError(f"Astra Code-VFX exceeded timeout of {timeout_sec}s. See {log_file.name}.")
            if progress_cb and (time.monotonic() - last_stage_ts) >= 5.0:
                last_stage_ts = time.monotonic()
                decoded_n = len(list((job_dir / "decoded").glob("*.png"))) if (job_dir / "decoded").is_dir() else 0
                rendered_n = len(list((job_dir / "rendered").glob("*.png"))) if (job_dir / "rendered").is_dir() else 0
                atlas_tag = f" · {len(handled_atlas_ids)} GPU atlas(es)" if handled_atlas_ids else ""
                log_hint = _tail_meaningful_log_line(log_file)
                if rendered_n > 0:
                    progress_cb(3, 5, f"Astra Code-VFX compositing frames ({rendered_n} rendered{atlas_tag} · {int(elapsed)}s)")
                elif decoded_n > 0:
                    progress_cb(2, 5, f"Astra Code-VFX tracking & proof ({decoded_n} decoded{atlas_tag} · {int(elapsed)}s)")
                elif log_hint:
                    progress_cb(1, 5, f"Astra Code-VFX ({int(elapsed)}s{atlas_tag}): {log_hint}")
                else:
                    progress_cb(1, 5, f"Astra Code-VFX inspecting shot contract ({int(elapsed)}s)")
            time.sleep(0.35)

    summary_text = out_last_msg.read_text(encoding="utf-8", errors="replace").strip() if out_last_msg.is_file() else ""
    log_tail = log_file.read_text(encoding="utf-8", errors="replace").strip()[-2000:] if log_file.is_file() else ""

    result_mp4 = job_dir / "result.mp4"
    if not result_mp4.is_file() or result_mp4.stat().st_size == 0:
        raise RuntimeError(
            f"Astra Code-VFX did not produce result.mp4 (exit={proc.returncode}). "
            f"Summary: {summary_text[:400] or log_tail[-400:]}"
        )

    if progress_cb:
        progress_cb(4, 5, "Verifying rational PTS clock, BT.709 color tags, and audio packets")

    verification = verify_video_take(Path(staged_info["source_path"]), result_mp4)
    return {
        "ok": True,
        "result_mp4": str(result_mp4),
        "job_dir": str(job_dir),
        "contract_path": staged_info["contract_path"],
        "log_path": str(log_file),
        "atlases_rendered": len(handled_atlas_ids),
        "verification": verification,
        "summary": summary_text,
        "log_tail": log_tail,
    }


def run_gemini_vfx_restyle_sync(
    job_dir: Path,
    staged_info: Dict[str, Any],
    *,
    model_id: str = "gemini-3.8-flash",
    timeout_sec: int = 1200,
    comfy_url: str = config.DEFAULT_COMFY_URL,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    atlas_executor: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Execute the modular `cinematic-restyle` adaptive Code-VFX workflow using Google Gemini
    (multimodal function-calling agent loop over the user's vaulted `gemini_api_key`) inside
    the isolated `job_dir`. Reuses the exact same `_atlas_ipc/` local FLUX.2 GPU bridge and
    `vfx_tools.py` CLI as Astra Code-VFX so it works seamlessly with zero OpenAI dependency.
    """
    import base64
    import io
    import httpx
    from PIL import Image
    from .frontier import google_provider, vault

    api_key, _ = vault.get_secret("gemini_api_key")
    if not api_key:
        raise RuntimeError("Google Gemini API key is not configured in Studio Settings -> Frontier Providers.")

    eff_model = str(model_id or "gemini-3.8-flash").strip()
    if eff_model == "auto":
        eff_model = "gemini-3.8-flash"

    py_exe = sys.executable
    local_vfx_cli = job_dir / "vfx_tools.py"
    vfx_cli = "vfx_tools.py" if local_vfx_cli.is_file() else str(VFX_TOOLS_SCRIPT)
    skill_ref = "./SKILL.md" if (job_dir / "SKILL.md").is_file() else str(SKILL_MD_PATH)

    ipc_dir = job_dir / "_atlas_ipc"
    ipc_dir.mkdir(parents=True, exist_ok=True)
    log_file = job_dir / "gemini_vfx.log"
    log_lines: List[str] = []

    def _log(msg: str) -> None:
        log_lines.append(msg)
        try:
            log_file.write_text("\n".join(log_lines[-400:]) + "\n", encoding="utf-8")
        except Exception:
            pass

    job_root = job_dir.resolve()

    def _safe_path(rel_path: str) -> Path:
        p = (job_root / str(rel_path or "")).resolve()
        if job_root != p and job_root not in p.parents:
            raise ValueError(f"Path escapes isolated job_dir: {rel_path}")
        return p

    # Background thread serving local ComfyUI FLUX.2 atlas requests from vfx_tools.py render-atlas
    ipc_stop = threading.Event()
    handled_atlas_ids: set[str] = set()
    atlas_lock = threading.Lock()
    atlas_exec = atlas_executor or execute_comfy_atlas_request

    def _ipc_worker() -> None:
        while not ipc_stop.is_set():
            if cancel_event and cancel_event.is_set():
                break
            try:
                _poll_and_handle_atlas_ipc(
                    job_dir,
                    ipc_dir,
                    comfy_url=comfy_url,
                    handled_ids=handled_atlas_ids,
                    cancel_event=cancel_event,
                    progress_cb=progress_cb,
                    atlas_executor=atlas_exec,
                )
            except Exception as exc:
                _log(f"[atlas_ipc_err] {exc}")
            time.sleep(0.25)

    ipc_thread = threading.Thread(target=_ipc_worker, daemon=True)
    ipc_thread.start()

    if progress_cb:
        progress_cb(1, 5, f"Launching Gemini Code-VFX ({eff_model}, local FLUX.2 GPU bridge ready)")

    tools_spec = [
        {
            "functionDeclarations": [
                {
                    "name": "read_file",
                    "description": "Read a text file inside the isolated VFX job directory (e.g. SKILL.md, contract.json, verify.json).",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "path": {"type": "STRING", "description": "Relative path inside job_dir."},
                            "max_chars": {"type": "INTEGER", "description": "Max characters to read (default 14000)."},
                        },
                        "required": ["path"],
                    },
                },
                {
                    "name": "write_file",
                    "description": "Write or overwrite a Python script or JSON file inside the isolated VFX job directory.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "path": {"type": "STRING", "description": "Relative path inside job_dir."},
                            "content": {"type": "STRING", "description": "Full text content to write."},
                        },
                        "required": ["path", "content"],
                    },
                },
                {
                    "name": "run_python",
                    "description": "Run Python inside job_dir: e.g. args=['vfx_tools.py', 'extract', 'source.mp4', 'decoded'] or args=['compose.py'].",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "args": {
                                "type": "ARRAY",
                                "items": {"type": "STRING"},
                                "description": "Arguments passed to the Python interpreter (e.g. ['paint.py']).",
                            },
                            "timeout_sec": {"type": "INTEGER", "description": "Subprocess timeout in seconds (default 600)."},
                        },
                        "required": ["args"],
                    },
                },
                {
                    "name": "inspect_image",
                    "description": "Visually inspect a rendered PNG/JPG image inside job_dir (e.g. plate0.png, review.jpg) to verify photorealism, silhouettes, and zero artifacts.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "path": {"type": "STRING", "description": "Relative path to image inside job_dir."},
                        },
                        "required": ["path"],
                    },
                },
            ]
        }
    ]

    system_prompt = (
        f"You are executing a local `cinematic-restyle` VFX job inside an isolated working directory.\n"
        f"First read `{skill_ref}` and `contract.json` using `read_file`.\n"
        f"Use `run_python` to invoke `{vfx_cli}` (probe, extract, render-atlas, track, project, image-check, encode, verify) "
        f"and custom Python scripts you write with `write_file` (OpenCV, NumPy, SciPy, Pillow are installed).\n"
        f"Rules:\n"
        f"- If `contract.json` lists `pre_rendered_anchors` or `styled_keyframe.png`, REUSE those exact user-approved plates directly for their `frame_idx` frames instead of repainting them from scratch.\n"
        f"- Paint additional key-state FLUX.2 plates via `run_python(args=['{vfx_cli}', 'render-atlas', 'plate.json', 'plate.png'])` "
        f"at 1280x960 (steps=28, match_source_size=true) for full live-action material replacement.\n"
        f"- Never leak >10% raw low-poly CGI pixels into rendered frames; preserve exact framing, silhouettes, occlusions, and colors.\n"
        f"- Use `inspect_image` on key plates and a contact sheet (`review.jpg`) before finalizing.\n"
        f"- You MUST produce `result.mp4` via `{vfx_cli} encode source.mp4 rendered result.mp4` and run "
        f"`{vfx_cli} verify source.mp4 result.mp4` until `ok: true`.\n"
        f"- When `result.mp4` is verified, reply with a concise final summary (no further tool calls)."
    )

    contents: List[Dict[str, Any]] = [
        {"role": "user", "parts": [{"text": "Begin the cinematic-restyle VFX job now. Read SKILL.md and contract.json first."}]}
    ]

    t0 = time.monotonic()
    summary_text = ""
    url = f"{google_provider.GEMINI_API_BASE}/models/{eff_model}:generateContent?key={api_key}"

    try:
        max_turns = 28
        for turn in range(1, max_turns + 1):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Gemini Code-VFX canceled by user.")
            elapsed = time.monotonic() - t0
            if elapsed > float(timeout_sec):
                raise TimeoutError(f"Gemini Code-VFX timed out after {int(elapsed)}s.")

            if progress_cb:
                with atlas_lock:
                    a_cnt = len(handled_atlas_ids)
                a_tag = f", {a_cnt} atlases" if a_cnt else ""
                progress_cb(min(3, 1 + turn // 8), 5, f"Gemini Code-VFX ({eff_model}, turn {turn}{a_tag}, {int(elapsed)}s)...")

            body = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "tools": tools_spec,
                "generationConfig": {"temperature": 0.2},
            }
            with httpx.Client(timeout=180.0) as hclient:
                resp = hclient.post(url, json=body)
                if resp.status_code >= 400:
                    raise RuntimeError(f"Gemini API HTTP {resp.status_code}: {resp.text[:400]}")
                data = resp.json()

            cands = data.get("candidates") or []
            if not cands:
                raise RuntimeError(f"Gemini returned no candidates: {str(data)[:300]}")
            model_content = cands[0].get("content") or {}
            parts = model_content.get("parts") or []
            contents.append({"role": "model", "parts": parts})

            fn_calls = [p["functionCall"] for p in parts if isinstance(p, dict) and "functionCall" in p]
            text_parts = [p.get("text", "") for p in parts if isinstance(p, dict) and "text" in p]
            if text_parts:
                summary_text = "\n".join(t.strip() for t in text_parts if t.strip())
                _log(f"[turn {turn} model] {summary_text[:300]}")

            if not fn_calls:
                break

            fn_resp_parts: List[Dict[str, Any]] = []
            extra_image_parts: List[Dict[str, Any]] = []
            for fc in fn_calls:
                fname = str(fc.get("name") or "")
                fargs = fc.get("args") or {}
                _log(f"[turn {turn} tool] {fname}({json.dumps(fargs)[:240]})")
                try:
                    if fname == "read_file":
                        fp = _safe_path(fargs.get("path", ""))
                        mc = int(fargs.get("max_chars") or 14000)
                        txt = fp.read_text(encoding="utf-8", errors="replace")[:mc] if fp.is_file() else f"ERROR: File not found: {fargs.get('path')}"
                        result_obj: Dict[str, Any] = {"ok": fp.is_file(), "content": txt}
                    elif fname == "write_file":
                        fp = _safe_path(fargs.get("path", ""))
                        fp.parent.mkdir(parents=True, exist_ok=True)
                        fp.write_text(str(fargs.get("content") or ""), encoding="utf-8")
                        result_obj = {"ok": True, "bytes": fp.stat().st_size}
                    elif fname == "run_python":
                        raw_args = [str(a) for a in (fargs.get("args") or [])]
                        if not raw_args:
                            result_obj = {"ok": False, "error": "args list is empty"}
                        else:
                            cmd_to = min(int(fargs.get("timeout_sec") or 600), max(30, int(timeout_sec - (time.monotonic() - t0))))
                            env = dict(os.environ)
                            env["VIDEEPO_ATLAS_IPC_DIR"] = str(ipc_dir)
                            proc = subprocess.run(
                                [py_exe, *raw_args],
                                cwd=str(job_root),
                                env=env,
                                capture_output=True,
                                text=True,
                                timeout=cmd_to,
                            )
                            result_obj = {
                                "ok": proc.returncode == 0,
                                "returncode": proc.returncode,
                                "stdout": (proc.stdout or "")[-4000:],
                                "stderr": (proc.stderr or "")[-2000:],
                            }
                    elif fname == "inspect_image":
                        fp = _safe_path(fargs.get("path", ""))
                        if not fp.is_file():
                            result_obj = {"ok": False, "error": f"Image not found: {fargs.get('path')}"}
                        else:
                            with Image.open(fp) as im:
                                im = im.convert("RGB")
                                im.thumbnail((1024, 1024))
                                buf = io.BytesIO()
                                im.save(buf, format="JPEG", quality=85)
                                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                            extra_image_parts.append({"text": f"[Visual inspection of {fargs.get('path')}]"})
                            extra_image_parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})
                            result_obj = {"ok": True, "attached_for_visual_review": str(fargs.get("path"))}
                    else:
                        result_obj = {"ok": False, "error": f"Unknown tool: {fname}"}
                except Exception as exc:
                    result_obj = {"ok": False, "error": str(exc)[:600]}

                fn_resp_parts.append({"functionResponse": {"name": fname, "response": result_obj}})

            contents.append({"role": "user", "parts": fn_resp_parts + extra_image_parts})
    finally:
        ipc_stop.set()
        ipc_thread.join(timeout=2.0)

    log_tail = log_file.read_text(encoding="utf-8", errors="replace").strip()[-2000:] if log_file.is_file() else ""
    result_mp4 = job_dir / "result.mp4"
    if not result_mp4.is_file() or result_mp4.stat().st_size == 0:
        raise RuntimeError(
            f"Gemini Code-VFX ({eff_model}) did not produce result.mp4. "
            f"Summary: {summary_text[:400] or log_tail[-400:]}"
        )

    if progress_cb:
        progress_cb(4, 5, "Verifying rational PTS clock, BT.709 color tags, and audio packets")

    verification = verify_video_take(Path(staged_info["source_path"]), result_mp4)
    return {
        "ok": True,
        "result_mp4": str(result_mp4),
        "job_dir": str(job_dir),
        "contract_path": staged_info["contract_path"],
        "log_path": str(log_file),
        "atlases_rendered": len(handled_atlas_ids),
        "verification": verification,
        "summary": summary_text or f"Gemini Code-VFX ({eff_model}) completed and verified result.mp4.",
        "log_tail": log_tail,
    }


def _snap32(v: int) -> int:
    return max(256, int(round(v / 32.0)) * 32)


def ensure_keyframe_take_from_video(
    conn,
    work_dir: Path,
    chunk: Dict[str, Any],
    video_mp4: Path,
    *,
    source_type: str = "astra_vfx",
    model_id: str = "astra_vfx",
    prompt_used: str = "",
) -> Optional[str]:
    """
    Quality-of-life auto-seed: when a chunk has NO Swimlane 3 keyframe takes yet and finishes
    an Astra Code-VFX or external MP4 clip, extract the chunk's `keyframe_frame_offset` frame
    from the rendered clip and register it as active Keyframe Take v1 so the timeline thumbnail
    and downstream Shot Continuity Look references work automatically.
    Never overwrites existing keyframe takes.
    """
    chunk_id = chunk["id"]
    existing = conn.execute(
        "SELECT id FROM keyframe_takes WHERE chunk_id = ? LIMIT 1",
        (chunk_id,),
    ).fetchone()
    if existing:
        return None
    if not video_mp4.is_file():
        return None

    cidx = int(chunk["chunk_index"])
    kf_offset = max(0, int(chunk.get("keyframe_frame_offset") or 0))
    kf_dir = work_dir / "takes" / f"chunk_{cidx:04d}" / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    kf_dst = kf_dir / "take_001.png"

    try:
        actual_offset, _total = media.extract_specific_frame(video_mp4, kf_offset, kf_dst)
    except Exception:
        return None

    kf_id = db.new_id("kft")
    conn.execute(
        """
        INSERT INTO keyframe_takes (
            id, chunk_id, version, model_id, file_path, prompt_used, neg_prompt_used,
            params_json, sheet_ids_json, source_type, is_favorite, is_active, created_at
        ) VALUES (?, ?, 1, ?, ?, ?, '', ?, '[]', ?, 0, 1, ?)
        """,
        (
            kf_id,
            chunk_id,
            model_id,
            str(kf_dst),
            prompt_used,
            json.dumps({"auto_extracted_from_video": True, "frame_offset": int(actual_offset)}),
            source_type,
            db.utc_now(),
        ),
    )
    return kf_id


async def polish_vfx_clip_with_ltx23(
    vfx_mp4: Path,
    job_dir: Path,
    *,
    prompt_text: str,
    negative_prompt: str,
    orig_frame_count: int,
    target_w: int,
    target_h: int,
    target_fps: float,
    comfy_url: str = config.DEFAULT_COMFY_URL,
    polish_sigmas: str = "0.42, 0.28, 0.14, 0.0",
    seed: int = 42,
    on_progress=None,
    on_prompt_id=None,
    cancel_event: Optional[asyncio.Event] = None,
) -> Dict[str, Any]:
    """
    Run the automatic low-sigma LTX-2.3 Distilled GPU polish pass on an already spatially-locked
    Astra Code-VFX clip. Returns path to raw polished MP4 (`polished_raw.mp4`) plus timing metadata.
    """
    t0 = time.monotonic()
    polish_w = _snap32(int(target_w))
    polish_h = _snap32(int(target_h))
    padded_mp4 = job_dir / "vfx_polish_padded.mp4"

    _, padded_frames = await asyncio.to_thread(
        media.prepare_ltx_padded_clip,
        vfx_mp4,
        padded_mp4,
        polish_w,
        polish_h,
        float(target_fps),
        int(orig_frame_count),
    )

    client = ComfyClient(comfy_url)
    stage_tag = f"videepo/vfx_polish/{job_dir.name}/{uuid.uuid4().hex[:6]}"
    vid_rel = client.stage_input_file(padded_mp4, f"{stage_tag}/vfx_padded.mp4")
    out_prefix = f"videepo/vfx_polish/{job_dir.name}/polished_{uuid.uuid4().hex[:6]}"

    graph = workflows.build_ltx23_vfx_polish_workflow(
        src_video_rel=vid_rel,
        prompt_text=prompt_text,
        negative_prompt=negative_prompt or config.DEFAULT_VIDEO_NEG,
        output_prefix=out_prefix,
        polish_w=polish_w,
        polish_h=polish_h,
        num_frames=int(padded_frames),
        fps=float(target_fps),
        polish_sigmas=polish_sigmas,
        seed=int(seed),
    )

    hist = await client.queue_and_wait(
        graph,
        on_progress=on_progress,
        on_prompt_id=on_prompt_id,
        cancel_event=cancel_event,
        timeout_sec=600,
    )

    outputs = hist.get("outputs", {})
    node_out = outputs.get("42") or next(
        (v for v in outputs.values() if isinstance(v, dict) and (v.get("images") or v.get("videos") or v.get("gifs"))),
        None,
    )
    items = []
    if isinstance(node_out, dict):
        items = node_out.get("images") or node_out.get("videos") or node_out.get("gifs") or []
    if not items:
        raise RuntimeError("ComfyUI LTX-2.3 VFX polish returned no video output.")
    polished_raw = job_dir / "polished_raw.mp4"
    await client.fetch_output_file_async(items[0], polished_raw)
    if not polished_raw.is_file():
        raise FileNotFoundError(f"ComfyUI LTX-2.3 polished video missing: {polished_raw}")
    return {
        "ok": True,
        "polished_mp4": str(polished_raw),
        "polish_dims": [polish_w, polish_h],
        "padded_frames": int(padded_frames),
        "polish_sigmas": polish_sigmas,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
