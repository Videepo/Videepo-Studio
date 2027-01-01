from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import db, media

SIG_VERSION = "v2_lab_edge"
DEFAULT_SPEEDS: Tuple[float, ...] = (1.0, 1.25, 1.5, 2.0)


def _clip_cache_key(clip_path: Path, step: int) -> str:
    st = clip_path.stat()
    raw = f"{clip_path.resolve()}|{st.st_size}|{st.st_mtime_ns}|step={step}|{SIG_VERSION}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _frame_features(frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Compute compact LAB + Sobel edge structure features for one BGR frame:
      - lab_norm: mean-centered L2-normalized 24x18x3 LAB vector
      - edge_norm: mean-centered L2-normalized 24x18 Sobel magnitude vector
      - lab_raw: raw 24x18x3 float32 LAB array (for L1 similarity)
      - luma_std: spatial standard deviation of L channel (detects flat/dark frames)
      - edge_energy: mean Sobel magnitude (detects blank/fade frames)
    """
    small_32 = cv2.resize(frame_bgr, (32, 24), interpolation=cv2.INTER_AREA)
    gray_32 = cv2.cvtColor(small_32, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray_32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_32, cv2.CV_32F, 0, 1, ksize=3)
    mag_32 = np.hypot(gx, gy)
    edge_energy = float(mag_32.mean())
    mag_24 = cv2.resize(mag_32, (24, 18), interpolation=cv2.INTER_AREA).reshape(-1)
    edge_c = mag_24 - float(mag_24.mean())
    edge_norm = edge_c / (float(np.linalg.norm(edge_c)) + 1e-6)

    small_24 = cv2.resize(frame_bgr, (24, 18), interpolation=cv2.INTER_AREA)
    lab_raw = cv2.cvtColor(small_24, cv2.COLOR_BGR2LAB).astype(np.float32)
    luma_std = float(lab_raw[:, :, 0].std())
    lab_flat = lab_raw.reshape(-1)
    lab_c = lab_flat - float(lab_flat.mean())
    lab_norm = lab_c / (float(np.linalg.norm(lab_c)) + 1e-6)

    return lab_norm, edge_norm, lab_flat, luma_std, edge_energy


def extract_clip_signature(
    clip_path: Path,
    cache_dir: Optional[Path] = None,
    step: int = 2,
) -> Optional[Dict[str, np.ndarray]]:
    """
    Decode sampled frames of a clip into compact LAB + Sobel-edge arrays, cached on disk
    as tiny `.npz` files so repeat / cross-episode scans complete in seconds.
    """
    if not clip_path or not clip_path.is_file():
        return None

    cache_file: Optional[Path] = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"sig_{_clip_cache_key(clip_path, step)}.npz"
        if cache_file.is_file():
            try:
                with np.load(cache_file) as data:
                    return {
                        "lab_norm": data["lab_norm"].astype(np.float32),
                        "edge_norm": data["edge_norm"].astype(np.float32),
                        "lab_raw": data["lab_raw"].astype(np.float32),
                        "luma_std": data["luma_std"].astype(np.float32),
                        "edge_energy": data["edge_energy"].astype(np.float32),
                    }
            except Exception:
                pass

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return None

    labs_n: List[np.ndarray] = []
    edges_n: List[np.ndarray] = []
    labs_r: List[np.ndarray] = []
    lumas: List[float] = []
    energies: List[float] = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                ln, en, lr, ls, ee = _frame_features(frame)
                labs_n.append(ln)
                edges_n.append(en)
                labs_r.append(lr)
                lumas.append(ls)
                energies.append(ee)
            idx += 1
    finally:
        cap.release()

    if not labs_n:
        return None

    out = {
        "lab_norm": np.stack(labs_n, axis=0).astype(np.float32),
        "edge_norm": np.stack(edges_n, axis=0).astype(np.float32),
        "lab_raw": np.stack(labs_r, axis=0).astype(np.float32),
        "luma_std": np.asarray(lumas, dtype=np.float32),
        "edge_energy": np.asarray(energies, dtype=np.float32),
    }

    if cache_file is not None:
        try:
            np.savez_compressed(
                cache_file,
                lab_norm=out["lab_norm"].astype(np.float16),
                edge_norm=out["edge_norm"].astype(np.float16),
                lab_raw=out["lab_raw"].astype(np.float16),
                luma_std=out["luma_std"],
                edge_energy=out["edge_energy"],
            )
        except Exception:
            pass

    return out


def _detail_penalty(luma_a: np.ndarray, edge_a: np.ndarray, luma_b: np.ndarray, edge_b: np.ndarray) -> float:
    """
    Smoothly penalize flat / dark / blank frames (such as black end-credits or fade-to-black)
    so they never produce spurious high cosine scores against unrelated dark scenes.
    """
    min_luma = min(float(luma_a.mean()), float(luma_b.mean()))
    min_edge = min(float(edge_a.mean()), float(edge_b.mean()))
    luma_fac = min(1.0, max(0.15, min_luma / 14.0))
    edge_fac = min(1.0, max(0.15, min_edge / 14.0))
    return float(luma_fac * edge_fac)


def _score_fine_alignment(
    sig_a: Dict[str, np.ndarray],
    sig_b: Dict[str, np.ndarray],
    coarse_offset_frames: int,
    speed_ratio: float,
    search_radius: int = 4,
) -> Tuple[float, int]:
    """
    Stage 2 fine 16fps frame-accurate alignment around `coarse_offset_frames`.
    Returns `(best_composite_score, best_offset_frames)`.
    """
    Ta = int(sig_a["lab_norm"].shape[0])
    Tb = int(sig_b["lab_norm"].shape[0])
    if Ta <= 0 or Tb <= 0:
        return 0.0, 0

    rel_idxs = np.round(np.arange(Ta) * speed_ratio).astype(int)
    span = int(rel_idxs[-1]) + 1
    if Tb < span:
        # Allow tiny 1-2 frame rounding slack at chunk tail by clamping the last index
        if Tb < max(4, span - 2):
            return 0.0, 0
        max_off = 0
    else:
        max_off = Tb - span

    lo = max(0, coarse_offset_frames - search_radius)
    hi = min(max_off, coarse_offset_frames + search_radius)

    best_score = -1.0
    best_off = lo
    a_lab = sig_a["lab_norm"]
    a_edge = sig_a["edge_norm"]
    a_raw = sig_a["lab_raw"]
    a_luma = sig_a["luma_std"]
    a_ener = sig_a["edge_energy"]

    b_lab = sig_b["lab_norm"]
    b_edge = sig_b["edge_norm"]
    b_raw = sig_b["lab_raw"]
    b_luma = sig_b["luma_std"]
    b_ener = sig_b["edge_energy"]

    for off in range(lo, hi + 1):
        b_idx = np.clip(off + rel_idxs, 0, Tb - 1)
        lab_cos = float(np.sum(a_lab * b_lab[b_idx], axis=1).mean())
        edge_cos = float(np.sum(a_edge * b_edge[b_idx], axis=1).mean())
        l1_err = float(np.mean(np.abs(a_raw - b_raw[b_idx])))
        l1_sim = max(0.0, min(1.0, 1.0 - (l1_err / 90.0)))
        raw_score = 0.45 * max(0.0, lab_cos) + 0.30 * max(0.0, edge_cos) + 0.25 * l1_sim
        pen = _detail_penalty(a_luma, a_ener, b_luma[b_idx], b_ener[b_idx])
        score = raw_score * pen
        if score > best_score:
            best_score = score
            best_off = off

    return max(0.0, min(1.0, best_score)), int(best_off)


def _read_video_frame_rgb(clip_path: Path, frame_idx: int) -> Optional[np.ndarray]:
    if not clip_path.is_file():
        return None
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return None
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target = max(0, min(frame_idx, max(0, total - 1))) if total > 0 else max(0, frame_idx)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def build_match_preview_strip(
    child_clip: Path,
    parent_clip: Path,
    child_frames: int,
    offset_frames: int,
    speed_ratio: float,
    dst_path: Path,
    child_label: str,
    parent_label: str,
) -> Optional[Path]:
    """
    Build a compact 2x2 verification strip (Top: Intro Start + Intro Mid;
    Bottom: Parent @ Offset + Parent @ Mid) for instant visual confirmation.
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    mid_c = max(0, child_frames // 2)
    mid_p = offset_frames + int(round(mid_c * speed_ratio))

    c0 = _read_video_frame_rgb(child_clip, 0)
    cm = _read_video_frame_rgb(child_clip, mid_c)
    p0 = _read_video_frame_rgb(parent_clip, offset_frames)
    pm = _read_video_frame_rgb(parent_clip, mid_p)
    if c0 is None or p0 is None:
        return None
    if cm is None:
        cm = c0
    if pm is None:
        pm = p0

    tw, th = 220, 124
    pad = 6
    canvas = Image.new("RGB", (tw * 2 + pad * 3, th * 2 + pad * 3), (12, 16, 26))
    draw = ImageDraw.Draw(canvas)

    tiles = [
        (c0, pad, pad, f"{child_label} · f0"),
        (cm, tw + pad * 2, pad, f"{child_label} · f{mid_c}"),
        (p0, pad, th + pad * 2, f"{parent_label} · f{offset_frames}"),
        (pm, tw + pad * 2, th + pad * 2, f"{parent_label} · f{mid_p}"),
    ]
    for arr, x, y, lbl in tiles:
        im = Image.fromarray(arr).resize((tw, th), Image.Resampling.BILINEAR)
        canvas.paste(im, (x, y))
        draw.rectangle([x, y, x + tw, y + 16], fill=(8, 12, 22))
        draw.text((x + 4, y + 3), lbl[:34], fill=(226, 232, 240))

    tmp = dst_path.with_suffix(".tmp.jpg")
    canvas.save(tmp, format="JPEG", quality=86)
    tmp.replace(dst_path)
    return dst_path


def scan_source_matches(
    project_id: str,
    intro_chunk_ids: Sequence[str],
    extra_project_ids: Optional[Sequence[str]] = None,
    min_score: float = 0.85,
    strong_threshold: float = 0.88,
    speed_candidates: Sequence[float] = DEFAULT_SPEEDS,
    include_series_pool: bool = True,
) -> Dict[str, Any]:
    """
    Two-stage CPU-only visual subsequence matcher (0 VRAM):
      - Stage 1 (8fps coarse): LAB + Sobel-edge sliding window across 1.0x–2.0x speeds.
      - Stage 2 (16fps fine): exact frame-offset refinement + L1 & dark-frame guard + 2x2 preview strip.
    Supports scanning against the current project AND any sibling projects in the same series.
    """
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise KeyError(f"Project not found: {project_id}")

        intro_set = list(dict.fromkeys(str(cid).strip() for cid in intro_chunk_ids if str(cid).strip()))
        if not intro_set:
            raise ValueError("At least one intro chunk ID is required to scan.")

        ph = ",".join("?" for _ in intro_set)
        intro_rows = [
            dict(r)
            for r in conn.execute(
                f"SELECT * FROM chunks WHERE project_id = ? AND id IN ({ph}) ORDER BY chunk_index ASC",
                [project_id, *intro_set],
            ).fetchall()
        ]
        if not intro_rows:
            raise ValueError("None of the specified intro chunks belong to this project.")

        search_pids = [project_id]
        for epid in (extra_project_ids or []):
            s = str(epid).strip()
            if s and s not in search_pids:
                search_pids.append(s)

        cur_series = (proj.get("series_name") or "").strip()
        if include_series_pool and cur_series and cur_series.lower() != "default series":
            sib_rows = conn.execute(
                "SELECT id FROM projects WHERE lower(series_name) = lower(?) AND id != ? ORDER BY COALESCE(season_num, 1) ASC, COALESCE(episode_num, 999) ASC, created_at ASC",
                (cur_series, project_id),
            ).fetchall()
            for sr in sib_rows:
                sid = str(sr["id"])
                if sid not in search_pids:
                    search_pids.append(sid)

        sp_ph = ",".join("?" for _ in search_pids)
        proj_map = {
            r["id"]: dict(r)
            for r in conn.execute(f"SELECT id, name, work_dir, effective_fps FROM projects WHERE id IN ({sp_ph})", search_pids).fetchall()
        }
        cand_rows = [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT c.*, ca.scene_type,
                       (SELECT vt.id FROM video_takes vt WHERE vt.chunk_id = c.id AND vt.is_active = 1 ORDER BY vt.version DESC LIMIT 1) AS active_video_take_id
                FROM chunks c
                LEFT JOIN chunk_analyses ca ON ca.chunk_id = c.id
                WHERE c.project_id IN ({sp_ph})
                  AND COALESCE(c.processing_policy, 'render') = 'render'
                ORDER BY c.project_id ASC, c.chunk_index ASC
                """,
                search_pids,
            ).fetchall()
        ]

        # Existing links for these intro chunks (so the review UI knows current state)
        existing_links = {
            r["child_chunk_id"]: dict(r)
            for r in conn.execute(
                f"SELECT * FROM chunk_source_links WHERE child_chunk_id IN ({ph})",
                intro_set,
            ).fetchall()
        }

    intro_id_set = {r["id"] for r in intro_rows}
    candidates = [
        c for c in cand_rows
        if c["id"] not in intro_id_set
        and (c.get("scene_type") or "") != "fade_or_dark"
        and (c.get("processing_policy") or "render") != "passthrough_credits"
    ]

    cache_dir = Path(proj["work_dir"]) / "match_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Extract/load coarse 8fps signatures (step=2)
    intro_coarse: Dict[str, Dict[str, np.ndarray]] = {}
    for c in intro_rows:
        cp = Path(c.get("source_clip_av_path") or c.get("source_clip_raw_path") or "")
        sig = extract_clip_signature(cp, cache_dir=cache_dir, step=2)
        if sig is not None:
            intro_coarse[c["id"]] = sig

    cand_coarse: Dict[str, Dict[str, np.ndarray]] = {}
    for c in candidates:
        p_work = Path(proj_map[c["project_id"]]["work_dir"]) / "match_cache"
        cp = Path(c.get("source_clip_av_path") or c.get("source_clip_raw_path") or "")
        sig = extract_clip_signature(cp, cache_dir=p_work, step=2)
        if sig is not None and float(sig["luma_std"].mean()) >= 7.0:
            cand_coarse[c["id"]] = sig

    cand_by_id = {c["id"]: c for c in candidates}
    fine_cache: Dict[str, Dict[str, np.ndarray]] = {}

    def _get_fine(chunk_row: Dict[str, Any]) -> Optional[Dict[str, np.ndarray]]:
        cid = chunk_row["id"]
        if cid not in fine_cache:
            cp = Path(chunk_row.get("source_clip_av_path") or chunk_row.get("source_clip_raw_path") or "")
            p_work = Path(proj_map[chunk_row["project_id"]]["work_dir"]) / "match_cache"
            sig = extract_clip_signature(cp, cache_dir=p_work, step=1)
            if sig is not None:
                fine_cache[cid] = sig
        return fine_cache.get(cid)

    results: List[Dict[str, Any]] = []
    strong_count = 0
    review_count = 0

    speeds = [float(s) for s in speed_candidates if float(s) > 0]

    for ic in intro_rows:
        cid = ic["id"]
        sig_a = intro_coarse.get(cid)
        if sig_a is None:
            results.append(
                {
                    "child_chunk_id": cid,
                    "child_chunk_index": int(ic["chunk_index"]),
                    "child_frame_count": int(ic["original_frame_count"]),
                    "child_duration_sec": float(ic["duration_sec"]),
                    "tier": "unmatched",
                    "best_match": None,
                    "alternates": [],
                    "existing_link": existing_links.get(cid),
                }
            )
            continue

        Ta = int(sig_a["lab_norm"].shape[0])
        a_lab = sig_a["lab_norm"]
        a_edge = sig_a["edge_norm"]
        a_luma = sig_a["luma_std"]
        a_ener = sig_a["edge_energy"]
        top_coarse: List[Tuple[float, str, int, float]] = []

        for bcid, sig_b in cand_coarse.items():
            Tb = int(sig_b["lab_norm"].shape[0])
            if Tb < max(3, Ta - 1):
                continue
            S_lab = a_lab @ sig_b["lab_norm"].T
            S_edge = a_edge @ sig_b["edge_norm"].T
            S = 0.60 * np.maximum(0.0, S_lab) + 0.40 * np.maximum(0.0, S_edge)
            b_luma = sig_b["luma_std"]
            b_ener = sig_b["edge_energy"]

            best_for_cand = (-1.0, 0, 1.0)
            for spd in speeds:
                rel = np.round(np.arange(Ta) * spd).astype(int)
                span = int(rel[-1]) + 1
                if Tb < span:
                    if spd == 1.0 and Tb >= Ta - 1:
                        max_off = 0
                    else:
                        continue
                else:
                    max_off = Tb - span

                a_arange = np.arange(Ta)
                for off in range(0, max_off + 1):
                    b_idx = np.clip(off + rel, 0, Tb - 1)
                    sc = float(S[a_arange, b_idx].mean())
                    if sc > best_for_cand[0]:
                        pen = _detail_penalty(a_luma, a_ener, b_luma[b_idx], b_ener[b_idx])
                        adj = sc * pen
                        if adj > best_for_cand[0]:
                            best_for_cand = (adj, off * 2, spd)

            if best_for_cand[0] >= max(0.50, min_score - 0.14):
                top_coarse.append((best_for_cand[0], bcid, best_for_cand[1], best_for_cand[2]))

        top_coarse.sort(key=lambda x: x[0], reverse=True)
        top_coarse = top_coarse[:3]

        # Stage 2: Fine 16fps refinement on Top-3 candidates
        fine_matches: List[Dict[str, Any]] = []
        sig_a_fine = _get_fine(ic) if top_coarse else None
        if sig_a_fine is not None:
            for _, bcid, coarse_off, spd in top_coarse:
                bc = cand_by_id[bcid]
                sig_b_fine = _get_fine(bc)
                if sig_b_fine is None:
                    continue
                fine_score, fine_off = _score_fine_alignment(
                    sig_a_fine,
                    sig_b_fine,
                    coarse_offset_frames=coarse_off,
                    speed_ratio=spd,
                    search_radius=4,
                )
                fine_matches.append(
                    {
                        "parent_chunk_id": bcid,
                        "parent_project_id": bc["project_id"],
                        "parent_project_name": proj_map[bc["project_id"]]["name"],
                        "parent_chunk_index": int(bc["chunk_index"]),
                        "parent_frame_count": int(bc["original_frame_count"]),
                        "parent_duration_sec": float(bc["duration_sec"]),
                        "parent_has_render": bool(bc.get("active_video_take_id")),
                        "offset_frames": fine_off,
                        "speed_ratio": spd,
                        "match_score": round(fine_score, 4),
                        "preview_path": None,
                    }
                )

        fine_matches.sort(key=lambda m: m["match_score"], reverse=True)
        best_match = fine_matches[0] if fine_matches else None

        if best_match and best_match["match_score"] >= min_score:
            tier = "strong" if best_match["match_score"] >= strong_threshold else "review"
            if tier == "strong":
                strong_count += 1
            else:
                review_count += 1
            # Build 2x2 verification strip for the top match
            child_clip = Path(ic.get("source_clip_av_path") or ic.get("source_clip_raw_path") or "")
            p_row = cand_by_id[best_match["parent_chunk_id"]]
            parent_clip = Path(p_row.get("source_clip_av_path") or p_row.get("source_clip_raw_path") or "")
            preview_dst = cache_dir / f"preview_{cid}_{best_match['parent_chunk_id']}_f{best_match['offset_frames']}.jpg"
            prev_p = build_match_preview_strip(
                child_clip=child_clip,
                parent_clip=parent_clip,
                child_frames=int(ic["original_frame_count"]),
                offset_frames=best_match["offset_frames"],
                speed_ratio=best_match["speed_ratio"],
                dst_path=preview_dst,
                child_label=f"Intro #{int(ic['chunk_index']):04d}",
                parent_label=f"#{best_match['parent_chunk_index']:04d} ({best_match['speed_ratio']:.2g}x)",
            )
            if prev_p:
                best_match["preview_path"] = prev_p.name
        else:
            tier = "unmatched"
            if best_match and best_match["match_score"] < 0.55:
                best_match = None

        results.append(
            {
                "child_chunk_id": cid,
                "child_chunk_index": int(ic["chunk_index"]),
                "child_frame_count": int(ic["original_frame_count"]),
                "child_duration_sec": float(ic["duration_sec"]),
                "tier": tier,
                "best_match": best_match,
                "alternates": fine_matches[1:3] if best_match else [],
                "existing_link": existing_links.get(cid),
            }
        )

    return {
        "project_id": project_id,
        "searched_project_ids": search_pids,
        "intro_count": len(intro_rows),
        "candidate_count": len(candidates),
        "strong_count": strong_count,
        "review_count": review_count,
        "unmatched_count": len(intro_rows) - strong_count - review_count,
        "strong_threshold": strong_threshold,
        "min_score": min_score,
        "matches": results,
    }


def upsert_source_link(
    conn,
    child_chunk_id: str,
    parent_chunk_id: str,
    offset_frames: int = 0,
    speed_ratio: float = 1.0,
    derive_mode: str = "slice_video",
    audio_mode: str = "keep_child",
    match_score: float = 0.0,
) -> Dict[str, Any]:
    if child_chunk_id == parent_chunk_id:
        raise ValueError("A chunk cannot link to itself as its own parent.")

    child = db.row_to_dict(conn.execute("SELECT id, project_id FROM chunks WHERE id = ?", (child_chunk_id,)).fetchone())
    parent = db.row_to_dict(conn.execute("SELECT id, project_id, original_frame_count FROM chunks WHERE id = ?", (parent_chunk_id,)).fetchone())
    if not child:
        raise KeyError(f"Child chunk not found: {child_chunk_id}")
    if not parent:
        raise KeyError(f"Parent chunk not found: {parent_chunk_id}")

    off = max(0, min(int(offset_frames), max(0, int(parent["original_frame_count"]) - 1)))
    spd = max(0.25, min(4.0, float(speed_ratio)))
    now = db.utc_now()

    existing = conn.execute(
        "SELECT id, parent_chunk_id, offset_frames, speed_ratio, derive_mode, audio_mode, source_parent_take_id FROM chunk_source_links WHERE child_chunk_id = ?",
        (child_chunk_id,),
    ).fetchone()
    if existing:
        # Preserve source_parent_take_id only if exact slice parameters didn't change
        same_params = (
            existing["parent_chunk_id"] == parent_chunk_id
            and int(existing["offset_frames"]) == off
            and abs(float(existing["speed_ratio"]) - spd) < 1e-4
            and existing["derive_mode"] == derive_mode
            and existing["audio_mode"] == audio_mode
        )
        kept_take_id = existing["source_parent_take_id"] if same_params else None
        conn.execute(
            """
            UPDATE chunk_source_links
            SET parent_chunk_id = ?, parent_project_id = ?, offset_frames = ?, speed_ratio = ?,
                derive_mode = ?, audio_mode = ?, match_score = ?, source_parent_take_id = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                parent_chunk_id,
                parent["project_id"],
                off,
                spd,
                derive_mode,
                audio_mode,
                float(match_score),
                kept_take_id,
                now,
                existing["id"],
            ),
        )
        lid = existing["id"]
    else:
        lid = db.new_id("slnk")
        conn.execute(
            """
            INSERT INTO chunk_source_links (
                id, child_chunk_id, child_project_id, parent_chunk_id, parent_project_id,
                offset_frames, speed_ratio, derive_mode, audio_mode, match_score,
                source_parent_take_id, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
            """,
            (
                lid,
                child_chunk_id,
                child["project_id"],
                parent_chunk_id,
                parent["project_id"],
                off,
                spd,
                derive_mode,
                audio_mode,
                float(match_score),
                now,
                now,
            ),
        )
    return dict(conn.execute("SELECT * FROM chunk_source_links WHERE id = ?", (lid,)).fetchone())


def derive_child_from_parent(child_chunk_id: str) -> Dict[str, Any]:
    """
    Execute the linked derivation for a child chunk:
      - `slice_video`: FFmpeg slice from Parent's active rendered `video_take` at `offset_frames`
        with optional `speed_ratio`, muxing child's own 1:1 master audio (`audio_mode='keep_child'`).
        Preserves any existing child video_takes in version history (is_active=0).
      - `look_ref_rerender`: Extract the rendered frame at `offset_frames` from Parent's active
        rendered clip (or fallback to Parent's active stylized keyframe), save as active
        `keyframe_take`, and sync character forms + `look_ref_chunk_id`.
    """
    with db.db_conn() as conn:
        seg_count = conn.execute(
            "SELECT COUNT(*) AS n FROM chunk_source_segments WHERE child_chunk_id = ?",
            (child_chunk_id,),
        ).fetchone()
    if seg_count and int(seg_count["n"]) > 0:
        return derive_child_from_segments(child_chunk_id)

    with db.db_conn() as conn:
        link = db.row_to_dict(
            conn.execute("SELECT * FROM chunk_source_links WHERE child_chunk_id = ?", (child_chunk_id,)).fetchone()
        )
        if not link:
            raise ValueError("This chunk is not linked to a parent source chunk.")

        child = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (child_chunk_id,)).fetchone())
        parent = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (link["parent_chunk_id"],)).fetchone())
        if not child or not parent:
            raise KeyError("Linked child or parent chunk no longer exists.")

        child_proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (child["project_id"],)).fetchone())
        parent_proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (parent["project_id"],)).fetchone())

        parent_vid = db.row_to_dict(
            conn.execute(
                "SELECT * FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                (parent["id"],),
            ).fetchone()
        )
        parent_kf = db.row_to_dict(
            conn.execute(
                "SELECT * FROM keyframe_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                (parent["id"],),
            ).fetchone()
        )

    child_work = Path(child_proj["work_dir"])
    offset_frames = max(0, int(link["offset_frames"] or 0))
    speed_ratio = max(0.25, min(4.0, float(link["speed_ratio"] or 1.0)))
    derive_mode = str(link["derive_mode"] or "slice_video")
    audio_mode = str(link["audio_mode"] or "keep_child")
    now = db.utc_now()

    if derive_mode == "slice_video":
        if not parent_vid or not Path(parent_vid["file_path"]).is_file():
            raise ValueError(
                f"Parent chunk #{int(parent['chunk_index']):04d} ({parent_proj['name']}) has no active rendered video take yet."
            )

        parent_mp4 = Path(parent_vid["file_path"])
        parent_fps = float(parent_proj.get("effective_fps") or child_proj.get("effective_fps") or 16.0)
        child_fps = float(child_proj.get("effective_fps") or 16.0)
        target_w = int(child_proj.get("width") or 960)
        target_h = int(child_proj.get("height") or 720)
        target_frames = max(1, int(child["original_frame_count"]))

        start_sec = max(0.0, float(offset_frames) / max(parent_fps, 1.0))
        parent_window_sec = max(0.2, (target_frames * speed_ratio) / max(parent_fps, 1.0) + 0.25)

        with db.db_conn() as conn:
            mv = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS mv FROM video_takes WHERE chunk_id = ?",
                (child_chunk_id,),
            ).fetchone()
            next_ver = int(mv["mv"] or 0) + 1

        videos_dir = child_work / "videos"
        videos_dir.mkdir(parents=True, exist_ok=True)
        dst_mp4 = videos_dir / f"chunk_{int(child['chunk_index']):04d}_v{next_ver:02d}_derived_slice.mp4"
        tmp_mp4 = dst_mp4.with_suffix(".tmp.mp4")

        vf_parts: List[str] = []
        if abs(speed_ratio - 1.0) > 1e-3:
            vf_parts.append(f"setpts=PTS/{speed_ratio:.6f}")
        vf_parts.append(f"fps={child_fps:.6f}")
        vf_parts.append(f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease")
        vf_parts.append(f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2")
        vf = ",".join(vf_parts)

        ffmpeg = media.find_ffmpeg()
        child_av_raw = child.get("source_clip_av_path") or child.get("source_clip_raw_path")
        child_av = Path(child_av_raw) if child_av_raw else None
        use_child_audio = bool(
            audio_mode == "keep_child" and child_av and child_av.is_file() and media.has_audio_stream(child_av)
        )
        use_parent_audio = bool(
            audio_mode == "use_parent" and media.has_audio_stream(parent_mp4)
        )

        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start_sec:.4f}",
            "-t", f"{parent_window_sec:.4f}",
            "-i", str(parent_mp4),
        ]
        if use_child_audio:
            cmd.extend(["-i", str(child_av)])
            cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])
        elif use_parent_audio:
            cmd.extend(["-map", "0:v:0", "-map", "0:a:0"])
        else:
            cmd.extend(["-map", "0:v:0"])

        cmd.extend([
            "-vf", vf,
            "-frames:v", str(target_frames),
            "-c:v", "libx264", "-preset", "fast", "-crf", "16",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        ])
        if use_child_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
        elif use_parent_audio:
            if abs(speed_ratio - 1.0) > 1e-3 and 0.5 <= speed_ratio <= 2.0:
                cmd.extend(["-af", f"atempo={speed_ratio:.4f}"])
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
        else:
            cmd.append("-an")
        cmd.append(str(tmp_mp4))

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            tmp_mp4.unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg slice derivation failed: {proc.stderr}")
        tmp_mp4.replace(dst_mp4)

        take_id = db.new_id("vid")
        params = {
            "derived_from_parent": True,
            "parent_chunk_id": parent["id"],
            "parent_project_id": parent["project_id"],
            "parent_chunk_index": int(parent["chunk_index"]),
            "parent_video_take_id": parent_vid["id"],
            "offset_frames": offset_frames,
            "speed_ratio": speed_ratio,
            "audio_mode": audio_mode,
        }
        with db.db_conn() as conn:
            conn.execute("UPDATE video_takes SET is_active = 0 WHERE chunk_id = ?", (child_chunk_id,))
            conn.execute(
                """
                INSERT INTO video_takes (
                    id, chunk_id, version, model_id, file_path, keyframe_take_id,
                    prompt_used, neg_prompt_used, params_json, is_favorite, is_active, created_at
                ) VALUES (?, ?, ?, 'derived_slice', ?, NULL, ?, '', ?, 0, 1, ?)
                """,
                (
                    take_id,
                    child_chunk_id,
                    next_ver,
                    str(dst_mp4),
                    f"Sliced from Parent #{int(parent['chunk_index']):04d} @ f{offset_frames} ({speed_ratio:.2g}x)",
                    json.dumps(params),
                    now,
                ),
            )
            conn.execute("UPDATE chunks SET continuity_stale = 0 WHERE id = ?", (child_chunk_id,))
            conn.execute(
                "UPDATE chunk_source_links SET source_parent_take_id = ?, updated_at = ? WHERE child_chunk_id = ?",
                (parent_vid["id"], now, child_chunk_id),
            )

        return {
            "mode": "slice_video",
            "child_chunk_id": child_chunk_id,
            "video_take_id": take_id,
            "file_path": str(dst_mp4),
            "version": next_ver,
            "parent_take_id": parent_vid["id"],
        }

    # Mode: look_ref_rerender (extract rendered frame from Parent -> active stylized keyframe + look ref)
    kf_dir = child_work / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    with db.db_conn() as conn:
        mv = conn.execute(
            "SELECT COALESCE(MAX(version), 0) AS mv FROM keyframe_takes WHERE chunk_id = ?",
            (child_chunk_id,),
        ).fetchone()
        next_ver = int(mv["mv"] or 0) + 1

    dst_kf = kf_dir / f"chunk_{int(child['chunk_index']):04d}_v{next_ver:02d}_parent_look.png"
    synced_ref_id: Optional[str] = None

    if parent_vid and Path(parent_vid["file_path"]).is_file():
        media.extract_clip_reference_frame(
            Path(parent_vid["file_path"]),
            dst_kf,
            frame_mode="custom",
            frame_offset=offset_frames,
        )
        synced_ref_id = parent_vid["id"]
    elif parent_kf and Path(parent_kf["file_path"]).is_file():
        shutil.copy2(Path(parent_kf["file_path"]), dst_kf)
        synced_ref_id = parent_kf["id"]
    else:
        raise ValueError(
            f"Parent chunk #{int(parent['chunk_index']):04d} has neither a rendered clip nor a stylized keyframe yet."
        )

    kf_take_id = db.new_id("kf")
    kf_params = {
        "derived_from_parent": True,
        "parent_chunk_id": parent["id"],
        "parent_chunk_index": int(parent["chunk_index"]),
        "offset_frames": offset_frames,
    }
    with db.db_conn() as conn:
        conn.execute("UPDATE keyframe_takes SET is_active = 0 WHERE chunk_id = ?", (child_chunk_id,))
        conn.execute(
            """
            INSERT INTO keyframe_takes (
                id, chunk_id, version, model_id, file_path, prompt_used, neg_prompt_used,
                params_json, sheet_ids_json, source_type, is_favorite, is_active, created_at
            ) VALUES (?, ?, ?, 'derived_parent_look', ?, ?, '', ?, '[]', 'derived_from_parent', 0, 1, ?)
            """,
            (
                kf_take_id,
                child_chunk_id,
                next_ver,
                str(dst_kf),
                f"Look-ref keyframe pulled from Parent #{int(parent['chunk_index']):04d} @ f{offset_frames}",
                json.dumps(kf_params),
                now,
            ),
        )
        # Copy parent character forms if child has none assigned yet
        child_has_forms = conn.execute(
            "SELECT 1 FROM chunk_character_forms WHERE chunk_id = ? LIMIT 1", (child_chunk_id,)
        ).fetchone()
        if not child_has_forms:
            p_forms = conn.execute(
                "SELECT form_id, slot FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                (parent["id"],),
            ).fetchall()
            for pf in p_forms:
                conn.execute(
                    "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                    (child_chunk_id, pf["form_id"], pf["slot"]),
                )
        if parent["project_id"] == child["project_id"]:
            conn.execute(
                "UPDATE chunks SET look_ref_chunk_id = ?, look_ref_frame_mode = 'custom', look_ref_frame_offset = ? WHERE id = ?",
                (parent["id"], offset_frames, child_chunk_id),
            )
        conn.execute(
            "UPDATE chunk_source_links SET source_parent_take_id = ?, updated_at = ? WHERE child_chunk_id = ?",
            (synced_ref_id, now, child_chunk_id),
        )

    return {
        "mode": "look_ref_rerender",
        "child_chunk_id": child_chunk_id,
        "keyframe_take_id": kf_take_id,
        "file_path": str(dst_kf),
        "version": next_ver,
        "parent_take_id": synced_ref_id,
    }


def sync_all_ready_links(project_id: str, only_stale_or_unsynced: bool = True) -> Dict[str, Any]:
    """
    Derive all linked chunks in `project_id` whose Parent has a ready render/keyframe.
    """
    with db.db_conn() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT l.*,
                       (SELECT vt.id FROM video_takes vt WHERE vt.chunk_id = l.parent_chunk_id AND vt.is_active = 1 ORDER BY vt.version DESC LIMIT 1) AS parent_active_take_id,
                       (SELECT kt.id FROM keyframe_takes kt WHERE kt.chunk_id = l.parent_chunk_id AND kt.is_active = 1 ORDER BY kt.version DESC LIMIT 1) AS parent_active_kf_id
                FROM chunk_source_links l
                JOIN chunks c ON c.id = l.child_chunk_id
                WHERE l.child_project_id = ?
                ORDER BY c.chunk_index ASC
                """,
                (project_id,),
            ).fetchall()
        ]

    synced: List[Dict[str, Any]] = []
    skipped_waiting = 0
    skipped_already_synced = 0
    errors: List[Dict[str, str]] = []

    for r in rows:
        active_vt = r.get("parent_active_take_id")
        active_kf = r.get("parent_active_kf_id")
        mode = r.get("derive_mode") or "slice_video"
        target_ref = active_vt if mode == "slice_video" else (active_vt or active_kf)

        if not target_ref:
            skipped_waiting += 1
            continue
        if only_stale_or_unsynced and r.get("source_parent_take_id") == target_ref:
            skipped_already_synced += 1
            continue

        try:
            res = derive_child_from_parent(r["child_chunk_id"])
            synced.append(res)
        except Exception as exc:
            errors.append({"child_chunk_id": r["child_chunk_id"], "error": str(exc)})

    # Also sync all multi-parent chunk_source_segments children in this project
    with db.db_conn() as conn:
        seg_children = [
            r["child_chunk_id"]
            for r in conn.execute(
                """
                SELECT DISTINCT s.child_chunk_id
                FROM chunk_source_segments s
                JOIN chunks c ON c.id = s.child_chunk_id
                WHERE s.child_project_id = ?
                ORDER BY c.chunk_index ASC
                """,
                (project_id,),
            ).fetchall()
        ]
        for cid in seg_children:
            s_rows = [
                dict(sr)
                for sr in conn.execute(
                    """
                    SELECT s.*,
                           (SELECT vt.id FROM video_takes vt WHERE vt.chunk_id = s.parent_chunk_id AND vt.is_active = 1 ORDER BY vt.version DESC LIMIT 1) AS parent_active_take_id
                    FROM chunk_source_segments s
                    WHERE s.child_chunk_id = ?
                    ORDER BY s.segment_order ASC
                    """,
                    (cid,),
                ).fetchall()
            ]
            if not s_rows:
                continue
            if any(not sr.get("parent_active_take_id") for sr in s_rows):
                skipped_waiting += 1
                continue
            if only_stale_or_unsynced and all(sr.get("source_parent_take_id") == sr.get("parent_active_take_id") for sr in s_rows):
                skipped_already_synced += 1
                continue
            try:
                res = derive_child_from_segments(cid)
                synced.append(res)
            except Exception as exc:
                errors.append({"child_chunk_id": cid, "error": str(exc)})

    return {
        "project_id": project_id,
        "total_links": len(rows) + len(seg_children),
        "synced_count": len(synced),
        "skipped_waiting_parent": skipped_waiting,
        "skipped_already_synced": skipped_already_synced,
        "errors": errors,
        "synced": synced,
    }


def upsert_source_segments(child_chunk_id: str, segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Persist ordered multi-parent source segments for a child chunk (replacing any previous segments).
    Removes single-parent `chunk_source_links` row if present so there is one canonical source of truth.
    """
    now = db.utc_now()
    with db.db_conn() as conn:
        child = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (child_chunk_id,)).fetchone())
        if not child:
            raise KeyError("Child chunk not found")
        child_pid = child["project_id"]
        conn.execute("DELETE FROM chunk_source_segments WHERE child_chunk_id = ?", (child_chunk_id,))
        conn.execute("DELETE FROM chunk_source_links WHERE child_chunk_id = ?", (child_chunk_id,))
        saved: List[Dict[str, Any]] = []
        for idx, seg in enumerate(segments):
            parent_cid = str(seg["parent_chunk_id"])
            parent_row = db.row_to_dict(conn.execute("SELECT id, project_id FROM chunks WHERE id = ?", (parent_cid,)).fetchone())
            if not parent_row:
                raise KeyError(f"Parent chunk {parent_cid} not found")
            sid = db.new_id("sseg")
            t_type = str(seg.get("transition_type") or "cut").strip().lower()
            if t_type not in ("cut", "crossfade"):
                t_type = "cut"
            t_frames = max(0, min(24, int(seg.get("transition_frames") or 0))) if t_type == "crossfade" else 0
            conn.execute(
                """
                INSERT INTO chunk_source_segments (
                    id, child_chunk_id, child_project_id, segment_order,
                    child_start_frame, child_end_frame,
                    parent_chunk_id, parent_project_id, parent_offset_frames,
                    speed_ratio, transition_type, transition_frames,
                    match_score, source_parent_take_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    sid,
                    child_chunk_id,
                    child_pid,
                    idx,
                    max(0, int(seg.get("child_start_frame") or 0)),
                    max(0, int(seg.get("child_end_frame") or 0)),
                    parent_cid,
                    parent_row["project_id"],
                    max(0, int(seg.get("parent_offset_frames") or 0)),
                    max(0.25, min(4.0, float(seg.get("speed_ratio") or 1.0))),
                    t_type,
                    t_frames,
                    float(seg.get("match_score") or 0.95),
                    now,
                    now,
                ),
            )
            saved.append(dict(conn.execute("SELECT * FROM chunk_source_segments WHERE id = ?", (sid,)).fetchone()))
    return saved


def derive_child_from_segments(child_chunk_id: str) -> Dict[str, Any]:
    """
    Stitch a multi-parent child chunk from its ordered `chunk_source_segments`, supporting
    per-segment speed_ratio and smooth float32 RGB crossfade transitions between segments,
    muxed with the child's exact original audio.
    """
    with db.db_conn() as conn:
        child = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (child_chunk_id,)).fetchone())
        if not child:
            raise KeyError("Child chunk not found")
        child_proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (child["project_id"],)).fetchone())
        seg_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT s.*, p.chunk_index AS parent_chunk_index,
                       (SELECT vt.id FROM video_takes vt WHERE vt.chunk_id = s.parent_chunk_id AND vt.is_active = 1 ORDER BY vt.version DESC LIMIT 1) AS parent_active_take_id,
                       (SELECT vt.file_path FROM video_takes vt WHERE vt.chunk_id = s.parent_chunk_id AND vt.is_active = 1 ORDER BY vt.version DESC LIMIT 1) AS parent_active_file_path
                FROM chunk_source_segments s
                JOIN chunks p ON p.id = s.parent_chunk_id
                WHERE s.child_chunk_id = ?
                ORDER BY s.segment_order ASC
                """,
                (child_chunk_id,),
            ).fetchall()
        ]
        if not seg_rows:
            raise ValueError("No multi-parent segments configured for this chunk.")
        for sr in seg_rows:
            if not sr.get("parent_active_take_id") or not sr.get("parent_active_file_path") or not Path(sr["parent_active_file_path"]).is_file():
                raise ValueError(
                    f"Parent chunk #{int(sr['parent_chunk_index']):04d} has no active rendered video take yet."
                )

    target_w = int(child_proj.get("width") or 960)
    target_h = int(child_proj.get("height") or 720)
    child_fps = float(child_proj.get("effective_fps") or 16.0)
    target_frames = max(1, int(child["original_frame_count"]))

    stitched: List[np.ndarray] = []
    seg_meta_log: List[Dict[str, Any]] = []
    parent_cache: Dict[str, List[np.ndarray]] = {}

    def _get_parent_frames(fp: str) -> List[np.ndarray]:
        if fp not in parent_cache:
            parent_cache[fp] = media.extract_frames_rgb(Path(fp))
        return parent_cache[fp]

    for idx, sr in enumerate(seg_rows):
        pframes = _get_parent_frames(sr["parent_active_file_path"])
        n_p = len(pframes)
        if n_p == 0:
            raise ValueError(f"Parent chunk #{int(sr['parent_chunk_index']):04d} decoded 0 frames.")
        c_start = max(0, int(sr["child_start_frame"]))
        c_end = max(c_start, int(sr["child_end_frame"]))
        seg_len = c_end - c_start + 1
        p_off = max(0, int(sr["parent_offset_frames"]))
        spd = max(0.25, min(4.0, float(sr.get("speed_ratio") or 1.0)))

        def _sample_parent(k: int) -> np.ndarray:
            pf_idx = min(n_p - 1, max(0, int(round(p_off + k * spd))))
            fr = pframes[pf_idx]
            if fr.shape[1] != target_w or fr.shape[0] != target_h:
                fr = cv2.resize(fr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
            return fr

        seg_frames = [_sample_parent(k) for k in range(seg_len)]

        t_type = str(sr.get("transition_type") or "cut").lower()
        t_f = max(0, min(int(sr.get("transition_frames") or 0), len(stitched), len(seg_frames)))
        if idx > 0 and t_type == "crossfade" and t_f > 0:
            prev_sr = seg_rows[idx - 1]
            prev_pframes = _get_parent_frames(prev_sr["parent_active_file_path"])
            prev_off = max(0, int(prev_sr["parent_offset_frames"]))
            prev_len = max(1, int(prev_sr["child_end_frame"]) - int(prev_sr["child_start_frame"]) + 1)
            prev_spd = max(0.25, min(4.0, float(prev_sr.get("speed_ratio") or 1.0)))
            for j in range(t_f):
                alpha = float(j + 1) / float(t_f + 1)
                prev_idx = min(len(prev_pframes) - 1, max(0, int(round(prev_off + (prev_len + j) * prev_spd))))
                pf = prev_pframes[prev_idx]
                if pf.shape[1] != target_w or pf.shape[0] != target_h:
                    pf = cv2.resize(pf, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                blended = np.clip(
                    pf.astype(np.float32) * (1.0 - alpha) + seg_frames[j].astype(np.float32) * alpha,
                    0,
                    255,
                ).astype(np.uint8)
                seg_frames[j] = blended

        stitched.extend(seg_frames)
        seg_meta_log.append(
            {
                "segment_order": idx,
                "parent_chunk_index": int(sr["parent_chunk_index"]),
                "parent_take_id": sr["parent_active_take_id"],
                "child_frames": f"{c_start}-{c_end}",
                "parent_offset": p_off,
                "transition": f"{t_type}({t_f}f)" if t_f > 0 else "cut",
            }
        )

    if len(stitched) > target_frames:
        stitched = stitched[:target_frames]
    while len(stitched) < target_frames and stitched:
        stitched.append(stitched[-1])

    child_work = Path(child_proj["work_dir"])
    with db.db_conn() as conn:
        mv = conn.execute(
            "SELECT COALESCE(MAX(version), 0) AS mv FROM video_takes WHERE chunk_id = ?",
            (child_chunk_id,),
        ).fetchone()
        next_ver = int(mv["mv"] or 0) + 1

    out_dir = child_work / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / f"chunk_{int(child['chunk_index']):04d}_v{next_ver:02d}_derived_slice.mp4"
    tmp_raw = out_mp4.with_suffix(".raw.tmp.mp4")

    ff_bin = media.find_ffmpeg()
    proc = subprocess.Popen(
        [
            ff_bin, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{target_w}x{target_h}", "-r", f"{child_fps:.4f}",
            "-i", "-",
            "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-an",
            str(tmp_raw),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    for fr in stitched:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    if proc.wait() != 0 or not tmp_raw.is_file():
        tmp_raw.unlink(missing_ok=True)
        raise RuntimeError("FFmpeg rawvideo stitch failed for multi-parent segments")

    av_src = child.get("source_clip_av_path")
    if av_src and Path(av_src).is_file():
        tmp_mux = out_mp4.with_suffix(".mux.tmp.mp4")
        subprocess.run(
            [
                ff_bin, "-y",
                "-i", str(tmp_raw),
                "-i", str(av_src),
                "-map", "0:v:0", "-map", "1:a:0?",
                "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                "-shortest",
                str(tmp_mux),
            ],
            check=True,
            capture_output=True,
        )
        tmp_mux.replace(out_mp4)
        tmp_raw.unlink(missing_ok=True)
    else:
        tmp_raw.replace(out_mp4)

    now = db.utc_now()
    new_take_id = db.new_id("vid")
    with db.db_conn() as conn:
        conn.execute("UPDATE video_takes SET is_active = 0 WHERE chunk_id = ?", (child_chunk_id,))
        conn.execute(
            """
            INSERT INTO video_takes (
                id, chunk_id, version, model_id, file_path, keyframe_take_id,
                prompt_used, neg_prompt_used, params_json, is_favorite, is_active, created_at
            ) VALUES (?, ?, ?, 'derived_slice', ?, NULL, '', '', ?, 0, 1, ?)
            """,
            (
                new_take_id,
                child_chunk_id,
                next_ver,
                str(out_mp4),
                json.dumps({"multi_parent_segments": seg_meta_log, "frame_count": len(stitched), "fps": child_fps}),
                now,
            ),
        )
        for sr in seg_rows:
            conn.execute(
                "UPDATE chunk_source_segments SET source_parent_take_id = ?, updated_at = ? WHERE id = ?",
                (sr["parent_active_take_id"], now, sr["id"]),
            )
    return {
        "child_chunk_id": child_chunk_id,
        "video_take_id": new_take_id,
        "version": next_ver,
        "file_path": str(out_mp4),
        "segments": seg_meta_log,
    }


def scan_cross_episode_intro_upgrades(
    series_name: str,
    new_project_id: str,
    master_project_id: Optional[str] = None,
    intro_max_sec: float = 95.0,
    min_score: float = 0.88,
) -> Dict[str, Any]:
    """
    Living Master Intro Cross-Episode Upgrade Scanner:
    Scans `new_project_id`'s non-intro body chunks strictly against the remaining unlinked,
    non-`intro_unique` placeholder intro chunks in the Series Master Intro project.
    Already-sliced intro chunks and `intro_unique=1` chunks are skipped completely (`O(1)` when 0 remain).
    Creates `master_intro_upgrade` items in `director_inbox` for high-confidence (>= 0.88) matches.
    """
    with db.db_conn() as conn:
        new_proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (new_project_id,)).fetchone())
        if not new_proj:
            raise ValueError("New episode project not found")
        if not master_project_id:
            mi_row = conn.execute(
                """
                SELECT source_project_id FROM master_intros
                WHERE series_name = ? AND source_project_id IS NOT NULL
                ORDER BY created_at DESC LIMIT 1
                """,
                (series_name,),
            ).fetchone()
            if mi_row and mi_row["source_project_id"]:
                master_project_id = mi_row["source_project_id"]
            else:
                ep1 = conn.execute(
                    "SELECT id FROM projects WHERE series_name = ? AND id != ? ORDER BY episode_num ASC, created_at ASC LIMIT 1",
                    (series_name, new_project_id),
                ).fetchone()
                master_project_id = ep1["id"] if ep1 else None

        if not master_project_id or master_project_id == new_project_id:
            return {"eligible_placeholders": 0, "proposals_created": 0, "skipped_reason": "No distinct master intro project"}

        placeholders = [
            dict(r)
            for r in conn.execute(
                """
                SELECT c.*
                FROM chunks c
                WHERE c.project_id = ?
                  AND c.start_sec < ?
                  AND COALESCE(c.intro_unique, 0) = 0
                  AND c.id NOT IN (SELECT child_chunk_id FROM chunk_source_links WHERE child_project_id = ?)
                  AND c.id NOT IN (SELECT child_chunk_id FROM chunk_source_segments WHERE child_project_id = ?)
                  AND NOT EXISTS (
                      SELECT 1 FROM video_takes vt
                      WHERE vt.chunk_id = c.id AND vt.is_active = 1 AND vt.model_id = 'derived_slice'
                  )
                ORDER BY c.chunk_index ASC
                """,
                (master_project_id, intro_max_sec, master_project_id, master_project_id),
            ).fetchall()
        ]
        if not placeholders:
            return {
                "master_project_id": master_project_id,
                "new_project_id": new_project_id,
                "eligible_placeholders": 0,
                "proposals_created": 0,
                "skipped_zero_placeholders": True,
            }

        body_chunks = [
            dict(r)
            for r in conn.execute(
                """
                SELECT c.*
                FROM chunks c
                WHERE c.project_id = ?
                  AND c.start_sec >= ?
                  AND COALESCE(c.processing_policy, 'render') = 'render'
                ORDER BY c.chunk_index ASC
                """,
                (new_project_id, intro_max_sec),
            ).fetchall()
        ]

    body_sigs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for bc in body_chunks:
        cp = Path(bc.get("source_clip_raw_path") or bc.get("source_clip_av_path") or "")
        if not cp.is_file():
            continue
        sig = extract_clip_signature(cp, step=3)
        if sig and sig.get("count", 0) > 0:
            body_sigs.append((bc, sig))

    proposals_created: List[Dict[str, Any]] = []
    now = db.utc_now()
    for ph in placeholders:
        ph_path = Path(ph.get("source_clip_raw_path") or ph.get("source_clip_av_path") or "")
        if not ph_path.is_file():
            continue
        ph_sig = extract_clip_signature(ph_path, step=2)
        if not ph_sig or ph_sig.get("count", 0) == 0:
            continue

        best_score = 0.0
        best_match: Optional[Dict[str, Any]] = None
        for bc, bsig in body_sigs:
            sc, off_f, spd = _score_fine_alignment(ph_sig, bsig)
            if sc > best_score:
                best_score = sc
                best_match = {
                    "parent_chunk": bc,
                    "offset_frames": int(off_f),
                    "speed_ratio": round(float(spd), 3),
                    "match_score": round(float(sc), 4),
                }

        if not best_match or best_match["match_score"] < min_score:
            continue

        p_chunk = best_match["parent_chunk"]
        with db.db_conn() as conn:
            dup = conn.execute(
                """
                SELECT id FROM director_inbox
                WHERE chunk_id = ? AND category = 'master_intro_upgrade'
                  AND payload_json LIKE ?
                LIMIT 1
                """,
                (ph["id"], f'%{p_chunk["id"]}%'),
            ).fetchone()
            if dup:
                continue

            item_id = db.new_id("dinb")
            payload = {
                "master_project_id": master_project_id,
                "intro_chunk_id": ph["id"],
                "intro_chunk_index": int(ph["chunk_index"]),
                "parent_project_id": new_project_id,
                "parent_project_name": new_proj.get("name") or new_project_id,
                "parent_chunk_id": p_chunk["id"],
                "parent_chunk_index": int(p_chunk["chunk_index"]),
                "offset_frames": best_match["offset_frames"],
                "speed_ratio": best_match["speed_ratio"],
                "match_score": best_match["match_score"],
            }
            options = [
                {"id": "accept_upgrade", "label": "Accept & Upgrade Master Intro"},
                {"id": "reject_keep_placeholder", "label": "Reject (Keep Placeholder)"},
                {"id": "mark_unique_to_intro", "label": "Mark Unique to Intro (Never Scan Again)"},
            ]
            conn.execute(
                """
                INSERT INTO director_inbox (
                    id, project_id, series_name, chunk_id, category, severity, status,
                    headline, what_needed, what_happens_next, thumbs_json, options_json,
                    payload_json, created_at
                ) VALUES (?, ?, ?, ?, 'master_intro_upgrade', 'action_needed', 'open', ?, ?, ?, '[]', ?, ?, ?)
                """,
                (
                    item_id,
                    master_project_id,
                    series_name,
                    ph["id"],
                    f"Intro Upgrade Found: Intro #{int(ph['chunk_index']):04d} ← {new_proj.get('name')} #{int(p_chunk['chunk_index']):04d} ({best_match['match_score']:.0%})",
                    f"Episode '{new_proj.get('name')}' chunk #{int(p_chunk['chunk_index']):04d} (frame {best_match['offset_frames']}) matches Master Intro placeholder #{int(ph['chunk_index']):04d}.",
                    "Accepting links the Master Intro chunk to this episode's true render and replaces the standalone placeholder automatically.",
                    json.dumps(options),
                    json.dumps(payload),
                    now,
                ),
            )
            proposals_created.append({"inbox_id": item_id, **payload})

    return {
        "master_project_id": master_project_id,
        "new_project_id": new_project_id,
        "eligible_placeholders": len(placeholders),
        "body_chunks_scanned": len(body_sigs),
        "proposals_created": len(proposals_created),
        "proposals": proposals_created,
    }
