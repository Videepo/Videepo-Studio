"""
Unified Drift Evaluator, Stage-Calibrated Quality Gates, and Decision-Model Triage (Phase 2).

Computes deterministic visual quality signals on keyframes and rendered video clips:
- Anchor / Clip Edge Alignment (`edge_score`)
- Lab Color Palette Consistency (`palette_score`)
- Temporal Flicker / Brightness Jump Excess (`flicker_score`)
- Silhouette Warping / Optical Flow Residual Spike (`warp_score`)

Classifies failures into actionable patterns (`anchor_drift`, `silhouette_warping`,
`temporal_flicker`, `vfx_chroma_shift`, `scale_hijack`) and persists clickable
`drift_markers` for the NLE timeline and bounded auto-retry loops.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import db, media


# Stage-calibrated drift thresholds (V7/V16 concept: tight on anchors, looser on mid-beats)
STAGE_THRESHOLDS: Dict[str, Dict[str, float]] = {
    "anchor": {"max_drift": 0.45, "min_edge": 0.50, "max_flicker": 1.0, "max_warp": 1.0},
    "beat": {"max_drift": 0.58, "min_edge": 0.35, "max_flicker": 1.0, "max_warp": 1.0},
    "clip": {"max_drift": 0.48, "min_edge": 0.30, "max_flicker": 0.32, "max_warp": 0.38},
}


def compute_lab_palette_similarity(img_a_bgr: np.ndarray, img_b_bgr: np.ndarray) -> float:
    """Return 0.0..1.0 Lab 3D histogram correlation between two BGR images."""
    try:
        if img_a_bgr is None or img_b_bgr is None:
            return 0.5
        a_s = cv2.resize(img_a_bgr, (256, 192), interpolation=cv2.INTER_AREA)
        b_s = cv2.resize(img_b_bgr, (256, 192), interpolation=cv2.INTER_AREA)
        la = cv2.cvtColor(a_s, cv2.COLOR_BGR2LAB)
        lb = cv2.cvtColor(b_s, cv2.COLOR_BGR2LAB)
        ha = cv2.calcHist([la], [0, 1, 2], None, [8, 12, 12], [0, 256, 0, 256, 0, 256])
        hb = cv2.calcHist([lb], [0, 1, 2], None, [8, 12, 12], [0, 256, 0, 256, 0, 256])
        cv2.normalize(ha, ha, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(hb, hb, 0, 1, cv2.NORM_MINMAX)
        corr = float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))
        return round(float(np.clip((corr + 1.0) * 0.5, 0.0, 1.0)), 4)
    except Exception:
        return 0.5


def _edge_score_bgr(src_bgr: np.ndarray, gen_bgr: np.ndarray) -> float:
    """Fast in-memory edge correlation matching media.compute_edge_alignment_score."""
    try:
        h, w = 240, 320
        sg = cv2.cvtColor(cv2.resize(src_bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        gg = cv2.cvtColor(cv2.resize(gen_bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        se = cv2.Canny(cv2.GaussianBlur(sg, (3, 3), 0), 40, 120).astype(np.float32)
        ge = cv2.Canny(cv2.GaussianBlur(gg, (3, 3), 0), 40, 120).astype(np.float32)
        # Soften slightly (3px tolerance for live-action material detail)
        se = cv2.GaussianBlur(se, (5, 5), 1.2)
        ge = cv2.GaussianBlur(ge, (5, 5), 1.2)
        num = float(np.sum(se * ge))
        den = float(np.sqrt(np.sum(se * se) * np.sum(ge * ge)) + 1e-6)
        return round(float(np.clip(num / den, 0.0, 1.0)), 4)
    except Exception:
        return 0.5


def evaluate_keyframe_drift(
    src_path: Path,
    dst_path: Path,
    stage: str = "anchor",
) -> Dict[str, Any]:
    """Evaluate a single keyframe or intermediate beat against its source frame."""
    edge_score = float(media.compute_edge_alignment_score(src_path, dst_path))
    im_s = cv2.imread(str(src_path))
    im_d = cv2.imread(str(dst_path))
    palette_score = compute_lab_palette_similarity(im_s, im_d)

    # Composite drift (0.0 = perfect lock, 1.0 = total drift)
    drift_score = round(float(np.clip((1.0 - edge_score) * 0.72 + (1.0 - palette_score) * 0.28, 0.0, 1.0)), 4)
    th = STAGE_THRESHOLDS.get(stage, STAGE_THRESHOLDS["anchor"])
    passed = (edge_score >= th["min_edge"]) and (drift_score <= th["max_drift"])
    return {
        "stage": stage,
        "edge_score": round(edge_score, 4),
        "palette_score": round(palette_score, 4),
        "flicker_score": 0.0,
        "warp_score": 0.0,
        "drift_score": drift_score,
        "worst_frame_idx": 0,
        "passed": passed,
        "thresholds": th,
    }


def evaluate_video_clip_drift(
    src_mp4: Path,
    gen_mp4: Path,
    stage: str = "clip",
    sample_frames: int = 16,
) -> Dict[str, Any]:
    """
    Evaluate temporal flicker, silhouette warping, edge alignment, and Lab palette
    consistency across a rendered video clip vs. its source clip.
    """
    cap_s = cv2.VideoCapture(str(src_mp4))
    cap_g = cv2.VideoCapture(str(gen_mp4))
    n_s = int(cap_s.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    n_g = int(cap_g.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap_g.get(cv2.CAP_PROP_FPS) or 16.0)
    n = min(n_s, n_g)
    if n < 2:
        cap_s.release()
        cap_g.release()
        return {
            "stage": stage,
            "edge_score": 0.5,
            "palette_score": 0.5,
            "flicker_score": 0.0,
            "warp_score": 0.0,
            "drift_score": 0.5,
            "worst_frame_idx": 0,
            "fps": fps,
            "passed": True,
            "thresholds": STAGE_THRESHOLDS["clip"],
        }

    k = max(4, min(sample_frames, n))
    idxs = sorted(set(int(round(i * (n - 1) / (k - 1))) for i in range(k)))

    edge_scores: List[float] = []
    pal_scores: List[float] = []
    frame_drifts: List[Tuple[int, float]] = []
    prev_s_gray: Optional[np.ndarray] = None
    prev_g_gray: Optional[np.ndarray] = None
    prev_s_luma: Optional[float] = None
    prev_g_luma: Optional[float] = None
    flicker_excesses: List[float] = []
    warp_excesses: List[float] = []

    for fi in idxs:
        cap_s.set(cv2.CAP_PROP_POS_FRAMES, fi)
        cap_g.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok1, fs = cap_s.read()
        ok2, fg = cap_g.read()
        if not ok1 or not ok2 or fs is None or fg is None:
            continue

        es = _edge_score_bgr(fs, fg)
        ps = compute_lab_palette_similarity(fs, fg)
        edge_scores.append(es)
        pal_scores.append(ps)

        sg = cv2.cvtColor(cv2.resize(fs, (240, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        gg = cv2.cvtColor(cv2.resize(fg, (240, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        s_luma = float(np.mean(sg))
        g_luma = float(np.mean(gg))

        fl_ex = 0.0
        wp_ex = 0.0
        if prev_s_gray is not None and prev_g_gray is not None:
            # Temporal flicker: brightness jump in generated clip exceeding source brightness jump
            d_s_luma = abs(s_luma - (prev_s_luma or s_luma))
            d_g_luma = abs(g_luma - (prev_g_luma or g_luma))
            fl_ex = max(0.0, (d_g_luma - d_s_luma * 1.25 - 1.5) / 28.0)
            flicker_excesses.append(fl_ex)

            # Silhouette warp: pixel-change residual in generated clip exceeding source motion
            d_s_px = float(np.mean(np.abs(sg.astype(np.float32) - prev_s_gray.astype(np.float32))))
            d_g_px = float(np.mean(np.abs(gg.astype(np.float32) - prev_g_gray.astype(np.float32))))
            wp_ex = max(0.0, (d_g_px - d_s_px * 1.45 - 4.0) / 30.0)
            warp_excesses.append(wp_ex)

        f_drift = float(np.clip((1.0 - es) * 0.50 + (1.0 - ps) * 0.20 + fl_ex * 0.15 + wp_ex * 0.15, 0.0, 1.0))
        frame_drifts.append((fi, f_drift))
        prev_s_gray = sg
        prev_g_gray = gg
        prev_s_luma = s_luma
        prev_g_luma = g_luma

    cap_s.release()
    cap_g.release()

    mean_edge = round(float(np.mean(edge_scores)) if edge_scores else 0.5, 4)
    mean_pal = round(float(np.mean(pal_scores)) if pal_scores else 0.5, 4)
    p90_flicker = round(float(np.clip(np.percentile(flicker_excesses, 90) if flicker_excesses else 0.0, 0.0, 1.0)), 4)
    p90_warp = round(float(np.clip(np.percentile(warp_excesses, 90) if warp_excesses else 0.0, 0.0, 1.0)), 4)

    worst_fi, worst_fd = max(frame_drifts, key=lambda x: x[1]) if frame_drifts else (0, 0.5)
    drift_score = round(
        float(
            np.clip(
                (1.0 - mean_edge) * 0.45
                + (1.0 - mean_pal) * 0.20
                + p90_flicker * 0.18
                + p90_warp * 0.17,
                0.0,
                1.0,
            )
        ),
        4,
    )

    th = STAGE_THRESHOLDS.get(stage, STAGE_THRESHOLDS["clip"])
    passed = (
        drift_score <= th["max_drift"]
        and mean_edge >= th["min_edge"]
        and p90_flicker <= th["max_flicker"]
        and p90_warp <= th["max_warp"]
    )
    return {
        "stage": stage,
        "edge_score": mean_edge,
        "palette_score": mean_pal,
        "flicker_score": p90_flicker,
        "warp_score": p90_warp,
        "drift_score": drift_score,
        "worst_frame_idx": int(worst_fi),
        "worst_frame_drift": round(float(worst_fd), 4),
        "fps": fps,
        "passed": passed,
        "thresholds": th,
    }


def classify_failure_pattern(
    metrics: Dict[str, Any],
    chunk_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Decision-Model Triage (V11/V16): classify failure signals into a structured pattern
    with a concrete 1-click recommended fix payload.
    """
    edge = float(metrics.get("edge_score", 1.0))
    pal = float(metrics.get("palette_score", 1.0))
    flicker = float(metrics.get("flicker_score", 0.0))
    warp = float(metrics.get("warp_score", 0.0))
    drift = float(metrics.get("drift_score", 0.0))
    stage = str(metrics.get("stage") or "clip")
    meta = chunk_meta or {}
    scene_type = str(meta.get("scene_type") or "")

    severity = "critical" if (drift >= 0.62 or edge < 0.25) else "warning"

    if stage == "anchor" or edge < 0.34:
        if scene_type in ("empty_environment", "space_or_fx", "vehicle_or_ship"):
            return {
                "failure_pattern": "scale_hijack",
                "severity": severity,
                "diagnosis": (
                    f"Severe composition/scale drift (edge={edge:.2f}, drift={drift:.2f}) on a {scene_type} shot. "
                    "Likely caused by a close-up character sheet or character-trained LoRA pulling framing off-angle."
                ),
                "recommended_fix": {
                    "action": "rerun_keyframe_pixel_locked",
                    "label": "Re-render Pixel-Locked Anchor (Frontier / No-Sheet)",
                    "params_patch": {"model_id": "frontier_nano_banana"},
                },
            }
        return {
            "failure_pattern": "anchor_drift",
            "severity": severity,
            "diagnosis": (
                f"Anchor geometry drifted from source framing (edge={edge:.2f}, palette={pal:.2f}). "
                "Refresh the anchor with a pixel-locked Frontier pass or tighter local guidance."
            ),
            "recommended_fix": {
                "action": "rerun_keyframe_pixel_locked",
                "label": "Refresh Pixel-Locked Anchor (Frontier)",
                "params_patch": {"model_id": "frontier_nano_banana"},
            },
        }

    if flicker >= 0.28 and flicker >= warp:
        return {
            "failure_pattern": "temporal_flicker",
            "severity": severity,
            "diagnosis": (
                f"Frame-to-frame brightness/detail flicker detected (flicker={flicker:.2f}, edge={edge:.2f}). "
                "Enable deflicker + stronger motion guidance or route to Local Flow-VFX."
            ),
            "recommended_fix": {
                "action": "rerun_video_stabilized",
                "label": "Re-render with Deflicker & Tighter Guidance",
                "params_patch": {"deflicker": True, "ic_lora_strength": 1.0, "stage1_cfg": 2.6},
            },
        }

    if warp >= 0.35:
        return {
            "failure_pattern": "silhouette_warping",
            "severity": severity,
            "diagnosis": (
                f"Mid-clip silhouette warping / motion pop detected (warp={warp:.2f}, edge={edge:.2f}). "
                "Add an end-frame anchor (FLF2V) or route to Local Flow-VFX / Frontier Code-VFX."
            ),
            "recommended_fix": {
                "action": "route_local_flow_vfx",
                "label": "Route to Local Flow-VFX (Dense Anchors)",
                "params_patch": {"model_id": "local_flow_vfx", "anchor_density": "cinema"},
            },
        }

    if pal < 0.45:
        return {
            "failure_pattern": "vfx_chroma_shift",
            "severity": severity,
            "diagnosis": (
                f"Color/lighting palette drifted from source (palette={pal:.2f}, edge={edge:.2f}). "
                "Likely a color-only hologram/beam transition invisible to monochrome Canny."
            ),
            "recommended_fix": {
                "action": "route_local_flow_vfx",
                "label": "Route to Local Flow-VFX (Color-Aware)",
                "params_patch": {"model_id": "local_flow_vfx"},
            },
        }

    return {
        "failure_pattern": "general_drift",
        "severity": severity,
        "diagnosis": (
            f"Combined drift exceeded threshold (drift={drift:.2f}, edge={edge:.2f}, palette={pal:.2f}, flicker={flicker:.2f})."
        ),
        "recommended_fix": {
            "action": "rerun_video_stabilized",
            "label": "Retry Render with Fresh Seed & Deflicker",
            "params_patch": {"deflicker": True},
        },
    }


def resolve_chunk_markers(conn: sqlite3.Connection, chunk_id: str, stage: Optional[str] = None) -> int:
    """Auto-resolve open drift markers for a chunk when a clean take passes."""
    now = db.utc_now()
    if stage:
        cur = conn.execute(
            "UPDATE drift_markers SET status = 'resolved', updated_at = ? WHERE chunk_id = ? AND stage = ? AND status = 'open'",
            (now, chunk_id, stage),
        )
    else:
        cur = conn.execute(
            "UPDATE drift_markers SET status = 'resolved', updated_at = ? WHERE chunk_id = ? AND status = 'open'",
            (now, chunk_id),
        )
    return cur.rowcount


def record_or_resolve_marker(
    conn: sqlite3.Connection,
    *,
    project_id: str,
    chunk_id: str,
    chunk_index: int,
    start_sec: float,
    metrics: Dict[str, Any],
    chunk_meta: Optional[Dict[str, Any]] = None,
    video_take_id: Optional[str] = None,
    keyframe_take_id: Optional[str] = None,
    seed: Optional[int] = None,
    retry_count: int = 0,
) -> Optional[Dict[str, Any]]:
    """
    If metrics pass calibrated thresholds, auto-resolve open markers for this chunk/stage.
    Otherwise upsert an open drift marker with Decision-Model Triage diagnostics.
    """
    stage = str(metrics.get("stage") or "clip")
    if metrics.get("passed"):
        resolve_chunk_markers(conn, chunk_id, stage=stage)
        return None

    triage = classify_failure_pattern(metrics, chunk_meta=chunk_meta)
    fps = float(metrics.get("fps") or 16.0)
    worst_fi = int(metrics.get("worst_frame_idx") or 0)
    tc = round(float(start_sec) + (worst_fi / max(fps, 1.0)), 3)
    now = db.utc_now()

    existing = conn.execute(
        "SELECT id, retry_count FROM drift_markers WHERE chunk_id = ? AND stage = ? AND status = 'open' ORDER BY updated_at DESC LIMIT 1",
        (chunk_id, stage),
    ).fetchone()

    if existing:
        mid = existing["id"]
        rc = max(int(existing["retry_count"] or 0), int(retry_count))
        conn.execute(
            """
            UPDATE drift_markers
            SET video_take_id = COALESCE(?, video_take_id),
                keyframe_take_id = COALESCE(?, keyframe_take_id),
                timecode_sec = ?, worst_frame_idx = ?,
                drift_score = ?, edge_score = ?, flicker_score = ?, warp_score = ?, palette_score = ?,
                failure_pattern = ?, severity = ?, diagnosis = ?, recommended_fix_json = ?,
                seed = COALESCE(?, seed), retry_count = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                video_take_id,
                keyframe_take_id,
                tc,
                worst_fi,
                float(metrics.get("drift_score", 0.0)),
                float(metrics.get("edge_score", 0.0)),
                float(metrics.get("flicker_score", 0.0)),
                float(metrics.get("warp_score", 0.0)),
                float(metrics.get("palette_score", 0.0)),
                triage["failure_pattern"],
                triage["severity"],
                triage["diagnosis"],
                json.dumps(triage["recommended_fix"]),
                seed,
                rc,
                now,
                mid,
            ),
        )
    else:
        mid = f"dm_{db.new_id()[:12]}"
        conn.execute(
            """
            INSERT INTO drift_markers (
                id, project_id, chunk_id, chunk_index, video_take_id, keyframe_take_id,
                timecode_sec, worst_frame_idx, stage, drift_score, edge_score, flicker_score,
                warp_score, palette_score, failure_pattern, severity, diagnosis,
                recommended_fix_json, seed, retry_count, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?)
            """,
            (
                mid,
                project_id,
                chunk_id,
                int(chunk_index),
                video_take_id,
                keyframe_take_id,
                tc,
                worst_fi,
                stage,
                float(metrics.get("drift_score", 0.0)),
                float(metrics.get("edge_score", 0.0)),
                float(metrics.get("flicker_score", 0.0)),
                float(metrics.get("warp_score", 0.0)),
                float(metrics.get("palette_score", 0.0)),
                triage["failure_pattern"],
                triage["severity"],
                triage["diagnosis"],
                json.dumps(triage["recommended_fix"]),
                seed,
                int(retry_count),
                now,
                now,
            ),
        )

    row = conn.execute("SELECT * FROM drift_markers WHERE id = ?", (mid,)).fetchone()
    return _format_marker(dict(row)) if row else None


def _format_marker(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    out["recommended_fix"] = db.parse_json_col(out.pop("recommended_fix_json", "{}"), {})
    return out


def list_project_markers(
    conn: sqlite3.Connection,
    project_id: str,
    status: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if status:
        rows = conn.execute(
            "SELECT * FROM drift_markers WHERE project_id = ? AND status = ? ORDER BY timecode_sec ASC, chunk_index ASC",
            (project_id, status),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM drift_markers WHERE project_id = ? ORDER BY timecode_sec ASC, chunk_index ASC",
            (project_id,),
        ).fetchall()
    return [_format_marker(dict(r)) for r in rows]


def scan_project_rendered_chunks(
    conn: sqlite3.Connection,
    project_id: str,
    chunk_ids: Optional[List[str]] = None,
    sample_frames: int = 12,
) -> Dict[str, Any]:
    """
    Scan active rendered video takes (and active keyframes if no video yet) across a project
    to populate or refresh timeline Drift Markers.
    """
    sql = """
        SELECT c.id, c.chunk_index, c.start_sec, c.source_clip_av_path, c.source_keyframe_path,
               ca.scene_type,
               vt.id AS vt_id, vt.file_path AS vt_path, vt.params_json AS vt_params,
               kt.id AS kt_id, kt.file_path AS kt_path, kt.params_json AS kt_params
        FROM chunks c
        LEFT JOIN chunk_analyses ca ON ca.chunk_id = c.id
        LEFT JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1
        LEFT JOIN keyframe_takes kt ON kt.chunk_id = c.id AND kt.is_active = 1
        WHERE c.project_id = ?
    """
    params: List[Any] = [project_id]
    if chunk_ids:
        ph = ",".join("?" for _ in chunk_ids)
        sql += f" AND c.id IN ({ph})"
        params.extend(chunk_ids)
    sql += " ORDER BY c.chunk_index ASC"

    rows = conn.execute(sql, tuple(params)).fetchall()
    scanned = 0
    flagged = 0
    resolved = 0

    for r in rows:
        d = dict(r)
        meta = {"scene_type": d.get("scene_type")}
        if d.get("vt_path") and d.get("source_clip_av_path"):
            sp = Path(d["source_clip_av_path"])
            gp = Path(d["vt_path"])
            if sp.is_file() and gp.is_file():
                scanned += 1
                m = evaluate_video_clip_drift(sp, gp, stage="clip", sample_frames=sample_frames)
                vp = db.parse_json_col(d.get("vt_params"), {})
                marker = record_or_resolve_marker(
                    conn,
                    project_id=project_id,
                    chunk_id=d["id"],
                    chunk_index=d["chunk_index"],
                    start_sec=float(d.get("start_sec") or 0.0),
                    metrics=m,
                    chunk_meta=meta,
                    video_take_id=d["vt_id"],
                    seed=vp.get("seed"),
                )
                if marker:
                    flagged += 1
                else:
                    resolved += 1
        elif d.get("kt_path") and d.get("source_keyframe_path"):
            sp = Path(d["source_keyframe_path"])
            kp = Path(d["kt_path"])
            if sp.is_file() and kp.is_file():
                scanned += 1
                m = evaluate_keyframe_drift(sp, kp, stage="anchor")
                kp_json = db.parse_json_col(d.get("kt_params"), {})
                marker = record_or_resolve_marker(
                    conn,
                    project_id=project_id,
                    chunk_id=d["id"],
                    chunk_index=d["chunk_index"],
                    start_sec=float(d.get("start_sec") or 0.0),
                    metrics=m,
                    chunk_meta=meta,
                    keyframe_take_id=d["kt_id"],
                    seed=kp_json.get("seed"),
                )
                if marker:
                    flagged += 1
                else:
                    resolved += 1

    return {
        "project_id": project_id,
        "scanned": scanned,
        "flagged": flagged,
        "clean": resolved,
        "open_markers": len(list_project_markers(conn, project_id, status="open")),
    }
