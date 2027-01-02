"""
Auto-Scenery Continuity Matcher (2x2 Material Swatch Board) — Workflow Consolidation Step 3.

Automatically maintains a lightweight DINOv2 index of source frames for every rendered chunk
(`scenery_frame_index`). Before generating a keyframe for any chunk that has no manual
`look_ref_chunk_id`, finds the closest matching source frame across already-rendered clips
(e.g., Chunk #74 -> Chunk #79 f115 @ 0.912 similarity), extracts that exact rendered frame,
and crops it into a 2x2 Material Swatch Board (eliminating competing camera framing while
transferring 100% of established terrain, lighting, and location textures).
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from . import db, embedder


DEFAULT_SCENERY_MIN_SIM = 0.78


def build_material_swatch_board(ref_bgr: np.ndarray, out_path: Path) -> Path:
    """
    Build a 2x2 Material & Color Texture Swatch Board (640x480) from four spatial quadrants
    of a matched rendered frame. Removing full-frame composition prevents image models from
    copying the reference's camera zoom/crop while faithfully transferring terrain, water,
    lighting, and surface material palette.
    """
    h, w = ref_bgr.shape[:2]
    # Sample 4 clean non-overlapping interior material patches (avoiding black letterboxing edges)
    q1 = cv2.resize(ref_bgr[int(h * 0.05) : int(h * 0.45), int(w * 0.03) : int(w * 0.42)], (320, 240), interpolation=cv2.INTER_AREA)
    q2 = cv2.resize(ref_bgr[int(h * 0.52) : int(h * 0.94), int(w * 0.35) : int(w * 0.68)], (320, 240), interpolation=cv2.INTER_AREA)
    q3 = cv2.resize(ref_bgr[int(h * 0.04) : int(h * 0.42), int(w * 0.58) : int(w * 0.96)], (320, 240), interpolation=cv2.INTER_AREA)
    q4 = cv2.resize(ref_bgr[int(h * 0.28) : int(h * 0.66), int(w * 0.42) : int(w * 0.82)], (320, 240), interpolation=cv2.INTER_AREA)
    board = np.vstack([np.hstack([q1, q2]), np.hstack([q3, q4])])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), board)
    return out_path


def index_rendered_chunk_scenery(
    conn: sqlite3.Connection,
    *,
    project_id: str,
    chunk_id: str,
    chunk_index: int,
    video_take_id: str,
    source_clip_path: Path,
    sample_count: int = 8,
) -> int:
    """
    Sample `sample_count` evenly spaced frames from `source_clip_path`, compute their DINOv2
    embeddings, and store them in `scenery_frame_index` linked to `video_take_id`.
    """
    if not source_clip_path.is_file():
        return 0
    cap = cv2.VideoCapture(str(source_clip_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total < 1:
        cap.release()
        return 0

    k = max(1, min(sample_count, total))
    f_idxs = sorted(set(int(round(i * (total - 1) / max(1, k - 1))) for i in range(k)))
    now = db.utc_now()
    conn.execute("DELETE FROM scenery_frame_index WHERE chunk_id = ?", (chunk_id,))

    indexed = 0
    with tempfile.TemporaryDirectory(prefix="videepo_scn_") as td:
        tmp_png = Path(td) / "f.png"
        for fi in f_idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            cv2.imwrite(str(tmp_png), fr)
            vec = embedder.compute_image_embedding(tmp_png)
            if not vec:
                continue
            conn.execute(
                """
                INSERT INTO scenery_frame_index (
                    id, project_id, chunk_id, chunk_index, video_take_id, frame_idx, embedding_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (f"scn_{db.new_id()[:12]}", project_id, chunk_id, int(chunk_index), video_take_id, int(fi), json.dumps(vec), now),
            )
            indexed += 1
    cap.release()
    return indexed


def find_best_scenery_swatch_ref(
    conn: sqlite3.Connection,
    *,
    project_id: str,
    chunk_id: str,
    src_kf_path: Path,
    out_swatch_path: Path,
    min_similarity: float = DEFAULT_SCENERY_MIN_SIM,
) -> Optional[Dict[str, Any]]:
    """
    Find the closest matching source frame across already-rendered chunks in `project_id`
    (excluding `chunk_id` itself). If similarity >= `min_similarity`, extract that exact frame
    from the matched chunk's active rendered clip and write a 2x2 Material Swatch Board.
    """
    if not src_kf_path.is_file():
        return None
    q_vec = embedder.compute_image_embedding(src_kf_path)
    if not q_vec:
        return None

    rows = conn.execute(
        """
        SELECT s.chunk_id, s.chunk_index, s.video_take_id, s.frame_idx, s.embedding_json, vt.file_path AS rendered_path
        FROM scenery_frame_index s
        JOIN video_takes vt ON vt.id = s.video_take_id AND vt.is_active = 1
        WHERE s.project_id = ? AND s.chunk_id != ?
        """,
        (project_id, chunk_id),
    ).fetchall()

    best: Optional[Dict[str, Any]] = None
    best_sim = -1.0
    for r in rows:
        vec = db.parse_json_col(r["embedding_json"], None)
        if not vec or len(vec) != len(q_vec):
            continue
        sim = float(embedder.cosine_similarity(q_vec, vec))
        if sim > best_sim:
            best_sim = sim
            best = dict(r)

    if not best or best_sim < min_similarity:
        return None

    rp = Path(best["rendered_path"] or "")
    if not rp.is_file():
        return None

    cap = cv2.VideoCapture(str(rp))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fi = min(int(best["frame_idx"]), max(0, total - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    ok, ref_fr = cap.read()
    cap.release()
    if not ok or ref_fr is None:
        return None

    build_material_swatch_board(ref_fr, out_swatch_path)
    return {
        "chunk_id": best["chunk_id"],
        "chunk_index": int(best["chunk_index"]),
        "video_take_id": best["video_take_id"],
        "frame_idx": fi,
        "similarity": round(best_sim, 4),
        "swatch_path": str(out_swatch_path),
        "mode": "material_swatch_board",
    }
