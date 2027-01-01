from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image

from . import characters_service, db, embedder, model_cache

STUDIO_BG_RGB: Tuple[int, int, int] = (128, 132, 138)  # Neutral mid-grey cyclorama (#80848a)

_RMBG_LOCK = threading.Lock()
_RMBG_SESSION: Any = None
_RMBG_INPUT_NAME: Optional[str] = None
_RMBG_FAILED: bool = False


def _get_rmbg_session(allow_download: bool = True) -> Tuple[Any, Optional[str]]:
    """Lazy, thread-safe CPU ONNX loader for RMBG-1.4 quantized foreground matting (0 VRAM)."""
    global _RMBG_SESSION, _RMBG_INPUT_NAME, _RMBG_FAILED
    if _RMBG_SESSION is not None:
        return _RMBG_SESSION, _RMBG_INPUT_NAME
    if _RMBG_FAILED and not model_cache.is_model_cached("rmbg_14_onnx"):
        return None, None

    with _RMBG_LOCK:
        if _RMBG_SESSION is not None:
            return _RMBG_SESSION, _RMBG_INPUT_NAME
        try:
            import onnxruntime as ort
        except Exception:
            _RMBG_FAILED = True
            return None, None

        model_path = model_cache.ensure_model_file("rmbg_14_onnx", allow_download=allow_download)
        if model_path is None:
            _RMBG_FAILED = True
            return None, None

        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, min(8, os.cpu_count() or 4))
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            _RMBG_SESSION = sess
            _RMBG_INPUT_NAME = inp_name
            _RMBG_FAILED = False
            return _RMBG_SESSION, _RMBG_INPUT_NAME
        except Exception:
            _RMBG_FAILED = True
            return None, None


def _predict_alpha_rmbg(rgb: np.ndarray, allow_download: bool = True) -> Optional[np.ndarray]:
    """Run RMBG-1.4 ONNX on an RGB uint8 HxWx3 image and return float32 alpha matte in [0, 1]."""
    sess, inp_name = _get_rmbg_session(allow_download=allow_download)
    if sess is None or inp_name is None:
        return None
    h, w = rgb.shape[:2]
    resized = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    tensor = (resized / 255.0) - 0.5
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]  # [1, 3, 1024, 1024]
    out = sess.run(None, {inp_name: tensor})[0]
    matte = np.squeeze(out).astype(np.float32)
    if matte.ndim != 2:
        return None
    m_min, m_max = float(matte.min()), float(matte.max())
    if (m_max - m_min) < 1e-4:
        return None
    matte = (matte - m_min) / (m_max - m_min)
    matte = cv2.resize(matte, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(matte, 0.0, 1.0)


def _predict_alpha_grabcut_fallback(rgb: np.ndarray) -> Optional[np.ndarray]:
    """Zero-download offline OpenCV GrabCut fallback when RMBG-1.4 ONNX is unavailable."""
    h, w = rgb.shape[:2]
    if h < 32 or w < 32:
        return None
    try:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        mask = np.zeros((h, w), dtype=np.uint8)
        mx = max(2, int(round(w * 0.06)))
        my = max(2, int(round(h * 0.06)))
        rect = (mx, my, max(4, w - 2 * mx), max(4, h - 2 * my))
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(bgr, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
        fg = cv2.GaussianBlur(fg, (5, 5), 1.2)
        return np.clip(fg, 0.0, 1.0)
    except Exception:
        return None


def _prune_disconnected_foreground_islands(alpha: np.ndarray) -> np.ndarray:
    """
    Keep only the primary centered foreground connected component (plus tiny near-touching
    fragments like insect antennae/tails within 5% of the primary bounding box).
    Eliminates disconnected bystander characters and floating background props/crystals.
    """
    h, w = alpha.shape[:2]
    binary = (alpha >= 0.35).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 2:
        return alpha

    cx0, cy0 = w * 0.5, h * 0.5
    max_diag = float(np.hypot(cx0, cy0)) + 1e-6

    best_lbl = 1
    best_score = -1.0
    for lbl in range(1, num_labels):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if area < 24.0:
            continue
        dcx, dcy = float(centroids[lbl][0]) - cx0, float(centroids[lbl][1]) - cy0
        dist_norm = float(np.hypot(dcx, dcy)) / max_diag
        # Favor large centered subject over corner bystanders/crystals
        sc = area * max(0.25, 1.0 - 0.60 * dist_norm)
        if sc > best_score:
            best_score = sc
            best_lbl = lbl

    px = int(stats[best_lbl, cv2.CC_STAT_LEFT])
    py = int(stats[best_lbl, cv2.CC_STAT_TOP])
    pw = int(stats[best_lbl, cv2.CC_STAT_WIDTH])
    ph = int(stats[best_lbl, cv2.CC_STAT_HEIGHT])
    main_area = float(stats[best_lbl, cv2.CC_STAT_AREA])
    pad_x = max(8, int(round(w * 0.05)))
    pad_y = max(8, int(round(h * 0.05)))

    keep_mask = (labels == best_lbl)
    for lbl in range(1, num_labels):
        if lbl == best_lbl:
            continue
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        # Never keep another large disconnected island (e.g. a second character or big crystal)
        if area >= main_area * 0.18:
            continue
        lx = int(stats[lbl, cv2.CC_STAT_LEFT])
        ly = int(stats[lbl, cv2.CC_STAT_TOP])
        lw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        lh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        # Only keep tiny satellite pieces (antennae/wingtip) tightly adjacent to primary bbox
        near_x = (lx + lw) >= (px - pad_x) and lx <= (px + pw + pad_x)
        near_y = (ly + lh) >= (py - pad_y) and ly <= (py + ph + pad_y)
        if near_x and near_y:
            keep_mask |= (labels == lbl)

    # Dilate keep_mask slightly (3px) so soft feathered edges of the main subject stay smooth
    keep_u8 = cv2.dilate(keep_mask.astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1)
    return alpha * keep_u8.astype(np.float32)


def raw_backup_path_for(crop_path: Path) -> Path:
    """Deterministic sibling backup path preserving untouched original source crop pixels."""
    if crop_path.stem.endswith("_raw"):
        return crop_path
    return crop_path.with_name(f"{crop_path.stem}_raw{crop_path.suffix}")


def extract_clean_source_cutout(
    src_path: Path,
    dst_path: Optional[Path] = None,
    *,
    bg_rgb: Tuple[int, int, int] = STUDIO_BG_RGB,
    preserve_raw_backup: bool = True,
    allow_download: bool = True,
) -> Dict[str, Any]:
    """
    Isolate the real source-art-style subject from `src_path` onto a clean neutral grey
    studio backdrop while preserving 100% authentic original pixels (zero AI regeneration).
    - Non-destructive: backs up the original crop to `*_raw.png` on first run and always
      reads from `*_raw.png` if present so repeated runs are idempotent.
    - Sanity-guarded: if foreground coverage is < 6% (over-erased) or > 96% (tight closeup
      already filling the frame), leaves the original crop intact.
    """
    target_out = dst_path or src_path
    if not src_path.is_file():
        return {"applied": False, "method": "none", "reason": "missing_file", "fg_ratio": 0.0}

    # Always read from preserved raw backup if it already exists (idempotent!)
    raw_bak = raw_backup_path_for(target_out)
    read_path = raw_bak if raw_bak.is_file() else src_path
    if preserve_raw_backup and not raw_bak.is_file():
        raw_bak.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, raw_bak)

    with Image.open(read_path) as im:
        rgb = np.array(im.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    if h < 24 or w < 24:
        return {"applied": False, "method": "none", "reason": "too_small", "fg_ratio": 1.0}

    method = "rmbg_14_onnx"
    alpha = _predict_alpha_rmbg(rgb, allow_download=allow_download)
    if alpha is None:
        method = "grabcut_fallback"
        alpha = _predict_alpha_grabcut_fallback(rgb)
    if alpha is None:
        return {"applied": False, "method": "none", "reason": "matte_unavailable", "fg_ratio": 1.0}

    fg_mask = alpha >= 0.35
    fg_ratio = float(np.mean(fg_mask))
    if fg_ratio < 0.06:
        return {"applied": False, "method": method, "reason": "fg_too_small", "fg_ratio": round(fg_ratio, 4)}
    if fg_ratio > 0.96:
        return {"applied": False, "method": method, "reason": "already_filled", "fg_ratio": round(fg_ratio, 4)}

    # Connected-Component Island Pruning: keep ONLY the primary centered subject
    # (erases disconnected bystander characters & floating background crystals/props)
    alpha = _prune_disconnected_foreground_islands(alpha)
    fg_mask = alpha >= 0.35
    fg_ratio = float(np.mean(fg_mask))
    if fg_ratio < 0.05:
        return {"applied": False, "method": method, "reason": "fg_too_small_after_prune", "fg_ratio": round(fg_ratio, 4)}

    # Soft-clean alpha to suppress stray edge halos while preserving authentic character pixels
    alpha_clean = np.clip((alpha - 0.12) / 0.78, 0.0, 1.0).astype(np.float32)
    alpha_3 = alpha_clean[:, :, None]
    bg = np.empty_like(rgb, dtype=np.float32)
    bg[:, :, 0] = float(bg_rgb[0])
    bg[:, :, 1] = float(bg_rgb[1])
    bg[:, :, 2] = float(bg_rgb[2])
    comp = np.clip(rgb.astype(np.float32) * alpha_3 + bg * (1.0 - alpha_3), 0.0, 255.0).astype(np.uint8)

    # Tightly re-frame the isolated subject with an 8% studio margin
    ys, xs = np.where(fg_mask)
    if ys.size > 0 and xs.size > 0:
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad_x = max(8, int(round(bw * 0.08)))
        pad_y = max(8, int(round(bh * 0.08)))
        # Pad onto neutral studio canvas so margin is always clean even if subject touched an edge
        out_w = bw + 2 * pad_x
        out_h = bh + 2 * pad_y
        canvas = np.empty((out_h, out_w, 3), dtype=np.uint8)
        canvas[:, :, 0] = bg_rgb[0]
        canvas[:, :, 1] = bg_rgb[1]
        canvas[:, :, 2] = bg_rgb[2]
        canvas[pad_y : pad_y + bh, pad_x : pad_x + bw] = comp[y1:y2, x1:x2]
        final_img = Image.fromarray(canvas, mode="RGB")
    else:
        final_img = Image.fromarray(comp, mode="RGB")

    target_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = target_out.with_suffix(".cutout_tmp.png")
    final_img.save(tmp_out, format="PNG")
    tmp_out.replace(target_out)
    return {
        "applied": True,
        "method": method,
        "reason": "ok",
        "fg_ratio": round(fg_ratio, 4),
        "raw_backup_path": str(raw_bak),
    }


def cutout_all_source_bank_for_series(
    conn: Any,
    series_name: str,
    *,
    restitch_source_sheets: bool = True,
    allow_download: bool = True,
) -> Dict[str, Any]:
    """
    Batch-cutout every single Source Reference Bank crop across all entities/forms in
    `series_name`, recompute DINOv2 embeddings on the clean cutouts, and re-stitch
    every character's multi-angle Source Reference Sheet so Vision & Auto-Scout immediately
    benefit from clutter-free references.
    """
    rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT cm.id, cm.form_id, cm.file_path, cm.view_angle, cm.is_primary,
                   cf.name AS form_name, c.name AS character_name, c.series_name
            FROM character_media cm
            JOIN character_forms cf ON cf.id = cm.form_id
            JOIN characters c ON c.id = cf.character_id
            WHERE lower(c.series_name) = lower(?) AND cm.bank = 'source' AND cm.is_sheet = 0
            ORDER BY c.name ASC, cf.name ASC, cm.created_at ASC
            """,
            (series_name,),
        ).fetchall()
    ]

    cleaned_count = 0
    skipped_count = 0
    method_counts: Dict[str, int] = {}
    touched_forms: Set[str] = set()

    for r in rows:
        fp = Path(r["file_path"] or "")
        if not fp.is_file():
            skipped_count += 1
            continue
        res = extract_clean_source_cutout(fp, fp, preserve_raw_backup=True, allow_download=allow_download)
        m = res.get("method") or "none"
        method_counts[m] = method_counts.get(m, 0) + 1
        if res.get("applied"):
            cleaned_count += 1
            touched_forms.add(r["form_id"])
            vec, used_model = embedder.compute_image_embedding_with_model(fp, allow_download=True)
            if vec:
                conn.execute(
                    "UPDATE character_media SET embedding_json = ?, embedding_model = ? WHERE id = ?",
                    (json.dumps(vec), used_model, r["id"]),
                )
        else:
            skipped_count += 1

    restitched_sheets = 0
    if restitch_source_sheets and touched_forms:
        for fid in sorted(touched_forms):
            frow = conn.execute(
                """
                SELECT cf.id, cf.name AS form_name, c.name AS character_name, c.series_name
                FROM character_forms cf JOIN characters c ON c.id = cf.character_id
                WHERE cf.id = ?
                """,
                (fid,),
            ).fetchone()
            if not frow:
                continue
            m_rows = [
                dict(m)
                for m in conn.execute(
                    """
                    SELECT * FROM character_media
                    WHERE form_id = ? AND bank = 'source' AND is_sheet = 0
                    ORDER BY COALESCE(quality_score, 6.0) DESC, is_primary DESC, created_at ASC
                    """,
                    (fid,),
                ).fetchall()
                if m["file_path"] and Path(m["file_path"]).is_file()
            ]
            if len(m_rows) < 2:
                continue

            # Pick 1 best cutout per angle first, up to 6 panels
            picked: List[Dict[str, Any]] = []
            seen_angles: Set[str] = set()
            for it in m_rows:
                ang = (it.get("view_angle") or "").lower()
                if ang not in seen_angles:
                    picked.append(it)
                    seen_angles.add(ang)
            for it in m_rows:
                if len(picked) >= 6:
                    break
                if it not in picked:
                    picked.append(it)

            # Reuse existing source sheet row if one exists, else create a clean new one
            existing_sheet = conn.execute(
                "SELECT id, file_path FROM character_media WHERE form_id = ? AND bank = 'source' AND is_sheet = 1 ORDER BY is_primary DESC, created_at DESC LIMIT 1",
                (fid,),
            ).fetchone()
            if existing_sheet and existing_sheet["file_path"]:
                sheet_id = existing_sheet["id"]
                sheet_path = Path(existing_sheet["file_path"])
            else:
                sheet_id = db.new_id("cmed")
                dst_dir = Path(m_rows[0]["file_path"]).parent
                sheet_path = dst_dir / f"{sheet_id}_source_sheet.png"

            characters_service.assemble_sheet_collage(
                picked[:6],
                f"{frow['character_name']} — {frow['form_name']} (CLEAN SOURCE SHEET)",
                sheet_path,
                subtitle=f"{len(picked[:6])} studio-cutout source angles · authentic pixels",
            )
            s_vec, used_model = embedder.compute_image_embedding_with_model(sheet_path, allow_download=True)
            if existing_sheet:
                conn.execute(
                    "UPDATE character_media SET embedding_json = ?, embedding_model = ? WHERE id = ?",
                    (json.dumps(s_vec) if s_vec else None, used_model, sheet_id),
                )
            else:
                conn.execute("UPDATE character_media SET is_primary = 0 WHERE form_id = ? AND bank = 'source'", (fid,))
                conn.execute(
                    """
                    INSERT INTO character_media (
                        id, form_id, bank, view_angle, file_path, is_primary, is_sheet,
                        origin, embedding_json, embedding_model, created_at
                    ) VALUES (?, ?, 'source', 'turnaround_sheet', ?, 1, 1, 'cutout_source_sheet', ?, ?, ?)
                    """,
                    (sheet_id, fid, str(sheet_path), json.dumps(s_vec) if s_vec else None, used_model, db.utc_now()),
                )
            restitched_sheets += 1

    return {
        "series_name": series_name,
        "total_source_crops": len(rows),
        "cleaned_count": cleaned_count,
        "skipped_count": skipped_count,
        "touched_forms": len(touched_forms),
        "restitched_sheets": restitched_sheets,
        "methods": method_counts,
    }


def compute_dhash64(img_path: Path) -> Optional[np.ndarray]:
    """Fast 64-bit difference hash for perceptual near-duplicate detection (<1ms on CPU)."""
    if not img_path.is_file():
        return None
    try:
        arr = np.fromfile(str(img_path), dtype=np.uint8)
        gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return None
        small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        return (small[:, 1:] > small[:, :-1]).flatten()
    except Exception:
        return None


def _dhash_hamming(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> int:
    if a is None or b is None or a.shape != b.shape:
        return 64
    return int(np.sum(a != b))


def is_near_duplicate_crop(
    dh_a: Optional[np.ndarray],
    vec_a: Optional[List[float]],
    dh_b: Optional[np.ndarray],
    vec_b: Optional[List[float]],
) -> bool:
    """
    Hybrid perceptual-hash + DINOv2 near-duplicate detector tuned on real episode crops:
      - dHash Hamming <= 6 (virtually identical framing/pose), OR
      - DINOv2 cosine >= 0.945 (same shot/pose even with slight crop shift), OR
      - (dHash Hamming <= 10 AND DINOv2 cosine >= 0.90).
    """
    hd = _dhash_hamming(dh_a, dh_b)
    has_vecs = isinstance(vec_a, list) and isinstance(vec_b, list) and bool(vec_a) and len(vec_a) == len(vec_b)
    if has_vecs:
        cos = float(embedder.cosine_similarity(vec_a, vec_b))
        if cos >= 0.945:
            return True
        if hd <= 10 and cos >= 0.90:
            return True
        if hd <= 4 and cos >= 0.86:
            return True
        return False
    return hd <= 4


def _crop_sharpness_rank(img_path: Path, quality_score: Optional[float]) -> float:
    """Rank score preferring higher-quality, sharper, larger source crops when choosing a survivor."""
    base_q = float(quality_score) if quality_score is not None else 6.0
    if not img_path.is_file():
        return base_q - 5.0
    try:
        arr = np.fromfile(str(img_path), dtype=np.uint8)
        gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return base_q
        h, w = gray.shape[:2]
        lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharp_bonus = min(3.0, float(np.log1p(lap)) / 2.2)
        size_bonus = min(1.5, float(w * h) / 120000.0)
        return base_q + sharp_bonus + size_bonus
    except Exception:
        return base_q


def find_duplicate_source_media(
    conn: Any,
    form_id: str,
    candidate_path: Path,
    candidate_vec: Optional[List[float]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Real-time Source Bank duplicate guard: returns the matching existing `character_media`
    row if `candidate_path` is a near-duplicate of an existing crop for `form_id`.
    """
    if not candidate_path.is_file():
        return None
    cand_dh = compute_dhash64(candidate_path)
    cand_vec = candidate_vec or embedder.compute_image_embedding(candidate_path)
    existing = conn.execute(
        """
        SELECT id, file_path, view_angle, quality_score, is_primary, embedding_json
        FROM character_media
        WHERE form_id = ? AND bank = 'source' AND is_sheet = 0
        """,
        (form_id,),
    ).fetchall()
    for row in existing:
        fp = Path(row["file_path"] or "")
        if not fp.is_file():
            continue
        ex_dh = compute_dhash64(fp)
        ex_vec = db.parse_json_col(row["embedding_json"], None)
        if is_near_duplicate_crop(cand_dh, cand_vec, ex_dh, ex_vec):
            return dict(row)
    return None


def deduplicate_source_bank_for_series(
    conn: Any,
    series_name: str,
    *,
    restitch_source_sheets: bool = True,
) -> Dict[str, Any]:
    """
    Scan every form's Source Reference Bank across `series_name`, cluster exact and
    near-duplicate crops (dHash + DINOv2), keep the single sharpest/highest-quality crop
    per duplicate cluster, remove redundant rows & files, and re-stitch affected Source Sheets.
    """
    form_rows = conn.execute(
        """
        SELECT cf.id, cf.name AS form_name, c.name AS character_name
        FROM character_forms cf
        JOIN characters c ON c.id = cf.character_id
        WHERE lower(c.series_name) = lower(?)
        ORDER BY c.name ASC, cf.name ASC
        """,
        (series_name,),
    ).fetchall()

    total_scanned = 0
    removed_count = 0
    forms_deduped: List[str] = []
    removed_details: List[Dict[str, Any]] = []

    for frow in form_rows:
        fid = frow["id"]
        media_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM character_media
                WHERE form_id = ? AND bank = 'source' AND is_sheet = 0
                ORDER BY is_primary DESC, created_at ASC
                """,
                (fid,),
            ).fetchall()
        ]
        valid = [m for m in media_rows if m.get("file_path") and Path(m["file_path"]).is_file()]
        total_scanned += len(valid)
        if len(valid) < 2:
            continue

        # Precompute dHash + parsed embeddings + sharpness rank
        dhashes = [compute_dhash64(Path(m["file_path"])) for m in valid]
        vecs = [db.parse_json_col(m.get("embedding_json"), None) for m in valid]
        ranks = [_crop_sharpness_rank(Path(m["file_path"]), m.get("quality_score")) for m in valid]

        # Union-Find connected components of near-duplicate crops
        n = len(valid)
        parent = list(range(n))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(n):
            for j in range(i + 1, n):
                if is_near_duplicate_crop(dhashes[i], vecs[i], dhashes[j], vecs[j]):
                    ri, rj = _find(i), _find(j)
                    if ri != rj:
                        parent[rj] = ri

        clusters: Dict[int, List[int]] = {}
        for i in range(n):
            clusters.setdefault(_find(i), []).append(i)

        form_removed = 0
        for idxs in clusters.values():
            if len(idxs) < 2:
                continue
            # Keep the single sharpest / highest-quality crop in this duplicate cluster
            idxs.sort(key=lambda idx: (ranks[idx], int(valid[idx].get("is_primary") or 0)), reverse=True)
            keep_idx = idxs[0]
            keep_row = valid[keep_idx]
            any_primary_deleted = False

            for del_idx in idxs[1:]:
                del_row = valid[del_idx]
                if int(del_row.get("is_primary") or 0) == 1:
                    any_primary_deleted = True
                conn.execute("DELETE FROM character_media WHERE id = ?", (del_row["id"],))
                dp = Path(del_row["file_path"])
                dp.unlink(missing_ok=True)
                raw_backup_path_for(dp).unlink(missing_ok=True)
                form_removed += 1
                removed_count += 1
                removed_details.append(
                    {
                        "character": f"{frow['character_name']} — {frow['form_name']}",
                        "removed_id": del_row["id"],
                        "kept_id": keep_row["id"],
                    }
                )
            if any_primary_deleted:
                conn.execute("UPDATE character_media SET is_primary = 1 WHERE id = ?", (keep_row["id"],))

        if form_removed > 0:
            forms_deduped.append(fid)

    restitched = 0
    if restitch_source_sheets and forms_deduped:
        for fid in forms_deduped:
            frow = conn.execute(
                """
                SELECT cf.id, cf.name AS form_name, c.name AS character_name
                FROM character_forms cf JOIN characters c ON c.id = cf.character_id
                WHERE cf.id = ?
                """,
                (fid,),
            ).fetchone()
            if not frow:
                continue
            rem_rows = [
                dict(m)
                for m in conn.execute(
                    """
                    SELECT * FROM character_media
                    WHERE form_id = ? AND bank = 'source' AND is_sheet = 0
                    ORDER BY COALESCE(quality_score, 6.0) DESC, is_primary DESC, created_at ASC
                    """,
                    (fid,),
                ).fetchall()
                if m["file_path"] and Path(m["file_path"]).is_file()
            ]
            if len(rem_rows) < 2:
                continue
            picked: List[Dict[str, Any]] = []
            seen_angles: Set[str] = set()
            for it in rem_rows:
                ang = (it.get("view_angle") or "").lower()
                if ang not in seen_angles:
                    picked.append(it)
                    seen_angles.add(ang)
            for it in rem_rows:
                if len(picked) >= 6:
                    break
                if it not in picked:
                    picked.append(it)

            existing_sheet = conn.execute(
                "SELECT id, file_path FROM character_media WHERE form_id = ? AND bank = 'source' AND is_sheet = 1 ORDER BY is_primary DESC, created_at DESC LIMIT 1",
                (fid,),
            ).fetchone()
            if existing_sheet and existing_sheet["file_path"]:
                sheet_path = Path(existing_sheet["file_path"])
                characters_service.assemble_sheet_collage(
                    picked[:6],
                    f"{frow['character_name']} — {frow['form_name']} (CLEAN SOURCE SHEET)",
                    sheet_path,
                    subtitle=f"{len(picked[:6])} unique studio-cutout angles · deduplicated",
                )
                s_vec, used_model = embedder.compute_image_embedding_with_model(sheet_path, allow_download=True)
                conn.execute(
                    "UPDATE character_media SET embedding_json = ?, embedding_model = ? WHERE id = ?",
                    (json.dumps(s_vec) if s_vec else None, used_model, existing_sheet["id"]),
                )
                restitched += 1

    return {
        "series_name": series_name,
        "total_scanned": total_scanned,
        "removed_duplicates": removed_count,
        "forms_cleaned": len(forms_deduped),
        "restitched_sheets": restitched,
        "removed_details": removed_details[:40],
    }


async def _audit_single_crop_with_vlm(
    img_path: Path,
    character_name: str,
    form_name: str,
    form_type: str,
    vision_url: str,
    vision_model: str,
) -> Dict[str, Any]:
    """
    Ask local Qwen3-VL to strictly audit a Source Bank cutout for:
      1) Wrong character or wrong look (e.g. Alternate look inside Primary bank)
      2) Burnt-in text/credit overlays
      3) Other characters / hands / limbs visible
      4) Incomplete background removal (unremoved rock slabs, cliffs, wall/floor chunks stuck to silhouette)
    """
    import asyncio
    import httpx
    from . import vision

    default_ok = {
        "matches_character_and_mode": True,
        "detected_mode": form_type or "other",
        "has_text_overlay": False,
        "other_characters_visible": False,
        "incomplete_background_removal": False,
        "cluttered_prop_or_bg": False,
        "solo_clean_score": 6.0,
    }
    if not img_path.is_file():
        return default_ok

    mode_hint = (
        "ORGANIC/ANIMAL CREATURE LOOK (animal/quadruped/insect body, NOT a bipedal humanoid figure)"
        if form_type == "creature" or "creature" in form_name.lower() or "t-rex" in form_name.lower()
        else (
            "BIPEDAL HUMANOID PRIMARY LOOK (upright humanoid head/torso/limbs, NOT a non-humanoid animal form)"
            if form_type == "primary" and "creature" not in form_name.lower()
            else f"{form_name} ({form_type})"
        )
    )

    b64 = await asyncio.to_thread(vision._encode_image_b64, img_path, 512, 85)
    prompt = (
        f"You are strictly auditing a character reference cutout assigned to '{character_name} — {form_name}'.\n"
        f"Expected look: {mode_hint}.\n"
        "Inspect the image carefully and return STRICT JSON ONLY:\n"
        "{\n"
        '  "matches_character_and_mode": true ONLY if the image actually shows this character in the EXPECTED LOOK (false if it shows a mismatched alternate look or a completely different character),\n'
        '  "detected_mode": "primary" | "alternate" | "creature" | "other",\n'
        '  "has_text_overlay": true if ANY words, credits, names, subtitles, or logos appear anywhere in the image,\n'
        '  "other_characters_visible": true if ANY second character, other animal/robot, or another character\'s hand/limb is visible,\n'
        '  "incomplete_background_removal": true if large unremoved chunks of rock, cliff, sky, wall, floor, or sharp rectangular background cutouts remain stuck behind/around the character on the grey backdrop,\n'
        '  "cluttered_prop_or_bg": true if distracting glowing crystals, beams, or background objects remain attached,\n'
        '  "solo_clean_score": number 0.0 to 10.0 (9-10 = crisp clean solo cutout in the exact right mode on pure grey; <= 5 = wrong mode, text, multiple characters, or incomplete background removal)\n'
        "}"
    )
    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            vc = vision.VisionClient(vision_url, vision_model)
            served = await vc._resolve_served_model(client)
            resp = await client.post(
                f"{vision_url.rstrip('/')}/v1/chat/completions",
                json={
                    "model": served,
                    "temperature": 0.0,
                    "max_tokens": 220,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            ],
                        }
                    ],
                },
            )
            if resp.status_code >= 400:
                return default_ok
            txt = ((((resp.json().get("choices") or [{}])[0]).get("message") or {}).get("content")) or ""
            parsed = vision._extract_json_object(txt)
            return {
                "matches_character_and_mode": bool(parsed.get("matches_character_and_mode", True)),
                "detected_mode": str(parsed.get("detected_mode") or form_type or "other").strip().lower(),
                "has_text_overlay": bool(parsed.get("has_text_overlay", False)),
                "other_characters_visible": bool(parsed.get("other_characters_visible", False)),
                "incomplete_background_removal": bool(parsed.get("incomplete_background_removal", False)),
                "cluttered_prop_or_bg": bool(parsed.get("cluttered_prop_or_bg", False)),
                "solo_clean_score": float(parsed.get("solo_clean_score") if parsed.get("solo_clean_score") is not None else 6.0),
            }
    except Exception:
        return default_ok


def rebuild_canonical_source_sheet_for_form(conn: Any, form_id: str, subtitle: str = "solo studio-cutout angles · audited") -> bool:
    """
    Guarantee AT MOST ONE canonical, up-to-date Source Reference Sheet per form:
      - Deletes ALL existing `is_sheet = 1` rows (and old PNG files) for `(form_id, bank='source')`
        so stale zombie sheets never remain.
      - If >= 2 valid single source crops remain, stitches ONE fresh canonical sheet with a new
        media ID (busting browser cache) and computes its DINOv2 embedding.
      - Returns True if a fresh sheet was created, False if cleared (< 2 crops).
    """
    frow = conn.execute(
        """
        SELECT cf.id, cf.name AS form_name, c.name AS character_name, c.series_name
        FROM character_forms cf JOIN characters c ON c.id = cf.character_id
        WHERE cf.id = ?
        """,
        (form_id,),
    ).fetchone()
    if not frow:
        return False

    # 1. Remove ALL old/zombie Source Reference Sheets for this form
    old_sheets = conn.execute(
        "SELECT id, file_path FROM character_media WHERE form_id = ? AND bank = 'source' AND is_sheet = 1",
        (form_id,),
    ).fetchall()
    for os_row in old_sheets:
        conn.execute("DELETE FROM character_media WHERE id = ?", (os_row["id"],))
        if os_row["file_path"]:
            Path(os_row["file_path"]).unlink(missing_ok=True)

    # 2. Gather surviving valid single crops
    rem_rows = [
        dict(m)
        for m in conn.execute(
            """
            SELECT * FROM character_media
            WHERE form_id = ? AND bank = 'source' AND is_sheet = 0
            ORDER BY COALESCE(quality_score, 6.0) DESC, is_primary DESC, created_at ASC
            """,
            (form_id,),
        ).fetchall()
        if m["file_path"] and Path(m["file_path"]).is_file()
    ]
    if len(rem_rows) < 2:
        # Ensure one surviving single crop is marked primary if any exist
        if len(rem_rows) == 1:
            conn.execute("UPDATE character_media SET is_primary = 1 WHERE id = ?", (rem_rows[0]["id"],))
        return False

    picked: List[Dict[str, Any]] = []
    seen_angles: Set[str] = set()
    for it in rem_rows:
        ang = (it.get("view_angle") or "").lower()
        if ang not in seen_angles:
            picked.append(it)
            seen_angles.add(ang)
    for it in rem_rows:
        if len(picked) >= 6:
            break
        if it not in picked:
            picked.append(it)

    new_sid = db.new_id("cmed")
    dst_dir = Path(rem_rows[0]["file_path"]).parent
    sheet_path = dst_dir / f"{new_sid}_source_sheet.png"
    characters_service.assemble_sheet_collage(
        picked[:6],
        f"{frow['character_name']} — {frow['form_name']} (CLEAN SOURCE SHEET)",
        sheet_path,
        subtitle=f"{len(picked[:6])} {subtitle}",
    )
    s_vec, used_model = embedder.compute_image_embedding_with_model(sheet_path, allow_download=False)
    conn.execute("UPDATE character_media SET is_primary = 0 WHERE form_id = ? AND bank = 'source'", (form_id,))
    conn.execute(
        """
        INSERT INTO character_media (
            id, form_id, bank, view_angle, file_path, is_primary, is_sheet,
            origin, embedding_json, embedding_model, created_at
        ) VALUES (?, ?, 'source', 'turnaround_sheet', ?, 1, 1, 'canonical_source_sheet', ?, ?, ?)
        """,
        (new_sid, form_id, str(sheet_path), json.dumps(s_vec) if s_vec else None, used_model, db.utc_now()),
    )
    return True


async def audit_and_prune_source_bank_for_series(
    project_id: str,
    *,
    form_ids: Optional[Sequence[str]] = None,
    max_per_angle: int = 2,
    max_per_form: int = 8,
    rerun_island_cutout: bool = True,
    restitch_source_sheets: bool = True,
) -> Dict[str, Any]:
    """
    Full automated Source Bank hygiene pass across a series:
      1) Re-runs Connected-Component Island Pruning on all crops (erases disconnected bystanders/crystals).
      2) Audits every crop via local Qwen3-VL for:
         - wrong character / wrong mode (auto-reroutes clean wrong-mode crops to the matching sibling form!)
         - burnt-in credit text (`has_text_overlay`)
         - touching/overlapping bystander characters (`other_characters_visible`)
         - incomplete background removal (`incomplete_background_removal`)
      3) Prunes contaminated crops and trims excess crops to at most `max_per_angle` per angle
         (`max_per_form` total per form), always guaranteeing every form retains at least 1 best crop.
      4) Deduplicates surviving crops and rebuilds ONE canonical Source Reference Sheet per form
         (eliminating all stale/zombie old sheets).
    """
    import asyncio
    from . import config

    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise KeyError(f"Project not found: {project_id}")
        series_name = characters_service.get_project_series_name(conn, project_id)
        vurl = proj.get("vision_url") or config.DEFAULT_VISION_URL
        vmodel = proj.get("vision_model") or config.DEFAULT_VISION_MODEL

        form_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT cf.id, cf.character_id, cf.form_type, cf.name AS form_name, c.name AS character_name
                FROM character_forms cf JOIN characters c ON c.id = cf.character_id
                WHERE lower(c.series_name) = lower(?)
                ORDER BY c.name ASC, cf.name ASC
                """,
                (series_name,),
            ).fetchall()
        ]
        all_crops = [
            dict(r)
            for r in conn.execute(
                """
                SELECT cm.*, cf.character_id, cf.form_type, cf.name AS form_name, c.name AS character_name
                FROM character_media cm
                JOIN character_forms cf ON cf.id = cm.form_id
                JOIN characters c ON c.id = cf.character_id
                WHERE lower(c.series_name) = lower(?) AND cm.bank = 'source' AND cm.is_sheet = 0
                ORDER BY cm.form_id ASC, cm.is_primary DESC, cm.created_at ASC
                """,
                (series_name,),
            ).fetchall()
        ]

    scoped_ids = {str(fid) for fid in (form_ids or []) if fid}
    if scoped_ids:
        form_rows = [f for f in form_rows if f["id"] in scoped_ids]
        all_crops = [c for c in all_crops if c["form_id"] in scoped_ids]
    valid_crops = [c for c in all_crops if c.get("file_path") and Path(c["file_path"]).is_file()]

    # Map (character_id, form_type) -> form_id so clean wrong-mode crops can be auto-rerouted!
    sibling_by_char_mode: Dict[Tuple[str, str], str] = {}
    for fr in form_rows:
        ft = (fr.get("form_type") or "").lower()
        if ft:
            sibling_by_char_mode[(fr["character_id"], ft)] = fr["id"]

    # Step 1: Connected-Component Island Pruning (CPU ONNX, 0 VRAM)
    island_cleaned = 0
    if rerun_island_cutout:
        for c in valid_crops:
            fp = Path(c["file_path"])
            r_cut = await asyncio.to_thread(extract_clean_source_cutout, fp, fp, preserve_raw_backup=True, allow_download=False)
            if r_cut.get("applied"):
                island_cleaned += 1

    # Step 2: Concurrent VLM Audit (4 workers) for wrong-mode, text, bystanders, & incomplete isolation
    sem = asyncio.Semaphore(4)

    async def _eval_one(item: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        async with sem:
            res = await _audit_single_crop_with_vlm(
                Path(item["file_path"]),
                item["character_name"],
                item["form_name"],
                str(item.get("form_type") or ""),
                vurl,
                vmodel,
            )
            return item["id"], res

    audit_pairs = await asyncio.gather(*[_eval_one(c) for c in valid_crops])
    audit_by_id = dict(audit_pairs)

    # Step 3: Prune / reroute contaminated & excess crops per form (always preserving >= 1 best crop)
    by_form: Dict[str, List[Dict[str, Any]]] = {}
    for c in valid_crops:
        by_form.setdefault(c["form_id"], []).append(c)

    removed_wrong_mode = 0
    rerouted_wrong_mode = 0
    removed_text = 0
    removed_multi = 0
    removed_incomplete = 0
    removed_excess = 0

    with db.db_conn() as conn:
        for frow in form_rows:
            fid = frow["id"]
            items = by_form.get(fid, [])
            if not items:
                continue

            scored: List[Tuple[float, Dict[str, Any], Dict[str, Any], Optional[str]]] = []
            for it in items:
                au = audit_by_id.get(it["id"], {})
                s_clean = float(au.get("solo_clean_score", 6.0))
                sharp = _crop_sharpness_rank(Path(it["file_path"]), it.get("quality_score"))
                eff = s_clean * 2.0 + sharp * 0.4
                bad_reason: Optional[str] = None
                if not au.get("matches_character_and_mode", True):
                    eff -= 20.0
                    bad_reason = "wrong_mode"
                elif au.get("has_text_overlay"):
                    eff -= 15.0
                    bad_reason = "text_overlay"
                elif au.get("other_characters_visible"):
                    eff -= 12.0
                    bad_reason = "other_characters"
                elif au.get("incomplete_background_removal") or (au.get("cluttered_prop_or_bg") and s_clean < 6.8):
                    eff -= 9.0
                    bad_reason = "incomplete_isolation"
                elif s_clean < 6.2:
                    eff -= 7.0
                    bad_reason = "incomplete_isolation"
                scored.append((eff, it, au, bad_reason))

            scored.sort(key=lambda x: x[0], reverse=True)
            keep_ids: Set[str] = set()
            angle_counts: Dict[str, int] = {}

            for eff, it, au, bad_reason in scored:
                if bad_reason is not None:
                    continue
                ang = (it.get("view_angle") or "three_quarter").lower()
                if angle_counts.get(ang, 0) >= max_per_angle:
                    continue
                if len(keep_ids) >= max_per_form:
                    continue
                keep_ids.add(it["id"])
                angle_counts[ang] = angle_counts.get(ang, 0) + 1

            # Safety floor: keep the single least-bad crop (preferring right-mode!) so no form goes empty
            if not keep_ids and scored:
                right_mode_only = [row for row in scored if row[3] != "wrong_mode"]
                best_fallback = right_mode_only[0] if right_mode_only else scored[0]
                keep_ids.add(best_fallback[1]["id"])

            any_primary_deleted = False
            for eff, it, au, bad_reason in scored:
                if it["id"] in keep_ids:
                    fp = Path(it["file_path"])
                    vec, used_model = embedder.compute_image_embedding_with_model(fp, allow_download=False)
                    conn.execute(
                        "UPDATE character_media SET quality_score = ?, embedding_json = COALESCE(?, embedding_json), embedding_model = COALESCE(?, embedding_model) WHERE id = ?",
                        (round(float(au.get("solo_clean_score", 6.5)), 2), json.dumps(vec) if vec else None, used_model if vec else None, it["id"]),
                    )
                    continue

                if int(it.get("is_primary") or 0) == 1:
                    any_primary_deleted = True

                # Auto-reroute clean wrong-mode crops into the character's matching sibling form
                # ONLY during full-series audits (never modify other forms on a scoped single-form run!).
                rerouted = False
                if (
                    not scoped_ids
                    and bad_reason == "wrong_mode"
                    and not au.get("has_text_overlay")
                    and not au.get("other_characters_visible")
                    and not au.get("incomplete_background_removal")
                ):
                    det_mode = (au.get("detected_mode") or "").lower()
                    target_sib_fid = sibling_by_char_mode.get((frow["character_id"], det_mode))
                    if target_sib_fid and target_sib_fid != fid:
                        sib_cnt = int(
                            conn.execute(
                                "SELECT COUNT(*) FROM character_media WHERE form_id = ? AND bank = 'source' AND is_sheet = 0",
                                (target_sib_fid,),
                            ).fetchone()[0]
                        )
                        fp = Path(it["file_path"])
                        if sib_cnt < max_per_form and not find_duplicate_source_media(conn, target_sib_fid, fp):
                            conn.execute(
                                "UPDATE character_media SET form_id = ?, is_primary = 0 WHERE id = ?",
                                (target_sib_fid, it["id"]),
                            )
                            rerouted = True
                            rerouted_wrong_mode += 1

                if not rerouted:
                    conn.execute("DELETE FROM character_media WHERE id = ?", (it["id"],))
                    dp = Path(it["file_path"])
                    dp.unlink(missing_ok=True)
                    raw_backup_path_for(dp).unlink(missing_ok=True)
                    if bad_reason == "wrong_mode":
                        removed_wrong_mode += 1
                    elif bad_reason == "text_overlay":
                        removed_text += 1
                    elif bad_reason == "other_characters":
                        removed_multi += 1
                    elif bad_reason == "incomplete_isolation":
                        removed_incomplete += 1
                    else:
                        removed_excess += 1

            if any_primary_deleted and keep_ids:
                best_kept_id = next(it["id"] for _, it, _, _ in scored if it["id"] in keep_ids)
                conn.execute("UPDATE character_media SET is_primary = 1 WHERE id = ?", (best_kept_id,))

        # Step 4: Deduplicate & rebuild ONE canonical Source Sheet per form (zero zombie sheets!)
        ded_res = deduplicate_source_bank_for_series(conn, series_name, restitch_source_sheets=False)
        restitched = 0
        if restitch_source_sheets:
            for frow in form_rows:
                if rebuild_canonical_source_sheet_for_form(conn, frow["id"]):
                    restitched += 1

    total_removed = removed_wrong_mode + removed_text + removed_multi + removed_incomplete + removed_excess + int(ded_res.get("removed_duplicates", 0))
    return {
        "series_name": series_name,
        "total_audited": len(valid_crops),
        "island_cleaned": island_cleaned,
        "removed_wrong_mode": removed_wrong_mode,
        "rerouted_wrong_mode": rerouted_wrong_mode,
        "removed_text_overlay": removed_text,
        "removed_multi_character": removed_multi,
        "removed_incomplete_isolation": removed_incomplete,
        "removed_excess_over_cap": removed_excess,
        "removed_duplicates": int(ded_res.get("removed_duplicates", 0)),
        "total_removed": total_removed,
        "remaining_crops": max(0, len(valid_crops) - total_removed),
        "restitched_canonical_sheets": restitched,
    }


PROTECTED_SOURCE_ORIGINS = frozenset({"manual", "user_crop", "studio_crop", "uploaded"})
_CREDIT_TEXT_HINTS = ("producer", "written by", "directed by", "executive producer", "opening credit", "title card", "text overlay")


def maybe_upgrade_source_bank_from_detection(
    conn: Any,
    *,
    series_name: str,
    form_id: str,
    chunk_id: str,
    frame_path: Path,
    bbox_2d: Optional[List[int]],
    view_angle: str,
    confidence: float,
    all_frame_bboxes: Sequence[Optional[List[int]]] = (),
    scene_description: str = "",
    max_per_angle: int = 2,
    max_per_form: int = 8,
    min_confidence: float = 0.90,
    min_upgrade_margin: float = 1.2,
    allow_download: bool = False,
) -> Dict[str, Any]:
    """
    Opportunistic upward-only Source Bank upgrade hook for Lane 2 Analysis & Autopilot:
      - Requires high confidence (>= 0.90), clean solo framing (no overlapping sibling boxes
        with IoU > 0.15, no credit-text cues, >= 6% frame area).
      - Fills a missing angle slot (if total form crops < max_per_form) OR replaces a weaker
        non-primary, non-manual crop in the same angle slot when sharper/cleaner by >= +1.2.
      - NEVER overwrites human-starred (`is_primary = 1`) or manual crops (`origin in PROTECTED_SOURCE_ORIGINS`).
      - Automatically runs RMBG-1.4 + Connected-Component Island Pruning, refreshes DINOv2
        embedding, and re-stitches the form's Source Reference Sheet on upgrade.
    """
    from . import source_scout, vision

    if confidence < min_confidence or not frame_path.is_file():
        return {"upgraded": False, "reason": "low_confidence_or_missing"}
    clean_box = vision.sanitize_bbox_2d(bbox_2d)
    if not clean_box:
        return {"upgraded": False, "reason": "invalid_bbox"}

    area_frac = ((clean_box[2] - clean_box[0]) * (clean_box[3] - clean_box[1])) / 1_000_000.0
    if area_frac < 0.06:
        return {"upgraded": False, "reason": "subject_too_small"}

    desc_low = (scene_description or "").lower()
    if any(tok in desc_low for tok in _CREDIT_TEXT_HINTS):
        return {"upgraded": False, "reason": "credit_text_hint"}

    # Reject if any other detected character in the same frame overlaps this box
    for ob in all_frame_bboxes:
        clean_ob = vision.sanitize_bbox_2d(ob)
        if not clean_ob or clean_ob == clean_box:
            continue
        if vision.bbox_iou(clean_box, clean_ob) > 0.15:
            return {"upgraded": False, "reason": "overlapping_bystander"}

    angle = (view_angle or "three_quarter").strip().lower()
    if angle not in ("front", "three_quarter", "side", "back", "closeup", "top", "wide"):
        angle = "three_quarter"

    all_form_rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT id, view_angle, file_path, is_primary, origin, quality_score
            FROM character_media
            WHERE form_id = ? AND bank = 'source' AND is_sheet = 0
            ORDER BY COALESCE(quality_score, 6.0) DESC
            """,
            (form_id,),
        ).fetchall()
    ]
    angle_rows = [r for r in all_form_rows if (r.get("view_angle") or "").lower() == angle]
    replaceable = [
        r for r in angle_rows
        if int(r.get("is_primary") or 0) == 0 and (r.get("origin") or "").lower() not in PROTECTED_SOURCE_ORIGINS
    ]

    # Quick pre-check before spending CPU on cutout: is this angle either missing/under-cap or replaceable?
    can_fill_missing = (len(angle_rows) == 0 and len(all_form_rows) < max_per_form)
    can_add_second = (len(angle_rows) < max_per_angle and len(all_form_rows) < max_per_form)
    can_replace = len(replaceable) > 0
    if not (can_fill_missing or can_add_second or can_replace):
        return {"upgraded": False, "reason": "slots_full_and_protected"}

    # Crop + clean studio cutout into a temp file first to measure real sharpness/quality
    dst_dir = source_scout._char_storage_dir(series_name, form_id) / "source"
    dst_dir.mkdir(parents=True, exist_ok=True)
    mid = db.new_id("cmed")
    tmp_crop = dst_dir / f"{mid}_{angle}.png"

    cropped = vision.crop_sighting_bbox(frame_path, clean_box, tmp_crop)
    if not cropped or not tmp_crop.is_file():
        return {"upgraded": False, "reason": "crop_failed"}

    sharp_10, usable = source_scout.score_frame_sharpness_and_visibility(tmp_crop)
    if not usable or sharp_10 < 5.2:
        tmp_crop.unlink(missing_ok=True)
        return {"upgraded": False, "reason": "blurry_or_dark"}

    # Compute candidate quality in [0, 10]: sharpness + high confidence + generous framing
    size_bonus = min(1.0, area_frac * 2.2)
    new_q = round(min(10.0, 0.55 * sharp_10 + 3.5 * min(1.0, confidence) + size_bonus), 2)

    cut_res = extract_clean_source_cutout(tmp_crop, tmp_crop, preserve_raw_backup=True, allow_download=allow_download)
    vec, used_model = embedder.compute_image_embedding_with_model(tmp_crop, allow_download=False)

    # Duplicate check first: never store near-duplicate clones; only upgrade non-protected duplicate if sharper
    dup_row = find_duplicate_source_media(conn, form_id, tmp_crop, vec)
    replace_row: Optional[Dict[str, Any]] = None
    if dup_row:
        dup_protected = int(dup_row.get("is_primary") or 0) == 1 or (dup_row.get("origin") or "").lower() in PROTECTED_SOURCE_ORIGINS
        dup_q = float(dup_row.get("quality_score") or 6.0)
        if dup_protected or new_q < dup_q + 1.0:
            tmp_crop.unlink(missing_ok=True)
            raw_backup_path_for(tmp_crop).unlink(missing_ok=True)
            return {"upgraded": False, "reason": "duplicate_not_better"}
        replace_row = dup_row
    elif can_fill_missing:
        if new_q < 6.8:
            tmp_crop.unlink(missing_ok=True)
            raw_backup_path_for(tmp_crop).unlink(missing_ok=True)
            return {"upgraded": False, "reason": "below_missing_slot_threshold"}
    elif can_add_second:
        best_prev_q = float(angle_rows[0].get("quality_score") or 6.5) if angle_rows else 6.5
        if new_q < max(7.2, best_prev_q + 0.6):
            tmp_crop.unlink(missing_ok=True)
            raw_backup_path_for(tmp_crop).unlink(missing_ok=True)
            return {"upgraded": False, "reason": "not_better_than_existing"}
    else:
        worst_rep = min(replaceable, key=lambda r: float(r.get("quality_score") or 6.0))
        worst_q = float(worst_rep.get("quality_score") or 6.0)
        if new_q < worst_q + min_upgrade_margin:
            tmp_crop.unlink(missing_ok=True)
            raw_backup_path_for(tmp_crop).unlink(missing_ok=True)
            return {"upgraded": False, "reason": "below_upgrade_margin"}
        replace_row = worst_rep

    if replace_row:
        conn.execute("DELETE FROM character_media WHERE id = ?", (replace_row["id"],))
        old_p = Path(replace_row["file_path"] or "")
        if old_p.is_file():
            old_p.unlink(missing_ok=True)
            raw_backup_path_for(old_p).unlink(missing_ok=True)

    has_primary = conn.execute(
        "SELECT 1 FROM character_media WHERE form_id = ? AND bank = 'source' AND is_primary = 1",
        (form_id,),
    ).fetchone()
    conn.execute(
        """
        INSERT INTO character_media (
            id, form_id, bank, view_angle, file_path, is_primary, is_sheet,
            origin, source_chunk_id, embedding_json, embedding_model, quality_score, created_at
        ) VALUES (?, ?, 'source', ?, ?, ?, 0, 'autopilot_upgrade', ?, ?, ?, ?, ?)
        """,
        (
            mid,
            form_id,
            angle,
            str(tmp_crop),
            0 if has_primary else 1,
            chunk_id,
            json.dumps(vec) if vec else None,
            used_model if vec else "legacy_hsv_v1",
            new_q,
            db.utc_now(),
        ),
    )

    # Re-stitch the form's Source Reference Sheet if >= 2 clean crops exist
    frow = conn.execute(
        """
        SELECT cf.id, cf.name AS form_name, c.name AS character_name
        FROM character_forms cf JOIN characters c ON c.id = cf.character_id
        WHERE cf.id = ?
        """,
        (form_id,),
    ).fetchone()
    if frow:
        rem_rows = [
            dict(m)
            for m in conn.execute(
                """
                SELECT * FROM character_media
                WHERE form_id = ? AND bank = 'source' AND is_sheet = 0
                ORDER BY COALESCE(quality_score, 6.0) DESC, is_primary DESC, created_at ASC
                """,
                (form_id,),
            ).fetchall()
            if m["file_path"] and Path(m["file_path"]).is_file()
        ]
        if len(rem_rows) >= 2:
            picked: List[Dict[str, Any]] = []
            seen_a: Set[str] = set()
            for it in rem_rows:
                a = (it.get("view_angle") or "").lower()
                if a not in seen_a:
                    picked.append(it)
                    seen_a.add(a)
            for it in rem_rows:
                if len(picked) >= 6:
                    break
                if it not in picked:
                    picked.append(it)
            ex_sheet = conn.execute(
                "SELECT id, file_path FROM character_media WHERE form_id = ? AND bank = 'source' AND is_sheet = 1 ORDER BY is_primary DESC, created_at DESC LIMIT 1",
                (form_id,),
            ).fetchone()
            sheet_p = Path(ex_sheet["file_path"]) if (ex_sheet and ex_sheet["file_path"]) else (dst_dir / f"{db.new_id('cmed')}_source_sheet.png")
            characters_service.assemble_sheet_collage(
                picked[:6],
                f"{frow['character_name']} — {frow['form_name']} (CLEAN SOURCE SHEET)",
                sheet_p,
                subtitle=f"{len(picked[:6])} solo studio-cutout angles · auto-upgraded",
            )
            s_vec, s_model = embedder.compute_image_embedding_with_model(sheet_p, allow_download=False)
            if ex_sheet:
                conn.execute(
                    "UPDATE character_media SET embedding_json = ?, embedding_model = ? WHERE id = ?",
                    (json.dumps(s_vec) if s_vec else None, s_model, ex_sheet["id"]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO character_media (
                        id, form_id, bank, view_angle, file_path, is_primary, is_sheet,
                        origin, embedding_json, embedding_model, created_at
                    ) VALUES (?, ?, 'source', 'turnaround_sheet', ?, 0, 1, 'autopilot_source_sheet', ?, ?, ?)
                    """,
                    (db.new_id("cmed"), form_id, str(sheet_p), json.dumps(s_vec) if s_vec else None, s_model, db.utc_now()),
                )

    return {
        "upgraded": True,
        "action": "replaced" if replace_row else "added",
        "media_id": mid,
        "replaced_id": replace_row["id"] if replace_row else None,
        "view_angle": angle,
        "quality_score": new_q,
        "cutout_applied": bool(cut_res.get("applied")),
    }
