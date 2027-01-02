"""Frame-level shot-cut & boundary sliver detector for Director Chat and Overnight Campaigns.

Operates on `chunk.source_clip_raw_path` (exact 1:1 original_frame_count space) when present,
falling back to `source_clip_av_path`. Computes consecutive-frame luminance MAD and HSV
histogram Bhattacharyya distance to pinpoint exact mid-chunk cuts (#168 @ f=51) and stray
head/tail boundary slivers (#179 @ f=6) with deterministic confidence tiers.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import db, media

HIGH_CONF_MAD = 22.0
HIGH_CONF_HIST = 0.42
HIGH_CONF_RATIO = 4.0
MED_CONF_MAD = 14.0
MED_CONF_RATIO = 2.8


def _hist_bhattacharyya(rgb_a: np.ndarray, rgb_b: np.ndarray) -> float:
    hsv_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2HSV)
    hsv_b = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2HSV)
    hist_a = cv2.calcHist([hsv_a], [0, 1], None, [32, 32], [0, 180, 0, 256])
    hist_b = cv2.calcHist([hsv_b], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist_a, hist_a, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(hist_b, hist_b, 0, 1, cv2.NORM_MINMAX)
    dist = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA))
    return max(0.0, min(1.0, dist))


def _classify_confidence(mad: float, hist_delta: float, spike_ratio: float) -> str:
    if mad >= HIGH_CONF_MAD and hist_delta >= HIGH_CONF_HIST and spike_ratio >= HIGH_CONF_RATIO:
        return "high"
    if mad >= MED_CONF_MAD and spike_ratio >= MED_CONF_RATIO:
        return "medium"
    return "low"


def _save_boundary_strip(
    frames: Sequence[np.ndarray],
    center_idx: int,
    out_path: Path,
    tile_w: int = 280,
) -> Optional[Path]:
    n = len(frames)
    if n == 0:
        return None
    idxs = [i for i in range(max(0, center_idx - 2), min(n, center_idx + 3))]
    if not idxs:
        return None
    tiles: List[Image.Image] = []
    for fi in idxs:
        im = Image.fromarray(frames[fi]).convert("RGB")
        h = max(1, int(round(im.height * (tile_w / float(max(1, im.width))))))
        im = im.resize((tile_w, h), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(im)
        tag = f"f={fi}" + (" [CUT]" if fi == center_idx else "")
        bg = (180, 32, 32) if fi == center_idx else (15, 20, 32)
        draw.rectangle([4, 4, 4 + len(tag) * 7 + 8, 22], fill=bg)
        draw.text((8, 7), tag, fill=(255, 255, 255))
        tiles.append(im)
    total_w = sum(t.width for t in tiles)
    max_h = max(t.height for t in tiles)
    strip = Image.new("RGB", (total_w, max_h), (0, 0, 0))
    x = 0
    for t in tiles:
        strip.paste(t, (x, 0))
        x += t.width
    out_path.parent.mkdir(parents=True, exist_ok=True)
    strip.save(out_path, format="JPEG", quality=88)
    return out_path


def analyze_frames_for_cuts(
    frames: Sequence[np.ndarray],
    *,
    fps: float = 16.0,
    start_sec: float = 0.0,
    min_interior_edge: int = 4,
    sliver_max_frames: int = 10,
    top_k: int = 4,
) -> Dict[str, Any]:
    """Pure numpy/cv2 frame-sequence cut & head/tail sliver analyzer (easy to unit test)."""
    n = len(frames)
    if n < 4:
        return {
            "total_frames": n,
            "median_mad": 0.0,
            "interior_cuts": [],
            "head_sliver": None,
            "tail_sliver": None,
            "recommended_action": "none",
            "top_spike": None,
        }

    mads: List[float] = [0.0] * n
    hists: List[float] = [0.0] * n
    prev_f = frames[0].astype(np.float32)
    for i in range(1, n):
        cur_f = frames[i].astype(np.float32)
        mads[i] = float(np.mean(np.abs(cur_f - prev_f)))
        hists[i] = _hist_bhattacharyya(frames[i - 1], frames[i])
        prev_f = cur_f

    valid_mads = [mads[i] for i in range(1, n)]
    median_mad = float(np.median(valid_mads)) if valid_mads else 0.0
    baseline = max(1.5, median_mad)

    def _entry(idx: int) -> Dict[str, Any]:
        mad = round(mads[idx], 2)
        hd = round(hists[idx], 3)
        ratio = round(mads[idx] / baseline, 2)
        conf = _classify_confidence(mads[idx], hists[idx], mads[idx] / baseline)
        return {
            "frame_idx": idx,
            "timestamp_sec": round(start_sec + idx / max(1.0, fps), 3),
            "mad_score": mad,
            "hist_delta": hd,
            "spike_ratio": ratio,
            "confidence": conf,
        }

    # 1) Head sliver detection (frames 1 .. min(sliver_max_frames, n // 4))
    head_max = min(sliver_max_frames, max(1, n // 4))
    head_best_idx = max(range(1, head_max + 1), key=lambda i: mads[i]) if head_max >= 1 else None
    head_sliver = None
    if head_best_idx is not None:
        he = _entry(head_best_idx)
        if he["confidence"] in ("high", "medium"):
            head_sliver = {
                **he,
                "shift_frames": head_best_idx,
                "direction": "to_prev",
            }

    # 2) Tail sliver detection (frames max(n - sliver_max_frames, 3*n//4) .. n - 1)
    tail_min = max(n - sliver_max_frames, (3 * n) // 4)
    tail_sliver = None
    if tail_min < n:
        tail_best_idx = max(range(tail_min, n), key=lambda i: mads[i])
        te = _entry(tail_best_idx)
        if te["confidence"] in ("high", "medium"):
            tail_sliver = {
                **te,
                "shift_frames": n - tail_best_idx,
                "direction": "to_next",
            }

    # 3) Interior hard cuts with ±2 frame non-maximum suppression
    lo = max(min_interior_edge, (head_max + 1) if head_sliver else min_interior_edge)
    hi = min(n - min_interior_edge, (tail_min - 1) if tail_sliver else (n - min_interior_edge))
    interior_indices = list(range(lo, hi + 1)) if lo <= hi else []
    ranked = sorted(interior_indices, key=lambda i: mads[i], reverse=True)
    picked: List[int] = []
    for idx in ranked:
        if all(abs(idx - p) > 2 for p in picked):
            picked.append(idx)
        if len(picked) >= top_k:
            break
    interior_cuts = [_entry(i) for i in picked]

    # Pick strongest overall recommendation
    candidates_all: List[tuple[str, Dict[str, Any]]] = []
    if head_sliver:
        candidates_all.append(("shift_to_prev", head_sliver))
    if tail_sliver:
        candidates_all.append(("shift_to_next", tail_sliver))
    if interior_cuts and interior_cuts[0]["confidence"] in ("high", "medium"):
        candidates_all.append(("split_chunk", interior_cuts[0]))

    recommended_action = "none"
    top_spike = interior_cuts[0] if interior_cuts else (head_sliver or tail_sliver)
    if candidates_all:
        # Prefer high-confidence spikes by MAD
        conf_rank = {"high": 2, "medium": 1, "low": 0}
        candidates_all.sort(
            key=lambda item: (conf_rank.get(item[1]["confidence"], 0), item[1]["mad_score"]),
            reverse=True,
        )
        recommended_action, top_spike = candidates_all[0]

    return {
        "total_frames": n,
        "median_mad": round(median_mad, 2),
        "interior_cuts": interior_cuts,
        "head_sliver": head_sliver,
        "tail_sliver": tail_sliver,
        "recommended_action": recommended_action,
        "top_spike": top_spike,
    }


def analyze_chunk_boundaries(
    project_id: str,
    chunk_id: str,
    *,
    save_diagnostic_strip: bool = True,
) -> Dict[str, Any]:
    """Run frame-level cut & sliver detection on a stored chunk's exact source clip."""
    with db.db_conn() as conn:
        chunk = db.row_to_dict(
            conn.execute(
                "SELECT * FROM chunks WHERE id = ? AND project_id = ?",
                (chunk_id, project_id),
            ).fetchone()
        )
        proj = db.row_to_dict(
            conn.execute("SELECT id, work_dir, effective_fps FROM projects WHERE id = ?", (project_id,)).fetchone()
        )
    if not chunk or not proj:
        raise KeyError(f"Chunk not found: {chunk_id}")

    raw_str = chunk.get("source_clip_raw_path")
    av_str = chunk.get("source_clip_av_path")
    src_path = Path(raw_str) if (raw_str and Path(raw_str).is_file()) else (Path(av_str) if av_str else None)
    if not src_path or not src_path.is_file():
        raise FileNotFoundError(f"Source clip missing for chunk {chunk_id}")

    frames = media.extract_frames_rgb(src_path)
    fps = float(proj.get("effective_fps") or 16.0)
    res = analyze_frames_for_cuts(
        frames,
        fps=fps,
        start_sec=float(chunk.get("start_sec") or 0.0),
    )

    strip_path: Optional[str] = None
    top = res.get("top_spike")
    if save_diagnostic_strip and top and proj.get("work_dir"):
        out_p = (
            Path(proj["work_dir"])
            / "director_diagnostics"
            / f"cut_{chunk_id}_f{int(top['frame_idx'])}.jpg"
        )
        saved = _save_boundary_strip(frames, int(top["frame_idx"]), out_p)
        if saved:
            strip_path = str(saved)

    return {
        "chunk_id": chunk_id,
        "chunk_index": int(chunk["chunk_index"]),
        "scene_index": int(chunk["scene_index"]),
        "original_frame_count": int(chunk.get("original_frame_count") or len(frames)),
        "diagnostic_strip_path": strip_path,
        **res,
    }
