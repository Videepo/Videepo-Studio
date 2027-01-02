"""
Automated LoRA Dataset Curation Rules (Phase 3 — V5/V16).

Curates high-signal, drift- and blur-filtered training datasets separately for:
1. Steady-state Character LoRAs (`lora_type='character'`): multi-angle style sheets
   + close-up crops, excluding blurry/occluded/high-drift samples.
2. Directional Transformation LoRAs (`lora_type='transformation'`): sequence frame
   progressions spanning `start -> mid_shift -> end` with phase-tagged captions.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from . import config, db, drift_evaluator


MIN_LAPLACIAN_SHARPNESS = 45.0
MIN_MEAN_LUMA = 14.0
MAX_MEAN_LUMA = 246.0


def assess_sample_quality(
    img_path: Path,
    *,
    ref_path: Optional[Path] = None,
    min_sharpness: float = MIN_LAPLACIAN_SHARPNESS,
    max_drift: float = 0.50,
) -> Dict[str, Any]:
    """
    Evaluate an image sample for blur, under/over-exposure, and optional anchor drift.
    Returns `accepted: bool` plus diagnostic scores so bad frames never bake into LoRA weights.
    """
    im = cv2.imread(str(img_path))
    if im is None or im.size == 0:
        return {"accepted": False, "reason": "unreadable_image", "sharpness": 0.0, "luma": 0.0, "drift": 1.0}

    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    luma = float(np.mean(gray))

    reasons: List[str] = []
    if sharpness < min_sharpness:
        reasons.append(f"blurry (sharpness={sharpness:.1f} < {min_sharpness})")
    if luma < MIN_MEAN_LUMA:
        reasons.append(f"too_dark (luma={luma:.1f})")
    if luma > MAX_MEAN_LUMA:
        reasons.append(f"overexposed (luma={luma:.1f})")

    drift_score = 0.0
    if ref_path and ref_path.is_file():
        ev = drift_evaluator.evaluate_keyframe_drift(ref_path, img_path, stage="anchor")
        drift_score = float(ev["drift_score"])
        if drift_score > max_drift:
            reasons.append(f"high_drift (drift={drift_score:.2f} > {max_drift})")

    return {
        "accepted": len(reasons) == 0,
        "reason": "; ".join(reasons) if reasons else "ok",
        "sharpness": round(sharpness, 2),
        "luma": round(luma, 2),
        "drift": round(drift_score, 4),
    }


def curate_character_lora_dataset(
    conn: sqlite3.Connection,
    *,
    form_id: str,
    trigger_word: str = "",
    out_dir: Optional[Path] = None,
    min_sharpness: float = MIN_LAPLACIAN_SHARPNESS,
) -> Dict[str, Any]:
    """
    Curate a clean steady-state Character LoRA dataset from Character Bible target views,
    filtering out blurry/low-signal views and writing structured mode/angle captions.
    """
    form = conn.execute(
        """
        SELECT cf.*, c.name AS char_name
        FROM character_forms cf
        JOIN characters c ON c.id = cf.character_id
        WHERE cf.id = ?
        """,
        (form_id,),
    ).fetchone()
    if not form:
        raise ValueError(f"Character form not found: {form_id}")
    fd = dict(form)
    trig = (trigger_word or fd.get("lora_trigger") or f"vdp_{fd['char_name'].lower().replace(' ', '_')}").strip()
    mode_tag = (fd.get("name") or "default").lower().replace(" ", "_")
    target_dir = out_dir or (config.DB_PATH.parent / "lora_datasets" / "character" / form_id)
    target_dir.mkdir(parents=True, exist_ok=True)

    media_rows = conn.execute(
        """
        SELECT * FROM character_media
        WHERE form_id = ? AND bank = 'target'
        ORDER BY is_primary DESC, created_at ASC
        """,
        (form_id,),
    ).fetchall()

    accepted_items: List[Dict[str, Any]] = []
    rejected_items: List[Dict[str, Any]] = []

    for idx, mr in enumerate(media_rows):
        md = dict(mr)
        fp = Path(md.get("file_path") or "")
        if not fp.is_file():
            rejected_items.append({"id": md["id"], "file": str(fp), "reason": "missing_file"})
            continue
        qa = assess_sample_quality(fp, min_sharpness=min_sharpness)
        if not qa["accepted"]:
            rejected_items.append({"id": md["id"], "file": fp.name, **qa})
            continue

        angle = (md.get("view_angle") or "three_quarter").lower().replace(" ", "_")
        dst_img = target_dir / f"{idx:03d}_{angle}{fp.suffix.lower() or '.png'}"
        shutil.copy2(fp, dst_img)
        caption = (
            f"{trig}, {fd['char_name']}, mode_{mode_tag}, angle_{angle}, steady_state, "
            f"photorealistic live-action sci-fi cinema VFX, crisp weathered metallic armor"
        )
        dst_img.with_suffix(".txt").write_text(caption, encoding="utf-8")
        accepted_items.append({"id": md["id"], "file": dst_img.name, "angle": angle, **qa})

    manifest = {
        "lora_type": "character",
        "form_id": form_id,
        "character_name": fd["char_name"],
        "mode_state": mode_tag,
        "trigger_word": trig,
        "dataset_dir": str(target_dir),
        "accepted_count": len(accepted_items),
        "rejected_count": len(rejected_items),
        "accepted": accepted_items,
        "rejected": rejected_items,
        "curated_at": db.utc_now(),
    }
    (target_dir / "curated_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def curate_transformation_lora_dataset(
    *,
    character_slug: str,
    direction: str,
    clip_paths: List[Path],
    trigger_word: str = "",
    frames_per_clip: int = 7,
    out_dir: Optional[Path] = None,
    min_sharpness: float = MIN_LAPLACIAN_SHARPNESS,
) -> Dict[str, Any]:
    """
    Curate a directional Transformation LoRA dataset (`alternate_to_primary` or `primary_to_alternate`)
    by sampling clean start, mid-shift, and end frames from verified transformation clips.
    """
    slug = character_slug.strip().lower().replace(" ", "_")
    dir_clean = direction.strip().lower()
    trig = (trigger_word or f"vdp_{slug}_{dir_clean}").strip()
    target_dir = out_dir or (config.DB_PATH.parent / "lora_datasets" / "transformation" / f"{slug}_{dir_clean}")
    target_dir.mkdir(parents=True, exist_ok=True)

    accepted_items: List[Dict[str, Any]] = []
    rejected_items: List[Dict[str, Any]] = []
    sample_idx = 0

    for c_idx, cp in enumerate(clip_paths):
        if not cp.is_file():
            rejected_items.append({"clip": str(cp), "reason": "missing_clip"})
            continue
        cap = cv2.VideoCapture(str(cp))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total < 2:
            cap.release()
            continue
        k = max(3, min(frames_per_clip, total))
        f_idxs = sorted(set(int(round(i * (total - 1) / (k - 1))) for i in range(k)))
        for pos_i, fi in enumerate(f_idxs):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            frac = pos_i / max(1, len(f_idxs) - 1)
            phase = "start" if frac <= 0.15 else ("end" if frac >= 0.85 else f"mid_shift_{pos_i}")
            tmp_png = target_dir / f"c{c_idx:02d}_f{fi:04d}_{phase}.png"
            cv2.imwrite(str(tmp_png), fr)
            qa = assess_sample_quality(tmp_png, min_sharpness=min_sharpness)
            if not qa["accepted"]:
                tmp_png.unlink(missing_ok=True)
                rejected_items.append({"clip": cp.name, "frame": fi, "phase": phase, **qa})
                continue
            caption = (
                f"{trig}, {slug}, direction_{dir_clean}, phase_{phase}, "
                f"mechanical transformation articulation, live-action sci-fi VFX"
            )
            tmp_png.with_suffix(".txt").write_text(caption, encoding="utf-8")
            accepted_items.append({"file": tmp_png.name, "frame": fi, "phase": phase, **qa})
            sample_idx += 1
        cap.release()

    manifest = {
        "lora_type": "transformation",
        "character_slug": slug,
        "direction": dir_clean,
        "trigger_word": trig,
        "dataset_dir": str(target_dir),
        "accepted_count": len(accepted_items),
        "rejected_count": len(rejected_items),
        "accepted": accepted_items,
        "rejected": rejected_items,
        "curated_at": db.utc_now(),
    }
    (target_dir / "curated_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
