from __future__ import annotations

import json
import re
import shutil
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2 as cv
import numpy as np

from . import config, db, local_flow_vfx, media

STYLE_BANK_VFX_DIR = config.DB_PATH.parent / "style_bank" / "vfx_plates"
MIN_HARVEST_EDGE_SCORE = 0.45
MAX_PLATES_PER_JOB = 12


def _measure_clip_luma(source_mp4: Path, sample_count: int = 8) -> Tuple[int, float]:
    cap = cv.VideoCapture(str(source_mp4))
    if not cap.isOpened():
        return 0, 0.0
    try:
        total = int(cap.get(cv.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            return 0, 0.0
        idxs = sorted(set(int(round(i * (total - 1) / max(1, sample_count - 1))) for i in range(sample_count)))
        lumas: List[float] = []
        for idx in idxs:
            cap.set(cv.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                lumas.append(float(np.mean(cv.cvtColor(bgr, cv.COLOR_BGR2GRAY))))
        return total, round(float(np.mean(lumas)) if lumas else 0.0, 2)
    finally:
        cap.release()


def _inspect_frontier_scripts(job_dir: Path) -> Dict[str, Any]:
    """Detect reusable compositing techniques & material domain from a Frontier Code-VFX job directory."""
    code_blob = ""
    for pyf in sorted(job_dir.glob("*.py")):
        if pyf.name == "vfx_tools.py":
            continue
        try:
            code_blob += "\n" + pyf.read_text(encoding="utf-8", errors="replace")
        except Exception:
            pass
    low = code_blob.lower()
    nat_hits = sum(1 for w in ("basalt", "volcanic", "rock", "mountain", "canyon", "cliff", "terrain", "fossil", "lava") if w in low)
    ind_hits = sum(1 for w in ("gunmetal", "bridge", "console", "hologram", "warship", "rivet", "chamber") if w in low)
    mat_domain = "natural_terrain" if nat_hits > ind_hits else ("industrial_tech" if ind_hits > 0 else "mixed")
    return {
        "has_3d_lut": ("ckdtree" in low) or ("lut" in low and "lookup" in low),
        "has_jacobian_check": ("sobel" in low and "det" in low),
        "has_inpainting": ("distancetransformwithlabels" in low) or ("inpaint" in low),
        "has_static_bg_hold": ("inpaint_telea" in low) or ("styled_keyframe" in low and ("clean=" in low or "opening=" in low or "base=" in low)),
        "has_template_align": ("matchtemplate" in low),
        "has_rigid_part_track": ("getaffinetransform" in low) or ("getrotationmatrix2d" in low),
        "has_dark_holdout": ("holdout" in low) or ("spill" in low) or ("dark=" in low),
        "has_emissive_mattes": ("redlight" in low) or ("hologram" in low) or ("chroma matte" in low) or ("cyan=" in low) or ("purple=" in low),
        "has_bloom": ("emission" in low) or ("gaussianblur" in low and "blur(" in low),
        "has_dis_flow": ("disopticalflow" in low) or ("calcopticalflow" in low),
        "material_domain": mat_domain,
    }


def diagnose_local_vs_frontier(
    conn,
    *,
    chunk_id: Optional[str],
    frontier_job_dir: Path,
) -> Dict[str, Any]:
    """
    Paired Failure-vs-Success Automated Learner:
    Whenever Frontier Code-VFX rescues a chunk that already has an earlier `local_vfx` take,
    quantitatively compare Local vs Frontier on Lab palette drift from f0 and static-region
    stability so the automated learning ledger records *why* Local failed and *what* fixed it.
    """
    if not chunk_id:
        return {}
    row = conn.execute(
        """
        SELECT id, version, params_json FROM video_takes
        WHERE chunk_id = ? AND model_id = 'local_vfx'
        ORDER BY version DESC LIMIT 1
        """,
        (chunk_id,),
    ).fetchone()
    if not row:
        return {}
    p = db.parse_json_col(row["params_json"], {})
    local_dir = Path(str(p.get("vfx_job_dir") or ""))
    if not (local_dir / "rendered").is_dir() or not (frontier_job_dir / "rendered").is_dir():
        return {}

    dec_dir = frontier_job_dir / "decoded"
    f_files = sorted((frontier_job_dir / "rendered").glob("*.png"))
    l_files = sorted((local_dir / "rendered").glob("*.png"))
    n = min(len(f_files), len(l_files))
    if n < 4:
        return {}

    sample_idxs = sorted(set([0, n // 3, (2 * n) // 3, n - 1]))
    l0 = cv.imread(str(l_files[0]))
    f0 = cv.imread(str(f_files[0]))
    s0 = cv.imread(str(dec_dir / f"{0:06d}.png")) if (dec_dir / f"{0:06d}.png").is_file() else None
    if l0 is None or f0 is None:
        return {}
    l0_rgb = cv.cvtColor(l0, cv.COLOR_BGR2RGB)
    f0_rgb = cv.cvtColor(f0, cv.COLOR_BGR2RGB)
    h, w = f0.shape[:2]

    l_drifts: List[float] = []
    f_drifts: List[float] = []
    l_static_diffs: List[float] = []
    f_static_diffs: List[float] = []

    for idx in sample_idxs[1:]:
        li = cv.imread(str(l_files[idx]))
        fi = cv.imread(str(f_files[idx]))
        if li is None or fi is None:
            continue
        if li.shape[:2] != (h, w):
            li = cv.resize(li, (w, h), interpolation=cv.INTER_AREA)
        if l0.shape[:2] != (h, w):
            l0_r = cv.resize(l0, (w, h), interpolation=cv.INTER_AREA)
        else:
            l0_r = l0

        l_drifts.append(1.0 - local_flow_vfx._compute_lab_palette_similarity(l0_rgb, cv.cvtColor(li, cv.COLOR_BGR2RGB)))
        f_drifts.append(1.0 - local_flow_vfx._compute_lab_palette_similarity(f0_rgb, cv.cvtColor(fi, cv.COLOR_BGR2RGB)))

        if s0 is not None and (dec_dir / f"{idx:06d}.png").is_file():
            si = cv.imread(str(dec_dir / f"{idx:06d}.png"))
            if si is not None:
                s0_r = cv.resize(s0, (w, h), interpolation=cv.INTER_AREA) if s0.shape[:2] != (h, w) else s0
                si_r = cv.resize(si, (w, h), interpolation=cv.INTER_AREA) if si.shape[:2] != (h, w) else si
                static_mask = np.max(np.abs(si_r.astype(np.int16) - s0_r.astype(np.int16)), axis=2) < 10
                if int(np.count_nonzero(static_mask)) > (h * w * 0.15):
                    l_static_diffs.append(float(np.mean(np.abs(li.astype(np.float32) - l0_r.astype(np.float32))[static_mask])))
                    f_static_diffs.append(float(np.mean(np.abs(fi.astype(np.float32) - f0.astype(np.float32))[static_mask])))

    l_drift = round(float(np.mean(l_drifts)), 4) if l_drifts else 0.0
    f_drift = round(float(np.mean(f_drifts)), 4) if f_drifts else 0.0
    l_sdiff = round(float(np.mean(l_static_diffs)), 2) if l_static_diffs else 0.0
    f_sdiff = round(float(np.mean(f_static_diffs)), 2) if f_static_diffs else 0.0

    causes: List[str] = []
    if l_drift - f_drift >= 0.15:
        causes.append("local_palette_material_drift")
    if l_sdiff - f_sdiff >= 12.0:
        causes.append("local_static_background_instability")

    return {
        "compared_local_take_id": row["id"],
        "compared_local_job_dir": str(local_dir),
        "local_palette_drift_from_f0": l_drift,
        "frontier_palette_drift_from_f0": f_drift,
        "local_static_bg_diff": l_sdiff,
        "frontier_static_bg_diff": f_sdiff,
        "diagnosed_causes": causes,
    }


def _discover_job_plates(job_dir: Path) -> List[Tuple[int, Path]]:
    """Find rendered plate PNGs in a Frontier VFX job dir and pair them with their frame index."""
    pat = re.compile(r"^(?:plate|a|fix|ring|anchor_?f?)(\d+)\.png$", re.IGNORECASE)
    # Prefer pre-rendered approved anchors > fix/ring > plate > base a*
    priority = {"pre": 4, "fix": 3, "ring": 3, "plate": 2, "anchor": 2, "a": 1}
    by_frame: Dict[int, Tuple[int, Path]] = {}

    candidates: List[Tuple[Path, Optional[int]]] = [(p, None) for p in job_dir.glob("*.png")]
    if (job_dir / "anchors").is_dir():
        candidates.extend((p, None) for p in (job_dir / "anchors").glob("*.png"))
    if (job_dir / "pre_rendered_anchors").is_dir():
        candidates.extend((p, 4) for p in (job_dir / "pre_rendered_anchors").glob("*.png"))

    for p, forced_prio in candidates:
        m = pat.match(p.name)
        if not m:
            continue
        fidx = int(m.group(1))
        prefix = re.match(r"^([a-zA-Z]+)", p.name).group(1).lower()  # type: ignore[union-attr]
        prio = forced_prio if forced_prio is not None else priority.get(prefix, 1)
        prev = by_frame.get(fidx)
        if prev is None or prio >= prev[0]:
            by_frame[fidx] = (prio, p)

    return [(fidx, pair[1]) for fidx, pair in sorted(by_frame.items())]


def distill_frontier_vfx_job(
    conn,
    *,
    project_id: str,
    chunk_id: Optional[str],
    chunk_index: Optional[int],
    job_dir: Path,
    source_mp4: Path,
    provider: str = "openai",
    model_id: str = "astra_vfx",
    scene_type: str = "",
    motion_intensity: str = "",
    camera_motion: str = "",
    style_trigger: str = "",
) -> Dict[str, Any]:
    """
    Post-run Frontier -> Local Distillation Hook:
      1. Extracts a durable shot recipe (shot metrics + plate spacing + techniques) into SQLite.
      2. Harvests verified pixel-locked (edge_score >= 0.45) plates into `data/style_bank/vfx_plates/`
         so future Series Style LoRA retrains learn live-action environments, lighting, and VFX.
    """
    job_dir = Path(job_dir)
    source_mp4 = Path(source_mp4)
    vfx_job_id = job_dir.name
    now = db.utc_now()

    frame_count, mean_luma = _measure_clip_luma(source_mp4) if source_mp4.is_file() else (0, 0.0)
    chroma_shift = local_flow_vfx.detect_vfx_chroma_shift(source_mp4) if source_mp4.is_file() else 0.0
    techniques = _inspect_frontier_scripts(job_dir)
    plates = _discover_job_plates(job_dir)
    plate_count = len(plates)

    spacings = [plates[i + 1][0] - plates[i][0] for i in range(len(plates) - 1) if plates[i + 1][0] > plates[i][0]]
    median_spacing = round(float(statistics.median(spacings)), 2) if spacings else float(frame_count)
    recommended_preset = "cinema" if (plate_count >= 10 or (median_spacing > 0 and median_spacing <= 10.0)) else "standard"

    summary_file = job_dir / "astra_vfx_summary.txt"
    summary_text = summary_file.read_text(encoding="utf-8", errors="replace").strip()[:1000] if summary_file.is_file() else ""
    failure_diagnosis = diagnose_local_vs_frontier(conn, chunk_id=chunk_id, frontier_job_dir=job_dir)

    # Ensure column exists on older SQLite files
    cols = {r[1] for r in conn.execute("PRAGMA table_info(vfx_distilled_recipes)").fetchall()}
    if "failure_diagnosis_json" not in cols:
        conn.execute("ALTER TABLE vfx_distilled_recipes ADD COLUMN failure_diagnosis_json TEXT NOT NULL DEFAULT '{}'")

    existing = conn.execute(
        "SELECT id FROM vfx_distilled_recipes WHERE vfx_job_id = ?",
        (vfx_job_id,),
    ).fetchone()
    if existing:
        recipe_id = existing["id"]
        conn.execute(
            """
            UPDATE vfx_distilled_recipes
            SET scene_type = ?, motion_intensity = ?, camera_motion = ?, frame_count = ?,
                chroma_shift = ?, mean_luma = ?, plate_count = ?, median_plate_spacing = ?,
                recommended_preset = ?, techniques_json = ?, failure_diagnosis_json = ?, summary_text = ?
            WHERE id = ?
            """,
            (
                scene_type, motion_intensity, camera_motion, frame_count,
                chroma_shift, mean_luma, plate_count, median_spacing,
                recommended_preset, json.dumps(techniques), json.dumps(failure_diagnosis), summary_text, recipe_id,
            ),
        )
        conn.execute("DELETE FROM vfx_harvested_plates WHERE recipe_id = ?", (recipe_id,))
    else:
        recipe_id = db.new_id("vfxrec")
        conn.execute(
            """
            INSERT INTO vfx_distilled_recipes (
                id, project_id, chunk_id, chunk_index, vfx_job_id, provider, model_id,
                scene_type, motion_intensity, camera_motion, frame_count, chroma_shift,
                mean_luma, plate_count, median_plate_spacing, recommended_preset,
                techniques_json, failure_diagnosis_json, summary_text, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                recipe_id, project_id, chunk_id, chunk_index, vfx_job_id, provider, model_id,
                scene_type, motion_intensity, camera_motion, frame_count, chroma_shift,
                mean_luma, plate_count, median_spacing, recommended_preset,
                json.dumps(techniques), json.dumps(failure_diagnosis), summary_text, now,
            ),
        )

    # Harvest evenly spaced, pixel-locked plates (edge_score >= 0.45) into Style Bank
    decoded_dir = job_dir / "decoded"
    bank_dir = STYLE_BANK_VFX_DIR / project_id / vfx_job_id
    harvested = 0
    scored_plates: List[Tuple[float, int, Path, Path]] = []

    for fidx, plate_p in plates:
        src_p = decoded_dir / f"{fidx:06d}.png"
        if not src_p.is_file():
            continue
        try:
            score = float(media.compute_edge_alignment_score(src_p, plate_p))
        except Exception:
            score = 0.0
        if score >= MIN_HARVEST_EDGE_SCORE:
            scored_plates.append((score, fidx, src_p, plate_p))

    # Keep up to MAX_PLATES_PER_JOB highest-alignment plates spread across the clip
    if len(scored_plates) > MAX_PLATES_PER_JOB:
        step = max(1, len(scored_plates) // MAX_PLATES_PER_JOB)
        scored_plates = scored_plates[::step][:MAX_PLATES_PER_JOB]

    if scored_plates:
        bank_dir.mkdir(parents=True, exist_ok=True)
        for score, fidx, src_p, plate_p in scored_plates:
            dst_plate = bank_dir / f"plate_f{fidx:04d}.png"
            dst_src = bank_dir / f"src_f{fidx:04d}.png"
            shutil.copy2(plate_p, dst_plate)
            shutil.copy2(src_p, dst_src)
            trig = f"{style_trigger}, " if style_trigger else ""
            cap_txt = (
                f"{trig}live-action IMAX sci-fi film still, cinematic VFX environment and materials, "
                f"{scene_type.replace('_', ' ') or 'cinematic scene'}, weathered gunmetal, volumetric lighting, 35mm film grain"
            )
            dst_plate.with_suffix(".txt").write_text(cap_txt, encoding="utf-8")
            conn.execute(
                """
                INSERT INTO vfx_harvested_plates (
                    id, recipe_id, project_id, chunk_index, frame_index,
                    source_path, plate_path, edge_score, caption, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    db.new_id("vfxplt"),
                    recipe_id,
                    project_id,
                    chunk_index,
                    fidx,
                    str(dst_src),
                    str(dst_plate),
                    round(score, 4),
                    cap_txt,
                    now,
                ),
            )
            harvested += 1

    return {
        "recipe_id": recipe_id,
        "vfx_job_id": vfx_job_id,
        "plate_count": plate_count,
        "harvested_plates": harvested,
        "chroma_shift": chroma_shift,
        "mean_luma": mean_luma,
        "recommended_preset": recommended_preset,
        "techniques": techniques,
        "failure_diagnosis": failure_diagnosis,
    }


def match_best_vfx_recipe(
    conn,
    *,
    scene_type: str = "",
    chroma_shift: float = 0.0,
    mean_luma: float = 40.0,
    frame_count: int = 80,
) -> Optional[Dict[str, Any]]:
    """
    Find the closest proven Frontier VFX recipe in SQLite to auto-tune Local Flow-VFX v4
    (plate budget, density preset, and dark-holdout / emissive settings).
    """
    rows = conn.execute(
        "SELECT * FROM vfx_distilled_recipes ORDER BY created_at DESC LIMIT 60"
    ).fetchall()
    if not rows:
        return None

    best_row = None
    best_dist = 999.0
    st = str(scene_type or "").strip().lower()
    for r in rows:
        d = dict(r)
        dist = 0.0
        if st and str(d.get("scene_type") or "").strip().lower() != st:
            dist += 0.45
        dist += abs(float(d.get("chroma_shift") or 0.0) - float(chroma_shift)) * 1.6
        dist += abs(float(d.get("mean_luma") or 40.0) - float(mean_luma)) / 120.0
        if dist < best_dist:
            best_dist = dist
            best_row = d

    if not best_row or best_dist > 0.85:
        return None

    rec_preset = str(best_row.get("recommended_preset") or "standard")
    rec_spacing = float(best_row.get("median_plate_spacing") or 20.0)
    if rec_preset == "cinema":
        rec_keys = min(18, max(8, int(round(max(1, frame_count) / max(6.0, min(14.0, rec_spacing))))))
    else:
        rec_keys = min(7, max(2, int(round(max(1, frame_count) / max(16.0, rec_spacing)))))

    return {
        "recipe_id": best_row["id"],
        "vfx_job_id": best_row["vfx_job_id"],
        "distance": round(best_dist, 4),
        "recommended_preset": rec_preset,
        "recommended_max_keys": rec_keys,
        "techniques": db.parse_json_col(best_row.get("techniques_json"), {}),
    }


def record_router_feedback(
    conn,
    *,
    project_id: str,
    chunk_id: str,
    chunk_index: Optional[int],
    selected_take_id: Optional[str],
    selected_model_id: str,
    scene_type: str = "",
    motion_intensity: str = "",
    camera_motion: str = "",
    frame_count: int = 0,
    chroma_shift: float = 0.0,
) -> str:
    """Record which engine won when the user activates a video take (Auto-Router feedback)."""
    fb_id = db.new_id("rfb")
    conn.execute(
        """
        INSERT INTO router_feedback_log (
            id, project_id, chunk_id, chunk_index, selected_take_id, selected_model_id,
            scene_type, motion_intensity, camera_motion, frame_count, chroma_shift, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            fb_id, project_id, chunk_id, chunk_index, selected_take_id, selected_model_id,
            scene_type, motion_intensity, camera_motion, int(frame_count), float(chroma_shift),
            db.utc_now(),
        ),
    )
    return fb_id
