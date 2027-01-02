from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple

import cv2
import httpx
import numpy as np

from . import characters_service, config, db, embedder, source_cutout, vision

VALID_SCOUT_ANGLES = ("front", "three_quarter", "side", "back", "closeup", "top", "wide")


def score_frame_sharpness_and_visibility(img_path: Path) -> Tuple[float, bool]:
    """
    Fast local OpenCV quality gate:
      - Rejects pitch-black/strobe-blackout frames (`is_usable = False`).
      - Computes Laplacian sharpness + contrast score in [0.0, 10.0].
    """
    arr = np.fromfile(str(img_path), dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return 0.0, False
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    active_ratio = float(np.mean(gray > 18))
    # Reject dark fades / strobe blackouts
    if mean_luma < 14.0 or active_ratio < 0.14:
        return 0.0, False

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Severely motion-blurred frames have very low Laplacian variance
    if lap_var < 18.0:
        return round(min(2.0, lap_var / 10.0), 2), False

    std_contrast = float(np.std(gray))
    sharp_norm = min(1.0, np.log1p(lap_var) / np.log1p(650.0))
    contrast_norm = min(1.0, std_contrast / 65.0)
    score_10 = round(float(10.0 * (0.72 * sharp_norm + 0.28 * contrast_norm)), 2)
    return score_10, True


def extract_sharp_scout_frames(
    chunk: Dict[str, Any],
    work_dir: Path,
    *,
    frames_per_chunk: int = 3,
) -> List[Dict[str, Any]]:
    """
    Extract up to `frames_per_chunk` candidate frames (start / mid / end) from a chunk clip
    (or fall back to source_keyframe_path), filter out blackouts and heavy motion blur,
    and return the top sharp, visually distinct frames sorted by sharpness descending.
    """
    out_dir = work_dir / f"chk_{chunk['chunk_index']:04d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates: List[Dict[str, Any]] = []

    clip_path_str = chunk.get("source_clip_av_path") or chunk.get("source_clip_raw_path") or ""
    clip_path = Path(clip_path_str) if clip_path_str else None
    extracted_paths: List[Tuple[int, Path]] = []

    if clip_path and clip_path.is_file():
        cap = cv2.VideoCapture(str(clip_path))
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total > 0:
                if frames_per_chunk <= 1 or total <= 2:
                    sample_idxs = [min(total - 1, max(0, int(chunk.get("keyframe_frame_offset") or 0)))]
                else:
                    # Sample cleanly inside [8%, 92%] to avoid cut-boundary fade frames
                    sample_idxs = sorted(
                        set(
                            int(round(t))
                            for t in np.linspace(max(0, int(total * 0.08)), max(0, int(total * 0.92)), frames_per_chunk)
                        )
                    )
                for fidx in sample_idxs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        fp = out_dir / f"f_{fidx:05d}.png"
                        ok_e, buf = cv2.imencode(".png", frame)
                        if ok_e:
                            fp.write_bytes(buf.tobytes())
                            extracted_paths.append((fidx, fp))
        finally:
            cap.release()

    if not extracted_paths:
        kf_str = chunk.get("source_keyframe_path") or ""
        if kf_str and Path(kf_str).is_file():
            fp = out_dir / "f_kf.png"
            shutil.copy2(Path(kf_str), fp)
            extracted_paths.append((int(chunk.get("keyframe_frame_offset") or 0), fp))

    # Filter blackouts / blur and deduplicate near-identical static frames
    kept_small: List[np.ndarray] = []
    for fidx, fp in extracted_paths:
        sharp_score, usable = score_frame_sharpness_and_visibility(fp)
        if not usable:
            continue
        arr = np.fromfile(str(fp), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        small = cv2.resize(img, (96, 72), interpolation=cv2.INTER_AREA).astype(np.float32)
        if any(float(np.mean(np.abs(small - prev))) < 5.0 for prev in kept_small):
            continue
        kept_small.append(small)
        candidates.append(
            {
                "frame_offset": fidx,
                "path": fp,
                "sharpness_score": sharp_score,
            }
        )

    candidates.sort(key=lambda x: x["sharpness_score"], reverse=True)
    return candidates[:2]


def _extract_json_block(raw_text: str) -> Dict[str, Any]:
    txt = (raw_text or "").strip()
    if "```" in txt:
        parts = txt.split("```")
        for p in parts:
            p_clean = p.strip()
            if p_clean.startswith("json"):
                p_clean = p_clean[4:].strip()
            if p_clean.startswith("{") and p_clean.endswith("}"):
                txt = p_clean
                break
    start = txt.find("{")
    end = txt.rfind("}")
    if start >= 0 and end > start:
        txt = txt[start : end + 1]
    return json.loads(txt)


async def scout_frame_with_vision(
    frame_path: Path,
    target_catalog: List[Dict[str, Any]],
    *,
    vision_url: str,
    vision_model: str,
    timeout_sec: float = 90.0,
    reference_images: Optional[List[Dict[str, Any]]] = None,
    grounded_base_mode: bool = False,
) -> List[Dict[str, Any]]:
    """
    Ask local vLLM Vision (qwen3-vl-32b-nvfp4) to inspect one sharp episode frame,
    locate unobstructed subjects (Characters/Modes, Ships, Bases, Props), classify their
    camera view angle, and score confidence + suitability for Source Reference Bank use.
    When `reference_images` are provided (visual anchors for scoped target forms), Vision
    performs direct visual matching against the reference thumbnails rather than text-only guessing.
    """
    b64_img = await asyncio.to_thread(vision._encode_image_b64, frame_path, 960, 88)

    ref_content_blocks: List[Dict[str, Any]] = []
    ref_notes: List[str] = []
    for r_idx, rinfo in enumerate((reference_images or [])[:2], start=1):
        rp = Path(str(rinfo.get("path") or ""))
        if rp.is_file():
            b64_ref = await asyncio.to_thread(vision._encode_image_b64, rp, 512, 85)
            ref_notes.append(
                f"Reference Image {r_idx}: visual design anchor for form_id=\"{rinfo.get('form_id')}\" ({rinfo.get('label')})"
            )
            ref_content_blocks.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_ref}"}}
            )

    catalog_lines: List[str] = []
    for item in target_catalog:
        missing_str = ", ".join(item.get("missing_angles") or []) or "all covered (only upgrade if >=9/10)"
        dna = f" | Source Style DNA: {item['source_style_notes']}" if item.get("source_style_notes") else ""
        catalog_lines.append(
            f"- form_id=\"{item['form_id']}\" | category={item['entity_category']} | "
            f"name=\"{item['character_name']} — {item['form_name']}\" ({item['form_type']}) | "
            f"desc: {item['source_description']}{dna} | missing_angles: [{missing_str}]"
        )
    catalog_text = "\n".join(catalog_lines) if catalog_lines else "(No registered entities yet — detect notable characters/ships/bases as form_id=null.)"

    system_prompt = (
        "You are a precision VFX Source Reference Scout for an animation remaster pipeline. "
        "Your job is to inspect a single source episode frame and identify clean, well-framed subjects "
        "(characters in specific looks such as Primary / Alternate (1) / Creature / Variant, "
        "ships, bases, or props) that can populate Source Reference Sheets.\n"
        "Return STRICT JSON ONLY with this schema:\n"
        "{\n"
        '  "detections": [\n'
        "    {\n"
        '      "form_id": "matching form_id from catalog, or null if unregistered/uncertain",\n'
        '      "label": "Short entity & mode name",\n'
        '      "entity_category": "character" | "ship" | "base" | "prop",\n'
        '      "view_angle": "front" | "three_quarter" | "side" | "back" | "closeup" | "top" | "wide",\n'
        '      "bbox_2d": [x1, y1, x2, y2],\n'
        '      "suitability_score": 0.0 to 10.0,\n'
        '      "confidence": 0.0 to 1.0,\n'
        '      "occluded": false,\n'
        '      "has_text_overlay": false,\n'
        '      "other_characters_overlapping": false,\n'
        '      "description": "Brief visual appearance note in source art style"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- bbox_2d coordinates MUST be integers in [0, 1000] normalized space ([x1, y1, x2, y2]).\n"
        "- Only report clearly visible subjects occupying a meaningful part of the frame (skip tiny distant blobs).\n"
        "- Set has_text_overlay=true if ANY burnt-in text, opening credits, producer/writer names, or logos appear in or near the subject.\n"
        "- Set other_characters_overlapping=true if ANY other character's body, head, tail, or hand touches or overlaps this subject's bounding box.\n"
        "- Be strict on confidence: use >= 0.85 ONLY when you are certain of both the entity AND exact mode/form.\n"
        "- If you recognize the character/ship but are unsure of the exact look (e.g. Primary vs Alternate (1)), "
        "set confidence between 0.50 and 0.78 so a human can triage it.\n"
        "- Set suitability_score >= 7.5 only for crisp, well-lit, unobstructed reference-grade angles."
    )

    ref_header = ""
    if ref_notes:
        ref_header = (
            "Visual Reference Anchors attached BEFORE the candidate episode frame:\n"
            + "\n".join(f"- {n}" for n in ref_notes)
            + "\nCompare the FINAL image (the candidate episode frame) visually against these references "
              "and against the full catalog below. ONLY output bboxes for the FINAL candidate episode frame.\n\n"
        )

    grounded_rule = ""
    if grounded_base_mode:
        grounded_rule = (
            "\n- GROUNDED BASE EXTERIOR STRICT FILTER: The user is scouting a STATIONARY, CRASHED/LANDED "
            "base exterior at rest on terrain/canyon. DO NOT match outer-space, starfield, nebula, orbit, "
            "or mid-flight ship shots (output empty detections for space/flying shots). DO NOT match empty "
            "canyon/landscape frames where the actual ship/base hull is absent or tiny (< 10% of the frame)."
        )

    user_prompt = (
        f"{ref_header}"
        "Registered World & Cast Catalog:\n"
        f"{catalog_text}\n\n"
        f"Inspect the candidate episode frame (the final attached image) and output the strict JSON detections list.{grounded_rule}"
    )

    base = vision_url.rstrip("/")
    url = f"{base}/v1/chat/completions"
    user_content: List[Dict[str, Any]] = [{"type": "text", "text": user_prompt}]
    user_content.extend(ref_content_blocks)
    user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}})
    body = {
        "model": vision_model,
        "temperature": 0.1,
        "max_tokens": 1100,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": user_content,
            },
        ],
    }
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_sec, connect=15.0)) as client:
        resp = await client.post(url, json=body)
        resp.raise_for_status()
        data = resp.json()
        content = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
        parsed = _extract_json_block(content)
        dets = parsed.get("detections") if isinstance(parsed, dict) else []
        return dets if isinstance(dets, list) else []


async def verify_crop_matches_anchor(
    anchor_path: Path,
    crop_path: Path,
    entity_label: str,
    *,
    vision_url: str,
    vision_model: str,
    grounded_base_mode: bool = False,
    timeout_sec: float = 45.0,
) -> Tuple[bool, float, str]:
    """
    2nd-pass Crop-Level Visual Verification:
    Compare the actual cropped candidate (Image 2) directly against the form's verified
    primary anchor (Image 1) so unrelated robots, duels, or empty canyon rocks are rejected
    before entering the Source Reference Bank.
    """
    try:
        b64_anchor = await asyncio.to_thread(vision._encode_image_b64, anchor_path, 512, 85)
        b64_crop = await asyncio.to_thread(vision._encode_image_b64, crop_path, 512, 85)
        extra_rule = (
            " Image 1 is a stationary crashed/grounded base/starship exterior. "
            "Different camera angles or elevations (e.g., wide aerial chasm view, bow close-up, or low-angle "
            "underside view looking up at the same hull) STILL COUNT as same_subject=true. "
            "Set same_subject=false ONLY if Image 2 is primarily a robot/character close-up, a character duel, "
            "an outer-space flying shot, or empty canyon rocks without the ship/base hull visible."
            if grounded_base_mode
            else ""
        )
        sys_p = (
            "You are a strict VFX visual continuity verifier. Compare Image 1 (verified reference anchor) "
            "and Image 2 (candidate crop). Return STRICT JSON ONLY:\n"
            '{"same_subject": true/false, "confidence": 0.0..1.0, "reason": "short 1-sentence explanation"}'
            + extra_rule
        )
        usr_p = (
            f"Target entity: {entity_label}.\n"
            "Does Image 2 clearly depict the EXACT SAME entity/structure as Image 1 (from the same or another camera angle)?"
        )
        url = f"{vision_url.rstrip('/')}/v1/chat/completions"
        body = {
            "model": vision_model,
            "temperature": 0.0,
            "max_tokens": 180,
            "messages": [
                {"role": "system", "content": sys_p},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": usr_p},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_anchor}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_crop}"}},
                    ],
                },
            ],
        }
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_sec, connect=15.0)) as client:
            resp = await client.post(url, json=body)
            resp.raise_for_status()
            content = (((resp.json().get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
            parsed = _extract_json_block(content)
            same = bool(parsed.get("same_subject", False))
            conf = float(parsed.get("confidence", 0.0))
            reason = str(parsed.get("reason") or "")
            return (same and conf >= 0.65), conf, reason
    except Exception as exc:
        return True, 0.5, f"verify_skipped: {exc}"


def check_crop_lighting_quality(crop_path: Path) -> Tuple[bool, float, float]:
    """
    Reject severely underexposed / low-light subject crops (e.g. pitch-dark Marauder bridge shadows)
    by measuring luminance strictly on the subject pixels (excluding neutral #808080 cutout backdrop).
    Returns `(is_well_lit, mean_luma, p90_luma)`.
    """
    try:
        arr = np.fromfile(str(crop_path), dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return False, 0.0, 0.0
        # Exclude flat neutral grey studio cutout backdrop (~128,128,128)
        bg_dist = np.max(np.abs(bgr.astype(np.int16) - 128), axis=2)
        fg_mask = bg_dist > 10
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        vals = gray[fg_mask] if int(np.count_nonzero(fg_mask)) >= 64 else gray.reshape(-1)
        mean_luma = float(np.mean(vals))
        p90_luma = float(np.percentile(vals, 90))
        is_ok = not (mean_luma < 38.0 and p90_luma < 72.0)
        return is_ok, round(mean_luma, 1), round(p90_luma, 1)
    except Exception:
        return True, 100.0, 140.0


def _check_sibling_cast_collision(
    conn: Any,
    *,
    series_name: str,
    target_form_id: str,
    candidate_vec: Optional[List[float]],
) -> Optional[Tuple[str, float, float]]:
    """
    Cross-check a candidate Source Bank crop's DINOv2 embedding against `target_form_id` AND every
    other registered form in `series_name`. If the crop matches a DIFFERENT character (e.g. Dreadlord
    Primary instead of Arachnox Primary) significantly better, return `(other_form_id, sim_other, sim_self)`.
    """
    if not candidate_vec:
        return None
    rows = conn.execute(
        """
        SELECT cm.form_id, cm.embedding_json
        FROM character_media cm
        JOIN character_forms cf ON cf.id = cm.form_id
        JOIN characters c ON c.id = cf.character_id
        WHERE lower(c.series_name) = lower(?)
          AND cm.bank = 'source'
          AND cm.is_sheet = 0
          AND cm.embedding_json IS NOT NULL
        """,
        (series_name,),
    ).fetchall()
    sim_self = 0.0
    best_other_fid: Optional[str] = None
    best_other_sim = 0.0
    for r in rows:
        vec = db.parse_json_col(r["embedding_json"], None)
        if not vec or len(vec) != len(candidate_vec):
            continue
        sim = float(embedder.cosine_similarity(candidate_vec, vec))
        if r["form_id"] == target_form_id:
            if sim > sim_self:
                sim_self = sim
        else:
            if sim > best_other_sim:
                best_other_sim = sim
                best_other_fid = r["form_id"]

    if best_other_fid:
        if sim_self > 0.0 and best_other_sim >= 0.72 and best_other_sim >= sim_self + 0.06:
            return best_other_fid, round(best_other_sim, 3), round(sim_self, 3)
        if sim_self == 0.0 and best_other_sim >= 0.78:
            return best_other_fid, round(best_other_sim, 3), 0.0
    return None


def _bbox_iou(a: Optional[List[int]], b: Optional[List[int]]) -> float:
    if not a or not b or len(a) != 4 or len(b) != 4:
        return 0.0
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter) / float(area_a + area_b - inter)


def _char_storage_dir(series_name: str, form_id: str) -> Path:
    slug = "".join(ch if ch.isalnum() else "_" for ch in series_name.lower()).strip("_") or "default_series"
    d = config.PROJECTS_DIR / "_character_vault" / slug / form_id
    d.mkdir(parents=True, exist_ok=True)
    return d


async def run_source_scout_for_project(
    project_id: str,
    *,
    form_ids: Optional[List[str]] = None,
    chunk_ids: Optional[List[str]] = None,
    include_series_pool: bool = True,
    frames_per_chunk: int = 3,
    auto_fill_threshold: float = 0.85,
    triage_min_threshold: float = 0.45,
    max_chunks: int = 120,
    auto_stitch_source_sheets: bool = True,
    progress_cb: Optional[Callable[[int, int, str], Awaitable[None]]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    vision_caller: Optional[Callable[..., Awaitable[List[Dict[str, Any]]]]] = None,
) -> Dict[str, Any]:
    """
    Milestone 2 Automated Shot-Scout Engine:
      1. Builds the target catalog of active/selected forms + their missing Source angle slots.
      2. Scans episode chunks with fast OpenCV sharpness/blackout filtering.
      3. Evaluates sharp frames via local Vision (qwen3-vl-32b-nvfp4).
      4. Auto-fills high-confidence (>= 0.85) clean shots into Source Reference Bank.
      5. Routes uncertain (0.45..0.85) or unknown detections straight to Triage Inbox.
      6. Auto-stitches updated multi-angle Source Reference Sheets for improved scene recognition.
    """
    call_vision = vision_caller or scout_frame_with_vision

    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise ValueError(f"Project {project_id} not found")
        series_name = characters_service.get_project_series_name(conn, project_id)
        bible = characters_service.hydrate_series_characters(conn, project_id)

        # Build catalog of target forms to scout
        selected_set = set(form_ids or [])
        target_catalog: List[Dict[str, Any]] = []
        full_vlm_catalog: List[Dict[str, Any]] = []
        valid_form_ids: Set[str] = set()
        form_info_map: Dict[str, Dict[str, Any]] = {}

        for ch in bible["characters"]:
            for frm in ch["forms"]:
                valid_form_ids.add(frm["id"])
                cov = frm.get("source_coverage") or {}
                info = {
                    "form_id": frm["id"],
                    "character_id": ch["id"],
                    "character_name": ch["name"],
                    "entity_category": ch.get("entity_category") or "character",
                    "form_name": frm["name"],
                    "form_type": frm["form_type"],
                    "source_description": frm.get("source_description") or f"{ch['name']} ({frm['name']})",
                    "source_style_notes": frm.get("source_style_notes") or "",
                    "missing_angles": list(cov.get("missing_angles") or []),
                    "required_angles": list(cov.get("required_angles") or []),
                }
                form_info_map[frm["id"]] = info
                full_vlm_catalog.append(info)
                if selected_set:
                    if frm["id"] in selected_set:
                        target_catalog.append(info)
                elif frm.get("in_active_cast"):
                    target_catalog.append(info)

        # Fallback to all series forms if active cast is empty
        if not target_catalog:
            target_catalog = list(form_info_map.values())
        # CRITICAL ANTI-CONFIRMATION-BIAS FIX:
        # Always give Qwen3-VL the FULL series cast catalog (not just 1 character!) so it can
        # accurately identify Dreadlord/Raptorix/Apex/ships as themselves instead of forcing
        # unrelated characters into the single selected form! We still filter saved crops to `selected_set`.
        vlm_catalog = full_vlm_catalog if full_vlm_catalog else target_catalog

        # Select chunks to scan (supports concurrent Multi-Episode Series Pool scanning across Ep. 1 + Ep. 2+)
        pool_project_ids = [project_id]
        if include_series_pool and not chunk_ids and series_name and series_name.lower() != "default series":
            sib_rows = conn.execute(
                "SELECT id FROM projects WHERE lower(series_name) = lower(?) AND id != ? ORDER BY COALESCE(season_num, 1) ASC, COALESCE(episode_num, 999) ASC, created_at ASC",
                (series_name, project_id),
            ).fetchall()
            for sr in sib_rows:
                pool_project_ids.append(sr["id"])

        # Determine series intro end timestamp (from reuse_master_intro chunks or series_intros)
        # so opening intro flashes on Episode 1 (#0000-#0035) are also skipped during scouting!
        intro_end_sec = 0.0
        if not chunk_ids and len(pool_project_ids) >= 1:
            pph = ",".join("?" for _ in pool_project_ids)
            ir = conn.execute(
                f"SELECT MAX(end_sec) AS max_e FROM chunks WHERE project_id IN ({pph}) AND processing_policy = 'reuse_master_intro'",
                pool_project_ids,
            ).fetchone()
            if ir and ir["max_e"]:
                intro_end_sec = float(ir["max_e"])
            else:
                sr_int = conn.execute(
                    "SELECT MAX(duration_sec) AS max_d FROM series_intros WHERE lower(series_name) = lower(?)",
                    (series_name,),
                ).fetchone()
                if sr_int and sr_int["max_d"]:
                    intro_end_sec = float(sr_int["max_d"])

        if chunk_ids:
            ph = ",".join("?" for _ in chunk_ids)
            c_rows = conn.execute(
                f"SELECT * FROM chunks WHERE project_id = ? AND id IN ({ph}) ORDER BY chunk_index ASC",
                [project_id, *chunk_ids],
            ).fetchall()
            chunks = [dict(r) for r in c_rows]
        elif len(pool_project_ids) > 1:
            by_proj: List[List[Dict[str, Any]]] = []
            for pid_item in pool_project_ids:
                p_chunks = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM chunks WHERE project_id = ? AND COALESCE(processing_policy, 'render') = 'render' ORDER BY chunk_index ASC",
                        (pid_item,),
                    ).fetchall()
                    if not (intro_end_sec > 5.0 and float(r["end_sec"] or 0.0) <= intro_end_sec + 0.25)
                ]
                if p_chunks:
                    by_proj.append(p_chunks)
            # Round-robin interleave episodes so concurrent Ep. 1 + Ep. 2 both get scouted within max_chunks
            chunks = []
            max_len = max((len(lst) for lst in by_proj), default=0)
            for pos in range(max_len):
                for lst in by_proj:
                    if pos < len(lst):
                        chunks.append(lst[pos])
        else:
            c_rows = conn.execute(
                "SELECT * FROM chunks WHERE project_id = ? AND COALESCE(processing_policy, 'render') = 'render' ORDER BY chunk_index ASC",
                (project_id,),
            ).fetchall()
            chunks = [
                dict(r)
                for r in c_rows
                if not (intro_end_sec > 5.0 and float(r["end_sec"] or 0.0) <= intro_end_sec + 0.25)
            ]

        grounded_base_mode = False
        if selected_set and not chunk_ids:
            fph = ",".join("?" for _ in selected_set)
            prio_rows = conn.execute(
                f"SELECT DISTINCT chunk_id FROM chunk_character_forms WHERE form_id IN ({fph})",
                list(selected_set),
            ).fetchall()
            sight_rows = conn.execute(
                f"""
                SELECT DISTINCT chunk_id FROM character_sightings
                WHERE resolved_form_id IN ({fph}) OR predicted_form_id IN ({fph})
                """,
                [*list(selected_set), *list(selected_set)],
            ).fetchall()
            # Also prioritize chunks whose scene_description mentions the character/ship name OR generic archetype synonyms!
            _SPECIES_SYNONYMS: Dict[str, Tuple[str, ...]] = {
                "arachne": ("spider", "arachnid"),
                "stinger": ("scorpion", "wasp"),
                "kestrel": ("falcon", "hawk", "avian"),
                "prowler": ("panther", "tiger", "cheetah"),
                "vanguard": ("starship", "spacecraft", "vessel", "base"),
            }
            name_tokens: Set[str] = set()
            wants_ship_or_base = False
            grounded_base_mode = False
            for fid in selected_set:
                if fid in form_info_map:
                    fi_d = form_info_map[fid]
                    tok = (fi_d["character_name"] or "").strip().lower().split()[0]
                    if len(tok) >= 4:
                        name_tokens.add(tok)
                        name_tokens.update(_SPECIES_SYNONYMS.get(tok, ()))
                    cat = (fi_d.get("entity_category") or "").lower()
                    fn_lc = (fi_d.get("form_name") or "").lower()
                    desc_lc = (fi_d.get("source_description") or "").lower()
                    if cat in ("ship", "base") or any(k in fn_lc for k in ("exterior", "base", "ship")):
                        wants_ship_or_base = True
                        name_tokens.update(("starship", "spacecraft", "spaceship", "crashed", "wreckage", "base", "lodged", "landed"))
                    if any(k in fn_lc or k in desc_lc for k in ("base exterior", "crashed", "landed", "at rest", "lodged", "wedged")):
                        grounded_base_mode = True
            desc_ids: Set[str] = set()
            for tok in name_tokens:
                d_rows = conn.execute(
                    "SELECT DISTINCT chunk_id FROM chunk_analyses WHERE lower(scene_description) LIKE ?",
                    (f"%{tok}%",),
                ).fetchall()
                desc_ids.update(r["chunk_id"] for r in d_rows)
            if wants_ship_or_base:
                st_rows = conn.execute(
                    "SELECT DISTINCT chunk_id FROM chunk_analyses WHERE scene_type = 'vehicle_or_ship'"
                ).fetchall()
                desc_ids.update(r["chunk_id"] for r in st_rows)

            # When scouting a grounded/crashed Base Exterior, exclude outer-space / mid-flight chunks
            # AND exclude character_shot duels/close-ups that don't explicitly describe a ship/starship!
            space_exclude_ids: Set[str] = set()
            if grounded_base_mode:
                sp_rows = conn.execute(
                    """
                    SELECT chunk_id, scene_type,
                           lower(COALESCE(scene_description, '') || ' ' || COALESCE(lighting_and_setting, '')) AS blob
                    FROM chunk_analyses
                    """
                ).fetchall()
                space_cues = ("deep space", "starfield", "star-filled", "nebula", "in orbit", "in space", "mid-flight", "outer space", "flying through space")
                dynamic_ship_words = {"starship", "spacecraft", "spaceship", "wreckage", "hull", "crashed ship", "landed", "base", "vessel"}
                for fid in selected_set:
                    if fid in form_info_map:
                        cname_tok = (form_info_map[fid].get("character_name") or "").strip().lower()
                        if len(cname_tok) >= 4:
                            dynamic_ship_words.add(cname_tok)
                for sr in sp_rows:
                    b = sr["blob"] or ""
                    st_t = str(sr["scene_type"] or "")
                    if any(sc in b for sc in space_cues):
                        space_exclude_ids.add(sr["chunk_id"])
                    elif st_t == "character_shot" and not any(sw in b for sw in dynamic_ship_words):
                        space_exclude_ids.add(sr["chunk_id"])
                chunks = [c for c in chunks if c["id"] not in space_exclude_ids]

            prio_ids = ({r["chunk_id"] for r in prio_rows} | {r["chunk_id"] for r in sight_rows} | desc_ids) - space_exclude_ids
            chunks.sort(key=lambda c: (0 if c["id"] in prio_ids else 1, c["chunk_index"]))

        # Build up to 2 visual reference anchors strictly from the EXACT target form itself
        # (never borrow a sibling form from a different setting, e.g. in-space Exterior -> crashed Base Exterior)
        scoped_ref_images: List[Dict[str, Any]] = []
        primary_anchor_by_form: Dict[str, Path] = {}
        if selected_set and len(selected_set) <= 2:
            for fid in selected_set:
                fi_d = form_info_map.get(fid)
                if not fi_d:
                    continue
                m_row = conn.execute(
                    """
                    SELECT file_path FROM character_media
                    WHERE form_id = ? AND is_sheet = 0
                    ORDER BY CASE bank WHEN 'source' THEN 0 ELSE 1 END, is_primary DESC, created_at DESC
                    LIMIT 1
                    """,
                    (fid,),
                ).fetchone()
                if m_row and m_row["file_path"] and Path(m_row["file_path"]).is_file():
                    ap = Path(m_row["file_path"])
                    primary_anchor_by_form[fid] = ap
                    scoped_ref_images.append(
                        {
                            "form_id": fid,
                            "label": f"{fi_d['character_name']} — {fi_d['form_name']}",
                            "path": str(ap),
                        }
                    )

        # DINOv2 Reverse-Image Priority Boost: when we already have a verified primary anchor for a
        # single scoped form, rank candidate chunks across Episode 1 + Episode 2 by visual similarity
        # to that anchor so other camera angles of the exact same subject surface first!
        if len(scoped_ref_images) == 1 and not chunk_ids and len(chunks) > 5:
            try:
                anchor_vec = embedder.compute_image_embedding(Path(scoped_ref_images[0]["path"]))
                if anchor_vec:
                    sim_map: Dict[str, float] = {}
                    for ch_it in chunks:
                        kfp = Path(ch_it.get("source_keyframe_path") or "")
                        if kfp.is_file():
                            cvec = embedder.compute_image_embedding(kfp)
                            if cvec and len(cvec) == len(anchor_vec):
                                sim_map[ch_it["id"]] = float(embedder.cosine_similarity(anchor_vec, cvec))
                    if sim_map:
                        chunks.sort(key=lambda c: (-sim_map.get(c["id"], -1.0), c["chunk_index"]))
            except Exception:
                pass

        chunks = chunks[: int(max_chunks)]

    vision_url = proj.get("vision_url") or config.DEFAULT_VISION_URL
    vision_model = proj.get("vision_model") or config.DEFAULT_VISION_MODEL

    proj_dir = config.PROJECTS_DIR / project_id
    scout_work_dir = proj_dir / "scout_cache"
    scout_work_dir.mkdir(parents=True, exist_ok=True)
    sightings_dir = proj_dir / "sightings"
    sightings_dir.mkdir(parents=True, exist_ok=True)

    auto_filled = 0
    triaged = 0
    chunks_scanned = 0
    frames_evaluated = 0
    consecutive_vision_errors = 0
    touched_form_ids: Set[str] = set()
    stitched_form_ids: List[str] = []

    total_chunks = len(chunks)
    for idx, ch in enumerate(chunks, start=1):
        if cancel_check and cancel_check():
            raise InterruptedError("Auto-Scout stopped by user")

        if progress_cb:
            await progress_cb(
                idx,
                max(1, total_chunks),
                f"Auto-Scout: Scanning chunk #{ch['chunk_index']:04d} ({idx}/{total_chunks}) — {auto_filled} filled · {triaged} triaged",
            )

        ch_owner_pid = str(ch.get("project_id") or project_id)
        ch_scout_dir = config.PROJECTS_DIR / ch_owner_pid / "scout_cache"
        ch_scout_dir.mkdir(parents=True, exist_ok=True)
        ch_sightings_dir = config.PROJECTS_DIR / ch_owner_pid / "sightings"
        ch_sightings_dir.mkdir(parents=True, exist_ok=True)

        sharp_frames = await asyncio.to_thread(
            extract_sharp_scout_frames,
            ch,
            ch_scout_dir,
            frames_per_chunk=frames_per_chunk,
        )
        chunks_scanned += 1
        if not sharp_frames:
            continue

        for fr_info in sharp_frames:
            if cancel_check and cancel_check():
                raise InterruptedError("Auto-Scout stopped by user")

            frame_path: Path = fr_info["path"]
            sharp_score: float = float(fr_info["sharpness_score"])
            try:
                if vision_caller is None:
                    dets = await scout_frame_with_vision(
                        frame_path,
                        vlm_catalog,
                        vision_url=vision_url,
                        vision_model=vision_model,
                        reference_images=scoped_ref_images or None,
                        grounded_base_mode=grounded_base_mode,
                    )
                else:
                    dets = await call_vision(
                        frame_path,
                        vlm_catalog,
                        vision_url=vision_url,
                        vision_model=vision_model,
                    )
                consecutive_vision_errors = 0
            except httpx.ConnectError as exc:
                raise RuntimeError(
                    f"Vision server unreachable at {vision_url} while scouting chunk #{ch['chunk_index']:04d}: {exc}"
                ) from exc
            except Exception as exc:
                consecutive_vision_errors += 1
                if consecutive_vision_errors >= 3:
                    raise RuntimeError(
                        f"Auto-Scout aborted after {consecutive_vision_errors} consecutive Vision errors (last: {exc})"
                    ) from exc
                continue
            frames_evaluated += 1

            for det in dets:
                if not isinstance(det, dict):
                    continue
                bbox = vision.sanitize_bbox_2d(det.get("bbox_2d"))
                if not bbox:
                    continue
                # Reject tiny distant subjects (< 4.5% of frame area, or < 5.5% for grounded base exteriors)
                box_area_frac = ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / 1_000_000.0
                min_area_frac = 0.055 if grounded_base_mode else 0.045
                if box_area_frac < min_area_frac:
                    continue

                raw_fid = det.get("form_id")
                fid = str(raw_fid).strip() if raw_fid else None
                if fid and fid not in valid_form_ids:
                    fid = None

                # If user scoped scouting to specific form_ids, ignore unrelated confirmed forms
                # (but still allow uncertain/unknown sightings if label resembles one)
                if selected_set and fid and fid not in selected_set:
                    continue

                angle = str(det.get("view_angle") or "three_quarter").strip().lower()
                if angle not in VALID_SCOUT_ANGLES:
                    angle = "three_quarter"
                # Never auto-fill 'closeup' for grounded base exteriors (almost always a robot on a rock)
                if grounded_base_mode and angle == "closeup":
                    continue

                conf = float(det.get("confidence") or 0.0)
                suit = float(det.get("suitability_score") or 6.0)
                occluded = bool(det.get("occluded", False))
                has_text_overlay = bool(det.get("has_text_overlay", False))
                other_overlapping = bool(det.get("other_characters_overlapping", False))
                if not other_overlapping:
                    for other_det in dets:
                        if other_det is det or not isinstance(other_det, dict):
                            continue
                        ob = vision.sanitize_bbox_2d(other_det.get("bbox_2d"))
                        if ob and _bbox_iou(bbox, ob) > 0.22:
                            other_overlapping = True
                            break
                label = str(det.get("label") or (form_info_map[fid]["character_name"] if fid in form_info_map else "Unknown Subject")).strip()
                desc = str(det.get("description") or "").strip()
                combined_q = round(0.70 * min(10.0, max(0.0, suit)) + 0.30 * sharp_score, 2)

                now = db.utc_now()

                # CASE A: High-confidence clean SOLO match (no credit text, no overlapping bystanders) -> Auto-fill Source Bank
                if (
                    fid is not None
                    and conf >= auto_fill_threshold
                    and not occluded
                    and not has_text_overlay
                    and not other_overlapping
                    and suit >= 6.5
                ):
                    with db.db_conn() as conn:
                        existing_angle_rows = conn.execute(
                            """
                            SELECT id, quality_score FROM character_media
                            WHERE form_id = ? AND bank = 'source' AND is_sheet = 0 AND view_angle = ?
                            ORDER BY COALESCE(quality_score, 6.0) DESC
                            """,
                            (fid, angle),
                        ).fetchall()
                        # Fill if angle slot missing, or upgrade if clearly sharper/cleaner (+1.0)
                        should_add = False
                        replace_id: Optional[str] = None
                        if len(existing_angle_rows) == 0:
                            should_add = True
                        elif len(existing_angle_rows) < 2:
                            best_prev = float(existing_angle_rows[0]["quality_score"] or 6.5)
                            if combined_q >= best_prev + 0.8:
                                should_add = True
                        else:
                            worst_row = existing_angle_rows[-1]
                            if combined_q >= float(worst_row["quality_score"] or 6.5) + 1.0:
                                should_add = True
                                replace_id = worst_row["id"]

                        if should_add:
                            dst_dir = _char_storage_dir(series_name, fid) / "source"
                            mid = db.new_id("cmed")
                            crop_png = dst_dir / f"{mid}_{angle}.png"
                            cropped = await asyncio.to_thread(vision.crop_sighting_bbox, frame_path, bbox, crop_png)
                            if cropped and crop_png.is_file():
                                fi_meta = form_info_map.get(fid) or {}
                                fi_cat = (fi_meta.get("entity_category") or "").lower()
                                fi_fname = (fi_meta.get("form_name") or "").lower()
                                # Skip destructive grey-cyclorama RMBG cutout for terrain-embedded bases / exteriors
                                if fi_cat != "base" and "base" not in fi_fname and "exterior" not in fi_fname:
                                    await asyncio.to_thread(source_cutout.extract_clean_source_cutout, crop_png, crop_png)
                                # Exposure / low-light gate: reject severely dark/shadowed crops
                                well_lit, _ml, _p90 = await asyncio.to_thread(check_crop_lighting_quality, crop_png)
                                if not well_lit:
                                    crop_png.unlink(missing_ok=True)
                                    source_cutout.raw_backup_path_for(crop_png).unlink(missing_ok=True)
                                    continue
                                # 2nd-pass Crop-Level Visual Verification against verified primary anchor
                                anchor_p = primary_anchor_by_form.get(fid)
                                if anchor_p and anchor_p.is_file() and vision_caller is None:
                                    v_ok, _v_conf, _v_reason = await verify_crop_matches_anchor(
                                        anchor_p,
                                        crop_png,
                                        f"{fi_meta.get('character_name', '')} — {fi_meta.get('form_name', '')}",
                                        vision_url=vision_url,
                                        vision_model=vision_model,
                                        grounded_base_mode=grounded_base_mode,
                                    )
                                    if not v_ok:
                                        crop_png.unlink(missing_ok=True)
                                        source_cutout.raw_backup_path_for(crop_png).unlink(missing_ok=True)
                                        continue
                                vec = await asyncio.to_thread(embedder.compute_image_embedding, crop_png)
                                # Sibling-cast DINOv2 guard: never pollute Arachnox with Dreadlord (or vice versa)!
                                sib_hit = _check_sibling_cast_collision(
                                    conn,
                                    series_name=series_name,
                                    target_form_id=fid,
                                    candidate_vec=vec,
                                )
                                if sib_hit is not None:
                                    crop_png.unlink(missing_ok=True)
                                    source_cutout.raw_backup_path_for(crop_png).unlink(missing_ok=True)
                                    continue
                                dup_row = source_cutout.find_duplicate_source_media(conn, fid, crop_png, vec)
                                if dup_row:
                                    # Keep whichever is sharper/higher quality; never store near-duplicate clones
                                    if combined_q < float(dup_row.get("quality_score") or 6.0) + 0.8:
                                        crop_png.unlink(missing_ok=True)
                                        source_cutout.raw_backup_path_for(crop_png).unlink(missing_ok=True)
                                        continue
                                    replace_id = dup_row["id"]
                                if replace_id:
                                    conn.execute("DELETE FROM character_media WHERE id = ?", (replace_id,))
                                has_primary = conn.execute(
                                    "SELECT 1 FROM character_media WHERE form_id = ? AND bank = 'source' AND is_primary = 1",
                                    (fid,),
                                ).fetchone()
                                conn.execute(
                                    """
                                    INSERT INTO character_media (
                                        id, form_id, bank, view_angle, file_path, is_primary, is_sheet,
                                        origin, source_chunk_id, embedding_json, quality_score, created_at
                                    ) VALUES (?, ?, 'source', ?, ?, ?, 0, 'auto_scout', ?, ?, ?, ?)
                                    """,
                                    (
                                        mid,
                                        fid,
                                        angle,
                                        str(crop_png),
                                        0 if has_primary else 1,
                                        ch["id"],
                                        json.dumps(vec) if vec else None,
                                        combined_q,
                                        now,
                                    ),
                                )
                                # Also gently attach confirmed form to chunk if room (<3)
                                existing_f = [
                                    r["form_id"]
                                    for r in conn.execute(
                                        "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                                        (ch["id"],),
                                    ).fetchall()
                                ]
                                if fid not in existing_f and len(existing_f) < 3:
                                    conn.execute(
                                        "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                                        (ch["id"], fid, len(existing_f) + 1),
                                    )
                                auto_filled += 1
                                touched_form_ids.add(fid)
                                # Update missing_angles in memory so Vision knows what is still needed
                                if fid in form_info_map and angle in form_info_map[fid]["missing_angles"]:
                                    form_info_map[fid]["missing_angles"].remove(angle)
                    continue

                # CASE B: Uncertain match OR unknown entity -> Route cleanly to Triage Inbox
                if conf >= triage_min_threshold or fid is None:
                    if suit < 4.5:
                        continue
                    with db.db_conn() as conn:
                        # Deduplicate against ALL existing sightings in the same chunk (unreviewed,
                        # already-confirmed, or previously dismissed) so Auto-Scout never re-queues
                        # a duplicate Triage box on top of an already-triaged character.
                        prev_s = conn.execute(
                            """
                            SELECT id, bbox_json, predicted_form_id, resolved_form_id, triage_status
                            FROM character_sightings
                            WHERE project_id = ? AND chunk_id = ?
                              AND triage_status IN ('unreviewed', 'confirmed', 'rejected', 'ignored')
                            """,
                            (ch_owner_pid, ch["id"]),
                        ).fetchall()
                        is_dup = False
                        for ps in prev_s:
                            pb = db.parse_json_col(ps["bbox_json"], None)
                            ov = _bbox_iou(bbox, pb)
                            if ov > 0.50:
                                is_dup = True
                                break
                            matched_prev_fid = ps["resolved_form_id"] or ps["predicted_form_id"]
                            if fid and matched_prev_fid == fid and (ov > 0.25 or not pb):
                                is_dup = True
                                break
                        if is_dup:
                            continue

                        sid = db.new_id("sgt")
                        full_dst = ch_sightings_dir / f"{sid}_full.png"
                        crop_dst = ch_sightings_dir / f"{sid}_crop.png"
                        shutil.copy2(frame_path, full_dst)
                        cropped = await asyncio.to_thread(vision.crop_sighting_bbox, full_dst, bbox, crop_dst)
                        if not cropped or not crop_dst.is_file():
                            full_dst.unlink(missing_ok=True)
                            continue
                        vec = await asyncio.to_thread(embedder.compute_image_embedding, crop_dst)
                        conn.execute(
                            """
                            INSERT INTO character_sightings (
                                id, project_id, chunk_id, chunk_index, crop_path, full_frame_path, bbox_json,
                                embedding_json, predicted_form_id, confidence, label, description,
                                suggested_angle, quality_score, triage_status, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'unreviewed', ?)
                            """,
                            (
                                sid,
                                ch_owner_pid,
                                ch["id"],
                                int(ch["chunk_index"]),
                                str(crop_dst),
                                str(full_dst),
                                json.dumps(bbox),
                                json.dumps(vec) if vec else None,
                                fid,
                                round(conf, 3),
                                label,
                                desc or f"Auto-Scout candidate ({angle}, quality {combined_q}/10)",
                                angle,
                                combined_q,
                                now,
                            ),
                        )
                        triaged += 1

    # Step 6: Auto-stitch ONE canonical multi-angle Source Reference Sheet per touched form
    # (deletes any older zombie is_sheet=1 rows so old sheets never linger!)
    if auto_stitch_source_sheets and touched_form_ids:
        for fid in sorted(touched_form_ids):
            with db.db_conn() as conn:
                if source_cutout.rebuild_canonical_source_sheet_for_form(
                    conn,
                    fid,
                    subtitle="scouted studio-cutout angles · multi-angle Vision reference",
                ):
                    stitched_form_ids.append(fid)

    return {
        "chunks_scanned": chunks_scanned,
        "frames_evaluated": frames_evaluated,
        "auto_filled": auto_filled,
        "triaged": triaged,
        "touched_form_ids": sorted(touched_form_ids),
        "stitched_form_ids": stitched_form_ids,
        "series_pool_projects": pool_project_ids,
    }
