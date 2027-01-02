from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image, ImageDraw

from . import astra_client, characters_service, chunk_split, config, db, media, taste_memory

DIRECTOR_FEEDBACK_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "confidence": {"type": "number"},
        "tag_ops": {
            "type": "object",
            "properties": {
                "add_form_ids": {"type": "array", "items": {"type": "string"}},
                "remove_form_ids": {"type": "array", "items": {"type": "string"}},
                "reason": {"type": "string"},
            },
            "required": ["add_form_ids", "remove_form_ids", "reason"],
            "additionalProperties": False,
        },
        "prompt_ops": {
            "type": "object",
            "properties": {
                "style_prompt_append": {"type": "string"},
                "style_neg_append": {"type": "string"},
                "video_prompt_append": {"type": "string"},
                "video_neg_append": {"type": "string"},
                "clean_stale_analysis_prompts": {"type": "boolean"},
            },
            "required": [
                "style_prompt_append",
                "style_neg_append",
                "video_prompt_append",
                "video_neg_append",
                "clean_stale_analysis_prompts",
            ],
            "additionalProperties": False,
        },
        "knob_ops": {
            "type": "object",
            "properties": {
                "continuity_mode": {"type": "string"},
                "video_model_override": {"type": "string"},
                "static_bg_lock": {"type": "boolean"},
                "reverse_pass": {"type": "boolean"},
                "end_anchor_source": {"type": "string", "enum": ["none", "next_chunk_first_frame"]},
                "start_anchor_source": {"type": "string", "enum": ["none", "prev_chunk_last_frame"]},
                "canny_low": {"type": "number"},
                "canny_high": {"type": "number"},
                "deflicker_strength": {"type": "number"},
                "stage1_hq": {"type": "boolean"},
            },
            "required": [
                "continuity_mode",
                "video_model_override",
                "static_bg_lock",
                "reverse_pass",
                "end_anchor_source",
                "start_anchor_source",
                "canny_low",
                "canny_high",
                "deflicker_strength",
                "stage1_hq",
            ],
            "additionalProperties": False,
        },
        "render_plan": {
            "type": "object",
            "properties": {
                "stage": {"type": "string", "enum": ["none", "keyframe", "video", "both"]},
            },
            "required": ["stage"],
            "additionalProperties": False,
        },
        "taste_memory_rule": {
            "type": "object",
            "properties": {
                "should_suggest": {"type": "boolean"},
                "form_id": {"type": "string"},
                "category": {"type": "string"},
                "positive": {"type": "string"},
                "negative": {"type": "string"},
            },
            "required": ["should_suggest", "form_id", "category", "positive", "negative"],
            "additionalProperties": False,
        },
        "structural_op": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["none", "split_chunk", "merge_with_next", "merge_with_prev"]},
                "split_frame": {"type": "integer"},
                "reason": {"type": "string"},
            },
            "required": ["action", "split_frame", "reason"],
            "additionalProperties": False,
        },
    },
    "required": [
        "diagnosis",
        "confidence",
        "tag_ops",
        "prompt_ops",
        "knob_ops",
        "render_plan",
        "taste_memory_rule",
        "structural_op",
    ],
    "additionalProperties": False,
}

VISION_QA_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["pass", "warn", "fail"]},
        "score": {"type": "number"},
        "summary": {"type": "string"},
        "issues": {"type": "array", "items": {"type": "string"}},
        "suggested_feedback_note": {"type": "string"},
    },
    "required": ["status", "score", "summary", "issues", "suggested_feedback_note"],
    "additionalProperties": False,
}


def _build_evidence_strip(tiles: Sequence[tuple[str, Path]], out_path: Path) -> Optional[Path]:
    valid = [(lbl, p) for lbl, p in tiles if p and p.is_file()]
    if not valid:
        return None
    tw, th = 480, 360
    cols = min(3, len(valid))
    rows = (len(valid) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tw, rows * (th + 26)), (16, 18, 26))
    draw = ImageDraw.Draw(canvas)
    for idx, (lbl, p) in enumerate(valid):
        r, c = divmod(idx, cols)
        x, y = c * tw, r * (th + 26)
        try:
            im = Image.open(p).convert("RGB")
            im.thumbnail((tw - 6, th - 6))
            canvas.paste(im, (x + (tw - im.width) // 2, y + 22 + (th - im.height) // 2))
        except Exception:
            pass
        draw.text((x + 8, y + 4), lbl[:56], fill=(235, 240, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)
    return out_path


def _extract_video_sample_frames(vid_path: Path, out_dir: Path, pinned_idx: Optional[int] = None) -> List[tuple[str, Path]]:
    try:
        frames = media.extract_frames_rgb(vid_path)
    except Exception:
        return []
    n = len(frames)
    if n == 0:
        return []
    mid = pinned_idx if (pinned_idx is not None and 0 <= pinned_idx < n) else n // 2
    idxs = sorted({0, mid, max(0, n - 1)})
    out: List[tuple[str, Path]] = []
    for i in idxs:
        fp = out_dir / f"vid_f{i:03d}.jpg"
        Image.fromarray(frames[i]).save(fp, quality=90)
        tag = f"RENDER f{i:02d}" + (" (PINNED)" if pinned_idx == i else "")
        out.append((tag, fp))
    return out


async def propose_director_feedback(
    project_id: str,
    chunk_id: str,
    user_note: str,
    quick_tags: Optional[List[str]] = None,
    frame_index: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Inspect the chunk visually via the globally configured Frontier Vision Director and return
    a validated, reviewable DirectorFeedbackPlan persisted as `pending` in `chunk_director_feedback`.
    """
    qtags = [str(t).strip() for t in (quick_tags or []) if str(t).strip()]
    with db.db_conn() as conn:
        chunk = db.row_to_dict(
            conn.execute("SELECT * FROM chunks WHERE id = ? AND project_id = ?", (chunk_id, project_id)).fetchone()
        )
        if not chunk:
            raise ValueError("Chunk not found")
        an = db.row_to_dict(conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone()) or {}
        active_kf = db.row_to_dict(
            conn.execute(
                "SELECT * FROM keyframe_takes WHERE chunk_id = ? ORDER BY is_active DESC, version DESC LIMIT 1",
                (chunk_id,),
            ).fetchone()
        )
        active_vid = db.row_to_dict(
            conn.execute(
                "SELECT * FROM video_takes WHERE chunk_id = ? ORDER BY is_active DESC, version DESC LIMIT 1",
                (chunk_id,),
            ).fetchone()
        )
        attached_forms = [
            dict(r)
            for r in conn.execute(
                """
                SELECT cf.id, c.name AS char_name, cf.name AS form_name, cf.form_type, cf.geometry_mode
                FROM chunk_character_forms ccf
                JOIN character_forms cf ON cf.id = ccf.form_id
                JOIN characters c ON c.id = cf.character_id
                WHERE ccf.chunk_id = ?
                ORDER BY ccf.slot ASC
                """,
                (chunk_id,),
            ).fetchall()
        ]
        all_forms = [
            dict(r)
            for r in conn.execute(
                """
                SELECT cf.id, c.name AS char_name, cf.name AS form_name, cf.form_type
                FROM character_forms cf
                JOIN characters c ON c.id = cf.character_id
                ORDER BY c.name, cf.name
                """
            ).fetchall()
        ]
        sheets, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(conn, chunk_id)
        c_idx = int(chunk["chunk_index"])
        prev_chunk_row = db.row_to_dict(
            conn.execute(
                "SELECT id, chunk_index, original_frame_count FROM chunks WHERE project_id = ? AND chunk_index = ?",
                (project_id, c_idx - 1),
            ).fetchone()
        )
        next_chunk_row = db.row_to_dict(
            conn.execute(
                "SELECT id, chunk_index, original_frame_count FROM chunks WHERE project_id = ? AND chunk_index = ?",
                (project_id, c_idx + 1),
            ).fetchone()
        )

    valid_form_ids = {f["id"] for f in all_forms}
    attached_ids = [f["id"] for f in attached_forms]
    params_obj = db.parse_json_col(chunk.get("params_json"), {})
    vid_p = params_obj.get("video") or {}
    note_lc = f"{user_note} {' '.join(qtags)}".lower()
    wants_split_check = any(
        kw in note_lc
        for kw in ("split", "hard cut", "quick cut", "two scenes", "separate scene", "cut to", "merge")
    )

    cut_meta: Optional[Dict[str, Any]] = None
    with tempfile.TemporaryDirectory(prefix="vdp_dfb_") as td:
        tdir = Path(td)
        tiles: List[tuple[str, Path]] = []
        if chunk.get("source_keyframe_path"):
            tiles.append(("SOURCE KF", Path(chunk["source_keyframe_path"])))
        if active_kf and active_kf.get("file_path"):
            tiles.append((f"ACTIVE KF v{active_kf['version']} ({active_kf['model_id']})", Path(active_kf["file_path"])))
        if sheets:
            tiles.append((f"TARGET REF: {sheets[0]['name']}", Path(sheets[0]["file_path"])))
        if active_vid and active_vid.get("file_path") and Path(active_vid["file_path"]).is_file():
            tiles.extend(_extract_video_sample_frames(Path(active_vid["file_path"]), tdir, pinned_idx=frame_index))

        strip = _build_evidence_strip(tiles, tdir / "evidence.jpg")
        img_paths = [strip] if strip else []

        cut_cand_block = ""
        if wants_split_check:
            cut_strip, cut_meta = chunk_split.build_cut_evidence_strip(
                project_id, chunk_id, tdir / "cut_candidates.jpg", top_k=3
            )
            if cut_strip:
                img_paths.append(cut_strip)
            if cut_meta and cut_meta.get("candidates"):
                cand_lines = ", ".join(
                    f"frame {c['frame_idx']} ({c['timestamp_sec']}s, MAD={c['mad_score']})"
                    for c in cut_meta["candidates"]
                )
                cut_cand_block = (
                    f"Detected visual hard-cut candidates inside this chunk ({cut_meta['total_frames']}f total): "
                    f"{cand_lines}. Inspect the attached cut-candidate comparison strip (BEFORE vs AFTER).\n"
                )

        prev_lbl = (
            f"#{int(prev_chunk_row['chunk_index']):04d} ({prev_chunk_row['original_frame_count']}f)"
            if prev_chunk_row
            else "none"
        )
        next_lbl = (
            f"#{int(next_chunk_row['chunk_index']):04d} ({next_chunk_row['original_frame_count']}f)"
            if next_chunk_row
            else "none"
        )
        neighbor_block = f"Adjacent chunks: prev={prev_lbl}, next={next_lbl}\n"

        catalog_str = "\n".join(
            f"- {f['id']}: {f['char_name']} — {f['form_name']} ({f['form_type']})" for f in all_forms[:60]
        )
        attached_str = ", ".join(f"{f['id']} ({f['char_name']} — {f['form_name']})" for f in attached_forms) or "none"

        prompt = (
            "You are Videepo's Lead VFX Director & Pipeline Engineer. A human director left feedback on a shot.\n"
            f"Chunk #{int(chunk['chunk_index']):04d} (scene {chunk['scene_index']}, {chunk['original_frame_count']}f, "
            f"continuity={chunk.get('continuity_mode')}, has_dialogue={bool(db.parse_json_col(chunk.get('dialogue_segments_json'), []))})\n"
            f"{neighbor_block}"
            f"{cut_cand_block}"
            f"Currently attached Character Forms: {attached_str}\n"
            f"Current scene_description: {(an.get('scene_description') or '')[:350]}\n"
            f"Current camera_motion: {an.get('camera_motion') or 'unknown'}\n"
            f"Current video params: static_bg_lock={bool(vid_p.get('static_bg_lock'))}, "
            f"reverse_pass={bool(vid_p.get('reverse_pass'))}, canny_low={vid_p.get('canny_low', 0.18)}, "
            f"canny_high={vid_p.get('canny_high', 0.45)}, deflicker={vid_p.get('deflicker_strength', 0.55)}\n\n"
            f"DIRECTOR FEEDBACK: {user_note}\n"
            f"QUICK TAGS SELECTED: {', '.join(qtags) if qtags else 'none'}\n\n"
            f"Available Character Vault Forms (ONLY use IDs from this list for tag_ops):\n{catalog_str}\n\n"
            "Instructions:\n"
            "- Inspect the attached evidence plate comparing SOURCE KF, ACTIVE KF, TARGET REF, and RENDER frames.\n"
            "- Return a tight, surgical JSON action plan matching the schema.\n"
            "- Leave string fields as empty string '' and numeric fields as -1 when no change is needed for that knob.\n"
            "- Set structural_op.action='split_chunk' (and split_frame to the exact cut frame index from the cut-candidate strip, e.g. 10) ONLY when the director reports two distinct scenes / a missed hard cut inside this chunk. "
            "Set structural_op.action='merge_with_next' or 'merge_with_prev' ONLY when the director asks to merge/combine this chunk with an adjacent chunk. "
            "Whenever structural_op.action != 'none', set render_plan.stage='none' so the timeline edit runs first before rendering. Otherwise set structural_op.action='none' and split_frame=-1.\n"
            "- Set static_bg_lock=true ONLY if background wobble/hallucination is reported on a static camera shot.\n"
            "- Set stage1_hq=true if facial/lip-sync/detail quality is weak (switches LTX-2.3 Stage-1 to 640x512 @ 32 steps).\n"
            "- When the director reports Lip Sync / mouth movement issues, ALSO set canny_low=0.12, canny_high=0.35 (so subtle mouth/jaw edges from the original clip pass through cleanly even on dark faces) AND deflicker_strength=0.20 (so temporal deflicker does not blur fast speech beats).\n"
            "- Set reverse_pass=true if the subject starts tiny/distant and zooms in closer at the end, OR if the director asks for a reverse pass anchored from the next chunk.\n"
            "- Set end_anchor_source='next_chunk_first_frame' whenever the director asks to use the first frame of the next chunk as the keyframe / end anchor (typically paired with reverse_pass=true and render_plan.stage='video' so Frame 0 is NOT needlessly regenerated).\n"
            "- Set start_anchor_source='prev_chunk_last_frame' (and continuity_mode='chain') whenever the director asks to chain from the last frame of the previous chunk.\n"
            "- Set render_plan.stage to 'keyframe' if only the still frame needs fixing first, 'video' if the KF is already good (or using next_chunk_first_frame reverse pass), "
            "'both' if KF must be regenerated before re-rendering video, or 'none' if only metadata changed."
        )

        res = await astra_client.run_astra_json(
            prompt=prompt,
            schema=DIRECTOR_FEEDBACK_SCHEMA,
            image_paths=img_paths,
            reasoning_effort="medium",
            timeout_sec=120.0,
            is_automation=False,
        )

    parsed = res.get("parsed") if isinstance(res, dict) and isinstance(res.get("parsed"), dict) else (res if isinstance(res, dict) else {})
    provider_model = str(res.get("model_used") or res.get("provider") or "frontier") if isinstance(res, dict) else "frontier"

    # Sanitize & validate proposal
    tag_ops = dict(parsed.get("tag_ops") or {})
    tag_ops["add_form_ids"] = [fid for fid in (tag_ops.get("add_form_ids") or []) if fid in valid_form_ids and fid not in attached_ids][:3]
    tag_ops["remove_form_ids"] = [fid for fid in (tag_ops.get("remove_form_ids") or []) if fid in attached_ids]
    tag_ops["reason"] = str(tag_ops.get("reason") or "")

    prompt_ops = dict(parsed.get("prompt_ops") or {})
    for k in ("style_prompt_append", "style_neg_append", "video_prompt_append", "video_neg_append"):
        prompt_ops[k] = str(prompt_ops.get(k) or "").strip()
    prompt_ops["clean_stale_analysis_prompts"] = bool(prompt_ops.get("clean_stale_analysis_prompts", bool(tag_ops["add_form_ids"] or tag_ops["remove_form_ids"])))

    knob_ops = dict(parsed.get("knob_ops") or {})
    cm = str(knob_ops.get("continuity_mode") or "").strip().lower()
    knob_ops["continuity_mode"] = cm if cm in ("chain", "independent") else ""
    vm = str(knob_ops.get("video_model_override") or "").strip().lower()
    knob_ops["video_model_override"] = vm if vm in ("ltx23", "wan22_vace", "astra_vfx") else ""
    knob_ops["static_bg_lock"] = bool(knob_ops.get("static_bg_lock", False))
    knob_ops["reverse_pass"] = bool(knob_ops.get("reverse_pass", False))
    eas = str(knob_ops.get("end_anchor_source") or "none").strip().lower()
    knob_ops["end_anchor_source"] = eas if eas in ("none", "next_chunk_first_frame") else "none"
    sas = str(knob_ops.get("start_anchor_source") or "none").strip().lower()
    knob_ops["start_anchor_source"] = sas if sas in ("none", "prev_chunk_last_frame") else "none"
    knob_ops["stage1_hq"] = bool(knob_ops.get("stage1_hq", False))
    for nk, lo, hi in (("canny_low", 0.05, 0.60), ("canny_high", 0.15, 0.90), ("deflicker_strength", 0.0, 0.90)):
        val = knob_ops.get(nk)
        try:
            fval = float(val)
            knob_ops[nk] = round(max(lo, min(hi, fval)), 3) if fval >= 0 else -1
        except Exception:
            knob_ops[nk] = -1

    render_plan = dict(parsed.get("render_plan") or {})
    st = str(render_plan.get("stage") or "both").strip().lower()
    render_plan["stage"] = st if st in ("none", "keyframe", "video", "both") else "both"

    taste_rule = dict(parsed.get("taste_memory_rule") or {})
    if taste_rule.get("form_id") not in valid_form_ids:
        taste_rule["form_id"] = attached_ids[0] if attached_ids else ""

    structural_op = dict(parsed.get("structural_op") or {})
    s_act = str(structural_op.get("action") or "none").strip().lower()
    if s_act not in ("none", "split_chunk", "merge_with_next", "merge_with_prev"):
        s_act = "none"
    if s_act == "merge_with_next" and not next_chunk_row:
        s_act = "none"
    if s_act == "merge_with_prev" and not prev_chunk_row:
        s_act = "none"
    total_f = int(chunk.get("original_frame_count") or 0)
    raw_sf = structural_op.get("split_frame")
    try:
        sf_int = int(raw_sf) if raw_sf is not None else -1
    except Exception:
        sf_int = -1
    if s_act == "split_chunk":
        if total_f < chunk_split.MIN_EDGE_FRAMES * 2:
            s_act = "none"
            sf_int = -1
        else:
            if sf_int < chunk_split.MIN_EDGE_FRAMES or sf_int > total_f - chunk_split.MIN_EDGE_FRAMES:
                sf_int = int(cut_meta["recommended_frame"]) if (cut_meta and cut_meta.get("recommended_frame")) else (total_f // 2)
    else:
        sf_int = -1

    structural_clean: Dict[str, Any] = {
        "action": s_act,
        "split_frame": sf_int,
        "reason": str(structural_op.get("reason") or "").strip(),
    }
    if s_act == "merge_with_next" and next_chunk_row:
        structural_clean["target_chunk_ids"] = [chunk_id, next_chunk_row["id"]]
        structural_clean["target_chunk_indices"] = [c_idx, int(next_chunk_row["chunk_index"])]
    elif s_act == "merge_with_prev" and prev_chunk_row:
        structural_clean["target_chunk_ids"] = [prev_chunk_row["id"], chunk_id]
        structural_clean["target_chunk_indices"] = [int(prev_chunk_row["chunk_index"]), c_idx]

    if s_act != "none":
        render_plan["stage"] = "none"

    proposal = {
        "diagnosis": str(parsed.get("diagnosis") or "Reviewed director feedback and prepared targeted fixes."),
        "confidence": round(max(0.0, min(1.0, float(parsed.get("confidence") or 0.8))), 2),
        "tag_ops": tag_ops,
        "prompt_ops": prompt_ops,
        "knob_ops": knob_ops,
        "render_plan": render_plan,
        "taste_memory_rule": taste_rule,
        "structural_op": structural_clean,
    }

    dfb_id = db.new_id("dfb")
    now = db.utc_now()
    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO chunk_director_feedback (
                id, project_id, chunk_id, video_take_id, keyframe_take_id,
                user_note, quick_tags_json, frame_index, proposal_json,
                provider_model, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
            """,
            (
                dfb_id,
                project_id,
                chunk_id,
                active_vid["id"] if active_vid else None,
                active_kf["id"] if active_kf else None,
                user_note,
                json.dumps(qtags),
                frame_index,
                json.dumps(proposal),
                provider_model,
                now,
            ),
        )
    return {
        "id": dfb_id,
        "project_id": project_id,
        "chunk_id": chunk_id,
        "user_note": user_note,
        "quick_tags": qtags,
        "frame_index": frame_index,
        "proposal": proposal,
        "provider_model": provider_model,
        "status": "pending",
        "created_at": now,
    }


def apply_chunk_fix_plan(
    conn,
    project_id: str,
    chunk_id: str,
    proposal: Dict[str, Any],
    *,
    apply_tags: bool = True,
    apply_prompts: bool = True,
    apply_knobs: bool = True,
    save_taste_rule: bool = False,
) -> Dict[str, Any]:
    """Unified atomic applier for Director Feedback, Output QA, and Escalation fix plans."""
    from .routes import chunks as chunks_routes

    chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
    if not chunk:
        raise ValueError("Chunk not found")

    applied: Dict[str, Any] = {}

    # 1) Tag ops
    tag_ops = proposal.get("tag_ops") or {}
    add_ids = list(tag_ops.get("add_form_ids") or [])
    rem_ids = set(tag_ops.get("remove_form_ids") or [])
    if apply_tags and (add_ids or rem_ids):
        cur_ids = [
            r["form_id"]
            for r in conn.execute(
                "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                (chunk_id,),
            ).fetchall()
        ]
        next_ids = [fid for fid in cur_ids if fid not in rem_ids]
        for fid in add_ids:
            if fid not in next_ids and len(next_ids) < 3:
                next_ids.append(fid)
        conn.execute("DELETE FROM chunk_character_forms WHERE chunk_id = ?", (chunk_id,))
        for slot_idx, fid in enumerate(next_ids[:3], start=1):
            conn.execute(
                "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, ?)",
                (chunk_id, fid, slot_idx),
            )
        applied["character_form_ids"] = next_ids[:3]
        try:
            chunks_routes._resynthesize_chunk_analysis(conn, project_id, chunk_id)
            applied["resynthesized_analysis"] = True
        except Exception:
            pass

    # 2) Prompt ops
    prompt_ops = proposal.get("prompt_ops") or {}
    if apply_prompts:
        sets: List[str] = []
        vals: List[Any] = []
        an_row = db.row_to_dict(conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone()) or {}

        def _append_field(cur_override: Optional[str], fallback_rec: Optional[str], addition: str) -> str:
            base = (cur_override or fallback_rec or "").strip()
            if not base:
                return addition
            if addition.lower() in base.lower():
                return base
            sep = ", " if base.endswith(",") else ". " if not base.endswith((".", "!", "?")) else " "
            return f"{base}{sep}{addition}"

        if prompt_ops.get("style_prompt_append"):
            nv = _append_field(chunk.get("style_prompt_override"), an_row.get("recommended_prompt"), prompt_ops["style_prompt_append"])
            sets.append("style_prompt_override = ?")
            vals.append(nv)
            applied["style_prompt_append"] = prompt_ops["style_prompt_append"]
        if prompt_ops.get("style_neg_append"):
            nv = _append_field(chunk.get("style_neg_override"), an_row.get("recommended_neg_prompt"), prompt_ops["style_neg_append"])
            sets.append("style_neg_override = ?")
            vals.append(nv)
            applied["style_neg_append"] = prompt_ops["style_neg_append"]
        if prompt_ops.get("video_prompt_append"):
            nv = _append_field(chunk.get("video_prompt_override"), an_row.get("recommended_video_prompt"), prompt_ops["video_prompt_append"])
            sets.append("video_prompt_override = ?")
            vals.append(nv)
            applied["video_prompt_append"] = prompt_ops["video_prompt_append"]
        if prompt_ops.get("video_neg_append"):
            nv = _append_field(chunk.get("video_neg_override"), an_row.get("recommended_video_neg_prompt"), prompt_ops["video_neg_append"])
            sets.append("video_neg_override = ?")
            vals.append(nv)
            applied["video_neg_append"] = prompt_ops["video_neg_append"]
        if sets:
            vals.append(chunk_id)
            conn.execute(f"UPDATE chunks SET {', '.join(sets)} WHERE id = ?", vals)

    # 3) Knob ops
    knob_ops = proposal.get("knob_ops") or {}
    if apply_knobs:
        k_sets: List[str] = []
        k_vals: List[Any] = []
        if knob_ops.get("continuity_mode") in ("chain", "independent"):
            k_sets.append("continuity_mode = ?")
            k_vals.append(knob_ops["continuity_mode"])
            applied["continuity_mode"] = knob_ops["continuity_mode"]
        if knob_ops.get("video_model_override") in ("ltx23", "wan22_vace", "astra_vfx"):
            k_sets.append("video_model_override = ?")
            k_vals.append(knob_ops["video_model_override"])
            applied["video_model_override"] = knob_ops["video_model_override"]

        params_obj = db.parse_json_col(chunk.get("params_json"), {})
        vid_p = dict(params_obj.get("video") or {})
        vid_changed = False
        if knob_ops.get("static_bg_lock"):
            vid_p["static_bg_lock"] = True
            applied["static_bg_lock"] = True
            vid_changed = True
        if knob_ops.get("reverse_pass"):
            vid_p["reverse_pass"] = True
            applied["reverse_pass"] = True
            vid_changed = True
        if knob_ops.get("end_anchor_source") == "next_chunk_first_frame" or (
            knob_ops.get("reverse_pass") and not chunk.get("flf2v_end_asset_id")
        ):
            nxt_idx = int(chunk["chunk_index"]) + 1
            nxt_chunk = db.row_to_dict(
                conn.execute(
                    "SELECT * FROM chunks WHERE project_id = ? AND chunk_index = ?",
                    (project_id, nxt_idx),
                ).fetchone()
            )
            if nxt_chunk:
                proj_row = conn.execute("SELECT work_dir FROM projects WHERE id = ?", (project_id,)).fetchone()
                assets_dir = Path(proj_row["work_dir"]) / "assets" if proj_row else config.DATA_DIR / "assets"
                assets_dir.mkdir(parents=True, exist_ok=True)
                dst_png = assets_dir / f"end_anchor_from_c{nxt_idx:04d}_{db.new_id('anc')[-6:]}.png"
                extracted_ok = False
                nxt_vid = db.row_to_dict(
                    conn.execute(
                        "SELECT file_path FROM video_takes WHERE chunk_id = ? ORDER BY is_active DESC, version DESC LIMIT 1",
                        (nxt_chunk["id"],),
                    ).fetchone()
                )
                nxt_kf = db.row_to_dict(
                    conn.execute(
                        "SELECT file_path FROM keyframe_takes WHERE chunk_id = ? ORDER BY is_active DESC, version DESC LIMIT 1",
                        (nxt_chunk["id"],),
                    ).fetchone()
                )
                if nxt_vid and nxt_vid.get("file_path") and Path(nxt_vid["file_path"]).is_file():
                    res_ff = subprocess.run(
                        [
                            media.find_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
                            "-i", str(nxt_vid["file_path"]), "-vf", "select=eq(n\\,0)",
                            "-vframes", "1", str(dst_png),
                        ],
                        capture_output=True,
                    )
                    extracted_ok = res_ff.returncode == 0 and dst_png.is_file() and dst_png.stat().st_size > 100
                if not extracted_ok and nxt_kf and nxt_kf.get("file_path") and Path(nxt_kf["file_path"]).is_file():
                    import shutil
                    shutil.copy2(nxt_kf["file_path"], dst_png)
                    extracted_ok = dst_png.is_file() and dst_png.stat().st_size > 100
                if extracted_ok:
                    aid = db.new_id("ast")
                    conn.execute(
                        """
                        INSERT INTO assets (id, project_id, kind, name, file_path, description, is_sheet, role, created_at)
                        VALUES (?, ?, 'end_frame_anchor', ?, ?, ?, 0, 'continuity', ?)
                        """,
                        (
                            aid,
                            project_id,
                            f"End Anchor (Chunk #{nxt_idx:04d} Frame 0)",
                            str(dst_png),
                            f"Extracted from Chunk #{nxt_idx:04d} for reverse-pass continuity on Chunk #{int(chunk['chunk_index']):04d}",
                            db.utc_now(),
                        ),
                    )
                    k_sets.append("flf2v_end_asset_id = ?")
                    k_vals.append(aid)
                    applied["end_anchor_from_chunk"] = nxt_idx
                    applied["flf2v_end_asset_id"] = aid
        if knob_ops.get("start_anchor_source") == "prev_chunk_last_frame":
            prv_idx = int(chunk["chunk_index"]) - 1
            prv_chunk = db.row_to_dict(
                conn.execute(
                    "SELECT id FROM chunks WHERE project_id = ? AND chunk_index = ?",
                    (project_id, prv_idx),
                ).fetchone()
            )
            if prv_chunk:
                k_sets.append("look_ref_chunk_id = ?")
                k_vals.append(prv_chunk["id"])
                k_sets.append("look_ref_frame_mode = ?")
                k_vals.append("last")
                if "continuity_mode" not in applied:
                    k_sets.append("continuity_mode = ?")
                    k_vals.append("chain")
                    applied["continuity_mode"] = "chain"
                applied["start_anchor_from_chunk"] = prv_idx
        if knob_ops.get("stage1_hq"):
            vid_p["stage1_w"] = 640
            vid_p["stage1_h"] = 512
            vid_p["stage1_steps"] = 32
            applied["stage1_hq"] = "640x512@32"
            vid_changed = True
        for nk in ("canny_low", "canny_high", "deflicker_strength"):
            v = knob_ops.get(nk)
            if isinstance(v, (int, float)) and v >= 0:
                vid_p[nk] = float(v)
                applied[nk] = float(v)
                vid_changed = True
        if vid_changed:
            params_obj["video"] = vid_p
            k_sets.append("params_json = ?")
            k_vals.append(json.dumps(params_obj))
        if k_sets:
            k_vals.append(chunk_id)
            conn.execute(f"UPDATE chunks SET {', '.join(k_sets)} WHERE id = ?", k_vals)

    # 4) Optional Taste Memory promotion
    t_rule = proposal.get("taste_memory_rule") or {}
    if save_taste_rule and t_rule.get("positive"):
        try:
            sname = characters_service.get_project_series_name(conn, project_id)
            taste_memory.record_taste_lesson(
                conn,
                series_name=sname,
                form_id=t_rule.get("form_id") or None,
                category=str(t_rule.get("category") or "director_feedback"),
                positive_guidance=str(t_rule.get("positive") or ""),
                negative_guidance=str(t_rule.get("negative") or ""),
                source="director_feedback",
            )
            applied["saved_taste_rule"] = True
        except Exception:
            pass

    render_stage = str((proposal.get("render_plan") or {}).get("stage") or "both")
    if (
        render_stage == "both"
        and applied.get("reverse_pass")
        and applied.get("flf2v_end_asset_id")
        and not (proposal.get("prompt_ops") or {}).get("style_prompt_append")
        and not (proposal.get("tag_ops") or {}).get("add_form_ids")
        and not (proposal.get("tag_ops") or {}).get("remove_form_ids")
    ):
        render_stage = "video"
    return {"applied_changes": applied, "render_stage": render_stage}


async def run_chunk_vision_qa(
    project_id: str,
    chunk_id: str,
    stage: str = "auto",
) -> Dict[str, Any]:
    """
    Closed-Loop Vision QA Gate: visually compares the active KF or rendered clip against Source + Target Sheet,
    persists qa_status/qa_score/qa_summary onto the take's params_json, and returns a suggested Director Feedback note.
    """
    with db.db_conn() as conn:
        chunk = db.row_to_dict(
            conn.execute("SELECT * FROM chunks WHERE id = ? AND project_id = ?", (chunk_id, project_id)).fetchone()
        )
        if not chunk:
            raise ValueError("Chunk not found")
        active_kf = db.row_to_dict(
            conn.execute(
                "SELECT * FROM keyframe_takes WHERE chunk_id = ? ORDER BY is_active DESC, version DESC LIMIT 1",
                (chunk_id,),
            ).fetchone()
        )
        active_vid = db.row_to_dict(
            conn.execute(
                "SELECT * FROM video_takes WHERE chunk_id = ? ORDER BY is_active DESC, version DESC LIMIT 1",
                (chunk_id,),
            ).fetchone()
        )
        sheets, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(conn, chunk_id)

    eff_stage = stage
    if eff_stage == "auto":
        eff_stage = "video" if (active_vid and Path(active_vid["file_path"]).is_file()) else "keyframe"

    if eff_stage == "video" and not (active_vid and Path(active_vid["file_path"]).is_file()):
        raise ValueError("No rendered video take available to QA")
    if eff_stage == "keyframe" and not (active_kf and Path(active_kf["file_path"]).is_file()):
        raise ValueError("No stylized keyframe take available to QA")

    with tempfile.TemporaryDirectory(prefix="vdp_vqa_") as td:
        tdir = Path(td)
        tiles: List[tuple[str, Path]] = []
        if chunk.get("source_keyframe_path"):
            tiles.append(("SOURCE KF", Path(chunk["source_keyframe_path"])))
        if sheets:
            tiles.append((f"TARGET REF: {sheets[0]['name']}", Path(sheets[0]["file_path"])))
        if eff_stage == "keyframe" and active_kf:
            tiles.append((f"STYLIZED KF v{active_kf['version']}", Path(active_kf["file_path"])))
        elif eff_stage == "video" and active_vid:
            if active_kf and active_kf.get("file_path"):
                tiles.append((f"ANCHOR KF v{active_kf['version']}", Path(active_kf["file_path"])))
            tiles.extend(_extract_video_sample_frames(Path(active_vid["file_path"]), tdir))

        strip = _build_evidence_strip(tiles, tdir / "qa_strip.jpg")
        img_paths = [strip] if strip else []

        has_dialogue = bool(db.parse_json_col(chunk.get("dialogue_segments_json"), []))
        prompt = (
            f"You are Videepo's automated VFX Quality Assurance Inspector checking a {eff_stage.upper()} output for "
            f"Chunk #{int(chunk['chunk_index']):04d} (has_dialogue={has_dialogue}).\n"
            "Inspect the comparison strip carefully:\n"
            "- Check character identity & target style fidelity (eye color, carapace/fur/armor palette, facial features).\n"
            "- Check for anatomical hallucinations (extra eyes, extra limbs, nostril-mouth merging, bald spots).\n"
            "- Check for hallucinated background objects/knights, background wobble, or missing source FX.\n"
            "- Return status='pass' (score >= 7.5), 'warn' (5.5-7.4), or 'fail' (< 5.5), a concise 1-sentence summary, "
            "a short list of concrete issues, and a 1-sentence suggested_feedback_note a director can send to fix it (or '' if pass)."
        )

        res = await astra_client.run_astra_json(
            prompt=prompt,
            schema=VISION_QA_SCHEMA,
            image_paths=img_paths,
            reasoning_effort="low",
            timeout_sec=90.0,
            is_automation=False,
        )

    parsed = res.get("parsed") if isinstance(res, dict) and isinstance(res.get("parsed"), dict) else (res if isinstance(res, dict) else {})
    qa_out = {
        "stage": eff_stage,
        "status": parsed.get("status") if parsed.get("status") in ("pass", "warn", "fail") else "warn",
        "score": round(max(0.0, min(10.0, float(parsed.get("score") or 7.0))), 1),
        "summary": str(parsed.get("summary") or "QA complete."),
        "issues": [str(x) for x in (parsed.get("issues") or [])[:6]],
        "suggested_feedback_note": str(parsed.get("suggested_feedback_note") or "").strip(),
    }

    # Persist QA result into the active take's params_json so Swimlane 3 displays the badge immediately
    with db.db_conn() as conn:
        if eff_stage == "video" and active_vid:
            vp = db.parse_json_col(active_vid.get("params_json"), {})
            vp["vision_qa"] = qa_out
            conn.execute("UPDATE video_takes SET params_json = ? WHERE id = ?", (json.dumps(vp), active_vid["id"]))
        elif eff_stage == "keyframe" and active_kf:
            kp = db.parse_json_col(active_kf.get("params_json"), {})
            kp["vision_qa"] = qa_out
            conn.execute("UPDATE keyframe_takes SET params_json = ? WHERE id = ?", (json.dumps(kp), active_kf["id"]))

    return qa_out
