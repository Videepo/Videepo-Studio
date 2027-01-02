from __future__ import annotations

import base64
import json
import re
import shutil
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

import httpx
from PIL import Image, ImageDraw

from . import config, db


# ---------------------------------------------------------------------------
# Tier 1: Rejection Reason Taxonomy -> Concrete Prompt Guardrails
# ---------------------------------------------------------------------------

REJECTION_REASON_CATALOG: Dict[str, Dict[str, str]] = {
    "hunched_posture": {
        "label": "Hunched / Bad Posture",
        "positive": "upright balanced natural stance matching the Hero's exact spine and limb posture",
        "negative": "hunched over, slouched back, bent spine, awkward crouching posture",
    },
    "too_bulky": {
        "label": "Too Bulky / Superhero",
        "positive": "faithful slim/compact body proportions matching the original show silhouette",
        "negative": "overly bulky torso, inflated muscles, superhero bodybuilder armor, oversized shoulders",
    },
    "wrong_face": {
        "label": "Wrong Face / Head",
        "positive": "exact head, face plate, eyes, and helmet geometry from image 1 Hero",
        "negative": "altered face shape, generic animal face, changed helmet or eyes",
    },
    "too_realistic": {
        "label": "Too Realistic / Plain Animal",
        "positive": "stylized cinematic VFX hybrid with subtle structural seamlines and source-accurate silhouette",
        "negative": "plain documentary animal, Jurassic Park generic dinosaur, zero mechanical detail",
    },
    "wrong_angle": {
        "label": "Wrong Camera Angle",
        "positive": "strict camera angle alignment matching the requested orthographic view",
        "negative": "wrong camera angle, repeating 3/4 view when side or back was requested",
    },
    "artifacts_ghosting": {
        "label": "Ghosting / Artifacts",
        "positive": "clean crisp single-subject rendering with solid silhouette edges",
        "negative": "double exposure ghosting, floating limb fragments, melted joints, extra limbs",
    },
    "wrong_species": {
        "label": "Wrong Species / Form",
        "positive": "exact species and mode (Beast vs Robot) matching image 1",
        "negative": "wrong species, humanoid robot limbs on beast or ship, mode confusion",
    },
    "other": {
        "label": "General Quality / Slop",
        "positive": "high-craft studio turnaround faithful to the Hero design",
        "negative": "off-model proportions, muddy textures, sloppy silhouette",
    },
}


def _slugify(val: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in (val or "default").lower()).strip("_") or "default"


def _rejected_dir(series_name: str) -> Path:
    d = config.PROJECTS_DIR / "_character_vault" / _slugify(series_name) / "_rejected"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _encode_image_b64(path: Path, max_side: int = 768) -> str:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        scale = min(1.0, float(max_side) / float(max(w, h, 1)))
        if scale < 1.0:
            rgb = rgb.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.Resampling.LANCZOS)
        from io import BytesIO

        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_block(text: str) -> Dict[str, Any]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw).strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def record_taste_lesson(
    conn: Any,
    *,
    series_name: str,
    form_type: str = "",
    view_angle: str = "",
    character_name: str = "",
    reason_tag: str = "other",
    positive_rule: str = "",
    negative_rule: str = "",
    source_action: str = "user_delete",
    rejected_image_path: Optional[str] = None,
    winner_image_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Upsert a Taste Memory lesson for `(series_name, form_type, view_angle, reason_tag)`.
    Repeated rejections of the same defect increment `weight` so high-frequency issues rise to the top.
    """
    tag = (reason_tag or "other").strip().lower()
    if tag not in REJECTION_REASON_CATALOG:
        tag = "other"
    preset = REJECTION_REASON_CATALOG[tag]
    pos = (positive_rule or preset["positive"]).strip()
    neg = (negative_rule or preset["negative"]).strip()
    ftype = (form_type or "").strip().lower()
    ang = (view_angle or "").strip().lower()
    now = db.utc_now()

    existing = conn.execute(
        """
        SELECT * FROM taste_lessons
        WHERE lower(series_name) = lower(?)
          AND lower(form_type) = lower(?)
          AND lower(view_angle) = lower(?)
          AND lower(reason_tag) = lower(?)
        LIMIT 1
        """,
        (series_name, ftype, ang, tag),
    ).fetchone()
    if existing:
        ex = dict(existing)
        new_weight = int(ex.get("weight") or 1) + 1
        conn.execute(
            """
            UPDATE taste_lessons
            SET weight = ?,
                positive_rule = ?,
                negative_rule = ?,
                rejected_image_path = COALESCE(?, rejected_image_path),
                winner_image_path = COALESCE(?, winner_image_path),
                updated_at = ?
            WHERE id = ?
            """,
            (new_weight, pos, neg, rejected_image_path, winner_image_path, now, ex["id"]),
        )
        ex["weight"] = new_weight
        ex["positive_rule"] = pos
        ex["negative_rule"] = neg
        return ex

    lid = db.new_id("tle")
    conn.execute(
        """
        INSERT INTO taste_lessons (
            id, series_name, form_type, view_angle, character_name, reason_tag,
            positive_rule, negative_rule, source_action, weight,
            rejected_image_path, winner_image_path, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
        """,
        (
            lid,
            series_name,
            ftype,
            ang,
            character_name or "",
            tag,
            pos,
            neg,
            source_action,
            rejected_image_path,
            winner_image_path,
            now,
            now,
        ),
    )
    return {
        "id": lid,
        "series_name": series_name,
        "form_type": ftype,
        "view_angle": ang,
        "character_name": character_name or "",
        "reason_tag": tag,
        "positive_rule": pos,
        "negative_rule": neg,
        "weight": 1,
    }


def record_preference_pair(
    conn: Any,
    *,
    series_name: str,
    form_id: Optional[str],
    form_type: str,
    view_angle: str,
    winner_path: str,
    loser_path: str,
    prompt_used: str = "",
    reason_tag: str = "other",
    source_action: str = "user_delete",
    model_id: str = "",
) -> Optional[str]:
    """
    Record a `(winner_path, loser_path)` preference pair for Diffusion-DPO LoRA training & VLM judge calibration.
    Deduplicates identical `(winner_path, loser_path)` pairs.
    """
    if not winner_path or not loser_path or str(winner_path) == str(loser_path):
        return None
    if not Path(winner_path).is_file() or not Path(loser_path).is_file():
        return None
    dup = conn.execute(
        "SELECT id FROM preference_pairs WHERE winner_path = ? AND loser_path = ? LIMIT 1",
        (str(winner_path), str(loser_path)),
    ).fetchone()
    if dup:
        return dup["id"]
    pid = db.new_id("ppair")
    conn.execute(
        """
        INSERT INTO preference_pairs (
            id, series_name, form_id, form_type, view_angle,
            winner_path, loser_path, prompt_used, reason_tag, source_action, model_id, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            pid,
            series_name,
            form_id,
            (form_type or "").lower(),
            (view_angle or "").lower(),
            str(winner_path),
            str(loser_path),
            (prompt_used or "")[:800],
            (reason_tag or "other").lower(),
            source_action,
            model_id or "",
            db.utc_now(),
        ),
    )
    return pid


def archive_rejected_media_and_learn(
    conn: Any,
    media_row: Dict[str, Any],
    *,
    reason_tag: Optional[str] = None,
    note: str = "",
) -> Dict[str, Any]:
    """
    Called when the user deletes a Target Bank image:
      1. Archives a copy to `_character_vault/<series>/_rejected/` so the rejection signal is never lost.
      2. Pairs it with the form's kept Hero or same-angle winner to log a DPO `preference_pairs` row.
      3. Upserts a `taste_lessons` guardrail for `(series, form_type, view_angle)`.
    """
    if (media_row.get("bank") or "") != "target" or int(media_row.get("is_sheet") or 0) == 1:
        return {"archived": False, "reason": "not_target_view"}

    src_fp = Path(media_row["file_path"]) if media_row.get("file_path") else None
    if not src_fp or not src_fp.is_file():
        return {"archived": False, "reason": "file_missing"}

    frow = conn.execute(
        """
        SELECT cf.id, cf.name AS form_name, cf.form_type, c.series_name, c.name AS character_name
        FROM character_forms cf
        JOIN characters c ON c.id = cf.character_id
        WHERE cf.id = ?
        """,
        (media_row["form_id"],),
    ).fetchone()
    if not frow:
        return {"archived": False, "reason": "form_missing"}

    series_name = frow["series_name"] or "Default Series"
    ftype = (frow["form_type"] or "").lower()
    ang = (media_row.get("view_angle") or "three_quarter").lower()
    rej_dst = _rejected_dir(series_name) / f"{media_row['id']}_{ang}{src_fp.suffix or '.png'}"
    try:
        shutil.copy2(src_fp, rej_dst)
    except Exception:
        return {"archived": False, "reason": "copy_failed"}

    # Find best kept winner on the same form (prefer same angle, else primary Hero)
    winner_row = conn.execute(
        """
        SELECT file_path FROM character_media
        WHERE form_id = ? AND bank = 'target' AND is_sheet = 0 AND id != ?
          AND lower(view_angle) = lower(?)
        ORDER BY is_primary DESC, COALESCE(quality_score, 7.0) DESC, created_at DESC
        LIMIT 1
        """,
        (media_row["form_id"], media_row["id"], ang),
    ).fetchone()
    if not winner_row:
        winner_row = conn.execute(
            """
            SELECT file_path FROM character_media
            WHERE form_id = ? AND bank = 'target' AND is_sheet = 0 AND id != ?
            ORDER BY is_primary DESC, COALESCE(quality_score, 7.0) DESC, created_at DESC
            LIMIT 1
            """,
            (media_row["form_id"], media_row["id"]),
        ).fetchone()
    winner_path = winner_row["file_path"] if winner_row else None

    pair_id = None
    if winner_path and Path(winner_path).is_file():
        pair_id = record_preference_pair(
            conn,
            series_name=series_name,
            form_id=media_row["form_id"],
            form_type=ftype,
            view_angle=ang,
            winner_path=winner_path,
            loser_path=str(rej_dst),
            reason_tag=reason_tag or "other",
            source_action="user_delete",
            model_id=str(media_row.get("origin_model") or media_row.get("origin") or ""),
        )

    lesson = None
    if reason_tag or note.strip():
        tag = (reason_tag or "other").strip().lower()
        preset = REJECTION_REASON_CATALOG.get(tag, REJECTION_REASON_CATALOG["other"])
        neg_rule = f"{preset['negative']}; avoid: {note.strip()}" if note.strip() else preset["negative"]
        lesson = record_taste_lesson(
            conn,
            series_name=series_name,
            form_type=ftype,
            view_angle=ang,
            character_name=frow["character_name"],
            reason_tag=tag,
            positive_rule=preset["positive"],
            negative_rule=neg_rule,
            source_action="user_delete",
            rejected_image_path=str(rej_dst),
            winner_image_path=winner_path,
        )

    return {
        "archived": True,
        "rejected_path": str(rej_dst),
        "preference_pair_id": pair_id,
        "lesson": lesson,
    }


def build_taste_prompt_guidance(
    conn: Any,
    series_name: str,
    form_type: str = "",
    view_angle: str = "",
    character_name: str = "",
    max_rules: int = 4,
) -> str:
    """
    Build a concise, deduplicated Taste Memory prompt block from prior user deletions & tournament lessons
    for this `(series_name, form_type, view_angle)` so local FLUX.2 stops repeating rejected failure modes.
    """
    rows = conn.execute(
        """
        SELECT * FROM taste_lessons
        WHERE lower(series_name) = lower(?)
          AND (lower(form_type) = lower(?) OR form_type = '')
          AND (lower(view_angle) = lower(?) OR view_angle = '')
        ORDER BY
          CASE WHEN lower(view_angle) = lower(?) AND view_angle != '' THEN 0 ELSE 1 END,
          CASE WHEN lower(character_name) = lower(?) AND character_name != '' THEN 0 ELSE 1 END,
          weight DESC,
          updated_at DESC
        LIMIT ?
        """,
        (series_name, form_type or "", view_angle or "", view_angle or "", character_name or "", max_rules),
    ).fetchall()
    if not rows:
        return ""

    pos_bits: List[str] = []
    neg_bits: List[str] = []
    for r in rows:
        p = str(r["positive_rule"] or "").strip()
        n = str(r["negative_rule"] or "").strip()
        if p and p not in pos_bits:
            pos_bits.append(p)
        if n and n not in neg_bits:
            neg_bits.append(n)

    parts: List[str] = []
    if pos_bits:
        parts.append("LEARNED STUDIO PREFERENCES: " + "; ".join(pos_bits[:3]) + ".")
    if neg_bits:
        parts.append("STRICTLY AVOID (PREVIOUSLY REJECTED): " + "; ".join(neg_bits[:3]) + ".")
    return " ".join(parts)


def build_taste_rubric_for_judge(
    conn: Any,
    series_name: str,
    form_type: str = "",
    view_angle: str = "",
    max_rules: int = 5,
) -> str:
    """
    Returns a compact human-calibrated rubric of previously rejected slop patterns for local Qwen3-VL.
    """
    rows = conn.execute(
        """
        SELECT reason_tag, negative_rule, weight FROM taste_lessons
        WHERE lower(series_name) = lower(?)
          AND (lower(form_type) = lower(?) OR form_type = '')
          AND (lower(view_angle) = lower(?) OR view_angle = '')
        ORDER BY weight DESC, updated_at DESC
        LIMIT ?
        """,
        (series_name, form_type or "", view_angle or "", max_rules),
    ).fetchall()
    if not rows:
        return ""
    lines = ["DIRECTOR'S KNOWN SLOP PATTERNS (STRICT PENALTY IF PRESENT):"]
    for r in rows:
        lines.append(f"- [{r['reason_tag']} x{r['weight']}]: {r['negative_rule']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tier 2: Local Best-of-N Pairwise VLM Tournament (Zero Frontier Cost)
# ---------------------------------------------------------------------------

def _make_ab_comparison_plate(path_a: Path, path_b: Path, out_path: Path) -> Path:
    """Create a labeled side-by-side `[A] | [B]` comparison plate for high-accuracy VLM pairwise judging."""
    with Image.open(path_a) as ia, Image.open(path_b) as ib:
        ra = ia.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        rb = ib.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (1048, 556), (24, 28, 38))
    canvas.paste(ra, (8, 36))
    canvas.paste(rb, (528, 36))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([8, 4, 210, 32], fill=(45, 90, 180))
    draw.text((18, 10), "CANDIDATE A", fill=(255, 255, 255))
    draw.rectangle([528, 4, 730, 32], fill=(160, 60, 180))
    draw.text((538, 10), "CANDIDATE B", fill=(255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


async def compare_two_candidates_with_vlm(
    *,
    cand_a: Path,
    cand_b: Path,
    hero_path: Path,
    character_name: str,
    form_name: str,
    requested_angle: str,
    entity_category: str = "character",
    taste_rubric: str = "",
    vision_url: str = config.DEFAULT_VISION_URL,
    vision_model: str = config.DEFAULT_VISION_MODEL,
    timeout_sec: float = 90.0,
) -> Dict[str, Any]:
    """
    Side-by-side pairwise tournament match between Candidate A and Candidate B against the locked Hero.
    Returns `{winner: 'A'|'B', loser_reason_tag: str, explanation: str}`.
    """
    plate_path = cand_a.parent / f"_ab_plate_{cand_a.stem[:12]}_{cand_b.stem[:12]}.png"
    try:
        _make_ab_comparison_plate(cand_a, cand_b, plate_path)
        hero_b64 = _encode_image_b64(hero_path, max_side=640)
        plate_b64 = _encode_image_b64(plate_path, max_side=1024)
    finally:
        plate_path.unlink(missing_ok=True)

    sys_prompt = (
        "You are an uncompromising VFX Art Director running a pairwise tournament between two local turnaround "
        "candidates (CANDIDATE A on the left, CANDIDATE B on the right) for the same character and camera angle. "
        "Compare BOTH strictly against the locked HERO reference (Image 1). "
        "Penalize hunched posture, overly bulky/superhero proportions, wrong camera angle, face drift, extra limbs, or ghosting. "
        "Reply ONLY with valid JSON: "
        '{"winner":"A","loser_reason_tag":"hunched_posture|too_bulky|wrong_face|too_realistic|wrong_angle|artifacts_ghosting|wrong_species|other","explanation":"1 concise sentence"}'
    )
    user_txt = (
        f"Subject: {character_name} — {form_name} (category: {entity_category})\n"
        f"Requested Angle: {requested_angle}\n"
        f"Image 1 = Locked HERO Reference. Image 2 = Side-by-side CANDIDATE A (left) vs CANDIDATE B (right).\n"
        f"{taste_rubric}\n"
        "Pick the stronger winner ('A' or 'B') and tag the loser's main flaw."
    )
    body = {
        "model": vision_model,
        "temperature": 0.1,
        "max_tokens": 220,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_txt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{hero_b64}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{plate_b64}"}},
                ],
            },
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_sec, connect=15.0)) as client:
            resp = await client.post(f"{vision_url.rstrip('/')}/v1/chat/completions", json=body)
            resp.raise_for_status()
            content = (((resp.json().get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
        parsed = _extract_json_block(content)
        w = str(parsed.get("winner") or "A").strip().upper()
        if w not in ("A", "B"):
            w = "A"
        tag = str(parsed.get("loser_reason_tag") or "other").strip().lower()
        if tag not in REJECTION_REASON_CATALOG:
            tag = "other"
        return {
            "winner": w,
            "loser_reason_tag": tag,
            "explanation": str(parsed.get("explanation") or "Pairwise VLM selection").strip(),
        }
    except Exception as exc:
        return {"winner": "A", "loser_reason_tag": "other", "explanation": f"Tournament fallback ({exc})"}


async def run_pairwise_vlm_tournament(
    candidates: Sequence[Tuple[str, Path]],
    *,
    hero_path: Path,
    series_name: str,
    form_id: str,
    form_type: str,
    character_name: str,
    form_name: str,
    requested_angle: str,
    entity_category: str = "character",
    prompt_used: str = "",
    model_id: str = "flux2_dev",
    vision_url: str = config.DEFAULT_VISION_URL,
    vision_model: str = config.DEFAULT_VISION_MODEL,
    comparator_fn: Optional[Callable[..., Awaitable[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """
    Runs a fast knockout pairwise tournament across `candidates` (`[(media_id, file_path), ...]`).
    - Winner stays in the Target Bank.
    - Every loser is archived to `_rejected/`, removed from `character_media`, and logged as a DPO `preference_pairs` row!
    """
    valid = [(mid, Path(fp)) for mid, fp in candidates if fp and Path(fp).is_file()]
    if not valid:
        return {"winner_id": None, "losers": [], "matches": []}
    if len(valid) == 1:
        return {"winner_id": valid[0][0], "winner_path": str(valid[0][1]), "losers": [], "matches": []}

    cmp_fn = comparator_fn or compare_two_candidates_with_vlm
    with db.db_conn() as conn:
        rubric = build_taste_rubric_for_judge(conn, series_name, form_type, requested_angle)

    champ_id, champ_path = valid[0]
    losers: List[Tuple[str, Path, str]] = []
    matches: List[Dict[str, Any]] = []

    for chal_id, chal_path in valid[1:]:
        res = await cmp_fn(
            cand_a=champ_path,
            cand_b=chal_path,
            hero_path=hero_path,
            character_name=character_name,
            form_name=form_name,
            requested_angle=requested_angle,
            entity_category=entity_category,
            taste_rubric=rubric,
            vision_url=vision_url,
            vision_model=vision_model,
        )
        matches.append(res)
        if res.get("winner") == "B":
            losers.append((champ_id, champ_path, str(res.get("loser_reason_tag") or "other")))
            champ_id, champ_path = chal_id, chal_path
        else:
            losers.append((chal_id, chal_path, str(res.get("loser_reason_tag") or "other")))

    # Archive losers into `_rejected/` and bank DPO `(winner, loser)` preference pairs!
    rej_dir = _rejected_dir(series_name)
    pairs_logged = 0
    with db.db_conn() as conn:
        for l_id, l_path, l_tag in losers:
            rej_dst = rej_dir / f"{l_id}_{requested_angle}_loser{l_path.suffix or '.png'}"
            try:
                shutil.copy2(l_path, rej_dst)
                pid = record_preference_pair(
                    conn,
                    series_name=series_name,
                    form_id=form_id,
                    form_type=form_type,
                    view_angle=requested_angle,
                    winner_path=str(champ_path),
                    loser_path=str(rej_dst),
                    prompt_used=prompt_used,
                    reason_tag=l_tag,
                    source_action="tournament_loser",
                    model_id=model_id,
                )
                if pid:
                    pairs_logged += 1
            except Exception:
                pass
            conn.execute("DELETE FROM character_media WHERE id = ?", (l_id,))
            l_path.unlink(missing_ok=True)

    return {
        "winner_id": champ_id,
        "winner_path": str(champ_path),
        "losers_pruned": len(losers),
        "preference_pairs_logged": pairs_logged,
        "matches": matches,
    }
