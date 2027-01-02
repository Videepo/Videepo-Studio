from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from PIL import Image
from pydantic import BaseModel, Field

from .. import auth, campaign_runner, characters_service, chunk_coalesce, chunk_split, config, cut_detector, db, dojo_engine, episode_audit, frontier, lora_registry, media, playbook_auditor, vision
from ..director_actions import DIRECTOR_CHAT_SCHEMA, normalize_card, normalize_plan
from ..director_skills import loader as skill_loader
from ..models import ChunkUpdateRequest
from .chunks import _apply_chunk_patch, _hydrate_chunks


def _require_project_access(request: Request, project_id: str) -> None:
    # Check before loading artwork, sending provider requests or applying stored cards.
    user = auth.get_current_user(request)
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(403, 'Access denied')
    request.state.director_user = user


router = APIRouter(prefix="/api/v1", tags=["director_chat"], dependencies=[Depends(_require_project_access)])


class DirectorChatSendRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    chunk_id: Optional[str] = None
    selected_chunk_ids: List[str] = Field(default_factory=list)
    include_frame: bool = True
    include_character_sheets: bool = True
    engine_mode: Literal["auto", "local", "frontier"] = "auto"


async def _run_local_vllm_director_chat(
    *,
    vision_url: str,
    vision_model: str,
    comfy_url: str = "",
    prompt: str,
    image_paths: List[Path],
    timeout_sec: float = 45.0,
) -> tuple[Dict[str, Any], str]:
    """
    Call the local RTX PRO 6000 vLLM multimodal server (e.g. qwen3-vl-32b-nvfp4).
    If vLLM is sleeping:
      - If ComfyUI has active/pending jobs, spill over immediately (<1s) without interrupting renders.
      - If ComfyUI is completely idle, lazily free ComfyUI's cached VRAM and wake vLLM on-demand (~2-3s)
        so idle renders never leave Local Director permanently asleep, while back-to-back renders stay warm!
    """
    vclient = vision.VisionClient(
        base_url=(vision_url or config.DEFAULT_VISION_URL),
        model=(vision_model or config.DEFAULT_VISION_MODEL),
    )
    health = await vclient.check_health()
    if not health.get("online"):
        raise RuntimeError(f"local vLLM offline ({health.get('error') or 'unreachable'})")
    if health.get("sleeping"):
        eff_comfy = (comfy_url or config.DEFAULT_COMFY_URL or "").rstrip("/")
        comfy_busy = True
        if eff_comfy:
            try:
                async with httpx.AsyncClient(timeout=3.0) as _c:
                    q_resp = await _c.get(f"{eff_comfy}/queue")
                    if q_resp.status_code == 200:
                        q_data = q_resp.json()
                        comfy_busy = bool(q_data.get("queue_running") or q_data.get("queue_pending"))
            except Exception:
                comfy_busy = True
        if comfy_busy:
            raise RuntimeError("local vLLM sleeping (ComfyUI actively rendering)")
        # ComfyUI is idle: lazily free cached VRAM and wake vLLM on demand
        try:
            async with httpx.AsyncClient(timeout=15.0) as _c:
                await _c.post(f"{eff_comfy}/free", json={"unload_models": True, "free_memory": True})
            await asyncio.sleep(1.0)
            async with httpx.AsyncClient(timeout=25.0) as _c:
                w_resp = await _c.post(f"{vclient.base_url}/wake_up")
                if w_resp.status_code >= 400:
                    raise RuntimeError(f"wake_up HTTP {w_resp.status_code}")
            health = await vclient.check_health()
            if health.get("sleeping"):
                raise RuntimeError("local vLLM remained sleeping after wake_up")
        except Exception as _wexc:
            raise RuntimeError(f"local vLLM sleeping (auto-wake failed: {type(_wexc).__name__}: {_wexc})")
    served_model = str(health.get("served_model") or vclient.model)

    schema_hint = (
        f"{prompt}\n\n"
        "Return ONLY JSON using this schema (omit unused nullable fields):\n"
        f"{json.dumps(DIRECTOR_CHAT_SCHEMA, separators=(',', ':'))}\n"
        "NEVER describe prompt changes only in `summary` — ALWAYS write the full "
        "prompt strings into `patch.style_prompt_override`, `patch.style_neg_override`, `patch.video_prompt_override`, "
        "and `patch.video_neg_override` whenever prompts should change. Return actions: [] if no action is needed."
    )

    content_parts: List[Dict[str, Any]] = [{"type": "text", "text": schema_hint}]
    for img_p in image_paths:
        b64 = await asyncio.to_thread(vision._encode_image_b64, img_p, max_dim=1280, quality=85)
        content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        resp = await client.post(
            f"{vclient.base_url}/v1/chat/completions",
            json={
                "model": served_model,
                "temperature": 0.2,
                "max_tokens": 1800,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": content_parts}],
            },
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"local vLLM HTTP {resp.status_code}: {resp.text[:220]}")
        data = resp.json()
        choices = data.get("choices") or []
        raw_txt = (((choices[0].get("message") or {}).get("content")) if choices else "") or ""

    parsed = vision._extract_json_object(raw_txt)
    if not isinstance(parsed, dict) or "reply" not in parsed:
        # Graceful fallback if model returned plain text
        return {"reply": raw_txt.strip() or "Reviewed workspace context.", "actions": []}, f"local:{served_model}"
    return parsed, f"local:{served_model}"


def _serialize_message(row: Dict[str, Any]) -> Dict[str, Any]:
    snaps = db.parse_json_col(row.get("undo_snapshots_json"), {})
    job_map = snaps.get("__jobs__") if isinstance(snaps.get("__jobs__"), dict) else {}
    undoable = [k for k in snaps if not k.startswith('__') and k not in job_map]
    return {
        "id": row["id"],
        "project_id": row["project_id"],
        "chunk_id": row.get("chunk_id"),
        "chunk_index": row.get("chunk_index"),
        "role": row["role"],
        "content": row.get("content") or "",
        "actions": db.parse_json_col(row.get("actions_json"), []),
        "applied_action_ids": db.parse_json_col(row.get("applied_action_ids_json"), []),
        "undoable_action_ids": undoable,
        "action_job_ids": job_map,
        "provider_model": row.get("provider_model") or "",
        "visual_context": db.parse_json_col(row.get("visual_context_json"), None),
        "created_at": row["created_at"],
    }


def _resolve_target_chunk(
    conn,
    project_id: str,
    explicit_chunk_id: Optional[str],
    message: str,
) -> Optional[Dict[str, Any]]:
    """Prefer explicit #NNNN mention in user text if present; otherwise use currently selected chunk."""
    m = re.search(r"(?:chunk\s*#?|#)\s*(\d{1,4})\b", message, flags=re.IGNORECASE)
    if m:
        cidx = int(m.group(1))
        found = db.row_to_dict(
            conn.execute(
                "SELECT * FROM chunks WHERE project_id = ? AND chunk_index = ? LIMIT 1",
                (project_id, cidx),
            ).fetchone()
        )
        if found:
            return found
    if explicit_chunk_id:
        found = db.row_to_dict(
            conn.execute(
                "SELECT * FROM chunks WHERE project_id = ? AND id = ? LIMIT 1",
                (project_id, explicit_chunk_id),
            ).fetchone()
        )
        if found:
            return found
    return None


def _build_character_bible_context(
    conn,
    proj: Dict[str, Any],
    user_text: str,
) -> tuple[str, list[_Visual]]:
    """
    When the user discusses fixing, redesigning, or inspecting a Character Bible form's
    target style sheet (e.g. 'fix Ironhorn Primary chest and hood'), surface matching
    series forms with exact form_id, current descriptions, and attach their current target
    sheet so Director Chat can visually diagnose and propose update/rebuild cards.
    """
    q = (user_text or "").lower()
    style_triggers = (
        "target style", "style sheet", "turnaround", "character sheet", "character bible",
        "redesign", "rebuild sheet", "rebuild style", "sheet studio", "primary look", "alternate look",
        "don't like how", "dont like how", "doesn't look", "doesnt look", "looks wrong",
        "fix his look", "fix her look", "fix their look", "fix the look", "target look",
        "icon", "iconic", "chest", "hood", "teeth", "helmet", "faceplate",
        "transform", "transformation", "beats", "mid-transform", "mid transform", "choreography",
    )
    series_name = str(proj.get("series_name") or "Default Series")
    rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT cf.id AS form_id, c.id AS character_id, c.name AS character_name,
                   c.transformation_beats_json, cf.name AS form_name,
                   cf.form_type, cf.geometry_mode, cf.source_description, cf.target_description,
                   c.entity_category
            FROM character_forms cf
            JOIN characters c ON c.id = cf.character_id
            WHERE c.series_name = ?
            ORDER BY c.name ASC, cf.name ASC
            """,
            (series_name,),
        ).fetchall()
    ]
    if not rows:
        return "", []

    has_style_intent = any(t in q for t in style_triggers)
    matched: List[Dict[str, Any]] = []
    for r in rows:
        cname = str(r.get("character_name") or "").lower().strip()
        fname = str(r.get("form_name") or "").lower().strip()
        if cname and len(cname) >= 3 and cname in q:
            matched.append(r)
        elif has_style_intent and fname and len(fname) >= 4 and fname in q:
            matched.append(r)
    if not matched and not has_style_intent:
        return "", []
    if not matched and has_style_intent:
        matched = rows[:12]

    # If the user named a specific character + look (e.g. "Ironhorn Primary"), prioritize exact look first
    def _rank(r: Dict[str, Any]) -> tuple[int, int]:
        cname = str(r.get("character_name") or "").lower()
        fname = str(r.get("form_name") or "").lower()
        name_hit = 1 if (cname and cname in q) else 0
        mode_hit = 1 if (
            ("primary" in q and "primary" in fname)
            or ("alternate" in q and "alternate" in fname)
            or (fname and fname in q)
        ) else 0
        return (name_hit, mode_hit)

    matched.sort(key=_rank, reverse=True)
    top = matched[:8]
    style_id = proj.get("active_style_profile_id") or ""
    lines = [f"SERIES CHARACTER BIBLE FORMS ({series_name}):"]
    sp_rows = conn.execute(
        "SELECT id, name, preset_key, is_default FROM style_profiles WHERE series_name = ? ORDER BY is_default DESC, created_at ASC",
        (series_name,),
    ).fetchall()
    if sp_rows:
        sp_summary = ", ".join(
            f"{r['id']}={r['name']}" + (f"[{r['preset_key']}]" if r["preset_key"] else "") + ("*" if r["id"] == style_id else "")
            for r in sp_rows
        )
        lines.append(f"SERIES TARGET ART STYLES (*=active): {sp_summary}")
        lines.append("BUILT-IN PRESET KEYS (seedable via style_shift_layer): imax_photoreal, modern_cgi_remaster, arcane_painterly, cel_anime_90s, graphic_novel_ink, strict_photoreal_nosheets")
    extra_visuals: list[_Visual] = []
    for idx, r in enumerate(top):
        fid = r["form_id"]
        src_row = conn.execute(
            """
            SELECT id, view_angle, file_path FROM character_media
            WHERE form_id = ? AND bank = 'source' AND is_sheet = 0
            ORDER BY is_primary DESC, created_at DESC LIMIT 1
            """,
            (fid,),
        ).fetchone()
        tgt_row = conn.execute(
            """
            SELECT id, view_angle, is_sheet, is_primary, file_path FROM character_media
            WHERE form_id = ? AND bank = 'target'
              AND (? = '' OR COALESCE(style_profile_id, '') IN ('', ?))
            ORDER BY is_primary DESC, is_sheet DESC, created_at DESC LIMIT 1
            """,
            (fid, style_id, style_id),
        ).fetchone()
        src_angle = src_row["view_angle"] if src_row else "none"
        tgt_state = (
            f"{'turnaround' if tgt_row['is_sheet'] else tgt_row['view_angle']} (primary={bool(tgt_row['is_primary'])})"
            if tgt_row
            else "none"
        )
        lines.append(
            f"- form_id={fid} | character_id={r['character_id']} | {r['character_name']} — {r['form_name']} ({r['form_type']}, geo={r['geometry_mode']}, "
            f"primary_source={src_angle}, primary_target={tgt_state})\n"
            f"  source_description: {str(r.get('source_description') or '')[:220]}\n"
            f"  target_description: {str(r.get('target_description') or '')[:260]}"
        )
        # Attach the top-ranked explicitly named form's current target sheet so Director can visually inspect it
        if idx == 0 and has_style_intent and tgt_row and tgt_row["file_path"]:
            extra_visuals.append(
                _Visual(
                    "sheet",
                    f"Current Target Style Sheet to Critique: {r['character_name']} — {r['form_name']}",
                    Path(tgt_row["file_path"]),
                    fid,
                )
            )
    seen_chars: set[str] = set()
    for r in top:
        cid = str(r.get("character_id") or "")
        if not cid or cid in seen_chars:
            continue
        seen_chars.add(cid)
        tbeats = characters_service.parse_transformation_beats(r.get("transformation_beats_json"))
        if tbeats:
            lines.append(
                f"  [character_id={cid} {r['character_name']} transformation_beats]: "
                f"{json.dumps(tbeats, separators=(',', ':'))[:600]}"
            )
    return "\n".join(lines), extra_visuals


def _build_episode_scan_context(
    conn,
    project_id: str,
    user_text: str,
    max_rows: int = 28,
) -> str:
    """
    When the user asks a cross-episode/discovery question (e.g. 'which chunks are a good fit for
    transparency layers', 'find explosions/lasers/logos', 'look through all chunks'), scan the
    episode's chunks + chunk_analyses + take status and return a compact ranked index.
    """
    q = (user_text or "").lower()
    scan_triggers = (
        "which chunk", "other chunk", "all chunk", "look through", "scan", "search",
        "find ", "candidates", "good fit", "recommend", "list ", "across the episode",
        "in this episode", "unrendered", "missing", "transparency", "transparent",
        "sam3", "layer", "explosion", "laser", "hologram", "logo", "vfx",
    )
    if not any(t in q for t in scan_triggers):
        return ""

    rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT
                c.id, c.chunk_index, c.scene_index, c.duration_sec, c.original_frame_count,
                c.dialogue_text, c.video_model_override,
                a.scene_type, a.scene_description, a.motion_description, a.lighting_and_setting, a.video_advisory,
                (SELECT COUNT(*) FROM keyframe_takes kt WHERE kt.chunk_id = c.id AND kt.is_active = 1) AS has_kf,
                (SELECT COUNT(*) FROM video_takes vt WHERE vt.chunk_id = c.id AND vt.is_active = 1) AS has_vid
            FROM chunks c
            LEFT JOIN chunk_analyses a ON a.chunk_id = c.id
            WHERE c.project_id = ?
            ORDER BY c.chunk_index ASC
            """,
            (project_id,),
        ).fetchall()
    ]
    if not rows:
        return ""

    stop = {
        "the", "and", "for", "that", "this", "with", "from", "have", "what", "which",
        "would", "good", "fit", "other", "chunks", "chunk", "look", "through", "find",
        "episode", "are", "can", "you", "into", "our", "technique", "established",
    }
    q_words = [w for w in re.findall(r"[a-z0-9]{3,}", q) if w not in stop]

    # Expand domain keywords when searching for transparency / layered VFX candidates
    vfx_boost_terms: List[str] = []
    if any(k in q for k in ("transparen", "layer", "sam3", "composite", "vfx", "overlay")):
        vfx_boost_terms = [
            "logo", "text", "title", "explosion", "fire", "flame", "laser", "beam", "blast",
            "hologram", "energy", "plasma", "lightning", "spark", "smoke", "portal", "glow",
            "ship", "space", "flying", "projectile", "missile", "beam", "beam", "vfx", "fx",
        ]

    want_unrendered = any(k in q for k in ("unrendered", "missing", "still need", "not rendered"))

    scored: List[tuple[int, int, Dict[str, Any]]] = []
    for r in rows:
        blob = " ".join(
            str(r.get(k) or "")
            for k in ("scene_type", "scene_description", "motion_description", "lighting_and_setting", "video_advisory", "dialogue_text")
        ).lower()
        score = 0
        for w in q_words:
            if w in blob:
                score += 3
        for t in vfx_boost_terms:
            if t in blob:
                score += 2
        if want_unrendered and int(r.get("has_vid") or 0) == 0:
            score += 4
        if r.get("scene_type") in ("vfx_action", "space_exterior", "establishing_wide", "title_card"):
            score += 1
        scored.append((score, -int(r["chunk_index"]), r))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    # Take top matches (preferring score > 0; fall back to evenly sampled overview if nothing matched)
    matched = [r for sc, _, r in scored if sc > 0][:max_rows]
    if len(matched) < min(10, len(rows)):
        step = max(1, len(rows) // max_rows)
        seen = {r["id"] for r in matched}
        for r in rows[::step]:
            if r["id"] not in seen:
                matched.append(r)
                seen.add(r["id"])
            if len(matched) >= max_rows:
                break

    lines = [f"EPISODE CHUNK SCAN (showing {len(matched)} of {len(rows)} chunks, ranked by relevance):"]
    for r in matched:
        st = "KF+VID" if (r["has_kf"] and r["has_vid"]) else ("KF" if r["has_kf"] else ("VID" if r["has_vid"] else "NONE"))
        desc = str(r.get("scene_description") or "").replace("\n", " ")[:110]
        mot = str(r.get("motion_description") or "").replace("\n", " ")[:75]
        lines.append(
            f"- #{int(r['chunk_index']):04d} (id={r['id']}, S{r.get('scene_index')}, "
            f"{float(r.get('duration_sec') or 0):.1f}s, {st}, type={r.get('scene_type') or 'unknown'}): "
            f"{desc}" + (f" | motion: {mot}" if mot else "")
        )
    return "\n".join(lines)


def _recent_video_attempts(conn, project_id: str, chunk_id: str) -> list[str]:
    """Show actual take settings, not the possibly edited chunk defaults."""
    rows = conn.execute(
        """
        SELECT v.version, v.model_id, v.params_json, COUNT(*) OVER () AS total,
               (SELECT r.payload_json FROM astra_reports r
                WHERE r.project_id = ? AND r.chunk_id = v.chunk_id AND r.video_take_id = v.id
                  AND r.report_type = 'output_qa'
                ORDER BY r.created_at DESC, r.id DESC LIMIT 1) AS qa_json
        FROM video_takes v WHERE v.chunk_id = ? ORDER BY v.version DESC LIMIT 4
        """, (project_id, chunk_id),
    ).fetchall()
    if not rows:
        return []
    lines = [f"VIDEO ATTEMPTS: {rows[0]['total']} saved (newest first; QA is per-take output review)"]
    keys = ("seed", "control_mode", "canny_low", "canny_high", "h3_mode", "reverse_pass", "stage1_mode")
    for row in rows:
        params = db.parse_json_col(row["params_json"], {})
        qa = db.parse_json_col(row["qa_json"], {})
        result = "unreviewed"
        if isinstance(qa, dict) and qa.get("overall_verdict") in ("pass", "minor_issues", "needs_rerender"):
            result = qa["overall_verdict"]
            score = qa.get("quality_score")
            if type(score) in (int, float) and 1 <= score <= 10:
                result += f" {score}/10"
        settings = " ".join(
            f"{key}={params[key]}" for key in keys
            if isinstance(params, dict) and key in params and re.fullmatch(r"[\w.+-]{1,32}", str(params[key]))
        )
        lines.append(f"- v{row['version']} {row['model_id']} QA={result} {settings}".rstrip())
    return lines


@dataclass(frozen=True)
class _Visual:
    kind: str
    label: str
    path: Path
    form_id: str | None = None


def _sheet_candidates(conn, proj: dict, cid: str, anchor_ids: set[str]) -> list[_Visual]:
    # Render resolution can fall back to source or angle matches. Neither is a primary target.
    style = proj.get('active_style_profile_id') or ''
    rows = conn.execute("""
        SELECT f.id, c.name AS character_name, f.name AS form_name, m.file_path
        FROM (
            SELECT form_id, slot FROM chunk_character_forms WHERE chunk_id = ?
            UNION ALL
            SELECT DISTINCT resolved_form_id, 10000 FROM character_sightings
            WHERE chunk_id = ? AND project_id = ? AND triage_status = 'confirmed' AND resolved_form_id IS NOT NULL
        ) link
        JOIN character_forms f ON f.id = link.form_id
        JOIN characters c ON c.id = f.character_id
        JOIN character_media m ON m.form_id = f.id
        WHERE c.series_name = ? AND m.bank = 'target' AND m.is_primary = 1
          AND (? = '' OR COALESCE(m.style_profile_id, '') IN ('', ?))
        ORDER BY link.slot, CASE WHEN m.style_profile_id = ? THEN 0 ELSE 1 END, m.created_at DESC, m.id
    """, (cid, cid, proj['id'], proj.get('series_name') or 'Default Series', style, style, style))
    return [
        _Visual('sheet', f"Established Character Style Sheet: {r['character_name']} — {r['form_name']}",
                Path(r['file_path']), r['id'])
        for r in rows.fetchall() if r['id'] in anchor_ids and r['file_path']
    ]


def _prepare_visuals(candidates: list[_Visual], work_dir: Path) -> list[_Visual]:
    """Validate off the event loop; missing references must not shift labels or use a slot."""
    ready = []
    forms = set()
    for item in candidates:
        if item.kind == 'sheet' and (len(forms) >= 2 or item.form_id in forms
                                     or any(v.path == item.path for v in ready)):
            continue
        try:
            if not item.path.is_file():
                continue
            if item.kind == 'clip_strip':
                result = media.chat_clip_strip(item.path, work_dir)
                if result:
                    path, frames = result
                    labels = ', '.join(f'F{i}' for i in frames)
                    ready.append(_Visual(item.kind, f'{item.label}, left to right: {labels} (last = N-1)', path))
                continue
            with Image.open(item.path) as image:
                image.load()
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
        ready.append(item)
        if item.form_id:
            forms.add(item.form_id)
    return ready


def _build_workspace_context(
    conn,
    proj: Dict[str, Any],
    target_chunk: Optional[Dict[str, Any]],
    selected_chunk_ids: List[str],
    *,
    include_frame: bool = True,
    include_character_sheets: bool = True,
) -> tuple[str, list[_Visual]]:
    project_id = proj["id"]
    total_chunks = int(
        conn.execute("SELECT COUNT(*) AS n FROM chunks WHERE project_id = ?", (project_id,)).fetchone()["n"]
    )
    rendered_chunks = int(
        conn.execute(
            """
            SELECT COUNT(DISTINCT c.id) AS n FROM chunks c
            JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1
            WHERE c.project_id = ?
            """,
            (project_id,),
        ).fetchone()["n"]
    )
    kf_chunks = int(
        conn.execute(
            """
            SELECT COUNT(DISTINCT c.id) AS n FROM chunks c
            JOIN keyframe_takes kt ON kt.chunk_id = c.id AND kt.is_active = 1
            WHERE c.project_id = ?
            """,
            (project_id,),
        ).fetchone()["n"]
    )
    recent_jobs = [
        dict(r)
        for r in conn.execute(
            """
            SELECT id, job_type, chunk_id, status, stage_label, error_message, created_at
            FROM jobs
            WHERE project_id = ?
            ORDER BY created_at DESC LIMIT 6
            """,
            (project_id,),
        ).fetchall()
    ]

    lines: List[str] = [
        f"PROJECT: {proj['name']} (id={project_id}, series={proj.get('series_name') or 'Default'})",
        f"FORMAT: {proj.get('width')}x{proj.get('height')} @ {proj.get('effective_fps')}fps | "
        f"Default Image={proj.get('default_image_model')} | Default Video={proj.get('default_video_model')}",
        f"PROGRESS: {total_chunks} chunks total | {kf_chunks} with keyframes | {rendered_chunks} rendered clips",
    ]
    if selected_chunk_ids:
        lines.append(f"SELECTED_CHUNK_COUNT: {len(selected_chunk_ids)}")

    if recent_jobs:
        job_bits = []
        for j in recent_jobs[:4]:
            err = f" ERROR={str(j.get('error_message') or '')[:120]}" if j.get("error_message") else ""
            job_bits.append(f"- {j['job_type']} [{j['status']}] {j.get('stage_label') or ''}{err}")
        lines.append("RECENT JOBS:\n" + "\n".join(job_bits))

    images: list[_Visual] = []
    if target_chunk:
        cid = target_chunk["id"]
        cidx = int(target_chunk["chunk_index"])
        an = db.row_to_dict(conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (cid,)).fetchone())
        kf = db.row_to_dict(
            conn.execute(
                "SELECT id, version, model_id, file_path FROM keyframe_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                (cid,),
            ).fetchone()
        )
        vt = db.row_to_dict(
            conn.execute(
                "SELECT id, version, model_id, file_path FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                (cid,),
            ).fetchone()
        )
        chunk_jobs = [
            dict(r)
            for r in conn.execute(
                "SELECT job_type, status, stage_label, error_message FROM jobs WHERE chunk_id = ? ORDER BY created_at DESC LIMIT 3",
                (cid,),
            ).fetchall()
        ]
        params = db.parse_json_col(target_chunk.get("params_json"), {})
        lines.append(
            f"\nACTIVE CHUNK: #{cidx:04d} (id={cid}, scene=S{target_chunk.get('scene_index')}, "
            f"{target_chunk.get('original_frame_count')}f estimated [-1 = last decoded frame], "
            f"current_keyframe_frame_offset={int(target_chunk.get('keyframe_frame_offset') or 0)}, "
            f"{float(target_chunk.get('duration_sec') or 0):.2f}s, "
            f"continuity={target_chunk.get('continuity_mode')}, video_model_override={target_chunk.get('video_model_override') or 'default'})"
        )
        act_vt_ctx = conn.execute(
            "SELECT id, version, model_id, source_in_frame, source_out_frame FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
            (cid,),
        ).fetchone()
        if act_vt_ctx:
            from .. import otio_ranges
            cov_ctx = otio_ranges.compute_chunk_take_coverage(target_chunk, dict(act_vt_ctx))
            if cov_ctx and cov_ctx.get("is_partial"):
                lines.append(
                    f"OTIO PARTIAL TAKE COVERAGE: active take v{cov_ctx['take_version']} ({cov_ctx['take_id']}) preserves "
                    f"{cov_ctx['covered_frames']}/{cov_ctx['total_frames']}f (local frames {cov_ctx['covered_local_range'][0]}..{cov_ctx['covered_local_range'][1] - 1}; "
                    f"missing_head={cov_ctx['missing_head_frames']}f, missing_tail={cov_ctx['missing_tail_frames']}f). "
                    "Proposing `reroll_video` on MiniMax H3 will automatically run OTIO Partial Extend (rendering ONLY the missing delta frames and morph-stitching onto the preserved take)."
                )
        neighbor_rows = conn.execute(
            """
            SELECT c.id, c.chunk_index, c.scene_index, c.original_frame_count, c.start_sec, c.end_sec,
                   (SELECT COUNT(*) FROM keyframe_takes kt WHERE kt.chunk_id = c.id AND kt.is_active = 1) AS has_kf,
                   (SELECT COUNT(*) FROM video_takes vt WHERE vt.chunk_id = c.id AND vt.is_active = 1) AS has_vid
            FROM chunks c
            WHERE c.project_id = ? AND c.chunk_index IN (?, ?, ?)
            ORDER BY c.chunk_index ASC
            """,
            (project_id, cidx - 1, cidx + 1, cidx + 2),
        ).fetchall()
        if neighbor_rows:
            nb_parts = []
            for nr in neighbor_rows:
                rel = "prev" if nr["chunk_index"] == cidx - 1 else (
                    "next" if nr["chunk_index"] == cidx + 1 else "next+1"
                )
                nb_parts.append(
                    f"{rel}=#{int(nr['chunk_index']):04d}(id={nr['id']}, S{nr['scene_index']}, "
                    f"{int(nr['original_frame_count'] or 0)}f, {float(nr['start_sec'] or 0):.2f}s-{float(nr['end_sec'] or 0):.2f}s, "
                    f"kf={'yes' if nr['has_kf'] else 'no'}, vid={'yes' if nr['has_vid'] else 'no'})"
                )
            lines.append("ADJACENT CHUNKS: " + " | ".join(nb_parts))
        if target_chunk.get("dialogue_text"):
            lines.append(f"DIALOGUE: {target_chunk['dialogue_text']}")
        tagged_forms = conn.execute(
            """
            SELECT cf.id AS form_id, c.name AS char_name, cf.name AS form_name
            FROM chunk_character_forms ccf
            JOIN character_forms cf ON cf.id = ccf.form_id
            JOIN characters c ON c.id = cf.character_id
            WHERE ccf.chunk_id = ?
            ORDER BY ccf.slot ASC
            """,
            (cid,),
        ).fetchall()
        if tagged_forms:
            lines.append(
                "TAGGED_CHARACTER_FORMS: "
                + ", ".join(f"{r['char_name']} — {r['form_name']} (form_id={r['form_id']})" for r in tagged_forms)
            )
        else:
            lines.append("TAGGED_CHARACTER_FORMS: none")
        if target_chunk.get("style_prompt_override"):
            lines.append(f"STYLE_PROMPT_OVERRIDE: {target_chunk['style_prompt_override'][:350]}")
        if target_chunk.get("video_prompt_override"):
            lines.append(f"VIDEO_PROMPT_OVERRIDE: {target_chunk['video_prompt_override'][:350]}")
        if params.get("video"):
            lines.append(f"VIDEO_PARAMS: {json.dumps(params.get('video'))[:300]}")
        if params.get('image'):
            lines.append(f"IMAGE_PARAMS: {json.dumps(params['image'])[:300]}")
        recent = conn.execute('SELECT id, version FROM keyframe_takes WHERE chunk_id=? ORDER BY version DESC LIMIT 6',
                              (cid,)).fetchall()
        if recent:
            lines.append('SAVED KEYFRAMES (IDs only): ' + ', '.join(f"v{t['version']} id={t['id']}" for t in recent))
        if kf:
            lines.append(f"ACTIVE_KEYFRAME: v{kf['version']} ({kf['model_id']}, id={kf['id']})")
        else:
            lines.append("ACTIVE_KEYFRAME: none (do not assume a saved take is active)")
        anchor_ids = characters_service.anchor_identity_ids(an, int(target_chunk.get('keyframe_frame_offset') or 0))
        if include_frame:
            if target_chunk.get('source_keyframe_path'):
                images.append(_Visual('source', 'source keyframe', Path(target_chunk['source_keyframe_path'])))
            if kf and kf.get('file_path'):
                images.append(_Visual('keyframe', f"active keyframe v{kf['version']}", Path(kf['file_path'])))
            if vt and vt.get('file_path'):
                images.append(_Visual('clip_strip', f"Rendered Clip Strip v{vt['version']}", Path(vt['file_path'])))
            if include_character_sheets and anchor_ids:
                images.extend(_sheet_candidates(conn, proj, cid, anchor_ids))
        lines.append(f"ANCHOR IDENTITY CANDIDATES: {sorted(anchor_ids)} (not proof of attachment)")
        if an and an.get("status") == "completed":
            raw_recs = db.parse_json_col(an.get("recommended_sheets_json"), [])
            if isinstance(raw_recs, list) and raw_recs and not anchor_ids:
                cur_off = int(target_chunk.get("keyframe_frame_offset") or 0)
                if not any(isinstance(r, dict) and "anchor_offset" in r for r in raw_recs):
                    lines.append(
                        "LEGACY_ANALYSIS_STALE: recommended_sheets lacks anchor_offset (pre-v0.7.0 analysis) — "
                        "style sheets are withheld until re-analyzed; offer queue_analyze to refresh anchor-bound style sheets."
                    )
                elif all(isinstance(r, dict) and r.get("anchor_offset") != cur_off for r in raw_recs):
                    lines.append(
                        f"ANALYSIS_OFFSET_STALE: recommended_sheets was analyzed for a different frame than offset={cur_off} — "
                        "offer queue_analyze to refresh anchor-bound style sheets."
                    )
        if an:
            lines.append(f"TEMPORAL ENTRANCES ONLY: {str(an.get('mid_chunk_entrances_json') or '[]')[:240]}")
        if vt:
            lines.append(f"ACTIVE_VIDEO_TAKE: v{vt['version']} ({vt['model_id']}, id={vt['id']})")
        lines.extend(_recent_video_attempts(conn, project_id, cid))
        if an:
            lines.append(
                f"ANALYSIS: scene_type={an.get('scene_type')}, camera={an.get('camera_motion')}, "
                f"motion_intensity={an.get('motion_intensity')}, motion={str(an.get('motion_description') or '')[:220]}"
            )
            if an.get("video_advisory"):
                lines.append(f"ADVISORY: {str(an['video_advisory'])[:220]}")
        if chunk_jobs:
            cj = "; ".join(
                f"{j['job_type']}={j['status']}" + (f"({str(j['error_message'])[:90]})" if j.get("error_message") else "")
                for j in chunk_jobs
            )
            lines.append(f"CHUNK_RECENT_JOBS: {cj}")

    return "\n".join(lines), images


@router.get("/projects/{project_id}/chat/messages")
async def list_director_chat_messages(project_id: str, limit: int = 60):
    with db.db_conn() as conn:
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM director_chat_messages
                    WHERE project_id = ?
                    ORDER BY created_at DESC LIMIT ?
                ) sub
                ORDER BY created_at ASC
                """,
                (project_id, max(1, min(200, int(limit)))),
            ).fetchall()
        ]
    return {"messages": [_serialize_message(r) for r in rows]}


@router.delete("/projects/{project_id}/chat/messages")
async def clear_director_chat_messages(project_id: str):
    with db.db_conn() as conn:
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        conn.execute("DELETE FROM director_chat_messages WHERE project_id = ?", (project_id,))
    return {"cleared": True}


@router.post("/projects/{project_id}/chat/messages")
async def send_director_chat_message(project_id: str, body: DirectorChatSendRequest, request: Request):
    user_text = body.message.strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    # Enforce Frontier permissions: non-admin users without Frontier access stay strictly Local ($0)
    req_user = request.state.director_user if request else auth.resolve_user_optional(request)
    can_use_frontier = True if req_user is None else auth.user_can_use_frontier(req_user)
    f_cfg = frontier.get_frontier_settings()
    strict_local = bool(f_cfg.get("strict_local_only"))

    eff_mode = body.engine_mode
    if not can_use_frontier or strict_local:
        eff_mode = "local"

    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        target_chunk = _resolve_target_chunk(conn, project_id, body.chunk_id, user_text)
        context_text, ctx_images = _build_workspace_context(
            conn, proj, target_chunk, body.selected_chunk_ids, include_frame=body.include_frame,
            include_character_sheets=body.include_character_sheets,
        )
        char_bible_block, char_bible_visuals = _build_character_bible_context(conn, proj, user_text)
        if body.include_frame and body.include_character_sheets and char_bible_visuals:
            ctx_images.extend(char_bible_visuals)

        history_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT role, content FROM (
                    SELECT role, content, created_at FROM director_chat_messages
                    WHERE project_id = ?
                    ORDER BY created_at DESC LIMIT 8
                ) sub
                ORDER BY created_at ASC
                """,
                (project_id,),
            ).fetchall()
        ]

        user_msg_id = db.new_id("dcm")
        user_now = db.utc_now()
        conn.execute(
            """
            INSERT INTO director_chat_messages (
                id, project_id, chunk_id, chunk_index, role, content,
                actions_json, applied_action_ids_json, undo_snapshots_json, provider_model, created_at
            ) VALUES (?, ?, ?, ?, 'user', ?, '[]', '[]', '{}', '', ?)
            """,
            (
                user_msg_id,
                project_id,
                target_chunk["id"] if target_chunk else None,
                int(target_chunk["chunk_index"]) if target_chunk else None,
                user_text,
                user_now,
            ),
        )
        user_msg_row = db.row_to_dict(
            conn.execute("SELECT * FROM director_chat_messages WHERE id = ?", (user_msg_id,)).fetchone()
        )

    visuals = await asyncio.to_thread(_prepare_visuals, ctx_images, Path(proj['work_dir']))
    attached_imgs = [v.path for v in visuals]
    context_text += '\nFRAME INPUT: ' + (', '.join(v.label for v in visuals) or 'none')
    if visuals:
        context_text += '\nVISUAL INPUTS IN ATTACHMENT ORDER:\n' + '\n'.join(
            f'{i}. [{v.label}]' for i, v in enumerate(visuals, 1)
        )

    history_block = "\n".join(
        f"{'User' if h['role'] == 'user' else 'Director'}: {str(h['content'])[:400]}"
        for h in history_rows
    )

    # Load dynamic Git-versioned Harness Skills + private Per-Series Playbook lessons
    series_key = str(proj.get("series_name") or proj.get("name") or "Default").strip()
    owner_uid = str(proj.get("owner_user_id") or "").strip()
    skill_query = f"{user_text}\n{context_text}"
    matched_skills = skill_loader.select_harness_skills(user_text, context_text=context_text, max_skills=3)
    skills_block = "\n\n".join(sk.body for sk in matched_skills)

    series_lessons_block = ""
    episode_scan_block = ""
    episode_audit_block = ""
    with db.db_conn() as conn:
        episode_scan_block = _build_episode_scan_context(conn, project_id, user_text, max_rows=28)
        audit_triggers = (
            "audit", "overnight", "upgrade", "drift", "unrendered", "missing", "weak",
            "legacy", "wan22", "ltx23", "progress", "remaining", "batch", "campaign",
            "lora", "dojo", "a/b", "ab test", "quality", "status",
        )
        if any(t in user_text.lower() for t in audit_triggers):
            try:
                aud = episode_audit.audit_episode_quality(conn, project_id, max_candidates=20)
                episode_audit_block = episode_audit.format_audit_for_director(aud)
            except Exception:
                episode_audit_block = ""
        raw_lessons = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM series_lessons
                WHERE owner_user_id = ? AND series_name = ? AND status = 'active'
                ORDER BY updated_at DESC LIMIT 40
                """,
                (owner_uid, series_key),
            ).fetchall()
        ]
        if raw_lessons:
            q_low = skill_query.lower()
            scored_lessons = []
            for ls in raw_lessons:
                l_tags = [str(t).lower() for t in db.parse_json_col(ls.get("tags_json"), [])]
                hits = sum(1 for t in l_tags if t and t in q_low)
                if str(ls.get("category") or "").lower() in q_low:
                    hits += 1
                scored_lessons.append((hits, float(ls.get("confidence") or 0.85), ls))
            scored_lessons.sort(key=lambda x: (x[0], x[1]), reverse=True)
            top_lessons = [ls for _, _, ls in scored_lessons[:5]]
            for ls in top_lessons:
                conn.execute("UPDATE series_lessons SET use_count = use_count + 1 WHERE id = ?", (ls["id"],))
            series_lessons_block = "\n".join(
                f"- [{ls.get('category')}] **{ls.get('title')}**: {ls.get('lesson_text')}"
                for ls in top_lessons
            )

    system_prompt = (
        "You are Videepo Studio Director, an embedded AI co-director inside the Videepo video-to-video & upscale workbench.\n"
        "Be concise, practical, and grounded strictly in the live workspace state below.\n"
        "Never grade unseen media. A single frame cannot verify motion or rule out cuts. Distinguish stored QA from your observations. "
        "Use the selected source anchor, not a generated take or whole-clip cast, for sheet selection. "
        "No character sheets for empty or uncertain anchors, tiny distant subjects or later arrivals. "
        "Compare the active keyframe and rendered clip samples to each attached established style sheet: "
        "armor/fur/scales, colors, head sculpt and proportions. Locate drift by frame; specify a corrected "
        "prompt, form/sheet correction or replacement keyframe. Do not copy the sheet pose or background. "
        "Check the rendered strip for late reveals, missing exits, transformation breaks, mouth poses and framing. "
        "These are sparse output frames, not source timecodes or audio; do not certify lip sync or unseen motion. "
        "Reanalyze after repicking. Keep entrances in motion guidance. Verify cuts on consecutive frames; "
        "whip-pans and zooms can fool sparse strips. Hold safety refusals for review; never retry or reroute automatically.\n"
        "Before a retry, identify the defect and change a relevant setting from the failed take; do not repeat a failed recipe.\n"
        "When the user asks to change chunk settings, fix a render/lip-sync/lighting issue, split a scene, switch models "
        "(ltx23, minimax_h3, wan22_vace, cloud_gemini_omni), extract a G1 layer onto G2+ "
        "(extract_g1_layer with extract_mode sam3_prompt and a concrete mask_prompt, subject_matte, luma_vfx or "
        "chroma_key), or queue a keyframe/video/autopilot job, propose 1-3 concrete, safe action cards "
        "in `actions` that the user can click to apply with 1 click.\n"
        "If the user is just asking a question or brainstorming, return `actions: []`.\n"
        "Only change requested settings: use patch.params.video for video knobs and patch.params.image for image "
        "knobs; keep complete prompt overrides directly in patch. Use null for unused fields, [] for no dependencies. "
        "local_fallback defaults to false; only propose true with explicit operator approval for one queue_keyframe "
        "with model_id flux2_dev. Never chain a fallback.\n"
        "pick_keyframe selects a source frame with signed frame_offset (-1 means last decoded); activate_keyframe "
        "selects a saved take by keyframe_take_id, never by version. queue_analyze refreshes a chunk's Vision "
        "Analysis (use after pick_keyframe or when LEGACY_ANALYSIS_STALE / ANALYSIS_OFFSET_STALE appears). "
        "flag_split_review opens preview only. "
        "For structural chunk boundary edits: prefer `open_split_preview` whenever the exact split frame is visually "
        "ambiguous or in a fast single scene so the operator can nudge the exact frame interactively; use `split_chunk` "
        "(with `chunk_id` + `split_frame`) only when the user gives an explicit frame number. Use `merge_adjacent_chunks` "
        "(with contiguous `merge_chunk_ids` from ADJACENT CHUNKS or EPISODE CHUNK SCAN, `archive_rendered_takes: true`) to "
        "combine 2-6 adjacent chunks, and `shift_chunk_boundary` (`chunk_id`, adjacent `target_chunk_id`, `shift_frames`) "
        "to atomically move N frames from one chunk's boundary into its prev/next neighbor. Never tell the user to drag "
        "clip edges on the timeline track to merge chunks. "
        "When the user wants to fix or redesign a character form's Target Style Sheet end-to-end, propose "
        "`update_character_form` (exact `form_id` + concrete `form_patch` with `target_description`, cleaned "
        "`source_description`, and optional `pin_source_chunk_id`/`pin_source_frame_offset`/`pin_source_view_angle` "
        "when a clean full-body show frame should anchor the Source Bank) chained via `depends_on` to "
        "`rebuild_character_sheet` (`form_id`, `rebuild_mode: 'full_redesign'`, and concrete `design_directive`). "
        "When the user defines or refines a character's physical transformation choreography (e.g. alternate-to-primary "
        "motion beats), propose `update_character_transformation` (exact `character_id` from SERIES CHARACTER BIBLE "
        "FORMS + `transformation_patch` with `direction`, `summary`, `opening_beat`, `midpoint_beat`, `lock_in_beat`, "
        "`anti_morph_negatives`, and `mid_anchor_guidance`) so future transformation shots reuse those beats automatically. "
        "Only on user request, propose save_series_lesson with lesson {title, category, tags, lesson_text} for "
        "an observed, reusable result. Never claim actions are already applied.\n"
        "- Additional toolbelt actions: `assign_chunk_characters` (`chunk_id`, `form_ids`, `replace_forms`) to tag registered character forms onto a chunk; `detect_chunk_cuts` (`chunk_id`) to run exact frame-level MAD + histogram cut/sliver detection; `style_shift_layer` (`chunk_id`, `shift_scope`: `'full_frame'`, `'sam3_mask'`, or `'sam3_replace'`, concrete `source_mask_prompt`/`mask_prompt` to track/remove, plus for `sam3_replace`: `replacement_prompt` and/or `replacement_character_form_id`, optional `target_mask_prompt`, `auto_clean_plate: true`, `clean_plate_dilate_px: 16`, `shift_track`: `'G2'`/`'G3'`/`'G4'`, `shift_output_target`: `'layer'` or `'video_take'`, `shift_transition`: `'hard_cut'`/`'flash_pop'`/`'ripple_wipe'`, `shift_transition_frames`, `shift_beats`: list of `{start_frame, end_frame, style_profile_id, reuse_base}`) to generate EEAAO rapid style-montages, SAM3-masked within-frame style-shift layers, OR full object/character replacement with automatic G1 clean-plate inpainting and target-side SAM3 alpha extraction; `queue_batch_keyframes` (`batch_mode`, `chunk_ids`, `model_id`, `ignore_direct_override`); `queue_batch_videos` (`batch_mode`, `chunk_ids`, `model_id`, `auto_route_quality_lora: true`, `turbo_lora`) with automatic chain-safe ordering and quality-first MiniMax H3 LightX2V-Silver 8-step defaults; `launch_dojo_ab` (`chunk_ids`, `dojo_stage`, `model_id`, `dojo_variants`); `graduate_dojo_winner` (`dojo_session_id`, `min_frontier_score: 7.5`, `min_margin: 0.5`); and `plan_director_campaign` (`campaign_title`, `campaign_stages`, `max_duration_minutes`, `qa_mode: 'hybrid'`, `frontier_call_cap`, `allow_autonomous_structural_edits: true`) whenever the user asks for an unattended / overnight multi-hour autonomous run!\n"
        "- Never modify Videepo source code, run shell commands, or download external models/LoRAs. Only use already-installed local LoRAs & models.\n"
        "- When proposing multiple ordered steps (e.g., update prompt/frame -> queue keyframe -> queue video -> extract G1 layer, or update_character_form -> rebuild_character_sheet), populate `depends_on` with the preceding action ID(s) so the UI enforces step ordering and waits for async GPU jobs to complete!\n"
        "- When recommending specific candidate chunks from EPISODE CHUNK SCAN, include `jump_to_chunk` action cards (up to 4) with exact `chunk_id` and `chunk_index` so the user can jump straight to each chunk in 1 click.\n"
        "Always use exact `chunk_id` and `chunk_index` from the ACTIVE CHUNK or EPISODE CHUNK SCAN context when proposing chunk actions, and exact `form_id` from SERIES CHARACTER BIBLE FORMS when proposing character style actions.\n\n"
        + (f"=== VIDEEPO HARNESS SKILLS ===\n{skills_block}\n\n" if skills_block else "")
        + (f"=== SERIES PLAYBOOK ({series_key}) ===\n{series_lessons_block}\n\n" if series_lessons_block else "")
        + f"=== LIVE WORKSPACE CONTEXT ===\n{context_text}\n\n"
        + (f"=== {episode_audit_block}\n\n" if episode_audit_block else "")
        + (f"=== {char_bible_block}\n\n" if char_bible_block else "")
        + (f"=== {episode_scan_block}\n\n" if episode_scan_block else "")
        + (f"=== RECENT CONVERSATION ===\n{history_block}\n\n" if history_block else "")
        + f"=== USER MESSAGE ===\n{user_text}"
    )

    provider_model = ""
    reply_text = ""
    raw_actions: List[Dict[str, Any]] = []
    local_err: Optional[str] = None

    if eff_mode in ("auto", "local"):
        try:
            parsed, provider_model = await _run_local_vllm_director_chat(
                vision_url=str(proj.get("vision_url") or config.DEFAULT_VISION_URL),
                vision_model=str(proj.get("vision_model") or config.DEFAULT_VISION_MODEL),
                comfy_url=str(proj.get("comfy_url") or config.DEFAULT_COMFY_URL),
                prompt=system_prompt,
                image_paths=attached_imgs,
                timeout_sec=45.0,
            )
            reply_text = str(parsed.get("reply") or "").strip() or "I reviewed the current workspace context."
            raw_actions = parsed.get("actions") if isinstance(parsed.get("actions"), list) else []
        except Exception as exc:
            local_err = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            if eff_mode == "local":
                raise HTTPException(status_code=503, detail=f"Local Director unavailable: {local_err}")

    if not reply_text:
        try:
            cap = frontier.resolve_capability_provider("vision_director")
            parsed = await frontier.run_frontier_vision_director(
                prompt=system_prompt,
                schema=DIRECTOR_CHAT_SCHEMA,
                image_paths=attached_imgs,
                project_id=project_id,
                is_automation=False,
                timeout_sec=90.0,
            )
            reply_text = str(parsed.get("reply") or "").strip() or "I reviewed the current workspace context."
            raw_actions = parsed.get("actions") if isinstance(parsed.get("actions"), list) else []
            base_label = f"{cap.get('provider') or 'frontier'}:{cap.get('model') or ''}".strip(":")
            provider_model = f"{base_label} (spillover)" if local_err else base_label
        except Exception as exc:
            f_err = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            if local_err:
                raise HTTPException(
                    status_code=502,
                    detail=f"Local Director failed ({local_err}) and Frontier spillover failed: {f_err}",
                )
            raise HTTPException(status_code=502, detail=f"Director Chat unavailable: {f_err}")

    asst_msg_id = db.new_id("dcm")
    asst_now = db.utc_now()
    with db.db_conn() as conn:
        clean_actions = normalize_plan(conn, project_id, target_chunk and target_chunk['id'], raw_actions)
        if len(clean_actions) < len(raw_actions):
            reply_text += '\n\nSome proposed steps were withheld because the plan was incomplete or invalid.'
        conn.execute(
            """
            INSERT INTO director_chat_messages (
                id, project_id, chunk_id, chunk_index, role, content,
                actions_json, applied_action_ids_json, undo_snapshots_json, provider_model, visual_context_json, created_at
            ) VALUES (?, ?, ?, ?, 'assistant', ?, ?, '[]', '{}', ?, ?, ?)
            """,
            (
                asst_msg_id,
                project_id,
                target_chunk["id"] if target_chunk else None,
                int(target_chunk["chunk_index"]) if target_chunk else None,
                reply_text,
                json.dumps(clean_actions),
                provider_model,
                json.dumps([v.kind for v in visuals]),
                asst_now,
            ),
        )
        asst_msg_row = db.row_to_dict(
            conn.execute("SELECT * FROM director_chat_messages WHERE id = ?", (asst_msg_id,)).fetchone()
        )

    return {
        "user_message": _serialize_message(user_msg_row),
        "assistant_message": _serialize_message(asst_msg_row),
    }


def _store_action_state(conn, msg: dict, applied: list[str], snapshots: dict) -> dict:
    # Compare both columns so overlapping requests cannot enqueue twice or lose a job binding.
    result = conn.execute(
        """UPDATE director_chat_messages SET applied_action_ids_json=?, undo_snapshots_json=?
           WHERE id=? AND applied_action_ids_json=? AND undo_snapshots_json=?""",
        (json.dumps(applied), json.dumps(snapshots), msg['id'], msg['applied_action_ids_json'],
         msg['undo_snapshots_json']),
    )
    if result.rowcount != 1:
        raise HTTPException(409, 'Action state changed; reload chat')
    return dict(conn.execute('SELECT * FROM director_chat_messages WHERE id=?', (msg['id'],)).fetchone())


@router.post("/projects/{project_id}/chat/messages/{message_id}/actions/{action_id}/apply")
async def apply_director_chat_action(
    project_id: str,
    message_id: str,
    action_id: str,
    request: Request,
):
    with db.db_conn() as conn:
        msg = db.row_to_dict(
            conn.execute(
                "SELECT * FROM director_chat_messages WHERE id = ? AND project_id = ?",
                (message_id, project_id),
            ).fetchone()
        )
        if not msg:
            raise HTTPException(status_code=404, detail="Chat message not found")
        actions = db.parse_json_col(msg.get("actions_json"), [])
        action = next((a for a in actions if a.get("id") == action_id), None)
        if not action:
            raise HTTPException(status_code=404, detail="Action not found on message")
        try:
            action = normalize_card(conn, project_id, msg.get('chunk_id'), action)
        except ValueError as exc:
            raise HTTPException(422, 'Invalid Director card or stale target; request a new plan') from exc

        applied_ids: List[str] = db.parse_json_col(msg.get("applied_action_ids_json"), [])
        undo_snaps: Dict[str, Any] = db.parse_json_col(msg.get("undo_snapshots_json"), {})
        act_type = action["type"]
        if '__extracting__' in undo_snaps:
            raise HTTPException(409, 'Layer extraction in progress; check the timeline before retrying')
        if '__structural__' in undo_snaps:
            raise HTTPException(409, 'Chunk boundary edit in progress; reload project before retrying')
        if action_id in applied_ids:
            raise HTTPException(409, 'Action already applied')
        for dep in action['depends_on']:
            if dep not in applied_ids:
                raise HTTPException(409, 'Apply the prerequisite step first')
            job_id = undo_snaps.get('__jobs__', {}).get(dep)
            if job_id and not conn.execute(
                "SELECT 1 FROM jobs WHERE id=? AND project_id=? AND status='completed'", (job_id, project_id)
            ).fetchone():
                raise HTTPException(409, 'Prerequisite job has not completed successfully')
        chunk_id = action.get("chunk_id") or msg.get("chunk_id")

        updated_chunk = None
        queued_jobs: List[Dict[str, Any]] = []
        ui_intent: Optional[Dict[str, Any]] = None
        jm = getattr(request.app.state, "job_manager", None)

        pending_job_spec: Optional[Dict[str, Any]] = None
        pending_batch_jobs: List[Dict[str, Any]] = []
        pending_g1_extract: Optional[Dict[str, Any]] = None
        pending_structural_op: Optional[Dict[str, Any]] = None
        action_result_meta: Optional[Dict[str, Any]] = None
        lesson = None

        patch = action['patch']
        overrides = patch.get('params', {})
        if patch or 'frame_offset' in action:
            if not chunk_id:
                raise HTTPException(status_code=400, detail="No chunk associated with this action")
            chunk = db.row_to_dict(
                conn.execute("SELECT * FROM chunks WHERE id = ? AND project_id = ?", (chunk_id, project_id)).fetchone()
            )
            proj_row = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            if not chunk or not proj_row:
                raise HTTPException(status_code=404, detail="Target chunk not found")

            touched = ['params_json' if k == 'params' else k for k in patch]
            if 'frame_offset' in action:
                # Prefer source_clip_raw_path (exact 1:1 original_frame_count frame space, even on split chunks
                # where source_clip_av_path may have been re-muxed at a higher playback fps).
                clip_str = (
                    chunk.get("source_clip_raw_path")
                    if chunk.get("source_clip_raw_path") and Path(chunk["source_clip_raw_path"]).is_file()
                    else chunk.get("source_clip_av_path")
                )
                if not clip_str or not Path(clip_str).is_file():
                    raise HTTPException(404, 'Source chunk clip missing on disk')
                # Keep prior bytes intact for Undo, and never commit a signed or estimated index.
                dst = Path(proj_row['work_dir']) / 'source_keyframes' / f"{db.new_id('chat')}.png"
                try:
                    offset, _ = await asyncio.to_thread(media.extract_specific_frame, Path(clip_str),
                                                        action['frame_offset'], dst)
                except (RuntimeError, OSError) as exc:
                    raise HTTPException(422, 'Cannot decode the selected source frame') from exc
                touched.extend(('source_keyframe_path', 'keyframe_frame_offset'))
                conn.execute('UPDATE chunks SET source_keyframe_path=?, keyframe_frame_offset=? WHERE id=?',
                             (str(dst), offset, chunk_id))

            _apply_chunk_patch(conn, chunk_id, ChunkUpdateRequest.model_validate(patch))
            if act_type not in ('queue_video', 'queue_keyframe'):
                current = conn.execute('SELECT * FROM chunks WHERE id=?', (chunk_id,)).fetchone()
                undo_snaps[action_id] = {
                    'chunk_id': chunk_id,
                    'before': {k: chunk[k] for k in touched},
                    'expected': {k: current[k] for k in touched},
                }
            hydrated = _hydrate_chunks(project_id, conn, chunk_id_filter=chunk_id)
            updated_chunk = hydrated[0] if hydrated else None

        elif act_type == 'activate_keyframe':
            conn.execute('UPDATE keyframe_takes SET is_active=0 WHERE chunk_id=?', (chunk_id,))
            activated = conn.execute('UPDATE keyframe_takes SET is_active=1 WHERE chunk_id=? AND id=?',
                                     (chunk_id, action['keyframe_take_id']))
            if not activated.rowcount:
                raise HTTPException(404, 'Keyframe take no longer available')
            updated_chunk = _hydrate_chunks(project_id, conn, chunk_id)[0]

        elif act_type == 'save_series_lesson':
            body = SeriesLessonCreateRequest(**action['lesson'], source_chunk_id=chunk_id, source_message_id=message_id)
            lesson = _insert_series_lesson(conn, project_id, body)['lesson']

        elif act_type == "jump_to_chunk":
            if not chunk_id:
                raise HTTPException(status_code=400, detail="No chunk associated with jump action")
            ui_intent = {
                "kind": "jump_to_chunk",
                "chunk_id": chunk_id,
            }

        elif act_type in ('open_split_preview', 'flag_split_review'):
            if not chunk_id:
                raise HTTPException(status_code=400, detail="No chunk associated with split preview")
            ui_intent = {
                "kind": "open_split_preview",
                "chunk_id": chunk_id,
                "split_frame": action.get("split_frame"),
            }

        elif act_type == "split_chunk":
            if not chunk_id:
                raise HTTPException(status_code=400, detail="No chunk associated with split_chunk")
            if chunk_coalesce.has_active_project_jobs(conn, project_id):
                raise HTTPException(status_code=409, detail="Cannot split chunks while jobs are queued or running for this project.")
            split_f = int(action.get("split_frame") or 0)
            if split_f < 1:
                raise HTTPException(status_code=400, detail="split_frame must be >= 1")
            pending_structural_op = {
                "kind": "split_chunk",
                "chunk_id": chunk_id,
                "split_frame": split_f,
            }

        elif act_type == "merge_adjacent_chunks":
            if chunk_coalesce.has_active_project_jobs(conn, project_id):
                raise HTTPException(status_code=409, detail="Cannot merge chunks while jobs are queued or running for this project.")
            merge_ids = list(action.get("merge_chunk_ids") or [])
            archive_flag = bool(action.get("archive_rendered_takes", True))
            try:
                validated = chunk_coalesce.validate_manual_merge_selection(
                    conn, project_id, merge_ids, archive_rendered_takes=archive_flag
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            pending_structural_op = {
                "kind": "merge_adjacent_chunks",
                "group": validated["group"],
                "archive_rendered_takes": archive_flag,
                "lead_chunk_id": validated["group"]["lead_chunk_id"],
            }

        elif act_type == "shift_chunk_boundary":
            if not chunk_id:
                raise HTTPException(status_code=400, detail="No source chunk associated with shift_chunk_boundary")
            if chunk_coalesce.has_active_project_jobs(conn, project_id):
                raise HTTPException(status_code=409, detail="Cannot shift chunk boundaries while jobs are queued or running for this project.")
            target_cid = str(action.get("target_chunk_id") or "")
            shift_f = int(action.get("shift_frames") or 0)
            archive_flag = bool(action.get("archive_rendered_takes", True))
            src_row = conn.execute(
                "SELECT id, chunk_index, original_frame_count FROM chunks WHERE project_id = ? AND id = ?",
                (project_id, chunk_id),
            ).fetchone()
            tgt_row = conn.execute(
                "SELECT id, chunk_index FROM chunks WHERE project_id = ? AND id = ?",
                (project_id, target_cid),
            ).fetchone()
            if not src_row or not tgt_row:
                raise HTTPException(status_code=404, detail="Source or target chunk not found")
            src_idx = int(src_row["chunk_index"])
            tgt_idx = int(tgt_row["chunk_index"])
            if abs(tgt_idx - src_idx) != 1:
                raise HTTPException(status_code=400, detail="Target chunk must be immediately adjacent to source chunk")
            src_frames = int(src_row["original_frame_count"] or 0)
            direction = "to_next" if tgt_idx > src_idx else "to_prev"
            split_f = (src_frames - shift_f) if direction == "to_next" else shift_f
            if src_frames < 2 or split_f < 1 or split_f >= src_frames:
                raise HTTPException(
                    status_code=400,
                    detail=f"Cannot shift {shift_f} frames out of a {src_frames}-frame chunk",
                )
            pending_structural_op = {
                "kind": "shift_chunk_boundary",
                "chunk_id": chunk_id,
                "target_chunk_id": target_cid,
                "split_frame": split_f,
                "direction": direction,
                "archive_rendered_takes": archive_flag,
            }

        elif act_type == "update_character_transformation":
            char_id = action.get("character_id")
            tpatch = action.get("transformation_patch") or {}
            crow = db.row_to_dict(
                conn.execute("SELECT * FROM characters WHERE id = ?", (char_id,)).fetchone()
            )
            if not crow:
                raise HTTPException(status_code=404, detail="Character not found")
            before_json = str(crow.get("transformation_beats_json") or "{}")
            merged_beats = characters_service.merge_transformation_beat_patch(before_json, tpatch)
            new_json = json.dumps(merged_beats)
            conn.execute(
                "UPDATE characters SET transformation_beats_json = ?, updated_at = ? WHERE id = ?",
                (new_json, db.utc_now(), char_id),
            )
            undo_snaps[action_id] = {
                "kind": "character_transformation",
                "character_id": char_id,
                "before_json": before_json,
                "expected_json": new_json,
            }
            ui_intent = {"kind": "refresh_characters", "character_id": char_id}

        elif act_type == "update_character_form":
            form_id = action.get("form_id")
            fpatch = action.get("form_patch") or {}
            frow = db.row_to_dict(
                conn.execute(
                    """
                    SELECT cf.*, c.name AS character_name, c.series_name
                    FROM character_forms cf JOIN characters c ON c.id = cf.character_id
                    WHERE cf.id = ?
                    """,
                    (form_id,),
                ).fetchone()
            )
            if not frow:
                raise HTTPException(status_code=404, detail="Character form not found")

            before_vals: Dict[str, Any] = {}
            sets: List[str] = []
            vals: List[Any] = []
            for col in ("target_description", "source_description", "geometry_mode"):
                if col in fpatch and fpatch[col] is not None:
                    before_vals[col] = frow.get(col)
                    new_v = fpatch[col]
                    if col == "target_description" and isinstance(new_v, str):
                        new_v = characters_service.sanitize_target_description(new_v)
                    elif isinstance(new_v, str):
                        new_v = new_v.strip()
                    sets.append(f"{col} = ?")
                    vals.append(new_v)
            if sets:
                sets.append("updated_at = ?")
                vals.append(db.utc_now())
                vals.append(form_id)
                conn.execute(f"UPDATE character_forms SET {', '.join(sets)} WHERE id = ?", vals)

            pinned_media_id: Optional[str] = None
            prev_primary_src_id: Optional[str] = None
            if fpatch.get("pin_source_chunk_id"):
                pin_cid = fpatch["pin_source_chunk_id"]
                pin_chunk = db.row_to_dict(
                    conn.execute("SELECT * FROM chunks WHERE id = ? AND project_id = ?", (pin_cid, project_id)).fetchone()
                )
                proj_row = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
                if not pin_chunk or not proj_row:
                    raise HTTPException(status_code=404, detail="Source chunk for character reference not found")
                clip_str = (
                    pin_chunk.get("source_clip_raw_path")
                    if pin_chunk.get("source_clip_raw_path") and Path(pin_chunk["source_clip_raw_path"]).is_file()
                    else pin_chunk.get("source_clip_av_path")
                )
                if not clip_str or not Path(clip_str).is_file():
                    raise HTTPException(status_code=404, detail="Source chunk clip missing on disk")
                from .. import embedder, source_cutout
                from .characters import _char_storage_dir

                prev_p = conn.execute(
                    "SELECT id FROM character_media WHERE form_id = ? AND bank = 'source' AND is_primary = 1 LIMIT 1",
                    (form_id,),
                ).fetchone()
                prev_primary_src_id = prev_p["id"] if prev_p else None

                dst_dir = _char_storage_dir(frow["series_name"], form_id) / "source"
                dst_dir.mkdir(parents=True, exist_ok=True)
                mid = db.new_id("cmed")
                dst_png = dst_dir / f"{mid}.png"
                req_off = int(fpatch.get("pin_source_frame_offset") if fpatch.get("pin_source_frame_offset") is not None else 0)
                try:
                    await asyncio.to_thread(media.extract_specific_frame, Path(clip_str), req_off, dst_png)
                except (RuntimeError, OSError) as exc:
                    raise HTTPException(422, "Cannot decode the requested source reference frame") from exc
                try:
                    await asyncio.to_thread(source_cutout.extract_clean_source_cutout, dst_png, dst_png)
                except Exception:
                    pass
                emb, emb_model = await asyncio.to_thread(
                    embedder.compute_image_embedding_with_model, dst_png, allow_download=False
                )
                view_ang = str(fpatch.get("pin_source_view_angle") or "three_quarter")
                conn.execute(
                    "UPDATE character_media SET is_primary = 0 WHERE form_id = ? AND bank = 'source'",
                    (form_id,),
                )
                conn.execute(
                    """
                    INSERT INTO character_media (
                        id, form_id, bank, view_angle, file_path, is_primary, is_sheet,
                        origin, source_chunk_id, embedding_json, embedding_model, created_at
                    ) VALUES (?, ?, 'source', ?, ?, 1, 0, 'director_chat', ?, ?, ?, ?)
                    """,
                    (mid, form_id, view_ang, str(dst_png), pin_cid, json.dumps(emb) if emb else None, emb_model or "", db.utc_now()),
                )
                pinned_media_id = mid

            cur_form = dict(conn.execute("SELECT * FROM character_forms WHERE id = ?", (form_id,)).fetchone())
            undo_snaps[action_id] = {
                "kind": "character_form",
                "form_id": form_id,
                "before": before_vals,
                "expected": {k: cur_form.get(k) for k in before_vals},
                "pinned_media_id": pinned_media_id,
                "prev_primary_src_id": prev_primary_src_id,
            }
            ui_intent = {"kind": "refresh_characters", "form_id": form_id}

        elif act_type == "rebuild_character_sheet":
            if not jm:
                raise HTTPException(status_code=503, detail="Job manager unavailable")
            form_id = action.get("form_id")
            frow = db.row_to_dict(
                conn.execute(
                    """
                    SELECT cf.id, cf.name AS form_name, c.name AS character_name
                    FROM character_forms cf JOIN characters c ON c.id = cf.character_id
                    WHERE cf.id = ?
                    """,
                    (form_id,),
                ).fetchone()
            )
            if not frow:
                raise HTTPException(status_code=404, detail="Character form not found")
            req_user = getattr(request.state, "director_user", None) if request else None
            if req_user is None and request is not None:
                req_user = auth.resolve_user_optional(request)
            can_fr_user = True if req_user is None else auth.user_can_use_frontier(req_user)
            strict_loc = bool(frontier.get_frontier_settings().get("strict_local_only"))
            req_allow_fr = action.get("allow_frontier")
            if req_allow_fr is True and (not can_fr_user or strict_loc):
                raise HTTPException(403, "Frontier sheet rebuild is not enabled for this account")
            eff_allow_fr = bool((can_fr_user and not strict_loc) if req_allow_fr is None else req_allow_fr)
            src_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) AS n FROM character_media WHERE form_id = ? AND bank = 'source' AND is_sheet = 0",
                    (form_id,),
                ).fetchone()["n"]
            )
            rb_mode = str(action.get("rebuild_mode") or "full_redesign")
            is_full = rb_mode != "missing_views_only"
            pending_job_spec = {
                "job_type": "sheet_autopilot",
                "model_id": "frontier_nano_banana" if eff_allow_fr else "flux2_dev",
                "chunk_id": None,
                "chunk_index": None,
                "stage_label": f"Rebuild Target Sheet: {frow['character_name']} — {frow['form_name']} (Director Chat)",
                "payload": {
                    "form_ids": [form_id],
                    "characters_only": False,
                    "run_source_scout": src_cnt == 0,
                    "allow_frontier": eff_allow_fr,
                    "local_view_model": "flux2_dev",
                    "local_candidates_per_angle": 1,
                    "pass_threshold": 7.8,
                    "evaluate_existing_views": False,
                    "force_regenerate_hero": is_full,
                    "replace_existing_views": is_full,
                    "custom_hero_directive": str(action.get("design_directive") or ""),
                },
            }
            ui_intent = {"kind": "refresh_characters", "form_id": form_id}

        elif act_type == "assign_chunk_characters":
            if not chunk_id:
                raise HTTPException(status_code=400, detail="No chunk associated with assign_chunk_characters")
            prev_fids = [
                r["form_id"]
                for r in conn.execute(
                    "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                    (chunk_id,),
                ).fetchall()
            ]
            req_fids = list(action.get("form_ids") or [])
            if action.get("replace_forms"):
                next_fids = list(dict.fromkeys(req_fids))[:6]
            else:
                next_fids = list(dict.fromkeys([*prev_fids, *req_fids]))[:6]
            _apply_chunk_patch(conn, chunk_id, ChunkUpdateRequest(character_form_ids=next_fids))
            undo_snaps[action_id] = {
                "kind": "chunk_characters",
                "chunk_id": chunk_id,
                "before_form_ids": prev_fids,
                "expected_form_ids": next_fids,
            }
            hydrated = _hydrate_chunks(project_id, conn, chunk_id_filter=chunk_id)
            updated_chunk = hydrated[0] if hydrated else None

        elif act_type == "detect_chunk_cuts":
            if not chunk_id:
                raise HTTPException(status_code=400, detail="No chunk associated with detect_chunk_cuts")
            try:
                cut_info = await asyncio.to_thread(
                    cut_detector.analyze_chunk_boundaries,
                    project_id,
                    chunk_id,
                    save_diagnostic_strip=True,
                )
            except (KeyError, FileNotFoundError) as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            action_result_meta = {"kind": "cut_detection", **cut_info}
            top = cut_info.get("top_spike")
            if top:
                ui_intent = {
                    "kind": "open_split_preview",
                    "chunk_id": chunk_id,
                    "split_frame": int(top["frame_idx"]),
                }

        elif act_type == "queue_batch_keyframes":
            if not jm:
                raise HTTPException(status_code=503, detail="Job manager unavailable")
            eff_model = str(action.get("model_id") or "frontier_nano_banana")
            if eff_model.startswith(("cloud_", "frontier_")) and (
                not auth.user_can_use_frontier(auth.get_current_user(request))
                or frontier.get_frontier_settings().get("strict_local_only")
            ):
                raise HTTPException(403, "Frontier keyframes are not enabled for this account")
            bmode = action.get("batch_mode") or "all_ungenerated"
            if bmode == "selected":
                target_cids = list(action.get("chunk_ids") or [])
                ph = ",".join("?" for _ in target_cids)
                crows = conn.execute(
                    f"SELECT id, chunk_index FROM chunks WHERE project_id=? AND id IN ({ph}) ORDER BY chunk_index ASC",
                    (project_id, *target_cids),
                ).fetchall()
            else:
                crows = conn.execute(
                    """
                    SELECT c.id, c.chunk_index FROM chunks c
                    WHERE c.project_id = ? AND c.processing_policy = 'render'
                      AND COALESCE(c.continuity_mode, 'chain') != 'chain'
                      AND NOT EXISTS(SELECT 1 FROM keyframe_takes kt WHERE kt.chunk_id = c.id AND kt.is_active = 1)
                    ORDER BY c.chunk_index ASC
                    """,
                    (project_id,),
                ).fetchall()
                # Also include chunk 0 if ungenerated even when continuity_mode='chain'
                c0 = conn.execute(
                    """
                    SELECT c.id, c.chunk_index FROM chunks c
                    WHERE c.project_id = ? AND c.chunk_index = 0 AND c.processing_policy = 'render'
                      AND NOT EXISTS(SELECT 1 FROM keyframe_takes kt WHERE kt.chunk_id = c.id AND kt.is_active = 1)
                    """,
                    (project_id,),
                ).fetchone()
                if c0 and all(r["id"] != c0["id"] for r in crows):
                    crows = [c0, *crows]
            batch_id = db.new_id("batch")
            ign_ovr = bool(action.get("ignore_direct_override"))
            for r in crows:
                pending_batch_jobs.append(
                    {
                        "batch_id": batch_id,
                        "job_type": "keyframe",
                        "model_id": eff_model,
                        "chunk_id": r["id"],
                        "chunk_index": int(r["chunk_index"]),
                        "stage_label": f"Queued keyframe #{int(r['chunk_index']):04d} ({eff_model} · Director Batch)",
                        "payload": {
                            "model_id": eff_model,
                            "explicit_model": True,
                            "local_fallback": False,
                            "params_override": {},
                            "ignore_direct_override": ign_ovr,
                        },
                    }
                )
            action_result_meta = {"kind": "batch_queued", "batch_id": batch_id, "count": len(pending_batch_jobs)}

        elif act_type == "queue_batch_videos":
            if not jm:
                raise HTTPException(status_code=503, detail="Job manager unavailable")
            eff_model = str(action.get("model_id") or "minimax_h3")
            if eff_model.startswith(("cloud_", "frontier_")) and (
                not auth.user_can_use_frontier(auth.get_current_user(request))
                or frontier.get_frontier_settings().get("strict_local_only")
            ):
                raise HTTPException(403, "Frontier video renders are not enabled for this account")
            bmode = action.get("batch_mode") or "all_unrendered"
            auto_ql = bool(action.get("auto_route_quality_lora", True))
            turbo_spec = lora_registry.resolve_turbo_lora_spec(action.get("turbo_lora"))
            if bmode == "selected":
                target_cids = list(action.get("chunk_ids") or [])
                ph = ",".join("?" for _ in target_cids)
                crows = conn.execute(
                    f"""
                    SELECT c.id, c.chunk_index, c.continuity_mode,
                           EXISTS(SELECT 1 FROM keyframe_takes kt WHERE kt.chunk_id=c.id AND kt.is_active=1) AS has_kf,
                           ca.scene_type, ca.motion_intensity, ca.scene_description
                    FROM chunks c LEFT JOIN chunk_analyses ca ON ca.chunk_id = c.id
                    WHERE c.project_id=? AND c.id IN ({ph})
                    ORDER BY c.chunk_index ASC
                    """,
                    (project_id, *target_cids),
                ).fetchall()
            else:
                crows = conn.execute(
                    """
                    SELECT c.id, c.chunk_index, c.continuity_mode,
                           EXISTS(SELECT 1 FROM keyframe_takes kt WHERE kt.chunk_id=c.id AND kt.is_active=1) AS has_kf,
                           ca.scene_type, ca.motion_intensity, ca.scene_description
                    FROM chunks c LEFT JOIN chunk_analyses ca ON ca.chunk_id = c.id
                    WHERE c.project_id=? AND c.processing_policy='render'
                      AND NOT EXISTS(SELECT 1 FROM video_takes vt WHERE vt.chunk_id=c.id AND vt.is_active=1)
                    ORDER BY c.chunk_index ASC
                    """,
                    (project_id,),
                ).fetchall()
            # Chain-safe ordering: chunks with active keyframes first (ordered by chunk_index), then chain-dependent chunks!
            non_chain_ready = [dict(r) for r in crows if r["has_kf"]]
            chain_followers = [dict(r) for r in crows if not r["has_kf"] and (r["continuity_mode"] or "chain") == "chain"]
            ordered = [*non_chain_ready, *chain_followers]
            batch_id = db.new_id("batch")
            for r in ordered:
                vid_override: Dict[str, Any] = {}
                if eff_model == "minimax_h3":
                    ql, qs = (
                        episode_audit.recommend_h3_quality_lora(r.get("scene_type"), r.get("motion_intensity"), r.get("scene_description"))
                        if auto_ql
                        else ("none", 0.45)
                    )
                    vid_override = {
                        "h3_mode": "ffp",
                        "turbo_lora": turbo_spec["id"],
                        "steps": turbo_spec["steps"],
                        "shift_video": turbo_spec["shift_video"],
                        "shift_audio": 3.0,
                        "task_lora_strength": 1.0,
                        "quality_lora": ql,
                        "quality_lora_strength": qs,
                        "use_char_sheets": True,
                        "megapixels": 0.65,
                    }
                    _apply_chunk_patch(
                        conn,
                        r["id"],
                        ChunkUpdateRequest(video_model_override="minimax_h3", params={"video": vid_override}),
                    )
                pending_batch_jobs.append(
                    {
                        "batch_id": batch_id,
                        "job_type": "video",
                        "model_id": eff_model,
                        "chunk_id": r["id"],
                        "chunk_index": int(r["chunk_index"]),
                        "stage_label": f"Queued video #{int(r['chunk_index']):04d} ({eff_model} · Director Batch)",
                        "payload": {
                            "model_id": eff_model,
                            "explicit_model": True,
                            "params_override": vid_override,
                        },
                    }
                )
            action_result_meta = {"kind": "batch_queued", "batch_id": batch_id, "count": len(pending_batch_jobs)}

        elif act_type == "launch_dojo_ab":
            if not jm:
                raise HTTPException(status_code=503, detail="Job manager unavailable")
            from .. import astra_client
            health = await astra_client.check_astra_health()
            if not health.get("available"):
                raise HTTPException(400, health.get("error") or "Frontier Vision Director is required to judge Dojo trials.")
            d_cids = list(action.get("chunk_ids") or [])[:3]
            d_stage = str(action.get("dojo_stage") or "video")
            d_model = str(action.get("model_id") or "minimax_h3")
            sid = db.new_id("dojo")
            now_d = db.utc_now()
            raw_vars = action.get("dojo_variants") or []
            matrix_variants: List[Dict[str, Any]] = []
            for idx_v, v in enumerate(raw_vars[:6]):
                vp: Dict[str, Any] = {
                    "h3_mode": v.get("h3_mode") or "ffp",
                    "turbo_lora": v.get("turbo_lora") or lora_registry.get_default_turbo_lora_id(),
                    "quality_lora": v.get("quality_lora") or "none",
                    "quality_lora_strength": float(v.get("quality_lora_strength") if v.get("quality_lora_strength") is not None else 0.45),
                    "use_char_sheets": True,
                    "megapixels": 0.65,
                }
                if v.get("steps") is not None:
                    vp["steps"] = int(v["steps"])
                if v.get("shift_video") is not None:
                    vp["shift_video"] = float(v["shift_video"])
                matrix_variants.append({"label": v.get("label") or f"Variant {idx_v + 1}", "model_id": v.get("model_id") or d_model, "params": vp})
            if not matrix_variants:
                tmpl_id = action.get("dojo_template_id") or "minimax_h3_mode_showdown"
                tmpl = dojo_engine.MATRIX_TEMPLATES.get(tmpl_id) or dojo_engine.MATRIX_TEMPLATES["minimax_h3_mode_showdown"]
                matrix_variants = list(tmpl.get("variants") or [])
            d_cfg = {
                "video_model_id": d_model,
                "max_iterations": len(matrix_variants),
                "target_score": 8.5,
                "lock_seed": True,
                "reuse_existing_baseline": False,
                "matrix_variants": matrix_variants,
            }
            sname = f"Director LoRA A/B ({len(matrix_variants)} variants)"
            conn.execute(
                """
                INSERT INTO dojo_sessions (
                    id, project_id, name, mode, stage, status, chunk_ids_json,
                    config_json, summary_json, astra_calls_used, created_at
                ) VALUES (?, ?, ?, 'matrix_sweep', ?, 'queued', ?, ?, '{}', 0, ?)
                """,
                (sid, project_id, sname, d_stage, json.dumps(d_cids), json.dumps(d_cfg), now_d),
            )
            pending_job_spec = {
                "job_type": "dojo",
                "model_id": d_model,
                "chunk_id": None,
                "chunk_index": None,
                "stage_label": f"Dojo: {sname}",
                "payload": {"dojo_session_id": sid},
            }
            action_result_meta = {"kind": "dojo_launched", "dojo_session_id": sid}

        elif act_type == "graduate_dojo_winner":
            sid = str(action.get("dojo_session_id") or "")
            try:
                grad_res = dojo_engine.evaluate_and_graduate_dojo_session(
                    conn,
                    sid,
                    min_frontier_score=float(action.get("min_frontier_score", 7.5)),
                    min_margin=float(action.get("min_margin", 0.5)),
                    apply_to_project_defaults=bool(action.get("apply_to_project_defaults", True)),
                    save_as_preset=bool(action.get("save_as_preset", True)),
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            action_result_meta = {"kind": "dojo_graduation", **grad_res}
            if grad_res.get("graduated"):
                ui_intent = {"kind": "refresh_project", "chunk_id": chunk_id}

        elif act_type == "plan_director_campaign":
            req_user = auth.get_current_user(request)
            stages_raw = list(action.get("campaign_stages") or [])
            norm_stages: List[Dict[str, Any]] = []
            for st in stages_raw:
                st_params: Dict[str, Any] = {}
                if st.get("chunk_ids"):
                    st_params["chunk_ids"] = list(st["chunk_ids"])
                norm_stages.append(
                    {
                        "key": str(st.get("key") or "stage"),
                        "type": str(st.get("type") or "wave_a_unrendered"),
                        "title": str(st.get("title") or st.get("type") or "Stage"),
                        "params": st_params,
                    }
                )
            cfg_ov = {
                "max_duration_minutes": int(action.get("max_duration_minutes") or 300),
                "qa_mode": str(action.get("qa_mode") or "hybrid"),
                "frontier_call_cap": int(action.get("frontier_call_cap") if action.get("frontier_call_cap") is not None else 25),
                "allow_autonomous_structural_edits": bool(action.get("allow_autonomous_structural_edits", True)),
            }
            camp = campaign_runner.create_campaign(
                conn,
                project_id=project_id,
                title=str(action.get("campaign_title") or action.get("label") or "Overnight Autonomous Campaign"),
                brief_text=str(msg.get("content") or "")[:3500],
                stages=norm_stages,
                config_overrides=cfg_ov,
                chat_message_id=message_id,
                created_by_user_id=str((req_user or {}).get("id") or ""),
            )
            try:
                camp = campaign_runner.start_campaign(conn, camp["id"])
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            action_result_meta = {"kind": "campaign_launched", "campaign": camp}
            ui_intent = {"kind": "refresh_campaigns"}

        elif act_type == "extract_g1_layer":
            if not chunk_id:
                raise HTTPException(status_code=400, detail="No chunk associated with G1 layer extraction")
            from . import nle as nle_routes

            # Compute timeline start_frame from current NLE sequence
            proj_row = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            if not proj_row:
                raise HTTPException(status_code=404, detail="Project not found")
            _, cur_rev = nle_routes._ensure_sequence(conn, proj_row)
            tl = db.parse_json_col(cur_rev.get("timeline_json"), {"version": 1, "items": []})
            cursor_f = 0
            found_start = 0
            found_in = 0
            found_out = None
            found_take = None
            for it in tl.get("items") or []:
                if it.get("chunk_id") == chunk_id:
                    found_start = cursor_f
                    found_in = int(it.get("in_frame") or 0)
                    found_out = int(it.get("out_frame") or 0) or None
                    found_take = it.get("video_take_id")
                    break
                cursor_f += max(1, int(it.get("out_frame") or 1) - int(it.get("in_frame") or 0))
            else:
                raise HTTPException(404, 'Chunk not present in the current cut')
            if not found_take:
                active = conn.execute('SELECT id FROM video_takes WHERE chunk_id=? AND is_active=1 '
                                      'ORDER BY version DESC LIMIT 1', (chunk_id,)).fetchone()
                if not active:
                    raise HTTPException(404, 'No generated take for G1 extraction')
                found_take = active['id']
            ex_mode = str(action.get("extract_mode") or "subject_matte")
            if ex_mode not in ("subject_matte", "luma_vfx", "chroma_key", "sam3_prompt"):
                ex_mode = "subject_matte"
            pending_g1_extract = {
                "chunk_id": chunk_id,
                "video_take_id": found_take,
                "in_frame": found_in,
                "out_frame": found_out,
                "start_frame": found_start,
                "track": "G2",
                "mode": ex_mode,
                "key_color": action.get("key_color") or "0x00FF00",
                "mask_prompt": action.get("mask_prompt") or None,
                "label": action.get("label") or None,
            }

        elif act_type == "style_shift_layer":
            if not jm:
                raise HTTPException(status_code=503, detail="Job manager unavailable")
            if not chunk_id:
                raise HTTPException(status_code=400, detail="No chunk associated with style_shift_layer")
            from .. import style_catalog, style_shift
            from . import nle as nle_routes

            proj_row = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            ch_row = db.row_to_dict(
                conn.execute("SELECT * FROM chunks WHERE id = ? AND project_id = ?", (chunk_id, project_id)).fetchone()
            )
            if not proj_row or not ch_row:
                raise HTTPException(status_code=404, detail="Target chunk not found")
            sname = characters_service.get_project_series_name(conn, project_id)
            characters_service.ensure_default_style_profile(conn, sname, project_id=project_id)

            raw_beats = list(action.get("shift_beats") or [])
            hydrated_beats = []
            for b in raw_beats:
                sid = str(b.get("style_profile_id") or "")
                if sid.startswith("preset:"):
                    pkey = sid.split(":", 1)[1]
                    sp = style_catalog.seed_preset_into_series(conn, sname, pkey, project_id=project_id, activate=False)
                    sid = sp["id"]
                hydrated_beats.append({**b, "style_profile_id": sid})

            placement = nle_routes._resolve_chunk_timeline_window(conn, proj_row, ch_row)
            clip_in = int(placement["in_frame"])
            clip_out = int(placement["out_frame"])
            scope = str(action.get("shift_scope") or "sam3_mask")
            norm_beats = style_shift.normalize_style_shift_beats(
                hydrated_beats,
                max(1, clip_out - clip_in),
                base_style_id=proj_row.get("active_style_profile_id"),
                fill_gaps_with_base=(scope == "full_frame"),
            )
            cidx = int(ch_row["chunk_index"])
            target_track = str(action.get("shift_track") or "G2").upper()
            lbl = (action.get("label") or f"#{cidx:04d} Style Shift").strip()
            pending_job_spec = {
                "job_type": "style_shift_layer",
                "model_id": "minimax_h3",
                "chunk_id": chunk_id,
                "chunk_index": cidx,
                "stage_label": f"Queued Style Shift #{cidx:04d} ({scope} · Director Chat)",
                "payload": {
                    "chunk_id": chunk_id,
                    "video_take_id": placement.get("video_take_id"),
                    "in_frame": clip_in,
                    "out_frame": clip_out,
                    "start_frame": int(placement["start_frame"]),
                    "track": target_track,
                    "output_target": str(action.get("shift_output_target") or "layer"),
                    "scope": scope,
                    "mask_prompt": action.get("source_mask_prompt") or action.get("mask_prompt") or None,
                    "source_mask_prompt": action.get("source_mask_prompt") or action.get("mask_prompt") or None,
                    "target_mask_prompt": action.get("target_mask_prompt") or None,
                    "replacement_prompt": action.get("replacement_prompt") or None,
                    "replacement_character_form_id": action.get("replacement_character_form_id") or None,
                    "auto_clean_plate": True if action.get("auto_clean_plate") is None else bool(action.get("auto_clean_plate")),
                    "clean_plate_dilate_px": int(action.get("clean_plate_dilate_px") or 16),
                    "mask_source": "base_render",
                    "threshold": 0.40,
                    "feather_px": int(action.get("shift_feather_px") if action.get("shift_feather_px") is not None else 3),
                    "dilate_px": int(action.get("shift_dilate_px") if action.get("shift_dilate_px") is not None else 1),
                    "transition": str(action.get("shift_transition") or "hard_cut"),
                    "transition_frames": int(action.get("shift_transition_frames") or 4),
                    "beats": norm_beats,
                    "label": lbl,
                },
            }

        if act_type in ("queue_keyframe", "queue_video", "queue_analyze", "run_autopilot_scene"):
            if not jm:
                raise HTTPException(status_code=503, detail="Job manager unavailable")
            if not chunk_id:
                raise HTTPException(status_code=400, detail="No chunk associated with this render action")
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            chunk = db.row_to_dict(
                conn.execute("SELECT * FROM chunks WHERE id = ? AND project_id = ?", (chunk_id, project_id)).fetchone()
            )
            if not proj or not chunk:
                raise HTTPException(status_code=404, detail="Target chunk not found")

            cidx = int(chunk["chunk_index"])
            if act_type == "queue_analyze":
                vmodel = proj.get("vision_model") or config.DEFAULT_VISION_MODEL
                quality = proj.get("vision_analysis_quality") or config.DEFAULT_VISION_QUALITY
                pending_job_spec = {
                    "job_type": "analyze",
                    "model_id": vmodel,
                    "chunk_id": chunk_id,
                    "chunk_index": cidx,
                    "stage_label": f"Queued analysis #{cidx:04d} ({quality} · Director Chat)",
                    "payload": {"vision_model": vmodel, "quality": quality},
                }
            elif act_type == "queue_keyframe":
                eff_model = action.get("model_id") or chunk.get("image_model_override") or proj.get("default_image_model") or "flux2_dev"
                pending_job_spec = {
                    "job_type": "keyframe",
                    "model_id": eff_model,
                    "chunk_id": chunk_id,
                    "chunk_index": cidx,
                    "stage_label": f"Queued keyframe #{cidx:04d} ({eff_model} · Director Chat)",
                    "payload": {"model_id": eff_model, "params_override": overrides.get('image', {}),
                                "local_fallback": action['local_fallback'],
                                "ignore_direct_override": bool(action.get('ignore_direct_override', False)),
                                "explicit_model": bool(action.get("model_id") or chunk.get("image_model_override"))},
                }
            elif act_type == "queue_video":
                eff_model = action.get("model_id") or chunk.get("video_model_override") or proj.get("default_video_model") or "ltx23"
                pending_job_spec = {
                    "job_type": "video",
                    "model_id": eff_model,
                    "chunk_id": chunk_id,
                    "chunk_index": cidx,
                    "stage_label": f"Queued video #{cidx:04d} ({eff_model} · Director Chat)",
                    "payload": {
                        "model_id": eff_model,
                        "explicit_model": bool(action.get("model_id") or chunk.get("video_model_override")),
                        # Keep explicit action knobs stable even if the inspector changes while queued.
                        "params_override": overrides.get('video', {}),
                    },
                }
            else:
                scene_idx = int(chunk["scene_index"])
                scene_cids = [
                    r["id"]
                    for r in conn.execute(
                        "SELECT id FROM chunks WHERE project_id = ? AND scene_index = ? ORDER BY chunk_index ASC",
                        (project_id, scene_idx),
                    ).fetchall()
                ]
                pending_job_spec = {
                    "job_type": "autopilot",
                    "model_id": "autopilot",
                    "chunk_id": None,
                    "chunk_index": cidx,
                    "stage_label": f"Autopilot Scene S{scene_idx} ({len(scene_cids)} chunks · Director Chat)",
                    "payload": {
                        "chunk_ids": scene_cids,
                        "quality_profile": "cinema_qa",
                        "auto_retry_limit": 1,
                        "qa_pass_threshold": 7.5,
                    },
                }

        if pending_job_spec:
            if pending_job_spec['model_id'].startswith(('cloud_', 'frontier_')) and (
                not auth.user_can_use_frontier(auth.get_current_user(request))
                or frontier.get_frontier_settings().get('strict_local_only')
            ):
                raise HTTPException(403, 'Frontier renders are not enabled for this account')
            # Queue insert, nested patch and card receipt succeed or roll back together.
            job = await jm.enqueue_job(project_id=project_id, batch_id=None, transaction=conn, **pending_job_spec)
            if pending_job_spec.get("job_type") == "dojo" and action_result_meta and action_result_meta.get("dojo_session_id"):
                conn.execute("UPDATE dojo_sessions SET job_id = ? WHERE id = ?", (job["id"], action_result_meta["dojo_session_id"]))
            queued_jobs.append(job)
            undo_snaps.setdefault('__jobs__', {})[action_id] = job['id']
        if pending_batch_jobs:
            for spec in pending_batch_jobs:
                job = await jm.enqueue_job(project_id=project_id, transaction=conn, **spec)
                queued_jobs.append(job)
            if queued_jobs:
                undo_snaps.setdefault('__jobs__', {})[action_id] = queued_jobs[-1]['id']
        if pending_g1_extract:
            undo_snaps['__extracting__'] = action_id
        elif pending_structural_op:
            undo_snaps['__structural__'] = action_id
        else:
            applied_ids.append(action_id)
        updated_msg = _store_action_state(conn, msg, applied_ids, undo_snaps)

    if pending_g1_extract:
        try:
            await nle_routes.extract_nle_transparent_layer(
                project_id, nle_routes.NleExtractLayerRequest(**pending_g1_extract),
            )
            applied_ids.append(action_id)
        finally:
            undo_snaps.pop('__extracting__', None)
            with db.db_conn() as conn:
                updated_msg = _store_action_state(conn, updated_msg, applied_ids, undo_snaps)
        ui_intent = {"kind": "refresh_nle", "chunk_id": pending_g1_extract["chunk_id"]}

    if pending_structural_op:
        resulting_chunk_id: Optional[str] = pending_structural_op.get("chunk_id")
        try:
            kind = pending_structural_op["kind"]
            if kind == "split_chunk":
                split_res = await asyncio.to_thread(
                    chunk_split.execute_chunk_split,
                    project_id,
                    pending_structural_op["chunk_id"],
                    pending_structural_op["split_frame"],
                    True,
                )
                resulting_chunk_id = split_res.get("part_a_chunk_id") or pending_structural_op["chunk_id"]
            elif kind == "merge_adjacent_chunks":
                await asyncio.to_thread(
                    chunk_coalesce.execute_chunk_groups_merge,
                    project_id,
                    [pending_structural_op["group"]],
                    None,
                    pending_structural_op["archive_rendered_takes"],
                )
                resulting_chunk_id = pending_structural_op["lead_chunk_id"]
            elif kind == "shift_chunk_boundary":
                split_res = await asyncio.to_thread(
                    chunk_split.execute_chunk_split,
                    project_id,
                    pending_structural_op["chunk_id"],
                    pending_structural_op["split_frame"],
                    True,
                )
                merge_ids = (
                    [split_res["part_b_chunk_id"], pending_structural_op["target_chunk_id"]]
                    if pending_structural_op["direction"] == "to_next"
                    else [pending_structural_op["target_chunk_id"], split_res["part_a_chunk_id"]]
                )
                with db.db_conn() as conn:
                    validated = chunk_coalesce.validate_manual_merge_selection(
                        conn,
                        project_id,
                        merge_ids,
                        archive_rendered_takes=pending_structural_op["archive_rendered_takes"],
                    )
                await asyncio.to_thread(
                    chunk_coalesce.execute_chunk_groups_merge,
                    project_id,
                    [validated["group"]],
                    None,
                    pending_structural_op["archive_rendered_takes"],
                )
                resulting_chunk_id = validated["group"]["lead_chunk_id"]
            applied_ids.append(action_id)
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValueError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            undo_snaps.pop('__structural__', None)
            with db.db_conn() as conn:
                updated_msg = _store_action_state(conn, updated_msg, applied_ids, undo_snaps)
        ui_intent = {"kind": "refresh_project", "chunk_id": resulting_chunk_id}

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if queued_jobs:
        jm.notify_wakeup()
        if ws_hub:
            await ws_hub.broadcast('job_updated', queued_jobs[0])
    if ws_hub and updated_chunk:
        await ws_hub.broadcast("chunk_updated", {"project_id": project_id, "chunk_id": updated_chunk["id"]})
    if ws_hub and ui_intent and ui_intent.get("kind") == "refresh_project":
        await ws_hub.broadcast(
            "project_updated",
            {
                "project_id": project_id,
                "chunk_id": ui_intent.get("chunk_id"),
            },
        )
    if ws_hub and ui_intent and ui_intent.get("kind") == "refresh_characters":
        await ws_hub.broadcast(
            "characters_updated",
            {
                "project_id": project_id,
                "form_id": ui_intent.get("form_id"),
                "character_id": ui_intent.get("character_id"),
            },
        )

    return {
        "message": _serialize_message(updated_msg),
        "updated_chunk": updated_chunk,
        "queued_jobs": queued_jobs,
        "lesson": lesson,
        "ui_intent": ui_intent,
        "action_result": action_result_meta,
    }


@router.post("/projects/{project_id}/chat/messages/{message_id}/actions/{action_id}/undo")
async def undo_director_chat_action(
    project_id: str,
    message_id: str,
    action_id: str,
    request: Request,
):
    with db.db_conn() as conn:
        msg = db.row_to_dict(
            conn.execute(
                "SELECT * FROM director_chat_messages WHERE id = ? AND project_id = ?",
                (message_id, project_id),
            ).fetchone()
        )
        if not msg:
            raise HTTPException(status_code=404, detail="Chat message not found")
        undo_snaps: Dict[str, Any] = db.parse_json_col(msg.get("undo_snapshots_json"), {})
        snap = undo_snaps.get(action_id)
        if not snap or action_id not in _serialize_message(msg)['undoable_action_ids'] or '__extracting__' in undo_snaps:
            raise HTTPException(status_code=400, detail="No undo snapshot available for this action")

        if snap.get("kind") == "chunk_characters":
            cid_chk = snap["chunk_id"]
            cur_fids = [
                r["form_id"]
                for r in conn.execute(
                    "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                    (cid_chk,),
                ).fetchall()
            ]
            if cur_fids != list(snap.get("expected_form_ids") or []):
                raise HTTPException(409, "Chunk character forms changed after this step; undo newer edits first")
            _apply_chunk_patch(conn, cid_chk, ChunkUpdateRequest(character_form_ids=list(snap.get("before_form_ids") or [])))
            applied_ids = [aid for aid in db.parse_json_col(msg.get("applied_action_ids_json"), []) if aid != action_id]
            undo_snaps.pop(action_id, None)
            updated_msg = _store_action_state(conn, msg, applied_ids, undo_snaps)
            hydrated = _hydrate_chunks(project_id, conn, chunk_id_filter=cid_chk)
            updated_chunk = hydrated[0] if hydrated else None
            ws_hub = getattr(request.app.state, "ws_hub", None)
            if ws_hub and updated_chunk:
                await ws_hub.broadcast("chunk_updated", {"project_id": project_id, "chunk_id": cid_chk})
            return {"message": _serialize_message(updated_msg), "updated_chunk": updated_chunk}

        if snap.get("kind") == "character_transformation":
            cid_chr = snap["character_id"]
            cur_c = conn.execute("SELECT * FROM characters WHERE id = ?", (cid_chr,)).fetchone()
            if not cur_c:
                raise HTTPException(404, "Target character not found")
            if str(cur_c["transformation_beats_json"] or "{}") != str(snap.get("expected_json") or "{}"):
                raise HTTPException(409, "Character transformation beats changed after this step; undo newer edits first")
            conn.execute(
                "UPDATE characters SET transformation_beats_json = ?, updated_at = ? WHERE id = ?",
                (str(snap.get("before_json") or "{}"), db.utc_now(), cid_chr),
            )
            applied_ids = [aid for aid in db.parse_json_col(msg.get("applied_action_ids_json"), []) if aid != action_id]
            undo_snaps.pop(action_id, None)
            updated_msg = _store_action_state(conn, msg, applied_ids, undo_snaps)
            ws_hub = getattr(request.app.state, "ws_hub", None)
            if ws_hub:
                await ws_hub.broadcast("characters_updated", {"project_id": project_id, "character_id": cid_chr})
            return {"message": _serialize_message(updated_msg), "updated_chunk": None}

        if snap.get("kind") == "character_form":
            fid = snap["form_id"]
            cur_f = conn.execute("SELECT * FROM character_forms WHERE id = ?", (fid,)).fetchone()
            if not cur_f:
                raise HTTPException(404, "Target character form not found")
            if any(cur_f[k] != v for k, v in snap.get("expected", {}).items()):
                raise HTTPException(409, "Character form changed after this step; undo newer edits first")
            before_f = snap.get("before") or {}
            if before_f:
                sets = [f"{k} = ?" for k in before_f]
                vals = [before_f[k] for k in before_f]
                sets.append("updated_at = ?")
                vals.append(db.utc_now())
                vals.append(fid)
                conn.execute(f"UPDATE character_forms SET {', '.join(sets)} WHERE id = ?", vals)
            if snap.get("pinned_media_id"):
                pm = conn.execute("SELECT file_path FROM character_media WHERE id = ?", (snap["pinned_media_id"],)).fetchone()
                conn.execute("DELETE FROM character_media WHERE id = ?", (snap["pinned_media_id"],))
                if pm and pm["file_path"]:
                    Path(pm["file_path"]).unlink(missing_ok=True)
                if snap.get("prev_primary_src_id"):
                    conn.execute("UPDATE character_media SET is_primary = 1 WHERE id = ?", (snap["prev_primary_src_id"],))
            applied_ids = [aid for aid in db.parse_json_col(msg.get("applied_action_ids_json"), []) if aid != action_id]
            undo_snaps.pop(action_id, None)
            updated_msg = _store_action_state(conn, msg, applied_ids, undo_snaps)
            ws_hub = getattr(request.app.state, "ws_hub", None)
            if ws_hub:
                await ws_hub.broadcast("characters_updated", {"project_id": project_id, "form_id": fid})
            return {"message": _serialize_message(updated_msg), "updated_chunk": None}

        cid = snap["chunk_id"]
        current = conn.execute('SELECT * FROM chunks WHERE id=? AND project_id=?', (cid, project_id)).fetchone()
        if not current:
            raise HTTPException(404, 'Target chunk not found')
        if any(current[k] != v for k, v in snap.get('expected', {}).items()):
            raise HTTPException(409, 'Settings changed after this step; undo newer edits first')
        # Legacy snapshots predate the before/expected pair. Never restore a bare offset without pixels.
        before = snap.get('before', snap)
        if 'source_keyframe_path' in before:
            conn.execute('UPDATE chunks SET source_keyframe_path=?, keyframe_frame_offset=? WHERE id=? AND project_id=?',
                         (before['source_keyframe_path'], before['keyframe_frame_offset'], cid, project_id))
        if 'params_json' in before:
            conn.execute('UPDATE chunks SET params_json=? WHERE id=? AND project_id=?',
                         (before['params_json'], cid, project_id))
        columns = ('video_model_override', 'style_prompt_override', 'style_neg_override', 'video_prompt_override',
                   'video_neg_override', 'continuity_mode', 'intro_unique')
        restore = {k: before[k] for k in columns if k in before}
        _apply_chunk_patch(conn, cid, ChunkUpdateRequest.model_validate(restore))
        hydrated = _hydrate_chunks(project_id, conn, chunk_id_filter=cid)
        updated_chunk = hydrated[0] if hydrated else None

        applied_ids: List[str] = [
            aid for aid in db.parse_json_col(msg.get("applied_action_ids_json"), []) if aid != action_id
        ]
        undo_snaps.pop(action_id, None)
        updated_msg = _store_action_state(conn, msg, applied_ids, undo_snaps)

    ws_hub = getattr(request.app.state, "ws_hub", None)
    if ws_hub and updated_chunk:
        await ws_hub.broadcast("chunk_updated", {"project_id": project_id, "chunk_id": updated_chunk["id"]})

    return {
        "message": _serialize_message(updated_msg),
        "updated_chunk": updated_chunk,
    }


# ---------------------------------------------------------------------------
# Series Playbook (Per-Series Private Lessons) & Harness Skills Inspector
# ---------------------------------------------------------------------------

DISTILL_LESSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "category": {
            "type": "string",
            "enum": ["character", "vfx_layer", "lighting", "motion", "prompting", "model_routing"],
        },
        "tags": {"type": "array", "items": {"type": "string"}},
        "lesson_text": {"type": "string"},
    },
    "required": ["title", "category", "tags", "lesson_text"],
    "additionalProperties": False,
}


class SeriesLessonCreateRequest(BaseModel):
    title: str = Field(..., min_length=3, max_length=160)
    lesson_text: str = Field(..., min_length=5, max_length=1200)
    category: Literal["character", "vfx_layer", "lighting", "motion", "prompting", "model_routing"] = "vfx_layer"
    tags: List[str] = Field(default_factory=list)
    source_chunk_id: Optional[str] = None
    source_message_id: Optional[str] = None


class SeriesLessonUpdateRequest(BaseModel):
    title: Optional[str] = Field(default=None, min_length=3, max_length=160)
    lesson_text: Optional[str] = Field(default=None, min_length=5, max_length=1200)
    category: Optional[Literal["character", "vfx_layer", "lighting", "motion", "prompting", "model_routing"]] = None
    tags: Optional[List[str]] = None
    status: Optional[Literal["active", "archived"]] = None


class SeriesLessonDistillRequest(BaseModel):
    message_id: Optional[str] = None
    chunk_id: Optional[str] = None
    user_note: Optional[str] = None


def _serialize_lesson(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "owner_user_id": row.get("owner_user_id") or "",
        "series_name": row["series_name"],
        "category": row.get("category") or "vfx_layer",
        "tags": db.parse_json_col(row.get("tags_json"), []),
        "title": row["title"],
        "lesson_text": row["lesson_text"],
        "source_project_id": row.get("source_project_id"),
        "source_chunk_id": row.get("source_chunk_id"),
        "source_message_id": row.get("source_message_id"),
        "confidence": float(row.get("confidence") or 0.85),
        "use_count": int(row.get("use_count") or 0),
        "status": row.get("status") or "active",
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


@router.get("/projects/{project_id}/series-lessons")
def list_series_lessons(project_id: str):
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        series_key = str(proj.get("series_name") or proj.get("name") or "Default").strip()
        owner_uid = str(proj.get("owner_user_id") or "").strip()
        rows = [
            _serialize_lesson(dict(r))
            for r in conn.execute(
                """
                SELECT * FROM series_lessons
                WHERE owner_user_id = ? AND series_name = ? AND status != 'deleted'
                ORDER BY status ASC, updated_at DESC
                """,
                (owner_uid, series_key),
            ).fetchall()
        ]
    skills = [
        {"id": sk.id, "title": sk.title, "tags": sk.tags, "priority": sk.priority}
        for sk in skill_loader.load_all_harness_skills()
    ]
    return {"series_name": series_key, "lessons": rows, "harness_skills": skills}


@router.post("/projects/{project_id}/series-lessons")
def create_series_lesson(project_id: str, body: SeriesLessonCreateRequest):
    with db.db_conn() as conn:
        return _insert_series_lesson(conn, project_id, body)


def _insert_series_lesson(conn, project_id: str, body: SeriesLessonCreateRequest):
    proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")
    series_key = str(proj.get("series_name") or proj.get("name") or "Default").strip()
    owner_uid = str(proj.get("owner_user_id") or "").strip()
    lid = db.new_id("sls")
    now = db.utc_now()
    clean_tags = [t.strip().lower() for t in body.tags if t.strip()][:8]
    conn.execute(
        """
        INSERT INTO series_lessons (
            id, owner_user_id, series_name, category, tags_json, title, lesson_text,
            source_project_id, source_chunk_id, source_message_id, confidence, use_count, status,
            created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0.90, 0, 'active', ?, ?)
        """,
        (lid, owner_uid, series_key, body.category, json.dumps(clean_tags), body.title.strip(),
         body.lesson_text.strip(), project_id, body.source_chunk_id, body.source_message_id, now, now),
    )
    row = db.row_to_dict(conn.execute("SELECT * FROM series_lessons WHERE id = ?", (lid,)).fetchone())
    return {"lesson": _serialize_lesson(row)}


@router.post("/projects/{project_id}/series-lessons/distill")
async def distill_series_lesson(project_id: str, body: SeriesLessonDistillRequest, request: Request):
    """Distill a reusable per-series lesson from a recent Director Chat turn / chunk state."""
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        series_key = str(proj.get("series_name") or proj.get("name") or "Default").strip()
        owner_uid = str(proj.get("owner_user_id") or "").strip()

        target_msg = None
        if body.message_id:
            target_msg = db.row_to_dict(
                conn.execute(
                    "SELECT * FROM director_chat_messages WHERE id = ? AND project_id = ?",
                    (body.message_id, project_id),
                ).fetchone()
            )
        chunk_id = body.chunk_id or (target_msg.get("chunk_id") if target_msg else None)
        recent_msgs = [
            dict(r)
            for r in conn.execute(
                """
                SELECT role, content, actions_json, applied_action_ids_json
                FROM director_chat_messages
                WHERE project_id = ?
                ORDER BY created_at DESC LIMIT 6
                """,
                (project_id,),
            ).fetchall()
        ]
        recent_msgs.reverse()

        chunk_ctx = ""
        if chunk_id:
            ch = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
            if ch:
                vt = db.row_to_dict(
                    conn.execute(
                        "SELECT version, model_id, params_json FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                        (chunk_id,),
                    ).fetchone()
                )
                chunk_ctx = (
                    f"Chunk #{int(ch['chunk_index']):04d}: frame_offset={ch.get('keyframe_frame_offset')}, "
                    f"video_model={ch.get('video_model_override') or 'default'}, "
                    f"active_take={(vt['model_id'] + ' ' + str(vt.get('params_json') or '')[:220]) if vt else 'none'}"
                )

    distill_skill = skill_loader.get_skill_by_id("series_distillation")
    convo_lines = []
    for m in recent_msgs:
        applied = db.parse_json_col(m.get("applied_action_ids_json"), [])
        acts = db.parse_json_col(m.get("actions_json"), [])
        act_str = f" [applied={applied}, actions={json.dumps(acts)[:380]}]" if acts else ""
        convo_lines.append(f"{m['role'].upper()}: {(m.get('content') or '')[:320]}{act_str}")

    distill_prompt = (
        f"You are distilling a private Series Playbook lesson for the series '{series_key}'.\n"
        + (f"{distill_skill.body}\n\n" if distill_skill else "")
        + (f"CHUNK CONTEXT: {chunk_ctx}\n" if chunk_ctx else "")
        + (f"USER NOTE: {body.user_note}\n" if body.user_note else "")
        + "RECENT DIRECTOR EXCHANGE:\n"
        + "\n".join(convo_lines)
        + "\n\nRespond ONLY with a valid JSON object: "
        '{"title": "...", "category": "character|vfx_layer|lighting|motion|prompting|model_routing", '
        '"tags": ["tag1", "tag2", "tag3"], "lesson_text": "When ... -> Do ... -> Avoid ..."}'
    )

    parsed: Optional[Dict[str, Any]] = None
    try:
        vclient = vision.VisionClient(
            base_url=str(proj.get("vision_url") or config.DEFAULT_VISION_URL),
            model=str(proj.get("vision_model") or config.DEFAULT_VISION_MODEL),
        )
        health = await vclient.check_health()
        if health.get("online") and not health.get("sleeping"):
            served = str(health.get("served_model") or vclient.model)
            async with httpx.AsyncClient(timeout=45.0) as client:
                resp = await client.post(
                    f"{vclient.base_url}/v1/chat/completions",
                    json={
                        "model": served,
                        "temperature": 0.2,
                        "max_tokens": 450,
                        "response_format": {"type": "json_object"},
                        "messages": [{"role": "user", "content": distill_prompt}],
                    },
                )
                if resp.status_code < 400:
                    raw_txt = (((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
                    parsed = vision._extract_json_object(raw_txt)
    except Exception:
        parsed = None

    if not isinstance(parsed, dict) or not parsed.get("title") or not parsed.get("lesson_text"):
        try:
            parsed = await frontier.run_frontier_vision_director(
                prompt=distill_prompt,
                schema=DISTILL_LESSON_SCHEMA,
                image_paths=[],
                project_id=project_id,
                is_automation=False,
                timeout_sec=60.0,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Lesson distillation failed: {type(exc).__name__}: {exc}")

    title = str(parsed.get("title") or "Series Workflow Lesson").strip()[:160]
    lesson_text = str(parsed.get("lesson_text") or "").strip()[:1200]
    category = str(parsed.get("category") or "vfx_layer").strip()
    if category not in ("character", "vfx_layer", "lighting", "motion", "prompting", "model_routing"):
        category = "vfx_layer"
    tags = [str(t).strip().lower() for t in (parsed.get("tags") or []) if str(t).strip()][:8]

    lid = db.new_id("sls")
    now = db.utc_now()
    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO series_lessons (
                id, owner_user_id, series_name, category, tags_json, title, lesson_text,
                source_project_id, source_chunk_id, source_message_id, confidence, use_count, status,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0.90, 0, 'active', ?, ?)
            """,
            (
                lid,
                owner_uid,
                series_key,
                category,
                json.dumps(tags),
                title,
                lesson_text,
                project_id,
                chunk_id,
                body.message_id,
                now,
                now,
            ),
        )
        row = db.row_to_dict(conn.execute("SELECT * FROM series_lessons WHERE id = ?", (lid,)).fetchone())
    return {"lesson": _serialize_lesson(row)}


@router.patch("/projects/{project_id}/series-lessons/{lesson_id}")
def update_series_lesson(project_id: str, lesson_id: str, body: SeriesLessonUpdateRequest):
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        owner_uid = str(proj.get("owner_user_id") or "").strip()
        existing = db.row_to_dict(
            conn.execute(
                "SELECT * FROM series_lessons WHERE id = ? AND owner_user_id = ?",
                (lesson_id, owner_uid),
            ).fetchone()
        )
        if not existing:
            raise HTTPException(status_code=404, detail="Series lesson not found")
        sets: List[str] = ["updated_at = ?"]
        vals: List[Any] = [db.utc_now()]
        if body.title is not None:
            sets.append("title = ?")
            vals.append(body.title.strip())
        if body.lesson_text is not None:
            sets.append("lesson_text = ?")
            vals.append(body.lesson_text.strip())
        if body.category is not None:
            sets.append("category = ?")
            vals.append(body.category)
        if body.tags is not None:
            sets.append("tags_json = ?")
            vals.append(json.dumps([str(t).strip().lower() for t in body.tags if str(t).strip()][:8]))
        if body.status is not None:
            sets.append("status = ?")
            vals.append(body.status)
        vals.append(lesson_id)
        conn.execute(f"UPDATE series_lessons SET {', '.join(sets)} WHERE id = ?", vals)
        row = db.row_to_dict(conn.execute("SELECT * FROM series_lessons WHERE id = ?", (lesson_id,)).fetchone())
    return {"lesson": _serialize_lesson(row)}


@router.delete("/projects/{project_id}/series-lessons/{lesson_id}")
def delete_series_lesson(project_id: str, lesson_id: str):
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        owner_uid = str(proj.get("owner_user_id") or "").strip()
        cur = conn.execute(
            "DELETE FROM series_lessons WHERE id = ? AND owner_user_id = ?",
            (lesson_id, owner_uid),
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Series lesson not found")
    return {"ok": True, "deleted_id": lesson_id}


class PlaybookScoutRequest(BaseModel):
    chunk_indices: Optional[List[int]] = None
    max_chunks: int = Field(0, ge=0, le=5000)
    use_frontier_synthesis: bool = True
    auto_save: bool = False


class RenderAuditRequest(BaseModel):
    chunk_indices: Optional[List[int]] = None
    min_stage1_severity: int = Field(5, ge=1, le=5)
    max_stage2_candidates: int = Field(25, ge=1, le=100)
    use_frontier_stage2: bool = True


@router.get("/projects/{project_id}/audit/status")
def get_project_audit_status(project_id: str):
    with db.db_conn() as conn:
        if not conn.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone():
            raise HTTPException(status_code=404, detail="Project not found")
    return playbook_auditor.get_project_audit_state(project_id)


@router.post("/projects/{project_id}/audit/playbook-scout")
async def start_playbook_scout(project_id: str, body: PlaybookScoutRequest, request: Request):
    with db.db_conn() as conn:
        if not conn.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone():
            raise HTTPException(status_code=404, detail="Project not found")
    cur = playbook_auditor.get_project_audit_state(project_id).get("playbook_scout")
    if cur and cur.get("status") == "running":
        return {"started": False, "already_running": True, "state": cur}
    req_user = getattr(request.state, "director_user", None) if request else None
    can_fr = True if req_user is None else auth.user_can_use_frontier(req_user)
    eff_fr = bool(body.use_frontier_synthesis and can_fr and not frontier.get_frontier_settings().get("strict_local_only"))
    asyncio.create_task(
        playbook_auditor.run_playbook_scout(
            project_id,
            chunk_indices=body.chunk_indices,
            max_chunks=body.max_chunks,
            use_frontier_synthesis=eff_fr,
            auto_save=body.auto_save,
        )
    )
    await asyncio.sleep(0)
    return {"started": True, "state": playbook_auditor.get_project_audit_state(project_id).get("playbook_scout")}


@router.post("/projects/{project_id}/audit/render-sweep")
async def start_render_audit(project_id: str, body: RenderAuditRequest, request: Request):
    with db.db_conn() as conn:
        if not conn.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone():
            raise HTTPException(status_code=404, detail="Project not found")
    cur = playbook_auditor.get_project_audit_state(project_id).get("render_audit")
    if cur and cur.get("status") == "running":
        return {"started": False, "already_running": True, "state": cur}
    req_user = getattr(request.state, "director_user", None) if request else None
    can_fr = True if req_user is None else auth.user_can_use_frontier(req_user)
    eff_fr = bool(body.use_frontier_stage2 and can_fr and not frontier.get_frontier_settings().get("strict_local_only"))
    asyncio.create_task(
        playbook_auditor.run_two_stage_render_audit(
            project_id,
            min_stage1_severity=body.min_stage1_severity,
            max_stage2_candidates=body.max_stage2_candidates,
            chunk_indices=body.chunk_indices,
            use_frontier_stage2=eff_fr,
        )
    )
    await asyncio.sleep(0)
    return {"started": True, "state": playbook_auditor.get_project_audit_state(project_id).get("render_audit")}
