"""Two-pass automated Series Playbook Scout & calibrated 2-stage Render Auditor (v0.9.15)."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import httpx
from PIL import Image, ImageDraw

from . import config, db, frontier, vision

# In-memory live run state per project (survives across polling requests while pod is up)
_AUDIT_STATE: Dict[str, Dict[str, Any]] = {}


def get_project_audit_state(project_id: str) -> Dict[str, Any]:
    st = _AUDIT_STATE.get(project_id)
    if not st:
        return {"playbook_scout": None, "render_audit": None}
    return {
        "playbook_scout": st.get("playbook_scout"),
        "render_audit": st.get("render_audit"),
    }


def _set_state(project_id: str, key: str, payload: Dict[str, Any]) -> None:
    _AUDIT_STATE.setdefault(project_id, {})[key] = payload


def _sample_frames(clip_path: Optional[str], count: int = 4) -> List[tuple[int, Image.Image]]:
    p = Path(clip_path) if clip_path else None
    if not p or not p.is_file():
        return []
    cap = cv2.VideoCapture(str(p))
    frames_raw: List[Any] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames_raw.append(fr)
    cap.release()
    if not frames_raw:
        return []
    n = len(frames_raw)
    denom = max(1, count - 1)
    idxs = [int(round(i * max(n - 1, 0) / denom)) for i in range(count)]
    return [(fi, Image.fromarray(cv2.cvtColor(frames_raw[fi], cv2.COLOR_BGR2RGB))) for fi in idxs]


def make_source_strip_b64(clip_path: Optional[str]) -> Optional[str]:
    sampled = _sample_frames(clip_path, count=4)
    if not sampled:
        return None
    tw, th = 288, 162
    canvas = Image.new("RGB", (2 * tw, 2 * (th + 16)), (14, 16, 22))
    draw = ImageDraw.Draw(canvas)
    for idx_i, (fi, im) in enumerate(sampled[:4]):
        r, c = divmod(idx_i, 2)
        x, y = c * tw, r * (th + 16)
        canvas.paste(im.resize((tw - 2, th - 2)), (x + 1, y + 15))
        draw.text((x + 4, y + 1), f"SRC f{fi:02d}", fill=(210, 230, 255))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_compare_strip_jpeg_bytes(src_path: Optional[str], ren_path: Optional[str]) -> Optional[bytes]:
    sf = _sample_frames(src_path, count=4)
    rf = _sample_frames(ren_path, count=4)
    if not sf or not rf:
        return None
    tw, th = 224, 126
    canvas = Image.new("RGB", (4 * tw, 2 * (th + 16)), (14, 16, 22))
    draw = ImageDraw.Draw(canvas)
    for i in range(4):
        x = i * tw
        fi_s, im_s = sf[min(i, len(sf) - 1)]
        fi_r, im_r = rf[min(i, len(rf) - 1)]
        canvas.paste(im_s.resize((tw - 2, th - 2)), (x + 1, 15))
        draw.text((x + 4, 1), f"SRC f{fi_s:02d}", fill=(200, 225, 255))
        canvas.paste(im_r.resize((tw - 2, th - 2)), (x + 1, (th + 16) + 15))
        draw.text((x + 4, (th + 16) + 1), f"REN f{fi_r:02d}", fill=(160, 255, 190))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=84)
    return buf.getvalue()


async def ensure_local_vllm_awake(vision_url: str, vision_model: str, comfy_url: str = "") -> str:
    vc = vision.VisionClient(
        base_url=(vision_url or config.DEFAULT_VISION_URL),
        model=(vision_model or config.DEFAULT_VISION_MODEL),
    )
    h = await vc.check_health()
    if not h.get("online"):
        raise RuntimeError(f"Local vLLM offline ({h.get('error') or 'unreachable'})")
    if h.get("sleeping"):
        eff_comfy = (comfy_url or config.DEFAULT_COMFY_URL or "").rstrip("/")
        if eff_comfy:
            async with httpx.AsyncClient(timeout=10.0) as c:
                q = await c.get(f"{eff_comfy}/queue")
                qd = q.json() if q.status_code == 200 else {}
                if qd.get("queue_running") or qd.get("queue_pending"):
                    raise RuntimeError("Local vLLM sleeping while ComfyUI is actively rendering")
                await c.post(f"{eff_comfy}/free", json={"unload_models": True, "free_memory": True})
            await asyncio.sleep(1.0)
        async with httpx.AsyncClient(timeout=30.0) as c:
            w = await c.post(f"{vc.base_url}/wake_up")
            if w.status_code >= 400:
                raise RuntimeError(f"vLLM wake_up failed (HTTP {w.status_code})")
        h = await vc.check_health()
        if h.get("sleeping"):
            raise RuntimeError("Local vLLM remained sleeping after wake_up")
    return str(h.get("served_model") or vc.model)


_PASS1_PROMPT = """Inspect this 2x2 contact strip of 4 source frames (f0, f33%, f66%, fLast).
Return ONLY compact valid JSON with these exact keys:
{
  "has_vfx_or_action": true/false,
  "vfx_kind": "none" | "laser_beam" | "projectile_orb" | "explosion_smoke" | "plasma_crystal" | "transformation" | "portal_or_wipe" | "mixed",
  "vfx_details": "concise factual description of weapon fire color/shape/origin, explosions, plasma glow, or transformation beats; empty string if none",
  "characters": ["short visible character labels"],
  "env": "short environment/lighting tag",
  "camera_note": "tight_to_wide" | "wide_to_tight" | "whip_pan" | "mid_chunk_cut" | "static_or_normal"
}
Be strictly factual to what is visible in the 4 frames."""

_SYNTH_SCHEMA = {
    "type": "object",
    "properties": {
        "lessons": {
            "type": "array",
            "items": {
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
            },
        }
    },
    "required": ["lessons"],
    "additionalProperties": False,
}

_STAGE1_PROMPT_TMPL = """You are a VFX QA pre-filter comparing a source video strip (TOP ROW: 4 frames) against a photorealistic video-to-video render (BOTTOM ROW: 4 frames).
Series Playbook context:
{playbook_summary}

IMPORTANT: Photorealistic/biomechanical material upgrades (metallic seams, realistic fur/scales, cinematic lighting) and source fade-to-black are INTENTIONAL — do NOT flag them as defects.
Reserve severity=5 ONLY for unmistakable, severe defects: wrong character/species, severe hallucinated object (e.g. giant neon laser not in source, extra head/limb, doubled background group), severe exposure collapse/whiteout flash, completely frozen action where source has major motion, or a continuous laser beam glued to a barrel when source has only discrete projectiles/unlit barrel.

Return ONLY compact valid JSON:
{{
  "verdict": "pass" | "minor" | "fix",
  "severity": 1-5,
  "defects": ["subset of: weapon_vfx_mismatch, character_drift, hallucinated_object, motion_freeze_or_morph, framing_or_cut_mismatch, lighting_or_exposure_drift"],
  "evidence": "1-2 concise sentences citing specific frames (f0/f33%/f66%/fLast)",
  "recommended_fix": "short concrete fix or empty string if pass"
}}"""

_STAGE2_SCHEMA = {
    "type": "object",
    "properties": {
        "confirmed": {"type": "boolean"},
        "severity": {"type": "integer", "minimum": 1, "maximum": 5},
        "defects": {"type": "array", "items": {"type": "string"}},
        "evidence": {"type": "string"},
        "recommended_fix": {"type": "string"},
    },
    "required": ["confirmed", "severity", "defects", "evidence", "recommended_fix"],
    "additionalProperties": False,
}

_STAGE2_PROMPT_TMPL = """You are the Stage-2 Senior VFX Supervisor adjudicating a candidate defect flagged by a fast local pre-filter.
Image layout:
- TOP ROW (4 frames): Original low-res CGI SOURCE clip (f0, f33%, f66%, fLast).
- BOTTOM ROW (4 frames): Photorealistic V2V RENDERED clip (f0, f33%, f66%, fLast).

Stage-1 claim: severity={s1_sev}, defects={s1_defects}, evidence="{s1_evidence}"
Chunk model: {vt_model} v{vt_version}

Strict calibration rules:
- Intentional photorealistic/biomechanical stylization (metallic seams on beasts, cinematic lighting, realistic fur/scales) is GOOD -> set confirmed=false.
- If the SOURCE itself fades to black or cuts mid-chunk, do NOT blame the render for matching the source -> confirmed=false.
- Set confirmed=true ONLY if there is an unmistakable visual defect worth re-rendering: phantom laser beam not in source, continuous beam glued to an unlit/projectile barrel, wrong character/species, blinding whiteout flash on f0, frozen jaw/action where source clearly moves, or severe alien blotches/artifacts.

Return ONLY valid JSON matching the schema."""


async def _call_local_vllm_json(
    client: httpx.AsyncClient,
    vurl: str,
    served_model: str,
    prompt: str,
    image_b64: Optional[str] = None,
    max_tokens: int = 260,
) -> Dict[str, Any]:
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    if image_b64:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}})
    resp = await client.post(
        f"{vurl.rstrip('/')}/v1/chat/completions",
        json={
            "model": served_model,
            "temperature": 0.1,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": content}],
        },
    )
    resp.raise_for_status()
    raw = resp.json()["choices"][0]["message"]["content"]
    return json.loads(raw)


async def run_playbook_scout(
    project_id: str,
    *,
    chunk_indices: Optional[Sequence[int]] = None,
    max_chunks: int = 0,
    use_frontier_synthesis: bool = True,
    auto_save: bool = False,
) -> Dict[str, Any]:
    """Pass 1: Scan source clips on local vLLM ($0) and distill non-redundant Series Playbook lessons."""
    run_id = db.new_id("p1")
    t0 = time.time()
    state: Dict[str, Any] = {
        "run_id": run_id,
        "status": "running",
        "phase": "initializing",
        "scanned": 0,
        "total": 0,
        "vfx_counts": {},
        "camera_counts": {},
        "proposed_lessons": [],
        "saved_lesson_ids": [],
        "error": None,
        "started_at": db.utc_now(),
        "finished_at": None,
    }
    _set_state(project_id, "playbook_scout", state)

    try:
        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            if not proj:
                raise ValueError("Project not found")
            owner_uid = str(proj.get("owner_user_id") or "").strip()
            series_name = str(proj.get("series_name") or proj.get("name") or "Default").strip()
            existing_titles = {
                str(r["title"]).strip().lower()
                for r in conn.execute(
                    "SELECT title FROM series_lessons WHERE owner_user_id = ? AND series_name = ? AND status = 'active'",
                    (owner_uid, series_name),
                ).fetchall()
            }
            if chunk_indices:
                ph = ",".join("?" for _ in chunk_indices)
                chunks = [
                    dict(r)
                    for r in conn.execute(
                        f"SELECT id, chunk_index, scene_index, original_frame_count, source_clip_raw_path, source_clip_av_path "
                        f"FROM chunks WHERE project_id = ? AND chunk_index IN ({ph}) ORDER BY chunk_index ASC",
                        (project_id, *[int(i) for i in chunk_indices]),
                    ).fetchall()
                ]
            else:
                chunks = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT id, chunk_index, scene_index, original_frame_count, source_clip_raw_path, source_clip_av_path "
                        "FROM chunks WHERE project_id = ? ORDER BY chunk_index ASC",
                        (project_id,),
                    ).fetchall()
                ]
            if max_chunks and max_chunks > 0:
                chunks = chunks[: int(max_chunks)]

        state["total"] = len(chunks)
        state["phase"] = "waking_vllm"
        vurl = str(proj.get("vision_url") or config.DEFAULT_VISION_URL).rstrip("/")
        vmodel = str(proj.get("vision_model") or config.DEFAULT_VISION_MODEL)
        served = await ensure_local_vllm_awake(vurl, vmodel, str(proj.get("comfy_url") or ""))

        state["phase"] = "scanning_sources"
        sem = asyncio.Semaphore(3)
        items: List[Dict[str, Any]] = []
        async with httpx.AsyncClient(timeout=45.0) as client:
            async def scan_one(ch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
                clip = (
                    ch["source_clip_raw_path"]
                    if ch.get("source_clip_raw_path") and Path(ch["source_clip_raw_path"]).is_file()
                    else ch.get("source_clip_av_path")
                )
                b64 = await asyncio.to_thread(make_source_strip_b64, clip)
                if not b64:
                    return None
                async with sem:
                    try:
                        parsed = await _call_local_vllm_json(client, vurl, served, _PASS1_PROMPT, b64, max_tokens=220)
                        return {
                            "chunk_id": ch["id"],
                            "chunk_index": int(ch["chunk_index"]),
                            "frames": int(ch.get("original_frame_count") or 0),
                            **parsed,
                        }
                    except Exception:
                        return None

            tasks = [asyncio.create_task(scan_one(c)) for c in chunks]
            for coro in asyncio.as_completed(tasks):
                res = await coro
                if res:
                    items.append(res)
                state["scanned"] += 1

        items.sort(key=lambda r: r.get("chunk_index", 0))
        vfx_counts = dict(Counter(str(r.get("vfx_kind") or "none") for r in items))
        cam_counts = dict(Counter(str(r.get("camera_note") or "static_or_normal") for r in items))
        state["vfx_counts"] = vfx_counts
        state["camera_counts"] = cam_counts
        state["phase"] = "synthesizing_lessons"

        # Summarize top VFX/action observations for synthesis
        sample_lines = []
        for r in items:
            vk = r.get("vfx_kind")
            if vk and vk != "none" and r.get("vfx_details"):
                sample_lines.append(
                    f"#{r['chunk_index']:04d} [{vk}] [{r.get('env','')}] chars={r.get('characters',[])}: {str(r['vfx_details'])[:140]}"
                )
        synth_prompt = (
            f"You are distilling reusable Series Playbook lessons for '{series_name}' from a {len(items)}-chunk source scan.\n"
            f"VFX distribution: {json.dumps(vfx_counts)}\n"
            f"Camera distribution: {json.dumps(cam_counts)}\n"
            f"Already-saved lesson titles (DO NOT duplicate these): {sorted(existing_titles)[:30]}\n\n"
            f"Sample source observations:\n" + "\n".join(sample_lines[:60]) + "\n\n"
            "Propose 2 to 5 high-value, concrete, non-redundant Series Playbook lessons covering recurring weapon VFX "
            "(projectiles vs lasers), lighting/environment palettes, or camera/reverse-pass rules. "
            "Note: MiniMax H3 8-step turbo runs at cfg=1.0 (ignores negative prompts), so for discrete projectiles "
            "instruct describing barrels as unlit and projectiles as detached orbs. Return ONLY JSON."
        )

        f_cfg = frontier.get_frontier_settings()
        strict_local = bool(f_cfg.get("strict_local_only"))
        proposed_raw: List[Dict[str, Any]] = []
        if use_frontier_synthesis and f_cfg and not strict_local:
            try:
                parsed_syn = await frontier.run_frontier_vision_director(
                    prompt=synth_prompt,
                    schema=_SYNTH_SCHEMA,
                    image_paths=[],
                )
                proposed_raw = list(parsed_syn.get("lessons") or [])
            except Exception:
                proposed_raw = []
        if not proposed_raw:
            async with httpx.AsyncClient(timeout=45.0) as client:
                parsed_syn = await _call_local_vllm_json(
                    client, vurl, served, synth_prompt + '\nFormat: {"lessons":[{"title":"...","category":"vfx_layer","tags":["..."],"lesson_text":"..."}]}',
                    image_b64=None, max_tokens=700,
                )
                proposed_raw = list(parsed_syn.get("lessons") or [])

        valid_cats = {"character", "vfx_layer", "lighting", "motion", "prompting", "model_routing"}
        deduped: List[Dict[str, Any]] = []
        for ls in proposed_raw[:6]:
            title = str(ls.get("title") or "").strip()[:160]
            text = str(ls.get("lesson_text") or "").strip()[:1200]
            cat = str(ls.get("category") or "vfx_layer").strip()
            if cat not in valid_cats:
                cat = "vfx_layer"
            tags = [str(t).strip().lower() for t in (ls.get("tags") or []) if str(t).strip()][:8]
            if not title or not text or title.lower() in existing_titles:
                continue
            existing_titles.add(title.lower())
            deduped.append({"title": title, "category": cat, "tags": tags, "lesson_text": text})

        state["proposed_lessons"] = deduped
        if auto_save and deduped:
            now = db.utc_now()
            saved_ids: List[str] = []
            with db.db_conn() as conn:
                for ls in deduped:
                    lid = db.new_id("sls")
                    conn.execute(
                        """
                        INSERT INTO series_lessons (
                            id, owner_user_id, series_name, category, tags_json, title, lesson_text,
                            source_project_id, confidence, use_count, status, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0.90, 0, 'active', ?, ?)
                        """,
                        (
                            lid, owner_uid, series_name, ls["category"], json.dumps(ls["tags"]),
                            ls["title"], ls["lesson_text"], project_id, now, now,
                        ),
                    )
                    saved_ids.append(lid)
            state["saved_lesson_ids"] = saved_ids

        state["status"] = "completed"
        state["phase"] = "done"
        state["elapsed_sec"] = round(time.time() - t0, 1)
        state["finished_at"] = db.utc_now()
        return state
    except Exception as exc:
        state["status"] = "failed"
        state["error"] = str(exc)[:300]
        state["elapsed_sec"] = round(time.time() - t0, 1)
        state["finished_at"] = db.utc_now()
        return state


async def run_two_stage_render_audit(
    project_id: str,
    *,
    min_stage1_severity: int = 5,
    max_stage2_candidates: int = 25,
    chunk_indices: Optional[Sequence[int]] = None,
    use_frontier_stage2: bool = True,
) -> Dict[str, Any]:
    """
    Pass 2: Calibrated 2-stage rendered-clip audit.
      - Stage 1: Fast local vLLM ($0) source-vs-rendered pre-filter across rendered chunks.
      - Stage 2: Frontier Gemini Vision adjudication on Stage-1 finalists only (eliminates style false positives).
    """
    run_id = db.new_id("p2")
    t0 = time.time()
    state: Dict[str, Any] = {
        "run_id": run_id,
        "status": "running",
        "phase": "initializing",
        "stage1_scanned": 0,
        "stage1_total": 0,
        "stage1_flagged": 0,
        "stage2_checked": 0,
        "stage2_total": 0,
        "stage2_used_frontier": False,
        "verified_defects": [],
        "dismissed_false_positives": 0,
        "error": None,
        "started_at": db.utc_now(),
        "finished_at": None,
    }
    _set_state(project_id, "render_audit", state)

    try:
        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            if not proj:
                raise ValueError("Project not found")
            owner_uid = str(proj.get("owner_user_id") or "").strip()
            series_name = str(proj.get("series_name") or proj.get("name") or "Default").strip()
            lessons = [
                dict(r)
                for r in conn.execute(
                    "SELECT title, category, lesson_text FROM series_lessons "
                    "WHERE owner_user_id = ? AND series_name = ? AND status = 'active' ORDER BY updated_at DESC LIMIT 12",
                    (owner_uid, series_name),
                ).fetchall()
            ]
            base_sql = """
                SELECT c.id, c.chunk_index, c.scene_index, c.original_frame_count,
                       c.source_clip_raw_path, c.source_clip_av_path,
                       vt.id AS vt_id, vt.version AS vt_version, vt.model_id AS vt_model, vt.file_path AS vt_path
                FROM chunks c
                JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1
                WHERE c.project_id = ?
            """
            params: List[Any] = [project_id]
            if chunk_indices:
                ph = ",".join("?" for _ in chunk_indices)
                base_sql += f" AND c.chunk_index IN ({ph})"
                params.extend(int(i) for i in chunk_indices)
            base_sql += " ORDER BY c.chunk_index ASC"
            rows = [dict(r) for r in conn.execute(base_sql, params).fetchall()]

        state["stage1_total"] = len(rows)
        playbook_summary = "\n".join(
            f"- [{l['category']}] {l['title']}: {str(l['lesson_text'])[:180]}" for l in lessons
        ) or "No custom series lessons saved yet."

        state["phase"] = "waking_vllm"
        vurl = str(proj.get("vision_url") or config.DEFAULT_VISION_URL).rstrip("/")
        vmodel = str(proj.get("vision_model") or config.DEFAULT_VISION_MODEL)
        served = await ensure_local_vllm_awake(vurl, vmodel, str(proj.get("comfy_url") or ""))

        state["phase"] = "stage1_local_prefilter"
        s1_prompt = _STAGE1_PROMPT_TMPL.format(playbook_summary=playbook_summary)
        sem = asyncio.Semaphore(3)
        stage1_hits: List[Dict[str, Any]] = []

        async with httpx.AsyncClient(timeout=50.0) as client:
            async def prefilter_one(ch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
                src_clip = (
                    ch["source_clip_raw_path"]
                    if ch.get("source_clip_raw_path") and Path(ch["source_clip_raw_path"]).is_file()
                    else ch.get("source_clip_av_path")
                )
                jpg_bytes = await asyncio.to_thread(make_compare_strip_jpeg_bytes, src_clip, ch.get("vt_path"))
                if not jpg_bytes:
                    return None
                b64 = base64.b64encode(jpg_bytes).decode("ascii")
                async with sem:
                    try:
                        parsed = await _call_local_vllm_json(client, vurl, served, s1_prompt, b64, max_tokens=240)
                        sev = int(parsed.get("severity") or 1)
                        if sev >= int(min_stage1_severity) or parsed.get("verdict") == "fix" and sev >= int(min_stage1_severity):
                            return {
                                "chunk_id": ch["id"],
                                "chunk_index": int(ch["chunk_index"]),
                                "scene_index": int(ch["scene_index"]),
                                "frames": int(ch.get("original_frame_count") or 0),
                                "vt_id": ch["vt_id"],
                                "vt_version": int(ch["vt_version"]),
                                "vt_model": ch["vt_model"],
                                "stage1_severity": sev,
                                "stage1_defects": list(parsed.get("defects") or []),
                                "stage1_evidence": str(parsed.get("evidence") or ""),
                                "stage1_fix": str(parsed.get("recommended_fix") or ""),
                                "_jpg_bytes": jpg_bytes,
                            }
                    except Exception:
                        return None
                return None

            tasks = [asyncio.create_task(prefilter_one(r)) for r in rows]
            for coro in asyncio.as_completed(tasks):
                hit = await coro
                if hit:
                    stage1_hits.append(hit)
                state["stage1_scanned"] += 1

        stage1_hits.sort(key=lambda h: (-int(h["stage1_severity"]), int(h["chunk_index"])))
        finalists = stage1_hits[: max(1, int(max_stage2_candidates))]
        state["stage1_flagged"] = len(stage1_hits)
        state["stage2_total"] = len(finalists)

        f_cfg = frontier.get_frontier_settings()
        strict_local = bool(f_cfg.get("strict_local_only"))
        can_frontier = bool(use_frontier_stage2 and f_cfg and not strict_local)
        state["stage2_used_frontier"] = can_frontier
        state["phase"] = "stage2_frontier_adjudication" if can_frontier else "finalizing"

        verified: List[Dict[str, Any]] = []
        dismissed = 0
        with tempfile.TemporaryDirectory(prefix="videepo_audit_s2_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            for idx_f, cand in enumerate(finalists):
                jpg_bytes = cand.pop("_jpg_bytes", None)
                if can_frontier and jpg_bytes:
                    img_path = tmp_root / f"c{cand['chunk_index']:04d}.jpg"
                    img_path.write_bytes(jpg_bytes)
                    s2_prompt = _STAGE2_PROMPT_TMPL.format(
                        s1_sev=cand["stage1_severity"],
                        s1_defects=cand["stage1_defects"],
                        s1_evidence=cand["stage1_evidence"][:240],
                        vt_model=cand["vt_model"],
                        vt_version=cand["vt_version"],
                    )
                    try:
                        adj = await frontier.run_frontier_vision_director(
                            prompt=s2_prompt,
                            schema=_STAGE2_SCHEMA,
                            image_paths=[img_path],
                        )
                        state["stage2_checked"] = idx_f + 1
                        if not adj.get("confirmed"):
                            dismissed += 1
                            continue
                        verified.append({
                            "chunk_id": cand["chunk_id"],
                            "chunk_index": cand["chunk_index"],
                            "scene_index": cand["scene_index"],
                            "frames": cand["frames"],
                            "vt_id": cand["vt_id"],
                            "vt_version": cand["vt_version"],
                            "vt_model": cand["vt_model"],
                            "severity": int(adj.get("severity") or cand["stage1_severity"]),
                            "defects": list(adj.get("defects") or cand["stage1_defects"]),
                            "evidence": str(adj.get("evidence") or cand["stage1_evidence"]),
                            "recommended_fix": str(adj.get("recommended_fix") or cand["stage1_fix"]),
                            "adjudicated_by": "frontier",
                        })
                    except Exception:
                        state["stage2_checked"] = idx_f + 1
                        verified.append({
                            "chunk_id": cand["chunk_id"],
                            "chunk_index": cand["chunk_index"],
                            "scene_index": cand["scene_index"],
                            "frames": cand["frames"],
                            "vt_id": cand["vt_id"],
                            "vt_version": cand["vt_version"],
                            "vt_model": cand["vt_model"],
                            "severity": cand["stage1_severity"],
                            "defects": cand["stage1_defects"],
                            "evidence": cand["stage1_evidence"],
                            "recommended_fix": cand["stage1_fix"],
                            "adjudicated_by": "local_stage1_fallback",
                        })
                else:
                    state["stage2_checked"] = idx_f + 1
                    verified.append({
                        "chunk_id": cand["chunk_id"],
                        "chunk_index": cand["chunk_index"],
                        "scene_index": cand["scene_index"],
                        "frames": cand["frames"],
                        "vt_id": cand["vt_id"],
                        "vt_version": cand["vt_version"],
                        "vt_model": cand["vt_model"],
                        "severity": cand["stage1_severity"],
                        "defects": cand["stage1_defects"],
                        "evidence": cand["stage1_evidence"],
                        "recommended_fix": cand["stage1_fix"],
                        "adjudicated_by": "local_stage1",
                    })

        verified.sort(key=lambda d: (-int(d["severity"]), int(d["chunk_index"])))
        state["verified_defects"] = verified
        state["dismissed_false_positives"] = dismissed
        state["status"] = "completed"
        state["phase"] = "done"
        state["elapsed_sec"] = round(time.time() - t0, 1)
        state["finished_at"] = db.utc_now()
        return state
    except Exception as exc:
        state["status"] = "failed"
        state["error"] = str(exc)[:300]
        state["elapsed_sec"] = round(time.time() - t0, 1)
        state["finished_at"] = db.utc_now()
        return state
