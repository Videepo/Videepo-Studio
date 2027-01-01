"""Hybrid Visual QA engine for Overnight Director Campaigns.

Pass 1 (Local vLLM qwen3-vl-32b-nvfp4, $0): screens 5-frame rendered strips against
source framing and assigned character sheets between render waves.
Pass 2 (Frontier Vision, budget-capped): escalates only `suspect` clips to compute
a Frontier Score (1-10) and a concrete targeted repair recipe (max 1 retry per chunk).
"""
from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from . import config, db, frontier, vision

LOCAL_SCREEN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "suspect"]},
        "defect_type": {
            "type": "string",
            "enum": ["none", "limb_merge", "character_mismatch", "opening_flash", "severe_drift", "frozen_motion", "other"],
        },
        "summary": {"type": "string"},
    },
    "required": ["verdict", "defect_type", "summary"],
}

FRONTIER_QA_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "frontier_score": {"type": "number"},
        "defect_confirmed": {"type": "boolean"},
        "defect_type": {"type": "string"},
        "fix_action": {"type": "string", "enum": ["none", "rerender_video", "regen_kf_and_video"]},
        "style_prompt_override": {"type": ["string", "null"]},
        "video_prompt_override": {"type": ["string", "null"]},
        "quality_lora": {"type": ["string", "null"]},
        "reason": {"type": "string"},
    },
    "required": [
        "frontier_score",
        "defect_confirmed",
        "defect_type",
        "fix_action",
        "style_prompt_override",
        "video_prompt_override",
        "quality_lora",
        "reason",
    ],
}


def extract_5frame_strip(video_path: Path, out_path: Path, tile_w: int = 360) -> Optional[Path]:
    if not video_path.is_file():
        return None
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        probe = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1", str(video_path),
            ],
            text=True,
        ).strip()
        nf = max(1, int(probe))
        idxs = sorted(set([0, nf // 4, nf // 2, (3 * nf) // 4, max(0, nf - 1)]))
        sel = "+".join(f"eq(n\\,{i})" for i in idxs)
        subprocess.check_call(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(video_path),
                "-vf", f"select={sel},scale={tile_w}:-1,tile={len(idxs)}x1",
                "-frames:v", "1", "-q:v", "3", str(out_path),
            ]
        )
        return out_path if out_path.is_file() else None
    except Exception:
        return None


async def _screen_local_vllm(
    *,
    vision_url: str,
    vision_model: str,
    comfy_url: str,
    strip_path: Path,
    ref_paths: List[Path],
    chunk_summary: str,
) -> Optional[Dict[str, Any]]:
    vclient = vision.VisionClient(
        base_url=(vision_url or config.DEFAULT_VISION_URL),
        model=(vision_model or config.DEFAULT_VISION_MODEL),
    )
    health = await vclient.check_health()
    if not health.get("online"):
        return None
    if health.get("sleeping"):
        eff_comfy = (comfy_url or config.DEFAULT_COMFY_URL or "").rstrip("/")
        comfy_busy = True
        if eff_comfy:
            try:
                async with httpx.AsyncClient(timeout=3.0) as c:
                    qr = await c.get(f"{eff_comfy}/queue")
                    if qr.status_code == 200:
                        qd = qr.json()
                        comfy_busy = bool(qd.get("queue_running") or qd.get("queue_pending"))
            except Exception:
                comfy_busy = True
        if comfy_busy:
            return None
        try:
            async with httpx.AsyncClient(timeout=15.0) as c:
                await c.post(f"{eff_comfy}/free", json={"unload_models": True, "free_memory": True})
            await asyncio.sleep(1.0)
            async with httpx.AsyncClient(timeout=25.0) as c:
                await c.post(f"{vclient.base_url}/wake_up")
            health = await vclient.check_health()
            if health.get("sleeping"):
                return None
        except Exception:
            return None

    served = str(health.get("served_model") or vclient.model)
    prompt = (
        "You are a VFX QA screener. Inspect the 5-frame rendered video strip (Image 1) against the "
        "attached reference keyframe / character sheets (subsequent images). "
        f"Shot context: {chunk_summary}\n"
        "Flag verdict='suspect' ONLY if there is a clear, obvious visual defect: merged/extra limbs, "
        "blatant character-model mismatch (e.g. fluffy real animal instead of armored biomechanical character), "
        "harsh stray opening flash/bleed, severe geometry warp, or frozen motion across all 5 frames. "
        "Otherwise return verdict='pass'. Return strict JSON matching:\n"
        f"{json.dumps(LOCAL_SCREEN_SCHEMA, separators=(',', ':'))}"
    )
    parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    for p in [strip_path, *ref_paths[:2]]:
        if p.is_file():
            b64 = await asyncio.to_thread(vision._encode_image_b64, p, max_dim=1024, quality=82)
            parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    try:
        async with httpx.AsyncClient(timeout=40.0) as c:
            resp = await c.post(
                f"{vclient.base_url}/v1/chat/completions",
                json={
                    "model": served,
                    "temperature": 0.1,
                    "max_tokens": 350,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": parts}],
                },
            )
            if resp.status_code >= 400:
                return None
            raw = (((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
        parsed = vision._extract_json_object(raw)
        if isinstance(parsed, dict) and parsed.get("verdict") in ("pass", "suspect"):
            return parsed
    except Exception:
        return None
    return None


async def evaluate_chunk_render_hybrid(
    *,
    project_id: str,
    chunk_id: str,
    qa_mode: str = "hybrid",
    frontier_calls_remaining: int = 0,
) -> Dict[str, Any]:
    """
    Evaluate a chunk's active video take using the selected QA mode:
      - `hybrid` (default): Local vLLM screens ($0) -> escalates ONLY `suspect` clips to Frontier Vision.
      - `local_only`: Local vLLM only ($0).
      - `frontier_only`: Direct Frontier Vision judge (bounded by frontier_calls_remaining).
    Returns {verdict, frontier_score, frontier_calls_used, defect_confirmed, fix_action, repair_patch, strip_path, summary}.
    """
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ? AND project_id = ?", (chunk_id, project_id)).fetchone())
        vt = db.row_to_dict(
            conn.execute(
                "SELECT * FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                (chunk_id,),
            ).fetchone()
        )
        kt = db.row_to_dict(
            conn.execute(
                "SELECT * FROM keyframe_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                (chunk_id,),
            ).fetchone()
        )
        an = db.row_to_dict(conn.execute("SELECT scene_description FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone())

    if not proj or not chunk or not vt:
        return {
            "verdict": "skipped",
            "frontier_score": None,
            "frontier_calls_used": 0,
            "defect_confirmed": False,
            "fix_action": "none",
            "repair_patch": {},
            "strip_path": None,
            "summary": "Missing active video take.",
        }

    vid_p = config.resolve_storage_path(vt.get("file_path"))
    if not vid_p or not vid_p.is_file():
        return {
            "verdict": "skipped",
            "frontier_score": None,
            "frontier_calls_used": 0,
            "defect_confirmed": False,
            "fix_action": "none",
            "repair_patch": {},
            "strip_path": None,
            "summary": "Rendered clip file missing on disk.",
        }

    strip_out = Path(proj["work_dir"]) / "director_diagnostics" / f"qa_{chunk_id}_{vt['id']}.jpg"
    strip_p = await asyncio.to_thread(extract_5frame_strip, vid_p, strip_out)
    if not strip_p:
        return {
            "verdict": "skipped",
            "frontier_score": None,
            "frontier_calls_used": 0,
            "defect_confirmed": False,
            "fix_action": "none",
            "repair_patch": {},
            "strip_path": None,
            "summary": "Could not extract 5-frame QA strip.",
        }

    refs: List[Path] = []
    if kt and kt.get("file_path"):
        kp = config.resolve_storage_path(kt["file_path"])
        if kp and kp.is_file():
            refs.append(kp)
    if chunk.get("source_keyframe_path"):
        sp = Path(chunk["source_keyframe_path"])
        if sp.is_file():
            refs.append(sp)

    chunk_summary = str((an or {}).get("scene_description") or chunk.get("video_prompt_override") or f"Chunk #{chunk['chunk_index']}")[:240]
    local_res: Optional[Dict[str, Any]] = None

    if qa_mode in ("hybrid", "local_only"):
        local_res = await _screen_local_vllm(
            vision_url=str(proj.get("vision_url") or config.DEFAULT_VISION_URL),
            vision_model=str(proj.get("vision_model") or config.DEFAULT_VISION_MODEL),
            comfy_url=str(proj.get("comfy_url") or config.DEFAULT_COMFY_URL),
            strip_path=strip_p,
            ref_paths=refs,
            chunk_summary=chunk_summary,
        )
        if local_res and local_res.get("verdict") == "pass":
            return {
                "verdict": "pass",
                "frontier_score": None,
                "frontier_calls_used": 0,
                "defect_confirmed": False,
                "fix_action": "none",
                "repair_patch": {},
                "strip_path": str(strip_p),
                "summary": f"Local QA pass: {local_res.get('summary') or 'clean'}",
            }
        if qa_mode == "local_only":
            suspect = bool(local_res and local_res.get("verdict") == "suspect")
            return {
                "verdict": "suspect" if suspect else "pass",
                "frontier_score": None,
                "frontier_calls_used": 0,
                "defect_confirmed": suspect,
                "fix_action": "rerender_video" if suspect else "none",
                "repair_patch": {},
                "strip_path": str(strip_p),
                "summary": (local_res or {}).get("summary") or "Local QA unavailable; passed.",
            }

    # Escalate to Frontier Vision if budget permits
    should_call_frontier = (qa_mode == "frontier_only") or bool(local_res and local_res.get("verdict") == "suspect")
    if not should_call_frontier or frontier_calls_remaining <= 0:
        return {
            "verdict": "flagged" if (local_res and local_res.get("verdict") == "suspect") else "pass",
            "frontier_score": None,
            "frontier_calls_used": 0,
            "defect_confirmed": False,
            "fix_action": "none",
            "repair_patch": {},
            "strip_path": str(strip_p),
            "summary": (
                f"Local QA suspect ({(local_res or {}).get('defect_type')}); Frontier call cap reached — flagged for morning review."
                if (local_res and local_res.get("verdict") == "suspect")
                else "Local QA unavailable; skipped Frontier escalation."
            ),
        }

    f_prompt = (
        f"You are the Videepo Frontier QA Judge reviewing Chunk #{int(chunk['chunk_index']):04d}. "
        f"Image 1 is the 5-frame rendered clip strip; subsequent images are the active keyframe and source frame. "
        f"Shot context: {chunk_summary}. "
        f"Local screener note: {(local_res or {}).get('summary') or 'direct review'}.\n"
        "Assign a Frontier Score (1.0-10.0). Set defect_confirmed=true ONLY if score < 6.5 due to a real defect "
        "(merged limbs, wrong character design, opening flash bleed, severe warp, or frozen motion). "
        "Choose fix_action='regen_kf_and_video' if frame 0 itself is defective, 'rerender_video' if frame 0 is clean "
        "but motion/anatomy broke later, or 'none' if acceptable. Never suggest >1 quality LoRA."
    )
    try:
        f_res = await frontier.run_frontier_vision_director(
            prompt=f_prompt,
            schema=FRONTIER_QA_SCHEMA,
            image_paths=[strip_p, *refs[:2]],
            project_id=project_id,
            is_automation=True,
            timeout_sec=60.0,
        )
        score = round(max(1.0, min(10.0, float(f_res.get("frontier_score", 7.5)))), 2)
        confirmed = bool(f_res.get("defect_confirmed")) and score < 6.5
        fix_act = str(f_res.get("fix_action") or "none") if confirmed else "none"
        repair_patch: Dict[str, Any] = {}
        if f_res.get("style_prompt_override"):
            repair_patch["style_prompt_override"] = str(f_res["style_prompt_override"]).strip()
        if f_res.get("video_prompt_override"):
            repair_patch["video_prompt_override"] = str(f_res["video_prompt_override"]).strip()
        if f_res.get("quality_lora") in ("none", "motion_combat", "cinematic_v1"):
            repair_patch["quality_lora"] = str(f_res["quality_lora"])
        return {
            "verdict": "defect" if confirmed else "pass",
            "frontier_score": score,
            "frontier_calls_used": 1,
            "defect_confirmed": confirmed,
            "fix_action": fix_act,
            "repair_patch": repair_patch,
            "strip_path": str(strip_p),
            "summary": f"Frontier score {score}/10 — {str(f_res.get('reason') or '')[:180]}",
        }
    except Exception as exc:
        return {
            "verdict": "flagged",
            "frontier_score": None,
            "frontier_calls_used": 0,
            "defect_confirmed": False,
            "fix_action": "none",
            "repair_patch": {},
            "strip_path": str(strip_p),
            "summary": f"Frontier QA error ({type(exc).__name__}); flagged for morning review.",
        }
