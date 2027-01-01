from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Set, Tuple

import httpx

from . import (
    characters_service,
    config,
    db,
    embedder,
    escalation_engine,
    frontier,
    source_cutout,
    source_scout,
    vision,
    workflows,
)

DEFAULT_PASS_THRESHOLD = 7.8


def _pick_best_source_for_angle(
    source_media: Sequence[Dict[str, Any]],
    desired_angle: str,
) -> Optional[Dict[str, Any]]:
    """Select the cleanest solo Source Bank crop matching `desired_angle` (with graceful fallback)."""
    singles = [
        m for m in source_media
        if not m.get("is_sheet") and m.get("file_path") and Path(m["file_path"]).is_file()
    ]
    if not singles:
        return None
    want = (desired_angle or "three_quarter").lower()
    exact = [m for m in singles if (m.get("view_angle") or "").lower() == want]
    pool = exact if exact else singles
    pool.sort(key=lambda m: (float(m.get("quality_score") or 6.0), int(bool(m.get("is_primary")))), reverse=True)
    return pool[0]


def _pick_best_hero_source(source_media: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Prefer a sharp 3/4 or front solo source crop when generating the Stage 1 Hero anchor."""
    for pref in ("three_quarter", "front", "side", "wide"):
        m = _pick_best_source_for_angle(source_media, pref)
        if m and (m.get("view_angle") or "").lower() == pref:
            return m
    return _pick_best_source_for_angle(source_media, "three_quarter")


async def evaluate_target_sheet_view_with_vlm(
    *,
    candidate_path: Path,
    hero_path: Optional[Path],
    source_ref_path: Optional[Path],
    character_name: str,
    form_name: str,
    form_type: str,
    requested_angle: str,
    vision_url: str,
    vision_model: str,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    entity_category: str = "character",
    taste_rubric: str = "",
) -> Dict[str, Any]:
    """
    Automatic VLM Evaluator (local Qwen3-VL, $0):
    Inspects the generated Target Style Bank view against BOTH the locked Primary Hero
    (style/color/armor/species consistency) AND the authentic Source Reference (show design,
    proportions, asymmetry, requested camera angle).
    Returns `{score_10, passed, angle_correct, identity_consistent, artifacts_or_hallucinations,
    defect_summary, repair_instruction}`.
    """
    fallback = {
        "score_10": 7.0,
        "passed": False,
        "angle_correct": True,
        "identity_consistent": True,
        "artifacts_or_hallucinations": False,
        "defect_summary": "Evaluator could not inspect this view.",
        "repair_instruction": f"Regenerate clean {requested_angle} view matching the locked Hero Concept.",
    }
    if not candidate_path.is_file():
        return {**fallback, "score_10": 0.0, "defect_summary": "Generated image file missing."}

    img_blocks: List[Dict[str, Any]] = []
    img_legend: List[str] = []
    idx = 1
    if hero_path and hero_path.is_file():
        b_hero = await asyncio.to_thread(vision._encode_image_b64, hero_path, 640, 86)
        img_legend.append(f"- IMAGE {idx}: LOCKED PRIMARY HERO (target photoreal style, colors, armor/fur, face & material identity).")
        img_blocks.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b_hero}"}})
        idx += 1
    if source_ref_path and source_ref_path.is_file():
        b_src = await asyncio.to_thread(vision._encode_image_b64, source_ref_path, 640, 86)
        img_legend.append(f"- IMAGE {idx}: ORIGINAL SHOW SOURCE REFERENCE (authentic silhouette, proportions, asymmetry, show design).")
        img_blocks.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b_src}"}})
        idx += 1
    b_cand = await asyncio.to_thread(vision._encode_image_b64, candidate_path, 768, 88)
    img_legend.append(f"- IMAGE {idx}: CANDIDATE GENERATED VIEW to grade (requested angle: '{requested_angle}').")
    img_blocks.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b_cand}"}})

    angle_label = requested_angle.replace("_", " ")
    cat_guard = ""
    if entity_category in ("ship", "base", "prop"):
        cat_guard = (
            "4. CRITICAL CATEGORY GUARD: This asset is an inanimate STARSHIP / BASE / PROP (NOT a robot character!). "
            "If the candidate image turns it into a bipedal humanoid robot or gives it arms, legs, hands, or a character body, "
            "you MUST set `artifacts_or_hallucinations: true`, `identity_consistent: false`, and `score_10` <= 1.5!\n"
        )
    elif workflows.detect_studio_mode_bucket(form_name, form_type, entity_category) == "creature_look":
        loco = workflows.detect_creature_locomotion(character_name, form_name, "", form_type)
        if loco == "quadruped":
            cat_guard = (
                "4. CRITICAL QUADRUPED ANATOMY GUARD: This character is a FOUR-LEGGED QUADRUPED ANIMAL (standing on all four "
                "legs/hooves/paws with a horizontal back). If the candidate stands upright on two hind legs like a humanoid, "
                "minotaur, or bipedal anthropomorphic monster, OR has humanoid arms/hands/fingers, you MUST set "
                "`artifacts_or_hallucinations: true`, `identity_consistent: false`, and `score_10` <= 2.0!\n"
            )
        elif loco == "arachnid_insect":
            cat_guard = (
                "4. CRITICAL ARTHROPOD ANATOMY GUARD: This character is an INSECT/ARACHNID creature look. If it has a bipedal "
                "humanoid torso, human arms, or hands, set `artifacts_or_hallucinations: true` and `score_10` <= 2.0!\n"
            )
    prompt = (
        f"You are a strict VFX Character Design Supervisor grading a generated turnaround view for "
        f"'{character_name} — {form_name}' ({form_type}, category: {entity_category}).\n"
        f"Requested camera angle: '{angle_label}'.\n\n"
        "Images provided:\n"
        + "\n".join(img_legend)
        + "\n\nGrade the CANDIDATE GENERATED VIEW strictly on:\n"
        "1. Requested Camera Angle: Does it actually show a true "
        f"'{angle_label}' view? (Fail if 'side' is really 3/4, 'back' shows the front/face, or 'closeup' is a full-body shot.)\n"
        "2. Hero Identity & Style Consistency: Does it match the Primary Hero's exact colors, armor/fur/scales, face design, and photoreal VFX studio finish?\n"
        "3. Show Silhouette & Anatomy: Does it respect the original show's proportions and asymmetry without squishing, extra limbs, double heads, ghosting, held props/weapons, or hallucinated faces on the back of the head?\n"
        f"{cat_guard}"
        f"{(taste_rubric + chr(10)) if taste_rubric else ''}\n"
        "Return STRICT JSON ONLY:\n"
        "{\n"
        '  "score_10": 0.0 to 10.0,\n'
        '  "angle_correct": true or false,\n'
        '  "identity_consistent": true or false,\n'
        '  "artifacts_or_hallucinations": true or false,\n'
        '  "defect_summary": "1 short plain-English sentence naming the exact visual issue (or \'Clean accurate view\' if passing)",\n'
        '  "repair_instruction": "Specific surgical instruction for an image editor to fix the issue while preserving the Primary Hero style"\n'
        "}"
    )

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            vc = vision.VisionClient(vision_url, vision_model)
            served = await vc._resolve_served_model(client)
            resp = await client.post(
                f"{vision_url.rstrip('/')}/v1/chat/completions",
                json={
                    "model": served,
                    "temperature": 0.0,
                    "max_tokens": 320,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": prompt}, *img_blocks],
                        }
                    ],
                },
            )
            if resp.status_code >= 400:
                return fallback
            txt = ((((resp.json().get("choices") or [{}])[0]).get("message") or {}).get("content")) or ""
            parsed = vision._extract_json_object(txt)
            score = round(max(0.0, min(10.0, float(parsed.get("score_10") if parsed.get("score_10") is not None else 6.5))), 2)
            angle_ok = bool(parsed.get("angle_correct", True))
            id_ok = bool(parsed.get("identity_consistent", True))
            bad_art = bool(parsed.get("artifacts_or_hallucinations", False))
            passed = bool(score >= pass_threshold and angle_ok and id_ok and not bad_art)
            return {
                "score_10": score,
                "passed": passed,
                "angle_correct": angle_ok,
                "identity_consistent": id_ok,
                "artifacts_or_hallucinations": bad_art,
                "defect_summary": str(parsed.get("defect_summary") or ("Clean accurate view" if passed else "Needs visual correction")).strip(),
                "repair_instruction": str(parsed.get("repair_instruction") or "").strip(),
            }
    except Exception:
        return fallback


def _can_use_frontier_image(allow_frontier: bool) -> Tuple[bool, str]:
    """Check whether Frontier image generation (Nano Banana) is allowed, configured, and under budget cap."""
    if not allow_frontier:
        return False, "disabled_by_user"
    f_cfg = frontier.get_frontier_settings()
    if f_cfg.get("strict_local_only"):
        return False, "strict_local_only"
    cap = frontier.resolve_capability_provider("image_edit")
    if not cap.get("available"):
        return False, "no_frontier_image_provider"
    usage = frontier.get_frontier_usage_summary(limit_recent=1)
    if usage.get("cap_reached"):
        return False, "monthly_cap_reached"
    prov = cap.get("provider") or "google"
    model_id = "frontier_nano_banana" if prov == "google" else "frontier_gpt_image"
    return True, model_id


def _rebuild_target_turnaround_sheet_for_form(
    conn: Any,
    form_id: str,
    style_profile_id: str,
    *,
    promote_primary: bool = False,
) -> Optional[str]:
    """Auto-stitch a clean Target Turnaround Sheet once >= 2 single target angles exist."""
    frow = conn.execute(
        """
        SELECT cf.id, cf.name AS form_name, c.name AS character_name, c.series_name
        FROM character_forms cf JOIN characters c ON c.id = cf.character_id
        WHERE cf.id = ?
        """,
        (form_id,),
    ).fetchone()
    if not frow:
        return None
    tgt_rows = [
        dict(m)
        for m in conn.execute(
            """
            SELECT * FROM character_media
            WHERE form_id = ? AND bank = 'target' AND is_sheet = 0
              AND (style_profile_id = ? OR style_profile_id IS NULL)
            ORDER BY is_primary DESC, COALESCE(quality_score, 7.0) DESC, created_at DESC
            """,
            (form_id, style_profile_id),
        ).fetchall()
        if m["file_path"] and Path(m["file_path"]).is_file()
    ]
    if len(tgt_rows) < 2:
        return None

    picked: List[Dict[str, Any]] = []
    seen_angles: Set[str] = set()
    for it in tgt_rows:
        ang = (it.get("view_angle") or "").lower()
        if ang not in seen_angles:
            picked.append(it)
            seen_angles.add(ang)
    for it in tgt_rows:
        if len(picked) >= 6:
            break
        if it not in picked:
            picked.append(it)

    # Replace any previous auto-stitched target turnaround sheet for this style profile
    old_sheets = conn.execute(
        """
        SELECT id, file_path FROM character_media
        WHERE form_id = ? AND bank = 'target' AND is_sheet = 1
          AND (style_profile_id = ? OR style_profile_id IS NULL)
        """,
        (form_id, style_profile_id),
    ).fetchall()
    for os_row in old_sheets:
        conn.execute("DELETE FROM character_media WHERE id = ?", (os_row["id"],))
        if os_row["file_path"]:
            Path(os_row["file_path"]).unlink(missing_ok=True)

    new_sid = db.new_id("cmed")
    dst_dir = Path(tgt_rows[0]["file_path"]).parent
    sheet_path = dst_dir / f"{new_sid}_turnaround_sheet.png"
    characters_service.assemble_sheet_collage(
        picked[:6],
        f"{frow['character_name']} — {frow['form_name']} (TARGET TURNAROUND)",
        sheet_path,
        subtitle=f"{len(picked[:6])} QA-verified angles · auto-built",
    )
    vec, used_model = embedder.compute_image_embedding_with_model(sheet_path, allow_download=False)
    if promote_primary:
        conn.execute(
            """
            UPDATE character_media SET is_primary = 0
            WHERE form_id = ? AND bank = 'target'
              AND (style_profile_id = ? OR style_profile_id IS NULL)
            """,
            (form_id, style_profile_id),
        )
    conn.execute(
        """
        INSERT INTO character_media (
            id, form_id, bank, view_angle, file_path, is_primary, is_sheet,
            origin, style_profile_id, embedding_json, embedding_model, created_at
        ) VALUES (?, ?, 'target', 'turnaround_sheet', ?, ?, 1, 'sheet_autopilot', ?, ?, ?, ?)
        """,
        (new_sid, form_id, str(sheet_path), 1 if promote_primary else 0, style_profile_id, json.dumps(vec) if vec else None, used_model or "", db.utc_now()),
    )
    return new_sid


async def run_cast_sheet_autopilot(
    project_id: str,
    *,
    form_ids: Optional[List[str]] = None,
    characters_only: bool = True,
    run_source_scout: bool = True,
    allow_frontier: bool = True,
    local_view_model: str = "flux2_dev",
    local_candidates_per_angle: int = 1,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    evaluate_existing_views: bool = False,
    force_regenerate_hero: bool = False,
    replace_existing_views: bool = False,
    custom_hero_directive: str = "",
    job_manager: Any = None,
    job_id: Optional[str] = None,
    progress_cb: Optional[Callable[[int, int, str], Awaitable[None]]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    evaluator_fn: Optional[Callable[..., Awaitable[Dict[str, Any]]]] = None,
    comparator_fn: Optional[Callable[..., Awaitable[Dict[str, Any]]]] = None,
    studio_runner_fn: Optional[Callable[..., Awaitable[Optional[str]]]] = None,
    scout_runner_fn: Optional[Callable[..., Awaitable[Dict[str, Any]]]] = None,
    audit_runner_fn: Optional[Callable[..., Awaitable[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """
    End-to-End 6-Stage Autonomous Character Sheet Builder:
      Stage 1: Capture & clean missing Source Bank images (Auto-Scout + Island-Pruned Cutout + Hygiene Audit)
      Stage 2: Generate missing Primary Hero via Frontier model (Nano Banana) for each form
      Stage 3: Generate missing Cohesive Multi-Angle views locally (ComfyUI Qwen-Edit / FLUX.2)
      Stage 4: Evaluator Pass 1 (local Qwen3-VL) grading every generated view against Hero + Source
      Stage 5: Bounded Frontier Fix / Redo (max 1 rescue per failing view using Evaluator's repair instruction)
      Stage 6: Final Evaluator Pass 2 -> Auto-Accept & stitch Turnaround Sheet, OR escalate cleanly to Director Inbox
    """
    eval_view = evaluator_fn or evaluate_target_sheet_view_with_vlm
    is_canceled = cancel_check or (lambda: False)

    async def _prog(cur: int, tot: int, msg: str) -> None:
        if progress_cb:
            await progress_cb(cur, tot, msg)

    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise KeyError(f"Project not found: {project_id}")
        bible = characters_service.hydrate_series_characters(conn, project_id)
        series_name = bible["series_name"]
        active_style_id = bible["active_style_profile_id"]
        vurl = proj.get("vision_url") or config.DEFAULT_VISION_URL
        vmodel = proj.get("vision_model") or config.DEFAULT_VISION_MODEL
        style_bible = proj.get("default_style_prompt") or config.DEFAULT_STYLE_PROMPT

    # Build target form list (when no explicit form_ids are passed, default to characters_only=True to skip ships/bases/props)
    sel_set = set(form_ids or [])
    target_forms: List[Dict[str, Any]] = []
    for ch in bible["characters"]:
        ecat_ch = ch.get("entity_category") or "character"
        if not sel_set and characters_only and ecat_ch != "character":
            continue
        for frm in ch["forms"]:
            if sel_set and frm["id"] not in sel_set:
                continue
            target_forms.append({**frm, "character_name": ch["name"], "entity_category": ecat_ch})

    total_forms = max(1, len(target_forms))
    summary: Dict[str, Any] = {
        "series_name": series_name,
        "forms_processed": 0,
        "source_scout_ran": False,
        "heroes_generated_frontier": 0,
        "heroes_generated_local": 0,
        "local_views_generated": 0,
        "views_evaluated_pass1": 0,
        "views_passed_local": 0,
        "frontier_repairs_attempted": 0,
        "views_passed_after_frontier": 0,
        "escalated_to_inbox": 0,
        "turnaround_sheets_stitched": 0,
        "tournament_matches_run": 0,
        "preference_pairs_logged": 0,
        "errors": [],
        "per_form": [],
    }
    last_studio_error: Dict[str, Optional[str]] = {"msg": None}

    # Helper to invoke Stage C studio generation (either real job_manager._run_sheet_studio_job or injected test mock)
    async def _run_studio_gen(payload: Dict[str, Any]) -> Optional[str]:
        last_studio_error["msg"] = None
        if studio_runner_fn is not None:
            return await studio_runner_fn(payload)
        if job_manager is None:
            raise RuntimeError("job_manager required to execute Sheet Studio generation")
        fid = payload["form_id"]
        with db.db_conn() as conn:
            before_ids = {
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM character_media WHERE form_id = ? AND bank = 'target'",
                    (fid,),
                ).fetchall()
            }
        sub_job = {
            "id": job_id or db.new_id("job"),
            "project_id": project_id,
            "payload_json": json.dumps(payload),
        }
        # Resilient transient-error retry (e.g. Gemini HTTP 503/429 high-demand spikes) so one blip never kills the batch
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                await job_manager._run_sheet_studio_job(sub_job)
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                last_studio_error["msg"] = str(exc)
                msg = str(exc).lower()
                is_transient = any(tok in msg for tok in ("503", "429", "high demand", "temporarily unavailable", "timeout", "overloaded"))
                if is_transient and attempt < 2 and not is_canceled():
                    await asyncio.sleep(4.0 * (attempt + 1))
                    continue
                summary["errors"].append(f"{payload.get('model_id')}/{payload.get('view_angle')}: {str(exc)[:220]}")
                return None
        if last_exc is not None:
            summary["errors"].append(f"{payload.get('model_id')}/{payload.get('view_angle')}: {str(last_exc)[:220]}")
            return None
        with db.db_conn() as conn:
            after_rows = conn.execute(
                "SELECT id FROM character_media WHERE form_id = ? AND bank = 'target' ORDER BY created_at DESC",
                (fid,),
            ).fetchall()
            for r in after_rows:
                if r["id"] not in before_ids:
                    return r["id"]
        return None

    # -----------------------------------------------------------------------
    # STAGE 1: Source Bank Capture & Hygiene (if any form has missing angles)
    # -----------------------------------------------------------------------
    forms_needing_source = [
        f["id"]
        for f in target_forms
        if (f.get("source_coverage") or {}).get("missing_angles") or not f.get("source_media")
    ]
    if run_source_scout and forms_needing_source:
        if is_canceled():
            raise InterruptedError("Canceled by user")
        await _prog(0, total_forms, f"Stage 1/6: Auto-Scouting & cleaning Source Bank for {len(forms_needing_source)} form(s)...")
        if scout_runner_fn is not None:
            await scout_runner_fn(project_id, form_ids=forms_needing_source)
        else:
            await source_scout.run_source_scout_for_project(
                project_id,
                form_ids=forms_needing_source,
                include_series_pool=True,
                frames_per_chunk=2,
                max_chunks=140 if len(forms_needing_source) <= 2 else 80,
                auto_stitch_source_sheets=True,
                cancel_check=is_canceled,
            )
        if audit_runner_fn is not None:
            await audit_runner_fn(project_id)
        else:
            await source_cutout.audit_and_prune_source_bank_for_series(
                project_id,
                form_ids=forms_needing_source,
                max_per_angle=2,
                max_per_form=8,
                rerun_island_cutout=False,
                restitch_source_sheets=True,
            )
        if job_manager is not None and getattr(job_manager, "ws_hub", None) is not None:
            await job_manager.ws_hub.broadcast("characters_updated", {"project_id": project_id})
        summary["source_scout_ran"] = True

        # Re-hydrate bible after Stage 1 capture & hygiene
        with db.db_conn() as conn:
            bible = characters_service.hydrate_series_characters(conn, project_id)
        target_forms = []
        for ch in bible["characters"]:
            ecat_ch = ch.get("entity_category") or "character"
            if not sel_set and characters_only and ecat_ch != "character":
                continue
            for frm in ch["forms"]:
                if sel_set and frm["id"] not in sel_set:
                    continue
                target_forms.append({**frm, "character_name": ch["name"], "entity_category": ecat_ch})

    # -----------------------------------------------------------------------
    # STAGES 2–6 PER FORM
    # -----------------------------------------------------------------------
    for f_idx, frm in enumerate(target_forms):
        if is_canceled():
            raise InterruptedError("Canceled by user")

        fid = frm["id"]
        cname = frm["character_name"]
        fname = frm["name"]
        ftype = frm.get("form_type") or "primary"
        ecat = frm.get("entity_category") or "character"
        label = f"{cname} — {fname}"
        req_angles = list(characters_service.REQUIRED_SOURCE_ANGLES_BY_CATEGORY.get(ecat, ["front", "three_quarter", "side", "back", "closeup"]))

        form_report: Dict[str, Any] = {
            "form_id": fid,
            "label": label,
            "hero_created": False,
            "views_generated": [],
            "views_passed_local": [],
            "views_repaired_frontier": [],
            "views_escalated": [],
            "skipped_reason": None,
        }

        src_media = frm.get("source_media") or []
        best_hero_src = _pick_best_hero_source(src_media)
        if not best_hero_src:
            form_report["skipped_reason"] = "no_source_bank_crops"
            summary["per_form"].append(form_report)
            continue

        # -------------------------------------------------------------------
        # STAGE 2: Frontier Hero Concept Generation (if missing or forced redesign)
        # -------------------------------------------------------------------
        tgt_media = frm.get("target_media") or []
        custom_dir = (custom_hero_directive or "").strip()
        single_tgt_hero = next(
            (m for m in tgt_media if not m.get("is_sheet") and m.get("is_primary") and m.get("file_path") and Path(m["file_path"]).is_file()),
            None,
        ) or next(
            (m for m in tgt_media if not m.get("is_sheet") and m.get("file_path") and Path(m["file_path"]).is_file()),
            None,
        )
        primary_hero = None if force_regenerate_hero else (single_tgt_hero or frm.get("primary_target_media"))
        if not primary_hero:
            can_fr, fr_model = _can_use_frontier_image(allow_frontier)
            hero_model = fr_model if can_fr else "flux2_dev"
            hero_angle = (best_hero_src.get("view_angle") or "three_quarter").lower()
            await _prog(f_idx, total_forms, f"Stage 2/6 ({f_idx + 1}/{total_forms}): Generating Hero for {label} via {hero_model}...")
            hero_prompt = workflows.build_studio_hero_prompt(
                character_name=cname,
                form_name=fname,
                form_type=ftype,
                target_description=frm.get("target_description") or frm.get("source_description") or "",
                style_bible=style_bible,
                lora_trigger=frm.get("lora_trigger") or "",
                entity_category=ecat,
            )
            if custom_dir:
                hero_prompt = f"{hero_prompt} CRITICAL DESIGN REVISION DIRECTIVE: {custom_dir}"
            new_hero_id = await _run_studio_gen(
                {
                    "form_id": fid,
                    "source_path": best_hero_src["file_path"],
                    "view_angle": hero_angle,
                    "model_id": hero_model,
                    "prompt": hero_prompt,
                    "style_profile_id": active_style_id,
                    "width": 1024,
                    "height": 1024,
                }
            )
            # If Frontier Hero fails after retries/fallback (e.g. Google API outage), seamlessly fall back to local FLUX.2!
            if not new_hero_id and str(hero_model).startswith("frontier_") and not is_canceled():
                hero_model = "flux2_dev"
                await _prog(f_idx, total_forms, f"Stage 2/6 ({f_idx + 1}/{total_forms}): Frontier unavailable, falling back to local FLUX.2 Hero for {label}...")
                new_hero_id = await _run_studio_gen(
                    {
                        "form_id": fid,
                        "source_path": best_hero_src["file_path"],
                        "view_angle": hero_angle,
                        "model_id": hero_model,
                        "prompt": hero_prompt,
                        "style_profile_id": active_style_id,
                        "width": 1024,
                        "height": 1024,
                    }
                )
            if new_hero_id:
                with db.db_conn() as conn:
                    conn.execute(
                        "UPDATE character_media SET is_primary = 0 WHERE form_id = ? AND bank = 'target' AND (style_profile_id = ? OR style_profile_id IS NULL)",
                        (fid, active_style_id),
                    )
                    conn.execute("UPDATE character_media SET is_primary = 1 WHERE id = ?", (new_hero_id,))
                    if replace_existing_views:
                        old_views = conn.execute(
                            """
                            SELECT id, file_path FROM character_media
                            WHERE form_id = ? AND bank = 'target' AND is_sheet = 0 AND id != ?
                              AND (style_profile_id = ? OR style_profile_id IS NULL)
                            """,
                            (fid, new_hero_id, active_style_id),
                        ).fetchall()
                        for ov in old_views:
                            conn.execute("DELETE FROM character_media WHERE id = ?", (ov["id"],))
                            if ov["file_path"]:
                                Path(ov["file_path"]).unlink(missing_ok=True)
                    row_h = conn.execute("SELECT * FROM character_media WHERE id = ?", (new_hero_id,)).fetchone()
                    primary_hero = dict(row_h) if row_h else None
                form_report["hero_created"] = True
                if str(hero_model).startswith("frontier_"):
                    summary["heroes_generated_frontier"] += 1
                else:
                    summary["heroes_generated_local"] += 1

        if not primary_hero or not primary_hero.get("file_path") or not Path(primary_hero["file_path"]).is_file():
            form_report["skipped_reason"] = f"hero_generation_failed: {last_studio_error['msg'] or 'unknown error'}"
            summary["per_form"].append(form_report)
            continue

        hero_path = Path(primary_hero["file_path"])
        hero_angle = (primary_hero.get("view_angle") or "three_quarter").lower()

        # Re-read current target single views for this form & style profile
        with db.db_conn() as conn:
            cur_tgt_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT * FROM character_media
                    WHERE form_id = ? AND bank = 'target' AND is_sheet = 0
                      AND (style_profile_id = ? OR style_profile_id IS NULL)
                    ORDER BY is_primary DESC, created_at DESC
                    """,
                    (fid, active_style_id),
                ).fetchall()
                if r["file_path"] and Path(r["file_path"]).is_file()
            ]
        existing_angles = {(r.get("view_angle") or "").lower() for r in cur_tgt_rows}
        missing_angles = [a for a in req_angles if a not in existing_angles]

        # -------------------------------------------------------------------
        # STAGE 3: Local Cohesive Multi-Angle Generation for missing views
        # -------------------------------------------------------------------
        views_to_evaluate: List[Tuple[str, str, Optional[Path]]] = []
        if evaluate_existing_views:
            for r in cur_tgt_rows:
                if r["id"] == primary_hero["id"]:
                    continue
                ang = (r.get("view_angle") or "three_quarter").lower()
                s_ref = _pick_best_source_for_angle(src_media, ang)
                views_to_evaluate.append((r["id"], ang, Path(s_ref["file_path"]) if s_ref else None))

        from . import splat_pose, taste_memory

        n_cands = max(1, min(3, int(local_candidates_per_angle or 1)))
        base_seeds = [7823, 14947, 22073]

        for ang in missing_angles:
            if is_canceled():
                raise InterruptedError("Canceled by user")
            await _prog(
                f_idx,
                total_forms,
                f"Stage 3/6 ({f_idx + 1}/{total_forms}): Local {ang} view for {label}"
                + (f" (Best-of-{n_cands} tournament)..." if n_cands > 1 else "..."),
            )
            s_ref = _pick_best_source_for_angle(src_media, ang)
            s_ref_path = Path(s_ref["file_path"]) if s_ref else None
            pose_guide_path: Optional[Path] = None
            if not s_ref_path and ecat == "character":
                with db.db_conn() as conn:
                    pose_guide_path = splat_pose.resolve_posture_guide_for_angle(
                        conn,
                        form_id=fid,
                        series_name=series_name,
                        form_type=ftype,
                        view_angle=ang,
                        character_name=cname,
                        form_name=fname,
                        target_description=frm.get("target_description") or frm.get("source_description") or "",
                    )
            extra_guide = s_ref_path or pose_guide_path
            view_prompt = workflows.build_studio_view_prompt(
                character_name=cname,
                form_name=fname,
                form_type=ftype,
                view_angle=ang,
                target_description=frm.get("target_description") or frm.get("source_description") or "",
                style_bible=style_bible,
                has_source_ref=bool(s_ref_path),
                lora_trigger=frm.get("lora_trigger") or "",
                entity_category=ecat,
            )
            if pose_guide_path and not s_ref_path:
                view_prompt += (
                    " Follow ONLY the neutral grey clay silhouette posture and upright camera orientation of image 2; "
                    "keep 100% of the character's identity, colors, armor, fur, and face from image 1."
                )
            if custom_dir:
                view_prompt += f" CRITICAL DESIGN REVISION DIRECTIVE: {custom_dir}"

            cand_entries: List[Tuple[str, Path]] = []
            for c_idx in range(n_cands):
                if is_canceled():
                    raise InterruptedError("Canceled by user")
                gen_mid = await _run_studio_gen(
                    {
                        "form_id": fid,
                        "source_path": str(hero_path),
                        "extra_ref_path": str(extra_guide) if extra_guide else None,
                        "view_angle": ang,
                        "model_id": local_view_model,
                        "prompt": view_prompt,
                        "seed": base_seeds[c_idx % len(base_seeds)],
                        "style_profile_id": active_style_id,
                        "width": 1024,
                        "height": 1024,
                    }
                )
                if gen_mid:
                    with db.db_conn() as conn:
                        crow_g = conn.execute("SELECT file_path FROM character_media WHERE id = ?", (gen_mid,)).fetchone()
                    if crow_g and crow_g["file_path"] and Path(crow_g["file_path"]).is_file():
                        cand_entries.append((gen_mid, Path(crow_g["file_path"])))

            new_mid: Optional[str] = None
            if len(cand_entries) >= 2:
                await _prog(
                    f_idx,
                    total_forms,
                    f"Stage 3/6 ({f_idx + 1}/{total_forms}): Pairwise VLM Tournament ({len(cand_entries)} candidates) for {label} ({ang})...",
                )
                t_res = await taste_memory.run_pairwise_vlm_tournament(
                    cand_entries,
                    hero_path=hero_path,
                    series_name=series_name,
                    form_id=fid,
                    form_type=ftype,
                    character_name=cname,
                    form_name=fname,
                    requested_angle=ang,
                    entity_category=ecat,
                    prompt_used=view_prompt,
                    model_id=local_view_model,
                    vision_url=vurl,
                    vision_model=vmodel,
                    comparator_fn=comparator_fn,
                )
                new_mid = t_res.get("winner_id")
                summary["tournament_matches_run"] += len(t_res.get("matches") or [])
                summary["preference_pairs_logged"] += int(t_res.get("preference_pairs_logged") or 0)
                if job_manager is not None and getattr(job_manager, "ws_hub", None) is not None:
                    await job_manager.ws_hub.broadcast("characters_updated", {"project_id": project_id, "form_id": fid})
            elif len(cand_entries) == 1:
                new_mid = cand_entries[0][0]

            if new_mid:
                summary["local_views_generated"] += 1
                form_report["views_generated"].append(ang)
                views_to_evaluate.append((new_mid, ang, s_ref_path))

        # -------------------------------------------------------------------
        # STAGE 4 → 5 → 6: Evaluate Pass 1 → Bounded Frontier Fix → Final Eval / Escalate
        # -------------------------------------------------------------------
        for cand_mid, ang, s_ref_path in views_to_evaluate:
            if is_canceled():
                raise InterruptedError("Canceled by user")
            with db.db_conn() as conn:
                crow = conn.execute("SELECT file_path FROM character_media WHERE id = ?", (cand_mid,)).fetchone()
            if not crow or not crow["file_path"] or not Path(crow["file_path"]).is_file():
                continue
            cand_path = Path(crow["file_path"])

            # Stage 4: Evaluator Pass 1 (calibrated with Director's Taste Memory rubric!)
            await _prog(f_idx, total_forms, f"Stage 4/6 ({f_idx + 1}/{total_forms}): Evaluating {label} ({ang})...")
            with db.db_conn() as conn:
                t_rubric = taste_memory.build_taste_rubric_for_judge(conn, series_name, ftype, ang)
            if custom_dir:
                t_rubric = (
                    (t_rubric + "\n") if t_rubric else ""
                ) + f"MANDATORY DESIGN DIRECTIVE TO VERIFY: {custom_dir} (Deduct heavily if this requested design feature is missing.)"
            ev1 = await eval_view(
                candidate_path=cand_path,
                hero_path=hero_path,
                source_ref_path=s_ref_path,
                character_name=cname,
                form_name=fname,
                form_type=ftype,
                requested_angle=ang,
                vision_url=vurl,
                vision_model=vmodel,
                pass_threshold=pass_threshold,
                entity_category=ecat,
                taste_rubric=t_rubric,
            )
            summary["views_evaluated_pass1"] += 1
            with db.db_conn() as conn:
                conn.execute("UPDATE character_media SET quality_score = ? WHERE id = ?", (ev1["score_10"], cand_mid))

            if ev1.get("passed"):
                summary["views_passed_local"] += 1
                form_report["views_passed_local"].append({"angle": ang, "score": ev1["score_10"]})
                continue

            # Stage 5: Bounded Frontier Fix / Redo (max 1 rescue per failing view)
            best_mid = cand_mid
            best_ev = ev1
            can_fr, fr_model = _can_use_frontier_image(allow_frontier)
            if can_fr:
                await _prog(f_idx, total_forms, f"Stage 5/6 ({f_idx + 1}/{total_forms}): Frontier repair for {label} ({ang})...")
                summary["frontier_repairs_attempted"] += 1
                base_view_prompt = workflows.build_studio_view_prompt(
                    character_name=cname,
                    form_name=fname,
                    form_type=ftype,
                    view_angle=ang,
                    target_description=frm.get("target_description") or frm.get("source_description") or "",
                    style_bible=style_bible,
                    has_source_ref=bool(s_ref_path),
                    lora_trigger=frm.get("lora_trigger") or "",
                    entity_category=ecat,
                )
                repair_clause = (ev1.get("repair_instruction") or ev1.get("defect_summary") or "").strip()
                fix_prompt = (
                    f"{base_view_prompt}\n"
                    f"CRITICAL FIX REQUIRED: {repair_clause} "
                    "Strictly preserve the exact colors, materials, face, and proportions of the locked Hero (Image 1) "
                    "and authentic show geometry of the Source Reference (Image 2)."
                )
                repaired_mid = await _run_studio_gen(
                    {
                        "form_id": fid,
                        "source_path": str(hero_path),
                        "extra_ref_path": str(s_ref_path) if s_ref_path else None,
                        "view_angle": ang,
                        "model_id": fr_model,
                        "prompt": fix_prompt,
                        "style_profile_id": active_style_id,
                        "width": 1024,
                        "height": 1024,
                    }
                )
                if repaired_mid:
                    with db.db_conn() as conn:
                        rrow = conn.execute("SELECT file_path FROM character_media WHERE id = ?", (repaired_mid,)).fetchone()
                    if rrow and rrow["file_path"] and Path(rrow["file_path"]).is_file():
                        # Stage 6: Final Evaluator Pass 2
                        await _prog(f_idx, total_forms, f"Stage 6/6 ({f_idx + 1}/{total_forms}): Final evaluation for {label} ({ang})...")
                        ev2 = await eval_view(
                            candidate_path=Path(rrow["file_path"]),
                            hero_path=hero_path,
                            source_ref_path=s_ref_path,
                            character_name=cname,
                            form_name=fname,
                            form_type=ftype,
                            requested_angle=ang,
                            vision_url=vurl,
                            vision_model=vmodel,
                            pass_threshold=pass_threshold,
                        )
                        with db.db_conn() as conn:
                            conn.execute("UPDATE character_media SET quality_score = ? WHERE id = ?", (ev2["score_10"], repaired_mid))
                        if ev2["score_10"] >= ev1["score_10"]:
                            # Keep repaired view and remove inferior local attempt
                            with db.db_conn() as conn:
                                conn.execute("DELETE FROM character_media WHERE id = ?", (cand_mid,))
                            cand_path.unlink(missing_ok=True)
                            best_mid = repaired_mid
                            best_ev = ev2
                        else:
                            # Keep better original local attempt and remove worse repair
                            with db.db_conn() as conn:
                                conn.execute("DELETE FROM character_media WHERE id = ?", (repaired_mid,))
                            Path(rrow["file_path"]).unlink(missing_ok=True)

            if best_ev.get("passed"):
                summary["views_passed_after_frontier"] += 1
                form_report["views_repaired_frontier"].append({"angle": ang, "score": best_ev["score_10"]})
            else:
                # Final Escalation to Human via Director Inbox (plain-English 30-second card)
                summary["escalated_to_inbox"] += 1
                form_report["views_escalated"].append({"angle": ang, "score": best_ev["score_10"], "defect": best_ev.get("defect_summary")})
                thumbs = [
                    {"label": "Primary Hero", "url": f"/api/v1/media/character-media/{primary_hero['id']}", "kind": "image"},
                    {"label": f"Best {ang.replace('_', ' ').title()} ({best_ev['score_10']}/10)", "url": f"/api/v1/media/character-media/{best_mid}", "kind": "image"},
                ]
                if s_ref_path:
                    s_ref_obj = _pick_best_source_for_angle(src_media, ang)
                    if s_ref_obj:
                        thumbs.append({"label": "Show Source Ref", "url": f"/api/v1/media/character-media/{s_ref_obj['id']}", "kind": "image"})
                with db.db_conn() as conn:
                    escalation_engine.create_director_inbox_card(
                        conn,
                        project_id=project_id,
                        form_id=fid,
                        category="sheet_qa_escalation",
                        severity="action_needed",
                        headline=f"{label} — {ang.replace('_', ' ').title()} View Needs Review",
                        what_needed=(
                            f"Both local and Frontier attempts for the {ang.replace('_', ' ')} view scored "
                            f"{best_ev['score_10']}/10 (target {pass_threshold}/10): {best_ev.get('defect_summary') or 'visual mismatch'}."
                        ),
                        options=[
                            {"id": "accept_best_view", "label": f"Accept Best Attempt ({best_ev['score_10']}/10)", "recommended": best_ev["score_10"] >= 6.8},
                            {"id": "discard_angle", "label": "Remove This View & Retry Later in Studio", "recommended": best_ev["score_10"] < 6.8},
                        ],
                        what_happens_next="Accepting locks this angle into the character's Turnaround Sheet; removing clears it so you can tweak or crop-guide it in Character Sheet Studio.",
                        thumbs=thumbs,
                        payload={
                            "form_id": fid,
                            "media_id": best_mid,
                            "view_angle": ang,
                            "score_10": best_ev["score_10"],
                            "defect_summary": best_ev.get("defect_summary"),
                        },
                    )

        # Auto-stitch final Target Turnaround Sheet for this form
        with db.db_conn() as conn:
            stitched_id = _rebuild_target_turnaround_sheet_for_form(
                conn,
                fid,
                active_style_id,
                promote_primary=bool(force_regenerate_hero or replace_existing_views),
            )
            if stitched_id:
                summary["turnaround_sheets_stitched"] += 1

        summary["forms_processed"] += 1
        summary["per_form"].append(form_report)

    await _prog(
        total_forms,
        total_forms,
        (
            f"Cast Sheet Autopilot complete: {summary['heroes_generated_frontier'] + summary['heroes_generated_local']} hero(s), "
            f"{summary['local_views_generated']} local view(s), {summary['views_passed_local'] + summary['views_passed_after_frontier']} passed, "
            f"{summary['escalated_to_inbox']} escalated to Inbox"
        ),
    )
    return summary
