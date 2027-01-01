from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from . import characters_service, config, db, embedder, frontier, source_scout


def _sanitize_plain_english(text: str, max_len: int = 200) -> str:
    """Strip technical diffusion jargon so Director Inbox cards stay clean and human-friendly."""
    s = (text or "").strip()
    replacements = {
        "CFG": "guidance",
        "cfg": "guidance",
        "ReferenceLatent": "character reference",
        "vace_strength": "motion lock",
        "ic_lora_strength": "motion lock",
        "denoise": "restyle strength",
        "sigma": "detail pass",
        "ltx23": "video engine",
        "wan22_vace": "video engine",
        "flux2_dev": "image engine",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    s = " ".join(s.split())
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip(" ,;:-") + "."
    return s


def _sample_video_frames_bgr(video_path: Path, max_samples: int = 8) -> List[np.ndarray]:
    if not video_path or not video_path.is_file():
        return []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    frames: List[np.ndarray] = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            while len(frames) < max_samples:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                frames.append(fr)
        else:
            n = min(max_samples, total)
            idxs = [int(round(x)) for x in np.linspace(0, max(0, total - 1), n)]
            for idx in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, fr = cap.read()
                if ok and fr is not None:
                    frames.append(fr)
    finally:
        cap.release()
    return frames


def evaluate_local_shot_qa(
    conn,
    chunk_id: str,
    *,
    qa_threshold: float = 7.2,
) -> Dict[str, Any]:
    """
    Tier 1 Local Deterministic Perceptual QA (0 cloud tokens, 0 GPU VRAM):
      - Luminance / blackout collapse check
      - Sharpness & texture clarity (Laplacian + contrast)
      - Temporal exposure flicker residual vs source clip
      - Optical-flow motion warp coherence vs source clip
      - DINOv2 character identity cosine similarity vs Target Style Bank
    """
    chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
    if not chunk:
        raise KeyError(f"Chunk not found: {chunk_id}")

    cidx = int(chunk["chunk_index"])
    vid = db.row_to_dict(
        conn.execute(
            "SELECT * FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
            (chunk_id,),
        ).fetchone()
    )
    kf = db.row_to_dict(
        conn.execute(
            "SELECT * FROM keyframe_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
            (chunk_id,),
        ).fetchone()
    )
    src_clip_str = chunk.get("source_clip_av_path") or chunk.get("source_clip_raw_path") or ""
    src_clip = Path(src_clip_str) if src_clip_str else None

    # Evaluate video take if available, else evaluate stylized keyframe
    if vid and vid.get("file_path") and Path(vid["file_path"]).is_file():
        ren_path = Path(vid["file_path"])
        ren_frames = _sample_video_frames_bgr(ren_path, max_samples=8)
        src_frames = _sample_video_frames_bgr(src_clip, max_samples=len(ren_frames)) if (src_clip and src_clip.is_file()) else []
        stage_evaluated = "video"
    elif kf and kf.get("file_path") and Path(kf["file_path"]).is_file():
        ren_path = Path(kf["file_path"])
        arr = np.fromfile(str(ren_path), dtype=np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        ren_frames = [im] if im is not None else []
        src_frames = []
        stage_evaluated = "keyframe"
    else:
        return {
            "chunk_id": chunk_id,
            "chunk_index": cidx,
            "stage": "none",
            "passed": False,
            "composite_score": 0.0,
            "primary_issue": "missing_output",
            "plain_issue": f"Shot #{cidx:04d} has not been rendered yet.",
            "metrics": {},
            "recommended_local_repair": {"action": "render_keyframe_and_clip"},
        }

    if not ren_frames:
        return {
            "chunk_id": chunk_id,
            "chunk_index": cidx,
            "stage": stage_evaluated,
            "passed": False,
            "composite_score": 0.0,
            "primary_issue": "unreadable_media",
            "plain_issue": f"The rendered file for Shot #{cidx:04d} could not be read.",
            "metrics": {},
            "recommended_local_repair": {"action": "rerender_clip"},
        }

    # 1. Luminance & sharpness across rendered frames
    lumas: List[float] = []
    sharps: List[float] = []
    dark_frames = 0
    for fr in ren_frames:
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        mean_l = float(np.mean(g))
        lumas.append(mean_l)
        if mean_l < 11.0:
            dark_frames += 1
        lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
        std_c = float(np.std(g))
        s_norm = min(1.0, np.log1p(lap) / np.log1p(550.0))
        c_norm = min(1.0, std_c / 58.0)
        sharps.append(10.0 * (0.70 * s_norm + 0.30 * c_norm))

    sharp_score = float(np.mean(sharps))
    dark_ratio = dark_frames / float(max(1, len(ren_frames)))

    # Check if source was ALSO dark (intentional fade-to-black is valid!)
    src_mean_luma = 80.0
    if src_frames:
        src_mean_luma = float(np.mean([float(np.mean(cv2.cvtColor(sf, cv2.COLOR_BGR2GRAY))) for sf in src_frames]))
    unexpected_dark = dark_ratio >= 0.5 and src_mean_luma >= 22.0

    # 2. Temporal flicker score
    flicker_std = 0.0
    flicker_score = 9.0
    if len(lumas) >= 3:
        ren_jumps = np.abs(np.diff(np.asarray(lumas, dtype=np.float32)))
        if len(src_frames) == len(ren_frames):
            src_lumas = [float(np.mean(cv2.cvtColor(sf, cv2.COLOR_BGR2GRAY))) for sf in src_frames]
            src_jumps = np.abs(np.diff(np.asarray(src_lumas, dtype=np.float32)))
            excess_jumps = np.maximum(0.0, ren_jumps - src_jumps - 1.5)
            flicker_std = float(np.mean(excess_jumps))
        else:
            flicker_std = float(np.std(ren_jumps))
        flicker_score = max(2.0, min(10.0, 10.0 - flicker_std * 0.65))

    # 3. Optical-flow warp consistency against source motion
    warp_error = 0.0
    motion_score = 8.6
    if len(ren_frames) >= 3 and len(src_frames) == len(ren_frames):
        errs: List[float] = []
        for s0, s1, r0, r1 in zip(src_frames[:-1], src_frames[1:], ren_frames[:-1], ren_frames[1:]):
            sg0 = cv2.cvtColor(cv2.resize(s0, (160, 120)), cv2.COLOR_BGR2GRAY)
            sg1 = cv2.cvtColor(cv2.resize(s1, (160, 120)), cv2.COLOR_BGR2GRAY)
            rg0 = cv2.resize(r0, (160, 120)).astype(np.float32)
            rg1 = cv2.resize(r1, (160, 120)).astype(np.float32)
            flow = cv2.calcOpticalFlowFarneback(sg0, sg1, None, 0.5, 2, 13, 2, 5, 1.1, 0)
            h, w = sg0.shape
            grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            warped_r0 = cv2.remap(
                rg0,
                grid_x + flow[:, :, 0],
                grid_y + flow[:, :, 1],
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            l1 = float(np.mean(np.abs(warped_r0 - rg1))) / 255.0
            errs.append(l1)
        if errs:
            warp_error = float(np.mean(errs))
            motion_score = max(2.5, min(10.0, 10.0 - max(0.0, warp_error - 0.045) * 32.0))

    # 4. Character Identity Cosine vs attached Character Form Target Bank
    identity_cos: Optional[float] = None
    identity_score = 8.5
    sheets, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(conn, chunk_id)
    if sheets:
        mid_frame = ren_frames[len(ren_frames) // 2]
        tmp_probe = Path(config.PROJECTS_DIR) / str(chunk["project_id"]) / "qa_cache"
        tmp_probe.mkdir(parents=True, exist_ok=True)
        probe_png = tmp_probe / f"qa_probe_{chunk_id}.png"
        ok_e, buf = cv2.imencode(".png", mid_frame)
        if ok_e:
            probe_png.write_bytes(buf.tobytes())
            q_vec = embedder.compute_image_embedding(probe_png)
            probe_png.unlink(missing_ok=True)
            if q_vec:
                sims: List[float] = []
                for sh in sheets[:2]:
                    sp = Path(sh.get("file_path") or "")
                    if sp.is_file():
                        s_vec = embedder.compute_image_embedding(sp)
                        if s_vec and len(s_vec) == len(q_vec):
                            sims.append(float(embedder.cosine_similarity(q_vec, s_vec)))
                if sims:
                    identity_cos = round(max(sims), 4)
                    identity_score = max(3.5, min(10.0, 4.5 + identity_cos * 6.5))

    if unexpected_dark:
        composite = min(3.2, sharp_score * 0.4)
        primary_issue = "dark_collapse"
        plain_issue = f"Shot #{cidx:04d} rendered unusually dark or faded out compared to the original scene."
        repair = {"action": "switch_control_and_stabilize", "control_mode": "canny_depth", "stabilize_exposure": True}
    else:
        composite = round(
            0.30 * sharp_score + 0.30 * motion_score + 0.22 * flicker_score + 0.18 * identity_score,
            2,
        )
        # Identify lowest sub-metric if below threshold
        sub_ranked = sorted(
            [
                ("motion_blur", motion_score),
                ("temporal_flicker", flicker_score),
                ("soft_detail", sharp_score),
                ("identity_drift", identity_score),
            ],
            key=lambda kv: kv[1],
        )
        worst_key, worst_val = sub_ranked[0]
        if composite >= qa_threshold and worst_val >= 5.5:
            primary_issue = "clean"
            plain_issue = f"Shot #{cidx:04d} passed local quality checks ({composite:.1f}/10)."
            repair = {"action": "none"}
        elif worst_key == "temporal_flicker":
            primary_issue = "temporal_flicker"
            plain_issue = f"Lighting or background brightness pulses noticeably across Shot #{cidx:04d}."
            repair = {"action": "temporal_deflicker", "stabilize_exposure": True, "deflicker": True}
        elif worst_key == "motion_blur":
            primary_issue = "motion_blur"
            plain_issue = f"Fast movement in Shot #{cidx:04d} caused motion warping or ghosting."
            repair = {"action": "dual_anchor_depth", "control_mode": "canny_depth", "anchor_mode": "start_end"}
        elif worst_key == "identity_drift":
            primary_issue = "identity_drift"
            plain_issue = f"Character details in Shot #{cidx:04d} drifted away from the approved style sheet."
            repair = {"action": "refresh_keyframe_angle_match"}
        else:
            primary_issue = "soft_detail"
            plain_issue = f"Shot #{cidx:04d} lost fine surface sharpness during motion rendering."
            repair = {"action": "local_flow_vfx"}

    passed = bool(composite >= qa_threshold and primary_issue == "clean")
    return {
        "chunk_id": chunk_id,
        "chunk_index": cidx,
        "stage": stage_evaluated,
        "passed": passed,
        "composite_score": round(composite, 2),
        "qa_threshold": qa_threshold,
        "primary_issue": primary_issue,
        "plain_issue": plain_issue,
        "metrics": {
            "sharpness_10": round(sharp_score, 2),
            "motion_10": round(motion_score, 2),
            "flicker_10": round(flicker_score, 2),
            "identity_10": round(identity_score, 2),
            "warp_error": round(warp_error, 4),
            "flicker_std": round(flicker_std, 3),
            "identity_cosine": identity_cos,
        },
        "recommended_local_repair": repair,
    }


def create_director_inbox_card(
    conn,
    *,
    project_id: str,
    category: str,
    headline: str,
    what_needed: str,
    options: Sequence[Dict[str, Any]],
    what_happens_next: str,
    severity: str = "action_needed",
    chunk_id: Optional[str] = None,
    form_id: Optional[str] = None,
    thumbs: Optional[Sequence[Dict[str, Any]]] = None,
    payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Create (or deduplicate open card for the same chunk/form + category) a plain-English,
    jargon-free Tier-3 Human Decision Card in `director_inbox`.
    """
    series_name = characters_service.get_project_series_name(conn, project_id)
    clean_headline = _sanitize_plain_english(headline, max_len=110)
    clean_needed = _sanitize_plain_english(what_needed, max_len=220)
    clean_next = _sanitize_plain_english(what_happens_next, max_len=200)

    # Deduplicate against an already-open card on the exact same chunk_id or form_id + category
    existing = None
    if chunk_id:
        existing = conn.execute(
            "SELECT id FROM director_inbox WHERE project_id = ? AND chunk_id = ? AND category = ? AND status = 'open' LIMIT 1",
            (project_id, chunk_id, category),
        ).fetchone()
    elif form_id:
        existing = conn.execute(
            "SELECT id FROM director_inbox WHERE project_id = ? AND form_id = ? AND category = ? AND status = 'open' LIMIT 1",
            (project_id, form_id, category),
        ).fetchone()

    now = db.utc_now()
    if existing:
        item_id = existing["id"]
        conn.execute(
            """
            UPDATE director_inbox
            SET headline = ?, what_needed = ?, what_happens_next = ?, severity = ?,
                thumbs_json = ?, options_json = ?, payload_json = ?
            WHERE id = ?
            """,
            (
                clean_headline,
                clean_needed,
                clean_next,
                severity,
                json.dumps(list(thumbs or [])),
                json.dumps(list(options)),
                json.dumps(payload or {}),
                item_id,
            ),
        )
    else:
        item_id = db.new_id("inb")
        conn.execute(
            """
            INSERT INTO director_inbox (
                id, project_id, series_name, chunk_id, form_id, category, severity, status,
                headline, what_needed, what_happens_next, thumbs_json, options_json, payload_json,
                resolution_note, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?, ?, ?, ?, '', ?)
            """,
            (
                item_id,
                project_id,
                series_name,
                chunk_id,
                form_id,
                category,
                severity,
                clean_headline,
                clean_needed,
                clean_next,
                json.dumps(list(thumbs or [])),
                json.dumps(list(options)),
                json.dumps(payload or {}),
                now,
            ),
        )

    row = conn.execute("SELECT * FROM director_inbox WHERE id = ?", (item_id,)).fetchone()
    return _hydrate_inbox_row(dict(row))


def _hydrate_inbox_row(row: Dict[str, Any]) -> Dict[str, Any]:
    d = dict(row)
    d["thumbs"] = db.parse_json_col(d.pop("thumbs_json", "[]"), [])
    d["options"] = db.parse_json_col(d.pop("options_json", "[]"), [])
    d["payload"] = db.parse_json_col(d.pop("payload_json", "{}"), {})
    return d


def list_director_inbox(
    conn,
    project_id: str,
    *,
    include_series_pool: bool = True,
    status_filter: str = "open",
) -> Dict[str, Any]:
    series_name = characters_service.get_project_series_name(conn, project_id)
    params: List[Any] = []
    if include_series_pool and series_name != "Default Series":
        where = "lower(series_name) = lower(?)"
        params.append(series_name)
    else:
        where = "project_id = ?"
        params.append(project_id)

    if status_filter in ("open", "resolved", "dismissed"):
        where += " AND status = ?"
        params.append(status_filter)

    rows = conn.execute(
        f"""
        SELECT * FROM director_inbox
        WHERE {where}
        ORDER BY CASE severity WHEN 'action_needed' THEN 0 ELSE 1 END, created_at DESC
        LIMIT 100
        """,
        params,
    ).fetchall()
    items = [_hydrate_inbox_row(dict(r)) for r in rows]

    counts = conn.execute(
        f"""
        SELECT
            COALESCE(SUM(CASE WHEN status = 'open' AND severity = 'action_needed' THEN 1 ELSE 0 END), 0) AS action_needed_count,
            COALESCE(SUM(CASE WHEN status = 'open' AND severity != 'action_needed' THEN 1 ELSE 0 END), 0) AS fyi_count,
            COALESCE(SUM(CASE WHEN status = 'open' THEN 1 ELSE 0 END), 0) AS open_total,
            COALESCE(SUM(CASE WHEN status = 'resolved' THEN 1 ELSE 0 END), 0) AS resolved_total
        FROM director_inbox
        WHERE {"lower(series_name) = lower(?)" if (include_series_pool and series_name != "Default Series") else "project_id = ?"}
        """,
        [series_name if (include_series_pool and series_name != "Default Series") else project_id],
    ).fetchone()

    return {
        "series_name": series_name,
        "items": items,
        "counts": dict(counts) if counts else {"action_needed_count": 0, "fyi_count": 0, "open_total": 0, "resolved_total": 0},
    }


def create_shot_review_decision_card(
    conn,
    project_id: str,
    chunk_id: str,
    qa_report: Dict[str, Any],
    *,
    frontier_attempted: bool = False,
) -> Dict[str, Any]:
    """Build a crisp 30-second plain-English Shot Decision Card when local + optional Frontier retries still need a Director call."""
    chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
    if not chunk:
        raise KeyError(f"Chunk not found: {chunk_id}")
    cidx = int(chunk["chunk_index"])
    vid = conn.execute(
        "SELECT id FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
        (chunk_id,),
    ).fetchone()
    kf = conn.execute(
        "SELECT id FROM keyframe_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
        (chunk_id,),
    ).fetchone()

    thumbs: List[Dict[str, Any]] = [
        {"label": f"Original #{cidx:04d}", "url": f"/api/v1/media/chunks/{chunk_id}/source-keyframe", "kind": "image"},
    ]
    if kf:
        thumbs.append(
            {"label": "Current Styled Frame", "url": f"/api/v1/media/keyframe-takes/{kf['id']}", "kind": "image"}
        )
    if vid:
        thumbs.append(
            {"label": "Best Rendered Clip", "url": f"/api/v1/media/video-takes/{vid['id']}", "kind": "video"}
        )

    plain_issue = qa_report.get("plain_issue") or f"Shot #{cidx:04d} has minor visual artifacts that need a quick director call."
    if frontier_attempted:
        what_needed = f"{plain_issue} Automatic local and rescue passes finished — pick how you want to lock this shot."
    else:
        what_needed = f"{plain_issue} Choose whether to keep this take or run a stabilized pass."

    options = [
        {"id": "accept_best_take", "label": "Keep Best Take (Looks Good Enough)", "recommended": True},
        {"id": "rerender_local_flow", "label": "Re-Render With Stabilized Local Flow-VFX", "recommended": False},
        {"id": "rescue_frontier_kf", "label": "Rescue Keyframe With Frontier & Re-Render", "recommended": False},
        {"id": "flag_manual", "label": "Flag Shot for Final Edit Review", "recommended": False},
    ]
    return create_director_inbox_card(
        conn,
        project_id=project_id,
        chunk_id=chunk_id,
        category="shot_review",
        severity="action_needed",
        headline=f"Shot #{cidx:04d} Needs a Quick Visual Call",
        what_needed=what_needed,
        options=options,
        what_happens_next=f"Your choice locks Shot #{cidx:04d} and lets Scene {int(chunk['scene_index'])} finish assembling.",
        thumbs=thumbs,
        payload={"qa_report": qa_report, "chunk_index": cidx, "scene_index": int(chunk["scene_index"])},
    )


async def run_three_tier_shot_escalation(
    project_id: str,
    chunk_id: str,
    *,
    qa_threshold: float = 7.2,
    allow_frontier_rescue: bool = True,
    job_manager: Any = None,
) -> Dict[str, Any]:
    """
    Execute the 3-Tier Escalation Ladder on a rendered shot:
      - Tier 1: Deterministic Local QA. If clean -> Done (`tier_resolved = 1`).
                If first failure -> returns/queues bounded local self-repair (`tier_resolved = 1`, `action = 'local_retry'`).
      - Tier 2: Minimal Frontier Keyframe Rescue (only if Tier 1 already retried & Frontier allowed within budget).
      - Tier 3: Plain-English Director Inbox Decision Card if Tier 2 is unavailable/budget-capped or still below threshold.
    """
    with db.db_conn() as conn:
        qa = evaluate_local_shot_qa(conn, chunk_id, qa_threshold=qa_threshold)
        chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
        if not chunk:
            raise KeyError(f"Chunk not found: {chunk_id}")
        vid_count_row = conn.execute(
            "SELECT COUNT(*) AS n FROM video_takes WHERE chunk_id = ?",
            (chunk_id,),
        ).fetchone()
        attempts_so_far = int(vid_count_row["n"] or 0)

    if qa["passed"]:
        return {"tier": 1, "status": "passed_local_qa", "qa": qa, "inbox_card": None}

    cidx = int(chunk["chunk_index"])
    c_params = db.parse_json_col(chunk.get("params_json"), {})
    esc_state = dict(c_params.get("escalation_state") or {})

    # Tier 1 Bounded Local Self-Repair (at most 1 local repair per chunk)
    if not esc_state.get("tier1_retried") and attempts_so_far <= 1:
        repair = qa.get("recommended_local_repair") or {}
        vid_p = dict(c_params.get("video") or {})
        if repair.get("stabilize_exposure"):
            vid_p["stabilize_exposure"] = True
        if repair.get("deflicker"):
            vid_p["deflicker"] = True
        if repair.get("anchor_mode"):
            vid_p["anchor_mode"] = repair["anchor_mode"]
        c_params["video"] = vid_p
        esc_state["tier1_retried"] = True
        esc_state["tier1_issue"] = qa["primary_issue"]
        c_params["escalation_state"] = esc_state

        new_ctrl = repair.get("control_mode")
        with db.db_conn() as conn:
            conn.execute(
                "UPDATE chunks SET params_json = ?, control_mode = COALESCE(?, control_mode) WHERE id = ?",
                (json.dumps(c_params), new_ctrl, chunk_id),
            )

        queued_job = None
        if job_manager is not None:
            if repair.get("action") == "local_flow_vfx":
                queued_job = await job_manager.enqueue_job(
                    project_id=project_id,
                    job_type="local_vfx",
                    chunk_id=chunk_id,
                    chunk_index=cidx,
                    stage_label=f"Tier-1 Local Repair #{cidx:04d} (Stabilized Flow-VFX)",
                    payload={"model_id": "flux2_dev", "max_keys": 3, "reuse_active_keyframe": True},
                )
            else:
                queued_job = await job_manager.enqueue_job(
                    project_id=project_id,
                    job_type="video",
                    chunk_id=chunk_id,
                    chunk_index=cidx,
                    stage_label=f"Tier-1 Local Repair #{cidx:04d} ({qa['primary_issue']})",
                    payload={"params_override": vid_p},
                )
        return {
            "tier": 1,
            "status": "tier1_local_repair_scheduled",
            "repair": repair,
            "job": queued_job,
            "qa": qa,
            "inbox_card": None,
        }

    # Tier 2 Minimal Frontier Unblock (if allowed & not yet tried on this chunk)
    frontier_cap = frontier.resolve_capability_provider("image_edit")
    f_cfg = frontier.get_frontier_settings()
    can_auto_frontier = bool(
        allow_frontier_rescue
        and not esc_state.get("tier2_retried")
        and frontier_cap.get("available")
        and not f_cfg.get("strict_local_only")
        and (
            frontier_cap.get("transport") != "api_key"
            or bool((f_cfg.get("guardrails") or {}).get("allow_api_in_automation", False))
        )
    )
    if can_auto_frontier:
        usage = frontier.get_frontier_usage_summary(limit_recent=1)
        if not usage.get("cap_reached"):
            esc_state["tier2_retried"] = True
            c_params["escalation_state"] = esc_state
            with db.db_conn() as conn:
                conn.execute("UPDATE chunks SET params_json = ? WHERE id = ?", (json.dumps(c_params), chunk_id))

            kf_job = None
            vid_job = None
            if job_manager is not None:
                kf_job = await job_manager.enqueue_job(
                    project_id=project_id,
                    job_type="keyframe",
                    model_id="frontier_nano_banana",
                    chunk_id=chunk_id,
                    chunk_index=cidx,
                    stage_label=f"Tier-2 Frontier Rescue KF #{cidx:04d}",
                    payload={"model_id": "frontier_nano_banana", "ignore_direct_override": True},
                )
                vid_job = await job_manager.enqueue_job(
                    project_id=project_id,
                    job_type="video",
                    chunk_id=chunk_id,
                    chunk_index=cidx,
                    stage_label=f"Tier-2 Re-Render Clip #{cidx:04d} (from Frontier KF)",
                    payload={"depends_on_job_id": kf_job["id"]},
                )
            return {
                "tier": 2,
                "status": "tier2_frontier_rescue_scheduled",
                "keyframe_job": kf_job,
                "video_job": vid_job,
                "qa": qa,
                "inbox_card": None,
            }

    # Tier 3: Escalate cleanly to Human Director Inbox with a 1-sentence Decision Card
    with db.db_conn() as conn:
        card = create_shot_review_decision_card(
            conn,
            project_id,
            chunk_id,
            qa,
            frontier_attempted=bool(esc_state.get("tier2_retried")),
        )
    return {
        "tier": 3,
        "status": "escalated_to_director_inbox",
        "qa": qa,
        "inbox_card": card,
    }


async def resolve_director_inbox_card(
    item_id: str,
    *,
    option_id: str,
    custom_name: Optional[str] = None,
    target_form_id: Optional[str] = None,
    note: str = "",
    job_manager: Any = None,
) -> Dict[str, Any]:
    """
    Execute a Director's 1-click choice on an Inbox Decision Card and feed the result
    back into the Series Vault / Job Queue automatically.
    """
    with db.db_conn() as conn:
        row = conn.execute("SELECT * FROM director_inbox WHERE id = ?", (item_id,)).fetchone()
        if not row:
            raise KeyError(f"Director Inbox item not found: {item_id}")
        item = _hydrate_inbox_row(dict(row))

    project_id = item["project_id"]
    chunk_id = item.get("chunk_id")
    form_id = item.get("form_id")
    payload = item.get("payload") or {}
    queued_jobs: List[Dict[str, Any]] = []
    action_summary = ""

    # A. Shot Review Card Options
    if option_id == "accept_best_take" and chunk_id:
        with db.db_conn() as conn:
            conn.execute(
                "UPDATE video_takes SET is_favorite = 1 WHERE chunk_id = ? AND is_active = 1",
                (chunk_id,),
            )
        action_summary = "Locked current best take as approved."

    elif option_id == "rerender_local_flow" and chunk_id:
        cidx = int(payload.get("chunk_index") or 0)
        if job_manager is not None:
            j = await job_manager.enqueue_job(
                project_id=project_id,
                job_type="local_vfx",
                chunk_id=chunk_id,
                chunk_index=cidx,
                stage_label=f"Director Inbox: Stabilized Flow-VFX #{cidx:04d}",
                payload={"model_id": "flux2_dev", "max_keys": 3, "reuse_active_keyframe": True},
            )
            queued_jobs.append(j)
        action_summary = f"Queued stabilized Local Flow-VFX render for Shot #{cidx:04d}."

    elif option_id == "rescue_frontier_kf" and chunk_id:
        cidx = int(payload.get("chunk_index") or 0)
        if job_manager is not None:
            kj = await job_manager.enqueue_job(
                project_id=project_id,
                job_type="keyframe",
                model_id="frontier_nano_banana",
                chunk_id=chunk_id,
                chunk_index=cidx,
                stage_label=f"Director Inbox: Frontier KF Rescue #{cidx:04d}",
                payload={"model_id": "frontier_nano_banana", "ignore_direct_override": True},
            )
            vj = await job_manager.enqueue_job(
                project_id=project_id,
                job_type="video",
                chunk_id=chunk_id,
                chunk_index=cidx,
                stage_label=f"Director Inbox: Re-Render Clip #{cidx:04d}",
                payload={"depends_on_job_id": kj["id"]},
            )
            queued_jobs.extend([kj, vj])
        action_summary = f"Queued Frontier Keyframe Rescue + Clip Re-Render for Shot #{cidx:04d}."

    elif option_id == "flag_manual" and chunk_id:
        with db.db_conn() as conn:
            conn.execute(
                "UPDATE chunks SET policy_reason = 'Flagged for manual review in final cut' WHERE id = ?",
                (chunk_id,),
            )
        action_summary = "Flagged shot for manual check during final edit."

    # B. New / Ambiguous Character Discovery Card Options
    elif option_id == "create_character":
        sighting_ids: List[str] = list(payload.get("sighting_ids") or [])
        suggested_char = (custom_name or payload.get("suggested_character_name") or "New Character").strip()
        suggested_form = (payload.get("suggested_form_name") or "Default Mode").strip()
        suggested_ftype = (payload.get("suggested_form_type") or "primary").strip()
        ecat = (payload.get("entity_category") or "character").strip()
        if "—" in suggested_char:
            parts = [p.strip() for p in suggested_char.split("—", 1)]
            suggested_char, suggested_form = parts[0], parts[1] or suggested_form

        now = db.utc_now()
        with db.db_conn() as conn:
            series_name = characters_service.get_project_series_name(conn, project_id)
            crow = conn.execute(
                "SELECT id FROM characters WHERE lower(series_name) = lower(?) AND lower(name) = lower(?)",
                (series_name, suggested_char),
            ).fetchone()
            if crow:
                cid_char = crow["id"]
            else:
                cid_char = db.new_id("chr")
                conn.execute(
                    "INSERT INTO characters (id, series_name, entity_category, name, faction, notes, created_at, updated_at) VALUES (?, ?, ?, ?, '', 'Confirmed via Director Inbox', ?, ?)",
                    (cid_char, series_name, ecat, suggested_char, now, now),
                )
            frow = conn.execute(
                "SELECT id FROM character_forms WHERE character_id = ? AND lower(name) = lower(?)",
                (cid_char, suggested_form),
            ).fetchone()
            if frow:
                new_fid = frow["id"]
            else:
                new_fid = db.new_id("frm")
                desc = str(payload.get("visual_summary") or f"{suggested_char} ({suggested_form})")
                conn.execute(
                    """
                    INSERT INTO character_forms (
                        id, character_id, name, form_type, source_description, target_description, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (new_fid, cid_char, suggested_form, suggested_ftype, desc, desc, now, now),
                )
            conn.execute("INSERT INTO project_cast (project_id, form_id) VALUES (?, ?) ON CONFLICT DO NOTHING", (project_id, new_fid))

            if sighting_ids:
                ph = ",".join("?" for _ in sighting_ids)
                s_rows = conn.execute(
                    f"SELECT * FROM character_sightings WHERE id IN ({ph})",
                    sighting_ids,
                ).fetchall()
                dst_dir = source_scout._char_storage_dir(series_name, new_fid) / "source"
                for idx_s, sr in enumerate(s_rows):
                    conn.execute(
                        "UPDATE character_sightings SET triage_status = 'confirmed', resolved_form_id = ? WHERE id = ?",
                        (new_fid, sr["id"]),
                    )
                    # Link chunk
                    cur_f = [
                        r["form_id"]
                        for r in conn.execute(
                            "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                            (sr["chunk_id"],),
                        ).fetchall()
                    ]
                    if new_fid not in cur_f and len(cur_f) < 3:
                        conn.execute(
                            "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                            (sr["chunk_id"], new_fid, len(cur_f) + 1),
                        )
                    cp = Path(sr["crop_path"] or "")
                    if idx_s < 4 and cp.is_file():
                        import shutil

                        mid = db.new_id("cmed")
                        ang = (sr["suggested_angle"] or "three_quarter")
                        out_crop = dst_dir / f"{mid}_{ang}.png"
                        shutil.copy2(cp, out_crop)
                        conn.execute(
                            """
                            INSERT INTO character_media (
                                id, form_id, bank, view_angle, file_path, is_primary, is_sheet,
                                origin, source_chunk_id, embedding_json, created_at
                            ) VALUES (?, ?, 'source', ?, ?, ?, 0, 'director_inbox', ?, ?, ?)
                            """,
                            (mid, new_fid, ang, str(out_crop), 1 if idx_s == 0 else 0, sr["chunk_id"], sr["embedding_json"], now),
                        )
            form_id = new_fid
        action_summary = f"Created {suggested_char} — {suggested_form} and linked {len(sighting_ids)} shot(s)."

    elif option_id == "merge_existing":
        eff_fid = target_form_id or payload.get("fallback_form_id") or form_id
        sighting_ids = list(payload.get("sighting_ids") or [])
        if not eff_fid:
            raise ValueError("Pick an existing Character Form to match into.")
        with db.db_conn() as conn:
            conn.execute("INSERT INTO project_cast (project_id, form_id) VALUES (?, ?) ON CONFLICT DO NOTHING", (project_id, eff_fid))
            if sighting_ids:
                ph = ",".join("?" for _ in sighting_ids)
                s_rows = conn.execute(f"SELECT id, chunk_id FROM character_sightings WHERE id IN ({ph})", sighting_ids).fetchall()
                for sr in s_rows:
                    conn.execute(
                        "UPDATE character_sightings SET triage_status = 'confirmed', resolved_form_id = ? WHERE id = ?",
                        (eff_fid, sr["id"]),
                    )
                    cur_f = [
                        r["form_id"]
                        for r in conn.execute(
                            "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                            (sr["chunk_id"],),
                        ).fetchall()
                    ]
                    if eff_fid not in cur_f and len(cur_f) < 3:
                        conn.execute(
                            "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                            (sr["chunk_id"], eff_fid, len(cur_f) + 1),
                        )
        form_id = eff_fid
        action_summary = f"Matched {len(sighting_ids)} sighting(s) into existing form."

    elif option_id == "ignore_background":
        sighting_ids = list(payload.get("sighting_ids") or [])
        with db.db_conn() as conn:
            if sighting_ids:
                ph = ",".join("?" for _ in sighting_ids)
                conn.execute(
                    f"UPDATE character_sightings SET triage_status = 'ignored' WHERE id IN ({ph})",
                    sighting_ids,
                )
        action_summary = "Marked cluster as background / ignored."

    elif option_id == "accept_best_view":
        mid = payload.get("media_id")
        if mid:
            with db.db_conn() as conn:
                conn.execute("UPDATE character_media SET origin = 'user_accepted' WHERE id = ?", (mid,))
        action_summary = f"Accepted best generated {payload.get('view_angle') or 'angle'} view into Target Bank."

    elif option_id == "discard_angle":
        mid = payload.get("media_id")
        if mid:
            with db.db_conn() as conn:
                row_m = conn.execute("SELECT file_path FROM character_media WHERE id = ?", (mid,)).fetchone()
                conn.execute("DELETE FROM character_media WHERE id = ?", (mid,))
            if row_m and row_m["file_path"]:
                Path(row_m["file_path"]).unlink(missing_ok=True)
        action_summary = f"Removed failed {payload.get('view_angle') or 'angle'} view so you can refine it in Character Sheet Studio."

    else:
        action_summary = note.strip() or f"Resolved ({option_id})."

    now = db.utc_now()
    with db.db_conn() as conn:
        conn.execute(
            """
            UPDATE director_inbox
            SET status = 'resolved', selected_option_id = ?, form_id = COALESCE(?, form_id),
                resolution_note = ?, resolved_at = ?
            WHERE id = ?
            """,
            (option_id, form_id, (note.strip() or action_summary)[:240], now, item_id),
        )
        updated = _hydrate_inbox_row(
            dict(conn.execute("SELECT * FROM director_inbox WHERE id = ?", (item_id,)).fetchone())
        )

    return {
        "item": updated,
        "action_summary": action_summary,
        "queued_jobs": queued_jobs,
    }
