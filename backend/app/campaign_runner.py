"""Server-side Overnight / Autonomous Director Campaign Runner (`director_campaigns`).

Runs inside `videepo-worker` (survives browser close and K3s pod restarts) using Postgres
state persistence. Enforces strict guardrails in code:
  - Hard deadline cutoff (`deadline_at - queue_cutoff_minutes`)
  - Frontier call cap (`frontier_call_cap`)
  - Autonomous structural edits (`split_chunk` / `shift_chunk_boundary`) ONLY on `high`
    cut-detector confidence (`MAD >= threshold`, `archive_rendered_takes=True`, zero active jobs)
  - Dojo A/B auto-graduation ONLY when `winner_frontier_score >= 7.5` AND `margin >= +0.5`
  - Safety refusal hold (never auto-retries `safety_refusal`)
  - Protected takes (`external_*`, `derived_slice`, `astra_vfx`, and `direct_override` unless explicitly targeted)
  - Max 1 QA repair retry per chunk
  - Zero shell/code/Git/K3s/external-download surface
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from . import (
    campaign_qa,
    chunk_coalesce,
    chunk_split,
    cut_detector,
    db,
    dojo_engine,
    episode_audit,
    lora_registry,
)
from .models import ChunkUpdateRequest
from .routes.chunks import _apply_chunk_patch

DEFAULT_CAMPAIGN_CONFIG: Dict[str, Any] = {
    "max_duration_minutes": 300,
    "queue_cutoff_minutes": 15,
    "qa_mode": "hybrid",  # hybrid | local_only | frontier_only
    "frontier_call_cap": 25,
    "frontier_calls_used": 0,
    "allow_autonomous_structural_edits": True,
    "dojo_min_frontier_score": 7.5,
    "dojo_min_margin": 0.5,
    "protect_direct_overrides": True,
    "max_retries_per_chunk": 1,
    "wave_a_batch_size": 15,
    "wave_b_batch_size": 6,
    "qa_sample_per_batch": 3,
    "default_video_model": "minimax_h3",
    "default_keyframe_model": "frontier_nano_banana",
    "auto_route_quality_lora": True,
    "active_turbo_lora": "lightx2v_silver_8s",
}


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def log_campaign_event(
    conn,
    campaign_id: str,
    stage_key: str,
    message: str,
    *,
    level: str = "info",
    chunk_id: Optional[str] = None,
    artifact_path: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    eid = db.new_id("cev")
    now = db.utc_now()
    conn.execute(
        """
        INSERT INTO director_campaign_events (
            id, campaign_id, stage_key, level, message, chunk_id, artifact_path, metadata_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (eid, campaign_id, stage_key, level, message[:600], chunk_id, artifact_path, json.dumps(metadata or {}), now),
    )
    return {
        "id": eid,
        "campaign_id": campaign_id,
        "stage_key": stage_key,
        "level": level,
        "message": message[:600],
        "chunk_id": chunk_id,
        "artifact_path": artifact_path,
        "metadata": metadata or {},
        "created_at": now,
    }


def serialize_campaign(row: Dict[str, Any]) -> Dict[str, Any]:
    d = dict(row)
    d["config"] = db.parse_json_col(d.pop("config_json", "{}"), {})
    d["stages"] = db.parse_json_col(d.pop("stages_json", "[]"), [])
    d["baseline_snapshot"] = db.parse_json_col(d.pop("baseline_snapshot_json", "{}"), {})
    d["report"] = db.parse_json_col(d.pop("report_json", "{}"), {})
    return d


def create_campaign(
    conn,
    *,
    project_id: str,
    title: str,
    brief_text: str,
    stages: List[Dict[str, Any]],
    config_overrides: Optional[Dict[str, Any]] = None,
    chat_message_id: Optional[str] = None,
    created_by_user_id: str = "",
) -> Dict[str, Any]:
    cid = db.new_id("camp")
    now = db.utc_now()
    cfg = {**DEFAULT_CAMPAIGN_CONFIG, **(config_overrides or {})}
    cfg["max_duration_minutes"] = max(15, min(720, int(cfg.get("max_duration_minutes") or 300)))
    cfg["queue_cutoff_minutes"] = max(5, min(60, int(cfg.get("queue_cutoff_minutes") or 15)))
    cfg["frontier_call_cap"] = max(0, min(200, int(cfg.get("frontier_call_cap") or 25)))
    cfg["frontier_calls_used"] = 0
    cfg["active_turbo_lora"] = lora_registry.resolve_turbo_lora_spec(cfg.get("active_turbo_lora"))["id"]

    norm_stages: List[Dict[str, Any]] = []
    for idx, st in enumerate(stages):
        norm_stages.append(
            {
                "key": str(st.get("key") or f"stage_{idx + 1}"),
                "type": str(st.get("type") or "wave_a_unrendered"),
                "title": str(st.get("title") or st.get("type") or f"Stage {idx + 1}"),
                "status": "pending",
                "params": dict(st.get("params") or {}),
                "state": {},
            }
        )

    baseline = episode_audit.audit_episode_quality(conn, project_id, max_candidates=20)
    conn.execute(
        """
        INSERT INTO director_campaigns (
            id, project_id, chat_message_id, created_by_user_id, title, brief_text,
            status, config_json, stages_json, baseline_snapshot_json, report_json,
            created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, 'planned', ?, ?, ?, '{}', ?, ?)
        """,
        (
            cid,
            project_id,
            chat_message_id,
            created_by_user_id,
            title.strip()[:140],
            brief_text.strip()[:4000],
            json.dumps(cfg),
            json.dumps(norm_stages),
            json.dumps(baseline["summary"]),
            now,
            now,
        ),
    )
    log_campaign_event(conn, cid, "plan", f"Campaign planned: {title.strip()[:120]} ({len(norm_stages)} stage(s), {cfg['max_duration_minutes']}m budget).")
    row = dict(conn.execute("SELECT * FROM director_campaigns WHERE id = ?", (cid,)).fetchone())
    return serialize_campaign(row)


def start_campaign(conn, campaign_id: str, config_patch: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    row = conn.execute("SELECT * FROM director_campaigns WHERE id = ?", (campaign_id,)).fetchone()
    if not row:
        raise KeyError("Campaign not found")
    camp = serialize_campaign(dict(row))
    if camp["status"] not in ("planned", "paused"):
        raise ValueError(f"Campaign cannot be started from status '{camp['status']}'")
    # Prevent two overlapping running campaigns on the same project
    other = conn.execute(
        "SELECT id FROM director_campaigns WHERE project_id = ? AND id != ? AND status IN ('running', 'stopping') LIMIT 1",
        (camp["project_id"], campaign_id),
    ).fetchone()
    if other:
        raise ValueError(f"Another campaign ({other['id']}) is already running on this project.")

    cfg = {**camp["config"], **(config_patch or {})}
    now_dt = _now_utc()
    now = now_dt.isoformat()
    started_at = camp.get("started_at") or now
    deadline_at = camp.get("deadline_at") or (now_dt + timedelta(minutes=int(cfg.get("max_duration_minutes") or 300))).isoformat()

    conn.execute(
        """
        UPDATE director_campaigns
        SET status = 'running', config_json = ?, started_at = ?, deadline_at = ?, updated_at = ?
        WHERE id = ?
        """,
        (json.dumps(cfg), started_at, deadline_at, now, campaign_id),
    )
    log_campaign_event(conn, campaign_id, "lifecycle", f"Campaign started (deadline {deadline_at}, QA={cfg.get('qa_mode')}, Frontier cap={cfg.get('frontier_call_cap')}).")
    return serialize_campaign(dict(conn.execute("SELECT * FROM director_campaigns WHERE id = ?", (campaign_id,)).fetchone()))


def _update_campaign_fields(conn, campaign_id: str, *, status: Optional[str] = None, cfg: Optional[Dict[str, Any]] = None, stages: Optional[List[Dict[str, Any]]] = None, report: Optional[Dict[str, Any]] = None, finished_at: Optional[str] = None) -> None:
    sets = ["updated_at = ?"]
    vals: List[Any] = [db.utc_now()]
    if status is not None:
        sets.append("status = ?")
        vals.append(status)
    if cfg is not None:
        sets.append("config_json = ?")
        vals.append(json.dumps(cfg))
    if stages is not None:
        sets.append("stages_json = ?")
        vals.append(json.dumps(stages))
    if report is not None:
        sets.append("report_json = ?")
        vals.append(json.dumps(report))
    if finished_at is not None:
        sets.append("finished_at = ?")
        vals.append(finished_at)
    vals.append(campaign_id)
    conn.execute(f"UPDATE director_campaigns SET {', '.join(sets)} WHERE id = ?", vals)


def _batch_job_counts(conn, batch_id: str) -> Dict[str, int]:
    rows = conn.execute("SELECT status, COUNT(*) AS cnt FROM jobs WHERE batch_id = ? GROUP BY status", (batch_id,)).fetchall()
    return {str(r["status"]): int(r["cnt"]) for r in rows}


def _is_batch_done(conn, batch_id: str) -> bool:
    counts = _batch_job_counts(conn, batch_id)
    return (counts.get("queued", 0) + counts.get("running", 0)) == 0


def _collect_safety_refusals(conn, batch_id: str) -> List[Dict[str, Any]]:
    rows = conn.execute(
        "SELECT chunk_id, chunk_index, job_type, error_message FROM jobs WHERE batch_id = ? AND status = 'failed'",
        (batch_id,),
    ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        err = str(r["error_message"] or "")
        if "safety_refusal" in err.lower():
            out.append({"chunk_id": r["chunk_id"], "chunk_index": r["chunk_index"], "job_type": r["job_type"], "reason": "Frontier safety_refusal (held without retry)"})
    return out


def _past_queue_cutoff(camp: Dict[str, Any]) -> bool:
    dl = _parse_iso(camp.get("deadline_at"))
    if not dl:
        return False
    cutoff_min = int((camp.get("config") or {}).get("queue_cutoff_minutes") or 15)
    return _now_utc() >= (dl - timedelta(minutes=cutoff_min))


async def _run_batch_qa_and_repairs(
    jm: Any,
    campaign_id: str,
    project_id: str,
    stage: Dict[str, Any],
    cfg: Dict[str, Any],
    batch_id: str,
    rep_report: Dict[str, Any],
) -> Optional[str]:
    """Run Hybrid Visual QA on completed renders in `batch_id`; return optional repair batch_id."""
    qa_mode = str(cfg.get("qa_mode") or "hybrid")
    max_retries = int(cfg.get("max_retries_per_chunk") or 1)
    sample_cap = int(cfg.get("qa_sample_per_batch") or 3)
    retried_set: set[str] = set(rep_report.get("retried_chunk_ids") or [])

    with db.db_conn() as conn:
        done_rows = conn.execute(
            "SELECT DISTINCT chunk_id, chunk_index FROM jobs WHERE batch_id = ? AND job_type = 'video' AND status = 'completed' AND chunk_id IS NOT NULL ORDER BY chunk_index ASC",
            (batch_id,),
        ).fetchall()
        refusals = _collect_safety_refusals(conn, batch_id)
        for rf in refusals:
            rep_report.setdefault("flagged_items", []).append(rf)
            log_campaign_event(conn, campaign_id, stage["key"], f"Held chunk #{rf['chunk_index']:04d} ({rf['reason']}).", level="warning", chunk_id=rf["chunk_id"])

    if not done_rows:
        return None

    # Sample evenly across batch (or all if small)
    targets = [dict(r) for r in done_rows]
    if len(targets) > sample_cap:
        step = max(1, len(targets) // sample_cap)
        targets = targets[::step][:sample_cap]

    repair_specs: List[Dict[str, Any]] = []
    for t in targets:
        cid = str(t["chunk_id"])
        cidx = int(t["chunk_index"])
        remaining_fr = max(0, int(cfg.get("frontier_call_cap") or 25) - int(cfg.get("frontier_calls_used") or 0))
        qa_res = await campaign_qa.evaluate_chunk_render_hybrid(
            project_id=project_id,
            chunk_id=cid,
            qa_mode=qa_mode,
            frontier_calls_remaining=remaining_fr,
        )
        cfg["frontier_calls_used"] = int(cfg.get("frontier_calls_used") or 0) + int(qa_res.get("frontier_calls_used") or 0)
        if qa_res.get("strip_path"):
            rep_report.setdefault("verified_strips", []).append(
                {"chunk_id": cid, "chunk_index": cidx, "strip_path": qa_res["strip_path"], "verdict": qa_res["verdict"], "frontier_score": qa_res.get("frontier_score")}
            )
        with db.db_conn() as conn:
            log_campaign_event(
                conn,
                campaign_id,
                stage["key"],
                f"QA #{cidx:04d}: {qa_res['verdict']} — {qa_res['summary']}",
                level="warning" if qa_res.get("defect_confirmed") else "info",
                chunk_id=cid,
                artifact_path=qa_res.get("strip_path"),
                metadata={"frontier_score": qa_res.get("frontier_score"), "fix_action": qa_res.get("fix_action")},
            )

        if qa_res.get("defect_confirmed") and cid not in retried_set and max_retries > 0:
            repair_specs.append({"chunk_id": cid, "chunk_index": cidx, "fix_action": qa_res.get("fix_action"), "repair_patch": qa_res.get("repair_patch") or {}})
        elif qa_res.get("verdict") in ("flagged", "defect"):
            rep_report.setdefault("flagged_items", []).append(
                {"chunk_id": cid, "chunk_index": cidx, "reason": qa_res.get("summary") or "Flagged by Hybrid QA"}
            )

    if not repair_specs:
        return None

    repair_batch_id = db.new_id("batch")
    turbo_spec = lora_registry.resolve_turbo_lora_spec(cfg.get("active_turbo_lora"))
    with db.db_conn() as conn:
        for sp in repair_specs:
            cid = sp["chunk_id"]
            cidx = sp["chunk_index"]
            retried_set.add(cid)
            rpatch = sp["repair_patch"]
            chunk_patch: Dict[str, Any] = {"video_model_override": "minimax_h3"}
            if rpatch.get("style_prompt_override"):
                chunk_patch["style_prompt_override"] = rpatch["style_prompt_override"]
            if rpatch.get("video_prompt_override"):
                chunk_patch["video_prompt_override"] = rpatch["video_prompt_override"]
            vid_params = {
                "h3_mode": "ffp",
                "turbo_lora": turbo_spec["id"],
                "steps": turbo_spec["steps"],
                "shift_video": turbo_spec["shift_video"],
                "quality_lora": rpatch.get("quality_lora") or "none",
                "quality_lora_strength": 0.40 if rpatch.get("quality_lora") == "motion_combat" else 0.45,
                "use_char_sheets": True,
                "megapixels": 0.65,
                "seed": 5000 + cidx,
            }
            chunk_patch["params"] = {"video": vid_params}
            _apply_chunk_patch(conn, cid, ChunkUpdateRequest.model_validate(chunk_patch))
            if sp["fix_action"] == "regen_kf_and_video":
                kf_model = str(cfg.get("default_keyframe_model") or "frontier_nano_banana")
                await jm.enqueue_job(
                    project_id=project_id,
                    batch_id=repair_batch_id,
                    job_type="keyframe",
                    model_id=kf_model,
                    chunk_id=cid,
                    chunk_index=cidx,
                    stage_label=f"Campaign QA Repair KF #{cidx:04d}",
                    payload={"model_id": kf_model, "explicit_model": True, "ignore_direct_override": True, "params_override": {}},
                    transaction=conn,
                )
            await jm.enqueue_job(
                project_id=project_id,
                batch_id=repair_batch_id,
                job_type="video",
                model_id="minimax_h3",
                chunk_id=cid,
                chunk_index=cidx,
                stage_label=f"Campaign QA Repair Video #{cidx:04d}",
                payload={"model_id": "minimax_h3", "explicit_model": True, "params_override": vid_params},
                transaction=conn,
            )
            log_campaign_event(conn, campaign_id, stage["key"], f"Queued 1x QA repair ({sp['fix_action']}) for chunk #{cidx:04d}.", chunk_id=cid)
    rep_report["retried_chunk_ids"] = sorted(retried_set)
    jm.notify_wakeup()
    return repair_batch_id


def _post_morning_report_message(conn, camp: Dict[str, Any], final_audit: Dict[str, Any], report: Dict[str, Any]) -> str:
    base = camp.get("baseline_snapshot") or {}
    end = final_audit.get("summary") or {}
    lines = [
        f"### Morning Campaign Report — {camp['title']}",
        f"- **Status:** `{camp['status']}` | **Completion:** `{base.get('with_video', 0)}/{base.get('render_policy_chunks', 0)}` → **`{end.get('with_video', 0)}/{end.get('render_policy_chunks', 0)}`** render chunks (`{end.get('passthrough_chunks', 0)}` passthrough)",
        f"- **Frontier Calls Used:** `{camp['config'].get('frontier_calls_used', 0)} / {camp['config'].get('frontier_call_cap', 25)}` (QA mode: `{camp['config'].get('qa_mode', 'hybrid')}`)",
    ]
    dojo_v = report.get("dojo_graduation")
    if isinstance(dojo_v, dict):
        lines.append(f"- **Dojo LoRA A/B:** {dojo_v.get('reason') or 'Completed'}")
    struct_edits = report.get("structural_edits") or []
    if struct_edits:
        lines.append(f"- **Autonomous Structural Edits ({len(struct_edits)}):** " + "; ".join(
            f"#{e['chunk_index']:04d} {e['action']} @ f={e['frame_idx']} (MAD={e['mad_score']})" for e in struct_edits[:6]
        ))
    flagged = report.get("flagged_items") or []
    if flagged:
        lines.append(f"- **Flagged for Review ({len(flagged)}):** " + "; ".join(
            f"#{int(f.get('chunk_index') or 0):04d} ({f.get('reason') or 'review'})" for f in flagged[:8]
        ))
    else:
        lines.append("- **Flagged for Review:** None — all processed waves passed cleanly.")

    # Emit 1-click jump_to_chunk cards for up to 4 flagged items
    jump_actions: List[Dict[str, Any]] = []
    seen_j: set[str] = set()
    for i, f in enumerate(flagged):
        cid = f.get("chunk_id")
        if not cid or cid in seen_j:
            continue
        seen_j.add(cid)
        cidx = int(f.get("chunk_index") or 0)
        jump_actions.append(
            {
                "id": f"act_{len(jump_actions) + 1}",
                "type": "jump_to_chunk",
                "label": f"Inspect Chunk #{cidx:04d}",
                "summary": str(f.get("reason") or "Flagged during overnight campaign")[:200],
                "chunk_id": cid,
                "chunk_index": cidx,
                "depends_on": [],
                "patch": {},
            }
        )
        if len(jump_actions) >= 4:
            break

    msg_id = db.new_id("dcm")
    now = db.utc_now()
    conn.execute(
        """
        INSERT INTO director_chat_messages (
            id, project_id, chunk_id, chunk_index, role, content,
            actions_json, applied_action_ids_json, undo_snapshots_json, provider_model, created_at
        ) VALUES (?, ?, NULL, NULL, 'assistant', ?, ?, '[]', '{}', 'director_campaign', ?)
        """,
        (msg_id, camp["project_id"], "\n".join(lines), json.dumps(jump_actions), now),
    )
    return msg_id


async def step_campaign_once(jm: Any, campaign_id: str) -> str:
    """
    Advance a single running/stopping campaign by one deterministic state transition.
    Returns the campaign's updated status. Safe to call repeatedly & directly unit-testable.
    """
    with db.db_conn() as conn:
        row = conn.execute("SELECT * FROM director_campaigns WHERE id = ?", (campaign_id,)).fetchone()
        if not row:
            return "missing"
        camp = serialize_campaign(dict(row))

    if camp["status"] not in ("running", "stopping"):
        return camp["status"]

    project_id = camp["project_id"]
    cfg = dict(camp["config"])
    stages = list(camp["stages"])
    report = dict(camp["report"])

    # Check if we hit deadline cutoff -> transition to stopping (wait for active batch, then finalize)
    if camp["status"] == "running" and _past_queue_cutoff(camp):
        camp["status"] = "stopping"
        with db.db_conn() as conn:
            log_campaign_event(conn, campaign_id, "deadline", "Reached deadline queue cutoff; waiting for in-flight jobs to drain before Morning Report.")
            _update_campaign_fields(conn, campaign_id, status="stopping")

    # Find current active or next pending stage
    active_stage = next((s for s in stages if s["status"] == "running"), None)
    if active_stage is None:
        if camp["status"] == "stopping":
            # Nothing running -> finalize cleanly!
            with db.db_conn() as conn:
                final_audit = episode_audit.audit_episode_quality(conn, project_id, max_candidates=20)
                report["final_snapshot"] = final_audit["summary"]
                camp["status"] = "completed"
                camp["config"] = cfg
                msg_id = _post_morning_report_message(conn, camp, final_audit, report)
                report["morning_report_message_id"] = msg_id
                _update_campaign_fields(conn, campaign_id, status="completed", cfg=cfg, stages=stages, report=report, finished_at=db.utc_now())
                log_campaign_event(conn, campaign_id, "complete", "Campaign completed cleanly at deadline cutoff; Morning Report posted.")
            return "completed"

        active_stage = next((s for s in stages if s["status"] == "pending"), None)
        if active_stage is None:
            with db.db_conn() as conn:
                final_audit = episode_audit.audit_episode_quality(conn, project_id, max_candidates=20)
                report["final_snapshot"] = final_audit["summary"]
                camp["status"] = "completed"
                camp["config"] = cfg
                msg_id = _post_morning_report_message(conn, camp, final_audit, report)
                report["morning_report_message_id"] = msg_id
                _update_campaign_fields(conn, campaign_id, status="completed", cfg=cfg, stages=stages, report=report, finished_at=db.utc_now())
                log_campaign_event(conn, campaign_id, "complete", "All campaign stages finished; Morning Report posted.")
            return "completed"
        active_stage["status"] = "running"

    stype = active_stage["type"]
    state = active_stage.setdefault("state", {})
    params = active_stage.get("params") or {}

    # ------------------------------------------------------------------
    # STAGE TYPE 1: Dojo LoRA A/B + Frontier Score Graduation Gate
    # ------------------------------------------------------------------
    if stype == "dojo_ab":
        sid = state.get("dojo_session_id")
        if not sid:
            if camp["status"] == "stopping":
                active_stage["status"] = "skipped"
            else:
                with db.db_conn() as conn:
                    d_cids = list(params.get("chunk_ids") or [])[:3]
                    if not d_cids:
                        rows = conn.execute(
                            "SELECT id FROM chunks WHERE project_id=? AND processing_policy='render' ORDER BY chunk_index ASC LIMIT 2",
                            (project_id,),
                        ).fetchall()
                        d_cids = [r["id"] for r in rows]
                    sid = db.new_id("dojo")
                    tmpl = dojo_engine.MATRIX_TEMPLATES["minimax_h3_mode_showdown"]
                    variants = params.get("variants") or list(tmpl["variants"])
                    d_cfg = {
                        "video_model_id": "minimax_h3",
                        "max_iterations": len(variants),
                        "target_score": 8.5,
                        "lock_seed": True,
                        "reuse_existing_baseline": False,
                        "matrix_variants": variants,
                    }
                    now = db.utc_now()
                    conn.execute(
                        """
                        INSERT INTO dojo_sessions (
                            id, project_id, name, mode, stage, status, chunk_ids_json,
                            config_json, summary_json, astra_calls_used, created_at
                        ) VALUES (?, ?, ?, 'matrix_sweep', 'video', 'queued', ?, ?, '{}', 0, ?)
                        """,
                        (sid, project_id, f"Campaign LoRA A/B ({campaign_id[-6:]})", json.dumps(d_cids), json.dumps(d_cfg), now),
                    )
                    job = await jm.enqueue_job(
                        project_id=project_id,
                        job_type="dojo",
                        model_id="minimax_h3",
                        stage_label=f"Campaign Dojo LoRA A/B ({len(variants)} variants)",
                        payload={"dojo_session_id": sid},
                        transaction=conn,
                    )
                    conn.execute("UPDATE dojo_sessions SET job_id = ? WHERE id = ?", (job["id"], sid))
                    state["dojo_session_id"] = sid
                    state["job_id"] = job["id"]
                    log_campaign_event(conn, campaign_id, active_stage["key"], f"Launched Dojo LoRA A/B session {sid} ({len(variants)} variants).")
                jm.notify_wakeup()
        else:
            with db.db_conn() as conn:
                srow = conn.execute("SELECT status, astra_calls_used FROM dojo_sessions WHERE id = ?", (sid,)).fetchone()
                st_str = str(srow["status"]) if srow else "failed"
                if st_str in ("completed", "failed", "canceled"):
                    if st_str == "completed":
                        cfg["frontier_calls_used"] = int(cfg.get("frontier_calls_used") or 0) + int(srow["astra_calls_used"] or 1)
                        grad = dojo_engine.evaluate_and_graduate_dojo_session(
                            conn,
                            sid,
                            min_frontier_score=float(cfg.get("dojo_min_frontier_score", 7.5)),
                            min_margin=float(cfg.get("dojo_min_margin", 0.5)),
                            apply_to_project_defaults=True,
                            save_as_preset=True,
                        )
                        report["dojo_graduation"] = grad
                        if grad.get("graduated"):
                            wparams = grad.get("winner_params") or {}
                            if wparams.get("turbo_lora"):
                                cfg["active_turbo_lora"] = str(wparams["turbo_lora"])
                        log_campaign_event(conn, campaign_id, active_stage["key"], grad.get("reason") or "Dojo A/B evaluated.")
                    else:
                        log_campaign_event(conn, campaign_id, active_stage["key"], f"Dojo session {sid} ended with status={st_str}; keeping safe default.", level="warning")
                    active_stage["status"] = "completed"

    # ------------------------------------------------------------------
    # STAGE TYPE 2: Editorial Fixes (High-Confidence Auto-Cut + Tag + Render)
    # ------------------------------------------------------------------
    elif stype == "editorial_fixes":
        batch_id = state.get("batch_id")
        if not batch_id:
            if camp["status"] == "stopping":
                active_stage["status"] = "skipped"
            else:
                with db.db_conn() as conn:
                    busy = chunk_coalesce.has_active_project_jobs(conn, project_id)
                if busy:
                    return camp["status"]
                tasks = list(params.get("tasks") or [])
                touched_cids: List[str] = []
                for task in tasks:
                    cid = str(task.get("chunk_id") or "")
                    if not cid:
                        continue
                    t_action = str(task.get("action") or "patch_and_render")
                    if t_action in ("auto_split", "auto_shift_head", "auto_shift_tail") and cfg.get("allow_autonomous_structural_edits", True):
                        try:
                            cut_info = await asyncio.to_thread(cut_detector.analyze_chunk_boundaries, project_id, cid, save_diagnostic_strip=True)
                            top = cut_info.get("top_spike")
                            if top and top.get("confidence") == "high":
                                f_idx = int(top["frame_idx"])
                                if t_action == "auto_split" and cut_info["recommended_action"] == "split_chunk":
                                    sres = await asyncio.to_thread(chunk_split.execute_chunk_split, project_id, cid, f_idx, True)
                                    touched_cids.extend([sres["part_a_chunk_id"], sres["part_b_chunk_id"]])
                                    report.setdefault("structural_edits", []).append(
                                        {"chunk_id": cid, "chunk_index": cut_info["chunk_index"], "action": "split_chunk", "frame_idx": f_idx, "mad_score": top["mad_score"]}
                                    )
                                    with db.db_conn() as conn:
                                        log_campaign_event(conn, campaign_id, active_stage["key"], f"Auto-split #{cut_info['chunk_index']:04d} @ f={f_idx} (MAD={top['mad_score']}, high confidence).", chunk_id=cid)
                                elif t_action == "auto_shift_head" and cut_info.get("head_sliver") and cut_info["head_sliver"]["confidence"] == "high":
                                    sh = int(cut_info["head_sliver"]["shift_frames"])
                                    with db.db_conn() as conn:
                                        prev_r = conn.execute(
                                            "SELECT id FROM chunks WHERE project_id=? AND chunk_index=?",
                                            (project_id, int(cut_info["chunk_index"]) - 1),
                                        ).fetchone()
                                    if prev_r:
                                        sres = await asyncio.to_thread(chunk_split.execute_chunk_split, project_id, cid, sh, True)
                                        with db.db_conn() as conn:
                                            val = chunk_coalesce.validate_manual_merge_selection(conn, project_id, [prev_r["id"], sres["part_a_chunk_id"]], archive_rendered_takes=True)
                                        await asyncio.to_thread(chunk_coalesce.execute_chunk_groups_merge, project_id, [val["group"]], None, True)
                                        touched_cids.extend([prev_r["id"], sres["part_b_chunk_id"]])
                                        report.setdefault("structural_edits", []).append(
                                            {"chunk_id": cid, "chunk_index": cut_info["chunk_index"], "action": "shift_to_prev", "frame_idx": sh, "mad_score": cut_info["head_sliver"]["mad_score"]}
                                        )
                                        with db.db_conn() as conn:
                                            log_campaign_event(conn, campaign_id, active_stage["key"], f"Auto-shifted {sh} head frames off #{cut_info['chunk_index']:04d} onto prior chunk (MAD={cut_info['head_sliver']['mad_score']}).", chunk_id=cid)
                            else:
                                report.setdefault("flagged_items", []).append(
                                    {"chunk_id": cid, "chunk_index": cut_info.get("chunk_index", 0), "reason": "Ambiguous cut spike (< high confidence); skipped auto-split for operator review."}
                                )
                                with db.db_conn() as conn:
                                    log_campaign_event(conn, campaign_id, active_stage["key"], f"Skipped ambiguous auto-cut on #{cut_info.get('chunk_index', 0):04d} (confidence < high).", level="warning", chunk_id=cid)
                        except Exception as exc:
                            report.setdefault("flagged_items", []).append({"chunk_id": cid, "chunk_index": 0, "reason": f"Editorial cut analysis error: {exc}"})
                    else:
                        touched_cids.append(cid)

                    # Apply optional character form tags & prompt patches
                    fids = task.get("form_ids")
                    patch_obj = dict(task.get("patch") or {})
                    if fids:
                        patch_obj["character_form_ids"] = list(fids)
                    if patch_obj:
                        with db.db_conn() as conn:
                            for tcid in (touched_cids[-2:] if t_action.startswith("auto_") else [cid]):
                                _apply_chunk_patch(conn, tcid, ChunkUpdateRequest.model_validate(patch_obj))

                # Enqueue KF (if missing or requested) + Video for touched editorial chunks
                unique_cids = list(dict.fromkeys(touched_cids))
                if not unique_cids:
                    active_stage["status"] = "completed"
                else:
                    bid = db.new_id("batch")
                    turbo_spec = lora_registry.resolve_turbo_lora_spec(cfg.get("active_turbo_lora"))
                    kf_model = str(cfg.get("default_keyframe_model") or "frontier_nano_banana")
                    with db.db_conn() as conn:
                        for tcid in unique_cids:
                            crow = conn.execute("SELECT chunk_index FROM chunks WHERE id = ?", (tcid,)).fetchone()
                            if not crow:
                                continue
                            cidx = int(crow["chunk_index"])
                            has_kf = conn.execute("SELECT 1 FROM keyframe_takes WHERE chunk_id=? AND is_active=1 LIMIT 1", (tcid,)).fetchone()
                            if not has_kf:
                                await jm.enqueue_job(
                                    project_id=project_id,
                                    batch_id=bid,
                                    job_type="keyframe",
                                    model_id=kf_model,
                                    chunk_id=tcid,
                                    chunk_index=cidx,
                                    stage_label=f"Campaign Editorial KF #{cidx:04d}",
                                    payload={"model_id": kf_model, "explicit_model": True, "params_override": {}},
                                    transaction=conn,
                                )
                            vid_p = {
                                "h3_mode": "ffp",
                                "turbo_lora": turbo_spec["id"],
                                "steps": turbo_spec["steps"],
                                "shift_video": turbo_spec["shift_video"],
                                "quality_lora": "none",
                                "use_char_sheets": True,
                                "megapixels": 0.65,
                            }
                            await jm.enqueue_job(
                                project_id=project_id,
                                batch_id=bid,
                                job_type="video",
                                model_id="minimax_h3",
                                chunk_id=tcid,
                                chunk_index=cidx,
                                stage_label=f"Campaign Editorial Video #{cidx:04d}",
                                payload={"model_id": "minimax_h3", "explicit_model": True, "params_override": vid_p},
                                transaction=conn,
                            )
                    state["batch_id"] = bid
                    jm.notify_wakeup()
        else:
            with db.db_conn() as conn:
                done = _is_batch_done(conn, batch_id)
            if done:
                if not state.get("qa_done"):
                    rep_bid = await _run_batch_qa_and_repairs(jm, campaign_id, project_id, active_stage, cfg, batch_id, report)
                    state["qa_done"] = True
                    if rep_bid:
                        state["batch_id"] = rep_bid
                    else:
                        active_stage["status"] = "completed"
                else:
                    active_stage["status"] = "completed"

    # ------------------------------------------------------------------
    # STAGE TYPE 3: Wave A — Missing Keyframes + All Unrendered Batches
    # ------------------------------------------------------------------
    elif stype == "wave_a_unrendered":
        cur_bid = state.get("current_batch_id")
        if cur_bid:
            with db.db_conn() as conn:
                done = _is_batch_done(conn, cur_bid)
            if not done:
                return camp["status"]
            # Completed a batch -> run Hybrid QA if it was a video batch and not yet QA'd
            if state.get("current_batch_kind") == "video" and not state.get("qa_done_for_batch"):
                rep_bid = await _run_batch_qa_and_repairs(jm, campaign_id, project_id, active_stage, cfg, cur_bid, report)
                state["qa_done_for_batch"] = True
                if rep_bid and camp["status"] != "stopping":
                    state["current_batch_id"] = rep_bid
                    state["current_batch_kind"] = "repair"
                    with db.db_conn() as conn:
                        _update_campaign_fields(conn, campaign_id, cfg=cfg, stages=stages, report=report)
                    return camp["status"]
            state["current_batch_id"] = None
            state["current_batch_kind"] = None
            state["qa_done_for_batch"] = False

        if camp["status"] == "stopping":
            active_stage["status"] = "completed"
        else:
            with db.db_conn() as conn:
                aud = episode_audit.audit_episode_quality(conn, project_id, max_candidates=100)
                miss_kf = (aud["unrendered"].get("missing_kf_non_chain") or [])
                ready_v = (aud["unrendered"].get("ready_to_render") or [])
                chain_v = (aud["unrendered"].get("chain_pending") or [])

                if miss_kf and not state.get("kf_pass_done"):
                    bid = db.new_id("batch")
                    kf_model = str(cfg.get("default_keyframe_model") or "frontier_nano_banana")
                    for item in miss_kf:
                        await jm.enqueue_job(
                            project_id=project_id,
                            batch_id=bid,
                            job_type="keyframe",
                            model_id=kf_model,
                            chunk_id=item["chunk_id"],
                            chunk_index=item["chunk_index"],
                            stage_label=f"Campaign Wave A1 KF #{item['chunk_index']:04d}",
                            payload={"model_id": kf_model, "explicit_model": True, "params_override": {}},
                            transaction=conn,
                        )
                    state["current_batch_id"] = bid
                    state["current_batch_kind"] = "keyframe"
                    state["kf_pass_done"] = True
                    log_campaign_event(conn, campaign_id, active_stage["key"], f"Queued {len(miss_kf)} missing Frontier keyframes ({bid}).")
                    jm.notify_wakeup()
                else:
                    # Enqueue next video wave batch (ready first, then chain followers!)
                    pool = [*ready_v, *chain_v]
                    # Filter out chunks that already failed in this campaign so we never infinite-loop
                    failed_cids = set(state.get("attempted_cids") or [])
                    pool = [p for p in pool if p["chunk_id"] not in failed_cids]
                    bsize = int(cfg.get("wave_a_batch_size") or 15)
                    batch_slice = pool[:bsize]
                    if not batch_slice:
                        active_stage["status"] = "completed"
                        log_campaign_event(conn, campaign_id, active_stage["key"], "Wave A unrendered sweep complete.")
                    else:
                        bid = db.new_id("batch")
                        turbo_spec = lora_registry.resolve_turbo_lora_spec(cfg.get("active_turbo_lora"))
                        auto_ql = bool(cfg.get("auto_route_quality_lora", True))
                        for item in batch_slice:
                            failed_cids.add(item["chunk_id"])
                            ql = item["recommended_quality_lora"] if auto_ql else "none"
                            qs = item["recommended_quality_strength"] if auto_ql else 0.45
                            vp = {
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
                                "seed": 3000 + int(item["chunk_index"]),
                            }
                            _apply_chunk_patch(conn, item["chunk_id"], ChunkUpdateRequest(video_model_override="minimax_h3", params={"video": vp}))
                            await jm.enqueue_job(
                                project_id=project_id,
                                batch_id=bid,
                                job_type="video",
                                model_id="minimax_h3",
                                chunk_id=item["chunk_id"],
                                chunk_index=item["chunk_index"],
                                stage_label=f"Campaign Wave A2 Video #{item['chunk_index']:04d}",
                                payload={"model_id": "minimax_h3", "explicit_model": True, "params_override": vp},
                                transaction=conn,
                            )
                        state["attempted_cids"] = sorted(failed_cids)
                        state["current_batch_id"] = bid
                        state["current_batch_kind"] = "video"
                        state["qa_done_for_batch"] = False
                        log_campaign_event(conn, campaign_id, active_stage["key"], f"Queued Wave A2 video batch {bid} ({len(batch_slice)} chunks).")
                        jm.notify_wakeup()

    # ------------------------------------------------------------------
    # STAGE TYPE 4: Wave B — Ranked Drift & Legacy Model Upgrades
    # ------------------------------------------------------------------
    elif stype == "wave_b_upgrades":
        cur_bid = state.get("current_batch_id")
        if cur_bid:
            with db.db_conn() as conn:
                done = _is_batch_done(conn, cur_bid)
            if not done:
                return camp["status"]
            if not state.get("qa_done_for_batch"):
                rep_bid = await _run_batch_qa_and_repairs(jm, campaign_id, project_id, active_stage, cfg, cur_bid, report)
                state["qa_done_for_batch"] = True
                if rep_bid and camp["status"] != "stopping":
                    state["current_batch_id"] = rep_bid
                    with db.db_conn() as conn:
                        _update_campaign_fields(conn, campaign_id, cfg=cfg, stages=stages, report=report)
                    return camp["status"]
            state["current_batch_id"] = None
            state["qa_done_for_batch"] = False

        if camp["status"] == "stopping":
            active_stage["status"] = "completed"
        else:
            with db.db_conn() as conn:
                aud = episode_audit.audit_episode_quality(conn, project_id, max_candidates=40)
                upg = aud["upgrade_candidates"]
                upgraded_set = set(state.get("upgraded_cids") or [])
                protect_ovr = bool(cfg.get("protect_direct_overrides", True))
                ordered_pool: List[Dict[str, Any]] = []
                seen_pool: set[str] = set()
                for bucket in (upg.get("legacy_wan22_vace") or [], upg.get("critical_drift") or [], upg.get("legacy_ltx23") or []):
                    for item in bucket:
                        cid = item["chunk_id"]
                        if cid in upgraded_set or cid in seen_pool:
                            continue
                        seen_pool.add(cid)
                        ordered_pool.append(item)

                bsize = int(cfg.get("wave_b_batch_size") or 6)
                slice_u = ordered_pool[:bsize]
                if not slice_u:
                    active_stage["status"] = "completed"
                    log_campaign_event(conn, campaign_id, active_stage["key"], "Wave B upgrade queue exhausted cleanly.")
                else:
                    bid = db.new_id("batch")
                    turbo_spec = lora_registry.resolve_turbo_lora_spec(cfg.get("active_turbo_lora"))
                    kf_model = str(cfg.get("default_keyframe_model") or "frontier_nano_banana")
                    for item in slice_u:
                        cid = item["chunk_id"]
                        cidx = int(item["chunk_index"])
                        upgraded_set.add(cid)
                        need_kf_upgrade = (
                            item.get("kf_model") not in ("gemini-nano-banana-3", "frontier_nano_banana")
                            and not (protect_ovr and item.get("has_direct_override"))
                        )
                        if need_kf_upgrade:
                            await jm.enqueue_job(
                                project_id=project_id,
                                batch_id=bid,
                                job_type="keyframe",
                                model_id=kf_model,
                                chunk_id=cid,
                                chunk_index=cidx,
                                stage_label=f"Campaign Wave B KF #{cidx:04d}",
                                payload={"model_id": kf_model, "explicit_model": True, "params_override": {}},
                                transaction=conn,
                            )
                        vp = {
                            "h3_mode": "ffp",
                            "turbo_lora": turbo_spec["id"],
                            "steps": turbo_spec["steps"],
                            "shift_video": turbo_spec["shift_video"],
                            "quality_lora": "none",
                            "use_char_sheets": True,
                            "megapixels": 0.65,
                            "seed": 4000 + cidx,
                        }
                        _apply_chunk_patch(conn, cid, ChunkUpdateRequest(video_model_override="minimax_h3", params={"video": vp}))
                        await jm.enqueue_job(
                            project_id=project_id,
                            batch_id=bid,
                            job_type="video",
                            model_id="minimax_h3",
                            chunk_id=cid,
                            chunk_index=cidx,
                            stage_label=f"Campaign Wave B Video #{cidx:04d}",
                            payload={"model_id": "minimax_h3", "explicit_model": True, "params_override": vp},
                            transaction=conn,
                        )
                    state["upgraded_cids"] = sorted(upgraded_set)
                    state["current_batch_id"] = bid
                    state["qa_done_for_batch"] = False
                    log_campaign_event(conn, campaign_id, active_stage["key"], f"Queued Wave B upgrade batch {bid} ({len(slice_u)} chunks).")
                    jm.notify_wakeup()
    else:
        active_stage["status"] = "completed"

    with db.db_conn() as conn:
        _update_campaign_fields(conn, campaign_id, status=camp["status"], cfg=cfg, stages=stages, report=report)
    return camp["status"]


async def supervisor_loop(jm: Any, poll_interval_sec: float = 5.0) -> None:
    """Lightweight server-side supervisor loop running inside `videepo-worker`."""
    while not jm.is_draining:
        try:
            with db.db_conn() as conn:
                rows = conn.execute(
                    "SELECT id FROM director_campaigns WHERE status IN ('running', 'stopping') ORDER BY created_at ASC"
                ).fetchall()
                active_ids = [str(r["id"]) for r in rows]
            for camp_id in active_ids:
                if jm.is_draining:
                    break
                try:
                    await step_campaign_once(jm, camp_id)
                except Exception as exc:
                    with db.db_conn() as conn:
                        log_campaign_event(conn, camp_id, "supervisor", f"Supervisor step error: {type(exc).__name__}: {exc}", level="error")
        except Exception:
            pass
        await asyncio.sleep(poll_interval_sec)
