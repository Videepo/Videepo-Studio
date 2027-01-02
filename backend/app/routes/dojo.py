from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request

from .. import astra_client, db, dojo_engine
from ..models import (
    ApplyCalibrationPresetRequest,
    CalibrationPresetCreateRequest,
    CalibrationPresetUpdateRequest,
    DojoGraduateRequest,
    DojoLessonCreateRequest,
    DojoSessionCreateRequest,
)
from .chunks import _hydrate_chunks

router = APIRouter(prefix="/api/v1", tags=["dojo"])


def _hydrate_trial(row: Dict[str, Any]) -> Dict[str, Any]:
    d = dict(row)
    d["params"] = db.parse_json_col(d.pop("params_json", "{}"), {})
    d["outputs"] = db.parse_json_col(d.pop("outputs_json", "[]"), [])
    d["local_metrics"] = db.parse_json_col(d.pop("local_metrics_json", "{}"), {})
    d["astra_scores"] = db.parse_json_col(d.pop("astra_scores_json", "{}"), {})
    d["has_sheet"] = bool(d.get("comparison_sheet_path") and Path(d["comparison_sheet_path"]).is_file())
    return d


def _hydrate_session(conn, row: Dict[str, Any], include_trials: bool = True) -> Dict[str, Any]:
    d = dict(row)
    d["chunk_ids"] = db.parse_json_col(d.pop("chunk_ids_json", "[]"), [])
    d["config"] = db.parse_json_col(d.pop("config_json", "{}"), {})
    d["summary"] = db.parse_json_col(d.pop("summary_json", "{}"), {})
    if include_trials:
        t_rows = conn.execute(
            "SELECT * FROM dojo_trials WHERE session_id = ? ORDER BY stage ASC, iteration_index ASC, created_at ASC",
            (d["id"],),
        ).fetchall()
        d["trials"] = [_hydrate_trial(dict(r)) for r in t_rows]
    else:
        cnt = conn.execute("SELECT COUNT(*) AS n, MAX(weighted_score) AS best FROM dojo_trials WHERE session_id = ?", (d["id"],)).fetchone()
        d["trial_count"] = int(cnt["n"]) if cnt else 0
        d["best_score"] = round(float(cnt["best"]), 2) if (cnt and cnt["best"] is not None) else None
    return d


def _hydrate_preset(row: Dict[str, Any]) -> Dict[str, Any]:
    d = dict(row)
    d["params"] = db.parse_json_col(d.pop("params_json", "{}"), {})
    d["route_rules"] = db.parse_json_col(d.pop("route_rules_json", "{}"), {})
    d["auto_route_enabled"] = bool(d.get("auto_route_enabled", 0))
    d["anchor_mode"] = d.get("anchor_mode") or "start_only"
    d["anchor_strength"] = float(d.get("anchor_strength") or 0.75)
    return d


def _hydrate_lesson(row: Dict[str, Any]) -> Dict[str, Any]:
    d = dict(row)
    d["params_snapshot"] = db.parse_json_col(d.pop("params_snapshot_json", "{}"), {})
    return d


@router.get("/dojo/templates")
async def list_dojo_templates():
    """Return built-in starter Matrix Sweep templates for Keyframe & Video calibration."""
    return {"templates": list(dojo_engine.MATRIX_TEMPLATES.values())}


@router.get("/projects/{project_id}/dojo/sessions")
async def list_dojo_sessions(project_id: str):
    with db.db_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM dojo_sessions WHERE project_id = ? ORDER BY created_at DESC LIMIT 40",
            (project_id,),
        ).fetchall()
        return {
            "sessions": [_hydrate_session(conn, dict(r), include_trials=True) for r in rows],
            "templates": list(dojo_engine.MATRIX_TEMPLATES.values()),
        }


@router.get("/dojo/sessions/{session_id}")
async def get_dojo_session(session_id: str):
    with db.db_conn() as conn:
        row = conn.execute("SELECT * FROM dojo_sessions WHERE id = ?", (session_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Dojo session not found")
        return _hydrate_session(conn, dict(row), include_trials=True)


@router.post("/projects/{project_id}/dojo/sessions")
async def create_dojo_session(project_id: str, body: DojoSessionCreateRequest, request: Request):
    """Create and launch a sandboxed Calibration Dojo run (Hill-Climb or Matrix Sweep) across 1-3 benchmark chunks."""
    health = await astra_client.check_astra_health()
    if not health.get("available"):
        raise HTTPException(
            status_code=400,
            detail=health.get("error") or "GPT-6.3 Astra (Codex CLI subscription) is required to judge Dojo trials.",
        )

    chunk_ids = list(dict.fromkeys(body.chunk_ids))[:3]
    if not chunk_ids:
        raise HTTPException(status_code=400, detail="Select 1 to 3 benchmark chunks for the Dojo.")

    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        ph = ",".join("?" for _ in chunk_ids)
        c_rows = conn.execute(
            f"SELECT id, chunk_index FROM chunks WHERE project_id = ? AND id IN ({ph}) ORDER BY chunk_index ASC",
            [project_id, *chunk_ids],
        ).fetchall()
        if len(c_rows) != len(chunk_ids):
            raise HTTPException(status_code=404, detail="One or more selected benchmark chunks were not found")
        ordered_chunk_ids = [r["id"] for r in c_rows]
        idx_str = ", ".join(f"#{int(r['chunk_index']):04d}" for r in c_rows)

        seed_source = body.seed_source
        seed_trial_id = (body.seed_trial_id or "").strip() or None
        director_feedback = (body.director_feedback or "").strip()
        if seed_trial_id:
            t_row = conn.execute("SELECT id, stage, variant_label FROM dojo_trials WHERE id = ?", (seed_trial_id,)).fetchone()
            if not t_row:
                raise HTTPException(status_code=404, detail="Seed Dojo trial not found")
            if body.stage != "both" and str(t_row["stage"]) != body.stage:
                raise HTTPException(status_code=400, detail=f"Seed trial stage ({t_row['stage']}) does not match session stage ({body.stage})")
            seed_source = "trial"

        sid = db.new_id("dojo")
        now = db.utc_now()
        mode_lbl = "Matrix" if body.mode == "matrix_sweep" else ("Refine" if seed_trial_id else "Hill-Climb")
        stage_lbl = "KF + Clip" if body.stage == "both" else ("KF" if body.stage == "keyframe" else "Clip")
        name = (body.name or f"{mode_lbl} {stage_lbl} ({idx_str})").strip()

        cfg: Dict[str, Any] = {
            "image_model_id": body.image_model_id or proj.get("default_image_model"),
            "video_model_id": body.video_model_id or proj.get("default_video_model"),
            "max_iterations": body.max_iterations,
            "target_score": body.target_score,
            "lock_seed": body.lock_seed,
            "reuse_existing_baseline": body.reuse_existing_baseline,
            "seed_source": seed_source,
            "seed_preset_id": body.seed_preset_id,
            "seed_trial_id": seed_trial_id,
            "director_feedback": director_feedback,
            "anchor_mode": body.anchor_mode,
            "anchor_strength": body.anchor_strength,
            "allow_param_tuning": body.allow_param_tuning,
            "allow_prompt_tuning": body.allow_prompt_tuning,
            "allow_model_switching": body.allow_model_switching,
            "reasoning_effort": body.reasoning_effort,
            "auto_prune_broken": body.auto_prune_broken,
            "auto_prune_threshold": body.auto_prune_threshold,
            "astra_source_preflight": body.astra_source_preflight,
            "force_source_preflight": body.force_source_preflight,
            "matrix_template_id": body.matrix_template_id,
            "variants": [v.model_dump() for v in body.custom_variants] if body.custom_variants else [],
        }

        conn.execute(
            """
            INSERT INTO dojo_sessions (
                id, project_id, name, stage, mode, chunk_ids_json, config_json,
                status, astra_calls_used, summary_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', 0, '{}', ?)
            """,
            (sid, project_id, name, body.stage, body.mode, json.dumps(ordered_chunk_ids), json.dumps(cfg), now),
        )

    jm = request.app.state.job_manager
    job = await jm.enqueue_job(
        project_id=project_id,
        job_type="dojo",
        model_id=cfg["video_model_id"] if body.stage != "keyframe" else cfg["image_model_id"],
        stage_label=f"Dojo: {name}",
        payload={"session_id": sid},
    )

    with db.db_conn() as conn:
        conn.execute("UPDATE dojo_sessions SET job_id = ? WHERE id = ?", (job["id"], sid))
        row = conn.execute("SELECT * FROM dojo_sessions WHERE id = ?", (sid,)).fetchone()
        session = _hydrate_session(conn, dict(row), include_trials=True)

    return {"session": session, "job": job}


@router.post("/dojo/sessions/{session_id}/stop")
async def stop_dojo_session(session_id: str, request: Request):
    with db.db_conn() as conn:
        row = conn.execute("SELECT * FROM dojo_sessions WHERE id = ?", (session_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Dojo session not found")
        sd = dict(row)
    if sd.get("job_id"):
        await request.app.state.job_manager.cancel_job(sd["job_id"])
    with db.db_conn() as conn:
        conn.execute(
            "UPDATE dojo_sessions SET status = 'canceled', finished_at = COALESCE(finished_at, ?) WHERE id = ? AND status IN ('queued', 'running')",
            (db.utc_now(), session_id),
        )
        updated = conn.execute("SELECT * FROM dojo_sessions WHERE id = ?", (session_id,)).fetchone()
        return _hydrate_session(conn, dict(updated), include_trials=True)


@router.delete("/dojo/sessions/{session_id}")
async def delete_dojo_session(session_id: str):
    with db.db_conn() as conn:
        row = conn.execute(
            "SELECT ds.project_id, p.work_dir FROM dojo_sessions ds JOIN projects p ON p.id = ds.project_id WHERE ds.id = ?",
            (session_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Dojo session not found")
        work_dir = Path(row["work_dir"])
        conn.execute("DELETE FROM dojo_sessions WHERE id = ?", (session_id,))
    dojo_dir = work_dir / "dojo" / session_id
    if dojo_dir.is_dir():
        shutil.rmtree(dojo_dir, ignore_errors=True)
    return {"deleted": True, "id": session_id}


@router.post("/dojo/sessions/{session_id}/graduate")
async def graduate_dojo_winner(session_id: str, body: DojoGraduateRequest):
    """
    Graduate a winning Dojo trial into production:
      - promote_to_chunks: copies trial outputs into Swimlane 3 active keyframe_takes or video_takes
      - apply_to_project_defaults: updates project default model + calibrated params in pipeline_config
      - save_as_preset: saves a reusable Calibration Preset for 1-click use across chunks/projects
    """
    with db.db_conn() as conn:
        srow = conn.execute("SELECT * FROM dojo_sessions WHERE id = ?", (session_id,)).fetchone()
        if not srow:
            raise HTTPException(status_code=404, detail="Dojo session not found")
        sess = dict(srow)
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (sess["project_id"],)).fetchone())
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")

        tid = body.trial_id or sess.get("champion_trial_id")
        if not tid:
            raise HTTPException(status_code=400, detail="No winning trial available to graduate yet")
        trow = conn.execute("SELECT * FROM dojo_trials WHERE id = ? AND session_id = ?", (tid, session_id)).fetchone()
        if not trow:
            raise HTTPException(status_code=404, detail="Dojo trial not found")
        trial = _hydrate_trial(dict(trow))

        actions_taken: List[str] = []
        created_preset: Optional[Dict[str, Any]] = None
        updated_chunks: List[Dict[str, Any]] = []
        now = db.utc_now()
        work_dir = Path(proj["work_dir"])

        # 1) Promote sandboxed outputs into main chunk Take History as active takes
        if body.promote_to_chunks:
            promoted = 0
            for out_item in trial.get("outputs") or []:
                cid = out_item.get("chunk_id")
                cidx = int(out_item.get("chunk_index", 0))
                src_file = Path(out_item.get("output_path") or "")
                if not cid or not src_file.is_file():
                    continue
                if trial["stage"] == "keyframe":
                    ver_r = conn.execute("SELECT COALESCE(MAX(version), 0) AS mv FROM keyframe_takes WHERE chunk_id = ?", (cid,)).fetchone()
                    nv = int(ver_r["mv"]) + 1
                    dst_dir = work_dir / "styled_keyframes" / f"chunk_{cidx:04d}"
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    dst_p = dst_dir / f"take_{nv:03d}.png"
                    shutil.copy2(src_file, dst_p)
                    conn.execute("UPDATE keyframe_takes SET is_active = 0 WHERE chunk_id = ?", (cid,))
                    conn.execute(
                        """
                        INSERT INTO keyframe_takes (
                            id, chunk_id, version, model_id, file_path, prompt_used, neg_prompt_used,
                            params_json, sheet_ids_json, source_type, is_favorite, is_active, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, '[]', 'dojo_graduated', 1, 1, ?)
                        """,
                        (
                            db.new_id("kft"),
                            cid,
                            nv,
                            trial["model_id"],
                            str(dst_p),
                            trial.get("prompt_append") or "",
                            trial.get("neg_prompt_append") or "",
                            json.dumps(trial["params"]),
                            now,
                        ),
                    )
                    promoted += 1
                else:
                    ver_r = conn.execute("SELECT COALESCE(MAX(version), 0) AS mv FROM video_takes WHERE chunk_id = ?", (cid,)).fetchone()
                    nv = int(ver_r["mv"]) + 1
                    dst_dir = work_dir / "rendered_clips" / f"chunk_{cidx:04d}"
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    dst_p = dst_dir / f"take_{nv:03d}.mp4"
                    shutil.copy2(src_file, dst_p)
                    conn.execute("UPDATE video_takes SET is_active = 0 WHERE chunk_id = ?", (cid,))
                    conn.execute(
                        """
                        INSERT INTO video_takes (
                            id, chunk_id, version, model_id, file_path, prompt_used, neg_prompt_used,
                            params_json, is_favorite, is_active, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?)
                        """,
                        (
                            db.new_id("vdt"),
                            cid,
                            nv,
                            trial["model_id"],
                            str(dst_p),
                            trial.get("prompt_append") or "",
                            trial.get("neg_prompt_append") or "",
                            json.dumps(trial["params"]),
                            now,
                        ),
                    )
                    promoted += 1
                updated_chunks.extend(_hydrate_chunks(sess["project_id"], conn, cid))
            if promoted:
                actions_taken.append(f"Promoted {promoted} take(s) to Swimlane 3")

        # 2) Apply winning model + calibrated params to project defaults
        if body.apply_to_project_defaults:
            pipe_cfg = db.parse_json_col(proj.get("pipeline_config_json"), {})
            cal_defaults = dict(pipe_cfg.get("calibrated_defaults") or {})
            cal_defaults[trial["stage"]] = {
                "model_id": trial["model_id"],
                "params": trial["params"],
                "prompt_append": trial.get("prompt_append") or "",
                "neg_prompt_append": trial.get("neg_prompt_append") or "",
                "source_dojo_session_id": session_id,
            }
            pipe_cfg["calibrated_defaults"] = cal_defaults
            if trial["stage"] == "keyframe":
                conn.execute(
                    "UPDATE projects SET default_image_model = ?, pipeline_config_json = ?, updated_at = ? WHERE id = ?",
                    (trial["model_id"], json.dumps(pipe_cfg), now, sess["project_id"]),
                )
            else:
                conn.execute(
                    "UPDATE projects SET default_video_model = ?, pipeline_config_json = ?, updated_at = ? WHERE id = ?",
                    (trial["model_id"], json.dumps(pipe_cfg), now, sess["project_id"]),
                )
            actions_taken.append(f"Updated Project {trial['stage']} defaults ({trial['model_id']})")

        # 3) Save reusable Calibration Preset (with anchor settings & optional Scene-Type Auto-Route rules)
        if body.save_as_preset:
            pid_preset = db.new_id("cal")
            pname = (body.preset_name or f"{sess['name']} · {trial['model_id']} ({trial['weighted_score']}/10)").strip()
            pnotes = (body.preset_notes or trial.get("astra_critique") or "").strip()[:500]
            t_amode = str(trial.get("anchor_mode") or (trial.get("params") or {}).get("anchor_mode") or "start_only")
            t_astr = float((trial.get("params") or {}).get("anchor_strength") or 0.75)
            rrules = body.route_rules or {}
            conn.execute(
                """
                INSERT INTO calibration_presets (
                    id, project_id, name, stage, model_id, params_json,
                    prompt_append, neg_prompt_append, anchor_mode, anchor_strength,
                    auto_route_enabled, route_rules_json, source_dojo_session_id, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid_preset,
                    None if body.global_preset else sess["project_id"],
                    pname,
                    trial["stage"],
                    trial["model_id"],
                    json.dumps(trial["params"]),
                    trial.get("prompt_append") or "",
                    trial.get("neg_prompt_append") or "",
                    t_amode,
                    t_astr,
                    1 if body.auto_route_enabled else 0,
                    json.dumps(rrules),
                    session_id,
                    pnotes,
                    now,
                ),
            )
            prow = conn.execute("SELECT * FROM calibration_presets WHERE id = ?", (pid_preset,)).fetchone()
            created_preset = _hydrate_preset(dict(prow))
            actions_taken.append(f"Saved preset '{pname}'")

        return {
            "actions_taken": actions_taken,
            "preset": created_preset,
            "updated_chunks": updated_chunks,
        }


# ---------------------------------------------------------------------------
# Calibration Presets Library & 1-Click Application
# ---------------------------------------------------------------------------


@router.get("/projects/{project_id}/calibration-presets")
async def list_calibration_presets(project_id: str):
    with db.db_conn() as conn:
        rows = conn.execute(
            """
            SELECT * FROM calibration_presets
            WHERE project_id = ? OR project_id IS NULL
            ORDER BY created_at DESC
            """,
            (project_id,),
        ).fetchall()
        return {"presets": [_hydrate_preset(dict(r)) for r in rows]}


@router.post("/projects/{project_id}/calibration-presets")
async def create_calibration_preset(project_id: str, body: CalibrationPresetCreateRequest):
    pid = db.new_id("cal")
    clamped = dojo_engine.clamp_dojo_params(body.stage, body.model_id, body.params)
    now = db.utc_now()
    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO calibration_presets (
                id, project_id, name, stage, model_id, params_json,
                prompt_append, neg_prompt_append, anchor_mode, anchor_strength,
                auto_route_enabled, route_rules_json, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid,
                None if body.global_preset else project_id,
                body.name.strip(),
                body.stage,
                body.model_id,
                json.dumps(clamped),
                body.prompt_append.strip(),
                body.neg_prompt_append.strip(),
                body.anchor_mode,
                body.anchor_strength,
                1 if body.auto_route_enabled else 0,
                json.dumps(body.route_rules or {}),
                body.notes.strip(),
                now,
            ),
        )
        row = conn.execute("SELECT * FROM calibration_presets WHERE id = ?", (pid,)).fetchone()
        return _hydrate_preset(dict(row))


@router.patch("/calibration-presets/{preset_id}")
async def update_calibration_preset(preset_id: str, body: CalibrationPresetUpdateRequest):
    """Update a Calibration Preset's Auto-Route rules, anchor mode, or notes."""
    patch = body.model_dump(exclude_unset=True)
    with db.db_conn() as conn:
        row = conn.execute("SELECT * FROM calibration_presets WHERE id = ?", (preset_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Calibration preset not found")
        sets: List[str] = []
        vals: List[Any] = []
        for k, v in patch.items():
            if k == "auto_route_enabled":
                sets.append("auto_route_enabled = ?")
                vals.append(1 if v else 0)
            elif k == "route_rules":
                sets.append("route_rules_json = ?")
                vals.append(json.dumps(v or {}))
            else:
                sets.append(f"{k} = ?")
                vals.append(v)
        if sets:
            vals.append(preset_id)
            conn.execute(f"UPDATE calibration_presets SET {', '.join(sets)} WHERE id = ?", vals)
        updated = conn.execute("SELECT * FROM calibration_presets WHERE id = ?", (preset_id,)).fetchone()
        return _hydrate_preset(dict(updated))


@router.delete("/calibration-presets/{preset_id}")
async def delete_calibration_preset(preset_id: str):
    with db.db_conn() as conn:
        conn.execute("DELETE FROM calibration_presets WHERE id = ?", (preset_id,))
    return {"deleted": True, "id": preset_id}


@router.post("/projects/{project_id}/calibration-presets/{preset_id}/apply")
async def apply_calibration_preset(project_id: str, preset_id: str, body: ApplyCalibrationPresetRequest):
    """Apply a saved Calibration Preset to selected chunks or project defaults in 1 click."""
    with db.db_conn() as conn:
        prow = conn.execute("SELECT * FROM calibration_presets WHERE id = ?", (preset_id,)).fetchone()
        if not prow:
            raise HTTPException(status_code=404, detail="Calibration preset not found")
        preset = _hydrate_preset(dict(prow))

        if body.scope == "project_defaults":
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            if not proj:
                raise HTTPException(status_code=404, detail="Project not found")
            pipe_cfg = db.parse_json_col(proj.get("pipeline_config_json"), {})
            cal_defaults = dict(pipe_cfg.get("calibrated_defaults") or {})
            cal_defaults[preset["stage"]] = {
                "model_id": preset["model_id"],
                "params": preset["params"],
                "prompt_append": preset["prompt_append"],
                "neg_prompt_append": preset["neg_prompt_append"],
                "preset_id": preset["id"],
            }
            pipe_cfg["calibrated_defaults"] = cal_defaults
            col = "default_image_model" if preset["stage"] == "keyframe" else "default_video_model"
            conn.execute(
                f"UPDATE projects SET {col} = ?, pipeline_config_json = ?, updated_at = ? WHERE id = ?",
                (preset["model_id"], json.dumps(pipe_cfg), db.utc_now(), project_id),
            )
            return {"applied_scope": "project_defaults", "updated_count": 1, "preset": preset}

        if not body.chunk_ids:
            raise HTTPException(status_code=400, detail="chunk_ids required when scope='selected'")

        section = "image" if preset["stage"] == "keyframe" else "video"
        model_col = "image_model_override" if preset["stage"] == "keyframe" else "video_model_override"
        updated_ids: List[str] = []
        for cid in body.chunk_ids:
            crow = conn.execute(
                "SELECT id, params_json, style_prompt_override, style_neg_override, video_prompt_override, video_neg_override FROM chunks WHERE id = ? AND project_id = ?",
                (cid, project_id),
            ).fetchone()
            if not crow:
                continue
            existing_params = db.parse_json_col(crow["params_json"], {})
            merged_sec = dict(existing_params.get(section) or {})
            # Preserve per-chunk seed unless explicitly needed
            for k, v in (preset["params"] or {}).items():
                if k != "seed":
                    merged_sec[k] = v
            if section == "video":
                merged_sec["anchor_mode"] = preset.get("anchor_mode") or merged_sec.get("anchor_mode", "start_only")
                merged_sec["anchor_strength"] = float(preset.get("anchor_strength") or merged_sec.get("anchor_strength", 0.75))
            existing_params[section] = merged_sec
            sets = ["params_json = ?"]
            vals: List[Any] = [json.dumps(existing_params)]
            if body.apply_model:
                sets.append(f"{model_col} = ?")
                vals.append(preset["model_id"])
            if body.apply_prompt_append and preset.get("prompt_append"):
                p_col = "style_prompt_override" if section == "image" else "video_prompt_override"
                cur_p = (crow[p_col] or "").strip()
                if cur_p and preset["prompt_append"].lower() not in cur_p.lower():
                    sets.append(f"{p_col} = ?")
                    vals.append(f"{cur_p} {preset['prompt_append']}".strip())
            if body.apply_prompt_append and preset.get("neg_prompt_append"):
                n_col = "style_neg_override" if section == "image" else "video_neg_override"
                cur_n = (crow[n_col] or "").strip()
                if cur_n and preset["neg_prompt_append"].lower() not in cur_n.lower():
                    sets.append(f"{n_col} = ?")
                    vals.append(f"{preset['neg_prompt_append']}, {cur_n}".strip(", "))
            vals.append(cid)
            conn.execute(f"UPDATE chunks SET {', '.join(sets)} WHERE id = ?", vals)
            updated_ids.append(cid)

        return {
            "applied_scope": "selected",
            "updated_count": len(updated_ids),
            "chunks": _hydrate_chunks(project_id, conn) if len(updated_ids) > 1 else (
                _hydrate_chunks(project_id, conn, updated_ids[0]) if updated_ids else []
            ),
            "preset": preset,
        }


# ---------------------------------------------------------------------------
# Cross-Run Dojo Playbook & Scene-Type Auto-Routing Preview
# ---------------------------------------------------------------------------


@router.get("/projects/{project_id}/dojo/playbook")
async def list_dojo_playbook(project_id: str, stage: Optional[str] = None, model_id: Optional[str] = None):
    with db.db_conn() as conn:
        sql = "SELECT * FROM dojo_lessons WHERE (project_id IS NULL OR project_id = ?)"
        params: List[Any] = [project_id]
        if stage:
            sql += " AND stage = ?"
            params.append(stage)
        if model_id:
            sql += " AND model_id = ?"
            params.append(model_id)
        sql += " ORDER BY created_at DESC LIMIT 120"
        rows = conn.execute(sql, params).fetchall()
        return {"lessons": [_hydrate_lesson(dict(r)) for r in rows]}


@router.post("/projects/{project_id}/dojo/playbook")
async def create_dojo_lesson(project_id: str, body: DojoLessonCreateRequest):
    lid = db.new_id("les")
    now = db.utc_now()
    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO dojo_lessons (
                id, project_id, stage, model_id, scene_type, motion_intensity, anchor_mode,
                outcome, summary, params_snapshot_json, score_delta, best_score, source_session_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '{}', 0.0, 0.0, NULL, ?)
            """,
            (
                lid,
                None if body.global_lesson else project_id,
                body.stage,
                body.model_id,
                body.scene_type,
                body.motion_intensity,
                body.anchor_mode,
                body.outcome,
                body.summary.strip(),
                now,
            ),
        )
        row = conn.execute("SELECT * FROM dojo_lessons WHERE id = ?", (lid,)).fetchone()
        return _hydrate_lesson(dict(row))


@router.delete("/dojo/playbook/{lesson_id}")
async def delete_dojo_lesson(lesson_id: str):
    with db.db_conn() as conn:
        conn.execute("DELETE FROM dojo_lessons WHERE id = ?", (lesson_id,))
    return {"deleted": True, "id": lesson_id}


@router.get("/projects/{project_id}/auto-route-preview")
async def preview_auto_route(project_id: str):
    """Preview which Calibration Preset would auto-route each chunk based on Swimlane 2 analysis."""
    with db.db_conn() as conn:
        chunks = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM chunks WHERE project_id = ? ORDER BY chunk_index ASC",
                (project_id,),
            ).fetchall()
        ]
        an_rows = conn.execute(
            "SELECT chunk_id, scene_type, motion_intensity, mid_chunk_entrances_json FROM chunk_analyses WHERE project_id = ?",
            (project_id,),
        ).fetchall()
        an_by_cid = {}
        for r in an_rows:
            d = dict(r)
            d["mid_chunk_entrances"] = db.parse_json_col(d.get("mid_chunk_entrances_json"), [])
            an_by_cid[d["chunk_id"]] = d

        by_chunk: Dict[str, Any] = {}
        summary_counts: Dict[str, int] = {}
        for ch in chunks:
            if ch.get("video_model_override"):
                continue
            preset = dojo_engine.resolve_auto_route_preset(conn, project_id, "video", ch, an_by_cid.get(ch["id"]))
            if preset:
                by_chunk[ch["id"]] = {
                    "preset_id": preset["id"],
                    "preset_name": preset["name"],
                    "model_id": preset["model_id"],
                    "anchor_mode": preset["anchor_mode"],
                }
                key = f"{preset['name']} ({preset['model_id']})"
                summary_counts[key] = summary_counts.get(key, 0) + 1

        return {"by_chunk": by_chunk, "summary_counts": summary_counts}
