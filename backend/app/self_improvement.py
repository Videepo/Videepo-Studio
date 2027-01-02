from __future__ import annotations

import json
import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import characters_service, config, db, escalation_engine, lora_trainer


def bank_training_pair(
    conn,
    *,
    series_name: str,
    source_path: str,
    target_path: str,
    pair_kind: str = "keyframe",
    project_id: Optional[str] = None,
    chunk_id: Optional[str] = None,
    form_id: Optional[str] = None,
    view_angle: str = "three_quarter",
    caption: str = "",
    quality_score: float = 8.5,
    origin_model: str = "",
) -> Optional[Dict[str, Any]]:
    """
    Idempotently bank an approved `(Stylized Source -> Photoreal Target)` training pair in `training_pairs`
    for closed-loop local LoRA / style distillation.
    """
    if not source_path or not target_path:
        return None
    sp = Path(source_path)
    tp = Path(target_path)
    if not sp.is_file() or not tp.is_file():
        return None

    sname = (series_name or "").strip() or "Default Series"
    existing = conn.execute(
        "SELECT * FROM training_pairs WHERE target_path = ? LIMIT 1",
        (str(tp),),
    ).fetchone()
    now = db.utc_now()
    if existing:
        conn.execute(
            "UPDATE training_pairs SET quality_score = MAX(quality_score, ?), caption = COALESCE(NULLIF(?, ''), caption) WHERE id = ?",
            (float(quality_score), caption.strip(), existing["id"]),
        )
        return dict(conn.execute("SELECT * FROM training_pairs WHERE id = ?", (existing["id"],)).fetchone())

    pair_id = db.new_id("tpr")
    conn.execute(
        """
        INSERT INTO training_pairs (
            id, series_name, project_id, chunk_id, form_id, pair_kind, view_angle,
            source_path, target_path, caption, quality_score, origin_model, used_in_lora, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
        """,
        (
            pair_id,
            sname,
            project_id,
            chunk_id,
            form_id,
            pair_kind,
            view_angle,
            str(sp),
            str(tp),
            caption.strip()[:600],
            round(float(quality_score), 2),
            origin_model.strip(),
            now,
        ),
    )
    return dict(conn.execute("SELECT * FROM training_pairs WHERE id = ?", (pair_id,)).fetchone())


def harvest_approved_pairs_for_project(conn, project_id: str) -> Dict[str, Any]:
    """
    Scan a project (+ its Series Vault Character Sheets) and bank all user-favorited,
    Frontier-rescued, or high-QA (>= 8.2) `(Source -> Target)` pairs automatically.
    """
    series_name = characters_service.get_project_series_name(conn, project_id)
    banked_keyframes = 0
    banked_sheets = 0

    # 1. Harvest favorited or Frontier-rescued keyframes
    kf_rows = conn.execute(
        """
        SELECT kt.*, c.source_keyframe_path, c.id AS cid
        FROM keyframe_takes kt
        JOIN chunks c ON c.id = kt.chunk_id
        WHERE c.project_id = ?
          AND kt.is_active = 1
          AND (kt.is_favorite = 1 OR kt.source_type IN ('frontier', 'direct_override'))
        """,
        (project_id,),
    ).fetchall()
    for kr in kf_rows:
        f_row = conn.execute(
            "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC LIMIT 1",
            (kr["cid"],),
        ).fetchone()
        res = bank_training_pair(
            conn,
            series_name=series_name,
            project_id=project_id,
            chunk_id=kr["cid"],
            form_id=f_row["form_id"] if f_row else None,
            pair_kind="keyframe",
            source_path=kr["source_keyframe_path"] or "",
            target_path=kr["file_path"] or "",
            caption=kr["prompt_used"] or "",
            quality_score=9.0 if kr["is_favorite"] else 8.6,
            origin_model=kr["model_id"] or "",
        )
        if res:
            banked_keyframes += 1

    # 2. Harvest Character Form Target Style Bank views paired with matching Source Bank views
    form_rows = conn.execute(
        """
        SELECT cf.id AS form_id, cf.name AS form_name, cf.target_description, c.name AS char_name
        FROM character_forms cf
        JOIN characters c ON c.id = cf.character_id
        WHERE lower(c.series_name) = lower(?)
        """,
        (series_name,),
    ).fetchall()
    for fr in form_rows:
        fid = fr["form_id"]
        m_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM character_media WHERE form_id = ? AND is_sheet = 0 ORDER BY is_primary DESC, created_at DESC",
                (fid,),
            ).fetchall()
        ]
        srcs = [m for m in m_rows if m["bank"] == "source" and m.get("file_path") and Path(m["file_path"]).is_file()]
        tgts = [m for m in m_rows if m["bank"] == "target" and m.get("file_path") and Path(m["file_path"]).is_file()]
        if not srcs or not tgts:
            continue
        for tm in tgts:
            ang = (tm.get("view_angle") or "three_quarter").lower()
            sm = next((s for s in srcs if (s.get("view_angle") or "").lower() == ang), srcs[0])
            cap = f"{fr['char_name']} ({fr['form_name']}), {ang.replace('_', ' ')} view, {fr['target_description'] or ''}".strip(", ")
            res = bank_training_pair(
                conn,
                series_name=series_name,
                project_id=project_id,
                form_id=fid,
                pair_kind="character_view",
                view_angle=ang,
                source_path=sm["file_path"],
                target_path=tm["file_path"],
                caption=cap,
                quality_score=9.2 if tm.get("is_primary") else 8.5,
                origin_model=tm.get("origin_model") or tm.get("origin") or "flux2_dev",
            )
            if res:
                banked_sheets += 1

    return {
        "series_name": series_name,
        "banked_keyframes": banked_keyframes,
        "banked_character_views": banked_sheets,
    }


def get_self_improvement_status(conn, project_id: str) -> Dict[str, Any]:
    """
    Summarize local flywheel readiness for a series:
      - Total banked `(Source -> Target)` pairs
      - Character forms ready for automatic LoRA distillation (`>= 5` distinct views or `>= 8` target images)
      - Local trainer installation status (`ai-toolkit` / `musubi-tuner`)
    """
    series_name = characters_service.get_project_series_name(conn, project_id)
    harvest_approved_pairs_for_project(conn, project_id)

    agg = conn.execute(
        """
        SELECT
            COUNT(*) AS total_pairs,
            COALESCE(SUM(CASE WHEN pair_kind = 'keyframe' THEN 1 ELSE 0 END), 0) AS keyframe_pairs,
            COALESCE(SUM(CASE WHEN pair_kind = 'character_view' THEN 1 ELSE 0 END), 0) AS character_pairs
        FROM training_pairs
        WHERE lower(series_name) = lower(?)
        """,
        (series_name,),
    ).fetchone()

    form_rows = conn.execute(
        """
        SELECT cf.id, cf.name AS form_name, cf.lora_flux_name, cf.lora_video_name, c.name AS char_name
        FROM character_forms cf
        JOIN characters c ON c.id = cf.character_id
        WHERE lower(c.series_name) = lower(?)
        ORDER BY c.name ASC, cf.name ASC
        """,
        (series_name,),
    ).fetchall()

    ready_forms: List[Dict[str, Any]] = []
    for fr in form_rows:
        t_rows = conn.execute(
            "SELECT view_angle, file_path FROM character_media WHERE form_id = ? AND bank = 'target' AND is_sheet = 0",
            (fr["id"],),
        ).fetchall()
        valid = [r for r in t_rows if r["file_path"] and Path(r["file_path"]).is_file()]
        distinct_angles = len({(r["view_angle"] or "").lower() for r in valid})
        is_ready = len(valid) >= 8 or distinct_angles >= 5
        if is_ready or len(valid) >= 3:
            ready_forms.append(
                {
                    "form_id": fr["id"],
                    "character_name": fr["char_name"],
                    "form_name": fr["form_name"],
                    "target_view_count": len(valid),
                    "distinct_angles": distinct_angles,
                    "ready_for_distillation": is_ready,
                    "has_flux_lora": bool(fr["lora_flux_name"]),
                    "has_video_lora": bool(fr["lora_video_name"]),
                }
            )

    keyframe_pairs = int(agg["keyframe_pairs"] if agg else 0)
    total_char_target_views = sum(int(f["target_view_count"]) for f in ready_forms)
    taste_rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT id, form_type, view_angle, character_name, reason_tag, positive_rule, negative_rule, weight, updated_at
            FROM taste_lessons
            WHERE lower(series_name) = lower(?)
            ORDER BY weight DESC, updated_at DESC
            LIMIT 12
            """,
            (series_name,),
        ).fetchall()
    ]
    taste_count = int(
        conn.execute("SELECT COUNT(*) FROM taste_lessons WHERE lower(series_name) = lower(?)", (series_name,)).fetchone()[0]
    )
    pref_count = int(
        conn.execute("SELECT COUNT(*) FROM preference_pairs WHERE lower(series_name) = lower(?)", (series_name,)).fetchone()[0]
    )
    series_loras = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM series_lora_adapters WHERE lower(series_name) = lower(?) ORDER BY updated_at DESC",
            (series_name,),
        ).fetchall()
    ]
    from . import splat_pose

    return {
        "series_name": series_name,
        "total_pairs": int(agg["total_pairs"] if agg else 0),
        "keyframe_pairs": keyframe_pairs,
        "character_pairs": int(agg["character_pairs"] if agg else 0),
        "series_target_views_count": total_char_target_views,
        "series_style_lora_ready": total_char_target_views >= 20 or keyframe_pairs >= 25,
        "series_style_lora_target": 20,
        "taste_lessons_count": taste_count,
        "taste_lessons": taste_rows,
        "preference_pairs_count": pref_count,
        "dpo_ready": pref_count >= 15,
        "dpo_target": 15,
        "series_loras": series_loras,
        "splat_capabilities": splat_pose.detect_splat_and_pose_capabilities(),
        "forms": ready_forms,
        "trainers": lora_trainer.get_trainer_status(),
    }


async def prepare_or_queue_idle_lora_distillation(
    project_id: str,
    *,
    form_id: Optional[str] = None,
    target_model: str = "flux2_dev",
    queue_if_idle: bool = True,
    job_manager: Any = None,
) -> Dict[str, Any]:
    """
    Materialize an `ai-toolkit` / `musubi-tuner` dataset + config from banked Target views,
    and automatically queue a background `train_lora` job ONLY when the GPU queue is idle
    and the local trainer is installed.
    """
    with db.db_conn() as conn:
        status = get_self_improvement_status(conn, project_id)
        candidates = [f for f in status["forms"] if (form_id and f["form_id"] == form_id) or (not form_id and f["ready_for_distillation"] and not f["has_flux_lora"])]
        if not candidates:
            return {
                "prepared": False,
                "queued": False,
                "reason": "No eligible Character Form has >= 5 distinct angles / >= 8 target views without an active LoRA yet.",
            }
        chosen = candidates[0]
        fid = chosen["form_id"]
        slug = "".join(ch if ch.isalnum() else "_" for ch in status["series_name"].lower()).strip("_") or "default_series"
        distill_dir = config.PROJECTS_DIR / "_character_vault" / slug / fid / "auto_lora_bundle"
        ds_info = lora_trainer.materialize_form_dataset(conn, fid, distill_dir / "dataset")
        cfg_dict = lora_trainer.build_ai_toolkit_config(
            run_name=f"vdp_{ds_info['slug']}_{target_model}",
            dataset_dir=Path(ds_info["dataset_dir"]),
            output_dir=distill_dir / "output",
            target_model=target_model,
            trigger_word=ds_info["trigger"],
        )
        cfg_yaml = distill_dir / "ai_toolkit_config.yaml"
        cfg_yaml.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

        active_jobs_row = conn.execute(
            "SELECT COUNT(*) AS n FROM jobs WHERE status IN ('running', 'queued')"
        ).fetchone()
        gpu_is_idle = int(active_jobs_row["n"] or 0) == 0

    trainer_stat = status["trainers"]
    trainer_ready = (
        bool(trainer_stat["ai_toolkit"]["installed"])
        if target_model in lora_trainer.IMAGE_LORA_MODELS
        else bool(trainer_stat["musubi_tuner"]["installed"])
    )

    queued_job = None
    if queue_if_idle and gpu_is_idle and trainer_ready and job_manager is not None:
        queued_job = await job_manager.enqueue_job(
            project_id=project_id,
            job_type="train_lora",
            model_id=target_model,
            stage_label=f"Idle-GPU LoRA Distillation: {chosen['character_name']} — {chosen['form_name']}",
            payload={
                "form_id": fid,
                "target_model": target_model,
                "steps": 1000,
                "rank": 16,
                "learning_rate": 1e-4,
                "resolution": 1024,
                "trigger_word": ds_info["trigger"],
                "auto_bind": True,
            },
        )

    return {
        "prepared": True,
        "form_id": fid,
        "character_name": chosen["character_name"],
        "form_name": chosen["form_name"],
        "dataset_dir": ds_info["dataset_dir"],
        "config_path": str(cfg_yaml),
        "image_count": ds_info["image_count"],
        "gpu_was_idle": gpu_is_idle,
        "trainer_installed": trainer_ready,
        "queued": queued_job is not None,
        "job": queued_job,
    }


def evaluate_micro_dojo_gate(
    conn,
    project_id: str,
    chunk_ids: Sequence[str],
    *,
    baseline_scores: Optional[Dict[str, float]] = None,
    min_improvement: float = 0.15,
) -> Dict[str, Any]:
    """
    2-Trial Deterministic Micro-Dojo Validation Gate:
    Benchmarks up to 2 reference shots using `evaluate_local_shot_qa` (`warp_error`,
    `DINOv2 identity cosine`, `flicker_std`, `sharpness_10`) and only graduates a candidate
    LoRA or preset if mean perceptual quality improves by `>= min_improvement` with no
    individual shot regressing by more than `0.25`.
    """
    clean_ids = [str(c).strip() for c in dict.fromkeys(chunk_ids) if str(c).strip()][:2]
    if not clean_ids:
        rows = conn.execute(
            """
            SELECT c.id FROM chunks c
            JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1
            WHERE c.project_id = ?
            ORDER BY c.chunk_index ASC LIMIT 2
            """,
            (project_id,),
        ).fetchall()
        clean_ids = [r["id"] for r in rows]

    if not clean_ids:
        return {"graduated": False, "reason": "Need at least 1 rendered reference chunk for Micro-Dojo validation.", "shots": []}

    shots: List[Dict[str, Any]] = []
    cand_vals: List[float] = []
    base_vals: List[float] = []
    min_delta = 999.0

    for cid in clean_ids:
        qa = escalation_engine.evaluate_local_shot_qa(conn, cid)
        c_score = float(qa["composite_score"])
        b_score = float((baseline_scores or {}).get(cid, 7.2))
        delta = round(c_score - b_score, 3)
        min_delta = min(min_delta, delta)
        cand_vals.append(c_score)
        base_vals.append(b_score)
        shots.append(
            {
                "chunk_id": cid,
                "chunk_index": qa["chunk_index"],
                "baseline_score": round(b_score, 2),
                "candidate_score": round(c_score, 2),
                "delta": delta,
                "metrics": qa["metrics"],
            }
        )

    mean_cand = round(sum(cand_vals) / len(cand_vals), 3)
    mean_base = round(sum(base_vals) / len(base_vals), 3)
    mean_delta = round(mean_cand - mean_base, 3)
    graduated = bool(mean_delta >= min_improvement and min_delta >= -0.25)

    return {
        "graduated": graduated,
        "baseline_mean": mean_base,
        "candidate_mean": mean_cand,
        "mean_delta": mean_delta,
        "min_shot_delta": round(min_delta, 3),
        "shots": shots,
        "reason": (
            f"Graduated (+{mean_delta:.2f} mean perceptual score across {len(shots)} reference shot(s))."
            if graduated
            else f"Held back (delta {mean_delta:+.2f} < +{min_improvement:.2f} required or shot regression detected)."
        ),
    }


def prepare_series_style_lora_bundle(
    conn: Any,
    project_id: str,
    *,
    target_model: str = "flux2_dev",
    min_images: int = 8,
) -> Dict[str, Any]:
    """
    Tier 4: Materialize ONE unified Series Style LoRA dataset + `ai-toolkit` config across ALL approved
    character Target Bank views in the series so local FLUX.2 learns the show's exact target aesthetic
    (e.g. Chrono Vanguard -> cinematic VFX photoreal studio look) natively without Frontier calls!
    """
    import shutil

    series_name = characters_service.get_project_series_name(conn, project_id)
    slug = "".join(ch if ch.isalnum() else "_" for ch in series_name.lower()).strip("_") or "default_series"
    trigger = f"vdp_{slug}_style"

    rows = conn.execute(
        """
        SELECT cm.id, cm.file_path, cm.view_angle, cm.quality_score,
               cf.name AS form_name, cf.form_type, cf.target_description,
               c.name AS char_name, COALESCE(c.entity_category, 'character') AS entity_category
        FROM character_media cm
        JOIN character_forms cf ON cf.id = cm.form_id
        JOIN characters c ON c.id = cf.character_id
        WHERE lower(c.series_name) = lower(?)
          AND COALESCE(c.entity_category, 'character') = 'character'
          AND lower(COALESCE(cf.form_type, '')) NOT IN ('accessory', 'ship', 'base', 'prop', 'weapon')
          AND cm.bank = 'target'
          AND cm.is_sheet = 0
          AND (cm.quality_score IS NULL OR cm.quality_score >= 7.0)
        ORDER BY c.name ASC, cf.name ASC, cm.is_primary DESC, cm.created_at DESC
        """,
        (series_name,),
    ).fetchall()
    _EXCLUDE_NAME_TOKENS = ("ship", "base", "turret", "exterior", "bridge", "corridor", "accessory", "weapon", "blaster", "gun", "pod", "prop")
    valid = [
        dict(r)
        for r in rows
        if r["file_path"]
        and Path(r["file_path"]).is_file()
        and not any(tok in f"{r['char_name']} {r['form_name']}".lower() for tok in _EXCLUDE_NAME_TOKENS)
    ]
    if len(valid) < min_images:
        return {
            "prepared": False,
            "series_name": series_name,
            "image_count": len(valid),
            "reason": f"Need at least {min_images} approved character target views across {series_name} (currently {len(valid)}).",
        }

    bundle_dir = config.PROJECTS_DIR / "_character_vault" / slug / "_series_style_lora"
    ds_dir = bundle_dir / "dataset"
    out_dir = bundle_dir / "output"
    ds_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clear stale dataset files before refreshing
    for old_f in ds_dir.iterdir():
        if old_f.is_file():
            old_f.unlink(missing_ok=True)

    copied = 0
    for idx, item in enumerate(valid):
        src_p = Path(item["file_path"])
        stem = f"{idx:03d}_{item['id']}"
        dst_img = ds_dir / f"{stem}{src_p.suffix or '.png'}"
        shutil.copy2(src_p, dst_img)
        ang = (item.get("view_angle") or "three_quarter").replace("_", " ")
        desc = (item.get("target_description") or "").strip()
        cap = f"{trigger}, cinematic studio character turnaround ({ang}) of {item['char_name']} {item['form_name']}. {desc}".strip()
        (ds_dir / f"{stem}.txt").write_text(cap, encoding="utf-8")
        copied += 1

    run_name = f"vdp_{slug}_series_style_{target_model}"
    cfg_dict = lora_trainer.build_ai_toolkit_config(
        run_name=run_name,
        dataset_dir=ds_dir,
        output_dir=out_dir,
        target_model=target_model,
        trigger_word=trigger,
        steps=1200,
        rank=16,
    )
    cfg_yaml = bundle_dir / "ai_toolkit_series_style.yaml"
    cfg_yaml.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

    now = db.utc_now()
    existing = conn.execute(
        "SELECT id FROM series_lora_adapters WHERE lower(series_name) = lower(?) AND lora_type = 'series_style' LIMIT 1",
        (series_name,),
    ).fetchone()
    if existing:
        lid = existing["id"]
        conn.execute(
            """
            UPDATE series_lora_adapters
            SET lora_name = ?, dataset_dir = ?, config_path = ?, trigger_word = ?, image_count = ?, status = 'dataset_ready', updated_at = ?
            WHERE id = ?
            """,
            (run_name, str(ds_dir), str(cfg_yaml), trigger, copied, now, lid),
        )
    else:
        lid = db.new_id("slora")
        conn.execute(
            """
            INSERT INTO series_lora_adapters (
                id, series_name, lora_type, lora_name, lora_path, dataset_dir, config_path,
                trigger_word, strength, image_count, status, created_at, updated_at
            ) VALUES (?, ?, 'series_style', ?, '', ?, ?, ?, 0.75, ?, 'dataset_ready', ?, ?)
            """,
            (lid, series_name, run_name, str(ds_dir), str(cfg_yaml), trigger, copied, now, now),
        )

    return {
        "prepared": True,
        "adapter_id": lid,
        "series_name": series_name,
        "trigger_word": trigger,
        "image_count": copied,
        "dataset_dir": str(ds_dir),
        "config_path": str(cfg_yaml),
        "trainers": lora_trainer.get_trainer_status(),
    }


def export_dpo_preference_dataset(conn: Any, project_id: str) -> Dict[str, Any]:
    """
    Tier 4: Export all logged `(winner_path, loser_path, prompt_used, reason_tag)` pairs for
    this series into `_character_vault/<series>/_dpo_dataset/pairs.jsonl` for Diffusion-DPO LoRA training.
    """
    import json

    series_name = characters_service.get_project_series_name(conn, project_id)
    slug = "".join(ch if ch.isalnum() else "_" for ch in series_name.lower()).strip("_") or "default_series"
    rows = conn.execute(
        "SELECT * FROM preference_pairs WHERE lower(series_name) = lower(?) ORDER BY created_at DESC",
        (series_name,),
    ).fetchall()
    valid = [
        dict(r)
        for r in rows
        if r["winner_path"] and r["loser_path"] and Path(r["winner_path"]).is_file() and Path(r["loser_path"]).is_file()
    ]
    out_dir = config.PROJECTS_DIR / "_character_vault" / slug / "_dpo_dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "pairs.jsonl"
    lines = [
        json.dumps(
            {
                "id": r["id"],
                "form_type": r["form_type"],
                "view_angle": r["view_angle"],
                "winner_path": r["winner_path"],
                "loser_path": r["loser_path"],
                "prompt": r["prompt_used"],
                "reason_tag": r["reason_tag"],
                "source_action": r["source_action"],
            },
            ensure_ascii=False,
        )
        for r in valid
    ]
    jsonl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {
        "exported": True,
        "series_name": series_name,
        "pair_count": len(valid),
        "jsonl_path": str(jsonl_path),
    }
