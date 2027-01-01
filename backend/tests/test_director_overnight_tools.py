from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import cut_detector, db, director_actions, dojo_engine, episode_audit, lora_registry, workflows


@pytest.fixture()
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_overnight.db"
    monkeypatch.setattr(db.config, "DB_PATH", db_file)
    monkeypatch.setattr(db.config, "DATABASE_URL", "")
    db.init_db()
    return db_file


def _seed_project(conn) -> tuple[str, str, list[str]]:
    now = db.utc_now()
    pid = "proj_test_w1"
    conn.execute(
        """
        INSERT INTO projects (
            id, name, description, source_mode, work_dir, width, height, effective_fps,
            detector, threshold, min_scene_frames, max_chunk_frames,
            default_image_model, default_video_model, series_name, created_at, updated_at
        ) VALUES (?, 'Test Ep', '', 'local', '/tmp/test_w1', 896, 672, 16.0,
                  'transnetv2', 0.5, 10, 161, 'flux2_dev', 'minimax_h3', 'Chrono Vanguard', ?, ?)
        """,
        (pid, now, now),
    )
    conn.execute(
        "INSERT INTO characters (id, series_name, name, created_at, updated_at) VALUES ('chr_opt', 'Chrono Vanguard', 'Commander Apex', ?, ?)",
        (now, now),
    )
    conn.execute(
        "INSERT INTO character_forms (id, character_id, name, form_type, created_at, updated_at) VALUES ('frm_opt', 'chr_opt', 'Alternate (1)', 'alternate', ?, ?)",
        (now, now),
    )
    cids = []
    for idx in range(4):
        cid = f"chk_t{idx}"
        cids.append(cid)
        conn.execute(
            """
            INSERT INTO chunks (
                id, project_id, chunk_index, scene_index, start_sec, end_sec, duration_sec,
                original_frame_count, wan_length, ltx_length, continuity_mode, processing_policy
            ) VALUES (?, ?, ?, 1, ?, ?, 2.0, 40, 41, 41, ?, 'render')
            """,
            (cid, pid, idx, idx * 2.0, (idx + 1) * 2.0, "independent" if idx != 2 else "chain"),
        )
    return pid, "frm_opt", cids


def test_lora_registry_quality_default_and_custom_registration(isolated_db) -> None:
    assert lora_registry.get_default_turbo_lora_id() == "lightx2v_silver_8s"
    spec = lora_registry.resolve_turbo_lora_spec(None)
    assert spec["id"] == "lightx2v_silver_8s"
    assert spec["steps"] == 8
    assert spec["shift_video"] == 10.0

    # Register a newly dropped custom quality LoRA and verify workflow picks it up dynamically
    lora_registry.upsert_lora_entry(
        filename="MyCustom_H3_FilmLook_v2.safetensors",
        role="quality",
        enabled=True,
        label="My Custom H3 Film Look",
        default_strength=0.55,
    )
    qspec = lora_registry.resolve_quality_lora_spec("mycustom_h3_filmlook_v2")
    assert qspec is not None
    assert qspec["filename"] == "MyCustom_H3_FilmLook_v2.safetensors"

    g = workflows.build_minimax_h3_workflow(
        src_video_rel="in.mp4",
        ref_image_rels=["kf.png"],
        prompt_text="vfx_edit: <Picture 1>",
        output_prefix="out",
        quality_lora="mycustom_h3_filmlook_v2",
        quality_lora_strength=0.55,
    )
    assert g["7q"]["inputs"]["lora_name"] == "MyCustom_H3_FilmLook_v2.safetensors"
    assert g["7q"]["inputs"]["strength_model"] == 0.55

    # Reject path traversal filenames
    with pytest.raises(ValueError):
        lora_registry.upsert_lora_entry(filename="../evil.safetensors", role="quality", enabled=True)


def test_cut_detector_pinpoints_interior_cut_and_head_sliver() -> None:
    # 1) Interior hard cut at f=20 (dark blue scene -> bright orange scene)
    scene_a = np.full((64, 64, 3), (20, 30, 160), dtype=np.uint8)
    scene_b = np.full((64, 64, 3), (235, 140, 20), dtype=np.uint8)
    frames_cut = [scene_a.copy() for _ in range(20)] + [scene_b.copy() for _ in range(20)]
    res_cut = cut_detector.analyze_frames_for_cuts(frames_cut, fps=16.0)
    assert res_cut["recommended_action"] == "split_chunk"
    assert res_cut["top_spike"]["frame_idx"] == 20
    assert res_cut["top_spike"]["confidence"] == "high"

    # 2) Stray 6-frame head sliver (matches #179 f=0..5 -> cut at f=6)
    frames_sliver = [scene_a.copy() for _ in range(6)] + [scene_b.copy() for _ in range(34)]
    res_sliv = cut_detector.analyze_frames_for_cuts(frames_sliver, fps=16.0)
    assert res_sliv["recommended_action"] == "shift_to_prev"
    assert res_sliv["head_sliver"]["frame_idx"] == 6
    assert res_sliv["head_sliver"]["shift_frames"] == 6
    assert res_sliv["head_sliver"]["confidence"] == "high"

    # 3) Smooth gradual fade -> no high-confidence hard cut
    smooth = [np.full((64, 64, 3), min(255, i * 4), dtype=np.uint8) for i in range(30)]
    res_smooth = cut_detector.analyze_frames_for_cuts(smooth, fps=16.0)
    assert res_smooth["recommended_action"] == "none"


def test_episode_audit_and_quality_lora_routing(isolated_db) -> None:
    assert episode_audit.recommend_h3_quality_lora("vehicle_or_ship", "moderate", "") == ("motion_combat", 0.40)
    assert episode_audit.recommend_h3_quality_lora("character_shot", "high", "laser battle") == ("motion_combat", 0.40)
    assert episode_audit.recommend_h3_quality_lora("empty_environment", "minimal", "rocky canyon") == ("cinematic_v1", 0.45)
    assert episode_audit.recommend_h3_quality_lora("character_shot", "minimal", "close up dialogue") == ("none", 0.45)

    now = db.utc_now()
    with db.db_conn() as conn:
        pid, _, cids = _seed_project(conn)
        # c0: rendered with legacy wan22_vace + open critical drift
        conn.execute(
            "INSERT INTO keyframe_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) VALUES ('k0', ?, 1, 'flux2_dev', '/tmp/k0.png', 1, ?)",
            (cids[0], now),
        )
        conn.execute(
            "INSERT INTO video_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) VALUES ('v0', ?, 1, 'wan22_vace', '/tmp/v0.mp4', 1, ?)",
            (cids[0], now),
        )
        conn.execute(
            "INSERT INTO drift_markers (id, project_id, chunk_id, chunk_index, severity, drift_score, failure_pattern, diagnosis, status, created_at, updated_at) VALUES ('dm0', ?, ?, 0, 'critical', 0.72, 'anchor_drift', 'drifted', 'open', ?, ?)",
            (pid, cids[0], now, now),
        )
        # c1: unrendered with active KF -> ready_to_render
        conn.execute(
            "INSERT INTO keyframe_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) VALUES ('k1', ?, 1, 'frontier_nano_banana', '/tmp/k1.png', 1, ?)",
            (cids[1], now),
        )
        # c2: unrendered chain chunk without KF -> chain_pending
        # c3: unrendered independent chunk without KF -> missing_kf_non_chain
        aud = episode_audit.audit_episode_quality(conn, pid)

    s = aud["summary"]
    assert s["render_policy_chunks"] == 4
    assert s["with_video"] == 1
    assert s["ready_to_render_count"] == 1
    assert s["chain_pending_count"] == 1
    assert s["missing_kf_non_chain_count"] == 1
    assert s["critical_drift_count"] == 1
    assert s["legacy_wan22_count"] == 1
    assert "EPISODE QUALITY AUDIT" in episode_audit.format_audit_for_director(aud)


def test_director_actions_wave1_validation_and_schema(isolated_db) -> None:
    assert "properties" in director_actions.DIRECTOR_CHAT_SCHEMA
    with db.db_conn() as conn:
        pid, fid, cids = _seed_project(conn)
        plan = director_actions.normalize_plan(
            conn,
            pid,
            cids[0],
            [
                {"type": "assign_chunk_characters", "chunk_id": cids[0], "form_ids": [fid]},
                {"type": "detect_chunk_cuts", "chunk_id": cids[0]},
                {"type": "queue_batch_keyframes", "batch_mode": "all_ungenerated", "model_id": "frontier_nano_banana"},
                {"type": "queue_batch_videos", "batch_mode": "all_unrendered", "model_id": "minimax_h3", "auto_route_quality_lora": True},
                {"type": "launch_dojo_ab", "chunk_ids": [cids[0], cids[1]], "dojo_stage": "video", "model_id": "minimax_h3"},
            ],
        )
        assert len(plan) == 5
        assert [c["type"] for c in plan] == [
            "assign_chunk_characters",
            "detect_chunk_cuts",
            "queue_batch_keyframes",
            "queue_batch_videos",
            "launch_dojo_ab",
        ]


def test_dojo_frontier_score_graduation_margin_gate(isolated_db) -> None:
    now = db.utc_now()
    with db.db_conn() as conn:
        pid, _, cids = _seed_project(conn)

        def _make_session(sid: str, scores: list[float]) -> None:
            conn.execute(
                "INSERT INTO dojo_sessions (id, project_id, name, mode, stage, status, chunk_ids_json, config_json, summary_json, astra_calls_used, created_at) VALUES (?, ?, 'LoRA AB', 'matrix_sweep', 'video', 'completed', ?, '{}', '{}', 1, ?)",
                (sid, pid, json.dumps([cids[0]]), now),
            )
            for i, sc in enumerate(scores):
                conn.execute(
                    "INSERT INTO dojo_trials (id, session_id, stage, iteration_index, variant_label, model_id, params_json, outputs_json, local_metrics_json, astra_scores_json, weighted_score, created_at) VALUES (?, ?, 'video', ?, ?, 'minimax_h3', ?, '[]', '{}', '{}', ?, ?)",
                    (f"{sid}_t{i}", sid, i, f"Var {i}", json.dumps({"turbo_lora": "lightx2v_silver_8s", "quality_lora": "motion_combat" if i > 0 else "none"}), sc, now),
                )

        # Case 1: Below 7.5 threshold -> rejected
        _make_session("dojo_low", [6.2, 7.4])
        r1 = dojo_engine.evaluate_and_graduate_dojo_session(conn, "dojo_low", min_frontier_score=7.5, min_margin=0.5)
        assert r1["graduated"] is False

        # Case 2: Above 7.5 but margin +0.3 < +0.5 -> rejected
        _make_session("dojo_tight", [7.5, 7.8])
        r2 = dojo_engine.evaluate_and_graduate_dojo_session(conn, "dojo_tight", min_frontier_score=7.5, min_margin=0.5)
        assert r2["graduated"] is False

        # Case 3: Above 7.5 AND margin +0.6 >= +0.5 -> graduated!
        _make_session("dojo_win", [7.5, 8.1])
        r3 = dojo_engine.evaluate_and_graduate_dojo_session(conn, "dojo_win", min_frontier_score=7.5, min_margin=0.5)
        assert r3["graduated"] is True
        assert r3["winner_frontier_score"] == 8.1
        assert r3["margin"] == 0.6
        assert r3["preset_id"] is not None
