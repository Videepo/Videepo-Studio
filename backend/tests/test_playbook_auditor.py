"""Offline unit tests for Playbook Scout (Pass 1) and 2-Stage Calibrated Render Auditor (Pass 2) (v0.9.15)."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config, db, frontier, playbook_auditor


def _write_clip(path: Path, color: tuple[int, int, int], count: int = 8) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (64, 48))
    assert writer.isOpened()
    for i in range(count):
        frame = np.full((48, 64, 3), color, dtype=np.uint8)
        cv2.circle(frame, (10 + i * 5, 24), 4, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


@pytest.fixture
def audit_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VIDEEPO_DATABASE_URL", raising=False)
    monkeypatch.setattr(config, "DATABASE_URL", "")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "studio.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    playbook_auditor._AUDIT_STATE.clear()
    db.init_db()

    src1 = tmp_path / "c1_src.avi"
    ren1 = tmp_path / "c1_ren.avi"
    src2 = tmp_path / "c2_src.avi"
    ren2 = tmp_path / "c2_ren.avi"
    _write_clip(src1, (30, 80, 30))
    _write_clip(ren1, (40, 90, 40))
    _write_clip(src2, (80, 40, 30))
    _write_clip(ren2, (250, 250, 250))

    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO projects (id, name, series_name, owner_user_id, work_dir, width, height, created_at, updated_at)
            VALUES ('p1', 'Chrono Vanguard S01E01', 'Chrono Vanguard', 'u1', ?, 64, 48, 'now', 'now')
            """,
            (str(tmp_path),),
        )
        conn.execute(
            """
            INSERT INTO chunks (
                id, project_id, chunk_index, scene_index, start_sec, end_sec,
                duration_sec, original_frame_count, wan_length, ltx_length, source_clip_raw_path
            ) VALUES
                ('c1', 'p1', 1, 1, 0, 1.0, 1.0, 8, 9, 9, ?),
                ('c2', 'p1', 2, 1, 1.0, 2.0, 1.0, 8, 9, 9, ?)
            """,
            (str(src1), str(src2)),
        )
        conn.execute(
            """
            INSERT INTO video_takes (id, chunk_id, version, model_id, file_path, is_active, created_at)
            VALUES
                ('vt1', 'c1', 1, 'minimax_h3', ?, 1, 'now'),
                ('vt2', 'c2', 1, 'minimax_h3', ?, 1, 'now')
            """,
            (str(ren1), str(ren2)),
        )
        conn.execute(
            """
            INSERT INTO series_lessons (
                id, owner_user_id, series_name, category, tags_json, title, lesson_text,
                confidence, use_count, status, created_at, updated_at
            ) VALUES (
                'sls_existing', 'u1', 'Chrono Vanguard', 'vfx_layer', '["laser"]',
                'Existing Lesson Title', 'Already saved.', 0.9, 0, 'active', 'now', 'now'
            )
            """
        )
    return tmp_path


def test_pass1_playbook_scout_deduplicates_and_auto_saves(audit_env, monkeypatch):
    async def fake_wake(vurl, vmodel, curl=""):
        return "qwen3-vl-test"

    async def fake_vllm(client, vurl, served, prompt, image_b64=None, max_tokens=260):
        return {
            "has_vfx_or_action": True,
            "vfx_kind": "projectile_orb",
            "vfx_details": "Detached orange orb fired upward",
            "characters": ["Swiftrunner Primary"],
            "env": "green_meadow",
            "camera_note": "static_or_normal",
        }

    async def fake_frontier(prompt, schema, image_paths):
        return {
            "lessons": [
                {
                    "title": "Existing Lesson Title",
                    "category": "vfx_layer",
                    "tags": ["laser"],
                    "lesson_text": "Duplicate should be skipped.",
                },
                {
                    "title": "Unlit Barrel Rule for Projectiles",
                    "category": "vfx_layer",
                    "tags": ["projectile", "swiftrunner"],
                    "lesson_text": "Keep gun barrel unlit and describe detached glowing orb.",
                },
            ]
        }

    monkeypatch.setattr(playbook_auditor, "ensure_local_vllm_awake", fake_wake)
    monkeypatch.setattr(playbook_auditor, "_call_local_vllm_json", fake_vllm)
    monkeypatch.setattr(frontier, "get_frontier_settings", lambda: {"api_key": "fake"})
    monkeypatch.setattr(frontier, "run_frontier_vision_director", fake_frontier)

    st = asyncio.run(
        playbook_auditor.run_playbook_scout("p1", use_frontier_synthesis=True, auto_save=True)
    )
    assert st["status"] == "completed"
    assert st["scanned"] == 2
    assert st["vfx_counts"]["projectile_orb"] == 2
    assert len(st["proposed_lessons"]) == 1
    assert st["proposed_lessons"][0]["title"] == "Unlit Barrel Rule for Projectiles"
    assert len(st["saved_lesson_ids"]) == 1

    with db.db_conn() as conn:
        rows = conn.execute("SELECT title FROM series_lessons WHERE series_name='Chrono Vanguard'").fetchall()
        titles = {r["title"] for r in rows}
    assert "Unlit Barrel Rule for Projectiles" in titles


def test_pass2_two_stage_render_audit_filters_false_positives(audit_env, monkeypatch):
    async def fake_wake(vurl, vmodel, curl=""):
        return "qwen3-vl-test"

    call_n = {"i": 0}

    async def fake_vllm(client, vurl, served, prompt, image_b64=None, max_tokens=260):
        call_n["i"] += 1
        # Stage 1 flags both chunks at sev=5 (simulating local over-flagging)
        return {
            "verdict": "fix",
            "severity": 5,
            "defects": ["character_drift"],
            "evidence": "Local pre-filter flagged potential issue",
            "recommended_fix": "Check render",
        }

    async def fake_frontier(prompt, schema, image_paths):
        # Stage 2 dismisses c0001 (false positive) and confirms c0002 (real whiteout flash)
        fname = image_paths[0].name
        if "0001" in fname:
            return {
                "confirmed": False,
                "severity": 1,
                "defects": [],
                "evidence": "Intentional biomechanical style upgrade; matches source cleanly.",
                "recommended_fix": "",
            }
        return {
            "confirmed": True,
            "severity": 5,
            "defects": ["lighting_or_exposure_drift"],
            "evidence": "f0 collapses into a blinding white flash.",
            "recommended_fix": "Re-roll with reverse_pass=true anchored to fLast.",
        }

    monkeypatch.setattr(playbook_auditor, "ensure_local_vllm_awake", fake_wake)
    monkeypatch.setattr(playbook_auditor, "_call_local_vllm_json", fake_vllm)
    monkeypatch.setattr(frontier, "get_frontier_settings", lambda: {"api_key": "fake"})
    monkeypatch.setattr(frontier, "run_frontier_vision_director", fake_frontier)

    st = asyncio.run(
        playbook_auditor.run_two_stage_render_audit("p1", min_stage1_severity=5, use_frontier_stage2=True)
    )
    assert st["status"] == "completed"
    assert st["stage1_scanned"] == 2
    assert st["stage1_flagged"] == 2
    assert st["stage2_used_frontier"] is True
    assert st["dismissed_false_positives"] == 1
    assert len(st["verified_defects"]) == 1
    assert st["verified_defects"][0]["chunk_id"] == "c2"
    assert st["verified_defects"][0]["adjudicated_by"] == "frontier"
