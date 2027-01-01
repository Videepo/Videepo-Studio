from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import campaign_qa, campaign_runner, db, director_actions


@pytest.fixture()
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_campaigns.db"
    monkeypatch.setattr(db.config, "DB_PATH", db_file)
    monkeypatch.setattr(db.config, "DATABASE_URL", "")
    db.init_db()
    return tmp_path


class _FakeJobManager:
    def __init__(self) -> None:
        self.is_draining = False
        self.enqueued: List[Dict[str, Any]] = []
        self.wakeups = 0

    def notify_wakeup(self) -> None:
        self.wakeups += 1

    async def enqueue_job(
        self,
        project_id: str,
        job_type: str,
        stage_label: str,
        batch_id: Optional[str] = None,
        model_id: Optional[str] = None,
        chunk_id: Optional[str] = None,
        chunk_index: Optional[int] = None,
        payload: Optional[Dict[str, Any]] = None,
        *,
        transaction: Any = None,
    ) -> Dict[str, Any]:
        jid = db.new_id("job")
        now = db.utc_now()
        conn = transaction
        conn.execute(
            """
            INSERT INTO jobs (
                id, project_id, batch_id, job_type, model_id, chunk_id, chunk_index,
                status, stage_label, payload_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?)
            """,
            (jid, project_id, batch_id, job_type, model_id or "", chunk_id, chunk_index, stage_label, json.dumps(payload or {}), now),
        )
        rec = {"id": jid, "job_type": job_type, "batch_id": batch_id, "chunk_id": chunk_id, "model_id": model_id}
        self.enqueued.append(rec)
        return rec


def _seed_project(conn, work_dir: Path) -> tuple[str, list[str]]:
    now = db.utc_now()
    pid = "proj_camp_1"
    conn.execute(
        """
        INSERT INTO projects (
            id, name, description, source_mode, work_dir, width, height, effective_fps,
            detector, threshold, min_scene_frames, max_chunk_frames,
            default_image_model, default_video_model, series_name, created_at, updated_at
        ) VALUES (?, 'Campaign Ep', '', 'local', ?, 896, 672, 16.0,
                  'transnetv2', 0.5, 10, 161, 'frontier_nano_banana', 'minimax_h3', 'Chrono Vanguard', ?, ?)
        """,
        (pid, str(work_dir), now, now),
    )
    cids = []
    for idx in range(3):
        cid = f"chk_c{idx}"
        cids.append(cid)
        conn.execute(
            """
            INSERT INTO chunks (
                id, project_id, chunk_index, scene_index, start_sec, end_sec, duration_sec,
                original_frame_count, wan_length, ltx_length, continuity_mode, processing_policy
            ) VALUES (?, ?, ?, 1, ?, ?, 2.0, 40, 41, 41, ?, 'render')
            """,
            (cid, pid, idx, idx * 2.0, (idx + 1) * 2.0, "independent" if idx != 1 else "chain"),
        )
    return pid, cids


def test_campaign_full_lifecycle_dojo_wave_a_hybrid_qa_and_morning_report(
    isolated_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jm = _FakeJobManager()
    now = db.utc_now()
    with db.db_conn() as conn:
        pid, cids = _seed_project(conn, isolated_db)
        # c0 already has KF; c1 is chain follower; c2 has no KF (independent)
        conn.execute(
            "INSERT INTO keyframe_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) VALUES ('k0', ?, 1, 'frontier_nano_banana', '/tmp/k0.png', 1, ?)",
            (cids[0], now),
        )
        camp = campaign_runner.create_campaign(
            conn,
            project_id=pid,
            title="Test 5h Overnight Run",
            brief_text="A/B LoRA then finish unrendered chunks with Hybrid QA",
            stages=[
                {"key": "s1", "type": "dojo_ab", "title": "Dojo LoRA A/B", "params": {"chunk_ids": [cids[0]]}},
                {"key": "s2", "type": "wave_a_unrendered", "title": "Wave A Unrendered"},
            ],
            config_overrides={"max_duration_minutes": 300, "qa_mode": "hybrid", "frontier_call_cap": 10},
        )
        camp = campaign_runner.start_campaign(conn, camp["id"])
        cid = camp["id"]

    # Step 1: launches Dojo A/B session
    st = asyncio.run(campaign_runner.step_campaign_once(jm, cid))
    assert st == "running"
    assert jm.enqueued[-1]["job_type"] == "dojo"

    # Simulate Dojo completion with winning Frontier score 8.2 vs baseline 7.5 (+0.7 >= +0.5!)
    with db.db_conn() as conn:
        srow = conn.execute("SELECT id FROM dojo_sessions WHERE project_id = ?", (pid,)).fetchone()
        sid = srow["id"]
        conn.execute("UPDATE dojo_sessions SET status='completed', astra_calls_used=1 WHERE id=?", (sid,))
        conn.execute(
            "INSERT INTO dojo_trials (id, session_id, stage, iteration_index, variant_label, model_id, params_json, outputs_json, local_metrics_json, astra_scores_json, weighted_score, created_at) VALUES ('t0', ?, 'video', 0, 'Baseline', 'minimax_h3', ?, '[]', '{}', '{}', 7.5, ?)",
            (sid, json.dumps({"turbo_lora": "pika_flex"}), now),
        )
        conn.execute(
            "INSERT INTO dojo_trials (id, session_id, stage, iteration_index, variant_label, model_id, params_json, outputs_json, local_metrics_json, astra_scores_json, weighted_score, created_at) VALUES ('t1', ?, 'video', 1, 'LightX2V', 'minimax_h3', ?, '[]', '{}', '{}', 8.2, ?)",
            (sid, json.dumps({"turbo_lora": "lightx2v_silver_8s"}), now),
        )

    # Step 2: graduates Dojo winner (Frontier 8.2/10)
    asyncio.run(campaign_runner.step_campaign_once(jm, cid))
    with db.db_conn() as conn:
        c_after_dojo = campaign_runner.serialize_campaign(dict(conn.execute("SELECT * FROM director_campaigns WHERE id=?", (cid,)).fetchone()))
    assert c_after_dojo["report"]["dojo_graduation"]["graduated"] is True
    assert c_after_dojo["config"]["active_turbo_lora"] == "lightx2v_silver_8s"
    assert c_after_dojo["config"]["frontier_calls_used"] == 1

    # Step 3: Wave A1 queues missing KF for c2 (independent)
    asyncio.run(campaign_runner.step_campaign_once(jm, cid))
    kf_job = jm.enqueued[-1]
    assert kf_job["job_type"] == "keyframe" and kf_job["chunk_id"] == cids[2]

    # Simulate KF job completing + safety refusal check handled cleanly
    with db.db_conn() as conn:
        conn.execute("UPDATE jobs SET status='completed' WHERE id=?", (kf_job["id"],))
        conn.execute(
            "INSERT INTO keyframe_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) VALUES ('k2', ?, 1, 'frontier_nano_banana', '/tmp/k2.png', 1, ?)",
            (cids[2], now),
        )

    # Step 4: Wave A2 queues all 3 unrendered video clips in chain-safe order (c0, c2 first -> c1 chain follower!)
    asyncio.run(campaign_runner.step_campaign_once(jm, cid))
    vid_jobs = [j for j in jm.enqueued if j["job_type"] == "video"]
    assert [j["chunk_id"] for j in vid_jobs] == [cids[0], cids[2], cids[1]]

    # Simulate video jobs completing; mock Hybrid QA flagging c0 with Frontier score 5.8 (triggers 1x repair!)
    qa_calls = {"n": 0}

    async def _fake_hybrid_qa(*, project_id, chunk_id, qa_mode, frontier_calls_remaining):
        qa_calls["n"] += 1
        if chunk_id == cids[0]:
            return {
                "verdict": "defect",
                "frontier_score": 5.8,
                "frontier_calls_used": 1,
                "defect_confirmed": True,
                "fix_action": "rerender_video",
                "repair_patch": {"video_prompt_override": "Fixed prompt", "quality_lora": "motion_combat"},
                "strip_path": None,
                "summary": "Frontier score 5.8/10 — limb glitch",
            }
        return {
            "verdict": "pass",
            "frontier_score": None,
            "frontier_calls_used": 0,
            "defect_confirmed": False,
            "fix_action": "none",
            "repair_patch": {},
            "strip_path": None,
            "summary": "Local QA pass",
        }

    monkeypatch.setattr(campaign_qa, "evaluate_chunk_render_hybrid", _fake_hybrid_qa)
    with db.db_conn() as conn:
        for vj in vid_jobs:
            conn.execute("UPDATE jobs SET status='completed' WHERE id=?", (vj["id"],))
            conn.execute(
                "INSERT INTO video_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) VALUES (?, ?, 1, 'minimax_h3', '/tmp/v.mp4', 1, ?)",
                (db.new_id("vdt"), vj["chunk_id"], now),
            )

    # Step 5: Runs Hybrid QA -> enqueues exactly 1 repair video for c0
    asyncio.run(campaign_runner.step_campaign_once(jm, cid))
    rep_job = jm.enqueued[-1]
    assert rep_job["job_type"] == "video" and rep_job["chunk_id"] == cids[0]
    with db.db_conn() as conn:
        conn.execute("UPDATE jobs SET status='completed' WHERE id=?", (rep_job["id"],))

    # Step 6 & 7: Finishes Wave A -> posts durable Morning Report to director_chat_messages!
    asyncio.run(campaign_runner.step_campaign_once(jm, cid))
    final_st = asyncio.run(campaign_runner.step_campaign_once(jm, cid))
    assert final_st == "completed"

    with db.db_conn() as conn:
        msgs = conn.execute("SELECT * FROM director_chat_messages WHERE project_id = ? AND provider_model = 'director_campaign'", (pid,)).fetchall()
        assert len(msgs) == 1
        assert "Morning Campaign Report" in msgs[0]["content"]
        assert "Frontier Calls Used" in msgs[0]["content"]


def test_campaign_deadline_cutoff_and_plan_action_schema(isolated_db: Path) -> None:
    jm = _FakeJobManager()
    with db.db_conn() as conn:
        pid, cids = _seed_project(conn, isolated_db)
        # Validate plan_director_campaign action card normalization
        plan = director_actions.normalize_plan(
            conn,
            pid,
            cids[0],
            [
                {
                    "type": "plan_director_campaign",
                    "campaign_title": "5h Overnight Polish",
                    "max_duration_minutes": 300,
                    "qa_mode": "hybrid",
                    "frontier_call_cap": 20,
                    "allow_autonomous_structural_edits": True,
                }
            ],
        )
        assert len(plan) == 1 and plan[0]["type"] == "plan_director_campaign"

        # Create campaign already past its deadline cutoff -> transitions cleanly to stopping -> completed with 0 new jobs
        camp = campaign_runner.create_campaign(
            conn,
            project_id=pid,
            title="Deadline Test",
            brief_text="Stop cleanly before deadline",
            stages=[{"key": "wa", "type": "wave_a_unrendered", "title": "Wave A"}],
            config_overrides={"max_duration_minutes": 60, "queue_cutoff_minutes": 15},
        )
        camp = campaign_runner.start_campaign(conn, camp["id"])
        past_dl = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
        conn.execute("UPDATE director_campaigns SET deadline_at = ? WHERE id = ?", (past_dl, camp["id"]))

    st1 = asyncio.run(campaign_runner.step_campaign_once(jm, camp["id"]))
    assert st1 == "completed"
    assert len(jm.enqueued) == 0
