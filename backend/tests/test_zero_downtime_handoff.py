"""Regression tests for v0.9.0 zero-downtime worker split and ComfyUI prompt handoff/reattachment."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import comfy_client, config, db, job_queue
from app.comfy_client import ComfyClient, ComfyHandoffError


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "videepo.db")
    monkeypatch.setattr(config, "DATABASE_URL", "")
    monkeypatch.setattr(db, "is_postgres", lambda: False)
    db.init_db()
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    src_kf = work_dir / "src.png"
    Image.new("RGB", (96, 72), color=(40, 80, 120)).save(src_kf)
    src_clip = work_dir / "src.mp4"
    src_clip.write_bytes(b"fake-src-mp4")
    with db.db_conn() as conn:
        conn.execute(
            """INSERT INTO projects (id, name, source_video_path, work_dir, width, height,
               effective_fps, comfy_url, created_at, updated_at)
               VALUES ('p1', 'TestProj', ?, ?, 96, 72, 16.0, 'https://10.0.0.60:8189', 't', 't')""",
            (str(src_clip), str(work_dir)),
        )
        conn.execute(
            """INSERT INTO chunks (id, project_id, chunk_index, scene_index, start_sec, end_sec,
               duration_sec, original_frame_count, wan_length, ltx_length, source_clip_av_path, source_keyframe_path)
               VALUES ('c1', 'p1', 27, 1, 0.0, 2.0, 2.0, 28, 29, 33, ?, ?)""",
            (str(src_clip), str(src_kf)),
        )
    return tmp_path, work_dir, src_kf, src_clip


def test_worker_disabled_never_starts_loop_or_claims_lock(isolated_db, monkeypatch):
    monkeypatch.setattr(config, "ENABLE_GPU_WORKER", False)
    acquire = Mock(return_value=True)
    release = Mock()
    monkeypatch.setattr(db, "try_acquire_gpu_leader_lock", acquire)
    monkeypatch.setattr(db, "release_gpu_leader_lock", release)

    async def _run():
        jm = job_queue.JobManager(AsyncMock())
        jm.start()
        assert jm._worker_task is None
        assert jm.is_gpu_leader is False
        await jm.drain_and_stop(timeout_sec=1.0)
        assert jm.is_draining is True

    asyncio.run(_run())
    acquire.assert_not_called()
    release.assert_not_called()


def test_comfy_handoff_detaches_without_interrupting_comfyui():
    client = ComfyClient("https://10.0.0.60:8189")
    client.interrupt = AsyncMock()
    client.delete_from_queue = AsyncMock()

    handoff = asyncio.Event()
    handoff.set()
    cancel = asyncio.Event()
    fake_ws = Mock()
    fake_ws.recv = AsyncMock()

    with pytest.raises(ComfyHandoffError, match="pid_live_1"):
        asyncio.run(
            client._wait_ws_for_prompt(
                fake_ws,
                "pid_live_1",
                {},
                cancel_event=cancel,
                handoff_event=handoff,
            )
        )
    client.interrupt.assert_not_awaited()
    client.delete_from_queue.assert_not_awaited()


def test_leader_takeover_harvests_already_completed_keyframe_output(isolated_db, monkeypatch):
    tmp_path, work_dir, src_kf, _ = isolated_db
    dst_kf = work_dir / "keyframes" / "chunk_0027_take_002.png"
    meta = {
        "kind": "keyframe",
        "comfy_url": "https://10.0.0.60:8189",
        "save_node_id": "17",
        "model_id": "flux2_dev",
        "saved_model_id": "flux2_dev",
        "next_version": 2,
        "dst_kf": str(dst_kf),
        "src_kf": str(src_kf),
        "pos_prompt": "Photoreal Raptorix",
        "base_neg": "blurry",
        "used_params": {"steps": 28, "seed": 42},
        "local_fallback": True,
        "has_target_redesign": False,
        "saved_sheet_ids": ["s1"],
    }
    with db.db_conn() as conn:
        conn.execute(
            """INSERT INTO jobs (id, project_id, job_type, model_id, chunk_id, chunk_index,
               status, comfy_prompt_id, recovery_meta_json, payload_json, created_at, started_at)
               VALUES ('j_kf', 'p1', 'keyframe', 'flux2_dev', 'c1', 27, 'running', 'pid_kf_done', ?, '{}', 't', 't')""",
            (json.dumps(meta),),
        )

    fake_client = Mock()
    fake_client.inspect_prompt_state = AsyncMock(
        return_value=("completed", {"outputs": {"17": {"images": [{"filename": "out.png", "subfolder": ""}]}}})
    )

    async def _fetch(_, dest: Path):
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (96, 72), color=(100, 140, 60)).save(dest)
        return dest

    fake_client.fetch_output_file_async = AsyncMock(side_effect=_fetch)
    monkeypatch.setattr(job_queue, "ComfyClient", Mock(return_value=fake_client))
    monkeypatch.setattr(job_queue.media, "compute_edge_alignment_score", lambda *_: 0.88)

    ws_hub = AsyncMock()
    jm = job_queue.JobManager(ws_hub)
    handed_off = asyncio.run(jm._recover_running_jobs_on_leader_takeover())
    assert handed_off is False
    assert dst_kf.is_file()

    with db.db_conn() as conn:
        jrow = conn.execute("SELECT status, recovery_meta_json, finished_at FROM jobs WHERE id = 'j_kf'").fetchone()
        assert jrow["status"] == "completed"
        assert jrow["recovery_meta_json"] is None
        assert jrow["finished_at"] is not None
        kft = conn.execute("SELECT version, model_id, is_active, params_json FROM keyframe_takes WHERE chunk_id = 'c1'").fetchone()
        assert kft["version"] == 2
        assert kft["model_id"] == "flux2_dev"
        assert kft["is_active"] == 1
        params = json.loads(kft["params_json"])
        assert params["recovered_after_deploy"] is True
        assert params["edge_alignment"] == 0.88


def test_leader_takeover_reattaches_still_running_video_render(isolated_db, monkeypatch):
    _, work_dir, _, src_clip = isolated_db
    meta = {
        "kind": "video",
        "comfy_url": "https://10.0.0.60:8189",
        "save_node_id": "42",
        "model_id": "ltx23",
        "next_version": 3,
        "tag": "p1_0027_j_vid",
        "kf_take_id": None,
        "pos_prompt": "Raptorix transforms",
        "neg_prompt": "blur",
        "used_params": {"seed": 77, "reverse_pass": False},
        "reverse_pass": False,
        "orig_n": 28,
        "width": 96,
        "height": 72,
        "eff_fps": 16.0,
        "auto_color_match": False,
        "look_ref_path": None,
        "vid_params": {"deflicker": False, "static_bg_lock": False, "stabilize_exposure": False},
        "vid_scene_type": "character_shot",
        "src_clip": str(src_clip),
    }
    with db.db_conn() as conn:
        conn.execute(
            """INSERT INTO jobs (id, project_id, job_type, model_id, chunk_id, chunk_index,
               status, comfy_prompt_id, recovery_meta_json, payload_json, created_at, started_at)
               VALUES ('j_vid', 'p1', 'video', 'ltx23', 'c1', 27, 'running', 'pid_vid_live', ?, '{}', 't', 't')""",
            (json.dumps(meta),),
        )

    fake_client = Mock()
    fake_client.is_remote.return_value = True
    fake_client.inspect_prompt_state = AsyncMock(return_value=("running", None))
    fake_client.attach_and_wait = AsyncMock(
        return_value={"outputs": {"42": {"videos": [{"filename": "clip.mp4", "subfolder": ""}]}}}
    )

    async def _fetch(_, dest: Path):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"raw-comfy-mp4")
        return dest

    fake_client.fetch_output_file_async = AsyncMock(side_effect=_fetch)
    monkeypatch.setattr(job_queue, "ComfyClient", Mock(return_value=fake_client))

    finalize_calls = []

    def _fake_finalize(*args, **kwargs):
        finalize_calls.append((args, kwargs))
        dst_mp4 = Path(args[8])
        dst_mp4.parent.mkdir(parents=True, exist_ok=True)
        dst_mp4.write_bytes(b"final-muxed-mp4")

    monkeypatch.setattr(job_queue.media, "finalize_rendered_chunk", _fake_finalize)

    jm = job_queue.JobManager(AsyncMock())
    handed_off = asyncio.run(jm._recover_running_jobs_on_leader_takeover())
    assert handed_off is False
    fake_client.attach_and_wait.assert_awaited_once()
    assert len(finalize_calls) == 1
    assert finalize_calls[0][1]["frame_indexed"] is True

    with db.db_conn() as conn:
        jrow = conn.execute("SELECT status, recovery_meta_json FROM jobs WHERE id = 'j_vid'").fetchone()
        assert jrow["status"] == "completed"
        assert jrow["recovery_meta_json"] is None
        vt = conn.execute("SELECT version, model_id, is_active, params_json FROM video_takes WHERE chunk_id = 'c1'").fetchone()
        assert vt["version"] == 3
        assert vt["model_id"] == "ltx23"
        assert vt["is_active"] == 1
        assert json.loads(vt["params_json"])["recovered_after_deploy"] is True


def test_leader_takeover_requeues_analyze_and_fails_missing_comfy_prompt(isolated_db, monkeypatch):
    meta = {
        "kind": "keyframe",
        "comfy_url": "https://10.0.0.60:8189",
        "save_node_id": "17",
        "next_version": 1,
        "dst_kf": "/tmp/none.png",
        "src_kf": "/tmp/src.png",
    }
    with db.db_conn() as conn:
        conn.execute(
            """INSERT INTO jobs (id, project_id, job_type, model_id, chunk_id, chunk_index,
               status, payload_json, created_at, started_at)
               VALUES ('j_an', 'p1', 'analyze', 'vlm', 'c1', 27, 'running', '{}', 't1', 't1')"""
        )
        conn.execute(
            """INSERT INTO jobs (id, project_id, job_type, model_id, chunk_id, chunk_index,
               status, comfy_prompt_id, recovery_meta_json, payload_json, created_at, started_at)
               VALUES ('j_miss', 'p1', 'keyframe', 'flux2_dev', 'c1', 27, 'running', 'pid_gone', ?, '{}', 't2', 't2')""",
            (json.dumps(meta),),
        )

    fake_client = Mock()
    fake_client.inspect_prompt_state = AsyncMock(return_value=("missing", None))
    monkeypatch.setattr(job_queue, "ComfyClient", Mock(return_value=fake_client))

    jm = job_queue.JobManager(AsyncMock())
    handed_off = asyncio.run(jm._recover_running_jobs_on_leader_takeover())
    assert handed_off is False

    with db.db_conn() as conn:
        an = conn.execute("SELECT status, stage_label FROM jobs WHERE id = 'j_an'").fetchone()
        assert an["status"] == "queued"
        assert "Re-queued" in an["stage_label"]
        miss = conn.execute("SELECT status, error_message, recovery_meta_json FROM jobs WHERE id = 'j_miss'").fetchone()
        assert miss["status"] == "failed"
        assert "pid_gone" in miss["error_message"]
        assert miss["recovery_meta_json"] is None


def test_back_to_back_handoff_during_recovery_preserves_running_job(isolated_db, monkeypatch):
    meta = {
        "kind": "video",
        "comfy_url": "https://10.0.0.60:8189",
        "save_node_id": "42",
        "next_version": 2,
    }
    with db.db_conn() as conn:
        conn.execute(
            """INSERT INTO jobs (id, project_id, job_type, model_id, chunk_id, chunk_index,
               status, comfy_prompt_id, recovery_meta_json, payload_json, created_at, started_at)
               VALUES ('j_double', 'p1', 'video', 'ltx23', 'c1', 27, 'running', 'pid_again', ?, '{}', 't', 't')""",
            (json.dumps(meta),),
        )

    fake_client = Mock()
    fake_client.inspect_prompt_state = AsyncMock(return_value=("running", None))
    fake_client.attach_and_wait = AsyncMock(side_effect=ComfyHandoffError("pid_again"))
    monkeypatch.setattr(job_queue, "ComfyClient", Mock(return_value=fake_client))

    jm = job_queue.JobManager(AsyncMock())
    handed_off = asyncio.run(jm._recover_running_jobs_on_leader_takeover())
    assert handed_off is True

    with db.db_conn() as conn:
        jrow = conn.execute("SELECT status, comfy_prompt_id, recovery_meta_json, stage_label FROM jobs WHERE id = 'j_double'").fetchone()
        assert jrow["status"] == "running"
        assert jrow["comfy_prompt_id"] == "pid_again"
        assert jrow["recovery_meta_json"] is not None
        assert "Handing off" in jrow["stage_label"]
