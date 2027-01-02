"""Offline unit & integration tests for Phase B (OTIO Master Frame Ranges + Partial Extend) & Phase C (Pure Camera Shots)."""
from __future__ import annotations

import asyncio
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import chunk_coalesce, chunk_split, config, db, job_queue, media, otio_ranges


def _init_test_db(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("VIDEEPO_DATABASE_URL", raising=False)
    monkeypatch.setattr(config, "DATABASE_URL", "")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "studio.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    db.init_db()


def test_backfill_master_frame_ranges_and_pure_camera_shots_subsplit(tmp_path: Path, monkeypatch) -> None:
    _init_test_db(tmp_path, monkeypatch)

    # Phase C: max_chunk_frames <= 0 preserves pure TransNetV2 camera shots without sub-splitting
    scenes = [(0.0, 2.5), (2.5, 21.25)]  # 40f and 300f at 16 fps
    pure_chunks = media.subsplit_scenes(scenes, target_fps=16.0, max_chunk_frames=0)
    assert len(pure_chunks) == 2
    assert pure_chunks[0]["sub_chunk_count"] == 1
    assert pure_chunks[1]["sub_chunk_count"] == 1
    assert pure_chunks[1]["duration_sec"] == 18.75

    # Phase B: backfill contiguous [source_in_frame, source_out_frame) across chunks & takes
    with db.db_conn() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, work_dir, width, height, effective_fps, created_at, updated_at) "
            "VALUES ('p1', 'Backfill Test', ?, 64, 64, 16.0, 'now', 'now')",
            (str(tmp_path),),
        )
        for cidx, nf in enumerate((48, 60, 11, 46)):
            conn.execute(
                "INSERT INTO chunks (id, project_id, chunk_index, scene_index, start_sec, end_sec, duration_sec, "
                "original_frame_count, wan_length, ltx_length) VALUES (?, 'p1', ?, ?, 0, 1, 1, ?, 49, 49)",
                (f"c{cidx}", cidx, cidx, nf),
            )
        conn.execute(
            "INSERT INTO video_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) "
            "VALUES ('vt3', 'c3', 1, 'minimax_h3', '/tmp/vt3.mp4', 1, 'now')"
        )
        otio_ranges.backfill_all_projects_frame_ranges(conn)
        c_rows = [dict(r) for r in conn.execute("SELECT id, source_in_frame, source_out_frame FROM chunks ORDER BY chunk_index ASC").fetchall()]
        vt3 = dict(conn.execute("SELECT source_in_frame, source_out_frame FROM video_takes WHERE id='vt3'").fetchone())

    assert [(r["source_in_frame"], r["source_out_frame"]) for r in c_rows] == [
        (0, 48),
        (48, 108),
        (108, 119),
        (119, 165),
    ]
    assert (vt3["source_in_frame"], vt3["source_out_frame"]) == (119, 165)


def test_split_rendered_chunk_slices_take_across_part_a_and_part_b(tmp_path: Path, monkeypatch) -> None:
    _init_test_db(tmp_path, monkeypatch)

    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    src_av = chunks_dir / "c0_av.mp4"
    media._encode_rgb_frames_mp4([np.full((64, 64, 3), 100, dtype=np.uint8) for _ in range(40)], src_av, fps=16.0)

    # Active rendered take: first 20f = dark (40), next 20f = bright (210)
    ren_mp4 = tmp_path / "ren_40f.mp4"
    ren_frames = [np.full((64, 64, 3), 40 if i < 20 else 210, dtype=np.uint8) for i in range(40)]
    media._encode_rgb_frames_mp4(ren_frames, ren_mp4, fps=16.0, crf=10)

    with db.db_conn() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, work_dir, width, height, effective_fps, created_at, updated_at) "
            "VALUES ('p1', 'Split OTIO Test', ?, 64, 64, 16.0, 'now', 'now')",
            (str(tmp_path),),
        )
        conn.execute(
            "INSERT INTO chunks (id, project_id, chunk_index, scene_index, start_sec, end_sec, duration_sec, "
            "original_frame_count, wan_length, ltx_length, source_clip_av_path, source_clip_raw_path) "
            "VALUES ('c0', 'p1', 0, 0, 0.0, 2.5, 2.5, 40, 41, 41, ?, ?)",
            (str(src_av), str(src_av)),
        )
        conn.execute(
            "INSERT INTO video_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) "
            "VALUES ('vt0', 'c0', 1, 'minimax_h3', ?, 1, 'now')",
            (str(ren_mp4),),
        )

    res = chunk_split.execute_chunk_split("p1", "c0", split_frame=20, preserve_part_a_takes=True)
    part_b_id = res["part_b_chunk_id"]

    with db.db_conn() as conn:
        ca = dict(conn.execute("SELECT * FROM chunks WHERE id='c0'").fetchone())
        cb = dict(conn.execute("SELECT * FROM chunks WHERE id=?", (part_b_id,)).fetchone())
        vta = dict(conn.execute("SELECT * FROM video_takes WHERE chunk_id='c0' AND is_active=1").fetchone())
        vtb = dict(conn.execute("SELECT * FROM video_takes WHERE chunk_id=? AND is_active=1", (part_b_id,)).fetchone())
        kfb = dict(conn.execute("SELECT * FROM keyframe_takes WHERE chunk_id=? AND is_active=1", (part_b_id,)).fetchone())

    assert (ca["source_in_frame"], ca["source_out_frame"]) == (0, 20)
    assert (cb["source_in_frame"], cb["source_out_frame"]) == (20, 40)
    assert otio_ranges.compute_chunk_take_coverage(ca, vta)["is_complete"] is True
    assert otio_ranges.compute_chunk_take_coverage(cb, vtb)["is_complete"] is True
    fa_rgb = media.extract_frames_rgb(Path(vta["file_path"]))
    fb_rgb = media.extract_frames_rgb(Path(vtb["file_path"]))
    assert len(fa_rgb) == 20 and abs(float(fa_rgb[10].mean()) - 40.0) < 6.0
    assert len(fb_rgb) == 20 and abs(float(fb_rgb[10].mean()) - 210.0) < 6.0
    assert Path(kfb["file_path"]).is_file()


def test_merge_two_rendered_chunks_auto_concatenates_active_take(tmp_path: Path, monkeypatch) -> None:
    _init_test_db(tmp_path, monkeypatch)

    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    src0 = chunks_dir / "src0.mp4"
    src1 = chunks_dir / "src1.mp4"
    vt0_p = tmp_path / "vt0.mp4"
    vt1_p = tmp_path / "vt1.mp4"
    media._encode_rgb_frames_mp4([np.full((64, 64, 3), 80, dtype=np.uint8) for _ in range(20)], src0, fps=16.0)
    media._encode_rgb_frames_mp4([np.full((64, 64, 3), 90, dtype=np.uint8) for _ in range(24)], src1, fps=16.0)
    media._encode_rgb_frames_mp4([np.full((64, 64, 3), 50, dtype=np.uint8) for _ in range(20)], vt0_p, fps=16.0, crf=10)
    media._encode_rgb_frames_mp4([np.full((64, 64, 3), 200, dtype=np.uint8) for _ in range(24)], vt1_p, fps=16.0, crf=10)

    with db.db_conn() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, work_dir, width, height, effective_fps, created_at, updated_at) "
            "VALUES ('p1', 'Merge Full OTIO', ?, 64, 64, 16.0, 'now', 'now')",
            (str(tmp_path),),
        )
        conn.execute(
            "INSERT INTO chunks (id, project_id, chunk_index, scene_index, start_sec, end_sec, duration_sec, "
            "original_frame_count, wan_length, ltx_length, source_clip_av_path, source_clip_raw_path) "
            "VALUES ('c0', 'p1', 0, 0, 0.0, 1.25, 1.25, 20, 21, 25, ?, ?)",
            (str(src0), str(src0)),
        )
        conn.execute(
            "INSERT INTO chunks (id, project_id, chunk_index, scene_index, start_sec, end_sec, duration_sec, "
            "original_frame_count, wan_length, ltx_length, source_clip_av_path, source_clip_raw_path) "
            "VALUES ('c1', 'p1', 1, 0, 1.25, 2.75, 1.5, 24, 25, 25, ?, ?)",
            (str(src1), str(src1)),
        )
        conn.execute(
            "INSERT INTO video_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) "
            "VALUES ('vt0', 'c0', 1, 'minimax_h3', ?, 1, 'now')",
            (str(vt0_p),),
        )
        conn.execute(
            "INSERT INTO video_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) "
            "VALUES ('vt1', 'c1', 1, 'minimax_h3', ?, 1, 'now')",
            (str(vt1_p),),
        )
        val = chunk_coalesce.validate_manual_merge_selection(conn, "p1", ["c0", "c1"], archive_rendered_takes=True)

    chunk_coalesce.execute_chunk_groups_merge("p1", [val["group"]], None, archive_rendered_takes=True)
    assert not (tmp_path / "_archived_takes").exists()

    with db.db_conn() as conn:
        cm = dict(conn.execute("SELECT * FROM chunks WHERE id='c0'").fetchone())
        all_vts = [dict(r) for r in conn.execute("SELECT * FROM video_takes WHERE chunk_id='c0' ORDER BY version ASC").fetchall()]
        act = next(v for v in all_vts if v["is_active"] == 1)

    assert len(all_vts) == 3  # vt0 + vt1 preserved in history + v3 concatenated active take
    cov = otio_ranges.compute_chunk_take_coverage(cm, act)
    assert cov["is_complete"] is True and cov["is_partial"] is False
    merged_rgb = media.extract_frames_rgb(Path(act["file_path"]))
    assert len(merged_rgb) == 44
    assert abs(float(merged_rgb[8].mean()) - 50.0) < 6.0
    assert abs(float(merged_rgb[32].mean()) - 200.0) < 6.0


def test_merge_unrendered_head_onto_rendered_tail_preserves_partial_and_otio_extends(tmp_path: Path, monkeypatch) -> None:
    """End-to-end simulation of merging unrendered 11f #0169 onto rendered 46f #0170 and running OTIO Partial Extend."""
    _init_test_db(tmp_path, monkeypatch)

    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    src169 = chunks_dir / "c169_src.mp4"
    src170 = chunks_dir / "c170_src.mp4"
    vt170_p = tmp_path / "vt170_rendered.mp4"
    media._encode_rgb_frames_mp4([np.full((64, 64, 3), 70, dtype=np.uint8) for _ in range(11)], src169, fps=16.0)
    media._encode_rgb_frames_mp4([np.full((64, 64, 3), 75, dtype=np.uint8) for _ in range(46)], src170, fps=16.0)
    media._encode_rgb_frames_mp4([np.full((64, 64, 3), 185, dtype=np.uint8) for _ in range(46)], vt170_p, fps=16.0, crf=10)

    with db.db_conn() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, work_dir, width, height, effective_fps, created_at, updated_at) "
            "VALUES ('p1', 'Episode 1 Partial Extend', ?, 64, 64, 16.0, 'now', 'now')",
            (str(tmp_path),),
        )
        conn.execute(
            "INSERT INTO chunks (id, project_id, chunk_index, scene_index, start_sec, end_sec, duration_sec, "
            "original_frame_count, wan_length, ltx_length, source_clip_av_path, source_clip_raw_path) "
            "VALUES ('c169', 'p1', 0, 42, 0.0, 0.6875, 0.6875, 11, 13, 17, ?, ?)",
            (str(src169), str(src169)),
        )
        conn.execute(
            "INSERT INTO chunks (id, project_id, chunk_index, scene_index, start_sec, end_sec, duration_sec, "
            "original_frame_count, wan_length, ltx_length, source_clip_av_path, source_clip_raw_path) "
            "VALUES ('c170', 'p1', 1, 42, 0.6875, 3.5625, 2.875, 46, 49, 49, ?, ?)",
            (str(src170), str(src170)),
        )
        # Note: NO keyframe_take on c169! Only rendered video_take on c170.
        conn.execute(
            "INSERT INTO video_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) "
            "VALUES ('vt170', 'c170', 1, 'minimax_h3', ?, 1, 'now')",
            (str(vt170_p),),
        )
        val = chunk_coalesce.validate_manual_merge_selection(conn, "p1", ["c169", "c170"], archive_rendered_takes=True)

    chunk_coalesce.execute_chunk_groups_merge("p1", [val["group"]], None, archive_rendered_takes=True)

    with db.db_conn() as conn:
        merged_c = dict(conn.execute("SELECT * FROM chunks WHERE id='c169'").fetchone())
        act_vt = dict(conn.execute("SELECT * FROM video_takes WHERE chunk_id='c169' AND is_active=1").fetchone())

    cov = otio_ranges.compute_chunk_take_coverage(merged_c, act_vt)
    assert act_vt["id"] == "vt170"
    assert cov["is_partial"] is True
    assert cov["covered_local_range"] == [11, 57]
    assert cov["missing_head_frames"] == 11
    assert cov["missing_tail_frames"] == 0

    # Now queue a MiniMax H3 video job on merged c169 — should run ONLY 1 reverse-pass head delta [0, 33) -> h3_length=39!
    hub = Mock(broadcast=AsyncMock())
    jm = job_queue.JobManager(hub)

    def _stage(src, rel):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, tmp_path / rel)
        return rel

    fake_client = Mock(input_dir=tmp_path)
    fake_client.is_remote.return_value = False
    fake_client.get_available_nodes = AsyncMock(return_value={
        "ModelAttentionBackend", "MiniMaxH3AddGuide", "MiniMaxH3ReferenceToVideo",
    })
    fake_client.stage_input_file.side_effect = _stage
    fake_client.resolve_output_file.side_effect = lambda item: Path(item)
    monkeypatch.setattr(job_queue, "ComfyClient", lambda *_a, **_kw: fake_client)
    monkeypatch.setattr(job_queue.gpu_agent_client, "is_configured", lambda: False)
    monkeypatch.setattr(media, "compute_h3_dims", lambda *_: (64, 64))
    monkeypatch.setattr(jm, "_mark_job", Mock())
    monkeypatch.setattr(jm, "_broadcast_job", AsyncMock())
    monkeypatch.setattr(jm, "_ensure_model_loaded", AsyncMock())
    monkeypatch.setattr(jm, "_ensure_chained_anchor_keyframes", AsyncMock(return_value={}))
    monkeypatch.setattr(job_queue.frontier, "get_frontier_settings", dict)

    seen_graphs = []

    async def fake_infer(client, graph, *_a, **_kw):
        seen_graphs.append(graph)
        h3_len = int(graph["20"]["inputs"]["length"])
        out_p = tmp_path / f"comfy_otio_head_{len(seen_graphs)}.mp4"
        media._encode_rgb_frames_mp4([np.full((64, 64, 3), 120, dtype=np.uint8) for _ in range(h3_len)], out_p, fps=24.0, crf=10)
        return {"outputs": {"30": {"videos": [str(out_p)]}}}

    monkeypatch.setattr(jm, "_queue_and_wait_with_oom_retry", fake_infer)

    with db.db_conn() as conn:
        conn.execute(
            "INSERT INTO jobs (id, project_id, chunk_id, chunk_index, job_type, model_id, status, created_at) "
            "VALUES ('j_ext', 'p1', 'c169', 0, 'video', 'minimax_h3', 'running', 'now')"
        )

    payload = {
        "model_id": "minimax_h3",
        "explicit_model": True,
        "params_override": {"deflicker": False, "stabilize_exposure": False},
    }
    asyncio.run(jm._run_video_job({"id": "j_ext", "project_id": "p1", "chunk_id": "c169", "payload_json": json.dumps(payload)}))

    # Only 1 delta window [0, 33) -> padded to 39f (17*2 + 5) in reverse mode (node 12c present)!
    assert len(seen_graphs) == 1
    assert seen_graphs[0]["20"]["inputs"]["length"] == 39
    assert "12c" in seen_graphs[0]

    with db.db_conn() as conn:
        c_after = dict(conn.execute("SELECT * FROM chunks WHERE id='c169'").fetchone())
        vt_after = dict(conn.execute("SELECT * FROM video_takes WHERE chunk_id='c169' AND is_active=1").fetchone())

    used_p = json.loads(vt_after["params_json"])
    assert used_p["otio_partial_extend"] is True
    assert used_p["preserved_local_range"] == [11, 57]
    cov_after = otio_ranges.compute_chunk_take_coverage(c_after, vt_after)
    assert cov_after["is_complete"] is True and cov_after["is_partial"] is False
    final_rgb = media.extract_frames_rgb(Path(vt_after["file_path"]))
    assert len(final_rgb) == 57
    # Head [0..10] has extended brightness (~120); preserved tail [40..56] stays untouched (~185)!
    assert abs(float(final_rgb[4].mean()) - 120.0) < 8.0
    assert abs(float(final_rgb[48].mean()) - 185.0) < 8.0


def test_otio_tail_partial_extend_renders_only_tail_delta(tmp_path: Path, monkeypatch) -> None:
    _init_test_db(tmp_path, monkeypatch)

    src_mp4 = tmp_path / "src_60f.mp4"
    vt_head_mp4 = tmp_path / "vt_head_40f.mp4"
    kf_png = tmp_path / "kf0.png"
    Image.new("RGB", (64, 64), (80, 90, 100)).save(kf_png)
    media._encode_rgb_frames_mp4([np.full((64, 64, 3), 75, dtype=np.uint8) for _ in range(60)], src_mp4, fps=16.0)
    media._encode_rgb_frames_mp4([np.full((64, 64, 3), 65, dtype=np.uint8) for _ in range(40)], vt_head_mp4, fps=16.0, crf=10)

    with db.db_conn() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, work_dir, width, height, effective_fps, created_at, updated_at) "
            "VALUES ('p1', 'Tail Extend Test', ?, 64, 64, 16.0, 'now', 'now')",
            (str(tmp_path),),
        )
        conn.execute(
            "INSERT INTO chunks (id, project_id, chunk_index, scene_index, start_sec, end_sec, duration_sec, "
            "original_frame_count, source_in_frame, source_out_frame, wan_length, ltx_length, source_clip_raw_path) "
            "VALUES ('c0', 'p1', 0, 0, 0.0, 3.75, 3.75, 60, 0, 60, 61, 65, ?)",
            (str(src_mp4),),
        )
        conn.execute(
            "INSERT INTO keyframe_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) "
            "VALUES ('kf0', 'c0', 1, 'flux2_dev', ?, 1, 'now')",
            (str(kf_png),),
        )
        conn.execute(
            "INSERT INTO video_takes (id, chunk_id, version, model_id, file_path, source_in_frame, source_out_frame, is_active, created_at) "
            "VALUES ('vt_part', 'c0', 1, 'minimax_h3', ?, 0, 40, 1, 'now')",
            (str(vt_head_mp4),),
        )
        conn.execute(
            "INSERT INTO jobs (id, project_id, chunk_id, chunk_index, job_type, model_id, status, created_at) "
            "VALUES ('j_tail', 'p1', 'c0', 0, 'video', 'minimax_h3', 'running', 'now')"
        )

    hub = Mock(broadcast=AsyncMock())
    jm = job_queue.JobManager(hub)

    def _stage(src, rel):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, tmp_path / rel)
        return rel

    fake_client = Mock(input_dir=tmp_path)
    fake_client.is_remote.return_value = False
    fake_client.get_available_nodes = AsyncMock(return_value={
        "ModelAttentionBackend", "MiniMaxH3AddGuide", "MiniMaxH3ReferenceToVideo",
    })
    fake_client.stage_input_file.side_effect = _stage
    fake_client.resolve_output_file.side_effect = lambda item: Path(item)
    monkeypatch.setattr(job_queue, "ComfyClient", lambda *_a, **_kw: fake_client)
    monkeypatch.setattr(job_queue.gpu_agent_client, "is_configured", lambda: False)
    monkeypatch.setattr(media, "compute_h3_dims", lambda *_: (64, 64))
    monkeypatch.setattr(jm, "_mark_job", Mock())
    monkeypatch.setattr(jm, "_broadcast_job", AsyncMock())
    monkeypatch.setattr(jm, "_ensure_model_loaded", AsyncMock())
    monkeypatch.setattr(jm, "_ensure_chained_anchor_keyframes", AsyncMock(return_value={}))
    monkeypatch.setattr(job_queue.frontier, "get_frontier_settings", dict)

    seen_graphs = []

    async def fake_infer(client, graph, *_a, **_kw):
        seen_graphs.append(graph)
        h3_len = int(graph["20"]["inputs"]["length"])
        out_p = tmp_path / f"comfy_otio_tail_{len(seen_graphs)}.mp4"
        media._encode_rgb_frames_mp4([np.full((64, 64, 3), 210, dtype=np.uint8) for _ in range(h3_len)], out_p, fps=24.0, crf=10)
        return {"outputs": {"30": {"videos": [str(out_p)]}}}

    monkeypatch.setattr(jm, "_queue_and_wait_with_oom_retry", fake_infer)

    payload = {
        "model_id": "minimax_h3",
        "explicit_model": True,
        "params_override": {"deflicker": False, "stabilize_exposure": False},
    }
    asyncio.run(jm._run_video_job({"id": "j_tail", "project_id": "p1", "chunk_id": "c0", "payload_json": json.dumps(payload)}))

    # Tail window [18, 60) = 42f -> padded to 56f (17*3 + 5), forward FFP (no 12c reverse node)
    assert len(seen_graphs) == 1
    assert seen_graphs[0]["20"]["inputs"]["length"] == 56
    assert "12c" not in seen_graphs[0]

    with db.db_conn() as conn:
        vt_after = dict(conn.execute("SELECT * FROM video_takes WHERE chunk_id='c0' AND is_active=1").fetchone())
    final_rgb = media.extract_frames_rgb(Path(vt_after["file_path"]))
    assert len(final_rgb) == 60
    assert abs(float(final_rgb[8].mean()) - 65.0) < 8.0
    assert abs(float(final_rgb[52].mean()) - 210.0) < 8.0
