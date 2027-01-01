"""Offline unit tests for Phase A Invisible MiniMax H3 Long-Shot Auto-Tiling (v0.9.17)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import media, workflows


def test_plan_h3_windows_boundaries_and_overlaps() -> None:
    # Shots <= 124f stay single-window
    assert media.plan_h3_windows(46, window_max=124, overlap=22) == [(0, 46)]
    assert media.plan_h3_windows(124, window_max=124, overlap=22) == [(0, 124)]

    # 150f shot -> 2 overlapping windows sharing 22 frames [102..124)
    w150 = media.plan_h3_windows(150, window_max=124, overlap=22)
    assert w150 == [(0, 124), (102, 150)]
    assert w150[0][1] - w150[1][0] == 22

    # 183f shot (#0039) -> 2 overlapping windows sharing 22 frames [102..124)
    w183 = media.plan_h3_windows(183, window_max=124, overlap=22)
    assert w183 == [(0, 124), (102, 183)]
    assert all((e - s) <= 124 for s, e in w183)

    # 250f shot -> 3 overlapping windows sharing 22 frames each
    w250 = media.plan_h3_windows(250, window_max=124, overlap=22)
    assert w250 == [(0, 124), (102, 226), (204, 250)]
    for i in range(1, len(w250)):
        assert w250[i - 1][1] - w250[i][0] == 22
        assert (w250[i][1] - w250[i][0]) <= 124


def test_workflow_prefix_guide_bridge_wiring() -> None:
    # Motion transfer / FFP wires 13a..13f prefix clip into MiniMaxH3AddGuide
    g = workflows.build_minimax_h3_workflow(
        src_video_rel="videepo_stage/w1_pad.mp4",
        ref_image_rels=["videepo_stage/w1_anc.png", "videepo_stage/sheet0.png"],
        prompt_text="Test prompt",
        output_prefix="videepo_stage/out_w1",
        width=896,
        height=672,
        h3_length=90,
        h3_mode="motion_transfer",
        prefix_guide_video_rel="videepo_stage/w1_pref.mp4",
        prefix_guide_frames=22,
    )
    assert g["13a"]["inputs"]["file"] == "videepo_stage/w1_pref.mp4"
    assert g["13c"]["inputs"]["length"] == 22
    assert g["13e"]["inputs"] == {"image": ["12", 0], "batch_index": 22, "length": 68}
    assert g["21"]["inputs"]["image"] == ["13f", 0]

    # fun_control leaves guide_image_ref anchored to ["15_0", 0] without 13a..13f replacement
    g_fc = workflows.build_minimax_h3_workflow(
        src_video_rel="videepo_stage/w1_pad.mp4",
        ref_image_rels=["videepo_stage/w1_anc.png"],
        prompt_text="Test prompt",
        output_prefix="videepo_stage/out_fc",
        width=896,
        height=672,
        h3_length=90,
        h3_mode="fun_control",
        prefix_guide_video_rel="videepo_stage/w1_pref.mp4",
        prefix_guide_frames=22,
    )
    assert "13f" not in g_fc
    assert g_fc["21"]["inputs"]["image"] == ["15_0", 0]


def test_prepare_window_extract_bridge_and_cosine_stitch_end_to_end(tmp_path: Path) -> None:
    # Build a synthetic 70-frame gradient video (64x64) and tile with window_max=48, overlap=22 -> [(0,48), (26,70)]
    total_n = 70
    frames = [np.full((64, 64, 3), min(255, i * 3), dtype=np.uint8) for i in range(total_n)]
    src_mp4 = tmp_path / "src_70f.mp4"
    media._encode_rgb_frames_mp4(frames, src_mp4, fps=16.0, crf=12)

    windows = media.plan_h3_windows(total_n, window_max=48, overlap=22)
    assert windows == [(0, 48), (26, 70)]

    # Prepare Window 0 & Window 1 padded guide clips (48 -> 56f, 44 -> 56f on 17k+5)
    w0_pad = tmp_path / "w0_pad.mp4"
    w1_pad = tmp_path / "w1_pad.mp4"
    l0, p0 = media.prepare_h3_window_clip(src_mp4, w0_pad, 64, 64, total_n, 0, 48)
    l1, p1 = media.prepare_h3_window_clip(src_mp4, w1_pad, 64, 64, total_n, 26, 70)
    assert (l0, p0) == (48, 56)
    assert (l1, p1) == (44, 56)
    assert len(media.extract_frames_rgb(w0_pad)) == 56
    assert len(media.extract_frames_rgb(w1_pad)) == 56

    # Simulate rendered ComfyUI outputs: Window 0 = dark value 40, Window 1 = bright value 200
    ren0 = tmp_path / "ren_w0.mp4"
    ren1 = tmp_path / "ren_w1.mp4"
    media._encode_rgb_frames_mp4([np.full((64, 64, 3), 40, dtype=np.uint8) for _ in range(56)], ren0, fps=24.0, crf=10)
    media._encode_rgb_frames_mp4([np.full((64, 64, 3), 200, dtype=np.uint8) for _ in range(56)], ren1, fps=24.0, crf=10)

    # Extract 22-frame overlap bridge from Window 0
    anc_png = tmp_path / "anc_w1.png"
    pref_mp4 = tmp_path / "pref_w1.mp4"
    ov_len = media.extract_h3_overlap_bridge(ren0, 48, 22, anc_png, pref_mp4, 64, 64)
    assert ov_len == 22
    assert anc_png.is_file()
    assert Image.open(anc_png).size == (64, 64)
    assert len(media.extract_frames_rgb(pref_mp4)) == 22

    # Stitch Window 0 + Window 1 -> exact 70 frames with monotonic raised-cosine transition across [26..48)
    stitched_mp4 = tmp_path / "stitched.mp4"
    media.stitch_overlapping_video_windows([ren0, ren1], windows, stitched_mp4, fps=24.0)
    out_frames = media.extract_frames_rgb(stitched_mp4)
    assert len(out_frames) == total_n

    means = [float(fr.mean()) for fr in out_frames]
    # Pure Window 0 region [0..25] stays near 40; pure Window 1 region [48..69] stays near 200
    assert abs(means[10] - 40.0) < 6.0
    assert abs(means[60] - 200.0) < 6.0
    # Midpoint of overlap [26..47] (~frame 37) is smoothly halfway (~120) and strictly increasing
    assert 95.0 < means[37] < 145.0
    assert means[27] < means[37] < means[46]


def test_job_queue_auto_tiles_150f_shot_with_22f_bridge(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    import json
    from unittest.mock import AsyncMock, Mock
    from app import config, db, job_queue

    monkeypatch.delenv("VIDEEPO_DATABASE_URL", raising=False)
    monkeypatch.setattr(config, "DATABASE_URL", "")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "studio.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    db.init_db()

    n = 150
    src_mp4 = tmp_path / "src_150f.mp4"
    media._encode_rgb_frames_mp4([np.full((64, 64, 3), 80, dtype=np.uint8) for _ in range(n)], src_mp4, fps=16.0)
    kf_png = tmp_path / "kf0.png"
    Image.new("RGB", (64, 64), (90, 60, 40)).save(kf_png)

    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO projects (id, name, work_dir, width, height, effective_fps, created_at, updated_at)
            VALUES ('p1', 'AutoTile Test', ?, 256, 256, 16.0, 'now', 'now')
            """,
            (str(tmp_path),),
        )
        conn.execute(
            """
            INSERT INTO chunks (
                id, project_id, chunk_index, scene_index, start_sec, end_sec, duration_sec,
                original_frame_count, wan_length, ltx_length, source_clip_raw_path, keyframe_frame_offset
            ) VALUES ('c1', 'p1', 1, 1, 0, 9.375, 9.375, 150, 153, 153, ?, 0)
            """,
            (str(src_mp4),),
        )
        conn.execute(
            """
            INSERT INTO keyframe_takes (id, chunk_id, version, model_id, file_path, is_active, created_at)
            VALUES ('kf1', 'c1', 1, 'flux2_dev', ?, 1, 'now')
            """,
            (str(kf_png),),
        )

    hub = Mock(broadcast=AsyncMock())
    jm = job_queue.JobManager(hub)

    import shutil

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
    end_png = tmp_path / "chained_end.png"
    Image.new("RGB", (64, 64), (120, 90, 60)).save(end_png)
    monkeypatch.setattr(jm, "_mark_job", Mock())
    monkeypatch.setattr(jm, "_broadcast_job", AsyncMock())
    monkeypatch.setattr(jm, "_ensure_model_loaded", AsyncMock())
    monkeypatch.setattr(jm, "_ensure_chained_anchor_keyframes", AsyncMock(return_value={"end": {"path": str(end_png)}}))
    monkeypatch.setattr(job_queue.frontier, "get_frontier_settings", dict)

    seen_graphs = []

    async def fake_infer(client, graph, *_a, **_kw):
        seen_graphs.append(graph)
        h3_len = int(graph["20"]["inputs"]["length"])
        out_p = tmp_path / f"comfy_w{len(seen_graphs)}.mp4"
        val = 70 if len(seen_graphs) == 1 else 130
        media._encode_rgb_frames_mp4([np.full((64, 64, 3), val, dtype=np.uint8) for _ in range(h3_len)], out_p, fps=24.0)
        return {"outputs": {"30": {"videos": [str(out_p)]}}}

    monkeypatch.setattr(jm, "_queue_and_wait_with_oom_retry", fake_infer)

    with db.db_conn() as conn:
        conn.execute(
            "INSERT INTO jobs (id, project_id, chunk_id, chunk_index, job_type, model_id, status, created_at) "
            "VALUES ('j1', 'p1', 'c1', 1, 'video', 'minimax_h3', 'running', 'now')"
        )

    payload = {
        "model_id": "minimax_h3",
        "explicit_model": True,
        "params_override": {"auto_tile": True, "h3_mode": "motion_transfer", "deflicker": False, "stabilize_exposure": False},
    }
    asyncio.run(jm._run_video_job({"id": "j1", "project_id": "p1", "chunk_id": "c1", "payload_json": json.dumps(payload)}))

    assert len(seen_graphs) == 2
    # Window 1: 124f, no prefix bridge, and does NOT prematurely attach the chained end anchor
    assert seen_graphs[0]["20"]["inputs"]["length"] == 124
    assert "13f" not in seen_graphs[0]
    assert "15_0" in seen_graphs[0] and "15_1" not in seen_graphs[0]
    # Window 2: [102..150) = 48f -> padded to 56f, keeps homogeneous source guide ["12", 0] (no 13f domain splice),
    # swaps <Picture 1> (15_0) to Window 1's rendered f102 anchor, and binds chained_end onto 15_1
    assert seen_graphs[1]["20"]["inputs"]["length"] == 56
    assert "13f" not in seen_graphs[1]
    assert seen_graphs[1]["21"]["inputs"]["image"] == ["12", 0]
    assert seen_graphs[1]["15_0"]["inputs"]["image"].endswith("_h3_w1_anc.png")
    assert "15_0" in seen_graphs[1] and "15_1" in seen_graphs[1]

    with db.db_conn() as conn:
        vt = dict(conn.execute("SELECT * FROM video_takes WHERE chunk_id='c1' AND is_active=1").fetchone())
    used = json.loads(vt["params_json"])
    assert used["auto_tiled"] is True
    assert used["tile_windows"] == [[0, 124], [102, 150]]
    assert used["tile_overlap"] == 22
    final_frames = media.extract_frames_rgb(Path(vt["file_path"]))
    assert len(final_frames) == 150


def test_optical_flow_morph_blend_eliminates_shifted_feature_double_exposure() -> None:
    # Two 96x96 frames where a bright 22x22 subject sits at x=[20..42) in Window 1 and x=[34..56) in Window 2
    a = np.full((96, 96, 3), 24, dtype=np.uint8)
    b = np.full((96, 96, 3), 24, dtype=np.uint8)
    a[36:58, 20:42] = (230, 160, 240)
    b[36:58, 34:56] = (230, 160, 240)

    mid = media._morph_blend_frame_pair(a, b, 0.5)
    # Naive 50/50 alpha blend would dilute peak brightness at the non-overlapping flanks and split energy;
    # optical-flow morph shifts both patches to center around x=[27..49) at near-full intensity (>200).
    center_patch_mean = float(mid[40:54, 31:45, 0].mean())
    left_ghost_flank = float(mid[40:54, 20:24, 0].mean())
    right_ghost_flank = float(mid[40:54, 52:56, 0].mean())
    assert center_patch_mean > 195.0
    assert left_ghost_flank < 75.0
    assert right_ghost_flank < 75.0
