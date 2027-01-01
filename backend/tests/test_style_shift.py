"""Unit tests for Phase 3 EEAAO Rapid Style-Shifts & SAM3 Selective Object/Clothing Layering."""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from app import characters_service, db, director_actions, media, style_catalog, style_shift


def _setup_test_db(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(db.config, "DB_PATH", tmp_path / "test_shift.db")
    monkeypatch.setattr(db.config, "DATA_DIR", tmp_path)
    db.init_db()


def test_beat_normalization_and_quick_flash_builder():
    # Gap filling inserts reuse_base=True beats for uncovered spans
    beats = style_shift.normalize_style_shift_beats(
        [
            {"start_frame": 10, "end_frame": 18, "style_profile_id": "sty_anime"},
            {"start_frame": 26, "end_frame": 34, "style_profile_id": "sty_ink"},
        ],
        total_frames=44,
        base_style_id="sty_base",
        fill_gaps_with_base=True,
    )
    assert [(b["start_frame"], b["end_frame"], b["style_profile_id"], b["reuse_base"]) for b in beats] == [
        (0, 10, "sty_base", True),
        (10, 18, "sty_anime", False),
        (18, 26, "sty_base", True),
        (26, 34, "sty_ink", False),
        (34, 44, "sty_base", True),
    ]

    # Overlapping beats must fail closed
    with pytest.raises(ValueError, match="Overlapping"):
        style_shift.normalize_style_shift_beats(
            [
                {"start_frame": 0, "end_frame": 12, "style_profile_id": "sty_a"},
                {"start_frame": 10, "end_frame": 20, "style_profile_id": "sty_b"},
            ],
            total_frames=24,
        )

    # Quick flash builder with bookends
    flash = style_shift.build_quick_flash_beats(
        40,
        ["sty_anime", "sty_ink", "sty_arcane"],
        beat_frames=8,
        base_style_id="sty_base",
        bookend_frames=8,
    )
    assert flash[0] == {"start_frame": 0, "end_frame": 8, "style_profile_id": "sty_base", "reuse_base": True}
    assert flash[-1] == {"start_frame": 32, "end_frame": 40, "style_profile_id": "sty_base", "reuse_base": True}
    assert [b["style_profile_id"] for b in flash[1:-1]] == ["sty_anime", "sty_ink", "sty_arcane"]


def test_full_frame_montage_transitions_and_mp4_write(tmp_path: Path):
    w, h = 160, 120
    # Base frames = dark blue; Beat 1 (f6..f14) = bright red; Beat 2 (f14..f20) = bright green
    base = [np.full((h, w, 3), (180, 30, 20), dtype=np.uint8) for _ in range(20)]
    beat1 = [np.full((h, w, 3), (20, 20, 210), dtype=np.uint8) for _ in range(8)]
    beat2 = [np.full((h, w, 3), (30, 210, 30), dtype=np.uint8) for _ in range(6)]
    beats = [
        {"start_frame": 0, "end_frame": 6, "style_profile_id": "base", "reuse_base": True},
        {"start_frame": 6, "end_frame": 14, "style_profile_id": "anime", "reuse_base": False},
        {"start_frame": 14, "end_frame": 20, "style_profile_id": "ink", "reuse_base": False},
    ]

    # 1) Hard cut
    hc, bnd = style_shift.compose_beat_rgb_frames(
        beats, {1: beat1, 2: beat2}, 20, w, h, base_frames=base, transition="hard_cut"
    )
    assert len(hc) == 20
    assert bnd == [6, 14]
    assert int(hc[5][60, 80, 0]) == 180  # base blue
    assert int(hc[6][60, 80, 2]) == 210  # beat1 red
    assert int(hc[14][60, 80, 1]) == 210  # beat2 green

    # 2) Flash pop lifts brightness at boundary frame 6
    fp, _ = style_shift.compose_beat_rgb_frames(
        beats, {1: beat1, 2: beat2}, 20, w, h, base_frames=base, transition="flash_pop"
    )
    assert fp[6].mean() > hc[6].mean() + 30.0

    # 3) Ripple wipe blends top of frame to new style while bottom still shows prior style
    rw, _ = style_shift.compose_beat_rgb_frames(
        beats, {1: beat1, 2: beat2}, 20, w, h, base_frames=base, transition="ripple_wipe", transition_frames=4
    )
    # On first ripple frame (f6), top row has shifted toward red while bottom row is still mostly base blue
    assert rw[6][4, 80, 2] > rw[6][h - 5, 80, 2] + 40

    # 4) Write MP4 and read back exact frame count & dimensions
    out_mp4 = tmp_path / "montage.mp4"
    style_shift.write_bgr_frames_to_mp4(rw, out_mp4, fps=16.0)
    decoded = style_shift.read_video_frames(out_mp4)
    assert len(decoded) == 20
    assert decoded[0].shape == (h, w, 3)


def test_sam3_refined_alpha_ripple_wipe_and_webm_alpha_encode(tmp_path: Path):
    w, h = 160, 120
    # Synthetic white jacket box [30..90, 50..110] on black background
    matte_frame = np.zeros((h, w), dtype=np.uint8)
    matte_frame[30:90, 50:110] = 255
    matte_seq = [matte_frame.copy() for _ in range(12)]
    bgr_seq = [np.full((h, w, 3), (40, 200, 240), dtype=np.uint8) for _ in range(12)]

    # Frames 0..3 inactive (reuse_base), frames 4..11 active with 4-frame ripple entry at f4
    active_flags = [False] * 4 + [True] * 8
    alphas = style_shift.build_refined_alpha_sequence(
        matte_seq,
        total_frames=12,
        target_size=(w, h),
        feather_px=2,
        dilate_px=1,
        active_frame_flags=active_flags,
        transition="ripple_wipe",
        transition_frames=4,
        beat_entry_frames=[4],
    )
    assert len(alphas) == 12
    # Inactive base frames must be 100% transparent (0 alpha)
    assert int(alphas[0].max()) == 0
    assert int(alphas[3].max()) == 0
    # First ripple frame f4: upper part of object (y=36) reveals before lower part (y=84)
    assert int(alphas[4][36, 80]) > int(alphas[4][84, 80]) + 80
    # After ripple completes (f9): full object interior is opaque, background stays 0
    assert int(alphas[9][60, 80]) > 240
    assert int(alphas[9][5, 5]) == 0

    # Encode real transparent WebM VP9 Alpha (yuva420p + alpha_mode=1) and verify via ffprobe
    out_webm = tmp_path / "layer_sam3.webm"
    _, written = style_shift.encode_rgba_frames_to_webm_alpha(bgr_seq, alphas, out_webm, fps=16.0)
    assert written == 12
    assert out_webm.is_file() and out_webm.stat().st_size > 200
    ffprobe = media.find_ffprobe()
    probe = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_name:stream_tags=alpha_mode",
            "-of", "default=noprint_wrappers=1",
            str(out_webm),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "codec_name=vp9" in probe.stdout
    assert "TAG:alpha_mode=1" in probe.stdout
    decoded_rgba = style_shift.read_webm_rgba_frames(out_webm, target_size=(w, h))
    assert len(decoded_rgba) == 12
    assert int(decoded_rgba[0][:, :, 3].max()) <= 4
    assert int(decoded_rgba[9][60, 80, 3]) >= 220
    assert int(decoded_rgba[9][5, 5, 3]) <= 4

    # Build 6-frame SAM3 mask preview contact strip
    strip_png = tmp_path / "mask_preview.png"
    style_shift.build_mask_preview_strip(bgr_seq, matte_seq, strip_png, num_tiles=6)
    img = cv2.imread(str(strip_png))
    assert img is not None
    assert img.shape[1] == 240 * 6


def test_nle_style_shift_api_and_director_action_normalization(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    from app import auth
    from app.main import app

    _setup_test_db(tmp_path, monkeypatch)
    monkeypatch.setattr(auth, "_is_direct_localhost", lambda request: True)

    now = db.utc_now()
    proj_id = db.new_id("proj")
    chunk_id = db.new_id("chk")
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO projects (
                id, name, work_dir, series_name, width, height, effective_fps,
                created_at, updated_at
            ) VALUES (?, 'Shift Test', ?, 'Shift Series', 320, 240, 16.0, ?, ?)
            """,
            (proj_id, str(work_dir), now, now),
        )
        default_sp = characters_service.ensure_default_style_profile(conn, "Shift Series", project_id=proj_id)
        anime_sp = style_catalog.seed_preset_into_series(conn, "Shift Series", "cel_anime_90s")
        conn.execute(
            """
            INSERT INTO chunks (
                id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length
            ) VALUES (?, ?, 3, 1, 0, 1, 0.0, 2.0, 2.0, 32, 33, 33)
            """,
            (chunk_id, proj_id),
        )

        # Director action normalization resolves both seeded ID and unseeded built-in preset_key!
        norm = director_actions.normalize_card(
            conn,
            proj_id,
            chunk_id,
            {
                "id": "act_1",
                "type": "style_shift_layer",
                "label": "Anime jacket shift",
                "summary": "Shift jacket to cel anime and ink",
                "chunk_id": chunk_id,
                "shift_scope": "sam3_mask",
                "mask_prompt": "red leather jacket",
                "shift_track": "G2",
                "shift_transition": "ripple_wipe",
                "shift_transition_frames": 6,
                "shift_beats": [
                    {"start_frame": 0, "end_frame": 16, "style_profile_id": anime_sp["id"]},
                    {"start_frame": 16, "end_frame": 32, "style_profile_id": "graphic_novel_ink"},
                ],
            },
        )
        assert norm["shift_scope"] == "sam3_mask"
        assert norm["mask_prompt"] == "red leather jacket"
        assert norm["shift_beats"][0]["style_profile_id"] == anime_sp["id"]
        assert norm["shift_beats"][1]["style_profile_id"] == "preset:graphic_novel_ink"

        # Missing mask_prompt for sam3_mask fails closed
        with pytest.raises(ValueError, match="mask_prompt"):
            director_actions.normalize_card(
                conn,
                proj_id,
                chunk_id,
                {
                    "id": "act_2",
                    "type": "style_shift_layer",
                    "chunk_id": chunk_id,
                    "shift_scope": "sam3_mask",
                    "shift_beats": [{"start_frame": 0, "end_frame": 16, "style_profile_id": anime_sp["id"]}],
                },
            )

    # FastAPI route test (with lightweight stub job_manager so no GPU worker spins up)
    queued_calls = []

    class _StubJM:
        async def enqueue_job(self, **kwargs):
            j = {"id": "job_test_shift", "status": "queued", **kwargs}
            queued_calls.append(j)
            return j

        def notify_wakeup(self):
            pass

    with TestClient(app) as client:
        app.state.job_manager = _StubJM()
        # Missing mask_prompt returns 400
        r_bad = client.post(
            f"/api/v1/projects/{proj_id}/nle/layers/style-shift",
            json={
                "chunk_id": chunk_id,
                "scope": "sam3_mask",
                "beats": [{"start_frame": 0, "end_frame": 16, "style_profile_id": anime_sp["id"]}],
            },
        )
        assert r_bad.status_code == 400

        # Valid full-frame EEAAO request gap-fills base beats and enqueues style_shift_layer job
        r_ok = client.post(
            f"/api/v1/projects/{proj_id}/nle/layers/style-shift",
            json={
                "chunk_id": chunk_id,
                "scope": "full_frame",
                "track": "G2",
                "transition": "flash_pop",
                "beats": [{"start_frame": 8, "end_frame": 24, "style_profile_id": anime_sp["id"]}],
            },
        )
        assert r_ok.status_code == 200
        data = r_ok.json()
        assert len(data["beats"]) == 3
        assert data["beats"][0]["reuse_base"] is True
        assert data["beats"][1]["style_profile_id"] == anime_sp["id"]
        assert data["beats"][2]["reuse_base"] is True
        assert len(queued_calls) == 1
        assert queued_calls[0]["job_type"] == "style_shift_layer"
        assert default_sp == data["beats"][0]["style_profile_id"]


def test_sam3_replace_clean_plate_dilation_telea_and_pixel_lock():
    w, h = 160, 120
    # Default target mask prompt resolution priority
    assert (
        style_shift.resolve_default_target_mask_prompt("glowing helm", "glowing cyan sci-fi helm", "Einar")
        == "glowing helm"
    )
    assert (
        style_shift.resolve_default_target_mask_prompt(None, "glowing cyan sci-fi helm, rotating slowly", None)
        == "glowing cyan sci-fi helm"
    )
    assert style_shift.resolve_default_target_mask_prompt(None, "", "Einar (Primary)") == "Einar (Primary)"

    # Uniform blue-gray cabin background with a bright magenta object in the center
    bg = np.full((h, w, 3), (120, 95, 70), dtype=np.uint8)
    # Add distinctive corner texture that must stay 100% untouched after clean-plate compositing
    bg[0:14, 0:14] = (15, 220, 45)
    src_frame = bg.copy()
    src_frame[48:72, 68:92] = (230, 10, 245)  # 24x24 foreground object to erase

    raw_matte = np.zeros((h, w), dtype=np.uint8)
    raw_matte[48:72, 68:92] = 255

    # Generous dilation (16px) expands 24x24 box well past original edges to cover ears/spokes
    dilated = style_shift.dilate_matte_frames([raw_matte], dilate_px=16, target_size=(w, h))
    assert len(dilated) == 1
    ys, xs = np.where(dilated[0] > 128)
    assert int(xs.max() - xs.min() + 1) >= 52
    assert int(ys.max() - ys.min() + 1) >= 52
    assert int(dilated[0][5, 5]) == 0

    # Telea inpaint completely removes the bright magenta foreground from the interior
    telea = style_shift.inpaint_video_frames_telea([src_frame], dilated, inpaint_radius=7)
    assert len(telea) == 1
    center_rgb = telea[0][60, 80]
    assert abs(int(center_rgb[2]) - 70) < 25  # magenta R=245 erased back to ~70

    # Pixel-locked clean-plate composite keeps unmasked background pixels byte-identical to G1
    fake_rendered_cp = [np.full((h, w, 3), (118, 96, 72), dtype=np.uint8)]
    comp = style_shift.composite_clean_plate_over_base([src_frame], fake_rendered_cp, dilated, feather_px=4)
    assert np.array_equal(comp[0][0:14, 0:14], src_frame[0:14, 0:14])
    assert abs(int(comp[0][60, 80, 2]) - 72) <= 2

    # Natural-language mask placement summary
    placement = style_shift.describe_mask_placement(raw_matte)
    assert "center" in placement and "%" in placement


def test_sam3_replace_silhouette_free_motion_guide_and_target_side_webm_alpha(tmp_path: Path):
    w, h = 160, 120
    n_frames = 10
    # Empty clean plate (dark slate background)
    clean_plate = [np.full((h, w, 3), (50, 45, 40), dtype=np.uint8) for _ in range(n_frames)]

    # Old source subject was a NARROW vertical strip (width=16) translating right by 4px/frame
    source_mattes = []
    for t in range(n_frames):
        m = np.zeros((h, w), dtype=np.uint8)
        cx = 40 + t * 4
        m[35:85, cx - 8 : cx + 8] = 255
        source_mattes.append(m)

    # New replacement object on frame 0 is a WIDER glowing cyan holographic helm (width=52, exceeds old 16px mask!)
    anchor_rep = clean_plate[0].copy()
    anchor_rep[45:75, 14:66] = (245, 225, 30)  # BGR cyan-yellow glow centered at x=40

    guide = style_shift.build_silhouette_free_motion_guide(
        clean_plate,
        anchor_rep,
        source_mattes,
        anchor_index=0,
    )
    assert len(guide) == n_frames
    # Measure centroid of bright cyan pixels on frame 0 vs frame 9 — should track right by ~36px
    c0_xs = np.where(guide[0][:, :, 0] > 180)[1]
    c9_xs = np.where(guide[-1][:, :, 0] > 180)[1]
    assert c0_xs.size > 400 and c9_xs.size > 400
    assert float(c9_xs.mean()) - float(c0_xs.mean()) >= 28.0
    # Zero old-subject red pixels anywhere in the guide
    assert int(guide[-1][:, :, 2].max()) < 80

    # Target-side SAM 3.1 matte extracted on the NEW wider replacement render (NOT clipped to old narrow mask!)
    target_mattes = []
    for t in range(n_frames):
        tm = np.zeros((h, w), dtype=np.uint8)
        cx = 40 + t * 4
        tm[45:75, max(0, cx - 26) : min(w, cx + 26)] = 255
        target_mattes.append(tm)

    alphas = style_shift.build_refined_alpha_sequence(
        target_mattes,
        total_frames=n_frames,
        target_size=(w, h),
        feather_px=2,
        dilate_px=1,
        active_frame_flags=[True] * n_frames,
        transition="hard_cut",
    )
    # Verify outer wing of the NEW wider silhouette (x=20 on f0, OUTSIDE old narrow [32..48] mask!) is opaque!
    assert int(source_mattes[0][60, 20]) == 0
    assert int(alphas[0][60, 20]) > 220
    # Unmasked background corner remains 100% transparent
    assert int(alphas[0][4, 4]) == 0

    out_webm = tmp_path / "layer_sam3_replace.webm"
    _, written = style_shift.encode_rgba_frames_to_webm_alpha(guide, alphas, out_webm, fps=16.0)
    assert written == n_frames
    assert out_webm.is_file() and out_webm.stat().st_size > 200

    ffprobe = media.find_ffprobe()
    probe = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,width,height,nb_read_frames:stream_tags=alpha_mode",
            "-of",
            "default=noprint_wrappers=1",
            str(out_webm),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "codec_name=vp9" in probe.stdout
    assert f"width={w}" in probe.stdout
    assert f"height={h}" in probe.stdout
    assert f"nb_read_frames={n_frames}" in probe.stdout
    assert "TAG:alpha_mode=1" in probe.stdout
    decoded_rgba = style_shift.read_webm_rgba_frames(out_webm, target_size=(w, h))
    assert len(decoded_rgba) == n_frames
    assert int(decoded_rgba[0][60, 20, 3]) >= 200
    assert int(decoded_rgba[0][4, 4, 3]) <= 4


def test_sam3_replace_api_route_atomic_clean_plate_revision_and_director_action(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    from app import auth
    from app.main import app
    from app.routes import nle as nle_routes

    _setup_test_db(tmp_path, monkeypatch)
    monkeypatch.setattr(auth, "_is_direct_localhost", lambda request: True)

    now = db.utc_now()
    proj_id = db.new_id("proj")
    chunk_id = db.new_id("chk")
    char_id = db.new_id("chr")
    form_id = db.new_id("frm")
    orig_take_id = db.new_id("vt")
    cp_take_id = db.new_id("vt")
    work_dir = tmp_path / "work_rep"
    work_dir.mkdir(parents=True, exist_ok=True)

    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO projects (
                id, name, work_dir, series_name, width, height, effective_fps,
                created_at, updated_at
            ) VALUES (?, 'Replace Test', ?, 'Replace Series', 320, 240, 16.0, ?, ?)
            """,
            (proj_id, str(work_dir), now, now),
        )
        default_sp = characters_service.ensure_default_style_profile(conn, "Replace Series", project_id=proj_id)
        conn.execute(
            """
            INSERT INTO chunks (
                id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length
            ) VALUES (?, ?, 5, 1, 0, 1, 0.0, 2.0, 2.0, 32, 33, 33)
            """,
            (chunk_id, proj_id),
        )
        conn.execute(
            """
            INSERT INTO characters (id, series_name, name, faction, notes, created_at, updated_at)
            VALUES (?, 'Replace Series', 'Captain Einar', 'Vanguard', '', ?, ?)
            """,
            (char_id, now, now),
        )
        conn.execute(
            """
            INSERT INTO character_forms (
                id, character_id, name, form_type, source_description, target_description, created_at, updated_at
            ) VALUES (?, ?, 'Primary', 'primary', '', 'Bearded scavenger captain with brass bionic arm', ?, ?)
            """,
            (form_id, char_id, now, now),
        )
        conn.execute(
            """
            INSERT INTO video_takes (
                id, chunk_id, version, model_id, file_path, is_active, created_at
            ) VALUES (?, ?, 1, 'minimax_h3', ?, 1, ?)
            """,
            (orig_take_id, chunk_id, str(work_dir / "orig.mp4"), now),
        )
        conn.execute(
            """
            INSERT INTO video_takes (
                id, chunk_id, version, model_id, file_path, is_active, created_at
            ) VALUES (?, ?, 2, 'clean_plate_sam3', ?, 0, ?)
            """,
            (cp_take_id, chunk_id, str(work_dir / "clean_plate.mp4"), now),
        )

        # 1) Director action normalization for sam3_replace (object swap & character swap)
        norm_obj = director_actions.normalize_card(
            conn,
            proj_id,
            chunk_id,
            {
                "id": "act_rep_1",
                "type": "style_shift_layer",
                "label": "Holo ship helm",
                "chunk_id": chunk_id,
                "shift_scope": "sam3_replace",
                "source_mask_prompt": "wooden ship wheel",
                "replacement_prompt": "glowing cyan holographic sci-fi ship helm",
                "clean_plate_dilate_px": 20,
                "auto_clean_plate": True,
                "shift_track": "G2",
            },
        )
        assert norm_obj["shift_scope"] == "sam3_replace"
        assert norm_obj["source_mask_prompt"] == "wooden ship wheel"
        assert norm_obj["replacement_prompt"] == "glowing cyan holographic sci-fi ship helm"
        assert norm_obj["target_mask_prompt"] == "glowing cyan holographic sci-fi ship helm"
        assert norm_obj["clean_plate_dilate_px"] == 20
        assert norm_obj["auto_clean_plate"] is True
        assert norm_obj["shift_beats"] == [
            {"start_frame": 0, "end_frame": 32, "style_profile_id": default_sp, "reuse_base": False}
        ]

        # Missing replacement_prompt & replacement_character_form_id fails closed
        with pytest.raises(ValueError, match="replacement_prompt"):
            director_actions.normalize_card(
                conn,
                proj_id,
                chunk_id,
                {
                    "id": "act_rep_bad",
                    "type": "style_shift_layer",
                    "chunk_id": chunk_id,
                    "shift_scope": "sam3_replace",
                    "source_mask_prompt": "wooden ship wheel",
                },
            )

        # 2) Atomic G1 clean-plate + G2 replacement layer NLE revision commit
        proj_row = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (proj_id,)).fetchone())
        rev_state = nle_routes.publish_nle_layer_revision(
            conn,
            proj_row,
            chunk_id,
            {
                "id": "ly_rep_1",
                "track": "G2",
                "label": "#0005 Replace -> Holo helm",
                "source_chunk_id": chunk_id,
                "source_chunk_index": 5,
                "file_name": "ly_rep_1.webm",
                "start_frame": 0,
                "dur_frames": 32,
                "opacity": 1.0,
                "visible": True,
                "mode": "style_shift_replace",
            },
            summary="Replace (G2 + G1 Clean Plate)",
            update_chunk_video_take_id=cp_take_id,
        )
        assert rev_state["revision"]["items"][0]["video_take_id"] == cp_take_id
        assert len(rev_state["revision"]["layers"]) == 1
        assert rev_state["revision"]["layers"][0]["track"] == "G2"
        assert rev_state["can_undo"] is True

    # 3) FastAPI route validation & enqueue tests for sam3_replace
    queued_calls = []

    class _StubJM:
        async def enqueue_job(self, **kwargs):
            j = {"id": f"job_rep_{len(queued_calls) + 1}", "status": "queued", **kwargs}
            queued_calls.append(j)
            return j

        def notify_wakeup(self):
            pass

    with TestClient(app) as client:
        app.state.job_manager = _StubJM()

        # Missing source_mask_prompt -> 400
        r1 = client.post(
            f"/api/v1/projects/{proj_id}/nle/layers/style-shift",
            json={
                "chunk_id": chunk_id,
                "scope": "sam3_replace",
                "replacement_prompt": "glowing cyan holographic sci-fi ship helm",
            },
        )
        assert r1.status_code == 400

        # Missing replacement_prompt and replacement_character_form_id -> 400
        r2 = client.post(
            f"/api/v1/projects/{proj_id}/nle/layers/style-shift",
            json={
                "chunk_id": chunk_id,
                "scope": "sam3_replace",
                "source_mask_prompt": "wooden ship wheel",
            },
        )
        assert r2.status_code == 400

        # Unknown replacement_character_form_id -> 400
        r3 = client.post(
            f"/api/v1/projects/{proj_id}/nle/layers/style-shift",
            json={
                "chunk_id": chunk_id,
                "scope": "sam3_replace",
                "source_mask_prompt": "cartoon pilot",
                "replacement_character_form_id": "frm_does_not_exist",
            },
        )
        assert r3.status_code == 400

        # Valid object replacement with empty beats -> auto-fills full-clip beat in active style
        r_obj = client.post(
            f"/api/v1/projects/{proj_id}/nle/layers/style-shift",
            json={
                "chunk_id": chunk_id,
                "scope": "sam3_replace",
                "source_mask_prompt": "wooden ship wheel",
                "replacement_prompt": "glowing cyan holographic sci-fi ship helm",
                "auto_clean_plate": True,
                "clean_plate_dilate_px": 18,
                "track": "G3",
                "beats": [],
            },
        )
        assert r_obj.status_code == 200
        d_obj = r_obj.json()
        assert d_obj["scope"] == "sam3_replace"
        assert d_obj["track"] == "G3"
        assert d_obj["auto_clean_plate"] is True
        assert d_obj["clean_plate_dilate_px"] == 18
        assert d_obj["target_mask_prompt"] == "glowing cyan holographic sci-fi ship helm"
        assert len(d_obj["beats"]) == 1
        assert d_obj["beats"][0]["style_profile_id"] == default_sp
        assert d_obj["beats"][0]["start_frame"] == 0 and d_obj["beats"][0]["end_frame"] == 32

        # Valid character replacement using Character Bible form -> resolves cast name for target SAM3 alpha
        r_char = client.post(
            f"/api/v1/projects/{proj_id}/nle/layers/style-shift",
            json={
                "chunk_id": chunk_id,
                "scope": "sam3_replace",
                "source_mask_prompt": "cartoon pilot",
                "replacement_character_form_id": form_id,
                "track": "G2",
            },
        )
        assert r_char.status_code == 200
        d_char = r_char.json()
        assert d_char["target_mask_prompt"] == "Captain Einar (Primary)"
        assert len(queued_calls) == 2
        assert queued_calls[1]["payload"]["replacement_character_form_id"] == form_id
        assert queued_calls[1]["payload"]["clean_plate_dilate_px"] == 16

        # Undo NLE revision restores original G1 take and removes G2 layer cleanly
        r_undo = client.post(f"/api/v1/projects/{proj_id}/nle/undo")
        assert r_undo.status_code == 200
        undo_data = r_undo.json()
        assert undo_data["revision"]["items"][0]["video_take_id"] == orig_take_id
        assert undo_data["revision"]["layers"] == []


def test_composite_nle_layers_over_base_and_cast_visual_noun(tmp_path: Path):
    w, h = 120, 90
    base = [np.full((h, w, 3), (30, 40, 50), dtype=np.uint8) for _ in range(6)]
    ov_bgr = [np.full((h, w, 3), (10, 210, 240), dtype=np.uint8) for _ in range(6)]
    ov_alpha = []
    for _ in range(6):
        a = np.zeros((h, w), dtype=np.uint8)
        a[20:70, 30:90] = 255
        ov_alpha.append(a)
    webm_p = tmp_path / "g2_einar.webm"
    style_shift.encode_rgba_frames_to_webm_alpha(ov_bgr, ov_alpha, webm_p, fps=16.0)

    layers = [
        {"id": "ly_g2", "track": "G2", "file_name": "g2_einar.webm", "start_frame": 0, "dur_frames": 6, "opacity": 1.0, "visible": True},
        {"id": "ly_g3", "track": "G3", "file_name": "g2_einar.webm", "start_frame": 0, "dur_frames": 6, "opacity": 1.0, "visible": True},
    ]
    comp = style_shift.composite_nle_layers_over_base(
        base,
        layers,
        layers_dir=tmp_path,
        chunk_tl_start=0,
        target_track="G3",
    )
    assert len(comp) == 6
    # G2 interior was composited over G1, while unmasked corner stayed identical to base
    assert int(comp[0][45, 60, 2]) > 200
    assert np.array_equal(comp[0][4, 4], base[0][4, 4])
    assert style_shift.sam3_visual_noun_for_cast("character") == "person, character"
    assert style_shift.sam3_visual_noun_for_cast("ship") == "vehicle, ship"
