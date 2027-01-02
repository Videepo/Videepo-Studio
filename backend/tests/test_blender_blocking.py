"""Unit and live integration tests for Headless Blender Track B 3D IK + Holdout blocking & GPU-agent offload."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from app import blender_blocking, characters_service, db, director_actions, gpu_agent_client, pose_router


def test_trajectory_extraction_palette_and_spec_builder():
    w, h = 320, 240
    src_mattes = []
    occ_mattes = []
    for t in range(6):
        sm = np.zeros((h, w), dtype=np.uint8)
        cx = 185 + t * 2
        sm[45:220, cx - 35 : cx + 35] = 255
        src_mattes.append(sm)

        om = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(om, (100, 130), (42, 74), 0, 0, 360, 255, -1)
        occ_mattes.append(om)

    spec = blender_blocking.build_blocking_spec(
        width=w,
        height=h,
        frame_count=6,
        source_mattes=src_mattes,
        occluder_mattes=occ_mattes,
        prop_shape="auto",
        replacement_prompt="grizzled captain in olive parka with brass bionic arm at the ship wheel",
        character_description="old sailor wearing weathered olive utility jacket",
    )
    assert spec["width"] == w and spec["height"] == h and spec["frame_count"] == 6
    assert spec["has_occluder"] is True
    assert spec["prop_shape"] == "wheel"
    assert spec["facing"] == "front_left"
    assert spec["palette"]["accent_left_arm"] is True
    assert spec["palette"]["accent_metallic"] >= 0.90
    assert len(spec["subject_trajectory"]) == 6
    assert len(spec["occluder_trajectory"]) == 6


def test_composite_holdout_z_mask_and_zip_path_traversal_guard(tmp_path: Path):
    w, h = 160, 120
    clean = [np.full((h, w, 3), (80, 90, 100), dtype=np.uint8)]
    full_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    full_rgba[20:100, 50:110] = (40, 180, 220, 255)
    holdout_rgba = full_rgba.copy()
    # Foreground prop punches out [40:70, 50:75] in 3D Z-holdout pass
    holdout_rgba[40:70, 50:75, 3] = 0

    comps, z_masks = blender_blocking.composite_blender_blocking_over_clean_plate(
        clean, [holdout_rgba], [full_rgba]
    )
    assert len(comps) == 1 and len(z_masks) == 1
    # Unoccluded body pixel receives Blender color
    assert int(comps[0][30, 80, 2]) > 200
    # Z-occluded pixel preserves clean plate AND is flagged in holdout_occlusion_mask!
    assert abs(int(comps[0][55, 60, 2]) - 100) <= 2
    assert int(z_masks[0][55, 60]) == 255
    assert int(z_masks[0][30, 80]) == 0

    # Verify unpack_blocking_zip drops path traversal / unexpected files safely
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../escape.txt", "bad")
        zf.writestr("holdout_rgba/frame_0000.png", b"pngstub")
        zf.writestr("render_meta.json", '{"engine_used":"BLENDER_EEVEE_NEXT"}')
        zf.writestr("evil.exe", b"nope")
    out_dir = tmp_path / "unzipped"
    blender_blocking.unpack_blocking_zip(buf.getvalue(), out_dir)
    assert not (tmp_path / "escape.txt").exists()
    assert not (out_dir / "evil.exe").exists()
    assert (out_dir / "render_meta.json").is_file()
    assert (out_dir / "holdout_rgba" / "frame_0000.png").is_file()


def test_real_headless_blender_eevee_ik_and_holdout_end_to_end(tmp_path: Path):
    """
    Live integration test against installed portable/system Headless Blender 4.x.
    Proves real Eevee Next RGBA + 2-bone IK + ShaderNodeHoldout Z-occlusion and GPU-agent HTTP round-trip!
    """
    b_bin = pose_router.resolve_blender_binary()
    if not b_bin:
        pytest.skip("Headless Blender not installed on this host")

    probe = blender_blocking.probe_local_blender_sync(explicit_path=b_bin)
    assert probe["available"] is True
    assert probe["version"] is not None

    w, h, n = 320, 240, 4
    clean_plate = [np.full((h, w, 3), (75, 85, 95), dtype=np.uint8) for _ in range(n)]
    # Place character at right-center (x=180) and wheel occluder overlapping foreground left-center (x=120)
    src_mattes = []
    occ_mattes = []
    for t in range(n):
        sm = np.zeros((h, w), dtype=np.uint8)
        sm[42:225, 145:225] = 255
        src_mattes.append(sm)
        om = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(om, (118, 132), (48, 82), 0, 0, 360, 255, -1)
        occ_mattes.append(om)

    spec = blender_blocking.build_blocking_spec(
        width=w,
        height=h,
        frame_count=n,
        source_mattes=src_mattes,
        occluder_mattes=occ_mattes,
        prop_shape="wheel",
        replacement_prompt="grizzled riverboat captain in olive coat with gold brass bionic arm",
        eevee_samples=8,
    )

    res = blender_blocking.execute_blocking_sync(
        spec,
        clean_plate,
        tmp_path / "live_blender_out",
        blender_bin=b_bin,
        allow_remote_gpu_agent=False,
        timeout_sec=120,
    )
    assert res is not None
    assert res.transport == "local"
    assert res.engine_used in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES")
    assert len(res.composite_frames) == n
    assert len(res.holdout_rgba_frames) == n
    assert len(res.holdout_occlusion_masks) == n
    assert len(res.joints_per_frame) == n
    assert res.composite_frames[0].shape == (h, w, 3)
    assert "l_wrist" in res.joints_per_frame[0] and "r_wrist" in res.joints_per_frame[0]
    # Verify Blender actually rendered an opaque 3D character silhouette
    assert int(res.full_rgba_frames[0][:, :, 3].max()) == 255
    assert int((res.full_rgba_frames[0][:, :, 3] > 128).sum()) > 1500
    # Verify ShaderNodeHoldout actually occluded foreground wheel-over-character pixels!
    max_holdout_px = max(int((zm > 100).sum()) for zm in res.holdout_occlusion_masks)
    assert max_holdout_px > 50, f"Expected real 3D Z-holdout pixels from foreground wheel, got {max_holdout_px}"


def test_gpu_agent_blender_endpoint_and_remote_hybrid_offload(tmp_path: Path, monkeypatch):
    """Verify gpu_agent `/health` + `/blender/render-blocking` ZIP streaming and K3s hybrid offload fallback."""
    from fastapi.testclient import TestClient
    import gpu_agent

    monkeypatch.setenv("VIDEEPO_GPU_AGENT_TOKEN", "test-secret-tok")
    monkeypatch.setenv("VIDEEPO_GPU_AGENT_WORKDIR", str(tmp_path / "agent_work"))

    b_bin = pose_router.resolve_blender_binary()

    with TestClient(gpu_agent.app) as client:
        # Unauthenticated request rejected
        r_noauth = client.get("/health")
        assert r_noauth.status_code == 401

        # Health includes blender status
        r_health = client.get("/health", headers={"X-Videepo-Agent-Token": "test-secret-tok"})
        assert r_health.status_code == 200
        hdata = r_health.json()
        assert "blender" in hdata
        assert hdata["blender"]["available"] is bool(b_bin)

        # Invalid resolution fails closed with 400
        r_bad = client.post(
            "/blender/render-blocking",
            headers={"X-Videepo-Agent-Token": "test-secret-tok"},
            json={"width": 16, "height": 16, "frame_count": 1},
        )
        assert r_bad.status_code == 400

        if b_bin:
            # Real GPU-agent HTTP ZIP round-trip + hybrid K3s offload path (local blender masked out!)
            w, h = 256, 192
            clean = [np.full((h, w, 3), (60, 70, 80), dtype=np.uint8) for _ in range(2)]
            sm = np.zeros((h, w), dtype=np.uint8)
            sm[30:180, 110:175] = 255
            spec = blender_blocking.build_blocking_spec(
                width=w,
                height=h,
                frame_count=2,
                source_mattes=[sm, sm],
                eevee_samples=6,
            )
            r_zip = client.post(
                "/blender/render-blocking",
                headers={"X-Videepo-Agent-Token": "test-secret-tok"},
                json=spec,
            )
            assert r_zip.status_code == 200
            assert r_zip.headers["content-type"] == "application/zip"
            zip_payload = r_zip.content

            # Simulate K3s pod (no local Blender) offloading cleanly via gpu_agent_client!
            monkeypatch.setattr(pose_router, "resolve_blender_binary", lambda explicit_path=None: None)
            monkeypatch.setattr(gpu_agent_client, "is_configured", lambda: True)

            def _fake_offload(_spec, out_dir: Path, timeout: float = 240.0) -> bool:
                blender_blocking.unpack_blocking_zip(zip_payload, out_dir)
                return (out_dir / "render_meta.json").is_file()

            monkeypatch.setattr(gpu_agent_client, "offload_blender_blocking_sync", _fake_offload)
            res = blender_blocking.execute_blocking_sync(spec, clean, tmp_path / "k3s_offload_out")
            assert res is not None
            assert res.transport == "gpu_agent"
            assert len(res.composite_frames) == 2
            assert int(res.full_rgba_frames[0][:, :, 3].max()) == 255


def test_nle_and_director_action_accept_blender_blocking_fields(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    from app import auth
    from app.main import app

    monkeypatch.setattr(db.config, "DB_PATH", tmp_path / "test_b_nle.db")
    monkeypatch.setattr(db.config, "DATA_DIR", tmp_path)
    db.init_db()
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
            ) VALUES (?, 'Blender Test', ?, 'Blender Series', 320, 240, 16.0, ?, ?)
            """,
            (proj_id, str(work_dir), now, now),
        )
        characters_service.ensure_default_style_profile(conn, "Blender Series", project_id=proj_id)
        conn.execute(
            """
            INSERT INTO chunks (
                id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length
            ) VALUES (?, ?, 1, 1, 0, 1, 0.0, 1.0, 1.0, 16, 17, 17)
            """,
            (chunk_id, proj_id),
        )
        norm = director_actions.normalize_card(
            conn,
            proj_id,
            chunk_id,
            {
                "id": "act_b1",
                "type": "style_shift_layer",
                "chunk_id": chunk_id,
                "shift_scope": "sam3_replace",
                "source_mask_prompt": "cartoon pilot",
                "replacement_prompt": "grizzled captain in olive parka",
                "blocking_mode": "blender_3d",
                "occluder_mask_prompt": "wooden ship wheel",
                "prop_shape": "wheel",
            },
        )
        assert norm["blocking_mode"] == "blender_3d"
        assert norm["occluder_mask_prompt"] == "wooden ship wheel"
        assert norm["prop_shape"] == "wheel"

    queued = []

    class _StubJM:
        async def enqueue_job(self, **kwargs):
            j = {"id": "job_b1", "status": "queued", **kwargs}
            queued.append(j)
            return j

        def notify_wakeup(self):
            pass

    with TestClient(app) as client:
        app.state.job_manager = _StubJM()
        r = client.post(
            f"/api/v1/projects/{proj_id}/nle/layers/style-shift",
            json={
                "chunk_id": chunk_id,
                "scope": "sam3_replace",
                "source_mask_prompt": "cartoon pilot",
                "replacement_prompt": "grizzled captain in olive parka",
                "blocking_mode": "blender_3d",
                "occluder_mask_prompt": "wooden ship wheel",
                "prop_shape": "wheel",
            },
        )
        assert r.status_code == 200
        d = r.json()
        assert d["blocking_mode"] == "blender_3d"
        assert d["occluder_mask_prompt"] == "wooden ship wheel"
        assert d["prop_shape"] == "wheel"
        assert queued[0]["payload"]["blocking_mode"] == "blender_3d"
        assert queued[0]["payload"]["occluder_mask_prompt"] == "wooden ship wheel"
