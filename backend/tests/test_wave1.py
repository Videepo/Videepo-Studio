from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import config, db, dojo_engine, embedder, media, model_cache, shot_detector, timeline_export, transcriber  # noqa: E402
from app.main import app  # noqa: E402


def _make_two_scene_video(dst: Path, fps: int = 16) -> Path:
    ffmpeg = media.find_ffmpeg()
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=red:s=320x240:r={fps}:d=2.0",
        "-f", "lavfi", "-i", f"color=c=blue:s=320x240:r={fps}:d=2.0",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=4.0",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map", "[v]", "-map", "2:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return dst


def test_wave1_color_matcher_methods_and_single_pass_finalize(tmp_path: Path):
    rng = np.random.default_rng(7)
    # Cool blue-ish textured frames vs warm orange-ish reference
    src_frames = []
    for i in range(10):
        base = np.zeros((96, 128, 3), dtype=np.uint8)
        base[:, :, 0] = 55
        base[:, :, 1] = 80
        base[:, :, 2] = 175
        noise = rng.integers(-20, 21, size=(96, 128, 3))
        frame = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        # Inject an opening flash on frame 0 to exercise stabilize_exposure + color_match together
        if i == 0:
            frame = np.clip(frame.astype(np.int16) + 55, 0, 255).astype(np.uint8)
        src_frames.append(frame)

    ref_rgb = np.zeros((96, 128, 3), dtype=np.uint8)
    ref_rgb[:, :, 0] = 205
    ref_rgb[:, :, 1] = 125
    ref_rgb[:, :, 2] = 55
    ref_rgb = np.clip(ref_rgb.astype(np.int16) + rng.integers(-18, 19, size=(96, 128, 3)), 0, 255).astype(np.uint8)
    ref_mean = ref_rgb.reshape(-1, 3).mean(axis=0)
    orig_dist = float(np.linalg.norm(src_frames[5].reshape(-1, 3).mean(axis=0) - ref_mean))

    for method in ("mkl", "hm-mvgd-hm", "reinhard"):
        matched = media.color_match_frames(src_frames, ref_rgb, method=method, strength=0.7)
        assert len(matched) == len(src_frames)
        new_dist = float(np.linalg.norm(matched[5].reshape(-1, 3).mean(axis=0) - ref_mean))
        assert new_dist < orig_dist, f"{method} did not move frame closer to reference palette"

    # Guard: solid black fade frames must stay black (no NaN / tint artifact)
    black_frame = np.zeros((96, 128, 3), dtype=np.uint8)
    black_out = media.color_match_frames([black_frame], ref_rgb, method="mkl", strength=0.8)
    assert float(black_out[0].mean()) == 0.0

    # Single-pass finalize_rendered_chunk combining stabilize_exposure + MKL color match
    src_mp4 = tmp_path / "comfy_raw.mp4"
    ref_png = tmp_path / "look_ref.png"
    out_mp4 = tmp_path / "final.mp4"
    media.write_frames_mp4(src_frames, src_mp4, fps=16.0)
    Image.fromarray(ref_rgb).save(ref_png)

    media.finalize_rendered_chunk(
        comfy_output_mp4=src_mp4,
        source_episode=None,
        start_sec=0.0,
        duration_sec=10 / 16.0,
        orig_frame_count=8,
        target_w=128,
        target_h=96,
        target_fps=16.0,
        dst_mp4=out_mp4,
        crf=16,
        color_ref_image=ref_png,
        color_match_strength=0.6,
        stabilize_exposure=True,
        color_match_method="mkl",
    )
    assert out_mp4.is_file()
    out_frames = media.extract_frames_rgb(out_mp4)
    assert len(out_frames) == 8


def test_wave1_dinov2_hdbscan_and_dojo_metrics(tmp_path: Path, monkeypatch):
    # Ensure DINOv2 ONNX is cached in real data/models for CPU test
    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    Image.new("RGB", (160, 120), (150, 40, 200)).save(img_a)
    Image.new("RGB", (160, 120), (210, 130, 35)).save(img_b)

    vec_a, model_used = embedder.compute_image_embedding_with_model(img_a, allow_download=True)
    vec_b, _ = embedder.compute_image_embedding_with_model(img_b, allow_download=True)
    assert model_used == embedder.DINOV2_MODEL_ID
    assert len(vec_a) == embedder.DINOV2_EMBED_DIM
    assert embedder.cosine_sim(vec_a, vec_b) < 0.80

    # HDBSCAN clustering test (>= 6 sightings): 3 distinct tight groups + 1 singleton cameo
    rng = np.random.default_rng(123)
    bases = []
    for k in range(4):
        v = np.zeros(64, dtype=np.float32)
        v[k * 16 : (k + 1) * 16] = 1.0
        bases.append(v / np.linalg.norm(v))

    sightings = []
    # Group 1 (4 members), Group 2 (3 members), Group 3 (3 members), Singleton cameo (1 member)
    specs = [(0, "Dreadlord", 4), (1, "Raptorix", 3), (2, "Swiftrunner", 3), (3, "Scrapper Cameo", 1)]
    sid = 1
    for b_idx, lbl, cnt in specs:
        for _ in range(cnt):
            noisy = bases[b_idx] + rng.normal(0.0, 0.03, size=64).astype(np.float32)
            noisy = noisy / np.linalg.norm(noisy)
            sightings.append({"id": f"s{sid}", "label": lbl, "embedding": noisy.tolist()})
            sid += 1

    clusters = embedder.cluster_sightings(sightings, similarity_threshold=0.78)
    assert len(clusters) == 4
    assert [c["count"] for c in clusters] == [4, 3, 3, 1]

    # Dojo DINOv2 metrics on keyframe & video
    kf_m = dojo_engine.compute_keyframe_metrics(img_a, img_a)
    assert "dino_semantic_sim" in kf_m and kf_m["dino_semantic_sim"] >= 0.99

    vid_p = tmp_path / "clip.mp4"
    media.write_frames_mp4([np.full((96, 128, 3), 120, dtype=np.uint8) for _ in range(8)], vid_p, fps=16.0)
    vid_m = dojo_engine.compute_video_metrics(vid_p, vid_p)
    assert "dino_subject_consistency" in vid_m and vid_m["dino_subject_consistency"] >= 0.99
    assert "dino_anchor_retention" in vid_m and vid_m["dino_anchor_retention"] >= 0.99


def test_wave1_transnetv2_and_smart_keyframe_picker(tmp_path: Path):
    vid = _make_two_scene_video(tmp_path / "two_scenes.mp4", fps=16)
    res = shot_detector.detect_scenes_transnetv2(vid, threshold=0.5, min_scene_frames=10, allow_download=True)
    assert res is not None
    scenes, all_probs, src_fps = res
    assert len(scenes) == 2
    assert abs(scenes[0][1] - 2.0) < 0.25
    assert all_probs.size >= 60

    # Smart keyframe picker: keeps Frame 0 when clean, skips blurry/transition Frame 0
    sharp_frame = np.zeros((120, 160, 3), dtype=np.uint8)
    cv2.rectangle(sharp_frame, (20, 20), (140, 100), (220, 180, 90), 3)
    cv2.line(sharp_frame, (20, 20), (140, 100), (255, 255, 255), 2)
    cv2.circle(sharp_frame, (80, 60), 28, (90, 220, 255), 2)
    blurry_frame = cv2.GaussianBlur(sharp_frame, (21, 21), 8.0)

    # Clean Frame 0 -> stays at index 0 (preserves Frame-0 pinning)
    _, off_clean = media.pick_best_keyframe([sharp_frame, sharp_frame, sharp_frame], transition_probs=[0.01, 0.01, 0.01])
    assert off_clean == 0

    # Blurry Frame 0 -> skips to sharp frame
    _, off_blur = media.pick_best_keyframe([blurry_frame, blurry_frame, sharp_frame, sharp_frame])
    assert off_blur >= 2

    # Mid-dissolve Frame 0 (transition prob 0.85) -> skips to cleanest non-transition frame
    _, off_trans = media.pick_best_keyframe(
        [sharp_frame, sharp_frame, sharp_frame],
        transition_probs=[0.85, 0.02, 0.01],
    )
    assert off_trans >= 1


def test_wave1_timeline_export_otio_fcpxml_edl(tmp_path: Path):
    items = [
        {
            "chunk_index": 0,
            "scene_index": 0,
            "start_sec": 0.0,
            "end_sec": 2.0,
            "duration_sec": 2.0,
            "original_frame_count": 32,
            "source_clip_path": str(tmp_path / "src_0000.mp4"),
            "rendered_path": str(tmp_path / "ren_0000.mp4"),
            "take_id": "vdt_1",
            "take_version": 1,
            "model_id": "ltx23",
            "params": {"seed": 42},
            "scene_type": "character_shot",
            "dialogue_text": "Vanguards, engage!",
            "alt_rendered_path": str(tmp_path / "ren_0000_alt.mp4"),
            "alt_take_version": 2,
        },
        {
            "chunk_index": 2,
            "scene_index": 1,
            "start_sec": 4.0,
            "end_sec": 6.0,
            "duration_sec": 2.0,
            "original_frame_count": 32,
            "source_clip_path": str(tmp_path / "src_0002.mp4"),
            "rendered_path": str(tmp_path / "ren_0002.mp4"),
            "take_id": "vdt_2",
            "take_version": 1,
            "model_id": "wan22_vace",
            "params": {"seed": 7823},
            "scene_type": "empty_environment",
            "dialogue_text": "",
            "alt_rendered_path": None,
        },
    ]

    # OTIO with episode-timecode lock (inserts Gap between chunk 0 and chunk 2)
    otio_doc = timeline_export.build_otio_dict(
        timeline_name="Test Cut",
        items=items,
        fps=16.0,
        width=960,
        height=720,
        source_episode_path=str(tmp_path / "episode.mp4"),
        include_source_track=True,
        include_alt_takes=True,
        preserve_episode_timecode=True,
    )
    assert otio_doc["OTIO_SCHEMA"] == "Timeline.1"
    track_names = [t["name"] for t in otio_doc["tracks"]["children"]]
    assert track_names == ["V1_Source_Reference", "V2_Rendered_Active", "V3_Alternate_Takes", "A1_Master_Audio"]
    v2_children = otio_doc["tracks"]["children"][1]["children"]
    assert [c["OTIO_SCHEMA"] for c in v2_children] == ["Clip.2", "Gap.1", "Clip.2"]
    assert "Vanguards, engage!" in v2_children[0]["markers"][0]["comment"]

    # FCPXML v1.10 parses cleanly as valid XML
    xml_str = timeline_export.build_fcpxml_str(
        timeline_name="Test Cut",
        items=items,
        fps=16.0,
        width=960,
        height=720,
        source_episode_path=str(tmp_path / "episode.mp4"),
        include_source_track=True,
        include_alt_takes=True,
        preserve_episode_timecode=True,
    )
    assert "<!DOCTYPE fcpxml>" in xml_str
    root = ET.fromstring("\n".join(line for line in xml_str.splitlines() if not line.startswith("<!DOCTYPE")))
    assert root.tag == "fcpxml" and root.attrib["version"] == "1.10"
    assert root.find(".//spine/gap") is not None
    assert len(root.findall(".//marker")) == 2

    # CMX 3600 EDL
    edl = timeline_export.build_edl_str("Test Cut", items, fps=16.0, preserve_episode_timecode=False)
    assert "TITLE: Test Cut" in edl
    assert "001  CHK0000" in edl
    assert "002  CHK0002" in edl


def test_wave1_transcriber_alignment_srt_and_api_routes(tmp_path: Path, monkeypatch):
    # 1) Pure-Python word-level alignment across chunk cut boundary + subset SRT
    segments = [
        {
            "id": 1,
            "start": 0.2,
            "end": 3.5,
            "text": "Vanguards, engage! Deploy shields!",
            "words": [
                {"word": "Vanguards,", "start": 0.2, "end": 0.9},
                {"word": "engage!", "start": 1.0, "end": 1.7},
                {"word": "Deploy shields!", "start": 2.4, "end": 3.4},
            ],
        }
    ]
    chunks = [
        {"id": "c0", "start_sec": 0.0, "end_sec": 2.0, "duration_sec": 2.0},
        {"id": "c1", "start_sec": 2.0, "end_sec": 4.0, "duration_sec": 2.0},
    ]
    aligned = transcriber.align_segments_to_chunks(segments, chunks)
    assert aligned["c0"]["dialogue_text"] == "Vanguards, engage!"
    assert aligned["c1"]["dialogue_text"] == "Deploy shields!"

    # Subset SRT for chunk 1 alone shifts timestamps back to 00:00:00,400 -> 00:00:01,400
    subset_srt = transcriber.build_subset_srt(
        [{"duration_sec": 2.0, "dialogue_text": aligned["c1"]["dialogue_text"], "dialogue_segments": aligned["c1"]["dialogue_segments"]}]
    )
    assert "00:00:00,400 --> 00:00:01,400" in subset_srt
    assert "Deploy shields!" in subset_srt

    # 2) FastAPI integration: health wave1 capabilities, export-timeline, reindex-embeddings, and mocked transcribe
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    db.init_db()

    vid = _make_two_scene_video(tmp_path / "ep.mp4", fps=16)

    def _fake_transcribe(*args, **kwargs):
        return {
            "model_used": "small.en",
            "language": "en",
            "duration_sec": 4.0,
            "full_text": "Vanguards, engage! Deploy shields!",
            "segments": segments,
        }

    monkeypatch.setattr(transcriber, "transcribe_media_file", _fake_transcribe)

    with TestClient(app) as client:
        h = client.get("/api/v1/system/health")
        assert h.status_code == 200
        w1 = h.json()["wave1"]
        assert w1["color_matcher"]["available"] is True
        assert w1["timeline_export"]["available"] is True
        assert w1["faster_whisper"]["available"] is True

        p = client.post("/api/v1/projects", json={"name": "Wave1 Test"}).json()
        assert p["detector"] == "transnetv2"
        assert p["color_match_method"] == "mkl"
        pid = p["id"]

        client.post(f"/api/v1/projects/{pid}/source/attach", json={"file_path": str(vid)})

        # Insert 2 chunks + active video takes directly for fast timeline & subtitle export test
        now = db.utc_now()
        with db.db_conn() as conn:
            for ci in range(2):
                cid = f"chk_w1_{ci}"
                clip_p = tmp_path / f"ren_{ci}.mp4"
                media.write_frames_mp4([np.full((64, 64, 3), 80 + ci * 40, dtype=np.uint8) for _ in range(16)], clip_p, fps=16.0)
                conn.execute(
                    """
                    INSERT INTO chunks (
                        id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                        start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                        source_clip_av_path, source_clip_raw_path
                    ) VALUES (?, ?, ?, ?, 0, 1, ?, ?, 2.0, 32, 33, 33, ?, ?)
                    """,
                    (cid, pid, ci, ci, ci * 2.0, (ci + 1) * 2.0, str(clip_p), str(clip_p)),
                )
                conn.execute(
                    """
                    INSERT INTO video_takes (id, chunk_id, version, model_id, file_path, is_active, created_at)
                    VALUES (?, ?, 1, 'ltx23', ?, 1, ?)
                    """,
                    (f"vdt_w1_{ci}", cid, str(clip_p), now),
                )

        # Queue & wait for mocked transcription job
        tr_resp = client.post(f"/api/v1/projects/{pid}/transcribe", json={"model_size": "small.en"})
        assert tr_resp.status_code == 200
        tr_job_id = tr_resp.json()["job"]["id"]
        import time
        for _ in range(40):
            jobs = client.get(f"/api/v1/projects/{pid}/jobs").json()
            tj = next((j for j in jobs if j["id"] == tr_job_id), None)
            if tj and tj["status"] in ("completed", "failed"):
                assert tj["status"] == "completed", tj.get("error_message")
                break
            time.sleep(0.1)

        tr_get = client.get(f"/api/v1/projects/{pid}/transcript").json()
        assert tr_get["available"] is True
        assert "Vanguards" in tr_get["full_text"]

        srt_resp = client.get(f"/api/v1/projects/{pid}/transcript.srt")
        assert srt_resp.status_code == 200
        assert "Vanguards" in srt_resp.text

        # Timeline export endpoints (.otio, .fcpxml, .edl)
        for fmt, expected_token in [("otio", '"OTIO_SCHEMA": "Timeline.1"'), ("fcpxml", "<fcpxml"), ("edl", "TITLE:")]:
            exp = client.post(f"/api/v1/projects/{pid}/merges/export-timeline", json={"format": fmt, "scope": "all_rendered"})
            assert exp.status_code == 200
            assert expected_token in exp.text

        # Reindex character embeddings endpoint
        reidx = client.post(f"/api/v1/projects/{pid}/characters/reindex-embeddings")
        assert reidx.status_code == 200
        assert "embedding_model" in reidx.json()
