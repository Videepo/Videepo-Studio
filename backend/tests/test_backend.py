from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import config, db, media, vision, workflows  # noqa: E402
from app.main import app  # noqa: E402


def _make_synthetic_video(dst: Path, duration_sec: float = 3.0) -> Path:
    """Create a synthetic 2-scene video with an audio tone using bundled FFmpeg."""
    ffmpeg = media.find_ffmpeg()
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Scene 1: red (1.5s), Scene 2: blue (1.5s) + 440Hz sine wave audio
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=red:s=320x240:r=16:d=1.5",
        "-f", "lavfi", "-i", "color=c=blue:s=320x240:r=16:d=1.5",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_sec}",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map", "[v]", "-map", "2:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return dst


def test_frame_and_dimension_math():
    assert media.next_ltx_8n_plus_1(1) == 9
    assert media.next_ltx_8n_plus_1(9) == 9
    assert media.next_ltx_8n_plus_1(10) == 17
    assert media.next_ltx_8n_plus_1(51) == 57
    assert media.next_ltx_8n_plus_1(81) == 81

    assert media.next_wan_4n_plus_1(1) == 1
    assert media.next_wan_4n_plus_1(51) == 53
    assert media.next_wan_4n_plus_1(81) == 81

    w, h = media.compute_ltx_stage1_dims(960, 720)
    assert w % 64 == 0 and h % 64 == 0
    assert (w, h) == (512, 384)


def test_workflow_builders():
    # FLUX.2 single + dual character ref
    wf_flux = workflows.build_flux2_edit_workflow(
        src_image_rel="stage/src.png",
        prompt_text="photoreal test",
        output_prefix="stage/out",
        char_ref_rels=["stage/ref1.png", "stage/ref2.png"],
    )
    assert wf_flux["17"]["class_type"] == "SaveImage"
    assert wf_flux["23"]["class_type"] == "ReferenceLatent"
    assert wf_flux["27"]["class_type"] == "ReferenceLatent"
    assert wf_flux["12"]["inputs"]["conditioning"] == ["27", 0]

    # Qwen-Image-Edit-2511
    wf_qwen = workflows.build_qwen_keyframe_workflow(
        input_image_rel="stage/src.png",
        output_prefix="stage/out",
        pos_prompt="pos",
        neg_prompt="neg",
        ref_image2_rel="stage/ref2.png",
    )
    assert wf_qwen["16"]["class_type"] == "SaveImage"
    assert "image2" in wf_qwen["8"]["inputs"]

    # LTX-2.3 dev + 2x upscale
    wf_ltx = workflows.build_ltx23_iclora_workflow(
        src_video_rel="stage/vid.mp4",
        ref_image_rel="stage/kf.png",
        prompt_text="cinematic",
        negative_prompt="blurry",
        output_prefix="stage/clip",
        stage1_mode="dev",
        two_stage_upscale=True,
    )
    assert wf_ltx["42"]["class_type"] == "SaveVideo"
    assert wf_ltx["31"]["class_type"] == "LTXVLatentUpsampler"

    # LTX-2.3 distilled single stage
    wf_ltx_fast = workflows.build_ltx23_iclora_workflow(
        src_video_rel="stage/vid.mp4",
        ref_image_rel="stage/kf.png",
        prompt_text="cinematic",
        negative_prompt="blurry",
        output_prefix="stage/clip",
        stage1_mode="distilled",
        two_stage_upscale=False,
    )
    assert wf_ltx_fast["40"]["inputs"]["samples"] == ["26", 2]

    # Wan 2.2 VACE + FLF2V
    wf_wan = workflows.build_wan_vace_workflow(
        input_video_rel="stage/vid.mp4",
        ref_image_rel="stage/kf.png",
        output_prefix="stage/clip",
        pos_prompt="pos",
        neg_prompt="neg",
        extra_ref_image_rel="stage/extra.png",
    )
    assert wf_wan["19"]["class_type"] == "SaveVideo"
    assert wf_wan["22"]["class_type"] == "WanVaceToVideo"

    wf_flf = workflows.build_wan_vace_flf2v_workflow(
        start_image_rel="stage/start.png",
        end_image_rel="stage/end.png",
        output_prefix="stage/clip",
        pos_prompt="pos",
        neg_prompt="neg",
    )
    assert wf_flf["19"]["class_type"] == "SaveVideo"


def test_split_and_partial_and_full_merge(tmp_path: Path):
    src_vid = _make_synthetic_video(tmp_path / "source.mp4", duration_sec=3.0)
    work_dir = tmp_path / "work"

    split_res = media.split_source_video(
        source_path=src_vid,
        work_dir=work_dir,
        width=320,
        height=240,
        effective_fps=16.0,
        detector="content",
        threshold=20.0,
        min_scene_frames=8,
        max_chunk_frames=16,  # force multiple chunks so we can test non-contiguous subset!
    )
    chunks = split_res["chunks"]
    assert len(chunks) >= 3
    assert Path(chunks[0]["source_clip_av_path"]).is_file()
    assert Path(chunks[0]["source_keyframe_path"]).is_file()
    assert media.has_audio_stream(Path(chunks[0]["source_clip_av_path"]))

    # Test picking an alternate keyframe offset
    alt_kf = work_dir / "source_keyframes" / "alt.png"
    clamped, total = media.extract_specific_frame(Path(chunks[0]["source_clip_av_path"]), 5, alt_kf)
    assert clamped == 5
    assert total >= 6
    assert alt_kf.is_file()

    # Test non-contiguous spot-check merge (chunk 0 and last chunk)
    subset = [
        {
            "chunk_index": chunks[0]["chunk_index"],
            "start_sec": chunks[0]["start_sec"],
            "duration_sec": chunks[0]["duration_sec"],
            "rendered_path": chunks[0]["source_clip_av_path"],
            "source_clip_path": chunks[0]["source_clip_av_path"],
        },
        {
            "chunk_index": chunks[-1]["chunk_index"],
            "start_sec": chunks[-1]["start_sec"],
            "duration_sec": chunks[-1]["duration_sec"],
            "rendered_path": chunks[-1]["source_clip_av_path"],
            "source_clip_path": chunks[-1]["source_clip_av_path"],
        },
    ]
    out_ren = tmp_path / "spot_rendered.mp4"
    out_src = tmp_path / "spot_source_ref.mp4"
    m_res = media.merge_chunks_with_source_ref(
        items=subset,
        source_episode=src_vid,
        target_w=320,
        target_h=240,
        target_fps=16.0,
        out_rendered_mp4=out_ren,
        out_source_ref_mp4=out_src,
    )
    assert m_res["is_contiguous"] is False
    assert out_ren.is_file() and media.has_audio_stream(out_ren)
    assert out_src.is_file() and not media.has_audio_stream(out_src)

    # Test contiguous full merge
    full_items = [
        {
            "chunk_index": c["chunk_index"],
            "start_sec": c["start_sec"],
            "duration_sec": c["duration_sec"],
            "rendered_path": c["source_clip_av_path"],
            "source_clip_path": c["source_clip_av_path"],
        }
        for c in chunks
    ]
    out_full_ren = tmp_path / "full_rendered.mp4"
    out_full_src = tmp_path / "full_source_ref.mp4"
    full_res = media.merge_chunks_with_source_ref(
        items=full_items,
        source_episode=src_vid,
        target_w=320,
        target_h=240,
        target_fps=16.0,
        out_rendered_mp4=out_full_ren,
        out_source_ref_mp4=out_full_src,
    )
    assert full_res["is_contiguous"] is True
    assert out_full_ren.is_file() and media.has_audio_stream(out_full_ren)


def test_api_lifecycle_and_workspace_import(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test_videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")

    with TestClient(app) as client:
        # Health check
        h = client.get("/api/v1/system/health")
        assert h.status_code == 200
        hdata = h.json()
        assert hdata["defaults"]["image_model"] == "flux2_dev"
        assert hdata["defaults"]["video_model"] == "ltx23"

        # Create fresh project
        p_resp = client.post("/api/v1/projects", json={"name": "Test Project"})
        assert p_resp.status_code == 200
        proj = p_resp.json()
        assert proj["default_image_model"] == "flux2_dev"
        assert proj["default_video_model"] == "ltx23"

        # Attach synthetic video
        src_vid = _make_synthetic_video(tmp_path / "attach.mp4", duration_sec=2.0)
        att = client.post(f"/api/v1/projects/{proj['id']}/source/attach", json={"file_path": str(src_vid)})
        assert att.status_code == 200
        assert att.json()["source_mode"] == "attached"

        # Stream Range 206 check
        rng = client.get(f"/api/v1/media/source/{proj['id']}", headers={"Range": "bytes=0-1023"})
        assert rng.status_code == 206
        assert len(rng.content) == 1024

        # Chrono Vanguard workspace import test (if present on host)
        bw_dir = Path(config.DEFAULT_LEGACY_IMPORT_WORKDIR)
        if (bw_dir / "manifest.json").is_file():
            imp = client.post(
                "/api/v1/projects/import",
                json={"name": "Chrono Vanguard E01 Test", "work_dir": str(bw_dir)},
            )
            assert imp.status_code == 200
            body = imp.json()
            assert body["import_summary"]["chunks_imported"] > 0
            assert body["import_summary"]["character_sheets_imported"] > 0
            chunks_resp = client.get(f"/api/v1/projects/{body['project']['id']}/chunks")
            assert chunks_resp.status_code == 200
            assert len(chunks_resp.json()) == body["import_summary"]["chunks_imported"]


def test_vision_contact_sheet_and_grounded_prompts(tmp_path: Path):
    from PIL import Image

    img1 = tmp_path / "raptorix.png"
    img2 = tmp_path / "hornetrix.png"
    Image.new("RGB", (200, 200), (140, 90, 40)).save(img1)
    Image.new("RGB", (200, 200), (60, 150, 40)).save(img2)

    sheets = [
        {"id": "asset_1", "name": "raptorix_raptor", "file_path": str(img1), "is_sheet": True, "role": "character", "description": "metallic raptor"},
        {"id": "asset_2", "name": "hornetrix_robot", "file_path": str(img2), "is_sheet": True, "role": "character", "description": "green-yellow wasp"},
    ]
    cs = vision.build_character_contact_sheet(sheets, tmp_path / "cache")
    assert cs is not None and cs.is_file()

    # Empty landscape must strip armor/robot vocabulary and explicitly block knights/people
    pos_empty, neg_empty = vision.synthesize_grounded_prompts(
        scene_type="empty_environment",
        scene_description="Empty green grassy field with brown mesas on the horizon.",
        lighting_and_setting="Bright daylight, wide shot",
        accepted_sheets=[],
        default_style_prompt=config.DEFAULT_STYLE_PROMPT,
        default_style_neg=config.DEFAULT_STYLE_NEG,
    )
    assert "do NOT add any characters" in pos_empty
    assert "warrior" in neg_empty.lower()
    assert "bolted metal armor" not in pos_empty.lower()

    # Character shot with accepted sheet keeps grounded scale + multi-ref guidance
    pos_char, _ = vision.synthesize_grounded_prompts(
        scene_type="character_shot",
        scene_description="Small green-and-yellow wasp flying in upper-left open blue sky.",
        lighting_and_setting="Clear blue sky",
        accepted_sheets=[sheets[1]],
        default_style_prompt=config.DEFAULT_STYLE_PROMPT,
        default_style_neg=config.DEFAULT_STYLE_NEG,
    )
    assert "upper-left open blue sky" in pos_char
    assert "turnaround reference sheet" in pos_char

    # Temporal filmstrip builder on synthetic video (fast & high quality)
    src_vid = _make_synthetic_video(tmp_path / "motion_test.mp4", duration_sec=3.0)
    fs_high = vision.build_temporal_filmstrip(src_vid, tmp_path / "cache", 15, 3.0, quality="high")
    fs_fast = vision.build_temporal_filmstrip(src_vid, tmp_path / "cache", 15, 3.0, quality="fast")
    assert fs_high is not None and fs_high.is_file()
    assert fs_fast is not None and fs_fast.is_file()

    # Grounded Lane 5 video prompts + zero-cost advisories
    vpos_empty, vneg_empty, adv_empty = vision.synthesize_grounded_video_prompts(
        scene_type="empty_environment",
        scene_description="Empty green grassy field.",
        lighting_and_setting="Bright daylight",
        camera_motion="pan_right",
        motion_description="Slow camera pan rightward across the empty field.",
        motion_intensity="minimal",
        mid_chunk_entrances=[],
        accepted_sheets=[],
        default_video_prompt=config.DEFAULT_VIDEO_PROMPT,
        default_video_neg=config.DEFAULT_VIDEO_NEG,
    )
    assert "pan to the right" in vpos_empty
    assert "human" in vneg_empty.lower()
    assert "Distilled" in adv_empty

    vpos_ent, _, adv_ent = vision.synthesize_grounded_video_prompts(
        scene_type="empty_environment",
        scene_description="Empty canyon trail.",
        lighting_and_setting="Sunset",
        camera_motion="static_locked",
        motion_description="A metallic raptor leaps into frame from the left.",
        motion_intensity="high",
        mid_chunk_entrances=[{"label": "Raptorix", "description": "leaps in from left"}],
        accepted_sheets=[sheets[0]],
        default_video_prompt=config.DEFAULT_VIDEO_PROMPT,
        default_video_neg=config.DEFAULT_VIDEO_NEG,
    )
    assert "Mid-shot entrance" not in vpos_ent
    assert "Mid-chunk entrance" in adv_ent


def test_shot_continuity_look_and_color_match(tmp_path: Path):
    src_vid = _make_synthetic_video(tmp_path / "clip0006.mp4", duration_sec=2.0)

    # Extract last / middle / first / custom frames from clip
    last_png = tmp_path / "last.png"
    mid_png = tmp_path / "mid.png"
    picked_last, total = media.extract_clip_reference_frame(src_vid, last_png, frame_mode="last")
    picked_mid, _ = media.extract_clip_reference_frame(src_vid, mid_png, frame_mode="middle")
    assert last_png.is_file() and mid_png.is_file()
    assert picked_last == total - 1
    assert picked_mid == total // 2

    # Test subtle CIELAB color-grade match inside finalize_rendered_chunk
    out_matched = tmp_path / "clip0007_matched.mp4"
    media.finalize_rendered_chunk(
        comfy_output_mp4=src_vid,
        source_episode=src_vid,
        start_sec=0.0,
        duration_sec=1.5,
        orig_frame_count=20,
        target_w=320,
        target_h=240,
        target_fps=16.0,
        dst_mp4=out_matched,
        color_ref_image=last_png,
        color_match_strength=0.45,
    )
    assert out_matched.is_file()
    assert media.has_audio_stream(out_matched)

    # Test FLUX.2 3-ref ReferenceLatent chaining (look_ref + 2 character sheets)
    wf3 = workflows.build_flux2_edit_workflow(
        src_image_rel="stage/src.png",
        prompt_text="continuity test",
        output_prefix="stage/out",
        char_ref_rels=["stage/look.png", "stage/sheet1.png", "stage/sheet2.png"],
    )
    assert wf3["31"]["class_type"] == "ReferenceLatent"
    assert wf3["12"]["inputs"]["conditioning"] == ["31", 0]


def test_character_bible_triage_studio_and_lora(tmp_path: Path, monkeypatch):
    """End-to-end verification of Stages A, B, C, and D of the Character System."""
    import io
    import json
    import zipfile
    from PIL import Image
    from app import characters_service, embedder

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    db.init_db()

    # Create sample source/target images with distinct visual signatures
    img_purple = tmp_path / "dreadlord_src.png"
    img_raptor = tmp_path / "raptorix_src.png"
    img_closeup = tmp_path / "dreadlord_closeup.png"
    Image.new("RGB", (160, 120), (140, 40, 190)).save(img_purple)
    Image.new("RGB", (160, 120), (185, 110, 45)).save(img_raptor)
    Image.new("RGB", (160, 120), (155, 55, 200)).save(img_closeup)

    # 1) Test Stage 1 Visual Embedder & Retrieval + Clustering
    emb_p = embedder.compute_image_embedding(img_purple)
    emb_r = embedder.compute_image_embedding(img_raptor)
    emb_c = embedder.compute_image_embedding(img_closeup)
    assert emb_p and emb_r and emb_c
    assert embedder.cosine_similarity(emb_p, emb_c) > embedder.cosine_similarity(emb_p, emb_r)

    ranked = embedder.rank_candidate_forms(
        emb_p,
        [
            {"id": "frm_raptor", "embeddings": [emb_r]},
            {"id": "frm_mega", "embeddings": [emb_p]},
        ],
        active_cast_ids={"frm_mega"},
        top_k=8,
    )
    assert ranked[0]["id"] == "frm_mega"

    clusters = embedder.cluster_sightings(
        [
            {"id": "s1", "label": "Unknown Purple Mech", "embedding": emb_p},
            {"id": "s2", "label": "Unknown Purple Mech", "embedding": emb_c},
            {"id": "s3", "label": "Unknown Raptor", "embedding": emb_r},
        ]
    )
    assert len(clusters) == 2
    assert clusters[0]["count"] == 2

    # 2) Test Stage A CRUD + Legacy Migration + Stage B Triage + Stage C Stitch + Stage D LoRA Export
    with TestClient(app) as client:
        resp = client.post("/api/v1/projects", json={"name": "Chrono Vanguard S01E02", "series_name": "Chrono Vanguard"})
        assert resp.status_code == 200
        pid = resp.json()["id"]

        # Seed two chunks in SQLite for triage back-propagation & chunk capture tests
        with db.db_conn() as conn:
            c1 = db.new_id("chk")
            c2 = db.new_id("chk")
            for idx, (cid, kfp) in enumerate([(c1, img_purple), (c2, img_closeup)]):
                conn.execute(
                    """
                    INSERT INTO chunks (
                        id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                        start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                        source_keyframe_path, keyframe_frame_offset, continuity_mode
                    ) VALUES (?, ?, ?, ?, 0, 1, 0.0, 2.0, 2.0, 32, 33, 33, ?, 0, 'chain')
                    """,
                    (cid, pid, idx, idx, str(kfp)),
                )
            # Seed two unknown sightings for Triage
            s1, s2 = db.new_id("sgt"), db.new_id("sgt")
            for sid, cid, cidx, kfp, ev in [(s1, c1, 0, img_purple, emb_p), (s2, c2, 1, img_closeup, emb_c)]:
                conn.execute(
                    """
                    INSERT INTO character_sightings (
                        id, project_id, chunk_id, chunk_index, crop_path, embedding_json,
                        predicted_form_id, confidence, label, description, triage_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, NULL, 0.0, 'Unknown Purple T-Rex', 'Purple biomechanical T-Rex', 'unreviewed', ?)
                    """,
                    (sid, pid, cid, cidx, str(kfp), json.dumps(ev), db.utc_now()),
                )

        # Verify Triage Inbox clusters the two unknown sightings together
        tr = client.get(f"/api/v1/projects/{pid}/sightings")
        assert tr.status_code == 200
        td = tr.json()
        assert td["counts"]["unknowns"] == 2
        assert td["counts"]["unknown_clusters"] == 1

        # Resolve unknown cluster -> Create Character + Form + auto-add to Source Bank + back-propagate chunks
        res = client.post(
            f"/api/v1/projects/{pid}/sightings/resolve",
            json={
                "sighting_ids": [s1, s2],
                "action": "create_character",
                "character_name": "Dreadlord",
                "faction": "Marauders",
                "form_name": "T-Rex Mode",
                "form_type": "transformation",
                "add_to_source_bank": True,
                "back_propagate": True,
            },
        )
        assert res.status_code == 200
        rdata = res.json()
        form_id = rdata["resolved_form_id"]
        assert form_id is not None
        assert len(rdata["affected_chunk_ids"]) == 2

        # Confirm back-propagation attached form_id to both chunks
        chunks_resp = client.get(f"/api/v1/projects/{pid}/chunks").json()
        assert form_id in chunks_resp[0]["character_form_ids"]
        assert form_id in chunks_resp[1]["character_form_ids"]

        # Stage C: Zero-GPU Assemble Source Reference Sheet
        src_sheet = client.post(f"/api/v1/character-forms/{form_id}/studio/assemble-source-sheet")
        assert src_sheet.status_code == 200
        assert src_sheet.json()["is_sheet"] is True
        assert src_sheet.json()["bank"] == "source"

        # Upload Target Bank views (front + closeup) for Angle-Aware Selection + Target Sheet Stitch
        buf1 = io.BytesIO()
        Image.new("RGB", (256, 256), (110, 30, 175)).save(buf1, format="PNG")
        buf1.seek(0)
        up1 = client.post(
            f"/api/v1/character-forms/{form_id}/media/upload",
            files={"file": ("front.png", buf1.getvalue(), "image/png")},
            data={"bank": "target", "view_angle": "front", "set_primary": "true"},
        )
        assert up1.status_code == 200

        buf2 = io.BytesIO()
        Image.new("RGB", (256, 256), (130, 45, 195)).save(buf2, format="PNG")
        buf2.seek(0)
        up2 = client.post(
            f"/api/v1/character-forms/{form_id}/media/upload",
            files={"file": ("closeup.png", buf2.getvalue(), "image/png")},
            data={"bank": "target", "view_angle": "closeup", "set_primary": "false"},
        )
        assert up2.status_code == 200
        closeup_id = up2.json()["id"]

        # Verify Angle-Aware Target Sheet Selection picks closeup when detected_angle='closeup'
        with db.db_conn() as conn:
            picked = characters_service.select_target_media_for_form(conn, form_id, detected_angle="closeup")
            assert picked is not None and picked["id"] == closeup_id

        # Stitch Target Turnaround Sheet
        tgt_sheet = client.post(f"/api/v1/character-forms/{form_id}/studio/stitch-target-sheet")
        assert tgt_sheet.status_code == 200
        assert tgt_sheet.json()["is_sheet"] is True

        # Stage D: Bind LoRA metadata & Export Captioned LoRA Dataset ZIP
        patch_lora = client.patch(
            f"/api/v1/character-forms/{form_id}",
            json={
                "lora_flux_name": "dreadlord_trex_flux.safetensors",
                "lora_video_name": "dreadlord_trex_ltx.safetensors",
                "lora_trigger": "bw_dreadlord_trex",
                "lora_strength": 0.9,
            },
        )
        assert patch_lora.status_code == 200

        zip_resp = client.get(f"/api/v1/character-forms/{form_id}/lora-dataset/export")
        assert zip_resp.status_code == 200
        with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
            names = zf.namelist()
            assert "dataset_info.json" in names
            assert "001_front.png" in names
            assert "001_front.txt" in names
            caption = zf.read("001_front.txt").decode("utf-8")
            assert "bw_dreadlord_trex" in caption

    # 3) Verify Stage D LoraLoaderModelOnly nodes in FLUX.2, LTX-2.3, and Wan 2.2 workflows
    wf_flux_lora = workflows.build_flux2_edit_workflow(
        src_image_rel="stage/src.png",
        prompt_text="bw_dreadlord_trex photoreal",
        output_prefix="stage/out",
        loras=[{"lora_name": "dreadlord_trex_flux.safetensors", "strength": 0.9}],
    )
    assert wf_flux_lora["60"]["class_type"] == "LoraLoaderModelOnly"
    assert wf_flux_lora["12"]["inputs"]["model"] == ["60", 0]

    wf_ltx_lora = workflows.build_ltx23_iclora_workflow(
        src_video_rel="stage/vid.mp4",
        ref_image_rel="stage/kf.png",
        prompt_text="bw_dreadlord_trex roaring",
        negative_prompt="blurry",
        output_prefix="stage/clip",
        char_loras=[{"lora_name": "dreadlord_trex_ltx.safetensors", "strength": 0.85}],
    )
    assert wf_ltx_lora["70"]["class_type"] == "LoraLoaderModelOnly"

    wf_wan_lora = workflows.build_wan_vace_workflow(
        input_video_rel="stage/vid.mp4",
        ref_image_rel="stage/kf.png",
        output_prefix="stage/clip",
        pos_prompt="pos",
        neg_prompt="neg",
        char_loras=[{"lora_name": "dreadlord_wan.safetensors", "strength": 0.8}],
    )
    assert wf_wan_lora["70"]["class_type"] == "LoraLoaderModelOnly"
    assert wf_wan_lora["71"]["class_type"] == "LoraLoaderModelOnly"
    assert wf_wan_lora["14"]["inputs"]["model"] == ["70", 0]
    assert wf_wan_lora["15"]["inputs"]["model"] == ["71", 0]


def test_astra_utilities_guardrails_and_apply_fix(tmp_path: Path, monkeypatch):
    """Verify GPT-6.3 Astra visual/audio prep, 8-chunk quota cap, 1-click QA fix, and Astra LoRA captions."""
    import io
    import json
    import zipfile
    from PIL import Image
    from app import astra_client

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    db.init_db()

    # 1) Build synthetic video + test acoustic envelope + QA comparison filmstrip + Scene Storyboard
    clip_a = tmp_path / "src_chunk.mp4"
    clip_b = tmp_path / "ren_chunk.mp4"
    _make_synthetic_video(clip_a, duration_sec=1.5)
    _make_synthetic_video(clip_b, duration_sec=1.5)

    aud = astra_client.extract_audio_envelope_summary(clip_a, 1.5)
    assert "Audio" in aud and "dBFS" in aud

    qa_img = tmp_path / "qa_strip.jpg"
    astra_client.build_qa_comparison_filmstrip(clip_a, clip_b, qa_img, num_samples=4)
    assert qa_img.is_file()

    sb_img = tmp_path / "storyboard.jpg"
    astra_client.build_scene_storyboard(
        [{"chunk_index": 0, "duration_sec": 1.5, "source_clip_av_path": str(clip_a)}],
        sb_img,
    )
    assert sb_img.is_file()

    # 2) Mock Astra health online to test API quota guardrails & 1-click apply-fix without spending real quota
    async def _fake_health(force: bool = False):
        return {
            "available": True,
            "cli_installed": True,
            "cli_version": "codex-cli 0.177.4",
            "auth_present": True,
            "model": "gpt-6.3-astra",
            "transport": "codex_subscription",
            "max_scene_chunks": 8,
        }

    monkeypatch.setattr(astra_client, "check_astra_health", _fake_health)

    with TestClient(app) as client:
        h = client.get("/api/v1/system/health").json()
        assert h["astra"]["available"] is True
        assert h["astra"]["model"] == "gpt-6.3-astra"

        pid = client.post("/api/v1/projects", json={"name": "Astra QA Test"}).json()["id"]
        chunk_ids = []
        kf_png = tmp_path / "kf0.png"
        Image.new("RGB", (160, 120), (80, 90, 130)).save(kf_png)

        with db.db_conn() as conn:
            for idx in range(9):
                cid = db.new_id("chk")
                chunk_ids.append(cid)
                conn.execute(
                    """
                    INSERT INTO chunks (
                        id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                        start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                        source_clip_av_path, source_keyframe_path, keyframe_frame_offset, continuity_mode
                    ) VALUES (?, ?, ?, 0, 0, 1, 0.0, 1.5, 1.5, 24, 25, 25, ?, ?, 0, 'chain')
                    """,
                    (cid, pid, idx, str(clip_a), str(kf_png)),
                )

        # Guardrail: 9 chunks exceeds MAX_SCENE_CHUNKS (8) -> must reject with HTTP 400!
        bad_scene = client.post(
            f"/api/v1/projects/{pid}/astra/direct-scene",
            json={"chunk_ids": chunk_ids},
        )
        assert bad_scene.status_code == 400
        assert "capped at 8" in bad_scene.json()["detail"]

        # Seed a saved output_qa Astra report and verify 1-Click Apply Recommended Fix!
        rid = db.new_id("ast")
        qa_payload = {
            "overall_verdict": "needs_rerender",
            "quality_score": 5,
            "summary": "Orphaned diagonal rock edge caused hallucinated limb in sky.",
            "defects": [
                {
                    "timestamp_sec": 0.75,
                    "severity": "high",
                    "category": "canny_edge_artifact",
                    "description": "Skeletal limb appears above rock ridge.",
                }
            ],
            "recommended_fix": {
                "fix_summary": "Raise Canny thresholds & ban skeletal limbs in sky.",
                "apply_stage": "both",
                "suggested_keyframe_offset": 6,
                "suggested_style_prompt_append": "Clean uninterrupted sky above rock ridge.",
                "suggested_style_neg_append": "alien limb, skeletal leg, tentacles",
                "suggested_video_prompt_append": "Keep open sky completely clear.",
                "suggested_video_neg_append": "alien leg, floating limbs",
                "suggested_canny_low": 0.28,
                "suggested_canny_high": 0.62,
                "suggested_stage1_mode": "dev",
                "enable_color_match": True,
            },
        }
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO astra_reports (
                    id, project_id, report_type, chunk_id, scene_index, model_used, payload_json, created_at
                ) VALUES (?, ?, 'output_qa', ?, 0, 'gpt-6.3-astra', ?, ?)
                """,
                (rid, pid, chunk_ids[0], json.dumps(qa_payload), db.utc_now()),
            )

        fix_resp = client.post(
            f"/api/v1/projects/{pid}/astra/apply-fix",
            json={"report_id": rid},
        )
        assert fix_resp.status_code == 200
        fdata = fix_resp.json()
        ch = fdata["chunk"]
        assert ch["keyframe_frame_offset"] == 6
        assert "alien limb" in (ch["style_neg_override"] or "")
        assert ch["params"]["video"]["canny_low"] == 0.28
        assert ch["params"]["video"]["canny_high"] == 0.62
        assert ch["color_match_enabled"] is True

        # Verify Astra-authored per-angle LoRA captions flow into Stage D ZIP export
        c_res = client.post(
            f"/api/v1/projects/{pid}/characters",
            json={"name": "Scrapper", "initial_form_name": "Primary", "initial_form_type": "primary"},
        ).json()
        fid = c_res["form_id"]
        buf = io.BytesIO()
        Image.new("RGB", (256, 256), (120, 115, 110)).save(buf, format="PNG")
        client.post(
            f"/api/v1/character-forms/{fid}/media/upload",
            files={"file": ("front.png", buf.getvalue(), "image/png")},
            data={"bank": "target", "view_angle": "front", "set_primary": "true"},
        )
        with db.db_conn() as conn:
            conn.execute(
                "UPDATE character_forms SET lora_trigger = 'vdp_scrapper', lora_captions_json = ? WHERE id = ?",
                (json.dumps({"front": "vdp_scrapper, brushed titanium rat-bot standing front view, glowing green optics"}), fid),
            )
        z_resp = client.get(f"/api/v1/character-forms/{fid}/lora-dataset/export")
        assert z_resp.status_code == 200
        with zipfile.ZipFile(io.BytesIO(z_resp.content)) as zf:
            cap = zf.read("001_front.txt").decode("utf-8")
            assert "brushed titanium rat-bot" in cap
            info = json.loads(zf.read("dataset_info.json").decode("utf-8"))
            assert info["astra_captions_used"] is True

        # Verify 1-click Apply Astra Escalation & Auto-Process (KF + Clip)
        esc_id = db.new_id("ast")
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO astra_reports (
                    id, project_id, report_type, chunk_id, scene_index, model_used, payload_json, created_at
                ) VALUES (?, ?, 'chunk_escalation', ?, 0, 'gpt-6.3-astra', ?, ?)
                """,
                (esc_id, pid, chunk_ids[1], json.dumps({"recommended_keyframe_offset": 8}), db.utc_now()),
            )
        esc_apply = client.post(
            f"/api/v1/projects/{pid}/astra/apply-escalation-and-render",
            json={"report_id": esc_id, "apply_keyframe_offset": True, "auto_render": False},
        )
        assert esc_apply.status_code == 200
        assert esc_apply.json()["chunk"]["keyframe_frame_offset"] == 8


def test_smart_vram_residency_and_oom_retry(tmp_path: Path, monkeypatch):
    """Verify Smart VRAM Residency keeps FLUX.2 + LTX-2.3 warm on >=80 GB GPUs, flushes on 3rd models/OOM, and exposes /free-vram."""
    import asyncio
    from app.job_queue import JobManager, WebSocketHub
    from app import comfy_client as comfy_mod

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    db.init_db()

    class FakeComfyClient:
        def __init__(self, vram_gb: float = 95.6, fail_first_oom: bool = False):
            self.vram_gb = vram_gb
            self.fail_first_oom = fail_first_oom
            self.free_calls = 0
            self.queue_calls = 0

        async def check_health(self):
            return {"devices": [{"name": "RTX PRO 6000", "vram_total": int(self.vram_gb * (1024**3))}]}

        async def free_vram(self):
            self.free_calls += 1

        async def queue_and_wait(self, graph, on_progress=None, on_prompt_id=None, cancel_event=None, handoff_event=None):
            self.queue_calls += 1
            if self.fail_first_oom and self.queue_calls == 1:
                raise RuntimeError("CUDA out of memory while allocating tensor")
            return {"status": "ok"}

    async def _run_unit_checks():
        jm = JobManager(WebSocketHub())
        # Stub DB/WS updates for isolated unit test
        jm._mark_job = lambda *a, **k: None
        async def _noop(*a, **k):
            return None
        jm._broadcast_job = _noop

        fc = FakeComfyClient(vram_gb=95.6)

        # 1) Initial load of flux2_dev -> no free needed
        await jm._ensure_model_loaded(fc, "flux2_dev", "j1", keep_flux_ltx_warm=True)
        assert fc.free_calls == 0
        assert jm._warm_models == {"flux2_dev"}

        # 2) Switch flux2_dev -> ltx23 -> flux2_dev on 95.6 GB GPU -> stays warm (0 /free calls!)
        await jm._ensure_model_loaded(fc, "ltx23", "j2", keep_flux_ltx_warm=True)
        await jm._ensure_model_loaded(fc, "flux2_dev", "j3", keep_flux_ltx_warm=True)
        assert fc.free_calls == 0
        assert jm._warm_models == {"flux2_dev", "ltx23"}

        # 3) Switching to 3rd model family (wan22_vace) must flush to protect 56 GiB container RAM
        await jm._ensure_model_loaded(fc, "wan22_vace", "j4", keep_flux_ltx_warm=True)
        assert fc.free_calls == 1
        assert jm._warm_models == {"wan22_vace"}

        # 4) Switching back to flux2_dev from wan22_vace also flushes wan22_vace first
        await jm._ensure_model_loaded(fc, "flux2_dev", "j5", keep_flux_ltx_warm=True)
        assert fc.free_calls == 2
        assert jm._warm_models == {"flux2_dev"}

        # 5) Project toggle keep_flux_ltx_warm=False forces flush on flux2_dev -> ltx23
        await jm._ensure_model_loaded(fc, "ltx23", "j6", keep_flux_ltx_warm=False)
        assert fc.free_calls == 3
        assert jm._warm_models == {"ltx23"}

        # 6) Automatic 1-time OOM recovery when 2 models are warm
        fc_oom = FakeComfyClient(vram_gb=95.6, fail_first_oom=True)
        jm._warm_models = {"flux2_dev", "ltx23"}
        res = await jm._queue_and_wait_with_oom_retry(
            fc_oom, {"1": {}}, "ltx23", "j7", on_progress=None, on_prompt_id=None
        )
        assert res == {"status": "ok"}
        assert fc_oom.free_calls == 1
        assert fc_oom.queue_calls == 2
        assert jm._warm_models == {"ltx23"}

    asyncio.run(_run_unit_checks())

    # 7) Verify POST /api/v1/system/free-vram endpoint
    free_called = {"count": 0}
    async def _fake_free(self):
        free_called["count"] += 1
    monkeypatch.setattr(comfy_mod.ComfyClient, "free_vram", _fake_free)

    with TestClient(app) as client:
        resp = client.post("/api/v1/system/free-vram")
        assert resp.status_code == 200
        assert "comfyui" in resp.json()
        assert "vram_residency" in resp.json()
        assert free_called["count"] >= 1


def test_spatial_triage_and_direct_override_unpin(tmp_path: Path, monkeypatch):
    """Verify bbox grounding/cropping, multi-char frames, explicit keep/discard/reassign, manual box, and direct override auto-unpin."""
    import json
    from PIL import Image
    from app import embedder, vision

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    db.init_db()

    # 1) BBox sanitization & distinct per-crop embeddings on a 2-character frame
    assert vision.sanitize_bbox_2d([0.1, 0.2, 0.45, 0.9]) == [100, 200, 450, 900]
    assert vision.sanitize_bbox_2d([400, 800, 100, 200]) == [100, 200, 400, 800]
    assert vision.sanitize_bbox_2d([100, 100, 105, 105]) is None

    two_char_frame = tmp_path / "chunk_0011_src.png"
    img = Image.new("RGB", (400, 200), (20, 25, 30))
    # Left character (purple) vs Right character (orange)
    for x in range(20, 170):
        for y in range(20, 180):
            img.putpixel((x, y), (150, 35, 200))
    for x in range(230, 380):
        for y in range(20, 180):
            img.putpixel((x, y), (225, 125, 30))
    img.save(two_char_frame)

    crop_left = vision.crop_sighting_bbox(two_char_frame, [50, 100, 425, 900], tmp_path / "left.png")
    crop_right = vision.crop_sighting_bbox(two_char_frame, [575, 100, 950, 900], tmp_path / "right.png")
    assert crop_left and crop_right
    emb_l = embedder.compute_image_embedding(crop_left)
    emb_r = embedder.compute_image_embedding(crop_right)
    assert emb_l and emb_r
    assert embedder.cosine_similarity(emb_l, emb_r) < 0.85

    with TestClient(app) as client:
        pid = client.post("/api/v1/projects", json={"name": "Triage Spatial Test"}).json()["id"]

        # Create two characters for reassign + manual box tests
        c_ironhorn = client.post(
            f"/api/v1/projects/{pid}/characters",
            json={"name": "Ironhorn", "initial_form_name": "Alternate (1)", "initial_form_type": "alternate"},
        ).json()
        c_scrapper = client.post(
            f"/api/v1/projects/{pid}/characters",
            json={"name": "Scrapper", "initial_form_name": "Alternate (1)", "initial_form_type": "alternate"},
        ).json()
        f_ironhorn = c_ironhorn["form_id"]
        f_scrapper = c_scrapper["form_id"]

        # Seed chunk with legacy direct_override_asset_id + 3 sightings (2 unknown + 1 wrong recommendation)
        cid = db.new_id("chk")
        ov_asset = db.new_id("ast")
        s_a, s_b, s_rec = db.new_id("sgt"), db.new_id("sgt"), db.new_id("sgt")
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO assets (id, project_id, kind, name, file_path, description, is_sheet, role, created_at)
                VALUES (?, ?, 'direct_override', 'chunk_0001_override', ?, 'Legacy override', 0, 'override', ?)
                """,
                (ov_asset, pid, str(two_char_frame), db.utc_now()),
            )
            conn.execute(
                """
                INSERT INTO chunks (
                    id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                    start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                    source_keyframe_path, keyframe_frame_offset, continuity_mode, direct_override_asset_id
                ) VALUES (?, ?, 11, 1, 0, 1, 0.0, 2.0, 2.0, 32, 33, 33, ?, 0, 'chain', ?)
                """,
                (cid, pid, str(two_char_frame), ov_asset),
            )
            # Attach wrong form to chunk to verify reassign removes it cleanly
            conn.execute(
                "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, 1)",
                (cid, f_ironhorn),
            )
            now = db.utc_now()
            conn.execute(
                """
                INSERT INTO character_sightings (
                    id, project_id, chunk_id, chunk_index, crop_path, full_frame_path, bbox_json,
                    embedding_json, predicted_form_id, confidence, label, description, triage_status, created_at
                ) VALUES
                    (?, ?, ?, 11, ?, ?, NULL, NULL, NULL, 0.0, 'Purple Figure', 'Left figure', 'unreviewed', ?),
                    (?, ?, ?, 11, ?, ?, NULL, NULL, NULL, 0.0, 'Rock Hallucination', 'False rock', 'unreviewed', ?),
                    (?, ?, ?, 11, ?, ?, '[575, 100, 950, 900]', NULL, ?, 0.65, 'Ironhorn?', 'Orange right figure', 'unreviewed', ?)
                """,
                (
                    s_a, pid, cid, str(two_char_frame), str(two_char_frame), now,
                    s_b, pid, cid, str(two_char_frame), str(two_char_frame), now,
                    s_rec, pid, cid, str(crop_right), str(two_char_frame), f_ironhorn, now,
                ),
            )

        # Verify GET /sightings reports multi_character_frames, frame_siblings, and unboxed_count=2
        ls = client.get(f"/api/v1/projects/{pid}/sightings").json()
        assert ls["counts"]["unboxed_count"] == 2
        assert ls["counts"]["multi_char_frames"] == 1
        assert len(ls["frame_siblings"][cid]) == 3

        # 2) PATCH /sightings/{s_a}/bbox crops and computes embedding cleanly
        pb = client.patch(f"/api/v1/sightings/{s_a}/bbox", json={"bbox": [50, 100, 425, 900]})
        assert pb.status_code == 200
        pbd = pb.json()
        assert pbd["bbox"] == [50, 100, 425, 900]
        assert pbd["has_crop"] is True

        # Verify media endpoint serves both crop and full modes
        assert client.get(f"/api/v1/media/sighting/{s_a}?mode=crop").status_code == 200
        assert client.get(f"/api/v1/media/sighting/{s_a}?mode=full").status_code == 200

        # 3) Resolve s_a (assign + explicit source_bank_sighting_ids=[s_a]) and atomically discard s_b
        res_mix = client.post(
            f"/api/v1/projects/{pid}/sightings/resolve",
            json={
                "sighting_ids": [s_a],
                "discard_sighting_ids": [s_b],
                "action": "merge_into_form",
                "target_form_id": f_ironhorn,
                "add_to_source_bank": True,
                "source_bank_sighting_ids": [s_a],
                "back_propagate": True,
            },
        )
        assert res_mix.status_code == 200
        rmd = res_mix.json()
        assert rmd["resolved_count"] == 1
        assert rmd["discarded_count"] == 1
        assert rmd["source_bank_added"] == 1

        # 4) Reassign recommendation s_rec from f_ironhorn -> f_scrapper
        res_re = client.post(
            f"/api/v1/projects/{pid}/sightings/resolve",
            json={
                "sighting_ids": [s_rec],
                "action": "reassign",
                "target_form_id": f_scrapper,
                "add_to_source_bank": True,
                "source_bank_sighting_ids": [s_rec],
                "back_propagate": True,
            },
        )
        assert res_re.status_code == 200
        ch_after = client.get(f"/api/v1/projects/{pid}/chunks").json()[0]
        assert f_scrapper in ch_after["character_form_ids"]

        # 5) Manual user-drawn box via POST /sightings/manual
        man = client.post(
            f"/api/v1/projects/{pid}/sightings/manual",
            json={
                "chunk_id": cid,
                "bbox": [60, 120, 400, 880],
                "label": "Manual Ironhorn",
                "target_form_id": f_ironhorn,
                "add_to_source_bank": False,
                "back_propagate": True,
            },
        )
        assert man.status_code == 200
        assert man.json()["has_crop"] is True
        assert man.json()["triage_status"] == "confirmed"

        # 6) Direct override auto-unpin on Astra escalation apply-and-render
        esc_id = db.new_id("ast")
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO astra_reports (
                    id, project_id, report_type, chunk_id, scene_index, model_used, payload_json, created_at
                ) VALUES (?, ?, 'chunk_escalation', ?, 1, 'gpt-6.3-astra', '{}', ?)
                """,
                (esc_id, pid, cid, db.utc_now()),
            )
        # Prevent worker from executing real ComfyUI job by stubbing enqueue_job
        async def _fake_enqueue(**kwargs):
            return {"id": db.new_id("job"), **kwargs}
        monkeypatch.setattr(app.state.job_manager, "enqueue_job", _fake_enqueue)

        esc_res = client.post(
            f"/api/v1/projects/{pid}/astra/apply-escalation-and-render",
            json={"report_id": esc_id, "apply_keyframe_offset": False, "auto_render": True},
        )
        assert esc_res.status_code == 200
        ed = esc_res.json()
        assert ed["chunk"]["direct_override_asset_id"] is None
        assert "Unpinned direct override" in ed["applied_changes"]


def test_calibration_dojo_hill_climb_matrix_and_graduation(tmp_path: Path, monkeypatch):
    """Verify Dojo clamping, local metrics, multi-chunk sheets, Hill-Climb Keep/Revert ratchet, 1-call Matrix Sweep, and Graduation/Presets."""
    import asyncio
    import json
    from PIL import Image
    from app import astra_client, dojo_engine

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    db.init_db()

    # 1) Parameter clamping & safety gap checks
    cl = dojo_engine.clamp_dojo_params("video", "ltx23", {"canny_low": 0.40, "canny_high": 0.42, "stage1_steps": 99})
    assert cl["stage1_steps"] == 36
    assert cl["canny_high"] >= cl["canny_low"] + 0.12

    # 2) Local objective metrics & multi-chunk comparison sheets
    kf1 = tmp_path / "kf1.png"
    kf2 = tmp_path / "kf2.png"
    Image.new("RGB", (320, 240), (90, 120, 160)).save(kf1)
    Image.new("RGB", (320, 240), (110, 130, 150)).save(kf2)
    m_kf = dojo_engine.compute_keyframe_metrics(kf1, kf2)
    assert "edge_iou" in m_kf and "sharpness" in m_kf

    vid1 = tmp_path / "v1.mp4"
    vid2 = tmp_path / "v2.mp4"
    _make_synthetic_video(vid1, duration_sec=1.2)
    _make_synthetic_video(vid2, duration_sec=1.2)
    m_vid = dojo_engine.compute_video_metrics(vid1, vid2)
    assert "edge_iou" in m_vid and "temporal_flicker" in m_vid and "color_stability" in m_vid

    pw_sheet = dojo_engine.build_dojo_pairwise_sheet(
        "keyframe",
        [
            {"chunk_index": 0, "source_path": str(kf1), "champion_path": str(kf2), "candidate_path": str(kf2)},
            {"chunk_index": 1, "source_path": str(kf2), "champion_path": str(kf1), "candidate_path": str(kf1)},
        ],
        tmp_path / "pw.jpg",
    )
    assert pw_sheet.is_file()

    # 3) Mock Astra health + Dojo judges + ComfyUI renderers to test Hill-Climb & Matrix end-to-end with 0 GPU/quota cost
    async def _fake_health(force: bool = False):
        return {"available": True, "cli_installed": True, "cli_version": "0.177.4", "auth_present": True, "model": "gpt-6.3-astra"}

    monkeypatch.setattr(astra_client, "check_astra_health", _fake_health)

    hc_calls = {"n": 0}
    async def _fake_judge_trial(**kwargs):
        hc_calls["n"] += 1
        n = hc_calls["n"]
        if n == 1:
            return {
                "winner": "candidate",
                "candidate_scores": {"photorealism": 6.5, "structure_fidelity": 6.5, "character_consistency": 6.0, "artifact_freedom": 6.5, "temporal_stability": 6.5},
                "weighted_score": 6.4,
                "primary_defect": "Soft textures",
                "critique": "Baseline acceptable; raise guidance for sharper textures.",
                "stop_recommended": False,
                "next_proposal": {
                    "hypothesis": "Raise FLUX guidance from 4.0 to 4.8",
                    "model_id": None, "steps": 32, "guidance": 4.8, "cfg": None, "denoise": None,
                    "stage1_mode": None, "stage1_steps": None, "stage1_cfg": None,
                    "canny_low": None, "canny_high": None, "ic_lora_strength": None, "guide_strength": None,
                    "frame0_s1_strength": None, "frame0_s2_strength": None, "two_stage_upscale": None,
                    "vace_strength": None, "high_end_step": None, "pin_frame0": None,
                    "prompt_append": "crisp weathered brushed metal textures", "neg_prompt_append": None,
                },
            }
        if n == 2:
            return {
                "winner": "candidate",
                "candidate_scores": {"photorealism": 8.4, "structure_fidelity": 8.2, "character_consistency": 8.0, "artifact_freedom": 8.2, "temporal_stability": 8.0},
                "weighted_score": 8.2,
                "primary_defect": "Minor highlight clipping",
                "critique": "Substantially sharper metal craftsmanship with faithful silhouette.",
                "stop_recommended": False,
                "next_proposal": {
                    "hypothesis": "Test slightly higher guidance 5.6",
                    "model_id": None, "steps": 34, "guidance": 5.6, "cfg": None, "denoise": None,
                    "stage1_mode": None, "stage1_steps": None, "stage1_cfg": None,
                    "canny_low": None, "canny_high": None, "ic_lora_strength": None, "guide_strength": None,
                    "frame0_s1_strength": None, "frame0_s2_strength": None, "two_stage_upscale": None,
                    "vace_strength": None, "high_end_step": None, "pin_frame0": None,
                    "prompt_append": None, "neg_prompt_append": None,
                },
            }
        return {
            "winner": "champion",
            "candidate_scores": {"photorealism": 7.0, "structure_fidelity": 7.2, "character_consistency": 7.0, "artifact_freedom": 7.0, "temporal_stability": 7.0},
            "weighted_score": 7.1,
            "primary_defect": "Overcooked contrast at g=5.6",
            "critique": "Guidance 5.6 introduced harsh halos; Champion (g=4.8) wins.",
            "stop_recommended": True,
            "next_proposal": {
                "hypothesis": "Done",
                "model_id": None, "steps": None, "guidance": None, "cfg": None, "denoise": None,
                "stage1_mode": None, "stage1_steps": None, "stage1_cfg": None,
                "canny_low": None, "canny_high": None, "ic_lora_strength": None, "guide_strength": None,
                "frame0_s1_strength": None, "frame0_s2_strength": None, "two_stage_upscale": None,
                "vace_strength": None, "high_end_step": None, "pin_frame0": None,
                "prompt_append": None, "neg_prompt_append": None,
            },
        }

    async def _fake_judge_matrix(**kwargs):
        vs = kwargs["variant_summaries"]
        return {
            "winner_label": vs[1]["label"],
            "overall_summary": "Variant B achieved best photorealism and edge alignment.",
            "rankings": [
                {
                    "label": v["label"],
                    "scores": {"photorealism": 8.5 if i == 1 else 7.0, "structure_fidelity": 8.2, "character_consistency": 8.0, "artifact_freedom": 8.0, "temporal_stability": 8.0},
                    "weighted_score": 8.2 if i == 1 else 7.4,
                    "strengths": "Solid",
                    "defects": "None",
                }
                for i, v in enumerate(vs)
            ],
        }

    monkeypatch.setattr(astra_client, "astra_judge_dojo_trial", _fake_judge_trial)
    monkeypatch.setattr(astra_client, "astra_judge_dojo_matrix", _fake_judge_matrix)

    with TestClient(app) as client:
        pid = client.post("/api/v1/projects", json={"name": "Dojo Multi-Chunk Test"}).json()["id"]
        c1, c2 = db.new_id("chk"), db.new_id("chk")
        with db.db_conn() as conn:
            for idx, (cid, kfp, vp) in enumerate([(c1, kf1, vid1), (c2, kf2, vid2)]):
                conn.execute(
                    """
                    INSERT INTO chunks (
                        id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                        start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                        source_clip_av_path, source_keyframe_path, keyframe_frame_offset, continuity_mode
                    ) VALUES (?, ?, ?, 0, 0, 1, 0.0, 1.2, 1.2, 20, 21, 25, ?, ?, 0, 'chain')
                    """,
                    (cid, pid, idx, str(vp), str(kfp)),
                )

        jm = app.state.job_manager

        async def _fake_render_kf(proj, chunk, model_id, params, prompt_append, neg_append, dst_png, job_id):
            Image.new("RGB", (320, 240), (100, 140, 180)).save(dst_png)
            return 1.2

        monkeypatch.setattr(jm, "_render_dojo_keyframe_for_chunk", _fake_render_kf)

        # Stub enqueue_job so we drive _run_dojo_job deterministically inside the test (status='running' prevents background worker double-pickup)
        async def _stub_enqueue(**kwargs):
            jid = db.new_id("job")
            with db.db_conn() as conn:
                conn.execute(
                    "INSERT INTO jobs (id, project_id, job_type, status, stage_label, payload_json, created_at) VALUES (?, ?, ?, 'running', ?, ?, ?)",
                    (jid, kwargs["project_id"], kwargs["job_type"], kwargs["stage_label"], json.dumps(kwargs.get("payload") or {}), db.utc_now()),
                )
            return {"id": jid, **kwargs}

        monkeypatch.setattr(jm, "enqueue_job", _stub_enqueue)

        # A) Multi-chunk Hill-Climb (2 benchmark chunks, 3 iterations: Baseline 6.4 -> Champion 8.2 -> Reverted 7.1)
        hc_resp = client.post(
            f"/api/v1/projects/{pid}/dojo/sessions",
            json={
                "stage": "keyframe",
                "mode": "hill_climb",
                "chunk_ids": [c1, c2],
                "max_iterations": 3,
                "target_score": 9.0,
                "lock_seed": True,
            },
        )
        assert hc_resp.status_code == 200
        hc_sid = hc_resp.json()["session"]["id"]
        hc_job = hc_resp.json()["job"]
        asyncio.run(jm._run_dojo_job({"id": hc_job["id"], "project_id": pid, "payload_json": json.dumps({"session_id": hc_sid})}))

        s_hc = client.get(f"/api/v1/dojo/sessions/{hc_sid}").json()
        assert s_hc["status"] == "completed"
        assert s_hc["astra_calls_used"] == 3
        assert len(s_hc["trials"]) == 3
        assert s_hc["trials"][0]["decision"] == "champion"
        assert s_hc["trials"][1]["decision"] == "champion"
        assert s_hc["trials"][2]["decision"] == "reverted"
        assert s_hc["champion_trial_id"] == s_hc["trials"][1]["id"]
        assert s_hc["trials"][1]["params"]["guidance"] == 4.8
        assert len(s_hc["trials"][1]["outputs"]) == 2

        # Verify media serving for Dojo trial output & comparison sheet
        win_tid = s_hc["champion_trial_id"]
        assert client.get(f"/api/v1/media/dojo-trial/{win_tid}?chunk_id={c2}").status_code == 200
        assert client.get(f"/api/v1/media/dojo-trial/{win_tid}/sheet").status_code == 200

        # Graduate Winner: promote to Swimlane 3 + save Calibration Preset + apply project defaults
        grad = client.post(
            f"/api/v1/dojo/sessions/{hc_sid}/graduate",
            json={
                "promote_to_chunks": True,
                "apply_to_project_defaults": True,
                "save_as_preset": True,
                "preset_name": "FLUX.2 Sharp Metal",
            },
        )
        assert grad.status_code == 200
        gdata = grad.json()
        assert gdata["preset"]["name"] == "FLUX.2 Sharp Metal"
        assert len(gdata["updated_chunks"]) == 2
        assert gdata["updated_chunks"][0]["keyframe_takes"][0]["source_type"] == "dojo_graduated"

        # Apply saved Calibration Preset to chunk c2
        app_pr = client.post(
            f"/api/v1/projects/{pid}/calibration-presets/{gdata['preset']['id']}/apply",
            json={"scope": "selected", "chunk_ids": [c2]},
        )
        assert app_pr.status_code == 200
        assert app_pr.json()["chunks"][0]["params"]["image"]["guidance"] == 4.8

        # B) Multi-chunk Matrix Sweep (3 variants x 2 chunks judged in 1 SINGLE Astra call!)
        mx_resp = client.post(
            f"/api/v1/projects/{pid}/dojo/sessions",
            json={
                "stage": "keyframe",
                "mode": "matrix_sweep",
                "chunk_ids": [c1, c2],
                "matrix_template_id": "flux_guidance_sweep",
            },
        )
        assert mx_resp.status_code == 200
        mx_sid = mx_resp.json()["session"]["id"]
        mx_job = mx_resp.json()["job"]
        asyncio.run(jm._run_dojo_job({"id": mx_job["id"], "project_id": pid, "payload_json": json.dumps({"session_id": mx_sid})}))

        s_mx = client.get(f"/api/v1/dojo/sessions/{mx_sid}").json()
        assert s_mx["status"] == "completed"
        assert s_mx["astra_calls_used"] == 1
        assert len(s_mx["trials"]) == 3
        winners = [t for t in s_mx["trials"] if t["decision"] == "matrix_winner"]
        assert len(winners) == 1
        assert s_mx["champion_trial_id"] == winners[0]["id"]

        # C) Verify reuse_existing_baseline=True skips Iter 1 GPU render (0.0s) when chunks have active takes
        hc_calls["n"] = 0
        rb_resp = client.post(
            f"/api/v1/projects/{pid}/dojo/sessions",
            json={
                "stage": "keyframe",
                "mode": "hill_climb",
                "chunk_ids": [c1, c2],
                "max_iterations": 2,
                "reuse_existing_baseline": True,
            },
        )
        assert rb_resp.status_code == 200
        rb_sid = rb_resp.json()["session"]["id"]
        rb_job = rb_resp.json()["job"]
        asyncio.run(jm._run_dojo_job({"id": rb_job["id"], "project_id": pid, "payload_json": json.dumps({"session_id": rb_sid})}))
        s_rb = client.get(f"/api/v1/dojo/sessions/{rb_sid}").json()
        assert s_rb["trials"][0]["render_seconds"] == 0.0
        assert "Reused active Swimlane 3" in s_rb["trials"][0]["hypothesis"]


def test_dojo_v2_playbook_anchors_and_auto_routing(tmp_path: Path, monkeypatch):
    """Verify all 4 Dojo v2 pillars: Keyframe-aware sheets, Global Playbook distillation, LTX/Wan Multi-Keyframe Anchors, and Scene-Type Auto-Routing."""
    import json
    from PIL import Image
    from app import dojo_engine

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    db.init_db()

    # 1) Pillar 3: LTX-2.3 Multi-Keyframe LTXVAddGuide chaining (without iclora_parameters)
    assert "multi_anchor_showdown" in dojo_engine.MATRIX_TEMPLATES
    wf_anc = workflows.build_ltx23_iclora_workflow(
        src_video_rel="stage/v.mp4",
        ref_image_rel="stage/start.png",
        prompt_text="prompt",
        negative_prompt="neg",
        output_prefix="stage/out",
        num_frames=49,
        extra_anchor_guides=[
            {"image_rel": "stage/mid.png", "frame_idx": 24, "strength": 0.70},
            {"image_rel": "stage/end.png", "frame_idx": 48, "strength": 0.75},
        ],
    )
    assert "iclora_parameters" in wf_anc["16"]["inputs"]
    assert wf_anc["82"]["class_type"] == "LTXVAddGuide"
    assert "iclora_parameters" not in wf_anc["82"]["inputs"]
    assert wf_anc["85"]["class_type"] == "LTXVAddGuide"
    assert wf_anc["85"]["inputs"]["frame_idx"] == 48
    assert wf_anc["18"]["inputs"]["video_latent"] == ["85", 2]
    assert wf_anc["21"]["inputs"]["positive"] == ["85", 0]
    assert wf_anc["26"]["inputs"]["positive"] == ["85", 0]

    # 2) Pillar 1: Keyframe-aware video comparison sheet renders Target Stylized Keyframe row
    kf_img = tmp_path / "target_kf.png"
    Image.new("RGB", (320, 240), (140, 80, 190)).save(kf_img)
    v_src = tmp_path / "src.mp4"
    v_cand = tmp_path / "cand.mp4"
    _make_synthetic_video(v_src, duration_sec=1.2)
    _make_synthetic_video(v_cand, duration_sec=1.2)

    s_without = dojo_engine.build_dojo_pairwise_sheet(
        "video",
        [{"chunk_index": 15, "source_path": str(v_src), "candidate_path": str(v_cand)}],
        tmp_path / "no_kf.jpg",
    )
    s_with = dojo_engine.build_dojo_pairwise_sheet(
        "video",
        [{"chunk_index": 15, "source_path": str(v_src), "target_kf_path": str(kf_img), "candidate_path": str(v_cand)}],
        tmp_path / "with_kf.jpg",
    )
    with Image.open(s_without) as i1, Image.open(s_with) as i2:
        assert i2.size[1] > i1.size[1]

    # 3) Pillar 2 & 4: Playbook distillation + Scene-Type Auto-Routing + VRAM-grouped bulk video queueing
    with TestClient(app) as client:
        pid = client.post("/api/v1/projects", json={"name": "Autopilot Test"}).json()["id"]
        # Enable Auto-Route on project
        client.patch(f"/api/v1/projects/{pid}", json={"pipeline_config": {"auto_route_presets": True}})

        # Seed 3 chunks: c0 (high-motion char), c1 (empty landscape), c2 (high-motion char)
        c0, c1, c2 = db.new_id("chk"), db.new_id("chk"), db.new_id("chk")
        now = db.utc_now()
        with db.db_conn() as conn:
            for idx, (cid, stype, mlevel) in enumerate([
                (c0, "character_shot", "high"),
                (c1, "empty_environment", "minimal"),
                (c2, "character_shot", "high"),
            ]):
                conn.execute(
                    """
                    INSERT INTO chunks (
                        id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                        start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                        source_clip_av_path, source_keyframe_path, keyframe_frame_offset, continuity_mode
                    ) VALUES (?, ?, ?, ?, 0, 1, 0.0, 1.5, 1.5, 24, 25, 25, ?, ?, 0, 'chain')
                    """,
                    (cid, pid, idx, idx, str(v_src), str(kf_img)),
                )
                conn.execute(
                    """
                    INSERT INTO chunk_analyses (
                        id, chunk_id, project_id, status, scene_type, scene_description,
                        lighting_and_setting, recommended_sheets_json, unregistered_characters_json,
                        recommended_prompt, recommended_neg_prompt, use_grounded_prompt,
                        camera_motion, motion_description, motion_intensity, mid_chunk_entrances_json,
                        recommended_video_prompt, recommended_video_neg_prompt, use_grounded_video_prompt,
                        video_advisory, model_used, analyzed_at
                    ) VALUES (?, ?, ?, 'completed', ?, 'desc', 'sun', '[]', '[]', 'p', 'n', 1, 'static_locked', 'm', ?, '[]', 'vp', 'vn', 1, '', 'qwen3-vl', ?)
                    """,
                    (db.new_id("anl"), cid, pid, stype, mlevel, now),
                )

            # Seed a completed Dojo session with 1 Champion + 1 Reverted trial -> distill Global Playbook lessons
            sid = db.new_id("dojo")
            conn.execute(
                """
                INSERT INTO dojo_sessions (id, project_id, name, stage, mode, chunk_ids_json, config_json, status, created_at)
                VALUES (?, ?, 'Playbook Seed', 'video', 'hill_climb', ?, '{}', 'completed', ?)
                """,
                (sid, pid, json.dumps([c0]), now),
            )
            conn.execute(
                """
                INSERT INTO dojo_trials (
                    id, session_id, iteration_index, variant_label, stage, model_id, params_json,
                    anchor_mode, weighted_score, decision, hypothesis, astra_critique, created_at
                ) VALUES
                    (?, ?, 1, 'Baseline', 'video', 'ltx23', '{"guide_strength": 1.0}', 'start_only', 6.0, 'champion', 'Base', 'Good', ?),
                    (?, ?, 2, 'Reverted', 'video', 'ltx23', '{"guide_strength": 1.15}', 'start_only', 5.2, 'reverted', 'Raise guide', 'Froze head rotation', ?)
                """,
                (db.new_id("dtl"), sid, now, db.new_id("dtl"), sid, now),
            )
            lessons = dojo_engine.distill_dojo_lessons(conn, sid, global_default=True)
            assert len(lessons) >= 1
            assert any(l["outcome"] == "avoid" for l in lessons)

        # Verify Global Playbook API returns distilled lesson + manual pin works
        pb = client.get(f"/api/v1/projects/{pid}/dojo/playbook").json()
        assert len(pb["lessons"]) >= 1
        assert pb["lessons"][0]["project_id"] is None  # Global by default!

        pinned = client.post(
            f"/api/v1/projects/{pid}/dojo/playbook",
            json={"stage": "video", "model_id": "wan22_vace", "outcome": "worked", "summary": "Wan 2.2 handles rapid head turns smoothly."},
        )
        assert pinned.status_code == 200

        # Create 2 Auto-Route Calibration Presets
        p_wan = client.post(
            f"/api/v1/projects/{pid}/calibration-presets",
            json={
                "name": "High-Motion Character (Wan 2.2)",
                "stage": "video",
                "model_id": "wan22_vace",
                "params": {"vace_strength": 0.82},
                "anchor_mode": "start_end",
                "anchor_strength": 0.70,
                "auto_route_enabled": True,
                "route_rules": {"scene_types": ["character_shot"], "motion_intensities": ["high"], "priority": 20},
            },
        ).json()
        p_ltx = client.post(
            f"/api/v1/projects/{pid}/calibration-presets",
            json={
                "name": "Clean Landscape (LTX-2.3)",
                "stage": "video",
                "model_id": "ltx23",
                "params": {"canny_low": 0.28, "canny_high": 0.60},
                "anchor_mode": "start_only",
                "auto_route_enabled": True,
                "route_rules": {"scene_types": ["empty_environment"], "motion_intensities": ["*"], "priority": 10},
            },
        ).json()
        assert p_wan["auto_route_enabled"] is True and p_ltx["auto_route_enabled"] is True

        # Preview Auto-Route
        prev = client.get(f"/api/v1/projects/{pid}/auto-route-preview").json()
        assert prev["by_chunk"][c0]["model_id"] == "wan22_vace"
        assert prev["by_chunk"][c0]["anchor_mode"] == "start_end"
        assert prev["by_chunk"][c1]["model_id"] == "ltx23"
        assert prev["by_chunk"][c2]["model_id"] == "wan22_vace"

        # Queue bulk videos with Auto-Route -> verify VRAM-friendly grouping (ltx23 chunk c1 queued BEFORE wan22_vace c0, c2!)
        queued_calls = []
        async def _capture_enqueue(**kwargs):
            queued_calls.append(kwargs)
            return {"id": db.new_id("job"), **kwargs}
        monkeypatch.setattr(app.state.job_manager, "enqueue_job", _capture_enqueue)

        q_res = client.post(
            f"/api/v1/projects/{pid}/jobs/videos",
            json={"mode": "selected", "chunk_ids": [c0, c1, c2]},
        )
        assert q_res.status_code == 200
        assert q_res.json()["auto_routed"] is True
        assert [q["model_id"] for q in queued_calls] == ["ltx23", "wan22_vace", "wan22_vace"]
        assert queued_calls[1]["payload"]["params_override"]["anchor_mode"] == "start_end"


def test_wan_lighting_fixes_and_exposure_stabilizer(tmp_path: Path):
    """Verify Wan 2.2 shift/high_end defaults, 2-frame pin_frame0 mask, fixed Dual-Ref control_video, and CIELAB exposure lock."""
    import cv2
    import numpy as np
    from app import dojo_engine, media, workflows

    # 1) Verify Wan 2.2 workflow defaults & 2-frame pin_frame0 + Dual-Ref Canny propagation
    g = workflows.build_wan_vace_workflow(
        input_video_rel="in.mp4",
        ref_image_rel="start.png",
        output_prefix="out",
        pos_prompt="photorealistic beast",
        neg_prompt="blurry",
        wan_length=17,
        wan_shift=6.5,
        high_end_step=10,
        pin_frame0=True,
        extra_ref_image_rel="end.png",
        extra_ref_strength=0.65,
    )
    assert g["9"]["inputs"]["shift"] == 6.5
    assert g["20"]["inputs"]["shift"] == 6.5
    assert g["14"]["inputs"]["end_at_step"] == 10
    assert g["15"]["inputs"]["start_at_step"] == 10
    # 2-frame pin_frame0 required so WanVaceToVideo's nearest-exact mask hits latent 0
    assert g["30b"]["inputs"]["amount"] == 2
    assert g["34b"]["inputs"]["amount"] == 2
    assert g["31"]["inputs"]["batch_index"] == 2
    assert g["31"]["inputs"]["length"] == 15
    assert g["13"]["inputs"]["control_video"] == ["32", 0]
    assert g["13"]["inputs"]["control_masks"] == ["39", 0]
    # Dual-Ref node '22' must carry control_video & control_masks (not solid grey 0.5!)
    assert g["22"]["inputs"]["control_video"] == ["32", 0]
    assert g["22"]["inputs"]["control_masks"] == ["39", 0]

    # 2) Verify Dojo clamping & built-in wan_lighting_fix template
    assert "wan_lighting_fix" in dojo_engine.MATRIX_TEMPLATES
    clamped = dojo_engine.clamp_dojo_params("video", "wan22_vace", {"wan_shift": 5.0, "high_end_step": 10})
    assert clamped["wan_shift"] == 5.0
    assert clamped["high_end_step"] == 10
    assert clamped["pin_frame0"] is True
    assert clamped["stabilize_exposure"] is True

    # 3) Verify CIELAB temporal exposure stabilizer clamps opening 3D-VAE flash while preserving clean clips
    flash_frames = []
    for i in range(12):
        val = 195 if i == 0 else (165 if i == 1 else (130 if i == 2 else 75))
        flash_frames.append(np.full((64, 64, 3), val, dtype=np.uint8))
    src_mp4 = tmp_path / "flash.mp4"
    dst_mp4 = tmp_path / "fixed.mp4"
    media.write_frames_mp4(flash_frames, src_mp4, fps=16.0, crf=12)
    media.stabilize_video_exposure(src_mp4, dst_mp4, fps=16.0, max_frames=12)

    fixed = media.extract_frames_rgb(dst_mp4)
    assert len(fixed) == 12
    l_vals = [float(cv2.cvtColor(f, cv2.COLOR_RGB2LAB)[:, :, 0].mean()) for f in fixed]
    # Opening frame flash (~195 RGB -> ~200 L*) must be pulled down close to body (~75 RGB -> ~82 L*)
    assert abs(l_vals[0] - l_vals[6]) < 20.0
    assert max(abs(l_vals[i + 1] - l_vals[i]) for i in range(len(l_vals) - 1)) < 12.0


def test_chained_anchor_character_lock_and_scene_director_anti_bleed(tmp_path: Path):
    """Verify chained Mid/End anchors explicitly bind character sheet image 3 + anti-organic lock and Scene Director isolates per-chunk lighting."""
    from app import astra_client
    from app.job_queue import JobManager

    sheet_img = tmp_path / "swiftrunner_sheet.png"
    sheet_img.write_bytes(b"fake_png")
    prompt = JobManager._build_chained_anchor_prompt(
        sheets=[
            {
                "name": "Swiftrunner (Alternate (1))",
                "file_path": str(sheet_img),
                "description": "weathered yellow-and-black-spotted mechanical Mecha cheetah Swiftrunner with glowing green optic eyes",
                "is_sheet": True,
            }
        ],
        scene_description="The cheetah approaches a curved reflective metal panel with its reflection on the right.",
        lora_triggers=["swiftrunner_mech"],
    )
    assert prompt.startswith("swiftrunner_mech, ")
    assert "image 3 is the multi-angle character turnaround reference sheet" in prompt
    assert "weathered yellow-and-black-spotted mechanical Mecha cheetah Swiftrunner" in prompt
    assert "NEVER revert mechanical" in prompt
    assert "curved reflective metal panel" in prompt

    # Verify Scene Director schema requires chunk-isolated lighting_and_setting
    plan_schema = astra_client.SCHEMA_SCENE_DIRECTOR["properties"]["chunk_plans"]["items"]
    assert "lighting_and_setting" in plan_schema["properties"]
    assert "lighting_and_setting" in plan_schema["required"]


def test_character_merge_duplicates_and_autopilot_api(tmp_path: Path, monkeypatch):
    """Verify fuzzy duplicate detection, zero-loss Character & Look merge, move form, and Autopilot job queueing."""
    import json
    from PIL import Image
    from app import dojo_engine

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    db.init_db()

    with TestClient(app) as client:
        pid = client.post("/api/v1/projects", json={"name": "Autopilot & Merge Test"}).json()["id"]

        # Create 3 duplicate Stingerox cards (2x Alternate (1) + 1x Primary) + 1 Accessory card
        c1 = client.post(
            f"/api/v1/projects/{pid}/characters",
            json={"name": "Stingerox", "initial_form_name": "Primary", "initial_form_type": "primary"},
        ).json()
        c2 = client.post(
            f"/api/v1/projects/{pid}/characters",
            json={"name": "Stingerok", "initial_form_name": "Alternate (1)", "initial_form_type": "alternate"},
        ).json()
        c3 = client.post(
            f"/api/v1/projects/{pid}/characters",
            json={"name": "Stingerok", "initial_form_name": "Alternate (1)", "initial_form_type": "alternate"},
        ).json()
        c_acc = client.post(
            f"/api/v1/projects/{pid}/characters",
            json={"name": "Scout Drone", "initial_form_name": "Scout Drone", "initial_form_type": "accessory"},
        ).json()

        # Attach distinct media + chunks to the duplicate Alternate (1) forms so zero-loss migration is verified
        img_a = tmp_path / "beast_a.png"
        img_b = tmp_path / "beast_b.png"
        Image.new("RGB", (64, 64), (100, 40, 120)).save(img_a)
        Image.new("RGB", (64, 64), (120, 60, 140)).save(img_b)
        with db.db_conn() as conn:
            now = db.utc_now()
            conn.execute(
                "INSERT INTO character_media (id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, created_at) VALUES (?, ?, 'source', 'front', ?, 1, 0, 'test', ?)",
                (db.new_id("cmed"), c2["form_id"], str(img_a), now),
            )
            conn.execute(
                "INSERT INTO character_media (id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, created_at) VALUES (?, ?, 'source', 'side', ?, 1, 0, 'test', ?)",
                (db.new_id("cmed"), c3["form_id"], str(img_b), now),
            )
            chk1, chk2 = db.new_id("chk"), db.new_id("chk")
            for idx, cid in enumerate([chk1, chk2]):
                conn.execute(
                    """
                    INSERT INTO chunks (id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                                        start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length)
                    VALUES (?, ?, ?, 1, ?, 2, 0.0, 2.0, 2.0, 48, 49, 49)
                    """,
                    (cid, pid, idx, idx),
                )
            conn.execute("INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, 1)", (chk1, c2["form_id"]))
            conn.execute("INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, 1)", (chk2, c3["form_id"]))

        # 1) Fuzzy duplicate detector must group Stingerox + Stingerok + Stingerok
        dups = client.get(f"/api/v1/projects/{pid}/characters/duplicates").json()
        assert dups["count"] == 1
        g = dups["groups"][0]
        assert g["member_count"] == 3
        beast_prev = [lk for lk in g["resulting_looks"] if lk["name"] == "Alternate (1)"][0]
        assert beast_prev["will_combine"] is True
        assert beast_prev["total_media"] == 2

        # 2) Merge the duplicate group -> 1 Stingerox card with 2 Looks (Alternate (1) combined + Primary separate)
        mres = client.post(
            "/api/v1/characters/merge",
            json={
                "project_id": pid,
                "target_character_id": c1["character_id"],
                "source_character_ids": [c2["character_id"], c3["character_id"]],
                "new_name": "Stingerox",
                "auto_combine_matching_looks": True,
            },
        )
        assert mres.status_code == 200
        body = mres.json()
        assert len(body["duplicates"]) == 0
        scorp = [c for c in body["bible"]["characters"] if c["name"] == "Stingerox"][0]
        assert len(scorp["forms"]) == 2
        beast_look = [f for f in scorp["forms"] if f["name"] == "Alternate (1)"][0]
        assert len(beast_look["source_media"]) == 2
        assert beast_look["chunk_count"] == 2  # Both chunks preserved without loss!

        # 3) Move Cyber Bee Accessory under Stingerox -> single card now holds 2 Looks + 1 Accessory
        mv = client.post(
            f"/api/v1/character-forms/{c_acc['form_id']}/move",
            json={"project_id": pid, "target_character_id": scorp["id"], "form_type": "accessory"},
        )
        assert mv.status_code == 200
        scorp_after = [c for c in mv.json()["bible"]["characters"] if c["id"] == scorp["id"]][0]
        assert len([f for f in scorp_after["forms"] if f["form_type"] != "accessory"]) == 2
        assert len([f for f in scorp_after["forms"] if f["form_type"] == "accessory"]) == 1

        # 4) Verify Autopilot job endpoint + anchor_mode='auto' clamping
        assert dojo_engine.clamp_dojo_params("video", "ltx23", {"anchor_mode": "auto"})["anchor_mode"] == "auto"
        queued_auto = []
        async def _cap_auto(**kwargs):
            queued_auto.append(kwargs)
            return {"id": db.new_id("job"), **kwargs}
        monkeypatch.setattr(app.state.job_manager, "enqueue_job", _cap_auto)

        ap = client.post(
            f"/api/v1/projects/{pid}/jobs/autopilot",
            json={"mode": "scene", "scene_index": 1, "quality_profile": "cinema_qa"},
        )
        assert ap.status_code == 200
        assert ap.json()["queued"] is True
        assert ap.json()["chunk_count"] == 2
        assert queued_auto[0]["job_type"] == "autopilot"
        assert queued_auto[0]["payload"]["chunk_ids"] == [chk1, chk2]
        assert queued_auto[0]["payload"]["auto_retry_limit"] == 1

        # 5) Verify Triage resolution syncs back to chunk_analyses (Detected Characters + clears Unregistered Spotted)
        with db.db_conn() as conn:
            now = db.utc_now()
            conn.execute(
                """
                INSERT INTO chunk_analyses (
                    id, chunk_id, project_id, status, scene_type, scene_description, lighting_and_setting,
                    recommended_sheets_json, unregistered_characters_json, analyzed_at
                ) VALUES (?, ?, ?, 'completed', 'empty_environment', 'Three creatures in jungle', 'daylight', '[]', ?, ?)
                """,
                (
                    db.new_id("anl"),
                    chk1,
                    pid,
                    json.dumps([
                        {"label": "Grey Rhinoceros-like Creature", "description": "Standing rhino"},
                        {"label": "Small Rodent-like Creature", "description": "Rodent on branch"},
                    ]),
                    now,
                ),
            )
            s_rhino = db.new_id("sgt")
            s_rodent = db.new_id("sgt")
            conn.execute(
                """
                INSERT INTO character_sightings (
                    id, project_id, chunk_id, chunk_index, crop_path, label, description, triage_status, created_at
                ) VALUES (?, ?, ?, 0, ?, 'Grey Rhinoceros-like Creature', 'Standing rhino', 'unreviewed', ?),
                         (?, ?, ?, 0, ?, 'Small Rodent-like Creature', 'Rodent on branch', 'unreviewed', ?)
                """,
                (s_rhino, pid, chk1, str(img_a), now, s_rodent, pid, chk1, str(img_b), now),
            )

        res_tri = client.post(
            f"/api/v1/projects/{pid}/sightings/resolve",
            json={
                "sighting_ids": [s_rhino],
                "discard_sighting_ids": [s_rodent],
                "action": "merge_into_form",
                "target_form_id": beast_look["id"],
                "add_to_source_bank": False,
                "back_propagate": True,
            },
        )
        assert res_tri.status_code == 200
        chunks_after = client.get(f"/api/v1/projects/{pid}/chunks").json()
        c1_after = [c for c in chunks_after if c["id"] == chk1][0]
        assert any(r["asset_id"] == beast_look["id"] and r["status"] == "accepted" for r in c1_after["analysis"]["recommended_sheets"])
        assert c1_after["analysis"]["unregistered_characters"] == []
        assert c1_after["analysis"]["scene_type"] == "character_shot"


def test_qa_prompt_replace_score_normalization_and_space_fx_guard(tmp_path: Path, monkeypatch):
    """Verify Output QA replaces conflicted prompts cleanly, normalizes 0-100 scores to 1-10, and guards daylight space_or_fx."""
    import json
    from app import astra_client, vision

    # 1) Score normalization (handles 0-100 drift cleanly)
    assert astra_client.normalize_qa_score(57) == 5.7
    assert astra_client.normalize_qa_score(8) == 8.0
    assert astra_client.normalize_qa_score(100) == 10.0

    # 2) Daylight canyon space_or_fx must NOT inject starfields/spacecraft; genuine deep space still does
    canyon_pos, canyon_neg = vision.synthesize_grounded_prompts(
        scene_type="space_or_fx",
        scene_description="Wide elevated rocky canyon with blue river water and translucent golden wings.",
        lighting_and_setting="Bright outdoor daylight.",
        accepted_sheets=[],
        default_style_prompt="",
        default_style_neg="blurry",
    )
    assert "upgrade starfields" not in canyon_pos.lower()
    assert "starfield" in canyon_neg.lower()
    assert "landscape" not in canyon_neg.lower()

    space_pos, _ = vision.synthesize_grounded_prompts(
        scene_type="space_or_fx",
        scene_description="Deep space starfield with glowing purple wormhole and two starships.",
        lighting_and_setting="Dark outer space.",
        accepted_sheets=[],
        default_style_prompt="",
        default_style_neg="blurry",
    )
    assert "starfields" in space_pos.lower()

    # 3) Apply Astra QA Fix with *_replace overwrites bloated conflicted prompt instead of appending
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    db.init_db()
    with TestClient(app) as client:
        pid = client.post("/api/v1/projects", json={"name": "QA Replace Test"}).json()["id"]
        chk_id = db.new_id("chk")
        rep_id = db.new_id("ast")
        with db.db_conn() as conn:
            now = db.utc_now()
            conn.execute(
                """
                INSERT INTO chunks (id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                                    start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                                    style_prompt_override, video_prompt_override)
                VALUES (?, ?, 10, 10, 0, 1, 0.0, 0.88, 0.88, 14, 17, 17,
                        'OLD BLOATED STARFIELD SPACECRAFT CONFLICT', 'OLD BLOATED VIDEO STARFIELD CONFLICT')
                """,
                (chk_id, pid),
            )
            qa_payload = {
                "overall_verdict": "needs_rerender",
                "quality_score": 6,
                "summary": "Starfield boilerplate conflicted with daylight canyon.",
                "defects": [],
                "recommended_fix": {
                    "fix_summary": "Replace conflicted prompts cleanly",
                    "apply_stage": "both",
                    "suggested_keyframe_offset": None,
                    "suggested_style_prompt_replace": "Clean daylight canyon with translucent golden insect wings.",
                    "suggested_style_prompt_append": "",
                    "suggested_style_neg_append": "starfield",
                    "suggested_video_prompt_replace": "Clean daylight canyon clip with golden insect wings sweeping.",
                    "suggested_video_prompt_append": "",
                    "suggested_video_neg_append": "starfield",
                    "suggested_canny_low": None,
                    "suggested_canny_high": None,
                    "suggested_stage1_mode": None,
                    "enable_color_match": None,
                },
            }
            conn.execute(
                """
                INSERT INTO astra_reports (id, project_id, report_type, chunk_id, scene_index, model_used, payload_json, created_at)
                VALUES (?, ?, 'output_qa', ?, 10, 'gpt-6.3-astra', ?, ?)
                """,
                (rep_id, pid, chk_id, json.dumps(qa_payload), now),
            )
        res = client.post(
            f"/api/v1/projects/{pid}/astra/apply-fix",
            json={"report_id": rep_id, "auto_render": False},
        )
        assert res.status_code == 200
        ch_after = res.json()["chunk"]
        assert ch_after["style_prompt_override"] == "Clean daylight canyon with translucent golden insect wings."
        assert ch_after["video_prompt_override"] == "Clean daylight canyon clip with golden insect wings sweeping."
        assert "OLD BLOATED" not in ch_after["style_prompt_override"]


def _make_bt709_fixture_mp4(dst_mp4: Path, *, width: int = 160, height: int = 120, frames: int = 8, with_audio: bool = True) -> Path:
    """Create a real progressive limited-range BT.709 yuv420p CFR 16fps MP4 fixture with moving textured patch."""
    import cv2
    import numpy as np
    from app import vfx_tools

    tmp_dir = dst_mp4.parent / f"_frames_{dst_mp4.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    # Textured 36x36 moving subject patch so LK optical flow has rich corners
    patch = rng.integers(40, 230, size=(36, 36, 3), dtype=np.uint8)
    cv2.rectangle(patch, (4, 4), (31, 31), (245, 210, 60), 2)
    cv2.line(patch, (4, 4), (31, 31), (30, 180, 240), 2)
    cv2.line(patch, (31, 4), (4, 31), (220, 60, 180), 2)

    for i in range(frames):
        bg = np.full((height, width, 3), (24, 32, 48), dtype=np.uint8)
        # Subtle grid background
        bg[::16, :, :] = (40, 52, 72)
        bg[:, ::16, :] = (40, 52, 72)
        x0 = 28 + i * 3
        y0 = 36 + i * 1
        bg[y0 : y0 + 36, x0 : x0 + 36] = patch
        cv2.imwrite(str(tmp_dir / f"{i:06d}.png"), cv2.cvtColor(bg, cv2.COLOR_RGB2BGR))

    ffmpeg = vfx_tools.resolve_binary("ffmpeg")
    vf = (
        "scale=in_range=full:out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd,"
        "format=yuv420p,setsar=1/1,"
        "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709"
    )
    cmd = [
        ffmpeg, "-y", "-nostdin", "-v", "error", "-xerror",
        "-framerate", "16", "-start_number", "0", "-i", str(tmp_dir / "%06d.png"),
    ]
    if with_audio:
        dur = frames / 16.0
        cmd.extend(["-f", "lavfi", "-t", f"{dur:.4f}", "-i", "sine=frequency=440:sample_rate=48000"])
    cmd.extend([
        "-map", "0:v:0",
        "-vf", vf,
        "-fps_mode", "passthrough",
        "-c:v", "libx264", "-preset", "fast", "-crf", "14",
        "-video_track_timescale", "16384", "-movie_timescale", "16384",
        "-movflags", "+faststart",
    ])
    if with_audio:
        cmd.extend(["-map", "1:a:0", "-c:a", "aac", "-b:a", "128k"])
    else:
        cmd.append("-an")
    cmd.append(str(dst_mp4))
    proc = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, check=False)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    return dst_mp4


def test_cinematic_restyle_vfx_tools_end_to_end(tmp_path: Path):
    """Exercise vfx_tools probe/extract/track/project/image-check/encode/verify + path sandboxing on a real BT.709 MP4."""
    import cv2
    import json
    import numpy as np
    import shutil
    import sys
    from app import restyle_vfx, vfx_tools

    job_root = tmp_path / "job"
    job_root.mkdir()
    src_mp4 = _make_bt709_fixture_mp4(job_root / "source.mp4", frames=8, with_audio=True)

    # 1) Exact rational-clock probe
    info = vfx_tools.probe(src_mp4, timeline=True, digest=True)
    assert info["frames"] == 8
    assert info["cfr"] is True
    assert info["rate"] == "16"
    assert info["time_base"] == "1/16384"
    assert info["color"]["color_space"] == "bt709"
    assert info["color"]["color_range"] == "tv"
    assert info["audio_streams"] == 1
    assert len(info["pts"]) == 8
    assert len(info["duration_ticks"]) == 8
    assert len(info["sha256"]) == 64

    # 2) Color-managed BT.709 extract
    decoded_dir = job_root / "decoded"
    ext_res = vfx_tools.extract(src_mp4, decoded_dir)
    assert ext_res["frames"] == 8
    assert (decoded_dir / "timeline.json").is_file()

    # 3) Bidirectional LK tracking on moving textured patch (+3px X, +1px Y per frame)
    pts_in = [[36.0, 44.0], [54.0, 44.0], [46.0, 62.0]]
    tr = restyle_vfx.run_track_pair(job_root, "decoded/000000.png", "decoded/000001.png", pts_in, threshold=1.5)
    assert tr["ok"] is True
    assert tr["kept"] == 3
    assert abs(tr["points"][0][0] - 39.0) < 1.0
    assert abs(tr["points"][0][1] - 45.0) < 1.0

    # 4) TPS linear-light material projection + protected-pixel verification + path traversal rejection
    matte = np.zeros((120, 160), dtype=np.uint8)
    matte[36:72, 28:64] = 255
    cv2.imwrite(str(job_root / "matte.png"), matte)

    atlas = np.full((64, 64, 3), (170, 130, 80), dtype=np.uint8)
    atlas[::4, :, :] = (210, 175, 110)
    atlas_matte = np.full((64, 64), 255, dtype=np.uint8)
    cv2.imwrite(str(job_root / "atlas.png"), cv2.cvtColor(atlas, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(job_root / "atlas_matte.png"), atlas_matte)

    plan_path = job_root / "patch.json"
    plan_path.write_text(
        json.dumps(
            {
                "source": "decoded/000000.png",
                "matte": "matte.png",
                "atlas": "atlas.png",
                "atlas_matte": "atlas_matte.png",
                "source_xy": [[28, 36], [63, 36], [28, 71], [63, 71]],
                "atlas_xy": [[4, 4], [59, 4], [4, 59], [59, 59]],
                "source_transfer": "bt709",
                "strength": 0.8,
            }
        ),
        encoding="utf-8",
    )
    proj_res = restyle_vfx.run_project_patch(job_root, "patch.json", "patched_000000.png")
    assert proj_res["changed_outside"] == 0
    assert proj_res["changed_pixels"] > 0

    # Verify path escape is rejected by resolve_under_root
    with pytest.raises(ValueError, match="Path escape rejected"):
        restyle_vfx.resolve_under_root(job_root, "../outside.png")

    # 5) image-check verifies zero leaks outside editable mask
    ic = restyle_vfx.run_image_check(job_root, "decoded/000000.png", "patched_000000.png", editable="matte.png")
    assert ic["ok"] is True
    assert ic["changed_outside"] == 0
    assert ic["changed_pixels"] > 0

    # 6) Assemble rendered sequence (frame 0 patched, frames 1..7 copied) and encode + verify
    rendered_dir = job_root / "rendered"
    rendered_dir.mkdir()
    shutil.copy2(job_root / "patched_000000.png", rendered_dir / "000000.png")
    for i in range(1, 8):
        shutil.copy2(decoded_dir / f"{i:06d}.png", rendered_dir / f"{i:06d}.png")

    out_mp4 = job_root / "result.mp4"
    enc_res = vfx_tools.encode(src_mp4, rendered_dir, out_mp4)
    assert enc_res["ok"] is True, enc_res
    assert enc_res["frames_compared"] == 8
    assert enc_res["issues"] == {}
    assert out_mp4.is_file()

    # 7) Exercise standalone CLI wrapper skills/cinematic-restyle/scripts/vfx_tools.py
    cli_proc = subprocess.run(
        [sys.executable, str(restyle_vfx.VFX_TOOLS_SCRIPT), "verify", str(src_mp4), str(out_mp4)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_proc.returncode == 0, cli_proc.stdout + cli_proc.stderr
    cli_json = json.loads(cli_proc.stdout)
    assert cli_json["ok"] is True
    assert cli_json["command"] == "verify"


def test_cinematic_restyle_api_contract_upload_and_verify(tmp_path: Path, monkeypatch):
    """Verify VFX capabilities, Shot Contract manifest, 1-click external MP4 upload, and exact PTS/audio verification."""
    from PIL import Image

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    db.init_db()

    src_mp4 = _make_bt709_fixture_mp4(tmp_path / "chunk_0045_src.mp4", width=160, height=128, frames=8, with_audio=True)
    ext_upload_mp4 = _make_bt709_fixture_mp4(tmp_path / "external_silent.mp4", width=160, height=128, frames=8, with_audio=False)
    ref_img = tmp_path / "dreadship.png"
    Image.new("RGB", (64, 64), (110, 95, 70)).save(ref_img)

    with TestClient(app) as client:
        # 1) Capabilities endpoint
        caps = client.get("/api/v1/vfx/capabilities")
        assert caps.status_code == 200
        cdata = caps.json()
        assert cdata["skill_installed"] is True
        assert cdata["local_worker_ready"] is True
        assert cdata["vfx_tools_version"] == "1.0"

        # 2) Seed project, chunk, and attached vehicle asset
        proj = client.post(
            "/api/v1/projects",
            json={"name": "VFX API Test", "width": 160, "height": 128, "effective_fps": 16.0},
        ).json()
        pid = proj["id"]
        cid = db.new_id("chk")
        aid = db.new_id("ast")
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO assets (id, project_id, kind, name, file_path, description, is_sheet, role, created_at)
                VALUES (?, ?, 'style_ref', 'Dreadship (Marauder Starship)', ?, 'Olive-bronze armored warship', 0, 'vehicle', ?)
                """,
                (aid, pid, str(ref_img), db.utc_now()),
            )
            conn.execute(
                """
                INSERT INTO chunks (
                    id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                    start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                    source_clip_av_path, source_clip_raw_path
                ) VALUES (?, ?, 45, 29, 0, 1, 0.0, 0.5, 0.5, 8, 9, 9, ?, ?)
                """,
                (cid, pid, str(src_mp4), str(src_mp4)),
            )
            conn.execute(
                "INSERT INTO chunk_character_sheets (chunk_id, asset_id, slot) VALUES (?, ?, 1)",
                (cid, aid),
            )

        # 3) Shot Contract endpoint
        cr = client.post(f"/api/v1/chunks/{cid}/vfx/contract", json={"include_timeline": True})
        assert cr.status_code == 200, cr.text
        contract = cr.json()
        assert contract["schema_version"] == "cinematic-restyle/1.0"
        assert contract["sdr709_compliant"] is True
        assert len(contract["source_sha256"]) == 64
        assert any("Dreadship" in s["name"] for s in contract["subjects"])
        assert "pts" in contract["locks"] and "duration" in contract["locks"]

        # 4) 1-Click External Clip Upload (.mp4) -> BT.709 normalize + exact audio packet copy + auto-verify
        with ext_upload_mp4.open("rb") as f:
            up = client.post(
                f"/api/v1/chunks/{cid}/video-takes/upload",
                files={"file": ("chunk_0045_astra.mp4", f, "video/mp4")},
            )
        assert up.status_code == 200, up.text
        up_data = up.json()
        assert up_data["version"] == 1
        assert up_data["verification"]["ok"] is True, up_data["verification"]
        assert up_data["verification"]["timing_ok"] is True
        assert up_data["verification"]["color_ok"] is True
        assert up_data["verification"]["audio_ok"] is True
        assert up_data["chunk"]["video_takes"][0]["model_id"] == "external_vfx"
        # Auto-extracted Swimlane 3 keyframe v1 when chunk previously had 0 keyframe takes
        assert len(up_data["chunk"]["keyframe_takes"]) == 1
        assert up_data["chunk"]["keyframe_takes"][0]["is_active"] is True
        assert up_data["chunk"]["keyframe_takes"][0]["source_type"] == "external_vfx"
        assert Path(up_data["chunk"]["keyframe_takes"][0]["file_path"]).is_file()

        # 5) Explicit Verify endpoint persists verification on take
        vr = client.post(f"/api/v1/chunks/{cid}/vfx/verify", json={})
        assert vr.status_code == 200, vr.text
        vdata = vr.json()
        assert vdata["verification"]["ok"] is True
        assert vdata["chunk"]["video_takes"][0]["params"]["vfx_verify"]["ok"] is True


def test_cinematic_restyle_render_atlas_ipc_and_chroma_matte(tmp_path: Path):
    """Verify zero-network render-atlas IPC bridge, path containment, and blue-screen chroma matte + despill."""
    import cv2
    import json
    import numpy as np
    import os
    import sys
    import threading
    import time
    from app import restyle_vfx, vfx_tools

    job_dir = tmp_path / "vfx_job"
    job_dir.mkdir()
    ipc_dir = job_dir / "_atlas_ipc"
    ipc_dir.mkdir()

    # Source crop + style ref
    src_rgb = np.full((128, 160, 3), (80, 90, 70), dtype=np.uint8)
    cv2.imwrite(str(job_dir / "crop.png"), cv2.cvtColor(src_rgb, cv2.COLOR_RGB2BGR))
    ref_rgb = np.full((128, 160, 3), (120, 105, 75), dtype=np.uint8)
    cv2.imwrite(str(job_dir / "ref.png"), cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2BGR))

    # 1) Chroma-key + despill unit check on synthetic blue-screen subject
    bs = np.full((128, 160, 3), (10, 20, 235), dtype=np.uint8)
    bs[30:98, 40:120] = (155, 130, 85)
    despilled, matte = vfx_tools.extract_chroma_matte_and_despill(bs, key_color="blue")
    assert matte[64, 80] >= 250
    assert matte[5, 5] <= 10
    assert int(despilled[5, 5, 2]) <= int(max(despilled[5, 5, 0], despilled[5, 5, 1])) + 10

    # 2) End-to-end CLI render-atlas over _atlas_ipc using a mock parent executor
    plan_path = job_dir / "atlas_plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "source": "crop.png",
                "refs": ["ref.png"],
                "prompt": "Weathered olive-bronze armored hull on uniform blue background",
                "model": "flux2_dev",
                "key_color": "blue",
                "matte_output": "atlas_matte.png",
            }
        ),
        encoding="utf-8",
    )

    def _mock_executor(jdir: Path, req_data: dict, **_kwargs) -> dict:
        out_p = restyle_vfx.resolve_under_root(jdir, req_data["output"])
        matte_p = restyle_vfx.resolve_under_root(jdir, req_data["matte_output"])
        d_rgb, m_u8 = vfx_tools.extract_chroma_matte_and_despill(bs, key_color=req_data["key_color"])
        cv2.imwrite(str(out_p), cv2.cvtColor(d_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(matte_p), m_u8)
        return {"ok": True, "file": str(out_p), "matte_file": str(matte_p), "model": "flux2_dev", "size": [160, 128], "elapsed_sec": 0.1}

    stop_evt = threading.Event()
    handled: set[str] = set()

    def _parent_poller():
        while not stop_evt.is_set():
            restyle_vfx._poll_atlas_ipc_once(
                job_dir,
                ipc_dir,
                handled,
                comfy_url="http://127.0.0.1:8189",
                atlas_executor=_mock_executor,
            )
            time.sleep(0.05)

    t = threading.Thread(target=_parent_poller, daemon=True)
    t.start()
    try:
        env = dict(os.environ)
        env["VIDEEPO_ATLAS_IPC_DIR"] = str(ipc_dir)
        proc = subprocess.run(
            [sys.executable, str(restyle_vfx.VFX_TOOLS_SCRIPT), "render-atlas", str(plan_path), str(job_dir / "atlas.png")],
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        data = json.loads(proc.stdout)
        assert data["ok"] is True
        assert data["command"] == "render-atlas"
        assert data["model"] == "flux2_dev"
        assert (job_dir / "atlas.png").is_file()
        assert (job_dir / "atlas_matte.png").is_file()
        assert len(handled) == 1
    finally:
        stop_evt.set()
        t.join(timeout=2)

    # 3) Verify LTX-2.3 low-sigma VFX polish workflow graph builder
    from app import workflows
    pg = workflows.build_ltx23_vfx_polish_workflow(
        src_video_rel="vfx_padded.mp4",
        prompt_text="Photorealistic cinema polish",
        negative_prompt="blurry",
        output_prefix="videepo/test_polish",
        polish_w=960,
        polish_h=704,
        num_frames=49,
        fps=16.0,
    )
    assert pg["12"]["class_type"] == "VAEEncode"
    assert pg["17"]["inputs"]["sigmas"] == "0.42, 0.28, 0.14, 0.0"
    assert pg["42"]["class_type"] == "SaveVideo"


def test_local_flow_vfx_end_to_end_and_api(tmp_path: Path, monkeypatch):
    """Exercise 100% Local Flow-VFX engine (anchors + DIS optical flow + BT.709 verify) and zero-Astra API queuing."""
    import cv2
    import numpy as np
    from fastapi.testclient import TestClient
    from app import db, local_flow_vfx, restyle_vfx, vfx_tools
    from app.main import app

    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    db.init_db()

    job_dir = tmp_path / "local_vfx_job"
    job_dir.mkdir()
    src_mp4 = _make_bt709_fixture_mp4(job_dir / "source.mp4", frames=8, with_audio=False)

    # 1) Unit check on Phase 2 blackout detection + structure-aware anchor selection + hybrid motion
    decoded = job_dir / "unit_decoded"
    vfx_tools.extract(src_mp4, decoded)
    src_frames = [vfx_tools.read_pixels(decoded / f"{i:06d}.png", "RGB") for i in range(8)]
    anchors_idx = local_flow_vfx.select_key_state_indices(src_frames, max_keys=3, preferred_offset=0)
    assert anchors_idx[0] == 0
    assert anchors_idx[-1] == 7
    assert 2 <= len(anchors_idx) <= 3

    # Inject a simulated strobe blackout frame (dark face + bright emissive patch) at index 4
    frames_with_strobe = [fr.copy() for fr in src_frames]
    strobe_fr = np.zeros_like(src_frames[4])
    strobe_fr[40:55, 50:80] = (245, 140, 20)  # bright glowing eye
    frames_with_strobe[4] = strobe_fr
    bflags = local_flow_vfx.detect_blackout_frames(frames_with_strobe)
    assert bflags[4] is True
    assert bflags[0] is False and bflags[7] is False
    strobe_anchors = local_flow_vfx.select_key_state_indices(frames_with_strobe, max_keys=3, blackout_flags=bflags)
    assert 4 not in strobe_anchors

    # Verify intrinsic source relighting darkens blacked-out background while keeping glowing patch bright
    relit_lin = local_flow_vfx.apply_intrinsic_source_relighting(
        local_flow_vfx._bt709_to_linear(src_frames[0]),
        local_flow_vfx._bt709_to_linear(strobe_fr),
        local_flow_vfx._bt709_to_linear(src_frames[0]),
        is_blackout_frame=True,
    )
    relit_u8 = local_flow_vfx._linear_to_bt709_u8(relit_lin)
    assert float(relit_u8[10:25, 10:25].mean()) < 5.0
    assert float(relit_u8[45:52, 55:75].mean()) > 30.0

    fwd_flows, bwd_flows, fb_errors = local_flow_vfx.compute_bidirectional_flows(src_frames)
    assert len(fwd_flows) == 7 and len(bwd_flows) == 7 and len(fb_errors) == 7
    assert fwd_flows[0].shape == (120, 160, 2)
    assert bwd_flows[0].shape == (120, 160, 2)
    assert fb_errors[0].shape == (120, 160)

    # 2) Full run_local_flow_vfx_sync with a deterministic local mock FLUX.2 atlas executor
    calls: list[dict] = []

    def _mock_flux_anchor(jdir: Path, req_data: dict, **_kwargs) -> dict:
        calls.append(dict(req_data))
        src_p = restyle_vfx.resolve_under_root(jdir, req_data["source"])
        out_p = restyle_vfx.resolve_under_root(jdir, req_data["output"])
        img_rgb = vfx_tools.read_pixels(src_p, "RGB").astype(np.int16)
        # Apply a deterministic warm cinematic grade + metallic texture contrast
        styled = np.clip(
            np.stack([img_rgb[..., 0] + 22, img_rgb[..., 1] + 8, img_rgb[..., 2] - 16], axis=-1),
            0,
            255,
        ).astype(np.uint8)
        cv2.imwrite(str(out_p), cv2.cvtColor(styled, cv2.COLOR_RGB2BGR))
        return {"ok": True, "file": str(out_p), "model": req_data.get("model", "flux2_dev"), "size": [160, 120], "elapsed_sec": 0.02}

    staged_info = {
        "source_path": str(src_mp4),
        "staged_contract": {
            "brief": "Photorealistic cinematic metal and atmosphere restyle.",
            "input": {"frames": 8},
        },
    }
    res = local_flow_vfx.run_local_flow_vfx_sync(
        job_dir,
        staged_info,
        model_id="flux2_dev",
        max_keys=3,
        steps=16,
        reuse_active_keyframe=False,
        atlas_executor=_mock_flux_anchor,
    )
    assert res["ok"] is True
    assert Path(res["result_mp4"]).is_file()
    assert res["verification"]["ok"] is True
    assert res["verification"]["frames_compared"] == 8
    assert res["atlases_rendered"] == len(res["anchor_indices"])
    assert res["anchor_indices"][0] == 0 and res["anchor_indices"][-1] == 7
    # Second+ anchors must chain Anchor 0 (or its 2x2 material swatch board) as style reference for palette lock
    assert len(calls) >= 2
    assert any(("anchor_000000.png" in r or "anchor0_material_swatch.png" in r) for r in calls[1].get("refs", []))

    # Confirm propagated intermediate frame differs from raw source and matches warm stylized grade
    out_check = job_dir / "out_decoded"
    vfx_tools.extract(Path(res["result_mp4"]), out_check)
    mid_src = vfx_tools.read_pixels(decoded / "000003.png", "RGB").astype(np.float32)
    mid_out = vfx_tools.read_pixels(out_check / "000003.png", "RGB").astype(np.float32)
    assert float(np.mean(mid_out[..., 0] - mid_src[..., 0])) > 10.0

    # 3) API test: POST /jobs/local-vfx queues cleanly with ZERO Astra/Codex availability
    monkeypatch.setattr(
        restyle_vfx,
        "get_capabilities",
        lambda: {
            "local_worker_ready": True,
            "astra_vfx_ready": False,
            "codex_installed": False,
            "codex_logged_in": False,
        },
    )
    with TestClient(app) as client:
        pid = client.post("/api/v1/projects", json={"name": "Local Flow VFX API Test"}).json()["id"]
        cid = db.new_id("chk")
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO chunks (
                    id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                    start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                    source_keyframe_path, keyframe_frame_offset, continuity_mode
                ) VALUES (?, ?, 1, 1, 0, 1, 0.0, 0.5, 0.5, 8, 9, 9, NULL, 0, 'chain')
                """,
                (cid, pid),
            )

        async def _fake_enqueue(**kwargs):
            return {"id": db.new_id("job"), **kwargs}

        monkeypatch.setattr(app.state.job_manager, "enqueue_job", _fake_enqueue)
        qres = client.post(
            f"/api/v1/projects/{pid}/jobs/local-vfx",
            json={"chunk_ids": [cid], "model_id": "flux2_dev", "max_keys": 3},
        )
        assert qres.status_code == 200, qres.text
        qdata = qres.json()
        assert qdata["queued_count"] == 1
        assert qdata["jobs"][0]["job_type"] == "local_vfx"
        assert qdata["jobs"][0]["chunk_id"] == cid


def test_world_hierarchy_style_profiles_and_auto_scout(tmp_path: Path, monkeypatch):
    """Verify 4-category World & Cast hierarchy, multi-Target Style Profiles, and Milestone 2 Auto-Scout + Triage handoff."""
    import asyncio
    import json
    from PIL import Image, ImageDraw
    from fastapi.testclient import TestClient
    from app import characters_service, db, source_scout
    from app.main import app

    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    db.init_db()

    # Create 2 sharp textured synthetic keyframes + 1 pitch-black strobe frame
    def _make_textured_frame(path: Path, accent=(220, 120, 40)) -> Path:
        im = Image.new("RGB", (320, 240), (45, 55, 70))
        dr = ImageDraw.Draw(im)
        for x in range(0, 320, 16):
            dr.line([(x, 0), (x, 240)], fill=(70, 80, 95), width=2)
        dr.rectangle([60, 40, 220, 200], fill=accent, outline=(255, 255, 255), width=3)
        dr.ellipse([90, 70, 190, 170], fill=(30, 180, 230), outline=(10, 10, 10), width=3)
        im.save(path)
        return path

    kf1 = _make_textured_frame(tmp_path / "kf1.png", (210, 120, 40))
    kf2 = _make_textured_frame(tmp_path / "kf2.png", (180, 70, 190))
    dark_kf = tmp_path / "kf_dark.png"
    Image.new("RGB", (320, 240), (2, 2, 2)).save(dark_kf)

    # Verify OpenCV sharpness/blackout gate rejects pitch-black frame and passes sharp frame
    s_dark, ok_dark = source_scout.score_frame_sharpness_and_visibility(dark_kf)
    s_good, ok_good = source_scout.score_frame_sharpness_and_visibility(kf1)
    assert ok_dark is False and s_dark == 0.0
    assert ok_good is True and s_good > 4.0

    with TestClient(app) as client:
        pid = client.post("/api/v1/projects", json={"name": "World Bible & Auto-Scout Test"}).json()["id"]

        # 1) Create entries across all 4 top-level categories + explicit modes
        c_dino = client.post(
            f"/api/v1/projects/{pid}/characters",
            json={
                "name": "Raptorix",
                "entity_category": "character",
                "faction": "Vanguards",
                "initial_form_name": "Primary",
                "initial_form_type": "primary",
                "source_style_notes": "Stylized flat-shaded CGI, blue metallic cheeks, orange wedge optics",
            },
        ).json()
        f_robot = c_dino["form_id"]
        f_beast = client.post(
            f"/api/v1/characters/{c_dino['character_id']}/forms?project_id={pid}",
            json={"name": "Alternate (1)", "form_type": "alternate"},
        ).json()["id"]
        f_proto = client.post(
            f"/api/v1/characters/{c_dino['character_id']}/forms?project_id={pid}",
            json={"name": "Alternate (2)", "form_type": "variant"},
        ).json()["id"]
        c_ship = client.post(
            f"/api/v1/projects/{pid}/characters",
            json={"name": "Starcarrier", "entity_category": "ship", "initial_form_name": "Exterior", "initial_form_type": "primary"},
        ).json()
        c_base = client.post(
            f"/api/v1/projects/{pid}/characters",
            json={"name": "Starcarrier Bridge", "entity_category": "base", "initial_form_name": "Bridge", "initial_form_type": "primary"},
        ).json()
        c_prop = client.post(
            f"/api/v1/projects/{pid}/characters",
            json={"name": "Cryo Capsule", "entity_category": "prop", "initial_form_name": "Capsule", "initial_form_type": "accessory"},
        ).json()

        bible = client.get(f"/api/v1/projects/{pid}/characters").json()
        cats = {c["name"]: c["entity_category"] for c in bible["characters"]}
        assert cats["Raptorix"] == "character"
        assert cats["Starcarrier"] == "ship"
        assert cats["Starcarrier Bridge"] == "base"
        assert cats["Cryo Capsule"] == "prop"
        assert len(bible["style_profiles"]) >= 1
        default_sp_id = bible["active_style_profile_id"]

        # 2) Multi-Target Style Profiles isolate Target Bank per style while preserving Source Bank
        with open(kf1, "rb") as fh:
            up_def = client.post(
                f"/api/v1/character-forms/{f_robot}/media/upload",
                files={"file": ("hero1.png", fh, "image/png")},
                data={"bank": "target", "view_angle": "front", "style_profile_id": default_sp_id},
            )
            assert up_def.status_code == 200

        sp2_res = client.post(
            f"/api/v1/projects/{pid}/style-profiles",
            json={"name": "Cinema Heavy Metal", "prompt_prefix": "Ultra-detailed weathered cinema armor", "activate": True},
        )
        assert sp2_res.status_code == 200
        sp2_id = sp2_res.json()["style_profile"]["id"]
        # Under new style profile, Raptorix Primary has 0 target images yet (isolated cleanly!)
        bible_sp2 = sp2_res.json()["bible"]
        dino_sp2 = next(c for c in bible_sp2["characters"] if c["id"] == c_dino["character_id"])
        robot_sp2 = next(f for f in dino_sp2["forms"] if f["id"] == f_robot)
        assert len(robot_sp2["target_media"]) == 0
        assert robot_sp2["all_target_media_count"] == 1

        with open(kf2, "rb") as fh:
            up_sp2 = client.post(
                f"/api/v1/character-forms/{f_robot}/media/upload",
                files={"file": ("hero2.png", fh, "image/png")},
                data={"bank": "target", "view_angle": "front", "style_profile_id": sp2_id},
            )
            assert up_sp2.status_code == 200

        # Switching back to default style profile restores the original target sheet
        bible_back = client.post(f"/api/v1/projects/{pid}/style-profiles/{default_sp_id}/activate").json()
        assert bible_back["active_style_profile_id"] == default_sp_id
        dino_back = next(c for c in bible_back["characters"] if c["id"] == c_dino["character_id"])
        robot_back = next(f for f in dino_back["forms"] if f["id"] == f_robot)
        assert len(robot_back["target_media"]) == 1
        assert robot_back["target_media"][0]["id"] == up_def.json()["id"]

        # 3) Seed 2 chunks & run Milestone 2 Auto-Scout with deterministic mock Vision
        cid1, cid2 = db.new_id("chk"), db.new_id("chk")
        with db.db_conn() as conn:
            for cidx, (cid, kfp) in enumerate([(cid1, kf1), (cid2, kf2)], start=1):
                conn.execute(
                    """
                    INSERT INTO chunks (
                        id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                        start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                        source_keyframe_path, keyframe_frame_offset, continuity_mode
                    ) VALUES (?, ?, ?, 1, 0, 1, 0.0, 2.0, 2.0, 32, 33, 33, ?, 0, 'chain')
                    """,
                    (cid, pid, cidx, str(kfp)),
                )

        async def _mock_vision(frame_path: Path, _catalog, **_kw):
            if "chk_0001" in str(frame_path):
                return [
                    # High-confidence front shot -> auto-fill
                    {
                        "form_id": f_robot,
                        "label": "Raptorix (Primary)",
                        "entity_category": "character",
                        "view_angle": "front",
                        "bbox_2d": [180, 150, 720, 840],
                        "suitability_score": 8.8,
                        "confidence": 0.93,
                        "occluded": False,
                        "description": "Clean front view of Raptorix Primary",
                    },
                    # Uncertain look shot (0.68) -> route to Triage Inbox
                    {
                        "form_id": f_proto,
                        "label": "Raptorix (Alternate (2)?)",
                        "entity_category": "character",
                        "view_angle": "back",
                        "bbox_2d": [50, 50, 350, 450],
                        "suitability_score": 7.5,
                        "confidence": 0.68,
                        "occluded": False,
                        "description": "Possibly Alternate (2) seen from behind",
                    },
                ]
            return [
                # High-confidence side shot -> auto-fill + triggers Source Sheet auto-stitch (>=2 angles)
                {
                    "form_id": f_robot,
                    "label": "Raptorix (Primary)",
                    "entity_category": "character",
                    "view_angle": "side",
                    "bbox_2d": [180, 150, 720, 840],
                    "suitability_score": 9.0,
                    "confidence": 0.91,
                    "occluded": False,
                    "description": "Clean side profile of Raptorix Primary",
                },
                # Unknown entity -> route to Triage Inbox
                {
                    "form_id": None,
                    "label": "Unknown Metallic Spider",
                    "entity_category": "character",
                    "view_angle": "three_quarter",
                    "bbox_2d": [600, 500, 950, 920],
                    "suitability_score": 8.0,
                    "confidence": 0.40,
                    "occluded": False,
                    "description": "Unregistered spider mech",
                },
            ]

        scout_res = asyncio.run(
            source_scout.run_source_scout_for_project(
                pid,
                frames_per_chunk=1,
                auto_fill_threshold=0.85,
                triage_min_threshold=0.45,
                auto_stitch_source_sheets=True,
                vision_caller=_mock_vision,
            )
        )
        assert scout_res["chunks_scanned"] == 2
        assert scout_res["auto_filled"] == 2
        assert scout_res["triaged"] == 2
        assert f_robot in scout_res["stitched_form_ids"]

        # Verify Source Coverage updated (front + side covered, plus auto-stitched Source Sheet is Primary!)
        bible_after = client.get(f"/api/v1/projects/{pid}/characters").json()
        dino_after = next(c for c in bible_after["characters"] if c["id"] == c_dino["character_id"])
        robot_after = next(f for f in dino_after["forms"] if f["id"] == f_robot)
        assert "front" in robot_after["source_coverage"]["covered_angles"]
        assert "side" in robot_after["source_coverage"]["covered_angles"]
        assert robot_after["primary_source_media"]["is_sheet"] is True
        assert bible_after["unreviewed_sightings_count"] == 2

        # Confirm triaged Alternate (2) 'back' sighting preserves suggested_angle='back' in Source Bank
        with db.db_conn() as conn:
            s_proto = dict(
                conn.execute(
                    "SELECT * FROM character_sightings WHERE project_id = ? AND predicted_form_id = ?",
                    (pid, f_proto),
                ).fetchone()
            )
        assert s_proto["suggested_angle"] == "back"
        res_conf = client.post(
            f"/api/v1/projects/{pid}/sightings/resolve",
            json={"sighting_ids": [s_proto["id"]], "action": "confirm", "add_to_source_bank": True},
        )
        assert res_conf.status_code == 200
        dino_final = next(c for c in res_conf.json()["bible"]["characters"] if c["id"] == c_dino["character_id"])
        proto_final = next(f for f in dino_final["forms"] if f["id"] == f_proto)
        assert "back" in proto_final["source_coverage"]["covered_angles"]

        # 4) Verify _run_scout_shots_job executes cleanly through JobManager (validates cancel_check wiring!)
        async def _noop_prep(*_a, **_kw):
            return None

        monkeypatch.setattr(app.state.job_manager, "_prepare_gpu_for_vision", _noop_prep)
        monkeypatch.setattr(source_scout, "scout_frame_with_vision", _mock_vision)
        scout_job_id = db.new_id("job")
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO jobs (id, project_id, job_type, status, stage_label, payload_json, created_at)
                VALUES (?, ?, 'scout_shots', 'running', 'Running', '{}', ?)
                """,
                (scout_job_id, pid, db.utc_now()),
            )
        asyncio.run(
            app.state.job_manager._run_scout_shots_job(
                {
                    "id": scout_job_id,
                    "project_id": pid,
                    "payload_json": json.dumps({"frames_per_chunk": 1, "max_chunks": 2}),
                }
            )
        )

        # 5) Verify POST /characters/scout-shots API queues cleanly
        async def _fake_enqueue(**kwargs):
            return {"id": db.new_id("job"), **kwargs}

        monkeypatch.setattr(app.state.job_manager, "enqueue_job", _fake_enqueue)
        q_scout = client.post(
            f"/api/v1/projects/{pid}/characters/scout-shots",
            json={"form_ids": [f_robot, f_beast], "auto_fill_threshold": 0.85},
        )
        assert q_scout.status_code == 200, q_scout.text
        assert q_scout.json()["job"]["job_type"] == "scout_shots"


def test_studio_closeup_prompt_is_macro_zoom_only():
    """Verify closeup Stage 2 prompt does not inject full-body silhouette/posture/limb instructions."""
    from app import workflows

    p = workflows.build_studio_view_prompt(
        character_name="Scrapper",
        form_name="Alternate (1)",
        form_type="creature",
        view_angle="closeup",
        target_description="Large brown rodent with mechanical joints.",
        style_bible="Photorealistic cinema.",
    )
    low = p.lower()
    assert "zoom the camera tightly" in low
    assert "fill 75% of the frame" in low
    assert "head to tail" not in low
    assert "preserve the exact source animal silhouette" not in low
    assert "knees, ankles" not in low

    # Verify Sheet Studio FLUX.2 workflow preserves non-square source/sheet aspect ratio (no horizontal squish)
    wf_studio = workflows.build_flux2_edit_workflow(
        src_image_rel="wide_sheet.png",
        prompt_text="Front view",
        output_prefix="out",
        width=1024,
        height=1024,
        preserve_src_aspect=True,
    )
    assert wf_studio["5"]["class_type"] == "ImageScaleToTotalPixels"
    wf_kf = workflows.build_flux2_edit_workflow(
        src_image_rel="chunk.png",
        prompt_text="Keyframe",
        output_prefix="out",
        width=960,
        height=720,
    )
    assert wf_kf["5"]["class_type"] == "ImageScale"


def test_unified_frontier_vault_settings_guardrails_and_nano_banana_flows(tmp_path: Path, monkeypatch):
    """
    End-to-end verification of:
    1) DPAPI encrypted secret vault (zero plaintext in vault file or SQLite DB)
    2) GET/PATCH /api/v1/system/settings + progressive /api/v1/system/health enablement + strict_local_only lock
    3) Automation & monthly soft-cap credit guardrails
    4) Nano Banana Sheet Studio Hero + Swimlane 3 Keyframe Rescue + Style DNA Distillation
    """
    import asyncio
    import io
    import json
    from PIL import Image
    from app import frontier
    from app.frontier import google_provider, vault

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    db.init_db()

    fake_gem_key = "AIzaSyFakeUltraCreditKey9876"

    # Mock Nano Banana image generator & Gemini Director JSON so tests never make external network calls
    async def _mock_nano_banana(
        api_key: str,
        prompt: str,
        output_path: Path,
        source_image_path=None,
        extra_ref_paths=None,
        model_id: str = "auto",
        width: int = 1024,
        height: int = 1024,
        exact_resize: bool = False,
        timeout_sec: float = 180.0,
    ):
        assert api_key == fake_gem_key
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out_w, out_h = (width, height) if exact_resize else (1024, 1024)
        im = Image.new("RGB", (out_w, out_h), (42, 120, 165))
        im.save(output_path, format="PNG")
        return {
            "output_path": str(output_path),
            "model_used": "gemini-nano-banana-3",
            "width": out_w,
            "height": out_h,
            "notes": "Mock Nano Banana hero render",
            "est_cost_usd": 0.04,
        }

    async def _mock_gemini_director(
        api_key: str,
        prompt: str,
        schema: dict,
        image_paths,
        model_id: str = "auto",
        video_path=None,
        timeout_sec: float = 180.0,
    ):
        assert api_key == fake_gem_key
        return (
            {
                "style_summary": "Photorealistic cinematic VFX surface aesthetic.",
                "positive_prompt_prefix": "Photorealistic live-action 35mm cinema render with weathered matte composite shell plating and recessed titanium limb hinges.",
                "negative_prompt": "low poly, cartoon, flat shading, toy plastic",
            },
            "gemini-2.5-pro",
        )

    monkeypatch.setattr(google_provider, "generate_nano_banana_image", _mock_nano_banana)
    monkeypatch.setattr(google_provider, "run_gemini_vision_json", _mock_gemini_director)

    with TestClient(app) as client:
        # 1) Save Gemini API key via Settings endpoint & verify zero-plaintext encryption
        r_set = client.patch(
            "/api/v1/system/settings",
            json={
                "google": {"mode": "api_key", "image_model": "auto", "director_model": "gemini-2.5-pro"},
                "routing": {"image_edit": "google", "vision_director": "google"},
                "guardrails": {"allow_api_in_automation": False, "monthly_soft_cap_usd": 0.10, "enforce_hard_stop_at_cap": True},
                "secrets": {"gemini_api_key": fake_gem_key},
            },
        )
        assert r_set.status_code == 200, r_set.text
        sdata = r_set.json()
        assert fake_gem_key not in r_set.text
        assert sdata["frontier"]["secrets"]["gemini_api_key"]["configured"] is True
        assert sdata["frontier"]["secrets"]["gemini_api_key"]["masked_hint"] == "••••9876"
        assert sdata["frontier_health"]["capabilities"]["image_edit"]["available"] is True
        assert sdata["frontier_health"]["capabilities"]["image_edit"]["provider"] == "google"

        vault_raw = vault.get_vault_file().read_text(encoding="utf-8")
        assert fake_gem_key not in vault_raw
        db_raw = (tmp_path / "data" / "videepo.db").read_bytes()
        assert fake_gem_key.encode("utf-8") not in db_raw

        # Verify /system/health exposes `frontier` block
        h_resp = client.get("/api/v1/system/health")
        assert h_resp.status_code == 200
        assert h_resp.json()["frontier"]["capabilities"]["image_edit"]["available"] is True

        # 2) Verify automation guardrail blocks automated Dojo/Retry API calls when allow_api_in_automation=False
        try:
            asyncio.run(
                frontier.run_frontier_vision_director(
                    prompt="Automated dojo test",
                    schema={"type": "object"},
                    image_paths=[],
                    is_automation=True,
                )
            )
            raise AssertionError("Expected FrontierBudgetExceededError for automated API call")
        except frontier.FrontierBudgetExceededError:
            pass

        # 3) Create project + character + source image, then run Sheet Studio Hero & Keyframe Rescue on Nano Banana
        proj = client.post("/api/v1/projects", json={"name": "Frontier Harness Test", "width": 640, "height": 360}).json()
        pid = proj["id"]
        c_res = client.post(
            f"/api/v1/projects/{pid}/characters",
            json={"name": "Ironhorn", "initial_form_name": "Alternate (1)", "initial_form_type": "creature"},
        ).json()
        fid = c_res["form_id"]

        src_png = tmp_path / "ironhorn_src.png"
        Image.new("RGB", (512, 512), (110, 95, 80)).save(src_png)

        studio_job_id = db.new_id("job")
        with db.db_conn() as conn:
            conn.execute(
                "INSERT INTO jobs (id, project_id, job_type, status, stage_label, payload_json, created_at) VALUES (?, ?, 'sheet_studio', 'running', 'Running', '{}', ?)",
                (studio_job_id, pid, db.utc_now()),
            )
        asyncio.run(
            app.state.job_manager._run_sheet_studio_job(
                {
                    "id": studio_job_id,
                    "project_id": pid,
                    "payload_json": json.dumps(
                        {
                            "form_id": fid,
                            "source_path": str(src_png),
                            "view_angle": "three_quarter",
                            "prompt": "Photorealistic cinematic VFX biomechanical rhinoceros.",
                            "model_id": "frontier_nano_banana",
                        }
                    ),
                }
            )
        )

        bible = client.get(f"/api/v1/projects/{pid}/characters").json()
        ironhorn_form = bible["characters"][0]["forms"][0]
        assert len(ironhorn_form["target_media"]) == 1
        assert ironhorn_form["target_media"][0]["origin"] == "studio_frontier"
        assert ironhorn_form["target_media"][0]["origin_model"] == "gemini-nano-banana-3"

        # Distill Style DNA from that Target Hero
        dist_res = client.post(
            f"/api/v1/projects/{pid}/frontier/distill-style",
            json={"form_ids": [fid], "profile_name": "Nano Banana Studio DNA", "activate": True},
        )
        assert dist_res.status_code == 200, dist_res.text
        assert dist_res.json()["style_profile"]["name"] == "Nano Banana Studio DNA"

        # Swimlane 3 Keyframe Rescue via Nano Banana ($0.04 + $0.02 + $0.04 = $0.10 == soft cap!)
        chk_id = db.new_id("chk")
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO chunks (
                    id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                    start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                    source_keyframe_path, keyframe_frame_offset, continuity_mode
                ) VALUES (?, ?, 1, 1, 0, 1, 0.0, 2.0, 2.0, 32, 33, 33, ?, 0, 'chain')
                """,
                (chk_id, pid, str(src_png)),
            )
        kf_job_id = db.new_id("job")
        with db.db_conn() as conn:
            conn.execute(
                "INSERT INTO jobs (id, project_id, job_type, status, stage_label, payload_json, created_at) VALUES (?, ?, 'keyframe', 'running', 'Running', '{}', ?)",
                (kf_job_id, pid, db.utc_now()),
            )
        asyncio.run(
            app.state.job_manager._run_keyframe_job(
                {
                    "id": kf_job_id,
                    "project_id": pid,
                    "chunk_id": chk_id,
                    "model_id": "frontier_nano_banana",
                    "payload_json": json.dumps({"model_id": "frontier_nano_banana", "ignore_direct_override": True}),
                }
            )
        )
        chunks_list = client.get(f"/api/v1/projects/{pid}/chunks").json()
        assert len(chunks_list[0]["keyframe_takes"]) == 1
        kf_take = chunks_list[0]["keyframe_takes"][0]
        assert kf_take["source_type"] == "frontier"
        assert kf_take["model_id"] == "gemini-nano-banana-3"
        with Image.open(kf_take["file_path"]) as kf_im:
            assert kf_im.size == (proj["width"], proj["height"])

        # 4) Verify monthly soft-cap ($0.10 reached: 0.04 + 0.02 + 0.04 = 0.10) stops a 4th API call!
        usage = client.get("/api/v1/system/frontier/usage").json()
        assert usage["api_calls"] == 3
        assert abs(usage["month_est_usd"] - 0.10) < 1e-4
        assert usage["cap_reached"] is True

        try:
            asyncio.run(
                frontier.run_frontier_image_edit(
                    prompt="Should hit monthly soft cap",
                    output_path=tmp_path / "blocked.png",
                    source_image_path=src_png,
                )
            )
            raise AssertionError("Expected monthly soft-cap FrontierBudgetExceededError")
        except frontier.FrontierBudgetExceededError:
            pass

        # 5) Strict Local-Only Mode disables all Frontier capabilities cleanly
        r_lock = client.patch("/api/v1/system/settings", json={"strict_local_only": True})
        assert r_lock.status_code == 200
        assert r_lock.json()["frontier_health"]["enabled"] is False
        assert r_lock.json()["frontier_health"]["strict_local_only"] is True

        # 6) Verify feathered pixel-lock compositing keeps outside pixels 100% identical to base
        base_img_p = tmp_path / "base_body.png"
        gen_img_p = tmp_path / "gen_head.png"
        Image.new("RGB", (200, 200), (20, 40, 60)).save(base_img_p)
        Image.new("RGB", (200, 200), (220, 180, 30)).save(gen_img_p)
        app.state.job_manager._apply_feathered_pixel_lock(base_img_p, gen_img_p, [250, 50, 750, 350])
        with Image.open(gen_img_p) as blended:
            # Corner pixel far outside [250..750, 50..350] stays 100% original base color
            assert blended.getpixel((10, 180)) == (20, 40, 60)
            # Center pixel inside head box takes generated color
            assert blended.getpixel((100, 40)) == (220, 180, 30)


def _make_patterned_clip(
    dst: Path,
    *,
    kind: str,
    width: int = 320,
    height: int = 240,
    frames: int = 17,
    fps: float = 16.0,
) -> Path:
    """Build deterministic textured clips (intro shot, cold open, action shot, or scrolling end credits) with audio."""
    import cv2
    import numpy as np

    rgb_frames = []
    for t in range(frames):
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        if kind == "intro_hero":
            # Distinct geometric starship + planetary horizon so LAB+Sobel signature matches at >0.92
            canvas[:, :] = (25, 45, 120)
            cv2.circle(canvas, (80 + t * 3, 90), 38, (230, 185, 45), -1)
            cv2.rectangle(canvas, (30, 165), (290, 220), (80, 140, 70), -1)
            cv2.line(canvas, (10, 40), (300, 120), (255, 255, 255), 3)
        elif kind == "cold_open":
            canvas[:, :] = (130, 75, 35)
            cv2.rectangle(canvas, (40 + t * 2, 50), (140 + t * 2, 190), (45, 200, 195), -1)
        elif kind == "scrolling_credits":
            # Pitch-dark background (>80% black) with bright white credit lines scrolling steadily upward!
            canvas[:, :] = (8, 8, 10)
            for row_idx, txt in enumerate(("EXECUTIVE PRODUCER", "DIRECTED BY", "PRODUCTION STUDIO", "VOICE CAST")):
                y_pos = int((height - 10 + row_idx * 42 - t * 4) % (height + 40)) - 10
                cv2.putText(canvas, txt, (32, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 245), 1, cv2.LINE_AA)
        else:
            canvas[:, :] = (55, 95, 65)
            cv2.circle(canvas, (160, 120), 45, (200, 90, 60), -1)
        rgb_frames.append(canvas)

    raw_mp4 = dst.with_suffix(".silent.mp4")
    media.write_frames_mp4(rgb_frames, raw_mp4, fps=fps, crf=18)
    ffmpeg = media.find_ffmpeg()
    dur = frames / fps
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(raw_mp4),
        "-f", "lavfi", "-i", f"sine=frequency=330:duration={dur:.3f}",
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    raw_mp4.unlink(missing_ok=True)
    return dst


def test_v2_milestone_a_concurrent_series_pool_master_intro_and_credits_passthrough(tmp_path: Path, monkeypatch):
    """
    Milestone A End-to-End Verification:
      1) Drop-in Episode 1 & Episode 2 infer `Chrono Vanguard`, `S01E01` / `S01E02`, bind to a concurrent Series Pool, and inherit Active Cast.
      2) End Credits detector flags scrolling dark-slate credits as `passthrough_credits`, excludes them from GPU queues ($0 spend), and splices them in Episode Merge.
      3) Cross-Episode Intro Matcher discovers full-scene parent cuts located in Episode 2 when scanning Episode 1's intro.
      4) Publishing Episode 1's Season Master Intro automatically locates and splices it into Episode 2 after a cold open!
    """
    import asyncio
    import json
    from PIL import Image

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    db.init_db()

    intro_clip_ep1 = _make_patterned_clip(tmp_path / "ep1_intro.mp4", kind="intro_hero")
    body_clip_ep1 = _make_patterned_clip(tmp_path / "ep1_body.mp4", kind="body")
    credits_clip_ep1 = _make_patterned_clip(tmp_path / "ep1_credits.mp4", kind="scrolling_credits")

    cold_open_ep2 = _make_patterned_clip(tmp_path / "ep2_cold.mp4", kind="cold_open")
    intro_clip_ep2 = _make_patterned_clip(tmp_path / "ep2_intro.mp4", kind="intro_hero")
    parent_full_ep2 = _make_patterned_clip(tmp_path / "ep2_parent_full.mp4", kind="intro_hero", frames=25)
    credits_clip_ep2 = _make_patterned_clip(tmp_path / "ep2_credits.mp4", kind="scrolling_credits")

    kf_png = tmp_path / "dummy_kf.png"
    Image.new("RGB", (320, 240), (30, 60, 120)).save(kf_png)

    with TestClient(app) as client:
        # 1) Create Ep 1 + seed Swiftrunner into Chrono Vanguard cast
        ep1 = client.post(
            "/api/v1/projects",
            json={"name": "Chrono Vanguard S01E01 - Chrono Vanguard Part 1", "width": 320, "height": 240},
        ).json()
        assert ep1["series_name"] == "Chrono Vanguard"
        assert ep1["episode_code"] == "S01E01"
        assert ep1["season_num"] == 1 and ep1["episode_num"] == 1

        ch_created = client.post(
            f"/api/v1/projects/{ep1['id']}/characters",
            json={"name": "Swiftrunner", "initial_form_name": "Alternate (1)", "initial_form_type": "creature"},
        ).json()
        swiftrunner_fid = ch_created["form_id"]

        # Seed Ep 1 chunks: #0 intro (rendered), #1 body (rendered), #2 scrolling credits (unrendered!)
        ep1_c0, ep1_c1, ep1_c2 = db.new_id("chk"), db.new_id("chk"), db.new_id("chk")
        with db.db_conn() as conn:
            for idx_c, (cid, clip_p, s_sec) in enumerate(
                [(ep1_c0, intro_clip_ep1, 0.0), (ep1_c1, body_clip_ep1, 20.0), (ep1_c2, credits_clip_ep1, 95.0)]
            ):
                conn.execute(
                    """
                    INSERT INTO chunks (
                        id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                        start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                        source_clip_av_path, source_clip_raw_path, source_keyframe_path, keyframe_frame_offset, continuity_mode
                    ) VALUES (?, ?, ?, ?, 0, 1, ?, ?, 1.0625, 17, 17, 17, ?, ?, ?, 0, 'chain')
                    """,
                    (cid, ep1["id"], idx_c, idx_c, s_sec, s_sec + 1.0625, str(clip_p), str(clip_p), str(kf_png)),
                )
            # Mark Ep 1 #0 and #1 rendered
            for cid, clip_p in ((ep1_c0, intro_clip_ep1), (ep1_c1, body_clip_ep1)):
                conn.execute(
                    """
                    INSERT INTO video_takes (
                        id, chunk_id, version, model_id, file_path, prompt_used, neg_prompt_used,
                        params_json, is_favorite, is_active, created_at
                    ) VALUES (?, ?, 1, 'ltx23', ?, 'test', '', '{}', 1, 1, ?)
                    """,
                    (db.new_id("vdt"), cid, str(clip_p), db.utc_now()),
                )

        # Run Intake Pass on Ep 1 -> must detect chunk #2 as `passthrough_credits`!
        in1 = client.post(f"/api/v1/projects/{ep1['id']}/intake/analyze", json={}).json()
        assert ep1_c2 in in1["credits"]["detected_chunk_ids"]

        # Queueing `all_unrendered` videos on Ep 1 must queue ZERO jobs because #0 & #1 are rendered and #2 is `passthrough_credits`!
        q_vid = client.post(f"/api/v1/projects/{ep1['id']}/jobs/videos", json={"mode": "all_unrendered"}).json()
        assert q_vid["queued_count"] == 0

        # Merging Ep 1 (`all_rendered`) must include all 3 chunks (#0, #1, AND #2 passthrough credits!)
        m_job_id = db.new_id("job")
        with db.db_conn() as conn:
            conn.execute(
                "INSERT INTO jobs (id, project_id, job_type, status, stage_label, payload_json, created_at) VALUES (?, ?, 'merge', 'running', 'Merging', ?, ?)",
                (m_job_id, ep1["id"], json.dumps({"name": "Ep1 Full Cut"}), db.utc_now()),
            )
        asyncio.run(
            app.state.job_manager._run_merge_job(
                {"id": m_job_id, "project_id": ep1["id"], "payload_json": json.dumps({"name": "Ep1 Full Cut"})}
            )
        )
        ep1_merges = client.get(f"/api/v1/projects/{ep1['id']}/merges").json()
        assert len(ep1_merges) == 1
        assert ep1_merges[0]["chunk_indices"] == [0, 1, 2]
        assert Path(ep1_merges[0]["rendered_path"]).is_file()

        # Publish Ep 1 chunk #0 as Season 1 Master Intro
        pub_res = client.post(
            f"/api/v1/projects/{ep1['id']}/intro/publish-master",
            json={"chunk_ids": [ep1_c0], "season_num": 1},
        )
        assert pub_res.status_code == 200, pub_res.text
        master_intro_id = pub_res.json()["master_intro"]["id"]

        # 2) Drop in Episode 2 (`Chrono.Vanguard.1x02.Part.2`) -> auto-infers Chrono Vanguard S01E02 & inherits Swiftrunner cast!
        ep2 = client.post(
            "/api/v1/projects",
            json={"name": "Chrono.Vanguard.1x02.Chrono.Vanguard.Part.2", "width": 320, "height": 240},
        ).json()
        assert ep2["series_name"] == "Chrono Vanguard"
        assert ep2["episode_code"] == "S01E02"
        ep2_bible = client.get(f"/api/v1/projects/{ep2['id']}/characters").json()
        assert swiftrunner_fid in ep2_bible["active_cast_form_ids"]

        ep2_c0, ep2_c1, ep2_c2, ep2_c3 = db.new_id("chk"), db.new_id("chk"), db.new_id("chk"), db.new_id("chk")
        with db.db_conn() as conn:
            for idx_c, (cid, clip_p, fcnt, s_sec) in enumerate(
                [
                    (ep2_c0, cold_open_ep2, 17, 0.0),
                    (ep2_c1, intro_clip_ep2, 17, 15.0),
                    (ep2_c2, parent_full_ep2, 25, 45.0),
                    (ep2_c3, credits_clip_ep2, 17, 110.0),
                ]
            ):
                conn.execute(
                    """
                    INSERT INTO chunks (
                        id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                        start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                        source_clip_av_path, source_clip_raw_path, source_keyframe_path, keyframe_frame_offset, continuity_mode
                    ) VALUES (?, ?, ?, ?, 0, 1, ?, ?, 1.0625, ?, ?, ?, ?, ?, ?, 0, 'chain')
                    """,
                    (cid, ep2["id"], idx_c, idx_c, s_sec, s_sec + 1.0625, fcnt, fcnt, fcnt, str(clip_p), str(clip_p), str(kf_png)),
                )

        # Verify Cross-Episode Intro Matcher: scanning Ep 1's intro automatically finds the full-scene parent cut in Ep 2!
        cross_scan = client.post(
            f"/api/v1/projects/{ep1['id']}/intro-matcher/scan",
            json={"chunk_ids": [ep1_c0], "include_series_pool": True},
        ).json()
        assert ep2["id"] in cross_scan["searched_project_ids"]
        best_m = cross_scan["matches"][0]["best_match"]
        assert best_m is not None and best_m["parent_project_id"] == ep2["id"]

        # Run Intake Pass on Ep 2 -> must splice Season 1 Master Intro onto ep2_c1 (after cold open ep2_c0!) AND mark ep2_c3 as passthrough_credits!
        in2 = client.post(f"/api/v1/projects/{ep2['id']}/intake/analyze", json={}).json()
        assert in2["series_pool"]["linked_episode_count"] == 2
        assert ep2_c3 in in2["credits"]["detected_chunk_ids"]
        assert in2["master_intro"]["matched"] is True
        assert ep2_c1 in in2["master_intro"]["matched_chunk_ids"]
        assert ep2_c0 not in in2["master_intro"]["matched_chunk_ids"]

        ep2_chunks = {c["id"]: c for c in client.get(f"/api/v1/projects/{ep2['id']}/chunks").json()}
        assert ep2_chunks[ep2_c1]["processing_policy"] == "reuse_master_intro"
        assert ep2_chunks[ep2_c1]["master_intro_id"] == master_intro_id
        assert len(ep2_chunks[ep2_c1]["video_takes"]) == 1
        assert ep2_chunks[ep2_c1]["video_takes"][0]["model_id"] == "master_intro_splice"
        assert ep2_chunks[ep2_c3]["processing_policy"] == "passthrough_credits"


def test_v2_milestones_b_and_c_director_inbox_recursive_cast_and_flywheel(tmp_path: Path, monkeypatch):
    """
    Milestones B & C End-to-End Verification:
      1) 3-Pass Recursive Cast Discovery identifies recurring unknown winged-creature crops across Ep 1 + Ep 2 as canon `Skydrake — Alternate (1)`, creates character/form, stitches multi-episode Source Sheet, and posts an FYI card in Director Inbox.
      2) Tier-1 -> Tier-3 shot escalation posts a jargon-free plain-English Decision Card and executes 1-click resolution.
      3) Self-Improvement Flywheel banks `(Source -> Target)` pairs and validates via the 2-trial Micro-Dojo gate.
    """
    from PIL import Image
    from app import recursive_cast

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    monkeypatch.setattr(config, "VIDEEPO_OFFLINE", True)
    monkeypatch.setitem(
        recursive_cast.OFFLINE_CANON_TRAITS,
        "chrono vanguard",
        [
            {
                "tokens": ("skydrake", "winged scout", "crimson falcon", "red winged reptile", "red flying dinosaur"),
                "character": "Skydrake",
                "alternate_form": "Alternate (1)",
                "primary_form": "Primary",
                "faction": "Marauder",
                "category": "character",
            }
        ],
    )
    db.init_db()

    clip_good = _make_patterned_clip(tmp_path / "good_shot.mp4", kind="intro_hero")
    # Collapsed pitch-black rendered clip vs bright source clip -> triggers Tier-1 dark_collapse failure!
    import numpy as np
    dark_mp4 = tmp_path / "dark_failed.mp4"
    media.write_frames_mp4([np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(17)], dark_mp4, fps=16.0)

    crop_img = tmp_path / "skydrake_crop.png"
    im_c = Image.new("RGB", (256, 256), (185, 35, 30))
    # Draw crisp high-contrast edges so sharpness gate passes
    from PIL import ImageDraw
    dr = ImageDraw.Draw(im_c)
    dr.rectangle([40, 40, 210, 210], outline=(250, 220, 60), width=6)
    dr.line([40, 40, 210, 210], fill=(255, 255, 255), width=4)
    im_c.save(crop_img)

    with TestClient(app) as client:
        p1 = client.post("/api/v1/projects", json={"name": "Chrono Vanguard S01E01", "width": 320, "height": 240}).json()
        p2 = client.post("/api/v1/projects", json={"name": "Chrono Vanguard S01E02", "width": 320, "height": 240}).json()

        c1, c2 = db.new_id("chk"), db.new_id("chk")
        with db.db_conn() as conn:
            for pid_i, cid_i in ((p1["id"], c1), (p2["id"], c2)):
                conn.execute(
                    """
                    INSERT INTO chunks (
                        id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                        start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                        source_clip_av_path, source_clip_raw_path, source_keyframe_path, keyframe_frame_offset, continuity_mode
                    ) VALUES (?, ?, 0, 0, 0, 1, 0.0, 1.0, 1.0, 17, 17, 17, ?, ?, ?, 0, 'chain')
                    """,
                    (cid_i, pid_i, str(clip_good), str(clip_good), str(crop_img)),
                )
            # Seed 2 recurring unknown sightings (1 in Ep 1, 1 in Ep 2) of a red winged creature
            for idx_s, (pid_i, cid_i, ang) in enumerate([(p1["id"], c1, "three_quarter"), (p2["id"], c2, "side")]):
                conn.execute(
                    """
                    INSERT INTO character_sightings (
                        id, project_id, chunk_id, chunk_index, crop_path, full_frame_path, bbox_json,
                        confidence, label, description, suggested_angle, quality_score, triage_status, created_at
                    ) VALUES (?, ?, ?, 0, ?, ?, '[100,100,600,700]', 0.65, 'Red Flying Dinosaur', 'Red winged falcon creature flying through canyon', ?, 8.6, 'unreviewed', ?)
                    """,
                    (db.new_id("sgt"), pid_i, cid_i, str(crop_img), str(crop_img), ang, db.utc_now()),
                )

        # 1) Run 3-Pass Recursive Cast Convergence across Ep 1 + Ep 2
        conv_resp = client.post(
            f"/api/v1/projects/{p2['id']}/characters/recursive-converge",
            json={"include_series_pool": True, "min_cluster_size": 2, "auto_generate_sheets": False},
        )
        assert conv_resp.status_code == 200, conv_resp.text
        conv = conv_resp.json()
        assert conv["auto_matched_sightings"] == 2
        assert len(conv["auto_created_forms"]) == 1
        assert conv["auto_created_forms"][0]["character_name"] == "Skydrake"
        t_fid = conv["auto_created_forms"][0]["form_id"]

        # Verify Skydrake is now in Active Cast of BOTH Episode 1 and Episode 2!
        assert t_fid in client.get(f"/api/v1/projects/{p1['id']}/characters").json()["active_cast_form_ids"]
        assert t_fid in client.get(f"/api/v1/projects/{p2['id']}/characters").json()["active_cast_form_ids"]

        # 2) Seed 2 failed dark takes on c1 so Tier-1 retry is exhausted and Tier-3 Director Inbox card is created
        with db.db_conn() as conn:
            for ver in (1, 2):
                conn.execute(
                    """
                    INSERT INTO video_takes (
                        id, chunk_id, version, model_id, file_path, prompt_used, neg_prompt_used,
                        params_json, is_favorite, is_active, created_at
                    ) VALUES (?, ?, ?, 'ltx23', ?, 'test', '', '{}', 0, ?, ?)
                    """,
                    (db.new_id("vdt"), c1, ver, str(dark_mp4), 1 if ver == 2 else 0, db.utc_now()),
                )

        esc = client.post(
            f"/api/v1/projects/{p1['id']}/escalation/check-shot",
            json={"chunk_id": c1, "allow_frontier_rescue": False, "qa_threshold": 7.2},
        ).json()
        assert esc["tier"] == 3
        card = esc["inbox_card"]
        assert card is not None
        assert card["severity"] == "action_needed"
        for jargon in ("CFG", "ReferenceLatent", "vace_strength", "sigma"):
            assert jargon not in card["what_needed"]

        # Resolve card via 1-click `accept_best_take`
        res_card = client.post(
            f"/api/v1/director-inbox/{card['id']}/resolve",
            json={"option_id": "accept_best_take"},
        ).json()
        assert res_card["item"]["status"] == "resolved"

        # 3) Verify Self-Improvement Pair Banking & 2-Trial Micro-Dojo Gate on clean clip c2
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO keyframe_takes (
                    id, chunk_id, version, model_id, file_path, prompt_used, neg_prompt_used,
                    params_json, sheet_ids_json, source_type, is_favorite, is_active, created_at
                ) VALUES (?, ?, 1, 'gemini-nano-banana-3', ?, 'VFX hero', '', '{}', '[]', 'frontier', 1, 1, ?)
                """,
                (db.new_id("kft"), c2, str(crop_img), db.utc_now()),
            )
            conn.execute(
                """
                INSERT INTO video_takes (
                    id, chunk_id, version, model_id, file_path, prompt_used, neg_prompt_used,
                    params_json, is_favorite, is_active, created_at
                ) VALUES (?, ?, 1, 'ltx23', ?, 'VFX clip', '', '{}', 1, 1, ?)
                """,
                (db.new_id("vdt"), c2, str(clip_good), db.utc_now()),
            )

        fw = client.get(f"/api/v1/projects/{p2['id']}/self-improvement/status").json()
        assert fw["keyframe_pairs"] >= 1

        gate = client.post(
            f"/api/v1/projects/{p2['id']}/self-improvement/micro-dojo",
            json={"chunk_ids": [c2]},
        ).json()
        assert len(gate["shots"]) == 1
        assert gate["candidate_mean"] > 7.35
        assert gate["graduated"] is True


def test_v2_milestones_d_and_e_creator_quality_vram_waves_and_cloud_matrix(tmp_path: Path, monkeypatch):
    """
    Milestones D & E End-to-End Verification:
      1) Per-character angle-matched Target Bank selection (front for Char A + back for Char B in same shot) + spatial regional prompt isolation.
      2) Bidirectional DIS optical-flow temporal deflickering measurably reduces frame-to-frame exposure pulsing.
      3) Hardware VRAM Tier classification (96GB Tier S, 24GB Tier A, 12GB Tier B, 0GB Tier C) + Wave-Batched Queue selection.
      4) Top-3 Serverless Cloud Open-Model Providers (`fal.ai`, `Replicate`, `WaveSpeedAI`) DPAPI secret encryption + Remote ComfyUI (`RunPod`) transport detection.
    """
    import asyncio
    import json
    import numpy as np
    from PIL import Image
    from app import characters_service, creator_quality, hardware_scheduler
    from app.comfy_client import ComfyClient
    from app.frontier import cloud_open_providers, vault

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    db.init_db()

    # 1) Optical-flow deflicker verification: synthetic alternating +-18 L* brightness pulse
    base_frame = np.full((120, 160, 3), 120, dtype=np.uint8)
    base_frame[30:90, 40:120] = (200, 140, 60)
    flickery = []
    for i in range(6):
        delta = 22 if (i % 2 == 0) else -22
        flickery.append(np.clip(base_frame.astype(np.int16) + delta, 0, 255).astype(np.uint8))
    before_jumps = float(np.mean(np.abs(np.diff([float(f.mean()) for f in flickery]))))
    deflickered = creator_quality.apply_optical_flow_deflicker_frames(flickery, strength=0.8)
    after_jumps = float(np.mean(np.abs(np.diff([float(f.mean()) for f in deflickered]))))
    assert len(deflickered) == 6 and deflickered[0].shape == base_frame.shape
    assert after_jumps < before_jumps * 0.55

    # 2) GrabCut regional mask verification
    reg_mask = creator_quality.extract_regional_character_mask(base_frame, [200, 200, 800, 800])
    assert reg_mask.shape == (120, 160)
    assert float(reg_mask[60, 80]) > 0.7 and float(reg_mask[2, 2]) < 0.1

    # 3) Hardware Tiering & Wave-Batched Queue selection
    assert hardware_scheduler.classify_hardware_tier(96.0)["tier"] == "tier_s"
    assert hardware_scheduler.classify_hardware_tier(96.0)["wave_batched_enabled"] is False
    assert hardware_scheduler.classify_hardware_tier(24.0)["tier"] == "tier_a"
    assert hardware_scheduler.classify_hardware_tier(24.0)["wave_batched_enabled"] is True
    assert hardware_scheduler.classify_hardware_tier(12.0)["tier"] == "tier_b"
    assert hardware_scheduler.classify_hardware_tier(0.0)["tier"] == "tier_c"

    assert ComfyClient("http://127.0.0.1:8189", input_dir=tmp_path).is_remote() is False
    assert ComfyClient("https://abc123-8188.proxy.runpod.net", input_dir=tmp_path).is_remote() is True

    with TestClient(app) as client:
        proj = client.post("/api/v1/projects", json={"name": "Chrono Vanguard S01E01", "width": 320, "height": 240}).json()
        pid = proj["id"]

        # Create two characters in the same chunk: Apex (front) & Raptorix (back)
        c_opt = client.post(f"/api/v1/projects/{pid}/characters", json={"name": "Commander Apex", "initial_form_name": "Primary"}).json()
        c_din = client.post(f"/api/v1/projects/{pid}/characters", json={"name": "Raptorix", "initial_form_name": "Primary"}).json()
        f_opt, f_din = c_opt["form_id"], c_din["form_id"]

        p_opt_front = tmp_path / "opt_front.png"
        p_opt_back = tmp_path / "opt_back.png"
        p_din_front = tmp_path / "din_front.png"
        p_din_back = tmp_path / "din_back.png"
        for p in (p_opt_front, p_opt_back, p_din_front, p_din_back):
            Image.new("RGB", (256, 256), (90, 110, 140)).save(p)

        chk_multi = db.new_id("chk")
        with db.db_conn() as conn:
            for fid_i, ang, fp, prim in [
                (f_opt, "back", p_opt_back, 1),
                (f_opt, "front", p_opt_front, 0),
                (f_din, "front", p_din_front, 1),
                (f_din, "back", p_din_back, 0),
            ]:
                conn.execute(
                    """
                    INSERT INTO character_media (id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, created_at)
                    VALUES (?, ?, 'target', ?, ?, ?, 0, 'studio_generated', ?)
                    """,
                    (db.new_id("cmed"), fid_i, ang, str(fp), prim, db.utc_now()),
                )
            conn.execute(
                """
                INSERT INTO chunks (
                    id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                    start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                    source_keyframe_path, keyframe_frame_offset, continuity_mode
                ) VALUES (?, ?, 0, 0, 0, 1, 0.0, 1.5, 1.5, 24, 25, 25, ?, 0, 'chain')
                """,
                (chk_multi, pid, str(p_opt_front)),
            )
            conn.execute("INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, 1)", (chk_multi, f_opt))
            conn.execute("INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, 2)", (chk_multi, f_din))
            conn.execute(
                """
                INSERT INTO character_sightings (
                    id, project_id, chunk_id, chunk_index, crop_path, bbox_json,
                    resolved_form_id, confidence, label, suggested_angle, triage_status, created_at
                ) VALUES (?, ?, ?, 0, ?, '[80,120,420,900]', ?, 0.95, 'Apex', 'front', 'confirmed', ?)
                """,
                (db.new_id("sgt"), pid, chk_multi, str(p_opt_front), f_opt, db.utc_now()),
            )
            conn.execute(
                """
                INSERT INTO character_sightings (
                    id, project_id, chunk_id, chunk_index, crop_path, bbox_json,
                    resolved_form_id, confidence, label, suggested_angle, triage_status, created_at
                ) VALUES (?, ?, ?, 0, ?, '[580,140,910,880]', ?, 0.95, 'Raptorix', 'back', 'confirmed', ?)
                """,
                (db.new_id("sgt"), pid, chk_multi, str(p_din_back), f_din, db.utc_now()),
            )

            # Verify per-character angle selection picks Apex FRONT (even though back was primary!) and Raptorix BACK (even though front was primary!)
            sheets, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(conn, chk_multi)
            assert len(sheets) == 2
            assert sheets[0]["file_path"] == str(p_opt_front) and sheets[0]["view_angle"] == "front"
            assert sheets[1]["file_path"] == str(p_din_back) and sheets[1]["view_angle"] == "back"

            reg_clause, regions = creator_quality.build_regional_spatial_prompt_clause(conn, chk_multi, sheets)
            assert "MULTI-CHARACTER REGIONAL ISOLATION" in reg_clause
            assert len(regions) == 2

            # Verify Wave-Batched job selector groups warm `flux2_dev` keyframe ahead of earlier-queued `ltx23` video!
            j_vid1, j_kf2 = db.new_id("job"), db.new_id("job")
            conn.execute(
                "INSERT INTO jobs (id, project_id, job_type, model_id, chunk_index, status, stage_label, payload_json, created_at) VALUES (?, ?, 'video', 'ltx23', 0, 'queued', 'Vid 0', '{}', '2026-12-18T01:00:00Z')",
                (j_vid1, pid),
            )
            conn.execute(
                "INSERT INTO jobs (id, project_id, job_type, model_id, chunk_index, status, stage_label, payload_json, created_at) VALUES (?, ?, 'keyframe', 'flux2_dev', 1, 'queued', 'KF 1', '{}', '2026-12-18T01:00:05Z')",
                (j_kf2, pid),
            )
            picked_warm = hardware_scheduler.select_next_wave_batched_job_id(conn, warm_model_id="flux2_dev")
            assert picked_warm == j_kf2
            picked_cold = hardware_scheduler.select_next_wave_batched_job_id(conn, warm_model_id=None)
            assert picked_cold == j_kf2  # Wave 2 (Keyframe) always drains before Wave 3 (Video)!

        # 4) Top-3 Serverless Cloud Open-Model DPAPI Secret Storage & Mocked fal.ai Keyframe Execution
        fake_fal = "fal_secret_live_key_5544"
        fake_rep = "r8_secret_replicate_key_7788"
        fake_ws = "ws_secret_wavespeed_key_9900"
        r_cloud = client.patch(
            "/api/v1/system/settings",
            json={
                "routing": {"image_slot": "fal", "video_slot": "local_cpu_flow"},
                "hardware": {"tier_override": "tier_c", "wave_batching": "on"},
                "secrets": {
                    "fal_api_key": fake_fal,
                    "replicate_api_key": fake_rep,
                    "wavespeed_api_key": fake_ws,
                },
            },
        )
        assert r_cloud.status_code == 200, r_cloud.text
        for raw_sec in (fake_fal, fake_rep, fake_ws):
            assert raw_sec not in r_cloud.text
            assert raw_sec not in vault.get_vault_file().read_text(encoding="utf-8")
        cjs = r_cloud.json()
        assert cjs["frontier"]["secrets"]["fal_api_key"]["masked_hint"] == "••••5544"
        assert cjs["frontier"]["secrets"]["replicate_api_key"]["masked_hint"] == "••••7788"
        assert cjs["frontier"]["secrets"]["wavespeed_api_key"]["masked_hint"] == "••••9900"
        assert cjs["hardware_tier"]["tier"] == "tier_c"

        async def _mock_cloud_img(**kwargs):
            out_p: Path = kwargs["output_path"]
            out_p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (kwargs["width"], kwargs["height"]), (70, 140, 210)).save(out_p)
            return {
                "provider": kwargs["provider"],
                "model_used": "fal-ai/flux-pro/kontext",
                "output_path": str(out_p),
                "width": kwargs["width"],
                "height": kwargs["height"],
                "est_cost_usd": 0.04,
            }

        monkeypatch.setattr(cloud_open_providers, "generate_cloud_open_image", _mock_cloud_img)

        cloud_job_id = db.new_id("job")
        with db.db_conn() as conn:
            conn.execute(
                "INSERT INTO jobs (id, project_id, job_type, status, stage_label, payload_json, created_at) VALUES (?, ?, 'keyframe', 'running', 'Cloud KF', '{}', ?)",
                (cloud_job_id, pid, db.utc_now()),
            )
        asyncio.run(
            app.state.job_manager._run_keyframe_job(
                {"id": cloud_job_id, "project_id": pid, "chunk_id": chk_multi, "payload_json": "{}"}
            )
        )
        ch_after = client.get(f"/api/v1/projects/{pid}/chunks").json()[0]
        assert len(ch_after["keyframe_takes"]) == 1
        assert ch_after["keyframe_takes"][0]["model_id"] == "fal-ai/flux-pro/kontext"


def test_hybrid_som_detector_collision_guard_and_dinov2_dedupe(tmp_path: Path, monkeypatch):
    """
    Option 3 Hybrid Spatial Grounding verification:
      - Phase A: bbox_iou, needs_bbox_grounding_refinement, empty-background crop rejection,
        and DINOv2 crop-vs-cast duplicate-box deduplication on collided multi-character sightings.
      - Phase B: som_detector.nms_boxes (drops full-frame + overlapping boxes, assigns left-to-right
        1-based mark_ids) and Set-of-Mark numbered badge image rendering.
    """
    from app import som_detector

    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    monkeypatch.setattr(config, "VIDEEPO_OFFLINE", True)
    db.init_db()

    # 1) Phase A helper checks
    assert vision.bbox_iou([100, 100, 300, 300], [100, 100, 300, 300]) == pytest.approx(1.0)
    assert vision.bbox_iou([0, 0, 200, 200], [600, 600, 800, 800]) == pytest.approx(0.0)
    assert vision.needs_bbox_grounding_refinement([480, 200, 560, 350]) is True  # small + multiples-of-10
    assert vision.needs_bbox_grounding_refinement([113, 142, 628, 847]) is False  # tight large box

    # Empty flat canyon air vs high-detail foreground subject
    from PIL import Image, ImageDraw
    test_frame = tmp_path / "frame.png"
    im = Image.new("RGB", (640, 480), (90, 75, 65))
    dr = ImageDraw.Draw(im)
    for k in range(0, 120, 8):
        dr.rectangle([400 + k // 2, 120 + k // 2, 560 - k // 2, 340 - k // 2], outline=(245, 220, 40), width=3)
    im.save(test_frame)
    assert vision.is_low_detail_background_crop(test_frame, [50, 50, 260, 260]) is True
    assert vision.is_low_detail_background_crop(test_frame, [620, 240, 880, 720]) is False

    # 2) Phase B Set-of-Mark NMS + numbered renderer
    raw_dets = [
        {"bbox_2d": [5, 5, 995, 995], "score": 0.99, "detector_label": "background"},  # dropped (>82% area)
        {"bbox_2d": [622, 172, 763, 329], "score": 0.41, "detector_label": "dinosaur"},
        {"bbox_2d": [623, 173, 763, 329], "score": 0.38, "detector_label": "dinosaur"},  # suppressed by NMS
        {"bbox_2d": [269, 241, 364, 394], "score": 0.45, "detector_label": "primate"},
    ]
    kept = som_detector.nms_boxes(raw_dets, iou_threshold=0.55)
    assert len(kept) == 2
    assert kept[0]["mark_id"] == 1 and kept[0]["detector_label"] == "primate"  # left-to-right ordering
    assert kept[1]["mark_id"] == 2 and kept[1]["detector_label"] == "dinosaur"
    som_png = som_detector.render_som_annotated_image(test_frame, kept, tmp_path / "som_out.png")
    assert som_png.is_file() and som_png.stat().st_size > 1000

    # 3) Phase A DINOv2 Crop-vs-Cast Deduplication when two sightings collapse onto the same box
    with TestClient(app) as client:
        p = client.post("/api/v1/projects", json={"name": "Chrono Vanguard S01E02", "width": 640, "height": 480}).json()
        cid = db.new_id("chk")
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO chunks (
                    id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                    start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                    source_keyframe_path, keyframe_frame_offset, continuity_mode
                ) VALUES (?, ?, 297, 10, 0, 1, 0.0, 2.0, 2.0, 33, 33, 33, ?, 0, 'chain')
                """,
                (cid, p["id"], str(test_frame)),
            )
            # Two collided sightings on the exact same box [528, 625, 888, 744]
            s1, s2 = db.new_id("sgt"), db.new_id("sgt")
            conn.execute(
                """
                INSERT INTO character_sightings (
                    id, project_id, chunk_id, chunk_index, crop_path, full_frame_path, bbox_json,
                    confidence, label, description, triage_status, created_at
                ) VALUES (?, ?, ?, 297, ?, ?, '[528, 625, 888, 744]', 0.10, 'Arachnox — Alternate (1)', 'Left spider', 'unreviewed', ?)
                """,
                (s1, p["id"], cid, str(test_frame), str(test_frame), db.utc_now()),
            )
            conn.execute(
                """
                INSERT INTO character_sightings (
                    id, project_id, chunk_id, chunk_index, crop_path, full_frame_path, bbox_json,
                    confidence, label, description, triage_status, created_at
                ) VALUES (?, ?, ?, 297, ?, ?, '[528, 625, 888, 744]', 0.82, 'Scrapper — Alternate (1)', 'Foreground rat', 'unreviewed', ?)
                """,
                (s2, p["id"], cid, str(test_frame), str(test_frame), db.utc_now()),
            )
            removed = app.state.job_manager._dedupe_and_verify_frame_sightings_with_dinov2(conn, p["id"], cid)
            assert removed == 1
            remaining = [r["id"] for r in conn.execute("SELECT id FROM character_sightings WHERE chunk_id = ?", (cid,)).fetchall()]
            assert remaining == [s2]


def test_source_bank_auto_cutout_and_raw_backup(tmp_path: Path, monkeypatch):
    """Verify non-destructive Source Bank auto-cutout (neutral studio backdrop + *_raw.png backup + batch endpoint)."""
    from PIL import Image, ImageDraw
    from app import source_cutout

    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    monkeypatch.setattr(config, "VIDEEPO_OFFLINE", True)
    db.init_db()

    # Create a cluttered background crop with a distinct bright yellow/orange subject in the center
    crop = tmp_path / "swiftrunner_crop.png"
    im = Image.new("RGB", (240, 240), (24, 38, 22))
    dr = ImageDraw.Draw(im)
    dr.ellipse([60, 45, 180, 195], fill=(235, 195, 40), outline=(40, 30, 10), width=4)
    im.save(crop)

    res = source_cutout.extract_clean_source_cutout(crop, crop, allow_download=False)
    assert res["applied"] is True
    raw_bak = source_cutout.raw_backup_path_for(crop)
    assert raw_bak.is_file()
    # Corner pixel of cleaned studio cutout should now be neutral studio mid-grey (128, 132, 138)
    with Image.open(crop) as cleaned:
        corner = cleaned.convert("RGB").getpixel((2, 2))
        assert abs(corner[0] - 128) <= 6 and abs(corner[1] - 132) <= 6 and abs(corner[2] - 138) <= 6

    # Re-running is idempotent (reads from *_raw.png backup cleanly)
    res2 = source_cutout.extract_clean_source_cutout(crop, crop, allow_download=False)
    assert res2["applied"] is True


def test_source_bank_auto_dedupe_and_shared_season_intro_tag(tmp_path: Path, monkeypatch):
    """Verify automated Source Bank deduplication and cross-episode Season Intro auto-tagging."""
    from PIL import Image, ImageDraw
    from app import episode_intake, source_cutout

    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    monkeypatch.setattr(config, "VIDEEPO_OFFLINE", True)
    db.init_db()

    # Create 2 identical crops + 1 visually distinct crop
    c_dup1 = tmp_path / "ironhorn_a.png"
    c_dup2 = tmp_path / "ironhorn_b.png"
    c_diff = tmp_path / "ironhorn_diff.png"
    im1 = Image.new("RGB", (200, 200), (128, 132, 138))
    dr1 = ImageDraw.Draw(im1)
    dr1.rectangle([40, 40, 160, 160], fill=(80, 140, 60), outline=(20, 20, 20), width=4)
    im1.save(c_dup1)
    im1.save(c_dup2)

    im2 = Image.new("RGB", (200, 200), (128, 132, 138))
    dr2 = ImageDraw.Draw(im2)
    dr2.polygon([(100, 20), (180, 180), (20, 180)], fill=(210, 80, 40), outline=(255, 255, 255))
    im2.save(c_diff)

    with TestClient(app) as client:
        p1 = client.post("/api/v1/projects", json={"name": "Chrono Vanguard S01E01", "width": 320, "height": 240}).json()
        p2 = client.post("/api/v1/projects", json={"name": "Chrono Vanguard S01E02", "width": 320, "height": 240}).json()

        with db.db_conn() as conn:
            now = db.utc_now()
            cid_char = db.new_id("chr")
            fid = db.new_id("frm")
            conn.execute(
                "INSERT INTO characters (id, series_name, entity_category, name, faction, notes, created_at, updated_at) VALUES (?, 'Chrono Vanguard', 'character', 'Ironhorn', 'Vanguard', '', ?, ?)",
                (cid_char, now, now),
            )
            conn.execute(
                "INSERT INTO character_forms (id, character_id, name, form_type, source_description, target_description, created_at, updated_at) VALUES (?, ?, 'Alternate (1)', 'alternate', '', '', ?, ?)",
                (fid, cid_char, now, now),
            )
            for mid, fp, q, prim in [
                (db.new_id("cmed"), c_dup1, 6.5, 1),
                (db.new_id("cmed"), c_dup2, 9.0, 0),
                (db.new_id("cmed"), c_diff, 8.0, 0),
            ]:
                conn.execute(
                    "INSERT INTO character_media (id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, quality_score, created_at) VALUES (?, ?, 'source', 'three_quarter', ?, ?, 0, 'test', ?, ?)",
                    (mid, fid, str(fp), prim, q, now),
                )

        # 1) Run batch dedupe API -> removes the lower-quality clone while preserving distinct angle & primary flag
        ded = client.post(f"/api/v1/projects/{p1['id']}/characters/dedupe-source-bank").json()
        assert ded["removed_duplicates"] == 1
        with db.db_conn() as conn:
            rem = conn.execute("SELECT id, file_path, is_primary FROM character_media WHERE form_id = ? AND bank = 'source' AND is_sheet = 0", (fid,)).fetchall()
            assert len(rem) == 2
            assert any(r["is_primary"] == 1 for r in rem)
            # Real-time guard now detects a repeat of c_diff as duplicate
            assert source_cutout.find_duplicate_source_media(conn, fid, c_diff) is not None

        # 2) Seed 10 matching opening intro chunks (0..25s) on E01 & E02 + 2 distinct story chunks (25..35s)
        with db.db_conn() as conn:
            for idx in range(12):
                kf = c_dup2 if idx < 10 else c_diff
                for pid_i, is_e2 in ((p1["id"], False), (p2["id"], True)):
                    kf_use = kf if (idx < 10 or not is_e2) else (tmp_path / f"e2_story_{idx}.png")
                    if is_e2 and idx >= 10:
                        im_s = Image.new("RGB", (200, 200), (20, 40, 200))
                        ImageDraw.Draw(im_s).line([(0, 0), (200, 200)], fill=(255, 255, 0), width=12)
                        im_s.save(kf_use)
                    conn.execute(
                        """
                        INSERT INTO chunks (
                            id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                            start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                            source_keyframe_path, keyframe_frame_offset, continuity_mode
                        ) VALUES (?, ?, ?, ?, 0, 1, ?, ?, 2.5, 40, 41, 41, ?, 0, 'chain')
                        """,
                        (db.new_id("chk"), pid_i, idx, idx, idx * 2.5, (idx + 1) * 2.5, str(kf_use)),
                    )

        # E01 (canonical first episode) must stay 'render'
        r_e1 = episode_intake.detect_shared_season_intro_chunks(p1["id"], auto_apply=True)
        assert r_e1["matched"] is False
        # E02 matches E01's 10 opening chunks and tags them 'reuse_master_intro'
        r_e2 = episode_intake.detect_shared_season_intro_chunks(p2["id"], auto_apply=True)
        assert r_e2["matched"] is True
        assert r_e2["matched_indices"] == list(range(10))
        with db.db_conn() as conn:
            pols = [r["processing_policy"] for r in conn.execute("SELECT processing_policy FROM chunks WHERE project_id = ? ORDER BY chunk_index", (p2["id"],)).fetchall()]
            assert pols[:10] == ["reuse_master_intro"] * 10
            assert pols[10:] == ["render", "render"]


def test_opportunistic_source_bank_upgrade_guardrails(tmp_path: Path, monkeypatch):
    """Verify Lane 2 / Autopilot upward-only Source Bank upgrade + manual/primary/overlap protection."""
    from PIL import Image, ImageDraw
    from app import source_cutout

    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    monkeypatch.setattr(config, "VIDEEPO_OFFLINE", True)
    db.init_db()

    # Build a crisp high-contrast solo subject frame
    kf = tmp_path / "clean_solo.png"
    im = Image.new("RGB", (480, 360), (40, 48, 58))
    dr = ImageDraw.Draw(im)
    for k in range(0, 140, 10):
        dr.rectangle([140 + k // 3, 50 + k // 3, 340 - k // 3, 310 - k // 3], outline=(240, 200, 50), width=3)
    dr.ellipse([190, 110, 290, 230], fill=(200, 60, 40), outline=(255, 255, 255), width=3)
    im.save(kf)

    with TestClient(app) as client:
        p = client.post("/api/v1/projects", json={"name": "Chrono Vanguard S01E03", "width": 480, "height": 360}).json()
        with db.db_conn() as conn:
            now = db.utc_now()
            cid_char, fid, chk_id = db.new_id("chr"), db.new_id("frm"), db.new_id("chk")
            conn.execute(
                "INSERT INTO characters (id, series_name, entity_category, name, faction, notes, created_at, updated_at) VALUES (?, 'Chrono Vanguard', 'character', 'Raptorix', 'Vanguard', '', ?, ?)",
                (cid_char, now, now),
            )
            conn.execute(
                "INSERT INTO character_forms (id, character_id, name, form_type, source_description, target_description, created_at, updated_at) VALUES (?, ?, 'Primary', 'primary', '', '', ?, ?)",
                (fid, cid_char, now, now),
            )
            # 1) Reject overlapping bystander box
            r_ov = source_cutout.maybe_upgrade_source_bank_from_detection(
                conn,
                series_name="Chrono Vanguard",
                form_id=fid,
                chunk_id=chk_id,
                frame_path=kf,
                bbox_2d=[260, 120, 740, 880],
                view_angle="back",
                confidence=0.95,
                all_frame_bboxes=[[260, 120, 740, 880], [320, 180, 780, 860]],
                allow_download=False,
            )
            assert r_ov["upgraded"] is False and r_ov["reason"] == "overlapping_bystander"

            # 2) Fill missing 'back' slot with clean solo high-confidence shot
            r_add = source_cutout.maybe_upgrade_source_bank_from_detection(
                conn,
                series_name="Chrono Vanguard",
                form_id=fid,
                chunk_id=chk_id,
                frame_path=kf,
                bbox_2d=[260, 120, 740, 880],
                view_angle="back",
                confidence=0.95,
                all_frame_bboxes=[[260, 120, 740, 880]],
                allow_download=False,
            )
            assert r_add["upgraded"] is True and r_add["action"] == "added"

            # 3) Protect manual/primary crops on 'front' slot even if quality_score is low
            man_p = tmp_path / "manual_front.png"
            im.save(man_p)
            for idx_m in range(2):
                conn.execute(
                    "INSERT INTO character_media (id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, quality_score, created_at) VALUES (?, ?, 'source', 'front', ?, ?, 0, 'manual', 4.0, ?)",
                    (db.new_id("cmed"), fid, str(man_p), 1 if idx_m == 0 else 0, now),
                )
            r_prot = source_cutout.maybe_upgrade_source_bank_from_detection(
                conn,
                series_name="Chrono Vanguard",
                form_id=fid,
                chunk_id=chk_id,
                frame_path=kf,
                bbox_2d=[260, 120, 740, 880],
                view_angle="front",
                confidence=0.96,
                all_frame_bboxes=[[260, 120, 740, 880]],
                allow_download=False,
            )
            assert r_prot["upgraded"] is False and r_prot["reason"] == "slots_full_and_protected"


def test_autonomous_sheet_autopilot_evaluate_frontier_fix_and_escalate(tmp_path: Path, monkeypatch):
    """
    End-to-end verification of the 6-Stage Autonomous Cast Sheet Builder:
      1) Source capture & hygiene hook
      2) Frontier Hero generation & locking
      3) Local Cohesive Multi-Angle generation
      4) Evaluator Pass 1 (local pass vs local fail)
      5) Bounded Frontier Fix/Redo on failing angles
      6) Final Evaluator Pass 2 -> Auto-Accept + Turnaround Stitch OR Director Inbox Escalation + 1-click Resolve
    """
    import asyncio
    from PIL import Image, ImageDraw
    from app import frontier, sheet_autopilot

    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    monkeypatch.setattr(config, "VIDEEPO_OFFLINE", True)
    db.init_db()

    # Pretend Frontier Nano Banana is available & under budget cap
    monkeypatch.setattr(sheet_autopilot, "_can_use_frontier_image", lambda allow: (bool(allow), "frontier_nano_banana"))

    src_crop = tmp_path / "hornetrix_src.png"
    im = Image.new("RGB", (256, 256), (128, 132, 138))
    ImageDraw.Draw(im).ellipse([50, 50, 206, 206], fill=(60, 190, 70), outline=(240, 220, 40), width=5)
    im.save(src_crop)

    with TestClient(app) as client:
        p = client.post("/api/v1/projects", json={"name": "Chrono Vanguard S01E02", "width": 480, "height": 360}).json()
        with db.db_conn() as conn:
            now = db.utc_now()
            cid_char, fid = db.new_id("chr"), db.new_id("frm")
            conn.execute(
                "INSERT INTO characters (id, series_name, entity_category, name, faction, notes, created_at, updated_at) VALUES (?, 'Chrono Vanguard', 'character', 'Hornetrix', 'Marauder', '', ?, ?)",
                (cid_char, now, now),
            )
            conn.execute(
                "INSERT INTO character_forms (id, character_id, name, form_type, source_description, target_description, created_at, updated_at) VALUES (?, ?, 'Primary', 'primary', 'Green insect warrior', 'Cinematic VFX green armored warrior', ?, ?)",
                (fid, cid_char, now, now),
            )
            conn.execute(
                "INSERT INTO character_media (id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, quality_score, created_at) VALUES (?, ?, 'source', 'three_quarter', ?, 1, 0, 'auto_scout', 8.5, ?)",
                (db.new_id("cmed"), fid, str(src_crop), now),
            )

        scout_called = {"n": 0}
        audit_called = {"n": 0}
        gen_calls: List[Dict[str, Any]] = []

        async def _mock_scout(_pid, **_kw):
            scout_called["n"] += 1
            return {"auto_filled": 0}

        async def _mock_audit(_pid):
            audit_called["n"] += 1
            return {"total_removed": 0}

        async def _mock_studio(payload: Dict[str, Any]) -> Optional[str]:
            gen_calls.append(payload)
            mid = db.new_id("cmed")
            ang = payload["view_angle"]
            mdl = payload["model_id"]
            out_p = tmp_path / f"{mid}_{ang}_{mdl}.png"
            im.save(out_p)
            with db.db_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO character_media (
                        id, form_id, bank, view_angle, file_path, is_primary, is_sheet,
                        origin, origin_model, style_profile_id, created_at
                    ) VALUES (?, ?, 'target', ?, ?, 0, 0, ?, ?, ?, ?)
                    """,
                    (mid, payload["form_id"], ang, str(out_p), "frontier" if mdl.startswith("frontier_") else "studio", mdl, payload.get("style_profile_id"), db.utc_now()),
                )
            return mid

        async def _mock_eval(*, candidate_path: Path, requested_angle: str, pass_threshold: float, **_kw):
            is_frontier = "frontier_" in candidate_path.name
            if requested_angle in ("front", "closeup"):
                return {"score_10": 8.8, "passed": True, "angle_correct": True, "identity_consistent": True, "artifacts_or_hallucinations": False, "defect_summary": "Clean view", "repair_instruction": ""}
            if requested_angle == "side":
                if not is_frontier:
                    return {"score_10": 5.8, "passed": False, "angle_correct": False, "identity_consistent": True, "artifacts_or_hallucinations": False, "defect_summary": "Side profile looked 3/4", "repair_instruction": "Rotate to strict 90-degree side profile"}
                return {"score_10": 8.7, "passed": True, "angle_correct": True, "identity_consistent": True, "artifacts_or_hallucinations": False, "defect_summary": "Clean side profile", "repair_instruction": ""}
            # 'back' fails both local AND Frontier -> must escalate to Director Inbox!
            sc = 6.4 if is_frontier else 5.1
            return {"score_10": sc, "passed": False, "angle_correct": True, "identity_consistent": False, "artifacts_or_hallucinations": True, "defect_summary": "Wing symmetry mismatch on back", "repair_instruction": "Match wasp wings cleanly"}

        res = asyncio.run(
            sheet_autopilot.run_cast_sheet_autopilot(
                p["id"],
                form_ids=[fid],
                run_source_scout=True,
                allow_frontier=True,
                local_view_model="qwen_edit_2511",
                pass_threshold=7.8,
                evaluator_fn=_mock_eval,
                studio_runner_fn=_mock_studio,
                scout_runner_fn=_mock_scout,
                audit_runner_fn=_mock_audit,
            )
        )
        assert scout_called["n"] == 1 and audit_called["n"] == 1
        assert res["heroes_generated_frontier"] == 1
        assert res["local_views_generated"] == 4  # front, side, back, closeup (three_quarter was the Hero!)
        assert res["views_passed_local"] == 2      # front, closeup
        assert res["frontier_repairs_attempted"] == 2  # side, back
        assert res["views_passed_after_frontier"] == 1  # side fixed by Frontier!
        assert res["escalated_to_inbox"] == 1      # back escalated to user!
        assert res["turnaround_sheets_stitched"] == 1

        # Verify Director Inbox card exists for 'back' and 1-click discard_angle removes it cleanly
        inbox = client.get(f"/api/v1/projects/{p['id']}/director-inbox").json()
        cards = [it for it in inbox["items"] if it["category"] == "sheet_qa_escalation"]
        assert len(cards) == 1
        card = cards[0]
        assert "Back View" in card["headline"]
        resolved = client.post(
            f"/api/v1/director-inbox/{card['id']}/resolve",
            json={"option_id": "discard_angle"},
        ).json()
        assert resolved["item"]["status"] == "resolved"


def test_ship_prompt_guard_and_characters_only_filter(tmp_path: Path, monkeypatch):
    """
    Regression guard for Starcarrier robot hallucination:
      1) build_studio_view_prompt with entity_category='ship' must NEVER inject humanoid standing/endoskeleton wording
         and MUST include explicit anti-humanoid negative guardrails.
      2) run_cast_sheet_autopilot(..., characters_only=True) must skip ships/bases when form_ids is omitted.
    """
    import asyncio
    from PIL import Image
    from app import sheet_autopilot, workflows

    ship_prompt = workflows.build_studio_view_prompt(
        character_name="Starcarrier",
        form_name="Exterior",
        form_type="ship",
        target_description="Sleek golden-white Vanguard starship with twin rear thrusters",
        style_bible="Live-action photorealistic cinematic VFX",
        view_angle="back",
        entity_category="ship",
    )
    assert "NO humanoid body" in ship_prompt
    assert "NO bipedal robot" in ship_prompt
    assert "endoskeleton" not in ship_prompt.lower()
    assert "full body standing" not in ship_prompt.lower()

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    monkeypatch.setattr(config, "VIDEEPO_OFFLINE", True)
    monkeypatch.setattr(sheet_autopilot, "_can_use_frontier_image", lambda allow: (bool(allow), "frontier_nano_banana"))
    db.init_db()

    with TestClient(app) as client:
        p = client.post("/api/v1/projects", json={"name": "Chrono Vanguard S01E01", "series_name": "Chrono Vanguard"}).json()
        src_p = tmp_path / "src.png"
        Image.new("RGB", (64, 64), (120, 120, 120)).save(src_p)
        ship_cid, ship_fid = db.new_id("chr"), db.new_id("frm")
        char_cid, char_fid = db.new_id("chr"), db.new_id("frm")
        now = db.utc_now()
        with db.db_conn() as conn:
            conn.execute(
                "INSERT INTO characters (id, series_name, entity_category, name, faction, notes, created_at, updated_at) VALUES (?, 'Chrono Vanguard', 'ship', 'Starcarrier', 'Vanguard', '', ?, ?)",
                (ship_cid, now, now),
            )
            conn.execute(
                "INSERT INTO character_forms (id, character_id, name, form_type, source_description, target_description, created_at, updated_at) VALUES (?, ?, 'Exterior', 'ship', 'Starship', 'Cinematic VFX starship', ?, ?)",
                (ship_fid, ship_cid, now, now),
            )
            conn.execute(
                "INSERT INTO characters (id, series_name, entity_category, name, faction, notes, created_at, updated_at) VALUES (?, 'Chrono Vanguard', 'character', 'Commander Apex', 'Vanguard', '', ?, ?)",
                (char_cid, now, now),
            )
            conn.execute(
                "INSERT INTO character_forms (id, character_id, name, form_type, source_description, target_description, created_at, updated_at) VALUES (?, ?, 'Alternate (1)', 'creature', 'Guardian', 'Cinematic VFX guardian', ?, ?)",
                (char_fid, char_cid, now, now),
            )
            for fid in (ship_fid, char_fid):
                conn.execute(
                    """
                    INSERT INTO character_media (id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, created_at)
                    VALUES (?, ?, 'source', 'three_quarter', ?, 1, 0, 'upload', ?)
                    """,
                    (db.new_id("cmed"), fid, str(src_p), now),
                )

        touched_forms: list[str] = []
        touched_models: list[str] = []

        async def _mock_studio(payload: Dict[str, Any]) -> Optional[str]:
            touched_forms.append(payload["form_id"])
            touched_models.append(payload["model_id"])
            return None

        async def _mock_noop(*_a, **_kw):
            return {}

        res = asyncio.run(
            sheet_autopilot.run_cast_sheet_autopilot(
                p["id"],
                form_ids=None,
                characters_only=True,
                run_source_scout=False,
                allow_frontier=True,
                studio_runner_fn=_mock_studio,
                scout_runner_fn=_mock_noop,
                audit_runner_fn=_mock_noop,
            )
        )
        assert set(touched_forms) == {char_fid}
        assert ship_fid not in touched_forms
        assert touched_models == ["frontier_nano_banana", "flux2_dev"]


def test_recursive_local_learning_tiers_1_to_4(tmp_path: Path, monkeypatch):
    """
    End-to-End Verification of all 4 Local Self-Improvement Tiers:
      - Tier 1: Deleting a target view with `reason_tag=hunched_posture` archives `_rejected/`,
        logs a DPO `preference_pairs` row, creates a `taste_lessons` guardrail, and builds prompt + VLM judge guidance.
      - Tier 2: Pairwise VLM Tournament picks winner, prunes loser, and banks a `tournament_loser` preference pair.
      - Tier 3: Gaussian Splat orthographic workflow builder (`rotate_y=90.0` for `side`) + neutral clay posture guide.
      - Tier 4: Series Style LoRA dataset + `ai-toolkit` YAML bundle AND DPO JSONL preference export.
    """
    import asyncio
    from PIL import Image, ImageDraw
    from app import self_improvement, splat_pose, taste_memory

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    monkeypatch.setattr(config, "VIDEEPO_OFFLINE", True)
    db.init_db()

    with TestClient(app) as client:
        p = client.post("/api/v1/projects", json={"name": "Chrono Vanguard S01E01", "series_name": "Chrono Vanguard"}).json()
        cid, fid = db.new_id("chr"), db.new_id("frm")
        now = db.utc_now()
        vault_dir = config.PROJECTS_DIR / "_character_vault" / "chrono_vanguard" / fid / "target"
        vault_dir.mkdir(parents=True, exist_ok=True)

        def _make_img(name: str, color: tuple[int, int, int]) -> Path:
            fp = vault_dir / name
            im = Image.new("RGB", (256, 256), (128, 128, 128))
            ImageDraw.Draw(im).rectangle([60, 40, 196, 220], fill=color, outline=(240, 240, 240), width=4)
            im.save(fp)
            return fp

        hero_p = _make_img("hero.png", (180, 90, 40))
        bad_side_p = _make_img("bad_side.png", (160, 70, 30))
        cand_a_p = _make_img("cand_a.png", (150, 80, 35))
        cand_b_p = _make_img("cand_b.png", (190, 100, 45))

        hero_mid, bad_mid, ca_mid, cb_mid = db.new_id("cmed"), db.new_id("cmed"), db.new_id("cmed"), db.new_id("cmed")
        with db.db_conn() as conn:
            conn.execute(
                "INSERT INTO characters (id, series_name, entity_category, name, faction, notes, created_at, updated_at) VALUES (?, 'Chrono Vanguard', 'character', 'Scrapper', 'Vanguard', '', ?, ?)",
                (cid, now, now),
            )
            conn.execute(
                "INSERT INTO character_forms (id, character_id, name, form_type, source_description, target_description, created_at, updated_at) VALUES (?, ?, 'Primary', 'primary', 'Nimble scout', 'Compact nimble Vanguard scout', ?, ?)",
                (fid, cid, now, now),
            )
            for mid, ang, fp, is_p in [
                (hero_mid, "three_quarter", hero_p, 1),
                (bad_mid, "side", bad_side_p, 0),
                (ca_mid, "back", cand_a_p, 0),
                (cb_mid, "back", cand_b_p, 0),
            ]:
                conn.execute(
                    "INSERT INTO character_media (id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, quality_score, created_at) VALUES (?, ?, 'target', ?, ?, ?, 0, 'studio_generated', 8.5, ?)",
                    (mid, fid, ang, str(fp), is_p, now),
                )

        # Tier 1: Delete bad_side with reason_tag='hunched_posture'
        del_res = client.delete(f"/api/v1/character-media/{bad_mid}?reason_tag=hunched_posture").json()
        assert del_res["deleted"] is True
        assert del_res["taste_learned"]["archived"] is True
        assert del_res["taste_learned"]["preference_pair_id"] is not None

        with db.db_conn() as conn:
            guidance = taste_memory.build_taste_prompt_guidance(conn, "Chrono Vanguard", "primary", "side", "Scrapper")
            rubric = taste_memory.build_taste_rubric_for_judge(conn, "Chrono Vanguard", "primary", "side")
        assert "hunched over" in guidance.lower()
        assert "hunched_posture" in rubric.lower()

        # Tier 2: Pairwise VLM Tournament (mock picks Candidate B)
        async def _mock_cmp(**_kw):
            return {"winner": "B", "loser_reason_tag": "too_bulky", "explanation": "B has truer compact proportions."}

        t_res = asyncio.run(
            taste_memory.run_pairwise_vlm_tournament(
                [(ca_mid, cand_a_p), (cb_mid, cand_b_p)],
                hero_path=hero_p,
                series_name="Chrono Vanguard",
                form_id=fid,
                form_type="primary",
                character_name="Scrapper",
                form_name="Primary",
                requested_angle="back",
                comparator_fn=_mock_cmp,
            )
        )
        assert t_res["winner_id"] == cb_mid
        assert t_res["losers_pruned"] == 1
        assert t_res["preference_pairs_logged"] == 1

        # Tier 3: Gaussian Splat orthographic workflow & neutral silhouette posture guide
        wf = splat_pose.build_render_splat_orthographic_workflow("scrapper.ply", view_angle="side", render_style="clay")
        assert wf["3"]["class_type"] == "TransformSplat"
        assert wf["3"]["inputs"]["rotate_y"] == 90.0
        assert wf["4"]["class_type"] == "RenderSplat"
        guide_out = splat_pose.generate_neutral_silhouette_posture_guide(hero_p, tmp_path / "posture_side.png")
        assert guide_out is not None and guide_out.is_file()

        # Tier 4: Series Style LoRA bundle + DPO JSONL export
        with db.db_conn() as conn:
            lora_res = self_improvement.prepare_series_style_lora_bundle(conn, p["id"], min_images=2)
            dpo_res = self_improvement.export_dpo_preference_dataset(conn, p["id"])
        assert lora_res["prepared"] is True
        assert lora_res["image_count"] >= 2
        assert Path(lora_res["config_path"]).is_file()
        assert dpo_res["exported"] is True
        assert dpo_res["pair_count"] == 2
        assert Path(dpo_res["jsonl_path"]).is_file()


def test_stage1_web_seeder_lighting_and_sibling_guard(tmp_path: Path, monkeypatch):
    """
    Verify Stage 1 Source Scouting improvements:
      1) Low-light exposure filter rejects dark shadowed crops and accepts well-lit crops.
      2) Sibling-cast DINOv2 guard blocks crops that match another registered character (e.g. Dreadlord) much more closely.
      3) Web-Search Canonical Seeder saves a VLM-verified `web_reference` and upgrades stale triage `source_description`.
    """
    import asyncio
    import json
    from PIL import Image
    from app import source_scout, web_ref_seeder

    dark_p = tmp_path / "dark_crop.png"
    bright_p = tmp_path / "bright_crop.png"
    Image.new("RGB", (128, 128), (18, 16, 22)).save(dark_p)
    Image.new("RGB", (128, 128), (140, 115, 165)).save(bright_p)

    ok_dark, _, _ = source_scout.check_crop_lighting_quality(dark_p)
    ok_bright, _, _ = source_scout.check_crop_lighting_quality(bright_p)
    assert ok_dark is False
    assert ok_bright is True

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    monkeypatch.setattr(config, "VIDEEPO_OFFLINE", True)
    db.init_db()

    with TestClient(app) as client:
        client.post("/api/v1/projects", json={"name": "Chrono Vanguard S01E01", "series_name": "Chrono Vanguard"})
        now = db.utc_now()
        t_cid, t_fid = db.new_id("chr"), db.new_id("frm")
        m_cid, m_fid = db.new_id("chr"), db.new_id("frm")
        with db.db_conn() as conn:
            conn.execute(
                "INSERT INTO characters (id, series_name, entity_category, name, faction, notes, created_at, updated_at) VALUES (?, 'Chrono Vanguard', 'character', 'Arachnox', 'Marauder', '', ?, ?)",
                (t_cid, now, now),
            )
            conn.execute(
                "INSERT INTO character_forms (id, character_id, name, form_type, source_description, target_description, created_at, updated_at) VALUES (?, ?, 'Primary', 'primary', 'This character does not match any registered sheet.', 'Slender Marauder scientist', ?, ?)",
                (t_fid, t_cid, now, now),
            )
            conn.execute(
                "INSERT INTO characters (id, series_name, entity_category, name, faction, notes, created_at, updated_at) VALUES (?, 'Chrono Vanguard', 'character', 'Dreadlord', 'Marauder', '', ?, ?)",
                (m_cid, now, now),
            )
            conn.execute(
                "INSERT INTO character_forms (id, character_id, name, form_type, source_description, target_description, created_at, updated_at) VALUES (?, ?, 'Primary', 'primary', 'Purple Marauder leader', 'Bulky Marauder leader', ?, ?)",
                (m_fid, m_cid, now, now),
            )
            # Seed Dreadlord with vector [1, 0, 0, 0] and Arachnox with [0, 1, 0, 0]
            conn.execute(
                "INSERT INTO character_media (id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, embedding_json, created_at) VALUES (?, ?, 'source', 'front', ?, 1, 0, 'upload', ?, ?)",
                (db.new_id("cmed"), m_fid, str(bright_p), json.dumps([1.0, 0.0, 0.0, 0.0]), now),
            )
            conn.execute(
                "INSERT INTO character_media (id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, embedding_json, created_at) VALUES (?, ?, 'source', 'front', ?, 1, 0, 'upload', ?, ?)",
                (db.new_id("cmed"), t_fid, str(bright_p), json.dumps([0.0, 1.0, 0.0, 0.0]), now),
            )
            # Candidate matching Dreadlord [0.98, 0.1, 0, 0] must be blocked from Arachnox!
            hit = source_scout._check_sibling_cast_collision(
                conn,
                series_name="Chrono Vanguard",
                target_form_id=t_fid,
                candidate_vec=[0.98, 0.1, 0.0, 0.0],
            )
            assert hit is not None and hit[0] == m_fid

        # Web-Search Canonical Reference Seeder with mocked local candidate + VLM verifier
        async def _mock_fetch(**_kw):
            return [{"title": "File:Arachnox_BW_robot.png", "url": "https://example.test/arachnox.png", "local_path": str(bright_p)}]

        async def _mock_verify(*_a, **_kw):
            return {
                "is_valid_show_ref": True,
                "clarity_score": 9.1,
                "view_angle": "three_quarter",
                "canonical_description": "Slender purple and neon-green spider robot with 8 spider legs folded on forearms and glowing green optics.",
            }

        seed_res = asyncio.run(
            web_ref_seeder.seed_canonical_web_reference_for_form(
                t_fid,
                candidate_fetcher_fn=_mock_fetch,
                verifier_fn=_mock_verify,
            )
        )
        assert seed_res["seeded"] is True
        with db.db_conn() as conn:
            desc_now = conn.execute("SELECT source_description FROM character_forms WHERE id = ?", (t_fid,)).fetchone()[0]
        assert "8 spider legs" in desc_now


def test_primary_and_numbered_alternate_look_defaults(tmp_path: Path, monkeypatch):
    """Verify characters default to 'Primary' look and additional looks auto-number 'Alternate (1)', 'Alternate (2)', or accept custom names."""
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "data" / "projects")
    db.init_db()

    with TestClient(app) as client:
        proj = client.post("/api/v1/projects", json={"name": "Look Naming Test"}).json()
        pid = proj["id"]

        created = client.post(f"/api/v1/projects/{pid}/characters", json={"name": "Vanguard One"}).json()
        cid = created["character_id"]
        bible = created["bible"]
        forms0 = next(c for c in bible["characters"] if c["id"] == cid)["forms"]
        assert len(forms0) == 1
        assert forms0[0]["name"] == "Primary"
        assert forms0[0]["form_type"] == "primary"

        alt1 = client.post(f"/api/v1/characters/{cid}/forms?project_id={pid}", json={}).json()
        assert alt1["name"] == "Alternate (1)"
        assert alt1["form_type"] == "alternate"

        alt2 = client.post(f"/api/v1/characters/{cid}/forms?project_id={pid}", json={"name": ""}).json()
        assert alt2["name"] == "Alternate (2)"

        custom = client.post(
            f"/api/v1/characters/{cid}/forms?project_id={pid}",
            json={"name": "Winter Stealth Coat", "form_type": "alternate"},
        ).json()
        assert custom["name"] == "Winter Stealth Coat"

        alt4 = client.post(f"/api/v1/characters/{cid}/forms?project_id={pid}", json={}).json()
        assert alt4["name"] == "Alternate (4)"



























