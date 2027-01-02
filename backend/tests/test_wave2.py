from __future__ import annotations

import asyncio
import time
from pathlib import Path
from unittest.mock import AsyncMock

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import config, control_maps, db, dojo_engine, lora_trainer, media, workflows
from backend.app.main import app


def _make_synthetic_video(path: Path, n_frames: int = 8, flash_first: bool = False, noisy: bool = False) -> Path:
    rng = np.random.default_rng(123)
    frames = []
    h, w = 180, 240
    for i in range(n_frames):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # Background gradient
        img[:, :, 0] = 40
        img[:, :, 1] = 65
        img[:, :, 2] = 95
        # Moving foreground rectangle with crisp edges
        x0 = 40 + i * 6
        cv2.rectangle(img, (x0, 35), (x0 + 80, 145), (210, 175, 130), -1)
        cv2.circle(img, (x0 + 40, 85), 22, (40, 50, 190), -1)
        if noisy:
            img = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
        if flash_first and i == 0:
            img = np.full((h, w, 3), 245, dtype=np.uint8)
        frames.append(img)
    media.write_frames_mp4(frames, path, fps=16.0, crf=16)
    return path


def test_ws21_depth_and_hybrid_control_maps(tmp_path: Path, monkeypatch):
    src_mp4 = _make_synthetic_video(tmp_path / "chunk_0001_src.mp4", n_frames=6)
    cache_dir = tmp_path / "control_cache"

    # Provide a deterministic CPU depth estimator when the optional Depth-Anything ONNX weight is not pre-cached
    if not control_maps.model_cache.is_model_cached("depth_anything_v2_small_onnx"):
        def _synthetic_depth_raw(rgb, max_side=392, allow_download=True):
            h, w = rgb.shape[:2]
            return np.tile(np.linspace(0.1, 0.95, w, dtype=np.float32), (h, 1))
        monkeypatch.setattr(control_maps, "estimate_depth_raw", _synthetic_depth_raw)

    # Canny remains pass-through (ComfyUI core Canny node)
    out_canny, is_pre = control_maps.prepare_control_video(
        src_mp4, cache_dir, chunk_index=1, control_mode="canny", fps=16.0, allow_download=False
    )
    assert out_canny == src_mp4
    assert is_pre is False

    # Depth mode runs Depth Anything V2 Small INT8 ONNX on CPU
    out_depth, is_pre_d = control_maps.prepare_control_video(
        src_mp4, cache_dir, chunk_index=1, control_mode="depth", fps=16.0, allow_download=False
    )
    assert is_pre_d is True
    assert out_depth.is_file()
    depth_frames = media.extract_frames_rgb(out_depth)
    assert len(depth_frames) == 6
    assert depth_frames[0].shape == (180, 240, 3)
    # Depth map should be non-trivial (not flat black/white)
    assert float(np.std(depth_frames[0])) > 10.0

    # Cache hit returns identical path immediately
    out_depth_2, is_pre_d2 = control_maps.prepare_control_video(
        src_mp4, cache_dir, chunk_index=1, control_mode="depth", fps=16.0, allow_download=False
    )
    assert out_depth_2 == out_depth
    assert is_pre_d2 is True

    # Hybrid depth + Canny mode produces distinct control video
    out_hyb, is_pre_h = control_maps.prepare_control_video(
        src_mp4, cache_dir, chunk_index=1, control_mode="canny_depth", fps=16.0, allow_download=False
    )
    assert is_pre_h is True
    assert out_hyb != out_depth
    hyb_frames = media.extract_frames_rgb(out_hyb)
    assert len(hyb_frames) == 6
    assert not np.array_equal(depth_frames[0], hyb_frames[0])


def test_ws22_comfy_037_core_workflows_zero_custom_nodes():
    # LTX-2.3 Distilled + NAG + Precomputed Depth + Auto Context Windows (>121f)
    wf_ltx = workflows.build_ltx23_iclora_workflow(
        src_video_rel="depth_ctrl.mp4",
        ref_image_rel="kf.png",
        prompt_text="cinematic photoreal scene",
        negative_prompt="plastic, cgi, cartoon",
        output_prefix="test_ltx",
        stage1_w=512,
        stage1_h=384,
        num_frames=129,
        fps=16.0,
        stage1_mode="distilled",
        use_nag=True,
        nag_scale=5.5,
        context_windows="auto",
        control_video_is_precomputed=True,
    )
    assert "11" not in wf_ltx  # Core Canny skipped when control video is precomputed
    assert wf_ltx["16"]["inputs"]["image"] == ["10", 0]
    assert "19b" in wf_ltx and wf_ltx["19b"]["class_type"] == "NAGuidance"
    assert wf_ltx["19b"]["inputs"]["nag_scale"] == 5.5
    assert "19c" in wf_ltx and wf_ltx["19c"]["class_type"] == "LTXVContextWindows"
    assert wf_ltx["19c"]["inputs"]["model"] == ["19b", 0]

    # Short clip (<121f) with auto context windows omits LTXVContextWindows
    wf_ltx_short = workflows.build_ltx23_iclora_workflow(
        src_video_rel="src.mp4",
        ref_image_rel="kf.png",
        prompt_text="cinematic photoreal scene",
        negative_prompt="plastic",
        output_prefix="test_ltx_short",
        stage1_w=512,
        stage1_h=384,
        num_frames=81,
        fps=16.0,
        stage1_mode="dev",
        context_windows="auto",
    )
    assert "11" in wf_ltx_short and wf_ltx_short["11"]["class_type"] == "Canny"
    assert "19b" not in wf_ltx_short
    assert "19c" not in wf_ltx_short

    # Wan 2.2 VACE + NormalizeVideoLatentStart + WanContextWindowsManual (>81f) + Precomputed Depth
    wf_wan = workflows.build_wan_vace_workflow(
        input_video_rel="depth_ctrl.mp4",
        ref_image_rel="kf.png",
        output_prefix="test_wan",
        pos_prompt="cinematic photoreal scene",
        neg_prompt="cgi, flash",
        width=832,
        height=624,
        wan_length=85,
        fps=16.0,
        control_video_is_precomputed=True,
        normalize_latent_start=True,
        context_windows="auto",
    )
    assert "5" not in wf_wan  # Canny omitted
    # With pin_frame0=True, node "31" slices the precomputed depth stream ["4", 0] and "32" stitches it to "13"
    assert wf_wan["31"]["inputs"]["image"] == ["4", 0]
    assert wf_wan["13"]["inputs"]["control_video"] == ["32", 0]
    assert "16b" in wf_wan and wf_wan["16b"]["class_type"] == "NormalizeVideoLatentStart"
    assert wf_wan["17"]["inputs"]["samples"] == ["16b", 0]
    assert "79a" in wf_wan and wf_wan["79a"]["class_type"] == "WanContextWindowsManual"
    assert "79b" in wf_wan and wf_wan["79b"]["class_type"] == "WanContextWindowsManual"
    assert wf_wan["14"]["inputs"]["model"] == ["79a", 0]
    assert wf_wan["15"]["inputs"]["model"] == ["79b", 0]


def test_ws24_dojo_perceptual_qa_and_auto_pruning(tmp_path: Path):
    # Verify new Wave 2 matrix templates exist
    tpl_ids = set(dojo_engine.MATRIX_TEMPLATES.keys())
    assert "ltx_control_modality_showdown" in tpl_ids
    assert "ltx_distilled_nag_vs_dev" in tpl_ids

    src_mp4 = _make_synthetic_video(tmp_path / "src.mp4", n_frames=8)
    good_mp4 = _make_synthetic_video(tmp_path / "good.mp4", n_frames=8)
    bad_mp4 = _make_synthetic_video(tmp_path / "bad.mp4", n_frames=8, flash_first=True, noisy=True)

    # Fast deterministic metrics (neural IQA off for speed, then verify pyiqa separately)
    m_good = dojo_engine.compute_video_metrics(src_mp4, good_mp4, use_neural_iqa=False)
    m_bad = dojo_engine.compute_video_metrics(src_mp4, bad_mp4, use_neural_iqa=False)

    for key in ("flow_warp_error", "ssim_score", "opening_flash_delta", "local_quality_score"):
        assert key in m_good
        assert key in m_bad

    assert m_good["ssim_score"] > 0.85
    assert m_good["flow_warp_error"] < m_bad["flow_warp_error"]
    assert m_bad["opening_flash_delta"] > 45.0
    assert m_good["local_quality_score"] > m_bad["local_quality_score"]

    prune_good, _ = dojo_engine.should_auto_prune_trial("video", m_good, threshold=3.5)
    prune_bad, reason_bad = dojo_engine.should_auto_prune_trial("video", m_bad, threshold=3.5)
    assert prune_good is False
    assert prune_bad is True
    assert reason_bad

    # Verify real CPU pyiqa (MUSIQ + LPIPS) executes cleanly without GPU contention
    kf_a = tmp_path / "kf_a.png"
    kf_b = tmp_path / "kf_b.png"
    Image.fromarray(media.extract_frames_rgb(src_mp4)[0]).save(kf_a)
    Image.fromarray(media.extract_frames_rgb(good_mp4)[0]).save(kf_b)
    m_kf = dojo_engine.compute_keyframe_metrics(kf_a, kf_b, use_neural_iqa=True)
    assert "local_quality_score" in m_kf
    assert "musiq_score" in m_kf
    assert "lpips_distance" in m_kf
    assert 0.0 <= m_kf["musiq_score"] <= 100.0
    assert 0.0 <= m_kf["lpips_distance"] <= 1.5


def test_ws23_lora_trainer_configs_and_job_lifecycle(tmp_path: Path, monkeypatch):
    # 1. Verify ai-toolkit installation status probe against a synthetic trainer directory on clean checkouts
    fake_ait = tmp_path / "trainers" / "ai-toolkit"
    (fake_ait / ".venv" / "Scripts").mkdir(parents=True, exist_ok=True)
    (fake_ait / "run.py").write_text("# stub\n", encoding="utf-8")
    (fake_ait / ".venv" / "Scripts" / "python.exe").write_bytes(b"stub")
    monkeypatch.setattr(config, "AI_TOOLKIT_DIR", fake_ait)
    status = lora_trainer.get_trainer_status()
    assert status["ai_toolkit"]["installed"] is True
    assert status["ai_toolkit"]["python"] is not None

    # 2. Verify config generators
    cfg_flux = lora_trainer.build_ai_toolkit_config(
        run_name="apex_test",
        dataset_dir=tmp_path / "ds",
        output_dir=tmp_path / "out",
        target_model="flux2_dev",
        trigger_word="vdp_apex",
        steps=800,
        rank=16,
    )
    proc = cfg_flux["config"]["process"][0]
    assert proc["type"] == "diffusion_trainer"
    assert proc["model"]["arch"] == "flux2"
    assert proc["train"]["disable_sampling"] is True

    cfg_qwen = lora_trainer.build_ai_toolkit_config(
        run_name="qwen_test",
        dataset_dir=tmp_path / "ds",
        output_dir=tmp_path / "out",
        target_model="qwen_edit_2511",
        trigger_word="vdp_apex",
    )
    assert cfg_qwen["config"]["process"][0]["model"]["arch"] == "qwen_image_edit_plus"

    toml_txt = lora_trainer.build_musubi_dataset_toml(tmp_path / "ds", resolution=768)
    assert "resolution = [768, 768]" in toml_txt

    # 3. End-to-end API + JobManager train_lora flow with isolated DB & mocked subprocess
    test_db = tmp_path / "videepo_w2.db"
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", test_db)
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    fake_comfy_loras = tmp_path / "comfy_loras"
    fake_comfy_loras.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "DEFAULT_COMFY_LORAS_DIR", fake_comfy_loras)
    db.init_db()

    vram_flush_calls = []

    async def _fake_free_memory(*args, **kwargs):
        vram_flush_calls.append(True)
        return True

    def _fake_run_lora_training(
        job_dir: Path,
        dataset_info: dict,
        target_model: str = "flux2_dev",
        steps: int = 1000,
        rank: int = 16,
        learning_rate: float = 1e-4,
        resolution: int = 1024,
        progress_cb=None,
        cancel_event=None,
        owner_user_id: str = "usr_admin",
        **_extra,
    ):
        assert dataset_info["image_count"] == 1
        assert len(list((job_dir / "dataset").glob("*.txt"))) == 1
        if progress_cb:
            progress_cb(steps, steps, f"ai-toolkit {steps}/{steps} · loss=0.042")
        out_dir = fake_comfy_loras / "videepo"
        out_dir.mkdir(parents=True, exist_ok=True)
        lora_file = out_dir / f"{dataset_info['slug']}_{target_model}.safetensors"
        lora_file.write_bytes(b"FAKE_SAFETENSORS_" * 200)
        return {
            "installed_path": str(lora_file),
            "lora_filename": f"videepo/{lora_file.name}",
            "is_image_lora": target_model in lora_trainer.IMAGE_LORA_MODELS,
            "trigger": dataset_info["trigger"],
            "trainer": "ai_toolkit",
            "target_model": target_model,
            "image_count": dataset_info["image_count"],
        }

    monkeypatch.setattr(lora_trainer, "run_lora_training", _fake_run_lora_training)

    with TestClient(app) as client:
        # Patch ComfyClient.free_vram on the live job_manager
        from backend.app.comfy_client import ComfyClient

        monkeypatch.setattr(ComfyClient, "free_vram", AsyncMock(side_effect=_fake_free_memory))

        # Verify health includes wave2 block (force=true bypasses 15s health cache so monkeypatched AI_TOOLKIT_DIR is reflected)
        hr = client.get("/api/v1/system/health?force=true")
        assert hr.status_code == 200
        hdata = hr.json()
        assert "wave2" in hdata
        assert isinstance(hdata["wave2"]["depth_anything_v2_onnx"]["model_cached"], bool)
        assert hdata["wave2"]["dojo_perceptual_qa"]["pyiqa_available"] is True
        assert hdata["wave2"]["lora_trainers"]["ai_toolkit"]["installed"] is True

        # Create project & verify control_mode persistence
        pr = client.post("/api/v1/projects", json={"name": "Wave2 Test", "control_mode": "depth"})
        assert pr.status_code == 200
        proj = pr.json()
        assert proj["control_mode"] == "depth"

        pr_upd = client.patch(f"/api/v1/projects/{proj['id']}", json={"control_mode": "canny_depth"})
        assert pr_upd.status_code == 200
        assert pr_upd.json()["control_mode"] == "canny_depth"

        # Create Character + Form + upload Target Bank image
        cr = client.post(
            f"/api/v1/projects/{proj['id']}/characters",
            json={
                "name": "Commander Apex",
                "initial_form_name": "Primary",
                "initial_form_type": "primary",
                "target_description": "photorealistic armored guardian with cybernetic plating",
            },
        )
        assert cr.status_code == 200
        form_id = cr.json()["form_id"]

        img_path = tmp_path / "target_ref.png"
        Image.new("RGB", (256, 256), color=(110, 80, 70)).save(img_path)
        with img_path.open("rb") as fh:
            ur = client.post(
                f"/api/v1/character-forms/{form_id}/media/upload",
                data={"bank": "target", "view_angle": "three_quarter"},
                files={"file": ("target_ref.png", fh, "image/png")},
            )
        assert ur.status_code == 200

        # Queue 1-click LoRA training job
        tr = client.post(
            f"/api/v1/character-forms/{form_id}/train-lora?project_id={proj['id']}",
            json={"target_model": "flux2_dev", "steps": 250, "rank": 16, "auto_bind": True},
        )
        assert tr.status_code == 200
        job_id = tr.json()["job"]["id"]
        assert tr.json()["trainer"] == "ai_toolkit"

        # Wait for JobManager background worker to complete the mocked training job
        deadline = time.time() + 10.0
        final_job = None
        while time.time() < deadline:
            jr = client.get(f"/api/v1/projects/{proj['id']}/jobs")
            jobs = jr.json()
            match = next((j for j in jobs if j["id"] == job_id), None)
            if match and match["status"] in ("completed", "failed"):
                final_job = match
                break
            time.sleep(0.1)

        assert final_job is not None
        assert final_job["status"] == "completed", final_job.get("error_message")
        assert len(vram_flush_calls) >= 1

        # Verify auto-bind updated character_forms.lora_flux_name and lora_trigger
        bible = client.get(f"/api/v1/projects/{proj['id']}/characters").json()
        f_after = bible["characters"][0]["forms"][0]
        assert f_after["lora_flux_name"] is not None
        assert f_after["lora_flux_name"].startswith("videepo/")
        assert f_after["lora_flux_name"].endswith(".safetensors")
        assert f_after["lora_trigger"].startswith("vdp_")


def test_ws25_dojo_refine_trial_with_director_critique(tmp_path: Path, monkeypatch):
    """Verify branching a Dojo Hill-Climb from an existing trial with director_feedback:
    - 0s parent MP4 reuse on Iter 1 (never touches Swimlane 3)
    - 8-frame dense comparison sheet when director_feedback is set
    - Never early-stops on Iter 1 before testing a fix
    - Applies anchor_mode upgrade + automatic seed variation when lock_seed=False
    - Does not pollute global dojo_lessons Playbook with shot-specific critique text
    """
    from backend.app import astra_client
    from backend.app.job_queue import JobManager

    test_db = tmp_path / "videepo_refine.db"
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", test_db)
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setenv("VIDEEPO_DISABLE_PYIQA", "1")
    db.init_db()

    monkeypatch.setattr(astra_client, "check_astra_health", AsyncMock(return_value={"available": True}))

    render_calls = []

    async def _fake_render_video(self, proj, ch, model_id, params, prompt_app, neg_app, out_file, job_id, override_ref_kf_path=None):
        render_calls.append({"model_id": model_id, "params": dict(params), "neg": neg_app})
        _make_synthetic_video(out_file, n_frames=8)
        return 1.25

    astra_calls = []

    async def _fake_judge_trial(**kwargs):
        astra_calls.append(kwargs)
        sheet_im = Image.open(kwargs["comparison_sheet"])
        sheet_w = sheet_im.size[0]
        sheet_im.close()
        call_idx = len(astra_calls)
        if call_idx == 1:
            # Even if stop_recommended=True on Iter 1, refine run MUST still run Iter 2 fix!
            assert kwargs["director_feedback"] == "Extra robot limb mid-clip"
            assert kwargs["lock_seed"] is False
            assert sheet_w >= 1900  # 8 dense frames * 240px + padding
            return {
                "winner": "candidate",
                "candidate_scores": {
                    "photorealism": 7.5,
                    "structure_fidelity": 6.0,
                    "character_consistency": 7.5,
                    "artifact_freedom": 4.5,
                    "temporal_stability": 7.0,
                },
                "weighted_score": 6.4,
                "primary_defect": "extra robot limb mid-clip",
                "critique": "Parent has extra limb mid-clip.",
                "stop_recommended": True,
                "next_proposal": {
                    "hypothesis": "Eliminate extra limb via stronger negative prompt and fresh seed",
                    "neg_prompt_append": "extra limb, extra arm, duplicate limbs",
                },
            }
        # Iter 2: candidate fixed the defect and beats critiqued parent
        assert kwargs["champion_context"] is not None
        assert kwargs["director_feedback"] == "Extra robot limb mid-clip"
        assert sheet_w >= 1900
        return {
            "winner": "candidate",
            "candidate_scores": {
                "photorealism": 8.0,
                "structure_fidelity": 8.2,
                "character_consistency": 8.0,
                "artifact_freedom": 8.5,
                "temporal_stability": 8.0,
            },
            "weighted_score": 8.15,
            "primary_defect": "none",
            "critique": "Extra limb eliminated cleanly.",
            "stop_recommended": True,
            "next_proposal": {"hypothesis": "Done"},
        }

    monkeypatch.setattr(JobManager, "_render_dojo_video_for_chunk", _fake_render_video)
    monkeypatch.setattr(astra_client, "astra_judge_dojo_trial", _fake_judge_trial)

    with TestClient(app) as client:
        pr = client.post("/api/v1/projects", json={"name": "Refine Test"}).json()
        pid = pr["id"]
        work_dir = Path(pr["work_dir"])
        work_dir.mkdir(parents=True, exist_ok=True)

        # Seed 1 chunk + source video + a completed parent Matrix trial
        cid = db.new_id("chk")
        src_mp4 = _make_synthetic_video(work_dir / "src_0005.mp4", n_frames=8)
        parent_mp4 = _make_synthetic_video(work_dir / "parent_hybrid_0005.mp4", n_frames=8)
        now = db.utc_now()
        parent_sid = db.new_id("dojo")
        parent_tid = db.new_id("dtl")
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO chunks (
                    id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                    start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                    source_clip_av_path, params_json
                ) VALUES (?, ?, 5, 5, 0, 1, 0.0, 2.0, 2.0, 30, 33, 33, ?, '{}')
                """,
                (cid, pid, str(src_mp4)),
            )
            conn.execute(
                """
                INSERT INTO dojo_sessions (
                    id, project_id, name, stage, mode, chunk_ids_json, config_json,
                    status, champion_trial_id, astra_calls_used, summary_json, created_at
                ) VALUES (?, ?, 'Parent Matrix', 'video', 'matrix_sweep', ?, '{}', 'completed', ?, 1, '{}', ?)
                """,
                (parent_sid, pid, f'["{cid}"]', parent_tid, now),
            )
            conn.execute(
                """
                INSERT INTO dojo_trials (
                    id, session_id, iteration_index, variant_label, stage, model_id,
                    params_json, prompt_append, neg_prompt_append, outputs_json,
                    render_seconds, local_metrics_json, astra_scores_json, weighted_score,
                    decision, hypothesis, astra_critique, created_at
                ) VALUES (?, ?, 3, 'C: LTX-2.3 Depth+Canny Hybrid', 'video', 'ltx23',
                    '{"seed": 42, "control_mode": "canny_depth", "anchor_mode": "start_only"}',
                    '', '', ?, 45.0, '{}', '{}', 7.29, 'matrix_winner', '', '', ?)
                """,
                (parent_tid, parent_sid, f'[{{"chunk_id": "{cid}", "chunk_index": 5, "output_path": "{str(parent_mp4).replace(chr(92), "/")}"}}]', now),
            )

        # Launch Refine Hill-Climb branched from parent_tid
        rr = client.post(
            f"/api/v1/projects/{pid}/dojo/sessions",
            json={
                "stage": "video",
                "mode": "hill_climb",
                "chunk_ids": [cid],
                "video_model_id": "ltx23",
                "max_iterations": 2,
                "lock_seed": False,
                "seed_source": "trial",
                "seed_trial_id": parent_tid,
                "director_feedback": "Extra robot limb mid-clip",
                "anchor_mode": "start_end",
                "auto_prune_broken": False,
            },
        )
        assert rr.status_code == 200, rr.text
        new_sid = rr.json()["session"]["id"]

        # Wait for refine session to complete
        deadline = time.time() + 10.0
        final_sess = None
        while time.time() < deadline:
            s_res = client.get(f"/api/v1/dojo/sessions/{new_sid}").json()
            if s_res["status"] in ("completed", "failed"):
                final_sess = s_res
                break
            time.sleep(0.1)

        assert final_sess is not None
        assert final_sess["status"] == "completed", final_sess.get("error_message")
        assert len(final_sess["trials"]) == 2

        # Iter 1 reused parent MP4 in 0.0s; only Iter 2 triggered a GPU render!
        assert final_sess["trials"][0]["render_seconds"] == 0.0
        assert "Critiqued Parent" in final_sess["trials"][0]["variant_label"]
        assert len(render_calls) == 1
        assert render_calls[0]["params"]["control_mode"] == "canny_depth"
        assert render_calls[0]["params"]["anchor_mode"] == "start_end"
        assert render_calls[0]["params"]["seed"] != 42  # Escaped seed=42 basin!
        assert "extra limb" in render_calls[0]["neg"].lower()
        assert final_sess["trials"][1]["decision"] == "champion"
        assert final_sess["champion_trial_id"] == final_sess["trials"][1]["id"]

        # Verify shot-specific critique did not pollute dojo_lessons Playbook
        pb = client.get(f"/api/v1/projects/{pid}/dojo/playbook").json()["lessons"]
        for les in pb:
            assert "extra robot limb" not in les["summary"].lower()


def test_ws26_dojo_astra_source_preflight_and_matrix_unlocked_seed(tmp_path: Path, monkeypatch):
    """Verify Dojo Pre-Flight Astra Source Analysis replaces a poisoned local VLM prompt
    BEFORE Trial 1 renders, skips already-Astra-analyzed chunks unless forced, and
    verifies Matrix Sweep with lock_seed=False generates fresh non-42 seeds."""
    from backend.app import astra_client
    from backend.app.job_queue import JobManager

    test_db = tmp_path / "videepo_preflight.db"
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", test_db)
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setenv("VIDEEPO_DISABLE_PYIQA", "1")
    db.init_db()

    monkeypatch.setattr(astra_client, "check_astra_health", AsyncMock(return_value={"available": True}))

    preflight_calls = []

    async def _fake_run_astra_json(prompt, schema, image_paths, **kwargs):
        preflight_calls.append(prompt)
        return {
            "scene_type": "character_shot",
            "scene_description": "A luminous cryo capsule stands center-frame in a dark metallic chamber.",
            "lighting_and_setting": "Dark industrial laboratory with cyan pod glow and amber energy arcs.",
            "matched_characters": [],
            "unregistered_characters": [],
            "camera_motion": "static",
            "motion_description": "A full purple metallic robot steps into foreground right and reaches one arm toward the pod.",
            "motion_intensity": "moderate",
            "mid_chunk_entrances": [
                {"label": "Purple Robot", "description": "Full purple armored robot entering from foreground right with two normal arms."}
            ],
            "recommended_keyframe_offset": 0,
            "keyframe_reason": "Frame 0 is clean.",
            "director_notes": "Preserve two-armed robot silhouette cleanly.",
        }

    rendered_records = []

    async def _fake_render_video(self, proj, ch, model_id, params, prompt_app, neg_app, out_file, job_id, override_ref_kf_path=None):
        with db.db_conn() as conn:
            an = conn.execute("SELECT model_used, recommended_video_prompt FROM chunk_analyses WHERE chunk_id = ?", (ch["id"],)).fetchone()
        rendered_records.append(
            {
                "seed": params.get("seed"),
                "model_used": an["model_used"] if an else None,
                "rec_vprompt": an["recommended_video_prompt"] if an else "",
            }
        )
        _make_synthetic_video(out_file, n_frames=8)
        return 1.0

    async def _fake_judge_matrix(**kwargs):
        labels = [v["label"] for v in kwargs["variant_summaries"]]
        return {
            "winner_label": labels[0],
            "rankings": [
                {
                    "label": lbl,
                    "scores": {
                        "photorealism": 8.0,
                        "structure_fidelity": 8.0,
                        "character_consistency": 8.0,
                        "artifact_freedom": 8.0,
                        "temporal_stability": 8.0,
                    },
                    "strengths": "Clean anatomy",
                    "weaknesses": "None",
                }
                for lbl in labels
            ],
            "overall_summary": "All clean",
        }

    monkeypatch.setattr(astra_client, "run_astra_json", _fake_run_astra_json)
    monkeypatch.setattr(JobManager, "_render_dojo_video_for_chunk", _fake_render_video)
    monkeypatch.setattr(astra_client, "astra_judge_dojo_matrix", _fake_judge_matrix)

    with TestClient(app) as client:
        pr = client.post("/api/v1/projects", json={"name": "Preflight Test"}).json()
        pid = pr["id"]
        work_dir = Path(pr["work_dir"])
        work_dir.mkdir(parents=True, exist_ok=True)

        cid = db.new_id("chk")
        src_mp4 = _make_synthetic_video(work_dir / "src_0005.mp4", n_frames=8)
        src_kf = work_dir / "kf_0005.png"
        Image.new("RGB", (240, 180), (40, 60, 90)).save(src_kf)
        now = db.utc_now()
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO chunks (
                    id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                    start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                    source_clip_av_path, source_keyframe_path, params_json
                ) VALUES (?, ?, 5, 5, 0, 1, 0.0, 2.0, 2.0, 30, 33, 33, ?, ?, '{}')
                """,
                (cid, pid, str(src_mp4), str(src_kf)),
            )
            # Seed a poisoned local Qwen3-VL analysis saying "a purple robotic arm enters"
            conn.execute(
                """
                INSERT INTO chunk_analyses (
                    id, chunk_id, project_id, status, scene_type, scene_description,
                    lighting_and_setting, recommended_prompt, recommended_neg_prompt, use_grounded_prompt,
                    camera_motion, motion_description, motion_intensity, mid_chunk_entrances_json,
                    recommended_video_prompt, recommended_video_neg_prompt, use_grounded_video_prompt,
                    video_advisory, model_used, analyzed_at
                ) VALUES (?, ?, ?, 'completed', 'character_shot', 'pod', 'dark', 'p', 'n', 1,
                    'static', 'A purple robotic arm enters from the right.', 'moderate', '[]',
                    'A purple robotic arm enters from the right.', 'neg', 1, '', 'qwen3-vl:32b-instruct-q8_0', ?)
                """,
                (db.new_id("anl"), cid, pid, now),
            )

        # Launch Matrix Sweep with astra_source_preflight=True and lock_seed=False
        rr = client.post(
            f"/api/v1/projects/{pid}/dojo/sessions",
            json={
                "stage": "video",
                "mode": "matrix_sweep",
                "chunk_ids": [cid],
                "matrix_template_id": "ltx_control_modality_showdown",
                "lock_seed": False,
                "astra_source_preflight": True,
            },
        )
        assert rr.status_code == 200, rr.text
        sid = rr.json()["session"]["id"]

        deadline = time.time() + 10.0
        final_sess = None
        while time.time() < deadline:
            s_res = client.get(f"/api/v1/dojo/sessions/{sid}").json()
            if s_res["status"] in ("completed", "failed"):
                final_sess = s_res
                break
            time.sleep(0.1)

        assert final_sess is not None
        assert final_sess["status"] == "completed", final_sess.get("error_message")
        assert len(preflight_calls) == 1
        assert final_sess["summary"]["preflight_chunks"] == [5]
        # 1 preflight call + 1 matrix judge call = 2 total Astra calls
        assert final_sess["astra_calls_used"] == 2
        assert len(rendered_records) == 3
        for rec in rendered_records:
            assert rec["model_used"] == astra_client.ASTRA_MODEL_ID
            assert "full purple metallic robot" in rec["rec_vprompt"].lower()
            assert "purple robotic arm enters" not in rec["rec_vprompt"].lower()
            assert rec["seed"] != 42  # lock_seed=False actually used fresh seeds!
        assert len({r["seed"] for r in rendered_records}) == 3  # Distinct seeds across variants

        # Second run with astra_source_preflight=True & force=False skips already-Astra chunk (0 extra preflight calls!)
        rr2 = client.post(
            f"/api/v1/projects/{pid}/dojo/sessions",
            json={
                "stage": "video",
                "mode": "matrix_sweep",
                "chunk_ids": [cid],
                "matrix_template_id": "ltx_control_modality_showdown",
                "lock_seed": True,
                "astra_source_preflight": True,
                "force_source_preflight": False,
            },
        )
        assert rr2.status_code == 200
        sid2 = rr2.json()["session"]["id"]
        deadline = time.time() + 10.0
        while time.time() < deadline:
            s2 = client.get(f"/api/v1/dojo/sessions/{sid2}").json()
            if s2["status"] in ("completed", "failed"):
                assert s2["status"] == "completed"
                assert len(preflight_calls) == 1  # Skipped!
                assert s2["astra_calls_used"] == 1
                break
            time.sleep(0.1)


def test_ws27_vllm_openai_client_sleep_concurrency_and_guards(tmp_path: Path, monkeypatch):
    """Verify:
    1) VisionClient OpenAI-compatible vLLM path (check_health + sleep/wake + prefix-cache-ordered multimodal payload)
    2) QueueAnalysis preserve_astra_analyses=True skips Astra chunks on mode='all'
    3) Scene-aware concurrent analyze wave runs distinct scene_indexes concurrently while keeping same-scene sequential
    4) Autopilot cinema_qa calls astra_client.check_astra_health() (not non-existent check_astra_status)
    """
    import httpx
    from backend.app import astra_client, vision as vision_mod
    from backend.app.comfy_client import ComfyClient

    # 1) VisionClient OpenAI-compatible vLLM transport + Sleep/Wake test
    requests_seen = []
    sleeping_state = {"is_sleeping": True}

    def _mock_handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        requests_seen.append((req.method, path))
        if path == "/api/tags":
            return httpx.Response(404)
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen3-vl-32b-nvfp4"}]})
        if path == "/is_sleeping":
            return httpx.Response(200, json={"is_sleeping": sleeping_state["is_sleeping"]})
        if path == "/wake_up":
            sleeping_state["is_sleeping"] = False
            return httpx.Response(200, json={"ok": True})
        if path == "/sleep":
            sleeping_state["is_sleeping"] = True
            return httpx.Response(200, json={"ok": True})
        if path == "/v1/chat/completions":
            body = req.read().decode("utf-8")
            assert "qwen3-vl-32b-nvfp4" in body
            assert "data:image/jpeg;base64," in body
            assert '"type": "json_object"' in body or '"type":"json_object"' in body
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    '{"scene_type":"character_shot","scene_description":"Ranger in jungle.",'
                                    '"lighting_and_setting":"Daylight canopy.","matched_characters":[],'
                                    '"unregistered_characters":[],"camera_motion":"static_locked",'
                                    '"motion_description":"Static shot.","motion_intensity":"minimal","mid_chunk_entrances":[]}'
                                )
                            }
                        }
                    ]
                },
            )
        return httpx.Response(404)

    orig_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(_mock_handler)
    monkeypatch.setattr(config, "VLLM_VISION_CONTAINER", "")
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **kw: orig_async_client(transport=transport, **{k: v for k, v in kw.items() if k != "transport"}))

    async def _run_client_checks():
        vc = vision_mod.VisionClient("http://127.0.0.1:11434", "qwen3-vl:32b-instruct-q8_0")
        h = await vc.check_health()
        assert h["online"] is True
        assert h["provider"] == "vllm"
        assert h["served_model"] == "qwen3-vl-32b-nvfp4"
        assert h["sleep_mode_supported"] is True
        assert h["sleeping"] is True

        assert await vc.ensure_awake() is True
        assert sleeping_state["is_sleeping"] is False

        kf = tmp_path / "kf_vllm.png"
        Image.new("RGB", (128, 128), (50, 80, 60)).save(kf)
        res = await vc.analyze_keyframe(keyframe_path=kf, sheets=[], quality="fast")
        assert res["scene_type"] == "character_shot"
        assert res["scene_description"] == "Ranger in jungle."

        await vc.unload_vram()
        assert sleeping_state["is_sleeping"] is True

    asyncio.run(_run_client_checks())
    assert ("POST", "/wake_up") in requests_seen
    assert ("POST", "/v1/chat/completions") in requests_seen
    assert ("POST", "/sleep") in requests_seen

    # 2) Preserve Astra analyses + scene-aware concurrent wave execution
    monkeypatch.setattr(httpx, "AsyncClient", orig_async_client)
    test_db = tmp_path / "videepo_vllm_wave.db"
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", test_db)
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(config, "DEFAULT_VISION_CONCURRENCY", 3)
    db.init_db()

    monkeypatch.setattr(ComfyClient, "free_vram", AsyncMock(return_value=True))
    monkeypatch.setattr(
        vision_mod.VisionClient,
        "check_health",
        AsyncMock(return_value={"online": True, "provider": "vllm", "served_model": "qwen3-vl-32b-nvfp4", "sleeping": False}),
    )
    monkeypatch.setattr(vision_mod.VisionClient, "ensure_awake", AsyncMock(return_value=True))
    monkeypatch.setattr(vision_mod.VisionClient, "unload_vram", AsyncMock(return_value=None))

    in_flight = 0
    max_in_flight = 0
    seen_order = []

    async def _slow_analyze(self, keyframe_path, **kwargs):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        seen_order.append(Path(keyframe_path).name)
        await asyncio.sleep(0.15)
        in_flight -= 1
        return {
            "scene_type": "empty_environment",
            "scene_description": f"Analyzed {Path(keyframe_path).name}",
            "lighting_and_setting": "Daylight",
            "recommended_sheets": [],
            "unregistered_characters": [],
            "camera_motion": "static_locked",
            "motion_description": "Static",
            "motion_intensity": "minimal",
            "mid_chunk_entrances": [],
        }

    monkeypatch.setattr(vision_mod.VisionClient, "analyze_keyframe", _slow_analyze)

    with TestClient(app) as client:
        pr = client.post("/api/v1/projects", json={"name": "vLLM Concurrency Test"}).json()
        pid = pr["id"]
        work_dir = Path(pr["work_dir"])
        work_dir.mkdir(parents=True, exist_ok=True)
        now = db.utc_now()

        # Create 4 chunks:
        #   chunk 0 (scene 0) -> already Astra-analyzed (must be preserved on mode='all'!)
        #   chunk 1 (scene 1, sub 0)
        #   chunk 2 (scene 1, sub 1) -> same scene as chunk 1 (must NOT run concurrently with chunk 1!)
        #   chunk 3 (scene 2, sub 0) -> distinct scene (runs concurrently with chunk 1!)
        #   chunk 4 (scene 3, sub 0) -> distinct scene (runs concurrently with chunk 1 & 3!)
        chunk_specs = [(0, 0, 0), (1, 1, 0), (2, 1, 1), (3, 2, 0), (4, 3, 0)]
        cids = {}
        with db.db_conn() as conn:
            for cidx, sidx, sub in chunk_specs:
                cid = db.new_id("chk")
                cids[cidx] = cid
                kf = work_dir / f"kf_{cidx:04d}.png"
                Image.new("RGB", (64, 64), (30 + cidx * 20, 60, 90)).save(kf)
                conn.execute(
                    """
                    INSERT INTO chunks (
                        id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                        start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                        source_keyframe_path, params_json
                    ) VALUES (?, ?, ?, ?, ?, 1, 0.0, 1.0, 1.0, 16, 17, 17, ?, '{}')
                    """,
                    (cid, pid, cidx, sidx, sub, str(kf)),
                )
            # Mark chunk 0 as already analyzed by GPT-6.3 Astra
            conn.execute(
                """
                INSERT INTO chunk_analyses (
                    id, chunk_id, project_id, status, scene_type, scene_description,
                    lighting_and_setting, recommended_prompt, recommended_neg_prompt, use_grounded_prompt,
                    camera_motion, motion_description, motion_intensity, mid_chunk_entrances_json,
                    recommended_video_prompt, recommended_video_neg_prompt, use_grounded_video_prompt,
                    video_advisory, model_used, analyzed_at
                ) VALUES (?, ?, ?, 'completed', 'character_shot', 'Astra gold', 'gold', 'p', 'n', 1,
                    'static_locked', 'm', 'minimal', '[]', 'vp', 'vn', 1, '', ?, ?)
                """,
                (db.new_id("anl"), cids[0], pid, astra_client.ASTRA_MODEL_ID, now),
            )

        qr = client.post(f"/api/v1/projects/{pid}/jobs/analyze", json={"mode": "all", "preserve_astra_analyses": True})
        assert qr.status_code == 200
        qdata = qr.json()
        assert qdata["skipped_astra_count"] == 1
        assert qdata["queued_count"] == 4

        deadline = time.time() + 10.0
        while time.time() < deadline:
            jobs = client.get(f"/api/v1/projects/{pid}/jobs").json()
            if all(j["status"] in ("completed", "failed") for j in jobs):
                break
            time.sleep(0.1)

        jobs = client.get(f"/api/v1/projects/{pid}/jobs").json()
        assert len(jobs) == 4
        assert all(j["status"] == "completed" for j in jobs), [j.get("error_message") for j in jobs]
        # Distinct scenes 1, 2, 3 executed concurrently in Wave 1!
        assert max_in_flight == 3
        # Chunk 2 (scene 1, sub 1) waited until Wave 2 (after chunk 1 finished)!
        assert seen_order.index("kf_0001.png") < seen_order.index("kf_0002.png")
        assert seen_order[-1] == "kf_0002.png"

        # Chunk 0's Astra analysis remained untouched!
        with db.db_conn() as conn:
            an0 = conn.execute("SELECT model_used, scene_description FROM chunk_analyses WHERE chunk_id = ?", (cids[0],)).fetchone()
            assert an0["model_used"] == astra_client.ASTRA_MODEL_ID
            assert an0["scene_description"] == "Astra gold"


def test_ws28_chunk_coalesce_and_manual_merge(tmp_path: Path, monkeypatch):
    """Verify Idea 1 (non-destructive sub-chunk coalescing) and Idea 2 (manual adjacent chunk merge)."""
    import json
    import subprocess
    from backend.app import media as media_mod

    test_db = tmp_path / "videepo_coalesce.db"
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", test_db)
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    db.init_db()

    # Build a real 20s 16fps synthetic source video for real FFmpeg re-cutting
    src_mp4 = tmp_path / "source_episode.mp4"
    ffmpeg = media_mod.find_ffmpeg()
    proc = subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=320x240:rate=16:duration=20",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(src_mp4),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    with TestClient(app) as client:
        pr = client.post("/api/v1/projects", json={"name": "Coalesce Test", "width": 320, "height": 240, "effective_fps": 16.0, "max_chunk_frames": 81}).json()
        pid = pr["id"]
        work_dir = Path(pr["work_dir"])
        (work_dir / "chunks").mkdir(parents=True, exist_ok=True)
        (work_dir / "source_keyframes").mkdir(parents=True, exist_ok=True)
        now = db.utc_now()

        # Seed 8 chunks:
        #   Scene 0 (unrendered, 4x48f = 192f) -> under 161f cap, balanced DP yields [0,1] (96f) + [2,3] (96f)
        #   Scene 1 (rendered, 2x32f = 64f)    -> LOCKED, must stay untouched and remap merge [4,5] -> [2,3]
        #   Scene 2 & Scene 3 (unrendered, 32f each) -> manually merged across scene boundary in Idea 2
        specs = [
            (0, 0, 0, 4, 0.0, 3.0, 48, "Hello"),
            (1, 0, 1, 4, 3.0, 6.0, 48, "Vanguards"),
            (2, 0, 2, 4, 6.0, 9.0, 48, "engage!"),
            (3, 0, 3, 4, 9.0, 12.0, 48, ""),
            (4, 1, 0, 2, 12.0, 14.0, 32, "Locked A"),
            (5, 1, 1, 2, 14.0, 16.0, 32, "Locked B"),
            (6, 2, 0, 1, 16.0, 18.0, 32, "False cut A"),
            (7, 3, 0, 1, 18.0, 20.0, 32, "False cut B"),
        ]
        cids = {}
        with db.db_conn() as conn:
            conn.execute(
                "UPDATE projects SET source_video_path = ?, source_mode = 'file' WHERE id = ?",
                (str(src_mp4), pid),
            )
            # Characters + 2 forms for form-union verification
            chr_id = db.new_id("chr")
            frm_a = db.new_id("frm")
            frm_b = db.new_id("frm")
            conn.execute(
                "INSERT INTO characters (id, series_name, name, faction, notes, created_at, updated_at) VALUES (?, 'Test', 'Hero', '', '', ?, ?)",
                (chr_id, now, now),
            )
            conn.execute(
                "INSERT INTO character_forms (id, character_id, name, form_type, created_at, updated_at) VALUES (?, ?, 'Form A', 'primary', ?, ?)",
                (frm_a, chr_id, now, now),
            )
            conn.execute(
                "INSERT INTO character_forms (id, character_id, name, form_type, created_at, updated_at) VALUES (?, ?, 'Form B', 'transformation', ?, ?)",
                (frm_b, chr_id, now, now),
            )

            for cidx, sidx, sub_i, sub_n, s_sec, e_sec, nf, dlg in specs:
                cid = db.new_id("chk")
                cids[cidx] = cid
                kf_p = work_dir / "source_keyframes" / f"chunk_{cidx:04d}_src.png"
                Image.new("RGB", (64, 64), (20 + cidx * 20, 40, 80)).save(kf_p)
                conn.execute(
                    """
                    INSERT INTO chunks (
                        id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                        start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                        source_keyframe_path, dialogue_text, dialogue_segments_json, params_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '{}')
                    """,
                    (
                        cid, pid, cidx, sidx, sub_i, sub_n,
                        s_sec, e_sec, e_sec - s_sec, nf,
                        media_mod.next_wan_4n_plus_1(nf),
                        media_mod.next_ltx_8n_plus_1(nf),
                        str(kf_p), dlg, json.dumps([{"text": dlg}] if dlg else []),
                    ),
                )

            # Tag forms on chunk 0 (frm_a) and chunk 1 (frm_b) -> must union onto chunk 0
            conn.execute("INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, 1)", (cids[0], frm_a))
            conn.execute("INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, 1)", (cids[1], frm_b))

            # Keyframe takes on chunk 0 (active v1) and chunk 1 (active v1 -> must re-home to chunk 0 as inactive v2)
            kf0_file = work_dir / "kf_lead.png"
            kf1_file = work_dir / "kf_abs.png"
            Image.new("RGB", (64, 64), (255, 0, 0)).save(kf0_file)
            Image.new("RGB", (64, 64), (0, 255, 0)).save(kf1_file)
            kf0_id = db.new_id("kf")
            kf1_id = db.new_id("kf")
            conn.execute(
                "INSERT INTO keyframe_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) VALUES (?, ?, 1, 'flux2_dev', ?, 1, ?)",
                (kf0_id, cids[0], str(kf0_file), now),
            )
            conn.execute(
                "INSERT INTO keyframe_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) VALUES (?, ?, 1, 'flux2_dev', ?, 1, ?)",
                (kf1_id, cids[1], str(kf1_file), now),
            )

            # Sighting on absorbed chunk 1 -> must re-point to chunk 0
            s1_id = db.new_id("sgt")
            conn.execute(
                "INSERT INTO character_sightings (id, project_id, chunk_id, chunk_index, crop_path, label, created_at) VALUES (?, ?, ?, 1, ?, 'Hero', ?)",
                (s1_id, pid, cids[1], str(kf1_file), now),
            )

            # look_ref_chunk_id on chunk 5 pointing to absorbed chunk 1 -> must re-point to chunk 0
            conn.execute("UPDATE chunks SET look_ref_chunk_id = ? WHERE id = ?", (cids[1], cids[5]))

            # Rendered video takes on Scene 1 (chunks 4 and 5) + a Merge referencing them
            vt4_id = db.new_id("vid")
            vt5_id = db.new_id("vid")
            conn.execute(
                "INSERT INTO video_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) VALUES (?, ?, 1, 'ltx23', ?, 1, ?)",
                (vt4_id, cids[4], str(src_mp4), now),
            )
            conn.execute(
                "INSERT INTO video_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) VALUES (?, ?, 1, 'ltx23', ?, 1, ?)",
                (vt5_id, cids[5], str(src_mp4), now),
            )
            merge_id = db.new_id("mrg")
            conn.execute(
                """
                INSERT INTO merges (id, project_id, name, chunk_indices_json, video_take_ids_json, is_contiguous, rendered_path, source_ref_path, duration_sec, created_at)
                VALUES (?, ?, 'Rendered Span', '[4, 5]', ?, 1, ?, ?, 4.0, ?)
                """,
                (merge_id, pid, json.dumps([vt4_id, vt5_id]), str(src_mp4), str(src_mp4), now),
            )

        # 1) Dry-run preview
        prev = client.post(f"/api/v1/projects/{pid}/chunks/coalesce-preview", json={"new_max_chunk_frames": 161})
        assert prev.status_code == 200, prev.text
        pd = prev.json()
        assert pd["before_chunk_count"] == 8
        assert pd["after_chunk_count"] == 6
        assert pd["chunks_eliminated"] == 2
        assert pd["scenes_coalesced"] == 1
        assert pd["scenes_locked_rendered"] == 1
        assert pd["locked_scene_indices"] == [1]
        # Balanced DP split [48,48,48,48] under 161f into [48+48=96] + [48+48=96]
        assert [g["chunk_indices"] for g in pd["groups"]] == [[0, 1], [2, 3]]
        assert [g["after_frames"] for g in pd["groups"]] == [96, 96]

        # 2) Apply Coalesce
        ap = client.post(
            f"/api/v1/projects/{pid}/chunks/coalesce",
            json={"new_max_chunk_frames": 161, "auto_reanalyze_modified": False},
        )
        assert ap.status_code == 200, ap.text
        ad = ap.json()
        assert ad["before_chunk_count"] == 8
        assert ad["after_chunk_count"] == 6
        assert ad["chunks_eliminated"] == 2
        assert ad["merges_remapped"] == 1

        chunks_after = client.get(f"/api/v1/projects/{pid}/chunks").json()
        assert len(chunks_after) == 6
        assert [c["chunk_index"] for c in chunks_after] == [0, 1, 2, 3, 4, 5]

        # Check lead chunk 0 preserved active keyframe, re-homed absorbed keyframe, unioned forms, merged dialogue, cut real MP4
        c0 = chunks_after[0]
        assert c0["id"] == cids[0]
        assert c0["sub_chunk_index"] == 0 and c0["sub_chunk_count"] == 2
        assert c0["dialogue_text"] == "Hello Vanguards"
        assert c0["character_form_ids"] == [frm_a, frm_b]
        assert Path(c0["source_clip_av_path"]).is_file()
        assert c0["original_frame_count"] >= 90
        kf_by_id = {t["id"]: t for t in c0["keyframe_takes"]}
        assert kf_by_id[kf0_id]["is_active"] is True
        assert kf_by_id[kf1_id]["is_active"] is False
        assert kf_by_id[kf1_id]["version"] == 2

        # Check rendered Scene 1 stayed intact at indices 2, 3, look_ref re-pointed, and merge remapped to [2, 3]
        assert chunks_after[2]["id"] == cids[4]
        assert chunks_after[3]["id"] == cids[5]
        assert chunks_after[3]["look_ref_chunk_id"] == cids[0]
        with db.db_conn() as conn:
            proj_row = conn.execute("SELECT max_chunk_frames FROM projects WHERE id = ?", (pid,)).fetchone()
            assert proj_row["max_chunk_frames"] == 161
            m_row = conn.execute("SELECT chunk_indices_json, is_contiguous FROM merges WHERE id = ?", (merge_id,)).fetchone()
            assert json.loads(m_row["chunk_indices_json"]) == [2, 3]
            assert m_row["is_contiguous"] == 1
            s_row = conn.execute("SELECT chunk_id, chunk_index FROM character_sightings WHERE id = ?", (s1_id,)).fetchone()
            assert s_row["chunk_id"] == cids[0]
            assert s_row["chunk_index"] == 0

        # 3) Idea 2 Manual Adjacent Merge guards
        # Non-contiguous rejected (400)
        bad_non_contig = client.post(
            f"/api/v1/projects/{pid}/chunks/merge-adjacent",
            json={"chunk_ids": [cids[0], cids[6]], "auto_reanalyze": False},
        )
        assert bad_non_contig.status_code == 400

        # Rendered chunk rejected (400)
        bad_rendered = client.post(
            f"/api/v1/projects/{pid}/chunks/merge-adjacent",
            json={"chunk_ids": [cids[4], cids[5]], "auto_reanalyze": False},
        )
        assert bad_rendered.status_code == 400

        # Active job blocks merge (409)
        with db.db_conn() as conn:
            blocker_job = db.new_id("job")
            conn.execute(
                "INSERT INTO jobs (id, project_id, job_type, status, created_at) VALUES (?, ?, 'analyze', 'running', ?)",
                (blocker_job, pid, now),
            )
        blocked = client.post(
            f"/api/v1/projects/{pid}/chunks/merge-adjacent",
            json={"chunk_ids": [cids[6], cids[7]], "auto_reanalyze": False},
        )
        assert blocked.status_code == 409
        with db.db_conn() as conn:
            conn.execute("DELETE FROM jobs WHERE id = ?", (blocker_job,))

        # Valid cross-scene adjacent merge (Scene 2 + Scene 3 -> 1 combined chunk)
        ok_merge = client.post(
            f"/api/v1/projects/{pid}/chunks/merge-adjacent",
            json={"chunk_ids": [cids[6], cids[7]], "auto_reanalyze": False},
        )
        assert ok_merge.status_code == 200, ok_merge.text
        om = ok_merge.json()
        assert om["before_chunk_count"] == 6
        assert om["after_chunk_count"] == 5
        assert om["merged_chunk_id"] == cids[6]

        final_chunks = client.get(f"/api/v1/projects/{pid}/chunks").json()
        assert len(final_chunks) == 5
        assert final_chunks[-1]["id"] == cids[6]
        assert final_chunks[-1]["dialogue_text"] == "False cut A False cut B"
        assert Path(final_chunks[-1]["source_clip_av_path"]).is_file()
        assert final_chunks[-1]["original_frame_count"] >= 60


def test_ws29_sighting_deduplication_guards(tmp_path: Path, monkeypatch):
    """Verify sighting deduplication across coalesced confirmed sightings and re-analysis passes."""
    from backend.app import characters_service

    test_db = tmp_path / "videepo_sgt_dedup.db"
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", test_db)
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    db.init_db()

    with TestClient(app) as client:
        pr = client.post("/api/v1/projects", json={"name": "Sighting Dedup Test"}).json()
        pid = pr["id"]
        now = db.utc_now()
        cid = db.new_id("chk")
        chr_scorp = db.new_id("chr")
        chr_tar = db.new_id("chr")
        frm_scorp = db.new_id("frm")
        frm_tar = db.new_id("frm")

        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO chunks (
                    id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                    start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                    source_keyframe_path, params_json
                ) VALUES (?, ?, 0, 0, 0, 1, 0.0, 2.0, 2.0, 32, 33, 33, '/kf_lead.png', '{}')
                """,
                (cid, pid),
            )
            conn.execute(
                "INSERT INTO characters (id, series_name, name, faction, notes, created_at, updated_at) VALUES (?, 'CV', 'Stingerox', '', '', ?, ?)",
                (chr_scorp, now, now),
            )
            conn.execute(
                "INSERT INTO characters (id, series_name, name, faction, notes, created_at, updated_at) VALUES (?, 'CV', 'Arachnox', '', '', ?, ?)",
                (chr_tar, now, now),
            )
            conn.execute(
                "INSERT INTO character_forms (id, character_id, name, form_type, created_at, updated_at) VALUES (?, ?, 'Alternate (1)', 'primary', ?, ?)",
                (frm_scorp, chr_scorp, now, now),
            )
            conn.execute(
                "INSERT INTO character_forms (id, character_id, name, form_type, created_at, updated_at) VALUES (?, ?, 'Alternate (1)', 'primary', ?, ?)",
                (frm_tar, chr_tar, now, now),
            )

            # Insert stacked confirmed rows (one with NULL bbox, one with valid bbox), plus colliding unreviewed rows
            s_scorp_null = db.new_id("sgt")
            s_scorp_box = db.new_id("sgt")
            s_tar_box = db.new_id("sgt")
            s_unrev_scorp_fid = db.new_id("sgt")
            s_unrev_tar_name = db.new_id("sgt")
            s_unrev_new_char = db.new_id("sgt")

            rows = [
                (s_scorp_null, cid, 0, "/c.png", "/kf_lead.png", None, None, frm_scorp, "Blue Scorpion", "confirmed", "2026-12-14T06:58:00Z"),
                (s_scorp_box, cid, 0, "/c.png", "/kf_lead.png", "[15, 469, 267, 948]", None, frm_scorp, "Blue Scorpion", "confirmed", "2026-12-14T06:58:55Z"),
                (s_tar_box, cid, 0, "/c.png", "/kf_lead.png", "[705, 546, 1000, 1000]", None, frm_tar, "Purple Spider", "confirmed", "2026-12-14T06:58:33Z"),
                # Duplicate unreviewed matching confirmed form_id
                (s_unrev_scorp_fid, cid, 0, "/c.png", "/kf_lead.png", "[20, 580, 150, 780]", frm_scorp, None, "Stingerox — Alternate (1)", "unreviewed", "2026-12-15T22:28:22Z"),
                # Duplicate unreviewed matching confirmed character name (no predicted_form_id)
                (s_unrev_tar_name, cid, 0, "/c.png", "/kf_lead.png", "[580, 650, 980, 880]", None, None, "Arachnox — Alternate (1)", "unreviewed", "2026-12-15T22:28:22Z"),
                # Genuine distinct unreviewed character in another area -> MUST survive!
                (s_unrev_new_char, cid, 0, "/c.png", "/kf_lead.png", "[300, 100, 500, 400]", None, None, "Yellow Cheetah", "unreviewed", "2026-12-15T22:28:22Z"),
            ]
            for r in rows:
                conn.execute(
                    """
                    INSERT INTO character_sightings (
                        id, project_id, chunk_id, chunk_index, crop_path, full_frame_path, bbox_json,
                        predicted_form_id, resolved_form_id, label, triage_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (r[0], pid, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10]),
                )

            stats = characters_service.deduplicate_project_sightings(conn, pid)
            assert stats["confirmed_removed"] == 1
            assert stats["unreviewed_removed"] == 2
            assert stats["chunks_cleaned"] == 1

            remaining_ids = {
                r["id"]
                for r in conn.execute("SELECT id FROM character_sightings WHERE chunk_id = ?", (cid,)).fetchall()
            }
            # Kept Stingerox WITH bbox (dropped NULL bbox), kept Arachnox, kept distinct Yellow Cheetah!
            assert remaining_ids == {s_scorp_box, s_tar_box, s_unrev_new_char}

            # Verify live analysis guard suppresses duplicate candidates cleanly
            triaged = characters_service.load_triaged_chunk_sightings(conn, cid)
            assert characters_service.is_sighting_covered_by_triaged(frm_scorp, "Stingerox", [20, 580, 150, 780], triaged) is True
            assert characters_service.is_sighting_covered_by_triaged(None, "Arachnox — Alternate (1)", [580, 650, 980, 880], triaged) is True
            assert characters_service.is_sighting_covered_by_triaged(None, "Yellow Cheetah", [300, 100, 500, 400], triaged) is False


def test_ws30_vision_sheet_resolver_prevents_hex_id_mixup():
    """Verify sheet_num/sheet_name matching and automatic reason cross-check prevent hex-ID mixups."""
    from backend.app import vision as vision_mod

    sheets = [
        {"id": "frm_9702528a1584", "form_id": "frm_9702528a1584", "name": "Scrapper — Alternate (1)"},
        {"id": "frm_9b7b2265bbe4", "form_id": "frm_9b7b2265bbe4", "name": "Dreadlord — T-Rex Alternate"},
        {"id": "frm_da7096e562d3", "form_id": "frm_da7096e562d3", "name": "Hornetrix — Primary"},
    ]

    # 1) New sheet_num + sheet_name schema resolves cleanly without hex IDs
    r1 = vision_mod.resolve_matched_sheet(
        {"sheet_num": 2, "sheet_name": "Dreadlord — T-Rex Alternate", "reason": "Purple mechanical T-Rex."},
        sheets,
    )
    assert r1 is not None and r1["id"] == "frm_9b7b2265bbe4"

    # 2) Transposed opaque hex ID (Scrapper) with unambiguous Dreadlord reason auto-corrects to Dreadlord!
    r2 = vision_mod.resolve_matched_sheet(
        {
            "asset_id": "frm_9702528a1584",
            "reason": "The large purple-and-crimson mechanical T-Rex matches the registered sheet for Dreadlord — T-Rex Alternate.",
        },
        sheets,
    )
    assert r2 is not None and r2["id"] == "frm_9b7b2265bbe4"

    # 3) Transposed sheet_num (#1) with explicit sheet_name prefers sheet_name
    r3 = vision_mod.resolve_matched_sheet(
        {"sheet_num": 1, "sheet_name": "Hornetrix — Primary", "reason": "Green-and-yellow striped armored scout."},
        sheets,
    )
    assert r3 is not None and r3["id"] == "frm_da7096e562d3"

    # 4) Backwards-compatible legacy asset_id without conflict still resolves normally
    r4 = vision_mod.resolve_matched_sheet(
        {"asset_id": "frm_9702528a1584", "reason": "Small gray mechanical rat on rocks."},
        sheets,
    )
    assert r4 is not None and r4["id"] == "frm_9702528a1584"


def test_ws31_intro_matcher_and_parent_slicing(tmp_path: Path, monkeypatch):
    """Verify Phase 1 Intro Source Matcher (1.0x + 2.0x + cross-episode), direct FFmpeg slicing, stale detection, and queue skipping."""
    from backend.app import media as media_mod

    test_db = tmp_path / "videepo_intro_matcher.db"
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", test_db)
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    db.init_db()

    def _make_textured_sequence(n_frames: int, seed: int, dark: bool = False) -> list[np.ndarray]:
        rng = np.random.default_rng(seed)
        h, w = 120, 160
        base = rng.integers(0, 6 if dark else 255, size=(h // 8, w // 8, 3), dtype=np.uint8)
        base_img = cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)
        frames = []
        for i in range(n_frames):
            img = base_img.copy()
            if not dark:
                # Moving bright geometric shapes so frame-offset alignment is razor sharp
                cx = 20 + int((i * 2.1) % (w - 40))
                cy = 20 + int(((i * 1.3) + (seed * 7)) % (h - 40))
                cv2.rectangle(img, (cx - 12, cy - 10), (cx + 12, cy + 10), (240, 60 + (seed * 30) % 180, 40), -1)
                cv2.circle(img, (w - cx, cy), 9, (40, 220, 240), -1)
            frames.append(img)
        return frames

    # Parent A (in Ep 1): 64 frames; Intro 0 is exact 1.0x slice of frames [20..36)
    parent_a_frames = _make_textured_sequence(64, seed=11)
    intro_0_frames = parent_a_frames[20:36]

    # Parent B (in Ep 2 — cross-episode!): 48 frames; Intro 1 is 2.0x sped-up slice starting at frame 8 (12 frames)
    parent_b_frames = _make_textured_sequence(48, seed=29)
    intro_1_frames = [parent_b_frames[8 + i * 2] for i in range(12)]

    # Dark credits distractor (in Ep 1): 48 near-black frames
    dark_frames = _make_textured_sequence(48, seed=99, dark=True)

    with TestClient(app) as client:
        p1 = client.post("/api/v1/projects", json={"name": "Pilot Ep1", "width": 160, "height": 120, "effective_fps": 16.0}).json()
        p2 = client.post("/api/v1/projects", json={"name": "Episode 2", "width": 160, "height": 120, "effective_fps": 16.0}).json()
        pid1, pid2 = p1["id"], p2["id"]
        wd1, wd2 = Path(p1["work_dir"]), Path(p2["work_dir"])
        (wd1 / "chunks").mkdir(parents=True, exist_ok=True)
        (wd1 / "videos").mkdir(parents=True, exist_ok=True)
        (wd2 / "chunks").mkdir(parents=True, exist_ok=True)

        p_intro0 = wd1 / "chunks" / "chunk_0000_av.mp4"
        p_intro1 = wd1 / "chunks" / "chunk_0001_av.mp4"
        p_parent_a = wd1 / "chunks" / "chunk_0002_av.mp4"
        p_dark = wd1 / "chunks" / "chunk_0003_av.mp4"
        p_parent_b = wd2 / "chunks" / "chunk_0000_av.mp4"
        p_parent_a_rendered = wd1 / "videos" / "parent_a_v1.mp4"
        p_parent_a_rendered_v2 = wd1 / "videos" / "parent_a_v2.mp4"
        p_intro0_old_render = wd1 / "videos" / "intro0_old_v1.mp4"

        media_mod.write_frames_mp4(intro_0_frames, p_intro0, fps=16.0)
        media_mod.write_frames_mp4(intro_1_frames, p_intro1, fps=16.0)
        media_mod.write_frames_mp4(parent_a_frames, p_parent_a, fps=16.0)
        media_mod.write_frames_mp4(dark_frames, p_dark, fps=16.0)
        media_mod.write_frames_mp4(parent_b_frames, p_parent_b, fps=16.0)
        media_mod.write_frames_mp4(parent_a_frames, p_parent_a_rendered, fps=16.0)
        media_mod.write_frames_mp4(parent_a_frames, p_parent_a_rendered_v2, fps=16.0)
        media_mod.write_frames_mp4(intro_0_frames, p_intro0_old_render, fps=16.0)

        now = db.utc_now()
        c_i0, c_i1, c_pa, c_dk, c_pb = [db.new_id("chk") for _ in range(5)]
        with db.db_conn() as conn:
            conn.execute("UPDATE projects SET series_name = 'Chrono Vanguard' WHERE id IN (?, ?)", (pid1, pid2))
            for cid, pid, idx, nf, cp in [
                (c_i0, pid1, 0, 16, p_intro0),
                (c_i1, pid1, 1, 12, p_intro1),
                (c_pa, pid1, 2, 64, p_parent_a),
                (c_dk, pid1, 3, 48, p_dark),
                (c_pb, pid2, 0, 48, p_parent_b),
            ]:
                conn.execute(
                    """
                    INSERT INTO chunks (
                        id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                        start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                        source_clip_av_path, source_clip_raw_path, params_json
                    ) VALUES (?, ?, ?, ?, 0, 1, 0.0, ?, ?, ?, ?, ?, ?, ?, '{}')
                    """,
                    (
                        cid, pid, idx, idx, nf / 16.0, nf / 16.0, nf,
                        media_mod.next_wan_4n_plus_1(nf),
                        media_mod.next_ltx_8n_plus_1(nf),
                        str(cp), str(cp),
                    ),
                )
            # Pre-existing take v1 on Intro 0 (must stay preserved in version history!) + active render on Parent A
            old_i0_take = db.new_id("vid")
            pa_take1 = db.new_id("vid")
            conn.execute(
                "INSERT INTO video_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) VALUES (?, ?, 1, 'ltx23', ?, 1, ?)",
                (old_i0_take, c_i0, str(p_intro0_old_render), now),
            )
            conn.execute(
                "INSERT INTO video_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) VALUES (?, ?, 1, 'ltx23', ?, 1, ?)",
                (pa_take1, c_pa, str(p_parent_a_rendered), now),
            )

        # 1) Two-stage scan across Pilot Ep1 + Sibling Ep2
        scan_resp = client.post(
            f"/api/v1/projects/{pid1}/intro-matcher/scan",
            json={"chunk_ids": [c_i0, c_i1], "extra_project_ids": [pid2]},
        )
        assert scan_resp.status_code == 200, scan_resp.text
        sd = scan_resp.json()
        assert sd["strong_count"] == 2
        by_child = {m["child_chunk_id"]: m for m in sd["matches"]}

        m0 = by_child[c_i0]
        assert m0["tier"] == "strong"
        assert m0["best_match"]["parent_chunk_id"] == c_pa
        assert abs(m0["best_match"]["offset_frames"] - 20) <= 1
        assert m0["best_match"]["speed_ratio"] == 1.0
        assert m0["best_match"]["preview_path"]
        # Preview strip endpoint serves valid JPEG
        pv = client.get(f"/api/v1/media/intro-match-preview/{pid1}/{m0['best_match']['preview_path']}")
        assert pv.status_code == 200 and pv.headers["content-type"].startswith("image/jpeg")

        m1 = by_child[c_i1]
        assert m1["tier"] == "strong"
        assert m1["best_match"]["parent_chunk_id"] == c_pb
        assert m1["best_match"]["parent_project_id"] == pid2
        assert abs(m1["best_match"]["offset_frames"] - 8) <= 2
        assert m1["best_match"]["speed_ratio"] == 2.0

        # 2) Save both links via batch upsert
        save_r = client.post(
            f"/api/v1/projects/{pid1}/source-links/batch",
            json={
                "links": [
                    {
                        "child_chunk_id": c_i0,
                        "parent_chunk_id": c_pa,
                        "offset_frames": m0["best_match"]["offset_frames"],
                        "speed_ratio": 1.0,
                        "derive_mode": "slice_video",
                        "audio_mode": "keep_child",
                        "match_score": m0["best_match"]["match_score"],
                    },
                    {
                        "child_chunk_id": c_i1,
                        "parent_chunk_id": c_pb,
                        "offset_frames": m1["best_match"]["offset_frames"],
                        "speed_ratio": 2.0,
                        "derive_mode": "slice_video",
                        "audio_mode": "keep_child",
                        "match_score": m1["best_match"]["match_score"],
                    },
                ]
            },
        )
        assert save_r.status_code == 200 and save_r.json()["saved_count"] == 2

        # 3) Bulk queue all_unrendered skips linked slice_video Intro 1 (only queues unlinked Dark chunk!)
        q_vid = client.post(f"/api/v1/projects/{pid1}/jobs/videos", json={"mode": "all_unrendered"}).json()
        queued_cids = [j["chunk_id"] for j in q_vid["jobs"]]
        assert c_i1 not in queued_cids
        assert c_dk in queued_cids
        client.post(f"/api/v1/projects/{pid1}/jobs/stop-all")

        # 4) Sync-all slices Intro 0 from Parent A (preserving old v1 in history!) and skips Intro 1 (waiting on Ep2 render)
        sync_r = client.post(f"/api/v1/projects/{pid1}/source-links/sync-all", json={"only_stale_or_unsynced": True})
        assert sync_r.status_code == 200, sync_r.text
        sy = sync_r.json()
        assert sy["synced_count"] == 1
        assert sy["skipped_waiting_parent"] == 1

        chunks_now = {c["id"]: c for c in client.get(f"/api/v1/projects/{pid1}/chunks").json()}
        i0_after = chunks_now[c_i0]
        assert i0_after["source_link"]["is_synced"] is True
        assert i0_after["source_link"]["is_stale"] is False
        assert chunks_now[c_pa]["derived_children_count"] == 1
        takes_by_id = {t["id"]: t for t in i0_after["video_takes"]}
        assert len(takes_by_id) == 2
        assert takes_by_id[old_i0_take]["is_active"] is False
        active_slice = [t for t in i0_after["video_takes"] if t["is_active"]][0]
        assert active_slice["model_id"] == "derived_slice"
        assert len(media_mod.extract_frames_rgb(Path(active_slice["file_path"]))) == 16

        # 5) Updating Parent A's active take automatically flags Intro 0 as stale!
        with db.db_conn() as conn:
            pa_take2 = db.new_id("vid")
            conn.execute("UPDATE video_takes SET is_active = 0 WHERE chunk_id = ?", (c_pa,))
            conn.execute(
                "INSERT INTO video_takes (id, chunk_id, version, model_id, file_path, is_active, created_at) VALUES (?, ?, 2, 'ltx23', ?, 1, ?)",
                (pa_take2, c_pa, str(p_parent_a_rendered_v2), now),
            )
        chunks_stale = {c["id"]: c for c in client.get(f"/api/v1/projects/{pid1}/chunks").json()}
        assert chunks_stale[c_i0]["source_link"]["is_stale"] is True
        assert chunks_stale[c_i0]["source_link"]["is_synced"] is False

        # 6) Switch Intro 0 to look_ref_rerender mode & pull rendered keyframe from Parent A
        p_resp = client.patch(f"/api/v1/chunks/{c_i0}/source-link", json={"derive_mode": "look_ref_rerender"})
        assert p_resp.status_code == 200
        d_resp = client.post(f"/api/v1/chunks/{c_i0}/source-link/derive")
        assert d_resp.status_code == 200, d_resp.text
        c0_kf = d_resp.json()["chunk"]
        assert any(kt["is_active"] and kt["source_type"] == "derived_from_parent" for kt in c0_kf["keyframe_takes"])
        assert c0_kf["look_ref_chunk_id"] == c_pa

        # 7) Unlink works cleanly
        u_resp = client.delete(f"/api/v1/chunks/{c_i0}/source-link")
        assert u_resp.status_code == 200 and u_resp.json()["source_link"] is None


def test_pilot1_vda_control_frames_and_fallback(tmp_path: Path, monkeypatch):
    src_mp4 = _make_synthetic_video(tmp_path / "chunk_0007_src.mp4", n_frames=6)
    cache_dir = tmp_path / "control_cache"
    frames = media.extract_frames_rgb(src_mp4)
    assert len(frames) == 6

    # Synthetic disparity stack (higher = closer, white = near)
    h, w = frames[0].shape[:2]
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, w), indexing="ij")
    disp = np.stack([(xx * 0.7 + yy * 0.3 + i * 0.02).astype(np.float16) for i in range(6)], axis=0)

    vda_only = control_maps.build_vda_control_frames(frames, disp, control_mode="vda_depth")
    vda_hyb = control_maps.build_vda_control_frames(frames, disp, control_mode="vda_canny_depth")
    assert len(vda_only) == 6 and len(vda_hyb) == 6
    assert vda_only[0].shape == (h, w, 3)
    assert float(np.std(vda_only[0])) > 20.0
    assert not np.array_equal(vda_only[0], vda_hyb[0])

    # Simulated VDA Docker worker success writes disparity .npy -> cached vda_depth MP4
    fake_ckpt = tmp_path / "video_depth_anything_vits.pth"
    fake_ckpt.write_bytes(b"0" * 4096)

    def _fake_vda_worker(padded_src_video, out_npy_path, checkpoint_path, **kwargs):
        np.save(str(out_npy_path), disp)
        return {"ok": True, "frames": 6}

    monkeypatch.setattr(control_maps, "check_vda_worker_image", lambda *a, **k: (True, True))
    monkeypatch.setattr(control_maps.model_cache, "ensure_model_file", lambda key, allow_download=True: fake_ckpt)
    monkeypatch.setattr(control_maps, "run_vda_docker_worker", _fake_vda_worker)

    out_vda, is_pre, used_mode = control_maps.prepare_control_video_with_meta(
        src_mp4, cache_dir, chunk_index=7, control_mode="vda_depth", fps=16.0, allow_download=False
    )
    assert is_pre is True
    assert used_mode == "vda_depth"
    assert out_vda.is_file()
    # Temp .npy must be cleaned up
    assert list(cache_dir.glob(".vda_tmp_*.npy")) == []
    # Cache lookup hits immediately
    assert control_maps.get_cached_control_video(src_mp4, cache_dir, 7, "vda_depth") == out_vda

    # When Docker worker is unavailable, vda_canny_depth falls back cleanly to CPU DAV2 canny_depth
    monkeypatch.setattr(control_maps, "check_vda_worker_image", lambda *a, **k: (False, False))
    if not control_maps.model_cache.is_model_cached("depth_anything_v2_small_onnx"):
        monkeypatch.setattr(
            control_maps,
            "estimate_depth_raw",
            lambda rgb, max_side=392, allow_download=True: np.tile(np.linspace(0.1, 0.95, rgb.shape[1], dtype=np.float32), (rgb.shape[0], 1)),
        )
    out_fb, is_pre_fb, used_fb = control_maps.prepare_control_video_with_meta(
        src_mp4, cache_dir, chunk_index=7, control_mode="vda_canny_depth", fps=16.0, allow_download=False
    )
    assert is_pre_fb is True
    assert used_fb == "canny_depth"
    assert out_fb.is_file()


def test_pilot1_dojo_template_clamping_and_vram_handoff(tmp_path: Path, monkeypatch):
    from backend.app.job_queue import JobManager

    # Dojo template & parameter clamping accept vda_depth / vda_canny_depth
    assert "ltx_vda_depth_showdown" in dojo_engine.MATRIX_TEMPLATES
    variants = dojo_engine.MATRIX_TEMPLATES["ltx_vda_depth_showdown"]["variants"]
    assert [v["params"]["control_mode"] for v in variants] == ["canny", "depth", "vda_depth", "vda_canny_depth"]

    clamped_ltx = dojo_engine.clamp_dojo_params("video", "ltx23", {"control_mode": "vda_canny_depth"})
    assert clamped_ltx["control_mode"] == "vda_canny_depth"
    clamped_wan = dojo_engine.clamp_dojo_params("video", "wan22_vace", {"control_mode": "vda_depth"})
    assert clamped_wan["control_mode"] == "vda_depth"

    # Smart VRAM residency fast path (high free VRAM -> no ComfyUI /free call)
    src_mp4 = _make_synthetic_video(tmp_path / "chunk_0008_src.mp4", n_frames=4)
    cache_dir = tmp_path / "ctrl_vram"

    class _FakeComfyClient:
        def __init__(self, free_gb: float):
            self.free_gb = free_gb
            self.free_calls = 0

        async def check_health(self):
            return {"devices": [{"vram_free": int(self.free_gb * (1024**3)), "vram_total": int(96 * (1024**3))}]}

        async def free_vram(self):
            self.free_calls += 1

    jm = JobManager(ws_hub=None)
    jm._warm_models = {"flux2_dev", "ltx23"}
    jm._last_loaded_model = "ltx23"
    jm._mark_job = lambda *a, **k: None
    jm._broadcast_job = AsyncMock()

    monkeypatch.setattr(control_maps, "get_vda_capabilities", lambda: {"available": True})
    monkeypatch.setattr(
        control_maps,
        "prepare_control_video_with_meta",
        lambda *a, **k: (tmp_path / "vda_ok.mp4", True, "vda_depth"),
    )

    c_high = _FakeComfyClient(free_gb=31.0)
    _, is_pre, used = asyncio.run(
        jm._prepare_control_video_smart(c_high, "job1", src_mp4, cache_dir, 8, "vda_depth", 16.0, 0.22, 0.55)
    )
    assert is_pre is True and used == "vda_depth"
    assert c_high.free_calls == 0
    assert jm._warm_models == {"flux2_dev", "ltx23"}

    # High free VRAM + unexpected CUDA OOM -> flushes ComfyUI once and retries cleanly
    oom_attempts = {"n": 0}

    def _oom_once(*args, **kwargs):
        oom_attempts["n"] += 1
        if oom_attempts["n"] == 1:
            raise control_maps.VdaCudaOomError("CUDA out of memory")
        return (tmp_path / "vda_retry.mp4", True, "vda_depth")

    monkeypatch.setattr(control_maps, "prepare_control_video_with_meta", _oom_once)
    c_oom = _FakeComfyClient(free_gb=20.0)
    _, is_pre_oom, used_oom = asyncio.run(
        jm._prepare_control_video_smart(c_oom, "job_oom", src_mp4, cache_dir, 8, "vda_depth", 16.0, 0.22, 0.55)
    )
    assert is_pre_oom is True and used_oom == "vda_depth"
    assert oom_attempts["n"] == 2
    assert c_oom.free_calls == 1
    assert jm._warm_models == set()

    # Low free VRAM path -> flushes ComfyUI cleanly before running VDA
    monkeypatch.setattr(
        control_maps,
        "prepare_control_video_with_meta",
        lambda *a, **k: (tmp_path / "vda_ok.mp4", True, "vda_depth"),
    )
    c_low = _FakeComfyClient(free_gb=4.0)
    _, is_pre2, used2 = asyncio.run(
        jm._prepare_control_video_smart(c_low, "job2", src_mp4, cache_dir, 8, "vda_depth", 16.0, 0.22, 0.55)
    )
    assert is_pre2 is True and used2 == "vda_depth"
    assert c_low.free_calls == 1
    assert jm._warm_models == set()








