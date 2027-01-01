"""Offline regressions for LTX-2.3 Stage 2 dual-anchor pinning & Wan 2.2 Bidirectional Bridge."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config, db, workflows
from app.director_actions import normalize_card


def test_ltx23_two_stage_reattaches_extra_anchor_guides_and_tightens_sigmas():
    single = workflows.build_ltx23_iclora_workflow(
        src_video_rel="src.mp4",
        ref_image_rel="kf0.png",
        prompt_text="test",
        negative_prompt="bad",
        output_prefix="out",
        num_frames=33,
        two_stage_upscale=True,
    )
    assert "90" not in single
    assert "39b" not in single
    assert single["36"]["inputs"]["sigmas"] == "0.85, 0.7250, 0.4219, 0.0"
    assert single["40"]["inputs"]["samples"] == ["39", 0]

    dual = workflows.build_ltx23_iclora_workflow(
        src_video_rel="src.mp4",
        ref_image_rel="kf0.png",
        prompt_text="test",
        negative_prompt="bad",
        output_prefix="out",
        num_frames=33,
        two_stage_upscale=True,
        extra_anchor_guides=[{"image_rel": "end.png", "frame_idx": 27, "strength": 0.9}],
    )
    assert dual["82"]["class_type"] == "LTXVAddGuide"
    assert dual["90"]["class_type"] == "LTXVAddGuide"
    assert dual["90"]["inputs"]["image"] == ["81", 0]
    assert dual["90"]["inputs"]["frame_idx"] == 27
    assert dual["90"]["inputs"]["strength"] == 0.9
    assert dual["90"]["inputs"]["latent"] == ["32", 0]
    assert dual["33"]["inputs"]["video_latent"] == ["90", 2]
    assert dual["35"]["inputs"]["positive"] == ["90", 0]
    assert dual["35"]["inputs"]["negative"] == ["90", 1]
    assert dual["36"]["inputs"]["sigmas"] == "0.65, 0.45, 0.22, 0.0"
    assert dual["39b"]["class_type"] == "LTXVCropGuides"
    assert dual["40"]["inputs"]["samples"] == ["39b", 2]


@pytest.mark.parametrize(("orig_n", "wan_n", "ratio"), [(28, 29, 0.38), (41, 41, 0.40), (52, 53, 0.35)])
def test_wan_bidirectional_bridge_frame_and_mask_counts_match_wan_length(orig_n: int, wan_n: int, ratio: float):
    wf = workflows.build_wan_vace_bidirectional_bridge_workflow(
        fwd_video_rel="fwd.mp4",
        rev_video_rel="rev.mp4",
        output_prefix="bridge",
        pos_prompt="transform",
        neg_prompt="bad",
        orig_frame_count=orig_n,
        wan_length=wan_n,
        bridge_ratio=ratio,
    )
    head_n = wf["3b"]["inputs"]["length"]
    mid_n = wf["32"]["inputs"]["amount"]
    tail_orig_n = wf["33a"]["inputs"]["length"]
    tail_pad_n = wf["33c"]["inputs"]["amount"] if "33c" in wf else 0
    assert wf["33a"]["inputs"]["batch_index"] == head_n + mid_n
    assert head_n + mid_n + tail_orig_n == orig_n
    assert head_n + mid_n + tail_orig_n + tail_pad_n == wan_n

    m_head = wf["37b"]["inputs"]["amount"]
    m_mid = wf["40"]["inputs"]["amount"]
    m_tail = wf["41"]["inputs"]["amount"]
    assert (m_head, m_mid, m_tail) == (head_n, mid_n, tail_orig_n + tail_pad_n)
    assert m_head + m_mid + m_tail == wan_n
    assert wf["13"]["inputs"]["length"] == wan_n
    assert wf["19"]["class_type"] == "SaveVideo"


def test_director_actions_accepts_bidirectional_bridge_knobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VIDEEPO_DATABASE_URL", raising=False)
    monkeypatch.setattr(config, "DATABASE_URL", "")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "studio.db")
    db.init_db()
    with db.db_conn() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, work_dir, width, height, created_at, updated_at) VALUES ('p', 'S', ?, 960, 720, 'now', 'now')",
            (str(tmp_path),),
        )
        conn.execute(
            "INSERT INTO chunks (id, project_id, chunk_index, scene_index, start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length) VALUES ('c', 'p', 27, 4, 0, 1.75, 1.75, 28, 29, 33)"
        )
        card = normalize_card(
            conn,
            "p",
            "c",
            {
                "id": "act_1",
                "type": "queue_video",
                "model_id": "wan22_vace",
                "patch": {"params": {"video": {"bidirectional_bridge": True, "bridge_ratio": 0.4}}},
            },
        )
        assert card["patch"]["params"]["video"] == {"bidirectional_bridge": True, "bridge_ratio": 0.4}
        with pytest.raises(ValueError):
            normalize_card(
                conn,
                "p",
                "c",
                {
                    "id": "act_2",
                    "type": "queue_video",
                    "model_id": "wan22_vace",
                    "patch": {"params": {"video": {"bridge_ratio": 0.95}}},
                },
            )


def test_bidirectional_sub_pass_passes_on_prompt_id_to_oom_retry():
    import inspect
    from app import job_queue

    sig = inspect.signature(job_queue.JobManager._queue_and_wait_with_oom_retry)
    assert "on_prompt_id" in sig.parameters
    src = inspect.getsource(job_queue.JobManager._run_video_job)
    idx = src.index("async def _run_sub_pass")
    sub_src = src[idx : idx + 4500]
    assert "on_prompt_id=_sub_pid" in sub_src


@pytest.mark.parametrize(
    ("orig_n", "wan_n", "mid_idx"),
    [
        (17, 17, 8),
        (20, 21, 10),
        (25, 25, 12),
        (28, 29, 12),
        (33, 33, 16),
        (41, 41, 18),
        (51, 53, 24),
        (81, 81, 36),
    ],
)
def test_wan_vace_3anchor_latent_mask_locks_only_start_mid_end(orig_n: int, wan_n: int, mid_idx: int):
    spans = workflows.compute_wan_vace_3anchor_spans(orig_n, wan_n, mid_idx)
    assert spans is not None
    total = (
        spans["start_count"]
        + spans["gap1_count"]
        + spans["mid_pin_count"]
        + spans["gap2_count"]
        + spans["tail_count"]
    )
    assert total == wan_n

    # Reconstruct pixel-space mask and simulate ComfyUI WanVaceToVideo `nearest-exact` temporal downsampling
    pixel_mask = (
        [0.0] * spans["start_count"]
        + [1.0] * spans["gap1_count"]
        + [0.0] * spans["mid_pin_count"]
        + [1.0] * spans["gap2_count"]
        + [0.0] * spans["tail_count"]
    )
    latent_len = ((wan_n - 1) // 4) + 1
    latent_mask = [pixel_mask[int((j + 0.5) * wan_n / latent_len)] for j in range(latent_len)]
    locked_slots = [j for j, m in enumerate(latent_mask) if m == 0.0]
    assert locked_slots == [0, spans["j_mid"], latent_len - 1]

    wf = workflows.build_wan_vace_flf2v_workflow(
        start_image_rel="start.png",
        end_image_rel="end.png",
        mid_image_rel="mid.png",
        mid_frame_idx=mid_idx,
        output_prefix="out_3a",
        pos_prompt="transform",
        neg_prompt="bad",
        orig_frame_count=orig_n,
        wan_length=wan_n,
    )
    assert wf["5"]["class_type"] == "LoadImage"
    assert wf["5"]["inputs"]["image"] == "mid.png"
    assert wf["3b"]["inputs"]["amount"] == spans["start_count"]
    assert wf["32"]["inputs"]["amount"] == spans["gap1_count"]
    assert wf["32m"]["inputs"]["amount"] == spans["mid_pin_count"]
    assert wf["32b"]["inputs"]["amount"] == spans["gap2_count"]
    assert wf["33"]["inputs"]["amount"] == spans["tail_count"]
    assert wf["37b"]["inputs"]["amount"] == spans["start_count"]
    assert wf["40"]["inputs"]["amount"] == spans["gap1_count"]
    assert wf["40m"]["inputs"]["amount"] == spans["mid_pin_count"]
    assert wf["40b"]["inputs"]["amount"] == spans["gap2_count"]
    assert wf["41"]["inputs"]["amount"] == spans["tail_count"]
    assert wf["13"]["inputs"]["length"] == wan_n
    assert wf["19"]["class_type"] == "SaveVideo"


def test_wan_vace_3anchor_falls_back_cleanly_to_2anchor_when_too_short_or_no_mid():
    assert workflows.compute_wan_vace_3anchor_spans(13, 13, 6) is None
    wf_short = workflows.build_wan_vace_flf2v_workflow(
        start_image_rel="start.png",
        end_image_rel="end.png",
        mid_image_rel="mid.png",
        mid_frame_idx=6,
        output_prefix="out_2a",
        pos_prompt="transform",
        neg_prompt="bad",
        orig_frame_count=13,
        wan_length=13,
    )
    assert "5" not in wf_short
    assert "32m" not in wf_short
    assert wf_short["19"]["class_type"] == "SaveVideo"

    wf_default = workflows.build_wan_vace_flf2v_workflow(
        start_image_rel="start.png",
        end_image_rel="end.png",
        output_prefix="out_2a",
        pos_prompt="transform",
        neg_prompt="bad",
        orig_frame_count=28,
        wan_length=29,
    )
    assert "5" not in wf_default
    assert "32m" not in wf_default


def test_wan_vace_flf2v_motion_guided_wires_source_reactive_track_cleanly():
    wf_2a = workflows.build_wan_vace_flf2v_workflow(
        start_image_rel="start.png",
        end_image_rel="end.png",
        motion_guide_video_rel="ctrl_depth.mp4",
        motion_guide_is_precomputed=True,
        vace_strength=0.95,
        output_prefix="out_mg",
        pos_prompt="transform",
        neg_prompt="bad",
        orig_frame_count=28,
        wan_length=29,
    )
    assert wf_2a["45"]["class_type"] == "LoadVideo"
    assert wf_2a["45"]["inputs"]["file"] == "ctrl_depth.mp4"
    assert "48" not in wf_2a
    assert wf_2a["32"]["class_type"] == "ImageFromBatch"
    assert wf_2a["32"]["inputs"] == {"image": ["47", 0], "batch_index": 2, "length": 25}
    assert wf_2a["3b"]["inputs"]["amount"] == 2
    assert wf_2a["33"]["inputs"]["amount"] == 2
    assert wf_2a["37b"]["inputs"]["amount"] + wf_2a["40"]["inputs"]["amount"] + wf_2a["41"]["inputs"]["amount"] == 29
    assert wf_2a["13"]["inputs"]["strength"] == 0.95
    assert wf_2a["19"]["class_type"] == "SaveVideo"

    wf_3a_canny = workflows.build_wan_vace_flf2v_workflow(
        start_image_rel="start.png",
        end_image_rel="end.png",
        mid_image_rel="mid.png",
        mid_frame_idx=12,
        motion_guide_video_rel="src_pad.mp4",
        motion_guide_is_precomputed=False,
        output_prefix="out_mg3",
        pos_prompt="transform",
        neg_prompt="bad",
        orig_frame_count=28,
        wan_length=29,
    )
    assert wf_3a_canny["48"]["class_type"] == "Canny"
    assert wf_3a_canny["32"]["inputs"] == {"image": ["48", 0], "batch_index": 2, "length": 8}
    assert wf_3a_canny["32m"]["inputs"]["amount"] == 3
    assert wf_3a_canny["32b"]["inputs"] == {"image": ["48", 0], "batch_index": 13, "length": 14}
    assert wf_3a_canny["33"]["inputs"]["amount"] == 2


def test_wan_bidirectional_bridge_motion_guided_wires_middle_slice():
    wf = workflows.build_wan_vace_bidirectional_bridge_workflow(
        fwd_video_rel="fwd.mp4",
        rev_video_rel="rev.mp4",
        motion_guide_video_rel="ctrl_canny_depth.mp4",
        motion_guide_is_precomputed=True,
        output_prefix="bridge_mg",
        pos_prompt="transform",
        neg_prompt="bad",
        orig_frame_count=28,
        wan_length=29,
        bridge_ratio=0.35,
    )
    head_n = wf["3b"]["inputs"]["length"]
    mid_n = wf["32"]["inputs"]["length"]
    assert wf["45"]["class_type"] == "LoadVideo"
    assert wf["45"]["inputs"]["file"] == "ctrl_canny_depth.mp4"
    assert "48" not in wf
    assert wf["32"]["class_type"] == "ImageFromBatch"
    assert wf["32"]["inputs"] == {"image": ["47", 0], "batch_index": head_n, "length": mid_n}
    assert wf["37b"]["inputs"]["amount"] + wf["40"]["inputs"]["amount"] + wf["41"]["inputs"]["amount"] == 29
    assert wf["19"]["class_type"] == "SaveVideo"
