from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import dojo_engine, media, models, workflows


def test_h3_frame_grid_17n_plus_5() -> None:
    assert media.next_h3_17n_plus_5(1) == 5
    assert media.next_h3_17n_plus_5(5) == 5
    assert media.next_h3_17n_plus_5(6) == 22
    assert media.next_h3_17n_plus_5(13) == 22
    assert media.next_h3_17n_plus_5(22) == 22
    assert media.next_h3_17n_plus_5(45) == 56
    assert media.next_h3_17n_plus_5(90) == 90
    assert media.next_h3_17n_plus_5(158) == 158
    for n in (5, 13, 22, 45, 73, 90, 124, 158, 161):
        snapped = media.next_h3_17n_plus_5(n)
        assert snapped >= n
        assert (snapped - 5) % 17 == 0


def test_h3_dims_multiple_of_32() -> None:
    w, h = media.compute_h3_dims(960, 720, megapixels=0.65)
    assert w % 32 == 0 and h % 32 == 0
    assert 832 <= w <= 1024 and 608 <= h <= 768
    w16, h16 = media.compute_h3_dims(1920, 1080, megapixels=1.0)
    assert w16 % 32 == 0 and h16 % 32 == 0
    assert w16 > h16


def test_h3_prompt_formatting() -> None:
    p_ffp = workflows.format_minimax_h3_prompt("Make it IMAX live-action", h3_mode="ffp", num_char_sheets=2)
    assert p_ffp.startswith("vfx_edit:")
    assert "<Picture 1>" in p_ffp
    assert "<Picture 2>, <Picture 3>" in p_ffp

    p_style = workflows.format_minimax_h3_prompt("35mm film grain", h3_mode="style_transfer")
    assert p_style.startswith("style_transfer:")
    assert "<Picture 1>" in p_style

    p_motion = workflows.format_minimax_h3_prompt("Ranger walks forward", h3_mode="motion_transfer", num_char_sheets=1)
    assert p_motion.startswith("motion_transfer:")
    assert "<Picture 2>" in p_motion

    # Already-prefixed prompt stays clean
    p_idemp = workflows.format_minimax_h3_prompt("vfx_edit: Keep <Picture 1> locked.", h3_mode="ffp")
    assert p_idemp == "vfx_edit: Keep <Picture 1> locked."

    # Multi-anchor transformation prompt: chronological <Picture 2..N> milestones + shifted sheet indices
    p_multi = workflows.format_minimax_h3_prompt(
        "Raptorix alternate-to-primary transformation.",
        h3_mode="motion_transfer",
        num_char_sheets=2,
        anchor_descriptions=[
            "<Picture 2> is the early armor-shift beat around Frame 4",
            "<Picture 3> is the midpoint torso-lock beat around Frame 12",
            "<Picture 4> is the exact final primary look at Frame 27",
        ],
    )
    assert p_multi.startswith("motion_transfer:")
    assert "<Picture 1> is Frame 0" in p_multi
    assert "<Picture 2> is the early armor-shift beat around Frame 4." in p_multi
    assert "<Picture 3> is the midpoint torso-lock beat around Frame 12." in p_multi
    assert "<Picture 4> is the exact final primary look at Frame 27." in p_multi
    # Sheets start after the 3 extra anchors -> <Picture 5>, <Picture 6>
    assert "<Picture 5>, <Picture 6>" in p_multi

    # Explicit motion_transfer prefix still receives anchor_descriptions if omitted
    p_prefixed_multi = workflows.format_minimax_h3_prompt(
        "motion_transfer: Keep <Picture 1> moving smoothly.",
        h3_mode="motion_transfer",
        anchor_descriptions=["<Picture 2> is the exact final primary look at Frame 25"],
    )
    assert "<Picture 2> is the exact final primary look at Frame 25." in p_prefixed_multi


def test_h3_multi_anchor_transformation_defaults() -> None:
    # Single-anchor default uses LightX2V-Silver (FFP, 8 steps, sheets enabled)
    mode, steps, use_sheets = workflows.select_minimax_h3_transformation_defaults(
        {}, has_multi_anchor=False, has_end_anchor=False, reverse_pass=False
    )
    assert (mode, steps, use_sheets) == ("ffp", 8, True)

    # Legacy Pika Flex single-anchor stays FFP, 6 steps, sheets enabled
    mode, steps, use_sheets = workflows.select_minimax_h3_transformation_defaults(
        {"turbo_lora": "pika_flex"}, has_multi_anchor=False, has_end_anchor=False, reverse_pass=False
    )
    assert (mode, steps, use_sheets) == ("ffp", 6, True)

    # Multi-anchor with End Anchor auto-routes to motion_transfer, 8 steps, pure in-scene refs (sheets off by default)
    mode, steps, use_sheets = workflows.select_minimax_h3_transformation_defaults(
        {}, has_multi_anchor=True, has_end_anchor=True, reverse_pass=False
    )
    assert (mode, steps, use_sheets) == ("motion_transfer", 8, False)

    # Explicit overrides are always honored
    mode, steps, use_sheets = workflows.select_minimax_h3_transformation_defaults(
        {"h3_mode": "ffp", "steps": 6, "use_char_sheets": True},
        has_multi_anchor=True,
        has_end_anchor=True,
        reverse_pass=False,
    )
    assert (mode, steps, use_sheets) == ("ffp", 6, True)

    # Reverse pass never auto-flips defaults unexpectedly
    mode, steps, use_sheets = workflows.select_minimax_h3_transformation_defaults(
        {"turbo_lora": "pika_flex"}, has_multi_anchor=False, has_end_anchor=True, reverse_pass=True
    )
    assert (mode, steps, use_sheets) == ("ffp", 6, True)


def test_h3_workflow_builders_native_nodes() -> None:
    # Default LightX2V-Silver 8-step + Euler + BasicScheduler('simple') + Shift 10.0
    g_ffp = workflows.build_minimax_h3_workflow(
        src_video_rel="stage/in.mp4",
        ref_image_rels=["stage/kf.png", "stage/sheet1.png"],
        prompt_text="vfx_edit: test <Picture 1> <Picture 2>",
        output_prefix="stage/out",
        width=896,
        height=672,
        h3_length=90,
        h3_mode="ffp",
    )
    assert g_ffp["2"]["inputs"]["type"] == "minimax"
    assert g_ffp["4"]["inputs"]["shift_video"] == 10.0
    assert g_ffp["6"]["inputs"]["lora_name"] == workflows.MINIMAX_H3_LIGHTX2V_TURBO_LORA
    assert g_ffp["7"]["inputs"]["lora_name"] == workflows.MINIMAX_H3_FFP_LORA
    assert "7q" not in g_ffp
    assert g_ffp["20"]["inputs"]["ref_images.ref_image_0"] == ["15_0", 0]
    assert g_ffp["20"]["inputs"]["ref_images.ref_image_1"] == ["15_1", 0]
    assert g_ffp["21"]["inputs"]["image"] == ["12", 0]
    assert g_ffp["24"]["inputs"]["sampler_name"] == "euler"
    assert g_ffp["25"]["class_type"] == "BasicScheduler"
    assert g_ffp["25"]["inputs"]["steps"] == 8
    assert g_ffp["30"]["class_type"] == "SaveVideo"

    # LightX2V-Silver + DaSiWa Motion Combat quality LoRA (single optional quality LoRA)
    g_combat = workflows.build_minimax_h3_workflow(
        src_video_rel="stage/in.mp4",
        ref_image_rels=["stage/kf.png"],
        prompt_text="vfx_edit: action <Picture 1>",
        output_prefix="stage/out_combat",
        quality_lora="motion_combat",
        quality_lora_strength=0.40,
    )
    assert g_combat["7q"]["inputs"]["lora_name"] == workflows.MINIMAX_H3_COMBAT_LORA
    assert g_combat["7q"]["inputs"]["strength_model"] == 0.40
    assert g_combat["23"]["inputs"]["model"] == ["7q", 0]
    assert g_combat["25"]["inputs"]["model"] == ["7q", 0]

    # Legacy Pika Flex fallback (6-step and 8-step ManualSigmas + LCM + Shift 12.0)
    g_pika6 = workflows.build_minimax_h3_workflow(
        src_video_rel="stage/in.mp4",
        ref_image_rels=["stage/kf.png"],
        prompt_text="vfx_edit: <Picture 1>",
        output_prefix="stage/out_pika6",
        turbo_lora="pika_flex",
        steps=6,
    )
    assert g_pika6["4"]["inputs"]["shift_video"] == 12.0
    assert g_pika6["6"]["inputs"]["lora_name"] == workflows.MINIMAX_H3_TURBO_LORA
    assert g_pika6["24"]["inputs"]["sampler_name"] == "lcm"
    assert g_pika6["25"]["inputs"]["sigmas"] == workflows.MINIMAX_H3_SIGMAS_6STEP

    g_style = workflows.build_minimax_h3_workflow(
        src_video_rel="stage/in.mp4",
        ref_image_rels=["stage/kf.png"],
        prompt_text="style_transfer: <Picture 1>",
        output_prefix="stage/out_style",
        h3_mode="style_transfer",
        turbo_lora="pika_flex",
        steps=8,
    )
    assert g_style["7"]["inputs"]["lora_name"] == workflows.MINIMAX_H3_STYLE_LORA
    assert g_style["25"]["inputs"]["sigmas"] == workflows.MINIMAX_H3_SIGMAS_8STEP

    g_cn = workflows.build_minimax_h3_workflow(
        src_video_rel="stage/in.mp4",
        ref_image_rels=["stage/kf.png"],
        prompt_text="IMAX space battle <Picture 1>",
        output_prefix="stage/out_cn",
        h3_mode="fun_control",
        quality_lora="cinematic_v1",
        quality_lora_strength=0.50,
    )
    assert "7" not in g_cn
    assert g_cn["7q"]["inputs"]["lora_name"] == workflows.MINIMAX_H3_CINEMATIC_LORA
    assert g_cn["8"]["class_type"] == "ModelPatchLoader"
    assert g_cn["9b"]["class_type"] == "MiniMaxH3FunControlNetApply"
    assert g_cn["21"]["inputs"]["image"] == ["15_0", 0]

    g_lms = workflows.build_minimax_h3_lms_repair_workflow(
        src_video_rel="stage/pass1.mp4",
        output_prefix="stage/pass2",
        width=896,
        height=672,
        h3_length=22,
    )
    assert g_lms["6"]["inputs"]["lora_name"] == workflows.MINIMAX_H3_TURBO_LORA
    assert g_lms["7"]["inputs"]["lora_name"] == workflows.MINIMAX_H3_LMS_REPAIR_ALT_LORA
    assert g_lms["25"]["inputs"]["sigmas"] == workflows.MINIMAX_H3_SIGMAS_6STEP
    assert g_lms["20"]["inputs"]["prompt"] == workflows.MINIMAX_H3_LMS_REPAIR_ALT_PROMPT
    assert g_lms["30"]["class_type"] == "SaveVideo"

    # Multi-anchor 4-beat transformation graph (Start + Early Beat + Mid Beat + End)
    g_tx = workflows.build_minimax_h3_workflow(
        src_video_rel="stage/src.mp4",
        ref_image_rels=["stage/f00.png", "stage/f04.png", "stage/f12.png", "stage/f27.png"],
        prompt_text="motion_transfer: <Picture 1> -> <Picture 2> -> <Picture 3> -> <Picture 4>",
        output_prefix="stage/tx_out",
        width=928,
        height=704,
        h3_length=39,
        h3_mode="motion_transfer",
        steps=8,
    )
    assert g_tx["7"]["inputs"]["lora_name"] == workflows.MINIMAX_H3_MOTION_LORA
    assert g_tx["25"]["class_type"] == "BasicScheduler"
    assert g_tx["25"]["inputs"]["steps"] == 8
    for i in range(4):
        assert g_tx["20"]["inputs"][f"ref_images.ref_image_{i}"] == [f"15_{i}", 0]
    assert g_tx["21"]["inputs"]["image"] == ["12", 0]


def test_h3_models_and_dojo_clamping() -> None:
    from app import job_queue, main  # verify full backend imports cleanly

    assert job_queue is not None and main is not None
    p = models.ProjectCreate(name="H3 Test", default_video_model="minimax_h3")
    assert p.default_video_model == "minimax_h3"
    r = models.QueueVideosRequest(mode="single", model_id="minimax_h3", chunk_ids=["chk_1"])
    assert r.model_id == "minimax_h3"
    d = models.DojoSessionCreateRequest(stage="video", chunk_ids=["chk_1"], video_model_id="minimax_h3")
    assert d.video_model_id == "minimax_h3"

    clamped = dojo_engine.clamp_dojo_params(
        "video",
        "minimax_h3",
        {"h3_mode": "style_transfer", "turbo_lora": "pika_flex", "steps": 9, "task_lora_strength": 2.5, "quality_lora": "motion_combat", "quality_lora_strength": 1.8, "megapixels": 5.0, "lms_repair_pass": True},
    )
    assert clamped["h3_mode"] == "style_transfer"
    assert clamped["turbo_lora"] == "pika_flex"
    assert clamped["steps"] == 8
    assert clamped["task_lora_strength"] == 1.25
    assert clamped["quality_lora"] == "motion_combat"
    assert clamped["quality_lora_strength"] == 1.0
    assert clamped["megapixels"] == 1.5
    assert clamped["lms_repair_pass"] is True
    assert "minimax_h3_mode_showdown" in dojo_engine.MATRIX_TEMPLATES
    assert any(m["id"] == "minimax_h3" for m in workflows.MODEL_CATALOG["video"])


def test_compute_h3_dims_exact_aspect_and_17k_plus_5_presets() -> None:
    # 4:3 (960x720) at 0.65 MP -> exact 896x672 (0.000% aspect error, mod-32)
    w, h = media.compute_h3_dims(960, 720, 0.65)
    assert (w, h) == (896, 672)
    assert w % 32 == 0 and h % 32 == 0
    assert abs((w / h) - (960 / 720)) < 1e-6

    # 4:3 at 0.80 MP -> exact 1024x768
    w2, h2 = media.compute_h3_dims(960, 720, 0.80)
    assert (w2, h2) == (1024, 768)
    assert abs((w2 / h2) - (960 / 720)) < 1e-6

    # 16:9 (1280x720) at 0.65 MP -> exact 1024x576
    w3, h3 = media.compute_h3_dims(1280, 720, 0.65)
    assert (w3, h3) == (1024, 576)
    assert abs((w3 / h3) - (1280 / 720)) < 1e-6

    # 9:16 (720x1280) at 0.65 MP -> exact 576x1024
    w4, h4 = media.compute_h3_dims(720, 1280, 0.65)
    assert (w4, h4) == (576, 1024)
    assert abs((w4 / h4) - (720 / 1280)) < 1e-6

    # Recommended MiniMax H3 17k+5 presets hit exact zero padding
    for preset in (107, 124, 141):
        assert media.next_h3_17n_plus_5(preset) == preset
