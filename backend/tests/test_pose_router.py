from __future__ import annotations

from pathlib import Path

from app import pose_router


def test_style_shift_anchor_route_prefers_qwen_for_geometry_lock():
    route = pose_router.select_style_shift_anchor_route(
        available_unets=["flux2_dev_fp8mixed.safetensors", "qwen_image_edit_2511_fp8mixed.safetensors"],
        preserve_exact_scene_geometry=True,
        source_is_sparse_lineart=True,
        has_shaded_base_render=True,
    )
    assert route["model_id"] == "qwen_edit_2511"
    assert route["denoise"] == 0.86
    assert route["guide_source"] == "base_render"
    assert route["min_edge_alignment"] >= 0.55


def test_style_shift_anchor_route_falls_back_to_flux2():
    route = pose_router.select_style_shift_anchor_route(
        available_unets=["flux2_dev_fp8mixed.safetensors"],
        preserve_exact_scene_geometry=True,
        source_is_sparse_lineart=False,
        has_shaded_base_render=False,
    )
    assert route["model_id"] == "flux2_dev"
    assert route["guide_source"] == "source_clip"


def test_select_replacement_route_picks_track_b_blender_for_cartoon_to_human_prop_grip(tmp_path: Path):
    fake_blender = tmp_path / "blender.exe"
    fake_blender.write_bytes(b"stub")

    plan = pose_router.select_replacement_route(
        source_domain="cartoon",
        target_is_humanoid=True,
        proportion_mismatch=True,
        interaction="prop_grip_occlusion",
        available_checkpoints=["ltx-2.3-22b-dev-fp8.safetensors", "sdpose_wholebody_fp16.safetensors"],
        available_unets=[
            "flux2_dev_fp8mixed.safetensors",
            "qwen_image_edit_2511_fp8mixed.safetensors",
            "minimax_h3_ref2va_pruned_fp8_scaled.safetensors",
        ],
        available_detection_models=["sam_3d_body_dinov3_bf16.safetensors"],
        blender_bin=str(fake_blender),
    )
    assert plan.track_id == "track_b_blender_3d_ik_h3"
    assert plan.pose_extractor == "sdpose_ood"
    assert plan.requires_proportion_retarget is True
    assert plan.clean_plate_model == "qwen_edit_2511"
    assert plan.clean_plate_denoise == 1.0
    assert plan.anchor_model == "qwen_edit_2511"
    assert plan.video_engine == "minimax_h3_ffp"
    assert plan.use_3d_holdout_occlusion is True
    assert plan.run_sam3d_post_qa is True


def test_select_replacement_route_picks_track_c_dense_fun_control_for_same_proportion_human():
    plan = pose_router.select_replacement_route(
        source_domain="human",
        target_is_humanoid=True,
        proportion_mismatch=False,
        interaction="ground_contact",
        available_checkpoints=["sam3.1_multiplex_fp16.safetensors"],
        available_unets=[
            "qwen_image_edit_2511_fp8mixed.safetensors",
            "minimax_h3_ref2va_pruned_fp8_scaled.safetensors",
        ],
        available_model_patches=["minimax_h3_fun_controlnet_union_2.0_pruned_bf16.safetensors"],
        available_detection_models=["sam_3d_body_dinov3_bf16.safetensors"],
        blender_bin=None,
    )
    assert plan.track_id == "track_c_minimax_h3_fun_control_dense"
    assert plan.pose_extractor == "sam3d_body"
    assert "sparse" not in plan.control_signal
    assert "dense" in plan.control_signal


def test_select_replacement_route_falls_back_to_track_a_vace_without_blender_or_h3(monkeypatch):
    monkeypatch.setattr(pose_router, "resolve_blender_binary", lambda explicit_path=None: None)
    plan = pose_router.select_replacement_route(
        source_domain="anime",
        target_is_humanoid=True,
        proportion_mismatch=True,
        interaction="ground_contact",
        available_checkpoints=["sdpose_wholebody_fp16.safetensors"],
        available_unets=["flux2_dev_fp8mixed.safetensors", "wan2.2_fun_vace_high_noise_14B_fp8_scaled.safetensors"],
        blender_bin=None,
    )
    assert plan.track_id == "track_a_python_25d_pose_comfy"
    assert plan.video_engine == "wan22_vace"
    assert plan.use_3d_holdout_occlusion is False


def test_sdpose_and_sam3d_workflow_builders_emit_valid_graphs():
    g_sd = pose_router.build_sdpose_ood_video_workflow(src_video_rel="in.mp4", fps=16.0)
    assert g_sd["4"]["class_type"] == "SDPoseKeypointExtractor"
    assert g_sd["5"]["class_type"] == "SDPoseDrawKeypoints"
    assert g_sd["7"]["class_type"] == "SaveVideo"

    g_s3d = pose_router.build_sam3d_body_mesh_workflow(src_video_rel="man.mp4", shader="normals", overlay_background=False)
    assert g_s3d["6"]["class_type"] == "SAM3DBody_Loader"
    assert g_s3d["7"]["class_type"] == "SAM3DBody_Predict"
    assert g_s3d["8"]["inputs"]["render_style.shader"] == "normals"
    assert "background" not in g_s3d["8"]["inputs"]
