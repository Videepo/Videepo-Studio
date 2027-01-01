"""
Multi-Tool Pose, Clean-Plate & Scene-Integration Router for Videepo Studio.

Empirically calibrated decision engine selecting the highest-fidelity tool combination across:
  1. `SDPose-OOD` (`sdpose_wholebody_fp16.safetensors`) — Out-of-distribution 134-keypoint extraction
     for cartoon, anime, mascot, and stylized non-human source performances.
  2. `SAM3DBody` (`sam_3d_body_dinov3_bf16.safetensors`) — 3D MHR body mesh, 21-finger hand refinement,
     normals/depth/skeleton rendering, `.glb`/`.bvh` export, and post-render 3D foot-plant/grip QA
     for realistic human subjects.
  3. `Headless Blender 3D IK + Holdout Blocking` (`blender.exe --background --factory-startup --python ...`) —
     Camera-calibrated 3D prop/mannequin blocking with analytical 2-bone IK hand-to-prop locks and
     `ShaderNodeHoldout` Z-buffered foreground occlusion (`~0.14s/frame` on Eevee Next).
  4. `Qwen-Image-Edit-2511` (`denoise=1.0` Kontext multi-reference in-scene anchoring & `0.97+` edge-locked
     clean-plate removal without Telea smudge artifacts; `denoise=0.84–0.88` for strict silhouette style shifts).
  5. `Wan 2.2 Fun VACE 14B` vs `MiniMax H3 FFP` vs `MiniMax H3 FunControlNet Union 2.0` video propagation
     (including explicit guard against sparse black-canvas stick control on FunControlNet Union 2.0).
"""

from __future__ import annotations

import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


VALID_SOURCE_DOMAINS = ("cartoon", "anime", "stylized", "non_human", "human", "prop_only")
VALID_INTERACTION_COMPLEXITIES = ("none", "ground_contact", "prop_grip_occlusion")


@dataclass(frozen=True)
class ReplacementRoutePlan:
    track_id: str
    pose_extractor: str
    requires_proportion_retarget: bool
    blocking_engine: str
    clean_plate_model: str
    clean_plate_denoise: float
    anchor_model: str
    anchor_denoise: float
    video_engine: str
    control_signal: str
    use_3d_holdout_occlusion: bool
    run_sam3d_post_qa: bool
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def resolve_blender_binary(explicit_path: Optional[str] = None) -> Optional[str]:
    """
    Locate a working local `blender` CLI executable without requiring system PATH modification.
    Checks `explicit_path`, `VIDEEPO_BLENDER_BIN`, `VIDEEPO_TOOLS_DIR`, `PATH`, and standard OS locations.
    """
    candidates: List[Path] = []
    for raw in (explicit_path, os.environ.get("VIDEEPO_BLENDER_BIN")):
        if raw and str(raw).strip():
            candidates.append(Path(str(raw).strip()))

    which_hit = shutil.which("blender")
    if which_hit:
        candidates.append(Path(which_hit))

    search_roots = [
        Path(r"C:\Program Files\Blender Foundation"),
        Path("/opt/blender"),
        Path("/usr/local/bin"),
    ]
    env_tools = (os.environ.get("VIDEEPO_TOOLS_DIR") or "").strip()
    if env_tools:
        search_roots.insert(0, Path(env_tools))
    for root in search_roots:
        if not root.exists():
            continue
        if root.is_file():
            candidates.append(root)
            continue
        for sub in sorted(root.glob("blender*"), reverse=True):
            if sub.is_file() and sub.name.lower() in ("blender", "blender.exe"):
                candidates.append(sub)
            elif sub.is_dir():
                exe = sub / ("blender.exe" if os.name == "nt" else "blender")
                if exe.is_file():
                    candidates.append(exe)

    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def select_style_shift_anchor_route(
    *,
    available_unets: Sequence[str],
    preserve_exact_scene_geometry: bool = True,
    source_is_sparse_lineart: bool = False,
    has_shaded_base_render: bool = False,
) -> Dict[str, Any]:
    """
    Choose the optimal keyframe model & input source for `full_frame` or `sam3_mask` style shifts.

    Empirical benchmark finding (Steamboat 1928 Industrial Cyber-Mech test):
      - Feeding sparse 2D ink line-art directly into `FLUX.2 ReferenceLatent` drifted the wooden riverboat
        deck into a metal car cockpit (`edge_alignment = 0.34` even from 35mm base).
      - Anchoring off the 3D-shaded `base_render` via `Qwen-Image-Edit-2511` (`denoise = 0.86`) locked
        100% of the wooden ship's wheel, lifebuoy, and 1928 character proportions (`edge_alignment = 0.68`).
    """
    unets_low = {str(u).lower() for u in (available_unets or [])}
    has_qwen = any("qwen_image_edit" in u for u in unets_low)
    guide_source = "base_render" if (source_is_sparse_lineart and has_shaded_base_render) else "source_clip"

    if preserve_exact_scene_geometry and has_qwen:
        return {
            "model_id": "qwen_edit_2511",
            "denoise": 0.86,
            "guide_source": guide_source,
            "min_edge_alignment": 0.58,
            "rationale": (
                "Qwen-Image-Edit-2511 (denoise=0.86) preserves ~2x tighter background/prop edge alignment "
                "(0.68 vs 0.34) than FLUX.2 ReferenceLatent during heavy material restyles."
            ),
        }
    return {
        "model_id": "flux2_dev",
        "denoise": 1.0,
        "guide_source": guide_source,
        "min_edge_alignment": 0.45,
        "rationale": "FLUX.2 [dev] fallback when Qwen-Image-Edit-2511 is unavailable or loose redesign is requested.",
    }


def select_replacement_route(
    *,
    source_domain: str = "cartoon",
    target_is_humanoid: bool = True,
    proportion_mismatch: bool = True,
    interaction: str = "prop_grip_occlusion",
    available_checkpoints: Sequence[str] = (),
    available_unets: Sequence[str] = (),
    available_model_patches: Sequence[str] = (),
    available_detection_models: Sequence[str] = (),
    blender_bin: Optional[str] = None,
) -> ReplacementRoutePlan:
    """
    Select the optimal multi-tool cast/object replacement architecture (`Track A` vs `Track B` vs `Track C`)
    based on live model/tool inventory and shot physics requirements.
    """
    s_dom = source_domain if source_domain in VALID_SOURCE_DOMAINS else "stylized"
    inter = interaction if interaction in VALID_INTERACTION_COMPLEXITIES else "ground_contact"

    ckpts_low = {str(c).lower() for c in available_checkpoints}
    unets_low = {str(u).lower() for u in available_unets}
    patches_low = {str(p).lower() for p in available_model_patches}
    dets_low = {str(d).lower() for d in available_detection_models}

    has_sdpose_ood = any("sdpose" in c for c in ckpts_low)
    has_sam3d_body = any("sam_3d_body" in d or "sam3d" in d for d in dets_low)
    has_qwen_edit = any("qwen_image_edit" in u for u in unets_low)
    has_minimax_h3 = any("minimax_h3" in u for u in unets_low)
    has_wan_vace = any("vace" in u for u in unets_low)
    has_fun_cn = any("fun_controlnet" in p for p in patches_low)
    resolved_blender = blender_bin or resolve_blender_binary()

    # 1. Clean-Plate & In-Scene Anchor Selection:
    # Benchmark proved Qwen-Image-Edit-2511 at `denoise=1.0` directly on raw Frame 0 achieves `0.976` background
    # edge lock with zero Telea smudge silhouettes.
    cp_model = "qwen_edit_2511" if has_qwen_edit else "flux2_dev"
    cp_denoise = 1.0
    anc_model = "qwen_edit_2511" if has_qwen_edit else "flux2_dev"
    anc_denoise = 1.0

    # 2. Source Pose Extractor Selection:
    if s_dom == "prop_only":
        pose_ext = "sam3_mask_ellipse"
        needs_retarget = False
    elif s_dom == "human" and has_sam3d_body:
        pose_ext = "sam3d_body"
        needs_retarget = bool(proportion_mismatch)
    elif has_sdpose_ood:
        pose_ext = "sdpose_ood"
        needs_retarget = bool(proportion_mismatch or s_dom in ("cartoon", "anime", "non_human"))
    else:
        pose_ext = "optical_flow_kinematics"
        needs_retarget = True

    # 3. Track Routing (`Track B` Blender 3D IK + Holdout vs `Track A` VACE/2.5D vs `Track C` Dense FunControlNet):
    # Case 1: Cross-proportion cast replacement OR physical 3D prop grip/occlusion -> Track B (Headless Blender + H3 FFP)
    if (
        resolved_blender
        and has_minimax_h3
        and (inter == "prop_grip_occlusion" or (proportion_mismatch and target_is_humanoid))
    ):
        return ReplacementRoutePlan(
            track_id="track_b_blender_3d_ik_h3",
            pose_extractor=pose_ext,
            requires_proportion_retarget=needs_retarget,
            blocking_engine="headless_blender_eevee_ik_holdout",
            clean_plate_model=cp_model,
            clean_plate_denoise=cp_denoise,
            anchor_model=anc_model,
            anchor_denoise=anc_denoise,
            video_engine="minimax_h3_ffp",
            control_signal="shaded_3d_inscene_composite",
            use_3d_holdout_occlusion=(inter == "prop_grip_occlusion"),
            run_sam3d_post_qa=bool(target_is_humanoid and has_sam3d_body),
            rationale=(
                "Cross-proportion or hand-on-prop replacement requires true 3D camera perspective, 2-bone IK "
                "prop contact, ground contact shadows, and ShaderNodeHoldout Z-occlusion (Track B: Blender + "
                "Qwen-Edit-2511 denoise=1.0 + MiniMax H3 FFP), avoiding 2D dwarf-scaling and VACE contrast drift."
            ),
        )

    # Case 2: Same-silhouette structural region regeneration with dense Canny/Depth edges -> Track C (FunControlNet Union 2.0)
    # Guardrail: NEVER feed sparse black-canvas OpenPose sticks into FunControlNet Union 2.0 (causes f0 shadow crush & limb dropout).
    if (not proportion_mismatch) and s_dom in ("human", "prop_only") and has_minimax_h3 and has_fun_cn:
        return ReplacementRoutePlan(
            track_id="track_c_minimax_h3_fun_control_dense",
            pose_extractor=pose_ext,
            requires_proportion_retarget=False,
            blocking_engine="sam3d_mesh_or_dense_canny",
            clean_plate_model=cp_model,
            clean_plate_denoise=cp_denoise,
            anchor_model=anc_model,
            anchor_denoise=anc_denoise,
            video_engine="minimax_h3_fun_control",
            control_signal="dense_canny_or_sam3d_mesh_normals",
            use_3d_holdout_occlusion=False,
            run_sam3d_post_qa=bool(target_is_humanoid and has_sam3d_body),
            rationale=(
                "Same-proportion structural in-place replacement uses MiniMax H3 FunControlNet Union 2.0 "
                "with dense Canny or SAM3DBody mesh normals (never sparse black-canvas stick figures)."
            ),
        )

    # Case 3: Pure ComfyUI / Python 2.5D Pose-Blocked Fallback -> Track A (Wan 2.2 VACE 14B or MiniMax H3 FFP)
    vid_eng = "minimax_h3_ffp" if has_minimax_h3 else ("wan22_vace" if has_wan_vace else "ltx23")
    ctrl_sig = "shaded_25d_pose_proxy" if vid_eng == "minimax_h3_ffp" else "canny_25d_pose_proxy"
    return ReplacementRoutePlan(
        track_id="track_a_python_25d_pose_comfy",
        pose_extractor=pose_ext,
        requires_proportion_retarget=needs_retarget,
        blocking_engine="python_25d_retargeted_mannequin",
        clean_plate_model=cp_model,
        clean_plate_denoise=cp_denoise,
        anchor_model=anc_model,
        anchor_denoise=anc_denoise,
        video_engine=vid_eng,
        control_signal=ctrl_sig,
        use_3d_holdout_occlusion=False,
        run_sam3d_post_qa=bool(target_is_humanoid and has_sam3d_body),
        rationale=(
            "Zero-3D-dependency pose-retargeted replacement when Blender is absent or the subject has no "
            "complex 3D prop occlusion."
        ),
    )


def build_sdpose_ood_video_workflow(
    *,
    src_video_rel: str,
    output_prefix: str = "videepo_stage/sdpose_ood",
    fps: float = 16.0,
    score_threshold: float = 0.25,
    batch_size: int = 16,
    ckpt_name: str = "sdpose_wholebody_fp16.safetensors",
) -> Dict[str, Any]:
    """Native ComfyUI 0.37+ SDPose-OOD 134-keypoint cartoon/stylized/human pose extraction graph. SaveVideo is node '7'."""
    return {
        "1": {"class_type": "LoadVideo", "inputs": {"file": src_video_rel}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "3": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
        "4": {
            "class_type": "SDPoseKeypointExtractor",
            "inputs": {
                "model": ["3", 0],
                "vae": ["3", 2],
                "image": ["2", 0],
                "batch_size": int(max(1, min(64, batch_size))),
            },
        },
        "5": {
            "class_type": "SDPoseDrawKeypoints",
            "inputs": {
                "keypoints": ["4", 0],
                "draw_body": True,
                "draw_hands": True,
                "draw_face": True,
                "draw_feet": True,
                "stick_width": 4,
                "face_point_size": 3,
                "score_threshold": float(max(0.05, min(0.95, score_threshold))),
                "draw_head": True,
            },
        },
        "6": {"class_type": "CreateVideo", "inputs": {"images": ["5", 0], "fps": float(max(1.0, fps))}},
        "7": {
            "class_type": "SaveVideo",
            "inputs": {"video": ["6", 0], "filename_prefix": output_prefix, "format": "mp4", "codec": "h264"},
        },
    }


def build_sam3d_body_mesh_workflow(
    *,
    src_video_rel: str,
    mask_prompt: str = "person",
    output_prefix: str = "videepo_stage/sam3d_body_mesh",
    width: int = 960,
    height: int = 720,
    fps: float = 16.0,
    shader: str = "rainbow",
    opacity: float = 0.78,
    overlay_background: bool = True,
    sam3_ckpt: str = "sam3.1_multiplex_fp16.safetensors",
    sam3d_model: str = "sam_3d_body_dinov3_bf16.safetensors",
) -> Dict[str, Any]:
    """
    Native ComfyUI 0.37+ SAM 3.1 + SAM3DBody 3D MHR human body & 21-finger hand mesh extraction graph.
    Supports `shader` in `('default', 'normals', 'rainbow', 'depth')` for dense 3D ControlNet conditioning or QA.
    SaveVideo is node '10'.
    """
    eff_shader = shader if shader in ("default", "normals", "rainbow", "depth") else "normals"
    render_inputs: Dict[str, Any] = {
        "pose_data": ["7", 0],
        "width": int(width),
        "height": int(height),
        "render_style": "mesh",
        "render_style.shader": eff_shader,
        "render_style.opacity": float(max(0.05, min(1.0, opacity))),
        "render_style.person_palette_falloff": 1.0,
        "render_style.region": "full_body",
    }
    if eff_shader == "rainbow":
        render_inputs["render_style.shader.rainbow_tilt_z"] = -35.0
        render_inputs["render_style.shader.rainbow_tilt_x"] = 0.0
    if overlay_background:
        render_inputs["background"] = ["4", 0]

    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": sam3_ckpt}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": mask_prompt}},
        "3": {"class_type": "LoadVideo", "inputs": {"file": src_video_rel}},
        "4": {"class_type": "GetVideoComponents", "inputs": {"video": ["3", 0]}},
        "5": {
            "class_type": "SAM3_VideoTrack",
            "inputs": {
                "images": ["4", 0],
                "model": ["1", 0],
                "conditioning": ["2", 0],
                "detection_threshold": 0.40,
                "max_objects": 4,
                "detect_interval": 1,
            },
        },
        "6": {"class_type": "SAM3DBody_Loader", "inputs": {"model_file": sam3d_model}},
        "7": {
            "class_type": "SAM3DBody_Predict",
            "inputs": {
                "sam3d_body_model": ["6", 0],
                "image": ["4", 0],
                "run_hand_refinement": True,
                "fov": 0.0,
                "batch_size": 24,
                "track_data": ["5", 0],
            },
        },
        "8": {"class_type": "SAM3DBody_Render", "inputs": render_inputs},
        "9": {"class_type": "CreateVideo", "inputs": {"images": ["8", 0], "fps": float(max(1.0, fps))}},
        "10": {
            "class_type": "SaveVideo",
            "inputs": {"video": ["9", 0], "filename_prefix": output_prefix, "format": "mp4", "codec": "h264"},
        },
    }
