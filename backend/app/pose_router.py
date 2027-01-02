"""
Multi-Tool Pose, Clean-Plate & Scene-Integration Router for Videepo Studio.

Empirically calibrated decision engine selecting the highest-fidelity tool combination across
all hardware tiers (Tier S 96GB Blackwell, Tier A 24GB, and Tier B 10-16GB Low VRAM):
  1. `SDPose-OOD` (`sdpose_wholebody_fp16.safetensors`, ~1.79 GB) — Out-of-distribution 134-keypoint
     extraction for cartoon, anime, mascot, and stylized non-human source performances.
  2. `SAM3DBody` (`sam_3d_body_dinov3_bf16.safetensors`, ~2.64 GB) — 3D MHR body mesh, 21-finger hand
     refinement, normals/depth/skeleton rendering, `.glb`/`.bvh` export, and post-render 3D foot-plant/grip QA.
  3. `Headless Blender 3D IK + Holdout Blocking` (`<1 GB VRAM`, `~0.14s/frame`) — Camera-calibrated 3D
     prop/mannequin blocking with analytical 2-bone IK hand-to-prop locks and `ShaderNodeHoldout` Z-occlusion.
  4. `Qwen-Image-Edit-2511` (FP8 on Tier S/A or `Q3_K_M.gguf` 9.24 GB on Tier B) — `denoise=1.0` Kontext
     multi-reference in-scene anchoring & `0.97+` edge-locked clean-plate removal without Telea smudge;
     `denoise=0.84–0.88` for strict silhouette style shifts (`0.68+` vs FLUX.2's `0.34` on 2D cartoons).
  5. Video propagation — `MiniMax H3` (FFP / FunControlNet Union 2.0 on >=48 GB Tier S) OR automatic
     Tier-B 12GB fallback to `LTX-2.3 22B` Distilled + IC-LoRA Union Control (`Q3_K_M.gguf`) or
     `Wan 2.2 Fun VACE 14B` (`Q3_K_M.gguf`).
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
    anchor_use_gguf: bool = False
    video_use_gguf: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _has_model_token(names: Sequence[str], tokens: Sequence[str]) -> bool:
    low = [str(n or "").lower() for n in (names or ())]
    return any(any(tok in n for tok in tokens) for n in low)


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
        Path.home() / "tools",
    ]
    try:
        from . import config as _cfg

        if _cfg.TOOLS_DIR.exists():
            search_roots.insert(0, _cfg.TOOLS_DIR)
    except Exception:
        pass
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
    available_gguf_unets: Sequence[str] = (),
    gpu_vram_gb: float = 0.0,
    preserve_exact_scene_geometry: bool = True,
    source_is_sparse_lineart: bool = False,
    has_shaded_base_render: bool = False,
) -> Dict[str, Any]:
    """
    Choose the optimal keyframe model & input source for `full_frame` or `sam3_mask` style shifts
    across both Tier S/A (FP8) and Tier B Low-VRAM (GGUF).

    Empirical benchmark finding (Steamboat 1928 tests):
      - Feeding sparse 2D ink line-art directly into `FLUX.2 ReferenceLatent` drifted scene geometry
        (`edge_alignment = 0.33–0.34`).
      - Anchoring via `Qwen-Image-Edit-2511` (`denoise = 0.86`, FP8 or `Q3_K_M.gguf` on 12GB) locks
        background architecture & character proportions (`edge_alignment = 0.68+`).
    """
    has_qwen_fp8 = _has_model_token(available_unets, ("qwen_image_edit", "qwen-image-edit"))
    has_qwen_gguf = _has_model_token(available_gguf_unets, ("qwen_image_edit", "qwen-image-edit"))
    has_klein = _has_model_token(
        [*available_unets, *available_gguf_unets],
        ("flux-2-klein-9b", "flux2-klein-9b", "flux_2_klein_9b", "klein-9b", "klein_9b"),
    )
    low_vram = bool(0.0 < float(gpu_vram_gb or 0.0) < 20.0)
    guide_source = "base_render" if (source_is_sparse_lineart and has_shaded_base_render) else "source_clip"

    if preserve_exact_scene_geometry and (has_qwen_fp8 or has_qwen_gguf):
        use_gguf = bool(has_qwen_gguf and (low_vram or not has_qwen_fp8))
        return {
            "model_id": "qwen_edit_2511",
            "use_gguf": use_gguf,
            "denoise": 0.86,
            "guide_source": guide_source,
            "min_edge_alignment": 0.58,
            "rationale": (
                "Qwen-Image-Edit-2511 "
                + ("(GGUF Q3_K_M on Low VRAM, " if use_gguf else "(FP8, ")
                + "denoise=0.86) preserves ~2x tighter background/prop edge alignment "
                "(0.68 vs 0.34) than FLUX.2 ReferenceLatent during heavy material restyles."
            ),
        }
    if low_vram and has_klein:
        klein_gguf = _has_model_token(available_gguf_unets, ("klein-9b", "klein_9b"))
        return {
            "model_id": "flux2_klein_9b",
            "use_gguf": klein_gguf,
            "denoise": 1.0,
            "guide_source": guide_source,
            "min_edge_alignment": 0.45,
            "rationale": "FLUX.2 Klein 9B Low-VRAM fallback when Qwen-Image-Edit-2511 is unavailable.",
        }
    return {
        "model_id": "flux2_dev",
        "use_gguf": False,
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
    available_gguf_unets: Sequence[str] = (),
    available_model_patches: Sequence[str] = (),
    available_detection_models: Sequence[str] = (),
    gpu_vram_gb: float = 0.0,
    blender_bin: Optional[str] = None,
    remote_blender_ready: bool = False,
) -> ReplacementRoutePlan:
    """
    Select the optimal multi-tool cast/object replacement architecture (`Track A` vs `Track B` vs `Track C`)
    based on live model/tool inventory, GPU VRAM tier, and shot physics requirements.
    """
    s_dom = source_domain if source_domain in VALID_SOURCE_DOMAINS else "stylized"
    inter = interaction if interaction in VALID_INTERACTION_COMPLEXITIES else "ground_contact"
    vram = float(gpu_vram_gb or 0.0)
    low_vram = bool(0.0 < vram < 20.0)

    has_sdpose_ood = _has_model_token(available_checkpoints, ("sdpose",))
    has_sam3d_body = _has_model_token(available_detection_models, ("sam_3d_body", "sam3d"))
    has_qwen_fp8 = _has_model_token(available_unets, ("qwen_image_edit", "qwen-image-edit"))
    has_qwen_gguf = _has_model_token(available_gguf_unets, ("qwen_image_edit", "qwen-image-edit"))
    has_qwen_edit = has_qwen_fp8 or has_qwen_gguf
    has_klein = _has_model_token(
        [*available_unets, *available_gguf_unets],
        ("flux-2-klein-9b", "flux2-klein-9b", "flux_2_klein_9b", "klein-9b", "klein_9b"),
    )
    has_minimax_h3 = _has_model_token(available_unets, ("minimax_h3",)) and (vram <= 0.0 or vram >= 48.0)
    has_wan_vace_fp8 = _has_model_token(available_unets, ("vace",))
    has_wan_vace_gguf = _has_model_token(available_gguf_unets, ("vace",))
    has_wan_vace = has_wan_vace_fp8 or has_wan_vace_gguf
    has_ltx23_fp8 = _has_model_token(available_checkpoints, ("ltx-2.3", "ltx2.3", "ltx_2.3"))
    has_ltx23_gguf = _has_model_token(available_gguf_unets, ("ltx-2.3", "ltx2.3", "ltx_2.3"))
    has_ltx23 = has_ltx23_fp8 or has_ltx23_gguf
    has_fun_cn = _has_model_token(available_model_patches, ("fun_controlnet",))
    resolved_blender = blender_bin or resolve_blender_binary()
    has_blender = bool(resolved_blender or remote_blender_ready)

    # 1. Clean-Plate & In-Scene Anchor Selection:
    # Qwen-Image-Edit-2511 (FP8 or Q3_K_M GGUF on 12GB) at denoise=1.0 directly on raw Frame 0 achieves
    # ~0.976 background edge lock with zero Telea smudge silhouettes.
    if has_qwen_edit:
        cp_model = "qwen_edit_2511"
        anc_model = "qwen_edit_2511"
        anc_use_gguf = bool(has_qwen_gguf and (low_vram or not has_qwen_fp8))
    elif low_vram and has_klein:
        cp_model = "flux2_klein_9b"
        anc_model = "flux2_klein_9b"
        anc_use_gguf = _has_model_token(available_gguf_unets, ("klein-9b", "klein_9b"))
    else:
        cp_model = "flux2_dev"
        anc_model = "flux2_dev"
        anc_use_gguf = False
    cp_denoise = 1.0
    anc_denoise = 1.0

    # 2. Source Pose Extractor Selection (SDPose-OOD 1.79 GB & SAM3DBody 2.64 GB fit effortlessly on 12GB):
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

    # 3. Track Routing (`Track B` Blender 3D IK + Holdout vs `Track A` VACE/LTX 2.5D vs `Track C` Dense FunControlNet):
    # Case 1a: Cross-proportion cast replacement OR physical 3D prop grip/occlusion on Tier S -> Track B (Blender + H3 FFP)
    if (
        has_blender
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
            anchor_use_gguf=anc_use_gguf,
            video_use_gguf=False,
            rationale=(
                "Cross-proportion or hand-on-prop replacement requires true 3D camera perspective, 2-bone IK "
                "prop contact, ground contact shadows, and ShaderNodeHoldout Z-occlusion (Track B: Blender + "
                "Qwen-Edit-2511 denoise=1.0 + MiniMax H3 FFP), avoiding 2D dwarf-scaling and VACE contrast drift."
            ),
        )

    # Case 1b: Cross-proportion / 3D prop grip on Tier B / Low VRAM (<48 GB) -> Track B Low-VRAM (Blender + LTX-2.3 / Wan VACE GGUF)
    if (
        has_blender
        and not has_minimax_h3
        and (has_ltx23 or has_wan_vace)
        and (inter == "prop_grip_occlusion" or (proportion_mismatch and target_is_humanoid))
    ):
        lv_vid = "ltx23_iclora" if has_ltx23 else "wan22_vace"
        lv_gguf = bool(has_ltx23_gguf if lv_vid == "ltx23_iclora" else has_wan_vace_gguf)
        return ReplacementRoutePlan(
            track_id="track_b_blender_3d_ik_low_vram",
            pose_extractor=pose_ext,
            requires_proportion_retarget=needs_retarget,
            blocking_engine="headless_blender_eevee_ik_holdout",
            clean_plate_model=cp_model,
            clean_plate_denoise=cp_denoise,
            anchor_model=anc_model,
            anchor_denoise=anc_denoise,
            video_engine=lv_vid,
            control_signal="canny_3d_inscene_composite",
            use_3d_holdout_occlusion=(inter == "prop_grip_occlusion"),
            run_sam3d_post_qa=bool(target_is_humanoid and has_sam3d_body),
            anchor_use_gguf=anc_use_gguf,
            video_use_gguf=lv_gguf,
            rationale=(
                "Tier-B Low-VRAM Track B: Headless Blender 3D IK + Holdout (<1 GB VRAM) + "
                f"{anc_model} ({'GGUF' if anc_use_gguf else 'FP8'}) + {lv_vid} "
                f"({'GGUF' if lv_gguf else 'FP8'}) delivers true 3D occlusion & prop grip without MiniMax H3."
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
            anchor_use_gguf=anc_use_gguf,
            video_use_gguf=False,
            rationale=(
                "Same-proportion structural in-place replacement uses MiniMax H3 FunControlNet Union 2.0 "
                "with dense Canny or SAM3DBody mesh normals (never sparse black-canvas stick figures)."
            ),
        )

    # Case 3: Pure ComfyUI / Python 2.5D Pose-Blocked Fallback -> Track A (H3 / Wan 2.2 VACE / LTX-2.3)
    if has_minimax_h3:
        vid_eng = "minimax_h3_ffp"
        vid_gguf = False
        ctrl_sig = "shaded_25d_pose_proxy"
    elif has_wan_vace:
        vid_eng = "wan22_vace"
        vid_gguf = bool(has_wan_vace_gguf and (low_vram or not has_wan_vace_fp8))
        ctrl_sig = "canny_25d_pose_proxy"
    else:
        vid_eng = "ltx23"
        vid_gguf = bool(has_ltx23_gguf and (low_vram or not has_ltx23_fp8))
        ctrl_sig = "canny_25d_pose_proxy"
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
        anchor_use_gguf=anc_use_gguf,
        video_use_gguf=vid_gguf,
        rationale=(
            "Zero-3D-dependency pose-retargeted replacement when Blender is absent or the subject has no "
            "complex 3D prop occlusion."
        ),
    )


def summarize_pose_and_layer_capabilities(
    avail_models: Dict[str, List[str]],
    avail_nodes: Sequence[str] = (),
    *,
    gpu_vram_gb: float = 0.0,
    blender_bin: Optional[str] = None,
    remote_blender_ready: bool = False,
) -> Dict[str, Any]:
    """Summarize live SAM 3.1, SDPose-OOD, SAM3DBody, Qwen-Edit, LTX-2.3, Wan-VACE, and Blender readiness."""
    ckpts = avail_models.get("checkpoints") or []
    unets = avail_models.get("diffusion_models") or []
    ggufs = avail_models.get("gguf_unets") or []
    nodes = set(avail_nodes or ())
    vram = float(gpu_vram_gb or 0.0)
    has_sam3 = _has_model_token(ckpts, ("sam3", "sam_3")) and (not nodes or "SAM3_VideoTrack" in nodes)
    has_sdpose = _has_model_token(ckpts, ("sdpose",)) and (not nodes or "SDPoseKeypointExtractor" in nodes)
    has_qwen = _has_model_token([*unets, *ggufs], ("qwen_image_edit", "qwen-image-edit"))
    has_ltx = _has_model_token([*ckpts, *ggufs], ("ltx-2.3", "ltx2.3", "ltx_2.3"))
    has_vace = _has_model_token([*unets, *ggufs], ("vace",))
    has_h3 = _has_model_token(unets, ("minimax_h3",)) and (vram <= 0.0 or vram >= 48.0)
    b_bin = blender_bin or resolve_blender_binary()
    return {
        "sam3_ready": has_sam3,
        "sdpose_ood_ready": has_sdpose,
        "qwen_edit_ready": has_qwen,
        "qwen_edit_gguf_ready": _has_model_token(ggufs, ("qwen_image_edit", "qwen-image-edit")),
        "ltx23_ready": has_ltx,
        "wan_vace_ready": has_vace,
        "minimax_h3_ready": has_h3,
        "object_masking_cpu_ready": True,
        "blender_ready": bool(b_bin or remote_blender_ready),
        "blender_transport": "local" if b_bin else ("gpu_agent" if remote_blender_ready else "none"),
        "style_shift_video_engine": "minimax_h3" if has_h3 else ("ltx23" if has_ltx else ("wan22_vace" if has_vace else "none")),
    }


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
