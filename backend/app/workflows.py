from __future__ import annotations

from typing import Any, Dict, List, Optional

# Verified local ComfyUI model filenames (./data/comfy)
FLUX2_UNET = "flux2_dev_fp8mixed.safetensors"
FLUX2_CLIP = "mistral_3_small_flux2_fp8.safetensors"
FLUX2_VAE = "flux2-vae.safetensors"

# Tier B / Fast 4-step FLUX.2 Klein 9B (native 12 GB VRAM fit, 39s warm!)
FLUX2_KLEIN_9B_GGUF = "flux-2-klein-9b-Q6_K.gguf"
FLUX2_KLEIN_9B_CLIP = "qwen_3_8b_fp8mixed.safetensors"

QWEN_UNET = "qwen_image_edit_2511_fp8mixed.safetensors"
QWEN_GGUF = "qwen-image-edit-2511-Q3_K_M.gguf"
QWEN_CLIP = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
QWEN_VAE = "qwen_image_vae.safetensors"

LTX23_CKPT = "ltx-2.3-22b-dev-fp8.safetensors"
LTX23_GGUF = "ltx-2.3-22b-dev-Q3_K_M.gguf"
LTX23_VIDEO_VAE = "ltx-2.3-22b-dev_video_vae.safetensors"
LTX23_AUDIO_VAE = "ltx-2.3-22b-dev_audio_vae.safetensors"
LTX23_CONNECTORS = "ltx-2.3-22b-dev_embeddings_connectors.safetensors"
LTX23_TEXT_ENC = "gemma_3_12B_it_fp8_scaled.safetensors"
LTX23_IC_LORA = "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"
LTX23_DISTILLED_LORA = "ltx_2.3_22b_distilled_1.1_lora_dynamic_fro09_avg_rank_111_bf16.safetensors"
LTX23_UPSCALER = "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"

WAN_HIGH_UNET = "wan2.2_fun_vace_high_noise_14B_fp8_scaled.safetensors"
WAN_LOW_UNET = "wan2.2_fun_vace_low_noise_14B_fp8_scaled.safetensors"
WAN_HIGH_GGUF = "Wan2.2-VACE-Fun-A14B-high-noise-Q3_K_M.gguf"
WAN_LOW_GGUF = "Wan2.2-VACE-Fun-A14B-low-noise-Q3_K_M.gguf"
WAN_CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
WAN_VAE = "wan_2.1_vae.safetensors"

# Verified MiniMax H3 ref2va + Alissonerdx native-node LoRA stack (ComfyUI 0.37.0 core nodes only)
MINIMAX_H3_UNET = "minimax_h3_ref2va_pruned_fp8_scaled.safetensors"
MINIMAX_H3_CLIP = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
MINIMAX_H3_VAE = "minimax_h3_video_vae_fp16.safetensors"
MINIMAX_H3_TURBO_LORA = "pika_h3_flex_ref2va_v1_bf16.safetensors"
MINIMAX_H3_LIGHTX2V_TURBO_LORA = "minimax_h3_LightX2V_Silver_ref2v_8step_50-50_fro0995_turbo_lora.safetensors"
MINIMAX_H3_CINEMATIC_LORA = "minimax_h3_cinematic_v1_pruned.safetensors"
MINIMAX_H3_COMBAT_LORA = "DaSiWa-MMH3-Motion-Combat-Reasoning_r128.safetensors"
MINIMAX_H3_FFP_LORA = "minimax_h3_motion_transfer_ffp_v1.0_ref2va.safetensors"
MINIMAX_H3_MOTION_LORA = "minimax_h3_motion_transfer_v1.0_ref2va.safetensors"
MINIMAX_H3_STYLE_LORA = "minimax_h3_style_transfer_v1.0_r64.safetensors"
MINIMAX_H3_LMS_REPAIR_ALT_LORA = "minimax_h3_lms_v1.0_repair_alternative_fro99.safetensors"
MINIMAX_H3_FUN_CN_PATCH = "minimax_h3_fun_controlnet_union_2.0_pruned_bf16.safetensors"
MINIMAX_H3_SIGMAS_6STEP = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"
MINIMAX_H3_SIGMAS_8STEP = "1.0, 0.980392, 0.945946, 0.888889, 0.8, 0.666667, 0.48, 0.25, 0.0"
MINIMAX_H3_LMS_REPAIR_ALT_PROMPT = (
    "integrated_multimodal_description: Repair this video. Remove the comb-like streaks, jagged edges, "
    "ghosting and crumbled pixels around hair, particles and moving outlines, and restore small distant faces "
    "to natural, coherent faces. Hair strands, fabric, water and edges become clean and continuous. The content, "
    "framing, motion, lighting, colors and level of sharpness stay the same. Enhance this video with sharp, crisp "
    "details while preserving a natural photorealistic appearance. The content, framing, motion, lighting and "
    "colors stay the same. Everything is in clean focus, with clear edges and fine natural detail.\n"
    "overall_soundscape: None.\n"
    "non_diegetic_music: None."
)

MODEL_CATALOG: Dict[str, Any] = {
    "image": [
        {
            "id": "flux2_dev",
            "label": "FLUX.2 [dev] (Default)",
            "description": "High-fidelity FLUX.2 dev FP8 image editing with chained ReferenceLatent support.",
            "default_params": {"steps": 28, "guidance": 4.0, "seed": 42},
        },
        {
            "id": "flux2_klein_9b",
            "label": "FLUX.2 Klein 9B (Fast 4-Step / 12 GB)",
            "description": "Distilled 4-step FLUX.2 Klein 9B (GGUF/FP8 + Qwen3 8B) — native 12 GB VRAM fit (~39s warm) and instant draft mode on high-VRAM GPUs.",
            "default_params": {"steps": 4, "guidance": 1.0, "seed": 42},
        },
        {
            "id": "qwen_edit_2511",
            "label": "Qwen-Image-Edit-2511",
            "description": "Multi-reference Qwen-Image-Edit 2511 (FP8 / GGUF) with turnaround sheet awareness and negative prompt.",
            "default_params": {"steps": 30, "cfg": 4.5, "denoise": 1.0, "seed": 7823},
        },
    ],
    "video": [
        {
            "id": "ltx23",
            "label": "LTX-2.3 22B (Default)",
            "description": "LTX-2.3 22B FP8 + IC-LoRA Union Control (Canny V2V) + optional 2x spatial upscaler (8n+1 frames).",
            "default_params": {
                "stage1_mode": "dev",
                "stage1_steps": 25,
                "stage1_cfg": 3.0,
                "use_nag": True,
                "nag_scale": 5.0,
                "nag_alpha": 0.5,
                "nag_tau": 1.5,
                "control_mode": "canny",
                "context_windows": "auto",
                "two_stage_upscale": True,
                "ic_lora_strength": 1.0,
                "guide_strength": 1.0,
                "canny_low": 0.18,
                "canny_high": 0.45,
                "frame0_s1_strength": 0.9,
                "frame0_s2_strength": 1.0,
                "seed": 42,
            },
        },
        {
            "id": "wan22_vace",
            "label": "Wan 2.2 Fun VACE 14B",
            "description": "Dual High/Low noise Wan 2.2 Fun VACE with Canny motion control, optional FLF2V & dual-ref (4n+1 frames).",
            "default_params": {
                "steps": 20,
                "high_end_step": 10,
                "wan_shift": 8.0,
                "cfg": 5.0,
                "vace_strength": 0.80,
                "canny_low": 0.24,
                "canny_high": 0.55,
                "pin_frame0": True,
                "stabilize_exposure": True,
                "normalize_latent_start": True,
                "control_mode": "canny",
                "context_windows": "auto",
                "seed": 7823,
            },
        },
        {
            "id": "minimax_h3",
            "label": "MiniMax H3 ref2va (LightX2V 8s + Multi-Ref)",
            "description": "MiniMax H3 FP8 + Blackwell NVFP4 Qwen3-VL + LightX2V-Silver 8-step turbo + Alissonerdx FFP / Motion / Style LoRAs + optional DaSiWa Combat or Cinematic V1 quality LoRA (17n+5 frames).",
            "default_params": {
                "h3_mode": "ffp",
                "turbo_lora": "lightx2v_silver_8s",
                "steps": 8,
                "shift_video": 10.0,
                "shift_audio": 3.0,
                "task_lora_strength": 1.0,
                "quality_lora": "none",
                "quality_lora_strength": 0.45,
                "ref_image_size": "match",
                "use_char_sheets": True,
                "lms_repair_pass": False,
                "megapixels": 0.65,
                "seed": 42,
            },
        },
    ],
}


def build_multiref_style_prompt(
    char_refs: List[dict],
    base_prompt: str = "",
    *,
    style_is_default: bool = True,
) -> str:
    if not char_refs:
        return base_prompt

    any_sheet = any(bool(r.get("is_sheet", False)) for r in char_refs)
    sheet_guard = (
        " Do NOT reproduce the multi-view turnaround sheet layout, duplicate copies of the "
        "character, studio grey backdrop, or blueprint grid lines."
        if any_sheet
        else ""
    )
    custom_style = (base_prompt or "").strip() if not style_is_default else ""

    if len(char_refs) == 1 and char_refs[0].get("role") == "style":
        if custom_style:
            return (
                f"TARGET ART STYLE: {custom_style} Transfer the exact rendering style, shading, "
                "palette, and lighting of image 2 onto the scene in image 1. Keep EVERY subject, "
                "character count, pose, camera angle, and spatial composition strictly from image 1—"
                "use image 2 ONLY as the target visual style reference."
            )
        return (
            "Transfer the exact photorealistic live-action film rendering style, material "
            "craftsmanship, cinematic lighting, color grading, and 35mm IMAX VFX realism of "
            "image 2 onto the scene in image 1. Keep EVERY subject, character count, pose, "
            "camera angle, and spatial composition strictly from image 1—use image 2 ONLY as "
            "the target material and cinematography style reference."
        )

    if len(char_refs) == 1:
        d1 = char_refs[0].get("description") or char_refs[0].get("name", "the character")
        src2 = (
            "the multi-angle character turnaround reference sheet in image 2"
            if char_refs[0].get("is_sheet", False)
            else "image 2"
        )
        angle_hint = (
            " Match the character's exact visible camera angle (front, side, back, or close-up) "
            "in image 1 using the corresponding view from the turnaround sheet."
            if char_refs[0].get("is_sheet", False)
            else ""
        )
        if custom_style:
            return (
                f"TARGET ART STYLE: {custom_style} Restyle image 1 into this exact target art style. "
                "Keep the exact camera angle, framing, subject pose, facial expression, and spatial composition of image 1. "
                f"Using {src2} strictly as the character design and surface reference for {d1}, "
                f"replace {d1} inside image 1's exact pose and orientation with the design and craftsmanship of {d1} from image 2.{angle_hint} "
                "Simultaneously render all background surfaces and lighting in image 1 strictly in the target art style above. "
                f"Do NOT copy the pose or background from image 2.{sheet_guard}"
            )
        return (
            "Edit image 1 into an ultra-photorealistic IMAX live-action feature-film still. "
            "Keep the exact camera angle, framing, subject pose, "
            "facial expression, and spatial composition of image 1. "
            f"Using {src2} strictly as the character design and material reference for {d1}, "
            f"replace {d1} inside image 1's exact pose and orientation with the "
            f"exact design, textures, materials, and craftsmanship of {d1} from image 2.{angle_hint} "
            "Simultaneously upgrade all background surfaces in image 1 into real-world live-action "
            "cinematography with volumetric lighting, natural shadows, and 35mm film grain. "
            f"Do NOT copy the pose or background from image 2.{sheet_guard}"
        )

    d1 = char_refs[0].get("description") or char_refs[0].get("name", "character 1")
    d2 = char_refs[1].get("description") or char_refs[1].get("name", "character 2")
    src2 = "the multi-angle turnaround sheet in image 2" if char_refs[0].get("is_sheet", False) else "image 2"
    src3 = "the multi-angle turnaround sheet in image 3" if char_refs[1].get("is_sheet", False) else "image 3"
    if custom_style:
        return (
            f"TARGET ART STYLE: {custom_style} Restyle image 1 into this exact target art style. "
            "Keep the exact camera angle, framing, subject poses, expressions, and spatial composition of image 1. "
            f"Using {src2} strictly as the visual design reference for {d1} and {src3} strictly "
            f"as the visual design reference for {d2}, replace both characters inside image 1's "
            "exact poses and visible camera angles with the designs and surfaces from image 2 and image 3. "
            f"Render all backgrounds and lighting strictly in the target art style above.{sheet_guard}"
        )
    return (
        "Edit image 1 into an ultra-photorealistic IMAX live-action feature-film still. "
        "Keep the exact camera angle, framing, subject poses, "
        "expressions, and spatial composition of image 1. "
        f"Using {src2} strictly as the visual design reference for {d1} and {src3} strictly "
        f"as the visual design reference for {d2}, replace both characters inside image 1's "
        "exact poses and visible camera angles with the detailed materials and craftsmanship "
        "from image 2 and image 3. Upgrade all backgrounds into live-action cinema photography "
        f"with natural lighting and film grain.{sheet_guard}"
    )


def _pick_matching_model(candidates: List[str], patterns: List[str]) -> Optional[str]:
    """Return the first installed ComfyUI model filename matching any case-insensitive substring pattern."""
    if not candidates:
        return None
    for pat in patterns:
        pl = pat.lower()
        for c in candidates:
            if pl in c.lower():
                return c
    return None


def resolve_tier_b_model_plan(avail_models: Dict[str, List[str]]) -> Dict[str, Any]:
    """
    Inspect discovered ComfyUI model files (`checkpoints`, `diffusion_models`, `gguf_unets`,
    `text_encoders`, `vaes`) and resolve optimal FP8 vs GGUF bindings for each engine.
    Enables automatic Low-VRAM (Tier B) GGUF & FLUX.2 Klein 9B routing without breaking
    existing Tier S / Tier A safetensors setups.
    """
    ckpts = avail_models.get("checkpoints") or []
    unets = avail_models.get("diffusion_models") or []
    ggufs = avail_models.get("gguf_unets") or []
    clips = avail_models.get("text_encoders") or []
    vaes = avail_models.get("vaes") or []

    # FLUX.2 [dev] FP8
    flux2_dev_fp8 = _pick_matching_model(unets, [FLUX2_UNET, "flux2_dev", "flux2-dev"])

    # FLUX.2 Klein 9B (prefer GGUF Q6/Q5/Q4/Q8, or safetensors)
    klein_gguf = _pick_matching_model(ggufs, ["flux-2-klein-9b", "flux2-klein-9b", "flux_2_klein_9b", "klein-9b", "klein_9b"])
    klein_fp8 = _pick_matching_model(unets, ["flux-2-klein-9b", "flux2-klein-9b", "flux_2_klein_9b", "klein-9b", "klein_9b"])
    klein_clip = _pick_matching_model(clips, [FLUX2_KLEIN_9B_CLIP, "qwen_3_8b", "qwen3_8b", "qwen-3-8b"])
    flux2_vae = _pick_matching_model(vaes, [FLUX2_VAE, "flux2-vae", "flux2_vae"])

    # Qwen-Image-Edit-2511
    qwen_fp8 = _pick_matching_model(unets, [QWEN_UNET, "qwen_image_edit_2511"])
    qwen_gguf = _pick_matching_model(ggufs, ["qwen-image-edit-2511", "qwen_image_edit_2511"])

    # LTX-2.3 22B
    ltx_ckpt = _pick_matching_model(ckpts, [LTX23_CKPT, "ltx-2.3-22b"])
    ltx_gguf = _pick_matching_model(ggufs, ["ltx-2.3-22b", "ltx2.3-22b", "ltx_2.3_22b"])
    ltx_vvae = _pick_matching_model(vaes, [LTX23_VIDEO_VAE, "ltx-2.3-22b-dev_video_vae", "ltx23_video_vae"])
    ltx_avae = _pick_matching_model(vaes, [LTX23_AUDIO_VAE, "ltx-2.3-22b-dev_audio_vae", "ltx23_audio_vae"])
    ltx_conn = _pick_matching_model(clips, [LTX23_CONNECTORS, "embeddings_connectors"])
    ltx_te = _pick_matching_model(clips, [LTX23_TEXT_ENC, "gemma_3_12b", "gemma-3-12b"])

    # Wan 2.2 Fun VACE 14B
    wan_hi_fp8 = _pick_matching_model(unets, [WAN_HIGH_UNET, "vace_high_noise", "vace-high-noise"])
    wan_lo_fp8 = _pick_matching_model(unets, [WAN_LOW_UNET, "vace_low_noise", "vace-low-noise"])
    wan_hi_gguf = _pick_matching_model(ggufs, ["vace-fun-a14b-high", "vace_high", "vace-high"])
    wan_lo_gguf = _pick_matching_model(ggufs, ["vace-fun-a14b-low", "vace_low", "vace-low"])

    return {
        "flux2_dev": {"fp8_unet": flux2_dev_fp8, "available": bool(flux2_dev_fp8)},
        "flux2_klein_9b": {
            "unet": klein_gguf or klein_fp8,
            "use_gguf": bool(klein_gguf),
            "clip": klein_clip,
            "vae": flux2_vae,
            "available": bool((klein_gguf or klein_fp8) and klein_clip and flux2_vae),
        },
        "qwen_edit_2511": {
            "fp8_unet": qwen_fp8,
            "gguf_unet": qwen_gguf,
            "available": bool(qwen_fp8 or qwen_gguf),
        },
        "ltx23": {
            "fp8_ckpt": ltx_ckpt,
            "gguf_unet": ltx_gguf,
            "video_vae": ltx_vvae,
            "audio_vae": ltx_avae,
            "connectors": ltx_conn,
            "text_encoder": ltx_te,
            "gguf_ready": bool(ltx_gguf and ltx_vvae and ltx_avae and ltx_conn and ltx_te),
            "available": bool(ltx_ckpt or (ltx_gguf and ltx_vvae and ltx_avae and ltx_conn and ltx_te)),
        },
        "wan22_vace": {
            "fp8_high": wan_hi_fp8,
            "fp8_low": wan_lo_fp8,
            "gguf_high": wan_hi_gguf,
            "gguf_low": wan_lo_gguf,
            "gguf_ready": bool(wan_hi_gguf and wan_lo_gguf),
            "available": bool((wan_hi_fp8 and wan_lo_fp8) or (wan_hi_gguf and wan_lo_gguf)),
        },
    }


def build_flux2_edit_workflow(
    src_image_rel: str,
    prompt_text: str,
    output_prefix: str,
    width: int = 960,
    height: int = 720,
    steps: int = 28,
    guidance: float = 4.0,
    seed: int = 42,
    char_ref_rels: Optional[List[str]] = None,
    loras: Optional[List[Dict[str, Any]]] = None,
    preserve_src_aspect: bool = False,
    ignore_source: bool = False,
    unet_name: Optional[str] = None,
    clip_name: Optional[str] = None,
    vae_name: Optional[str] = None,
    use_gguf: bool = False,
) -> Dict[str, Any]:
    """
    Build ComfyUI API workflow for FLUX.2 [dev] or FLUX.2 Klein 9B image editing
    (single-ref or multi-ref, safetensors or GGUF) with optional stacked Character LoRA loaders.
    SaveImage is node '17'.
    When `preserve_src_aspect=True` (used by Sheet Studio), node '5' uses `ImageScaleToTotalPixels`
    so widescreen sheets or tall character crops are never squished into square `1024x1024` outputs.
    """
    node5 = (
        {
            "class_type": "ImageScaleToTotalPixels",
            "inputs": {
                "image": ["4", 0],
                "upscale_method": "lanczos",
                "megapixels": 1.0,
                "resolution_steps": 1,
            },
        }
        if preserve_src_aspect
        else {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["4", 0],
                "upscale_method": "lanczos",
                "width": int(width),
                "height": int(height),
                "crop": "disabled",
            },
        }
    )
    eff_unet = unet_name or FLUX2_UNET
    eff_clip = clip_name or FLUX2_CLIP
    eff_vae = vae_name or FLUX2_VAE
    unet_node = (
        {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": eff_unet}}
        if use_gguf
        else {"class_type": "UNETLoader", "inputs": {"unet_name": eff_unet, "weight_dtype": "default"}}
    )
    wf: Dict[str, Any] = {
        "1": unet_node,
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": eff_clip, "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": eff_vae}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_text, "clip": ["2", 0]}},
        "8": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["7", 0], "guidance": float(guidance)}},
    }
    if not ignore_source:
        wf["4"] = {"class_type": "LoadImage", "inputs": {"image": src_image_rel}}
        wf["5"] = node5
        wf["6"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["5", 0], "vae": ["3", 0]}}
        wf["9"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["8", 0], "latent": ["6", 0]}}

    model_ref = ["1", 0]
    for l_idx, lora in enumerate((loras or [])[:3]):
        lname = str(lora.get("lora_name") or lora.get("name") or "").strip()
        if not lname:
            continue
        lid = str(60 + l_idx)
        wf[lid] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": lname,
                "strength_model": float(lora.get("strength", 0.85)),
            },
        }
        model_ref = [lid, 0]

    cond_ref = ["8", 0] if ignore_source else ["9", 0]
    refs = [r for r in (char_ref_rels or []) if r][:3]
    for idx, ref_rel in enumerate(refs):
        base_id = 20 + idx * 4
        wf[str(base_id)] = {"class_type": "LoadImage", "inputs": {"image": ref_rel}}
        wf[str(base_id + 1)] = {
            "class_type": "ImageScaleToTotalPixels",
            "inputs": {
                "image": [str(base_id), 0],
                "upscale_method": "area",
                "megapixels": 1.0,
                "resolution_steps": 1,
            },
        }
        wf[str(base_id + 2)] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": [str(base_id + 1), 0], "vae": ["3", 0]},
        }
        wf[str(base_id + 3)] = {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": cond_ref, "latent": [str(base_id + 2), 0]},
        }
        cond_ref = [str(base_id + 3), 0]

    wf.update({
        "10": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": int(width), "height": int(height), "batch_size": 1}},
        "11": {"class_type": "Flux2Scheduler", "inputs": {"steps": int(steps), "width": int(width), "height": int(height)}},
        "12": {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": cond_ref}},
        "13": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "14": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "15": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["14", 0],
                "guider": ["12", 0],
                "sampler": ["13", 0],
                "sigmas": ["11", 0],
                "latent_image": ["10", 0],
            },
        },
        "16": {"class_type": "VAEDecode", "inputs": {"samples": ["15", 0], "vae": ["3", 0]}},
        "17": {"class_type": "SaveImage", "inputs": {"images": ["16", 0], "filename_prefix": output_prefix}},
    })
    return wf


def build_flux2_klein_edit_workflow(
    src_image_rel: str,
    prompt_text: str,
    output_prefix: str,
    width: int = 960,
    height: int = 720,
    steps: int = 4,
    guidance: float = 1.0,
    seed: int = 42,
    char_ref_rels: Optional[List[str]] = None,
    loras: Optional[List[Dict[str, Any]]] = None,
    preserve_src_aspect: bool = False,
    ignore_source: bool = False,
    unet_name: Optional[str] = None,
    clip_name: Optional[str] = None,
    vae_name: Optional[str] = None,
    use_gguf: bool = True,
) -> Dict[str, Any]:
    """Build ComfyUI API workflow for 4-step distilled FLUX.2 Klein 9B (native 12 GB fit). SaveImage is node '17'."""
    return build_flux2_edit_workflow(
        src_image_rel=src_image_rel,
        prompt_text=prompt_text,
        output_prefix=output_prefix,
        width=width,
        height=height,
        steps=steps,
        guidance=guidance,
        seed=seed,
        char_ref_rels=char_ref_rels,
        loras=loras,
        preserve_src_aspect=preserve_src_aspect,
        ignore_source=ignore_source,
        unet_name=unet_name or FLUX2_KLEIN_9B_GGUF,
        clip_name=clip_name or FLUX2_KLEIN_9B_CLIP,
        vae_name=vae_name or FLUX2_VAE,
        use_gguf=use_gguf,
    )


def build_qwen_keyframe_workflow(
    input_image_rel: str,
    output_prefix: str,
    pos_prompt: str,
    neg_prompt: str,
    width: int = 960,
    height: int = 720,
    steps: int = 30,
    cfg: float = 4.5,
    seed: int = 7823,
    denoise: float = 1.0,
    ref_image2_rel: Optional[str] = None,
    ref_image3_rel: Optional[str] = None,
    unet_name: Optional[str] = None,
    use_gguf: bool = False,
) -> Dict[str, Any]:
    """Build ComfyUI API workflow for Qwen-Image-Edit-2511 (FP8 or GGUF). SaveImage is node '16'."""
    eff_qwen_unet = unet_name or (QWEN_GGUF if use_gguf else QWEN_UNET)
    qwen_unet_node = (
        {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": eff_qwen_unet}}
        if use_gguf
        else {"class_type": "UNETLoader", "inputs": {"unet_name": eff_qwen_unet, "weight_dtype": "default"}}
    )
    graph: Dict[str, Any] = {
        "1": {"class_type": "LoadImage", "inputs": {"image": input_image_rel}},
        "2": {"class_type": "FluxKontextImageScale", "inputs": {"image": ["1", 0]}},
        "3": qwen_unet_node,
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["3", 0], "shift": 3.1}},
        "5": {"class_type": "CFGNorm", "inputs": {"model": ["4", 0], "strength": 1.0, "pre_cfg": False}},
        "6": {"class_type": "CLIPLoader", "inputs": {"clip_name": QWEN_CLIP, "type": "qwen_image", "device": "default"}},
        "7": {"class_type": "VAELoader", "inputs": {"vae_name": QWEN_VAE}},
        "8": {
            "class_type": "TextEncodeQwenImageEditPlus",
            "inputs": {"clip": ["6", 0], "vae": ["7", 0], "image1": ["2", 0], "prompt": pos_prompt},
        },
        "9": {
            "class_type": "TextEncodeQwenImageEditPlus",
            "inputs": {"clip": ["6", 0], "vae": ["7", 0], "image1": ["2", 0], "prompt": neg_prompt},
        },
        "10": {
            "class_type": "FluxKontextMultiReferenceLatentMethod",
            "inputs": {"conditioning": ["8", 0], "reference_latents_method": "index_timestep_zero"},
        },
        "11": {
            "class_type": "FluxKontextMultiReferenceLatentMethod",
            "inputs": {"conditioning": ["9", 0], "reference_latents_method": "index_timestep_zero"},
        },
        "12": {"class_type": "VAEEncode", "inputs": {"pixels": ["2", 0], "vae": ["7", 0]}},
        "13": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["5", 0],
                "positive": ["10", 0],
                "negative": ["11", 0],
                "latent_image": ["12", 0],
                "seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": float(denoise),
            },
        },
        "14": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["7", 0]}},
        "15": {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["14", 0],
                "upscale_method": "lanczos",
                "width": int(width),
                "height": int(height),
                "crop": "center",
            },
        },
        "16": {"class_type": "SaveImage", "inputs": {"images": ["15", 0], "filename_prefix": output_prefix}},
    }

    if ref_image2_rel:
        graph["21"] = {"class_type": "LoadImage", "inputs": {"image": ref_image2_rel}}
        graph["22"] = {"class_type": "FluxKontextImageScale", "inputs": {"image": ["21", 0]}}
        graph["8"]["inputs"]["image2"] = ["22", 0]
        graph["9"]["inputs"]["image2"] = ["22", 0]

    if ref_image3_rel:
        graph["23"] = {"class_type": "LoadImage", "inputs": {"image": ref_image3_rel}}
        graph["24"] = {"class_type": "FluxKontextImageScale", "inputs": {"image": ["23", 0]}}
        graph["8"]["inputs"]["image3"] = ["24", 0]
        graph["9"]["inputs"]["image3"] = ["24", 0]

    return graph


def build_ltx23_iclora_workflow(
    src_video_rel: str,
    ref_image_rel: str,
    prompt_text: str,
    negative_prompt: str,
    output_prefix: str,
    stage1_w: int = 512,
    stage1_h: int = 384,
    num_frames: int = 57,
    fps: float = 16.0,
    seed: int = 42,
    canny_low: float = 0.18,
    canny_high: float = 0.45,
    ic_lora_strength: float = 1.0,
    guide_strength: float = 1.0,
    frame0_s1_strength: float = 0.9,
    frame0_s2_strength: float = 1.0,
    stage1_mode: str = "dev",
    stage1_steps: int = 25,
    stage1_cfg: float = 3.0,
    two_stage_upscale: bool = True,
    stage2_sigmas: str = "0.85, 0.7250, 0.4219, 0.0",
    char_loras: Optional[List[Dict[str, Any]]] = None,
    extra_anchor_guides: Optional[List[Dict[str, Any]]] = None,
    control_video_is_precomputed: bool = False,
    use_nag: bool = False,
    nag_scale: float = 5.0,
    nag_alpha: float = 0.5,
    nag_tau: float = 1.5,
    context_windows: str = "auto",
    src_audio_rel: Optional[str] = None,
    gguf_unet: Optional[str] = None,
    video_vae_name: Optional[str] = None,
    audio_vae_name: Optional[str] = None,
    connectors_name: Optional[str] = None,
    text_encoder_name: Optional[str] = None,
    low_vram_tiled_vae: bool = False,
) -> Dict[str, Any]:
    """
    Build ComfyUI API workflow for LTX-2.3 22B (FP8 Checkpoint or Tier B GGUF + standalone VAEs)
    + IC-LoRA Union Control (Canny, Depth Anything V2, or Depth+Canny Hybrid) with optional
    NAGuidance for Distilled negative-prompt steering, native LTXVContextWindows for long shots,
    optional 2x spatial latent upscaling, safe tiled VAE decode for 12-16 GB GPUs, and optional
    Character Identity LoRAs. SaveVideo is node '42'.
    """
    ctrl_image_ref = ["10", 0] if control_video_is_precomputed else ["11", 0]
    use_gguf = bool(gguf_unet)
    vae_ref = ["1v", 0] if use_gguf else ["1", 2]
    if use_gguf:
        wf: Dict[str, Any] = {
            "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": str(gguf_unet)}},
            "1v": {"class_type": "VAELoader", "inputs": {"vae_name": video_vae_name or LTX23_VIDEO_VAE}},
            "2": {
                "class_type": "DualCLIPLoader",
                "inputs": {
                    "clip_name1": text_encoder_name or LTX23_TEXT_ENC,
                    "clip_name2": connectors_name or LTX23_CONNECTORS,
                    "type": "ltxv",
                    "device": "default",
                },
            },
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": audio_vae_name or LTX23_AUDIO_VAE}},
        }
    else:
        wf = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": LTX23_CKPT}},
            "2": {
                "class_type": "LTXAVTextEncoderLoader",
                "inputs": {"text_encoder": text_encoder_name or LTX23_TEXT_ENC, "ckpt_name": LTX23_CKPT, "device": "default"},
            },
            "3": {"class_type": "LTXVAudioVAELoader", "inputs": {"ckpt_name": LTX23_CKPT}},
        }
    wf.update({
        "4": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["1", 0], "lora_name": LTX23_IC_LORA, "strength_model": float(ic_lora_strength)},
        },
        "5": {"class_type": "GetICLoRAParameters", "inputs": {"iclora_model": ["4", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_text, "clip": ["2", 0]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["2", 0]}},
        "8": {
            "class_type": "LTXVConditioning",
            "inputs": {"positive": ["6", 0], "negative": ["7", 0], "frame_rate": float(fps)},
        },
        "9": {"class_type": "LoadVideo", "inputs": {"file": src_video_rel}},
        "10": {"class_type": "GetVideoComponents", "inputs": {"video": ["9", 0]}},
        "12": {"class_type": "LoadImage", "inputs": {"image": ref_image_rel}},
        "13": {"class_type": "LTXVPreprocess", "inputs": {"image": ["12", 0], "img_compression": 18}},
        "14": {
            "class_type": "EmptyLTXVLatentVideo",
            "inputs": {"width": int(stage1_w), "height": int(stage1_h), "length": int(num_frames), "batch_size": 1},
        },
        "15": {
            "class_type": "LTXVImgToVideoInplace",
            "inputs": {
                "vae": vae_ref,
                "image": ["13", 0],
                "latent": ["14", 0],
                "strength": float(frame0_s1_strength),
                "bypass": False,
            },
        },
        "16": {
            "class_type": "LTXVAddGuide",
            "inputs": {
                "positive": ["8", 0],
                "negative": ["8", 1],
                "vae": vae_ref,
                "latent": ["15", 0],
                "image": ctrl_image_ref,
                "frame_idx": 0,
                "strength": float(guide_strength),
                "iclora_parameters": ["5", 0],
            },
        },
        "17": {
            "class_type": "LTXVEmptyLatentAudio",
            "inputs": {
                "frames_number": int(num_frames),
                "frame_rate": int(round(fps)),
                "batch_size": 1,
                "audio_vae": ["3", 0],
            },
        },
    })
    # Native Audio-Driven Lip-Sync: encode the real source clip's vocal track into the LTX-2.3
    # audio latent and lock it (noise_mask=0.0) so cross-attention drives frame-accurate mouth motion!
    if src_audio_rel:
        wf["17a"] = {"class_type": "LoadAudio", "inputs": {"audio": src_audio_rel}}
        wf["17b"] = {
            "class_type": "LTXVAudioVAEEncode",
            "inputs": {"audio": ["17a", 0], "audio_vae": ["3", 0]},
        }
        wf["17c"] = {"class_type": "SolidMask", "inputs": {"value": 0.0, "width": 1, "height": 1}}
        wf["17"] = {
            "class_type": "SetLatentNoiseMask",
            "inputs": {"samples": ["17b", 0], "mask": ["17c", 0]},
        }
    if not control_video_is_precomputed:
        wf["11"] = {
            "class_type": "Canny",
            "inputs": {"image": ["10", 0], "low_threshold": float(canny_low), "high_threshold": float(canny_high)},
        }

    # Optional chained single-frame RGB Mid / End anchor guides (without iclora_parameters so Canny guide stays intact)
    last_guide_id = "16"
    staged_extra_guides: List[Tuple[str, int, float]] = []
    for a_idx, ag in enumerate((extra_anchor_guides or [])[:3]):
        img_rel = str(ag.get("image_rel") or "").strip()
        if not img_rel:
            continue
        load_id = str(80 + a_idx * 3)
        prep_id = str(81 + a_idx * 3)
        guide_id = str(82 + a_idx * 3)
        fidx_val = int(ag.get("frame_idx", -1))
        gstr_val = float(ag.get("strength", 0.75))
        wf[load_id] = {"class_type": "LoadImage", "inputs": {"image": img_rel}}
        wf[prep_id] = {"class_type": "LTXVPreprocess", "inputs": {"image": [load_id, 0], "img_compression": 18}}
        wf[guide_id] = {
            "class_type": "LTXVAddGuide",
            "inputs": {
                "positive": [last_guide_id, 0],
                "negative": [last_guide_id, 1],
                "vae": vae_ref,
                "latent": [last_guide_id, 2],
                "image": [prep_id, 0],
                "frame_idx": fidx_val,
                "strength": gstr_val,
            },
        }
        last_guide_id = guide_id
        staged_extra_guides.append((prep_id, fidx_val, gstr_val))

    wf["18"] = {
        "class_type": "LTXVConcatAVLatent",
        "inputs": {"video_latent": [last_guide_id, 2], "audio_latent": ["17", 0]},
    }

    s1_base_model = ["4", 0]
    for c_idx, cl in enumerate((char_loras or [])[:5]):
        lname = str(cl.get("lora_name") or cl.get("name") or "").strip()
        if not lname:
            continue
        lid = str(70 + c_idx)
        wf[lid] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": s1_base_model,
                "lora_name": lname,
                "strength_model": float(cl.get("strength", 0.8)),
            },
        }
        s1_base_model = [lid, 0]

    if stage1_mode == "distilled":
        wf["19"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": s1_base_model, "lora_name": LTX23_DISTILLED_LORA, "strength_model": 0.5},
        }
        s1_model_ref = ["19", 0]
        if use_nag:
            wf["19b"] = {
                "class_type": "NAGuidance",
                "inputs": {
                    "model": s1_model_ref,
                    "nag_scale": float(nag_scale),
                    "nag_alpha": float(nag_alpha),
                    "nag_tau": float(nag_tau),
                },
            }
            s1_model_ref = ["19b", 0]
        wf["20"] = {
            "class_type": "ManualSigmas",
            "inputs": {"sigmas": "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"},
        }
        s1_cfg_val = 1.0
    else:
        wf["19"] = {
            "class_type": "LTXVSpatioTemporalGuidance",
            "inputs": {"model": s1_base_model, "scale": 1.0, "blocks": "29", "start_percent": 0.0, "end_percent": 1.0},
        }
        s1_model_ref = ["19", 0]
        wf["20"] = {
            "class_type": "LTXVScheduler",
            "inputs": {
                "steps": int(stage1_steps),
                "max_shift": 2.05,
                "base_shift": 0.95,
                "stretch": True,
                "terminal": 0.1,
                "latent": ["18", 0],
            },
        }
        s1_cfg_val = float(stage1_cfg)

    cw_mode = str(context_windows or "auto").strip().lower()
    if cw_mode == "on" or (cw_mode == "auto" and int(num_frames) > 121):
        wf["19c"] = {
            "class_type": "LTXVContextWindows",
            "inputs": {
                "model": s1_model_ref,
                "context_length": 121,
                "context_overlap": 32,
                "context_schedule": "standard_uniform",
                "context_stride": 1,
                "closed_loop": False,
                "fuse_method": "pyramid",
                "freenoise": True,
                "retain_first_frame": True,
                "split_conds_to_windows": False,
            },
        }
        s1_model_ref = ["19c", 0]

    wf["21"] = {
        "class_type": "CFGGuider",
        "inputs": {"model": s1_model_ref, "positive": [last_guide_id, 0], "negative": [last_guide_id, 1], "cfg": s1_cfg_val},
    }

    wf.update({
        "22": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "23": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "24": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["23", 0],
                "guider": ["21", 0],
                "sampler": ["22", 0],
                "sigmas": ["20", 0],
                "latent_image": ["18", 0],
            },
        },
        "25": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["24", 0]}},
        "26": {
            "class_type": "LTXVCropGuides",
            "inputs": {"positive": [last_guide_id, 0], "negative": [last_guide_id, 1], "latent": ["25", 0]},
        },
    })

    if two_stage_upscale:
        wf.update({
            "30": {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": LTX23_UPSCALER}},
            "31": {
                "class_type": "LTXVLatentUpsampler",
                "inputs": {"samples": ["26", 2], "upscale_model": ["30", 0], "vae": vae_ref},
            },
            "32": {
                "class_type": "LTXVImgToVideoInplace",
                "inputs": {
                    "vae": vae_ref,
                    "image": ["13", 0],
                    "latent": ["31", 0],
                    "strength": float(frame0_s2_strength),
                    "bypass": False,
                },
            },
        })
        # Re-inject full-resolution mid/end anchor guides in Stage 2 so the upscaler refines
        # toward the exact end keyframe instead of scrubbing it under 0.85 noise!
        s2_pos_ref: Any = ["26", 0]
        s2_neg_ref: Any = ["26", 1]
        s2_lat_ref: Any = ["32", 0]
        for s2_idx, (prep_id, fidx_val, gstr_val) in enumerate(staged_extra_guides):
            s2_gid = str(90 + s2_idx)
            wf[s2_gid] = {
                "class_type": "LTXVAddGuide",
                "inputs": {
                    "positive": s2_pos_ref,
                    "negative": s2_neg_ref,
                    "vae": vae_ref,
                    "latent": s2_lat_ref,
                    "image": [prep_id, 0],
                    "frame_idx": int(fidx_val),
                    "strength": float(gstr_val),
                },
            }
            s2_pos_ref = [s2_gid, 0]
            s2_neg_ref = [s2_gid, 1]
            s2_lat_ref = [s2_gid, 2]

        eff_s2_sigmas = (
            "0.65, 0.45, 0.22, 0.0"
            if (staged_extra_guides and stage2_sigmas == "0.85, 0.7250, 0.4219, 0.0")
            else stage2_sigmas
        )
        wf.update({
            "33": {
                "class_type": "LTXVConcatAVLatent",
                "inputs": {"video_latent": s2_lat_ref, "audio_latent": ["25", 1]},
            },
            "34": {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"model": ["1", 0], "lora_name": LTX23_DISTILLED_LORA, "strength_model": 0.5},
            },
            "35": {
                "class_type": "CFGGuider",
                "inputs": {"model": ["34", 0], "positive": s2_pos_ref, "negative": s2_neg_ref, "cfg": 1.0},
            },
            "36": {"class_type": "ManualSigmas", "inputs": {"sigmas": eff_s2_sigmas}},
            "37": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed) + 1000}},
            "38": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["37", 0],
                    "guider": ["35", 0],
                    "sampler": ["22", 0],
                    "sigmas": ["36", 0],
                    "latent_image": ["33", 0],
                },
            },
            "39": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["38", 0]}},
        })
        if staged_extra_guides:
            wf["39b"] = {
                "class_type": "LTXVCropGuides",
                "inputs": {"positive": s2_pos_ref, "negative": s2_neg_ref, "latent": ["39", 0]},
            }
            final_video_latent = ["39b", 2]
        else:
            final_video_latent = ["39", 0]
    else:
        final_video_latent = ["26", 2]

    wf.update({
        "40": {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": final_video_latent,
                "vae": vae_ref,
                "tile_size": 512 if low_vram_tiled_vae else 768,
                "overlap": 64,
                "temporal_size": 32 if low_vram_tiled_vae else 4096,
                "temporal_overlap": 8,
            },
        },
        "41": {"class_type": "CreateVideo", "inputs": {"images": ["40", 0], "fps": float(fps)}},
        "42": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["41", 0],
                "filename_prefix": output_prefix,
                "format": "mp4",
                "format.codec": "h264",
                "format.codec.encoding": "re-encode",
                "format.codec.encoding.crf": 16.0,
            },
        },
    })
    return wf


def build_ltx23_vfx_polish_workflow(
    src_video_rel: str,
    prompt_text: str,
    negative_prompt: str,
    output_prefix: str,
    polish_w: int = 960,
    polish_h: int = 736,
    num_frames: int = 49,
    fps: float = 16.0,
    polish_sigmas: str = "0.42, 0.28, 0.14, 0.0",
    distilled_lora_strength: float = 0.5,
    seed: int = 42,
    context_windows: str = "auto",
) -> Dict[str, Any]:
    """
    Low-sigma LTX-2.3 Distilled latent polish pass for spatially-locked Astra Code-VFX renders.
    VAE-encodes the already-photorealistic Code-VFX clip directly into LTX-2.3 video latent space
    and runs 3 gentle refinement steps (`0.42 -> 0.0`) at native resolution to unify live-action
    lighting, volumetric glow/fire, micro-texture seams, and natural motion blur WITHOUT altering
    silhouettes, motion trajectories, or spatial layout. SaveVideo is node '42'.
    """
    wf: Dict[str, Any] = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": LTX23_CKPT}},
        "2": {
            "class_type": "LTXAVTextEncoderLoader",
            "inputs": {"text_encoder": LTX23_TEXT_ENC, "ckpt_name": LTX23_CKPT, "device": "default"},
        },
        "3": {"class_type": "LTXVAudioVAELoader", "inputs": {"ckpt_name": LTX23_CKPT}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_text, "clip": ["2", 0]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["2", 0]}},
        "8": {
            "class_type": "LTXVConditioning",
            "inputs": {"positive": ["6", 0], "negative": ["7", 0], "frame_rate": float(fps)},
        },
        "9": {"class_type": "LoadVideo", "inputs": {"file": src_video_rel}},
        "10": {"class_type": "GetVideoComponents", "inputs": {"video": ["9", 0]}},
        "11": {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["10", 0],
                "upscale_method": "lanczos",
                "width": int(polish_w),
                "height": int(polish_h),
                "crop": "disabled",
            },
        },
        "12": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["11", 0], "vae": ["1", 2]},
        },
        "13": {
            "class_type": "LTXVEmptyLatentAudio",
            "inputs": {
                "frames_number": int(num_frames),
                "frame_rate": int(round(fps)),
                "batch_size": 1,
                "audio_vae": ["3", 0],
            },
        },
        "14": {
            "class_type": "LTXVConcatAVLatent",
            "inputs": {"video_latent": ["12", 0], "audio_latent": ["13", 0]},
        },
        "15": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": LTX23_DISTILLED_LORA,
                "strength_model": float(distilled_lora_strength),
            },
        },
    }

    model_ref = ["15", 0]
    cw_mode = str(context_windows or "auto").strip().lower()
    if cw_mode == "on" or (cw_mode == "auto" and int(num_frames) > 121):
        wf["15b"] = {
            "class_type": "LTXVContextWindows",
            "inputs": {
                "model": model_ref,
                "context_length": 121,
                "context_overlap": 32,
                "context_schedule": "standard_uniform",
                "context_stride": 1,
                "closed_loop": False,
                "fuse_method": "pyramid",
                "freenoise": True,
                "retain_first_frame": True,
                "split_conds_to_windows": False,
            },
        }
        model_ref = ["15b", 0]

    wf.update({
        "16": {
            "class_type": "CFGGuider",
            "inputs": {"model": model_ref, "positive": ["8", 0], "negative": ["8", 1], "cfg": 1.0},
        },
        "17": {"class_type": "ManualSigmas", "inputs": {"sigmas": str(polish_sigmas)}},
        "18": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "19": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "20": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["19", 0],
                "guider": ["16", 0],
                "sampler": ["18", 0],
                "sigmas": ["17", 0],
                "latent_image": ["14", 0],
            },
        },
        "21": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["20", 0]}},
        "40": {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": ["21", 0],
                "vae": ["1", 2],
                "tile_size": 768,
                "overlap": 64,
                "temporal_size": 4096,
                "temporal_overlap": 8,
            },
        },
        "41": {"class_type": "CreateVideo", "inputs": {"images": ["40", 0], "fps": float(fps)}},
        "42": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["41", 0],
                "filename_prefix": output_prefix,
                "format": "mp4",
                "format.codec": "h264",
                "format.codec.encoding": "re-encode",
                "format.codec.encoding.crf": 14.0,
            },
        },
    })
    return wf


def build_wan_vace_workflow(
    input_video_rel: str,
    ref_image_rel: str,
    output_prefix: str,
    pos_prompt: str,
    neg_prompt: str,
    width: int = 960,
    height: int = 720,
    wan_length: int = 53,
    fps: float = 16.0,
    vace_strength: float = 0.80,
    canny_low: float = 0.24,
    canny_high: float = 0.55,
    steps: int = 20,
    high_end_step: int = 10,
    wan_shift: float = 8.0,
    cfg: float = 5.0,
    seed: int = 7823,
    pin_frame0: bool = True,
    extra_ref_image_rel: Optional[str] = None,
    extra_ref_strength: float = 0.55,
    char_loras: Optional[List[Dict[str, Any]]] = None,
    control_video_is_precomputed: bool = False,
    context_windows: str = "auto",
    normalize_latent_start: bool = False,
    high_unet: Optional[str] = None,
    low_unet: Optional[str] = None,
    use_gguf: bool = False,
    low_vram_tiled_vae: bool = False,
) -> Dict[str, Any]:
    """Build ComfyUI API workflow for Wan 2.2 Fun VACE 14B (FP8 or GGUF). SaveVideo is node '19'."""
    shift_val = round(max(3.0, min(14.0, float(wan_shift))), 2)
    ctrl_ref = ["4", 0] if control_video_is_precomputed else ["5", 0]
    eff_hi = high_unet or (WAN_HIGH_GGUF if use_gguf else WAN_HIGH_UNET)
    eff_lo = low_unet or (WAN_LOW_GGUF if use_gguf else WAN_LOW_UNET)
    hi_node = (
        {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": eff_hi}}
        if use_gguf
        else {"class_type": "UNETLoader", "inputs": {"unet_name": eff_hi, "weight_dtype": "default"}}
    )
    lo_node = (
        {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": eff_lo}}
        if use_gguf
        else {"class_type": "UNETLoader", "inputs": {"unet_name": eff_lo, "weight_dtype": "default"}}
    )
    vae_decode_node = (
        {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": ["16", 0],
                "vae": ["6", 0],
                "tile_size": 512,
                "overlap": 64,
                "temporal_size": 64,
                "temporal_overlap": 8,
            },
        }
        if low_vram_tiled_vae
        else {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["6", 0]}}
    )
    graph: Dict[str, Any] = {
        "1": {"class_type": "LoadVideo", "inputs": {"file": input_video_rel}},
        "2": {"class_type": "LoadImage", "inputs": {"image": ref_image_rel}},
        "3": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "4": {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["3", 0],
                "upscale_method": "area",
                "width": int(width),
                "height": int(height),
                "crop": "center",
            },
        },
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": WAN_VAE}},
        "7": hi_node,
        "8": lo_node,
        "9": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["7", 0], "shift": shift_val}},
        "20": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["8", 0], "shift": shift_val}},
        "10": {"class_type": "CLIPLoader", "inputs": {"clip_name": WAN_CLIP, "type": "wan", "device": "default"}},
        "11": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["10", 0], "text": pos_prompt}},
        "12": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["10", 0], "text": neg_prompt}},
        "13": {
            "class_type": "WanVaceToVideo",
            "inputs": {
                "positive": ["11", 0],
                "negative": ["12", 0],
                "vae": ["6", 0],
                "control_video": ctrl_ref,
                "reference_image": ["2", 0],
                "width": int(width),
                "height": int(height),
                "length": int(wan_length),
                "batch_size": 1,
                "strength": float(vace_strength),
            },
        },
        "14": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["9", 0],
                "positive": ["13", 0],
                "negative": ["13", 1],
                "latent_image": ["13", 2],
                "add_noise": "enable",
                "noise_seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": "euler",
                "scheduler": "simple",
                "start_at_step": 0,
                "end_at_step": int(high_end_step),
                "return_with_leftover_noise": "enable",
            },
        },
        "15": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["20", 0],
                "positive": ["13", 0],
                "negative": ["13", 1],
                "latent_image": ["14", 0],
                "add_noise": "disable",
                "noise_seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": "euler",
                "scheduler": "simple",
                "start_at_step": int(high_end_step),
                "end_at_step": int(steps),
                "return_with_leftover_noise": "disable",
            },
        },
        "16": {"class_type": "TrimVideoLatent", "inputs": {"samples": ["15", 0], "trim_amount": ["13", 3]}},
        "17": vae_decode_node,
        "18": {
            "class_type": "CreateVideo",
            "inputs": {"images": ["17", 0], "fps": float(fps), "bit_depth": "auto", "color_space": "sRGB"},
        },
        "19": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["18", 0],
                "filename_prefix": output_prefix,
                "format": "mp4",
                "format.codec": "h264",
                "format.codec.encoding": "re-encode",
                "format.codec.encoding.crf": 16.0,
            },
        },
    }
    if not control_video_is_precomputed:
        graph["5"] = {
            "class_type": "Canny",
            "inputs": {"image": ["4", 0], "low_threshold": float(canny_low), "high_threshold": float(canny_high)},
        }
    if normalize_latent_start and int(wan_length) >= 21:
        graph["16b"] = {
            "class_type": "NormalizeVideoLatentStart",
            "inputs": {"latent": ["16", 0], "start_frame_count": 4, "reference_frame_count": 5},
        }
        graph["17"]["inputs"]["samples"] = ["16b", 0]

    if pin_frame0 and wan_length > 2:
        # ComfyUI's WanVaceToVideo downsamples control_masks via nearest-exact to
        # latent_length=((length-1)//4)+1. Setting 2 leading frames to mask=0.0 is
        # mathematically required across all 4n+1 lengths (5..85) so latent index 0
        # actually receives mask=0.0 (1 leading frame gets skipped to [1.0, 1.0, ...]).
        pin_k = 2
        graph["30"] = {
            "class_type": "ImageScale",
            "inputs": {"image": ["2", 0], "upscale_method": "lanczos", "width": int(width), "height": int(height), "crop": "center"},
        }
        graph["30b"] = {"class_type": "RepeatImageBatch", "inputs": {"image": ["30", 0], "amount": pin_k}}
        graph["31"] = {
            "class_type": "ImageFromBatch",
            "inputs": {"image": ctrl_ref, "batch_index": pin_k, "length": int(wan_length - pin_k)},
        }
        graph["32"] = {"class_type": "ImageBatch", "inputs": {"image1": ["30b", 0], "image2": ["31", 0]}}
        graph["33"] = {"class_type": "SolidMask", "inputs": {"value": 0.0, "width": int(width), "height": int(height)}}
        graph["34"] = {"class_type": "MaskToImage", "inputs": {"mask": ["33", 0]}}
        graph["34b"] = {"class_type": "RepeatImageBatch", "inputs": {"image": ["34", 0], "amount": pin_k}}
        graph["35"] = {"class_type": "SolidMask", "inputs": {"value": 1.0, "width": int(width), "height": int(height)}}
        graph["36"] = {"class_type": "MaskToImage", "inputs": {"mask": ["35", 0]}}
        graph["37"] = {"class_type": "RepeatImageBatch", "inputs": {"image": ["36", 0], "amount": int(wan_length - pin_k)}}
        graph["38"] = {"class_type": "ImageBatch", "inputs": {"image1": ["34b", 0], "image2": ["37", 0]}}
        graph["39"] = {"class_type": "ImageToMask", "inputs": {"image": ["38", 0], "channel": "red"}}
        graph["13"]["inputs"]["control_video"] = ["32", 0]
        graph["13"]["inputs"]["control_masks"] = ["39", 0]
        graph["13"]["inputs"]["reference_image"] = ["30", 0]

    if extra_ref_image_rel:
        graph["21"] = {"class_type": "LoadImage", "inputs": {"image": extra_ref_image_rel}}
        vace2_inputs: Dict[str, Any] = {
            "positive": ["13", 0],
            "negative": ["13", 1],
            "vae": ["6", 0],
            "control_video": graph["13"]["inputs"]["control_video"],
            "reference_image": ["21", 0],
            "width": int(width),
            "height": int(height),
            "length": int(wan_length),
            "batch_size": 1,
            "strength": float(extra_ref_strength),
        }
        if "control_masks" in graph["13"]["inputs"]:
            vace2_inputs["control_masks"] = graph["13"]["inputs"]["control_masks"]
        graph["22"] = {"class_type": "WanVaceToVideo", "inputs": vace2_inputs}
        graph["14"]["inputs"]["positive"] = ["22", 0]
        graph["14"]["inputs"]["negative"] = ["22", 1]
        graph["15"]["inputs"]["positive"] = ["22", 0]
        graph["15"]["inputs"]["negative"] = ["22", 1]

    # Optional Stage D Character Identity LoRAs attached cleanly to high/low Wan UNETs
    high_model_ref = ["9", 0]
    low_model_ref = ["20", 0]
    for idx, linfo in enumerate(char_loras or []):
        lname = str(linfo.get("lora_name") or "").strip()
        if not lname:
            continue
        lstrength = float(linfo.get("strength", 0.85))
        nid_hi = str(70 + idx * 2)
        nid_lo = str(71 + idx * 2)
        graph[nid_hi] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": high_model_ref, "lora_name": lname, "strength_model": lstrength},
        }
        graph[nid_lo] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": low_model_ref, "lora_name": lname, "strength_model": lstrength},
        }
        high_model_ref = [nid_hi, 0]
        low_model_ref = [nid_lo, 0]

    cw_mode = str(context_windows or "auto").strip().lower()
    if cw_mode == "on" or (cw_mode == "auto" and int(wan_length) > 81):
        cw_inputs_base = {
            "context_length": 81,
            "context_overlap": 24,
            "context_schedule": "standard_uniform",
            "context_stride": 1,
            "closed_loop": False,
            "fuse_method": "pyramid",
            "freenoise": True,
            "retain_first_frame": True,
            "split_conds_to_windows": False,
        }
        graph["79a"] = {"class_type": "WanContextWindowsManual", "inputs": {"model": high_model_ref, **cw_inputs_base}}
        graph["79b"] = {"class_type": "WanContextWindowsManual", "inputs": {"model": low_model_ref, **cw_inputs_base}}
        high_model_ref = ["79a", 0]
        low_model_ref = ["79b", 0]

    graph["14"]["inputs"]["model"] = high_model_ref
    graph["15"]["inputs"]["model"] = low_model_ref

    return graph


def compute_wan_vace_3anchor_spans(
    orig_frame_count: int,
    wan_length: int,
    mid_frame_idx: int,
) -> Optional[Dict[str, int]]:
    """
    Compute exact 5-segment pixel frame counts for 3-Anchor Wan 2.2 VACE FLF2V
    (Start -> Gap1 -> Mid-Beat Pin -> Gap2 -> End) aligned to WanVaceToVideo's
    `nearest-exact` temporal mask interpolation and causal 4-frame 3D VAE buckets.

    Guarantees that ONLY latent slots `0` (Start), `j_mid` (Mid-Beat), and
    `latent_length - 1` (End) receive `mask=0.0`, while all intervening latent
    slots receive `mask=1.0` (free synthesis). Returns `None` when the clip is
    too short (`latent_length < 5`, i.e. `wan_length < 17`) so callers fall back
    cleanly to standard 2-anchor FLF2V.
    """
    eff_wan = int(wan_length)
    n_orig = max(2, int(orig_frame_count))
    latent_length = ((eff_wan - 1) // 4) + 1
    if latent_length < 5 or eff_wan < 17:
        return None

    start_count = 2
    tail_count = max(2, eff_wan - max(n_orig - 1, start_count + 1))

    clamped_mid = max(1, min(n_orig - 2, int(mid_frame_idx)))
    j_mid = round(clamped_mid * (latent_length - 1) / float(max(1, n_orig - 1)))
    j_mid = max(2, min(latent_length - 3, int(j_mid)))

    def _sample_idx(j: int) -> int:
        return int((j + 0.5) * eff_wan / latent_length)

    s_prev = _sample_idx(j_mid - 1)
    s_mid = _sample_idx(j_mid)
    s_next = _sample_idx(j_mid + 1)

    mid_lo = min(s_mid, max(start_count + 1, 4 * j_mid - 3, s_prev + 1))
    mid_hi = max(s_mid, min(eff_wan - tail_count - 1, 4 * j_mid, s_next - 1))

    gap1_count = mid_lo - start_count
    mid_pin_count = mid_hi - mid_lo + 1
    gap2_count = (eff_wan - tail_count) - (mid_hi + 1)

    if (
        gap1_count < 1
        or mid_pin_count < 1
        or gap2_count < 1
        or not (mid_lo <= s_mid <= mid_hi)
        or mid_lo <= s_prev
        or mid_hi >= s_next
        or (start_count + gap1_count + mid_pin_count + gap2_count + tail_count) != eff_wan
    ):
        return None

    return {
        "latent_length": latent_length,
        "j_mid": j_mid,
        "start_count": start_count,
        "gap1_count": gap1_count,
        "mid_pin_count": mid_pin_count,
        "gap2_count": gap2_count,
        "tail_count": tail_count,
        "mid_lo": mid_lo,
        "mid_hi": mid_hi,
        "sample_mid": s_mid,
    }


def build_wan_vace_flf2v_workflow(
    start_image_rel: str,
    end_image_rel: str,
    output_prefix: str,
    pos_prompt: str,
    neg_prompt: str,
    width: int = 960,
    height: int = 720,
    orig_frame_count: int = 51,
    wan_length: int = 53,
    fps: float = 16.0,
    steps: int = 20,
    high_end_step: int = 10,
    wan_shift: float = 8.0,
    cfg: float = 5.0,
    seed: int = 7823,
    mid_image_rel: Optional[str] = None,
    mid_frame_idx: Optional[int] = None,
    motion_guide_video_rel: Optional[str] = None,
    motion_guide_is_precomputed: bool = False,
    canny_low: float = 0.24,
    canny_high: float = 0.55,
    vace_strength: float = 1.0,
) -> Dict[str, Any]:
    """
    Build ComfyUI API workflow for Wan 2.2 VACE First-Last-Frame interpolation
    (2-anchor Start+End, 3-anchor Start+Mid+End, and optional source Motion-Guided
    reactive depth/canny conditioning across mask=1.0 frames). SaveVideo is node '19'.
    """
    shift_val = round(max(3.0, min(14.0, float(wan_shift))), 2)
    eff_vace_strength = round(max(0.25, min(1.0, float(vace_strength))), 3)
    spans = (
        compute_wan_vace_3anchor_spans(
            orig_frame_count=orig_frame_count,
            wan_length=wan_length,
            mid_frame_idx=mid_frame_idx if mid_frame_idx is not None else max(1, int(orig_frame_count) // 2),
        )
        if mid_image_rel
        else None
    )

    mg_nodes: Dict[str, Any] = {}
    mg_ref: Optional[List[Any]] = None
    if motion_guide_video_rel:
        mg_nodes["45"] = {"class_type": "LoadVideo", "inputs": {"file": motion_guide_video_rel}}
        mg_nodes["46"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["45", 0]}}
        mg_nodes["47"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["46", 0],
                "upscale_method": "area",
                "width": int(width),
                "height": int(height),
                "crop": "center",
            },
        }
        if motion_guide_is_precomputed:
            mg_ref = ["47", 0]
        else:
            mg_nodes["48"] = {
                "class_type": "Canny",
                "inputs": {
                    "image": ["47", 0],
                    "low_threshold": float(canny_low),
                    "high_threshold": float(canny_high),
                },
            }
            mg_ref = ["48", 0]

    if spans is not None:
        wf: Dict[str, Any] = {
            "1": {"class_type": "LoadImage", "inputs": {"image": start_image_rel}},
            "2": {"class_type": "LoadImage", "inputs": {"image": end_image_rel}},
            "5": {"class_type": "LoadImage", "inputs": {"image": mid_image_rel}},
            "3": {
                "class_type": "ImageScale",
                "inputs": {"image": ["1", 0], "upscale_method": "lanczos", "width": int(width), "height": int(height), "crop": "center"},
            },
            "4": {
                "class_type": "ImageScale",
                "inputs": {"image": ["2", 0], "upscale_method": "lanczos", "width": int(width), "height": int(height), "crop": "center"},
            },
            "5s": {
                "class_type": "ImageScale",
                "inputs": {"image": ["5", 0], "upscale_method": "lanczos", "width": int(width), "height": int(height), "crop": "center"},
            },
            "3b": {"class_type": "RepeatImageBatch", "inputs": {"image": ["3", 0], "amount": spans["start_count"]}},
            **mg_nodes,
            "32m": {"class_type": "RepeatImageBatch", "inputs": {"image": ["5s", 0], "amount": spans["mid_pin_count"]}},
            "33": {"class_type": "RepeatImageBatch", "inputs": {"image": ["4", 0], "amount": spans["tail_count"]}},
            "34": {"class_type": "ImageBatch", "inputs": {"image1": ["3b", 0], "image2": ["32", 0]}},
            "34m": {"class_type": "ImageBatch", "inputs": {"image1": ["34", 0], "image2": ["32m", 0]}},
            "34b": {"class_type": "ImageBatch", "inputs": {"image1": ["34m", 0], "image2": ["32b", 0]}},
            "35": {"class_type": "ImageBatch", "inputs": {"image1": ["34b", 0], "image2": ["33", 0]}},
            "36": {"class_type": "SolidMask", "inputs": {"value": 0.0, "width": int(width), "height": int(height)}},
            "37": {"class_type": "MaskToImage", "inputs": {"mask": ["36", 0]}},
            "37b": {"class_type": "RepeatImageBatch", "inputs": {"image": ["37", 0], "amount": spans["start_count"]}},
            "38": {"class_type": "SolidMask", "inputs": {"value": 1.0, "width": int(width), "height": int(height)}},
            "39": {"class_type": "MaskToImage", "inputs": {"mask": ["38", 0]}},
            "40": {"class_type": "RepeatImageBatch", "inputs": {"image": ["39", 0], "amount": spans["gap1_count"]}},
            "40m": {"class_type": "RepeatImageBatch", "inputs": {"image": ["37", 0], "amount": spans["mid_pin_count"]}},
            "40b": {"class_type": "RepeatImageBatch", "inputs": {"image": ["39", 0], "amount": spans["gap2_count"]}},
            "41": {"class_type": "RepeatImageBatch", "inputs": {"image": ["37", 0], "amount": spans["tail_count"]}},
            "42": {"class_type": "ImageBatch", "inputs": {"image1": ["37b", 0], "image2": ["40", 0]}},
            "42m": {"class_type": "ImageBatch", "inputs": {"image1": ["42", 0], "image2": ["40m", 0]}},
            "42b": {"class_type": "ImageBatch", "inputs": {"image1": ["42m", 0], "image2": ["40b", 0]}},
            "43": {"class_type": "ImageBatch", "inputs": {"image1": ["42b", 0], "image2": ["41", 0]}},
            "44": {"class_type": "ImageToMask", "inputs": {"image": ["43", 0], "channel": "red"}},
        }
        if mg_ref is not None:
            wf["32"] = {
                "class_type": "ImageFromBatch",
                "inputs": {"image": mg_ref, "batch_index": spans["start_count"], "length": spans["gap1_count"]},
            }
            wf["32b"] = {
                "class_type": "ImageFromBatch",
                "inputs": {"image": mg_ref, "batch_index": spans["mid_hi"] + 1, "length": spans["gap2_count"]},
            }
        else:
            wf["30"] = {"class_type": "SolidMask", "inputs": {"value": 0.5, "width": int(width), "height": int(height)}}
            wf["31"] = {"class_type": "MaskToImage", "inputs": {"mask": ["30", 0]}}
            wf["32"] = {"class_type": "RepeatImageBatch", "inputs": {"image": ["31", 0], "amount": spans["gap1_count"]}}
            wf["32b"] = {"class_type": "RepeatImageBatch", "inputs": {"image": ["31", 0], "amount": spans["gap2_count"]}}
    else:
        start_count = 2 if int(wan_length) >= 5 else 1
        mid_count = max(1, int(orig_frame_count) - start_count - 1)
        tail_count = max(2 if int(wan_length) >= 5 else 1, int(wan_length) - start_count - mid_count)
        wf = {
            "1": {"class_type": "LoadImage", "inputs": {"image": start_image_rel}},
            "2": {"class_type": "LoadImage", "inputs": {"image": end_image_rel}},
            "3": {
                "class_type": "ImageScale",
                "inputs": {"image": ["1", 0], "upscale_method": "lanczos", "width": int(width), "height": int(height), "crop": "center"},
            },
            "4": {
                "class_type": "ImageScale",
                "inputs": {"image": ["2", 0], "upscale_method": "lanczos", "width": int(width), "height": int(height), "crop": "center"},
            },
            "3b": {"class_type": "RepeatImageBatch", "inputs": {"image": ["3", 0], "amount": start_count}},
            **mg_nodes,
            "33": {"class_type": "RepeatImageBatch", "inputs": {"image": ["4", 0], "amount": tail_count}},
            "34": {"class_type": "ImageBatch", "inputs": {"image1": ["3b", 0], "image2": ["32", 0]}},
            "35": {"class_type": "ImageBatch", "inputs": {"image1": ["34", 0], "image2": ["33", 0]}},
            "36": {"class_type": "SolidMask", "inputs": {"value": 0.0, "width": int(width), "height": int(height)}},
            "37": {"class_type": "MaskToImage", "inputs": {"mask": ["36", 0]}},
            "37b": {"class_type": "RepeatImageBatch", "inputs": {"image": ["37", 0], "amount": start_count}},
            "38": {"class_type": "SolidMask", "inputs": {"value": 1.0, "width": int(width), "height": int(height)}},
            "39": {"class_type": "MaskToImage", "inputs": {"mask": ["38", 0]}},
            "40": {"class_type": "RepeatImageBatch", "inputs": {"image": ["39", 0], "amount": mid_count}},
            "41": {"class_type": "RepeatImageBatch", "inputs": {"image": ["37", 0], "amount": tail_count}},
            "42": {"class_type": "ImageBatch", "inputs": {"image1": ["37b", 0], "image2": ["40", 0]}},
            "43": {"class_type": "ImageBatch", "inputs": {"image1": ["42", 0], "image2": ["41", 0]}},
            "44": {"class_type": "ImageToMask", "inputs": {"image": ["43", 0], "channel": "red"}},
        }
        if mg_ref is not None:
            wf["32"] = {
                "class_type": "ImageFromBatch",
                "inputs": {"image": mg_ref, "batch_index": start_count, "length": mid_count},
            }
        else:
            wf["30"] = {"class_type": "SolidMask", "inputs": {"value": 0.5, "width": int(width), "height": int(height)}}
            wf["31"] = {"class_type": "MaskToImage", "inputs": {"mask": ["30", 0]}}
            wf["32"] = {"class_type": "RepeatImageBatch", "inputs": {"image": ["31", 0], "amount": mid_count}}

    wf.update({
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": WAN_VAE}},
        "7": {"class_type": "UNETLoader", "inputs": {"unet_name": WAN_HIGH_UNET, "weight_dtype": "default"}},
        "8": {"class_type": "UNETLoader", "inputs": {"unet_name": WAN_LOW_UNET, "weight_dtype": "default"}},
        "9": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["7", 0], "shift": shift_val}},
        "20": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["8", 0], "shift": shift_val}},
        "10": {"class_type": "CLIPLoader", "inputs": {"clip_name": WAN_CLIP, "type": "wan", "device": "default"}},
        "11": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["10", 0], "text": pos_prompt}},
        "12": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["10", 0], "text": neg_prompt}},
        "13": {
            "class_type": "WanVaceToVideo",
            "inputs": {
                "positive": ["11", 0],
                "negative": ["12", 0],
                "vae": ["6", 0],
                "control_video": ["35", 0],
                "control_masks": ["44", 0],
                "width": int(width),
                "height": int(height),
                "length": int(wan_length),
                "batch_size": 1,
                "strength": eff_vace_strength,
            },
        },
        "14": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["9", 0], "positive": ["13", 0], "negative": ["13", 1], "latent_image": ["13", 2],
                "add_noise": "enable", "noise_seed": int(seed), "steps": int(steps), "cfg": float(cfg),
                "sampler_name": "euler", "scheduler": "simple", "start_at_step": 0, "end_at_step": int(high_end_step),
                "return_with_leftover_noise": "enable",
            },
        },
        "15": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["20", 0], "positive": ["13", 0], "negative": ["13", 1], "latent_image": ["14", 0],
                "add_noise": "disable", "noise_seed": int(seed), "steps": int(steps), "cfg": float(cfg),
                "sampler_name": "euler", "scheduler": "simple", "start_at_step": int(high_end_step), "end_at_step": int(steps),
                "return_with_leftover_noise": "disable",
            },
        },
        "16": {"class_type": "TrimVideoLatent", "inputs": {"samples": ["15", 0], "trim_amount": ["13", 3]}},
        "17": {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["6", 0]}},
        "18": {"class_type": "CreateVideo", "inputs": {"images": ["17", 0], "fps": float(fps), "bit_depth": "auto", "color_space": "sRGB"}},
        "19": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["18", 0],
                "filename_prefix": output_prefix,
                "format": "mp4",
                "format.codec": "h264",
                "format.codec.encoding": "re-encode",
                "format.codec.encoding.crf": 16.0,
            },
        },
    })
    return wf


def build_wan_vace_bidirectional_bridge_workflow(
    fwd_video_rel: str,
    rev_video_rel: str,
    output_prefix: str,
    pos_prompt: str,
    neg_prompt: str,
    width: int = 960,
    height: int = 720,
    orig_frame_count: int = 41,
    wan_length: int = 41,
    bridge_ratio: float = 0.38,
    fps: float = 16.0,
    steps: int = 20,
    high_end_step: int = 10,
    wan_shift: float = 8.0,
    cfg: float = 5.0,
    seed: int = 7823,
    motion_guide_video_rel: Optional[str] = None,
    motion_guide_is_precomputed: bool = False,
    canny_low: float = 0.24,
    canny_high: float = 0.55,
) -> Dict[str, Any]:
    """
    Build ComfyUI API workflow for Bidirectional Meet-in-the-Middle Transformation Bridging.
    Locks the crisp opening frames [0..head_count) from Forward Pass (`fwd_video_rel`, mask=0.0)
    and crisp closing frames [bridge_end..orig_frame_count) from Reverse Pass (`rev_video_rel`,
    already restored to forward chronological order, mask=0.0), while leaving the middle
    transformation zone (`bridge_ratio` of frames) at mask=1.0 (neutral 0.5 gray) so Wan 2.2
    VACE synthesizes a seamless, high-freedom mechanical transition between both locked ends.
    SaveVideo is node '19'.
    """
    shift_val = round(max(3.0, min(14.0, float(wan_shift))), 2)
    n_orig = max(8, int(orig_frame_count))
    eff_wan = max(n_orig, int(wan_length))
    ratio = max(0.18, min(0.70, float(bridge_ratio)))
    mid_count = max(4, min(n_orig - 4, int(round(n_orig * ratio))))
    head_count = max(2, (n_orig - mid_count) // 2)
    tail_orig_count = max(2, n_orig - head_count - mid_count)
    mid_count = max(2, n_orig - head_count - tail_orig_count)
    bridge_end_idx = head_count + mid_count
    pad_tail_count = max(0, eff_wan - n_orig)
    total_tail = tail_orig_count + pad_tail_count

    wf: Dict[str, Any] = {
        "1": {"class_type": "LoadVideo", "inputs": {"file": fwd_video_rel}},
        "1b": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "2": {"class_type": "LoadVideo", "inputs": {"file": rev_video_rel}},
        "2b": {"class_type": "GetVideoComponents", "inputs": {"video": ["2", 0]}},
        "3": {
            "class_type": "ImageScale",
            "inputs": {"image": ["1b", 0], "upscale_method": "lanczos", "width": int(width), "height": int(height), "crop": "center"},
        },
        "4": {
            "class_type": "ImageScale",
            "inputs": {"image": ["2b", 0], "upscale_method": "lanczos", "width": int(width), "height": int(height), "crop": "center"},
        },
        "3b": {"class_type": "ImageFromBatch", "inputs": {"image": ["3", 0], "batch_index": 0, "length": int(head_count)}},
        "33a": {
            "class_type": "ImageFromBatch",
            "inputs": {"image": ["4", 0], "batch_index": int(bridge_end_idx), "length": int(tail_orig_count)},
        },
    }
    if motion_guide_video_rel:
        wf["45"] = {"class_type": "LoadVideo", "inputs": {"file": motion_guide_video_rel}}
        wf["46"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["45", 0]}}
        wf["47"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["46", 0],
                "upscale_method": "area",
                "width": int(width),
                "height": int(height),
                "crop": "center",
            },
        }
        if motion_guide_is_precomputed:
            mg_ref = ["47", 0]
        else:
            wf["48"] = {
                "class_type": "Canny",
                "inputs": {
                    "image": ["47", 0],
                    "low_threshold": float(canny_low),
                    "high_threshold": float(canny_high),
                },
            }
            mg_ref = ["48", 0]
        wf["32"] = {
            "class_type": "ImageFromBatch",
            "inputs": {"image": mg_ref, "batch_index": int(head_count), "length": int(mid_count)},
        }
    else:
        wf["30"] = {"class_type": "SolidMask", "inputs": {"value": 0.5, "width": int(width), "height": int(height)}}
        wf["31"] = {"class_type": "MaskToImage", "inputs": {"mask": ["30", 0]}}
        wf["32"] = {"class_type": "RepeatImageBatch", "inputs": {"image": ["31", 0], "amount": int(mid_count)}}
    if pad_tail_count > 0:
        wf["33b"] = {
            "class_type": "ImageFromBatch",
            "inputs": {"image": ["4", 0], "batch_index": int(n_orig - 1), "length": 1},
        }
        wf["33c"] = {"class_type": "RepeatImageBatch", "inputs": {"image": ["33b", 0], "amount": int(pad_tail_count)}}
        wf["33"] = {"class_type": "ImageBatch", "inputs": {"image1": ["33a", 0], "image2": ["33c", 0]}}
        tail_vid_ref = ["33", 0]
    else:
        tail_vid_ref = ["33a", 0]

    wf.update({
        "34": {"class_type": "ImageBatch", "inputs": {"image1": ["3b", 0], "image2": ["32", 0]}},
        "35": {"class_type": "ImageBatch", "inputs": {"image1": ["34", 0], "image2": tail_vid_ref}},
        "36": {"class_type": "SolidMask", "inputs": {"value": 0.0, "width": int(width), "height": int(height)}},
        "37": {"class_type": "MaskToImage", "inputs": {"mask": ["36", 0]}},
        "37b": {"class_type": "RepeatImageBatch", "inputs": {"image": ["37", 0], "amount": int(head_count)}},
        "38": {"class_type": "SolidMask", "inputs": {"value": 1.0, "width": int(width), "height": int(height)}},
        "39": {"class_type": "MaskToImage", "inputs": {"mask": ["38", 0]}},
        "40": {"class_type": "RepeatImageBatch", "inputs": {"image": ["39", 0], "amount": int(mid_count)}},
        "41": {"class_type": "RepeatImageBatch", "inputs": {"image": ["37", 0], "amount": int(total_tail)}},
        "42": {"class_type": "ImageBatch", "inputs": {"image1": ["37b", 0], "image2": ["40", 0]}},
        "43": {"class_type": "ImageBatch", "inputs": {"image1": ["42", 0], "image2": ["41", 0]}},
        "44": {"class_type": "ImageToMask", "inputs": {"image": ["43", 0], "channel": "red"}},
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": WAN_VAE}},
        "7": {"class_type": "UNETLoader", "inputs": {"unet_name": WAN_HIGH_UNET, "weight_dtype": "default"}},
        "8": {"class_type": "UNETLoader", "inputs": {"unet_name": WAN_LOW_UNET, "weight_dtype": "default"}},
        "9": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["7", 0], "shift": shift_val}},
        "20": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["8", 0], "shift": shift_val}},
        "10": {"class_type": "CLIPLoader", "inputs": {"clip_name": WAN_CLIP, "type": "wan", "device": "default"}},
        "11": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["10", 0], "text": pos_prompt}},
        "12": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["10", 0], "text": neg_prompt}},
        "13": {
            "class_type": "WanVaceToVideo",
            "inputs": {
                "positive": ["11", 0],
                "negative": ["12", 0],
                "vae": ["6", 0],
                "control_video": ["35", 0],
                "control_masks": ["44", 0],
                "width": int(width),
                "height": int(height),
                "length": int(eff_wan),
                "batch_size": 1,
                "strength": 1.0,
            },
        },
        "14": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["9", 0], "positive": ["13", 0], "negative": ["13", 1], "latent_image": ["13", 2],
                "add_noise": "enable", "noise_seed": int(seed), "steps": int(steps), "cfg": float(cfg),
                "sampler_name": "euler", "scheduler": "simple", "start_at_step": 0, "end_at_step": int(high_end_step),
                "return_with_leftover_noise": "enable",
            },
        },
        "15": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["20", 0], "positive": ["13", 0], "negative": ["13", 1], "latent_image": ["14", 0],
                "add_noise": "disable", "noise_seed": int(seed), "steps": int(steps), "cfg": float(cfg),
                "sampler_name": "euler", "scheduler": "simple", "start_at_step": int(high_end_step), "end_at_step": int(steps),
                "return_with_leftover_noise": "disable",
            },
        },
        "16": {"class_type": "TrimVideoLatent", "inputs": {"samples": ["15", 0], "trim_amount": ["13", 3]}},
        "17": {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["6", 0]}},
        "18": {"class_type": "CreateVideo", "inputs": {"images": ["17", 0], "fps": float(fps), "bit_depth": "auto", "color_space": "sRGB"}},
        "19": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["18", 0],
                "filename_prefix": output_prefix,
                "format": "mp4",
                "format.codec": "h264",
                "format.codec.encoding": "re-encode",
                "format.codec.encoding.crf": 16.0,
            },
        },
    })
    return wf


# ---------------------------------------------------------------------------
# Stage C: Native Local Character Sheet Studio Prompt Builders
# ---------------------------------------------------------------------------

VIEW_ANGLE_DIRECTIVES: Dict[str, str] = {
    "front": "Full-body orthographic front view facing straight toward the camera in a neutral relaxed standing pose, centered.",
    "three_quarter": "Full-body dynamic three-quarter hero angle showing chest, face, and side profile silhouette clearly, centered.",
    "side": (
        "Strict 90-degree flat orthographic side profile view photographed perfectly perpendicular from the side: "
        "head, snout/face, torso, and tail aligned horizontally across the frame showing ONLY one eye and one side of the face, "
        "with the far limbs aligned behind the near limbs, centered."
    ),
    "back": (
        "Full-body symmetrical 180-degree dorsal turntable view rotated to show the back of the subject, "
        "faithfully preserving the exact armor plating, silhouette, dorsal/backpack details, and limbs of image 1, centered."
    ),
    "closeup": (
        "Zoom the camera tightly in on the head and face of the subject from image 1 to create an extreme close-up "
        "headshot portrait where the face, eyes, snout/jaw, and ears fill 75% of the frame, cropping cleanly at the "
        "upper neck/shoulders with the torso, limbs, paws, and tail completely out of frame."
    ),
    "top": "Clean overhead dorsal top-down orthographic view showing full wingspan, hull layout, armor symmetry, and surface markings, centered.",
    "wide": "Wide architectural establishing reference shot showing full spatial layout, materials, lighting fixtures, and environmental structure clearly.",
    "turnaround_sheet": (
        "Clean production character design turnaround reference sheet arranged horizontally on a neutral studio cyclorama background, "
        "showing three consistent orthographic views side-by-side: front view, three-quarter view, and back view of the exact same subject "
        "with identical proportions, colors, and surface materials."
    ),
}


DEFAULT_CREATURE_LOOK_DIRECTIVE = (
    "Convert this into a photorealistic feature-film VFX live-action creature/organic "
    "production concept render with true, authentic real-world animal anatomy and proportions: sleek, large, smooth, "
    "weathered matte outer surface plating or organic hide seamlessly unified from head to tail (NEVER an animal head "
    "stuck onto a humanoid torso), sculpted strictly to natural non-humanoid animal anatomy with subtle surface "
    "seams and realistic edge weathering in the creature's authentic colors and markings. "
    "Keep structural dark-gunmetal joints small, slim, and discreetly recessed inside natural limb bends (elbows, wrists, "
    "knees, ankles, neck creases, and articulated paws/tail) — STRICTLY NO humanoid pectoral chest plates, NO sculpted abs, "
    "NO broad V-tapered superhero shoulders, NO muscular action-figure torso, and NO bulky worn armor. "
    "Preserve the exact source animal silhouette, posture, snout, ears, and color palette of image 1 on a flat matte dark-grey studio cyclorama."
)

DEFAULT_PRIMARY_LOOK_DIRECTIVE = (
    "Convert this to a photorealistic live-action feature-film VFX cinema character design. "
    "Keep the coloring aesthetic, silhouette, and distinctive character geometry faithful to the original "
    "with intricate weathered surface materials and fine structural detail."
)

DEFAULT_SHIP_BASE_DIRECTIVE = (
    "Convert this to a photorealistic live-action feature-film VFX production asset. "
    "Keep the coloring aesthetic, silhouette, and hull geometry faithful to the original "
    "with hyper-detailed weathered metallic plating, panel seams, and realistic cinema scale."
)

STUDIO_NO_PROPS_CLAUSE = (
    "Isolated single subject ONLY on a clean neutral soft-lit grey studio cyclorama backdrop. "
    "Empty hands/claws/paws — NO held props, NO weapons, NO guns, NO energy spheres, NO extra objects, "
    "NO scene environment or corridor background, NO other characters, NO text or watermarks."
)

STUDIO_CLEAN_NEG_APPEND = (
    "held weapons, guns, blasters, swords, props, held objects, extra items, scene background, corridor, "
    "rocks, trees, terrain, multiple characters, cropped limbs, text, watermark, cartoon, cute, Pixar, plush, flat shading"
)

STUDIO_CREATURE_NEG_APPEND = (
    "superhero armor, worn chestplate, shoulder pauldrons, metal gauntlets, armored vest, iron man suit, "
    "exoskeleton suit, bulky bodybuilder muscles, metal breastplate, humanoid torso, pectoral plates, "
    "sculpted abs, six-pack, broad V-taper shoulders, heroic humanoid physique, action figure torso, "
    "animal head pasted on humanoid body"
)

_CREATURE_KEYWORDS = (
    "creature",
    "quadruped",
    "cheetah",
    "panther",
    "lion",
    "tiger",
    "wolf",
    "ape",
    "primate",
    "raptor",
    "dinosaur",
    "t-rex",
    "trex",
    "tyrannosaurus",
    "rodent",
    "rhino",
    "rhinoceros",
    "scorpion",
    "spider",
    "arachnid",
    "wasp",
    "insect",
    "falcon",
    "hawk",
    "winged",
    "animal",
)


def detect_studio_mode_bucket(
    form_name: str,
    form_type: str,
    entity_category: str = "character",
    description: str = "",
) -> str:
    """Classify a form into 'creature_look' | 'primary_look' | 'ship' | 'base' | 'prop'."""
    cat = (entity_category or "character").strip().lower()
    if cat in ("ship", "base", "prop"):
        return cat
    ft = (form_type or "").strip().lower()
    fn = f"{form_name or ''} {description or ''}".strip().lower()
    if ft == "accessory":
        return "prop"
    if ft == "creature":
        return "creature_look"
    if any(k in fn for k in _CREATURE_KEYWORDS) and "humanoid" not in fn and "warrior" not in fn:
        return "creature_look"
    return "primary_look"


def sanitize_studio_subject_description(raw_desc: str, fallback: str = "") -> str:
    """
    Strip legacy Triage boilerplate, scene/background clutter, and held-prop clauses so
    character sheet generation never gets tainted by rocks, corridors, or weapons.
    """
    import re

    txt = (raw_desc or "").strip()
    if not txt or txt.lower() in ("manual character", "unknown character", "character"):
        return fallback.strip()

    # Drop trailing boilerplate sentences from Vision unknown-character descriptions
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", txt) if s.strip()]
    clean_sents: List[str] = []
    drop_phrases = (
        "not matching any registered",
        "does not match any registered",
        "is not a registered",
        "unregistered character",
        "stands over the fallen",
        "falling through the sky",
        "lying on its back",
        "partially buried in rock",
        "partially obscured",
        "dimly lit corridor",
        "crouched near a metallic panel",
        "viewed from wide angle",
        "low detail due to distance",
    )
    for sent in sentences:
        low = sent.lower()
        if any(p in low for p in drop_phrases):
            continue
        # Remove inline prop/position clauses while keeping core subject anatomy/colors
        sent = re.sub(r",?\s*\bholding\s+(?:a|an|the)?\s*[^.,;]+", "", sent, flags=re.IGNORECASE)
        sent = re.sub(r",?\s*\b(?:located|positioned|visible)\s+(?:on|in)\s+the\s+[^.,;]+", "", sent, flags=re.IGNORECASE)
        sent = re.sub(r"\s{2,}", " ", sent).strip(" ,;")
        if sent:
            clean_sents.append(sent)

    out = " ".join(clean_sents).strip()
    return out if len(out) >= 8 else fallback.strip()


def get_overarching_studio_directive(
    form_name: str,
    form_type: str,
    entity_category: str = "character",
    description: str = "",
) -> Tuple[str, str]:
    """Return `(mode_bucket, overarching_directive)` for automatic Character Sheet Studio prompting."""
    bucket = detect_studio_mode_bucket(form_name, form_type, entity_category, description=description)
    if bucket == "creature_look":
        return bucket, DEFAULT_CREATURE_LOOK_DIRECTIVE
    if bucket in ("ship", "base", "prop"):
        return bucket, DEFAULT_SHIP_BASE_DIRECTIVE
    return bucket, DEFAULT_PRIMARY_LOOK_DIRECTIVE


def build_studio_hero_prompt(
    character_name: str,
    form_name: str,
    form_type: str,
    target_description: str,
    style_bible: str,
    lora_trigger: str = "",
    entity_category: str = "character",
    has_style_ref: bool = False,
    style_is_default: bool = True,
) -> str:
    """Build Stage 1 Hero Concept prompt with automatic look-aware VFX studio design rules and strict prop/scene isolation."""
    prefix = f"{lora_trigger.strip()}, " if lora_trigger and lora_trigger.strip() else ""
    bucket, overarching = get_overarching_studio_directive(
        form_name, form_type, entity_category, description=target_description
    )
    fallback = f"{character_name} ({form_name})"
    desc = sanitize_studio_subject_description(target_description, fallback=fallback)
    kind_phrase = (
        "prop/accessory asset"
        if bucket == "prop"
        else "starship vehicle design"
        if bucket == "ship"
        else "architectural set design"
        if bucket == "base"
        else "character design"
    )
    style_ref_clause = (
        " Use image 2 STRICTLY as a material, surface-finish, rendering-style, and studio-lighting "
        "aesthetic reference so this character belongs to the exact same production — do NOT copy the species, "
        "pose, markings, or colors from image 2; preserve 100% of the subject, species, proportions, and colors from image 1."
        if has_style_ref
        else ""
    )
    if not style_is_default and (style_bible or "").strip():
        return (
            f"{prefix}TARGET ART STYLE: {style_bible.strip()} "
            f"Transform the subject from image 1 into a clean studio {kind_phrase} study of "
            f"{character_name} — {form_name} rendered strictly in the target art style above. "
            f"Subject details: {desc}.{style_ref_clause} "
            f"{STUDIO_NO_PROPS_CLAUSE} Clean neutral studio backdrop, sharp focus, full-subject framing."
        )
    return (
        f"{prefix}{overarching} "
        f"Transform the subject from image 1 into a photorealistic cinematic {kind_phrase} study of "
        f"{character_name} — {form_name}. Subject details: {desc}.{style_ref_clause} "
        f"{STUDIO_NO_PROPS_CLAUSE} Sharp focus, full-subject framing."
    )


def detect_creature_locomotion(
    character_name: str,
    form_name: str,
    description: str = "",
    form_type: str = "",
) -> str:
    """
    Classify a creature look's natural locomotion so orthographic prompts, VLM evaluators, and
    Tier 3 posture donors NEVER force a quadruped into a bipedal A-pose.
    Returns: 'quadruped' | 'biped_dino' | 'primate' | 'arachnid_insect' | 'winged' | 'humanoid'.
    """
    blob = f"{character_name} {form_name} {description} {form_type}".lower()
    if any(k in blob for k in ("rhino", "rhinoceros", "cheetah", "rat ", "rodent", "wolf", "tiger", "lion", "panther", "leopard", "horse", "hippo", "elephant", "bear", "dog", "cat", "boar", "bull", "quadruped")):
        return "quadruped"
    if any(k in blob for k in ("t-rex", "trex", "tyrannosaurus", "raptor", "dinosaur")):
        return "biped_dino"
    if any(k in blob for k in ("ape", "primate", "monkey")):
        return "primate"
    if any(k in blob for k in ("spider", "scorpion", "wasp", "ant", "beetle", "insect", "arachnid")):
        return "arachnid_insect"
    if any(k in blob for k in ("hawk", "eagle", "falcon", "bird", "bat", "winged", "avian")):
        return "winged"
    return "humanoid"


def build_studio_view_prompt(
    character_name: str,
    form_name: str,
    form_type: str,
    view_angle: str,
    target_description: str,
    style_bible: str,
    has_source_ref: bool = False,
    lora_trigger: str = "",
    entity_category: str = "character",
) -> str:
    """Build Stage 2 Cohesive Multi-Angle View prompt anchored strictly to the locked Hero Concept (image 1)."""
    prefix = f"{lora_trigger.strip()}, " if lora_trigger and lora_trigger.strip() else ""
    bucket = detect_studio_mode_bucket(form_name, form_type, entity_category, description=target_description)
    is_non_char = bucket in ("ship", "base", "prop")

    if is_non_char:
        ship_directives = {
            "front": (
                "Strict DEAD-ON HEAD-ON orthographic front bow elevation view of the exact spacecraft/structure from image 1: "
                "the rounded front bow/nose tip points STRAIGHT AT THE CAMERA lens directly in the center of the frame, "
                "with the full length of the fuselage foreshortened receding straight back behind the nose and BOTH port (left) "
                "and starboard (right) flanks equally visible on the left and right sides — STRICTLY NOT a side profile or three-quarter angle, "
                "centered on a clean neutral grey studio backdrop."
            ),
            "three_quarter": "Clean cinematic three-quarter hero angle of the exact spacecraft/structure from image 1 floating/centered on a neutral grey studio backdrop.",
            "side": "Strict orthographic 90-degree side broadside profile elevation of the exact spacecraft/structure from image 1, full length visible horizontally from bow to stern.",
            "back": "Strict orthographic rear stern elevation view of the exact spacecraft/structure from image 1 showing rear hull plating, engine nacelles, and thruster exhausts.",
            "top": "Strict orthographic top-down dorsal plan view of the exact spacecraft/structure from image 1 seen directly from above.",
            "wide": "Clean wide establishing studio view of the exact architectural set/structure from image 1.",
            "closeup": "Sharp 85mm macro detail close-up of the hull plating, bridge/cockpit, or weathered surface panels of image 1.",
        }
        directive = ship_directives.get(view_angle, ship_directives["three_quarter"])
        ref_clause = (
            "Faithfully preserve 100% of the exact hull geometry, surface paneling, paint stripes, weathering, and neutral studio lighting "
            "of the locked Hero Concept in image 1 (using image 2 only for underlying source silhouette fidelity). "
            "CRITICAL: This is strictly an inanimate spacecraft/vehicle/structure — NO humanoid body, NO bipedal robot, NO arms, NO legs, NO hands, NO face."
            if has_source_ref
            else (
                "Faithfully preserve 100% of the exact hull geometry, surface paneling, paint stripes, weathering, and neutral studio lighting "
                "of the locked Hero Concept in image 1. "
                "CRITICAL: This is strictly an inanimate spacecraft/vehicle/structure — NO humanoid body, NO bipedal robot, NO arms, NO legs, NO hands, NO face."
            )
        )
        return (
            f"{prefix}{directive} "
            f"Render the exact same {character_name} ({form_name}) from image 1 rotated cleanly to this camera angle. "
            f"{ref_clause} Single isolated object on a clean neutral grey studio cyclorama, sharp focus."
        )

    directive = VIEW_ANGLE_DIRECTIVES.get(view_angle, VIEW_ANGLE_DIRECTIVES["three_quarter"])
    quadruped_clause = ""
    if bucket == "creature_look":
        loco = detect_creature_locomotion(character_name, form_name, target_description, form_type)
        if loco == "quadruped":
            if view_angle == "front":
                directive = (
                    "Full-body orthographic front view of the four-legged animal standing naturally on ALL FOUR legs/feet "
                    "on the ground facing straight toward the camera, head and chest centered, horizontal back."
                )
            elif view_angle == "back":
                directive = (
                    "Full-body orthographic rear back view of the four-legged animal standing naturally on ALL FOUR legs/feet "
                    "on the ground facing directly away from the camera, showing hindquarters, tail, and back horizontally."
                )
            quadruped_clause = (
                " CRITICAL QUADRUPED ANATOMY: Four-legged animal standing solidly on ALL FOUR feet/hooves/paws with a "
                "horizontal spine — STRICTLY NEVER standing upright on hind legs, NO bipedal humanoid posture, NO humanoid arms, NO hands or fingers."
            )
        elif loco == "arachnid_insect":
            arachnid_directives = {
                "front": (
                    "Full-body symmetrical straight-on front view of the low crouching multi-legged arachnid/insect from image 1 "
                    "with all walking legs planted symmetrically on the studio floor, facing directly toward the camera."
                ),
                "three_quarter": (
                    "Full-body low crouching three-quarter view of the exact multi-legged arachnid/insect from image 1 "
                    "planted solidly on the studio floor, clearly showing its separated head/cephalothorax, rounded abdomen, "
                    "exact forehead eye cluster, mandibles/pedipalps, and articulated walking legs."
                ),
                "side": (
                    "Strict 90-degree flat orthographic side profile view of the exact low horizontal arachnid/insect from image 1 "
                    "standing on the studio floor, showing its separated head/cephalothorax on one end, rounded abdomen on the other, "
                    "and FOUR distinct articulated walking legs cleanly visible on the near side planted on the floor."
                ),
                "back": (
                    "Full-body clean rear back view of the exact low horizontal arachnid/insect from image 1 seen directly from behind, "
                    "showing the rounded rear abdomen and markings in the foreground with FOUR walking legs splayed symmetrically on the left "
                    "and FOUR walking legs on the right planted solidly on the studio floor."
                ),
                "top": (
                    "Clean overhead dorsal top-down orthographic plan view of the exact arachnid/insect from image 1 seen directly from above, "
                    "showing its separated head/cephalothorax and rounded abdomen with exact bilateral symmetry: "
                    "STRICTLY FOUR walking legs on the left side and FOUR walking legs on the right side (8 walking legs total — NEVER 10 legs), "
                    "plus the two smaller front pedipalps and exact forehead eye cluster."
                ),
                "closeup": (
                    "Macro studio close-up focused strictly on the front head/cephalothorax, exact forehead eye cluster, dry mandibles, "
                    "and front banded pedipalps of the arachnid/insect from image 1 — NO humanoid neck, NO human shoulders, NO robot chest."
                ),
            }
            directive = arachnid_directives.get(view_angle, arachnid_directives["three_quarter"])
            quadruped_clause = (
                " CRITICAL ARTHROPOD ANATOMY: Low horizontal multi-legged arachnid/insect body plan from image 1 "
                "(STRICTLY 4 walking legs per side = 8 walking legs total for spiders, exact forehead eye layout preserved) — "
                "STRICTLY NO humanoid torso, NO upright bipedal robot body, NO human chest, NO humanoid arms or hands."
            )
        elif loco == "biped_dino":
            quadruped_clause = (
                " CRITICAL DINOSAUR ANATOMY: Balanced horizontal theropod stance with counterbalancing tail and small forelimbs — NO upright humanoid torso or broad human shoulders."
            )
    if view_angle == "closeup":
        return (
            f"{prefix}{directive} "
            f"Close-up portrait of {character_name} ({form_name}). "
            f"Keep the exact head sculpt, facial panel seams, eyes/optics, ears, colors, weathered materials, "
            f"and neutral dark-grey studio lighting of image 1, photographed with a sharp 85mm macro studio portrait lens "
            f"revealing fine surface micro-texture and seam detail. Clean neutral studio background, sharp focus."
        )
    ref_clause = (
        "Faithfully preserve 100% of the exact surface materials, armor plating, mechanical endoskeleton/joints, "
        "colors, weathering, proportions, and neutral dark-grey studio lighting of the locked Hero Concept in image 1 "
        "(using image 2 only for underlying source silhouette fidelity)."
        if has_source_ref
        else (
            "Faithfully preserve 100% of the exact surface materials, armor plating, mechanical endoskeleton/joints, "
            "colors, weathering, proportions, and neutral dark-grey studio lighting of the locked Hero Concept in image 1."
        )
    )
    return (
        f"{prefix}{directive} "
        f"Render the exact same {character_name} ({form_name}) from image 1 rotated cleanly to this camera angle. "
        f"{ref_clause}{quadruped_clause} Single isolated subject on a clean neutral grey studio cyclorama, sharp focus."
    )


# ───────────────────────────────────────────────────────────────────────────
# Native ComfyUI Video Upscale & Restore Workflows (Zero Custom Nodes)
# ───────────────────────────────────────────────────────────────────────────

SEEDVR2_DIT_MODEL = "seedvr2_7b_sharp_fp16.safetensors"
SEEDVR2_VAE_MODEL = "seedvr2_ema_vae_fp16.safetensors"
REALESRGAN_ANIME_MODEL = "RealESRGAN_x4plus_anime_6B.pth"
ULTRASHARP_4X_MODEL = "4x-UltraSharp.pth"


def build_seedvr2_upscale_workflow(
    video_rel_path: str,
    target_width: int,
    target_height: int,
    output_prefix: str = "videepo_upscale_seedvr2",
    dit_model: str = SEEDVR2_DIT_MODEL,
    vae_model: str = SEEDVR2_VAE_MODEL,
    color_correction: str = "lab",
    temporal_overlap: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    """Native ComfyUI v0.37+ SeedVR2 7B Sharp one-step video restoration & upscaling graph."""
    cc = color_correction if color_correction in ("lab", "wavelet", "adain", "none") else "lab"
    return {
        "1": {"class_type": "LoadVideo", "inputs": {"file": video_rel_path}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "3": {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["2", 0],
                "upscale_method": "lanczos",
                "width": int(target_width),
                "height": int(target_height),
                "crop": "disabled",
            },
        },
        "4": {"class_type": "SeedVR2Preprocess", "inputs": {"resized_images": ["3", 0]}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": vae_model}},
        "6": {"class_type": "UNETLoader", "inputs": {"unet_name": dit_model, "weight_dtype": "default"}},
        "7": {
            "class_type": "VAEEncodeTiled",
            "inputs": {
                "pixels": ["4", 0],
                "vae": ["5", 0],
                "tile_size": 512,
                "overlap": 128,
                "temporal_size": 64,
                "temporal_overlap": 8,
            },
        },
        "8": {
            "class_type": "SeedVR2TemporalChunk",
            "inputs": {
                "latent": ["7", 0],
                "temporal_overlap": int(max(0, temporal_overlap)),
                "chunking_mode": "auto",
            },
        },
        "9": {
            "class_type": "SeedVR2Conditioning",
            "inputs": {"model": ["6", 0], "vae_conditioning": ["8", 0]},
        },
        "10": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["6", 0],
                "positive": ["9", 0],
                "negative": ["9", 1],
                "latent_image": ["8", 0],
                "seed": int(seed),
                "steps": 1,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "11": {
            "class_type": "SeedVR2TemporalMerge",
            "inputs": {"latents": ["10", 0], "temporal_overlap": ["8", 1]},
        },
        "12": {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": ["11", 0],
                "vae": ["5", 0],
                "tile_size": 512,
                "overlap": 128,
                "temporal_size": 64,
                "temporal_overlap": 8,
            },
        },
        "13": {
            "class_type": "SeedVR2PostProcessing",
            "inputs": {
                "images": ["12", 0],
                "original_resized_images": ["3", 0],
                "color_correction_method": cc,
            },
        },
        "14": {
            "class_type": "CreateVideo",
            "inputs": {"images": ["13", 0], "fps": ["2", 2], "bit_depth": "auto", "color_space": "sRGB"},
        },
        "15": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["14", 0],
                "filename_prefix": output_prefix,
                "format": "mp4",
                "format.codec": "h264",
                "format.codec.encoding": "re-encode",
                "format.codec.encoding.crf": 14.0,
            },
        },
    }


def build_pixel_upscale_workflow(
    video_rel_path: str,
    target_width: int,
    target_height: int,
    output_prefix: str = "videepo_upscale_pixel",
    upscale_model: str = REALESRGAN_ANIME_MODEL,
) -> Dict[str, Any]:
    """Native ComfyUI pixel-faithful upscaler (RealESRGAN_x4plus_anime_6B or 4x-UltraSharp) + Lanczos target fit."""
    return {
        "1": {"class_type": "LoadVideo", "inputs": {"file": video_rel_path}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "3": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": upscale_model}},
        "4": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["3", 0], "image": ["2", 0]}},
        "5": {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["4", 0],
                "upscale_method": "lanczos",
                "width": int(target_width),
                "height": int(target_height),
                "crop": "disabled",
            },
        },
        "6": {
            "class_type": "CreateVideo",
            "inputs": {"images": ["5", 0], "fps": ["2", 2], "bit_depth": "auto", "color_space": "sRGB"},
        },
        "7": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["6", 0],
                "filename_prefix": output_prefix,
                "format": "mp4",
                "format.codec": "h264",
                "format.codec.encoding": "re-encode",
                "format.codec.encoding.crf": 14.0,
            },
        },
    }


def resolve_minimax_h3_turbo_lora(turbo_lora: Optional[str]) -> str:
    from . import lora_registry

    spec = lora_registry.resolve_turbo_lora_spec(turbo_lora)
    return str(spec["id"])


def resolve_minimax_h3_quality_lora(quality_lora: Optional[str]) -> str:
    from . import lora_registry

    spec = lora_registry.resolve_quality_lora_spec(quality_lora)
    return str(spec["filename"]) if spec else ""


def select_minimax_h3_transformation_defaults(
    vid_params: Dict[str, Any],
    *,
    has_multi_anchor: bool,
    has_end_anchor: bool = False,
    reverse_pass: bool = False,
) -> Tuple[str, int, bool]:
    """
    Resolve effective (h3_mode, h3_steps, use_char_sheets) for MiniMax H3.
    When forward multi-anchor transformation refs (Mid/End transition beats) are attached
    and the caller did not override these knobs explicitly, auto-route to:
      - h3_mode='motion_transfer' (uses full-color RGB guide + Qwen3-VL multi-<Picture N>)
      - steps=8 (sharper intermediate anatomy & cleaner lighting continuity)
      - use_char_sheets=False when a scene-matched End Anchor is already attached
        (avoids neutral studio turnaround background bleed while allowing explicit opt-in).
    For single-anchor runs, LightX2V-Silver defaults to 8 steps while Pika Flex defaults to 6 steps.
    """
    raw_mode = str(vid_params.get("h3_mode") or "").strip().lower()
    if raw_mode in ("ffp", "motion_transfer", "style_transfer", "fun_control"):
        h3_mode = raw_mode
    else:
        h3_mode = "motion_transfer" if (has_multi_anchor and not reverse_pass) else "ffp"

    eff_turbo = resolve_minimax_h3_turbo_lora(vid_params.get("turbo_lora"))
    raw_steps = vid_params.get("steps")
    if raw_steps is not None:
        if eff_turbo == "lightx2v_silver_8s":
            h3_steps = max(4, min(12, int(raw_steps)))
        else:
            h3_steps = 8 if int(raw_steps) >= 8 else 6
    else:
        h3_steps = 8 if (eff_turbo == "lightx2v_silver_8s" or (has_multi_anchor and not reverse_pass)) else 6

    raw_sheets = vid_params.get("use_char_sheets")
    if raw_sheets is not None:
        use_char_sheets = bool(raw_sheets)
    else:
        use_char_sheets = not (has_end_anchor and not reverse_pass)

    return h3_mode, h3_steps, use_char_sheets


def format_minimax_h3_prompt(
    base_prompt: str,
    h3_mode: str = "ffp",
    num_char_sheets: int = 0,
    reverse_pass: bool = False,
    anchor_descriptions: Optional[List[str]] = None,
) -> str:
    """Format a Videepo video prompt with the exact Alissonerdx / MiniMax H3 trigger and <Picture N> role tags."""
    mode = str(h3_mode or "ffp").strip().lower()
    clean = (base_prompt or "").strip()
    if not clean:
        clean = (
            "Remaster this shot into ultra-photorealistic IMAX live-action sci-fi film footage "
            "matching <Picture 1>, with natural lighting, realistic materials, and 35mm film grain."
        )

    clean_anchors = [str(a).strip() for a in (anchor_descriptions or []) if str(a).strip()]
    anchor_clause = ""
    if clean_anchors:
        joined_anchors = " ".join(
            a if a.endswith((".", "!", "?")) else f"{a}."
            for a in clean_anchors
        )
        anchor_clause = (
            f" Follow these chronological visual milestones cleanly across the clip: {joined_anchors} "
            "Maintain uniform bright cinematic lighting, crisp photorealistic materials, and continuous "
            "mechanical motion across every intermediate frame with no exposure dip, no stalled pose, "
            "and no hallucinated extra parts."
        )

    sheet_start = 2 + len(clean_anchors)
    sheet_clause = ""
    if num_char_sheets > 0:
        tags = ", ".join(f"<Picture {i}>" for i in range(sheet_start, sheet_start + num_char_sheets))
        sheet_clause = f" Keep character designs and materials strictly consistent with {tags}."

    if mode == "style_transfer":
        if clean.lower().startswith("style_transfer:"):
            return clean
        return f"style_transfer: Re-render this video with the style of <Picture 1>: {clean}{sheet_clause}"

    if mode == "motion_transfer":
        if reverse_pass:
            description = clean.partition(':')[2].strip() if clean.lower().startswith('motion_transfer:') else clean
            return (
                'motion_transfer: Start at <Picture 1>. Follow the supplied guide exactly as shown. '
                'It already shows the following scene in reverse chronological order, from end to start. '
                f'Forward scene description for context only: {description}{sheet_clause}'
            )
        if clean.lower().startswith("motion_transfer:"):
            suffix = ""
            if anchor_clause and "<Picture 2>" not in clean:
                suffix += anchor_clause
            if sheet_clause and f"<Picture {sheet_start}>" not in clean:
                suffix += sheet_clause
            return f"{clean}{suffix}"
        if clean_anchors:
            return (
                f"motion_transfer: The subject from <Picture 1> performs the exact transformation motion, "
                f"timing, and camera of the guide video. <Picture 1> is Frame 0 (the opening visual anchor)."
                f"{anchor_clause} {clean}{sheet_clause}"
            )
        return (
            f"motion_transfer: The subjects from <Picture 1> perform the exact motion, timing, and camera of the guide video. "
            f"{clean}{sheet_clause}"
        )

    if mode == "fun_control":
        if "<Picture 1>" in clean:
            return f"{clean}{anchor_clause}{sheet_clause}"
        return f"{clean} Match the exact visual style, lighting, and subject design of <Picture 1>.{anchor_clause}{sheet_clause}"

    # Default: FFP (Motion Transfer FFP v1.0 — First-Frame Propagation)
    if clean.lower().startswith("vfx_edit:"):
        if "<Picture 1>" in clean:
            suffix = ""
            if anchor_clause and "<Picture 2>" not in clean:
                suffix += anchor_clause
            if sheet_clause and f"<Picture {sheet_start}>" not in clean:
                suffix += sheet_clause
            return f"{clean}{suffix}"
        return (
            f"{clean}{anchor_clause}{sheet_clause} <Picture 1> is the edited first frame of the video: "
            "propagate its changes through the whole clip while keeping the original motion, timing and camera."
        )
    return (
        f"vfx_edit: Remaster this clip into ultra-photorealistic IMAX live-action VFX matching <Picture 1>: {clean}{anchor_clause}{sheet_clause} "
        "<Picture 1> is the edited first frame of the video: propagate its changes through the whole clip "
        "while keeping the original motion, timing and camera."
    )


def build_minimax_h3_workflow(
    src_video_rel: str,
    ref_image_rels: List[str],
    prompt_text: str,
    output_prefix: str,
    width: int = 896,
    height: int = 672,
    h3_length: int = 90,
    h3_mode: str = "ffp",
    steps: int = 8,
    shift_video: Optional[float] = None,
    shift_audio: float = 3.0,
    task_lora_strength: float = 1.0,
    turbo_lora: str = "lightx2v_silver_8s",
    turbo_lora_strength: float = 1.0,
    quality_lora: str = "none",
    quality_lora_strength: float = 0.45,
    ref_image_size: str = "match",
    seed: int = 42,
    canny_low: float = 0.18,
    canny_high: float = 0.45,
    fun_control_strength: float = 0.85,
    attention_backend: str = "comfy kitchen attention",
    unet_name: str = MINIMAX_H3_UNET,
    clip_name: str = MINIMAX_H3_CLIP,
    vae_name: str = MINIMAX_H3_VAE,
    reverse_pass: bool = False,
    prefix_guide_video_rel: Optional[str] = None,
    prefix_guide_frames: int = 0,
) -> Dict[str, Any]:
    """
    Build a 100% native ComfyUI 0.37.0 MiniMax H3 ref2va API workflow (zero custom nodes).
    SaveVideo is node '30'. Supports:
      - h3_mode='ffp'             : Motion Transfer FFP v1.0 (Frame 0 propagation + aligned source guide)
      - h3_mode='motion_transfer' : Motion Transfer v1.0 (Guide Latents + 1..N multi-ref pictures)
      - h3_mode='style_transfer'  : Style Transfer v1.0 (Style ref + aligned source guide)
      - h3_mode='fun_control'     : Native FunControlNet Union 2.0 (Canny control + Frame 0 anchor)
      - turbo_lora='lightx2v_silver_8s' (default): LightX2V-Silver 8-step turbo + euler + BasicScheduler('simple')
      - turbo_lora='pika_flex'          (fast/legacy): Pika Flex 6/8-step turbo + lcm + ManualSigmas
      - quality_lora='none' | 'motion_combat' | 'cinematic_v1' (single optional quality LoRA; never stack >1)
    """
    from . import lora_registry

    mode = str(h3_mode or "ffp").strip().lower()
    turbo_spec = lora_registry.resolve_turbo_lora_spec(turbo_lora)
    eff_turbo = str(turbo_spec["id"])
    turbo_lora_file = str(turbo_spec["filename"])
    eff_shift_video = float(shift_video) if shift_video is not None else float(turbo_spec["shift_video"])
    resolved_quality_lora = resolve_minimax_h3_quality_lora(quality_lora)
    rsize = "max" if str(ref_image_size or "match").strip().lower() == "max" else "match"

    lora_by_mode = {
        "ffp": MINIMAX_H3_FFP_LORA,
        "motion_transfer": MINIMAX_H3_MOTION_LORA,
        "style_transfer": MINIMAX_H3_STYLE_LORA,
        "fun_control": "",
    }
    task_lora = lora_by_mode.get(mode, MINIMAX_H3_FFP_LORA)

    g: Dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "4": {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {"model": ["1", 0], "shift_video": eff_shift_video, "shift_audio": float(shift_audio)},
        },
        "5": {
            "class_type": "ModelAttentionBackend",
            "inputs": {"model": ["4", 0], "attention": attention_backend},
        },
        "6": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["5", 0], "lora_name": turbo_lora_file, "strength_model": float(turbo_lora_strength)},
        },
        "10": {"class_type": "LoadVideo", "inputs": {"file": src_video_rel}},
        "11": {"class_type": "GetVideoComponents", "inputs": {"video": ["10", 0]}},
        "12": {
            "class_type": "ImageFromBatch",
            "inputs": {"image": ["11", 0], "batch_index": 0, "length": int(h3_length)},
        },
    }

    model_ref: List[Any] = ["6", 0]
    if task_lora:
        g["7"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": task_lora, "strength_model": float(task_lora_strength)},
        }
        model_ref = ["7", 0]

    if resolved_quality_lora and float(quality_lora_strength) > 0.0:
        g["7q"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": resolved_quality_lora,
                "strength_model": float(quality_lora_strength),
            },
        }
        model_ref = ["7q", 0]

    if mode == "fun_control":
        g["8"] = {"class_type": "ModelPatchLoader", "inputs": {"name": MINIMAX_H3_FUN_CN_PATCH}}
        g["9"] = {
            "class_type": "Canny",
            "inputs": {"image": ["12", 0], "low_threshold": float(canny_low), "high_threshold": float(canny_high)},
        }
        g["9b"] = {
            "class_type": "MiniMaxH3FunControlNetApply",
            "inputs": {
                "model": model_ref,
                "model_patch": ["8", 0],
                "vae": ["3", 0],
                "strength": float(fun_control_strength),
                "start_percent": 0.0,
                "end_percent": 0.85,
                "control_video": ["9", 0],
            },
        }
        model_ref = ["9b", 0]

    ref_inputs: Dict[str, Any] = {
        "clip": ["2", 0],
        "vae": ["3", 0],
        "prompt": prompt_text,
        "width": int(width),
        "height": int(height),
        "length": int(h3_length),
        "ref_image_size": rsize,
    }
    for idx, img_rel in enumerate(ref_image_rels[:9]):
        nid = f"15_{idx}"
        g[nid] = {"class_type": "LoadImage", "inputs": {"image": img_rel}}
        ref_inputs[f"ref_images.ref_image_{idx}"] = [nid, 0]

    g["20"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": ref_inputs}

    guide_image_ref: List[Any] = ["15_0", 0] if (mode == "fun_control" and "15_0" in g) else ["12", 0]
    if prefix_guide_video_rel and 0 < int(prefix_guide_frames) < int(h3_length) and mode != "fun_control":
        # Window 2+ auto-tiling bridge: lock slots [0 .. p_len-1] directly to Window i-1's rendered overlap clip
        # while keeping slots [p_len .. h3_length-1] driven by Window i's source guide frames.
        p_len = int(prefix_guide_frames)
        g["13a"] = {"class_type": "LoadVideo", "inputs": {"file": prefix_guide_video_rel}}
        g["13b"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["13a", 0]}}
        g["13c"] = {
            "class_type": "ImageFromBatch",
            "inputs": {"image": ["13b", 0], "batch_index": 0, "length": p_len},
        }
        g["13d"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["13c", 0],
                "upscale_method": "lanczos",
                "width": int(width),
                "height": int(height),
                "crop": "center",
            },
        }
        g["13e"] = {
            "class_type": "ImageFromBatch",
            "inputs": {"image": ["12", 0], "batch_index": p_len, "length": int(h3_length) - p_len},
        }
        g["13f"] = {"class_type": "ImageBatch", "inputs": {"image1": ["13d", 0], "image2": ["13e", 0]}}
        guide_image_ref = ["13f", 0]
    elif reverse_pass and mode == 'motion_transfer':
        # A reference picture alone is not time-bound. Replace (don't prepend)
        # guide slot zero with the end KF, leaving every remaining index intact.
        if not ref_image_rels or h3_length < 2:
            raise ValueError('Reverse motion transfer needs an end keyframe and a guide sequence')
        g['12a'] = {
            'class_type': 'ImageScale',
            'inputs': {'image': ['15_0', 0], 'upscale_method': 'lanczos', 'width': int(width),
                       'height': int(height), 'crop': 'center'},
        }
        g['12b'] = {
            'class_type': 'ImageFromBatch',
            'inputs': {'image': ['12', 0], 'batch_index': 1, 'length': int(h3_length) - 1},
        }
        g['12c'] = {'class_type': 'ImageBatch', 'inputs': {'image1': ['12a', 0], 'image2': ['12b', 0]}}
        guide_image_ref = ['12c', 0]
    g["21"] = {
        "class_type": "MiniMaxH3AddGuide",
        "inputs": {
            "positive": ["20", 0],
            "latent": ["20", 1],
            "vae": ["3", 0],
            "image": guide_image_ref,
            "frame_idx": 0,
        },
    }

    g["22"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}}
    g["23"] = {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": ["21", 0]}}
    if str(turbo_spec.get("scheduler") or "simple") == "manual_sigmas" or eff_turbo == "pika_flex":
        sigmas = MINIMAX_H3_SIGMAS_8STEP if int(steps) >= 8 else MINIMAX_H3_SIGMAS_6STEP
        g["24"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": str(turbo_spec.get("sampler") or "lcm")}}
        g["25"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": sigmas}}
    else:
        g["24"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": str(turbo_spec.get("sampler") or "euler")}}
        g["25"] = {
            "class_type": "BasicScheduler",
            "inputs": {
                "model": model_ref,
                "scheduler": str(turbo_spec.get("scheduler") or "simple"),
                "steps": max(4, min(12, int(steps))),
                "denoise": 1.0,
            },
        }
    g["26"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["22", 0],
            "guider": ["23", 0],
            "sampler": ["24", 0],
            "sigmas": ["25", 0],
            "latent_image": ["20", 1],
        },
    }
    g["27"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["26", 0]}}
    g["28"] = {"class_type": "VAEDecode", "inputs": {"samples": ["27", 0], "vae": ["3", 0]}}
    g["29"] = {"class_type": "CreateVideo", "inputs": {"images": ["28", 0], "fps": 24}}
    g["30"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["29", 0],
            "filename_prefix": output_prefix,
            "format": "mp4",
            "codec": "h264",
        },
    }
    return g


def build_minimax_h3_lms_repair_workflow(
    src_video_rel: str,
    output_prefix: str,
    width: int = 896,
    height: int = 672,
    h3_length: int = 90,
    seed: int = 42,
    lora_strength: float = 1.0,
    attention_backend: str = "comfy kitchen attention",
) -> Dict[str, Any]:
    """
    Native ComfyUI 0.37.0 second-pass MiniMax H3 LMS v1.0 Repair Alternative workflow.
    Removes fast-motion comb streaks/speckles while preserving original colors. SaveVideo is node '30'.
    """
    g = build_minimax_h3_workflow(
        src_video_rel=src_video_rel,
        ref_image_rels=[],
        prompt_text=MINIMAX_H3_LMS_REPAIR_ALT_PROMPT,
        output_prefix=output_prefix,
        width=width,
        height=height,
        h3_length=h3_length,
        h3_mode="ffp",
        steps=6,
        shift_video=12.0,
        shift_audio=3.0,
        task_lora_strength=lora_strength,
        turbo_lora="pika_flex",
        quality_lora="none",
        ref_image_size="match",
        seed=seed,
        attention_backend=attention_backend,
    )
    g["7"]["inputs"]["lora_name"] = MINIMAX_H3_LMS_REPAIR_ALT_LORA
    return g


SAM3_CKPT = "sam3.1_multiplex_fp16.safetensors"


def build_sam3_video_mask_workflow(
    *,
    src_video_rel: str,
    mask_prompt: str,
    output_prefix: str,
    fps: float = 16.0,
    threshold: float = 0.42,
    max_objects: int = 8,
    detect_interval: int = 1,
    ckpt_name: str = SAM3_CKPT,
) -> Dict[str, Any]:
    """
    Native ComfyUI SAM3.1 open-vocabulary video segmentation workflow (zero custom nodes).
    Produces a per-frame grayscale alpha matte MP4 at SaveVideo node '9'.
    """
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": mask_prompt}},
        "3": {"class_type": "LoadVideo", "inputs": {"file": src_video_rel}},
        "4": {"class_type": "GetVideoComponents", "inputs": {"video": ["3", 0]}},
        "5": {
            "class_type": "SAM3_VideoTrack",
            "inputs": {
                "images": ["4", 0],
                "model": ["1", 0],
                "conditioning": ["2", 0],
                "detection_threshold": float(max(0.05, min(0.95, threshold))),
                "max_objects": int(max(1, min(64, max_objects))),
                "detect_interval": int(max(1, detect_interval)),
            },
        },
        "6": {
            "class_type": "SAM3_TrackToMask",
            "inputs": {"track_data": ["5", 0], "object_indices": ""},
        },
        "7": {"class_type": "MaskToImage", "inputs": {"mask": ["6", 0]}},
        "8": {"class_type": "CreateVideo", "inputs": {"images": ["7", 0], "fps": float(max(1.0, fps))}},
        "9": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["8", 0],
                "filename_prefix": output_prefix,
                "format": "mp4",
                "codec": "h264",
            },
        },
    }
