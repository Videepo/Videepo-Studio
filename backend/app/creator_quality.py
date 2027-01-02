from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from . import db, media


def infer_angle_from_text(text: str) -> Optional[str]:
    """Infer camera view angle from natural-language scene/motion descriptions."""
    low = (text or "").lower()
    if not low:
        return None
    if any(k in low for k in ("extreme close-up", "close-up", "closeup", "macro portrait", "tight on face", "headshot")):
        return "closeup"
    if any(k in low for k in ("from behind", "rear view", "back view", "walking away", "facing away", "back of")):
        return "back"
    if any(k in low for k in ("side profile", "profile view", "90-degree side", "facing left", "facing right")):
        return "side"
    if any(k in low for k in ("overhead", "top-down", "bird's-eye", "dorsal view", "viewed from above")):
        return "top"
    if any(k in low for k in ("front view", "facing camera", "straight-on", "head-on")):
        return "front"
    if any(k in low for k in ("three-quarter", "3/4 view")):
        return "three_quarter"
    return None


def extract_regional_character_mask(
    frame_bgr: np.ndarray,
    bbox_norm_1000: Sequence[int],
    *,
    use_grabcut: bool = True,
    feather_px: int = 11,
) -> np.ndarray:
    """
    Build a soft-feathered float32 `[0.0, 1.0]` regional subject mask from a `[0..1000]`
    2D bounding box using fast OpenCV GrabCut foreground extraction (with rounded-box fallback
    on uniform/tiny regions). Prevents multi-character identity/color bleed.
    """
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 2, int(round(bbox_norm_1000[0] / 1000.0 * w))))
    y1 = max(0, min(h - 2, int(round(bbox_norm_1000[1] / 1000.0 * h))))
    x2 = max(x1 + 2, min(w, int(round(bbox_norm_1000[2] / 1000.0 * w))))
    y2 = max(y1 + 2, min(h, int(round(bbox_norm_1000[3] / 1000.0 * h))))
    bw, bh = x2 - x1, y2 - y1

    mask_u8 = np.zeros((h, w), dtype=np.uint8)
    if use_grabcut and bw >= 24 and bh >= 24 and (bw < w - 4 or bh < h - 4):
        try:
            scale = min(1.0, 320.0 / float(max(w, h)))
            sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
            small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
            rx = max(1, int(round(x1 * scale)))
            ry = max(1, int(round(y1 * scale)))
            rw = min(sw - rx - 1, max(8, int(round(bw * scale))))
            rh = min(sh - ry - 1, max(8, int(round(bh * scale))))
            gc_mask = np.zeros((sh, sw), dtype=np.uint8)
            bgd = np.zeros((1, 65), np.float64)
            fgd = np.zeros((1, 65), np.float64)
            cv2.grabCut(small, gc_mask, (rx, ry, rw, rh), bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
            fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            if int(np.sum(fg > 0)) >= int(0.12 * rw * rh):
                mask_u8 = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
        except Exception:
            mask_u8 = np.zeros((h, w), dtype=np.uint8)

    if int(np.sum(mask_u8 > 0)) == 0:
        cv2.rectangle(mask_u8, (x1, y1), (x2, y2), 255, thickness=-1)

    k = max(3, int(feather_px) | 1)
    blurred = cv2.GaussianBlur(mask_u8, (k, k), 0)
    return (blurred.astype(np.float32) / 255.0).clip(0.0, 1.0)


def _describe_bbox_screen_region(bbox: Sequence[int]) -> str:
    cx = (bbox[0] + bbox[2]) * 0.5
    cy = (bbox[1] + bbox[3]) * 0.5
    area = ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / 1_000_000.0
    horiz = "left side" if cx < 380 else ("right side" if cx > 620 else "center")
    vert = "upper" if cy < 360 else ("lower" if cy > 660 else "mid")
    depth = "foreground" if area >= 0.22 else ("background" if area <= 0.07 else "midground")
    return f"{horiz} ({vert} {depth}, x={int(round(bbox[0]/10))}%-{int(round(bbox[2]/10))}%)"


def build_regional_spatial_prompt_clause(
    conn,
    chunk_id: str,
    sheets: Sequence[Dict[str, Any]],
    *,
    look_ref_offset: int = 0,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    When 2+ characters are attached to a shot and have spatial 2D bounding boxes in `character_sightings`,
    generate an explicit spatial-region prompt anchor mapping each `image N` reference strictly to its
    screen coordinates so multi-character shots do not cross-bleed colors or armor.
    """
    if len(sheets) < 1:
        return "", []

    s_rows = conn.execute(
        """
        SELECT resolved_form_id, predicted_form_id, bbox_json, suggested_angle
        FROM character_sightings
        WHERE chunk_id = ? AND triage_status != 'rejected' AND bbox_json IS NOT NULL AND bbox_json != ''
        ORDER BY CASE triage_status WHEN 'confirmed' THEN 0 ELSE 1 END, confidence DESC
        """,
        (chunk_id,),
    ).fetchall()

    bbox_by_form: Dict[str, List[int]] = {}
    for r in s_rows:
        fid = r["resolved_form_id"] or r["predicted_form_id"]
        if fid and fid not in bbox_by_form:
            bb = db.parse_json_col(r["bbox_json"], None)
            if isinstance(bb, list) and len(bb) == 4:
                bbox_by_form[str(fid)] = [int(x) for x in bb]

    regions: List[Dict[str, Any]] = []
    clauses: List[str] = []
    for idx, sh in enumerate(sheets[:2]):
        fid = str(sh.get("form_id") or sh.get("id") or "")
        bb = bbox_by_form.get(fid)
        img_num = idx + 2 + int(look_ref_offset)
        if bb:
            loc = _describe_bbox_screen_region(bb)
            regions.append({"form_id": fid, "name": sh["name"], "bbox": bb, "ref_image_index": img_num, "region": loc})
            clauses.append(
                f"Apply {sh['name']} (image {img_num}, {sh.get('view_angle', 'matched')} view) STRICTLY to the subject on the {loc}"
            )

    if len(clauses) >= 2:
        joined = "; ".join(clauses)
        return (
            f" MULTI-CHARACTER REGIONAL ISOLATION: {joined}. Keep each character's armor palette, "
            "surface finish, and silhouette strictly isolated to their own spatial position with zero cross-character color bleed."
        ), regions
    if len(clauses) == 1 and len(sheets) == 1:
        return f" SPATIAL SUBJECT LOCK: {clauses[0]}.", regions
    return "", regions


def probe_open_creator_comfy_nodes(avail_nodes: Set[str]) -> Dict[str, Any]:
    """Detect optional open-creator ComfyUI custom nodes (`VideoDeflicker`, `SeedVR2`, `SAM2`, `BiRefNet`)."""
    deflicker_node = next(
        (n for n in ("VideoDeflicker", "RAFTVideoDeflicker", "Deflicker") if n in avail_nodes),
        None,
    )
    seedvr2_node = next(
        (n for n in ("SeedVR2VideoUpscaler", "SeedVR2", "SeedVR2Restore") if n in avail_nodes),
        None,
    )
    sam2_node = next(
        (n for n in ("SAM2Segmentation", "Sam2Segmentation", "SAM2Ultra") if n in avail_nodes),
        None,
    )
    birefnet_node = next(
        (n for n in ("BiRefNet", "LayerMask: BiRefNetUltra", "BiRefNet_hugo") if n in avail_nodes),
        None,
    )
    return {
        "comfy_video_deflicker_node": deflicker_node,
        "comfy_seedvr2_node": seedvr2_node,
        "comfy_sam2_node": sam2_node,
        "comfy_birefnet_node": birefnet_node,
        "builtin_dis_optical_flow_deflicker": True,
        "builtin_grabcut_regional_masks": True,
        "builtin_temporal_detail_restore": True,
    }


def apply_optical_flow_deflicker_frames(
    frames_rgb: Sequence[np.ndarray],
    *,
    strength: float = 0.65,
    restore_micro_detail: bool = False,
) -> List[np.ndarray]:
    """
    RAFT-style Bidirectional Dense Optical-Flow Temporal Deflicker (DIS Optical Flow):
      1) Computes forward (`t -> t-1`, `t -> t+1`) and backward (`t-1 -> t`, `t+1 -> t`) DIS optical flow.
      2) Computes forward-backward consistency mask (`fb_err < 2.0 px`) so moving edges/occlusions never ghost!
      3) Smooths low-frequency CIELAB illumination flicker along motion trajectories while keeping 100% of
         high-frequency spatial detail (and optionally applies temporally-consistent micro-detail sharpening).
    """
    n = len(frames_rgb)
    if n < 3:
        return [f.copy() for f in frames_rgb]

    str_c = max(0.0, min(1.0, float(strength)))
    h, w = frames_rgb[0].shape[:2]
    # Compute flow at half-res (max 320px wide) for high speed & noise immunity
    fw = min(w, 320)
    fh = max(32, int(round(h * (fw / float(max(1, w))))))

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    grays_small = [
        cv2.cvtColor(cv2.resize(f, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        for f in frames_rgb
    ]
    labs = [cv2.cvtColor(f, cv2.COLOR_RGB2LAB).astype(np.float32) for f in frames_rgb]

    sx = float(w) / float(fw)
    sy = float(h) / float(fh)
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    def _warp_luma_with_confidence(src_idx: int, dst_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        flow_dst_to_src = dis.calc(grays_small[dst_idx], grays_small[src_idx], None)
        flow_src_to_dst = dis.calc(grays_small[src_idx], grays_small[dst_idx], None)
        # Forward-backward check in small space
        sh_s, sw_s = grays_small[0].shape
        gx_s, gy_s = np.meshgrid(np.arange(sw_s, dtype=np.float32), np.arange(sh_s, dtype=np.float32))
        back_flow = cv2.remap(
            flow_src_to_dst,
            gx_s + flow_dst_to_src[:, :, 0],
            gy_s + flow_dst_to_src[:, :, 1],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        fb_err = np.hypot(
            flow_dst_to_src[:, :, 0] + back_flow[:, :, 0],
            flow_dst_to_src[:, :, 1] + back_flow[:, :, 1],
        )
        conf_small = np.clip(1.0 - (fb_err / 2.5), 0.0, 1.0).astype(np.float32)
        conf_full = cv2.resize(conf_small, (w, h), interpolation=cv2.INTER_LINEAR)

        fx_full = cv2.resize(flow_dst_to_src[:, :, 0], (w, h), interpolation=cv2.INTER_LINEAR) * sx
        fy_full = cv2.resize(flow_dst_to_src[:, :, 1], (w, h), interpolation=cv2.INTER_LINEAR) * sy
        warped_l = cv2.remap(
            labs[src_idx][:, :, 0],
            grid_x + fx_full,
            grid_y + fy_full,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return warped_l, conf_full

    out_frames: List[np.ndarray] = []
    k_low = max(15, (min(w, h) // 18) | 1)

    for t in range(n):
        cur_lab = labs[t].copy()
        cur_l = cur_lab[:, :, 0]
        cur_low = cv2.GaussianBlur(cur_l, (k_low, k_low), 0)
        cur_high = cur_l - cur_low

        acc_low = cur_low.copy()
        acc_w = np.ones((h, w), dtype=np.float32)

        for nb in (t - 1, t + 1):
            if 0 <= nb < n:
                w_l, conf = _warp_luma_with_confidence(nb, t)
                w_low = cv2.GaussianBlur(w_l, (k_low, k_low), 0)
                # OpenCV LAB L* is scaled to [0..255] (100 CIE L* = 255). Gate only massive scene-cut/explosion jumps (>95 units).
                photometric_gate = np.clip(1.0 - (np.abs(w_low - cur_low) / 95.0), 0.0, 1.0)
                weight = conf * photometric_gate * 1.15
                acc_low += w_low * weight
                acc_w += weight

        smoothed_low = acc_low / np.maximum(acc_w, 1e-4)
        blended_low = cur_low * (1.0 - str_c) + smoothed_low * str_c

        if restore_micro_detail:
            # Subtle edge-aware detail crispness boost (SeedVR2-inspired unsharp high-band lift without temporal boiling)
            fine_blur = cv2.GaussianBlur(cur_high, (3, 3), 0)
            micro = cur_high - fine_blur
            cur_high = cur_high + 0.22 * micro

        cur_lab[:, :, 0] = np.clip(blended_low + cur_high, 0.0, 255.0)
        out_frames.append(cv2.cvtColor(cur_lab.astype(np.uint8), cv2.COLOR_LAB2RGB))

    return out_frames


def apply_optical_flow_deflicker_video(
    src_video: Path,
    dst_video: Path,
    fps: float,
    *,
    strength: float = 0.65,
    restore_micro_detail: bool = False,
    crf: int = 15,
) -> Path:
    """File-to-file wrapper for optical-flow temporal deflickering + optional micro-detail restoration."""
    frames = media.extract_frames_rgb(src_video)
    if not frames:
        raise RuntimeError(f"Cannot deflicker empty video: {src_video}")
    polished = apply_optical_flow_deflicker_frames(
        frames,
        strength=strength,
        restore_micro_detail=restore_micro_detail,
    )
    media.write_frames_mp4(polished, dst_video, fps=fps, crf=crf)
    return dst_video
