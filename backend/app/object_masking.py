"""
AI-Powered Content-Aware Object & Sub-Part Masking for Videepo Studio.

Brings Premiere Pro-style AI Object Masking (semantic sub-part isolation, positive/negative
occluder mask algebra, Sharp/Smooth RGB-guided edge refinement, temporal motion-tracked
coherence, and intrinsic scene lighting / contact-occlusion preservation) into Videepo's
`SAM 3.1` multi-track WebM-Alpha compositing pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np


EdgeMode = Literal["sharp", "smooth"]


@dataclass(frozen=True)
class ContentAwareMaskConfig:
    """Controls edge snapping, occluder protection, temporal stability, and scene relighting."""

    edge_mode: EdgeMode = "sharp"
    guided_radius_px: int = 6
    guided_eps: float = 1e-3
    expansion_px: int = 0
    occluder_dilate_px: int = 2
    min_island_area_px: int = 180
    max_hole_area_px: int = 600
    temporal_ema_prev: float = 0.28
    preserve_scene_lighting: bool = True
    lighting_detail_strength: float = 0.48
    rim_tint_strength: float = 0.55
    occluder_ao_radius_px: int = 11
    occluder_ao_strength: float = 0.28


def _box_mean(arr: np.ndarray, radius: int) -> np.ndarray:
    k = max(1, int(radius) * 2 + 1)
    return cv2.blur(arr, (k, k), borderType=cv2.BORDER_REPLICATE)


def guided_filter_alpha(
    guide_bgr: np.ndarray,
    raw_alpha_u8: np.ndarray,
    *,
    radius: int = 6,
    eps: float = 1e-3,
    edge_mode: EdgeMode = "sharp",
) -> np.ndarray:
    """
    Edge-preserving local linear Guided Filter (He, Sun & Tang) operating in perceptual
    CIELAB color space so coarse segmentation masks snap cleanly to 1-pixel fabric seams,
    metallic armor joints, hair/beard borders, and prop edges without haloing.

    - `edge_mode="sharp"` applies a gentle contrast S-curve around the guided matte boundary
      for crisp geometric / fabric / armor cutouts.
    - `edge_mode="smooth"` preserves soft sub-pixel alpha gradients for fur, hair, and glow.
    """
    if guide_bgr.ndim != 3 or guide_bgr.shape[2] != 3:
        raise ValueError("guide_bgr must be an (H, W, 3) BGR uint8 image")
    h, w = guide_bgr.shape[:2]
    p_u8 = cv2.cvtColor(raw_alpha_u8, cv2.COLOR_BGR2GRAY) if raw_alpha_u8.ndim == 3 else raw_alpha_u8
    if p_u8.shape[:2] != (h, w):
        p_u8 = cv2.resize(p_u8, (w, h), interpolation=cv2.INTER_LINEAR)

    r = max(1, int(radius))
    p = p_u8.astype(np.float32) / 255.0

    # Convert BGR guide to normalized perceptual CIELAB [0..1]
    lab = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    I_l, I_a, I_b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # Build a morphological Trimap (`sure_fg`, `sure_bg`, `unknown` boundary band of +-r px)
    # and re-initialize `p` inside the unknown band via local CIELAB foreground-vs-background
    # color affinity so both +-r px over-spills AND under-shoots snap directly to true RGB seams!
    band_k = max(3, r * 2 + 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band_k, band_k))
    raw_bin = (p_u8 >= 112).astype(np.uint8) * 255
    dil = cv2.dilate(raw_bin, kern, iterations=1)
    ero = cv2.erode(raw_bin, kern, iterations=1)
    m_fg = (ero > 128).astype(np.float32)
    m_bg = (dil == 0).astype(np.float32)
    unknown = (m_fg < 0.5) & (m_bg < 0.5)

    if np.any(unknown) and np.any(m_fg > 0.5) and np.any(m_bg > 0.5):
        r_aff = max(r * 2 + 2, 10)
        w_fg = _box_mean(m_fg, r_aff)
        w_bg = _box_mean(m_bg, r_aff)
        valid_band = unknown & (w_fg > 1e-3) & (w_bg > 1e-3)
        if np.any(valid_band):
            inv_fg = 1.0 / np.maximum(w_fg, 1e-4)
            inv_bg = 1.0 / np.maximum(w_bg, 1e-4)
            mu_fg_l = _box_mean(I_l * m_fg, r_aff) * inv_fg
            mu_fg_a = _box_mean(I_a * m_fg, r_aff) * inv_fg
            mu_fg_b = _box_mean(I_b * m_fg, r_aff) * inv_fg
            mu_bg_l = _box_mean(I_l * m_bg, r_aff) * inv_bg
            mu_bg_a = _box_mean(I_a * m_bg, r_aff) * inv_bg
            mu_bg_b = _box_mean(I_b * m_bg, r_aff) * inv_bg

            d2_fg = (I_l - mu_fg_l) ** 2 + 1.35 * ((I_a - mu_fg_a) ** 2 + (I_b - mu_fg_b) ** 2)
            d2_bg = (I_l - mu_bg_l) ** 2 + 1.35 * ((I_a - mu_bg_a) ** 2 + (I_b - mu_bg_b) ** 2)
            sep = d2_fg + d2_bg
            p_aff = d2_bg / np.maximum(sep, 1e-6)
            # Blend smoothly toward raw `p` only where foreground & background share identical color (`sep ~ 0`)
            color_conf = np.clip(sep / 0.004, 0.0, 1.0)
            p_new = color_conf * p_aff + (1.0 - color_conf) * p
            p = np.where(valid_band, p_new, np.where(m_fg > 0.5, 1.0, np.where(m_bg > 0.5, 0.0, p)))

    r_gf = max(2, r // 2 + 1)
    mean_l = _box_mean(I_l, r_gf)
    mean_a = _box_mean(I_a, r_gf)
    mean_b = _box_mean(I_b, r_gf)
    mean_p = _box_mean(p, r_gf)

    # Exact 3x3 symmetric Color Guided Filter covariance system (He, Sun & Tang, ECCV 2010 Eq. 14):
    # (Sigma + eps * I_3) * a = cov(I, p) solved analytically via vectorized 3x3 cofactors in O(N).
    e = float(eps)
    s_ll = _box_mean(I_l * I_l, r_gf) - mean_l * mean_l + e
    s_la = _box_mean(I_l * I_a, r_gf) - mean_l * mean_a
    s_lb = _box_mean(I_l * I_b, r_gf) - mean_l * mean_b
    s_aa = _box_mean(I_a * I_a, r_gf) - mean_a * mean_a + e
    s_ab = _box_mean(I_a * I_b, r_gf) - mean_a * mean_b
    s_bb = _box_mean(I_b * I_b, r_gf) - mean_b * mean_b + e

    cov_lp = _box_mean(I_l * p, r_gf) - mean_l * mean_p
    cov_ap = _box_mean(I_a * p, r_gf) - mean_a * mean_p
    cov_bp = _box_mean(I_b * p, r_gf) - mean_b * mean_p

    c_ll = s_aa * s_bb - s_ab * s_ab
    c_la = s_ab * s_lb - s_la * s_bb
    c_lb = s_la * s_ab - s_aa * s_lb
    c_aa = s_ll * s_bb - s_lb * s_lb
    c_ab = s_lb * s_la - s_ll * s_ab
    c_bb = s_ll * s_aa - s_la * s_la

    det = np.maximum(1e-12, s_ll * c_ll + s_la * c_la + s_lb * c_lb)
    a_l = (c_ll * cov_lp + c_la * cov_ap + c_lb * cov_bp) / det
    a_a = (c_la * cov_lp + c_aa * cov_ap + c_ab * cov_bp) / det
    a_b = (c_lb * cov_lp + c_ab * cov_ap + c_bb * cov_bp) / det
    b0 = mean_p - (a_l * mean_l + a_a * mean_a + a_b * mean_b)

    q = (
        _box_mean(a_l, r_gf) * I_l
        + _box_mean(a_a, r_gf) * I_a
        + _box_mean(a_b, r_gf) * I_b
        + _box_mean(b0, r_gf)
    )
    q = np.clip(q, 0.0, 1.0)
    q = np.where(ero > 128, 1.0, q)
    q = np.where(dil == 0, 0.0, q)

    if edge_mode == "sharp":
        # Crisp S-curve centered at 0.48 keeps anti-aliased 1-2px edge while eliminating wide misty halos
        q = np.clip((q - 0.48) * 2.65 + 0.5, 0.0, 1.0)

    return np.clip(np.round(q * 255.0), 0, 255).astype(np.uint8)


def clean_binary_mask_topology(
    mask_u8: np.ndarray,
    *,
    min_island_area_px: int = 180,
    max_hole_area_px: int = 600,
) -> np.ndarray:
    """Remove detached small false-positive islands and fill small interior Swiss-cheese holes."""
    b = (mask_u8 >= 120).astype(np.uint8)
    if int(b.max()) == 0:
        return np.zeros_like(mask_u8)

    # 1. Drop tiny detached islands
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    keep = np.zeros_like(b)
    for lbl in range(1, n_lbl):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= int(min_island_area_px):
            keep[labels == lbl] = 1

    # 2. Fill small interior holes (invert and find small background components not touching border)
    inv = 1 - keep
    nh, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    h, w = keep.shape[:2]
    for lbl in range(1, nh):
        area = int(h_stats[lbl, cv2.CC_STAT_AREA])
        if area <= int(max_hole_area_px):
            x0 = int(h_stats[lbl, cv2.CC_STAT_LEFT])
            y0 = int(h_stats[lbl, cv2.CC_STAT_TOP])
            cw = int(h_stats[lbl, cv2.CC_STAT_WIDTH])
            ch = int(h_stats[lbl, cv2.CC_STAT_HEIGHT])
            if x0 > 0 and y0 > 0 and (x0 + cw) < w and (y0 + ch) < h:
                keep[h_labels == lbl] = 1

    return keep * np.uint8(255)


def stabilize_alpha_temporally(
    guide_frames: Sequence[np.ndarray],
    alpha_frames: Sequence[np.ndarray],
    *,
    ema_prev: float = 0.28,
) -> List[np.ndarray]:
    """
    Propagate previous-frame matte forward along dense RGB optical flow so object mask
    edges track sub-pixel fabric motion smoothly without frame-to-frame boundary chatter.
    """
    if not alpha_frames or not guide_frames or float(ema_prev) <= 0.0:
        return [a.copy() for a in alpha_frames]
    w_prev = max(0.0, min(0.65, float(ema_prev)))
    out: List[np.ndarray] = [alpha_frames[0].copy()]
    prev_gray = cv2.cvtColor(guide_frames[0], cv2.COLOR_BGR2GRAY)
    h, w = prev_gray.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    for t in range(1, len(alpha_frames)):
        cur_bgr = guide_frames[min(t, len(guide_frames) - 1)]
        cur_gray = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)
        # Backward flow (cur -> prev) for inverse remap of out[t-1] into frame t coordinates
        flow = cv2.calcOpticalFlowFarneback(
            cur_gray, prev_gray, None,
            pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.1, flags=0,
        )
        map_x = grid_x + flow[:, :, 0]
        map_y = grid_y + flow[:, :, 1]
        warped_prev = cv2.remap(
            out[t - 1].astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        # Down-weight temporal history wherever RGB brightness jumped sharply (disocclusion guard)
        photometric_err = np.abs(
            cur_gray.astype(np.float32)
            - cv2.remap(prev_gray.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        )
        conf = np.clip(1.0 - photometric_err / 48.0, 0.0, 1.0)
        eff_w = w_prev * conf
        blended = (1.0 - eff_w) * alpha_frames[t].astype(np.float32) + eff_w * warped_prev
        out.append(np.clip(np.round(blended), 0, 255).astype(np.uint8))
        prev_gray = cur_gray

    return out


def combine_target_and_occluder_mattes(
    guide_frames: Sequence[np.ndarray],
    positive_target_tracks: Sequence[Sequence[np.ndarray]],
    negative_occluder_tracks: Sequence[Sequence[np.ndarray]] = (),
    *,
    roi_mask: Optional[np.ndarray] = None,
    config: ContentAwareMaskConfig = ContentAwareMaskConfig(),
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Premiere-style Positive Target (+) minus Semantic Occluders (-) Content-Aware Object Masking.

    Returns `(refined_target_alphas, clean_occluder_unions)` aligned to `guide_frames`:
      1. Unions all `positive_target_tracks` (e.g. jacket torso + sleeve).
      2. Unions and cleans all `negative_occluder_tracks` (e.g. foreground bionic arm, beard/head, trousers)
         so occluders never suffer HSV color-key Swiss-cheese holes.
      3. Subtracts occluders cleanly, applies optional expansion/contraction, snaps edges to `guide_frames`
         via CIELAB Guided-Filter Matting (`sharp` or `smooth`), and stabilizes temporally with optical flow.
    """
    if not guide_frames:
        return [], []
    n_tot = len(guide_frames)
    h, w = guide_frames[0].shape[:2]

    def _to_gray(m: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY) if m.ndim == 3 else m
        if g.shape[:2] != (h, w):
            g = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)
        return g

    occ_k = max(1, int(config.occluder_dilate_px) * 2 + 1)
    occ_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (occ_k, occ_k)) if config.occluder_dilate_px > 0 else None

    exp_px = int(config.expansion_px)
    exp_kern = (
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (abs(exp_px) * 2 + 1, abs(exp_px) * 2 + 1))
        if exp_px != 0
        else None
    )

    roi_g = _to_gray(roi_mask) if roi_mask is not None else None

    guided_seq: List[np.ndarray] = []
    occ_union_seq: List[np.ndarray] = []

    for t in range(n_tot):
        pos_u = np.zeros((h, w), dtype=np.uint8)
        for trk in positive_target_tracks:
            if trk:
                pos_u = np.maximum(pos_u, _to_gray(trk[min(t, len(trk) - 1)]))
        if roi_g is not None:
            pos_u = cv2.bitwise_and(pos_u, roi_g)

        pos_clean = clean_binary_mask_topology(
            pos_u,
            min_island_area_px=config.min_island_area_px,
            max_hole_area_px=config.max_hole_area_px,
        )
        if exp_kern is not None:
            pos_clean = (
                cv2.dilate(pos_clean, exp_kern, iterations=1)
                if exp_px > 0
                else cv2.erode(pos_clean, exp_kern, iterations=1)
            )

        occ_u = np.zeros((h, w), dtype=np.uint8)
        for otrk in negative_occluder_tracks:
            if otrk:
                occ_i = clean_binary_mask_topology(
                    _to_gray(otrk[min(t, len(otrk) - 1)]),
                    min_island_area_px=max(80, config.min_island_area_px // 2),
                    max_hole_area_px=max(900, config.max_hole_area_px * 2),
                )
                occ_u = np.maximum(occ_u, occ_i)

        occ_guard = cv2.dilate(occ_u, occ_kern, iterations=1) if occ_kern is not None else occ_u
        net_raw = cv2.bitwise_and(pos_clean, cv2.bitwise_not(occ_guard))
        net_raw = clean_binary_mask_topology(
            net_raw,
            min_island_area_px=config.min_island_area_px,
            max_hole_area_px=config.max_hole_area_px,
        )

        # Snap boundary to true RGB seams of guide_frames[t], then re-enforce strict zero inside solid occluder cores!
        snapped = guided_filter_alpha(
            guide_frames[t],
            net_raw,
            radius=config.guided_radius_px,
            eps=config.guided_eps,
            edge_mode=config.edge_mode,
        )
        if int(occ_u.max()) > 0:
            occ_core = cv2.erode(occ_u, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
            occ_soft_inv = 1.0 - (cv2.GaussianBlur(occ_core, (3, 3), 0).astype(np.float32) / 255.0)
            snapped = np.clip(np.round(snapped.astype(np.float32) * occ_soft_inv), 0, 255).astype(np.uint8)

        guided_seq.append(snapped)
        occ_union_seq.append(occ_u)

    stabilized = stabilize_alpha_temporally(guide_frames, guided_seq, ema_prev=config.temporal_ema_prev)
    return stabilized, occ_union_seq


def apply_intrinsic_garment_lighting(
    stylized_bgr: np.ndarray,
    base_scene_bgr: np.ndarray,
    garment_alpha_u8: np.ndarray,
    occluder_mask_u8: Optional[np.ndarray] = None,
    *,
    config: ContentAwareMaskConfig = ContentAwareMaskConfig(),
) -> np.ndarray:
    """
    Grounds a stylized garment (`Cel-Anime`, `8-Bit Pixel Art`, `Claymation`, etc.) into the
    physical 3D lighting of `base_scene_bgr` so it reads as real worn clothing rather than
    a flat pasted overlay:
      1. Transfers low/mid-frequency 3D cloth-fold shading modulation from `base_scene_bgr`
         without destroying crisp anime ink lines or 8-bit pixel block boundaries.
      2. Casts soft directional contact ambient-occlusion shadow onto the garment right beneath
         foreground occluders (e.g. white beard overhanging collar, bionic arm crossing torso).
      3. Preserves interactive colored scene rim-lighting (e.g. electric-cyan glow from a
         nearby holographic wheel illuminating the front chest lapel).
    """
    if not config.preserve_scene_lighting:
        return stylized_bgr.copy()

    h, w = base_scene_bgr.shape[:2]
    sty = cv2.resize(stylized_bgr, (w, h), interpolation=cv2.INTER_AREA) if stylized_bgr.shape[:2] != (h, w) else stylized_bgr.copy()
    mask_b = garment_alpha_u8 > 24
    if not np.any(mask_b):
        return sty

    # 1. Intrinsic 3D Cloth-Fold Shading Ratio from Base Garment Luminance
    base_lab = cv2.cvtColor(base_scene_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_base = base_lab[:, :, 0]
    # Smooth slightly so fine wool noise doesn't pollute crisp cel/pixel art, keeping macro 3D folds!
    L_fold = cv2.GaussianBlur(L_base, (15, 15), 0)
    med_L = max(28.0, float(np.median(L_fold[mask_b])))
    # Normalized shading ratio (<1 in deep folds/under-arm creases, >1 on lit shoulder/chest)
    ratio = np.clip(L_fold / med_L, 0.52, 1.38)
    s_str = max(0.0, min(1.0, float(config.lighting_detail_strength)))
    shading_mult = (1.0 - s_str) + s_str * ratio

    # 2. Foreground Occluder Contact Ambient-Occlusion Shadow (beard/arm casting soft crease shadow onto coat)
    if occluder_mask_u8 is not None and int(occluder_mask_u8.max()) > 0 and config.occluder_ao_strength > 0.0:
        occ = cv2.resize(occluder_mask_u8, (w, h), interpolation=cv2.INTER_NEAREST) if occluder_mask_u8.shape[:2] != (h, w) else occluder_mask_u8
        r_ao = max(3, int(config.occluder_ao_radius_px))
        # Shift occluder slightly down-right (+2px, +4px) matching top-left key light
        M_sh = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 4.0]], dtype=np.float32)
        occ_shift = cv2.warpAffine(occ, M_sh, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ao_blur = cv2.GaussianBlur(occ_shift.astype(np.float32) / 255.0, (r_ao * 2 + 1, r_ao * 2 + 1), 0)
        ao_mult = 1.0 - float(config.occluder_ao_strength) * np.clip(ao_blur, 0.0, 1.0)
        shading_mult = shading_mult * ao_mult

    out_f = sty.astype(np.float32) * shading_mult[:, :, None]

    # 3. Interactive Scene Colored Rim-Light Transfer (e.g. cyan holographic wheel bounce on front chest!)
    if config.rim_tint_strength > 0.0:
        b_ch, g_ch, r_ch = cv2.split(base_scene_bgr.astype(np.float32))
        # Detect strong non-neutral colored light spill (e.g. electric cyan where B & G exceed R significantly)
        cyan_spill = np.clip(np.minimum(b_ch, g_ch) - r_ch - 14.0, 0.0, 130.0)
        cyan_smooth = cv2.GaussianBlur(cyan_spill, (13, 13), 0) * float(config.rim_tint_strength)
        # Add subtle cyan rim-light bounce onto B and G channels of the stylized fabric
        out_f[:, :, 0] += cyan_smooth * 1.05  # B
        out_f[:, :, 1] += cyan_smooth * 0.92  # G
        out_f[:, :, 2] += cyan_smooth * 0.18  # R specular lift

    return np.clip(np.round(out_f), 0, 255).astype(np.uint8)
