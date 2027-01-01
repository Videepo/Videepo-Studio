from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2 as cv
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from . import config, media, restyle_vfx, vfx_tools


def _bt709_to_linear(rgb_u8: np.ndarray) -> np.ndarray:
    x = rgb_u8.astype(np.float32) / 255.0
    return np.where(x < 0.081, x / 4.5, ((x + 0.099) / 1.099) ** (1.0 / 0.45)).astype(np.float32)


def _linear_to_bt709_u8(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0.0, 1.0)
    enc = np.where(c < 0.018, 4.5 * c, 1.099 * (c ** 0.45) - 0.099)
    return np.rint(np.clip(enc, 0.0, 1.0) * 255.0).astype(np.uint8)


def _compute_structure_frame(rgb_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build an illumination-invariant structure image (uint8) + edge-confidence mask (float32 0..1).
    Using CLAHE-normalized luminance blended with Scharr gradient magnitude prevents moving shadows,
    strobe lights, or specular sweeps across untextured CGI metal from creating fake optical flow.
    """
    lab = cv.cvtColor(rgb_u8, cv.COLOR_RGB2LAB)
    l_chan = lab[..., 0]
    clahe = cv.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)

    # Compute local contrast-normalized gradient magnitude
    l_f = l_eq.astype(np.float32)
    gx = cv.Scharr(l_f, cv.CV_32F, 1, 0) * (1.0 / 32.0)
    gy = cv.Scharr(l_f, cv.CV_32F, 0, 1) * (1.0 / 32.0)
    grad = np.sqrt(gx * gx + gy * gy)
    grad_p95 = max(18.0, float(np.percentile(grad, 95)))
    grad_u8 = np.clip((grad / grad_p95) * 220.0, 0.0, 255.0).astype(np.uint8)

    # Blend normalized luminance + structural edges so both silhouettes and internal seams track cleanly
    struct_u8 = cv.addWeighted(l_eq, 0.45, grad_u8, 0.55, 0)

    # Edge/structure confidence mask (1.0 on real structural edges/features, ~0 on flat untextured regions)
    edge_raw = np.clip(grad / max(14.0, grad_p95 * 0.45), 0.0, 1.0)
    # Also suppress regions that are pitch black in raw luminance (noise floor)
    lit_gate = np.clip((l_chan.astype(np.float32) - 8.0) / 18.0, 0.0, 1.0)
    edge_mask = cv.GaussianBlur((edge_raw * lit_gate).astype(np.float32), (0, 0), 3.0)
    edge_mask = np.clip(edge_mask * 1.45, 0.0, 1.0).astype(np.float32)
    return struct_u8, edge_mask


def detect_blackout_frames(frames_rgb: Sequence[np.ndarray]) -> List[bool]:
    """
    Detect strobe blackout / near-empty frames (e.g. flickering emergency lights where only eyes
    remain visible) so they are never selected as FLUX.2 anchors and motion bridges cleanly over them.
    """
    n = len(frames_rgb)
    if n == 0:
        return []
    active_ratios: List[float] = []
    mean_lumas: List[float] = []
    for fr in frames_rgb:
        small = cv.resize(fr, (160, 120), interpolation=cv.INTER_AREA)
        gray = cv.cvtColor(small, cv.COLOR_RGB2GRAY)
        active_ratios.append(float(np.mean(gray > 18)))
        mean_lumas.append(float(np.mean(gray)))

    med_active = max(0.05, float(np.median(active_ratios)))
    med_luma = max(8.0, float(np.median(mean_lumas)))
    flags: List[bool] = []
    for ar, ml in zip(active_ratios, mean_lumas):
        is_dark = (ar < 0.42 * med_active) or (ml < 0.35 * med_luma and ar < 0.65 * med_active)
        flags.append(bool(is_dark))
    # Never mark every single frame as blackout
    if all(flags):
        best_i = int(np.argmax(active_ratios))
        flags[best_i] = False
    return flags


def select_key_state_indices(
    frames_rgb: Sequence[np.ndarray],
    *,
    max_keys: int = 3,
    preferred_offset: int = 0,
    blackout_flags: Optional[Sequence[bool]] = None,
) -> List[int]:
    """
    Phase 3 structure + chroma-state anchor selection:
      - Never picks blackout / dark-strobe frames as FLUX.2 anchors.
      - Always anchors the first and last well-lit frame (typically 0 and N-1).
      - Adds interior anchors whenever genuine structural/pose/camera change OR
        significant VFX/hologram chroma-state shift occurs (e.g. orange molecule ->
        white lightning -> green hologram -> amber/red hologram).
    """
    n = len(frames_rgb)
    if n <= 0:
        return []
    if n == 1:
        return [0]

    bflags = list(blackout_flags) if blackout_flags is not None else detect_blackout_frames(frames_rgb)
    lit_indices = [i for i, dark in enumerate(bflags) if not dark]
    if not lit_indices:
        lit_indices = list(range(n))

    first_lit = lit_indices[0]
    last_lit = lit_indices[-1]
    k_target = max(2, min(int(max_keys), 7, len(lit_indices)))
    if n <= 16:
        k_target = min(k_target, 2)

    chosen: List[int] = [first_lit]
    if last_lit != first_lit:
        chosen.append(last_lit)
    if (
        0 < preferred_offset < n - 1
        and not bflags[int(preferred_offset)]
        and int(preferred_offset) not in chosen
        and len(chosen) < k_target
    ):
        chosen.append(int(preferred_offset))

    if len(chosen) >= k_target:
        return sorted(set(chosen))

    # Build downsampled illumination-invariant edge maps (160x120) AND Lab chroma
    # signatures (32x24 spatial a/b + 16x16 2D chroma histogram) so both structural
    # changes and VFX/hologram color-state transitions trigger dedicated FLUX.2 plates.
    edge_maps: Dict[int, np.ndarray] = {}
    chroma_spatial: Dict[int, np.ndarray] = {}
    chroma_hists: Dict[int, np.ndarray] = {}
    for i in lit_indices:
        small = cv.resize(frames_rgb[i], (160, 120), interpolation=cv.INTER_AREA)
        g = cv.cvtColor(small, cv.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv.Scharr(g, cv.CV_32F, 1, 0)
        gy = cv.Scharr(g, cv.CV_32F, 0, 1)
        mag = np.sqrt(gx * gx + gy * gy)
        norm = max(1e-3, float(np.percentile(mag, 95)))
        edge_maps[i] = np.clip(mag / norm, 0.0, 1.0)

        tiny = cv.resize(small, (32, 24), interpolation=cv.INTER_AREA)
        lab = cv.cvtColor(tiny, cv.COLOR_RGB2LAB).astype(np.float32)
        ab = (lab[..., 1:3] - 128.0) / 128.0
        chroma_spatial[i] = ab
        # 2D histogram on a,b channels weighted by saturation (ignore near-neutral dark pixels)
        sat = np.sqrt(ab[..., 0] ** 2 + ab[..., 1] ** 2)
        w_mask = (sat > 0.08).astype(np.float32)
        hist = cv.calcHist([tiny], [0, 1, 2], None, [6, 6, 6], [0, 256, 0, 256, 0, 256]).flatten()
        hsum = float(hist.sum())
        chroma_hists[i] = (hist / max(hsum, 1e-5)) * (0.35 + 0.65 * float(np.mean(w_mask)))

    min_gap = max(6, n // (k_target + 2))
    # Require meaningful structural OR chroma-state novelty to justify an extra FLUX.2 plate
    novelty_threshold = 0.16

    while len(chosen) < k_target:
        best_idx = -1
        best_score = -1.0
        for i in lit_indices:
            if any(abs(i - c) < min_gap for c in chosen):
                continue
            edge_nov = min(float(np.mean(np.abs(edge_maps[i] - edge_maps[c]))) for c in chosen)
            ch_sp_nov = min(float(np.mean(np.abs(chroma_spatial[i] - chroma_spatial[c]))) for c in chosen)
            ch_hi_nov = min(float(0.5 * np.sum(np.abs(chroma_hists[i] - chroma_hists[c]))) for c in chosen)
            novelty = max(edge_nov, 0.90 * ch_hi_nov + 0.80 * ch_sp_nov)
            if novelty > best_score:
                best_score = novelty
                best_idx = i
        if best_idx >= 0 and best_score >= novelty_threshold:
            chosen.append(best_idx)
        else:
            break

    return sorted(set(chosen))


def detect_vfx_chroma_shift(source_mp4: Path, *, sample_count: int = 10) -> float:
    """
    Fast (<80ms) clip-level chroma/hue transition detector for Auto-Router.
    Returns peak pairwise 3D color-histogram L1 divergence (0.0..1.0) across sampled frames.
    Multi-state VFX / hologram / energy-beam shots typically score >= 0.24; steady shots < 0.15.
    """
    cap = cv.VideoCapture(str(source_mp4))
    if not cap.isOpened():
        return 0.0
    try:
        total = int(cap.get(cv.CAP_PROP_FRAME_COUNT) or 0)
        if total < 8:
            return 0.0
        idxs = sorted(set(int(round(i * (total - 1) / max(1, sample_count - 1))) for i in range(sample_count)))
        hists: List[np.ndarray] = []
        for idx in idxs:
            cap.set(cv.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            small = cv.resize(bgr, (96, 72), interpolation=cv.INTER_AREA)
            hsv = cv.cvtColor(small, cv.COLOR_BGR2HSV)
            # Only measure saturated non-black regions so lighting fades alone don't trigger
            sat_mask = ((hsv[..., 1] > 55) & (hsv[..., 2] > 40)).astype(np.uint8) * 255
            if int(np.count_nonzero(sat_mask)) < 40:
                continue
            h_hist = cv.calcHist([hsv], [0], sat_mask, [18], [0, 180]).flatten().astype(np.float32)
            s = float(h_hist.sum())
            if s > 0:
                hists.append(h_hist / s)
        if len(hists) < 2:
            return 0.0
        peak = 0.0
        for a in range(len(hists)):
            for b in range(a + 1, len(hists)):
                d = 0.5 * float(np.sum(np.abs(hists[a] - hists[b])))
                if d > peak:
                    peak = d
        return round(peak, 4)
    finally:
        cap.release()


def _build_paired_3d_lut(
    source_frames_rgb: Sequence[np.ndarray],
    anchors_lin: Dict[int, np.ndarray],
    *,
    grid_size: int = 33,
    max_samples: int = 42000,
) -> np.ndarray:
    """
    Build a Palette-Snapped Linear-Light 3D Color LUT (grid_size^3 x 3) directly from the
    painted FLUX.2 anchors using a fast cKDTree in sRGB color space (~80ms CPU).
    Unlike naive spatial-pair averaging (which lifts shadows when FLUX.2 shifts edges by a few px),
    palette snapping preserves deep true blacks while mapping every source hue (cyan glass,
    molten orange, green/amber/red hologram, gunmetal) onto real FLUX.2 live-action colors.
    """
    palette_srgb_pts: List[np.ndarray] = []
    palette_lin_pts: List[np.ndarray] = []
    k_list = sorted(anchors_lin.keys())
    per_k = max(2500, max_samples // max(1, len(k_list)))

    for k in k_list:
        a_lin = np.clip(anchors_lin[k], 0.0, 1.0)
        a_srgb = np.where(a_lin < 0.018, 4.5 * a_lin, 1.099 * (a_lin ** 0.45) - 0.099).astype(np.float32)
        s_flat = a_srgb.reshape(-1, 3)
        l_flat = a_lin.reshape(-1, 3)
        step = max(1, len(s_flat) // per_k)
        palette_srgb_pts.append(s_flat[::step])
        palette_lin_pts.append(l_flat[::step])

    pal_srgb = np.concatenate(palette_srgb_pts, axis=0)
    pal_lin = np.concatenate(palette_lin_pts, axis=0)

    # Deduplicate quantized FLUX.2 palette colors so rare emissive hues (orange/green/red)
    # get equal representation alongside abundant dark metal pixels.
    q_key = np.rint(pal_srgb * 63.0).astype(np.int32)
    packed = q_key[:, 0] * 4096 + q_key[:, 1] * 64 + q_key[:, 2]
    uniq_codes, inv = np.unique(packed, return_inverse=True)
    n_u = len(uniq_codes)
    counts = np.bincount(inv).astype(np.float32)[:, None]
    u_srgb = np.zeros((n_u, 3), dtype=np.float32)
    u_lin = np.zeros((n_u, 3), dtype=np.float32)
    for ch in range(3):
        u_srgb[:, ch] = np.bincount(inv, weights=pal_srgb[:, ch])
        u_lin[:, ch] = np.bincount(inv, weights=pal_lin[:, ch])
    u_srgb /= counts
    u_lin /= counts

    g = int(grid_size)
    r, gr, b = np.indices((g, g, g), dtype=np.float32).reshape(3, -1) / float(g - 1)
    query = np.stack([r, gr, b], axis=1)
    # Slight filmic contrast curve on query target so deep CGI blacks stay deep and highlights pop
    query_shaped = np.clip(query, 0.0, 1.0) ** 1.08
    query_lin = np.where(
        query_shaped < 0.081,
        query_shaped / 4.5,
        ((query_shaped + 0.099) / 1.099) ** (1.0 / 0.45),
    ).astype(np.float32)

    k_nn = min(10, n_u)
    tree = cKDTree(u_srgb)
    dist, idx = tree.query(query_shaped, k=k_nn, workers=4)
    if k_nn == 1:
        dist = dist[:, None]
        idx = idx[:, None]
    weights = 1.0 / (dist ** 2 + 0.0003)
    w_sum = np.maximum(weights.sum(axis=1, keepdims=True), 1e-6)
    lut_raw = (u_lin[idx] * weights[:, :, None]).sum(axis=1) / w_sum

    # Preserve exact source linear color if a hue is far outside the FLUX.2 plate gamut
    min_d = dist[:, 0]
    in_gamut = np.clip(1.0 - (min_d - 0.12) / 0.20, 0.30, 1.0)[:, None].astype(np.float32)
    lut = lut_raw * in_gamut + query_lin * (1.0 - in_gamut)
    # Anchor pure black strictly to black (zero shadow lift)
    luma_q = query[:, 0] * 0.2126 + query[:, 1] * 0.7152 + query[:, 2] * 0.0722
    dark_gate = np.clip(luma_q / 0.045, 0.0, 1.0)[:, None].astype(np.float32)
    lut = lut * dark_gate + query_lin * (1.0 - dark_gate)
    return lut.astype(np.float32)


def _apply_3d_lut(rgb_u8: np.ndarray, lut: np.ndarray, grid_size: int = 33) -> np.ndarray:
    """Fast trilinear 3D LUT lookup (RGB uint8 -> linear float32 RGB)."""
    g = int(grid_size)
    q = rgb_u8.astype(np.float32) * (float(g - 1) / 255.0)
    j = np.minimum(q.astype(np.int32), g - 2)
    t = q - j.astype(np.float32)
    g2 = g * g
    pos = j[..., 0] * g2 + j[..., 1] * g + j[..., 2]

    def _mix(a: np.ndarray, b: np.ndarray, ch: int) -> np.ndarray:
        return a + (b - a) * t[..., ch : ch + 1]

    def _slab(p: np.ndarray) -> np.ndarray:
        return _mix(_mix(lut[p], lut[p + 1], 2), _mix(lut[p + g], lut[p + g + 1], 2), 1)

    return _mix(_slab(pos), _slab(pos + g2), 0)


def _extract_log_detail(lin_rgb: np.ndarray) -> np.ndarray:
    """Extract strictly fine high-frequency log-luminance surface micro-grain from a FLUX.2 linear plate."""
    y = (lin_rgb[..., 0] * 0.2126 + lin_rgb[..., 1] * 0.7152 + lin_rgb[..., 2] * 0.0722).astype(np.float32)
    z = np.log(np.maximum(y, 0.0) * 255.0 + 9.0)
    # Fine micro-grain only (sigma=2.2) so warped detail never stamps double silhouettes
    d = (z - cv.GaussianBlur(z, (0, 0), 2.2)) * 0.55
    return np.clip(d, -0.45, 0.45).astype(np.float32)


def _reconstruct_lut_detail_frame(
    src_rgb_u8: np.ndarray,
    lut: np.ndarray,
    warped_detail: np.ndarray,
    *,
    grid_size: int = 33,
) -> np.ndarray:
    """
    Astra-inspired linear-light LUT + fine warped FLUX.2 micro-grain + source bevel/rim-specular/bloom
    reconstruction for pixels where optical flow breaks or new VFX/hologram states emerge.
    """
    base = _apply_3d_lut(src_rgb_u8, lut, grid_size=grid_size)
    gray = cv.cvtColor(src_rgb_u8, cv.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    broad = cv.GaussianBlur(gray, (0, 0), 3.5)
    bevel = cv.GaussianBlur(gray, (0, 0), 1.0) - broad
    normal_y = cv.Sobel(cv.GaussianBlur(gray, (0, 0), 1.2), cv.CV_32F, 0, 1)
    rim = np.clip(-normal_y * 1.5, 0.0, 1.0)

    max_c = np.max(src_rgb_u8.astype(np.float32) / 255.0, axis=2)
    glow = np.clip((max_c - 0.54) * 2.9, 0.0, 1.0)
    spec = (rim ** 2) * (0.30 + 0.55 * glow)

    light = np.exp(np.clip(warped_detail * 0.65 + bevel * 2.1, -1.5, 1.4))
    lit = base * light[..., None]
    lit = lit + spec[..., None] * (base + 0.04) * 1.45

    # Optical bloom on emissive/hologram highlights
    emission = lit * glow[..., None]
    h, w = lit.shape[:2]
    small_em = cv.resize(emission, (max(16, w // 4), max(16, h // 4)), interpolation=cv.INTER_AREA)
    bloom = cv.GaussianBlur(emission, (0, 0), 3.0) * 0.16 + cv.resize(
        cv.GaussianBlur(small_em, (0, 0), 5.0), (w, h), interpolation=cv.INTER_LINEAR
    ) * 0.28
    lit = lit + bloom

    # Filmic highlight shoulder
    peak = lit.max(axis=2)
    shoulder = 0.78 + 0.22 * np.tanh(np.maximum(peak - 0.78, 0.0) / 0.22)
    lit = lit * np.where(peak > 0.78, shoulder / np.maximum(peak, 1e-5), 1.0)[..., None]
    return np.maximum(lit, 0.0).astype(np.float32)


def _estimate_regularized_pair_flow(
    struct_a: np.ndarray,
    struct_b: np.ndarray,
    edge_mask_a: np.ndarray,
    edge_mask_b: np.ndarray,
    dis: Any,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Phase 2 Hybrid Piecewise-Rigid + Regularized TPS/Structure Flow between two lit frames `a` and `b`.
    Returns:
      - `f_ab`: flow (h, w, 2) mapping pixels in `a` -> `b` (i.e. `a(x,y) ~ b(x+dx, y+dy)`)
      - `f_ba`: flow (h, w, 2) mapping pixels in `b` -> `a`
      - `fb_err`: forward-backward consistency error map (h, w) in `b` coordinates

    Eliminates liquid-melt distortion by:
      1. Tracking multi-scale LK structural corners bidirectionally on illumination-invariant frames.
      2. Fitting a robust RANSAC similarity/affine base transform (`M_global`) for camera/rigid motion.
      3. Fitting a smooth regularized Thin-Plate Spline (`RBFInterpolator`) to non-rigid residual corner
         motion + strongly edge-masked, Jacobian-guarded residual DIS flow (zero flow in flat dark metal!).
    """
    h, w = struct_a.shape[:2]

    def _pair_one_dir(s0: np.ndarray, s1: np.ndarray, em0: np.ndarray) -> np.ndarray:
        # 1) Spatially distributed strong structural corners across 6x5 grid cells
        pts_list: List[np.ndarray] = []
        cell_h, cell_w = max(16, h // 5), max(16, w // 6)
        for gy_i in range(5):
            y0, y1 = gy_i * cell_h, h if gy_i == 4 else (gy_i + 1) * cell_h
            for gx_i in range(6):
                x0, x1 = gx_i * cell_w, w if gx_i == 5 else (gx_i + 1) * cell_w
                patch = s0[y0:y1, x0:x1]
                pmask = (em0[y0:y1, x0:x1] > 0.18).astype(np.uint8) * 255
                if int(np.count_nonzero(pmask)) < 24:
                    continue
                corners = cv.goodFeaturesToTrack(
                    patch,
                    maxCorners=10,
                    qualityLevel=0.04,
                    minDistance=max(8, min(cell_h, cell_w) // 5),
                    mask=pmask,
                    blockSize=5,
                )
                if corners is not None and len(corners) > 0:
                    c_xy = corners.reshape(-1, 2)
                    c_xy[:, 0] += float(x0)
                    c_xy[:, 1] += float(y0)
                    pts_list.append(c_xy)

        inlier_src = np.empty((0, 2), dtype=np.float32)
        inlier_dst = np.empty((0, 2), dtype=np.float32)
        if pts_list:
            p0 = np.vstack(pts_list).astype(np.float32).reshape(-1, 1, 2)
            lk_params = dict(
                winSize=(21, 21),
                maxLevel=4,
                criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 30, 0.01),
            )
            p1, st1, _ = cv.calcOpticalFlowPyrLK(s0, s1, p0, None, **lk_params)
            if p1 is not None and st1 is not None:
                p0_back, st2, _ = cv.calcOpticalFlowPyrLK(s1, s0, p1, None, **lk_params)
                if p0_back is not None and st2 is not None:
                    fb = np.linalg.norm(p0.reshape(-1, 2) - p0_back.reshape(-1, 2), axis=1)
                    good = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < 1.35)
                    # Also discard tracks jumping unreasonably far (> 18% of frame diagonal per step)
                    max_step = 0.18 * float(np.hypot(w, h))
                    disp = np.linalg.norm(p1.reshape(-1, 2) - p0.reshape(-1, 2), axis=1)
                    good &= disp < max_step
                    if int(np.count_nonzero(good)) >= 4:
                        inlier_src = p0.reshape(-1, 2)[good]
                        inlier_dst = p1.reshape(-1, 2)[good]

        # 2) Fit robust global similarity/affine base transform
        base_dx = np.zeros((h, w), dtype=np.float32)
        base_dy = np.zeros((h, w), dtype=np.float32)
        M_aff = None
        if len(inlier_src) >= 6:
            M_aff, inl_mask = cv.estimateAffinePartial2D(
                inlier_src,
                inlier_dst,
                method=cv.RANSAC,
                ransacReprojThreshold=2.5,
                maxIters=2000,
                confidence=0.995,
            )
            if M_aff is not None:
                # Guard against degenerate scale/rotation from noisy tracks
                scale = float(np.hypot(M_aff[0, 0], M_aff[0, 1]))
                if 0.85 <= scale <= 1.18:
                    wx = M_aff[0, 0] * grid_x + M_aff[0, 1] * grid_y + M_aff[0, 2]
                    wy = M_aff[1, 0] * grid_x + M_aff[1, 1] * grid_y + M_aff[1, 2]
                    base_dx = (wx - grid_x).astype(np.float32)
                    base_dy = (wy - grid_y).astype(np.float32)
                else:
                    M_aff = None

        # 3) Measure true non-rigid residual on verified LK tracks
        res_dx = np.zeros((h, w), dtype=np.float32)
        res_dy = np.zeros((h, w), dtype=np.float32)
        p90_res = 0.0

        if len(inlier_src) >= 8:
            if M_aff is not None:
                pred_x = M_aff[0, 0] * inlier_src[:, 0] + M_aff[0, 1] * inlier_src[:, 1] + M_aff[0, 2]
                pred_y = M_aff[1, 0] * inlier_src[:, 0] + M_aff[1, 1] * inlier_src[:, 1] + M_aff[1, 2]
                trk_res = np.stack([inlier_dst[:, 0] - pred_x, inlier_dst[:, 1] - pred_y], axis=1)
            else:
                trk_res = inlier_dst - inlier_src

            res_mag = np.linalg.norm(trk_res, axis=1)
            # Filter statistical outliers before TPS fitting
            med_r = float(np.median(res_mag))
            mad_r = max(0.8, float(np.median(np.abs(res_mag - med_r))))
            keep = res_mag <= med_r + 3.5 * mad_r
            if int(np.count_nonzero(keep)) >= 6:
                pts_k = inlier_src[keep]
                val_k = trk_res[keep]
                p90_res = float(np.percentile(np.linalg.norm(val_k, axis=1), 90))
                if p90_res > 0.35:
                    # Fit smooth regularized Thin-Plate Spline on a coarse 1/4 grid for speed + smoothness
                    cw, ch = max(24, w // 4), max(18, h // 4)
                    cg_y, cg_x = np.mgrid[0:ch, 0:cw].astype(np.float32)
                    cg_x = cg_x * (float(w - 1) / max(1, cw - 1))
                    cg_y = cg_y * (float(h - 1) / max(1, ch - 1))
                    # Normalize coordinates to [0, 1] so smoothing parameter is resolution-independent
                    pts_norm = np.stack([pts_k[:, 0] / max(1.0, float(w)), pts_k[:, 1] / max(1.0, float(h))], axis=1)
                    q_norm = np.stack(
                        [cg_x.ravel() / max(1.0, float(w)), cg_y.ravel() / max(1.0, float(h))],
                        axis=1,
                    )
                    # Higher smoothing on near-rigid shots prevents any local wiggle
                    smooth_val = 0.08 if p90_res < 2.2 else 0.025
                    try:
                        rbf = RBFInterpolator(
                            pts_norm,
                            val_k,
                            kernel="thin_plate_spline",
                            smoothing=smooth_val,
                            degree=1,
                        )
                        pred_coarse = rbf(q_norm).reshape(ch, cw, 2).astype(np.float32)
                        tps_full = cv.resize(pred_coarse, (w, h), interpolation=cv.INTER_CUBIC)
                        res_dx = tps_full[..., 0]
                        res_dy = tps_full[..., 1]
                    except Exception:
                        pass

        # 4) Structure-masked, Jacobian-guarded dense DIS residual ONLY when real non-rigid motion exists
        #    (or sparse LK points were too few to fit M_aff cleanly).
        if p90_res >= 1.5 or M_aff is None:
            # Warp s1 back by base + TPS so DIS only solves small remaining edge-aligned displacements
            map_x = (grid_x + base_dx + res_dx).astype(np.float32)
            map_y = (grid_y + base_dy + res_dy).astype(np.float32)
            s1_aligned = cv.remap(s1, map_x, map_y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            dis_res = dis.calc(s0, s1_aligned, None)  # (h, w, 2)

            # Suppress dense residual in flat untextured / dark regions where brightness-constancy lies!
            gate = (em0 ** 1.25)[..., None]
            # Limit dense residual magnitude so it refines edges without ever melting surfaces
            max_dis = 14.0 if M_aff is None else min(10.0, max(3.5, p90_res * 1.4))
            d_mag = np.sqrt(dis_res[..., 0] ** 2 + dis_res[..., 1] ** 2)
            scale_clamp = np.where(d_mag > max_dis, max_dis / np.maximum(d_mag, 1e-5), 1.0)[..., None]
            dis_clean = dis_res * scale_clamp * gate

            # Wide spatial smoothing keeps metallic plates and facial regions piecewise-rigid
            sig_sp = max(7.0, min(h, w) * 0.016)
            dis_dx = cv.GaussianBlur(dis_clean[..., 0].astype(np.float32), (0, 0), sig_sp)
            dis_dy = cv.GaussianBlur(dis_clean[..., 1].astype(np.float32), (0, 0), sig_sp)

            # Hard Jacobian determinant guard: mathematically prevents folding / liquid swirling!
            du_dx = cv.Sobel(res_dx + dis_dx, cv.CV_32F, 1, 0, ksize=3) * 0.125
            du_dy = cv.Sobel(res_dx + dis_dx, cv.CV_32F, 0, 1, ksize=3) * 0.125
            dv_dx = cv.Sobel(res_dy + dis_dy, cv.CV_32F, 1, 0, ksize=3) * 0.125
            dv_dy = cv.Sobel(res_dy + dis_dy, cv.CV_32F, 0, 1, ksize=3) * 0.125
            det_j = (1.0 + du_dx) * (1.0 + dv_dy) - du_dy * dv_dx
            shear = np.abs(du_dy) + np.abs(dv_dx)
            ok_j = np.clip(1.0 - np.abs(det_j - 1.0) * 2.2, 0.0, 1.0) * np.clip(1.0 - shear * 2.0, 0.0, 1.0)
            ok_j = cv.GaussianBlur(ok_j.astype(np.float32), (0, 0), 4.0)

            res_dx = res_dx + dis_dx * ok_j
            res_dy = res_dy + dis_dy * ok_j

        # Final mild Gaussian polish on total residual (preserving rigid base exactly)
        res_dx = cv.GaussianBlur(res_dx, (0, 0), 3.0)
        res_dy = cv.GaussianBlur(res_dy, (0, 0), 3.0)
        return np.stack([base_dx + res_dx, base_dy + res_dy], axis=-1).astype(np.float32)

    f_ab = _pair_one_dir(struct_a, struct_b, edge_mask_a)
    f_ba = _pair_one_dir(struct_b, struct_a, edge_mask_b)

    # Forward-backward consistency in `b` coordinates
    back_x = grid_x + f_ba[..., 0]
    back_y = grid_y + f_ba[..., 1]
    fab_at_back = cv.remap(f_ab, back_x, back_y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    err_vec = f_ba + fab_at_back
    fb_err = np.sqrt(err_vec[..., 0] ** 2 + err_vec[..., 1] ** 2).astype(np.float32)
    return f_ab, f_ba, fb_err


def compute_bidirectional_flows(
    frames_rgb: Sequence[np.ndarray],
    *,
    blackout_flags: Optional[Sequence[bool]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """
    Phase 2 Illumination-Invariant Hybrid Motion Estimator:
      - Computes illumination-invariant CLAHE + Scharr gradient structure representations.
      - Bridges cleanly across strobe blackout frames instead of exploding flow on dark frames.
      - Uses RANSAC rigid base + regularized Thin-Plate Spline + edge-masked Jacobian-guarded residual.
    Returns `(fwd_flows, bwd_flows, fb_errors)` of length `N - 1`.
    """
    n = len(frames_rgb)
    if n < 2:
        return [], [], []

    bflags = list(blackout_flags) if blackout_flags is not None else detect_blackout_frames(frames_rgb)
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    h, w = frames_rgb[0].shape[:2]
    grid_y, grid_x = np.mgrid[0:h, 0:w].astype(np.float32)

    structs: List[np.ndarray] = []
    edge_masks: List[np.ndarray] = []
    for fr in frames_rgb:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Local Flow-VFX canceled during structure preprocessing.")
        st, em = _compute_structure_frame(fr)
        structs.append(st)
        edge_masks.append(em)

    fwd_flows: List[Optional[np.ndarray]] = [None] * (n - 1)
    bwd_flows: List[Optional[np.ndarray]] = [None] * (n - 1)
    fb_errors: List[Optional[np.ndarray]] = [None] * (n - 1)

    lit_indices = [i for i, dark in enumerate(bflags) if not dark]
    if len(lit_indices) < 2:
        lit_indices = list(range(n))

    # Compute pair flows between consecutive LIT frames; subdivide smoothly across any skipped blackout gap
    for idx in range(len(lit_indices) - 1):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Local Flow-VFX canceled during hybrid motion estimation.")
        t0, t1 = lit_indices[idx], lit_indices[idx + 1]
        f01, f10, err = _estimate_regularized_pair_flow(
            structs[t0],
            structs[t1],
            edge_masks[t0],
            edge_masks[t1],
            dis,
            grid_x,
            grid_y,
        )
        gap = t1 - t0
        if gap == 1:
            fwd_flows[t0] = f01
            bwd_flows[t0] = f10
            fb_errors[t0] = err
        else:
            step_f = f01 / float(gap)
            step_b = f10 / float(gap)
            step_e = err / float(gap)
            for s in range(t0, t1):
                fwd_flows[s] = step_f.copy()
                bwd_flows[s] = step_b.copy()
                fb_errors[s] = step_e.copy()

    # Handle leading/trailing blackout frames (if any) with zero motion
    zero_f = np.zeros((h, w, 2), dtype=np.float32)
    zero_e = np.zeros((h, w), dtype=np.float32)
    return (
        [f if f is not None else zero_f.copy() for f in fwd_flows],
        [f if f is not None else zero_f.copy() for f in bwd_flows],
        [e if e is not None else zero_e.copy() for e in fb_errors],
    )


def _compose_sampling_map(
    prev_map_x: np.ndarray,
    prev_map_y: np.ndarray,
    step_flow: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compose incremental sampling map so every output frame samples the original crisp anchor
    image ONCE (zero generational resampling blur!).
    Composing via displacement fields (`prev_map - grid`) preserves smooth linear extrapolation
    beyond frame borders so `BORDER_REFLECT_101` reflects real texture instead of barcode streaks.
    Returns (new_map_x, new_map_y, in_bounds_mask_float).
    """
    h, w = grid_x.shape
    sx = grid_x + step_flow[..., 0]
    sy = grid_y + step_flow[..., 1]
    prev_dx = prev_map_x - grid_x
    prev_dy = prev_map_y - grid_y
    new_x = sx + cv.remap(prev_dx, sx, sy, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    new_y = sy + cv.remap(prev_dy, sx, sy, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    in_bounds = (
        (sx >= 0.0) & (sx <= w - 1.0) & (sy >= 0.0) & (sy <= h - 1.0)
        & (new_x >= 0.0) & (new_x <= w - 1.0) & (new_y >= 0.0) & (new_y <= h - 1.0)
    ).astype(np.float32)
    return new_x, new_y, in_bounds


def apply_intrinsic_source_relighting(
    blended_lin: np.ndarray,
    cur_src_lin: np.ndarray,
    exp_src_lin: np.ndarray,
    *,
    is_blackout_frame: bool = False,
    relight_strength: float = 0.92,
    flash_transfer_strength: float = 0.72,
) -> np.ndarray:
    """
    Phase 2 Intrinsic Relighting in linear light:
      - Transfers exact source shadow sweeps, flickering strobe blackouts, and lighting shifts
        onto the FLUX.2-painted surface while preserving emissive regions (like glowing eyes)
        and keeping pixels 100% untouched whenever source illumination matches the anchor.
      - Uses edge-preserving luminance ratio so bright eyes do not halo onto blacked-out metal,
        and dilates expected luminance before flash detection so 2px edge motion never draws outlines.
    """
    if relight_strength <= 0.0 and flash_transfer_strength <= 0.0:
        return blended_lin

    luma_w = np.float32([0.2126, 0.7152, 0.0722])
    cur_y = cur_src_lin @ luma_w
    exp_y = exp_src_lin @ luma_w

    out = blended_lin.copy()

    if relight_strength > 0.0:
        # Tight Gaussian (sigma=1.8px) removes source compression noise without haloing across sharp
        # shadow or emissive-eye boundaries.
        cur_ys = cv.GaussianBlur(cur_y.astype(np.float32), (0, 0), 1.8)
        exp_ys = cv.GaussianBlur(exp_y.astype(np.float32), (0, 0), 1.8)

        # Relative illumination ratio: 1.0 when lighting is unchanged; approaches 0.0 on shadows/strobes.
        raw_ratio = (cur_ys + 0.002) / (exp_ys + 0.002)
        # Engage ratio anywhere either source or expected source has light above noise floor
        lit_conf = np.clip((np.maximum(cur_ys, exp_ys) - 0.006) / 0.025, 0.0, 1.0)
        clamped_ratio = np.clip(raw_ratio, 0.0, 1.50)

        # Deadband around 1.0 (+-6%) so minor source compression noise leaves FLUX.2 100% untouched
        dev = clamped_ratio - 1.0
        dead_dev = np.where(np.abs(dev) < 0.06, 0.0, dev - np.sign(dev) * 0.06)
        eff_ratio = 1.0 + dead_dev * float(relight_strength) * lit_conf

        # When source drops to genuine pitch-black shadow/strobe (cur_ys < 0.012), allow darkening
        # all the way to 0.0 (no residual ghost glow) while leaving glowing emissives (cur_ys > 0.04) untouched!
        if is_blackout_frame:
            dark_gate = np.clip(cur_ys / 0.030, 0.0, 1.0)
            eff_ratio = np.minimum(eff_ratio, dark_gate)
        else:
            # Even on partial shadow sweeps, let truly blacked-out pixels (where exp_ys was lit) go dark
            shadow_drop = np.clip(cur_ys / np.maximum(exp_ys, 0.025), 0.0, 1.0)
            deep_shadow_mask = np.clip((exp_ys - cur_ys - 0.03) / 0.06, 0.0, 1.0) * np.clip((0.025 - cur_ys) / 0.025, 0.0, 1.0)
            eff_ratio = eff_ratio * (1.0 - deep_shadow_mask) + shadow_drop * deep_shadow_mask

        eff_ratio = np.clip(eff_ratio, 0.0, 1.55)
        out = out * eff_ratio[..., None]

    # Additive transient bright flashes / lasers / explosions above anchor lighting.
    # Dilate expected_src luminance slightly (7x7) so 2-3px moving bright edges (e.g. eye rim)
    # do NOT trigger false neon outlines, while real flashes/lasers still transfer cleanly.
    if flash_transfer_strength > 0.0:
        dil_k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
        exp_y_dil = cv.dilate(exp_y.astype(np.float32), dil_k)
        pos_delta = np.clip((cur_y - exp_y_dil - 0.16) * 2.3, 0.0, 1.0)
        if float(pos_delta.max()) > 0.02:
            pos_mask = cv.GaussianBlur(pos_delta, (0, 0), 1.8)[..., None] * float(flash_transfer_strength)
            flash_rgb = np.maximum(0.0, cur_src_lin - exp_src_lin)
            out = out + pos_mask * flash_rgb

    # Soft filmic highlight shoulder at 0.85
    peak = out.max(axis=2)
    shoulder = 0.85 + 0.15 * np.tanh((peak - 0.85) / 0.15)
    out = out * np.where(peak > 0.85, shoulder / np.maximum(peak, 1e-5), 1.0)[..., None]
    return out


def propagate_anchors_bidirectional(
    source_frames_rgb: Sequence[np.ndarray],
    anchors_rgb: Dict[int, np.ndarray],
    fwd_flows: Sequence[np.ndarray],
    bwd_flows: Sequence[np.ndarray],
    fb_errors: Sequence[np.ndarray],
    *,
    blackout_flags: Optional[Sequence[bool]] = None,
    relight_strength: float = 0.92,
    flash_transfer_strength: float = 0.72,
    use_lut_detail_fallback: bool = True,
    cancel_event: Optional[threading.Event] = None,
) -> List[np.ndarray]:
    """
    Propagate FLUX.2-painted anchor frames across every video frame using single-sample
    composed hybrid motion maps + occlusion-weighted linear-light blending + intrinsic
    source relighting + Phase 3 Linear-Light 3D Color LUT & micro-detail fallback
    whenever optical flow breaks or new VFX/hologram color states appear mid-shot.
    """
    n = len(source_frames_rgb)
    if n == 0:
        return []
    anchor_idxs = sorted(anchors_rgb.keys())
    if not anchor_idxs:
        raise ValueError("At least one painted anchor frame is required.")

    bflags = list(blackout_flags) if blackout_flags is not None else [False] * n
    h, w = source_frames_rgb[0].shape[:2]
    grid_y, grid_x = np.mgrid[0:h, 0:w].astype(np.float32)

    anchors_lin: Dict[int, np.ndarray] = {}
    for k, im in anchors_rgb.items():
        if im.shape[:2] != (h, w):
            im = cv.resize(im, (w, h), interpolation=cv.INTER_LANCZOS4)
        anchors_lin[k] = _bt709_to_linear(im)

    src_lin = [_bt709_to_linear(fr) for fr in source_frames_rgb]
    paired_lut = _build_paired_3d_lut(source_frames_rgb, anchors_lin) if use_lut_detail_fallback else None
    anchor_details = (
        {k: _extract_log_detail(anchors_lin[k]) for k in anchor_idxs}
        if use_lut_detail_fallback
        else {}
    )
    static_cam = _is_static_locked_camera(fwd_flows)
    base_k = anchor_idxs[0]
    base_anc_lin = anchors_lin[base_k]
    base_src_lin = src_lin[base_k]
    out_frames: List[Optional[np.ndarray]] = [None] * n

    # Place exact anchors directly
    for k in anchor_idxs:
        out_frames[k] = _linear_to_bt709_u8(anchors_lin[k])

    # Handle single-anchor edge case (e.g. 1-frame clip or single lit frame)
    if len(anchor_idxs) == 1:
        k0 = anchor_idxs[0]
        return [
            _linear_to_bt709_u8(
                apply_intrinsic_source_relighting(
                    anchors_lin[k0],
                    src_lin[t],
                    src_lin[k0],
                    is_blackout_frame=bool(bflags[t]),
                    relight_strength=relight_strength,
                    flash_transfer_strength=flash_transfer_strength,
                )
            )
            for t in range(n)
        ]

    sigma_err = max(2.0, min(w, h) * 0.0035)

    # Handle any frames BEFORE the first lit anchor (backward propagation from anchor_idxs[0])
    first_k = anchor_idxs[0]
    if first_k > 0:
        mx, my = grid_x.copy(), grid_y.copy()
        for t in range(first_k - 1, -1, -1):
            mx, my, _ = _compose_sampling_map(mx, my, fwd_flows[t], grid_x, grid_y)
            warp_a = cv.remap(anchors_lin[first_k], mx, my, cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT_101)
            wsrc_a = cv.remap(src_lin[first_k], mx, my, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)
            relit = apply_intrinsic_source_relighting(
                warp_a,
                src_lin[t],
                wsrc_a,
                is_blackout_frame=bool(bflags[t]),
                relight_strength=relight_strength,
                flash_transfer_strength=flash_transfer_strength,
            )
            out_frames[t] = _linear_to_bt709_u8(relit)

    # Handle any frames AFTER the last lit anchor (forward propagation from anchor_idxs[-1])
    last_k = anchor_idxs[-1]
    if last_k < n - 1:
        mx, my = grid_x.copy(), grid_y.copy()
        for t in range(last_k + 1, n):
            mx, my, _ = _compose_sampling_map(mx, my, bwd_flows[t - 1], grid_x, grid_y)
            warp_b = cv.remap(anchors_lin[last_k], mx, my, cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT_101)
            wsrc_b = cv.remap(src_lin[last_k], mx, my, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)
            relit = apply_intrinsic_source_relighting(
                warp_b,
                src_lin[t],
                wsrc_b,
                is_blackout_frame=bool(bflags[t]),
                relight_strength=relight_strength,
                flash_transfer_strength=flash_transfer_strength,
            )
            out_frames[t] = _linear_to_bt709_u8(relit)

    # Propagate across each interior span [ka, kb]
    for s_idx in range(len(anchor_idxs) - 1):
        ka, kb = anchor_idxs[s_idx], anchor_idxs[s_idx + 1]
        span = kb - ka
        if span <= 1:
            continue

        # 1) Forward composed maps from ka -> t (using backward flow bwd[t-1] which maps t -> t-1)
        fwd_maps: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        mx, my = grid_x.copy(), grid_y.copy()
        conf = np.ones((h, w), dtype=np.float32)
        for t in range(ka + 1, kb):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Local Flow-VFX canceled during forward propagation.")
            mx, my, inb = _compose_sampling_map(mx, my, bwd_flows[t - 1], grid_x, grid_y)
            step_c = np.exp(-((fb_errors[t - 1] / sigma_err) ** 2)).astype(np.float32)
            sx = grid_x + bwd_flows[t - 1][..., 0]
            sy = grid_y + bwd_flows[t - 1][..., 1]
            prev_c = cv.remap(conf, sx, sy, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=0.0)
            conf = prev_c * (0.45 + 0.55 * step_c) * inb
            fwd_maps[t] = (mx.copy(), my.copy(), conf.copy())

        # 2) Backward composed maps from kb -> t (using forward flow fwd[t] which maps t -> t+1)
        bwd_maps: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        mx, my = grid_x.copy(), grid_y.copy()
        conf = np.ones((h, w), dtype=np.float32)
        for t in range(kb - 1, ka, -1):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Local Flow-VFX canceled during backward propagation.")
            mx, my, inb = _compose_sampling_map(mx, my, fwd_flows[t], grid_x, grid_y)
            sx = grid_x + fwd_flows[t][..., 0]
            sy = grid_y + fwd_flows[t][..., 1]
            err_t = cv.remap(fb_errors[t], sx, sy, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            step_c = np.exp(-((err_t / sigma_err) ** 2)).astype(np.float32)
            prev_c = cv.remap(conf, sx, sy, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=0.0)
            conf = prev_c * (0.45 + 0.55 * step_c) * inb
            bwd_maps[t] = (mx.copy(), my.copy(), conf.copy())

        # 3) Linear-light occlusion-weighted blend + intrinsic source relighting
        anc_a = anchors_lin[ka]
        anc_b = anchors_lin[kb]
        src_a = src_lin[ka]
        src_b = src_lin[kb]

        for t in range(ka + 1, kb):
            alpha_t = float(t - ka) / float(span)
            fx, fy, fc = fwd_maps[t]
            bx, by, bc = bwd_maps[t]

            warp_a = cv.remap(anc_a, fx, fy, cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT_101)
            warp_b = cv.remap(anc_b, bx, by, cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT_101)

            wsrc_a = cv.remap(src_a, fx, fy, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)
            wsrc_b = cv.remap(src_b, bx, by, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)

            # Phase 4 Jacobian fold-rejection: suppress stretched/folded warps
            vf = _jacobian_valid_mask(fx, fy, w, h)
            vb = _jacobian_valid_mask(bx, by, w, h)
            fc_v = fc * vf.astype(np.float32)
            bc_v = bc * vb.astype(np.float32)

            # Source-appearance agreement weighting: suppress cross-anchor ghosting when a
            # flashing monitor/HUD/radar ring or VFX state exists in one anchor but NOT in src_lin[t]
            err_a = np.mean(np.abs(src_lin[t] - wsrc_a), axis=2)
            err_b = np.mean(np.abs(src_lin[t] - wsrc_b), axis=2)
            sa = np.exp(-((err_a / 0.065) ** 2)).astype(np.float32)
            sb = np.exp(-((err_b / 0.065) ** 2)).astype(np.float32)

            wa = (1.0 - alpha_t) * (fc_v + 0.02) * (sa + 0.01)
            wb = alpha_t * (bc_v + 0.02) * (sb + 0.01)
            wsum = np.maximum(wa + wb, 1e-5)
            wa_n = (wa / wsum)[..., None]
            wb_n = (wb / wsum)[..., None]

            blended = wa_n * warp_a + wb_n * warp_b
            expected_src = wa_n * wsrc_a + wb_n * wsrc_b

            # Phase 4 Nearest-Valid Inpainting for tiny disoccluded seams where both warps folded
            bad = (~(vf | vb)).astype(np.uint8)
            if bad.any() and not bad.all():
                _, labels = cv.distanceTransformWithLabels(bad, cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL)
                valid_rgb = blended[bad == 0]
                if len(valid_rgb) > 0:
                    idx_map = np.clip(labels[bad > 0] - 1, 0, len(valid_rgb) - 1)
                    blended[bad > 0] = valid_rgb[idx_map]

            relit = apply_intrinsic_source_relighting(
                blended,
                src_lin[t],
                expected_src,
                is_blackout_frame=bool(bflags[t]),
                relight_strength=relight_strength,
                flash_transfer_strength=flash_transfer_strength,
            )

            if paired_lut is not None and not bflags[t]:
                flow_trust = np.clip(np.maximum(fc_v, bc_v), 0.0, 1.0)
                color_err = np.mean(np.abs(src_lin[t] - expected_src), axis=2)
                color_trust = np.exp(-((color_err / 0.055) ** 2)).astype(np.float32)
                warp_trust = cv.GaussianBlur((flow_trust * color_trust).astype(np.float32), (0, 0), 1.5)
                if float(np.min(warp_trust)) < 0.92:
                    det_a = cv.remap(anchor_details[ka], fx, fy, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)
                    det_b = cv.remap(anchor_details[kb], bx, by, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)
                    w_det = wa_n[..., 0] * det_a + wb_n[..., 0] * det_b
                    lut_lin = _reconstruct_lut_detail_frame(source_frames_rgb[t], paired_lut, w_det)
                    wt = warp_trust[..., None]
                    relit = wt * relit + (1.0 - wt) * lut_lin

            relit = _apply_v4_cinema_finish(relit, source_frames_rgb[t], is_blackout_frame=bool(bflags[t]))

            # Phase 4 Static-Camera Base Lock: on locked-off tripod shots, keep unchanged
            # background pixels locked to Anchor 0 so terrain/scenery never shifts material style!
            if static_cam and not bflags[t]:
                src_diff = np.max(np.abs(src_lin[t] - base_src_lin), axis=2)
                chg_mask = cv.GaussianBlur(np.clip((src_diff - 0.025) / 0.055, 0.0, 1.0), (0, 0), 2.0)[..., None]
                relit = base_anc_lin * (1.0 - chg_mask) + relit * chg_mask

            out_frames[t] = _linear_to_bt709_u8(relit)

    return [fr if fr is not None else source_frames_rgb[idx] for idx, fr in enumerate(out_frames)]


def _jacobian_valid_mask(mx: np.ndarray, my: np.ndarray, w: int, h: int) -> np.ndarray:
    """Reject folded, collapsed, or wildly stretched optical-flow warps via Jacobian determinant."""
    dx_x = cv.Sobel(mx, cv.CV_32F, 1, 0, ksize=3, scale=0.125)
    dy_y = cv.Sobel(my, cv.CV_32F, 0, 1, ksize=3, scale=0.125)
    dx_y = cv.Sobel(mx, cv.CV_32F, 0, 1, ksize=3, scale=0.125)
    dy_x = cv.Sobel(my, cv.CV_32F, 1, 0, ksize=3, scale=0.125)
    det = dx_x * dy_y - dy_x * dx_y
    return (det > 0.12) & (det < 6.0) & (mx >= 0.0) & (mx < float(w)) & (my >= 0.0) & (my < float(h))


def _apply_v4_cinema_finish(
    lin_rgb: np.ndarray,
    src_rgb_u8: np.ndarray,
    *,
    is_blackout_frame: bool = False,
) -> np.ndarray:
    """
    Phase 4 Astra-inspired linear-light finish:
      1. Near-black source holdout: keeps dark foreground pillars & deep shadows true black
         so bright hologram/energy glow never spills across black silhouettes.
      2. Emissive chroma matte recovery: preserves tiny crisp glowing red optics/reticles,
         cyan hologram rings, and amber highlights cleanly.
      3. Subtle filmic optical bloom + soft highlight shoulder.
    """
    out = np.maximum(lin_rgb, 0.0).astype(np.float32)
    sf = src_rgb_u8.astype(np.float32)
    R, G, B = sf[..., 0], sf[..., 1], sf[..., 2]
    M = np.maximum(np.maximum(R, G), B)

    # 1) Near-black foreground holdout (protects black pillars/occluders from cyan/bright spill)
    if not is_blackout_frame:
        dark_hold = 0.06 + 0.94 * cv.GaussianBlur(np.clip((M - 2.0) / 14.0, 0.0, 1.0), (0, 0), 1.2)
        out = out * dark_hold[..., None]

    # 2) Subtle emissive chroma recovery for sharp small glowing optics / arcs / indicators
    y_max = np.max(out, axis=2)
    hot = cv.GaussianBlur(np.clip((M - 75.0) / 130.0, 0.0, 1.0), (0, 0), 1.4)
    red_em = cv.GaussianBlur(
        np.clip((R - G - 68.0) / 55.0, 0.0, 1.0) * np.clip((R - B - 55.0) / 60.0, 0.0, 1.0),
        (0, 0),
        0.85,
    )
    if float(red_em.max()) > 0.08:
        red_col = np.array([1.0, 0.07, 0.015], dtype=np.float32)
        rm = (red_em * (0.45 + 0.35 * y_max))[..., None]
        out = out * (1.0 - 0.55 * rm) + red_col * (rm + 0.16 * cv.GaussianBlur(red_em, (0, 0), 6.0)[..., None])

    cyan_em = cv.GaussianBlur(
        np.clip((B - R - 26.0) / 48.0, 0.0, 1.0)
        * np.clip((G - R - 10.0) / 32.0, 0.0, 1.0)
        * np.clip((B - 85.0) / 95.0, 0.0, 1.0),
        (0, 0),
        1.1,
    )
    if float(cyan_em.max()) > 0.08:
        cyan_col = np.array([0.04, 0.32, 0.48], dtype=np.float32)
        out = out + cyan_col * (cyan_em * (0.18 + 0.55 * hot))[..., None]

    # Magenta/purple energy scan beam / laser wave recovery (distilled from Chunk #69)
    mag_em = cv.GaussianBlur(
        np.clip((np.minimum(R, B) - G - 42.0) / 85.0, 0.0, 1.0)
        * np.clip((B - 140.0) / 55.0, 0.0, 1.0),
        (0, 0),
        1.1,
    )
    if float(mag_em.max()) > 0.08:
        mag_col = np.array([0.62, 0.12, 0.68], dtype=np.float32)
        mm = (mag_em * (0.28 + 0.45 * hot))[..., None]
        out = out * (1.0 - 0.25 * mag_em[..., None]) + mag_col * (mm + 0.20 * cv.GaussianBlur(mag_em, (0, 0), 8.0)[..., None])

    # Golden/yellow translucent energy scan beam recovery with sunlit luminance compensation (distilled from Chunks #74/#79)
    luma_comp = float(np.clip((float(np.mean(out)) * 255.0) / max(24.0, float(np.mean(M))), 1.0, 1.65))
    gold_em = cv.GaussianBlur(
        np.clip((np.minimum(R, G) - B - 48.0) / 75.0, 0.0, 1.0)
        * np.clip((G - 105.0) / 65.0, 0.0, 1.0),
        (0, 0),
        1.2,
    )
    if float(gold_em.max()) > 0.12:
        gold_col = np.array([0.88, 0.65, 0.05], dtype=np.float32)
        gm = np.clip(gold_em * (0.34 * luma_comp), 0.0, 0.56)[..., None]
        out = out * (1.0 - 0.52 * gm) + gold_col * (gm + 0.08 * cv.GaussianBlur(gold_em, (0, 0), 8.0)[..., None])

    # 3) Subtle filmic optical bloom + highlight shoulder
    bloom_src = np.maximum(out - 0.22, 0.0)
    out = out + 0.065 * cv.GaussianBlur(bloom_src, (0, 0), 7.0)
    peak = out.max(axis=2)
    shoulder = 0.84 + 0.16 * np.tanh(np.maximum(peak - 0.84, 0.0) / 0.16)
    out = out * np.where(peak > 0.84, shoulder / np.maximum(peak, 1e-5), 1.0)[..., None]
    return np.maximum(out, 0.0).astype(np.float32)


def refine_anchors_by_flow_coverage(
    anchor_indices: Sequence[int],
    fwd_flows: Sequence[np.ndarray],
    bwd_flows: Sequence[np.ndarray],
    fb_errors: Sequence[np.ndarray],
    *,
    max_keys: int = 18,
    min_coverage: float = 0.85,
    min_gap: int = 5,
    blackout_flags: Optional[Sequence[bool]] = None,
) -> List[int]:
    """
    Phase 4 Adaptive Coverage-Driven Plate Subdivider (Cinema Mode):
    Checks real bidirectional optical-flow coverage at the midpoint of every span [ka, kb]
    (using Jacobian fold detection + FB consistency) and automatically subdivides any span
    whose coverage drops below min_coverage (e.g. 180-degree camera orbits or pillar wipes)
    until every span is cleanly bridged or max_keys is reached.
    """
    chosen = sorted(set(int(i) for i in anchor_indices))
    if len(chosen) < 2 or len(chosen) >= max_keys or not fwd_flows:
        return chosen

    h, w = fwd_flows[0].shape[:2]
    bflags = list(blackout_flags) if blackout_flags is not None else [False] * (len(fwd_flows) + 1)
    # Downsample grid 2x for super-fast (<150ms total) coverage probing
    sh, sw = max(64, h // 2), max(64, w // 2)
    gy, gx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    sx_ratio = float(sw) / float(w)
    sy_ratio = float(sh) / float(h)
    sigma_err = max(2.2, min(w, h) * 0.004)

    def _span_mid_coverage(ka: int, kb: int) -> Tuple[float, int]:
        mid = (ka + kb) // 2
        if mid <= ka or mid >= kb:
            return 1.0, mid
        # Walk forward ka -> mid
        mx, my = gx.copy(), gy.copy()
        v_f = np.ones((sh, sw), dtype=np.bool_)
        for t in range(ka + 1, mid + 1):
            fl = cv.resize(bwd_flows[t - 1], (sw, sh), interpolation=cv.INTER_LINEAR)
            fl[..., 0] *= sx_ratio
            fl[..., 1] *= sy_ratio
            mx, my, inb = _compose_sampling_map(mx, my, fl, gx, gy)
            err = cv.resize(fb_errors[t - 1], (sw, sh), interpolation=cv.INTER_LINEAR)
            v_f &= (inb > 0.5) & (err < sigma_err * 2.2)
        v_f &= _jacobian_valid_mask(mx, my, sw, sh)

        # Walk backward kb -> mid
        mx, my = gx.copy(), gy.copy()
        v_b = np.ones((sh, sw), dtype=np.bool_)
        for t in range(kb - 1, mid - 1, -1):
            fl = cv.resize(fwd_flows[t], (sw, sh), interpolation=cv.INTER_LINEAR)
            fl[..., 0] *= sx_ratio
            fl[..., 1] *= sy_ratio
            mx, my, inb = _compose_sampling_map(mx, my, fl, gx, gy)
            err = cv.resize(fb_errors[t], (sw, sh), interpolation=cv.INTER_LINEAR)
            v_b &= (inb > 0.5) & (err < sigma_err * 2.2)
        v_b &= _jacobian_valid_mask(mx, my, sw, sh)

        cov = float(np.mean(v_f | v_b))
        return cov, mid

    while len(chosen) < max_keys:
        worst_cov = 1.0
        worst_mid = -1
        for i in range(len(chosen) - 1):
            ka, kb = chosen[i], chosen[i + 1]
            if (kb - ka) < (min_gap * 2):
                continue
            cov, mid = _span_mid_coverage(ka, kb)
            if bflags[mid]:
                # Shift by 1-2 frames if exact midpoint is a blackout strobe
                for off in (-1, 1, -2, 2):
                    cand = mid + off
                    if ka + min_gap <= cand <= kb - min_gap and not bflags[cand]:
                        mid = cand
                        break
            if cov < worst_cov:
                worst_cov = cov
                worst_mid = mid
        if worst_mid >= 0 and worst_cov < min_coverage:
            chosen.append(worst_mid)
            chosen = sorted(set(chosen))
        else:
            break

    return chosen


def _compute_lab_palette_similarity(img_a_rgb: np.ndarray, img_b_rgb: np.ndarray) -> float:
    """
    Fast (<15ms) Lab color-histogram correlation (0.0..1.0) to catch material/palette
    hallucinations (e.g. brown volcanic basalt turned into silver chrome honeycomb)
    even when structural edges still align.
    """
    try:
        a_s = cv.resize(img_a_rgb, (160, 120), interpolation=cv.INTER_AREA)
        b_s = cv.resize(img_b_rgb, (160, 120), interpolation=cv.INTER_AREA)
        la = cv.cvtColor(a_s, cv.COLOR_RGB2LAB)
        lb = cv.cvtColor(b_s, cv.COLOR_RGB2LAB)
        ha = cv.calcHist([la], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256]).flatten()
        hb = cv.calcHist([lb], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256]).flatten()
        ha = ha / max(float(ha.sum()), 1e-6)
        hb = hb / max(float(hb.sum()), 1e-6)
        # Histogram intersection in [0, 1]
        return float(np.sum(np.minimum(ha, hb)))
    except Exception:
        return 1.0


def _is_static_locked_camera(fwd_flows: Sequence[np.ndarray]) -> bool:
    """Detect genuinely locked-off tripod cameras (median flow < 0.35px across clip)."""
    if not fwd_flows:
        return False
    step = max(1, len(fwd_flows) // 12)
    mags = []
    for fl in fwd_flows[::step]:
        m = np.hypot(fl[..., 0], fl[..., 1])
        mags.append(float(np.median(m)))
    return bool(mags and float(np.median(mags)) < 0.35)


def _build_local_anchor_prompt(
    contract: Dict[str, Any],
    *,
    is_chained_anchor: bool,
    has_subject_refs: bool,
) -> str:
    # IMPORTANT: Do NOT dump multi-second video motion briefs into single-frame FLUX.2 plates,
    # AND do NOT force industrial metal/glass onto outdoor natural terrain shots!
    brief_low = str(contract.get("brief") or "").lower()
    natural_kw = any(
        w in brief_low
        for w in ("mountain", "canyon", "volcanic", "basalt", "rock", "cliff", "terrain", "forest", "jungle", "desert", "lava", "landscape", "fossil", "sky", "empty_environment")
    )
    industrial_kw = any(
        w in brief_low
        for w in ("bridge", "cockpit", "console", "hologram", "warship", "spaceship", "corridor", "chamber", "containment", "dome")
    )
    if natural_kw and not industrial_kw:
        material_clause = (
            "Replace every stylized CGI surface with authentic real-world natural materials — "
            "craggy weathered rock and geological terrain, natural atmospheric lighting, deep shadows, "
            "volumetric energy glow where present, and subtle 35mm film grain. "
            "NEVER turn natural rock, dirt, or terrain into metal, chrome, rivets, or sci-fi panels."
        )
    else:
        material_clause = (
            "Replace every stylized CGI surface with crisp real-world materials matching image 1's actual "
            "surfaces (weathered painted metal and seams on machinery, natural rock on terrain, luminous "
            "optical glass on holograms), deep blacks, cinematic reflections, and subtle 35mm film grain."
        )

    ref_clause = (
        " Use image 2 (and any additional reference images) strictly as surface material guidance "
        "for any matching subject already visible in image 1 — never copy poses, framing, or add "
        "characters that are not already in image 1."
        if has_subject_refs
        else ""
    )
    return (
        "Rephotograph image 1 in place as an ultra-photorealistic IMAX live-action movie still with "
        "Industrial Light & Magic VFX. Lock the EXACT camera angle, framing, silhouettes, "
        "object positions, colors, and sizes 1:1 with image 1. "
        + material_clause
        + " Do NOT add new objects, change the camera framing, or alter the colors or layout of image 1."
        + ref_clause
    )


def run_local_flow_vfx_sync(
    job_dir: Path,
    staged_info: Dict[str, Any],
    *,
    comfy_url: str = config.DEFAULT_COMFY_URL,
    model_id: str = "flux2_dev",
    max_keys: int = 3,
    steps: int = 28,
    reuse_active_keyframe: bool = True,
    preferred_kf_offset: int = 0,
    quality_preset: str = "standard",
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    atlas_executor: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    100% Local Zero-Subscription Flow-VFX Pipeline (Phase 2 — Structure-Aware & Relit):
      1. Decode BT.709 source frames via vfx_tools.extract & detect strobe blackout frames
      2. Select 2..max_keys well-lit structural anchor frames (never blackout frames)
      3. Paint anchors locally on RTX GPU via FLUX.2 [dev] / Qwen-Edit-2511 at native aspect/res
         (chaining Anchor 0 as style-continuity reference into subsequent anchors)
      4. Estimate illumination-invariant hybrid motion (RANSAC rigid + regularized TPS +
         edge-masked Jacobian-guarded residual), bridging smoothly across blackout strobes
      5. Propagate painted anchors via single-sample composed maps + intrinsic linear-light
         source relighting (preserving shadows, strobes, glowing emissives, and flashes)
      6. Encode exact rational-clock BT.709 result.mp4 and verify via vfx_tools.verify
    """
    t0 = time.monotonic()
    src_mp4 = Path(staged_info["source_path"])
    contract = staged_info["staged_contract"]
    exec_atlas = atlas_executor or restyle_vfx.execute_comfy_atlas_request

    if progress_cb:
        progress_cb(1, 5, "Decoding BT.709 frames & analyzing structure / lighting...")

    decoded_dir = job_dir / "decoded"
    ext_res = vfx_tools.extract(src_mp4, decoded_dir)
    n_frames = int(ext_res["frames"])
    source_frames = [vfx_tools.read_pixels(decoded_dir / f"{i:06d}.png", "RGB") for i in range(n_frames)]
    h, w = source_frames[0].shape[:2]

    blackout_flags = detect_blackout_frames(source_frames)
    blackout_count = sum(1 for b in blackout_flags if b)

    if progress_cb:
        progress_cb(
            1,
            5,
            f"Local Flow-VFX v4: Computing structure-aware optical flow ({n_frames}f, {blackout_count} dark bridged)...",
        )

    fwd_flows, bwd_flows, fb_errors = compute_bidirectional_flows(
        source_frames,
        blackout_flags=blackout_flags,
        cancel_event=cancel_event,
    )

    eff_preset = str(quality_preset or "standard").strip().lower()
    is_cinema = eff_preset == "cinema"
    seed_keys = min(int(max_keys), 7)
    anchor_indices = select_key_state_indices(
        source_frames,
        max_keys=seed_keys,
        preferred_offset=preferred_kf_offset if reuse_active_keyframe else 0,
        blackout_flags=blackout_flags,
    )
    if is_cinema:
        cinema_cap = max(int(max_keys), min(20, max(8, n_frames // 7)))
        anchor_indices = refine_anchors_by_flow_coverage(
            anchor_indices,
            fwd_flows,
            bwd_flows,
            fb_errors,
            max_keys=cinema_cap,
            min_coverage=0.85,
            min_gap=5,
            blackout_flags=blackout_flags,
        )
    elif len(anchor_indices) < int(max_keys):
        anchor_indices = refine_anchors_by_flow_coverage(
            anchor_indices,
            fwd_flows,
            bwd_flows,
            fb_errors,
            max_keys=int(max_keys),
            min_coverage=0.70,
            min_gap=8,
            blackout_flags=blackout_flags,
        )

    # Include any user-approved pre_rendered_anchors staged in contract.json so Local Flow-VFX v4
    # reuses them directly with 0 GPU renders!
    pre_anchor_map: Dict[int, Path] = {}
    for pa in contract.get("pre_rendered_anchors") or []:
        fidx = int(pa.get("frame_idx") or 0)
        rel_f = str(pa.get("file") or "")
        abs_f = job_dir / rel_f if rel_f else None
        if abs_f and abs_f.is_file() and 0 <= fidx < n_frames:
            pre_anchor_map[fidx] = abs_f

    if pre_anchor_map:
        anchor_indices = sorted(set(anchor_indices) | set(pre_anchor_map.keys()))

    # Collect staged subject/character reference images inside job_dir/refs/
    subject_refs: List[str] = []
    refs_dir = job_dir / "refs"
    if refs_dir.is_dir():
        for rp in sorted(refs_dir.glob("*")):
            if rp.is_file() and rp.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                subject_refs.append(f"refs/{rp.name}")

    anchors_dir = job_dir / "anchors"
    anchors_dir.mkdir(parents=True, exist_ok=True)
    anchors_rgb: Dict[int, np.ndarray] = {}
    anchor_paths: Dict[int, str] = {}
    atlases_rendered = 0

    existing_kf = job_dir / "styled_keyframe.png"
    first_anchor_rel: Optional[str] = None

    # Render FLUX.2 anchors at native source resolution (rounded to 16px, clamped 768..1280 max side)
    # for crisp 1:1 fidelity and ~1.8x faster GPU turnaround than oversampling to 1280x960.
    max_side = max(w, h)
    target_max = min(1280, max(768, max_side))
    scale_f = float(target_max) / float(max(1, max_side))
    atlas_w = max(256, int(round((w * scale_f) / 16.0)) * 16)
    atlas_h = max(256, int(round((h * scale_f) / 16.0)) * 16)

    for a_num, k_idx in enumerate(anchor_indices, start=1):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Local Flow-VFX canceled before anchor render.")

        out_rel = f"anchors/anchor_{k_idx:06d}.png"
        out_abs = job_dir / out_rel

        # Reuse user-approved pre-rendered anchor (e.g. Frontier End/Interim Anchor) directly!
        if k_idx in pre_anchor_map:
            pa_rgb = vfx_tools.read_pixels(pre_anchor_map[k_idx], "RGB")
            if pa_rgb.shape[:2] != (h, w):
                pa_rgb = cv.resize(pa_rgb, (w, h), interpolation=cv.INTER_LANCZOS4)
            ok_enc, buf = cv.imencode(".png", cv.cvtColor(pa_rgb, cv.COLOR_RGB2BGR))
            if not ok_enc:
                raise RuntimeError(f"Failed to save pre-rendered anchor f{k_idx}.")
            out_abs.write_bytes(buf.tobytes())
            anchors_rgb[k_idx] = pa_rgb
            anchor_paths[k_idx] = out_rel
            if first_anchor_rel is None:
                first_anchor_rel = out_rel
            if progress_cb:
                progress_cb(
                    2,
                    5,
                    f"Local Flow-VFX: Reused approved pre-rendered anchor f{k_idx:04d} ({a_num}/{len(anchor_indices)})",
                )
            continue

        # Reuse user's existing Swimlane 3 stylized keyframe for its exact frame offset if requested
        if reuse_active_keyframe and existing_kf.is_file() and k_idx == int(preferred_kf_offset):
            kf_rgb = vfx_tools.read_pixels(existing_kf, "RGB")
            if kf_rgb.shape[:2] != (h, w):
                kf_rgb = cv.resize(kf_rgb, (w, h), interpolation=cv.INTER_LANCZOS4)
            ok_enc, buf = cv.imencode(".png", cv.cvtColor(kf_rgb, cv.COLOR_RGB2BGR))
            if not ok_enc:
                raise RuntimeError("Failed to save reused anchor keyframe.")
            out_abs.write_bytes(buf.tobytes())
            anchors_rgb[k_idx] = kf_rgb
            anchor_paths[k_idx] = out_rel
            if first_anchor_rel is None:
                first_anchor_rel = out_rel
            if progress_cb:
                progress_cb(
                    2,
                    5,
                    f"Local Flow-VFX: Reused Swimlane 3 keyframe for anchor #{k_idx:04d} ({a_num}/{len(anchor_indices)})",
                )
            continue

        # Build a 2x2 Material Swatch Board from Anchor 0 (once per job) so interior plates
        # inherit Anchor 0's exact materials/lighting/palette (e.g. brushed metal console, sandstone)
        # WITHOUT copying Anchor 0's framing or layout (which happens if raw Anchor 0 is passed).
        req_refs: List[str] = list(subject_refs[:2])
        if first_anchor_rel and len(req_refs) < 2:
            swatch_rel = "anchors/anchor0_material_swatch.png"
            swatch_abs = job_dir / swatch_rel
            if not swatch_abs.is_file():
                try:
                    anc0_abs = job_dir / first_anchor_rel
                    anc0_bgr = cv.imread(str(anc0_abs))
                    if anc0_bgr is not None:
                        from . import scenery_matcher as _sm
                        _sm.build_material_swatch_board(anc0_bgr, swatch_abs)
                except Exception:
                    pass
            if swatch_abs.is_file():
                req_refs.append(swatch_rel)

        prompt_txt = _build_local_anchor_prompt(
            contract,
            is_chained_anchor=False,
            has_subject_refs=bool(req_refs),
        )
        if first_anchor_rel and "anchors/anchor0_material_swatch.png" in req_refs:
            prompt_txt += (
                " Use the attached 2x2 material swatch reference STRICTLY for matching surface textures, "
                "color palette, and lighting continuity with frame 0 — never copy its grid layout or alter "
                "Image 1's exact framing, console geometry, or screen graphics."
            )

        def _atlas_prog(_cur: int, _tot: int, lbl: str) -> None:
            if progress_cb:
                progress_cb(
                    2,
                    5,
                    f"Local Flow-VFX anchor {a_num}/{len(anchor_indices)} (f{k_idx}): {lbl.replace('Astra Code-VFX: ', '')}",
                )

        if progress_cb:
            progress_cb(
                2,
                5,
                f"Local Flow-VFX: Painting anchor {a_num}/{len(anchor_indices)} (frame {k_idx}) via {model_id} ({atlas_w}x{atlas_h})...",
            )

        src_frame_abs = decoded_dir / f"{k_idx:06d}.png"
        exec_atlas(
            job_dir,
            {
                "source": f"decoded/{k_idx:06d}.png",
                "refs": req_refs,
                "prompt": prompt_txt,
                "model": model_id,
                "width": atlas_w,
                "height": atlas_h,
                "match_source_size": True,
                "steps": int(steps),
                "guidance": 4.0,
                "seed": 42 + k_idx,
                "output": out_rel,
            },
            comfy_url=comfy_url,
            cancel_event=cancel_event,
            progress_cb=_atlas_prog,
            atlas_index=a_num,
        )
        atlases_rendered += 1

        # Phase 3 Edge-Alignment Sanity Gate: verify painted FLUX.2 plate stayed pixel-locked
        # to the source frame (threshold 0.35). If it drifted/hallucinated, retry once with
        # zero refs and a pure rephotography prompt; if still drifted, drop it cleanly so a
        # hallucinated plate NEVER flashes into the video or poisons the 3D LUT.
        edge_score = float(media.compute_edge_alignment_score(src_frame_abs, out_abs))
        if edge_score < 0.35:
            if progress_cb:
                progress_cb(
                    2,
                    5,
                    f"Local Flow-VFX: Anchor f{k_idx} drifted (edge={edge_score:.2f} < 0.35) — retrying pixel-locked...",
                )
            retry_prompt = _build_local_anchor_prompt(
                contract,
                is_chained_anchor=False,
                has_subject_refs=False,
            )
            exec_atlas(
                job_dir,
                {
                    "source": f"decoded/{k_idx:06d}.png",
                    "refs": [],
                    "prompt": retry_prompt,
                    "model": model_id,
                    "width": atlas_w,
                    "height": atlas_h,
                    "match_source_size": True,
                    "steps": int(steps),
                    "guidance": 3.5,
                    "seed": 1337 + k_idx,
                    "output": out_rel,
                },
                comfy_url=comfy_url,
                cancel_event=cancel_event,
                progress_cb=_atlas_prog,
                atlas_index=a_num,
            )
            atlases_rendered += 1
            edge_score = float(media.compute_edge_alignment_score(src_frame_abs, out_abs))

        # Palette Consistency Gate: reject interior plates that hallucinated a completely
        # different material palette (e.g. brown volcanic rock -> silver chrome honeycomb)
        # even when structural edges aligned.
        pal_ok = True
        if anchors_rgb and k_idx != int(preferred_kf_offset):
            cand_rgb = vfx_tools.read_pixels(out_abs, "RGB")
            ref0_rgb = anchors_rgb[min(anchors_rgb.keys())]
            pal_sim = _compute_lab_palette_similarity(ref0_rgb, cand_rgb)
            # Only enforce strict palette match when source frames themselves share similar palette
            src_pal_sim = _compute_lab_palette_similarity(source_frames[min(anchors_rgb.keys())], source_frames[k_idx])
            if src_pal_sim >= 0.55 and pal_sim < 0.38:
                pal_ok = False
                if progress_cb:
                    progress_cb(
                        2,
                        5,
                        f"Local Flow-VFX: Dropped palette-drifted anchor f{k_idx} (pal={pal_sim:.2f} vs src={src_pal_sim:.2f})",
                    )

        if (edge_score >= 0.35 and pal_ok) or not anchors_rgb:
            anchors_rgb[k_idx] = vfx_tools.read_pixels(out_abs, "RGB")
            anchor_paths[k_idx] = out_rel
            if first_anchor_rel is None:
                first_anchor_rel = out_rel
        else:
            if progress_cb:
                progress_cb(
                    2,
                    5,
                    f"Local Flow-VFX: Dropped drifted anchor f{k_idx} (edge={edge_score:.2f}) to prevent hallucinations",
                )

    if progress_cb:
        progress_cb(
            4,
            5,
            f"Local Flow-VFX v4 ({eff_preset}): Propagating {len(anchors_rgb)} verified anchors + Jacobian inpaint + 3D LUT + cinema finish ({n_frames}f)...",
        )

    rendered_frames = propagate_anchors_bidirectional(
        source_frames,
        anchors_rgb,
        fwd_flows,
        bwd_flows,
        fb_errors,
        blackout_flags=blackout_flags,
        cancel_event=cancel_event,
    )

    rendered_dir = job_dir / "rendered"
    rendered_dir.mkdir(parents=True, exist_ok=True)
    for idx, rgb in enumerate(rendered_frames):
        ok_p, buf = cv.imencode(".png", cv.cvtColor(rgb, cv.COLOR_RGB2BGR), [cv.IMWRITE_PNG_COMPRESSION, 2])
        if not ok_p:
            raise RuntimeError(f"Failed to write rendered frame {idx}")
        (rendered_dir / f"{idx:06d}.png").write_bytes(buf.tobytes())

    if progress_cb:
        progress_cb(5, 5, "Local Flow-VFX v4: Encoding BT.709 MP4 & verifying rational clock...")

    result_mp4 = job_dir / "result.mp4"
    enc_res = vfx_tools.encode(src_mp4, rendered_dir, result_mp4)
    if not enc_res.get("ok") or not result_mp4.is_file():
        raise RuntimeError(f"Local Flow-VFX encode verification failed: {enc_res}")

    verification = restyle_vfx.verify_video_take(src_mp4, result_mp4)
    final_anchors = sorted(anchors_rgb.keys())
    summary = (
        f"Local Flow-VFX v4 ({eff_preset}, Coverage-Adaptive + Jacobian Inpaint + 3D LUT + Cinema Finish) "
        f"completed {n_frames} frames using {len(final_anchors)}/{len(anchor_indices)} verified anchors "
        f"({final_anchors}, {atlases_rendered} FLUX.2 GPU renders, {blackout_count} dark/strobe frames bridged, "
        f"0 cloud tokens) in {time.monotonic() - t0:.1f}s."
    )
    (job_dir / "local_vfx_summary.txt").write_text(summary + "\n", encoding="utf-8")

    return {
        "ok": True,
        "result_mp4": str(result_mp4),
        "job_dir": str(job_dir),
        "contract_path": staged_info.get("contract_path"),
        "anchor_indices": anchor_indices,
        "anchor_paths": anchor_paths,
        "atlases_rendered": atlases_rendered,
        "blackout_frames_bridged": blackout_count,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "verification": verification,
        "summary": summary,
    }
