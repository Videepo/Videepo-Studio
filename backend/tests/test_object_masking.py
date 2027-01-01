"""Unit tests for AI Content-Aware Object & Sub-Part Masking (`app.object_masking`)."""

from __future__ import annotations

import cv2
import numpy as np

from app import object_masking


def test_guided_filter_snaps_blobby_mask_to_exact_rgb_garment_seam():
    h, w = 120, 160
    # Sharp vertical RGB garment boundary at x = 80 (left = background slate, right = vivid jacket)
    guide = np.zeros((h, w, 3), dtype=np.uint8)
    guide[:, :80] = (45, 48, 52)
    guide[:, 80:] = (35, 40, 210)

    # Coarse SAM mask is shifted/blobby by +5px into the background (`x = 75..160`)
    coarse = np.zeros((h, w), dtype=np.uint8)
    coarse[20:100, 75:145] = 255
    coarse = cv2.GaussianBlur(coarse, (9, 9), 0)

    snapped = object_masking.guided_filter_alpha(
        guide,
        coarse,
        radius=7,
        eps=5e-4,
        edge_mode="sharp",
    )
    # Background side of real seam (x=76, inside coarse mask spill!) should be suppressed strongly
    # while true garment side (x=84) stays crisp and opaque!
    assert int(snapped[60, 76]) < 65
    assert int(snapped[60, 84]) > 210
    assert int(snapped[60, 110]) == 255
    assert int(snapped[5, 5]) == 0


def test_target_minus_semantic_occluders_eliminates_swiss_cheese_holes():
    h, w = 120, 140
    guide = np.full((h, w, 3), (60, 70, 65), dtype=np.uint8)
    # Jacket region [20..100, 35..115]
    guide[20:100, 35:115] = (55, 85, 70)
    # Foreground bionic arm crossing torso [45..68, 20..95] with BOTH bright gold plates AND dark crevices!
    guide[45:68, 20:95] = (30, 165, 220)
    guide[52:60, 55:68] = (18, 20, 22)  # dark metal joint that previously fooled HSV color keys!

    pos_jacket = np.zeros((h, w), dtype=np.uint8)
    pos_jacket[20:100, 35:115] = 255

    # Semantic SAM3 arm mask has a tiny 6x6 interior hole over the dark joint — topology cleanup must seal it!
    occ_arm = np.zeros((h, w), dtype=np.uint8)
    occ_arm[45:68, 20:95] = 255
    occ_arm[54:58, 58:62] = 0  # simulated small hole inside occluder

    cfg = object_masking.ContentAwareMaskConfig(
        edge_mode="sharp",
        guided_radius_px=4,
        occluder_dilate_px=1,
        temporal_ema_prev=0.0,
    )
    alphas, occ_unions = object_masking.combine_target_and_occluder_mattes(
        [guide],
        [[pos_jacket]],
        [[occ_arm]],
        config=cfg,
    )
    assert len(alphas) == 1 and len(occ_unions) == 1
    # Interior of dark bionic arm joint (y=56, x=60) MUST have 0 jacket alpha (zero red bleed!)
    assert int(occ_unions[0][56, 60]) == 255
    assert int(alphas[0][56, 60]) == 0
    # Unoccluded upper & lower jacket remain 255 opaque
    assert int(alphas[0][30, 85]) == 255
    assert int(alphas[0][85, 85]) == 255


def test_temporal_optical_flow_stabilization_and_intrinsic_garment_lighting():
    h, w = 100, 120
    # Moving rectangle translating right by +3px between frame 0 and frame 1
    g0 = np.full((h, w, 3), 40, dtype=np.uint8)
    g1 = np.full((h, w, 3), 40, dtype=np.uint8)
    g0[25:75, 30:80] = (50, 90, 75)
    g1[25:75, 33:83] = (50, 90, 75)

    # Add bright cyan holographic rim-light on left edge of jacket in g0
    g0[30:70, 30:40] = (235, 225, 45)  # BGR bright cyan
    # Add dark fold shadow on lower right of jacket
    g0[60:75, 65:80] = (20, 32, 26)

    a0 = np.zeros((h, w), dtype=np.uint8)
    a1 = np.zeros((h, w), dtype=np.uint8)
    a0[25:75, 30:80] = 255
    a1[25:75, 33:83] = 255

    stab = object_masking.stabilize_alpha_temporally([g0, g1], [a0, a1], ema_prev=0.30)
    assert len(stab) == 2
    assert int(stab[1][50, 60]) > 245
    assert int(stab[1][5, 5]) == 0

    # Flat uniform crimson stylized jacket receives both cyan chest rim-light & dark fold shadow + occluder AO!
    flat_crimson = np.full((h, w, 3), (35, 30, 200), dtype=np.uint8)
    occ_beard = np.zeros((h, w), dtype=np.uint8)
    occ_beard[10:28, 35:65] = 255

    relit = object_masking.apply_intrinsic_garment_lighting(
        flat_crimson,
        g0,
        a0,
        occ_beard,
    )
    # Cyan-lit left lapel (y=50, x=35) gained cyan B/G bounce vs center (y=50, x=55)
    assert int(relit[50, 35, 0]) > int(relit[50, 55, 0]) + 25
    # Deep cloth fold (y=68, x=72) is darker than lit center (y=50, x=55)
    assert float(relit[68, 72].mean()) < float(relit[50, 55].mean()) - 8.0
    # Collar just below beard occluder (y=31, x=48) has soft contact AO shadow vs lower chest (y=50, x=55)
    assert int(relit[31, 48, 2]) < int(relit[50, 55, 2])
