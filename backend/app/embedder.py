from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import model_cache

DINOV2_MODEL_ID = "dinov2_color_onnx_v1"
DINOV2_EMBED_DIM = 432
LEGACY_MODEL_ID = "legacy_hsv_v1"
LEGACY_EMBED_DIM = 292

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

_SESSION_LOCK = threading.Lock()
_DINOV2_SESSION: Any = None
_DINOV2_INPUT_NAME: Optional[str] = None
_DINOV2_FAILED_ONCE: bool = False


def _get_dinov2_session(allow_download: bool = True) -> Tuple[Any, Optional[str]]:
    global _DINOV2_SESSION, _DINOV2_INPUT_NAME, _DINOV2_FAILED_ONCE
    if _DINOV2_SESSION is not None:
        return _DINOV2_SESSION, _DINOV2_INPUT_NAME
    if _DINOV2_FAILED_ONCE and not model_cache.is_model_cached("dinov2_small_onnx"):
        return None, None

    with _SESSION_LOCK:
        if _DINOV2_SESSION is not None:
            return _DINOV2_SESSION, _DINOV2_INPUT_NAME
        try:
            import onnxruntime as ort
        except Exception:
            _DINOV2_FAILED_ONCE = True
            return None, None

        model_path = model_cache.ensure_model_file("dinov2_small_onnx", allow_download=allow_download)
        if model_path is None:
            _DINOV2_FAILED_ONCE = True
            return None, None

        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, min(8, os.cpu_count() or 4))
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            _DINOV2_SESSION = sess
            _DINOV2_INPUT_NAME = inp_name
            _DINOV2_FAILED_ONCE = False
            return _DINOV2_SESSION, _DINOV2_INPUT_NAME
        except Exception:
            _DINOV2_FAILED_ONCE = True
            return None, None


def active_embedding_model_id(allow_download: bool = False) -> str:
    """Return the active embedding model identifier (DINOv2 ONNX if available, else legacy HSV)."""
    if _DINOV2_SESSION is not None:
        return DINOV2_MODEL_ID
    if model_cache.is_model_cached("dinov2_small_onnx"):
        sess, _ = _get_dinov2_session(allow_download=False)
        if sess is not None:
            return DINOV2_MODEL_ID
    if allow_download:
        sess, _ = _get_dinov2_session(allow_download=True)
        if sess is not None:
            return DINOV2_MODEL_ID
    return LEGACY_MODEL_ID


def compute_legacy_hsv_embedding_from_bgr(bgr: np.ndarray) -> List[float]:
    """
    Legacy fallback (<3ms, 0 VRAM): 292-dim spatial-pyramid HSV/Lab + Sobel edge histogram.
    Used automatically if ONNX runtime or DINOv2 weights are unavailable offline.
    """
    img = cv2.resize(bgr, (160, 120), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    features: List[np.ndarray] = []
    h, w = img.shape[:2]
    regions = [
        (0, h, 0, w),
        (0, h // 2, 0, w // 2),
        (0, h // 2, w // 2, w),
        (h // 2, h, 0, w // 2),
        (h // 2, h, w // 2, w),
        (h // 6, (5 * h) // 6, w // 6, (5 * w) // 6),
    ]
    for y0, y1, x0, x1 in regions:
        sub_hsv = hsv[y0:y1, x0:x1]
        h_hist = cv2.calcHist([sub_hsv], [0], None, [16], [0, 180]).flatten()
        s_hist = cv2.calcHist([sub_hsv], [1], None, [8], [0, 256]).flatten()
        v_hist = cv2.calcHist([sub_hsv], [2], None, [8], [0, 256]).flatten()
        block = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
        norm = float(np.linalg.norm(block)) + 1e-6
        features.append(block / norm)

    tiny_lab = cv2.resize(lab, (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32)
    tiny_lab[:, :, 0] = (tiny_lab[:, :, 0] - 128.0) / 128.0
    tiny_lab[:, :, 1] = (tiny_lab[:, :, 1] - 128.0) / 128.0
    tiny_lab[:, :, 2] = (tiny_lab[:, :, 2] - 128.0) / 128.0
    lab_flat = tiny_lab.flatten()
    features.append((lab_flat / (float(np.linalg.norm(lab_flat)) + 1e-6)) * 2.0)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = np.linspace(0.0, 360.0, 17)
    edge_hist, _ = np.histogram(ang.flatten(), bins=bins, weights=mag.flatten())
    edge_vec = edge_hist.astype(np.float32)
    features.append(edge_vec / (float(np.linalg.norm(edge_vec)) + 1e-6))

    vec = np.concatenate(features).astype(np.float32)
    total_norm = float(np.linalg.norm(vec)) + 1e-6
    vec = vec / total_norm
    return [round(float(x), 5) for x in vec.tolist()]


def _preprocess_dinov2_rgb(rgb: np.ndarray, size: int = 224) -> np.ndarray:
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))[None, :, :, :]
    return ((chw - _IMAGENET_MEAN) / _IMAGENET_STD).astype(np.float32)


def compute_dinov2_embedding_from_rgb(
    rgb: np.ndarray,
    allow_download: bool = True,
) -> Optional[np.ndarray]:
    """
    Compute a 384-dim L2-normalized DINOv2-Small CLS visual embedding strictly on CPU (0 VRAM).
    Returns None if ONNX Runtime or DINOv2 weights are unavailable.
    """
    sess, inp_name = _get_dinov2_session(allow_download=allow_download)
    if sess is None or not inp_name:
        return None
    tensor = _preprocess_dinov2_rgb(rgb, size=224)
    outputs = sess.run(None, {inp_name: tensor})
    hidden = np.asarray(outputs[0], dtype=np.float32)
    # Standard DINOv2 last_hidden_state shape: (1, num_tokens, 384) -> CLS token is [:, 0, :]
    if hidden.ndim == 3:
        cls_vec = hidden[0, 0, :]
    elif hidden.ndim == 2:
        cls_vec = hidden[0, :]
    else:
        cls_vec = hidden.reshape(-1)
    norm = float(np.linalg.norm(cls_vec)) + 1e-8
    return (cls_vec / norm).astype(np.float32)


def _compute_chroma_lab_descriptor(rgb: np.ndarray) -> np.ndarray:
    """
    48-dim lighting-robust chroma-weighted CIELAB color palette descriptor (4x4 spatial grid).
    Emphasizes luminance-invariant chroma (a*, b*) over raw brightness (L*) so armor/skin
    color palettes separate cleanly even when characters share similar silhouettes or lighting shifts.
    """
    lab = cv2.cvtColor(cv2.resize(rgb, (4, 4), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).astype(np.float32)
    # Center channels around neutral gray (128); weight chroma (a*, b*) stronger than L* for lighting invariance
    lab[:, :, 0] = ((lab[:, :, 0] - 128.0) / 128.0) * 0.45
    lab[:, :, 1] = ((lab[:, :, 1] - 128.0) / 128.0) * 1.25
    lab[:, :, 2] = ((lab[:, :, 2] - 128.0) / 128.0) * 1.25
    flat = lab.reshape(-1)
    norm = float(np.linalg.norm(flat)) + 1e-6
    return (flat / norm).astype(np.float32)


def compute_image_embedding_from_rgb(
    rgb: np.ndarray,
    allow_download: bool = True,
) -> Tuple[List[float], str]:
    """
    Compute 432-dim hybrid visual identity embedding from an RGB uint8 array:
      - 75% energy: DINOv2-Small ONNX CLS token (384-dim, pose/angle/structure-robust, 0 VRAM)
      - 25% energy: lighting-robust chroma-Lab spatial palette (48-dim, separates color-coded armor/casts)
    Falls back gracefully to legacy 292-dim HSV/Lab+Sobel when offline.
    """
    dino_vec = compute_dinov2_embedding_from_rgb(rgb, allow_download=allow_download)
    if dino_vec is not None and dino_vec.size > 0:
        color_vec = _compute_chroma_lab_descriptor(rgb)
        hybrid = np.concatenate([dino_vec * 0.8660254, color_vec * 0.5], axis=0).astype(np.float32)
        hybrid = hybrid / (float(np.linalg.norm(hybrid)) + 1e-8)
        return [round(float(x), 5) for x in hybrid.tolist()], DINOV2_MODEL_ID
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return compute_legacy_hsv_embedding_from_bgr(bgr), LEGACY_MODEL_ID


def compute_image_embedding_with_model(
    image_path: Path,
    allow_download: bool = True,
) -> Tuple[List[float], str]:
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image for embedding: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return compute_image_embedding_from_rgb(rgb, allow_download=allow_download)


def compute_image_embedding(image_path: Path) -> List[float]:
    """Backward-compatible visual embedding API (now backed by DINOv2-Small ONNX on CPU)."""
    vec, _ = compute_image_embedding_with_model(image_path, allow_download=True)
    return vec


def parse_embedding(raw: Optional[str]) -> Optional[np.ndarray]:
    if not raw:
        return None
    try:
        arr = np.asarray(json.loads(raw), dtype=np.float32)
        if arr.size == 0:
            return None
        return arr
    except Exception:
        return None


def _to_array(vec: Any) -> Optional[np.ndarray]:
    if vec is None:
        return None
    if isinstance(vec, np.ndarray):
        return vec.astype(np.float32) if vec.size > 0 else None
    if isinstance(vec, str):
        return parse_embedding(vec)
    try:
        arr = np.asarray(vec, dtype=np.float32)
        return arr if arr.size > 0 else None
    except Exception:
        return None


def cosine_sim(a: Any, b: Any) -> float:
    aa = _to_array(a)
    bb = _to_array(b)
    if aa is None or bb is None or aa.shape != bb.shape or aa.size == 0:
        return 0.0
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb)) + 1e-8
    return float(np.dot(aa, bb) / denom)


cosine_similarity = cosine_sim


def rank_candidate_forms(
    query_vec: Any,
    forms: List[Dict[str, Any]],
    active_cast_ids: set[str],
    top_k: int = 8,
) -> List[Dict[str, Any]]:
    """
    Stage 1 fast visual retrieval (<5ms): narrow an arbitrarily large Series Vault
    (50-300+ character forms & accessories) down to the Top-K most visually relevant
    candidates for qwen3-vl:32b's crisp mini contact sheet.
    Active Episode Cast forms receive a mild priority boost.
    """
    qarr = _to_array(query_vec)
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for f in forms:
        best_sim = 0.0
        if qarr is not None:
            raw_embs = f.get("embeddings") or []
            for e in raw_embs:
                mvec = _to_array(e)
                if mvec is not None and mvec.shape == qarr.shape:
                    best_sim = max(best_sim, cosine_sim(qarr, mvec))
            media_items = f.get("source_media") or f.get("target_media") or []
            for m in media_items:
                mvec = _to_array(m.get("embedding_json"))
                if mvec is not None and mvec.shape == qarr.shape:
                    best_sim = max(best_sim, cosine_sim(qarr, mvec))
        cast_boost = 0.12 if f["id"] in active_cast_ids else 0.0
        scored.append((best_sim + cast_boost, f))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:top_k]]


_GENERIC_LABEL_PREFIXES = {
    "unregistered",
    "unknown",
    "character",
    "robot",
    "creature",
    "beast",
    "manual",
    "small",
    "large",
    "red",
    "blue",
    "green",
    "purple",
    "golden",
    "yellow",
    "orange",
    "black",
    "silver",
    "white",
    "gray",
    "grey",
    "dark",
}


def _explicit_character_key(label: Optional[str]) -> Optional[str]:
    """
    Extract an explicit named character key from labels like 'Hornetrix — Primary'
    so two different named characters are never grouped into the same Triage cluster.
    Returns None for generic descriptive labels ('Unregistered Subject', 'Golden Armored Figure').
    """
    raw = str(label or "").strip()
    if not raw:
        return None
    if "—" in raw:
        prefix = raw.split("—", 1)[0].strip()
    elif " - " in raw:
        prefix = raw.split(" - ", 1)[0].strip()
    else:
        return None
    norm = " ".join(w for w in "".join(ch if ch.isalnum() else " " for ch in prefix.lower()).split())
    if not norm:
        return None
    first_word = norm.split()[0]
    if first_word in _GENERIC_LABEL_PREFIXES or norm.startswith("unregistered") or norm.startswith("unknown"):
        return None
    return norm


def _labels_conflict(label_a: Optional[str], label_b: Optional[str]) -> bool:
    ka = _explicit_character_key(label_a)
    kb = _explicit_character_key(label_b)
    return bool(ka and kb and ka != kb)


def _greedy_cluster_sightings(
    sightings: Sequence[Dict[str, Any]],
    similarity_threshold: float = 0.78,
) -> List[Dict[str, Any]]:
    pair_floor = max(0.72, float(similarity_threshold) - 0.04)
    min_pair_floor = max(0.64, float(similarity_threshold) - 0.12)
    clusters: List[Dict[str, Any]] = []
    for s in sightings:
        svec = _to_array(s.get("embedding") if s.get("embedding") is not None else s.get("embedding_json"))
        if svec is not None:
            snorm = float(np.linalg.norm(svec))
            svec = (svec / snorm).astype(np.float32) if snorm > 1e-8 else None
        raw_label = (s.get("label") or "").strip()
        slabel = raw_label.lower()

        best_idx = -1
        best_score = -1.0
        for idx, cl in enumerate(clusters):
            if any(_labels_conflict(raw_label, m.get("label")) for m in cl["members"]):
                continue
            score = 0.0
            if svec is not None and cl["vecs"]:
                sims = [cosine_sim(svec, mv) for mv in cl["vecs"] if mv.shape == svec.shape]
                if sims:
                    mean_sim = float(sum(sims) / len(sims))
                    min_sim = float(min(sims))
                    if min_sim < min_pair_floor:
                        continue
                    score = mean_sim
            if slabel and cl["label_low"] and (slabel in cl["label_low"] or cl["label_low"] in slabel):
                if svec is None or not cl["vecs"] or score >= 0.68:
                    score = max(score, pair_floor + 0.04)
            if score >= pair_floor and score > best_score:
                best_score = score
                best_idx = idx

        if best_idx >= 0:
            cl = clusters[best_idx]
            cl["members"].append(s)
            if svec is not None:
                cl["vecs"].append(svec)
        else:
            clusters.append(
                {
                    "cluster_id": s.get("cluster_id") or f"clu_{len(clusters) + 1:03d}",
                    "representative_label": raw_label or "Unknown Character",
                    "label_low": slabel,
                    "vecs": [svec] if svec is not None else [],
                    "members": [s],
                }
            )

    clusters.sort(key=lambda c: len(c["members"]), reverse=True)
    return [
        {
            "cluster_id": cl["cluster_id"],
            "representative_label": cl["representative_label"],
            "count": len(cl["members"]),
            "members": cl["members"],
        }
        for cl in clusters
    ]


def cluster_sightings(
    sightings: Sequence[Dict[str, Any]],
    similarity_threshold: float = 0.78,
) -> List[Dict[str, Any]]:
    """
    Google Photos-style Unknown Character Triage clustering.
    Uses `fast_hdbscan` directly on L2-normalized embeddings (avoiding small-N PCA
    origin-shift distortion) plus a true pairwise cosine cohesion guard and explicit
    named-character conflict guard so unrelated characters are never bundled together.
    """
    items = list(sightings)
    if not items:
        return []

    parsed: List[Tuple[Dict[str, Any], Optional[np.ndarray]]] = []
    dim_counts: Dict[int, int] = {}
    for s in items:
        vec = _to_array(s.get("embedding") if s.get("embedding") is not None else s.get("embedding_json"))
        if vec is not None:
            norm = float(np.linalg.norm(vec))
            if norm > 1e-8:
                vec = (vec / norm).astype(np.float32)
                dim_counts[int(vec.size)] = dim_counts.get(int(vec.size), 0) + 1
            else:
                vec = None
        parsed.append((s, vec))

    if not dim_counts:
        return _greedy_cluster_sightings(items, similarity_threshold=similarity_threshold)

    dom_dim = max(dim_counts.items(), key=lambda kv: kv[1])[0]
    compat_indices = [i for i, (_, v) in enumerate(parsed) if v is not None and int(v.size) == dom_dim]
    other_items = [parsed[i][0] for i in range(len(parsed)) if i not in set(compat_indices)]

    if len(compat_indices) < 6:
        eff_thresh = min(similarity_threshold, 0.76) if dom_dim == DINOV2_EMBED_DIM else similarity_threshold
        return _greedy_cluster_sightings(items, similarity_threshold=eff_thresh)

    try:
        try:
            import fast_hdbscan as _hdb_mod
            clusterer_cls = _hdb_mod.HDBSCAN
        except Exception:
            from sklearn.cluster import HDBSCAN as clusterer_cls

        X = np.stack([parsed[i][1] for i in compat_indices], axis=0).astype(np.float32)
        # On L2-normalized unit vectors, Euclidean distance d = sqrt(2 - 2*cos):
        # cos = 0.78 -> d = 0.663, cos = 0.74 -> d = 0.721.
        eps = float(np.sqrt(max(0.05, 2.0 - 2.0 * min(0.95, max(0.55, similarity_threshold)))))
        clusterer = clusterer_cls(
            min_cluster_size=2,
            min_samples=2,
            cluster_selection_epsilon=eps,
            cluster_selection_method="leaf",
        )
        labels = clusterer.fit_predict(X)
    except Exception:
        return _greedy_cluster_sightings(items, similarity_threshold=similarity_threshold)

    grouped: Dict[int, List[Tuple[Dict[str, Any], np.ndarray]]] = {}
    outliers: List[Tuple[Dict[str, Any], np.ndarray]] = []
    for idx_pos, lbl in enumerate(labels):
        orig_idx = compat_indices[idx_pos]
        s_item, s_vec = parsed[orig_idx]
        assert s_vec is not None
        lbl_int = int(lbl)
        if lbl_int < 0:
            outliers.append((s_item, s_vec))
        else:
            grouped.setdefault(lbl_int, []).append((s_item, s_vec))

    # True pairwise cosine cohesion guard (NOT centroid cosine, which stays >= 0.707 even for orthogonal pairs!)
    pair_floor = max(0.72, float(similarity_threshold) - 0.04)
    min_pair_floor = max(0.64, float(similarity_threshold) - 0.12)

    clusters: List[Dict[str, Any]] = []
    for _, members_pairs in grouped.items():
        working = list(members_pairs)
        # Iteratively eject members that fail pairwise cohesion or conflict on explicit character names
        while len(working) >= 2:
            vecs = np.stack([v for _, v in working], axis=0)
            sim_mat = vecs @ vecs.T
            worst_idx = -1
            worst_score = 1e9
            for i in range(len(working)):
                other_sims = [float(sim_mat[i, j]) for j in range(len(working)) if j != i]
                mean_other = sum(other_sims) / len(other_sims)
                min_other = min(other_sims)
                has_conflict = any(
                    _labels_conflict(working[i][0].get("label"), working[j][0].get("label"))
                    for j in range(len(working))
                    if j != i
                )
                if has_conflict or mean_other < pair_floor or min_other < min_pair_floor:
                    score = mean_other - (0.5 if has_conflict else 0.0)
                    if score < worst_score:
                        worst_score = score
                        worst_idx = i
            if worst_idx >= 0:
                outliers.append(working.pop(worst_idx))
            else:
                break

        if len(working) < 2:
            outliers.extend(working)
            continue

        members = [m for m, _ in working]
        member_vecs = [v for _, v in working]
        rep_label = next(((m.get("label") or "").strip() for m in members if (m.get("label") or "").strip()), "Unknown Character")
        clusters.append(
            {
                "representative_label": rep_label,
                "label_low": rep_label.lower(),
                "vecs": member_vecs,
                "members": members,
            }
        )

    # Noise-point rescue: keep genuine singletons separate; only merge into an existing cluster
    # if true pairwise cosine meets cohesion floors and explicit character names do not conflict.
    for s_item, s_vec in outliers:
        raw_label = (s_item.get("label") or "").strip()
        slabel = raw_label.lower()
        best_cl = None
        best_sim = -1.0
        for cl in clusters:
            if any(_labels_conflict(raw_label, m.get("label")) for m in cl["members"]):
                continue
            sims = [cosine_sim(s_vec, mv) for mv in cl["vecs"]]
            if not sims:
                continue
            mean_sim = float(sum(sims) / len(sims))
            min_sim = float(min(sims))
            label_hit = bool(slabel and cl["label_low"] and (slabel in cl["label_low"] or cl["label_low"] in slabel))
            qualifies = (mean_sim >= max(pair_floor, similarity_threshold) and min_sim >= min_pair_floor) or (
                label_hit and mean_sim >= 0.68 and min_sim >= 0.60
            )
            if qualifies and mean_sim > best_sim:
                best_sim = mean_sim
                best_cl = cl
        if best_cl is not None:
            best_cl["members"].append(s_item)
            best_cl["vecs"].append(s_vec)
        else:
            clusters.append(
                {
                    "representative_label": raw_label or "Unknown Character",
                    "label_low": slabel,
                    "vecs": [s_vec],
                    "members": [s_item],
                }
            )

    # Append any incompatible-dimension or unembedded items cleanly via greedy fallback
    if other_items:
        for extra in _greedy_cluster_sightings(other_items, similarity_threshold=similarity_threshold):
            clusters.append(
                {
                    "representative_label": extra["representative_label"],
                    "label_low": extra["representative_label"].lower(),
                    "vecs": [],
                    "members": extra["members"],
                }
            )

    clusters.sort(key=lambda c: len(c["members"]), reverse=True)
    return [
        {
            "cluster_id": f"clu_{i + 1:03d}",
            "representative_label": cl["representative_label"],
            "count": len(cl["members"]),
            "members": cl["members"],
        }
        for i, cl in enumerate(clusters)
    ]
