from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from . import config, vision

GROUNDING_DINO_MODEL_ID = os.environ.get("VIDEEPO_SOM_DETECTOR_MODEL", "IDEA-Research/grounding-dino-tiny").strip()
DEFAULT_OPEN_VOCAB_PHRASES: Tuple[str, ...] = (
    "robot",
    "dinosaur",
    "animal",
    "spider",
    "rat",
    "primate",
    "cheetah",
    "insect",
    "bird",
    "creature",
    "spaceship",
)

_SOM_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (255, 196, 0),    # amber
    (0, 224, 255),    # cyan
    (255, 86, 160),   # magenta
    (80, 240, 120),   # emerald
    (176, 120, 255),  # violet
    (255, 128, 64),   # orange
    (120, 190, 255),  # sky
    (255, 240, 80),   # yellow
)

_DET_LOCK = threading.Lock()
_DET_PROCESSOR: Any = None
_DET_MODEL: Any = None
_DET_LOAD_FAILED: bool = False


def _is_model_cached_locally() -> bool:
    """Check if GroundingDINO weights are already present in HF_HOME cache (zero network)."""
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    slug = "models--" + GROUNDING_DINO_MODEL_ID.replace("/", "--")
    hub_dir = hf_home / "hub" / slug / "snapshots"
    if hub_dir.is_dir():
        for snap in hub_dir.iterdir():
            if snap.is_dir() and any(snap.glob("*.safetensors")) or any(snap.glob("*.bin")):
                return True
    return False


def get_som_detector_status() -> Dict[str, Any]:
    """Return lightweight health/status summary for `/api/v1/system/health` (never triggers download)."""
    has_tf = False
    has_torch = False
    try:
        import importlib.util
        has_tf = importlib.util.find_spec("transformers") is not None
        has_torch = importlib.util.find_spec("torch") is not None
    except Exception:
        pass
    cached = _is_model_cached_locally()
    return {
        "model_id": GROUNDING_DINO_MODEL_ID,
        "runtime_available": bool(has_tf and has_torch),
        "model_cached": cached,
        "loaded_in_memory": _DET_MODEL is not None,
        "device": "cpu (0 VRAM)",
        "set_of_mark_enabled": bool(has_tf and has_torch and not config.VIDEEPO_OFFLINE),
    }


def _get_detector(allow_download: bool = True) -> Tuple[Any, Any]:
    """Lazy, thread-safe CPU GroundingDINO-Tiny loader (0 VRAM)."""
    global _DET_PROCESSOR, _DET_MODEL, _DET_LOAD_FAILED
    if _DET_PROCESSOR is not None and _DET_MODEL is not None:
        return _DET_PROCESSOR, _DET_MODEL
    if _DET_LOAD_FAILED:
        return None, None
    if config.VIDEEPO_OFFLINE and not _is_model_cached_locally():
        return None, None
    if not allow_download and not _is_model_cached_locally():
        return None, None

    with _DET_LOCK:
        if _DET_PROCESSOR is not None and _DET_MODEL is not None:
            return _DET_PROCESSOR, _DET_MODEL
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            local_only = bool(config.VIDEEPO_OFFLINE or not allow_download)
            proc = AutoProcessor.from_pretrained(GROUNDING_DINO_MODEL_ID, local_files_only=local_only)
            mdl = AutoModelForZeroShotObjectDetection.from_pretrained(
                GROUNDING_DINO_MODEL_ID,
                local_files_only=local_only,
            )
            mdl.eval()
            mdl.to("cpu")
            _DET_PROCESSOR = proc
            _DET_MODEL = mdl
            return _DET_PROCESSOR, _DET_MODEL
        except Exception:
            _DET_LOAD_FAILED = True
            return None, None


def nms_boxes(
    detections: Sequence[Dict[str, Any]],
    *,
    iou_threshold: float = 0.55,
    max_boxes: int = 8,
    drop_full_frame_area: float = 0.82,
) -> List[Dict[str, Any]]:
    """
    Standard Non-Maximum Suppression on normalized [0..1000] detections.
    Drops degenerate / full-frame background boxes and guarantees zero duplicate overlapping boxes.
    """
    valid: List[Dict[str, Any]] = []
    for d in detections:
        box = vision.sanitize_bbox_2d(d.get("bbox_2d"))
        if not box:
            continue
        area_frac = ((box[2] - box[0]) * (box[3] - box[1])) / 1_000_000.0
        if area_frac > drop_full_frame_area:
            continue
        item = dict(d)
        item["bbox_2d"] = box
        item["score"] = float(d.get("score") or 0.0)
        item["area_frac"] = round(area_frac, 4)
        valid.append(item)

    valid.sort(key=lambda x: x["score"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in valid:
        if any(vision.bbox_iou(cand["bbox_2d"], prev["bbox_2d"]) > iou_threshold for prev in kept):
            continue
        kept.append(cand)
        if len(kept) >= max_boxes:
            break
    # Assign deterministic 1-based Set-of-Mark IDs ordered left-to-right for natural VLM reading
    kept.sort(key=lambda x: (x["bbox_2d"][0], x["bbox_2d"][1]))
    for idx, item in enumerate(kept, start=1):
        item["mark_id"] = idx
    return kept


def detect_subjects_cpu(
    image_path: Path,
    *,
    query_phrases: Optional[Sequence[str]] = None,
    score_threshold: float = 0.24,
    text_threshold: float = 0.20,
    iou_threshold: float = 0.55,
    max_boxes: int = 8,
    max_dim: int = 640,
    allow_download: bool = True,
) -> List[Dict[str, Any]]:
    """
    Run local CPU GroundingDINO-Tiny (0 VRAM) to propose tight, non-overlapping
    normalized [0..1000] bounding boxes for characters, creatures, robots, and ships.
    """
    if not image_path.is_file():
        return []
    proc, mdl = _get_detector(allow_download=allow_download)
    if proc is None or mdl is None:
        return []

    phrases = [re.sub(r"[^a-z0-9\s\-]", "", p.lower()).strip() for p in (query_phrases or DEFAULT_OPEN_VOCAB_PHRASES)]
    phrases = [p for p in dict.fromkeys(phrases) if p]
    if not phrases:
        phrases = list(DEFAULT_OPEN_VOCAB_PHRASES)
    prompt_text = ". ".join(phrases) + "."

    try:
        import torch

        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
            orig_w, orig_h = rgb.size
            if max(orig_w, orig_h) > max_dim:
                sc = max_dim / float(max(orig_w, orig_h))
                rgb = rgb.resize((max(1, int(orig_w * sc)), max(1, int(orig_h * sc))), Image.Resampling.BILINEAR)
            rw, rh = rgb.size

        inputs = proc(images=rgb, text=prompt_text, return_tensors="pt")
        with torch.no_grad():
            outputs = mdl(**inputs)

        res = proc.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=score_threshold,
            text_threshold=text_threshold,
            target_sizes=[(rh, rw)],
        )[0]

        raw_dets: List[Dict[str, Any]] = []
        lbls = res.get("text_labels") if "text_labels" in res else res.get("labels", [])
        for box_t, score_t, lbl in zip(res["boxes"], res["scores"], lbls):
            x1, y1, x2, y2 = [float(v) for v in box_t.tolist()]
            nx1 = int(round(max(0.0, min(1000.0, x1 * 1000.0 / max(1, rw)))))
            ny1 = int(round(max(0.0, min(1000.0, y1 * 1000.0 / max(1, rh)))))
            nx2 = int(round(max(0.0, min(1000.0, x2 * 1000.0 / max(1, rw)))))
            ny2 = int(round(max(0.0, min(1000.0, y2 * 1000.0 / max(1, rh)))))
            raw_dets.append(
                {
                    "bbox_2d": [nx1, ny1, nx2, ny2],
                    "score": round(float(score_t), 3),
                    "detector_label": str(lbl or "").strip(),
                }
            )
        return nms_boxes(raw_dets, iou_threshold=iou_threshold, max_boxes=max_boxes)
    except Exception:
        return []


def _extract_target_phrases_and_hints(target: Dict[str, Any]) -> Tuple[List[str], Dict[str, bool]]:
    blob = f"{target.get('label') or ''} {target.get('description') or ''}".lower()
    hints = {
        "left": bool(re.search(r"\b(left|far left|left side)\b", blob)),
        "right": bool(re.search(r"\b(right|far right|right side)\b", blob)),
        "center": bool(re.search(r"\b(center|middle)\b", blob)),
        "foreground": bool(re.search(r"\b(foreground|front|bottom)\b", blob)),
    }
    keyword_map = [
        ("spider", "spider"),
        ("arachnid", "spider"),
        ("rat", "rat"),
        ("rodent", "rat"),
        ("dinosaur", "dinosaur"),
        ("raptor", "dinosaur"),
        ("t-rex", "dinosaur"),
        ("falcon", "bird"),
        ("hawk", "bird"),
        ("ape", "ape"),
        ("primate", "ape"),
        ("cheetah", "cheetah"),
        ("cat", "cheetah"),
        ("rhino", "rhinoceros"),
        ("wasp", "insect"),
        ("scorpion", "scorpion"),
        ("insect", "insect"),
        ("ship", "spaceship"),
        ("spacecraft", "spaceship"),
        ("cruiser", "spaceship"),
        ("robot", "robot"),
        ("mech", "robot"),
    ]
    found: List[str] = []
    for tok, phrase in keyword_map:
        if tok in blob and phrase not in found:
            found.append(phrase)
    if not found:
        found = ["creature", "robot", "animal"]
    return found, hints


def ground_targets_with_detector(
    image_path: Path,
    targets: Sequence[Dict[str, Any]],
    *,
    allow_download: bool = False,
) -> Dict[str, List[int]]:
    """
    Use local CPU GroundingDINO-Tiny to propose distinct, non-overlapping bounding boxes
    for a set of sighting targets, matching each target by species phrase + spatial hints.
    Returns `{target_id: [x1, y1, x2, y2]}` for high-confidence matches only.
    """
    if not image_path.is_file() or not targets:
        return {}
    all_phrases: List[str] = []
    per_target_meta: Dict[str, Tuple[List[str], Dict[str, bool]]] = {}
    for t in targets:
        tid = str(t["id"])
        phrases, hints = _extract_target_phrases_and_hints(t)
        per_target_meta[tid] = (phrases, hints)
        for p in phrases:
            if p not in all_phrases:
                all_phrases.append(p)

    dets = detect_subjects_cpu(
        image_path,
        query_phrases=all_phrases,
        score_threshold=0.23,
        iou_threshold=0.55,
        max_boxes=max(8, len(targets) * 2),
        allow_download=allow_download,
    )
    if not dets:
        return {}

    # Score every (target, detector_box) pair and perform greedy 1-to-1 assignment (zero collisions!)
    scored_pairs: List[Tuple[float, str, int]] = []
    for t in targets:
        tid = str(t["id"])
        phrases, hints = per_target_meta[tid]
        for d_idx, det in enumerate(dets):
            box = det["bbox_2d"]
            dlbl = (det.get("detector_label") or "").lower()
            sc = float(det.get("score") or 0.0)
            phrase_hit = any(p in dlbl for p in phrases)
            score = sc + (0.35 if phrase_hit else 0.0)
            cx = 0.5 * (box[0] + box[2])
            cy = 0.5 * (box[1] + box[3])
            if hints["left"]:
                score += 0.25 if cx < 480 else -0.25
            if hints["right"]:
                score += 0.25 if cx > 520 else -0.25
            if hints["center"]:
                score += 0.15 if 300 <= cx <= 700 else -0.10
            if hints["foreground"]:
                score += 0.12 if cy > 480 else -0.08
            if score >= 0.42:
                scored_pairs.append((score, tid, d_idx))

    scored_pairs.sort(key=lambda x: x[0], reverse=True)
    assigned: Dict[str, List[int]] = {}
    used_det_idxs: set[int] = set()
    for _score, tid, d_idx in scored_pairs:
        if tid in assigned or d_idx in used_det_idxs:
            continue
        cand_box = dets[d_idx]["bbox_2d"]
        if any(vision.bbox_iou(cand_box, prev) > 0.65 for prev in assigned.values()):
            continue
        assigned[tid] = cand_box
        used_det_idxs.add(d_idx)
    return assigned


def render_som_annotated_image(
    image_path: Path,
    detections: Sequence[Dict[str, Any]],
    out_path: Path,
) -> Path:
    """
    Draw crisp numbered Set-of-Mark boxes (`[1]`, `[2]`, `[3]`, ...) onto a copy of `image_path`
    so a VLM (Qwen3-VL) can identify each numbered region without ever guessing pixel coordinates.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        draw = ImageDraw.Draw(rgb)
        try:
            font = ImageFont.truetype("arial.ttf", max(14, int(min(w, h) * 0.026)))
        except Exception:
            font = ImageFont.load_default()

        for idx, det in enumerate(detections):
            box = vision.sanitize_bbox_2d(det.get("bbox_2d"))
            if not box:
                continue
            mark_id = int(det.get("mark_id") or (idx + 1))
            color = _SOM_COLORS[(mark_id - 1) % len(_SOM_COLORS)]
            x1 = int(round(box[0] * w / 1000.0))
            y1 = int(round(box[1] * h / 1000.0))
            x2 = int(round(box[2] * w / 1000.0))
            y2 = int(round(box[3] * h / 1000.0))
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            tag = f"[{mark_id}]"
            tb = draw.textbbox((0, 0), tag, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            by1 = max(0, y1 - th - 6)
            draw.rectangle([x1, by1, x1 + tw + 10, by1 + th + 6], fill=color)
            draw.text((x1 + 5, by1 + 2), tag, fill=(10, 12, 18), font=font)

        rgb.save(out_path, format="PNG")
    return out_path
