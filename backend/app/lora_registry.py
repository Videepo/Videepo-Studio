"""Dynamic local ComfyUI LoRA discovery & allowlist registry (Quality-first defaults).

Never downloads or executes external files: strictly reads ComfyUI's live
`/object_info/LoraLoaderModelOnly` inventory and reconciles it against operator-managed
metadata stored in `app_settings` (`h3_lora_registry`).
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

import httpx

from . import config, db

REGISTRY_SETTINGS_KEY = "h3_lora_registry"

MINIMAX_H3_LIGHTX2V_TURBO_LORA = "minimax_h3_LightX2V_Silver_ref2v_8step_50-50_fro0995_turbo_lora.safetensors"
MINIMAX_H3_PIKA_TURBO_LORA = "pika_h3_flex_ref2va_v1_bf16.safetensors"
MINIMAX_H3_COMBAT_LORA = "DaSiWa-MMH3-Motion-Combat-Reasoning_r128.safetensors"
MINIMAX_H3_CINEMATIC_LORA = "minimax_h3_cinematic_v1_pruned.safetensors"

# Verified built-in MiniMax H3 LoRA stack — Quality-first defaults!
BUILTIN_H3_LORAS: List[Dict[str, Any]] = [
    {
        "id": "lightx2v_silver_8s",
        "filename": MINIMAX_H3_LIGHTX2V_TURBO_LORA,
        "label": "LightX2V-Silver 8-step (Quality Default)",
        "model_family": "minimax_h3",
        "role": "turbo",
        "enabled": True,
        "builtin": True,
        "is_default_turbo": True,
        "default_sampler": "euler",
        "default_scheduler": "simple",
        "default_steps": 8,
        "default_shift_video": 10.0,
        "default_strength": 1.0,
        "notes": "Quality-first 8-step Euler turbo stack; crisp emissive lighting, fur/armor contrast, and stable motion.",
    },
    {
        "id": "pika_flex",
        "filename": MINIMAX_H3_PIKA_TURBO_LORA,
        "label": "Pika Flex 6-step (Speed Mode)",
        "model_family": "minimax_h3",
        "role": "turbo",
        "enabled": True,
        "builtin": True,
        "is_default_turbo": False,
        "default_sampler": "lcm",
        "default_scheduler": "manual_sigmas",
        "default_steps": 6,
        "default_shift_video": 12.0,
        "default_strength": 1.0,
        "notes": "Fast 6-step LCM fallback & calibrated LMS Repair pass turbo LoRA.",
    },
    {
        "id": "motion_combat",
        "filename": MINIMAX_H3_COMBAT_LORA,
        "label": "DaSiWa Motion Combat r128 (Action & Detail)",
        "model_family": "minimax_h3",
        "role": "quality",
        "enabled": True,
        "builtin": True,
        "is_default_turbo": False,
        "default_sampler": None,
        "default_scheduler": None,
        "default_steps": None,
        "default_shift_video": None,
        "default_strength": 0.40,
        "notes": "Sharpest action, combat, chase, and starship detail (single quality slot max; never stack >1).",
    },
    {
        "id": "cinematic_v1",
        "filename": MINIMAX_H3_CINEMATIC_LORA,
        "label": "Cinematic V1 Official (Filmic Atmosphere)",
        "model_family": "minimax_h3",
        "role": "quality",
        "enabled": True,
        "builtin": True,
        "is_default_turbo": False,
        "default_sampler": None,
        "default_scheduler": None,
        "default_steps": None,
        "default_shift_video": None,
        "default_strength": 0.45,
        "notes": "Warm filmic color grade and atmosphere for environments, establishing shots, and space scenes.",
    },
]

_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,200}\.safetensors$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(name: str) -> str:
    stem = name.rsplit(".", 1)[0].lower()
    slug = _SLUG_RE.sub("_", stem).strip("_")[:48]
    return slug or "custom_lora"


def _is_safe_lora_filename(filename: str) -> bool:
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        return False
    return bool(_SAFE_FILENAME_RE.match(filename))


def _load_stored_entries() -> Dict[str, Dict[str, Any]]:
    try:
        with db.db_conn() as conn:
            row = conn.execute(
                "SELECT value_json FROM app_settings WHERE key = ?",
                (REGISTRY_SETTINGS_KEY,),
            ).fetchone()
        if not row:
            return {}
        parsed = json.loads(row["value_json"] or "{}")
        items = parsed.get("entries") if isinstance(parsed, dict) else None
        if isinstance(items, list):
            out: Dict[str, Dict[str, Any]] = {}
            for item in items:
                if isinstance(item, dict) and _is_safe_lora_filename(str(item.get("filename") or "")):
                    out[str(item["filename"])] = item
            return out
    except Exception:
        pass
    return {}


def _save_stored_entries(entries_by_file: Dict[str, Dict[str, Any]]) -> None:
    payload = json.dumps({"entries": list(entries_by_file.values())})
    now = db.utc_now()
    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO app_settings (key, value_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
            """,
            (REGISTRY_SETTINGS_KEY, payload, now),
        )


def get_registered_h3_loras() -> List[Dict[str, Any]]:
    """Return built-in + persisted custom MiniMax H3 LoRA entries."""
    stored = _load_stored_entries()
    merged: List[Dict[str, Any]] = []
    seen_files: set[str] = set()

    for b in BUILTIN_H3_LORAS:
        fn = b["filename"]
        seen_files.add(fn)
        ov = stored.get(fn) or {}
        entry = {**b}
        for k in (
            "label",
            "role",
            "enabled",
            "is_default_turbo",
            "default_sampler",
            "default_scheduler",
            "default_steps",
            "default_shift_video",
            "default_strength",
            "notes",
        ):
            if k in ov and ov[k] is not None:
                entry[k] = ov[k]
        merged.append(entry)

    for fn, item in stored.items():
        if fn in seen_files:
            continue
        merged.append(
            {
                "id": str(item.get("id") or _slugify(fn)),
                "filename": fn,
                "label": str(item.get("label") or fn.rsplit(".", 1)[0]),
                "model_family": str(item.get("model_family") or "minimax_h3"),
                "role": str(item.get("role") or "unassigned"),
                "enabled": bool(item.get("enabled", False)),
                "builtin": False,
                "is_default_turbo": bool(item.get("is_default_turbo", False)),
                "default_sampler": item.get("default_sampler") or "euler",
                "default_scheduler": item.get("default_scheduler") or "simple",
                "default_steps": int(item.get("default_steps") or 8),
                "default_shift_video": float(item.get("default_shift_video") or 10.0),
                "default_strength": float(item.get("default_strength") or 0.45),
                "notes": str(item.get("notes") or ""),
            }
        )
    return merged


def get_default_turbo_lora_id() -> str:
    """Return the quality-first default turbo LoRA ID (defaults to lightx2v_silver_8s)."""
    for entry in get_registered_h3_loras():
        if entry.get("role") == "turbo" and entry.get("enabled") and entry.get("is_default_turbo"):
            return str(entry["id"])
    return "lightx2v_silver_8s"


def resolve_turbo_lora_spec(turbo_lora: Optional[str]) -> Dict[str, Any]:
    """
    Resolve a turbo LoRA slug or filename into its full execution spec:
    {id, filename, sampler, scheduler, steps, shift_video}.
    Defaults to Quality-first LightX2V-Silver 8-step.
    """
    raw = str(turbo_lora or "").strip()
    low = raw.lower()
    entries = [e for e in get_registered_h3_loras() if e.get("role") == "turbo" and e.get("enabled")]

    # Legacy alias normalization
    if low in ("pika", "pika_flex", "pika_h3_flex", "pika_6s", "legacy"):
        low = "pika_flex"
    elif not low or low in ("default", "quality", "lightx2v", "lightx2v_silver", "lightx2v_silver_8s"):
        low = get_default_turbo_lora_id() if not low or low in ("default", "quality") else "lightx2v_silver_8s"

    for e in entries:
        if low == str(e["id"]).lower() or raw == str(e["filename"]):
            return {
                "id": str(e["id"]),
                "filename": str(e["filename"]),
                "sampler": str(e.get("default_sampler") or "euler"),
                "scheduler": str(e.get("default_scheduler") or "simple"),
                "steps": max(4, min(12, int(e.get("default_steps") or 8))),
                "shift_video": float(e.get("default_shift_video") or 10.0),
            }

    # Built-in fallback if registry disabled all
    if low == "pika_flex":
        return {
            "id": "pika_flex",
            "filename": MINIMAX_H3_PIKA_TURBO_LORA,
            "sampler": "lcm",
            "scheduler": "manual_sigmas",
            "steps": 6,
            "shift_video": 12.0,
        }
    return {
        "id": "lightx2v_silver_8s",
        "filename": MINIMAX_H3_LIGHTX2V_TURBO_LORA,
        "sampler": "euler",
        "scheduler": "simple",
        "steps": 8,
        "shift_video": 10.0,
    }


def resolve_quality_lora_spec(quality_lora: Optional[str]) -> Optional[Dict[str, Any]]:
    """
    Resolve AT MOST ONE optional quality LoRA from enabled registry entries (or safe filename).
    Returns None when disabled / 'none'.
    """
    raw = str(quality_lora or "none").strip()
    low = raw.lower()
    if not raw or low in ("none", "off", "null"):
        return None
    if low in ("combat", "dasiwa_combat", "dasiwa_motion_combat"):
        low = "motion_combat"
    elif low in ("cinematic", "cinematic_official"):
        low = "cinematic_v1"

    for e in get_registered_h3_loras():
        if e.get("role") != "quality" or not e.get("enabled"):
            continue
        if low == str(e["id"]).lower() or raw == str(e["filename"]):
            return {
                "id": str(e["id"]),
                "filename": str(e["filename"]),
                "default_strength": float(e.get("default_strength") or 0.45),
            }

    # Direct safe filename fallback (for tests or explicitly specified files)
    if _is_safe_lora_filename(raw):
        return {"id": _slugify(raw), "filename": raw, "default_strength": 0.45}
    return None


def upsert_lora_entry(
    *,
    filename: str,
    role: str,
    enabled: bool,
    label: Optional[str] = None,
    is_default_turbo: Optional[bool] = None,
    default_sampler: Optional[str] = None,
    default_scheduler: Optional[str] = None,
    default_steps: Optional[int] = None,
    default_shift_video: Optional[float] = None,
    default_strength: Optional[float] = None,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    if not _is_safe_lora_filename(filename):
        raise ValueError(f"Invalid LoRA filename: {filename}")
    if role not in ("turbo", "quality", "unassigned"):
        raise ValueError(f"Invalid LoRA role: {role}")

    stored = _load_stored_entries()
    builtin_map = {b["filename"]: b for b in BUILTIN_H3_LORAS}
    base = {**(builtin_map.get(filename) or {}), **(stored.get(filename) or {})}
    entry_id = str(base.get("id") or _slugify(filename))
    updated = {
        "id": entry_id,
        "filename": filename,
        "label": (label or base.get("label") or filename.rsplit(".", 1)[0]).strip()[:100],
        "model_family": "minimax_h3",
        "role": role,
        "enabled": bool(enabled),
        "is_default_turbo": bool(is_default_turbo) if is_default_turbo is not None else bool(base.get("is_default_turbo", False)),
        "default_sampler": (default_sampler or base.get("default_sampler") or ("euler" if role == "turbo" else None)),
        "default_scheduler": (default_scheduler or base.get("default_scheduler") or ("simple" if role == "turbo" else None)),
        "default_steps": max(4, min(12, int(default_steps))) if default_steps is not None else (int(base["default_steps"]) if base.get("default_steps") else (8 if role == "turbo" else None)),
        "default_shift_video": round(max(4.0, min(20.0, float(default_shift_video))), 2) if default_shift_video is not None else (float(base["default_shift_video"]) if base.get("default_shift_video") else (10.0 if role == "turbo" else None)),
        "default_strength": round(max(0.0, min(1.5, float(default_strength))), 2) if default_strength is not None else float(base.get("default_strength") or (1.0 if role == "turbo" else 0.45)),
        "notes": (notes if notes is not None else str(base.get("notes") or "")).strip()[:300],
    }

    if updated["is_default_turbo"] and role == "turbo":
        # Clear default flag on all other turbo entries
        for b in BUILTIN_H3_LORAS:
            if b["filename"] != filename and b["role"] == "turbo":
                other = {**b, **(stored.get(b["filename"]) or {})}
                other["is_default_turbo"] = False
                stored[b["filename"]] = other
        for fn, it in stored.items():
            if fn != filename and it.get("role") == "turbo":
                it["is_default_turbo"] = False

    stored[filename] = updated
    _save_stored_entries(stored)
    return updated


async def discover_comfy_loras(comfy_url: Optional[str] = None) -> Dict[str, Any]:
    """
    Query ComfyUI `/object_info/LoraLoaderModelOnly` for installed `.safetensors` files
    and merge with our persisted MiniMax H3 LoRA registry. Never throws when offline.
    """
    eff_url = (comfy_url or config.DEFAULT_COMFY_URL or "").rstrip("/")
    installed_files: List[str] = []
    comfy_online = False
    error: Optional[str] = None

    if eff_url:
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                resp = await client.get(f"{eff_url}/object_info/LoraLoaderModelOnly")
                if resp.status_code == 200:
                    data = resp.json()
                    req = ((data.get("LoraLoaderModelOnly") or {}).get("input") or {}).get("required") or {}
                    ln = req.get("lora_name")
                    raw_list = ln[0] if isinstance(ln, list) and ln and isinstance(ln[0], list) else []
                    installed_files = [str(f) for f in raw_list if _is_safe_lora_filename(str(f))]
                    comfy_online = True
                else:
                    error = f"ComfyUI HTTP {resp.status_code}"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

    installed_set = set(installed_files)
    registered = get_registered_h3_loras()
    reg_by_file = {r["filename"]: r for r in registered}

    # Filter out non-H3 task LoRAs (FFP/Motion/Style/LMS/LTX) from unassigned discovery clutter
    reserved_internal = {
        "minimax_h3_motion_transfer_ffp_v1.0_ref2va.safetensors",
        "minimax_h3_motion_transfer_v1.0_ref2va.safetensors",
        "minimax_h3_style_transfer_v1.0_r64.safetensors",
        "minimax_h3_lms_v1.0_repair_alternative_fro99.safetensors",
        "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors",
        "ltx_2.3_22b_distilled_1.1_lora_dynamic_fro09_avg_rank_111_bf16.safetensors",
    }

    items: List[Dict[str, Any]] = []
    for entry in registered:
        items.append(
            {
                **entry,
                "installed": (entry["filename"] in installed_set) if comfy_online else None,
            }
        )

    unassigned: List[Dict[str, Any]] = []
    for fn in sorted(installed_files):
        if fn in reg_by_file or fn in reserved_internal:
            continue
        low = fn.lower()
        looks_h3 = any(tok in low for tok in ("h3", "minimax", "mmh3", "pika", "lightx2v", "dasiwa"))
        unassigned.append(
            {
                "id": _slugify(fn),
                "filename": fn,
                "label": fn.rsplit(".", 1)[0],
                "model_family": "minimax_h3" if looks_h3 else "unknown",
                "role": "unassigned",
                "enabled": False,
                "builtin": False,
                "is_default_turbo": False,
                "installed": True,
                "looks_h3": looks_h3,
                "default_sampler": "euler",
                "default_scheduler": "simple",
                "default_steps": 8,
                "default_shift_video": 10.0,
                "default_strength": 0.45,
                "notes": "Discovered in ComfyUI models/loras; tag role & enable to use in Inspector, Dojo, and Director.",
            }
        )

    return {
        "comfy_online": comfy_online,
        "error": error,
        "default_turbo_id": get_default_turbo_lora_id(),
        "max_quality_loras": 1,
        "loras": items,
        "discovered_unassigned": unassigned,
    }
