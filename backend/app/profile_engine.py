"""
Declarative Profiles, Named Export Presets (Base -> Episode -> Character Overrides),
YAML Sync, and CFR/Audio-Sync/SHA-256 Export Manifest Verification (Phase 1).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config, db, media

try:
    import yaml  # type: ignore
except Exception:
    yaml = None


PROFILES_DIR = config.VIDEEPO_ROOT / "profiles"
EXPORTS_DIR = config.DB_PATH.parent / "exports"

OVERRIDABLE_EXPORT_FIELDS = (
    "resolution",
    "codec",
    "crf",
    "fps_mode",
    "audio_codec",
    "destination_dir",
    "verify_checksum",
)


def ensure_default_export_presets(conn: sqlite3.Connection) -> None:
    """Seed baseline named export presets if none exist yet."""
    cnt = conn.execute("SELECT COUNT(*) AS n FROM export_presets WHERE scope_type = 'base'").fetchone()["n"]
    if cnt > 0:
        return
    now = db.utc_now()
    defaults = [
        {
            "id": "exp_master_1080p",
            "name": "master_1080p",
            "scope_type": "base",
            "scope_id": "",
            "resolution": "1920x1080",
            "codec": "h264",
            "crf": 16,
            "fps_mode": "cfr",
            "audio_codec": "aac",
            "destination_dir": str(EXPORTS_DIR / "master_1080p"),
            "verify_checksum": 1,
            "is_default": 1,
        },
        {
            "id": "exp_master_4k_prores",
            "name": "master_4k_prores",
            "scope_type": "base",
            "scope_id": "",
            "resolution": "3840x2160",
            "codec": "prores",
            "crf": 0,
            "fps_mode": "cfr",
            "audio_codec": "pcm_s16le",
            "destination_dir": str(EXPORTS_DIR / "master_4k_prores"),
            "verify_checksum": 1,
            "is_default": 0,
        },
        {
            "id": "exp_web_720p_preview",
            "name": "web_720p_preview",
            "scope_type": "base",
            "scope_id": "",
            "resolution": "1280x720",
            "codec": "h264",
            "crf": 20,
            "fps_mode": "cfr",
            "audio_codec": "aac",
            "destination_dir": str(EXPORTS_DIR / "web_720p_preview"),
            "verify_checksum": 1,
            "is_default": 0,
        },
    ]
    for d in defaults:
        conn.execute(
            """
            INSERT INTO export_presets (
                id, name, scope_type, scope_id, parent_preset_id,
                resolution, codec, crf, fps_mode, audio_codec, destination_dir,
                verify_checksum, is_default, created_at, updated_at
            ) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT DO NOTHING
            """,
            (
                d["id"],
                d["name"],
                d["scope_type"],
                d["scope_id"],
                d["resolution"],
                d["codec"],
                d["crf"],
                d["fps_mode"],
                d["audio_codec"],
                d["destination_dir"],
                d["verify_checksum"],
                d["is_default"],
                now,
                now,
            ),
        )


def list_export_presets(conn: sqlite3.Connection, scope_type: Optional[str] = None) -> List[Dict[str, Any]]:
    ensure_default_export_presets(conn)
    if scope_type:
        rows = conn.execute(
            "SELECT * FROM export_presets WHERE scope_type = ? ORDER BY is_default DESC, name ASC",
            (scope_type,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM export_presets ORDER BY CASE scope_type WHEN 'base' THEN 0 WHEN 'episode' THEN 1 ELSE 2 END, is_default DESC, name ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def resolve_export_preset(
    conn: sqlite3.Connection,
    *,
    base_preset_id: Optional[str] = None,
    project_id: Optional[str] = None,
    character_form_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Deterministic 3-tier precedence resolver (V16):
      Base Export Preset (lowest) -> Episode Profile Override (middle) -> Character Profile Override (highest).
    Only non-null / non-empty override fields replace inherited values.
    """
    ensure_default_export_presets(conn)

    # 1. Base preset
    base_row = None
    if base_preset_id:
        base_row = conn.execute(
            "SELECT * FROM export_presets WHERE (id = ? OR name = ?) AND scope_type = 'base' LIMIT 1",
            (base_preset_id, base_preset_id),
        ).fetchone()
    if not base_row:
        base_row = conn.execute(
            "SELECT * FROM export_presets WHERE scope_type = 'base' ORDER BY is_default DESC, created_at ASC LIMIT 1"
        ).fetchone()
    if not base_row:
        raise RuntimeError("No base export preset available")

    effective: Dict[str, Any] = dict(base_row)
    provenance: Dict[str, str] = {f: f"base:{base_row['name']}" for f in OVERRIDABLE_EXPORT_FIELDS}
    applied_layers: List[Dict[str, str]] = [
        {"scope": "base", "id": base_row["id"], "name": base_row["name"]}
    ]

    # 2. Episode-level override (middle precedence)
    if project_id:
        ep_row = conn.execute(
            "SELECT * FROM export_presets WHERE scope_type = 'episode' AND scope_id = ? ORDER BY updated_at DESC LIMIT 1",
            (project_id,),
        ).fetchone()
        if ep_row:
            applied_layers.append({"scope": "episode", "id": ep_row["id"], "name": ep_row["name"]})
            for f in OVERRIDABLE_EXPORT_FIELDS:
                val = ep_row[f]
                if val is not None and val != "":
                    effective[f] = val
                    provenance[f] = f"episode:{ep_row['name']}"

    # 3. Character-level override (highest precedence)
    if character_form_id:
        ch_row = conn.execute(
            "SELECT * FROM export_presets WHERE scope_type = 'character' AND scope_id = ? ORDER BY updated_at DESC LIMIT 1",
            (character_form_id,),
        ).fetchone()
        if ch_row:
            applied_layers.append({"scope": "character", "id": ch_row["id"], "name": ch_row["name"]})
            for f in OVERRIDABLE_EXPORT_FIELDS:
                val = ch_row[f]
                if val is not None and val != "":
                    effective[f] = val
                    provenance[f] = f"character:{ch_row['name']}"

    return {
        "effective": {f: effective.get(f) for f in OVERRIDABLE_EXPORT_FIELDS},
        "base_preset_id": base_row["id"],
        "base_preset_name": base_row["name"],
        "applied_layers": applied_layers,
        "field_provenance": provenance,
    }


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_cfr_and_sync(video_path: Path) -> Dict[str, Any]:
    """Verify video/audio stream durations and CFR frame rate via ffprobe."""
    ffprobe = media.find_ffprobe()
    try:
        out = subprocess.check_output(
            [
                ffprobe,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_streams",
                "-show_format",
                str(video_path),
            ],
            stderr=subprocess.DEVNULL,
        )
        info = json.loads(out.decode("utf-8", errors="replace"))
        v_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
        a_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
        v_dur = float(v_stream.get("duration") or info.get("format", {}).get("duration") or 0.0) if v_stream else 0.0
        a_dur = float(a_stream.get("duration") or v_dur) if a_stream else v_dur
        av_drift_ms = round(abs(v_dur - a_dur) * 1000.0, 2)
        r_fps = v_stream.get("r_frame_rate") if v_stream else None
        avg_fps = v_stream.get("avg_frame_rate") if v_stream else None
        is_cfr = bool(r_fps and avg_fps and r_fps == avg_fps)
        return {
            "video_codec": v_stream.get("codec_name") if v_stream else None,
            "audio_codec": a_stream.get("codec_name") if a_stream else None,
            "width": int(v_stream.get("width") or 0) if v_stream else 0,
            "height": int(v_stream.get("height") or 0) if v_stream else 0,
            "r_frame_rate": r_fps,
            "avg_frame_rate": avg_fps,
            "is_cfr": is_cfr,
            "video_duration_sec": round(v_dur, 4),
            "audio_duration_sec": round(a_dur, 4),
            "av_sync_drift_ms": av_drift_ms,
            "av_sync_ok": av_drift_ms <= 60.0,
        }
    except Exception as exc:
        return {"probe_error": str(exc)[:200]}


def write_export_manifest(
    video_path: Path,
    *,
    project_id: str,
    resolved_preset: Dict[str, Any],
    merge_id: Optional[str] = None,
) -> Path:
    """Write `<video>.manifest.json` with SHA-256 checksum, CFR/audio-sync audit, and preset provenance."""
    manifest = {
        "schema_version": 1,
        "generated_at": db.utc_now(),
        "project_id": project_id,
        "merge_id": merge_id,
        "output_file": str(video_path),
        "file_size_bytes": video_path.stat().st_size if video_path.is_file() else 0,
        "sha256": compute_file_sha256(video_path) if video_path.is_file() else "",
        "media_verification": probe_cfr_and_sync(video_path) if video_path.is_file() else {},
        "resolved_preset": resolved_preset,
    }
    manifest_path = video_path.with_suffix(video_path.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def _format_transform_profile(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    out["anchors"] = db.parse_json_col(out.pop("anchors_json", "{}"), {})
    out["loras"] = db.parse_json_col(out.pop("loras_json", "{}"), {})
    out["beats"] = db.parse_json_col(out.pop("beats_json", "{}"), {})
    out["validation"] = db.parse_json_col(out.pop("validation_json", "{}"), {})
    out["export"] = db.parse_json_col(out.pop("export_json", "{}"), {})
    return out


def list_transform_profiles(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM transform_profiles ORDER BY is_default DESC, character_slug ASC, direction ASC, version DESC"
    ).fetchall()
    return [_format_transform_profile(dict(r)) for r in rows]


def export_profile_to_yaml(profile: Dict[str, Any]) -> Path:
    """Write a declarative transform_profile to `profiles/<slug>_<direction>_v<ver>.yaml`."""
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    slug = (profile.get("character_slug") or profile.get("name") or "profile").lower().replace(" ", "_")
    direction = (profile.get("direction") or "alternate_to_primary").lower()
    ver = int(profile.get("version") or 1)
    out_path = PROFILES_DIR / f"{slug}_{direction}_v{ver}.yaml"
    doc = {
        "id": profile["id"],
        "name": profile["name"],
        "character_form_id": profile.get("character_form_id"),
        "character_slug": slug,
        "direction": direction,
        "version": ver,
        "is_default": bool(profile.get("is_default")),
        "anchors": profile.get("anchors") or {},
        "loras": profile.get("loras") or {},
        "beats": profile.get("beats") or {},
        "validation": profile.get("validation") or {},
        "export": profile.get("export") or {},
    }
    if yaml is not None:
        text = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
    else:
        text = json.dumps(doc, indent=2)
    out_path.write_text(text, encoding="utf-8")
    return out_path


def sync_yaml_profiles_dir(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Two-way sync between SQLite `transform_profiles` and `./profiles/*.yaml`."""
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    exported = 0
    imported = 0

    # Export all DB profiles to YAML
    for p in list_transform_profiles(conn):
        yp = export_profile_to_yaml(p)
        if p.get("yaml_path") != str(yp):
            conn.execute("UPDATE transform_profiles SET yaml_path = ? WHERE id = ?", (str(yp), p["id"]))
        exported += 1

    # Import any YAML files not yet in DB
    for yf in sorted(PROFILES_DIR.glob("*.yaml")):
        try:
            raw = yf.read_text(encoding="utf-8")
            data = yaml.safe_load(raw) if yaml is not None else json.loads(raw)
            if not isinstance(data, dict) or not data.get("name"):
                continue
            pid = str(data.get("id") or f"tpf_{db.new_id()[:12]}")
            exists = conn.execute("SELECT id FROM transform_profiles WHERE id = ?", (pid,)).fetchone()
            if exists:
                continue
            now = db.utc_now()
            conn.execute(
                """
                INSERT INTO transform_profiles (
                    id, name, character_form_id, character_slug, direction, version,
                    anchors_json, loras_json, beats_json, validation_json, export_json,
                    yaml_path, is_default, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    str(data["name"]),
                    data.get("character_form_id"),
                    str(data.get("character_slug") or ""),
                    str(data.get("direction") or "alternate_to_primary"),
                    int(data.get("version") or 1),
                    json.dumps(data.get("anchors") or {}),
                    json.dumps(data.get("loras") or {}),
                    json.dumps(data.get("beats") or {}),
                    json.dumps(data.get("validation") or {}),
                    json.dumps(data.get("export") or {}),
                    str(yf),
                    1 if data.get("is_default") else 0,
                    now,
                    now,
                ),
            )
            imported += 1
        except Exception:
            continue

    return {"profiles_dir": str(PROFILES_DIR), "exported": exported, "imported": imported}
