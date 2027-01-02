from __future__ import annotations

import difflib
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image, ImageDraw, ImageFont

from . import db, embedder, style_catalog

VIEW_ANGLE_LABELS: Dict[str, str] = {
    "front": "FRONT",
    "three_quarter": "3/4 HERO",
    "side": "SIDE PROFILE",
    "back": "BACK VIEW",
    "closeup": "CLOSE-UP",
    "top": "TOP / DORSAL",
    "wide": "WIDE ESTABLISHING",
    "turnaround_sheet": "TURNAROUND",
    "action": "ACTION",
}

ENTITY_CATEGORIES = ("character", "ship", "base", "prop")

REQUIRED_SOURCE_ANGLES_BY_CATEGORY: Dict[str, List[str]] = {
    "character": ["front", "three_quarter", "side", "back", "closeup"],
    "ship": ["three_quarter", "side", "back", "top"],
    "base": ["wide", "three_quarter", "closeup"],
    "prop": ["front", "three_quarter", "side"],
}


def compute_source_coverage(entity_category: str, source_media: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute which required source-angle slots are covered vs missing for an entity form."""
    cat = (entity_category or "character").lower()
    required = list(REQUIRED_SOURCE_ANGLES_BY_CATEGORY.get(cat, REQUIRED_SOURCE_ANGLES_BY_CATEGORY["character"]))
    non_sheet_angles = {
        (m.get("view_angle") or "").lower()
        for m in source_media
        if not m.get("is_sheet") and (m.get("view_angle") or "").lower() != "turnaround_sheet"
    }
    covered = [a for a in required if a in non_sheet_angles]
    missing = [a for a in required if a not in non_sheet_angles]
    pct = int(round((len(covered) / float(max(1, len(required)))) * 100.0))
    return {
        "required_angles": required,
        "covered_angles": covered,
        "missing_angles": missing,
        "covered_count": len(covered),
        "required_count": len(required),
        "pct": pct,
    }


def get_form_style_settings(
    conn,
    form_row: Dict[str, Any],
    style_profile_id: Optional[str],
    default_style_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Return effective per-style metadata (target_description, geometry_mode, LoRAs) for a form."""
    fid = form_row["id"]
    sid = (style_profile_id or "").strip()
    if sid:
        srow = conn.execute(
            "SELECT * FROM character_form_styles WHERE form_id = ? AND style_profile_id = ?",
            (fid, sid),
        ).fetchone()
        if srow:
            return {
                "style_profile_id": sid,
                "target_description": srow["target_description"] or "",
                "geometry_mode": srow["geometry_mode"] or form_row.get("geometry_mode") or "silhouette_lock",
                "lora_flux_name": srow["lora_flux_name"],
                "lora_video_name": srow["lora_video_name"],
                "lora_trigger": srow["lora_trigger"] or "",
                "lora_strength": float(srow["lora_strength"] if srow["lora_strength"] is not None else 0.85),
                "has_override": True,
            }
    # Legacy default-style fallback (preserves 100% of existing single-style projects)
    if not sid or not default_style_id or sid == default_style_id:
        return {
            "style_profile_id": sid or default_style_id or "",
            "target_description": form_row.get("target_description") or "",
            "geometry_mode": form_row.get("geometry_mode") or "silhouette_lock",
            "lora_flux_name": form_row.get("lora_flux_name"),
            "lora_video_name": form_row.get("lora_video_name"),
            "lora_trigger": form_row.get("lora_trigger") or "",
            "lora_strength": float(form_row.get("lora_strength") if form_row.get("lora_strength") is not None else 0.85),
            "has_override": False,
        }
    # Non-default style without explicit overrides yet: never bleed Photoreal LoRAs or descriptions
    return {
        "style_profile_id": sid,
        "target_description": "",
        "geometry_mode": form_row.get("geometry_mode") or "silhouette_lock",
        "lora_flux_name": None,
        "lora_video_name": None,
        "lora_trigger": "",
        "lora_strength": 0.85,
        "has_override": False,
    }


def upsert_form_style_settings(
    conn,
    form_id: str,
    style_profile_id: str,
    patch: Dict[str, Any],
    *,
    default_style_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Upsert per-style metadata for a Character Form and mirror to legacy columns when default style."""
    frow = conn.execute("SELECT * FROM character_forms WHERE id = ?", (form_id,)).fetchone()
    if not frow:
        raise KeyError(f"Character form not found: {form_id}")
    cur = get_form_style_settings(conn, dict(frow), style_profile_id, default_style_id=default_style_id)
    now = db.utc_now()
    tgt_desc = (
        sanitize_target_description(patch["target_description"])
        if "target_description" in patch and patch["target_description"] is not None
        else cur["target_description"]
    )
    geo = patch["geometry_mode"] if patch.get("geometry_mode") else cur["geometry_mode"]
    l_flux = patch["lora_flux_name"] if "lora_flux_name" in patch else cur["lora_flux_name"]
    l_vid = patch["lora_video_name"] if "lora_video_name" in patch else cur["lora_video_name"]
    l_trig = (patch["lora_trigger"] or "").strip() if "lora_trigger" in patch else cur["lora_trigger"]
    l_str = float(patch["lora_strength"]) if "lora_strength" in patch and patch["lora_strength"] is not None else cur["lora_strength"]

    conn.execute(
        """
        INSERT INTO character_form_styles (
            form_id, style_profile_id, target_description, geometry_mode,
            lora_flux_name, lora_video_name, lora_trigger, lora_strength, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (form_id, style_profile_id) DO UPDATE SET
            target_description = EXCLUDED.target_description,
            geometry_mode = EXCLUDED.geometry_mode,
            lora_flux_name = EXCLUDED.lora_flux_name,
            lora_video_name = EXCLUDED.lora_video_name,
            lora_trigger = EXCLUDED.lora_trigger,
            lora_strength = EXCLUDED.lora_strength,
            updated_at = EXCLUDED.updated_at
        """,
        (form_id, style_profile_id, tgt_desc, geo, l_flux, l_vid, l_trig, l_str, now),
    )
    if default_style_id and style_profile_id == default_style_id:
        conn.execute(
            """
            UPDATE character_forms
            SET target_description = ?, geometry_mode = ?, lora_flux_name = ?,
                lora_video_name = ?, lora_trigger = ?, lora_strength = ?, updated_at = ?
            WHERE id = ?
            """,
            (tgt_desc, geo, l_flux, l_vid, l_trig, l_str, now, form_id),
        )
    return get_form_style_settings(conn, dict(frow), style_profile_id, default_style_id=default_style_id)


def resolve_effective_chunk_styles(
    conn,
    chunk_id: str,
    style_profile_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolve the 3-level style override cascade for a chunk:
      1. Scene style = explicit style_profile_id arg ?? chunk.style_profile_id ?? project.active_style_profile_id
      2. Per-character style = chunk_character_forms.style_profile_id ?? character_form.default_style_profile_id ?? scene_style
    """
    row = conn.execute(
        """
        SELECT c.id AS chunk_id, c.project_id, c.style_profile_id AS chunk_style_id,
               p.active_style_profile_id AS project_style_id, p.series_name
        FROM chunks c
        JOIN projects p ON p.id = c.project_id
        WHERE c.id = ?
        """,
        (chunk_id,),
    ).fetchone()
    if not row:
        return {
            "project_style_id": None,
            "scene_style_id": style_profile_id,
            "scene_style": None,
            "default_style_id": None,
            "char_style_by_form": {},
            "styles_by_id": {},
            "has_disjoint_styles": False,
            "use_char_sheets_default": True,
        }

    sname = get_project_series_name(conn, row["project_id"])
    default_active = ensure_default_style_profile(conn, sname, project_id=row["project_id"])
    sp_rows = conn.execute(
        "SELECT * FROM style_profiles WHERE series_name = ? ORDER BY is_default DESC, created_at ASC",
        (sname,),
    ).fetchall()
    styles_by_id: Dict[str, Dict[str, Any]] = {}
    default_style_id = default_active
    for sr in sp_rows:
        sd = dict(sr)
        sd["is_default"] = bool(sd.get("is_default", 0))
        sd["default_use_char_sheets"] = bool(sd.get("default_use_char_sheets", 1))
        sd["accent_color"] = sd.get("accent_color") or "#8b5cf6"
        styles_by_id[sd["id"]] = sd
        if sd["is_default"]:
            default_style_id = sd["id"]

    proj_style_id = row["project_style_id"] if row["project_style_id"] in styles_by_id else default_active
    chunk_style_id = row["chunk_style_id"] if row["chunk_style_id"] in styles_by_id else None
    explicit_id = style_profile_id if style_profile_id in styles_by_id else None
    scene_style_id = explicit_id or chunk_style_id or proj_style_id
    scene_style = styles_by_id.get(scene_style_id) if scene_style_id else None

    cf_rows = conn.execute(
        """
        SELECT ccf.form_id, ccf.style_profile_id AS ccf_style_id, cf.default_style_profile_id AS form_style_id
        FROM chunk_character_forms ccf
        JOIN character_forms cf ON cf.id = ccf.form_id
        WHERE ccf.chunk_id = ?
        ORDER BY ccf.slot ASC
        """,
        (chunk_id,),
    ).fetchall()
    char_style_by_form: Dict[str, Optional[str]] = {}
    for cfr in cf_rows:
        csid = (
            cfr["ccf_style_id"]
            if cfr["ccf_style_id"] in styles_by_id
            else (cfr["form_style_id"] if cfr["form_style_id"] in styles_by_id else scene_style_id)
        )
        char_style_by_form[cfr["form_id"]] = csid

    has_disjoint = any(csid and csid != scene_style_id for csid in char_style_by_form.values())
    use_sheets_def = bool(scene_style.get("default_use_char_sheets", True)) if scene_style else True
    return {
        "project_style_id": proj_style_id,
        "chunk_style_override_id": chunk_style_id,
        "scene_style_id": scene_style_id,
        "scene_style": scene_style,
        "default_style_id": default_style_id,
        "char_style_by_form": char_style_by_form,
        "styles_by_id": styles_by_id,
        "has_disjoint_styles": has_disjoint,
        "use_char_sheets_default": use_sheets_def,
    }


def ensure_default_style_profile(conn, series_name: str, project_id: Optional[str] = None) -> str:
    """Ensure the series has at least one default Target Style Profile and return the active profile ID."""
    sname = (series_name or "").strip() or "Default Series"
    rows = conn.execute(
        "SELECT id, is_default FROM style_profiles WHERE series_name = ? ORDER BY is_default DESC, created_at ASC",
        (sname,),
    ).fetchall()
    if rows:
        default_id = rows[0]["id"]
    else:
        default_id = db.new_id("sty")
        now = db.utc_now()
        conn.execute(
            """
            INSERT INTO style_profiles (
                id, series_name, name, description, prompt_prefix, neg_prompt,
                is_default, preset_key, default_use_char_sheets, accent_color, created_at, updated_at
            )
            VALUES (
                ?, ?, 'IMAX Photoreal (Default)', 'Default target art style profile for this series.',
                '', '', 1, 'imax_photoreal', 1, '#8b5cf6', ?, ?
            )
            """,
            (default_id, sname, now, now),
        )
    if project_id:
        prow = conn.execute("SELECT active_style_profile_id FROM projects WHERE id = ?", (project_id,)).fetchone()
        active_id = (prow["active_style_profile_id"] if prow else None) or ""
        valid_ids = {r["id"] for r in rows} | {default_id}
        if active_id in valid_ids:
            return active_id
        conn.execute("UPDATE projects SET active_style_profile_id = ? WHERE id = ?", (default_id, project_id))
    return default_id


def _load_font(size: int = 16):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def get_project_series_name(conn, project_id: str) -> str:
    row = conn.execute("SELECT name, series_name FROM projects WHERE id = ?", (project_id,)).fetchone()
    if not row:
        return "Default Series"
    sn = (row["series_name"] or "").strip()
    if sn and sn != "Default Series":
        return sn
    return sn or "Default Series"


def hydrate_series_characters(conn, project_id: str, style_profile_id: Optional[str] = None) -> Dict[str, Any]:
    """Return the full World & Cast Bible for the project's series, hydrated with categories, forms, source coverage, target style profiles, cast status, and triage counts."""
    series_name = get_project_series_name(conn, project_id)
    default_active_style = ensure_default_style_profile(conn, series_name, project_id=project_id)

    sp_rows = conn.execute(
        "SELECT * FROM style_profiles WHERE series_name = ? ORDER BY is_default DESC, created_at ASC",
        (series_name,),
    ).fetchall()
    style_profiles = []
    default_style_id = default_active_style
    for r in sp_rows:
        d = dict(r)
        d["is_default"] = bool(d.get("is_default", 0))
        d["default_use_char_sheets"] = bool(d.get("default_use_char_sheets", 1))
        d["accent_color"] = d.get("accent_color") or "#8b5cf6"
        if d["is_default"]:
            default_style_id = d["id"]
        style_profiles.append(d)
    active_style_id = style_profile_id if style_profile_id and any(s["id"] == style_profile_id for s in style_profiles) else default_active_style

    cast_rows = conn.execute(
        "SELECT form_id FROM project_cast WHERE project_id = ?",
        (project_id,),
    ).fetchall()
    active_cast: Set[str] = {r["form_id"] for r in cast_rows}

    char_rows = conn.execute(
        "SELECT * FROM characters WHERE series_name = ? ORDER BY name ASC",
        (series_name,),
    ).fetchall()
    char_ids = [r["id"] for r in char_rows]
    cat_by_char = {r["id"]: (r["entity_category"] or "character") for r in char_rows}

    forms_by_char: Dict[str, List[Dict[str, Any]]] = {cid: [] for cid in char_ids}
    if char_ids:
        ph = ",".join("?" for _ in char_ids)
        form_rows = conn.execute(
            f"""
            SELECT * FROM character_forms WHERE character_id IN ({ph})
            ORDER BY CASE form_type
                WHEN 'primary' THEN 0
                WHEN 'alternate' THEN 1
                WHEN 'creature' THEN 2
                WHEN 'transformation' THEN 3
                WHEN 'variant' THEN 4
                ELSE 5
            END, name ASC
            """,
            char_ids,
        ).fetchall()
        form_ids = [r["id"] for r in form_rows]

        media_by_form: Dict[str, List[Dict[str, Any]]] = {fid: [] for fid in form_ids}
        style_rows_by_form: Dict[str, Dict[str, Dict[str, Any]]] = {fid: {} for fid in form_ids}
        chunk_counts: Dict[str, int] = {fid: 0 for fid in form_ids}

        if form_ids:
            fph = ",".join("?" for _ in form_ids)
            m_rows = conn.execute(
                f"SELECT * FROM character_media WHERE form_id IN ({fph}) ORDER BY is_primary DESC, created_at DESC",
                form_ids,
            ).fetchall()
            for mr in m_rows:
                md = dict(mr)
                md["is_primary"] = bool(md.get("is_primary", 0))
                md["is_sheet"] = bool(md.get("is_sheet", 0))
                md.pop("embedding_json", None)
                media_by_form[md["form_id"]].append(md)

            cfs_rows = conn.execute(
                f"SELECT * FROM character_form_styles WHERE form_id IN ({fph})",
                form_ids,
            ).fetchall()
            for csr in cfs_rows:
                csd = dict(csr)
                style_rows_by_form[csd["form_id"]][csd["style_profile_id"]] = {
                    "style_profile_id": csd["style_profile_id"],
                    "target_description": csd.get("target_description") or "",
                    "geometry_mode": csd.get("geometry_mode") or "silhouette_lock",
                    "lora_flux_name": csd.get("lora_flux_name"),
                    "lora_video_name": csd.get("lora_video_name"),
                    "lora_trigger": csd.get("lora_trigger") or "",
                    "lora_strength": float(csd["lora_strength"] if csd.get("lora_strength") is not None else 0.85),
                    "has_override": True,
                }

            cnt_rows = conn.execute(
                f"""
                SELECT ccf.form_id, COUNT(DISTINCT ccf.chunk_id) AS n
                FROM chunk_character_forms ccf
                JOIN chunks c ON c.id = ccf.chunk_id
                WHERE c.project_id = ? AND ccf.form_id IN ({fph})
                GROUP BY ccf.form_id
                """,
                [project_id] + form_ids,
            ).fetchall()
            for cr in cnt_rows:
                chunk_counts[cr["form_id"]] = int(cr["n"])

        for fr in form_rows:
            fd = dict(fr)
            fid = fd["id"]
            ecat = cat_by_char.get(fd["character_id"], "character")
            all_m = media_by_form.get(fid, [])
            src_m = [m for m in all_m if m["bank"] == "source"]
            all_tgt_m = [m for m in all_m if m["bank"] == "target"]
            # Group target media & per-style metadata by style_profile_id so Character Views
            # can browse/edit any style without mutating the project's active style.
            counts_by_style: Dict[str, int] = {}
            target_media_by_style: Dict[str, List[Dict[str, Any]]] = {sp["id"]: [] for sp in style_profiles}
            for m in all_tgt_m:
                sid = m.get("style_profile_id") or default_style_id
                counts_by_style[sid] = counts_by_style.get(sid, 0) + 1
                target_media_by_style.setdefault(sid, []).append(m)

            style_settings_by_style: Dict[str, Dict[str, Any]] = {}
            explicit_map = style_rows_by_form.get(fid, {})
            for sp in style_profiles:
                spid = sp["id"]
                if spid in explicit_map:
                    style_settings_by_style[spid] = explicit_map[spid]
                elif spid == default_style_id:
                    style_settings_by_style[spid] = {
                        "style_profile_id": spid,
                        "target_description": fd.get("target_description") or "",
                        "geometry_mode": fd.get("geometry_mode") or "silhouette_lock",
                        "lora_flux_name": fd.get("lora_flux_name"),
                        "lora_video_name": fd.get("lora_video_name"),
                        "lora_trigger": fd.get("lora_trigger") or "",
                        "lora_strength": float(fd.get("lora_strength") if fd.get("lora_strength") is not None else 0.85),
                        "has_override": False,
                    }
                else:
                    style_settings_by_style[spid] = {
                        "style_profile_id": spid,
                        "target_description": "",
                        "geometry_mode": fd.get("geometry_mode") or "silhouette_lock",
                        "lora_flux_name": None,
                        "lora_video_name": None,
                        "lora_trigger": "",
                        "lora_strength": 0.85,
                        "has_override": False,
                    }

            # Filter target_media to the active Target Art Style profile (or character's pinned style if set)
            tgt_m = target_media_by_style.get(active_style_id, [])
            fd["source_style_notes"] = fd.get("source_style_notes") or ""
            fd["default_style_profile_id"] = fd.get("default_style_profile_id") or None
            fd["source_media"] = src_m
            fd["target_media"] = tgt_m
            fd["target_media_by_style"] = target_media_by_style
            fd["style_settings_by_style"] = style_settings_by_style
            fd["all_target_media_count"] = len(all_tgt_m)
            fd["target_counts_by_style"] = counts_by_style
            fd["source_coverage"] = compute_source_coverage(ecat, src_m)
            fd["primary_source_media"] = next((m for m in src_m if m["is_primary"]), src_m[0] if src_m else None)
            fd["primary_target_media"] = next((m for m in tgt_m if m["is_primary"]), tgt_m[0] if tgt_m else None)
            fd["in_active_cast"] = fid in active_cast
            fd["chunk_count"] = chunk_counts.get(fid, 0)
            forms_by_char[fd["character_id"]].append(fd)

    characters: List[Dict[str, Any]] = []
    for cr in char_rows:
        cd = dict(cr)
        cd["entity_category"] = cd.get("entity_category") or "character"
        cd["transformation_beats"] = parse_transformation_beats(cd.get("transformation_beats_json"))
        cd["forms"] = forms_by_char.get(cd["id"], [])
        cd["has_active_cast_form"] = any(f["in_active_cast"] for f in cd["forms"])
        characters.append(cd)

    unreviewed_row = conn.execute(
        "SELECT COUNT(*) AS n FROM character_sightings WHERE project_id = ? AND triage_status = 'unreviewed'",
        (project_id,),
    ).fetchone()

    return {
        "series_name": series_name,
        "characters": characters,
        "style_profiles": style_profiles,
        "builtin_style_presets": style_catalog.list_builtin_presets(),
        "active_style_profile_id": active_style_id,
        "default_style_profile_id": default_style_id,
        "active_cast_form_ids": sorted(active_cast),
        "unreviewed_sightings_count": int(unreviewed_row["n"]) if unreviewed_row else 0,
        "duplicate_groups_count": len(_build_duplicate_groups(characters)),
    }


def ensure_media_embedding(conn, media_id: str, file_path: str) -> Optional[List[float]]:
    """
    Compute and cache a visual embedding (DINOv2-Small ONNX on CPU, or legacy HSV fallback)
    for a character_media row. Lazily upgrades legacy 292-dim vectors to 384-dim DINOv2
    whenever the active embedding model changes and the image file exists on disk.
    """
    active_model = embedder.active_embedding_model_id(allow_download=False)
    expected_dim = embedder.DINOV2_EMBED_DIM if active_model == embedder.DINOV2_MODEL_ID else embedder.LEGACY_EMBED_DIM
    row = conn.execute(
        "SELECT embedding_json, embedding_model FROM character_media WHERE id = ?",
        (media_id,),
    ).fetchone()
    if row and row["embedding_json"]:
        vec = db.parse_json_col(row["embedding_json"], None)
        stored_model = (row["embedding_model"] or "").strip()
        if isinstance(vec, list) and len(vec) == expected_dim:
            if stored_model != active_model:
                conn.execute(
                    "UPDATE character_media SET embedding_model = ? WHERE id = ?",
                    (active_model, media_id),
                )
            return vec
    p = Path(file_path)
    if not p.is_file():
        # Fall back to whatever cached vector exists if file is missing
        if row and row["embedding_json"]:
            vec = db.parse_json_col(row["embedding_json"], None)
            if isinstance(vec, list) and vec:
                return vec
        return None
    vec, used_model = embedder.compute_image_embedding_with_model(p, allow_download=True)
    if vec:
        conn.execute(
            "UPDATE character_media SET embedding_json = ?, embedding_model = ? WHERE id = ?",
            (json.dumps(vec), used_model, media_id),
        )
    return vec


def reindex_project_embeddings(conn, project_id: str, force: bool = False) -> Dict[str, Any]:
    """
    Recompute DINOv2-Small ONNX embeddings for all series character_media and unreviewed
    project character_sightings whose stored embedding_model differs from the active model.
    """
    series_name = get_project_series_name(conn, project_id)
    active_model = embedder.active_embedding_model_id(allow_download=True)

    media_rows = conn.execute(
        """
        SELECT cm.id, cm.file_path, cm.embedding_model
        FROM character_media cm
        JOIN character_forms cf ON cf.id = cm.form_id
        JOIN characters c ON c.id = cf.character_id
        WHERE c.series_name = ?
        """,
        (series_name,),
    ).fetchall()

    media_updated = 0
    for mr in media_rows:
        if not force and (mr["embedding_model"] or "") == active_model:
            continue
        p = Path(mr["file_path"] or "")
        if not p.is_file():
            continue
        vec, used_model = embedder.compute_image_embedding_with_model(p, allow_download=True)
        if vec:
            conn.execute(
                "UPDATE character_media SET embedding_json = ?, embedding_model = ? WHERE id = ?",
                (json.dumps(vec), used_model, mr["id"]),
            )
            media_updated += 1

    sighting_rows = conn.execute(
        """
        SELECT id, crop_path, embedding_model
        FROM character_sightings
        WHERE project_id = ? AND triage_status = 'unreviewed'
        """,
        (project_id,),
    ).fetchall()

    sightings_updated = 0
    for sr in sighting_rows:
        if not force and (sr["embedding_model"] or "") == active_model:
            continue
        p = Path(sr["crop_path"] or "")
        if not p.is_file():
            continue
        vec, used_model = embedder.compute_image_embedding_with_model(p, allow_download=True)
        if vec:
            conn.execute(
                "UPDATE character_sightings SET embedding_json = ?, embedding_model = ? WHERE id = ?",
                (json.dumps(vec), used_model, sr["id"]),
            )
            sightings_updated += 1

    return {
        "embedding_model": active_model,
        "series_name": series_name,
        "media_reindexed": media_updated,
        "sightings_reindexed": sightings_updated,
    }


def get_project_candidate_forms(conn, project_id: str) -> Tuple[List[Dict[str, Any]], Set[str]]:
    """
    Build the recognition candidate pool for Stage 1 (Retrieve) + Stage 2 (Verify).
    Prefers each form's Source Reference Bank (matching source CGI -> source CGI),
    gracefully falling back to Target Style Bank when Source Bank is empty.
    """
    series_name = get_project_series_name(conn, project_id)
    cast_rows = conn.execute(
        "SELECT form_id FROM project_cast WHERE project_id = ?",
        (project_id,),
    ).fetchall()
    active_cast = {r["form_id"] for r in cast_rows}

    form_rows = conn.execute(
        """
        SELECT cf.*, c.name AS character_name, c.faction, c.entity_category
        FROM character_forms cf
        JOIN characters c ON c.id = cf.character_id
        WHERE c.series_name = ?
        ORDER BY c.name ASC, cf.name ASC
        """,
        (series_name,),
    ).fetchall()

    candidates: List[Dict[str, Any]] = []
    for fr in form_rows:
        fd = dict(fr)
        fid = fd["id"]
        m_rows = conn.execute(
            "SELECT * FROM character_media WHERE form_id = ? ORDER BY is_primary DESC, created_at DESC",
            (fid,),
        ).fetchall()
        src_valid = [dict(m) for m in m_rows if m["bank"] == "source" and m["file_path"] and Path(m["file_path"]).is_file()]
        tgt_valid = [dict(m) for m in m_rows if m["bank"] == "target" and m["file_path"] and Path(m["file_path"]).is_file()]
        # Prefer multi-angle Source Sheet first when available, then primary Source Bank, then Target Bank fallback
        chosen_bank = src_valid if src_valid else tgt_valid
        if not chosen_bank:
            continue
        rep = next((m for m in chosen_bank if m.get("is_sheet")), None) or chosen_bank[0]
        embs: List[List[float]] = []
        for m in chosen_bank[:5]:
            v = ensure_media_embedding(conn, m["id"], m["file_path"])
            if v:
                embs.append(v)

        display_name = f"{fd['character_name']} — {fd['name']}"
        base_desc = fd.get("source_description") or fd.get("target_description") or display_name
        style_dna = (fd.get("source_style_notes") or "").strip()
        desc = f"{base_desc} | Source Art Style: {style_dna}" if style_dna else base_desc
        candidates.append(
            {
                "id": fid,  # form_id used in VLM contact sheet & recommendations
                "form_id": fid,
                "character_id": fd["character_id"],
                "character_name": fd["character_name"],
                "entity_category": fd.get("entity_category") or "character",
                "form_name": fd["name"],
                "form_type": fd["form_type"],
                "name": display_name,
                "file_path": rep["file_path"],
                "bank_used": rep["bank"],
                "is_sheet": bool(rep.get("is_sheet", 0)),
                "role": fd["form_type"],
                "description": desc,
                "source_style_notes": style_dna,
                "target_description": fd.get("target_description") or base_desc,
                "legacy_asset_id": fd.get("legacy_asset_id"),
                "embeddings": embs,
            }
        )
    return candidates, active_cast


def select_target_media_for_form(
    conn,
    form_id: str,
    detected_angle: Optional[str] = None,
    style_profile_id: Optional[str] = None,
    *,
    strict_style: bool = False,
    default_style_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Style- & Angle-Aware Target Sheet Selection (Stage C):
    Filters Target Bank to `style_profile_id` when supplied.
    When `strict_style=True` (used for non-default art styles such as Cel Anime or Arcane),
    never silently leaks a different style's sheet (e.g. IMAX Photoreal) into the render.
    """
    rows = conn.execute(
        "SELECT * FROM character_media WHERE form_id = ? ORDER BY is_primary DESC, created_at DESC",
        (form_id,),
    ).fetchall()
    all_tgt = [dict(r) for r in rows if r["bank"] == "target" and r["file_path"] and Path(r["file_path"]).is_file()]
    if style_profile_id:
        styled_tgt = [
            m for m in all_tgt
            if m.get("style_profile_id") == style_profile_id
            or (default_style_id and style_profile_id == default_style_id and not m.get("style_profile_id"))
        ]
        if strict_style:
            tgt = styled_tgt
        else:
            tgt = styled_tgt if styled_tgt else all_tgt
    else:
        tgt = all_tgt
    if tgt:
        singles = [m for m in tgt if not m.get("is_sheet") and (m.get("view_angle") or "").lower() != "turnaround_sheet"]
        if detected_angle:
            angle_norm = detected_angle.strip().lower()
            # 1) Prefer crisp single-angle view matching the exact shot angle over a tiny 6-panel grid
            for m in singles:
                if (m.get("view_angle") or "").lower() == angle_norm:
                    return m
            # 2) Closest single-angle neighbor fallback before falling back to multi-panel sheet
            neighbors = {
                "closeup": ("front", "three_quarter"),
                "front": ("three_quarter", "closeup"),
                "side": ("three_quarter",),
                "three_quarter": ("front", "side"),
                "top": ("three_quarter", "back"),
            }.get(angle_norm, ())
            for nb in neighbors:
                for m in singles:
                    if (m.get("view_angle") or "").lower() == nb:
                        return m
            for m in tgt:
                if (m.get("view_angle") or "").lower() == angle_norm:
                    return m
        for m in tgt:
            if m.get("is_primary"):
                return m
        for m in tgt:
            if m.get("view_angle") == "turnaround_sheet" or m.get("is_sheet"):
                return m
        return tgt[0]

    if strict_style:
        return None

    # Graceful fallback to Source Bank if user hasn't styled Target Sheet yet
    src = [dict(r) for r in rows if r["bank"] == "source" and r["file_path"] and Path(r["file_path"]).is_file()]
    return src[0] if src else None


_STUDIO_BOILERPLATE_PATTERNS = [
    re.compile(r"\bplanted solidly on the studio floor\s+with\b", re.IGNORECASE),
    re.compile(r"\bplanted solidly on the studio floor\b[^.;,]*", re.IGNORECASE),
    re.compile(r"\bstanding on (?:a |the )?(?:neutral |matte )?(?:dark[- ]?grey |grey )?studio floor\b[^.;,]*", re.IGNORECASE),
    re.compile(r"\bcinematic neutral matte dark[- ]?grey studio turnaround lighting\b[^.]*\.?", re.IGNORECASE),
    re.compile(r"\bneutral (?:matte )?(?:dark[- ]?grey |grey |light[- ]?grey )?studio (?:turnaround |backdrop |background )?(?:lighting|backdrop|background)\b[^.;,]*", re.IGNORECASE),
    re.compile(r"\b(?:on a |against a )?(?:plain |solid |clean |neutral |matte )?(?:dark[- ]?grey |grey |gray |white )?studio (?:backdrop|background)\b[^.;,]*", re.IGNORECASE),
    re.compile(r"\bturnaround (?:sheet|lighting|background|backdrop|pose)\b[^.;,]*", re.IGNORECASE),
    re.compile(r"\bno background scenery\b\.?", re.IGNORECASE),
    re.compile(r"\bno text\b[,.]?", re.IGNORECASE),
]


def reconcile_chunk_sightings(conn, chunk_id: str, *, rendered: bool = False) -> Dict[str, int]:
    """
    Automatically resolve moot `unreviewed` character_sightings on a chunk whenever the director
    manually updates its character tags or renders a video clip for it, so handled chunks
    never stay stuck in the Character Triage queue.
    """
    attached = [
        r["form_id"]
        for r in conn.execute(
            "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ?",
            (chunk_id,),
        ).fetchall()
    ]
    confirmed = 0
    ignored = 0
    if attached:
        ph = ",".join("?" for _ in attached)
        confirmed = conn.execute(
            f"""
            UPDATE character_sightings
            SET triage_status = 'confirmed', resolved_form_id = predicted_form_id
            WHERE chunk_id = ? AND triage_status = 'unreviewed' AND predicted_form_id IN ({ph})
            """,
            [chunk_id, *attached],
        ).rowcount
    if attached or rendered:
        ignored = conn.execute(
            """
            UPDATE character_sightings
            SET triage_status = 'ignored'
            WHERE chunk_id = ? AND triage_status = 'unreviewed'
            """,
            (chunk_id,),
        ).rowcount
    return {"confirmed": confirmed, "ignored": ignored}


def sanitize_target_description(desc: str) -> str:
    """Strip studio-floor / turnaround-lighting boilerplate from scene-injectable target descriptions."""
    text = (desc or "").strip()
    if not text:
        return ""
    # Replace "planted solidly on the studio floor with ..." -> "with ..."
    text = _STUDIO_BOILERPLATE_PATTERNS[0].sub("with", text)
    for pat in _STUDIO_BOILERPLATE_PATTERNS[1:]:
        text = pat.sub("", text)
    text = re.sub(r"\s*,\s*,+", ", ", text)
    text = re.sub(r"\s*;\s*;+", "; ", text)
    text = re.sub(r"\s*\.\s*\.+", ".", text)
    text = re.sub(r"\s+([,.;])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip(" ,;")
    return text


def anchor_identity_ids(analysis: dict | None, offset: int) -> set[str]:
    """Only accepted matches from the selected still, never the temporal cast."""
    if not analysis or analysis.get('status') != 'completed':
        return set()
    if analysis.get('scene_type') not in ('character_shot', 'vehicle_or_ship'):
        return set()
    matches = db.parse_json_col(analysis.get('recommended_sheets_json'), [])
    entrances = db.parse_json_col(analysis.get('mid_chunk_entrances_json'), [])
    # Exact identifiers/labels only. An entrance can be present at a reverse anchor.
    late = set()
    if offset == 0 and isinstance(entrances, list):
        late = {str(item[key]).strip().casefold() for item in entrances if isinstance(item, dict)
                for key in ('label', 'form_id', 'asset_id') if item.get(key)}
    allowed = set()
    for match in matches if isinstance(matches, list) else []:
        if not isinstance(match, dict) or match.get('anchor_offset') != offset:
            continue
        if match.get('status') not in ('accepted', 'auto_applied'):
            continue
        if any(str(match.get(key) or '').strip().casefold() in late for key in ('name', 'form_id', 'asset_id')):
            continue
        box = match.get('bbox_2d')
        if box is not None:
            parsed_box = _parse_bbox(box)
            if parsed_box is None:
                continue
            x1, y1, x2, y2 = parsed_box
            if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000 and (x2 - x1) * (y2 - y1) >= 60_000):
                continue
        identity = match.get('form_id') or match.get('asset_id')
        if isinstance(identity, str) and identity:
            allowed.add(identity)
    return allowed


def resolve_chunk_sheets_and_loras(
    conn,
    chunk_id: str,
    detected_angle: Optional[str] = None,
    style_profile_id: Optional[str] = None,
    *,
    anchor_offset: int | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """
    Resolve all attached Character Forms (primary) + Style Ref / legacy Assets on a chunk
    into unified ComfyUI reference dicts, FLUX.2 LoRAs, Video LoRAs, and LoRA trigger phrases.
    Automatically honors the project's active Target Art Style profile.
    """
    eff_styles = resolve_effective_chunk_styles(conn, chunk_id, style_profile_id=style_profile_id)
    scene_style_id = eff_styles.get("scene_style_id")
    default_style_id = eff_styles.get("default_style_id")
    styles_by_id = eff_styles.get("styles_by_id") or {}
    if not style_profile_id:
        style_profile_id = scene_style_id

    # If the effective scene style explicitly disables sheets (e.g. Strict Photoreal Restyle (No Sheets))
    # and no individual character form overrides that style, return empty sheets/LoRAs immediately.
    if not eff_styles.get("use_char_sheets_default", True) and not eff_styles.get("has_disjoint_styles", False):
        return [], [], [], []

    sheets: List[Dict[str, Any]] = []
    flux_loras: List[Dict[str, Any]] = []
    video_loras: List[Dict[str, Any]] = []
    triggers: List[str] = []
    seen_legacy_asset_ids: Set[str] = set()
    seen_paths: Set[str] = set()

    form_rows = conn.execute(
        """
        SELECT cf.*, ccf.style_profile_id AS chunk_form_style_id,
               c.name AS character_name, c.entity_category
        FROM chunk_character_forms ccf
        JOIN character_forms cf ON cf.id = ccf.form_id
        JOIN characters c ON c.id = cf.character_id
        WHERE ccf.chunk_id = ?
        ORDER BY ccf.slot ASC
        """,
        (chunk_id,),
    ).fetchall()

    # Build per-form detected camera angles from analysis recommendations, confirmed sightings, & scene prose
    from . import creator_quality

    angles_by_form: Dict[str, str] = {}
    bbox_area_by_form: Dict[str, float] = {}
    operator_assigned_ids: Set[str] = set()
    an_row = conn.execute(
        "SELECT status, scene_type, scene_description, recommended_sheets_json, mid_chunk_entrances_json "
        "FROM chunk_analyses WHERE chunk_id = ?",
        (chunk_id,),
    ).fetchone()
    # None preserves whole-clip behavior for video, cast management and analysis.
    allowed = anchor_identity_ids(db.row_to_dict(an_row), anchor_offset) if anchor_offset is not None else None
    scene_type_val = str(an_row["scene_type"] or "").strip().lower() if an_row else ""
    is_wide_env_shot = scene_type_val in ("space_or_fx", "empty_environment", "establishing")
    scene_angle_hint: Optional[str] = None
    if an_row:
        scene_angle_hint = creator_quality.infer_angle_from_text(an_row["scene_description"] or "")
        for rec in db.parse_json_col(an_row["recommended_sheets_json"], []):
            if isinstance(rec, dict):
                rfid = str(rec.get("form_id") or rec.get("asset_id") or "")
                if rfid and (
                    rec.get("operator_assigned") is True
                    or rec.get("reason") in ("Operator-assigned on current anchor", "Confirmed in Character Triage")
                ):
                    operator_assigned_ids.add(rfid)
                rang = str(rec.get("detected_angle") or "").strip().lower()
                if rfid and rang:
                    angles_by_form[rfid] = rang
                bb = rec.get("bbox_2d")
                if rfid and isinstance(bb, (list, tuple)) and len(bb) == 4:
                    try:
                        area = max(0.0, (float(bb[2]) - float(bb[0])) * (float(bb[3]) - float(bb[1]))) / 1_000_000.0
                        bbox_area_by_form[rfid] = max(bbox_area_by_form.get(rfid, 0.0), area)
                    except Exception:
                        pass

    s_rows = conn.execute(
        """
        SELECT COALESCE(resolved_form_id, predicted_form_id) AS fid, suggested_angle, bbox_json
        FROM character_sightings
        WHERE chunk_id = ? AND triage_status != 'rejected'
        ORDER BY CASE triage_status WHEN 'confirmed' THEN 0 ELSE 1 END, confidence DESC
        """,
        (chunk_id,),
    ).fetchall()
    for sr in s_rows:
        sfid = str(sr["fid"] or "")
        if sfid and sr["suggested_angle"] and sfid not in angles_by_form:
            angles_by_form[sfid] = str(sr["suggested_angle"]).strip().lower()
        bb = db.parse_json_col(sr["bbox_json"], None)
        if sfid and isinstance(bb, (list, tuple)) and len(bb) == 4:
            try:
                area = max(0.0, (float(bb[2]) - float(bb[0])) * (float(bb[3]) - float(bb[1]))) / 1_000_000.0
                bbox_area_by_form[sfid] = max(bbox_area_by_form.get(sfid, 0.0), area)
            except Exception:
                pass

    for fr in form_rows:
        fd = dict(fr)
        if fd.get("legacy_asset_id"):
            seen_legacy_asset_ids.add(fd["legacy_asset_id"])
        if allowed is not None and fd['id'] not in allowed:
            continue
        # Small-Subject Scale Guard: skip close-up character/vehicle reference images on wide
        # establishing/FX shots or tiny auto-detected subjects (<6% frame area) so close-up sheets
        # never hijack scale; preserve explicitly operator-assigned / triage-confirmed characters.
        f_area = bbox_area_by_form.get(fd["id"])
        if is_wide_env_shot or (
            fd["id"] not in operator_assigned_ids and f_area is not None and 0.0 < f_area < 0.06
        ):
            continue
        eff_form_angle = angles_by_form.get(fd["id"]) or detected_angle or scene_angle_hint
        eff_char_style_id = (
            fd.get("chunk_form_style_id")
            if fd.get("chunk_form_style_id") in styles_by_id
            else (
                fd.get("default_style_profile_id")
                if fd.get("default_style_profile_id") in styles_by_id
                else style_profile_id
            )
        )
        eff_char_sp = styles_by_id.get(eff_char_style_id) if eff_char_style_id else None
        if eff_char_sp and not eff_char_sp.get("default_use_char_sheets", True):
            continue
        strict_for_form = bool(eff_char_style_id and default_style_id and eff_char_style_id != default_style_id)
        f_style_cfg = get_form_style_settings(conn, fd, eff_char_style_id, default_style_id=default_style_id)
        med = select_target_media_for_form(
            conn,
            fd["id"],
            detected_angle=eff_form_angle,
            style_profile_id=eff_char_style_id,
            strict_style=strict_for_form,
            default_style_id=default_style_id,
        )
        if med and med.get("file_path"):
            fp = med["file_path"]
            seen_paths.add(fp)
            sheets.append(
                {
                    "id": fd["id"],
                    "form_id": fd["id"],
                    "name": f"{fd['character_name']} ({fd['name']})",
                    "file_path": fp,
                    "description": sanitize_target_description(f_style_cfg.get("target_description") or "")
                    or fd.get("source_description")
                    or f"{fd['character_name']} ({fd['name']})",
                    "is_sheet": bool(med.get("is_sheet", 0)) or med.get("view_angle") == "turnaround_sheet",
                    "role": fd.get("form_type", "character"),
                    "view_angle": med.get("view_angle", "turnaround_sheet"),
                    "geometry_mode": str(f_style_cfg.get("geometry_mode") or "silhouette_lock"),
                    "style_profile_id": eff_char_style_id,
                    "style_name": (eff_char_sp or {}).get("name") or "",
                    "style_prompt_prefix": (eff_char_sp or {}).get("prompt_prefix") or "",
                    "is_disjoint_style": bool(eff_char_style_id and scene_style_id and eff_char_style_id != scene_style_id),
                }
            )
        trig = (f_style_cfg.get("lora_trigger") or "").strip()
        if trig and trig not in triggers:
            triggers.append(trig)
        strength = float(f_style_cfg.get("lora_strength") or 0.85)
        if (f_style_cfg.get("lora_flux_name") or "").strip():
            flux_loras.append({"lora_name": f_style_cfg["lora_flux_name"].strip(), "strength": strength, "trigger": trig})
        if (f_style_cfg.get("lora_video_name") or "").strip():
            video_loras.append({"lora_name": f_style_cfg["lora_video_name"].strip(), "strength": strength, "trigger": trig})

    # Include any non-character style_ref assets (or unmigrated legacy sheets ONLY when no
    # modern Character Bible forms are attached — prevents stale legacy character_sheet rows
    # like old hero_robot/scout_alt imports from poisoning modern-form chunks).
    has_modern_forms = bool(form_rows)
    asset_rows = conn.execute(
        """
        SELECT a.* FROM chunk_character_sheets ccs
        JOIN assets a ON a.id = ccs.asset_id
        WHERE ccs.chunk_id = ?
        ORDER BY ccs.slot ASC
        """,
        (chunk_id,),
    ).fetchall()
    for ar in asset_rows:
        ad = dict(ar)
        if allowed is not None and ad.get('kind') != 'style_ref' and ad['id'] not in allowed:
            continue
        if has_modern_forms and (ad.get("kind") or "") == "character_sheet":
            continue
        if ad["id"] in seen_legacy_asset_ids or ad.get("file_path") in seen_paths:
            continue
        if ad.get("file_path") and Path(ad["file_path"]).is_file():
            sheets.append(ad)
            seen_paths.add(ad["file_path"])

    # Auto-attach active Series Style LoRA for FLUX.2 episode keyframes, chained anchors, and Dojo trials.
    # Character-LoRA Environment Guard: bypass character-trained series_style LoRA on non-character
    # wide/FX/empty-environment shots OR when a non-default art style (e.g. Cel Anime / Arcane) is active.
    _is_default_scene_style = not scene_style_id or not default_style_id or scene_style_id == default_style_id
    srow_proj = (
        conn.execute(
            """
            SELECT p.series_name, p.name AS project_name
            FROM chunks c JOIN projects p ON p.id = c.project_id
            WHERE c.id = ?
            """,
            (chunk_id,),
        ).fetchone()
        if _is_default_scene_style and (allowed is None or allowed) and not (is_wide_env_shot and not sheets)
        else None
    )
    if srow_proj:
        series_nm = (srow_proj["series_name"] or "").strip()
        if series_nm:
            sl = conn.execute(
                """
                SELECT lora_name, lora_path, trigger_word, strength
                FROM series_lora_adapters
                WHERE lower(series_name) = lower(?) AND status = 'active' AND lora_type = 'series_style'
                ORDER BY updated_at DESC LIMIT 1
                """,
                (series_nm,),
            ).fetchone()
            if sl:
                lname = (sl["lora_name"] or "").strip() or (Path(sl["lora_path"]).name if sl["lora_path"] else "")
                if lname and not any(x["lora_name"] == lname for x in flux_loras):
                    strig = (sl["trigger_word"] or "").strip()
                    flux_loras.append({
                        "lora_name": lname,
                        "strength": float(sl["strength"] or 0.50),
                        "trigger": strig,
                    })
                    if strig and strig not in triggers:
                        triggers.append(strig)

    return sheets, flux_loras, video_loras, triggers


def assemble_sheet_collage(
    media_items: List[Dict[str, Any]],
    title: str,
    out_path: Path,
    subtitle: str = "",
) -> Path:
    """
    Zero-GPU Pillow turnaround/reference sheet stitcher.
    Arranges up to 6 views cleanly onto a neutral studio canvas with crisp view labels.
    """
    valid = [m for m in media_items if m.get("file_path") and Path(m["file_path"]).is_file()][:6]
    if not valid:
        raise ValueError("No valid images available to stitch into a sheet")

    count = len(valid)
    cols = min(3, count) if count >= 3 else max(1, count)
    rows = (count + cols - 1) // cols

    cell_w = 520
    label_h = 34
    img_h = 440
    cell_h = label_h + img_h
    pad = 16
    top_banner = 56

    canvas_w = cols * cell_w + (cols + 1) * pad
    canvas_h = top_banner + rows * cell_h + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 27, 36))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(22)
    sub_font = _load_font(14)
    lbl_font = _load_font(15)

    draw.rectangle([0, 0, canvas_w, top_banner], fill=(16, 19, 28))
    draw.text((pad, 12), title, fill=(242, 246, 255), font=title_font)
    if subtitle:
        draw.text((pad, 36), subtitle, fill=(148, 163, 194), font=sub_font)

    for idx, item in enumerate(valid):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = top_banner + pad + r * (cell_h + pad)

        draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=(14, 16, 22), outline=(62, 74, 102), width=2)
        draw.rectangle([x0, y0, x0 + cell_w, y0 + label_h], fill=(34, 42, 64))
        angle = str(item.get("view_angle") or "three_quarter")
        badge = VIEW_ANGLE_LABELS.get(angle, angle.upper())
        draw.text((x0 + 10, y0 + 8), f"[{idx + 1}] {badge}", fill=(226, 236, 255), font=lbl_font)

        with Image.open(item["file_path"]) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((cell_w - 10, img_h - 10), Image.Resampling.LANCZOS)
            iw, ih = rgb.size
            px = x0 + (cell_w - iw) // 2
            py = y0 + label_h + (img_h - ih) // 2
            canvas.paste(rgb, (px, py))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.png")
    canvas.save(tmp, format="PNG")
    tmp.replace(out_path)
    return out_path


def export_lora_dataset_zip(conn, form_id: str, out_zip_path: Path) -> Tuple[Path, int]:
    """
    Stage D: Package approved Target Bank images + Kohya/ai-toolkit compatible `.txt` captions
    into a clean ZIP dataset ready for local FLUX.2 / LTX-2.3 / Wan LoRA training.
    """
    row = conn.execute(
        """
        SELECT cf.*, c.name AS character_name, c.series_name
        FROM character_forms cf
        JOIN characters c ON c.id = cf.character_id
        WHERE cf.id = ?
        """,
        (form_id,),
    ).fetchone()
    if not row:
        raise ValueError("Character form not found")
    fd = dict(row)

    media_rows = conn.execute(
        "SELECT * FROM character_media WHERE form_id = ? AND bank = 'target' ORDER BY is_primary DESC, created_at ASC",
        (form_id,),
    ).fetchall()
    all_tgt = [dict(r) for r in media_rows if r["file_path"] and Path(r["file_path"]).is_file()]
    if not all_tgt:
        raise ValueError("No Target Style Bank images available to export for LoRA training")

    # Prefer individual angle views over stitched multi-panel sheets when available
    singles = [m for m in all_tgt if not m.get("is_sheet") and m.get("view_angle") != "turnaround_sheet"]
    chosen = singles if singles else all_tgt

    trigger = (fd.get("lora_trigger") or "").strip()
    if not trigger:
        slug = "".join(ch if ch.isalnum() else "_" for ch in f"{fd['character_name']}_{fd['name']}".lower()).strip("_")
        trigger = f"vdp_{slug}"

    desc = (fd.get("target_description") or f"{fd['character_name']} ({fd['name']})").strip()
    astra_captions = db.parse_json_col(fd.get("lora_captions_json"), {})
    if not isinstance(astra_captions, dict):
        astra_captions = {}
    out_zip_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = {
        "form_id": form_id,
        "character_name": fd["character_name"],
        "form_name": fd["name"],
        "series_name": fd["series_name"],
        "recommended_trigger": trigger,
        "image_count": len(chosen),
        "astra_captions_used": bool(astra_captions),
        "recommended_training_notes": (
            "Train with ai-toolkit or kohya_ss (FLUX.2 / LTX-2.3 LoRA, rank 16-32, 800-1500 steps). "
            "Drop the resulting .safetensors file into ComfyUI models/loras and bind its filename in Videepo's Character LoRA panel."
        ),
        "samples": [],
    }

    with zipfile.ZipFile(out_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, m in enumerate(chosen, start=1):
            src_p = Path(m["file_path"])
            angle = str(m.get("view_angle") or "three_quarter")
            angle_phrase = angle.replace("_", " ")
            stem = f"{idx:03d}_{angle}"
            img_arc = f"{stem}.png"
            txt_arc = f"{stem}.txt"

            custom_cap = str(astra_captions.get(angle) or "").strip()
            if custom_cap:
                caption = custom_cap if trigger.lower() in custom_cap.lower() else f"{trigger}, {custom_cap}"
            else:
                caption = (
                    f"{trigger}, {angle_phrase} view of {fd['character_name']} ({fd['name']}), "
                    f"{desc}, photorealistic cinematic film still, crisp materials, neutral lighting"
                )
            # Normalize to clean PNG inside zip
            with Image.open(src_p) as im:
                import io
                buf = io.BytesIO()
                im.convert("RGB").save(buf, format="PNG")
                zf.writestr(img_arc, buf.getvalue())
            zf.writestr(txt_arc, caption)
            manifest["samples"].append({"image": img_arc, "caption": caption, "view_angle": angle})

        zf.writestr("dataset_info.json", json.dumps(manifest, indent=2))

    return out_zip_path, len(chosen)


# ---------------------------------------------------------------------------
# Stage E: Intelligent Character & Look Merge + Smart Duplicate Detection
# ---------------------------------------------------------------------------


def _norm_char_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (name or "").strip().lower()).strip()


def _norm_look_name(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", " ", (name or "").strip().lower()).strip()
    return s


def _char_name_similarity(a: str, b: str) -> float:
    na = _norm_char_name(a)
    nb = _norm_char_name(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    # Avoid falsely merging very short 2-3 char names unless exact
    if min(len(na), len(nb)) < 4:
        return 0.0
    return float(difflib.SequenceMatcher(None, na, nb).ratio())


def merge_forms(
    conn,
    target_form_id: str,
    source_form_ids: List[str],
    new_name: Optional[str] = None,
    new_form_type: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Intelligently combine one or more Looks/Accessories (`source_form_ids`) into `target_form_id`.
    Zero data loss: deduplicates media paths, preserves best primary sheets & richest descriptions,
    and safely re-points project_cast, chunk_character_forms, and character_sightings.
    """
    trow = conn.execute("SELECT * FROM character_forms WHERE id = ?", (target_form_id,)).fetchone()
    if not trow:
        raise ValueError(f"Target look/form not found: {target_form_id}")
    target = dict(trow)

    src_ids = [sid for sid in dict.fromkeys(source_form_ids) if sid and sid != target_form_id]
    if not src_ids:
        if new_name or new_form_type:
            sets, vals = [], []
            if new_name and new_name.strip():
                sets.append("name = ?")
                vals.append(new_name.strip())
            if new_form_type:
                sets.append("form_type = ?")
                vals.append(new_form_type)
            if sets:
                sets.append("updated_at = ?")
                vals.extend([db.utc_now(), target_form_id])
                conn.execute(f"UPDATE character_forms SET {', '.join(sets)} WHERE id = ?", vals)
        return {"target_form_id": target_form_id, "merged_form_ids": [], "media_moved": 0, "chunks_repointed": 0, "sightings_repointed": 0}

    existing_media = conn.execute(
        "SELECT id, bank, file_path, is_primary FROM character_media WHERE form_id = ?",
        (target_form_id,),
    ).fetchall()
    seen_paths: Set[str] = {str(r["file_path"]) for r in existing_media if r["file_path"]}
    has_primary_src = any(r["bank"] == "source" and int(r["is_primary"] or 0) == 1 for r in existing_media)
    has_primary_tgt = any(r["bank"] == "target" and int(r["is_primary"] or 0) == 1 for r in existing_media)

    best_src_desc = (target.get("source_description") or "").strip()
    best_tgt_desc = (target.get("target_description") or "").strip()
    lora_flux = target.get("lora_flux_name")
    lora_vid = target.get("lora_video_name")
    lora_trig = (target.get("lora_trigger") or "").strip()
    lora_caps = (target.get("lora_captions_json") or "{}").strip()

    media_moved = 0
    chunks_repointed = 0
    sightings_repointed = 0
    actually_merged: List[str] = []

    for sid in src_ids:
        srow = conn.execute("SELECT * FROM character_forms WHERE id = ?", (sid,)).fetchone()
        if not srow:
            continue
        src = dict(srow)
        actually_merged.append(sid)

        # Keep richest descriptions & non-empty LoRA bindings
        s_sd = (src.get("source_description") or "").strip()
        s_td = (src.get("target_description") or "").strip()
        if len(s_sd) > len(best_src_desc):
            best_src_desc = s_sd
        if len(s_td) > len(best_tgt_desc):
            best_tgt_desc = s_td
        if not lora_flux and src.get("lora_flux_name"):
            lora_flux = src["lora_flux_name"]
        if not lora_vid and src.get("lora_video_name"):
            lora_vid = src["lora_video_name"]
        if not lora_trig and (src.get("lora_trigger") or "").strip():
            lora_trig = src["lora_trigger"].strip()
        if (not lora_caps or lora_caps == "{}") and src.get("lora_captions_json") and src["lora_captions_json"] != "{}":
            lora_caps = src["lora_captions_json"]

        # 1) Migrate & deduplicate character_media
        sm_rows = conn.execute("SELECT * FROM character_media WHERE form_id = ?", (sid,)).fetchall()
        for sm in sm_rows:
            fp = str(sm["file_path"] or "")
            if fp and fp in seen_paths:
                conn.execute("DELETE FROM character_media WHERE id = ?", (sm["id"],))
                continue
            if fp:
                seen_paths.add(fp)
            is_p = int(sm["is_primary"] or 0)
            if sm["bank"] == "source":
                if has_primary_src:
                    is_p = 0
                elif is_p == 1:
                    has_primary_src = True
            else:
                if has_primary_tgt:
                    is_p = 0
                elif is_p == 1:
                    has_primary_tgt = True
            conn.execute(
                "UPDATE character_media SET form_id = ?, is_primary = ? WHERE id = ?",
                (target_form_id, is_p, sm["id"]),
            )
            media_moved += 1

        # 2) Migrate project_cast safely
        conn.execute(
            "INSERT INTO project_cast (project_id, form_id) SELECT project_id, ? FROM project_cast WHERE form_id = ? ON CONFLICT DO NOTHING",
            (target_form_id, sid),
        )
        conn.execute("DELETE FROM project_cast WHERE form_id = ?", (sid,))

        # 3) Migrate chunk_character_forms safely without duplicating a form on the same chunk
        ccf_rows = conn.execute(
            "SELECT chunk_id, slot FROM chunk_character_forms WHERE form_id = ?",
            (sid,),
        ).fetchall()
        for r in ccf_rows:
            cid, slot = r["chunk_id"], r["slot"]
            already = conn.execute(
                "SELECT 1 FROM chunk_character_forms WHERE chunk_id = ? AND form_id = ?",
                (cid, target_form_id),
            ).fetchone()
            if already:
                conn.execute("DELETE FROM chunk_character_forms WHERE chunk_id = ? AND slot = ?", (cid, slot))
            else:
                conn.execute(
                    "UPDATE chunk_character_forms SET form_id = ? WHERE chunk_id = ? AND slot = ?",
                    (target_form_id, cid, slot),
                )
                chunks_repointed += 1

        # 4) Re-point character_sightings (predicted & resolved)
        c1 = conn.execute(
            "UPDATE character_sightings SET predicted_form_id = ? WHERE predicted_form_id = ?",
            (target_form_id, sid),
        ).rowcount
        c2 = conn.execute(
            "UPDATE character_sightings SET resolved_form_id = ? WHERE resolved_form_id = ?",
            (target_form_id, sid),
        ).rowcount
        sightings_repointed += int(c1 or 0) + int(c2 or 0)

        # 5) Delete emptied source form
        conn.execute("DELETE FROM character_forms WHERE id = ?", (sid,))

    # Update surviving target form metadata
    final_name = (new_name or "").strip() or target["name"]
    final_type = new_form_type or target["form_type"]
    conn.execute(
        """
        UPDATE character_forms
        SET name = ?, form_type = ?, source_description = ?, target_description = ?,
            lora_flux_name = ?, lora_video_name = ?, lora_trigger = ?, lora_captions_json = ?,
            updated_at = ?
        WHERE id = ?
        """,
        (
            final_name,
            final_type,
            best_src_desc,
            best_tgt_desc,
            lora_flux,
            lora_vid,
            lora_trig,
            lora_caps or "{}",
            db.utc_now(),
            target_form_id,
        ),
    )

    return {
        "target_form_id": target_form_id,
        "merged_form_ids": actually_merged,
        "media_moved": media_moved,
        "chunks_repointed": chunks_repointed,
        "sightings_repointed": sightings_repointed,
    }


def merge_characters(
    conn,
    target_character_id: str,
    source_character_ids: List[str],
    new_name: Optional[str] = None,
    auto_combine_matching_looks: bool = True,
) -> Dict[str, Any]:
    """
    Merge one or more duplicate Characters into `target_character_id`.
    Distinct Looks (e.g. Primary vs Alternate (1)) stay as separate Looks under the single Character card,
    while duplicate Looks with matching names (e.g. Alternate (1) + Alternate (1)) automatically combine cleanly.
    """
    trow = conn.execute("SELECT * FROM characters WHERE id = ?", (target_character_id,)).fetchone()
    if not trow:
        raise ValueError(f"Target character not found: {target_character_id}")
    target = dict(trow)

    src_ids = [sid for sid in dict.fromkeys(source_character_ids) if sid and sid != target_character_id]
    faction = (target.get("faction") or "").strip()
    notes = (target.get("notes") or "").strip()

    merged_char_ids: List[str] = []
    forms_moved = 0
    for sid in src_ids:
        srow = conn.execute("SELECT * FROM characters WHERE id = ?", (sid,)).fetchone()
        if not srow:
            continue
        src = dict(srow)
        merged_char_ids.append(sid)
        if not faction and (src.get("faction") or "").strip():
            faction = src["faction"].strip()
        if (src.get("notes") or "").strip() and src["notes"].strip() not in notes:
            notes = f"{notes}\n{src['notes'].strip()}".strip() if notes else src["notes"].strip()
        rc = conn.execute(
            "UPDATE character_forms SET character_id = ?, updated_at = ? WHERE character_id = ?",
            (target_character_id, db.utc_now(), sid),
        ).rowcount
        forms_moved += int(rc or 0)
        conn.execute("DELETE FROM characters WHERE id = ?", (sid,))

    final_name = (new_name or "").strip() or target["name"]
    conn.execute(
        "UPDATE characters SET name = ?, faction = ?, notes = ?, updated_at = ? WHERE id = ?",
        (final_name, faction, notes, db.utc_now(), target_character_id),
    )

    combined_looks: List[Dict[str, Any]] = []
    if auto_combine_matching_looks:
        frows = conn.execute(
            """
            SELECT cf.*,
                   (SELECT COUNT(*) FROM chunk_character_forms ccf WHERE ccf.form_id = cf.id) AS chunk_cnt,
                   (SELECT COUNT(*) FROM character_media cm WHERE cm.form_id = cf.id AND cm.bank = 'target') AS tgt_cnt,
                   (SELECT COUNT(*) FROM character_media cm WHERE cm.form_id = cf.id) AS med_cnt
            FROM character_forms cf
            WHERE cf.character_id = ?
            """,
            (target_character_id,),
        ).fetchall()
        buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for fr in frows:
            fd = dict(fr)
            kind_bucket = "accessory" if fd.get("form_type") == "accessory" else "look"
            key = (_norm_look_name(fd["name"]), kind_bucket)
            buckets.setdefault(key, []).append(fd)

        for (_lname, _kb), group in buckets.items():
            if len(group) < 2:
                continue
            group.sort(
                key=lambda x: (
                    int(x.get("chunk_cnt") or 0),
                    int(x.get("tgt_cnt") or 0),
                    int(x.get("med_cnt") or 0),
                    len((x.get("target_description") or "").strip()),
                ),
                reverse=True,
            )
            survivor = group[0]
            dups = [g["id"] for g in group[1:]]
            res = merge_forms(conn, survivor["id"], dups)
            combined_looks.append({"look_name": survivor["name"], **res})

    return {
        "target_character_id": target_character_id,
        "name": final_name,
        "merged_character_ids": merged_char_ids,
        "forms_moved": forms_moved,
        "combined_looks": combined_looks,
    }


def move_form_to_character(
    conn,
    form_id: str,
    target_character_id: str,
    form_type: Optional[str] = None,
    new_name: Optional[str] = None,
) -> Dict[str, Any]:
    frow = conn.execute("SELECT * FROM character_forms WHERE id = ?", (form_id,)).fetchone()
    if not frow:
        raise ValueError(f"Character form not found: {form_id}")
    crow = conn.execute("SELECT id FROM characters WHERE id = ?", (target_character_id,)).fetchone()
    if not crow:
        raise ValueError(f"Target character not found: {target_character_id}")
    fd = dict(frow)
    final_type = form_type or fd["form_type"]
    final_name = (new_name or "").strip() or fd["name"]
    conn.execute(
        "UPDATE character_forms SET character_id = ?, form_type = ?, name = ?, updated_at = ? WHERE id = ?",
        (target_character_id, final_type, final_name, db.utc_now(), form_id),
    )
    return dict(conn.execute("SELECT * FROM character_forms WHERE id = ?", (form_id,)).fetchone())


def _build_duplicate_groups(chars: List[Dict[str, Any]], threshold: float = 0.80) -> List[Dict[str, Any]]:
    """Cluster hydrated Character dicts by exact/fuzzy name similarity and duplicate Looks."""
    n = len(chars)
    if n == 0:
        return []

    # Union-Find connected components on fuzzy character name similarity
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        for j in range(i + 1, n):
            if _char_name_similarity(chars[i]["name"], chars[j]["name"]) >= threshold:
                union(i, j)

    groups: Dict[int, List[Dict[str, Any]]] = {}
    for i, ch in enumerate(chars):
        groups.setdefault(find(i), []).append(ch)

    suggestions: List[Dict[str, Any]] = []
    for members in groups.values():
        # Check if either >=2 duplicate Character cards OR duplicate Look names inside 1 card
        all_forms = [f for m in members for f in m.get("forms", [])]
        look_buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for f in all_forms:
            kb = "accessory" if f.get("form_type") == "accessory" else "look"
            look_buckets.setdefault((_norm_look_name(f["name"]), kb), []).append(f)
        has_dup_looks = any(len(v) > 1 for v in look_buckets.values())
        if len(members) < 2 and not has_dup_looks:
            continue

        # Pick best canonical survivor: highest chunk usage -> most target media -> longest name
        def _char_score(c: Dict[str, Any]) -> Tuple[int, int, int, int]:
            c_chunks = sum(int(f.get("chunk_count") or 0) for f in c.get("forms", []))
            c_tgt = sum(len(f.get("target_media") or []) for f in c.get("forms", []))
            c_med = sum(len(f.get("source_media") or []) + len(f.get("target_media") or []) for f in c.get("forms", []))
            return (c_chunks, c_tgt, c_med, len((c.get("name") or "").strip()))

        ordered = sorted(members, key=_char_score, reverse=True)
        target_char = ordered[0]
        source_chars = ordered[1:]

        preview_looks: List[Dict[str, Any]] = []
        for (_ln, kb), fgroup in sorted(look_buckets.items(), key=lambda x: (0 if x[0][1] == "look" else 1, x[0][0])):
            total_media = sum(len(f.get("source_media") or []) + len(f.get("target_media") or []) for f in fgroup)
            total_chunks = sum(int(f.get("chunk_count") or 0) for f in fgroup)
            preview_looks.append(
                {
                    "name": fgroup[0]["name"],
                    "kind": kb,
                    "duplicate_count": len(fgroup),
                    "will_combine": len(fgroup) > 1,
                    "total_media": total_media,
                    "total_chunks": total_chunks,
                }
            )

        suggestions.append(
            {
                "recommended_name": target_char["name"],
                "target_character_id": target_char["id"],
                "source_character_ids": [c["id"] for c in source_chars],
                "member_count": len(members),
                "members": [
                    {
                        "id": c["id"],
                        "name": c["name"],
                        "forms": [
                            {
                                "id": f["id"],
                                "name": f["name"],
                                "form_type": f["form_type"],
                                "media_count": len(f.get("source_media") or []) + len(f.get("target_media") or []),
                                "chunk_count": int(f.get("chunk_count") or 0),
                            }
                            for f in c.get("forms", [])
                        ],
                    }
                    for c in ordered
                ],
                "resulting_looks": preview_looks,
            }
        )

    suggestions.sort(key=lambda x: x["recommended_name"].lower())
    return suggestions


def detect_duplicate_characters(conn, project_id: str, threshold: float = 0.80) -> List[Dict[str, Any]]:
    """
    Scan the project's series Character Bible for exact & fuzzy duplicate Character cards
    (e.g. Stingerox/Stingerok, Ironhorn/Ironhrn, Arachnox x3) as well as duplicate Looks
    inside a single Character card, and return actionable merge previews.
    """
    bible = hydrate_series_characters(conn, project_id)
    return _build_duplicate_groups(bible["characters"], threshold=threshold)


def _parse_bbox(raw: Any) -> Optional[List[int]]:
    if raw is None:
        return None
    val = raw
    if isinstance(raw, str):
        try:
            val = json.loads(raw)
        except Exception:
            return None
    if isinstance(val, (list, tuple)) and len(val) == 4:
        try:
            x1, y1, x2, y2 = [int(round(float(v))) for v in val]
            if x2 > x1 and y2 > y1:
                return [x1, y1, x2, y2]
        except Exception:
            return None
    return None


def _bbox_iou(b1: Optional[List[int]], b2: Optional[List[int]]) -> float:
    if not b1 or not b2:
        return 0.0
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / float(a1 + a2 - inter)


def _norm_words(text: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def load_triaged_chunk_sightings(conn, chunk_id: str) -> List[Dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT s.id, s.triage_status, s.predicted_form_id, s.resolved_form_id,
               s.label, s.bbox_json, s.full_frame_path, s.created_at,
               c.name AS character_name, f.name AS form_name
        FROM character_sightings s
        LEFT JOIN character_forms f ON f.id = s.resolved_form_id
        LEFT JOIN characters c ON c.id = f.character_id
        WHERE s.chunk_id = ? AND s.triage_status != 'unreviewed'
        ORDER BY s.created_at ASC
        """,
        (chunk_id,),
    ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["bbox"] = _parse_bbox(d.get("bbox_json"))
        out.append(d)
    return out


def is_sighting_covered_by_triaged(
    candidate_form_id: Optional[str],
    candidate_label: Optional[str],
    candidate_bbox: Optional[List[int]],
    triaged_rows: List[Dict[str, Any]],
    iou_threshold: float = 0.45,
) -> bool:
    """
    Return True if a candidate unreviewed sighting duplicates an already-triaged
    (confirmed, ignored, or rejected) sighting on the same chunk by resolved_form_id,
    resolved character name, exact label, or high spatial bbox IoU.
    """
    cand_norm = _norm_words(candidate_label)
    cand_padded = f" {cand_norm} " if cand_norm else ""

    for tr in triaged_rows:
        status = tr.get("triage_status")
        res_fid = tr.get("resolved_form_id")

        if status == "confirmed" and res_fid:
            if candidate_form_id and candidate_form_id == res_fid:
                return True
            char_norm = _norm_words(tr.get("character_name"))
            if len(char_norm) >= 3 and f" {char_norm} " in cand_padded:
                return True

        tr_label_norm = _norm_words(tr.get("label"))
        if cand_norm and tr_label_norm and cand_norm == tr_label_norm:
            return True

        if candidate_bbox and tr.get("bbox") and _bbox_iou(candidate_bbox, tr["bbox"]) >= iou_threshold:
            return True

    return False


def deduplicate_chunk_sightings(conn, chunk_id: str) -> Dict[str, int]:
    """
    Deduplicate stacked character_sightings on a single chunk:
      1. Keep 1 best confirmed sighting per resolved_form_id (preferring valid bbox + matching source_keyframe_path).
      2. Remove duplicate ignored/rejected sightings with identical label or IoU >= 0.65.
      3. Remove unreviewed sightings covered by any triaged sighting on the chunk, or duplicating another unreviewed sighting.
    """
    chunk_row = conn.execute(
        "SELECT source_keyframe_path FROM chunks WHERE id = ?",
        (chunk_id,),
    ).fetchone()
    src_kf = str(chunk_row["source_keyframe_path"] or "") if chunk_row else ""

    rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT s.*, c.name AS character_name, f.name AS form_name
            FROM character_sightings s
            LEFT JOIN character_forms f ON f.id = s.resolved_form_id
            LEFT JOIN characters c ON c.id = f.character_id
            WHERE s.chunk_id = ?
            ORDER BY s.created_at ASC
            """,
            (chunk_id,),
        ).fetchall()
    ]
    if not rows:
        return {"confirmed_removed": 0, "triaged_removed": 0, "unreviewed_removed": 0}

    for r in rows:
        r["bbox"] = _parse_bbox(r.get("bbox_json"))

    to_delete: List[str] = []
    confirmed_removed = 0
    triaged_removed = 0
    unreviewed_removed = 0

    # 1) Deduplicate confirmed sightings per resolved_form_id
    confirmed_by_form: Dict[str, List[Dict[str, Any]]] = {}
    other_confirmed: List[Dict[str, Any]] = []
    for r in rows:
        if r["triage_status"] == "confirmed":
            rfid = r.get("resolved_form_id")
            if rfid:
                confirmed_by_form.setdefault(rfid, []).append(r)
            else:
                other_confirmed.append(r)

    kept_triaged: List[Dict[str, Any]] = list(other_confirmed)
    for rfid, grp in confirmed_by_form.items():
        if len(grp) == 1:
            kept_triaged.append(grp[0])
            continue
        # Rank best survivor: has bbox > matches current chunk source_keyframe_path > earliest created_at
        grp_sorted = sorted(
            grp,
            key=lambda x: (
                0 if x["bbox"] is not None else 1,
                0 if (src_kf and str(x.get("full_frame_path") or "") == src_kf) else 1,
                str(x.get("created_at") or ""),
            ),
        )
        kept_triaged.append(grp_sorted[0])
        for dup in grp_sorted[1:]:
            to_delete.append(dup["id"])
            confirmed_removed += 1

    # 2) Deduplicate ignored / rejected sightings
    for r in rows:
        if r["triage_status"] not in ("ignored", "rejected"):
            continue
        r_norm = _norm_words(r.get("label"))
        is_dup = False
        for k in kept_triaged:
            if k["triage_status"] != r["triage_status"]:
                continue
            if r_norm and r_norm == _norm_words(k.get("label")):
                is_dup = True
                break
            if r["bbox"] and k.get("bbox") and _bbox_iou(r["bbox"], k["bbox"]) >= 0.65:
                is_dup = True
                break
        if is_dup:
            to_delete.append(r["id"])
            triaged_removed += 1
        else:
            kept_triaged.append(r)

    # 3) Remove unreviewed sightings covered by triaged sightings OR duplicating an earlier unreviewed sighting
    kept_unreviewed: List[Dict[str, Any]] = []
    for r in rows:
        if r["triage_status"] != "unreviewed":
            continue
        if is_sighting_covered_by_triaged(
            r.get("predicted_form_id"),
            r.get("label"),
            r["bbox"],
            kept_triaged,
        ):
            to_delete.append(r["id"])
            unreviewed_removed += 1
            continue
        r_norm = _norm_words(r.get("label"))
        dup_unrev = False
        for ku in kept_unreviewed:
            if r.get("predicted_form_id") and r.get("predicted_form_id") == ku.get("predicted_form_id"):
                dup_unrev = True
                break
            if r_norm and r_norm == _norm_words(ku.get("label")):
                dup_unrev = True
                break
            if r["bbox"] and ku.get("bbox") and _bbox_iou(r["bbox"], ku["bbox"]) >= 0.45:
                dup_unrev = True
                break
        if dup_unrev:
            to_delete.append(r["id"])
            unreviewed_removed += 1
        else:
            kept_unreviewed.append(r)

    if to_delete:
        ph = ",".join("?" for _ in to_delete)
        conn.execute(f"DELETE FROM character_sightings WHERE id IN ({ph})", to_delete)

    return {
        "confirmed_removed": confirmed_removed,
        "triaged_removed": triaged_removed,
        "unreviewed_removed": unreviewed_removed,
    }


def deduplicate_project_sightings(conn, project_id: str) -> Dict[str, int]:
    c_rows = conn.execute(
        "SELECT DISTINCT chunk_id FROM character_sightings WHERE project_id = ?",
        (project_id,),
    ).fetchall()
    totals = {"confirmed_removed": 0, "triaged_removed": 0, "unreviewed_removed": 0, "chunks_cleaned": 0}
    for cr in c_rows:
        res = deduplicate_chunk_sightings(conn, cr["chunk_id"])
        removed = res["confirmed_removed"] + res["triaged_removed"] + res["unreviewed_removed"]
        if removed > 0:
            totals["chunks_cleaned"] += 1
            totals["confirmed_removed"] += res["confirmed_removed"]
            totals["triaged_removed"] += res["triaged_removed"]
            totals["unreviewed_removed"] += res["unreviewed_removed"]
    return totals


# ---------------------------------------------------------------------------
# Character-Bound Transformation Choreography Beats (v0.9.5)
# ---------------------------------------------------------------------------

def next_alternate_look_name(existing_forms: Sequence[Any]) -> str:
    """Compute the next default numbered Alternate look name ('Alternate (1)', 'Alternate (2)', ...)."""
    taken: set[str] = set()
    max_alt_num = 0
    non_primary_count = 0
    for f in existing_forms or ():
        if isinstance(f, str):
            raw_name = f.strip()
            ftype = ""
        else:
            f_map = dict(f) if hasattr(f, "keys") else {}
            raw_name = str(f_map.get("name") or "").strip()
            ftype = str(f_map.get("form_type") or "").strip().lower()
        low = raw_name.lower()
        if low:
            taken.add(low)
        m = re.match(r"^alternate\s*\((\d+)\)$", raw_name, flags=re.IGNORECASE)
        if m:
            max_alt_num = max(max_alt_num, int(m.group(1)))
        if ftype not in ("accessory", "primary") and low != "primary":
            non_primary_count += 1
    n = max(1, max_alt_num + 1, non_primary_count + 1)
    while f"alternate ({n})" in taken:
        n += 1
    return f"Alternate ({n})"


TRANSFORMATION_DIRECTIONS: Tuple[str, str] = ("alternate_to_primary", "primary_to_alternate")

_TRANSFORMATION_BEAT_LIMITS: Dict[str, int] = {
    "summary": 300,
    "opening_beat": 420,
    "midpoint_beat": 420,
    "lock_in_beat": 420,
    "anti_morph_negatives": 350,
    "mid_anchor_guidance": 420,
}


def normalize_transformation_beats(raw: Any) -> Dict[str, Dict[str, str]]:
    """Validate and normalize a character's transformation_beats dictionary."""
    if isinstance(raw, str):
        raw = db.parse_json_col(raw, {})
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, Dict[str, str]] = {}
    for direction in TRANSFORMATION_DIRECTIONS:
        spec = raw.get(direction)
        if not isinstance(spec, dict):
            continue
        cleaned: Dict[str, str] = {}
        for field, max_len in _TRANSFORMATION_BEAT_LIMITS.items():
            val = spec.get(field)
            if isinstance(val, str):
                txt = re.sub(r"\s+", " ", val).strip()
                if txt:
                    cleaned[field] = txt[:max_len]
        if cleaned:
            out[direction] = cleaned
    return out


def parse_transformation_beats(raw: Any) -> Dict[str, Dict[str, str]]:
    """Parse stored transformation_beats_json into a clean dictionary."""
    return normalize_transformation_beats(raw)


def merge_transformation_beat_patch(existing_raw: Any, patch: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """Merge a single-direction transformation beat patch onto existing character beats."""
    current = normalize_transformation_beats(existing_raw)
    if not isinstance(patch, dict):
        return current
    direction = str(patch.get("direction") or "alternate_to_primary").strip().lower()
    if direction not in TRANSFORMATION_DIRECTIONS:
        raise ValueError(f"Unsupported transformation direction: {direction}")
    merged = dict(current.get(direction) or {})
    for field, max_len in _TRANSFORMATION_BEAT_LIMITS.items():
        if field in patch and patch[field] is not None:
            txt = re.sub(r"\s+", " ", str(patch[field])).strip()
            if txt:
                merged[field] = txt[:max_len]
            else:
                merged.pop(field, None)
    if merged:
        current[direction] = merged
    else:
        current.pop(direction, None)
    return normalize_transformation_beats(current)


def format_transformation_beat_prompt(
    character_name: str,
    direction: str,
    beat_spec: Dict[str, Any],
) -> Tuple[str, str]:
    """Render a character's 3-beat transformation choreography into a video prompt block and negatives."""
    if not isinstance(beat_spec, dict) or not beat_spec:
        return "", ""
    dir_label = "alternate-to-primary" if direction == "alternate_to_primary" else "primary-to-alternate"
    parts: List[str] = []
    summary = str(beat_spec.get("summary") or "").strip()
    opening = str(beat_spec.get("opening_beat") or "").strip()
    midpoint = str(beat_spec.get("midpoint_beat") or "").strip()
    lock_in = str(beat_spec.get("lock_in_beat") or "").strip()
    if summary:
        parts.append(summary.rstrip(".") + ".")
    if opening:
        parts.append(f"Opening beat: {opening.rstrip('.')}.")
    if midpoint:
        parts.append(f"Midpoint beat: {midpoint.rstrip('.')}.")
    if lock_in:
        parts.append(f"Final lock-in: {lock_in.rstrip('.')}.")
    prompt_block = (
        f"{character_name} {dir_label} mechanical transformation sequence: {' '.join(parts)}"
        if parts
        else ""
    )
    neg = str(beat_spec.get("anti_morph_negatives") or "").strip()
    return prompt_block, neg


def resolve_chunk_transformation_beats(
    conn,
    chunk_id: str,
    *,
    has_end_anchor: bool = False,
    reverse_pass: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Resolve character-bound transformation beats for a chunk whenever a linked character
    is transitioning between forms (both Alternate + Primary linked, a transformation
    form linked, or an explicit End-Frame Anchor pinned on a single-form start chunk).
    """
    rows = conn.execute(
        """
        SELECT ccf.slot, cf.form_type, cf.name AS form_name,
               c.id AS character_id, c.name AS character_name, c.transformation_beats_json
        FROM chunk_character_forms ccf
        JOIN character_forms cf ON cf.id = ccf.form_id
        JOIN characters c ON c.id = cf.character_id
        WHERE ccf.chunk_id = ?
        ORDER BY ccf.slot ASC
        """,
        (chunk_id,),
    ).fetchall()
    if not rows:
        return None

    by_char: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for r in rows:
        cid = str(r["character_id"])
        if cid not in by_char:
            beats = parse_transformation_beats(r["transformation_beats_json"])
            by_char[cid] = {
                "character_id": cid,
                "character_name": str(r["character_name"] or ""),
                "beats": beats,
                "alt_slot": None,
                "primary_slot": None,
                "has_transform_form": False,
            }
            order.append(cid)
        entry = by_char[cid]
        ft = str(r["form_type"] or "").strip().lower()
        fn = str(r["form_name"] or "").strip().lower()
        slot = int(r["slot"] or 0)
        if ft in ("alternate", "creature") or ("alternate" in fn and "primary" not in fn):
            if entry["alt_slot"] is None:
                entry["alt_slot"] = slot
        elif ft == "primary" or "primary" in fn:
            if entry["primary_slot"] is None:
                entry["primary_slot"] = slot
        elif ft == "transformation" or "transform" in fn:
            entry["has_transform_form"] = True

    for cid in order:
        entry = by_char[cid]
        beats = entry["beats"]
        if not beats:
            continue
        a_slot = entry["alt_slot"]
        p_slot = entry["primary_slot"]
        has_tf = entry["has_transform_form"]

        desired_dir: Optional[str] = None
        if a_slot is not None and p_slot is not None:
            desired_dir = "primary_to_alternate" if p_slot < a_slot else "alternate_to_primary"
        elif has_tf:
            desired_dir = "alternate_to_primary" if "alternate_to_primary" in beats else next(iter(beats))
        elif has_end_anchor and a_slot is not None:
            desired_dir = "alternate_to_primary"
        elif has_end_anchor and p_slot is not None:
            desired_dir = "primary_to_alternate"

        if not desired_dir:
            continue
        if reverse_pass:
            desired_dir = "primary_to_alternate" if desired_dir == "alternate_to_primary" else "alternate_to_primary"
            if desired_dir not in beats:
                continue
        elif desired_dir not in beats:
            continue

        spec = beats[desired_dir]
        prompt_block, anti_neg = format_transformation_beat_prompt(
            entry["character_name"], desired_dir, spec
        )
        if not prompt_block and not anti_neg:
            continue
        return {
            "character_id": cid,
            "character_name": entry["character_name"],
            "direction": desired_dir,
            "beats": spec,
            "prompt_block": prompt_block,
            "anti_morph_negatives": anti_neg,
        }
    return None
