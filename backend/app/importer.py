from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config, db, media


def _expand_chunk_spec(spec: str) -> List[int]:
    spec = spec.strip()
    if "-" in spec:
        parts = spec.split("-", 1)
        return list(range(int(parts[0]), int(parts[1]) + 1))
    return [int(spec)]


def import_existing_workspace(
    name: str,
    work_dir_str: str,
    default_image_model: str = config.DEFAULT_IMAGE_MODEL,
    default_video_model: str = config.DEFAULT_VIDEO_MODEL,
) -> Dict[str, Any]:
    """
    Non-destructively import an existing legacy_studio_work workspace
    (manifest.json, scene_refs.json, character_refs/, source_clips/, source_keyframes/,
    keyframes/, rendered_clips/) into a Videepo SQLite project.
    """
    src_work_dir = Path(work_dir_str).resolve()
    manifest_path = src_work_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.json not found in {src_work_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_episode_str = manifest.get("source_episode", "")
    source_episode = Path(source_episode_str) if source_episode_str else None
    source_meta: Dict[str, Any] = {}
    if source_episode and source_episode.is_file():
        try:
            source_meta = media.probe_video(source_episode)
        except Exception:
            source_meta = {"filename": source_episode.name}

    project_id = db.new_id("proj")
    proj_work_dir = config.PROJECTS_DIR / project_id
    for sub in ("chunks", "source_keyframes", "styled_keyframes", "rendered_clips", "assets", "merges"):
        (proj_work_dir / sub).mkdir(parents=True, exist_ok=True)

    now = db.utc_now()
    width = int(manifest.get("width", 960))
    height = int(manifest.get("height", 720))
    eff_fps = float(manifest.get("effective_fps", 16.0))

    scene_refs_path = src_work_dir / "scene_refs.json"
    scene_refs: Dict[str, Any] = {}
    if scene_refs_path.is_file():
        try:
            scene_refs = json.loads(scene_refs_path.read_text(encoding="utf-8"))
        except Exception:
            scene_refs = {}

    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO projects (
                id, name, description, source_video_path, source_mode, source_meta_json,
                work_dir, width, height, effective_fps, detector, threshold, min_scene_frames,
                max_chunk_frames, default_image_model, default_video_model,
                default_style_prompt, default_style_neg, default_video_prompt, default_video_neg,
                comfy_url, pipeline_config_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                name,
                f"Imported from {src_work_dir}",
                str(source_episode) if source_episode else None,
                "attached" if source_episode else "none",
                json.dumps(source_meta),
                str(proj_work_dir),
                width,
                height,
                eff_fps,
                "adaptive",
                3.0,
                17,
                81,
                default_image_model,
                default_video_model,
                config.DEFAULT_STYLE_PROMPT,
                config.DEFAULT_STYLE_NEG,
                config.DEFAULT_VIDEO_PROMPT,
                config.DEFAULT_VIDEO_NEG,
                config.DEFAULT_COMFY_URL,
                json.dumps({"imported_from": str(src_work_dir)}),
                now,
                now,
            ),
        )

        # 1. Import Character Style Sheets from scene_refs.json
        char_key_to_asset_id: Dict[str, str] = {}
        characters = scene_refs.get("characters", {}) or {}
        for char_key, cfg in characters.items():
            img_rel = cfg.get("image", "")
            img_path = (src_work_dir / img_rel).resolve() if img_rel else None
            if not img_path or not img_path.is_file():
                continue
            asset_id = db.new_id("asset")
            role = cfg.get("role", "character")
            kind = "style_ref" if role == "style" else "character_sheet"
            conn.execute(
                """
                INSERT INTO assets (id, project_id, kind, name, file_path, description, is_sheet, role, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    asset_id,
                    project_id,
                    kind,
                    char_key,
                    str(img_path),
                    cfg.get("description", ""),
                    1 if cfg.get("is_sheet", False) else 0,
                    role,
                    now,
                ),
            )
            char_key_to_asset_id[char_key] = asset_id

        # Parse chunk->character sheet map, direct_overrides, video_prompts, flf2v_end_frames
        chunk_chars: Dict[int, List[str]] = {}
        for spec, keys in (scene_refs.get("chunks", {}) or {}).items():
            for cidx in _expand_chunk_spec(spec):
                chunk_chars[cidx] = [char_key_to_asset_id[k] for k in keys if k in char_key_to_asset_id][:2]

        direct_overrides: Dict[int, str] = {}
        for spec, rel in (scene_refs.get("direct_overrides", {}) or {}).items():
            ov_path = (src_work_dir / rel).resolve()
            if not ov_path.is_file():
                continue
            ov_asset_id = db.new_id("asset")
            conn.execute(
                """
                INSERT INTO assets (id, project_id, kind, name, file_path, description, is_sheet, role, created_at)
                VALUES (?, ?, 'direct_override', ?, ?, 'Imported direct hero-frame override', 0, 'override', ?)
                """,
                (ov_asset_id, project_id, f"override_{spec}_{ov_path.stem}", str(ov_path), now),
            )
            for cidx in _expand_chunk_spec(spec):
                direct_overrides[cidx] = ov_asset_id

        flf2v_ends: Dict[int, str] = {}
        for spec, rel in (scene_refs.get("flf2v_end_frames", {}) or {}).items():
            end_path = (src_work_dir / rel).resolve()
            if not end_path.is_file():
                continue
            end_asset_id = db.new_id("asset")
            conn.execute(
                """
                INSERT INTO assets (id, project_id, kind, name, file_path, description, is_sheet, role, created_at)
                VALUES (?, ?, 'flf2v_end', ?, ?, 'Imported FLF2V end frame', 0, 'flf2v', ?)
                """,
                (end_asset_id, project_id, f"flf2v_end_{spec}", str(end_path), now),
            )
            for cidx in _expand_chunk_spec(spec):
                flf2v_ends[cidx] = end_asset_id

        video_prompts: Dict[int, str] = {}
        for spec, vprompt in (scene_refs.get("video_prompts", {}) or {}).items():
            for cidx in _expand_chunk_spec(spec):
                video_prompts[cidx] = str(vprompt)

        # 2. Import Chunks + existing keyframes + existing rendered clips
        src_clips_dir = src_work_dir / "source_clips"
        src_kf_dir = src_work_dir / "source_keyframes"
        styled_kf_dir = src_work_dir / "keyframes"
        rendered_dir = src_work_dir / "rendered_clips"

        imported_kf_count = 0
        imported_vid_count = 0

        for item in manifest.get("chunks", []):
            cidx = int(item["chunk_index"])
            chunk_id = db.new_id("chk")
            orig_n = int(item.get("original_frame_count", 16))
            wan_n = int(item.get("wan_length", media.next_wan_4n_plus_1(orig_n)))
            ltx_n = media.next_ltx_8n_plus_1(orig_n)

            raw_clip = src_clips_dir / f"chunk_{cidx:04d}.mp4"
            src_kf = src_kf_dir / f"chunk_{cidx:04d}_src.png"

            conn.execute(
                """
                INSERT INTO chunks (
                    id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                    start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length,
                    source_clip_av_path, source_clip_raw_path, source_keyframe_path,
                    keyframe_frame_offset, continuity_mode, video_prompt_override,
                    direct_override_asset_id, flf2v_end_asset_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'chain', ?, ?, ?)
                """,
                (
                    chunk_id,
                    project_id,
                    cidx,
                    int(item.get("scene_index", cidx)),
                    int(item.get("sub_chunk_index", 0)),
                    int(item.get("sub_chunk_count", 1)),
                    float(item.get("start_sec", 0.0)),
                    float(item.get("end_sec", 0.0)),
                    float(item.get("duration_sec", 0.0)),
                    orig_n,
                    wan_n,
                    ltx_n,
                    None,  # lazily muxed with audio on demand in media stream endpoint
                    str(raw_clip) if raw_clip.is_file() else None,
                    str(src_kf) if src_kf.is_file() else None,
                    video_prompts.get(cidx),
                    direct_overrides.get(cidx),
                    flf2v_ends.get(cidx),
                ),
            )

            for slot_idx, aid in enumerate(chunk_chars.get(cidx, []), start=1):
                conn.execute(
                    "INSERT INTO chunk_character_sheets (chunk_id, asset_id, slot) VALUES (?, ?, ?)",
                    (chunk_id, aid, slot_idx),
                )

            # Import existing stylized keyframe if present
            kf_take_id: Optional[str] = None
            styled_kf = styled_kf_dir / f"chunk_{cidx:04d}_photoreal.png"
            if styled_kf.is_file():
                kf_take_id = db.new_id("kft")
                is_ov = cidx in direct_overrides
                conn.execute(
                    """
                    INSERT INTO keyframe_takes (
                        id, chunk_id, version, model_id, file_path, prompt_used, neg_prompt_used,
                        params_json, sheet_ids_json, source_type, is_favorite, is_active, created_at
                    ) VALUES (?, ?, 1, ?, ?, ?, ?, '{}', ?, ?, 1, 1, ?)
                    """,
                    (
                        kf_take_id,
                        chunk_id,
                        "direct_override" if is_ov else "qwen_edit_2511",
                        str(styled_kf),
                        config.DEFAULT_STYLE_PROMPT,
                        config.DEFAULT_STYLE_NEG,
                        json.dumps(chunk_chars.get(cidx, [])),
                        "direct_override" if is_ov else "comfyui",
                        now,
                    ),
                )
                imported_kf_count += 1

            # Import existing rendered clip if present
            ren_clip = rendered_dir / f"chunk_{cidx:04d}.mp4"
            if ren_clip.is_file():
                vt_id = db.new_id("vdt")
                conn.execute(
                    """
                    INSERT INTO video_takes (
                        id, chunk_id, version, model_id, file_path, keyframe_take_id,
                        prompt_used, neg_prompt_used, params_json, is_favorite, is_active, created_at
                    ) VALUES (?, ?, 1, 'wan22_vace', ?, ?, ?, ?, '{}', 1, 1, ?)
                    """,
                    (
                        vt_id,
                        chunk_id,
                        str(ren_clip),
                        kf_take_id,
                        video_prompts.get(cidx, config.DEFAULT_VIDEO_PROMPT),
                        config.DEFAULT_VIDEO_NEG,
                        now,
                    ),
                )
                imported_vid_count += 1

        # Seed two starter prompt presets
        conn.execute(
            "INSERT INTO prompt_presets (id, project_id, kind, name, prompt, negative_prompt, created_at) VALUES (?, ?, 'keyframe', ?, ?, ?, ?)",
            (db.new_id("pre"), project_id, "Cinematic VFX Photoreal", config.DEFAULT_STYLE_PROMPT, config.DEFAULT_STYLE_NEG, now),
        )
        conn.execute(
            "INSERT INTO prompt_presets (id, project_id, kind, name, prompt, negative_prompt, created_at) VALUES (?, ?, 'video', ?, ?, ?, ?)",
            (db.new_id("pre"), project_id, "IMAX Sci-Fi Temporal Lock", config.DEFAULT_VIDEO_PROMPT, config.DEFAULT_VIDEO_NEG, now),
        )

    return {
        "project_id": project_id,
        "chunks_imported": len(manifest.get("chunks", [])),
        "character_sheets_imported": len(char_key_to_asset_id),
        "keyframes_imported": imported_kf_count,
        "rendered_clips_imported": imported_vid_count,
    }
