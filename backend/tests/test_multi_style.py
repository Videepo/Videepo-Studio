"""Unit tests for Phase 1 & Phase 2 Multi-Style Catalog, Per-Style Character Isolation, and Disjoint Cascade."""
from __future__ import annotations

from pathlib import Path

from app import characters_service, db, job_queue, style_catalog, workflows


def _setup_test_db(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(db.config, "DB_PATH", tmp_path / "test_videepo.db")
    monkeypatch.setattr(db.config, "DATA_DIR", tmp_path)
    db.init_db()


def _seed_project_and_cast(tmp_path: Path):
    now = db.utc_now()
    proj_id = db.new_id("proj")
    chunk_id = db.new_id("chk")
    char_a_id = db.new_id("chr")
    form_a_id = db.new_id("frm")
    char_b_id = db.new_id("chr")
    form_b_id = db.new_id("frm")

    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    photo_a_png = tmp_path / "hero_a_photoreal.png"
    anime_a_png = tmp_path / "hero_a_anime.png"
    photo_b_png = tmp_path / "hero_b_photoreal.png"
    anime_b_png = tmp_path / "hero_b_anime.png"
    src_a_png = tmp_path / "hero_a_src.png"
    for p in (photo_a_png, anime_a_png, photo_b_png, anime_b_png, src_a_png):
        p.write_bytes(b"PNG_STUB")

    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO projects (
                id, name, work_dir, series_name,
                default_style_prompt, default_style_neg,
                default_video_prompt, default_video_neg,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                proj_id,
                "Test Project",
                str(work_dir),
                "Test Series",
                "LEGACY_PROJECT_STYLE_PROMPT",
                "LEGACY_PROJECT_STYLE_NEG",
                "LEGACY_PROJECT_VIDEO_PROMPT",
                "LEGACY_PROJECT_VIDEO_NEG",
                now,
                now,
            ),
        )
        default_style_id = characters_service.ensure_default_style_profile(
            conn, "Test Series", project_id=proj_id
        )
        conn.execute(
            """
            INSERT INTO chunks (
                id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                start_sec, end_sec, duration_sec, original_frame_count, wan_length, ltx_length
            ) VALUES (?, ?, 1, 1, 0, 1, 0.0, 2.0, 2.0, 32, 33, 33)
            """,
            (chunk_id, proj_id),
        )
        for cid, fid, cname, fname, lora_f, lora_t, photo_p in [
            (char_a_id, form_a_id, "Alpha", "Primary", "alpha_photo.safetensors", "vdp_alpha", photo_a_png),
            (char_b_id, form_b_id, "Beta", "Alternate (1)", "beta_photo.safetensors", "vdp_beta", photo_b_png),
        ]:
            conn.execute(
                "INSERT INTO characters (id, series_name, name, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (cid, "Test Series", cname, now, now),
            )
            conn.execute(
                """
                INSERT INTO character_forms (
                    id, character_id, name, form_type, source_description, target_description,
                    lora_flux_name, lora_video_name, lora_trigger, lora_strength, created_at, updated_at
                ) VALUES (?, ?, ?, 'primary', ?, ?, ?, ?, ?, 0.85, ?, ?)
                """,
                (
                    fid,
                    cid,
                    fname,
                    f"{cname} source description",
                    f"{cname} photoreal description",
                    lora_f,
                    f"{cname.lower()}_vid.safetensors",
                    lora_t,
                    now,
                    now,
                ),
            )
            conn.execute(
                "INSERT INTO project_cast (project_id, form_id) VALUES (?, ?)",
                (proj_id, fid),
            )
            # Legacy target media with NULL style_profile_id (mimicking existing single-style DB)
            conn.execute(
                """
                INSERT INTO character_media (
                    id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, style_profile_id, created_at
                ) VALUES (?, ?, 'target', 'front', ?, 1, 1, 'uploaded', NULL, ?)
                """,
                (db.new_id("cmed"), fid, str(photo_p), now),
            )
        conn.execute(
            """
            INSERT INTO character_media (
                id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, style_profile_id, created_at
            ) VALUES (?, ?, 'source', 'front', ?, 1, 0, 'uploaded', NULL, ?)
            """,
            (db.new_id("cmed"), form_a_id, str(src_a_png), now),
        )
        conn.execute(
            "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, 0)",
            (chunk_id, form_a_id),
        )
        conn.execute(
            "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, 1)",
            (chunk_id, form_b_id),
        )

    return {
        "proj_id": proj_id,
        "chunk_id": chunk_id,
        "default_style_id": default_style_id,
        "form_a_id": form_a_id,
        "form_b_id": form_b_id,
        "photo_a_png": photo_a_png,
        "anime_a_png": anime_a_png,
        "photo_b_png": photo_b_png,
        "anime_b_png": anime_b_png,
    }


def test_builtin_style_presets_seed_idempotent(tmp_path, monkeypatch):
    _setup_test_db(tmp_path, monkeypatch)
    fx = _seed_project_and_cast(tmp_path)

    presets = style_catalog.list_builtin_presets()
    assert len(presets) == 6
    keys = [p["preset_key"] for p in presets]

    with db.db_conn() as conn:
        ids_1 = []
        for k in keys:
            sp = style_catalog.seed_preset_into_series(conn, "Test Series", k)
            assert sp["preset_key"] == k
            ids_1.append(sp["id"])
        total_after_1 = conn.execute(
            "SELECT COUNT(*) FROM style_profiles WHERE series_name = 'Test Series'"
        ).fetchone()[0]
        # imax_photoreal reuses the existing default row -> exactly 6 profiles total
        assert total_after_1 == 6
        assert fx["default_style_id"] in ids_1

        # Existing default profile preserved blank prompt_prefix and legacy name
        def_row = conn.execute(
            "SELECT * FROM style_profiles WHERE id = ?", (fx["default_style_id"],)
        ).fetchone()
        assert def_row["preset_key"] == "imax_photoreal"
        assert (def_row["prompt_prefix"] or "") == ""

        # Second pass is 100% idempotent (returns exact same IDs, 0 duplicates)
        ids_2 = [style_catalog.seed_preset_into_series(conn, "Test Series", k)["id"] for k in keys]
        assert ids_2 == ids_1
        total_after_2 = conn.execute(
            "SELECT COUNT(*) FROM style_profiles WHERE series_name = 'Test Series'"
        ).fetchone()[0]
        assert total_after_2 == 6

        nosheet_row = conn.execute(
            "SELECT * FROM style_profiles WHERE series_name = 'Test Series' AND preset_key = 'strict_photoreal_nosheets'"
        ).fetchone()
        assert int(nosheet_row["default_use_char_sheets"]) == 0


def test_per_style_isolation_and_strict_media_lookup(tmp_path, monkeypatch):
    _setup_test_db(tmp_path, monkeypatch)
    fx = _seed_project_and_cast(tmp_path)

    with db.db_conn() as conn:
        anime_sp = style_catalog.seed_preset_into_series(conn, "Test Series", "cel_anime_90s")
        anime_id = anime_sp["id"]

        # Save Anime-specific metadata + LoRAs on Alpha
        saved = characters_service.upsert_form_style_settings(
            conn,
            fx["form_a_id"],
            anime_id,
            {
                "target_description": "Alpha 90s hand-painted cel anime armor with crisp black ink",
                "geometry_mode": "target_redesign",
                "lora_flux_name": "alpha_anime.safetensors",
                "lora_video_name": "alpha_anime_vid.safetensors",
                "lora_trigger": "vdp_alpha_anime",
                "lora_strength": 0.9,
            },
            default_style_id=fx["default_style_id"],
        )
        assert saved["lora_flux_name"] == "alpha_anime.safetensors"

        # Legacy Photoreal columns must remain completely untouched
        frow = dict(conn.execute("SELECT * FROM character_forms WHERE id = ?", (fx["form_a_id"],)).fetchone())
        assert frow["target_description"] == "Alpha photoreal description"
        assert frow["lora_flux_name"] == "alpha_photo.safetensors"
        assert frow["lora_trigger"] == "vdp_alpha"

        # Switch chunk to Cel Anime BEFORE adding any Anime Target Bank media:
        # Photoreal sheets and Photoreal LoRAs MUST NOT leak into Cel Anime!
        conn.execute("UPDATE chunks SET style_profile_id = ? WHERE id = ?", (anime_id, fx["chunk_id"]))
        sheets, flux_loras, vid_loras, triggers = characters_service.resolve_chunk_sheets_and_loras(
            conn, fx["chunk_id"]
        )
        assert sheets == []
        assert [l["lora_name"] for l in flux_loras] == ["alpha_anime.safetensors"]
        assert [l["lora_name"] for l in vid_loras] == ["alpha_anime_vid.safetensors"]
        assert triggers == ["vdp_alpha_anime"]

        # Now add an Anime sheet for Alpha -> only Anime sheet resolves
        conn.execute(
            """
            INSERT INTO character_media (
                id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, style_profile_id, created_at
            ) VALUES (?, ?, 'target', 'front', ?, 1, 1, 'uploaded', ?, ?)
            """,
            (db.new_id("cmed"), fx["form_a_id"], str(fx["anime_a_png"]), anime_id, db.utc_now()),
        )
        sheets2, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(conn, fx["chunk_id"])
        assert len(sheets2) == 1
        assert sheets2[0]["file_path"] == str(fx["anime_a_png"])
        assert sheets2[0]["style_profile_id"] == anime_id
        assert "hand-painted cel anime" in sheets2[0]["description"]

        # Hydrated bible exposes target_media_by_style & style_settings_by_style cleanly
        bible = characters_service.hydrate_series_characters(conn, fx["proj_id"])
        assert len(bible["builtin_style_presets"]) == 6
        alpha_form = next(
            f for c in bible["characters"] for f in c["forms"] if f["id"] == fx["form_a_id"]
        )
        assert len(alpha_form["source_media"]) == 1
        assert len(alpha_form["target_media_by_style"][fx["default_style_id"]]) == 1
        assert len(alpha_form["target_media_by_style"][anime_id]) == 1
        assert alpha_form["style_settings_by_style"][anime_id]["lora_flux_name"] == "alpha_anime.safetensors"
        assert alpha_form["style_settings_by_style"][fx["default_style_id"]]["lora_flux_name"] == "alpha_photo.safetensors"


def test_disjoint_style_cascade_and_prompt_mix(tmp_path, monkeypatch):
    _setup_test_db(tmp_path, monkeypatch)
    fx = _seed_project_and_cast(tmp_path)

    with db.db_conn() as conn:
        anime_sp = style_catalog.seed_preset_into_series(conn, "Test Series", "cel_anime_90s")
        arcane_sp = style_catalog.seed_preset_into_series(conn, "Test Series", "arcane_painterly")
        anime_id = anime_sp["id"]
        arcane_id = arcane_sp["id"]

        # Give Beta an Anime sheet and pin Beta's character default to Anime
        conn.execute(
            """
            INSERT INTO character_media (
                id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, style_profile_id, created_at
            ) VALUES (?, ?, 'target', 'front', ?, 1, 1, 'uploaded', ?, ?)
            """,
            (db.new_id("cmed"), fx["form_b_id"], str(fx["anime_b_png"]), anime_id, db.utc_now()),
        )
        conn.execute(
            "UPDATE character_forms SET default_style_profile_id = ? WHERE id = ?",
            (anime_id, fx["form_b_id"]),
        )
        # Override ONLY Alpha on this chunk to Arcane
        conn.execute(
            "UPDATE chunk_character_forms SET style_profile_id = ? WHERE chunk_id = ? AND form_id = ?",
            (arcane_id, fx["chunk_id"], fx["form_a_id"]),
        )

        eff = characters_service.resolve_effective_chunk_styles(conn, fx["chunk_id"])
        assert eff["scene_style_id"] == fx["default_style_id"]
        assert eff["char_style_by_form"][fx["form_a_id"]] == arcane_id
        assert eff["char_style_by_form"][fx["form_b_id"]] == anime_id
        assert eff["has_disjoint_styles"] is True

        sheets, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(conn, fx["chunk_id"])
        # Beta has an Anime sheet; Alpha has no Arcane sheet yet so Alpha does not bleed Photoreal
        assert len(sheets) == 1
        assert sheets[0]["form_id"] == fx["form_b_id"]
        assert sheets[0]["file_path"] == str(fx["anime_b_png"])
        assert sheets[0]["is_disjoint_style"] is True

        proj = dict(conn.execute("SELECT * FROM projects WHERE id = ?", (fx["proj_id"],)).fetchone())
        chunk = dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (fx["chunk_id"],)).fetchone())
        pos_prompt, neg_prompt = job_queue._anchor_prompts(chunk, proj, None, sheets, eff_styles=eff)
        assert "VISUAL STYLE MIX" in pos_prompt
        assert "90s High-Budget Cel Anime" in pos_prompt
        assert "Beta" in pos_prompt
        assert neg_prompt == "LEGACY_PROJECT_STYLE_NEG"

        # Non-default scene style with attached sheet uses TARGET ART STYLE (not hardcoded photorealistic IMAX)
        conn.execute("UPDATE chunks SET style_profile_id = ? WHERE id = ?", (anime_id, fx["chunk_id"]))
        chunk_anime = dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (fx["chunk_id"],)).fetchone())
        eff_anime = characters_service.resolve_effective_chunk_styles(conn, fx["chunk_id"])
        pos_anime, _ = job_queue._anchor_prompts(chunk_anime, proj, None, sheets, eff_styles=eff_anime)
        assert "TARGET ART STYLE:" in pos_anime
        assert "cel shading" in pos_anime.lower()
        assert "ultra-photorealistic imax" not in pos_anime.lower()


def test_strict_photoreal_nosheets_disables_sheets(tmp_path, monkeypatch):
    _setup_test_db(tmp_path, monkeypatch)
    fx = _seed_project_and_cast(tmp_path)

    with db.db_conn() as conn:
        nosheet_sp = style_catalog.seed_preset_into_series(
            conn, "Test Series", "strict_photoreal_nosheets"
        )
        conn.execute(
            "UPDATE chunks SET style_profile_id = ? WHERE id = ?",
            (nosheet_sp["id"], fx["chunk_id"]),
        )
        eff = characters_service.resolve_effective_chunk_styles(conn, fx["chunk_id"])
        assert eff["use_char_sheets_default"] is False
        sheets, flux_loras, vid_loras, triggers = characters_service.resolve_chunk_sheets_and_loras(
            conn, fx["chunk_id"]
        )
        assert sheets == []
        assert flux_loras == []
        assert vid_loras == []
        assert triggers == []


def test_legacy_default_style_zero_regression_and_studio_prompt_isolation(tmp_path, monkeypatch):
    _setup_test_db(tmp_path, monkeypatch)
    fx = _seed_project_and_cast(tmp_path)

    with db.db_conn() as conn:
        eff = characters_service.resolve_effective_chunk_styles(conn, fx["chunk_id"])
        assert eff["scene_style_id"] == fx["default_style_id"]
        assert eff["has_disjoint_styles"] is False
        assert eff["use_char_sheets_default"] is True

        sheets, flux_loras, vid_loras, triggers = characters_service.resolve_chunk_sheets_and_loras(
            conn, fx["chunk_id"]
        )
        assert len(sheets) == 2
        assert {s["file_path"] for s in sheets} == {str(fx["photo_a_png"]), str(fx["photo_b_png"])}
        assert {l["lora_name"] for l in flux_loras} == {"alpha_photo.safetensors", "beta_photo.safetensors"}
        assert set(triggers) == {"vdp_alpha", "vdp_beta"}

        proj = dict(conn.execute("SELECT * FROM projects WHERE id = ?", (fx["proj_id"],)).fetchone())
        chunk = dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (fx["chunk_id"],)).fetchone())
        pos_prompt, neg_prompt = job_queue._anchor_prompts(chunk, proj, None, sheets, eff_styles=eff)
        assert pos_prompt.startswith("Edit image 1 into an ultra-photorealistic IMAX live-action")
        assert "VISUAL STYLE MIX" not in pos_prompt
        assert neg_prompt == "LEGACY_PROJECT_STYLE_NEG"

        # Without sheets, default style falls back directly to project.default_style_prompt
        pos_no_sheets, _ = job_queue._anchor_prompts(chunk, proj, None, [], eff_styles=eff)
        assert pos_no_sheets.startswith("LEGACY_PROJECT_STYLE_PROMPT")

    # Non-default Sheet Studio prompt must not contaminate Cel Anime with photorealistic VFX text
    anime_hero = workflows.build_studio_hero_prompt(
        character_name="Alpha",
        form_name="Primary",
        form_type="primary",
        target_description="Crisp 90s hand-inked cel animation armor",
        style_bible="Classic theatrical Japanese cel animation, clean dark ink lineart.",
        style_is_default=False,
    )
    assert "Classic theatrical Japanese cel animation" in anime_hero
    assert "photorealistic" not in anime_hero.lower()

    default_hero = workflows.build_studio_hero_prompt(
        character_name="Alpha",
        form_name="Primary",
        form_type="primary",
        target_description="Brushed titanium armor",
        style_bible="",
        style_is_default=True,
    )
    assert "photorealistic" in default_hero.lower()


def test_multi_style_api_routes_end_to_end(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app import auth
    from app.main import app

    _setup_test_db(tmp_path, monkeypatch)
    monkeypatch.setattr(auth, "_is_direct_localhost", lambda request: True)
    fx = _seed_project_and_cast(tmp_path)

    with TestClient(app) as client:
        # 1. GET /api/v1/style-presets
        r_pre = client.get("/api/v1/style-presets")
        assert r_pre.status_code == 200
        presets = r_pre.json()["presets"]
        assert len(presets) == 6
        assert any(p["preset_key"] == "arcane_painterly" for p in presets)

        # 2. POST /api/v1/projects/{id}/style-profiles/seed-presets
        r_seed = client.post(
            f"/api/v1/projects/{fx['proj_id']}/style-profiles/seed-presets",
            json={"preset_keys": ["arcane_painterly", "cel_anime_90s"], "activate_last": False},
        )
        assert r_seed.status_code == 200
        seed_data = r_seed.json()
        assert seed_data["created_count"] == 2
        profiles = seed_data["bible"]["style_profiles"]
        arcane_id = next(sp["id"] for sp in profiles if sp["preset_key"] == "arcane_painterly")
        anime_id = next(sp["id"] for sp in profiles if sp["preset_key"] == "cel_anime_90s")
        # activate_last=False -> project still on default style
        assert seed_data["bible"]["active_style_profile_id"] == fx["default_style_id"]

        # 3. PUT /api/v1/character-forms/{form_id}/styles/{style_id}
        r_fs = client.put(
            f"/api/v1/character-forms/{fx['form_a_id']}/styles/{arcane_id}",
            json={
                "target_description": "Painterly hextech brushwork armor",
                "lora_flux_name": "alpha_arcane.safetensors",
                "lora_trigger": "vdp_arcane_alpha",
                "lora_strength": 0.75,
            },
        )
        assert r_fs.status_code == 200
        assert r_fs.json()["lora_flux_name"] == "alpha_arcane.safetensors"

        # 4. PATCH /api/v1/character-forms/{form_id} pinning default_style_profile_id
        r_pin = client.patch(
            f"/api/v1/character-forms/{fx['form_b_id']}",
            json={"default_style_profile_id": anime_id},
        )
        assert r_pin.status_code == 200

        # 5. PATCH /api/v1/chunks/{chunk_id} with disjoint chunk & character style overrides
        r_chk = client.patch(
            f"/api/v1/chunks/{fx['chunk_id']}",
            json={
                "style_profile_id": arcane_id,
                "character_form_style_overrides": {fx["form_a_id"]: anime_id},
            },
        )
        assert r_chk.status_code == 200
        chk_data = r_chk.json()
        assert chk_data["style_profile_id"] == arcane_id
        assert chk_data["character_form_style_overrides"] == {fx["form_a_id"]: anime_id}

        # 6. Studio preview prompt for non-default style is clean (no photoreal contamination)
        r_prev = client.get(
            f"/api/v1/projects/{fx['proj_id']}/character-forms/{fx['form_a_id']}/studio/preview-prompt?style_profile_id={arcane_id}"
        )
        assert r_prev.status_code == 200
        assert "Painterly hextech brushwork armor" in r_prev.json()["hero_prompt"]
        assert "photorealistic" not in r_prev.json()["hero_prompt"].lower()

        # 7. DELETE /api/v1/style-profiles/{anime_id} cleanly clears override references
        r_del = client.delete(f"/api/v1/style-profiles/{anime_id}")
        assert r_del.status_code == 200
        r_list = client.get(f"/api/v1/projects/{fx['proj_id']}/chunks")
        assert r_list.status_code == 200
        updated_chk = r_list.json()[0]
        assert updated_chk["character_form_style_overrides"] == {}

