import json
import sys
from pathlib import Path
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import characters_service, config, db
from app.models import ChunkUpdateRequest
from app.routes import chunks as chunks_route


@pytest.fixture
def patched_shot(tmp_path, monkeypatch):
    monkeypatch.delenv("VIDEEPO_DATABASE_URL", raising=False)
    monkeypatch.setattr(config, "DATABASE_URL", "")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    db.init_db()
    with db.db_conn() as conn:
        conn.execute(
            """INSERT INTO projects (id, name, work_dir, width, height, created_at, updated_at)
               VALUES ('p1', 'Chrono Vanguard', ?, 960, 720, '2026-12-29T00:00:00Z', '2026-12-29T00:00:00Z')""",
            (str(tmp_path),),
        )
        conn.execute(
            """INSERT INTO chunks (id, project_id, chunk_index, scene_index, start_sec, end_sec,
                                   duration_sec, original_frame_count, wan_length, ltx_length, keyframe_frame_offset)
               VALUES ('c1', 'p1', 218, 10, 0.0, 2.0, 2.0, 32, 33, 33, 0)"""
        )
        conn.execute("INSERT INTO characters (id, name, series_name, created_at, updated_at) VALUES ('ch1', 'Hero', 'Chrono Vanguard', 't', 't')")
        for idx, fid in enumerate(("frm_1", "frm_2", "frm_3", "frm_4"), start=1):
            img_p = tmp_path / f"{fid}.png"
            Image.new("RGB", (64, 64), (idx * 40, 80, 120)).save(img_p)
            conn.execute(
                """INSERT INTO character_forms (id, character_id, name, form_type, created_at, updated_at)
                   VALUES (?, 'ch1', ?, 'primary', 't', 't')""",
                (fid, f"Form {idx}"),
            )
            conn.execute(
                """INSERT INTO character_media (id, form_id, bank, view_angle, file_path, is_primary, is_sheet, created_at)
                   VALUES (?, ?, 'target', 'turnaround_sheet', ?, 1, 1, 't')""",
                (f"cm_{idx}", fid, str(img_p)),
            )
    return tmp_path


def test_patch_character_forms_upgrades_legacy_analysis_and_supports_four_sheets(patched_shot):
    """Operator PATCH on a chunk with legacy analysis (no anchor_offset) binds all 4 forms to current anchor."""
    legacy_recs = [
        {"asset_id": "frm_1", "form_id": "frm_1", "name": "Hero — Form 1", "status": "accepted"},
        # Tiny auto-detected bbox (< 6%) on wide shot must not silently drop operator-assigned character
        {"asset_id": "frm_2", "form_id": "frm_2", "name": "Hero — Form 2", "status": "accepted", "bbox_2d": [360, 540, 500, 820]},
    ]
    with db.db_conn() as conn:
        conn.execute(
            """INSERT INTO chunk_analyses (id, project_id, chunk_id, status, scene_type, scene_description,
                                           lighting_and_setting, recommended_sheets_json, mid_chunk_entrances_json, analyzed_at)
               VALUES ('an1', 'p1', 'c1', 'completed', 'character_shot', 'Battle ridge', 'Sunlit canyon', ?, ?, 't')""",
            (json.dumps(legacy_recs), json.dumps([{"form_id": "frm_4", "label": "Form 4"}])),
        )
        # Before operator PATCH, legacy analysis without anchor_offset yields 0 anchor-bound sheets
        conn.execute("INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES ('c1', 'frm_1', 1)")
        before, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(conn, "c1", anchor_offset=0)
        assert before == []

        # Operator PATCH explicitly assigns all 4 forms
        chunks_route._apply_chunk_patch(
            conn, "c1", ChunkUpdateRequest(character_form_ids=["frm_1", "frm_2", "frm_3", "frm_4"])
        )
        after, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(conn, "c1", anchor_offset=0)
        assert [s["id"] for s in after] == ["frm_1", "frm_2", "frm_3", "frm_4"]


def test_patch_same_character_forms_still_binds_legacy_anchor(patched_shot):
    """Re-confirming identical character_form_ids on a legacy chunk upgrades its anchor_offset binding."""
    legacy_recs = [{"asset_id": "frm_1", "form_id": "frm_1", "name": "Hero — Form 1", "status": "accepted"}]
    with db.db_conn() as conn:
        conn.execute(
            """INSERT INTO chunk_analyses (id, project_id, chunk_id, status, scene_type, scene_description,
                                           lighting_and_setting, recommended_sheets_json, analyzed_at)
               VALUES ('an2', 'p1', 'c1', 'completed', 'character_shot', 'Close-up', 'Canyon', ?, 't')""",
            (json.dumps(legacy_recs),),
        )
        conn.execute("INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES ('c1', 'frm_1', 1)")
        chunks_route._apply_chunk_patch(conn, "c1", ChunkUpdateRequest(character_form_ids=["frm_1"]))
        sheets, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(conn, "c1", anchor_offset=0)
        assert [s["id"] for s in sheets] == ["frm_1"]


def test_patch_character_forms_without_prior_analysis_creates_anchor_binding(patched_shot):
    """Chunks without any chunk_analyses row still attach target sheets once operator assigns character_form_ids."""
    with db.db_conn() as conn:
        chunks_route._apply_chunk_patch(conn, "c1", ChunkUpdateRequest(character_form_ids=["frm_1", "frm_2"]))
        sheets, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(conn, "c1", anchor_offset=0)
        assert [s["id"] for s in sheets] == ["frm_1", "frm_2"]
