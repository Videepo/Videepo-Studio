"""Offline regressions for Director Chat end-to-end Character Target Style editing & rebuild."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import cv2
import numpy as np
import pytest
from fastapi import HTTPException
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config, db, job_queue, sheet_autopilot
from app.routes import director_chat


def _write_clip(path: Path, count: int = 6) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (64, 48))
    assert writer.isOpened()
    for i in range(count):
        writer.write(np.full((48, 64, 3), 30 * i, dtype=np.uint8))
    writer.release()


@pytest.fixture
def bible_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VIDEEPO_DATABASE_URL", raising=False)
    monkeypatch.setattr(config, "DATABASE_URL", "")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "studio.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    db.init_db()

    raw_clip = tmp_path / "c31_raw.avi"
    _write_clip(raw_clip, 6)
    old_src = tmp_path / "old_src.png"
    old_tgt = tmp_path / "old_tgt.png"
    Image.new("RGB", (64, 64), (30, 80, 30)).save(old_src)
    Image.new("RGB", (64, 64), (10, 120, 40)).save(old_tgt)

    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO projects (id, name, series_name, work_dir, width, height, created_at, updated_at)
            VALUES ('p1', 'Chrono Vanguard S01E01', 'Chrono Vanguard', ?, 120, 90, 'now', 'now')
            """,
            (str(tmp_path),),
        )
        conn.execute(
            """
            INSERT INTO chunks (
                id, project_id, chunk_index, scene_index, start_sec, end_sec,
                duration_sec, original_frame_count, wan_length, ltx_length, source_clip_raw_path
            ) VALUES ('c31', 'p1', 31, 4, 0, 1.6, 1.6, 6, 9, 9, ?)
            """,
            (str(raw_clip),),
        )
        conn.execute(
            """
            INSERT INTO characters (id, series_name, name, entity_category, created_at, updated_at)
            VALUES ('ch_ironhorn', 'Chrono Vanguard', 'Ironhorn', 'character', 'now', 'now')
            """
        )
        conn.execute(
            """
            INSERT INTO character_forms (
                id, character_id, name, form_type, source_description, target_description,
                geometry_mode, created_at, updated_at
            ) VALUES (
                'frm_ironhorn_primary', 'ch_ironhorn', 'Primary', 'primary',
                'Polluted mismatched creature description',
                'Generic olive-green figure',
                'silhouette_lock', 'now', 'now'
            )
            """
        )
        conn.execute(
            """
            INSERT INTO character_media (
                id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, created_at
            ) VALUES
                ('src_old', 'frm_ironhorn_primary', 'source', 'closeup', ?, 1, 0, 'auto_scout', 'now'),
                ('tgt_old', 'frm_ironhorn_primary', 'target', 'turnaround_sheet', ?, 1, 1, 'sheet_autopilot', 'now')
            """,
            (str(old_src), str(old_tgt)),
        )

    monkeypatch.setattr(director_chat.auth, "resolve_user_optional", lambda _: None)
    monkeypatch.setattr(director_chat.auth, "get_current_user", lambda _: {"role": "admin", "can_use_frontier": 1})
    monkeypatch.setattr(director_chat.frontier, "get_frontier_settings", dict)
    provider = AsyncMock(return_value=({"reply": "Proposed Ironhorn redesign.", "actions": []}, "local"))
    monkeypatch.setattr(director_chat, "_run_local_vllm_director_chat", provider)
    return {"tmp": tmp_path, "provider": provider, "old_tgt": old_tgt, "old_src": old_src}


def _apply(msg: dict, action_id: str, request=None):
    request = request or Mock()
    request.app.state.ws_hub = None
    request.state.director_user = None
    return asyncio.run(director_chat.apply_director_chat_action("p1", msg["id"], action_id, request))


def test_director_chat_surfaces_character_bible_context_and_sheet(bible_env):
    provider = bible_env["provider"]
    body = director_chat.DirectorChatSendRequest(
        message="I don't like how Ironhorn Primary looks. Fix his target style to add the heavy crest plate chest and brown shoulder hood.",
        chunk_id="c31",
        engine_mode="local",
    )
    res = asyncio.run(director_chat.send_director_chat_message("p1", body, None))
    prompt = provider.await_args.kwargs["prompt"]
    imgs = provider.await_args.kwargs["image_paths"]
    assert "SERIES CHARACTER BIBLE FORMS (Chrono Vanguard):" in prompt
    assert "form_id=frm_ironhorn_primary" in prompt
    assert "Polluted mismatched creature description" in prompt
    assert bible_env["old_tgt"] in imgs
    assert "sheet" in res["assistant_message"]["visual_context"]


def test_update_character_form_and_rebuild_chain_with_undo(bible_env, monkeypatch):
    provider = bible_env["provider"]
    monkeypatch.setattr("app.source_cutout.extract_clean_source_cutout", lambda src, dst: None)

    provider.return_value = (
        {
            "reply": "Updating Ironhorn Primary and queuing a full sheet redesign.",
            "actions": [
                {
                    "type": "update_character_form",
                    "label": "Update Ironhorn Primary Spec & Source Ref",
                    "form_id": "frm_ironhorn_primary",
                    "form_patch": {
                        "source_description": "Bulky brown and olive-green Vanguard warrior with heavy U-shaped crest chest plate and brown armored hood.",
                        "target_description": "Photoreal cinematic VFX live-action Ironhorn Primary with heavy lower-crest chest plate lined with a U-shaped row of sharp white teeth, thick brown weathered armored back hood arching behind head and shoulders, olive-green mechanical arms and legs.",
                        "pin_source_chunk_id": "c31",
                        "pin_source_frame_offset": -1,
                        "pin_source_view_angle": "front",
                    },
                },
                {
                    "type": "rebuild_character_sheet",
                    "label": "Rebuild Ironhorn Primary Target Sheet",
                    "form_id": "frm_ironhorn_primary",
                    "rebuild_mode": "full_redesign",
                    "design_directive": "Must prominently show the heavy chest plate with sharp white teeth and the brown armored hood behind his head.",
                },
            ],
        },
        "local",
    )

    body = director_chat.DirectorChatSendRequest(
        message="Fix Ironhorn Primary target style chest teeth and hood",
        chunk_id="c31",
        engine_mode="local",
    )
    msg = asyncio.run(director_chat.send_director_chat_message("p1", body, None))["assistant_message"]
    assert len(msg["actions"]) == 2
    # Auto-chained onto act_1 by form_id scope
    assert msg["actions"][1]["depends_on"] == ["act_1"]

    # Attempting act_2 before act_1 is blocked server-side (409)
    req = Mock()
    req.app.state.ws_hub = None
    req.app.state.job_manager = job_queue.JobManager(AsyncMock())
    req.state.director_user = None
    with pytest.raises(HTTPException, match="409"):
        _apply(msg, "act_2", req)

    # Apply act_1: updates descriptions and pins frame -1 (frame 5 => value 150) as primary source ref
    res1 = _apply(msg, "act_1", req)
    assert res1["ui_intent"] == {"kind": "refresh_characters", "form_id": "frm_ironhorn_primary"}
    with db.db_conn() as conn:
        frm = dict(conn.execute("SELECT * FROM character_forms WHERE id='frm_ironhorn_primary'").fetchone())
        assert "U-shaped row of sharp white teeth" in frm["target_description"]
        assert "Polluted" not in frm["source_description"]
        p_src = conn.execute(
            "SELECT * FROM character_media WHERE form_id='frm_ironhorn_primary' AND bank='source' AND is_primary=1"
        ).fetchone()
        assert p_src is not None and p_src["origin"] == "director_chat" and p_src["view_angle"] == "front"
        with Image.open(p_src["file_path"]) as im:
            assert abs(im.getpixel((5, 5))[0] - 150) <= 3

    # Apply act_2: queues sheet_autopilot with force_regenerate_hero + custom_hero_directive
    res2 = _apply(res1["message"], "act_2", req)
    assert len(res2["queued_jobs"]) == 1
    job = res2["queued_jobs"][0]
    assert job["job_type"] == "sheet_autopilot"
    payload = json.loads(job["payload_json"])
    assert payload["form_ids"] == ["frm_ironhorn_primary"]
    assert payload["force_regenerate_hero"] is True
    assert payload["replace_existing_views"] is True
    assert payload["run_source_scout"] is False
    assert "sharp white teeth" in payload["custom_hero_directive"]

    # Undo act_1 restores original descriptions, removes pinned source ref, restores src_old as primary
    undo_res = asyncio.run(director_chat.undo_director_chat_action("p1", res2["message"]["id"], "act_1", req))
    assert "act_1" not in undo_res["message"]["applied_action_ids"]
    with db.db_conn() as conn:
        frm = dict(conn.execute("SELECT * FROM character_forms WHERE id='frm_ironhorn_primary'").fetchone())
        assert frm["target_description"] == "Generic olive-green figure"
        assert frm["source_description"] == "Polluted mismatched creature description"
        p_src = conn.execute(
            "SELECT id FROM character_media WHERE form_id='frm_ironhorn_primary' AND bank='source' AND is_primary=1"
        ).fetchone()
        assert p_src["id"] == "src_old"


def test_rebuild_character_sheet_blocks_frontier_for_local_only_user(bible_env, monkeypatch):
    provider = bible_env["provider"]
    provider.return_value = (
        {
            "reply": "Rebuild",
            "actions": [
                {
                    "type": "rebuild_character_sheet",
                    "form_id": "frm_ironhorn_primary",
                    "allow_frontier": True,
                    "design_directive": "Add heavy crest chest with teeth.",
                }
            ],
        },
        "local",
    )
    body = director_chat.DirectorChatSendRequest(message="Rebuild Ironhorn target style", engine_mode="local")
    msg = asyncio.run(director_chat.send_director_chat_message("p1", body, None))["assistant_message"]
    req = Mock()
    req.app.state.ws_hub = None
    req.app.state.job_manager = job_queue.JobManager(AsyncMock())
    req.state.director_user = {"role": "user", "can_use_frontier": 0}
    with pytest.raises(HTTPException, match="403"):
        asyncio.run(director_chat.apply_director_chat_action("p1", msg["id"], "act_1", req))


def test_sheet_autopilot_force_redesign_injects_directive_and_promotes_turnaround(bible_env, monkeypatch):
    tmp = bible_env["tmp"]
    monkeypatch.setattr("app.embedder.compute_image_embedding_with_model", lambda *a, **kw: (None, None))
    monkeypatch.setattr(sheet_autopilot, "_can_use_frontier_image", lambda allow: (False, "disabled"))

    seen_prompts: list[str] = []
    seen_rubrics: list[str] = []

    async def fake_studio(payload: dict):
        seen_prompts.append(payload.get("prompt") or "")
        mid = db.new_id("cmed")
        out_p = tmp / f"{mid}_{payload['view_angle']}.png"
        Image.new("RGB", (96, 96), (90, 140, 60)).save(out_p)
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO character_media (
                    id, form_id, bank, view_angle, file_path, is_primary, is_sheet,
                    origin, style_profile_id, created_at
                ) VALUES (?, ?, 'target', ?, ?, 0, 0, 'studio_generated', ?, 'now')
                """,
                (mid, payload["form_id"], payload["view_angle"], str(out_p), payload.get("style_profile_id")),
            )
        return mid

    async def fake_eval(**kwargs):
        seen_rubrics.append(kwargs.get("taste_rubric") or "")
        return {
            "score_10": 9.1,
            "passed": True,
            "angle_correct": True,
            "identity_consistent": True,
            "artifacts_or_hallucinations": False,
            "defect_summary": "Clean accurate view",
            "repair_instruction": "",
        }

    directive = "Must feature open rhino lower-jaw chest with white teeth and brown rhino-hide hood."
    summary = asyncio.run(
        sheet_autopilot.run_cast_sheet_autopilot(
            "p1",
            form_ids=["frm_ironhorn_primary"],
            characters_only=False,
            run_source_scout=False,
            allow_frontier=False,
            local_candidates_per_angle=1,
            force_regenerate_hero=True,
            replace_existing_views=True,
            custom_hero_directive=directive,
            studio_runner_fn=fake_studio,
            evaluator_fn=fake_eval,
        )
    )
    assert summary["heroes_generated_local"] == 1
    assert summary["turnaround_sheets_stitched"] == 1
    assert all(directive in p for p in seen_prompts)
    assert seen_rubrics and all(directive in r for r in seen_rubrics)
    with db.db_conn() as conn:
        prim = conn.execute(
            "SELECT id, is_sheet, origin FROM character_media WHERE form_id='frm_ironhorn_primary' AND bank='target' AND is_primary=1"
        ).fetchone()
        assert prim is not None and int(prim["is_sheet"]) == 1 and prim["origin"] == "sheet_autopilot"


def test_update_character_transformation_card_undo_and_auto_resolution(bible_env):
    from app import characters_service

    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO characters (id, series_name, name, entity_category, created_at, updated_at)
            VALUES ('ch_raptorix', 'Chrono Vanguard', 'Raptorix', 'character', 'now', 'now')
            """
        )
        conn.execute(
            """
            INSERT INTO character_forms (
                id, character_id, name, form_type, source_description, target_description,
                geometry_mode, created_at, updated_at
            ) VALUES
                ('frm_dino_alt', 'ch_raptorix', 'Alternate (1)', 'alternate', 'Creature', 'VFX Creature', 'silhouette_lock', 'now', 'now'),
                ('frm_dino_primary', 'ch_raptorix', 'Primary', 'primary', 'Warrior', 'VFX Warrior', 'silhouette_lock', 'now', 'now')
            """
        )
        conn.execute(
            "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES ('c31', 'frm_dino_alt', 1), ('c31', 'frm_dino_primary', 2)"
        )

    provider = bible_env["provider"]
    provider.return_value = (
        {
            "reply": "Saving Raptorix's canonical alternate-to-primary transformation choreography.",
            "actions": [
                {
                    "type": "update_character_transformation",
                    "label": "Save Raptorix Transformation Beats",
                    "character_id": "ch_raptorix",
                    "transformation_patch": {
                        "direction": "alternate_to_primary",
                        "summary": "Raptorix transitions upright from alternate creature look into primary armored warrior.",
                        "opening_beat": "The dorsal plating tilts steeply upward toward his back as the torso rises upright.",
                        "midpoint_beat": "The dorsal crest swings rapidly forward and folds flat across the center of the metallic blue chest while armored arms unfold from the sides.",
                        "lock_in_beat": "His primary helmeted head locks straight up between his shoulders while the folded crest plate remains locked on his chest.",
                        "anti_morph_negatives": "double head, neck morph, duplicate head, melting limbs",
                        "mid_anchor_guidance": "Dorsal crest folded flat across chest, no helmeted head above shoulders yet.",
                    },
                }
            ],
        },
        "local",
    )

    body = director_chat.DirectorChatSendRequest(
        message="Save Raptorix's alternate to primary transformation beats so we reuse them.",
        chunk_id="c31",
        engine_mode="local",
    )
    res = asyncio.run(director_chat.send_director_chat_message("p1", body, None))
    prompt = provider.await_args.kwargs["prompt"]
    assert "character_id=ch_raptorix" in prompt
    msg = res["assistant_message"]
    assert len(msg["actions"]) == 1
    assert msg["actions"][0]["type"] == "update_character_transformation"

    req = Mock()
    req.app.state.ws_hub = None
    req.app.state.job_manager = job_queue.JobManager(AsyncMock())
    req.state.director_user = None
    applied = _apply(msg, "act_1", req)
    assert applied["ui_intent"] == {"kind": "refresh_characters", "character_id": "ch_raptorix"}

    with db.db_conn() as conn:
        resolved = characters_service.resolve_chunk_transformation_beats(conn, "c31", has_end_anchor=True)
        assert resolved is not None
        assert resolved["character_id"] == "ch_raptorix"
        assert resolved["direction"] == "alternate_to_primary"
        assert "tilts steeply upward" in resolved["prompt_block"]
        assert "folds flat across" in resolved["prompt_block"]
        assert "locks straight up between his shoulders" in resolved["prompt_block"]
        assert "double head" in resolved["anti_morph_negatives"]
        # Reverse pass should NOT inject forward alternate_to_primary beats when primary_to_alternate is undefined
        assert characters_service.resolve_chunk_transformation_beats(conn, "c31", has_end_anchor=True, reverse_pass=True) is None

        # Non-transformation shot (single form + no end anchor) does not inject transformation beats
        conn.execute("DELETE FROM chunk_character_forms WHERE chunk_id='c31' AND form_id='frm_dino_primary'")
        assert characters_service.resolve_chunk_transformation_beats(conn, "c31", has_end_anchor=False) is None
        # Single opening alternate form + pinned end anchor still resolves alternate_to_primary beats
        assert characters_service.resolve_chunk_transformation_beats(conn, "c31", has_end_anchor=True) is not None

    # Undo restores original empty transformation_beats_json
    undone = asyncio.run(director_chat.undo_director_chat_action("p1", applied["message"]["id"], "act_1", req))
    assert "act_1" not in undone["message"]["applied_action_ids"]
    with db.db_conn() as conn:
        row = conn.execute("SELECT transformation_beats_json FROM characters WHERE id='ch_raptorix'").fetchone()
        assert row["transformation_beats_json"] == "{}"
