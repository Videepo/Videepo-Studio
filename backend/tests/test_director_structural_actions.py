"""Offline tests for Director Chat structural chunk actions & neighbor context (v0.9.11)."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import chunk_coalesce, chunk_split, config, db
from app.director_actions import DIRECTOR_CHAT_SCHEMA, normalize_card
from app.director_skills import loader as skill_loader
from app.routes import director_chat


@pytest.fixture
def struct_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VIDEEPO_DATABASE_URL", raising=False)
    monkeypatch.setattr(config, "DATABASE_URL", "")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "studio.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    db.init_db()

    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO projects (id, name, series_name, work_dir, width, height, created_at, updated_at)
            VALUES ('p1', 'Chrono Vanguard S01E01', 'Chrono Vanguard', ?, 1280, 720, 'now', 'now')
            """,
            (str(tmp_path),),
        )
        chunks = [
            ("c167", 167, 40, 100.0, 102.0, 2.0, 48),
            ("c168", 168, 41, 102.0, 104.5, 2.5, 60),
            ("c169", 169, 42, 104.5, 105.0, 0.5, 11),
            ("c170", 170, 42, 105.0, 106.9, 1.9, 46),
        ]
        for cid, cidx, sidx, s0, s1, dur, frames in chunks:
            conn.execute(
                """
                INSERT INTO chunks (
                    id, project_id, chunk_index, scene_index, start_sec, end_sec,
                    duration_sec, original_frame_count, wan_length, ltx_length
                ) VALUES (?, 'p1', ?, ?, ?, ?, ?, ?, 49, 49)
                """,
                (cid, cidx, sidx, s0, s1, dur, frames),
            )
        conn.execute(
            """
            INSERT INTO keyframe_takes (id, chunk_id, version, model_id, file_path, is_active, created_at)
            VALUES ('kf_170', 'c170', 1, 'frontier_nano_banana', '/tmp/kf170.png', 1, 'now')
            """
        )
        conn.execute(
            """
            INSERT INTO video_takes (id, chunk_id, version, model_id, file_path, is_active, created_at)
            VALUES ('vt_168', 'c168', 1, 'minimax_h3', '/tmp/vt168.mp4', 1, 'now')
            """
        )
    return tmp_path


def _make_request():
    ws_hub = SimpleNamespace(broadcast=AsyncMock())
    app = SimpleNamespace(state=SimpleNamespace(job_manager=None, ws_hub=ws_hub))
    return SimpleNamespace(app=app, state=SimpleNamespace(director_user=None)), ws_hub


def _insert_assistant_msg(actions: list[dict], chunk_id: str = "c168", chunk_index: int = 168) -> str:
    msg_id = db.new_id("dcm")
    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO director_chat_messages (
                id, project_id, chunk_id, chunk_index, role, content,
                actions_json, applied_action_ids_json, undo_snapshots_json, provider_model, created_at
            ) VALUES (?, 'p1', ?, ?, 'assistant', 'Plan ready.', ?, '[]', '{}', 'test-model', 'now')
            """,
            (msg_id, chunk_id, chunk_index, json.dumps(actions)),
        )
    return msg_id


def test_neighbor_context_injected_in_workspace_context(struct_env):
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id='p1'").fetchone())
        c168 = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id='c168'").fetchone())
        ctx, _ = director_chat._build_workspace_context(conn, proj, c168, [], include_frame=False)

    assert "ACTIVE CHUNK: #0168 (id=c168" in ctx
    assert "ADJACENT CHUNKS:" in ctx
    assert "prev=#0167(id=c167" in ctx
    assert "next=#0169(id=c169, S42, 11f" in ctx
    assert "next+1=#0170(id=c170, S42, 46f" in ctx
    assert "kf=yes" in ctx


def test_schema_includes_new_structural_actions():
    card_def = DIRECTOR_CHAT_SCHEMA["$defs"]["_Card"]
    enum_vals = set(card_def["properties"]["type"]["enum"])
    assert {"split_chunk", "merge_adjacent_chunks", "shift_chunk_boundary"}.issubset(enum_vals)
    for field in ("merge_chunk_ids", "target_chunk_id", "shift_frames", "archive_rendered_takes"):
        assert field in card_def["required"]


def test_normalize_card_validation_for_structural_actions(struct_env):
    with db.db_conn() as conn:
        # 1. Valid split_chunk
        sp = normalize_card(
            conn, "p1", "c168",
            {"id": "act_1", "type": "split_chunk", "chunk_id": "c168", "split_frame": 48},
        )
        assert sp["split_frame"] == 48

        # Out-of-bounds split_frame rejected
        with pytest.raises(ValueError):
            normalize_card(
                conn, "p1", "c168",
                {"id": "act_1", "type": "split_chunk", "chunk_id": "c168", "split_frame": 60},
            )

        # 2. Valid merge_adjacent_chunks (reordered chronologically, defaults archive_rendered_takes=True)
        mg = normalize_card(
            conn, "p1", "c168",
            {"id": "act_1", "type": "merge_adjacent_chunks", "merge_chunk_ids": ["c170", "c169"]},
        )
        assert mg["merge_chunk_ids"] == ["c169", "c170"]
        assert mg["chunk_id"] == "c169"
        assert mg["chunk_index"] == 169
        assert mg["archive_rendered_takes"] is True

        # Non-contiguous merge rejected
        with pytest.raises(ValueError):
            normalize_card(
                conn, "p1", "c168",
                {"id": "act_1", "type": "merge_adjacent_chunks", "merge_chunk_ids": ["c168", "c170"]},
            )

        # 3. Valid shift_chunk_boundary
        sh = normalize_card(
            conn, "p1", "c168",
            {"id": "act_1", "type": "shift_chunk_boundary", "chunk_id": "c168", "target_chunk_id": "c169", "shift_frames": 12},
        )
        assert sh["target_chunk_id"] == "c169"
        assert sh["shift_frames"] == 12
        assert sh["archive_rendered_takes"] is True

        # Non-adjacent shift target rejected
        with pytest.raises(ValueError):
            normalize_card(
                conn, "p1", "c168",
                {"id": "act_1", "type": "shift_chunk_boundary", "chunk_id": "c168", "target_chunk_id": "c170", "shift_frames": 10},
            )

        # Structural fields on unrelated action rejected
        with pytest.raises(ValueError):
            normalize_card(
                conn, "p1", "c168",
                {"id": "act_1", "type": "jump_to_chunk", "chunk_id": "c168", "merge_chunk_ids": ["c168", "c169"]},
            )


def test_apply_split_and_merge_actions(struct_env, monkeypatch):
    split_calls = []

    def fake_split(project_id, chunk_id, split_frame, preserve_part_a_takes=True):
        split_calls.append((project_id, chunk_id, split_frame, preserve_part_a_takes))
        return {"part_a_chunk_id": chunk_id, "part_b_chunk_id": "c168_b"}

    merge_calls = []

    def fake_merge(project_id, groups, new_max_chunk_frames=None, archive_rendered_takes=False):
        merge_calls.append((project_id, groups, archive_rendered_takes))
        return {"modified_chunk_ids": [groups[0]["lead_chunk_id"]]}

    monkeypatch.setattr(chunk_split, "execute_chunk_split", fake_split)
    monkeypatch.setattr(chunk_coalesce, "execute_chunk_groups_merge", fake_merge)

    # Apply split_chunk
    msg_id = _insert_assistant_msg([
        {"id": "act_1", "type": "split_chunk", "label": "Split #0168 at f48", "chunk_id": "c168", "split_frame": 48}
    ])
    req, ws_hub = _make_request()
    res = asyncio.run(director_chat.apply_director_chat_action("p1", msg_id, "act_1", req))
    assert split_calls == [("p1", "c168", 48, True)]
    assert "act_1" in res["message"]["applied_action_ids"]
    assert res["ui_intent"] == {"kind": "refresh_project", "chunk_id": "c168"}
    ws_hub.broadcast.assert_awaited_once_with("project_updated", {"project_id": "p1", "chunk_id": "c168"})

    # Apply merge_adjacent_chunks (#169 + #170)
    msg_id2 = _insert_assistant_msg([
        {
            "id": "act_1",
            "type": "merge_adjacent_chunks",
            "label": "Merge #0169 + #0170",
            "merge_chunk_ids": ["c169", "c170"],
            "archive_rendered_takes": True,
        }
    ], chunk_id="c169", chunk_index=169)
    req2, ws_hub2 = _make_request()
    res2 = asyncio.run(director_chat.apply_director_chat_action("p1", msg_id2, "act_1", req2))
    assert len(merge_calls) == 1
    assert merge_calls[0][0] == "p1"
    assert merge_calls[0][1][0]["lead_chunk_id"] == "c169"
    assert merge_calls[0][1][0]["absorbed_chunk_ids"] == ["c170"]
    assert merge_calls[0][2] is True
    assert res2["ui_intent"] == {"kind": "refresh_project", "chunk_id": "c169"}
    ws_hub2.broadcast.assert_awaited_once_with("project_updated", {"project_id": "p1", "chunk_id": "c169"})


def test_apply_shift_chunk_boundary_to_next(struct_env, monkeypatch):
    events = []

    def fake_split(project_id, chunk_id, split_frame, preserve_part_a_takes=True):
        events.append(("split", chunk_id, split_frame))
        # Simulate split inserting c168_tail at index 169 and bumping c169 -> 170, c170 -> 171
        with db.db_conn() as conn:
            conn.execute("UPDATE chunks SET chunk_index = chunk_index + 10000 WHERE project_id='p1' AND chunk_index > 168")
            conn.execute("UPDATE chunks SET chunk_index = chunk_index - 9999 WHERE project_id='p1' AND chunk_index > 10000")
            conn.execute(
                """
                INSERT INTO chunks (
                    id, project_id, chunk_index, scene_index, start_sec, end_sec,
                    duration_sec, original_frame_count, wan_length, ltx_length
                ) VALUES ('c168_tail', 'p1', 169, 41, 104.0, 104.5, 0.5, 12, 13, 13)
                """
            )
            conn.execute("UPDATE chunks SET original_frame_count = 48 WHERE id = 'c168'")
        return {"part_a_chunk_id": "c168", "part_b_chunk_id": "c168_tail"}

    def fake_merge(project_id, groups, new_max_chunk_frames=None, archive_rendered_takes=False):
        events.append(("merge", groups[0]["lead_chunk_id"], groups[0]["absorbed_chunk_ids"], archive_rendered_takes))
        return {"modified_chunk_ids": [groups[0]["lead_chunk_id"]]}

    monkeypatch.setattr(chunk_split, "execute_chunk_split", fake_split)
    monkeypatch.setattr(chunk_coalesce, "execute_chunk_groups_merge", fake_merge)

    msg_id = _insert_assistant_msg([
        {
            "id": "act_1",
            "type": "shift_chunk_boundary",
            "label": "Move last 12f of #0168 into #0169",
            "chunk_id": "c168",
            "target_chunk_id": "c169",
            "shift_frames": 12,
        }
    ])
    req, ws_hub = _make_request()
    res = asyncio.run(director_chat.apply_director_chat_action("p1", msg_id, "act_1", req))
    assert events == [
        ("split", "c168", 48),  # 60 - 12 = 48
        ("merge", "c168_tail", ["c169"], True),
    ]
    assert "act_1" in res["message"]["applied_action_ids"]
    assert res["ui_intent"] == {"kind": "refresh_project", "chunk_id": "c168_tail"}
    ws_hub.broadcast.assert_awaited_once_with("project_updated", {"project_id": "p1", "chunk_id": "c168_tail"})


def test_structural_action_blocked_when_jobs_active(struct_env):
    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO jobs (id, project_id, chunk_id, chunk_index, job_type, model_id, status, created_at)
            VALUES ('job_1', 'p1', 'c168', 168, 'video', 'minimax_h3', 'running', 'now')
            """
        )
    msg_id = _insert_assistant_msg([
        {"id": "act_1", "type": "merge_adjacent_chunks", "merge_chunk_ids": ["c169", "c170"]}
    ], chunk_id="c169", chunk_index=169)
    req, _ = _make_request()
    with pytest.raises(HTTPException) as exc:
        asyncio.run(director_chat.apply_director_chat_action("p1", msg_id, "act_1", req))
    assert exc.value.status_code == 409


def test_boundary_skill_selected_for_split_merge_query():
    skills = skill_loader.select_harness_skills(
        "Merge #169 into #170 and shift the boundary of #168 by 12 frames",
        max_skills=3,
    )
    ids = [s.id for s in skills]
    assert "chunk_boundaries_and_merging" in ids
