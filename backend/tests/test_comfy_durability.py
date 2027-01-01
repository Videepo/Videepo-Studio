import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from websockets.exceptions import ConnectionClosed
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import comfy_client, config, db, job_queue


def test_fetch_history_tolerates_read_timeout(monkeypatch):
    """A transient httpx.ReadTimeout during heavy ComfyUI VRAM reload returns None instead of aborting."""
    client = comfy_client.ComfyClient("http://127.0.0.1:8189")

    class TimeoutAsyncClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url):
            raise httpx.ReadTimeout("")

    monkeypatch.setattr(comfy_client.httpx, "AsyncClient", TimeoutAsyncClient)
    res = asyncio.run(client._fetch_history("pid-timeout"))
    assert res is None


def test_wait_ws_survives_connection_closed_and_returns_completed(monkeypatch):
    """If ComfyUI drops WebSocket mid-load but finishes the prompt, ComfyClient recovers cleanly."""
    client = comfy_client.ComfyClient("http://127.0.0.1:8189")

    class DroppingWS:
        async def recv(self):
            raise ConnectionClosed(None, None)

    done_entry = {"status": {"status_str": "success", "completed": True}, "outputs": {"30": {"images": []}}}
    monkeypatch.setattr(client, "inspect_prompt_state", AsyncMock(return_value=("completed", done_entry)))

    res = asyncio.run(client._wait_ws_for_prompt(DroppingWS(), "pid-123", {}, timeout_sec=60))
    assert res == done_entry


def test_chained_end_anchor_uses_frontier_nano_banana_without_vram_swap(tmp_path, monkeypatch):
    """When Google Frontier image_edit is available, Chained End Anchor skips local FLUX.2 VRAM swap."""
    monkeypatch.delenv("VIDEEPO_DATABASE_URL", raising=False)
    monkeypatch.setattr(config, "DATABASE_URL", "")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "durability.db")
    db.init_db()

    start_kf = tmp_path / "start_kf.png"
    src_clip = tmp_path / "src.mp4"
    Image.new("RGB", (64, 48), (40, 80, 120)).save(start_kf)
    src_clip.write_bytes(b"stub")

    with db.db_conn() as conn:
        conn.execute(
            """INSERT INTO projects (id, name, work_dir, width, height, created_at, updated_at)
               VALUES ('p1', 'Studio', ?, 64, 48, 't', 't')""",
            (str(tmp_path),),
        )
        conn.execute(
            """INSERT INTO chunks (id, project_id, chunk_index, scene_index, start_sec, end_sec,
                                   duration_sec, original_frame_count, wan_length, ltx_length, source_clip_av_path)
               VALUES ('c1', 'p1', 240, 1, 0, 5, 5, 93, 97, 97, ?)""",
            (str(src_clip),),
        )

    def fake_extract(clip_p, fidx, out_p):
        Image.new("RGB", (64, 48), (90, 90, 90)).save(out_p)
        return fidx, 93

    async def fake_frontier_edit(*, output_path, **kwargs):
        assert kwargs["requested_model_id"] == "frontier_nano_banana"
        assert kwargs["is_automation"] is False
        Image.new("RGB", (64, 48), (95, 95, 95)).save(output_path)
        return {"provider": "google", "model_used": "gemini-nano-banana-3"}

    monkeypatch.setattr(job_queue.media, "extract_specific_frame", fake_extract)
    monkeypatch.setattr(job_queue.media, "compute_edge_alignment_score", lambda a, b: 0.85)
    monkeypatch.setattr(job_queue.frontier, "get_frontier_settings", lambda: {"strict_local_only": False})
    monkeypatch.setattr(
        job_queue.frontier,
        "resolve_capability_provider",
        lambda cap: {"available": True, "provider": "google"},
    )
    monkeypatch.setattr(job_queue.frontier, "run_frontier_image_edit", fake_frontier_edit)

    mgr = job_queue.JobManager(AsyncMock())
    ensure_loaded = AsyncMock()
    monkeypatch.setattr(mgr, "_ensure_model_loaded", ensure_loaded)
    monkeypatch.setattr(mgr, "_mark_job", Mock())
    monkeypatch.setattr(mgr, "_broadcast_job", AsyncMock())

    proj = {"id": "p1", "work_dir": str(tmp_path), "width": 64, "height": 48, "comfy_url": "http://127.0.0.1:8189"}
    chunk = {"id": "c1", "chunk_index": 240, "original_frame_count": 93, "source_clip_av_path": str(src_clip)}

    res = asyncio.run(mgr._ensure_chained_anchor_keyframes(proj, chunk, start_kf, "start_end", "job_1"))
    assert "end" in res and Path(res["end"]["path"]).is_file()
    # Critical invariant: local FLUX.2 was NEVER loaded (zero 35GB VRAM swap!)
    ensure_loaded.assert_not_awaited()
