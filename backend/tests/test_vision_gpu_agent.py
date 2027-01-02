"""Unit and API tests for remote Vision vLLM lifecycle via videepo-gpu-agent."""
from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from app import auth, gpu_agent_client
from app.vision import VisionClient


def test_gpu_agent_vision_status_wake_and_sleep_endpoints(monkeypatch):
    import gpu_agent

    monkeypatch.setenv("VIDEEPO_GPU_AGENT_TOKEN", "vis-tok")
    state = {
        "container": "videepo-vision-vllm",
        "container_state": "exited",
        "restart_policy": "unless-stopped",
        "available": True,
        "ready": False,
        "starting": False,
        "sleeping": True,
        "models": [],
        "url": "http://127.0.0.1:11434",
    }
    calls = []

    monkeypatch.setattr(gpu_agent, "_probe_vision_vllm_sync", lambda: dict(state))

    class _FakeProc:
        returncode = 0
        stdout = "videepo-vision-vllm\n"
        stderr = ""

    def _fake_run(cmd, **_kw):
        calls.append(list(cmd))
        if cmd[:2] == ["docker", "start"]:
            state["container_state"] = "running"
            state["starting"] = True
            state["sleeping"] = False
        elif cmd[:2] == ["docker", "stop"]:
            state["container_state"] = "exited"
            state["starting"] = False
            state["ready"] = False
            state["sleeping"] = True
        return _FakeProc()

    monkeypatch.setattr(gpu_agent.subprocess, "run", _fake_run)

    with TestClient(gpu_agent.app) as client:
        # Unauthenticated blocked
        assert client.get("/vision/status").status_code == 401

        hdrs = {"X-Videepo-Agent-Token": "vis-tok"}
        r_st = client.get("/vision/status", headers=hdrs)
        assert r_st.status_code == 200
        assert r_st.json()["container_state"] == "exited"
        assert r_st.json()["restart_policy"] == "unless-stopped"

        r_wk = client.post("/vision/wake", headers=hdrs, json={"wait_sec": 0})
        assert r_wk.status_code == 200
        assert r_wk.json()["action"] == "docker_start"
        assert r_wk.json()["starting"] is True

        r_sl = client.post("/vision/sleep", headers=hdrs)
        assert r_sl.status_code == 200
        assert r_sl.json()["action"] == "docker_stop"
        assert r_sl.json()["sleeping"] is True

    assert ["docker", "start", "videepo-vision-vllm"] in calls
    assert ["docker", "stop", "videepo-vision-vllm"] in calls


def test_vision_client_k3s_remote_gpu_agent_park_wake_and_sleep(monkeypatch):
    vc = VisionClient("http://198.51.100.10:11434", "qwen3-vl-32b-nvfp4")
    # Simulate K3s pod: no local docker CLI + Vision HTTP currently unreachable
    monkeypatch.setattr(vc, "_docker_container_state", lambda: None)
    monkeypatch.setattr(gpu_agent_client, "is_configured", lambda: True)

    async def _fail_get(self, url, *a, **kw):
        raise RuntimeError("connection refused")

    import httpx

    monkeypatch.setattr(httpx.AsyncClient, "get", _fail_get)

    # 1) Parked container on Windows surfaces as online=True, sleeping=True, remote_gpu_agent=True
    monkeypatch.setattr(
        gpu_agent_client,
        "get_remote_vision_status_sync",
        lambda timeout=4.0: {"available": True, "container_state": "exited", "starting": False, "ready": False, "sleeping": True},
    )
    h_parked = asyncio.run(vc.check_health())
    assert h_parked["online"] is True
    assert h_parked["sleeping"] is True
    assert h_parked["sleep_mode_supported"] is True
    assert h_parked["remote_gpu_agent"] is True

    # 2) Starting container surfaces as online=False, starting=True
    monkeypatch.setattr(
        gpu_agent_client,
        "get_remote_vision_status_sync",
        lambda timeout=4.0: {"available": True, "container_state": "running", "starting": True, "ready": False, "sleeping": False},
    )
    h_starting = asyncio.run(vc.check_health())
    assert h_starting["online"] is False
    assert h_starting["starting"] is True
    assert h_starting["remote_gpu_agent"] is True

    # 3) ensure_awake triggers remote wake cleanly
    woke_calls = []
    monkeypatch.setattr(
        gpu_agent_client,
        "wake_remote_vision_sync",
        lambda wait_sec=0.0, timeout=45.0: woke_calls.append(wait_sec) or {"ok": True, "ready": True, "action": "already_ready"},
    )
    assert asyncio.run(vc.ensure_awake()) is True
    assert len(woke_calls) == 1

    # 4) unload_vram triggers remote sleep cleanly
    sleep_calls = []
    monkeypatch.setattr(
        gpu_agent_client,
        "sleep_remote_vision_sync",
        lambda timeout=45.0: sleep_calls.append(True) or {"ok": True, "action": "docker_stop"},
    )
    asyncio.run(vc.unload_vram())
    assert sleep_calls == [True]


def test_system_vision_wake_and_sleep_api_routes(tmp_path: Path, monkeypatch):
    from app import db
    from app.main import app

    monkeypatch.setattr(db.config, "DB_PATH", tmp_path / "test_vis_api.db")
    monkeypatch.setattr(db.config, "DATA_DIR", tmp_path)
    db.init_db()
    monkeypatch.setattr(auth, "_is_direct_localhost", lambda request: True)
    monkeypatch.setattr(VisionClient, "_docker_container_state", lambda self: None)
    monkeypatch.setattr(gpu_agent_client, "is_configured", lambda: True)
    monkeypatch.setattr(
        gpu_agent_client,
        "wake_remote_vision_sync",
        lambda wait_sec=0.0, timeout=45.0: {"ok": True, "action": "docker_start", "starting": True, "ready": False},
    )
    monkeypatch.setattr(
        gpu_agent_client,
        "get_remote_vision_status_sync",
        lambda timeout=4.0: {"available": True, "container_state": "running", "starting": True, "ready": False, "sleeping": False},
    )
    slept = []
    monkeypatch.setattr(
        gpu_agent_client,
        "sleep_remote_vision_sync",
        lambda timeout=45.0: slept.append(True) or {"ok": True, "action": "docker_stop"},
    )

    with TestClient(app) as client:
        r_w = client.post("/api/v1/system/vision/wake")
        assert r_w.status_code == 200
        d = r_w.json()
        assert d["ok"] is True
        assert d["action"] == "gpu_agent:docker_start"

        r_s = client.post("/api/v1/system/vision/sleep")
        assert r_s.status_code == 200
        assert r_s.json()["ok"] is True
        assert slept == [True]
