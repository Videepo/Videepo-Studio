from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

from app import doctor, gpu_bootstrap, main


def _check_map(report: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {c["id"]: c for c in report["checks"]}


def test_doctor_tier_s_workstation_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_bootstrap.gpu_agent_client, "is_configured", lambda: False)
    comfy_probe = {
        "online": True,
        "url": "http://127.0.0.1:8189",
        "system": {
            "comfyui_version": "0.37.0",
            "pytorch_version": "2.13.0+cu130",
            "argv": ["main.py", "--listen", "127.0.0.1", "--port", "8189"],
        },
        "devices": [{"name": "NVIDIA RTX PRO 6000 Blackwell", "vram_total": int(96.0 * (1024**3))}],
        "nodes": {"SAM3_VideoTrack", "SDPoseKeypointExtractor", "VHS_VideoCombine", "MiniMaxH3ReferenceToVideo"},
        "models": {
            "checkpoints": [
                "ltx-2.3-22b-dev-fp8.safetensors",
                "sam3.1_multiplex_fp16.safetensors",
            ],
            "diffusion_models": [
                "flux2_dev_fp8mixed.safetensors",
                "qwen_image_edit_2511_bf16.safetensors",
                "minimax_h3_nvfp4.safetensors",
            ],
            "vaes": ["flux2-vae.safetensors"],
        },
    }
    vision_probe = {
        "online": True,
        "provider": "vllm",
        "url": "http://127.0.0.1:11434",
        "models": ["qwen3-vl-32b-nvfp4"],
        "sleeping": False,
        "starting": False,
    }
    blender_probe = {"available": True, "transport": "local", "version": "4.3.2"}

    rep = gpu_bootstrap.run_doctor_sync(
        comfy_root=tmp_path,
        gpu_probe_override={"name": "NVIDIA RTX PRO 6000 Blackwell", "vram_gb": 96.0, "compute_cap": 12.0},
        comfy_probe_override=comfy_probe,
        vision_probe_override=vision_probe,
        blender_probe_override=blender_probe,
    )
    checks = _check_map(rep)
    assert rep["tier"] == "tier_s"
    assert rep["summary"]["fail"] == 0
    assert rep["summary"]["ready"] is True
    assert checks["comfyui"]["status"] == "pass"
    assert checks["custom_nodes"]["status"] == "pass"
    assert checks["tier_models"]["status"] == "pass"
    assert checks["vision_vlm"]["status"] == "pass"
    assert checks["blender_3d"]["status"] == "pass"


def test_doctor_tier_b_12gb_flags_and_missing_gguf_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_bootstrap.gpu_agent_client, "is_configured", lambda: False)
    comfy_probe = {
        "online": True,
        "url": "http://127.0.0.1:8189",
        "system": {
            "comfyui_version": "0.18.2",
            "pytorch_version": "2.11.0+cu130",
            "argv": ["main.py", "--listen", "127.0.0.1", "--port", "8189"],
        },
        "devices": [{"name": "NVIDIA RTX A2000 12GB", "vram_total": int(12.0 * (1024**3))}],
        "nodes": set(),
        "models": {},
    }
    vision_probe = {
        "online": False,
        "provider": "unknown",
        "url": "http://127.0.0.1:11434",
        "models": [],
        "sleeping": False,
        "starting": False,
    }
    rep = gpu_bootstrap.run_doctor_sync(
        comfy_root=tmp_path,
        gpu_probe_override={"name": "NVIDIA RTX A2000 12GB", "vram_gb": 12.0, "compute_cap": 8.6},
        comfy_probe_override=comfy_probe,
        vision_probe_override=vision_probe,
        blender_probe_override={"available": False, "transport": "none", "version": None},
    )
    checks = _check_map(rep)
    assert rep["tier"] == "tier_b"
    assert rep["summary"]["ready"] is False
    assert checks["comfyui"]["status"] == "warn"
    assert "--reserve-vram 2.5 --disable-cuda-malloc" in checks["comfyui"]["fix"]
    assert checks["custom_nodes"]["status"] == "fail"
    assert "ComfyUI-GGUF" in checks["custom_nodes"]["detail"]
    assert checks["tier_models"]["status"] == "fail"
    assert "--download-models --required-only" in checks["tier_models"]["fix"]
    assert checks["vision_vlm"]["status"] == "warn"
    assert "ollama pull qwen3-vl:8b" in checks["vision_vlm"]["fix"]
    assert checks["blender_3d"]["status"] == "warn"


def test_doctor_tier_b_12gb_ready_with_gguf_and_ollama(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_bootstrap.gpu_agent_client, "is_configured", lambda: False)
    comfy_probe = {
        "online": True,
        "url": "http://127.0.0.1:8189",
        "system": {
            "comfyui_version": "0.18.2",
            "pytorch_version": "2.11.0+cu130",
            "argv": ["main.py", "--reserve-vram", "2.5", "--disable-cuda-malloc", "--port", "8189"],
        },
        "devices": [{"name": "NVIDIA RTX A2000 12GB", "vram_total": int(12.0 * (1024**3))}],
        "nodes": {"UnetLoaderGGUF"},
        "models": {
            "gguf_unets": [
                "flux-2-klein-9b-Q6_K.gguf",
                "ltx-2.3-22b-dev-Q3_K_M.gguf",
            ],
            "text_encoders": [
                "qwen_3_8b_fp8mixed.safetensors",
                "gemma_3_12B_it_fp8_scaled.safetensors",
                "ltx-2.3-22b-dev_embeddings_connectors.safetensors",
            ],
            "vaes": [
                "flux2-vae.safetensors",
                "ltx-2.3-22b-dev_video_vae.safetensors",
                "ltx-2.3-22b-dev_audio_vae.safetensors",
            ],
        },
    }
    vision_probe = {
        "online": True,
        "provider": "ollama",
        "url": "http://127.0.0.1:11434",
        "models": ["qwen3-vl:8b"],
        "sleeping": False,
        "starting": False,
    }
    rep = gpu_bootstrap.run_doctor_sync(
        comfy_root=tmp_path,
        gpu_probe_override={"name": "NVIDIA RTX A2000 12GB", "vram_gb": 12.0, "compute_cap": 8.6},
        comfy_probe_override=comfy_probe,
        vision_probe_override=vision_probe,
        blender_probe_override={"available": True, "transport": "local", "version": "4.3.2"},
    )
    checks = _check_map(rep)
    assert rep["tier"] == "tier_b"
    assert rep["summary"]["fail"] == 0
    assert rep["summary"]["ready"] is True
    assert checks["comfyui"]["status"] == "pass"
    assert checks["vision_vlm"]["status"] == "pass"
    assert "OLLAMA" in checks["vision_vlm"]["detail"]


def test_doctor_tier_c_zero_gpu_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_bootstrap.gpu_agent_client, "is_configured", lambda: False)
    rep = gpu_bootstrap.run_doctor_sync(
        comfy_root=tmp_path,
        gpu_probe_override={"name": "CPU / Integrated", "vram_gb": 0.0, "compute_cap": None},
        comfy_probe_override={"online": False, "url": "http://127.0.0.1:8189", "error": "offline"},
        vision_probe_override={"online": False, "provider": "unknown", "url": "http://127.0.0.1:11434", "models": []},
        blender_probe_override={"available": False, "transport": "none", "version": None},
    )
    assert rep["tier"] == "tier_c"
    assert rep["summary"]["fail"] == 0
    assert rep["summary"]["ready"] is True


def test_merge_dotenv_preserves_existing_secrets(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# Existing user config\n"
        "VIDEEPO_GPU_AGENT_TOKEN=super-secret-keep-me\n"
        "VIDEEPO_COMFY_ROOT=/my/custom/comfy\n",
        encoding="utf-8",
    )
    gpu_bootstrap.merge_dotenv_file(
        env_file,
        {
            "VIDEEPO_GPU_AGENT_TOKEN": "should-not-overwrite",
            "VIDEEPO_COMFY_ROOT": "/default/comfy",
            "VIDEEPO_TIER_OVERRIDE": "tier_b",
        },
    )
    text = env_file.read_text(encoding="utf-8")
    assert "VIDEEPO_GPU_AGENT_TOKEN=super-secret-keep-me" in text
    assert "should-not-overwrite" not in text
    assert "VIDEEPO_COMFY_ROOT=/my/custom/comfy" in text
    assert "VIDEEPO_TIER_OVERRIDE=tier_b" in text


def test_generate_tier_artifacts_for_tier_b_and_tier_s(tmp_path):
    root_b = tmp_path / "repo_b"
    root_b.mkdir()
    res_b = gpu_bootstrap.generate_tier_artifacts(
        tier="tier_b",
        repo_root=root_b,
        comfy_root=tmp_path / "ComfyUI",
        write_dotenv=True,
    )
    ps1 = Path(res_b["launch_comfyui_ps1"]).read_text(encoding="utf-8")
    sh = Path(res_b["launch_comfyui_sh"]).read_text(encoding="utf-8")
    vis_sh = Path(res_b["setup_vision_sh"]).read_text(encoding="utf-8")
    nodes_sh = Path(res_b["install_nodes_sh"]).read_text(encoding="utf-8")
    manifest = json.loads(Path(res_b["models_manifest"]).read_text(encoding="utf-8"))

    assert "--reserve-vram 2.5 --disable-cuda-malloc" in ps1
    assert "--reserve-vram 2.5 --disable-cuda-malloc" in sh
    assert "ollama pull qwen3-vl:8b" in vis_sh
    assert "ComfyUI-GGUF" in nodes_sh
    assert manifest["tier"] == "tier_b"
    assert len(manifest["models"]) >= 6
    assert (root_b / ".env").is_file()

    root_s = tmp_path / "repo_s"
    root_s.mkdir()
    res_s = gpu_bootstrap.generate_tier_artifacts(
        tier="tier_s",
        repo_root=root_s,
        comfy_root=tmp_path / "ComfyUI",
        write_dotenv=False,
    )
    vis_s = Path(res_s["setup_vision_sh"]).read_text(encoding="utf-8")
    assert "docker-compose.vision-vllm.yaml" in vis_s


def test_install_portable_blender_fails_closed_on_sha256_mismatch(tmp_path, monkeypatch):
    class _FakeStreamResp:
        status_code = 200
        headers = {"content-type": "application/x-xz"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_bytes(self, chunk_size=65536):
            yield b"not-a-valid-blender-archive-bytes"

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, method, url, headers=None):
            return _FakeStreamResp()

    monkeypatch.setattr(gpu_bootstrap.httpx, "Client", _FakeClient)
    with pytest.raises(RuntimeError, match="SHA-256"):
        gpu_bootstrap.install_portable_blender_sync(tools_dir=tmp_path, platform_key="linux")

    # Must not leave behind any extracted blender directory or corrupt archive
    assert not list(tmp_path.glob("blender-*"))
    assert not list(tmp_path.glob("*.part"))


def test_download_tier_models_dry_run_and_disk_preflight(tmp_path):
    res = gpu_bootstrap.download_tier_models_sync(
        tier="tier_b",
        comfy_root=tmp_path,
        required_only=True,
        dry_run=True,
    )
    assert res["dry_run"] is True
    assert res["tier"] == "tier_b"
    assert res["pending_count"] >= 6
    assert res["pending_gb"] > 15.0
    assert isinstance(res["enough_disk"], bool)
    assert all(m.get("license_family") for m in res["pending"])


def test_doctor_cli_json_and_api_route(tmp_path, monkeypatch, capsys):
    from app import config

    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "doc_videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(
        gpu_bootstrap,
        "run_doctor_sync",
        lambda **kw: {
            "os": "Windows",
            "tier": kw.get("tier_override") if kw.get("tier_override") != "auto" else "tier_b",
            "hardware_tier": {
                "tier": "tier_b",
                "label": "Tier B",
                "strategy": "wave_batched_quantized",
                "detected_gpu_name": "RTX A2000 12GB",
                "detected_vram_gb": 12.0,
            },
            "blueprint": gpu_bootstrap.get_tier_blueprint("tier_b"),
            "summary": {"pass": 8, "warn": 2, "fail": 0, "ready": True},
            "checks": [
                {"id": "gpu_tier", "title": "GPU & Auto Hardware Tier", "status": "pass", "detail": "12 GB", "fix": ""}
            ],
            "missing_models": [],
            "missing_nodes": [],
            "blender": {"available": True, "version": "4.3.2"},
            "next_commands": [],
        },
    )
    rc = doctor.main(["--json", "--tier", "tier_b"])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["tier"] == "tier_b"
    assert captured["summary"]["ready"] is True

    with TestClient(main.app) as client:
        resp = client.get("/api/v1/system/doctor?tier_override=tier_b")
        assert resp.status_code == 200
        body = resp.json()
        assert body["tier"] == "tier_b"
        assert body["summary"]["pass"] == 8
        assert body["blueprint"]["tier"] == "tier_b"
