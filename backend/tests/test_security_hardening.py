from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from fastapi.testclient import TestClient

from app import auth, config, media
from app.frontier import vault
from app.main import app


def test_remote_requests_require_auth_and_bearer_token_works(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "sec_videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setenv("VIDEEPO_API_TOKEN", "test-high-entropy-api-token-99")

    remote_headers = {"X-Forwarded-For": "203.0.113.42"}

    with TestClient(app) as client:
        # Liveness probe stays unauthenticated for container orchestrators
        assert client.get("/api/v1/system/live", headers=remote_headers).status_code == 200

        # Protected endpoints reject unauthenticated remote callers (401)
        assert client.get("/api/v1/projects", headers=remote_headers).status_code == 401
        assert client.get("/api/v1/system/settings", headers=remote_headers).status_code == 401
        assert client.patch("/api/v1/system/settings", json={"enabled": True}, headers=remote_headers).status_code == 401
        assert client.get("/api/v1/system/doctor", headers=remote_headers).status_code == 401
        assert client.post("/api/v1/system/vision/wake", headers=remote_headers).status_code == 401
        assert client.get("/api/v1/media/source/nonexistent", headers=remote_headers).status_code == 401

        # Wrong bearer token still rejected
        bad_hdr = {**remote_headers, "Authorization": "Bearer wrong-token"}
        assert client.get("/api/v1/projects", headers=bad_hdr).status_code == 401

        # Valid bearer token succeeds
        ok_hdr = {**remote_headers, "Authorization": "Bearer test-high-entropy-api-token-99"}
        resp = client.get("/api/v1/projects", headers=ok_hdr)
        assert resp.status_code == 200
        assert resp.json() == []


def test_csrf_origin_guard_blocks_cross_origin_mutations(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "csrf_videepo.db")
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")

    with TestClient(app) as client:
        evil = client.post(
            "/api/v1/projects",
            json={"name": "DriveBy"},
            headers={"Origin": "https://malicious-attacker.example"},
        )
        assert evil.status_code == 403

        evil_sec = client.post(
            "/api/v1/projects",
            json={"name": "DriveBy2"},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert evil_sec.status_code == 403

        legit = client.post(
            "/api/v1/projects",
            json={"name": "LegitLocal"},
            headers={"Origin": "http://127.0.0.1:5178"},
        )
        assert legit.status_code == 200


def test_portable_vault_aead_encrypts_and_detects_tampering(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)
    monkeypatch.setenv("VIDEEPO_VAULT_KEY", "unit-test-master-vault-secret-key-32b")

    plaintext = b"sk-live-super-secret-api-key-value"
    tok = vault._portable_aead_encrypt(plaintext)
    assert tok.startswith("enc1:")
    assert "sk-live" not in tok

    recovered = vault._dpapi_decrypt(tok)
    assert recovered == plaintext

    # Tamper with final ciphertext byte -> HMAC tag check must reject
    raw_b64 = tok[5:]
    import base64
    blob = bytearray(base64.b64decode(raw_b64))
    blob[-1] ^= 0xFF
    tampered = "enc1:" + base64.b64encode(bytes(blob)).decode("ascii")
    assert vault._dpapi_decrypt(tampered) is None


def test_pure_numpy_color_match_without_gpl_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "color_matcher", None)
    rng = np.random.default_rng(42)
    src = np.clip(np.full((64, 64, 3), (40, 70, 180), dtype=np.int16) + rng.integers(-15, 16, (64, 64, 3)), 0, 255).astype(np.uint8)
    ref = np.clip(np.full((64, 64, 3), (200, 120, 50), dtype=np.int16) + rng.integers(-15, 16, (64, 64, 3)), 0, 255).astype(np.uint8)

    orig_dist = float(np.linalg.norm(src.reshape(-1, 3).mean(axis=0) - ref.reshape(-1, 3).mean(axis=0)))
    for m in ("mkl", "hm-mvgd-hm", "reinhard"):
        out = media.color_match_frames([src], ref, method=m, strength=0.75)[0]
        new_dist = float(np.linalg.norm(out.reshape(-1, 3).mean(axis=0) - ref.reshape(-1, 3).mean(axis=0)))
        assert new_dist < orig_dist
