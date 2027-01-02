from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from fastapi import HTTPException, Request, WebSocket

from . import db

SESSION_COOKIE_NAME = "vdp_session"
SESSION_TTL_DAYS = 30
LOCALHOST_AUTO_ADMIN = os.environ.get("VIDEEPO_LOCALHOST_AUTO_ADMIN", "true").strip().lower() not in ("0", "false", "no")


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    if not stored_hash or not stored_hash.startswith("scrypt$"):
        return False
    parts = stored_hash.split("$")
    if len(parts) != 3:
        return False
    try:
        salt = bytes.fromhex(parts[1])
        expected = bytes.fromhex(parts[2])
        dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=len(expected))
        return hmac.compare_digest(dk, expected)
    except Exception:
        return False


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_session(conn, user_id: str) -> str:
    raw = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc)
    exp = now + timedelta(days=SESSION_TTL_DAYS)
    conn.execute(
        "INSERT INTO user_sessions (token_hash, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)",
        (_hash_token(raw), user_id, exp.isoformat(), now.isoformat()),
    )
    conn.execute("UPDATE users SET last_seen_at = ? WHERE id = ?", (now.isoformat(), user_id))
    return raw


def revoke_session(conn, raw_token: str) -> None:
    if not raw_token:
        return
    conn.execute("DELETE FROM user_sessions WHERE token_hash = ?", (_hash_token(raw_token),))


def _has_valid_bearer_token(headers) -> bool:
    expected = os.environ.get("VIDEEPO_API_TOKEN", "").strip()
    if not expected:
        return False
    auth_hdr = (headers.get("authorization") or "").strip()
    if not auth_hdr.lower().startswith("bearer "):
        return False
    provided = auth_hdr[7:].strip()
    return bool(provided) and hmac.compare_digest(provided, expected)


def _is_direct_localhost_conn(headers, client_host: str) -> bool:
    if not LOCALHOST_AUTO_ADMIN:
        return False
    # If reverse-proxied (e.g. Caddy/Traefik sets X-Forwarded-For), never auto-login as admin!
    if headers.get("x-forwarded-for") or headers.get("x-real-ip"):
        return False
    host_hdr = (headers.get("host") or "").split(":")[0].strip().lower()
    # Allow Starlette's in-process ASGI TestClient ("testclient" / "testserver"), which cannot occur over TCP sockets
    if client_host == "testclient" and host_hdr in ("", "testserver", "127.0.0.1", "localhost"):
        return True
    if host_hdr and host_hdr not in ("127.0.0.1", "localhost", "::1"):
        return False
    return client_host in ("127.0.0.1", "::1", "localhost")


def _is_direct_localhost(request: Request) -> bool:
    client_host = request.client.host if request.client else ""
    return _is_direct_localhost_conn(request.headers, client_host)


def _load_admin_user() -> Optional[Dict[str, Any]]:
    with db.db_conn() as conn:
        adm = conn.execute(
            """
            SELECT id, username, display_name, role, storage_quota_gb,
                   monthly_frontier_budget_usd, is_active
            FROM users WHERE id = 'usr_admin'
            """
        ).fetchone()
        if adm and int(adm["is_active"] or 0) == 1:
            return dict(adm)
    return None


def _resolve_session_cookie(raw_tok: str) -> Optional[Dict[str, Any]]:
    if not raw_tok:
        return None
    now_iso = datetime.now(timezone.utc).isoformat()
    with db.db_conn() as conn:
        row = conn.execute(
            """
            SELECT u.id, u.username, u.display_name, u.role, u.storage_quota_gb,
                   u.monthly_frontier_budget_usd, u.is_active, s.expires_at
            FROM user_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
            """,
            (_hash_token(raw_tok),),
        ).fetchone()
        if row and int(row["is_active"] or 0) == 1 and str(row["expires_at"]) > now_iso:
            return dict(row)
    return None


def resolve_user_optional(request: Request) -> Optional[Dict[str, Any]]:
    u = _resolve_session_cookie(request.cookies.get(SESSION_COOKIE_NAME) or "")
    if u:
        return u
    if _has_valid_bearer_token(request.headers):
        return _load_admin_user()
    if _is_direct_localhost(request):
        return _load_admin_user()
    return None


def resolve_ws_user(ws: WebSocket) -> Optional[Dict[str, Any]]:
    u = _resolve_session_cookie(ws.cookies.get(SESSION_COOKIE_NAME) or "")
    if u:
        return u
    if _has_valid_bearer_token(ws.headers):
        return _load_admin_user()
    client_host = ws.client.host if ws.client else ""
    if _is_direct_localhost_conn(ws.headers, client_host):
        return _load_admin_user()
    return None


def get_current_user(request: Request) -> Dict[str, Any]:
    u = resolve_user_optional(request)
    if not u:
        raise HTTPException(status_code=401, detail="Authentication required")
    return u


def require_admin(request: Request) -> Dict[str, Any]:
    u = get_current_user(request)
    if u.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin role required")
    return u


def can_access_project(conn, user: Dict[str, Any], project_id: str) -> bool:
    if user.get("role") == "admin":
        return True
    row = conn.execute("SELECT owner_user_id FROM projects WHERE id = ?", (project_id,)).fetchone()
    if not row:
        return False
    if row["owner_user_id"] == user["id"]:
        return True
    sh = conn.execute(
        "SELECT 1 FROM project_shares WHERE project_id = ? AND user_id = ?",
        (project_id, user["id"]),
    ).fetchone()
    return bool(sh)


def user_can_use_frontier(user: Dict[str, Any]) -> bool:
    if user.get("role") == "admin":
        return True
    return float(user.get("monthly_frontier_budget_usd") or 0.0) > 0.0
