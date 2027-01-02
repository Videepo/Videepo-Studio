from __future__ import annotations

import json
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from .. import auth, db

router = APIRouter(prefix="/api/v1", tags=["auth-multiuser"])


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(default="", max_length=128)
    new_password: str = Field(..., min_length=4, max_length=128)


class CreateUserRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)
    display_name: str = Field(default="", max_length=120)
    role: Literal["admin", "creator", "viewer"] = "creator"
    storage_quota_gb: float = Field(default=100.0, ge=1.0, le=10000.0)
    monthly_frontier_budget_usd: float = Field(default=0.0, ge=0.0, le=1000.0)


class UpdateUserRequest(BaseModel):
    display_name: Optional[str] = None
    password: Optional[str] = Field(default=None, min_length=4, max_length=128)
    role: Optional[Literal["admin", "creator", "viewer"]] = None
    storage_quota_gb: Optional[float] = Field(default=None, ge=1.0, le=10000.0)
    monthly_frontier_budget_usd: Optional[float] = Field(default=None, ge=0.0, le=1000.0)
    is_active: Optional[bool] = None


class ProjectShareRequest(BaseModel):
    user_id: str
    permission: Literal["co_director", "viewer"] = "co_director"


class BugReportCreateRequest(BaseModel):
    chunk_id: Optional[str] = None
    chunk_index: Optional[int] = None
    category: Literal["bug", "ux", "quality", "idea"] = "bug"
    note: str = Field(..., min_length=2, max_length=3000)


class AppFeedbackCreateRequest(BaseModel):
    category: Literal["bug", "ux", "quality", "idea"] = "ux"
    note: str = Field(..., min_length=2, max_length=3000)
    project_id: Optional[str] = None
    chunk_id: Optional[str] = None
    chunk_index: Optional[int] = None
    context: Optional[Dict[str, Any]] = None


class BugReportPatchRequest(BaseModel):
    status: Optional[Literal["open", "in_progress", "resolved", "dismissed"]] = None
    resolution_note: Optional[str] = None


@router.get("/auth/me")
async def get_auth_me(request: Request):
    u = auth.resolve_user_optional(request)
    if not u:
        return {"authenticated": False, "user": None}
    return {
        "authenticated": True,
        "user": {
            "id": u["id"],
            "username": u["username"],
            "display_name": u["display_name"] or u["username"],
            "role": u["role"],
            "storage_quota_gb": u["storage_quota_gb"],
            "monthly_frontier_budget_usd": u["monthly_frontier_budget_usd"],
            "can_use_frontier": auth.user_can_use_frontier(u),
        },
    }


@router.post("/auth/login")
async def login_user(body: LoginRequest, request: Request, response: Response):
    uname = body.username.strip().lower()
    with db.db_conn() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE lower(username) = ? AND is_active = 1",
            (uname,),
        ).fetchone()
        if not row or not auth.verify_password(body.password, row["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid username or password")
        tok = auth.create_session(conn, row["id"])
        user = dict(row)
    is_https = request.url.scheme == "https" or (request.headers.get("x-forwarded-proto") or "").lower() == "https"
    response.set_cookie(
        key=auth.SESSION_COOKIE_NAME,
        value=tok,
        httponly=True,
        secure=is_https,
        samesite="lax",
        max_age=auth.SESSION_TTL_DAYS * 86400,
        path="/",
    )
    return {
        "authenticated": True,
        "user": {
            "id": user["id"],
            "username": user["username"],
            "display_name": user["display_name"] or user["username"],
            "role": user["role"],
            "can_use_frontier": auth.user_can_use_frontier(user),
        },
    }


@router.post("/auth/logout")
async def logout_user(request: Request, response: Response):
    raw_tok = request.cookies.get(auth.SESSION_COOKIE_NAME) or ""
    if raw_tok:
        with db.db_conn() as conn:
            auth.revoke_session(conn, raw_tok)
    response.delete_cookie(key=auth.SESSION_COOKIE_NAME, path="/")
    return {"authenticated": False}


@router.post("/auth/change-password")
async def change_own_password(
    body: ChangePasswordRequest,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        row = conn.execute("SELECT id, password_hash FROM users WHERE id = ?", (user["id"],)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="User not found")
        existing_hash = row["password_hash"] or ""
        if existing_hash and not auth.verify_password(body.current_password, existing_hash):
            raise HTTPException(status_code=401, detail="Current password is incorrect")
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (auth.hash_password(body.new_password), user["id"]),
        )
    return {"ok": True}


@router.get("/admin/users")
async def list_users(admin: Dict[str, Any] = Depends(auth.require_admin)):
    with db.db_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, username, display_name, role, storage_quota_gb,
                   monthly_frontier_budget_usd, is_active, created_at, last_seen_at
            FROM users ORDER BY created_at ASC
            """
        ).fetchall()
    return {"users": [dict(r) for r in rows]}


@router.post("/admin/users")
async def create_user(body: CreateUserRequest, admin: Dict[str, Any] = Depends(auth.require_admin)):
    uname = body.username.strip().lower()
    uid = db.new_id("usr")
    now = db.utc_now()
    with db.db_conn() as conn:
        exists = conn.execute("SELECT 1 FROM users WHERE lower(username) = ?", (uname,)).fetchone()
        if exists:
            raise HTTPException(status_code=409, detail=f"Username '{uname}' already exists")
        conn.execute(
            """
            INSERT INTO users (
                id, username, password_hash, display_name, role,
                storage_quota_gb, monthly_frontier_budget_usd, is_active, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                uid,
                uname,
                auth.hash_password(body.password),
                body.display_name.strip() or uname,
                body.role,
                float(body.storage_quota_gb),
                float(body.monthly_frontier_budget_usd),
                now,
            ),
        )
        row = conn.execute(
            """
            SELECT id, username, display_name, role, storage_quota_gb,
                   monthly_frontier_budget_usd, is_active, created_at
            FROM users WHERE id = ?
            """,
            (uid,),
        ).fetchone()
    return dict(row)


@router.patch("/admin/users/{user_id}")
async def update_user(user_id: str, body: UpdateUserRequest, admin: Dict[str, Any] = Depends(auth.require_admin)):
    patch = body.model_dump(exclude_unset=True)
    with db.db_conn() as conn:
        row = conn.execute("SELECT id FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="User not found")
        sets = []
        vals = []
        for k, v in patch.items():
            if k == "password" and v:
                sets.append("password_hash = ?")
                vals.append(auth.hash_password(v))
            elif k == "is_active":
                sets.append("is_active = ?")
                vals.append(1 if v else 0)
            else:
                sets.append(f"{k} = ?")
                vals.append(v)
        if sets:
            vals.append(user_id)
            conn.execute(f"UPDATE users SET {', '.join(sets)} WHERE id = ?", vals)
        out = conn.execute(
            """
            SELECT id, username, display_name, role, storage_quota_gb,
                   monthly_frontier_budget_usd, is_active, created_at, last_seen_at
            FROM users WHERE id = ?
            """,
            (user_id,),
        ).fetchone()
    return dict(out)


def _require_project_owner_or_admin(conn: Any, user: Dict[str, Any], project_id: str) -> None:
    if user.get("role") == "admin":
        return
    row = conn.execute("SELECT owner_user_id FROM projects WHERE id = ?", (project_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Project not found")
    if (row["owner_user_id"] or "") != user.get("id"):
        raise HTTPException(status_code=403, detail="Only project owners or admins can manage project sharing")


@router.get("/projects/{project_id}/shares")
async def list_project_shares(project_id: str, user: Dict[str, Any] = Depends(auth.get_current_user)):
    with db.db_conn() as conn:
        _require_project_owner_or_admin(conn, user, project_id)
        rows = conn.execute(
            """
            SELECT ps.project_id, ps.user_id, ps.permission, ps.created_at,
                   u.username, u.display_name, u.role
            FROM project_shares ps
            JOIN users u ON u.id = ps.user_id
            WHERE ps.project_id = ?
            ORDER BY ps.created_at ASC
            """,
            (project_id,),
        ).fetchall()
    return {"shares": [dict(r) for r in rows]}


@router.post("/projects/{project_id}/shares")
async def upsert_project_share(
    project_id: str,
    body: ProjectShareRequest,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        _require_project_owner_or_admin(conn, user, project_id)
        conn.execute(
            """
            INSERT INTO project_shares (project_id, user_id, permission, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(project_id, user_id) DO UPDATE SET permission = excluded.permission
            """,
            (project_id, body.user_id, body.permission, db.utc_now()),
        )
    return {"shared": True, "project_id": project_id, "user_id": body.user_id, "permission": body.permission}


@router.delete("/projects/{project_id}/shares/{user_id}")
async def remove_project_share(
    project_id: str,
    user_id: str,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        _require_project_owner_or_admin(conn, user, project_id)
        conn.execute("DELETE FROM project_shares WHERE project_id = ? AND user_id = ?", (project_id, user_id))
    return {"removed": True}


@router.post("/feedback")
async def create_app_feedback(
    body: AppFeedbackCreateRequest,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        pid: Optional[str] = None
        if body.project_id:
            if auth.can_access_project(conn, user, body.project_id):
                pid = body.project_id
        cidx = body.chunk_index
        if cidx is None and body.chunk_id and pid:
            crow = conn.execute("SELECT chunk_index FROM chunks WHERE id = ?", (body.chunk_id,)).fetchone()
            if crow:
                cidx = int(crow["chunk_index"])
        scope = "chunk" if (body.chunk_id or cidx is not None) else "app"
        rid = db.new_id("fb")
        now = db.utc_now()
        conn.execute(
            """
            INSERT INTO user_bug_reports (
                id, project_id, chunk_id, chunk_index, author_user_id, author_name,
                scope, category, note, context_json, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
            """,
            (
                rid,
                pid,
                body.chunk_id if pid else None,
                cidx if pid else None,
                user["id"],
                user.get("display_name") or user.get("username") or "User",
                scope,
                body.category,
                body.note.strip(),
                json.dumps(body.context or {}),
                now,
            ),
        )
        row = conn.execute(
            """
            SELECT r.*, p.name AS project_name
            FROM user_bug_reports r
            LEFT JOIN projects p ON p.id = r.project_id
            WHERE r.id = ?
            """,
            (rid,),
        ).fetchone()
    return dict(row)


@router.get("/feedback")
async def list_app_feedback(
    status: Optional[str] = None,
    scope: Optional[str] = None,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    is_admin = user.get("role") == "admin"
    clauses = []
    params: list[Any] = []
    if not is_admin:
        clauses.append("r.author_user_id = ?")
        params.append(user["id"])
    if status and status != "all":
        clauses.append("r.status = ?")
        params.append(status)
    if scope and scope != "all":
        clauses.append("r.scope = ?")
        params.append(scope)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with db.db_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT r.*, p.name AS project_name
            FROM user_bug_reports r
            LEFT JOIN projects p ON p.id = r.project_id
            {where_sql}
            ORDER BY r.created_at DESC
            LIMIT 200
            """,
            params,
        ).fetchall()
    return {"items": [dict(r) for r in rows]}


@router.post("/projects/{project_id}/bug-reports")
async def create_bug_report(
    project_id: str,
    body: BugReportCreateRequest,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(status_code=403, detail="Access denied")
        cidx = body.chunk_index
        if cidx is None and body.chunk_id:
            crow = conn.execute("SELECT chunk_index FROM chunks WHERE id = ?", (body.chunk_id,)).fetchone()
            if crow:
                cidx = int(crow["chunk_index"])
        rid = db.new_id("bug")
        now = db.utc_now()
        conn.execute(
            """
            INSERT INTO user_bug_reports (
                id, project_id, chunk_id, chunk_index, author_user_id, author_name,
                category, note, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
            """,
            (
                rid,
                project_id,
                body.chunk_id,
                cidx,
                user["id"],
                user.get("display_name") or user.get("username") or "User",
                body.category,
                body.note.strip(),
                now,
            ),
        )
        row = conn.execute("SELECT * FROM user_bug_reports WHERE id = ?", (rid,)).fetchone()
    return dict(row)


@router.get("/projects/{project_id}/bug-reports")
async def list_bug_reports(
    project_id: str,
    status: Optional[str] = None,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        if not auth.can_access_project(conn, user, project_id):
            raise HTTPException(status_code=403, detail="Access denied")
        if status:
            rows = conn.execute(
                "SELECT * FROM user_bug_reports WHERE project_id = ? AND status = ? ORDER BY created_at DESC LIMIT 100",
                (project_id, status),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM user_bug_reports WHERE project_id = ? ORDER BY created_at DESC LIMIT 100",
                (project_id,),
            ).fetchall()
    return {"items": [dict(r) for r in rows]}


@router.patch("/bug-reports/{report_id}")
async def patch_bug_report(
    report_id: str,
    body: BugReportPatchRequest,
    admin: Dict[str, Any] = Depends(auth.require_admin),
):
    with db.db_conn() as conn:
        row = conn.execute("SELECT id FROM user_bug_reports WHERE id = ?", (report_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Bug report not found")
        sets = []
        vals = []
        if body.status is not None:
            sets.append("status = ?")
            vals.append(body.status)
            if body.status in ("resolved", "dismissed"):
                sets.append("resolved_at = ?")
                vals.append(db.utc_now())
        if body.resolution_note is not None:
            sets.append("resolution_note = ?")
            vals.append(body.resolution_note.strip())
        if sets:
            vals.append(report_id)
            conn.execute(f"UPDATE user_bug_reports SET {', '.join(sets)} WHERE id = ?", vals)
        out = conn.execute("SELECT * FROM user_bug_reports WHERE id = ?", (report_id,)).fetchone()
    return dict(out)
