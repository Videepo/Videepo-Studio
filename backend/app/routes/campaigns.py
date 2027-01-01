"""REST endpoints for Server-Side Autonomous Director Campaigns (`director_campaigns`)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from .. import auth, campaign_runner, db

router = APIRouter(prefix="/api/v1", tags=["campaigns"])


class CampaignCreateRequest(BaseModel):
    title: str = Field(..., min_length=3, max_length=140)
    brief_text: str = Field(default="", max_length=4000)
    stages: List[Dict[str, Any]] = Field(default_factory=list)
    config: Dict[str, Any] = Field(default_factory=dict)
    chat_message_id: Optional[str] = None
    auto_start: bool = False


class CampaignStartRequest(BaseModel):
    config_patch: Optional[Dict[str, Any]] = None


def _check_project(conn, user: Dict[str, Any], project_id: str) -> None:
    if not auth.can_access_project(conn, user, project_id):
        raise HTTPException(status_code=403, detail="Access denied")


@router.get("/projects/{project_id}/campaigns")
async def list_project_campaigns(project_id: str, user: Dict[str, Any] = Depends(auth.get_current_user)):
    with db.db_conn() as conn:
        _check_project(conn, user, project_id)
        rows = conn.execute(
            "SELECT * FROM director_campaigns WHERE project_id = ? ORDER BY created_at DESC LIMIT 20",
            (project_id,),
        ).fetchall()
        campaigns = [campaign_runner.serialize_campaign(dict(r)) for r in rows]
        active = next((c for c in campaigns if c["status"] in ("running", "paused", "stopping")), None)
        return {"campaigns": campaigns, "active_campaign": active}


@router.post("/projects/{project_id}/campaigns")
async def create_project_campaign(
    project_id: str,
    body: CampaignCreateRequest,
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        _check_project(conn, user, project_id)
        stages = body.stages or [
            {"key": "wave_a", "type": "wave_a_unrendered", "title": "Complete All Missing Keyframes & Unrendered Clips"},
            {"key": "wave_b", "type": "wave_b_upgrades", "title": "QA Audit & Upgrade Drift / Legacy Clips"},
        ]
        camp = campaign_runner.create_campaign(
            conn,
            project_id=project_id,
            title=body.title,
            brief_text=body.brief_text,
            stages=stages,
            config_overrides=body.config,
            chat_message_id=body.chat_message_id,
            created_by_user_id=str(user.get("id") or ""),
        )
        if body.auto_start:
            camp = campaign_runner.start_campaign(conn, camp["id"])
        return {"campaign": camp}


@router.post("/campaigns/{campaign_id}/start")
async def start_campaign_endpoint(
    campaign_id: str,
    body: CampaignStartRequest = CampaignStartRequest(),
    user: Dict[str, Any] = Depends(auth.get_current_user),
):
    with db.db_conn() as conn:
        row = conn.execute("SELECT project_id FROM director_campaigns WHERE id = ?", (campaign_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Campaign not found")
        _check_project(conn, user, str(row["project_id"]))
        try:
            camp = campaign_runner.start_campaign(conn, campaign_id, config_patch=body.config_patch)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"campaign": camp}


@router.post("/campaigns/{campaign_id}/pause")
async def pause_campaign_endpoint(campaign_id: str, user: Dict[str, Any] = Depends(auth.get_current_user)):
    with db.db_conn() as conn:
        row = conn.execute("SELECT * FROM director_campaigns WHERE id = ?", (campaign_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Campaign not found")
        _check_project(conn, user, str(row["project_id"]))
        if row["status"] != "running":
            raise HTTPException(status_code=409, detail=f"Cannot pause campaign in status '{row['status']}'")
        conn.execute("UPDATE director_campaigns SET status = 'paused', updated_at = ? WHERE id = ?", (db.utc_now(), campaign_id))
        campaign_runner.log_campaign_event(conn, campaign_id, "lifecycle", "Campaign paused by operator.")
        updated = dict(conn.execute("SELECT * FROM director_campaigns WHERE id = ?", (campaign_id,)).fetchone())
        return {"campaign": campaign_runner.serialize_campaign(updated)}


@router.post("/campaigns/{campaign_id}/resume")
async def resume_campaign_endpoint(campaign_id: str, user: Dict[str, Any] = Depends(auth.get_current_user)):
    with db.db_conn() as conn:
        row = conn.execute("SELECT project_id FROM director_campaigns WHERE id = ?", (campaign_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Campaign not found")
        _check_project(conn, user, str(row["project_id"]))
        try:
            camp = campaign_runner.start_campaign(conn, campaign_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"campaign": camp}


@router.post("/campaigns/{campaign_id}/stop")
async def stop_campaign_safely_endpoint(campaign_id: str, user: Dict[str, Any] = Depends(auth.get_current_user)):
    """Stop queueing new waves immediately; drain in-flight jobs and post Morning Report."""
    with db.db_conn() as conn:
        row = conn.execute("SELECT * FROM director_campaigns WHERE id = ?", (campaign_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Campaign not found")
        _check_project(conn, user, str(row["project_id"]))
        if row["status"] not in ("running", "paused", "planned"):
            raise HTTPException(status_code=409, detail=f"Campaign is already '{row['status']}'")
        next_st = "canceled" if row["status"] == "planned" else "stopping"
        conn.execute("UPDATE director_campaigns SET status = ?, updated_at = ? WHERE id = ?", (next_st, db.utc_now(), campaign_id))
        campaign_runner.log_campaign_event(conn, campaign_id, "lifecycle", f"Operator requested safe stop ({next_st}).")
        updated = dict(conn.execute("SELECT * FROM director_campaigns WHERE id = ?", (campaign_id,)).fetchone())
        return {"campaign": campaign_runner.serialize_campaign(updated)}


@router.get("/campaigns/{campaign_id}/events")
async def list_campaign_events(campaign_id: str, limit: int = 80, user: Dict[str, Any] = Depends(auth.get_current_user)):
    with db.db_conn() as conn:
        row = conn.execute("SELECT project_id FROM director_campaigns WHERE id = ?", (campaign_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Campaign not found")
        _check_project(conn, user, str(row["project_id"]))
        rows = conn.execute(
            "SELECT * FROM director_campaign_events WHERE campaign_id = ? ORDER BY created_at DESC LIMIT ?",
            (campaign_id, max(1, min(300, limit))),
        ).fetchall()
        events = []
        for r in reversed(rows):
            d = dict(r)
            d["metadata"] = db.parse_json_col(d.pop("metadata_json", "{}"), {})
            events.append(d)
        return {"events": events}
