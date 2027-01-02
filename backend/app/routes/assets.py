from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import aiofiles
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from .. import db
from ..models import AssetUpdateRequest, PromptPresetCreate

router = APIRouter(prefix="/api/v1", tags=["assets"])


def _format_asset(row: Dict[str, Any]) -> Dict[str, Any]:
    d = dict(row)
    d["is_sheet"] = bool(d.get("is_sheet", 0))
    return d


@router.get("/projects/{project_id}/assets")
async def list_assets(project_id: str):
    with db.db_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM assets WHERE project_id = ? ORDER BY kind ASC, name ASC",
            (project_id,),
        ).fetchall()
        return [_format_asset(dict(r)) for r in rows]


@router.post("/projects/{project_id}/assets")
async def upload_asset(
    project_id: str,
    file: UploadFile = File(...),
    kind: str = Form("character_sheet"),
    name: str = Form(...),
    description: str = Form(""),
    is_sheet: bool = Form(False),
    role: str = Form("character"),
):
    if kind not in ("character_sheet", "style_ref", "direct_override", "flf2v_end", "flf2v_mid"):
        raise HTTPException(status_code=400, detail=f"Unsupported asset kind: {kind}")

    with db.db_conn() as conn:
        proj = conn.execute("SELECT work_dir FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        work_dir = Path(proj["work_dir"])

    asset_id = db.new_id("asset")
    ext = Path(file.filename or "asset.png").suffix.lower() or ".png"
    dst_dir = work_dir / "assets"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_path = dst_dir / f"{asset_id}{ext}"

    async with aiofiles.open(dst_path, "wb") as out_f:
        await out_f.write(await file.read())

    now = db.utc_now()
    with db.db_conn() as conn:
        conn.execute(
            """
            INSERT INTO assets (id, project_id, kind, name, file_path, description, is_sheet, role, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (asset_id, project_id, kind, name.strip(), str(dst_path), description.strip(), 1 if is_sheet else 0, role, now),
        )
        row = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
        return _format_asset(dict(row))


@router.patch("/assets/{asset_id}")
async def update_asset(asset_id: str, body: AssetUpdateRequest):
    patch = body.model_dump(exclude_unset=True)
    if not patch:
        with db.db_conn() as conn:
            row = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Asset not found")
            return _format_asset(dict(row))

    sets: List[str] = []
    vals: List[Any] = []
    for k, v in patch.items():
        if k == "is_sheet":
            sets.append("is_sheet = ?")
            vals.append(1 if v else 0)
        else:
            sets.append(f"{k} = ?")
            vals.append(v)
    vals.append(asset_id)

    with db.db_conn() as conn:
        res = conn.execute(f"UPDATE assets SET {', '.join(sets)} WHERE id = ?", vals)
        if res.rowcount == 0:
            raise HTTPException(status_code=404, detail="Asset not found")
        row = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
        return _format_asset(dict(row))


@router.delete("/assets/{asset_id}")
async def delete_asset(asset_id: str):
    with db.db_conn() as conn:
        row = conn.execute(
            "SELECT a.*, p.work_dir FROM assets a JOIN projects p ON p.id = a.project_id WHERE a.id = ?",
            (asset_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Asset not found")
        d = dict(row)
        conn.execute("DELETE FROM assets WHERE id = ?", (asset_id,))

    try:
        fp = Path(d["file_path"])
        if fp.resolve().is_relative_to(Path(d["work_dir"]).resolve()):
            fp.unlink(missing_ok=True)
    except Exception:
        pass
    return {"deleted": True, "asset_id": asset_id}


@router.get("/projects/{project_id}/presets")
async def list_presets(project_id: str):
    with db.db_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM prompt_presets WHERE project_id = ? ORDER BY kind ASC, created_at DESC",
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]


@router.post("/projects/{project_id}/presets")
async def create_preset(project_id: str, body: PromptPresetCreate):
    pid = db.new_id("pre")
    now = db.utc_now()
    with db.db_conn() as conn:
        exists = conn.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="Project not found")
        conn.execute(
            "INSERT INTO prompt_presets (id, project_id, kind, name, prompt, negative_prompt, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (pid, project_id, body.kind, body.name.strip(), body.prompt, body.negative_prompt, now),
        )
        row = conn.execute("SELECT * FROM prompt_presets WHERE id = ?", (pid,)).fetchone()
        return dict(row)


@router.delete("/presets/{preset_id}")
async def delete_preset(preset_id: str):
    with db.db_conn() as conn:
        res = conn.execute("DELETE FROM prompt_presets WHERE id = ?", (preset_id,))
        if res.rowcount == 0:
            raise HTTPException(status_code=404, detail="Preset not found")
    return {"deleted": True, "preset_id": preset_id}
