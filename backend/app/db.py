from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from . import config

GPU_LEADER_ADVISORY_LOCK_ID = 878801

_pg_pool: Any = None
_pg_pool_url: str = ""
_pg_pool_lock = threading.Lock()
_pg_leader_conn: Any = None
_pg_leader_lock = threading.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str = "") -> str:
    uid = uuid.uuid4().hex[:12]
    return f"{prefix}_{uid}" if prefix else uid


def get_db_path() -> Path:
    return config.DB_PATH


def get_database_url() -> str:
    return (os.environ.get("VIDEEPO_DATABASE_URL") or config.DATABASE_URL or "").strip()


def is_postgres() -> bool:
    return get_database_url().lower().startswith(("postgres://", "postgresql://"))


class CompatRow:
    """
    Drop-in row wrapper matching `sqlite3.Row` behavior on PostgreSQL cursors:
      - `row["col"]` and `row.get("col")`
      - `row[0]` and `row[0:2]` positional indexing
      - `dict(row)`, `row.keys()`, `"col" in row`, `len(row)`
    """

    __slots__ = ("_cols", "_vals", "_map")

    def __init__(self, cols: Sequence[str], vals: Sequence[Any]) -> None:
        self._cols = tuple(cols)
        self._vals = tuple(vals)
        self._map = dict(zip(self._cols, self._vals))

    def keys(self) -> Tuple[str, ...]:
        return self._cols

    def values(self) -> Tuple[Any, ...]:
        return self._vals

    def items(self):
        return self._map.items()

    def get(self, key: str, default: Any = None) -> Any:
        return self._map.get(key, default)

    def __getitem__(self, key: int | slice | str) -> Any:
        if isinstance(key, (int, slice)):
            return self._vals[key]
        return self._map[key]

    def __contains__(self, key: object) -> bool:
        return key in self._map

    def __len__(self) -> int:
        return len(self._cols)

    def __iter__(self):
        return iter(self._vals)

    def __repr__(self) -> str:
        return f"CompatRow({self._map!r})"


def translate_qmarks_to_psycopg(sql: str) -> Tuple[str, int]:
    """
    Quote- and comment-aware SQL parameter translator converting SQLite `?` placeholders
    into `psycopg` `%s` placeholders.
    When at least one `?` placeholder is present, any literal `%` characters in the SQL
    (including inside `'...%'` LIKE literals) are escaped to `%%` as required by DB-API pyformat.
    When zero `?` placeholders are present, the original SQL is returned unmodified with count 0.
    """
    if "?" not in sql:
        return sql, 0

    out: List[str] = []
    qcount = 0
    i = 0
    n = len(sql)
    state = "normal"  # normal | sq | dq | line_comment | block_comment

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if state == "normal":
            if ch == "'":
                state = "sq"
                out.append(ch)
                i += 1
            elif ch == '"':
                state = "dq"
                out.append(ch)
                i += 1
            elif ch == "-" and nxt == "-":
                state = "line_comment"
                out.append("--")
                i += 2
            elif ch == "/" and nxt == "*":
                state = "block_comment"
                out.append("/*")
                i += 2
            elif ch == "?":
                qcount += 1
                out.append("%s")
                i += 1
            elif ch == "%":
                out.append("%%")
                i += 1
            else:
                out.append(ch)
                i += 1
        elif state == "sq":
            if ch == "'" and nxt == "'":
                out.append("''")
                i += 2
            elif ch == "'":
                state = "normal"
                out.append(ch)
                i += 1
            elif ch == "%":
                out.append("%%")
                i += 1
            else:
                out.append(ch)
                i += 1
        elif state == "dq":
            if ch == '"' and nxt == '"':
                out.append('""')
                i += 2
            elif ch == '"':
                state = "normal"
                out.append(ch)
                i += 1
            elif ch == "%":
                out.append("%%")
                i += 1
            else:
                out.append(ch)
                i += 1
        elif state == "line_comment":
            if ch == "\n":
                state = "normal"
                out.append(ch)
            elif ch == "%":
                out.append("%%")
            else:
                out.append(ch)
            i += 1
        elif state == "block_comment":
            if ch == "*" and nxt == "/":
                state = "normal"
                out.append("*/")
                i += 2
            elif ch == "%":
                out.append("%%")
                i += 1
            else:
                out.append(ch)
                i += 1

    if qcount == 0:
        return sql, 0
    return "".join(out), qcount


def split_sql_statements(script: str) -> List[str]:
    """Quote- and comment-aware `;` statement splitter for running SCHEMA_SQL on PostgreSQL."""
    stmts: List[str] = []
    buf: List[str] = []
    i = 0
    n = len(script)
    state = "normal"
    while i < n:
        ch = script[i]
        nxt = script[i + 1] if i + 1 < n else ""
        if state == "normal":
            if ch == "'":
                state = "sq"
                buf.append(ch)
                i += 1
            elif ch == '"':
                state = "dq"
                buf.append(ch)
                i += 1
            elif ch == "-" and nxt == "-":
                state = "line_comment"
                i += 2
            elif ch == "/" and nxt == "*":
                state = "block_comment"
                i += 2
            elif ch == ";":
                stmt = "".join(buf).strip()
                if stmt and not stmt.upper().startswith("PRAGMA "):
                    stmts.append(stmt)
                buf.clear()
                i += 1
            else:
                buf.append(ch)
                i += 1
        elif state == "sq":
            if ch == "'" and nxt == "'":
                buf.append("''")
                i += 2
            elif ch == "'":
                state = "normal"
                buf.append(ch)
                i += 1
            else:
                buf.append(ch)
                i += 1
        elif state == "dq":
            if ch == '"' and nxt == '"':
                buf.append('""')
                i += 2
            elif ch == '"':
                state = "normal"
                buf.append(ch)
                i += 1
            else:
                buf.append(ch)
                i += 1
        elif state == "line_comment":
            if ch == "\n":
                state = "normal"
                buf.append("\n")
            i += 1
        elif state == "block_comment":
            if ch == "*" and nxt == "/":
                state = "normal"
                i += 2
            else:
                i += 1
    tail = "".join(buf).strip()
    if tail and not tail.upper().startswith("PRAGMA "):
        stmts.append(tail)
    return stmts


class PostgresCompatCursor:
    def __init__(self, raw_cursor: Any) -> None:
        self._cur = raw_cursor
        self._cols: Optional[Tuple[str, ...]] = (
            tuple(col.name for col in raw_cursor.description)
            if getattr(raw_cursor, "description", None)
            else None
        )

    @property
    def rowcount(self) -> int:
        return int(getattr(self._cur, "rowcount", -1))

    def fetchone(self) -> Optional[CompatRow]:
        if self._cols is None:
            return None
        row = self._cur.fetchone()
        if row is None:
            return None
        return CompatRow(self._cols, row)

    def fetchall(self) -> List[CompatRow]:
        if self._cols is None:
            return []
        rows = self._cur.fetchall()
        return [CompatRow(self._cols, r) for r in rows]


class PostgresCompatConnection:
    def __init__(self, raw_conn: Any) -> None:
        self._conn = raw_conn

    def execute(self, sql: str, params: Sequence[Any] = ()) -> PostgresCompatCursor:
        pg_sql, qcount = translate_qmarks_to_psycopg(sql)
        cur = self._conn.cursor()
        if qcount > 0 or (params is not None and len(params) > 0):
            cur.execute(pg_sql, tuple(params))
        else:
            cur.execute(pg_sql)
        return PostgresCompatCursor(cur)

    def executescript(self, script: str) -> None:
        for stmt in split_sql_statements(script):
            cur = self._conn.cursor()
            cur.execute(stmt)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()


def _get_pg_pool() -> Any:
    global _pg_pool, _pg_pool_url
    url = get_database_url()
    with _pg_pool_lock:
        if _pg_pool is not None and _pg_pool_url == url:
            return _pg_pool
        if _pg_pool is not None:
            try:
                _pg_pool.close()
            except Exception:
                pass
        from psycopg_pool import ConnectionPool

        _pg_pool = ConnectionPool(
            conninfo=url,
            min_size=1,
            max_size=int(os.environ.get("VIDEEPO_PG_POOL_MAX", "12")),
            timeout=30.0,
            open=True,
        )
        _pg_pool_url = url
        return _pg_pool


def close_pg_pool() -> None:
    global _pg_pool, _pg_pool_url
    release_gpu_leader_lock()
    with _pg_pool_lock:
        if _pg_pool is not None:
            try:
                _pg_pool.close()
            except Exception:
                pass
            _pg_pool = None
            _pg_pool_url = ""


def try_acquire_gpu_leader_lock() -> bool:
    """
    Acquire (or verify this replica still holds) the cluster-wide PostgreSQL session
    advisory lock (`878801`) so only one Videepo pod drives the shared GPU at a time.
    In single-process SQLite mode, always returns True.
    """
    global _pg_leader_conn
    if not is_postgres():
        return True
    with _pg_leader_lock:
        try:
            import psycopg

            if _pg_leader_conn is None or getattr(_pg_leader_conn, "closed", True):
                _pg_leader_conn = psycopg.connect(get_database_url(), autocommit=True)
            cur = _pg_leader_conn.cursor()
            cur.execute("SELECT pg_try_advisory_lock(%s)", (GPU_LEADER_ADVISORY_LOCK_ID,))
            row = cur.fetchone()
            return bool(row and row[0])
        except Exception:
            try:
                if _pg_leader_conn is not None:
                    _pg_leader_conn.close()
            except Exception:
                pass
            _pg_leader_conn = None
            return False


def release_gpu_leader_lock() -> None:
    """Explicitly release the PostgreSQL GPU leader session advisory lock during SIGTERM drain."""
    global _pg_leader_conn
    if not is_postgres():
        return
    with _pg_leader_lock:
        if _pg_leader_conn is not None:
            try:
                if not getattr(_pg_leader_conn, "closed", True):
                    cur = _pg_leader_conn.cursor()
                    cur.execute("SELECT pg_advisory_unlock(%s)", (GPU_LEADER_ADVISORY_LOCK_ID,))
                    _pg_leader_conn.close()
            except Exception:
                pass
            finally:
                _pg_leader_conn = None


@contextmanager
def db_conn() -> Iterator[Any]:
    if is_postgres():
        pool = _get_pg_pool()
        with pool.connection() as raw_conn:
            compat = PostgresCompatConnection(raw_conn)
            try:
                yield compat
                raw_conn.commit()
            except Exception:
                raw_conn.rollback()
                raise
        return

    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    source_video_path TEXT,
    source_mode TEXT NOT NULL DEFAULT 'none',
    source_meta_json TEXT NOT NULL DEFAULT '{}',
    work_dir TEXT NOT NULL,
    width INTEGER NOT NULL DEFAULT 960,
    height INTEGER NOT NULL DEFAULT 720,
    effective_fps REAL NOT NULL DEFAULT 16.0,
    detector TEXT NOT NULL DEFAULT 'adaptive',
    threshold REAL NOT NULL DEFAULT 3.0,
    min_scene_frames INTEGER NOT NULL DEFAULT 17,
    max_chunk_frames INTEGER NOT NULL DEFAULT 161,
    default_image_model TEXT NOT NULL DEFAULT 'flux2_dev',
    default_video_model TEXT NOT NULL DEFAULT 'ltx23',
    default_style_prompt TEXT NOT NULL DEFAULT '',
    default_style_neg TEXT NOT NULL DEFAULT '',
    default_video_prompt TEXT NOT NULL DEFAULT '',
    default_video_neg TEXT NOT NULL DEFAULT '',
    comfy_url TEXT NOT NULL DEFAULT 'http://127.0.0.1:8189',
    pipeline_config_json TEXT NOT NULL DEFAULT '{}',
    external_pipeline_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assets (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    is_sheet INTEGER NOT NULL DEFAULT 0,
    role TEXT NOT NULL DEFAULT 'character',
    external_pipeline_id TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prompt_presets (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    prompt TEXT NOT NULL,
    negative_prompt TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    scene_index INTEGER NOT NULL,
    sub_chunk_index INTEGER NOT NULL DEFAULT 0,
    sub_chunk_count INTEGER NOT NULL DEFAULT 1,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    duration_sec REAL NOT NULL,
    original_frame_count INTEGER NOT NULL,
    source_in_frame INTEGER,
    source_out_frame INTEGER,
    wan_length INTEGER NOT NULL,
    ltx_length INTEGER NOT NULL,
    source_clip_av_path TEXT,
    source_clip_raw_path TEXT,
    source_keyframe_path TEXT,
    keyframe_frame_offset INTEGER NOT NULL DEFAULT 0,
    continuity_mode TEXT NOT NULL DEFAULT 'chain',
    continuity_stale INTEGER NOT NULL DEFAULT 0,
    image_model_override TEXT,
    video_model_override TEXT,
    style_prompt_override TEXT,
    style_neg_override TEXT,
    video_prompt_override TEXT,
    video_neg_override TEXT,
    params_json TEXT NOT NULL DEFAULT '{}',
    direct_override_asset_id TEXT REFERENCES assets(id) ON DELETE SET NULL,
    flf2v_end_asset_id TEXT REFERENCES assets(id) ON DELETE SET NULL,
    flf2v_mid_asset_id TEXT REFERENCES assets(id) ON DELETE SET NULL,
    flf2v_mid_frame_idx INTEGER,
    extra_vace_ref_asset_id TEXT REFERENCES assets(id) ON DELETE SET NULL,
    UNIQUE(project_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_project_order ON chunks(project_id, chunk_index);

CREATE TABLE IF NOT EXISTS chunk_character_sheets (
    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    slot INTEGER NOT NULL,
    PRIMARY KEY (chunk_id, slot)
);

CREATE TABLE IF NOT EXISTS keyframe_takes (
    id TEXT PRIMARY KEY,
    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    model_id TEXT NOT NULL DEFAULT 'flux2_dev',
    file_path TEXT NOT NULL,
    prompt_used TEXT NOT NULL DEFAULT '',
    neg_prompt_used TEXT NOT NULL DEFAULT '',
    params_json TEXT NOT NULL DEFAULT '{}',
    sheet_ids_json TEXT NOT NULL DEFAULT '[]',
    source_type TEXT NOT NULL DEFAULT 'comfyui',
    is_favorite INTEGER NOT NULL DEFAULT 0,
    is_active INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_kf_takes_chunk ON keyframe_takes(chunk_id, version);

CREATE TABLE IF NOT EXISTS video_takes (
    id TEXT PRIMARY KEY,
    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    model_id TEXT NOT NULL DEFAULT 'ltx23',
    file_path TEXT NOT NULL,
    keyframe_take_id TEXT REFERENCES keyframe_takes(id) ON DELETE SET NULL,
    prompt_used TEXT NOT NULL DEFAULT '',
    neg_prompt_used TEXT NOT NULL DEFAULT '',
    params_json TEXT NOT NULL DEFAULT '{}',
    source_in_frame INTEGER,
    source_out_frame INTEGER,
    is_favorite INTEGER NOT NULL DEFAULT 0,
    is_active INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_vid_takes_chunk ON video_takes(chunk_id, version);

CREATE TABLE IF NOT EXISTS merges (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    chunk_indices_json TEXT NOT NULL,
    video_take_ids_json TEXT NOT NULL,
    is_contiguous INTEGER NOT NULL DEFAULT 0,
    rendered_path TEXT NOT NULL,
    source_ref_path TEXT NOT NULL,
    duration_sec REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunk_analyses (
    id TEXT PRIMARY KEY,
    chunk_id TEXT NOT NULL UNIQUE REFERENCES chunks(id) ON DELETE CASCADE,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'completed',
    scene_type TEXT NOT NULL DEFAULT 'empty_environment',
    scene_description TEXT NOT NULL DEFAULT '',
    lighting_and_setting TEXT NOT NULL DEFAULT '',
    recommended_sheets_json TEXT NOT NULL DEFAULT '[]',
    unregistered_characters_json TEXT NOT NULL DEFAULT '[]',
    recommended_prompt TEXT NOT NULL DEFAULT '',
    recommended_neg_prompt TEXT NOT NULL DEFAULT '',
    use_grounded_prompt INTEGER NOT NULL DEFAULT 1,
    model_used TEXT NOT NULL DEFAULT '',
    analyzed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunk_analyses_project ON chunk_analyses(project_id, chunk_id);

CREATE TABLE IF NOT EXISTS characters (
    id TEXT PRIMARY KEY,
    series_name TEXT NOT NULL DEFAULT 'Default Series',
    entity_category TEXT NOT NULL DEFAULT 'character',
    name TEXT NOT NULL,
    faction TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    transformation_beats_json TEXT NOT NULL DEFAULT '{}',
    external_pipeline_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS style_profiles (
    id TEXT PRIMARY KEY,
    series_name TEXT NOT NULL DEFAULT 'Default Series',
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    prompt_prefix TEXT NOT NULL DEFAULT '',
    neg_prompt TEXT NOT NULL DEFAULT '',
    is_default INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_style_profiles_series ON style_profiles(series_name);

CREATE TABLE IF NOT EXISTS character_forms (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    form_type TEXT NOT NULL DEFAULT 'primary',
    source_description TEXT NOT NULL DEFAULT '',
    target_description TEXT NOT NULL DEFAULT '',
    lora_flux_name TEXT,
    lora_video_name TEXT,
    lora_trigger TEXT NOT NULL DEFAULT '',
    lora_strength REAL NOT NULL DEFAULT 0.85,
    legacy_asset_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS character_form_styles (
    form_id TEXT NOT NULL REFERENCES character_forms(id) ON DELETE CASCADE,
    style_profile_id TEXT NOT NULL REFERENCES style_profiles(id) ON DELETE CASCADE,
    target_description TEXT NOT NULL DEFAULT '',
    geometry_mode TEXT NOT NULL DEFAULT 'silhouette_lock',
    lora_flux_name TEXT,
    lora_video_name TEXT,
    lora_trigger TEXT NOT NULL DEFAULT '',
    lora_strength REAL NOT NULL DEFAULT 0.85,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (form_id, style_profile_id)
);

CREATE TABLE IF NOT EXISTS character_media (
    id TEXT PRIMARY KEY,
    form_id TEXT NOT NULL REFERENCES character_forms(id) ON DELETE CASCADE,
    bank TEXT NOT NULL DEFAULT 'target',
    view_angle TEXT NOT NULL DEFAULT 'turnaround_sheet',
    file_path TEXT NOT NULL,
    is_primary INTEGER NOT NULL DEFAULT 0,
    is_sheet INTEGER NOT NULL DEFAULT 0,
    origin TEXT NOT NULL DEFAULT 'uploaded',
    source_chunk_id TEXT,
    embedding_json TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_char_media_form_bank ON character_media(form_id, bank);

CREATE TABLE IF NOT EXISTS project_cast (
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    form_id TEXT NOT NULL REFERENCES character_forms(id) ON DELETE CASCADE,
    PRIMARY KEY (project_id, form_id)
);

CREATE TABLE IF NOT EXISTS chunk_character_forms (
    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    form_id TEXT NOT NULL REFERENCES character_forms(id) ON DELETE CASCADE,
    slot INTEGER NOT NULL,
    PRIMARY KEY (chunk_id, slot)
);

CREATE TABLE IF NOT EXISTS character_sightings (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL DEFAULT 0,
    crop_path TEXT NOT NULL,
    full_frame_path TEXT,
    bbox_json TEXT,
    embedding_json TEXT,
    cluster_id TEXT,
    predicted_form_id TEXT REFERENCES character_forms(id) ON DELETE SET NULL,
    confidence REAL NOT NULL DEFAULT 0.0,
    label TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    triage_status TEXT NOT NULL DEFAULT 'unreviewed',
    resolved_form_id TEXT REFERENCES character_forms(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sightings_proj_status ON character_sightings(project_id, triage_status);

CREATE TABLE IF NOT EXISTS astra_reports (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    report_type TEXT NOT NULL,
    chunk_id TEXT REFERENCES chunks(id) ON DELETE CASCADE,
    scene_index INTEGER,
    video_take_id TEXT REFERENCES video_takes(id) ON DELETE CASCADE,
    form_id TEXT REFERENCES character_forms(id) ON DELETE CASCADE,
    model_used TEXT NOT NULL DEFAULT 'gpt-6.3-astra',
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_astra_reports_proj_type ON astra_reports(project_id, report_type, created_at DESC);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    batch_id TEXT,
    job_type TEXT NOT NULL,
    model_id TEXT,
    chunk_id TEXT REFERENCES chunks(id) ON DELETE CASCADE,
    chunk_index INTEGER,
    status TEXT NOT NULL,
    comfy_prompt_id TEXT,
    progress_current INTEGER NOT NULL DEFAULT 0,
    progress_total INTEGER NOT NULL DEFAULT 0,
    stage_label TEXT NOT NULL DEFAULT '',
    error_message TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}',
    recovery_meta_json TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_jobs_project_status ON jobs(project_id, status);

CREATE TABLE IF NOT EXISTS vfx_distilled_recipes (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    chunk_id TEXT,
    chunk_index INTEGER,
    vfx_job_id TEXT NOT NULL UNIQUE,
    provider TEXT NOT NULL DEFAULT 'openai',
    model_id TEXT NOT NULL DEFAULT 'astra_vfx',
    scene_type TEXT NOT NULL DEFAULT '',
    motion_intensity TEXT NOT NULL DEFAULT '',
    camera_motion TEXT NOT NULL DEFAULT '',
    frame_count INTEGER NOT NULL DEFAULT 0,
    chroma_shift REAL NOT NULL DEFAULT 0.0,
    mean_luma REAL NOT NULL DEFAULT 0.0,
    plate_count INTEGER NOT NULL DEFAULT 0,
    median_plate_spacing REAL NOT NULL DEFAULT 0.0,
    recommended_preset TEXT NOT NULL DEFAULT 'standard',
    techniques_json TEXT NOT NULL DEFAULT '{}',
    failure_diagnosis_json TEXT NOT NULL DEFAULT '{}',
    summary_text TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_vfx_recipes_scene ON vfx_distilled_recipes(scene_type, chroma_shift);

CREATE TABLE IF NOT EXISTS vfx_harvested_plates (
    id TEXT PRIMARY KEY,
    recipe_id TEXT NOT NULL REFERENCES vfx_distilled_recipes(id) ON DELETE CASCADE,
    project_id TEXT NOT NULL,
    chunk_index INTEGER,
    frame_index INTEGER NOT NULL,
    source_path TEXT NOT NULL,
    plate_path TEXT NOT NULL,
    edge_score REAL NOT NULL DEFAULT 0.0,
    caption TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_vfx_plates_proj ON vfx_harvested_plates(project_id, edge_score DESC);

CREATE TABLE IF NOT EXISTS router_feedback_log (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    chunk_index INTEGER,
    selected_take_id TEXT,
    selected_model_id TEXT NOT NULL,
    scene_type TEXT NOT NULL DEFAULT '',
    motion_intensity TEXT NOT NULL DEFAULT '',
    camera_motion TEXT NOT NULL DEFAULT '',
    frame_count INTEGER NOT NULL DEFAULT 0,
    chroma_shift REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_router_fb_proj ON router_feedback_log(project_id, created_at DESC);

CREATE TABLE IF NOT EXISTS dojo_sessions (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    stage TEXT NOT NULL DEFAULT 'video',
    mode TEXT NOT NULL DEFAULT 'hill_climb',
    chunk_ids_json TEXT NOT NULL DEFAULT '[]',
    config_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'queued',
    job_id TEXT,
    champion_trial_id TEXT,
    champion_kf_trial_id TEXT,
    astra_calls_used INTEGER NOT NULL DEFAULT 0,
    summary_json TEXT NOT NULL DEFAULT '{}',
    error_message TEXT,
    created_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_dojo_sessions_proj ON dojo_sessions(project_id, created_at DESC);

CREATE TABLE IF NOT EXISTS dojo_trials (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES dojo_sessions(id) ON DELETE CASCADE,
    iteration_index INTEGER NOT NULL DEFAULT 1,
    variant_label TEXT NOT NULL DEFAULT '',
    stage TEXT NOT NULL DEFAULT 'video',
    model_id TEXT NOT NULL,
    params_json TEXT NOT NULL DEFAULT '{}',
    prompt_append TEXT NOT NULL DEFAULT '',
    neg_prompt_append TEXT NOT NULL DEFAULT '',
    outputs_json TEXT NOT NULL DEFAULT '[]',
    comparison_sheet_path TEXT,
    render_seconds REAL NOT NULL DEFAULT 0.0,
    local_metrics_json TEXT NOT NULL DEFAULT '{}',
    astra_scores_json TEXT NOT NULL DEFAULT '{}',
    weighted_score REAL NOT NULL DEFAULT 0.0,
    decision TEXT NOT NULL DEFAULT 'pending',
    hypothesis TEXT NOT NULL DEFAULT '',
    astra_critique TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dojo_trials_session ON dojo_trials(session_id, iteration_index ASC);

CREATE TABLE IF NOT EXISTS calibration_presets (
    id TEXT PRIMARY KEY,
    project_id TEXT REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    stage TEXT NOT NULL DEFAULT 'video',
    model_id TEXT NOT NULL,
    params_json TEXT NOT NULL DEFAULT '{}',
    prompt_append TEXT NOT NULL DEFAULT '',
    neg_prompt_append TEXT NOT NULL DEFAULT '',
    anchor_mode TEXT NOT NULL DEFAULT 'start_only',
    anchor_strength REAL NOT NULL DEFAULT 0.75,
    auto_route_enabled INTEGER NOT NULL DEFAULT 0,
    route_rules_json TEXT NOT NULL DEFAULT '{}',
    source_dojo_session_id TEXT,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cal_presets_stage ON calibration_presets(stage, created_at DESC);

CREATE TABLE IF NOT EXISTS dojo_lessons (
    id TEXT PRIMARY KEY,
    project_id TEXT REFERENCES projects(id) ON DELETE CASCADE,
    stage TEXT NOT NULL DEFAULT 'video',
    model_id TEXT NOT NULL,
    scene_type TEXT NOT NULL DEFAULT 'any',
    motion_intensity TEXT NOT NULL DEFAULT 'any',
    anchor_mode TEXT NOT NULL DEFAULT 'start_only',
    outcome TEXT NOT NULL DEFAULT 'worked',
    summary TEXT NOT NULL,
    params_snapshot_json TEXT NOT NULL DEFAULT '{}',
    score_delta REAL NOT NULL DEFAULT 0.0,
    best_score REAL NOT NULL DEFAULT 0.0,
    source_session_id TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dojo_lessons_lookup ON dojo_lessons(stage, model_id, outcome, created_at DESC);

CREATE TABLE IF NOT EXISTS project_transcripts (
    project_id TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'completed',
    model_used TEXT NOT NULL DEFAULT 'small.en',
    language TEXT NOT NULL DEFAULT 'en',
    duration_sec REAL NOT NULL DEFAULT 0.0,
    full_text TEXT NOT NULL DEFAULT '',
    segments_json TEXT NOT NULL DEFAULT '[]',
    srt_path TEXT,
    json_path TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunk_source_links (
    id TEXT PRIMARY KEY,
    child_chunk_id TEXT NOT NULL UNIQUE REFERENCES chunks(id) ON DELETE CASCADE,
    child_project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    parent_chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    parent_project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    offset_frames INTEGER NOT NULL DEFAULT 0,
    speed_ratio REAL NOT NULL DEFAULT 1.0,
    derive_mode TEXT NOT NULL DEFAULT 'slice_video',
    audio_mode TEXT NOT NULL DEFAULT 'keep_child',
    match_score REAL NOT NULL DEFAULT 0.0,
    source_parent_take_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_source_links_child_proj ON chunk_source_links(child_project_id);
CREATE INDEX IF NOT EXISTS idx_source_links_parent ON chunk_source_links(parent_chunk_id);

CREATE TABLE IF NOT EXISTS chunk_source_segments (
    id TEXT PRIMARY KEY,
    child_chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    child_project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    segment_order INTEGER NOT NULL DEFAULT 0,
    child_start_frame INTEGER NOT NULL DEFAULT 0,
    child_end_frame INTEGER NOT NULL DEFAULT 0,
    parent_chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    parent_project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    parent_offset_frames INTEGER NOT NULL DEFAULT 0,
    speed_ratio REAL NOT NULL DEFAULT 1.0,
    transition_type TEXT NOT NULL DEFAULT 'cut',
    transition_frames INTEGER NOT NULL DEFAULT 0,
    match_score REAL NOT NULL DEFAULT 0.0,
    source_parent_take_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(child_chunk_id, segment_order)
);

CREATE INDEX IF NOT EXISTS idx_source_segs_child ON chunk_source_segments(child_chunk_id, segment_order);
CREATE INDEX IF NOT EXISTS idx_source_segs_child_proj ON chunk_source_segments(child_project_id);
CREATE INDEX IF NOT EXISTS idx_source_segs_parent ON chunk_source_segments(parent_chunk_id);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS frontier_usage_log (
    id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    capability TEXT NOT NULL,
    transport TEXT NOT NULL,
    project_id TEXT,
    job_id TEXT,
    units INTEGER NOT NULL DEFAULT 1,
    est_cost_usd REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'ok',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_frontier_usage_created ON frontier_usage_log(created_at DESC);

CREATE TABLE IF NOT EXISTS series_intros (
    id TEXT PRIMARY KEY,
    series_name TEXT NOT NULL,
    season_num INTEGER NOT NULL DEFAULT 1,
    name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    signature_path TEXT,
    duration_sec REAL NOT NULL DEFAULT 0.0,
    frame_count INTEGER NOT NULL DEFAULT 0,
    source_project_id TEXT REFERENCES projects(id) ON DELETE SET NULL,
    source_chunk_indices_json TEXT NOT NULL DEFAULT '[]',
    is_default INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_series_intros_series ON series_intros(series_name, season_num);

CREATE TABLE IF NOT EXISTS director_inbox (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    series_name TEXT NOT NULL DEFAULT 'Default Series',
    chunk_id TEXT REFERENCES chunks(id) ON DELETE CASCADE,
    form_id TEXT REFERENCES character_forms(id) ON DELETE CASCADE,
    category TEXT NOT NULL DEFAULT 'shot_review',
    severity TEXT NOT NULL DEFAULT 'action_needed',
    status TEXT NOT NULL DEFAULT 'open',
    headline TEXT NOT NULL,
    what_needed TEXT NOT NULL,
    what_happens_next TEXT NOT NULL DEFAULT '',
    thumbs_json TEXT NOT NULL DEFAULT '[]',
    options_json TEXT NOT NULL DEFAULT '[]',
    payload_json TEXT NOT NULL DEFAULT '{}',
    selected_option_id TEXT,
    resolution_note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    resolved_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_director_inbox_proj_status ON director_inbox(project_id, status, created_at DESC);

CREATE TABLE IF NOT EXISTS training_pairs (
    id TEXT PRIMARY KEY,
    series_name TEXT NOT NULL,
    project_id TEXT REFERENCES projects(id) ON DELETE SET NULL,
    chunk_id TEXT REFERENCES chunks(id) ON DELETE SET NULL,
    form_id TEXT REFERENCES character_forms(id) ON DELETE SET NULL,
    pair_kind TEXT NOT NULL DEFAULT 'keyframe',
    view_angle TEXT NOT NULL DEFAULT 'three_quarter',
    source_path TEXT NOT NULL,
    target_path TEXT NOT NULL,
    caption TEXT NOT NULL DEFAULT '',
    quality_score REAL NOT NULL DEFAULT 8.0,
    origin_model TEXT NOT NULL DEFAULT '',
    used_in_lora INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_training_pairs_series_form ON training_pairs(series_name, form_id, quality_score DESC);

CREATE TABLE IF NOT EXISTS taste_lessons (
    id TEXT PRIMARY KEY,
    series_name TEXT NOT NULL,
    form_type TEXT NOT NULL DEFAULT '',
    view_angle TEXT NOT NULL DEFAULT '',
    character_name TEXT NOT NULL DEFAULT '',
    reason_tag TEXT NOT NULL DEFAULT 'other',
    positive_rule TEXT NOT NULL DEFAULT '',
    negative_rule TEXT NOT NULL DEFAULT '',
    source_action TEXT NOT NULL DEFAULT 'user_delete',
    weight INTEGER NOT NULL DEFAULT 1,
    rejected_image_path TEXT,
    winner_image_path TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_taste_lessons_lookup ON taste_lessons(series_name, form_type, view_angle, weight DESC);

CREATE TABLE IF NOT EXISTS preference_pairs (
    id TEXT PRIMARY KEY,
    series_name TEXT NOT NULL,
    form_id TEXT REFERENCES character_forms(id) ON DELETE SET NULL,
    form_type TEXT NOT NULL DEFAULT '',
    view_angle TEXT NOT NULL DEFAULT '',
    winner_path TEXT NOT NULL,
    loser_path TEXT NOT NULL,
    prompt_used TEXT NOT NULL DEFAULT '',
    reason_tag TEXT NOT NULL DEFAULT 'other',
    source_action TEXT NOT NULL DEFAULT 'user_delete',
    model_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pref_pairs_series ON preference_pairs(series_name, created_at DESC);

CREATE TABLE IF NOT EXISTS series_lora_adapters (
    id TEXT PRIMARY KEY,
    series_name TEXT NOT NULL,
    lora_type TEXT NOT NULL DEFAULT 'series_style',
    lora_name TEXT NOT NULL,
    lora_path TEXT NOT NULL DEFAULT '',
    dataset_dir TEXT NOT NULL DEFAULT '',
    config_path TEXT NOT NULL DEFAULT '',
    trigger_word TEXT NOT NULL DEFAULT '',
    strength REAL NOT NULL DEFAULT 0.75,
    image_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'dataset_ready',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_series_loras_series ON series_lora_adapters(series_name, status);

CREATE TABLE IF NOT EXISTS drift_markers (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL DEFAULT 0,
    video_take_id TEXT,
    keyframe_take_id TEXT,
    timecode_sec REAL NOT NULL DEFAULT 0.0,
    worst_frame_idx INTEGER NOT NULL DEFAULT 0,
    stage TEXT NOT NULL DEFAULT 'clip',
    drift_score REAL NOT NULL DEFAULT 0.0,
    edge_score REAL NOT NULL DEFAULT 0.0,
    flicker_score REAL NOT NULL DEFAULT 0.0,
    warp_score REAL NOT NULL DEFAULT 0.0,
    palette_score REAL NOT NULL DEFAULT 0.0,
    failure_pattern TEXT NOT NULL DEFAULT 'unknown',
    severity TEXT NOT NULL DEFAULT 'warning',
    diagnosis TEXT NOT NULL DEFAULT '',
    recommended_fix_json TEXT NOT NULL DEFAULT '{}',
    seed INTEGER,
    retry_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_drift_markers_project ON drift_markers(project_id, status, timecode_sec);
CREATE INDEX IF NOT EXISTS idx_drift_markers_chunk ON drift_markers(chunk_id, status);

CREATE TABLE IF NOT EXISTS chunk_director_feedback (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    video_take_id TEXT,
    keyframe_take_id TEXT,
    user_note TEXT NOT NULL DEFAULT '',
    quick_tags_json TEXT NOT NULL DEFAULT '[]',
    frame_index INTEGER,
    proposal_json TEXT NOT NULL DEFAULT '{}',
    provider_model TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    applied_changes_json TEXT,
    created_at TEXT NOT NULL,
    applied_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_director_feedback_chunk ON chunk_director_feedback(chunk_id, created_at DESC);

CREATE TABLE IF NOT EXISTS director_chat_messages (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    chunk_id TEXT REFERENCES chunks(id) ON DELETE SET NULL,
    chunk_index INTEGER,
    role TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    actions_json TEXT NOT NULL DEFAULT '[]',
    applied_action_ids_json TEXT NOT NULL DEFAULT '[]',
    undo_snapshots_json TEXT NOT NULL DEFAULT '{}',
    provider_model TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_director_chat_project ON director_chat_messages(project_id, created_at ASC);

CREATE TABLE IF NOT EXISTS director_campaigns (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    chat_message_id TEXT REFERENCES director_chat_messages(id) ON DELETE SET NULL,
    created_by_user_id TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    brief_text TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'planned',
    config_json TEXT NOT NULL DEFAULT '{}',
    stages_json TEXT NOT NULL DEFAULT '[]',
    baseline_snapshot_json TEXT NOT NULL DEFAULT '{}',
    report_json TEXT NOT NULL DEFAULT '{}',
    started_at TEXT,
    deadline_at TEXT,
    finished_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_director_campaigns_proj ON director_campaigns(project_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_director_campaigns_status ON director_campaigns(status, updated_at DESC);

CREATE TABLE IF NOT EXISTS director_campaign_events (
    id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL REFERENCES director_campaigns(id) ON DELETE CASCADE,
    stage_key TEXT NOT NULL DEFAULT '',
    level TEXT NOT NULL DEFAULT 'info',
    message TEXT NOT NULL,
    chunk_id TEXT,
    artifact_path TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_director_campaign_events_camp ON director_campaign_events(campaign_id, created_at ASC);

CREATE TABLE IF NOT EXISTS series_lessons (
    id TEXT PRIMARY KEY,
    owner_user_id TEXT NOT NULL DEFAULT '',
    series_name TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'vfx_layer',
    tags_json TEXT NOT NULL DEFAULT '[]',
    title TEXT NOT NULL,
    lesson_text TEXT NOT NULL,
    source_project_id TEXT REFERENCES projects(id) ON DELETE SET NULL,
    source_chunk_id TEXT REFERENCES chunks(id) ON DELETE SET NULL,
    source_message_id TEXT,
    confidence REAL NOT NULL DEFAULT 0.85,
    use_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_series_lessons_scope ON series_lessons(owner_user_id, series_name, status, updated_at DESC);

CREATE TABLE IF NOT EXISTS edit_sequences (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL UNIQUE REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL DEFAULT 'Main Cut',
    fps_num INTEGER NOT NULL DEFAULT 16,
    fps_den INTEGER NOT NULL DEFAULT 1,
    sync_lock INTEGER NOT NULL DEFAULT 1,
    current_revision_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS edit_revisions (
    id TEXT PRIMARY KEY,
    sequence_id TEXT NOT NULL REFERENCES edit_sequences(id) ON DELETE CASCADE,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    parent_revision_id TEXT,
    revision_num INTEGER NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    timeline_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_edit_revisions_seq ON edit_revisions(sequence_id, revision_num DESC);

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL DEFAULT '',
    display_name TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL DEFAULT 'creator',
    storage_quota_gb REAL NOT NULL DEFAULT 100.0,
    monthly_frontier_budget_usd REAL NOT NULL DEFAULT 0.0,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    last_seen_at TEXT
);

CREATE TABLE IF NOT EXISTS user_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS project_shares (
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    permission TEXT NOT NULL DEFAULT 'co_director',
    created_at TEXT NOT NULL,
    PRIMARY KEY (project_id, user_id)
);

CREATE TABLE IF NOT EXISTS user_bug_reports (
    id TEXT PRIMARY KEY,
    project_id TEXT REFERENCES projects(id) ON DELETE CASCADE,
    chunk_id TEXT REFERENCES chunks(id) ON DELETE SET NULL,
    chunk_index INTEGER,
    author_user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    author_name TEXT NOT NULL DEFAULT '',
    scope TEXT NOT NULL DEFAULT 'chunk',
    category TEXT NOT NULL DEFAULT 'bug',
    note TEXT NOT NULL,
    context_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'open',
    resolution_note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    resolved_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_bug_reports_project ON user_bug_reports(project_id, status, created_at DESC);

CREATE TABLE IF NOT EXISTS export_presets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    scope_type TEXT NOT NULL DEFAULT 'base',
    scope_id TEXT NOT NULL DEFAULT '',
    parent_preset_id TEXT,
    resolution TEXT,
    codec TEXT,
    crf INTEGER,
    fps_mode TEXT,
    audio_codec TEXT,
    destination_dir TEXT,
    verify_checksum INTEGER NOT NULL DEFAULT 1,
    is_default INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_export_presets_scope ON export_presets(scope_type, scope_id);

CREATE TABLE IF NOT EXISTS transform_profiles (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    character_form_id TEXT,
    character_slug TEXT NOT NULL DEFAULT '',
    direction TEXT NOT NULL DEFAULT 'alternate_to_primary',
    version INTEGER NOT NULL DEFAULT 1,
    anchors_json TEXT NOT NULL DEFAULT '{}',
    loras_json TEXT NOT NULL DEFAULT '{}',
    beats_json TEXT NOT NULL DEFAULT '{}',
    validation_json TEXT NOT NULL DEFAULT '{}',
    export_json TEXT NOT NULL DEFAULT '{}',
    yaml_path TEXT NOT NULL DEFAULT '',
    is_default INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_transform_profiles_char ON transform_profiles(character_slug, direction);

CREATE TABLE IF NOT EXISTS scenery_frame_index (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL DEFAULT 0,
    video_take_id TEXT NOT NULL,
    frame_idx INTEGER NOT NULL DEFAULT 0,
    embedding_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_scenery_index_project ON scenery_frame_index(project_id, chunk_id);

CREATE TABLE IF NOT EXISTS upscale_runs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    source_label TEXT NOT NULL DEFAULT 'Source Video',
    source_path TEXT NOT NULL DEFAULT '',
    output_path TEXT NOT NULL DEFAULT '',
    engine TEXT NOT NULL DEFAULT 'seedvr2_7b_sharp',
    target_preset TEXT NOT NULL DEFAULT '1080p',
    target_width INTEGER NOT NULL DEFAULT 1920,
    target_height INTEGER NOT NULL DEFAULT 1080,
    color_correction TEXT NOT NULL DEFAULT 'lab',
    status TEXT NOT NULL DEFAULT 'queued',
    duration_sec REAL NOT NULL DEFAULT 0,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    error_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_upscale_runs_project ON upscale_runs(project_id, created_at DESC);
"""


def _ensure_column(conn: Any, table: str, column: str, ddl: str) -> None:
    if is_postgres():
        conn.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {ddl}")
        return
    cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def init_db() -> None:
    config.ensure_data_dirs()
    with db_conn() as conn:
        # Serialize schema/DDL migrations across simultaneous multi-replica pod startups on PostgreSQL
        if is_postgres():
            conn.execute("SELECT pg_advisory_xact_lock(878802)")
        conn.executescript(SCHEMA_SQL)
        # NULL means a legacy turn (unknown); [] records a text-only request.
        _ensure_column(conn, "director_chat_messages", "visual_context_json", "TEXT")
        # Zero-downtime ComfyUI prompt handoff/reattachment metadata across worker restarts
        _ensure_column(conn, "jobs", "recovery_meta_json", "TEXT")
        # Character-bound transformation choreography + 3-anchor Wan 2.2 VACE mid-beat anchor
        _ensure_column(conn, "characters", "transformation_beats_json", "TEXT NOT NULL DEFAULT '{}'")
        _ensure_column(conn, "chunks", "flf2v_mid_asset_id", "TEXT")
        _ensure_column(conn, "chunks", "flf2v_mid_frame_idx", "INTEGER")
        # Backward-compatible migrations for Swimlane 3.5 vision settings
        _ensure_column(conn, "projects", "vision_url", f"TEXT NOT NULL DEFAULT '{config.DEFAULT_VISION_URL}'")
        _ensure_column(conn, "projects", "vision_model", f"TEXT NOT NULL DEFAULT '{config.DEFAULT_VISION_MODEL}'")
        # Migrate any projects stuck on retired Ollama default ('qwen3.5:35b-a3b-bf16') to vLLM NVFP4 default
        conn.execute(
            "UPDATE projects SET vision_model = ? WHERE vision_model = 'qwen3.5:35b-a3b-bf16'",
            (config.DEFAULT_VISION_MODEL,),
        )
        _ensure_column(conn, "projects", "vision_auto_analyze", "INTEGER NOT NULL DEFAULT 1")
        _ensure_column(
            conn,
            "projects",
            "vision_auto_apply_threshold",
            f"REAL NOT NULL DEFAULT {config.DEFAULT_VISION_AUTO_APPLY_THRESHOLD}",
        )
        _ensure_column(
            conn,
            "projects",
            "vision_analysis_quality",
            f"TEXT NOT NULL DEFAULT '{config.DEFAULT_VISION_QUALITY}'",
        )
        # Backward-compatible migrations for Swimlane 3.5 unified video/motion analysis
        _ensure_column(conn, "chunk_analyses", "camera_motion", "TEXT NOT NULL DEFAULT 'static_locked'")
        _ensure_column(conn, "chunk_analyses", "motion_description", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "chunk_analyses", "motion_intensity", "TEXT NOT NULL DEFAULT 'moderate'")
        _ensure_column(conn, "chunk_analyses", "mid_chunk_entrances_json", "TEXT NOT NULL DEFAULT '[]'")
        _ensure_column(conn, "chunk_analyses", "recommended_video_prompt", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "chunk_analyses", "recommended_video_neg_prompt", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "chunk_analyses", "use_grounded_video_prompt", "INTEGER NOT NULL DEFAULT 1")
        _ensure_column(conn, "chunk_analyses", "video_advisory", "TEXT NOT NULL DEFAULT ''")
        # Shot-to-shot visual continuity look references (e.g., Chunk 0006 rendered clip -> Chunk 0007)
        _ensure_column(conn, "chunks", "look_ref_chunk_id", "TEXT")
        _ensure_column(conn, "chunks", "look_ref_frame_mode", "TEXT NOT NULL DEFAULT 'last'")
        _ensure_column(conn, "chunks", "look_ref_frame_offset", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "chunks", "color_match_enabled", "INTEGER NOT NULL DEFAULT 0")
        # Shared Series Vault support for Characters Bible
        _ensure_column(conn, "projects", "series_name", "TEXT NOT NULL DEFAULT 'Default Series'")
        # Optional Astra-authored per-angle LoRA captions on character forms
        _ensure_column(conn, "character_forms", "lora_captions_json", "TEXT NOT NULL DEFAULT '{}'")
        # Spatial grounding (bbox_2d + full_frame_path) for Character Triage sightings
        _ensure_column(conn, "character_sightings", "full_frame_path", "TEXT")
        _ensure_column(conn, "character_sightings", "bbox_json", "TEXT")
        # Dojo v2: Multi-keyframe anchors & Scene-Type Auto-Routing columns
        _ensure_column(conn, "dojo_trials", "anchor_mode", "TEXT NOT NULL DEFAULT 'start_only'")
        _ensure_column(conn, "calibration_presets", "anchor_mode", "TEXT NOT NULL DEFAULT 'start_only'")
        _ensure_column(conn, "calibration_presets", "anchor_strength", "REAL NOT NULL DEFAULT 0.75")
        _ensure_column(conn, "calibration_presets", "auto_route_enabled", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "calibration_presets", "route_rules_json", "TEXT NOT NULL DEFAULT '{}'")
        # Wave 1 migrations: color-matcher, DINOv2 embedding versioning, and faster-whisper transcripts
        _ensure_column(conn, "projects", "color_match_method", f"TEXT NOT NULL DEFAULT '{config.DEFAULT_COLOR_MATCH_METHOD}'")
        _ensure_column(conn, "projects", "whisper_model", f"TEXT NOT NULL DEFAULT '{config.DEFAULT_WHISPER_MODEL}'")
        _ensure_column(conn, "projects", "auto_transcribe", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "chunks", "color_match_method", "TEXT")
        _ensure_column(conn, "chunks", "dialogue_text", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "chunks", "dialogue_segments_json", "TEXT NOT NULL DEFAULT '[]'")
        _ensure_column(conn, "character_media", "embedding_model", "TEXT NOT NULL DEFAULT 'legacy_hsv_v1'")
        _ensure_column(conn, "character_sightings", "embedding_model", "TEXT NOT NULL DEFAULT 'legacy_hsv_v1'")
        # Wave 2 migrations: multi-modal V2V control mode
        _ensure_column(conn, "projects", "control_mode", f"TEXT NOT NULL DEFAULT '{config.DEFAULT_CONTROL_MODE}'")
        _ensure_column(conn, "chunks", "control_mode", "TEXT")
        # World & Cast Hierarchy + Multi-Target Style Profiles + Auto-Scout metadata
        _ensure_column(conn, "characters", "entity_category", "TEXT NOT NULL DEFAULT 'character'")
        _ensure_column(conn, "character_forms", "source_style_notes", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "character_forms", "geometry_mode", "TEXT NOT NULL DEFAULT 'silhouette_lock'")
        _ensure_column(conn, "projects", "active_style_profile_id", "TEXT")
        _ensure_column(conn, "character_media", "style_profile_id", "TEXT")
        _ensure_column(conn, "character_media", "quality_score", "REAL")
        _ensure_column(conn, "character_media", "splat_path", "TEXT")
        _ensure_column(conn, "character_media", "origin_model", "TEXT")
        _ensure_column(conn, "character_sightings", "suggested_angle", "TEXT")
        _ensure_column(conn, "character_sightings", "quality_score", "REAL")
        # Videepo 2.0: Multi-Episode Intake, Processing Policies & Master Intro Vault
        _ensure_column(conn, "projects", "season_num", "INTEGER")
        _ensure_column(conn, "projects", "episode_num", "INTEGER")
        # App-wide & per-chunk Developer Feedback Queue
        _ensure_column(conn, "user_bug_reports", "scope", "TEXT NOT NULL DEFAULT 'chunk'")
        _ensure_column(conn, "user_bug_reports", "context_json", "TEXT NOT NULL DEFAULT '{}'")
        # Project mode ('restyle' vs 'upscale_only')
        _ensure_column(conn, "projects", "project_mode", "TEXT NOT NULL DEFAULT 'restyle'")
        if is_postgres():
            try:
                conn.execute("ALTER TABLE user_bug_reports ALTER COLUMN project_id DROP NOT NULL")
            except Exception:
                pass
        _ensure_column(conn, "projects", "episode_code", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "projects", "episode_title", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "projects", "intake_summary_json", "TEXT NOT NULL DEFAULT '{}'")
        _ensure_column(conn, "chunks", "processing_policy", "TEXT NOT NULL DEFAULT 'render'")
        _ensure_column(conn, "chunks", "policy_reason", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "chunks", "master_intro_id", "TEXT")
        _ensure_column(conn, "chunks", "master_intro_offset_sec", "REAL NOT NULL DEFAULT 0.0")
        _ensure_column(conn, "chunks", "intro_unique", "INTEGER NOT NULL DEFAULT 0")
        # Phase B (v0.9.21): OTIO Master Timeline Frame Ranges on chunks and video_takes
        _ensure_column(conn, "chunks", "source_in_frame", "INTEGER")
        _ensure_column(conn, "chunks", "source_out_frame", "INTEGER")
        _ensure_column(conn, "video_takes", "source_in_frame", "INTEGER")
        _ensure_column(conn, "video_takes", "source_out_frame", "INTEGER")
        # Multi-Style Art Direction & Disjoint Project / Character / Chunk Style Overrides (v0.9.23)
        _ensure_column(conn, "style_profiles", "preset_key", "TEXT")
        _ensure_column(conn, "style_profiles", "default_use_char_sheets", "INTEGER NOT NULL DEFAULT 1")
        _ensure_column(conn, "style_profiles", "accent_color", "TEXT NOT NULL DEFAULT '#8b5cf6'")
        _ensure_column(conn, "character_forms", "default_style_profile_id", "TEXT")
        _ensure_column(conn, "chunks", "style_profile_id", "TEXT")
        _ensure_column(conn, "chunk_character_forms", "style_profile_id", "TEXT")
        _ensure_column(conn, "projects", "owner_user_id", "TEXT NOT NULL DEFAULT 'usr_admin'")
        _ensure_column(conn, "characters", "owner_user_id", "TEXT NOT NULL DEFAULT 'usr_admin'")
        conn.execute(
            """
            INSERT INTO users (
                id, username, password_hash, display_name, role,
                storage_quota_gb, monthly_frontier_budget_usd, is_active, created_at
            ) VALUES ('usr_admin', 'admin', '', 'Studio Owner', 'admin', 2000.0, 999.0, 1, ?)
            ON CONFLICT DO NOTHING
            """,
            (utc_now(),),
        )
        bootstrap_pw = os.environ.get("VIDEEPO_ADMIN_PASSWORD", "").strip()
        if bootstrap_pw:
            from . import auth as _auth_mod
            adm_row = conn.execute("SELECT password_hash FROM users WHERE id = 'usr_admin'").fetchone()
            if adm_row and not (adm_row["password_hash"] or "").strip():
                conn.execute(
                    "UPDATE users SET password_hash = ? WHERE id = 'usr_admin'",
                    (_auth_mod.hash_password(bootstrap_pw),),
                )
        _migrate_legacy_character_sheets(conn)
        _migrate_world_hierarchy_and_styles(conn)
        from . import otio_ranges
        otio_ranges.backfill_all_projects_frame_ranges(conn)
        # In single-process SQLite mode, mark previously running/queued jobs from a crash as canceled.
        # In multi-pod PostgreSQL mode, NEVER cancel running/queued jobs during init_db() so rolling
        # updates preserve active renders on the draining leader pod and queued jobs for the incoming leader!
        if not is_postgres():
            conn.execute(
                "UPDATE jobs SET status = 'canceled', error_message = 'Server restarted during execution', finished_at = ? "
                "WHERE status IN ('running', 'queued')",
                (utc_now(),),
            )


def _parse_character_and_form(asset_name: str) -> tuple[str, str, str]:
    """Heuristically group legacy flat sheet names (e.g. vanguard_alt -> Vanguard / Alternate (1))."""
    raw = asset_name.strip().lower()
    parts = [p for p in raw.replace("-", "_").split("_") if p]
    if len(parts) >= 2 and parts[-1] in ("primary", "main", "mech", "armor", "humanoid"):
        char_nm = " ".join(w.capitalize() for w in parts[:-1])
        return char_nm or "Character", "Primary", "primary"
    if len(parts) >= 2 and parts[-1] in ("alt", "alternate", "vehicle", "flight", "falcon", "wolf", "creature"):
        char_nm = " ".join(w.capitalize() for w in parts[:-1])
        return char_nm or "Character", f"{parts[-1].capitalize()} Look", "alternate"
    pretty = " ".join(w.capitalize() for w in parts)
    return pretty or "Character", "Primary", "primary"


def _migrate_legacy_character_sheets(conn: sqlite3.Connection) -> None:
    """
    Idempotently migrate existing `assets` (kind='character_sheet') into the hierarchical
    `characters` -> `character_forms` -> `character_media` + `project_cast` + `chunk_character_forms`
    tables while preserving legacy asset IDs for zero-breakage compatibility.
    """
    rows = conn.execute(
        """
        SELECT a.*, p.name AS project_name, p.series_name
        FROM assets a
        JOIN projects p ON p.id = a.project_id
        WHERE a.kind = 'character_sheet'
        ORDER BY a.name ASC
        """
    ).fetchall()
    if not rows:
        return

    now = utc_now()
    for r in rows:
        aid = r["id"]
        fp = (r["file_path"] or "").strip()
        # Never resurrect legacy asset paths whose files no longer exist on disk
        if not fp or not Path(fp).exists():
            continue
        # Skip if already migrated as a character_media or legacy_asset_id
        already = conn.execute(
            "SELECT id FROM character_media WHERE file_path = ? AND origin = 'migrated'",
            (fp,),
        ).fetchone()
        if already:
            continue

        series_name = r["series_name"] or "Default Series"

        char_name, form_name, form_type = _parse_character_and_form(r["name"])

        char_row = conn.execute(
            "SELECT id FROM characters WHERE series_name = ? AND lower(name) = lower(?)",
            (series_name, char_name),
        ).fetchone()
        if char_row:
            char_id = char_row["id"]
        else:
            char_id = new_id("chr")
            faction = "Ships" if "Starcarrier" in char_name else ""
            conn.execute(
                "INSERT INTO characters (id, series_name, name, faction, notes, created_at, updated_at) VALUES (?, ?, ?, ?, '', ?, ?)",
                (char_id, series_name, char_name, faction, now, now),
            )

        form_row = conn.execute(
            "SELECT id FROM character_forms WHERE character_id = ? AND lower(name) = lower(?)",
            (char_id, form_name),
        ).fetchone()
        if form_row:
            form_id = form_row["id"]
        else:
            form_id = new_id("frm")
            conn.execute(
                """
                INSERT INTO character_forms (
                    id, character_id, name, form_type, source_description, target_description,
                    legacy_asset_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    form_id,
                    char_id,
                    form_name,
                    form_type,
                    r["description"] or f"{char_name} ({form_name})",
                    r["description"] or f"{char_name} ({form_name})",
                    aid,
                    now,
                    now,
                ),
            )

        # Ensure form is in the project's Active Cast
        conn.execute(
            "INSERT INTO project_cast (project_id, form_id) VALUES (?, ?) ON CONFLICT DO NOTHING",
            (r["project_id"], form_id),
        )

        # Add media to Target Bank (with angle detection from filename/name)
        nm_low = r["name"].lower()
        view_angle = "closeup" if "closeup" in nm_low else ("turnaround_sheet" if r["is_sheet"] else "three_quarter")
        has_primary = conn.execute(
            "SELECT 1 FROM character_media WHERE form_id = ? AND bank = 'target' AND is_primary = 1",
            (form_id,),
        ).fetchone()
        conn.execute(
            """
            INSERT INTO character_media (
                id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, created_at
            ) VALUES (?, ?, 'target', ?, ?, ?, ?, 'migrated', ?)
            """,
            (
                new_id("cmed"),
                form_id,
                view_angle,
                r["file_path"],
                0 if has_primary else 1,
                int(r["is_sheet"] or 0),
                now,
            ),
        )

        # Mirror existing chunk_character_sheets links into chunk_character_forms
        ccs_rows = conn.execute(
            "SELECT chunk_id, slot FROM chunk_character_sheets WHERE asset_id = ?",
            (aid,),
        ).fetchall()
        for ccs in ccs_rows:
            conn.execute(
                "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                (ccs["chunk_id"], form_id, ccs["slot"]),
            )


def _migrate_world_hierarchy_and_styles(conn: sqlite3.Connection) -> None:
    """
    Idempotently classify legacy Ship/Base/Prop entries into their top-level entity_category
    and ensure every series has a default Target Art Style profile.
    """
    rows = conn.execute("SELECT id, name, faction, entity_category FROM characters").fetchall()
    for r in rows:
        if (r["entity_category"] or "character") != "character":
            continue
        nm = (r["name"] or "").lower()
        fac = (r["faction"] or "").lower()
        if any(tok in nm for tok in ("starcarrier", "dreadship", "starship", "shuttle")) or fac in ("ship", "ships", "starships"):
            if "bridge" in nm or "base" in nm or "interior" in nm:
                conn.execute("UPDATE characters SET entity_category = 'base' WHERE id = ?", (r["id"],))
            else:
                conn.execute("UPDATE characters SET entity_category = 'ship' WHERE id = ?", (r["id"],))
        elif any(tok in nm for tok in ("base", "bridge", "command center", "headquarters")) or fac in ("base", "bases", "location", "set"):
            conn.execute("UPDATE characters SET entity_category = 'base' WHERE id = ?", (r["id"],))
        elif fac in ("prop", "props", "gear", "weapon", "weapons", "accessory"):
            conn.execute("UPDATE characters SET entity_category = 'prop' WHERE id = ?", (r["id"],))

    series_rows = conn.execute(
        "SELECT DISTINCT series_name FROM projects UNION SELECT DISTINCT series_name FROM characters"
    ).fetchall()
    now = utc_now()
    for sr in series_rows:
        sname = (sr["series_name"] or "").strip() or "Default Series"
        existing = conn.execute(
            "SELECT id FROM style_profiles WHERE series_name = ? ORDER BY is_default DESC, created_at ASC LIMIT 1",
            (sname,),
        ).fetchone()
        if existing:
            sp_id = existing["id"]
            conn.execute(
                "UPDATE style_profiles SET preset_key = 'imax_photoreal' WHERE id = ? AND (preset_key IS NULL OR preset_key = '') AND is_default = 1",
                (sp_id,),
            )
        else:
            sp_id = new_id("sty")
            conn.execute(
                """
                INSERT INTO style_profiles (id, series_name, name, description, prompt_prefix, neg_prompt, is_default, preset_key, default_use_char_sheets, accent_color, created_at, updated_at)
                VALUES (?, ?, 'IMAX Photoreal (Default)', 'Default target art style profile for this series.', '', '', 1, 'imax_photoreal', 1, '#8b5cf6', ?, ?)
                """,
                (sp_id, sname, now, now),
            )
        conn.execute(
            "UPDATE projects SET active_style_profile_id = ? WHERE series_name = ? AND (active_style_profile_id IS NULL OR active_style_profile_id = '')",
            (sp_id, sname),
        )
        conn.execute(
            """
            UPDATE character_media
            SET style_profile_id = ?
            WHERE bank = 'target'
              AND (style_profile_id IS NULL OR style_profile_id = '')
              AND form_id IN (
                SELECT cf.id FROM character_forms cf
                JOIN characters c ON c.id = cf.character_id
                WHERE c.series_name = ?
              )
            """,
            (sp_id, sname),
        )


def row_to_dict(row: Any) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    return dict(row)


def parse_json_col(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default
