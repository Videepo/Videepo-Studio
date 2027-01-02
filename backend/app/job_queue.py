from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import shutil
import threading
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional, Set, Tuple

import cv2
import httpx
from fastapi import WebSocket
from PIL import Image, ImageDraw, ImageFilter

from . import astra_client, characters_service, config, control_maps, creator_quality, db, dojo_engine, embedder, episode_intake, escalation_engine, frontier, gpu_agent_client, hardware_scheduler, local_flow_vfx, lora_trainer, media, restyle_vfx, self_improvement, source_scout, transcriber, vfx_distillation, vision, workflows
from .comfy_client import ComfyClient, ComfyHandoffError, ComfyInterruptedError
from .frontier.image_errors import ImageEditError
from .vision import VisionClient


class WebSocketHub:
    """
    WebSocket broadcast hub with transparent PostgreSQL `LISTEN / NOTIFY` cross-pod bridge
    when `VIDEEPO_DATABASE_URL` is configured (zero Redis dependency).
    """

    PG_CHANNEL = "videepo_ws"

    def __init__(self) -> None:
        self.instance_id = uuid.uuid4().hex[:10]
        self._connections: Set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self._pg_listen_task: Optional[asyncio.Task[None]] = None
        self._pg_stop = False
        self._on_remote_event: Optional[Callable[[str, Dict[str, Any]], Coroutine[Any, Any, None]]] = None

    def start_listener(
        self,
        on_remote_event: Optional[Callable[[str, Dict[str, Any]], Coroutine[Any, Any, None]]] = None,
    ) -> None:
        self._on_remote_event = on_remote_event
        self._pg_stop = False
        if not db.is_postgres():
            return
        if self._pg_listen_task is None or self._pg_listen_task.done():
            self._pg_listen_task = asyncio.create_task(self._pg_listen_loop())

    async def stop_listener(self) -> None:
        self._pg_stop = True
        if self._pg_listen_task and not self._pg_listen_task.done():
            self._pg_listen_task.cancel()
            try:
                await self._pg_listen_task
            except asyncio.CancelledError:
                pass
        self._pg_listen_task = None

    async def _pg_listen_loop(self) -> None:
        while not self._pg_stop and db.is_postgres():
            pg_conn = None
            try:
                import psycopg

                pg_conn = await psycopg.AsyncConnection.connect(db.get_database_url(), autocommit=True)
                await pg_conn.execute(f"LISTEN {self.PG_CHANNEL}")
                async for notify in pg_conn.notifies():
                    if self._pg_stop:
                        break
                    try:
                        env = json.loads(notify.payload)
                    except Exception:
                        continue
                    if not isinstance(env, dict) or env.get("origin") == self.instance_id:
                        continue
                    raw_msg = env.get("msg")
                    if not isinstance(raw_msg, str):
                        continue
                    await self._broadcast_local_raw(raw_msg)
                    if self._on_remote_event is not None:
                        try:
                            parsed = json.loads(raw_msg)
                            ev_name = str(parsed.get("event") or "")
                            ev_data = parsed.get("data") if isinstance(parsed.get("data"), dict) else {}
                            if ev_name:
                                await self._on_remote_event(ev_name, ev_data)
                        except Exception:
                            pass
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(2.0)
            finally:
                if pg_conn is not None:
                    try:
                        await pg_conn.close()
                    except Exception:
                        pass

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._connections.add(ws)

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(ws)

    async def _broadcast_local_raw(self, payload: str) -> None:
        async with self._lock:
            conns = list(self._connections)
        if not conns:
            return
        dead: List[WebSocket] = []
        for ws in conns:
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self._connections.discard(ws)

    @staticmethod
    def _send_pg_notify_sync(channel: str, envelope_str: str) -> None:
        with db.db_conn() as conn:
            conn.execute("SELECT pg_notify(?, ?)", (channel, envelope_str))

    async def broadcast(self, event: str, data: Dict[str, Any]) -> None:
        payload = json.dumps({"event": event, "data": data})
        await self._broadcast_local_raw(payload)
        if not db.is_postgres():
            return
        notify_msg = payload
        # Postgres NOTIFY payload max is 8000 bytes; send compact summary if oversized
        if len(notify_msg.encode("utf-8")) > 7200:
            compact_data: Dict[str, Any] = {"truncated_notify": True}
            for k in ("id", "project_id", "chunk_id", "chunk_index", "status", "stage_label", "progress_current", "progress_total", "job_type"):
                if isinstance(data, dict) and k in data:
                    compact_data[k] = data[k]
            notify_msg = json.dumps({"event": event, "data": compact_data})
        env_str = json.dumps({"origin": self.instance_id, "msg": notify_msg})
        try:
            await asyncio.to_thread(self._send_pg_notify_sync, self.PG_CHANNEL, env_str)
        except Exception:
            pass


async def _checked_keyframe_edit(*, output_path: Path, **options):
    """Accept only a new, decodable image. Never expose raw response/transport text."""
    complete = False
    try:
        try:
            result = await frontier.run_frontier_image_edit(output_path=output_path, **options)
        except (ImageEditError, InterruptedError, ComfyInterruptedError,
                frontier.FrontierNotConfiguredError, frontier.FrontierBudgetExceededError):
            raise
        except (httpx.HTTPError, RuntimeError, OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            raise ImageEditError.from_exception(exc) from None
        if not isinstance(result, dict) or not output_path.is_file():
            raise ImageEditError('no_output')
        try:
            with Image.open(output_path) as image:
                if options['exact_resize'] and image.size != (options['width'], options['height']):
                    raise ImageEditError('no_output')
                image.load()
        except (OSError, ValueError, SyntaxError):
            raise ImageEditError('no_output') from None
        complete = True
        return result
    finally:
        if not complete:
            output_path.unlink(missing_ok=True)


def _disjoint_style_mix_clause(eff_styles: Optional[Dict[str, Any]], sheets: List[Dict[str, Any]]) -> str:
    """Build a tightly scoped prompt clause when one or more attached characters disjoin from the scene style."""
    if not eff_styles or not eff_styles.get("has_disjoint_styles"):
        return ""
    scene_sp = eff_styles.get("scene_style") or {}
    scene_name = (scene_sp.get("name") or "the project scene style").strip()
    disjoint_parts: List[str] = []
    seen_names: Set[str] = set()
    for s in sheets:
        if not s.get("is_disjoint_style"):
            continue
        cname = str(s.get("name") or "Character").strip()
        if cname in seen_names:
            continue
        seen_names.add(cname)
        sname = str(s.get("style_name") or "").strip()
        spref = str(s.get("style_prompt_prefix") or "").strip()
        if sname:
            detail = f"{sname} ({spref})" if spref else sname
            disjoint_parts.append(f"Render ONLY {cname} specifically in {detail}")
    if not disjoint_parts:
        return ""
    return (
        f" VISUAL STYLE MIX: Keep the environment, background, camera, and world lighting strictly in {scene_name}. "
        + "; ".join(disjoint_parts)
        + f", preserving crisp visual style contrast against the {scene_name} world."
    )


def _anchor_prompts(chunk, project, analysis, sheets, eff_styles=None):
    """Rebuild automatic still prompts: old cached text may describe the entire cast."""
    scene_sp = (eff_styles or {}).get("scene_style") or {}
    sp_prefix = (scene_sp.get("prompt_prefix") or "").strip()
    sp_neg = (scene_sp.get("neg_prompt") or "").strip()
    base = sp_prefix or project.get('default_style_prompt') or config.DEFAULT_STYLE_PROMPT
    negative = sp_neg or project.get('default_style_neg') or config.DEFAULT_STYLE_NEG
    if chunk.get('style_prompt_override'):
        return chunk['style_prompt_override'], chunk.get('style_neg_override') or negative
    identities = [s for s in sheets if s.get('kind') != 'style_ref']
    offset = int(chunk.get('keyframe_frame_offset') or 0)
    scene_is_default = bool(scene_sp.get("is_default", True))
    if (analysis and analysis.get('use_grounded_prompt') and analysis.get('status') == 'completed'
            and (characters_service.anchor_identity_ids(analysis, offset)
                 or (offset == 0 and analysis.get('scene_type') in ('empty_environment', 'space_or_fx', 'fade_or_dark')))):
        positive, negative = vision.synthesize_grounded_prompts(
            scene_type=analysis['scene_type'], scene_description=analysis['scene_description'],
            lighting_and_setting=analysis['lighting_and_setting'], accepted_sheets=identities,
            default_style_prompt=base, default_style_neg=negative,
            style_is_default=scene_is_default,
        )
    else:
        positive = (
            workflows.build_multiref_style_prompt(identities, base, style_is_default=scene_is_default)
            if identities
            else base
        )
    if len(identities) < len(sheets):
        positive += ' Use the remaining references for style only; never copy subjects from them.'
    mix_clause = _disjoint_style_mix_clause(eff_styles, identities)
    if mix_clause:
        positive += mix_clause
    positive += ' Preserve only the subjects visible in the source still at their original scale.'
    return positive, chunk.get('style_neg_override') or negative


class JobManager:
    """
    Single-GPU serialized background job runner for split, keyframe, video, and merge tasks.
    Supports multi-pod K3s deployments via PostgreSQL session advisory lock (`878801`),
    DB-backed fair per-user round-robin scheduling, cross-pod cancellation, and graceful
    `SIGTERM` rollout draining without dropping active ComfyUI renders.
    """

    def __init__(self, ws_hub: WebSocketHub) -> None:
        self.ws_hub = ws_hub
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._wakeup: Optional[asyncio.Event] = None
        self._draining: bool = False
        self._is_leader: bool = False
        self._last_owner_user_id: Optional[str] = None
        self._worker_task: Optional[asyncio.Task[None]] = None
        self._current_job_id: Optional[str] = None
        self._current_comfy_url: str = config.DEFAULT_COMFY_URL
        self._current_cancel_async: Optional[asyncio.Event] = None
        self._current_cancel_thread: Optional[threading.Event] = None
        self._handoff_event: Optional[asyncio.Event] = None
        self._canceled_job_ids: Set[str] = set()
        self._last_loaded_model: Optional[str] = None
        self._warm_models: Set[str] = set()
        self._gpu_vram_total_gb: Optional[float] = None
        self._active_vision_client: Optional[VisionClient] = None
        self._comfy_freed_for_vision: bool = False
        self._vision_prep_lock: Optional[asyncio.Lock] = None
        self._active_wave_job_ids: Set[str] = set()
        self._campaign_task: Optional[asyncio.Task] = None

    @property
    def is_draining(self) -> bool:
        return self._draining

    @property
    def is_gpu_leader(self) -> bool:
        return self._is_leader

    def notify_wakeup(self) -> None:
        if self._wakeup is not None:
            self._wakeup.set()

    async def handle_remote_ws_event(self, event: str, data: Dict[str, Any]) -> None:
        """React to cross-pod `LISTEN/NOTIFY` events (new queued job wakeup or cross-pod cancel)."""
        if event != "job_updated" or not isinstance(data, dict):
            return
        st = str(data.get("status") or "")
        jid = str(data.get("id") or "")
        if st == "queued":
            self.notify_wakeup()
        elif st == "canceled" and jid:
            self._canceled_job_ids.add(jid)
            if self._current_job_id == jid:
                await self._interrupt_active_local_render()

    async def _interrupt_active_local_render(self) -> None:
        if self._current_cancel_async:
            self._current_cancel_async.set()
        if self._current_cancel_thread:
            self._current_cancel_thread.set()
        client = ComfyClient(self._current_comfy_url)
        await client.interrupt()

    def start(self) -> None:
        self._draining = False
        if not config.ENABLE_GPU_WORKER:
            self._is_leader = False
            self._handoff_event = None
            return
        if self._worker_task is None or self._worker_task.done():
            self._queue = asyncio.Queue()
            self._wakeup = asyncio.Event()
            self._wakeup.set()
            self._handoff_event = asyncio.Event()
            self._vision_prep_lock = asyncio.Lock()
            self._active_wave_job_ids.clear()
            self._worker_task = asyncio.create_task(self._worker_loop())
        if self._campaign_task is None or self._campaign_task.done():
            from . import campaign_runner

            self._campaign_task = asyncio.create_task(campaign_runner.supervisor_loop(self))

    async def drain_and_stop(self, timeout_sec: float = 580.0) -> None:
        """
        Graceful SIGTERM handover for zero-downtime K3s rolling updates:
          1) Mark `_draining = True` so `/api/v1/system/ready` returns 503 immediately and no new jobs are claimed.
          2) Signal `_handoff_event` so any in-flight ComfyUI render detaches cleanly WITHOUT calling /interrupt,
             preserving its persisted `comfy_prompt_id` + `recovery_meta_json` for the incoming worker pod.
          3) Wait up to `timeout_sec` for non-ComfyUI steps (or final muxing) to finish cleanly.
          4) Release the PostgreSQL GPU leader advisory lock so the incoming pod reattaches immediately.
        """
        self._draining = True
        if self._handoff_event is not None:
            self._handoff_event.set()
        self.notify_wakeup()
        if not config.ENABLE_GPU_WORKER:
            self._is_leader = False
            return
        if self._campaign_task and not self._campaign_task.done():
            self._campaign_task.cancel()
            try:
                await self._campaign_task
            except asyncio.CancelledError:
                pass
        if self._worker_task and not self._worker_task.done():
            try:
                await asyncio.wait_for(self._worker_task, timeout=timeout_sec)
            except asyncio.TimeoutError:
                self._worker_task.cancel()
                try:
                    await self._worker_task
                except asyncio.CancelledError:
                    pass
        self._is_leader = False
        await asyncio.to_thread(db.release_gpu_leader_lock)

    async def stop_worker(self) -> None:
        self._draining = True
        await self.cancel_all()
        self.notify_wakeup()
        if self._campaign_task and not self._campaign_task.done():
            self._campaign_task.cancel()
            try:
                await self._campaign_task
            except asyncio.CancelledError:
                pass
        if self._worker_task and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        self._is_leader = False
        await asyncio.to_thread(db.release_gpu_leader_lock)

    async def enqueue_job(
        self,
        project_id: str,
        job_type: str,
        stage_label: str,
        batch_id: Optional[str] = None,
        model_id: Optional[str] = None,
        chunk_id: Optional[str] = None,
        chunk_index: Optional[int] = None,
        payload: Optional[Dict[str, Any]] = None,
        *,
        transaction: Any = None,
    ) -> Dict[str, Any]:
        """With a caller's transaction, defer wakeup and broadcast to that caller after commit."""
        job_id = db.new_id("job")
        now = db.utc_now()
        with (db.db_conn() if transaction is None else nullcontext(transaction)) as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, project_id, batch_id, job_type, model_id, chunk_id, chunk_index,
                    status, progress_current, progress_total, stage_label, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', 0, 0, ?, ?, ?)
                """,
                (
                    job_id,
                    project_id,
                    batch_id,
                    job_type,
                    model_id,
                    chunk_id,
                    chunk_index,
                    stage_label,
                    json.dumps(payload or {}),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        job = db.row_to_dict(row)
        assert job is not None
        if transaction is not None:
            return job
        await self._queue.put(job_id)
        self.notify_wakeup()
        await self.ws_hub.broadcast("job_updated", job)
        return job

    async def cancel_job(self, job_id: str) -> Dict[str, Any]:
        self._canceled_job_ids.add(job_id)
        if self._current_job_id == job_id:
            await self._interrupt_active_local_render()
        else:
            self._mark_job(job_id, status="canceled", stage_label="Canceled", finished=True)
            await self._broadcast_job(job_id)
        with db.db_conn() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return db.row_to_dict(row) or {"id": job_id, "status": "canceled"}

    async def cancel_all(self, project_id: Optional[str] = None, job_type: Optional[str] = None) -> int:
        with db.db_conn() as conn:
            sql = "SELECT id, status FROM jobs WHERE status IN ('queued', 'running')"
            params: List[Any] = []
            if project_id:
                sql += " AND project_id = ?"
                params.append(project_id)
            if job_type:
                sql += " AND job_type = ?"
                params.append(job_type)
            rows = conn.execute(sql, params).fetchall()

        count = 0
        for r in rows:
            jid = r["id"]
            self._canceled_job_ids.add(jid)
            if jid == self._current_job_id:
                await self._interrupt_active_local_render()
            else:
                self._mark_job(jid, status="canceled", stage_label="Stopped by user", finished=True)
                await self._broadcast_job(jid)
            count += 1
        return count

    def _mark_job(
        self,
        job_id: str,
        status: Optional[str] = None,
        progress_current: Optional[int] = None,
        progress_total: Optional[int] = None,
        stage_label: Optional[str] = None,
        comfy_prompt_id: Optional[str] = None,
        recovery_meta: Optional[Dict[str, Any]] = None,
        clear_recovery_meta: bool = False,
        error_message: Optional[str] = None,
        started: bool = False,
        finished: bool = False,
    ) -> None:
        sets: List[str] = []
        vals: List[Any] = []
        if status is not None:
            sets.append("status = ?")
            vals.append(status)
        if progress_current is not None:
            sets.append("progress_current = ?")
            vals.append(progress_current)
        if progress_total is not None:
            sets.append("progress_total = ?")
            vals.append(progress_total)
        if stage_label is not None:
            sets.append("stage_label = ?")
            vals.append(stage_label)
        if comfy_prompt_id is not None:
            sets.append("comfy_prompt_id = ?")
            vals.append(comfy_prompt_id)
        if clear_recovery_meta:
            sets.append("recovery_meta_json = NULL")
        elif recovery_meta is not None:
            sets.append("recovery_meta_json = ?")
            vals.append(json.dumps(recovery_meta))
        if error_message is not None:
            sets.append("error_message = ?")
            vals.append(error_message)
        if started:
            sets.append("started_at = ?")
            vals.append(db.utc_now())
        if finished:
            sets.append("finished_at = ?")
            vals.append(db.utc_now())
        if not sets:
            return
        vals.append(job_id)
        with db.db_conn() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", vals)

    async def _broadcast_job(self, job_id: str) -> None:
        with db.db_conn() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row:
            await self.ws_hub.broadcast("job_updated", db.row_to_dict(row) or {})

    def _select_next_queued_job_sync(self) -> Optional[Tuple[str, str]]:
        """
        Select the next `status = 'queued'` job from DB with:
          1) Hardware-tier wave-batching (when enabled on 12-48 GB GPUs)
          2) Fair per-user round-robin scheduling across `projects.owner_user_id`
        """
        picked_id: Optional[str] = None
        try:
            f_cfg = frontier.get_frontier_settings()
            hw_cfg = f_cfg.get("hardware") or {}
            hw_tier = hardware_scheduler.classify_hardware_tier(
                float(self._gpu_vram_total_gb or 96.0),
                tier_override=str(hw_cfg.get("tier_override") or "auto"),
                wave_batching_pref=str(hw_cfg.get("wave_batching") or "auto"),
            )
            if hw_tier.get("wave_batched_enabled"):
                with db.db_conn() as conn:
                    picked_id = hardware_scheduler.select_next_wave_batched_job_id(
                        conn,
                        warm_model_id=self._last_loaded_model,
                        vision_currently_awake=self._active_vision_client is not None,
                    )
        except Exception:
            picked_id = None

        with db.db_conn() as conn:
            if picked_id:
                row = conn.execute(
                    "SELECT j.id, COALESCE(p.owner_user_id, 'usr_admin') AS owner_id "
                    "FROM jobs j LEFT JOIN projects p ON p.id = j.project_id "
                    "WHERE j.id = ? AND j.status = 'queued'",
                    (picked_id,),
                ).fetchone()
                if row:
                    return str(row["id"]), str(row["owner_id"])

            rows = conn.execute(
                """
                SELECT j.id, j.payload_json, COALESCE(p.owner_user_id, 'usr_admin') AS owner_id
                FROM jobs j
                LEFT JOIN projects p ON p.id = j.project_id
                WHERE j.status = 'queued'
                ORDER BY j.created_at ASC
                LIMIT 64
                """
            ).fetchall()
            if not rows:
                return None

            # Fair per-user round-robin: if multiple users have queued jobs, alternate owners
            if self._last_owner_user_id:
                alt = next((r for r in rows if str(r["owner_id"]) != self._last_owner_user_id), None)
                if alt is not None:
                    return str(alt["id"]), str(alt["owner_id"])
            first = rows[0]
            return str(first["id"]), str(first["owner_id"])

    async def _recover_running_jobs_on_leader_takeover(self) -> bool:
        """
        Reconcile any `status='running'` jobs when a worker pod acquires the GPU leader lock:
          - Keyframe/video jobs with persisted `comfy_prompt_id` + `recovery_meta_json`:
            inspect ComfyUI `/history/{pid}` and `/queue`; harvest completed outputs immediately or
            reattach live WebSocket progress until finished (never interrupting ComfyUI!).
          - Idempotent `analyze`/`locate_boxes` jobs: safely re-queue.
          - All other non-recoverable running jobs: mark failed cleanly.
        Returns True if another graceful handoff (`ComfyHandoffError`) occurred during recovery.
        """
        with db.db_conn() as conn:
            stale = [dict(r) for r in conn.execute("SELECT * FROM jobs WHERE status = 'running' ORDER BY started_at ASC").fetchall()]
        if not stale:
            return False

        for job in stale:
            jid = str(job["id"])
            jtype = str(job.get("job_type") or "")
            pid = str(job.get("comfy_prompt_id") or "").strip()
            meta = db.parse_json_col(job.get("recovery_meta_json"), {})
            kind = str(meta.get("kind") or "") if isinstance(meta, dict) else ""

            if pid and kind in ("keyframe", "video") and meta.get("comfy_url"):
                comfy_url = str(meta["comfy_url"])
                client = ComfyClient(comfy_url)
                state, entry = await client.inspect_prompt_state(pid)

                if state in ("completed", "running", "queued"):
                    self._current_job_id = jid
                    self._current_cancel_async = asyncio.Event()
                    self._current_cancel_thread = threading.Event()
                    self._current_comfy_url = comfy_url

                    async def _on_prog(val: int, mx: int, label: str, _jid: str = jid) -> None:
                        self._mark_job(_jid, progress_current=val, progress_total=mx, stage_label=label)
                        await self._broadcast_job(_jid)

                    try:
                        if state != "completed" or entry is None:
                            self._mark_job(jid, stage_label=f"Reattached to ComfyUI render ({state})...")
                            await self._broadcast_job(jid)
                            entry = await client.attach_and_wait(
                                pid,
                                on_progress=_on_prog,
                                cancel_event=self._current_cancel_async,
                                handoff_event=self._handoff_event,
                            )
                        else:
                            self._mark_job(jid, stage_label="Harvesting completed ComfyUI output after deploy...")
                            await self._broadcast_job(jid)

                        if kind == "keyframe":
                            await self._finalize_recovered_keyframe(job, client, entry, meta)
                        else:
                            await self._finalize_recovered_video(job, client, entry, meta)
                        self._mark_job(jid, status="completed", stage_label="Completed", clear_recovery_meta=True, finished=True)
                        await self._broadcast_job(jid)
                    except ComfyHandoffError:
                        self._mark_job(jid, stage_label="Handing off active ComfyUI render to new worker...")
                        await self._broadcast_job(jid)
                        return True
                    except (ComfyInterruptedError, InterruptedError):
                        self._mark_job(jid, status="canceled", stage_label="Stopped by user", clear_recovery_meta=True, finished=True)
                        await self._broadcast_job(jid)
                    except Exception as exc:
                        self._mark_job(
                            jid,
                            status="failed",
                            stage_label="Failed (recovery)",
                            error_message=str(exc) or exc.__class__.__name__,
                            clear_recovery_meta=True,
                            finished=True,
                        )
                        await self._broadcast_job(jid)
                    finally:
                        self._current_job_id = None
                        self._current_cancel_async = None
                        self._current_cancel_thread = None
                        self._canceled_job_ids.discard(jid)
                    continue

                # Prompt is missing, errored, interrupted, or ComfyUI unreachable
                err_detail = (
                    (entry or {}).get("error")
                    if isinstance(entry, dict) and entry.get("error")
                    else f"ComfyUI prompt {pid} {state} during worker failover"
                )
                status_final = "canceled" if state == "interrupted" else "failed"
                self._mark_job(
                    jid,
                    status=status_final,
                    stage_label="Stopped by user" if status_final == "canceled" else "Interrupted (worker failover)",
                    error_message=None if status_final == "canceled" else err_detail,
                    clear_recovery_meta=True,
                    finished=True,
                )
                await self._broadcast_job(jid)
                continue

            if jtype in ("analyze", "locate_boxes"):
                with db.db_conn() as conn:
                    conn.execute(
                        "UPDATE jobs SET status = 'queued', stage_label = 'Re-queued after worker restart', "
                        "started_at = NULL, recovery_meta_json = NULL WHERE id = ? AND status = 'running'",
                        (jid,),
                    )
                await self._broadcast_job(jid)
                continue

            self._mark_job(
                jid,
                status="failed",
                stage_label="Interrupted (worker failover)",
                error_message="Previous GPU leader pod terminated unexpectedly during execution",
                clear_recovery_meta=True,
                finished=True,
            )
            await self._broadcast_job(jid)
        return False

    async def _finalize_recovered_keyframe(
        self, job: Dict[str, Any], client: ComfyClient, entry: Dict[str, Any], meta: Dict[str, Any]
    ) -> str:
        project_id = str(job["project_id"])
        chunk_id = str(job["chunk_id"])
        with db.db_conn() as conn:
            chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
        if not chunk:
            raise RuntimeError(f"Chunk {chunk_id} missing during keyframe recovery")
        cidx = int(chunk["chunk_index"])
        save_node_id = str(meta.get("save_node_id") or "17")
        imgs = ((entry.get("outputs") or {}).get(save_node_id) or {}).get("images") or []
        if not imgs:
            raise RuntimeError(f"ComfyUI produced no image output in node {save_node_id}")
        dst_kf = Path(str(meta["dst_kf"]))
        src_kf = Path(str(meta["src_kf"]))
        await client.fetch_output_file_async(imgs[0], dst_kf)
        used_params = dict(meta.get("used_params") or {})
        if src_kf.is_file() and dst_kf.is_file():
            edge_align = await asyncio.to_thread(media.compute_edge_alignment_score, src_kf, dst_kf)
            used_params["edge_alignment"] = edge_align
            if meta.get("local_fallback"):
                used_params.update(local_fallback=True, alignment_warning=edge_align < 0.50)
            elif edge_align < 0.50 and (meta.get("has_target_redesign") or bool(used_params.get("ignore_source"))):
                used_params["redesign_alignment_bypass"] = True
            elif edge_align < 0.50:
                used_params["alignment_warning"] = True
        used_params["recovered_after_deploy"] = True
        saved_kft_id = self._save_keyframe_take(
            chunk_id=chunk_id,
            version=int(meta["next_version"]),
            model_id=str(meta.get("saved_model_id") or meta.get("model_id") or "flux2_dev"),
            file_path=dst_kf,
            prompt_used=str(meta.get("pos_prompt") or ""),
            neg_prompt_used=str(meta.get("base_neg") or ""),
            params=used_params,
            sheet_ids=list(meta.get("saved_sheet_ids") or []),
            source_type="comfyui",
        )
        try:
            from . import drift_evaluator
            if src_kf.is_file() and dst_kf.is_file():
                kf_metrics = await asyncio.to_thread(drift_evaluator.evaluate_keyframe_drift, src_kf, dst_kf, "anchor")
                with db.db_conn() as conn:
                    ca_r = conn.execute("SELECT scene_type FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone()
                    drift_evaluator.record_or_resolve_marker(
                        conn,
                        project_id=project_id,
                        chunk_id=chunk_id,
                        chunk_index=cidx,
                        start_sec=float(chunk.get("start_sec") or 0.0),
                        metrics=kf_metrics,
                        chunk_meta={"scene_type": ca_r["scene_type"] if ca_r else None},
                        keyframe_take_id=saved_kft_id,
                        seed=used_params.get("seed"),
                    )
        except Exception:
            pass
        await self.ws_hub.broadcast("chunk_updated", {"project_id": project_id, "chunk_id": chunk_id})
        return saved_kft_id

    async def _finalize_video_comfy_output(
        self,
        *,
        job: Dict[str, Any],
        proj: Dict[str, Any],
        chunk: Dict[str, Any],
        client: ComfyClient,
        entry: Dict[str, Any],
        save_node_id: str,
        model_id: str,
        next_version: int,
        tag: str,
        kf_take_id: Optional[str],
        pos_prompt: str,
        neg_prompt: str,
        used_params: Dict[str, Any],
        reverse_pass: bool,
        orig_n: int,
        width: int,
        height: int,
        eff_fps: float,
        auto_color_match: bool,
        look_ref_path: Optional[Path],
        vid_params: Dict[str, Any],
        vid_scene_type: str,
        src_clip: Path,
        staged: List[Path],
        on_prog=None,
        on_pid=None,
        seed: int = 0,
        pre_stitched_mp4: Optional[Path] = None,
    ) -> str:
        project_id = str(job["project_id"])
        chunk_id = str(chunk["id"])
        cidx = int(chunk["chunk_index"])
        work_dir = Path(proj["work_dir"])
        control_cache_dir = work_dir / "control_cache"
        control_cache_dir.mkdir(parents=True, exist_ok=True)

        if pre_stitched_mp4 is not None:
            comfy_vid = pre_stitched_mp4
        else:
            outputs = entry.get("outputs") or {}
            node_out = outputs.get(save_node_id) or {}
            saved_list = node_out.get("images") or node_out.get("videos") or []
            if not saved_list:
                raise RuntimeError(f"ComfyUI SaveVideo returned no output in node {save_node_id}: {node_out}")
            raw_dl_vid = work_dir / "rendered_clips" / f"chunk_{cidx:04d}" / f"raw_comfy_{next_version:03d}.tmp.mp4"
            comfy_vid = (
                await client.fetch_output_file_async(saved_list[0], raw_dl_vid)
                if client.is_remote()
                else client.resolve_output_file(saved_list[0])
            )
            if client.is_remote() and raw_dl_vid.is_file():
                staged.append(raw_dl_vid)

        if model_id == "minimax_h3" and bool(used_params.get("lms_repair_pass")) and on_prog is not None and on_pid is not None:
            self._mark_job(job["id"], stage_label="MiniMax H3 Pass 2: LMS v1.0 Repair cleanup...")
            await self._broadcast_job(job["id"])
            lms_in_rel = client.stage_input_file(comfy_vid, f"videepo_stage/{tag}_h3_lms_in.mp4")
            if not client.is_remote():
                staged.append(client.input_dir / lms_in_rel)
            h3_dims_parts = str(used_params.get("h3_dims", "896x672")).split("x")
            lms_graph = workflows.build_minimax_h3_lms_repair_workflow(
                src_video_rel=lms_in_rel,
                output_prefix=f"videepo_stage/{tag}_h3_lms",
                width=int(h3_dims_parts[0]),
                height=int(h3_dims_parts[1]),
                h3_length=int(used_params.get("h3_length", media.next_h3_17n_plus_5(orig_n))),
                seed=seed,
            )
            lms_entry = await self._queue_and_wait_with_oom_retry(
                client, lms_graph, model_id, job["id"], on_progress=on_prog, on_prompt_id=on_pid
            )
            lms_out = (lms_entry.get("outputs") or {}).get("30") or {}
            lms_list = lms_out.get("images") or lms_out.get("videos") or []
            if lms_list:
                lms_dl_vid = work_dir / "rendered_clips" / f"chunk_{cidx:04d}" / f"raw_comfy_lms_{next_version:03d}.tmp.mp4"
                comfy_vid = (
                    await client.fetch_output_file_async(lms_list[0], lms_dl_vid)
                    if client.is_remote()
                    else client.resolve_output_file(lms_list[0])
                )
                if client.is_remote() and lms_dl_vid.is_file():
                    staged.append(lms_dl_vid)

        if reverse_pass:
            rev_out = control_cache_dir / f'{tag}_restored.mp4'
            staged.append(rev_out)
            await asyncio.to_thread(media.write_frame_grid, comfy_vid, rev_out, orig_n, eff_fps, reverse=True)
            comfy_vid = rev_out

        self._mark_job(job["id"], stage_label="Trimming & muxing original audio...")
        await self._broadcast_job(job["id"])

        out_dir = work_dir / "rendered_clips" / f"chunk_{cidx:04d}_{chunk_id[-6:]}"
        out_dir.mkdir(parents=True, exist_ok=True)
        dst_mp4 = out_dir / f"take_{next_version:03d}.mp4"
        source_ep = Path(proj["source_video_path"]) if proj.get("source_video_path") else None

        color_ref_path = (
            look_ref_path
            if (look_ref_path and (int(chunk.get("color_match_enabled") or 0) == 1 or auto_color_match))
            else None
        )
        cm_strength = 0.45 if int(chunk.get("color_match_enabled") or 0) == 1 else 0.32
        cm_method = str(
            chunk.get("color_match_method")
            or proj.get("color_match_method")
            or config.DEFAULT_COLOR_MATCH_METHOD
        )
        enable_deflicker = bool(vid_params.get("deflicker", True))
        enable_detail_restore = bool(vid_params.get("temporal_restore", False))
        polish_input_vid = comfy_vid
        deflickered_tmp: Optional[Path] = None
        bglock_tmp: Optional[Path] = None
        if (enable_deflicker or enable_detail_restore) and orig_n >= 4:
            try:
                self._mark_job(job["id"], stage_label="Applying optical-flow temporal deflicker...")
                await self._broadcast_job(job["id"])
                deflickered_tmp = out_dir / f"take_{next_version:03d}_deflicker.tmp.mp4"
                default_df = 0.22 if (used_params.get("audio_lip_sync") and vid_scene_type == "character_shot") else 0.55
                df_strength = float(vid_params.get("deflicker_strength", default_df))
                offloaded_df = False
                if gpu_agent_client.is_configured():
                    try:
                        offloaded_df = await asyncio.to_thread(
                            gpu_agent_client.offload_deflicker_sync,
                            comfy_vid,
                            deflickered_tmp,
                            eff_fps,
                            df_strength,
                            enable_detail_restore,
                        )
                    except Exception:
                        offloaded_df = False
                if not offloaded_df:
                    await asyncio.to_thread(
                        creator_quality.apply_optical_flow_deflicker_video,
                        comfy_vid,
                        deflickered_tmp,
                        eff_fps,
                        strength=df_strength,
                        restore_micro_detail=enable_detail_restore,
                    )
                if deflickered_tmp.is_file():
                    polish_input_vid = deflickered_tmp
                    used_params["deflicker"] = True
                    if enable_detail_restore:
                        used_params["temporal_restore"] = True
            except Exception:
                polish_input_vid = comfy_vid

        if bool(vid_params.get("static_bg_lock", False)) and orig_n >= 4:
            try:
                self._mark_job(job["id"], stage_label="Applying Static Background Plate Lock...")
                await self._broadcast_job(job["id"])
                bglock_tmp = out_dir / f"take_{next_version:03d}_bglock.tmp.mp4"
                offloaded_bg = False
                if gpu_agent_client.is_configured():
                    try:
                        offloaded_bg = await asyncio.to_thread(
                            gpu_agent_client.offload_static_bg_lock_sync,
                            polish_input_vid,
                            src_clip,
                            bglock_tmp,
                            eff_fps,
                        )
                    except Exception:
                        offloaded_bg = False
                if not offloaded_bg:
                    await asyncio.to_thread(
                        media.apply_static_bg_plate_lock,
                        polish_input_vid,
                        src_clip,
                        bglock_tmp,
                        eff_fps,
                    )
                if bglock_tmp.is_file():
                    polish_input_vid = bglock_tmp
                    used_params["static_bg_lock_applied"] = True
            except Exception:
                used_params["static_bg_lock_applied"] = False

        try:
            await asyncio.to_thread(
                media.finalize_rendered_chunk,
                polish_input_vid,
                source_ep,
                float(chunk["start_sec"]),
                float(chunk["duration_sec"]),
                orig_n,
                width,
                height,
                eff_fps,
                dst_mp4,
                16,
                color_ref_path,
                cm_strength,
                stabilize_exposure=bool(vid_params.get("stabilize_exposure", False)),
                color_match_method=cm_method,
                frame_indexed=model_id in ('minimax_h3', 'ltx23', 'wan22_vace'),
            )
        finally:
            if deflickered_tmp is not None:
                deflickered_tmp.unlink(missing_ok=True)
            if bglock_tmp is not None:
                bglock_tmp.unlink(missing_ok=True)

        take_id = db.new_id("vdt")
        from . import otio_ranges
        c_in_f, c_out_f = otio_ranges.get_chunk_frame_range(chunk)
        with db.db_conn() as conn:
            conn.execute("UPDATE video_takes SET is_active = 0 WHERE chunk_id = ?", (chunk_id,))
            try:
                characters_service.reconcile_chunk_sightings(conn, chunk_id, rendered=True)
            except Exception:
                pass
            conn.execute(
                """
                INSERT INTO video_takes (
                    id, chunk_id, version, model_id, file_path, keyframe_take_id,
                    prompt_used, neg_prompt_used, params_json, source_in_frame, source_out_frame,
                    is_favorite, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 1, ?)
                """,
                (
                    take_id,
                    chunk_id,
                    next_version,
                    model_id,
                    str(dst_mp4),
                    kf_take_id,
                    pos_prompt,
                    neg_prompt,
                    json.dumps(used_params),
                    c_in_f,
                    c_out_f,
                    db.utc_now(),
                ),
            )
            conn.execute("UPDATE chunks SET continuity_stale = 0 WHERE id = ?", (chunk_id,))
            conn.execute(
                """
                UPDATE chunks SET continuity_stale = 1
                WHERE project_id = ? AND scene_index = ? AND chunk_index > ? AND continuity_mode = 'chain'
                """,
                (project_id, chunk["scene_index"], cidx),
            )

        try:
            from . import drift_evaluator, scenery_matcher
            src_vid_p = Path(chunk["source_clip_av_path"]) if chunk.get("source_clip_av_path") else None
            if src_vid_p and src_vid_p.is_file() and dst_mp4.is_file():
                clip_metrics = await asyncio.to_thread(
                    drift_evaluator.evaluate_video_clip_drift, src_vid_p, dst_mp4, "clip", 14
                )
                with db.db_conn() as conn:
                    ca_r = conn.execute("SELECT scene_type FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone()
                    drift_evaluator.record_or_resolve_marker(
                        conn,
                        project_id=project_id,
                        chunk_id=chunk_id,
                        chunk_index=cidx,
                        start_sec=float(chunk.get("start_sec") or 0.0),
                        metrics=clip_metrics,
                        chunk_meta={"scene_type": ca_r["scene_type"] if ca_r else None},
                        video_take_id=take_id,
                        seed=used_params.get("seed"),
                    )
                    if clip_metrics.get("passed", True):
                        await asyncio.to_thread(
                            scenery_matcher.index_rendered_chunk_scenery,
                            conn,
                            project_id=project_id,
                            chunk_id=chunk_id,
                            chunk_index=cidx,
                            video_take_id=take_id,
                            source_clip_path=src_vid_p,
                        )
        except Exception:
            pass

        await self.ws_hub.broadcast("chunk_updated", {"project_id": project_id, "chunk_id": chunk_id})
        return take_id

    async def _finalize_recovered_video(
        self, job: Dict[str, Any], client: ComfyClient, entry: Dict[str, Any], meta: Dict[str, Any]
    ) -> str:
        project_id = str(job["project_id"])
        chunk_id = str(job["chunk_id"])
        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
        if not proj or not chunk:
            raise RuntimeError(f"Project/chunk missing during video recovery ({project_id}/{chunk_id})")
        used_params = dict(meta.get("used_params") or {})
        used_params["recovered_after_deploy"] = True
        staged: List[Path] = []
        try:
            return await self._finalize_video_comfy_output(
                job=job,
                proj=proj,
                chunk=chunk,
                client=client,
                entry=entry,
                save_node_id=str(meta.get("save_node_id") or "42"),
                model_id=str(meta.get("model_id") or "ltx23"),
                next_version=int(meta["next_version"]),
                tag=str(meta.get("tag") or f"{project_id}_{int(chunk['chunk_index']):04d}_{job['id']}"),
                kf_take_id=meta.get("kf_take_id"),
                pos_prompt=str(meta.get("pos_prompt") or ""),
                neg_prompt=str(meta.get("neg_prompt") or ""),
                used_params=used_params,
                reverse_pass=bool(meta.get("reverse_pass", False)),
                orig_n=int(meta.get("orig_n") or chunk.get("original_frame_count") or 1),
                width=int(meta.get("width") or proj.get("width") or 960),
                height=int(meta.get("height") or proj.get("height") or 720),
                eff_fps=float(meta.get("eff_fps") or proj.get("effective_fps") or 16.0),
                auto_color_match=bool(meta.get("auto_color_match", False)),
                look_ref_path=Path(str(meta["look_ref_path"])) if meta.get("look_ref_path") else None,
                vid_params=dict(meta.get("vid_params") or {}),
                vid_scene_type=str(meta.get("vid_scene_type") or ""),
                src_clip=Path(str(meta.get("src_clip") or chunk.get("source_clip_av_path") or "")),
                staged=staged,
                seed=int(used_params.get("seed") or 0),
            )
        finally:
            for sp in staged:
                sp.unlink(missing_ok=True)

    async def _worker_loop(self) -> None:
        while not self._draining:
            has_lock = await asyncio.to_thread(db.try_acquire_gpu_leader_lock)
            if not has_lock:
                self._is_leader = False
                if self._wakeup is not None:
                    self._wakeup.clear()
                    try:
                        await asyncio.wait_for(self._wakeup.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        pass
                else:
                    await asyncio.sleep(2.0)
                continue

            if not self._is_leader:
                self._is_leader = True
                handed_off = await self._recover_running_jobs_on_leader_takeover()
                if handed_off or self._draining:
                    break

            # Drain any in-memory queue tokens cleanly without blocking solely on local pod memory
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                except Exception:
                    break

            picked_pair = await asyncio.to_thread(self._select_next_queued_job_sync)
            if not picked_pair:
                if self._draining:
                    break
                if self._wakeup is not None:
                    self._wakeup.clear()
                    # Re-check once after clearing to avoid missed wakeup race
                    picked_pair = await asyncio.to_thread(self._select_next_queued_job_sync)
                    if not picked_pair:
                        try:
                            await asyncio.wait_for(self._wakeup.wait(), timeout=2.0)
                        except asyncio.TimeoutError:
                            pass
                        continue
                else:
                    await asyncio.sleep(1.5)
                    continue

            if self._draining:
                break

            job_id, owner_uid = picked_pair
            self._last_owner_user_id = owner_uid
            try:
                if job_id in self._canceled_job_ids:
                    self._canceled_job_ids.discard(job_id)
                    self._mark_job(job_id, status="canceled", stage_label="Stopped by user", finished=True)
                    await self._broadcast_job(job_id)
                    continue

                with db.db_conn() as conn:
                    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if not row or row["status"] != "queued":
                    continue

                job = dict(row)
                payload_meta = db.parse_json_col(job.get("payload_json"), {})
                dep_id = payload_meta.get("depends_on_job_id")
                if dep_id:
                    with db.db_conn() as conn:
                        dep = conn.execute("SELECT status FROM jobs WHERE id = ?", (dep_id,)).fetchone()
                    if dep and dep["status"] != "completed":
                        self._mark_job(
                            job_id,
                            status="canceled",
                            stage_label="Skipped (preceding keyframe job did not complete)",
                            finished=True,
                        )
                        await self._broadcast_job(job_id)
                        continue

                self._current_job_id = job_id
                self._current_cancel_async = asyncio.Event()
                self._current_cancel_thread = threading.Event()

                self._mark_job(job_id, status="running", started=True)
                await self._broadcast_job(job_id)

                jtype = job["job_type"]
                try:
                    if jtype == "split":
                        await self._run_split_job(job)
                    elif jtype == "transcribe":
                        await self._run_transcribe_job(job)
                    elif jtype == "analyze":
                        wave_jobs = await self._claim_concurrent_analyze_wave(job)
                        if len(wave_jobs) > 1:
                            await self._run_analyze_wave(wave_jobs)
                            continue
                        await self._run_analyze_job(job)
                    elif jtype == "locate_boxes":
                        await self._run_locate_boxes_job(job)
                    elif jtype == "scout_shots":
                        await self._run_scout_shots_job(job)
                    elif jtype == "keyframe":
                        await self._run_keyframe_job(job)
                    elif jtype == "video":
                        await self._run_video_job(job)
                    elif jtype == "sheet_studio":
                        await self._run_sheet_studio_job(job)
                    elif jtype == "sheet_autopilot":
                        await self._run_sheet_autopilot_job(job)
                    elif jtype == "train_lora":
                        await self._run_train_lora_job(job)
                    elif jtype == "astra":
                        await self._run_astra_job(job)
                    elif jtype == "dojo":
                        await self._run_dojo_job(job)
                    elif jtype == "autopilot":
                        await self._run_autopilot_job(job)
                    elif jtype == "vfx_restyle":
                        await self._run_vfx_restyle_job(job)
                    elif jtype == "local_vfx":
                        await self._run_local_vfx_job(job)
                    elif jtype == "style_shift_layer":
                        await self._run_style_shift_layer_job(job)
                    elif jtype == "merge":
                        await self._run_merge_job(job)
                    elif jtype == "upscale":
                        await self._run_upscale_job(job)
                    else:
                        raise ValueError(f"Unknown job_type: {jtype}")

                    if jtype in ("scout_shots", "local_vfx", "vfx_restyle", "style_shift_layer"):
                        self._mark_job(job_id, status="completed", clear_recovery_meta=True, finished=True)
                    else:
                        self._mark_job(job_id, status="completed", stage_label="Completed", clear_recovery_meta=True, finished=True)
                    await self._broadcast_job(job_id)
                except ComfyHandoffError:
                    self._mark_job(job_id, stage_label="Handing off active ComfyUI render to new worker...")
                    await self._broadcast_job(job_id)
                    break
                except (ComfyInterruptedError, InterruptedError):
                    self._mark_job(job_id, status="canceled", stage_label="Stopped by user", clear_recovery_meta=True, finished=True)
                    await self._broadcast_job(job_id)
                except Exception as exc:
                    self._mark_job(
                        job_id,
                        status="failed",
                        stage_label=f"Image: {exc.kind}" if isinstance(exc, ImageEditError) else "Failed",
                        error_message=str(exc) or exc.__class__.__name__,
                        clear_recovery_meta=True,
                        finished=True,
                    )
                    await self._broadcast_job(job_id)
                finally:
                    if jtype in ("analyze", "locate_boxes") and self._active_vision_client is not None:
                        with db.db_conn() as conn:
                            rem = conn.execute(
                                "SELECT COUNT(*) AS n FROM jobs WHERE job_type IN ('analyze', 'locate_boxes') AND status = 'queued'"
                            ).fetchone()
                        if not rem or int(rem["n"]) == 0:
                            total_vram = self._gpu_vram_total_gb or 0.0
                            if total_vram < 80.0:
                                await self._active_vision_client.unload_vram()
                                self._active_vision_client = None
                                self._comfy_freed_for_vision = False
                    self._current_job_id = None
                    self._current_cancel_async = None
                    self._current_cancel_thread = None
                    self._canceled_job_ids.discard(job_id)
            finally:
                self.notify_wakeup()

    WARM_RESIDENCY_PAIR = {"flux2_dev", "ltx23"}

    async def _detect_gpu_vram_gb(self, client: ComfyClient) -> float:
        if self._gpu_vram_total_gb is not None:
            return self._gpu_vram_total_gb
        try:
            stats = await client.check_health()
            devs = stats.get("devices") or []
            if devs:
                gb = float(devs[0].get("vram_total", 0)) / float(1024**3)
                if gb > 0:
                    self._gpu_vram_total_gb = gb
                    return gb
        except Exception:
            pass
        return 0.0

    def get_vram_status(self) -> Dict[str, Any]:
        return {
            "warm_models": sorted(self._warm_models),
            "last_loaded_model": self._last_loaded_model,
            "gpu_vram_total_gb": round(self._gpu_vram_total_gb, 1) if self._gpu_vram_total_gb else None,
            "flux_ltx_both_warm": self.WARM_RESIDENCY_PAIR.issubset(self._warm_models),
        }

    async def _detect_gpu_vram_free_gb(self, client: ComfyClient) -> float:
        try:
            stats = await client.check_health()
            devs = stats.get("devices") or []
            if devs:
                gb = float(devs[0].get("vram_free", 0)) / float(1024**3)
                if gb > 0:
                    return gb
        except Exception:
            pass
        return 0.0

    async def _prepare_control_video_smart(
        self,
        client: ComfyClient,
        job_id: str,
        pad_clip: Path,
        control_cache_dir: Path,
        chunk_index: int,
        control_mode: str,
        fps: float,
        canny_low: float,
        canny_high: float,
    ) -> Tuple[Path, bool, str]:
        """
        Prepare (or retrieve cached) V2V control video with VRAM-aware scheduling for
        GPU-backed Video Depth Anything (`vda_depth` / `vda_canny_depth`):
          - Cache HIT or non-VDA mode: 0 VRAM handoff
          - High-VRAM fast path (`vram_free_gb >= config.VDA_MIN_FREE_VRAM_GB`, e.g. 96 GB GPU):
            keeps ComfyUI models warm and retries once with `/free` only on CUDA OOM
          - Low free VRAM path: flushes ComfyUI + Vision VRAM cleanly before running the
            ephemeral Docker worker (which exits and returns 100% VRAM before model load)
        """
        mode = str(control_mode or "canny").strip().lower()
        cancel_ev = self._current_cancel_thread

        if not control_maps.is_vda_mode(mode):
            return await asyncio.to_thread(
                control_maps.prepare_control_video_with_meta,
                pad_clip,
                control_cache_dir,
                chunk_index,
                mode,
                fps,
                canny_low,
                canny_high,
                True,
                False,
                cancel_ev,
            )

        cached = control_maps.get_cached_control_video(
            pad_clip,
            control_cache_dir,
            chunk_index,
            mode,
            canny_low=canny_low,
            canny_high=canny_high,
        )
        if cached is not None:
            return cached, True, mode

        caps = control_maps.get_vda_capabilities()
        if not caps.get("available"):
            # Worker unavailable — skip VRAM flush and let fallback handle DAV2 ONNX / Canny
            return await asyncio.to_thread(
                control_maps.prepare_control_video_with_meta,
                pad_clip,
                control_cache_dir,
                chunk_index,
                mode,
                fps,
                canny_low,
                canny_high,
                True,
                False,
                cancel_ev,
            )

        free_gb = await self._detect_gpu_vram_free_gb(client)
        if free_gb >= float(config.VDA_MIN_FREE_VRAM_GB):
            self._mark_job(job_id, stage_label=f"Computing {mode} (GPU worker, keeping ComfyUI warm)...")
            await self._broadcast_job(job_id)
            try:
                return await asyncio.to_thread(
                    control_maps.prepare_control_video_with_meta,
                    pad_clip,
                    control_cache_dir,
                    chunk_index,
                    mode,
                    fps,
                    canny_low,
                    canny_high,
                    True,
                    True,
                    cancel_ev,
                )
            except control_maps.VdaCudaOomError:
                self._mark_job(job_id, stage_label="VDA hit CUDA OOM — freeing ComfyUI VRAM & retrying...")
                await self._broadcast_job(job_id)
                if self._active_vision_client is not None:
                    await self._active_vision_client.unload_vram()
                    self._active_vision_client = None
                await client.free_vram()
                self._warm_models.clear()
                self._last_loaded_model = None
                return await asyncio.to_thread(
                    control_maps.prepare_control_video_with_meta,
                    pad_clip,
                    control_cache_dir,
                    chunk_index,
                    mode,
                    fps,
                    canny_low,
                    canny_high,
                    True,
                    False,
                    cancel_ev,
                )

        # Low free VRAM: flush ComfyUI / Vision before starting the ephemeral VDA container
        self._mark_job(job_id, stage_label=f"Freeing GPU VRAM for {mode} (Video Depth Anything)...")
        await self._broadcast_job(job_id)
        if self._active_vision_client is not None:
            await self._active_vision_client.unload_vram()
            self._active_vision_client = None
        await client.free_vram()
        self._warm_models.clear()
        self._last_loaded_model = None
        return await asyncio.to_thread(
            control_maps.prepare_control_video_with_meta,
            pad_clip,
            control_cache_dir,
            chunk_index,
            mode,
            fps,
            canny_low,
            canny_high,
            True,
            False,
            cancel_ev,
        )

    async def flush_all_vram(self, comfy_url: Optional[str] = None) -> None:
        """Manually flush ComfyUI VRAM + park/sleep any resident vLLM vision model."""
        if self._active_vision_client is not None:
            await self._active_vision_client.unload_vram()
            self._active_vision_client = None
        self._comfy_freed_for_vision = False
        url = comfy_url or self._current_comfy_url or config.DEFAULT_COMFY_URL
        await ComfyClient(url).free_vram()
        self._warm_models.clear()
        self._last_loaded_model = None

    async def _ensure_model_loaded(
        self,
        client: ComfyClient,
        target_model: str,
        job_id: str,
        keep_flux_ltx_warm: bool = True,
    ) -> None:
        # On >=80 GB GPUs (RTX PRO 6000 96 GB), FLUX.2 (~27 GB) and vLLM NVFP4 (~31 GB) coexist
        # comfortably (~58 GB / 96 GB). Keep vLLM warm when switching to FLUX.2 if enough VRAM is free;
        # park vLLM whenever loading heavy video models (LTX-2.3 / Wan 2.2) or when free VRAM < 36 GB.
        if self._active_vision_client is not None:
            keep_vision_warm = False
            if target_model == "flux2_dev":
                total_gb = await self._detect_gpu_vram_gb(client)
                free_gb = await self._detect_gpu_vram_free_gb(client)
                if total_gb >= 80.0 and ("flux2_dev" in self._warm_models or free_gb >= 36.0):
                    keep_vision_warm = True
            elif target_model == "minimax_h3":
                # Verified on 96 GB Blackwell: H3 FP8 + NVFP4 Qwen3-VL (~45 GB) coexists with vLLM (~31 GB)
                total_gb = await self._detect_gpu_vram_gb(client)
                free_gb = await self._detect_gpu_vram_free_gb(client)
                if total_gb >= 80.0 and ("minimax_h3" in self._warm_models or free_gb >= 52.0):
                    keep_vision_warm = True
            if not keep_vision_warm:
                self._mark_job(job_id, stage_label="Parking vLLM Vision VRAM for ComfyUI...")
                await self._broadcast_job(job_id)
                await self._active_vision_client.unload_vram()
                self._active_vision_client = None
                self._comfy_freed_for_vision = False

        if self._last_loaded_model is not None and self._last_loaded_model != target_model:
            # Smart VRAM Residency on high-VRAM GPUs (>=80 GB, e.g. RTX PRO 6000 96 GB):
            # Keep FLUX.2 (33 GB) and LTX-2.3 (27 GB) warm together in ComfyUI's LRU cache (~64.5 GB)
            # instead of calling /free and forcing a 45-50 GB cold disk reload every switch.
            can_stay_warm = False
            vram_gb = await self._detect_gpu_vram_gb(client)
            if (
                keep_flux_ltx_warm
                and target_model in self.WARM_RESIDENCY_PAIR
                and self._warm_models.issubset(self.WARM_RESIDENCY_PAIR)
                and vram_gb >= 80.0
            ):
                can_stay_warm = True
            elif (
                vram_gb >= 90.0
                and target_model in {"flux2_dev", "minimax_h3"}
                and self._warm_models.issubset({"flux2_dev", "minimax_h3"})
            ):
                # On >=96 GB Blackwell GPUs, FLUX.2 (33 GB) + MiniMax H3 (45 GB) = 78 GB coexist
                # comfortably with 24 GB headroom, eliminating 3.5-minute cold disk reloads.
                can_stay_warm = True

            if can_stay_warm or os.environ.get("VIDEEPO_SKIP_COMFY_FREE", "").strip().lower() in ("1", "true", "yes"):
                self._mark_job(job_id, stage_label=f"Switching to {target_model} (shared ComfyUI LRU residency)...")
                await self._broadcast_job(job_id)
            else:
                self._mark_job(job_id, stage_label=f"Unloading {self._last_loaded_model} VRAM...")
                await self._broadcast_job(job_id)
                await client.free_vram()
                self._warm_models.clear()

        self._last_loaded_model = target_model
        self._warm_models.add(target_model)

    async def _queue_and_wait_with_oom_retry(
        self,
        client: ComfyClient,
        graph: Dict[str, Any],
        target_model: str,
        job_id: str,
        on_progress,
        on_prompt_id,
    ) -> Dict[str, Any]:
        """Run a ComfyUI graph with automatic 1-time /free + retry if warm-residency ever hits CUDA OOM."""
        try:
            return await client.queue_and_wait(
                graph,
                on_progress=on_progress,
                on_prompt_id=on_prompt_id,
                cancel_event=self._current_cancel_async,
                handoff_event=self._handoff_event,
            )
        except (ComfyHandoffError, ComfyInterruptedError):
            raise
        except Exception as exc:
            msg = str(exc).lower()
            is_oom = "out of memory" in msg or "cuda oom" in msg or "allocation on device" in msg
            if is_oom and (len(self._warm_models) > 1 or self._active_vision_client is not None):
                self._mark_job(job_id, stage_label="CUDA OOM while warm-cached — flushing VRAM & retrying...")
                await self._broadcast_job(job_id)
                if self._active_vision_client is not None:
                    await self._active_vision_client.unload_vram()
                    self._active_vision_client = None
                    self._comfy_freed_for_vision = False
                await client.free_vram()
                self._warm_models = {target_model}
                return await client.queue_and_wait(
                    graph,
                    on_progress=on_progress,
                    on_prompt_id=on_prompt_id,
                    cancel_event=self._current_cancel_async,
                    handoff_event=self._handoff_event,
                )
            raise

    async def _prepare_gpu_for_vision(self, comfy_url: str, vclient: VisionClient, job_id: str) -> None:
        lock = self._vision_prep_lock
        if lock is None:
            lock = asyncio.Lock()
            self._vision_prep_lock = lock
        async with lock:
            cclient = ComfyClient(comfy_url)
            await self._detect_gpu_vram_gb(cclient)
            vhealth = await vclient.check_health()
            is_online = bool(vhealth.get("online"))
            already_awake = bool(is_online and not vhealth.get("sleeping"))

            if not already_awake and not self._comfy_freed_for_vision:
                free_gb = await self._detect_gpu_vram_free_gb(cclient)
                # Cold-starting vLLM NVFP4 (--gpu-memory-utilization 0.32 on 96 GB) requires high
                # free VRAM (~68 GB) during initial KV-cache profiling; warm sleep-wake only needs >=36 GB.
                min_free_gb = 36.0 if is_online else 68.0
                if free_gb <= 0.0 or free_gb < min_free_gb:
                    self._mark_job(job_id, stage_label="Freeing ComfyUI VRAM for Vision analysis...")
                    await self._broadcast_job(job_id)
                    try:
                        await cclient.free_vram()
                    except Exception:
                        pass
                    self._last_loaded_model = None
                    self._warm_models.clear()
                    self._comfy_freed_for_vision = True

            self._active_vision_client = vclient
            if not already_awake:
                self._mark_job(job_id, stage_label=f"Waking vLLM Vision ({vclient.model})...")
                await self._broadcast_job(job_id)
                ok_awake = await vclient.ensure_awake()
                if not ok_awake:
                    raise RuntimeError(
                        f"Vision service ({vclient.base_url}) failed to start or wake up. "
                        f"Check 'docker logs {config.VLLM_VISION_CONTAINER}' — if ComfyUI's cudaMallocAsync "
                        f"allocator is still holding VRAM, restart videepo-comfy-manual or free GPU memory and retry."
                    )

    async def _claim_concurrent_analyze_wave(self, lead_job: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Scene-aware concurrent batching for OpenAI/vLLM vision endpoints:
        Coalesces up to DEFAULT_VISION_CONCURRENCY queued analyze jobs from DISTINCT `scene_index`es
        so continuous batching saturates Blackwell NVFP4 without breaking same-scene `prev_hint` continuity.
        """
        max_conc = max(1, int(config.DEFAULT_VISION_CONCURRENCY))
        if max_conc <= 1:
            return [lead_job]

        project_id = lead_job["project_id"]
        payload = db.parse_json_col(lead_job.get("payload_json"), {})
        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT vision_url, vision_model FROM projects WHERE id = ?", (project_id,)).fetchone())
            lead_ch = conn.execute("SELECT scene_index FROM chunks WHERE id = ?", (lead_job.get("chunk_id"),)).fetchone()
        if not proj:
            return [lead_job]

        vurl = proj.get("vision_url") or config.DEFAULT_VISION_URL
        vmodel = payload.get("vision_model") or proj.get("vision_model") or config.DEFAULT_VISION_MODEL
        vclient = VisionClient(vurl, vmodel)
        h = await vclient.check_health()
        if h.get("provider") not in ("vllm", "openai_compat"):
            return [lead_job]

        seen_scenes: Set[int] = set()
        if lead_ch and lead_ch["scene_index"] is not None:
            seen_scenes.add(int(lead_ch["scene_index"]))

        wave: List[Dict[str, Any]] = [lead_job]
        with db.db_conn() as conn:
            cand_rows = conn.execute(
                """
                SELECT j.*, c.scene_index AS chunk_scene_index
                FROM jobs j
                LEFT JOIN chunks c ON c.id = j.chunk_id
                WHERE j.project_id = ? AND j.job_type = 'analyze' AND j.status = 'queued' AND j.id != ?
                ORDER BY j.created_at ASC, j.chunk_index ASC
                LIMIT 24
                """,
                (project_id, lead_job["id"]),
            ).fetchall()
            for r in cand_rows:
                if len(wave) >= max_conc:
                    break
                jid = str(r["id"])
                if jid in self._canceled_job_ids:
                    continue
                sidx = int(r["chunk_scene_index"]) if r["chunk_scene_index"] is not None else -1
                if sidx >= 0 and sidx in seen_scenes:
                    # Preserve strict chronological order within the same continuous scene for prev_hint continuity
                    continue
                if sidx >= 0:
                    seen_scenes.add(sidx)
                conn.execute(
                    "UPDATE jobs SET status = 'running', started_at = ? WHERE id = ? AND status = 'queued'",
                    (db.utc_now(), jid),
                )
                d = dict(r)
                d["status"] = "running"
                wave.append(d)
        return wave

    async def _run_analyze_wave(self, wave_jobs: List[Dict[str, Any]]) -> None:
        """Execute a scene-disjoint wave of analyze jobs concurrently on vLLM with clean per-job status & cancel handling."""
        lead_id = wave_jobs[0]["id"]
        self._active_wave_job_ids = {j["id"] for j in wave_jobs}

        for j in wave_jobs[1:]:
            await self._broadcast_job(j["id"])

        async def _run_one(j: Dict[str, Any]) -> None:
            jid = j["id"]
            try:
                if jid in self._canceled_job_ids or (self._current_cancel_async and self._current_cancel_async.is_set()):
                    raise InterruptedError("Analysis canceled")
                await self._run_analyze_job(j)
                self._mark_job(jid, status="completed", stage_label="Completed", finished=True)
                await self._broadcast_job(jid)
            except (ComfyInterruptedError, InterruptedError):
                self._mark_job(jid, status="canceled", stage_label="Stopped by user", finished=True)
                await self._broadcast_job(jid)
            except Exception as exc:
                self._mark_job(jid, status="failed", stage_label="Failed", error_message=str(exc) or exc.__class__.__name__, finished=True)
                await self._broadcast_job(jid)
            finally:
                self._canceled_job_ids.discard(jid)

        try:
            await asyncio.gather(*(_run_one(j) for j in wave_jobs))
        finally:
            self._active_wave_job_ids.clear()
            # Ensure lead job state was finalized cleanly (already marked inside _run_one)
            if lead_id in self._canceled_job_ids:
                self._canceled_job_ids.discard(lead_id)

    async def _run_split_job(self, job: Dict[str, Any]) -> None:
        project_id = job["project_id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj or not proj.get("source_video_path"):
            raise RuntimeError("No source video attached to project")

        source_path = Path(proj["source_video_path"])
        work_dir = Path(proj["work_dir"])
        width = int(payload.get("width") or proj["width"])
        height = int(payload.get("height") or proj["height"])
        eff_fps = float(payload.get("effective_fps") or proj["effective_fps"])
        detector = str(payload.get("detector") or proj["detector"])
        threshold = float(payload.get("threshold") or proj["threshold"])
        min_scene_frames = int(payload.get("min_scene_frames") or proj["min_scene_frames"])
        raw_mcf = payload.get("max_chunk_frames")
        max_chunk_frames = int(raw_mcf) if raw_mcf is not None else int(proj["max_chunk_frames"])

        loop = asyncio.get_running_loop()
        cancel_thread = self._current_cancel_thread

        def progress_cb(cur: int, tot: int, label: str) -> None:
            self._mark_job(job["id"], progress_current=cur, progress_total=tot, stage_label=label)
            asyncio.run_coroutine_threadsafe(self._broadcast_job(job["id"]), loop)

        res = await asyncio.to_thread(
            media.split_source_video,
            source_path,
            work_dir,
            width,
            height,
            eff_fps,
            detector,
            threshold,
            min_scene_frames,
            max_chunk_frames,
            progress_cb,
            cancel_thread,
        )

        # Persist split chunks cleanly into SQLite
        with db.db_conn() as conn:
            conn.execute("DELETE FROM chunks WHERE project_id = ?", (project_id,))
            conn.execute(
                """
                UPDATE projects
                SET width = ?, height = ?, effective_fps = ?, detector = ?, threshold = ?,
                    min_scene_frames = ?, max_chunk_frames = ?, source_meta_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    res["width"],
                    res["height"],
                    res["effective_fps"],
                    detector,
                    threshold,
                    min_scene_frames,
                    max_chunk_frames,
                    json.dumps(res["source_meta"]),
                    db.utc_now(),
                    project_id,
                ),
            )
            cum_split_f = 0
            for item in res["chunks"]:
                item_n = max(1, int(item["original_frame_count"]))
                in_f = cum_split_f
                out_f = cum_split_f + item_n
                cum_split_f = out_f
                conn.execute(
                    """
                    INSERT INTO chunks (
                        id, project_id, chunk_index, scene_index, sub_chunk_index, sub_chunk_count,
                        start_sec, end_sec, duration_sec, original_frame_count, source_in_frame, source_out_frame,
                        wan_length, ltx_length, source_clip_av_path, source_clip_raw_path, source_keyframe_path,
                        keyframe_frame_offset, continuity_mode
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'chain')
                    """,
                    (
                        db.new_id("chk"),
                        project_id,
                        item["chunk_index"],
                        item["scene_index"],
                        item["sub_chunk_index"],
                        item["sub_chunk_count"],
                        item["start_sec"],
                        item["end_sec"],
                        item["duration_sec"],
                        item["original_frame_count"],
                        in_f,
                        out_f,
                        item["wan_length"],
                        item["ltx_length"],
                        item["source_clip_av_path"],
                        item["source_clip_raw_path"],
                        item["source_keyframe_path"],
                        item["keyframe_frame_offset"],
                    ),
                )

        # If a project transcript already exists, automatically align dialogue onto the new chunks (0 cost!)
        with db.db_conn() as conn:
            tr_row = conn.execute(
                "SELECT segments_json FROM project_transcripts WHERE project_id = ?",
                (project_id,),
            ).fetchone()
            if tr_row and tr_row["segments_json"]:
                segs = db.parse_json_col(tr_row["segments_json"], [])
                new_ch_rows = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT id, start_sec, end_sec, duration_sec FROM chunks WHERE project_id = ? ORDER BY chunk_index ASC",
                        (project_id,),
                    ).fetchall()
                ]
                aligned = transcriber.align_segments_to_chunks(segs, new_ch_rows)
                for cid, info_d in aligned.items():
                    conn.execute(
                        "UPDATE chunks SET dialogue_text = ?, dialogue_segments_json = ? WHERE id = ?",
                        (info_d["dialogue_text"], json.dumps(info_d["dialogue_segments"]), cid),
                    )

        # Videepo 2.0 Autonomous Intake Pass: infer Show/Season/Episode, detect End Credits passthrough, & splice Season Master Intro
        try:
            await episode_intake.run_episode_intake_pass(
                project_id,
                detect_credits=True,
                apply_master_intro=True,
                sync_series_cast=True,
                use_vision_ocr=False,
            )
        except Exception:
            pass

        await self.ws_hub.broadcast("project_updated", {"project_id": project_id, "reason": "split_completed"})

        # Optional Wave 1 auto-transcribe after Split (off by default unless opted in on project)
        if int(proj.get("auto_transcribe", 0)) == 1:
            with db.db_conn() as conn:
                has_tr = conn.execute(
                    "SELECT 1 FROM project_transcripts WHERE project_id = ?",
                    (project_id,),
                ).fetchone()
            if not has_tr:
                wmodel = proj.get("whisper_model") or config.DEFAULT_WHISPER_MODEL
                await self.enqueue_job(
                    project_id=project_id,
                    job_type="transcribe",
                    model_id=wmodel,
                    stage_label=f"Auto-transcribe audio ({wmodel})",
                    payload={"model_size": wmodel},
                )

        # Auto-queue Swimlane 3.5 scene & cast analysis if enabled on project and Vision service is online
        if int(proj.get("vision_auto_analyze", 1)) == 1:
            vurl = proj.get("vision_url") or config.DEFAULT_VISION_URL
            vmodel = proj.get("vision_model") or config.DEFAULT_VISION_MODEL
            vhealth = await VisionClient(vurl, vmodel).check_health()
            if vhealth.get("online"):
                with db.db_conn() as conn:
                    new_chunks = conn.execute(
                        "SELECT id, chunk_index FROM chunks WHERE project_id = ? AND COALESCE(processing_policy, 'render') = 'render' ORDER BY chunk_index ASC",
                        (project_id,),
                    ).fetchall()
                if new_chunks:
                    batch_id = db.new_id("batch")
                    for nc in new_chunks:
                        await self.enqueue_job(
                            project_id=project_id,
                            batch_id=batch_id,
                            job_type="analyze",
                            model_id=vmodel,
                            chunk_id=nc["id"],
                            chunk_index=nc["chunk_index"],
                            stage_label=f"Auto-analyze #{nc['chunk_index']:04d}",
                            payload={"vision_model": vmodel},
                        )

    async def _run_transcribe_job(self, job: Dict[str, Any]) -> None:
        project_id = job["project_id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj or not proj.get("source_video_path"):
            raise RuntimeError("No source video attached to project")

        source_path = Path(proj["source_video_path"])
        work_dir = Path(proj["work_dir"])
        model_size = str(payload.get("model_size") or proj.get("whisper_model") or config.DEFAULT_WHISPER_MODEL)
        language = payload.get("language")

        loop = asyncio.get_running_loop()
        cancel_thread = self._current_cancel_thread

        def progress_cb(cur: int, tot: int, label: str) -> None:
            self._mark_job(job["id"], progress_current=cur, progress_total=tot, stage_label=label)
            asyncio.run_coroutine_threadsafe(self._broadcast_job(job["id"]), loop)

        tr = await asyncio.to_thread(
            transcriber.transcribe_media_file,
            source_path,
            model_size,
            language,
            config.DEFAULT_WHISPER_DEVICE,
            config.DEFAULT_WHISPER_COMPUTE_TYPE,
            progress_cb,
            cancel_thread,
        )

        tr_dir = work_dir / "transcript"
        tr_dir.mkdir(parents=True, exist_ok=True)
        json_path = tr_dir / "episode_transcript.json"
        srt_path = tr_dir / "episode.srt"
        json_path.write_text(json.dumps(tr, indent=2), encoding="utf-8")
        srt_path.write_text(transcriber.segments_to_srt(tr["segments"]), encoding="utf-8")

        now = db.utc_now()
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO project_transcripts (
                    project_id, status, model_used, language, duration_sec, full_text,
                    segments_json, srt_path, json_path, created_at, updated_at
                ) VALUES (?, 'completed', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    status = 'completed',
                    model_used = excluded.model_used,
                    language = excluded.language,
                    duration_sec = excluded.duration_sec,
                    full_text = excluded.full_text,
                    segments_json = excluded.segments_json,
                    srt_path = excluded.srt_path,
                    json_path = excluded.json_path,
                    updated_at = excluded.updated_at
                """,
                (
                    project_id,
                    tr["model_used"],
                    tr["language"],
                    float(tr["duration_sec"]),
                    tr["full_text"],
                    json.dumps(tr["segments"]),
                    str(srt_path),
                    str(json_path),
                    now,
                    now,
                ),
            )
            ch_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT id, start_sec, end_sec, duration_sec FROM chunks WHERE project_id = ? ORDER BY chunk_index ASC",
                    (project_id,),
                ).fetchall()
            ]
            aligned = transcriber.align_segments_to_chunks(tr["segments"], ch_rows)
            for cid, info_d in aligned.items():
                conn.execute(
                    "UPDATE chunks SET dialogue_text = ?, dialogue_segments_json = ? WHERE id = ?",
                    (info_d["dialogue_text"], json.dumps(info_d["dialogue_segments"]), cid),
                )
            episode_intake.infer_episode_identity_sync(conn, project_id)
            episode_intake.detect_end_credits_chunks(conn, project_id, auto_apply=True)

        await self.ws_hub.broadcast(
            "project_updated",
            {"project_id": project_id, "reason": "transcript_completed", "segments": len(tr["segments"])},
        )

    async def _run_analyze_job(self, job: Dict[str, Any]) -> None:
        project_id = job["project_id"]
        chunk_id = job["chunk_id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        if not chunk_id:
            raise ValueError("Missing chunk_id for analyze job")

        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
            candidate_forms, active_cast_ids = characters_service.get_project_candidate_forms(conn, project_id)
            legacy_rows = conn.execute(
                "SELECT * FROM assets WHERE project_id = ? AND kind = 'character_sheet' ORDER BY name ASC",
                (project_id,),
            ).fetchall()
            legacy_sheets = [dict(r) for r in legacy_rows]
            existing_form_rows = conn.execute(
                "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                (chunk_id,),
            ).fetchall()
            existing_form_ids = [r["form_id"] for r in existing_form_rows]
            existing_sheet_rows = conn.execute(
                "SELECT asset_id FROM chunk_character_sheets WHERE chunk_id = ? ORDER BY slot ASC",
                (chunk_id,),
            ).fetchall()
            existing_sheet_ids = [r["asset_id"] for r in existing_sheet_rows]

            # Optional continuity hint from immediately preceding chunk in the same scene
            prev_hint: Optional[str] = None
            if chunk and int(chunk.get("chunk_index", 0)) > 0:
                prev_row = conn.execute(
                    """
                    SELECT ca.scene_type, ca.scene_description, ca.recommended_sheets_json
                    FROM chunks c
                    JOIN chunk_analyses ca ON ca.chunk_id = c.id
                    WHERE c.project_id = ? AND c.scene_index = ? AND c.chunk_index = ?
                    """,
                    (project_id, chunk["scene_index"], int(chunk["chunk_index"]) - 1),
                ).fetchone()
                if prev_row:
                    prev_sheets = [x.get("name") for x in db.parse_json_col(prev_row["recommended_sheets_json"], [])]
                    prev_hint = f"type={prev_row['scene_type']}, cast={prev_sheets}, desc={prev_row['scene_description']}"

        if not proj or not chunk:
            raise RuntimeError("Project or chunk not found")

        src_kf = Path(chunk["source_keyframe_path"]) if chunk.get("source_keyframe_path") else None
        if not src_kf or not src_kf.is_file():
            raise FileNotFoundError(f"Source keyframe missing for chunk #{chunk['chunk_index']:04d}")

        vurl = proj.get("vision_url") or config.DEFAULT_VISION_URL
        vmodel = payload.get("vision_model") or proj.get("vision_model") or config.DEFAULT_VISION_MODEL
        quality = payload.get("quality") or proj.get("vision_analysis_quality") or config.DEFAULT_VISION_QUALITY
        threshold = float(proj.get("vision_auto_apply_threshold", config.DEFAULT_VISION_AUTO_APPLY_THRESHOLD))
        comfy_url = proj.get("comfy_url") or config.DEFAULT_COMFY_URL

        vclient = VisionClient(vurl, vmodel)
        await self._prepare_gpu_for_vision(comfy_url, vclient, job["id"])

        if self._current_cancel_async and self._current_cancel_async.is_set():
            raise InterruptedError("Analysis canceled")

        vision_cache_dir = Path(proj["work_dir"]) / "vision_cache"

        # Stage 1 (Retrieve, <5ms, 0 VRAM):
        # Compute query embedding once (used for sightings & >8-cast ranking).
        # For episodes whose active cast fits in <=8 forms, keep a CANONICAL sorted order so the
        # contact sheet image + catalog text are byte-identical across chunks (unlocks vLLM --enable-prefix-caching!).
        query_emb = await asyncio.to_thread(embedder.compute_image_embedding, src_kf)
        if candidate_forms:
            active_forms = [f for f in candidate_forms if f["id"] in active_cast_ids]
            if 1 <= len(active_forms) <= 8:
                all_sheets = sorted(active_forms, key=lambda f: str(f["id"]))
            elif len(candidate_forms) <= 8:
                all_sheets = sorted(candidate_forms, key=lambda f: str(f["id"]))
            else:
                all_sheets = embedder.rank_candidate_forms(
                    query_emb,
                    candidate_forms,
                    active_cast_ids=active_cast_ids,
                    top_k=8,
                )
        else:
            all_sheets = legacy_sheets

        # Build or reuse high-quality labeled Top-K Character Reference Contact Sheet (prefers Source Bank!)
        contact_sheet = await asyncio.to_thread(
            vision.build_character_contact_sheet,
            all_sheets,
            vision_cache_dir,
        )

        # Build or reuse Temporal Motion Filmstrip from Swimlane 2 video chunk
        src_clip_str = chunk.get("source_clip_raw_path") or chunk.get("source_clip_av_path")
        filmstrip: Optional[Path] = None
        if src_clip_str and Path(src_clip_str).is_file():
            filmstrip = await asyncio.to_thread(
                vision.build_temporal_filmstrip,
                Path(src_clip_str),
                vision_cache_dir,
                int(chunk["chunk_index"]),
                float(chunk.get("duration_sec", 2.0)),
                quality,
            )

        self._mark_job(
            job["id"],
            progress_current=1,
            progress_total=2,
            stage_label=f"Analyzing frame + motion #{chunk['chunk_index']:04d} ({quality})...",
        )
        await self._broadcast_job(job["id"])

        result = await vclient.analyze_keyframe(
            keyframe_path=src_kf,
            sheets=all_sheets,
            contact_sheet_path=contact_sheet,
            filmstrip_path=filmstrip,
            prev_scene_hint=prev_hint,
            dialogue_hint=(chunk.get("dialogue_text") or "").strip() or None,
            quality=quality,
            keep_alive="3m",
        )

        if self._current_cancel_async and self._current_cancel_async.is_set():
            raise InterruptedError("Analysis canceled")

        # Auto-apply high-confidence character matches (>= threshold) to Swimlane 4
        recs = result["recommended_sheets"]
        final_form_ids = list(existing_form_ids)
        final_sheet_ids = list(existing_sheet_ids)
        sightings_to_insert: List[Dict[str, Any]] = []

        for rec in recs:
            rec["anchor_offset"] = int(chunk.get("keyframe_frame_offset") or 0)
            rid = rec["asset_id"]
            is_form = rid.startswith("frm_")
            if is_form:
                if rid in final_form_ids:
                    rec["status"] = "accepted"
                elif rec["confidence"] >= threshold and len(final_form_ids) < 3:
                    final_form_ids.append(rid)
                    rec["status"] = "auto_applied"
                elif rec["confidence"] >= threshold:
                    # Crowded group shot (>3 registered characters): recognized cleanly without
                    # overflowing into Triage, while keeping FLUX/LTX ref injection at top 3.
                    rec["status"] = "matched_secondary"
                else:
                    # Medium-confidence recommendation -> send to Google Photos-style Triage Inbox!
                    sightings_to_insert.append(
                        {
                            "predicted_form_id": rid,
                            "confidence": rec["confidence"],
                            "label": rec["name"],
                            "description": rec.get("reason") or result["scene_description"],
                            "bbox": rec.get("bbox_2d"),
                        }
                    )
            else:
                if rid in final_sheet_ids:
                    rec["status"] = "accepted"
                elif rec["confidence"] >= threshold and len(final_sheet_ids) < 2:
                    final_sheet_ids.append(rid)
                    rec["status"] = "auto_applied"

        # Record unregistered characters as unknown sightings for batch clustering & naming
        for unreg in result["unregistered_characters"]:
            sightings_to_insert.append(
                {
                    "predicted_form_id": None,
                    "confidence": 0.0,
                    "label": unreg.get("label") or "Unknown Character",
                    "description": unreg.get("description") or result["scene_description"],
                    "bbox": unreg.get("bbox_2d"),
                }
            )

        # Fast single-image 2D grounding refinement for triage sightings with missing,
        # small/wide-shot, or rough-estimated boxes (eliminates 3-image filmstrip drift).
        if sightings_to_insert and src_kf.is_file():
            refine_targets: List[Dict[str, Any]] = []
            for s_idx, si in enumerate(sightings_to_insert):
                if vision.needs_bbox_grounding_refinement(si.get("bbox")):
                    refine_targets.append(
                        {
                            "id": f"ref_{s_idx}",
                            "label": si.get("label") or "",
                            "description": si.get("description") or "",
                        }
                    )
            if refine_targets:
                try:
                    refined_map = await vclient.locate_sighting_boxes(src_kf, refine_targets, keep_alive=keep_alive)
                    for s_idx, si in enumerate(sightings_to_insert):
                        rbox = refined_map.get(f"ref_{s_idx}")
                        if rbox:
                            si["bbox"] = rbox
                except Exception:
                    pass

        now = db.utc_now()
        with db.db_conn() as conn:
            # Opportunistic upward-only Source Bank upgrade during Lane 2 / Autopilot:
            # fills missing angles or upgrades weaker non-primary auto-scouted crops on clean solo shots.
            if src_kf.is_file() and recs:
                try:
                    from . import source_cutout

                    sname_up = characters_service.get_project_series_name(conn, project_id)
                    all_frame_boxes = [r.get("bbox_2d") for r in recs if r.get("bbox_2d")] + [
                        u.get("bbox_2d") for u in result["unregistered_characters"] if u.get("bbox_2d")
                    ]
                    for rec in recs:
                        rid_up = rec.get("asset_id") or ""
                        if not rid_up.startswith("frm_") or float(rec.get("confidence") or 0.0) < 0.90:
                            continue
                        if not rec.get("bbox_2d"):
                            continue
                        source_cutout.maybe_upgrade_source_bank_from_detection(
                            conn,
                            series_name=sname_up,
                            form_id=rid_up,
                            chunk_id=chunk_id,
                            frame_path=src_kf,
                            bbox_2d=rec.get("bbox_2d"),
                            view_angle=str(rec.get("detected_angle") or "three_quarter"),
                            confidence=float(rec.get("confidence") or 0.0),
                            all_frame_bboxes=all_frame_boxes,
                            scene_description=result.get("scene_description") or "",
                            allow_download=False,
                        )
                except Exception:
                    pass

            conn.execute("DELETE FROM chunk_character_forms WHERE chunk_id = ?", (chunk_id,))
            for slot_idx, fid in enumerate(final_form_ids[:3], start=1):
                conn.execute(
                    "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, ?)",
                    (chunk_id, fid, slot_idx),
                )
            conn.execute("DELETE FROM chunk_character_sheets WHERE chunk_id = ?", (chunk_id,))
            # Legacy Sheet Isolation: when modern Character Bible forms are attached, drop stale
            # legacy character_sheet rows (keep only non-character style_ref assets).
            if final_form_ids and final_sheet_ids:
                ph = ",".join("?" for _ in final_sheet_ids)
                keep_rows = conn.execute(
                    f"SELECT id FROM assets WHERE id IN ({ph}) AND kind != 'character_sheet'",
                    tuple(final_sheet_ids),
                ).fetchall()
                keep_ids = {r["id"] for r in keep_rows}
                final_sheet_ids = [sid for sid in final_sheet_ids if sid in keep_ids]
            for slot_idx, sid in enumerate(final_sheet_ids[:2], start=1):
                conn.execute(
                    "INSERT INTO chunk_character_sheets (chunk_id, asset_id, slot) VALUES (?, ?, ?)",
                    (chunk_id, sid, slot_idx),
                )

            # Resolve unified target descriptions for grounded prompt synthesis
            accepted_sheet_objs, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(conn, chunk_id)

            rec_pos, rec_neg = vision.synthesize_grounded_prompts(
                scene_type=result["scene_type"],
                scene_description=result["scene_description"],
                lighting_and_setting=result["lighting_and_setting"],
                accepted_sheets=accepted_sheet_objs,
                default_style_prompt=proj.get("default_style_prompt") or config.DEFAULT_STYLE_PROMPT,
                default_style_neg=proj.get("default_style_neg") or config.DEFAULT_STYLE_NEG,
            )

            rec_vid_pos, rec_vid_neg, vid_advisory = vision.synthesize_grounded_video_prompts(
                scene_type=result["scene_type"],
                scene_description=result["scene_description"],
                lighting_and_setting=result["lighting_and_setting"],
                camera_motion=result["camera_motion"],
                motion_description=result["motion_description"],
                motion_intensity=result["motion_intensity"],
                mid_chunk_entrances=result["mid_chunk_entrances"],
                accepted_sheets=accepted_sheet_objs,
                default_video_prompt=proj.get("default_video_prompt") or config.DEFAULT_VIDEO_PROMPT,
                default_video_neg=proj.get("default_video_neg") or config.DEFAULT_VIDEO_NEG,
            )

            # Refresh unreviewed sightings for this chunk without losing already-triaged history
            conn.execute(
                "DELETE FROM character_sightings WHERE chunk_id = ? AND triage_status = 'unreviewed'",
                (chunk_id,),
            )
            triaged_existing = characters_service.load_triaged_chunk_sightings(conn, chunk_id)
            crops_dir = Path(proj["work_dir"]) / "sighting_crops"
            fallback_emb_json = json.dumps(query_emb) if query_emb else None
            for si in sightings_to_insert:
                bbox = vision.sanitize_bbox_2d(si.get("bbox"))
                if characters_service.is_sighting_covered_by_triaged(
                    si.get("predicted_form_id"),
                    si.get("label"),
                    bbox,
                    triaged_existing,
                ):
                    continue
                sgt_id = db.new_id("sgt")
                crop_file = src_kf
                sgt_emb_json = fallback_emb_json
                if bbox:
                    cropped = vision.crop_sighting_bbox(src_kf, bbox, crops_dir / f"{sgt_id}.png")
                    if cropped and cropped.is_file():
                        crop_file = cropped
                        c_emb = embedder.compute_image_embedding(crop_file)
                        if c_emb:
                            sgt_emb_json = json.dumps(c_emb)
                conn.execute(
                    """
                    INSERT INTO character_sightings (
                        id, project_id, chunk_id, chunk_index, crop_path, full_frame_path, bbox_json,
                        embedding_json, predicted_form_id, confidence, label, description, triage_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'unreviewed', ?)
                    """,
                    (
                        sgt_id,
                        project_id,
                        chunk_id,
                        int(chunk["chunk_index"]),
                        str(crop_file),
                        str(src_kf),
                        json.dumps(bbox) if bbox else None,
                        sgt_emb_json,
                        si["predicted_form_id"],
                        float(si["confidence"]),
                        si["label"],
                        si["description"],
                        now,
                    ),
                )
            characters_service.deduplicate_chunk_sightings(conn, chunk_id)
            self._dedupe_and_verify_frame_sightings_with_dinov2(conn, project_id, chunk_id)

            existing_an = conn.execute("SELECT id FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone()
            if existing_an:
                conn.execute(
                    """
                    UPDATE chunk_analyses
                    SET status = 'completed', scene_type = ?, scene_description = ?,
                        lighting_and_setting = ?, recommended_sheets_json = ?,
                        unregistered_characters_json = ?, recommended_prompt = ?,
                        recommended_neg_prompt = ?, camera_motion = ?, motion_description = ?,
                        motion_intensity = ?, mid_chunk_entrances_json = ?,
                        recommended_video_prompt = ?, recommended_video_neg_prompt = ?,
                        video_advisory = ?, model_used = ?, analyzed_at = ?
                    WHERE chunk_id = ?
                    """,
                    (
                        result["scene_type"],
                        result["scene_description"],
                        result["lighting_and_setting"],
                        json.dumps(recs),
                        json.dumps(result["unregistered_characters"]),
                        rec_pos,
                        rec_neg,
                        result["camera_motion"],
                        result["motion_description"],
                        result["motion_intensity"],
                        json.dumps(result["mid_chunk_entrances"]),
                        rec_vid_pos,
                        rec_vid_neg,
                        vid_advisory,
                        vmodel,
                        now,
                        chunk_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO chunk_analyses (
                        id, chunk_id, project_id, status, scene_type, scene_description,
                        lighting_and_setting, recommended_sheets_json, unregistered_characters_json,
                        recommended_prompt, recommended_neg_prompt, use_grounded_prompt,
                        camera_motion, motion_description, motion_intensity, mid_chunk_entrances_json,
                        recommended_video_prompt, recommended_video_neg_prompt, use_grounded_video_prompt,
                        video_advisory, model_used, analyzed_at
                    ) VALUES (?, ?, ?, 'completed', ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                    """,
                    (
                        db.new_id("anl"),
                        chunk_id,
                        project_id,
                        result["scene_type"],
                        result["scene_description"],
                        result["lighting_and_setting"],
                        json.dumps(recs),
                        json.dumps(result["unregistered_characters"]),
                        rec_pos,
                        rec_neg,
                        result["camera_motion"],
                        result["motion_description"],
                        result["motion_intensity"],
                        json.dumps(result["mid_chunk_entrances"]),
                        rec_vid_pos,
                        rec_vid_neg,
                        vid_advisory,
                        vmodel,
                        now,
                    ),
                )

        self._mark_job(job["id"], progress_current=2, progress_total=2, stage_label="Analysis complete")
        await self.ws_hub.broadcast("chunk_updated", {"project_id": project_id, "chunk_id": chunk_id})
        if sightings_to_insert:
            await self.ws_hub.broadcast("sightings_updated", {"project_id": project_id, "chunk_id": chunk_id})

    async def _run_scout_shots_job(self, job: Dict[str, Any]) -> None:
        """
        Milestone 2 Auto-Scout Source Shots job:
        Wakes local vLLM Vision (with Smart VRAM Residency), scans sharp/non-blackout episode frames,
        auto-fills high-confidence (>=0.85) missing Source Bank angle slots, routes uncertain/unknown
        candidates to Triage Inbox, and auto-stitches multi-angle Source Reference Sheets.
        """
        project_id = job["project_id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            if not proj:
                raise RuntimeError("Project not found")

        vurl = proj.get("vision_url") or config.DEFAULT_VISION_URL
        vmodel = proj.get("vision_model") or config.DEFAULT_VISION_MODEL
        comfy_url = proj.get("comfy_url") or config.DEFAULT_COMFY_URL
        vclient = VisionClient(vurl, vmodel)
        await self._prepare_gpu_for_vision(comfy_url, vclient, job["id"])

        async def _on_prog(cur: int, tot: int, lbl: str) -> None:
            self._mark_job(job["id"], progress_current=cur, progress_total=tot, stage_label=lbl)
            await self._broadcast_job(job["id"])

        summary = await source_scout.run_source_scout_for_project(
            project_id,
            form_ids=payload.get("form_ids") or None,
            chunk_ids=payload.get("chunk_ids") or None,
            include_series_pool=bool(payload.get("include_series_pool", True)),
            frames_per_chunk=int(payload.get("frames_per_chunk", 3)),
            auto_fill_threshold=float(payload.get("auto_fill_threshold", 0.85)),
            triage_min_threshold=float(payload.get("triage_min_threshold", 0.45)),
            max_chunks=int(payload.get("max_chunks", 120)),
            auto_stitch_source_sheets=bool(payload.get("auto_stitch_source_sheets", True)),
            progress_cb=_on_prog,
            cancel_check=lambda: bool(
                (self._current_cancel_async and self._current_cancel_async.is_set())
                or (job["id"] in self._canceled_job_ids)
            ),
        )

        final_lbl = (
            f"Scouted {summary['chunks_scanned']} chunks ({summary['frames_evaluated']} frames): "
            f"{summary['auto_filled']} source shots auto-filled, {summary['triaged']} sent to Triage"
            + (f", {len(summary['stitched_form_ids'])} source sheet(s) stitched" if summary["stitched_form_ids"] else "")
        )
        self._mark_job(
            job["id"],
            progress_current=max(1, summary["chunks_scanned"]),
            progress_total=max(1, summary["chunks_scanned"]),
            stage_label=final_lbl,
        )
        await self._broadcast_job(job["id"])
        await self.ws_hub.broadcast("characters_updated", {"project_id": project_id, "scout_summary": summary})
        if summary["triaged"] > 0:
            await self.ws_hub.broadcast("sightings_updated", {"project_id": project_id})

    def _dedupe_and_verify_frame_sightings_with_dinov2(
        self,
        conn: Any,
        project_id: str,
        chunk_id: str,
        iou_threshold: float = 0.72,
    ) -> int:
        """
        Phase A DINOv2 Crop-vs-Cast Verification Gate & Duplicate-Box Deduplication:
          - Inspects all unreviewed sightings in `chunk_id` with valid 2D boxes.
          - Whenever two sightings still overlap heavily (`IoU > iou_threshold`), scores
            each sighting's DINOv2 crop embedding against its claimed form's Source Bank
            embeddings (plus confidence), keeps the best-verified sighting, and removes
            the duplicate collided sighting so Triage never stacks two boxes on one subject.
        """
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, predicted_form_id, confidence, label, bbox_json, embedding_json, created_at
                FROM character_sightings
                WHERE project_id = ? AND chunk_id = ? AND triage_status = 'unreviewed'
                ORDER BY confidence DESC, created_at ASC
                """,
                (project_id, chunk_id),
            ).fetchall()
        ]
        if len(rows) < 2:
            return 0

        parsed_boxes: Dict[str, List[int]] = {}
        for r in rows:
            b = vision.sanitize_bbox_2d(db.parse_json_col(r.get("bbox_json"), None))
            if b:
                parsed_boxes[r["id"]] = b
        if len(parsed_boxes) < 2:
            return 0

        # Check if any pair actually collides before loading candidate embeddings
        has_collision = False
        boxed_rows = [r for r in rows if r["id"] in parsed_boxes]
        for i in range(len(boxed_rows)):
            for j in range(i + 1, len(boxed_rows)):
                if vision.bbox_iou(parsed_boxes[boxed_rows[i]["id"]], parsed_boxes[boxed_rows[j]["id"]]) > iou_threshold:
                    has_collision = True
                    break
            if has_collision:
                break
        if not has_collision:
            return 0

        try:
            candidates, _ = characters_service.get_project_candidate_forms(conn, project_id)
        except Exception:
            candidates = []

        def _sighting_match_score(s: Dict[str, Any]) -> float:
            base = float(s.get("confidence") or 0.0) * 0.45
            vec = db.parse_json_col(s.get("embedding_json"), None)
            if not isinstance(vec, list) or not vec or not candidates:
                return base
            pfid = s.get("predicted_form_id")
            lbl_low = (s.get("label") or "").lower()
            best_sim = 0.0
            for c in candidates:
                matched_form = (pfid and c.get("form_id") == pfid) or (
                    lbl_low and (
                        (c.get("character_name") or "").lower() in lbl_low
                        or (c.get("name") or "").lower() in lbl_low
                    )
                )
                if not matched_form:
                    continue
                for emb in (c.get("embeddings") or []):
                    if isinstance(emb, list) and len(emb) == len(vec):
                        best_sim = max(best_sim, float(embedder.cosine_similarity(vec, emb)))
            return base + 0.55 * best_sim

        ranked = sorted(boxed_rows, key=_sighting_match_score, reverse=True)
        kept: List[Dict[str, Any]] = []
        to_delete: List[str] = []
        for s in ranked:
            sb = parsed_boxes[s["id"]]
            if any(vision.bbox_iou(sb, parsed_boxes[k["id"]]) > iou_threshold for k in kept):
                to_delete.append(s["id"])
            else:
                kept.append(s)

        for sid in to_delete:
            conn.execute("DELETE FROM character_sightings WHERE id = ?", (sid,))
        return len(to_delete)

    async def _run_locate_boxes_job(self, job: Dict[str, Any]) -> None:
        """
        Fast local VLM 2D spatial grounding backfill for existing unboxed character sightings.
        Groups sightings by unique keyframe so multi-character frames are grounded in 1 VLM call,
        saves padded per-character crops, and recomputes per-crop visual embeddings for better clustering.
        """
        project_id = job["project_id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        sighting_ids = payload.get("sighting_ids") or []
        only_missing = bool(payload.get("only_missing", True))

        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            if not proj:
                raise RuntimeError("Project not found")
            sql = """
                SELECT s.*, c.source_keyframe_path
                FROM character_sightings s
                LEFT JOIN chunks c ON c.id = s.chunk_id
                WHERE s.project_id = ? AND s.triage_status = 'unreviewed'
            """
            params: List[Any] = [project_id]
            if sighting_ids:
                ph = ",".join("?" for _ in sighting_ids)
                sql += f" AND s.id IN ({ph})"
                params.extend(sighting_ids)
            if only_missing:
                sql += " AND (s.bbox_json IS NULL OR s.bbox_json = '')"
            sql += " ORDER BY s.chunk_index ASC, s.created_at ASC"
            rows = [dict(r) for r in conn.execute(sql, params).fetchall()]

        if not rows:
            self._mark_job(job["id"], progress_current=1, progress_total=1, stage_label="All sightings already boxed")
            await self._broadcast_job(job["id"])
            return

        # Group by chunk_id so each unique frame is sent to VLM only once
        by_chunk: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            by_chunk.setdefault(r["chunk_id"], []).append(r)

        total_frames = len(by_chunk)
        vurl = proj.get("vision_url") or config.DEFAULT_VISION_URL
        vmodel = proj.get("vision_model") or config.DEFAULT_VISION_MODEL
        comfy_url = proj.get("comfy_url") or config.DEFAULT_COMFY_URL
        vclient = VisionClient(vurl, vmodel)
        await self._prepare_gpu_for_vision(comfy_url, vclient, job["id"])

        crops_dir = Path(proj["work_dir"]) / "sighting_crops"
        crops_dir.mkdir(parents=True, exist_ok=True)
        done_frames = 0
        boxed_count = 0

        for chunk_id, group in by_chunk.items():
            if self._current_cancel_async and self._current_cancel_async.is_set():
                raise InterruptedError("Canceled by user")

            cidx = int(group[0]["chunk_index"])
            frame_str = group[0].get("full_frame_path") or group[0].get("source_keyframe_path") or group[0].get("crop_path")
            frame_path = Path(frame_str) if frame_str else None
            done_frames += 1

            self._mark_job(
                job["id"],
                progress_current=done_frames - 1,
                progress_total=total_frames,
                stage_label=f"Locating {len(group)} character box(es) in Chunk #{cidx:04d} ({done_frames}/{total_frames})...",
            )
            await self._broadcast_job(job["id"])

            if not frame_path or not frame_path.is_file():
                continue

            boxes_map = await vclient.locate_sighting_boxes(frame_path, group, keep_alive="2m")

            with db.db_conn() as conn:
                for s in group:
                    sid = s["id"]
                    bbox = boxes_map.get(sid)
                    if bbox:
                        crop_dst = crops_dir / f"{sid}.png"
                        cropped = await asyncio.to_thread(vision.crop_sighting_bbox, frame_path, bbox, crop_dst)
                        if cropped and cropped.is_file():
                            c_emb = await asyncio.to_thread(embedder.compute_image_embedding, cropped)
                            conn.execute(
                                """
                                UPDATE character_sightings
                                SET bbox_json = ?, full_frame_path = ?, crop_path = ?,
                                    embedding_json = COALESCE(?, embedding_json)
                                WHERE id = ?
                                """,
                                (
                                    json.dumps(bbox),
                                    str(frame_path),
                                    str(cropped),
                                    json.dumps(c_emb) if c_emb else None,
                                    sid,
                                ),
                            )
                            boxed_count += 1
                    else:
                        # Record full_frame_path cleanly even if VLM could not locate the target
                        conn.execute(
                            "UPDATE character_sightings SET full_frame_path = COALESCE(full_frame_path, ?) WHERE id = ?",
                            (str(frame_path), sid),
                        )
                self._dedupe_and_verify_frame_sightings_with_dinov2(conn, project_id, chunk_id)

            self._mark_job(
                job["id"],
                progress_current=done_frames,
                progress_total=total_frames,
                stage_label=f"Located {boxed_count} box(es) across {done_frames}/{total_frames} frames",
            )
            await self._broadcast_job(job["id"])
            await self.ws_hub.broadcast("sightings_updated", {"project_id": project_id, "chunk_id": chunk_id})

        self._mark_job(
            job["id"],
            progress_current=total_frames,
            progress_total=total_frames,
            stage_label=f"Located {boxed_count} character boxes across {total_frames} frames",
        )
        await self.ws_hub.broadcast("sightings_updated", {"project_id": project_id})

    async def _resolve_look_ref_frame(
        self,
        project_id: str,
        chunk: Dict[str, Any],
        work_dir: Path,
    ) -> Optional[Dict[str, Any]]:
        """
        Resolve chunk.look_ref_chunk_id into a concrete extracted PNG from the target
        chunk's active rendered video clip (or active stylized keyframe fallback).
        """
        ref_cid = chunk.get("look_ref_chunk_id")
        if not ref_cid or ref_cid == chunk["id"]:
            return None

        with db.db_conn() as conn:
            ref_chunk = db.row_to_dict(
                conn.execute(
                    "SELECT * FROM chunks WHERE id = ? AND project_id = ?",
                    (ref_cid, project_id),
                ).fetchone()
            )
            if not ref_chunk:
                return None
            ref_vid = db.row_to_dict(
                conn.execute(
                    "SELECT * FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                    (ref_cid,),
                ).fetchone()
            )
            ref_kf = db.row_to_dict(
                conn.execute(
                    "SELECT * FROM keyframe_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                    (ref_cid,),
                ).fetchone()
            )
            ref_an = db.row_to_dict(
                conn.execute("SELECT lighting_and_setting FROM chunk_analyses WHERE chunk_id = ?", (ref_cid,)).fetchone()
            )

        ref_cidx = int(ref_chunk["chunk_index"])
        mode = str(chunk.get("look_ref_frame_mode") or "last")
        offset = int(chunk.get("look_ref_frame_offset") or 0)
        lighting_hint = (ref_an.get("lighting_and_setting") or "").strip() if ref_an else ""

        if ref_vid and Path(ref_vid["file_path"]).is_file():
            out_png = (
                work_dir
                / "continuity_refs"
                / f"look_from_{ref_cidx:04d}_{ref_vid['id']}_{mode}_{offset}.png"
            )
            await asyncio.to_thread(
                media.extract_clip_reference_frame,
                Path(ref_vid["file_path"]),
                out_png,
                mode,
                offset,
            )
            return {
                "path": out_png,
                "chunk_index": ref_cidx,
                "source": "rendered_clip",
                "lighting_hint": lighting_hint,
            }

        if ref_kf and Path(ref_kf["file_path"]).is_file():
            return {
                "path": Path(ref_kf["file_path"]),
                "chunk_index": ref_cidx,
                "source": "stylized_keyframe",
                "lighting_hint": lighting_hint,
            }

        return None

    async def _run_keyframe_job(self, job: Dict[str, Any]) -> None:
        project_id = job["project_id"]
        chunk_id = job["chunk_id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        if not chunk_id:
            raise ValueError("Missing chunk_id for keyframe job")
        local_fallback = payload.get('local_fallback') is True
        if local_fallback and (payload.get('model_id') != 'flux2_dev' or not payload.get('explicit_model')):
            raise ValueError('Local fallback requires explicit flux2_dev')

        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
            analysis_row = db.row_to_dict(
                conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone()
            )
            detected_angle: Optional[str] = None
            if analysis_row:
                recs_an = db.parse_json_col(analysis_row.get("recommended_sheets_json"), [])
                if recs_an and isinstance(recs_an[0], dict):
                    detected_angle = recs_an[0].get("detected_angle")
            eff_styles = characters_service.resolve_effective_chunk_styles(
                conn, chunk_id, style_profile_id=payload.get("style_profile_id")
            )
            sheets, flux_loras, _, lora_triggers = characters_service.resolve_chunk_sheets_and_loras(
                conn, chunk_id, detected_angle=detected_angle,
                style_profile_id=payload.get("style_profile_id"),
                anchor_offset=int((chunk or {}).get("keyframe_frame_offset") or 0),
            )
            direct_ov = None
            if chunk and chunk.get("direct_override_asset_id"):
                direct_ov = db.row_to_dict(
                    conn.execute("SELECT * FROM assets WHERE id = ?", (chunk["direct_override_asset_id"],)).fetchone()
                )
            ver_row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_v FROM keyframe_takes WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
            next_version = int(ver_row["max_v"]) + 1 if ver_row else 1

        if not proj or not chunk:
            raise RuntimeError("Project or chunk not found")

        cidx = int(chunk["chunk_index"])
        width = int(proj["width"])
        height = int(proj["height"])
        work_dir = Path(proj["work_dir"])
        out_dir = work_dir / "styled_keyframes" / f"chunk_{cidx:04d}_{chunk_id[-6:]}"
        out_dir.mkdir(parents=True, exist_ok=True)
        dst_kf = out_dir / f"take_{next_version:03d}.png"

        # Case A: Direct override asset configured (bypass ComfyUI)
        if direct_ov and Path(direct_ov["file_path"]).is_file() and not payload.get("ignore_direct_override"):
            if local_fallback:
                raise ValueError('Review the direct override before requesting local fallback')
            img = Image.open(direct_ov["file_path"]).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            tmp = dst_kf.with_suffix(".tmp.png")
            img.save(tmp)
            tmp.replace(dst_kf)
            self._save_keyframe_take(
                chunk_id=chunk_id,
                version=next_version,
                model_id="direct_override",
                file_path=dst_kf,
                prompt_used="",
                neg_prompt_used="",
                params={},
                sheet_ids=[],
                source_type="direct_override",
            )
            await self.ws_hub.broadcast("chunk_updated", {"project_id": project_id, "chunk_id": chunk_id})
            return

        src_kf = Path(chunk["source_keyframe_path"]) if chunk.get("source_keyframe_path") else None
        if not src_kf or not src_kf.is_file():
            raise FileNotFoundError(f"Source keyframe missing for chunk {cidx}")

        model_id = (
            payload.get("model_id")
            or job.get("model_id")
            or chunk.get("image_model_override")
            or proj.get("default_image_model")
            or config.DEFAULT_IMAGE_MODEL
        )
        chunk_params = db.parse_json_col(chunk.get("params_json"), {})
        img_params = dict(chunk_params.get("image", {}))
        img_params.update(payload.get("params_override") or {})

        pos_prompt, base_neg = _anchor_prompts(chunk, proj, analysis_row, sheets, eff_styles=eff_styles)

        # Shot-to-shot visual continuity reference from another chunk's rendered clip (e.g., #0006 -> #0007)
        look_ref = await self._resolve_look_ref_frame(project_id, chunk, work_dir)
        if look_ref:
            ref_idx = look_ref["chunk_index"]
            look_clause = (
                f" SHOT-TO-SHOT CONTINUITY STYLE REFERENCE (image 2, from Chunk #{ref_idx:04d}): "
                "Match the exact photorealistic lighting, color grading, atmospheric mood, environment "
                "textures, and material craftsmanship shown in image 2 so this shot cuts seamlessly with it. "
                "STRICTLY DO NOT copy the camera distance, camera angle, framing, or subject pose from "
                "image 2—preserve the exact camera angle, distance, spatial layout, and poses of image 1."
            )
            pos_prompt = pos_prompt.strip() + look_clause

        # Milestone D: Spatial bounding-box regional isolation + source-crop framing lock
        if any(s.get('kind') != 'style_ref' for s in sheets) and not chunk.get("style_prompt_override"):
            with db.db_conn() as conn:
                reg_clause, _ = creator_quality.build_regional_spatial_prompt_clause(
                    conn,
                    chunk_id,
                    sheets,
                    look_ref_offset=1 if look_ref else 0,
                )
            if reg_clause:
                pos_prompt = pos_prompt.strip() + reg_clause
            pos_prompt = (
                pos_prompt.strip()
                + " FRAMING & CROP LOCK: Preserve the EXACT camera distance, zoom level, crop boundaries, and subject scale of image 1 pixel-for-pixel. "
                "Use reference image(s) 2+ strictly for armor, fur, face, and material craftsmanship — NEVER zoom out, pull back, or re-compose the shot to match a character sheet's framing."
            )

        # Stage D: Prepend any Character LoRA trigger words not already in the prompt
        missing_trigs = [t for t in lora_triggers if t.lower() not in pos_prompt.lower()]
        if missing_trigs:
            pos_prompt = ", ".join(missing_trigs) + ", " + pos_prompt

        # Resolve universal Image Slot routing (Local ComfyUI vs Frontier vs Top-3 Serverless Cloud vs Remote RunPod)
        f_cfg_kf = frontier.get_frontier_settings()
        img_slot = str((f_cfg_kf.get("routing") or {}).get("image_slot") or "local_comfy").strip().lower()
        remote_comfy_url = str((f_cfg_kf.get("hardware") or {}).get("remote_comfy_url") or "").strip()
        if not str(model_id or "").startswith(("frontier_", "cloud_")) and not chunk.get("image_model_override") and not payload.get("explicit_model"):
            if img_slot == "google":
                model_id = "frontier_nano_banana"
            elif img_slot == "openai_api":
                model_id = "frontier_openai_image"
            elif img_slot in ("fal", "replicate", "wavespeed"):
                model_id = f"cloud_{img_slot}"

        # Phase 1 Quick Win: Target Anatomy Redesign routing & prompt directive.
        # When an attached form is marked geometry_mode='target_redesign', its Target Style Sheet
        # intentionally departs from the stylized CGI facial/structural shapes (e.g. Stingerox Alternate (1)).
        redesign_sheets = [s for s in sheets if str(s.get("geometry_mode") or "silhouette_lock") == "target_redesign"]
        has_target_redesign = bool(redesign_sheets)
        scene_desc_lower = str((analysis_row or {}).get("scene_description") or "").lower()
        is_closeup_shot = (
            str(detected_angle or "").lower() in ("closeup", "front")
            or "close-up" in scene_desc_lower
            or "closeup" in scene_desc_lower
            or "macro" in scene_desc_lower
        )
        if has_target_redesign:
            r_names = ", ".join(str(s.get("name") or "the subject") for s in redesign_sheets[:2])
            pos_prompt = (
                pos_prompt.strip()
                + f" TARGET ANATOMY REDESIGN ({r_names}): Use image 1 for camera framing, scale, lighting, and "
                "background environment, but intentionally replace the original source facial/structural shapes "
                "with the exact anatomy, facial features, proportions, and materials from the "
                "attached Target Style reference image(s)."
            )
            if (
                is_closeup_shot
                and not str(model_id or "").startswith(("frontier_", "cloud_"))
                and not chunk.get("image_model_override")
                and not payload.get("explicit_model")
            ):
                google_key = str((f_cfg_kf.get("google") or {}).get("api_key") or "").strip()
                if google_key or img_slot == "google":
                    model_id = "frontier_nano_banana"

        # Phase 2 Shot-Archetype Auto-Router: multi-character hero shots (>=3 forms) route to Frontier KF
        if (
            len(sheets) >= 3
            and not str(model_id or "").startswith(("frontier_", "cloud_"))
            and not chunk.get("image_model_override")
            and not payload.get("explicit_model")
        ):
            google_key = str((f_cfg_kf.get("google") or {}).get("api_key") or "").strip()
            if google_key or img_slot == "google":
                model_id = "frontier_nano_banana"

        # Auto-Scenery Continuity Matcher: when no manual look_ref is set, check already-rendered
        # clips in this project via DINOv2 for a closely matching location (>= 0.78) and build a
        # 2x2 Material Swatch Board (zero competing camera framing) for seamless terrain/lighting match.
        auto_scenery_ref: Optional[Dict[str, Any]] = None
        if not look_ref and src_kf.is_file():
            try:
                from . import scenery_matcher
                sw_path = dst_kf.with_suffix(".scenery_swatch.png")
                with db.db_conn() as conn_scn:
                    auto_scenery_ref = await asyncio.to_thread(
                        scenery_matcher.find_best_scenery_swatch_ref,
                        conn_scn,
                        project_id=project_id,
                        chunk_id=chunk_id,
                        src_kf_path=src_kf,
                        out_swatch_path=sw_path,
                    )
                if auto_scenery_ref and Path(auto_scenery_ref["swatch_path"]).is_file():
                    pos_prompt += (
                        " Use the attached 2x2 material swatch reference strictly to match location terrain textures, "
                        "rock/water colors, and lighting mood — NEVER change Image 1's camera zoom or framing."
                    )
            except Exception:
                auto_scenery_ref = None

        # Frontier / Cloud Open-Model Image Engine path (Nano Banana, fal.ai, Replicate, WaveSpeedAI, OpenAI — zero local VRAM!)
        if str(model_id or "").startswith(("frontier_", "cloud_")):
            self._mark_job(
                job["id"],
                progress_current=0,
                progress_total=1,
                stage_label=f"External Keyframe #{cidx:04d} ({str(model_id).replace('frontier_', '').replace('cloud_', '')})",
            )
            await self._broadcast_job(job["id"])

            extra_refs: List[Path] = []
            if look_ref and Path(look_ref["path"]).is_file():
                extra_refs.append(Path(look_ref["path"]))
            elif auto_scenery_ref and Path(auto_scenery_ref["swatch_path"]).is_file():
                extra_refs.append(Path(auto_scenery_ref["swatch_path"]))
            max_frontier_sheets = 4 if str(model_id or "").startswith("frontier_nano_banana") else 2
            attached_frontier_sheet_ids: List[str] = []
            for sheet in sheets[:max_frontier_sheets]:
                sp = Path(sheet["file_path"])
                if sp.is_file():
                    extra_refs.append(sp)
                    attached_frontier_sheet_ids.append(sheet["id"])
            # For target_redesign close-ups, also attach the form's front view if available for symmetry
            if has_target_redesign and len(extra_refs) < (max_frontier_sheets + 1):
                try:
                    with db.db_conn() as conn_rf:
                        for rs in redesign_sheets[:1]:
                            front_m = characters_service.select_target_media_for_form(
                                conn_rf, rs["form_id"], detected_angle="front"
                            )
                            if front_m and front_m.get("file_path"):
                                fp_front = Path(front_m["file_path"])
                                if fp_front.is_file() and fp_front not in extra_refs:
                                    extra_refs.append(fp_front)
                except Exception:
                    pass

            tmp = dst_kf.with_suffix(f".{uuid.uuid4().hex}.tmp.png")
            f_res = await _checked_keyframe_edit(
                prompt=pos_prompt,
                output_path=tmp,
                source_image_path=src_kf,
                extra_ref_paths=extra_refs or None,
                requested_model_id=str(model_id),
                width=width,
                height=height,
                exact_resize=True,
                project_id=project_id,
                job_id=job["id"],
                is_automation=False,
            )
            tmp.replace(dst_kf)
            kf_save_params: Dict[str, Any] = {"provider": f_res.get("provider"), "transport": f_res.get("transport")}
            if auto_scenery_ref:
                kf_save_params["auto_look_ref"] = {
                    "chunk_index": auto_scenery_ref["chunk_index"],
                    "frame_idx": auto_scenery_ref["frame_idx"],
                    "similarity": auto_scenery_ref["similarity"],
                    "mode": "material_swatch_board",
                }
            self._save_keyframe_take(
                chunk_id=chunk_id,
                version=next_version,
                model_id=str(f_res.get("model_used") or model_id),
                file_path=dst_kf,
                prompt_used=pos_prompt,
                neg_prompt_used="",
                params=kf_save_params,
                sheet_ids=attached_frontier_sheet_ids,
                source_type="frontier",
            )
            with db.db_conn() as conn:
                sname_kf = characters_service.get_project_series_name(conn, project_id)
                self_improvement.bank_training_pair(
                    conn,
                    series_name=sname_kf,
                    project_id=project_id,
                    chunk_id=chunk_id,
                    pair_kind="keyframe",
                    source_path=str(src_kf),
                    target_path=str(dst_kf),
                    caption=pos_prompt[:400],
                    quality_score=8.8,
                    origin_model=str(f_res.get("model_used") or model_id),
                )
            self._mark_job(job["id"], progress_current=1, progress_total=1, stage_label="External Keyframe saved")
            await self._broadcast_job(job["id"])
            await self.ws_hub.broadcast("chunk_updated", {"project_id": project_id, "chunk_id": chunk_id})
            return

        comfy_url = (
            remote_comfy_url
            if (not local_fallback and img_slot == "remote_comfy" and remote_comfy_url)
            else (proj.get("comfy_url") or config.DEFAULT_COMFY_URL)
        )
        client = ComfyClient(comfy_url)
        if local_fallback and not client.is_local_or_lan():
            raise ValueError('Local fallback requires a local ComfyUI endpoint (loopback or private LAN)')
        self._current_comfy_url = comfy_url
        pipe_cfg = db.parse_json_col(proj.get("pipeline_config_json"), {})
        keep_warm = bool(pipe_cfg.get("keep_flux_ltx_warm", True))
        await self._ensure_model_loaded(client, model_id, job["id"], keep_flux_ltx_warm=keep_warm)

        staged: List[Path] = []
        handed_off = False
        try:
            tag = f"{project_id}_{cidx:04d}_{job['id']}"
            src_rel = await client.stage_input_file_async(src_kf, f"videepo_stage/{tag}_src.png")
            if not client.is_remote():
                staged.append(client.input_dir / src_rel)

            ref_rels: List[str] = []
            if look_ref:
                look_rel = await client.stage_input_file_async(look_ref["path"], f"videepo_stage/{tag}_lookref.png")
                if not client.is_remote():
                    staged.append(client.input_dir / look_rel)
                ref_rels.append(look_rel)

            for s_idx, sheet in enumerate(sheets[:2], start=len(ref_rels) + 2):
                sp = Path(sheet["file_path"])
                if sp.is_file():
                    r_rel = await client.stage_input_file_async(sp, f"videepo_stage/{tag}_ref{s_idx}.png")
                    if not client.is_remote():
                        staged.append(client.input_dir / r_rel)
                    ref_rels.append(r_rel)

            seed = int(img_params.get("seed", 42 + cidx + next_version * 13))
            if model_id == "qwen_edit_2511":
                steps = int(img_params.get("steps", 30))
                cfg = float(img_params.get("cfg", 4.5))
                denoise = float(img_params.get("denoise", 1.0))
                graph = workflows.build_qwen_keyframe_workflow(
                    input_image_rel=src_rel,
                    output_prefix=f"videepo_stage/{tag}_kf",
                    pos_prompt=pos_prompt,
                    neg_prompt=base_neg,
                    width=width,
                    height=height,
                    steps=steps,
                    cfg=cfg,
                    seed=seed,
                    denoise=denoise,
                    ref_image2_rel=ref_rels[0] if len(ref_rels) >= 1 else None,
                    ref_image3_rel=ref_rels[1] if len(ref_rels) >= 2 else None,
                )
                save_node_id = "16"
                used_params = {"steps": steps, "cfg": cfg, "denoise": denoise, "seed": seed}
            else:
                model_id = "flux2_dev"
                steps = int(img_params.get("steps", 28))
                guidance = float(img_params.get("guidance", 4.0))
                ignore_source = not local_fallback and bool(
                    img_params.get("ignore_source", False)
                    or (db.parse_json_col(chunk.get("params_json"), {}).get("video") or {}).get("ignore_source", False)
                )
                graph = workflows.build_flux2_edit_workflow(
                    src_image_rel=src_rel,
                    prompt_text=pos_prompt,
                    output_prefix=f"videepo_stage/{tag}_kf",
                    width=width,
                    height=height,
                    steps=steps,
                    guidance=guidance,
                    seed=seed,
                    char_ref_rels=None if ignore_source else ref_rels,
                    loras=None if ignore_source else (flux_loras or None),
                    ignore_source=ignore_source,
                )
                save_node_id = "17"
                used_params = {"steps": steps, "guidance": guidance, "seed": seed, "ignore_source": ignore_source}

            saved_model_id_preview = (
                f"{model_id}+lora:{','.join(Path(x['lora_name']).stem for x in flux_loras)}"
                if (model_id == "flux2_dev" and flux_loras)
                else model_id
            )
            kf_recovery_meta = {
                "kind": "keyframe",
                "comfy_url": comfy_url,
                "save_node_id": save_node_id,
                "model_id": model_id,
                "saved_model_id": saved_model_id_preview,
                "next_version": next_version,
                "dst_kf": str(dst_kf),
                "src_kf": str(src_kf),
                "pos_prompt": pos_prompt,
                "base_neg": base_neg,
                "used_params": used_params,
                "local_fallback": local_fallback,
                "has_target_redesign": has_target_redesign,
                "saved_sheet_ids": [s["id"] for s in sheets],
            }

            async def on_prog(val: int, mx: int, label: str) -> None:
                self._mark_job(job["id"], progress_current=val, progress_total=mx, stage_label=label)
                await self._broadcast_job(job["id"])

            async def on_pid(pid: str) -> None:
                self._mark_job(job["id"], comfy_prompt_id=pid, recovery_meta=kf_recovery_meta)
                await self._broadcast_job(job["id"])

            try:
                entry = await self._queue_and_wait_with_oom_retry(
                    client,
                    graph,
                    model_id,
                    job["id"],
                    on_progress=on_prog,
                    on_prompt_id=on_pid,
                )
            except ComfyHandoffError:
                handed_off = True
                raise
            outputs = entry.get("outputs") or {}
            imgs = (outputs.get(save_node_id) or {}).get("images") or []
            if not imgs:
                raise RuntimeError(f"ComfyUI produced no image output in node {save_node_id}")
            await client.fetch_output_file_async(imgs[0], dst_kf)

            # Phase 3 Self-Healing Gate #1: Strict Style-Only Keyframe Edge-Alignment Gate
            # Automatically catch zoom-outs / reframing / recomposited props (< 0.50 edge correlation)
            # and auto-heal via surgical Frontier pixel-locked edit BEFORE any video render touches it.
            edge_align = await asyncio.to_thread(media.compute_edge_alignment_score, src_kf, dst_kf)
            used_params["edge_alignment"] = edge_align
            saved_model_id = (
                f"{model_id}+lora:{','.join(Path(x['lora_name']).stem for x in flux_loras)}"
                if (model_id == "flux2_dev" and flux_loras)
                else model_id
            )
            saved_source_type = "comfyui"
            saved_prompt_used = pos_prompt
            saved_sheet_ids = [s["id"] for s in sheets]
            if local_fallback:
                used_params.update(local_fallback=True, alignment_warning=edge_align < 0.50)
            elif edge_align < 0.50 and (has_target_redesign or bool(used_params.get("ignore_source"))):
                used_params["redesign_alignment_bypass"] = True
            elif edge_align < 0.50:
                self._mark_job(
                    job["id"],
                    stage_label=f"KF #{cidx:04d} alignment drift ({edge_align:.2f}) — auto-healing...",
                )
                await self._broadcast_job(job["id"])
                healed = False
                try:
                    heal_refs: List[Path] = []
                    if look_ref and Path(look_ref["path"]).is_file():
                        heal_refs.append(Path(look_ref["path"]))
                    for sheet in sheets[:1]:
                        sp = Path(sheet["file_path"])
                        if sp.is_file():
                            heal_refs.append(sp)
                    heal_prompt = (
                        "EXACT PIXEL-FOR-PIXEL RESTYLE OF IMAGE 1: Preserve the EXACT camera zoom, crop boundaries, "
                        "subject scale, and silhouette of image 1 pixel-for-pixel — strictly DO NOT zoom out or re-frame. "
                        + pos_prompt
                    )
                    tmp_heal = dst_kf.with_suffix(f".{uuid.uuid4().hex}.heal.png")
                    f_res = await _checked_keyframe_edit(
                        prompt=heal_prompt,
                        output_path=tmp_heal,
                        source_image_path=src_kf,
                        extra_ref_paths=heal_refs or None,
                        requested_model_id="frontier_nano_banana",
                        width=width,
                        height=height,
                        exact_resize=True,
                        project_id=project_id,
                        job_id=job["id"],
                        is_automation=True,
                    )
                    if tmp_heal.is_file():
                        heal_align = await asyncio.to_thread(media.compute_edge_alignment_score, src_kf, tmp_heal)
                        if heal_align > edge_align:
                            tmp_heal.replace(dst_kf)
                            used_params["auto_healed_from_align"] = edge_align
                            used_params["edge_alignment"] = heal_align
                            saved_model_id = f"{f_res.get('model_used') or 'frontier_nano_banana'}+auto_heal"
                            saved_source_type = "frontier"
                            saved_prompt_used = heal_prompt
                            healed = heal_align >= 0.50
                            edge_align = heal_align
                        else:
                            tmp_heal.unlink(missing_ok=True)
                except (ImageEditError, InterruptedError, ComfyInterruptedError):
                    # Never turn a rejected/ambiguous provider attempt into a local resubmission.
                    raise
                except Exception as heal_exc:
                    used_params["auto_heal_error"] = str(heal_exc)[:240]

                # Local No-Sheet Fallback: if Frontier auto-heal was blocked (e.g. allow_api_in_automation=false)
                # or did not reach 0.50, and FLUX.2 used a turnaround sheet or LoRA that pulled it off-angle,
                # retry locally without the turnaround sheet/LoRA to lock the source silhouette.
                if not healed and model_id == "flux2_dev" and (ref_rels or flux_loras):
                    self._mark_job(
                        job["id"],
                        stage_label=f"KF #{cidx:04d} local no-sheet alignment fallback...",
                    )
                    await self._broadcast_job(job["id"])
                    try:
                        material_hints: List[str] = []
                        studio_strip_re = re.compile(
                            r"(?:planted solidly on the studio floor(?: with [^.;,]*)?|"
                            r"cinematic neutral matte dark-grey studio turnaround lighting[^.]*\.?|"
                            r"neutral (?:grey|dark-grey|studio) (?:turnaround |backdrop |background )?(?:lighting|background)[^.,;]*|"
                            r"turnaround (?:sheet|lighting|background)[^.,;]*|"
                            r"no background scenery\.?|no text\.?)",
                            re.IGNORECASE,
                        )
                        for s in sheets[:2]:
                            s_name = str(s.get("name") or "").strip()
                            s_desc = str(s.get("description") or "").strip()
                            if s_desc:
                                s_desc = studio_strip_re.sub("", s_desc)
                                s_desc = re.sub(r"\s{2,}", " ", s_desc).strip(" ;.,")
                                s_desc = s_desc[:260].rstrip(" ;.,")
                            if s_name and s_desc:
                                material_hints.append(f"{s_name}: {s_desc}")
                            elif s_name:
                                material_hints.append(s_name)
                        setting_hint = (
                            str(analysis_row.get("lighting_and_setting") or "").strip()
                            if analysis_row
                            else ""
                        )
                        local_heal_parts = [
                            "Restyle this source frame into an ultra-photorealistic IMAX live-action "
                            "movie still with feature-film VFX. Keep every existing element, "
                            "camera angle, zoom, silhouette, pose, background, color mood, and spatial composition "
                            "strictly identical pixel-for-pixel. Upgrade only surface textures, materials, "
                            "lighting, and 35mm film grain. Do NOT zoom out, re-frame, or add extra characters."
                        ]
                        if material_hints:
                            local_heal_parts.append(
                                "STRICT SUBJECT MATERIALS & COLOR PALETTE (apply to the exact existing silhouette "
                                "without changing pose or framing): " + " | ".join(material_hints) + "."
                            )
                        if setting_hint:
                            local_heal_parts.append(f"Setting & lighting: {setting_hint}.")
                        local_heal_prompt = " ".join(local_heal_parts)
                        fallback_graph = workflows.build_flux2_edit_workflow(
                            src_image_rel=src_rel,
                            prompt_text=local_heal_prompt,
                            output_prefix=f"videepo_stage/{tag}_kf_heal",
                            width=width,
                            height=height,
                            steps=steps,
                            guidance=min(float(guidance), 3.5),
                            seed=seed + 7,
                            char_ref_rels=None,
                            loras=None,
                        )
                        fb_entry = await self._queue_and_wait_with_oom_retry(
                            client,
                            fallback_graph,
                            model_id,
                            job["id"],
                            on_progress=on_prog,
                            on_prompt_id=on_pid,
                        )
                        fb_imgs = ((fb_entry.get("outputs") or {}).get("17") or {}).get("images") or []
                        if fb_imgs:
                            tmp_local = dst_kf.with_suffix(".localheal.png")
                            await client.fetch_output_file_async(fb_imgs[0], tmp_local)
                            if tmp_local.is_file():
                                local_align = await asyncio.to_thread(
                                    media.compute_edge_alignment_score, src_kf, tmp_local
                                )
                                if local_align > edge_align:
                                    tmp_local.replace(dst_kf)
                                    used_params.setdefault("auto_healed_from_align", edge_align)
                                    used_params["edge_alignment"] = local_align
                                    used_params["local_nosheet_fallback"] = True
                                    saved_model_id = f"{model_id}+local_align_heal"
                                    saved_source_type = "comfyui"
                                    saved_prompt_used = local_heal_prompt
                                    saved_sheet_ids = []
                                    edge_align = local_align
                                else:
                                    tmp_local.unlink(missing_ok=True)
                    except Exception as fb_exc:
                        used_params["local_heal_error"] = str(fb_exc)[:240]

                if edge_align < 0.50:
                    used_params["alignment_warning"] = True

            saved_kft_id = self._save_keyframe_take(
                chunk_id=chunk_id,
                version=next_version,
                model_id=saved_model_id,
                file_path=dst_kf,
                prompt_used=saved_prompt_used,
                neg_prompt_used=base_neg,
                params=used_params,
                sheet_ids=saved_sheet_ids,
                source_type=saved_source_type,
            )
            # Phase 2: Auto-evaluate anchor drift & update/resolve timeline Drift Markers
            try:
                from . import drift_evaluator
                kf_metrics = await asyncio.to_thread(drift_evaluator.evaluate_keyframe_drift, src_kf, dst_kf, "anchor")
                with db.db_conn() as conn:
                    ca_r = conn.execute("SELECT scene_type FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone()
                    drift_evaluator.record_or_resolve_marker(
                        conn,
                        project_id=project_id,
                        chunk_id=chunk_id,
                        chunk_index=cidx,
                        start_sec=float(chunk.get("start_sec") or 0.0),
                        metrics=kf_metrics,
                        chunk_meta={"scene_type": ca_r["scene_type"] if ca_r else None},
                        keyframe_take_id=saved_kft_id,
                        seed=used_params.get("seed"),
                    )
            except Exception:
                pass
            await self.ws_hub.broadcast("chunk_updated", {"project_id": project_id, "chunk_id": chunk_id})
        finally:
            if not handed_off:
                for sp in staged:
                    sp.unlink(missing_ok=True)


    def _save_keyframe_take(
        self,
        chunk_id: str,
        version: int,
        model_id: str,
        file_path: Path,
        prompt_used: str,
        neg_prompt_used: str,
        params: Dict[str, Any],
        sheet_ids: List[str],
        source_type: str,
    ) -> str:
        take_id = db.new_id("kft")
        with db.db_conn() as conn:
            conn.execute("UPDATE keyframe_takes SET is_active = 0 WHERE chunk_id = ?", (chunk_id,))
            conn.execute(
                """
                INSERT INTO keyframe_takes (
                    id, chunk_id, version, model_id, file_path, prompt_used, neg_prompt_used,
                    params_json, sheet_ids_json, source_type, is_favorite, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 1, ?)
                """,
                (
                    take_id,
                    chunk_id,
                    version,
                    model_id,
                    str(file_path),
                    prompt_used,
                    neg_prompt_used,
                    json.dumps(params),
                    json.dumps(sheet_ids),
                    source_type,
                    db.utc_now(),
                ),
            )
        return take_id

    async def _run_video_job(self, job: dict[str, Any]) -> str:
        project_id = job["project_id"]
        chunk_id = job["chunk_id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        if not chunk_id:
            raise ValueError("Missing chunk_id for video job")

        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
            active_kf = db.row_to_dict(
                conn.execute(
                    "SELECT * FROM keyframe_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                    (chunk_id,),
                ).fetchone()
            )
            flf_asset = None
            if chunk and chunk.get("flf2v_end_asset_id"):
                flf_asset = db.row_to_dict(
                    conn.execute("SELECT * FROM assets WHERE id = ? AND project_id = ?",
                                 (chunk["flf2v_end_asset_id"], project_id)).fetchone()
                )
            flf_mid_asset = None
            if chunk and chunk.get("flf2v_mid_asset_id"):
                flf_mid_asset = db.row_to_dict(
                    conn.execute("SELECT * FROM assets WHERE id = ? AND project_id = ?",
                                 (chunk["flf2v_mid_asset_id"], project_id)).fetchone()
                )
            extra_ref_asset = None
            if chunk and chunk.get("extra_vace_ref_asset_id"):
                extra_ref_asset = db.row_to_dict(
                    conn.execute("SELECT * FROM assets WHERE id = ?", (chunk["extra_vace_ref_asset_id"],)).fetchone()
                )
            ver_row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_v FROM video_takes WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
            next_version = int(ver_row["max_v"]) + 1 if ver_row else 1
            vid_analysis_row = db.row_to_dict(
                conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone()
            )
            vid_sheets, _, video_loras, vid_lora_triggers = characters_service.resolve_chunk_sheets_and_loras(
                conn, chunk_id, style_profile_id=payload.get("style_profile_id")
            )

        if not proj or not chunk:
            raise RuntimeError("Project or chunk not found")

        cidx = int(chunk["chunk_index"])
        work_dir = Path(proj["work_dir"])
        width = int(proj["width"])
        height = int(proj["height"])
        eff_fps = float(proj["effective_fps"])
        orig_n = int(chunk["original_frame_count"])
        # Match the actual guide grid even for splits retaining the parent lengths.
        wan_n = media.next_wan_4n_plus_1(orig_n)
        ltx_n = media.next_ltx_8n_plus_1(orig_n)

        # Anchor selection needs the same merged settings as the render itself.
        chunk_params = db.parse_json_col(chunk.get("params_json"), {})
        vid_params = dict(chunk_params.get("video", {}))
        vid_params.update(payload.get("params_override") or {})

        requested_model = (payload.get('model_id') or job.get('model_id') or chunk.get('video_model_override')
                           or proj.get('default_video_model') or config.DEFAULT_VIDEO_MODEL)
        explicit_model_forced = bool(payload.get('explicit_model') or chunk.get('video_model_override'))
        f_cfg_vid = frontier.get_frontier_settings()
        vid_slot = str((f_cfg_vid.get('routing') or {}).get('video_slot') or 'local_comfy').strip().lower()
        render_mode = str(vid_params.get('render_mode') or 'auto').strip().lower()
        # Resolve eligible continuity metadata before choosing the effective model.
        # Frame extraction must wait until reverse/end-anchor selection is complete.
        chain_vid = None
        chain_is_look_ref = False
        same_scene_as_prev = False
        if (chunk.get('continuity_mode', 'chain') == 'chain'
                and cidx > 0 and not chunk.get('direct_override_asset_id')):
            # Look for previous chunk's active video take and chain its last rendered frame when:
            # (a) sub_chunk_index > 0, (b) no standalone KF exists, OR (c) Phase 2 Same-Scene Auto-Chaining:
            # previous chunk shares the exact same scene_index and caller did not set force_standalone_kf.
            with db.db_conn() as conn:
                prev_chunk = db.row_to_dict(
                    conn.execute(
                        "SELECT id, scene_index FROM chunks WHERE project_id = ? AND chunk_index = ?",
                        (project_id, cidx - 1),
                    ).fetchone()
                )
                prev_vid = None
                same_scene_as_prev = bool(
                    prev_chunk and int(prev_chunk.get("scene_index", -1)) == int(chunk.get("scene_index", -2))
                )
                should_chain_prev = (
                    int(chunk.get("sub_chunk_index", 0)) > 0
                    or active_kf is None
                    or (same_scene_as_prev and not bool(vid_params.get("force_standalone_kf", False)))
                )
                if prev_chunk and should_chain_prev:
                    prev_vid = db.row_to_dict(
                        conn.execute(
                            "SELECT file_path, model_id FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                            (prev_chunk["id"],),
                        ).fetchone()
                    )
            if prev_vid and Path(prev_vid["file_path"]).is_file():
                chain_vid = prev_vid

        # Explicit look references are a start candidate only without a predecessor
        # or an available standalone keyframe, matching the existing fallback order.
        if (chain_vid is None and not (active_kf and Path(active_kf["file_path"]).is_file())
                and chunk.get("look_ref_chunk_id")):
            with db.db_conn() as conn:
                lref_vid = db.row_to_dict(
                    conn.execute(
                        "SELECT file_path, model_id FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                        (chunk["look_ref_chunk_id"],),
                    ).fetchone()
                )
            if lref_vid and Path(lref_vid["file_path"]).is_file():
                chain_vid = lref_vid
                chain_is_look_ref = True

        pipe_cfg = db.parse_json_col(proj.get("pipeline_config_json"), {})
        smart_auto_rules = bool(pipe_cfg.get("smart_auto_rules", True))
        prev_vid_model_id = chain_vid.get("model_id") if chain_vid else None
        # Smart Auto-Rule #1: choose the inherited model before selecting anchors.
        # Never convert a local reverse pass to a forward-only (possibly paid) predecessor.
        reverse_models = ('ltx23', 'minimax_h3', 'wan22_vace')
        incompatible = (vid_params.get('reverse_pass') and requested_model in reverse_models
                        and prev_vid_model_id not in reverse_models)
        if smart_auto_rules and prev_vid_model_id and not explicit_model_forced and not incompatible:
            model_id = prev_vid_model_id
        else:
            model_id = requested_model

        # Forward-only routes must not treat a saved reverse setting as a start-frame override.
        reverse_pass = (
            bool(vid_params.get('reverse_pass')) and model_id in reverse_models
            and render_mode != 'local_flow_vfx'
            and (explicit_model_forced or vid_slot not in ('local_cpu_flow', 'fal', 'replicate', 'wavespeed'))
        )
        use_active_end = reverse_pass and not chunk.get('flf2v_end_asset_id')
        if reverse_pass:
            # Validate the actual end before extracting any continuity start frame.
            end = active_kf if use_active_end else flf_asset
            if not end or not end.get('file_path') or not Path(end['file_path']).is_file():
                raise ValueError('Reverse pass requires an available end anchor (pinned asset or active keyframe)')

        # H3 reverse needs only its pinned end; LTX/Wan still need a start.
        h3_end_only = reverse_pass and model_id == 'minimax_h3' and flf_asset is not None
        ref_kf_path: Path | None = Path(flf_asset['file_path']) if h3_end_only else None
        kf_take_id: str | None = None
        chained_from_prev = False
        chained_same_scene_from: int | None = None
        if ref_kf_path is None and not use_active_end and chain_vid:
            if chain_is_look_ref:
                chained_dst = work_dir / "styled_keyframes" / f"chunk_{cidx:04d}" / "chained_from_lookref.png"
            else:
                chained_dst = work_dir / "styled_keyframes" / f"chunk_{cidx:04d}_{str(chunk['id'])[-6:]}" / "chained_from_prev.png"
            ref_kf_path = await asyncio.to_thread(media.extract_last_frame, Path(chain_vid["file_path"]), chained_dst)
            chained_from_prev = True
            if not chain_is_look_ref and same_scene_as_prev:
                chained_same_scene_from = cidx - 1

        if ref_kf_path is None and active_kf and Path(active_kf["file_path"]).is_file():
            ref_kf_path = Path(active_kf["file_path"])
            kf_take_id = active_kf["id"]

        if ref_kf_path is None:
            # Fallback to scene's opening chunk active keyframe
            scene_start_idx = cidx - int(chunk.get("sub_chunk_index", 0))
            with db.db_conn() as conn:
                start_chunk = db.row_to_dict(
                    conn.execute(
                        "SELECT id FROM chunks WHERE project_id = ? AND chunk_index = ?",
                        (project_id, scene_start_idx),
                    ).fetchone()
                )
                if start_chunk:
                    start_kf = db.row_to_dict(
                        conn.execute(
                            "SELECT id, file_path FROM keyframe_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                            (start_chunk["id"],),
                        ).fetchone()
                    )
                    if start_kf and Path(start_kf["file_path"]).is_file():
                        ref_kf_path = Path(start_kf["file_path"])
                        kf_take_id = start_kf["id"]

        # Phase B: Detect eligible OTIO partial video_take before requiring a Frame-0 keyframe
        from . import otio_ranges
        otio_partial_cov: Optional[Dict[str, Any]] = None
        otio_partial_mp4: Optional[Path] = None
        allow_otio_partial = (
            model_id == "minimax_h3"
            and bool(vid_params.get("partial_extend", True))
            and not bool(vid_params.get("full_rerender", False))
        )
        if allow_otio_partial:
            with db.db_conn() as conn:
                act_vt_r = conn.execute(
                    "SELECT * FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                    (chunk_id,),
                ).fetchone()
            if act_vt_r:
                act_vt_d = dict(act_vt_r)
                cov_cand = otio_ranges.compute_chunk_take_coverage(chunk, act_vt_d)
                cand_mp4 = config.resolve_storage_path(act_vt_d.get("file_path")) if act_vt_d.get("file_path") else None
                if cov_cand and cov_cand.get("is_partial") and cand_mp4 and cand_mp4.is_file():
                    otio_partial_cov = cov_cand
                    otio_partial_mp4 = cand_mp4
                    if ref_kf_path is None:
                        otio_cache_dir = work_dir / "continuity_cache"
                        otio_cache_dir.mkdir(parents=True, exist_ok=True)
                        otio_anc = otio_cache_dir / f"otio_partial_{chunk_id}_f0.png"
                        await asyncio.to_thread(media.extract_specific_frame, cand_mp4, 0, otio_anc)
                        if otio_anc.is_file():
                            ref_kf_path = otio_anc
                            kf_take_id = act_vt_d.get("keyframe_take_id")

        if ref_kf_path is None:
            raise RuntimeError(
                f"Chunk {cidx:04d} has no stylized keyframe yet. Generate a keyframe in Swimlane 4 first."
            )

        src_clip_str = chunk.get("source_clip_raw_path") or chunk.get("source_clip_av_path")
        if not src_clip_str or not Path(src_clip_str).is_file():
            raise FileNotFoundError(f"Source chunk clip missing for chunk {cidx:04d}")
        src_clip = Path(src_clip_str)

        # Video prompt grounding hierarchy for Swimlane 5:
        # 1) Explicit manual video_prompt_override on chunk
        # 2) Swimlane 3.5 grounded motion video prompt (when enabled & analyzed)
        # 3) Effective Target Art Style prompt prefix (when non-empty) / Project default video prompt
        with db.db_conn() as conn:
            vid_eff_styles = characters_service.resolve_effective_chunk_styles(
                conn, chunk_id, style_profile_id=payload.get("style_profile_id")
            )
        vid_scene_sp = (vid_eff_styles or {}).get("scene_style") or {}
        vid_sp_prefix = (vid_scene_sp.get("prompt_prefix") or "").strip()
        vid_sp_neg = (vid_scene_sp.get("neg_prompt") or "").strip()
        if not vid_eff_styles.get("use_char_sheets_default", True) and "use_char_sheets" not in vid_params and not vid_eff_styles.get("has_disjoint_styles"):
            vid_params["use_char_sheets"] = False

        if chunk.get("video_prompt_override"):
            pos_prompt = chunk["video_prompt_override"]
        elif (
            vid_analysis_row
            and int(vid_analysis_row.get("use_grounded_video_prompt", 1)) == 1
            and vid_analysis_row.get("recommended_video_prompt")
        ):
            pos_prompt = vid_analysis_row["recommended_video_prompt"]
            if vid_sp_prefix and vid_eff_styles.get("scene_style_id") != vid_eff_styles.get("default_style_id"):
                pos_prompt = f"{vid_sp_prefix} {pos_prompt}"
        else:
            pos_prompt = vid_sp_prefix or proj.get("default_video_prompt") or config.DEFAULT_VIDEO_PROMPT

        if not chunk.get("video_prompt_override") and vid_eff_styles.get("has_disjoint_styles"):
            mix_vid_clause = _disjoint_style_mix_clause(vid_eff_styles, vid_sheets)
            if mix_vid_clause:
                pos_prompt = f"{pos_prompt}{mix_vid_clause}"

        if chunk.get("video_neg_override"):
            neg_prompt = chunk["video_neg_override"]
        elif (
            vid_analysis_row
            and int(vid_analysis_row.get("use_grounded_video_prompt", 1)) == 1
            and vid_analysis_row.get("recommended_video_neg_prompt")
        ):
            neg_prompt = vid_analysis_row["recommended_video_neg_prompt"]
            if vid_sp_neg and vid_eff_styles.get("scene_style_id") != vid_eff_styles.get("default_style_id"):
                neg_prompt = f"{vid_sp_neg}, {neg_prompt}"
        else:
            neg_prompt = vid_sp_neg or proj.get("default_video_neg") or config.DEFAULT_VIDEO_NEG

        # Shot-to-shot continuity look reference for Swimlane 5 (LTX-2.3 prompt + Wan Dual-VACE + optional color match)
        look_ref = await self._resolve_look_ref_frame(project_id, chunk, work_dir)
        auto_color_match = False
        # Smart Auto-Rule #4: Same-scene continuity — if no manual look_ref is set, inherit the latest
        # earlier rendered chunk in the SAME scene_index automatically.
        if look_ref is None and smart_auto_rules and not chunk.get("look_ref_chunk_id"):
            with db.db_conn() as conn:
                same_scene_prev = db.row_to_dict(
                    conn.execute(
                        """
                        SELECT c.id, c.chunk_index, vt.file_path AS vid_path, ca.lighting_and_setting
                        FROM chunks c
                        JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1
                        LEFT JOIN chunk_analyses ca ON ca.chunk_id = c.id
                        WHERE c.project_id = ? AND c.scene_index = ? AND c.chunk_index < ?
                        ORDER BY c.chunk_index DESC LIMIT 1
                        """,
                        (project_id, int(chunk["scene_index"]), cidx),
                    ).fetchone()
                )
            if same_scene_prev and same_scene_prev.get("vid_path") and Path(same_scene_prev["vid_path"]).is_file():
                auto_ref_dir = work_dir / "continuity_cache"
                auto_ref_dir.mkdir(parents=True, exist_ok=True)
                auto_ref_png = auto_ref_dir / f"auto_scene_{int(chunk['scene_index'])}_from_{int(same_scene_prev['chunk_index']):04d}.png"
                extracted = await asyncio.to_thread(media.extract_last_frame, Path(same_scene_prev["vid_path"]), auto_ref_png)
                look_ref = {
                    "path": extracted,
                    "chunk_index": int(same_scene_prev["chunk_index"]),
                    "lighting_hint": (same_scene_prev.get("lighting_and_setting") or "").strip(),
                }
                auto_color_match = True

        # Guard: Never inject previous-shot continuity (e.g. outdoor sky/face lighting) or auto color-matching
        # onto an isolated green-screen / chroma-key asset render!
        _is_chroma_backdrop = any(
            k in (pos_prompt or "").lower()
            for k in ("green screen", "greenscreen", "chroma backdrop", "chroma key", "#00ff00", "0x00ff00", "blue screen")
        )
        if _is_chroma_backdrop or bool(vid_params.get("ignore_source", False)):
            look_ref = None
            auto_color_match = False

        if look_ref:
            ref_idx = look_ref["chunk_index"]
            hint = f" ({look_ref['lighting_hint']})" if look_ref.get("lighting_hint") else ""
            pos_prompt = (
                pos_prompt.strip()
                + f" Maintain seamless shot-to-shot visual continuity with reference Chunk #{ref_idx:04d}{hint}: "
                "match exact lighting, color grading, atmosphere, material textures, and film grain while keeping this shot's exact camera angle and motion."
            )

        # Stage D: Prepend Character LoRA triggers for video generation if configured
        missing_vtrigs = [t for t in vid_lora_triggers if t.lower() not in pos_prompt.lower()]
        if missing_vtrigs:
            pos_prompt = ", ".join(missing_vtrigs) + ", " + pos_prompt

        # Character-Bound Transformation Beats (v0.9.5 / v0.9.7 directional):
        # Preserve pre-beat base prompts so Bidirectional Bridge can prompt Forward (alternate_to_primary)
        # and Reverse (primary_to_alternate) sub-passes in their true temporal direction!
        base_pos_prompt = pos_prompt
        base_neg_prompt = neg_prompt

        def _apply_transform_beats(
            b_pos: str,
            b_neg: str,
            beats_obj: Optional[Dict[str, Any]],
            *,
            allow_pos: bool,
        ) -> Tuple[str, str]:
            p_out, n_out = b_pos, b_neg
            if not beats_obj:
                return p_out, n_out
            tb_prompt = beats_obj.get("prompt_block") or ""
            tb_neg = beats_obj.get("anti_morph_negatives") or ""
            if tb_prompt and allow_pos:
                if tb_prompt.lower() not in p_out.lower():
                    p_out = f"{p_out.strip()} {tb_prompt}".strip()
            if tb_neg:
                existing_neg_low = n_out.lower()
                missing_negs = [
                    part.strip()
                    for part in tb_neg.split(",")
                    if part.strip() and part.strip().lower() not in existing_neg_low
                ]
                if missing_negs:
                    n_out = f"{', '.join(missing_negs)}, {n_out.strip()}".strip(", ")
            return p_out, n_out

        char_transform_beats = None
        char_transform_beats_rev = None
        inject_tbeats_pref = vid_params.get("inject_transformation_beats")
        allow_pos_tbeats = (not chunk.get("video_prompt_override")) or (inject_tbeats_pref is True)
        if inject_tbeats_pref is not False:
            has_end_anc = bool(flf_asset and Path(flf_asset["file_path"]).is_file())
            with db.db_conn() as conn:
                char_transform_beats = characters_service.resolve_chunk_transformation_beats(
                    conn,
                    chunk_id,
                    has_end_anchor=has_end_anc,
                    reverse_pass=reverse_pass,
                )
                if has_end_anc and not reverse_pass:
                    char_transform_beats_rev = characters_service.resolve_chunk_transformation_beats(
                        conn,
                        chunk_id,
                        has_end_anchor=True,
                        reverse_pass=True,
                    )
        pos_prompt, neg_prompt = _apply_transform_beats(
            base_pos_prompt, base_neg_prompt, char_transform_beats, allow_pos=allow_pos_tbeats
        )

        # Optional Auto-Routed Calibration Preset prompt/neg appendices
        ar_pos = str(payload.get("auto_route_prompt_append") or "").strip()
        ar_neg = str(payload.get("auto_route_neg_append") or "").strip()
        if ar_pos and ar_pos.lower() not in pos_prompt.lower():
            pos_prompt = f"{pos_prompt.strip()} {ar_pos}".strip()
        if ar_neg and ar_neg.lower() not in neg_prompt.lower():
            neg_prompt = f"{ar_neg}, {neg_prompt.strip()}".strip(", ")

        # Smart Auto-Rule #2: Auto Start+End Anchors only for genuinely long chunks (>65f / ~4s) or mid-chunk entrances
        raw_anchor_mode = str(vid_params.get("anchor_mode") or ("auto" if smart_auto_rules else "start_only")).strip().lower()
        if raw_anchor_mode == "auto":
            has_mid_ent = bool(
                db.parse_json_col((vid_analysis_row or {}).get("mid_chunk_entrances_json"), [])
            )
            # Reverse frame zero already owns the end; don't generate a competing
            # automatic end guide (which LTX would clamp onto reverse frame one).
            anchor_mode = 'start_end' if not use_active_end and (orig_n > 65 or has_mid_ent) else 'start_only'
        else:
            anchor_mode = raw_anchor_mode
        anchor_strength = float(vid_params.get("anchor_strength", 0.75))
        chained_anchors: Dict[str, Dict[str, Any]] = {}
        if (anchor_mode in ("start_end", "start_mid_end") and not flf_asset
                and not (reverse_pass and model_id == 'minimax_h3')):
            chained_anchors = await self._ensure_chained_anchor_keyframes(
                proj, chunk, ref_kf_path, anchor_mode, job["id"], reverse=reverse_pass,
            )

        # Milestone E + Unified Render Clip (Auto) Router:
        # Auto stays on diffusion; only explicit Flow-VFX routing may choose CPU warping.
        remote_comfy_vid = str((f_cfg_vid.get("hardware") or {}).get("remote_comfy_url") or "").strip()

        # Dynamic plate budget for Local Flow-VFX v3: short shots need 2 plates;
        # medium shots get up to 4; long multi-state VFX shots (>95f) get up to 6.
        auto_flow_max_keys = 6 if orig_n > 95 else (4 if orig_n > 48 else 2)

        if (
            render_mode == "local_flow_vfx"
            or (vid_slot == "local_cpu_flow" and not explicit_model_forced)
            or str(model_id) == "local_cpu_flow"
        ):
            return await self._run_local_vfx_job(
                {
                    **job,
                    "payload_json": json.dumps({
                        "model_id": "flux2_dev",
                        "max_keys": int(vid_params.get("max_keys") or auto_flow_max_keys),
                        "reuse_active_keyframe": True,
                    }),
                }
            )

        eff_cloud_prov: Optional[str] = None
        if str(model_id or "").startswith("cloud_"):
            eff_cloud_prov = str(model_id).replace("cloud_", "")
        elif vid_slot in ("fal", "replicate", "wavespeed") and not explicit_model_forced:
            eff_cloud_prov = vid_slot

        if eff_cloud_prov:
            prov_label = "Gemini Omni 1.2 Flash" if eff_cloud_prov == "gemini_omni" else eff_cloud_prov
            self._mark_job(
                job["id"],
                progress_current=0,
                progress_total=2,
                stage_label=f"{prov_label} Render #{cidx:04d}...",
            )
            await self._broadcast_job(job["id"])
            out_dir_c = work_dir / "rendered_clips" / f"chunk_{cidx:04d}"
            out_dir_c.mkdir(parents=True, exist_ok=True)
            raw_cloud_mp4 = out_dir_c / f"take_{next_version:03d}_cloud_raw.tmp.mp4"
            dst_mp4_c = out_dir_c / f"take_{next_version:03d}.mp4"

            # Optional End Frame (FLF2V override or chained end anchor) & Character Sheets for Gemini Omni
            cloud_end_frame: Optional[Path] = None
            if flf_asset and Path(flf_asset["file_path"]).is_file():
                cloud_end_frame = Path(flf_asset["file_path"])
            elif chained_anchors.get("end") and Path(chained_anchors["end"]["path"]).is_file():
                cloud_end_frame = Path(chained_anchors["end"]["path"])

            cloud_ref_images: List[Path] = []
            if eff_cloud_prov == "gemini_omni":
                with db.db_conn() as conn:
                    sh_rows = conn.execute(
                        """
                        SELECT a.file_path FROM chunk_character_sheets ccs
                        JOIN assets a ON a.id = ccs.asset_id
                        WHERE ccs.chunk_id = ?
                        ORDER BY ccs.slot ASC LIMIT 3
                        """,
                        (chunk_id,),
                    ).fetchall()
                for sr in sh_rows:
                    sp = Path(sr["file_path"])
                    if sp.is_file():
                        cloud_ref_images.append(sp)

            try:
                c_res = await frontier.run_cloud_video_slot(
                    provider=eff_cloud_prov,
                    prompt=pos_prompt,
                    output_path=raw_cloud_mp4,
                    keyframe_image_path=ref_kf_path,
                    end_frame_image_path=cloud_end_frame,
                    ref_image_paths=cloud_ref_images,
                    source_video_path=src_clip,
                    num_frames=orig_n if eff_cloud_prov == "gemini_omni" else wan_n,
                    fps=eff_fps,
                    width=width,
                    height=height,
                    omni_mode=str(vid_params.get("omni_mode") or "first_frame"),
                    project_id=project_id,
                    job_id=job["id"],
                    is_automation=False,
                )
                self._mark_job(job["id"], progress_current=1, progress_total=2, stage_label="Finalizing cloud clip & muxing episode audio...")
                await self._broadcast_job(job["id"])
                source_ep_c = Path(proj["source_video_path"]) if proj.get("source_video_path") else None
                await asyncio.to_thread(
                    media.finalize_rendered_chunk,
                    raw_cloud_mp4,
                    source_ep_c,
                    float(chunk["start_sec"]),
                    float(chunk["duration_sec"]),
                    orig_n,
                    width,
                    height,
                    eff_fps,
                    dst_mp4_c,
                    16,
                    look_ref["path"] if look_ref else None,
                    0.35,
                    True,
                    str(proj.get("color_match_method") or config.DEFAULT_COLOR_MATCH_METHOD),
                    src_clip,
                )
            finally:
                raw_cloud_mp4.unlink(missing_ok=True)

            take_id_c = db.new_id("vdt")
            with db.db_conn() as conn:
                conn.execute("UPDATE video_takes SET is_active = 0 WHERE chunk_id = ?", (chunk_id,))
                conn.execute(
                    """
                    INSERT INTO video_takes (
                        id, chunk_id, version, model_id, file_path, keyframe_take_id,
                        prompt_used, neg_prompt_used, params_json, is_favorite, is_active, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 1, ?)
                    """,
                    (
                        take_id_c,
                        chunk_id,
                        next_version,
                        f"cloud_{eff_cloud_prov}",
                        str(dst_mp4_c),
                        kf_take_id,
                        pos_prompt,
                        neg_prompt,
                        json.dumps({"provider": eff_cloud_prov, "model_used": c_res["model_used"]}),
                        db.utc_now(),
                    ),
                )
                conn.execute("UPDATE chunks SET continuity_stale = 0 WHERE id = ?", (chunk_id,))
            await self.ws_hub.broadcast("chunk_updated", {"project_id": project_id, "chunk_id": chunk_id})
            return take_id_c

        comfy_url = (
            remote_comfy_vid
            if (vid_slot == "remote_comfy" and remote_comfy_vid)
            else (proj.get("comfy_url") or config.DEFAULT_COMFY_URL)
        )
        self._current_comfy_url = comfy_url
        client = ComfyClient(comfy_url)
        keep_warm = bool(pipe_cfg.get("keep_flux_ltx_warm", True))

        staged: List[Path] = []
        handed_off = False
        try:
            tag = f"{project_id}_{cidx:04d}_{job['id']}"
            seed = int(vid_params.get("seed", 42 + cidx + next_version * 17))
            # Never reuse old timestamp-resampled guides or opposite-direction controls.
            grid = 'indexed_rev' if reverse_pass else 'indexed_fwd'
            padded_cache_dir = work_dir / 'padded_cache' / grid
            control_cache_dir = work_dir / 'control_maps' / grid
            control_cache_dir.mkdir(parents=True, exist_ok=True)
            avail_nodes = await client.get_available_nodes()
            eff_control_mode = str(
                vid_params.get("control_mode")
                or chunk.get("control_mode")
                or proj.get("control_mode")
                or config.DEFAULT_CONTROL_MODE
            ).strip().lower()
            cw_pref = str(vid_params.get("context_windows") or "auto").strip().lower()

            if model_id == "wan22_vace":
                steps = int(vid_params.get("steps", 20))
                high_end_step = int(vid_params.get("high_end_step", 10))
                wan_shift = float(vid_params.get("wan_shift", 8.0))
                cfg = float(vid_params.get("cfg", 5.0))
                vace_strength = float(vid_params.get("vace_strength", 0.80))
                canny_low = float(vid_params.get("canny_low", 0.24))
                canny_high = float(vid_params.get("canny_high", 0.55))
                pin_frame0 = bool(vid_params.get("pin_frame0", True))
                # Smart Auto-Rule #3: Frame-0 Safety — never hard-pin a non-zero offset keyframe onto frame 0
                if smart_auto_rules and pin_frame0 and not chained_from_prev and not reverse_pass and int(chunk.get("keyframe_frame_offset") or 0) > 0:
                    pin_frame0 = False
                stabilize_exposure = bool(vid_params.get("stabilize_exposure", True))

                if flf_asset and Path(flf_asset["file_path"]).is_file():
                    await self._ensure_model_loaded(client, model_id, job["id"], keep_flux_ltx_warm=keep_warm)
                    use_bidir = bool(vid_params.get("bidirectional_bridge", False)) and orig_n >= 12
                    if use_bidir:
                        bridge_ratio = max(0.18, min(0.70, float(vid_params.get("bridge_ratio", 0.38))))
                        use_bridge_mg = bool(vid_params.get("flf2v_motion_guide", False))
                        norm_lat_start = bool(
                            vid_params.get("normalize_latent_start", stabilize_exposure)
                            and ("NormalizeVideoLatentStart" in avail_nodes)
                        )
                        wan_cw = cw_pref if ("WanContextWindowsManual" in avail_nodes) else "off"

                        # Build direction-matched prompts: Forward pass uses alternate_to_primary;
                        # Reverse pass (which runs backwards in time from End -> Start!) uses
                        # primary_to_alternate (or explicit reverse_prompt_override) so text matches motion!
                        rev_pos_override = str(vid_params.get("reverse_prompt_override") or "").strip()
                        if rev_pos_override:
                            rev_pos_prompt, rev_neg_prompt = _apply_transform_beats(
                                rev_pos_override, base_neg_prompt, char_transform_beats_rev, allow_pos=False
                            )
                        elif char_transform_beats_rev:
                            rev_pos_prompt, rev_neg_prompt = _apply_transform_beats(
                                base_pos_prompt, base_neg_prompt, char_transform_beats_rev, allow_pos=allow_pos_tbeats
                            )
                            if ar_pos and ar_pos.lower() not in rev_pos_prompt.lower():
                                rev_pos_prompt = f"{rev_pos_prompt.strip()} {ar_pos}".strip()
                            if ar_neg and ar_neg.lower() not in rev_neg_prompt.lower():
                                rev_neg_prompt = f"{ar_neg}, {rev_neg_prompt.strip()}".strip(", ")
                        else:
                            rev_pos_prompt, rev_neg_prompt = pos_prompt, neg_prompt

                        async def _run_sub_pass(
                            pass_label: str,
                            is_rev: bool,
                            kf_img: Path,
                            sub_tag: str,
                            sub_pos: str,
                            sub_neg: str,
                        ) -> Tuple[Path, Path, bool]:
                            self._mark_job(job["id"], stage_label=pass_label)
                            await self._broadcast_job(job["id"])
                            p_clip = padded_cache_dir / f"chunk_{chunk_id}_wan_{width}x{height}_{orig_n}f{'_rev' if is_rev else ''}.mp4"
                            if not p_clip.is_file():
                                await asyncio.to_thread(
                                    media.prepare_wan_padded_clip, src_clip, p_clip, width, height, eff_fps, orig_n,
                                    reverse=is_rev,
                                )
                            c_vid, c_pre, _ = await self._prepare_control_video_smart(
                                client, job["id"], p_clip, control_cache_dir, cidx, eff_control_mode, eff_fps, canny_low, canny_high,
                            )
                            v_rel = client.stage_input_file(c_vid, f"videepo_stage/{tag}_{sub_tag}_pad.mp4")
                            r_rel = client.stage_input_file(kf_img, f"videepo_stage/{tag}_{sub_tag}_ref.png")
                            staged.extend([client.input_dir / v_rel, client.input_dir / r_rel])
                            sub_graph = workflows.build_wan_vace_workflow(
                                input_video_rel=v_rel,
                                ref_image_rel=r_rel,
                                output_prefix=f"videepo_stage/{tag}_{sub_tag}_clip",
                                pos_prompt=sub_pos,
                                neg_prompt=sub_neg,
                                width=width,
                                height=height,
                                wan_length=wan_n,
                                fps=eff_fps,
                                vace_strength=min(0.82, vace_strength),
                                canny_low=canny_low,
                                canny_high=canny_high,
                                steps=steps,
                                high_end_step=high_end_step,
                                wan_shift=wan_shift,
                                cfg=cfg,
                                seed=seed + (101 if is_rev else 0),
                                pin_frame0=True,
                                char_loras=video_loras or None,
                                control_video_is_precomputed=c_pre,
                                context_windows=wan_cw,
                                normalize_latent_start=norm_lat_start,
                            )

                            async def _sub_prog(val: int, mx: int, lbl: str) -> None:
                                self._mark_job(job["id"], progress_current=val, progress_total=mx, stage_label=f"{pass_label}: {lbl}")
                                await self._broadcast_job(job["id"])

                            async def _sub_pid(pid: str) -> None:
                                self._mark_job(job["id"], comfy_prompt_id=pid)
                                await self._broadcast_job(job["id"])

                            sub_entry = await self._queue_and_wait_with_oom_retry(
                                client,
                                sub_graph,
                                model_id,
                                job["id"],
                                on_progress=_sub_prog,
                                on_prompt_id=_sub_pid,
                            )
                            sub_out = (sub_entry.get("outputs") or {}).get("19") or {}
                            sub_files = sub_out.get("images") or sub_out.get("videos") or []
                            if not sub_files:
                                raise RuntimeError(f"Bidirectional {sub_tag} pass produced no video output")
                            dl_path = control_cache_dir / f"{tag}_{sub_tag}_raw.mp4"
                            out_path = (
                                await client.fetch_output_file_async(sub_files[0], dl_path)
                                if client.is_remote()
                                else client.resolve_output_file(sub_files[0])
                            )
                            if client.is_remote() and dl_path.is_file():
                                staged.append(dl_path)
                            if is_rev:
                                restored = control_cache_dir / f"{tag}_{sub_tag}_chrono.mp4"
                                staged.append(restored)
                                await asyncio.to_thread(media.write_frame_grid, out_path, restored, orig_n, eff_fps, reverse=True)
                                return restored, c_vid, c_pre
                            return out_path, c_vid, c_pre

                        fwd_mp4, fwd_c_vid, fwd_c_pre = await _run_sub_pass(
                            "Bidirectional Pass 1/3 (Forward)", False, ref_kf_path, "bidir_fwd", pos_prompt, neg_prompt
                        )
                        rev_mp4, _, _ = await _run_sub_pass(
                            "Bidirectional Pass 2/3 (Reverse)", True, Path(flf_asset["file_path"]), "bidir_rev", rev_pos_prompt, rev_neg_prompt
                        )
                        self._mark_job(job["id"], stage_label="Bidirectional Pass 3/3 (VACE Mid-Bridge)...")
                        await self._broadcast_job(job["id"])
                        fwd_rel = client.stage_input_file(fwd_mp4, f"videepo_stage/{tag}_bidir_fwd.mp4")
                        rev_rel = client.stage_input_file(rev_mp4, f"videepo_stage/{tag}_bidir_rev.mp4")
                        staged.extend([client.input_dir / fwd_rel, client.input_dir / rev_rel])
                        bridge_mg_rel: Optional[str] = None
                        if use_bridge_mg and fwd_c_vid.is_file():
                            bridge_mg_rel = client.stage_input_file(fwd_c_vid, f"videepo_stage/{tag}_bidir_mg.mp4")
                            staged.append(client.input_dir / bridge_mg_rel)
                        graph = workflows.build_wan_vace_bidirectional_bridge_workflow(
                            fwd_video_rel=fwd_rel,
                            rev_video_rel=rev_rel,
                            output_prefix=f"videepo_stage/{tag}_clip",
                            pos_prompt=pos_prompt,
                            neg_prompt=neg_prompt,
                            width=width,
                            height=height,
                            orig_frame_count=orig_n,
                            wan_length=wan_n,
                            bridge_ratio=bridge_ratio,
                            fps=eff_fps,
                            steps=steps,
                            high_end_step=high_end_step,
                            wan_shift=wan_shift,
                            cfg=cfg,
                            seed=seed + 202,
                            motion_guide_video_rel=bridge_mg_rel,
                            motion_guide_is_precomputed=fwd_c_pre,
                            canny_low=canny_low,
                            canny_high=canny_high,
                        )
                        reverse_pass = False
                        used_params = {
                            "mode": "bidirectional_bridge_motion_guided" if bridge_mg_rel else "bidirectional_bridge",
                            "bridge_ratio": bridge_ratio,
                            "control_mode": eff_control_mode,
                            "steps": steps,
                            "high_end_step": high_end_step,
                            "wan_shift": wan_shift,
                            "cfg": cfg,
                            "stabilize_exposure": stabilize_exposure,
                            "seed": seed,
                        }
                        if char_transform_beats:
                            used_params["transformation_beats_character"] = char_transform_beats["character_name"]
                            used_params["transformation_beats_direction"] = char_transform_beats["direction"]
                        if char_transform_beats_rev:
                            used_params["reverse_transformation_beats_direction"] = char_transform_beats_rev["direction"]
                    else:
                        first, last = ref_kf_path, Path(flf_asset['file_path'])
                        if reverse_pass:
                            first, last = last, first
                        use_motion_guide = bool(vid_params.get("flf2v_motion_guide", False))
                        use_mid_anchor = bool(vid_params.get("flf2v_use_mid_anchor", not use_motion_guide))
                        flf_vace_strength = float(vid_params.get("vace_strength", 1.0)) if "vace_strength" in vid_params else 1.0

                        mg_rel: Optional[str] = None
                        mg_precomputed = False
                        eff_mg_mode = ""
                        if use_motion_guide:
                            pad_clip_mg = padded_cache_dir / f"chunk_{chunk_id}_wan_{width}x{height}_{orig_n}f.mp4"
                            if not pad_clip_mg.is_file():
                                await asyncio.to_thread(
                                    media.prepare_wan_padded_clip, src_clip, pad_clip_mg, width, height, eff_fps, orig_n,
                                    reverse=reverse_pass,
                                )
                            mg_vid_path, mg_precomputed, eff_mg_mode = await self._prepare_control_video_smart(
                                client,
                                job["id"],
                                pad_clip_mg,
                                control_cache_dir,
                                cidx,
                                eff_control_mode,
                                eff_fps,
                                canny_low,
                                canny_high,
                            )
                            mg_rel = client.stage_input_file(mg_vid_path, f"videepo_stage/{tag}_flf_mg.mp4")
                            staged.append(client.input_dir / mg_rel)

                        start_rel = client.stage_input_file(first, f"videepo_stage/{tag}_flf_start.png")
                        end_rel = client.stage_input_file(last, f"videepo_stage/{tag}_flf_end.png")
                        staged.extend([client.input_dir / start_rel, client.input_dir / end_rel])
                        mid_rel: Optional[str] = None
                        mid_fidx: Optional[int] = None
                        if use_mid_anchor and flf_mid_asset and Path(flf_mid_asset["file_path"]).is_file():
                            raw_mid_idx = chunk.get("flf2v_mid_frame_idx")
                            mid_idx_val = int(raw_mid_idx) if raw_mid_idx is not None else max(1, orig_n // 2)
                            mid_idx_val = max(1, min(max(1, orig_n - 2), mid_idx_val))
                            if reverse_pass:
                                mid_idx_val = max(1, min(max(1, orig_n - 2), (orig_n - 1) - mid_idx_val))
                            if workflows.compute_wan_vace_3anchor_spans(orig_n, wan_n, mid_idx_val) is not None:
                                mid_rel = client.stage_input_file(
                                    Path(flf_mid_asset["file_path"]), f"videepo_stage/{tag}_flf_mid.png"
                                )
                                staged.append(client.input_dir / mid_rel)
                                mid_fidx = mid_idx_val
                        graph = workflows.build_wan_vace_flf2v_workflow(
                            start_image_rel=start_rel,
                            end_image_rel=end_rel,
                            output_prefix=f"videepo_stage/{tag}_clip",
                            pos_prompt=pos_prompt,
                            neg_prompt=neg_prompt,
                            width=width,
                            height=height,
                            orig_frame_count=orig_n,
                            wan_length=wan_n,
                            fps=eff_fps,
                            steps=steps,
                            high_end_step=high_end_step,
                            wan_shift=wan_shift,
                            cfg=cfg,
                            seed=seed,
                            mid_image_rel=mid_rel,
                            mid_frame_idx=mid_fidx,
                            motion_guide_video_rel=mg_rel,
                            motion_guide_is_precomputed=mg_precomputed,
                            canny_low=canny_low,
                            canny_high=canny_high,
                            vace_strength=flf_vace_strength,
                        )
                        flf_mode = (
                            "flf2v_3anchor_motion_guided"
                            if (mid_rel and mg_rel)
                            else ("flf2v_motion_guided" if mg_rel else ("flf2v_3anchor" if mid_rel else "flf2v"))
                        )
                        used_params = {
                            "mode": flf_mode,
                            "steps": steps,
                            "high_end_step": high_end_step,
                            "wan_shift": wan_shift,
                            "cfg": cfg,
                            "vace_strength": flf_vace_strength,
                            "stabilize_exposure": stabilize_exposure,
                            "seed": seed,
                        }
                        if mg_rel:
                            used_params["control_mode"] = eff_mg_mode if mg_precomputed else "canny"
                            used_params["canny_low"] = canny_low
                            used_params["canny_high"] = canny_high
                        if mid_rel and flf_mid_asset:
                            used_params["flf2v_mid_asset_id"] = flf_mid_asset["id"]
                            used_params["flf2v_mid_frame_idx"] = mid_fidx
                        if char_transform_beats:
                            used_params["transformation_beats_character"] = char_transform_beats["character_name"]
                            used_params["transformation_beats_direction"] = char_transform_beats["direction"]
                else:
                    pad_clip = padded_cache_dir / f"chunk_{chunk_id}_wan_{width}x{height}_{orig_n}f.mp4"
                    if not pad_clip.is_file():
                        await asyncio.to_thread(
                            media.prepare_wan_padded_clip, src_clip, pad_clip, width, height, eff_fps, orig_n,
                            reverse=reverse_pass,
                        )
                    ctrl_vid_path, ctrl_precomputed, eff_ctrl_used = await self._prepare_control_video_smart(
                        client,
                        job["id"],
                        pad_clip,
                        control_cache_dir,
                        cidx,
                        eff_control_mode,
                        eff_fps,
                        canny_low,
                        canny_high,
                    )
                    await self._ensure_model_loaded(client, model_id, job["id"], keep_flux_ltx_warm=keep_warm)
                    vid_rel = client.stage_input_file(ctrl_vid_path, f"videepo_stage/{tag}_wan_pad.mp4")
                    ref_rel = client.stage_input_file(ref_kf_path, f"videepo_stage/{tag}_ref.png")
                    staged.extend([client.input_dir / vid_rel, client.input_dir / ref_rel])
                    extra_rel = None
                    extra_strength = 0.55
                    if extra_ref_asset and Path(extra_ref_asset["file_path"]).is_file():
                        extra_rel = client.stage_input_file(Path(extra_ref_asset["file_path"]), f"videepo_stage/{tag}_extra.png")
                        staged.append(client.input_dir / extra_rel)
                    elif chained_anchors.get("end") and Path(chained_anchors["end"]["path"]).is_file():
                        extra_rel = client.stage_input_file(Path(chained_anchors["end"]["path"]), f"videepo_stage/{tag}_end_anchor.png")
                        staged.append(client.input_dir / extra_rel)
                        extra_strength = min(0.75, max(0.45, anchor_strength))
                    elif look_ref:
                        extra_rel = client.stage_input_file(look_ref["path"], f"videepo_stage/{tag}_look_extra.png")
                        staged.append(client.input_dir / extra_rel)
                        extra_strength = 0.45

                    norm_lat_start = bool(
                        vid_params.get("normalize_latent_start", stabilize_exposure)
                        and ("NormalizeVideoLatentStart" in avail_nodes)
                    )
                    wan_cw = cw_pref if ("WanContextWindowsManual" in avail_nodes) else "off"
                    graph = workflows.build_wan_vace_workflow(
                        input_video_rel=vid_rel,
                        ref_image_rel=ref_rel,
                        output_prefix=f"videepo_stage/{tag}_clip",
                        pos_prompt=pos_prompt,
                        neg_prompt=neg_prompt,
                        width=width,
                        height=height,
                        wan_length=wan_n,
                        fps=eff_fps,
                        vace_strength=vace_strength,
                        canny_low=canny_low,
                        canny_high=canny_high,
                        steps=steps,
                        high_end_step=high_end_step,
                        wan_shift=wan_shift,
                        cfg=cfg,
                        seed=seed,
                        pin_frame0=pin_frame0,
                        extra_ref_image_rel=extra_rel,
                        extra_ref_strength=extra_strength,
                        char_loras=video_loras or None,
                        control_video_is_precomputed=ctrl_precomputed,
                        context_windows=wan_cw,
                        normalize_latent_start=norm_lat_start,
                    )
                    used_params = {
                        "steps": steps,
                        "high_end_step": high_end_step,
                        "wan_shift": wan_shift,
                        "cfg": cfg,
                        "vace_strength": vace_strength,
                        "canny_low": canny_low,
                        "canny_high": canny_high,
                        "control_mode": eff_ctrl_used if ctrl_precomputed else "canny",
                        "context_windows": wan_cw,
                        "pin_frame0": pin_frame0,
                        "stabilize_exposure": stabilize_exposure,
                        "normalize_latent_start": norm_lat_start,
                        "seed": seed,
                    }
                used_params['reverse_pass'] = reverse_pass
                save_node_id = "19"
            elif model_id == "minimax_h3":
                if avail_nodes and ("MiniMaxH3ReferenceToVideo" not in avail_nodes or "MiniMaxH3AddGuide" not in avail_nodes):
                    raise RuntimeError(
                        "MiniMax H3 native core nodes (MiniMaxH3ReferenceToVideo / MiniMaxH3AddGuide) "
                        "are not available in this ComfyUI instance (requires ComfyUI >= 0.37.0)."
                    )

                def _resolve_asset_file(raw_p: Any) -> Optional[Path]:
                    if not raw_p:
                        return None
                    cand = Path(str(raw_p))
                    if cand.is_file():
                        return cand
                    resolved = config.resolve_storage_path(str(raw_p))
                    return resolved if (resolved and resolved.is_file()) else None

                # Collect optional multi-beat transformation anchors (Early/Mid/End transition beats)
                # in chronological order for Qwen3-VL <Picture 2>..<Picture N> conditioning.
                h3_extra_entries: List[Tuple[int, Path, str, str]] = []
                used_extra_asset_ids: List[str] = []
                if not reverse_pass:
                    raw_extra_specs: List[Dict[str, Any]] = []
                    for item in (vid_params.get("extra_ref_anchors") or []):
                        if isinstance(item, dict) and item.get("asset_id"):
                            raw_extra_specs.append(item)
                    for aid in (vid_params.get("extra_ref_asset_ids") or []):
                        if isinstance(aid, str) and aid.strip():
                            raw_extra_specs.append({"asset_id": aid.strip()})
                    if raw_extra_specs:
                        with db.db_conn() as _h3ac:
                            for e_idx, spec in enumerate(raw_extra_specs[:6]):
                                aid = str(spec.get("asset_id") or "").strip()
                                if not aid:
                                    continue
                                arow = db.row_to_dict(
                                    _h3ac.execute(
                                        "SELECT id, name, file_path FROM assets WHERE id = ? AND project_id = ?",
                                        (aid, project_id),
                                    ).fetchone()
                                )
                                ap = _resolve_asset_file(arow.get("file_path")) if arow else None
                                if ap:
                                    f_hint = spec.get("frame_idx")
                                    sort_f = int(f_hint) if f_hint is not None else max(1, int(round((e_idx + 1) * orig_n / (len(raw_extra_specs) + 2))))
                                    lbl = str(spec.get("label") or "").strip()
                                    if not lbl:
                                        lbl = f"intermediate transformation beat near Frame {sort_f}"
                                    else:
                                        lbl = f"{lbl} (around Frame {sort_f})" if f_hint is not None else lbl
                                    h3_extra_entries.append((sort_f, ap, aid, lbl))
                                    used_extra_asset_ids.append(aid)

                h3_mid_path = _resolve_asset_file(flf_mid_asset.get("file_path")) if (not reverse_pass and flf_mid_asset) else None
                h3_end_path = _resolve_asset_file(flf_asset.get("file_path")) if flf_asset else None
                if not h3_end_path and not reverse_pass and chained_anchors.get("end"):
                    h3_end_path = _resolve_asset_file(chained_anchors["end"].get("path"))

                has_multi_anchor = (not reverse_pass) and bool(h3_end_path or h3_mid_path or h3_extra_entries)
                h3_mode, h3_steps, h3_use_sheets = workflows.select_minimax_h3_transformation_defaults(
                    vid_params,
                    has_multi_anchor=has_multi_anchor,
                    has_end_anchor=bool(h3_end_path and not reverse_pass),
                    reverse_pass=reverse_pass,
                )
                h3_turbo_lora = workflows.resolve_minimax_h3_turbo_lora(vid_params.get("turbo_lora"))
                h3_quality_lora = str(vid_params.get("quality_lora") or "none").strip()
                h3_quality_lora_strength = float(vid_params.get("quality_lora_strength", 0.45))
                default_shift_v = 10.0 if h3_turbo_lora == "lightx2v_silver_8s" else 12.0
                raw_shift_v = vid_params.get("shift_video")
                h3_shift_video = float(raw_shift_v) if raw_shift_v is not None else default_shift_v
                # Preserve automatic Shift 10.0 when legacy saved chunk params carry shift_video=12.0 without explicit turbo_lora
                if raw_shift_v is not None and "turbo_lora" not in vid_params and h3_turbo_lora == "lightx2v_silver_8s" and abs(h3_shift_video - 12.0) < 1e-6:
                    h3_shift_video = 10.0
                h3_shift_audio = float(vid_params.get("shift_audio", 3.0))
                h3_lora_strength = float(vid_params.get("task_lora_strength", 1.0))
                h3_ref_size = "max" if str(vid_params.get("ref_image_size") or "match").strip().lower() == "max" else "match"
                h3_lms_repair = bool(vid_params.get("lms_repair_pass", False))
                h3_mp = float(vid_params.get("megapixels", 0.65))
                h3_w, h3_h = media.compute_h3_dims(width, height, h3_mp)
                h3_n = media.next_h3_17n_plus_5(orig_n)
                stabilize_exposure = bool(vid_params.get("stabilize_exposure", False))

                h3_tile_max = max(56, int(vid_params.get("tile_max_frames", 124)))
                h3_tile_overlap = max(5, int(vid_params.get("tile_overlap_frames", 22)))
                has_mid_or_extra = (not reverse_pass) and bool(h3_mid_path or h3_extra_entries)
                raw_auto_tile = vid_params.get("auto_tile")
                if raw_auto_tile is None:
                    # Auto-tile ultra-long (>192f) shots automatically while preserving canonical single-pass <=183f behavior unless opted in
                    use_h3_tiling = (not has_mid_or_extra) and (orig_n > 192)
                else:
                    use_h3_tiling = bool(raw_auto_tile) and (not has_mid_or_extra) and (orig_n > h3_tile_max)
                h3_windows = (
                    media.plan_h3_windows(orig_n, window_max=h3_tile_max, overlap=h3_tile_overlap)
                    if use_h3_tiling
                    else [(0, orig_n)]
                )
                explicit_h3_mode = str(vid_params.get("h3_mode") or "").strip().lower()
                if len(h3_windows) > 1 and explicit_h3_mode not in ("ffp", "motion_transfer", "style_transfer", "fun_control"):
                    # Non-transformation auto-tiled long shots (>124f) must default to 1:1 pixel-aligned FFP
                    # rather than flipping into loose motion_transfer just because a continuity end-anchor exists.
                    h3_mode = "ffp"
                    if vid_params.get("use_char_sheets") is None:
                        h3_use_sheets = True

                h3_partial_plan: Optional[Dict[str, Any]] = None
                if otio_partial_cov is not None and otio_partial_mp4 is not None and not has_mid_or_extra:
                    h3_windows = []
                    h3_partial_plan = {
                        "existing_mp4": otio_partial_mp4,
                        "covered_local_range": list(otio_partial_cov["covered_local_range"]),
                        "take_trim_offset": int(otio_partial_cov["take_trim_offset"]),
                        "covered_frames": int(otio_partial_cov["covered_frames"]),
                        "source_take_id": otio_partial_cov["take_id"],
                        "tile_max": h3_tile_max,
                        "overlap": h3_tile_overlap,
                        "h3_w": h3_w,
                        "h3_h": h3_h,
                        "h3_steps": h3_steps,
                        "h3_shift_video": h3_shift_video,
                        "h3_shift_audio": h3_shift_audio,
                        "h3_lora_strength": h3_lora_strength,
                        "h3_turbo_lora": h3_turbo_lora,
                        "h3_quality_lora": h3_quality_lora,
                        "h3_quality_lora_strength": h3_quality_lora_strength,
                        "h3_ref_size": h3_ref_size,
                        "pos_prompt": pos_prompt,
                        "canny_low": float(vid_params.get("canny_low", 0.18)),
                        "canny_high": float(vid_params.get("canny_high", 0.45)),
                    }

                rev_suffix = "_rev" if reverse_pass else ""
                vid_rel = ""
                if len(h3_windows) == 1:
                    pad_clip = padded_cache_dir / f"chunk_{chunk_id}_h3_{h3_w}x{h3_h}_{orig_n}f{rev_suffix}.mp4"
                    if not pad_clip.is_file():
                        await asyncio.to_thread(
                            media.prepare_h3_padded_clip, src_clip, pad_clip, h3_w, h3_h, orig_n,
                            reverse=reverse_pass,
                        )

                eff_h3_ref_path = (
                    h3_end_path
                    if (reverse_pass and h3_end_path)
                    else ref_kf_path
                )
                await self._ensure_model_loaded(client, model_id, job["id"], keep_flux_ltx_warm=False)
                if len(h3_windows) == 1:
                    vid_rel = client.stage_input_file(pad_clip, f"videepo_stage/{tag}_h3_pad.mp4")
                    staged.append(client.input_dir / vid_rel)
                ref_rel = client.stage_input_file(eff_h3_ref_path, f"videepo_stage/{tag}_ref.png")
                staged.append(client.input_dir / ref_rel)
                h3_ref_rels: List[str] = [ref_rel]
                seen_ref_paths: Set[Path] = {eff_h3_ref_path.resolve()}
                h3_anchor_descriptions: List[str] = []
                attached_mid_asset_id: Optional[str] = None
                attached_end_asset_id: Optional[str] = None
                attached_mid_fidx: Optional[int] = None

                if not reverse_pass and h3_mode != "style_transfer":
                    ordered_anchors: List[Tuple[int, Path, str, str]] = list(h3_extra_entries)
                    if h3_mid_path:
                        raw_mid_f = chunk.get("flf2v_mid_frame_idx")
                        mid_f = int(raw_mid_f) if raw_mid_f is not None else max(1, orig_n // 2)
                        mid_f = max(1, min(max(1, orig_n - 2), mid_f))
                        mid_guidance = ""
                        if isinstance(char_transform_beats, dict):
                            mid_guidance = str((char_transform_beats.get("beats") or {}).get("mid_anchor_guidance") or "").strip()
                        mid_lbl = (
                            f"the midpoint transformation beat around Frame {mid_f} ({mid_guidance})"
                            if mid_guidance
                            else f"the midpoint transformation beat pose around Frame {mid_f}"
                        )
                        ordered_anchors.append((mid_f, h3_mid_path, str(flf_mid_asset["id"]), mid_lbl))
                        attached_mid_asset_id = str(flf_mid_asset["id"])
                        attached_mid_fidx = mid_f
                    ordered_anchors.sort(key=lambda item: item[0])
                    if h3_end_path and len(h3_windows) == 1:
                        end_aid = str(flf_asset["id"]) if flf_asset else "chained_end"
                        ordered_anchors.append(
                            (
                                orig_n - 1,
                                h3_end_path,
                                end_aid,
                                f"the exact final frame at the end of the clip (Frame {orig_n - 1}); arrive cleanly at this exact silhouette, design, and lighting by the final frame",
                            )
                        )
                        if flf_asset:
                            attached_end_asset_id = str(flf_asset["id"])

                    for a_idx, (_, ap, _, desc_body) in enumerate(ordered_anchors):
                        if len(h3_ref_rels) >= 9:
                            break
                        resolved_ap = ap.resolve()
                        if resolved_ap in seen_ref_paths:
                            continue
                        seen_ref_paths.add(resolved_ap)
                        a_rel = client.stage_input_file(ap, f"videepo_stage/{tag}_h3_anc_{a_idx}.png")
                        staged.append(client.input_dir / a_rel)
                        h3_ref_rels.append(a_rel)
                        pic_num = len(h3_ref_rels)  # 1-indexed (<Picture 2>, <Picture 3>, ...)
                        h3_anchor_descriptions.append(f"<Picture {pic_num}> is {desc_body}")

                sheet_count = 0
                if h3_use_sheets and h3_mode != "style_transfer" and len(h3_ref_rels) < 9:
                    with db.db_conn() as _h3c:
                        _sheet_objs, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(
                            _h3c, chunk_id, style_profile_id=payload.get("style_profile_id")
                        )
                    max_sheets = min(3, 9 - len(h3_ref_rels))
                    for s_idx, sobj in enumerate((_sheet_objs or [])[:max_sheets]):
                        sp = config.resolve_storage_path(sobj.get("file_path")) if isinstance(sobj, dict) and sobj.get("file_path") else None
                        if sp and sp.is_file() and sp.resolve() not in seen_ref_paths:
                            seen_ref_paths.add(sp.resolve())
                            s_rel = client.stage_input_file(sp, f"videepo_stage/{tag}_sheet_{s_idx}.png")
                            staged.append(client.input_dir / s_rel)
                            h3_ref_rels.append(s_rel)
                            sheet_count += 1

                h3_prompt = workflows.format_minimax_h3_prompt(
                    pos_prompt,
                    h3_mode=h3_mode,
                    num_char_sheets=sheet_count,
                    reverse_pass=reverse_pass,
                    anchor_descriptions=h3_anchor_descriptions or None,
                )
                h3_attn = "comfy kitchen attention" if (not avail_nodes or "ModelAttentionBackend" in avail_nodes) else "pytorch attention"
                if h3_partial_plan is not None:
                    h3_partial_plan["h3_attn"] = h3_attn
                    h3_partial_plan["sheet_count"] = sheet_count
                    h3_partial_plan["sheet_rels"] = list(h3_ref_rels[1:])
                if len(h3_windows) > 1:
                    tile_final_end_rel: Optional[str] = None
                    tile_final_prompt = h3_prompt
                    if (
                        h3_end_path
                        and not reverse_pass
                        and h3_mode in ("motion_transfer", "fun_control")
                        and len(h3_ref_rels) < 9
                    ):
                        tile_final_end_rel = client.stage_input_file(h3_end_path, f"videepo_stage/{tag}_h3_final_end.png")
                        staged.append(client.input_dir / tile_final_end_rel)
                        if flf_asset:
                            attached_end_asset_id = str(flf_asset["id"])
                        final_win_len = int(h3_windows[-1][1]) - int(h3_windows[-1][0])
                        end_pic_num = len(h3_ref_rels) + 1
                        final_descs = [
                            *h3_anchor_descriptions,
                            f"<Picture {end_pic_num}> is the exact final frame at the end of this window (Frame {final_win_len - 1}); arrive cleanly at this exact silhouette, design, and lighting by the final frame",
                        ]
                        tile_final_prompt = workflows.format_minimax_h3_prompt(
                            pos_prompt,
                            h3_mode=h3_mode,
                            num_char_sheets=sheet_count,
                            reverse_pass=False,
                            anchor_descriptions=final_descs,
                        )
                    h3_tile_plan = {
                        "windows": h3_windows,
                        "overlap": h3_tile_overlap,
                        "use_prefix_guide": bool(vid_params.get("tile_prefix_guide", False)),
                        "h3_w": h3_w,
                        "h3_h": h3_h,
                        "h3_mode": h3_mode,
                        "h3_steps": h3_steps,
                        "h3_shift_video": h3_shift_video,
                        "h3_shift_audio": h3_shift_audio,
                        "h3_lora_strength": h3_lora_strength,
                        "h3_turbo_lora": h3_turbo_lora,
                        "h3_quality_lora": h3_quality_lora,
                        "h3_quality_lora_strength": h3_quality_lora_strength,
                        "h3_ref_size": h3_ref_size,
                        "h3_attn": h3_attn,
                        "h3_prompt": h3_prompt,
                        "final_end_rel": tile_final_end_rel,
                        "final_prompt": tile_final_prompt,
                        "base_ref_rels": list(h3_ref_rels),
                        "canny_low": float(vid_params.get("canny_low", 0.18)),
                        "canny_high": float(vid_params.get("canny_high", 0.45)),
                    }

                graph = (
                    {}
                    if h3_partial_plan is not None
                    else workflows.build_minimax_h3_workflow(
                        src_video_rel=vid_rel,
                        ref_image_rels=h3_ref_rels,
                        prompt_text=h3_prompt,
                        output_prefix=f"videepo_stage/{tag}_h3_clip",
                        width=h3_w,
                        height=h3_h,
                        h3_length=h3_n,
                        h3_mode=h3_mode,
                        steps=h3_steps,
                        shift_video=h3_shift_video,
                        shift_audio=h3_shift_audio,
                        task_lora_strength=h3_lora_strength,
                        turbo_lora=h3_turbo_lora,
                        quality_lora=h3_quality_lora,
                        quality_lora_strength=h3_quality_lora_strength,
                        ref_image_size=h3_ref_size,
                        seed=seed,
                        canny_low=float(vid_params.get("canny_low", 0.18)),
                        canny_high=float(vid_params.get("canny_high", 0.45)),
                        attention_backend=h3_attn,
                        reverse_pass=reverse_pass,
                    )
                )
                save_node_id = "30"
                used_params = {
                    "h3_mode": h3_mode,
                    "turbo_lora": h3_turbo_lora,
                    "steps": h3_steps,
                    "shift_video": h3_shift_video,
                    "shift_audio": h3_shift_audio,
                    "task_lora_strength": h3_lora_strength,
                    "quality_lora": h3_quality_lora,
                    "quality_lora_strength": h3_quality_lora_strength,
                    "ref_image_size": h3_ref_size,
                    "use_char_sheets": h3_use_sheets,
                    "char_sheets_attached": sheet_count,
                    "h3_ref_count": len(h3_ref_rels),
                    "lms_repair_pass": h3_lms_repair,
                    "reverse_pass": reverse_pass,
                    "megapixels": h3_mp,
                    "h3_dims": f"{h3_w}x{h3_h}",
                    "h3_length": h3_n,
                    "seed": seed,
                }
                if len(h3_windows) > 1:
                    used_params["auto_tiled"] = True
                    used_params["tile_windows"] = [list(w) for w in h3_windows]
                    used_params["tile_overlap"] = h3_tile_overlap
                if h3_partial_plan is not None:
                    used_params["otio_partial_extend"] = True
                    used_params["preserved_local_range"] = h3_partial_plan["covered_local_range"]
                    used_params["otio_source_take_id"] = h3_partial_plan["source_take_id"]
                if attached_mid_asset_id:
                    used_params["flf2v_mid_asset_id"] = attached_mid_asset_id
                    used_params["flf2v_mid_frame_idx"] = attached_mid_fidx
                if attached_end_asset_id:
                    used_params["flf2v_end_asset_id"] = attached_end_asset_id
                if used_extra_asset_ids:
                    used_params["extra_ref_asset_ids"] = used_extra_asset_ids
                if char_transform_beats:
                    used_params["transformation_beats_character"] = char_transform_beats.get("character_name")
                    used_params["transformation_beats_direction"] = char_transform_beats.get("direction")
                if reverse_pass and flf_asset:
                    kf_take_id = None  # Never send an unused start take to output QA.
                    used_params['flf2v_end_asset_id'] = flf_asset['id']
            else:
                model_id = "ltx23"
                stabilize_exposure = bool(vid_params.get("stabilize_exposure", False))
                s1_w, s1_h = media.compute_ltx_stage1_dims(width, height)
                if vid_params.get("stage1_w") and vid_params.get("stage1_h"):
                    s1_w = min(768, max(256, media.snap64(int(vid_params["stage1_w"]))))
                    s1_h = min(768, max(256, media.snap64(int(vid_params["stage1_h"]))))
                elif (
                    smart_auto_rules
                    and bool(db.parse_json_col(chunk.get("dialogue_segments_json"), []))
                    and str((vid_analysis_row or {}).get("scene_type") or "") == "character_shot"
                ):
                    # Phase 2 Dialogue Close-Up HQ Auto-Router: 640x512 Stage-1 for crisp lip-sync & facial detail
                    s1_w, s1_h = 640, 512
                stage1_mode = str(vid_params.get("stage1_mode", "dev"))
                default_s1_steps = 32 if (s1_w >= 640 and stage1_mode == "dev") else 25
                stage1_steps = int(vid_params.get("stage1_steps", default_s1_steps))
                stage1_cfg = float(vid_params.get("stage1_cfg", 3.0))
                two_stage_upscale = bool(vid_params.get("two_stage_upscale", True))
                ic_lora_strength = float(vid_params.get("ic_lora_strength", 1.0))
                guide_strength = float(vid_params.get("guide_strength", 1.0))
                if bool(vid_params.get("ignore_source", False)):
                    # Pure Image-to-Video from the clean keyframe: zero source Canny/motion bleed!
                    ic_lora_strength = 0.0
                    guide_strength = 0.0
                canny_low = float(vid_params.get("canny_low", 0.18))
                canny_high = float(vid_params.get("canny_high", 0.45))
                frame0_s1_strength = float(vid_params.get("frame0_s1_strength", 0.9))
                frame0_s2_strength = float(vid_params.get("frame0_s2_strength", 1.0))

                pad_clip = padded_cache_dir / f"chunk_{chunk_id}_ltx_{s1_w}x{s1_h}_{orig_n}f.mp4"
                if not pad_clip.is_file():
                    await asyncio.to_thread(
                        media.prepare_ltx_padded_clip, src_clip, pad_clip, s1_w, s1_h, eff_fps, orig_n,
                        reverse=reverse_pass,
                    )
                ctrl_vid_path, ctrl_precomputed, eff_ctrl_used = await self._prepare_control_video_smart(
                    client,
                    job["id"],
                    pad_clip,
                    control_cache_dir,
                    cidx,
                    eff_control_mode,
                    eff_fps,
                    canny_low,
                    canny_high,
                )
                # Dark-Shot Spiderweb-Crack Suppression & Jaw Visibility:
                # On low-light shots (mean_luma < 58), denoise compression banding + lift shadows on the
                # Canny control video ONLY (never touching Frame 0 RGB) so dark mouths/jaws are visible
                # and dark metal banding never flickers into spiderweb cracks!
                dark_canny_applied = False
                eff_canny_low = canny_low
                eff_canny_high = canny_high
                if not ctrl_precomputed and chunk.get("source_keyframe_path") and Path(chunk["source_keyframe_path"]).is_file():
                    try:
                        import numpy as _np
                        _luma = float(_np.asarray(Image.open(chunk["source_keyframe_path"]).convert("L"), dtype=_np.float32).mean())
                        if _luma < 58.0:
                            clean_ctrl = control_cache_dir / f"chunk_{chunk_id}_darkclean_{s1_w}x{s1_h}_{orig_n}f.mp4"
                            if not clean_ctrl.is_file():
                                ff_bin = media.find_ffmpeg()
                                import subprocess as _sp
                                _sp.run(
                                    [
                                        ff_bin, "-y", "-i", str(ctrl_vid_path),
                                        "-vf", "hqdn3d=4:3:6:4.5,eq=gamma=1.65:contrast=1.15",
                                        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-an",
                                        str(clean_ctrl),
                                    ],
                                    check=True,
                                    capture_output=True,
                                )
                            if clean_ctrl.is_file():
                                ctrl_vid_path = clean_ctrl
                                # Respect explicit Director/user Canny overrides (e.g. tight lip-sync thresholds)
                                if "canny_low" not in vid_params:
                                    eff_canny_low = max(canny_low, 0.22)
                                if "canny_high" not in vid_params:
                                    eff_canny_high = max(canny_high, 0.50)
                                dark_canny_applied = True
                    except Exception:
                        pass

                # Phase 1 Quick Win: Target Anatomy Redesign Canny Guard
                # When an attached form intentionally departs from stylized CGI facial shapes, cap Canny/IC-LoRA
                # edge pull unless the user manually overrode them so old CGI edges don't bleed back in.
                has_vid_redesign = False
                try:
                    with db.db_conn() as conn_rd:
                        rd_row = conn_rd.execute(
                            """
                            SELECT 1 FROM chunk_character_forms ccf
                            JOIN character_forms cf ON cf.id = ccf.form_id
                            WHERE ccf.chunk_id = ? AND cf.geometry_mode = 'target_redesign'
                            LIMIT 1
                            """,
                            (chunk_id,),
                        ).fetchone()
                        has_vid_redesign = bool(rd_row)
                except Exception:
                    has_vid_redesign = False
                if has_vid_redesign:
                    if "ic_lora_strength" not in vid_params:
                        ic_lora_strength = min(ic_lora_strength, 0.45)
                    if "canny_low" not in vid_params:
                        eff_canny_low = max(eff_canny_low, 0.28)
                    if "canny_high" not in vid_params:
                        eff_canny_high = max(eff_canny_high, 0.60)

                eff_ref_kf_path = (
                    Path(flf_asset["file_path"])
                    if (reverse_pass and flf_asset and Path(flf_asset["file_path"]).is_file())
                    else ref_kf_path
                )
                await self._ensure_model_loaded(client, model_id, job["id"], keep_flux_ltx_warm=keep_warm)
                vid_rel = client.stage_input_file(ctrl_vid_path, f"videepo_stage/{tag}_ltx_pad.mp4")
                ref_rel = client.stage_input_file(eff_ref_kf_path, f"videepo_stage/{tag}_ref.png")
                staged.extend([client.input_dir / vid_rel, client.input_dir / ref_rel])

                # Native Source-Audio Lip-Sync: extract source clip's real audio track into a 48kHz WAV
                # trimmed/padded to exact ltx_n / eff_fps duration so LTX-2.3 syncs mouth/jaw motion to vocals!
                # Phase 1 Pre-Flight: if dialogue_segments exist but source_clip_av_path is missing on disk,
                # auto-slice it from the project's master source video so lip-sync never silently skips!
                audio_rel: Optional[str] = None
                av_src_str = chunk.get("source_clip_av_path") or ""
                has_dialogue_segs = bool(db.parse_json_col(chunk.get("dialogue_segments_json"), []))
                if (not av_src_str or not Path(av_src_str).is_file()) and has_dialogue_segs:
                    master_src = str(proj.get("source_video_path") or "")
                    if master_src and Path(master_src).is_file():
                        try:
                            av_out = work_dir / "chunks" / f"chunk_{chunk_id}_av.mp4"
                            av_out.parent.mkdir(parents=True, exist_ok=True)
                            start_s = max(0.0, float(chunk.get("start_sec") or 0.0))
                            dur_s = max(0.25, float(chunk.get("end_sec") or 0.0) - start_s)
                            import subprocess as _sp
                            _sp.run(
                                [
                                    media.find_ffmpeg(), "-y",
                                    "-ss", f"{start_s:.3f}", "-i", master_src,
                                    "-t", f"{dur_s:.3f}",
                                    "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                                    "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                                    str(av_out),
                                ],
                                check=True,
                                capture_output=True,
                            )
                            if av_out.is_file() and av_out.stat().st_size > 1024:
                                av_src_str = str(av_out)
                                with db.db_conn() as conn_av:
                                    conn_av.execute(
                                        "UPDATE chunks SET source_clip_av_path = ? WHERE id = ?",
                                        (av_src_str, chunk_id),
                                    )
                        except Exception:
                            pass
                dialogue_gate_applied = False
                audio_lip_sync_error: Optional[str] = None
                if (
                    av_src_str
                    and Path(av_src_str).is_file()
                    and ("LoadAudio" in avail_nodes)
                    and ("LTXVAudioVAEEncode" in avail_nodes)
                ):
                    try:
                        tmp_wav = control_cache_dir / f"chunk_{cidx:04d}_{tag}_audio.wav"
                        ff_bin = media.find_ffmpeg()
                        target_dur = round(float(ltx_n) / max(1.0, float(eff_fps)), 4)
                        import subprocess as _sp
                        # Voice-focused bandpass + gentle vocal dynamics compression for LTX-2.3 audio
                        # cross-attention so jaw/mouth motion locks onto speech syllables instead of
                        # background music or low-end rumble (final mux still uses untouched master audio!).
                        vocal_af = "highpass=f=240,lowpass=f=3600,acompressor=threshold=-24dB:ratio=3:attack=5:release=60"

                        # Dialogue-Gated Audio Conditioning: when Whisper dialogue timestamps exist on this
                        # chunk, mute non-speech spans (door SFX, explosions, footsteps, music) to silence
                        # in the conditioning WAV so the model only moves the mouth during spoken words.
                        dlg_segs = db.parse_json_col(chunk.get("dialogue_segments_json"), [])
                        if isinstance(dlg_segs, list) and dlg_segs:
                            c_start = float(chunk.get("start_sec") or 0.0)
                            c_dur = max(0.25, float(chunk.get("duration_sec") or target_dur))
                            spans = []
                            for seg in dlg_segs:
                                if not isinstance(seg, dict):
                                    continue
                                try:
                                    s0 = float(seg.get("start", 0.0))
                                    s1 = float(seg.get("end", 0.0))
                                except Exception:
                                    continue
                                # Handle either episode-absolute or chunk-relative timestamps
                                if s0 >= c_start - 0.5 and s1 > c_start:
                                    rel0 = max(0.0, s0 - c_start - 0.12)
                                    rel1 = min(c_dur, s1 - c_start + 0.12)
                                else:
                                    rel0 = max(0.0, s0 - 0.12)
                                    rel1 = min(c_dur, s1 + 0.12)
                                if rel1 - rel0 >= 0.08:
                                    spans.append((round(rel0, 3), round(rel1, 3)))
                            if spans:
                                cond = "+".join(f"between(t\\,{a}\\,{b})" for a, b in spans[:16])
                                vocal_af = f"{vocal_af},volume='if({cond},1,0)':eval=frame"
                                dialogue_gate_applied = True

                        af_chain = f'{vocal_af},apad'
                        if reverse_pass:
                            # Keep silence for the 8k+1 tail after, not before, the reversed speech.
                            af_chain += f',atrim=duration={orig_n / eff_fps:.8f},areverse,apad'
                        await asyncio.to_thread(
                            _sp.run,
                            [
                                ff_bin, "-y", "-i", str(av_src_str),
                                "-vn", "-af", af_chain, "-t", str(target_dur),
                                "-acodec", "pcm_s16le", "-ar", "48000", "-ac", "2",
                                str(tmp_wav),
                            ],
                            check=True,
                            capture_output=True,
                        )
                        if tmp_wav.is_file() and tmp_wav.stat().st_size > 1024:
                            audio_rel = client.stage_input_file(tmp_wav, f"videepo_stage/{tag}_audio.wav")
                            staged.append(client.input_dir / audio_rel)
                        else:
                            audio_lip_sync_error = "extracted wav empty"
                        try:
                            tmp_wav.unlink(missing_ok=True)
                        except Exception:
                            pass
                    except Exception as _aud_exc:
                        audio_rel = None
                        audio_lip_sync_error = str(_aud_exc)[:180]
                        print(f"[videepo] audio_lip_sync staging failed on chunk #{cidx:04d}: {_aud_exc}")

                extra_guides: List[Dict[str, Any]] = []
                for role_key in ("mid", "end"):
                    anc = chained_anchors.get(role_key)
                    if anc and Path(anc["path"]).is_file():
                        a_rel = client.stage_input_file(Path(anc["path"]), f"videepo_stage/{tag}_{role_key}_anc.png")
                        staged.append(client.input_dir / a_rel)
                        raw_fidx = min(orig_n - 1, max(0, int(anc["frame_idx"])))
                        fidx = max(1, (orig_n - 1) - raw_fidx) if reverse_pass else raw_fidx
                        extra_guides.append(
                            {
                                "image_rel": a_rel,
                                "frame_idx": fidx,
                                "strength": round(anchor_strength * (0.92 if role_key == "mid" else 1.0), 2),
                            }
                        )
                # Optional custom mid/key guides (e.g. harvested from a reverse pass)
                for g_i, cg in enumerate(vid_params.get("custom_extra_guides") or []):
                    cg_path = Path(str(cg.get("path") or ""))
                    if cg_path.is_file():
                        cg_rel = client.stage_input_file(cg_path, f"videepo_stage/{tag}_cguide_{g_i}.png")
                        staged.append(client.input_dir / cg_rel)
                        raw_fidx = min(orig_n - 1, max(1, int(cg.get("frame_idx") or 1)))
                        fidx = max(1, (orig_n - 1) - raw_fidx) if reverse_pass else raw_fidx
                        extra_guides.append(
                            {
                                "image_rel": cg_rel,
                                "frame_idx": fidx,
                                "strength": round(float(cg.get("strength") or 0.78), 2),
                            }
                        )
                # Honor explicit Mid-Beat Anchor (flf2v_mid_asset_id) on LTX-2.3 as an intermediate guide too
                if flf_mid_asset and Path(flf_mid_asset["file_path"]).is_file():
                    mid_rel_ltx = client.stage_input_file(
                        Path(flf_mid_asset["file_path"]), f"videepo_stage/{tag}_flf_mid.png"
                    )
                    staged.append(client.input_dir / mid_rel_ltx)
                    raw_m = chunk.get("flf2v_mid_frame_idx")
                    m_idx = int(raw_m) if raw_m is not None else max(1, orig_n // 2)
                    m_idx = max(1, min(max(1, orig_n - 2), m_idx))
                    if reverse_pass:
                        m_idx = max(1, min(max(1, orig_n - 2), (orig_n - 1) - m_idx))
                    extra_guides.append(
                        {
                            "image_rel": mid_rel_ltx,
                            "frame_idx": min(m_idx, max(1, ltx_n - 2)),
                            "strength": round(max(0.80, anchor_strength), 2),
                        }
                    )
                # Honor explicit End-Frame Anchor (flf2v_end_asset_id) on LTX-2.3 too!
                if flf_asset and Path(flf_asset["file_path"]).is_file():
                    if reverse_pass:
                        # In reverse pass, flf_asset is Frame 0 and original ref_kf_path anchors the last frame!
                        tail_rel = client.stage_input_file(ref_kf_path, f"videepo_stage/{tag}_rev_tail.png")
                        staged.append(client.input_dir / tail_rel)
                        extra_guides.append(
                            {
                                "image_rel": tail_rel,
                                "frame_idx": max(1, min(orig_n - 1, ltx_n - 1)),
                                "strength": round(max(0.80, anchor_strength), 2),
                            }
                        )
                    else:
                        end_rel = client.stage_input_file(Path(flf_asset["file_path"]), f"videepo_stage/{tag}_flf_end.png")
                        staged.append(client.input_dir / end_rel)
                        extra_guides.append(
                            {
                                "image_rel": end_rel,
                                "frame_idx": max(1, min(orig_n - 1, ltx_n - 1)),
                                "strength": round(max(0.80, anchor_strength), 2),
                            }
                        )

                use_nag = bool(vid_params.get("use_nag", True) and ("NAGuidance" in avail_nodes))
                nag_scale = float(vid_params.get("nag_scale", 5.0))
                nag_alpha = float(vid_params.get("nag_alpha", 0.5))
                nag_tau = float(vid_params.get("nag_tau", 1.5))
                ltx_cw = cw_pref if ("LTXVContextWindows" in avail_nodes) else "off"

                # Auto-attach verified Default LTX-2.3 3-LoRA Quality Stack (3DREAL + AV-Talk + Crisp_Enhance)
                # unless explicitly disabled via use_default_quality_loras=False; verifies each file exists in ComfyUI.
                video_loras = list(video_loras or [])
                if bool(vid_params.get("use_default_quality_loras", True)):
                    try:
                        avail_lora_set = set(await asyncio.to_thread(client.get_available_loras))
                    except Exception:
                        avail_lora_set = set()
                    sc_type = str((vid_analysis_row or {}).get("scene_type") or "character_shot")
                    existing_names = {str(x.get("lora_name") or x.get("name") or "") for x in video_loras if isinstance(x, dict)}
                    for dl in config.DEFAULT_LTX23_QUALITY_LORAS:
                        if dl.get("character_only") and sc_type in ("empty_environment", "vehicle_or_ship"):
                            continue
                        lname = str(dl["lora_name"])
                        if lname in existing_names:
                            continue
                        if avail_lora_set and lname not in avail_lora_set:
                            # Handle Windows backslash variant returned by ComfyUI on some setups
                            alt = lname.replace("/", "\\")
                            if alt in avail_lora_set:
                                lname = alt
                            else:
                                continue
                        video_loras.append({"lora_name": lname, "strength": float(dl["strength"])})
                        existing_names.add(lname)

                extra_loras_ov = vid_params.get("extra_loras") or []
                if isinstance(extra_loras_ov, list) and extra_loras_ov:
                    existing_names = {str(x.get("lora_name") or x.get("name") or "") for x in video_loras if isinstance(x, dict)}
                    for el in extra_loras_ov:
                        if isinstance(el, dict) and (el.get("lora_name") or el.get("name")):
                            en = str(el.get("lora_name") or el.get("name"))
                            if en not in existing_names:
                                video_loras.append(el)
                                existing_names.add(en)

                graph = workflows.build_ltx23_iclora_workflow(
                    src_video_rel=vid_rel,
                    ref_image_rel=ref_rel,
                    prompt_text=pos_prompt,
                    negative_prompt=neg_prompt,
                    output_prefix=f"videepo_stage/{tag}_clip",
                    stage1_w=s1_w,
                    stage1_h=s1_h,
                    num_frames=ltx_n,
                    fps=eff_fps,
                    seed=seed,
                    canny_low=eff_canny_low,
                    canny_high=eff_canny_high,
                    ic_lora_strength=ic_lora_strength,
                    guide_strength=guide_strength,
                    frame0_s1_strength=frame0_s1_strength,
                    frame0_s2_strength=frame0_s2_strength,
                    stage1_mode=stage1_mode,
                    stage1_steps=stage1_steps,
                    stage1_cfg=stage1_cfg,
                    two_stage_upscale=two_stage_upscale,
                    char_loras=video_loras or None,
                    extra_anchor_guides=extra_guides or None,
                    control_video_is_precomputed=ctrl_precomputed,
                    use_nag=use_nag,
                    nag_scale=nag_scale,
                    nag_alpha=nag_alpha,
                    nag_tau=nag_tau,
                    context_windows=ltx_cw,
                    src_audio_rel=audio_rel,
                )
                save_node_id = "42"
                used_params = {
                    "stage1_mode": stage1_mode,
                    "stage1_steps": stage1_steps,
                    "stage1_cfg": stage1_cfg,
                    "use_nag": use_nag if stage1_mode == "distilled" else False,
                    "nag_scale": nag_scale,
                    "control_mode": eff_ctrl_used if ctrl_precomputed else "canny",
                    "context_windows": ltx_cw,
                    "two_stage_upscale": two_stage_upscale,
                    "ic_lora_strength": ic_lora_strength,
                    "guide_strength": guide_strength,
                    "canny_low": eff_canny_low,
                    "canny_high": eff_canny_high,
                    "frame0_s1_strength": frame0_s1_strength,
                    "frame0_s2_strength": frame0_s2_strength,
                    "stage1_dims": f"{s1_w}x{s1_h}",
                    "audio_lip_sync": bool(audio_rel),
                    "dialogue_gated_audio": dialogue_gate_applied,
                    "audio_lip_sync_error": audio_lip_sync_error,
                    "dark_canny_clean": dark_canny_applied,
                    "reverse_pass": reverse_pass,
                    "static_bg_lock": bool(vid_params.get("static_bg_lock", False)),
                    "chained_same_scene_from": chained_same_scene_from,
                    "seed": seed,
                }

            vid_recovery_meta = {
                "kind": "video",
                "comfy_url": comfy_url,
                "save_node_id": save_node_id,
                "model_id": model_id,
                "next_version": next_version,
                "tag": tag,
                "kf_take_id": kf_take_id,
                "pos_prompt": pos_prompt,
                "neg_prompt": neg_prompt,
                "used_params": used_params,
                "reverse_pass": reverse_pass,
                "orig_n": orig_n,
                "width": width,
                "height": height,
                "eff_fps": eff_fps,
                "auto_color_match": auto_color_match,
                "look_ref_path": str(look_ref["path"]) if (look_ref and look_ref.get("path")) else None,
                "vid_params": {**vid_params, "stabilize_exposure": stabilize_exposure},
                "vid_scene_type": str((vid_analysis_row or {}).get("scene_type") or ""),
                "src_clip": str(src_clip),
            }

            async def on_prog(val: int, mx: int, label: str) -> None:
                self._mark_job(job["id"], progress_current=val, progress_total=mx, stage_label=label)
                await self._broadcast_job(job["id"])

            async def on_pid(pid: str) -> None:
                self._mark_job(job["id"], comfy_prompt_id=pid, recovery_meta=vid_recovery_meta)
                await self._broadcast_job(job["id"])

            async def on_lms_pid(pid: str) -> None:
                self._mark_job(
                    job["id"],
                    comfy_prompt_id=pid,
                    recovery_meta={**vid_recovery_meta, "save_node_id": "30"},
                )
                await self._broadcast_job(job["id"])

            try:
                pre_stitched_mp4: Optional[Path] = None
                if model_id == "minimax_h3" and locals().get("h3_partial_plan"):
                    pp = h3_partial_plan
                    part_tmp_dir = work_dir / "rendered_clips" / f"chunk_{cidx:04d}"
                    part_tmp_dir.mkdir(parents=True, exist_ok=True)
                    entry = {}

                    all_ex = await asyncio.to_thread(media.extract_frames_rgb, pp["existing_mp4"])
                    if not all_ex:
                        raise RuntimeError(f"Preserved OTIO partial take decoded 0 frames: {pp['existing_mp4']}")
                    t_off = max(0, int(pp["take_trim_offset"]))
                    c_cnt = max(1, int(pp["covered_frames"]))
                    cur_rgb = all_ex[t_off : t_off + c_cnt]
                    if not cur_rgb:
                        cur_rgb = [all_ex[-1].copy()]
                    while len(cur_rgb) < c_cnt:
                        cur_rgb.append(cur_rgb[-1].copy())
                    cur_rgb = [
                        cv2.resize(f, (pp["h3_w"], pp["h3_h"]), interpolation=cv2.INTER_LANCZOS4)
                        if (f.shape[1] != pp["h3_w"] or f.shape[0] != pp["h3_h"])
                        else f
                        for f in cur_rgb
                    ]
                    cur_s, cur_e = int(pp["covered_local_range"][0]), int(pp["covered_local_range"][1])

                    # 1) Missing Head [0 .. cur_s): Reverse-pass delta anchored to cur_rgb[ov_h - 1]
                    if cur_s > 0:
                        ov_h = max(1, min(int(pp["overlap"]), len(cur_rgb)))
                        head_we = min(orig_n, cur_s + ov_h)
                        head_h3_n = media.next_h3_17n_plus_5(head_we)
                        head_anc_png = part_tmp_dir / f"otio_{next_version:03d}_head_anc.tmp.png"
                        staged.append(head_anc_png)
                        Image.fromarray(cur_rgb[ov_h - 1]).save(head_anc_png)
                        head_anc_rel = client.stage_input_file(head_anc_png, f"videepo_stage/{tag}_otio_head_anc.png")
                        if not client.is_remote():
                            staged.append(client.input_dir / head_anc_rel)

                        head_pad = padded_cache_dir / f"chunk_{chunk_id}_h3_{pp['h3_w']}x{pp['h3_h']}_{orig_n}f_otio_head0_{head_we}_rev.mp4"
                        if not head_pad.is_file():
                            await asyncio.to_thread(
                                media.prepare_h3_window_clip,
                                src_clip,
                                head_pad,
                                pp["h3_w"],
                                pp["h3_h"],
                                orig_n,
                                0,
                                head_we,
                                reverse=True,
                            )
                        head_vid_rel = client.stage_input_file(head_pad, f"videepo_stage/{tag}_otio_head_pad.mp4")
                        if not client.is_remote():
                            staged.append(client.input_dir / head_vid_rel)

                        head_prompt = workflows.format_minimax_h3_prompt(
                            pp["pos_prompt"],
                            h3_mode="motion_transfer",
                            num_char_sheets=int(pp.get("sheet_count") or 0),
                            reverse_pass=True,
                        )
                        head_graph = workflows.build_minimax_h3_workflow(
                            src_video_rel=head_vid_rel,
                            ref_image_rels=[head_anc_rel, *(pp.get("sheet_rels") or [])],
                            prompt_text=head_prompt,
                            output_prefix=f"videepo_stage/{tag}_otio_head",
                            width=pp["h3_w"],
                            height=pp["h3_h"],
                            h3_length=head_h3_n,
                            h3_mode="motion_transfer",
                            steps=pp["h3_steps"],
                            shift_video=pp["h3_shift_video"],
                            shift_audio=pp["h3_shift_audio"],
                            task_lora_strength=pp["h3_lora_strength"],
                            turbo_lora=pp["h3_turbo_lora"],
                            quality_lora=pp["h3_quality_lora"],
                            quality_lora_strength=pp["h3_quality_lora_strength"],
                            ref_image_size=pp["h3_ref_size"],
                            seed=seed,
                            canny_low=pp["canny_low"],
                            canny_high=pp["canny_high"],
                            attention_backend=pp["h3_attn"],
                            reverse_pass=True,
                        )

                        async def _head_prog(val: int, mx: int, label: str) -> None:
                            self._mark_job(
                                job["id"],
                                progress_current=val,
                                progress_total=mx,
                                stage_label=f"OTIO Head Extend (f0–{cur_s - 1} rev): {label}",
                            )
                            await self._broadcast_job(job["id"])

                        h_entry = await self._queue_and_wait_with_oom_retry(
                            client, head_graph, model_id, job["id"], on_progress=_head_prog, on_prompt_id=on_pid
                        )
                        h_out = (h_entry.get("outputs") or {}).get(save_node_id) or {}
                        h_list = h_out.get("images") or h_out.get("videos") or []
                        if not h_list:
                            raise RuntimeError(f"ComfyUI SaveVideo returned no output for OTIO head extend: {h_out}")
                        h_dl = part_tmp_dir / f"raw_otio_{next_version:03d}_head.tmp.mp4"
                        h_mp4 = (
                            await client.fetch_output_file_async(h_list[0], h_dl)
                            if client.is_remote()
                            else client.resolve_output_file(h_list[0])
                        )
                        if client.is_remote() and h_dl.is_file():
                            staged.append(h_dl)

                        h_rev_rgb = await asyncio.to_thread(media.extract_frames_rgb, h_mp4)
                        if not h_rev_rgb:
                            raise RuntimeError("OTIO head extend output decoded 0 frames")
                        while len(h_rev_rgb) < head_we:
                            h_rev_rgb.append(h_rev_rgb[-1].copy())
                        h_fwd_rgb = list(reversed(h_rev_rgb[:head_we]))

                        head_fwd_mp4 = part_tmp_dir / f"otio_{next_version:03d}_head_fwd.tmp.mp4"
                        cur_seg_mp4 = part_tmp_dir / f"otio_{next_version:03d}_cur_seg.tmp.mp4"
                        head_stitched_mp4 = part_tmp_dir / f"otio_{next_version:03d}_head_stitched.tmp.mp4"
                        staged.extend([head_fwd_mp4, cur_seg_mp4, head_stitched_mp4])
                        await asyncio.to_thread(media._encode_rgb_frames_mp4, h_fwd_rgb, head_fwd_mp4, 24.0, 14)
                        await asyncio.to_thread(media._encode_rgb_frames_mp4, cur_rgb, cur_seg_mp4, 24.0, 14)
                        await asyncio.to_thread(
                            media.stitch_overlapping_video_windows,
                            [head_fwd_mp4, cur_seg_mp4],
                            [(0, head_we), (cur_s, cur_e)],
                            head_stitched_mp4,
                            24.0,
                        )
                        pre_stitched_mp4 = head_stitched_mp4
                        if cur_e < orig_n:
                            cur_rgb = (await asyncio.to_thread(media.extract_frames_rgb, head_stitched_mp4))[:cur_e]
                        cur_s = 0

                    # 2) Missing Tail [cur_e .. orig_n): Forward FFP delta(s) anchored to cur_rgb[-ov_t]
                    if cur_e < orig_n:
                        ov_t = max(1, min(int(pp["overlap"]), len(cur_rgb)))
                        tail_base = max(0, cur_e - ov_t)
                        sub_wins = media.plan_h3_windows(
                            orig_n - tail_base, window_max=pp["tile_max"], overlap=pp["overlap"]
                        )
                        tail_windows = [(tail_base + sw_s, tail_base + sw_e) for sw_s, sw_e in sub_wins]

                        base_mp4 = pre_stitched_mp4
                        if base_mp4 is None:
                            base_mp4 = part_tmp_dir / f"otio_{next_version:03d}_base.tmp.mp4"
                            staged.append(base_mp4)
                            await asyncio.to_thread(media._encode_rgb_frames_mp4, cur_rgb, base_mp4, 24.0, 14)

                        chain_mp4s: List[Path] = [base_mp4]
                        chain_wins: List[Tuple[int, int]] = [(0, cur_e)]
                        tail_prompt = workflows.format_minimax_h3_prompt(
                            pp["pos_prompt"],
                            h3_mode="ffp",
                            num_char_sheets=int(pp.get("sheet_count") or 0),
                            reverse_pass=False,
                        )
                        for tw_i, (tw_s, tw_e) in enumerate(tail_windows):
                            prev_ws, prev_we = chain_wins[-1]
                            prev_wlen = int(prev_we) - int(prev_ws)
                            actual_ov = max(1, int(prev_we) - int(tw_s))
                            t_anc_png = part_tmp_dir / f"otio_{next_version:03d}_tail{tw_i}_anc.tmp.png"
                            t_pref_mp4 = part_tmp_dir / f"otio_{next_version:03d}_tail{tw_i}_pref.tmp.mp4"
                            staged.extend([t_anc_png, t_pref_mp4])
                            await asyncio.to_thread(
                                media.extract_h3_overlap_bridge,
                                chain_mp4s[-1],
                                prev_wlen,
                                actual_ov,
                                t_anc_png,
                                t_pref_mp4,
                                pp["h3_w"],
                                pp["h3_h"],
                            )
                            t_anc_rel = client.stage_input_file(t_anc_png, f"videepo_stage/{tag}_otio_tail{tw_i}_anc.png")
                            if not client.is_remote():
                                staged.append(client.input_dir / t_anc_rel)

                            tw_len = int(tw_e) - int(tw_s)
                            tw_h3_n = media.next_h3_17n_plus_5(tw_len)
                            tw_pad = padded_cache_dir / f"chunk_{chunk_id}_h3_{pp['h3_w']}x{pp['h3_h']}_{orig_n}f_otio_w{tw_s}_{tw_e}.mp4"
                            if not tw_pad.is_file():
                                await asyncio.to_thread(
                                    media.prepare_h3_window_clip,
                                    src_clip,
                                    tw_pad,
                                    pp["h3_w"],
                                    pp["h3_h"],
                                    orig_n,
                                    tw_s,
                                    tw_e,
                                    reverse=False,
                                )
                            tw_vid_rel = client.stage_input_file(tw_pad, f"videepo_stage/{tag}_otio_tail{tw_i}_pad.mp4")
                            if not client.is_remote():
                                staged.append(client.input_dir / tw_vid_rel)

                            tw_graph = workflows.build_minimax_h3_workflow(
                                src_video_rel=tw_vid_rel,
                                ref_image_rels=[t_anc_rel, *(pp.get("sheet_rels") or [])],
                                prompt_text=tail_prompt,
                                output_prefix=f"videepo_stage/{tag}_otio_tail{tw_i}",
                                width=pp["h3_w"],
                                height=pp["h3_h"],
                                h3_length=tw_h3_n,
                                h3_mode="ffp",
                                steps=pp["h3_steps"],
                                shift_video=pp["h3_shift_video"],
                                shift_audio=pp["h3_shift_audio"],
                                task_lora_strength=pp["h3_lora_strength"],
                                turbo_lora=pp["h3_turbo_lora"],
                                quality_lora=pp["h3_quality_lora"],
                                quality_lora_strength=pp["h3_quality_lora_strength"],
                                ref_image_size=pp["h3_ref_size"],
                                seed=seed + 1 + tw_i,
                                canny_low=pp["canny_low"],
                                canny_high=pp["canny_high"],
                                attention_backend=pp["h3_attn"],
                                reverse_pass=False,
                            )

                            async def _make_tw_prog(f_s: int, f_e: int):
                                async def _tp(val: int, mx: int, label: str) -> None:
                                    self._mark_job(
                                        job["id"],
                                        progress_current=val,
                                        progress_total=mx,
                                        stage_label=f"OTIO Tail Extend (f{f_s}–{f_e - 1}): {label}",
                                    )
                                    await self._broadcast_job(job["id"])
                                return _tp

                            tw_prog_cb = await _make_tw_prog(tw_s, tw_e)
                            tw_entry = await self._queue_and_wait_with_oom_retry(
                                client, tw_graph, model_id, job["id"], on_progress=tw_prog_cb, on_prompt_id=on_pid
                            )
                            tw_out = (tw_entry.get("outputs") or {}).get(save_node_id) or {}
                            tw_list = tw_out.get("images") or tw_out.get("videos") or []
                            if not tw_list:
                                raise RuntimeError(f"ComfyUI SaveVideo returned no output for OTIO tail extend: {tw_out}")
                            tw_dl = part_tmp_dir / f"raw_otio_{next_version:03d}_tail{tw_i}.tmp.mp4"
                            tw_mp4 = (
                                await client.fetch_output_file_async(tw_list[0], tw_dl)
                                if client.is_remote()
                                else client.resolve_output_file(tw_list[0])
                            )
                            if client.is_remote() and tw_dl.is_file():
                                staged.append(tw_dl)
                            chain_mp4s.append(tw_mp4)
                            chain_wins.append((tw_s, tw_e))

                        self._mark_job(job["id"], stage_label="Morph-stitching OTIO extended clip...")
                        await self._broadcast_job(job["id"])
                        full_stitched_mp4 = part_tmp_dir / f"otio_{next_version:03d}_full_stitched.tmp.mp4"
                        staged.append(full_stitched_mp4)
                        pre_stitched_mp4 = await asyncio.to_thread(
                            media.stitch_overlapping_video_windows,
                            chain_mp4s,
                            chain_wins,
                            full_stitched_mp4,
                            24.0,
                        )
                elif model_id == "minimax_h3" and locals().get("h3_tile_plan"):
                    tp = h3_tile_plan
                    t_windows: List[Tuple[int, int]] = tp["windows"]
                    win_raw_mp4s: List[Path] = []
                    tile_tmp_dir = work_dir / "rendered_clips" / f"chunk_{cidx:04d}"
                    tile_tmp_dir.mkdir(parents=True, exist_ok=True)
                    entry = {}
                    for w_idx, (ws, we) in enumerate(t_windows):
                        w_len = int(we) - int(ws)
                        w_h3_n = media.next_h3_17n_plus_5(w_len)
                        rev_suf = "_rev" if reverse_pass else ""
                        w_pad = padded_cache_dir / f"chunk_{chunk_id}_h3_{tp['h3_w']}x{tp['h3_h']}_{orig_n}f_w{ws}_{we}{rev_suf}.mp4"
                        if not w_pad.is_file():
                            await asyncio.to_thread(
                                media.prepare_h3_window_clip,
                                src_clip,
                                w_pad,
                                tp["h3_w"],
                                tp["h3_h"],
                                orig_n,
                                ws,
                                we,
                                reverse=reverse_pass,
                            )
                        w_vid_rel = client.stage_input_file(w_pad, f"videepo_stage/{tag}_h3_w{w_idx}_pad.mp4")
                        if not client.is_remote():
                            staged.append(client.input_dir / w_vid_rel)

                        w_ref_rels = list(tp["base_ref_rels"])
                        w_prefix_rel: Optional[str] = None
                        w_prefix_len = 0
                        if w_idx > 0:
                            prev_ws, prev_we = t_windows[w_idx - 1]
                            prev_wlen = int(prev_we) - int(prev_ws)
                            anc_png = tile_tmp_dir / f"tile_{next_version:03d}_w{w_idx}_anc.tmp.png"
                            pref_mp4 = tile_tmp_dir / f"tile_{next_version:03d}_w{w_idx}_pref.tmp.mp4"
                            staged.extend([anc_png, pref_mp4])
                            actual_ov = max(1, int(prev_we) - int(ws))
                            w_prefix_len = await asyncio.to_thread(
                                media.extract_h3_overlap_bridge,
                                win_raw_mp4s[-1],
                                prev_wlen,
                                actual_ov,
                                anc_png,
                                pref_mp4,
                                tp["h3_w"],
                                tp["h3_h"],
                            )
                            w_anc_rel = client.stage_input_file(anc_png, f"videepo_stage/{tag}_h3_w{w_idx}_anc.png")
                            if not client.is_remote():
                                staged.append(client.input_dir / w_anc_rel)
                            w_ref_rels = [w_anc_rel, *tp["base_ref_rels"][1:]]
                            # Keep V2V guide homogeneous in Source Domain by default (splicing rendered Target-Domain
                            # frames onto cartoon Source-Domain frames inside MiniMaxH3AddGuide creates a cut at ws+ov).
                            if tp.get("use_prefix_guide") and w_prefix_len < w_h3_n:
                                w_pref_rel = client.stage_input_file(pref_mp4, f"videepo_stage/{tag}_h3_w{w_idx}_pref.mp4")
                                if not client.is_remote():
                                    staged.append(client.input_dir / w_pref_rel)
                                w_prefix_rel = w_pref_rel

                        is_final_win = w_idx == (len(t_windows) - 1)
                        w_prompt = tp["final_prompt"] if (is_final_win and tp.get("final_end_rel")) else tp["h3_prompt"]
                        if is_final_win and tp.get("final_end_rel"):
                            w_ref_rels = [*w_ref_rels, tp["final_end_rel"]]

                        w_graph = workflows.build_minimax_h3_workflow(
                            src_video_rel=w_vid_rel,
                            ref_image_rels=w_ref_rels,
                            prompt_text=w_prompt,
                            output_prefix=f"videepo_stage/{tag}_h3_w{w_idx}",
                            width=tp["h3_w"],
                            height=tp["h3_h"],
                            h3_length=w_h3_n,
                            h3_mode=tp["h3_mode"],
                            steps=tp["h3_steps"],
                            shift_video=tp["h3_shift_video"],
                            shift_audio=tp["h3_shift_audio"],
                            task_lora_strength=tp["h3_lora_strength"],
                            turbo_lora=tp["h3_turbo_lora"],
                            quality_lora=tp["h3_quality_lora"],
                            quality_lora_strength=tp["h3_quality_lora_strength"],
                            ref_image_size=tp["h3_ref_size"],
                            seed=seed + w_idx,
                            canny_low=tp["canny_low"],
                            canny_high=tp["canny_high"],
                            attention_backend=tp["h3_attn"],
                            reverse_pass=(reverse_pass and w_idx == 0),
                            prefix_guide_video_rel=w_prefix_rel,
                            prefix_guide_frames=w_prefix_len if w_prefix_rel else 0,
                        )

                        async def _make_w_prog(wi: int, n_tot: int, f_s: int, f_e: int):
                            async def _wp(val: int, mx: int, label: str) -> None:
                                self._mark_job(
                                    job["id"],
                                    progress_current=val,
                                    progress_total=mx,
                                    stage_label=f"Auto-Tile {wi + 1}/{n_tot} (f{f_s}–{f_e - 1}): {label}",
                                )
                                await self._broadcast_job(job["id"])
                            return _wp

                        w_prog_cb = await _make_w_prog(w_idx, len(t_windows), ws, we)
                        entry = await self._queue_and_wait_with_oom_retry(
                            client,
                            w_graph,
                            model_id,
                            job["id"],
                            on_progress=w_prog_cb,
                            on_prompt_id=on_pid,
                        )
                        w_out = (entry.get("outputs") or {}).get(save_node_id) or {}
                        w_list = w_out.get("images") or w_out.get("videos") or []
                        if not w_list:
                            raise RuntimeError(f"ComfyUI SaveVideo returned no output for tile {w_idx + 1}: {w_out}")
                        w_dl = tile_tmp_dir / f"raw_tile_{next_version:03d}_w{w_idx}.tmp.mp4"
                        w_mp4 = (
                            await client.fetch_output_file_async(w_list[0], w_dl)
                            if client.is_remote()
                            else client.resolve_output_file(w_list[0])
                        )
                        if client.is_remote() and w_dl.is_file():
                            staged.append(w_dl)
                        win_raw_mp4s.append(w_mp4)

                    self._mark_job(job["id"], stage_label=f"Blending {len(t_windows)} overlapping H3 tiles...")
                    await self._broadcast_job(job["id"])
                    stitched_path = tile_tmp_dir / f"raw_stitched_{next_version:03d}.tmp.mp4"
                    staged.append(stitched_path)
                    pre_stitched_mp4 = await asyncio.to_thread(
                        media.stitch_overlapping_video_windows,
                        win_raw_mp4s,
                        t_windows,
                        stitched_path,
                        24.0,
                    )
                else:
                    entry = await self._queue_and_wait_with_oom_retry(
                        client,
                        graph,
                        model_id,
                        job["id"],
                        on_progress=on_prog,
                        on_prompt_id=on_pid,
                    )
                return await self._finalize_video_comfy_output(
                    job=job,
                    proj=proj,
                    chunk=chunk,
                    client=client,
                    entry=entry,
                    save_node_id=save_node_id,
                    model_id=model_id,
                    next_version=next_version,
                    tag=tag,
                    kf_take_id=kf_take_id,
                    pos_prompt=pos_prompt,
                    neg_prompt=neg_prompt,
                    used_params=used_params,
                    reverse_pass=(False if locals().get("h3_partial_plan") else reverse_pass),
                    orig_n=orig_n,
                    width=width,
                    height=height,
                    eff_fps=eff_fps,
                    auto_color_match=auto_color_match,
                    look_ref_path=Path(look_ref["path"]) if (look_ref and look_ref.get("path")) else None,
                    vid_params={**vid_params, "stabilize_exposure": stabilize_exposure},
                    vid_scene_type=str((vid_analysis_row or {}).get("scene_type") or ""),
                    src_clip=src_clip,
                    staged=staged,
                    on_prog=on_prog,
                    on_pid=on_lms_pid,
                    seed=seed,
                    pre_stitched_mp4=pre_stitched_mp4,
                )
            except ComfyHandoffError:
                handed_off = True
                raise
        finally:
            if not handed_off:
                for sp in staged:
                    sp.unlink(missing_ok=True)


    async def _run_train_lora_job(self, job: Dict[str, Any]) -> None:
        """
        Stage D 1-Click Character LoRA Training Job:
        1) Flushes ComfyUI & vLLM Vision GPU VRAM so the external trainer gets exclusive GPU access
        2) Materializes Target Bank images + Astra captions into a clean job folder
        3) Runs `ai-toolkit` (FLUX.2 / Qwen) or `musubi-tuner` (LTX-2.3 / Wan 2.2) subprocess
        4) Copies output `.safetensors` into ComfyUI `models/loras/videepo/` and auto-binds onto form.
        """
        project_id = job["project_id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        form_id = str(payload.get("form_id") or "")
        series_lora_id = str(payload.get("series_lora_id") or "")
        target_model = str(payload.get("target_model") or "flux2_dev")
        steps = int(payload.get("steps", 1200 if series_lora_id else 1000))
        rank = int(payload.get("rank", 16))
        lr = float(payload.get("learning_rate", 1e-4))
        resolution = int(payload.get("resolution", 1024))
        trigger_override = payload.get("trigger_word")
        auto_bind = bool(payload.get("auto_bind", True))

        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise RuntimeError("Project not found for LoRA training job")

        self._mark_job(job["id"], progress_current=0, progress_total=steps, stage_label="Releasing GPU VRAM for LoRA training...")
        await self._broadcast_job(job["id"])
        try:
            await self.flush_all_vram(proj.get("comfy_url") or config.DEFAULT_COMFY_URL)
        except Exception:
            # If ComfyUI/vLLM containers are already stopped, VRAM is already free for training.
            pass

        job_dir = Path(proj["work_dir"]) / "lora_jobs" / job["id"]
        dataset_dir = job_dir / "dataset"

        def _prep_dataset() -> Dict[str, Any]:
            if series_lora_id:
                from . import self_improvement

                with db.db_conn() as conn:
                    bundle = self_improvement.prepare_series_style_lora_bundle(conn, project_id, target_model=target_model)
                    if not bundle.get("prepared"):
                        raise RuntimeError(bundle.get("reason") or "Series Style LoRA dataset not ready")
                    conn.execute(
                        "UPDATE series_lora_adapters SET status = 'training', updated_at = ? WHERE id = ?",
                        (db.utc_now(), bundle["adapter_id"]),
                    )
                slug = "".join(ch if ch.isalnum() else "_" for ch in bundle["series_name"].lower()).strip("_") or "series"
                return {
                    "dataset_dir": bundle["dataset_dir"],
                    "slug": f"{slug}_series_style",
                    "trigger": trigger_override or bundle["trigger_word"],
                    "image_count": bundle["image_count"],
                    "adapter_id": bundle["adapter_id"],
                }
            with db.db_conn() as conn:
                return lora_trainer.materialize_form_dataset(conn, form_id, dataset_dir, trigger_override=trigger_override)

        dataset_info = await asyncio.to_thread(_prep_dataset)

        loop = asyncio.get_running_loop()
        cancel_thread = self._current_cancel_thread

        def progress_cb(cur: int, tot: int, label: str) -> None:
            self._mark_job(job["id"], progress_current=cur, progress_total=tot, stage_label=label)
            asyncio.run_coroutine_threadsafe(self._broadcast_job(job["id"]), loop)

        res = await asyncio.to_thread(
            lora_trainer.run_lora_training,
            job_dir,
            dataset_info,
            target_model,
            steps,
            rank,
            lr,
            resolution,
            progress_cb,
            cancel_thread,
            None if series_lora_id else str(proj.get("owner_user_id") or "usr_admin"),
        )

        if auto_bind:
            if series_lora_id:
                adapter_id = dataset_info.get("adapter_id") or series_lora_id
                with db.db_conn() as conn:
                    conn.execute(
                        """
                        UPDATE series_lora_adapters
                        SET lora_name = ?, lora_path = ?, trigger_word = ?, status = 'active', updated_at = ?
                        WHERE id = ?
                        """,
                        (res["lora_filename"], str(res.get("lora_path") or ""), res["trigger"], db.utc_now(), adapter_id),
                    )
            else:
                col = "lora_flux_name" if res["is_image_lora"] else "lora_video_name"
                with db.db_conn() as conn:
                    conn.execute(
                        f"UPDATE character_forms SET {col} = ?, lora_trigger = ?, updated_at = ? WHERE id = ?",
                        (res["lora_filename"], res["trigger"], db.utc_now(), form_id),
                    )

        await self.ws_hub.broadcast(
            "project_updated",
            {
                "project_id": project_id,
                "reason": "lora_trained",
                "form_id": form_id,
                "lora_filename": res["lora_filename"],
                "target_model": target_model,
            },
        )

    async def _run_sheet_autopilot_job(self, job: Dict[str, Any]) -> None:
        """
        6-Stage Autonomous Cast Sheet Builder:
          Source Capture & Hygiene -> Frontier Hero -> Local Cohesive Multi-Angle ->
          VLM Evaluator Pass 1 -> Bounded Frontier Fix/Redo -> Final Evaluator -> Accept / Director Inbox.
        """
        from . import sheet_autopilot

        project_id = job["project_id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            if not proj:
                raise RuntimeError("Project not found")

        # Ensure local vLLM Vision container is started and awake before Stage 1 Auto-Scout & Stage 4/6 VLM QA
        vurl = proj.get("vision_url") or config.DEFAULT_VISION_URL
        vmodel = proj.get("vision_model") or config.DEFAULT_VISION_MODEL
        comfy_url = proj.get("comfy_url") or config.DEFAULT_COMFY_URL
        vclient = VisionClient(vurl, vmodel)
        await self._prepare_gpu_for_vision(comfy_url, vclient, job["id"])

        async def _on_prog(cur: int, tot: int, msg: str) -> None:
            self._mark_job(job["id"], progress_current=cur, progress_total=max(1, tot), stage_label=msg)
            await self._broadcast_job(job["id"])

        summary = await sheet_autopilot.run_cast_sheet_autopilot(
            project_id,
            form_ids=payload.get("form_ids") or None,
            characters_only=bool(payload.get("characters_only", True)),
            run_source_scout=bool(payload.get("run_source_scout", True)),
            allow_frontier=bool(payload.get("allow_frontier", True)),
            local_view_model=str(payload.get("local_view_model") or "flux2_dev"),
            local_candidates_per_angle=int(payload.get("local_candidates_per_angle") or 2),
            pass_threshold=float(payload.get("pass_threshold") or 7.8),
            evaluate_existing_views=bool(payload.get("evaluate_existing_views", False)),
            force_regenerate_hero=bool(payload.get("force_regenerate_hero", False)),
            replace_existing_views=bool(payload.get("replace_existing_views", False)),
            custom_hero_directive=str(payload.get("custom_hero_directive") or ""),
            job_manager=self,
            job_id=job["id"],
            progress_cb=_on_prog,
            cancel_check=lambda: bool(
                (self._current_cancel_async and self._current_cancel_async.is_set())
                or (job["id"] in self._canceled_job_ids)
            ),
        )
        final_lbl = (
            f"Cast Sheets Built: {summary['heroes_generated_frontier'] + summary['heroes_generated_local']} hero(s), "
            f"{summary['local_views_generated']} local view(s), {summary['views_passed_local'] + summary['views_passed_after_frontier']} passed, "
            f"{summary['escalated_to_inbox']} escalated to Inbox"
        )
        self._mark_job(
            job["id"],
            progress_current=max(1, summary["forms_processed"]),
            progress_total=max(1, summary["forms_processed"]),
            stage_label=final_lbl,
        )
        await self._broadcast_job(job["id"])
        await self.ws_hub.broadcast("characters_updated", {"project_id": project_id, "sheet_autopilot_summary": summary})
        if summary.get("escalated_to_inbox", 0) > 0:
            await self.ws_hub.broadcast("director_inbox_updated", {"project_id": project_id})

    async def _run_sheet_studio_job(self, job: Dict[str, Any]) -> None:
        """
        Stage C: Native Local Character Sheet Studio job.
        Generates Hero Concept candidates (Stage 1) or Cohesive Multi-Angle Views / Turnaround Sheets (Stage 2)
        locally via ComfyUI FLUX.2 [dev] or Qwen-Image-Edit-2511 and stores them in the form's Target Bank.
        """
        project_id = job["project_id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        form_id = payload.get("form_id")
        source_path_str = payload.get("source_path")
        extra_ref_str = payload.get("extra_ref_path")
        view_angle = str(payload.get("view_angle") or "three_quarter")
        is_sheet = bool(payload.get("is_sheet", view_angle == "turnaround_sheet"))
        prompt_text = str(payload.get("prompt") or "")
        neg_text = str(payload.get("negative_prompt") or config.DEFAULT_STYLE_NEG)
        model_id = str(payload.get("model_id") or "flux2_dev")
        seed = int(payload.get("seed", 7823))
        steps = int(payload.get("steps", 28))
        guidance = float(payload.get("guidance", 4.0))
        width = int(payload.get("width", 1024))
        height = int(payload.get("height", 1024))

        if not source_path_str and payload.get("source_media_id"):
            with db.db_conn() as conn:
                sm_row = conn.execute(
                    "SELECT file_path FROM character_media WHERE id = ?",
                    (payload["source_media_id"],),
                ).fetchone()
                if sm_row and sm_row["file_path"]:
                    source_path_str = sm_row["file_path"]

        if not form_id or not source_path_str or not Path(source_path_str).is_file():
            raise FileNotFoundError("Sheet Studio source reference image missing")

        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            frow = db.row_to_dict(
                conn.execute(
                    """
                    SELECT cf.*, c.series_name, c.name AS character_name, c.entity_category
                    FROM character_forms cf JOIN characters c ON c.id = cf.character_id
                    WHERE cf.id = ?
                    """,
                    (form_id,),
                ).fetchone()
            )
        if not proj or not frow:
            raise RuntimeError("Project or character form not found for Sheet Studio job")

        if not prompt_text.strip():
            prompt_text = workflows.build_studio_hero_prompt(
                character_name=frow["character_name"],
                form_name=frow["name"],
                form_type=frow["form_type"],
                target_description=frow.get("target_description") or frow.get("source_description") or "",
                style_bible=proj.get("default_style_prompt") or config.DEFAULT_STYLE_PROMPT,
                lora_trigger=frow.get("lora_trigger") or "",
                entity_category=frow.get("entity_category") or "character",
            )

        # Tier 1 Taste Memory: Automatically inject learned positive/negative guardrails from prior deletions
        try:
            from . import taste_memory

            with db.db_conn() as conn:
                taste_note = taste_memory.build_taste_prompt_guidance(
                    conn,
                    series_name=frow["series_name"] or "Default Series",
                    form_type=frow.get("form_type") or "",
                    view_angle=view_angle,
                    character_name=frow["character_name"] or "",
                )
            if taste_note and "LEARNED STUDIO PREFERENCES:" not in prompt_text and "STRICTLY AVOID (PREVIOUSLY REJECTED):" not in prompt_text:
                prompt_text = f"{prompt_text.rstrip()} {taste_note}"
        except Exception:
            pass

        f_cfg_studio = frontier.get_frontier_settings()
        st_slot = str((f_cfg_studio.get("routing") or {}).get("image_slot") or "local_comfy").strip().lower()
        st_remote_url = str((f_cfg_studio.get("hardware") or {}).get("remote_comfy_url") or "").strip()
        if not str(model_id or "").startswith(("frontier_", "cloud_")) and st_slot in ("fal", "replicate", "wavespeed"):
            model_id = f"cloud_{st_slot}"

        # Frontier / Cloud Hero Concept path (Google Nano Banana / OpenAI Image / fal.ai / Replicate / WaveSpeedAI — zero local VRAM!)
        if str(model_id or "").startswith(("frontier_", "cloud_")):
            self._mark_job(
                job["id"],
                progress_current=0,
                progress_total=1,
                stage_label=f"Frontier Hero ({str(model_id).replace('frontier_', '')})...",
            )
            await self._broadcast_job(job["id"])

            slug = "".join(ch if ch.isalnum() else "_" for ch in (frow["series_name"] or "default").lower()).strip("_") or "default"
            dst_dir = config.PROJECTS_DIR / "_character_vault" / slug / form_id / "target"
            dst_dir.mkdir(parents=True, exist_ok=True)
            media_id = db.new_id("cmed")
            dst_png = dst_dir / f"{media_id}_{view_angle}.png"
            tmp = dst_png.with_suffix(".tmp.png")
            extra_refs_studio = [Path(extra_ref_str)] if (extra_ref_str and Path(extra_ref_str).is_file()) else None

            f_res = await frontier.run_frontier_image_edit(
                prompt=prompt_text,
                output_path=tmp,
                source_image_path=Path(source_path_str),
                extra_ref_paths=extra_refs_studio,
                requested_model_id=str(model_id),
                width=width,
                height=height,
                exact_resize=False,
                project_id=project_id,
                job_id=job["id"],
                is_automation=False,
            )
            tmp.replace(dst_png)
            if payload.get("lock_outside_base_bbox") and payload.get("base_bbox"):
                await asyncio.to_thread(
                    self._apply_feathered_pixel_lock,
                    Path(source_path_str),
                    dst_png,
                    payload["base_bbox"],
                )
            if payload.get("cleanup_extra_ref") and extra_ref_str:
                Path(extra_ref_str).unlink(missing_ok=True)
            vec = await asyncio.to_thread(embedder.compute_image_embedding, dst_png)
            now = db.utc_now()
            style_profile_id = payload.get("style_profile_id")
            with db.db_conn() as conn:
                eff_style_id = style_profile_id or characters_service.ensure_default_style_profile(
                    conn, frow["series_name"] or "Default Series", project_id=project_id
                )
                has_primary = conn.execute(
                    "SELECT 1 FROM character_media WHERE form_id = ? AND bank = 'target' AND style_profile_id = ? AND is_primary = 1",
                    (form_id, eff_style_id),
                ).fetchone()
                conn.execute(
                    """
                    INSERT INTO character_media (
                        id, form_id, bank, view_angle, file_path, is_primary, is_sheet,
                        origin, origin_model, embedding_json, style_profile_id, created_at
                    ) VALUES (?, ?, 'target', ?, ?, ?, ?, 'studio_frontier', ?, ?, ?, ?)
                    """,
                    (
                        media_id,
                        form_id,
                        view_angle,
                        str(dst_png),
                        0 if has_primary else 1,
                        1 if is_sheet else 0,
                        str(f_res.get("model_used") or model_id),
                        json.dumps(vec) if vec else None,
                        eff_style_id,
                        now,
                    ),
                )
                self_improvement.bank_training_pair(
                    conn,
                    series_name=frow["series_name"] or "Default Series",
                    project_id=project_id,
                    form_id=form_id,
                    pair_kind="character_view",
                    view_angle=view_angle,
                    source_path=source_path_str,
                    target_path=str(dst_png),
                    caption=prompt_text[:400],
                    quality_score=9.2,
                    origin_model=str(f_res.get("model_used") or model_id),
                )
            if payload.get("auto_chain_turnaround"):
                await self._enqueue_auto_turnaround_views(project_id, frow, dst_png, proj)
            self._mark_job(job["id"], progress_current=1, progress_total=1, stage_label="Frontier Hero saved")
            await self._broadcast_job(job["id"])
            await self.ws_hub.broadcast("characters_updated", {"project_id": project_id, "form_id": form_id, "media_id": media_id})
            return

        comfy_url = (
            st_remote_url
            if (st_slot == "remote_comfy" and st_remote_url)
            else (proj.get("comfy_url") or config.DEFAULT_COMFY_URL)
        )
        self._current_comfy_url = comfy_url
        client = ComfyClient(comfy_url)
        pipe_cfg = db.parse_json_col(proj.get("pipeline_config_json"), {})
        keep_warm = bool(pipe_cfg.get("keep_flux_ltx_warm", True))
        await self._ensure_model_loaded(client, model_id, job["id"], keep_flux_ltx_warm=keep_warm)

        flux_loras = []
        if (frow.get("lora_flux_name") or "").strip():
            flux_loras.append(
                {"lora_name": frow["lora_flux_name"].strip(), "strength": float(frow.get("lora_strength") or 0.85)}
            )
        # Tier 4: Auto-stack any active Series Style or DPO LoRA adapter for this series
        try:
            with db.db_conn() as conn:
                s_loras = conn.execute(
                    """
                    SELECT lora_name, lora_path, trigger_word, strength
                    FROM series_lora_adapters
                    WHERE lower(series_name) = lower(?) AND status = 'active'
                    ORDER BY updated_at DESC LIMIT 2
                    """,
                    (frow["series_name"] or "Default Series",),
                ).fetchall()
            # When rotating an already-styled Target Hero (Step 2 multi-angle), cap Series Style LoRA strength at 0.30
            # so a predominantly humanoid/bipedal series LoRA never overrides a spider/beast Hero's body plan!
            is_rotating_target_hero = "/target/" in str(source_path_str or "").replace("\\", "/").lower()
            for sl in s_loras:
                lname = Path(sl["lora_path"]).name if sl["lora_path"] else (sl["lora_name"] or "")
                base_str = float(sl["strength"] or 0.55)
                eff_str = min(base_str, 0.30) if is_rotating_target_hero else min(base_str, 0.55)
                if lname and not any(x["lora_name"] == lname for x in flux_loras):
                    flux_loras.append({"lora_name": lname, "strength": eff_str})
                tw = (sl["trigger_word"] or "").strip()
                if tw and tw.lower() not in prompt_text.lower():
                    prompt_text = f"{tw}, {prompt_text}"
        except Exception:
            pass

        staged: List[Path] = []
        try:
            tag = f"studio_{form_id}_{job['id']}"
            src_rel = await client.stage_input_file_async(Path(source_path_str), f"videepo_stage/{tag}_src.png")
            if not client.is_remote():
                staged.append(client.input_dir / src_rel)
            extra_rels: List[str] = []
            if extra_ref_str and Path(extra_ref_str).is_file():
                erel = await client.stage_input_file_async(Path(extra_ref_str), f"videepo_stage/{tag}_extra.png")
                if not client.is_remote():
                    staged.append(client.input_dir / erel)
                extra_rels.append(erel)

            if model_id == "qwen_edit_2511":
                graph = workflows.build_qwen_keyframe_workflow(
                    input_image_rel=src_rel,
                    output_prefix=f"videepo_stage/{tag}_out",
                    pos_prompt=prompt_text,
                    neg_prompt=neg_text,
                    width=width,
                    height=height,
                    steps=steps,
                    cfg=4.5,
                    seed=seed,
                    denoise=1.0,
                    ref_image2_rel=extra_rels[0] if extra_rels else None,
                )
                save_node_id = "16"
            else:
                graph = workflows.build_flux2_edit_workflow(
                    src_image_rel=src_rel,
                    prompt_text=prompt_text,
                    output_prefix=f"videepo_stage/{tag}_out",
                    width=width,
                    height=height,
                    steps=steps,
                    guidance=guidance,
                    seed=seed,
                    char_ref_rels=extra_rels or None,
                    loras=flux_loras or None,
                    preserve_src_aspect=True,
                )
                save_node_id = "17"

            async def on_prog(val: int, mx: int, label: str) -> None:
                self._mark_job(job["id"], progress_current=val, progress_total=mx, stage_label=label)
                await self._broadcast_job(job["id"])

            async def on_pid(pid: str) -> None:
                self._mark_job(job["id"], comfy_prompt_id=pid)
                await self._broadcast_job(job["id"])

            entry = await self._queue_and_wait_with_oom_retry(
                client,
                graph,
                model_id,
                job["id"],
                on_progress=on_prog,
                on_prompt_id=on_pid,
            )
            outputs = entry.get("outputs") or {}
            imgs = (outputs.get(save_node_id) or {}).get("images") or []
            if not imgs:
                raise RuntimeError(f"ComfyUI Sheet Studio returned no image in node {save_node_id}")

            slug = "".join(ch if ch.isalnum() else "_" for ch in (frow["series_name"] or "default").lower()).strip("_") or "default"
            dst_dir = config.PROJECTS_DIR / "_character_vault" / slug / form_id / "target"
            dst_dir.mkdir(parents=True, exist_ok=True)
            media_id = db.new_id("cmed")
            dst_png = dst_dir / f"{media_id}_{view_angle}.png"
            await client.fetch_output_file_async(imgs[0], dst_png)
            if payload.get("lock_outside_base_bbox") and payload.get("base_bbox"):
                await asyncio.to_thread(
                    self._apply_feathered_pixel_lock,
                    Path(source_path_str),
                    dst_png,
                    payload["base_bbox"],
                )

            vec = await asyncio.to_thread(embedder.compute_image_embedding, dst_png)
            now = db.utc_now()
            style_profile_id = payload.get("style_profile_id")
            with db.db_conn() as conn:
                eff_style_id = style_profile_id or characters_service.ensure_default_style_profile(
                    conn, frow["series_name"] or "Default Series", project_id=project_id
                )
                has_primary = conn.execute(
                    "SELECT 1 FROM character_media WHERE form_id = ? AND bank = 'target' AND style_profile_id = ? AND is_primary = 1",
                    (form_id, eff_style_id),
                ).fetchone()
                used_origin_model = (
                    f"{model_id}+lora:{','.join(Path(x['lora_name']).stem for x in flux_loras)}"
                    if (flux_loras and model_id != "qwen_edit_2511")
                    else model_id
                )
                conn.execute(
                    """
                    INSERT INTO character_media (
                        id, form_id, bank, view_angle, file_path, is_primary, is_sheet, origin, origin_model, embedding_json, style_profile_id, created_at
                    ) VALUES (?, ?, 'target', ?, ?, ?, ?, 'studio_generated', ?, ?, ?, ?)
                    """,
                    (
                        media_id,
                        form_id,
                        view_angle,
                        str(dst_png),
                        0 if has_primary else 1,
                        1 if is_sheet else 0,
                        used_origin_model,
                        json.dumps(vec) if vec else None,
                        eff_style_id,
                        now,
                    ),
                )
            if payload.get("auto_chain_turnaround"):
                await self._enqueue_auto_turnaround_views(project_id, frow, dst_png, proj)
            await self.ws_hub.broadcast("characters_updated", {"project_id": project_id, "form_id": form_id, "media_id": media_id})
        finally:
            for sp in staged:
                sp.unlink(missing_ok=True)
            if payload.get("cleanup_extra_ref") and extra_ref_str:
                Path(extra_ref_str).unlink(missing_ok=True)

    async def _enqueue_auto_turnaround_views(
        self,
        project_id: str,
        frow: Dict[str, Any],
        hero_png: Path,
        proj: Dict[str, Any],
    ) -> None:
        """Chain Step 2 local FLUX.2 cohesive multi-angle turnaround views automatically after an auto-created Hero."""
        ecat = (frow.get("entity_category") or "character").lower()
        target_views = (
            ["side", "back", "top"]
            if ecat == "ship"
            else (["wide", "closeup"] if ecat == "base" else ["front", "side", "back", "closeup"])
        )
        for ang in target_views:
            v_prompt = workflows.build_studio_view_prompt(
                character_name=frow["character_name"],
                form_name=frow["name"],
                form_type=frow["form_type"],
                view_angle=ang,
                target_description=frow.get("target_description") or "",
                style_bible=proj.get("default_style_prompt") or config.DEFAULT_STYLE_PROMPT,
                has_source_ref=False,
                lora_trigger=frow.get("lora_trigger") or "",
                entity_category=ecat,
            )
            await self.enqueue_job(
                project_id=project_id,
                job_type="sheet_studio",
                model_id="flux2_dev",
                stage_label=f"Auto-Turnaround ({ang}): {frow['character_name']} — {frow['name']}",
                payload={
                    "form_id": frow["id"],
                    "source_path": str(hero_png),
                    "view_angle": ang,
                    "prompt": v_prompt,
                    "model_id": "flux2_dev",
                },
            )

    @staticmethod
    def _apply_feathered_pixel_lock(base_path: Path, generated_path: Path, base_bbox: List[int]) -> None:
        """Composite generated pixels strictly inside `base_bbox` (soft-feathered) onto original `base_path` outside."""
        with Image.open(base_path) as b_im, Image.open(generated_path) as g_im:
            base_rgb = b_im.convert("RGB")
            gen_rgb = g_im.convert("RGB")
            if gen_rgb.size != base_rgb.size:
                gen_rgb = gen_rgb.resize(base_rgb.size, Image.Resampling.LANCZOS)
            w, h = base_rgb.size
            x1 = max(0, min(w - 1, int(round(base_bbox[0] / 1000.0 * w))))
            y1 = max(0, min(h - 1, int(round(base_bbox[1] / 1000.0 * h))))
            x2 = max(x1 + 2, min(w, int(round(base_bbox[2] / 1000.0 * w))))
            y2 = max(y1 + 2, min(h, int(round(base_bbox[3] / 1000.0 * h))))
            mask = Image.new("L", (w, h), 0)
            draw = ImageDraw.Draw(mask)
            draw.rounded_rectangle([x1, y1, x2, y2], radius=max(8, int(min(x2 - x1, y2 - y1) * 0.12)), fill=255)
            blur_r = max(6, int(min(x2 - x1, y2 - y1) * 0.08))
            mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_r))
            blended = Image.composite(gen_rgb, base_rgb, mask)
            tmp = generated_path.with_suffix(".lock.png")
            blended.save(tmp, format="PNG")
            tmp.replace(generated_path)

    async def _run_merge_job(self, job: Dict[str, Any]) -> None:
        project_id = job["project_id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        chunk_ids: List[str] = payload.get("chunk_ids") or []
        name: str = payload.get("name") or "Merged Cut"
        crf: int = int(payload.get("crf", 18))

        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            if not proj:
                raise RuntimeError("Project not found")
            if chunk_ids:
                placeholders = ",".join("?" for _ in chunk_ids)
                rows = conn.execute(
                    f"""
                    SELECT c.*, vt.id AS active_video_take_id, vt.file_path AS rendered_path
                    FROM chunks c
                    LEFT JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1
                    WHERE c.project_id = ? AND c.id IN ({placeholders})
                      AND (vt.id IS NOT NULL OR COALESCE(c.processing_policy, 'render') = 'passthrough_credits')
                    ORDER BY c.chunk_index ASC
                    """,
                    [project_id, *chunk_ids],
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.*, vt.id AS active_video_take_id, vt.file_path AS rendered_path
                    FROM chunks c
                    LEFT JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1
                    WHERE c.project_id = ?
                      AND (vt.id IS NOT NULL OR COALESCE(c.processing_policy, 'render') = 'passthrough_credits')
                    ORDER BY c.chunk_index ASC
                    """,
                    (project_id,),
                ).fetchall()

        if not rows:
            raise RuntimeError("No rendered video takes available for the selected chunks")

        items: List[Dict[str, Any]] = []
        take_ids: List[str] = []
        for r in rows:
            d = dict(r)
            src_clip = d.get("source_clip_av_path") or d.get("source_clip_raw_path")
            if not src_clip:
                raise RuntimeError(f"Source clip missing for chunk {d['chunk_index']:04d}")
            eff_rendered = d["rendered_path"] if (d.get("rendered_path") and Path(d["rendered_path"]).is_file()) else src_clip
            items.append({
                "chunk_index": d["chunk_index"],
                "start_sec": d["start_sec"],
                "duration_sec": d["duration_sec"],
                "rendered_path": eff_rendered,
                "source_clip_path": src_clip,
            })
            take_ids.append(d["active_video_take_id"] or "passthrough_credits")

        merge_id = db.new_id("mrg")
        merges_dir = Path(proj["work_dir"]) / "merges"
        out_ren = merges_dir / f"{merge_id}_rendered.mp4"
        out_src = merges_dir / f"{merge_id}_source_ref.mp4"
        source_ep = Path(proj["source_video_path"]) if proj.get("source_video_path") else None

        self._mark_job(job["id"], stage_label=f"Merging {len(items)} chunk(s) + building Side-by-Side reference...")
        await self._broadcast_job(job["id"])

        res = await asyncio.to_thread(
            media.merge_chunks_with_source_ref,
            items,
            source_ep,
            int(proj["width"]),
            int(proj["height"]),
            float(proj["effective_fps"]),
            out_ren,
            out_src,
            crf,
        )

        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO merges (
                    id, project_id, name, chunk_indices_json, video_take_ids_json,
                    is_contiguous, rendered_path, source_ref_path, duration_sec, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    merge_id,
                    project_id,
                    name,
                    json.dumps(res["chunk_indices"]),
                    json.dumps(take_ids),
                    1 if res["is_contiguous"] else 0,
                    res["rendered_path"],
                    res["source_ref_path"],
                    res["duration_sec"],
                    db.utc_now(),
                ),
            )

        # Phase 1: Write SHA-256 + CFR/audio-sync export manifest alongside every merged master
        try:
            from . import profile_engine
            with db.db_conn() as conn:
                resolved = profile_engine.resolve_export_preset(conn, project_id=project_id)
            rp = Path(res["rendered_path"])
            if rp.is_file():
                await asyncio.to_thread(
                    profile_engine.write_export_manifest,
                    rp,
                    project_id=project_id,
                    resolved_preset=resolved,
                    merge_id=merge_id,
                )
        except Exception:
            pass

        await self.ws_hub.broadcast("merge_created", {"project_id": project_id, "merge_id": merge_id})

    def _save_video_take(
        self,
        *,
        chunk_id: str,
        version: int,
        model_id: str,
        file_path: Path,
        keyframe_take_id: Optional[str] = None,
        prompt_used: str = "",
        neg_prompt_used: str = "",
        params: Optional[Dict[str, Any]] = None,
        source_in_frame: Optional[int] = None,
        source_out_frame: Optional[int] = None,
        activate: bool = True,
    ) -> str:
        take_id = db.new_id("vt")
        with db.db_conn() as conn:
            if activate:
                conn.execute("UPDATE video_takes SET is_active = 0 WHERE chunk_id = ?", (chunk_id,))
            conn.execute(
                """
                INSERT INTO video_takes (
                    id, chunk_id, version, model_id, file_path, keyframe_take_id,
                    prompt_used, neg_prompt_used, params_json, source_in_frame, source_out_frame,
                    is_favorite, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    take_id,
                    chunk_id,
                    int(version),
                    str(model_id),
                    str(file_path),
                    keyframe_take_id,
                    prompt_used,
                    neg_prompt_used,
                    json.dumps(params or {}),
                    source_in_frame,
                    source_out_frame,
                    1 if activate else 0,
                    db.utc_now(),
                ),
            )
            conn.execute("UPDATE chunks SET continuity_stale = 0 WHERE id = ?", (chunk_id,))
        return take_id

    async def _run_style_shift_layer_job(self, job: Dict[str, Any]) -> None:
        """
        Execute an EEAAO rapid style-shift job (`full_frame` beat montage or `sam3_mask` selective
        object/clothing/character overlay) and publish the resulting transparent WebM alpha layer
        onto `G2`/`G3+` (or as a new non-destructive `video_take` for full-frame mode).
        """
        import numpy as np
        from . import style_shift
        from .routes import nle as nle_routes

        project_id = job["project_id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        chunk_id = payload.get("chunk_id") or job.get("chunk_id")
        if not chunk_id:
            raise ValueError("Missing chunk_id for style_shift_layer job")

        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            chunk = db.row_to_dict(
                conn.execute("SELECT * FROM chunks WHERE id = ? AND project_id = ?", (chunk_id, project_id)).fetchone()
            )
            if not proj or not chunk:
                raise RuntimeError("Project or chunk not found")
            analysis_row = db.row_to_dict(
                conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone()
            )
            base_vid_path: Optional[Path] = None
            req_vt_id = payload.get("video_take_id")
            if req_vt_id:
                vt = conn.execute(
                    "SELECT file_path FROM video_takes WHERE id = ? AND chunk_id = ?",
                    (req_vt_id, chunk_id),
                ).fetchone()
                if vt and Path(vt["file_path"]).is_file():
                    base_vid_path = Path(vt["file_path"])
            if base_vid_path is None:
                vt_act = conn.execute(
                    "SELECT file_path FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                    (chunk_id,),
                ).fetchone()
                if vt_act and Path(vt_act["file_path"]).is_file():
                    base_vid_path = Path(vt_act["file_path"])
            ver_row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_v FROM video_takes WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
            next_vid_ver = int(ver_row["max_v"]) + 1 if ver_row else 1

        src_clip_str = chunk.get("source_clip_raw_path") or chunk.get("source_clip_av_path")
        if not src_clip_str or not Path(src_clip_str).is_file():
            raise FileNotFoundError(f"Source chunk clip missing for chunk #{int(chunk['chunk_index']):04d}")
        src_clip = Path(src_clip_str)
        audio_clip = (
            Path(chunk["source_clip_av_path"])
            if chunk.get("source_clip_av_path") and Path(chunk["source_clip_av_path"]).is_file()
            else src_clip
        )

        cidx = int(chunk["chunk_index"])
        width = int(proj["width"])
        height = int(proj["height"])
        fps = float(proj.get("effective_fps") or 16.0)
        orig_n = max(1, int(chunk.get("original_frame_count") or 1))
        work_dir = Path(proj["work_dir"])

        clip_in = max(0, int(payload.get("in_frame") or 0))
        clip_out = int(payload.get("out_frame") or orig_n)
        if clip_out <= clip_in:
            clip_out = orig_n
        total_f = max(1, clip_out - clip_in)
        tl_start = max(0, int(payload.get("start_frame") or 0))
        scope = str(payload.get("scope") or "sam3_mask")
        target_track = str(payload.get("track") or "G2").strip().upper()
        if not target_track.startswith("G") or target_track == "G1":
            target_track = "G2"
        output_target = str(payload.get("output_target") or "layer")
        transition = str(payload.get("transition") or "hard_cut")
        transition_frames = int(payload.get("transition_frames") or 4)
        feather_px = int(payload.get("feather_px") if payload.get("feather_px") is not None else 3)
        dilate_px = int(payload.get("dilate_px") if payload.get("dilate_px") is not None else 1)
        mask_prompt = str(payload.get("source_mask_prompt") or payload.get("mask_prompt") or "").strip()
        target_mask_prompt = str(payload.get("target_mask_prompt") or "").strip()
        replacement_prompt = str(payload.get("replacement_prompt") or "").strip()
        replacement_form_id = str(payload.get("replacement_character_form_id") or "").strip() or None
        auto_clean_plate = bool(payload.get("auto_clean_plate", True))
        clean_plate_dilate_px = max(4, min(48, int(payload.get("clean_plate_dilate_px") or 16)))
        blocking_mode = str(payload.get("blocking_mode") or "auto").strip().lower()
        if blocking_mode not in ("auto", "blender_3d", "motion_guide_2d"):
            blocking_mode = "auto"
        occluder_mask_prompt = str(payload.get("occluder_mask_prompt") or "").strip()
        prop_shape = str(payload.get("prop_shape") or "auto").strip().lower()
        if prop_shape not in ("auto", "wheel", "box", "cylinder"):
            prop_shape = "auto"
        mask_source = str(payload.get("mask_source") or "base_render")
        threshold = float(payload.get("threshold") or 0.40)

        beats = style_shift.normalize_style_shift_beats(
            payload.get("beats") or [],
            total_f,
            base_style_id=proj.get("active_style_profile_id"),
            fill_gaps_with_base=(scope == "full_frame"),
        )
        alt_beats = [(i, b) for i, b in enumerate(beats) if not (b.get("reuse_base") and base_vid_path)]
        if scope == "sam3_replace":
            # Source SAM3 + clean-plate KF + clean-plate H3 + per-beat (rep KF + rep H3) + target SAM3 + compose
            total_steps = 3 + max(1, len(alt_beats) * 2) + 2
        else:
            total_steps = (1 if scope == "sam3_mask" else 0) + max(1, len(alt_beats) * 2) + 1
        step_cur = 0

        comfy_url = str(proj.get("comfy_url") or config.DEFAULT_COMFY_URL)
        self._current_comfy_url = comfy_url
        client = ComfyClient(comfy_url)
        f_cfg = frontier.get_frontier_settings()
        has_google_kf = bool(str((f_cfg.get("google") or {}).get("api_key") or "").strip()) and not bool(
            f_cfg.get("strict_local_only", False)
        )

        shift_id = db.new_id("shft")
        tmp_dir = work_dir / "style_shift_tmp" / shift_id
        tmp_dir.mkdir(parents=True, exist_ok=True)
        staged: List[Path] = []
        matte_frames: List[Any] = []
        preview_file: Optional[str] = None
        target_preview_file: Optional[str] = None
        clean_plate_take_id: Optional[str] = None

        try:
            # Decode base video frames (used for zero-GPU reuse beats, clean-plate compositing & backdrop)
            base_frames: Optional[List[Any]] = None
            if base_vid_path and base_vid_path.is_file():
                base_frames = await asyncio.to_thread(
                    style_shift.read_video_frames,
                    base_vid_path,
                    target_size=(width, height),
                    in_frame=clip_in,
                    out_frame=clip_out,
                )

            # Optional multi-layer composite frames (G1 + active lower G2+ layers below target_track)
            composite_frames: Optional[List[Any]] = None
            composite_clip_mp4: Optional[Path] = None
            if mask_source == "composite":
                with db.db_conn() as conn:
                    _, cur_rev_c = nle_routes._ensure_sequence(conn, proj)
                    cur_tl_c = db.parse_json_col(cur_rev_c.get("timeline_json"), {"version": 1, "items": [], "layers": []})
                raw_bg = (
                    base_frames
                    if base_frames
                    else await asyncio.to_thread(
                        style_shift.read_video_frames,
                        src_clip,
                        target_size=(width, height),
                        in_frame=clip_in,
                        out_frame=clip_out,
                    )
                )
                composite_frames = await asyncio.to_thread(
                    style_shift.composite_nle_layers_over_base,
                    raw_bg,
                    cur_tl_c.get("layers") or [],
                    layers_dir=nle_routes._layers_dir(work_dir),
                    chunk_tl_start=tl_start,
                    target_track=target_track,
                )
                if composite_frames:
                    composite_clip_mp4 = tmp_dir / "composite_lower_layers.mp4"
                    await asyncio.to_thread(
                        style_shift.write_bgr_frames_to_mp4, composite_frames, composite_clip_mp4, fps=fps
                    )

            # ------------------------------------------------------------------
            # PHASE 4 PATH: True Object / Character Replacement (`sam3_replace`)
            # 1) Source SAM3 -> generous dilation -> G1 Clean-Plate Inpainting
            # 2) Silhouette-free Replacement Keyframe + Loose Motion Transfer
            # 3) Target-Side SAM3 on NEW rendered beat clip -> WebM VP9 Alpha
            # ------------------------------------------------------------------
            if scope == "sam3_replace":
                h3_w, h3_h = media.compute_h3_dims(width, height, 0.65)
                h3_turbo_lora = workflows.resolve_minimax_h3_turbo_lora("lightx2v_silver_8s")
                avail_nodes = await client.get_available_nodes()
                h3_attn = (
                    "comfy kitchen attention"
                    if (not avail_nodes or "ModelAttentionBackend" in avail_nodes)
                    else "pytorch attention"
                )
                h3_model_warm = False

                # Step 4.1: Track source subject/object to remove via SAM 3.1
                self._mark_job(
                    job["id"],
                    progress_current=step_cur,
                    progress_total=total_steps,
                    stage_label=f"Replace #{cidx:04d}: SAM3 source removal mask '{mask_prompt[:24]}'...",
                )
                await self._broadcast_job(job["id"])

                mask_seg_mp4 = tmp_dir / "src_remove_seg.mp4"
                if mask_source == "composite" and composite_clip_mp4 and composite_clip_mp4.is_file():
                    mask_seg_mp4 = composite_clip_mp4
                else:
                    mask_input_src = (
                        base_vid_path
                        if (mask_source == "base_render" and base_vid_path and base_vid_path.is_file())
                        else src_clip
                    )
                    await asyncio.to_thread(
                        style_shift.slice_source_segment,
                        mask_input_src,
                        mask_seg_mp4,
                        start_frame=clip_in,
                        end_frame=clip_out,
                        width=width,
                        height=height,
                        fps=fps,
                    )
                underlay_frames = (
                    composite_frames
                    if (mask_source == "composite" and composite_frames)
                    else base_frames
                    if base_frames
                    else await asyncio.to_thread(style_shift.read_video_frames, mask_seg_mp4, target_size=(width, height))
                )
                while len(underlay_frames) < total_f:
                    underlay_frames.append(underlay_frames[-1].copy())
                underlay_frames = underlay_frames[:total_f]

                vid_rel = client.stage_input_file(mask_seg_mp4, f"videepo_stage/{shift_id}_src_rm.mp4")
                staged.append(client.input_dir / vid_rel)
                sam_rm_graph = workflows.build_sam3_video_mask_workflow(
                    src_video_rel=vid_rel,
                    mask_prompt=mask_prompt or "foreground subject",
                    output_prefix=f"videepo_stage/{shift_id}_src_matte",
                    fps=fps,
                    threshold=threshold,
                    max_objects=12,
                    detect_interval=1,
                )
                sam_rm_entry = await client.queue_and_wait(sam_rm_graph, timeout_sec=600)
                out9 = (sam_rm_entry.get("outputs") or {}).get("9") or {}
                rm_saved = out9.get("images") or out9.get("videos") or []
                if not rm_saved:
                    raise RuntimeError("SAM3 source removal workflow returned no matte output")
                src_matte_mp4 = tmp_dir / "src_remove_matte.mp4"
                await client.fetch_output_file_async(rm_saved[0], src_matte_mp4)
                raw_src_mattes = await asyncio.to_thread(
                    style_shift.read_video_frames, src_matte_mp4, target_size=(width, height)
                )
                dilated_src_mattes = await asyncio.to_thread(
                    style_shift.dilate_matte_frames,
                    raw_src_mattes,
                    dilate_px=clean_plate_dilate_px,
                    target_size=(width, height),
                )
                layers_dir = nle_routes._layers_dir(work_dir)
                layers_dir.mkdir(parents=True, exist_ok=True)
                preview_file = f"{shift_id}_c{cidx:04d}_source_mask.png"
                await asyncio.to_thread(
                    style_shift.build_mask_preview_strip,
                    underlay_frames,
                    dilated_src_mattes,
                    layers_dir / preview_file,
                    num_tiles=6,
                )
                step_cur += 1

                # Step 4.2: Build silhouette-erased Telea guide + AI Clean-Plate Frame 0
                self._mark_job(
                    job["id"],
                    progress_current=step_cur,
                    progress_total=total_steps,
                    stage_label=f"Replace #{cidx:04d}: Inpainting clean background plate anchor...",
                )
                await self._broadcast_job(job["id"])

                telea_clean_frames = await asyncio.to_thread(
                    style_shift.inpaint_video_frames_telea,
                    underlay_frames,
                    dilated_src_mattes,
                    inpaint_radius=9,
                )
                telea_f0_png = tmp_dir / "clean_telea_f0.png"
                cv2.imwrite(str(telea_f0_png), telea_clean_frames[0])
                clean_f0_png = tmp_dir / "clean_plate_f0.png"
                clean_prompt = (
                    f"CLEAN BACKGROUND PLATE INPAINT: Seamlessly restore and reconstruct the blurred/inpainted "
                    f"area in image 1 where '{mask_prompt}' was removed into crisp, realistic empty background "
                    f"scenery, walls, deck, floor, and lighting matching the exact surrounding environment. "
                    f"Keep EVERY unmasked region, camera angle, framing, and lighting 100% identical to image 1. "
                    f"Strictly empty background — DO NOT draw any trace, silhouette, ears, tail, spokes, shadows, "
                    f"or replacement of '{mask_prompt}'."
                )
                if has_google_kf:
                    await _checked_keyframe_edit(
                        prompt=clean_prompt,
                        output_path=clean_f0_png,
                        source_image_path=telea_f0_png,
                        extra_ref_paths=None,
                        requested_model_id="frontier_nano_banana",
                        width=width,
                        height=height,
                        exact_resize=True,
                        project_id=project_id,
                        job_id=job["id"],
                        is_automation=False,
                    )
                else:
                    use_qwen_cp = bool(avail_nodes and "TextEncodeQwenImageEditPlus" in avail_nodes)
                    if use_qwen_cp:
                        # Empirically verified: Qwen-Image-Edit-2511 at denoise=1.0 directly on raw Frame 0
                        # removes foreground subjects cleanly (~0.976 background edge lock) without Telea smudges.
                        await self._ensure_model_loaded(client, "qwen_edit_2511", job["id"], keep_flux_ltx_warm=False)
                        raw_f0_png = tmp_dir / "clean_raw_f0.png"
                        cv2.imwrite(str(raw_f0_png), underlay_frames[0])
                        cp_src_rel = client.stage_input_file(raw_f0_png, f"videepo_stage/{shift_id}_cp_raw_f0.png")
                        staged.append(client.input_dir / cp_src_rel)
                        qwen_cp_prompt = (
                            f"Remove '{mask_prompt}' completely from image 1 so only the empty background scenery, "
                            f"walls, floor, props, and lighting remain 100% identical to image 1 with nobody/nothing "
                            f"where '{mask_prompt}' stood."
                        )
                        cp_graph = workflows.build_qwen_keyframe_workflow(
                            input_image_rel=cp_src_rel,
                            output_prefix=f"videepo_stage/{shift_id}_cp_kf",
                            pos_prompt=qwen_cp_prompt,
                            neg_prompt=f"{mask_prompt}, shadow silhouette, smudge, blurry",
                            width=width,
                            height=height,
                            steps=26,
                            cfg=4.5,
                            seed=77 + cidx * 13,
                            denoise=1.0,
                        )
                        cp_entry = await client.queue_and_wait(cp_graph, timeout_sec=600)
                        cp_imgs = ((cp_entry.get("outputs") or {}).get("16") or {}).get("images") or []
                        if not cp_imgs:
                            raise RuntimeError("Qwen-Image-Edit-2511 returned no clean-plate keyframe")
                        await client.fetch_output_file_async(cp_imgs[0], clean_f0_png)
                    else:
                        await self._ensure_model_loaded(client, "flux2_dev", job["id"], keep_flux_ltx_warm=False)
                        cp_src_rel = client.stage_input_file(telea_f0_png, f"videepo_stage/{shift_id}_cp_f0.png")
                        staged.append(client.input_dir / cp_src_rel)
                        cp_graph = workflows.build_flux2_edit_workflow(
                            src_image_rel=cp_src_rel,
                            prompt_text=clean_prompt,
                            output_prefix=f"videepo_stage/{shift_id}_cp_kf",
                            width=width,
                            height=height,
                            steps=24,
                            guidance=4.0,
                            seed=77 + cidx * 13,
                        )
                        cp_entry = await client.queue_and_wait(cp_graph, timeout_sec=600)
                        cp_imgs = ((cp_entry.get("outputs") or {}).get("17") or {}).get("images") or []
                        if not cp_imgs:
                            raise RuntimeError("FLUX.2 returned no clean-plate keyframe")
                        await client.fetch_output_file_async(cp_imgs[0], clean_f0_png)
                step_cur += 1

                # Step 4.3: Propagate clean background plate temporally via MiniMax H3 FFP on Telea guide
                self._mark_job(
                    job["id"],
                    progress_current=step_cur,
                    progress_total=total_steps,
                    stage_label=f"Replace #{cidx:04d}: Rendering temporally stable G1 clean plate ({total_f}f)...",
                )
                await self._broadcast_job(job["id"])

                if total_f <= 1:
                    cp_fr = cv2.imread(str(clean_f0_png))
                    raw_clean_frames = [cv2.resize(cp_fr, (width, height), interpolation=cv2.INTER_AREA)]
                else:
                    telea_guide_mp4 = tmp_dir / "clean_telea_guide.mp4"
                    await asyncio.to_thread(style_shift.write_bgr_frames_to_mp4, telea_clean_frames, telea_guide_mp4, fps=fps)
                    cp_pad_mp4 = tmp_dir / "clean_h3_pad.mp4"
                    await asyncio.to_thread(
                        media.prepare_h3_padded_clip, telea_guide_mp4, cp_pad_mp4, h3_w, h3_h, total_f, reverse=False
                    )
                    cp_h3_n = media.next_h3_17n_plus_5(total_f)
                    await self._ensure_model_loaded(client, "minimax_h3", job["id"], keep_flux_ltx_warm=False)
                    h3_model_warm = True
                    cp_vid_rel = client.stage_input_file(cp_pad_mp4, f"videepo_stage/{shift_id}_cp_pad.mp4")
                    staged.append(client.input_dir / cp_vid_rel)
                    cp_ref_rel = client.stage_input_file(clean_f0_png, f"videepo_stage/{shift_id}_cp_ref.png")
                    staged.append(client.input_dir / cp_ref_rel)
                    cp_h3_prompt = workflows.format_minimax_h3_prompt(
                        f"Clean empty background plate matching <Picture 1>. Maintain stable background textures, "
                        f"camera motion, and lighting with zero foreground objects or remnants of '{mask_prompt}'.",
                        h3_mode="ffp",
                        num_char_sheets=0,
                        reverse_pass=False,
                    )
                    cp_h3_graph = workflows.build_minimax_h3_workflow(
                        src_video_rel=cp_vid_rel,
                        ref_image_rels=[cp_ref_rel],
                        prompt_text=cp_h3_prompt,
                        output_prefix=f"videepo_stage/{shift_id}_cp_clip",
                        width=h3_w,
                        height=h3_h,
                        h3_length=cp_h3_n,
                        h3_mode="ffp",
                        steps=8,
                        shift_video=10.0,
                        shift_audio=3.0,
                        task_lora_strength=1.0,
                        turbo_lora=h3_turbo_lora,
                        quality_lora="none",
                        quality_lora_strength=0.0,
                        ref_image_size="match",
                        seed=201 + cidx * 19,
                        attention_backend=h3_attn,
                        reverse_pass=False,
                    )
                    cp_h3_entry = await client.queue_and_wait(cp_h3_graph, timeout_sec=900)
                    cp_out30 = (cp_h3_entry.get("outputs") or {}).get("30") or {}
                    cp_vids = cp_out30.get("images") or cp_out30.get("videos") or []
                    if not cp_vids:
                        raise RuntimeError("MiniMax H3 returned no clean-plate video")
                    cp_raw_mp4 = tmp_dir / "clean_plate_raw.mp4"
                    await client.fetch_output_file_async(cp_vids[0], cp_raw_mp4)
                    raw_clean_frames = await asyncio.to_thread(
                        style_shift.read_video_frames, cp_raw_mp4, target_size=(width, height), in_frame=0, out_frame=total_f
                    )

                # Pixel-lock all unmasked background regions from original G1 while blending clean plate into removal hole
                clean_plate_frames = await asyncio.to_thread(
                    style_shift.composite_clean_plate_over_base,
                    underlay_frames,
                    raw_clean_frames,
                    dilated_src_mattes,
                    feather_px=6,
                )
                if auto_clean_plate:
                    out_dir = work_dir / "rendered_clips" / f"chunk_{cidx:04d}"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    cp_take_mp4 = out_dir / f"take_{next_vid_ver:03d}.mp4"
                    await asyncio.to_thread(
                        style_shift.write_bgr_frames_to_mp4,
                        clean_plate_frames,
                        cp_take_mp4,
                        fps=fps,
                        audio_source=audio_clip,
                    )
                    clean_plate_take_id = self._save_video_take(
                        chunk_id=chunk_id,
                        version=next_vid_ver,
                        model_id="minimax_h3",
                        file_path=cp_take_mp4,
                        keyframe_take_id=None,
                        prompt_used=f"SAM3 Clean Plate (removed '{mask_prompt}', dilate={clean_plate_dilate_px}px)",
                        neg_prompt_used="",
                        params={
                            "clean_plate": {
                                "source_mask_prompt": mask_prompt,
                                "clean_plate_dilate_px": clean_plate_dilate_px,
                                "mask_source": mask_source,
                            }
                        },
                        source_in_frame=chunk.get("source_in_frame"),
                        source_out_frame=chunk.get("source_out_frame"),
                    )
                    next_vid_ver += 1
                    await self.ws_hub.broadcast("chunk_updated", {"project_id": project_id, "chunk_id": chunk_id})
                step_cur += 1

                # Step 4.4: Optional Headless Blender Track B 3D IK + ShaderNodeHoldout Blocking
                # Hybrid dual-transport: runs local Blender if installed, else offloads to videepo-gpu-agent!
                from . import blender_blocking, pose_router

                rep_char_name: Optional[str] = None
                rep_entity_category: Optional[str] = None
                rep_form_row: Optional[Dict[str, Any]] = None
                if replacement_form_id:
                    with db.db_conn() as conn:
                        rfr = conn.execute(
                            """
                            SELECT cf.*, c.name AS character_name, c.series_name, c.entity_category
                            FROM character_forms cf
                            JOIN characters c ON c.id = cf.character_id
                            WHERE cf.id = ?
                            """,
                            (replacement_form_id,),
                        ).fetchone()
                        if rfr:
                            rep_form_row = dict(rfr)
                            rep_char_name = f"{rep_form_row['character_name']} ({rep_form_row['name']})"
                            rep_entity_category = rep_form_row.get("entity_category")

                eff_target_mask_prompt = style_shift.resolve_default_target_mask_prompt(
                    target_mask_prompt,
                    replacement_prompt,
                    rep_char_name,
                )
                sam3_target_query = (
                    style_shift.sam3_visual_noun_for_cast(rep_entity_category)
                    if (rep_char_name and eff_target_mask_prompt == rep_char_name)
                    else eff_target_mask_prompt
                )

                local_blender_bin = pose_router.resolve_blender_binary()
                remote_blender_ok = False
                if not local_blender_bin and gpu_agent_client.is_configured():
                    r_st = await asyncio.to_thread(gpu_agent_client.get_remote_blender_status_sync)
                    remote_blender_ok = bool(r_st.get("available"))
                blender_available = bool(local_blender_bin or remote_blender_ok)

                _rep_low = f"{replacement_prompt} {rep_char_name or ''}".lower()
                _looks_humanoid_swap = bool(
                    replacement_form_id
                    or any(
                        tok in _rep_low
                        for tok in (
                            "person", "man", "woman", "captain", "pilot", "character",
                            "human", "soldier", "sailor", "warrior", "robot", "mech", "einar",
                        )
                    )
                )
                want_blender_track_b = (
                    blender_available
                    and blocking_mode != "motion_guide_2d"
                    and (
                        blocking_mode == "blender_3d"
                        or bool(occluder_mask_prompt)
                        or _looks_humanoid_swap
                    )
                )

                prop_occ_mattes: List[Any] = []
                blender_res: Optional[blender_blocking.BlenderBlockingResult] = None
                if want_blender_track_b:
                    try:
                        if occluder_mask_prompt:
                            self._mark_job(
                                job["id"],
                                progress_current=step_cur,
                                progress_total=total_steps,
                                stage_label=f"Replace #{cidx:04d}: SAM3 3D holdout prop '{occluder_mask_prompt[:22]}'...",
                            )
                            await self._broadcast_job(job["id"])
                            await self._ensure_model_loaded(client, "sam3", job["id"], keep_flux_ltx_warm=False)
                            sam_occ_graph = workflows.build_sam3_video_mask_workflow(
                                src_video_rel=vid_rel,
                                mask_prompt=occluder_mask_prompt,
                                output_prefix=f"videepo_stage/{shift_id}_occ_matte",
                                fps=fps,
                                threshold=threshold,
                                max_objects=6,
                                detect_interval=1,
                            )
                            sam_occ_entry = await client.queue_and_wait(sam_occ_graph, timeout_sec=600)
                            occ_out9 = (sam_occ_entry.get("outputs") or {}).get("9") or {}
                            occ_saved = occ_out9.get("images") or occ_out9.get("videos") or []
                            if occ_saved:
                                occ_matte_mp4 = tmp_dir / "prop_occ_matte.mp4"
                                await client.fetch_output_file_async(occ_saved[0], occ_matte_mp4)
                                prop_occ_mattes = await asyncio.to_thread(
                                    style_shift.read_video_frames, occ_matte_mp4, target_size=(width, height)
                                )

                        self._mark_job(
                            job["id"],
                            progress_current=step_cur,
                            progress_total=total_steps,
                            stage_label=(
                                f"Replace #{cidx:04d}: Headless Blender 3D IK + Holdout blocking "
                                f"({'local' if local_blender_bin else 'GPU agent'}, {total_f}f)..."
                            ),
                        )
                        await self._broadcast_job(job["id"])
                        b_spec = await asyncio.to_thread(
                            blender_blocking.build_blocking_spec,
                            width=width,
                            height=height,
                            frame_count=total_f,
                            source_mattes=raw_src_mattes,
                            occluder_mattes=prop_occ_mattes,
                            prop_shape=prop_shape,
                            replacement_prompt=replacement_prompt,
                            character_description=(rep_form_row.get("target_description") or "") if rep_form_row else "",
                        )
                        blender_res = await asyncio.to_thread(
                            blender_blocking.execute_blocking_sync,
                            b_spec,
                            clean_plate_frames,
                            tmp_dir / "blender_track_b",
                            blender_bin=local_blender_bin,
                            allow_remote_gpu_agent=True,
                        )
                    except Exception as b_exc:
                        logger.warning("Headless Blender Track B failed for chunk #%04d; falling back to Track A 2D guide: %s", cidx, b_exc)
                        blender_res = None

                beat_frames_by_idx: Dict[int, List[Any]] = {}
                for b_num, (b_idx, beat) in enumerate(alt_beats, start=1):
                    b_sf = int(beat["start_frame"])
                    b_ef = int(beat["end_frame"])
                    b_len = max(1, b_ef - b_sf)
                    sp_id = str(beat["style_profile_id"])

                    with db.db_conn() as conn:
                        eff_styles = characters_service.resolve_effective_chunk_styles(
                            conn, chunk_id, style_profile_id=sp_id
                        )
                        def_sp_id = eff_styles.get("default_style_id")
                        rep_sheets: List[Dict[str, Any]] = []
                        rep_flux_loras: List[Dict[str, Any]] = []
                        rep_triggers: List[str] = []
                        rep_char_desc = ""
                        if rep_form_row:
                            f_cfg_style = characters_service.get_form_style_settings(
                                conn, rep_form_row, sp_id, default_style_id=def_sp_id
                            )
                            rep_char_desc = (
                                characters_service.sanitize_target_description(f_cfg_style.get("target_description") or "")
                                or rep_form_row.get("source_description")
                                or rep_char_name
                                or ""
                            )
                            strict_rep = bool(sp_id and def_sp_id and sp_id != def_sp_id)
                            med = characters_service.select_target_media_for_form(
                                conn,
                                replacement_form_id,
                                style_profile_id=sp_id,
                                strict_style=strict_rep,
                                default_style_id=def_sp_id,
                            )
                            # Fallback to any primary target media for the chosen cast replacement if style-specific sheet doesn't exist yet
                            if not med:
                                med = characters_service.select_target_media_for_form(
                                    conn, replacement_form_id, strict_style=False, default_style_id=def_sp_id
                                )
                            if med and med.get("file_path") and Path(med["file_path"]).is_file():
                                rep_sheets.append(
                                    {
                                        "id": replacement_form_id,
                                        "form_id": replacement_form_id,
                                        "name": rep_char_name or "Replacement Character",
                                        "file_path": med["file_path"],
                                        "description": rep_char_desc,
                                        "is_sheet": bool(med.get("is_sheet", 0)),
                                    }
                                )
                            trig = (f_cfg_style.get("lora_trigger") or "").strip()
                            if trig:
                                rep_triggers.append(trig)
                            if (f_cfg_style.get("lora_flux_name") or "").strip():
                                rep_flux_loras.append(
                                    {
                                        "lora_name": f_cfg_style["lora_flux_name"].strip(),
                                        "strength": float(f_cfg_style.get("lora_strength") or 0.85),
                                        "trigger": trig,
                                    }
                                )

                    scene_sp = (eff_styles.get("scene_style") or {})
                    b_style_name = (scene_sp.get("name") or sp_id)[:28]
                    sp_prefix = (scene_sp.get("prompt_prefix") or "").strip()
                    style_clause = f"TARGET ART STYLE: {sp_prefix} " if sp_prefix else ""

                    # 4.4a) Insert replacement subject onto the EMPTY clean-plated frame (ZERO old silhouette pixels!)
                    self._mark_job(
                        job["id"],
                        progress_current=step_cur,
                        progress_total=total_steps,
                        stage_label=f"Replace #{cidx:04d} Beat {b_num}/{len(alt_beats)} ({b_style_name}): Replacement anchor...",
                    )
                    await self._broadcast_job(job["id"])

                    clean_b_png = tmp_dir / f"rep_b{b_idx:02d}_clean_bg.png"
                    if blender_res is not None and blender_res.composite_frames:
                        cv2.imwrite(
                            str(clean_b_png),
                            blender_res.composite_frames[min(b_sf, len(blender_res.composite_frames) - 1)],
                        )
                    else:
                        cv2.imwrite(str(clean_b_png), clean_plate_frames[min(b_sf, len(clean_plate_frames) - 1)])
                    rep_kf_png = tmp_dir / f"rep_b{b_idx:02d}_anchor.png"

                    placement_txt = style_shift.describe_mask_placement(
                        dilated_src_mattes[min(b_sf, len(dilated_src_mattes) - 1)]
                    )
                    desc_parts = []
                    if rep_char_name:
                        desc_parts.append(f"character {rep_char_name}" + (f" ({rep_char_desc})" if rep_char_desc else ""))
                    if replacement_prompt:
                        desc_parts.append(replacement_prompt)
                    rep_subject_desc = " — ".join(desc_parts) or "the replacement subject"
                    sheet_ref_clause = (
                        " Match the exact character design, silhouette, materials, colors, and proportions from reference image 2 (do NOT copy image 2's pose or studio background)."
                        if rep_sheets
                        else ""
                    )
                    if blender_res is not None:
                        rep_kf_prompt = (
                            f"{style_clause}"
                            f"PHOTOREAL / TARGET-STYLE IN-SCENE RE-SKIN OF 3D BLOCKING PROXY: Transform the 3D proxy "
                            f"figure in image 1 into {rep_subject_desc}, preserving the proxy's EXACT standing scale, "
                            f"3D pose, limb positions, prop hand grip, foreground occlusion, and ground contact shadow."
                            f"{sheet_ref_clause} Keep all surrounding background scenery and foreground props from image 1 "
                            f"100% unchanged."
                        )
                    else:
                        rep_kf_prompt = (
                            f"{style_clause}"
                            f"INSERT REPLACEMENT SUBJECT ONTO CLEAN PLATE: Insert {rep_subject_desc} naturally into "
                            f"image 1 at {placement_txt}, properly grounded in the scene's perspective, contact shadows, "
                            f"and ambient lighting.{sheet_ref_clause} Keep all surrounding background scenery from image 1 "
                            f"unchanged. Render strictly the new replacement's true silhouette and anatomy — NEVER inherit "
                            f"any silhouette, ears, or shapes from the previously removed '{mask_prompt}'."
                        )
                    missing_t = [t for t in rep_triggers if t.lower() not in rep_kf_prompt.lower()]
                    if missing_t:
                        rep_kf_prompt = ", ".join(missing_t) + ", " + rep_kf_prompt

                    if has_google_kf:
                        extra_refs = [Path(s["file_path"]) for s in rep_sheets[:3] if Path(s["file_path"]).is_file()]
                        await _checked_keyframe_edit(
                            prompt=rep_kf_prompt,
                            output_path=rep_kf_png,
                            source_image_path=clean_b_png,
                            extra_ref_paths=extra_refs or None,
                            requested_model_id="frontier_nano_banana",
                            width=width,
                            height=height,
                            exact_resize=True,
                            project_id=project_id,
                            job_id=job["id"],
                            is_automation=False,
                        )
                    else:
                        await self._ensure_model_loaded(client, "flux2_dev", job["id"], keep_flux_ltx_warm=False)
                        h3_model_warm = False
                        rk_src_rel = client.stage_input_file(clean_b_png, f"videepo_stage/{shift_id}_rb{b_idx}_bg.png")
                        staged.append(client.input_dir / rk_src_rel)
                        rk_refs = []
                        for s_i, s in enumerate(rep_sheets[:2]):
                            sr = client.stage_input_file(Path(s["file_path"]), f"videepo_stage/{shift_id}_rb{b_idx}_ref{s_i}.png")
                            staged.append(client.input_dir / sr)
                            rk_refs.append(sr)
                        rk_graph = workflows.build_flux2_edit_workflow(
                            src_image_rel=rk_src_rel,
                            prompt_text=rep_kf_prompt,
                            output_prefix=f"videepo_stage/{shift_id}_rb{b_idx}_kf",
                            width=width,
                            height=height,
                            steps=24,
                            guidance=4.0,
                            seed=307 + cidx * 17 + b_idx * 13,
                            char_ref_rels=rk_refs or None,
                            loras=rep_flux_loras or None,
                        )
                        rk_entry = await client.queue_and_wait(rk_graph, timeout_sec=600)
                        rk_imgs = ((rk_entry.get("outputs") or {}).get("17") or {}).get("images") or []
                        if not rk_imgs:
                            raise RuntimeError(f"FLUX.2 returned no replacement anchor for beat {b_num}")
                        await client.fetch_output_file_async(rk_imgs[0], rep_kf_png)
                    step_cur += 1

                    # 4.4b) Build Silhouette-Free Motion Proxy Guide & render via MiniMax H3 `motion_transfer` (ZERO old Canny edges!)
                    self._mark_job(
                        job["id"],
                        progress_current=step_cur,
                        progress_total=total_steps,
                        stage_label=f"Replace #{cidx:04d} Beat {b_num}/{len(alt_beats)} ({b_style_name}, {b_len}f): Motion transfer...",
                    )
                    await self._broadcast_job(job["id"])

                    rep_anchor_bgr = cv2.imread(str(rep_kf_png))
                    if rep_anchor_bgr is None:
                        raise RuntimeError(f"Failed to read replacement anchor {rep_kf_png}")
                    if b_len <= 1:
                        beat_frames_by_idx[b_idx] = [cv2.resize(rep_anchor_bgr, (width, height), interpolation=cv2.INTER_AREA)]
                    else:
                        if blender_res is not None and blender_res.composite_frames:
                            proxy_frames = blender_res.composite_frames[b_sf:b_ef]
                        else:
                            beat_clean_slice = clean_plate_frames[b_sf:b_ef]
                            beat_matte_slice = raw_src_mattes[b_sf:b_ef]
                            proxy_frames = await asyncio.to_thread(
                                style_shift.build_silhouette_free_motion_guide,
                                beat_clean_slice,
                                rep_anchor_bgr,
                                beat_matte_slice,
                                anchor_index=0,
                            )
                        proxy_mp4 = tmp_dir / f"rep_b{b_idx:02d}_proxy_guide.mp4"
                        await asyncio.to_thread(style_shift.write_bgr_frames_to_mp4, proxy_frames, proxy_mp4, fps=fps)
                        pad_mp4 = tmp_dir / f"rep_b{b_idx:02d}_h3_pad.mp4"
                        await asyncio.to_thread(
                            media.prepare_h3_padded_clip, proxy_mp4, pad_mp4, h3_w, h3_h, b_len, reverse=False
                        )
                        h3_n = media.next_h3_17n_plus_5(b_len)

                        if not h3_model_warm:
                            await self._ensure_model_loaded(client, "minimax_h3", job["id"], keep_flux_ltx_warm=False)
                            h3_model_warm = True

                        b_vid_rel = client.stage_input_file(pad_mp4, f"videepo_stage/{shift_id}_rb{b_idx}_pad.mp4")
                        staged.append(client.input_dir / b_vid_rel)
                        b_ref_rel = client.stage_input_file(rep_kf_png, f"videepo_stage/{shift_id}_rb{b_idx}_ref.png")
                        staged.append(client.input_dir / b_ref_rel)
                        b_h3_refs = [b_ref_rel]
                        b_sheet_cnt = 0
                        for s_i, sobj in enumerate(rep_sheets[:2]):
                            sp_p = Path(sobj["file_path"])
                            if sp_p.is_file():
                                sr = client.stage_input_file(sp_p, f"videepo_stage/{shift_id}_rb{b_idx}_sh{s_i}.png")
                                staged.append(client.input_dir / sr)
                                b_h3_refs.append(sr)
                                b_sheet_cnt += 1

                        motion_hint = f" Motion: {analysis_row['motion_description']}" if (analysis_row and analysis_row.get("motion_description")) else ""
                        rep_vid_prompt = workflows.format_minimax_h3_prompt(
                            f"{style_clause}{rep_subject_desc} moves smoothly and naturally across the scene, "
                            f"maintaining its exact new silhouette, anatomy, and lighting from <Picture 1> with realistic secondary motion.{motion_hint}",
                            h3_mode="motion_transfer",
                            num_char_sheets=b_sheet_cnt,
                            reverse_pass=False,
                        )
                        rep_h3_graph = workflows.build_minimax_h3_workflow(
                            src_video_rel=b_vid_rel,
                            ref_image_rels=b_h3_refs,
                            prompt_text=rep_vid_prompt,
                            output_prefix=f"videepo_stage/{shift_id}_rb{b_idx}_clip",
                            width=h3_w,
                            height=h3_h,
                            h3_length=h3_n,
                            h3_mode="motion_transfer",
                            steps=8,
                            shift_video=10.0,
                            shift_audio=3.0,
                            task_lora_strength=1.0,
                            turbo_lora=h3_turbo_lora,
                            quality_lora="none",
                            quality_lora_strength=0.0,
                            ref_image_size="match",
                            seed=409 + cidx * 29 + b_idx * 17,
                            attention_backend=h3_attn,
                            reverse_pass=False,
                        )
                        rep_h3_entry = await client.queue_and_wait(rep_h3_graph, timeout_sec=900)
                        rep_out30 = (rep_h3_entry.get("outputs") or {}).get("30") or {}
                        rep_vids = rep_out30.get("images") or rep_out30.get("videos") or []
                        if not rep_vids:
                            raise RuntimeError(f"MiniMax H3 returned no replacement video for beat {b_num}")
                        rep_raw_mp4 = tmp_dir / f"rep_b{b_idx:02d}_raw.mp4"
                        await client.fetch_output_file_async(rep_vids[0], rep_raw_mp4)
                        beat_frames_by_idx[b_idx] = await asyncio.to_thread(
                            style_shift.read_video_frames, rep_raw_mp4, target_size=(width, height), in_frame=0, out_frame=b_len
                        )
                    step_cur += 1

                # Step 4.5: Target-Side SAM 3.1 Alpha Extraction on NEWLY rendered replacement clip
                self._mark_job(
                    job["id"],
                    progress_current=step_cur,
                    progress_total=total_steps,
                    stage_label=f"Replace #{cidx:04d}: SAM3 target alpha '{eff_target_mask_prompt[:26]}'...",
                )
                await self._broadcast_job(job["id"])

                composed_bgr, _ = await asyncio.to_thread(
                    style_shift.compose_beat_rgb_frames,
                    beats,
                    beat_frames_by_idx,
                    total_f,
                    width,
                    height,
                    base_frames=clean_plate_frames,
                    transition="flash_pop" if transition == "flash_pop" else "hard_cut",
                    transition_frames=transition_frames,
                )
                rendered_beat_mp4 = tmp_dir / "replacement_rendered.mp4"
                await asyncio.to_thread(style_shift.write_bgr_frames_to_mp4, composed_bgr, rendered_beat_mp4, fps=fps)

                tgt_vid_rel = client.stage_input_file(rendered_beat_mp4, f"videepo_stage/{shift_id}_tgt_src.mp4")
                staged.append(client.input_dir / tgt_vid_rel)
                sam_tgt_graph = workflows.build_sam3_video_mask_workflow(
                    src_video_rel=tgt_vid_rel,
                    mask_prompt=sam3_target_query,
                    output_prefix=f"videepo_stage/{shift_id}_tgt_matte",
                    fps=fps,
                    threshold=threshold,
                    max_objects=12,
                    detect_interval=1,
                )
                sam_tgt_entry = await client.queue_and_wait(sam_tgt_graph, timeout_sec=600)
                tgt_out9 = (sam_tgt_entry.get("outputs") or {}).get("9") or {}
                tgt_saved = tgt_out9.get("images") or tgt_out9.get("videos") or []
                if not tgt_saved:
                    raise RuntimeError("SAM3 target alpha extraction returned no matte output")
                tgt_matte_mp4 = tmp_dir / "target_matte.mp4"
                await client.fetch_output_file_async(tgt_saved[0], tgt_matte_mp4)
                target_matte_frames = await asyncio.to_thread(
                    style_shift.read_video_frames, tgt_matte_mp4, target_size=(width, height)
                )
                target_preview_file = f"{shift_id}_c{cidx:04d}_target_mask.png"
                await asyncio.to_thread(
                    style_shift.build_mask_preview_strip,
                    composed_bgr,
                    target_matte_frames,
                    layers_dir / target_preview_file,
                    num_tiles=6,
                )
                step_cur += 1

                # Step 4.6: Encode target-side WebM VP9 Alpha & publish atomically onto G2/G3/G4 (+ G1 clean plate)
                self._mark_job(
                    job["id"],
                    progress_current=step_cur,
                    progress_total=total_steps,
                    stage_label=f"Replace #{cidx:04d}: Publishing {target_track} WebM Alpha...",
                )
                await self._broadcast_job(job["id"])

                active_flags = [False] * total_f
                entry_frames: List[int] = []
                for b in beats:
                    if not b.get("reuse_base"):
                        sf_b, ef_b = int(b["start_frame"]), int(b["end_frame"])
                        if not entry_frames or sf_b > entry_frames[-1]:
                            entry_frames.append(sf_b)
                        for t in range(sf_b, min(total_f, ef_b)):
                            active_flags[t] = True

                alpha_seq = await asyncio.to_thread(
                    style_shift.build_refined_alpha_sequence,
                    target_matte_frames,
                    total_frames=total_f,
                    target_size=(width, height),
                    feather_px=feather_px,
                    dilate_px=dilate_px,
                    active_frame_flags=active_flags,
                    transition=transition,
                    transition_frames=transition_frames,
                    beat_entry_frames=entry_frames,
                )
                layer_id = db.new_id("gly")
                fname = f"{layer_id}_c{cidx:04d}_sam3_replace.webm"
                dst_webm = layers_dir / fname
                _, written_n = await asyncio.to_thread(
                    style_shift.encode_rgba_frames_to_webm_alpha,
                    composed_bgr,
                    alpha_seq,
                    dst_webm,
                    fps=fps,
                )
                label = str(payload.get("label") or f"#{cidx:04d} Replace → {eff_target_mask_prompt[:24]}").strip()
                new_layer = {
                    "id": layer_id,
                    "track": target_track,
                    "label": label,
                    "source_chunk_id": chunk_id,
                    "source_chunk_index": cidx,
                    "file_name": fname,
                    "start_frame": tl_start,
                    "dur_frames": max(1, int(written_n)),
                    "opacity": 1.0,
                    "visible": True,
                    "mode": "style_shift_replace",
                }
                with db.db_conn() as conn:
                    nle_routes.publish_nle_layer_revision(
                        conn,
                        proj,
                        chunk_id,
                        new_layer,
                        summary=f"Replace ({target_track}{' + G1 Clean Plate' if clean_plate_take_id else ''}): {label}",
                        update_chunk_video_take_id=clean_plate_take_id,
                    )
                self._mark_job(
                    job["id"],
                    progress_current=total_steps,
                    progress_total=total_steps,
                    stage_label=f"Published {target_track} Replacement{' + G1 Clean Plate' if clean_plate_take_id else ''}: {label[:42]}",
                )
                await self.ws_hub.broadcast(
                    "nle_updated",
                    {
                        "project_id": project_id,
                        "chunk_id": chunk_id,
                        "layer_id": layer_id,
                        "track": target_track,
                        "clean_plate_take_id": clean_plate_take_id,
                        "preview_file": target_preview_file or preview_file,
                        "source_preview_file": preview_file,
                    },
                )
                return

            # Step 1 (SAM3 Scope): Track open-vocabulary object/clothing mask across exact clip slice
            if scope == "sam3_mask":
                self._mark_job(
                    job["id"],
                    progress_current=step_cur,
                    progress_total=total_steps,
                    stage_label=f"Style Shift #{cidx:04d}: SAM3 tracking '{mask_prompt[:26]}'...",
                )
                await self._broadcast_job(job["id"])

                mask_seg_mp4 = tmp_dir / "mask_src_seg.mp4"
                if mask_source == "composite" and composite_clip_mp4 and composite_clip_mp4.is_file():
                    mask_seg_mp4 = composite_clip_mp4
                else:
                    mask_input_src = (
                        base_vid_path
                        if (mask_source == "base_render" and base_vid_path and base_vid_path.is_file())
                        else src_clip
                    )
                    await asyncio.to_thread(
                        style_shift.slice_source_segment,
                        mask_input_src,
                        mask_seg_mp4,
                        start_frame=clip_in,
                        end_frame=clip_out,
                        width=width,
                        height=height,
                        fps=fps,
                    )
                vid_rel = client.stage_input_file(mask_seg_mp4, f"videepo_stage/{shift_id}_mask_src.mp4")
                staged.append(client.input_dir / vid_rel)
                sam_graph = workflows.build_sam3_video_mask_workflow(
                    src_video_rel=vid_rel,
                    mask_prompt=mask_prompt or "foreground subject",
                    output_prefix=f"videepo_stage/{shift_id}_matte",
                    fps=fps,
                    threshold=threshold,
                    max_objects=12,
                    detect_interval=1,
                )
                sam_entry = await client.queue_and_wait(sam_graph, timeout_sec=600)
                out9 = (sam_entry.get("outputs") or {}).get("9") or {}
                saved_list = out9.get("images") or out9.get("videos") or []
                if not saved_list:
                    raise RuntimeError("SAM3 workflow returned no matte output")
                matte_mp4 = tmp_dir / "sam3_matte.mp4"
                await client.fetch_output_file_async(saved_list[0], matte_mp4)
                matte_frames = await asyncio.to_thread(
                    style_shift.read_video_frames, matte_mp4, target_size=(width, height)
                )
                # Save operator-inspectable 6-frame mask preview contact strip
                layers_dir = nle_routes._layers_dir(work_dir)
                layers_dir.mkdir(parents=True, exist_ok=True)
                preview_file = f"{shift_id}_c{cidx:04d}_mask.png"
                mask_src_frames = await asyncio.to_thread(style_shift.read_video_frames, mask_seg_mp4)
                await asyncio.to_thread(
                    style_shift.build_mask_preview_strip,
                    mask_src_frames,
                    matte_frames,
                    layers_dir / preview_file,
                    num_tiles=6,
                )
                step_cur += 1

            # Step 2: Render each alternate-style beat (Keyframe + 1:1 motion-locked MiniMax H3 FFP)
            beat_frames_by_idx: Dict[int, List[Any]] = {}
            h3_w, h3_h = media.compute_h3_dims(width, height, 0.65)
            h3_turbo_lora = workflows.resolve_minimax_h3_turbo_lora("lightx2v_silver_8s")
            avail_nodes = await client.get_available_nodes()
            h3_attn = (
                "comfy kitchen attention"
                if (not avail_nodes or "ModelAttentionBackend" in avail_nodes)
                else "pytorch attention"
            )
            h3_model_warm = False

            # Pre-compute per-beat metadata & render Wave 2A (all keyframes while FLUX.2 stays warm once)
            prepared_beats: List[Dict[str, Any]] = []
            for b_num, (b_idx, beat) in enumerate(alt_beats, start=1):
                b_sf = int(beat["start_frame"])
                b_ef = int(beat["end_frame"])
                b_len = max(1, b_ef - b_sf)
                sp_id = str(beat["style_profile_id"])

                with db.db_conn() as conn:
                    eff_styles = characters_service.resolve_effective_chunk_styles(
                        conn, chunk_id, style_profile_id=sp_id
                    )
                    b_sheets, b_flux_loras, _, b_triggers = characters_service.resolve_chunk_sheets_and_loras(
                        conn, chunk_id, style_profile_id=sp_id, anchor_offset=clip_in + b_sf
                    )
                b_style_name = ((eff_styles.get("scene_style") or {}).get("name") or sp_id)[:28]

                self._mark_job(
                    job["id"],
                    progress_current=step_cur,
                    progress_total=total_steps,
                    stage_label=f"Style Shift #{cidx:04d} Beat {b_num}/{len(alt_beats)} ({b_style_name}): Keyframe...",
                )
                await self._broadcast_job(job["id"])

                beat_guide_clip = (
                    composite_clip_mp4
                    if (scope == "sam3_mask" and mask_source == "composite" and composite_clip_mp4 and composite_clip_mp4.is_file())
                    else src_clip
                )
                beat_frame_offset = b_sf if beat_guide_clip != src_clip else (clip_in + b_sf)
                beat_src_kf = tmp_dir / f"beat_{b_idx:02d}_src.png"
                await asyncio.to_thread(media.extract_specific_frame, beat_guide_clip, beat_frame_offset, beat_src_kf)
                beat_styled_kf = tmp_dir / f"beat_{b_idx:02d}_styled.png"

                beat_chunk_view = {**chunk, "style_prompt_override": None, "style_neg_override": None}
                kf_pos, kf_neg = _anchor_prompts(beat_chunk_view, proj, analysis_row, b_sheets, eff_styles=eff_styles)
                missing_t = [t for t in b_triggers if t.lower() not in kf_pos.lower()]
                if missing_t:
                    kf_pos = ", ".join(missing_t) + ", " + kf_pos

                if has_google_kf:
                    extra_refs = [
                        Path(s["file_path"])
                        for s in b_sheets[:4]
                        if s.get("file_path") and Path(s["file_path"]).is_file()
                    ]
                    await _checked_keyframe_edit(
                        prompt=kf_pos,
                        output_path=beat_styled_kf,
                        source_image_path=beat_src_kf,
                        extra_ref_paths=extra_refs or None,
                        requested_model_id="frontier_nano_banana",
                        width=width,
                        height=height,
                        exact_resize=True,
                        project_id=project_id,
                        job_id=job["id"],
                        is_automation=False,
                    )
                else:
                    await self._ensure_model_loaded(client, "flux2_dev", job["id"], keep_flux_ltx_warm=False)
                    kf_src_rel = client.stage_input_file(beat_src_kf, f"videepo_stage/{shift_id}_b{b_idx}_src.png")
                    staged.append(client.input_dir / kf_src_rel)
                    ref_rels = []
                    for s_i, s in enumerate(b_sheets[:3]):
                        sp_p = Path(s["file_path"])
                        if sp_p.is_file():
                            r_rel = client.stage_input_file(sp_p, f"videepo_stage/{shift_id}_b{b_idx}_ref{s_i}.png")
                            staged.append(client.input_dir / r_rel)
                            ref_rels.append(r_rel)
                    kf_graph = workflows.build_flux2_edit_workflow(
                        src_image_rel=kf_src_rel,
                        prompt_text=kf_pos,
                        output_prefix=f"videepo_stage/{shift_id}_b{b_idx}_kf",
                        width=width,
                        height=height,
                        steps=24,
                        guidance=4.0,
                        seed=42 + cidx * 17 + b_idx * 13,
                        char_ref_rels=ref_rels or None,
                        loras=b_flux_loras or None,
                    )
                    kf_entry = await client.queue_and_wait(kf_graph, timeout_sec=600)
                    kf_imgs = ((kf_entry.get("outputs") or {}).get("17") or {}).get("images") or []
                    if not kf_imgs:
                        raise RuntimeError(f"FLUX.2 returned no keyframe for beat {b_num}")
                    await client.fetch_output_file_async(kf_imgs[0], beat_styled_kf)
                step_cur += 1
                prepared_beats.append(
                    {
                        "b_num": b_num,
                        "b_idx": b_idx,
                        "b_sf": b_sf,
                        "b_ef": b_ef,
                        "b_len": b_len,
                        "b_style_name": b_style_name,
                        "eff_styles": eff_styles,
                        "b_sheets": b_sheets,
                        "beat_guide_clip": beat_guide_clip,
                        "beat_styled_kf": beat_styled_kf,
                    }
                )

            # Wave 2B: Render all 1:1 motion-locked MiniMax H3 FFP clips consecutively while H3 stays warm
            for pb in prepared_beats:
                b_num = pb["b_num"]
                b_idx = pb["b_idx"]
                b_sf = pb["b_sf"]
                b_ef = pb["b_ef"]
                b_len = pb["b_len"]
                b_style_name = pb["b_style_name"]
                eff_styles = pb["eff_styles"]
                b_sheets = pb["b_sheets"]
                beat_guide_clip = pb["beat_guide_clip"]
                beat_styled_kf = pb["beat_styled_kf"]

                self._mark_job(
                    job["id"],
                    progress_current=step_cur,
                    progress_total=total_steps,
                    stage_label=f"Style Shift #{cidx:04d} Beat {b_num}/{len(alt_beats)} ({b_style_name}, {b_len}f): Motion render...",
                )
                await self._broadcast_job(job["id"])

                if b_len <= 1:
                    fr = cv2.imread(str(beat_styled_kf))
                    if fr is None:
                        raise RuntimeError(f"Failed to read beat keyframe {beat_styled_kf}")
                    beat_frames_by_idx[b_idx] = [cv2.resize(fr, (width, height), interpolation=cv2.INTER_AREA)]
                else:
                    seg_src_mp4 = tmp_dir / f"beat_{b_idx:02d}_src_seg.mp4"
                    guide_sf = b_sf if beat_guide_clip != src_clip else (clip_in + b_sf)
                    guide_ef = b_ef if beat_guide_clip != src_clip else (clip_in + b_ef)
                    await asyncio.to_thread(
                        style_shift.slice_source_segment,
                        beat_guide_clip,
                        seg_src_mp4,
                        start_frame=guide_sf,
                        end_frame=guide_ef,
                        width=h3_w,
                        height=h3_h,
                        fps=fps,
                    )
                    pad_mp4 = tmp_dir / f"beat_{b_idx:02d}_h3_pad.mp4"
                    await asyncio.to_thread(
                        media.prepare_h3_padded_clip, seg_src_mp4, pad_mp4, h3_w, h3_h, b_len, reverse=False
                    )
                    h3_n = media.next_h3_17n_plus_5(b_len)

                    if not h3_model_warm:
                        await self._ensure_model_loaded(client, "minimax_h3", job["id"], keep_flux_ltx_warm=False)
                        h3_model_warm = True

                    b_vid_rel = client.stage_input_file(pad_mp4, f"videepo_stage/{shift_id}_b{b_idx}_pad.mp4")
                    staged.append(client.input_dir / b_vid_rel)
                    b_ref_rel = client.stage_input_file(beat_styled_kf, f"videepo_stage/{shift_id}_b{b_idx}_ref.png")
                    staged.append(client.input_dir / b_ref_rel)
                    b_h3_refs = [b_ref_rel]
                    b_sheet_cnt = 0
                    if eff_styles.get("use_char_sheets_default", True):
                        for s_i, sobj in enumerate(b_sheets[:3]):
                            sp_p = Path(sobj["file_path"]) if sobj.get("file_path") else None
                            if sp_p and sp_p.is_file():
                                sr = client.stage_input_file(sp_p, f"videepo_stage/{shift_id}_b{b_idx}_sh{s_i}.png")
                                staged.append(client.input_dir / sr)
                                b_h3_refs.append(sr)
                                b_sheet_cnt += 1

                    sp_prefix = ((eff_styles.get("scene_style") or {}).get("prompt_prefix") or "").strip()
                    vid_pos = sp_prefix or proj.get("default_video_prompt") or config.DEFAULT_VIDEO_PROMPT
                    if analysis_row and analysis_row.get("motion_description"):
                        vid_pos = f"{vid_pos} Motion: {analysis_row['motion_description']}"
                    h3_prompt = workflows.format_minimax_h3_prompt(
                        vid_pos, h3_mode="ffp", num_char_sheets=b_sheet_cnt, reverse_pass=False
                    )
                    h3_graph = workflows.build_minimax_h3_workflow(
                        src_video_rel=b_vid_rel,
                        ref_image_rels=b_h3_refs,
                        prompt_text=h3_prompt,
                        output_prefix=f"videepo_stage/{shift_id}_b{b_idx}_clip",
                        width=h3_w,
                        height=h3_h,
                        h3_length=h3_n,
                        h3_mode="ffp",
                        steps=8,
                        shift_video=10.0,
                        shift_audio=3.0,
                        task_lora_strength=1.0,
                        turbo_lora=h3_turbo_lora,
                        quality_lora="none",
                        quality_lora_strength=0.0,
                        ref_image_size="match",
                        seed=101 + cidx * 31 + b_idx * 17,
                        canny_low=0.18,
                        canny_high=0.45,
                        attention_backend=h3_attn,
                        reverse_pass=False,
                    )
                    h3_entry = await client.queue_and_wait(h3_graph, timeout_sec=900)
                    out30 = (h3_entry.get("outputs") or {}).get("30") or {}
                    h3_vids = out30.get("images") or out30.get("videos") or []
                    if not h3_vids:
                        raise RuntimeError(f"MiniMax H3 returned no video for beat {b_num}")
                    beat_raw_mp4 = tmp_dir / f"beat_{b_idx:02d}_raw.mp4"
                    await client.fetch_output_file_async(h3_vids[0], beat_raw_mp4)
                    b_frames = await asyncio.to_thread(
                        style_shift.read_video_frames,
                        beat_raw_mp4,
                        target_size=(width, height),
                        in_frame=0,
                        out_frame=b_len,
                    )
                    beat_frames_by_idx[b_idx] = b_frames
                step_cur += 1

            # Step 3: Compose beats + publish transparent WebM Alpha layer (G2/G3+) or full-frame VideoTake
            self._mark_job(
                job["id"],
                progress_current=step_cur,
                progress_total=total_steps,
                stage_label=f"Style Shift #{cidx:04d}: Compositing {transition} output...",
            )
            await self._broadcast_job(job["id"])

            composed_bgr, boundaries = await asyncio.to_thread(
                style_shift.compose_beat_rgb_frames,
                beats,
                beat_frames_by_idx,
                total_f,
                width,
                height,
                base_frames=base_frames,
                transition=transition if scope == "full_frame" else ("flash_pop" if transition == "flash_pop" else "hard_cut"),
                transition_frames=transition_frames,
            )

            label = str(payload.get("label") or f"#{cidx:04d} Style Shift").strip()
            if scope == "full_frame" and output_target == "video_take":
                out_dir = work_dir / "rendered_clips" / f"chunk_{cidx:04d}"
                out_dir.mkdir(parents=True, exist_ok=True)
                dst_mp4 = out_dir / f"take_{next_vid_ver:03d}.mp4"
                await asyncio.to_thread(
                    style_shift.write_bgr_frames_to_mp4,
                    composed_bgr,
                    dst_mp4,
                    fps=fps,
                    audio_source=audio_clip,
                )
                self._save_video_take(
                    chunk_id=chunk_id,
                    version=next_vid_ver,
                    model_id="minimax_h3",
                    file_path=dst_mp4,
                    keyframe_take_id=None,
                    prompt_used=f"EEAAO Style Shift ({transition}): {label}",
                    neg_prompt_used="",
                    params={
                        "style_shift": {
                            "scope": scope,
                            "transition": transition,
                            "transition_frames": transition_frames,
                            "beats": beats,
                        }
                    },
                    source_in_frame=chunk.get("source_in_frame"),
                    source_out_frame=chunk.get("source_out_frame"),
                )
                self._mark_job(
                    job["id"],
                    progress_current=total_steps,
                    progress_total=total_steps,
                    stage_label=f"Saved EEAAO Style Shift as Take v{next_vid_ver} ({total_f}f)",
                )
                await self.ws_hub.broadcast("chunk_updated", {"project_id": project_id, "chunk_id": chunk_id})
            else:
                # Publish transparent WebM VP9 Alpha layer onto target_track (G2/G3+)
                active_flags = [False] * total_f
                entry_frames: List[int] = []
                for b in beats:
                    if not (b.get("reuse_base") and base_vid_path):
                        sf_b, ef_b = int(b["start_frame"]), int(b["end_frame"])
                        if not entry_frames or sf_b > entry_frames[-1]:
                            entry_frames.append(sf_b)
                        for t in range(sf_b, min(total_f, ef_b)):
                            active_flags[t] = True

                if scope == "sam3_mask":
                    alpha_seq = await asyncio.to_thread(
                        style_shift.build_refined_alpha_sequence,
                        matte_frames,
                        total_frames=total_f,
                        target_size=(width, height),
                        feather_px=feather_px,
                        dilate_px=dilate_px,
                        active_frame_flags=active_flags,
                        transition=transition,
                        transition_frames=transition_frames,
                        beat_entry_frames=entry_frames,
                    )
                else:
                    # Full-frame overlay layer: opaque on shifted beats, transparent on reuse_base beats
                    alpha_seq = [
                        np.full((height, width), 255 if active_flags[t] else 0, dtype=np.uint8)
                        for t in range(total_f)
                    ]

                layer_id = db.new_id("gly")
                mode_tag = "style_shift_sam3" if scope == "sam3_mask" else "style_shift_full"
                fname = f"{layer_id}_c{cidx:04d}_{mode_tag}.webm"
                dst_webm = nle_routes._layers_dir(work_dir) / fname
                _, written_n = await asyncio.to_thread(
                    style_shift.encode_rgba_frames_to_webm_alpha,
                    composed_bgr,
                    alpha_seq,
                    dst_webm,
                    fps=fps,
                )
                new_layer = {
                    "id": layer_id,
                    "track": target_track,
                    "label": label,
                    "source_chunk_id": chunk_id,
                    "source_chunk_index": cidx,
                    "file_name": fname,
                    "start_frame": tl_start,
                    "dur_frames": max(1, int(written_n)),
                    "opacity": 1.0,
                    "visible": True,
                    "mode": mode_tag,
                }
                with db.db_conn() as conn:
                    nle_routes.publish_nle_layer_revision(
                        conn,
                        proj,
                        chunk_id,
                        new_layer,
                        summary=f"Style Shift ({target_track}): {label}",
                    )
                self._mark_job(
                    job["id"],
                    progress_current=total_steps,
                    progress_total=total_steps,
                    stage_label=f"Published {target_track} Style Shift: {label[:48]}",
                )
                await self.ws_hub.broadcast(
                    "nle_updated",
                    {
                        "project_id": project_id,
                        "chunk_id": chunk_id,
                        "layer_id": layer_id,
                        "track": target_track,
                        "preview_file": preview_file,
                    },
                )
        finally:
            for sp in staged:
                try:
                    sp.unlink(missing_ok=True)
                except Exception:
                    pass
            try:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            except Exception:
                pass

    async def _run_upscale_job(self, job: Dict[str, Any]) -> None:
        """Upscale & restore a full source video, merged export, or chunk via native ComfyUI SeedVR2 / Real-ESRGAN."""
        import subprocess
        import tempfile

        project_id = job["project_id"]
        job_id = job["id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        run_id = str(payload.get("run_id") or "")
        engine = str(payload.get("engine") or "seedvr2_7b_sharp")
        target_w = media.snap16(int(payload.get("target_width") or 1920))
        target_h = media.snap16(int(payload.get("target_height") or 1088))
        color_correction = str(payload.get("color_correction") or "lab")
        source_path_str = str(payload.get("source_path") or "")

        with db.db_conn() as conn:
            proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            if not proj:
                raise RuntimeError("Project not found")
            proj = dict(proj)
            if run_id:
                conn.execute("UPDATE upscale_runs SET status = 'running' WHERE id = ?", (run_id,))

        src_path = Path(source_path_str or proj.get("source_video_path") or "")
        if not src_path.is_file():
            raise RuntimeError(f"Source video not found for upscaling: {src_path}")

        comfy_url = proj.get("comfy_url") or config.DEFAULT_COMFY_URL
        self._current_comfy_url = comfy_url
        client = ComfyClient(comfy_url)

        self._mark_job(job_id, stage_label=f"Preparing GPU for {engine} ({target_w}×{target_h})...")
        await self._broadcast_job(job_id)
        if self._active_vision_client is not None:
            await self._active_vision_client.unload_vram()
            self._active_vision_client = None
        await client.free_vram()
        self._warm_models.clear()
        self._last_loaded_model = None

        meta = await asyncio.to_thread(media.probe_video, src_path)
        duration = float(meta.get("duration") or 0.0)
        has_audio = bool(meta.get("has_audio", False))

        work_dir = Path(proj["work_dir"])
        upscales_dir = work_dir / "upscales"
        upscales_dir.mkdir(parents=True, exist_ok=True)
        out_path = upscales_dir / f"{run_id or db.new_id('up')}_{engine}_{target_w}x{target_h}.mp4"

        ffmpeg_bin = media.find_ffmpeg()
        seg_sec = 6.0 if engine == "seedvr2_7b_sharp" else 10.0

        try:
            with tempfile.TemporaryDirectory(prefix="videepo_up_") as tmpdir:
                tmp = Path(tmpdir)
                seg_inputs: List[Path] = []
                if duration > seg_sec + 1.5:
                    t = 0.0
                    idx = 0
                    while t < duration - 0.05:
                        seg_p = tmp / f"seg_in_{idx:04d}.mp4"
                        dur_arg = min(seg_sec, duration - t)
                        cmd = [
                            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                            "-ss", f"{t:.3f}", "-i", str(src_path), "-t", f"{dur_arg:.3f}",
                            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "12",
                            "-pix_fmt", "yuv420p", str(seg_p),
                        ]
                        await asyncio.to_thread(subprocess.run, cmd, check=True)
                        if seg_p.is_file() and seg_p.stat().st_size > 1024:
                            seg_inputs.append(seg_p)
                        t += seg_sec
                        idx += 1
                else:
                    seg_inputs = [src_path]

                total_segs = len(seg_inputs)
                seg_outputs: List[Path] = []

                for i, seg_p in enumerate(seg_inputs, start=1):
                    if self._current_cancel_event and self._current_cancel_event.is_set():
                        raise InterruptedError("Upscale canceled by user")
                    self._mark_job(
                        job_id,
                        progress_current=i - 1,
                        progress_total=total_segs,
                        stage_label=f"Upscaling segment {i}/{total_segs} ({engine} → {target_w}×{target_h})...",
                    )
                    await self._broadcast_job(job_id)

                    rel_in = await client.stage_input_file_async(seg_p, f"videepo_up_{run_id}_{i:04d}.mp4")
                    out_prefix = f"videepo_up_{run_id}_{i:04d}"

                    if engine == "realesrgan_anime":
                        graph = workflows.build_pixel_upscale_workflow(
                            video_rel_path=rel_in,
                            target_width=target_w,
                            target_height=target_h,
                            output_prefix=out_prefix,
                            upscale_model=workflows.REALESRGAN_ANIME_MODEL,
                        )
                    elif engine == "ultrasharp_4x":
                        graph = workflows.build_pixel_upscale_workflow(
                            video_rel_path=rel_in,
                            target_width=target_w,
                            target_height=target_h,
                            output_prefix=out_prefix,
                            upscale_model=workflows.ULTRASHARP_4X_MODEL,
                        )
                    else:
                        graph = workflows.build_seedvr2_upscale_workflow(
                            video_rel_path=rel_in,
                            target_width=target_w,
                            target_height=target_h,
                            output_prefix=out_prefix,
                            color_correction=color_correction,
                            temporal_overlap=2,
                            seed=42 + i,
                        )

                    save_node_id = "7" if engine in ("realesrgan_anime", "ultrasharp_4x") else "15"
                    hist = await client.queue_and_wait(
                        graph,
                        cancel_event=self._current_cancel_event,
                        timeout_sec=3600,
                    )
                    saved_item = None
                    outputs = hist.get("outputs") or {}
                    target_nodes = [outputs.get(save_node_id)] + [
                        nout for nid, nout in outputs.items() if nid not in ("1", save_node_id)
                    ]
                    for nout in target_nodes:
                        if not isinstance(nout, dict):
                            continue
                        for key in ("videos", "gifs", "images"):
                            items = nout.get(key) or []
                            if items:
                                saved_item = items[0]
                                break
                        if saved_item:
                            break
                    if not saved_item:
                        raise RuntimeError(f"ComfyUI upscale segment {i}/{total_segs} produced no output video")

                    seg_out = tmp / f"seg_out_{i:04d}.mp4"
                    await client.fetch_output_file_async(saved_item, seg_out)
                    seg_outputs.append(seg_out)

                self._mark_job(
                    job_id,
                    progress_current=total_segs,
                    progress_total=total_segs,
                    stage_label="Finalizing MP4 & remuxing original audio...",
                )
                await self._broadcast_job(job_id)

                if len(seg_outputs) == 1:
                    merged_vid = seg_outputs[0]
                else:
                    concat_txt = tmp / "concat.txt"
                    concat_txt.write_text(
                        "\n".join(f"file '{p.as_posix()}'" for p in seg_outputs),
                        encoding="utf-8",
                    )
                    merged_vid = tmp / "merged_video.mp4"
                    await asyncio.to_thread(
                        subprocess.run,
                        [
                            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                            "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                            "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(merged_vid),
                        ],
                        check=True,
                    )

                if has_audio:
                    await asyncio.to_thread(
                        subprocess.run,
                        [
                            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                            "-i", str(merged_vid), "-i", str(src_path),
                            "-map", "0:v:0", "-map", "1:a:0?",
                            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                            "-shortest", "-movflags", "+faststart", str(out_path),
                        ],
                        check=True,
                    )
                else:
                    shutil.copy2(merged_vid, out_path)

            out_meta = await asyncio.to_thread(media.probe_video, out_path)
            fsize = out_path.stat().st_size if out_path.is_file() else 0
            now = db.utc_now()
            if run_id:
                with db.db_conn() as conn:
                    conn.execute(
                        """
                        UPDATE upscale_runs
                        SET status = 'completed', output_path = ?, duration_sec = ?,
                            file_size_bytes = ?, finished_at = ?
                        WHERE id = ?
                        """,
                        (str(out_path), float(out_meta.get("duration") or duration), fsize, now, run_id),
                    )
            await self.ws_hub.broadcast(
                "upscale_completed",
                {"project_id": project_id, "run_id": run_id, "output_path": str(out_path)},
            )
        except Exception as exc:
            if run_id:
                with db.db_conn() as conn:
                    conn.execute(
                        "UPDATE upscale_runs SET status = 'failed', error_message = ?, finished_at = ? WHERE id = ?",
                        (str(exc), db.utc_now(), run_id),
                    )
            raise

    # -----------------------------------------------------------------------
    # GPT-6.3 Astra Strategic Escalation Jobs (Subscription-only via Codex CLI)
    # Does NOT touch or unload local GPU VRAM!
    # -----------------------------------------------------------------------

    async def _run_astra_job(self, job: Dict[str, Any]) -> None:
        payload = db.parse_json_col(job.get("payload_json"), {})
        sub = str(payload.get("sub_type") or "")
        if sub == "escalate_chunk":
            await self._astra_escalate_chunk(job, payload)
        elif sub == "direct_scene":
            await self._astra_direct_scene(job, payload)
        elif sub == "diagnose_output":
            await self._astra_diagnose_output(job, payload)
        elif sub == "character_architect":
            await self._astra_character_architect(job, payload)
        else:
            raise ValueError(f"Unknown Astra sub_type: {sub}")

    def _save_astra_report(
        self,
        project_id: str,
        report_type: str,
        payload_data: Dict[str, Any],
        chunk_id: Optional[str] = None,
        scene_index: Optional[int] = None,
        video_take_id: Optional[str] = None,
        form_id: Optional[str] = None,
    ) -> str:
        rid = db.new_id("ast")
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO astra_reports (
                    id, project_id, report_type, chunk_id, scene_index, video_take_id,
                    form_id, model_used, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    project_id,
                    report_type,
                    chunk_id,
                    scene_index,
                    video_take_id,
                    form_id,
                    astra_client.ASTRA_MODEL_ID,
                    json.dumps(payload_data),
                    db.utc_now(),
                ),
            )
        return rid

    async def _astra_escalate_chunk(self, job: Dict[str, Any], payload: Dict[str, Any]) -> None:
        project_id = job["project_id"]
        chunk_id = str(payload["chunk_id"])
        effort = str(payload.get("reasoning_effort") or "medium")
        apply_kf = bool(payload.get("apply_keyframe_offset", False))

        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
            candidate_forms, active_cast_ids = characters_service.get_project_candidate_forms(conn, project_id)
            existing_form_ids = [
                r["form_id"]
                for r in conn.execute(
                    "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                    (chunk_id,),
                ).fetchall()
            ]
        if not proj or not chunk:
            raise RuntimeError("Project or chunk not found")

        cidx = int(chunk["chunk_index"])
        src_kf = Path(chunk["source_keyframe_path"]) if chunk.get("source_keyframe_path") else None
        if not src_kf or not src_kf.is_file():
            raise FileNotFoundError(f"Source keyframe missing for chunk #{cidx:04d}")

        self._mark_job(job["id"], progress_current=1, progress_total=3, stage_label=f"Preparing filmstrip & audio context for #{cidx:04d}...")
        await self._broadcast_job(job["id"])

        cache_dir = Path(proj["work_dir"]) / "astra_cache"
        query_emb = await asyncio.to_thread(embedder.compute_image_embedding, src_kf)
        top_candidates = (
            embedder.rank_candidate_forms(query_emb, candidate_forms, active_cast_ids=active_cast_ids, top_k=8)
            if candidate_forms
            else []
        )
        contact_sheet = (
            await asyncio.to_thread(vision.build_character_contact_sheet, top_candidates, cache_dir)
            if top_candidates
            else None
        )
        src_clip_str = chunk.get("source_clip_av_path") or chunk.get("source_clip_raw_path")
        clip_path = Path(src_clip_str) if src_clip_str and Path(src_clip_str).is_file() else None
        filmstrip = (
            await asyncio.to_thread(
                vision.build_temporal_filmstrip,
                clip_path,
                cache_dir,
                cidx,
                float(chunk.get("duration_sec") or 2.0),
                "high",
            )
            if clip_path
            else None
        )
        audio_summary = await asyncio.to_thread(
            astra_client.extract_audio_envelope_summary,
            clip_path,
            float(chunk.get("duration_sec") or 0.0),
        )
        chunk_dialogue = (chunk.get("dialogue_text") or "").strip()
        if chunk_dialogue:
            audio_summary = f'{audio_summary} Spoken Dialogue: "{chunk_dialogue}"'

        catalog_lines = [
            f'  [#{i + 1}] id="{s["id"]}" | name="{s["name"]}": {s.get("description") or s["name"]}'
            for i, s in enumerate(top_candidates)
        ]
        catalog_text = "\n".join(catalog_lines) if catalog_lines else "  (No registered characters yet.)"

        images: List[Path] = []
        img_legend: List[str] = []
        if contact_sheet and contact_sheet.is_file():
            images.append(contact_sheet)
            img_legend.append(f"Image {len(images)}: Labeled Character Reference Contact Sheet ([#1], [#2], ...)")
        images.append(src_kf)
        img_legend.append(
            f"Image {len(images)}: Current Source Keyframe (Frame #{chunk.get('keyframe_frame_offset', 0)} of {chunk.get('original_frame_count', 1)} frames)"
        )
        if filmstrip and filmstrip.is_file():
            images.append(filmstrip)
            img_legend.append(f"Image {len(images)}: High-Res Chronological Temporal Filmstrip across the entire chunk (START -> END)")

        prompt = (
            f"You are GPT-6.3 Astra acting as Senior VFX Continuity Supervisor for Videepo on Chunk #{cidx:04d} "
            f"(Scene {chunk['scene_index']}, {float(chunk['duration_sec']):.2f}s, {chunk['original_frame_count']} frames).\n"
            f"Do NOT run shell commands. Inspect only the attached images:\n" + "\n".join(img_legend) + "\n\n"
            f"Acoustic Context from Original Audio Track:\n  {audio_summary}\n\n"
            f"Registered Character Candidates:\n{catalog_text}\n\n"
            "Tasks:\n"
            "1. Classify scene_type strictly and write a hyper-accurate, anti-hallucination literal scene_description of ONLY what is visible.\n"
            "2. Match ONLY characters visible at meaningful scale in the Current Source Keyframe, not later filmstrip arrivals. Use exact id strings (e.g. 'frm_...') with realistic confidence (0.0-1.0) and detected_angle. List any visible unregistered characters.\n"
            "3. Describe exact camera_motion, motion_intensity, literal motion_description across the filmstrip, and any mid_chunk_entrances.\n"
            f"4. Recommend the cleanest keyframe frame offset (integer 0..{max(0, int(chunk['original_frame_count']) - 1)}) if frame {chunk.get('keyframe_frame_offset', 0)} is dark, motion-blurred, or obscured, and explain why.\n"
            "5. Provide concise director_notes advising local FLUX.2 / LTX-2.3 prompt & Canny care.\n"
            "Return ONLY valid JSON matching the schema."
        )

        self._mark_job(job["id"], progress_current=2, progress_total=3, stage_label=f"Consulting GPT-6.3 Astra on #{cidx:04d}...")
        await self._broadcast_job(job["id"])

        parsed = await astra_client.run_astra_json(
            prompt=prompt,
            schema=astra_client.SCHEMA_CHUNK_ESCALATION,
            image_paths=images,
            reasoning_effort=effort,
            cancel_event=self._current_cancel_async,
        )

        # Optionally update source keyframe if user opted in and Astra picked a different frame
        rec_kf_off = max(0, min(int(chunk["original_frame_count"]) - 1, int(parsed.get("recommended_keyframe_offset", 0))))
        if apply_kf and clip_path and rec_kf_off != int(chunk.get("keyframe_frame_offset", 0)):
            dst_png = Path(proj["work_dir"]) / "source_keyframes" / f"chunk_{cidx:04d}_src.png"
            clamped, _ = await asyncio.to_thread(media.extract_specific_frame, clip_path, rec_kf_off, dst_png)
            with db.db_conn() as conn:
                conn.execute(
                    "UPDATE chunks SET source_keyframe_path = ?, keyframe_frame_offset = ? WHERE id = ?",
                    (str(dst_png), clamped, chunk_id),
                )

        # Normalize & apply character matches + re-synthesize grounded prompts
        valid_map = {s["id"]: s for s in top_candidates}
        threshold = float(proj.get("vision_auto_apply_threshold", config.DEFAULT_VISION_AUTO_APPLY_THRESHOLD))
        recs: List[Dict[str, Any]] = []
        final_form_ids = list(existing_form_ids)
        for m in parsed.get("matched_characters") or []:
            sid = str(m.get("asset_id") or "").strip()
            sheet = valid_map.get(sid)
            if not sheet:
                continue
            conf = max(0.0, min(1.0, float(m.get("confidence", 0.0))))
            if conf < 0.35:
                continue
            status = "suggested"
            if sid in final_form_ids:
                status = "accepted"
            elif conf >= threshold and len(final_form_ids) < 3:
                final_form_ids.append(sid)
                status = "auto_applied"
            recs.append({
                "asset_id": sid,
                "form_id": sid if sid.startswith("frm_") else None,
                "anchor_offset": int(chunk.get("keyframe_frame_offset") or 0),
                "name": sheet["name"],
                "confidence": round(conf, 3),
                "detected_angle": m.get("detected_angle") or "three_quarter",
                "reason": str(m.get("reason") or "").strip(),
                "status": status,
            })

        now = db.utc_now()
        with db.db_conn() as conn:
            conn.execute("DELETE FROM chunk_character_forms WHERE chunk_id = ?", (chunk_id,))
            for slot_idx, fid in enumerate(final_form_ids[:3], start=1):
                conn.execute(
                    "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, ?)",
                    (chunk_id, fid, slot_idx),
                )
            accepted_objs, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(conn, chunk_id)
            rec_pos, rec_neg = vision.synthesize_grounded_prompts(
                scene_type=parsed["scene_type"],
                scene_description=parsed["scene_description"],
                lighting_and_setting=parsed["lighting_and_setting"],
                accepted_sheets=accepted_objs,
                default_style_prompt=proj.get("default_style_prompt") or config.DEFAULT_STYLE_PROMPT,
                default_style_neg=proj.get("default_style_neg") or config.DEFAULT_STYLE_NEG,
            )
            rec_vpos, rec_vneg, advisory = vision.synthesize_grounded_video_prompts(
                scene_type=parsed["scene_type"],
                scene_description=parsed["scene_description"],
                lighting_and_setting=parsed["lighting_and_setting"],
                camera_motion=parsed["camera_motion"],
                motion_description=parsed["motion_description"],
                motion_intensity=parsed["motion_intensity"],
                mid_chunk_entrances=parsed.get("mid_chunk_entrances") or [],
                accepted_sheets=accepted_objs,
                default_video_prompt=proj.get("default_video_prompt") or config.DEFAULT_VIDEO_PROMPT,
                default_video_neg=proj.get("default_video_neg") or config.DEFAULT_VIDEO_NEG,
            )
            if parsed.get("director_notes"):
                advisory = f"Astra: {parsed['director_notes']}" + (f" | {advisory}" if advisory else "")

            existing_an = conn.execute("SELECT id FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone()
            if existing_an:
                conn.execute(
                    """
                    UPDATE chunk_analyses
                    SET status = 'completed', scene_type = ?, scene_description = ?,
                        lighting_and_setting = ?, recommended_sheets_json = ?,
                        unregistered_characters_json = ?, recommended_prompt = ?,
                        recommended_neg_prompt = ?, camera_motion = ?, motion_description = ?,
                        motion_intensity = ?, mid_chunk_entrances_json = ?,
                        recommended_video_prompt = ?, recommended_video_neg_prompt = ?,
                        video_advisory = ?, model_used = ?, analyzed_at = ?
                    WHERE chunk_id = ?
                    """,
                    (
                        parsed["scene_type"],
                        parsed["scene_description"],
                        parsed["lighting_and_setting"],
                        json.dumps(recs),
                        json.dumps(parsed.get("unregistered_characters") or []),
                        rec_pos,
                        rec_neg,
                        parsed["camera_motion"],
                        parsed["motion_description"],
                        parsed["motion_intensity"],
                        json.dumps(parsed.get("mid_chunk_entrances") or []),
                        rec_vpos,
                        rec_vneg,
                        advisory,
                        astra_client.ASTRA_MODEL_ID,
                        now,
                        chunk_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO chunk_analyses (
                        id, chunk_id, project_id, status, scene_type, scene_description,
                        lighting_and_setting, recommended_sheets_json, unregistered_characters_json,
                        recommended_prompt, recommended_neg_prompt, use_grounded_prompt,
                        camera_motion, motion_description, motion_intensity, mid_chunk_entrances_json,
                        recommended_video_prompt, recommended_video_neg_prompt, use_grounded_video_prompt,
                        video_advisory, model_used, analyzed_at
                    ) VALUES (?, ?, ?, 'completed', ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                    """,
                    (
                        db.new_id("anl"),
                        chunk_id,
                        project_id,
                        parsed["scene_type"],
                        parsed["scene_description"],
                        parsed["lighting_and_setting"],
                        json.dumps(recs),
                        json.dumps(parsed.get("unregistered_characters") or []),
                        rec_pos,
                        rec_neg,
                        parsed["camera_motion"],
                        parsed["motion_description"],
                        parsed["motion_intensity"],
                        json.dumps(parsed.get("mid_chunk_entrances") or []),
                        rec_vpos,
                        rec_vneg,
                        advisory,
                        astra_client.ASTRA_MODEL_ID,
                        now,
                    ),
                )

        report_id = self._save_astra_report(
            project_id=project_id,
            report_type="chunk_escalation",
            payload_data=parsed,
            chunk_id=chunk_id,
            scene_index=int(chunk["scene_index"]),
        )
        self._mark_job(job["id"], progress_current=3, progress_total=3, stage_label="Astra escalation complete")
        await self.ws_hub.broadcast("chunk_updated", {"project_id": project_id, "chunk_id": chunk_id})
        await self.ws_hub.broadcast(
            "astra_report_created",
            {"project_id": project_id, "report_id": report_id, "report_type": "chunk_escalation", "chunk_id": chunk_id},
        )

    async def _astra_direct_scene(self, job: Dict[str, Any], payload: Dict[str, Any]) -> None:
        project_id = job["project_id"]
        chunk_ids: List[str] = list(payload.get("chunk_ids") or [])[: astra_client.MAX_SCENE_CHUNKS]
        scene_index = int(payload.get("scene_index", 0))
        effort = str(payload.get("reasoning_effort") or "medium")
        apply_links = bool(payload.get("apply_continuity_links", True))
        apply_kf_offsets = bool(payload.get("apply_keyframe_offsets", False))

        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            ph = ",".join("?" for _ in chunk_ids)
            c_rows = conn.execute(
                f"SELECT * FROM chunks WHERE project_id = ? AND id IN ({ph}) ORDER BY chunk_index ASC",
                [project_id] + chunk_ids,
            ).fetchall()
            chunks = [dict(r) for r in c_rows]
            # Also collect any already-rendered chunk indices in this scene so Astra can anchor look_ref to them
            rendered_indices = [
                int(r["chunk_index"])
                for r in conn.execute(
                    f"""
                    SELECT DISTINCT c.chunk_index
                    FROM chunks c JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1
                    WHERE c.id IN ({ph})
                    ORDER BY c.chunk_index ASC
                    """,
                    chunk_ids,
                ).fetchall()
            ]
        if not proj or not chunks:
            raise RuntimeError("No chunks found for Scene Director")

        self._mark_job(job["id"], progress_current=1, progress_total=3, stage_label=f"Building Scene {scene_index} storyboard ({len(chunks)} chunks)...")
        await self._broadcast_job(job["id"])

        cache_dir = Path(proj["work_dir"]) / "astra_cache"
        sb_path = cache_dir / f"scene_{scene_index}_{job['id']}.jpg"
        await asyncio.to_thread(astra_client.build_scene_storyboard, chunks, sb_path)

        chunk_meta_lines = []
        for ch in chunks:
            clip_p = ch.get("source_clip_av_path") or ch.get("source_clip_raw_path")
            aud = await asyncio.to_thread(
                astra_client.extract_audio_envelope_summary,
                Path(clip_p) if clip_p else None,
                float(ch.get("duration_sec") or 0.0),
            )
            ch_dlg = (ch.get("dialogue_text") or "").strip()
            dlg_note = f' | Spoken: "{ch_dlg}"' if ch_dlg else ""
            chunk_meta_lines.append(
                f"- Chunk #{int(ch['chunk_index']):04d}: {float(ch['duration_sec']):.2f}s, {int(ch['original_frame_count'])} frames (0..{int(ch['original_frame_count']) - 1}), {aud}{dlg_note}"
            )

        prompt = (
            f"You are GPT-6.3 Astra acting as Cinematographer & Continuity Director for Scene {scene_index} "
            f"({len(chunks)} sequential chunks in ONE scene).\n"
            "Do NOT run shell commands. Inspect the attached Scene Storyboard showing START, MID, and END frames for every chunk.\n\n"
            "Chunks in this scene:\n" + "\n".join(chunk_meta_lines) + "\n"
            f"Already-rendered anchor chunks in this scene: {rendered_indices or 'None yet'}\n\n"
            "Produce a cohesive Scene Continuity Plan so local FLUX.2 + LTX-2.3 renders cut seamlessly across every shot:\n"
            "1. Define a unified `scene_lighting_bible` and `color_palette_guidance` (for the high-level Director Report).\n"
            "2. For EVERY chunk in `chunk_plans`, provide exact `chunk_index`, `scene_type`, literal `scene_description` (preserving key visible landmarks like pillars, trim, doorways, or panels in THAT chunk), a STRICTLY CHUNK-ISOLATED `lighting_and_setting` (describe ONLY lighting, atmosphere, and color mood visible inside THAT specific chunk—NEVER mention props, reflective panels, reflections, doorways, or camera framing that only appear in other chunks of the scene!), `motion_description`, `camera_motion`, `motion_intensity`, cleanest `recommended_keyframe_offset`, `look_ref_chunk_index` (pointing subsequent cuts in the same location back to the strongest anchor chunk_index earlier in this scene, or null for the anchor shot), `color_match_recommended`, `recommended_video_mode` ('distilled' for low-motion empty landscapes, 'dev' for characters/complex motion), optimal `canny_low` (0.14-0.30) and `canny_high` (0.35-0.65), and a concise `director_note`.\n"
            "Return ONLY valid JSON matching the schema."
        )

        self._mark_job(job["id"], progress_current=2, progress_total=3, stage_label=f"GPT-6.3 Astra directing Scene {scene_index}...")
        await self._broadcast_job(job["id"])

        parsed = await astra_client.run_astra_json(
            prompt=prompt,
            schema=astra_client.SCHEMA_SCENE_DIRECTOR,
            image_paths=[sb_path],
            reasoning_effort=effort,
            cancel_event=self._current_cancel_async,
        )

        by_idx = {int(c["chunk_index"]): c for c in chunks}
        palette = str(parsed.get("color_palette_guidance") or "").strip()
        now = db.utc_now()

        for plan in parsed.get("chunk_plans") or []:
            cidx = int(plan["chunk_index"])
            ch = by_idx.get(cidx)
            if not ch:
                continue
            cid = ch["id"]
            # Use ONLY chunk-isolated lighting_and_setting so props/framing from later chunks
            # (e.g. a reflective wall panel in #0113) never bleed into earlier chunks' FLUX.2 prompts!
            chunk_env = str(plan.get("lighting_and_setting") or "").strip() or palette

            if apply_kf_offsets:
                rec_off = max(0, min(int(ch["original_frame_count"]) - 1, int(plan.get("recommended_keyframe_offset", 0))))
                clip_p = ch.get("source_clip_av_path") or ch.get("source_clip_raw_path")
                if rec_off != int(ch.get("keyframe_frame_offset", 0)) and clip_p and Path(clip_p).is_file():
                    dst_png = Path(proj["work_dir"]) / "source_keyframes" / f"chunk_{cidx:04d}_src.png"
                    clamped, _ = await asyncio.to_thread(media.extract_specific_frame, Path(clip_p), rec_off, dst_png)
                    with db.db_conn() as conn:
                        conn.execute(
                            "UPDATE chunks SET source_keyframe_path = ?, keyframe_frame_offset = ? WHERE id = ?",
                            (str(dst_png), clamped, cid),
                        )

            with db.db_conn() as conn:
                # Apply continuity look_ref_chunk_id + color match + Canny/mode hints
                c_params = db.parse_json_col(ch.get("params_json"), {})
                v_params = dict(c_params.get("video", {}))
                v_params["stage1_mode"] = plan.get("recommended_video_mode") or "dev"
                v_params["canny_low"] = round(max(0.08, min(0.5, float(plan.get("canny_low", 0.18)))), 2)
                v_params["canny_high"] = round(max(0.20, min(0.8, float(plan.get("canny_high", 0.45)))), 2)
                c_params["video"] = v_params

                look_idx = plan.get("look_ref_chunk_index")
                look_cid = None
                if apply_links and look_idx is not None and int(look_idx) in by_idx and int(look_idx) != cidx:
                    look_cid = by_idx[int(look_idx)]["id"]

                conn.execute(
                    """
                    UPDATE chunks
                    SET params_json = ?,
                        look_ref_chunk_id = COALESCE(?, look_ref_chunk_id),
                        color_match_enabled = CASE WHEN ? = 1 THEN 1 ELSE color_match_enabled END
                    WHERE id = ?
                    """,
                    (
                        json.dumps(c_params),
                        look_cid,
                        1 if (apply_links and plan.get("color_match_recommended")) else 0,
                        cid,
                    ),
                )

                accepted_objs, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(conn, cid)
                rec_pos, rec_neg = vision.synthesize_grounded_prompts(
                    scene_type=plan["scene_type"],
                    scene_description=plan["scene_description"],
                    lighting_and_setting=chunk_env,
                    accepted_sheets=accepted_objs,
                    default_style_prompt=proj.get("default_style_prompt") or config.DEFAULT_STYLE_PROMPT,
                    default_style_neg=proj.get("default_style_neg") or config.DEFAULT_STYLE_NEG,
                )
                rec_vpos, rec_vneg, adv = vision.synthesize_grounded_video_prompts(
                    scene_type=plan["scene_type"],
                    scene_description=plan["scene_description"],
                    lighting_and_setting=chunk_env,
                    camera_motion=plan["camera_motion"],
                    motion_description=plan["motion_description"],
                    motion_intensity=plan["motion_intensity"],
                    mid_chunk_entrances=[],
                    accepted_sheets=accepted_objs,
                    default_video_prompt=proj.get("default_video_prompt") or config.DEFAULT_VIDEO_PROMPT,
                    default_video_neg=proj.get("default_video_neg") or config.DEFAULT_VIDEO_NEG,
                )
                dnote = str(plan.get("director_note") or "").strip()
                full_adv = f"Astra Scene Director: {dnote}" if dnote else adv

                ex = conn.execute("SELECT id, recommended_sheets_json, unregistered_characters_json FROM chunk_analyses WHERE chunk_id = ?", (cid,)).fetchone()
                if ex:
                    conn.execute(
                        """
                        UPDATE chunk_analyses
                        SET status = 'completed', scene_type = ?, scene_description = ?,
                            lighting_and_setting = ?, recommended_prompt = ?, recommended_neg_prompt = ?,
                            camera_motion = ?, motion_description = ?, motion_intensity = ?,
                            recommended_video_prompt = ?, recommended_video_neg_prompt = ?,
                            video_advisory = ?, model_used = ?, analyzed_at = ?
                        WHERE chunk_id = ?
                        """,
                        (
                            plan["scene_type"],
                            plan["scene_description"],
                            chunk_env,
                            rec_pos,
                            rec_neg,
                            plan["camera_motion"],
                            plan["motion_description"],
                            plan["motion_intensity"],
                            rec_vpos,
                            rec_vneg,
                            full_adv,
                            astra_client.ASTRA_MODEL_ID,
                            now,
                            cid,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO chunk_analyses (
                            id, chunk_id, project_id, status, scene_type, scene_description,
                            lighting_and_setting, recommended_sheets_json, unregistered_characters_json,
                            recommended_prompt, recommended_neg_prompt, use_grounded_prompt,
                            camera_motion, motion_description, motion_intensity, mid_chunk_entrances_json,
                            recommended_video_prompt, recommended_video_neg_prompt, use_grounded_video_prompt,
                            video_advisory, model_used, analyzed_at
                        ) VALUES (?, ?, ?, 'completed', ?, ?, ?, '[]', '[]', ?, ?, 1, ?, ?, ?, '[]', ?, ?, 1, ?, ?, ?)
                        """,
                        (
                            db.new_id("anl"),
                            cid,
                            project_id,
                            plan["scene_type"],
                            plan["scene_description"],
                            chunk_env,
                            rec_pos,
                            rec_neg,
                            plan["camera_motion"],
                            plan["motion_description"],
                            plan["motion_intensity"],
                            rec_vpos,
                            rec_vneg,
                            full_adv,
                            astra_client.ASTRA_MODEL_ID,
                            now,
                        ),
                    )

        report_id = self._save_astra_report(
            project_id=project_id,
            report_type="scene_director",
            payload_data=parsed,
            chunk_id=chunks[0]["id"],
            scene_index=scene_index,
        )
        self._mark_job(job["id"], progress_current=3, progress_total=3, stage_label=f"Scene {scene_index} directed")
        await self.ws_hub.broadcast("project_updated", {"project_id": project_id, "reason": "astra_scene_directed"})
        await self.ws_hub.broadcast(
            "astra_report_created",
            {"project_id": project_id, "report_id": report_id, "report_type": "scene_director", "scene_index": scene_index},
        )

    async def _astra_diagnose_output(self, job: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        project_id = job["project_id"]
        chunk_id = str(payload["chunk_id"])
        video_take_id = str(payload["video_take_id"])
        effort = str(payload.get("reasoning_effort") or "medium")

        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            chunk = db.row_to_dict(conn.execute(
                "SELECT * FROM chunks WHERE id = ? AND project_id = ?", (chunk_id, project_id)
            ).fetchone())
            vtake = db.row_to_dict(conn.execute(
                "SELECT * FROM video_takes WHERE id = ? AND chunk_id = ?", (video_take_id, chunk_id)
            ).fetchone())
            kftake = db.row_to_dict(
                conn.execute(
                    "SELECT * FROM keyframe_takes WHERE chunk_id = ? AND id = ?",
                    (chunk_id, vtake and vtake.get("keyframe_take_id")),
                ).fetchone()
            )
        if not proj or not chunk or not vtake:
            raise RuntimeError("Missing project, chunk, or video take for Astra Output QA")

        cidx = int(chunk["chunk_index"])
        src_clip_str = chunk.get("source_clip_av_path") or chunk.get("source_clip_raw_path")
        if not src_clip_str or not Path(src_clip_str).is_file():
            raise FileNotFoundError("Source chunk clip missing")
        ren_clip = Path(vtake["file_path"])
        if not ren_clip.is_file():
            raise FileNotFoundError("Rendered output video missing")

        self._mark_job(job["id"], progress_current=1, progress_total=3, stage_label=f"Building Source vs Output QA filmstrip for #{cidx:04d}...")
        await self._broadcast_job(job["id"])

        cache_dir = Path(proj["work_dir"]) / "astra_cache"
        qa_strip = cache_dir / f"qa_{cidx:04d}_{video_take_id}.jpg"
        await asyncio.to_thread(astra_client.build_qa_comparison_filmstrip, Path(src_clip_str), ren_clip, qa_strip, 6)

        images: List[Path] = [qa_strip]
        img_desc = ["Image 1: Synchronized 6-timestamp Side-by-Side Comparison Filmstrip (LEFT = Original Source Chunk, RIGHT = Rendered Output Chunk)."]
        if kftake and kftake.get("file_path") and Path(kftake["file_path"]).is_file():
            images.append(Path(kftake["file_path"]))
            img_desc.append(f"Image 2: Linked keyframe (v{kftake['version']}, model={kftake['model_id']}); not necessarily frame 0.")

        vid_params = db.parse_json_col(vtake.get("params_json"), {})
        prompt = (
            f"You are GPT-6.3 Astra acting as Lead VFX Quality Assurance Supervisor inspecting Rendered Chunk #{cidx:04d} "
            f"(v{vtake['version']}, model={vtake['model_id']}, {float(chunk['duration_sec']):.2f}s, {chunk['original_frame_count']} frames).\n"
            "Do NOT run shell commands. Inspect the attached images carefully:\n" + "\n".join(img_desc) + "\n\n"
            f"Video Prompt Used: {vtake.get('prompt_used') or '(default)'}\n"
            f"Video Params Used: {json.dumps(vid_params)}\n\n"
            "Diagnose ANY visual/temporal defects comparing RIGHT (Rendered) against LEFT (Source):\n"
            "- Hallucinated objects/limbs/people/knights appearing in sky, rocks, or background\n"
            "- Canny edge artifacts (strong source edges turning into strange geometry)\n"
            "- Character identity or color drift across frames\n"
            "- Temporal flicker, wobble, or motion mismatch vs Source\n\n"
            "Provide concrete, actionable fixes in `recommended_fix`:\n"
            "- Score `quality_score` STRICTLY on a 1 to 10 integer scale (1=unusable, 5=major defects, 8=broadcast clean, 10=flawless).\n"
            "- IMPORTANT ANTI-BLOAT RULE: If the current prompt is bloated (>180 words) or contains conflicting boilerplate (e.g., starfield/spacecraft/portal wording on an outdoor daylight shot, or contradictory character descriptions), populate `suggested_style_prompt_replace` and/or `suggested_video_prompt_replace` with a CLEAN, self-contained replacement prompt (60–120 words) that removes the conflict completely (and leave the `_append` field empty). Only use `_append` for small surgical additions when the existing prompt is already clean.\n"
            "- Provide safer `suggested_canny_low`/`suggested_canny_high` if Canny caused artifacts, or `suggested_keyframe_offset` if frame 0 is bad; leave unused fields as empty string or null.\n"
            "Return ONLY valid JSON matching the schema."
        )

        self._mark_job(job["id"], progress_current=2, progress_total=3, stage_label=f"Output QA diagnosing #{cidx:04d} via configured Frontier...")
        await self._broadcast_job(job["id"])

        parsed = await astra_client.run_astra_json(
            prompt=prompt,
            schema=astra_client.SCHEMA_OUTPUT_QA,
            image_paths=images,
            reasoning_effort=effort,
            cancel_event=self._current_cancel_async,
        )
        # A missing grade is not a low grade: stop rather than spend retries on a broken review.
        raw_score = parsed.get("quality_score")
        defects = parsed.get("defects")
        if (type(raw_score) not in (int, float) or not 1 <= raw_score <= 100
                or parsed.get("overall_verdict") not in ("pass", "minor_issues", "needs_rerender")
                or not isinstance(defects, list)
                or any(not isinstance(d, dict) or d.get("severity") not in ("low", "medium", "high") for d in defects)):
            raise ValueError("Invalid output QA score, verdict or defects; review required")
        parsed["quality_score"] = astra_client.normalize_qa_score(raw_score)

        report_id = self._save_astra_report(
            project_id=project_id,
            report_type="output_qa",
            payload_data=parsed,
            chunk_id=chunk_id,
            scene_index=int(chunk["scene_index"]),
            video_take_id=video_take_id,
        )
        self._mark_job(job["id"], progress_current=3, progress_total=3, stage_label="Output QA complete")
        await self.ws_hub.broadcast(
            "astra_report_created",
            {"project_id": project_id, "report_id": report_id, "report_type": "output_qa", "chunk_id": chunk_id},
        )
        return parsed

    async def _astra_character_architect(self, job: Dict[str, Any], payload: Dict[str, Any]) -> None:
        project_id = job["project_id"]
        form_id = str(payload["form_id"])
        mode = str(payload.get("mode") or "auto_describe")
        sample_chunk_id = payload.get("sample_chunk_id")
        effort = str(payload.get("reasoning_effort") or "medium")
        apply_desc = bool(payload.get("apply_descriptions", True))

        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            frow = db.row_to_dict(
                conn.execute(
                    """
                    SELECT cf.*, c.name AS character_name, c.faction, c.series_name
                    FROM character_forms cf JOIN characters c ON c.id = cf.character_id
                    WHERE cf.id = ?
                    """,
                    (form_id,),
                ).fetchone()
            )
            if not proj or not frow:
                raise RuntimeError("Project or character form not found")
            media_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM character_media WHERE form_id = ? ORDER BY is_primary DESC, created_at ASC",
                    (form_id,),
                ).fetchall()
            ]
            sample_kf = None
            if sample_chunk_id:
                crow = conn.execute("SELECT source_keyframe_path FROM chunks WHERE id = ?", (sample_chunk_id,)).fetchone()
                if crow and crow["source_keyframe_path"] and Path(crow["source_keyframe_path"]).is_file():
                    sample_kf = Path(crow["source_keyframe_path"])

        src_imgs = [m for m in media_rows if m["bank"] == "source" and Path(m["file_path"]).is_file()][:4]
        tgt_imgs = [m for m in media_rows if m["bank"] == "target" and Path(m["file_path"]).is_file()][:5]

        images: List[Path] = []
        img_lines: List[str] = []
        if mode == "critique_and_caption" and tgt_imgs:
            for m in tgt_imgs:
                images.append(Path(m["file_path"]))
                img_lines.append(f"Image {len(images)}: Target Style Bank view_angle='{m['view_angle']}' (is_sheet={bool(m['is_sheet'])})")
            if src_imgs:
                images.append(Path(src_imgs[0]["file_path"]))
                img_lines.append(f"Image {len(images)}: Original Source Bank reference for silhouette comparison")
        else:
            for m in src_imgs:
                images.append(Path(m["file_path"]))
                img_lines.append(f"Image {len(images)}: Source Bank capture (angle={m['view_angle']})")
            for m in tgt_imgs[:2]:
                images.append(Path(m["file_path"]))
                img_lines.append(f"Image {len(images)}: Existing Target Style reference (angle={m['view_angle']})")
            if sample_kf and len(images) < 4:
                images.append(sample_kf)
                img_lines.append(f"Image {len(images)}: Sample episode frame containing this character")

        if not images:
            raise RuntimeError("Add at least 1 Source or Target image to this character form before running Astra Architect.")

        self._mark_job(job["id"], progress_current=1, progress_total=2, stage_label=f"GPT-6.3 Astra analyzing {frow['character_name']} ({frow['name']})...")
        await self._broadcast_job(job["id"])

        prompt = (
            f"You are GPT-6.3 Astra acting as Lead Character Art Director & LoRA Dataset Architect for {frow['series_name']}.\n"
            f"Character: {frow['character_name']} | Form: {frow['name']} (type={frow['form_type']}, faction={frow.get('faction') or 'none'})\n"
            f"Task Mode: {mode}\n"
            f"Project Style Bible: {proj.get('default_style_prompt') or config.DEFAULT_STYLE_PROMPT}\n"
            "Do NOT run shell commands. Inspect the attached reference images:\n" + "\n".join(img_lines) + "\n\n"
            "Deliverables:\n"
            "1. `source_description`: Crisp 1-2 sentence visual recognition description of the ORIGINAL source appearance (key colors, silhouette, head/armor markers) so local qwen3-vl:32b recognizes this form reliably.\n"
            "2. `target_description`: Film-grade photorealistic material & design description (exact alloys, weathered textures, hide/fur/scales, optics/eyes, silhouette fidelity) for local FLUX.2 Character Sheet Studio.\n"
            "3. `recommended_lora_trigger`: Clean unique token like `vdp_dreadlord_trex`.\n"
            "4. `consistency_score` (1-10), `sheet_critique`, and `weak_angles`: Critique Target Bank views for cross-angle consistency (or note what views are still needed).\n"
            "5. `angle_captions`: For each Target Bank `view_angle` present, write a rich Kohya/ai-toolkit training caption starting with the trigger token.\n"
            "Return ONLY valid JSON matching the schema."
        )

        parsed = await astra_client.run_astra_json(
            prompt=prompt,
            schema=astra_client.SCHEMA_CHARACTER_ARCHITECT,
            image_paths=images,
            reasoning_effort=effort,
            cancel_event=self._current_cancel_async,
        )

        # Persist upgraded descriptions & per-angle LoRA captions onto character_forms
        captions_map: Dict[str, str] = {}
        for item in parsed.get("angle_captions") or []:
            va = str(item.get("view_angle") or "").strip()
            cap = str(item.get("caption") or "").strip()
            if va and cap:
                captions_map[va] = cap

        with db.db_conn() as conn:
            sets = ["updated_at = ?"]
            vals: List[Any] = [db.utc_now()]
            if apply_desc:
                if parsed.get("source_description"):
                    sets.append("source_description = ?")
                    vals.append(parsed["source_description"].strip())
                if parsed.get("target_description"):
                    sets.append("target_description = ?")
                    vals.append(parsed["target_description"].strip())
                if parsed.get("recommended_lora_trigger") and not (frow.get("lora_trigger") or "").strip():
                    sets.append("lora_trigger = ?")
                    vals.append(parsed["recommended_lora_trigger"].strip())
            if captions_map:
                sets.append("lora_captions_json = ?")
                vals.append(json.dumps(captions_map))
            vals.append(form_id)
            conn.execute(f"UPDATE character_forms SET {', '.join(sets)} WHERE id = ?", vals)

        report_id = self._save_astra_report(
            project_id=project_id,
            report_type="character_architect",
            payload_data=parsed,
            form_id=form_id,
        )
        self._mark_job(job["id"], progress_current=2, progress_total=2, stage_label="Astra Character Architect complete")
        await self.ws_hub.broadcast("characters_updated", {"project_id": project_id, "form_id": form_id})
        await self.ws_hub.broadcast(
            "astra_report_created",
            {"project_id": project_id, "report_id": report_id, "report_type": "character_architect", "form_id": form_id},
        )

    # -----------------------------------------------------------------------
    # Videepo Calibration Dojo Runner (Sandboxed Hill-Climb & Matrix Sweeps)
    # -----------------------------------------------------------------------

    @staticmethod
    def _build_chained_anchor_prompt(
        sheets: List[Dict[str, Any]],
        scene_description: str = "",
        lora_triggers: Optional[List[str]] = None,
    ) -> str:
        """Build a character-sheet-locked FLUX.2 prompt for chained Mid/End anchor keyframes."""
        parts: List[str] = [
            "Edit image 1 into an ultra-photorealistic IMAX live-action sci-fi film frame with Industrial Light & Magic VFX.",
            "CRITICAL CONTINUITY LOCK (image 2 is the Start Keyframe of THIS EXACT SAME SHOT): "
            "Match the exact lighting, color grading, atmosphere, environment surfaces, corridor architecture, "
            "and material craftsmanship from image 2 with zero style drift, while STRICTLY preserving the exact "
            "camera framing, head/body rotation, jaw position, reflections, and spatial pose of image 1.",
        ]
        valid_sheets = [s for s in (sheets or [])[:2] if s.get("file_path") and Path(s["file_path"]).is_file()]
        for offset, sh in enumerate(valid_sheets):
            img_num = 3 + offset
            desc = str(sh.get("description") or sh.get("name") or "the character").strip()
            is_sheet = bool(sh.get("is_sheet", False))
            ref_kind = "multi-angle character turnaround reference sheet" if is_sheet else "character design reference"
            parts.append(
                f"CHARACTER DESIGN & MATERIAL LOCK (image {img_num} is the {ref_kind} for {desc}): "
                f"Render {desc} strictly using the exact armored plating, panel seams, mechanical joints, surface weathering, "
                f"markings, colors, and glowing optics shown in image {img_num} and image 2. "
                "NEVER revert mechanical, robotic, armored, or Mecha characters into organic biological animal fur, "
                "skin, or natural whiskers—preserve crisp metallic/armored surface craftsmanship even in tight facial close-ups "
                "and reflections. Match the exact visible camera angle of image 1 using the corresponding view in "
                f"image {img_num}. Do NOT copy the pose, studio grey backdrop, or multi-view grid layout from image {img_num}."
            )
        if scene_description.strip():
            parts.append(f"Scene content & spatial layout to preserve strictly: {scene_description.strip()}")
        prompt = " ".join(parts)
        if lora_triggers:
            missing_t = [t for t in lora_triggers if t and t.lower() not in prompt.lower()]
            if missing_t:
                prompt = ", ".join(missing_t) + ", " + prompt
        return prompt

    async def _ensure_chained_anchor_keyframes(
        self,
        proj: Dict[str, Any],
        chunk: Dict[str, Any],
        start_kf_path: Path,
        anchor_mode: str,
        job_id: str,
        *,
        reverse: bool = False,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Generate (and cache) cohesive Mid and/or End anchor keyframes chained strictly to `start_kf_path`
        and attached Character Sheets via FLUX.2 ReferenceLatent so mechanical/armored design, textures,
        and lighting match Start KF without drifting to organic animals or mid-clip popping.
        """
        if anchor_mode not in ("start_end", "start_mid_end") or not start_kf_path.is_file():
            return {}
        src_clip_str = chunk.get("source_clip_av_path") or chunk.get("source_clip_raw_path")
        if reverse and chunk.get('source_clip_raw_path'):
            src_clip_str = chunk['source_clip_raw_path']  # same indexed source as the reversed guide
        if not src_clip_str or not Path(src_clip_str).is_file():
            return {}

        src_clip = Path(src_clip_str)
        orig_n = max(2, int(chunk.get("original_frame_count") or 24))
        cidx = int(chunk["chunk_index"])
        width = int(proj["width"])
        height = int(proj["height"])
        work_dir = Path(proj["work_dir"])

        targets: List[tuple[str, int]] = []
        if anchor_mode == "start_mid_end" and orig_n >= 16:
            targets.append(("mid", max(1, orig_n // 2)))
        # Store source-space indices. In reverse the far end of the model grid
        # is the original opening, not another copy of the terminal still.
        targets.append(("end", 0 if reverse else orig_n - 1))

        with db.db_conn() as conn:
            sheets, flux_loras, _, lora_triggers = characters_service.resolve_chunk_sheets_and_loras(conn, chunk["id"])
            an_row = conn.execute(
                "SELECT scene_description FROM chunk_analyses WHERE chunk_id = ?",
                (chunk["id"],),
            ).fetchone()
            scene_desc = str(an_row["scene_description"] or "").strip() if an_row else ""

        valid_sheets = [s for s in sheets[:2] if s.get("file_path") and Path(s["file_path"]).is_file()]
        sheet_sig = "|".join(f"{s['file_path']}:{s.get('description', '')}" for s in valid_sheets)
        st = start_kf_path.stat()
        sig = hashlib.sha256(
            f"v2:{start_kf_path}:{st.st_mtime_ns}:{st.st_size}:{sheet_sig}:{scene_desc[:120]}".encode("utf-8")
        ).hexdigest()[:10]
        anc_dir = work_dir / "anchor_keyframes" / f"chunk_{cidx:04d}"
        anc_dir.mkdir(parents=True, exist_ok=True)

        result: Dict[str, Dict[str, Any]] = {}
        missing: List[tuple[str, int, Path]] = []
        for role_key, fidx in targets:
            cached = anc_dir / f"{sig}_{role_key}_f{fidx:03d}.png"
            if cached.is_file():
                result[role_key] = {"path": cached, "frame_idx": fidx}
            else:
                missing.append((role_key, fidx, cached))

        if not missing:
            return result

        prompt = self._build_chained_anchor_prompt(
            valid_sheets,
            scene_description=scene_desc,
            lora_triggers=lora_triggers,
        )

        # Fast-path zero-VRAM-swap Frontier Nano Banana Chained Anchor generation when Google
        # Frontier image_edit is configured and not restricted to local-only. Keeps heavy video
        # models (MiniMax H3 / LTX-2.3) warm in VRAM instead of evicting 35GB+ for FLUX.2.
        use_frontier_anchor = False
        try:
            f_cfg_anc = frontier.get_frontier_settings()
            if f_cfg_anc and not bool(f_cfg_anc.get("strict_local_only")):
                cap_img = frontier.resolve_capability_provider("image_edit")
                if cap_img.get("available") and cap_img.get("provider") == "google":
                    use_frontier_anchor = True
        except Exception:
            use_frontier_anchor = False

        remaining_missing: List[tuple[str, int, Path]] = []
        if use_frontier_anchor:
            frontier_refs: List[Path] = [start_kf_path]
            for sh in valid_sheets:
                sp = Path(sh["file_path"])
                if sp.is_file() and sp not in frontier_refs:
                    frontier_refs.append(sp)
            for role_key, fidx, dst_png in missing:
                if self._current_cancel_async and self._current_cancel_async.is_set():
                    raise InterruptedError("Canceled while generating chained anchor keyframe")
                self._mark_job(
                    job_id,
                    stage_label=f"Chained {role_key.upper()} Anchor #{cidx:04d} via Frontier Nano Banana (zero VRAM swap)...",
                )
                await self._broadcast_job(job_id)
                raw_src_png = anc_dir / f"src_{role_key}_f{fidx:03d}.png"
                tmp_f = dst_png.with_suffix(".frontier.png")
                try:
                    clamped_f, _ = await asyncio.to_thread(media.extract_specific_frame, src_clip, fidx, raw_src_png)
                    f_anc_prompt = (
                        "EXACT PIXEL-FOR-PIXEL RESTYLE OF IMAGE 1 matched seamlessly to the exact lighting, "
                        "materials, character designs, and visual palette of Image 2 (Start Keyframe of this exact shot) "
                        "and any attached canonical character turnaround sheets. Preserve the EXACT camera framing, pose, "
                        "and spatial layout of Image 1 with zero hallucinated rooms or extra characters. "
                        + (scene_desc or "")
                    )
                    await frontier.run_frontier_image_edit(
                        prompt=f_anc_prompt,
                        output_path=tmp_f,
                        source_image_path=raw_src_png,
                        extra_ref_paths=frontier_refs,
                        requested_model_id="frontier_nano_banana",
                        width=width,
                        height=height,
                        exact_resize=True,
                        project_id=proj["id"],
                        job_id=job_id,
                        is_automation=False,
                    )
                    if tmp_f.is_file():
                        f_align = await asyncio.to_thread(media.compute_edge_alignment_score, raw_src_png, tmp_f)
                        if f_align >= 0.35:
                            tmp_f.replace(dst_png)
                            result[role_key] = {"path": dst_png, "frame_idx": clamped_f}
                        else:
                            tmp_f.unlink(missing_ok=True)
                            remaining_missing.append((role_key, fidx, dst_png))
                    else:
                        remaining_missing.append((role_key, fidx, dst_png))
                except Exception:
                    tmp_f.unlink(missing_ok=True)
                    remaining_missing.append((role_key, fidx, dst_png))
                finally:
                    raw_src_png.unlink(missing_ok=True)
            if not remaining_missing:
                return result
        else:
            remaining_missing = missing

        comfy_url = proj.get("comfy_url") or config.DEFAULT_COMFY_URL
        self._current_comfy_url = comfy_url
        client = ComfyClient(comfy_url)
        pipe_cfg = db.parse_json_col(proj.get("pipeline_config_json"), {})
        keep_warm = bool(pipe_cfg.get("keep_flux_ltx_warm", True))
        await self._ensure_model_loaded(client, "flux2_dev", job_id, keep_flux_ltx_warm=keep_warm)

        for role_key, fidx, dst_png in remaining_missing:
            if self._current_cancel_async and self._current_cancel_async.is_set():
                raise InterruptedError("Canceled while generating chained anchor keyframe")
            self._mark_job(job_id, stage_label=f"Generating chained {role_key.upper()} anchor KF (f#{fidx}) for Chunk #{cidx:04d}...")
            await self._broadcast_job(job_id)

            raw_src_png = anc_dir / f"src_{role_key}_f{fidx:03d}.png"
            clamped_f, _ = await asyncio.to_thread(media.extract_specific_frame, src_clip, fidx, raw_src_png)

            staged: List[Path] = []
            try:
                tag = f"anc_{proj['id']}_{cidx:04d}_{role_key}_{int(time.time() * 1000) % 100000}"
                src_rel = client.stage_input_file(raw_src_png, f"videepo_stage/{tag}_src.png")
                start_rel = client.stage_input_file(start_kf_path, f"videepo_stage/{tag}_start.png")
                staged.extend([client.input_dir / src_rel, client.input_dir / start_rel])
                refs = [start_rel]
                for s_i, sh in enumerate(valid_sheets, start=1):
                    s_rel = client.stage_input_file(Path(sh["file_path"]), f"videepo_stage/{tag}_sheet{s_i}.png")
                    staged.append(client.input_dir / s_rel)
                    refs.append(s_rel)

                graph = workflows.build_flux2_edit_workflow(
                    src_image_rel=src_rel,
                    prompt_text=prompt,
                    output_prefix=f"videepo_stage/{tag}_anc",
                    width=width,
                    height=height,
                    steps=28,
                    guidance=4.5,
                    seed=42 + cidx + fidx,
                    char_ref_rels=refs,
                    loras=flux_loras or None,
                )

                async def on_prog(val: int, mx: int, label: str) -> None:
                    self._mark_job(job_id, stage_label=f"Chained {role_key.upper()} Anchor #{cidx:04d}: {label}")
                    await self._broadcast_job(job_id)

                async def on_pid(pid_str: str) -> None:
                    self._mark_job(job_id, comfy_prompt_id=pid_str)
                    await self._broadcast_job(job_id)

                entry = await self._queue_and_wait_with_oom_retry(
                    client, graph, "flux2_dev", job_id, on_progress=on_prog, on_prompt_id=on_pid
                )
                imgs = ((entry.get("outputs") or {}).get("17") or {}).get("images") or []
                if imgs:
                    await client.fetch_output_file_async(imgs[0], dst_png)
                    # Phase 3 Self-Healing Gate #2: Auto-Anchor Sanity Gate
                    # Verify the generated Mid/End anchor matches the real source frame geometry (>= 0.45).
                    # If FLUX.2 hallucinated a different room/scene, auto-heal via surgical Frontier edit
                    # (or safely drop the poisoned anchor so LTX-2.3 never morphs into a hallucination).
                    anc_align = await asyncio.to_thread(media.compute_edge_alignment_score, raw_src_png, dst_png)
                    if anc_align < 0.45:
                        self._mark_job(
                            job_id,
                            stage_label=f"Anchor {role_key.upper()} #{cidx:04d} drifted ({anc_align:.2f}) — auto-healing via Frontier...",
                        )
                        await self._broadcast_job(job_id)
                        healed_ok = False
                        try:
                            tmp_heal = dst_png.with_suffix(".heal.png")
                            heal_anc_prompt = (
                                "EXACT PIXEL-FOR-PIXEL RESTYLE OF IMAGE 1 matched to the exact lighting, armor, "
                                "and room materials of image 2 (Start Keyframe of this exact shot). "
                                "Preserve the EXACT camera angle, crop, and spatial layout of image 1 with zero hallucinated rooms. "
                                + (scene_desc or "")
                            )
                            await frontier.run_frontier_image_edit(
                                prompt=heal_anc_prompt,
                                output_path=tmp_heal,
                                source_image_path=raw_src_png,
                                extra_ref_paths=[start_kf_path],
                                requested_model_id="frontier_nano_banana",
                                width=width,
                                height=height,
                                exact_resize=True,
                                project_id=proj["id"],
                                job_id=job_id,
                                is_automation=True,
                            )
                            if tmp_heal.is_file():
                                heal_align = await asyncio.to_thread(media.compute_edge_alignment_score, raw_src_png, tmp_heal)
                                if heal_align >= 0.35:
                                    tmp_heal.replace(dst_png)
                                    healed_ok = True
                                else:
                                    tmp_heal.unlink(missing_ok=True)
                        except Exception:
                            healed_ok = False
                        if healed_ok:
                            result[role_key] = {"path": dst_png, "frame_idx": clamped_f}
                        else:
                            # Drop poisoned anchor cleanly so video falls back to Frame 0 instead of hallucinating
                            dst_png.unlink(missing_ok=True)
                    else:
                        result[role_key] = {"path": dst_png, "frame_idx": clamped_f}
            finally:
                for sp in staged:
                    sp.unlink(missing_ok=True)
                raw_src_png.unlink(missing_ok=True)

        return result

    def _build_dojo_target_style_summary(self, proj: Dict[str, Any], chunks: List[Dict[str, Any]]) -> str:
        """Build concise Project Style Bible + attached Character Target Descriptions so Astra judges look accurately."""
        parts: List[str] = []
        style = (proj.get("default_style_prompt") or "").strip()
        if style:
            parts.append(f"Project Style Bible: {style[:260]}")
        seen_names = set()
        with db.db_conn() as conn:
            for ch in chunks:
                sheets, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(conn, ch["id"])
                for s in sheets:
                    nm = s.get("name") or ""
                    if nm in seen_names:
                        continue
                    seen_names.add(nm)
                    desc = (s.get("description") or "").strip()
                    if desc:
                        parts.append(f"Character '{nm}': {desc[:180]}")
        return " | ".join(parts)

    def _resolve_chunk_target_kf(self, chunk: Dict[str, Any], override_kf_by_chunk: Optional[Dict[str, Path]] = None) -> Optional[str]:
        if override_kf_by_chunk and chunk["id"] in override_kf_by_chunk:
            p = override_kf_by_chunk[chunk["id"]]
            if p.is_file():
                return str(p)
        with db.db_conn() as conn:
            row = conn.execute(
                "SELECT file_path FROM keyframe_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                (chunk["id"],),
            ).fetchone()
        if row and row["file_path"] and Path(row["file_path"]).is_file():
            return str(row["file_path"])
        return chunk.get("source_keyframe_path")

    async def _render_dojo_keyframe_for_chunk(
        self,
        proj: Dict[str, Any],
        chunk: Dict[str, Any],
        model_id: str,
        params: Dict[str, Any],
        prompt_append: str,
        neg_append: str,
        dst_png: Path,
        job_id: str,
    ) -> float:
        t0 = time.monotonic()
        project_id = proj["id"]
        chunk_id = chunk["id"]
        cidx = int(chunk["chunk_index"])
        width = int(proj["width"])
        height = int(proj["height"])
        work_dir = Path(proj["work_dir"])

        src_kf = Path(chunk["source_keyframe_path"]) if chunk.get("source_keyframe_path") else None
        if not src_kf or not src_kf.is_file():
            raise FileNotFoundError(f"Source keyframe missing for chunk #{cidx:04d}")

        with db.db_conn() as conn:
            analysis_row = db.row_to_dict(
                conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone()
            )
            detected_angle = None
            if analysis_row:
                recs_an = db.parse_json_col(analysis_row.get("recommended_sheets_json"), [])
                if recs_an and isinstance(recs_an[0], dict):
                    detected_angle = recs_an[0].get("detected_angle")
            eff_styles = characters_service.resolve_effective_chunk_styles(conn, chunk_id)
            sheets, flux_loras, _, lora_triggers = characters_service.resolve_chunk_sheets_and_loras(
                conn, chunk_id, detected_angle=detected_angle,
                anchor_offset=int(chunk.get("keyframe_frame_offset") or 0),
            )

        pos_prompt, base_neg = _anchor_prompts(chunk, proj, analysis_row, sheets, eff_styles=eff_styles)

        if prompt_append.strip():
            pos_prompt = f"{pos_prompt.strip()} {prompt_append.strip()}".strip()
        if neg_append.strip():
            base_neg = f"{neg_append.strip()}, {base_neg.strip()}".strip(", ")

        missing_trigs = [t for t in lora_triggers if t.lower() not in pos_prompt.lower()]
        if missing_trigs:
            pos_prompt = ", ".join(missing_trigs) + ", " + pos_prompt

        comfy_url = proj.get("comfy_url") or config.DEFAULT_COMFY_URL
        self._current_comfy_url = comfy_url
        client = ComfyClient(comfy_url)
        pipe_cfg = db.parse_json_col(proj.get("pipeline_config_json"), {})
        keep_warm = bool(pipe_cfg.get("keep_flux_ltx_warm", True))
        await self._ensure_model_loaded(client, model_id, job_id, keep_flux_ltx_warm=keep_warm)

        clamped = dojo_engine.clamp_dojo_params("keyframe", model_id, params)
        seed = int(clamped.get("seed", 42 + cidx))
        staged: List[Path] = []
        try:
            tag = f"dojo_{project_id}_{cidx:04d}_{int(time.time() * 1000) % 100000}"
            src_rel = client.stage_input_file(src_kf, f"videepo_stage/{tag}_src.png")
            staged.append(client.input_dir / src_rel)
            ref_rels: List[str] = []
            for s_idx, sheet in enumerate(sheets[:2], start=2):
                sp = Path(sheet["file_path"])
                if sp.is_file():
                    r_rel = client.stage_input_file(sp, f"videepo_stage/{tag}_ref{s_idx}.png")
                    staged.append(client.input_dir / r_rel)
                    ref_rels.append(r_rel)

            if model_id == "qwen_edit_2511":
                graph = workflows.build_qwen_keyframe_workflow(
                    input_image_rel=src_rel,
                    output_prefix=f"videepo_stage/{tag}_kf",
                    pos_prompt=pos_prompt,
                    neg_prompt=base_neg,
                    width=width,
                    height=height,
                    steps=int(clamped["steps"]),
                    cfg=float(clamped["cfg"]),
                    seed=seed,
                    denoise=float(clamped["denoise"]),
                    ref_image2_rel=ref_rels[0] if len(ref_rels) >= 1 else None,
                    ref_image3_rel=ref_rels[1] if len(ref_rels) >= 2 else None,
                )
                save_node_id = "16"
            else:
                graph = workflows.build_flux2_edit_workflow(
                    src_image_rel=src_rel,
                    prompt_text=pos_prompt,
                    output_prefix=f"videepo_stage/{tag}_kf",
                    width=width,
                    height=height,
                    steps=int(clamped["steps"]),
                    guidance=float(clamped["guidance"]),
                    seed=seed,
                    char_ref_rels=ref_rels,
                    loras=flux_loras or None,
                )
                save_node_id = "17"

            async def on_prog(val: int, mx: int, label: str) -> None:
                self._mark_job(job_id, stage_label=f"Dojo KF #{cidx:04d}: {label}")
                await self._broadcast_job(job_id)

            async def on_pid(pid_str: str) -> None:
                self._mark_job(job_id, comfy_prompt_id=pid_str)
                await self._broadcast_job(job_id)

            entry = await self._queue_and_wait_with_oom_retry(
                client, graph, model_id, job_id, on_progress=on_prog, on_prompt_id=on_pid
            )
            imgs = ((entry.get("outputs") or {}).get(save_node_id) or {}).get("images") or []
            if not imgs:
                raise RuntimeError(f"ComfyUI produced no image output in node {save_node_id}")
            await client.fetch_output_file_async(imgs[0], dst_png)
            return round(time.monotonic() - t0, 2)
        finally:
            for sp in staged:
                sp.unlink(missing_ok=True)


    async def _render_dojo_video_for_chunk(
        self,
        proj: Dict[str, Any],
        chunk: Dict[str, Any],
        model_id: str,
        params: Dict[str, Any],
        prompt_append: str,
        neg_append: str,
        dst_mp4: Path,
        job_id: str,
        override_ref_kf_path: Optional[Path] = None,
    ) -> float:
        t0 = time.monotonic()
        project_id = proj["id"]
        chunk_id = chunk["id"]
        cidx = int(chunk["chunk_index"])
        width = int(proj["width"])
        height = int(proj["height"])
        eff_fps = float(proj["effective_fps"])
        orig_n = int(chunk["original_frame_count"])
        # Match the actual guide grid even for splits retaining the parent lengths.
        wan_n = media.next_wan_4n_plus_1(orig_n)
        ltx_n = media.next_ltx_8n_plus_1(orig_n)
        work_dir = Path(proj["work_dir"])

        with db.db_conn() as conn:
            active_kf = db.row_to_dict(
                conn.execute(
                    "SELECT id, file_path FROM keyframe_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                    (chunk_id,),
                ).fetchone()
            )
            vid_analysis_row = db.row_to_dict(
                conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone()
            )
            vid_sheets, _, video_loras, vid_lora_triggers = characters_service.resolve_chunk_sheets_and_loras(conn, chunk_id)

        ref_kf_path = override_ref_kf_path if (override_ref_kf_path and override_ref_kf_path.is_file()) else None
        if ref_kf_path is None and active_kf and Path(active_kf["file_path"]).is_file():
            ref_kf_path = Path(active_kf["file_path"])

        # If the user explicitly pointed look_ref_chunk_id to a rendered chunk (e.g. chaining
        # across a false scene cut where sub_chunk_index == 0) and has no standalone keyframe,
        # seamlessly extract and chain the last rendered frame of that referenced chunk!
        if ref_kf_path is None and chunk.get("look_ref_chunk_id"):
            with db.db_conn() as conn:
                lref_vid = db.row_to_dict(
                    conn.execute(
                        "SELECT file_path, model_id FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                        (chunk["look_ref_chunk_id"],),
                    ).fetchone()
                )
            if lref_vid and Path(lref_vid["file_path"]).is_file():
                chained_dst = work_dir / "styled_keyframes" / f"chunk_{cidx:04d}" / "chained_from_lookref.png"
                ref_kf_path = await asyncio.to_thread(media.extract_last_frame, Path(lref_vid["file_path"]), chained_dst)
                chained_from_prev = True
                prev_vid_model_id = lref_vid.get("model_id")
        if ref_kf_path is None and chunk.get("source_keyframe_path") and Path(chunk["source_keyframe_path"]).is_file():
            ref_kf_path = Path(chunk["source_keyframe_path"])
        if ref_kf_path is None:
            raise FileNotFoundError(f"Chunk #{cidx:04d} has no reference keyframe available for Dojo video render")

        src_clip_str = chunk.get("source_clip_raw_path") or chunk.get("source_clip_av_path")
        if not src_clip_str or not Path(src_clip_str).is_file():
            raise FileNotFoundError(f"Source chunk clip missing for chunk #{cidx:04d}")
        src_clip = Path(src_clip_str)

        if chunk.get("video_prompt_override"):
            pos_prompt = chunk["video_prompt_override"]
        elif (
            vid_analysis_row
            and int(vid_analysis_row.get("use_grounded_video_prompt", 1)) == 1
            and vid_analysis_row.get("recommended_video_prompt")
        ):
            pos_prompt = vid_analysis_row["recommended_video_prompt"]
        else:
            pos_prompt = proj.get("default_video_prompt") or config.DEFAULT_VIDEO_PROMPT

        if chunk.get("video_neg_override"):
            neg_prompt = chunk["video_neg_override"]
        elif (
            vid_analysis_row
            and int(vid_analysis_row.get("use_grounded_video_prompt", 1)) == 1
            and vid_analysis_row.get("recommended_video_neg_prompt")
        ):
            neg_prompt = vid_analysis_row["recommended_video_neg_prompt"]
        else:
            neg_prompt = proj.get("default_video_neg") or config.DEFAULT_VIDEO_NEG

        if prompt_append.strip():
            pos_prompt = f"{pos_prompt.strip()} {prompt_append.strip()}".strip()
        if neg_append.strip():
            neg_prompt = f"{neg_append.strip()}, {neg_prompt.strip()}".strip(", ")

        missing_vtrigs = [t for t in vid_lora_triggers if t.lower() not in pos_prompt.lower()]
        if missing_vtrigs:
            pos_prompt = ", ".join(missing_vtrigs) + ", " + pos_prompt

        clamped = dojo_engine.clamp_dojo_params("video", model_id, params)
        anchor_mode = str(clamped.get("anchor_mode", "start_only"))
        anchor_strength = float(clamped.get("anchor_strength", 0.75))
        chained_anchors: Dict[str, Dict[str, Any]] = {}
        if anchor_mode in ("start_end", "start_mid_end"):
            chained_anchors = await self._ensure_chained_anchor_keyframes(
                proj, chunk, ref_kf_path, anchor_mode, job_id
            )

        comfy_url = proj.get("comfy_url") or config.DEFAULT_COMFY_URL
        self._current_comfy_url = comfy_url
        client = ComfyClient(comfy_url)
        pipe_cfg = db.parse_json_col(proj.get("pipeline_config_json"), {})
        keep_warm = bool(pipe_cfg.get("keep_flux_ltx_warm", True))

        seed = int(clamped.get("seed", 42 + cidx))
        padded_cache_dir = work_dir / "padded_cache"
        control_cache_dir = work_dir / "control_maps"
        avail_nodes = await client.get_available_nodes()
        eff_ctrl_mode = str(clamped.get("control_mode") or chunk.get("control_mode") or proj.get("control_mode") or "canny")
        cw_pref = str(clamped.get("context_windows") or "auto")
        staged: List[Path] = []
        try:
            tag = f"dojo_{project_id}_{cidx:04d}_{int(time.time() * 1000) % 100000}"
            if model_id == "wan22_vace":
                pad_clip = padded_cache_dir / f"chunk_{cidx:04d}_wan_{width}x{height}.mp4"
                if not pad_clip.is_file():
                    await asyncio.to_thread(
                        media.prepare_wan_padded_clip, src_clip, pad_clip, width, height, eff_fps, orig_n
                    )
                ctrl_vid, ctrl_precomp, _ = await self._prepare_control_video_smart(
                    client,
                    job_id,
                    pad_clip,
                    control_cache_dir,
                    cidx,
                    eff_ctrl_mode,
                    eff_fps,
                    float(clamped["canny_low"]),
                    float(clamped["canny_high"]),
                )
                await self._ensure_model_loaded(client, model_id, job_id, keep_flux_ltx_warm=keep_warm)
                vid_rel = client.stage_input_file(ctrl_vid, f"videepo_stage/{tag}_wan_pad.mp4")
                ref_rel = client.stage_input_file(ref_kf_path, f"videepo_stage/{tag}_ref.png")
                staged.extend([client.input_dir / vid_rel, client.input_dir / ref_rel])
                extra_rel = None
                extra_strength = min(0.75, max(0.45, anchor_strength))
                if chained_anchors.get("end") and Path(chained_anchors["end"]["path"]).is_file():
                    extra_rel = client.stage_input_file(Path(chained_anchors["end"]["path"]), f"videepo_stage/{tag}_end_anc.png")
                    staged.append(client.input_dir / extra_rel)
                graph = workflows.build_wan_vace_workflow(
                    input_video_rel=vid_rel,
                    ref_image_rel=ref_rel,
                    output_prefix=f"videepo_stage/{tag}_clip",
                    pos_prompt=pos_prompt,
                    neg_prompt=neg_prompt,
                    width=width,
                    height=height,
                    wan_length=wan_n,
                    fps=eff_fps,
                    vace_strength=float(clamped["vace_strength"]),
                    canny_low=float(clamped["canny_low"]),
                    canny_high=float(clamped["canny_high"]),
                    steps=int(clamped["steps"]),
                    high_end_step=int(clamped["high_end_step"]),
                    wan_shift=float(clamped.get("wan_shift", 8.0)),
                    cfg=float(clamped["cfg"]),
                    seed=seed,
                    pin_frame0=bool(clamped.get("pin_frame0", True)),
                    extra_ref_image_rel=extra_rel,
                    extra_ref_strength=extra_strength,
                    char_loras=video_loras or None,
                    control_video_is_precomputed=ctrl_precomp,
                    context_windows=cw_pref if ("WanContextWindowsManual" in avail_nodes) else "off",
                    normalize_latent_start=bool(clamped.get("normalize_latent_start", True) and ("NormalizeVideoLatentStart" in avail_nodes)),
                )
                save_node_id = "19"
            elif model_id == "minimax_h3":
                if avail_nodes and ("MiniMaxH3ReferenceToVideo" not in avail_nodes or "MiniMaxH3AddGuide" not in avail_nodes):
                    raise RuntimeError("MiniMax H3 native core nodes are not available in this ComfyUI instance.")
                h3_mode = str(clamped.get("h3_mode") or "ffp").strip().lower()
                h3_turbo_lora = workflows.resolve_minimax_h3_turbo_lora(clamped.get("turbo_lora"))
                h3_quality_lora = str(clamped.get("quality_lora") or "none").strip()
                h3_quality_lora_strength = float(clamped.get("quality_lora_strength", 0.45))
                default_shift_v = 10.0 if h3_turbo_lora == "lightx2v_silver_8s" else 12.0
                h3_steps = max(4, min(12, int(clamped.get("steps", 8 if h3_turbo_lora == "lightx2v_silver_8s" else 6))))
                h3_mp = float(clamped.get("megapixels", 0.65))
                h3_w, h3_h = media.compute_h3_dims(width, height, h3_mp)
                h3_n = media.next_h3_17n_plus_5(orig_n)
                pad_clip = padded_cache_dir / 'indexed_fwd' / f"chunk_{chunk_id}_h3_{h3_w}x{h3_h}_{orig_n}f.mp4"
                if not pad_clip.is_file():
                    await asyncio.to_thread(media.prepare_h3_padded_clip, src_clip, pad_clip, h3_w, h3_h, orig_n)
                await self._ensure_model_loaded(client, model_id, job_id, keep_flux_ltx_warm=False)
                vid_rel = client.stage_input_file(pad_clip, f"videepo_stage/{tag}_h3_pad.mp4")
                ref_rel = client.stage_input_file(ref_kf_path, f"videepo_stage/{tag}_ref.png")
                staged.extend([client.input_dir / vid_rel, client.input_dir / ref_rel])
                h3_ref_rels = [ref_rel]
                sheet_count = 0
                if bool(clamped.get("use_char_sheets", True)) and h3_mode != "style_transfer":
                    with db.db_conn() as _h3c:
                        _sheet_objs, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(_h3c, chunk_id)
                    for s_idx, sobj in enumerate((_sheet_objs or [])[:3]):
                        sp = config.resolve_storage_path(sobj.get("file_path")) if isinstance(sobj, dict) and sobj.get("file_path") else None
                        if sp and sp.is_file():
                            s_rel = client.stage_input_file(sp, f"videepo_stage/{tag}_sheet_{s_idx}.png")
                            staged.append(client.input_dir / s_rel)
                            h3_ref_rels.append(s_rel)
                            sheet_count += 1
                h3_prompt = workflows.format_minimax_h3_prompt(pos_prompt, h3_mode=h3_mode, num_char_sheets=sheet_count)
                if len(h3_windows) > 1:
                    tile_final_end_rel: Optional[str] = None
                    tile_final_prompt = h3_prompt
                    if (
                        h3_end_path
                        and not reverse_pass
                        and h3_mode in ("motion_transfer", "fun_control")
                        and len(h3_ref_rels) < 9
                    ):
                        tile_final_end_rel = client.stage_input_file(h3_end_path, f"videepo_stage/{tag}_h3_final_end.png")
                        staged.append(client.input_dir / tile_final_end_rel)
                        if flf_asset:
                            attached_end_asset_id = str(flf_asset["id"])
                        final_win_len = int(h3_windows[-1][1]) - int(h3_windows[-1][0])
                        end_pic_num = len(h3_ref_rels) + 1
                        final_descs = [
                            *h3_anchor_descriptions,
                            f"<Picture {end_pic_num}> is the exact final frame at the end of this window (Frame {final_win_len - 1}); arrive cleanly at this exact silhouette, design, and lighting by the final frame",
                        ]
                        tile_final_prompt = workflows.format_minimax_h3_prompt(
                            pos_prompt,
                            h3_mode=h3_mode,
                            num_char_sheets=sheet_count,
                            reverse_pass=False,
                            anchor_descriptions=final_descs,
                        )
                    h3_tile_plan = {
                        "windows": h3_windows,
                        "overlap": h3_tile_overlap,
                        "use_prefix_guide": bool(vid_params.get("tile_prefix_guide", False)),
                        "h3_w": h3_w,
                        "h3_h": h3_h,
                        "h3_mode": h3_mode,
                        "h3_steps": h3_steps,
                        "h3_shift_video": h3_shift_video,
                        "h3_shift_audio": h3_shift_audio,
                        "h3_lora_strength": h3_lora_strength,
                        "h3_turbo_lora": h3_turbo_lora,
                        "h3_quality_lora": h3_quality_lora,
                        "h3_quality_lora_strength": h3_quality_lora_strength,
                        "h3_ref_size": h3_ref_size,
                        "h3_attn": h3_attn,
                        "h3_prompt": h3_prompt,
                        "final_end_rel": tile_final_end_rel,
                        "final_prompt": tile_final_prompt,
                        "base_ref_rels": list(h3_ref_rels),
                        "canny_low": float(vid_params.get("canny_low", 0.18)),
                        "canny_high": float(vid_params.get("canny_high", 0.45)),
                    }

                graph = workflows.build_minimax_h3_workflow(
                    src_video_rel=vid_rel,
                    ref_image_rels=h3_ref_rels,
                    prompt_text=h3_prompt,
                    output_prefix=f"videepo_stage/{tag}_h3_clip",
                    width=h3_w,
                    height=h3_h,
                    h3_length=h3_n,
                    h3_mode=h3_mode,
                    steps=h3_steps,
                    shift_video=float(clamped.get("shift_video", default_shift_v)),
                    shift_audio=float(clamped.get("shift_audio", 3.0)),
                    task_lora_strength=float(clamped.get("task_lora_strength", 1.0)),
                    turbo_lora=h3_turbo_lora,
                    quality_lora=h3_quality_lora,
                    quality_lora_strength=h3_quality_lora_strength,
                    ref_image_size=str(clamped.get("ref_image_size", "match")),
                    seed=seed,
                )
                save_node_id = "30"
            else:
                s1_w, s1_h = media.compute_ltx_stage1_dims(width, height)
                if vid_params.get("stage1_w") and vid_params.get("stage1_h"):
                    s1_w = min(768, max(256, media.snap64(int(vid_params["stage1_w"]))))
                    s1_h = min(768, max(256, media.snap64(int(vid_params["stage1_h"]))))
                pad_clip = padded_cache_dir / f"chunk_{chunk_id}_ltx_{s1_w}x{s1_h}_{orig_n}f.mp4"
                if not pad_clip.is_file():
                    await asyncio.to_thread(
                        media.prepare_ltx_padded_clip, src_clip, pad_clip, s1_w, s1_h, eff_fps, orig_n
                    )
                ctrl_vid, ctrl_precomp, _ = await self._prepare_control_video_smart(
                    client,
                    job_id,
                    pad_clip,
                    control_cache_dir,
                    cidx,
                    eff_ctrl_mode,
                    eff_fps,
                    float(clamped["canny_low"]),
                    float(clamped["canny_high"]),
                )
                await self._ensure_model_loaded(client, model_id, job_id, keep_flux_ltx_warm=keep_warm)
                vid_rel = client.stage_input_file(ctrl_vid, f"videepo_stage/{tag}_ltx_pad.mp4")
                ref_rel = client.stage_input_file(ref_kf_path, f"videepo_stage/{tag}_ref.png")
                staged.extend([client.input_dir / vid_rel, client.input_dir / ref_rel])
                extra_guides: List[Dict[str, Any]] = []
                for role_key in ("mid", "end"):
                    anc = chained_anchors.get(role_key)
                    if anc and Path(anc["path"]).is_file():
                        a_rel = client.stage_input_file(Path(anc["path"]), f"videepo_stage/{tag}_{role_key}_anc.png")
                        staged.append(client.input_dir / a_rel)
                        fidx = min(ltx_n - 1, max(1, int(anc["frame_idx"])))
                        extra_guides.append(
                            {
                                "image_rel": a_rel,
                                "frame_idx": fidx,
                                "strength": round(anchor_strength * (0.92 if role_key == "mid" else 1.0), 2),
                            }
                        )
                # Honor explicit Mid-Beat Anchor (flf2v_mid_asset_id) on LTX-2.3 as an intermediate guide too
                if flf_mid_asset and Path(flf_mid_asset["file_path"]).is_file():
                    mid_rel_ltx = client.stage_input_file(
                        Path(flf_mid_asset["file_path"]), f"videepo_stage/{tag}_flf_mid.png"
                    )
                    staged.append(client.input_dir / mid_rel_ltx)
                    raw_m = chunk.get("flf2v_mid_frame_idx")
                    m_idx = int(raw_m) if raw_m is not None else max(1, orig_n // 2)
                    m_idx = max(1, min(max(1, orig_n - 2), m_idx))
                    if reverse_pass:
                        m_idx = max(1, min(max(1, orig_n - 2), (orig_n - 1) - m_idx))
                    extra_guides.append(
                        {
                            "image_rel": mid_rel_ltx,
                            "frame_idx": min(m_idx, max(1, ltx_n - 2)),
                            "strength": round(max(0.80, anchor_strength), 2),
                        }
                    )
                # Honor explicit End-Frame Anchor (flf2v_end_asset_id) on LTX-2.3 too!
                if flf_asset and Path(flf_asset["file_path"]).is_file():
                    end_rel = client.stage_input_file(Path(flf_asset["file_path"]), f"videepo_stage/{tag}_flf_end.png")
                    staged.append(client.input_dir / end_rel)
                    extra_guides.append(
                        {
                            "image_rel": end_rel,
                            "frame_idx": max(1, ltx_n - 1),
                            "strength": round(max(0.80, anchor_strength), 2),
                        }
                    )
                # Auto-attach verified Default LTX-2.3 3-LoRA Quality Stack (3DREAL + AV-Talk + Crisp_Enhance)
                # unless explicitly disabled via use_default_quality_loras=False; verifies each file exists in ComfyUI.
                video_loras = list(video_loras or [])
                if bool(vid_params.get("use_default_quality_loras", True)):
                    try:
                        avail_lora_set = set(await asyncio.to_thread(client.get_available_loras))
                    except Exception:
                        avail_lora_set = set()
                    sc_type = str((vid_analysis_row or {}).get("scene_type") or "character_shot")
                    existing_names = {str(x.get("lora_name") or x.get("name") or "") for x in video_loras if isinstance(x, dict)}
                    for dl in config.DEFAULT_LTX23_QUALITY_LORAS:
                        if dl.get("character_only") and sc_type in ("empty_environment", "vehicle_or_ship"):
                            continue
                        lname = str(dl["lora_name"])
                        if lname in existing_names:
                            continue
                        if avail_lora_set and lname not in avail_lora_set:
                            # Handle Windows backslash variant returned by ComfyUI on some setups
                            alt = lname.replace("/", "\\")
                            if alt in avail_lora_set:
                                lname = alt
                            else:
                                continue
                        video_loras.append({"lora_name": lname, "strength": float(dl["strength"])})
                        existing_names.add(lname)

                extra_loras_ov = vid_params.get("extra_loras") or []
                if isinstance(extra_loras_ov, list) and extra_loras_ov:
                    existing_names = {str(x.get("lora_name") or x.get("name") or "") for x in video_loras if isinstance(x, dict)}
                    for el in extra_loras_ov:
                        if isinstance(el, dict) and (el.get("lora_name") or el.get("name")):
                            en = str(el.get("lora_name") or el.get("name"))
                            if en not in existing_names:
                                video_loras.append(el)
                                existing_names.add(en)

                graph = workflows.build_ltx23_iclora_workflow(
                    src_video_rel=vid_rel,
                    ref_image_rel=ref_rel,
                    prompt_text=pos_prompt,
                    negative_prompt=neg_prompt,
                    output_prefix=f"videepo_stage/{tag}_clip",
                    stage1_w=s1_w,
                    stage1_h=s1_h,
                    num_frames=ltx_n,
                    fps=eff_fps,
                    seed=seed,
                    canny_low=float(clamped["canny_low"]),
                    canny_high=float(clamped["canny_high"]),
                    ic_lora_strength=float(clamped["ic_lora_strength"]),
                    guide_strength=float(clamped["guide_strength"]),
                    frame0_s1_strength=float(clamped["frame0_s1_strength"]),
                    frame0_s2_strength=float(clamped["frame0_s2_strength"]),
                    stage1_mode=str(clamped["stage1_mode"]),
                    stage1_steps=int(clamped["stage1_steps"]),
                    stage1_cfg=float(clamped["stage1_cfg"]),
                    two_stage_upscale=bool(clamped["two_stage_upscale"]),
                    char_loras=video_loras or None,
                    extra_anchor_guides=extra_guides or None,
                    control_video_is_precomputed=ctrl_precomp,
                    use_nag=bool(clamped.get("use_nag", True) and ("NAGuidance" in avail_nodes)),
                    nag_scale=float(clamped.get("nag_scale", 5.0)),
                    nag_alpha=float(clamped.get("nag_alpha", 0.5)),
                    nag_tau=float(clamped.get("nag_tau", 1.5)),
                    context_windows=cw_pref if ("LTXVContextWindows" in avail_nodes) else "off",
                )
                save_node_id = "42"

            async def on_prog(val: int, mx: int, label: str) -> None:
                self._mark_job(job_id, stage_label=f"Dojo Clip #{cidx:04d}: {label}")
                await self._broadcast_job(job_id)

            async def on_pid(pid_str: str) -> None:
                self._mark_job(job_id, comfy_prompt_id=pid_str)
                await self._broadcast_job(job_id)

            entry = await self._queue_and_wait_with_oom_retry(
                client, graph, model_id, job_id, on_progress=on_prog, on_prompt_id=on_pid
            )
            node_out = (entry.get("outputs") or {}).get(save_node_id) or {}
            saved_list = node_out.get("images") or node_out.get("videos") or []
            if not saved_list:
                raise RuntimeError(f"ComfyUI SaveVideo returned no output in node {save_node_id}")
            raw_dojo_dl = dst_mp4.with_suffix(".comfy_raw.tmp.mp4")
            comfy_vid = (
                await client.fetch_output_file_async(saved_list[0], raw_dojo_dl)
                if client.is_remote()
                else client.resolve_output_file(saved_list[0])
            )
            if model_id == "minimax_h3" and bool(clamped.get("lms_repair_pass", False)):
                lms_in_rel = client.stage_input_file(comfy_vid, f"videepo_stage/{tag}_h3_lms_in.mp4")
                staged.append(client.input_dir / lms_in_rel)
                h3_w_d, h3_h_d = media.compute_h3_dims(width, height, float(clamped.get("megapixels", 0.65)))
                lms_graph = workflows.build_minimax_h3_lms_repair_workflow(
                    src_video_rel=lms_in_rel,
                    output_prefix=f"videepo_stage/{tag}_h3_lms",
                    width=h3_w_d,
                    height=h3_h_d,
                    h3_length=media.next_h3_17n_plus_5(orig_n),
                    seed=seed,
                )
                lms_entry = await self._queue_and_wait_with_oom_retry(
                    client, lms_graph, model_id, job_id, on_progress=on_prog, on_prompt_id=on_pid
                )
                lms_out = (lms_entry.get("outputs") or {}).get("30") or {}
                lms_list = lms_out.get("images") or lms_out.get("videos") or []
                if lms_list:
                    lms_dojo_dl = dst_mp4.with_suffix(".comfy_lms_raw.tmp.mp4")
                    comfy_vid = (
                        await client.fetch_output_file_async(lms_list[0], lms_dojo_dl)
                        if client.is_remote()
                        else client.resolve_output_file(lms_list[0])
                    )
            source_ep = config.resolve_storage_path(proj["source_video_path"]) if proj.get("source_video_path") else None
            dst_mp4.parent.mkdir(parents=True, exist_ok=True)
            try:
                await asyncio.to_thread(
                    media.finalize_rendered_chunk,
                    comfy_vid,
                    source_ep,
                    float(chunk["start_sec"]),
                    float(chunk["duration_sec"]),
                    orig_n,
                    width,
                    height,
                    eff_fps,
                    dst_mp4,
                    16,
                    None,
                    0.45,
                    bool(clamped.get("stabilize_exposure", False)),
                    frame_indexed=model_id in ('minimax_h3', 'ltx23', 'wan22_vace'),
                )
            finally:
                if raw_dojo_dl.is_file():
                    raw_dojo_dl.unlink(missing_ok=True)
            return round(time.monotonic() - t0, 2)
        finally:
            for sp in staged:
                sp.unlink(missing_ok=True)


    def _save_dojo_trial(
        self,
        session_id: str,
        iteration_index: int,
        variant_label: str,
        stage: str,
        model_id: str,
        params: Dict[str, Any],
        prompt_append: str,
        neg_prompt_append: str,
        outputs: List[Dict[str, Any]],
        comparison_sheet_path: Optional[Path],
        render_seconds: float,
        local_metrics: Dict[str, Any],
        astra_scores: Dict[str, Any],
        weighted_score: float,
        decision: str,
        hypothesis: str,
        astra_critique: str,
    ) -> str:
        tid = db.new_id("dtl")
        amode = str(params.get("anchor_mode", "start_only"))
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO dojo_trials (
                    id, session_id, iteration_index, variant_label, stage, model_id,
                    params_json, prompt_append, neg_prompt_append, anchor_mode, outputs_json,
                    comparison_sheet_path, render_seconds, local_metrics_json,
                    astra_scores_json, weighted_score, decision, hypothesis, astra_critique, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid,
                    session_id,
                    iteration_index,
                    variant_label,
                    stage,
                    model_id,
                    json.dumps(params),
                    prompt_append,
                    neg_prompt_append,
                    amode,
                    json.dumps(outputs),
                    str(comparison_sheet_path) if comparison_sheet_path else None,
                    render_seconds,
                    json.dumps(local_metrics),
                    json.dumps(astra_scores),
                    weighted_score,
                    decision,
                    hypothesis,
                    astra_critique,
                    db.utc_now(),
                ),
            )
        return tid

    async def _run_dojo_stage_matrix(
        self,
        session_id: str,
        stage: str,
        proj: Dict[str, Any],
        chunks: List[Dict[str, Any]],
        variants: List[Dict[str, Any]],
        dojo_dir: Path,
        cfg: Dict[str, Any],
        job_id: str,
        override_kf_by_chunk: Optional[Dict[str, Path]] = None,
    ) -> tuple[Optional[str], Dict[str, Path], int]:
        """Run a batched Matrix Sweep across 2-4 variants and judge ALL in 1 single Astra call."""
        lock_seed = bool(cfg.get("lock_seed", True))
        effort = str(cfg.get("reasoning_effort", "medium"))
        ext = "png" if stage == "keyframe" else "mp4"

        # Group execution by model_id for VRAM residency efficiency while keeping original display order
        indexed_variants = list(enumerate(variants, start=1))
        exec_order = sorted(indexed_variants, key=lambda pair: str(pair[1].get("model_id", "")))
        results_by_idx: Dict[int, Dict[str, Any]] = {}
        unlocked_seed_base = random.randint(1000, 999999) if not lock_seed else 42

        total_renders = len(variants) * len(chunks)
        done_renders = 0

        for v_idx, v in exec_order:
            model_id = str(v["model_id"])
            v_params = dojo_engine.clamp_dojo_params(stage, model_id, v.get("params"))
            if "seed" not in (v.get("params") or {}):
                v_params["seed"] = 42 if lock_seed else (unlocked_seed_base + v_idx * 101)
            p_app = str(v.get("prompt_append") or "")
            n_app = str(v.get("neg_prompt_append") or "")

            outputs: List[Dict[str, Any]] = []
            outputs_by_chunk: Dict[str, str] = {}
            per_chunk_metrics: List[Dict[str, Any]] = []
            total_sec = 0.0

            for ch in chunks:
                if self._current_cancel_async and self._current_cancel_async.is_set():
                    raise InterruptedError("Dojo canceled by user")
                cidx = int(ch["chunk_index"])
                out_file = dojo_dir / f"{stage}_m{v_idx:02d}_c{cidx:04d}.{ext}"
                self._mark_job(
                    job_id,
                    progress_current=done_renders,
                    progress_total=total_renders + 1,
                    stage_label=f"Dojo Matrix [{v['label']}] Chunk #{cidx:04d} ({done_renders + 1}/{total_renders})...",
                )
                await self._broadcast_job(job_id)

                if stage == "keyframe":
                    sec = await self._render_dojo_keyframe_for_chunk(
                        proj, ch, model_id, v_params, p_app, n_app, out_file, job_id
                    )
                    m = await asyncio.to_thread(
                        dojo_engine.compute_keyframe_metrics, Path(ch["source_keyframe_path"]), out_file
                    )
                else:
                    ov_kf = (override_kf_by_chunk or {}).get(ch["id"])
                    sec = await self._render_dojo_video_for_chunk(
                        proj, ch, model_id, v_params, p_app, n_app, out_file, job_id, override_ref_kf_path=ov_kf
                    )
                    src_clip_p = Path(ch.get("source_clip_av_path") or ch.get("source_clip_raw_path") or "")
                    m = await asyncio.to_thread(dojo_engine.compute_video_metrics, src_clip_p, out_file)

                total_sec += sec
                per_chunk_metrics.append(m)
                outputs_by_chunk[ch["id"]] = str(out_file)
                outputs.append(
                    {
                        "chunk_id": ch["id"],
                        "chunk_index": cidx,
                        "output_path": str(out_file),
                        "render_seconds": sec,
                        "local_metrics": m,
                    }
                )
                done_renders += 1

            results_by_idx[v_idx] = {
                "variant_index": v_idx,
                "label": v["label"],
                "model_id": model_id,
                "params": v_params,
                "prompt_append": p_app,
                "neg_prompt_append": n_app,
                "outputs": outputs,
                "outputs_by_chunk": outputs_by_chunk,
                "render_seconds": round(total_sec, 2),
                "local_metrics": dojo_engine.aggregate_local_metrics(per_chunk_metrics),
            }

        # Compose 1 batched Matrix sheet and judge ALL variants in 1 Astra subscription call!
        self._mark_job(
            job_id,
            progress_current=total_renders,
            progress_total=total_renders + 1,
            stage_label=f"GPT-6.3 Astra judging {len(variants)} {stage} variants (1 batched call)...",
        )
        await self._broadcast_job(job_id)

        chunk_sources = [
            {
                "chunk_id": ch["id"],
                "chunk_index": int(ch["chunk_index"]),
                "source_path": (
                    ch["source_keyframe_path"]
                    if stage == "keyframe"
                    else (ch.get("source_clip_av_path") or ch.get("source_clip_raw_path") or "")
                ),
                "target_kf_path": (
                    self._resolve_chunk_target_kf(ch, override_kf_by_chunk) if stage == "video" else None
                ),
            }
            for ch in chunks
        ]
        ordered_results = [results_by_idx[i] for i in range(1, len(variants) + 1)]
        matrix_sheet = dojo_dir / f"{stage}_matrix_sheet.jpg"
        await asyncio.to_thread(
            dojo_engine.build_dojo_matrix_sheet, stage, chunk_sources, ordered_results, matrix_sheet
        )

        target_style_summary = self._build_dojo_target_style_summary(proj, chunks)
        judge = await astra_client.astra_judge_dojo_matrix(
            stage=stage,
            matrix_sheet=matrix_sheet,
            variant_summaries=ordered_results,
            target_style_summary=target_style_summary,
            reasoning_effort=effort,
            cancel_event=self._current_cancel_async,
        )

        rank_by_label = {str(r.get("label", "")).strip(): r for r in (judge.get("rankings") or [])}
        winner_label = str(judge.get("winner_label") or "").strip()

        best_tid: Optional[str] = None
        best_score = -1.0
        best_outputs_map: Dict[str, Path] = {}

        for vr in ordered_results:
            rk = rank_by_label.get(vr["label"]) or {}
            scores = rk.get("scores") or {}
            wscore = float(rk.get("weighted_score") or astra_client.compute_weighted_dojo_score(stage, scores))
            is_winner = vr["label"] == winner_label
            critique = " | ".join(x for x in [rk.get("strengths"), rk.get("defects")] if x)
            tid = self._save_dojo_trial(
                session_id=session_id,
                iteration_index=vr["variant_index"],
                variant_label=vr["label"],
                stage=stage,
                model_id=vr["model_id"],
                params=vr["params"],
                prompt_append=vr["prompt_append"],
                neg_prompt_append=vr["neg_prompt_append"],
                outputs=vr["outputs"],
                comparison_sheet_path=matrix_sheet,
                render_seconds=vr["render_seconds"],
                local_metrics=vr["local_metrics"],
                astra_scores=scores,
                weighted_score=wscore,
                decision="matrix_winner" if is_winner else "matrix_candidate",
                hypothesis=f"Matrix variant: {vr['label']}",
                astra_critique=critique or judge.get("overall_summary", ""),
            )
            if is_winner or (best_tid is None) or (wscore > best_score and winner_label not in rank_by_label):
                best_tid = tid
                best_score = wscore
                best_outputs_map = {k: Path(v) for k, v in vr["outputs_by_chunk"].items()}

        return best_tid, best_outputs_map, 1

    async def _run_dojo_stage_hill_climb(
        self,
        session_id: str,
        stage: str,
        proj: Dict[str, Any],
        chunks: List[Dict[str, Any]],
        dojo_dir: Path,
        cfg: Dict[str, Any],
        max_iters: int,
        job_id: str,
        override_kf_by_chunk: Optional[Dict[str, Path]] = None,
    ) -> tuple[Optional[str], Dict[str, Path], int]:
        """Run conservative Astra-guided hill-climbing with locked seed and strict Keep/Revert ratchet."""
        lock_seed = bool(cfg.get("lock_seed", True))
        reuse_baseline = bool(cfg.get("reuse_existing_baseline", False))
        target_score = float(cfg.get("target_score", 8.5))
        allow_params = bool(cfg.get("allow_param_tuning", True))
        allow_prompts = bool(cfg.get("allow_prompt_tuning", True))
        allow_models = bool(cfg.get("allow_model_switching", False))
        effort = str(cfg.get("reasoning_effort", "medium"))
        ext = "png" if stage == "keyframe" else "mp4"

        cur_model = (
            str(cfg.get("image_model_id") or proj.get("default_image_model") or config.DEFAULT_IMAGE_MODEL)
            if stage == "keyframe"
            else str(cfg.get("video_model_id") or proj.get("default_video_model") or config.DEFAULT_VIDEO_MODEL)
        )
        # Seed baseline params from chosen seed_source (defaults | best_champion | preset | trial)
        seed_source = str(cfg.get("seed_source") or "defaults")
        seed_preset_id = cfg.get("seed_preset_id")
        seed_trial_id = cfg.get("seed_trial_id")
        director_feedback = str(cfg.get("director_feedback") or "").strip()
        parent_trial_outputs_by_chunk: Dict[str, Path] = {}
        parent_trial_label: Optional[str] = None
        requested_refine_anchor: Optional[str] = None
        c0_params = db.parse_json_col(chunks[0].get("params_json"), {})
        raw_base = dict(c0_params.get("image" if stage == "keyframe" else "video", {}))
        if stage == "video":
            raw_base.setdefault("anchor_mode", str(cfg.get("anchor_mode") or "start_only"))
            raw_base.setdefault("anchor_strength", float(cfg.get("anchor_strength", 0.75)))
        cur_prompt_app = ""
        cur_neg_app = ""
        cur_hypothesis = "Baseline evaluation using current default parameters."

        if seed_source == "trial" and seed_trial_id:
            with db.db_conn() as conn:
                pt = conn.execute("SELECT * FROM dojo_trials WHERE id = ?", (seed_trial_id,)).fetchone()
            if pt:
                cur_model = str(pt["model_id"])
                raw_base = db.parse_json_col(pt["params_json"], {})
                cur_prompt_app = str(pt["prompt_append"] or "")
                cur_neg_app = str(pt["neg_prompt_append"] or "")
                parent_trial_label = str(pt["variant_label"] or f"Trial {seed_trial_id}")
                if stage == "video":
                    req_am = str(cfg.get("anchor_mode") or "")
                    parent_am = str(raw_base.get("anchor_mode") or "start_only")
                    if req_am and req_am != parent_am:
                        requested_refine_anchor = req_am
                for o in db.parse_json_col(pt["outputs_json"], []):
                    cid_o = o.get("chunk_id")
                    op_o = o.get("output_path")
                    if cid_o and op_o and Path(op_o).is_file():
                        parent_trial_outputs_by_chunk[str(cid_o)] = Path(op_o)
                cur_hypothesis = (
                    f"Branched from '{parent_trial_label}' (0s reuse) targeting director critique: {director_feedback[:140]}"
                    if director_feedback
                    else f"Branched from '{parent_trial_label}' ({float(pt['weighted_score'] or 0.0):.1f}/10)."
                )
        elif seed_source == "preset" and seed_preset_id:
            with db.db_conn() as conn:
                pr = conn.execute("SELECT * FROM calibration_presets WHERE id = ?", (seed_preset_id,)).fetchone()
            if pr:
                cur_model = str(pr["model_id"])
                raw_base = db.parse_json_col(pr["params_json"], {})
                if stage == "video":
                    raw_base["anchor_mode"] = pr["anchor_mode"] or raw_base.get("anchor_mode", "start_only")
                    raw_base["anchor_strength"] = float(pr["anchor_strength"] or raw_base.get("anchor_strength", 0.75))
                cur_prompt_app = str(pr["prompt_append"] or "")
                cur_neg_app = str(pr["neg_prompt_append"] or "")
                cur_hypothesis = f"Warm-started from Calibration Preset '{pr['name']}'."
        elif seed_source == "best_champion":
            with db.db_conn() as conn:
                best_t = conn.execute(
                    """
                    SELECT dt.* FROM dojo_trials dt
                    JOIN dojo_sessions ds ON ds.id = dt.session_id
                    WHERE dt.stage = ? AND dt.model_id = ? AND dt.decision IN ('champion', 'matrix_winner')
                    ORDER BY dt.weighted_score DESC, dt.created_at DESC LIMIT 1
                    """,
                    (stage, cur_model),
                ).fetchone()
            if best_t:
                raw_base = db.parse_json_col(best_t["params_json"], {})
                cur_prompt_app = str(best_t["prompt_append"] or "")
                cur_neg_app = str(best_t["neg_prompt_append"] or "")
                cur_hypothesis = f"Warm-started from best past {cur_model} Champion ({float(best_t['weighted_score']):.1f}/10)."

        cur_params = dojo_engine.clamp_dojo_params(stage, cur_model, raw_base)
        fixed_seed = int(cur_params.get("seed", 42))
        if lock_seed:
            cur_params["seed"] = fixed_seed

        # Resolve dominant shot-type & persistent Cross-Run Playbook lessons
        target_style_summary = self._build_dojo_target_style_summary(proj, chunks)
        dom_scene = "any"
        dom_motion = "any"
        with db.db_conn() as conn:
            ph = ",".join("?" for _ in chunks)
            arows = conn.execute(
                f"SELECT scene_type, motion_intensity FROM chunk_analyses WHERE chunk_id IN ({ph})",
                [ch["id"] for ch in chunks],
            ).fetchall()
            stypes = [r["scene_type"] for r in arows if r["scene_type"]]
            mlevels = [r["motion_intensity"] for r in arows if r["motion_intensity"]]
            if stypes:
                dom_scene = max(set(stypes), key=stypes.count)
            if mlevels:
                dom_motion = max(set(mlevels), key=mlevels.count)
            pb_rows = dojo_engine.fetch_relevant_playbook(
                conn, proj["id"], stage, model_id=cur_model, scene_type=dom_scene, motion_intensity=dom_motion, limit=8
            )
        playbook_lines = [f"[{r['outcome'].upper()}] {r['summary']}" for r in pb_rows]

        champion: Optional[Dict[str, Any]] = None
        champion_outputs: Dict[str, Path] = {}
        history_notes: List[str] = []
        stale_rounds = 0
        astra_calls = 0

        for it in range(1, max_iters + 1):
            if self._current_cancel_async and self._current_cancel_async.is_set():
                raise InterruptedError("Dojo canceled by user")

            outputs: List[Dict[str, Any]] = []
            outputs_by_chunk: Dict[str, Path] = {}
            per_chunk_metrics: List[Dict[str, Any]] = []
            total_sec = 0.0
            reused_any = False

            for idx_c, ch in enumerate(chunks, start=1):
                if self._current_cancel_async and self._current_cancel_async.is_set():
                    raise InterruptedError("Dojo canceled by user")
                cidx = int(ch["chunk_index"])
                out_file = dojo_dir / f"{stage}_iter{it:02d}_c{cidx:04d}.{ext}"

                # Optional 0s Baseline Reuse:
                # 1) Branched from a prior Dojo trial (`seed_trial_id`): copy exact parent trial output (0s, untouched Swimlane 3)
                # 2) Otherwise if `reuse_existing_baseline`: copy existing Swimlane 3 active take when Iter 1 & matching model
                reused_parent_file = parent_trial_outputs_by_chunk.get(ch["id"]) if (it == 1 and parent_trial_outputs_by_chunk) else None
                reused_take = None
                if it == 1 and not reused_parent_file and reuse_baseline and not override_kf_by_chunk:
                    tbl = "keyframe_takes" if stage == "keyframe" else "video_takes"
                    with db.db_conn() as conn:
                        trow = conn.execute(
                            f"SELECT version, model_id, file_path, params_json FROM {tbl} WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                            (ch["id"],),
                        ).fetchone()
                    if trow and trow["file_path"] and Path(trow["file_path"]).is_file():
                        t_model = str(trow["model_id"] or "")
                        if t_model == cur_model or (allow_models and t_model in (("flux2_dev", "qwen_edit_2511") if stage == "keyframe" else ("ltx23", "wan22_vace"))):
                            reused_take = dict(trow)

                if reused_parent_file:
                    self._mark_job(
                        job_id,
                        progress_current=it - 1,
                        progress_total=max_iters,
                        stage_label=f"Dojo {stage.upper()} Iter 1 · Reusing parent trial output for #{cidx:04d} (0s)...",
                    )
                    await self._broadcast_job(job_id)
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(reused_parent_file, out_file)
                    sec = 0.0
                    reused_any = True
                    if stage == "keyframe":
                        m = await asyncio.to_thread(
                            dojo_engine.compute_keyframe_metrics, Path(ch["source_keyframe_path"]), out_file
                        )
                    else:
                        src_clip_p = Path(ch.get("source_clip_av_path") or ch.get("source_clip_raw_path") or "")
                        m = await asyncio.to_thread(dojo_engine.compute_video_metrics, src_clip_p, out_file)
                elif reused_take:
                    self._mark_job(
                        job_id,
                        progress_current=it - 1,
                        progress_total=max_iters,
                        stage_label=f"Dojo {stage.upper()} Iter 1 · Reusing active Swimlane 3 take v{reused_take['version']} for #{cidx:04d}...",
                    )
                    await self._broadcast_job(job_id)
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(reused_take["file_path"], out_file)
                    sec = 0.0
                    reused_any = True
                    if idx_c == 1:
                        t_model = str(reused_take["model_id"])
                        cur_model = t_model
                        t_params = db.parse_json_col(reused_take.get("params_json"), {})
                        if t_params:
                            cur_params = dojo_engine.clamp_dojo_params(stage, cur_model, t_params)
                            if lock_seed:
                                fixed_seed = int(cur_params.get("seed", fixed_seed))
                                cur_params["seed"] = fixed_seed
                    if stage == "keyframe":
                        m = await asyncio.to_thread(
                            dojo_engine.compute_keyframe_metrics, Path(ch["source_keyframe_path"]), out_file
                        )
                    else:
                        src_clip_p = Path(ch.get("source_clip_av_path") or ch.get("source_clip_raw_path") or "")
                        m = await asyncio.to_thread(dojo_engine.compute_video_metrics, src_clip_p, out_file)
                else:
                    self._mark_job(
                        job_id,
                        progress_current=it - 1,
                        progress_total=max_iters,
                        stage_label=f"Dojo {stage.upper()} Iter {it}/{max_iters} · Rendering #{cidx:04d} ({idx_c}/{len(chunks)})...",
                    )
                    await self._broadcast_job(job_id)

                    if stage == "keyframe":
                        sec = await self._render_dojo_keyframe_for_chunk(
                            proj, ch, cur_model, cur_params, cur_prompt_app, cur_neg_app, out_file, job_id
                        )
                        m = await asyncio.to_thread(
                            dojo_engine.compute_keyframe_metrics, Path(ch["source_keyframe_path"]), out_file
                        )
                    else:
                        ov_kf = (override_kf_by_chunk or {}).get(ch["id"])
                        sec = await self._render_dojo_video_for_chunk(
                            proj, ch, cur_model, cur_params, cur_prompt_app, cur_neg_app, out_file, job_id, override_ref_kf_path=ov_kf
                        )
                        src_clip_p = Path(ch.get("source_clip_av_path") or ch.get("source_clip_raw_path") or "")
                        m = await asyncio.to_thread(dojo_engine.compute_video_metrics, src_clip_p, out_file)

                total_sec += sec
                per_chunk_metrics.append(m)
                outputs_by_chunk[ch["id"]] = out_file
                outputs.append(
                    {
                        "chunk_id": ch["id"],
                        "chunk_index": cidx,
                        "output_path": str(out_file),
                        "render_seconds": sec,
                        "local_metrics": m,
                    }
                )

            if it == 1 and reused_any and not parent_trial_outputs_by_chunk:
                cur_hypothesis = f"Reused active Swimlane 3 {stage} take ({cur_model}) as 0s baseline."

            agg_metrics = dojo_engine.aggregate_local_metrics(per_chunk_metrics)

            # Wave 2 Local Pre-Prune Guard: skip Astra call on catastrophically broken candidate trials (never prune Iter 1 baseline)
            if it >= 2 and champion is not None and bool(cfg.get("auto_prune_broken", True)):
                prune_thresh = float(cfg.get("auto_prune_threshold", 3.5))
                should_prune, prune_reason = dojo_engine.should_auto_prune_trial(stage, agg_metrics, threshold=prune_thresh)
                if should_prune:
                    lscore = float(agg_metrics.get("local_quality_score") or 0.0)
                    self._save_dojo_trial(
                        session_id=session_id,
                        iteration_index=it,
                        variant_label=f"Iter {it}: Pruned Locally (Saved Astra Call)",
                        stage=stage,
                        model_id=cur_model,
                        params=cur_params,
                        prompt_append=cur_prompt_app,
                        neg_prompt_append=cur_neg_app,
                        outputs=outputs,
                        comparison_sheet_path=None,
                        render_seconds=round(total_sec, 2),
                        local_metrics=agg_metrics,
                        astra_scores={},
                        weighted_score=lscore,
                        decision="pruned_local",
                        hypothesis=cur_hypothesis,
                        astra_critique=f"Auto-pruned locally before Astra call ({prune_reason}). Reverted to Champion.",
                    )
                    history_notes.append(f"Iter {it} ({cur_model}): PRUNED LOCALLY ({prune_reason}); reverted to Champion.")
                    stale_rounds += 1
                    cur_model = champion["model_id"]
                    cur_params = dict(champion["params"])
                    cur_prompt_app = champion["prompt_append"]
                    cur_neg_app = champion["neg_prompt_append"]
                    if stale_rounds >= 2:
                        break
                    continue

            self._mark_job(
                job_id,
                progress_current=it - 1,
                progress_total=max_iters,
                stage_label=f"Dojo {stage.upper()} Iter {it}/{max_iters} · GPT-6.3 Astra judging vs Source & Champion...",
            )
            await self._broadcast_job(job_id)

            bench_entries = []
            for ch in chunks:
                src_p = (
                    ch["source_keyframe_path"]
                    if stage == "keyframe"
                    else (ch.get("source_clip_av_path") or ch.get("source_clip_raw_path") or "")
                )
                bench_entries.append(
                    {
                        "chunk_index": int(ch["chunk_index"]),
                        "source_path": src_p,
                        "target_kf_path": (
                            self._resolve_chunk_target_kf(ch, override_kf_by_chunk) if stage == "video" else None
                        ),
                        "champion_path": str(champion_outputs[ch["id"]]) if ch["id"] in champion_outputs else None,
                        "candidate_path": str(outputs_by_chunk[ch["id"]]),
                    }
                )

            sheet_path = dojo_dir / f"{stage}_iter{it:02d}_compare.jpg"
            await asyncio.to_thread(
                dojo_engine.build_dojo_pairwise_sheet,
                stage,
                bench_entries,
                sheet_path,
                f"Iter {champion['iteration']} ({champion['weighted_score']}/10)" if champion else None,
                f"Iter {it} ({cur_model})",
                8 if director_feedback else 4,
            )

            base_prompt_preview = ""
            with db.db_conn() as conn:
                c0_an = conn.execute("SELECT recommended_prompt, recommended_video_prompt, use_grounded_prompt, use_grounded_video_prompt FROM chunk_analyses WHERE chunk_id = ?", (chunks[0]["id"],)).fetchone()
            if stage == "keyframe":
                base_prompt_preview = (
                    chunks[0].get("style_prompt_override")
                    or (c0_an["recommended_prompt"] if c0_an and int(c0_an["use_grounded_prompt"] or 0) == 1 and c0_an["recommended_prompt"] else None)
                    or proj.get("default_style_prompt")
                    or ""
                )
            else:
                base_prompt_preview = (
                    chunks[0].get("video_prompt_override")
                    or (c0_an["recommended_video_prompt"] if c0_an and int(c0_an["use_grounded_video_prompt"] or 0) == 1 and c0_an["recommended_video_prompt"] else None)
                    or proj.get("default_video_prompt")
                    or ""
                )

            judge = await astra_client.astra_judge_dojo_trial(
                stage=stage,
                comparison_sheet=sheet_path,
                candidate_model=cur_model,
                candidate_params=cur_params,
                candidate_prompt_append=cur_prompt_app,
                candidate_neg_append=cur_neg_app,
                candidate_metrics=agg_metrics,
                champion_context=champion,
                history_notes=history_notes,
                allow_param_tuning=allow_params,
                allow_prompt_tuning=allow_prompts,
                allow_model_switching=allow_models,
                target_style_summary=target_style_summary,
                playbook_lessons=playbook_lines,
                reasoning_effort=effort,
                cancel_event=self._current_cancel_async,
                director_feedback=director_feedback,
                lock_seed=lock_seed,
                base_prompt_preview=str(base_prompt_preview),
            )
            astra_calls += 1

            wscore = float(judge.get("weighted_score") or 5.0)
            winner = str(judge.get("winner") or "candidate")
            critique = str(judge.get("critique") or "")
            primary_defect = str(judge.get("primary_defect") or "")
            full_critique = f"[{primary_defect}] {critique}".strip() if primary_defect else critique

            if champion is None:
                decision = "champion"
                improved = True
            elif winner == "candidate" and wscore >= float(champion["weighted_score"]):
                decision = "champion"
                improved = True
            elif winner == "tie" and wscore > float(champion["weighted_score"]):
                decision = "champion"
                improved = True
            else:
                decision = "reverted"
                improved = False

            iter1_lbl = (
                "Critiqued Parent (0s)"
                if (parent_trial_outputs_by_chunk and director_feedback)
                else ("Parent Trial (0s)" if parent_trial_outputs_by_chunk else "Baseline")
            )
            tid = self._save_dojo_trial(
                session_id=session_id,
                iteration_index=it,
                variant_label=f"Iter {it}: {iter1_lbl if it == 1 else ('Champion' if improved else 'Reverted')}",
                stage=stage,
                model_id=cur_model,
                params=cur_params,
                prompt_append=cur_prompt_app,
                neg_prompt_append=cur_neg_app,
                outputs=outputs,
                comparison_sheet_path=sheet_path,
                render_seconds=round(total_sec, 2),
                local_metrics=agg_metrics,
                astra_scores=judge.get("candidate_scores") or {},
                weighted_score=wscore,
                decision=decision,
                hypothesis=cur_hypothesis,
                astra_critique=full_critique,
            )

            if improved:
                champion = {
                    "trial_id": tid,
                    "iteration": it,
                    "model_id": cur_model,
                    "params": dict(cur_params),
                    "prompt_append": cur_prompt_app,
                    "neg_prompt_append": cur_neg_app,
                    "weighted_score": wscore,
                    "local_metrics": agg_metrics,
                }
                champion_outputs = dict(outputs_by_chunk)
                stale_rounds = 0
                with db.db_conn() as conn:
                    col = "champion_kf_trial_id" if (cfg.get("stage") == "both" and stage == "keyframe") else "champion_trial_id"
                    conn.execute(
                        f"UPDATE dojo_sessions SET {col} = ?, astra_calls_used = astra_calls_used + 1 WHERE id = ?",
                        (tid, session_id),
                    )
            else:
                stale_rounds += 1
                with db.db_conn() as conn:
                    conn.execute(
                        "UPDATE dojo_sessions SET astra_calls_used = astra_calls_used + 1 WHERE id = ?",
                        (session_id,),
                    )

            history_notes.append(
                f"Iter {it} ({decision}, score={wscore}, model={cur_model}, params={json.dumps(cur_params)}): {cur_hypothesis} -> {primary_defect}"
            )
            await self.ws_hub.broadcast("dojo_updated", {"project_id": proj["id"], "session_id": session_id})

            # Conservative early-stopping rules
            # When refining a critiqued parent trial, NEVER early-stop on Iter 1 before testing at least 1 candidate fix!
            allow_early_stop = not (it == 1 and bool(director_feedback))
            if (
                (allow_early_stop and (champion["weighted_score"] >= target_score or bool(judge.get("stop_recommended"))))
                or stale_rounds >= 2
                or it >= max_iters
            ):
                break

            # Build next candidate strictly from Current Champion + bounded Astra proposal
            prop = judge.get("next_proposal") or {}
            next_model = champion["model_id"]
            if allow_models and prop.get("model_id") in (("flux2_dev", "qwen_edit_2511") if stage == "keyframe" else ("ltx23", "wan22_vace")):
                next_model = str(prop["model_id"])

            next_params = dict(champion["params"]) if next_model == champion["model_id"] else dojo_engine.default_params_for_model(stage, next_model)
            if it == 1 and requested_refine_anchor and stage == "video":
                next_params["anchor_mode"] = requested_refine_anchor
                next_params["anchor_strength"] = float(cfg.get("anchor_strength", 0.75))
            if allow_params:
                for k, v in prop.items():
                    if k in ("hypothesis", "model_id", "prompt_append", "neg_prompt_append") or v is None:
                        continue
                    next_params[k] = v
            next_params = dojo_engine.clamp_dojo_params(stage, next_model, next_params)
            if lock_seed:
                next_params["seed"] = fixed_seed
            elif director_feedback and int(next_params.get("seed", fixed_seed)) == int(champion["params"].get("seed", fixed_seed)):
                # Escape anatomy/extra-limb noise basin automatically when seed variation is enabled
                next_params["seed"] = int(fixed_seed) + (it * 101)

            next_p_app = champion["prompt_append"]
            next_n_app = champion["neg_prompt_append"]
            if allow_prompts:
                if prop.get("prompt_append"):
                    next_p_app = str(prop["prompt_append"]).strip()[:240]
                if prop.get("neg_prompt_append"):
                    next_n_app = str(prop["neg_prompt_append"]).strip()[:200]

            cur_model = next_model
            cur_params = next_params
            cur_prompt_app = next_p_app
            cur_neg_app = next_n_app
            cur_hypothesis = str(prop.get("hypothesis") or f"Iter {it + 1} refinement targeting: {primary_defect}")

        return (champion["trial_id"] if champion else None), champion_outputs, astra_calls

    async def _astra_preflight_analyze_chunk(
        self,
        proj: Dict[str, Any],
        chunk: Dict[str, Any],
        job_id: str,
        effort: str = "medium",
        director_feedback: str = "",
    ) -> Dict[str, Any]:
        """
        Dojo Pre-Flight Source Analysis: let GPT-6.3 Astra watch the original source clip
        BEFORE local ComfyUI models render Trial 1 so local models start with an accurate
        base prompt (preventing local VLM misreads like disembodied limbs or missed subjects).
        """
        project_id = proj["id"]
        chunk_id = chunk["id"]
        cidx = int(chunk["chunk_index"])

        with db.db_conn() as conn:
            candidate_forms, active_cast_ids = characters_service.get_project_candidate_forms(conn, project_id)
            existing_form_ids = [
                r["form_id"]
                for r in conn.execute(
                    "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                    (chunk_id,),
                ).fetchall()
            ]

        src_kf = Path(chunk["source_keyframe_path"]) if chunk.get("source_keyframe_path") else None
        src_clip_str = chunk.get("source_clip_av_path") or chunk.get("source_clip_raw_path")
        clip_path = Path(src_clip_str) if src_clip_str and Path(src_clip_str).is_file() else None
        if not src_kf or not src_kf.is_file():
            if clip_path:
                src_kf = Path(proj["work_dir"]) / "source_keyframes" / f"chunk_{cidx:04d}_src.png"
                await asyncio.to_thread(media.extract_specific_frame, clip_path, 0, src_kf)
            else:
                raise FileNotFoundError(f"Source keyframe and clip missing for chunk #{cidx:04d}")

        cache_dir = Path(proj["work_dir"]) / "astra_cache"
        query_emb = await asyncio.to_thread(embedder.compute_image_embedding, src_kf)
        top_candidates = (
            embedder.rank_candidate_forms(query_emb, candidate_forms, active_cast_ids=active_cast_ids, top_k=8)
            if candidate_forms
            else []
        )
        contact_sheet = (
            await asyncio.to_thread(vision.build_character_contact_sheet, top_candidates, cache_dir)
            if top_candidates
            else None
        )
        filmstrip = (
            await asyncio.to_thread(
                vision.build_temporal_filmstrip,
                clip_path,
                cache_dir,
                cidx,
                float(chunk.get("duration_sec") or 2.0),
                "high",
            )
            if clip_path
            else None
        )
        audio_summary = await asyncio.to_thread(
            astra_client.extract_audio_envelope_summary,
            clip_path,
            float(chunk.get("duration_sec") or 0.0),
        )
        chunk_dialogue = (chunk.get("dialogue_text") or "").strip()
        if chunk_dialogue:
            audio_summary = f'{audio_summary} Spoken Dialogue: "{chunk_dialogue}"'

        catalog_lines = [
            f'  [#{i + 1}] id="{s["id"]}" | name="{s["name"]}": {s.get("description") or s["name"]}'
            for i, s in enumerate(top_candidates)
        ]
        catalog_text = "\n".join(catalog_lines) if catalog_lines else "  (No registered characters yet.)"

        images: List[Path] = []
        img_legend: List[str] = []
        if contact_sheet and contact_sheet.is_file():
            images.append(contact_sheet)
            img_legend.append(f"Image {len(images)}: Labeled Character Reference Contact Sheet ([#1], [#2], ...)")
        images.append(src_kf)
        img_legend.append(
            f"Image {len(images)}: Current Source Keyframe (Frame #{chunk.get('keyframe_frame_offset', 0)} of {chunk.get('original_frame_count', 1)} frames)"
        )
        if filmstrip and filmstrip.is_file():
            images.append(filmstrip)
            img_legend.append(f"Image {len(images)}: High-Res Chronological Temporal Filmstrip across the entire chunk (START -> END)")

        feedback_hint = (
            f"\nHUMAN DIRECTOR CORRECTION / FOCUS (A prior local VLM prompt may have caused artifacts — read carefully!):\n"
            f'  "{director_feedback.strip()}"\n'
            "  Ensure `scene_description`, `motion_description`, and `mid_chunk_entrances` describe WHOLE characters and accurate anatomy/limb counts "
            "(NEVER describe an entering full robot/character as a detached/disembodied arm or floating limb!).\n"
            if (director_feedback or "").strip()
            else "\nIMPORTANT ANATOMY ACCURACY RULE: Describe whole entering subjects clearly (e.g. 'a purple robot steps into frame from the right and reaches out with his arm') — NEVER describe an entering character as a detached/disembodied 'robotic arm' or floating body part.\n"
        )

        prompt = (
            f"You are GPT-6.3 Astra performing Dojo Pre-Flight Source Analysis on Chunk #{cidx:04d} "
            f"(Scene {chunk['scene_index']}, {float(chunk['duration_sec']):.2f}s, {chunk['original_frame_count']} frames).\n"
            f"Do NOT run shell commands. Inspect only the attached images:\n" + "\n".join(img_legend) + "\n\n"
            f"Acoustic Context from Original Audio Track:\n  {audio_summary}\n\n"
            f"Registered Character Candidates:\n{catalog_text}\n"
            f"{feedback_hint}\n"
            "Tasks:\n"
            "1. Classify scene_type strictly and write a hyper-accurate, anti-hallucination literal scene_description of ONLY what is visible.\n"
            "2. Match ONLY characters visible at meaningful scale in the Current Source Keyframe, not later filmstrip arrivals. Use exact id strings (e.g. 'frm_...') with realistic confidence (0.0-1.0) and detected_angle. List any visible unregistered characters.\n"
            "3. Describe exact camera_motion, motion_intensity, literal motion_description across the filmstrip, and any mid_chunk_entrances (using whole character descriptions, never disembodied limbs).\n"
            f"4. Recommend the cleanest keyframe frame offset (integer 0..{max(0, int(chunk['original_frame_count']) - 1)}) if needed.\n"
            "5. Provide concise director_notes advising local FLUX.2 / LTX-2.3 prompt & structure care.\n"
            "Return ONLY valid JSON matching the schema."
        )

        self._mark_job(
            job_id,
            progress_current=0,
            progress_total=3,
            stage_label=f"Dojo Pre-Flight · GPT-6.3 Astra analyzing source clip #{cidx:04d}...",
        )
        await self._broadcast_job(job_id)

        parsed = await astra_client.run_astra_json(
            prompt=prompt,
            schema=astra_client.SCHEMA_CHUNK_ESCALATION,
            image_paths=images,
            reasoning_effort=effort,
            cancel_event=self._current_cancel_async,
        )

        valid_map = {s["id"]: s for s in top_candidates}
        threshold = float(proj.get("vision_auto_apply_threshold", config.DEFAULT_VISION_AUTO_APPLY_THRESHOLD))
        recs: List[Dict[str, Any]] = []
        final_form_ids = list(existing_form_ids)
        for m in parsed.get("matched_characters") or []:
            sid = str(m.get("asset_id") or "").strip()
            sheet = valid_map.get(sid)
            if not sheet:
                continue
            conf = max(0.0, min(1.0, float(m.get("confidence", 0.0))))
            if conf < 0.35:
                continue
            status = "suggested"
            if sid in final_form_ids:
                status = "accepted"
            elif conf >= threshold and len(final_form_ids) < 3:
                final_form_ids.append(sid)
                status = "auto_applied"
            recs.append({
                "asset_id": sid,
                "form_id": sid if sid.startswith("frm_") else None,
                "anchor_offset": int(chunk.get("keyframe_frame_offset") or 0),
                "name": sheet["name"],
                "confidence": round(conf, 3),
                "detected_angle": m.get("detected_angle") or "three_quarter",
                "reason": str(m.get("reason") or "").strip(),
                "status": status,
            })

        now = db.utc_now()
        with db.db_conn() as conn:
            conn.execute("DELETE FROM chunk_character_forms WHERE chunk_id = ?", (chunk_id,))
            for slot_idx, fid in enumerate(final_form_ids[:3], start=1):
                conn.execute(
                    "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, ?)",
                    (chunk_id, fid, slot_idx),
                )
            accepted_objs, _, _, _ = characters_service.resolve_chunk_sheets_and_loras(conn, chunk_id)
            rec_pos, rec_neg = vision.synthesize_grounded_prompts(
                scene_type=parsed["scene_type"],
                scene_description=parsed["scene_description"],
                lighting_and_setting=parsed["lighting_and_setting"],
                accepted_sheets=accepted_objs,
                default_style_prompt=proj.get("default_style_prompt") or config.DEFAULT_STYLE_PROMPT,
                default_style_neg=proj.get("default_style_neg") or config.DEFAULT_STYLE_NEG,
            )
            rec_vpos, rec_vneg, advisory = vision.synthesize_grounded_video_prompts(
                scene_type=parsed["scene_type"],
                scene_description=parsed["scene_description"],
                lighting_and_setting=parsed["lighting_and_setting"],
                camera_motion=parsed["camera_motion"],
                motion_description=parsed["motion_description"],
                motion_intensity=parsed["motion_intensity"],
                mid_chunk_entrances=parsed.get("mid_chunk_entrances") or [],
                accepted_sheets=accepted_objs,
                default_video_prompt=proj.get("default_video_prompt") or config.DEFAULT_VIDEO_PROMPT,
                default_video_neg=proj.get("default_video_neg") or config.DEFAULT_VIDEO_NEG,
            )
            if parsed.get("director_notes"):
                advisory = f"Astra Pre-Flight: {parsed['director_notes']}" + (f" | {advisory}" if advisory else "")

            existing_an = conn.execute("SELECT id FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone()
            if existing_an:
                conn.execute(
                    """
                    UPDATE chunk_analyses
                    SET status = 'completed', scene_type = ?, scene_description = ?,
                        lighting_and_setting = ?, recommended_sheets_json = ?,
                        unregistered_characters_json = ?, recommended_prompt = ?,
                        recommended_neg_prompt = ?, use_grounded_prompt = 1,
                        camera_motion = ?, motion_description = ?,
                        motion_intensity = ?, mid_chunk_entrances_json = ?,
                        recommended_video_prompt = ?, recommended_video_neg_prompt = ?,
                        use_grounded_video_prompt = 1,
                        video_advisory = ?, model_used = ?, analyzed_at = ?
                    WHERE chunk_id = ?
                    """,
                    (
                        parsed["scene_type"],
                        parsed["scene_description"],
                        parsed["lighting_and_setting"],
                        json.dumps(recs),
                        json.dumps(parsed.get("unregistered_characters") or []),
                        rec_pos,
                        rec_neg,
                        parsed["camera_motion"],
                        parsed["motion_description"],
                        parsed["motion_intensity"],
                        json.dumps(parsed.get("mid_chunk_entrances") or []),
                        rec_vpos,
                        rec_vneg,
                        advisory,
                        astra_client.ASTRA_MODEL_ID,
                        now,
                        chunk_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO chunk_analyses (
                        id, chunk_id, project_id, status, scene_type, scene_description,
                        lighting_and_setting, recommended_sheets_json, unregistered_characters_json,
                        recommended_prompt, recommended_neg_prompt, use_grounded_prompt,
                        camera_motion, motion_description, motion_intensity, mid_chunk_entrances_json,
                        recommended_video_prompt, recommended_video_neg_prompt, use_grounded_video_prompt,
                        video_advisory, model_used, analyzed_at
                    ) VALUES (?, ?, ?, 'completed', ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                    """,
                    (
                        db.new_id("anl"),
                        chunk_id,
                        project_id,
                        parsed["scene_type"],
                        parsed["scene_description"],
                        parsed["lighting_and_setting"],
                        json.dumps(recs),
                        json.dumps(parsed.get("unregistered_characters") or []),
                        rec_pos,
                        rec_neg,
                        parsed["camera_motion"],
                        parsed["motion_description"],
                        parsed["motion_intensity"],
                        json.dumps(parsed.get("mid_chunk_entrances") or []),
                        rec_vpos,
                        rec_vneg,
                        advisory,
                        astra_client.ASTRA_MODEL_ID,
                        now,
                    ),
                )

        return {
            "chunk_id": chunk_id,
            "chunk_index": cidx,
            "scene_type": parsed["scene_type"],
            "motion_description": parsed["motion_description"],
            "recommended_video_prompt": rec_vpos,
            "director_notes": parsed.get("director_notes") or "",
        }

    async def _run_dojo_job(self, job: Dict[str, Any]) -> None:
        project_id = job["project_id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        session_id = payload.get("session_id")
        if not session_id:
            raise ValueError("Missing session_id for dojo job")

        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            sess = db.row_to_dict(conn.execute("SELECT * FROM dojo_sessions WHERE id = ?", (session_id,)).fetchone())
            if not proj or not sess:
                raise RuntimeError("Dojo session or project not found")
            chunk_ids = db.parse_json_col(sess.get("chunk_ids_json"), [])
            if not chunk_ids:
                raise RuntimeError("Dojo session has no benchmark chunks")
            ph = ",".join("?" for _ in chunk_ids)
            chunks = [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM chunks WHERE project_id = ? AND id IN ({ph}) ORDER BY chunk_index ASC",
                    [project_id, *chunk_ids],
                ).fetchall()
            ]
            if not chunks:
                raise RuntimeError("Benchmark chunks not found")
            conn.execute("UPDATE dojo_sessions SET status = 'running', job_id = ? WHERE id = ?", (job["id"], session_id))

        await self.ws_hub.broadcast("dojo_updated", {"project_id": project_id, "session_id": session_id})
        cfg = db.parse_json_col(sess.get("config_json"), {})
        stage = sess["stage"]
        mode = sess["mode"]
        cfg["stage"] = stage
        dojo_dir = Path(proj["work_dir"]) / "dojo" / session_id
        dojo_dir.mkdir(parents=True, exist_ok=True)

        try:
            champ_kf_id: Optional[str] = None
            champ_vid_id: Optional[str] = None
            total_astra_calls = 0
            preflight_results: List[Dict[str, Any]] = []

            # Optional Dojo Pre-Flight: let GPT-6.3 Astra analyze source clips BEFORE rendering Trial 1
            if bool(cfg.get("astra_source_preflight", False)):
                force_pf = bool(cfg.get("force_source_preflight", False))
                pf_feedback = str(cfg.get("director_feedback") or "").strip()
                pf_effort = str(cfg.get("reasoning_effort") or "medium")
                for ch in chunks:
                    if self._current_cancel_async and self._current_cancel_async.is_set():
                        raise InterruptedError("Dojo canceled by user")
                    with db.db_conn() as conn:
                        an_row = conn.execute("SELECT model_used FROM chunk_analyses WHERE chunk_id = ?", (ch["id"],)).fetchone()
                    already_astra = bool(an_row and str(an_row["model_used"] or "") == astra_client.ASTRA_MODEL_ID)
                    if already_astra and not force_pf and not pf_feedback:
                        continue
                    pf_info = await self._astra_preflight_analyze_chunk(
                        proj, ch, job["id"], effort=pf_effort, director_feedback=pf_feedback
                    )
                    preflight_results.append(pf_info)
                    total_astra_calls += 1
                    with db.db_conn() as conn:
                        conn.execute(
                            "UPDATE dojo_sessions SET astra_calls_used = ? WHERE id = ?",
                            (total_astra_calls, session_id),
                        )
                if preflight_results:
                    await self.ws_hub.broadcast("project_updated", {"project_id": project_id, "reason": "dojo_preflight"})
                    await self.ws_hub.broadcast("dojo_updated", {"project_id": project_id, "session_id": session_id})

            if mode == "matrix_sweep":
                variants = cfg.get("variants") or []
                if not variants:
                    tpl_id = cfg.get("matrix_template_id")
                    if tpl_id and tpl_id in dojo_engine.MATRIX_TEMPLATES:
                        variants = dojo_engine.MATRIX_TEMPLATES[tpl_id]["variants"]
                    else:
                        default_tpl = "flux_guidance_sweep" if stage == "keyframe" else "ltx_canny_calibration"
                        variants = dojo_engine.MATRIX_TEMPLATES[default_tpl]["variants"]
                run_stage = "keyframe" if stage == "keyframe" else "video"
                win_tid, _, calls = await self._run_dojo_stage_matrix(
                    session_id, run_stage, proj, chunks, variants[:4], dojo_dir, cfg, job["id"]
                )
                champ_vid_id = win_tid
                total_astra_calls += calls
                with db.db_conn() as conn:
                    conn.execute(
                        "UPDATE dojo_sessions SET champion_trial_id = ?, astra_calls_used = ? WHERE id = ?",
                        (win_tid, total_astra_calls, session_id),
                    )
            else:
                max_iters = max(2, min(6, int(cfg.get("max_iterations", 3))))
                if stage == "both":
                    kf_iters = max(2, max_iters // 2)
                    vid_iters = max(2, max_iters - kf_iters)
                    champ_kf_id, kf_outputs_map, calls_kf = await self._run_dojo_stage_hill_climb(
                        session_id, "keyframe", proj, chunks, dojo_dir, cfg, kf_iters, job["id"]
                    )
                    total_astra_calls += calls_kf
                    champ_vid_id, _, calls_vid = await self._run_dojo_stage_hill_climb(
                        session_id,
                        "video",
                        proj,
                        chunks,
                        dojo_dir,
                        cfg,
                        vid_iters,
                        job["id"],
                        override_kf_by_chunk=kf_outputs_map,
                    )
                    total_astra_calls += calls_vid
                else:
                    win_tid, _, calls = await self._run_dojo_stage_hill_climb(
                        session_id, stage, proj, chunks, dojo_dir, cfg, max_iters, job["id"]
                    )
                    champ_vid_id = win_tid
                    total_astra_calls += calls

            with db.db_conn() as conn:
                conn.execute(
                    """
                    UPDATE dojo_sessions
                    SET status = 'completed',
                        champion_trial_id = COALESCE(?, champion_trial_id),
                        champion_kf_trial_id = COALESCE(?, champion_kf_trial_id),
                        astra_calls_used = ?,
                        finished_at = ?
                    WHERE id = ?
                    """,
                    (champ_vid_id, champ_kf_id, total_astra_calls, db.utc_now(), session_id),
                )
                distilled = dojo_engine.distill_dojo_lessons(conn, session_id, global_default=True)
                conn.execute(
                    "UPDATE dojo_sessions SET summary_json = ? WHERE id = ?",
                    (
                        json.dumps(
                            {
                                "lessons_distilled": len(distilled),
                                "preflight_chunks": [p["chunk_index"] for p in preflight_results],
                            }
                        ),
                        session_id,
                    ),
                )
            await self.ws_hub.broadcast("dojo_updated", {"project_id": project_id, "session_id": session_id})
        except (ComfyInterruptedError, InterruptedError):
            with db.db_conn() as conn:
                conn.execute(
                    "UPDATE dojo_sessions SET status = 'canceled', finished_at = ? WHERE id = ?",
                    (db.utc_now(), session_id),
                )
            await self.ws_hub.broadcast("dojo_updated", {"project_id": project_id, "session_id": session_id})
            raise
        except Exception as exc:
            with db.db_conn() as conn:
                conn.execute(
                    "UPDATE dojo_sessions SET status = 'failed', error_message = ?, finished_at = ? WHERE id = ?",
                    (str(exc), db.utc_now(), session_id),
                )
            await self.ws_hub.broadcast("dojo_updated", {"project_id": project_id, "session_id": session_id})
            raise

    # ---------------------------------------------------------------------------
    # One-Click Autopilot Pipeline (Analyze -> KF -> Clip -> Astra QA + 1x Retry)
    # ---------------------------------------------------------------------------

    async def _autopilot_apply_qa_fix(
        self,
        proj: Dict[str, Any],
        chunk_id: str,
        qa_payload: Dict[str, Any],
    ) -> Tuple[str, List[str]]:
        """Apply Astra Output QA recommended_fix directly to a chunk before automatic retry."""
        fix = qa_payload.get("recommended_fix") or {}
        stage = str(fix.get("apply_stage") or "clip").strip().lower()
        if stage == "none":
            stage = "clip"
        applied: List[str] = []

        with db.db_conn() as conn:
            chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
            an = db.row_to_dict(conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (chunk_id,)).fetchone())
        if not chunk:
            return "none", []

        suggested_kf = fix.get("suggested_keyframe_offset")
        is_chained_sub = int(chunk.get("sub_chunk_index") or 0) > 0 and chunk.get("continuity_mode", "chain") == "chain"
        if suggested_kf is not None and stage in ("keyframe", "both") and not is_chained_sub:
            clip_str = chunk.get("source_clip_av_path") or chunk.get("source_clip_raw_path")
            if clip_str and Path(clip_str).is_file():
                dst_png = Path(proj["work_dir"]) / "source_keyframes" / f"chunk_{int(chunk['chunk_index']):04d}_src.png"
                clamped, _ = await asyncio.to_thread(media.extract_specific_frame, Path(clip_str), int(suggested_kf), dst_png)
                with db.db_conn() as conn:
                    conn.execute(
                        "UPDATE chunks SET source_keyframe_path = ?, keyframe_frame_offset = ? WHERE id = ?",
                        (str(dst_png), clamped, chunk_id),
                    )
                applied.append(f"kf_offset={clamped}")

        with db.db_conn() as conn:
            chunk_params = db.parse_json_col(chunk.get("params_json"), {})
            vid_params = dict(chunk_params.get("video", {}))
            sets: List[str] = []
            vals: List[Any] = []

            if stage in ("keyframe", "both") and not is_chained_sub:
                if chunk.get("direct_override_asset_id"):
                    sets.append("direct_override_asset_id = NULL")
                    applied.append("unpinned_override")
                sp_rep = (fix.get("suggested_style_prompt_replace") or "").strip()
                sp_add = (fix.get("suggested_style_prompt_append") or "").strip()
                sn_add = (fix.get("suggested_style_neg_append") or "").strip()
                if sp_rep:
                    sets.append("style_prompt_override = ?")
                    vals.append(sp_rep)
                    applied.append("kf_prompt_replaced")
                elif sp_add:
                    base = (
                        chunk.get("style_prompt_override")
                        or (an.get("recommended_prompt") if an else None)
                        or proj.get("default_style_prompt")
                        or ""
                    ).strip()
                    if sp_add.lower() not in base.lower():
                        sets.append("style_prompt_override = ?")
                        vals.append(f"{base} {sp_add}".strip())
                        applied.append("kf_prompt")
                if sn_add:
                    base_n = (
                        chunk.get("style_neg_override")
                        or (an.get("recommended_neg_prompt") if an else None)
                        or proj.get("default_style_neg")
                        or ""
                    ).strip()
                    if sn_add.lower() not in base_n.lower():
                        sets.append("style_neg_override = ?")
                        vals.append(f"{sn_add}, {base_n}".strip(", "))
                        applied.append("kf_neg")

            if stage in ("clip", "both"):
                vp_rep = (fix.get("suggested_video_prompt_replace") or "").strip()
                vp_add = (fix.get("suggested_video_prompt_append") or "").strip()
                vn_add = (fix.get("suggested_video_neg_append") or "").strip()
                if vp_rep:
                    sets.append("video_prompt_override = ?")
                    vals.append(vp_rep)
                    applied.append("vid_prompt_replaced")
                elif vp_add:
                    base_v = (
                        chunk.get("video_prompt_override")
                        or (an.get("recommended_video_prompt") if an else None)
                        or proj.get("default_video_prompt")
                        or ""
                    ).strip()
                    if vp_add.lower() not in base_v.lower():
                        sets.append("video_prompt_override = ?")
                        vals.append(f"{base_v} {vp_add}".strip())
                        applied.append("vid_prompt")
                if vn_add:
                    base_vn = (
                        chunk.get("video_neg_override")
                        or (an.get("recommended_video_neg_prompt") if an else None)
                        or proj.get("default_video_neg")
                        or ""
                    ).strip()
                    if vn_add.lower() not in base_vn.lower():
                        sets.append("video_neg_override = ?")
                        vals.append(f"{vn_add}, {base_vn}".strip(", "))
                        applied.append("vid_neg")
                if fix.get("suggested_canny_low") is not None:
                    vid_params["canny_low"] = round(max(0.08, min(0.45, float(fix["suggested_canny_low"]))), 2)
                    applied.append(f"canny_low={vid_params['canny_low']}")
                if fix.get("suggested_canny_high") is not None:
                    vid_params["canny_high"] = round(max(0.20, min(0.80, float(fix["suggested_canny_high"]))), 2)
                    applied.append(f"canny_high={vid_params['canny_high']}")
                if fix.get("suggested_stage1_mode") in ("dev", "distilled"):
                    vid_params["stage1_mode"] = fix["suggested_stage1_mode"]
                    applied.append(f"mode={vid_params['stage1_mode']}")
                if fix.get("enable_color_match") is True:
                    sets.append("color_match_enabled = 1")
                    applied.append("color_match")

                chunk_params["video"] = vid_params
                sets.append("params_json = ?")
                vals.append(json.dumps(chunk_params))

            if sets:
                vals.append(chunk_id)
                conn.execute(f"UPDATE chunks SET {', '.join(sets)} WHERE id = ?", vals)

        return stage, applied

    async def _run_autopilot_job(self, job: Dict[str, Any]) -> None:
        """
        Hands-off chronological pipeline for a selection or scene:
          1) Analyze missing Swimlane 2 metadata (if Vision is online)
          2) Generate missing Stylized Keyframe (skipping chained sub-chunks automatically)
          3) Render Video Clip with Smart Auto-Rules (scene-locked model + auto Start+End + same-scene continuity)
          4) In `cinema_qa` mode, require a clean verdict and score >= threshold, auto-retry up to `auto_retry_limit` (default 1)
             with Astra's fix on low scores, and flag only shots that still fail after retry.
        """
        project_id = job["project_id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        chunk_ids: List[str] = list(payload.get("chunk_ids") or [])
        quality_profile = str(payload.get("quality_profile") or "cinema_qa").strip().lower()
        auto_retry_limit = max(0, min(2, int(payload.get("auto_retry_limit", 1))))
        qa_pass_threshold = float(payload.get("qa_pass_threshold", 7.5))

        if not chunk_ids:
            raise ValueError("No chunk_ids supplied for Autopilot job")

        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            if not proj:
                raise RuntimeError("Project not found")
            ph = ",".join("?" for _ in chunk_ids)
            ordered_chunks = [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM chunks WHERE project_id = ? AND id IN ({ph}) ORDER BY chunk_index ASC",
                    [project_id, *chunk_ids],
                ).fetchall()
            ]
        if not ordered_chunks:
            return

        total = len(ordered_chunks)
        vurl = proj.get("vision_url") or config.DEFAULT_VISION_URL
        vmodel = proj.get("vision_model") or config.DEFAULT_VISION_MODEL
        vision_online = bool((await VisionClient(vurl, vmodel).check_health()).get("online"))
        astra_ok = False
        if quality_profile == "cinema_qa":
            try:
                astra_ok = bool((await astra_client.check_astra_health()).get("available"))
            except Exception:
                astra_ok = False

        passed_count = 0
        retried_count = 0
        flagged_chunks: List[int] = []

        for idx, ch_init in enumerate(ordered_chunks, start=1):
            if self._current_cancel_async and self._current_cancel_async.is_set():
                raise InterruptedError("Autopilot stopped by user")

            cid = ch_init["id"]
            cidx = int(ch_init["chunk_index"])

            # Refresh chunk + analysis + takes state
            with db.db_conn() as conn:
                chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (cid,)).fetchone())
                an = db.row_to_dict(conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (cid,)).fetchone())
                active_kf = conn.execute(
                    "SELECT id FROM keyframe_takes WHERE chunk_id = ? AND is_active = 1 LIMIT 1", (cid,)
                ).fetchone()

            if not chunk:
                continue

            # Step 1: Analyze if missing and Vision is online
            if vision_online and (not an or an.get("status") != "completed"):
                self._mark_job(
                    job["id"],
                    progress_current=idx - 1,
                    progress_total=total,
                    stage_label=f"Autopilot ({idx}/{total}) #{cidx:04d}: Analyzing...",
                )
                await self._broadcast_job(job["id"])
                sub_an = {
                    "id": job["id"],
                    "project_id": project_id,
                    "chunk_id": cid,
                    "chunk_index": cidx,
                    "payload_json": json.dumps({"vision_model": vmodel}),
                }
                await self._run_analyze_job(sub_an)
                with db.db_conn() as conn:
                    an = db.row_to_dict(conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (cid,)).fetchone())

            # Step 2: Generate Keyframe if missing and NOT a chained sub-chunk
            is_chained_sub = int(chunk.get("sub_chunk_index") or 0) > 0 and chunk.get("continuity_mode", "chain") == "chain"
            if not active_kf and not is_chained_sub:
                self._mark_job(
                    job["id"],
                    progress_current=idx - 1,
                    progress_total=total,
                    stage_label=f"Autopilot ({idx}/{total}) #{cidx:04d}: Generating Keyframe...",
                )
                await self._broadcast_job(job["id"])
                kf_model = chunk.get("image_model_override") or proj.get("default_image_model") or config.DEFAULT_IMAGE_MODEL
                sub_kf = {
                    "id": job["id"],
                    "project_id": project_id,
                    "chunk_id": cid,
                    "chunk_index": cidx,
                    "model_id": kf_model,
                    "payload_json": json.dumps({"model_id": kf_model}),
                }
                await self._run_keyframe_job(sub_kf)

            # Step 3: Resolve Smart Video Model + Quality Profile params
            with db.db_conn() as conn:
                chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (cid,)).fetchone())
                an = db.row_to_dict(conn.execute("SELECT * FROM chunk_analyses WHERE chunk_id = ?", (cid,)).fetchone())
                an_for_route = dict(an) if an else None
                if an_for_route:
                    an_for_route["mid_chunk_entrances"] = db.parse_json_col(an_for_route.get("mid_chunk_entrances_json"), [])
                routed = None
                if not chunk.get("video_model_override"):
                    routed = dojo_engine.resolve_auto_route_preset(
                        conn, project_id, "video", chunk, an_for_route, allow_smart_fallback=True
                    )

            vid_model = (
                chunk.get("video_model_override")
                or (routed["model_id"] if routed else None)
                or proj.get("default_video_model")
                or config.DEFAULT_VIDEO_MODEL
            )
            vid_override: Dict[str, Any] = {}
            extra_vid_payload: Dict[str, Any] = {"explicit_model": bool(chunk.get("video_model_override"))}
            if routed:
                vid_override.update({k: v for k, v in (routed.get("params") or {}).items() if k != "seed"})
                if routed.get("prompt_append"):
                    extra_vid_payload["auto_route_prompt_append"] = routed["prompt_append"]
                if routed.get("neg_prompt_append"):
                    extra_vid_payload["auto_route_neg_append"] = routed["neg_prompt_append"]

            if quality_profile == "fast":
                if vid_model == "ltx23":
                    vid_override["stage1_mode"] = "distilled"
                    vid_override["anchor_mode"] = "start_only"
                else:
                    vid_override["steps"] = 16
                    vid_override["high_end_step"] = 8
                    vid_override["anchor_mode"] = "start_only"
            else:
                # Balanced & Cinema+QA use Smart Auto Start+End Anchors unless preset forces specific mode
                vid_override.setdefault("anchor_mode", "auto")

            def _require_active(conn, take_id: str, *, cid=cid, cidx=cidx) -> None:
                active = conn.execute(
                    "SELECT id FROM video_takes WHERE chunk_id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                    (cid,),
                ).fetchone()
                if not active or active["id"] != take_id:
                    raise RuntimeError(f"Autopilot #{cidx:04d}: missing or changed render take; review required")

            async def _render_once(attempt_num: int) -> str:
                lbl = (
                    f"Autopilot ({idx}/{total}) #{cidx:04d}: Rendering clip ({vid_model})..."
                    if attempt_num == 0
                    else f"Autopilot ({idx}/{total}) #{cidx:04d}: Auto-Retry {attempt_num}/{auto_retry_limit}..."
                )
                self._mark_job(job["id"], progress_current=idx - 1, progress_total=total, stage_label=lbl)
                await self._broadcast_job(job["id"])
                p_payload = {"model_id": vid_model, "params_override": dict(vid_override), **extra_vid_payload}
                if attempt_num > 0:
                    p_payload["params_override"]["seed"] = 42 + cidx + attempt_num * 97
                sub_vid = {
                    "id": job["id"],
                    "project_id": project_id,
                    "chunk_id": cid,
                    "chunk_index": cidx,
                    "model_id": vid_model,
                    "payload_json": json.dumps(p_payload),
                }
                take_id = await self._run_video_job(sub_vid)
                with db.db_conn() as conn:
                    _require_active(conn, take_id)
                return take_id

            active_vid_id = await _render_once(0)

            # Step 4: Cinema + Astra QA Gate with automatic retry once before flagging
            if quality_profile == "cinema_qa" and astra_ok:
                attempt = 0
                while True:
                    self._mark_job(
                        job["id"],
                        progress_current=idx - 1,
                        progress_total=total,
                        stage_label=f"Autopilot ({idx}/{total}) #{cidx:04d}: Astra QA check...",
                    )
                    await self._broadcast_job(job["id"])
                    qa_data = await self._astra_diagnose_output(
                        job,
                        {"chunk_id": cid, "video_take_id": active_vid_id, "reasoning_effort": "medium"},
                    )
                    with db.db_conn() as conn:
                        _require_active(conn, active_vid_id)
                    score = qa_data["quality_score"]
                    passed = (qa_data["overall_verdict"] == "pass" and score >= qa_pass_threshold
                              and not any(d["severity"] == "high" for d in qa_data["defects"]))

                    if passed:
                        passed_count += 1
                        with db.db_conn() as conn:
                            conn.execute(
                                "UPDATE chunk_analyses SET video_advisory = ? WHERE chunk_id = ?",
                                (f"Autopilot Passed ({score:g}/10): {(qa_data.get('summary') or 'Verified clean by Astra QA')[:140]}", cid),
                            )
                        break

                    if attempt < auto_retry_limit:
                        attempt += 1
                        retried_count += 1
                        fix_stage, applied = await self._autopilot_apply_qa_fix(proj, cid, qa_data)
                        if fix_stage in ("keyframe", "both") and not is_chained_sub:
                            self._mark_job(
                                job["id"],
                                progress_current=idx - 1,
                                progress_total=total,
                                stage_label=f"Autopilot ({idx}/{total}) #{cidx:04d}: Retrying Keyframe ({', '.join(applied[:3])})...",
                            )
                            await self._broadcast_job(job["id"])
                            kf_model = chunk.get("image_model_override") or proj.get("default_image_model") or config.DEFAULT_IMAGE_MODEL
                            await self._run_keyframe_job(
                                {
                                    "id": job["id"],
                                    "project_id": project_id,
                                    "chunk_id": cid,
                                    "chunk_index": cidx,
                                    "model_id": kf_model,
                                    "payload_json": json.dumps({"model_id": kf_model, "ignore_direct_override": True}),
                                }
                            )
                        active_vid_id = await _render_once(attempt)
                        continue

                    # Still below threshold after automatic retry -> flag cleanly in Director Inbox
                    flagged_chunks.append(cidx)
                    with db.db_conn() as conn:
                        conn.execute(
                            "UPDATE chunk_analyses SET video_advisory = ? WHERE chunk_id = ?",
                            (
                                (f"Autopilot Flagged ({score:g}/10 after {attempt} retry): "
                                 f"{(qa_data.get('summary') or 'Review recommended')[:140]}"),
                                cid,
                            ),
                        )
                        local_qa = escalation_engine.evaluate_local_shot_qa(conn, cid, qa_threshold=qa_pass_threshold)
                        _require_active(conn, active_vid_id)
                        if qa_data.get("summary"):
                            local_qa["plain_issue"] = str(qa_data["summary"])[:180]
                        escalation_engine.create_shot_review_decision_card(
                            conn,
                            project_id,
                            cid,
                            local_qa,
                            frontier_attempted=True,
                        )
                    await self.ws_hub.broadcast("director_inbox_updated", {"project_id": project_id, "chunk_id": cid})
                    break
            else:
                # Local-first Tier-1 Perceptual QA check (runs even without Astra subscription!)
                with db.db_conn() as conn:
                    local_qa = escalation_engine.evaluate_local_shot_qa(conn, cid, qa_threshold=qa_pass_threshold)
                    _require_active(conn, active_vid_id)
                if local_qa["stage"] == "video" and local_qa["passed"]:
                    passed_count += 1
                elif auto_retry_limit >= 1:
                    retried_count += 1
                    rep_hint = local_qa.get("recommended_local_repair") or {}
                    if rep_hint.get("stabilize_exposure"):
                        vid_override["stabilize_exposure"] = True
                    if rep_hint.get("anchor_mode"):
                        vid_override["anchor_mode"] = rep_hint["anchor_mode"]
                    active_vid_id = await _render_once(1)
                    with db.db_conn() as conn:
                        local_qa2 = escalation_engine.evaluate_local_shot_qa(conn, cid, qa_threshold=qa_pass_threshold)
                        _require_active(conn, active_vid_id)
                        retry_passed = local_qa2["stage"] == "video" and local_qa2["passed"]
                        if retry_passed:
                            passed_count += 1
                        else:
                            flagged_chunks.append(cidx)
                            escalation_engine.create_shot_review_decision_card(conn, project_id, cid, local_qa2)
                    if not retry_passed:
                        await self.ws_hub.broadcast("director_inbox_updated", {"project_id": project_id, "chunk_id": cid})
                else:
                    flagged_chunks.append(cidx)
                    with db.db_conn() as conn:
                        escalation_engine.create_shot_review_decision_card(conn, project_id, cid, local_qa)
                    await self.ws_hub.broadcast("director_inbox_updated", {"project_id": project_id, "chunk_id": cid})

            self._mark_job(
                job["id"],
                progress_current=idx,
                progress_total=total,
                stage_label=f"Autopilot ({idx}/{total}) done · {passed_count} clean · {len(flagged_chunks)} flagged",
            )
            await self._broadcast_job(job["id"])
            await self.ws_hub.broadcast("project_updated", {"project_id": project_id, "reason": "autopilot_chunk_done"})

        summary_lbl = f"Autopilot complete: {passed_count}/{total} passed"
        if retried_count:
            summary_lbl += f", {retried_count} auto-retried"
        if flagged_chunks:
            summary_lbl += f", {len(flagged_chunks)} flagged (#{', #'.join(f'{c:04d}' for c in flagged_chunks[:5])})"
        self._mark_job(job["id"], progress_current=total, progress_total=total, stage_label=summary_lbl)
        await self.ws_hub.broadcast("project_updated", {"project_id": project_id, "reason": "autopilot_completed"})

    async def _run_vfx_restyle_job(self, job: Dict[str, Any]) -> None:
        """Execute a modular `cinematic-restyle` local Astra Code-VFX job for one chunk."""
        project_id = job["project_id"]
        chunk_id = job["chunk_id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        custom_brief = payload.get("custom_brief")
        timeout_sec = int(payload.get("timeout_sec") or 1200)

        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
            if not proj or not chunk:
                raise RuntimeError("Project or chunk not found for vfx_restyle job")
            contract = restyle_vfx.build_shot_contract(
                conn,
                proj,
                chunk,
                custom_brief=custom_brief,
                include_timeline=True,
            )
            max_row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_v FROM video_takes WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
            next_ver = int(max_row["max_v"]) + 1

        cidx = int(chunk["chunk_index"])
        work_dir = Path(proj["work_dir"])
        job_dir = work_dir / "vfx_jobs" / contract["job_id"]

        self._mark_job(
            job["id"],
            progress_current=0,
            progress_total=5,
            stage_label=f"Staging cinematic-restyle workspace #{cidx:04d}...",
        )
        await self._broadcast_job(job["id"])

        comfy_url = proj.get("comfy_url") or config.DEFAULT_COMFY_URL
        self._current_comfy_url = comfy_url
        p_cfg = db.parse_json_col(proj.get("pipeline_config_json"), {})
        keep_warm = bool(p_cfg.get("keep_flux_ltx_warm", True))
        try:
            await self._ensure_model_loaded(
                ComfyClient(comfy_url),
                "flux2_dev",
                job["id"],
                keep_flux_ltx_warm=keep_warm,
            )
        except Exception:
            # Non-fatal: ComfyUI may be offline if Astra chooses pure compositing
            pass

        staged = await asyncio.to_thread(restyle_vfx.stage_vfx_workspace, job_dir, contract)

        loop = asyncio.get_running_loop()

        def _progress_cb(cur: int, tot: int, label: str) -> None:
            self._mark_job(job["id"], progress_current=cur, progress_total=tot, stage_label=label)
            asyncio.run_coroutine_threadsafe(self._broadcast_job(job["id"]), loop)

        vfx_cap = frontier.resolve_capability_provider("code_vfx")
        vfx_provider = str(payload.get("vfx_provider") or vfx_cap.get("provider") or "openai").strip().lower()
        vfx_model = str(payload.get("vfx_model") or vfx_cap.get("model") or "gemini-3.8-flash").strip()
        if vfx_provider == "google" or str(job.get("model_id") or "") == "gemini_vfx":
            res = await asyncio.to_thread(
                restyle_vfx.run_gemini_vfx_restyle_sync,
                job_dir,
                staged,
                model_id=vfx_model,
                timeout_sec=timeout_sec,
                comfy_url=comfy_url,
                progress_cb=_progress_cb,
                cancel_event=self._current_cancel_thread,
            )
        else:
            res = await asyncio.to_thread(
                restyle_vfx.run_astra_vfx_restyle_sync,
                job_dir,
                staged,
                timeout_sec=timeout_sec,
                comfy_url=comfy_url,
                progress_cb=_progress_cb,
                cancel_event=self._current_cancel_thread,
            )

        result_mp4 = Path(res["result_mp4"])
        pre_polish_mp4 = job_dir / "pre_polish.mp4"
        shutil.copy2(result_mp4, pre_polish_mp4)

        out_dir = work_dir / "takes" / f"chunk_{cidx:04d}" / "video"
        out_dir.mkdir(parents=True, exist_ok=True)
        dst_mp4 = out_dir / f"take_{next_ver:03d}.mp4"

        src_clip_str = chunk.get("source_clip_av_path") or chunk.get("source_clip_raw_path")
        src_clip_path = Path(src_clip_str) if src_clip_str and Path(src_clip_str).is_file() else None
        src_ep_str = proj.get("source_video_path")
        src_ep_path = Path(src_ep_str) if src_ep_str and Path(src_ep_str).is_file() else None

        # Optional Stage 2: Low-Sigma LTX-2.3 GPU Polish Pass (default OFF so sharp FLUX.2 Code-VFX edges & motion stay artifact-free)
        enable_gpu_polish = bool(payload.get("enable_gpu_polish", False))
        polish_meta: Dict[str, Any] = {"enabled": enable_gpu_polish, "applied": False}
        publish_source_mp4 = result_mp4

        if enable_gpu_polish:
            try:
                self._mark_job(
                    job["id"],
                    progress_current=4,
                    progress_total=5,
                    stage_label=f"LTX-2.3 GPU Cinema Polish #{cidx:04d} (low-sigma refinement)...",
                )
                await self._broadcast_job(job["id"])

                await self._ensure_model_loaded(
                    ComfyClient(comfy_url),
                    "ltx23",
                    job["id"],
                    keep_flux_ltx_warm=keep_warm,
                )

                # Grounded polish prompt from chunk analysis / overrides
                with db.db_conn() as conn:
                    an_row = conn.execute(
                        "SELECT recommended_video_prompt, scene_description, lighting_and_setting FROM chunk_analyses WHERE chunk_id = ?",
                        (chunk_id,),
                    ).fetchone()
                polish_prompt = (
                    (chunk.get("video_prompt_override") or "").strip()
                    or ((an_row["recommended_video_prompt"] or "").strip() if an_row else "")
                    or (proj.get("default_video_prompt") or "").strip()
                    or config.DEFAULT_VIDEO_PROMPT
                )
                polish_neg = (
                    (chunk.get("video_neg_override") or "").strip()
                    or (proj.get("default_video_neg") or "").strip()
                    or config.DEFAULT_VIDEO_NEG
                )

                async def _on_polish_prog(val: int, max_v: int, _lbl: str) -> None:
                    self._mark_job(
                        job["id"],
                        progress_current=4,
                        progress_total=5,
                        stage_label=f"LTX-2.3 GPU Cinema Polish #{cidx:04d} (step {val}/{max_v})...",
                    )
                    await self._broadcast_job(job["id"])

                async def _on_polish_pid(pid_str: str) -> None:
                    self._mark_job(job["id"], comfy_prompt_id=pid_str)

                p_res = await restyle_vfx.polish_vfx_clip_with_ltx23(
                    result_mp4,
                    job_dir,
                    prompt_text=polish_prompt,
                    negative_prompt=polish_neg,
                    orig_frame_count=int(chunk.get("original_frame_count") or 1),
                    target_w=int(proj.get("width") or 960),
                    target_h=int(proj.get("height") or 720),
                    target_fps=float(proj.get("effective_fps") or 16.0),
                    comfy_url=comfy_url,
                    on_progress=_on_polish_prog,
                    on_prompt_id=_on_polish_pid,
                    cancel_event=self._current_cancel_async,
                )
                publish_source_mp4 = Path(p_res["polished_mp4"])
                polish_meta.update(
                    applied=True,
                    model="ltx23_distilled_polish",
                    sigmas=p_res["polish_sigmas"],
                    elapsed_sec=p_res["elapsed_sec"],
                    pre_polish_path=str(pre_polish_mp4),
                )
            except ComfyInterruptedError:
                raise
            except Exception as p_exc:
                # Non-fatal fallback: preserve verified pre-polish Code-VFX clip
                polish_meta["error"] = str(p_exc)[:400]
                publish_source_mp4 = result_mp4

        # Finalize with exact BT.709 color tags, rational timescale, and bit-exact source audio packet copy
        final_verify: Dict[str, Any] = res.get("verification") or {}
        need_finalize = True
        if not polish_meta["applied"] and src_clip_path is not None:
            try:
                orig_verify = await asyncio.to_thread(restyle_vfx.verify_video_take, src_clip_path, publish_source_mp4)
                if orig_verify.get("ok"):
                    shutil.copy2(publish_source_mp4, dst_mp4)
                    final_verify = orig_verify
                    need_finalize = False
            except Exception:
                pass

        if need_finalize:
            await asyncio.to_thread(
                media.finalize_rendered_chunk,
                publish_source_mp4,
                src_ep_path,
                float(chunk.get("start_sec") or 0.0),
                float(chunk.get("duration_sec") or 0.0),
                int(chunk.get("original_frame_count") or 1),
                int(proj.get("width") or 960),
                int(proj.get("height") or 720),
                float(proj.get("effective_fps") or 16.0),
                dst_mp4,
                12,
                None,
                0.0,
                False,
                "mkl",
                src_clip_path,
            )
            if src_clip_path is not None:
                try:
                    final_verify = await asyncio.to_thread(restyle_vfx.verify_video_take, src_clip_path, dst_mp4)
                except Exception as exc:
                    final_verify = {"ok": False, "summary": f"Verification error: {exc}", "issues": {"error": str(exc)}}

        take_id = db.new_id("vt")
        params_obj: Dict[str, Any] = {
            "provider": "cinematic-restyle",
            "vfx_job_id": contract["job_id"],
            "vfx_job_dir": str(job_dir),
            "vfx_contract_path": staged["contract_path"],
            "atlases_rendered": int(res.get("atlases_rendered") or 0),
            "gpu_polish": polish_meta,
            "astra_summary": (res.get("summary") or "")[:1200],
            "vfx_verify": {
                "ok": bool(final_verify.get("ok")),
                "timing_ok": bool(final_verify.get("timing_ok")),
                "geometry_ok": bool(final_verify.get("geometry_ok")),
                "color_ok": bool(final_verify.get("color_ok")),
                "audio_ok": bool(final_verify.get("audio_ok")),
                "frames_compared": int(final_verify.get("frames_compared") or 0),
                "issues": final_verify.get("issues") or {},
                "summary": final_verify.get("summary") or "",
                "checked_at": db.utc_now(),
            },
        }

        with db.db_conn() as conn:
            auto_kf_id = restyle_vfx.ensure_keyframe_take_from_video(
                conn,
                work_dir,
                chunk,
                dst_mp4,
                source_type="astra_vfx",
                model_id="astra_vfx",
                prompt_used=contract["brief"],
            )
            conn.execute("UPDATE video_takes SET is_active = 0 WHERE chunk_id = ?", (chunk_id,))
            conn.execute(
                """
                INSERT INTO video_takes (
                    id, chunk_id, version, model_id, file_path, keyframe_take_id,
                    prompt_used, neg_prompt_used, params_json, is_favorite, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    take_id,
                    chunk_id,
                    next_ver,
                    "gemini_vfx" if vfx_provider == "google" else "astra_vfx",
                    str(dst_mp4),
                    auto_kf_id,
                    contract["brief"],
                    "",
                    json.dumps(params_obj),
                    0,
                    1,
                    db.utc_now(),
                ),
            )
            # Frontier -> Local Distillation Hook: extract shot recipe & harvest verified plates
            if final_verify.get("ok") and src_clip_path is not None:
                try:
                    an_row = conn.execute(
                        "SELECT scene_type, motion_intensity, camera_motion FROM chunk_analyses WHERE chunk_id = ?",
                        (chunk_id,),
                    ).fetchone()
                    lora_row = conn.execute(
                        "SELECT trigger_word FROM series_lora_adapters WHERE status = 'active' AND lora_type = 'series_style' LIMIT 1"
                    ).fetchone()
                    vfx_distillation.distill_frontier_vfx_job(
                        conn,
                        project_id=project_id,
                        chunk_id=chunk_id,
                        chunk_index=cidx,
                        job_dir=job_dir,
                        source_mp4=src_clip_path,
                        provider=vfx_provider,
                        model_id="gemini_vfx" if vfx_provider == "google" else "astra_vfx",
                        scene_type=str(an_row["scene_type"] or "") if an_row else "",
                        motion_intensity=str(an_row["motion_intensity"] or "") if an_row else "",
                        camera_motion=str(an_row["camera_motion"] or "") if an_row else "",
                        style_trigger=str(lora_row["trigger_word"] or "") if lora_row else "",
                    )
                except Exception:
                    pass
            conn.execute(
                """
                UPDATE chunks
                SET continuity_stale = 1
                WHERE project_id = ? AND scene_index = ? AND sub_chunk_index = ? AND continuity_mode = 'chain'
                """,
                (project_id, chunk["scene_index"], int(chunk["sub_chunk_index"]) + 1),
            )

        self._mark_job(
            job["id"],
            progress_current=5,
            progress_total=5,
            stage_label=f"Astra Code-VFX #{cidx:04d} v{next_ver} done ({'Verified' if final_verify.get('ok') else 'Check issues'})",
        )
        await self.ws_hub.broadcast("chunk_updated", {"project_id": project_id, "chunk_id": chunk_id})

    async def _run_local_vfx_job(self, job: dict[str, Any]) -> str:
        """Execute 100% local zero-subscription Flow-VFX (FLUX.2 key states + bidirectional DIS optical flow)."""
        project_id = job["project_id"]
        chunk_id = job["chunk_id"]
        payload = db.parse_json_col(job.get("payload_json"), {})
        custom_brief = payload.get("custom_brief")
        atlas_model = str(payload.get("model_id") or "flux2_dev")
        max_keys = int(payload.get("max_keys") or 6)
        steps = int(payload.get("steps") or 28)
        reuse_active_kf = bool(payload.get("reuse_active_keyframe", True))
        explicit_preset = payload.get("quality_preset")
        quality_preset = str(explicit_preset or "standard").strip().lower()

        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            chunk = db.row_to_dict(conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())
            if not proj or not chunk:
                raise RuntimeError("Project or chunk not found for local_vfx job")
            # Auto-tune Local Flow-VFX v4 from closest distilled Frontier recipe when no preset was forced
            if not explicit_preset:
                try:
                    an_loc = conn.execute(
                        "SELECT scene_type FROM chunk_analyses WHERE chunk_id = ?",
                        (chunk_id,),
                    ).fetchone()
                    src_p_loc = chunk.get("source_clip_raw_path") or chunk.get("source_clip_av_path")
                    if src_p_loc and Path(src_p_loc).is_file():
                        cs_loc = local_flow_vfx.detect_vfx_chroma_shift(Path(src_p_loc))
                        fc_loc = int(chunk.get("original_frame_count") or 0)
                        rec = vfx_distillation.match_best_vfx_recipe(
                            conn,
                            scene_type=str(an_loc["scene_type"] or "") if an_loc else "",
                            chroma_shift=cs_loc,
                            frame_count=fc_loc,
                        )
                        if rec:
                            max_keys = max(max_keys, int(rec["recommended_max_keys"]))
                except Exception:
                    pass
            contract = restyle_vfx.build_shot_contract(
                conn,
                proj,
                chunk,
                custom_brief=custom_brief,
                include_timeline=True,
            )
            max_row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_v FROM video_takes WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
            next_ver = int(max_row["max_v"]) + 1

        cidx = int(chunk["chunk_index"])
        work_dir = Path(proj["work_dir"])
        job_dir = work_dir / "vfx_jobs" / f"local-{contract['job_id']}"

        self._mark_job(
            job["id"],
            progress_current=0,
            progress_total=5,
            stage_label=f"Staging Local Flow-VFX workspace #{cidx:04d}...",
        )
        await self._broadcast_job(job["id"])

        comfy_url = proj.get("comfy_url") or config.DEFAULT_COMFY_URL
        self._current_comfy_url = comfy_url
        p_cfg = db.parse_json_col(proj.get("pipeline_config_json"), {})
        keep_warm = bool(p_cfg.get("keep_flux_ltx_warm", True))
        await self._ensure_model_loaded(
            ComfyClient(comfy_url),
            atlas_model,
            job["id"],
            keep_flux_ltx_warm=keep_warm,
        )

        staged = await asyncio.to_thread(restyle_vfx.stage_vfx_workspace, job_dir, contract)

        loop = asyncio.get_running_loop()

        def _progress_cb(cur: int, tot: int, label: str) -> None:
            self._mark_job(job["id"], progress_current=cur, progress_total=tot, stage_label=label)
            asyncio.run_coroutine_threadsafe(self._broadcast_job(job["id"]), loop)

        res = await asyncio.to_thread(
            local_flow_vfx.run_local_flow_vfx_sync,
            job_dir,
            staged,
            comfy_url=comfy_url,
            model_id=atlas_model,
            max_keys=max_keys,
            steps=steps,
            reuse_active_keyframe=reuse_active_kf,
            preferred_kf_offset=int(chunk.get("keyframe_frame_offset") or 0),
            quality_preset=quality_preset,
            progress_cb=_progress_cb,
            cancel_event=self._current_cancel_thread,
        )

        result_mp4 = Path(res["result_mp4"])
        out_dir = work_dir / "takes" / f"chunk_{cidx:04d}" / "video"
        out_dir.mkdir(parents=True, exist_ok=True)
        dst_mp4 = out_dir / f"take_{next_ver:03d}.mp4"

        src_clip_str = chunk.get("source_clip_av_path") or chunk.get("source_clip_raw_path")
        src_clip_path = Path(src_clip_str) if src_clip_str and Path(src_clip_str).is_file() else None
        src_ep_str = proj.get("source_video_path")
        src_ep_path = Path(src_ep_str) if src_ep_str and Path(src_ep_str).is_file() else None

        final_verify: Dict[str, Any] = res.get("verification") or {}
        need_finalize = True
        if src_clip_path is not None:
            try:
                orig_verify = await asyncio.to_thread(restyle_vfx.verify_video_take, src_clip_path, result_mp4)
                if orig_verify.get("ok"):
                    shutil.copy2(result_mp4, dst_mp4)
                    final_verify = orig_verify
                    need_finalize = False
            except Exception:
                pass

        if need_finalize:
            await asyncio.to_thread(
                media.finalize_rendered_chunk,
                result_mp4,
                src_ep_path,
                float(chunk.get("start_sec") or 0.0),
                float(chunk.get("duration_sec") or 0.0),
                int(chunk.get("original_frame_count") or 1),
                int(proj.get("width") or 960),
                int(proj.get("height") or 720),
                float(proj.get("effective_fps") or 16.0),
                dst_mp4,
                12,
                None,
                0.0,
                False,
                "mkl",
                src_clip_path,
            )
            if src_clip_path is not None:
                try:
                    final_verify = await asyncio.to_thread(restyle_vfx.verify_video_take, src_clip_path, dst_mp4)
                except Exception as exc:
                    final_verify = {"ok": False, "summary": f"Verification error: {exc}", "issues": {"error": str(exc)}}

        take_id = db.new_id("vt")
        params_obj: Dict[str, Any] = {
            "provider": "local-flow-vfx",
            "vfx_job_id": f"local-{contract['job_id']}",
            "vfx_job_dir": str(job_dir),
            "vfx_contract_path": staged["contract_path"],
            "atlas_model": atlas_model,
            "anchor_indices": res.get("anchor_indices") or [],
            "atlases_rendered": int(res.get("atlases_rendered") or 0),
            "elapsed_sec": res.get("elapsed_sec"),
            "summary": res.get("summary") or "",
            "vfx_verify": {
                "ok": bool(final_verify.get("ok")),
                "timing_ok": bool(final_verify.get("timing_ok")),
                "geometry_ok": bool(final_verify.get("geometry_ok")),
                "color_ok": bool(final_verify.get("color_ok")),
                "audio_ok": bool(final_verify.get("audio_ok")),
                "frames_compared": int(final_verify.get("frames_compared") or 0),
                "issues": final_verify.get("issues") or {},
                "summary": final_verify.get("summary") or "",
                "checked_at": db.utc_now(),
            },
        }

        with db.db_conn() as conn:
            auto_kf_id = restyle_vfx.ensure_keyframe_take_from_video(
                conn,
                work_dir,
                chunk,
                dst_mp4,
                source_type="local_vfx",
                model_id="local_vfx",
                prompt_used=contract["brief"],
            )
            conn.execute("UPDATE video_takes SET is_active = 0 WHERE chunk_id = ?", (chunk_id,))
            conn.execute(
                """
                INSERT INTO video_takes (
                    id, chunk_id, version, model_id, file_path, keyframe_take_id,
                    prompt_used, neg_prompt_used, params_json, is_favorite, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    take_id,
                    chunk_id,
                    next_ver,
                    "local_vfx",
                    str(dst_mp4),
                    auto_kf_id,
                    contract["brief"],
                    "",
                    json.dumps(params_obj),
                    0,
                    1,
                    db.utc_now(),
                ),
            )
            conn.execute(
                """
                UPDATE chunks
                SET continuity_stale = 1
                WHERE project_id = ? AND scene_index = ? AND sub_chunk_index = ? AND continuity_mode = 'chain'
                """,
                (project_id, chunk["scene_index"], int(chunk["sub_chunk_index"]) + 1),
            )

        self._mark_job(
            job["id"],
            progress_current=5,
            progress_total=5,
            stage_label=f"Local Flow-VFX #{cidx:04d} v{next_ver} done ({len(res.get('anchor_indices') or [])} anchors · 0 cloud tokens)",
        )
        await self.ws_hub.broadcast("chunk_updated", {"project_id": project_id, "chunk_id": chunk_id})
        return take_id
