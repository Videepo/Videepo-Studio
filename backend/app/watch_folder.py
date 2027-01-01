"""
Local Watch-Folder Ingestion Service (Phase 1).

Monitors `./data/inbox/` for newly dropped video files
(.mp4, .mkv, .mov). Waits until file size stabilizes across 2 checks so partial copies
are never ingested, parses optional sidecar `.json`/`.yaml` or filename metadata,
registers the episode project, and moves processed files to `inbox/_processed/`.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config, db

try:
    import yaml  # type: ignore
except Exception:
    yaml = None

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm"}
DEFAULT_INBOX_DIR = config.DB_PATH.parent / "inbox"


def parse_filename_metadata(filename: str) -> Dict[str, str]:
    """Extract episode code & clean project name from a filename like `ChronoVanguard_S01E02.mp4`."""
    stem = Path(filename).stem
    m = re.search(r"(S\d{1,2}E\d{1,2})", stem, re.IGNORECASE)
    ep_code = m.group(1).upper() if m else ""
    series_guess = stem[: m.start()].replace("_", " ").replace("-", " ").strip() if m else ""
    clean_name = stem.replace("_", " ").strip()
    return {
        "name": clean_name or "Untitled Episode",
        "episode_code": ep_code,
        "series_name": series_guess,
    }


def _load_sidecar(video_path: Path) -> Dict[str, Any]:
    for ext in (".json", ".yaml", ".yml"):
        sc = video_path.with_suffix(ext)
        if sc.is_file():
            try:
                raw = sc.read_text(encoding="utf-8")
                if ext == ".json":
                    data = json.loads(raw)
                elif yaml is not None:
                    data = yaml.safe_load(raw)
                else:
                    data = {}
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return {}


class WatchFolderService:
    def __init__(self, inbox_dir: Path = DEFAULT_INBOX_DIR, poll_interval_sec: float = 10.0) -> None:
        self.inbox_dir = inbox_dir
        self.processed_dir = inbox_dir / "_processed"
        self.poll_interval_sec = poll_interval_sec
        self.enabled: bool = False
        self._task: Optional[asyncio.Task] = None
        self._seen_sizes: Dict[str, int] = {}
        self.last_scan_at: Optional[str] = None
        self.ingested_history: List[Dict[str, Any]] = []

    def ensure_dirs(self) -> None:
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def status(self) -> Dict[str, Any]:
        self.ensure_dirs()
        pending = [
            p.name
            for p in sorted(self.inbox_dir.iterdir())
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        ]
        return {
            "enabled": self.enabled,
            "inbox_dir": str(self.inbox_dir),
            "processed_dir": str(self.processed_dir),
            "poll_interval_sec": self.poll_interval_sec,
            "pending_files": pending,
            "last_scan_at": self.last_scan_at,
            "recent_ingested": self.ingested_history[-10:],
        }

    def start(self) -> None:
        self.ensure_dirs()
        self.enabled = True
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop())

    def stop(self) -> None:
        self.enabled = False
        if self._task and not self._task.done():
            self._task.cancel()

    async def _loop(self) -> None:
        while self.enabled:
            try:
                await asyncio.to_thread(self.scan_once, False)
            except Exception:
                pass
            await asyncio.sleep(self.poll_interval_sec)

    def scan_once(self, immediate: bool = False) -> Dict[str, Any]:
        """
        Scan inbox folder once. When `immediate=False`, requires file size to match
        the previous poll so in-progress copies are never ingested prematurely.
        """
        self.ensure_dirs()
        self.last_scan_at = db.utc_now()
        ingested: List[Dict[str, Any]] = []
        waiting: List[str] = []

        for p in sorted(self.inbox_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
                continue
            size = p.stat().st_size
            if size <= 0:
                continue
            key = str(p)
            if not immediate:
                prev = self._seen_sizes.get(key)
                self._seen_sizes[key] = size
                if prev is None or prev != size:
                    waiting.append(p.name)
                    continue

            # File is stable -> register new project in Videepo DB & archive source into processed/
            meta = parse_filename_metadata(p.name)
            sidecar = _load_sidecar(p)
            proj_name = str(sidecar.get("name") or meta["name"])
            series_name = str(sidecar.get("series_name") or meta["series_name"])
            ep_code = str(sidecar.get("episode_code") or meta["episode_code"])
            dest_file = self.processed_dir / p.name
            if dest_file.exists():
                dest_file = self.processed_dir / f"{p.stem}_{db.new_id()[:6]}{p.suffix}"
            shutil.move(str(p), str(dest_file))
            self._seen_sizes.pop(key, None)

            pid = db.new_id("proj")
            now = db.utc_now()
            with db.db_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO projects (
                        id, name, source_video_path, series_name, episode_code,
                        default_image_model, default_video_model, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'flux2_dev', 'ltx23', ?, ?)
                    """,
                    (pid, proj_name, str(dest_file), series_name, ep_code, now, now),
                )

            rec = {
                "project_id": pid,
                "name": proj_name,
                "series_name": series_name,
                "episode_code": ep_code,
                "archived_path": str(dest_file),
                "ingested_at": now,
            }
            ingested.append(rec)
            self.ingested_history.append(rec)

        return {
            "scanned_at": self.last_scan_at,
            "ingested_count": len(ingested),
            "ingested": ingested,
            "waiting_stability": waiting,
        }


watch_service = WatchFolderService()
