from __future__ import annotations

import asyncio
import json
import shutil
import uuid
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional

import httpx
import websockets
from websockets.exceptions import ConnectionClosed, WebSocketException

from . import config


class ComfyInterruptedError(RuntimeError):
    """Raised when a ComfyUI execution is interrupted mid-render."""


class ComfyHandoffError(RuntimeError):
    """Raised on graceful worker SIGTERM when an in-flight ComfyUI render is handed off untouched."""


class ComfyClient:
    def __init__(
        self,
        base_url: str = config.DEFAULT_COMFY_URL,
        input_dir: Path = config.DEFAULT_COMFY_INPUT_DIR,
        output_dir: Path = config.DEFAULT_COMFY_OUTPUT_DIR,
    ):
        self.base_url = base_url.rstrip("/")
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.client_id = f"videepo_{uuid.uuid4().hex[:8]}"

    def is_remote(self) -> bool:
        """Return True when `base_url` uses HTTP staging/download rather than a local ComfyUI input directory."""
        from urllib.parse import urlparse

        host = (urlparse(self.base_url).hostname or "").strip().lower()
        return host not in ("127.0.0.1", "localhost", "::1") or not self.input_dir.exists()

    def is_local_or_lan(self) -> bool:
        """Return True for loopback or private/CGNAT LAN ComfyUI appliances (never public cloud endpoints)."""
        import ipaddress
        from urllib.parse import urlparse

        host = (urlparse(self.base_url).hostname or "").strip().lower()
        if host in ("127.0.0.1", "localhost", "::1"):
            return True
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            return False
        cgnat = ipaddress.ip_network("100.64.0.0/10")
        return bool(ip.is_loopback or ip.is_private or ip.is_link_local or (ip.version == 4 and ip in cgnat))

    def _ws_url(self) -> str:
        if self.base_url.startswith("https://"):
            return "wss://" + self.base_url[len("https://"):] + f"/ws?clientId={self.client_id}"
        return "ws://" + self.base_url[len("http://"):] + f"/ws?clientId={self.client_id}"

    _NODE_CACHE: Dict[str, set[str]] = {}
    _LORA_CACHE: Dict[str, tuple[float, List[str]]] = {}

    @staticmethod
    def _guess_upload_mime(src_path: Path) -> str:
        ext = src_path.suffix.lower()
        if ext == ".mp4":
            return "video/mp4"
        if ext == ".wav":
            return "audio/wav"
        if ext in (".jpg", ".jpeg"):
            return "image/jpeg"
        if ext == ".webp":
            return "image/webp"
        return "image/png"

    def get_available_loras(self, force: bool = False) -> List[str]:
        """
        Discover `.safetensors` LoRA relative paths installed on ComfyUI:
          - Queries HTTP `/object_info/LoraLoader` (works locally AND from remote K3s pods!)
          - Falls back to scanning local `DEFAULT_COMFY_LORAS_DIR` when mounted locally.
        """
        import time

        now = time.monotonic()
        cached = ComfyClient._LORA_CACHE.get(self.base_url)
        if not force and cached and (now - cached[0]) < 30.0:
            return list(cached[1])

        found: List[str] = []
        for cls_name in ("LoraLoader", "LoraLoaderModelOnly"):
            try:
                with httpx.Client(timeout=6.0) as client:
                    resp = client.get(f"{self.base_url}/object_info/{cls_name}")
                    if resp.status_code == 200:
                        data = resp.json() or {}
                        req = (((data.get(cls_name) or {}).get("input") or {}).get("required") or {})
                        raw_list = req.get("lora_name")
                        if isinstance(raw_list, list) and raw_list and isinstance(raw_list[0], list):
                            found = [str(x) for x in raw_list[0] if x]
                            break
            except Exception:
                pass

        if not found and config.DEFAULT_COMFY_LORAS_DIR.is_dir():
            root = config.DEFAULT_COMFY_LORAS_DIR
            found = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.safetensors") if p.is_file())

        if found:
            ComfyClient._LORA_CACHE[self.base_url] = (now, found)
        return found

    async def check_health(self) -> Dict[str, Any]:
        async with httpx.AsyncClient(timeout=4.0) as client:
            resp = await client.get(f"{self.base_url}/system_stats")
            resp.raise_for_status()
            return resp.json()

    async def get_available_nodes(self, force: bool = False) -> set[str]:
        """Discover installed ComfyUI node class names via /object_info (cached per base_url)."""
        if not force and self.base_url in ComfyClient._NODE_CACHE:
            return ComfyClient._NODE_CACHE[self.base_url]
        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.get(f"{self.base_url}/object_info")
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict) and data:
                        nodes = set(data.keys())
                        ComfyClient._NODE_CACHE[self.base_url] = nodes
                        return nodes
        except Exception:
            pass
        return ComfyClient._NODE_CACHE.get(self.base_url, set())

    async def free_vram(self) -> None:
        async with httpx.AsyncClient(timeout=30.0) as client:
            try:
                q_resp = await client.get(f"{self.base_url}/queue", timeout=5.0)
                if q_resp.status_code == 200:
                    qd = q_resp.json() or {}
                    if qd.get("queue_running") or qd.get("queue_pending"):
                        # Polite shared-GPU guard: never flush ComfyUI VRAM while another prompt is running/queued
                        return
            except Exception:
                pass
            resp = await client.post(
                f"{self.base_url}/free",
                json={"unload_models": True, "free_memory": True},
            )
            resp.raise_for_status()
        await asyncio.sleep(1.5)

    async def interrupt(self) -> None:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(f"{self.base_url}/interrupt")
        except Exception:
            pass

    async def delete_from_queue(self, prompt_id: str) -> None:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(f"{self.base_url}/queue", json={"delete": [prompt_id]})
        except Exception:
            pass

    def stage_input_file(self, src_path: Path, rel_name: str) -> str:
        real_src = config.resolve_storage_path(src_path) or Path(src_path)
        if not self.is_remote():
            dst = self.input_dir / rel_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(real_src, dst)
            return Path(rel_name).as_posix()
        rel_p = Path(rel_name)
        subfolder = rel_p.parent.as_posix() if str(rel_p.parent) not in ("", ".") else ""
        fname = rel_p.name
        mime = self._guess_upload_mime(real_src)
        with httpx.Client(timeout=120.0) as client:
            files = {"image": (fname, real_src.read_bytes(), mime)}
            data = {"overwrite": "true"}
            if subfolder:
                data["subfolder"] = subfolder
            resp = client.post(f"{self.base_url}/upload/image", files=files, data=data)
            resp.raise_for_status()
            info = resp.json()
            r_sub = (info.get("subfolder") or "").strip("/")
            r_name = info.get("name") or fname
            return f"{r_sub}/{r_name}" if r_sub else r_name

    async def stage_input_file_async(self, src_path: Path, rel_name: str) -> str:
        """
        Stage an input image/video/audio for ComfyUI:
          - Local loopback ComfyUI with shared filesystem: zero-overhead `shutil.copy2`
          - Remote ComfyUI (`RunPod` / LAN GPU from K3s): HTTP `POST /upload/image` multipart upload
        """
        real_src = config.resolve_storage_path(src_path) or Path(src_path)
        if not self.is_remote():
            return self.stage_input_file(real_src, rel_name)
        rel_p = Path(rel_name)
        subfolder = rel_p.parent.as_posix() if str(rel_p.parent) not in ("", ".") else ""
        fname = rel_p.name
        mime = self._guess_upload_mime(real_src)
        async with httpx.AsyncClient(timeout=120.0) as client:
            files = {"image": (fname, real_src.read_bytes(), mime)}
            data = {"overwrite": "true"}
            if subfolder:
                data["subfolder"] = subfolder
            resp = await client.post(f"{self.base_url}/upload/image", files=files, data=data)
            resp.raise_for_status()
            info = resp.json()
            r_sub = (info.get("subfolder") or "").strip("/")
            r_name = info.get("name") or fname
            return f"{r_sub}/{r_name}" if r_sub else r_name

    def resolve_output_file(self, saved_item: dict) -> Path:
        sub = saved_item.get("subfolder", "")
        fname = saved_item["filename"]
        return (self.output_dir / sub / fname) if sub else (self.output_dir / fname)

    async def fetch_output_file_async(self, saved_item: dict, dst_path: Path) -> Path:
        """
        Retrieve a generated image/video from ComfyUI:
          - Local shared filesystem: direct `shutil.copy2`
          - Remote ComfyUI (`RunPod` / unmounted container): HTTP `GET /view` download
        """
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.is_remote():
            local_src = self.resolve_output_file(saved_item)
            if local_src.is_file():
                tmp = dst_path.with_suffix(dst_path.suffix + ".tmp")
                shutil.copy2(local_src, tmp)
                tmp.replace(dst_path)
                return dst_path

        params = {
            "filename": saved_item["filename"],
            "subfolder": saved_item.get("subfolder", ""),
            "type": saved_item.get("type", "output"),
        }
        tmp = dst_path.with_suffix(dst_path.suffix + ".tmp")
        async with httpx.AsyncClient(timeout=240.0, follow_redirects=True) as client:
            resp = await client.get(f"{self.base_url}/view", params=params)
            resp.raise_for_status()
            tmp.write_bytes(resp.content)
        tmp.replace(dst_path)
        return dst_path

    async def inspect_prompt_state(self, prompt_id: str) -> tuple[str, Optional[dict]]:
        """
        Inspect ComfyUI /history/{prompt_id} and /queue without mutating execution:
          - ('completed', entry) when finished cleanly in history
          - ('error', {'error': ...}) when history records execution error/interruption
          - ('running', None) or ('queued', None) when still active in ComfyUI's queue
          - ('missing', None) when absent from both history and queue
        """
        entry = await self._fetch_history(prompt_id)
        if entry is not None:
            try:
                return "completed", self._validate_history_entry(entry)
            except ComfyInterruptedError as exc:
                return "interrupted", {"error": str(exc)}
            except Exception as exc:
                return "error", {"error": str(exc)}

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(f"{self.base_url}/queue")
                if resp.status_code == 200:
                    q = resp.json() or {}
                    for item in q.get("queue_running") or []:
                        if isinstance(item, list) and len(item) >= 2 and str(item[1]) == str(prompt_id):
                            return "running", None
                    for item in q.get("queue_pending") or []:
                        if isinstance(item, list) and len(item) >= 2 and str(item[1]) == str(prompt_id):
                            return "queued", None
        except Exception:
            return "unreachable", None

        # Re-check history once in case the job finished between the first history read and /queue read
        entry2 = await self._fetch_history(prompt_id)
        if entry2 is not None:
            try:
                return "completed", self._validate_history_entry(entry2)
            except ComfyInterruptedError as exc:
                return "interrupted", {"error": str(exc)}
            except Exception as exc:
                return "error", {"error": str(exc)}
        return "missing", None

    async def _wait_ws_for_prompt(
        self,
        ws: Any,
        prompt_id: str,
        prompt_graph: Optional[dict] = None,
        *,
        on_progress: Optional[Callable[[int, int, str], Coroutine[Any, Any, None]]] = None,
        cancel_event: Optional[asyncio.Event] = None,
        handoff_event: Optional[asyncio.Event] = None,
        timeout_sec: int = 3600,
    ) -> dict:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_sec
        last_history_check = loop.time()
        last_queue_check = loop.time()
        unreachable_since: Optional[float] = None

        while True:
            if handoff_event and handoff_event.is_set():
                raise ComfyHandoffError(f"Handing off active ComfyUI prompt {prompt_id}")

            if cancel_event and cancel_event.is_set():
                await self.interrupt()
                await self.delete_from_queue(prompt_id)
                raise ComfyInterruptedError("Render stopped by user")

            if loop.time() > deadline:
                await self.interrupt()
                raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {timeout_sec}s")

            try:
                raw_msg = await asyncio.wait_for(ws.recv(), timeout=1.0)
            except asyncio.TimeoutError:
                now = loop.time()
                if now - last_history_check >= 3.0:
                    last_history_check = now
                    entry = await self._fetch_history(prompt_id)
                    if entry is not None:
                        return self._validate_history_entry(entry)
                if now - last_queue_check >= 15.0:
                    last_queue_check = now
                    st, info = await self.inspect_prompt_state(prompt_id)
                    if st == "completed" and info is not None:
                        return info
                    if st == "interrupted":
                        raise ComfyInterruptedError((info or {}).get("error") or "ComfyUI execution interrupted")
                    if st == "error":
                        raise RuntimeError((info or {}).get("error") or "ComfyUI execution error")
                    if st == "missing":
                        raise RuntimeError(f"ComfyUI prompt {prompt_id} disappeared from queue and history")
                    if st == "unreachable":
                        if unreachable_since is None:
                            unreachable_since = now
                        elif now - unreachable_since >= 180.0:
                            raise RuntimeError(f"ComfyUI endpoint {self.base_url} remained unreachable for 180s")
                    else:
                        unreachable_since = None
                continue
            except ConnectionClosed:
                # ComfyUI occasionally drops idle WS connections during 35GB+ model reloads on Windows.
                # Verify real execution state before deciding whether to reconnect or fail.
                st, info = await self.inspect_prompt_state(prompt_id)
                if st == "completed" and info is not None:
                    return info
                if st == "interrupted":
                    raise ComfyInterruptedError((info or {}).get("error") or "ComfyUI execution interrupted")
                if st == "error":
                    raise RuntimeError((info or {}).get("error") or "ComfyUI execution error")
                if st == "missing":
                    raise RuntimeError(f"ComfyUI prompt {prompt_id} disappeared after WebSocket disconnect")
                await asyncio.sleep(2.0)
                return await self._reconnect_and_wait(
                    prompt_id,
                    prompt_graph,
                    on_progress=on_progress,
                    cancel_event=cancel_event,
                    handoff_event=handoff_event,
                    remaining_sec=max(5.0, deadline - loop.time()),
                )

            if isinstance(raw_msg, bytes):
                continue

            try:
                msg = json.loads(raw_msg)
            except Exception:
                continue

            mtype = msg.get("type")
            mdata = msg.get("data") or {}
            msg_pid = mdata.get("prompt_id")

            if mtype == "progress" and (msg_pid is None or msg_pid == prompt_id):
                val = int(mdata.get("value", 0))
                mx = int(mdata.get("max", 0))
                if on_progress:
                    await on_progress(val, mx, f"Step {val}/{mx}")

            elif mtype == "executing" and msg_pid == prompt_id:
                node_id = mdata.get("node")
                if node_id is None:
                    entry = await self._fetch_history(prompt_id)
                    if entry is not None:
                        return self._validate_history_entry(entry)
                else:
                    node_cls = (prompt_graph or {}).get(str(node_id), {}).get("class_type", f"Node {node_id}")
                    if on_progress:
                        await on_progress(0, 0, f"Running {node_cls}...")

            elif mtype == "execution_interrupted" and msg_pid == prompt_id:
                raise ComfyInterruptedError("ComfyUI execution interrupted")

            elif mtype == "execution_error" and msg_pid == prompt_id:
                err_msg = mdata.get("exception_message") or json.dumps(mdata)
                raise RuntimeError(f"ComfyUI execution error: {err_msg}")

    async def attach_and_wait(
        self,
        prompt_id: str,
        prompt_graph: Optional[dict] = None,
        *,
        on_progress: Optional[Callable[[int, int, str], Coroutine[Any, Any, None]]] = None,
        cancel_event: Optional[asyncio.Event] = None,
        handoff_event: Optional[asyncio.Event] = None,
        timeout_sec: int = 3600,
    ) -> dict:
        """
        Reattach to an already-submitted ComfyUI prompt_id (e.g., after a worker rolling update):
          - If ComfyUI already finished while the worker restarted, immediately returns the history entry.
          - If still running or queued, streams live WebSocket progress until completion or handoff.
        """
        state, entry = await self.inspect_prompt_state(prompt_id)
        if state == "completed" and entry is not None:
            return entry
        if state == "interrupted":
            raise ComfyInterruptedError((entry or {}).get("error") or "ComfyUI execution interrupted")
        if state == "error":
            raise RuntimeError((entry or {}).get("error") or "ComfyUI execution error")
        if state == "missing":
            raise RuntimeError(f"ComfyUI prompt {prompt_id} not found in queue or history")
        if state == "unreachable":
            raise RuntimeError(f"ComfyUI endpoint {self.base_url} unreachable during prompt reattach")

        ws_url = self._ws_url()
        async with websockets.connect(ws_url, max_size=16 * 1024 * 1024) as ws:
            return await self._wait_ws_for_prompt(
                ws,
                prompt_id,
                prompt_graph,
                on_progress=on_progress,
                cancel_event=cancel_event,
                handoff_event=handoff_event,
                timeout_sec=timeout_sec,
            )

    async def queue_and_wait(
        self,
        prompt_graph: dict,
        on_progress: Optional[Callable[[int, int, str], Coroutine[Any, Any, None]]] = None,
        on_prompt_id: Optional[Callable[[str], Coroutine[Any, Any, None]]] = None,
        cancel_event: Optional[asyncio.Event] = None,
        handoff_event: Optional[asyncio.Event] = None,
        timeout_sec: int = 3600,
    ) -> dict:
        """
        Submit a prompt graph to ComfyUI, listen on WebSocket /ws for live step progress
        and completion/interruption, and return the /history/{prompt_id} entry.
        """
        ws_url = self._ws_url()
        prompt_id: Optional[str] = None

        async with websockets.connect(ws_url, max_size=16 * 1024 * 1024) as ws:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"{self.base_url}/prompt",
                    json={"prompt": prompt_graph, "client_id": self.client_id},
                )
                if resp.status_code >= 400:
                    raise RuntimeError(f"ComfyUI rejected prompt ({resp.status_code}): {resp.text}")
                data = resp.json()
                prompt_id = data.get("prompt_id")
                if not prompt_id:
                    raise RuntimeError(f"ComfyUI returned no prompt_id: {data}")
                if on_prompt_id:
                    await on_prompt_id(prompt_id)

            return await self._wait_ws_for_prompt(
                ws,
                prompt_id,
                prompt_graph,
                on_progress=on_progress,
                cancel_event=cancel_event,
                handoff_event=handoff_event,
                timeout_sec=timeout_sec,
            )

    async def _reconnect_and_wait(
        self,
        prompt_id: str,
        prompt_graph: Optional[dict],
        *,
        on_progress: Optional[Callable[[int, int, str], Coroutine[Any, Any, None]]] = None,
        cancel_event: Optional[asyncio.Event] = None,
        handoff_event: Optional[asyncio.Event] = None,
        remaining_sec: float = 600.0,
    ) -> dict:
        """Reconnect to ComfyUI WebSocket after a transient disconnect without dropping the running prompt."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(5.0, remaining_sec)
        unreachable_since: Optional[float] = None
        while True:
            if handoff_event and handoff_event.is_set():
                raise ComfyHandoffError(f"Handing off active ComfyUI prompt {prompt_id}")
            if cancel_event and cancel_event.is_set():
                await self.interrupt()
                await self.delete_from_queue(prompt_id)
                raise ComfyInterruptedError("Render stopped by user")
            if loop.time() > deadline:
                raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out during WebSocket reconnect")
            st, info = await self.inspect_prompt_state(prompt_id)
            if st == "completed" and info is not None:
                return info
            if st == "interrupted":
                raise ComfyInterruptedError((info or {}).get("error") or "ComfyUI execution interrupted")
            if st == "error":
                raise RuntimeError((info or {}).get("error") or "ComfyUI execution error")
            if st == "missing":
                raise RuntimeError(f"ComfyUI prompt {prompt_id} not found in queue or history")
            if st == "unreachable":
                now = loop.time()
                if unreachable_since is None:
                    unreachable_since = now
                elif now - unreachable_since >= 180.0:
                    raise RuntimeError(f"ComfyUI endpoint {self.base_url} unreachable for 180s during reconnect")
                await asyncio.sleep(3.0)
                continue
            try:
                async with websockets.connect(self._ws_url(), max_size=16 * 1024 * 1024) as ws:
                    return await self._wait_ws_for_prompt(
                        ws,
                        prompt_id,
                        prompt_graph,
                        on_progress=on_progress,
                        cancel_event=cancel_event,
                        handoff_event=handoff_event,
                        timeout_sec=max(5, int(deadline - loop.time())),
                    )
            except (OSError, WebSocketException):
                await asyncio.sleep(3.0)

    async def _fetch_history(self, prompt_id: str) -> Optional[dict]:
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.get(f"{self.base_url}/history/{prompt_id}")
                if resp.status_code != 200:
                    return None
                hist = resp.json()
                return hist.get(prompt_id)
        except (httpx.TimeoutException, httpx.RequestError, ValueError):
            # Transient ReadTimeout / connection stall during heavy 35GB+ model reloads on ComfyUI;
            # never abort an active GPU render on a single polling hiccup.
            return None

    def _validate_history_entry(self, entry: dict) -> dict:
        status = entry.get("status") or {}
        if status.get("status_str") == "error":
            raise RuntimeError(f"ComfyUI execution error: {json.dumps(status)}")
        if status.get("status_str") == "interrupted":
            raise ComfyInterruptedError("ComfyUI execution interrupted")
        return entry
