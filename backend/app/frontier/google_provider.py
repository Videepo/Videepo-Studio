from __future__ import annotations

import base64
import io
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
from PIL import Image

from .image_errors import ImageEditError

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

# Preferred Nano Banana image-generation models (best-first fallback order)
PREFERRED_GEMINI_IMAGE_MODELS: Tuple[str, ...] = (
    "gemini-nano-banana-3",
    "gemini-3-pro-image-preview",
    "gemini-3-pro-image",
    "gemini-3.1-flash-image-preview",
    "gemini-3.1-flash-image",
    "gemini-nano-banana-2.1",
    "gemini-2.5-flash-image",
)

# Preferred Gemini Pro multimodal director/judge models
PREFERRED_GEMINI_DIRECTOR_MODELS: Tuple[str, ...] = (
    "gemini-3.1-pro-preview",
    "gemini-3-pro-preview",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
)

# Approximate per-call credit estimates for local AI Ultra monthly soft-cap tracking
EST_COST_GEMINI_IMAGE_USD = 0.04
EST_COST_GEMINI_DIRECTOR_USD = 0.02
GEMINI_OMNI_VIDEO_MODEL = "gemini-omni-1.2-flash"
EST_COST_GEMINI_OMNI_VIDEO_USD = 0.25


def detect_local_google_cli_or_adc() -> Dict[str, Any]:
    """Read-only check for optional local `gemini` CLI or Google Cloud ADC credentials."""
    cli_path = None
    for cand in ("gemini.cmd", "gemini.exe", "gemini") if os.name == "nt" else ("gemini",):
        found = shutil.which(cand)
        if found:
            cli_path = found
            break

    adc_candidates = []
    if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        adc_candidates.append(Path(os.environ["GOOGLE_APPLICATION_CREDENTIALS"]))
    if os.name == "nt" and os.environ.get("APPDATA"):
        adc_candidates.append(Path(os.environ["APPDATA"]) / "gcloud" / "application_default_credentials.json")
    adc_candidates.append(Path.home() / ".config" / "gcloud" / "application_default_credentials.json")
    adc_present = any(p.is_file() for p in adc_candidates)

    return {
        "cli_installed": bool(cli_path),
        "cli_path": cli_path,
        "adc_present": adc_present,
    }


def _closest_gemini_aspect_ratio(width: int, height: int) -> str:
    if width <= 0 or height <= 0:
        return "1:1"
    ratio = float(width) / float(height)
    targets = [
        ("1:1", 1.0),
        ("4:3", 4.0 / 3.0),
        ("3:4", 3.0 / 4.0),
        ("16:9", 16.0 / 9.0),
        ("9:16", 9.0 / 16.0),
    ]
    return min(targets, key=lambda item: abs(ratio - item[1]))[0]


def _encode_image_part(path: Path, max_dim: int = 1536) -> Dict[str, Any]:
    """Load an image, cap max dimension cleanly if huge, and return a Gemini `inlineData` part."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_dim:
            scale = float(max_dim) / float(max(w, h))
            rgb = rgb.resize((max(64, int(round(w * scale))), max(64, int(round(h * scale)))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "inlineData": {
            "mimeType": "image/png",
            "data": b64,
        }
    }


async def list_available_gemini_models(api_key: str, timeout_sec: float = 15.0) -> Dict[str, Any]:
    """
    Query `GET /v1beta/models` using `x-goog-api-key` header (never putting key in URLs)
    and classify available image-edit (Nano Banana) and multimodal director models.
    """
    headers = {"x-goog-api-key": api_key}
    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        resp = await client.get(f"{GEMINI_API_BASE}/models", headers=headers)
    if resp.status_code != 200:
        detail = ""
        try:
            detail = (resp.json().get("error") or {}).get("message") or resp.text[:240]
        except Exception:
            detail = resp.text[:240]
        raise RuntimeError(f"Gemini API HTTP {resp.status_code}: {detail}")

    payload = resp.json()
    raw_models = payload.get("models") or []
    all_ids: List[str] = []
    for m in raw_models:
        name = str(m.get("name") or "")
        if name.startswith("models/"):
            name = name[len("models/") :]
        methods = m.get("supportedGenerationMethods") or []
        if name and ("generateContent" in methods or not methods):
            all_ids.append(name)

    id_set = set(all_ids)
    image_models: List[str] = [m for m in PREFERRED_GEMINI_IMAGE_MODELS if m in id_set]
    for m in all_ids:
        low = m.lower()
        if ("image" in low or "nano-banana" in low or "banana" in low) and m not in image_models and "imagen" not in low:
            image_models.append(m)

    director_models: List[str] = [m for m in PREFERRED_GEMINI_DIRECTOR_MODELS if m in id_set]
    for m in all_ids:
        low = m.lower()
        if low.startswith("gemini-") and "image" not in low and "tts" not in low and "embedding" not in low:
            if m not in director_models:
                director_models.append(m)

    return {
        "all_models": all_ids,
        "image_models": image_models or list(PREFERRED_GEMINI_IMAGE_MODELS[:3]),
        "director_models": director_models or list(PREFERRED_GEMINI_DIRECTOR_MODELS[:3]),
        "recommended_image_model": (image_models[0] if image_models else PREFERRED_GEMINI_IMAGE_MODELS[0]),
        "recommended_director_model": (director_models[0] if director_models else PREFERRED_GEMINI_DIRECTOR_MODELS[0]),
    }


async def resolve_gemini_image_model(api_key: str, requested_model: str) -> str:
    req = (requested_model or "").strip()
    if req and req not in ("auto", "frontier_nano_banana", "nano_banana"):
        return req
    try:
        cat = await list_available_gemini_models(api_key, timeout_sec=10.0)
        return str(cat["recommended_image_model"])
    except Exception:
        return "gemini-2.5-flash-image"


async def resolve_gemini_director_model(api_key: str, requested_model: str) -> str:
    req = (requested_model or "").strip()
    if req and req != "auto":
        return req
    try:
        cat = await list_available_gemini_models(api_key, timeout_sec=10.0)
        return str(cat["recommended_director_model"])
    except Exception:
        return "gemini-3.8-flash"


async def generate_nano_banana_image(
    api_key: str,
    prompt: str,
    output_path: Path,
    source_image_path: Optional[Path] = None,
    extra_ref_paths: Optional[Sequence[Path]] = None,
    model_id: str = "auto",
    width: int = 1024,
    height: int = 1024,
    exact_resize: bool = False,
    timeout_sec: float = 180.0,
) -> Dict[str, Any]:
    """
    Generate or edit a single Hero Concept or Styled Keyframe via Gemini Nano Banana (`generateContent`
    with `responseModalities: ["TEXT", "IMAGE"]`).
    Supports `image 1` (source frame/crop) + optional `image 2..N` (Character Turnaround Sheets / Style Refs).
    Automatically falls back across discovered image models if a preview model slug is unavailable on the key.
    """
    primary_model = await resolve_gemini_image_model(api_key, model_id)
    candidates_to_try: List[str] = [primary_model]
    for fb in PREFERRED_GEMINI_IMAGE_MODELS:
        if fb not in candidates_to_try:
            candidates_to_try.append(fb)

    parts: List[Dict[str, Any]] = []
    if source_image_path and source_image_path.is_file():
        parts.append(_encode_image_part(source_image_path))
    for ref_p in extra_ref_paths or []:
        if ref_p and Path(ref_p).is_file():
            parts.append(_encode_image_part(Path(ref_p)))
    parts.append({"text": prompt})

    aspect_ratio = _closest_gemini_aspect_ratio(width, height)
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        for idx, cand_model in enumerate(candidates_to_try[:4]):
            body: Dict[str, Any] = {
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {
                    "responseModalities": ["TEXT", "IMAGE"],
                    "imageConfig": {
                        "aspectRatio": aspect_ratio,
                    },
                },
            }
            resp = await client.post(
                f"{GEMINI_API_BASE}/models/{cand_model}:generateContent",
                headers=headers,
                json=body,
            )
            if resp.status_code != 200:
                failure = ImageEditError.from_response(resp)
                if failure.kind != 'invalid_request':
                    raise failure
                if resp.status_code == 404 and idx < len(candidates_to_try[:4]) - 1:
                    continue  # unavailable model, not a generation retry
                if not (resp.status_code == 400 and idx == 0 and 'imageConfig' in resp.text
                        and 'unknown name' in resp.text.lower()):
                    raise failure
                # One compatibility correction for older schemas only.
                body["generationConfig"].pop("imageConfig", None)
                resp = await client.post(
                    f"{GEMINI_API_BASE}/models/{cand_model}:generateContent", headers=headers, json=body,
                )
                if resp.status_code != 200:
                    raise ImageEditError.from_response(resp)

            data = resp.json()
            cands = data.get("candidates") or []
            block_reason = (data.get("promptFeedback") or {}).get("blockReason")
            if block_reason or not cands:
                raise ImageEditError.from_response(resp, block_reason or '')
            finish = cands[0].get('finishReason') or ''
            if finish and finish != 'STOP':
                raise ImageEditError.from_response(resp, finish)

            resp_parts = ((cands[0].get("content") or {}).get("parts")) or []
            img_bytes: Optional[bytes] = None
            text_notes: List[str] = []
            for p in resp_parts:
                if p.get("text"):
                    text_notes.append(str(p["text"]).strip())
                inline = p.get("inlineData") or p.get("inline_data")
                if inline and inline.get("data") and img_bytes is None:
                    img_bytes = base64.b64decode(inline["data"])

            if not img_bytes:
                raise ImageEditError.from_response(resp, finish)

            output_path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(io.BytesIO(img_bytes)) as out_im:
                rgb = out_im.convert("RGB")
                if exact_resize and width > 0 and height > 0 and rgb.size != (width, height):
                    rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
                rgb.save(output_path, format="PNG")
                final_w, final_h = rgb.size

            return {
                "output_path": str(output_path),
                "model_used": cand_model,
                "width": final_w,
                "height": final_h,
                "notes": " ".join(text_notes).strip(),
                "est_cost_usd": EST_COST_GEMINI_IMAGE_USD,
            }

    raise ImageEditError('no_output')


async def run_gemini_vision_json(
    api_key: str,
    prompt: str,
    schema: Dict[str, Any],
    image_paths: Sequence[Path],
    model_id: str = "auto",
    video_path: Optional[Path] = None,
    timeout_sec: float = 180.0,
) -> Tuple[Dict[str, Any], str]:
    """
    Execute a structured JSON multimodal director/judge request via Gemini Pro (`responseMimeType: application/json`
    + `responseJsonSchema`). Supports attached filmstrips/reference images and optional inline MP4 (<16 MB).
    Returns `(parsed_json, resolved_model_id)`.
    """
    resolved_model = await resolve_gemini_director_model(api_key, model_id)
    parts: List[Dict[str, Any]] = []

    if video_path and video_path.is_file() and video_path.stat().st_size <= 16 * 1024 * 1024:
        b64_vid = base64.b64encode(video_path.read_bytes()).decode("ascii")
        parts.append({"inlineData": {"mimeType": "video/mp4", "data": b64_vid}})

    for img_p in image_paths:
        if img_p and Path(img_p).is_file():
            parts.append(_encode_image_part(Path(img_p)))

    schema_instruction = (
        f"{prompt}\n\n"
        "IMPORTANT: Return ONLY valid JSON strictly conforming to this JSON Schema:\n"
        f"{json.dumps(schema)}"
    )
    parts.append({"text": schema_instruction})

    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    body: Dict[str, Any] = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": schema,
            "temperature": 0.2,
        },
    }

    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        resp = await client.post(
            f"{GEMINI_API_BASE}/models/{resolved_model}:generateContent",
            headers=headers,
            json=body,
        )
        if resp.status_code == 400 and "responseJsonSchema" in resp.text:
            body["generationConfig"].pop("responseJsonSchema", None)
            resp = await client.post(
                f"{GEMINI_API_BASE}/models/{resolved_model}:generateContent",
                headers=headers,
                json=body,
            )

    if resp.status_code != 200:
        try:
            msg = (resp.json().get("error") or {}).get("message") or resp.text[:300]
        except Exception:
            msg = resp.text[:300]
        raise RuntimeError(f"Gemini Director ({resolved_model}) HTTP {resp.status_code}: {msg}")

    data = resp.json()
    cands = data.get("candidates") or []
    if not cands:
        raise RuntimeError(f"Gemini Director ({resolved_model}) returned no candidates")
    resp_parts = ((cands[0].get("content") or {}).get("parts")) or []
    raw_txt = "".join(str(p.get("text") or "") for p in resp_parts).strip()
    if raw_txt.startswith("```"):
        lines = raw_txt.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw_txt = "\n".join(lines).strip()
    return json.loads(raw_txt), resolved_model


def _sanitize_google_error(err: Any, api_key: str = "") -> str:
    """Redact API keys, tokens, and raw provider bodies from Google SDK errors."""
    import re

    msg = str(err or "")
    if api_key and len(api_key) >= 8:
        msg = msg.replace(api_key, "[REDACTED_KEY]")
    msg = re.sub(r"AIza[0-9A-Za-z_\-]{30,}", "[REDACTED_KEY]", msg)
    msg = re.sub(r"AQ\.[0-9A-Za-z_\-]{20,}", "[REDACTED_KEY]", msg)
    msg = re.sub(r"ya29\.[0-9A-Za-z_\-]+", "[REDACTED_TOKEN]", msg)
    msg = re.sub(r"([?&](?:key|api_key|apiKey|access_token|auth|signature)=)[^&\s\"'<>()]+", r"\1[REDACTED]", msg)
    msg = re.sub(r"\bbody\s*=.*\Z", "body=[REDACTED_BODY]", msg, flags=re.IGNORECASE | re.DOTALL)
    msg = re.sub(r"\s+", " ", msg).strip()
    return msg[:497] + "..." if len(msg) > 500 else msg


def _detect_mime_type(path: Path) -> str:
    ext = path.suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".webm": "video/webm",
    }.get(ext, "application/octet-stream")


def _normalize_file_uri(uri: str) -> str:
    import urllib.parse

    if not uri:
        return ""
    parsed = urllib.parse.urlparse(uri)
    clean = urllib.parse.urlunparse(parsed._replace(query=""))
    if clean.startswith("https://generativelanguage.googleapis.com/v1beta/files/"):
        return clean
    if clean.startswith("files/"):
        return f"https://generativelanguage.googleapis.com/v1beta/{clean}"
    return clean


def _upload_and_wait_active(client: Any, path: Path, api_key: str, max_wait_sec: float = 180.0) -> Tuple[str, str, Optional[str]]:
    """Upload a local asset via google-genai Files API and poll until ACTIVE."""
    import time
    from google.genai import types

    mime = _detect_mime_type(path)
    try:
        file_obj = client.files.upload(
            file=str(path),
            config=types.UploadFileConfig(display_name=path.name, mime_type=mime),
        )
    except Exception as exc:
        raise RuntimeError(f"Gemini Files upload failed for {path.name}: {_sanitize_google_error(exc, api_key)}")

    file_name = getattr(file_obj, "name", None)
    start = time.time()
    interval = 2.0
    while file_name and (time.time() - start) < max_wait_sec:
        state = getattr(file_obj, "state", None)
        state_str = state.name if hasattr(state, "name") else str(state or "")
        if state_str.upper() in ("ACTIVE", "FILESTATE.ACTIVE") or not state_str:
            break
        if state_str.upper() in ("FAILED", "FILESTATE.FAILED"):
            raise RuntimeError(f"Gemini Files processing failed for {path.name}")
        time.sleep(interval)
        interval = min(interval * 1.25, 10.0)
        try:
            file_obj = client.files.get(name=file_name)
        except Exception as exc:
            raise RuntimeError(f"Gemini Files status check failed: {_sanitize_google_error(exc, api_key)}")

    uri = _normalize_file_uri(str(getattr(file_obj, "uri", "") or ""))
    ret_mime = str(getattr(file_obj, "mime_type", None) or mime)
    if not uri:
        raise RuntimeError(f"Gemini Files upload returned no URI for {path.name}")
    return uri, ret_mime, file_name


def _generate_gemini_omni_video_sync(
    *,
    api_key: str,
    prompt: str,
    output_path: Path,
    first_frame_path: Path,
    last_frame_path: Optional[Path] = None,
    ref_image_paths: Sequence[Path] = (),
    source_video_path: Optional[Path] = None,
    duration_sec: float = 4.0,
    width: int = 1280,
    height: int = 720,
    omni_mode: str = "first_frame",
    model_id: str = GEMINI_OMNI_VIDEO_MODEL,
    timeout_sec: float = 600.0,
) -> Dict[str, Any]:
    """
    Generate or restyle a video clip using Gemini Omni 1.2 Flash (`gemini-omni-1.2-flash`)
    via the official `google-genai` Interactions API (`client.interactions.create`).
    """
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "google-genai SDK (>=2.30.1) is not installed in this runtime. Rebuild the Videepo image."
        ) from exc

    timeout_ms = max(60_000, int(timeout_sec * 1000))
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))

    # Clamp duration to 3..10s (supported for both first-frame and first+last-frame transitions)
    dur_int = max(3, min(10, int(round(float(duration_sec or 4.0)))))
    aspect_ratio = "9:16" if height > width else "16:9"
    resolution = "1080p" if max(width, height) >= 1600 else "720p"

    uploaded_names: List[str] = []
    temp_stripped_vid: Optional[Path] = None

    try:
        use_video_edit = (
            str(omni_mode or "").strip().lower() == "video_edit"
            and source_video_path is not None
            and Path(source_video_path).is_file()
        )

        # Upload first frame
        f1_uri, f1_mime, f1_name = _upload_and_wait_active(client, Path(first_frame_path), api_key)
        if f1_name:
            uploaded_names.append(f1_name)

        # Optional last frame (end anchor)
        f2_uri = None
        f2_mime = None
        if last_frame_path and Path(last_frame_path).is_file():
            if Path(last_frame_path).resolve() == Path(first_frame_path).resolve():
                f2_uri, f2_mime = f1_uri, f1_mime
            else:
                f2_uri, f2_mime, f2_name = _upload_and_wait_active(client, Path(last_frame_path), api_key)
                if f2_name:
                    uploaded_names.append(f2_name)

        # Optional character turnaround sheets (up to 3)
        ref_parts: List[Dict[str, Any]] = []
        seen_paths = {Path(first_frame_path).resolve()}
        if last_frame_path and Path(last_frame_path).is_file():
            seen_paths.add(Path(last_frame_path).resolve())
        for rp in list(ref_image_paths)[:3]:
            p = Path(rp)
            if not p.is_file() or p.resolve() in seen_paths:
                continue
            seen_paths.add(p.resolve())
            r_uri, r_mime, r_name = _upload_and_wait_active(client, p, api_key)
            if r_name:
                uploaded_names.append(r_name)
            ref_parts.append({"type": "image", "uri": r_uri, "mime_type": r_mime})

        def _build_inputs(include_source_video: bool) -> List[Dict[str, Any]]:
            nonlocal temp_stripped_vid
            parts: List[Dict[str, Any]] = [{"type": "image", "uri": f1_uri, "mime_type": f1_mime}]
            if f2_uri and f2_mime:
                parts.append({"type": "image", "uri": f2_uri, "mime_type": f2_mime})
            parts.extend(ref_parts)

            if include_source_video and source_video_path and Path(source_video_path).is_file():
                import subprocess
                import uuid

                # Strip audio before upload so Omni focuses purely on visual motion
                temp_stripped_vid = output_path.parent / f"omni_strip_{uuid.uuid4().hex[:8]}.mp4"
                proc = subprocess.run(
                    ["ffmpeg", "-y", "-i", str(source_video_path), "-c:v", "copy", "-an", str(temp_stripped_vid)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                vid_upload_src = temp_stripped_vid if (proc.returncode == 0 and temp_stripped_vid.is_file()) else Path(source_video_path)
                v_uri, v_mime, v_name = _upload_and_wait_active(client, vid_upload_src, api_key)
                if v_name:
                    uploaded_names.append(v_name)
                parts.append({"type": "video", "uri": v_uri, "mime_type": v_mime})

            clean_prompt = (prompt or "").strip()
            low = clean_prompt.lower()
            if f2_uri:
                if "starting frame" not in low and "first frame" not in low:
                    sep = "" if (not clean_prompt or clean_prompt[-1] in ".!?") else "."
                    clean_prompt = f"{clean_prompt}{sep} Use the first image as the starting frame and the second image as the final frame.".strip()
            else:
                if "starting frame" not in low and "first frame" not in low:
                    sep = "" if (not clean_prompt or clean_prompt[-1] in ".!?") else "."
                    first_ref = "the first image" if ref_parts else "this image"
                    clean_prompt = f"{clean_prompt}{sep} Use {first_ref} as the starting frame.".strip()
            parts.append({"type": "text", "text": clean_prompt})
            return parts

        video_config: Dict[str, Any] = {
            "type": "video",
            "delivery": "uri",
            "aspect_ratio": aspect_ratio,
            "duration": f"{dur_int}s",
            "resolution": resolution,
        }

        fallback_used = False
        input_parts = _build_inputs(include_source_video=use_video_edit)
        try:
            interaction = client.interactions.create(
                model=model_id,
                input=input_parts,
                response_format=video_config,
            )
        except Exception as exc:
            raise RuntimeError(f"Gemini Omni 1.2 Flash error: {_sanitize_google_error(exc, api_key)}")

        output_video = getattr(interaction, "output_video", None)
        # Graceful fallback if video-upload editing is regionally restricted
        if (not output_video or not getattr(output_video, "uri", None)) and use_video_edit:
            fallback_used = True
            input_parts = _build_inputs(include_source_video=False)
            try:
                interaction = client.interactions.create(
                    model=model_id,
                    input=input_parts,
                    response_format=video_config,
                )
            except Exception as exc:
                raise RuntimeError(f"Gemini Omni 1.2 Flash fallback error: {_sanitize_google_error(exc, api_key)}")
            output_video = getattr(interaction, "output_video", None)

        if not output_video or not getattr(output_video, "uri", None):
            raise RuntimeError(
                "Gemini Omni 1.2 Flash returned no video output. "
                "Check API quota/billing or try first-frame mode."
            )

        download_target = getattr(output_video, "uri", output_video)
        try:
            video_bytes = client.files.download(file=download_target)
        except Exception as exc:
            raise RuntimeError(f"Gemini Omni video download failed: {_sanitize_google_error(exc, api_key)}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(video_bytes)

        return {
            "model_used": model_id,
            "est_cost_usd": EST_COST_GEMINI_OMNI_VIDEO_USD,
            "interaction_id": getattr(interaction, "id", None),
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
            "duration": f"{dur_int}s",
            "fallback_first_frame": fallback_used,
        }
    finally:
        if temp_stripped_vid and temp_stripped_vid.exists():
            try:
                temp_stripped_vid.unlink(missing_ok=True)
            except Exception:
                pass
        for fname in uploaded_names:
            try:
                client.files.delete(name=fname)
            except Exception:
                pass


async def generate_gemini_omni_video(
    *,
    api_key: str,
    prompt: str,
    output_path: Path,
    first_frame_path: Path,
    last_frame_path: Optional[Path] = None,
    ref_image_paths: Sequence[Path] = (),
    source_video_path: Optional[Path] = None,
    duration_sec: float = 4.0,
    width: int = 1280,
    height: int = 720,
    omni_mode: str = "first_frame",
    model_id: str = GEMINI_OMNI_VIDEO_MODEL,
    timeout_sec: float = 600.0,
) -> Dict[str, Any]:
    import asyncio

    return await asyncio.to_thread(
        _generate_gemini_omni_video_sync,
        api_key=api_key,
        prompt=prompt,
        output_path=output_path,
        first_frame_path=first_frame_path,
        last_frame_path=last_frame_path,
        ref_image_paths=ref_image_paths,
        source_video_path=source_video_path,
        duration_sec=duration_sec,
        width=width,
        height=height,
        omni_mode=omni_mode,
        model_id=model_id,
        timeout_sec=timeout_sec,
    )
