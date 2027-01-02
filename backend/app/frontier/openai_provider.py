from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
from PIL import Image

from .image_errors import ImageEditError

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
EST_COST_OPENAI_IMAGE_USD = 0.08
EST_COST_OPENAI_DIRECTOR_USD = 0.03


def _normalize_base_url(base_url: Optional[str]) -> str:
    url = (base_url or DEFAULT_OPENAI_BASE_URL).strip().rstrip("/")
    return url or DEFAULT_OPENAI_BASE_URL


def _image_to_data_url(path: Path, max_dim: int = 1536) -> str:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_dim:
            scale = float(max_dim) / float(max(w, h))
            rgb = rgb.resize((max(64, int(round(w * scale))), max(64, int(round(h * scale)))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


async def test_openai_api_connection(
    api_key: str,
    base_url: Optional[str] = None,
    timeout_sec: float = 12.0,
) -> Dict[str, Any]:
    url = f"{_normalize_base_url(base_url)}/models"
    headers = {"Authorization": f"Bearer {api_key}"}
    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        resp = await client.get(url, headers=headers)
    if resp.status_code != 200:
        try:
            msg = (resp.json().get("error") or {}).get("message") or resp.text[:240]
        except Exception:
            msg = resp.text[:240]
        raise RuntimeError(f"OpenAI API HTTP {resp.status_code}: {msg}")
    data = resp.json()
    ids = [str(m.get("id") or "") for m in (data.get("data") or []) if m.get("id")]
    return {
        "ok": True,
        "model_count": len(ids),
        "sample_models": ids[:12],
    }


async def generate_openai_image(
    api_key: str,
    prompt: str,
    output_path: Path,
    source_image_path: Optional[Path] = None,
    extra_ref_paths: Optional[Sequence[Path]] = None,
    model_id: str = "gpt-image-1",
    base_url: Optional[str] = None,
    width: int = 1024,
    height: int = 1024,
    exact_resize: bool = False,
    timeout_sec: float = 180.0,
) -> Dict[str, Any]:
    """Generate or edit an image via OpenAI Images API (`/images/edits` when references exist, else `/images/generations`)."""
    burl = _normalize_base_url(base_url)
    headers = {"Authorization": f"Bearer {api_key}"}
    ratio = float(width) / float(max(1, height))
    size_str = "1536x1024" if ratio > 1.2 else ("1024x1536" if ratio < 0.83 else "1024x1024")
    eff_model = (model_id or "gpt-image-1").strip()
    if eff_model in ("auto", "frontier_openai_image"):
        eff_model = "gpt-image-1"

    ref_files: List[Path] = []
    if source_image_path and source_image_path.is_file():
        ref_files.append(source_image_path)
    for rp in extra_ref_paths or []:
        if rp and Path(rp).is_file():
            ref_files.append(Path(rp))

    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        if ref_files:
            multipart_files = []
            for idx, rf in enumerate(ref_files[:4]):
                with Image.open(rf) as im:
                    buf = io.BytesIO()
                    im.convert("RGBA").save(buf, format="PNG")
                    field_name = "image[]" if len(ref_files) > 1 else "image"
                    multipart_files.append((field_name, (f"ref_{idx}.png", buf.getvalue(), "image/png")))
            resp = await client.post(
                f"{burl}/images/edits",
                headers=headers,
                data={"model": eff_model, "prompt": prompt, "size": size_str},
                files=multipart_files,
            )
        else:
            resp = await client.post(
                f"{burl}/images/generations",
                headers={**headers, "Content-Type": "application/json"},
                json={"model": eff_model, "prompt": prompt, "size": size_str},
            )

    if resp.status_code != 200:
        raise ImageEditError.from_response(resp)

    items = (resp.json().get("data")) or []
    if not items or not items[0].get("b64_json"):
        raise ImageEditError.from_response(resp)

    img_bytes = base64.b64decode(items[0]["b64_json"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(img_bytes)) as out_im:
        rgb = out_im.convert("RGB")
        if exact_resize and width > 0 and height > 0 and rgb.size != (width, height):
            rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
        rgb.save(output_path, format="PNG")
        final_w, final_h = rgb.size

    return {
        "output_path": str(output_path),
        "model_used": eff_model,
        "width": final_w,
        "height": final_h,
        "notes": "",
        "est_cost_usd": EST_COST_OPENAI_IMAGE_USD,
    }


async def run_openai_vision_json(
    api_key: str,
    prompt: str,
    schema: Dict[str, Any],
    image_paths: Sequence[Path],
    model_id: str = "gpt-5",
    base_url: Optional[str] = None,
    timeout_sec: float = 180.0,
) -> Tuple[Dict[str, Any], str]:
    """Execute a structured JSON multimodal director/judge call over OpenAI Chat Completions API."""
    burl = _normalize_base_url(base_url)
    eff_model = (model_id or "gpt-5").strip()
    if eff_model == "auto":
        eff_model = "gpt-5"

    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    for img_p in image_paths:
        if img_p and Path(img_p).is_file():
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _image_to_data_url(Path(img_p)), "detail": "high"},
                }
            )

    body: Dict[str, Any] = {
        "model": eff_model,
        "messages": [{"role": "user", "content": content}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "videepo_director_response",
                "strict": True,
                "schema": schema,
            },
        },
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        resp = await client.post(f"{burl}/chat/completions", headers=headers, json=body)

    if resp.status_code != 200:
        try:
            msg = (resp.json().get("error") or {}).get("message") or resp.text[:300]
        except Exception:
            msg = resp.text[:300]
        raise RuntimeError(f"OpenAI Director ({eff_model}) HTTP {resp.status_code}: {msg}")

    choices = resp.json().get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenAI Director ({eff_model}) returned no choices")
    raw_txt = str(((choices[0].get("message") or {}).get("content")) or "").strip()
    return json.loads(raw_txt), eff_model
