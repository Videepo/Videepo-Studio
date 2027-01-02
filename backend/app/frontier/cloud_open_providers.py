from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import httpx
from PIL import Image

# Default open-weights model endpoints across the Top-3 serverless cloud platforms
DEFAULT_CLOUD_MODELS: Dict[str, Dict[str, str]] = {
    "fal": {
        "image_model": "fal-ai/flux-pro/kontext",
        "video_model": "fal-ai/wan-vace-14b",
        "est_image_usd": "0.04",
        "est_video_usd": "0.20",
    },
    "replicate": {
        "image_model": "black-forest-labs/flux-kontext-pro",
        "video_model": "wan-video/wan-2.2-i2v-fast",
        "est_image_usd": "0.04",
        "est_video_usd": "0.18",
    },
    "wavespeed": {
        "image_model": "wavespeed-ai/flux-kontext-dev",
        "video_model": "wavespeed-ai/wan-2.2/i2v-720p",
        "est_image_usd": "0.015",
        "est_video_usd": "0.08",
    },
}


def _file_to_data_uri(path: Path) -> str:
    ext = path.suffix.lower()
    mime = (
        "video/mp4"
        if ext == ".mp4"
        else ("image/jpeg" if ext in (".jpg", ".jpeg") else "image/png")
    )
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


async def _download_to_path(
    url: str,
    output_path: Path,
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    exact_resize_image: bool = False,
    timeout_sec: float = 180.0,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".dl.tmp")
    async with httpx.AsyncClient(timeout=timeout_sec, follow_redirects=True) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        tmp.write_bytes(resp.content)

    if exact_resize_image and width and height and output_path.suffix.lower() in (".png", ".jpg", ".jpeg"):
        with Image.open(tmp) as im:
            rgb = im.convert("RGB").resize((int(width), int(height)), Image.Resampling.LANCZOS)
            rgb.save(output_path, format="PNG")
        tmp.unlink(missing_ok=True)
    else:
        tmp.replace(output_path)
    return output_path


async def test_cloud_open_connection(provider: str, api_key: str) -> Dict[str, Any]:
    """Validate API key connectivity against fal.ai, Replicate, or WaveSpeedAI."""
    prov = (provider or "").strip().lower()
    key = (api_key or "").strip()
    if not key:
        raise RuntimeError(f"No {prov} API key provided or saved in vault.")

    async with httpx.AsyncClient(timeout=15.0) as client:
        if prov == "fal":
            # Probe fal queue endpoint auth with a harmless status check (401/403 if bad key, 404/400/200 if valid key format & auth accepted)
            resp = await client.get(
                "https://api.fal.ai/v1/models",
                params={"limit": 3},
                headers={"Authorization": f"Key {key}"},
            )
            if resp.status_code in (401, 403):
                raise RuntimeError(f"fal.ai rejected API key (HTTP {resp.status_code}).")
            return {
                "ok": True,
                "provider": "fal",
                "transport": "api_key",
                "message": f"Connected to fal.ai Serverless Open-Model API (default image: {DEFAULT_CLOUD_MODELS['fal']['image_model']}, video: {DEFAULT_CLOUD_MODELS['fal']['video_model']})",
            }

        if prov == "replicate":
            resp = await client.get(
                "https://api.replicate.com/v1/account",
                headers={"Authorization": f"Bearer {key}"},
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"Replicate authentication failed (HTTP {resp.status_code}): {resp.text[:180]}")
            acct = resp.json()
            uname = acct.get("username") or "verified"
            return {
                "ok": True,
                "provider": "replicate",
                "transport": "api_key",
                "message": f"Connected to Replicate API (account: {uname})",
            }

        if prov == "wavespeed":
            resp = await client.get(
                "https://api.wavespeed.ai/api/v3/balance",
                headers={"Authorization": f"Bearer {key}"},
            )
            if resp.status_code in (401, 403):
                raise RuntimeError(f"WaveSpeedAI rejected API key (HTTP {resp.status_code}).")
            bal_txt = ""
            if resp.status_code == 200:
                data = (resp.json() or {}).get("data") or {}
                if "balance" in data:
                    bal_txt = f" · balance=${data['balance']}"
            return {
                "ok": True,
                "provider": "wavespeed",
                "transport": "api_key",
                "message": f"Connected to WaveSpeedAI Open-Video API{bal_txt}",
            }

    raise ValueError(f"Unsupported cloud open-model provider: {provider}")


async def generate_cloud_open_image(
    *,
    provider: str,
    api_key: str,
    prompt: str,
    output_path: Path,
    source_image_path: Optional[Path] = None,
    extra_ref_paths: Optional[Sequence[Path]] = None,
    model_id: Optional[str] = None,
    width: int = 1024,
    height: int = 1024,
    exact_resize: bool = False,
    timeout_sec: float = 240.0,
) -> Dict[str, Any]:
    """Execute an open-weights Image Edit / Keyframe job on `fal.ai`, `Replicate`, or `WaveSpeedAI`."""
    prov = provider.strip().lower()
    defaults = DEFAULT_CLOUD_MODELS[prov]
    eff_model = (model_id or "").strip() or defaults["image_model"]
    est_usd = float(defaults["est_image_usd"])

    img_uri = _file_to_data_uri(source_image_path) if (source_image_path and source_image_path.is_file()) else None
    extra_uris = [_file_to_data_uri(p) for p in (extra_ref_paths or []) if p and p.is_file()]

    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        if prov == "fal":
            payload: Dict[str, Any] = {"prompt": prompt}
            if img_uri:
                if extra_uris:
                    payload["image_urls"] = [img_uri, *extra_uris[:2]]
                payload["image_url"] = img_uri
            resp = await client.post(
                f"https://fal.run/{eff_model.lstrip('/')}",
                headers={"Authorization": f"Key {api_key}", "Content-Type": "application/json"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            imgs = data.get("images") or ([data["image"]] if data.get("image") else [])
            out_url = imgs[0].get("url") if imgs and isinstance(imgs[0], dict) else None
            if not out_url:
                raise RuntimeError(f"fal.ai returned no image URL: {str(data)[:240]}")

        elif prov == "replicate":
            inp: Dict[str, Any] = {"prompt": prompt}
            if img_uri:
                inp["input_image"] = img_uri
                inp["image"] = img_uri
            resp = await client.post(
                f"https://api.replicate.com/v1/models/{eff_model.strip('/')}/predictions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Prefer": "wait=60",
                    "Content-Type": "application/json",
                },
                json={"input": inp},
            )
            resp.raise_for_status()
            pred = resp.json()
            while pred.get("status") in ("starting", "processing"):
                await asyncio.sleep(2.0)
                poll_url = (pred.get("urls") or {}).get("get")
                if not poll_url:
                    break
                pr = await client.get(poll_url, headers={"Authorization": f"Bearer {api_key}"})
                pr.raise_for_status()
                pred = pr.json()
            if pred.get("status") != "succeeded":
                raise RuntimeError(f"Replicate image prediction failed ({pred.get('status')}): {pred.get('error')}")
            out_field = pred.get("output")
            out_url = out_field[0] if isinstance(out_field, list) and out_field else (out_field if isinstance(out_field, str) else None)
            if not out_url:
                raise RuntimeError("Replicate returned empty image output.")

        elif prov == "wavespeed":
            inp_ws: Dict[str, Any] = {"prompt": prompt}
            if img_uri:
                inp_ws["image"] = img_uri
                if extra_uris:
                    inp_ws["images"] = [img_uri, *extra_uris[:2]]
            resp = await client.post(
                f"https://api.wavespeed.ai/api/v3/{eff_model.strip('/')}",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=inp_ws,
            )
            resp.raise_for_status()
            envelope = (resp.json() or {}).get("data") or resp.json()
            while envelope.get("status") in ("created", "processing", "pending"):
                await asyncio.sleep(1.8)
                poll_url = (envelope.get("urls") or {}).get("get")
                if not poll_url:
                    break
                pr = await client.get(poll_url, headers={"Authorization": f"Bearer {api_key}"})
                pr.raise_for_status()
                envelope = (pr.json() or {}).get("data") or pr.json()
            outputs = envelope.get("outputs") or []
            out_url = outputs[0] if outputs else None
            if not out_url:
                raise RuntimeError(f"WaveSpeedAI image job failed ({envelope.get('status')}): {envelope.get('error')}")
        else:
            raise ValueError(f"Unsupported cloud provider: {provider}")

    await _download_to_path(
        out_url,
        output_path,
        width=width,
        height=height,
        exact_resize_image=exact_resize,
        timeout_sec=timeout_sec,
    )
    return {
        "provider": prov,
        "model_used": eff_model,
        "output_path": str(output_path),
        "width": width,
        "height": height,
        "est_cost_usd": est_usd,
    }


async def generate_cloud_open_video(
    *,
    provider: str,
    api_key: str,
    prompt: str,
    output_path: Path,
    keyframe_image_path: Path,
    source_video_path: Optional[Path] = None,
    model_id: Optional[str] = None,
    num_frames: int = 49,
    fps: float = 16.0,
    timeout_sec: float = 600.0,
) -> Dict[str, Any]:
    """Execute an open-weights Video V2V / I2V job (`Wan 2.2 VACE` / `LTX`) on `fal.ai`, `Replicate`, or `WaveSpeedAI`."""
    prov = provider.strip().lower()
    defaults = DEFAULT_CLOUD_MODELS[prov]
    eff_model = (model_id or "").strip() or defaults["video_model"]
    est_usd = float(defaults["est_video_usd"])

    kf_uri = _file_to_data_uri(keyframe_image_path)
    vid_uri = _file_to_data_uri(source_video_path) if (source_video_path and source_video_path.is_file()) else None

    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        if prov == "fal":
            payload: Dict[str, Any] = {
                "prompt": prompt,
                "image_url": kf_uri,
                "first_frame_image_url": kf_uri,
                "num_frames": int(num_frames),
                "fps": int(round(fps)),
            }
            if vid_uri:
                payload["video_url"] = vid_uri
            resp = await client.post(
                f"https://fal.run/{eff_model.lstrip('/')}",
                headers={"Authorization": f"Key {api_key}", "Content-Type": "application/json"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            vobj = data.get("video") or {}
            out_url = vobj.get("url") if isinstance(vobj, dict) else (data.get("video_url") or None)
            if not out_url:
                raise RuntimeError(f"fal.ai returned no video URL: {str(data)[:240]}")

        elif prov == "replicate":
            inp: Dict[str, Any] = {
                "prompt": prompt,
                "image": kf_uri,
                "num_frames": int(num_frames),
                "frames_per_second": int(round(fps)),
            }
            if vid_uri:
                inp["video"] = vid_uri
            resp = await client.post(
                f"https://api.replicate.com/v1/models/{eff_model.strip('/')}/predictions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Prefer": "wait=60",
                    "Content-Type": "application/json",
                },
                json={"input": inp},
            )
            resp.raise_for_status()
            pred = resp.json()
            while pred.get("status") in ("starting", "processing"):
                await asyncio.sleep(3.0)
                poll_url = (pred.get("urls") or {}).get("get")
                if not poll_url:
                    break
                pr = await client.get(poll_url, headers={"Authorization": f"Bearer {api_key}"})
                pr.raise_for_status()
                pred = pr.json()
            if pred.get("status") != "succeeded":
                raise RuntimeError(f"Replicate video prediction failed ({pred.get('status')}): {pred.get('error')}")
            out_field = pred.get("output")
            out_url = out_field[0] if isinstance(out_field, list) and out_field else (out_field if isinstance(out_field, str) else None)
            if not out_url:
                raise RuntimeError("Replicate returned empty video output.")

        elif prov == "wavespeed":
            inp_ws: Dict[str, Any] = {
                "prompt": prompt,
                "image": kf_uri,
            }
            if vid_uri:
                inp_ws["video"] = vid_uri
            resp = await client.post(
                f"https://api.wavespeed.ai/api/v3/{eff_model.strip('/')}",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=inp_ws,
            )
            resp.raise_for_status()
            envelope = (resp.json() or {}).get("data") or resp.json()
            while envelope.get("status") in ("created", "processing", "pending"):
                await asyncio.sleep(2.5)
                poll_url = (envelope.get("urls") or {}).get("get")
                if not poll_url:
                    break
                pr = await client.get(poll_url, headers={"Authorization": f"Bearer {api_key}"})
                pr.raise_for_status()
                envelope = (pr.json() or {}).get("data") or pr.json()
            outputs = envelope.get("outputs") or []
            out_url = outputs[0] if outputs else None
            if not out_url:
                raise RuntimeError(f"WaveSpeedAI video job failed ({envelope.get('status')}): {envelope.get('error')}")
        else:
            raise ValueError(f"Unsupported cloud provider: {provider}")

    await _download_to_path(out_url, output_path, timeout_sec=timeout_sec)
    return {
        "provider": prov,
        "model_used": eff_model,
        "output_path": str(output_path),
        "est_cost_usd": est_usd,
    }
