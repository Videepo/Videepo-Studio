from __future__ import annotations

import asyncio
import copy
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .. import astra_client, config, db
from . import cloud_open_providers, google_provider, openai_provider, vault

SETTINGS_KEY_FRONTIER = "frontier_config"


class FrontierNotConfiguredError(RuntimeError):
    """Raised when a Frontier capability is invoked while disabled or unauthenticated."""


class FrontierBudgetExceededError(RuntimeError):
    """Raised when an API-billed Frontier call would exceed the configured monthly soft cap or automation guardrail."""


DEFAULT_FRONTIER_SETTINGS: Dict[str, Any] = {
    "strict_local_only": False,
    "google": {
        "mode": "auto",  # "disabled" | "auto" | "api_key"
        "image_model": "auto",
        "director_model": "gemini-3.8-flash",
    },
    "openai": {
        "mode": "codex_cli",  # "disabled" | "codex_cli" | "api_key"
        "cli_model": astra_client.ASTRA_MODEL_ID,
        "api_model": "gpt-5",
        "image_model": "gpt-image-1",
        "base_url": openai_provider.DEFAULT_OPENAI_BASE_URL,
    },
    "cloud_open": {
        "fal": {
            "enabled": True,
            "image_model": cloud_open_providers.DEFAULT_CLOUD_MODELS["fal"]["image_model"],
            "video_model": cloud_open_providers.DEFAULT_CLOUD_MODELS["fal"]["video_model"],
        },
        "replicate": {
            "enabled": True,
            "image_model": cloud_open_providers.DEFAULT_CLOUD_MODELS["replicate"]["image_model"],
            "video_model": cloud_open_providers.DEFAULT_CLOUD_MODELS["replicate"]["video_model"],
        },
        "wavespeed": {
            "enabled": True,
            "image_model": cloud_open_providers.DEFAULT_CLOUD_MODELS["wavespeed"]["image_model"],
            "video_model": cloud_open_providers.DEFAULT_CLOUD_MODELS["wavespeed"]["video_model"],
        },
    },
    "hardware": {
        "tier_override": "auto",  # "auto" | "tier_s" | "tier_a" | "tier_b" | "tier_c"
        "wave_batching": "auto",  # "auto" | "on" | "off"
        "remote_comfy_url": "",
    },
    "routing": {
        "image_edit": "auto",  # "auto" | "google" | "fal" | "replicate" | "wavespeed" | "openai_api" | "disabled"
        "vision_director": "auto_prefer_sub",  # "auto_prefer_sub" | "openai_codex" | "google" | "openai_api" | "disabled"
        "code_vfx": "auto_prefer_sub",  # "auto_prefer_sub" | "openai_codex" | "google" | "disabled"
        "image_slot": "local_comfy",  # "local_comfy" | "google" | "fal" | "replicate" | "wavespeed" | "openai_api" | "remote_comfy"
        "video_slot": "local_comfy",  # "local_comfy" | "local_cpu_flow" | "fal" | "wavespeed" | "replicate" | "remote_comfy"
    },
    "guardrails": {
        "allow_api_in_automation": False,
        "monthly_soft_cap_usd": 40.0,
        "enforce_hard_stop_at_cap": True,
    },
}


def _deep_merge(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (patch or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        elif v is not None:
            out[k] = v
    return out


def get_frontier_settings() -> Dict[str, Any]:
    """Load persisted non-secret Frontier settings merged with defaults and masked secret metadata."""
    stored: Dict[str, Any] = {}
    try:
        with db.db_conn() as conn:
            row = conn.execute("SELECT value_json FROM app_settings WHERE key = ?", (SETTINGS_KEY_FRONTIER,)).fetchone()
            if row and row["value_json"]:
                stored = json.loads(row["value_json"])
    except Exception:
        stored = {}

    merged = _deep_merge(DEFAULT_FRONTIER_SETTINGS, stored)
    if config.VIDEEPO_OFFLINE:
        merged["strict_local_only"] = True

    gem_status = vault.get_secret_status("gemini_api_key")
    oai_status = vault.get_secret_status("openai_api_key")
    fal_status = vault.get_secret_status("fal_api_key")
    rep_status = vault.get_secret_status("replicate_api_key")
    ws_status = vault.get_secret_status("wavespeed_api_key")

    # Auto-resolve google mode ("auto" -> "api_key" when a Gemini key exists, else "disabled")
    g_mode = merged["google"].get("mode") or "auto"
    if g_mode == "auto":
        effective_g_mode = "api_key" if gem_status["configured"] else "disabled"
    else:
        effective_g_mode = g_mode

    merged["secrets"] = {
        "gemini_api_key": gem_status,
        "openai_api_key": oai_status,
        "fal_api_key": fal_status,
        "replicate_api_key": rep_status,
        "wavespeed_api_key": ws_status,
    }
    merged["google"]["effective_mode"] = effective_g_mode
    return merged


def update_frontier_settings(patch: Dict[str, Any]) -> Dict[str, Any]:
    """
    Persist non-secret Frontier settings to `app_settings` and save/clear any provided API keys
    in the DPAPI-encrypted local secret vault. Never stores secrets in SQLite.
    """
    patch_copy = copy.deepcopy(patch or {})
    secrets_patch = patch_copy.pop("secrets", None) or {}

    if "gemini_api_key" in secrets_patch and secrets_patch["gemini_api_key"] is not None:
        raw_gem = str(secrets_patch["gemini_api_key"])
        vault.set_secret("gemini_api_key", raw_gem)
        # Convenient UX: if user pastes a Gemini API key while mode was 'disabled' or 'auto' (and didn't explicitly disable), enable api_key mode
        g_blk = patch_copy.setdefault("google", {})
        if raw_gem.strip() and g_blk.get("mode") in (None, "auto"):
            g_blk["mode"] = "api_key"
        elif not raw_gem.strip() and g_blk.get("mode") is None:
            g_blk["mode"] = "auto"

    if "openai_api_key" in secrets_patch and secrets_patch["openai_api_key"] is not None:
        raw_oai = str(secrets_patch["openai_api_key"])
        vault.set_secret("openai_api_key", raw_oai)

    for cloud_sec in ("fal_api_key", "replicate_api_key", "wavespeed_api_key"):
        if cloud_sec in secrets_patch and secrets_patch[cloud_sec] is not None:
            vault.set_secret(cloud_sec, str(secrets_patch[cloud_sec]))

    # Read current SQLite settings (without runtime computed fields)
    current_raw: Dict[str, Any] = {}
    with db.db_conn() as conn:
        row = conn.execute("SELECT value_json FROM app_settings WHERE key = ?", (SETTINGS_KEY_FRONTIER,)).fetchone()
        if row and row["value_json"]:
            try:
                current_raw = json.loads(row["value_json"])
            except Exception:
                current_raw = {}
        next_cfg = _deep_merge(_deep_merge(DEFAULT_FRONTIER_SETTINGS, current_raw), patch_copy)
        next_cfg.pop("secrets", None)
        if isinstance(next_cfg.get("google"), dict):
            next_cfg["google"].pop("effective_mode", None)
        now = db.utc_now()
        conn.execute(
            """
            INSERT INTO app_settings (key, value_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
            """,
            (SETTINGS_KEY_FRONTIER, json.dumps(next_cfg), now),
        )

    return get_frontier_settings()


def _current_month_prefix() -> str:
    now = datetime.now(timezone.utc)
    return f"{now.year:04d}-{now.month:02d}"


def record_frontier_usage(
    provider: str,
    model_id: str,
    capability: str,
    transport: str,
    est_cost_usd: float = 0.0,
    project_id: Optional[str] = None,
    job_id: Optional[str] = None,
    units: int = 1,
    status: str = "ok",
    notes: str = "",
) -> None:
    try:
        with db.db_conn() as conn:
            conn.execute(
                """
                INSERT INTO frontier_usage_log (
                    id, provider, model_id, capability, transport,
                    project_id, job_id, units, est_cost_usd, status, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    db.new_id("fuse"),
                    provider,
                    model_id,
                    capability,
                    transport,
                    project_id,
                    job_id,
                    int(units),
                    float(est_cost_usd),
                    status,
                    (notes or "")[:300],
                    db.utc_now(),
                ),
            )
    except Exception:
        pass


def get_frontier_usage_summary(limit_recent: int = 15) -> Dict[str, Any]:
    month_prefix = _current_month_prefix()
    with db.db_conn() as conn:
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_calls,
                COALESCE(SUM(CASE WHEN transport = 'api_key' THEN 1 ELSE 0 END), 0) AS api_calls,
                COALESCE(SUM(CASE WHEN transport != 'api_key' THEN 1 ELSE 0 END), 0) AS subscription_calls,
                COALESCE(SUM(est_cost_usd), 0.0) AS month_est_usd
            FROM frontier_usage_log
            WHERE created_at LIKE ? AND status = 'ok'
            """,
            (f"{month_prefix}%",),
        ).fetchone()
        by_prov = conn.execute(
            """
            SELECT provider, capability, transport, COUNT(*) AS calls, COALESCE(SUM(est_cost_usd), 0.0) AS est_usd
            FROM frontier_usage_log
            WHERE created_at LIKE ? AND status = 'ok'
            GROUP BY provider, capability, transport
            ORDER BY calls DESC
            """,
            (f"{month_prefix}%",),
        ).fetchall()
        recent = conn.execute(
            "SELECT * FROM frontier_usage_log ORDER BY created_at DESC LIMIT ?",
            (max(1, min(limit_recent, 100)),),
        ).fetchall()

    cfg = get_frontier_settings()
    cap = float((cfg.get("guardrails") or {}).get("monthly_soft_cap_usd", 40.0))
    spent = round(float(agg["month_est_usd"] if agg else 0.0), 4)
    return {
        "month": month_prefix,
        "total_calls": int(agg["total_calls"] if agg else 0),
        "api_calls": int(agg["api_calls"] if agg else 0),
        "subscription_calls": int(agg["subscription_calls"] if agg else 0),
        "month_est_usd": spent,
        "monthly_soft_cap_usd": cap,
        "remaining_est_usd": round(max(0.0, cap - spent), 2),
        "cap_reached": bool(cap > 0 and spent >= cap),
        "breakdown": [dict(r) for r in by_prov],
        "recent": [dict(r) for r in recent],
    }


def _check_provider_readiness_sync(cfg: Dict[str, Any], codex_health: Dict[str, Any]) -> Dict[str, Any]:
    strict_local = bool(cfg.get("strict_local_only", False))
    gem_key, gem_src = vault.get_secret("gemini_api_key")
    oai_key, oai_src = vault.get_secret("openai_api_key")
    fal_key, fal_src = vault.get_secret("fal_api_key")
    rep_key, rep_src = vault.get_secret("replicate_api_key")
    ws_key, ws_src = vault.get_secret("wavespeed_api_key")
    g_local = google_provider.detect_local_google_cli_or_adc()

    g_eff_mode = cfg["google"].get("effective_mode") or "disabled"
    g_ready = (not strict_local) and (g_eff_mode == "api_key") and bool(gem_key)

    o_mode = cfg["openai"].get("mode") or "codex_cli"
    o_codex_ready = (not strict_local) and (o_mode == "codex_cli") and bool(codex_health.get("available"))
    o_api_ready = (not strict_local) and (o_mode == "api_key") and bool(oai_key)
    o_ready = o_codex_ready or o_api_ready

    co_cfg = cfg.get("cloud_open") or {}
    fal_ready = (not strict_local) and bool((co_cfg.get("fal") or {}).get("enabled", True)) and bool(fal_key)
    rep_ready = (not strict_local) and bool((co_cfg.get("replicate") or {}).get("enabled", True)) and bool(rep_key)
    ws_ready = (not strict_local) and bool((co_cfg.get("wavespeed") or {}).get("enabled", True)) and bool(ws_key)

    # Resolve capability routing
    routing = cfg.get("routing") or {}

    # 1. image_edit (Hero Concepts & Keyframe Rescue)
    r_img = routing.get("image_edit") or "auto"
    img_cap: Dict[str, Any] = {"available": False, "provider": None, "transport": None, "model": None, "label": "Disabled"}
    if not strict_local and r_img != "disabled":
        if r_img in ("auto", "google") and g_ready:
            m = cfg["google"].get("image_model") or "auto"
            img_cap = {
                "available": True,
                "provider": "google",
                "transport": "api_key",
                "model": "gemini-nano-banana" if m == "auto" else m,
                "label": "Nano Banana (Gemini API)",
            }
        elif r_img in ("auto", "fal") and fal_ready:
            m = (co_cfg.get("fal") or {}).get("image_model") or cloud_open_providers.DEFAULT_CLOUD_MODELS["fal"]["image_model"]
            img_cap = {"available": True, "provider": "fal", "transport": "api_key", "model": m, "label": f"fal.ai ({m})"}
        elif r_img in ("auto", "replicate") and rep_ready:
            m = (co_cfg.get("replicate") or {}).get("image_model") or cloud_open_providers.DEFAULT_CLOUD_MODELS["replicate"]["image_model"]
            img_cap = {"available": True, "provider": "replicate", "transport": "api_key", "model": m, "label": f"Replicate ({m})"}
        elif r_img in ("auto", "wavespeed") and ws_ready:
            m = (co_cfg.get("wavespeed") or {}).get("image_model") or cloud_open_providers.DEFAULT_CLOUD_MODELS["wavespeed"]["image_model"]
            img_cap = {"available": True, "provider": "wavespeed", "transport": "api_key", "model": m, "label": f"WaveSpeedAI ({m})"}
        elif r_img in ("auto", "openai_api") and o_api_ready:
            m = cfg["openai"].get("image_model") or "gpt-image-1"
            img_cap = {
                "available": True,
                "provider": "openai",
                "transport": "api_key",
                "model": m,
                "label": f"OpenAI Image ({m})",
            }

    # 2. vision_director (Escalate, Scene Director, Diagnose, Dojo Judge, Sheet Critique)
    r_vis = routing.get("vision_director") or "auto_prefer_sub"
    vis_cap: Dict[str, Any] = {"available": False, "provider": None, "transport": None, "model": None, "label": "Disabled"}
    if not strict_local and r_vis != "disabled":
        if r_vis == "openai_codex" and o_codex_ready:
            vis_cap = {
                "available": True,
                "provider": "openai",
                "transport": "codex_subscription",
                "model": cfg["openai"].get("cli_model") or astra_client.ASTRA_MODEL_ID,
                "label": "Astra 6.3 (Codex Sub)",
            }
        elif r_vis == "google" and g_ready:
            m = cfg["google"].get("director_model") or "gemini-3.8-flash"
            vis_cap = {
                "available": True,
                "provider": "google",
                "transport": "api_key",
                "model": m,
                "label": f"Gemini Director ({m})",
            }
        elif r_vis == "openai_api" and o_api_ready:
            m = cfg["openai"].get("api_model") or "gpt-5"
            vis_cap = {
                "available": True,
                "provider": "openai",
                "transport": "api_key",
                "model": m,
                "label": f"OpenAI ({m})",
            }
        elif r_vis == "auto_prefer_sub":
            if o_codex_ready:
                vis_cap = {
                    "available": True,
                    "provider": "openai",
                    "transport": "codex_subscription",
                    "model": cfg["openai"].get("cli_model") or astra_client.ASTRA_MODEL_ID,
                    "label": "Astra 6.3 (Codex Sub)",
                }
            elif g_ready:
                m = cfg["google"].get("director_model") or "gemini-3.8-flash"
                vis_cap = {
                    "available": True,
                    "provider": "google",
                    "transport": "api_key",
                    "model": m,
                    "label": f"Gemini Director ({m})",
                }
            elif o_api_ready:
                m = cfg["openai"].get("api_model") or "gpt-5"
                vis_cap = {
                    "available": True,
                    "provider": "openai",
                    "transport": "api_key",
                    "model": m,
                    "label": f"OpenAI ({m})",
                }

    # 3. code_vfx (Sandbox Code-VFX: OpenAI Codex Sub OR Google Gemini Pro API)
    r_vfx = routing.get("code_vfx") or "auto_prefer_sub"
    vfx_cap: Dict[str, Any] = {"available": False, "provider": None, "transport": None, "model": None, "label": "Disabled"}
    if not strict_local and r_vfx != "disabled":
        if r_vfx == "openai_codex" and o_codex_ready:
            vfx_cap = {
                "available": True,
                "provider": "openai",
                "transport": "codex_subscription",
                "model": cfg["openai"].get("cli_model") or astra_client.ASTRA_MODEL_ID,
                "label": "Astra Code-VFX (Codex Sub)",
            }
        elif r_vfx == "google" and g_ready:
            gm = cfg["google"].get("director_model") or "gemini-3.8-flash"
            vfx_cap = {
                "available": True,
                "provider": "google",
                "transport": "api_key",
                "model": gm,
                "label": f"Gemini Code-VFX ({gm})",
            }
        elif r_vfx == "auto_prefer_sub":
            if o_codex_ready:
                vfx_cap = {
                    "available": True,
                    "provider": "openai",
                    "transport": "codex_subscription",
                    "model": cfg["openai"].get("cli_model") or astra_client.ASTRA_MODEL_ID,
                    "label": "Astra Code-VFX (Codex Sub)",
                }
            elif g_ready:
                gm = cfg["google"].get("director_model") or "gemini-3.8-flash"
                vfx_cap = {
                    "available": True,
                    "provider": "google",
                    "transport": "api_key",
                    "model": gm,
                    "label": f"Gemini Code-VFX ({gm})",
                }

    any_enabled = bool(img_cap["available"] or vis_cap["available"] or vfx_cap["available"] or fal_ready or rep_ready or ws_ready)
    active_labels = []
    if vis_cap["available"]:
        active_labels.append("Astra Sub" if vis_cap["transport"] == "codex_subscription" else "Gemini Director")
    if img_cap["available"]:
        active_labels.append(
            "Nano Banana"
            if img_cap["provider"] == "google"
            else (
                "fal.ai"
                if img_cap["provider"] == "fal"
                else "Replicate"
                if img_cap["provider"] == "replicate"
                else "WaveSpeed"
                if img_cap["provider"] == "wavespeed"
                else "GPT Image"
            )
        )
    for c_flag, c_lbl in ((fal_ready, "fal.ai"), (rep_ready, "Replicate"), (ws_ready, "WaveSpeed")):
        if c_flag and c_lbl not in active_labels:
            active_labels.append(c_lbl)

    summary_badge = (
        "Local-Only (Locked)"
        if strict_local
        else (" + ".join(dict.fromkeys(active_labels)) if active_labels else "Local-Only")
    )

    return {
        "enabled": any_enabled,
        "strict_local_only": strict_local,
        "summary_badge": summary_badge,
        "providers": {
            "google": {
                "mode": g_eff_mode,
                "configured_mode": cfg["google"].get("mode") or "auto",
                "available": g_ready,
                "api_key_configured": bool(gem_key),
                "api_key_source": gem_src,
                "api_key_masked": vault.mask_secret(gem_key) if gem_key else "",
                "image_model": cfg["google"].get("image_model") or "auto",
                "director_model": cfg["google"].get("director_model") or "gemini-3.8-flash",
                "cli_installed": g_local["cli_installed"],
                "adc_present": g_local["adc_present"],
            },
            "openai": {
                "mode": o_mode,
                "available": o_ready,
                "codex_available": bool(codex_health.get("available")),
                "codex_cli_installed": bool(codex_health.get("cli_installed")),
                "codex_cli_version": codex_health.get("cli_version"),
                "codex_auth_present": bool(codex_health.get("auth_present")),
                "codex_error": codex_health.get("error"),
                "api_key_configured": bool(oai_key),
                "api_key_source": oai_src,
                "api_key_masked": vault.mask_secret(oai_key) if oai_key else "",
                "cli_model": cfg["openai"].get("cli_model") or astra_client.ASTRA_MODEL_ID,
                "api_model": cfg["openai"].get("api_model") or "gpt-5",
                "image_model": cfg["openai"].get("image_model") or "gpt-image-1",
                "base_url": cfg["openai"].get("base_url") or openai_provider.DEFAULT_OPENAI_BASE_URL,
            },
            "fal": {
                "available": fal_ready,
                "enabled": bool((co_cfg.get("fal") or {}).get("enabled", True)),
                "api_key_configured": bool(fal_key),
                "api_key_source": fal_src,
                "api_key_masked": vault.mask_secret(fal_key) if fal_key else "",
                "image_model": (co_cfg.get("fal") or {}).get("image_model") or cloud_open_providers.DEFAULT_CLOUD_MODELS["fal"]["image_model"],
                "video_model": (co_cfg.get("fal") or {}).get("video_model") or cloud_open_providers.DEFAULT_CLOUD_MODELS["fal"]["video_model"],
            },
            "replicate": {
                "available": rep_ready,
                "enabled": bool((co_cfg.get("replicate") or {}).get("enabled", True)),
                "api_key_configured": bool(rep_key),
                "api_key_source": rep_src,
                "api_key_masked": vault.mask_secret(rep_key) if rep_key else "",
                "image_model": (co_cfg.get("replicate") or {}).get("image_model") or cloud_open_providers.DEFAULT_CLOUD_MODELS["replicate"]["image_model"],
                "video_model": (co_cfg.get("replicate") or {}).get("video_model") or cloud_open_providers.DEFAULT_CLOUD_MODELS["replicate"]["video_model"],
            },
            "wavespeed": {
                "available": ws_ready,
                "enabled": bool((co_cfg.get("wavespeed") or {}).get("enabled", True)),
                "api_key_configured": bool(ws_key),
                "api_key_source": ws_src,
                "api_key_masked": vault.mask_secret(ws_key) if ws_key else "",
                "image_model": (co_cfg.get("wavespeed") or {}).get("image_model") or cloud_open_providers.DEFAULT_CLOUD_MODELS["wavespeed"]["image_model"],
                "video_model": (co_cfg.get("wavespeed") or {}).get("video_model") or cloud_open_providers.DEFAULT_CLOUD_MODELS["wavespeed"]["video_model"],
            },
        },
        "capabilities": {
            "image_edit": img_cap,
            "vision_director": vis_cap,
            "code_vfx": vfx_cap,
        },
        "guardrails": cfg.get("guardrails") or DEFAULT_FRONTIER_SETTINGS["guardrails"],
        "usage": get_frontier_usage_summary(limit_recent=5),
    }


async def check_frontier_health(force_codex: bool = False) -> Dict[str, Any]:
    cfg = get_frontier_settings()
    codex_health = await astra_client.check_codex_cli_health(force=force_codex)
    return _check_provider_readiness_sync(cfg, codex_health)


def resolve_capability_provider(capability: str) -> Dict[str, Any]:
    cfg = get_frontier_settings()
    codex_health = astra_client.check_codex_cli_health_sync(force=False)
    status = _check_provider_readiness_sync(cfg, codex_health)
    return (status.get("capabilities") or {}).get(capability) or {"available": False}


def _enforce_api_guardrails(cfg: Dict[str, Any], transport: str, est_next_cost: float, is_automation: bool) -> None:
    if cfg.get("strict_local_only"):
        raise FrontierNotConfiguredError("Strict Local-Only Mode is active in Studio Settings.")
    if transport != "api_key":
        return
    guard = cfg.get("guardrails") or {}
    if is_automation and not bool(guard.get("allow_api_in_automation", False)):
        raise FrontierBudgetExceededError(
            "API-billed Frontier calls are disabled for automated Dojo / Retry loops in Studio Settings "
            "(enable 'Allow API calls in automated loops' or connect Codex Subscription CLI)."
        )
    cap = float(guard.get("monthly_soft_cap_usd", 40.0))
    hard = bool(guard.get("enforce_hard_stop_at_cap", True))
    if cap > 0 and hard:
        usage = get_frontier_usage_summary(limit_recent=1)
        if float(usage["month_est_usd"]) + est_next_cost > cap + 1e-6:
            raise FrontierBudgetExceededError(
                f"Monthly Frontier API soft cap (${cap:.2f}) reached (${usage['month_est_usd']:.2f} used this month). "
                "Adjust the cap in Studio Settings -> Guardrails if you want to continue."
            )


async def test_frontier_provider(provider: str, temp_api_key: Optional[str] = None) -> Dict[str, Any]:
    """Live connection test from the Studio Settings modal (works with saved key or unsaved typed key)."""
    cfg = get_frontier_settings()
    prov = (provider or "").strip().lower()

    if prov == "google":
        key = (temp_api_key or "").strip() or (vault.get_secret("gemini_api_key")[0] or "")
        if not key:
            raise FrontierNotConfiguredError("No Gemini API key provided or saved yet.")
        models_info = await google_provider.list_available_gemini_models(key)
        return {
            "ok": True,
            "provider": "google",
            "transport": "api_key",
            "message": (
                f"Connected to Gemini API ({len(models_info['image_models'])} image model(s) ready · "
                f"recommended: {models_info['recommended_image_model']})"
            ),
            "models": models_info,
        }

    if prov == "openai":
        mode = cfg["openai"].get("mode") or "codex_cli"
        if temp_api_key and temp_api_key.strip():
            mode = "api_key"
        if mode == "codex_cli":
            ch = await astra_client.check_codex_cli_health(force=True)
            if not ch.get("available"):
                raise FrontierNotConfiguredError(ch.get("error") or "Codex CLI subscription not ready")
            return {
                "ok": True,
                "provider": "openai",
                "transport": "codex_subscription",
                "message": f"Codex Subscription CLI ready ({ch.get('cli_version')}, model {astra_client.ASTRA_MODEL_ID})",
                "codex": ch,
            }
        key = (temp_api_key or "").strip() or (vault.get_secret("openai_api_key")[0] or "")
        if not key:
            raise FrontierNotConfiguredError("No OpenAI API key provided or saved yet.")
        info = await openai_provider.test_openai_api_connection(key, base_url=cfg["openai"].get("base_url"))
        return {
            "ok": True,
            "provider": "openai",
            "transport": "api_key",
            "message": f"Connected to OpenAI API ({info['model_count']} models accessible)",
            "details": info,
        }

    if prov in ("fal", "replicate", "wavespeed"):
        sec_key = f"{prov}_api_key"
        key = (temp_api_key or "").strip() or (vault.get_secret(sec_key)[0] or "")
        if not key:
            raise FrontierNotConfiguredError(f"No {prov} API key provided or saved yet.")
        return await cloud_open_providers.test_cloud_open_connection(prov, key)

    raise ValueError(f"Unknown Frontier provider: {provider}")


async def run_frontier_image_edit(
    prompt: str,
    output_path: Path,
    source_image_path: Optional[Path] = None,
    extra_ref_paths: Optional[Sequence[Path]] = None,
    requested_model_id: str = "frontier_nano_banana",
    width: int = 1024,
    height: int = 1024,
    exact_resize: bool = False,
    project_id: Optional[str] = None,
    job_id: Optional[str] = None,
    is_automation: bool = False,
    timeout_sec: float = 180.0,
) -> Dict[str, Any]:
    """
    Unified Frontier `image_edit` execution (Sheet Studio Step 1 Hero & Swimlane 3 Keyframe Rescue).
    Enforces local-only lock, budget caps, and records provenance in `frontier_usage_log`.
    """
    cfg = get_frontier_settings()
    cap = resolve_capability_provider("image_edit")

    # Allow explicit model override if user picked openai, google, or cloud_open (fal / replicate / wavespeed) directly
    req_low = (requested_model_id or "").strip().lower()
    target_provider = cap.get("provider")
    if "openai" in req_low or req_low == "gpt-image-1":
        target_provider = "openai"
    elif "nano_banana" in req_low or req_low.startswith("gemini"):
        target_provider = "google"
    elif req_low in ("cloud_fal", "fal") or req_low.startswith("fal-ai/"):
        target_provider = "fal"
    elif req_low in ("cloud_replicate", "replicate"):
        target_provider = "replicate"
    elif req_low in ("cloud_wavespeed", "wavespeed") or req_low.startswith("wavespeed-ai/"):
        target_provider = "wavespeed"

    if target_provider in ("fal", "replicate", "wavespeed"):
        sec_name = f"{target_provider}_api_key"
        c_key, _ = vault.get_secret(sec_name)
        if not c_key:
            raise FrontierNotConfiguredError(
                f"{target_provider} API key is not configured. Open ⚙ Studio Settings -> Cloud Open Providers to save your key."
            )
        p_defaults = cloud_open_providers.DEFAULT_CLOUD_MODELS[target_provider]
        est_usd = float(p_defaults["est_image_usd"])
        _enforce_api_guardrails(cfg, "api_key", est_usd, is_automation=is_automation)
        co_blk = (cfg.get("cloud_open") or {}).get(target_provider) or {}
        eff_c_model = co_blk.get("image_model") or p_defaults["image_model"]
        res = await cloud_open_providers.generate_cloud_open_image(
            provider=target_provider,
            api_key=c_key,
            prompt=prompt,
            output_path=output_path,
            source_image_path=source_image_path,
            extra_ref_paths=extra_ref_paths,
            model_id=eff_c_model,
            width=width,
            height=height,
            exact_resize=exact_resize,
            timeout_sec=timeout_sec,
        )
        record_frontier_usage(
            provider=target_provider,
            model_id=res["model_used"],
            capability="image_edit",
            transport="api_key",
            est_cost_usd=float(res["est_cost_usd"]),
            project_id=project_id,
            job_id=job_id,
            notes=f"{width}x{height}",
        )
        return {**res, "transport": "api_key"}

    if target_provider == "google":
        gem_key, _ = vault.get_secret("gemini_api_key")
        if not gem_key or (cfg["google"].get("effective_mode") != "api_key"):
            raise FrontierNotConfiguredError(
                "Google Nano Banana is not configured. Open ⚙ Studio Settings -> Frontier Providers and save your GEMINI_API_KEY."
            )
        _enforce_api_guardrails(cfg, "api_key", google_provider.EST_COST_GEMINI_IMAGE_USD, is_automation=is_automation)
        cfg_model = cfg["google"].get("image_model") or "auto"
        eff_model = requested_model_id if req_low.startswith("gemini-") else cfg_model
        res = await google_provider.generate_nano_banana_image(
            api_key=gem_key,
            prompt=prompt,
            output_path=output_path,
            source_image_path=source_image_path,
            extra_ref_paths=extra_ref_paths,
            model_id=eff_model,
            width=width,
            height=height,
            exact_resize=exact_resize,
            timeout_sec=timeout_sec,
        )
        record_frontier_usage(
            provider="google",
            model_id=res["model_used"],
            capability="image_edit",
            transport="api_key",
            est_cost_usd=float(res["est_cost_usd"]),
            project_id=project_id,
            job_id=job_id,
            notes=f"{res['width']}x{res['height']}",
        )
        return {**res, "provider": "google", "transport": "api_key"}

    if target_provider == "openai":
        oai_key, _ = vault.get_secret("openai_api_key")
        if not oai_key or (cfg["openai"].get("mode") != "api_key"):
            raise FrontierNotConfiguredError(
                "OpenAI Image API is not configured. Open ⚙ Studio Settings -> Frontier Providers to add an OpenAI API key or enable Google Nano Banana."
            )
        _enforce_api_guardrails(cfg, "api_key", openai_provider.EST_COST_OPENAI_IMAGE_USD, is_automation=is_automation)
        cfg_model = cfg["openai"].get("image_model") or "gpt-image-1"
        res = await openai_provider.generate_openai_image(
            api_key=oai_key,
            prompt=prompt,
            output_path=output_path,
            source_image_path=source_image_path,
            extra_ref_paths=extra_ref_paths,
            model_id=cfg_model,
            base_url=cfg["openai"].get("base_url"),
            width=width,
            height=height,
            exact_resize=exact_resize,
            timeout_sec=timeout_sec,
        )
        record_frontier_usage(
            provider="openai",
            model_id=res["model_used"],
            capability="image_edit",
            transport="api_key",
            est_cost_usd=float(res["est_cost_usd"]),
            project_id=project_id,
            job_id=job_id,
            notes=f"{res['width']}x{res['height']}",
        )
        return {**res, "provider": "openai", "transport": "api_key"}

    raise FrontierNotConfiguredError(
        "No Frontier Image Provider is active. Open ⚙ Studio Settings -> Frontier Providers to connect Google Gemini (Nano Banana)."
    )


async def run_frontier_vision_director(
    prompt: str,
    schema: Dict[str, Any],
    image_paths: Sequence[Path],
    reasoning_effort: str = "medium",
    timeout_sec: float = 180.0,
    cancel_event: Optional[asyncio.Event] = None,
    video_path: Optional[Path] = None,
    project_id: Optional[str] = None,
    job_id: Optional[str] = None,
    is_automation: bool = False,
) -> Dict[str, Any]:
    """
    Unified Frontier `vision_director` router (Escalate Chunk, Scene Director, Output Diagnose,
    Sheet Critique/LoRA Captions, and Calibration Dojo Judge).
    Routes seamlessly across Codex CLI Subscription ($0 API cost), Gemini Pro API, or OpenAI API.
    """
    cfg = get_frontier_settings()
    cap = resolve_capability_provider("vision_director")
    if not cap.get("available"):
        raise FrontierNotConfiguredError(
            "No Frontier Director / Multimodal Judge is enabled. Check ⚙ Studio Settings -> Frontier Providers."
        )

    provider = cap["provider"]
    transport = cap["transport"]

    if provider == "openai" and transport == "codex_subscription":
        _enforce_api_guardrails(cfg, "codex_subscription", 0.0, is_automation=is_automation)
        model_used = cfg["openai"].get("cli_model") or astra_client.ASTRA_MODEL_ID
        res = await astra_client.run_codex_cli_json(
            prompt=prompt,
            schema=schema,
            image_paths=image_paths,
            model_id=model_used,
            reasoning_effort=reasoning_effort,
            timeout_sec=timeout_sec,
            cancel_event=cancel_event,
        )
        record_frontier_usage(
            provider="openai",
            model_id=model_used,
            capability="vision_director",
            transport="codex_subscription",
            est_cost_usd=0.0,
            project_id=project_id,
            job_id=job_id,
        )
        return res

    if provider == "google":
        gem_key, _ = vault.get_secret("gemini_api_key")
        if not gem_key:
            raise FrontierNotConfiguredError("Gemini API key missing in vault.")
        _enforce_api_guardrails(cfg, "api_key", google_provider.EST_COST_GEMINI_DIRECTOR_USD, is_automation=is_automation)
        parsed, model_used = await google_provider.run_gemini_vision_json(
            api_key=gem_key,
            prompt=prompt,
            schema=schema,
            image_paths=image_paths,
            model_id=cfg["google"].get("director_model") or "gemini-3.8-flash",
            video_path=video_path,
            timeout_sec=timeout_sec,
        )
        record_frontier_usage(
            provider="google",
            model_id=model_used,
            capability="vision_director",
            transport="api_key",
            est_cost_usd=google_provider.EST_COST_GEMINI_DIRECTOR_USD,
            project_id=project_id,
            job_id=job_id,
        )
        return parsed

    if provider == "openai" and transport == "api_key":
        oai_key, _ = vault.get_secret("openai_api_key")
        if not oai_key:
            raise FrontierNotConfiguredError("OpenAI API key missing in vault.")
        _enforce_api_guardrails(cfg, "api_key", openai_provider.EST_COST_OPENAI_DIRECTOR_USD, is_automation=is_automation)
        parsed, model_used = await openai_provider.run_openai_vision_json(
            api_key=oai_key,
            prompt=prompt,
            schema=schema,
            image_paths=image_paths,
            model_id=cfg["openai"].get("api_model") or "gpt-5",
            base_url=cfg["openai"].get("base_url"),
            timeout_sec=timeout_sec,
        )
        record_frontier_usage(
            provider="openai",
            model_id=model_used,
            capability="vision_director",
            transport="api_key",
            est_cost_usd=openai_provider.EST_COST_OPENAI_DIRECTOR_USD,
            project_id=project_id,
            job_id=job_id,
        )
        return parsed

    raise FrontierNotConfiguredError("Configured Frontier vision_director transport is unavailable.")


async def run_cloud_video_slot(
    *,
    provider: str,
    prompt: str,
    output_path: Path,
    keyframe_image_path: Path,
    end_frame_image_path: Optional[Path] = None,
    ref_image_paths: Sequence[Path] = (),
    source_video_path: Optional[Path] = None,
    num_frames: int = 49,
    fps: float = 16.0,
    width: int = 1280,
    height: int = 720,
    omni_mode: str = "first_frame",
    project_id: Optional[str] = None,
    job_id: Optional[str] = None,
    is_automation: bool = False,
    timeout_sec: float = 600.0,
) -> Dict[str, Any]:
    """Execute a zero-GPU Cloud / Frontier Video render (`gemini_omni`, `fal.ai`, `Replicate`, or `WaveSpeedAI`) with budget guardrails."""
    cfg = get_frontier_settings()
    prov = (provider or "").strip().lower().replace("cloud_", "")

    if prov in ("gemini_omni", "google", "gemini"):
        g_key, _ = vault.get_secret("gemini_api_key")
        if not g_key:
            g_key, _ = vault.get_secret("google_api_key")
        if not g_key:
            g_key = os.environ.get("GEMINI_API_KEY") or ""
        if not g_key:
            raise FrontierNotConfiguredError(
                "Google Gemini API key is not configured. Open ⚙ Studio Settings -> Frontier Connections to connect Google Gemini."
            )
        _enforce_api_guardrails(cfg, "api_key", google_provider.EST_COST_GEMINI_OMNI_VIDEO_USD, is_automation=is_automation)
        duration_sec = max(3.0, min(10.0, float(num_frames) / max(1.0, float(fps))))
        res = await google_provider.generate_gemini_omni_video(
            api_key=g_key,
            prompt=prompt,
            output_path=output_path,
            first_frame_path=keyframe_image_path,
            last_frame_path=end_frame_image_path,
            ref_image_paths=ref_image_paths,
            source_video_path=source_video_path,
            duration_sec=duration_sec,
            width=width,
            height=height,
            omni_mode=omni_mode,
            timeout_sec=timeout_sec,
        )
        record_frontier_usage(
            provider="google",
            model_id=res["model_used"],
            capability="cloud_video",
            transport="api_key",
            est_cost_usd=float(res["est_cost_usd"]),
            project_id=project_id,
            job_id=job_id,
            notes=f"{res.get('duration', '')} {res.get('resolution', '')} ({omni_mode})".strip(),
        )
        return {**res, "transport": "api_key"}

    if prov not in ("fal", "replicate", "wavespeed"):
        raise ValueError(f"Unsupported cloud video provider: {provider}")
    c_key, _ = vault.get_secret(f"{prov}_api_key")
    if not c_key:
        raise FrontierNotConfiguredError(
            f"{prov} API key is not configured. Open ⚙ Studio Settings -> Cloud Open Providers to connect {prov}."
        )
    p_defaults = cloud_open_providers.DEFAULT_CLOUD_MODELS[prov]
    est_usd = float(p_defaults["est_video_usd"])
    _enforce_api_guardrails(cfg, "api_key", est_usd, is_automation=is_automation)
    co_blk = (cfg.get("cloud_open") or {}).get(prov) or {}
    eff_model = co_blk.get("video_model") or p_defaults["video_model"]
    res = await cloud_open_providers.generate_cloud_open_video(
        provider=prov,
        api_key=c_key,
        prompt=prompt,
        output_path=output_path,
        keyframe_image_path=keyframe_image_path,
        source_video_path=source_video_path,
        model_id=eff_model,
        num_frames=num_frames,
        fps=fps,
        timeout_sec=timeout_sec,
    )
    record_frontier_usage(
        provider=prov,
        model_id=res["model_used"],
        capability="cloud_video",
        transport="api_key",
        est_cost_usd=float(res["est_cost_usd"]),
        project_id=project_id,
        job_id=job_id,
        notes=f"{num_frames}f @ {fps}fps",
    )
    return {**res, "transport": "api_key"}
