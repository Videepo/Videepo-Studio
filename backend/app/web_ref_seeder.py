from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional
from urllib.parse import quote

import httpx
from PIL import Image

from . import config, db, embedder, source_cutout, vision


_SKIP_IMAGE_TOKENS = (
    "logo",
    "icon",
    "symbol",
    "insignia",
    "faction",
    "toy",
    "box",
    "packaging",
    "commercial",
    "ad_",
    "promo",
    "anime",
    "comic",
    "merch",
    "collectible",
    "variant",
    "animated",
    "svg",
    "flag",
    "commons-logo",
    "wikiquote",
    "disambig",
    "stub",
)


def _slugify(val: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in (val or "default").lower()).strip("_") or "default"


def _extract_json_block(text: str) -> Dict[str, Any]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw).strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


async def _fetch_mediawiki_candidate_images(
    api_base: str,
    query: str,
    *,
    character_name: str = "",
    form_type: str = "",
    limit: int = 5,
    timeout_sec: float = 10.0,
) -> List[Dict[str, str]]:
    """
    Search a MediaWiki endpoint (e.g. Wikipedia or a configured series wiki) for canonical character pages
    and return candidate direct image URLs (filtering out merchandise, alternate-season variants, logos, and icons).
    """
    if config.VIDEEPO_OFFLINE:
        return []
    headers = {"User-Agent": "VideepoStudio/2.0 (Local-First Media Reference Seeder)"}
    out: List[Dict[str, str]] = []
    try:
        async with httpx.AsyncClient(timeout=timeout_sec, headers=headers, follow_redirects=True) as client:
            sr = await client.get(
                api_base,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query[:140],
                    "srlimit": 3,
                    "format": "json",
                },
            )
            if sr.status_code != 200:
                return []
            pages = ((sr.json().get("query") or {}).get("search")) or []
            if not pages:
                return []

            titles = [str(p.get("title") or "") for p in pages[:2] if p.get("title")]
            if not titles:
                return []

            img_resp = await client.get(
                api_base,
                params={
                    "action": "query",
                    "titles": "|".join(titles),
                    "prop": "images|extracts",
                    "exintro": 1,
                    "explaintext": 1,
                    "imlimit": 30,
                    "format": "json",
                },
            )
            if img_resp.status_code != 200:
                return []
            page_map = ((img_resp.json().get("query") or {}).get("pages")) or {}

            file_titles: List[str] = []
            page_extract = ""
            cname_tok = (character_name or "").strip().lower().split()[0] if character_name else ""
            for pdata in page_map.values():
                if not page_extract and pdata.get("extract"):
                    page_extract = str(pdata["extract"])[:600]
                for im in pdata.get("images") or []:
                    ft = str(im.get("title") or "")
                    low = ft.lower()
                    if not low.endswith((".jpg", ".jpeg", ".png", ".webp")):
                        continue
                    if any(tok in low for tok in _SKIP_IMAGE_TOKENS):
                        continue
                    if cname_tok and len(cname_tok) >= 4 and cname_tok not in low:
                        continue
                    file_titles.append(ft)

            if not file_titles:
                return []

            # Prioritize filenames that mention primary/creature/character model keywords
            want_primary = "primary" in (form_type or "").lower()
            want_creature = "creature" in (form_type or "").lower()

            def _rank_file(ft: str) -> int:
                low = ft.lower()
                score = 0
                if want_primary and ("primary" in low or "armor" in low or "mech" in low):
                    score -= 5
                if want_creature and ("creature" in low or "animal" in low):
                    score -= 5
                if "cgi" in low or "model" in low or "render" in low:
                    score -= 2
                return score

            file_titles = sorted(dict.fromkeys(file_titles), key=_rank_file)[: max(limit * 2, 8)]

            info_resp = await client.get(
                api_base,
                params={
                    "action": "query",
                    "titles": "|".join(file_titles),
                    "prop": "imageinfo",
                    "iiprop": "url|size|mime",
                    "format": "json",
                },
            )
            if info_resp.status_code != 200:
                return []
            imap = ((info_resp.json().get("query") or {}).get("pages")) or {}
            for pdata in imap.values():
                iis = pdata.get("imageinfo") or []
                if not iis:
                    continue
                ii = iis[0]
                url = str(ii.get("url") or "")
                w = int(ii.get("width") or 0)
                h = int(ii.get("height") or 0)
                if not url or w < 220 or h < 220:
                    continue
                out.append(
                    {
                        "title": str(pdata.get("title") or ""),
                        "url": url,
                        "width": str(w),
                        "height": str(h),
                        "extract": page_extract,
                    }
                )
                if len(out) >= limit:
                    break
    except Exception:
        return []
    return out


async def verify_web_reference_with_vlm(
    image_path: Path,
    *,
    series_name: str,
    character_name: str,
    form_name: str,
    form_type: str,
    expected_traits: str = "",
    vision_url: str = config.DEFAULT_VISION_URL,
    vision_model: str = config.DEFAULT_VISION_MODEL,
    timeout_sec: float = 75.0,
) -> Dict[str, Any]:
    """
    Use local Qwen3-VL to verify that a web-fetched candidate image is a clean, well-lit
    canonical show/CGI reference of the exact requested character & look (NOT a physical toy,
    NOT a commercial, NOT an unrelated costume variant, NOT box art, NOT another character).
    """
    if not image_path.is_file():
        return {"is_valid_show_ref": False, "clarity_score": 0.0, "view_angle": "three_quarter", "canonical_description": ""}
    b64 = await asyncio.to_thread(vision._encode_image_b64, image_path, 768, 88)
    traits_line = f"Expected Season 1 visual traits: {expected_traits}\n" if expected_traits else ""
    prompt = (
        f"You are strictly verifying a web reference image for '{character_name} — {form_name}' ({form_type}) "
        f"from the TV series '{series_name}'.\n"
        f"{traits_line}"
        "Reject ruthlessly if ANY of these fail:\n"
        "1. Must be an authentic TV show CGI/animation frame or official CGI model render — REJECT physical plastic toys, "
        "commercials, lens-flare product photos, comic panels, box art, or mismatched later-season redesigns.\n"
        "2. Must match the expected Season 1 color palette and silhouette above (if colors/design don't match, set `is_valid_show_ref: false`).\n"
        "3. Must be well-lit, sharp, unobstructed, and show the character clearly.\n"
        "4. Return camera angle (`front`, `three_quarter`, `side`, `back`, `closeup`) and a concise 1-sentence visual description.\n\n"
        "Return STRICT JSON ONLY:\n"
        '{"is_valid_show_ref": true, "is_toy_or_wrong_mode": false, "matches_expected_colors": true, "clarity_score": 8.5, '
        '"view_angle": "three_quarter", "canonical_description": "..."}'
    )
    body = {
        "model": vision_model,
        "temperature": 0.1,
        "max_tokens": 260,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_sec, connect=15.0)) as client:
            resp = await client.post(f"{vision_url.rstrip('/')}/v1/chat/completions", json=body)
            resp.raise_for_status()
            content = (((resp.json().get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
        parsed = _extract_json_block(content)
        valid = (
            bool(parsed.get("is_valid_show_ref", False))
            and not bool(parsed.get("is_toy_or_wrong_mode", False))
            and bool(parsed.get("matches_expected_colors", True))
        )
        score = float(parsed.get("clarity_score") or 0.0)
        ang = str(parsed.get("view_angle") or "three_quarter").strip().lower()
        if ang not in ("front", "three_quarter", "side", "back", "closeup"):
            ang = "three_quarter"
        return {
            "is_valid_show_ref": valid and score >= 8.0,
            "clarity_score": score,
            "view_angle": ang,
            "canonical_description": str(parsed.get("canonical_description") or "").strip(),
        }
    except Exception:
        return {"is_valid_show_ref": False, "clarity_score": 0.0, "view_angle": "three_quarter", "canonical_description": ""}


async def seed_canonical_web_reference_for_form(
    form_id: str,
    *,
    vision_url: str = config.DEFAULT_VISION_URL,
    vision_model: str = config.DEFAULT_VISION_MODEL,
    max_candidates: int = 4,
    verifier_fn: Optional[Callable[..., Awaitable[Dict[str, Any]]]] = None,
    candidate_fetcher_fn: Optional[Callable[..., Awaitable[List[Dict[str, str]]]]] = None,
) -> Dict[str, Any]:
    """
    Fetch & VLM-verify a clean, well-lit canonical web reference image for a character form
    when its Source Bank has `< 2` clean crops (cold-start seeding).
    Saves the verified cutout to Source Bank (`origin='web_reference'`) with a DINOv2 embedding
    and upgrades stale/triage `source_description` so Auto-Scout stops confusing similar characters!
    """
    with db.db_conn() as conn:
        frow = conn.execute(
            """
            SELECT cf.id, cf.name AS form_name, cf.form_type, cf.source_description, cf.target_description,
                   c.series_name, c.name AS character_name, COALESCE(c.entity_category, 'character') AS entity_category
            FROM character_forms cf
            JOIN characters c ON c.id = cf.character_id
            WHERE cf.id = ?
            """,
            (form_id,),
        ).fetchone()
        if not frow:
            return {"seeded": False, "reason": "form_not_found"}
        frow = dict(frow)
        existing_web = conn.execute(
            "SELECT id FROM character_media WHERE form_id = ? AND bank = 'source' AND origin = 'web_reference' LIMIT 1",
            (form_id,),
        ).fetchone()
        if existing_web:
            return {"seeded": False, "reason": "already_has_web_reference", "media_id": existing_web["id"]}

    series_name = frow["series_name"] or "Default Series"
    cname = frow["character_name"]
    fname = frow["form_name"]
    ftype = frow["form_type"] or ""

    # Build targeted MediaWiki search endpoints (optional custom wiki override + Wikipedia)
    cands: List[Dict[str, str]] = []
    if candidate_fetcher_fn is not None:
        cands = await candidate_fetcher_fn(series_name=series_name, character_name=cname, form_name=fname, form_type=ftype)
    else:
        import os

        apis: List[tuple[str, str]] = []
        custom_wiki = os.environ.get("VIDEEPO_MEDIAWIKI_API_URL", "").strip()
        if custom_wiki:
            apis.append((custom_wiki, f"{cname} {fname}"))
        apis.append(("https://en.wikipedia.org/w/api.php", f"{cname} {series_name}"))
        for api_base, q in apis:
            fetched = await _fetch_mediawiki_candidate_images(
                api_base, q, character_name=cname, form_type=ftype, limit=max_candidates
            )
            for item in fetched:
                if not any(x["url"] == item["url"] for x in cands):
                    cands.append(item)
            if len(cands) >= max_candidates:
                break

    if not cands:
        return {"seeded": False, "reason": "no_web_candidates_found"}

    verify = verifier_fn or verify_web_reference_with_vlm
    slug = _slugify(series_name)
    src_dir = config.PROJECTS_DIR / "_character_vault" / slug / form_id / "source"
    src_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "VideepoStudio/2.0 (Local-First Media Reference Seeder)"}

    for cand in cands[:max_candidates]:
        url = cand.get("url") or ""
        local_path = cand.get("local_path")
        tmp_path = src_dir / f"_web_cand_{db.new_id('tmp')}.png"
        try:
            if local_path and Path(local_path).is_file():
                with Image.open(local_path) as im:
                    im.convert("RGB").save(tmp_path, format="PNG")
            elif url:
                async with httpx.AsyncClient(timeout=12.0, headers=headers, follow_redirects=True) as client:
                    r = await client.get(url)
                    if r.status_code != 200 or len(r.content) < 8000:
                        continue
                    from io import BytesIO

                    with Image.open(BytesIO(r.content)) as im:
                        im.convert("RGB").save(tmp_path, format="PNG")
            else:
                continue

            ver = await verify(
                tmp_path,
                series_name=series_name,
                character_name=cname,
                form_name=fname,
                form_type=ftype,
                expected_traits=frow.get("target_description") or frow.get("source_description") or "",
                vision_url=vision_url,
                vision_model=vision_model,
            )
            if not ver.get("is_valid_show_ref"):
                tmp_path.unlink(missing_ok=True)
                continue

            ang = ver.get("view_angle") or "three_quarter"
            mid = db.new_id("cmed")
            dst_png = src_dir / f"{mid}_{ang}.png"
            tmp_path.replace(dst_png)
            await asyncio.to_thread(source_cutout.extract_clean_source_cutout, dst_png, dst_png, preserve_raw_backup=True, allow_download=False)
            vec, used_model = await asyncio.to_thread(embedder.compute_image_embedding_with_model, dst_png, False)

            with db.db_conn() as conn:
                has_primary = conn.execute(
                    "SELECT 1 FROM character_media WHERE form_id = ? AND bank = 'source' AND is_primary = 1",
                    (form_id,),
                ).fetchone()
                conn.execute(
                    """
                    INSERT INTO character_media (
                        id, form_id, bank, view_angle, file_path, is_primary, is_sheet,
                        origin, embedding_json, embedding_model, quality_score, created_at
                    ) VALUES (?, ?, 'source', ?, ?, ?, 0, 'web_reference', ?, ?, ?, ?)
                    """,
                    (
                        mid,
                        form_id,
                        ang,
                        str(dst_png),
                        0 if has_primary else 1,
                        json.dumps(vec) if vec else None,
                        used_model,
                        round(float(ver.get("clarity_score") or 8.8), 2),
                        db.utc_now(),
                    ),
                )
                canon_desc = (ver.get("canonical_description") or "").strip()
                old_desc = (frow.get("source_description") or "").lower()
                if canon_desc and (
                    not old_desc
                    or "does not match any registered" in old_desc
                    or "resembles " in old_desc
                    or "positioned on the " in old_desc
                ):
                    conn.execute(
                        "UPDATE character_forms SET source_description = ?, updated_at = ? WHERE id = ?",
                        (canon_desc, db.utc_now(), form_id),
                    )
                source_cutout.rebuild_canonical_source_sheet_for_form(conn, form_id)

            return {
                "seeded": True,
                "media_id": mid,
                "view_angle": ang,
                "clarity_score": ver.get("clarity_score"),
                "canonical_description": ver.get("canonical_description"),
                "source_url": url,
            }
        except Exception:
            tmp_path.unlink(missing_ok=True)
            continue

    return {"seeded": False, "reason": "no_candidates_passed_vlm_verification"}
