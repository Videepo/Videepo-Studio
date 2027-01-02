from __future__ import annotations

import asyncio
import json
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import httpx

from . import characters_service, config, db, embedder, escalation_engine, frontier, source_cutout, source_scout
from .frontier import vault

# Optional offline visual-trait knowledge base (empty by default; extensible per project/series)
OFFLINE_CANON_TRAITS: Dict[str, List[Dict[str, Any]]] = {}


def _infer_mode_from_text(text: str, category: str = "character") -> Tuple[str, str]:
    low = (text or "").lower()
    if category == "ship":
        if "interior" in low or "bridge" in low:
            return "Command Bridge", "primary"
        return "Starship Exterior", "primary"
    if category == "base":
        return "Main Architecture", "primary"
    if category == "prop":
        return "Primary", "accessory"
    if any(t in low for t in ("creature", "animal", "dinosaur", "raptor", "t-rex", "cheetah", "panther", "lion", "wolf", "rodent", "rhino", "wasp", "spider", "scorpion", "tiger", "falcon", "quadruped")):
        return "Alternate (1)", "creature"
    if any(t in low for t in ("alternate", "alt ", "secondary", "variant")):
        return "Alternate (1)", "alternate"
    return "Primary", "primary"


async def _query_mediawiki_cast_snippets(series_name: str, visual_hint: str) -> str:
    """Zero-API-key public MediaWiki REST search for episode/series character list context."""
    if config.VIDEEPO_OFFLINE:
        return ""
    q = f"{series_name} characters {visual_hint}".strip()
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": q[:140],
        "srlimit": 3,
        "format": "json",
    }
    try:
        async with httpx.AsyncClient(
            timeout=6.0,
            headers={"User-Agent": "VideepoStudio/2.0 (Local-First Media Harness)"},
        ) as client:
            resp = await client.get(url, params=params)
            if resp.status_code != 200:
                return ""
            items = ((resp.json().get("query") or {}).get("search")) or []
            snippets: List[str] = []
            for it in items:
                title = str(it.get("title") or "")
                snip = re.sub(r"<[^>]+>", "", str(it.get("snippet") or ""))
                snippets.append(f"{title}: {snip}")
            return " | ".join(snippets)[:1200]
    except Exception:
        return ""


async def identify_character_via_web_search(
    *,
    series_name: str,
    episode_code: str,
    cleanest_crop_path: Path,
    raw_label: str,
    visual_description: str,
    use_web_search: bool = True,
) -> Dict[str, Any]:
    """
    Identify the exact canon character name, mode/form, and category from the single cleanest
    source crop + series context:
      1) Primary (when Gemini API key is configured & web search enabled): Multimodal Gemini call
         with Google Search Grounding (`tools=[{"google_search": {}}]`) inspecting the crop directly!
      2) Secondary: Public Wikipedia/MediaWiki cast search + offline canon trait matcher.
    """
    f_cfg = frontier.get_frontier_settings()
    gem_key, _ = vault.get_secret("gemini_api_key")
    strict_local = bool(f_cfg.get("strict_local_only", False)) or bool(config.VIDEEPO_OFFLINE)

    # 1. Multimodal Gemini + Google Search Grounding (if available & within budget)
    if (
        use_web_search
        and not strict_local
        and gem_key
        and f_cfg["google"].get("effective_mode") == "api_key"
        and cleanest_crop_path.is_file()
    ):
        usage = frontier.get_frontier_usage_summary(limit_recent=1)
        if not usage.get("cap_reached"):
            try:
                import base64

                b64 = base64.b64encode(cleanest_crop_path.read_bytes()).decode("ascii")
                director_model = f_cfg["google"].get("director_model") or "gemini-3.8-flash"
                prompt = (
                    f"Identify this character, ship, base, or prop from the TV series '{series_name}' "
                    f"({episode_code or 'Season 1'}).\n"
                    f"Local vision hint: label='{raw_label}', visual traits='{visual_description}'.\n"
                    "Use Google Search to verify the exact canon character name and form/mode from the show's wiki/cast list.\n"
                    "Return STRICT JSON ONLY:\n"
                    "{\n"
                    '  "character_name": "Exact canon name (e.g. Skydrake)",\n'
                    '  "form_name": "Exact look (e.g. Primary or Alternate (1))",\n'
                    '  "form_type": "primary" | "alternate" | "creature" | "transformation" | "variant",\n'
                    '  "entity_category": "character" | "ship" | "base" | "prop",\n'
                    '  "faction": "Canon faction or empty string",\n'
                    '  "confidence": 0.0 to 1.0,\n'
                    '  "visual_summary": "1-sentence prop-free description of their design and colors"\n'
                    "}"
                )
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{director_model}:generateContent"
                body = {
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                {"text": prompt},
                                {"inlineData": {"mimeType": "image/png", "data": b64}},
                            ],
                        }
                    ],
                    "tools": [{"google_search": {}}],
                    "generationConfig": {"temperature": 0.1},
                }
                async with httpx.AsyncClient(timeout=35.0) as client:
                    resp = await client.post(
                        url,
                        headers={"x-goog-api-key": gem_key, "Content-Type": "application/json"},
                        json=body,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        parts = (((data.get("candidates") or [{}])[0]).get("content") or {}).get("parts") or []
                        txt = "\n".join(str(p.get("text") or "") for p in parts)
                        s = txt.find("{")
                        e = txt.rfind("}")
                        if s >= 0 and e > s:
                            parsed = json.loads(txt[s : e + 1])
                            frontier.record_frontier_usage(
                                provider="google",
                                model_id=director_model,
                                capability="web_canon_id",
                                transport="api_key",
                                est_cost_usd=0.01,
                                notes=f"Web-grounded ID: {parsed.get('character_name')}",
                            )
                            return {
                                "character_name": str(parsed.get("character_name") or raw_label).strip(),
                                "form_name": str(parsed.get("form_name") or "Primary").strip(),
                                "form_type": str(parsed.get("form_type") or "primary").strip(),
                                "entity_category": str(parsed.get("entity_category") or "character").strip(),
                                "faction": str(parsed.get("faction") or "").strip(),
                                "confidence": float(parsed.get("confidence") or 0.85),
                                "visual_summary": str(parsed.get("visual_summary") or visual_description).strip(),
                                "source": "gemini_google_search",
                            }
            except Exception:
                pass

    # 2. Public MediaWiki lookup + deterministic canon trait matcher
    wiki_snip = await _query_mediawiki_cast_snippets(series_name, f"{raw_label} {visual_description}") if use_web_search else ""
    combined_low = f"{raw_label} | {visual_description} | {wiki_snip}".lower()

    entries = OFFLINE_CANON_TRAITS.get((series_name or "").strip().lower(), [])
    for entry in entries:
        hits = [tok for tok in entry["tokens"] if tok in combined_low]
        if hits:
            cat = entry["category"]
            mode_label, ftype = _infer_mode_from_text(f"{raw_label} {visual_description}", category=cat)
            if ftype in ("alternate", "creature"):
                form_name = entry.get("alternate_form") or entry.get("creature_form") or "Alternate (1)"
            elif ftype == "primary":
                form_name = entry.get("primary_form") or "Primary"
            else:
                form_name = mode_label if cat == "character" else (entry.get("primary_form") or "Primary")
            conf = min(0.94, 0.76 + 0.08 * len(hits))
            return {
                "character_name": entry["character"],
                "form_name": form_name,
                "form_type": ftype,
                "entity_category": cat,
                "faction": entry["faction"],
                "confidence": round(conf, 3),
                "visual_summary": visual_description or f"{entry['character']} ({form_name})",
                "source": "mediawiki_and_canon_lexicon" if wiki_snip else "canon_lexicon",
            }

    # 3. Clean heuristic fallback when character is genuinely novel/unlisted
    clean_lbl = re.sub(r"\s*[—\-:]\s*(top|side|back|front|3/4|close).*$", "", raw_label or "Unknown Subject", flags=re.I).strip()
    cat = "ship" if "ship" in combined_low or "cruiser" in combined_low else ("base" if "base" in combined_low or "bridge" in combined_low else "character")
    form_name, ftype = _infer_mode_from_text(f"{raw_label} {visual_description}", category=cat)
    return {
        "character_name": clean_lbl or "Unidentified Character",
        "form_name": form_name,
        "form_type": ftype,
        "entity_category": cat,
        "faction": "",
        "confidence": 0.52,
        "visual_summary": visual_description or clean_lbl,
        "source": "heuristic_fallback",
    }


def _select_cleanest_sighting(cluster: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Select the single sharpest, highest-suitability source crop in a sighting cluster."""
    best = cluster[0]
    best_score = -1.0
    for s in cluster:
        q = float(s.get("quality_score") or 5.5)
        cp = Path(s.get("crop_path") or "")
        sharp = 0.0
        if cp.is_file():
            sh, ok = source_scout.score_frame_sharpness_and_visibility(cp)
            if ok:
                sharp = sh
        tot = 0.65 * q + 0.35 * sharp
        if tot > best_score:
            best_score = tot
            best = s
    return best


def _cluster_unknown_sightings(sightings: Sequence[Dict[str, Any]], sim_threshold: float = 0.76) -> List[List[Dict[str, Any]]]:
    """Greedy DINOv2 cosine + label-affinity clustering across multi-episode sightings."""
    clusters: List[List[Dict[str, Any]]] = []
    centroids: List[Optional[List[float]]] = []
    labels: List[str] = []

    for s in sightings:
        vec = db.parse_json_col(s.get("embedding_json"), None)
        lbl = re.sub(r"[^a-z0-9]+", " ", (s.get("label") or "").lower()).strip()
        best_idx = -1
        best_sim = -1.0
        for idx, c_vec in enumerate(centroids):
            sim = 0.0
            if isinstance(vec, list) and isinstance(c_vec, list) and len(vec) == len(c_vec) and vec:
                sim = float(embedder.cosine_similarity(vec, c_vec))
            lbl_sim = characters_service._char_name_similarity(lbl, labels[idx]) if (lbl and labels[idx]) else 0.0
            eff = max(sim, 0.92 * lbl_sim)
            if eff >= sim_threshold and eff > best_sim:
                best_sim = eff
                best_idx = idx
        if best_idx >= 0:
            clusters[best_idx].append(s)
            if centroids[best_idx] is None and isinstance(vec, list) and vec:
                centroids[best_idx] = vec
        else:
            clusters.append([s])
            centroids.append(vec if isinstance(vec, list) and vec else None)
            labels.append(lbl)

    clusters.sort(key=lambda c: len(c), reverse=True)
    return clusters


async def run_recursive_cast_convergence(
    project_id: str,
    *,
    include_series_pool: bool = True,
    max_passes: int = 3,
    min_cluster_size: int = 2,
    auto_generate_sheets: bool = True,
    use_web_search: bool = True,
    job_manager: Any = None,
    web_identifier: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """
    Autonomous 3-Pass Multi-Episode Cast Convergence Loop:
      - Pass 1: Match unreviewed sightings across all linked Series Pool episodes against known Vault forms.
      - Pass 2: Cluster recurring unknowns -> pick cleanest source crop -> Web-Search Canon ID ->
                auto-create Character + Form, stitch multi-episode Source Sheet, queue Hero + Turnaround
                Sheet buildout, and drop FYI / Escalation cards in Director Inbox.
      - Pass 3+: Re-index DINOv2 embeddings & sweep remaining sightings until coverage delta = 0.
    """
    identify_fn = web_identifier or identify_character_via_web_search

    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise KeyError(f"Project not found: {project_id}")
        series_name = characters_service.get_project_series_name(conn, project_id)
        ep_code = proj.get("episode_code") or ""
        pool_pids = [project_id]
        if include_series_pool and series_name != "Default Series":
            sibs = conn.execute(
                "SELECT id FROM projects WHERE lower(series_name) = lower(?) AND id != ?",
                (series_name, project_id),
            ).fetchall()
            pool_pids.extend([r["id"] for r in sibs])

    passes_run = 0
    total_auto_matched = 0
    auto_created_forms: List[Dict[str, Any]] = []
    queued_sheet_jobs: List[Dict[str, Any]] = []
    inbox_cards_created: List[Dict[str, Any]] = []

    for pass_num in range(1, max_passes + 1):
        passes_run = pass_num
        pass_delta = 0

        # Step A: Re-index embeddings & match unreviewed sightings against known Series Vault forms
        with db.db_conn() as conn:
            for pid_item in pool_pids:
                characters_service.reindex_project_embeddings(conn, pid_item, force=False)
            candidates, active_cast = characters_service.get_project_candidate_forms(conn, project_id)
            ph_p = ",".join("?" for _ in pool_pids)
            unrev = [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM character_sightings WHERE project_id IN ({ph_p}) AND triage_status = 'unreviewed' ORDER BY quality_score DESC, created_at ASC",
                    pool_pids,
                ).fetchall()
            ]

            for s in unrev:
                s_vec = db.parse_json_col(s.get("embedding_json"), None)
                if not isinstance(s_vec, list) or not s_vec:
                    cp = Path(s.get("crop_path") or "")
                    if cp.is_file():
                        s_vec = embedder.compute_image_embedding(cp)
                        if s_vec:
                            conn.execute(
                                "UPDATE character_sightings SET embedding_json = ? WHERE id = ?",
                                (json.dumps(s_vec), s["id"]),
                            )
                best_fid: Optional[str] = None
                best_sim = 0.0
                for cand in candidates:
                    for c_emb in cand.get("embeddings") or []:
                        if len(c_emb) == len(s_vec or []):
                            sim = float(embedder.cosine_similarity(s_vec, c_emb))
                            if sim > best_sim:
                                best_sim = sim
                                best_fid = cand["form_id"]
                if best_fid and best_sim >= 0.85:
                    conn.execute(
                        "UPDATE character_sightings SET triage_status = 'confirmed', resolved_form_id = ?, confidence = ? WHERE id = ?",
                        (best_fid, round(best_sim, 3), s["id"]),
                    )
                    cur_f = [
                        r["form_id"]
                        for r in conn.execute(
                            "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                            (s["chunk_id"],),
                        ).fetchall()
                    ]
                    if best_fid not in cur_f and len(cur_f) < 3:
                        conn.execute(
                            "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                            (s["chunk_id"], best_fid, len(cur_f) + 1),
                        )
                    total_auto_matched += 1
                    pass_delta += 1

        # Step B (on Pass 1 & 2): Cluster remaining unknowns, run Web-Search Canon ID, & build sheets
        with db.db_conn() as conn:
            ph_p = ",".join("?" for _ in pool_pids)
            rem_unknowns = [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM character_sightings WHERE project_id IN ({ph_p}) AND triage_status = 'unreviewed'",
                    pool_pids,
                ).fetchall()
            ]

        if not rem_unknowns:
            break

        clusters = _cluster_unknown_sightings(rem_unknowns)
        recurring = [c for c in clusters if len(c) >= min_cluster_size]
        if not recurring and pass_num > 1:
            break

        for cluster in recurring:
            if pass_num == max_passes:
                break
            cleanest = _select_cleanest_sighting(cluster)
            crop_p = Path(cleanest.get("crop_path") or "")
            ident = await identify_fn(
                series_name=series_name,
                episode_code=ep_code,
                cleanest_crop_path=crop_p,
                raw_label=str(cleanest.get("label") or ""),
                visual_description=str(cleanest.get("description") or ""),
                use_web_search=use_web_search,
            )
            conf = float(ident.get("confidence") or 0.0)
            char_name = str(ident.get("character_name") or "Unknown Character").strip()
            form_name = str(ident.get("form_name") or "Primary Mode").strip()
            form_type = str(ident.get("form_type") or "primary").strip()
            ecat = str(ident.get("entity_category") or "character").strip()
            faction = str(ident.get("faction") or "").strip()
            vis_sum = str(ident.get("visual_summary") or cleanest.get("description") or f"{char_name} ({form_name})").strip()

            if conf >= 0.72:
                now = db.utc_now()
                primary_src_media_id: Optional[str] = None
                with db.db_conn() as conn:
                    crow = conn.execute(
                        "SELECT id FROM characters WHERE lower(series_name) = lower(?) AND lower(name) = lower(?)",
                        (series_name, char_name),
                    ).fetchone()
                    if crow:
                        char_id = crow["id"]
                    else:
                        char_id = db.new_id("chr")
                        conn.execute(
                            """
                            INSERT INTO characters (id, series_name, entity_category, name, faction, notes, created_at, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                char_id,
                                series_name,
                                ecat,
                                char_name,
                                faction,
                                f"Auto-discovered via {ident.get('source', 'web_search')}",
                                now,
                                now,
                            ),
                        )

                    frow = conn.execute(
                        "SELECT id FROM character_forms WHERE character_id = ? AND lower(name) = lower(?)",
                        (char_id, form_name),
                    ).fetchone()
                    is_brand_new_form = frow is None
                    if frow:
                        fid = frow["id"]
                    else:
                        fid = db.new_id("frm")
                        conn.execute(
                            """
                            INSERT INTO character_forms (
                                id, character_id, name, form_type, source_description, target_description, created_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (fid, char_id, form_name, form_type, vis_sum, vis_sum, now, now),
                        )

                    # Add to Active Cast across all concurrent Series Pool projects
                    for pid_item in pool_pids:
                        conn.execute(
                            "INSERT INTO project_cast (project_id, form_id) VALUES (?, ?) ON CONFLICT DO NOTHING",
                            (pid_item, fid),
                        )

                    # Populate diverse source crops & confirm sightings
                    dst_dir = source_scout._char_storage_dir(series_name, fid) / "source"
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    seen_angles: Set[str] = set()
                    added_media: List[Dict[str, Any]] = []
                    # Put cleanest crop first!
                    ordered_cluster = [cleanest] + [s for s in cluster if s["id"] != cleanest["id"]]
                    for s in ordered_cluster:
                        conn.execute(
                            "UPDATE character_sightings SET triage_status = 'confirmed', resolved_form_id = ?, confidence = ? WHERE id = ?",
                            (fid, round(conf, 3), s["id"]),
                        )
                        cur_f = [
                            r["form_id"]
                            for r in conn.execute(
                                "SELECT form_id FROM chunk_character_forms WHERE chunk_id = ? ORDER BY slot ASC",
                                (s["chunk_id"],),
                            ).fetchall()
                        ]
                        if fid not in cur_f and len(cur_f) < 3:
                            conn.execute(
                                "INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                                (s["chunk_id"], fid, len(cur_f) + 1),
                            )
                        scp = Path(s.get("crop_path") or "")
                        ang = str(s.get("suggested_angle") or "three_quarter").lower()
                        if scp.is_file() and (ang not in seen_angles or len(added_media) < 2) and len(added_media) < 5:
                            mid = db.new_id("cmed")
                            out_png = dst_dir / f"{mid}_{ang}.png"
                            shutil.copy2(scp, out_png)
                            await asyncio.to_thread(source_cutout.extract_clean_source_cutout, out_png, out_png)
                            cut_vec = await asyncio.to_thread(embedder.compute_image_embedding, out_png)
                            is_prim = 1 if primary_src_media_id is None else 0
                            if is_prim:
                                primary_src_media_id = mid
                            conn.execute(
                                """
                                INSERT INTO character_media (
                                    id, form_id, bank, view_angle, file_path, is_primary, is_sheet,
                                    origin, source_chunk_id, embedding_json, quality_score, created_at
                                ) VALUES (?, ?, 'source', ?, ?, ?, 0, 'recursive_cast', ?, ?, ?, ?)
                                """,
                                (
                                    mid,
                                    fid,
                                    ang,
                                    str(out_png),
                                    is_prim,
                                    s["chunk_id"],
                                    json.dumps(cut_vec) if cut_vec else s.get("embedding_json"),
                                    s.get("quality_score"),
                                    now,
                                ),
                            )
                            seen_angles.add(ang)
                            added_media.append({"id": mid, "file_path": str(out_png), "view_angle": ang})

                    # Stitch Source Sheet if >= 2 crops available
                    if len(added_media) >= 2:
                        sheet_mid = db.new_id("cmed")
                        sheet_png = dst_dir / f"{sheet_mid}_source_sheet.png"
                        await asyncio.to_thread(
                            characters_service.assemble_sheet_collage,
                            added_media,
                            f"{char_name} — {form_name} (SOURCE SHEET)",
                            sheet_png,
                            subtitle=f"Auto-assembled across {len(pool_pids)} episode(s)",
                        )
                        s_vec = await asyncio.to_thread(embedder.compute_image_embedding, sheet_png)
                        conn.execute(
                            """
                            INSERT INTO character_media (
                                id, form_id, bank, view_angle, file_path, is_primary, is_sheet,
                                origin, embedding_json, created_at
                            ) VALUES (?, ?, 'source', 'turnaround_sheet', ?, 0, 1, 'recursive_cast_sheet', ?, ?)
                            """,
                            (sheet_mid, fid, str(sheet_png), json.dumps(s_vec) if s_vec else None, now),
                        )

                    has_target_hero = conn.execute(
                        "SELECT 1 FROM character_media WHERE form_id = ? AND bank = 'target' LIMIT 1",
                        (fid,),
                    ).fetchone()

                    # Drop non-blocking FYI card in Director Inbox
                    thumbs = [
                        {"label": f"Shot #{int(s['chunk_index']):04d}", "url": f"/api/v1/media/sightings/{s['id']}/crop", "kind": "image"}
                        for s in ordered_cluster[:3]
                    ]
                    fyi_card = escalation_engine.create_director_inbox_card(
                        conn,
                        project_id=project_id,
                        form_id=fid,
                        category="auto_character_fyi",
                        severity="info_fyi",
                        headline=f"Auto-Identified: {char_name} — {form_name}",
                        what_needed=f"Identified {char_name} ({form_name}) across {len(cluster)} shots and linked their character sheet automatically.",
                        options=[
                            {"id": "approve_auto_sheet", "label": "Looks Right — Keep", "recommended": True},
                        ],
                        what_happens_next="No action required unless you want to rename or tweak their turnaround views in Character Sheet Studio.",
                        thumbs=thumbs,
                        payload={"form_id": fid, "character_name": char_name, "form_name": form_name, "source": ident.get("source")},
                    )
                    inbox_cards_created.append(fyi_card)

                auto_created_forms.append(
                    {
                        "form_id": fid,
                        "character_name": char_name,
                        "form_name": form_name,
                        "sightings_linked": len(cluster),
                        "confidence": conf,
                        "source": ident.get("source"),
                        "is_new_form": is_brand_new_form,
                    }
                )
                total_auto_matched += len(cluster)
                pass_delta += len(cluster)

                # Autonomous Hero & Turnaround Sheet Generation if form has no Target Hero yet
                if auto_generate_sheets and not has_target_hero and primary_src_media_id and job_manager is not None:
                    f_cap = frontier.resolve_capability_provider("image_edit")
                    f_settings = frontier.get_frontier_settings()
                    f_usage = frontier.get_frontier_usage_summary(limit_recent=1)
                    use_nano = bool(
                        f_cap.get("available")
                        and f_cap.get("provider") == "google"
                        and not f_settings.get("strict_local_only")
                        and not f_usage.get("cap_reached")
                    )
                    hero_model = "frontier_nano_banana" if use_nano else "flux2_dev"
                    hj = await job_manager.enqueue_job(
                        project_id=project_id,
                        job_type="sheet_studio",
                        model_id=hero_model,
                        stage_label=f"Auto-Build Hero: {char_name} — {form_name}",
                        payload={
                            "sub_type": "generate_hero",
                            "form_id": fid,
                            "source_media_id": primary_src_media_id,
                            "view_angle": "three_quarter",
                            "model_id": hero_model,
                            "count": 1,
                            "auto_chain_turnaround": True,
                        },
                    )
                    queued_sheet_jobs.append(hj)

        if pass_delta == 0:
            break

    # Final Escalation Sweep: any still-unreviewed recurring clusters become crisp Tier-3 Human Decision Cards
    with db.db_conn() as conn:
        ph_p = ",".join("?" for _ in pool_pids)
        leftover = [
            dict(r)
            for r in conn.execute(
                f"SELECT * FROM character_sightings WHERE project_id IN ({ph_p}) AND triage_status = 'unreviewed'",
                pool_pids,
            ).fetchall()
        ]
        leftover_clusters = [c for c in _cluster_unknown_sightings(leftover) if len(c) >= min_cluster_size]
        for lc in leftover_clusters[:8]:
            cleanest = _select_cleanest_sighting(lc)
            ident = await identify_fn(
                series_name=series_name,
                episode_code=ep_code,
                cleanest_crop_path=Path(cleanest.get("crop_path") or ""),
                raw_label=str(cleanest.get("label") or ""),
                visual_description=str(cleanest.get("description") or ""),
                use_web_search=False,
            )
            sug_char = ident["character_name"]
            sug_form = ident["form_name"]
            thumbs = [
                {"label": f"Shot #{int(s['chunk_index']):04d}", "url": f"/api/v1/media/sightings/{s['id']}/crop", "kind": "image"}
                for s in lc[:3]
            ]
            card = escalation_engine.create_director_inbox_card(
                conn,
                project_id=project_id,
                chunk_id=cleanest["chunk_id"],
                category="new_character_id",
                severity="action_needed",
                headline=f"Unidentified Character in {len(lc)} Shots",
                what_needed=f"A recurring character ({cleanest.get('description') or cleanest.get('label') or 'unregistered design'}) appears in {len(lc)} shots and isn't in your {series_name} cast yet.",
                options=[
                    {"id": "create_character", "label": f"Name & Create Character Sheet (Suggested: {sug_char} — {sug_form})", "recommended": True},
                    {"id": "merge_existing", "label": "Match Into Existing Character...", "recommended": False},
                    {"id": "ignore_background", "label": "Background / Prop — Ignore", "recommended": False},
                ],
                what_happens_next=f"Once confirmed, Videepo will add them to your {series_name} cast and update all {len(lc)} shots.",
                thumbs=thumbs,
                payload={
                    "sighting_ids": [s["id"] for s in lc],
                    "suggested_character_name": sug_char,
                    "suggested_form_name": sug_form,
                    "suggested_form_type": ident["form_type"],
                    "entity_category": ident["entity_category"],
                    "visual_summary": ident["visual_summary"],
                },
            )
            inbox_cards_created.append(card)

    return {
        "series_name": series_name,
        "series_pool_projects": pool_pids,
        "passes_run": passes_run,
        "auto_matched_sightings": total_auto_matched,
        "auto_created_forms": auto_created_forms,
        "queued_sheet_jobs": [j["id"] for j in queued_sheet_jobs],
        "inbox_cards_created": len(inbox_cards_created),
        "remaining_unreviewed": len(leftover),
    }
