from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import httpx
import numpy as np

from . import characters_service, config, db, intro_matcher, media, vision

CREDIT_KEYWORDS: Tuple[str, ...] = (
    "executive producer",
    "produced by",
    "co-producer",
    "supervising producer",
    "written by",
    "story editor",
    "directed by",
    "voice director",
    "voice cast",
    "voices",
    "starring",
    "music by",
    "theme by",
    "animation director",
    "computer animation",
    "production studio",
    "all rights reserved",
    "copyright",
    "end credits",
    "closing credits",
    "credits roll",
)


def _load_custom_series_lexicons() -> Dict[str, Tuple[str, ...]]:
    """Load optional user-defined series signature lexicons from `DATA_ROOT / series_lexicons.json`."""
    p = config.DATA_ROOT / "series_lexicons.json"
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {
                str(k): tuple(str(x).lower() for x in v if isinstance(x, str))
                for k, v in raw.items()
                if isinstance(v, list)
            }
    except Exception:
        pass
    return {}


# Optional signature lexicons (empty out-of-the-box; user-extensible via data/series_lexicons.json)
KNOWN_SERIES_LEXICONS: Dict[str, Tuple[str, ...]] = _load_custom_series_lexicons()

_EP_PATTERNS: Tuple[re.Pattern[str], ...] = (
    # S01E02 / s1e2 / S01.E02 / S01_E02
    re.compile(r"(?P<show>.*?)\b[Ss](?P<season>\d{1,2})[\s._-]*[Ee](?:p)?(?P<episode>\d{1,3})\b(?P<tail>.*)"),
    # 1x02 / 01x02
    re.compile(r"(?P<show>.*?)\b(?P<season>\d{1,2})x(?P<episode>\d{2,3})\b(?P<tail>.*)"),
    # Season 1 Episode 2
    re.compile(
        r"(?P<show>.*?)\bSeason[\s._-]*(?P<season>\d{1,2})[\s._,-]*Episode[\s._-]*(?P<episode>\d{1,3})\b(?P<tail>.*)",
        re.IGNORECASE,
    ),
    # Episode 02 / Ep. 2
    re.compile(r"(?P<show>.*?)\b(?:Episode|Ep\.?)[\s._-]*(?P<episode>\d{1,3})\b(?P<tail>.*)", re.IGNORECASE),
)


def _clean_title_tokens(raw: str) -> str:
    s = re.sub(r"\.[A-Za-z0-9]{2,4}$", "", raw or "")
    s = re.sub(r"\[[^\]]*\]|\([^)]*(?:1080p|720p|480p|dvd|bluray|x264|x265|hevc|aac|remux)[^)]*\)", " ", s, flags=re.I)
    s = re.sub(r"\b(?:1080p|720p|480p|4k|uhd|webrip|web-dl|bluray|dvdrip|x264|x265|h264|hevc|aac|ac3|10bit)\b.*", " ", s, flags=re.I)
    s = s.replace("_", " ").replace(".", " ")
    s = re.sub(r"^[\s\-–—:]+|[\s\-–—:]+$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_filename_episode_tokens(text: str) -> Dict[str, Any]:
    """Extract `{series_hint, season_num, episode_num, episode_code, episode_title}` from a filename or project title."""
    cleaned_input = (text or "").strip()
    if not cleaned_input:
        return {
            "series_hint": "",
            "season_num": None,
            "episode_num": None,
            "episode_code": "",
            "episode_title": "",
        }

    for pat in _EP_PATTERNS:
        m = pat.search(cleaned_input)
        if not m:
            continue
        gd = m.groupdict()
        season = int(gd["season"]) if gd.get("season") is not None else 1
        episode = int(gd["episode"]) if gd.get("episode") is not None else None
        show_hint = _clean_title_tokens(gd.get("show") or "")
        tail_title = _clean_title_tokens(gd.get("tail") or "")
        code = f"S{season:02d}E{episode:02d}" if (season is not None and episode is not None) else ""
        return {
            "series_hint": show_hint,
            "season_num": season,
            "episode_num": episode,
            "episode_code": code,
            "episode_title": tail_title,
        }

    return {
        "series_hint": "",
        "season_num": None,
        "episode_num": None,
        "episode_code": "",
        "episode_title": "",
    }


def _series_vault_dir(series_name: str) -> Path:
    slug = "".join(ch if ch.isalnum() else "_" for ch in (series_name or "default_series").lower()).strip("_") or "default_series"
    d = config.PROJECTS_DIR / "_character_vault" / slug
    d.mkdir(parents=True, exist_ok=True)
    return d


def _match_series_from_corpus(conn, corpus_text: str) -> Tuple[Optional[str], float, List[str]]:
    """
    Score candidate series against filename + transcript + container metadata using:
      1) Existing registered Series Vault character/ship/base names
      2) Built-in series lexicons (`KNOWN_SERIES_LEXICONS`)
    """
    low = (corpus_text or "").lower()
    if not low.strip():
        return None, 0.0, []

    scores: Dict[str, float] = {}
    matched_terms: Dict[str, List[str]] = {}

    # 1. Score against existing Series Vault entities
    rows = conn.execute(
        "SELECT series_name, name, faction FROM characters WHERE series_name != 'Default Series'"
    ).fetchall()
    by_series: Dict[str, List[str]] = {}
    for r in rows:
        sn = (r["series_name"] or "").strip()
        if not sn:
            continue
        by_series.setdefault(sn, []).append((r["name"] or "").strip())
        if (r["faction"] or "").strip():
            by_series[sn].append((r["faction"] or "").strip())

    for sname, terms in by_series.items():
        sc = 0.0
        hits: List[str] = []
        if sname.lower() in low:
            sc += 4.0
            hits.append(sname)
        for term in set(terms):
            t_low = term.lower()
            if len(t_low) >= 4 and t_low in low:
                sc += 1.5
                hits.append(term)
        if sc > 0:
            scores[sname] = scores.get(sname, 0.0) + sc
            matched_terms.setdefault(sname, []).extend(hits)

    # 2. Score against built-in series lexicons
    for sname, lex in KNOWN_SERIES_LEXICONS.items():
        sc = 0.0
        hits = []
        for tok in lex:
            if tok in low:
                weight = 3.5 if tok == sname.lower() else 1.25
                sc += weight
                hits.append(tok)
        if sc > 0:
            scores[sname] = max(scores.get(sname, 0.0), sc)
            for h in hits:
                if h not in matched_terms.setdefault(sname, []):
                    matched_terms[sname].append(h)

    if not scores:
        return None, 0.0, []

    best_series, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score < 2.2:
        return None, 0.0, []
    conf = round(min(0.99, 0.45 + best_score * 0.08), 3)
    return best_series, conf, matched_terms.get(best_series, [])[:8]


async def _ocr_title_card_with_vlm(
    frame_paths: Sequence[Path],
    vision_url: str,
    vision_model: str,
) -> Dict[str, Any]:
    """Optional lightweight VLM title-card OCR on 1-2 early episode frames when Vision server is already awake."""
    valid = [p for p in frame_paths if p and p.is_file()][:2]
    if not valid:
        return {}
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            h = await client.get(f"{vision_url.rstrip('/')}/health")
            if h.status_code >= 400:
                return {}
    except Exception:
        return {}

    content_blocks: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Inspect these opening title-card frame(s) of a TV episode. "
                "Read any visible show logo, episode title text, or 'Written by' title card. "
                'Return STRICT JSON ONLY: {"series_name": "", "episode_title": "", "season_num": null, "episode_num": null}'
            ),
        }
    ]
    for fp in valid:
        b64 = vision._encode_image_b64(fp, 768, 84)
        content_blocks.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            resp = await client.post(
                f"{vision_url.rstrip('/')}/v1/chat/completions",
                json={
                    "model": vision_model,
                    "temperature": 0.0,
                    "max_tokens": 220,
                    "messages": [{"role": "user", "content": content_blocks}],
                },
            )
            resp.raise_for_status()
            raw = (((resp.json().get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
            s = raw.find("{")
            e = raw.rfind("}")
            if s >= 0 and e > s:
                return json.loads(raw[s : e + 1])
    except Exception:
        pass
    return {}


def infer_episode_identity_sync(
    conn,
    project_id: str,
    ocr_hint: Optional[Dict[str, Any]] = None,
    sync_series_cast: bool = True,
) -> Dict[str, Any]:
    """
    Combine project name, source filename, container tags, Whisper transcript, and Series Vault
    lexicons to infer `{series_name, season_num, episode_num, episode_code, episode_title}`,
    bind the project to the Series Pool, and inherit established Active Cast & Style Profile.
    """
    proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
    if not proj:
        raise KeyError(f"Project not found: {project_id}")

    src_path_str = proj.get("source_video_path") or ""
    src_name = Path(src_path_str).name if src_path_str else ""
    parent_folder = Path(src_path_str).parent.name if src_path_str else ""
    meta = db.parse_json_col(proj.get("source_meta_json"), {})

    # 1. Tokenize filename first, then project name
    parsed_file = parse_filename_episode_tokens(src_name)
    parsed_proj = parse_filename_episode_tokens(proj.get("name") or "")
    parsed_folder = parse_filename_episode_tokens(parent_folder)

    season_num = (
        proj.get("season_num")
        or parsed_file["season_num"]
        or parsed_proj["season_num"]
        or parsed_folder["season_num"]
        or (ocr_hint or {}).get("season_num")
    )
    episode_num = (
        proj.get("episode_num")
        or parsed_file["episode_num"]
        or parsed_proj["episode_num"]
        or (ocr_hint or {}).get("episode_num")
    )
    if episode_num is not None and season_num is None:
        season_num = 1

    episode_code = (
        f"S{int(season_num):02d}E{int(episode_num):02d}"
        if (season_num is not None and episode_num is not None)
        else (proj.get("episode_code") or "")
    )
    episode_title = (
        (proj.get("episode_title") or "").strip()
        or parsed_file["episode_title"]
        or parsed_proj["episode_title"]
        or str((ocr_hint or {}).get("episode_title") or "").strip()
    )

    # 2. Gather Whisper dialogue & chunk dialogue for series identification
    tr_row = conn.execute(
        "SELECT full_text FROM project_transcripts WHERE project_id = ?",
        (project_id,),
    ).fetchone()
    transcript_text = (tr_row["full_text"] if tr_row else "") or ""
    if not transcript_text:
        d_rows = conn.execute(
            "SELECT dialogue_text FROM chunks WHERE project_id = ? AND dialogue_text != '' LIMIT 80",
            (project_id,),
        ).fetchall()
        transcript_text = " ".join(r["dialogue_text"] for r in d_rows)

    corpus = " | ".join(
        filter(
            None,
            [
                proj.get("name") or "",
                src_name,
                parent_folder,
                json.dumps(meta),
                transcript_text[:12000],
                str((ocr_hint or {}).get("series_name") or ""),
            ],
        )
    )
    matched_series, confidence, evidence_terms = _match_series_from_corpus(conn, corpus)

    cur_series = (proj.get("series_name") or "").strip()
    if cur_series and cur_series != "Default Series":
        final_series = cur_series
    elif matched_series:
        final_series = matched_series
    elif parsed_file["series_hint"]:
        final_series = parsed_file["series_hint"]
    elif parsed_proj["series_hint"]:
        final_series = parsed_proj["series_hint"]
    else:
        final_series = cur_series or "Default Series"

    # Ensure style profile + unsplit project efficiency settings inheritance from Series Pool
    style_id = characters_service.ensure_default_style_profile(conn, final_series, project_id=project_id)
    inherited_max_frames: Optional[int] = None
    inherited_pipeline_cfg: Optional[Dict[str, Any]] = None
    if final_series != "Default Series":
        sib = conn.execute(
            """
            SELECT active_style_profile_id, max_chunk_frames, pipeline_config_json
            FROM projects
            WHERE lower(series_name) = lower(?) AND id != ?
            ORDER BY updated_at DESC LIMIT 1
            """,
            (final_series, project_id),
        ).fetchone()
        if sib:
            if sib["active_style_profile_id"]:
                style_id = sib["active_style_profile_id"]
            cur_chunks = int(conn.execute("SELECT COUNT(*) FROM chunks WHERE project_id = ?", (project_id,)).fetchone()[0])
            sib_max_f = int(sib["max_chunk_frames"] or 0)
            if cur_chunks == 0 and sib_max_f > int(proj.get("max_chunk_frames") or 81):
                inherited_max_frames = sib_max_f
            cur_pcfg = db.parse_json_col(proj.get("pipeline_config_json"), {})
            sib_pcfg = db.parse_json_col(sib["pipeline_config_json"], {})
            if not cur_pcfg and isinstance(sib_pcfg, dict) and sib_pcfg:
                cleaned_pcfg = {k: v for k, v in sib_pcfg.items() if k != "imported_from"}
                if cleaned_pcfg:
                    inherited_pipeline_cfg = cleaned_pcfg

    # Inherit established Active Cast from sibling episodes in the Series Pool
    inherited_cast_count = 0
    if sync_series_cast and final_series != "Default Series":
        cast_forms = conn.execute(
            """
            SELECT DISTINCT cf.id AS form_id
            FROM character_forms cf
            JOIN characters c ON c.id = cf.character_id
            LEFT JOIN project_cast pc ON pc.form_id = cf.id
            WHERE lower(c.series_name) = lower(?)
              AND (
                pc.project_id IS NOT NULL
                OR EXISTS (SELECT 1 FROM character_media cm WHERE cm.form_id = cf.id)
              )
            """,
            (final_series,),
        ).fetchall()
        for fr in cast_forms:
            res = conn.execute(
                "INSERT INTO project_cast (project_id, form_id) VALUES (?, ?) ON CONFLICT DO NOTHING",
                (project_id, fr["form_id"]),
            )
            if res.rowcount > 0:
                inherited_cast_count += 1

    summary = {
        "series_name": final_series,
        "season_num": int(season_num) if season_num is not None else None,
        "episode_num": int(episode_num) if episode_num is not None else None,
        "episode_code": episode_code,
        "episode_title": episode_title,
        "confidence": confidence if matched_series else (0.85 if final_series != "Default Series" else 0.0),
        "evidence_terms": evidence_terms,
        "active_style_profile_id": style_id,
        "inherited_cast_forms": inherited_cast_count,
        "inherited_max_chunk_frames": inherited_max_frames,
        "inherited_pipeline_config": bool(inherited_pipeline_cfg),
        "analyzed_at": db.utc_now(),
    }

    conn.execute(
        """
        UPDATE projects
        SET series_name = ?,
            season_num = ?,
            episode_num = ?,
            episode_code = ?,
            episode_title = ?,
            active_style_profile_id = ?,
            max_chunk_frames = COALESCE(?, max_chunk_frames),
            pipeline_config_json = COALESCE(?, pipeline_config_json),
            intake_summary_json = ?,
            updated_at = ?
        WHERE id = ?
        """,
        (
            final_series,
            summary["season_num"],
            summary["episode_num"],
            episode_code,
            episode_title,
            style_id,
            inherited_max_frames,
            json.dumps(inherited_pipeline_cfg) if inherited_pipeline_cfg else None,
            json.dumps(summary),
            db.utc_now(),
            project_id,
        ),
    )
    return summary


def get_series_pool_summary(conn, project_id: str) -> Dict[str, Any]:
    """Return linked concurrent episodes sharing the same `series_name` + available Season Master Intros."""
    prow = conn.execute("SELECT id, name, series_name, season_num FROM projects WHERE id = ?", (project_id,)).fetchone()
    if not prow:
        raise KeyError(f"Project not found: {project_id}")
    sname = (prow["series_name"] or "").strip() or "Default Series"

    if sname == "Default Series":
        ep_rows = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchall()
    else:
        ep_rows = conn.execute(
            """
            SELECT * FROM projects
            WHERE lower(series_name) = lower(?)
            ORDER BY COALESCE(season_num, 1) ASC, COALESCE(episode_num, 999) ASC, created_at ASC
            """,
            (sname,),
        ).fetchall()

    episodes: List[Dict[str, Any]] = []
    for er in ep_rows:
        epid = er["id"]
        st = conn.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM chunks WHERE project_id = ?) AS chunk_count,
                (SELECT COUNT(DISTINCT c.id) FROM chunks c JOIN video_takes vt ON vt.chunk_id = c.id AND vt.is_active = 1 WHERE c.project_id = ?) AS videos_done,
                (SELECT COUNT(*) FROM chunks WHERE project_id = ? AND processing_policy = 'passthrough_credits') AS credits_chunks,
                (SELECT COUNT(*) FROM chunks WHERE project_id = ? AND processing_policy = 'reuse_master_intro') AS reused_intro_chunks
            """,
            (epid, epid, epid, epid),
        ).fetchone()
        episodes.append(
            {
                "project_id": epid,
                "name": er["name"],
                "episode_code": er["episode_code"] or "",
                "episode_title": er["episode_title"] or "",
                "season_num": er["season_num"],
                "episode_num": er["episode_num"],
                "is_current": epid == project_id,
                "chunk_count": int(st["chunk_count"] or 0),
                "videos_done": int(st["videos_done"] or 0),
                "credits_chunks": int(st["credits_chunks"] or 0),
                "reused_intro_chunks": int(st["reused_intro_chunks"] or 0),
            }
        )

    intros = list_series_intros(conn, sname)
    return {
        "series_name": sname,
        "linked_episode_count": len(episodes),
        "episodes": episodes,
        "master_intros": intros,
    }


def _score_chunk_credits_visuals(clip_path: Optional[Path], kf_path: Optional[Path]) -> Dict[str, Any]:
    """
    Fast CPU computer-vision detector for End Credits:
      1. Steady vertical/horizontal text-scroll optical flow across sampled frames
      2. High-contrast text strokes over dark/flat credit slate backdrop
    """
    frames_gray: List[np.ndarray] = []
    if clip_path and clip_path.is_file():
        cap = cv2.VideoCapture(str(clip_path))
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total >= 2:
                n_samp = min(8, total)
                idxs = [int(round(x)) for x in np.linspace(0, total - 1, n_samp)]
                for fidx in idxs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                    ok, bgr = cap.read()
                    if ok and bgr is not None:
                        small = cv2.resize(bgr, (192, 144), interpolation=cv2.INTER_AREA)
                        frames_gray.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        finally:
            cap.release()

    if not frames_gray and kf_path and kf_path.is_file():
        arr = np.fromfile(str(kf_path), dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            small = cv2.resize(bgr, (192, 144), interpolation=cv2.INTER_AREA)
            frames_gray.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))

    if not frames_gray:
        return {"scroll_score": 0.0, "slate_score": 0.0, "visual_score": 0.0}

    # 1. Slate / high-contrast text-on-dark-field score
    slate_scores: List[float] = []
    for g in frames_gray:
        dark_frac = float(np.mean(g < 38))
        bright_frac = float(np.mean(g > 165))
        gx = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = float(np.hypot(gx, gy).mean())
        # Credits slates have dominant dark background (>=58%), crisp bright letters (0.5%-28%), and sharp letter edges
        if dark_frac >= 0.58 and 0.004 <= bright_frac <= 0.30 and edge_mag >= 6.5:
            s = min(1.0, 0.55 + (dark_frac - 0.58) * 0.9 + min(0.25, edge_mag / 80.0))
            slate_scores.append(s)
        else:
            slate_scores.append(0.0)
    slate_score = float(np.mean(slate_scores)) if slate_scores else 0.0

    # 2. Vertical / horizontal constant credit-scroll optical flow score
    scroll_score = 0.0
    if len(frames_gray) >= 3:
        vys: List[float] = []
        vxs: List[float] = []
        for a, b in zip(frames_gray[:-1], frames_gray[1:]):
            flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 2, 13, 2, 5, 1.1, 0)
            # Measure flow specifically on active edge/text pixels so static black background doesn't dilute mean flow
            active_mask = (a > 48) | (b > 48)
            if int(np.sum(active_mask)) < 25:
                continue
            vx_med = float(np.median(flow[:, :, 0][active_mask]))
            vy_med = float(np.median(flow[:, :, 1][active_mask]))
            vxs.append(vx_med)
            vys.append(vy_med)
        if len(vys) >= 2:
            arr_vy = np.asarray(vys, dtype=np.float32)
            arr_vx = np.asarray(vxs, dtype=np.float32)
            mean_vy = float(np.mean(arr_vy))
            mean_vx = float(np.mean(arr_vx))
            upward_frac = float(np.mean(arr_vy < -0.25))
            horiz_frac = float(np.mean(np.abs(arr_vx) > 0.35))
            if upward_frac >= 0.65 and abs(mean_vy) > 1.4 * abs(mean_vx):
                scroll_score = min(1.0, 0.72 + min(0.28, abs(mean_vy) / 6.0))
            elif horiz_frac >= 0.70 and abs(mean_vx) > 1.8 * abs(mean_vy) and slate_score >= 0.4:
                scroll_score = 0.68

    visual_score = round(max(scroll_score, slate_score * 0.88, 0.6 * scroll_score + 0.5 * slate_score), 3)
    return {
        "scroll_score": round(scroll_score, 3),
        "slate_score": round(slate_score, 3),
        "visual_score": min(1.0, visual_score),
    }


def detect_end_credits_chunks(
    conn,
    project_id: str,
    *,
    auto_apply: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Detect End Credits chunks in the trailing tail of an episode using:
      1) Optical-flow vertical/horizontal scroll & dark-slate text geometry
      2) Credit role keywords in scene analysis / OCR / transcript
      3) Dialogue-absence / outro acoustic profile
    Marks detected chunks with `processing_policy = 'passthrough_credits'` ($0 / 0s GPU cost).
    """
    rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT c.*, ca.scene_description, ca.scene_type
            FROM chunks c
            LEFT JOIN chunk_analyses ca ON ca.chunk_id = c.id
            WHERE c.project_id = ?
            ORDER BY c.chunk_index ASC
            """,
            (project_id,),
        ).fetchall()
    ]
    if len(rows) < 2:
        return {"detected_chunk_ids": [], "detected_indices": [], "applied_count": 0}

    total_dur = max(float(rows[-1]["end_sec"] or 0.0), sum(float(r["duration_sec"] or 0.0) for r in rows), 1.0)
    tail_start_time = total_dur * 0.78
    min_tail_count = max(1, min(16, int(round(len(rows) * 0.28))))
    tail_cutoff_pos = max(1, len(rows) - min_tail_count)

    candidates = [
        r for i, r in enumerate(rows)
        if i >= tail_cutoff_pos or float(r.get("start_sec") or 0.0) >= tail_start_time
    ]

    scored: List[Tuple[Dict[str, Any], float, str]] = []
    for ch in candidates:
        clip_p = Path(ch.get("source_clip_av_path") or ch.get("source_clip_raw_path") or "")
        kf_p = Path(ch.get("source_keyframe_path") or "")
        vis = _score_chunk_credits_visuals(
            clip_p if clip_p.is_file() else None,
            kf_p if kf_p.is_file() else None,
        )

        text_blob = " ".join(
            [
                str(ch.get("scene_description") or ""),
                str(ch.get("style_prompt_override") or ""),
                str(ch.get("video_prompt_override") or ""),
                str(ch.get("dialogue_text") or ""),
            ]
        ).lower()
        kw_hits = [kw for kw in CREDIT_KEYWORDS if kw in text_blob]
        kw_score = min(1.0, len(kw_hits) * 0.55)

        dialogue = str(ch.get("dialogue_text") or "").strip()
        no_dialogue_bonus = 0.12 if not dialogue else 0.0

        combined = min(1.0, max(kw_score, vis["visual_score"] + no_dialogue_bonus, 0.55 * vis["visual_score"] + 0.65 * kw_score))
        reasons: List[str] = []
        if vis["scroll_score"] >= 0.6:
            reasons.append("scrolling credits motion")
        elif vis["slate_score"] >= 0.55:
            reasons.append("high-contrast credit slate")
        if kw_hits:
            reasons.append(f"credit text ({kw_hits[0]})")
        if not dialogue and combined >= 0.58:
            reasons.append("outro audio")
        scored.append((ch, round(combined, 3), ", ".join(reasons) or "closing credits tail"))

    # Walk backward from the end of the episode to isolate ONLY the contiguous trailing credits suffix
    # (allows at most a 1-chunk silent logo/fade bridge; never jumps backward across story shots).
    flagged_ids: List[str] = []
    flagged_indices: List[int] = []
    reason_by_id: Dict[str, str] = {}

    trailing_hits: List[Tuple[Dict[str, Any], float, str]] = []
    seen_strong = False
    n_scored = len(scored)
    for pos in range(n_scored - 1, -1, -1):
        ch, sc, rsn = scored[pos]
        has_dlg = bool(str(ch.get("dialogue_text") or "").strip())
        prev_strong = pos > 0 and scored[pos - 1][1] >= 0.60
        if not seen_strong:
            if sc >= 0.60:
                seen_strong = True
                trailing_hits.append((ch, sc, rsn))
            elif pos == n_scored - 1 and not has_dlg and prev_strong:
                # Allow 1 brief silent studio-logo bumper on the very final chunk
                trailing_hits.append((ch, sc, rsn))
            else:
                trailing_hits.clear()
                break
        else:
            if sc >= 0.54 or (not has_dlg and prev_strong):
                trailing_hits.append((ch, sc, rsn))
            else:
                break

    if seen_strong and trailing_hits:
        trailing_hits.reverse()
        for ch, sc, rsn in trailing_hits:
            flagged_ids.append(ch["id"])
            flagged_indices.append(int(ch["chunk_index"]))
            reason_by_id[ch["id"]] = f"End Credits — Pure Passthrough ({rsn})"

    applied = 0
    if auto_apply:
        flagged_set = set(flagged_ids)
        # Reset any stale auto-detected credits chunk outside the contiguous trailing block
        stale_rows = conn.execute(
            "SELECT id FROM chunks WHERE project_id = ? AND processing_policy = 'passthrough_credits' AND COALESCE(policy_reason, '') LIKE 'End Credits — Pure Passthrough%'",
            (project_id,),
        ).fetchall()
        for sr in stale_rows:
            if sr["id"] not in flagged_set:
                conn.execute(
                    "UPDATE chunks SET processing_policy = 'render', policy_reason = '' WHERE id = ?",
                    (sr["id"],),
                )
        for cid in flagged_ids:
            cur = conn.execute(
                "SELECT processing_policy FROM chunks WHERE id = ?",
                (cid,),
            ).fetchone()
            cur_pol = (cur["processing_policy"] if cur else "render") or "render"
            if not force and cur_pol not in ("render", "passthrough_credits"):
                continue
            conn.execute(
                "UPDATE chunks SET processing_policy = 'passthrough_credits', policy_reason = ? WHERE id = ?",
                (reason_by_id[cid], cid),
            )
            applied += 1

    return {
        "detected_chunk_ids": flagged_ids,
        "detected_indices": flagged_indices,
        "applied_count": applied,
    }


def list_series_intros(conn, series_name: str) -> List[Dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT * FROM series_intros
        WHERE lower(series_name) = lower(?)
        ORDER BY is_default DESC, season_num ASC, created_at DESC
        """,
        ((series_name or "").strip() or "Default Series",),
    ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["is_default"] = bool(d.get("is_default", 0))
        d["source_chunk_indices"] = db.parse_json_col(d.pop("source_chunk_indices_json", "[]"), [])
        d["file_exists"] = bool(d.get("file_path") and Path(d["file_path"]).is_file())
        out.append(d)
    return out


def publish_season_master_intro(
    project_id: str,
    chunk_ids: Sequence[str],
    *,
    season_num: Optional[int] = None,
    name: Optional[str] = None,
    allow_source_fallback: bool = False,
) -> Dict[str, Any]:
    """
    Export approved Episode Intro chunks into a standalone, broadcast-tagged reusable
    Season Master Intro MP4 (`_character_vault/<series>/intros/sXX_master_intro_<id>.mp4`)
    paired with a per-shot LAB+Sobel visual signature bundle for automatic zero-GPU
    splicing across all subsequent episodes of that season.
    """
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise KeyError(f"Project not found: {project_id}")
        series_name = characters_service.get_project_series_name(conn, project_id)
        eff_season = int(season_num or proj.get("season_num") or 1)

        clean_ids = [str(c).strip() for c in dict.fromkeys(chunk_ids) if str(c).strip()]
        if not clean_ids:
            raise ValueError("Select at least one intro chunk to publish.")
        ph = ",".join("?" for _ in clean_ids)
        c_rows = [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT c.*,
                       (SELECT vt.file_path FROM video_takes vt WHERE vt.chunk_id = c.id AND vt.is_active = 1 ORDER BY vt.version DESC LIMIT 1) AS active_vid_path
                FROM chunks c
                WHERE c.project_id = ? AND c.id IN ({ph})
                ORDER BY c.chunk_index ASC
                """,
                [project_id, *clean_ids],
            ).fetchall()
        ]
        if not c_rows:
            raise ValueError("No matching chunks found in this project.")

    clip_inputs: List[Path] = []
    shot_sigs: List[Dict[str, Any]] = []
    running_offset_sec = 0.0
    total_frames = 0
    indices: List[int] = []

    for ch in c_rows:
        ren_p = Path(ch["active_vid_path"]) if ch.get("active_vid_path") else None
        src_p = Path(ch.get("source_clip_av_path") or ch.get("source_clip_raw_path") or "")
        if ren_p and ren_p.is_file():
            chosen = ren_p
        elif allow_source_fallback and src_p.is_file():
            chosen = src_p
        else:
            raise ValueError(
                f"Intro chunk #{int(ch['chunk_index']):04d} does not have an active rendered video take yet."
            )
        clip_inputs.append(chosen)
        indices.append(int(ch["chunk_index"]))
        dur = float(ch.get("duration_sec") or 0.0)
        fcount = int(ch.get("original_frame_count") or 0)
        total_frames += fcount

        sig_src = src_p if src_p.is_file() else chosen
        sig = intro_matcher.extract_clip_signature(sig_src, cache_dir=None, step=2)
        if sig is not None:
            shot_sigs.append(
                {
                    "chunk_index": int(ch["chunk_index"]),
                    "offset_sec": round(running_offset_sec, 4),
                    "duration_sec": round(dur, 4),
                    "frame_count": fcount,
                    "lab_norm": sig["lab_norm"],
                    "edge_norm": sig["edge_norm"],
                    "luma_std": sig["luma_std"],
                    "edge_energy": sig["edge_energy"],
                }
            )
        running_offset_sec += dur

    intro_id = db.new_id("intr")
    intros_dir = _series_vault_dir(series_name) / "intros"
    intros_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = intros_dir / f"s{eff_season:02d}_master_intro_{intro_id}.mp4"
    sig_npz = intros_dir / f"s{eff_season:02d}_master_intro_{intro_id}_sig.npz"

    # Concatenate intro takes cleanly at target resolution & fps
    target_w = int(proj.get("width") or 960)
    target_h = int(proj.get("height") or 720)
    target_fps = float(proj.get("effective_fps") or 16.0)
    ffmpeg = media.find_ffmpeg()

    concat_list = intros_dir / f"{intro_id}_concat.txt"
    norm_parts: List[Path] = []
    try:
        for i, cp in enumerate(clip_inputs):
            part_mp4 = intros_dir / f"{intro_id}_part_{i:03d}.mp4"
            has_a = media.has_audio_stream(cp)
            vf = (
                f"fps={target_fps:.6f},"
                f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
                f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2"
            )
            cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(cp)]
            if not has_a:
                cmd.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"])
                cmd.extend(["-map", "0:v:0", "-map", "1:a:0", "-shortest"])
            else:
                cmd.extend(["-map", "0:v:0", "-map", "0:a:0"])
            cmd.extend(
                [
                    "-vf",
                    vf,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "16",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-b:a",
                    "192k",
                    str(part_mp4),
                ]
            )
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg master intro part encode failed: {proc.stderr}")
            norm_parts.append(part_mp4)

        lines = [f"file '{p.resolve().as_posix()}'" for p in norm_parts]
        concat_list.write_text("\n".join(lines), encoding="utf-8")
        tmp_out = out_mp4.with_suffix(".tmp.mp4")
        c_cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(tmp_out),
        ]
        proc2 = subprocess.run(c_cmd, capture_output=True, text=True, check=False)
        if proc2.returncode != 0:
            tmp_out.unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg master intro concat failed: {proc2.stderr}")
        tmp_out.replace(out_mp4)
    finally:
        concat_list.unlink(missing_ok=True)
        for p in norm_parts:
            p.unlink(missing_ok=True)

    # Save signature bundle
    npz_dict: Dict[str, Any] = {
        "meta_json": np.array(
            json.dumps(
                [
                    {
                        "idx": i,
                        "chunk_index": s["chunk_index"],
                        "offset_sec": s["offset_sec"],
                        "duration_sec": s["duration_sec"],
                        "frame_count": s["frame_count"],
                    }
                    for i, s in enumerate(shot_sigs)
                ]
            )
        )
    }
    for i, s in enumerate(shot_sigs):
        npz_dict[f"lab_{i}"] = s["lab_norm"].astype(np.float16)
        npz_dict[f"edge_{i}"] = s["edge_norm"].astype(np.float16)
        npz_dict[f"luma_{i}"] = s["luma_std"].astype(np.float32)
        npz_dict[f"ener_{i}"] = s["edge_energy"].astype(np.float32)
    np.savez_compressed(sig_npz, **npz_dict)

    intro_title = (name or "").strip() or f"{series_name} — Season {eff_season} Master Intro"
    now = db.utc_now()
    with db.db_conn() as conn:
        conn.execute(
            "UPDATE series_intros SET is_default = 0, updated_at = ? WHERE lower(series_name) = lower(?) AND season_num = ?",
            (now, series_name, eff_season),
        )
        conn.execute(
            """
            INSERT INTO series_intros (
                id, series_name, season_num, name, file_path, signature_path,
                duration_sec, frame_count, source_project_id, source_chunk_indices_json,
                is_default, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                intro_id,
                series_name,
                eff_season,
                intro_title,
                str(out_mp4),
                str(sig_npz),
                round(running_offset_sec, 3),
                total_frames,
                project_id,
                json.dumps(indices),
                now,
                now,
            ),
        )
        saved = dict(conn.execute("SELECT * FROM series_intros WHERE id = ?", (intro_id,)).fetchone())

    saved["is_default"] = True
    saved["source_chunk_indices"] = indices
    saved["file_exists"] = out_mp4.is_file()
    return saved


def _score_signature_pair(sig_a: Dict[str, np.ndarray], sig_b: Dict[str, np.ndarray]) -> float:
    Ta = int(sig_a["lab_norm"].shape[0])
    Tb = int(sig_b["lab_norm"].shape[0])
    if Ta <= 0 or Tb <= 0:
        return 0.0
    # Resample B onto A's timeline so slight shot-detector cut jitter still scores ~0.90+
    idx_b = np.clip(np.round(np.linspace(0, Tb - 1, Ta)).astype(int), 0, Tb - 1)
    lab_cos = float(np.sum(sig_a["lab_norm"] * sig_b["lab_norm"][idx_b], axis=1).mean())
    edge_cos = float(np.sum(sig_a["edge_norm"] * sig_b["edge_norm"][idx_b], axis=1).mean())
    pen = intro_matcher._detail_penalty(
        sig_a["luma_std"],
        sig_a["edge_energy"],
        sig_b["luma_std"][idx_b],
        sig_b["edge_energy"][idx_b],
    )
    return float(max(0.0, min(1.0, (0.58 * max(0.0, lab_cos) + 0.42 * max(0.0, edge_cos)) * pen)))


def match_and_apply_master_intro(
    project_id: str,
    *,
    master_intro_id: Optional[str] = None,
    min_score: float = 0.70,
    materialize_takes: bool = True,
) -> Dict[str, Any]:
    """
    Locate a published Season Master Intro anywhere in the first 60% of a target episode
    (handling arbitrary cold opens), tag matched chunks as `reuse_master_intro` (skipping GPU render),
    and materialize frame-accurate spliced `video_takes` preserving the target episode's master audio.
    """
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            raise KeyError(f"Project not found: {project_id}")
        series_name = characters_service.get_project_series_name(conn, project_id)
        eff_season = int(proj.get("season_num") or 1)

        if master_intro_id:
            irow = conn.execute("SELECT * FROM series_intros WHERE id = ?", (master_intro_id,)).fetchone()
        else:
            irow = conn.execute(
                """
                SELECT * FROM series_intros
                WHERE lower(series_name) = lower(?) AND season_num = ?
                ORDER BY is_default DESC, created_at DESC LIMIT 1
                """,
                (series_name, eff_season),
            ).fetchone()
            if not irow:
                irow = conn.execute(
                    """
                    SELECT * FROM series_intros
                    WHERE lower(series_name) = lower(?)
                    ORDER BY is_default DESC, created_at DESC LIMIT 1
                    """,
                    (series_name,),
                ).fetchone()

        if not irow:
            return {"matched": False, "reason": "No Season Master Intro published for this series yet.", "matched_chunk_ids": []}

        intro = dict(irow)
        # Don't overwrite the source project's own original intro renders unless explicitly asked via master_intro_id
        if intro.get("source_project_id") == project_id and not master_intro_id:
            return {
                "matched": False,
                "reason": "Current project is the source master for this Season Intro.",
                "master_intro_id": intro["id"],
                "matched_chunk_ids": [],
            }

        c_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM chunks WHERE project_id = ? ORDER BY chunk_index ASC",
                (project_id,),
            ).fetchall()
        ]

    master_mp4 = Path(intro["file_path"])
    sig_path = Path(intro["signature_path"] or "")
    if not master_mp4.is_file() or not sig_path.is_file():
        return {"matched": False, "reason": "Master Intro MP4 or signature file missing on disk.", "matched_chunk_ids": []}

    with np.load(sig_path, allow_pickle=False) as data:
        shot_meta = json.loads(str(data["meta_json"]))
        master_sigs: List[Tuple[Dict[str, Any], Dict[str, np.ndarray]]] = []
        for m in shot_meta:
            i = int(m["idx"])
            master_sigs.append(
                (
                    m,
                    {
                        "lab_norm": data[f"lab_{i}"].astype(np.float32),
                        "edge_norm": data[f"edge_{i}"].astype(np.float32),
                        "luma_std": data[f"luma_{i}"].astype(np.float32),
                        "edge_energy": data[f"ener_{i}"].astype(np.float32),
                    },
                )
            )

    if not master_sigs or not c_rows:
        return {"matched": False, "reason": "Empty intro signature or project chunks.", "matched_chunk_ids": []}

    # Scan opening 65% of episode chunks (handles cold opens!)
    scan_limit = max(len(master_sigs) + 2, int(round(len(c_rows) * 0.65)))
    scan_chunks = c_rows[: min(len(c_rows), scan_limit)]
    cache_dir = Path(proj["work_dir"]) / "match_cache"
    ep_sigs: Dict[str, Dict[str, np.ndarray]] = {}
    for ch in scan_chunks:
        cp = Path(ch.get("source_clip_av_path") or ch.get("source_clip_raw_path") or "")
        sig = intro_matcher.extract_clip_signature(cp, cache_dir=cache_dir, step=2)
        if sig is not None:
            ep_sigs[ch["id"]] = sig

    matched_items: List[Dict[str, Any]] = []
    for ch in scan_chunks:
        csig = ep_sigs.get(ch["id"])
        if csig is None:
            continue
        best_sc = 0.0
        best_meta: Optional[Dict[str, Any]] = None
        for m_meta, msig in master_sigs:
            sc = _score_signature_pair(csig, msig)
            if sc > best_sc:
                best_sc = sc
                best_meta = m_meta
        if best_meta is not None and best_sc >= min_score:
            matched_items.append(
                {
                    "chunk": ch,
                    "score": round(best_sc, 4),
                    "offset_sec": float(best_meta["offset_sec"]),
                    "master_shot_idx": int(best_meta["idx"]),
                }
            )

    if not matched_items:
        return {
            "matched": False,
            "master_intro_id": intro["id"],
            "reason": "No chunks exceeded Master Intro visual similarity threshold.",
            "matched_chunk_ids": [],
        }

    ffmpeg = media.find_ffmpeg()
    target_w = int(proj.get("width") or 960)
    target_h = int(proj.get("height") or 720)
    target_fps = float(proj.get("effective_fps") or 16.0)
    videos_dir = Path(proj["work_dir"]) / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    now = db.utc_now()

    spliced_take_ids: List[str] = []
    matched_cids: List[str] = []
    matched_indices: List[int] = []

    for item in matched_items:
        ch = item["chunk"]
        cid = ch["id"]
        cidx = int(ch["chunk_index"])
        off_sec = max(0.0, float(item["offset_sec"]))
        dur_sec = max(0.2, float(ch["duration_sec"]))
        target_frames = max(1, int(ch["original_frame_count"]))
        matched_cids.append(cid)
        matched_indices.append(cidx)

        with db.db_conn() as conn:
            conn.execute(
                """
                UPDATE chunks
                SET processing_policy = 'reuse_master_intro',
                    policy_reason = ?,
                    master_intro_id = ?,
                    master_intro_offset_sec = ?
                WHERE id = ?
                """,
                (
                    f"Reused {intro['name']} (@ {off_sec:.2f}s · score {item['score']:.2f})",
                    intro["id"],
                    off_sec,
                    cid,
                ),
            )

        if materialize_takes:
            with db.db_conn() as conn:
                mv = conn.execute(
                    "SELECT COALESCE(MAX(version), 0) AS mv FROM video_takes WHERE chunk_id = ?",
                    (cid,),
                ).fetchone()
                next_ver = int(mv["mv"] or 0) + 1

            dst_mp4 = videos_dir / f"chunk_{cidx:04d}_v{next_ver:02d}_master_intro.mp4"
            tmp_mp4 = dst_mp4.with_suffix(".tmp.mp4")
            child_av_str = ch.get("source_clip_av_path") or ch.get("source_clip_raw_path") or ""
            child_av = Path(child_av_str) if child_av_str else None
            has_child_a = bool(child_av and child_av.is_file() and media.has_audio_stream(child_av))

            vf = (
                f"fps={target_fps:.6f},"
                f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
                f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2"
            )
            cmd = [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{off_sec:.4f}",
                "-t",
                f"{dur_sec + 0.20:.4f}",
                "-i",
                str(master_mp4),
            ]
            if has_child_a:
                cmd.extend(["-i", str(child_av), "-map", "0:v:0", "-map", "1:a:0"])
            elif media.has_audio_stream(master_mp4):
                cmd.extend(["-map", "0:v:0", "-map", "0:a:0"])
            else:
                cmd.extend(["-map", "0:v:0"])

            cmd.extend(
                [
                    "-vf",
                    vf,
                    "-frames:v",
                    str(target_frames),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "16",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                ]
            )
            if has_child_a or media.has_audio_stream(master_mp4):
                cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
            else:
                cmd.append("-an")
            cmd.append(str(tmp_mp4))

            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and tmp_mp4.is_file():
                tmp_mp4.replace(dst_mp4)
                take_id = db.new_id("vid")
                params = {
                    "reused_master_intro": True,
                    "master_intro_id": intro["id"],
                    "master_intro_name": intro["name"],
                    "offset_sec": off_sec,
                    "match_score": item["score"],
                }
                with db.db_conn() as conn:
                    conn.execute("UPDATE video_takes SET is_active = 0 WHERE chunk_id = ?", (cid,))
                    conn.execute(
                        """
                        INSERT INTO video_takes (
                            id, chunk_id, version, model_id, file_path, keyframe_take_id,
                            prompt_used, neg_prompt_used, params_json, is_favorite, is_active, created_at
                        ) VALUES (?, ?, ?, 'master_intro_splice', ?, NULL, ?, '', ?, 0, 1, ?)
                        """,
                        (
                            take_id,
                            cid,
                            next_ver,
                            str(dst_mp4),
                            f"Spliced from {intro['name']} @ {off_sec:.2f}s",
                            json.dumps(params),
                            now,
                        ),
                    )
                spliced_take_ids.append(take_id)
            else:
                tmp_mp4.unlink(missing_ok=True)

    return {
        "matched": True,
        "master_intro_id": intro["id"],
        "master_intro_name": intro["name"],
        "matched_chunk_ids": matched_cids,
        "matched_indices": matched_indices,
        "spliced_takes_created": len(spliced_take_ids),
    }


def _chunk_kf_fingerprint(kf_path: Path) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Fast 64-bit dHash + normalized 24-bin HSV histogram for cross-episode Intro matching."""
    if not kf_path.is_file():
        return None
    try:
        arr = np.fromfile(str(kf_path), dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        dh = (small[:, 1:] > small[:, :-1]).flatten()
        hsv = cv2.cvtColor(cv2.resize(bgr, (96, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [12], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [6], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [6], [0, 256]).flatten()
        hist = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
        hist /= float(np.linalg.norm(hist) + 1e-8)
        return dh, hist
    except Exception:
        return None


def detect_shared_season_intro_chunks(
    project_id: str,
    *,
    auto_apply: bool = True,
    max_search_sec: float = 180.0,
) -> Dict[str, Any]:
    """
    For any Episode >= 2 in a Series Pool (before a rendered Season Master Intro is published),
    automatically detect opening chunks matching the earliest episode of the same season
    (e.g. S01E01) and tag them `processing_policy = 'reused_intro'` so Auto-Scout, Lane 2
    Analysis, Triage, Keyframes, and Video renders skip duplicate Intro work automatically.
    Episode 1 itself is never tagged so it remains the canonical render/publish source.
    """
    with db.db_conn() as conn:
        proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not proj:
            return {"matched": False, "reason": "project_not_found", "matched_chunk_ids": [], "matched_indices": []}
        sname = (proj.get("series_name") or "").strip()
        if not sname or sname == "Default Series":
            return {"matched": False, "reason": "no_series", "matched_chunk_ids": [], "matched_indices": []}
        snum = int(proj.get("season_num") or 1)

        # Find the earliest episode in this same season to serve as the Intro reference
        sibs = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, name, episode_num, episode_code, created_at
                FROM projects
                WHERE lower(series_name) = lower(?) AND COALESCE(season_num, 1) = ?
                ORDER BY COALESCE(episode_num, 999) ASC, created_at ASC
                """,
                (sname, snum),
            ).fetchall()
        ]
        if len(sibs) < 2 or sibs[0]["id"] == project_id:
            # This IS Episode 1 (canonical intro owner) — keep its intro chunks as 'render'
            return {"matched": False, "reason": "is_canonical_first_episode", "matched_chunk_ids": [], "matched_indices": []}

        ref_ep = sibs[0]
        ref_chunks = [
            dict(r)
            for r in conn.execute(
                "SELECT id, chunk_index, start_sec, end_sec, duration_sec, source_keyframe_path FROM chunks WHERE project_id = ? AND start_sec < ? ORDER BY chunk_index ASC",
                (ref_ep["id"], max_search_sec),
            ).fetchall()
        ]
        tgt_chunks = [
            dict(r)
            for r in conn.execute(
                "SELECT id, chunk_index, start_sec, end_sec, duration_sec, source_keyframe_path, processing_policy FROM chunks WHERE project_id = ? AND start_sec < ? ORDER BY chunk_index ASC",
                (project_id, max_search_sec),
            ).fetchall()
        ]

    if len(ref_chunks) < 5 or len(tgt_chunks) < 5:
        return {"matched": False, "reason": "too_few_chunks", "matched_chunk_ids": [], "matched_indices": []}

    ref_fps = [
        (c, _chunk_kf_fingerprint(Path(c["source_keyframe_path"] or "")))
        for c in ref_chunks
    ]
    ref_fps = [(c, fp) for c, fp in ref_fps if fp is not None]
    if len(ref_fps) < 5:
        return {"matched": False, "reason": "no_ref_keyframes", "matched_chunk_ids": [], "matched_indices": []}

    # Match each opening chunk of Episode >= 2 against Episode 1's opening chunks
    is_hit: List[bool] = []
    for tc in tgt_chunks:
        tfp = _chunk_kf_fingerprint(Path(tc["source_keyframe_path"] or ""))
        if tfp is None:
            is_hit.append(False)
            continue
        tdh, thist = tfp
        matched_any = False
        for rc, (rdh, rhist) in ref_fps:
            # Keep comparison tightly aligned (+/- 15s) to prevent later Episode 1 recap clips
            # from falsely extending past the true end of the opening title sequence.
            if abs(float(rc["start_sec"]) - float(tc["start_sec"])) > 15.0:
                continue
            hd = int(np.sum(tdh != rdh))
            hcos = float(np.dot(thist, rhist))
            if hd <= 10 or (hd <= 14 and hcos >= 0.92) or hcos >= 0.965:
                matched_any = True
                break
        is_hit.append(matched_any)

    # Find longest contiguous run of matched intro chunks (allowing up to 4 short fast-cut bridge
    # chunks where cut boundaries differ between TransNetV2 and PySceneDetect)
    best_span: Tuple[int, int] = (0, -1)
    best_dur = 0.0
    n = len(tgt_chunks)
    i = 0
    while i < n:
        if not is_hit[i]:
            i += 1
            continue
        start_i = i
        last_hit = i
        gap = 0
        j = i + 1
        while j < n:
            if is_hit[j]:
                last_hit = j
                gap = 0
            else:
                gap += 1
                if gap > 4:
                    break
            j += 1
        dur = float(tgt_chunks[last_hit]["end_sec"]) - float(tgt_chunks[start_i]["start_sec"])
        hit_cnt = sum(1 for k in range(start_i, last_hit + 1) if is_hit[k])
        if dur > best_dur and (hit_cnt >= 8 or dur >= 20.0):
            best_dur = dur
            best_span = (start_i, last_hit)
        i = j

    s_idx, e_idx = best_span
    if e_idx < s_idx:
        return {"matched": False, "reason": "no_shared_intro_span", "matched_chunk_ids": [], "matched_indices": []}

    # Also include chunk 0 if intro starts at chunk 1 (e.g. a 0.5s black bumper before logo)
    if s_idx == 1 and float(tgt_chunks[0]["duration_sec"]) <= 2.5:
        s_idx = 0

    matched_slice = tgt_chunks[s_idx : e_idx + 1]
    matched_cids = [c["id"] for c in matched_slice]
    matched_indices = [int(c["chunk_index"]) for c in matched_slice]
    ref_label = ref_ep.get("episode_code") or ref_ep.get("name") or "Ep 1"
    reason_str = f"Season Intro (matches {ref_label}) — excluded from scans & renders"

    if auto_apply and matched_cids:
        with db.db_conn() as conn:
            for cid in matched_cids:
                conn.execute(
                    """
                    UPDATE chunks
                    SET processing_policy = 'reuse_master_intro',
                        policy_reason = ?
                    WHERE id = ? AND COALESCE(processing_policy, 'render') IN ('render', 'reuse_master_intro')
                    """,
                    (reason_str, cid),
                )
            # Clear any unreviewed Triage sightings on these duplicate Intro chunks
            ph = ",".join("?" for _ in matched_cids)
            conn.execute(
                f"DELETE FROM character_sightings WHERE project_id = ? AND chunk_id IN ({ph}) AND triage_status = 'unreviewed'",
                [project_id, *matched_cids],
            )

    return {
        "matched": True,
        "mode": "shared_season_intro_tag",
        "reference_episode": ref_label,
        "matched_chunk_ids": matched_cids,
        "matched_indices": matched_indices,
        "duration_sec": round(best_dur, 2),
    }


async def run_episode_intake_pass(
    project_id: str,
    *,
    detect_credits: bool = True,
    apply_master_intro: bool = True,
    sync_series_cast: bool = True,
    use_vision_ocr: bool = False,
) -> Dict[str, Any]:
    """
    Full Autonomous Episode Intake Pass:
      1. Infer Show / Season / Episode / Title + bind to Series Pool & inherit Cast/Style
      2. Detect & mark End Credits as `passthrough_credits` ($0 GPU spend)
      3. Detect & splice reusable Season Master Intro (`reuse_master_intro`) if available;
         otherwise, for Episode >= 2, auto-tag shared Season Intro chunks (`reused_intro`)
         against Episode 1 so Auto-Scout, Lane 2, and renders skip duplicate Intro work.
    """
    ocr_hint: Dict[str, Any] = {}
    if use_vision_ocr:
        with db.db_conn() as conn:
            proj = db.row_to_dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            early_kfs = [
                Path(r["source_keyframe_path"])
                for r in conn.execute(
                    "SELECT source_keyframe_path FROM chunks WHERE project_id = ? AND start_sec <= 120.0 ORDER BY chunk_index ASC LIMIT 6",
                    (project_id,),
                ).fetchall()
                if r["source_keyframe_path"]
            ]
        if proj and early_kfs:
            ocr_hint = await _ocr_title_card_with_vlm(
                early_kfs[:2],
                proj.get("vision_url") or config.DEFAULT_VISION_URL,
                proj.get("vision_model") or config.DEFAULT_VISION_MODEL,
            )

    with db.db_conn() as conn:
        identity = infer_episode_identity_sync(
            conn,
            project_id,
            ocr_hint=ocr_hint,
            sync_series_cast=sync_series_cast,
        )
        credits_info = (
            detect_end_credits_chunks(conn, project_id, auto_apply=True)
            if detect_credits
            else {"detected_chunk_ids": [], "detected_indices": [], "applied_count": 0}
        )

    intro_info: Dict[str, Any] = {"matched": False, "matched_chunk_ids": []}
    if apply_master_intro and identity["series_name"] != "Default Series":
        intro_info = match_and_apply_master_intro(project_id, materialize_takes=True)
        if not intro_info.get("matched"):
            intro_info = detect_shared_season_intro_chunks(project_id, auto_apply=True)

    with db.db_conn() as conn:
        pool = get_series_pool_summary(conn, project_id)
        full_summary = {
            **identity,
            "credits": credits_info,
            "master_intro": intro_info,
            "linked_episode_count": pool["linked_episode_count"],
        }
        conn.execute(
            "UPDATE projects SET intake_summary_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(full_summary), db.utc_now(), project_id),
        )

    return {
        "identity": identity,
        "credits": credits_info,
        "master_intro": intro_info,
        "series_pool": pool,
    }
