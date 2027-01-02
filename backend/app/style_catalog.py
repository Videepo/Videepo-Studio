from __future__ import annotations

from typing import Any, Dict, List, Optional

from . import db

BUILTIN_STYLE_PRESETS: List[Dict[str, Any]] = [
    {
        "preset_key": "imax_photoreal",
        "name": "IMAX Photoreal Live-Action",
        "description": "35mm IMAX live-action VFX realism: weathered PBR metals, natural fur/scales, grounded lighting and cinema lens depth.",
        "prompt_prefix": (
            "Photorealistic IMAX 35mm live-action film still, physically based weathered metallic and organic materials, "
            "natural volumetric lighting, crisp surface micro-detail, authentic cinematic camera optics and depth of field."
        ),
        "neg_prompt": "cartoon, dated low-poly CGI, plastic toy, waxy skin, low poly, flat shading, oversaturated neon, blurry",
        "default_use_char_sheets": True,
        "accent_color": "#8b5cf6",
    },
    {
        "preset_key": "modern_cgi_remaster",
        "name": "Modern Feature CGI Remaster",
        "description": "Modern theatrical animated feature upgrade (UE5 / Pixar-grade): preserves stylized proportions with groomable fur, subsurface scattering, and modern PBR lighting.",
        "prompt_prefix": (
            "Modern big-budget theatrical animated feature CGI remaster, Unreal Engine 5 / Pixar-grade rendering, "
            "preserving original expressive proportions while upgrading to subsurface scattering, groomable hair and fur, "
            "physically based metallic shaders, rich global illumination, and volumetric rim lighting."
        ),
        "neg_prompt": "dated low-poly CGI, flat vertex lighting, grainy VHS, muddy texture, blurry, distorted anatomy",
        "default_use_char_sheets": True,
        "accent_color": "#06b6d4",
    },
    {
        "preset_key": "arcane_painterly",
        "name": "Arcane / Spider-Verse Painterly 3D",
        "description": "Hand-painted brushwork over sculpted 3D forms with expressive graphic rim lighting, subtle ink contours, and stylized color grading.",
        "prompt_prefix": (
            "Stylized Arcane and Into the Spider-Verse painterly 3D animation frame, visible hand-painted oil and gouache brushwork "
            "mapped onto sculpted 3D geometry, dramatic graphic rim lighting, subtle inked shadow edges, rich atmospheric color grading."
        ),
        "neg_prompt": "bland photoreal stock photo, smooth plastic 3D, low-effort airbrush, muddy details, dated low-poly CGI",
        "default_use_char_sheets": True,
        "accent_color": "#ec4899",
    },
    {
        "preset_key": "cel_anime_90s",
        "name": "90s High-Budget Cel Anime (OVA)",
        "description": "Hand-inked classic theatrical anime OVA look: crisp linework, dramatic 2-tone cel shading, painted gouache backgrounds, subtle 35mm film grain & halation.",
        "prompt_prefix": (
            "High-budget classic theatrical anime OVA film still (Akira / Cowboy Bebop / Ghost in the Shell aesthetic), "
            "crisp hand-inked black linework, bold two-tone cel shading, richly painted gouache backgrounds, "
            "authentic 35mm film grain, subtle lens halation on highlights."
        ),
        "neg_prompt": "3D CGI render, photorealistic photograph, smooth airbrushed digital gradient, plastic skin, blurry",
        "default_use_char_sheets": True,
        "accent_color": "#f59e0b",
    },
    {
        "preset_key": "graphic_novel_ink",
        "name": "Gritty Graphic Novel / Heavy Metal Ink",
        "description": "Bold black ink contours, dramatic noir chiaroscuro, cross-hatched shadows, gritty textured paper with selective vivid color pops.",
        "prompt_prefix": (
            "Gritty graphic novel and Heavy Metal comic illustration still, bold expressive black ink contours, "
            "dramatic noir chiaroscuro lighting, fine cross-hatched shadows, distressed ink-and-wash texture, "
            "moody desaturated palette punctuated by vivid selective accent colors."
        ),
        "neg_prompt": "smooth 3D render, flat pastel cartoon, glossy plastic, soft airbrush, blurry",
        "default_use_char_sheets": True,
        "accent_color": "#ef4444",
    },
    {
        "preset_key": "strict_photoreal_nosheets",
        "name": "Strict Photoreal Restyle (No Sheets)",
        "description": "Pure material & lighting photoreal upgrade preserving 100% source silhouette, shadows, and framing without character-sheet injection (ideal for silhouettes, helmets, UI screens).",
        "prompt_prefix": (
            "Strict photorealistic live-action material and lighting upgrade preserving the exact source composition, "
            "silhouettes, shadows, negative space, and framing 1:1. Upgrade only surface craftsmanship to realistic weathered metal, "
            "tactile materials, and crisp glowing optics; invent zero unprompted background objects or extra characters."
        ),
        "neg_prompt": "invented background details, over-lit dark scenes, altered silhouette, cartoon, dated low-poly CGI, waxy plastic",
        "default_use_char_sheets": False,
        "accent_color": "#10b981",
    },
]

_PRESET_BY_KEY: Dict[str, Dict[str, Any]] = {p["preset_key"]: p for p in BUILTIN_STYLE_PRESETS}


def list_builtin_presets() -> List[Dict[str, Any]]:
    return [dict(p) for p in BUILTIN_STYLE_PRESETS]


def get_builtin_preset(preset_key: str) -> Optional[Dict[str, Any]]:
    p = _PRESET_BY_KEY.get((preset_key or "").strip().lower())
    return dict(p) if p else None


def seed_preset_into_series(
    conn,
    series_name: str,
    preset_key: str,
    *,
    project_id: Optional[str] = None,
    activate: bool = False,
) -> Dict[str, Any]:
    """
    Idempotently add one of the built-in curated Target Art Style presets to a series.
    Returns the hydrated style_profile row dict.
    """
    preset = get_builtin_preset(preset_key)
    if not preset:
        raise KeyError(f"Unknown built-in style preset: {preset_key}")

    sname = (series_name or "").strip() or "Default Series"
    existing = conn.execute(
        """
        SELECT * FROM style_profiles
        WHERE series_name = ?
          AND (preset_key = ? OR lower(name) = lower(?) OR (? = 'imax_photoreal' AND is_default = 1))
        LIMIT 1
        """,
        (sname, preset["preset_key"], preset["name"], preset["preset_key"]),
    ).fetchone()
    now = db.utc_now()
    if existing:
        sp_id = existing["id"]
        # Ensure preset_key / accent_color / default_use_char_sheets are populated without clobbering custom text
        if not existing["preset_key"]:
            conn.execute(
                "UPDATE style_profiles SET preset_key = ?, accent_color = ?, default_use_char_sheets = ?, updated_at = ? WHERE id = ?",
                (
                    preset["preset_key"],
                    preset["accent_color"],
                    1 if preset["default_use_char_sheets"] else 0,
                    now,
                    sp_id,
                ),
            )
    else:
        has_any = conn.execute(
            "SELECT 1 FROM style_profiles WHERE series_name = ? LIMIT 1",
            (sname,),
        ).fetchone()
        sp_id = db.new_id("sty")
        conn.execute(
            """
            INSERT INTO style_profiles (
                id, series_name, name, description, prompt_prefix, neg_prompt,
                is_default, preset_key, default_use_char_sheets, accent_color,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sp_id,
                sname,
                preset["name"],
                preset["description"],
                preset["prompt_prefix"],
                preset["neg_prompt"],
                0 if has_any else 1,
                preset["preset_key"],
                1 if preset["default_use_char_sheets"] else 0,
                preset["accent_color"],
                now,
                now,
            ),
        )

    if project_id and activate:
        conn.execute(
            "UPDATE projects SET active_style_profile_id = ?, updated_at = ? WHERE id = ?",
            (sp_id, now, project_id),
        )

    row = dict(conn.execute("SELECT * FROM style_profiles WHERE id = ?", (sp_id,)).fetchone())
    row["is_default"] = bool(row.get("is_default", 0))
    row["default_use_char_sheets"] = bool(row.get("default_use_char_sheets", 1))
    return row
