from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from xml.dom import minidom


def _path_to_uri(path_str: str) -> str:
    p = Path(path_str)
    try:
        return p.resolve().as_uri()
    except Exception:
        norm = str(p).replace("\\", "/")
        if not norm.startswith("/"):
            norm = "/" + norm
        return "file://" + norm


def _frames_from_sec(sec: float, fps: float) -> int:
    return max(0, int(round(float(sec) * float(fps))))


def _rational_time_otio(frames: int, fps: float) -> Dict[str, Any]:
    return {
        "OTIO_SCHEMA": "RationalTime.1",
        "rate": float(fps),
        "value": float(frames),
    }


def _time_range_otio(start_frames: int, duration_frames: int, fps: float) -> Dict[str, Any]:
    return {
        "OTIO_SCHEMA": "TimeRange.1",
        "start_time": _rational_time_otio(start_frames, fps),
        "duration": _rational_time_otio(max(1, duration_frames), fps),
    }


def _fcpx_time(frames: int, fps: float) -> str:
    """Format an exact FCPXML rational time string (e.g. '48/16s' or '0s')."""
    if frames == 0:
        return "0s"
    frac_fps = Fraction(str(round(float(fps), 4))).limit_denominator(1001)
    # duration in seconds = frames / frac_fps = (frames * frac_fps.denominator) / frac_fps.numerator
    t = Fraction(int(frames), 1) / frac_fps
    if t.denominator == 1:
        return f"{t.numerator}s"
    return f"{t.numerator}/{t.denominator}s"


def _frame_duration_fcpx(fps: float) -> str:
    return _fcpx_time(1, fps)


def _frames_to_smpte(frames: int, fps: float) -> str:
    rate = max(1, int(round(float(fps))))
    f_total = max(0, int(frames))
    ff = f_total % rate
    sec_total = f_total // rate
    ss = sec_total % 60
    mm = (sec_total // 60) % 60
    hh = sec_total // 3600
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"


def _clip_label(item: Dict[str, Any]) -> str:
    cidx = int(item["chunk_index"])
    model = item.get("model_id") or "render"
    ver = item.get("take_version")
    ver_s = f" v{ver}" if ver else ""
    return f"Chunk #{cidx:04d} ({model}{ver_s})"


def _clip_marker_comment(item: Dict[str, Any]) -> str:
    parts = [f"Chunk #{int(item['chunk_index']):04d}", f"Scene {int(item.get('scene_index', 0))}"]
    if item.get("model_id"):
        parts.append(f"model={item['model_id']}")
    params = item.get("params") or {}
    if "seed" in params:
        parts.append(f"seed={params['seed']}")
    if item.get("scene_type"):
        parts.append(f"type={item['scene_type']}")
    if item.get("dialogue_text"):
        snippet = str(item["dialogue_text"]).strip().replace("\n", " ")
        if len(snippet) > 90:
            snippet = snippet[:87] + "..."
        parts.append(f'dialogue="{snippet}"')
    return " | ".join(parts)


def _compute_placements(
    items: Sequence[Dict[str, Any]],
    fps: float,
    preserve_episode_timecode: bool = False,
) -> List[Dict[str, Any]]:
    """
    Compute exact integer-frame timeline placements for ordered chunk items.
    Each returned entry has: item, rec_start_frames, duration_frames, gap_before_frames.
    """
    ordered = sorted(items, key=lambda x: int(x["chunk_index"]))
    placements: List[Dict[str, Any]] = []
    cursor = 0
    for it in ordered:
        dur_frames = int(it.get("original_frame_count") or 0)
        if dur_frames <= 0:
            dur_frames = max(1, _frames_from_sec(float(it.get("duration_sec") or 1.0), fps))
        if preserve_episode_timecode:
            ep_start = _frames_from_sec(float(it.get("start_sec") or 0.0), fps)
            gap = max(0, ep_start - cursor)
            rec_start = cursor + gap
        else:
            gap = 0
            rec_start = cursor
        placements.append(
            {
                "item": it,
                "rec_start_frames": rec_start,
                "duration_frames": dur_frames,
                "gap_before_frames": gap,
            }
        )
        cursor = rec_start + dur_frames
    return placements


def build_otio_dict(
    timeline_name: str,
    items: Sequence[Dict[str, Any]],
    fps: float,
    width: int,
    height: int,
    source_episode_path: Optional[str] = None,
    include_source_track: bool = True,
    include_alt_takes: bool = False,
    preserve_episode_timecode: bool = False,
) -> Dict[str, Any]:
    """
    Build a spec-compliant OpenTimelineIO JSON document (OTIO_SCHEMA Timeline.1)
    with zero C++ dependencies. Natively importable in DaVinci Resolve 18.5+, Nuke, Flame, and OTIO tools.
    """
    if not items:
        raise ValueError("No chunks provided for timeline export")

    placements = _compute_placements(items, fps, preserve_episode_timecode=preserve_episode_timecode)
    total_frames = (
        placements[-1]["rec_start_frames"] + placements[-1]["duration_frames"] if placements else 0
    )

    def _make_gap(frames: int) -> Dict[str, Any]:
        return {
            "OTIO_SCHEMA": "Gap.1",
            "name": "",
            "source_range": _time_range_otio(0, frames, fps),
            "effects": [],
            "markers": [],
            "metadata": {},
        }

    def _make_clip(
        name: str,
        media_path: str,
        dur_frames: int,
        src_start_frames: int = 0,
        avail_frames: Optional[int] = None,
        marker_comment: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        enabled: bool = True,
    ) -> Dict[str, Any]:
        markers: List[Dict[str, Any]] = []
        if marker_comment:
            markers.append(
                {
                    "OTIO_SCHEMA": "Marker.2",
                    "name": name,
                    "color": "CYAN",
                    "marked_range": _time_range_otio(0, 1, fps),
                    "comment": marker_comment,
                    "metadata": {},
                }
            )
        return {
            "OTIO_SCHEMA": "Clip.2",
            "name": name,
            "source_range": _time_range_otio(src_start_frames, dur_frames, fps),
            "media_references": {
                "DEFAULT_MEDIA": {
                    "OTIO_SCHEMA": "ExternalReference.1",
                    "name": Path(media_path).name,
                    "target_url": _path_to_uri(media_path),
                    "available_range": _time_range_otio(0, avail_frames or dur_frames, fps),
                    "metadata": {},
                }
            },
            "active_media_reference_key": "DEFAULT_MEDIA",
            "effects": [],
            "markers": markers,
            "enabled": enabled,
            "metadata": metadata or {},
        }

    tracks: List[Dict[str, Any]] = []

    # V1: Source Reference Track
    if include_source_track:
        v1_children: List[Dict[str, Any]] = []
        for pl in placements:
            if pl["gap_before_frames"] > 0:
                v1_children.append(_make_gap(pl["gap_before_frames"]))
            it = pl["item"]
            src_p = it.get("source_clip_path") or ""
            if src_p:
                v1_children.append(
                    _make_clip(
                        name=f"Source #{int(it['chunk_index']):04d}",
                        media_path=src_p,
                        dur_frames=pl["duration_frames"],
                        metadata={"videepo_role": "source_ref", "chunk_index": int(it["chunk_index"])},
                    )
                )
            else:
                v1_children.append(_make_gap(pl["duration_frames"]))
        tracks.append(
            {
                "OTIO_SCHEMA": "Track.1",
                "name": "V1_Source_Reference",
                "kind": "Video",
                "children": v1_children,
                "effects": [],
                "markers": [],
                "metadata": {"videepo_track": "source"},
            }
        )

    # V2: Active Rendered Takes Track
    v2_children: List[Dict[str, Any]] = []
    for pl in placements:
        if pl["gap_before_frames"] > 0:
            v2_children.append(_make_gap(pl["gap_before_frames"]))
        it = pl["item"]
        v2_children.append(
            _make_clip(
                name=_clip_label(it),
                media_path=str(it["rendered_path"]),
                dur_frames=pl["duration_frames"],
                marker_comment=_clip_marker_comment(it),
                metadata={
                    "videepo_role": "active_render",
                    "chunk_index": int(it["chunk_index"]),
                    "scene_index": int(it.get("scene_index", 0)),
                    "model_id": it.get("model_id") or "",
                    "take_id": it.get("take_id") or "",
                },
            )
        )
    tracks.append(
        {
            "OTIO_SCHEMA": "Track.1",
            "name": "V2_Rendered_Active",
            "kind": "Video",
            "children": v2_children,
            "effects": [],
            "markers": [],
            "metadata": {"videepo_track": "rendered"},
        }
    )

    # V3: Optional Alternate / Favorite Takes Track (disabled by default for instant A/B toggle)
    if include_alt_takes and any(pl["item"].get("alt_rendered_path") for pl in placements):
        v3_children: List[Dict[str, Any]] = []
        for pl in placements:
            if pl["gap_before_frames"] > 0:
                v3_children.append(_make_gap(pl["gap_before_frames"]))
            it = pl["item"]
            alt_p = it.get("alt_rendered_path")
            if alt_p:
                v3_children.append(
                    _make_clip(
                        name=f"Alt #{int(it['chunk_index']):04d} (v{it.get('alt_take_version', '?')})",
                        media_path=str(alt_p),
                        dur_frames=pl["duration_frames"],
                        enabled=False,
                        metadata={"videepo_role": "alt_render", "chunk_index": int(it["chunk_index"])},
                    )
                )
            else:
                v3_children.append(_make_gap(pl["duration_frames"]))
        tracks.append(
            {
                "OTIO_SCHEMA": "Track.1",
                "name": "V3_Alternate_Takes",
                "kind": "Video",
                "children": v3_children,
                "effects": [],
                "markers": [],
                "metadata": {"videepo_track": "alternates"},
            }
        )

    # A1: Master Episode Audio Track
    if source_episode_path:
        a1_children: List[Dict[str, Any]] = []
        indices = [int(pl["item"]["chunk_index"]) for pl in placements]
        is_contiguous = all(indices[i + 1] == indices[i] + 1 for i in range(len(indices) - 1))
        if is_contiguous and not preserve_episode_timecode:
            first_start = _frames_from_sec(float(placements[0]["item"].get("start_sec") or 0.0), fps)
            avail = max(first_start + total_frames, total_frames)
            a1_children.append(
                _make_clip(
                    name="Master Episode Audio (Uncut)",
                    media_path=source_episode_path,
                    dur_frames=total_frames,
                    src_start_frames=first_start,
                    avail_frames=avail,
                    metadata={"videepo_role": "master_audio_uncut"},
                )
            )
        else:
            max_end = max(
                _frames_from_sec(float(pl["item"].get("end_sec") or 0.0), fps) for pl in placements
            )
            for pl in placements:
                if pl["gap_before_frames"] > 0:
                    a1_children.append(_make_gap(pl["gap_before_frames"]))
                it = pl["item"]
                st_f = _frames_from_sec(float(it.get("start_sec") or 0.0), fps)
                a1_children.append(
                    _make_clip(
                        name=f"Audio #{int(it['chunk_index']):04d}",
                        media_path=source_episode_path,
                        dur_frames=pl["duration_frames"],
                        src_start_frames=st_f,
                        avail_frames=max(max_end, st_f + pl["duration_frames"]),
                        metadata={"videepo_role": "master_audio_slice", "chunk_index": int(it["chunk_index"])},
                    )
                )
        tracks.append(
            {
                "OTIO_SCHEMA": "Track.1",
                "name": "A1_Master_Audio",
                "kind": "Audio",
                "children": a1_children,
                "effects": [],
                "markers": [],
                "metadata": {"videepo_track": "audio"},
            }
        )

    return {
        "OTIO_SCHEMA": "Timeline.1",
        "name": timeline_name,
        "global_start_time": _rational_time_otio(0, fps),
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": tracks,
            "effects": [],
            "markers": [],
            "metadata": {},
        },
        "metadata": {
            "generator": "Videepo Wave 1 Timeline Exporter",
            "resolution": {"width": int(width), "height": int(height)},
            "fps": float(fps),
            "chunk_count": len(placements),
        },
    }


def build_otio_json(
    timeline_name: str,
    items: Sequence[Dict[str, Any]],
    fps: float,
    width: int,
    height: int,
    source_episode_path: Optional[str] = None,
    include_source_track: bool = True,
    include_alt_takes: bool = False,
    preserve_episode_timecode: bool = False,
) -> str:
    doc = build_otio_dict(
        timeline_name=timeline_name,
        items=items,
        fps=fps,
        width=width,
        height=height,
        source_episode_path=source_episode_path,
        include_source_track=include_source_track,
        include_alt_takes=include_alt_takes,
        preserve_episode_timecode=preserve_episode_timecode,
    )
    return json.dumps(doc, indent=2)


def build_fcpxml_str(
    timeline_name: str,
    items: Sequence[Dict[str, Any]],
    fps: float,
    width: int,
    height: int,
    source_episode_path: Optional[str] = None,
    include_source_track: bool = True,
    include_alt_takes: bool = False,
    preserve_episode_timecode: bool = False,
) -> str:
    """
    Build a valid Final Cut Pro XML v1.10 document importable directly by DaVinci Resolve,
    Final Cut Pro, and Adobe Premiere Pro.
    """
    if not items:
        raise ValueError("No chunks provided for FCPXML export")

    placements = _compute_placements(items, fps, preserve_episode_timecode=preserve_episode_timecode)
    total_frames = (
        placements[-1]["rec_start_frames"] + placements[-1]["duration_frames"] if placements else 0
    )

    fcpxml = ET.Element("fcpxml", version="1.10")
    resources = ET.SubElement(fcpxml, "resources")
    fmt_id = "r1"
    ET.SubElement(
        resources,
        "format",
        id=fmt_id,
        name=f"FFVideoFormat{int(width)}x{int(height)}p{int(round(fps))}",
        frameDuration=_frame_duration_fcpx(fps),
        width=str(int(width)),
        height=str(int(height)),
    )

    asset_map: Dict[str, str] = {}
    next_rid = 2

    def _register_asset(
        media_path: str,
        dur_frames: int,
        has_video: bool = True,
        has_audio: bool = True,
    ) -> str:
        nonlocal next_rid
        key = str(Path(media_path))
        if key in asset_map:
            return asset_map[key]
        rid = f"r{next_rid}"
        next_rid += 1
        asset_map[key] = rid
        attrs: Dict[str, str] = {
            "id": rid,
            "name": Path(media_path).name,
            "start": "0s",
            "duration": _fcpx_time(max(1, dur_frames), fps),
            "format": fmt_id,
        }
        if has_video:
            attrs["hasVideo"] = "1"
        if has_audio:
            attrs["hasAudio"] = "1"
            attrs["audioSources"] = "1"
            attrs["audioChannels"] = "2"
            attrs["audioRate"] = "48000"
        asset_el = ET.SubElement(resources, "asset", **attrs)
        ET.SubElement(asset_el, "media-rep", kind="original-media", src=_path_to_uri(media_path))
        return rid

    # Pre-register assets
    ep_asset_id: Optional[str] = None
    if source_episode_path:
        max_end = max(
            [_frames_from_sec(float(pl["item"].get("end_sec") or 0.0), fps) for pl in placements]
            + [total_frames]
        )
        ep_asset_id = _register_asset(source_episode_path, max_end, has_video=True, has_audio=True)

    library = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(library, "event", name="Videepo Exports")
    project = ET.SubElement(event, "project", name=timeline_name)
    sequence = ET.SubElement(
        project,
        "sequence",
        format=fmt_id,
        duration=_fcpx_time(total_frames, fps),
        tcStart="0s",
        tcFormat="NDF",
        audioLayout="stereo",
        audioRate="48k",
    )
    spine = ET.SubElement(sequence, "spine")

    # Build primary spine: if include_source_track, V1 (spine) holds Source Refs and Lane 1 holds Rendered Takes;
    # otherwise V1 (spine) directly holds Active Rendered Takes.
    for idx, pl in enumerate(placements):
        if pl["gap_before_frames"] > 0:
            ET.SubElement(
                spine,
                "gap",
                name="Gap",
                offset=_fcpx_time(pl["rec_start_frames"] - pl["gap_before_frames"], fps),
                duration=_fcpx_time(pl["gap_before_frames"], fps),
            )
        it = pl["item"]
        dur_f = pl["duration_frames"]
        offset_str = _fcpx_time(pl["rec_start_frames"], fps)
        dur_str = _fcpx_time(dur_f, fps)

        ren_rid = _register_asset(str(it["rendered_path"]), dur_f, has_video=True, has_audio=False)
        src_p = it.get("source_clip_path") or ""

        if include_source_track and src_p:
            src_rid = _register_asset(str(src_p), dur_f, has_video=True, has_audio=False)
            spine_clip = ET.SubElement(
                spine,
                "asset-clip",
                name=f"Source #{int(it['chunk_index']):04d}",
                ref=src_rid,
                offset=offset_str,
                duration=dur_str,
                start="0s",
                format=fmt_id,
            )
            ren_clip = ET.SubElement(
                spine_clip,
                "asset-clip",
                name=_clip_label(it),
                ref=ren_rid,
                lane="1",
                offset="0s",
                duration=dur_str,
                start="0s",
                format=fmt_id,
            )
        else:
            spine_clip = ET.SubElement(
                spine,
                "asset-clip",
                name=_clip_label(it),
                ref=ren_rid,
                offset=offset_str,
                duration=dur_str,
                start="0s",
                format=fmt_id,
            )
            ren_clip = spine_clip

        # Marker annotation on rendered clip
        ET.SubElement(
            ren_clip,
            "marker",
            start="0s",
            duration=_frame_duration_fcpx(fps),
            value=_clip_marker_comment(it),
        )

        # Optional V3 Alternate Take on lane 2 (disabled for non-intrusive A/B swapping)
        if include_alt_takes and it.get("alt_rendered_path"):
            alt_rid = _register_asset(str(it["alt_rendered_path"]), dur_f, has_video=True, has_audio=False)
            ET.SubElement(
                spine_clip,
                "asset-clip",
                name=f"Alt #{int(it['chunk_index']):04d} (v{it.get('alt_take_version', '?')})",
                ref=alt_rid,
                lane="2" if include_source_track else "1",
                offset="0s",
                duration=dur_str,
                start="0s",
                enabled="0",
                format=fmt_id,
            )

        # Attach master audio on lane -1
        if ep_asset_id:
            indices = [int(p["item"]["chunk_index"]) for p in placements]
            is_contiguous = all(indices[i + 1] == indices[i] + 1 for i in range(len(indices) - 1))
            if is_contiguous and not preserve_episode_timecode:
                if idx == 0:
                    first_st = _frames_from_sec(float(it.get("start_sec") or 0.0), fps)
                    ET.SubElement(
                        spine_clip,
                        "asset-clip",
                        name="Master Episode Audio (Uncut)",
                        ref=ep_asset_id,
                        lane="-1",
                        offset="0s",
                        start=_fcpx_time(first_st, fps),
                        duration=_fcpx_time(total_frames, fps),
                        audioRole="dialogue",
                    )
            else:
                st_f = _frames_from_sec(float(it.get("start_sec") or 0.0), fps)
                ET.SubElement(
                    spine_clip,
                    "asset-clip",
                    name=f"Audio #{int(it['chunk_index']):04d}",
                    ref=ep_asset_id,
                    lane="-1",
                    offset="0s",
                    start=_fcpx_time(st_f, fps),
                    duration=dur_str,
                    audioRole="dialogue",
                )

    raw_xml = ET.tostring(fcpxml, encoding="unicode")
    pretty = minidom.parseString(raw_xml).toprettyxml(indent="  ")
    # Insert standard FCPXML DOCTYPE after XML declaration
    lines = pretty.splitlines()
    if lines and lines[0].startswith("<?xml"):
        lines.insert(1, "<!DOCTYPE fcpxml>")
    return "\n".join(lines) + "\n"


def build_edl_str(
    timeline_name: str,
    items: Sequence[Dict[str, Any]],
    fps: float,
    preserve_episode_timecode: bool = False,
) -> str:
    """Build a universal CMX 3600 Edit Decision List (EDL) for active rendered video takes."""
    if not items:
        raise ValueError("No chunks provided for EDL export")

    placements = _compute_placements(items, fps, preserve_episode_timecode=preserve_episode_timecode)
    lines: List[str] = [
        f"TITLE: {timeline_name}",
        "FCM: NON-DROP FRAME",
        "",
    ]

    for edit_num, pl in enumerate(placements, start=1):
        it = pl["item"]
        dur_f = pl["duration_frames"]
        rec_in = pl["rec_start_frames"]
        rec_out = rec_in + dur_f
        src_in = 0
        src_out = dur_f
        reel = f"CHK{int(it['chunk_index']):04d}"[:8].ljust(8)
        lines.append(
            f"{edit_num:03d}  {reel} V     C        "
            f"{_frames_to_smpte(src_in, fps)} {_frames_to_smpte(src_out, fps)} "
            f"{_frames_to_smpte(rec_in, fps)} {_frames_to_smpte(rec_out, fps)}"
        )
        lines.append(f"* FROM CLIP NAME: {Path(str(it['rendered_path'])).name}")
        lines.append(f"* COMMENT: {_clip_marker_comment(it)}")
        lines.append("")

    return "\n".join(lines)
