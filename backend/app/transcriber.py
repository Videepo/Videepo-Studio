from __future__ import annotations

import json
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import config, media

_MODEL_LOCK = threading.Lock()
_CACHED_MODEL: Any = None
_CACHED_MODEL_KEY: Optional[tuple[str, str, str]] = None


def format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds) * 1000.0)))
    ms = ms_total % 1000
    s_total = ms_total // 1000
    ss = s_total % 60
    mm = (s_total // 60) % 60
    hh = s_total // 3600
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def segments_to_srt(segments: Sequence[Dict[str, Any]]) -> str:
    blocks: List[str] = []
    idx = 1
    for seg in segments:
        txt = str(seg.get("text") or "").strip()
        if not txt:
            continue
        st = float(seg.get("start") or 0.0)
        en = max(st + 0.05, float(seg.get("end") or (st + 0.5)))
        blocks.append(f"{idx}\n{format_srt_timestamp(st)} --> {format_srt_timestamp(en)}\n{txt}\n")
        idx += 1
    return "\n".join(blocks)


def _get_whisper_model(
    model_size: str = config.DEFAULT_WHISPER_MODEL,
    device: str = config.DEFAULT_WHISPER_DEVICE,
    compute_type: str = config.DEFAULT_WHISPER_COMPUTE_TYPE,
) -> Any:
    global _CACHED_MODEL, _CACHED_MODEL_KEY
    key = (model_size, device, compute_type)
    if _CACHED_MODEL is not None and _CACHED_MODEL_KEY == key:
        return _CACHED_MODEL

    with _MODEL_LOCK:
        if _CACHED_MODEL is not None and _CACHED_MODEL_KEY == key:
            return _CACHED_MODEL
        from faster_whisper import WhisperModel

        download_root = config.MODELS_DIR / "whisper"
        download_root.mkdir(parents=True, exist_ok=True)
        model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            download_root=str(download_root),
            local_files_only=bool(config.VIDEEPO_OFFLINE),
        )
        _CACHED_MODEL = model
        _CACHED_MODEL_KEY = key
        return model


def _extract_mono_wav(video_path: Path, wav_path: Path) -> None:
    ffmpeg = media.find_ffmpeg()
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed: {proc.stderr}")


def transcribe_media_file(
    video_path: Path,
    model_size: str = config.DEFAULT_WHISPER_MODEL,
    language: Optional[str] = None,
    device: str = config.DEFAULT_WHISPER_DEVICE,
    compute_type: str = config.DEFAULT_WHISPER_COMPUTE_TYPE,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """
    Transcribe an episode's audio track with `faster-whisper` (default: `small.en`,
    `int8` on CPU = 0 GPU VRAM) using VAD filtering and word-level timestamps.
    """
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")
    if not media.has_audio_stream(video_path):
        return {
            "model_used": model_size,
            "language": language or "en",
            "duration_sec": 0.0,
            "full_text": "",
            "segments": [],
        }

    info = media.probe_video(video_path)
    total_dur = max(1.0, float(info.get("duration") or 1.0))

    if progress_cb:
        progress_cb(0, int(round(total_dur)), f"Extracting 16kHz audio from {video_path.name}...")

    with tempfile.TemporaryDirectory(prefix="videepo_whisper_") as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"
        _extract_mono_wav(video_path, wav_path)

        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Transcription canceled by user")

        if progress_cb:
            progress_cb(0, int(round(total_dur)), f"Loading faster-whisper ({model_size}, {device}/{compute_type})...")

        model = _get_whisper_model(model_size=model_size, device=device, compute_type=compute_type)
        lang_arg = (language or "").strip() or ("en" if model_size.endswith(".en") else None)
        seg_iter, tr_info = model.transcribe(
            str(wav_path),
            language=lang_arg,
            vad_filter=True,
            word_timestamps=True,
            beam_size=5,
        )

        dur = max(total_dur, float(getattr(tr_info, "duration", 0.0) or 0.0))
        detected_lang = str(getattr(tr_info, "language", None) or lang_arg or "en")

        segments: List[Dict[str, Any]] = []
        full_parts: List[str] = []
        for idx, seg in enumerate(seg_iter):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Transcription canceled by user")
            txt = (getattr(seg, "text", "") or "").strip()
            if not txt:
                continue
            words_out: List[Dict[str, Any]] = []
            for w in (getattr(seg, "words", None) or []):
                wt = (getattr(w, "word", "") or "").strip()
                if wt:
                    words_out.append(
                        {
                            "word": wt,
                            "start": round(float(getattr(w, "start", seg.start)), 3),
                            "end": round(float(getattr(w, "end", seg.end)), 3),
                        }
                    )
            st = round(float(seg.start), 3)
            en = round(float(seg.end), 3)
            segments.append(
                {
                    "id": idx + 1,
                    "start": st,
                    "end": en,
                    "text": txt,
                    "words": words_out,
                }
            )
            full_parts.append(txt)
            if progress_cb:
                progress_cb(
                    min(int(round(en)), int(round(dur))),
                    max(1, int(round(dur))),
                    f"Transcribing dialogue ({en:.1f}s / {dur:.1f}s · {len(segments)} lines)...",
                )

    return {
        "model_used": model_size,
        "language": detected_lang,
        "duration_sec": round(dur, 3),
        "full_text": " ".join(full_parts).strip(),
        "segments": segments,
    }


def align_segments_to_chunks(
    segments: Sequence[Dict[str, Any]],
    chunks: Sequence[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """
    Map episode-level Whisper segments onto each chunk's `[start_sec, end_sec]` window.
    When word-level timestamps are present, splits sentences cleanly across chunk cut
    boundaries so every chunk gets only the words spoken during that chunk.
    Returns `{chunk_id: {"dialogue_text": str, "dialogue_segments": [...]}}`.
    """
    result: Dict[str, Dict[str, Any]] = {}
    for ch in chunks:
        cid = str(ch["id"])
        cs = float(ch.get("start_sec") or 0.0)
        ce = float(ch.get("end_sec") or (cs + float(ch.get("duration_sec") or 0.0)))
        if ce <= cs:
            result[cid] = {"dialogue_text": "", "dialogue_segments": []}
            continue

        ch_segs: List[Dict[str, Any]] = []
        ch_texts: List[str] = []

        for seg in segments:
            ss = float(seg.get("start") or 0.0)
            se = float(seg.get("end") or ss)
            if se <= cs + 0.02 or ss >= ce - 0.02:
                continue

            words = seg.get("words") or []
            if words:
                # Word-level boundary slicing
                matched_words = [
                    w for w in words
                    if (0.5 * (float(w.get("start", ss)) + float(w.get("end", se)))) >= cs
                    and (0.5 * (float(w.get("start", ss)) + float(w.get("end", se)))) <= ce
                ]
                if not matched_words:
                    continue
                txt = " ".join(str(w.get("word") or "").strip() for w in matched_words).strip()
                if not txt:
                    continue
                rel_st = round(max(0.0, float(matched_words[0]["start"]) - cs), 3)
                rel_en = round(min(ce - cs, max(rel_st + 0.05, float(matched_words[-1]["end"]) - cs)), 3)
                ch_segs.append({"start": rel_st, "end": rel_en, "text": txt})
                ch_texts.append(txt)
            else:
                # Segment-level overlap (include if overlap >= 35% of segment or midpoint inside chunk)
                ov = min(ce, se) - max(cs, ss)
                seg_dur = max(0.05, se - ss)
                mid = 0.5 * (ss + se)
                if ov / seg_dur >= 0.35 or (cs <= mid <= ce):
                    txt = str(seg.get("text") or "").strip()
                    if not txt:
                        continue
                    rel_st = round(max(0.0, ss - cs), 3)
                    rel_en = round(min(ce - cs, max(rel_st + 0.05, se - cs)), 3)
                    ch_segs.append({"start": rel_st, "end": rel_en, "text": txt})
                    ch_texts.append(txt)

        result[cid] = {
            "dialogue_text": " ".join(ch_texts).strip(),
            "dialogue_segments": ch_segs,
        }
    return result


def build_subset_srt(chunks_ordered: Sequence[Dict[str, Any]]) -> str:
    """
    Build a time-shifted `.srt` subtitle file aligned 1:1 with any chronological subset
    of merged chunks (contiguous OR non-contiguous spot-check cuts).
    """
    shifted_segments: List[Dict[str, Any]] = []
    cursor = 0.0
    for ch in chunks_ordered:
        dur = max(0.04, float(ch.get("duration_sec") or 0.0))
        segs = ch.get("dialogue_segments") or []
        if segs:
            for s in segs:
                txt = str(s.get("text") or "").strip()
                if not txt:
                    continue
                rel_st = max(0.0, min(dur, float(s.get("start") or 0.0)))
                rel_en = max(rel_st + 0.05, min(dur, float(s.get("end") or dur)))
                shifted_segments.append(
                    {
                        "start": cursor + rel_st,
                        "end": cursor + rel_en,
                        "text": txt,
                    }
                )
        else:
            txt = str(ch.get("dialogue_text") or "").strip()
            if txt:
                shifted_segments.append(
                    {
                        "start": cursor,
                        "end": cursor + dur,
                        "text": txt,
                    }
                )
        cursor += dur
    return segments_to_srt(shifted_segments)
