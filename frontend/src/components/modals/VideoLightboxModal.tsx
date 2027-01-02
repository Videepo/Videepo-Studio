import { useEffect, useRef, useState } from 'react'
import { Columns2, Pause, Play, SlidersHorizontal, SquarePlay, Volume2, X } from 'lucide-react'
import { mediaUrl } from '../../api/client'
import { formatTimecode, useVideepoStore } from '../../store/useVideepoStore'
import type { MergeOutput } from '../../types/videepo'

export function SyncedMergePlayer({
  merge,
  initialView = 'side-by-side',
  compact = false,
}: {
  merge: MergeOutput
  initialView?: 'single' | 'side-by-side' | 'split-wipe'
  compact?: boolean
}) {
  const [viewMode, setViewMode] = useState<'single' | 'side-by-side' | 'split-wipe'>(initialView)
  // Audio validation rule: only ONE video ever outputs audio; default is Final Rendered video.
  const [audioSource, setAudioSource] = useState<'rendered' | 'original'>('rendered')
  const [playing, setPlaying] = useState(false)
  const [currentTime, setCurrentTime] = useState(0)
  const [duration, setDuration] = useState(merge.duration_sec || 0)
  const [wipePercent, setWipePercent] = useState(50)
  const [playbackRate, setPlaybackRate] = useState(1)

  const renderedRef = useRef<HTMLVideoElement | null>(null)
  const sourceRef = useRef<HTMLVideoElement | null>(null)

  const renderedSrc = mediaUrl.merge(merge.id, 'rendered')
  const sourceSrc = mediaUrl.merge(merge.id, 'source_ref')

  // Enforce strict single-source audio lock
  useEffect(() => {
    const ren = renderedRef.current
    const src = sourceRef.current
    if (ren) {
      ren.muted = viewMode !== 'single' && audioSource === 'original'
      ren.playbackRate = playbackRate
    }
    if (src) {
      // Source ref video is generated video-only (-an), and muted strictly whenever audioSource === 'rendered'
      src.muted = audioSource !== 'original'
      src.playbackRate = playbackRate
    }
  }, [audioSource, viewMode, playbackRate])

  // Synchronize source video to rendered master clock (<40ms drift correction)
  useEffect(() => {
    let raf = 0
    const tick = () => {
      const ren = renderedRef.current
      const src = sourceRef.current
      if (ren) {
        setCurrentTime(ren.currentTime)
        if (ren.duration && !Number.isNaN(ren.duration)) setDuration(ren.duration)
        if (src && viewMode !== 'single') {
          if (Math.abs(src.currentTime - ren.currentTime) > 0.045) {
            src.currentTime = ren.currentTime
          }
          if (!ren.paused && src.paused) {
            src.play().catch(() => {})
          } else if (ren.paused && !src.paused) {
            src.pause()
          }
        }
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [viewMode])

  const togglePlay = async () => {
    const ren = renderedRef.current
    const src = sourceRef.current
    if (!ren) return
    if (ren.paused) {
      if (src && viewMode !== 'single') {
        src.currentTime = ren.currentTime
        src.play().catch(() => {})
      }
      await ren.play().catch(() => {})
      setPlaying(true)
    } else {
      ren.pause()
      if (src) src.pause()
      setPlaying(false)
    }
  }

  const handleSeek = (t: number) => {
    const ren = renderedRef.current
    const src = sourceRef.current
    if (ren) ren.currentTime = t
    if (src) src.currentTime = t
    setCurrentTime(t)
  }

  return (
    <div className="flex flex-col gap-2.5 w-full">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-1 rounded-md bg-[#0e111b] p-0.5 border border-[#262d47]">
          <button
            onClick={() => setViewMode('single')}
            className={`px-2 py-1 rounded flex items-center gap-1 cursor-pointer ${
              viewMode === 'single' ? 'bg-rose-500/20 text-rose-200' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <SquarePlay className="w-3.5 h-3.5" />
            Final Only
          </button>
          <button
            onClick={() => setViewMode('side-by-side')}
            className={`px-2 py-1 rounded flex items-center gap-1 cursor-pointer ${
              viewMode === 'side-by-side' ? 'bg-rose-500/20 text-rose-200' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Columns2 className="w-3.5 h-3.5" />
            Side-by-Side
          </button>
          <button
            onClick={() => setViewMode('split-wipe')}
            className={`px-2 py-1 rounded flex items-center gap-1 cursor-pointer ${
              viewMode === 'split-wipe' ? 'bg-rose-500/20 text-rose-200' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            Split Wipe
          </button>
        </div>

        <div className="flex items-center gap-3 text-[11px] text-slate-400">
          <span className="flex items-center gap-1 text-emerald-300 bg-emerald-500/10 border border-emerald-500/25 px-2 py-0.5 rounded">
            <Volume2 className="w-3 h-3" />
            Audio: Final Rendered (Single Source)
          </span>
          <select
            value={playbackRate}
            onChange={(e) => setPlaybackRate(Number(e.target.value))}
            className="bg-[#0e111b] border border-[#262d47] rounded px-1.5 py-0.5 text-slate-300"
          >
            <option value={0.5}>0.5×</option>
            <option value={1}>1.0×</option>
            <option value={1.5}>1.5×</option>
          </select>
        </div>
      </div>

      {/* Video Stage */}
      {viewMode === 'side-by-side' ? (
        <div className={`grid grid-cols-2 gap-2 bg-black rounded-lg p-1.5 border border-[#23283d] ${compact ? 'h-48' : 'h-[58vh]'}`}>
          <div className="relative h-full bg-black rounded overflow-hidden flex items-center justify-center">
            <video
              ref={sourceRef}
              src={sourceSrc}
              muted
              playsInline
              className="max-h-full max-w-full object-contain"
            />
            <span className="absolute top-2 left-2 text-[10px] px-2 py-0.5 rounded bg-black/75 text-cyan-300 border border-cyan-500/30">
              Original {merge.is_contiguous ? '(Sequenced)' : '(Matched Subset)'} · Muted
            </span>
          </div>
          <div className="relative h-full bg-black rounded overflow-hidden flex items-center justify-center">
            <video
              ref={renderedRef}
              src={renderedSrc}
              playsInline
              onEnded={() => setPlaying(false)}
              className="max-h-full max-w-full object-contain"
            />
            <span className="absolute top-2 left-2 text-[10px] px-2 py-0.5 rounded bg-black/75 text-rose-300 border border-rose-500/30">
              Final Rendered · Audio Master
            </span>
          </div>
        </div>
      ) : viewMode === 'split-wipe' ? (
        <div className={`relative bg-black rounded-lg overflow-hidden border border-[#23283d] flex items-center justify-center ${compact ? 'h-48' : 'h-[58vh]'}`}>
          <video
            ref={renderedRef}
            src={renderedSrc}
            playsInline
            onEnded={() => setPlaying(false)}
            className="max-h-full max-w-full object-contain"
          />
          <div
            className="absolute inset-0 flex items-center justify-center pointer-events-none"
            style={{ clipPath: `inset(0 ${100 - wipePercent}% 0 0)` }}
          >
            <video
              ref={sourceRef}
              src={sourceSrc}
              muted
              playsInline
              className="max-h-full max-w-full object-contain"
            />
          </div>
          <div
            className="absolute top-0 bottom-0 w-0.5 bg-white/80 pointer-events-none"
            style={{ left: `${wipePercent}%` }}
          />
          <input
            type="range"
            min={0}
            max={100}
            value={wipePercent}
            onChange={(e) => setWipePercent(Number(e.target.value))}
            className="absolute bottom-2 left-4 right-4 accent-rose-400 cursor-ew-resize opacity-85"
          />
        </div>
      ) : (
        <div className={`relative bg-black rounded-lg overflow-hidden border border-[#23283d] flex items-center justify-center ${compact ? 'h-48' : 'h-[58vh]'}`}>
          <video
            ref={renderedRef}
            src={renderedSrc}
            playsInline
            onEnded={() => setPlaying(false)}
            className="max-h-full max-w-full object-contain"
          />
        </div>
      )}

      {/* Unified Transport Controls */}
      <div className="flex items-center gap-3 px-2 py-1.5 rounded-lg bg-[#0e111b] border border-[#23283d]">
        <button
          onClick={togglePlay}
          className="p-1.5 rounded-md bg-rose-500/20 hover:bg-rose-500/35 text-rose-200 border border-rose-500/40 cursor-pointer"
        >
          {playing ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
        </button>

        <span className="font-mono text-[11px] text-slate-300 w-24 shrink-0">
          {formatTimecode(currentTime)} / {formatTimecode(duration)}
        </span>

        <input
          type="range"
          min={0}
          max={Math.max(duration, 0.1)}
          step={0.04}
          value={Math.min(currentTime, duration || 0)}
          onChange={(e) => handleSeek(Number(e.target.value))}
          className="flex-1 accent-rose-400 cursor-pointer"
        />

        <span className="text-[10px] text-slate-400 shrink-0">
          {merge.chunk_indices.length} chunks
        </span>
      </div>
    </div>
  )
}

export function VideoLightboxModal() {
  const lightbox = useVideepoStore((s) => s.videoLightbox)
  const setVideoLightbox = useVideepoStore((s) => s.setVideoLightbox)

  useEffect(() => {
    if (!lightbox) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setVideoLightbox(null)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [lightbox])

  if (!lightbox) return null

  return (
    <div
      className="fixed inset-0 z-50 bg-black/85 backdrop-blur-md flex items-center justify-center p-6"
      onClick={() => setVideoLightbox(null)}
    >
      <div
        className="w-full max-w-5xl rounded-xl bg-[#121521] border border-[#2b3350] shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-4 py-3 border-b border-[#23283d] flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold text-white">
              {lightbox.mode === 'single' ? lightbox.title : lightbox.merge.name}
            </h3>
            {lightbox.mode === 'single' && lightbox.subtitle && (
              <p className="text-[11px] text-slate-400">{lightbox.subtitle}</p>
            )}
            {lightbox.mode === 'merge' && (
              <p className="text-[11px] text-slate-400">
                Chunks: {lightbox.merge.chunk_indices.map((i) => `#${String(i).padStart(4, '0')}`).join(', ')}
              </p>
            )}
          </div>
          <button
            onClick={() => setVideoLightbox(null)}
            className="p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-[#22283f] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4">
          {lightbox.mode === 'single' ? (
            <div className="bg-black rounded-lg overflow-hidden flex items-center justify-center max-h-[72vh]">
              <video
                src={lightbox.src}
                controls
                autoPlay
                className="max-h-[70vh] max-w-full object-contain"
              />
            </div>
          ) : (
            <SyncedMergePlayer merge={lightbox.merge} initialView={lightbox.initialView} />
          )}
        </div>
      </div>
    </div>
  )
}
