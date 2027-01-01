import { useEffect, useMemo, useRef, useState } from 'react'
import {
  CheckCircle2,
  Eye,
  Film,
  Loader2,
  MessageSquarePlus,
  Play,
  Search,
  Sliders,
  Sparkles,
  AlertTriangle,
} from 'lucide-react'
import { api, mediaUrl, type NleLayerItem } from '../api/client'
import { formatTimecode, useVideepoStore } from '../store/useVideepoStore'
import type { Chunk, Project } from '../types/videepo'
import { patchProjectNavState, readProjectNavState } from '../utils/sessionMemory'
import { DirectorFeedbackPopover } from './lanes/DirectorFeedbackPopover'

type FilterMode = 'all' | 'rendered' | 'needs_fix' | 'running'

export function MobileReviewDeck({ project }: { project: Project }) {
  const chunks = useVideepoStore((s) => s.chunks)
  const jobs = useVideepoStore((s) => s.jobs)
  const inspector = useVideepoStore((s) => s.inspector)
  const setInspector = useVideepoStore((s) => s.setInspector)
  const setMobileDrawer = useVideepoStore((s) => s.setMobileDrawer)
  const setSelectedChunkIds = useVideepoStore((s) => s.setSelectedChunkIds)
  const upsertJobs = useVideepoStore((s) => s.upsertJobs)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const mainRef = useRef<HTMLElement | null>(null)
  const restoredForProjectRef = useRef<string | null>(null)
  const scrollSaveTimerRef = useRef<number | null>(null)

  const [filter, setFilter] = useState<FilterMode>(() => readProjectNavState(project.id).mobileFilter || 'all')
  const [jumpInput, setJumpInput] = useState('')
  const [visibleCount, setVisibleCount] = useState(20)
  const [sourceModeByChunk, setSourceModeByChunk] = useState<Record<string, boolean>>({})
  const [playingMediaKey, setPlayingMediaKey] = useState<string | null>(null)
  const [queuingByChunk, setQueuingByChunk] = useState<Record<string, string>>({})
  const [feedbackChunk, setFeedbackChunk] = useState<Chunk | null>(null)
  const [nleLayersByChunk, setNleLayersByChunk] = useState<Record<string, NleLayerItem[]>>({})
  const overlayRefs = useRef<Record<string, HTMLVideoElement | null>>({})

  // Load NLE G2+ transparent overlay layers so Mobile Review Deck composites G1 + G2+ live
  useEffect(() => {
    let cancelled = false
    api
      .getNleSequence(project.id)
      .then((st) => {
        if (cancelled) return
        const byChunk: Record<string, NleLayerItem[]> = {}
        const layers = st.revision?.layers || []
        for (const ly of layers) {
          if (!ly.visible || !ly.source_chunk_id) continue
          if (!byChunk[ly.source_chunk_id]) byChunk[ly.source_chunk_id] = []
          byChunk[ly.source_chunk_id].push(ly)
        }
        for (const cid of Object.keys(byChunk)) {
          byChunk[cid].sort((a, b) => {
            const na = Number((a.track || 'G2').slice(1)) || 2
            const nb = Number((b.track || 'G2').slice(1)) || 2
            return na - nb
          })
        }
        setNleLayersByChunk(byChunk)
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
  }, [project.id])

  const activeJobByChunk = useMemo(() => {
    const m = new Map<string, string>()
    for (const j of jobs) {
      if (j.chunk_id && (j.status === 'running' || j.status === 'queued')) {
        m.set(j.chunk_id, j.stage_label || j.job_type)
      }
    }
    return m
  }, [jobs])

  const filtered = useMemo(() => {
    return chunks.filter((c) => {
      const hasVid = c.video_takes.some((v) => v.is_active)
      const activeVid = c.video_takes.find((v) => v.is_active) || c.video_takes[0]
      const activeKf = c.keyframe_takes.find((k) => k.is_active) || c.keyframe_takes[0]
      const qaStatus = activeVid?.params?.vision_qa?.status || activeKf?.params?.vision_qa?.status
      const isRunning = activeJobByChunk.has(c.id)
      if (filter === 'rendered') return hasVid
      if (filter === 'running') return isRunning
      if (filter === 'needs_fix') return qaStatus === 'fail' || qaStatus === 'warn' || (!hasVid && Boolean(activeKf))
      return true
    })
  }, [chunks, filter, activeJobByChunk])

  // Restore last viewed mobile chunk & filter when project chunks load
  useEffect(() => {
    if (chunks.length === 0) return
    if (restoredForProjectRef.current === project.id) return
    restoredForProjectRef.current = project.id

    const saved = readProjectNavState(project.id)
    let targetIdx: number | undefined = saved.mobileChunkIndex
    if (targetIdx == null && (inspector.kind === 'output_chunk' || inspector.kind === 'source_chunk')) {
      const found = chunks.find((c) => c.id === inspector.chunkId)
      if (found) targetIdx = found.chunk_index
    }
    if (targetIdx == null) return

    const pos = filtered.findIndex((c) => c.chunk_index === targetIdx)
    const fallbackPos = pos >= 0 ? pos : chunks.findIndex((c) => c.chunk_index === targetIdx)
    if (fallbackPos < 0) return
    if (pos < 0 && filter !== 'all') {
      setFilter('all')
    }
    if (fallbackPos + 5 > visibleCount) {
      setVisibleCount(fallbackPos + 15)
    }
    const scrollTarget = targetIdx
    window.setTimeout(() => {
      const el = document.getElementById(`mobile-chunk-${scrollTarget}`)
      el?.scrollIntoView({ behavior: 'auto', block: 'start' })
    }, 60)
  }, [project.id, chunks.length])

  // Track the topmost visible chunk on scroll so refresh returns to the exact spot
  const handleDeckScroll = () => {
    if (scrollSaveTimerRef.current != null) {
      window.clearTimeout(scrollSaveTimerRef.current)
    }
    scrollSaveTimerRef.current = window.setTimeout(() => {
      const container = mainRef.current
      if (!container) return
      const containerTop = container.getBoundingClientRect().top + 115
      const cards = container.querySelectorAll<HTMLElement>('[data-mobile-chunk-index]')
      let bestIdx: number | null = null
      let bestDist = Number.POSITIVE_INFINITY
      for (const el of cards) {
        const rect = el.getBoundingClientRect()
        const dist = Math.abs(rect.top - containerTop)
        if (rect.bottom > containerTop && dist < bestDist) {
          bestDist = dist
          bestIdx = Number(el.dataset.mobileChunkIndex)
        }
      }
      if (bestIdx != null && !Number.isNaN(bestIdx)) {
        patchProjectNavState(project.id, { mobileChunkIndex: bestIdx })
      }
    }, 180)
  }

  const handleJump = (e: React.FormEvent) => {
    e.preventDefault()
    const num = parseInt(jumpInput.trim().replace(/^#/, ''), 10)
    if (Number.isNaN(num)) return
    setFilter('all')
    patchProjectNavState(project.id, { mobileFilter: 'all', mobileChunkIndex: num })
    const idx = chunks.findIndex((c) => c.chunk_index === num)
    if (idx < 0) {
      pushToast('info', `Chunk #${num} not found`)
      return
    }
    if (idx + 5 > visibleCount) setVisibleCount(idx + 15)
    window.setTimeout(() => {
      const el = document.getElementById(`mobile-chunk-${num}`)
      el?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }, 40)
  }

  const handleGenKf = async (chunk: Chunk) => {
    if (queuingByChunk[chunk.id] || activeJobByChunk.has(chunk.id)) return
    setQueuingByChunk((prev) => ({ ...prev, [chunk.id]: 'Queuing keyframe...' }))
    try {
      const res: any = await api.queueKeyframes(project.id, { mode: 'single', chunk_ids: [chunk.id] })
      if (Array.isArray(res?.jobs) && res.jobs.length > 0) upsertJobs(res.jobs)
      pushToast('info', `Queued keyframe for Chunk #${String(chunk.chunk_index).padStart(4, '0')}`)
    } catch (err: any) {
      pushToast('error', err?.message || 'Keyframe failed')
    } finally {
      setQueuingByChunk((prev) => {
        const next = { ...prev }
        delete next[chunk.id]
        return next
      })
    }
  }

  const handleRenderClip = async (chunk: Chunk) => {
    if (queuingByChunk[chunk.id] || activeJobByChunk.has(chunk.id)) return
    setQueuingByChunk((prev) => ({ ...prev, [chunk.id]: 'Queuing clip render...' }))
    try {
      const res: any = await api.queueVideos(project.id, { mode: 'single', chunk_ids: [chunk.id] })
      if (Array.isArray(res?.jobs) && res.jobs.length > 0) upsertJobs(res.jobs)
      pushToast('info', `Queued clip render for Chunk #${String(chunk.chunk_index).padStart(4, '0')}`)
    } catch (err: any) {
      pushToast('error', err?.message || 'Clip render failed')
    } finally {
      setQueuingByChunk((prev) => {
        const next = { ...prev }
        delete next[chunk.id]
        return next
      })
    }
  }

  const shown = filtered.slice(0, visibleCount)

  return (
    <main
      ref={mainRef}
      onScroll={handleDeckScroll}
      className="flex-1 min-h-0 overflow-y-auto bg-[#0b0e17] pb-20"
    >
      {/* Sticky Filter + Jump Bar */}
      <div className="sticky top-0 z-20 bg-[#101422]/95 backdrop-blur-md border-b border-[#232b45] px-3 py-2 space-y-2">
        <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar">
          {(
            [
              { id: 'all', label: `All (${chunks.length})` },
              {
                id: 'rendered',
                label: `Rendered (${chunks.filter((c) => c.video_takes.some((v) => v.is_active)).length})`,
              },
              { id: 'needs_fix', label: 'Needs Review' },
              { id: 'running', label: `Active (${activeJobByChunk.size})` },
            ] as const
          ).map((f) => (
            <button
              key={f.id}
              type="button"
              onClick={() => {
                setFilter(f.id)
                setVisibleCount(20)
                patchProjectNavState(project.id, { mobileFilter: f.id })
              }}
              className={`px-3 py-1.5 rounded-full text-xs font-medium whitespace-nowrap border cursor-pointer ${
                filter === f.id
                  ? 'bg-violet-600/35 border-violet-400/60 text-white'
                  : 'bg-[#161c2e] border-[#26304e] text-slate-300'
              }`}
            >
              {f.label}
            </button>
          ))}
        </div>

        <form onSubmit={handleJump} className="flex items-center gap-2">
          <div className="relative flex-1">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="number"
              inputMode="numeric"
              value={jumpInput}
              onChange={(e) => setJumpInput(e.target.value)}
              placeholder="Jump to chunk # (e.g. 99)..."
              className="w-full pl-8 pr-3 py-1.5 rounded-lg bg-[#0b0e17] border border-[#283252] text-xs text-white placeholder:text-slate-500"
            />
          </div>
          <button
            type="submit"
            className="px-3.5 py-1.5 rounded-lg bg-violet-600 hover:bg-violet-500 text-xs font-medium text-white cursor-pointer"
          >
            Go
          </button>
        </form>
      </div>

      {/* Chunk Cards */}
      <div className="p-3 space-y-3">
        {chunks.length === 0 ? (
          <div className="p-8 rounded-xl bg-[#121625] border border-[#252d47] text-center space-y-2">
            <Film className="w-7 h-7 text-slate-500 mx-auto" />
            <div className="text-sm font-medium text-slate-200">No chunks yet</div>
            <div className="text-xs text-slate-400">
              Upload and process a source video from Timeline or Inspector to begin.
            </div>
          </div>
        ) : shown.length === 0 ? (
          <div className="p-8 rounded-xl bg-[#121625] border border-[#252d47] text-center text-xs text-slate-400">
            No chunks match this filter.
          </div>
        ) : (
          shown.map((chunk) => {
            const activeVid = chunk.video_takes.find((v) => v.is_active) || chunk.video_takes[0] || null
            const activeKf = chunk.keyframe_takes.find((k) => k.is_active) || chunk.keyframe_takes[0] || null
            const showingSource = Boolean(sourceModeByChunk[chunk.id])
            const runningLabel = activeJobByChunk.get(chunk.id) || queuingByChunk[chunk.id]
            const qa = activeVid?.params?.vision_qa || activeKf?.params?.vision_qa

            return (
              <div
                key={chunk.id}
                id={`mobile-chunk-${chunk.chunk_index}`}
                data-mobile-chunk-index={chunk.chunk_index}
                className="scroll-mt-28 rounded-xl bg-[#121625] border border-[#252d48] overflow-hidden shadow-lg"
              >
                {/* Card Header */}
                <div className="px-3 py-2 border-b border-[#1f263d] flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="font-mono text-xs font-bold text-white">
                      #{String(chunk.chunk_index).padStart(4, '0')}
                    </span>
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#1b2238] text-slate-300 font-mono">
                      S{chunk.scene_index}
                    </span>
                    <span className="text-[11px] text-slate-400 font-mono truncate">
                      {formatTimecode(chunk.start_sec)}–{formatTimecode(chunk.end_sec)}
                    </span>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    {qa?.score !== undefined && (
                      <span
                        className={`text-[10px] px-1.5 py-0.5 rounded font-semibold flex items-center gap-1 ${
                          qa.status === 'pass'
                            ? 'bg-emerald-500/20 text-emerald-300'
                            : qa.status === 'warn'
                              ? 'bg-amber-500/20 text-amber-300'
                              : 'bg-rose-500/20 text-rose-300'
                        }`}
                      >
                        {qa.status === 'pass' ? (
                          <CheckCircle2 className="w-3 h-3" />
                        ) : (
                          <AlertTriangle className="w-3 h-3" />
                        )}
                        {qa.score}/10
                      </span>
                    )}
                    <button
                      type="button"
                      onClick={() =>
                        setSourceModeByChunk((prev) => ({ ...prev, [chunk.id]: !prev[chunk.id] }))
                      }
                      className={`px-2 py-0.5 rounded text-[10px] font-medium border flex items-center gap-1 cursor-pointer ${
                        showingSource
                          ? 'bg-sky-500/20 border-sky-400/50 text-sky-200'
                          : 'bg-[#1a2138] border-[#2d385c] text-slate-300'
                      }`}
                    >
                      <Eye className="w-3 h-3" />
                      {showingSource ? 'Source' : activeVid ? 'Clip' : activeKf ? 'KF' : 'Source'}
                    </button>
                  </div>
                </div>

                {/* Media Stage (lazy poster image by default; mounts single active <video> only on tap to prevent mobile decoder/socket stalls) */}
                <div className="relative bg-black aspect-video flex items-center justify-center">
                  {(() => {
                    const mediaKey = `${chunk.id}:${showingSource ? 'src' : 'vid'}`
                    const isPlayingHere = playingMediaKey === mediaKey
                    const fallbackPoster = activeKf
                      ? mediaUrl.keyframeTake(activeKf.id)
                      : mediaUrl.chunkKeyframe(chunk.id)

                    if (showingSource) {
                      if (isPlayingHere) {
                        return (
                          <video
                            key={mediaKey}
                            controls
                            autoPlay
                            playsInline
                            poster={mediaUrl.chunkKeyframe(chunk.id)}
                            src={mediaUrl.chunkSource(chunk.id)}
                            onEnded={() => setPlayingMediaKey(null)}
                            className="w-full h-full object-contain"
                          />
                        )
                      }
                      return (
                        <button
                          type="button"
                          onClick={() => {
                            patchProjectNavState(project.id, { mobileChunkIndex: chunk.chunk_index })
                            setPlayingMediaKey(mediaKey)
                          }}
                          className="relative w-full h-full flex items-center justify-center cursor-pointer"
                        >
                          <img
                            src={mediaUrl.chunkKeyframe(chunk.id)}
                            alt={`Source Chunk #${chunk.chunk_index}`}
                            className="w-full h-full object-contain"
                            loading="lazy"
                          />
                          <span className="absolute w-11 h-11 rounded-full bg-cyan-500/90 text-slate-950 flex items-center justify-center shadow-xl">
                            <Play className="w-5 h-5 fill-current ml-0.5" />
                          </span>
                        </button>
                      )
                    }

                    if (activeVid) {
                      const chunkOverlays = nleLayersByChunk[chunk.id] || []
                      const syncOverlays = (baseEl: HTMLVideoElement, action?: 'play' | 'pause' | 'seek') => {
                        for (const ly of chunkOverlays) {
                          const ov = overlayRefs.current[ly.id]
                          if (!ov) continue
                          if (action === 'seek' || Math.abs(ov.currentTime - baseEl.currentTime) > 0.14) {
                            try {
                              ov.currentTime = baseEl.currentTime
                            } catch {}
                          }
                          if (action === 'play') ov.play().catch(() => {})
                          else if (action === 'pause') ov.pause()
                        }
                      }
                      if (isPlayingHere) {
                        return (
                          <div className="relative w-full h-full">
                            <video
                              key={`${activeVid.id}:${mediaKey}`}
                              controls
                              autoPlay
                              playsInline
                              poster={mediaUrl.videoTakePoster(activeVid.id)}
                              src={mediaUrl.videoTake(activeVid.id)}
                              onPlay={(e) => syncOverlays(e.currentTarget, 'play')}
                              onPause={(e) => syncOverlays(e.currentTarget, 'pause')}
                              onSeeked={(e) => syncOverlays(e.currentTarget, 'seek')}
                              onTimeUpdate={(e) => syncOverlays(e.currentTarget)}
                              onEnded={() => setPlayingMediaKey(null)}
                              className="w-full h-full object-contain"
                            />
                            {chunkOverlays.map((ly, idx) => (
                              <video
                                key={ly.id}
                                ref={(el) => {
                                  overlayRefs.current[ly.id] = el
                                }}
                                src={mediaUrl.nleLayerMedia(project.id, ly.file_name)}
                                autoPlay
                                muted
                                playsInline
                                style={{ opacity: ly.opacity, zIndex: 10 + idx }}
                                className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                              />
                            ))}
                          </div>
                        )
                      }
                      return (
                        <button
                          type="button"
                          onClick={() => {
                            patchProjectNavState(project.id, { mobileChunkIndex: chunk.chunk_index })
                            setPlayingMediaKey(mediaKey)
                          }}
                          className="relative w-full h-full flex items-center justify-center cursor-pointer"
                        >
                          <img
                            src={mediaUrl.videoTakePoster(activeVid.id)}
                            onError={(e) => {
                              const img = e.currentTarget
                              if (img.dataset.fbApplied) return
                              img.dataset.fbApplied = '1'
                              img.src = fallbackPoster
                            }}
                            alt={`Rendered Chunk #${chunk.chunk_index}`}
                            className="w-full h-full object-contain"
                            loading="lazy"
                          />
                          {chunkOverlays.length > 0 && (
                            <span className="absolute top-2 left-2 px-1.5 py-0.5 rounded bg-fuchsia-600/85 text-[9.5px] font-semibold text-white border border-fuchsia-300/40 shadow">
                              +G2 Composite
                            </span>
                          )}
                          <span className="absolute w-11 h-11 rounded-full bg-emerald-500/90 text-slate-950 flex items-center justify-center shadow-xl">
                            <Play className="w-5 h-5 fill-current ml-0.5" />
                          </span>
                        </button>
                      )
                    }

                    if (activeKf) {
                      return (
                        <img
                          src={mediaUrl.keyframeTake(activeKf.id)}
                          alt={`Chunk #${chunk.chunk_index}`}
                          className="w-full h-full object-contain"
                          loading="lazy"
                        />
                      )
                    }

                    return (
                      <img
                        src={mediaUrl.chunkKeyframe(chunk.id)}
                        alt={`Source Chunk #${chunk.chunk_index}`}
                        className="w-full h-full object-contain opacity-85"
                        loading="lazy"
                      />
                    )
                  })()}

                  {runningLabel && (
                    <div className="absolute top-2 left-2 right-2 px-2.5 py-1.5 rounded-lg bg-violet-950/90 border border-violet-400/50 text-[11px] text-violet-100 flex items-center gap-2">
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-violet-300 shrink-0" />
                      <span className="truncate">{runningLabel}</span>
                    </div>
                  )}
                </div>

                {/* Touch Action Row */}
                <div className="p-2.5 grid grid-cols-4 gap-2 bg-[#0e1220]">
                  <button
                    type="button"
                    onClick={() => {
                      patchProjectNavState(project.id, { mobileChunkIndex: chunk.chunk_index })
                      setFeedbackChunk(chunk)
                    }}
                    className="col-span-2 min-h-[42px] px-3 rounded-lg bg-cyan-600/25 hover:bg-cyan-600/40 border border-cyan-400/45 text-cyan-100 text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer"
                  >
                    <MessageSquarePlus className="w-4 h-4 text-cyan-300" />
                    Director Note
                  </button>
                  <button
                    type="button"
                    onClick={() => handleGenKf(chunk)}
                    disabled={Boolean(runningLabel)}
                    className="min-h-[42px] px-2 rounded-lg bg-violet-600/20 hover:bg-violet-600/35 disabled:opacity-40 border border-violet-400/35 text-violet-200 text-xs font-medium flex items-center justify-center gap-1 cursor-pointer"
                    title="Generate Keyframe"
                  >
                    <Sparkles className="w-4 h-4" />
                  </button>
                  <div className="grid grid-cols-2 gap-1.5">
                    <button
                      type="button"
                      onClick={() => handleRenderClip(chunk)}
                      disabled={Boolean(runningLabel)}
                      className="min-h-[42px] rounded-lg bg-emerald-600/20 hover:bg-emerald-600/35 disabled:opacity-40 border border-emerald-400/35 text-emerald-200 flex items-center justify-center cursor-pointer"
                      title="Render Video Clip"
                    >
                      <Film className="w-4 h-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedChunkIds([chunk.id])
                        setInspector({ kind: 'output_chunk', chunkId: chunk.id, tab: activeVid ? 'clip' : 'keyframe' })
                        setMobileDrawer('right')
                      }}
                      className="min-h-[42px] rounded-lg bg-[#1a2138] hover:bg-[#232d4c] border border-[#2d385c] text-slate-200 flex items-center justify-center cursor-pointer"
                      title="Open Chunk Inspector"
                    >
                      <Sliders className="w-4 h-4" />
                    </button>
                  </div>
                </div>
              </div>
            )
          })
        )}

        {visibleCount < filtered.length && (
          <button
            type="button"
            onClick={() => setVisibleCount((n) => n + 25)}
            className="w-full py-3 rounded-xl bg-[#161c2e] hover:bg-[#1e2640] border border-[#283354] text-xs font-medium text-slate-200 cursor-pointer"
          >
            Load More ({filtered.length - visibleCount} remaining)
          </button>
        )}
      </div>

      {feedbackChunk && (
        <DirectorFeedbackPopover
          projectId={project.id}
          chunk={feedbackChunk}
          onClose={() => setFeedbackChunk(null)}
        />
      )}
    </main>
  )
}
