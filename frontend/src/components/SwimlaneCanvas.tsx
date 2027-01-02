import { useEffect, useMemo, useRef, useState } from 'react'
import { useVirtualizer } from '@tanstack/react-virtual'
import {
  Check,
  CheckSquare,
  Combine,
  Film,
  Layers,
  Rocket,
  ScanEye,
  Scissors,
  Sparkles,
  Square,
  Video,
  X,
} from 'lucide-react'
import { api } from '../api/client'
import { formatTimecode, useVideepoStore } from '../store/useVideepoStore'
import { patchProjectNavState, readProjectNavState } from '../utils/sessionMemory'
import type { AutopilotQualityProfile, Chunk, JobRecord, Project } from '../types/videepo'
import { MergeLane } from './lanes/MergeLane'
import { OutputChunkCard } from './lanes/OutputChunkCard'
import { SourceChunkAnalysisCard } from './lanes/SourceChunkAnalysisCard'
import { SourceVideoLane } from './lanes/SourceVideoLane'
import { IntroMatcherModal } from './IntroMatcherModal'

const HEADER_W = 224
const COL_W = 248
const COL_GAP = 14
const COL_PITCH = COL_W + COL_GAP

interface MarqueeRect {
  startX: number
  startY: number
  curX: number
  curY: number
  additive: boolean
  baseSelected: string[]
}

function TimelineColumnCell({
  chunk,
  selected,
  onToggleSelect,
  connectorColor,
  connectorPulse = false,
  showConnector = true,
  children,
}: {
  chunk: Chunk
  selected: boolean
  onToggleSelect: (chunkId: string, chunkIndex: number, shiftKey: boolean) => void
  connectorColor?: string
  connectorPulse?: boolean
  showConnector?: boolean
  children: React.ReactNode
}) {
  return (
    <div
      data-column-cell="true"
      onClickCapture={(e) => {
        // Direct Ctrl/Cmd+Click or Shift+Click anywhere on any swimlane card toggles/range-selects!
        if (e.ctrlKey || e.metaKey || e.shiftKey) {
          e.preventDefault()
          e.stopPropagation()
          onToggleSelect(chunk.id, chunk.chunk_index, e.shiftKey)
        }
      }}
      className={`relative h-full rounded-lg group/col transition-all ${
        selected
          ? 'ring-2 ring-cyan-400/85 shadow-[0_0_14px_rgba(34,211,238,0.22)]'
          : ''
      }`}
    >
      {children}

      {/* Direct Mouse-Only Multi-Select Checkbox Pill on Top-Center Border (no badge overlap) */}
      <button
        type="button"
        onClick={(e) => {
          e.stopPropagation()
          onToggleSelect(chunk.id, chunk.chunk_index, e.shiftKey)
        }}
        title="Select/deselect column (Shift+Click for range, or Ctrl+Click any card)"
        className={`absolute -top-2 left-1/2 -translate-x-1/2 z-10 h-4 px-1.5 rounded-full border text-[9px] font-mono flex items-center gap-1 transition-opacity cursor-pointer ${
          selected
            ? 'opacity-100 bg-cyan-400 text-slate-950 border-cyan-300 font-semibold shadow-md'
            : 'opacity-0 group-hover/col:opacity-100 bg-[#131829] text-slate-300 border-[#39456b] hover:border-cyan-400 hover:text-cyan-200'
        }`}
      >
        <span
          className={`w-2.5 h-2.5 rounded-[2px] flex items-center justify-center border ${
            selected ? 'border-slate-900 bg-slate-950/15' : 'border-slate-400'
          }`}
        >
          {selected && <Check className="w-2 h-2 stroke-[3]" />}
        </span>
        #{String(chunk.chunk_index).padStart(4, '0')}
      </button>

      {showConnector && (
        <div
          className={`w-0.5 h-3 mx-auto ${
            selected ? 'bg-cyan-400/70' : connectorColor || 'bg-slate-600/30'
          } ${connectorPulse ? 'animate-pulse' : ''}`}
        />
      )}
    </div>
  )
}

export function SwimlaneCanvas({ project }: { project: Project }) {
  const chunks = useVideepoStore((s) => s.chunks)
  const jobs = useVideepoStore((s) => s.jobs)
  const health = useVideepoStore((s) => s.health)
  const selectedChunkIds = useVideepoStore((s) => s.selectedChunkIds)
  const scrollToChunkIndex = useVideepoStore((s) => s.scrollToChunkIndex)
  const toggleChunkSelection = useVideepoStore((s) => s.toggleChunkSelection)
  const setSelectedChunkIds = useVideepoStore((s) => s.setSelectedChunkIds)
  const selectChunkRangeExpression = useVideepoStore((s) => s.selectChunkRangeExpression)
  const selectAllChunks = useVideepoStore((s) => s.selectAllChunks)
  const clearChunkSelection = useVideepoStore((s) => s.clearChunkSelection)
  const requestScrollToChunk = useVideepoStore((s) => s.requestScrollToChunk)
  const refreshActiveProjectData = useVideepoStore((s) => s.refreshActiveProjectData)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const scrollRef = useRef<HTMLDivElement | null>(null)
  const [jumpInput, setJumpInput] = useState('')
  const [rangeInput, setRangeInput] = useState('')
  const [pinnedLaneWidth, setPinnedLaneWidth] = useState(640)
  const [marquee, setMarquee] = useState<MarqueeRect | null>(null)
  const [mergingAdjacent, setMergingAdjacent] = useState(false)
  const [showIntroMatcher, setShowIntroMatcher] = useState(false)

  const selectedSet = useMemo(() => new Set(selectedChunkIds), [selectedChunkIds])
  const linkedSummary = useMemo(() => {
    let linked = 0
    let ready = 0
    let stale = 0
    for (const c of chunks) {
      if (c.source_link) {
        linked++
        if (c.source_link.ready_to_derive) ready++
        if (c.source_link.is_stale) stale++
      }
    }
    return { linked, ready, stale }
  }, [chunks])

  const mergeEligibility = useMemo(() => {
    if (selectedChunkIds.length < 2 || selectedChunkIds.length > 6) return null
    const sel = chunks
      .filter((c) => selectedSet.has(c.id))
      .sort((a, b) => a.chunk_index - b.chunk_index)
    if (sel.length < 2) return null
    const totalFrames = sel.reduce((acc, c) => acc + (c.original_frame_count || 0), 0)
    const totalDur = Math.max(0.05, sel[sel.length - 1].end_sec - sel[0].start_sec)
    const hasActiveJobs = jobs.some((j) => j.status === 'running' || j.status === 'queued')
    let contiguous = true
    for (let i = 1; i < sel.length; i++) {
      if (sel[i].chunk_index !== sel[i - 1].chunk_index + 1) {
        contiguous = false
        break
      }
    }
    const renderedChunks = sel.filter((c) => c.video_takes.length > 0)
    const renderedTakeCount = renderedChunks.reduce((acc, c) => acc + c.video_takes.length, 0)
    let reason: string | null = null
    if (!contiguous) reason = 'Selected chunks must be contiguous (adjacent) to merge.'
    else if (totalFrames > 641) reason = `Combined length (${totalFrames}f) exceeds 641f safety cap.`
    else if (hasActiveJobs) reason = 'Wait for active jobs to finish before merging chunks.'

    return {
      chunks: sel,
      totalFrames,
      totalDur,
      renderedTakeCount,
      canMerge: reason === null,
      reason,
      spanLabel: `#${String(sel[0].chunk_index).padStart(4, '0')}–#${String(sel[sel.length - 1].chunk_index).padStart(4, '0')}`,
    }
  }, [chunks, jobs, selectedChunkIds.length, selectedSet])

  const handleMergeSelectedAdjacent = async () => {
    if (!mergeEligibility || !mergeEligibility.canMerge || mergingAdjacent) return
    const archiveLine =
      mergeEligibility.renderedTakeCount > 0
        ? `• Non-destructively preserves ${mergeEligibility.renderedTakeCount} rendered take(s) via OTIO frame ranges (auto-concatenates full spans or enables 1-click delta extension).\n`
        : ''
    const ok = window.confirm(
      `Merge ${mergeEligibility.chunks.length} adjacent chunks (${mergeEligibility.spanLabel}) into 1 chunk (${mergeEligibility.totalFrames}f · ${mergeEligibility.totalDur.toFixed(1)}s)?\n\n` +
        archiveLine +
        `• Keeps the first chunk's source & stylized keyframe and unions character tags.\n` +
        `• Automatically queues a quick re-analysis for the combined chunk.`,
    )
    if (!ok) return
    setMergingAdjacent(true)
    try {
      const res = await api.mergeAdjacentChunks(project.id, {
        chunk_ids: mergeEligibility.chunks.map((c) => c.id),
        auto_reanalyze: true,
        preserve_astra_analyses: true,
        archive_rendered_takes: mergeEligibility.renderedTakeCount > 0,
      })
      clearChunkSelection()
      await refreshActiveProjectData()
      pushToast(
        'success',
        `Merged ${mergeEligibility.spanLabel} into 1 chunk (${res.before_chunk_count} → ${res.after_chunk_count})${res.reanalyze_queued > 0 ? ' · re-analysis queued' : ''}`,
      )
    } catch (e: any) {
      pushToast('error', e?.message || 'Failed to merge selected chunks')
    } finally {
      setMergingAdjacent(false)
    }
  }

  useEffect(() => {
    const el = scrollRef.current
    if (!el) return
    const update = () => {
      setPinnedLaneWidth(Math.max(320, el.clientWidth - HEADER_W - 28))
    }
    update()
    const ro = new ResizeObserver(update)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  // Keyboard shortcut: Esc clears selection when no modal is open
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && selectedChunkIds.length > 0) {
        const tag = (e.target as HTMLElement)?.tagName
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
        const st = useVideepoStore.getState()
        if (!st.keyframeLightbox && !st.videoLightbox && !st.showNewProjectModal && !st.showAssetModal) {
          clearChunkSelection()
        }
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [selectedChunkIds.length, clearChunkSelection])

  // Rubber-band marquee drag selection across the timeline viewport
  useEffect(() => {
    if (!marquee) return
    const el = scrollRef.current
    if (!el) return

    const onMove = (e: MouseEvent) => {
      const rect = el.getBoundingClientRect()
      const curX = e.clientX - rect.left + el.scrollLeft
      const curY = e.clientY - rect.top + el.scrollTop
      setMarquee((prev) => (prev ? { ...prev, curX, curY } : null))

      const leftX = Math.min(marquee.startX, curX)
      const rightX = Math.max(marquee.startX, curX)
      if (rightX - leftX < 6) return

      // Columns start at HEADER_W + 12 + index * COL_PITCH with width COL_W
      const hitIds: string[] = []
      for (let i = 0; i < chunks.length; i++) {
        const colLeft = HEADER_W + 12 + i * COL_PITCH
        const colRight = colLeft + COL_W
        if (colRight >= leftX && colLeft <= rightX) {
          hitIds.push(chunks[i].id)
        }
      }
      if (marquee.additive) {
        setSelectedChunkIds([...marquee.baseSelected, ...hitIds])
      } else {
        setSelectedChunkIds(hitIds)
      }
    }

    const onUp = () => setMarquee(null)
    window.addEventListener('mousemove', onMove)
    window.addEventListener('mouseup', onUp)
    return () => {
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mouseup', onUp)
    }
  }, [marquee, chunks, setSelectedChunkIds])

  const handleCanvasMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (e.button !== 0 || chunks.length === 0) return
    const target = e.target as HTMLElement
    // Start rubber-band marquee only when dragging on empty canvas / lane backdrop / ruler background
    if (
      target.closest('button, input, select, textarea, video, a, [data-column-cell="true"], [data-no-marquee="true"]')
    ) {
      return
    }
    const el = scrollRef.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    const x = e.clientX - rect.left + el.scrollLeft
    const y = e.clientY - rect.top + el.scrollTop
    if (x < HEADER_W) return
    setMarquee({
      startX: x,
      startY: y,
      curX: x,
      curY: y,
      additive: e.shiftKey || e.ctrlKey || e.metaKey,
      baseSelected: selectedChunkIds,
    })
  }

  // Map active (running/queued) jobs per chunk & type for instant lookup
  const activeJobMap = useMemo(() => {
    const anMap = new Map<string, JobRecord>()
    const kfMap = new Map<string, JobRecord>()
    const vidMap = new Map<string, JobRecord>()
    for (const j of jobs) {
      if (j.status !== 'running' && j.status !== 'queued') continue
      if (!j.chunk_id) continue
      if (j.job_type === 'analyze' && !anMap.has(j.chunk_id)) anMap.set(j.chunk_id, j)
      if (j.job_type === 'keyframe' && !kfMap.has(j.chunk_id)) kfMap.set(j.chunk_id, j)
      if (
        (j.job_type === 'video' || j.job_type === 'vfx_restyle' || j.job_type === 'local_vfx') &&
        !vidMap.has(j.chunk_id)
      ) {
        vidMap.set(j.chunk_id, j)
      }
    }
    return { anMap, kfMap, vidMap }
  }, [jobs])

  const anyAnRunning = jobs.some(
    (j) => j.job_type === 'analyze' && (j.status === 'running' || j.status === 'queued'),
  )
  const anyKfRunning = jobs.some(
    (j) => j.job_type === 'keyframe' && (j.status === 'running' || j.status === 'queued'),
  )
  const anyVidRunning = jobs.some(
    (j) =>
      (j.job_type === 'video' || j.job_type === 'vfx_restyle' || j.job_type === 'local_vfx') &&
      (j.status === 'running' || j.status === 'queued'),
  )

  const colVirtualizer = useVirtualizer({
    horizontal: true,
    count: chunks.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => COL_PITCH,
    overscan: 3,
    scrollPaddingStart: HEADER_W,
  })

  // Persist & restore horizontal Swimlane scroll position per project across refreshes
  const restoredScrollProjRef = useRef<string | null>(null)
  useEffect(() => {
    const el = scrollRef.current
    if (!el || chunks.length === 0) return
    if (restoredScrollProjRef.current === project.id) return
    restoredScrollProjRef.current = project.id
    const saved = readProjectNavState(project.id)
    if (typeof saved.scrollLeft === 'number' && saved.scrollLeft > 0) {
      requestAnimationFrame(() => {
        if (scrollRef.current) scrollRef.current.scrollLeft = saved.scrollLeft!
      })
    }
  }, [project.id, chunks.length])

  useEffect(() => {
    const el = scrollRef.current
    if (!el) return
    let timer: number | undefined
    const onScroll = () => {
      if (timer) window.clearTimeout(timer)
      timer = window.setTimeout(() => {
        if (scrollRef.current) {
          patchProjectNavState(project.id, { scrollLeft: Math.round(scrollRef.current.scrollLeft) })
        }
      }, 150)
    }
    el.addEventListener('scroll', onScroll, { passive: true })
    return () => {
      el.removeEventListener('scroll', onScroll)
      if (timer) window.clearTimeout(timer)
    }
  }, [project.id])

  useEffect(() => {
    if (scrollToChunkIndex === null) return
    const idx = chunks.findIndex((c) => c.chunk_index === scrollToChunkIndex)
    if (idx >= 0) {
      colVirtualizer.scrollToIndex(idx, { align: 'start' })
    }
    requestScrollToChunk(null)
  }, [scrollToChunkIndex, chunks, colVirtualizer, requestScrollToChunk])

  const virtualCols = colVirtualizer.getVirtualItems()
  const timelineWidth = Math.max(colVirtualizer.getTotalSize() + 48, 760)

  const selectedRenderedCount = useMemo(
    () => chunks.filter((c) => selectedSet.has(c.id) && c.video_takes.some((v) => v.is_active)).length,
    [chunks, selectedSet],
  )
  const analyzedCount = useMemo(() => chunks.filter((c) => Boolean(c.analysis)).length, [chunks])
  const kfDoneCount = useMemo(
    () => chunks.filter((c) => c.keyframe_takes.some((k) => k.is_active)).length,
    [chunks],
  )
  const vidDoneCount = useMemo(
    () => chunks.filter((c) => c.video_takes.some((v) => v.is_active)).length,
    [chunks],
  )

  const lookRefCandidates = useMemo(
    () => chunks.filter((c) => c.video_takes.some((v) => v.is_active) || c.keyframe_takes.some((k) => k.is_active)),
    [chunks],
  )

  const handleBulkMatchLook = async (refChunkId: string) => {
    if (selectedChunkIds.length === 0) return
    const targetIds = selectedChunkIds.filter((id) => id !== refChunkId)
    if (targetIds.length === 0) return
    try {
      await api.bulkUpdateChunks(project.id, targetIds, {
        look_ref_chunk_id: refChunkId || null,
        look_ref_frame_mode: 'last',
      })
      await useVideepoStore.getState().refreshActiveProjectData()
      if (refChunkId) {
        const refC = chunks.find((c) => c.id === refChunkId)
        pushToast(
          'success',
          `Locked ${targetIds.length} column(s) to match look from Chunk #${String(refC?.chunk_index ?? 0).padStart(4, '0')}`,
        )
      } else {
        pushToast('info', `Cleared continuity look ref on ${targetIds.length} column(s)`)
      }
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const handleBulkAnalyze = async (mode: 'all_unanalyzed' | 'selected' | 'all') => {
    try {
      const res = await api.queueAnalysis(project.id, {
        mode,
        chunk_ids: mode === 'selected' ? selectedChunkIds : [],
      })
      if (res.queued_count === 0) {
        pushToast('info', 'All keyframes are already analyzed')
      } else {
        pushToast('success', `Queued ${res.queued_count} chunk(s) for Frame + Motion Analysis`)
      }
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const handleAcceptAllRecs = async () => {
    try {
      const res = await api.acceptAllRecommendations(project.id, 0.65)
      await useVideepoStore.getState().refreshActiveProjectData()
      pushToast(
        'success',
        res.accepted_chunks > 0
          ? `Accepted recommended sheets on ${res.accepted_chunks} chunk(s)`
          : 'No pending medium/high recommendations to accept',
      )
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const handleBulkKeyframes = async (mode: 'all_ungenerated' | 'selected') => {
    try {
      const res = await api.queueKeyframes(project.id, {
        mode,
        chunk_ids: mode === 'selected' ? selectedChunkIds : [],
      })
      if (res.queued_count === 0) {
        pushToast('info', 'No ungenerated keyframes to queue')
      } else {
        pushToast('success', `Queued ${res.queued_count} keyframe render(s)`)
      }
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const handleBulkVideos = async (mode: 'selected' | 'all_unrendered' | 'all') => {
    try {
      const res = await api.queueVideos(project.id, {
        mode,
        chunk_ids: mode === 'selected' ? selectedChunkIds : [],
      })
      if (res.queued_count === 0) {
        pushToast('info', 'No video chunks queued')
      } else {
        pushToast('success', `Queued ${res.queued_count} video chunk render(s)`)
      }
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const autopilotQuality = useVideepoStore((s) => s.autopilotQuality)
  const setAutopilotQuality = useVideepoStore((s) => s.setAutopilotQuality)
  const currentUser = useVideepoStore((s) => s.currentUser)
  const isAdmin = !currentUser || currentUser.role === 'admin'
  const anyAutopilotRunning = jobs.some(
    (j) => j.job_type === 'autopilot' && (j.status === 'running' || j.status === 'queued'),
  )

  const handleAutopilot = async () => {
    try {
      const mode = selectedChunkIds.length > 0 ? 'selected' : 'all_unrendered'
      const res = await api.queueAutopilot(project.id, {
        mode,
        chunk_ids: mode === 'selected' ? selectedChunkIds : [],
        quality_profile: autopilotQuality,
      })
      if (!res.queued) {
        pushToast('info', 'No chunks left for Autopilot')
      } else {
        pushToast(
          'success',
          `Autopilot (${autopilotQuality === 'cinema_qa' ? 'Cinema + QA' : autopilotQuality}) queued for ${res.chunk_count} chunk(s)`,
        )
      }
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const handleMergeSelected = async () => {
    const readyIds = chunks
      .filter((c) => selectedSet.has(c.id) && c.video_takes.some((v) => v.is_active))
      .map((c) => c.id)
    if (readyIds.length === 0) {
      pushToast('info', 'None of the selected columns have a rendered video clip yet')
      return
    }
    try {
      await api.createMerge(project.id, { scope: 'selected', chunk_ids: readyIds })
      pushToast('info', `Queued chronological merge of ${readyIds.length} selected chunk(s)...`)
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const handleJumpSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    const parsed = parseInt(jumpInput, 10)
    if (!Number.isNaN(parsed)) {
      requestScrollToChunk(parsed)
    }
  }

  const handleRangeSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    const count = selectChunkRangeExpression(rangeInput)
    if (count > 0) {
      pushToast('info', `Selected ${count} column(s) (${rangeInput})`)
    } else if (rangeInput.trim()) {
      pushToast('error', 'Enter chunk numbers or ranges like 0-10 or 234-239')
    }
  }

  const handleSelectFilter = (filter: 'unanalyzed' | 'missing_kf' | 'unrendered') => {
    let ids: string[] = []
    if (filter === 'unanalyzed') {
      ids = chunks.filter((c) => !c.analysis).map((c) => c.id)
    } else if (filter === 'missing_kf') {
      ids = chunks.filter((c) => !c.keyframe_takes.some((k) => k.is_active)).map((c) => c.id)
    } else {
      ids = chunks.filter((c) => !c.video_takes.some((v) => v.is_active)).map((c) => c.id)
    }
    setSelectedChunkIds(ids)
    pushToast('info', `Selected ${ids.length} column(s)`)
  }

  return (
    <main className="flex-1 min-w-0 flex flex-col overflow-hidden studio-dot-grid relative">
      {/* Top Canvas Toolbar + Timeline Minimap */}
      <div className="shrink-0 border-b border-[#23283d] bg-[#10131e]/95 px-3 py-2 flex flex-wrap items-center justify-between gap-2.5">
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          <span className="text-slate-400">
            <strong className="text-slate-100">{chunks.length}</strong> chunks
          </span>
          {chunks.length > 0 && (
            <>
              <div className="h-4 w-px bg-[#242a40] mx-0.5" />
              <form onSubmit={handleJumpSubmit} className="flex items-center">
                <input
                  value={jumpInput}
                  onChange={(e) => setJumpInput(e.target.value)}
                  placeholder="Jump #"
                  title="Jump timeline to chunk number"
                  className="w-16 px-2 py-0.5 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] font-mono text-slate-200 focus:outline-none focus:border-cyan-500"
                />
              </form>
              <form onSubmit={handleRangeSubmit} className="flex items-center gap-1">
                <input
                  value={rangeInput}
                  onChange={(e) => setRangeInput(e.target.value)}
                  placeholder="Select 234-240"
                  title="Select chunks by number or range (e.g. 0-10, 15, 234-239) and press Enter"
                  className="w-28 px-2 py-0.5 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] font-mono text-cyan-200 focus:outline-none focus:border-cyan-400"
                />
              </form>
              <button
                onClick={selectAllChunks}
                className="px-2 py-0.5 rounded bg-[#181d2e] hover:bg-[#222940] text-[11px] text-slate-300 border border-[#29314c] cursor-pointer"
              >
                All
              </button>
              <select
                value=""
                onChange={(e) => {
                  if (e.target.value) handleSelectFilter(e.target.value as any)
                }}
                title="Quick-select columns by status"
                className="px-1.5 py-0.5 rounded bg-[#181d2e] border border-[#29314c] text-[11px] text-slate-300 cursor-pointer"
              >
                <option value="">Select by…</option>
                <option value="unanalyzed">Unanalyzed (Lane 2)</option>
                <option value="missing_kf">Missing Keyframe (Lane 3)</option>
                <option value="unrendered">Unrendered Clip (Lane 3)</option>
              </select>
              <button
                type="button"
                onClick={() => setShowIntroMatcher(true)}
                title="Match Intro clips to longer episode scenes and slice directly from Parent renders"
                className="px-2 py-0.5 rounded bg-cyan-500/15 hover:bg-cyan-500/25 text-[11px] text-cyan-200 border border-cyan-400/40 flex items-center gap-1 cursor-pointer"
              >
                <Scissors className="w-3 h-3" />
                Intro Matcher
                {linkedSummary.linked > 0 && (
                  <span
                    className={`px-1 rounded font-mono text-[10px] ${
                      linkedSummary.stale > 0
                        ? 'bg-amber-500/30 text-amber-200'
                        : linkedSummary.ready > 0
                          ? 'bg-emerald-500/30 text-emerald-200'
                          : 'bg-black/35 text-cyan-200'
                    }`}
                  >
                    {linkedSummary.linked}
                  </span>
                )}
              </button>
              {selectedChunkIds.length > 0 && (
                <button
                  onClick={clearChunkSelection}
                  className="px-2 py-0.5 rounded bg-cyan-500/20 hover:bg-cyan-500/30 text-[11px] text-cyan-200 border border-cyan-400/45 flex items-center gap-1 cursor-pointer"
                >
                  <X className="w-3 h-3" />
                  Clear ({selectedChunkIds.length})
                </button>
              )}
              {mergeEligibility && (
                <button
                  type="button"
                  onClick={handleMergeSelectedAdjacent}
                  disabled={!mergeEligibility.canMerge || mergingAdjacent}
                  title={
                    mergeEligibility.reason ||
                    `Merge ${mergeEligibility.spanLabel} into 1 chunk (${mergeEligibility.totalFrames}f · ${mergeEligibility.totalDur.toFixed(1)}s)`
                  }
                  className={`px-2 py-0.5 rounded text-[11px] border flex items-center gap-1 transition-colors ${
                    mergeEligibility.canMerge && !mergingAdjacent
                      ? 'bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-200 border-emerald-400/45 cursor-pointer'
                      : 'bg-[#181d2e] text-slate-500 border-[#29314c] cursor-not-allowed'
                  }`}
                >
                  <Combine className="w-3 h-3" />
                  {mergingAdjacent
                    ? 'Merging…'
                    : `Merge ${mergeEligibility.chunks.length} (${mergeEligibility.totalFrames}f · ${mergeEligibility.totalDur.toFixed(1)}s)`}
                </button>
              )}
            </>
          )}
        </div>

        {/* Clickable Timeline Minimap */}
        {chunks.length > 0 && (
          <div
            title="Click anywhere on timeline minimap to jump"
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect()
              const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
              const targetIdx = Math.min(chunks.length - 1, Math.floor(ratio * chunks.length))
              requestScrollToChunk(chunks[targetIdx].chunk_index)
            }}
            className="flex-1 max-w-sm min-w-[140px] h-4 rounded bg-[#0b0d14] border border-[#252c44] overflow-hidden flex cursor-pointer"
          >
            {chunks.length <= 200 ? (
              chunks.map((c) => {
                const hasVid = c.video_takes.some((v) => v.is_active)
                const hasKf = c.keyframe_takes.some((k) => k.is_active)
                const isSel = selectedSet.has(c.id)
                const bg = isSel
                  ? 'bg-cyan-400'
                  : hasVid
                    ? 'bg-emerald-500/80'
                    : hasKf
                      ? 'bg-violet-500/75'
                      : c.analysis
                        ? 'bg-indigo-500/70'
                        : 'bg-slate-700/35'
                return <div key={c.id} className={`flex-1 h-full border-r border-black/30 ${bg}`} />
              })
            ) : (
              Array.from({ length: 120 }).map((_, b) => {
                const start = Math.floor((b / 120) * chunks.length)
                const end = Math.max(start + 1, Math.floor(((b + 1) / 120) * chunks.length))
                const slice = chunks.slice(start, end)
                const anySel = slice.some((c) => selectedSet.has(c.id))
                const anyVid = slice.some((c) => c.video_takes.some((v) => v.is_active))
                const anyKf = slice.some((c) => c.keyframe_takes.some((k) => k.is_active))
                const anyAn = slice.some((c) => Boolean(c.analysis))
                const bg = anySel
                  ? 'bg-cyan-400'
                  : anyVid
                    ? 'bg-emerald-500/80'
                    : anyKf
                      ? 'bg-violet-500/75'
                      : anyAn
                        ? 'bg-indigo-500/70'
                        : 'bg-slate-700/35'
                return <div key={b} className={`flex-1 h-full ${bg}`} />
              })
            )}
          </div>
        )}

        <div className="hidden xl:flex items-center gap-2 text-[10px] text-slate-400">
          <span className="text-slate-500">Multi-select: Ctrl/Shift+Click card · drag empty space</span>
        </div>
      </div>

      {/* 2D Scrollable Swimlane Graph Viewport (↕ Swimlanes · ↔ Timeline) */}
      <div
        ref={scrollRef}
        onMouseDown={handleCanvasMouseDown}
        className={`flex-1 overflow-auto relative ${marquee ? 'select-none' : ''}`}
      >
        <div style={{ width: HEADER_W + timelineWidth, minWidth: '100%' }} className="relative pb-20">
          {/* Rubber-Band Marquee Overlay */}
          {marquee && (
            <div
              className="pointer-events-none absolute z-50 border border-cyan-400 bg-cyan-400/15 rounded-sm"
              style={{
                left: Math.min(marquee.startX, marquee.curX),
                top: Math.min(marquee.startY, marquee.curY),
                width: Math.abs(marquee.curX - marquee.startX),
                height: Math.abs(marquee.curY - marquee.startY),
              }}
            />
          )}

          {/* STICKY TOP COLUMN RULER */}
          <div className="sticky top-0 z-30 flex border-b border-[#242b42] bg-[#0f121d]/95 backdrop-blur-sm h-11">
            <div
              style={{ width: HEADER_W }}
              className="sticky left-0 z-40 shrink-0 border-r border-[#242b42] bg-[#0f121d] px-3 flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-slate-400"
            >
              <span className="flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-cyan-400" />
                Swimlanes
              </span>
              <span className="text-[10px] font-normal text-slate-500">↔ Timeline</span>
            </div>

            <div className="relative flex-1" style={{ width: timelineWidth }}>
              {chunks.length === 0 ? (
                <div className="h-full px-4 flex items-center text-xs text-slate-500">
                  Process a source video in Swimlane 1 to populate timeline-pinned columns
                </div>
              ) : (
                virtualCols.map((vc) => {
                  const chunk = chunks[vc.index]
                  const checked = selectedSet.has(chunk.id)
                  return (
                    <div
                      key={chunk.id}
                      style={{
                        position: 'absolute',
                        left: vc.start + 12,
                        width: COL_W,
                        top: 0,
                        bottom: 0,
                      }}
                      className={`px-2 flex items-center justify-between border-r border-[#1f253a] transition-colors ${
                        checked ? 'bg-cyan-500/20 border-b-2 border-b-cyan-400' : ''
                      }`}
                    >
                      <button
                        onClick={(e) => toggleChunkSelection(chunk.id, chunk.chunk_index, e.shiftKey)}
                        title="Select column (Shift+Click for range)"
                        className="flex items-center gap-1.5 text-xs cursor-pointer group"
                      >
                        <CheckSquare
                          className={`w-3.5 h-3.5 ${
                            checked ? 'text-cyan-400' : 'text-slate-600 group-hover:text-slate-400'
                          }`}
                        />
                        <span className={`font-mono font-semibold ${checked ? 'text-cyan-200' : 'text-slate-200'}`}>
                          #{String(chunk.chunk_index).padStart(4, '0')}
                        </span>
                      </button>

                      <div className="flex items-center gap-1.5 text-[10px]">
                        <span className="px-1.5 py-0.5 rounded bg-[#181e30] text-slate-300 border border-[#27304b]">
                          S{chunk.scene_index}
                          {chunk.sub_chunk_count > 1 ? `·${chunk.sub_chunk_index + 1}/${chunk.sub_chunk_count}` : ''}
                        </span>
                        <span className="font-mono text-slate-400">{formatTimecode(chunk.start_sec)}</span>
                      </div>
                    </div>
                  )
                })
              )}
            </div>
          </div>

          {/* ================= SWIMLANE 1: SOURCE VIDEO ================= */}
          <div className="flex border-b border-[#22283d] min-h-[168px]" data-no-marquee="true">
            <div
              style={{ width: HEADER_W }}
              className="sticky left-0 z-20 shrink-0 border-r border-[#242b42] bg-[#101420]/95 backdrop-blur-sm p-3 flex flex-col justify-between border-l-4 border-l-sky-400"
            >
              <div>
                <div className="flex items-center gap-1.5 text-xs font-semibold text-sky-300">
                  <Video className="w-4 h-4" />
                  1. Source Video
                </div>
                <p className="text-[11px] text-slate-400 mt-1 leading-snug">
                  Drop or attach master video. Process to split into timeline chunks.
                </p>
              </div>
              <span className="text-[10px] text-slate-500">Drag & Drop · Inline / ⤢</span>
            </div>

            <div className="flex-1 p-3">
              <div
                style={{ left: HEADER_W + 12, width: pinnedLaneWidth }}
                className="sticky h-[144px]"
              >
                <SourceVideoLane project={project} />
              </div>
            </div>
          </div>

          {/* ================= SWIMLANE 2: SOURCE CHUNK AND ANALYSIS (TIMELINE PIN) ================= */}
          <div className="flex border-b border-[#22283d] h-[324px]">
            <div
              style={{ width: HEADER_W }}
              className="sticky left-0 z-20 shrink-0 border-r border-[#242b42] bg-[#101420]/95 backdrop-blur-sm p-3 flex flex-col justify-between border-l-4 border-l-cyan-400"
            >
              <div>
                <div className="flex items-center justify-between gap-1">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-cyan-300 leading-tight">
                    <ScanEye className="w-4 h-4 shrink-0" />
                    <span>2. Source Chunk and Analysis</span>
                  </div>
                  <span className="text-[9px] uppercase px-1.5 py-0.5 rounded bg-indigo-500/15 text-indigo-200 border border-indigo-500/30 shrink-0">
                    {project.vision_analysis_quality || 'high'}
                  </span>
                </div>
                <p className="text-[10px] text-slate-400 mt-1.5 leading-snug">
                  Timeline anchor chunks with original audio, selected keyframe preview, and Scene + Motion analysis grounding Output Chunk (Lane 3).
                </p>
                <div className="mt-2 flex items-center justify-between text-[10px] px-2 py-1 rounded bg-[#151a2b] border border-[#232b45]">
                  <span className="text-cyan-300/90 font-medium">{chunks.length} chunks</span>
                  <span className="text-indigo-300/90">{analyzedCount} analyzed</span>
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="flex gap-1">
                  <button
                    onClick={() => handleBulkAnalyze('all_unanalyzed')}
                    disabled={chunks.length === 0}
                    className="flex-1 py-1 px-2 rounded bg-indigo-600/85 hover:bg-indigo-500 disabled:opacity-35 text-[11px] font-medium text-white cursor-pointer"
                  >
                    Analyze Missing
                  </button>
                  <button
                    onClick={() => handleBulkAnalyze('all')}
                    disabled={chunks.length === 0}
                    title="Re-analyze all chunks (frame + motion + characters)"
                    className="py-1 px-2 rounded bg-[#181d34] hover:bg-[#232a4a] disabled:opacity-35 text-[10px] text-indigo-200 border border-indigo-500/35 cursor-pointer"
                  >
                    All
                  </button>
                </div>
                <div className="flex gap-1">
                  <button
                    onClick={() => handleBulkAnalyze('selected')}
                    disabled={selectedChunkIds.length === 0}
                    className="flex-1 py-1 px-1.5 rounded bg-[#181d34] hover:bg-[#232a4a] disabled:opacity-35 text-[10px] text-indigo-200 border border-indigo-500/35 cursor-pointer"
                  >
                    Sel ({selectedChunkIds.length})
                  </button>
                  {anyAnRunning ? (
                    <button
                      onClick={() => api.stopAllJobs(project.id, 'analyze')}
                      className="py-1 px-2 rounded bg-rose-500/25 hover:bg-rose-500/40 text-[10px] text-rose-200 border border-rose-500/40 flex items-center gap-1 cursor-pointer"
                    >
                      <Square className="w-2.5 h-2.5 fill-current" />
                      Stop
                    </button>
                  ) : (
                    <button
                      onClick={handleAcceptAllRecs}
                      disabled={chunks.length === 0}
                      title="Accept all suggested character recommendations (≥65%)"
                      className="py-1 px-2 rounded bg-[#181d2e] hover:bg-[#232b42] disabled:opacity-35 text-[10px] text-emerald-300 border border-emerald-500/30 cursor-pointer"
                    >
                      Accept
                    </button>
                  )}
                </div>
              </div>
            </div>

            <div className="relative flex-1" style={{ width: timelineWidth }}>
              {chunks.length === 0 ? (
                <div className="h-full px-5 flex items-center text-xs text-slate-500">
                  Waiting for source video processing...
                </div>
              ) : (
                virtualCols.map((vc) => {
                  const chunk = chunks[vc.index]
                  const activeJob = activeJobMap.anMap.get(chunk.id)
                  return (
                    <div
                      key={chunk.id}
                      style={{
                        position: 'absolute',
                        left: vc.start + 12,
                        width: COL_W,
                        top: 10,
                        bottom: 10,
                      }}
                    >
                      <TimelineColumnCell
                        chunk={chunk}
                        selected={selectedSet.has(chunk.id)}
                        onToggleSelect={toggleChunkSelection}
                        connectorColor={activeJob ? 'bg-indigo-400' : 'bg-cyan-500/30'}
                        connectorPulse={Boolean(activeJob)}
                      >
                        <SourceChunkAnalysisCard chunk={chunk} activeJob={activeJob} />
                      </TimelineColumnCell>
                    </div>
                  )
                })
              )}
            </div>
          </div>

          {/* ================= SWIMLANE 3: OUTPUT CHUNK (STYLIZED KEYFRAMES + RENDERED CLIPS) ================= */}
          <div className="flex border-b border-[#22283d] h-[270px]">
            <div
              style={{ width: HEADER_W }}
              className="sticky left-0 z-20 shrink-0 border-r border-[#242b42] bg-[#101420]/95 backdrop-blur-sm p-3 flex flex-col justify-between border-l-4 border-l-violet-400"
            >
              <div>
                <div className="flex items-center gap-1.5 text-xs font-semibold text-violet-300">
                  <Sparkles className="w-4 h-4 text-violet-400" />
                  3. Output Chunk
                </div>
                <p className="text-[10px] text-slate-400 mt-1 leading-snug">
                  {project.default_image_model === 'flux2_dev' ? 'FLUX.2' : 'Qwen'} keyframes +{' '}
                  {project.default_video_model === 'ltx23' ? 'LTX-2.3' : 'Wan 2.2'} clips with original audio.
                </p>
                <div className="mt-1.5 flex items-center justify-between text-[10px] px-2 py-1 rounded bg-[#151a2b] border border-[#232b45]">
                  <span className="text-violet-300/90 font-medium">{kfDoneCount} KF</span>
                  <span className="text-emerald-300/90 font-medium">{vidDoneCount} Clips</span>
                </div>
              </div>

              <div className="space-y-1.5">
                {/* 1-Click Autopilot Bar */}
                <div className="p-1.5 rounded-lg bg-gradient-to-r from-cyan-950/60 to-violet-950/60 border border-cyan-500/35 space-y-1">
                  <div className="flex items-center gap-1">
                    {isAdmin && (
                      <select
                        value={autopilotQuality}
                        onChange={(e) => setAutopilotQuality(e.target.value as AutopilotQualityProfile)}
                        title="Autopilot Quality Profile"
                        className="flex-1 min-w-0 px-1 py-0.5 rounded bg-[#0c0f18] border border-[#2a3352] text-[9px] text-cyan-100"
                      >
                        <option value="cinema_qa">Cinema + Astra QA</option>
                        <option value="balanced">Balanced Auto</option>
                        <option value="fast">Fast Draft</option>
                      </select>
                    )}
                    {anyAutopilotRunning ? (
                      <button
                        onClick={() => api.stopAllJobs(project.id, 'autopilot')}
                        className={`${isAdmin ? '' : 'w-full justify-center'} py-0.5 px-1.5 rounded bg-rose-500/30 hover:bg-rose-500/50 text-[10px] text-rose-100 border border-rose-500/50 flex items-center gap-0.5 cursor-pointer`}
                      >
                        <Square className="w-2.5 h-2.5 fill-current" />
                        Stop
                      </button>
                    ) : (
                      <button
                        onClick={handleAutopilot}
                        disabled={chunks.length === 0}
                        title={
                          isAdmin
                            ? 'Hands-off Analyze → Keyframe → Clip → Astra QA (with 1x auto-retry)'
                            : 'Automatically generate stylized keyframes and video clips using FLUX.2 + LTX-2.3'
                        }
                        className={`${isAdmin ? 'shrink-0' : 'w-full justify-center'} py-0.5 px-2 rounded bg-cyan-500/85 hover:bg-cyan-400 disabled:opacity-35 text-[10px] font-semibold text-black flex items-center gap-1 cursor-pointer`}
                      >
                        <Rocket className="w-2.5 h-2.5" />
                        {selectedChunkIds.length > 0
                          ? `Auto-Render (${selectedChunkIds.length})`
                          : isAdmin
                            ? 'Autopilot'
                            : 'Auto-Render All'}
                      </button>
                    )}
                  </div>
                </div>

                {/* Keyframe Batch Row */}
                <div className="space-y-1">
                  <div className="flex gap-1">
                    <button
                      onClick={() => handleBulkKeyframes('all_ungenerated')}
                      disabled={chunks.length === 0}
                      className="flex-1 py-1 px-1.5 rounded bg-violet-600/85 hover:bg-violet-500 disabled:opacity-35 text-[10px] font-medium text-white cursor-pointer"
                    >
                      Gen Missing KF
                    </button>
                    {anyKfRunning ? (
                      <button
                        onClick={() => api.stopAllJobs(project.id, 'keyframe')}
                        className="py-1 px-1.5 rounded bg-rose-500/25 hover:bg-rose-500/40 text-[10px] text-rose-200 border border-rose-500/40 flex items-center gap-0.5 cursor-pointer"
                      >
                        <Square className="w-2.5 h-2.5 fill-current" />
                        Stop
                      </button>
                    ) : (
                      <button
                        onClick={() => handleBulkKeyframes('selected')}
                        disabled={selectedChunkIds.length === 0}
                        title="Generate stylized keyframes for selected columns"
                        className="py-1 px-1.5 rounded bg-[#1d2236] hover:bg-[#272e48] disabled:opacity-35 text-[10px] text-violet-200 border border-violet-500/35 cursor-pointer"
                      >
                        Sel ({selectedChunkIds.length})
                      </button>
                    )}
                  </div>
                </div>

                {/* Video Clip Batch Row */}
                <div className="space-y-1 pt-1 border-t border-[#222940]">
                  <div className="flex gap-1">
                    <button
                      onClick={() => handleBulkVideos('all_unrendered')}
                      disabled={chunks.length === 0}
                      className="flex-1 py-1 px-1.5 rounded bg-emerald-600/85 hover:bg-emerald-500 disabled:opacity-35 text-[10px] font-medium text-white cursor-pointer"
                    >
                      Render Missing
                    </button>
                    {anyVidRunning ? (
                      <button
                        onClick={() => api.stopAllJobs(project.id, 'video')}
                        className="py-1 px-1.5 rounded bg-rose-500/25 hover:bg-rose-500/40 text-[10px] text-rose-200 border border-rose-500/40 flex items-center gap-0.5 cursor-pointer"
                      >
                        <Square className="w-2.5 h-2.5 fill-current" />
                        Stop
                      </button>
                    ) : (
                      <button
                        onClick={() => handleBulkVideos('selected')}
                        disabled={selectedChunkIds.length === 0}
                        title="Render video clips for selected columns"
                        className="py-1 px-1.5 rounded bg-[#1a2625] hover:bg-[#223532] disabled:opacity-35 text-[10px] text-emerald-200 border border-emerald-500/35 cursor-pointer"
                      >
                        Sel ({selectedChunkIds.length})
                      </button>
                    )}
                  </div>
                  {isAdmin && (
                  <button
                    onClick={async () => {
                      try {
                        const res = await api.queueAutopilotEasy(project.id, { limit: 10 })
                        if (res.queued_chunks === 0) {
                          pushToast('info', `No unprocessed Easy chunks ready (${res.held_medium_hard_count ?? 0} Medium/Hard held for review).`)
                        } else {
                          pushToast(
                            'success',
                            `Queued Easy Batch: ${res.queued_chunks} chunk(s) (${res.queued_jobs} jobs). Held ${res.held_medium_hard_count ?? 0} Medium/Hard.`,
                          )
                        }
                      } catch (err: any) {
                        pushToast('error', err.message || 'Easy Batch failed')
                      }
                    }}
                    disabled={chunks.length === 0}
                    title="Auto-queue next 10 Easy unprocessed chunks (auto-chains same-scene & locks static backgrounds; holds Medium/Hard for review)"
                    className="w-full py-1 px-1.5 rounded bg-indigo-600/30 hover:bg-indigo-500/45 disabled:opacity-35 text-[10px] font-medium text-indigo-100 border border-indigo-400/40 cursor-pointer"
                  >
                    Auto-Pilot Easy Batch (10)
                  </button>
                  )}
                </div>
              </div>
            </div>

            <div className="relative flex-1" style={{ width: timelineWidth }}>
              {virtualCols.map((vc) => {
                const chunk = chunks[vc.index]
                const activeKfJob = activeJobMap.kfMap.get(chunk.id)
                const activeVidJob = activeJobMap.vidMap.get(chunk.id)
                return (
                  <div
                    key={chunk.id}
                    style={{
                      position: 'absolute',
                      left: vc.start + 12,
                      width: COL_W,
                      top: 10,
                      bottom: 10,
                    }}
                  >
                    <TimelineColumnCell
                      chunk={chunk}
                      selected={selectedSet.has(chunk.id)}
                      onToggleSelect={toggleChunkSelection}
                      showConnector={false}
                    >
                      <OutputChunkCard
                        chunk={chunk}
                        activeKfJob={activeKfJob}
                        activeVidJob={activeVidJob}
                      />
                    </TimelineColumnCell>
                  </div>
                )
              })}
            </div>
          </div>

          {/* ================= SWIMLANE 4: MERGE & SIDE-BY-SIDE VALIDATION ================= */}
          <div className="flex min-h-[340px]" data-no-marquee="true">
            <div
              style={{ width: HEADER_W }}
              className="sticky left-0 z-20 shrink-0 border-r border-[#242b42] bg-[#101420]/95 backdrop-blur-sm p-3 flex flex-col justify-between border-l-4 border-l-rose-400"
            >
              <div>
                <div className="flex items-center gap-1.5 text-xs font-semibold text-rose-300">
                  <Combine className="w-4 h-4" />
                  4. Merge & Compare
                </div>
                <p className="text-[11px] text-slate-400 mt-1 leading-snug">
                  Merge all or selected chunks in preserved order. Validate Side-by-Side with single-source audio.
                </p>
              </div>
              <span className="text-[10px] text-rose-300/80">Single-track final audio lock</span>
            </div>

            <div className="flex-1 p-3">
              <div
                style={{ left: HEADER_W + 12, width: pinnedLaneWidth }}
                className="sticky"
              >
                <MergeLane />
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Floating Multi-Selection Action Dock */}
      {selectedChunkIds.length > 0 && (
        <div className="absolute bottom-4 left-1/2 -translate-x-1/2 z-40 px-3 py-2 rounded-xl bg-[#111629]/95 backdrop-blur-md border border-cyan-400/50 shadow-2xl shadow-black/70 flex flex-wrap items-center gap-2 text-xs">
          <span className="font-semibold text-cyan-200 flex items-center gap-1.5 pr-1">
            <CheckSquare className="w-4 h-4 text-cyan-400" />
            {selectedChunkIds.length} selected
          </span>
          <div className="h-4 w-px bg-[#2c3554]" />
          <button
            onClick={() => handleBulkAnalyze('selected')}
            className="px-2.5 py-1 rounded-md bg-indigo-600/85 hover:bg-indigo-500 text-white font-medium flex items-center gap-1 cursor-pointer"
          >
            <ScanEye className="w-3.5 h-3.5" />
            Analyze ({selectedChunkIds.length})
          </button>
          {health?.astra?.available && selectedChunkIds.length <= (health.astra.max_scene_chunks ?? 8) && (
            <button
              onClick={async () => {
                try {
                  await api.astraDirectScene(project.id, {
                    chunk_ids: selectedChunkIds,
                    apply_continuity_links: true,
                  })
                  pushToast('info', `Queued ${selectedChunkIds.length} chunk(s) for GPT-6.3 Astra Scene Director (Codex Sub)`)
                } catch (err: any) {
                  pushToast('error', err.message)
                }
              }}
              title="Uses Codex Subscription: Direct selected chunks together in 1 Astra call (lighting bible + look_ref links)"
              className="px-2.5 py-1 rounded-md bg-fuchsia-600/85 hover:bg-fuchsia-500 text-white font-medium flex items-center gap-1 cursor-pointer"
            >
              <Sparkles className="w-3.5 h-3.5" />
              Astra Direct ({selectedChunkIds.length})
            </button>
          )}
          <button
            onClick={() => handleBulkKeyframes('selected')}
            className="px-2.5 py-1 rounded-md bg-violet-600/85 hover:bg-violet-500 text-white font-medium flex items-center gap-1 cursor-pointer"
          >
            <Sparkles className="w-3.5 h-3.5" />
            Keyframes ({selectedChunkIds.length})
          </button>
          <button
            onClick={() => handleBulkVideos('selected')}
            className="px-2.5 py-1 rounded-md bg-emerald-600/85 hover:bg-emerald-500 text-white font-medium flex items-center gap-1 cursor-pointer"
          >
            <Film className="w-3.5 h-3.5" />
            Render Clips ({selectedChunkIds.length})
          </button>
          <button
            onClick={handleMergeSelected}
            disabled={selectedRenderedCount === 0}
            className="px-2.5 py-1 rounded-md bg-rose-600/85 hover:bg-rose-500 disabled:opacity-35 text-white font-medium flex items-center gap-1 cursor-pointer"
          >
            <Combine className="w-3.5 h-3.5" />
            Merge ({selectedRenderedCount})
          </button>
          {lookRefCandidates.length > 0 && (
            <select
              value=""
              onChange={(e) => {
                const v = e.target.value
                if (v === '__clear__') handleBulkMatchLook('')
                else if (v) handleBulkMatchLook(v)
              }}
              title="Link all selected columns to match lighting & style from a rendered chunk"
              className="px-2 py-1 rounded-md bg-[#162135] border border-cyan-500/40 text-cyan-200 text-[11px] cursor-pointer"
            >
              <option value="">Match Look…</option>
              <option value="__clear__">✕ Clear Look Ref</option>
              {lookRefCandidates.map((c) => {
                const hasVid = c.video_takes.some((v) => v.is_active)
                return (
                  <option key={c.id} value={c.id}>
                    ← #{String(c.chunk_index).padStart(4, '0')} ({hasVid ? 'Clip' : 'KF'})
                  </option>
                )
              })}
            </select>
          )}
          <button
            onClick={clearChunkSelection}
            title="Clear selection (Esc)"
            className="ml-0.5 p-1 rounded-md text-slate-400 hover:text-white hover:bg-[#1f263f] cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}
      {/* Phase 1: Intro Source Matcher & Parent Slicing Modal */}
      <IntroMatcherModal
        open={showIntroMatcher}
        onClose={() => setShowIntroMatcher(false)}
        project={project}
      />
    </main>
  )
}
