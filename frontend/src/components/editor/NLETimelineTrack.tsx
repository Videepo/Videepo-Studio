import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowLeft,
  ArrowRight,
  Eye,
  EyeOff,
  Film,
  Layers,
  Loader2,
  Lock,
  LockOpen,
  MousePointer2,
  Pause,
  Play,
  Plus,
  Redo2,
  RefreshCw,
  Scissors,
  SkipBack,
  SkipForward,
  Sparkles,
  Trash2,
  Undo2,
  Volume2,
  VolumeX,
  Zap,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import {
  api,
  type DriftMarker,
  type NleClipItem,
  type NleLayerItem,
  type NleSequenceState,
  type NleWaveformData,
} from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'
import type { Chunk, Project } from '../../types/videepo'
import { StyleShiftDrawer } from './StyleShiftDrawer'

type ToolMode = 'select' | 'razor'

interface PlacedClip {
  item: NleClipItem
  index: number
  startFrame: number
  endFrame: number
  durFrames: number
}

interface NLETimelineTrackProps {
  project: Project
  chunks: Chunk[]
  playheadSec: number
  isPlaying: boolean
  shuttleRate: number
  openMarkers: DriftMarker[]
  activeMarkerId: string | null
  onSeekSec: (sec: number) => void
  onTogglePlay: () => void
  onStepChunk: (delta: -1 | 1) => void
  onSelectChunk: (chunkId: string, track?: 'V1' | 'G1') => void
  onMarkerClick: (marker: DriftMarker) => void
  onTakeSwapped: (chunkId: string, takeId: string) => Promise<void>
  onLayersChanged?: (layers: NleLayerItem[], fps: number) => void
  onTrackVisibilityChanged?: (vis: Record<string, boolean>) => void
  onToast: (kind: 'info' | 'success' | 'error', msg: string) => void
  onRefreshProject: () => Promise<void>
}

function fmtTcFrames(sec: number, fps: number): string {
  const s = Math.max(0, sec)
  const totalFrames = Math.floor(s * fps)
  const ff = totalFrames % Math.max(1, Math.round(fps))
  const wholeSec = Math.floor(s)
  const mm = Math.floor(wholeSec / 60)
  const ss = wholeSec % 60
  return `${String(mm).padStart(2, '0')}:${String(ss).padStart(2, '0')}:${String(ff).padStart(2, '0')}`
}

export function NLETimelineTrack({
  project,
  chunks,
  playheadSec,
  isPlaying,
  shuttleRate,
  openMarkers,
  activeMarkerId,
  onSeekSec,
  onTogglePlay,
  onStepChunk,
  onSelectChunk,
  onMarkerClick,
  onTakeSwapped,
  onLayersChanged,
  onTrackVisibilityChanged,
  onToast,
  onRefreshProject,
}: NLETimelineTrackProps) {
  const [nleState, setNleState] = useState<NleSequenceState | null>(null)
  const [waveform, setWaveform] = useState<NleWaveformData | null>(null)
  const [loadingSeq, setLoadingSeq] = useState(false)
  const [savingRev, setSavingRev] = useState(false)
  const [backfilling, setBackfilling] = useState(false)
  const [renderingCut, setRenderingCut] = useState(false)

  const [tool, setTool] = useState<ToolMode>('select')
  const [selectedClipId, setSelectedClipId] = useState<string | null>(null)
  const [selectedLayerId, setSelectedLayerId] = useState<string | null>(null)
  const [extractMode, setExtractMode] = useState<'subject_matte' | 'luma_vfx' | 'chroma_key' | 'sam3_prompt'>('sam3_prompt')
  const [extractMaskPrompt, setExtractMaskPrompt] = useState<string>('3D metallic logo text')
  const [extractTargetTrack, setExtractTargetTrack] = useState<string>('G2')
  const [showStyleShiftDrawer, setShowStyleShiftDrawer] = useState(false)
  const nleRevisionNonce = useVideepoStore((s) => s.nleRevisionNonce)
  const [extraOverlayCount, setExtraOverlayCount] = useState<number>(1) // 1 => G2; 2 => G2,G3; etc.
  const [trackVisibility, setTrackVisibility] = useState<Record<string, boolean>>({
    G2: true,
    G1: true,
    V1: true,
    A1: true,
  })
  const isTrackVisible = (tr: string) => trackVisibility[tr] !== false
  const toggleTrackVisibility = (tr: string) => {
    setTrackVisibility((prev) => {
      const next = { ...prev, [tr]: prev[tr] === false ? true : false }
      return next
    })
  }
  useEffect(() => {
    onTrackVisibilityChanged?.(trackVisibility)
  }, [trackVisibility, onTrackVisibilityChanged])
  const [extractingLayer, setExtractingLayer] = useState(false)
  const [pxPerSec, setPxPerSec] = useState<number>(28)
  const [scrollLeft, setScrollLeft] = useState<number>(0)
  const [viewportWidth, setViewportWidth] = useState<number>(900)
  const [hoverX, setHoverX] = useState<number | null>(null)

  // Resizable outer timeline pane height (reveals more tracks via vertical scroll, never stretches rows!)
  const [tracksHeight, setTracksHeight] = useState<number>(() => {
    try {
      const saved = JSON.parse(window.localStorage.getItem('videepo_pane_layout_v1') || '{}')
      if (typeof saved.nleTracksHeight === 'number') return Math.max(120, Math.min(520, saved.nleTracksHeight))
    } catch {}
    return 220
  })
  const [resizingHeight, setResizingHeight] = useState<{ startY: number; origH: number } | null>(null)

  // Independent per-row track heights (keyed by track name: G2, G3..., G1, V1, A1)
  const [rowHeights, setRowHeights] = useState<Record<string, number>>(() => {
    try {
      const saved = JSON.parse(window.localStorage.getItem('videepo_pane_layout_v1') || '{}')
      if (saved.nleRowHeights && typeof saved.nleRowHeights === 'object') {
        return {
          G2: Math.max(32, Math.min(140, Number(saved.nleRowHeights.G2 ?? saved.nleRowHeights.g1) || 40)),
          G1: Math.max(36, Math.min(160, Number(saved.nleRowHeights.G1) || 48)),
          V1: Math.max(36, Math.min(160, Number(saved.nleRowHeights.V1 ?? saved.nleRowHeights.v1) || 44)),
          A1: Math.max(32, Math.min(160, Number(saved.nleRowHeights.A1 ?? saved.nleRowHeights.a1) || 44)),
          ...saved.nleRowHeights,
        }
      }
    } catch {}
    return { G2: 40, G1: 48, V1: 44, A1: 44 }
  })
  const [resizingRow, setResizingRow] = useState<{ row: string; startY: number; origH: number } | null>(null)

  const getRowH = (key: string, fallback = 42) => Math.max(32, Math.min(160, rowHeights[key] ?? fallback))

  useEffect(() => {
    if (!resizingHeight) return
    const onMove = (e: MouseEvent) => {
      const dy = resizingHeight.startY - e.clientY
      setTracksHeight(Math.max(120, Math.min(520, Math.round(resizingHeight.origH + dy))))
    }
    const onUp = () => setResizingHeight(null)
    document.body.style.cursor = 'row-resize'
    document.body.style.userSelect = 'none'
    window.addEventListener('mousemove', onMove)
    window.addEventListener('mouseup', onUp)
    return () => {
      document.body.style.cursor = ''
      document.body.style.userSelect = ''
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mouseup', onUp)
    }
  }, [resizingHeight])

  useEffect(() => {
    if (!resizingRow) return
    const onMove = (e: MouseEvent) => {
      const dy = e.clientY - resizingRow.startY
      const nextH = Math.max(32, Math.min(160, Math.round(resizingRow.origH + dy)))
      setRowHeights((prev) => ({ ...prev, [resizingRow.row]: nextH }))
    }
    const onUp = () => setResizingRow(null)
    document.body.style.cursor = 'row-resize'
    document.body.style.userSelect = 'none'
    window.addEventListener('mousemove', onMove)
    window.addEventListener('mouseup', onUp)
    return () => {
      document.body.style.cursor = ''
      document.body.style.userSelect = ''
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mouseup', onUp)
    }
  }, [resizingRow])

  useEffect(() => {
    try {
      const prev = JSON.parse(window.localStorage.getItem('videepo_pane_layout_v1') || '{}')
      window.localStorage.setItem(
        'videepo_pane_layout_v1',
        JSON.stringify({ ...prev, nleTracksHeight: tracksHeight, nleRowHeights: rowHeights }),
      )
    } catch {}
  }, [tracksHeight, rowHeights])

  const rulerH = 20
  const g1Height = getRowH('G1', 48)
  const v1Height = getRowH('V1', 44)
  const a1Height = getRowH('A1', 44)

  // Preview-before-commit trim drag state
  const [trimDrag, setTrimDrag] = useState<{
    clipIndex: number
    edge: 'left' | 'right'
    startX: number
    origIn: number
    origOut: number
    previewDeltaFrames: number
  } | null>(null)

  const scrollContainerRef = useRef<HTMLDivElement | null>(null)
  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null)

  const chunkById = useMemo(() => {
    const m = new Map<string, Chunk>()
    for (const c of chunks) m.set(c.id, c)
    return m
  }, [chunks])

  const fps = nleState?.sequence.fps || project.effective_fps || 16
  const syncLock = nleState?.sequence.sync_lock ?? true
  const items = nleState?.revision.items || []
  const layers = nleState?.revision.layers || []

  // Dynamic G2, G3, G4... overlay tracks (highest track renders at top of stack)
  const overlayTracks = useMemo(() => {
    let maxNum = 1 + extraOverlayCount // 2 for G2, 3 for G3, etc.
    for (const ly of layers) {
      const t = (ly.track || 'G2').toUpperCase()
      const n = Number(t.slice(1))
      if (t.startsWith('G') && !Number.isNaN(n) && n > maxNum) maxNum = n
    }
    const list: string[] = []
    for (let n = maxNum; n >= 2; n--) list.push(`G${n}`)
    return list
  }, [layers, extraOverlayCount])

  useEffect(() => {
    onLayersChanged?.(layers, fps)
  }, [layers, fps, onLayersChanged])

  const selectedLayer = useMemo(
    () => layers.find((l) => l.id === selectedLayerId) || null,
    [layers, selectedLayerId],
  )

  // Compute placed half-open frame intervals [startFrame, endFrame)
  const placedClips = useMemo<PlacedClip[]>(() => {
    const out: PlacedClip[] = []
    let cursor = 0
    for (let i = 0; i < items.length; i++) {
      const it = items[i]
      let inF = it.in_frame
      let outF = it.out_frame
      if (trimDrag && trimDrag.clipIndex === i) {
        if (trimDrag.edge === 'left') {
          inF = Math.max(0, Math.min(outF - 2, trimDrag.origIn + trimDrag.previewDeltaFrames))
        } else {
          outF = Math.max(inF + 2, Math.min(it.source_frames, trimDrag.origOut + trimDrag.previewDeltaFrames))
        }
      } else if (trimDrag && syncLock) {
        // Roll trim neighbor when Sync Lock is ON so downstream audio alignment stays exact!
        if (trimDrag.edge === 'right' && trimDrag.clipIndex + 1 === i) {
          inF = Math.max(0, Math.min(outF - 2, it.in_frame + trimDrag.previewDeltaFrames))
        } else if (trimDrag.edge === 'left' && trimDrag.clipIndex - 1 === i) {
          outF = Math.max(inF + 2, Math.min(it.source_frames, it.out_frame + trimDrag.previewDeltaFrames))
        }
      }
      const dur = Math.max(1, outF - inF)
      out.push({
        item: { ...it, in_frame: inF, out_frame: outF },
        index: i,
        startFrame: cursor,
        endFrame: cursor + dur,
        durFrames: dur,
      })
      cursor += dur
    }
    return out
  }, [items, trimDrag, syncLock])

  const totalFrames = useMemo(
    () => (placedClips.length ? placedClips[placedClips.length - 1].endFrame : Math.max(1, Math.round(fps * 10))),
    [placedClips, fps],
  )
  const totalSec = Math.max(1, totalFrames / fps)
  const contentWidthPx = Math.max(viewportWidth, Math.ceil(totalSec * pxPerSec) + 80)

  const selectedPlaced = useMemo(
    () => placedClips.find((p) => p.item.id === selectedClipId) || null,
    [placedClips, selectedClipId],
  )
  const selectedChunk = selectedPlaced ? chunkById.get(selectedPlaced.item.chunk_id) || null : null

  // Load sequence + waveform on project change (and when Director Chat extracts a G1 layer)
  useEffect(() => {
    let cancelled = false
    const loadAll = () => {
      setLoadingSeq(true)
      Promise.all([
        api.getNleSequence(project.id),
        api.getNleWaveform(project.id).catch(() => null),
      ])
        .then(([seqRes, wfRes]) => {
          if (cancelled) return
          setNleState(seqRes)
          if (wfRes) setWaveform(wfRes)
        })
        .catch((err) => {
          if (!cancelled) onToast('error', err?.message || 'Failed to load NLE sequence')
        })
        .finally(() => {
          if (!cancelled) setLoadingSeq(false)
        })
    }
    loadAll()
    const onRefreshEvt = (e: Event) => {
      const detail = (e as CustomEvent)?.detail
      if (!detail?.projectId || detail.projectId === project.id) loadAll()
    }
    window.addEventListener('videepo:nle-refresh', onRefreshEvt)
    return () => {
      cancelled = true
      window.removeEventListener('videepo:nle-refresh', onRefreshEvt)
    }
  }, [project.id, onToast, nleRevisionNonce])

  // Track viewport width for horizontal clip virtualization
  useEffect(() => {
    const el = scrollContainerRef.current
    if (!el) return
    const update = () => setViewportWidth(el.clientWidth || 900)
    update()
    const ro = new ResizeObserver(update)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const commitRevision = useCallback(
    async (nextItems: NleClipItem[], summary: string, nextSyncLock?: boolean, nextLayers?: NleLayerItem[]) => {
      if (savingRev) return
      setSavingRev(true)
      try {
        const updated = await api.commitNleRevision(project.id, {
          summary,
          sync_lock: nextSyncLock,
          items: nextItems,
          layers: nextLayers,
        })
        setNleState(updated)
      } catch (err: any) {
        onToast('error', err?.message || 'Failed to save edit revision')
      } finally {
        setSavingRev(false)
      }
    },
    [project.id, savingRev, onToast],
  )

  const handleExtractToOverlay = async () => {
    if (!selectedPlaced || extractingLayer) return
    setExtractingLayer(true)
    try {
      const res = await api.extractNleLayer(project.id, {
        chunk_id: selectedPlaced.item.chunk_id,
        video_take_id: selectedPlaced.item.video_take_id || undefined,
        in_frame: selectedPlaced.item.in_frame,
        out_frame: selectedPlaced.item.out_frame,
        start_frame: selectedPlaced.startFrame,
        track: extractTargetTrack,
        mode: extractMode,
        mask_prompt: extractMode === 'sam3_prompt' ? (extractMaskPrompt.trim() || 'foreground subject') : undefined,
      })
      setNleState(res.state)
      setSelectedLayerId(res.layer.id)
      setSelectedClipId(null)
      onToast('success', `Extracted transparent layer "${res.layer.label}" onto ${res.layer.track}`)
    } catch (err: any) {
      onToast('error', err?.message || 'Transparent layer extraction failed')
    } finally {
      setExtractingLayer(false)
    }
  }

  const updateLayer = (layerId: string, patch: Partial<NleLayerItem>, summary: string) => {
    const nextLayers = layers.map((ly) => (ly.id === layerId ? { ...ly, ...patch } : ly))
    commitRevision(items, summary, undefined, nextLayers)
  }

  const deleteLayer = (layerId: string) => {
    const target = layers.find((ly) => ly.id === layerId)
    const nextLayers = layers.filter((ly) => ly.id !== layerId)
    setSelectedLayerId(null)
    commitRevision(items, `Removed G1 layer ${target?.label || ''}`.trim(), undefined, nextLayers)
  }

  const handleUndo = useCallback(async () => {
    if (!nleState?.can_undo || savingRev) return
    setSavingRev(true)
    try {
      const updated = await api.undoNleRevision(project.id)
      setNleState(updated)
      onToast('info', `Undo → Rev #${updated.revision.revision_num} (${updated.revision.summary})`)
    } catch (err: any) {
      onToast('error', err?.message || 'Undo failed')
    } finally {
      setSavingRev(false)
    }
  }, [nleState?.can_undo, project.id, savingRev, onToast])

  const handleRedo = useCallback(async () => {
    if (!nleState?.can_redo || savingRev) return
    setSavingRev(true)
    try {
      const updated = await api.redoNleRevision(project.id)
      setNleState(updated)
      onToast('info', `Redo → Rev #${updated.revision.revision_num} (${updated.revision.summary})`)
    } catch (err: any) {
      onToast('error', err?.message || 'Redo failed')
    } finally {
      setSavingRev(false)
    }
  }, [nleState?.can_redo, project.id, savingRev, onToast])

  // Non-destructive Razor Split at exact timeline frame
  const handleRazorSplitAtFrame = useCallback(
    (timelineFrame: number) => {
      const target = placedClips.find(
        (p) => timelineFrame > p.startFrame + 1 && timelineFrame < p.endFrame - 1,
      )
      if (!target) {
        onToast('info', 'Move playhead or click inside a clip (at least 2 frames from edge) to split')
        return
      }
      const offsetInClip = timelineFrame - target.startFrame
      const splitSrcFrame = target.item.in_frame + offsetInClip
      const partA: NleClipItem = {
        ...target.item,
        id: `${target.item.id}_a_${Date.now().toString(36).slice(-3)}`,
        out_frame: splitSrcFrame,
      }
      const partB: NleClipItem = {
        ...target.item,
        id: `${target.item.id}_b_${Date.now().toString(36).slice(-3)}`,
        in_frame: splitSrcFrame,
        transition_in_type: 'none',
        transition_in_frames: 0,
      }
      const next = [...items]
      next.splice(target.index, 1, partA, partB)
      setSelectedClipId(partB.id)
      commitRevision(next, `Razor split ${target.item.label} @ f${splitSrcFrame}`)
    },
    [placedClips, items, commitRevision, onToast],
  )

  // Keyboard shortcuts: V (Select), C/B (Razor), Ctrl+Z (Undo), Ctrl+Shift+Z (Redo)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault()
        if (e.shiftKey) handleRedo()
        else handleUndo()
        return
      }
      if (!e.ctrlKey && !e.metaKey && !e.altKey) {
        const k = e.key.toLowerCase()
        if (k === 'v') setTool('select')
        else if (k === 'c' || k === 'b') setTool('razor')
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [handleUndo, handleRedo])

  // Pointer listeners for trim/roll drag
  useEffect(() => {
    if (!trimDrag) return
    const onMove = (e: MouseEvent) => {
      const dx = e.clientX - trimDrag.startX
      const deltaSec = dx / pxPerSec
      const deltaFrames = Math.round(deltaSec * fps)
      setTrimDrag((prev) => (prev ? { ...prev, previewDeltaFrames: deltaFrames } : null))
    }
    const onUp = () => {
      if (trimDrag.previewDeltaFrames !== 0) {
        const committed = placedClips.map((p) => p.item)
        const target = items[trimDrag.clipIndex]
        const modeLabel = syncLock ? 'Roll trim' : 'Ripple trim'
        commitRevision(
          committed,
          `${modeLabel} ${target?.label || 'clip'} (${trimDrag.previewDeltaFrames > 0 ? '+' : ''}${trimDrag.previewDeltaFrames}f)`,
        )
      }
      setTrimDrag(null)
    }
    window.addEventListener('mousemove', onMove)
    window.addEventListener('mouseup', onUp)
    return () => {
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mouseup', onUp)
    }
  }, [trimDrag, pxPerSec, fps, placedClips, items, syncLock, commitRevision])

  // Draw virtualized Canvas2D A1 Master Audio Waveform for visible viewport only!
  useEffect(() => {
    const canvas = waveCanvasRef.current
    if (!canvas || !waveform) return
    const dpr = window.devicePixelRatio || 1
    const w = Math.max(100, viewportWidth)
    const h = Math.max(24, a1Height - 8)
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr)
      canvas.height = Math.round(h * dpr)
    }
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, w, h)

    // Pick pyramid level matching zoom density
    const level =
      pxPerSec >= 35 ? waveform.levels.l0 : pxPerSec >= 10 ? waveform.levels.l1 : waveform.levels.l2
    const peaks = level?.peaks || []
    const bps = level?.bins_per_sec || 1
    if (!peaks.length) return

    const startSec = scrollLeft / pxPerSec
    const endSec = (scrollLeft + w) / pxPerSec
    const firstBin = Math.max(0, Math.floor(startSec * bps))
    const lastBin = Math.min(peaks.length - 1, Math.ceil(endSec * bps))

    ctx.fillStyle = 'rgba(52, 211, 153, 0.45)'
    const midY = h / 2
    const barW = Math.max(1.2, pxPerSec / bps - 0.6)
    for (let b = firstBin; b <= lastBin; b++) {
      const amp = (peaks[b] || 0) / 100
      const barH = Math.max(2, amp * (h - 6))
      const x = (b / bps) * pxPerSec - scrollLeft
      ctx.fillRect(x, midY - barH / 2, barW, barH)
    }
  }, [waveform, scrollLeft, viewportWidth, pxPerSec, a1Height])

  // Horizontal virtualization: only render V1 clips intersecting the visible scroll window!
  const visibleClips = useMemo(() => {
    const minX = scrollLeft - 260
    const maxX = scrollLeft + viewportWidth + 260
    return placedClips.filter((p) => {
      const x0 = (p.startFrame / fps) * pxPerSec
      const x1 = (p.endFrame / fps) * pxPerSec
      return x1 >= minX && x0 <= maxX
    })
  }, [placedClips, scrollLeft, viewportWidth, fps, pxPerSec])

  // Time ruler tick interval adapts to zoom
  const rulerTicks = useMemo(() => {
    const stepSec = pxPerSec >= 60 ? 1 : pxPerSec >= 24 ? 5 : pxPerSec >= 10 ? 10 : 30
    const startSec = Math.max(0, Math.floor(scrollLeft / pxPerSec / stepSec) * stepSec)
    const endSec = Math.min(totalSec, Math.ceil((scrollLeft + viewportWidth) / pxPerSec / stepSec) * stepSec)
    const out: number[] = []
    for (let s = startSec; s <= endSec; s += stepSec) out.push(s)
    return out
  }, [scrollLeft, viewportWidth, pxPerSec, totalSec])

  const handleWheelZoom = (e: React.WheelEvent<HTMLDivElement>) => {
    if (!e.ctrlKey && !e.metaKey) return
    e.preventDefault()
    const el = scrollContainerRef.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    const cursorPx = e.clientX - rect.left
    const cursorSec = (el.scrollLeft + cursorPx) / pxPerSec
    const factor = e.deltaY < 0 ? 1.25 : 0.8
    const nextZoom = Math.max(4, Math.min(180, pxPerSec * factor))
    setPxPerSec(nextZoom)
    requestAnimationFrame(() => {
      if (scrollContainerRef.current) {
        const nextScroll = Math.max(0, cursorSec * nextZoom - cursorPx)
        scrollContainerRef.current.scrollLeft = nextScroll
        setScrollLeft(nextScroll)
      }
    })
  }

  const handleBackfillProxies = async () => {
    if (backfilling) return
    setBackfilling(true)
    try {
      const res = await api.backfillNleProxies(project.id, true, 80)
      setNleState(res.state)
      const wf = await api.getNleWaveform(project.id).catch(() => null)
      if (wf) setWaveform(wf)
      onToast(
        'success',
        `Generated ${res.created_takes} take + ${res.created_sources} source 540p edit proxies & audio waveform`,
      )
    } catch (err: any) {
      onToast('error', err?.message || 'Proxy backfill failed')
    } finally {
      setBackfilling(false)
    }
  }

  const handleRenderRevision = async () => {
    if (renderingCut) return
    setRenderingCut(true)
    try {
      const res = await api.renderNleRevision(project.id, {
        name: `NLE Cut Rev #${nleState?.revision.revision_num || 1}`,
        crf: 16,
      })
      await onRefreshProject()
      onToast('success', `Rendered NLE Cut Rev #${res.revision_num} (${res.duration_sec.toFixed(1)}s) to Merges`)
    } catch (err: any) {
      onToast('error', err?.message || 'Failed to render NLE revision')
    } finally {
      setRenderingCut(false)
    }
  }

  const handleToggleDissolve = (clipIdx: number, frames: number) => {
    const next = items.map((it, i) =>
      i === clipIdx
        ? {
            ...it,
            transition_in_type: (frames > 0 ? 'cross_dissolve' : 'none') as 'none' | 'cross_dissolve',
            transition_in_frames: frames,
          }
        : it,
    )
    commitRevision(
      next,
      frames > 0
        ? `Added ${frames}f cross-dissolve into ${items[clipIdx]?.label}`
        : `Removed cross-dissolve on ${items[clipIdx]?.label}`,
    )
  }

  const handleMoveClip = (clipIdx: number, dir: -1 | 1) => {
    const targetIdx = clipIdx + dir
    if (targetIdx < 0 || targetIdx >= items.length) return
    const next = [...items]
    const [moved] = next.splice(clipIdx, 1)
    next.splice(targetIdx, 0, moved)
    commitRevision(next, `Reordered ${moved.label} ${dir < 0 ? 'earlier' : 'later'}`)
  }

  const handleRemoveClip = (clipIdx: number) => {
    if (items.length <= 1) {
      onToast('info', 'Timeline must retain at least 1 clip')
      return
    }
    const removed = items[clipIdx]
    const next = items.filter((_, i) => i !== clipIdx)
    setSelectedClipId(null)
    commitRevision(next, `Removed ${removed.label} from cut`)
  }

  const playheadX = playheadSec * pxPerSec
  const syncDelta = nleState?.revision.sync_delta_frames || 0
  const pStats = nleState?.proxy_stats

  return (
    <div className="shrink-0 border-t border-[#22283e] bg-[#0e111b] flex flex-col select-none">
      {/* Top Horizontal Resize Splitter (Preview Monitor <-> NLE Timeline) */}
      <div
        onMouseDown={(e) => setResizingHeight({ startY: e.clientY, origH: tracksHeight })}
        onDoubleClick={() => setTracksHeight(132)}
        title="Drag up/down to resize Preview Monitor vs. Timeline (double-click to reset)"
        className={`h-2 -mt-1 flex items-center justify-center cursor-row-resize group transition-colors ${
          resizingHeight ? 'bg-violet-500/35' : 'bg-transparent hover:bg-violet-500/20'
        }`}
      >
        <div
          className={`w-12 h-1 rounded-full transition-colors ${
            resizingHeight ? 'bg-cyan-300' : 'bg-[#2b3454] group-hover:bg-violet-400'
          }`}
        />
      </div>

      {/* Row 1: NLE Transport + Tools + Sync Lock + Undo/Redo + Zoom + Actions */}
      <div className="px-3 py-1.5 border-b border-[#1f253a] flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => onStepChunk(-1)}
            title="Previous cut (↑)"
            className="p-1.5 rounded bg-[#181d2f] hover:bg-[#222942] text-slate-300 cursor-pointer"
          >
            <SkipBack className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={onTogglePlay}
            title="Play / Pause (Space · J/K/L shuttle)"
            className="px-2.5 py-1 rounded bg-violet-600 hover:bg-violet-500 text-white flex items-center gap-1 font-medium cursor-pointer"
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            <span>{isPlaying ? (shuttleRate !== 1 ? `${shuttleRate}x` : 'Pause') : 'Play'}</span>
          </button>
          <button
            type="button"
            onClick={() => onStepChunk(1)}
            title="Next cut (↓)"
            className="p-1.5 rounded bg-[#181d2f] hover:bg-[#222942] text-slate-300 cursor-pointer"
          >
            <SkipForward className="w-3.5 h-3.5" />
          </button>
          <span className="font-mono text-cyan-300 bg-[#14192a] border border-[#252d47] px-2 py-0.5 rounded text-[11px]">
            {fmtTcFrames(playheadSec, fps)}
          </span>

          {/* Tool Selector: Select/Trim (V) vs Razor Split (C) */}
          <div className="ml-1 flex items-center p-0.5 rounded bg-[#151a2b] border border-[#262f4b]">
            <button
              type="button"
              onClick={() => setTool('select')}
              title="Select & Trim/Roll tool (V)"
              className={`px-2 py-0.5 rounded flex items-center gap-1 cursor-pointer ${
                tool === 'select' ? 'bg-violet-600/80 text-white font-semibold' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <MousePointer2 className="w-3 h-3" />
              Select
            </button>
            <button
              type="button"
              onClick={() => setTool('razor')}
              title="Razor Split tool (C) — non-destructive split in edit revision"
              className={`px-2 py-0.5 rounded flex items-center gap-1 cursor-pointer ${
                tool === 'razor' ? 'bg-rose-600/85 text-white font-semibold' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Scissors className="w-3 h-3" />
              Razor
            </button>
          </div>

          {/* Sync Lock Toggle */}
          <button
            type="button"
            onClick={() => commitRevision(items, syncLock ? 'Switched to Picture Recut mode' : 'Enabled Protect Sync', !syncLock)}
            title={
              syncLock
                ? 'Protect Sync ON: Roll trims & take swaps preserve exact A1 audio alignment'
                : 'Picture Recut mode: Ripple trims, reorder, and delete enabled (watch sync drift badge)'
            }
            className={`px-2 py-1 rounded border flex items-center gap-1 text-[10.5px] font-medium cursor-pointer ${
              syncLock
                ? 'bg-emerald-950/45 border-emerald-500/40 text-emerald-300'
                : 'bg-amber-950/50 border-amber-500/45 text-amber-200'
            }`}
          >
            {syncLock ? <Lock className="w-3 h-3" /> : <LockOpen className="w-3 h-3" />}
            {syncLock ? 'Sync Locked' : 'Picture Recut'}
          </button>

          {syncDelta !== 0 && (
            <span
              className="px-1.5 py-0.5 rounded bg-amber-500/20 border border-amber-400/40 text-amber-200 font-mono text-[10px]"
              title="Editorial picture length difference vs original A1 master audio"
            >
              Drift {syncDelta > 0 ? `+${syncDelta}f` : `${syncDelta}f`}
            </span>
          )}
        </div>

        {/* Right side: Undo/Redo + Zoom + Proxies + Render Cut */}
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={!nleState?.can_undo || savingRev}
            onClick={handleUndo}
            title="Undo (Ctrl+Z)"
            className="p-1 rounded bg-[#181d2f] hover:bg-[#242c47] text-slate-200 disabled:opacity-35 cursor-pointer"
          >
            <Undo2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            disabled={!nleState?.can_redo || savingRev}
            onClick={handleRedo}
            title="Redo (Ctrl+Shift+Z)"
            className="p-1 rounded bg-[#181d2f] hover:bg-[#242c47] text-slate-200 disabled:opacity-35 cursor-pointer"
          >
            <Redo2 className="w-3.5 h-3.5" />
          </button>
          {nleState && (
            <span className="text-[10px] font-mono text-slate-400 px-1">Rev #{nleState.revision.revision_num}</span>
          )}

          {/* Zoom Controls */}
          <div className="flex items-center gap-1 bg-[#151a2b] border border-[#262f4b] rounded px-1.5 py-0.5">
            <button
              type="button"
              onClick={() => setPxPerSec((z) => Math.max(4, z * 0.75))}
              className="text-slate-300 hover:text-white cursor-pointer"
              title="Zoom out"
            >
              <ZoomOut className="w-3 h-3" />
            </button>
            <input
              type="range"
              min={4}
              max={160}
              value={Math.round(pxPerSec)}
              onChange={(e) => setPxPerSec(Number(e.target.value))}
              className="w-16 accent-violet-500 h-1 cursor-pointer"
            />
            <button
              type="button"
              onClick={() => setPxPerSec((z) => Math.min(160, z * 1.33))}
              className="text-slate-300 hover:text-white cursor-pointer"
              title="Zoom in (Ctrl+Wheel)"
            >
              <ZoomIn className="w-3 h-3" />
            </button>
            <button
              type="button"
              onClick={() => setPxPerSec(Math.max(4, Math.min(120, (viewportWidth - 40) / Math.max(1, totalSec))))}
              className="text-[9.5px] text-slate-300 hover:text-white px-1 cursor-pointer"
              title="Fit full episode in view"
            >
              Fit
            </button>
          </div>

          <button
            type="button"
            onClick={() => {
              const nextN = overlayTracks.length + 2
              setExtraOverlayCount((c) => c + 1)
              setExtractTargetTrack(`G${nextN}`)
              onToast('info', `Added overlay track G${nextN}`)
            }}
            title="Add another transparent generated layer track (G3, G4...)"
            className="px-1.5 py-1 rounded bg-fuchsia-600/20 hover:bg-fuchsia-500/35 border border-fuchsia-400/40 text-fuchsia-200 flex items-center gap-0.5 text-[10px] font-semibold cursor-pointer"
          >
            <Plus className="w-3 h-3" />
            G{overlayTracks.length + 2}
          </button>

          {/* Sync Chunks + Backfill 540p Edit Proxies + Render Cut */}
          <button
            type="button"
            disabled={savingRev}
            onClick={async () => {
              try {
                const s = await api.syncNleChunks(project.id)
                setNleState(s)
                onToast('success', 'Synced latest rendered takes into timeline')
              } catch (err: any) {
                onToast('error', err?.message || 'Sync failed')
              }
            }}
            title="Pull newly rendered takes into the timeline without losing your cuts"
            className="p-1 rounded bg-[#181d2f] hover:bg-[#242c47] text-slate-300 cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>

          <button
            type="button"
            disabled={backfilling}
            onClick={handleBackfillProxies}
            title="Generate 540p short-GOP edit proxies & master audio waveform for instant scrubbing"
            className="px-2 py-1 rounded bg-sky-600/25 hover:bg-sky-500/40 border border-sky-400/40 text-sky-200 flex items-center gap-1 text-[10px] font-medium cursor-pointer disabled:opacity-50"
          >
            {backfilling ? <Loader2 className="w-3 h-3 animate-spin" /> : <Sparkles className="w-3 h-3" />}
            <span>
              {backfilling
                ? 'Building Proxies...'
                : pStats
                  ? `Proxies ${pStats.proxied_takes}/${pStats.rendered_takes}`
                  : 'Edit Proxies'}
            </span>
          </button>

          <button
            type="button"
            disabled={renderingCut || !items.length}
            onClick={handleRenderRevision}
            title="Render this non-destructive NLE cut (trims, splits, dissolves, take swaps + A1 master audio)"
            className="px-2.5 py-1 rounded bg-emerald-600/80 hover:bg-emerald-500 text-white flex items-center gap-1 text-[10.5px] font-semibold cursor-pointer disabled:opacity-50"
          >
            {renderingCut ? <Loader2 className="w-3 h-3 animate-spin" /> : <Film className="w-3 h-3" />}
            <span>{renderingCut ? 'Rendering...' : 'Render Cut'}</span>
          </button>
        </div>
      </div>

      {/* Row 2: Selected Clip Quick Inspector Strip (Take Swap, Dissolve, Split, Reorder) */}
      {selectedPlaced && (
        <div className="px-3 py-1 border-b border-[#1d2337] bg-[#131726] flex flex-wrap items-center justify-between gap-2 text-[10.5px]">
          <div className="flex items-center gap-2">
            <span className="font-mono font-semibold text-violet-300">{selectedPlaced.item.label}</span>
            <span className="text-slate-400">
              {selectedPlaced.durFrames}f (in f{selectedPlaced.item.in_frame} → out f{selectedPlaced.item.out_frame})
            </span>

            {/* Instant Multi-Take Swap */}
            {selectedChunk && selectedChunk.video_takes.length > 0 && (
              <select
                value={selectedPlaced.item.video_take_id || ''}
                onChange={async (e) => {
                  const tid = e.target.value
                  if (!tid) return
                  await onTakeSwapped(selectedChunk.id, tid)
                  const next = items.map((it, i) =>
                    i === selectedPlaced.index ? { ...it, video_take_id: tid } : it,
                  )
                  commitRevision(next, `Swapped take on ${selectedPlaced.item.label}`)
                }}
                className="px-1.5 py-0.5 rounded bg-[#0c0f1a] border border-violet-500/40 text-[10px] text-violet-200"
              >
                {selectedChunk.video_takes.map((vt) => (
                  <option key={vt.id} value={vt.id}>
                    v{vt.version} ({vt.model_id})
                  </option>
                ))}
              </select>
            )}

            {/* Cross-Dissolve In */}
            {selectedPlaced.index > 0 && (
              <div className="flex items-center gap-1">
                <span className="text-slate-400">Dissolve In:</span>
                {[0, 6, 12, 24].map((df) => (
                  <button
                    key={df}
                    type="button"
                    onClick={() => handleToggleDissolve(selectedPlaced.index, df)}
                    className={`px-1.5 py-0.5 rounded text-[10px] cursor-pointer ${
                      (selectedPlaced.item.transition_in_frames || 0) === df
                        ? 'bg-cyan-600/80 text-white font-semibold'
                        : 'bg-[#191f34] text-slate-300 hover:bg-[#232b47]'
                    }`}
                  >
                    {df === 0 ? 'Cut' : `${df}f`}
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            {/* Extract Transparent Layer onto G2+ */}
            <div className="flex items-center gap-1 bg-[#17122b] border border-fuchsia-500/35 rounded px-1 py-0.5">
              <select
                value={extractMode}
                onChange={(e) => setExtractMode(e.target.value as any)}
                className="bg-transparent text-[10px] text-fuchsia-200 focus:outline-none cursor-pointer"
                title="Transparent matte extraction mode"
              >
                <option value="sam3_prompt" className="bg-[#0e1220]">SAM3 AI Prompt</option>
                <option value="subject_matte" className="bg-[#0e1220]">Subject Matte</option>
                <option value="luma_vfx" className="bg-[#0e1220]">Luma VFX (Dark→Alpha)</option>
                <option value="chroma_key" className="bg-[#0e1220]">Chroma Key (Green)</option>
              </select>
              {extractMode === 'sam3_prompt' && (
                <input
                  type="text"
                  value={extractMaskPrompt}
                  onChange={(e) => setExtractMaskPrompt(e.target.value)}
                  placeholder="Object to isolate..."
                  title="SAM3 open-vocabulary text prompt (e.g. '3D metallic Chrono Vanguard logo text')"
                  className="w-32 bg-[#0e1220] text-[10px] text-fuchsia-100 placeholder:text-slate-500 px-1.5 py-0.5 rounded border border-fuchsia-500/30 focus:outline-none focus:border-fuchsia-400"
                />
              )}
              <select
                value={extractTargetTrack}
                onChange={(e) => setExtractTargetTrack(e.target.value)}
                className="bg-transparent text-[10px] font-mono text-fuchsia-300 focus:outline-none cursor-pointer"
                title="Target overlay layer track"
              >
                {[...overlayTracks].reverse().map((tr) => (
                  <option key={tr} value={tr} className="bg-[#0e1220]">
                    {tr}
                  </option>
                ))}
              </select>
              <button
                type="button"
                disabled={extractingLayer}
                onClick={handleExtractToOverlay}
                title={`Extract transparent WebM-VP9-Alpha layer onto ${extractTargetTrack}`}
                className="px-2 py-0.5 rounded bg-fuchsia-600/80 hover:bg-fuchsia-500 text-white text-[10px] font-semibold flex items-center gap-1 cursor-pointer disabled:opacity-50"
              >
                {extractingLayer ? <Loader2 className="w-3 h-3 animate-spin" /> : <Layers className="w-3 h-3" />}
                {extractingLayer ? 'Extracting...' : `Isolate → ${extractTargetTrack}`}
              </button>
            </div>

            <button
              type="button"
              onClick={() => setShowStyleShiftDrawer(true)}
              title="EEAAO Rapid Style Shift — full-frame multiverse beat montage or SAM3-masked clothing/object style-shift layer on G2/G3"
              className="px-2 py-0.5 rounded bg-gradient-to-r from-violet-600/85 to-fuchsia-600/85 hover:from-violet-500 hover:to-fuchsia-500 text-white text-[10px] font-semibold flex items-center gap-1 cursor-pointer shadow-sm"
            >
              <Zap className="w-3 h-3" />
              + Style Shift
            </button>

            <button
              type="button"
              onClick={() => handleRazorSplitAtFrame(Math.round(playheadSec * fps))}
              className="px-2 py-0.5 rounded bg-rose-600/25 hover:bg-rose-600/45 border border-rose-400/40 text-rose-200 flex items-center gap-1 cursor-pointer"
            >
              <Scissors className="w-3 h-3" />
              Split at Playhead
            </button>
            {!syncLock && (
              <>
                <button
                  type="button"
                  disabled={selectedPlaced.index === 0}
                  onClick={() => handleMoveClip(selectedPlaced.index, -1)}
                  title="Move clip earlier"
                  className="p-1 rounded bg-[#1b2238] hover:bg-[#252f4d] text-slate-200 disabled:opacity-35 cursor-pointer"
                >
                  <ArrowLeft className="w-3 h-3" />
                </button>
                <button
                  type="button"
                  disabled={selectedPlaced.index === items.length - 1}
                  onClick={() => handleMoveClip(selectedPlaced.index, 1)}
                  title="Move clip later"
                  className="p-1 rounded bg-[#1b2238] hover:bg-[#252f4d] text-slate-200 disabled:opacity-35 cursor-pointer"
                >
                  <ArrowRight className="w-3 h-3" />
                </button>
                <button
                  type="button"
                  onClick={() => handleRemoveClip(selectedPlaced.index)}
                  title="Remove clip from cut (non-destructive; keeps takes in catalog)"
                  className="p-1 rounded bg-rose-500/20 hover:bg-rose-500/35 text-rose-300 cursor-pointer"
                >
                  <Trash2 className="w-3 h-3" />
                </button>
              </>
            )}
          </div>
        </div>
      )}

      {/* Row 2b: Selected G2+ Transparent Layer Strip */}
      {selectedLayer && (
        <div className="px-3 py-1 border-b border-[#1d2337] bg-[#191229] flex flex-wrap items-center justify-between gap-2 text-[10.5px]">
          <div className="flex items-center gap-2">
            <select
              value={selectedLayer.track || 'G2'}
              onChange={(e) =>
                updateLayer(selectedLayer.id, { track: e.target.value }, `Moved ${selectedLayer.label} to ${e.target.value}`)
              }
              className="px-1.5 py-0.5 rounded bg-fuchsia-600/30 border border-fuchsia-400/40 text-fuchsia-200 font-mono font-semibold text-[10px] cursor-pointer"
              title="Move layer to another generated overlay track"
            >
              {[...overlayTracks].reverse().map((tr) => (
                <option key={tr} value={tr} className="bg-[#0e1220]">
                  {tr}
                </option>
              ))}
            </select>
            <span className="font-semibold text-white">{selectedLayer.label}</span>
            <span className="text-slate-400 font-mono text-[10px]">
              @ f{selectedLayer.start_frame} ({selectedLayer.dur_frames}f · WebM Alpha)
            </span>
            <label className="flex items-center gap-1 text-slate-300 text-[10px]">
              Opacity
              <input
                type="range"
                min={0}
                max={100}
                value={Math.round(selectedLayer.opacity * 100)}
                onChange={(e) =>
                  updateLayer(
                    selectedLayer.id,
                    { opacity: Number(e.target.value) / 100 },
                    `Set ${selectedLayer.label} opacity to ${e.target.value}%`,
                  )
                }
                className="w-16 accent-fuchsia-400 h-1 cursor-pointer"
              />
              <span className="font-mono w-7">{Math.round(selectedLayer.opacity * 100)}%</span>
            </label>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() =>
                updateLayer(
                  selectedLayer.id,
                  { visible: !selectedLayer.visible },
                  `${selectedLayer.visible ? 'Hid' : 'Showed'} G1 layer ${selectedLayer.label}`,
                )
              }
              className="px-2 py-0.5 rounded bg-[#231b3a] hover:bg-[#2f244d] text-fuchsia-200 flex items-center gap-1 cursor-pointer"
            >
              {selectedLayer.visible ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
              {selectedLayer.visible ? 'Visible' : 'Hidden'}
            </button>
            <button
              type="button"
              onClick={() =>
                updateLayer(
                  selectedLayer.id,
                  { start_frame: Math.max(0, selectedLayer.start_frame - 4) },
                  `Nudged ${selectedLayer.label} -4f`,
                )
              }
              className="px-1.5 py-0.5 rounded bg-[#1b2238] hover:bg-[#252f4d] text-slate-200 font-mono text-[10px] cursor-pointer"
            >
              -4f
            </button>
            <button
              type="button"
              onClick={() =>
                updateLayer(
                  selectedLayer.id,
                  { start_frame: selectedLayer.start_frame + 4 },
                  `Nudged ${selectedLayer.label} +4f`,
                )
              }
              className="px-1.5 py-0.5 rounded bg-[#1b2238] hover:bg-[#252f4d] text-slate-200 font-mono text-[10px] cursor-pointer"
            >
              +4f
            </button>
            <button
              type="button"
              onClick={() => deleteLayer(selectedLayer.id)}
              title="Remove G1 layer"
              className="p-1 rounded bg-rose-500/20 hover:bg-rose-500/35 text-rose-300 cursor-pointer"
            >
              <Trash2 className="w-3 h-3" />
            </button>
          </div>
        </div>
      )}

      {/* Row 3: Track Headers + Vertically Scrollable / Horizontally Virtualized G2+ / G1 / V1 / A1 Viewport */}
      <div style={{ height: `${tracksHeight}px` }} className="flex overflow-y-auto overflow-x-hidden">
        {/* Left Track Labels (Each Row Independently Resizable + Eye Visibility Toggle!) */}
        <div className="w-[88px] shrink-0 border-r border-[#1f263b] bg-[#0b0e17] flex flex-col text-[9.5px] font-semibold text-slate-400">
          <div style={{ height: `${rulerH}px` }} className="shrink-0 border-b border-[#1d2338] flex items-center justify-center text-slate-500">TC</div>

          {/* G2, G3... Overlay Track Headers */}
          {overlayTracks.map((tr) => {
            const trH = getRowH(tr, 40)
            const vis = isTrackVisible(tr)
            return (
              <div
                key={tr}
                style={{ height: `${trH}px` }}
                className={`shrink-0 relative border-b border-[#1d2338] px-1.5 flex items-center justify-between gap-1 ${
                  vis ? 'text-fuchsia-300' : 'text-slate-500 opacity-60'
                }`}
              >
                <div className="flex flex-col leading-tight">
                  <span className="flex items-center gap-0.5">
                    <Layers className="w-2.5 h-2.5" /> {tr}
                  </span>
                  <span className="text-[8px] text-slate-500 font-normal">Alpha</span>
                </div>
                <button
                  type="button"
                  onClick={() => toggleTrackVisibility(tr)}
                  title={vis ? `Hide ${tr} track` : `Show ${tr} track`}
                  className={`p-1 rounded cursor-pointer transition-colors ${
                    vis ? 'text-fuchsia-300 hover:bg-fuchsia-500/20' : 'text-slate-500 hover:text-slate-300 hover:bg-slate-700/40'
                  }`}
                >
                  {vis ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
                </button>
                <div
                  onMouseDown={(e) => setResizingRow({ row: tr, startY: e.clientY, origH: trH })}
                  onDoubleClick={() => setRowHeights((p) => ({ ...p, [tr]: 40 }))}
                  title={`Drag to resize ${tr} row height (double-click to reset)`}
                  className="absolute bottom-0 left-0 right-0 h-1.5 cursor-row-resize hover:bg-fuchsia-400/60"
                />
              </div>
            )
          })}

          {/* G1 Header (Primary Generated Video) */}
          <div
            style={{ height: `${g1Height}px` }}
            className={`shrink-0 relative border-b border-[#1d2338] px-1.5 flex items-center justify-between gap-1 ${
              isTrackVisible('G1') ? 'text-emerald-300' : 'text-slate-500 opacity-60'
            }`}
          >
            <div className="flex flex-col leading-tight">
              <span className="flex items-center gap-0.5">
                <Sparkles className="w-2.5 h-2.5" /> G1
              </span>
              <span className="text-[8px] text-slate-500 font-normal">Gen Vid</span>
            </div>
            <button
              type="button"
              onClick={() => toggleTrackVisibility('G1')}
              title={isTrackVisible('G1') ? 'Hide G1 generated video' : 'Show G1 generated video'}
              className={`p-1 rounded cursor-pointer transition-colors ${
                isTrackVisible('G1') ? 'text-emerald-300 hover:bg-emerald-500/20' : 'text-slate-500 hover:text-slate-300 hover:bg-slate-700/40'
              }`}
            >
              {isTrackVisible('G1') ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
            </button>
            <div
              onMouseDown={(e) => setResizingRow({ row: 'G1', startY: e.clientY, origH: g1Height })}
              onDoubleClick={() => setRowHeights((p) => ({ ...p, G1: 48 }))}
              title="Drag to resize G1 row height (double-click to reset)"
              className="absolute bottom-0 left-0 right-0 h-1.5 cursor-row-resize hover:bg-emerald-400/60"
            />
          </div>

          {/* V1 Header (Original Source Video) */}
          <div
            style={{ height: `${v1Height}px` }}
            className={`shrink-0 relative border-b border-[#1d2338] px-1.5 flex items-center justify-between gap-1 ${
              isTrackVisible('V1') ? 'text-sky-300' : 'text-slate-500 opacity-60'
            }`}
          >
            <div className="flex flex-col leading-tight">
              <span>V1</span>
              <span className="text-[8px] text-slate-500 font-normal">Source</span>
            </div>
            <button
              type="button"
              onClick={() => toggleTrackVisibility('V1')}
              title={isTrackVisible('V1') ? 'Hide V1 source layer' : 'Show V1 source layer'}
              className={`p-1 rounded cursor-pointer transition-colors ${
                isTrackVisible('V1') ? 'text-sky-300 hover:bg-sky-500/20' : 'text-slate-500 hover:text-slate-300 hover:bg-slate-700/40'
              }`}
            >
              {isTrackVisible('V1') ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
            </button>
            <div
              onMouseDown={(e) => setResizingRow({ row: 'V1', startY: e.clientY, origH: v1Height })}
              onDoubleClick={() => setRowHeights((p) => ({ ...p, V1: 44 }))}
              title="Drag to resize V1 row height (double-click to reset)"
              className="absolute bottom-0 left-0 right-0 h-1.5 cursor-row-resize hover:bg-sky-400/60"
            />
          </div>

          {/* A1 Header (Locked Master Audio) */}
          <div
            style={{ height: `${a1Height}px` }}
            className={`shrink-0 relative px-1.5 flex items-center justify-between gap-1 ${
              isTrackVisible('A1') ? 'text-emerald-300' : 'text-slate-500 opacity-60'
            }`}
          >
            <div className="flex flex-col leading-tight">
              <span>A1</span>
              <span className="text-[8px] text-slate-500 font-normal">Audio</span>
            </div>
            <button
              type="button"
              onClick={() => toggleTrackVisibility('A1')}
              title={isTrackVisible('A1') ? 'Mute A1 master audio' : 'Unmute A1 master audio'}
              className={`p-1 rounded cursor-pointer transition-colors ${
                isTrackVisible('A1') ? 'text-emerald-300 hover:bg-emerald-500/20' : 'text-rose-400 hover:bg-rose-500/20'
              }`}
            >
              {isTrackVisible('A1') ? <Volume2 className="w-3 h-3" /> : <VolumeX className="w-3 h-3" />}
            </button>
            <div
              onMouseDown={(e) => setResizingRow({ row: 'A1', startY: e.clientY, origH: a1Height })}
              onDoubleClick={() => setRowHeights((p) => ({ ...p, A1: 44 }))}
              title="Drag to resize A1 row height (double-click to reset)"
              className="absolute bottom-0 left-0 right-0 h-1.5 cursor-row-resize hover:bg-emerald-400/60"
            />
          </div>
        </div>

        {/* Scrollable Timeline Canvas */}
        <div
          ref={scrollContainerRef}
          onScroll={(e) => setScrollLeft((e.currentTarget as HTMLDivElement).scrollLeft)}
          onWheel={handleWheelZoom}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect()
            setHoverX(e.clientX - rect.left + e.currentTarget.scrollLeft)
          }}
          onMouseLeave={() => setHoverX(null)}
          className="flex-1 overflow-x-auto overflow-y-hidden relative bg-[#111524]"
        >
          {loadingSeq && !nleState ? (
            <div className="h-full flex items-center justify-center text-xs text-slate-400 gap-2">
              <Loader2 className="w-4 h-4 animate-spin text-violet-400" />
              Loading NLE sequence...
            </div>
          ) : (
            <div style={{ width: `${contentWidthPx}px` }} className="relative h-full">
              {/* Time Ruler */}
              <div
                onClick={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect()
                  const sec = Math.max(0, Math.min(totalSec, (e.clientX - rect.left) / pxPerSec))
                  onSeekSec(sec)
                }}
                className="h-5 border-b border-[#222940] bg-[#0d101c] relative cursor-pointer"
              >
                {rulerTicks.map((s) => (
                  <div
                    key={s}
                    style={{ transform: `translateX(${s * pxPerSec}px)` }}
                    className="absolute top-0 bottom-0 border-l border-[#2c3554] pl-1 text-[9px] font-mono text-slate-400 pointer-events-none"
                  >
                    {fmtTcFrames(s, fps).slice(0, 5)}
                  </div>
                ))}

                {/* Drift Marker Pins */}
                {openMarkers.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation()
                      onMarkerClick(m)
                    }}
                    style={{ transform: `translateX(${m.timecode_sec * pxPerSec}px)` }}
                    title={`Drift Marker: ${m.failure_pattern} @ ${fmtTcFrames(m.timecode_sec, fps)}`}
                    className={`absolute top-0.5 -ml-2 z-20 w-4 h-4 rounded-full text-[9px] font-bold flex items-center justify-center border cursor-pointer ${
                      m.severity === 'critical'
                        ? 'bg-rose-500 border-rose-200 text-white'
                        : 'bg-amber-500 border-amber-200 text-black'
                    } ${activeMarkerId === m.id ? 'ring-2 ring-white' : ''}`}
                  >
                    !
                  </button>
                ))}
              </div>

              {/* G2, G3... Transparent Generated Overlay Tracks */}
              {overlayTracks.map((tr) => {
                const trH = getRowH(tr, 40)
                const trLayers = layers.filter((ly) => (ly.track || 'G2').toUpperCase() === tr)
                return (
                  <div
                    key={tr}
                    onClick={(e) => {
                      const rect = e.currentTarget.getBoundingClientRect()
                      const sec = Math.max(0, Math.min(totalSec, (e.clientX - rect.left) / pxPerSec))
                      onSeekSec(sec)
                    }}
                    style={{ height: `${trH}px` }}
                    className={`border-b border-[#222940] bg-[#130f22]/75 relative cursor-pointer transition-opacity ${
                      isTrackVisible(tr) ? 'opacity-100' : 'opacity-30'
                    }`}
                  >
                    {trLayers.length === 0 && (
                      <div
                        style={{ transform: `translateX(${scrollLeft + 12}px)` }}
                        className="absolute top-1/2 -translate-y-1/2 left-0 text-[10px] text-fuchsia-300/45 pointer-events-none"
                      >
                        {tr} Transparent Layers — select any clip and click &ldquo;Isolate → {tr}&rdquo;
                      </div>
                    )}
                    {trLayers.map((ly) => {
                      const x = (ly.start_frame / fps) * pxPerSec
                      const w = Math.max(12, (ly.dur_frames / fps) * pxPerSec)
                      const isSel = selectedLayerId === ly.id
                      return (
                        <div
                          key={ly.id}
                          onClick={(e) => {
                            e.stopPropagation()
                            setSelectedLayerId(ly.id)
                            setSelectedClipId(null)
                            onSeekSec(ly.start_frame / fps + 0.01)
                          }}
                          style={{ transform: `translateX(${x}px)`, width: `${w}px` }}
                          className={`absolute top-1 bottom-1 rounded-[5px] border px-1.5 flex items-center justify-between gap-1 overflow-hidden cursor-pointer transition-colors ${
                            ly.visible
                              ? 'bg-fuchsia-600/35 border-fuchsia-400/60 hover:bg-fuchsia-600/45 text-fuchsia-100'
                              : 'bg-slate-800/40 border-slate-600/50 text-slate-400 opacity-60'
                          } ${isSel ? 'ring-2 ring-cyan-300 z-10' : ''}`}
                        >
                          <span className="text-[9.5px] font-semibold truncate">{ly.label}</span>
                          {w >= 72 && (
                            <span className="text-[8.5px] font-mono text-fuchsia-200/80 shrink-0">
                              {Math.round(ly.opacity * 100)}%
                            </span>
                          )}
                        </div>
                      )
                    })}
                  </div>
                )
              })}

              {/* G1 Primary Generated Video Track (Rendered AI Takes & Keyframes) */}
              <div
                onClick={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect()
                  const sec = Math.max(0, Math.min(totalSec, (e.clientX - rect.left) / pxPerSec))
                  onSeekSec(sec)
                }}
                style={{ height: `${g1Height}px` }}
                className={`border-b border-[#222940] bg-[#0e1522] relative cursor-pointer transition-opacity ${
                  isTrackVisible('G1') ? 'opacity-100' : 'opacity-30'
                }`}
              >
                {visibleClips.map((p) => {
                  const x = (p.startFrame / fps) * pxPerSec
                  const w = Math.max(4, (p.durFrames / fps) * pxPerSec)
                  const chunk = chunkById.get(p.item.chunk_id)
                  const hasVid = Boolean(p.item.video_take_id || (chunk?.video_takes?.length || 0) > 0)
                  const hasKf = Boolean(chunk?.keyframe_takes?.length)
                  const isSel = selectedClipId === p.item.id
                  const hasDissolve = p.item.transition_in_type === 'cross_dissolve' && p.item.transition_in_frames > 0
                  const showDetails = w >= 42
                  const activeTake = chunk?.video_takes?.find((t) => t.id === p.item.video_take_id) || chunk?.video_takes?.find((t) => t.is_active)

                  if (!hasVid && !hasKf) {
                    return (
                      <div
                        key={`g1-empty-${p.item.id}`}
                        onClick={(e) => {
                          e.stopPropagation()
                          setSelectedClipId(p.item.id)
                          setSelectedLayerId(null)
                          onSelectChunk(p.item.chunk_id, 'G1')
                          onSeekSec(p.startFrame / fps + 0.01)
                        }}
                        style={{ transform: `translateX(${x}px)`, width: `${w}px` }}
                        className={`absolute top-1.5 bottom-1.5 rounded-[4px] border border-dashed border-slate-700/45 hover:border-slate-500/60 transition-colors ${
                          isSel ? 'ring-1 ring-cyan-300/70' : ''
                        }`}
                      />
                    )
                  }

                  return (
                    <div
                      key={`g1-${p.item.id}`}
                      onClick={(e) => {
                        e.stopPropagation()
                        setSelectedClipId(p.item.id)
                        setSelectedLayerId(null)
                        onSelectChunk(p.item.chunk_id, 'G1')
                        const parentRect = e.currentTarget.parentElement!.getBoundingClientRect()
                        const clickSec = Math.max(0, (e.clientX - parentRect.left) / pxPerSec)
                        onSeekSec(clickSec)
                      }}
                      style={{ transform: `translateX(${x}px)`, width: `${w}px` }}
                      className={`absolute top-1 bottom-1 rounded-[5px] border overflow-hidden transition-colors ${
                        hasVid
                          ? 'bg-emerald-600/32 border-emerald-400/55 hover:bg-emerald-600/42'
                          : 'bg-violet-600/30 border-violet-400/50 hover:bg-violet-600/40'
                      } ${isSel ? 'ring-2 ring-cyan-300 z-10' : ''}`}
                    >
                      {hasDissolve && (
                        <div
                          title={`${p.item.transition_in_frames}f cross-dissolve`}
                          className="absolute left-0 top-0 bottom-0 w-2 bg-gradient-to-r from-cyan-400/80 to-transparent pointer-events-none"
                        />
                      )}
                      {showDetails && (
                        <div className="px-1.5 py-0.5 flex flex-col justify-between h-full pointer-events-none">
                          <div className="flex items-center justify-between gap-1 text-[9.5px] font-mono text-white/95 truncate">
                            <span className="truncate font-semibold">{p.item.label}</span>
                            {w >= 72 && (
                              <span className="text-[8.5px] text-emerald-200/85 shrink-0">
                                {activeTake ? `v${activeTake.version}` : 'KF'}
                              </span>
                            )}
                          </div>
                          {w >= 86 && (
                            <div className="text-[8.5px] text-slate-200/75 truncate">
                              {activeTake ? activeTake.model_id : 'Keyframe Only'}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )
                })}
              </div>

              {/* V1 Original Source Video Track (Editorial Cut: Razor, Trim, Roll, Reorder) */}
              <div
                onClick={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect()
                  const x = e.clientX - rect.left
                  const sec = Math.max(0, Math.min(totalSec, x / pxPerSec))
                  if (tool === 'razor') {
                    handleRazorSplitAtFrame(Math.round(sec * fps))
                  } else {
                    onSeekSec(sec)
                  }
                }}
                style={{ height: `${v1Height}px` }}
                className={`border-b border-[#222940] bg-[#101625] relative transition-opacity ${
                  tool === 'razor' ? 'cursor-crosshair' : 'cursor-pointer'
                } ${isTrackVisible('V1') ? 'opacity-100' : 'opacity-30'}`}
              >
                {visibleClips.map((p) => {
                  const x = (p.startFrame / fps) * pxPerSec
                  const w = Math.max(4, (p.durFrames / fps) * pxPerSec)
                  const isSel = selectedClipId === p.item.id
                  const showDetails = w >= 42

                  return (
                    <div
                      key={p.item.id}
                      onClick={(e) => {
                        e.stopPropagation()
                        if (tool === 'razor') {
                          const parentRect = e.currentTarget.parentElement!.getBoundingClientRect()
                          const clickSec = Math.max(0, (e.clientX - parentRect.left) / pxPerSec)
                          handleRazorSplitAtFrame(Math.round(clickSec * fps))
                          return
                        }
                        setSelectedClipId(p.item.id)
                        setSelectedLayerId(null)
                        onSelectChunk(p.item.chunk_id, 'V1')
                        const parentRect = e.currentTarget.parentElement!.getBoundingClientRect()
                        const clickSec = Math.max(0, (e.clientX - parentRect.left) / pxPerSec)
                        onSeekSec(clickSec)
                      }}
                      style={{ transform: `translateX(${x}px)`, width: `${w}px` }}
                      className={`absolute top-1 bottom-1 rounded-[5px] border overflow-hidden group transition-colors bg-sky-900/28 border-sky-500/35 hover:bg-sky-800/38 ${
                        isSel ? 'ring-2 ring-cyan-300 z-10' : ''
                      }`}
                    >
                      {showDetails && (
                        <div className="px-1.5 py-0.5 flex items-center justify-between gap-1 h-full pointer-events-none text-[9.5px] font-mono text-sky-100/90">
                          <span className="truncate font-semibold">{p.item.label}</span>
                          {w >= 72 && <span className="text-[8.5px] text-sky-300/75 shrink-0">{p.durFrames}f</span>}
                        </div>
                      )}

                      {/* Trim/Roll Handles (Select Tool) */}
                      {tool === 'select' && w >= 16 && (
                        <>
                          <div
                            onMouseDown={(e) => {
                              e.stopPropagation()
                              setSelectedClipId(p.item.id)
                              setTrimDrag({
                                clipIndex: p.index,
                                edge: 'left',
                                startX: e.clientX,
                                origIn: p.item.in_frame,
                                origOut: p.item.out_frame,
                                previewDeltaFrames: 0,
                              })
                            }}
                            title={syncLock ? 'Drag to Roll Trim (Sync Locked)' : 'Drag to Ripple Trim'}
                            className="absolute left-0 top-0 bottom-0 w-1.5 cursor-ew-resize bg-transparent group-hover:bg-cyan-300/60"
                          />
                          <div
                            onMouseDown={(e) => {
                              e.stopPropagation()
                              setSelectedClipId(p.item.id)
                              setTrimDrag({
                                clipIndex: p.index,
                                edge: 'right',
                                startX: e.clientX,
                                origIn: p.item.in_frame,
                                origOut: p.item.out_frame,
                                previewDeltaFrames: 0,
                              })
                            }}
                            title={syncLock ? 'Drag to Roll Trim (Sync Locked)' : 'Drag to Ripple Trim'}
                            className="absolute right-0 top-0 bottom-0 w-1.5 cursor-ew-resize bg-transparent group-hover:bg-cyan-300/60"
                          />
                        </>
                      )}
                    </div>
                  )
                })}
              </div>

              {/* A1 Locked Master Audio Waveform Lane (Sticky Viewport Canvas2D!) */}
              <div
                onClick={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect()
                  const sec = Math.max(0, Math.min(totalSec, (e.clientX - rect.left) / pxPerSec))
                  onSeekSec(sec)
                }}
                style={{ height: `${a1Height}px` }}
                className={`relative bg-[#0c101b] cursor-pointer transition-opacity ${
                  isTrackVisible('A1') ? 'opacity-100' : 'opacity-30'
                }`}
              >
                <canvas
                  ref={waveCanvasRef}
                  style={{ transform: `translateX(${scrollLeft}px)`, height: `${Math.max(24, a1Height - 8)}px` }}
                  className="absolute top-1 left-0 pointer-events-none"
                />
                {!waveform?.levels?.l2?.peaks?.length && (
                  <div
                    style={{ transform: `translateX(${scrollLeft + 12}px)` }}
                    className="absolute top-2.5 left-0 text-[10px] text-slate-500 pointer-events-none"
                  >
                    Click &ldquo;Edit Proxies&rdquo; to build A1 master audio waveform
                  </div>
                )}
              </div>

              {/* Razor Hover Guide */}
              {tool === 'razor' && hoverX !== null && (
                <div
                  style={{ transform: `translateX(${hoverX}px)` }}
                  className="absolute top-5 bottom-0 w-[1.5px] bg-rose-400/85 pointer-events-none z-20"
                />
              )}

              {/* Zero-Jank Playhead (GPU transform translateX) */}
              <div
                style={{ transform: `translateX(${playheadX}px)` }}
                className="absolute top-0 bottom-0 w-[1.5px] bg-cyan-400 shadow-[0_0_8px_rgba(34,211,238,0.9)] pointer-events-none z-30"
              >
                <div className="w-2.5 h-2.5 -ml-[4px] top-0 rounded-b-sm bg-cyan-300 border border-slate-900" />
              </div>
            </div>
          )}
        </div>
      </div>
      {showStyleShiftDrawer && selectedPlaced && selectedChunk && (
        <StyleShiftDrawer
          project={project}
          chunk={selectedChunk}
          clipItem={selectedPlaced.item}
          timelineStartFrame={selectedPlaced.startFrame}
          overlayTracks={overlayTracks}
          onClose={() => setShowStyleShiftDrawer(false)}
          onToast={onToast}
        />
      )}
    </div>
  )
}
