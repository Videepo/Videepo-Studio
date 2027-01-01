import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  Columns2,
  Download,
  Film,
  Flag,
  Loader2,
  Pause,
  Play,
  ScanEye,
  SkipBack,
  SkipForward,
  Sparkles,
  Wrench,
} from 'lucide-react'
import {
  api,
  mediaUrl,
  type DriftMarker,
  type ExportPreset,
  type NleLayerItem,
  type ResolvedExportPreset,
} from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'
import { patchProjectNavState, readProjectNavState } from '../../utils/sessionMemory'
import type { Chunk, Project } from '../../types/videepo'
import { NLETimelineTrack } from './NLETimelineTrack'

type PreviewMode = 'target' | 'source' | 'wipe' | 'split'
type DeckSlot = 0 | 1

function fmtTc(sec: number): string {
  const s = Math.max(0, sec)
  const m = Math.floor(s / 60)
  const rem = s - m * 60
  return `${String(m).padStart(2, '0')}:${rem.toFixed(1).padStart(4, '0')}`
}

function getActiveVideoTake(chunk: Chunk | null) {
  if (!chunk?.video_takes?.length) return null
  return chunk.video_takes.find((v) => v.is_active) || chunk.video_takes[0] || null
}

function getActiveKfTake(chunk: Chunk | null) {
  if (!chunk?.keyframe_takes?.length) return null
  return chunk.keyframe_takes.find((k) => k.is_active) || chunk.keyframe_takes[0] || null
}

export function NLEEditorWorkspace({
  project,
  leftPane,
  rightPane,
}: {
  project: Project
  leftPane?: ReactNode
  rightPane?: ReactNode
}) {
  const chunks = useVideepoStore((s) => s.chunks)
  const characterBible = useVideepoStore((s) => s.characterBible)
  const selectedChunkIds = useVideepoStore((s) => s.selectedChunkIds)
  const setSelectedChunkIds = useVideepoStore((s) => s.setSelectedChunkIds)
  const inspector = useVideepoStore((s) => s.inspector)
  const setInspector = useVideepoStore((s) => s.setInspector)
  const replaceChunk = useVideepoStore((s) => s.replaceChunk)
  const refreshActiveProjectData = useVideepoStore((s) => s.refreshActiveProjectData)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const [previewMode, setPreviewMode] = useState<PreviewMode>('wipe')
  const [wipePct, setWipePct] = useState(50)
  const [isPlaying, setIsPlaying] = useState(false)
  const [shuttleRate, setShuttleRate] = useState(1)
  const [playheadSec, setPlayheadSec] = useState(() => {
    const saved = readProjectNavState(project.id)
    return typeof saved.playheadSec === 'number' && saved.playheadSec >= 0 ? saved.playheadSec : 0
  })
  const [g1Layers, setG1Layers] = useState<NleLayerItem[]>([])
  const [nleFps, setNleFps] = useState<number>(project.effective_fps || 16)
  const [trackVis, setTrackVis] = useState<Record<string, boolean>>({ G2: true, G1: true, V1: true, A1: true })
  const overlayVideoRefs = useRef<Record<string, HTMLVideoElement | null>>({})

  // Sync A1 audio mute with track visibility toggle
  useEffect(() => {
    if (masterAudioRef.current) {
      masterAudioRef.current.muted = trackVis.A1 === false
    }
  }, [trackVis.A1])

  const activeOverlayLayers = useMemo(() => {
    const f = playheadSec * nleFps
    return g1Layers
      .filter((ly) => {
        const tr = (ly.track || 'G2').toUpperCase()
        if (!ly.visible || trackVis[tr] === false) return false
        const linkedChunk = ly.source_chunk_id ? chunks.find((c) => c.id === ly.source_chunk_id) : null
        if (linkedChunk) {
          return playheadSec >= linkedChunk.start_sec && playheadSec < Math.max(linkedChunk.end_sec, linkedChunk.start_sec + 0.05)
        }
        return f >= ly.start_frame && f < ly.start_frame + ly.dur_frames
      })
      .sort((a, b) => {
        const na = Number((a.track || 'G2').slice(1)) || 2
        const nb = Number((b.track || 'G2').slice(1)) || 2
        return na - nb
      })
  }, [g1Layers, chunks, playheadSec, nleFps, trackVis])

  // Sync all active G2+ transparent overlay videos with playhead & play/pause
  useEffect(() => {
    const eps = isPlaying ? 0.16 : 0.015
    for (const ly of activeOverlayLayers) {
      const gv = overlayVideoRefs.current[ly.id]
      if (!gv) continue
      const linkedChunk = ly.source_chunk_id ? chunks.find((c) => c.id === ly.source_chunk_id) : null
      const startSec = linkedChunk ? linkedChunk.start_sec : ly.start_frame / nleFps
      const localSec = Math.max(0, playheadSec - startSec)
      if (Math.abs(gv.currentTime - localSec) > eps) {
        try {
          gv.currentTime = localSec
        } catch {}
      }
      if (isPlaying) gv.play().catch(() => {})
      else gv.pause()
    }
  }, [activeOverlayLayers, chunks, playheadSec, nleFps, isPlaying])

  useEffect(() => {
    const saved = readProjectNavState(project.id)
    setPlayheadSec(typeof saved.playheadSec === 'number' && saved.playheadSec >= 0 ? saved.playheadSec : 0)
  }, [project.id])

  useEffect(() => {
    const t = window.setTimeout(() => {
      patchProjectNavState(project.id, { playheadSec: Number(playheadSec.toFixed(2)) })
    }, 250)
    return () => window.clearTimeout(t)
  }, [project.id, playheadSec])

  // Double-buffered A/B decks so chunk-to-chunk cuts swap instantly with zero black-frame flicker
  const [activeDeck, setActiveDeck] = useState<DeckSlot>(0)
  const [deckChunkIds, setDeckChunkIds] = useState<[string | null, string | null]>([null, null])

  const [markers, setMarkers] = useState<DriftMarker[]>([])
  const [scanningDrift, setScanningDrift] = useState(false)
  const [activeMarkerId, setActiveMarkerId] = useState<string | null>(null)
  const [applyingFixId, setApplyingFixId] = useState<string | null>(null)
  const [secondPassOpen, setSecondPassOpen] = useState(false)
  const [secondPassFormId, setSecondPassFormId] = useState<string>('')
  const [secondPassScope, setSecondPassScope] = useState<'current' | 'episode'>('current')
  const [runningSecondPass, setRunningSecondPass] = useState(false)
  const [exporting, setExporting] = useState(false)
  const [exportMenuOpen, setExportMenuOpen] = useState(false)
  const [exportPresets, setExportPresets] = useState<ExportPreset[]>([])
  const [selectedPresetId, setSelectedPresetId] = useState<string>('')
  const [resolvedPreset, setResolvedPreset] = useState<ResolvedExportPreset | null>(null)

  const srcRefs = useRef<[HTMLVideoElement | null, HTMLVideoElement | null]>([null, null])
  const tgtRefs = useRef<[HTMLVideoElement | null, HTMLVideoElement | null]>([null, null])
  const masterAudioRef = useRef<HTMLAudioElement | null>(null)
  const timelineRef = useRef<HTMLDivElement | null>(null)
  const wipingRef = useRef(false)
  const monitorRef = useRef<HTMLDivElement | null>(null)
  const advancingRef = useRef(false)
  const pendingSwapRef = useRef<{
    deck: DeckSlot
    chunkId: string
    localSec: number
    autoplay: boolean
    absSec: number
  } | null>(null)
  const pendingSwapTimerRef = useRef<number | null>(null)

  const sortedChunks = useMemo(
    () => [...chunks].sort((a, b) => a.chunk_index - b.chunk_index),
    [chunks],
  )

  const chunkById = useMemo(() => {
    const m = new Map<string, Chunk>()
    for (const c of sortedChunks) m.set(c.id, c)
    return m
  }, [sortedChunks])

  const totalDuration = useMemo(() => {
    if (sortedChunks.length === 0) return 1
    const last = sortedChunks[sortedChunks.length - 1]
    return Math.max(1, last.end_sec || last.start_sec + last.duration_sec)
  }, [sortedChunks])

  const activeChunk: Chunk | null = useMemo(() => {
    if (sortedChunks.length === 0) return null
    const found = sortedChunks.find(
      (c) => playheadSec >= c.start_sec && playheadSec < Math.max(c.end_sec, c.start_sec + 0.05),
    )
    if (found) return found
    if (selectedChunkIds.length > 0) {
      const sel = chunkById.get(selectedChunkIds[0])
      if (sel) return sel
    }
    return sortedChunks[0]
  }, [sortedChunks, playheadSec, selectedChunkIds, chunkById])

  const activeChunkIdx = useMemo(
    () => (activeChunk ? sortedChunks.findIndex((c) => c.id === activeChunk.id) : -1),
    [sortedChunks, activeChunk],
  )

  const nextChunk: Chunk | null = useMemo(() => {
    if (activeChunkIdx < 0 || activeChunkIdx + 1 >= sortedChunks.length) return null
    return sortedChunks[activeChunkIdx + 1]
  }, [sortedChunks, activeChunkIdx])

  // Keep active deck assigned to activeChunk, and standby deck preloading nextChunk!
  // Never clobber an in-flight hidden-deck swap (prevents cross-chunk flicker during scrubbing/arrow stepping).
  useEffect(() => {
    if (!activeChunk) return
    if (pendingSwapRef.current) return
    setDeckChunkIds((prev) => {
      const standby: DeckSlot = activeDeck === 0 ? 1 : 0
      const wantActive = activeChunk.id
      const wantStandby = nextChunk?.id || null
      if (prev[activeDeck] === wantActive && prev[standby] === wantStandby) return prev
      const next: [string | null, string | null] = [...prev] as [string | null, string | null]
      next[activeDeck] = wantActive
      next[standby] = wantStandby
      return next
    })
  }, [activeChunk?.id, nextChunk?.id, activeDeck])

  const activeVideoTake = useMemo(() => getActiveVideoTake(activeChunk), [activeChunk])
  const activeKfTake = useMemo(() => getActiveKfTake(activeChunk), [activeChunk])

  // Sync playhead when user selects a chunk from the sidebar/inspector
  useEffect(() => {
    if (!selectedChunkIds.length || !sortedChunks.length) return
    const sel = chunkById.get(selectedChunkIds[0])
    if (sel && (playheadSec < sel.start_sec - 0.02 || playheadSec >= Math.max(sel.end_sec, sel.start_sec + 0.05) + 0.02)) {
      setPlayheadSec(sel.start_sec + 0.01)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedChunkIds[0]])

  // Load drift markers for project
  const refreshMarkers = useCallback(async () => {
    try {
      const res = await api.listDriftMarkers(project.id)
      setMarkers(res.markers || [])
    } catch {
      // ignore if backend restarting
    }
  }, [project.id])

  useEffect(() => {
    refreshMarkers()
  }, [refreshMarkers])

  // Load named base export presets & resolve active Episode/Character overrides
  useEffect(() => {
    api
      .listExportPresets('base')
      .then((res) => {
        setExportPresets(res.presets || [])
        const def = (res.presets || []).find((p) => p.is_default) || res.presets?.[0]
        if (def && !selectedPresetId) setSelectedPresetId(def.id)
      })
      .catch(() => {})
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project.id])

  useEffect(() => {
    if (!exportMenuOpen) return
    api
      .resolveExportPreset({
        base_preset: selectedPresetId || undefined,
        project_id: project.id,
        character_form_id: activeChunk?.character_form_ids?.[0] || undefined,
      })
      .then(setResolvedPreset)
      .catch(() => {})
  }, [exportMenuOpen, selectedPresetId, project.id, activeChunk?.character_form_ids])

  const openMarkers = useMemo(() => markers.filter((m) => m.status === 'open'), [markers])
  const activeMarker = useMemo(
    () => markers.find((m) => m.id === activeMarkerId) || null,
    [markers, activeMarkerId],
  )

  const seekActiveDeckToLocalTime = useCallback(
    (localSec: number, deck: DeckSlot = activeDeck, force: boolean = true) => {
      const t = Math.max(0, localSec)
      const eps = force ? 0.005 : 0.12
      const sv = srcRefs.current[deck]
      const tv = tgtRefs.current[deck]
      if (sv && Math.abs(sv.currentTime - t) > eps) {
        try {
          sv.currentTime = t
        } catch {
          // ignore
        }
      }
      if (tv && Math.abs(tv.currentTime - t) > eps) {
        try {
          tv.currentTime = t
        } catch {
          // ignore
        }
      }
    },
    [activeDeck],
  )

  const playDeck = useCallback((deck: DeckSlot, absSec?: number) => {
    const sv = srcRefs.current[deck]
    const tv = tgtRefs.current[deck]
    const ma = masterAudioRef.current
    if (ma) {
      if (absSec !== undefined && Math.abs(ma.currentTime - absSec) > 0.12) {
        try {
          ma.currentTime = Math.max(0, absSec)
        } catch {
          // ignore
        }
      }
      ma.play().catch(() => {})
    }
    sv?.play().catch(() => {})
    tv?.play().catch(() => {})
  }, [])

  const pauseAllDecks = useCallback(() => {
    masterAudioRef.current?.pause()
    for (const d of [0, 1] as DeckSlot[]) {
      srcRefs.current[d]?.pause()
      tgtRefs.current[d]?.pause()
    }
  }, [])

  // Play / Pause control synced across continuous master audio + active visual deck
  const togglePlay = useCallback(() => {
    setIsPlaying((prev) => {
      const next = !prev
      if (next) {
        playDeck(activeDeck, playheadSec)
      } else {
        pauseAllDecks()
      }
      return next
    })
  }, [activeDeck, playheadSec, playDeck, pauseAllDecks])

  // Keyboard shortcuts: Space (play/pause), J/K/L (shuttle), ←/→ (frame step), ↑/↓ (cut jump), Tab (Source/Target)
  useEffect(() => {
    const fpsEff = Math.max(1, project.effective_fps || 16)
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
      if (e.code === 'Space') {
        e.preventDefault()
        setShuttleRate(1)
        togglePlay()
      } else if (e.code === 'Tab' && !e.ctrlKey && !e.altKey) {
        e.preventDefault()
        setPreviewMode((m) => (m === 'source' ? 'target' : 'source'))
      } else if (!e.ctrlKey && !e.metaKey && !e.altKey) {
        const k = e.key.toLowerCase()
        if (k === 'k') {
          e.preventDefault()
          setIsPlaying(false)
          setShuttleRate(1)
          pauseAllDecks()
        } else if (k === 'l') {
          e.preventDefault()
          const nextRate = isPlaying ? (shuttleRate === 1 ? 2 : 1) : 1
          setShuttleRate(nextRate)
          if (masterAudioRef.current) masterAudioRef.current.playbackRate = nextRate
          for (const d of [0, 1] as DeckSlot[]) {
            if (srcRefs.current[d]) srcRefs.current[d]!.playbackRate = nextRate
            if (tgtRefs.current[d]) tgtRefs.current[d]!.playbackRate = nextRate
          }
          if (!isPlaying) {
            setIsPlaying(true)
            playDeck(activeDeck, playheadSec)
          }
        } else if (k === 'j') {
          e.preventDefault()
          setIsPlaying(false)
          setShuttleRate(1)
          pauseAllDecks()
          const stepBack = Math.max(0, playheadSec - 1.0)
          seekTimeline(stepBack)
        } else if (e.key === 'ArrowLeft') {
          e.preventDefault()
          setIsPlaying(false)
          pauseAllDecks()
          const frames = e.shiftKey ? 10 : 1
          seekTimeline(Math.max(0, playheadSec - frames / fpsEff))
        } else if (e.key === 'ArrowRight') {
          e.preventDefault()
          setIsPlaying(false)
          pauseAllDecks()
          const frames = e.shiftKey ? 10 : 1
          seekTimeline(Math.min(totalDuration, playheadSec + frames / fpsEff))
        } else if (e.key === 'ArrowUp') {
          e.preventDefault()
          stepChunk(-1)
        } else if (e.key === 'ArrowDown') {
          e.preventDefault()
          stepChunk(1)
        }
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [togglePlay, pauseAllDecks, playDeck, activeDeck, playheadSec, isPlaying, shuttleRate, project.effective_fps, totalDuration])

  // Seamless zero-flicker handoff to the already-preloaded standby deck!
  const advanceToNextChunk = useCallback(() => {
    if (advancingRef.current || !activeChunk || !isPlaying) return
    if (!nextChunk) {
      setIsPlaying(false)
      pauseAllDecks()
      return
    }
    advancingRef.current = true
    const standby: DeckSlot = activeDeck === 0 ? 1 : 0
    const nextSv = srcRefs.current[standby]
    const nextTv = tgtRefs.current[standby]
    const oldSv = srcRefs.current[activeDeck]
    const oldTv = tgtRefs.current[activeDeck]

    // Reset standby deck to frame 0 and start playing BEFORE swapping visibility
    try {
      if (nextSv && nextSv.currentTime > 0.05) nextSv.currentTime = 0
      if (nextTv && nextTv.currentTime > 0.05) nextTv.currentTime = 0
    } catch {
      // ignore
    }
    nextSv?.play().catch(() => {})
    nextTv?.play().catch(() => {})

    // Swap active deck immediately (zero unmount, zero black frame!)
    setActiveDeck(standby)
    setPlayheadSec(nextChunk.start_sec + 0.01)
    setSelectedChunkIds([nextChunk.id])
    setInspector({ kind: 'output_chunk', chunkId: nextChunk.id })

    // Pause the old deck after swap
    oldSv?.pause()
    oldTv?.pause()

    window.setTimeout(() => {
      advancingRef.current = false
    }, 120)
  }, [activeChunk, activeDeck, isPlaying, nextChunk, pauseAllDecks, setInspector, setSelectedChunkIds])

  const handleMasterAudioTimeUpdate = () => {
    const ma = masterAudioRef.current
    if (!ma || !activeChunk || !isPlaying) return
    const absT = ma.currentTime
    setPlayheadSec(absT)

    // Seamless visual handoff to preloaded standby deck right at the chunk cut (audio never cuts!)
    if (absT >= activeChunk.end_sec - 0.04) {
      advanceToNextChunk()
      return
    }

    // Keep both active visual decks locked to the continuous master audio clock
    const localT = Math.max(0, absT - activeChunk.start_sec)
    const sv = srcRefs.current[activeDeck]
    const tv = tgtRefs.current[activeDeck]
    if (sv && Math.abs(sv.currentTime - localT) > 0.16) {
      try {
        sv.currentTime = localT
      } catch {
        // ignore
      }
    }
    if (tv && Math.abs(tv.currentTime - localT) > 0.16) {
      try {
        tv.currentTime = localT
      } catch {
        // ignore
      }
    }
  }

  const handleDeckTimeUpdate = (deck: DeckSlot) => {
    // Master audio drives the clock when available; fallback to video clock only if master audio isn't playing
    if (masterAudioRef.current && !masterAudioRef.current.paused) return
    if (deck !== activeDeck || !activeChunk || !isPlaying) return
    const sv = srcRefs.current[deck]
    const tv = tgtRefs.current[deck]
    const master = (previewMode === 'source' ? sv : tv) || sv
    if (!master) return

    setPlayheadSec(activeChunk.start_sec + master.currentTime)
    if (master.duration && isFinite(master.duration) && master.duration - master.currentTime <= 0.045) {
      advanceToNextChunk()
    }
  }

  const handleDeckEnded = (deck: DeckSlot) => {
    if (deck !== activeDeck) return
    advanceToNextChunk()
  }

  const clearPendingSwap = useCallback(() => {
    pendingSwapRef.current = null
    if (pendingSwapTimerRef.current !== null) {
      window.clearTimeout(pendingSwapTimerRef.current)
      pendingSwapTimerRef.current = null
    }
  }, [])

  const commitPendingSwap = useCallback(
    (deck: DeckSlot) => {
      const p = pendingSwapRef.current
      if (!p || p.deck !== deck) return
      clearPendingSwap()
      setActiveDeck(deck)
      if (p.autoplay) {
        const oldDeck: DeckSlot = deck === 0 ? 1 : 0
        srcRefs.current[oldDeck]?.pause()
        tgtRefs.current[oldDeck]?.pause()
        playDeck(deck, p.absSec)
      }
    },
    [clearPendingSwap, playDeck],
  )

  const handleDeckLoadedMetadata = useCallback(
    (slot: DeckSlot, el: HTMLVideoElement) => {
      const p = pendingSwapRef.current
      if (!p || p.deck !== slot) return
      const targetT = Math.max(0, Math.min(el.duration && isFinite(el.duration) ? Math.max(0, el.duration - 0.01) : p.localSec, p.localSec))
      if (Math.abs(el.currentTime - targetT) > 0.008) {
        try {
          el.currentTime = targetT
        } catch {
          // ignore
        }
      } else if (el.readyState >= 2) {
        commitPendingSwap(slot)
      }
    },
    [commitPendingSwap],
  )

  const handleDeckFrameReady = useCallback(
    (slot: DeckSlot, el: HTMLVideoElement) => {
      const p = pendingSwapRef.current
      if (!p || p.deck !== slot) return
      const targetT = Math.max(0, Math.min(el.duration && isFinite(el.duration) ? Math.max(0, el.duration - 0.01) : p.localSec, p.localSec))
      if (Math.abs(el.currentTime - targetT) <= 0.18) {
        commitPendingSwap(slot)
      }
    },
    [commitPendingSwap],
  )

  const seekTimeline = (sec: number) => {
    const clamped = Math.max(0, Math.min(totalDuration - 0.01, sec))
    setPlayheadSec(clamped)
    if (masterAudioRef.current) {
      try {
        masterAudioRef.current.currentTime = clamped
      } catch {
        // ignore
      }
    }
    const target = sortedChunks.find(
      (c) => clamped >= c.start_sec && clamped < Math.max(c.end_sec, c.start_sec + 0.05),
    )
    if (target) {
      setSelectedChunkIds([target.id])
      if (inspector.kind === 'source_chunk') {
        setInspector({ kind: 'source_chunk', chunkId: target.id })
      } else {
        setInspector({ kind: 'output_chunk', chunkId: target.id })
      }
      const localSec = Math.max(0, clamped - target.start_sec)
      const standby: DeckSlot = activeDeck === 0 ? 1 : 0

      if (deckChunkIds[activeDeck] === target.id) {
        clearPendingSwap()
        seekActiveDeckToLocalTime(localSec, activeDeck, true)
        return
      }

      const targetHasVideo =
        previewMode === 'source' ||
        previewMode === 'wipe' ||
        previewMode === 'split' ||
        Boolean(getActiveVideoTake(target))

      if (deckChunkIds[standby] === target.id) {
        const primaryEl =
          (previewMode === 'target' ? tgtRefs.current[standby] : srcRefs.current[standby]) ||
          srcRefs.current[standby] ||
          tgtRefs.current[standby]
        seekActiveDeckToLocalTime(localSec, standby, true)
        if (!targetHasVideo || (primaryEl && primaryEl.readyState >= 2 && Math.abs(primaryEl.currentTime - localSec) <= 0.04)) {
          clearPendingSwap()
          setActiveDeck(standby)
          if (isPlaying) {
            srcRefs.current[activeDeck]?.pause()
            tgtRefs.current[activeDeck]?.pause()
            playDeck(standby, clamped)
          }
        } else {
          clearPendingSwap()
          pendingSwapRef.current = { deck: standby, chunkId: target.id, localSec, autoplay: isPlaying, absSec: clamped }
          pendingSwapTimerRef.current = window.setTimeout(() => commitPendingSwap(standby), 260)
        }
        return
      }

      // Target chunk is not loaded on either deck (e.g. stepping LEFT into previous chunk or jumping far):
      // Keep current frame rock-solid on activeDeck while loading & seeking target on the hidden standby deck!
      clearPendingSwap()
      if (!targetHasVideo) {
        setDeckChunkIds((prev) => {
          const next: [string | null, string | null] = [...prev] as [string | null, string | null]
          next[standby] = target.id
          return next
        })
        setActiveDeck(standby)
        return
      }
      pendingSwapRef.current = { deck: standby, chunkId: target.id, localSec, autoplay: isPlaying, absSec: clamped }
      pendingSwapTimerRef.current = window.setTimeout(() => commitPendingSwap(standby), 450)
      setDeckChunkIds((prev) => {
        const next: [string | null, string | null] = [...prev] as [string | null, string | null]
        next[standby] = target.id
        return next
      })
    }
  }

  const handleTimelineClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!timelineRef.current) return
    const rect = timelineRef.current.getBoundingClientRect()
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
    seekTimeline(frac * totalDuration)
  }

  const handleWipeMove = (clientX: number) => {
    if (!monitorRef.current) return
    const rect = monitorRef.current.getBoundingClientRect()
    const pct = Math.max(2, Math.min(98, ((clientX - rect.left) / rect.width) * 100))
    setWipePct(pct)
  }

  const handleScanDrift = async () => {
    setScanningDrift(true)
    try {
      const res = await api.scanDriftMarkers(project.id, { sample_frames: 10 })
      await refreshMarkers()
      pushToast(
        res.open_markers > 0 ? 'info' : 'success',
        `Drift scan complete: ${res.scanned} shots checked · ${res.open_markers} open marker(s)`,
      )
    } catch (err: any) {
      pushToast('error', `Drift scan failed: ${err.message}`)
    } finally {
      setScanningDrift(false)
    }
  }

  const handleMarkerClick = (m: DriftMarker) => {
    setActiveMarkerId(m.id)
    seekTimeline(m.timecode_sec)
  }

  const handleApplyFix = async (m: DriftMarker) => {
    setApplyingFixId(m.id)
    try {
      const res = await api.applyDriftMarkerFix(m.id)
      pushToast('success', `Queued ${res.action} for Chunk #${String(m.chunk_index).padStart(4, '0')}`)
      await refreshMarkers()
    } catch (err: any) {
      pushToast('error', `Apply fix failed: ${err.message}`)
    } finally {
      setApplyingFixId(null)
    }
  }

  const handleUpdateMarkerStatus = async (m: DriftMarker, status: 'accepted' | 'resolved' | 'open') => {
    try {
      await api.updateDriftMarker(m.id, status)
      await refreshMarkers()
      if (status !== 'open' && activeMarkerId === m.id) setActiveMarkerId(null)
      pushToast('info', `Drift marker marked ${status}`)
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const allForms = useMemo(
    () =>
      (characterBible?.characters || []).flatMap((c) =>
        c.forms.map((f) => ({ id: f.id, label: `${c.name} — ${f.name}` })),
      ),
    [characterBible],
  )

  const handleRunSecondPass = async () => {
    if (!secondPassFormId) return
    setRunningSecondPass(true)
    try {
      const res = await api.triggerCharacterSecondPass(project.id, {
        form_id: secondPassFormId,
        mode: 'keyframe_and_video',
        chunk_ids: secondPassScope === 'current' && activeChunk ? [activeChunk.id] : undefined,
        use_frontier_anchors: true,
      })
      pushToast(
        'success',
        `Queued Second Pass for ${res.character_label} (${res.target_chunk_count} shot${res.target_chunk_count === 1 ? '' : 's'})`,
      )
      setSecondPassOpen(false)
    } catch (err: any) {
      pushToast('error', `Second pass failed: ${err.message}`)
    } finally {
      setRunningSecondPass(false)
    }
  }

  const handleTimelineExport = async () => {
    setExporting(true)
    try {
      const crf = resolvedPreset?.effective?.crf ?? 16
      const presetLabel = resolvedPreset?.base_preset_name || 'master_1080p'
      await api.createMerge(project.id, {
        name: `${project.name} (${presetLabel})`,
        scope: 'all_rendered',
        crf: crf > 0 ? crf : 16,
      })
      setExportMenuOpen(false)
      pushToast('success', `Queued export with preset "${presetLabel}" (CFR & audio sync preserved)`)
    } catch (err: any) {
      pushToast('error', `Export failed: ${err.message}`)
    } finally {
      setExporting(false)
    }
  }

  const stepChunk = (delta: number) => {
    if (!activeChunk || !sortedChunks.length) return
    const idx = sortedChunks.findIndex((c) => c.id === activeChunk.id)
    const next = sortedChunks[Math.max(0, Math.min(sortedChunks.length - 1, idx + delta))]
    if (next) seekTimeline(next.start_sec + 0.01)
  }

  const renderedCount = useMemo(
    () => sortedChunks.filter((c) => (c.video_takes?.length || 0) > 0).length,
    [sortedChunks],
  )

  // Render a persistent A/B deck layer (source or target) with zero DOM unmount between cuts
  const renderDeckLayers = (kind: 'source' | 'target') =>
    ([0, 1] as DeckSlot[]).map((slot) => {
      const cid = deckChunkIds[slot]
      const c = cid ? chunkById.get(cid) || null : null
      const isActive = slot === activeDeck
      const vt = getActiveVideoTake(c)
      const kf = getActiveKfTake(c)

      if (kind === 'source') {
        const srcUrl = c ? mediaUrl.nleSourceProxy(c.id) : undefined
        return (
          <video
            key={`deck-src-${slot}`}
            ref={(el) => {
              srcRefs.current[slot] = el
            }}
            src={srcUrl}
            preload="auto"
            onLoadedMetadata={(e) => handleDeckLoadedMetadata(slot, e.currentTarget)}
            onLoadedData={(e) => handleDeckFrameReady(slot, e.currentTarget)}
            onSeeked={(e) => handleDeckFrameReady(slot, e.currentTarget)}
            onTimeUpdate={() => handleDeckTimeUpdate(slot)}
            onEnded={() => handleDeckEnded(slot)}
            muted
            playsInline
            className={`absolute inset-0 w-full h-full object-contain ${
              isActive && trackVis.V1 !== false ? 'opacity-100 z-10' : 'opacity-0 z-0 pointer-events-none'
            }`}
          />
        )
      }

      // Target deck layer (G1 Primary Generated + G2+ Transparent Overlays)
      const showG1 = trackVis.G1 !== false
      return (
        <div
          key={`deck-tgt-${slot}`}
          className={`absolute inset-0 ${
            isActive ? 'opacity-100 z-10' : 'opacity-0 z-0 pointer-events-none'
          }`}
        >
          {showG1 && vt ? (
            <video
              ref={(el) => {
                tgtRefs.current[slot] = el
              }}
              src={mediaUrl.nleTakeProxy(vt.id)}
              preload="auto"
              onLoadedMetadata={(e) => handleDeckLoadedMetadata(slot, e.currentTarget)}
              onLoadedData={(e) => handleDeckFrameReady(slot, e.currentTarget)}
              onSeeked={(e) => handleDeckFrameReady(slot, e.currentTarget)}
              onTimeUpdate={() => handleDeckTimeUpdate(slot)}
              onEnded={() => handleDeckEnded(slot)}
              muted
              playsInline
              className="w-full h-full object-contain"
            />
          ) : showG1 && kf ? (
            <img
              src={mediaUrl.keyframeTake(kf.id)}
              alt="Target keyframe preview"
              className="w-full h-full object-contain"
            />
          ) : !showG1 && trackVis.V1 !== false && previewMode !== 'split' ? (
            // Base V1 source deck is already playing live underneath in target/wipe modes;
            // stay transparent so V1 shows cleanly (and G2+ overlays composite over V1) with zero ghosting!
            <div className="w-full h-full bg-transparent" />
          ) : !showG1 ? (
            <div className="w-full h-full bg-black" />
          ) : (
            <div className="w-full h-full bg-black/75 flex items-center justify-center text-xs text-slate-300">
              {c ? `Shot #${String(c.chunk_index).padStart(4, '0')} not rendered yet` : 'No shot loaded'}
            </div>
          )}
          {/* Live G2+ Transparent WebM-Alpha Overlays (stacked in track order G2 -> G3 -> G4...) */}
          {isActive &&
            activeOverlayLayers.map((ly, idx) => (
              <video
                key={ly.id}
                ref={(el) => {
                  overlayVideoRefs.current[ly.id] = el
                }}
                src={mediaUrl.nleLayerMedia(project.id, ly.file_name)}
                muted
                playsInline
                style={{ opacity: ly.opacity, zIndex: 20 + idx }}
                className="absolute inset-0 w-full h-full object-contain pointer-events-none"
              />
            ))}
        </div>
      )
    })

  return (
    <div className="flex-1 min-w-0 h-full flex flex-col bg-[#0b0d14] overflow-hidden">
      {/* Continuous unbroken master episode audio track (zero cut artifacts between chunks) */}
      <audio
        ref={masterAudioRef}
        src={mediaUrl.sourceVideo(project.id)}
        preload="auto"
        onTimeUpdate={handleMasterAudioTimeUpdate}
        onEnded={() => {
          setIsPlaying(false)
          pauseAllDecks()
        }}
      />
      {/* Top Row: Left Sidebar | NLE Preview Monitor | Right Inspector (all stop at the full-width timeline) */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        {leftPane}
        <main className="flex-1 min-w-0 flex flex-col bg-[#0b0d14] overflow-hidden select-none">
      {/* Editor Monitor Toolbar */}
      <div className="h-10 shrink-0 px-4 border-b border-[#1f2438] bg-[#10131f] flex items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-md bg-[#171b2b] border border-[#262d47] p-0.5 text-[11px]">
            {(
              [
                ['target', 'Target'],
                ['source', 'Source'],
                ['wipe', 'Split Wipe'],
                ['split', 'Side-by-Side'],
              ] as [PreviewMode, string][]
            ).map(([mode, label]) => (
              <button
                key={mode}
                onClick={() => setPreviewMode(mode)}
                className={`px-2 py-0.5 rounded transition cursor-pointer ${
                  previewMode === mode
                    ? 'bg-violet-600 text-white font-medium'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {activeChunk && (
            <span className="text-[11px] font-mono text-slate-400 px-2 py-0.5 rounded bg-[#151928] border border-[#232940]">
              {fmtTc(playheadSec)} / {fmtTc(totalDuration)}
              {` · Shot #${String(activeChunk.chunk_index).padStart(4, '0')}`}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={handleScanDrift}
            disabled={scanningDrift}
            title="Scan rendered footage for anchor drift, temporal flicker, and silhouette warping"
            className="px-2.5 py-1 rounded-md bg-[#171c2d] hover:bg-[#1f263d] border border-[#2b3352] text-[11px] text-slate-200 flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
          >
            {scanningDrift ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin text-amber-400" />
            ) : (
              <ScanEye className="w-3.5 h-3.5 text-amber-400" />
            )}
            <span>Scan Drift</span>
            {openMarkers.length > 0 && (
              <span className="px-1.5 rounded-full bg-amber-500/25 text-amber-200 font-semibold text-[10px]">
                {openMarkers.length}
              </span>
            )}
          </button>

          <div className="relative">
            <button
              onClick={() => {
                if (!secondPassFormId && activeChunk?.character_form_ids?.[0]) {
                  setSecondPassFormId(activeChunk.character_form_ids[0])
                } else if (!secondPassFormId && allForms[0]) {
                  setSecondPassFormId(allForms[0].id)
                }
                setSecondPassOpen((v) => !v)
              }}
              title="Flag a character for a targeted Second Pass"
              className="px-2.5 py-1 rounded-md bg-fuchsia-950/50 hover:bg-fuchsia-900/60 border border-fuchsia-500/35 text-[11px] text-fuchsia-200 flex items-center gap-1.5 cursor-pointer"
            >
              <Flag className="w-3.5 h-3.5 text-fuchsia-400" />
              <span>Character 2nd Pass</span>
            </button>

            {secondPassOpen && (
              <div className="absolute right-0 mt-1.5 w-72 rounded-xl bg-[#141827] border border-[#2c3454] shadow-2xl p-3 z-40 space-y-2.5">
                <div className="text-xs font-semibold text-white flex items-center justify-between">
                  <span>Flag Character for 2nd Pass</span>
                  <button
                    onClick={() => setSecondPassOpen(false)}
                    className="text-slate-400 hover:text-white text-xs cursor-pointer"
                  >
                    ✕
                  </button>
                </div>
                <select
                  value={secondPassFormId}
                  onChange={(e) => setSecondPassFormId(e.target.value)}
                  className="w-full rounded-md bg-[#0e111c] border border-[#2a3250] px-2 py-1.5 text-xs text-slate-200"
                >
                  <option value="">Select character form...</option>
                  {allForms.map((f) => (
                    <option key={f.id} value={f.id}>
                      {f.label}
                    </option>
                  ))}
                </select>
                <div className="flex gap-1.5 text-[11px]">
                  <button
                    onClick={() => setSecondPassScope('current')}
                    className={`flex-1 py-1 rounded border cursor-pointer ${
                      secondPassScope === 'current'
                        ? 'bg-violet-600/30 border-violet-400 text-violet-100'
                        : 'bg-[#0e111c] border-[#262d47] text-slate-400'
                    }`}
                  >
                    Current Shot Only
                  </button>
                  <button
                    onClick={() => setSecondPassScope('episode')}
                    className={`flex-1 py-1 rounded border cursor-pointer ${
                      secondPassScope === 'episode'
                        ? 'bg-violet-600/30 border-violet-400 text-violet-100'
                        : 'bg-[#0e111c] border-[#262d47] text-slate-400'
                    }`}
                  >
                    All Tagged Shots
                  </button>
                </div>
                <button
                  onClick={handleRunSecondPass}
                  disabled={!secondPassFormId || runningSecondPass}
                  className="w-full py-1.5 rounded-md bg-fuchsia-600 hover:bg-fuchsia-500 text-xs font-medium text-white flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                >
                  {runningSecondPass ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Sparkles className="w-3.5 h-3.5" />
                  )}
                  Run Improved Character Pass
                </button>
              </div>
            )}
          </div>

          <div className="relative">
            <button
              onClick={() => setExportMenuOpen((v) => !v)}
              disabled={exporting || renderedCount === 0}
              className="px-2.5 py-1 rounded-md bg-emerald-600/90 hover:bg-emerald-500 text-[11px] font-medium text-white flex items-center gap-1.5 cursor-pointer disabled:opacity-45"
            >
              {exporting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
              <span>Export</span>
            </button>

            {exportMenuOpen && (
              <div className="absolute right-0 mt-1.5 w-76 rounded-xl bg-[#141827] border border-[#2c3454] shadow-2xl p-3 z-40 space-y-2.5">
                <div className="text-xs font-semibold text-white flex items-center justify-between">
                  <span>Export Preset & Overrides</span>
                  <button
                    onClick={() => setExportMenuOpen(false)}
                    className="text-slate-400 hover:text-white text-xs cursor-pointer"
                  >
                    ✕
                  </button>
                </div>
                <select
                  value={selectedPresetId}
                  onChange={(e) => setSelectedPresetId(e.target.value)}
                  className="w-full rounded-md bg-[#0e111c] border border-[#2a3250] px-2 py-1.5 text-xs text-slate-200"
                >
                  {exportPresets.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name} ({p.resolution} · {p.codec})
                    </option>
                  ))}
                </select>
                {resolvedPreset && (
                  <div className="rounded-lg bg-[#0d101b] border border-[#232a42] p-2 text-[10px] text-slate-300 space-y-1 font-mono">
                    <div>
                      Effective: <span className="text-emerald-300">{resolvedPreset.effective.resolution}</span> ·{' '}
                      <span className="text-cyan-300">{resolvedPreset.effective.codec}</span> ·{' '}
                      <span>{(resolvedPreset.effective.fps_mode || 'cfr').toUpperCase()}</span>
                    </div>
                    <div className="text-slate-400">
                      Layers: {resolvedPreset.applied_layers.map((l) => `${l.scope}:${l.name}`).join(' → ')}
                    </div>
                    <div className="text-slate-500 truncate">
                      Dest: {resolvedPreset.effective.destination_dir}
                    </div>
                  </div>
                )}
                <button
                  onClick={handleTimelineExport}
                  disabled={exporting}
                  className="w-full py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-xs font-medium text-white flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                >
                  {exporting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
                  Export Master (CFR + SHA-256)
                </button>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Center Preview Monitor Area (Zero-Flicker Double-Buffered A/B Decks) */}
      <div className="flex-1 min-h-0 flex flex-col items-center justify-center p-4 relative overflow-hidden">
        {!activeChunk ? (
          <div className="text-xs text-slate-500 flex items-center gap-2">
            <Film className="w-4 h-4" /> No shots loaded in this episode yet.
          </div>
        ) : previewMode === 'split' ? (
          <div className="w-full h-full max-w-5xl grid grid-cols-2 gap-3 items-center">
            <div className="relative w-full aspect-[4/3] bg-black rounded-xl overflow-hidden border border-[#232942] shadow-2xl">
              {renderDeckLayers('source')}
              <span className="absolute top-2.5 left-2.5 z-20 px-2 py-0.5 rounded bg-black/70 text-[10px] font-semibold uppercase tracking-wider text-slate-200 border border-white/10">
                Source
              </span>
            </div>
            <div className="relative w-full aspect-[4/3] bg-black rounded-xl overflow-hidden border border-violet-500/35 shadow-2xl">
              {renderDeckLayers('target')}
              {activeVideoTake && activeChunk.video_takes.length > 1 ? (
                <select
                  value={activeVideoTake.id}
                  onChange={async (e) => {
                    const nextId = e.target.value
                    if (!nextId || nextId === activeVideoTake.id) return
                    try {
                      replaceChunk(await api.patchVideoTake(nextId, { is_active: true }))
                    } catch (err: any) {
                      pushToast('error', err.message)
                    }
                  }}
                  title="Switch active rendered clip take version"
                  className="absolute top-2.5 left-2.5 z-20 px-1.5 py-0.5 rounded bg-violet-600/90 text-[10px] font-semibold uppercase tracking-wider text-white border border-violet-300/40 cursor-pointer focus:outline-none"
                >
                  {activeChunk.video_takes.map((t) => (
                    <option key={t.id} value={t.id} className="bg-[#0e1220] text-white">
                      Target v{t.version}
                    </option>
                  ))}
                </select>
              ) : (
                <span className="absolute top-2.5 left-2.5 z-20 px-2 py-0.5 rounded bg-violet-600/85 text-[10px] font-semibold uppercase tracking-wider text-white">
                  {activeVideoTake ? `Target v${activeVideoTake.version}` : activeKfTake ? 'Keyframe Only' : 'Unrendered'}
                </span>
              )}
            </div>
          </div>
        ) : (
          <div
            ref={monitorRef}
            onMouseDown={(e) => {
              if (previewMode === 'wipe') {
                wipingRef.current = true
                handleWipeMove(e.clientX)
              }
            }}
            onMouseMove={(e) => {
              if (wipingRef.current && previewMode === 'wipe') handleWipeMove(e.clientX)
            }}
            onMouseUp={() => {
              wipingRef.current = false
            }}
            onMouseLeave={() => {
              wipingRef.current = false
            }}
            className="relative h-full max-h-[540px] aspect-[4/3] bg-black rounded-xl overflow-hidden border border-[#262e49] shadow-2xl"
          >
            {/* Base layer: Double-buffered Source decks */}
            {renderDeckLayers('source')}

            {/* Target layer (full or clipped by split wipe) */}
            {previewMode !== 'source' && (
              <div
                className="absolute inset-0 overflow-hidden z-20"
                style={
                  previewMode === 'wipe'
                    ? { clipPath: `inset(0 0 0 ${wipePct}%)` }
                    : undefined
                }
              >
                {renderDeckLayers('target')}
              </div>
            )}

            {/* Interactive Split Wipe Divider */}
            {previewMode === 'wipe' && (
              <div
                className="absolute top-0 bottom-0 w-0.5 bg-violet-400 shadow-[0_0_10px_rgba(167,139,250,0.9)] cursor-ew-resize z-30"
                style={{ left: `${wipePct}%` }}
              >
                <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-6 h-6 rounded-full bg-violet-600 border-2 border-white flex items-center justify-center shadow-lg">
                  <Columns2 className="w-3 h-3 text-white" />
                </div>
              </div>
            )}

            {/* Corner Labels */}
            <div className="absolute top-2.5 left-2.5 flex items-center gap-1.5 z-30 pointer-events-none">
              {(previewMode === 'source' || previewMode === 'wipe') && (
                <span className="px-2 py-0.5 rounded bg-black/75 text-[10px] font-semibold uppercase tracking-wider text-slate-200 border border-white/10">
                  Source
                </span>
              )}
            </div>
            <div className="absolute top-2.5 right-2.5 flex items-center gap-1.5 z-30">
              {(previewMode === 'target' || previewMode === 'wipe') &&
                (activeVideoTake && activeChunk.video_takes.length > 1 ? (
                  <select
                    value={activeVideoTake.id}
                    onMouseDown={(e) => e.stopPropagation()}
                    onChange={async (e) => {
                      const nextId = e.target.value
                      if (!nextId || nextId === activeVideoTake.id) return
                      try {
                        replaceChunk(await api.patchVideoTake(nextId, { is_active: true }))
                      } catch (err: any) {
                        pushToast('error', err.message)
                      }
                    }}
                    title="Switch active rendered clip take version"
                    className="px-1.5 py-0.5 rounded bg-violet-600/90 text-[10px] font-semibold uppercase tracking-wider text-white border border-violet-300/40 cursor-pointer focus:outline-none"
                  >
                    {activeChunk.video_takes.map((t) => (
                      <option key={t.id} value={t.id} className="bg-[#0e1220] text-white">
                        Target v{t.version}
                      </option>
                    ))}
                  </select>
                ) : (
                  <span className="px-2 py-0.5 rounded bg-violet-600/85 text-[10px] font-semibold uppercase tracking-wider text-white pointer-events-none">
                    {activeVideoTake
                      ? `Target v${activeVideoTake.version}`
                      : activeKfTake
                        ? 'Keyframe Preview'
                        : 'Unrendered'}
                  </span>
                ))}
            </div>
          </div>
        )}

        {/* Active Drift Marker Triage Banner */}
        {activeMarker && (
          <div className="w-full max-w-4xl mt-3 rounded-xl bg-[#161826] border border-amber-500/40 px-4 py-2.5 flex items-center justify-between gap-4 shadow-xl">
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-2 text-xs">
                <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
                <span className="font-semibold text-amber-200 uppercase tracking-wide text-[11px]">
                  {activeMarker.failure_pattern.replace(/_/g, ' ')}
                </span>
                <span className="text-slate-400 font-mono text-[11px]">
                  Shot #{String(activeMarker.chunk_index).padStart(4, '0')} @ {fmtTc(activeMarker.timecode_sec)}
                </span>
                <span className="px-1.5 py-0.2 rounded bg-amber-500/20 text-amber-200 font-mono text-[10px]">
                  drift {activeMarker.drift_score.toFixed(2)} · edge {activeMarker.edge_score.toFixed(2)} · flicker{' '}
                  {activeMarker.flicker_score.toFixed(2)}
                </span>
              </div>
              <p className="text-[11px] text-slate-300 mt-1 truncate">{activeMarker.diagnosis}</p>
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              <button
                onClick={() => handleApplyFix(activeMarker)}
                disabled={applyingFixId === activeMarker.id}
                className="px-2.5 py-1 rounded-md bg-violet-600 hover:bg-violet-500 text-[11px] font-medium text-white flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                {applyingFixId === activeMarker.id ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Wrench className="w-3.5 h-3.5" />
                )}
                <span>{activeMarker.recommended_fix?.label || 'Apply Recommended Fix'}</span>
              </button>
              <button
                onClick={() => handleUpdateMarkerStatus(activeMarker, 'accepted')}
                title="Accept this moment as-is"
                className="px-2 py-1 rounded-md bg-[#20263c] hover:bg-[#2a3250] text-[11px] text-slate-200 flex items-center gap-1 cursor-pointer"
              >
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                Accept
              </button>
              <button
                onClick={() => setActiveMarkerId(null)}
                className="px-1.5 py-1 text-slate-400 hover:text-white text-xs cursor-pointer"
              >
                ✕
              </button>
            </div>
          </div>
        )}
      </div>
        </main>
        {rightPane}
      </div>

      {/* Full-Width Bottom NLE Timeline (G1 Transparent Layers + V1 Virtualized + Locked A1 Waveform) */}
      <NLETimelineTrack
        project={project}
        chunks={sortedChunks}
        playheadSec={playheadSec}
        isPlaying={isPlaying}
        shuttleRate={shuttleRate}
        openMarkers={openMarkers}
        activeMarkerId={activeMarkerId}
        onSeekSec={(sec) => seekTimeline(sec)}
        onTogglePlay={togglePlay}
        onStepChunk={(delta) => stepChunk(delta)}
        onSelectChunk={(cid, track) => {
          setSelectedChunkIds([cid])
          if (track === 'V1') {
            setInspector({ kind: 'source_chunk', chunkId: cid })
          } else {
            setInspector({ kind: 'output_chunk', chunkId: cid, tab: 'clip' })
          }
        }}
        onMarkerClick={handleMarkerClick}
        onTakeSwapped={async (_chunkId, takeId) => {
          try {
            replaceChunk(await api.patchVideoTake(takeId, { is_active: true }))
          } catch (err: any) {
            pushToast('error', err.message || 'Failed to swap take')
          }
        }}
        onLayersChanged={(nextLayers, fpsVal) => {
          setG1Layers(nextLayers)
          setNleFps(fpsVal)
        }}
        onTrackVisibilityChanged={setTrackVis}
        onToast={pushToast}
        onRefreshProject={refreshActiveProjectData}
      />
    </div>
  )
}
