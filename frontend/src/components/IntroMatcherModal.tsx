import { useEffect, useMemo, useState } from 'react'
import {
  Check,
  CheckCircle2,
  ExternalLink,
  Film,
  Link2,
  Loader2,
  RefreshCw,
  Scissors,
  Search,
  Sparkles,
  Unlink,
  X,
} from 'lucide-react'
import { api, mediaUrl } from '../api/client'
import { useVideepoStore } from '../store/useVideepoStore'
import type { IntroMatchRow, IntroMatcherScanResponse, Project } from '../types/videepo'

interface EditableMatch {
  accepted: boolean
  parent_chunk_id: string
  offset_frames: number
  speed_ratio: number
  derive_mode: 'slice_video' | 'look_ref_rerender'
  audio_mode: 'keep_child' | 'use_parent'
  match_score: number
}

function parseRangeExpr(expr: string, maxIdx: number): Set<number> {
  const out = new Set<number>()
  for (const part of expr.split(',')) {
    const s = part.trim()
    if (!s) continue
    const m = s.match(/^(\d+)\s*[-–]\s*(\d+)$/)
    if (m) {
      const a = Math.max(0, Math.min(maxIdx, Number(m[1])))
      const b = Math.max(0, Math.min(maxIdx, Number(m[2])))
      const lo = Math.min(a, b)
      const hi = Math.max(a, b)
      for (let i = lo; i <= hi; i++) out.add(i)
    } else if (/^\d+$/.test(s)) {
      const v = Number(s)
      if (v >= 0 && v <= maxIdx) out.add(v)
    }
  }
  return out
}

export function IntroMatcherModal({
  open,
  onClose,
  project,
}: {
  open: boolean
  onClose: () => void
  project: Project
}) {
  const projects = useVideepoStore((s) => s.projects)
  const chunks = useVideepoStore((s) => s.chunks)
  const selectedChunkIds = useVideepoStore((s) => s.selectedChunkIds)
  const setSelectedChunkIds = useVideepoStore((s) => s.setSelectedChunkIds)
  const requestScrollToChunk = useVideepoStore((s) => s.requestScrollToChunk)
  const setInspector = useVideepoStore((s) => s.setInspector)
  const refreshActiveProjectData = useVideepoStore((s) => s.refreshActiveProjectData)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const [tab, setTab] = useState<'scan' | 'linked'>('scan')
  const [spanExpr, setSpanExpr] = useState('0-34')
  const [extraProjectIds, setExtraProjectIds] = useState<string[]>([])
  const [scanning, setScanning] = useState(false)
  const [scanResult, setScanResult] = useState<IntroMatcherScanResponse | null>(null)
  const [filterTier, setFilterTier] = useState<'all' | 'strong' | 'review' | 'unmatched'>('all')
  const [edits, setEdits] = useState<Record<string, EditableMatch>>({})
  const [savingLinks, setSavingLinks] = useState(false)
  const [syncingAll, setSyncingAll] = useState(false)
  const [busyChildId, setBusyChildId] = useState<string | null>(null)

  const siblingProjects = useMemo(() => {
    const curSeries = (project.series_name || '').trim().toLowerCase()
    return projects.filter(
      (p) => p.id !== project.id && (p.series_name || '').trim().toLowerCase() === curSeries,
    )
  }, [projects, project.id, project.series_name])

  const linkedChunks = useMemo(
    () => chunks.filter((c) => Boolean(c.source_link)),
    [chunks],
  )

  const readyCount = useMemo(
    () => linkedChunks.filter((c) => c.source_link?.ready_to_derive).length,
    [linkedChunks],
  )

  const staleCount = useMemo(
    () => linkedChunks.filter((c) => c.source_link?.is_stale).length,
    [linkedChunks],
  )

  // Initialize spanExpr & auto-check concurrent Series Pool sibling episodes when modal opens
  useEffect(() => {
    if (!open || chunks.length === 0) return
    setExtraProjectIds(siblingProjects.map((p) => p.id))
    if (selectedChunkIds.length >= 2) {
      const selSet = new Set(selectedChunkIds)
      const idxs = chunks
        .filter((c) => selSet.has(c.id))
        .map((c) => c.chunk_index)
        .sort((a, b) => a - b)
      if (idxs.length >= 2) {
        setSpanExpr(`${idxs[0]}-${idxs[idxs.length - 1]}`)
        return
      }
    }
    const introEnd = chunks.filter((c) => c.start_sec < 55.0).slice(-1)[0]?.chunk_index ?? Math.min(34, chunks.length - 1)
    setSpanExpr(`0-${introEnd}`)
  }, [open, project.id])

  if (!open) return null

  const maxIdx = Math.max(0, chunks.length - 1)
  const targetIndices = parseRangeExpr(spanExpr, maxIdx)
  const targetChunks = chunks.filter((c) => targetIndices.has(c.chunk_index))

  const handleScan = async () => {
    if (targetChunks.length === 0) {
      pushToast('error', 'Enter a valid Intro chunk range (e.g. 0-34) before scanning.')
      return
    }
    setScanning(true)
    try {
      const res = await api.scanIntroMatches(project.id, {
        chunk_ids: targetChunks.map((c) => c.id),
        extra_project_ids: extraProjectIds,
        min_score: 0.68,
        strong_threshold: 0.85,
      })
      setScanResult(res)
      const nextEdits: Record<string, EditableMatch> = {}
      for (const row of res.matches) {
        if (!row.best_match) continue
        // Pre-check ONLY Strong (>= 0.85) matches by default (leave Review unchecked for visual check)
        nextEdits[row.child_chunk_id] = {
          accepted: row.tier === 'strong',
          parent_chunk_id: row.best_match.parent_chunk_id,
          offset_frames: row.best_match.offset_frames,
          speed_ratio: row.best_match.speed_ratio,
          derive_mode: (row.existing_link?.derive_mode as any) || 'slice_video',
          audio_mode: (row.existing_link?.audio_mode as any) || 'keep_child',
          match_score: row.best_match.match_score,
        }
      }
      setEdits(nextEdits)
      pushToast(
        'success',
        `Scan finished: ${res.strong_count} strong, ${res.review_count} review, ${res.unmatched_count} intro-only`,
      )
    } catch (e: any) {
      pushToast('error', e?.message || 'Intro source scan failed')
    } finally {
      setScanning(false)
    }
  }

  const acceptedList = Object.entries(edits)
    .filter(([, v]) => v.accepted)
    .map(([child_chunk_id, v]) => ({
      child_chunk_id,
      parent_chunk_id: v.parent_chunk_id,
      offset_frames: v.offset_frames,
      speed_ratio: v.speed_ratio,
      derive_mode: v.derive_mode,
      audio_mode: v.audio_mode,
      match_score: v.match_score,
    }))

  const handleSaveLinks = async () => {
    if (acceptedList.length === 0) return
    setSavingLinks(true)
    try {
      const res = await api.batchUpsertSourceLinks(project.id, acceptedList)
      await refreshActiveProjectData()
      pushToast('success', `Saved ${res.saved_count} intro-to-parent source links`)
      setTab('linked')
    } catch (e: any) {
      pushToast('error', e?.message || 'Failed to save source links')
    } finally {
      setSavingLinks(false)
    }
  }

  const handleSyncAll = async () => {
    setSyncingAll(true)
    try {
      const res = await api.syncAllSourceLinks(project.id, true)
      await refreshActiveProjectData()
      if (res.synced_count > 0) {
        pushToast(
          'success',
          `Synced ${res.synced_count} intro slice(s) from rendered parents (${res.skipped_waiting_parent} still waiting on parent render)`,
        )
      } else {
        pushToast(
          'info',
          `No new slices ready yet (${res.skipped_waiting_parent} waiting on parent render, ${res.skipped_already_synced} already synced)`,
        )
      }
    } catch (e: any) {
      pushToast('error', e?.message || 'Sync failed')
    } finally {
      setSyncingAll(false)
    }
  }

  const handleDeriveSingle = async (childId: string) => {
    setBusyChildId(childId)
    try {
      await api.deriveChunkFromSourceLink(childId)
      await refreshActiveProjectData()
      pushToast('success', 'Derived intro clip from Parent render')
    } catch (e: any) {
      pushToast('error', e?.message || 'Derivation failed')
    } finally {
      setBusyChildId(null)
    }
  }

  const handleUnlink = async (childId: string) => {
    setBusyChildId(childId)
    try {
      await api.deleteChunkSourceLink(childId)
      await refreshActiveProjectData()
      pushToast('info', 'Unlinked chunk')
    } catch (e: any) {
      pushToast('error', e?.message || 'Unlink failed')
    } finally {
      setBusyChildId(null)
    }
  }

  const handleSelectUnrenderedParents = () => {
    const parentIds = Array.from(
      new Set(
        linkedChunks
          .filter(
            (c) =>
              c.source_link &&
              c.source_link.parent_project_id === project.id &&
              !c.source_link.parent_has_render,
          )
          .map((c) => c.source_link!.parent_chunk_id),
      ),
    )
    if (parentIds.length === 0) {
      pushToast('info', 'All linked local Parent chunks already have active renders!')
      return
    }
    setSelectedChunkIds(parentIds)
    const firstParent = chunks.find((c) => c.id === parentIds[0])
    if (firstParent) requestScrollToChunk(firstParent.chunk_index)
    pushToast('success', `Selected ${parentIds.length} unrendered Parent chunk(s) in timeline`)
    onClose()
  }

  const visibleRows: IntroMatchRow[] = scanResult
    ? scanResult.matches.filter((r) => filterTier === 'all' || r.tier === filterTier)
    : []

  return (
    <div
      className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-5xl max-h-[88vh] rounded-xl bg-[#111524] border border-[#2a3352] shadow-2xl flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="px-4 py-3 border-b border-[#232b45] bg-[#0e121f] flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-cyan-500/15 border border-cyan-400/35 flex items-center justify-center text-cyan-300">
              <Scissors className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-white">Intro Source Matcher & Parent Slicing</h2>
              <p className="text-[11px] text-slate-400">
                Match intro clips to longer episode scenes, render the longer parent once, and slice the intro clip directly for 1:1 consistency.
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-white/10 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Tabs */}
        <div className="px-4 pt-2.5 border-b border-[#232b45] flex items-center justify-between gap-2 bg-[#101423]">
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setTab('scan')}
              className={`px-3 py-1.5 text-xs font-medium rounded-t-md border-b-2 cursor-pointer flex items-center gap-1.5 ${
                tab === 'scan'
                  ? 'border-cyan-400 text-cyan-200 bg-cyan-500/10'
                  : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
            >
              <Search className="w-3.5 h-3.5" />
              Scan & Match
            </button>
            <button
              type="button"
              onClick={() => setTab('linked')}
              className={`px-3 py-1.5 text-xs font-medium rounded-t-md border-b-2 cursor-pointer flex items-center gap-1.5 ${
                tab === 'linked'
                  ? 'border-emerald-400 text-emerald-200 bg-emerald-500/10'
                  : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
            >
              <Link2 className="w-3.5 h-3.5" />
              Linked & Sync ({linkedChunks.length})
              {readyCount > 0 && (
                <span className="px-1.5 py-0.2 rounded-full bg-emerald-500/25 text-emerald-200 text-[10px] font-mono">
                  {readyCount} ready
                </span>
              )}
              {staleCount > 0 && (
                <span className="px-1.5 py-0.2 rounded-full bg-amber-500/25 text-amber-200 text-[10px] font-mono">
                  {staleCount} stale
                </span>
              )}
            </button>
          </div>
        </div>

        {/* Body */}
        {tab === 'scan' ? (
          <div className="flex-1 min-h-0 flex flex-col">
            {/* Scan Controls Bar */}
            <div className="p-3.5 border-b border-[#232b45] bg-[#13182a] space-y-2.5">
              <div className="flex flex-wrap items-end gap-3">
                <div>
                  <label className="block text-[10px] text-slate-400 mb-1">
                    Intro Chunk Range (e.g. <span className="font-mono text-slate-300">0-34</span>)
                  </label>
                  <input
                    value={spanExpr}
                    onChange={(e) => setSpanExpr(e.target.value)}
                    className="w-44 px-2.5 py-1.5 rounded bg-[#0b0e18] border border-[#2a3352] text-xs font-mono text-cyan-200 focus:outline-none focus:border-cyan-400"
                  />
                </div>
                <div className="text-[11px] text-slate-400 pb-1.5">
                  <strong className="text-slate-200 font-mono">{targetChunks.length}</strong> intro chunks selected
                </div>
                <button
                  type="button"
                  onClick={handleScan}
                  disabled={scanning || targetChunks.length === 0}
                  className="ml-auto px-3.5 py-1.5 rounded-md bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                >
                  {scanning ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Search className="w-3.5 h-3.5" />}
                  {scanning ? 'Scanning Episode Frames (0 VRAM)…' : 'Scan for Episode Matches'}
                </button>
              </div>

              {/* Cross-episode series selector (Choice A) */}
              <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
                <span className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">
                  Also search series "{project.series_name || 'Default Series'}":
                </span>
                {siblingProjects.length === 0 ? (
                  <span className="text-[10px] text-slate-500 italic">
                    No other episodes imported yet (when Episode 2 is added, it will appear here for ad-hoc intro revamps).
                  </span>
                ) : (
                  siblingProjects.map((sp) => {
                    const checked = extraProjectIds.includes(sp.id)
                    return (
                      <label
                        key={sp.id}
                        className={`px-2 py-0.5 rounded border text-[11px] flex items-center gap-1.5 cursor-pointer ${
                          checked
                            ? 'bg-cyan-500/20 border-cyan-400/50 text-cyan-200'
                            : 'bg-[#0d1120] border-[#252e4a] text-slate-300'
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={(e) => {
                            setExtraProjectIds((prev) =>
                              e.target.checked ? [...prev, sp.id] : prev.filter((id) => id !== sp.id),
                            )
                          }}
                          className="accent-cyan-400"
                        />
                        {sp.name}
                      </label>
                    )
                  })
                )}
              </div>
            </div>

            {/* Filter Summary Strip */}
            {scanResult && (
              <div className="px-4 py-2 border-b border-[#232b45] bg-[#0e1220] flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <div className="flex items-center gap-1.5">
                  {(
                    [
                      ['all', `All (${scanResult.intro_count})`],
                      ['strong', `Strong ≥85% (${scanResult.strong_count})`],
                      ['review', `Review 68–84% (${scanResult.review_count})`],
                      ['unmatched', `Intro-Only (${scanResult.unmatched_count})`],
                    ] as const
                  ).map(([k, lbl]) => (
                    <button
                      key={k}
                      type="button"
                      onClick={() => setFilterTier(k)}
                      className={`px-2 py-0.5 rounded text-[11px] border cursor-pointer ${
                        filterTier === k
                          ? 'bg-cyan-500/20 border-cyan-400/50 text-cyan-200 font-medium'
                          : 'bg-[#161c30] border-[#252e4a] text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-slate-400">
                    <strong className="text-emerald-300">{acceptedList.length}</strong> accepted to link
                  </span>
                  <button
                    type="button"
                    disabled={acceptedList.length === 0 || savingLinks}
                    onClick={handleSaveLinks}
                    className="px-3 py-1 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
                  >
                    {savingLinks ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />}
                    Save {acceptedList.length} Link{acceptedList.length === 1 ? '' : 's'}
                  </button>
                </div>
              </div>
            )}

            {/* Match Results List */}
            <div className="flex-1 overflow-y-auto p-3.5 space-y-2.5">
              {!scanResult ? (
                <div className="py-16 text-center text-xs text-slate-400 space-y-2">
                  <Scissors className="w-8 h-8 mx-auto text-cyan-400/50" />
                  <p>
                    Click <strong className="text-cyan-200">Scan for Episode Matches</strong> to find where your Intro clips pull from in the episode.
                  </p>
                  <p className="text-[11px] text-slate-500">
                    Uses cached LAB + Sobel-edge signatures on CPU (0 VRAM) and checks 1.0×, 1.25×, 1.5×, and 2.0× montage speeds.
                  </p>
                </div>
              ) : (
                visibleRows.map((row) => {
                  const bm = row.best_match
                  const ed = edits[row.child_chunk_id]
                  const pct = bm ? Math.round(bm.match_score * 100) : 0
                  return (
                    <div
                      key={row.child_chunk_id}
                      className={`p-2.5 rounded-lg border flex flex-col md:flex-row gap-3 items-start ${
                        ed?.accepted
                          ? 'bg-[#121e2b] border-emerald-500/45'
                          : row.tier === 'unmatched'
                            ? 'bg-[#131726]/70 border-[#232b45]'
                            : 'bg-[#151a2c] border-[#293354]'
                      }`}
                    >
                      {/* Checkbox + Left Info */}
                      <div className="flex items-start gap-2.5 min-w-[205px]">
                        {bm && ed ? (
                          <input
                            type="checkbox"
                            checked={ed.accepted}
                            onChange={(e) =>
                              setEdits((prev) => ({
                                ...prev,
                                [row.child_chunk_id]: { ...prev[row.child_chunk_id], accepted: e.target.checked },
                              }))
                            }
                            className="mt-1 accent-emerald-400 cursor-pointer"
                          />
                        ) : (
                          <span className="w-3.5 mt-1" />
                        )}
                        <div className="space-y-1">
                          <div className="flex items-center gap-1.5">
                            <span className="font-mono text-xs font-semibold text-white">
                              Intro #{String(row.child_chunk_index).padStart(4, '0')}
                            </span>
                            <span className="text-[10px] font-mono text-slate-400">
                              {row.child_frame_count}f · {row.child_duration_sec.toFixed(1)}s
                            </span>
                          </div>
                          <div>
                            {row.tier === 'strong' ? (
                              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">
                                Strong · {pct}%
                              </span>
                            ) : row.tier === 'review' ? (
                              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-200 border border-amber-500/40">
                                Review · {pct}%
                              </span>
                            ) : (
                              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-700/40 text-slate-400">
                                Intro-Only {bm ? `(${pct}%)` : ''}
                              </span>
                            )}
                          </div>
                          {bm && (
                            <div className="text-[11px] text-cyan-200 font-mono pt-0.5">
                              ⇢ #{String(bm.parent_chunk_index).padStart(4, '0')} ({bm.parent_frame_count}f)
                              {bm.parent_project_id !== project.id && (
                                <span className="block text-[10px] text-violet-300 font-sans truncate max-w-[180px]">
                                  {bm.parent_project_name}
                                </span>
                              )}
                            </div>
                          )}
                        </div>
                      </div>

                      {/* Side-by-side 2x2 verification strip */}
                      {bm?.preview_path ? (
                        <img
                          src={mediaUrl.introMatchPreview(project.id, bm.preview_path)}
                          alt={`Intro #${row.child_chunk_index} vs Parent #${bm.parent_chunk_index}`}
                          className="w-[270px] h-auto rounded border border-[#2a3455] shrink-0 bg-black"
                        />
                      ) : (
                        <div className="w-[270px] h-[96px] rounded border border-dashed border-[#27304d] flex items-center justify-center text-[10px] text-slate-500 shrink-0">
                          No matching episode scene found
                        </div>
                      )}

                      {/* Controls (Offset / Speed / Derive Mode / Audio Mode) */}
                      {bm && ed && (
                        <div className="flex-1 grid grid-cols-2 gap-2 text-[11px] w-full">
                          <div>
                            <label className="block text-[10px] text-slate-400 mb-0.5">Parent Start Frame</label>
                            <input
                              type="number"
                              min={0}
                              max={Math.max(0, bm.parent_frame_count - 1)}
                              value={ed.offset_frames}
                              onChange={(e) =>
                                setEdits((prev) => ({
                                  ...prev,
                                  [row.child_chunk_id]: {
                                    ...prev[row.child_chunk_id],
                                    offset_frames: Math.max(0, Number(e.target.value)),
                                  },
                                }))
                              }
                              className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a3352] font-mono text-xs text-white"
                            />
                          </div>
                          <div>
                            <label className="block text-[10px] text-slate-400 mb-0.5">Speed Ratio</label>
                            <select
                              value={ed.speed_ratio}
                              onChange={(e) =>
                                setEdits((prev) => ({
                                  ...prev,
                                  [row.child_chunk_id]: {
                                    ...prev[row.child_chunk_id],
                                    speed_ratio: Number(e.target.value),
                                  },
                                }))
                              }
                              className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a3352] text-xs text-white"
                            >
                              <option value={1.0}>1.0× (Exact)</option>
                              <option value={1.25}>1.25×</option>
                              <option value={1.5}>1.5×</option>
                              <option value={2.0}>2.0× (Fast Montage)</option>
                            </select>
                          </div>
                          <div>
                            <label className="block text-[10px] text-slate-400 mb-0.5">Derivation Mode</label>
                            <select
                              value={ed.derive_mode}
                              onChange={(e) =>
                                setEdits((prev) => ({
                                  ...prev,
                                  [row.child_chunk_id]: {
                                    ...prev[row.child_chunk_id],
                                    derive_mode: e.target.value as 'slice_video' | 'look_ref_rerender',
                                  },
                                }))
                              }
                              className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a3352] text-[11px] text-white"
                            >
                              <option value="slice_video">Slice Video (Direct FFmpeg)</option>
                              <option value="look_ref_rerender">Look-Ref Keyframe (Re-render)</option>
                            </select>
                          </div>
                          <div>
                            <label className="block text-[10px] text-slate-400 mb-0.5">Audio Track</label>
                            <select
                              value={ed.audio_mode}
                              onChange={(e) =>
                                setEdits((prev) => ({
                                  ...prev,
                                  [row.child_chunk_id]: {
                                    ...prev[row.child_chunk_id],
                                    audio_mode: e.target.value as 'keep_child' | 'use_parent',
                                  },
                                }))
                              }
                              className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a3352] text-[11px] text-white"
                            >
                              <option value="keep_child">Keep Intro Audio (1:1)</option>
                              <option value="use_parent">Use Parent Audio</option>
                            </select>
                          </div>
                        </div>
                      )}
                    </div>
                  )
                })
              )}
            </div>
          </div>
        ) : (
          /* Linked & Sync Tab */
          <div className="flex-1 min-h-0 flex flex-col">
            <div className="px-4 py-2.5 border-b border-[#232b45] bg-[#13182a] flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs text-slate-300">
                <strong className="text-white">{linkedChunks.length}</strong> linked intro chunks ·{' '}
                <span className="text-emerald-300">{readyCount} ready to derive</span> ·{' '}
                <span className="text-amber-300">{staleCount} parent updated</span>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleSelectUnrenderedParents}
                  disabled={linkedChunks.length === 0}
                  className="px-2.5 py-1 rounded bg-violet-600/25 hover:bg-violet-600/40 border border-violet-400/45 text-violet-200 text-xs font-medium flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
                >
                  <Film className="w-3.5 h-3.5" />
                  Select Unrendered Parents in Timeline
                </button>
                <button
                  type="button"
                  onClick={handleSyncAll}
                  disabled={syncingAll || linkedChunks.length === 0}
                  className="px-3 py-1 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
                >
                  {syncingAll ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
                  Sync All Ready ({readyCount})
                </button>
              </div>
            </div>

            <div className="flex-1 overflow-y-auto p-3.5 space-y-2">
              {linkedChunks.length === 0 ? (
                <div className="py-16 text-center text-xs text-slate-400">
                  No chunks are linked yet. Use the <strong className="text-cyan-200">Scan & Match</strong> tab to link intro clips to episode parents.
                </div>
              ) : (
                linkedChunks.map((c) => {
                  const link = c.source_link!
                  const busy = busyChildId === c.id
                  return (
                    <div
                      key={c.id}
                      className="p-2.5 rounded-lg bg-[#151a2c] border border-[#273151] flex flex-wrap items-center justify-between gap-3 text-xs"
                    >
                      <div className="flex items-center gap-3">
                        <span className="font-mono font-semibold text-white">
                          Intro #{String(c.chunk_index).padStart(4, '0')}
                        </span>
                        <span className="text-slate-500">⇢</span>
                        <button
                          type="button"
                          onClick={() => {
                            if (link.parent_project_id === project.id) {
                              requestScrollToChunk(link.parent_chunk_index)
                              setInspector({ kind: 'output_chunk', chunkId: link.parent_chunk_id, tab: 'clip' })
                              onClose()
                            }
                          }}
                          className="font-mono text-cyan-300 hover:text-cyan-200 flex items-center gap-1 cursor-pointer"
                          title="Jump to Parent chunk in timeline"
                        >
                          Parent #{String(link.parent_chunk_index).padStart(4, '0')} @ f{link.offset_frames} ({link.speed_ratio}×)
                          {link.parent_project_id === project.id && <ExternalLink className="w-3 h-3" />}
                        </button>
                        {link.parent_project_id !== project.id && (
                          <span className="text-[10px] px-1.5 py-0.5 rounded bg-violet-500/20 text-violet-200 border border-violet-400/35">
                            {link.parent_project_name}
                          </span>
                        )}
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#0d1120] border border-[#26304e] text-slate-300">
                          {link.derive_mode === 'slice_video' ? 'Slice Video' : 'Look-Ref KF'}
                        </span>
                      </div>

                      <div className="flex items-center gap-2">
                        {link.is_synced ? (
                          <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 flex items-center gap-1">
                            <CheckCircle2 className="w-3 h-3" />
                            Synced
                          </span>
                        ) : link.is_stale ? (
                          <span className="text-[10px] px-2 py-0.5 rounded bg-amber-500/20 text-amber-200 border border-amber-500/45">
                            Parent Updated
                          </span>
                        ) : link.ready_to_derive ? (
                          <span className="text-[10px] px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-200 border border-cyan-500/45">
                            Parent Ready
                          </span>
                        ) : (
                          <span className="text-[10px] px-2 py-0.5 rounded bg-slate-700/40 text-slate-400">
                            Waiting on Parent Render
                          </span>
                        )}

                        <button
                          type="button"
                          disabled={busy || (!link.parent_has_render && !(link.derive_mode === 'look_ref_rerender' && link.parent_has_keyframe))}
                          onClick={() => handleDeriveSingle(c.id)}
                          className="px-2 py-1 rounded bg-cyan-600/25 hover:bg-cyan-600/40 border border-cyan-400/45 text-cyan-200 text-[11px] font-medium flex items-center gap-1 cursor-pointer disabled:opacity-40"
                        >
                          {busy ? (
                            <Loader2 className="w-3 h-3 animate-spin" />
                          ) : link.derive_mode === 'slice_video' ? (
                            <Scissors className="w-3 h-3" />
                          ) : (
                            <Sparkles className="w-3 h-3" />
                          )}
                          {link.derive_mode === 'slice_video' ? 'Slice Now' : 'Pull Look KF'}
                        </button>
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => handleUnlink(c.id)}
                          title="Unlink from Parent"
                          className="p-1 rounded bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/35 text-rose-300 cursor-pointer disabled:opacity-40"
                        >
                          <Unlink className="w-3 h-3" />
                        </button>
                      </div>
                    </div>
                  )
                })
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
