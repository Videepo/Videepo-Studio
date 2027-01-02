import { useEffect, useMemo, useState } from 'react'
import {
  ArrowRightLeft,
  Check,
  CheckCircle2,
  Crosshair,
  ExternalLink,
  EyeOff,
  GitMerge,
  Layers,
  Plus,
  RefreshCw,
  ScanEye,
  ScanFace,
  Scissors,
  Sparkles,
  Square,
  Star,
  Trash2,
  UserPlus,
  X,
  XCircle,
} from 'lucide-react'
import { api, mediaUrl } from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'
import {
  getNextAlternateLookName,
  type CharacterFormType,
  type CharacterSighting,
  type EntityCategory,
  type MultiCharacterFrame,
  type SightingCluster,
  type SightingSibling,
} from '../../types/videepo'
import { getBBoxColor, SightingBBoxStage } from './SightingBBoxStage'

type FrameDecision = 'assign' | 'inbox' | 'discard'
type TriageTab = 'clusters' | 'frames' | 'recommendations'

const FORM_CATEGORY_GROUPS: { id: EntityCategory; label: string }[] = [
  { id: 'character', label: 'Characters' },
  { id: 'ship', label: 'Ships' },
  { id: 'base', label: 'Bases & Sets' },
  { id: 'prop', label: 'Props & Gear' },
]

interface FormOption {
  id: string
  characterId: string
  entityCategory: EntityCategory
  label: string
  thumbId: string | null
}

function GroupedFormOptions({ forms }: { forms: FormOption[] }) {
  return (
    <>
      {FORM_CATEGORY_GROUPS.map((g) => {
        const items = forms.filter((f) => f.entityCategory === g.id)
        if (items.length === 0) return null
        return (
          <optgroup key={g.id} label={g.label}>
            {items.map((f) => (
              <option key={f.id} value={f.id}>
                {f.label}
              </option>
            ))}
          </optgroup>
        )
      })}
    </>
  )
}

export function CharacterTriageModal() {
  const open = useVideepoStore((s) => s.showTriageModal)
  const setOpen = useVideepoStore((s) => s.setShowTriageModal)
  const activeProjectId = useVideepoStore((s) => s.activeProjectId)
  const sightings = useVideepoStore((s) => s.sightings)
  const characterBible = useVideepoStore((s) => s.characterBible)
  const jobs = useVideepoStore((s) => s.jobs)
  const refreshSightings = useVideepoStore((s) => s.refreshSightings)
  const refreshActiveProjectData = useVideepoStore((s) => s.refreshActiveProjectData)
  const requestScrollToChunk = useVideepoStore((s) => s.requestScrollToChunk)
  const setInspector = useVideepoStore((s) => s.setInspector)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const [tab, setTab] = useState<TriageTab>('clusters')
  const [addToSourceBank, setAddToSourceBank] = useState(true)
  const [backPropagate, setBackPropagate] = useState(true)
  const [cropBust, setCropBust] = useState<number>(() => Date.now())
  const [focusedChunkId, setFocusedChunkId] = useState<string | null>(null)
  const [splitGroups, setSplitGroups] = useState<SightingCluster[]>([])
  const [locatingBusy, setLocatingBusy] = useState(false)
  const [reindexingBusy, setReindexingBusy] = useState(false)

  const activeLocateJob = useMemo(
    () =>
      jobs.find(
        (j) =>
          j.project_id === activeProjectId &&
          j.job_type === 'locate_boxes' &&
          (j.status === 'running' || j.status === 'queued'),
      ) || null,
    [jobs, activeProjectId],
  )

  useEffect(() => {
    if (open && activeProjectId) {
      refreshSightings()
    }
  }, [open, activeProjectId, refreshSightings])

  // Bump image cache-buster whenever sightings update (e.g. after Locate Boxes or bbox edits)
  useEffect(() => {
    if (sightings) {
      setCropBust(Date.now())
    }
  }, [sightings])

  if (!open || !activeProjectId) return null

  const unknownClusters = sightings?.unknown_clusters || []
  const reviewRecs = sightings?.review_recommendations || []
  const multiCharFrames = sightings?.multi_character_frames || []
  const frameSiblings = sightings?.frame_siblings || {}
  const unboxedCount = sightings?.counts.unboxed_count || 0
  const characters = characterBible?.characters || []

  const allForms: FormOption[] = characters.flatMap((c) =>
    c.forms.map((f) => ({
      id: f.id,
      characterId: c.id,
      entityCategory: c.entity_category || 'character',
      label:
        (c.entity_category || 'character') !== 'character' && c.forms.length === 1
          ? c.name
          : `${c.name} — ${f.name}`,
      thumbId: (f.primary_source_media || f.primary_target_media)?.id || null,
    })),
  )

  // Merge any user-split local clusters alongside server clusters (filtering out resolved sightings)
  const activeSightingMap = new Map<string, CharacterSighting>()
  for (const cl of unknownClusters) {
    for (const s of cl.sightings) activeSightingMap.set(s.id, s)
  }
  const splitOutIds = new Set<string>()
  const liveSplitGroups: SightingCluster[] = []
  for (const sg of splitGroups) {
    const remaining = sg.sightings
      .map((s) => activeSightingMap.get(s.id))
      .filter((x): x is CharacterSighting => Boolean(x))
    if (remaining.length > 0) {
      for (const s of remaining) splitOutIds.add(s.id)
      liveSplitGroups.push({
        ...sg,
        count: remaining.length,
        sightings: remaining,
      })
    }
  }
  const displayClusters: SightingCluster[] = [
    ...liveSplitGroups,
    ...unknownClusters
      .map((cl) => {
        const kept = cl.sightings.filter((s) => !splitOutIds.has(s.id))
        return { ...cl, count: kept.length, sightings: kept }
      })
      .filter((cl) => cl.count > 0),
  ]

  // Build frames list for Multi-Character Frames tab — also include a focused single-detection frame if user clicked "Split / Multi-Char"
  const displayFrames: MultiCharacterFrame[] = [...multiCharFrames]
  if (focusedChunkId && !displayFrames.some((f) => f.chunk_id === focusedChunkId)) {
    const allUnreviewed: CharacterSighting[] = [
      ...reviewRecs,
      ...unknownClusters.flatMap((cl) => cl.sightings),
    ].filter((s) => s.chunk_id === focusedChunkId)
    if (allUnreviewed.length > 0) {
      displayFrames.unshift({
        chunk_id: focusedChunkId,
        chunk_index: allUnreviewed[0].chunk_index,
        unreviewed_count: allUnreviewed.length,
        total_frame_sightings: (frameSiblings[focusedChunkId] || allUnreviewed).length,
        sightings: allUnreviewed,
      })
    }
  }

  const refreshAll = async (toastMsg?: string) => {
    await Promise.all([refreshSightings(), refreshActiveProjectData()])
    setCropBust(Date.now())
    if (toastMsg) pushToast('success', toastMsg)
  }

  const handleJumpChunk = (chunkIndex: number, chunkId: string) => {
    requestScrollToChunk(chunkIndex)
    setInspector({ kind: 'source_chunk', chunkId })
    setOpen(false)
  }

  const handleOpenFrameEditor = (chunkId: string) => {
    setFocusedChunkId(chunkId)
    setTab('frames')
  }

  const handleSplitOut = (sourceCluster: SightingCluster, sightingIdsToSplit: string[]) => {
    const picked = sourceCluster.sightings.filter((s) => sightingIdsToSplit.includes(s.id))
    if (picked.length === 0) return
    const newGroup: SightingCluster = {
      cluster_id: `split_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      representative_label: picked[0].label || 'Split Group',
      count: picked.length,
      sightings: picked,
    }
    setSplitGroups((prev) => [newGroup, ...prev])
    pushToast('info', `Split ${picked.length} sighting(s) into a separate group at the top.`)
  }

  const handleLocateBoxes = async () => {
    setLocatingBusy(true)
    try {
      const res = await api.locateSightingBoxes(activeProjectId, { only_missing: true })
      if (!res.job) {
        pushToast('info', 'All unreviewed sightings already have bounding boxes!')
      } else {
        pushToast(
          'info',
          `Locating boxes for ${res.target_count} sighting(s) across ${res.unique_frames} unique frame(s)...`,
        )
      }
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setLocatingBusy(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-3">
      <div className="w-full max-w-6xl h-[91vh] rounded-2xl bg-[#101422] border border-[#2a3352] shadow-2xl flex flex-col overflow-hidden">
        {/* Header */}
        <div className="px-5 py-3 border-b border-[#242c47] bg-[#0d101b] flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-amber-500/15 border border-amber-500/35 flex items-center justify-center text-amber-300">
              <ScanFace className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-white">Character Recognition Triage Inbox</h2>
              <p className="text-[11px] text-slate-400">
                Inspect exact spatial boxes, separate multi-character frames, explicitly choose kept crops vs. hallucinations, and reassign mistakes in 1 click.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {activeLocateJob ? (
              <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-indigo-950/60 border border-indigo-400/45 text-[11px] text-indigo-100">
                <ScanEye className="w-3.5 h-3.5 text-indigo-300 animate-pulse" />
                <span className="max-w-[230px] truncate">{activeLocateJob.stage_label}</span>
                {activeLocateJob.progress_total > 0 && (
                  <span className="font-mono text-indigo-300">
                    {activeLocateJob.progress_current}/{activeLocateJob.progress_total}
                  </span>
                )}
                <button
                  onClick={() => api.stopJob(activeLocateJob.id)}
                  className="px-1.5 py-0.5 rounded bg-rose-500/25 hover:bg-rose-500/45 text-rose-200 border border-rose-400/40 flex items-center gap-1 cursor-pointer"
                >
                  <Square className="w-2.5 h-2.5 fill-current" />
                  Stop
                </button>
              </div>
            ) : (
              unboxedCount > 0 && (
                <button
                  disabled={locatingBusy}
                  onClick={handleLocateBoxes}
                  title="Run a fast local Qwen3-VL grounding pass to draw 2D bounding boxes & tight crops on existing unboxed sightings"
                  className="px-3 py-1.5 rounded-lg bg-indigo-600/25 hover:bg-indigo-600/45 text-indigo-100 border border-indigo-400/45 text-xs font-medium flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                >
                  <ScanEye className="w-3.5 h-3.5 text-indigo-300" />
                  Locate Boxes (Vision)
                  <span className="px-1.5 py-0.2 rounded-full bg-indigo-500/35 text-[10px] font-mono">
                    {unboxedCount} unboxed
                  </span>
                </button>
              )
            )}

            <button
              disabled={reindexingBusy}
              onClick={async () => {
                setReindexingBusy(true)
                try {
                  const res = await api.reindexCharacterEmbeddings(activeProjectId, false)
                  await refreshSightings()
                  pushToast(
                    'success',
                    `DINOv2 index refreshed (${res.media_reindexed} vault, ${res.sightings_reindexed} sightings · ${res.embedding_model})`,
                  )
                } catch (err: any) {
                  pushToast('error', `Re-index failed: ${err.message}`)
                } finally {
                  setReindexingBusy(false)
                }
              }}
              title="Upgrade legacy character vault & sighting embeddings to DINOv2-Small ONNX (CPU, 0 VRAM) and re-cluster with HDBSCAN"
              className="px-2.5 py-1.5 rounded-lg bg-emerald-600/20 hover:bg-emerald-600/35 text-emerald-200 border border-emerald-500/40 text-xs font-medium flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              <Sparkles className={`w-3.5 h-3.5 ${reindexingBusy ? 'animate-spin' : ''}`} />
              {reindexingBusy ? 'Indexing...' : 'Re-index DINOv2'}
            </button>

            <button
              onClick={() => refreshSightings()}
              title="Refresh sightings"
              className="p-1.5 rounded-lg bg-[#191f33] hover:bg-[#232b45] text-slate-300 border border-[#2c3657] cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => setOpen(false)}
              className="p-1.5 rounded-lg bg-[#191f33] hover:bg-[#232b45] text-slate-300 cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Tabs + Global Toggles */}
        <div className="px-5 py-2.5 border-b border-[#20273f] bg-[#131828] flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-1.5">
            <button
              onClick={() => setTab('clusters')}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 cursor-pointer border ${
                tab === 'clusters'
                  ? 'bg-amber-500/20 text-amber-100 border-amber-500/45'
                  : 'bg-[#171c2e] text-slate-400 border-[#26304e] hover:text-white'
              }`}
            >
              <UserPlus className="w-3.5 h-3.5" />
              By Character ({displayClusters.length} groups · {sightings?.counts.unknowns || 0})
            </button>

            <button
              onClick={() => setTab('frames')}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 cursor-pointer border ${
                tab === 'frames'
                  ? 'bg-fuchsia-500/20 text-fuchsia-100 border-fuchsia-500/45'
                  : 'bg-[#171c2e] text-slate-400 border-[#26304e] hover:text-white'
              }`}
            >
              <Layers className="w-3.5 h-3.5" />
              Multi-Character Frames ({displayFrames.length})
            </button>

            <button
              onClick={() => setTab('recommendations')}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 cursor-pointer border ${
                tab === 'recommendations'
                  ? 'bg-cyan-500/20 text-cyan-100 border-cyan-500/45'
                  : 'bg-[#171c2e] text-slate-400 border-[#26304e] hover:text-white'
              }`}
            >
              <CheckCircle2 className="w-3.5 h-3.5" />
              Verify Recommendations ({reviewRecs.length})
            </button>
          </div>

          <div className="flex items-center gap-4 text-[11px] text-slate-300">
            <label className="flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={addToSourceBank}
                onChange={(e) => setAddToSourceBank(e.target.checked)}
                className="accent-cyan-500"
              />
              Save ★ crops to Source Ref Bank
            </label>
            <label className="flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={backPropagate}
                onChange={(e) => setBackPropagate(e.target.checked)}
                className="accent-violet-500"
              />
              Back-propagate to chunks & prompts
            </label>
          </div>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {tab === 'clusters' && (
            displayClusters.length === 0 ? (
              <div className="py-16 text-center space-y-2">
                <Sparkles className="w-8 h-8 text-emerald-400 mx-auto opacity-80" />
                <div className="text-sm font-medium text-slate-200">No unknown character sightings to triage!</div>
                <p className="text-xs text-slate-400 max-w-md mx-auto">
                  When Swimlane 2 analysis spots characters not yet in your Characters Bible, they are spatially boxed, cropped, and clustered here.
                </p>
              </div>
            ) : (
              displayClusters.map((cluster) => (
                <UnknownClusterCard
                  key={cluster.cluster_id}
                  projectId={activeProjectId}
                  cluster={cluster}
                  frameSiblings={frameSiblings}
                  characters={characters}
                  allForms={allForms}
                  cropBust={cropBust}
                  addToSourceBank={addToSourceBank}
                  backPropagate={backPropagate}
                  onJumpChunk={handleJumpChunk}
                  onOpenFrameEditor={handleOpenFrameEditor}
                  onSplitOut={(ids) => handleSplitOut(cluster, ids)}
                  onResolved={refreshAll}
                  onError={(msg) => pushToast('error', msg)}
                />
              ))
            )
          )}

          {tab === 'frames' && (
            displayFrames.length === 0 ? (
              <div className="py-16 text-center space-y-2">
                <Layers className="w-8 h-8 text-fuchsia-400 mx-auto opacity-80" />
                <div className="text-sm font-medium text-slate-200">No multi-character frames pending!</div>
                <p className="text-xs text-slate-400 max-w-md mx-auto">
                  Frames with 2 or more detected characters appear here so you can inspect every numbered box on the full frame and tag or discard each character independently. You can also click <span className="text-fuchsia-300 font-medium">Split / Multi-Char</span> on any single recommendation.
                </p>
              </div>
            ) : (
              displayFrames.map((frame) => (
                <MultiCharacterFrameCard
                  key={frame.chunk_id}
                  projectId={activeProjectId}
                  frame={frame}
                  siblings={frameSiblings[frame.chunk_id] || frame.sightings}
                  characters={characters}
                  allForms={allForms}
                  cropBust={cropBust}
                  addToSourceBank={addToSourceBank}
                  backPropagate={backPropagate}
                  highlighted={focusedChunkId === frame.chunk_id}
                  onJumpChunk={handleJumpChunk}
                  onChanged={refreshAll}
                  onError={(msg) => pushToast('error', msg)}
                />
              ))
            )
          )}

          {tab === 'recommendations' && (
            reviewRecs.length === 0 ? (
              <div className="py-16 text-center space-y-2">
                <CheckCircle2 className="w-8 h-8 text-emerald-400 mx-auto opacity-80" />
                <div className="text-sm font-medium text-slate-200">All medium-confidence recommendations reviewed!</div>
                <p className="text-xs text-slate-400 max-w-md mx-auto">
                  Borderline character matches appear here with their highlighted region so you can Confirm, Reassign to the right character, Split multi-character frames, or Reject hallucinations.
                </p>
              </div>
            ) : (
              <div className="space-y-4">
                {reviewRecs.map((s) => (
                  <RecommendationVerifyCard
                    key={s.id}
                    projectId={activeProjectId}
                    sighting={s}
                    siblings={frameSiblings[s.chunk_id] || [s]}
                    allForms={allForms}
                    cropBust={cropBust}
                    addToSourceBank={addToSourceBank}
                    backPropagate={backPropagate}
                    onJumpChunk={handleJumpChunk}
                    onOpenFrameEditor={handleOpenFrameEditor}
                    onResolved={refreshAll}
                    onError={(msg) => pushToast('error', msg)}
                  />
                ))}
              </div>
            )
          )}
        </div>
      </div>
    </div>
  )
}

/* ========================================================================== */
/* TAB 1: BY CHARACTER (CLUSTER) CARD WITH SPOTLIGHT STAGE & EXPLICIT STATES  */
/* ========================================================================== */

function UnknownClusterCard({
  projectId,
  cluster,
  frameSiblings,
  characters,
  allForms,
  cropBust,
  addToSourceBank,
  backPropagate,
  onJumpChunk,
  onOpenFrameEditor,
  onSplitOut,
  onResolved,
  onError,
}: {
  projectId: string
  cluster: SightingCluster
  frameSiblings: Record<string, SightingSibling[]>
  characters: { id: string; name: string; forms?: { name: string; form_type?: string }[] }[]
  allForms: FormOption[]
  cropBust: number
  addToSourceBank: boolean
  backPropagate: boolean
  onJumpChunk: (chunkIndex: number, chunkId: string) => void
  onOpenFrameEditor: (chunkId: string) => void
  onSplitOut: (sightingIds: string[]) => void
  onResolved: (msg?: string) => Promise<void>
  onError: (msg: string) => void
}) {
  const [decisions, setDecisions] = useState<Record<string, FrameDecision>>(() => {
    const init: Record<string, FrameDecision> = {}
    for (const s of cluster.sightings) init[s.id] = 'assign'
    return init
  })
  const [sourceBankIds, setSourceBankIds] = useState<Set<string>>(() => {
    // Prefer boxed crops first, default up to 4
    const sorted = [...cluster.sightings].sort((a, b) => Number(Boolean(b.bbox)) - Number(Boolean(a.bbox)))
    return new Set(sorted.slice(0, 4).map((s) => s.id))
  })
  const [activeSightingId, setActiveSightingId] = useState<string>(cluster.sightings[0]?.id || '')
  const [drawMode, setDrawMode] = useState<'none' | 'redraw_active'>('none')

  const [mode, setMode] = useState<'create_character' | 'create_form' | 'merge_into_form'>('create_character')
  const [charName, setCharName] = useState(cluster.representative_label)
  const [faction, setFaction] = useState('')
  const [existingCharId, setExistingCharId] = useState(characters[0]?.id || '')
  const [formName, setFormName] = useState('Primary')
  const [entityCategory, setEntityCategory] = useState<EntityCategory>(() => {
    const lbl = (cluster.representative_label || '').toLowerCase()
    if (lbl.includes('ship') || lbl.includes('cruiser') || lbl.includes('carrier') || lbl.includes('fighter') || lbl.includes('starcarrier') || lbl.includes('dreadship')) return 'ship'
    if (lbl.includes('base') || lbl.includes('bridge')) return 'base'
    if (lbl.includes('pod') || lbl.includes('weapon') || lbl.includes('crystal')) return 'prop'
    return 'character'
  })
  const [formType, setFormType] = useState<CharacterFormType>('primary')
  const [targetFormId, setTargetFormId] = useState(allForms[0]?.id || '')
  const [submitting, setSubmitting] = useState(false)

  // Keep state synchronized if sightings list changes (e.g. after split or resolve)
  useEffect(() => {
    const validIds = new Set(cluster.sightings.map((s) => s.id))
    if (!validIds.has(activeSightingId)) {
      setActiveSightingId(cluster.sightings[0]?.id || '')
    }
    setDecisions((prev) => {
      const next: Record<string, FrameDecision> = {}
      for (const s of cluster.sightings) {
        next[s.id] = prev[s.id] || 'assign'
      }
      return next
    })
  }, [cluster.sightings, activeSightingId])

  const activeSighting = cluster.sightings.find((s) => s.id === activeSightingId) || cluster.sightings[0]
  const activeSiblings = activeSighting ? frameSiblings[activeSighting.chunk_id] || [activeSighting] : []

  const assignIds = cluster.sightings.filter((s) => (decisions[s.id] || 'assign') === 'assign').map((s) => s.id)
  const inboxIds = cluster.sightings.filter((s) => decisions[s.id] === 'inbox').map((s) => s.id)
  const discardIds = cluster.sightings.filter((s) => decisions[s.id] === 'discard').map((s) => s.id)
  const chosenRefIds = assignIds.filter((id) => sourceBankIds.has(id))

  const setDecision = (id: string, d: FrameDecision) => {
    setDecisions((prev) => ({ ...prev, [id]: d }))
  }

  const toggleSourceBank = (id: string) => {
    setSourceBankIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  const setAllDecisions = (d: FrameDecision) => {
    const next: Record<string, FrameDecision> = {}
    for (const s of cluster.sightings) next[s.id] = d
    setDecisions(next)
  }

  const handleBoxDrawn = async (bbox: [number, number, number, number]) => {
    if (!activeSighting) return
    setDrawMode('none')
    try {
      await api.updateSightingBBox(activeSighting.id, bbox)
      await onResolved(`Updated crop box for Chunk #${String(activeSighting.chunk_index).padStart(4, '0')}`)
    } catch (err: any) {
      onError(err.message)
    }
  }

  const handleCommit = async () => {
    if (assignIds.length === 0 && discardIds.length === 0) return
    setSubmitting(true)
    try {
      const res = await api.resolveSightings(projectId, {
        sighting_ids: assignIds,
        discard_sighting_ids: discardIds,
        action: assignIds.length > 0 ? mode : 'ignore',
        character_name: mode === 'create_character' ? charName.trim() : undefined,
        entity_category: mode === 'create_character' ? entityCategory : undefined,
        faction: mode === 'create_character' ? faction.trim() : '',
        character_id: mode === 'create_form' ? existingCharId : undefined,
        form_name: mode !== 'merge_into_form' ? formName.trim() : undefined,
        form_type: formType,
        target_form_id: mode === 'merge_into_form' ? targetFormId : undefined,
        source_description: activeSighting?.description || cluster.sightings[0]?.description || '',
        add_to_source_bank: addToSourceBank && chosenRefIds.length > 0,
        source_bank_sighting_ids: addToSourceBank ? chosenRefIds : [],
        back_propagate: backPropagate,
      })
      const parts: string[] = []
      if (res.resolved_count > 0) parts.push(`assigned ${res.resolved_count}`)
      if ((res.source_bank_added || 0) > 0) parts.push(`saved ${res.source_bank_added} ref crop(s)`)
      if ((res.discarded_count || 0) > 0) parts.push(`discarded ${res.discarded_count}`)
      if (res.affected_chunk_ids.length > 0) parts.push(`updated ${res.affected_chunk_ids.length} chunk(s)`)
      await onResolved(`Triage applied: ${parts.join(' · ') || 'done'}!`)
    } catch (err: any) {
      onError(err.message)
    } finally {
      setSubmitting(false)
    }
  }

  const targetSummary =
    mode === 'create_character'
      ? `${charName.trim() || 'New Character'} (${formName.trim() || 'Primary Mode'})`
      : mode === 'create_form'
        ? `${characters.find((c) => c.id === existingCharId)?.name || 'Character'} — ${formName.trim() || 'Form'}`
        : allForms.find((f) => f.id === targetFormId)?.label || 'Selected Form'

  const multiCharCount = cluster.sightings.filter((s) => (s.frame_sighting_count || 1) >= 2).length

  return (
    <div className="rounded-xl bg-[#151a2b] border border-[#2a3456] p-4 space-y-3.5">
      {/* Cluster Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold text-amber-200">{cluster.representative_label}</span>
          <span className="px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-200 border border-emerald-500/35 text-[10px] font-mono">
            ✓ {assignIds.length} assign
          </span>
          {discardIds.length > 0 && (
            <span className="px-2 py-0.5 rounded-full bg-rose-500/15 text-rose-200 border border-rose-500/35 text-[10px] font-mono">
              ✕ {discardIds.length} discard
            </span>
          )}
          {inboxIds.length > 0 && (
            <span className="px-2 py-0.5 rounded-full bg-slate-500/15 text-slate-300 border border-slate-500/35 text-[10px] font-mono">
              ○ {inboxIds.length} inbox
            </span>
          )}
          {multiCharCount > 0 && (
            <span className="px-2 py-0.5 rounded-full bg-fuchsia-500/15 text-fuchsia-200 border border-fuchsia-500/35 text-[10px]">
              {multiCharCount} multi-char frame(s)
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setAllDecisions('assign')}
            className="px-2 py-1 rounded bg-[#1b2238] hover:bg-emerald-500/20 text-[10px] text-slate-300 hover:text-emerald-200 border border-[#2d3758] cursor-pointer"
          >
            Assign All
          </button>
          <button
            type="button"
            onClick={() => setAllDecisions('inbox')}
            className="px-2 py-1 rounded bg-[#1b2238] hover:bg-slate-600/30 text-[10px] text-slate-300 border border-[#2d3758] cursor-pointer"
          >
            Uncheck All
          </button>
          {inboxIds.length > 0 && assignIds.length > 0 && (
            <button
              type="button"
              onClick={() => onSplitOut(inboxIds)}
              title="Peel off the 'Leave in Inbox (○)' frames into their own separate review group so you can assign them to a different character"
              className="px-2.5 py-1 rounded bg-fuchsia-600/20 hover:bg-fuchsia-600/35 text-fuchsia-200 border border-fuchsia-500/40 text-[10px] font-medium flex items-center gap-1 cursor-pointer"
            >
              <Scissors className="w-3 h-3" />
              Split {inboxIds.length} Unchecked into New Group
            </button>
          )}
        </div>
      </div>

      {/* Interactive Spotlight Stage for the Focused Sighting */}
      {activeSighting && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 p-3 rounded-xl bg-[#0e121f] border border-[#232c49]">
          <div className="lg:col-span-7 space-y-1.5">
            <div className="flex items-center justify-between text-[10px] text-slate-400">
              <span>
                Inspecting <span className="font-mono text-amber-200">Chunk #{String(activeSighting.chunk_index).padStart(4, '0')}</span>
                {activeSiblings.length > 1 && (
                  <span className="ml-1.5 text-fuchsia-300">
                    · {activeSiblings.length} detections in this frame
                  </span>
                )}
              </span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setDrawMode((m) => (m === 'redraw_active' ? 'none' : 'redraw_active'))}
                  className={`px-2 py-0.5 rounded border text-[10px] flex items-center gap-1 cursor-pointer ${
                    drawMode === 'redraw_active'
                      ? 'bg-cyan-500/25 text-cyan-100 border-cyan-400/60'
                      : 'bg-[#171d31] hover:bg-[#222a45] text-slate-200 border-[#2e385a]'
                  }`}
                >
                  <Crosshair className="w-3 h-3" />
                  {activeSighting.bbox ? 'Redraw Box' : 'Draw Box'}
                </button>
                {activeSiblings.length > 1 && (
                  <button
                    type="button"
                    onClick={() => onOpenFrameEditor(activeSighting.chunk_id)}
                    className="px-2 py-0.5 rounded bg-fuchsia-600/20 hover:bg-fuchsia-600/35 text-fuchsia-200 border border-fuchsia-500/40 text-[10px] flex items-center gap-1 cursor-pointer"
                  >
                    <Layers className="w-3 h-3" />
                    Split Multi-Char Frame
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => onJumpChunk(activeSighting.chunk_index, activeSighting.chunk_id)}
                  className="px-2 py-0.5 rounded bg-[#171d31] hover:bg-[#222a45] text-cyan-300 border border-[#2e385a] text-[10px] flex items-center gap-1 cursor-pointer"
                >
                  <ExternalLink className="w-2.5 h-2.5" />
                  Timeline
                </button>
              </div>
            </div>

            <SightingBBoxStage
              imageUrl={mediaUrl.sighting(activeSighting.id, 'full', cropBust)}
              siblings={activeSiblings}
              activeSightingId={activeSighting.id}
              drawMode={drawMode}
              maxHeightClass="max-h-[360px]"
              onSelectSighting={(sid) => {
                if (cluster.sightings.some((s) => s.id === sid)) {
                  setActiveSightingId(sid)
                } else {
                  onOpenFrameEditor(activeSighting.chunk_id)
                }
              }}
              onBoxDrawn={handleBoxDrawn}
              onCancelDraw={() => setDrawMode('none')}
            />
          </div>

          {/* Right Spotlight Detail: Tight Crop + Exact Per-Sighting Description */}
          <div className="lg:col-span-5 flex flex-col gap-2.5">
            <div className="flex gap-2.5 items-start">
              <div className="w-28 shrink-0 rounded-lg overflow-hidden bg-black border border-[#2b3454]">
                <img
                  src={mediaUrl.sighting(activeSighting.id, 'crop', cropBust)}
                  alt={activeSighting.label}
                  className="w-full h-24 object-contain"
                />
                <div className="px-1.5 py-0.5 text-[9px] text-center bg-[#121626] text-slate-300">
                  {activeSighting.has_crop ? 'Tight Crop' : 'Full Frame'}
                </div>
              </div>
              <div className="min-w-0 flex-1 space-y-1">
                <div className="text-[10px] uppercase tracking-wider text-slate-400">What Model Tagged</div>
                <div className="text-xs font-semibold text-amber-200">{activeSighting.label}</div>
                <p className="text-[11px] text-slate-300 leading-snug">
                  {activeSighting.description || 'No visual description recorded.'}
                </p>
              </div>
            </div>

            {/* Explicit Per-Frame Action Controls for Active Sighting */}
            <div className="p-2.5 rounded-lg bg-[#14192a] border border-[#263050] space-y-2 mt-auto">
              <div className="text-[10px] text-slate-400 font-medium">
                Action for Chunk #{String(activeSighting.chunk_index).padStart(4, '0')}:
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                <button
                  type="button"
                  onClick={() => setDecision(activeSighting.id, 'assign')}
                  className={`py-1.5 rounded-md text-[10px] font-semibold flex items-center justify-center gap-1 border cursor-pointer ${
                    (decisions[activeSighting.id] || 'assign') === 'assign'
                      ? 'bg-emerald-600/30 text-emerald-100 border-emerald-400/60'
                      : 'bg-[#101422] text-slate-400 border-[#262f4d] hover:text-white'
                  }`}
                >
                  <Check className="w-3 h-3" />
                  Assign
                </button>
                <button
                  type="button"
                  onClick={() => setDecision(activeSighting.id, 'inbox')}
                  className={`py-1.5 rounded-md text-[10px] font-semibold flex items-center justify-center gap-1 border cursor-pointer ${
                    decisions[activeSighting.id] === 'inbox'
                      ? 'bg-slate-500/30 text-white border-slate-300/60'
                      : 'bg-[#101422] text-slate-400 border-[#262f4d] hover:text-white'
                  }`}
                >
                  ○ Inbox
                </button>
                <button
                  type="button"
                  onClick={() => setDecision(activeSighting.id, 'discard')}
                  className={`py-1.5 rounded-md text-[10px] font-semibold flex items-center justify-center gap-1 border cursor-pointer ${
                    decisions[activeSighting.id] === 'discard'
                      ? 'bg-rose-600/35 text-rose-100 border-rose-400/60'
                      : 'bg-[#101422] text-slate-400 border-[#262f4d] hover:text-rose-200'
                  }`}
                >
                  <Trash2 className="w-3 h-3" />
                  Discard
                </button>
              </div>
              {addToSourceBank && (decisions[activeSighting.id] || 'assign') === 'assign' && (
                <label className="flex items-center gap-1.5 text-[10px] text-cyan-200 cursor-pointer pt-0.5">
                  <input
                    type="checkbox"
                    checked={sourceBankIds.has(activeSighting.id)}
                    onChange={() => toggleSourceBank(activeSighting.id)}
                    className="accent-cyan-400"
                  />
                  Save this {activeSighting.has_crop ? 'cropped region' : 'frame'} to Source Ref Bank (★)
                </label>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Sightings Strip with Explicit State Badges */}
      <div className="flex gap-2 overflow-x-auto pb-1">
        {cluster.sightings.map((s) => {
          const dec = decisions[s.id] || 'assign'
          const isFocused = s.id === activeSighting?.id
          const isRefCrop = dec === 'assign' && sourceBankIds.has(s.id)
          const borderClass =
            dec === 'assign'
              ? 'border-emerald-400/75 bg-[#101722]'
              : dec === 'discard'
                ? 'border-rose-500/70 bg-[#1c1118] opacity-70'
                : 'border-slate-500/50 bg-[#0d101b] opacity-65'

          return (
            <div
              key={s.id}
              onClick={() => {
                setActiveSightingId(s.id)
                setDrawMode('none')
              }}
              className={`shrink-0 w-40 rounded-lg overflow-hidden border cursor-pointer transition-all ${borderClass} ${
                isFocused ? 'ring-2 ring-amber-400' : ''
              }`}
            >
              <div className="relative h-24 bg-black">
                <img
                  src={mediaUrl.sighting(s.id, 'crop', cropBust)}
                  alt={s.label}
                  className="w-full h-full object-contain"
                />
                <span className="absolute top-1 left-1 px-1.5 py-0.2 rounded text-[9px] font-mono bg-black/80 text-white border border-white/15">
                  #{String(s.chunk_index).padStart(4, '0')}
                </span>
                {s.has_crop && (
                  <span className="absolute bottom-1 left-1 px-1 py-0.2 rounded text-[8px] bg-emerald-950/90 text-emerald-200 border border-emerald-500/40">
                    Boxed
                  </span>
                )}
                {(s.frame_sighting_count || 1) >= 2 && (
                  <span
                    title="Multiple characters detected in this frame"
                    className="absolute bottom-1 right-1 px-1 py-0.2 rounded text-[8px] bg-fuchsia-950/90 text-fuchsia-200 border border-fuchsia-400/45"
                  >
                    {s.frame_sighting_count} chars
                  </span>
                )}
                {/* Star toggle for Source Ref Bank */}
                {addToSourceBank && dec === 'assign' && (
                  <button
                    type="button"
                    title={isRefCrop ? 'Included in Source Ref Bank (click to exclude)' : 'Excluded from Source Ref Bank (click to include)'}
                    onClick={(e) => {
                      e.stopPropagation()
                      toggleSourceBank(s.id)
                    }}
                    className={`absolute top-1 right-1 p-0.5 rounded border cursor-pointer ${
                      isRefCrop
                        ? 'bg-cyan-500/30 border-cyan-300/70 text-cyan-200'
                        : 'bg-black/75 border-white/15 text-slate-500 hover:text-cyan-200'
                    }`}
                  >
                    <Star className={`w-3 h-3 ${isRefCrop ? 'fill-current' : ''}`} />
                  </button>
                )}
              </div>

              <div className="px-1.5 py-1 space-y-1">
                <div className="text-[9px] text-slate-300 truncate" title={s.label}>
                  {s.label}
                </div>
                <div className="grid grid-cols-3 gap-0.5">
                  <button
                    type="button"
                    title="Assign to character"
                    onClick={(e) => {
                      e.stopPropagation()
                      setDecision(s.id, 'assign')
                    }}
                    className={`py-0.5 rounded text-[9px] font-bold cursor-pointer ${
                      dec === 'assign' ? 'bg-emerald-500 text-black' : 'bg-[#1a2034] text-slate-400 hover:text-emerald-300'
                    }`}
                  >
                    ✓
                  </button>
                  <button
                    type="button"
                    title="Leave in Inbox for later (or split out)"
                    onClick={(e) => {
                      e.stopPropagation()
                      setDecision(s.id, 'inbox')
                    }}
                    className={`py-0.5 rounded text-[9px] font-bold cursor-pointer ${
                      dec === 'inbox' ? 'bg-slate-400 text-black' : 'bg-[#1a2034] text-slate-400 hover:text-white'
                    }`}
                  >
                    ○
                  </button>
                  <button
                    type="button"
                    title="Discard as hallucination / noise"
                    onClick={(e) => {
                      e.stopPropagation()
                      setDecision(s.id, 'discard')
                    }}
                    className={`py-0.5 rounded text-[9px] font-bold cursor-pointer ${
                      dec === 'discard' ? 'bg-rose-500 text-white' : 'bg-[#1a2034] text-slate-400 hover:text-rose-300'
                    }`}
                  >
                    ✕
                  </button>
                </div>
              </div>
            </div>
          )
        })}
      </div>

      {/* Action Mode Selector + Clear Plain-English Preview */}
      <div className="pt-2.5 border-t border-[#232b45] space-y-2.5">
        {assignIds.length > 0 && (
          <>
            <div className="flex flex-wrap gap-1.5">
              <button
                type="button"
                onClick={() => {
                  setMode('create_character')
                  setFormName('Primary')
                  setFormType('primary')
                }}
                className={`px-2.5 py-1 rounded text-[11px] font-medium cursor-pointer border ${
                  mode === 'create_character'
                    ? 'bg-violet-600/30 border-violet-500/50 text-violet-100'
                    : 'bg-[#111625] border-[#252e4a] text-slate-400 hover:text-white'
                }`}
              >
                + Name as New Entry
              </button>
              {characters.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    setMode('create_form')
                    const targetChar = characters.find((c) => c.id === existingCharId) || characters[0]
                    if (targetChar) {
                      setExistingCharId(targetChar.id)
                      setFormName(getNextAlternateLookName(targetChar.forms))
                    } else {
                      setFormName('Alternate (1)')
                    }
                    setFormType('alternate')
                  }}
                  className={`px-2.5 py-1 rounded text-[11px] font-medium cursor-pointer border ${
                    mode === 'create_form'
                      ? 'bg-cyan-600/30 border-cyan-500/50 text-cyan-100'
                      : 'bg-[#111625] border-[#252e4a] text-slate-400 hover:text-white'
                  }`}
                >
                  + Add Look to Existing
                </button>
              )}
              {allForms.length > 0 && (
                <button
                  type="button"
                  onClick={() => setMode('merge_into_form')}
                  className={`px-2.5 py-1 rounded text-[11px] font-medium cursor-pointer border flex items-center gap-1 ${
                    mode === 'merge_into_form'
                      ? 'bg-emerald-600/30 border-emerald-500/50 text-emerald-100'
                      : 'bg-[#111625] border-[#252e4a] text-slate-400 hover:text-white'
                  }`}
                >
                  <GitMerge className="w-3 h-3" />
                  Assign to Existing Form
                </button>
              )}
            </div>

            {mode === 'create_character' && (
              <div className="space-y-2">
                <div className="grid grid-cols-1 sm:grid-cols-5 gap-2">
                  <select
                    value={entityCategory}
                    onChange={(e) => setEntityCategory(e.target.value as EntityCategory)}
                    className="px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-cyan-200"
                  >
                    <option value="character">Character</option>
                    <option value="ship">Ship</option>
                    <option value="base">Base / Set</option>
                    <option value="prop">Prop / Gear</option>
                  </select>
                  <input
                    value={charName}
                    onChange={(e) => setCharName(e.target.value)}
                    placeholder={entityCategory === 'ship' ? 'Ship name (e.g. Hero Ship)' : 'Name (e.g. Commander)'}
                    className="px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                  />
                  <input
                    value={formName}
                    onChange={(e) => setFormName(e.target.value)}
                    placeholder="Look (e.g. Primary)"
                    className="px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                  />
                  <select
                    value={formType}
                    onChange={(e) => setFormType(e.target.value as CharacterFormType)}
                    className="px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-slate-200"
                  >
                    <option value="primary">Primary</option>
                    <option value="alternate">Alternate</option>
                    <option value="creature">Creature / Organic</option>
                    <option value="transformation">Transition / Morph</option>
                    <option value="variant">Variant</option>
                    <option value="accessory">Accessory / Gear</option>
                  </select>
                  <input
                    value={faction}
                    onChange={(e) => setFaction(e.target.value)}
                    placeholder="Faction (optional)"
                    className="px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                  />
                </div>
                {(() => {
                  const q = charName.trim().toLowerCase().replace(/[^a-z0-9]/g, '')
                  if (q.length < 3) return null
                  const match = characters.find((c) => {
                    const cn = c.name.trim().toLowerCase().replace(/[^a-z0-9]/g, '')
                    if (!cn) return false
                    if (cn === q || cn.includes(q) || q.includes(cn)) return true
                    // Lightweight 1-2 char typo detector (e.g. stingerok vs stingerox, ironhrn vs ironhorn)
                    if (Math.abs(cn.length - q.length) <= 2 && Math.min(cn.length, q.length) >= 4) {
                      let common = 0
                      for (const ch of new Set(q)) {
                        if (cn.includes(ch)) common += 1
                      }
                      return common / Math.max(new Set(q).size, new Set(cn).size) >= 0.78
                    }
                    return false
                  })
                  if (!match) return null
                  return (
                    <div className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg bg-amber-500/15 border border-amber-400/45 text-[11px] text-amber-100">
                      <span>
                        Existing character <strong>{match.name}</strong> already exists — avoid creating a duplicate card!
                      </span>
                      <button
                        type="button"
                        onClick={() => {
                          setExistingCharId(match.id)
                          setFormName(getNextAlternateLookName(match.forms))
                          setFormType('alternate')
                          setMode('create_form')
                        }}
                        className="px-2 py-0.5 rounded bg-amber-400 hover:bg-amber-300 text-black font-semibold shrink-0 cursor-pointer"
                      >
                        Add as Look under {match.name}
                      </button>
                    </div>
                  )
                })()}
              </div>
            )}

            {mode === 'create_form' && (
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                <select
                  value={existingCharId}
                  onChange={(e) => {
                    const cid = e.target.value
                    setExistingCharId(cid)
                    const chosen = characters.find((c) => c.id === cid)
                    if (chosen) {
                      setFormName(getNextAlternateLookName(chosen.forms))
                    }
                  }}
                  className="px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                >
                  {characters.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name}
                    </option>
                  ))}
                </select>
                <input
                  value={formName}
                  onChange={(e) => setFormName(e.target.value)}
                  placeholder="Look name (e.g. Alternate (1))"
                  className="px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                />
                <select
                  value={formType}
                  onChange={(e) => setFormType(e.target.value as CharacterFormType)}
                  className="px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-slate-200"
                >
                  <option value="alternate">Alternate</option>
                  <option value="primary">Primary</option>
                  <option value="creature">Creature / Organic</option>
                  <option value="transformation">Transition / Morph</option>
                  <option value="variant">Variant / State</option>
                  <option value="accessory">Accessory / Gear</option>
                </select>
              </div>
            )}

            {mode === 'merge_into_form' && (
              <select
                value={targetFormId}
                onChange={(e) => setTargetFormId(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
              >
                <GroupedFormOptions forms={allForms} />
              </select>
            )}
          </>
        )}

        {/* Plain-English Action Preview & Apply Bar */}
        <div className="flex flex-wrap items-center justify-between gap-2.5 px-3 py-2 rounded-lg bg-[#0d111d] border border-[#242e4d]">
          <div className="text-[11px] text-slate-300 leading-snug">
            <span className="font-semibold text-white">Will apply: </span>
            {assignIds.length > 0 ? (
              <span className="text-emerald-300">
                Assign {assignIds.length} to <span className="font-semibold">{targetSummary}</span>
              </span>
            ) : (
              <span className="text-slate-400">Assign 0</span>
            )}
            {addToSourceBank && assignIds.length > 0 && (
              <span className="text-cyan-300"> · Save {chosenRefIds.length} ★ crop(s) to Source Bank</span>
            )}
            {discardIds.length > 0 && (
              <span className="text-rose-300"> · Discard {discardIds.length} hallucination(s)</span>
            )}
            {inboxIds.length > 0 && (
              <span className="text-slate-400"> · Leave {inboxIds.length} untouched in Inbox</span>
            )}
          </div>

          <button
            type="button"
            disabled={
              submitting ||
              (assignIds.length === 0 && discardIds.length === 0) ||
              (assignIds.length > 0 && mode === 'create_character' && !charName.trim())
            }
            onClick={handleCommit}
            className="px-4 py-1.5 rounded-lg bg-gradient-to-r from-violet-600 to-cyan-600 hover:from-violet-500 hover:to-cyan-500 text-white text-xs font-semibold cursor-pointer disabled:opacity-45 shrink-0"
          >
            {submitting
              ? 'Applying...'
              : assignIds.length > 0
                ? `Apply Triage (${assignIds.length} assign${discardIds.length ? `, ${discardIds.length} discard` : ''})`
                : `Discard ${discardIds.length} Hallucination(s)`}
          </button>
        </div>
      </div>
    </div>
  )
}

/* ========================================================================== */
/* TAB 2: MULTI-CHARACTER FRAME EDITOR (NUMBERED COLOR-CODED BOXES)           */
/* ========================================================================== */

function MultiCharacterFrameCard({
  projectId,
  frame,
  siblings,
  characters,
  allForms,
  cropBust,
  addToSourceBank,
  backPropagate,
  highlighted,
  onJumpChunk,
  onChanged,
  onError,
}: {
  projectId: string
  frame: MultiCharacterFrame
  siblings: SightingSibling[]
  characters: { id: string; name: string }[]
  allForms: FormOption[]
  cropBust: number
  addToSourceBank: boolean
  backPropagate: boolean
  highlighted: boolean
  onJumpChunk: (chunkIndex: number, chunkId: string) => void
  onChanged: (msg?: string) => Promise<void>
  onError: (msg: string) => void
}) {
  const [activeId, setActiveId] = useState<string>(frame.sightings[0]?.id || siblings[0]?.id || '')
  const [drawMode, setDrawMode] = useState<'none' | 'redraw_active' | 'add_new'>('none')
  const [draftNewBox, setDraftNewBox] = useState<[number, number, number, number] | null>(null)
  const [newBoxLabel, setNewBoxLabel] = useState('')
  const [newBoxFormId, setNewBoxFormId] = useState<string>(allForms[0]?.id || '')
  const [busyId, setBusyId] = useState<string | null>(null)

  // Per-row quick reassign form selection
  const [rowFormMap, setRowFormMap] = useState<Record<string, string>>({})
  const [newCharRowId, setNewCharRowId] = useState<string | null>(null)
  const [newCharName, setNewCharName] = useState('')
  const [newCharFormName, setNewCharFormName] = useState('Primary Mode')

  useEffect(() => {
    if (!siblings.some((s) => s.id === activeId)) {
      setActiveId(frame.sightings[0]?.id || siblings[0]?.id || '')
    }
  }, [siblings, frame.sightings, activeId])

  const handleBoxDrawn = async (bbox: [number, number, number, number]) => {
    if (drawMode === 'add_new') {
      setDraftNewBox(bbox)
      setDrawMode('none')
      return
    }
    if (drawMode === 'redraw_active' && activeId) {
      setDrawMode('none')
      setBusyId(activeId)
      try {
        await api.updateSightingBBox(activeId, bbox)
        await onChanged('Updated character bounding box & crop!')
      } catch (err: any) {
        onError(err.message)
      } finally {
        setBusyId(null)
      }
    }
  }

  const handleSaveManualBox = async () => {
    if (!draftNewBox) return
    const selectedForm = allForms.find((f) => f.id === newBoxFormId)
    const label = newBoxLabel.trim() || selectedForm?.label || 'Manual Character'
    setBusyId('__manual__')
    try {
      await api.createManualSighting(projectId, {
        chunk_id: frame.chunk_id,
        bbox: draftNewBox,
        label,
        target_form_id: newBoxFormId || null,
        add_to_source_bank: addToSourceBank,
        back_propagate: backPropagate,
      })
      setDraftNewBox(null)
      setNewBoxLabel('')
      await onChanged(newBoxFormId ? `Added & assigned box for ${label}!` : `Added new box for ${label}!`)
    } catch (err: any) {
      onError(err.message)
    } finally {
      setBusyId(null)
    }
  }

  const handleQuickAssign = async (sib: SightingSibling, targetFormId: string) => {
    if (!targetFormId) return
    setBusyId(sib.id)
    try {
      const action = sib.predicted_form_id
        ? sib.predicted_form_id === targetFormId
          ? 'confirm'
          : 'reassign'
        : 'merge_into_form'
      await api.resolveSightings(projectId, {
        sighting_ids: [sib.id],
        action,
        target_form_id: targetFormId,
        add_to_source_bank: addToSourceBank,
        source_bank_sighting_ids: addToSourceBank ? [sib.id] : [],
        back_propagate: backPropagate,
      })
      await onChanged(`Assigned [${sib.label}] cleanly!`)
    } catch (err: any) {
      onError(err.message)
    } finally {
      setBusyId(null)
    }
  }

  const handleQuickCreateChar = async (sib: SightingSibling) => {
    if (!newCharName.trim()) return
    setBusyId(sib.id)
    try {
      await api.resolveSightings(projectId, {
        sighting_ids: [sib.id],
        action: 'create_character',
        character_name: newCharName.trim(),
        form_name: newCharFormName.trim() || 'Primary Mode',
        form_type: 'primary',
        source_description: sib.description || sib.label,
        add_to_source_bank: addToSourceBank,
        source_bank_sighting_ids: addToSourceBank ? [sib.id] : [],
        back_propagate: backPropagate,
      })
      setNewCharRowId(null)
      setNewCharName('')
      await onChanged(`Created ${newCharName.trim()} & tagged Chunk #${String(frame.chunk_index).padStart(4, '0')}!`)
    } catch (err: any) {
      onError(err.message)
    } finally {
      setBusyId(null)
    }
  }

  const handleQuickDiscard = async (sib: SightingSibling) => {
    setBusyId(sib.id)
    try {
      await api.resolveSightings(projectId, {
        sighting_ids: [sib.id],
        action: sib.predicted_form_id ? 'reject' : 'ignore',
        add_to_source_bank: false,
        back_propagate: true,
      })
      await onChanged(`Discarded "${sib.label}".`)
    } catch (err: any) {
      onError(err.message)
    } finally {
      setBusyId(null)
    }
  }

  return (
    <div
      className={`rounded-xl bg-[#151a2b] border p-4 space-y-3 ${
        highlighted ? 'border-fuchsia-400/80 ring-1 ring-fuchsia-400/35' : 'border-[#2a3456]'
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="px-2 py-0.5 rounded bg-fuchsia-500/20 text-fuchsia-200 border border-fuchsia-400/40 font-mono text-xs font-semibold">
            Chunk #{String(frame.chunk_index).padStart(4, '0')}
          </span>
          <span className="text-xs text-slate-300">
            {siblings.length} character box(es) in frame · {frame.unreviewed_count} unreviewed
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              setDraftNewBox(null)
              setDrawMode((m) => (m === 'add_new' ? 'none' : 'add_new'))
            }}
            className={`px-2.5 py-1 rounded-md text-[11px] font-medium flex items-center gap-1 border cursor-pointer ${
              drawMode === 'add_new'
                ? 'bg-cyan-500/30 text-cyan-100 border-cyan-400'
                : 'bg-cyan-600/20 hover:bg-cyan-600/35 text-cyan-200 border-cyan-500/40'
            }`}
          >
            <Plus className="w-3.5 h-3.5" />
            Draw Missing Character Box
          </button>
          <button
            type="button"
            onClick={() => onJumpChunk(frame.chunk_index, frame.chunk_id)}
            className="px-2.5 py-1 rounded-md bg-[#1a2138] hover:bg-[#242e4d] text-[11px] text-slate-300 border border-[#2d385c] flex items-center gap-1 cursor-pointer"
          >
            <ExternalLink className="w-3 h-3" />
            Jump to Chunk
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left: Full Frame Interactive Multi-Box Stage */}
        <div className="lg:col-span-7 space-y-2">
          <SightingBBoxStage
            imageUrl={mediaUrl.chunkKeyframe(frame.chunk_id, cropBust)}
            siblings={siblings}
            activeSightingId={activeId}
            drawMode={drawMode}
            draftBox={draftNewBox}
            maxHeightClass="max-h-[420px]"
            onSelectSighting={(sid) => setActiveId(sid)}
            onBoxDrawn={handleBoxDrawn}
            onCancelDraw={() => setDrawMode('none')}
          />

          {draftNewBox && (
            <div className="p-2.5 rounded-lg bg-cyan-950/40 border border-cyan-400/50 space-y-2">
              <div className="text-[11px] font-semibold text-cyan-200">
                Save New Character Box on Chunk #{String(frame.chunk_index).padStart(4, '0')}
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <select
                  value={newBoxFormId}
                  onChange={(e) => setNewBoxFormId(e.target.value)}
                  className="px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                >
                  <option value="">Leave as Unreviewed Unknown</option>
                  <GroupedFormOptions forms={allForms} />
                </select>
                <input
                  value={newBoxLabel}
                  onChange={(e) => setNewBoxLabel(e.target.value)}
                  placeholder="Optional label (e.g. Character Name)"
                  className="px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                />
              </div>
              <div className="flex justify-end gap-1.5">
                <button
                  type="button"
                  onClick={() => setDraftNewBox(null)}
                  className="px-2.5 py-1 rounded bg-[#181f33] text-slate-300 text-[11px] cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={busyId === '__manual__'}
                  onClick={handleSaveManualBox}
                  className="px-3 py-1 rounded bg-cyan-600 hover:bg-cyan-500 text-white text-[11px] font-semibold cursor-pointer"
                >
                  {busyId === '__manual__' ? 'Saving...' : 'Save Box & Crop'}
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Right: Numbered Per-Character Checklist */}
        <div className="lg:col-span-5 space-y-2 max-h-[340px] overflow-y-auto pr-1">
          {siblings.map((sib, idx) => {
            const color = getBBoxColor(idx)
            const isSelected = sib.id === activeId
            const isConfirmed = sib.triage_status === 'confirmed'
            const chosenForm = rowFormMap[sib.id] ?? sib.predicted_form_id ?? allForms[0]?.id ?? ''
            const isBusy = busyId === sib.id

            return (
              <div
                key={sib.id}
                onClick={() => setActiveId(sib.id)}
                className={`p-2.5 rounded-lg border transition-all cursor-pointer space-y-2 ${
                  isSelected
                    ? 'bg-[#1a2138] border-amber-400/70'
                    : isConfirmed
                      ? 'bg-emerald-950/20 border-emerald-500/35'
                      : 'bg-[#101422] border-[#252e4c] hover:border-slate-500'
                }`}
              >
                <div className="flex items-start gap-2">
                  <span
                    className={`w-5 h-5 rounded text-[10px] font-bold flex items-center justify-center shrink-0 ${color.badge}`}
                  >
                    {idx + 1}
                  </span>
                  <div className="w-12 h-12 rounded bg-black border border-[#2a3352] overflow-hidden shrink-0">
                    <img
                      src={mediaUrl.sighting(sib.id, 'crop', cropBust)}
                      alt={sib.label}
                      className="w-full h-full object-contain"
                    />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-xs font-semibold text-white truncate">
                        {isConfirmed && sib.resolved_character_name
                          ? `${sib.resolved_character_name} — ${sib.resolved_form_name}`
                          : sib.predicted_character_name
                            ? `${sib.predicted_character_name} — ${sib.predicted_form_name}`
                            : sib.label}
                      </span>
                      {isConfirmed ? (
                        <span className="px-1.5 py-0.2 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 text-[9px] shrink-0">
                          ✓ Confirmed
                        </span>
                      ) : sib.confidence > 0 ? (
                        <span className="text-[9px] font-mono text-cyan-300 shrink-0">
                          {Math.round(sib.confidence * 100)}%
                        </span>
                      ) : (
                        <span className="text-[9px] text-amber-300 shrink-0">Unknown</span>
                      )}
                    </div>
                    <p className="text-[10px] text-slate-400 line-clamp-2 mt-0.5 leading-snug">
                      {sib.description || sib.label}
                    </p>
                  </div>
                </div>

                {!isConfirmed && (
                  <div className="space-y-1.5 pt-1 border-t border-[#222a45]" onClick={(e) => e.stopPropagation()}>
                    <div className="flex items-center gap-1.5">
                      <select
                        value={chosenForm}
                        onChange={(e) => setRowFormMap((prev) => ({ ...prev, [sib.id]: e.target.value }))}
                        className="flex-1 min-w-0 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-white"
                      >
                        {allForms.length === 0 && <option value="">No entries yet — click + New</option>}
                        <GroupedFormOptions forms={allForms} />
                      </select>
                      {allForms.length > 0 && (
                        <button
                          type="button"
                          disabled={isBusy || !chosenForm}
                          onClick={() => handleQuickAssign(sib, chosenForm)}
                          className="px-2.5 py-1 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-[10px] font-semibold cursor-pointer disabled:opacity-50 shrink-0"
                        >
                          {sib.predicted_form_id === chosenForm ? '✓ Confirm' : 'Assign'}
                        </button>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => {
                          setActiveId(sib.id)
                          setDrawMode('redraw_active')
                        }}
                        className="px-2 py-0.5 rounded bg-[#182038] hover:bg-cyan-600/25 text-slate-300 hover:text-cyan-200 border border-[#2b3556] text-[10px] flex items-center gap-1 cursor-pointer"
                      >
                        <Crosshair className="w-2.5 h-2.5" />
                        {sib.bbox ? 'Redraw Box' : 'Draw Box'}
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setNewCharRowId(newCharRowId === sib.id ? null : sib.id)
                          setNewCharName(sib.label)
                          setNewCharFormName('Primary')
                        }}
                        className="px-2 py-0.5 rounded bg-violet-600/20 hover:bg-violet-600/35 text-violet-200 border border-violet-500/35 text-[10px] cursor-pointer"
                      >
                        + New Char
                      </button>
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => handleQuickDiscard(sib)}
                        className="ml-auto px-2 py-0.5 rounded bg-rose-600/20 hover:bg-rose-600/40 text-rose-200 border border-rose-500/40 text-[10px] flex items-center gap-1 cursor-pointer"
                      >
                        <EyeOff className="w-2.5 h-2.5" />
                        Discard
                      </button>
                    </div>

                    {newCharRowId === sib.id && (
                      <div className="p-2 rounded bg-[#0c0f18] border border-violet-500/40 space-y-1.5">
                        <div className="grid grid-cols-2 gap-1.5">
                          <input
                            value={newCharName}
                            onChange={(e) => setNewCharName(e.target.value)}
                            placeholder="Character name"
                            className="px-2 py-1 rounded bg-[#14192b] border border-[#2b3454] text-[11px] text-white"
                          />
                          <input
                            value={newCharFormName}
                            onChange={(e) => setNewCharFormName(e.target.value)}
                            placeholder="Look (e.g. Primary)"
                            className="px-2 py-1 rounded bg-[#14192b] border border-[#2b3454] text-[11px] text-white"
                          />
                        </div>
                        <button
                          type="button"
                          disabled={isBusy || !newCharName.trim()}
                          onClick={() => handleQuickCreateChar(sib)}
                          className="w-full py-1 rounded bg-violet-600 hover:bg-violet-500 text-white text-[10px] font-semibold cursor-pointer"
                        >
                          Create & Tag Box #{idx + 1}
                        </button>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )
          })}
          {characters.length === 0 && siblings.length === 0 && (
            <div className="text-xs text-slate-500 text-center py-6">No sightings on this frame.</div>
          )}
        </div>
      </div>
    </div>
  )
}

/* ========================================================================== */
/* TAB 3: VERIFY RECOMMENDATIONS (4-WAY: CONFIRM / REASSIGN / SPLIT / FALSE)  */
/* ========================================================================== */

function RecommendationVerifyCard({
  projectId,
  sighting,
  siblings,
  allForms,
  cropBust,
  addToSourceBank,
  backPropagate,
  onJumpChunk,
  onOpenFrameEditor,
  onResolved,
  onError,
}: {
  projectId: string
  sighting: CharacterSighting
  siblings: SightingSibling[]
  allForms: FormOption[]
  cropBust: number
  addToSourceBank: boolean
  backPropagate: boolean
  onJumpChunk: (chunkIndex: number, chunkId: string) => void
  onOpenFrameEditor: (chunkId: string) => void
  onResolved: (msg?: string) => Promise<void>
  onError: (msg: string) => void
}) {
  const [drawMode, setDrawMode] = useState<'none' | 'redraw_active'>('none')
  const [showReassign, setShowReassign] = useState(false)
  const [reassignFormId, setReassignFormId] = useState<string>(
    allForms.find((f) => f.id !== sighting.predicted_form_id)?.id || allForms[0]?.id || '',
  )
  const [busy, setBusy] = useState(false)

  const predForm = allForms.find((f) => f.id === sighting.predicted_form_id)
  const predictedLabel = sighting.predicted_character_name
    ? `${sighting.predicted_character_name} — ${sighting.predicted_form_name}`
    : sighting.label

  const handleBoxDrawn = async (bbox: [number, number, number, number]) => {
    setDrawMode('none')
    setBusy(true)
    try {
      await api.updateSightingBBox(sighting.id, bbox)
      await onResolved(`Updated crop box for Chunk #${String(sighting.chunk_index).padStart(4, '0')}`)
    } catch (err: any) {
      onError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const handleAction = async (action: 'confirm' | 'reject' | 'reassign') => {
    setBusy(true)
    try {
      const res = await api.resolveSightings(projectId, {
        sighting_ids: [sighting.id],
        action,
        target_form_id: action === 'reassign' ? reassignFormId : undefined,
        add_to_source_bank: action !== 'reject' && addToSourceBank,
        source_bank_sighting_ids: action !== 'reject' && addToSourceBank ? [sighting.id] : [],
        back_propagate: backPropagate,
      })
      const msg =
        action === 'confirm'
          ? `Confirmed ${predictedLabel} (updated ${res.affected_chunk_ids.length} chunk).`
          : action === 'reassign'
            ? `Reassigned to ${allForms.find((f) => f.id === reassignFormId)?.label || 'new character'} cleanly!`
            : 'Marked False — removed hallucinated tag.'
      await onResolved(msg)
    } catch (err: any) {
      onError(err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="rounded-xl bg-[#151a2b] border border-[#2a3456] p-4 space-y-3">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="text-xs font-semibold text-white">
            Model thinks the highlighted region is{' '}
            <span className="text-cyan-300">{predictedLabel}</span>
          </div>
          <div className="text-[10px] text-slate-400 mt-0.5 flex items-center gap-2">
            <span className="font-mono text-amber-200">Chunk #{String(sighting.chunk_index).padStart(4, '0')}</span>
            <span>· {Math.round(sighting.confidence * 100)}% confidence</span>
            {siblings.length > 1 && (
              <span className="text-fuchsia-300">· {siblings.length} tags in this frame</span>
            )}
          </div>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setDrawMode((m) => (m === 'redraw_active' ? 'none' : 'redraw_active'))}
            className="px-2 py-1 rounded bg-[#182038] hover:bg-cyan-600/25 text-[10px] text-slate-200 border border-[#2c3759] flex items-center gap-1 cursor-pointer"
          >
            <Crosshair className="w-3 h-3" />
            {sighting.bbox ? 'Redraw Box' : 'Draw Box'}
          </button>
          <button
            type="button"
            onClick={() => onOpenFrameEditor(sighting.chunk_id)}
            className="px-2 py-1 rounded bg-fuchsia-600/20 hover:bg-fuchsia-600/35 text-[10px] text-fuchsia-200 border border-fuchsia-500/40 flex items-center gap-1 cursor-pointer"
          >
            <Scissors className="w-3 h-3" />
            Split / Multi-Char
          </button>
          <button
            type="button"
            onClick={() => onJumpChunk(sighting.chunk_index, sighting.chunk_id)}
            className="px-2 py-1 rounded bg-[#182038] hover:bg-[#232c4a] text-[10px] font-mono text-slate-300 border border-[#2c3759] cursor-pointer"
          >
            Jump #{String(sighting.chunk_index).padStart(4, '0')}
          </button>
        </div>
      </div>

      {/* Side-by-Side Comparison: Highlighted Full Frame + Zoomed Crop vs Predicted Character Ref */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
        <div className="lg:col-span-7">
          <SightingBBoxStage
            imageUrl={mediaUrl.sighting(sighting.id, 'full', cropBust)}
            siblings={siblings}
            activeSightingId={sighting.id}
            drawMode={drawMode}
            maxHeightClass="max-h-[320px]"
            onBoxDrawn={handleBoxDrawn}
            onCancelDraw={() => setDrawMode('none')}
          />
        </div>

        <div className="lg:col-span-5 grid grid-cols-2 gap-2">
          <div className="rounded-lg overflow-hidden bg-black border border-amber-400/40 flex flex-col">
            <img
              src={mediaUrl.sighting(sighting.id, 'crop', cropBust)}
              alt="Detected region"
              className="w-full h-36 object-contain flex-1"
            />
            <div className="px-2 py-1 text-[9px] text-amber-200 bg-[#0d101b] text-center">
              {sighting.has_crop ? 'Triggered Crop' : 'Episode Frame'}
            </div>
          </div>

          <div className="rounded-lg overflow-hidden bg-black border border-cyan-500/40 flex flex-col">
            {predForm?.thumbId ? (
              <img
                src={mediaUrl.characterMedia(predForm.thumbId)}
                alt={predForm.label}
                className="w-full h-36 object-contain flex-1"
              />
            ) : (
              <div className="w-full h-36 flex items-center justify-center text-[10px] text-slate-500">
                No ref image
              </div>
            )}
            <div className="px-2 py-1 text-[9px] text-cyan-200 bg-[#0d101b] text-center truncate">
              {predForm?.label || predictedLabel}
            </div>
          </div>

          {sighting.description && (
            <p className="col-span-2 text-[11px] text-slate-300 bg-[#0e121f] p-2 rounded-lg border border-[#222b47] leading-snug">
              <span className="text-slate-400 font-semibold">Reason: </span>
              {sighting.description}
            </p>
          )}
        </div>
      </div>

      {/* 4-Way Correction Actions */}
      <div className="flex flex-wrap gap-2 pt-1">
        <button
          type="button"
          disabled={busy}
          onClick={() => handleAction('confirm')}
          className="flex-1 min-w-[130px] py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
        >
          <Check className="w-4 h-4" />
          True (Confirm)
        </button>

        <button
          type="button"
          disabled={busy}
          onClick={() => setShowReassign((v) => !v)}
          className={`flex-1 min-w-[140px] py-2 rounded-lg text-xs font-semibold flex items-center justify-center gap-1.5 border cursor-pointer disabled:opacity-50 ${
            showReassign
              ? 'bg-amber-500/30 border-amber-400 text-amber-100'
              : 'bg-amber-600/20 hover:bg-amber-600/35 border-amber-500/45 text-amber-200'
          }`}
        >
          <ArrowRightLeft className="w-3.5 h-3.5" />
          Wrong Character (Reassign)
        </button>

        <button
          type="button"
          disabled={busy}
          onClick={() => onOpenFrameEditor(sighting.chunk_id)}
          className="px-3.5 py-2 rounded-lg bg-fuchsia-600/20 hover:bg-fuchsia-600/35 text-fuchsia-200 border border-fuchsia-500/45 text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Scissors className="w-3.5 h-3.5" />
          Split Multi-Char
        </button>

        <button
          type="button"
          disabled={busy}
          onClick={() => handleAction('reject')}
          className="flex-1 min-w-[130px] py-2 rounded-lg bg-rose-600/80 hover:bg-rose-500 text-white text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
        >
          <XCircle className="w-4 h-4" />
          False (Hallucination)
        </button>
      </div>

      {/* Inline Reassign Picker */}
      {showReassign && (
        <div className="p-2.5 rounded-lg bg-amber-950/30 border border-amber-500/45 flex flex-wrap items-center gap-2">
          <span className="text-[11px] text-amber-200 font-medium shrink-0">Actually this character:</span>
          <select
            value={reassignFormId}
            onChange={(e) => setReassignFormId(e.target.value)}
            className="flex-1 min-w-[200px] px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
          >
            <GroupedFormOptions forms={allForms} />
          </select>
          <button
            type="button"
            disabled={busy || !reassignFormId}
            onClick={() => handleAction('reassign')}
            className="px-3.5 py-1.5 rounded-md bg-amber-500 hover:bg-amber-400 text-black text-xs font-bold cursor-pointer disabled:opacity-50"
          >
            Apply Reassignment
          </button>
        </div>
      )}
    </div>
  )
}
