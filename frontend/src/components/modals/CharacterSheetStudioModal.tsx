import { useEffect, useRef, useState } from 'react'
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Combine,
  Crop,
  Download,
  Grid2x2,
  Loader2,
  Maximize2,
  Plus,
  Settings,
  Sliders,
  Sparkles,
  Square,
  Star,
  Trash2,
  Wand2,
  X,
} from 'lucide-react'
import { api, mediaUrl } from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'
import {
  getNextAlternateLookName,
  type CharacterFormType,
  type ImageModelId,
  type StudioImageModelId,
} from '../../types/videepo'
import { SightingBBoxStage } from './SightingBBoxStage'

const STUDIO_VIEW_OPTIONS: {
  id: 'front' | 'three_quarter' | 'side' | 'back' | 'closeup' | 'top' | 'wide' | 'turnaround_sheet'
  label: string
  hint: string
}[] = [
  { id: 'front', label: 'Front View', hint: 'Orthographic standing front' },
  { id: 'three_quarter', label: '3/4 Hero', hint: 'Dynamic hero silhouette' },
  { id: 'side', label: 'Side Profile', hint: 'Clean side depth profile' },
  { id: 'back', label: 'Back View', hint: 'Rear armor / thrusters' },
  { id: 'closeup', label: 'Face / Detail Close-Up', hint: 'Head, optics, or hull detail' },
  { id: 'top', label: 'Top / Dorsal', hint: 'Overhead silhouette (ships)' },
  { id: 'wide', label: 'Wide Establishing', hint: 'Full set / base architecture' },
  { id: 'turnaround_sheet', label: '3-View Turnaround Grid', hint: 'Wide multi-panel sheet' },
]

function ResilientMediaImg({
  src,
  alt,
  className,
  onClick,
  title,
  compact = false,
  onStale,
}: {
  src: string
  alt: string
  className?: string
  onClick?: () => void
  title?: string
  compact?: boolean
  onStale?: () => void
}) {
  const [status, setStatus] = useState<'loading' | 'loaded' | 'retrying' | 'missing'>('loading')
  const [retryCount, setRetryCount] = useState(0)
  const timerRef = useRef<number | null>(null)

  useEffect(() => {
    setStatus('loading')
    setRetryCount(0)
    return () => {
      if (timerRef.current) window.clearTimeout(timerRef.current)
    }
  }, [src])

  const effectiveSrc = retryCount === 0 ? src : `${src}${src.includes('?') ? '&' : '?'}r=${retryCount}`

  return (
    <div className="relative w-full h-full flex items-center justify-center bg-[#0d1220] overflow-hidden">
      {status !== 'loaded' && (
        <div
          className={`absolute inset-0 flex flex-col items-center justify-center gap-1 bg-[#0e1424] text-slate-400 pointer-events-none select-none z-10 ${
            status === 'missing' ? '' : 'animate-pulse'
          }`}
        >
          {status === 'missing' ? (
            <span className="text-[10px] text-amber-300/80 px-2 text-center">File missing</span>
          ) : (
            <>
              <Loader2 className={`${compact ? 'w-3.5 h-3.5' : 'w-4 h-4'} animate-spin text-cyan-400/70`} />
              {!compact && <span className="text-[10px] text-slate-400">Updating…</span>}
            </>
          )}
        </div>
      )}
      <img
        src={effectiveSrc}
        alt={alt}
        title={title}
        onClick={onClick}
        onLoad={() => setStatus('loaded')}
        onError={() => {
          if (retryCount < 2) {
            setStatus('retrying')
            if (timerRef.current) window.clearTimeout(timerRef.current)
            timerRef.current = window.setTimeout(() => {
              setRetryCount((c) => c + 1)
            }, 1400)
          } else {
            setStatus('missing')
            if (onStale) onStale()
          }
        }}
        className={`${className || ''} ${status === 'loaded' ? 'opacity-100' : 'opacity-0'} transition-opacity duration-200`}
      />
    </div>
  )
}

export function CharacterSheetStudioModal() {
  const formId = useVideepoStore((s) => s.sheetStudioFormId)
  const initialStyleId = useVideepoStore((s) => s.sheetStudioStyleProfileId)
  const setFormId = useVideepoStore((s) => s.setSheetStudioFormId)
  const activeProjectId = useVideepoStore((s) => s.activeProjectId)
  const projects = useVideepoStore((s) => s.projects)
  const chunks = useVideepoStore((s) => s.chunks)
  const jobs = useVideepoStore((s) => s.jobs)
  const health = useVideepoStore((s) => s.health)
  const astraReports = useVideepoStore((s) => s.astraReports)
  const characterBible = useVideepoStore((s) => s.characterBible)
  const refreshCharacters = useVideepoStore((s) => s.refreshCharacters)
  const staleRefreshRef = useRef<number>(0)
  const handleStaleMedia = () => {
    const now = Date.now()
    if (now - staleRefreshRef.current > 2500) {
      staleRefreshRef.current = now
      refreshCharacters()
    }
  }
  const activeSheetJob = jobs.find(
    (j) =>
      (j.status === 'running' || j.status === 'queued') &&
      ['sheet_autopilot', 'sheet_studio', 'scout_shots'].includes(String(j.job_type)),
  )
  const setShowSettingsModal = useVideepoStore((s) => s.setShowSettingsModal)
  const setInspector = useVideepoStore((s) => s.setInspector)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const [showAddFormInline, setShowAddFormInline] = useState(false)
  const [newFormName, setNewFormName] = useState('')
  const [newFormType, setNewFormType] = useState<CharacterFormType>('alternate')
  const [addingFormBusy, setAddingFormBusy] = useState(false)

  const [sourcePickerMode, setSourcePickerMode] = useState<'bank' | 'chunk'>('bank')
  const [selectedSourceMediaId, setSelectedSourceMediaId] = useState<string>('')
  const [selectedSourceChunkId, setSelectedSourceChunkId] = useState<string>('')
  const [styleRefMediaId, setStyleRefMediaId] = useState<string>('')
  const [heroAngle, setHeroAngle] = useState<'front' | 'three_quarter' | 'side' | 'back' | 'closeup' | 'top' | 'wide'>('three_quarter')
  const [modelId, setModelId] = useState<StudioImageModelId>('flux2_dev')
  const [heroCount, setHeroCount] = useState(1)
  const [steps, setSteps] = useState(28)
  const [guidance, setGuidance] = useState(4.0)
  const [seed, setSeed] = useState(7823)
  const [customPrompt, setCustomPrompt] = useState('')

  const [selectedViews, setSelectedViews] = useState<
    ('front' | 'three_quarter' | 'side' | 'back' | 'closeup' | 'top' | 'wide' | 'turnaround_sheet')[]
  >(['front', 'side', 'back', 'closeup'])
  const [includeSourceInStage2, setIncludeSourceInStage2] = useState(false)
  const [busy, setBusy] = useState(false)
  const [deleteReasonForId, setDeleteReasonForId] = useState<string | null>(null)
  const [lightbox, setLightbox] = useState<{ bank: 'source' | 'target'; mediaId: string } | null>(null)
  const [cropChunkOpen, setCropChunkOpen] = useState(false)
  const [cropDraftBox, setCropDraftBox] = useState<[number, number, number, number] | null>(null)
  const [cropAngle, setCropAngle] = useState<'front' | 'three_quarter' | 'side' | 'back' | 'closeup' | 'top' | 'wide'>('back')
  const [savingCrop, setSavingCrop] = useState(false)
  // Target Gallery "Fuse / Kitbash Region" modal state
  const [fuseBaseId, setFuseBaseId] = useState<string | null>(null)
  const [fuseDonorId, setFuseDonorId] = useState<string>('')
  const [fuseDonorBox, setFuseDonorBox] = useState<[number, number, number, number] | null>(null)
  const [fuseBaseBox, setFuseBaseBox] = useState<[number, number, number, number] | null>(null)
  const [fuseLockOutside, setFuseLockOutside] = useState(false)
  const [fuseRegionLabel, setFuseRegionLabel] = useState('back of the head and helmet')
  const [fuseNote, setFuseNote] = useState('')
  const [fuseExtraBaseIds, setFuseExtraBaseIds] = useState<string[]>([])
  const [fuseModelId, setFuseModelId] = useState<StudioImageModelId>('flux2_dev')
  const [fuseBusy, setFuseBusy] = useState(false)
  const [autoPreview, setAutoPreview] = useState<{
    mode_bucket: string
    overarching_directive: string
    hero_prompt: string
    negative_prompt: string
  } | null>(null)

  const styleProfiles = characterBible?.style_profiles || []
  const activeStyleProfileId = characterBible?.active_style_profile_id || undefined
  const [studioStyleId, setStudioStyleId] = useState<string>('')

  useEffect(() => {
    if (!formId) return
    const next = initialStyleId || activeStyleProfileId || ''
    setStudioStyleId(next)
  }, [formId, initialStyleId, activeStyleProfileId])

  const effectiveStudioStyleId =
    (studioStyleId && styleProfiles.some((sp) => sp.id === studioStyleId) ? studioStyleId : undefined) ||
    activeStyleProfileId

  // Default Step 1 Hero Engine to Frontier when available (Nano Banana first, else OpenAI Image, else local FLUX.2)
  const frontierImgCap = health?.frontier?.capabilities.image_edit
  useEffect(() => {
    if (!formId) return
    if (frontierImgCap?.available) {
      const nextModel: StudioImageModelId =
        frontierImgCap.provider === 'openai' ? 'frontier_openai_image' : 'frontier_nano_banana'
      setModelId(nextModel)
      setHeroCount(1)
    } else {
      setModelId('flux2_dev')
      setHeroCount(2)
    }
  }, [formId, frontierImgCap?.available, frontierImgCap?.provider])

  useEffect(() => {
    if (!formId || !activeProjectId) {
      setAutoPreview(null)
      return
    }
    let cancelled = false
    api
      .studioPreviewPrompt(activeProjectId, formId, effectiveStudioStyleId)
      .then((res) => {
        if (!cancelled) setAutoPreview(res)
      })
      .catch(() => {
        if (!cancelled) setAutoPreview(null)
      })
    return () => {
      cancelled = true
    }
  }, [activeProjectId, formId, effectiveStudioStyleId, characterBible])

  let character = null as NonNullable<typeof characterBible>['characters'][number] | null
  let form = null as NonNullable<typeof characterBible>['characters'][number]['forms'][number] | null
  if (formId) {
    for (const c of characterBible?.characters || []) {
      const f = c.forms.find((x) => x.id === formId)
      if (f) {
        character = c
        form = f
        break
      }
    }
  }

  const studioTargetMedia = form
    ? (effectiveStudioStyleId && form.target_media_by_style?.[effectiveStudioStyleId]) ||
      (effectiveStudioStyleId === activeStyleProfileId ? form.target_media : [])
    : []

  const activeLightboxList =
    lightbox && form
      ? lightbox.bank === 'source'
        ? form.source_media
        : studioTargetMedia
      : []
  const activeLightboxIdx = lightbox ? activeLightboxList.findIndex((m) => m.id === lightbox.mediaId) : -1
  const activeLightboxMedia = activeLightboxIdx >= 0 ? activeLightboxList[activeLightboxIdx] : null

  useEffect(() => {
    if (!lightbox) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setLightbox(null)
      } else if (e.key === 'ArrowRight' && activeLightboxList.length > 1) {
        const nextIdx = (Math.max(0, activeLightboxIdx) + 1) % activeLightboxList.length
        setLightbox({ bank: lightbox.bank, mediaId: activeLightboxList[nextIdx].id })
      } else if (e.key === 'ArrowLeft' && activeLightboxList.length > 1) {
        const prevIdx = (Math.max(0, activeLightboxIdx) - 1 + activeLightboxList.length) % activeLightboxList.length
        setLightbox({ bank: lightbox.bank, mediaId: activeLightboxList[prevIdx].id })
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [lightbox, activeLightboxIdx, activeLightboxList])

  if (!formId || !activeProjectId || !character || !form) return null

  const activeStyleName =
    styleProfiles.find((sp) => sp.id === effectiveStudioStyleId)?.name ||
    'Default Target Style'

  const project = projects.find((p) => p.id === activeProjectId)

  const activeStudioJobs = jobs.filter(
    (j) => (j.job_type === 'sheet_studio' || j.job_type === 'astra') && (j.status === 'running' || j.status === 'queued'),
  )
  const runningJob = activeStudioJobs.find((j) => j.status === 'running') || activeStudioJobs[0]
  const latestCritique = astraReports.find(
    (r) => r.form_id === form.id && r.report_type === 'character_architect',
  )

  const effectiveSourceMediaId =
    selectedSourceMediaId || form.primary_source_media?.id || form.source_media[0]?.id || ''
  const effectiveSourceChunkId = selectedSourceChunkId || chunks[0]?.id || ''
  const lockedHero = studioTargetMedia.find((m) => m.is_primary) || studioTargetMedia[0] || null

  const toggleView = (v: (typeof STUDIO_VIEW_OPTIONS)[number]['id']) => {
    setSelectedViews((prev) => (prev.includes(v) ? prev.filter((x) => x !== v) : [...prev, v]))
  }

  const handleGenerateHero = async () => {
    setBusy(true)
    try {
      const payload =
        sourcePickerMode === 'bank' && effectiveSourceMediaId
          ? { source_media_id: effectiveSourceMediaId }
          : effectiveSourceChunkId
            ? { source_chunk_id: effectiveSourceChunkId }
            : {}
      await api.studioGenerateHero(activeProjectId, form.id, {
        ...payload,
        style_ref_media_id: styleRefMediaId || undefined,
        style_profile_id: effectiveStudioStyleId,
        view_angle: heroAngle,
        model_id: modelId,
        prompt: customPrompt.trim() || undefined,
        count: heroCount,
        steps,
        guidance,
        seed,
      })
      const labelMap: Record<StudioImageModelId, string> = {
        flux2_dev: 'local FLUX.2',
        flux2_klein_9b: 'local FLUX.2 Klein 9B',
        qwen_edit_2511: 'local Qwen-Edit',
        frontier_nano_banana: 'Frontier Nano Banana',
        frontier_openai_image: 'Frontier OpenAI Image',
        cloud_fal: 'Cloud fal.ai',
        cloud_replicate: 'Cloud Replicate',
        cloud_wavespeed: 'Cloud WaveSpeedAI',
      }
      pushToast('info', `Queued ${heroCount} ${labelMap[modelId] || modelId} Hero Concept candidate(s)!`)
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setBusy(false)
    }
  }

  const handleGenerateViews = async () => {
    if (!lockedHero || selectedViews.length === 0) return
    setBusy(true)
    try {
      // Step 2 always runs locally on ComfyUI (FLUX.2 or Qwen-Edit) anchored to the locked Hero for $0 API cost!
      const localStage2Model: ImageModelId = modelId === 'qwen_edit_2511' ? 'qwen_edit_2511' : 'flux2_dev'
      await api.studioGenerateViews(activeProjectId, form.id, {
        hero_media_id: lockedHero.id,
        source_media_id: includeSourceInStage2 && effectiveSourceMediaId ? effectiveSourceMediaId : undefined,
        style_profile_id: effectiveStudioStyleId,
        views: selectedViews,
        model_id: localStage2Model,
        prompt: customPrompt.trim() || undefined,
        steps,
        guidance,
        seed,
      })
      pushToast('info', `Queued ${selectedViews.length} local ${localStage2Model === 'flux2_dev' ? 'FLUX.2' : 'Qwen'} cohesive view(s) anchored to Primary Hero!`)
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setBusy(false)
    }
  }

  const handleStitchTarget = async () => {
    setBusy(true)
    try {
      await api.stitchTargetSheet(form.id, effectiveStudioStyleId)
      await refreshCharacters()
      pushToast('success', `Stitched Target Turnaround Sheet (${activeStyleName}) and set as Primary!`)
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setBusy(false)
    }
  }

  const handleAssembleSource = async () => {
    setBusy(true)
    try {
      await api.assembleSourceSheet(form.id)
      await refreshCharacters()
      pushToast('success', 'Assembled Source Reference Sheet (0 GPU cost)!')
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-6xl max-h-[92vh] rounded-2xl bg-[#101422] border border-[#2c3657] shadow-2xl flex flex-col overflow-hidden">
        {/* Header */}
        <div className="px-5 py-3.5 border-b border-[#232b45] bg-[#0c101b] flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-violet-600 to-fuchsia-600 flex items-center justify-center text-white shadow-md shadow-violet-950/60">
              <Wand2 className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-white flex items-center gap-2 flex-wrap">
                <span>Character Sheet Studio — {character.name}</span>
                {styleProfiles.length > 1 ? (
                  <select
                    value={effectiveStudioStyleId || ''}
                    onChange={(e) => {
                      setStudioStyleId(e.target.value)
                      setLightbox(null)
                      setFuseBaseId(null)
                    }}
                    title="Switch which Target Art Style you are authoring sheets for (does not change Project Style)"
                    className="px-2 py-0.5 rounded bg-violet-500/20 border border-violet-400/45 text-violet-100 text-[10px] font-medium cursor-pointer"
                  >
                    {styleProfiles.map((sp) => {
                      const cnt = form.target_media_by_style?.[sp.id]?.length ?? 0
                      return (
                        <option key={sp.id} value={sp.id} className="bg-[#0e1220] text-slate-100">
                          Style: {sp.name} ({cnt})
                        </option>
                      )
                    })}
                  </select>
                ) : (
                  <span className="px-2 py-0.5 rounded bg-violet-500/20 border border-violet-400/40 text-violet-200 text-[10px] font-medium">
                    Style: {activeStyleName}
                  </span>
                )}
              </h2>
              <p className="text-[11px] text-slate-400">
                Select a variation below · Hero Concept (Frontier or Local) → Local Multi-Angle Views → Turnaround Sheet &amp; LoRA Dataset.
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            {runningJob && (
              <div className="flex items-center gap-2 px-3 py-1 rounded-lg bg-violet-500/15 border border-violet-500/40 text-xs text-violet-200">
                <Loader2 className="w-3.5 h-3.5 animate-spin text-violet-300" />
                <span className="max-w-[200px] truncate">{runningJob.stage_label}</span>
                {runningJob.progress_total > 0 && (
                  <span className="font-mono text-[10px]">
                    {runningJob.progress_current}/{runningJob.progress_total}
                  </span>
                )}
                <button
                  onClick={() => api.stopAllJobs(activeProjectId, 'sheet_studio')}
                  className="px-1.5 py-0.5 rounded bg-rose-600/80 hover:bg-rose-500 text-white text-[10px] flex items-center gap-0.5 cursor-pointer"
                >
                  <Square className="w-2.5 h-2.5 fill-current" />
                  Stop
                </button>
              </div>
            )}
            <button
              onClick={() => setFormId(null)}
              className="p-1.5 rounded-lg bg-[#191f33] hover:bg-[#232b45] text-slate-300 cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Form / Variation Switcher Bar */}
        <div className="px-5 py-2 border-b border-[#20273f] bg-[#0e1220] flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            {character.forms.map((f) => {
              const isCurrent = f.id === form.id
              return (
                <button
                  key={f.id}
                  type="button"
                  onClick={() => {
                    if (f.id === form.id) return
                    setFormId(f.id, effectiveStudioStyleId || null)
                    setSelectedSourceMediaId('')
                    setCustomPrompt('')
                    setLightbox(null)
                    setCropChunkOpen(false)
                    setFuseBaseId(null)
                  }}
                  className={`px-2.5 py-1 rounded-lg text-xs font-medium border flex items-center gap-1.5 cursor-pointer transition-colors ${
                    isCurrent
                      ? 'bg-violet-600/30 border-violet-400/70 text-white shadow-sm'
                      : 'bg-[#14192a] border-[#252e4a] text-slate-300 hover:border-violet-400/40 hover:text-white'
                  }`}
                >
                  <span>{f.name}</span>
                  <span className="text-[10px] font-mono text-slate-400">
                    Tgt {f.target_media.length}
                    {f.chunk_count > 0 ? ` · ${f.chunk_count}c` : ''}
                  </span>
                </button>
              )
            })}

            {!showAddFormInline ? (
              <button
                type="button"
                onClick={() => {
                  setShowAddFormInline(true)
                  setNewFormName(getNextAlternateLookName(character.forms))
                  setNewFormType('alternate')
                }}
                className="px-2 py-1 rounded-lg bg-[#14192a] hover:bg-[#1e2640] border border-dashed border-[#334066] text-[11px] text-slate-300 hover:text-cyan-200 flex items-center gap-1 cursor-pointer"
              >
                <Plus className="w-3 h-3" />
                Add Look
              </button>
            ) : (
              <form
                onSubmit={async (e) => {
                  e.preventDefault()
                  const nm = newFormName.trim()
                  if (!nm) return
                  setAddingFormBusy(true)
                  try {
                    const created = await api.createCharacterForm(character.id, {
                      name: nm,
                      form_type: newFormType,
                      add_to_active_cast: true,
                    })
                    await refreshCharacters()
                    setShowAddFormInline(false)
                    setNewFormName('')
                    if (created?.id) {
                      setFormId(created.id)
                      setSelectedSourceMediaId('')
                    }
                    pushToast('success', `Added "${nm}" variation to ${character.name}`)
                  } catch (err: any) {
                    pushToast('error', err.message || 'Failed to add variation')
                  } finally {
                    setAddingFormBusy(false)
                  }
                }}
                className="flex items-center gap-1.5 bg-[#0b0e17] border border-cyan-500/40 rounded-lg px-2 py-0.5"
              >
                <input
                  autoFocus
                  value={newFormName}
                  onChange={(e) => setNewFormName(e.target.value)}
                  placeholder="e.g. Alternate (1)"
                  className="w-32 bg-transparent text-xs text-white focus:outline-none"
                />
                <select
                  value={newFormType}
                  onChange={(e) => setNewFormType(e.target.value as CharacterFormType)}
                  className="bg-[#14192a] border border-[#2b3556] rounded px-1 py-0.5 text-[10px] text-slate-200"
                >
                  <option value="alternate">Alternate</option>
                  <option value="primary">Primary</option>
                  <option value="creature">Creature / Organic</option>
                  <option value="transformation">Transition / Morph</option>
                  <option value="variant">Variant</option>
                  <option value="accessory">Accessory</option>
                </select>
                <button
                  type="submit"
                  disabled={addingFormBusy || !newFormName.trim()}
                  className="px-2 py-0.5 rounded bg-cyan-600 hover:bg-cyan-500 text-[10px] font-semibold text-white cursor-pointer disabled:opacity-40"
                >
                  Add
                </button>
                <button
                  type="button"
                  onClick={() => setShowAddFormInline(false)}
                  className="text-slate-400 hover:text-white cursor-pointer"
                >
                  <X className="w-3 h-3" />
                </button>
              </form>
            )}
          </div>

          <button
            type="button"
            onClick={() => {
              const targetId = form.id
              setFormId(null)
              setInspector({ kind: 'character_form', formId: targetId })
            }}
            title="Open this variation in the Right Inspector to edit descriptions, Source Art Style DNA, or train a LoRA"
            className="px-2.5 py-1 rounded-lg bg-[#161c2e] hover:bg-[#202944] border border-[#2a3454] text-[11px] text-slate-300 hover:text-white flex items-center gap-1.5 cursor-pointer shrink-0"
          >
            <Sliders className="w-3 h-3 text-violet-400" />
            Edit Form Details / LoRA
          </button>
        </div>

        {/* Main 2-Column Studio Body */}
        <div className="flex-1 overflow-y-auto p-5 grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Left Controls: Unified Step 1 (Engine + Prompt + Source) + Step 2 */}
          <div className="lg:col-span-5 space-y-4">
            {/* STAGE 1: Hero Concept (Engine + Prompt + Source Selection unified) */}
            <div className="p-3.5 rounded-xl bg-[#151a2b] border border-cyan-500/40 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <span className="text-xs font-semibold text-cyan-200 block">
                    Step 1 · Generate Hero Concept Anchor
                  </span>
                  <span className="text-[10px] text-slate-400">
                    {modelId.startsWith('frontier_')
                      ? 'Frontier Hero → Local Step 2 Views'
                      : 'Local ComfyUI Hero Engine'}{' '}
                    · Series: {project?.series_name || character.series_name}
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  {!health?.frontier?.strict_local_only && !health?.frontier?.capabilities.image_edit.available && (
                    <button
                      type="button"
                      onClick={() => setShowSettingsModal(true, 'providers')}
                      className="px-2 py-0.5 rounded bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-300 border border-cyan-500/35 text-[10px] flex items-center gap-1 cursor-pointer"
                    >
                      <Settings className="w-3 h-3" />
                      Enable Frontier
                    </button>
                  )}
                  <button
                    disabled={busy || form.source_media.length === 0}
                    onClick={handleAssembleSource}
                    className="px-2 py-0.5 rounded bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-200 border border-cyan-500/35 text-[10px] flex items-center gap-1 cursor-pointer disabled:opacity-40"
                  >
                    <Grid2x2 className="w-3 h-3" />
                    Stitch Source Sheet
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[10px] text-slate-400 mb-1">Step 1 Hero Engine</label>
                  <select
                    value={modelId}
                    onChange={(e) => {
                      const next = e.target.value as StudioImageModelId
                      setModelId(next)
                      if (next.startsWith('frontier_') && heroCount > 1) {
                        setHeroCount(1)
                      }
                    }}
                    className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2b3454] text-xs text-white"
                  >
                    {health?.frontier?.providers.google.available && (
                      <option value="frontier_nano_banana">✦ Frontier: Nano Banana (Default)</option>
                    )}
                    {health?.frontier?.providers.openai.mode === 'api_key' &&
                      health?.frontier?.providers.openai.available && (
                        <option value="frontier_openai_image">✦ Frontier: OpenAI Image API</option>
                      )}
                    <option value="flux2_dev">
                      Local: FLUX.2 [dev]{!frontierImgCap?.available ? ' (Default)' : ''}
                    </option>
                    <option value="qwen_edit_2511">Local: Qwen-Image-Edit-2511</option>
                  </select>
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  <div>
                    <label className="block text-[10px] text-slate-400 mb-1">Steps</label>
                    <input
                      type="number"
                      min={10}
                      max={50}
                      value={steps}
                      onChange={(e) => setSteps(Number(e.target.value))}
                      className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2b3454] text-xs font-mono text-white"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-400 mb-1">Seed</label>
                    <input
                      type="number"
                      value={seed}
                      onChange={(e) => setSeed(Number(e.target.value))}
                      className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2b3454] text-xs font-mono text-white"
                    />
                  </div>
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <label className="block text-[10px] text-slate-400">
                    Optional Custom Prompt Override (leave blank for Auto-Prompt)
                  </label>
                  {autoPreview && (
                    <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/35 text-emerald-200 text-[9px] font-medium shrink-0">
                      {autoPreview.mode_bucket === 'creature_look'
                        ? 'Auto: Creature Look · VFX Studio'
                        : autoPreview.mode_bucket === 'primary_look'
                          ? 'Auto: Primary Look · VFX Studio'
                          : `Auto: ${autoPreview.mode_bucket} · VFX Studio`}
                    </span>
                  )}
                </div>
                {autoPreview && !customPrompt.trim() && (
                  <div className="p-2 rounded bg-[#0b101d] border border-emerald-500/25 text-[10px] text-slate-300 leading-snug max-h-24 overflow-y-auto">
                    <span className="text-emerald-300 font-semibold">Live Auto-Prompt (prop-free): </span>
                    {autoPreview.hero_prompt}
                  </div>
                )}
                <textarea
                  rows={2}
                  value={customPrompt}
                  onChange={(e) => setCustomPrompt(e.target.value)}
                  placeholder="Leave blank to use the automated prop-free studio prompt shown above..."
                  className="w-full p-2 rounded bg-[#0c0f18] border border-[#2b3454] text-[11px] text-slate-200 resize-y"
                />
              </div>

              <div className="border-t border-[#232d4a] pt-2.5 space-y-2.5">
                <div className="flex gap-1.5">
                  <button
                    onClick={() => setSourcePickerMode('bank')}
                    className={`flex-1 py-1 rounded text-[11px] cursor-pointer border ${
                      sourcePickerMode === 'bank'
                        ? 'bg-cyan-600/25 border-cyan-500/45 text-cyan-100'
                        : 'bg-[#0d101b] border-[#252e4a] text-slate-400'
                    }`}
                  >
                    Source Bank ({form.source_media.length})
                  </button>
                  <button
                    onClick={() => setSourcePickerMode('chunk')}
                    className={`flex-1 py-1 rounded text-[11px] cursor-pointer border ${
                      sourcePickerMode === 'chunk'
                        ? 'bg-cyan-600/25 border-cyan-500/45 text-cyan-100'
                        : 'bg-[#0d101b] border-[#252e4a] text-slate-400'
                    }`}
                  >
                    Pick Any Episode Chunk
                  </button>
                </div>

              {sourcePickerMode === 'bank' ? (
                form.source_media.length === 0 ? (
                  <div className="p-3 rounded bg-[#0c0f18] border border-dashed border-[#2b3454] text-[11px] text-slate-400">
                    No Source Bank frames yet — switch to "Pick Any Episode Chunk" or capture frames in the Inspector.
                  </div>
                ) : (
                  <div className="flex gap-2 overflow-x-auto pb-1">
                    {form.source_media.map((m) => {
                      const active = m.id === effectiveSourceMediaId
                      return (
                        <div
                          key={m.id}
                          className={`shrink-0 w-24 rounded-lg overflow-hidden border bg-[#0b0e17] flex flex-col ${
                            active ? 'border-cyan-400 ring-2 ring-cyan-400/40' : 'border-[#293354] opacity-85 hover:opacity-100'
                          }`}
                        >
                          <div
                            onClick={() => setSelectedSourceMediaId(m.id)}
                            onDoubleClick={() => setLightbox({ bank: 'source', mediaId: m.id })}
                            title="Click to select as source · Double-click or use expand icon to view full size"
                            className="group relative w-full h-20 cursor-pointer bg-black"
                          >
                            <ResilientMediaImg
                              src={mediaUrl.characterMedia(m.id)}
                              alt={m.view_angle}
                              compact
                              onStale={handleStaleMedia}
                              className="w-full h-full object-cover"
                            />
                            <div className="absolute top-1 right-1 flex gap-0.5 opacity-0 group-hover:opacity-100 transition-opacity">
                              <button
                                type="button"
                                title="Expand full-size preview"
                                onClick={(e) => {
                                  e.stopPropagation()
                                  setLightbox({ bank: 'source', mediaId: m.id })
                                }}
                                className="p-1 rounded bg-black/80 text-slate-200 hover:text-cyan-300 cursor-pointer"
                              >
                                <Maximize2 className="w-3 h-3" />
                              </button>
                              <button
                                type="button"
                                title="Delete from Source Bank"
                                onClick={async (e) => {
                                  e.stopPropagation()
                                  try {
                                    await api.deleteCharacterMedia(m.id)
                                    if (selectedSourceMediaId === m.id) setSelectedSourceMediaId('')
                                    await refreshCharacters()
                                    pushToast('info', 'Removed image from Source Bank')
                                  } catch (err: any) {
                                    pushToast('error', err.message || 'Failed to delete source image')
                                  }
                                }}
                                className="p-1 rounded bg-black/80 text-slate-200 hover:text-rose-400 cursor-pointer"
                              >
                                <Trash2 className="w-3 h-3" />
                              </button>
                            </div>
                          </div>
                          <select
                            value={m.view_angle}
                            title="Re-label this Source Bank image's angle"
                            onChange={async (e) => {
                              try {
                                await api.patchCharacterMedia(m.id, { view_angle: e.target.value as any })
                                await refreshCharacters()
                              } catch (err: any) {
                                pushToast('error', err.message)
                              }
                            }}
                            className="w-full bg-[#111626] border-t border-[#222a44] px-1 py-0.5 text-[9px] text-cyan-200 cursor-pointer"
                          >
                            <option value="front">Front</option>
                            <option value="three_quarter">3/4 Hero</option>
                            <option value="side">Side</option>
                            <option value="back">Back</option>
                            <option value="closeup">Close-Up</option>
                            <option value="top">Top</option>
                            <option value="wide">Wide</option>
                            <option value="turnaround_sheet">Sheet</option>
                            <option value="action">Action</option>
                          </select>
                        </div>
                      )
                    })}
                  </div>
                )
              ) : (
                <div className="space-y-2">
                  <div className="flex items-center gap-2">
                    <select
                      value={effectiveSourceChunkId}
                      onChange={(e) => setSelectedSourceChunkId(e.target.value)}
                      className="flex-1 px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2b3454] text-xs font-mono text-white"
                    >
                      {chunks.map((c) => (
                        <option key={c.id} value={c.id}>
                          Chunk #{String(c.chunk_index).padStart(4, '0')} · Scene {c.scene_index}
                        </option>
                      ))}
                    </select>
                    {effectiveSourceChunkId && (
                      <img
                        src={mediaUrl.chunkKeyframe(effectiveSourceChunkId)}
                        alt="Chunk preview"
                        onClick={() => {
                          setCropDraftBox(null)
                          setCropAngle(heroAngle)
                          setCropChunkOpen(true)
                        }}
                        title="Click to crop & tag a specific character region from this frame"
                        className="w-14 h-10 rounded object-cover border border-[#2b3454] hover:border-cyan-400 cursor-pointer"
                      />
                    )}
                  </div>
                  {effectiveSourceChunkId && (
                    <button
                      type="button"
                      onClick={() => {
                        setCropDraftBox(null)
                        setCropAngle(heroAngle)
                        setCropChunkOpen(true)
                      }}
                      className="w-full py-1.5 px-2.5 rounded-lg bg-cyan-600/15 hover:bg-cyan-600/30 border border-cyan-500/40 text-cyan-100 text-[11px] font-medium flex items-center justify-center gap-1.5 cursor-pointer"
                    >
                      <Crop className="w-3.5 h-3.5 text-cyan-300" />
                      Crop &amp; Tag Region of Chunk Frame → Source Bank (Isolate Character)
                    </button>
                  )}
                </div>
              )}

              {/* Optional Material/Aesthetic Style Reference from Existing Master Sheets */}
              {(() => {
                const styleRefOptions = (characterBible?.characters || []).flatMap((c) =>
                  c.forms
                    .filter((f) => f.id !== form.id && f.primary_target_media)
                    .map((f) => ({
                      mediaId: f.primary_target_media!.id,
                      label: `${c.name} — ${f.name}${f.primary_target_media!.is_sheet ? ' (Master Sheet)' : ''}`,
                    })),
                )
                if (styleRefOptions.length === 0) return null
                return (
                  <div className="space-y-1">
                    <label className="block text-[10px] text-cyan-200">
                      Optional Material / Aesthetic Reference (copy finish &amp; lighting only, keep image 1 species)
                    </label>
                    <select
                      value={styleRefMediaId}
                      onChange={(e) => setStyleRefMediaId(e.target.value)}
                      className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2b3454] text-[11px] text-slate-200"
                    >
                      <option value="">None (prompt-only aesthetic)</option>
                      {styleRefOptions.map((opt) => (
                        <option key={opt.mediaId} value={opt.mediaId}>
                          Match aesthetic of: {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>
                )
              })()}

              <div className="flex flex-wrap items-center gap-2">
                <div className="flex items-center gap-1.5 text-[11px] text-slate-300">
                  <span>Angle:</span>
                  <select
                    value={heroAngle}
                    onChange={(e) => setHeroAngle(e.target.value as any)}
                    className="px-2 py-1 rounded bg-[#0c0f18] border border-[#2b3454] text-xs text-white"
                  >
                    <option value="three_quarter">3/4 Hero</option>
                    <option value="front">Front View</option>
                    <option value="side">Side Profile</option>
                    <option value="back">Back View</option>
                    <option value="closeup">Close-Up</option>
                    <option value="top">Top / Dorsal</option>
                    <option value="wide">Wide</option>
                  </select>
                </div>
                <div className="flex items-center gap-1.5 text-[11px] text-slate-300">
                  <span>Vars:</span>
                  <select
                    value={heroCount}
                    onChange={(e) => setHeroCount(Number(e.target.value))}
                    className="px-2 py-1 rounded bg-[#0c0f18] border border-[#2b3454] text-xs text-white"
                  >
                    <option value={1}>1</option>
                    <option value={2}>2</option>
                    <option value={3}>3</option>
                    <option value={4}>4</option>
                  </select>
                </div>
                <button
                  disabled={busy}
                  onClick={handleGenerateHero}
                  className="flex-1 min-w-[160px] py-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  Generate Hero Candidates
                </button>
              </div>
              </div>
            </div>

            {/* STAGE 2: Cohesive Multi-Angle Views */}
            <div className="p-3.5 rounded-xl bg-[#151a2b] border border-violet-500/40 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-violet-200">
                  Step 2 · Generate Cohesive Multi-Angle Views
                </span>
                {lockedHero ? (
                  <span className="text-[10px] text-amber-300 flex items-center gap-1">
                    <Star className="w-3 h-3 fill-current" />
                    Hero Locked
                  </span>
                ) : (
                  <span className="text-[10px] text-slate-500">Generate or pick Hero first</span>
                )}
              </div>

              <div className="grid grid-cols-2 gap-1.5">
                {STUDIO_VIEW_OPTIONS.map((v) => {
                  const on = selectedViews.includes(v.id)
                  return (
                    <button
                      key={v.id}
                      onClick={() => toggleView(v.id)}
                      className={`p-2 rounded-lg border text-left transition-colors cursor-pointer ${
                        on
                          ? 'bg-violet-600/25 border-violet-400/60 text-violet-100'
                          : 'bg-[#0d101b] border-[#252d47] text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      <div className="flex items-center justify-between text-[11px] font-medium">
                        <span>{v.label}</span>
                        {on && <Check className="w-3 h-3 text-violet-300" />}
                      </div>
                      <div className="text-[9px] text-slate-400 mt-0.5">{v.hint}</div>
                    </button>
                  )
                })}
              </div>

              <label className="flex items-center gap-2 text-[11px] text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={includeSourceInStage2}
                  onChange={(e) => setIncludeSourceInStage2(e.target.checked)}
                  className="accent-violet-500"
                />
                Also guide silhouette with selected Source Bank reference
              </label>

              <button
                disabled={busy || !lockedHero || selectedViews.length === 0}
                onClick={handleGenerateViews}
                className="w-full py-2 rounded-lg bg-gradient-to-r from-violet-600 to-fuchsia-600 hover:from-violet-500 hover:to-fuchsia-500 text-white text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-40"
              >
                <Wand2 className="w-3.5 h-3.5" />
                Generate {selectedViews.length} Cohesive View(s)
              </button>
            </div>
          </div>

          {/* Right Gallery: Target Style Bank & Stitch/Export */}
          <div className="lg:col-span-7 flex flex-col gap-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-xs font-semibold text-white flex items-center gap-2">
                  <span>Target Style Bank Gallery — {activeStyleName} ({studioTargetMedia.length})</span>
                  {activeSheetJob && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-cyan-500/15 border border-cyan-400/35 text-[10px] font-medium text-cyan-200">
                      <Loader2 className="w-2.5 h-2.5 animate-spin" />
                      <span>{activeSheetJob.stage_label || 'Auto-Build updating…'}</span>
                    </span>
                  )}
                </h3>
                <p className="text-[10px] text-slate-400">
                  Click the star on your favorite Hero Concept to lock it for Step 2 multi-angle generation.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  disabled={
                    busy ||
                    !(health?.frontier?.capabilities.vision_director.available ?? health?.astra?.available) ||
                    form.target_media.length === 0
                  }
                  onClick={async () => {
                    setBusy(true)
                    try {
                      await api.astraCharacterArchitect(activeProjectId, {
                        form_id: form.id,
                        mode: 'critique_and_caption',
                        apply_descriptions: true,
                      })
                      pushToast('info', 'Queued Frontier Director to critique sheet consistency & author LoRA captions!')
                    } catch (err: any) {
                      pushToast('error', err.message)
                    } finally {
                      setBusy(false)
                    }
                  }}
                  title="Checks multi-angle consistency and saves upgraded captions for Export LoRA ZIP"
                  className="px-2.5 py-1.5 rounded-lg bg-fuchsia-600/25 hover:bg-fuchsia-600/40 text-fuchsia-200 border border-fuchsia-500/45 text-xs font-medium flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  Critique & Caption
                </button>
                {!health?.frontier?.strict_local_only && (
                  <button
                    disabled={
                      busy ||
                      !(health?.frontier?.capabilities.vision_director.available ?? health?.astra?.available) ||
                      form.target_media.length === 0
                    }
                    onClick={async () => {
                      setBusy(true)
                      try {
                        const res = await api.distillFrontierStyle(activeProjectId, {
                          form_ids: [form.id],
                          profile_name: `${character.name} Distilled Studio DNA`,
                          activate: false,
                        })
                        await refreshCharacters()
                        pushToast('success', `Distilled positive-only Style Profile "${res.style_profile.name}" from approved Target Gallery!`)
                      } catch (err: any) {
                        pushToast('error', err.message)
                      } finally {
                        setBusy(false)
                      }
                    }}
                    title="Distills a positive-only Target Style Profile for local FLUX.2/LTX/Wan from your approved Target renders"
                    className="px-2.5 py-1.5 rounded-lg bg-cyan-600/20 hover:bg-cyan-600/35 text-cyan-200 border border-cyan-500/40 text-xs font-medium flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
                  >
                    <Wand2 className="w-3.5 h-3.5" />
                    Distill Style DNA
                  </button>
                )}
                <button
                  disabled={busy || studioTargetMedia.length === 0}
                  onClick={handleStitchTarget}
                  className="px-3 py-1.5 rounded-lg bg-violet-500/20 hover:bg-violet-500/30 text-violet-200 border border-violet-500/40 text-xs font-medium flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
                >
                  <Grid2x2 className="w-3.5 h-3.5" />
                  Stitch Turnaround Sheet
                </button>
                <a
                  href={studioTargetMedia.length > 0 ? mediaUrl.loraDatasetExport(form.id) : undefined}
                  className={`px-3 py-1.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 ${
                    studioTargetMedia.length > 0
                      ? 'bg-amber-500/15 hover:bg-amber-500/25 border-amber-500/40 text-amber-200 cursor-pointer'
                      : 'bg-[#141929] border-[#252d47] text-slate-500 pointer-events-none'
                  }`}
                >
                  <Download className="w-3.5 h-3.5" />
                  Export LoRA ZIP
                </a>
              </div>
            </div>

            {latestCritique?.payload?.sheet_critique && (
              <div className="p-3 rounded-xl bg-[#1a132a] border border-fuchsia-500/35 text-[11px] space-y-1">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-fuchsia-200 flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5 text-fuchsia-400" />
                    GPT-6.3 Astra Sheet Critique & LoRA Captions Saved
                  </span>
                  <span className="px-2 py-0.5 rounded bg-black/50 font-mono text-fuchsia-200 text-[10px]">
                    Consistency: {latestCritique.payload.consistency_score ?? '?'}/10
                  </span>
                </div>
                <p className="text-slate-300 leading-snug">{latestCritique.payload.sheet_critique}</p>
                {Array.isArray(latestCritique.payload.weak_angles) && latestCritique.payload.weak_angles.length > 0 && (
                  <div className="text-[10px] text-amber-300">
                    Angles to refine: {latestCritique.payload.weak_angles.join(', ')}
                  </div>
                )}
              </div>
            )}

            {studioTargetMedia.length === 0 ? (
              <div className="flex-1 min-h-[320px] rounded-xl border border-dashed border-[#2b3454] bg-[#0c0f18] flex flex-col items-center justify-center gap-2 p-6 text-center">
                <Wand2 className="w-8 h-8 text-violet-400/60" />
                <div className="text-xs font-medium text-slate-300">
                  No "{activeStyleName}" views generated yet
                </div>
                <p className="text-[11px] text-slate-500 max-w-sm">
                  Start with Step 1 on the left to generate Hero Concept candidates in "{activeStyleName}" from your shared Source Reference Bank.
                </p>
              </div>
            ) : (
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                {studioTargetMedia.map((m) => (
                  <div
                    key={m.id}
                    className={`group relative rounded-xl overflow-hidden border bg-[#0b0d14] flex flex-col ${
                      m.is_primary
                        ? 'border-amber-400 ring-2 ring-amber-400/35'
                        : 'border-[#27314f] hover:border-violet-400/50'
                    }`}
                  >
                    <div className="relative h-44 bg-black flex items-center justify-center">
                      <ResilientMediaImg
                        src={mediaUrl.characterMedia(m.id)}
                        alt={m.view_angle}
                        onClick={() => setLightbox({ bank: 'target', mediaId: m.id })}
                        title="Click to expand full-size preview"
                        onStale={handleStaleMedia}
                        className="w-full h-full object-contain cursor-zoom-in"
                      />
                      <div className="absolute top-1.5 left-1.5 flex gap-1">
                        {m.is_primary && (
                          <span className="px-1.5 py-0.5 rounded bg-amber-400 text-black font-bold text-[9px] flex items-center gap-0.5">
                            <Star className="w-2.5 h-2.5 fill-current" />
                            Primary Hero
                          </span>
                        )}
                        {m.is_sheet && (
                          <span className="px-1.5 py-0.5 rounded bg-violet-600/90 text-white text-[9px]">
                            Turnaround
                          </span>
                        )}
                        {m.origin === 'studio_frontier' && (
                          <span className="px-1.5 py-0.5 rounded bg-cyan-500/90 text-slate-950 font-semibold text-[9px]">
                            ✦ Frontier
                          </span>
                        )}
                        {(m.origin_model || '').includes('+lora:') && (
                          <span
                            title={`Generated with LoRA: ${(m.origin_model || '').split('+lora:')[1]}`}
                            className="px-1.5 py-0.5 rounded bg-emerald-500/90 text-slate-950 font-semibold text-[9px]"
                          >
                            ✦ LoRA
                          </span>
                        )}
                      </div>
                      <div className="absolute top-1.5 right-1.5 flex gap-1">
                        {form.target_media.length +
                          form.source_media.length +
                          character.forms
                            .filter((sf) => sf.id !== form.id)
                            .reduce((acc, sf) => acc + sf.target_media.length, 0) >=
                          2 && (
                          <button
                            title="Fuse / Kitbash a liked region from another gallery image (or sibling variation) onto this base image"
                            onClick={() => {
                              setFuseBaseId(m.id)
                              const sameAngleOther = form.target_media.find(
                                (x) => x.id !== m.id && x.view_angle === m.view_angle,
                              )
                              const siblingFirst = character.forms
                                .filter((sf) => sf.id !== form.id)
                                .flatMap((sf) => sf.target_media)
                                .find((x) => !x.is_sheet)
                              const anyOther =
                                sameAngleOther ||
                                form.target_media.find((x) => x.id !== m.id) ||
                                siblingFirst ||
                                form.source_media[0]
                              setFuseDonorId(anyOther?.id || '')
                              setFuseDonorBox(null)
                              setFuseBaseBox(null)
                              setFuseLockOutside(false)
                              setFuseExtraBaseIds([])
                              setFuseRegionLabel(
                                m.view_angle === 'back' ? 'back of the head and helmet' : 'head and face',
                              )
                              setFuseNote('')
                              setFuseModelId('flux2_dev')
                            }}
                            className="p-1.5 rounded-md bg-black/80 text-slate-200 hover:text-cyan-300 border border-white/15 cursor-pointer"
                          >
                            <Combine className="w-3.5 h-3.5" />
                          </button>
                        )}
                        {!m.is_primary && (
                          <button
                            title="Lock as Primary Hero Anchor"
                            onClick={async () => {
                              await api.patchCharacterMedia(m.id, { is_primary: true })
                              await refreshCharacters()
                            }}
                            className="p-1.5 rounded-md bg-black/80 text-slate-200 hover:text-amber-300 border border-white/15 cursor-pointer"
                          >
                            <Star className="w-3.5 h-3.5" />
                          </button>
                        )}
                        <button
                          title="Delete view (optional 1-tap Taste Memory reason)"
                          onClick={() => setDeleteReasonForId((cur) => (cur === m.id ? null : m.id))}
                          className="p-1.5 rounded-md bg-black/80 text-slate-300 hover:text-rose-300 border border-white/15 cursor-pointer"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                      {deleteReasonForId === m.id && (
                        <div
                          onClick={(e) => e.stopPropagation()}
                          className="absolute inset-x-1 bottom-1 z-20 rounded-lg bg-[#0c101d]/95 border border-rose-500/50 p-1.5 shadow-xl space-y-1"
                        >
                          <div className="flex items-center justify-between text-[9px] text-rose-200 font-semibold px-0.5">
                            <span>Why delete? (Teaches Local Model)</span>
                            <button
                              onClick={() => setDeleteReasonForId(null)}
                              className="text-slate-400 hover:text-white cursor-pointer"
                            >
                              ✕
                            </button>
                          </div>
                          <div className="flex flex-wrap gap-1">
                            {(
                              [
                                ['hunched_posture', 'Hunched'],
                                ['too_bulky', 'Too Bulky'],
                                ['wrong_face', 'Wrong Face'],
                                ['too_realistic', 'Too Realistic'],
                                ['wrong_angle', 'Wrong Angle'],
                                ['artifacts_ghosting', 'Artifacts'],
                                ['', 'Just Delete'],
                              ] as const
                            ).map(([tag, lbl]) => (
                              <button
                                key={tag || 'plain'}
                                onClick={async () => {
                                  setDeleteReasonForId(null)
                                  await api.deleteCharacterMedia(m.id, tag || undefined)
                                  if (tag) {
                                    pushToast('success', `Deleted & saved Taste Memory rule (${lbl}) + DPO pair`)
                                  }
                                  await refreshCharacters()
                                }}
                                className={`px-1.5 py-0.5 rounded text-[9px] font-medium cursor-pointer border ${
                                  tag
                                    ? 'bg-rose-500/20 hover:bg-rose-500/35 text-rose-100 border-rose-400/35'
                                    : 'bg-slate-700/50 hover:bg-slate-700 text-slate-200 border-slate-500/30'
                                }`}
                              >
                                {lbl}
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                    <div className="px-2 py-1.5 bg-[#131829] border-t border-[#222a44] flex items-center justify-between gap-1.5 text-[10px]">
                      <select
                        value={m.view_angle}
                        title="Re-label this view's angle tag"
                        onChange={async (e) => {
                          const nextAngle = e.target.value as any
                          try {
                            await api.patchCharacterMedia(m.id, { view_angle: nextAngle })
                            await refreshCharacters()
                          } catch (err: any) {
                            pushToast('error', err.message)
                          }
                        }}
                        className="bg-[#0c101b] border border-[#293352] rounded px-1.5 py-0.5 text-[10px] font-medium text-violet-200 cursor-pointer"
                      >
                        <option value="front">Front</option>
                        <option value="three_quarter">Three Quarter</option>
                        <option value="side">Side</option>
                        <option value="back">Back</option>
                        <option value="closeup">Close-Up</option>
                        <option value="top">Top</option>
                        <option value="wide">Wide</option>
                        <option value="turnaround_sheet">Turnaround Sheet</option>
                        <option value="action">Action</option>
                      </select>
                      <span className="text-slate-500 truncate" title={m.origin_model || m.origin}>
                        {m.origin === 'studio_frontier' ? m.origin_model || 'Frontier' : m.origin.replace('_', ' ')}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Manual Bounding-Box Crop & Tag Overlay for isolating a character from crowded chunk frames */}
      {cropChunkOpen && effectiveSourceChunkId && (
        <div
          onClick={() => setCropChunkOpen(false)}
          className="fixed inset-0 z-[70] bg-black/88 backdrop-blur-sm flex items-center justify-center p-5"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-4xl rounded-2xl bg-[#101422] border border-cyan-500/45 shadow-2xl overflow-hidden flex flex-col"
          >
            <div className="px-4 py-3 border-b border-[#232b45] bg-[#0c101b] flex items-center justify-between gap-3">
              <div>
                <h3 className="text-xs font-semibold text-white flex items-center gap-1.5">
                  <Crop className="w-4 h-4 text-cyan-400" />
                  Crop &amp; Tag Source Region — {character.name} ({form.name})
                </h3>
                <p className="text-[10px] text-slate-400 mt-0.5">
                  Drag a tight box around only {character.name} to exclude background characters (prevents hallucinations in Nano Banana &amp; FLUX.2).
                </p>
              </div>
              <button
                type="button"
                onClick={() => setCropChunkOpen(false)}
                className="p-1.5 rounded-lg bg-[#191f33] hover:bg-[#232b45] text-slate-300 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="p-4 bg-[#0a0d16]">
              <SightingBBoxStage
                imageUrl={mediaUrl.chunkKeyframe(effectiveSourceChunkId)}
                siblings={[]}
                activeSightingId={null}
                drawMode="add_new"
                draftBox={cropDraftBox}
                maxHeightClass="max-h-[58vh]"
                onBoxDrawn={(bbox) => setCropDraftBox(bbox)}
              />
            </div>

            <div className="px-4 py-3 border-t border-[#232b45] bg-[#0c101b] flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2 text-xs">
                <span className="text-slate-400">Tag Angle:</span>
                <select
                  value={cropAngle}
                  onChange={(e) => setCropAngle(e.target.value as any)}
                  className="px-2 py-1 rounded bg-[#141a2c] border border-[#2d385a] text-xs text-white"
                >
                  <option value="front">Front View</option>
                  <option value="three_quarter">3/4 Hero</option>
                  <option value="side">Side Profile</option>
                  <option value="back">Back View</option>
                  <option value="closeup">Close-Up</option>
                  <option value="top">Top / Dorsal</option>
                  <option value="wide">Wide</option>
                </select>
                {cropDraftBox ? (
                  <span className="text-[10px] font-mono text-emerald-300">
                    Box locked [{cropDraftBox.join(', ')}]
                  </span>
                ) : (
                  <span className="text-[10px] text-amber-300">Draw a box on the frame above first</span>
                )}
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setCropChunkOpen(false)}
                  className="px-3 py-1.5 rounded-lg bg-[#181e31] hover:bg-[#232b45] text-xs text-slate-300 cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={!cropDraftBox || savingCrop}
                  onClick={async () => {
                    if (!cropDraftBox) return
                    setSavingCrop(true)
                    try {
                      const saved = await api.captureChunkToCharacterMedia(form.id, {
                        chunk_id: effectiveSourceChunkId,
                        bank: 'source',
                        view_angle: cropAngle,
                        source_type: 'source_keyframe',
                        crop_bbox: cropDraftBox,
                      })
                      await refreshCharacters()
                      setSelectedSourceMediaId(saved.id)
                      setSourcePickerMode('bank')
                      setHeroAngle(cropAngle)
                      setCropChunkOpen(false)
                      pushToast(
                        'success',
                        `Cropped & saved ${cropAngle.replace('_', ' ')} region to ${character.name}'s Source Bank and selected it!`,
                      )
                    } catch (err: any) {
                      pushToast('error', err.message || 'Failed to save cropped frame')
                    } finally {
                      setSavingCrop(false)
                    }
                  }}
                  className="px-4 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-xs font-semibold text-white flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
                >
                  {savingCrop ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />}
                  Save Crop to Source Bank &amp; Select
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Target Gallery "Fuse / Kitbash Liked Region" Modal */}
      {fuseBaseId && (() => {
        const baseMedia = studioTargetMedia.find((x) => x.id === fuseBaseId) || null
        const sameFormTargets = studioTargetMedia
          .filter((x) => x.id !== fuseBaseId)
          .map((x) => ({
            id: x.id,
            label: `${form.name} · ${x.view_angle.replace('_', ' ')} (${x.origin === 'studio_frontier' ? x.origin_model || 'Frontier' : 'Local'})`,
          }))
        const siblingTargets = character.forms
          .filter((sf) => sf.id !== form.id)
          .flatMap((sf) =>
            ((effectiveStudioStyleId && sf.target_media_by_style?.[effectiveStudioStyleId]) || sf.target_media).map((x) => ({
              id: x.id,
              label: `${sf.name} · ${x.view_angle.replace('_', ' ')}${x.is_sheet ? ' (Sheet)' : ''}`,
            })),
          )
        const sameFormSources = form.source_media.map((x) => ({
          id: x.id,
          label: `Source · ${x.view_angle.replace('_', ' ')}`,
        }))
        const batchOtherViews = studioTargetMedia.filter((x) => x.id !== fuseBaseId && !x.is_sheet)
        const totalFuseCount = 1 + fuseExtraBaseIds.length
        if (!baseMedia) return null
        return (
          <div
            onClick={() => setFuseBaseId(null)}
            className="fixed inset-0 z-[70] bg-black/88 backdrop-blur-sm flex items-center justify-center p-4"
          >
            <div
              onClick={(e) => e.stopPropagation()}
              className="w-full max-w-5xl max-h-[92vh] rounded-2xl bg-[#101422] border border-cyan-500/45 shadow-2xl overflow-hidden flex flex-col"
            >
              <div className="px-4 py-3 border-b border-[#232b45] bg-[#0c101b] flex items-center justify-between gap-3">
                <div>
                  <h3 className="text-xs font-semibold text-white flex items-center gap-1.5">
                    <Combine className="w-4 h-4 text-cyan-400" />
                    Fuse Liked Region (Kitbash) — {character.name} ({form.name})
                  </h3>
                  <p className="text-[10px] text-slate-400 mt-0.5">
                    Keep the Base image&apos;s body &amp; aesthetic (left) and graft ONLY the boxed segment from the Donor image (right).
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setFuseBaseId(null)}
                  className="p-1.5 rounded-lg bg-[#191f33] hover:bg-[#232b45] text-slate-300 cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              <div className="flex-1 overflow-y-auto p-4 grid grid-cols-1 md:grid-cols-2 gap-4 bg-[#0a0d16]">
                {/* Left: Base Image (Keep Body/Aesthetic) */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-semibold text-violet-200">
                      1. Base Image (Keep Body &amp; Lighting)
                    </span>
                    <label className="flex items-center gap-1.5 text-[10px] text-slate-300 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={fuseLockOutside}
                        onChange={(e) => setFuseLockOutside(e.target.checked)}
                        className="accent-cyan-500"
                      />
                      Box area to REPLACE (lock pixels outside)
                    </label>
                  </div>
                  {fuseLockOutside ? (
                    <SightingBBoxStage
                      imageUrl={mediaUrl.characterMedia(baseMedia.id)}
                      siblings={[]}
                      activeSightingId={null}
                      drawMode="add_new"
                      draftBox={fuseBaseBox}
                      maxHeightClass="max-h-[46vh]"
                      onBoxDrawn={(bbox) => setFuseBaseBox(bbox)}
                    />
                  ) : (
                    <div className="rounded-xl border border-[#242c47] bg-black flex items-center justify-center p-2 h-[46vh]">
                      <img
                        src={mediaUrl.characterMedia(baseMedia.id)}
                        alt={baseMedia.view_angle}
                        className="max-h-full max-w-full object-contain"
                      />
                    </div>
                  )}
                  <div className="text-[10px] text-slate-400">
                    {fuseLockOutside
                      ? fuseBaseBox
                        ? `Target swap box locked [${fuseBaseBox.join(', ')}] — pixels outside stay 100% original.`
                        : 'Draw a box on the Base image around the area to replace (pixels outside will stay untouched).'
                      : 'Tip: Enable Strict Pixel-Lock if you want the body outside the swapped region to remain 100% pixel-identical.'}
                  </div>
                </div>

                {/* Right: Donor Image (Box ONLY the Liked Segment) */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-semibold text-cyan-200">
                      2. Donor Image (Box ONLY Liked Part)
                    </span>
                    <select
                      value={fuseDonorId}
                      onChange={(e) => {
                        setFuseDonorId(e.target.value)
                        setFuseDonorBox(null)
                      }}
                      className="max-w-[260px] px-2 py-0.5 rounded bg-[#141a2c] border border-[#2d385a] text-[10px] text-white"
                    >
                      {sameFormTargets.length > 0 && (
                        <optgroup label={`This Variation (${form.name})`}>
                          {sameFormTargets.map((opt) => (
                            <option key={opt.id} value={opt.id}>
                              {opt.label}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      {siblingTargets.length > 0 && (
                        <optgroup label={`Other Variations of ${character.name} (Cross-Form)`}>
                          {siblingTargets.map((opt) => (
                            <option key={opt.id} value={opt.id}>
                              {opt.label}
                            </option>
                          ))}
                        </optgroup>
                      )}
                      {sameFormSources.length > 0 && (
                        <optgroup label="Source Bank">
                          {sameFormSources.map((opt) => (
                            <option key={opt.id} value={opt.id}>
                              {opt.label}
                            </option>
                          ))}
                        </optgroup>
                      )}
                    </select>
                  </div>
                  {fuseDonorId ? (
                    <SightingBBoxStage
                      imageUrl={mediaUrl.characterMedia(fuseDonorId)}
                      siblings={[]}
                      activeSightingId={null}
                      drawMode="add_new"
                      draftBox={fuseDonorBox}
                      maxHeightClass="max-h-[46vh]"
                      onBoxDrawn={(bbox) => setFuseDonorBox(bbox)}
                    />
                  ) : (
                    <div className="p-6 rounded-xl border border-dashed border-[#2b3454] text-xs text-slate-400 text-center">
                      No other gallery or source image available as donor.
                    </div>
                  )}
                  <div className="text-[10px] text-slate-400">
                    {fuseDonorBox ? (
                      <span className="text-emerald-300 font-mono">
                        Donor crop locked [{fuseDonorBox.join(', ')}]
                      </span>
                    ) : (
                      <span className="text-amber-300">Drag a tight box on the Donor image around ONLY the part you want to graft.</span>
                    )}
                  </div>
                </div>
              </div>

              <div className="px-4 py-3 border-t border-[#232b45] bg-[#0c101b] space-y-2.5">
                {batchOtherViews.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
                    <span className="text-slate-400 mr-1">Also apply this Donor crop to:</span>
                    {batchOtherViews.map((ov) => {
                      const on = fuseExtraBaseIds.includes(ov.id)
                      return (
                        <button
                          key={ov.id}
                          type="button"
                          onClick={() =>
                            setFuseExtraBaseIds((prev) =>
                              prev.includes(ov.id) ? prev.filter((id) => id !== ov.id) : [...prev, ov.id],
                            )
                          }
                          className={`px-2 py-0.5 rounded border capitalize cursor-pointer transition-colors ${
                            on
                              ? 'bg-cyan-500/25 border-cyan-400/70 text-cyan-100 font-medium'
                              : 'bg-[#141a2c] border-[#2a3454] text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {on ? '✓ ' : '+ '}
                          {ov.view_angle.replace('_', ' ')}
                        </button>
                      )
                    })}
                  </div>
                )}
                <div className="flex items-center gap-2">
                  <label className="text-slate-400 text-[11px] shrink-0">Edit Note:</label>
                  <input
                    value={fuseNote}
                    onChange={(e) => setFuseNote(e.target.value)}
                    placeholder="Optional plain-English guidance (e.g. Use the robotic head design from image 2 in clean side profile, not an organic animal face)"
                    className="flex-1 px-2.5 py-1 rounded bg-[#141a2c] border border-[#2d385a] text-xs text-white"
                  />
                </div>
                <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <label className="text-slate-400 text-[11px]">Region:</label>
                  <input
                    list="fuse-region-presets"
                    value={fuseRegionLabel}
                    onChange={(e) => setFuseRegionLabel(e.target.value)}
                    placeholder="e.g. back of the head and helmet"
                    className="w-52 px-2 py-1 rounded bg-[#141a2c] border border-[#2d385a] text-xs text-white"
                  />
                  <datalist id="fuse-region-presets">
                    <option value="back of the head and helmet" />
                    <option value="head and face" />
                    <option value="chest and torso armor" />
                    <option value="shoulders and arms" />
                    <option value="legs and feet" />
                  </datalist>

                  <label className="text-slate-400 text-[11px] ml-1">Engine:</label>
                  <select
                    value={fuseModelId}
                    onChange={(e) => setFuseModelId(e.target.value as StudioImageModelId)}
                    className="px-2 py-1 rounded bg-[#141a2c] border border-[#2d385a] text-xs text-white"
                  >
                    <option value="flux2_dev">Local: FLUX.2 [dev] ($0)</option>
                    <option value="qwen_edit_2511">Local: Qwen-Edit-2511 ($0)</option>
                    {health?.frontier?.providers.google.available && (
                      <option value="frontier_nano_banana">✦ Frontier: Nano Banana 3</option>
                    )}
                    {health?.frontier?.providers.openai.mode === 'api_key' &&
                      health?.frontier?.providers.openai.available && (
                        <option value="frontier_openai_image">✦ Frontier: OpenAI Image</option>
                      )}
                  </select>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setFuseBaseId(null)}
                    className="px-3 py-1.5 rounded-lg bg-[#181e31] hover:bg-[#232b45] text-xs text-slate-300 cursor-pointer"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    disabled={
                      fuseBusy ||
                      !fuseDonorId ||
                      !fuseDonorBox ||
                      (fuseLockOutside && !fuseBaseBox)
                    }
                    onClick={async () => {
                      if (!fuseDonorBox || !fuseDonorId) return
                      setFuseBusy(true)
                      try {
                        const targetIds = [baseMedia.id, ...fuseExtraBaseIds]
                        for (let i = 0; i < targetIds.length; i++) {
                          const tid = targetIds[i]
                          const isPrimaryBase = tid === baseMedia.id
                          await api.studioFuseRegion(activeProjectId, form.id, {
                            base_media_id: tid,
                            donor_media_id: fuseDonorId,
                            donor_bbox: fuseDonorBox,
                            base_bbox: isPrimaryBase && fuseLockOutside && fuseBaseBox ? fuseBaseBox : undefined,
                            lock_outside_base_bbox: Boolean(isPrimaryBase && fuseLockOutside && fuseBaseBox),
                            region_label: fuseRegionLabel.trim() || 'selected region',
                            custom_prompt: fuseNote.trim() || undefined,
                            style_profile_id: effectiveStudioStyleId,
                            model_id: fuseModelId,
                            steps,
                            guidance,
                            seed: seed + i * 73,
                          })
                        }
                        setFuseBaseId(null)
                        pushToast(
                          'info',
                          `Queued ${targetIds.length} Region Fuse job(s) (${fuseRegionLabel}) on ${fuseModelId === 'flux2_dev' ? 'local FLUX.2' : fuseModelId}!`,
                        )
                      } catch (err: any) {
                        pushToast('error', err.message || 'Failed to queue Region Fuse')
                      } finally {
                        setFuseBusy(false)
                      }
                    }}
                    className="px-4 py-1.5 rounded-lg bg-gradient-to-r from-cyan-600 to-violet-600 hover:from-cyan-500 hover:to-violet-500 text-xs font-semibold text-white flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
                  >
                    {fuseBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Combine className="w-3.5 h-3.5" />}
                    {totalFuseCount > 1
                      ? `Fuse Region → Queue ${totalFuseCount} Views`
                      : 'Fuse Region → New Target View'}
                  </button>
                </div>
                </div>
              </div>
            </div>
          </div>
        )
      })()}

      {/* Full-Screen Expand Lightbox for Source Bank & Target Gallery */}
      {lightbox && activeLightboxMedia && (
        <div
          onClick={() => setLightbox(null)}
          className="fixed inset-0 z-[70] bg-black/90 backdrop-blur-sm flex flex-col items-center justify-center p-6"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-5xl flex items-center justify-between gap-3 mb-3 px-3 py-2 rounded-xl bg-[#111626]/95 border border-[#2b3557]"
          >
            <div className="flex items-center gap-2 text-xs text-slate-200 min-w-0">
              <span
                className={`px-2 py-0.5 rounded text-[10px] font-semibold uppercase ${
                  lightbox.bank === 'source'
                    ? 'bg-cyan-500/20 border border-cyan-400/40 text-cyan-200'
                    : 'bg-violet-500/20 border border-violet-400/40 text-violet-200'
                }`}
              >
                {lightbox.bank === 'source' ? 'Source Bank' : 'Target Gallery'}
              </span>
              <span className="font-semibold text-white truncate">
                {character.name} — {form.name}
              </span>
              <span className="text-slate-400 capitalize">· {activeLightboxMedia.view_angle.replace('_', ' ')}</span>
              {activeLightboxMedia.origin_model && (
                <span className="px-1.5 py-0.5 rounded bg-cyan-500/15 border border-cyan-500/35 text-cyan-200 text-[10px] font-mono">
                  {activeLightboxMedia.origin_model}
                </span>
              )}
              <span className="text-[11px] font-mono text-slate-400">
                ({activeLightboxIdx + 1} / {activeLightboxList.length})
              </span>
            </div>
            <button
              type="button"
              onClick={() => setLightbox(null)}
              className="p-1.5 rounded-lg bg-[#1a2136] hover:bg-[#26304e] text-slate-200 cursor-pointer"
              title="Close preview (Esc)"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <div
            onClick={(e) => e.stopPropagation()}
            className="relative flex-1 min-h-0 w-full max-w-5xl flex items-center justify-center"
          >
            {activeLightboxList.length > 1 && (
              <button
                type="button"
                onClick={() => {
                  const prevIdx =
                    (activeLightboxIdx - 1 + activeLightboxList.length) % activeLightboxList.length
                  setLightbox({ bank: lightbox.bank, mediaId: activeLightboxList[prevIdx].id })
                }}
                title="Previous image (Left Arrow)"
                className="absolute left-2 z-10 p-2.5 rounded-full bg-black/75 hover:bg-black/95 text-white border border-white/15 cursor-pointer"
              >
                <ChevronLeft className="w-5 h-5" />
              </button>
            )}

            <img
              src={mediaUrl.characterMedia(activeLightboxMedia.id)}
              alt={activeLightboxMedia.view_angle}
              className="max-h-[82vh] max-w-full rounded-xl border border-[#2a3454] shadow-2xl object-contain bg-[#090c14]"
            />

            {activeLightboxList.length > 1 && (
              <button
                type="button"
                onClick={() => {
                  const nextIdx = (activeLightboxIdx + 1) % activeLightboxList.length
                  setLightbox({ bank: lightbox.bank, mediaId: activeLightboxList[nextIdx].id })
                }}
                title="Next image (Right Arrow)"
                className="absolute right-2 z-10 p-2.5 rounded-full bg-black/75 hover:bg-black/95 text-white border border-white/15 cursor-pointer"
              >
                <ChevronRight className="w-5 h-5" />
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
