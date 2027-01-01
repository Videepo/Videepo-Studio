import { useEffect, useRef, useState } from 'react'
import {
  Camera,
  Check,
  ChevronDown,
  ChevronRight,
  Cpu,
  Download,
  Flame,
  Grid2x2,
  ImagePlus,
  Layers,
  Palette,
  Radar,
  Save,
  Sparkles,
  Square,
  Star,
  Trash2,
  Wand2,
} from 'lucide-react'
import { api, mediaUrl } from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'
import type {
  Character,
  CharacterForm,
  CharacterFormType,
  Chunk,
  EntityCategory,
  Project,
  ViewAngle,
} from '../../types/videepo'

const VIEW_ANGLES: { value: ViewAngle; label: string }[] = [
  { value: 'front', label: 'Front' },
  { value: 'three_quarter', label: '3/4 Hero' },
  { value: 'side', label: 'Side' },
  { value: 'back', label: 'Back' },
  { value: 'closeup', label: 'Close-Up' },
  { value: 'top', label: 'Top / Dorsal' },
  { value: 'wide', label: 'Wide Establishing' },
  { value: 'turnaround_sheet', label: 'Turnaround Sheet' },
  { value: 'action', label: 'Action' },
]

export function CharacterFormInspector({
  project,
  character,
  form,
  chunks,
  selectedChunkIds,
  onRefreshCharacters,
  onRefreshAll,
  onOpenSheetStudio,
  onDeleted,
  onToast,
}: {
  project: Project
  character: Character
  form: CharacterForm
  chunks: Chunk[]
  selectedChunkIds: string[]
  onRefreshCharacters: () => Promise<void>
  onRefreshAll: () => Promise<void>
  onOpenSheetStudio: (formId: string, styleProfileId?: string | null) => void
  onDeleted: () => void
  onToast: (kind: 'info' | 'success' | 'error', msg: string) => void
}) {
  const characterBible = useVideepoStore((s) => s.characterBible)
  const styleProfiles = characterBible?.style_profiles || []
  const activeStyleProfileId = characterBible?.active_style_profile_id || ''
  const defaultStyleProfileId = characterBible?.default_style_profile_id || activeStyleProfileId || ''
  const activeStyleName =
    styleProfiles.find((sp) => sp.id === activeStyleProfileId)?.name || 'Default Target Style'

  // Decoupled per-character style inspection: NEVER mutates project.active_style_profile_id
  const [viewingStyleId, setViewingStyleId] = useState<string>(
    form.default_style_profile_id || activeStyleProfileId || defaultStyleProfileId,
  )
  const effectiveViewingStyleId =
    (viewingStyleId && styleProfiles.some((sp) => sp.id === viewingStyleId) ? viewingStyleId : '') ||
    activeStyleProfileId ||
    defaultStyleProfileId
  const viewingStyleObj = styleProfiles.find((sp) => sp.id === effectiveViewingStyleId) || null
  const viewingStyleName = viewingStyleObj?.name || activeStyleName
  const viewingStyleSettings =
    (effectiveViewingStyleId && form.style_settings_by_style?.[effectiveViewingStyleId]) || null

  const [name, setName] = useState(form.name)
  const [entityCategory, setEntityCategory] = useState<EntityCategory>(character.entity_category || 'character')
  const [formType, setFormType] = useState<CharacterFormType>(form.form_type)
  const [srcDesc, setSrcDesc] = useState(form.source_description || '')
  const [srcStyleNotes, setSrcStyleNotes] = useState(form.source_style_notes || '')
  const [tgtDesc, setTgtDesc] = useState(
    viewingStyleSettings ? viewingStyleSettings.target_description || '' : form.target_description || '',
  )
  const [geometryMode, setGeometryMode] = useState<'silhouette_lock' | 'target_redesign'>(
    (viewingStyleSettings?.geometry_mode || form.geometry_mode) === 'target_redesign'
      ? 'target_redesign'
      : 'silhouette_lock',
  )
  const [loraFlux, setLoraFlux] = useState(
    viewingStyleSettings ? viewingStyleSettings.lora_flux_name || '' : form.lora_flux_name || '',
  )
  const [loraVideo, setLoraVideo] = useState(
    viewingStyleSettings ? viewingStyleSettings.lora_video_name || '' : form.lora_video_name || '',
  )
  const [loraTrigger, setLoraTrigger] = useState(
    viewingStyleSettings ? viewingStyleSettings.lora_trigger || '' : form.lora_trigger || '',
  )
  const [loraStrength, setLoraStrength] = useState(
    viewingStyleSettings ? viewingStyleSettings.lora_strength ?? 0.85 : form.lora_strength ?? 0.85,
  )
  const [saving, setSaving] = useState(false)
  const [pinningStyle, setPinningStyle] = useState(false)
  const [scoutingForm, setScoutingForm] = useState(false)

  useEffect(() => {
    const nextCfg =
      (effectiveViewingStyleId && form.style_settings_by_style?.[effectiveViewingStyleId]) || null
    if (nextCfg) {
      setTgtDesc(nextCfg.target_description || '')
      setGeometryMode(nextCfg.geometry_mode === 'target_redesign' ? 'target_redesign' : 'silhouette_lock')
      setLoraFlux(nextCfg.lora_flux_name || '')
      setLoraVideo(nextCfg.lora_video_name || '')
      setLoraTrigger(nextCfg.lora_trigger || '')
      setLoraStrength(nextCfg.lora_strength ?? 0.85)
    } else if (!effectiveViewingStyleId || effectiveViewingStyleId === defaultStyleProfileId) {
      setTgtDesc(form.target_description || '')
      setGeometryMode(form.geometry_mode === 'target_redesign' ? 'target_redesign' : 'silhouette_lock')
      setLoraFlux(form.lora_flux_name || '')
      setLoraVideo(form.lora_video_name || '')
      setLoraTrigger(form.lora_trigger || '')
      setLoraStrength(form.lora_strength ?? 0.85)
    } else {
      setTgtDesc('')
      setGeometryMode(form.geometry_mode === 'target_redesign' ? 'target_redesign' : 'silhouette_lock')
      setLoraFlux('')
      setLoraVideo('')
      setLoraTrigger('')
      setLoraStrength(0.85)
    }
  }, [form.id, effectiveViewingStyleId, form.updated_at])

  const [bankTab, setBankTab] = useState<'source' | 'target'>('target')
  const [uploadAngle, setUploadAngle] = useState<ViewAngle>('three_quarter')
  const [uploading, setUploading] = useState(false)
  const [stitching, setStitching] = useState(false)

  // Quick capture from chunk
  const [captureChunkId, setCaptureChunkId] = useState(selectedChunkIds[0] || chunks[0]?.id || '')
  const [captureSourceType, setCaptureSourceType] = useState<'source_keyframe' | 'styled_keyframe' | 'rendered_clip'>(
    'source_keyframe',
  )
  const [capturing, setCapturing] = useState(false)

  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const health = useVideepoStore((s) => s.health)
  const jobs = useVideepoStore((s) => s.jobs)
  const astraAvailable = Boolean(health?.astra?.available)
  const [astraBusy, setAstraBusy] = useState(false)

  // Wave 2: Stage D 1-Click LoRA Trainer state
  const [showTrainer, setShowTrainer] = useState(false)
  const [trainModel, setTrainModel] = useState<'flux2_dev' | 'qwen_edit_2511' | 'ltx23' | 'wan22_vace'>('flux2_dev')
  const [trainSteps, setTrainSteps] = useState(1000)
  const [trainRank, setTrainRank] = useState(16)
  const [trainLr, setTrainLr] = useState(0.0001)
  const [trainAutoBind, setTrainAutoBind] = useState(true)
  const [launchingTrain, setLaunchingTrain] = useState(false)

  const loraTrainers = health?.wave2?.lora_trainers
  const isImageTrainer = trainModel === 'flux2_dev' || trainModel === 'qwen_edit_2511'
  const trainerInstalled = isImageTrainer
    ? Boolean(loraTrainers?.ai_toolkit?.installed)
    : Boolean(loraTrainers?.musubi_tuner?.installed)
  const activeLoraJob =
    jobs.find(
      (j) =>
        j.job_type === 'train_lora' &&
        (j.status === 'running' || j.status === 'queued') &&
        j.stage_label.toLowerCase().includes(character.name.toLowerCase()),
    ) || null

  const handleStartLoraTrain = async () => {
    if (form.target_media.length === 0) {
      onToast('error', 'Generate or upload at least 1 Target Style Bank image first.')
      return
    }
    setLaunchingTrain(true)
    try {
      const res = await api.trainFormLora(
        form.id,
        {
          target_model: trainModel,
          steps: trainSteps,
          rank: trainRank,
          learning_rate: trainLr,
          resolution: isImageTrainer ? 1024 : 768,
          trigger_word: loraTrigger.trim() || undefined,
          auto_bind: trainAutoBind,
        },
        project.id,
      )
      onToast('success', `Queued LoRA training via ${res.trainer} (${trainSteps} steps). ComfyUI VRAM will flush automatically.`)
    } catch (err: any) {
      onToast('error', err.message)
    } finally {
      setLaunchingTrain(false)
    }
  }

  const viewingTargetMedia =
    (effectiveViewingStyleId && form.target_media_by_style?.[effectiveViewingStyleId]) ||
    (effectiveViewingStyleId === activeStyleProfileId ? form.target_media : [])
  const activeBankMedia = bankTab === 'source' ? form.source_media : viewingTargetMedia

  const handlePinDefaultStyle = async (nextStyleId: string) => {
    setPinningStyle(true)
    try {
      await api.updateCharacterForm(form.id, {
        default_style_profile_id: nextStyleId || null,
      })
      if (nextStyleId) {
        setViewingStyleId(nextStyleId)
      }
      await onRefreshCharacters()
      const sp = styleProfiles.find((x) => x.id === nextStyleId)
      onToast(
        'success',
        nextStyleId
          ? `Pinned ${character.name} (${form.name}) to "${sp?.name || nextStyleId}"`
          : `${character.name} (${form.name}) now follows Project Style`,
      )
    } catch (err: any) {
      onToast('error', err.message || 'Failed to update character style pin')
    } finally {
      setPinningStyle(false)
    }
  }

  const handleSave = async () => {
    setSaving(true)
    try {
      if (entityCategory !== (character.entity_category || 'character')) {
        await api.updateCharacter(character.id, { entity_category: entityCategory })
      }
      await api.updateCharacterForm(form.id, {
        name: name.trim() || form.name,
        form_type: formType,
        source_description: srcDesc,
        source_style_notes: srcStyleNotes,
        target_description: tgtDesc,
        geometry_mode: geometryMode,
        lora_flux_name: loraFlux.trim() || null,
        lora_video_name: loraVideo.trim() || null,
        lora_trigger: loraTrigger.trim(),
        lora_strength: loraStrength,
        style_profile_id: effectiveViewingStyleId || undefined,
      })
      await onRefreshCharacters()
      onToast(
        'success',
        styleProfiles.length > 1
          ? `Saved ${character.name} (${name.trim() || form.name}) · ${viewingStyleName}`
          : `Saved ${character.name} (${name.trim() || form.name})`,
      )
    } catch (err: any) {
      onToast('error', err.message)
    } finally {
      setSaving(false)
    }
  }

  const handleScoutThisForm = async () => {
    setScoutingForm(true)
    try {
      await api.scoutSourceShots(project.id, {
        form_ids: [form.id],
        auto_fill_threshold: 0.85,
        triage_min_threshold: 0.45,
        auto_stitch_source_sheets: true,
      })
      onToast('info', `Queued Auto-Scout for ${character.name} (${form.name}) missing source angles!`)
    } catch (err: any) {
      onToast('error', err.message || 'Failed to queue Auto-Scout')
    } finally {
      setScoutingForm(false)
    }
  }

  const handleToggleCast = async () => {
    try {
      await api.toggleProjectCast(project.id, form.id, !form.in_active_cast)
      await onRefreshCharacters()
      onToast(
        'info',
        !form.in_active_cast
          ? `Added ${character.name} (${form.name}) to Active Episode Cast`
          : `Moved ${character.name} (${form.name}) to Series Vault`,
      )
    } catch (err: any) {
      onToast('error', err.message)
    }
  }

  const handleUploadFile = async (file: File) => {
    setUploading(true)
    try {
      await api.uploadCharacterMedia(form.id, {
        file,
        bank: bankTab,
        view_angle: uploadAngle,
        is_sheet: uploadAngle === 'turnaround_sheet',
        style_profile_id: bankTab === 'target' ? effectiveViewingStyleId || undefined : undefined,
      })
      await onRefreshCharacters()
      onToast(
        'success',
        bankTab === 'source'
          ? 'Added image to Source Ref Bank'
          : `Added image to ${viewingStyleName} Target Bank`,
      )
    } catch (err: any) {
      onToast('error', err.message)
    } finally {
      setUploading(false)
    }
  }

  const handleCaptureChunk = async () => {
    if (!captureChunkId) return
    setCapturing(true)
    try {
      await api.captureChunkToCharacterMedia(form.id, {
        chunk_id: captureChunkId,
        bank: bankTab,
        view_angle: uploadAngle,
        source_type: captureSourceType,
        frame_mode: 'first',
        style_profile_id: bankTab === 'target' ? effectiveViewingStyleId || undefined : undefined,
      })
      await onRefreshCharacters()
      onToast(
        'success',
        bankTab === 'source'
          ? 'Captured frame into Source Bank'
          : `Captured frame into ${viewingStyleName} Target Bank`,
      )
    } catch (err: any) {
      onToast('error', err.message)
    } finally {
      setCapturing(false)
    }
  }

  const handleAssembleSourceSheet = async () => {
    setStitching(true)
    try {
      await api.assembleSourceSheet(form.id)
      await onRefreshCharacters()
      onToast('success', 'Assembled Source Reference Sheet (0 GPU cost)!')
    } catch (err: any) {
      onToast('error', err.message)
    } finally {
      setStitching(false)
    }
  }

  const handleStitchTargetSheet = async () => {
    setStitching(true)
    try {
      await api.stitchTargetSheet(form.id, effectiveViewingStyleId || undefined)
      await onRefreshCharacters()
      onToast('success', `Stitched Target Turnaround Sheet (${viewingStyleName})!`)
    } catch (err: any) {
      onToast('error', err.message)
    } finally {
      setStitching(false)
    }
  }

  const handleApplyToSelectedChunks = async () => {
    if (selectedChunkIds.length === 0) return
    try {
      for (const cid of selectedChunkIds) {
        const ch = chunks.find((c) => c.id === cid)
        if (!ch) continue
        const cur = ch.character_form_ids || []
        const next = Array.from(new Set([...cur, form.id])).slice(0, 3)
        await api.updateChunk(cid, { character_form_ids: next })
      }
      await onRefreshAll()
      onToast('success', `Attached ${character.name} (${form.name}) to ${selectedChunkIds.length} selected chunk(s)`)
    } catch (err: any) {
      onToast('error', err.message)
    }
  }

  const handleDeleteForm = async () => {
    if (!window.confirm(`Delete form "${character.name} — ${form.name}" and its media bank entries?`)) return
    try {
      await api.deleteCharacterForm(form.id)
      await onRefreshCharacters()
      onDeleted()
      onToast('info', `Deleted form "${form.name}"`)
    } catch (err: any) {
      onToast('error', err.message)
    }
  }

  return (
    <div className="space-y-4 text-xs">
      {/* Header */}
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="text-[10px] uppercase tracking-wider text-violet-300 font-semibold truncate">
            {character.name} {character.faction ? `· ${character.faction}` : ''}
          </div>
          <h3 className="text-sm font-semibold text-white truncate">{form.name}</h3>
          <div className="text-[10px] text-slate-400 mt-0.5 flex items-center gap-2">
            <span className="capitalize">{form.form_type}</span>
            <span>·</span>
            <span>{form.chunk_count} chunk(s)</span>
          </div>
        </div>
        <button
          onClick={handleToggleCast}
          title={form.in_active_cast ? 'In Active Episode Cast (click to move to Vault)' : 'In Series Vault (click to add to Episode Cast)'}
          className={`px-2 py-1 rounded-md border text-[10px] font-medium flex items-center gap-1 shrink-0 cursor-pointer ${
            form.in_active_cast
              ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-200'
              : 'bg-[#171c2e] border-[#2c3454] text-slate-400 hover:text-white'
          }`}
        >
          <Check className="w-3 h-3" />
          {form.in_active_cast ? 'Active Cast' : 'Vault'}
        </button>
      </div>

      {/* Primary Studio CTA */}
      <button
        onClick={() => onOpenSheetStudio(form.id, effectiveViewingStyleId || null)}
        className="w-full py-2 px-3 rounded-lg bg-gradient-to-r from-violet-600 to-fuchsia-600 hover:from-violet-500 hover:to-fuchsia-500 text-white font-medium flex items-center justify-center gap-1.5 shadow-md shadow-violet-950/50 cursor-pointer"
      >
        <Wand2 className="w-3.5 h-3.5" />
        {styleProfiles.length > 1 ? `Open Sheet Studio (${viewingStyleName})` : 'Open Local Character Sheet Studio'}
      </button>

      {/* Character Default Style Pin (progressive disclosure: only shown when >1 style exists in series) */}
      {styleProfiles.length > 1 && (
        <div className="p-2 rounded-lg bg-[#141828] border border-[#252d47] space-y-1">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[10px] font-medium text-slate-300 flex items-center gap-1.5">
              <Palette className="w-3 h-3 text-violet-400" />
              Character Default Style
            </span>
            {form.default_style_profile_id && (
              <span
                className="px-1.5 py-0.2 rounded text-[9px] font-semibold border"
                style={{
                  borderColor: `${styleProfiles.find((x) => x.id === form.default_style_profile_id)?.accent_color || '#8b5cf6'}66`,
                  color: styleProfiles.find((x) => x.id === form.default_style_profile_id)?.accent_color || '#c4b5fd',
                  backgroundColor: `${styleProfiles.find((x) => x.id === form.default_style_profile_id)?.accent_color || '#8b5cf6'}1a`,
                }}
              >
                Pinned
              </span>
            )}
          </div>
          <select
            disabled={pinningStyle}
            value={form.default_style_profile_id || ''}
            onChange={(e) => handlePinDefaultStyle(e.target.value)}
            className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a3352] text-[11px] text-slate-100"
          >
            <option value="">Follow Project ({activeStyleName})</option>
            {styleProfiles.map((sp) => (
              <option key={sp.id} value={sp.id}>
                Pin to: {sp.name}
              </option>
            ))}
          </select>
        </div>
      )}

      {selectedChunkIds.length > 0 && (
        <button
          onClick={handleApplyToSelectedChunks}
          className="w-full py-1.5 px-2.5 rounded-md bg-violet-500/15 hover:bg-violet-500/25 text-violet-200 border border-violet-500/35 text-[11px] font-medium flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Sparkles className="w-3.5 h-3.5" />
          Attach to {selectedChunkIds.length} Selected Chunk(s)
        </button>
      )}

      {/* Dual Reference Banks (Source CGI Bank vs Target Photoreal Style Bank) */}
      <div className="p-2.5 rounded-lg bg-[#151929] border border-[#252d47] space-y-2.5">
        <div className="flex rounded-md bg-[#0c0f18] p-0.5 border border-[#232a42]">
          <button
            onClick={() => setBankTab('source')}
            className={`flex-1 py-1.5 rounded text-[11px] font-medium transition-colors cursor-pointer ${
              bankTab === 'source'
                ? 'bg-cyan-600/30 text-cyan-200 border border-cyan-500/40'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Source Ref Bank ({form.source_media.length})
          </button>
          <button
            onClick={() => setBankTab('target')}
            className={`flex-1 py-1.5 rounded text-[11px] font-medium transition-colors cursor-pointer ${
              bankTab === 'target'
                ? 'bg-violet-600/30 text-violet-200 border border-violet-500/40'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Target Style Bank ({viewingTargetMedia.length})
          </button>
        </div>

        {/* Decoupled Target Style Pill Strip (browsing styles here NEVER changes project active style) */}
        {bankTab === 'target' && styleProfiles.length > 1 && (
          <div className="flex flex-wrap gap-1 pt-0.5">
            {styleProfiles.map((sp) => {
              const cnt = form.target_media_by_style?.[sp.id]?.length ?? form.target_counts_by_style?.[sp.id] ?? 0
              const isSelected = sp.id === effectiveViewingStyleId
              const isProjectActive = sp.id === activeStyleProfileId
              const accent = sp.accent_color || '#8b5cf6'
              return (
                <button
                  key={sp.id}
                  type="button"
                  onClick={() => setViewingStyleId(sp.id)}
                  title={`View/edit ${character.name}'s Target Bank & LoRAs for "${sp.name}" (does not change project style)`}
                  className={`px-2 py-0.5 rounded-full text-[10px] border flex items-center gap-1 cursor-pointer transition-colors ${
                    isSelected
                      ? 'bg-violet-500/25 border-violet-400/70 text-white font-medium'
                      : 'bg-[#0c0f18] border-[#252d47] text-slate-400 hover:text-slate-200 hover:border-[#374368]'
                  }`}
                >
                  <span
                    className="w-1.5 h-1.5 rounded-full shrink-0"
                    style={
                      cnt > 0
                        ? { backgroundColor: accent }
                        : { border: `1.5px solid ${accent}`, backgroundColor: 'transparent' }
                    }
                  />
                  <span className="truncate max-w-[115px]">{sp.name}</span>
                  {cnt > 0 && <span className="font-mono text-[9px] text-slate-400">{cnt}</span>}
                  {isProjectActive && (
                    <span className="text-[8px] uppercase px-1 rounded bg-white/10 text-slate-300">Proj</span>
                  )}
                </button>
              )
            })}
          </div>
        )}

        <p className="text-[10px] text-slate-400 leading-snug">
          {bankTab === 'source'
            ? 'Shared across all target styles — original source frames used by Swimlane 2 recognition.'
            : `Target Style Bank for "${viewingStyleName}" (isolated per style — never bleeds into other art styles).`}
        </p>

        {/* Source Angle Coverage Checklist + 1-Click Auto-Scout for This Form */}
        {bankTab === 'source' && form.source_coverage && (
          <div className="p-2 rounded-md bg-[#0e1320] border border-cyan-500/25 space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[10px] font-semibold text-cyan-200">
                Source Angle Coverage ({form.source_coverage.covered_count}/{form.source_coverage.required_count})
              </span>
              <button
                type="button"
                disabled={scoutingForm}
                onClick={handleScoutThisForm}
                className="px-2 py-0.5 rounded bg-cyan-500/20 hover:bg-cyan-500/35 text-cyan-100 border border-cyan-500/40 text-[9px] font-medium flex items-center gap-1 cursor-pointer disabled:opacity-50"
              >
                <Radar className="w-2.5 h-2.5" />
                {scoutingForm ? 'Scouting...' : 'Scout Missing Angles'}
              </button>
            </div>
            <div className="flex flex-wrap gap-1">
              {form.source_coverage.required_angles.map((ang) => {
                const ok = form.source_coverage?.covered_angles.includes(ang)
                return (
                  <span
                    key={ang}
                    className={`px-1.5 py-0.5 rounded text-[9px] font-medium capitalize border ${
                      ok
                        ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-200'
                        : 'bg-[#171d2f] border-[#2b3454] text-slate-400'
                    }`}
                  >
                    {ok ? '✓ ' : '○ '}
                    {ang.replace('_', ' ')}
                  </span>
                )
              })}
            </div>
          </div>
        )}

        {/* Media Grid */}
        {activeBankMedia.length === 0 ? (
          <div className="py-5 px-3 text-center rounded-md border border-dashed border-[#2b3350] text-[11px] text-slate-400 space-y-2">
            <div>
              {bankTab === 'source'
                ? 'No Source Ref frames yet. Capture from a chunk below or upload.'
                : `No Target Style sheets for "${viewingStyleName}" yet.`}
            </div>
            {bankTab === 'target' && (
              <button
                type="button"
                onClick={() => onOpenSheetStudio(form.id, effectiveViewingStyleId || null)}
                className="px-2.5 py-1 rounded bg-violet-600/30 hover:bg-violet-500/45 text-violet-100 border border-violet-500/45 text-[10px] font-medium inline-flex items-center gap-1 cursor-pointer"
              >
                <Wand2 className="w-3 h-3" />
                Generate {viewingStyleName} Sheet
              </button>
            )}
          </div>
        ) : (
          <div className="grid grid-cols-2 gap-2">
            {activeBankMedia.map((m) => (
              <div
                key={m.id}
                className={`group relative rounded-md overflow-hidden border bg-[#0b0d14] ${
                  m.is_primary ? 'border-amber-400/70 ring-1 ring-amber-400/30' : 'border-[#252d46]'
                }`}
              >
                <img
                  src={mediaUrl.characterMedia(m.id)}
                  alt={m.view_angle}
                  className="w-full h-24 object-cover"
                />
                <div className="absolute top-1 left-1 flex items-center gap-1">
                  {m.is_primary && (
                    <span className="px-1 py-0.2 rounded bg-amber-500/90 text-black font-semibold text-[9px]">
                      Primary
                    </span>
                  )}
                  {m.is_sheet && (
                    <span className="px-1 py-0.2 rounded bg-violet-600/90 text-white text-[9px]">
                      Sheet
                    </span>
                  )}
                </div>
                <div className="absolute top-1 right-1 flex items-center gap-0.5 opacity-0 group-hover:opacity-100 transition-opacity">
                  {!m.is_primary && (
                    <button
                      title="Set as Primary reference"
                      onClick={async () => {
                        await api.patchCharacterMedia(m.id, { is_primary: true })
                        await onRefreshCharacters()
                      }}
                      className="p-1 rounded bg-black/80 text-slate-300 hover:text-amber-300 cursor-pointer"
                    >
                      <Star className="w-3 h-3" />
                    </button>
                  )}
                  <button
                    title="Delete image"
                    onClick={async () => {
                      await api.deleteCharacterMedia(m.id)
                      await onRefreshCharacters()
                    }}
                    className="p-1 rounded bg-black/80 text-slate-300 hover:text-rose-300 cursor-pointer"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </div>
                <div className="p-1 bg-[#101422] border-t border-[#20273e]">
                  <select
                    value={m.view_angle}
                    onChange={async (e) => {
                      await api.patchCharacterMedia(m.id, { view_angle: e.target.value as ViewAngle })
                      await onRefreshCharacters()
                    }}
                    className="w-full bg-transparent text-[10px] text-slate-300 focus:outline-none cursor-pointer"
                  >
                    {VIEW_ANGLES.map((a) => (
                      <option key={a.value} value={a.value} className="bg-[#0d101a]">
                        {a.label}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Upload & Stitch Actions */}
        <div className="flex items-center gap-1.5 pt-1">
          <select
            value={uploadAngle}
            onChange={(e) => setUploadAngle(e.target.value as ViewAngle)}
            className="w-24 px-1.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-[10px] text-slate-200"
          >
            {VIEW_ANGLES.map((a) => (
              <option key={a.value} value={a.value}>
                {a.label}
              </option>
            ))}
          </select>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) handleUploadFile(f)
              e.target.value = ''
            }}
          />
          <button
            disabled={uploading}
            onClick={() => fileInputRef.current?.click()}
            className="flex-1 py-1.5 px-2 rounded bg-[#1c233a] hover:bg-[#262f4d] text-slate-200 border border-[#323d60] text-[10px] font-medium flex items-center justify-center gap-1 cursor-pointer disabled:opacity-50"
          >
            <ImagePlus className="w-3 h-3 text-violet-300" />
            {uploading ? 'Uploading...' : 'Upload Image'}
          </button>
          <button
            disabled={stitching || activeBankMedia.length === 0}
            onClick={bankTab === 'source' ? handleAssembleSourceSheet : handleStitchTargetSheet}
            title="Zero-GPU Pillow sheet stitch"
            className="py-1.5 px-2 rounded bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-200 border border-cyan-500/35 text-[10px] font-medium flex items-center gap-1 cursor-pointer disabled:opacity-40"
          >
            <Grid2x2 className="w-3 h-3" />
            Stitch
          </button>
        </div>

        {/* Capture Directly From Episode Chunk */}
        {chunks.length > 0 && (
          <div className="pt-2 border-t border-[#232b45] space-y-1.5">
            <div className="text-[10px] text-slate-400 font-medium flex items-center gap-1">
              <Camera className="w-3 h-3 text-cyan-400" />
              Capture Frame from Chunk → {bankTab === 'source' ? 'Source Bank' : 'Target Bank'}
            </div>
            <div className="flex gap-1.5">
              <select
                value={captureChunkId}
                onChange={(e) => setCaptureChunkId(e.target.value)}
                className="flex-1 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[10px] font-mono text-white"
              >
                {chunks.map((c) => (
                  <option key={c.id} value={c.id}>
                    #{String(c.chunk_index).padStart(4, '0')} · S{c.scene_index}
                  </option>
                ))}
              </select>
              <select
                value={captureSourceType}
                onChange={(e) => setCaptureSourceType(e.target.value as any)}
                className="w-28 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[10px] text-slate-200"
              >
                <option value="source_keyframe">Source KF</option>
                <option value="styled_keyframe">Styled KF</option>
                <option value="rendered_clip">Rendered Clip</option>
              </select>
              <button
                disabled={capturing || !captureChunkId}
                onClick={handleCaptureChunk}
                className="px-2 py-1 rounded bg-cyan-600/80 hover:bg-cyan-500 text-white text-[10px] font-medium cursor-pointer disabled:opacity-50"
              >
                {capturing ? '...' : 'Grab'}
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Form Metadata & Dual Descriptions */}
      <div className="p-2.5 rounded-lg bg-[#151929] border border-[#252d47] space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="text-[10px] uppercase tracking-wider text-slate-300 font-semibold flex items-center gap-1.5">
            <Layers className="w-3.5 h-3.5 text-violet-400" />
            Form & Identity Metadata
          </div>
          <button
            disabled={!astraAvailable || astraBusy || (form.source_media.length === 0 && form.target_media.length === 0)}
            onClick={async () => {
              setAstraBusy(true)
              try {
                await api.astraCharacterArchitect(project.id, {
                  form_id: form.id,
                  mode: 'auto_describe',
                  apply_descriptions: true,
                })
                onToast('info', `Queued GPT-6.3 Astra to author Source & Target descriptions for ${character.name} (${form.name})`)
              } catch (err: any) {
                onToast('error', err.message)
              } finally {
                setAstraBusy(false)
              }
            }}
            title="Use GPT-6.3 Astra (Codex Sub) to write surgical Source Recognition & Photoreal Target descriptions"
            className="px-2 py-0.5 rounded bg-fuchsia-600/30 hover:bg-fuchsia-600/50 disabled:opacity-40 text-fuchsia-200 border border-fuchsia-500/40 text-[9px] font-semibold flex items-center gap-1 cursor-pointer"
          >
            <Sparkles className="w-2.5 h-2.5" />
            {astraBusy ? '...' : 'Auto-Describe (Astra)'}
          </button>
        </div>
        <div>
          <label className="block text-[10px] text-slate-400 mb-1">Entity Category ({character.name})</label>
          <select
            value={entityCategory}
            onChange={(e) => setEntityCategory(e.target.value as EntityCategory)}
            className="w-full px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-white"
          >
            <option value="character">Character (Beast/Robot/Proto/Creature)</option>
            <option value="ship">Ship / Vehicle</option>
            <option value="base">Base / Set / Location</option>
            <option value="prop">Prop / Gear</option>
          </select>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="block text-[10px] text-slate-400 mb-1">Look Name</label>
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-white"
            />
          </div>
          <div>
            <label className="block text-[10px] text-slate-400 mb-1">Look Type</label>
            <select
              value={formType}
              onChange={(e) => setFormType(e.target.value as CharacterFormType)}
              className="w-full px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-white"
            >
              <option value="primary">Primary</option>
              <option value="alternate">Alternate</option>
              <option value="creature">Creature / Organic</option>
              <option value="transformation">Transition / Morph</option>
              <option value="variant">Variant / State</option>
              <option value="accessory">Accessory / Gear</option>
            </select>
          </div>
        </div>
        <div>
          <label className="block text-[10px] text-cyan-300 mb-1">Source Appearance (for Vision Recognition)</label>
          <textarea
            rows={2}
            value={srcDesc}
            onChange={(e) => setSrcDesc(e.target.value)}
            placeholder="Describe original CGI appearance so Swimlane 2 analysis recognizes it accurately..."
            className="w-full p-2 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-200 resize-y"
          />
        </div>
        <div>
          <label className="block text-[10px] text-cyan-200 mb-1">Source Art Style DNA (Shading / Era / Palette Cues)</label>
          <textarea
            rows={2}
            value={srcStyleNotes}
            onChange={(e) => setSrcStyleNotes(e.target.value)}
            placeholder="e.g. cel-shaded 2D, flat-shaded retro 3D, distinct palette cues, eye/visor color, surface finish..."
            className="w-full p-2 rounded bg-[#0c0f18] border border-cyan-500/30 text-[11px] text-slate-200 resize-y"
          />
        </div>
        <div>
          <label className="block text-[10px] text-violet-300 mb-1">
            {styleProfiles.length > 1
              ? `Target Style Description — ${viewingStyleName}`
              : 'Target Photoreal Style Description (for ComfyUI)'}
          </label>
          <textarea
            rows={2}
            value={tgtDesc}
            onChange={(e) => setTgtDesc(e.target.value)}
            placeholder={
              styleProfiles.length > 1
                ? `Describe how ${character.name} (${form.name}) looks in "${viewingStyleName}"...`
                : 'Describe photorealistic armor, skin/fur textures, materials, eyes...'
            }
            className="w-full p-2 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-200 resize-y"
          />
        </div>
        <div>
          <label className="block text-[10px] text-amber-300 mb-1">Anatomy / Silhouette Mode</label>
          <select
            value={geometryMode}
            onChange={(e) => setGeometryMode(e.target.value as 'silhouette_lock' | 'target_redesign')}
            className="w-full px-1.5 py-1 rounded bg-[#0c0f18] border border-amber-500/30 text-[11px] text-white"
          >
            <option value="silhouette_lock">Strict Silhouette Lock (preserve original CGI face/shapes)</option>
            <option value="target_redesign">Target Sheet Redesign (adopt new facial/body anatomy on close-ups)</option>
          </select>
          <p className="text-[10px] text-slate-400 mt-1">
            Target Sheet Redesign auto-routes close-ups to Frontier, skips alignment fallback, and softens video Canny edge pull.
          </p>
        </div>
      </div>

      {/* Stage D: Optional Character LoRA & Dataset Export */}
      <div className="p-2.5 rounded-lg bg-[#151929] border border-amber-500/25 space-y-2.5">
        <div className="text-[10px] uppercase tracking-wider text-amber-300 font-semibold flex items-center gap-1.5">
          <Cpu className="w-3.5 h-3.5" />
          {styleProfiles.length > 1 ? `Character LoRA — ${viewingStyleName}` : 'Character LoRA & Dataset (Optional)'}
        </div>
        <p className="text-[10px] text-slate-400 leading-snug">
          Bind trained <span className="font-mono text-slate-300">.safetensors</span> files from ComfyUI{' '}
          <span className="font-mono">models/loras</span> for lock-tight hero identity across shots.
        </p>
        <div className="space-y-2">
          <div>
            <label className="block text-[10px] text-slate-400 mb-0.5">FLUX.2 LoRA Filename</label>
            <input
              value={loraFlux}
              onChange={(e) => setLoraFlux(e.target.value)}
              placeholder="e.g. hero_character_flux2.safetensors"
              className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] font-mono text-slate-200"
            />
          </div>
          <div>
            <label className="block text-[10px] text-slate-400 mb-0.5">Video LoRA (LTX-2.3 / Wan 2.2)</label>
            <input
              value={loraVideo}
              onChange={(e) => setLoraVideo(e.target.value)}
              placeholder="e.g. hero_character_ltx23.safetensors"
              className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] font-mono text-slate-200"
            />
          </div>
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="block text-[10px] text-slate-400 mb-0.5">Trigger Word</label>
              <input
                value={loraTrigger}
                onChange={(e) => setLoraTrigger(e.target.value)}
                placeholder="vdp_character_form"
                className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] font-mono text-amber-200"
              />
            </div>
            <div>
              <label className="block text-[10px] text-slate-400 mb-0.5">Strength ({loraStrength.toFixed(2)})</label>
              <input
                type="range"
                min={0.1}
                max={1.4}
                step={0.05}
                value={loraStrength}
                onChange={(e) => setLoraStrength(Number(e.target.value))}
                className="w-full accent-amber-400 mt-1.5"
              />
            </div>
          </div>
        </div>

        <a
          href={form.target_media.length > 0 ? mediaUrl.loraDatasetExport(form.id) : undefined}
          onClick={(e) => {
            if (form.target_media.length === 0) {
              e.preventDefault()
              onToast('info', 'Generate or upload at least 1 Target Bank view first')
            }
          }}
          className={`w-full py-1.5 px-2.5 rounded-md border text-[11px] font-medium flex items-center justify-center gap-1.5 ${
            form.target_media.length > 0
              ? 'bg-amber-500/15 hover:bg-amber-500/25 border-amber-500/35 text-amber-200 cursor-pointer'
              : 'bg-[#121625] border-[#252c44] text-slate-500 cursor-not-allowed'
          }`}
        >
          <Download className="w-3.5 h-3.5" />
          Export Captioned LoRA Dataset (ZIP)
        </a>

        {/* Wave 2: 1-Click Local Character LoRA Training */}
        <div className="pt-2 border-t border-amber-500/20 space-y-2">
          <button
            type="button"
            onClick={() => setShowTrainer((v) => !v)}
            className="w-full flex items-center justify-between text-[11px] font-medium text-amber-200 hover:text-amber-100 cursor-pointer"
          >
            <span className="flex items-center gap-1.5">
              {showTrainer ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
              <Flame className="w-3.5 h-3.5 text-amber-400" />
              1-Click Train Character LoRA (Local GPU)
            </span>
            <span
              className={`text-[9px] px-1.5 py-0.5 rounded font-mono ${
                loraTrainers?.ai_toolkit?.installed
                  ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                  : 'bg-slate-800 text-slate-400 border border-slate-700'
              }`}
            >
              {loraTrainers?.ai_toolkit?.installed ? 'ai-toolkit ready' : 'setup needed'}
            </span>
          </button>

          {activeLoraJob && (
            <div className="p-2 rounded bg-amber-950/35 border border-amber-500/40 space-y-1.5">
              <div className="flex items-center justify-between text-[10px]">
                <span className="text-amber-200 font-medium truncate">{activeLoraJob.stage_label}</span>
                <button
                  type="button"
                  onClick={() => api.stopJob(activeLoraJob.id).catch(() => {})}
                  className="px-1.5 py-0.5 rounded bg-rose-500/20 hover:bg-rose-500/35 text-rose-200 border border-rose-500/40 flex items-center gap-1 cursor-pointer shrink-0"
                >
                  <Square className="w-2.5 h-2.5" />
                  Stop
                </button>
              </div>
              <div className="w-full h-1.5 rounded-full bg-[#1a2033] overflow-hidden">
                <div
                  style={{
                    width: `${
                      activeLoraJob.progress_total > 0
                        ? Math.min(100, Math.round((activeLoraJob.progress_current / activeLoraJob.progress_total) * 100))
                        : 8
                    }%`,
                  }}
                  className="h-full bg-gradient-to-r from-amber-500 to-fuchsia-500 transition-all"
                />
              </div>
              <div className="text-[9px] font-mono text-amber-300/80 flex justify-between">
                <span>
                  Step {activeLoraJob.progress_current} / {activeLoraJob.progress_total || trainSteps}
                </span>
                <span>{activeLoraJob.status}</span>
              </div>
            </div>
          )}

          {showTrainer && (
            <div className="space-y-2 p-2 rounded bg-[#0d111e] border border-[#242c47]">
              <div>
                <label className="block text-[10px] text-slate-400 mb-0.5">Target Model & Backend</label>
                <select
                  value={trainModel}
                  onChange={(e) => setTrainModel(e.target.value as any)}
                  className="w-full px-2 py-1 rounded bg-[#14192b] border border-[#2a3354] text-[11px] text-white"
                >
                  <option value="flux2_dev">FLUX.2 [dev] — ai-toolkit (Image Keyframe)</option>
                  <option value="qwen_edit_2511">Qwen-Image-Edit-2511 — ai-toolkit (Image Edit)</option>
                  <option value="ltx23">LTX-2.3 22B — musubi-tuner (Video)</option>
                  <option value="wan22_vace">Wan 2.2 VACE — musubi-tuner (Video)</option>
                </select>
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                <div>
                  <label className="block text-[9px] text-slate-400">Steps</label>
                  <input
                    type="number"
                    min={100}
                    max={6000}
                    step={100}
                    value={trainSteps}
                    onChange={(e) => setTrainSteps(Number(e.target.value))}
                    className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#14192b] border border-[#2a3354] text-[11px] font-mono text-white"
                  />
                </div>
                <div>
                  <label className="block text-[9px] text-slate-400">Rank</label>
                  <input
                    type="number"
                    min={4}
                    max={64}
                    step={4}
                    value={trainRank}
                    onChange={(e) => setTrainRank(Number(e.target.value))}
                    className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#14192b] border border-[#2a3354] text-[11px] font-mono text-white"
                  />
                </div>
                <div>
                  <label className="block text-[9px] text-slate-400">LR</label>
                  <input
                    type="number"
                    step={0.00005}
                    min={0.00001}
                    max={0.002}
                    value={trainLr}
                    onChange={(e) => setTrainLr(Number(e.target.value))}
                    className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#14192b] border border-[#2a3354] text-[11px] font-mono text-white"
                  />
                </div>
              </div>
              <label className="flex items-center gap-1.5 text-[10px] text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={trainAutoBind}
                  onChange={(e) => setTrainAutoBind(e.target.checked)}
                  className="accent-amber-400"
                />
                Auto-copy to ComfyUI models/loras/videepo &amp; bind on completion
              </label>

              {!trainerInstalled && (
                <div className="p-1.5 rounded bg-amber-950/40 border border-amber-500/35 text-[10px] text-amber-200 leading-snug">
                  {isImageTrainer ? 'ai-toolkit' : 'musubi-tuner'} is not installed yet. Run{' '}
                  <span className="font-mono text-amber-100">scripts\setup-lora-trainers.ps1</span> to install.
                </div>
              )}

              <button
                type="button"
                disabled={launchingTrain || !trainerInstalled || form.target_media.length === 0 || Boolean(activeLoraJob)}
                onClick={handleStartLoraTrain}
                className="w-full py-1.5 px-2.5 rounded-md bg-gradient-to-r from-amber-600 to-fuchsia-600 hover:brightness-110 text-white text-[11px] font-semibold flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-45"
              >
                <Flame className="w-3.5 h-3.5" />
                {launchingTrain
                  ? 'Queueing LoRA Job...'
                  : `Train ${trainModel} LoRA (${form.target_media.length} target img${form.target_media.length === 1 ? '' : 's'})`}
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Save / Delete */}
      <div className="flex gap-2">
        <button
          disabled={saving}
          onClick={handleSave}
          className="flex-1 py-2 rounded-md bg-violet-600 hover:bg-violet-500 text-white font-medium flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
        >
          <Save className="w-3.5 h-3.5" />
          {saving ? 'Saving...' : 'Save Changes'}
        </button>
        <button
          onClick={handleDeleteForm}
          title="Delete this form"
          className="px-2.5 py-2 rounded-md bg-rose-500/15 hover:bg-rose-500/25 text-rose-300 border border-rose-500/35 cursor-pointer"
        >
          <Trash2 className="w-3.5 h-3.5" />
        </button>
      </div>
    </div>
  )
}
