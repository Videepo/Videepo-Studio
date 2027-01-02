import { useEffect, useId, useMemo, useRef, useState, type FormEvent } from 'react'
import {
  Eye,
  Film,
  Layers,
  Loader2,
  Palette,
  Plus,
  Replace,
  Sparkles,
  Trash2,
  Wand2,
  X,
  Zap,
} from 'lucide-react'
import { api, mediaUrl, type NleClipItem } from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'
import type {
  Chunk,
  Project,
  StyleShiftBeat,
  StyleShiftBlockingMode,
  StyleShiftPropShape,
  StyleShiftScope,
  StyleShiftTransition,
} from '../../types/videepo'

interface StyleShiftDrawerProps {
  project: Project
  chunk: Chunk
  clipItem: NleClipItem
  timelineStartFrame: number
  overlayTracks: string[]
  onClose: () => void
  onToast: (kind: 'info' | 'success' | 'error', msg: string) => void
}

export function StyleShiftDrawer({
  project,
  chunk,
  clipItem,
  timelineStartFrame,
  overlayTracks,
  onClose,
  onToast,
}: StyleShiftDrawerProps) {
  const uid = useId()
  const titleId = `${uid}-title`
  const sourceMaskId = `${uid}-src-mask`
  const replacementPromptId = `${uid}-rep-prompt`
  const replacementFormSelectId = `${uid}-rep-form`
  const targetMaskId = `${uid}-tgt-mask`
  const occluderMaskId = `${uid}-occ-mask`
  const blockingModeId = `${uid}-blocking-mode`
  const propShapeId = `${uid}-prop-shape`
  const autoCleanPlateId = `${uid}-auto-cp`
  const trackSelectId = `${uid}-track`
  const outputTargetId = `${uid}-output-target`

  const sourceMaskRef = useRef<HTMLInputElement | null>(null)
  const replacementPromptRef = useRef<HTMLInputElement | null>(null)

  const characterBible = useVideepoStore((s) => s.characterBible)
  const health = useVideepoStore((s) => s.health)
  const refreshCharacters = useVideepoStore((s) => s.refreshCharacters)
  const jobs = useVideepoStore((s) => s.jobs)
  const upsertJobs = useVideepoStore((s) => s.upsertJobs)

  const styleProfiles = characterBible?.style_profiles || []
  const builtinPresets = characterBible?.builtin_style_presets || []
  const activeStyleId = characterBible?.active_style_profile_id || styleProfiles[0]?.id || ''
  const alternateStyles = styleProfiles.filter((sp) => sp.id !== activeStyleId)
  const defaultAltStyleId = alternateStyles[0]?.id || activeStyleId

  const totalFrames = Math.max(1, clipItem.out_frame - clipItem.in_frame)

  // Step 1: Target scope
  const [scope, setScope] = useState<StyleShiftScope>('sam3_mask')
  const [maskPrompt, setMaskPrompt] = useState('')
  const [maskSource, setMaskSource] = useState<'base_render' | 'source_clip' | 'composite'>('base_render')
  const [threshold, setThreshold] = useState(0.4)
  const [featherPx, setFeatherPx] = useState(3)
  const [dilatePx, setDilatePx] = useState(1)
  const [previewBusy, setPreviewBusy] = useState(false)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)

  // Phase 4: True Object & Character Replacement controls
  const [replacementPrompt, setReplacementPrompt] = useState('')
  const [replacementFormId, setReplacementFormId] = useState('')
  const [targetMaskPrompt, setTargetMaskPrompt] = useState('')
  const [autoCleanPlate, setAutoCleanPlate] = useState(true)
  const [cleanPlateDilatePx, setCleanPlateDilatePx] = useState(16)
  const [blockingMode, setBlockingMode] = useState<StyleShiftBlockingMode>('auto')
  const [occluderMaskPrompt, setOccluderMaskPrompt] = useState('')
  const [propShape, setPropShape] = useState<StyleShiftPropShape>('auto')
  const [validationError, setValidationError] = useState<string | null>(null)

  const blenderReady = Boolean(health?.blender?.available)
  const blenderLabel = blenderReady
    ? `Blender ${health?.blender?.version || '4.x'} (${health?.blender?.transport === 'gpu_agent' ? 'GPU Agent' : 'Local'})`
    : 'Not Installed (2D Fallback)'

  // Step 2: Style beats
  const [beats, setBeats] = useState<StyleShiftBeat[]>(() => [
    {
      start_frame: 0,
      end_frame: totalFrames,
      style_profile_id: defaultAltStyleId,
      reuse_base: false,
    },
  ])
  const [flashBeatLen, setFlashBeatLen] = useState<number>(8)
  const [seedingStyles, setSeedingStyles] = useState(false)

  // Step 3: Transition & track
  const [transition, setTransition] = useState<StyleShiftTransition>('hard_cut')
  const [transitionFrames, setTransitionFrames] = useState<number>(4)
  const [track, setTrack] = useState<string>(overlayTracks[overlayTracks.length - 1] || 'G2')
  const [outputTarget, setOutputTarget] = useState<'layer' | 'video_take'>('layer')
  const [submitting, setSubmitting] = useState(false)

  // Keep beat default synced if starter styles get seeded while drawer is open
  useEffect(() => {
    if (
      scope !== 'sam3_replace' &&
      beats.length === 1 &&
      beats[0].style_profile_id === activeStyleId &&
      alternateStyles.length > 0
    ) {
      setBeats([{ ...beats[0], style_profile_id: alternateStyles[0].id }])
    }
  }, [alternateStyles.length, scope])

  // Attached character names on this chunk for 1-click SAM3 prompt autofill
  const attachedCharChips = useMemo(() => {
    const fids = new Set(chunk.character_form_ids || [])
    const chips: { id: string; label: string; prompt: string }[] = []
    for (const c of characterBible?.characters || []) {
      for (const f of c.forms) {
        if (fids.has(f.id)) {
          chips.push({
            id: f.id,
            label: `${c.name} (${f.name})`,
            prompt: c.name,
          })
        }
      }
    }
    return chips
  }, [characterBible, chunk.character_form_ids])

  // All series Character Bible forms available to swap in as a replacement character
  const allCastForms = useMemo(() => {
    const rows: { id: string; label: string; charName: string; hasSheet: boolean; hasLora: boolean }[] = []
    for (const c of characterBible?.characters || []) {
      for (const f of c.forms) {
        rows.push({
          id: f.id,
          label: `${c.name} — ${f.name}`,
          charName: c.name,
          hasSheet: Boolean(f.primary_target_media || (f.target_media && f.target_media.length > 0)),
          hasLora: Boolean(f.lora_flux_name || f.lora_video_name),
        })
      }
    }
    return rows
  }, [characterBible])

  const selectedReplacementForm = useMemo(
    () => allCastForms.find((r) => r.id === replacementFormId) || null,
    [allCastForms, replacementFormId],
  )

  const autoTargetMaskPlaceholder = useMemo(() => {
    if (selectedReplacementForm) return `Auto: "${selectedReplacementForm.charName}"`
    const trimmed = replacementPrompt.trim()
    if (trimmed) return `Auto: "${trimmed.slice(0, 42)}"`
    return 'Auto-derived from replacement subject/object'
  }, [selectedReplacementForm, replacementPrompt])

  const activeShiftJob = jobs.find(
    (j) =>
      j.job_type === 'style_shift_layer' &&
      j.chunk_id === chunk.id &&
      (j.status === 'running' || j.status === 'queued'),
  )

  const styleById = useMemo(() => {
    const m = new Map<string, (typeof styleProfiles)[number]>()
    for (const sp of styleProfiles) m.set(sp.id, sp)
    return m
  }, [styleProfiles])

  const handleSelectScope = (nextScope: StyleShiftScope) => {
    setScope(nextScope)
    setValidationError(null)
    // When switching to sam3_replace, default a single untouched beat to the project's active style
    // so an in-universe object/character replacement matches the base scene unless the user picks another style.
    if (
      nextScope === 'sam3_replace' &&
      beats.length === 1 &&
      beats[0].start_frame === 0 &&
      beats[0].end_frame === totalFrames &&
      activeStyleId
    ) {
      setBeats([{ ...beats[0], style_profile_id: activeStyleId, reuse_base: false }])
    }
  }

  const handleSeedStarterStyles = async () => {
    setSeedingStyles(true)
    try {
      const existing = new Set(styleProfiles.map((sp) => sp.preset_key).filter(Boolean))
      const missing = builtinPresets.map((p) => p.preset_key).filter((k) => !existing.has(k))
      if (missing.length === 0) return
      const res = await api.seedStylePresets(project.id, {
        preset_keys: missing,
        activate_last: false,
      })
      await refreshCharacters()
      onToast('success', `Added ${res.created_count} art style preset(s) to this series`)
    } catch (err: any) {
      onToast('error', err?.message || 'Failed to seed art style presets')
    } finally {
      setSeedingStyles(false)
    }
  }

  const handleQuickEeaaoFlash = () => {
    const pool =
      alternateStyles.length > 0
        ? alternateStyles.filter((s) => s.preset_key !== 'strict_photoreal_nosheets')
        : styleProfiles
    const cycle = pool.length > 0 ? pool : styleProfiles
    if (cycle.length === 0) return
    const step = Math.max(4, Math.min(flashBeatLen, totalFrames))
    // Optional brief bookend on longer clips (> 3 * step) so base clip leads into the multiverse burst
    const bookend = totalFrames >= step * 4 ? Math.min(step, Math.floor(totalFrames / 5)) : 0
    const next: StyleShiftBeat[] = []
    if (bookend > 0 && activeStyleId) {
      next.push({ start_frame: 0, end_frame: bookend, style_profile_id: activeStyleId, reuse_base: true })
    }
    let cur = bookend
    const endLim = bookend > 0 ? totalFrames - bookend : totalFrames
    let idx = 0
    while (cur < endLim) {
      const nxt = Math.min(endLim, cur + step)
      const sp = cycle[idx % cycle.length]
      next.push({
        start_frame: cur,
        end_frame: nxt,
        style_profile_id: sp.id,
        reuse_base: false,
      })
      cur = nxt
      idx += 1
    }
    if (bookend > 0 && endLim < totalFrames && activeStyleId) {
      next.push({ start_frame: endLim, end_frame: totalFrames, style_profile_id: activeStyleId, reuse_base: true })
    }
    setBeats(next)
  }

  const handleAddBeat = () => {
    const lastEnd = beats.length > 0 ? beats[beats.length - 1].end_frame : 0
    if (lastEnd >= totalFrames) {
      const prev = beats[beats.length - 1]
      const span = prev.end_frame - prev.start_frame
      if (span < 2) return
      const mid = prev.start_frame + Math.floor(span / 2)
      const nextStyle =
        alternateStyles[beats.length % Math.max(1, alternateStyles.length)]?.id || defaultAltStyleId
      setBeats([
        ...beats.slice(0, -1),
        { ...prev, end_frame: mid },
        { start_frame: mid, end_frame: prev.end_frame, style_profile_id: nextStyle, reuse_base: false },
      ])
      return
    }
    const nextStyle =
      alternateStyles[beats.length % Math.max(1, alternateStyles.length)]?.id || defaultAltStyleId
    setBeats([
      ...beats,
      {
        start_frame: lastEnd,
        end_frame: Math.min(totalFrames, lastEnd + Math.max(4, flashBeatLen)),
        style_profile_id: nextStyle,
        reuse_base: false,
      },
    ])
  }

  const handlePreviewMask = async () => {
    if (!maskPrompt.trim()) {
      const msg =
        scope === 'sam3_replace'
          ? 'Enter the source subject or object to remove from G1 first.'
          : 'Enter a concrete object/clothing prompt (e.g. "red jacket") first.'
      setValidationError(msg)
      sourceMaskRef.current?.focus()
      return
    }
    setValidationError(null)
    setPreviewBusy(true)
    try {
      const res = await api.previewNleStyleShiftMask(project.id, {
        chunk_id: chunk.id,
        video_take_id: clipItem.video_take_id || undefined,
        in_frame: clipItem.in_frame,
        out_frame: clipItem.out_frame,
        mask_prompt: maskPrompt.trim(),
        mask_source: maskSource,
        threshold,
      })
      setPreviewUrl(mediaUrl.nleLayerPreview(project.id, res.preview_file))
      onToast('success', `SAM3 mask locked across ${res.frame_count} frames — inspect contact strip below.`)
    } catch (err: any) {
      onToast('error', err?.message || 'SAM3 mask preview failed')
    } finally {
      setPreviewBusy(false)
    }
  }

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    setValidationError(null)

    if ((scope === 'sam3_mask' || scope === 'sam3_replace') && !maskPrompt.trim()) {
      const msg =
        scope === 'sam3_replace'
          ? 'Enter the source object or character to remove from G1 (e.g. "cartoon pilot" or "wooden ship wheel").'
          : 'Enter an object, clothing item, or character prompt for SAM3 masking.'
      setValidationError(msg)
      sourceMaskRef.current?.focus()
      return
    }
    if (scope === 'sam3_replace' && !replacementPrompt.trim() && !replacementFormId) {
      setValidationError('Enter a replacement description or select a Character Bible cast member to swap in.')
      replacementPromptRef.current?.focus()
      return
    }
    if (beats.length === 0) {
      setValidationError('Add at least one style beat.')
      return
    }

    setSubmitting(true)
    try {
      const isReplace = scope === 'sam3_replace'
      const res = await api.queueNleStyleShiftLayer(project.id, {
        chunk_id: chunk.id,
        video_take_id: clipItem.video_take_id || undefined,
        in_frame: clipItem.in_frame,
        out_frame: clipItem.out_frame,
        start_frame: timelineStartFrame,
        track,
        output_target: scope === 'full_frame' ? outputTarget : 'layer',
        scope,
        mask_prompt: scope !== 'full_frame' ? maskPrompt.trim() : null,
        source_mask_prompt: isReplace ? maskPrompt.trim() : null,
        target_mask_prompt: isReplace ? targetMaskPrompt.trim() || null : null,
        replacement_prompt: isReplace ? replacementPrompt.trim() || null : null,
        replacement_character_form_id: isReplace ? replacementFormId || null : null,
        auto_clean_plate: isReplace ? autoCleanPlate : true,
        clean_plate_dilate_px: isReplace ? cleanPlateDilatePx : 16,
        blocking_mode: isReplace ? blockingMode : 'auto',
        occluder_mask_prompt: isReplace ? occluderMaskPrompt.trim() || null : null,
        prop_shape: isReplace ? propShape : 'auto',
        mask_source: maskSource,
        threshold,
        feather_px: featherPx,
        dilate_px: dilatePx,
        transition,
        transition_frames: transitionFrames,
        beats,
      })
      upsertJobs([res.job])
      onToast(
        'info',
        isReplace
          ? `Queued Object/Character Replacement → ${res.track}${autoCleanPlate ? ' (+ G1 Clean Plate)' : ''}`
          : scope === 'sam3_mask'
            ? `Queued SAM3 Style Shift onto ${res.track} (${res.beats.length} beat${res.beats.length === 1 ? '' : 's'})`
            : `Queued Full-Frame EEAAO Style Shift (${res.beats.length} beat${res.beats.length === 1 ? '' : 's'})`,
      )
      onClose()
    } catch (err: any) {
      onToast('error', err?.message || 'Failed to queue Style Shift job')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4"
    >
      <form
        onClick={(e) => e.stopPropagation()}
        onSubmit={handleSubmit}
        noValidate
        className="w-full max-w-2xl max-h-[90vh] rounded-2xl bg-[#101422] border border-fuchsia-500/45 shadow-2xl flex flex-col overflow-hidden text-xs"
      >
        {/* Header */}
        <div className="px-4 py-3 border-b border-[#232b45] bg-[#0c101b] flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-violet-600 to-fuchsia-600 flex items-center justify-center text-white shrink-0">
              {scope === 'sam3_replace' ? <Replace className="w-4 h-4" /> : <Zap className="w-4 h-4" />}
            </div>
            <div className="min-w-0">
              <h2 id={titleId} className="text-sm font-semibold text-white truncate">
                {scope === 'sam3_replace' ? 'Object & Character Replace' : 'EEAAO Style Shift'} — Chunk #
                {String(chunk.chunk_index).padStart(4, '0')}
              </h2>
              <p className="text-[10.5px] text-slate-400">
                Range f{clipItem.in_frame}–f{clipItem.out_frame} ({totalFrames}f) ·{' '}
                {scope === 'sam3_replace'
                  ? 'G1 Clean Plate + Silhouette-Free Swap + Target-Side SAM3 Alpha'
                  : '1:1 MiniMax H3 motion lock'}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close drawer"
            className="p-1.5 rounded-lg bg-[#191f33] hover:bg-[#232b45] text-slate-300 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {activeShiftJob && (
            <div
              role="status"
              aria-live="polite"
              className="p-2.5 rounded-lg bg-fuchsia-950/35 border border-fuchsia-500/45 flex items-center gap-2 text-[11px] text-fuchsia-100"
            >
              <Loader2 className="w-3.5 h-3.5 animate-spin text-fuchsia-300 shrink-0" />
              <span className="truncate flex-1">{activeShiftJob.stage_label}</span>
              {activeShiftJob.progress_total > 0 && (
                <span className="font-mono text-[10px] text-fuchsia-200">
                  {activeShiftJob.progress_current}/{activeShiftJob.progress_total}
                </span>
              )}
            </div>
          )}

          {validationError && (
            <div
              role="alert"
              className="p-2.5 rounded-lg bg-rose-950/45 border border-rose-500/50 text-[11px] text-rose-100"
            >
              {validationError}
            </div>
          )}

          {/* Step 1: Target Scope */}
          <fieldset className="p-3 rounded-xl bg-[#151a2b] border border-[#252e4a] space-y-2.5">
            <legend className="text-[10px] uppercase tracking-wider text-violet-300 font-semibold px-1">
              1. Target Scope
            </legend>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
              <button
                type="button"
                aria-pressed={scope === 'sam3_mask'}
                onClick={() => handleSelectScope('sam3_mask')}
                className={`p-2.5 rounded-lg border text-left cursor-pointer transition-colors ${
                  scope === 'sam3_mask'
                    ? 'bg-fuchsia-600/20 border-fuchsia-400/65 text-white'
                    : 'bg-[#0c101b] border-[#242c47] text-slate-400 hover:text-slate-200'
                }`}
              >
                <div className="font-semibold text-[11px] flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5 text-fuchsia-300 shrink-0" />
                  Style Shift (SAM3)
                </div>
                <p className="text-[10px] text-slate-400 mt-0.5 leading-snug">
                  Keep shape &amp; restyle one object, garment, or character onto {track}.
                </p>
              </button>
              <button
                type="button"
                aria-pressed={scope === 'sam3_replace'}
                onClick={() => handleSelectScope('sam3_replace')}
                className={`p-2.5 rounded-lg border text-left cursor-pointer transition-colors ${
                  scope === 'sam3_replace'
                    ? 'bg-cyan-600/20 border-cyan-400/65 text-white'
                    : 'bg-[#0c101b] border-[#242c47] text-slate-400 hover:text-slate-200'
                }`}
              >
                <div className="font-semibold text-[11px] flex items-center gap-1.5">
                  <Replace className="w-3.5 h-3.5 text-cyan-300 shrink-0" />
                  Replace Object / Char
                </div>
                <p className="text-[10px] text-slate-400 mt-0.5 leading-snug">
                  Clean-plate G1 + silhouette-changing swap + target-side alpha on {track}.
                </p>
              </button>
              <button
                type="button"
                aria-pressed={scope === 'full_frame'}
                onClick={() => handleSelectScope('full_frame')}
                className={`p-2.5 rounded-lg border text-left cursor-pointer transition-colors ${
                  scope === 'full_frame'
                    ? 'bg-violet-600/25 border-violet-400/65 text-white'
                    : 'bg-[#0c101b] border-[#242c47] text-slate-400 hover:text-slate-200'
                }`}
              >
                <div className="font-semibold text-[11px] flex items-center gap-1.5">
                  <Film className="w-3.5 h-3.5 text-violet-300 shrink-0" />
                  Whole Frame
                </div>
                <p className="text-[10px] text-slate-400 mt-0.5 leading-snug">
                  Rapid multiverse flash-cut or ripple across the full frame in pose lock.
                </p>
              </button>
            </div>

            {(scope === 'sam3_mask' || scope === 'sam3_replace') && (
              <div className="space-y-2.5 pt-2 border-t border-[#222a44]">
                {/* Source mask prompt */}
                <div className="space-y-1">
                  <label htmlFor={sourceMaskId} className="block text-[10.5px] font-medium text-slate-200">
                    {scope === 'sam3_replace' ? 'Remove from G1 (Source SAM3 Mask)' : 'Target to Mask (SAM3)'}{' '}
                    <span aria-hidden="true" className="text-rose-400">
                      *
                    </span>
                  </label>
                  <div className="flex gap-1.5">
                    <input
                      ref={sourceMaskRef}
                      id={sourceMaskId}
                      name="source_mask_prompt"
                      value={maskPrompt}
                      onChange={(e) => {
                        setMaskPrompt(e.target.value)
                        if (validationError) setValidationError(null)
                      }}
                      placeholder={
                        scope === 'sam3_replace'
                          ? "What to erase from G1 (e.g. 'cartoon pilot', 'wooden ship wheel')"
                          : "Concrete target to mask (e.g. 'red leather jacket', 'sunglasses')"
                      }
                      required
                      aria-invalid={Boolean(validationError && !maskPrompt.trim())}
                      className="flex-1 px-2.5 py-1.5 rounded bg-[#0c0f18] border border-fuchsia-500/40 text-xs text-white placeholder:text-slate-500"
                    />
                    <button
                      type="button"
                      disabled={previewBusy || !maskPrompt.trim()}
                      onClick={handlePreviewMask}
                      title="Run SAM3 tracking on this clip slice and preview a 6-frame lock contact strip"
                      className="px-2.5 py-1.5 rounded bg-fuchsia-600/25 hover:bg-fuchsia-500/40 border border-fuchsia-400/45 text-fuchsia-100 text-[11px] font-medium flex items-center gap-1.5 cursor-pointer disabled:opacity-45 shrink-0"
                    >
                      {previewBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Eye className="w-3.5 h-3.5" />}
                      {scope === 'sam3_replace' ? 'Preview Source' : 'Preview Mask'}
                    </button>
                  </div>
                </div>

                {attachedCharChips.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1 text-[10px]">
                    <span className="text-slate-400 mr-1">Cast on chunk:</span>
                    {attachedCharChips.map((c) => (
                      <button
                        key={c.id}
                        type="button"
                        onClick={() => {
                          setMaskPrompt(c.prompt)
                          if (validationError) setValidationError(null)
                        }}
                        className="px-2 py-0.5 rounded-full bg-violet-500/15 hover:bg-violet-500/30 border border-violet-500/35 text-violet-200 cursor-pointer"
                      >
                        {c.label}
                      </button>
                    ))}
                  </div>
                )}

                {scope === 'sam3_replace' && (
                  <div className="space-y-2.5 pt-2 border-t border-[#222a44]">
                    {/* Replacement prompt + optional Cast swap */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      <div className="space-y-1">
                        <label htmlFor={replacementPromptId} className="block text-[10.5px] font-medium text-cyan-200">
                          Replace With (New Object / Character){' '}
                          {!replacementFormId && (
                            <span aria-hidden="true" className="text-rose-400">
                              *
                            </span>
                          )}
                        </label>
                        <input
                          ref={replacementPromptRef}
                          id={replacementPromptId}
                          name="replacement_prompt"
                          value={replacementPrompt}
                          onChange={(e) => {
                            setReplacementPrompt(e.target.value)
                            if (validationError) setValidationError(null)
                          }}
                          placeholder="e.g. 'glowing cyan holographic sci-fi ship helm'"
                          aria-invalid={Boolean(validationError && !replacementPrompt.trim() && !replacementFormId)}
                          className="w-full px-2.5 py-1.5 rounded bg-[#0c0f18] border border-cyan-500/40 text-xs text-white placeholder:text-slate-500"
                        />
                      </div>
                      <div className="space-y-1">
                        <label
                          htmlFor={replacementFormSelectId}
                          className="block text-[10.5px] font-medium text-slate-200"
                        >
                          Or Swap in Cast Member (Optional)
                        </label>
                        <select
                          id={replacementFormSelectId}
                          name="replacement_character_form_id"
                          value={replacementFormId}
                          onChange={(e) => {
                            setReplacementFormId(e.target.value)
                            if (validationError) setValidationError(null)
                          }}
                          className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a3352] text-xs text-slate-100"
                        >
                          <option value="">None — use text description only</option>
                          {allCastForms.map((cf) => (
                            <option key={cf.id} value={cf.id}>
                              {cf.label}
                              {cf.hasSheet ? ' [Sheet]' : ''}
                              {cf.hasLora ? ' [LoRA]' : ''}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-2 p-2 rounded-lg bg-cyan-950/20 border border-cyan-500/30">
                      <label
                        htmlFor={autoCleanPlateId}
                        className="flex items-center gap-2 text-[11px] text-cyan-100 cursor-pointer"
                      >
                        <input
                          id={autoCleanPlateId}
                          name="auto_clean_plate"
                          type="checkbox"
                          checked={autoCleanPlate}
                          onChange={(e) => setAutoCleanPlate(e.target.checked)}
                          className="accent-cyan-400"
                        />
                        <span>
                          Auto Clean-Plate G1{' '}
                          <span className="text-[10px] text-slate-400">
                            (non-destructive take erases old silhouette behind {track})
                          </span>
                        </span>
                      </label>
                      <span className="text-[9.5px] font-mono text-cyan-300/90">
                        {blockingMode === 'motion_guide_2d'
                          ? '2D Silhouette-Free Guide'
                          : `3D IK + Holdout: ${blenderLabel}`}
                      </span>
                    </div>

                    <div className="space-y-1">
                      <label htmlFor={occluderMaskId} className="block text-[10.5px] font-medium text-slate-300">
                        Foreground Prop / 3D Z-Holdout Occluder{' '}
                        <span className="text-[10px] font-normal text-slate-400">
                          (optional — e.g. &lsquo;wooden ship wheel&rsquo;, &lsquo;bridge console&rsquo;)
                        </span>
                      </label>
                      <input
                        id={occluderMaskId}
                        name="occluder_mask_prompt"
                        value={occluderMaskPrompt}
                        onChange={(e) => setOccluderMaskPrompt(e.target.value)}
                        placeholder="Optional foreground prop that passes in front of or is gripped by the new character"
                        className="w-full px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a3352] text-xs text-white placeholder:text-slate-500"
                      />
                    </div>
                  </div>
                )}

                {previewUrl && (
                  <div className="p-2 rounded-lg bg-[#0b0e17] border border-fuchsia-500/40 space-y-1">
                    <div className="text-[10px] text-fuchsia-200 font-medium">
                      SAM3 Source Mask Lock Preview (magenta ={' '}
                      {scope === 'sam3_replace' ? 'region erased from G1' : 'style-shifted region'})
                    </div>
                    <img
                      src={previewUrl}
                      alt="SAM3 mask preview strip"
                      className="w-full rounded border border-[#252e4a] object-contain"
                    />
                  </div>
                )}

                <details className="text-[10px] text-slate-400">
                  <summary className="cursor-pointer hover:text-slate-200 select-none">
                    {scope === 'sam3_replace'
                      ? 'Mask & Clean-Plate Tuning (target alpha prompt, clean-plate dilate, threshold, feather)'
                      : 'Mask Tuning (source, threshold, edge feather & dilate)'}
                  </summary>
                  <div className="space-y-2 pt-2">
                    {scope === 'sam3_replace' && (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                        <div>
                          <label htmlFor={targetMaskId} className="block text-[9.5px] text-slate-300 mb-0.5">
                            Target SAM3 Alpha Prompt (extracted on NEW render)
                          </label>
                          <input
                            id={targetMaskId}
                            name="target_mask_prompt"
                            value={targetMaskPrompt}
                            onChange={(e) => setTargetMaskPrompt(e.target.value)}
                            placeholder={autoTargetMaskPlaceholder}
                            className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a3352] text-[10.5px] text-white placeholder:text-slate-500"
                          />
                        </div>
                        <div>
                          <label className="block text-[9.5px] text-slate-300 mb-0.5">
                            Clean-Plate Dilate ({cleanPlateDilatePx}px — hides ears/tails/spokes)
                          </label>
                          <input
                            type="range"
                            min={4}
                            max={48}
                            step={2}
                            value={cleanPlateDilatePx}
                            onChange={(e) => setCleanPlateDilatePx(Number(e.target.value))}
                            className="w-full accent-cyan-400"
                          />
                        </div>
                        <div>
                          <label htmlFor={blockingModeId} className="block text-[9.5px] text-slate-300 mb-0.5">
                            3D Blocking Engine ({blenderLabel})
                          </label>
                          <select
                            id={blockingModeId}
                            value={blockingMode}
                            onChange={(e) => setBlockingMode(e.target.value as StyleShiftBlockingMode)}
                            className="w-full px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a3352] text-[10.5px] text-white"
                          >
                            <option value="auto">Auto (Blender 3D IK for cast/prop swaps)</option>
                            <option value="blender_3d">Force Headless Blender 3D IK + Holdout</option>
                            <option value="motion_guide_2d">2D Silhouette-Free Guide (No 3D rig)</option>
                          </select>
                        </div>
                        <div>
                          <label htmlFor={propShapeId} className="block text-[9.5px] text-slate-300 mb-0.5">
                            Foreground Prop 3D Proxy Shape
                          </label>
                          <select
                            id={propShapeId}
                            value={propShape}
                            onChange={(e) => setPropShape(e.target.value as StyleShiftPropShape)}
                            className="w-full px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a3352] text-[10.5px] text-white"
                          >
                            <option value="auto">Auto (Wheel / Box from SAM3 aspect)</option>
                            <option value="wheel">Spoked Wheel / Helm (Toroidal IK)</option>
                            <option value="box">Console / Table / Wall Slab</option>
                            <option value="cylinder">Pillar / Barrel / Pole</option>
                          </select>
                        </div>
                      </div>
                    )}

                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                      <div>
                        <label className="block text-[9.5px] text-slate-400 mb-0.5">Track Source</label>
                        <select
                          value={maskSource}
                          onChange={(e) => setMaskSource(e.target.value as 'base_render' | 'source_clip' | 'composite')}
                          className="w-full px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a3352] text-[10.5px] text-white"
                        >
                          <option value="base_render">G1 Base Render</option>
                          <option value="composite">G1 + Lower G2+ Layers</option>
                          <option value="source_clip">V1 Source Clip</option>
                        </select>
                      </div>
                      <div>
                        <label className="block text-[9.5px] text-slate-400 mb-0.5">
                          SAM3 Thresh ({threshold.toFixed(2)})
                        </label>
                        <input
                          type="range"
                          min={0.15}
                          max={0.85}
                          step={0.05}
                          value={threshold}
                          onChange={(e) => setThreshold(Number(e.target.value))}
                          className="w-full accent-fuchsia-400"
                        />
                      </div>
                      <div>
                        <label className="block text-[9.5px] text-slate-400 mb-0.5">Feather ({featherPx}px)</label>
                        <input
                          type="range"
                          min={0}
                          max={12}
                          step={1}
                          value={featherPx}
                          onChange={(e) => setFeatherPx(Number(e.target.value))}
                          className="w-full accent-fuchsia-400"
                        />
                      </div>
                      <div>
                        <label className="block text-[9.5px] text-slate-400 mb-0.5">
                          Alpha Dilate ({dilatePx > 0 ? `+${dilatePx}` : dilatePx}px)
                        </label>
                        <input
                          type="range"
                          min={-4}
                          max={8}
                          step={1}
                          value={dilatePx}
                          onChange={(e) => setDilatePx(Number(e.target.value))}
                          className="w-full accent-fuchsia-400"
                        />
                      </div>
                    </div>
                  </div>
                </details>
              </div>
            )}
          </fieldset>

          {/* Step 2: Style Beats */}
          <fieldset className="p-3 rounded-xl bg-[#151a2b] border border-[#252e4a] space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <legend className="text-[10px] uppercase tracking-wider text-violet-300 font-semibold flex items-center gap-1.5 px-1">
                <Palette className="w-3.5 h-3.5" />
                2. {scope === 'sam3_replace' ? `Replacement Style Beats (${beats.length})` : `Style Beats (${beats.length})`}
              </legend>
              <div className="flex flex-wrap items-center gap-1.5">
                {styleProfiles.length <= 1 && builtinPresets.length > 1 && (
                  <button
                    type="button"
                    disabled={seedingStyles}
                    onClick={handleSeedStarterStyles}
                    className="px-2 py-0.5 rounded bg-emerald-600/25 hover:bg-emerald-500/40 border border-emerald-400/45 text-emerald-100 text-[10px] font-medium cursor-pointer disabled:opacity-45"
                  >
                    {seedingStyles ? 'Adding...' : '+ Seed Starter Art Styles'}
                  </button>
                )}
                <div className="flex items-center gap-1 bg-[#0c101b] border border-violet-500/35 rounded px-1.5 py-0.5">
                  <select
                    value={flashBeatLen}
                    onChange={(e) => setFlashBeatLen(Number(e.target.value))}
                    className="bg-transparent text-[10px] text-violet-200 focus:outline-none cursor-pointer"
                    title="Frames per beat for Quick EEAAO Flash"
                  >
                    <option value={6} className="bg-[#0e1220]">6f</option>
                    <option value={8} className="bg-[#0e1220]">8f</option>
                    <option value={12} className="bg-[#0e1220]">12f</option>
                  </select>
                  <button
                    type="button"
                    onClick={handleQuickEeaaoFlash}
                    title="Auto-split clip into rapid alternating multiverse art-style beats"
                    className="px-1.5 py-0.5 rounded bg-violet-600/35 hover:bg-violet-500/55 text-violet-100 text-[10px] font-semibold flex items-center gap-1 cursor-pointer"
                  >
                    <Sparkles className="w-2.5 h-2.5" />
                    Quick EEAAO Flash
                  </button>
                </div>
                <button
                  type="button"
                  onClick={handleAddBeat}
                  className="px-2 py-0.5 rounded bg-[#1d243b] hover:bg-[#273150] border border-[#313e63] text-slate-200 text-[10px] flex items-center gap-1 cursor-pointer"
                >
                  <Plus className="w-3 h-3" />
                  Beat
                </button>
              </div>
            </div>

            {/* Compact Colored Visual Beat Timeline Bar */}
            <div className="h-5 w-full rounded-md overflow-hidden bg-[#0a0d16] border border-[#242c47] flex">
              {beats.map((b, idx) => {
                const sp = styleById.get(b.style_profile_id)
                const pct = Math.max(2, ((b.end_frame - b.start_frame) / totalFrames) * 100)
                const col = b.reuse_base ? '#475569' : sp?.accent_color || '#8b5cf6'
                return (
                  <div
                    key={idx}
                    style={{ width: `${pct}%`, backgroundColor: `${col}cc` }}
                    title={`Beat ${idx + 1}: f${b.start_frame}–f${b.end_frame} (${b.reuse_base ? 'Base' : sp?.name || b.style_profile_id})`}
                    className="h-full border-r border-black/40 flex items-center justify-center text-[9px] font-semibold text-white truncate px-1"
                  >
                    {b.reuse_base ? 'Base' : sp?.name?.split(' ')[0] || 'Style'}
                  </div>
                )
              })}
            </div>

            {/* Editable Beat Rows */}
            <div className="space-y-1.5 max-h-48 overflow-y-auto pr-0.5">
              {beats.map((b, idx) => (
                <div
                  key={idx}
                  className="flex flex-wrap items-center gap-1.5 p-1.5 rounded-lg bg-[#0c101b] border border-[#222a44]"
                >
                  <span className="text-[10px] font-mono text-slate-500 w-5">#{idx + 1}</span>
                  <input
                    type="number"
                    min={0}
                    max={totalFrames - 1}
                    value={b.start_frame}
                    onChange={(e) => {
                      const val = Math.max(0, Math.min(totalFrames - 1, Number(e.target.value) || 0))
                      setBeats((prev) =>
                        prev.map((x, i) =>
                          i === idx ? { ...x, start_frame: val, end_frame: Math.max(val + 1, x.end_frame) } : x,
                        ),
                      )
                    }}
                    className="w-14 px-1.5 py-0.5 rounded bg-[#14192a] border border-[#2a3352] text-[10.5px] font-mono text-white"
                    title="Beat start frame (relative to clip)"
                  />
                  <span className="text-slate-500 text-[10px]">→</span>
                  <input
                    type="number"
                    min={1}
                    max={totalFrames}
                    value={b.end_frame}
                    onChange={(e) => {
                      const val = Math.max(
                        b.start_frame + 1,
                        Math.min(totalFrames, Number(e.target.value) || totalFrames),
                      )
                      setBeats((prev) => prev.map((x, i) => (i === idx ? { ...x, end_frame: val } : x)))
                    }}
                    className="w-14 px-1.5 py-0.5 rounded bg-[#14192a] border border-[#2a3352] text-[10.5px] font-mono text-white"
                    title="Beat end frame (exclusive, relative to clip)"
                  />
                  <select
                    disabled={Boolean(b.reuse_base)}
                    value={b.style_profile_id}
                    onChange={(e) =>
                      setBeats((prev) =>
                        prev.map((x, i) => (i === idx ? { ...x, style_profile_id: e.target.value } : x)),
                      )
                    }
                    className="flex-1 min-w-[140px] px-2 py-0.5 rounded bg-[#14192a] border border-[#2a3352] text-[11px] text-slate-100 disabled:opacity-45"
                  >
                    {styleProfiles.map((sp) => (
                      <option key={sp.id} value={sp.id}>
                        {sp.name}
                      </option>
                    ))}
                  </select>
                  <label
                    className="flex items-center gap-1 text-[10px] text-slate-300 cursor-pointer shrink-0"
                    title={
                      scope === 'sam3_replace'
                        ? 'Leave replacement layer transparent during this span (shows clean plate)'
                        : 'Slice directly from existing G1 base clip (0 GPU seconds)'
                    }
                  >
                    <input
                      type="checkbox"
                      checked={Boolean(b.reuse_base)}
                      onChange={(e) =>
                        setBeats((prev) =>
                          prev.map((x, i) => (i === idx ? { ...x, reuse_base: e.target.checked } : x)),
                        )
                      }
                      className="accent-cyan-400"
                    />
                    {scope === 'sam3_replace' ? 'Hide' : 'Base'}
                  </label>
                  {beats.length > 1 && (
                    <button
                      type="button"
                      onClick={() => setBeats((prev) => prev.filter((_, i) => i !== idx))}
                      aria-label={`Remove beat ${idx + 1}`}
                      className="p-1 text-slate-500 hover:text-rose-300 cursor-pointer"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  )}
                </div>
              ))}
            </div>
          </fieldset>

          {/* Step 3: Transition & Output */}
          <fieldset className="p-3 rounded-xl bg-[#151a2b] border border-[#252e4a] space-y-2.5">
            <legend className="text-[10px] uppercase tracking-wider text-violet-300 font-semibold px-1">
              3. Transition &amp; Output Track
            </legend>
            <div className="grid grid-cols-3 gap-1.5">
              {(
                [
                  ['hard_cut', 'Hard Cut', 'Crisp EEAAO flash'],
                  ['flash_pop', 'Flash Pop', '1–2f energy pop'],
                  ['ripple_wipe', 'Ripple Wipe', 'Spatial wave sweep'],
                ] as const
              ).map(([id, title, sub]) => (
                <button
                  key={id}
                  type="button"
                  aria-pressed={transition === id}
                  onClick={() => setTransition(id)}
                  className={`p-2 rounded-lg border text-left cursor-pointer transition-colors ${
                    transition === id
                      ? 'bg-violet-600/25 border-violet-400/65 text-white'
                      : 'bg-[#0c101b] border-[#242c47] text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <div className="text-[11px] font-semibold">{title}</div>
                  <div className="text-[9.5px] text-slate-400">{sub}</div>
                </button>
              ))}
            </div>

            {transition === 'ripple_wipe' && (
              <div className="flex items-center gap-2 text-[10.5px] text-slate-300">
                <span className="shrink-0">Ripple duration:</span>
                <input
                  type="range"
                  min={2}
                  max={12}
                  step={1}
                  value={transitionFrames}
                  onChange={(e) => setTransitionFrames(Number(e.target.value))}
                  className="flex-1 accent-violet-400"
                />
                <span className="font-mono text-violet-200 w-8">{transitionFrames}f</span>
              </div>
            )}

            <div className="grid grid-cols-2 gap-2 pt-1">
              {scope === 'full_frame' && (
                <div>
                  <label htmlFor={outputTargetId} className="block text-[10px] text-slate-400 mb-0.5">
                    Destination
                  </label>
                  <select
                    id={outputTargetId}
                    value={outputTarget}
                    onChange={(e) => setOutputTarget(e.target.value as 'layer' | 'video_take')}
                    className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a3352] text-[11px] text-white"
                  >
                    <option value="layer">Overlay Layer Track (Toggleable)</option>
                    <option value="video_take">New G1 Video Take (Non-Destructive)</option>
                  </select>
                </div>
              )}
              {(scope !== 'full_frame' || outputTarget === 'layer') && (
                <div className={scope !== 'full_frame' ? 'col-span-2' : ''}>
                  <label htmlFor={trackSelectId} className="block text-[10px] text-slate-400 mb-0.5">
                    {scope === 'sam3_replace' ? 'Replacement Overlay Track' : 'Overlay Track'}
                  </label>
                  <select
                    id={trackSelectId}
                    value={track}
                    onChange={(e) => setTrack(e.target.value)}
                    className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a3352] text-[11px] font-mono text-fuchsia-200"
                  >
                    {Array.from(new Set([...overlayTracks, 'G2', 'G3', 'G4'])).map((tr) => (
                      <option key={tr} value={tr}>
                        {tr} (Transparent WebM Alpha)
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>
          </fieldset>
        </div>

        {/* Footer */}
        <div className="px-4 py-3 border-t border-[#232b45] bg-[#0c101b] flex items-center justify-between gap-3">
          <div className="text-[10px] text-slate-400">
            {scope === 'sam3_replace'
              ? `${autoCleanPlate ? 'G1 Clean Plate + ' : ''}${beats.filter((b) => !b.reuse_base).length} replacement beat(s) → ${track}`
              : `${beats.filter((b) => !b.reuse_base).length} alternate beat(s) to render · ${beats.filter((b) => b.reuse_base).length} reused from base (0 GPU)`}
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              className="px-3 py-1.5 rounded-lg bg-[#191f33] hover:bg-[#232b45] text-slate-300 text-xs cursor-pointer"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={submitting}
              className={`px-4 py-1.5 rounded-lg text-white text-xs font-semibold flex items-center gap-1.5 cursor-pointer disabled:opacity-45 ${
                scope === 'sam3_replace'
                  ? 'bg-gradient-to-r from-cyan-600 to-fuchsia-600 hover:from-cyan-500 hover:to-fuchsia-500'
                  : 'bg-gradient-to-r from-violet-600 to-fuchsia-600 hover:from-violet-500 hover:to-fuchsia-500'
              }`}
            >
              {submitting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Wand2 className="w-3.5 h-3.5" />}
              {submitting
                ? 'Queueing...'
                : scope === 'sam3_replace'
                  ? `Replace → ${track}${autoCleanPlate ? ' (+ G1 Clean Plate)' : ''}`
                  : scope === 'sam3_mask'
                    ? `Generate ${track} Style Shift`
                    : outputTarget === 'video_take'
                      ? 'Render New EEAAO Take'
                      : `Generate ${track} EEAAO Layer`}
            </button>
          </div>
        </div>
      </form>
    </div>
  )
}
