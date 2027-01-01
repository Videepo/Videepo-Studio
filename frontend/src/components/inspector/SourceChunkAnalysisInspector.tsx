import { useEffect, useState } from 'react'
import {
  AlertCircle,
  Check,
  ChevronDown,
  ChevronRight,
  Image as ImageIcon,
  Lightbulb,
  Maximize2,
  Plus,
  RefreshCw,
  Save,
  ScanEye,
  ShieldCheck,
  Sparkles,
  Square,
} from 'lucide-react'
import { api, mediaUrl } from '../../api/client'
import { formatTimecode, useVideepoStore } from '../../store/useVideepoStore'
import type { Chunk, Project, SceneType } from '../../types/videepo'

export function SourceChunkAnalysisInspector({
  project,
  chunk,
  keyframeBust,
  activeJob,
  onChunkUpdated,
  onKeyframeUpdated,
  onSelectScene,
  onJumpToLane3,
  onJumpToLane4,
  onOpenLargeKeyframe,
  onOpenTriage,
  onToast,
}: {
  project: Project
  chunk: Chunk
  keyframeBust?: number
  activeJob?: any
  onChunkUpdated: (c: Chunk) => void
  onKeyframeUpdated: (c: Chunk) => void
  onSelectScene: () => void
  onJumpToLane3: () => void
  onJumpToLane4: () => void
  onOpenLargeKeyframe: () => void
  onOpenTriage: () => void
  onToast: (kind: 'info' | 'success' | 'error', msg: string) => void
}) {
  const an = chunk.analysis
  const health = useVideepoStore((s) => s.health)
  const chunks = useVideepoStore((s) => s.chunks)
  const jobs = useVideepoStore((s) => s.jobs)
  const astraReports = useVideepoStore((s) => s.astraReports)
  const characterBible = useVideepoStore((s) => s.characterBible)
  const refreshActiveProjectData = useVideepoStore((s) => s.refreshActiveProjectData)

  // Manual 1-click timeline character tagging state
  const [tagFormId, setTagFormId] = useState('')
  const [taggingChar, setTaggingChar] = useState(false)
  const allCastForms = (characterBible?.characters || []).flatMap((c) =>
    (c.forms || []).map((f) => ({
      formId: f.id,
      label: `${c.name} — ${f.name}`,
    })),
  )

  const handleManualTagCharacter = async () => {
    if (!tagFormId || taggingChar) return
    const chosen = allCastForms.find((f) => f.formId === tagFormId)
    if (!chosen) return
    setTaggingChar(true)
    try {
      await api.createManualSighting(project.id, {
        chunk_id: chunk.id,
        bbox: [100, 100, 900, 900],
        label: chosen.label,
        target_form_id: chosen.formId,
        add_to_source_bank: false,
        back_propagate: true,
      })
      setTagFormId('')
      await refreshActiveProjectData()
      onToast('success', `Tagged Chunk #${String(chunk.chunk_index).padStart(4, '0')} with ${chosen.label}`)
    } catch (err: any) {
      onToast('error', err?.message || 'Failed to tag character on chunk')
    } finally {
      setTaggingChar(false)
    }
  }

  const astraAvailable = Boolean(health?.astra?.available)
  const maxSceneChunks = health?.astra?.max_scene_chunks ?? 8
  const sceneChunks = chunks.filter((c) => c.scene_index === chunk.scene_index)
  const activeAstraJob = jobs.find(
    (j) =>
      j.job_type === 'astra' &&
      (j.status === 'running' || j.status === 'queued') &&
      (j.chunk_id === chunk.id || (j.stage_label || '').includes(`S${chunk.scene_index}`)),
  )
  const latestChunkAstra = astraReports.find(
    (r) => r.chunk_id === chunk.id && r.report_type === 'chunk_escalation',
  )
  const latestSceneAstra = astraReports.find(
    (r) => r.scene_index === chunk.scene_index && r.report_type === 'scene_director',
  )

  // Keyframe picker state
  const maxFrame = Math.max(0, chunk.original_frame_count - 1)
  const [kfOffset, setKfOffset] = useState(chunk.keyframe_frame_offset)
  const [reanalyzeAfterPick, setReanalyzeAfterPick] = useState(false)
  const [pickingKf, setPickingKf] = useState(false)

  // Analysis editor state
  const [sceneType, setSceneType] = useState<SceneType>(an?.scene_type || 'empty_environment')
  const [sceneDesc, setSceneDesc] = useState(an?.scene_description || '')
  const [lighting, setLighting] = useState(an?.lighting_and_setting || '')
  const [cameraMotion, setCameraMotion] = useState(an?.camera_motion || 'static_locked')
  const [motionDesc, setMotionDesc] = useState(an?.motion_description || '')
  const [motionIntensity, setMotionIntensity] = useState<'minimal' | 'moderate' | 'high'>(
    an?.motion_intensity || 'moderate',
  )
  const [useGrounded, setUseGrounded] = useState(an ? an.use_grounded_prompt : true)
  const [useGroundedVideo, setUseGroundedVideo] = useState(an ? an.use_grounded_video_prompt : true)
  const [dialogueText, setDialogueText] = useState(chunk.dialogue_text || '')
  const [promptTab, setPromptTab] = useState<'lane3' | 'lane4'>('lane3')
  const [saving, setSaving] = useState(false)

  // Collapsible timing/specs state
  const [showSpecs, setShowSpecs] = useState(false)
  const [applyingAstra, setApplyingAstra] = useState(false)

  useEffect(() => {
    setKfOffset(chunk.keyframe_frame_offset)
    setDialogueText(chunk.dialogue_text || '')
  }, [chunk.id, chunk.keyframe_frame_offset, chunk.dialogue_text])

  useEffect(() => {
    setSceneType(an?.scene_type || 'empty_environment')
    setSceneDesc(an?.scene_description || '')
    setLighting(an?.lighting_and_setting || '')
    setCameraMotion(an?.camera_motion || 'static_locked')
    setMotionDesc(an?.motion_description || '')
    setMotionIntensity(an?.motion_intensity || 'moderate')
    setUseGrounded(an ? an.use_grounded_prompt : true)
    setUseGroundedVideo(an ? an.use_grounded_video_prompt : true)
  }, [
    chunk.id,
    an?.analyzed_at,
    an?.scene_type,
    an?.scene_description,
    an?.lighting_and_setting,
    an?.camera_motion,
    an?.motion_description,
    an?.motion_intensity,
    an?.use_grounded_prompt,
    an?.use_grounded_video_prompt,
  ])

  const handleAnalyze = async () => {
    try {
      await api.queueAnalysis(project.id, { mode: 'single', chunk_ids: [chunk.id] })
      onToast('info', `Queued frame + motion analysis for Chunk #${String(chunk.chunk_index).padStart(4, '0')}`)
    } catch (err: any) {
      onToast('error', err.message)
    }
  }

  const handlePickKeyframe = async () => {
    setPickingKf(true)
    try {
      const updated = await api.pickChunkKeyframe(chunk.id, kfOffset)
      onKeyframeUpdated(updated)
      if (reanalyzeAfterPick) {
        await api.queueAnalysis(project.id, { mode: 'single', chunk_ids: [chunk.id] })
        onToast('info', `Updated keyframe to #${updated.keyframe_frame_offset} & queued re-analysis`)
      }
    } catch (err: any) {
      onToast('error', err.message)
    } finally {
      setPickingKf(false)
    }
  }

  const handleSaveAnalysis = async () => {
    setSaving(true)
    try {
      if (dialogueText.trim() !== (chunk.dialogue_text || '').trim()) {
        await api.updateChunk(chunk.id, { dialogue_text: dialogueText.trim() })
      }
      const updated = await api.updateChunkAnalysis(chunk.id, {
        scene_type: sceneType,
        scene_description: sceneDesc,
        lighting_and_setting: lighting,
        camera_motion: cameraMotion,
        motion_description: motionDesc,
        motion_intensity: motionIntensity,
        use_grounded_prompt: useGrounded,
        use_grounded_video_prompt: useGroundedVideo,
      })
      onChunkUpdated(updated)
      onToast('success', 'Saved analysis & re-synthesized Output Keyframe & Clip prompts')
    } catch (err: any) {
      onToast('error', err.message)
    } finally {
      setSaving(false)
    }
  }

  const handleRecAction = async (assetId: string, action: 'accept' | 'dismiss') => {
    try {
      const updated = await api.actOnSheetRecommendation(chunk.id, assetId, action)
      onChunkUpdated(updated)
      onToast(
        'success',
        action === 'accept'
          ? 'Attached character to Output Chunk & updated prompts'
          : 'Dismissed recommendation',
      )
    } catch (err: any) {
      onToast('error', err.message)
    }
  }

  return (
    <div className="space-y-4 text-xs">
      {/* Header */}
      <div>
        <h3 className="text-sm font-semibold text-white flex items-center gap-1.5">
          <ScanEye className="w-4 h-4 text-cyan-400" />
          Source Chunk #{String(chunk.chunk_index).padStart(4, '0')}
        </h3>
        <p className="text-[11px] text-slate-400 mt-0.5">
          Scene {chunk.scene_index} · Sub-chunk {chunk.sub_chunk_index + 1}/{chunk.sub_chunk_count} ·{' '}
          {formatTimecode(chunk.start_sec)} – {formatTimecode(chunk.end_sec)}
        </p>
        <p className="text-[10px] text-slate-500 mt-0.5">
          {an ? `Analyzed by ${an.model_used}` : 'Not analyzed yet — run Vision detection to ground Output Chunk (Lane 3).'}
        </p>
      </div>

      {/* Primary Analyze + Lane Jumps */}
      <div className="space-y-1.5">
        <div className="flex gap-1.5">
          {activeJob ? (
            <button
              onClick={() => api.stopJob(activeJob.id)}
              className="flex-1 py-2 rounded-md bg-rose-600 hover:bg-rose-500 text-white font-medium flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <Square className="w-3.5 h-3.5 fill-current" />
              Stop Analysis
            </button>
          ) : (
            <button
              onClick={handleAnalyze}
              className="flex-1 py-2 rounded-md bg-indigo-600 hover:bg-indigo-500 text-white font-medium flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              {an ? 'Re-Analyze (Local Qwen)' : 'Analyze Frame + Motion (Local)'}
            </button>
          )}
        </div>
        <div className="grid grid-cols-3 gap-1.5">
          <button
            onClick={onSelectScene}
            className="py-1.5 px-2 rounded-md bg-[#171e31] hover:bg-[#202a45] text-cyan-200 border border-cyan-500/30 text-[10px] font-medium cursor-pointer"
          >
            Select Scene {chunk.scene_index}
          </button>
          <button
            onClick={onJumpToLane3}
            className="py-1.5 px-2 rounded-md bg-violet-500/15 hover:bg-violet-500/25 text-violet-200 border border-violet-500/35 text-[10px] font-medium cursor-pointer"
          >
            Output KF →
          </button>
          <button
            onClick={onJumpToLane4}
            className="py-1.5 px-2 rounded-md bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-200 border border-emerald-500/35 text-[10px] font-medium cursor-pointer"
          >
            Output Clip →
          </button>
        </div>
      </div>

      {/* GPT-6.3 Astra Selective Escalation & Scene Continuity Director */}
      <div className="p-2.5 rounded-lg bg-[#1a1429] border border-fuchsia-500/35 space-y-2">
        <div className="flex items-center justify-between gap-1">
          <span className="text-[10px] uppercase tracking-wider text-fuchsia-300 font-semibold flex items-center gap-1">
            <Sparkles className="w-3.5 h-3.5" />
            GPT-6.3 Astra Escalation
          </span>
          <span className="text-[9px] px-1.5 py-0.2 rounded bg-fuchsia-500/15 text-fuchsia-200 border border-fuchsia-500/30">
            Codex Sub
          </span>
        </div>

        {activeAstraJob ? (
          <button
            onClick={() => api.stopJob(activeAstraJob.id)}
            className="w-full py-1.5 rounded-md bg-rose-600/85 hover:bg-rose-500 text-white text-[11px] font-medium flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <Square className="w-3 h-3 fill-current" />
            Stop Astra ({activeAstraJob.stage_label})
          </button>
        ) : (
          <div className="grid grid-cols-2 gap-1.5">
            <button
              disabled={!astraAvailable}
              onClick={async () => {
                try {
                  await api.astraEscalateChunk(project.id, { chunk_id: chunk.id, reasoning_effort: 'medium' })
                  onToast('info', `Escalated Chunk #${String(chunk.chunk_index).padStart(4, '0')} to GPT-6.3 Astra`)
                } catch (err: any) {
                  onToast('error', err.message)
                }
              }}
              title="Analyze this chunk's high-res filmstrip + audio envelope with GPT-6.3 Astra"
              className="py-1.5 px-2 rounded-md bg-fuchsia-600/80 hover:bg-fuchsia-500 disabled:opacity-40 text-white text-[10px] font-semibold flex items-center justify-center gap-1 cursor-pointer"
            >
              <Sparkles className="w-3 h-3" />
              Escalate Chunk
            </button>
            <button
              disabled={!astraAvailable || sceneChunks.length > maxSceneChunks}
              onClick={async () => {
                try {
                  await api.astraDirectScene(project.id, {
                    scene_index: chunk.scene_index,
                    apply_continuity_links: true,
                  })
                  onToast('info', `Queued Scene ${chunk.scene_index} (${sceneChunks.length} chunks) for Astra Continuity Director`)
                } catch (err: any) {
                  onToast('error', err.message)
                }
              }}
              title={
                sceneChunks.length > maxSceneChunks
                  ? `Scene ${chunk.scene_index} has ${sceneChunks.length} chunks (cap is ${maxSceneChunks}). Select ≤${maxSceneChunks} columns on canvas to direct.`
                  : `Direct all ${sceneChunks.length} chunk(s) in Scene ${chunk.scene_index} in 1 Astra call (unified lighting + look_ref links)`
              }
              className="py-1.5 px-2 rounded-md bg-[#241a38] hover:bg-[#31224d] disabled:opacity-40 text-fuchsia-200 border border-fuchsia-500/40 text-[10px] font-medium cursor-pointer"
            >
              Direct S{chunk.scene_index} ({sceneChunks.length}/{maxSceneChunks})
            </button>
          </div>
        )}

        {latestChunkAstra?.payload && (
          <div className="p-2 rounded bg-[#100d1c] border border-fuchsia-500/25 space-y-1.5 text-[10px]">
            {latestChunkAstra.payload.audio_cues && (
              <div className="text-cyan-200/90">
                <strong>Audio:</strong> {latestChunkAstra.payload.audio_cues}
              </div>
            )}
            {latestChunkAstra.payload.director_notes && (
              <div className="text-fuchsia-100/90">{latestChunkAstra.payload.director_notes}</div>
            )}
            {typeof latestChunkAstra.payload.recommended_keyframe_offset === 'number' &&
              latestChunkAstra.payload.recommended_keyframe_offset !== chunk.keyframe_frame_offset && (
                <div className="flex items-center justify-between gap-2 pt-1 border-t border-fuchsia-500/20">
                  <span className="text-amber-200">
                    Suggested KF: #{latestChunkAstra.payload.recommended_keyframe_offset}
                    {latestChunkAstra.payload.keyframe_offset_reason
                      ? ` — ${latestChunkAstra.payload.keyframe_offset_reason}`
                      : ''}
                  </span>
                  <button
                    onClick={async () => {
                      const updated = await api.pickChunkKeyframe(
                        chunk.id,
                        latestChunkAstra.payload.recommended_keyframe_offset,
                      )
                      onKeyframeUpdated(updated)
                    }}
                    className="px-2 py-0.5 rounded bg-amber-500/25 hover:bg-amber-500/40 text-amber-100 border border-amber-400/40 shrink-0 cursor-pointer"
                  >
                    Frame #{latestChunkAstra.payload.recommended_keyframe_offset}
                  </button>
                </div>
              )}
            <div className="pt-1.5 border-t border-fuchsia-500/20 space-y-1">
              {chunk.direct_override_asset_id && (
                <div className="text-[9px] text-amber-200/90">
                  Note: Legacy Direct Override is pinned — clicking below will auto-unpin it & render a fresh AI keyframe (old override remains in Take History).
                </div>
              )}
              <button
                type="button"
                disabled={applyingAstra}
                onClick={async () => {
                  setApplyingAstra(true)
                  try {
                    const res = await api.astraApplyEscalationAndRender(project.id, {
                      report_id: latestChunkAstra.id,
                      apply_keyframe_offset: true,
                      clear_manual_overrides: true,
                      auto_render: true,
                    })
                    onKeyframeUpdated(res.chunk)
                    onToast(
                      'success',
                      `Applied Astra recommendations & queued Lane 3 KF → Clip (${res.applied_changes.join(', ')})`,
                    )
                  } catch (err: any) {
                    onToast('error', err.message)
                  } finally {
                    setApplyingAstra(false)
                  }
                }}
                title="Applies Astra's suggested keyframe offset + grounded prompts, then automatically renders Swimlane 3 Keyframe followed by Clip"
                className="w-full py-1.5 px-2 rounded-md bg-gradient-to-r from-violet-600 to-emerald-600 hover:from-violet-500 hover:to-emerald-500 disabled:opacity-50 text-white font-semibold flex items-center justify-center gap-1.5 cursor-pointer shadow-sm"
              >
                <Sparkles className="w-3.5 h-3.5" />
                {applyingAstra ? 'Applying & Queuing...' : 'Apply & Process Output KF + Clip'}
              </button>
            </div>
          </div>
        )}

        {latestSceneAstra?.payload?.scene_lighting_bible && (
          <div className="p-2 rounded bg-[#100d1c] border border-fuchsia-500/25 text-[10px] text-slate-300 space-y-0.5">
            <div className="text-fuchsia-300 font-semibold">Scene {chunk.scene_index} Lighting Bible</div>
            <p className="leading-snug">{latestSceneAstra.payload.scene_lighting_bible}</p>
          </div>
        )}
      </div>

      {/* SECTION 1: Selected Source Keyframe Picker (formerly Lane 3) */}
      <div className="p-2.5 rounded-lg bg-[#161a2a] border border-amber-500/30 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[10px] uppercase tracking-wider text-amber-300 font-semibold flex items-center gap-1.5">
            <ImageIcon className="w-3.5 h-3.5" />
            Source Keyframe Selector
          </span>
          <button
            onClick={onOpenLargeKeyframe}
            className="text-[10px] px-1.5 py-0.5 rounded bg-amber-500/15 hover:bg-amber-500/25 text-amber-200 border border-amber-500/35 flex items-center gap-1 cursor-pointer"
          >
            <Maximize2 className="w-2.5 h-2.5" />
            Browse ← / →
          </button>
        </div>

        <div
          onClick={onOpenLargeKeyframe}
          className="relative h-28 rounded bg-black border border-[#2a314a] overflow-hidden cursor-pointer group"
        >
          <img
            src={mediaUrl.chunkKeyframe(chunk.id, keyframeBust)}
            alt={`Selected keyframe #${chunk.keyframe_frame_offset}`}
            className="w-full h-full object-contain"
          />
          <span className="absolute bottom-1 right-1 px-1.5 py-0.5 rounded bg-black/80 text-[9px] font-mono text-amber-200 border border-amber-400/30">
            Active: Frame #{chunk.keyframe_frame_offset}
          </span>
        </div>

        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-slate-400">Frame Offset</span>
            <div className="flex items-center gap-1.5">
              <input
                type="number"
                min={0}
                max={maxFrame}
                value={kfOffset}
                onChange={(e) => setKfOffset(Math.max(0, Math.min(maxFrame, Number(e.target.value) || 0)))}
                className="w-14 px-1.5 py-0.5 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] font-mono text-amber-300 text-right"
              />
              <span className="text-[10px] text-slate-500 font-mono">/ {maxFrame}</span>
            </div>
          </div>
          <input
            type="range"
            min={0}
            max={maxFrame}
            value={kfOffset}
            onChange={(e) => setKfOffset(Number(e.target.value))}
            className="w-full accent-amber-400"
          />
          <label className="flex items-center gap-1.5 text-[10px] text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={reanalyzeAfterPick}
              onChange={(e) => setReanalyzeAfterPick(e.target.checked)}
              className="accent-indigo-500"
            />
            Re-analyze chunk after changing keyframe
          </label>
          <button
            onClick={handlePickKeyframe}
            disabled={pickingKf}
            className="w-full py-1.5 rounded-md bg-amber-600 hover:bg-amber-500 text-slate-950 font-semibold flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
          >
            <ImageIcon className="w-3.5 h-3.5" />
            {pickingKf ? 'Extracting...' : `Use Frame #${kfOffset} as Keyframe`}
          </button>
        </div>
      </div>

      {/* Zero-Cost Render Advisory */}
      {an?.video_advisory && (
        <div className="p-2.5 rounded-lg bg-amber-950/35 border border-amber-500/35 text-[11px] text-amber-100 space-y-1">
          <div className="font-semibold text-amber-300 flex items-center gap-1.5 text-[10px] uppercase tracking-wider">
            <Lightbulb className="w-3.5 h-3.5" />
            Output Clip Render Advisory (0ms)
          </div>
          <p className="leading-snug text-amber-100/90">{an.video_advisory}</p>
        </div>
      )}

      {/* SECTION 2: Scene, Cast & Motion Analysis */}
      <div className="p-2.5 rounded-lg bg-[#161a2a] border border-[#252c45] space-y-2.5">
        <div>
          <label className="block text-[10px] uppercase tracking-wider text-indigo-300 font-semibold mb-1">
            Scene Classification (Keyframe)
          </label>
          <select
            value={sceneType}
            onChange={(e) => setSceneType(e.target.value as SceneType)}
            className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
          >
            <option value="empty_environment">Empty Environment (Anti-Hallucination Landscape)</option>
            <option value="space_or_fx">Space / Portal / FX (No Characters)</option>
            <option value="vehicle_or_ship">Spaceship / Vehicle Only</option>
            <option value="character_shot">Character Shot (Characters Visible)</option>
            <option value="fade_or_dark">Fade / Very Dark Frame</option>
          </select>
        </div>

        <div>
          <label className="block text-[10px] text-slate-400 mb-1">Still Frame Inventory (Output Keyframe)</label>
          <textarea
            rows={3}
            value={sceneDesc}
            onChange={(e) => setSceneDesc(e.target.value)}
            placeholder="Literal description of visible subjects, scale, position, and scenery..."
            className="w-full p-2 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-100 resize-y"
          />
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="block text-[10px] text-cyan-300 mb-1">Camera Motion</label>
            <select
              value={cameraMotion}
              onChange={(e) => setCameraMotion(e.target.value)}
              className="w-full px-1.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-white"
            >
              <option value="static_locked">Static / Locked</option>
              <option value="pan_left">Pan Left</option>
              <option value="pan_right">Pan Right</option>
              <option value="tilt_up">Tilt Up</option>
              <option value="tilt_down">Tilt Down</option>
              <option value="zoom_in">Zoom In</option>
              <option value="zoom_out">Zoom Out</option>
              <option value="tracking_follow">Tracking Follow</option>
              <option value="handheld_shake">Dynamic Action</option>
              <option value="cut_or_flash">Cut / Flash</option>
            </select>
          </div>
          <div>
            <label className="block text-[10px] text-cyan-300 mb-1">Motion Intensity</label>
            <select
              value={motionIntensity}
              onChange={(e) => setMotionIntensity(e.target.value as any)}
              className="w-full px-1.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-white"
            >
              <option value="minimal">Minimal</option>
              <option value="moderate">Moderate</option>
              <option value="high">High</option>
            </select>
          </div>
        </div>

        <div>
          <label className="block text-[10px] text-cyan-300 mb-1">Video Chunk Motion Arc (Output Clip)</label>
          <textarea
            rows={2}
            value={motionDesc}
            onChange={(e) => setMotionDesc(e.target.value)}
            placeholder="What moves across this chunk from start to end..."
            className="w-full p-2 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-100 resize-y"
          />
        </div>

        <div>
          <label className="block text-[10px] text-teal-300 mb-1">
            Spoken Dialogue (Whisper · feeds VLM/Astra & .SRT)
          </label>
          <textarea
            rows={2}
            value={dialogueText}
            onChange={(e) => setDialogueText(e.target.value)}
            placeholder="No spoken dialogue detected yet (run Transcribe Audio in Source Lane or type dialogue cues)..."
            className="w-full p-2 rounded bg-[#0c0f18] border border-[#253a3d] text-[11px] text-teal-100 resize-y"
          />
        </div>

        <div>
          <label className="block text-[10px] text-slate-400 mb-1">Lighting & Environment Cues</label>
          <input
            value={lighting}
            onChange={(e) => setLighting(e.target.value)}
            placeholder="e.g. bright midday sunlight, clear blue sky, wide shot"
            className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-200"
          />
        </div>

        <div className="space-y-1.5 pt-1">
          <label className="flex items-center gap-2 text-[11px] text-violet-200 cursor-pointer">
            <input
              type="checkbox"
              checked={useGrounded}
              onChange={(e) => setUseGrounded(e.target.checked)}
              className="accent-violet-500"
            />
            Feed grounded prompt to Output Chunk (Keyframe)
          </label>
          <label className="flex items-center gap-2 text-[11px] text-emerald-200 cursor-pointer">
            <input
              type="checkbox"
              checked={useGroundedVideo}
              onChange={(e) => setUseGroundedVideo(e.target.checked)}
              className="accent-emerald-500"
            />
            Feed grounded motion prompt to Output Chunk (Clip)
          </label>
        </div>

        <button
          onClick={handleSaveAnalysis}
          disabled={saving}
          className="w-full py-1.5 rounded-md bg-[#1e253d] hover:bg-[#293252] text-indigo-200 border border-indigo-500/40 font-medium flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Save className="w-3.5 h-3.5" />
          {saving ? 'Updating...' : 'Save & Re-Synthesize Prompts'}
        </button>
      </div>

      {/* Mid-Chunk Entrances Alert */}
      {an && an.mid_chunk_entrances && an.mid_chunk_entrances.length > 0 && (
        <div className="p-2.5 rounded-lg bg-amber-950/35 border border-amber-500/40 space-y-1">
          <div className="text-[10px] font-semibold text-amber-300 flex items-center gap-1">
            <AlertCircle className="w-3.5 h-3.5" />
            Mid-Chunk Entrance Detected
          </div>
          {an.mid_chunk_entrances.map((ent, idx) => (
            <div key={idx} className="text-[10px] text-amber-100/90">
              <strong>{ent.label}:</strong> {ent.description}
            </div>
          ))}
        </div>
      )}

      {/* Detected Characters */}
      {an && (
        <div className="p-2.5 rounded-lg bg-[#161a2a] border border-[#252c45] space-y-2">
          <div className="text-[10px] uppercase tracking-wider text-violet-300 font-semibold">
            Detected Characters ({an.recommended_sheets.length})
          </div>
          {an.recommended_sheets.length === 0 ? (
            <div className="text-[11px] text-teal-300/90 flex items-center gap-1.5">
              <ShieldCheck className="w-3.5 h-3.5 shrink-0" />
              No registered characters detected in keyframe.
            </div>
          ) : (
            <div className="space-y-1.5">
              {an.recommended_sheets.map((rec) => {
                const pct = Math.round(rec.confidence * 100)
                const isApplied = rec.status === 'auto_applied' || rec.status === 'accepted'
                return (
                  <div
                    key={rec.asset_id}
                    className={`p-2 rounded border space-y-1 ${
                      isApplied
                        ? 'bg-violet-500/15 border-violet-500/45'
                        : rec.status === 'dismissed'
                          ? 'bg-[#111422] border-[#22283d] opacity-60'
                          : 'bg-indigo-500/10 border-indigo-500/35'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-white truncate">{rec.name}</span>
                      <span className="font-mono text-[10px] px-1.5 py-0.2 rounded bg-black/50 text-indigo-200">
                        {pct}% · {rec.status.replace('_', ' ')}
                      </span>
                    </div>
                    {rec.reason && <p className="text-[10px] text-slate-400">{rec.reason}</p>}
                    <div className="flex gap-1.5 pt-1">
                      {!isApplied && (
                        <button
                          onClick={() => handleRecAction(rec.asset_id, 'accept')}
                          className="flex-1 py-1 rounded bg-emerald-600/80 hover:bg-emerald-500 text-white text-[10px] flex items-center justify-center gap-1 cursor-pointer"
                        >
                          <Check className="w-3 h-3" />
                          Accept to Lane 3
                        </button>
                      )}
                      {rec.status !== 'dismissed' && (
                        <button
                          onClick={() => handleRecAction(rec.asset_id, 'dismiss')}
                          className="px-2.5 py-1 rounded bg-[#1d2236] hover:bg-rose-500/30 text-slate-300 hover:text-rose-200 text-[10px] cursor-pointer"
                        >
                          {isApplied ? 'Detach' : 'Dismiss'}
                        </button>
                      )}
                    </div>
                  </div>
                )
              })}
            </div>
          )}

          {an.unregistered_characters.length > 0 && (
            <div className="mt-2 p-2 rounded bg-amber-950/35 border border-amber-500/35 space-y-1.5">
              <div className="text-[10px] font-semibold text-amber-300 flex items-center gap-1">
                <AlertCircle className="w-3.5 h-3.5" />
                Unregistered Character Spotted
              </div>
              {an.unregistered_characters.map((u, i) => (
                <div key={i} className="text-[10px] text-amber-100/90">
                  <strong>{u.label}:</strong> {u.description}
                </div>
              ))}
              <button
                onClick={onOpenTriage}
                className="w-full py-1 rounded bg-amber-600/80 hover:bg-amber-500 text-slate-950 font-semibold text-[10px] flex items-center justify-center gap-1 cursor-pointer"
              >
                <Plus className="w-3 h-3" />
                Identify in Triage Inbox →
              </button>
            </div>
          )}

          {/* 1-Click Manual Character Tagging */}
          {allCastForms.length > 0 && (
            <div className="pt-2 mt-1 border-t border-[#252c45] space-y-1.5">
              <div className="text-[10px] text-slate-400 font-medium">+ Tag Character Manually</div>
              <div className="flex gap-1.5">
                <select
                  value={tagFormId}
                  onChange={(e) => setTagFormId(e.target.value)}
                  className="flex-1 min-w-0 bg-[#101320] border border-[#2a314c] rounded px-2 py-1 text-[11px] text-slate-200 focus:outline-none focus:border-violet-400"
                >
                  <option value="">Select character form…</option>
                  {allCastForms.map((f) => (
                    <option key={f.formId} value={f.formId}>
                      {f.label}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={handleManualTagCharacter}
                  disabled={!tagFormId || taggingChar}
                  className="px-2.5 py-1 rounded bg-violet-600/85 hover:bg-violet-500 disabled:opacity-40 text-white text-[10px] font-semibold flex items-center gap-1 cursor-pointer shrink-0"
                >
                  <Plus className="w-3 h-3" />
                  {taggingChar ? 'Tagging…' : 'Tag'}
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Dual Synthesized Prompt Preview (Lane 3 Still vs Lane 4 Video) */}
      {(an?.recommended_prompt || an?.recommended_video_prompt) && (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[10px] uppercase tracking-wider text-emerald-300 font-semibold flex items-center gap-1">
              <ShieldCheck className="w-3.5 h-3.5" />
              Synthesized Prompts
            </span>
            <div className="flex rounded overflow-hidden border border-[#2a324e] text-[10px]">
              <button
                onClick={() => setPromptTab('lane3')}
                className={`px-2 py-0.5 cursor-pointer ${
                  promptTab === 'lane3' ? 'bg-violet-500/25 text-violet-200' : 'bg-[#121625] text-slate-400'
                }`}
              >
                Output KF
              </button>
              <button
                onClick={() => setPromptTab('lane4')}
                className={`px-2 py-0.5 cursor-pointer ${
                  promptTab === 'lane4' ? 'bg-emerald-500/25 text-emerald-200' : 'bg-[#121625] text-slate-400'
                }`}
              >
                Output Clip
              </button>
            </div>
          </div>
          <div className="p-2 rounded bg-[#0c0f18] border border-emerald-500/25 text-[10px] text-slate-300 leading-relaxed max-h-40 overflow-y-auto">
            {promptTab === 'lane3'
              ? an.recommended_prompt || 'No Output Keyframe prompt synthesized yet.'
              : an.recommended_video_prompt || 'Re-analyze this chunk to synthesize a motion-grounded Output Clip prompt.'}
          </div>
        </div>
      )}

      {/* SECTION 3: Collapsible Chunk Timing & Technical Specs */}
      <div className="rounded-lg bg-[#141826] border border-[#232b45] overflow-hidden">
        <button
          onClick={() => setShowSpecs((v) => !v)}
          className="w-full px-2.5 py-2 flex items-center justify-between text-[10px] uppercase tracking-wider text-slate-400 hover:text-slate-200 cursor-pointer"
        >
          <span>Chunk Timing & Technical Specs</span>
          {showSpecs ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
        </button>
        {showSpecs && (
          <div className="px-2.5 pb-2.5 grid grid-cols-2 gap-1.5">
            <SpecCell label="Start" value={formatTimecode(chunk.start_sec)} />
            <SpecCell label="End" value={formatTimecode(chunk.end_sec)} />
            <SpecCell label="Duration" value={`${chunk.duration_sec.toFixed(2)}s`} />
            <SpecCell label="Original Frames" value={`${chunk.original_frame_count}f`} />
            <SpecCell label="LTX-2.3 (8n+1)" value={`${chunk.ltx_length}f`} />
            <SpecCell label="Wan 2.2 (4n+1)" value={`${chunk.wan_length}f`} />
          </div>
        )}
      </div>
    </div>
  )
}

function SpecCell({ label, value }: { label: string; value: string }) {
  return (
    <div className="p-1.5 rounded bg-[#0e121e] border border-[#222940]">
      <div className="text-[9px] text-slate-500">{label}</div>
      <div className="text-[11px] font-mono text-slate-200 mt-0.5">{value}</div>
    </div>
  )
}
