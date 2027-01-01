import { useEffect, useState } from 'react'
import {
  Camera,
  Check,
  ChevronDown,
  ChevronRight,
  Combine,
  Copy,
  Dices,
  Download,
  ExternalLink,
  Film,
  Flame,
  Lightbulb,
  Link2,
  Loader2,
  Maximize2,
  MessageSquare,
  Palette,
  Play,
  Plus,
  Rocket,
  Save,
  ScanEye,
  Scissors,
  ShieldCheck,
  Sliders,
  Sparkles,
  Square,
  Star,
  Trash2,
  Upload,
  X,
} from 'lucide-react'
import { api, mediaUrl } from '../api/client'
import { formatTimecode, resolveOutputInspectorTab, useVideepoStore } from '../store/useVideepoStore'
import type {
  AnchorMode,
  Asset,
  CharacterBibleResponse,
  Chunk,
  ColorMatchMethod,
  ContextWindowsMode,
  ControlMode,
  ImageModelId,
  Project,
  VideoModelId,
  VisionQuality,
  WhisperModelId,
} from '../types/videepo'
import { CharacterFormInspector } from './inspector/CharacterFormInspector'
import { CinematicRestyleVfxCard } from './inspector/CinematicRestyleVfxCard'
import { DirectorChatPanel } from './inspector/DirectorChatPanel'
import { SourceChunkAnalysisInspector } from './inspector/SourceChunkAnalysisInspector'

export function RightInspector({ project }: { project: Project }) {
  const inspector = useVideepoStore((s) => s.inspector)
  const chunks = useVideepoStore((s) => s.chunks)
  const assets = useVideepoStore((s) => s.assets)
  const characterBible = useVideepoStore((s) => s.characterBible)
  const presets = useVideepoStore((s) => s.presets)
  const merges = useVideepoStore((s) => s.merges)
  const jobs = useVideepoStore((s) => s.jobs)
  const selectedChunkIds = useVideepoStore((s) => s.selectedChunkIds)
  const keyframeCacheBust = useVideepoStore((s) => s.keyframeCacheBust)
  const outputTabByChunk = useVideepoStore((s) => s.outputTabByChunk)
  const advancedInspectorMode = useVideepoStore((s) => s.advancedInspectorMode)
  const setAdvancedInspectorMode = useVideepoStore((s) => s.setAdvancedInspectorMode)

  const setInspector = useVideepoStore((s) => s.setInspector)
  const setOutputChunkTab = useVideepoStore((s) => s.setOutputChunkTab)
  const upsertProject = useVideepoStore((s) => s.upsertProject)
  const replaceChunk = useVideepoStore((s) => s.replaceChunk)
  const bumpKeyframeCache = useVideepoStore((s) => s.bumpKeyframeCache)
  const selectSceneChunks = useVideepoStore((s) => s.selectSceneChunks)
  const setVideoLightbox = useVideepoStore((s) => s.setVideoLightbox)
  const setKeyframeLightbox = useVideepoStore((s) => s.setKeyframeLightbox)
  const setShowTriageModal = useVideepoStore((s) => s.setShowTriageModal)
  const setSheetStudioFormId = useVideepoStore((s) => s.setSheetStudioFormId)
  const refreshCharacters = useVideepoStore((s) => s.refreshCharacters)
  const health = useVideepoStore((s) => s.health)
  const refreshActiveProjectData = useVideepoStore((s) => s.refreshActiveProjectData)
  const pushToast = useVideepoStore((s) => s.pushToast)
  const currentUser = useVideepoStore((s) => s.currentUser)
  const isAdmin = !currentUser || currentUser.role === 'admin'
  const [rightPanelMode, setRightPanelMode] = useState<'inspector' | 'chat'>('inspector')

  return (
    <aside className="w-[340px] lg:w-full shrink-0 border-l border-[#23283d] bg-[#111420] flex flex-col overflow-hidden">
      <div className="h-10 shrink-0 px-2.5 border-b border-[#23283d] flex items-center justify-between gap-2 bg-[#0f121d]">
        <div className="flex items-center p-0.5 rounded-md bg-[#161b2c] border border-[#27304d] text-[10.5px] shrink-0">
          <button
            type="button"
            onClick={() => setRightPanelMode('inspector')}
            className={`px-2 py-0.5 rounded flex items-center gap-1 cursor-pointer transition-colors ${
              rightPanelMode === 'inspector'
                ? 'bg-violet-600/80 text-white font-semibold'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Sliders className="w-3 h-3" />
            Inspector
          </button>
          <button
            type="button"
            onClick={() => setRightPanelMode('chat')}
            className={`px-2 py-0.5 rounded flex items-center gap-1 cursor-pointer transition-colors ${
              rightPanelMode === 'chat'
                ? 'bg-violet-600/80 text-white font-semibold'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <MessageSquare className="w-3 h-3" />
            Chat
          </button>
        </div>
        {rightPanelMode === 'inspector' && isAdmin && (
        <div
          className="flex items-center p-0.5 rounded-md bg-[#161b2c] border border-[#27304d] text-[10px] shrink-0"
          title="Simple Director View hides low-level engine knobs behind an Advanced drawer"
        >
          <button
            type="button"
            onClick={() => setAdvancedInspectorMode(false)}
            className={`px-1.5 py-0.5 rounded cursor-pointer transition-colors ${
              !advancedInspectorMode ? 'bg-violet-600/80 text-white font-semibold' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Simple
          </button>
          <button
            type="button"
            onClick={() => setAdvancedInspectorMode(true)}
            className={`px-1.5 py-0.5 rounded cursor-pointer transition-colors ${
              advancedInspectorMode ? 'bg-cyan-600/80 text-white font-semibold' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Advanced
          </button>
        </div>
        )}
      </div>

      {rightPanelMode === 'chat' ? (
        <div className="flex-1 min-h-0 flex flex-col">
          <DirectorChatPanel project={project} />
        </div>
      ) : (
      <div className="flex-1 overflow-y-auto p-3.5 space-y-4">
        {(inspector.kind === 'none' || inspector.kind === 'source_video') && (
          <SourceProjectInspector
            project={project}
            chunkCount={chunks.length}
            availableVisionModels={health?.vision?.available_models || []}
            onSaved={(p) => {
              upsertProject(p)
              pushToast('success', 'Saved project settings')
            }}
            onRefreshAll={refreshActiveProjectData}
            onToast={pushToast}
            onError={(msg) => pushToast('error', msg)}
          />
        )}

        {inspector.kind === 'source_chunk' && (() => {
          const chunk = chunks.find((c) => c.id === inspector.chunkId)
          if (!chunk) return <EmptyInspector />
          const activeJob = jobs.find(
            (j) =>
              j.chunk_id === chunk.id &&
              j.job_type === 'analyze' &&
              (j.status === 'running' || j.status === 'queued'),
          )
          return (
            <SourceChunkAnalysisInspector
              key={chunk.id}
              project={project}
              chunk={chunk}
              keyframeBust={keyframeCacheBust[chunk.id]}
              activeJob={activeJob}
              onChunkUpdated={replaceChunk}
              onKeyframeUpdated={(updated) => {
                replaceChunk(updated)
                bumpKeyframeCache(updated.id)
                pushToast('success', `Updated keyframe to frame #${updated.keyframe_frame_offset}`)
              }}
              onSelectScene={() => selectSceneChunks(chunk.scene_index)}
              onJumpToLane3={() => setInspector({ kind: 'output_chunk', chunkId: chunk.id, tab: 'keyframe' })}
              onJumpToLane4={() => setInspector({ kind: 'output_chunk', chunkId: chunk.id, tab: 'clip' })}
              onOpenLargeKeyframe={() =>
                setKeyframeLightbox({ chunkIndex: chunk.chunk_index, lane: 'source' })
              }
              onOpenTriage={() => setShowTriageModal(true)}
              onToast={pushToast}
            />
          )
        })()}

        {inspector.kind === 'output_chunk' && (() => {
          const chunk = chunks.find((c) => c.id === inspector.chunkId)
          if (!chunk) return <EmptyInspector />
          const activeKfJob = jobs.find(
            (j) =>
              j.chunk_id === chunk.id &&
              j.job_type === 'keyframe' &&
              (j.status === 'running' || j.status === 'queued'),
          )
          const activeVidJob = jobs.find(
            (j) =>
              j.chunk_id === chunk.id &&
              j.job_type === 'video' &&
              (j.status === 'running' || j.status === 'queued'),
          )
          const activeTab = resolveOutputInspectorTab(
            chunk,
            inspector.tab,
            outputTabByChunk[chunk.id],
            activeKfJob,
            activeVidJob,
          )
          const activeKf = chunk.keyframe_takes.find((t) => t.is_active) || chunk.keyframe_takes[0] || null
          const activeVid = chunk.video_takes.find((t) => t.is_active) || chunk.video_takes[0] || null
          const hasClipNotice = Boolean(chunk.continuity_stale || chunk.analysis?.video_advisory)
          const spList = characterBible?.style_profiles || []

          return (
            <div className="space-y-3.5">
              {/* Sticky Top 2-Tab Bar: Keyframe vs Clip Manipulation + Quiet Chunk Style Override */}
              <div className="sticky -top-3.5 z-10 -mx-3.5 px-3.5 pt-3 pb-2.5 bg-[#111420]/95 backdrop-blur-sm border-b border-[#23283d] space-y-2">
                <div className="flex items-center gap-1.5">
                  <div className="flex-1 grid grid-cols-2 gap-1 p-1 rounded-lg bg-[#0b0e17] border border-[#242c44]">
                    <button
                      type="button"
                      onClick={() => setOutputChunkTab(chunk.id, 'keyframe')}
                      className={`py-1.5 px-2 rounded-md text-[11px] font-semibold flex items-center justify-center gap-1.5 transition-all cursor-pointer ${
                        activeTab === 'keyframe'
                          ? 'bg-violet-600/30 text-violet-100 border border-violet-500/50 shadow-sm'
                          : 'text-slate-400 hover:text-slate-200 border border-transparent'
                      }`}
                    >
                      <Sparkles className="w-3.5 h-3.5 text-violet-300" />
                      <span>Keyframe</span>
                      <span className="text-[9px] font-mono px-1 rounded bg-black/40 text-violet-200/90">
                        {activeKf ? `v${activeKf.version}` : '—'}
                      </span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setOutputChunkTab(chunk.id, 'clip')}
                      className={`py-1.5 px-2 rounded-md text-[11px] font-semibold flex items-center justify-center gap-1.5 transition-all cursor-pointer relative ${
                        activeTab === 'clip'
                          ? 'bg-emerald-600/30 text-emerald-100 border border-emerald-500/50 shadow-sm'
                          : 'text-slate-400 hover:text-slate-200 border border-transparent'
                      }`}
                    >
                      <Film className="w-3.5 h-3.5 text-emerald-300" />
                      <span>Clip</span>
                      <span className="text-[9px] font-mono px-1 rounded bg-black/40 text-emerald-200/90">
                        {activeVid
                          ? chunk.video_takes.length > 1
                            ? `v${activeVid.version}/${chunk.video_takes.length}`
                            : `v${activeVid.version}`
                          : '—'}
                      </span>
                      {hasClipNotice && activeTab !== 'clip' && (
                        <span
                          title={chunk.continuity_stale ? 'Continuity stale' : chunk.analysis?.video_advisory}
                          className="w-1.5 h-1.5 rounded-full bg-amber-400 shrink-0"
                        />
                      )}
                    </button>
                  </div>
                  {spList.length > 1 && (
                    <ChunkStyleOverrideControl
                      chunk={chunk}
                      characterBible={characterBible}
                      onChunkUpdated={replaceChunk}
                      onToast={pushToast}
                    />
                  )}
                </div>
                {spList.length > 1 && chunk.style_profile_id && (() => {
                  const ov = spList.find((x) => x.id === chunk.style_profile_id)
                  if (!ov) return null
                  const acc = ov.accent_color || '#8b5cf6'
                  return (
                    <div
                      className="flex items-center justify-between gap-2 px-2 py-1 rounded-md border text-[10px]"
                      style={{
                        borderColor: `${acc}55`,
                        backgroundColor: `${acc}18`,
                        color: acc,
                      }}
                    >
                      <span className="flex items-center gap-1.5 min-w-0 truncate font-medium">
                        <span className="w-1.5 h-1.5 rounded-full shrink-0" style={{ backgroundColor: acc }} />
                        <span className="truncate">Chunk Style: {ov.name}</span>
                      </span>
                      <button
                        type="button"
                        title="Revert chunk to Project Style"
                        onClick={async () => {
                          try {
                            const updated = await api.updateChunk(chunk.id, { style_profile_id: null })
                            replaceChunk(updated)
                            pushToast('success', `Chunk #${String(chunk.chunk_index).padStart(4, '0')} reverted to Project Style`)
                          } catch (err: any) {
                            pushToast('error', err.message || 'Failed to reset chunk style')
                          }
                        }}
                        className="text-slate-300 hover:text-white cursor-pointer shrink-0"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    </div>
                  )
                })()}
              </div>

              {activeTab === 'keyframe' ? (
                <StyledKeyframeInspector
                  key={`${chunk.id}_kf`}
                  project={project}
                  chunk={chunk}
                  allChunks={chunks}
                  assets={assets}
                  characterBible={characterBible}
                  presets={presets.filter((p) => p.kind === 'keyframe')}
                  selectedChunkIds={selectedChunkIds}
                  activeJob={activeKfJob}
                  onChunkUpdated={replaceChunk}
                  onRefreshAll={refreshActiveProjectData}
                  onInspectAnalysis={() => setInspector({ kind: 'source_chunk', chunkId: chunk.id })}
                  onToast={pushToast}
                />
              ) : (
                <VideoChunkInspector
                  key={`${chunk.id}_vid`}
                  project={project}
                  chunk={chunk}
                  allChunks={chunks}
                  assets={assets}
                  presets={presets.filter((p) => p.kind === 'video')}
                  activeJob={activeVidJob}
                  onChunkUpdated={replaceChunk}
                  onRefreshAll={refreshActiveProjectData}
                  onInspectAnalysis={() => setInspector({ kind: 'source_chunk', chunkId: chunk.id })}
                  onToast={pushToast}
                />
              )}
            </div>
          )
        })()}

        {inspector.kind === 'merge' && (() => {
          const merge = merges.find((m) => m.id === inspector.mergeId)
          if (!merge) return <EmptyInspector />
          return (
            <div className="space-y-4 text-xs">
              <div>
                <h3 className="text-sm font-semibold text-white">{merge.name}</h3>
                <p className="text-slate-400 mt-0.5">
                  {merge.chunk_indices.length} chunks · {formatTimecode(merge.duration_sec)}
                </p>
              </div>
              <div className="p-2.5 rounded-lg bg-[#161b2c] border border-[#252d47] space-y-1.5">
                <div className="text-[11px] font-medium text-rose-300">
                  {merge.is_contiguous ? 'Contiguous Span — 1:1 Master Audio Remux' : 'Non-Contiguous Spot Check — Matched Sequence'}
                </div>
                <div className="text-[10px] text-slate-400 font-mono break-all">
                  {merge.rendered_path}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-400 mb-1.5">Included Chunks (Chronological Order)</div>
                <div className="flex flex-wrap gap-1 max-h-40 overflow-y-auto">
                  {merge.chunk_indices.map((ci) => (
                    <span
                      key={ci}
                      className="px-1.5 py-0.5 rounded bg-[#181e30] border border-[#28314c] font-mono text-[10px] text-slate-300"
                    >
                      #{String(ci).padStart(4, '0')}
                    </span>
                  ))}
                </div>
              </div>
              <button
                onClick={() => setVideoLightbox({ mode: 'merge', merge, initialView: 'side-by-side' })}
                className="w-full py-2 rounded-md bg-rose-600 hover:bg-rose-500 text-white font-medium flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Maximize2 className="w-3.5 h-3.5" />
                Open Side-by-Side Comparison
              </button>
            </div>
          )
        })()}

        {inspector.kind === 'asset' && (() => {
          const asset = assets.find((a) => a.id === inspector.assetId)
          if (!asset) return <EmptyInspector />
          return (
            <AssetInspector
              key={asset.id}
              project={project}
              asset={asset}
              chunks={chunks}
              selectedChunkIds={selectedChunkIds}
              onRefresh={refreshActiveProjectData}
              onDeleted={() => setInspector({ kind: 'source_video' })}
              onToast={pushToast}
            />
          )
        })()}

        {inspector.kind === 'character_form' && (() => {
          const chars = characterBible?.characters || []
          let foundChar = null as (typeof chars)[number] | null
          let foundForm = null as (typeof chars)[number]['forms'][number] | null
          for (const c of chars) {
            const f = c.forms.find((x) => x.id === inspector.formId)
            if (f) {
              foundChar = c
              foundForm = f
              break
            }
          }
          if (!foundChar || !foundForm) return <EmptyInspector />
          return (
            <CharacterFormInspector
              key={foundForm.id}
              project={project}
              character={foundChar}
              form={foundForm}
              chunks={chunks}
              selectedChunkIds={selectedChunkIds}
              onRefreshCharacters={refreshCharacters}
              onRefreshAll={refreshActiveProjectData}
              onOpenSheetStudio={(fid, sid) => setSheetStudioFormId(fid, sid ?? null)}
              onDeleted={() => setInspector({ kind: 'source_video' })}
              onToast={pushToast}
            />
          )
        })()}
      </div>
      )}
    </aside>
  )
}

function EmptyInspector() {
  return (
    <div className="text-xs text-slate-500 py-8 text-center">
      Select any asset, chunk, keyframe, or merge on the canvas to inspect and direct it.
    </div>
  )
}

function ChunkStyleOverrideControl({
  chunk,
  characterBible,
  onChunkUpdated,
  onToast,
}: {
  chunk: Chunk
  characterBible: CharacterBibleResponse | null
  onChunkUpdated: (c: Chunk) => void
  onToast: (kind: 'info' | 'success' | 'error', msg: string) => void
}) {
  const [open, setOpen] = useState(false)
  const [saving, setSaving] = useState(false)
  const styleProfiles = characterBible?.style_profiles || []
  const projectStyleId = characterBible?.active_style_profile_id || ''
  const projectStyle = styleProfiles.find((sp) => sp.id === projectStyleId) || null
  const overrideStyle = chunk.style_profile_id
    ? styleProfiles.find((sp) => sp.id === chunk.style_profile_id) || null
    : null

  const applyStyle = async (nextId: string) => {
    setSaving(true)
    try {
      const updated = await api.updateChunk(chunk.id, { style_profile_id: nextId || null })
      onChunkUpdated(updated)
      setOpen(false)
      const sp = styleProfiles.find((x) => x.id === nextId)
      onToast(
        'success',
        nextId
          ? `Chunk #${String(chunk.chunk_index).padStart(4, '0')} style override → ${sp?.name || nextId}`
          : `Chunk #${String(chunk.chunk_index).padStart(4, '0')} reverted to Project Style`,
      )
    } catch (err: any) {
      onToast('error', err.message || 'Failed to update chunk art style')
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="relative shrink-0">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        title={
          overrideStyle
            ? `Chunk style override: ${overrideStyle.name} (click to change or reset)`
            : `Chunk inherits Project Style (${projectStyle?.name || 'Default'}) — click to override`
        }
        className={`p-2 rounded-lg border transition-colors cursor-pointer flex items-center gap-1 ${
          overrideStyle
            ? 'bg-violet-500/20 border-violet-400/60 text-white'
            : 'bg-[#0b0e17] border-[#242c44] text-slate-400 hover:text-violet-200 hover:border-violet-500/40'
        }`}
      >
        {overrideStyle && (
          <span
            className="w-2 h-2 rounded-full shrink-0"
            style={{ backgroundColor: overrideStyle.accent_color || '#8b5cf6' }}
          />
        )}
        <Palette className="w-3.5 h-3.5" />
      </button>

      {open && (
        <div className="absolute right-0 top-full mt-1.5 z-30 w-60 p-2 rounded-lg bg-[#0d111e] border border-violet-500/45 shadow-xl space-y-1.5">
          <div className="flex items-center justify-between text-[10px] text-slate-300 font-semibold">
            <span>Chunk #{String(chunk.chunk_index).padStart(4, '0')} Art Style</span>
            {overrideStyle && (
              <button
                type="button"
                disabled={saving}
                onClick={() => applyStyle('')}
                className="text-[9px] text-rose-300 hover:text-rose-200 cursor-pointer"
              >
                Reset
              </button>
            )}
          </div>
          <select
            disabled={saving}
            value={chunk.style_profile_id || ''}
            onChange={(e) => applyStyle(e.target.value)}
            className="w-full px-2 py-1 rounded bg-[#141a2c] border border-[#2d385a] text-[11px] text-white"
          >
            <option value="">Inherit Project ({projectStyle?.name || 'Default'})</option>
            {styleProfiles.map((sp) => (
              <option key={sp.id} value={sp.id}>
                {sp.name}
              </option>
            ))}
          </select>
          <p className="text-[9.5px] text-slate-400 leading-snug">
            Overrides the scene art style for this chunk only. Attached characters can still keep their own disjoint style.
          </p>
        </div>
      )}
    </div>
  )
}

function SourceProjectInspector({
  project,
  chunkCount,
  availableVisionModels,
  onSaved,
  onRefreshAll,
  onToast,
  onError,
}: {
  project: Project
  chunkCount: number
  availableVisionModels: string[]
  onSaved: (p: Project) => void
  onRefreshAll: () => Promise<void>
  onToast: (kind: 'info' | 'success' | 'error', msg: string) => void
  onError: (m: string) => void
}) {
  const [width, setWidth] = useState(project.width)
  const [height, setHeight] = useState(project.height)
  const [fps, setFps] = useState(project.effective_fps)
  const [detector, setDetector] = useState(project.detector)
  const [threshold, setThreshold] = useState(project.threshold)
  const [maxFrames, setMaxFrames] = useState(project.max_chunk_frames)
  const [imgModel, setImgModel] = useState<ImageModelId>(project.default_image_model)
  const [vidModel, setVidModel] = useState<VideoModelId>(project.default_video_model)
  const [stylePrompt, setStylePrompt] = useState(project.default_style_prompt)
  const [styleNeg, setStyleNeg] = useState(project.default_style_neg)
  const [videoPrompt, setVideoPrompt] = useState(project.default_video_prompt)
  const [videoNeg, setVideoNeg] = useState(project.default_video_neg)
  const [comfyUrl, setComfyUrl] = useState(project.comfy_url)
  const [keepWarm, setKeepWarm] = useState(project.pipeline_config?.keep_flux_ltx_warm !== false)
  const [autoRoutePresets, setAutoRoutePresets] = useState(Boolean(project.pipeline_config?.auto_route_presets))
  const [smartAutoRules, setSmartAutoRules] = useState(project.pipeline_config?.smart_auto_rules !== false)
  const advancedMode = useVideepoStore((s) => s.advancedInspectorMode)
  const currentUser = useVideepoStore((s) => s.currentUser)
  const isAdmin = !currentUser || currentUser.role === 'admin'
  const visionHealth = useVideepoStore((s) => s.health?.vision)
  const [showSystemDrawer, setShowSystemDrawer] = useState(false)
  const showSys = advancedMode || showSystemDrawer
  const [visionUrl, setVisionUrl] = useState(project.vision_url || 'http://127.0.0.1:11434')
  const [visionModel, setVisionModel] = useState(project.vision_model || 'qwen3-vl-32b-nvfp4')
  const [visionAutoAnalyze, setVisionAutoAnalyze] = useState(project.vision_auto_analyze ?? true)
  const [visionThreshold, setVisionThreshold] = useState(project.vision_auto_apply_threshold ?? 0.85)
  const [visionQuality, setVisionQuality] = useState<VisionQuality>(project.vision_analysis_quality || 'high')
  const [colorMatchMethod, setColorMatchMethod] = useState<ColorMatchMethod>(project.color_match_method || 'mkl')
  const [controlMode, setControlMode] = useState<ControlMode>(project.control_mode || 'canny')
  const [whisperModel, setWhisperModel] = useState<WhisperModelId>(project.whisper_model || 'small.en')
  const [autoTranscribe, setAutoTranscribe] = useState<boolean>(Boolean(project.auto_transcribe))
  const [saving, setSaving] = useState(false)
  const [coalesceCap, setCoalesceCap] = useState<number>(161)
  const [coalesceAutoReanalyze, setCoalesceAutoReanalyze] = useState<boolean>(true)
  const [coalescePreviewing, setCoalescePreviewing] = useState(false)
  const [coalesceApplying, setCoalesceApplying] = useState(false)
  const [coalescePreview, setCoalescePreview] = useState<Awaited<
    ReturnType<typeof api.previewCoalesceChunks>
  > | null>(null)

  useEffect(() => {
    setWidth(project.width)
    setHeight(project.height)
    setFps(project.effective_fps)
    setDetector(project.detector)
    setThreshold(project.threshold)
    setMaxFrames(project.max_chunk_frames)
    setImgModel(project.default_image_model)
    setVidModel(project.default_video_model)
    setStylePrompt(project.default_style_prompt)
    setStyleNeg(project.default_style_neg)
    setVideoPrompt(project.default_video_prompt)
    setVideoNeg(project.default_video_neg)
    setComfyUrl(project.comfy_url)
    setKeepWarm(project.pipeline_config?.keep_flux_ltx_warm !== false)
    setAutoRoutePresets(Boolean(project.pipeline_config?.auto_route_presets))
    setSmartAutoRules(project.pipeline_config?.smart_auto_rules !== false)
    setVisionUrl(project.vision_url || 'http://127.0.0.1:11434')
    setVisionModel(project.vision_model || 'qwen3-vl-32b-nvfp4')
    setVisionAutoAnalyze(project.vision_auto_analyze ?? true)
    setVisionThreshold(project.vision_auto_apply_threshold ?? 0.85)
    setVisionQuality(project.vision_analysis_quality || 'high')
    setColorMatchMethod(project.color_match_method || 'mkl')
    setControlMode(project.control_mode || 'canny')
    setWhisperModel(project.whisper_model || 'small.en')
    setAutoTranscribe(Boolean(project.auto_transcribe))
    setCoalescePreview(null)
  }, [project.id, project.updated_at])

  const handlePreviewCoalesce = async () => {
    setCoalescePreviewing(true)
    try {
      const plan = await api.previewCoalesceChunks(project.id, {
        new_max_chunk_frames: coalesceCap,
      })
      setCoalescePreview(plan)
    } catch (e: any) {
      onError(e?.message || 'Failed to preview chunk coalescing')
    } finally {
      setCoalescePreviewing(false)
    }
  }

  const handleApplyCoalesce = async () => {
    setCoalesceApplying(true)
    try {
      const res = await api.coalesceChunks(project.id, {
        new_max_chunk_frames: coalesceCap,
        auto_reanalyze_modified: coalesceAutoReanalyze,
        preserve_astra_analyses: true,
      })
      setCoalescePreview(null)
      setMaxFrames(res.new_max_chunk_frames)
      await onRefreshAll()
      const reMsg =
        res.reanalyze_queued > 0
          ? ` · queued ${res.reanalyze_queued} re-analysis jobs`
          : ''
      onToast(
        'success',
        `Coalesced ${res.before_chunk_count} → ${res.after_chunk_count} chunks (-${res.chunks_eliminated}) across ${res.scenes_coalesced} scenes (${res.scenes_locked_rendered} rendered protected)${reMsg}`,
      )
    } catch (e: any) {
      onError(e?.message || 'Chunk coalescing failed')
    } finally {
      setCoalesceApplying(false)
    }
  }

  const handleSave = async () => {
    setSaving(true)
    try {
      const updated = await api.updateProject(project.id, {
        width,
        height,
        effective_fps: fps,
        detector,
        threshold,
        max_chunk_frames: maxFrames,
        default_image_model: imgModel,
        default_video_model: vidModel,
        default_style_prompt: stylePrompt,
        default_style_neg: styleNeg,
        default_video_prompt: videoPrompt,
        default_video_neg: videoNeg,
        comfy_url: comfyUrl,
        pipeline_config: {
          ...(project.pipeline_config || {}),
          keep_flux_ltx_warm: keepWarm,
          auto_route_presets: autoRoutePresets,
          smart_auto_rules: smartAutoRules,
        },
        vision_url: visionUrl,
        vision_model: visionModel,
        vision_auto_analyze: visionAutoAnalyze,
        vision_auto_apply_threshold: visionThreshold,
        vision_analysis_quality: visionQuality,
        color_match_method: colorMatchMethod,
        control_mode: controlMode,
        whisper_model: whisperModel,
        auto_transcribe: autoTranscribe,
      })
      setWidth(updated.width)
      setHeight(updated.height)
      onSaved(updated)
      if (updated.width !== width || updated.height !== height) {
        onToast(
          'info',
          `Resolution snapped ${width}×${height} → ${updated.width}×${updated.height} (multiples of 16 required by video models)`,
        )
      }
    } catch (err: any) {
      onError(err.message)
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="space-y-4 text-xs">
      <div>
        <h3 className="text-sm font-semibold text-white">Project & Pipeline Defaults</h3>
        <p className="text-[11px] text-slate-400 mt-0.5">
          Applies to new chunks and renders unless overridden per column.
        </p>
      </div>

      {!isAdmin ? (
        <div className="space-y-2 p-2.5 rounded-lg bg-[#161a2a] border border-[#242b42] text-[11px]">
          <div className="font-semibold text-violet-300">Active Studio AI Engine</div>
          <div className="space-y-1.5 text-slate-300">
            <div>
              <strong className="text-white">FLUX.2 [dev]</strong> — Stylized keyframes &amp; character consistency
            </div>
            <div>
              <strong className="text-white">LTX-2.3 22B</strong> — Motion-controlled video clips with 2× spatial upscaler
            </div>
            <div>
              <strong className="text-white">SeedVR2 7B Sharp</strong> — Cinema-grade 1080p–4K video upscaling
            </div>
          </div>
        </div>
      ) : (
      <div className="space-y-2.5 p-2.5 rounded-lg bg-[#161a2a] border border-[#242b42]">
        <div className="text-[11px] font-semibold text-violet-300">Default ComfyUI Models</div>
        <div>
          <label className="block text-[10px] text-slate-400 mb-1">Lane 3 (Keyframe) — Image Model</label>
          <select
            value={imgModel}
            onChange={(e) => setImgModel(e.target.value as ImageModelId)}
            className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
          >
            <option value="flux2_dev">FLUX.2 [dev] — Best overall quality &amp; style lock (Default)</option>
            <option value="qwen_edit_2511">Qwen-Image-Edit-2511 — Multi-angle turnaround editing</option>
          </select>
        </div>
        <div>
          <label className="block text-[10px] text-slate-400 mb-1">Lane 3 (Clip) — Video Model</label>
          <select
            value={vidModel}
            onChange={(e) => setVidModel(e.target.value as VideoModelId)}
            className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
          >
            <option value="ltx23">LTX-2.3 22B — Best motion, lip sync &amp; 2× upscaler (Default)</option>
            <option value="wan22_vace">Wan 2.2 Fun VACE 14B — Legacy VACE / FLF2V fallback</option>
            <option value="cloud_gemini_omni">Gemini Omni 1.2 Flash — Google Frontier API Video</option>
          </select>
        </div>
        <div>
          <label className="block text-[10px] text-slate-400 mb-1">V2V Structure Control Mode</label>
          <select
            value={controlMode}
            onChange={(e) => setControlMode(e.target.value as ControlMode)}
            className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
          >
            <option value="canny">Canny Edges (Default)</option>
            <option value="depth">Depth Anything V2 (3D · 0 VRAM)</option>
            <option value="canny_depth">Depth + Canny Hybrid (3D + Crisp Edges)</option>
            <option value="vda_depth">Video Depth Anything (Temporal 3D · GPU)</option>
            <option value="vda_canny_depth">VDA Temporal Depth + Canny Hybrid (GPU)</option>
          </select>
        </div>
        <label className="flex items-start gap-2 pt-1 cursor-pointer select-none">
          <input
            type="checkbox"
            checked={smartAutoRules}
            onChange={(e) => setSmartAutoRules(e.target.checked)}
            className="mt-0.5 accent-emerald-400"
          />
          <span className="text-[11px] text-slate-300 leading-tight">
            <span className="font-medium text-emerald-200">Smart Auto-Rules (Hands-Off Continuity)</span>
            <span className="block text-[10px] text-slate-400 mt-0.5">
              Automatically locks chained sub-chunks to the same model, enables Start+End anchors on long clips (≥40f), prevents non-zero Frame-0 pin mismatch, and links same-scene lighting.
            </span>
          </span>
        </label>
        <label className="flex items-start gap-2 pt-1 cursor-pointer select-none">
          <input
            type="checkbox"
            checked={autoRoutePresets}
            onChange={(e) => setAutoRoutePresets(e.target.checked)}
            className="mt-0.5 accent-cyan-400"
          />
          <span className="text-[11px] text-slate-300 leading-tight">
            <span className="font-medium text-cyan-200">Auto-Route Clips by Scene Type (Dojo Presets)</span>
            <span className="block text-[10px] text-slate-400 mt-0.5">
              Bulk & Autopilot renders automatically pick your best matching Dojo Preset per shot and group jobs by model.
            </span>
          </span>
        </label>
        {showSys && (
          <>
            <div>
              <label className="block text-[10px] text-slate-400 mb-1">ComfyUI Endpoint</label>
              <input
                value={comfyUrl}
                onChange={(e) => setComfyUrl(e.target.value)}
                className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] font-mono text-slate-200"
              />
            </div>
            <label className="flex items-start gap-2 pt-1 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={keepWarm}
                onChange={(e) => setKeepWarm(e.target.checked)}
                className="mt-0.5 accent-violet-500"
              />
              <span className="text-[11px] text-slate-300 leading-tight">
                <span className="font-medium text-slate-100">Keep FLUX.2 + LTX-2.3 warm in VRAM</span>
                <span className="block text-[10px] text-slate-400 mt-0.5">
                  On ≥80 GB GPUs, skips full VRAM flush when switching between Keyframe (FLUX.2) and Clip (LTX-2.3).
                </span>
              </span>
            </label>
          </>
        )}
      </div>
      )}

      {chunkCount > 1 && (
        <div className="space-y-2 p-2.5 rounded-lg bg-[#141a2b] border border-cyan-500/25">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-semibold text-cyan-300 flex items-center gap-1.5">
              <Combine className="w-3.5 h-3.5" />
              Coalesce Unrendered Sub-Chunks
            </span>
            <span className="text-[10px] font-mono text-slate-400">cap {project.max_chunk_frames}f</span>
          </div>
          <p className="text-[10px] text-slate-400 leading-snug">
            Re-packs multi-part scenes with 0 rendered clips under a larger frame cap. All rendered scenes, keyframes, and merges stay protected.
          </p>
          <div className="flex items-center gap-1.5">
            <select
              value={coalesceCap}
              onChange={(e) => {
                setCoalesceCap(Number(e.target.value))
                setCoalescePreview(null)
              }}
              className="flex-1 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-100"
            >
              <option value={107}>107f (~6.7s · MiniMax H3 Action)</option>
              <option value={124}>124f (~7.8s · MiniMax H3 17k+5 Sweet Spot)</option>
              <option value={141}>141f (~8.8s · MiniMax H3 Long)</option>
              <option value={121}>121f (~7.6s · LTX-2.3)</option>
              <option value={161}>161f (~10.1s · LTX-2.3 Recommended)</option>
              <option value={201}>201f (~12.6s · LTX-2.3 Long)</option>
            </select>
            <button
              type="button"
              onClick={handlePreviewCoalesce}
              disabled={coalescePreviewing || coalesceApplying}
              className="px-2.5 py-1 rounded bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/40 text-[11px] font-medium text-cyan-200 cursor-pointer disabled:opacity-50 shrink-0"
            >
              {coalescePreviewing ? 'Scanning…' : 'Preview'}
            </button>
          </div>

          {coalescePreview && (
            <div className="p-2 rounded bg-[#0c101b] border border-[#242e48] space-y-2 text-[11px]">
              <div className="flex items-center justify-between">
                <span className="font-mono font-semibold text-white">
                  {coalescePreview.before_chunk_count} → {coalescePreview.after_chunk_count} chunks
                </span>
                <span
                  className={`font-mono text-[10px] px-1.5 py-0.5 rounded ${
                    coalescePreview.chunks_eliminated > 0
                      ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/35'
                      : 'bg-slate-700/40 text-slate-400'
                  }`}
                >
                  -{coalescePreview.chunks_eliminated} chunks
                </span>
              </div>
              <div className="text-[10px] text-slate-400">
                {coalescePreview.scenes_coalesced} scenes coalesced ·{' '}
                <span className="text-amber-300">
                  {coalescePreview.scenes_locked_rendered} rendered scenes protected
                </span>
              </div>
              {coalescePreview.active_jobs_blocking && (
                <div className="text-[10px] text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded px-2 py-1">
                  Pause or finish active jobs before applying chunk coalescing.
                </div>
              )}
              {coalescePreview.chunks_eliminated > 0 ? (
                <>
                  <label className="flex items-center gap-2 text-[10px] text-slate-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={coalesceAutoReanalyze}
                      onChange={(e) => setCoalesceAutoReanalyze(e.target.checked)}
                      className="accent-cyan-400"
                    />
                    Auto re-analyze {coalescePreview.modified_chunk_ids.length} lengthened chunks (preserves Astra)
                  </label>
                  <button
                    type="button"
                    onClick={handleApplyCoalesce}
                    disabled={coalesceApplying || coalescePreview.active_jobs_blocking}
                    className="w-full py-1.5 rounded bg-cyan-600 hover:bg-cyan-500 text-white text-[11px] font-semibold flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                  >
                    <Combine className="w-3.5 h-3.5" />
                    {coalesceApplying
                      ? 'Re-cutting Combined Clips…'
                      : `Apply Coalesce (-${coalescePreview.chunks_eliminated} chunks)`}
                  </button>
                </>
              ) : (
                <div className="text-[10px] text-slate-400">
                  No eligible multi-subchunk scenes can be reduced further at {coalescePreview.new_max_chunk_frames}f.
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {!advancedMode && (
        <button
          type="button"
          onClick={() => setShowSystemDrawer((v) => !v)}
          className="w-full px-2.5 py-2 rounded-lg bg-[#141827] hover:bg-[#1a2035] border border-[#252d47] text-[11px] text-slate-300 flex items-center justify-between cursor-pointer"
        >
          <span className="flex items-center gap-1.5 font-medium">
            {showSystemDrawer ? <ChevronDown className="w-3.5 h-3.5 text-slate-400" /> : <ChevronRight className="w-3.5 h-3.5 text-slate-400" />}
            Engine, Vision, Splitter & Default Prompts
          </span>
          <span className="text-[10px] text-slate-500">{showSystemDrawer ? 'Hide' : 'Show'}</span>
        </button>
      )}

      {showSys && (
        <>
          <div className="space-y-2 p-2.5 rounded-lg bg-[#161a2a] border border-indigo-500/30">
        <div className="flex items-center justify-between gap-2">
          <div className="text-[11px] font-semibold text-indigo-300 flex items-center gap-1.5">
            <ScanEye className="w-3.5 h-3.5" />
            Lane 2 — Scene &amp; Cast Vision
          </div>
          {visionHealth?.online && (
            <span
              className={`px-1.5 py-0.5 rounded text-[9px] font-mono border ${
                visionHealth.provider === 'vllm'
                  ? visionHealth.sleeping
                    ? 'bg-cyan-950/50 border-cyan-500/40 text-cyan-200'
                    : 'bg-emerald-950/50 border-emerald-500/40 text-emerald-200'
                  : 'bg-[#101526] border-[#293250] text-slate-300'
              }`}
            >
              {visionHealth.sleeping
                ? 'vLLM · Sleeping (0 VRAM)'
                : 'vLLM · Awake'}
            </span>
          )}
        </div>
        <div>
          <label className="block text-[10px] text-slate-400 mb-1">Local Vision Model</label>
          {availableVisionModels.length > 0 ? (
            <select
              value={visionModel}
              onChange={(e) => setVisionModel(e.target.value)}
              className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
            >
              {!availableVisionModels.includes(visionModel) && (
                <option value={visionModel}>{visionModel}</option>
              )}
              {availableVisionModels.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          ) : (
            <input
              value={visionModel}
              onChange={(e) => setVisionModel(e.target.value)}
              className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] font-mono text-slate-200"
            />
          )}
        </div>
        <div>
          <label className="block text-[10px] text-slate-400 mb-1">Vision API Endpoint (vLLM NVFP4)</label>
          <input
            value={visionUrl}
            onChange={(e) => setVisionUrl(e.target.value)}
            className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] font-mono text-slate-200"
          />
        </div>
        <div>
          <div className="flex justify-between text-[10px] text-slate-400">
            <span>Analysis Speed ↔ Quality</span>
            <span className="font-mono text-indigo-300 uppercase">{visionQuality}</span>
          </div>
          <input
            type="range"
            min={0}
            max={2}
            step={1}
            value={visionQuality === 'fast' ? 0 : visionQuality === 'balanced' ? 1 : 2}
            onChange={(e) => {
              const v = Number(e.target.value)
              setVisionQuality(v === 0 ? 'fast' : v === 1 ? 'balanced' : 'high')
            }}
            className="w-full accent-indigo-400 mt-1"
          />
          <div className="flex justify-between text-[9px] text-slate-500">
            <span>Fast (4f)</span>
            <span>Balanced (4–6f)</span>
            <span>High (6–8f)</span>
          </div>
          <p className="text-[10px] text-slate-500 mt-1 leading-snug">
            {visionQuality === 'high'
              ? 'High (Default): 6–8 high-res temporal frames + full contact sheet. Best for overnight/batch runs.'
              : visionQuality === 'balanced'
                ? 'Balanced: 4–6 adaptive filmstrip frames at medium resolution.'
                : 'Fast: 4 compact filmstrip frames for quick timeline sweeps.'}
          </p>
        </div>
        <div>
          <div className="flex justify-between text-[10px] text-slate-400">
            <span>Auto-Apply Sheet Threshold</span>
            <span className="font-mono text-indigo-300">{Math.round(visionThreshold * 100)}%</span>
          </div>
          <input
            type="range"
            min={0.5}
            max={0.98}
            step={0.05}
            value={visionThreshold}
            onChange={(e) => setVisionThreshold(Number(e.target.value))}
            className="w-full accent-indigo-400 mt-1"
          />
        </div>
        <label className="flex items-center gap-2 text-[11px] text-slate-300 cursor-pointer">
          <input
            type="checkbox"
            checked={visionAutoAnalyze}
            onChange={(e) => setVisionAutoAnalyze(e.target.checked)}
            className="accent-indigo-500"
          />
          Auto-analyze keyframes after Stage 1 split
        </label>
      </div>

      <div className="space-y-2 p-2.5 rounded-lg bg-[#161a2a] border border-[#242b42]">
        <div className="text-[11px] font-semibold text-sky-300">Scene Splitting (Stage 1)</div>
        <div className="grid grid-cols-3 gap-2">
          <div>
            <label className="block text-[10px] text-slate-400">Width</label>
            <input type="number" step={16} value={width} onChange={(e) => setWidth(Number(e.target.value))} className="w-full mt-0.5 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-xs" />
          </div>
          <div>
            <label className="block text-[10px] text-slate-400">Height</label>
            <input type="number" step={16} value={height} onChange={(e) => setHeight(Number(e.target.value))} className="w-full mt-0.5 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-xs" />
          </div>
          <div>
            <label className="block text-[10px] text-slate-400">FPS</label>
            <input type="number" value={fps} onChange={(e) => setFps(Number(e.target.value))} className="w-full mt-0.5 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-xs" />
          </div>
        </div>
        <p className="text-[10px] text-slate-500 leading-snug">
          Width &amp; Height auto-snap to multiples of 16 for diffusion models (e.g. 1080 → 1088). Tip: 1280×720 is exact 16:9 720p for faster iteration.
        </p>
        <div className="grid grid-cols-3 gap-2">
          <div>
            <label className="block text-[10px] text-slate-400">Detector</label>
            <select
              value={detector}
              onChange={(e) => {
                const nextDet = e.target.value as any
                setDetector(nextDet)
                if (nextDet === 'transnetv2' && threshold > 1.0) setThreshold(0.5)
                if (nextDet !== 'transnetv2' && threshold <= 1.0) setThreshold(3.0)
              }}
              className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-xs"
            >
              <option value="transnetv2">TransNetV2 (Neural)</option>
              <option value="adaptive">Adaptive (PyScene)</option>
              <option value="content">Content (PyScene)</option>
            </select>
          </div>
          <div>
            <label className="block text-[10px] text-slate-400">
              {detector === 'transnetv2' ? 'Cut Prob' : 'Threshold'}
            </label>
            <input
              type="number"
              step={detector === 'transnetv2' ? 0.05 : 0.5}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-full mt-0.5 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-xs"
            />
          </div>
          <div>
            <label className="block text-[10px] text-slate-400">Max Frames</label>
            <input type="number" value={maxFrames} onChange={(e) => setMaxFrames(Number(e.target.value))} className="w-full mt-0.5 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-xs" />
          </div>
        </div>
        <div className="grid grid-cols-2 gap-2 pt-1 border-t border-[#20273e]">
          <div>
            <label className="block text-[10px] text-slate-400">Color Match Algorithm</label>
            <select
              value={colorMatchMethod}
              onChange={(e) => setColorMatchMethod(e.target.value as ColorMatchMethod)}
              className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-xs"
            >
              <option value="mkl">MKL (Default · Smooth)</option>
              <option value="hm-mvgd-hm">HM-MVGD-HM (Strong)</option>
              <option value="reinhard">Reinhard LAB (Legacy)</option>
            </select>
          </div>
          <div>
            <label className="block text-[10px] text-slate-400">Whisper Model (CPU)</label>
            <select
              value={whisperModel}
              onChange={(e) => setWhisperModel(e.target.value as WhisperModelId)}
              className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-xs"
            >
              <option value="small.en">small.en (Default)</option>
              <option value="base.en">base.en (Fast)</option>
              <option value="tiny.en">tiny.en (Fastest)</option>
              <option value="small">small (Multilingual)</option>
              <option value="medium.en">medium.en (High Acc)</option>
              <option value="medium">medium (Multilingual)</option>
            </select>
          </div>
        </div>
        <label className="flex items-center gap-2 text-[11px] text-slate-300 cursor-pointer">
          <input
            type="checkbox"
            checked={autoTranscribe}
            onChange={(e) => setAutoTranscribe(e.target.checked)}
            className="accent-sky-400"
          />
          Auto-transcribe episode audio after Split (0 VRAM CPU)
        </label>
      </div>

      <div className="space-y-2">
        <label className="block text-[11px] font-medium text-slate-300">Default Keyframe Style Prompt</label>
        <textarea rows={4} value={stylePrompt} onChange={(e) => setStylePrompt(e.target.value)} className="w-full p-2 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-200 resize-y" />
        <label className="block text-[11px] font-medium text-slate-400">Default Keyframe Negative Prompt</label>
        <textarea rows={2} value={styleNeg} onChange={(e) => setStyleNeg(e.target.value)} className="w-full p-2 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-300 resize-y" />
        <label className="block text-[11px] font-medium text-slate-300">Default Video Render Prompt</label>
        <textarea rows={4} value={videoPrompt} onChange={(e) => setVideoPrompt(e.target.value)} className="w-full p-2 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-200 resize-y" />
        <label className="block text-[11px] font-medium text-slate-400">Default Video Negative Prompt</label>
        <textarea rows={2} value={videoNeg} onChange={(e) => setVideoNeg(e.target.value)} className="w-full p-2 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-300 resize-y" />
      </div>
        </>
      )}

      <button
        onClick={handleSave}
        disabled={saving}
        className="w-full py-2 rounded-md bg-violet-600 hover:bg-violet-500 text-white font-medium flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
      >
        <Save className="w-3.5 h-3.5" />
        {saving ? 'Saving...' : 'Save Project Defaults'}
      </button>
    </div>
  )
}

function StyledKeyframeInspector({
  project,
  chunk,
  allChunks,
  assets,
  characterBible,
  presets,
  selectedChunkIds,
  activeJob,
  onChunkUpdated,
  onRefreshAll,
  onInspectAnalysis,
  onToast,
}: {
  project: Project
  chunk: Chunk
  allChunks: Chunk[]
  assets: Asset[]
  characterBible: CharacterBibleResponse | null
  presets: any[]
  selectedChunkIds: string[]
  activeJob?: any
  onChunkUpdated: (c: Chunk) => void
  onRefreshAll: () => Promise<void>
  onInspectAnalysis: () => void
  onToast: (kind: 'info' | 'success' | 'error', msg: string) => void
}) {
  const effectiveModel = (chunk.image_model_override || project.default_image_model) as ImageModelId
  const [modelOverride, setModelOverride] = useState(chunk.image_model_override || '')
  const [prompt, setPrompt] = useState(chunk.style_prompt_override || '')
  const [negPrompt, setNegPrompt] = useState(chunk.style_neg_override || '')
  const [continuity, setContinuity] = useState<'chain' | 'independent'>(chunk.continuity_mode)
  const [formIds, setFormIds] = useState<string[]>(chunk.character_form_ids || [])
  const [formStyleOverrides, setFormStyleOverrides] = useState<Record<string, string>>(
    chunk.character_form_style_overrides || {},
  )
  const [editingFormStyleId, setEditingFormStyleId] = useState<string | null>(null)
  const [sheetIds, setSheetIds] = useState<string[]>(chunk.character_sheet_ids)
  const [lookRefChunkId, setLookRefChunkId] = useState(chunk.look_ref_chunk_id || '')
  const [lookRefMode, setLookRefMode] = useState<'first' | 'middle' | 'last' | 'custom'>(
    chunk.look_ref_frame_mode || 'last',
  )
  const [lookRefOffset, setLookRefOffset] = useState<number>(chunk.look_ref_frame_offset ?? 0)

  const ip = chunk.params?.image || {}
  const [steps, setSteps] = useState<number>(ip.steps ?? (effectiveModel === 'flux2_dev' ? 28 : 30))
  const [guidance, setGuidance] = useState<number>(ip.guidance ?? 4.0)
  const [cfg, setCfg] = useState<number>(ip.cfg ?? 4.5)
  const [denoise, setDenoise] = useState<number>(ip.denoise ?? 1.0)
  const [seed, setSeed] = useState<number>(ip.seed ?? 42 + chunk.chunk_index)

  const currentModel = (modelOverride || project.default_image_model) as ImageModelId
  const styleProfiles = characterBible?.style_profiles || []
  const projectStyleId = characterBible?.active_style_profile_id || ''
  const chunkEffectiveStyleId = chunk.style_profile_id || projectStyleId
  const chunkEffectiveStyle = styleProfiles.find((sp) => sp.id === chunkEffectiveStyleId) || null
  const allCharacterForms = (characterBible?.characters || []).flatMap((c) =>
    c.forms.map((f) => ({
      id: f.id,
      label: `${c.name} — ${f.name}`,
      thumbId: (f.primary_target_media || f.primary_source_media)?.id || null,
      hasLora: Boolean(f.lora_flux_name),
      inCast: f.in_active_cast,
      defaultStyleProfileId: f.default_style_profile_id || null,
    })),
  )
  const selectableRefs = assets.filter((a) => a.kind === 'style_ref')
  const lookCandidates = allChunks.filter(
    (c) =>
      c.id !== chunk.id &&
      (c.video_takes.some((v) => v.is_active) || c.keyframe_takes.some((k) => k.is_active)),
  )
  const prevRendered = [...lookCandidates]
    .filter((c) => c.chunk_index < chunk.chunk_index && c.video_takes.some((v) => v.is_active))
    .pop()

  const buildPatch = () => ({
    image_model_override: modelOverride || null,
    style_prompt_override: prompt.trim() || null,
    style_neg_override: negPrompt.trim() || null,
    continuity_mode: continuity,
    character_form_ids: formIds,
    character_form_style_overrides: formStyleOverrides,
    character_sheet_ids: sheetIds,
    look_ref_chunk_id: lookRefChunkId || null,
    look_ref_frame_mode: lookRefMode,
    look_ref_frame_offset: lookRefOffset,
    params: {
      image:
        currentModel === 'flux2_dev'
          ? { steps, guidance, seed }
          : { steps, cfg, denoise, seed },
    },
  })

  const handleSave = async () => {
    try {
      const updated = await api.updateChunk(chunk.id, buildPatch())
      onChunkUpdated(updated)
      onToast('success', 'Saved keyframe directorial settings')
    } catch (err: any) {
      onToast('error', err.message)
    }
  }

  const handleGenerate = async () => {
    try {
      const updated = await api.updateChunk(chunk.id, buildPatch())
      onChunkUpdated(updated)
      await api.queueKeyframes(project.id, {
        mode: 'single',
        chunk_ids: [chunk.id],
        model_id: currentModel,
      })
    } catch (err: any) {
      onToast('error', err.message)
    }
  }

  const handleApplySelected = async () => {
    if (selectedChunkIds.length === 0) return
    try {
      await api.bulkUpdateChunks(project.id, selectedChunkIds, buildPatch())
      await onRefreshAll()
      onToast('success', `Applied keyframe settings & sheets to ${selectedChunkIds.length} columns`)
    } catch (err: any) {
      onToast('error', err.message)
    }
  }

  const handleDirectUpload = async (file: File) => {
    try {
      const updated = await api.uploadDirectKeyframeOverride(chunk.id, file)
      onChunkUpdated(updated)
      onToast('success', 'Uploaded direct hero-frame override as active take!')
    } catch (err: any) {
      onToast('error', err.message)
    }
  }

  const pinnedOverrideAsset = chunk.direct_override_asset_id
    ? assets.find((a) => a.id === chunk.direct_override_asset_id) || null
    : null

  const handleUnpinDirectOverride = async () => {
    try {
      const updated = await api.updateChunk(chunk.id, { direct_override_asset_id: null })
      onChunkUpdated(updated)
      onToast('success', 'Unpinned direct hero-frame override — AI keyframe renders enabled (previous take preserved in History).')
    } catch (err: any) {
      onToast('error', err.message)
    }
  }

  const handleGenerateIgnoringPin = async () => {
    try {
      await handleSave()
      await api.queueKeyframes(project.id, {
        mode: 'single',
        chunk_ids: [chunk.id],
        model_id: currentModel,
        ignore_direct_override: true,
        params_override:
          currentModel === 'flux2_dev'
            ? { steps, guidance, seed }
            : { steps, cfg, denoise, seed },
      })
      onToast('info', `Queued AI keyframe take for #${String(chunk.chunk_index).padStart(4, '0')} (ignoring pin once)`)
    } catch (err: any) {
      onToast('error', err.message)
    }
  }

  const openDojoModal = useVideepoStore((s) => s.openDojoModal)
  const setVideoLightbox = useVideepoStore((s) => s.setVideoLightbox)
  const storeHealth = useVideepoStore((s) => s.health)
  const setShowSettingsModal = useVideepoStore((s) => s.setShowSettingsModal)
  const kfCalPresets = useVideepoStore((s) => s.calibrationPresets).filter((p) => p.stage === 'keyframe')
  const advancedMode = useVideepoStore((s) => s.advancedInspectorMode)
  const [showKfAdvanced, setShowKfAdvanced] = useState(false)
  const showAdv = advancedMode || showKfAdvanced

  const frontierImgCap = storeHealth?.frontier?.capabilities.image_edit
  const handleFrontierRescue = async () => {
    if (!frontierImgCap?.available) {
      setShowSettingsModal(true, 'providers')
      onToast('info', 'Connect your Gemini API key in Studio Settings to unlock Nano Banana Keyframe Rescue!')
      return
    }
    try {
      const updated = await api.updateChunk(chunk.id, buildPatch())
      onChunkUpdated(updated)
      const targetModel =
        frontierImgCap.provider === 'openai' ? 'frontier_openai_image' : 'frontier_nano_banana'
      await api.queueKeyframes(project.id, {
        mode: 'single',
        chunk_ids: [chunk.id],
        model_id: targetModel,
        ignore_direct_override: true,
      })
      onToast('info', `Queued ${frontierImgCap.label} Keyframe Rescue for #${String(chunk.chunk_index).padStart(4, '0')}!`)
    } catch (err: any) {
      onToast('error', err.message)
    }
  }

  const syncKfFromChunk = (c: Chunk) => {
    const nextIp = c.params?.image || {}
    setModelOverride(c.image_model_override || '')
    setPrompt(c.style_prompt_override || '')
    setNegPrompt(c.style_neg_override || '')
    setFormStyleOverrides(c.character_form_style_overrides || {})
    setSteps(nextIp.steps ?? ((c.image_model_override || project.default_image_model) === 'flux2_dev' ? 28 : 30))
    setGuidance(nextIp.guidance ?? 4.0)
    setCfg(nextIp.cfg ?? 4.5)
    setDenoise(nextIp.denoise ?? 1.0)
    if (nextIp.seed !== undefined) setSeed(nextIp.seed)
  }

  useEffect(() => {
    syncKfFromChunk(chunk)
  }, [
    chunk.id,
    chunk.image_model_override,
    chunk.style_prompt_override,
    chunk.style_neg_override,
    JSON.stringify(chunk.character_form_style_overrides || {}),
    JSON.stringify(chunk.params?.image || {}),
  ])

  return (
    <div className="space-y-4 text-xs">
      <div className="flex items-start justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-white flex items-center gap-1.5">
            <Sparkles className="w-4 h-4 text-violet-400" />
            Keyframe · #{String(chunk.chunk_index).padStart(4, '0')}
          </h3>
          <p className="text-[11px] text-slate-400 mt-0.5">
            Scene {chunk.scene_index} · {chunk.keyframe_takes.length} take(s)
          </p>
        </div>
        <button
          type="button"
          onClick={() => openDojoModal({ chunkIds: [chunk.id], stage: 'keyframe' })}
          title="Open Calibration Dojo for this chunk's Keyframe model & settings"
          className="px-2 py-1 rounded bg-amber-500/15 hover:bg-amber-500/30 text-amber-200 border border-amber-400/40 text-[10px] font-medium flex items-center gap-1 cursor-pointer shrink-0"
        >
          <Flame className="w-3 h-3 text-amber-400" />
          Dojo
        </button>
      </div>

      {kfCalPresets.length > 0 && (
        <div className="p-2 rounded-lg bg-emerald-950/20 border border-emerald-500/35 flex items-center gap-1.5">
          <span className="text-[10px] text-emerald-300 font-semibold shrink-0">Dojo Preset:</span>
          <select
            defaultValue=""
            onChange={async (e) => {
              const pid = e.target.value
              if (!pid) return
              e.target.value = ''
              try {
                const res = await api.applyCalibrationPreset(project.id, pid, {
                  scope: 'selected',
                  chunk_ids: [chunk.id],
                })
                if (res.chunks?.[0]) {
                  syncKfFromChunk(res.chunks[0])
                  onChunkUpdated(res.chunks[0])
                }
                onToast('success', `Applied "${res.preset.name}" to Chunk #${String(chunk.chunk_index).padStart(4, '0')}`)
              } catch (err: any) {
                onToast('error', err.message)
              }
            }}
            className="flex-1 min-w-0 px-1.5 py-1 rounded bg-[#0c0f18] border border-emerald-500/35 text-[10px] text-slate-200"
          >
            <option value="">Apply calibrated KF recipe...</option>
            {kfCalPresets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name} ({p.model_id})
              </option>
            ))}
          </select>
        </div>
      )}

      {/* Pinned Direct Hero-Frame Override Alert */}
      {chunk.direct_override_asset_id && (
        <div className="p-2.5 rounded-lg bg-amber-950/35 border border-amber-500/45 space-y-2">
          <div className="flex items-start gap-2">
            {pinnedOverrideAsset && (
              <img
                src={mediaUrl.asset(pinnedOverrideAsset.id)}
                alt={pinnedOverrideAsset.name}
                className="w-12 h-10 rounded object-cover bg-black border border-amber-400/40 shrink-0"
              />
            )}
            <div className="min-w-0 flex-1">
              <div className="text-[11px] font-semibold text-amber-200">
                Direct Hero-Frame Override Pinned
              </div>
              <div className="text-[10px] text-amber-100/80 truncate" title={pinnedOverrideAsset?.name || chunk.direct_override_asset_id}>
                {pinnedOverrideAsset?.name || chunk.direct_override_asset_id}
              </div>
              <p className="text-[10px] text-slate-300 mt-0.5 leading-snug">
                Normal Keyframe renders copy this pinned PNG instead of running FLUX.2/Qwen. Unpin to generate fresh AI takes (existing override stays in Take History).
              </p>
            </div>
          </div>
          <div className="flex gap-1.5">
            <button
              type="button"
              onClick={handleUnpinDirectOverride}
              className="flex-1 py-1 px-2 rounded bg-amber-500/25 hover:bg-amber-500/40 text-amber-100 border border-amber-400/50 text-[10px] font-semibold cursor-pointer"
            >
              Unpin Override
            </button>
            <button
              type="button"
              onClick={handleGenerateIgnoringPin}
              className="flex-1 py-1 px-2 rounded bg-violet-600/35 hover:bg-violet-600/55 text-violet-100 border border-violet-400/45 text-[10px] font-medium cursor-pointer"
            >
              AI Take (Keep Pin)
            </button>
          </div>
        </div>
      )}

      {/* Model Toggle & Shot Continuity (Advanced Engine Drawer in Simple Mode) */}
      {showAdv && (
        <>
          <div className="p-2.5 rounded-lg bg-[#161a2a] border border-[#252c45] space-y-2">
            <label className="block text-[10px] uppercase tracking-wider text-violet-300 font-semibold">
              Image Generation Model
            </label>
            <select
              value={modelOverride}
              onChange={(e) => setModelOverride(e.target.value)}
              className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
            >
              <option value="">
                Project Default ({project.default_image_model === 'flux2_dev' ? 'FLUX.2 [dev]' : 'Qwen-Edit-2511'})
              </option>
              <option value="flux2_dev">FLUX.2 [dev]</option>
              <option value="qwen_edit_2511">Qwen-Image-Edit-2511</option>
            </select>

            {chunk.sub_chunk_index > 0 && (
              <div className="pt-1">
                <label className="block text-[10px] text-slate-400 mb-1">Sub-chunk Continuity</label>
                <select
                  value={continuity}
                  onChange={(e) => setContinuity(e.target.value as any)}
                  className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-200"
                >
                  <option value="chain">Chain from previous chunk's last rendered frame</option>
                  <option value="independent">Independent stylized keyframe</option>
                </select>
              </div>
            )}
          </div>

          {/* Shot-to-Shot Continuity Look Reference (from another chunk's rendered clip) */}
          <div className="p-2.5 rounded-lg bg-[#141c2d] border border-cyan-500/35 space-y-2">
            <div className="flex items-center justify-between gap-1">
              <span className="text-[10px] uppercase tracking-wider text-cyan-300 font-semibold flex items-center gap-1">
                <Link2 className="w-3.5 h-3.5" />
                Shot Continuity Look
              </span>
              {prevRendered && lookRefChunkId !== prevRendered.id && (
                <button
                  type="button"
                  onClick={() => setLookRefChunkId(prevRendered.id)}
                  className="text-[10px] px-1.5 py-0.5 rounded bg-cyan-500/15 hover:bg-cyan-500/30 text-cyan-200 border border-cyan-500/35 cursor-pointer"
                >
                  Match Prev (#{String(prevRendered.chunk_index).padStart(4, '0')})
                </button>
              )}
            </div>
            <select
              value={lookRefChunkId}
              onChange={(e) => setLookRefChunkId(e.target.value)}
              className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-white"
            >
              <option value="">None (independent look)</option>
              {lookCandidates.map((c) => {
                const hasVid = c.video_takes.some((v) => v.is_active)
                return (
                  <option key={c.id} value={c.id}>
                    Chunk #{String(c.chunk_index).padStart(4, '0')} · S{c.scene_index} ({hasVid ? 'Rendered Clip' : 'Stylized KF'})
                  </option>
                )
              })}
            </select>
            {lookRefChunkId && (
              <div className="flex items-center gap-2">
                <select
                  value={lookRefMode}
                  onChange={(e) => setLookRefMode(e.target.value as any)}
                  className="flex-1 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-200"
                >
                  <option value="last">Last Frame of Clip</option>
                  <option value="middle">Middle Frame</option>
                  <option value="first">First Frame</option>
                  <option value="custom">Custom Frame #</option>
                </select>
                {lookRefMode === 'custom' && (
                  <input
                    type="number"
                    min={0}
                    value={lookRefOffset}
                    onChange={(e) => setLookRefOffset(Number(e.target.value))}
                    className="w-16 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] font-mono text-white"
                  />
                )}
              </div>
            )}
            <p className="text-[10px] text-slate-400 leading-snug">
              Transfers lighting, color grade & textures from another rendered chunk without copying its camera angle or pose.
            </p>
          </div>
        </>
      )}

      {/* Characters & Style Refs */}
      <div className="p-2.5 rounded-lg bg-[#161a2a] border border-[#252c45] space-y-2">
        <div className="flex items-center justify-between">
          <span className="text-[10px] uppercase tracking-wider text-slate-300 font-semibold">
            Characters & Forms ({formIds.length}/3)
          </span>
        </div>

        <div className="space-y-1">
          {formIds.map((fid) => {
            const f = allCharacterForms.find((x) => x.id === fid)
            if (!f) return null
            const chunkFormStyleId = formStyleOverrides[fid] || ''
            const pinStyleId = f.defaultStyleProfileId || ''
            const effCharStyleId = chunkFormStyleId || pinStyleId
            const effCharStyle = effCharStyleId
              ? styleProfiles.find((sp) => sp.id === effCharStyleId) || null
              : null
            const isDisjoint = Boolean(effCharStyle && effCharStyle.id !== chunkEffectiveStyleId)
            const isEditingStyle = editingFormStyleId === fid

            const handleSetFormStyle = async (nextStyleId: string) => {
              const nextMap = { ...formStyleOverrides }
              if (nextStyleId) nextMap[fid] = nextStyleId
              else delete nextMap[fid]
              setFormStyleOverrides(nextMap)
              setEditingFormStyleId(null)
              try {
                const updated = await api.updateChunk(chunk.id, {
                  character_form_ids: formIds,
                  character_form_style_overrides: nextMap,
                })
                onChunkUpdated(updated)
                const sp = styleProfiles.find((x) => x.id === nextStyleId)
                onToast(
                  'success',
                  nextStyleId
                    ? `${f.label} style in #${String(chunk.chunk_index).padStart(4, '0')} → ${sp?.name || nextStyleId}`
                    : `${f.label} reverted to inherited style`,
                )
              } catch (err: any) {
                onToast('error', err.message || 'Failed to update character style override')
              }
            }

            return (
              <div
                key={fid}
                className="p-1.5 rounded bg-[#0e111b] border border-violet-500/35 space-y-1.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    {f.thumbId ? (
                      <img src={mediaUrl.characterMedia(f.thumbId)} alt={f.label} className="w-7 h-7 rounded object-cover" />
                    ) : (
                      <div className="w-7 h-7 rounded bg-[#1a2035] border border-[#2b3454]" />
                    )}
                    <div className="min-w-0">
                      <div className="text-[11px] text-violet-100 truncate">{f.label}</div>
                      <div className="flex items-center gap-1.5 flex-wrap">
                        {f.hasLora && <span className="text-[9px] text-amber-300">LoRA active</span>}
                        {styleProfiles.length > 1 && effCharStyle && (
                          <span
                            title={
                              chunkFormStyleId
                                ? `Chunk-specific style override: ${effCharStyle.name}`
                                : `Character default pinned style: ${effCharStyle.name}`
                            }
                            className="inline-flex items-center gap-1 px-1.5 py-0.2 rounded text-[9px] border"
                            style={{
                              borderColor: `${effCharStyle.accent_color || '#8b5cf6'}66`,
                              backgroundColor: `${effCharStyle.accent_color || '#8b5cf6'}1c`,
                              color: effCharStyle.accent_color || '#c4b5fd',
                            }}
                          >
                            <span
                              className="w-1.5 h-1.5 rounded-full shrink-0"
                              style={{ backgroundColor: effCharStyle.accent_color || '#8b5cf6' }}
                            />
                            <span className="truncate max-w-[100px]">
                              {effCharStyle.name}
                              {!chunkFormStyleId && pinStyleId ? ' (pin)' : ''}
                            </span>
                            {isDisjoint && <span className="text-[8px] opacity-80">mix</span>}
                            {chunkFormStyleId && (
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation()
                                  handleSetFormStyle('')
                                }}
                                title="Clear chunk-character style override"
                                className="hover:text-white cursor-pointer ml-0.5"
                              >
                                ×
                              </button>
                            )}
                          </span>
                        )}
                      </div>
                    </div>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    {styleProfiles.length > 1 && (
                      <button
                        type="button"
                        onClick={() => setEditingFormStyleId((cur) => (cur === fid ? null : fid))}
                        title="Override this character's art style for this chunk (disjoint style mix)"
                        className={`p-1 rounded cursor-pointer transition-colors ${
                          chunkFormStyleId || isEditingStyle
                            ? 'text-violet-300 bg-violet-500/20'
                            : 'text-slate-500 hover:text-violet-300'
                        }`}
                      >
                        <Palette className="w-3 h-3" />
                      </button>
                    )}
                    <button
                      onClick={() => {
                        setFormIds((prev) => prev.filter((id) => id !== fid))
                        setFormStyleOverrides((prev) => {
                          if (!(fid in prev)) return prev
                          const copy = { ...prev }
                          delete copy[fid]
                          return copy
                        })
                      }}
                      className="text-slate-400 hover:text-rose-300 cursor-pointer"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
                {isEditingStyle && styleProfiles.length > 1 && (
                  <select
                    value={chunkFormStyleId}
                    onChange={(e) => handleSetFormStyle(e.target.value)}
                    className="w-full px-1.5 py-1 rounded bg-[#141a2c] border border-violet-500/40 text-[10px] text-slate-100"
                  >
                    <option value="">
                      Inherit (
                      {pinStyleId
                        ? `Character Pin: ${styleProfiles.find((x) => x.id === pinStyleId)?.name || 'Pinned'}`
                        : `Chunk: ${chunkEffectiveStyle?.name || 'Project'}`}
                      )
                    </option>
                    {styleProfiles.map((sp) => (
                      <option key={sp.id} value={sp.id}>
                        Override: {sp.name}
                      </option>
                    ))}
                  </select>
                )}
              </div>
            )
          })}
        </div>

        {formIds.length < 3 && allCharacterForms.length > 0 && (
          <select
            value=""
            onChange={(e) => {
              if (e.target.value && !formIds.includes(e.target.value)) {
                setFormIds((prev) => [...prev, e.target.value].slice(0, 3))
              }
            }}
            className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-300"
          >
            <option value="">+ Attach character / transformation / accessory...</option>
            {allCharacterForms
              .filter((f) => !formIds.includes(f.id))
              .map((f) => (
                <option key={f.id} value={f.id}>
                  {f.inCast ? '★ ' : ''}{f.label}
                </option>
              ))}
          </select>
        )}

        {(selectableRefs.length > 0 || sheetIds.some((sid) => selectableRefs.some((r) => r.id === sid))) && (
          <div className="pt-2 border-t border-[#232b45] space-y-1.5">
            <div className="text-[10px] uppercase tracking-wider text-amber-300/80 font-semibold">
              Extra Style Refs
            </div>
            {sheetIds.map((sid) => {
              const a = selectableRefs.find((x) => x.id === sid)
              if (!a) return null
              return (
                <div key={sid} className="flex items-center justify-between gap-2 p-1.5 rounded bg-[#0e111b] border border-amber-500/30">
                  <div className="flex items-center gap-2 min-w-0">
                    <img src={mediaUrl.asset(a.id)} alt={a.name} className="w-7 h-7 rounded object-cover" />
                    <span className="text-[11px] text-amber-100 truncate">{a.name}</span>
                  </div>
                  <button
                    onClick={() => setSheetIds((prev) => prev.filter((id) => id !== sid))}
                    className="text-slate-400 hover:text-rose-300 cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              )
            })}
            {selectableRefs.filter((a) => !sheetIds.includes(a.id)).length > 0 && (
              <select
                value=""
                onChange={(e) => {
                  if (e.target.value && !sheetIds.includes(e.target.value)) {
                    setSheetIds((prev) => [...prev, e.target.value].slice(0, 2))
                  }
                }}
                className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-300"
              >
                <option value="">+ Attach style ref...</option>
                {selectableRefs
                  .filter((a) => !sheetIds.includes(a.id))
                  .map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.name}
                    </option>
                  ))}
              </select>
            )}
          </div>
        )}
      </div>

      {/* Prompts */}
      <div className="space-y-2">
        {chunk.analysis && chunk.analysis.use_grounded_prompt && !prompt.trim() && (
          <div
            onClick={onInspectAnalysis}
            className="p-2 rounded-md bg-emerald-950/35 border border-emerald-500/35 text-[10px] text-emerald-200 cursor-pointer hover:bg-emerald-950/55"
          >
            <div className="font-semibold flex items-center gap-1">
              <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
              Using Swimlane 2 Grounded Prompt ({chunk.analysis.scene_type.replace('_', ' ')})
            </div>
            <div className="text-emerald-200/80 line-clamp-2 mt-0.5">{chunk.analysis.scene_description}</div>
          </div>
        )}
        <div className="flex items-center justify-between">
          <label className="text-[11px] font-medium text-slate-300">Prompt Override</label>
          {presets.length > 0 && (
            <select
              value=""
              onChange={(e) => {
                const p = presets.find((x) => x.id === e.target.value)
                if (p) {
                  setPrompt(p.prompt)
                  if (p.negative_prompt) setNegPrompt(p.negative_prompt)
                }
              }}
              className="text-[10px] bg-[#161b2c] border border-[#2a324e] rounded px-1.5 py-0.5 text-slate-300"
            >
              <option value="">Load Preset...</option>
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          )}
        </div>
        <textarea
          rows={4}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          placeholder="Leave blank to use Project Default (or auto multi-ref prompt when sheets are attached)..."
          className="w-full p-2 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-100 resize-y"
        />

        {showAdv && currentModel === 'qwen_edit_2511' && (
          <>
            <label className="block text-[11px] text-slate-400">Negative Prompt (Qwen)</label>
            <textarea
              rows={2}
              value={negPrompt}
              onChange={(e) => setNegPrompt(e.target.value)}
              placeholder="Leave blank to use project default..."
              className="w-full p-2 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-300 resize-y"
            />
          </>
        )}
      </div>

      {!advancedMode && (
        <button
          type="button"
          onClick={() => setShowKfAdvanced((v) => !v)}
          className="w-full px-2.5 py-1.5 rounded-lg bg-[#141827] hover:bg-[#1a2035] border border-[#252d47] text-[10px] text-slate-300 flex items-center justify-between cursor-pointer"
        >
          <span className="flex items-center gap-1.5 font-medium">
            {showKfAdvanced ? <ChevronDown className="w-3 h-3 text-slate-400" /> : <ChevronRight className="w-3 h-3 text-slate-400" />}
            Advanced Engine Settings ({currentModel === 'flux2_dev' ? 'FLUX.2' : 'Qwen'} · {steps}s · seed {seed})
          </span>
          <span className="text-slate-500">{showKfAdvanced ? 'Hide' : 'Show'}</span>
        </button>
      )}

      {/* Model Parameters */}
      {showAdv && (
        <div className="grid grid-cols-2 gap-2 p-2.5 rounded-lg bg-[#161a2a] border border-[#252c45]">
          <div>
            <label className="block text-[10px] text-slate-400">Steps</label>
            <input type="number" value={steps} onChange={(e) => setSteps(Number(e.target.value))} className="w-full mt-0.5 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
          </div>
          {currentModel === 'flux2_dev' ? (
            <div>
              <label className="block text-[10px] text-slate-400">FLUX Guidance</label>
              <input type="number" step={0.5} value={guidance} onChange={(e) => setGuidance(Number(e.target.value))} className="w-full mt-0.5 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
            </div>
          ) : (
            <>
              <div>
                <label className="block text-[10px] text-slate-400">CFG</label>
                <input type="number" step={0.5} value={cfg} onChange={(e) => setCfg(Number(e.target.value))} className="w-full mt-0.5 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
              </div>
              <div>
                <label className="block text-[10px] text-slate-400">Denoise</label>
                <input type="number" step={0.05} min={0.1} max={1.0} value={denoise} onChange={(e) => setDenoise(Number(e.target.value))} className="w-full mt-0.5 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
              </div>
            </>
          )}
          <div className={currentModel === 'flux2_dev' ? 'col-span-2' : ''}>
            <label className="block text-[10px] text-slate-400">Seed</label>
            <div className="flex gap-1 mt-0.5">
              <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} className="flex-1 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] font-mono" />
              <button
                type="button"
                onClick={() => setSeed(Math.floor(Math.random() * 999999))}
                title="Randomize seed"
                className="px-2 rounded bg-[#1d2338] hover:bg-[#272f4a] border border-[#2e3857] text-slate-300 cursor-pointer"
              >
                <Dices className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Actions */}
      <div className="space-y-2">
        <div className="flex gap-2">
          {activeJob ? (
            <button
              onClick={() => api.stopJob(activeJob.id)}
              className="flex-1 py-2 rounded-md bg-rose-600 hover:bg-rose-500 text-white font-medium flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <Square className="w-3.5 h-3.5 fill-current" />
              Stop Render
            </button>
          ) : (
            <button
              onClick={handleGenerate}
              className="flex-1 py-2 rounded-md bg-violet-600 hover:bg-violet-500 text-white font-medium flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <Sparkles className="w-3.5 h-3.5" />
              Generate Take
            </button>
          )}
          <button
            onClick={handleSave}
            title="Save settings without rendering"
            className="px-3 py-2 rounded-md bg-[#1a2033] hover:bg-[#232b45] text-slate-200 border border-[#2d3654] cursor-pointer"
          >
            <Save className="w-3.5 h-3.5" />
          </button>
        </div>

        {!storeHealth?.frontier?.strict_local_only && !activeJob && (
          <button
            type="button"
            onClick={handleFrontierRescue}
            title={
              frontierImgCap?.available
                ? `Generate difficult anchor keyframe via ${frontierImgCap.label} (with Character Sheets attached), ready for 100% local Flow-VFX or LTX/Wan`
                : 'Configure Google Gemini (Nano Banana) in Studio Settings to enable 1-click Frontier Keyframe Rescue'
            }
            className={`w-full py-1.5 px-2.5 rounded-md border text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer transition-colors ${
              frontierImgCap?.available
                ? 'bg-cyan-600/20 hover:bg-cyan-600/35 border-cyan-500/45 text-cyan-100'
                : 'bg-[#141929] hover:bg-[#1c233a] border-[#293352] text-slate-400 hover:text-cyan-200'
            }`}
          >
            <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
            <span>
              {frontierImgCap?.available
                ? `Frontier KF Rescue (${frontierImgCap.provider === 'openai' ? 'GPT Image' : 'Nano Banana'})`
                : 'Frontier KF Rescue (Configure in Settings →)'}
            </span>
          </button>
        )}

        <div className="flex gap-2">
          <label className="flex-1 py-1.5 px-2 rounded-md bg-[#161b2c] hover:bg-[#1f263e] text-slate-300 border border-[#2a324e] flex items-center justify-center gap-1.5 cursor-pointer">
            <Upload className="w-3.5 h-3.5 text-cyan-400" />
            Direct Override PNG
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0]
                if (f) handleDirectUpload(f)
              }}
            />
          </label>
          {selectedChunkIds.length > 1 && (
            <button
              onClick={handleApplySelected}
              className="px-2.5 py-1.5 rounded-md bg-[#161b2c] hover:bg-[#1f263e] text-violet-300 border border-violet-500/35 cursor-pointer"
            >
              Apply to {selectedChunkIds.length}
            </button>
          )}
        </div>
      </div>

      {/* Take History */}
      <div className="pt-3 border-t border-[#23283d] space-y-2">
        <div className="text-[11px] font-semibold text-slate-300">
          Take History ({chunk.keyframe_takes.length})
        </div>
        {chunk.keyframe_takes.length === 0 ? (
          <div className="text-[11px] text-slate-500">No takes generated yet.</div>
        ) : (
          <div className="space-y-1.5">
            {chunk.keyframe_takes.map((t) => (
              <div
                key={t.id}
                className={`flex items-center gap-2 p-1.5 rounded-md border ${
                  t.is_active
                    ? 'bg-violet-500/15 border-violet-500/45'
                    : 'bg-[#151928] border-[#242b42]'
                }`}
              >
                <img
                  src={mediaUrl.keyframeTake(t.id)}
                  alt={`v${t.version}`}
                  className="w-12 h-9 rounded object-cover bg-black border border-[#2a314a]"
                />
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <span className="font-mono font-medium text-white">v{t.version}</span>
                    <span className="text-[10px] text-violet-300 truncate">
                      {t.model_id.includes('+lora:') ? t.model_id.split('+lora:')[0] : t.model_id}
                    </span>
                    {t.model_id.includes('+lora:') && (
                      <span
                        title={`Series Style LoRA applied (${t.model_id.split('+lora:')[1]})`}
                        className="px-1 py-0.2 rounded bg-emerald-500/20 border border-emerald-400/45 text-emerald-200 text-[9px] font-semibold"
                      >
                        ✦ LoRA
                      </span>
                    )}
                    {t.source_type === 'frontier' && (
                      <span className="px-1 py-0.2 rounded bg-cyan-500/20 border border-cyan-400/40 text-cyan-200 text-[9px] font-semibold">
                        ✦ Frontier
                      </span>
                    )}
                  </div>
                  <div className="text-[10px] text-slate-400">
                    {t.is_active ? 'Active for Clip Render' : 'Click check to use'}
                  </div>
                </div>
                <button
                  onClick={async () => onChunkUpdated(await api.patchKeyframeTake(t.id, { is_favorite: !t.is_favorite }))}
                  className={`p-1 rounded cursor-pointer ${t.is_favorite ? 'text-amber-300' : 'text-slate-500 hover:text-amber-300'}`}
                  title="Favorite"
                >
                  <Star className={`w-3.5 h-3.5 ${t.is_favorite ? 'fill-current' : ''}`} />
                </button>
                {!t.is_active && (
                  <button
                    onClick={async () => onChunkUpdated(await api.patchKeyframeTake(t.id, { is_active: true }))}
                    className="p-1 rounded text-slate-400 hover:text-emerald-300 cursor-pointer"
                    title="Set active"
                  >
                    <Check className="w-3.5 h-3.5" />
                  </button>
                )}
                <button
                  onClick={async () => onChunkUpdated(await api.deleteKeyframeTake(t.id))}
                  className="p-1 rounded text-slate-500 hover:text-rose-300 cursor-pointer"
                  title="Delete take"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}

function LinkedParentSourceCard({
  project,
  chunk,
  onChunkUpdated,
  onToast,
}: {
  project: Project
  chunk: Chunk
  onChunkUpdated: (c: Chunk) => void
  onToast: (kind: 'info' | 'success' | 'error', msg: string) => void
}) {
  const link = chunk.source_link
  const requestScrollToChunk = useVideepoStore((s) => s.requestScrollToChunk)
  const setInspector = useVideepoStore((s) => s.setInspector)
  const [offsetFrames, setOffsetFrames] = useState(link?.offset_frames ?? 0)
  const [speedRatio, setSpeedRatio] = useState(link?.speed_ratio ?? 1.0)
  const [deriveMode, setDeriveMode] = useState<'slice_video' | 'look_ref_rerender'>(link?.derive_mode || 'slice_video')
  const [audioMode, setAudioMode] = useState<'keep_child' | 'use_parent'>(link?.audio_mode || 'keep_child')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (!link) return
    setOffsetFrames(link.offset_frames)
    setSpeedRatio(link.speed_ratio)
    setDeriveMode(link.derive_mode)
    setAudioMode(link.audio_mode)
  }, [link?.id, link?.updated_at])

  if (!link) return null

  const canDerive =
    link.derive_mode === 'slice_video'
      ? Boolean(link.parent_has_render)
      : Boolean(link.parent_has_render || link.parent_has_keyframe)

  const handleSaveLink = async () => {
    setBusy(true)
    try {
      const updated = await api.patchChunkSourceLink(chunk.id, {
        offset_frames: offsetFrames,
        speed_ratio: speedRatio,
        derive_mode: deriveMode,
        audio_mode: audioMode,
      })
      onChunkUpdated(updated)
      onToast('success', 'Updated linked parent settings')
    } catch (e: any) {
      onToast('error', e?.message || 'Failed to update source link')
    } finally {
      setBusy(false)
    }
  }

  const handleDeriveNow = async () => {
    setBusy(true)
    try {
      await api.patchChunkSourceLink(chunk.id, {
        offset_frames: offsetFrames,
        speed_ratio: speedRatio,
        derive_mode: deriveMode,
        audio_mode: audioMode,
      })
      const res = await api.deriveChunkFromSourceLink(chunk.id)
      if (res.chunk) onChunkUpdated(res.chunk)
      onToast(
        'success',
        deriveMode === 'slice_video'
          ? `Sliced clip directly from Parent #${String(link.parent_chunk_index).padStart(4, '0')}`
          : `Pulled Look-Ref keyframe from Parent #${String(link.parent_chunk_index).padStart(4, '0')}`,
      )
    } catch (e: any) {
      onToast('error', e?.message || 'Derivation failed')
    } finally {
      setBusy(false)
    }
  }

  const handleUnlink = async () => {
    setBusy(true)
    try {
      const updated = await api.deleteChunkSourceLink(chunk.id)
      onChunkUpdated(updated)
      onToast('info', 'Unlinked from parent chunk')
    } catch (e: any) {
      onToast('error', e?.message || 'Failed to unlink')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="p-2.5 rounded-lg bg-[#131c2c] border border-cyan-500/35 space-y-2">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[10px] uppercase tracking-wider text-cyan-300 font-semibold flex items-center gap-1">
          <Scissors className="w-3 h-3" />
          Linked Parent Source
        </span>
        {link.parent_project_id === project.id && (
          <button
            type="button"
            onClick={() => {
              requestScrollToChunk(link.parent_chunk_index)
              setInspector({ kind: 'output_chunk', chunkId: link.parent_chunk_id, tab: 'clip' })
            }}
            className="text-[10px] font-mono text-cyan-300 hover:text-cyan-200 underline cursor-pointer"
          >
            Go to #{String(link.parent_chunk_index).padStart(4, '0')}
          </button>
        )}
      </div>

      <div className="text-[10px] text-slate-300 flex items-center justify-between">
        <span>
          Parent <strong className="font-mono text-white">#{String(link.parent_chunk_index).padStart(4, '0')}</strong>
          {link.parent_project_id !== project.id && ` (${link.parent_project_name})`}
        </span>
        <span
          className={`px-1.5 py-0.5 rounded font-mono text-[9px] ${
            link.is_stale
              ? 'bg-amber-500/25 text-amber-200 border border-amber-400/50'
              : link.is_synced
                ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                : link.parent_has_render
                  ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-400/45'
                  : 'bg-slate-700/40 text-slate-400'
          }`}
        >
          {link.is_stale ? 'Parent Updated' : link.is_synced ? 'Synced' : link.parent_has_render ? 'Ready' : 'Waiting on Parent'}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-1.5 text-[10px]">
        <div>
          <label className="block text-slate-400 mb-0.5">Start Frame</label>
          <input
            type="number"
            min={0}
            value={offsetFrames}
            onChange={(e) => setOffsetFrames(Math.max(0, Number(e.target.value)))}
            className="w-full px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a3352] font-mono text-xs text-white"
          />
        </div>
        <div>
          <label className="block text-slate-400 mb-0.5">Speed</label>
          <select
            value={speedRatio}
            onChange={(e) => setSpeedRatio(Number(e.target.value))}
            className="w-full px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a3352] text-[11px] text-white"
          >
            <option value={1.0}>1.0×</option>
            <option value={1.25}>1.25×</option>
            <option value={1.5}>1.5×</option>
            <option value={2.0}>2.0×</option>
          </select>
        </div>
        <div>
          <label className="block text-slate-400 mb-0.5">Mode</label>
          <select
            value={deriveMode}
            onChange={(e) => setDeriveMode(e.target.value as 'slice_video' | 'look_ref_rerender')}
            className="w-full px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a3352] text-[11px] text-white"
          >
            <option value="slice_video">Slice Video</option>
            <option value="look_ref_rerender">Look-Ref KF</option>
          </select>
        </div>
        <div>
          <label className="block text-slate-400 mb-0.5">Audio</label>
          <select
            value={audioMode}
            onChange={(e) => setAudioMode(e.target.value as 'keep_child' | 'use_parent')}
            className="w-full px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a3352] text-[11px] text-white"
          >
            <option value="keep_child">Intro Audio</option>
            <option value="use_parent">Parent Audio</option>
          </select>
        </div>
      </div>

      <div className="flex items-center gap-1.5">
        <button
          type="button"
          disabled={busy || !canDerive}
          onClick={handleDeriveNow}
          className="flex-1 py-1.5 px-2 rounded bg-cyan-600 hover:bg-cyan-500 text-white text-[11px] font-semibold flex items-center justify-center gap-1 cursor-pointer disabled:opacity-45"
        >
          <Scissors className="w-3 h-3" />
          {deriveMode === 'slice_video' ? 'Slice from Parent' : 'Pull Look KF'}
        </button>
        <button
          type="button"
          disabled={busy}
          onClick={handleSaveLink}
          className="px-2 py-1.5 rounded bg-[#1b2238] hover:bg-[#242e4b] border border-[#2f3b5e] text-[10px] text-slate-200 cursor-pointer disabled:opacity-45"
        >
          Save
        </button>
        <button
          type="button"
          disabled={busy}
          onClick={handleUnlink}
          className="px-2 py-1.5 rounded bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/35 text-[10px] text-rose-300 cursor-pointer disabled:opacity-45"
        >
          Unlink
        </button>
      </div>
    </div>
  )
}

function VideoChunkInspector({
  project,
  chunk,
  allChunks,
  assets,
  presets,
  activeJob,
  onChunkUpdated,
  onRefreshAll,
  onInspectAnalysis,
  onToast,
}: {
  project: Project
  chunk: Chunk
  allChunks: Chunk[]
  assets: Asset[]
  presets: any[]
  activeJob?: any
  onChunkUpdated: (c: Chunk) => void
  onRefreshAll: () => Promise<void>
  onInspectAnalysis: () => void
  onToast: (kind: 'info' | 'success' | 'error', msg: string) => void
}) {
  const [modelOverride, setModelOverride] = useState(chunk.video_model_override || '')
  const [prompt, setPrompt] = useState(chunk.video_prompt_override || '')
  const [negPrompt, setNegPrompt] = useState(chunk.video_neg_override || '')
  const [flfAssetId, setFlfAssetId] = useState(chunk.flf2v_end_asset_id || '')
  const [lookRefChunkId, setLookRefChunkId] = useState(chunk.look_ref_chunk_id || '')
  const [lookRefMode, setLookRefMode] = useState<'first' | 'middle' | 'last' | 'custom'>(
    chunk.look_ref_frame_mode || 'last',
  )
  const [lookRefOffset, setLookRefOffset] = useState<number>(chunk.look_ref_frame_offset ?? 0)
  const [colorMatchEnabled, setColorMatchEnabled] = useState<boolean>(Boolean(chunk.color_match_enabled))
  const [colorMatchMethodOverride, setColorMatchMethodOverride] = useState<string>(chunk.color_match_method || '')
  const [controlModeOverride, setControlModeOverride] = useState<string>(chunk.control_mode || '')
  const [captureMode, setCaptureMode] = useState<'first' | 'middle' | 'last' | 'custom'>('last')
  const [captureOffset, setCaptureOffset] = useState<number>(0)
  const [capturing, setCapturing] = useState(false)

  const vp = chunk.params?.video || {}
  const currentModel = (modelOverride || project.default_video_model) as VideoModelId

  // LTX-2.3 params
  const [stage1Mode, setStage1Mode] = useState<'dev' | 'distilled'>(vp.stage1_mode ?? 'dev')
  const [stage1Steps, setStage1Steps] = useState<number>(vp.stage1_steps ?? 25)
  const [stage1Cfg, setStage1Cfg] = useState<number>(vp.stage1_cfg ?? 3.0)
  const [twoStageUpscale, setTwoStageUpscale] = useState<boolean>(vp.two_stage_upscale ?? true)
  const [icLoraStrength, setIcLoraStrength] = useState<number>(vp.ic_lora_strength ?? 1.0)
  const [guideStrength, setGuideStrength] = useState<number>(vp.guide_strength ?? 1.0)
  const [frame0S1, setFrame0S1] = useState<number>(vp.frame0_s1_strength ?? 0.9)
  const [useNag, setUseNag] = useState<boolean>(vp.use_nag ?? true)
  const [nagScale, setNagScale] = useState<number>(vp.nag_scale ?? 5.0)
  const [contextWindows, setContextWindows] = useState<ContextWindowsMode>(vp.context_windows ?? 'auto')

  // Wan 2.2 VACE params
  const [wanSteps, setWanSteps] = useState<number>(vp.steps ?? 20)
  const [highEnd, setHighEnd] = useState<number>(vp.high_end_step ?? 10)
  const [wanShift, setWanShift] = useState<number>(vp.wan_shift ?? 8.0)
  const [wanCfg, setWanCfg] = useState<number>(vp.cfg ?? 5.0)
  const [vaceStrength, setVaceStrength] = useState<number>(vp.vace_strength ?? 0.8)
  const [pinFrame0, setPinFrame0] = useState<boolean>(vp.pin_frame0 ?? true)
  const [stabilizeExposure, setStabilizeExposure] = useState<boolean>(
    vp.stabilize_exposure ?? (currentModel === 'wan22_vace'),
  )
  const [normalizeLatentStart, setNormalizeLatentStart] = useState<boolean>(vp.normalize_latent_start ?? true)

  // MiniMax H3 ref2va params (Quality-first defaults: LightX2V-Silver 8-step + dynamic local LoRA registry)
  const [h3Mode, setH3Mode] = useState<'ffp' | 'motion_transfer' | 'style_transfer' | 'fun_control'>(
    (vp.h3_mode as any) ?? 'ffp',
  )
  const [h3TurboLora, setH3TurboLora] = useState<string>(
    String(vp.turbo_lora || 'lightx2v_silver_8s'),
  )
  const [h3Steps, setH3Steps] = useState<number>(
    vp.steps !== undefined ? Number(vp.steps) : vp.turbo_lora === 'pika_flex' ? 6 : 8,
  )
  const [h3LoraStrength, setH3LoraStrength] = useState<number>(vp.task_lora_strength ?? 1.0)
  const [h3QualityLora, setH3QualityLora] = useState<string>(
    String(vp.quality_lora || 'none'),
  )
  const [h3QualityLoraStrength, setH3QualityLoraStrength] = useState<number>(vp.quality_lora_strength ?? 0.45)
  const [h3RefImageSize, setH3RefImageSize] = useState<'match' | 'max'>(vp.ref_image_size === 'max' ? 'max' : 'match')
  const [dynamicH3Loras, setDynamicH3Loras] = useState<
    Array<{
      id: string
      label: string
      role: 'turbo' | 'quality' | 'unassigned'
      enabled: boolean
      default_steps?: number | null
      default_shift_video?: number | null
      default_strength?: number | null
    }>
  >([])

  useEffect(() => {
    let active = true
    api
      .getLocalLoras()
      .then((res) => {
        if (active && Array.isArray(res?.loras)) {
          setDynamicH3Loras(res.loras.filter((l) => l.enabled))
        }
      })
      .catch(() => {})
    return () => {
      active = false
    }
  }, [])
  const [h3UseCharSheets, setH3UseCharSheets] = useState<boolean>(vp.use_char_sheets ?? true)
  const [h3LmsRepair, setH3LmsRepair] = useState<boolean>(Boolean(vp.lms_repair_pass))
  const [h3AutoTile, setH3AutoTile] = useState<boolean>(vp.auto_tile ?? true)
  const [reversePass, setReversePass] = useState<boolean>(Boolean(vp.reverse_pass))
  const [h3Megapixels, setH3Megapixels] = useState<number>(vp.megapixels ?? 0.65)
  const h3PaddedLen = chunk.original_frame_count <= 5 ? 5 : 5 + Math.ceil((chunk.original_frame_count - 5) / 17) * 17

  // Shared Canny + Seed + Multi-Keyframe Anchors
  const [cannyLow, setCannyLow] = useState<number>(vp.canny_low ?? (currentModel === 'ltx23' ? 0.18 : 0.24))
  const [cannyHigh, setCannyHigh] = useState<number>(vp.canny_high ?? (currentModel === 'ltx23' ? 0.45 : 0.55))
  const [anchorMode, setAnchorMode] = useState<AnchorMode>(vp.anchor_mode ?? 'auto')
  const [anchorStrength, setAnchorStrength] = useState<number>(vp.anchor_strength ?? 0.75)
  const [renderMode, setRenderMode] = useState<'auto' | 'diffusion' | 'local_flow_vfx'>(
    (vp.render_mode as 'auto' | 'diffusion' | 'local_flow_vfx') ?? 'auto',
  )
  const [staticBgLock, setStaticBgLock] = useState<boolean>(Boolean(vp.static_bg_lock))
  const canReverse = renderMode !== 'local_flow_vfx' && ['minimax_h3', 'ltx23', 'wan22_vace'].includes(currentModel)
  const [ignoreSource, setIgnoreSource] = useState<boolean>(Boolean(vp.ignore_source))
  const [seed, setSeed] = useState<number>(vp.seed ?? 42 + chunk.chunk_index)

  const flfAssets = assets.filter((a) => a.kind === 'flf2v_end')
  const openDojoModal = useVideepoStore((s) => s.openDojoModal)
  const setVideoLightbox = useVideepoStore((s) => s.setVideoLightbox)
  const currentUser = useVideepoStore((s) => s.currentUser)
  const canUseFrontier = !currentUser || currentUser.role === 'admin' || Boolean((currentUser as any).can_use_frontier)
  const vidCalPresets = useVideepoStore((s) => s.calibrationPresets).filter((p) => p.stage === 'video')
  const advancedMode = useVideepoStore((s) => s.advancedInspectorMode)
  const autopilotQuality = useVideepoStore((s) => s.autopilotQuality)
  const [showVidAdvanced, setShowVidAdvanced] = useState(false)
  const [runningAutopilotScene, setRunningAutopilotScene] = useState(false)
  const [appliedPresetLabel, setAppliedPresetLabel] = useState<string | null>(null)
  const [omniQueueing, setOmniQueueing] = useState(false)
  const [flowCopying, setFlowCopying] = useState(false)
  const [flowUploading, setFlowUploading] = useState(false)
  const [flowDragOver, setFlowDragOver] = useState(false)
  const showAdv = advancedMode || showVidAdvanced

  const syncVidFromChunk = (c: Chunk) => {
    const nextVp = c.params?.video || {}
    const effModel = (c.video_model_override || project.default_video_model) as VideoModelId
    setModelOverride(c.video_model_override || '')
    setPrompt(c.video_prompt_override || '')
    setNegPrompt(c.video_neg_override || '')
    setFlfAssetId(c.flf2v_end_asset_id || '')
    setLookRefChunkId(c.look_ref_chunk_id || '')
    setLookRefMode(c.look_ref_frame_mode || 'last')
    setLookRefOffset(c.look_ref_frame_offset ?? 0)
    setColorMatchEnabled(Boolean(c.color_match_enabled))
    setColorMatchMethodOverride(c.color_match_method || '')
    setControlModeOverride(c.control_mode || '')
    // LTX-2.3
    setStage1Mode(nextVp.stage1_mode ?? 'dev')
    setStage1Steps(nextVp.stage1_steps ?? 25)
    setStage1Cfg(nextVp.stage1_cfg ?? 3.0)
    setTwoStageUpscale(nextVp.two_stage_upscale ?? true)
    setIcLoraStrength(nextVp.ic_lora_strength ?? 1.0)
    setGuideStrength(nextVp.guide_strength ?? 1.0)
    setFrame0S1(nextVp.frame0_s1_strength ?? 0.9)
    setUseNag(nextVp.use_nag ?? true)
    setNagScale(nextVp.nag_scale ?? 5.0)
    setContextWindows(nextVp.context_windows ?? 'auto')
    // Wan 2.2
    setWanSteps(nextVp.steps ?? 20)
    setHighEnd(nextVp.high_end_step ?? 10)
    setWanShift(nextVp.wan_shift ?? 8.0)
    setWanCfg(nextVp.cfg ?? 5.0)
    setVaceStrength(nextVp.vace_strength ?? 0.8)
    setPinFrame0(nextVp.pin_frame0 ?? true)
    setStabilizeExposure(nextVp.stabilize_exposure ?? (effModel === 'wan22_vace'))
    setNormalizeLatentStart(nextVp.normalize_latent_start ?? true)
    // MiniMax H3
    setH3Mode((nextVp.h3_mode as any) ?? 'ffp')
    const nextTurbo = String(nextVp.turbo_lora || 'lightx2v_silver_8s')
    setH3TurboLora(nextTurbo)
    setH3Steps(nextVp.steps !== undefined ? Number(nextVp.steps) : nextTurbo === 'pika_flex' ? 6 : 8)
    setH3LoraStrength(nextVp.task_lora_strength ?? 1.0)
    setH3QualityLora(String(nextVp.quality_lora || 'none'))
    setH3QualityLoraStrength(nextVp.quality_lora_strength ?? 0.45)
    setH3RefImageSize(nextVp.ref_image_size === 'max' ? 'max' : 'match')
    setH3UseCharSheets(nextVp.use_char_sheets ?? true)
    setH3LmsRepair(Boolean(nextVp.lms_repair_pass))
    setH3AutoTile(nextVp.auto_tile ?? true)
    setReversePass(Boolean(nextVp.reverse_pass))
    setH3Megapixels(nextVp.megapixels ?? 0.65)
    // Shared
    setCannyLow(nextVp.canny_low ?? (effModel === 'ltx23' ? 0.18 : 0.24))
    setCannyHigh(nextVp.canny_high ?? (effModel === 'ltx23' ? 0.45 : 0.55))
    setAnchorMode(nextVp.anchor_mode ?? 'auto')
    setAnchorStrength(nextVp.anchor_strength ?? 0.75)
    setRenderMode((nextVp.render_mode as 'auto' | 'diffusion' | 'local_flow_vfx') ?? 'auto')
    setStaticBgLock(Boolean(nextVp.static_bg_lock))
    setIgnoreSource(Boolean(nextVp.ignore_source))
    if (nextVp.seed !== undefined) setSeed(nextVp.seed)
  }

  useEffect(() => {
    syncVidFromChunk(chunk)
  }, [
    chunk.id,
    chunk.video_model_override,
    chunk.video_prompt_override,
    chunk.video_neg_override,
    chunk.look_ref_chunk_id,
    chunk.color_match_enabled,
    chunk.color_match_method,
    chunk.control_mode,
    JSON.stringify(chunk.params?.video || {}),
  ])

  const handleAutopilotScene = async () => {
    setRunningAutopilotScene(true)
    try {
      const res = await api.queueAutopilot(project.id, {
        mode: 'scene',
        scene_index: chunk.scene_index,
        quality_profile: autopilotQuality,
      })
      if (res.queued) {
        onToast('success', `Autopilot queued Scene ${chunk.scene_index} (${res.chunk_count} chunk(s), ${autopilotQuality})`)
      }
    } catch (err: any) {
      onToast('error', err.message)
    } finally {
      setRunningAutopilotScene(false)
    }
  }
  const lookCandidates = allChunks.filter(
    (c) =>
      c.id !== chunk.id &&
      (c.video_takes.some((v) => v.is_active) || c.keyframe_takes.some((k) => k.is_active)),
  )
  const prevRendered = [...lookCandidates]
    .filter((c) => c.chunk_index < chunk.chunk_index && c.video_takes.some((v) => v.is_active))
    .pop()
  const hasRenderedTake = chunk.video_takes.some((v) => v.is_active)

  const handleCaptureStyleRef = async () => {
    setCapturing(true)
    try {
      const asset = await api.captureStyleRef(chunk.id, {
        frame_mode: captureMode,
        frame_offset: captureOffset,
      })
      await onRefreshAll()
      onToast('success', `Saved "${asset.name}" to Left Sidebar → Other Assets (drag onto any Lane 3 card!)`)
    } catch (err: any) {
      onToast('error', err.message)
    } finally {
      setCapturing(false)
    }
  }

  const buildPatch = () => ({
    video_model_override: modelOverride || null,
    video_prompt_override: prompt.trim() || null,
    video_neg_override: negPrompt.trim() || null,
    flf2v_end_asset_id: flfAssetId || null,
    look_ref_chunk_id: lookRefChunkId || null,
    look_ref_frame_mode: lookRefMode,
    look_ref_frame_offset: lookRefOffset,
    color_match_enabled: colorMatchEnabled,
    color_match_method: (colorMatchMethodOverride || null) as ColorMatchMethod | null,
    control_mode: (controlModeOverride || null) as ControlMode | null,
    params: {
      video:
        currentModel === 'ltx23'
          ? {
              stage1_mode: stage1Mode,
              reverse_pass: canReverse && reversePass,
              stage1_steps: stage1Steps,
              stage1_cfg: stage1Cfg,
              two_stage_upscale: twoStageUpscale,
              ic_lora_strength: icLoraStrength,
              guide_strength: guideStrength,
              frame0_s1_strength: frame0S1,
              use_nag: useNag,
              nag_scale: nagScale,
              context_windows: contextWindows,
              canny_low: cannyLow,
              canny_high: cannyHigh,
              anchor_mode: anchorMode,
              anchor_strength: anchorStrength,
              render_mode: renderMode,
              static_bg_lock: staticBgLock,
              ignore_source: ignoreSource,
              seed,
            }
          : currentModel === 'minimax_h3'
            ? {
                h3_mode: h3Mode,
                turbo_lora: h3TurboLora,
                steps: h3Steps,
                shift_video: h3TurboLora === 'pika_flex' ? 12.0 : 10.0,
                shift_audio: 3.0,
                task_lora_strength: h3LoraStrength,
                quality_lora: h3QualityLora,
                quality_lora_strength: h3QualityLoraStrength,
                ref_image_size: h3RefImageSize,
                use_char_sheets: h3UseCharSheets,
                lms_repair_pass: h3LmsRepair,
                auto_tile: h3AutoTile,
                reverse_pass: canReverse && reversePass,
                megapixels: h3Megapixels,
                canny_low: cannyLow,
                canny_high: cannyHigh,
                render_mode: renderMode,
                static_bg_lock: staticBgLock,
                seed,
              }
            : {
                steps: wanSteps,
                high_end_step: highEnd,
                wan_shift: wanShift,
                reverse_pass: canReverse && reversePass,
                cfg: wanCfg,
                vace_strength: vaceStrength,
                canny_low: cannyLow,
                canny_high: cannyHigh,
                pin_frame0: pinFrame0,
                stabilize_exposure: stabilizeExposure,
                normalize_latent_start: normalizeLatentStart,
                context_windows: contextWindows,
                anchor_mode: anchorMode,
                anchor_strength: anchorStrength,
                render_mode: renderMode,
                static_bg_lock: staticBgLock,
                seed,
              },
    },
  })

  const handleSave = async () => {
    try {
      const updated = await api.updateChunk(chunk.id, buildPatch())
      onChunkUpdated(updated)
      onToast('success', 'Saved video render settings')
    } catch (err: any) {
      onToast('error', err.message)
    }
  }

  const upsertJobs = useVideepoStore((s) => s.upsertJobs)
  const [submittingRender, setSubmittingRender] = useState(false)

  const handleRenderWithOverride = async (paramsOverride?: Record<string, any>, forceModel?: VideoModelId) => {
    if (submittingRender) return
    setSubmittingRender(true)
    try {
      const targetModel = forceModel ?? currentModel
      const updated = await api.updateChunk(chunk.id, buildPatch())
      onChunkUpdated(updated)
      const res: any = await api.queueVideos(project.id, {
        mode: 'single',
        chunk_ids: [chunk.id],
        model_id: targetModel,
        ...(paramsOverride ? { params_override: paramsOverride } : {}),
      })
      if (Array.isArray(res?.jobs) && res.jobs.length > 0) upsertJobs(res.jobs)
    } catch (err: any) {
      onToast('error', err.message)
    } finally {
      setSubmittingRender(false)
    }
  }

  const handleRender = () => handleRenderWithOverride()

  return (
    <div className="space-y-4 text-xs">
      <div>
        <h3 className="text-sm font-semibold text-white flex items-center gap-1.5">
          <Film className="w-4 h-4 text-emerald-400" />
          Video Chunk · #{String(chunk.chunk_index).padStart(4, '0')}
        </h3>
        <p className="text-[11px] text-slate-400 mt-0.5">
          {chunk.original_frame_count}f ({chunk.duration_sec.toFixed(2)}s)
          {chunk.source_in_frame != null && chunk.source_out_frame != null
            ? ` · Master f${chunk.source_in_frame}–${chunk.source_out_frame - 1}`
            : ''}{' '}
          · Original audio remuxed
        </p>
      </div>

      {chunk.partial_coverage?.is_partial && (
        <div className="p-2.5 rounded-lg bg-amber-950/35 border border-amber-500/45 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-amber-300">
              OTIO Partial Take Preserved · {chunk.partial_coverage.covered_frames}/{chunk.partial_coverage.total_frames}f
            </span>
            <span className="text-[10px] font-mono text-amber-200/85">
              f{chunk.partial_coverage.covered_local_range[0]}–{chunk.partial_coverage.covered_local_range[1] - 1}
            </span>
          </div>
          <p className="text-[10px] text-slate-300 leading-relaxed">
            {chunk.partial_coverage.missing_head_frames > 0 && chunk.partial_coverage.missing_tail_frames > 0
              ? `Missing ${chunk.partial_coverage.missing_head_frames}f head + ${chunk.partial_coverage.missing_tail_frames}f tail.`
              : chunk.partial_coverage.missing_head_frames > 0
                ? `Missing ${chunk.partial_coverage.missing_head_frames}f head (reverse delta + 22f morph bridge).`
                : `Missing ${chunk.partial_coverage.missing_tail_frames}f tail (forward FFP delta + 22f morph bridge).`}{' '}
            Extend renders only the uncovered frames and morph-stitches onto v{chunk.partial_coverage.take_version ?? 1}.
          </p>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={submittingRender}
              onClick={() => handleRenderWithOverride({ partial_extend: true }, 'minimax_h3')}
              className="flex-1 py-1.5 px-2.5 rounded bg-amber-500/25 hover:bg-amber-500/35 text-amber-100 border border-amber-400/60 font-semibold text-[10px] cursor-pointer disabled:opacity-50"
            >
              {submittingRender ? 'Queuing...' : 'Extend Missing Frames (OTIO Delta)'}
            </button>
            <button
              type="button"
              disabled={submittingRender}
              onClick={() => handleRenderWithOverride({ full_rerender: true })}
              className="py-1.5 px-2 rounded bg-[#181f33] hover:bg-[#222c47] text-slate-300 border border-[#2d3859] text-[10px] cursor-pointer disabled:opacity-50"
              title="Re-render all frames of this chunk from scratch"
            >
              Full Re-Render
            </button>
          </div>
        </div>
      )}

      {chunk.video_takes.length > 1 && (
        <div className="p-2 rounded-lg bg-[#0d141d] border border-emerald-500/35 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1 flex-wrap min-w-0">
            <span className="text-[10px] text-emerald-300 font-semibold mr-1 shrink-0">Takes:</span>
            {chunk.video_takes.map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={async () => {
                  if (!t.is_active) onChunkUpdated(await api.patchVideoTake(t.id, { is_active: true }))
                }}
                title={`${t.is_active ? 'Active take' : 'Switch to this take'} (${t.model_id})`}
                className={`px-1.5 py-0.5 rounded font-mono text-[10px] border cursor-pointer transition-colors ${
                  t.is_active
                    ? 'bg-emerald-500/25 text-emerald-100 border-emerald-400/70 font-semibold'
                    : 'bg-[#151c2c] text-slate-300 border-[#28334d] hover:border-emerald-400/50 hover:text-white'
                }`}
              >
                v{t.version}
              </button>
            ))}
          </div>
          {(() => {
            const act = chunk.video_takes.find((t) => t.is_active) || chunk.video_takes[0]
            return act ? (
              <button
                type="button"
                onClick={() =>
                  setVideoLightbox({
                    mode: 'single',
                    title: `Chunk #${String(chunk.chunk_index).padStart(4, '0')} · Clip v${act.version} (${act.model_id})`,
                    subtitle: `${formatTimecode(chunk.start_sec)} – ${formatTimecode(chunk.end_sec)} · Original Audio`,
                    src: mediaUrl.videoTake(act.id),
                  })
                }
                title="Preview active take in lightbox"
                className="px-2 py-0.5 rounded bg-emerald-600/25 hover:bg-emerald-600/45 text-emerald-200 border border-emerald-500/45 text-[10px] flex items-center gap-1 shrink-0 cursor-pointer"
              >
                <Play className="w-2.5 h-2.5 fill-current" />
                Play v{act.version}
              </button>
            ) : null
          })()}
        </div>
      )}

      {chunk.shot_archetype && (
        <div
          className="px-2.5 py-1.5 rounded-lg bg-[#141928] border border-indigo-500/25 flex items-center justify-between gap-2 text-[10px]"
          title={(chunk.shot_archetype.reasons || []).join(' • ')}
        >
          <div className="flex items-center gap-1.5 min-w-0">
            <span className="text-slate-400 uppercase tracking-wider shrink-0">Archetype</span>
            <span className="px-1.5 py-0.5 rounded bg-indigo-500/20 text-indigo-200 border border-indigo-400/35 font-medium truncate">
              {chunk.shot_archetype.label}
            </span>
          </div>
          <span
            className={`px-1.5 py-0.5 rounded font-semibold uppercase tracking-wider shrink-0 border ${
              chunk.shot_archetype.difficulty === 'easy'
                ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35'
                : chunk.shot_archetype.difficulty === 'medium'
                  ? 'bg-amber-500/15 text-amber-300 border-amber-500/35'
                  : 'bg-rose-500/15 text-rose-300 border-rose-500/35'
            }`}
          >
            {chunk.shot_archetype.difficulty}
          </span>
        </div>
      )}

      {chunk.source_link && (
        <LinkedParentSourceCard
          project={project}
          chunk={chunk}
          onChunkUpdated={onChunkUpdated}
          onToast={onToast}
        />
      )}

      {chunk.source_segments && chunk.source_segments.length > 0 && (
        <div className="p-2.5 rounded-lg bg-[#161a2a] border border-indigo-500/40 space-y-1.5 text-[11px]">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[10px] uppercase tracking-wider text-indigo-300 font-semibold">
              Multi-Parent Intro Segments ({chunk.source_segments.length})
            </span>
            <button
              type="button"
              onClick={async () => {
                try {
                  const res = await api.deriveChunkFromSourceLink(chunk.id)
                  if (res?.chunk) onChunkUpdated(res.chunk)
                  onToast('success', `Re-stitched #${String(chunk.chunk_index).padStart(4, '0')} from ${chunk.source_segments!.length} parents`)
                } catch (err: any) {
                  onToast('error', err.message || 'Multi-parent stitch failed')
                }
              }}
              className="px-2 py-0.5 rounded bg-indigo-500/25 hover:bg-indigo-500/40 text-indigo-100 border border-indigo-400/40 text-[10px] cursor-pointer"
            >
              Re-Stitch
            </button>
          </div>
          <div className="space-y-1">
            {chunk.source_segments.map((seg) => (
              <div
                key={seg.id}
                className="flex items-center justify-between gap-2 px-2 py-1 rounded bg-[#0e1220] border border-[#232b45] text-[10px]"
              >
                <span className="font-mono text-slate-200">
                  f{seg.child_start_frame}–{seg.child_end_frame} ← #{String(seg.parent_chunk_index).padStart(4, '0')} @ f{seg.parent_offset_frames}
                  {seg.transition_type === 'crossfade' && seg.transition_frames > 0 ? ` (${seg.transition_frames}f fade)` : ''}
                </span>
                <span className={seg.parent_has_render ? 'text-emerald-300' : 'text-amber-300'}>
                  {seg.is_synced ? 'Synced' : seg.parent_has_render ? 'Ready' : 'Waiting'}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {chunk.start_sec < 95 && (
        <label
          className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-[#141928] border border-slate-700/60 text-[11px] text-slate-200 cursor-pointer"
          title="Exclude this intro chunk from future cross-episode Intro Matcher scans"
        >
          <input
            type="checkbox"
            checked={Boolean(chunk.intro_unique)}
            onChange={async (e) => {
              try {
                const updated = await api.updateChunk(chunk.id, { intro_unique: e.target.checked } as any)
                onChunkUpdated(updated)
                onToast('info', e.target.checked ? 'Marked Unique to Intro (excluded from future episode scans)' : 'Re-enabled for future episode intro scans')
              } catch (err: any) {
                onToast('error', err.message)
              }
            }}
            className="accent-cyan-400"
          />
          Unique to Intro (skip future episode scans)
        </label>
      )}

      {/* Video Model Selector */}
      <div className="p-2.5 rounded-lg bg-[#161a2a] border border-[#252c45] space-y-2">
        <div className="flex items-center justify-between gap-2">
          <label className="block text-[10px] uppercase tracking-wider text-emerald-300 font-semibold">
            Video Generation Model
          </label>
          <button
            type="button"
            onClick={() => openDojoModal({ chunkIds: [chunk.id], stage: 'video' })}
            title="Calibrate LTX-2.3 / Wan 2.2 settings & prompts for this chunk in the Dojo"
            className="px-2 py-0.5 rounded bg-amber-500/15 hover:bg-amber-500/30 text-amber-200 border border-amber-400/40 text-[10px] font-medium flex items-center gap-1 cursor-pointer"
          >
            <Flame className="w-3 h-3 text-amber-400" />
            Calibrate in Dojo
          </button>
        </div>
        {vidCalPresets.length > 0 && (
          <select
            defaultValue=""
            onChange={async (e) => {
              const pid = e.target.value
              if (!pid) return
              e.target.value = ''
              try {
                const res = await api.applyCalibrationPreset(project.id, pid, {
                  scope: 'selected',
                  chunk_ids: [chunk.id],
                })
                if (res.chunks?.[0]) {
                  syncVidFromChunk(res.chunks[0])
                  onChunkUpdated(res.chunks[0])
                }
                setAppliedPresetLabel(`${res.preset.name} (${res.preset.model_id})`)
                onToast('success', `Applied "${res.preset.name}" (${res.preset.model_id}) to Chunk #${String(chunk.chunk_index).padStart(4, '0')}`)
              } catch (err: any) {
                onToast('error', err.message)
              }
            }}
            className="w-full px-2 py-1 rounded bg-emerald-950/30 border border-emerald-500/40 text-[10px] text-emerald-200"
          >
            <option value="">Apply saved Dojo Clip Preset...</option>
            {vidCalPresets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name} ({p.model_id})
              </option>
            ))}
          </select>
        )}
        {!showAdv ? (
          <div className="space-y-1.5 pt-0.5">
            <div className="text-[10px] text-slate-300 flex items-center justify-between gap-1 px-2 py-1 rounded bg-[#0d111e] border border-[#232b45]">
              <span className="truncate">
                <strong className="text-emerald-300">
                  {currentModel === 'ltx23'
                    ? 'LTX-2.3'
                    : currentModel === 'minimax_h3'
                      ? `MiniMax H3 (${h3Mode.toUpperCase()})`
                      : currentModel === 'cloud_gemini_omni'
                        ? 'Gemini Omni 1.2 Flash'
                        : `Wan 2.2 (shift ${wanShift})`}
                </strong> ·{' '}
                {canReverse && reversePass ? 'Reverse · end anchor' : anchorMode === 'auto'
                  ? chunk.original_frame_count > 65
                    ? 'Auto Start+End'
                    : 'Auto Start-Only'
                  : anchorMode.replace('_', '+')}
              </span>
              <span className="text-[9px] text-cyan-300 shrink-0">
                {appliedPresetLabel ? 'Preset Active' : 'Smart Auto ON'}
              </span>
            </div>
            <button
              type="button"
              disabled={runningAutopilotScene}
              onClick={handleAutopilotScene}
              className="w-full py-1.5 px-2 rounded-md bg-gradient-to-r from-cyan-600/35 to-violet-600/35 hover:from-cyan-600/50 hover:to-violet-600/50 text-cyan-100 border border-cyan-400/45 text-[11px] font-medium flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              <Rocket className="w-3.5 h-3.5 text-cyan-300" />
              {runningAutopilotScene ? 'Queueing Autopilot...' : `Autopilot Scene S${chunk.scene_index} (${autopilotQuality === 'cinema_qa' ? 'Cinema + QA' : autopilotQuality})`}
            </button>
          </div>
        ) : (
          <>
            <select
              value={modelOverride}
              onChange={(e) => setModelOverride(e.target.value)}
              className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
            >
              <option value="">
                Project Default ({project.default_video_model === 'ltx23' ? 'LTX-2.3 22B' : project.default_video_model === 'minimax_h3' ? 'MiniMax H3 ref2va' : project.default_video_model === 'cloud_gemini_omni' ? 'Gemini Omni 1.2 Flash' : 'Wan 2.2 Fun VACE'})
              </option>
              <option value="ltx23">LTX-2.3 22B (IC-LoRA + 2× Upscaler)</option>
              <option value="minimax_h3">MiniMax H3 ref2va (LightX2V 8s · Multi-Ref)</option>
              <option value="wan22_vace">Wan 2.2 Fun VACE 14B</option>
              {canUseFrontier && (
                <option value="cloud_gemini_omni">Gemini Omni 1.2 Flash (Frontier · API Credits)</option>
              )}
            </select>
            <div className="grid grid-cols-3 gap-1.5 pt-1">
              <div className="col-span-2">
                <label className="block text-[10px] text-slate-400 mb-0.5">Multi-Keyframe Anchors</label>
                <select
                  value={anchorMode}
                  onChange={(e) => setAnchorMode(e.target.value as AnchorMode)}
                  className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-200"
                >
                  <option value="auto">Auto (Start+End if &gt;65f)</option>
                  <option value="start_only">Start Only (Fast)</option>
                  <option value="start_end">Start + End (Chained via FLUX.2)</option>
                  <option value="start_mid_end">Start + Mid + End (Long / Reveal)</option>
                </select>
              </div>
              <div>
                <label className="block text-[10px] text-slate-400 mb-0.5">Anchor Str</label>
                <input
                  type="number"
                  step={0.05}
                  min={0.35}
                  max={0.95}
                  disabled={anchorMode === 'start_only'}
                  value={anchorStrength}
                  onChange={(e) => setAnchorStrength(Number(e.target.value))}
                  className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] font-mono text-white disabled:opacity-40"
                />
              </div>
            </div>
          </>
        )}
      </div>

      {canReverse && (showAdv || reversePass) && (
        <label
          className="flex items-center gap-1.5 text-[11px] text-amber-200 cursor-pointer"
          title="Anchor the reversed guide with the selected end asset or active keyframe, then restore forward playback"
        >
          <input
            type="checkbox"
            checked={reversePass}
            onChange={(e) => setReversePass(e.target.checked)}
            className="accent-amber-400"
          />
          Reverse Pass (Last-Frame Anchor)
        </label>
      )}

      {/* Shot Continuity Look + Color-Grade Match + Capture Style Ref (Advanced Drawer in Simple Mode) */}
      {showAdv && (
        <>
          <div className="p-2.5 rounded-lg bg-[#141c2d] border border-cyan-500/35 space-y-2">
            <div className="flex items-center justify-between gap-1">
              <span className="text-[10px] uppercase tracking-wider text-cyan-300 font-semibold flex items-center gap-1">
                <Link2 className="w-3.5 h-3.5" />
                Shot Continuity Look
              </span>
              {prevRendered && lookRefChunkId !== prevRendered.id && (
                <button
                  type="button"
                  onClick={() => setLookRefChunkId(prevRendered.id)}
                  className="text-[10px] px-1.5 py-0.5 rounded bg-cyan-500/15 hover:bg-cyan-500/30 text-cyan-200 border border-cyan-500/35 cursor-pointer"
                >
                  Match Prev (#{String(prevRendered.chunk_index).padStart(4, '0')})
                </button>
              )}
            </div>
            <select
              value={lookRefChunkId}
              onChange={(e) => setLookRefChunkId(e.target.value)}
              className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-white"
            >
              <option value="">Auto (Same-Scene Continuity)</option>
              {lookCandidates.map((c) => {
                const hasVid = c.video_takes.some((v) => v.is_active)
                return (
                  <option key={c.id} value={c.id}>
                    Chunk #{String(c.chunk_index).padStart(4, '0')} · S{c.scene_index} ({hasVid ? 'Rendered Clip' : 'Stylized KF'})
                  </option>
                )
              })}
            </select>
            {lookRefChunkId && (
              <>
                <div className="flex items-center gap-2">
                  <select
                    value={lookRefMode}
                    onChange={(e) => setLookRefMode(e.target.value as any)}
                    className="flex-1 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-200"
                  >
                    <option value="last">Last Frame of Clip</option>
                    <option value="middle">Middle Frame</option>
                    <option value="first">First Frame</option>
                    <option value="custom">Custom Frame #</option>
                  </select>
                  {lookRefMode === 'custom' && (
                    <input
                      type="number"
                      min={0}
                      value={lookRefOffset}
                      onChange={(e) => setLookRefOffset(Number(e.target.value))}
                      className="w-16 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] font-mono text-white"
                    />
                  )}
                </div>
                <label className="flex items-center gap-2 text-[11px] text-cyan-100 cursor-pointer pt-0.5">
                  <input
                    type="checkbox"
                    checked={colorMatchEnabled}
                    onChange={(e) => setColorMatchEnabled(e.target.checked)}
                    className="accent-cyan-400"
                  />
                  Color-Grade Match (locks exposure & palette)
                </label>
                {colorMatchEnabled && (
                  <div className="flex items-center gap-2 pl-5">
                    <span className="text-[10px] text-slate-400 shrink-0">Algorithm</span>
                    <select
                      value={colorMatchMethodOverride}
                      onChange={(e) => setColorMatchMethodOverride(e.target.value)}
                      className="flex-1 px-1.5 py-0.5 rounded bg-[#0c0f18] border border-[#2a314a] text-[10px] text-cyan-100"
                    >
                      <option value="">Project Default ({project.color_match_method || 'mkl'})</option>
                      <option value="mkl">MKL (Smooth)</option>
                      <option value="hm-mvgd-hm">HM-MVGD-HM (Strong Palette)</option>
                      <option value="reinhard">Reinhard LAB (Legacy)</option>
                    </select>
                  </div>
                )}
              </>
            )}
          </div>

          {hasRenderedTake && (
            <div className="p-2.5 rounded-lg bg-[#161a2a] border border-amber-500/30 space-y-2">
              <div className="text-[10px] uppercase tracking-wider text-amber-300 font-semibold flex items-center gap-1">
                <Camera className="w-3.5 h-3.5" />
                Reuse This Clip's Look
              </div>
              <div className="flex items-center gap-1.5">
                <select
                  value={captureMode}
                  onChange={(e) => setCaptureMode(e.target.value as any)}
                  className="flex-1 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-200"
                >
                  <option value="last">Last Frame</option>
                  <option value="middle">Middle Frame</option>
                  <option value="first">First Frame</option>
                  <option value="custom">Custom Frame #</option>
                </select>
                {captureMode === 'custom' && (
                  <input
                    type="number"
                    min={0}
                    value={captureOffset}
                    onChange={(e) => setCaptureOffset(Number(e.target.value))}
                    className="w-14 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] font-mono"
                  />
                )}
              </div>
              <button
                type="button"
                disabled={capturing}
                onClick={handleCaptureStyleRef}
                className="w-full py-1.5 rounded-md bg-amber-500/20 hover:bg-amber-500/35 text-amber-200 border border-amber-500/40 font-medium flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                <Camera className="w-3.5 h-3.5" />
                {capturing ? 'Capturing...' : 'Capture Frame → Style Ref Asset'}
              </button>
            </div>
          )}
        </>
      )}

      {/* Google Frontier Video: Gemini Omni 1.2 Flash (API) + Google Flow Handoff & Re-Import */}
      {canUseFrontier && (
        <div className="p-2.5 rounded-lg bg-gradient-to-br from-[#131b2e] to-[#17162b] border border-sky-500/35 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[10px] uppercase tracking-wider text-sky-300 font-semibold flex items-center gap-1">
              <Sparkles className="w-3.5 h-3.5 text-sky-400" />
              Google Video (Omni API &amp; Flow)
            </span>
            <a
              href="https://labs.google/fx/tools/flow"
              target="_blank"
              rel="noreferrer"
              className="text-[10px] text-sky-300 hover:text-sky-200 flex items-center gap-0.5"
              title="Open Google Flow in a new tab"
            >
              Open Flow <ExternalLink className="w-2.5 h-2.5" />
            </a>
          </div>

          <button
            type="button"
            disabled={omniQueueing || Boolean(activeJob)}
            onClick={async () => {
              setOmniQueueing(true)
              try {
                const res = await api.queueVideos(project.id, {
                  mode: 'single',
                  chunk_ids: [chunk.id],
                  model_id: 'cloud_gemini_omni',
                  params_override: { omni_mode: 'first_frame' },
                })
                if (res.jobs?.length) upsertJobs(res.jobs)
                onToast('success', `Queued Gemini Omni 1.2 Flash render for Chunk #${String(chunk.chunk_index).padStart(4, '0')}`)
              } catch (err: any) {
                onToast('error', err.message || 'Failed to queue Gemini Omni 1.2 Flash')
              } finally {
                setOmniQueueing(false)
              }
            }}
            className="w-full py-1.5 px-2.5 rounded-md bg-sky-600/30 hover:bg-sky-500/45 border border-sky-400/45 text-sky-100 text-[11px] font-medium flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
          >
            {omniQueueing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5 text-sky-300" />}
            {omniQueueing ? 'Queueing Gemini Omni...' : 'Render with Gemini Omni 1.2 Flash (API)'}
          </button>

          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              disabled={flowCopying}
              onClick={async () => {
                setFlowCopying(true)
                try {
                  const info = await api.getFlowHandoff(chunk.id)
                  await navigator.clipboard.writeText(info.flow_prompt)
                  onToast(
                    'success',
                    `Copied Flow prompt (#${String(chunk.chunk_index).padStart(4, '0')} · ${info.aspect_ratio} · ${info.duration_sec}s)`,
                  )
                } catch (err: any) {
                  onToast('error', err.message || 'Failed to copy Flow prompt')
                } finally {
                  setFlowCopying(false)
                }
              }}
              className="py-1.5 px-2 rounded bg-[#0e1424] hover:bg-[#172038] border border-sky-500/30 text-sky-200 text-[10px] font-medium flex items-center justify-center gap-1 cursor-pointer disabled:opacity-50"
            >
              <Copy className="w-3 h-3" />
              {flowCopying ? 'Copying...' : 'Copy Flow Prompt'}
            </button>
            <a
              href={`/api/v1/chunks/${chunk.id}/flow-handoff.zip`}
              download={`videepo_chunk_${String(chunk.chunk_index).padStart(4, '0')}_flow_packet.zip`}
              className="py-1.5 px-2 rounded bg-[#0e1424] hover:bg-[#172038] border border-sky-500/30 text-sky-200 text-[10px] font-medium flex items-center justify-center gap-1"
            >
              <Download className="w-3 h-3" />
              Flow Packet (.zip)
            </a>
          </div>

          <label
            onDragOver={(e) => {
              e.preventDefault()
              setFlowDragOver(true)
            }}
            onDragLeave={() => setFlowDragOver(false)}
            onDrop={async (e) => {
              e.preventDefault()
              setFlowDragOver(false)
              const file = e.dataTransfer.files?.[0]
              if (!file) return
              setFlowUploading(true)
              try {
                const res = await api.uploadFlowVideoTake(chunk.id, file, 'google_flow')
                if (res.chunk) onChunkUpdated(res.chunk)
                onToast(
                  'success',
                  `Imported Google Flow take v${res.version} (trimmed to ${chunk.original_frame_count}f + original audio muxed)`,
                )
              } catch (err: any) {
                onToast('error', err.message || 'Google Flow MP4 import failed')
              } finally {
                setFlowUploading(false)
              }
            }}
            className={`block w-full py-2 px-2.5 rounded-md border border-dashed text-center text-[10px] cursor-pointer transition-colors ${
              flowDragOver
                ? 'border-sky-400 bg-sky-500/20 text-sky-100'
                : 'border-sky-500/35 bg-[#0c1120] hover:bg-[#131b31] text-slate-300'
            }`}
          >
            <input
              type="file"
              accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm"
              className="hidden"
              disabled={flowUploading}
              onChange={async (e) => {
                const file = e.target.files?.[0]
                e.target.value = ''
                if (!file) return
                setFlowUploading(true)
                try {
                  const res = await api.uploadFlowVideoTake(chunk.id, file, 'google_flow')
                  if (res.chunk) onChunkUpdated(res.chunk)
                  onToast(
                    'success',
                    `Imported Google Flow take v${res.version} (trimmed to ${chunk.original_frame_count}f + original audio muxed)`,
                  )
                } catch (err: any) {
                  onToast('error', err.message || 'Google Flow MP4 import failed')
                } finally {
                  setFlowUploading(false)
                }
              }}
            />
            <span className="inline-flex items-center gap-1.5 font-medium">
              {flowUploading ? <Loader2 className="w-3.5 h-3.5 animate-spin text-sky-300" /> : <Upload className="w-3.5 h-3.5 text-sky-400" />}
              {flowUploading
                ? 'Trimming & muxing original audio...'
                : 'Drop or click to import Google Flow MP4 (auto-trim + 1:1 audio)'}
            </span>
          </label>
        </div>
      )}

      {/* Phase 3: GPT-6.3 Astra Output QA & 1-Click Fix Diagnosis */}
      {chunk.video_takes.length > 0 && (
        <AstraOutputQaPanel
          projectId={project.id}
          chunk={chunk}
          onApplied={(updated, changes) => {
            onChunkUpdated(updated)
            onToast('success', `Applied Astra fix: ${changes.join(', ') || 'updated chunk'}`)
          }}
          onToast={onToast}
        />
      )}

      {/* Prompts */}
      <div className="space-y-2">
        {chunk.analysis && chunk.analysis.use_grounded_video_prompt && chunk.analysis.recommended_video_prompt && !prompt.trim() && (
          <div
            onClick={onInspectAnalysis}
            className="p-2 rounded-md bg-emerald-950/35 border border-emerald-500/35 text-[10px] text-emerald-200 cursor-pointer hover:bg-emerald-950/55"
          >
            <div className="font-semibold flex items-center gap-1">
              <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
              Using Swimlane 2 Motion Prompt ({chunk.analysis.camera_motion.replace('_', ' ')} · {chunk.analysis.scene_type.replace('_', ' ')})
            </div>
            <div className="text-emerald-200/80 line-clamp-2 mt-0.5">
              {chunk.analysis.motion_description || chunk.analysis.scene_description}
            </div>
          </div>
        )}
        {chunk.analysis?.video_advisory && (
          <div className="p-2 rounded-md bg-amber-950/35 border border-amber-500/35 text-[10px] text-amber-100 space-y-1.5">
            <div className="font-semibold text-amber-300 flex items-center gap-1">
              <Lightbulb className="w-3.5 h-3.5" />
              Render Advisory
            </div>
            <p className="leading-snug text-amber-100/90">{chunk.analysis.video_advisory}</p>
            {currentModel === 'ltx23' && chunk.analysis.scene_type === 'empty_environment' && chunk.analysis.motion_intensity === 'minimal' && stage1Mode !== 'distilled' && (
              <button
                type="button"
                onClick={() => setStage1Mode('distilled')}
                className="px-2 py-0.5 rounded bg-amber-500/20 hover:bg-amber-500/35 text-amber-200 border border-amber-500/40 cursor-pointer"
              >
                Apply Hint: Switch to Distilled (8-step)
              </button>
            )}
          </div>
        )}
        <div className="flex items-center justify-between">
          <label className="text-[11px] font-medium text-slate-300">Video Prompt Override</label>
          {presets.length > 0 && (
            <select
              value=""
              onChange={(e) => {
                const p = presets.find((x) => x.id === e.target.value)
                if (p) {
                  setPrompt(p.prompt)
                  if (p.negative_prompt) setNegPrompt(p.negative_prompt)
                }
              }}
              className="text-[10px] bg-[#161b2c] border border-[#2a324e] rounded px-1.5 py-0.5 text-slate-300"
            >
              <option value="">Load Preset...</option>
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          )}
        </div>
        <textarea
          rows={4}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          placeholder="Leave blank to use Project Default video prompt..."
          className="w-full p-2 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-100 resize-y"
        />
        {showAdv && (
          <>
            <label className="block text-[11px] text-slate-400">Negative Prompt Override</label>
            <textarea
              rows={2}
              value={negPrompt}
              onChange={(e) => setNegPrompt(e.target.value)}
              placeholder="Leave blank to use Project Default..."
              className="w-full p-2 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-300 resize-y"
            />
          </>
        )}
      </div>

      {!advancedMode && (
        <button
          type="button"
          onClick={() => setShowVidAdvanced((v) => !v)}
          className="w-full px-2.5 py-1.5 rounded-lg bg-[#141827] hover:bg-[#1a2035] border border-[#252d47] text-[10px] text-slate-300 flex items-center justify-between cursor-pointer"
        >
          <span className="flex items-center gap-1.5 font-medium">
            {showVidAdvanced ? <ChevronDown className="w-3 h-3 text-slate-400" /> : <ChevronRight className="w-3 h-3 text-slate-400" />}
            Advanced Engine Settings (Model, Anchors, Canny, Continuity)
          </span>
          <span className="text-slate-500">{showVidAdvanced ? 'Hide' : 'Show'}</span>
        </button>
      )}

      {/* Model-Specific Parameters */}
      {showAdv && (currentModel === 'ltx23' ? (
        <div className="space-y-2 p-2.5 rounded-lg bg-[#161a2a] border border-[#252c45]">
          <div className="text-[10px] uppercase tracking-wider text-emerald-300 font-semibold">
            LTX-2.3 Parameters ({chunk.ltx_length}f padded → {chunk.original_frame_count}f)
          </div>
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="block text-[10px] text-slate-400">Stage 1 Mode</label>
              <select value={stage1Mode} onChange={(e) => setStage1Mode(e.target.value as any)} className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]">
                <option value="dev">Full Dev (25s STG)</option>
                <option value="distilled">Distilled Fast (8s)</option>
              </select>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">Steps / CFG</label>
              <div className="flex gap-1 mt-0.5">
                <input type="number" value={stage1Steps} onChange={(e) => setStage1Steps(Number(e.target.value))} className="w-1/2 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
                <input type="number" step={0.5} value={stage1Cfg} onChange={(e) => setStage1Cfg(Number(e.target.value))} className="w-1/2 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
              </div>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">IC-LoRA Str</label>
              <input type="number" step={0.05} value={icLoraStrength} onChange={(e) => setIcLoraStrength(Number(e.target.value))} className="w-full mt-0.5 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">Guide / F0 Str</label>
              <div className="flex gap-1 mt-0.5">
                <input type="number" step={0.05} value={guideStrength} onChange={(e) => setGuideStrength(Number(e.target.value))} className="w-1/2 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
                <input type="number" step={0.05} value={frame0S1} onChange={(e) => setFrame0S1(Number(e.target.value))} className="w-1/2 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
              </div>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">Canny Low / High</label>
              <div className="flex gap-1 mt-0.5">
                <input type="number" step={0.02} value={cannyLow} onChange={(e) => setCannyLow(Number(e.target.value))} className="w-1/2 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
                <input type="number" step={0.02} value={cannyHigh} onChange={(e) => setCannyHigh(Number(e.target.value))} className="w-1/2 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
              </div>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">Seed</label>
              <div className="flex gap-1 mt-0.5">
                <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} className="flex-1 min-w-0 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a] font-mono" />
                <button type="button" onClick={() => setSeed(Math.floor(Math.random() * 999999))} className="px-1.5 rounded bg-[#1d2338] border border-[#2e3857] cursor-pointer">
                  <Dices className="w-3 h-3" />
                </button>
              </div>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">Structure Control</label>
              <select
                value={controlModeOverride}
                onChange={(e) => setControlModeOverride(e.target.value)}
                className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]"
              >
                <option value="">Default ({project.control_mode || 'canny'})</option>
                <option value="canny">Canny Edges</option>
                <option value="depth">Depth Anything V2</option>
                <option value="canny_depth">Depth + Canny Hybrid</option>
                <option value="vda_depth">Video Depth Anything (GPU)</option>
                <option value="vda_canny_depth">VDA Depth + Canny Hybrid (GPU)</option>
              </select>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">Context Windows</label>
              <select
                value={contextWindows}
                onChange={(e) => setContextWindows(e.target.value as ContextWindowsMode)}
                title="Sliding context windows for long clips (>121f) using core LTXVContextWindows"
                className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]"
              >
                <option value="auto">Auto (&gt;121f)</option>
                <option value="on">Always On</option>
                <option value="off">Off</option>
              </select>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 pt-1">
            <label className="flex items-center gap-2 text-[11px] text-slate-300 cursor-pointer">
              <input type="checkbox" checked={twoStageUpscale} onChange={(e) => setTwoStageUpscale(e.target.checked)} className="accent-emerald-500" />
              2× Spatial Latent Upscaler + Distilled Refine
            </label>
            <label
              className="flex items-center gap-2 text-[11px] text-amber-200 cursor-pointer"
              title="Locks the static background to Frame 0 using a hole-free foreground motion matte to eliminate background wobble/hallucinations"
            >
              <input type="checkbox" checked={staticBgLock} onChange={(e) => setStaticBgLock(e.target.checked)} className="accent-amber-400" />
              Lock Static Background Plate
              {chunk.shot_archetype?.recommend_static_bg_lock && !staticBgLock && (
                <span className="px-1 py-0.2 rounded bg-amber-500/20 text-amber-300 border border-amber-500/35 text-[9px]">
                  Recommended
                </span>
              )}
            </label>
            <label
              className="flex items-center gap-2 text-[11px] text-fuchsia-200 cursor-pointer"
              title="Pure Text-to-Image keyframe + zero-Canny I2V video: ignores the source clip completely (ideal for clean G1 background VFX plates behind a G2 SAM3 overlay)"
            >
              <input type="checkbox" checked={ignoreSource} onChange={(e) => setIgnoreSource(e.target.checked)} className="accent-fuchsia-400" />
              Pure Generate (Ignore Source)
            </label>
            {stage1Mode === 'distilled' && (
              <div className="flex items-center gap-2">
                <label
                  className="flex items-center gap-1.5 text-[11px] text-cyan-200 cursor-pointer"
                  title="Core NAGuidance restores negative prompt steering on CFG=1.0 distilled sampling"
                >
                  <input type="checkbox" checked={useNag} onChange={(e) => setUseNag(e.target.checked)} className="accent-cyan-400" />
                  NAG Neg Guidance
                </label>
                {useNag && (
                  <input
                    type="number"
                    step={0.5}
                    min={1}
                    max={12}
                    value={nagScale}
                    onChange={(e) => setNagScale(Number(e.target.value))}
                    title="NAG Scale (default 5.0)"
                    className="w-14 px-1.5 py-0.5 rounded bg-[#0c0f18] border border-[#2a314a] text-[10px] font-mono text-cyan-200"
                  />
                )}
              </div>
            )}
          </div>
        </div>
      ) : currentModel === 'minimax_h3' ? (
        <div className="space-y-2 p-2.5 rounded-lg bg-[#161a2a] border border-teal-500/35">
          <div className="text-[10px] uppercase tracking-wider text-teal-300 font-semibold">
            MiniMax H3 ref2va ({h3PaddedLen}f padded → {chunk.original_frame_count}f · 17n+5)
          </div>
          <div className="grid grid-cols-2 gap-2">
            <div className="col-span-2">
              <label className="block text-[10px] text-slate-400">H3 LoRA / Conditioning Mode</label>
              <select
                value={h3Mode}
                onChange={(e) => setH3Mode(e.target.value as any)}
                className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]"
              >
                <option value="ffp">FFP v1.0 (First-Frame Propagate · Recommended)</option>
                <option value="motion_transfer">Motion Transfer v1.0 (Multi-Ref Guide)</option>
                <option value="style_transfer">Style Transfer v1.0 (Keyframe Look)</option>
                <option value="fun_control">FunControlNet Union 2.0 (Canny)</option>
              </select>
            </div>
            <div className="col-span-2">
              <label className="block text-[10px] text-slate-400">Turbo LoRA Stack</label>
              <select
                value={h3TurboLora}
                onChange={(e) => {
                  const val = e.target.value
                  setH3TurboLora(val)
                  const match = dynamicH3Loras.find((l) => l.id === val)
                  setH3Steps(match?.default_steps ?? (val === 'pika_flex' ? 6 : 8))
                }}
                className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]"
              >
                {dynamicH3Loras.filter((l) => l.role === 'turbo').length > 0 ? (
                  dynamicH3Loras
                    .filter((l) => l.role === 'turbo')
                    .map((l) => (
                      <option key={l.id} value={l.id}>
                        {l.label}
                      </option>
                    ))
                ) : (
                  <>
                    <option value="lightx2v_silver_8s">LightX2V-Silver 8-step (Euler · Quality Default)</option>
                    <option value="pika_flex">Pika Flex 6-step (LCM · Speed Mode)</option>
                  </>
                )}
              </select>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">Quality LoRA (Max 1)</label>
              <select
                value={h3QualityLora}
                onChange={(e) => {
                  const val = e.target.value
                  setH3QualityLora(val)
                  const match = dynamicH3Loras.find((l) => l.id === val)
                  if (match?.default_strength != null) setH3QualityLoraStrength(match.default_strength)
                  else if (val === 'motion_combat') setH3QualityLoraStrength(0.4)
                  else if (val === 'cinematic_v1') setH3QualityLoraStrength(0.45)
                }}
                className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]"
              >
                <option value="none">None (Clean Default)</option>
                {dynamicH3Loras.filter((l) => l.role === 'quality').length > 0 ? (
                  dynamicH3Loras
                    .filter((l) => l.role === 'quality')
                    .map((l) => (
                      <option key={l.id} value={l.id}>
                        {l.label}
                      </option>
                    ))
                ) : (
                  <>
                    <option value="motion_combat">DaSiWa Motion Combat r128 (Action)</option>
                    <option value="cinematic_v1">Cinematic V1 Official (Filmic)</option>
                  </>
                )}
              </select>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">Quality Strength</label>
              <input
                type="number"
                step={0.05}
                min={0.0}
                max={1.0}
                disabled={h3QualityLora === 'none'}
                value={h3QualityLoraStrength}
                onChange={(e) => setH3QualityLoraStrength(Number(e.target.value))}
                className="w-full mt-0.5 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] disabled:opacity-45"
              />
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">Steps ({h3TurboLora === 'pika_flex' ? 'Pika Flex' : 'LightX2V'})</label>
              <select
                value={h3Steps}
                onChange={(e) => setH3Steps(Number(e.target.value))}
                className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]"
              >
                <option value={8}>8 steps ({h3TurboLora === 'lightx2v_silver_8s' ? 'Default' : 'Extra Detail'})</option>
                <option value={6}>6 steps ({h3TurboLora === 'pika_flex' ? 'Fast · Default' : 'Fast'})</option>
              </select>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">Task LoRA Strength</label>
              <input
                type="number"
                step={0.05}
                min={0.4}
                max={1.25}
                value={h3LoraStrength}
                onChange={(e) => setH3LoraStrength(Number(e.target.value))}
                className="w-full mt-0.5 px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a]"
              />
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">Render Area (MP)</label>
              <select
                value={h3Megapixels}
                onChange={(e) => setH3Megapixels(Number(e.target.value))}
                className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]"
              >
                <option value={0.65}>0.65 MP (~896×672 · Fast)</option>
                <option value={0.85}>0.85 MP (~1056×768)</option>
                <option value={1.0}>1.00 MP (~1152×864 · HD)</option>
                <option value={1.25}>1.25 MP (~1280×960 · Max)</option>
              </select>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">Ref Image Size</label>
              <select
                value={h3RefImageSize}
                onChange={(e) => setH3RefImageSize(e.target.value as 'match' | 'max')}
                className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]"
              >
                <option value="match">Match (Fast)</option>
                <option value="max">Max 2048px (High Identity)</option>
              </select>
            </div>
            <div className="col-span-2">
              <label className="block text-[10px] text-slate-400">Seed</label>
              <div className="flex gap-1 mt-0.5">
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value))}
                  className="flex-1 min-w-0 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a] font-mono"
                />
                <button
                  type="button"
                  onClick={() => setSeed(Math.floor(Math.random() * 999999))}
                  className="px-1.5 rounded bg-[#1d2338] border border-[#2e3857] cursor-pointer"
                >
                  <Dices className="w-3 h-3" />
                </button>
              </div>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 pt-1">
            <label
              className="flex items-center gap-1.5 text-[11px] text-slate-300 cursor-pointer"
              title="Automatically pass up to 3 confirmed Character Turnaround Sheets as native H3 reference images alongside Frame 0"
            >
              <input
                type="checkbox"
                checked={h3UseCharSheets}
                onChange={(e) => setH3UseCharSheets(e.target.checked)}
                className="accent-teal-400"
              />
              Attach Character Sheets
            </label>
            <label
              className="flex items-center gap-1.5 text-[11px] text-teal-200 cursor-pointer"
              title="Run Alissonerdx LMS v1.0 Repair Alternative as a fast 6-step second pass to strip fast-motion comb streaks while preserving colors"
            >
              <input
                type="checkbox"
                checked={h3LmsRepair}
                onChange={(e) => setH3LmsRepair(e.target.checked)}
                className="accent-teal-400"
              />
              Pass 2: LMS v1.0 Repair
            </label>
            <label
              className="flex items-center gap-1.5 text-[11px] text-teal-200 cursor-pointer"
              title="Automatically slice shots >124f into overlapping <=124f MiniMax H3 windows bridged via a 22-frame MiniMaxH3AddGuide clip + raised-cosine blend (eliminates long-shot proportion drift without splitting the chunk)"
            >
              <input
                type="checkbox"
                checked={h3AutoTile}
                onChange={(e) => setH3AutoTile(e.target.checked)}
                className="accent-teal-400"
              />
              Auto-Tile &gt;124f (22f Bridge)
            </label>
          </div>
        </div>
      ) : (
        <div className="space-y-2 p-2.5 rounded-lg bg-[#161a2a] border border-[#252c45]">
          <div className="text-[10px] uppercase tracking-wider text-emerald-300 font-semibold">
            Wan 2.2 VACE ({chunk.wan_length}f padded → {chunk.original_frame_count}f)
          </div>
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="block text-[10px] text-slate-400">Steps / High End</label>
              <div className="flex gap-1 mt-0.5">
                <input type="number" value={wanSteps} onChange={(e) => setWanSteps(Number(e.target.value))} className="w-1/2 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
                <input type="number" value={highEnd} onChange={(e) => setHighEnd(Number(e.target.value))} className="w-1/2 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
              </div>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">CFG / VACE / Shift</label>
              <div className="flex gap-1 mt-0.5">
                <input type="number" step={0.5} value={wanCfg} onChange={(e) => setWanCfg(Number(e.target.value))} title="CFG" className="w-1/3 px-1 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
                <input type="number" step={0.05} value={vaceStrength} onChange={(e) => setVaceStrength(Number(e.target.value))} title="VACE Strength" className="w-1/3 px-1 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
                <input type="number" step={0.5} min={4} max={12} value={wanShift} onChange={(e) => setWanShift(Number(e.target.value))} title="ModelSamplingSD3 Shift (5-8 recommended)" className="w-1/3 px-1 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
              </div>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">Canny Low / High</label>
              <div className="flex gap-1 mt-0.5">
                <input type="number" step={0.02} value={cannyLow} onChange={(e) => setCannyLow(Number(e.target.value))} className="w-1/2 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
                <input type="number" step={0.02} value={cannyHigh} onChange={(e) => setCannyHigh(Number(e.target.value))} className="w-1/2 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]" />
              </div>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">Seed</label>
              <div className="flex gap-1 mt-0.5">
                <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} className="flex-1 min-w-0 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a] font-mono" />
                <button type="button" onClick={() => setSeed(Math.floor(Math.random() * 999999))} className="px-1.5 rounded bg-[#1d2338] border border-[#2e3857] cursor-pointer">
                  <Dices className="w-3 h-3" />
                </button>
              </div>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">Structure Control</label>
              <select
                value={controlModeOverride}
                onChange={(e) => setControlModeOverride(e.target.value)}
                className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]"
              >
                <option value="">Default ({project.control_mode || 'canny'})</option>
                <option value="canny">Canny Edges</option>
                <option value="depth">Depth Anything V2</option>
                <option value="canny_depth">Depth + Canny Hybrid</option>
                <option value="vda_depth">Video Depth Anything (GPU)</option>
                <option value="vda_canny_depth">VDA Depth + Canny Hybrid (GPU)</option>
              </select>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400">Context Windows</label>
              <select
                value={contextWindows}
                onChange={(e) => setContextWindows(e.target.value as ContextWindowsMode)}
                title="Sliding context windows for long clips (>81f) using core WanContextWindowsManual"
                className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0c0f18] border border-[#2a314a]"
              >
                <option value="auto">Auto (&gt;81f)</option>
                <option value="on">Always On</option>
                <option value="off">Off</option>
              </select>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 pt-1">
            <label className="flex items-center gap-1.5 text-[11px] text-slate-300 cursor-pointer" title="Pins latent 0 to the target keyframe via 2-frame mask=0.0 to prevent opening exposure flash">
              <input type="checkbox" checked={pinFrame0} onChange={(e) => setPinFrame0(e.target.checked)} className="accent-emerald-500" />
              Pin Frame 0
            </label>
            <label className="flex items-center gap-1.5 text-[11px] text-slate-300 cursor-pointer" title="Core NormalizeVideoLatentStart aligns opening frames to eliminate Wan 2.2 3D-VAE opening brightness pop">
              <input type="checkbox" checked={normalizeLatentStart} onChange={(e) => setNormalizeLatentStart(e.target.checked)} className="accent-cyan-400" />
              Norm Latent Start
            </label>
            <label className="flex items-center gap-1.5 text-[11px] text-slate-300 cursor-pointer" title="Smoothly clamps transient 3D-VAE opening exposure spikes without softening edges">
              <input type="checkbox" checked={stabilizeExposure} onChange={(e) => setStabilizeExposure(e.target.checked)} className="accent-emerald-500" />
              Exposure Lock
            </label>
          </div>
          {flfAssets.length > 0 && (
            <div>
              <label className="block text-[10px] text-slate-400 mb-0.5">Optional FLF2V End Frame</label>
              <select value={flfAssetId} onChange={(e) => setFlfAssetId(e.target.value)} className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px]">
                <option value="">None (Canny V2V mode)</option>
                {flfAssets.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.name}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>
      ))}

      {/* Unified Render Clip (Auto) Controls */}
      {(() => {
        // handleRender sends an explicit model. Only Force Flow-VFX selects CPU warping.
        const modelLabel = {
          ltx23: 'LTX-2.3', minimax_h3: 'MiniMax H3', wan22_vace: 'Wan 2.2 VACE',
          cloud_gemini_omni: 'Gemini Omni 1.2 Flash',
        }[currentModel] ?? currentModel
        return (
          <div className="space-y-1.5">
            {flfAssets.length > 0 && !showAdv && (
              <div>
                <label className="block text-[10px] text-slate-400 mb-0.5">End-Frame Anchor (Optional)</label>
                <select
                  value={flfAssetId}
                  onChange={(e) => setFlfAssetId(e.target.value)}
                  className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-200"
                >
                  <option value="">None (Standard V2V)</option>
                  {flfAssets.map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.name}
                    </option>
                  ))}
                </select>
              </div>
            )}
            <div className="flex items-center justify-between gap-2 px-2 py-1 rounded bg-[#0d111e] border border-[#232b45] text-[10px]">
              <span className="text-slate-300 truncate">
                {renderMode === 'auto' ? (
                  <span className="text-cyan-300 font-semibold">Auto → {modelLabel}</span>
                ) : renderMode === 'local_flow_vfx' ? (
                  <span className="text-emerald-300 font-semibold">Forced → Local Flow-VFX</span>
                ) : (
                  <span className="text-violet-300 font-semibold">Forced → {modelLabel}</span>
                )}
              </span>
              <select
                value={renderMode}
                onChange={(e) => setRenderMode(e.target.value as 'auto' | 'diffusion' | 'local_flow_vfx')}
                title="Render Engine Mode"
                className="bg-[#14192a] border border-[#2a3350] rounded px-1.5 py-0.5 text-[10px] text-slate-200 shrink-0"
              >
                <option value="auto">Auto (Recommended)</option>
                <option value="diffusion">Force Diffusion</option>
                <option value="local_flow_vfx">Force Flow-VFX</option>
              </select>
            </div>
            <div className="flex gap-2">
              {activeJob ? (
                <button
                  onClick={() => api.stopJob(activeJob.id)}
                  className="flex-1 py-2 rounded-md bg-rose-600 hover:bg-rose-500 text-white font-medium flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  <Square className="w-3.5 h-3.5 fill-current" />
                  Stop Render
                </button>
              ) : (
                <button
                  onClick={handleRender}
                  disabled={submittingRender}
                  className="flex-1 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 disabled:opacity-60 text-white font-medium flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  {submittingRender ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Film className="w-3.5 h-3.5" />}
                  {submittingRender ? 'Queuing...' : 'Render Clip'}
                </button>
              )}
              <button
                onClick={handleSave}
                title="Save settings without rendering"
                className="px-3 py-2 rounded-md bg-[#1a2033] hover:bg-[#232b45] text-slate-200 border border-[#2d3654] cursor-pointer"
              >
                <Save className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        )
      })()}

      {/* Power-User VFX Compositor, External Upload & Exact Verification (tucked into Advanced Drawer) */}
      {showAdv && (
        <CinematicRestyleVfxCard
          project={project}
          chunk={chunk}
          onChunkUpdated={onChunkUpdated}
          onToast={onToast}
        />
      )}

      {/* Video Take History */}
      <div className="pt-3 border-t border-[#23283d] space-y-2">
        <div className="text-[11px] font-semibold text-slate-300">
          Rendered Takes ({chunk.video_takes.length})
        </div>
        {chunk.video_takes.length === 0 ? (
          <div className="text-[11px] text-slate-500">No rendered takes yet.</div>
        ) : (
          <div className="space-y-1.5">
            {chunk.video_takes.map((t) => (
              <div
                key={t.id}
                className={`flex items-center justify-between gap-2 p-2 rounded-md border ${
                  t.is_active
                    ? 'bg-emerald-500/15 border-emerald-500/45'
                    : 'bg-[#151928] border-[#242b42]'
                }`}
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <span className="font-mono font-medium text-white">v{t.version}</span>
                    <span className="text-[10px] px-1.5 py-0.2 rounded bg-black/50 text-emerald-300">
                      {t.model_id === 'wan22_vace'
                        ? 'Wan 2.2'
                        : t.model_id === 'local_vfx'
                          ? 'Local VFX'
                          : t.model_id === 'astra_vfx'
                            ? 'Frontier VFX'
                            : t.model_id === 'external_vfx'
                              ? 'External VFX'
                              : 'LTX-2.3'}
                    </span>
                    {t.params?.vfx_verify && (
                      <span
                        title={t.params.vfx_verify.summary}
                        className={`text-[9px] px-1 py-0.2 rounded border ${
                          t.params.vfx_verify.ok
                            ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35'
                            : 'bg-amber-500/15 text-amber-200 border-amber-500/35'
                        }`}
                      >
                        {t.params.vfx_verify.ok ? '✓ PTS' : '⚠ Check'}
                      </span>
                    )}
                  </div>
                  <div className="text-[10px] text-slate-400">
                    {t.is_active ? 'Active take for Merge' : 'Inactive take'}
                  </div>
                </div>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() =>
                      setVideoLightbox({
                        mode: 'single',
                        title: `Chunk #${String(chunk.chunk_index).padStart(4, '0')} · Clip v${t.version} (${t.model_id})`,
                        subtitle: `${formatTimecode(chunk.start_sec)} – ${formatTimecode(chunk.end_sec)} · ${t.is_active ? 'Active' : 'Inactive'} Take`,
                        src: mediaUrl.videoTake(t.id),
                      })
                    }
                    className="p-1 rounded text-emerald-300/85 hover:text-emerald-200 hover:bg-emerald-500/15 cursor-pointer"
                    title={`Preview Clip v${t.version}`}
                  >
                    <Play className="w-3.5 h-3.5 fill-current" />
                  </button>
                  <button
                    onClick={async () => onChunkUpdated(await api.patchVideoTake(t.id, { is_favorite: !t.is_favorite }))}
                    className={`p-1 rounded cursor-pointer ${t.is_favorite ? 'text-amber-300' : 'text-slate-500 hover:text-amber-300'}`}
                  >
                    <Star className={`w-3.5 h-3.5 ${t.is_favorite ? 'fill-current' : ''}`} />
                  </button>
                  {!t.is_active && (
                    <button
                      onClick={async () => onChunkUpdated(await api.patchVideoTake(t.id, { is_active: true }))}
                      className="p-1 rounded text-slate-400 hover:text-emerald-300 cursor-pointer"
                      title="Use this take in Merge"
                    >
                      <Check className="w-3.5 h-3.5" />
                    </button>
                  )}
                  <button
                    onClick={async () => onChunkUpdated(await api.deleteVideoTake(t.id))}
                    className="p-1 rounded text-slate-500 hover:text-rose-300 cursor-pointer"
                    title="Delete take"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}

function AssetInspector({
  project,
  asset,
  chunks,
  selectedChunkIds,
  onRefresh,
  onDeleted,
  onToast,
}: {
  project: Project
  asset: Asset
  chunks: Chunk[]
  selectedChunkIds: string[]
  onRefresh: () => Promise<void>
  onDeleted: () => void
  onToast: (kind: 'info' | 'success' | 'error', msg: string) => void
}) {
  const [name, setName] = useState(asset.name)
  const [description, setDescription] = useState(asset.description)
  const [isSheet, setIsSheet] = useState(asset.is_sheet)
  const [busy, setBusy] = useState(false)

  const usedIn = chunks.filter((c) => c.character_sheet_ids.includes(asset.id))

  const handleSave = async () => {
    setBusy(true)
    try {
      await api.updateAsset(asset.id, { name, description, is_sheet: isSheet })
      await onRefresh()
      onToast('success', `Updated "${name}"`)
    } catch (err: any) {
      onToast('error', err.message)
    } finally {
      setBusy(false)
    }
  }

  const handleAssignSelected = async () => {
    if (selectedChunkIds.length === 0) return
    setBusy(true)
    try {
      for (const cid of selectedChunkIds) {
        const c = chunks.find((x) => x.id === cid)
        if (!c) continue
        const next = Array.from(new Set([...c.character_sheet_ids, asset.id])).slice(0, 2)
        await api.updateChunk(cid, { character_sheet_ids: next })
      }
      await onRefresh()
      onToast('success', `Attached "${asset.name}" to ${selectedChunkIds.length} selected column(s)`)
    } catch (err: any) {
      onToast('error', err.message)
    } finally {
      setBusy(false)
    }
  }

  const handleDelete = async () => {
    if (!window.confirm(`Delete asset "${asset.name}"?`)) return
    try {
      await api.deleteAsset(asset.id)
      await onRefresh()
      onDeleted()
      onToast('info', `Deleted "${asset.name}"`)
    } catch (err: any) {
      onToast('error', err.message)
    }
  }

  return (
    <div className="space-y-4 text-xs">
      <div className="rounded-lg overflow-hidden bg-black border border-[#262d47]">
        <img src={mediaUrl.asset(asset.id)} alt={asset.name} className="w-full max-h-52 object-contain" />
      </div>

      <div className="space-y-2.5">
        <div>
          <label className="block text-[10px] text-slate-400 mb-0.5">Name</label>
          <input value={name} onChange={(e) => setName(e.target.value)} className="w-full px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-white" />
        </div>
        <div>
          <label className="block text-[10px] text-slate-400 mb-0.5">Prompt Description</label>
          <textarea rows={3} value={description} onChange={(e) => setDescription(e.target.value)} className="w-full p-2 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-slate-200 resize-y" />
        </div>
        {asset.kind === 'character_sheet' && (
          <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
            <input type="checkbox" checked={isSheet} onChange={(e) => setIsSheet(e.target.checked)} className="accent-violet-500" />
            Multi-angle turnaround sheet
          </label>
        )}
      </div>

      <div className="flex gap-2">
        <button onClick={handleSave} disabled={busy} className="flex-1 py-1.5 rounded-md bg-violet-600 hover:bg-violet-500 text-white font-medium flex items-center justify-center gap-1 cursor-pointer">
          <Save className="w-3.5 h-3.5" />
          Save Asset
        </button>
        <button onClick={handleDelete} className="px-3 py-1.5 rounded-md bg-rose-950/50 hover:bg-rose-500/30 text-rose-300 border border-rose-500/35 cursor-pointer">
          <Trash2 className="w-3.5 h-3.5" />
        </button>
      </div>

      {(asset.kind === 'character_sheet' || asset.kind === 'style_ref') && selectedChunkIds.length > 0 && (
        <button
          onClick={handleAssignSelected}
          disabled={busy}
          className="w-full py-1.5 rounded-md bg-[#182035] hover:bg-[#212c47] text-violet-200 border border-violet-500/35 flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Plus className="w-3.5 h-3.5" />
          Attach to {selectedChunkIds.length} Selected Column(s)
        </button>
      )}

      <div className="pt-2 border-t border-[#23283d]">
        <div className="text-[11px] text-slate-400 mb-1">
          Referenced in {usedIn.length} chunk(s)
        </div>
        <div className="flex flex-wrap gap-1">
          {usedIn.map((c) => (
            <span key={c.id} className="px-1.5 py-0.5 rounded bg-[#181e30] border border-[#2a324e] font-mono text-[10px] text-violet-300">
              #{String(c.chunk_index).padStart(4, '0')}
            </span>
          ))}
        </div>
      </div>
    </div>
  )
}

function AstraOutputQaPanel({
  projectId,
  chunk,
  onApplied,
  onToast,
}: {
  projectId: string
  chunk: Chunk
  onApplied: (updated: Chunk, changes: string[]) => void
  onToast: (kind: 'info' | 'success' | 'error', msg: string) => void
}) {
  const health = useVideepoStore((s) => s.health)
  const jobs = useVideepoStore((s) => s.jobs)
  const astraReports = useVideepoStore((s) => s.astraReports)
  const bumpKeyframeCache = useVideepoStore((s) => s.bumpKeyframeCache)

  const [applying, setApplying] = useState(false)
  const [providerBadge, setProviderBadge] = useState<string>('Global Frontier')
  const [chunkMarker, setChunkMarker] = useState<any | null>(null)
  const [applyingDriftFix, setApplyingDriftFix] = useState(false)

  useEffect(() => {
    api
      .getStudioSettings()
      .then((res: any) => {
        const vd = String(res?.config?.routing?.vision_director || res?.routing?.vision_director || 'auto_prefer_sub')
        const labels: Record<string, string> = {
          google: 'Gemini Pro',
          openai_codex: 'Codex Sub',
          openai_api: 'OpenAI API',
          auto_prefer_sub: 'Auto Frontier',
          disabled: 'Local Only',
        }
        setProviderBadge(labels[vd] || vd)
      })
      .catch(() => {})
  }, [])

  useEffect(() => {
    api
      .listDriftMarkers(projectId, 'open')
      .then((res) => {
        const hit = (res.markers || []).find((m) => m.chunk_id === chunk.id) || null
        setChunkMarker(hit)
      })
      .catch(() => setChunkMarker(null))
  }, [projectId, chunk.id, jobs.length])

  const frontierQaAvailable = Boolean(health?.astra?.available) || providerBadge !== 'Local Only'
  const activeQaJob = jobs.find(
    (j) =>
      j.job_type === 'astra' &&
      j.chunk_id === chunk.id &&
      (j.status === 'running' || j.status === 'queued') &&
      (j.stage_label || '').includes('QA'),
  )
  const latestQa = astraReports.find((r) => r.chunk_id === chunk.id && r.report_type === 'output_qa')
  const qa = latestQa?.payload as any

  const handleDiagnose = async () => {
    try {
      await api.astraDiagnoseOutput(projectId, { chunk_id: chunk.id, reasoning_effort: 'medium' })
      onToast('info', `Queued Output QA (${providerBadge}) for Chunk #${String(chunk.chunk_index).padStart(4, '0')}`)
    } catch (err: any) {
      onToast('error', err.message)
    }
  }

  const handleApplyDriftFix = async () => {
    if (!chunkMarker) return
    setApplyingDriftFix(true)
    try {
      const res = await api.applyDriftMarkerFix(chunkMarker.id)
      onToast('success', `Applied Drift Fix (${res.action}) for Chunk #${String(chunk.chunk_index).padStart(4, '0')}`)
    } catch (err: any) {
      onToast('error', err.message)
    } finally {
      setApplyingDriftFix(false)
    }
  }

  const handleAcceptDrift = async () => {
    if (!chunkMarker) return
    try {
      await api.updateDriftMarker(chunkMarker.id, 'accepted')
      setChunkMarker(null)
      onToast('info', 'Accepted drift marker')
    } catch (err: any) {
      onToast('error', err.message)
    }
  }

  const handleApplyFix = async (autoRender: boolean) => {
    if (!latestQa) return
    setApplying(true)
    try {
      const res = await api.astraApplyFix(projectId, {
        report_id: latestQa.id,
        auto_render: autoRender,
      })
      bumpKeyframeCache(chunk.id)
      onApplied(
        res.chunk,
        autoRender ? [...res.applied_changes, `queued ${res.jobs.length} render job(s)`] : res.applied_changes,
      )
    } catch (err: any) {
      onToast('error', err.message)
    } finally {
      setApplying(false)
    }
  }

  const verdictCls =
    qa?.overall_verdict === 'pass'
      ? 'bg-emerald-500/20 text-emerald-200 border-emerald-500/40'
      : qa?.overall_verdict === 'minor_issues'
        ? 'bg-amber-500/20 text-amber-200 border-amber-500/40'
        : 'bg-rose-500/20 text-rose-200 border-rose-500/40'

  return (
    <div className="p-2.5 rounded-lg bg-[#1a1329] border border-fuchsia-500/35 space-y-2">
      <div className="flex items-center justify-between gap-1">
        <span className="text-[10px] uppercase tracking-wider text-fuchsia-300 font-semibold flex items-center gap-1">
          <Sparkles className="w-3.5 h-3.5" />
          Output QA &amp; Drift Triage
        </span>
        <span
          title="Follows your global Frontier Vision Director setting in Studio Settings"
          className="text-[9px] px-1.5 py-0.2 rounded bg-fuchsia-500/15 text-fuchsia-200 border border-fuchsia-500/30"
        >
          {providerBadge}
        </span>
      </div>

      {chunkMarker && (
        <div className="p-2 rounded bg-amber-950/35 border border-amber-500/35 space-y-1.5 text-[10px]">
          <div className="flex items-center justify-between gap-1">
            <span className="font-semibold uppercase text-amber-200">
              {String(chunkMarker.failure_pattern || 'drift').replace(/_/g, ' ')}
            </span>
            <span className="font-mono text-[9px] text-amber-300">
              drift {Number(chunkMarker.drift_score || 0).toFixed(2)} · edge {Number(chunkMarker.edge_score || 0).toFixed(2)}
            </span>
          </div>
          <p className="text-slate-200 leading-snug">{chunkMarker.diagnosis}</p>
          <div className="flex gap-1.5">
            <button
              type="button"
              disabled={applyingDriftFix}
              onClick={handleApplyDriftFix}
              className="flex-1 py-1 rounded bg-violet-600 hover:bg-violet-500 text-white text-[10px] font-medium cursor-pointer disabled:opacity-50"
            >
              {chunkMarker.recommended_fix?.label || 'Apply Auto-Fix'}
            </button>
            <button
              type="button"
              onClick={handleAcceptDrift}
              className="px-2 py-1 rounded bg-[#232940] hover:bg-[#2d3554] text-slate-200 text-[10px] cursor-pointer"
            >
              Accept
            </button>
          </div>
        </div>
      )}

      {activeQaJob ? (
        <button
          type="button"
          onClick={() => api.stopJob(activeQaJob.id)}
          className="w-full py-1.5 rounded-md bg-rose-600/85 hover:bg-rose-500 text-white text-[11px] font-medium flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Square className="w-3 h-3 fill-current" />
          Stop Output QA ({activeQaJob.stage_label})
        </button>
      ) : (
        <button
          type="button"
          disabled={!frontierQaAvailable}
          onClick={handleDiagnose}
          title="Compares Source vs Rendered frames side-by-side using your globally configured Frontier Vision Director to pinpoint hallucinations, Canny artifacts, or drift"
          className="w-full py-1.5 rounded-md bg-fuchsia-600/80 hover:bg-fuchsia-500 disabled:opacity-40 text-white text-[11px] font-semibold flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Sparkles className="w-3.5 h-3.5" />
          {qa ? 'Re-Diagnose Output' : 'Diagnose Output'}
        </button>
      )}

      {qa && (
        <div className="p-2 rounded bg-[#0f0c1a] border border-fuchsia-500/25 space-y-2 text-[10px]">
          <div className="flex items-center justify-between gap-2">
            <span className={`px-1.5 py-0.5 rounded border font-semibold uppercase text-[9px] ${verdictCls}`}>
              {String(qa.overall_verdict || 'reviewed').replace('_', ' ')}
            </span>
            <span className="font-mono text-fuchsia-200">Score: {qa.quality_score ?? '?'}/10</span>
          </div>
          {qa.summary && <p className="text-slate-200 leading-snug">{qa.summary}</p>}
          {Array.isArray(qa.defects) && qa.defects.length > 0 && (
            <div className="space-y-1">
              {qa.defects.map((d: any, idx: number) => (
                <div
                  key={idx}
                  className="p-1.5 rounded bg-[#181229] border border-[#2f244c] text-slate-300 leading-snug"
                >
                  <span className="font-mono text-amber-300 mr-1">
                    {typeof d.timestamp_sec === 'number' ? `${d.timestamp_sec.toFixed(2)}s` : ''}
                  </span>
                  <span className="text-fuchsia-200 font-medium mr-1">
                    [{String(d.category || '').replace(/_/g, ' ')}]
                  </span>
                  {d.description}
                </div>
              ))}
            </div>
          )}
          {qa.recommended_fix && qa.recommended_fix.apply_stage !== 'none' && (
            <div className="pt-1.5 border-t border-fuchsia-500/20 space-y-1.5">
              <div className="text-emerald-200/95 leading-snug">
                <strong>Suggested Fix:</strong> {qa.recommended_fix.fix_summary}
              </div>
              <div className="flex gap-1.5">
                <button
                  type="button"
                  disabled={applying}
                  onClick={() => handleApplyFix(true)}
                  className="flex-1 py-1.5 px-2 rounded bg-gradient-to-r from-violet-600 to-emerald-600 hover:from-violet-500 hover:to-emerald-500 disabled:opacity-50 text-white font-semibold flex items-center justify-center gap-1 cursor-pointer"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  {applying ? 'Applying...' : 'Apply & Re-Render'}
                </button>
                <button
                  type="button"
                  disabled={applying}
                  onClick={() => handleApplyFix(false)}
                  title="Apply recommended prompt/parameter changes without queuing ComfyUI yet"
                  className="px-2.5 py-1.5 rounded bg-emerald-600/25 hover:bg-emerald-600/40 disabled:opacity-50 text-emerald-200 border border-emerald-500/40 font-medium flex items-center justify-center gap-1 cursor-pointer"
                >
                  <Check className="w-3 h-3" />
                  Apply Only
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
