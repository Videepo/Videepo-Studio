import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  Award,
  BookmarkCheck,
  Check,
  Flame,
  Gauge,
  Grid2x2,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Sliders,
  Sparkles,
  Square,
  Trash2,
  TrendingUp,
  Trophy,
  X,
} from 'lucide-react'
import { api, mediaUrl } from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'
import type { AnchorMode, DojoSession, DojoTrial, ImageModelId, VideoModelId } from '../../types/videepo'

export function DojoModal() {
  const open = useVideepoStore((s) => s.showDojoModal)
  const closeDojo = useVideepoStore((s) => s.closeDojoModal)
  const activeProjectId = useVideepoStore((s) => s.activeProjectId)
  const projects = useVideepoStore((s) => s.projects)
  const chunks = useVideepoStore((s) => s.chunks)
  const selectedChunkIds = useVideepoStore((s) => s.selectedChunkIds)
  const dojoInitialChunkIds = useVideepoStore((s) => s.dojoInitialChunkIds)
  const dojoInitialStage = useVideepoStore((s) => s.dojoInitialStage)
  const dojoSessions = useVideepoStore((s) => s.dojoSessions)
  const dojoTemplates = useVideepoStore((s) => s.dojoTemplates)
  const dojoLessons = useVideepoStore((s) => s.dojoLessons)
  const calibrationPresets = useVideepoStore((s) => s.calibrationPresets)
  const health = useVideepoStore((s) => s.health)
  const jobs = useVideepoStore((s) => s.jobs)
  const refreshDojo = useVideepoStore((s) => s.refreshDojo)
  const refreshActiveProjectData = useVideepoStore((s) => s.refreshActiveProjectData)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const project = projects.find((p) => p.id === activeProjectId) || null

  // Setup Form State
  const [leftTab, setLeftTab] = useState<'new' | 'sessions' | 'presets' | 'playbook'>('new')
  const [mode, setMode] = useState<'hill_climb' | 'matrix_sweep'>('hill_climb')
  const [stage, setStage] = useState<'keyframe' | 'video' | 'both'>('video')
  const [benchChunkIds, setBenchChunkIds] = useState<string[]>([])
  const [addChunkId, setAddChunkId] = useState<string>('')
  const [imgModel, setImgModel] = useState<ImageModelId>('flux2_dev')
  const [vidModel, setVidModel] = useState<VideoModelId>('ltx23')
  const [matrixTemplateId, setMatrixTemplateId] = useState<string>('ltx_canny_calibration')
  const [maxIterations, setMaxIterations] = useState<number>(3)
  const [targetScore, setTargetScore] = useState<number>(8.5)
  const [lockSeed, setLockSeed] = useState<boolean>(true)
  const [reuseBaseline, setReuseBaseline] = useState<boolean>(true)
  const [seedSource, setSeedSource] = useState<'defaults' | 'best_champion' | 'preset'>('defaults')
  const [seedPresetId, setSeedPresetId] = useState<string>('')
  const [anchorMode, setAnchorMode] = useState<AnchorMode>('start_only')
  const [anchorStrength, setAnchorStrength] = useState<number>(0.75)
  const [allowParams, setAllowParams] = useState<boolean>(true)
  const [allowPrompts, setAllowPrompts] = useState<boolean>(true)
  const [allowModels, setAllowModels] = useState<boolean>(false)
  const [autoPruneBroken, setAutoPruneBroken] = useState<boolean>(true)
  const [autoPruneThreshold, setAutoPruneThreshold] = useState<number>(3.5)
  const [astraSourcePreflight, setAstraSourcePreflight] = useState<boolean>(false)
  const [forceSourcePreflight, setForceSourcePreflight] = useState<boolean>(false)
  const [effort, setEffort] = useState<'low' | 'medium' | 'high'>('medium')
  const [sessionName, setSessionName] = useState('')
  const [launching, setLaunching] = useState(false)

  // Playbook Quick Add State
  const [newLessonOutcome, setNewLessonOutcome] = useState<'worked' | 'avoid'>('worked')
  const [newLessonModel, setNewLessonModel] = useState<string>('ltx23')
  const [newLessonText, setNewLessonText] = useState('')

  // Graduation Auto-Route Rule State
  const [gradAutoRoute, setGradAutoRoute] = useState(false)
  const [gradRouteScene, setGradRouteScene] = useState<string>('character_shot')
  const [gradRouteMotion, setGradRouteMotion] = useState<string>('*')

  // Arena Viewer State
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null)
  const [selectedTrialId, setSelectedTrialId] = useState<string | null>(null)
  const [compareChunkId, setCompareChunkId] = useState<string | null>(null)
  const [viewMode, setViewMode] = useState<'side_by_side' | 'astra_sheet'>('side_by_side')
  const [playingSync, setPlayingSync] = useState(false)

  // Graduation State
  const [gradPresetName, setGradPresetName] = useState('')
  const [gradGlobal, setGradGlobal] = useState(false)
  const [graduating, setGraduating] = useState(false)

  // Refine Trial with Director Critique State
  const [showRefinePanel, setShowRefinePanel] = useState(false)
  const [refineFeedback, setRefineFeedback] = useState('')
  const [refineAllowSeedVar, setRefineAllowSeedVar] = useState(true)
  const [refinePreflight, setRefinePreflight] = useState(true)
  const [refineAnchorMode, setRefineAnchorMode] = useState<AnchorMode>('start_only')
  const [refineMaxIters, setRefineMaxIters] = useState<number>(3)
  const [refining, setRefining] = useState(false)
  const [showBasePromptPreview, setShowBasePromptPreview] = useState(false)

  const srcVidRef = useRef<HTMLVideoElement | null>(null)
  const champVidRef = useRef<HTMLVideoElement | null>(null)
  const candVidRef = useRef<HTMLVideoElement | null>(null)

  // Sync defaults when modal opens
  useEffect(() => {
    if (!open || !project) return
    refreshDojo()
    setImgModel(project.default_image_model)
    setVidModel(project.default_video_model)
    setStage(dojoInitialStage || 'video')
    const initIds =
      dojoInitialChunkIds.length > 0
        ? dojoInitialChunkIds.slice(0, 3)
        : selectedChunkIds.length > 0
          ? selectedChunkIds.slice(0, 3)
          : chunks.slice(0, 1).map((c) => c.id)
    setBenchChunkIds(initIds)
    const firstUnpicked = chunks.find((c) => !initIds.includes(c.id))
    setAddChunkId(firstUnpicked?.id || chunks[0]?.id || '')
    if (!activeSessionId && dojoSessions.length > 0) {
      setActiveSessionId(dojoSessions[0].id)
    }
  }, [open, project?.id])

  // Keep matrix template aligned with chosen stage
  useEffect(() => {
    const matching = dojoTemplates.filter((t) => (stage === 'keyframe' ? t.stage === 'keyframe' : t.stage === 'video'))
    if (matching.length > 0 && !matching.some((t) => t.id === matrixTemplateId)) {
      setMatrixTemplateId(matching[0].id)
    }
  }, [stage, dojoTemplates, matrixTemplateId])

  const activeSession: DojoSession | null = useMemo(
    () => dojoSessions.find((s) => s.id === activeSessionId) || dojoSessions[0] || null,
    [dojoSessions, activeSessionId],
  )

  const activeJob = useMemo(
    () =>
      activeSession?.job_id
        ? jobs.find((j) => j.id === activeSession.job_id && (j.status === 'running' || j.status === 'queued')) || null
        : null,
    [jobs, activeSession],
  )

  // Keep selected trial & chunk synced to activeSession
  useEffect(() => {
    if (!activeSession) return
    const trials = activeSession.trials || []
    if (trials.length > 0 && !trials.some((t) => t.id === selectedTrialId)) {
      const pick =
        trials.find((t) => t.id === activeSession.champion_trial_id) ||
        trials[trials.length - 1]
      setSelectedTrialId(pick.id)
    } else if (trials.length === 0) {
      setSelectedTrialId(null)
    }
    if (activeSession.chunk_ids.length > 0 && !activeSession.chunk_ids.includes(compareChunkId || '')) {
      setCompareChunkId(activeSession.chunk_ids[0])
    }
  }, [activeSession?.id, activeSession?.trials?.length, activeSession?.champion_trial_id])

  if (!open || !project || !activeProjectId) return null

  const astraReady = Boolean(health?.astra?.available)
  const trials = activeSession?.trials || []
  const selectedTrial: DojoTrial | null = trials.find((t) => t.id === selectedTrialId) || trials[trials.length - 1] || null
  const championTrial: DojoTrial | null =
    trials.find((t) => t.id === activeSession?.champion_trial_id) ||
    trials.find((t) => t.decision === 'matrix_winner') ||
    null

  const stageTemplates = dojoTemplates.filter((t) => (stage === 'keyframe' ? t.stage === 'keyframe' : t.stage === 'video'))
  const selectedTemplate = stageTemplates.find((t) => t.id === matrixTemplateId) || stageTemplates[0]

  const addBenchChunk = (cid: string) => {
    if (!cid || benchChunkIds.includes(cid) || benchChunkIds.length >= 3) return
    setBenchChunkIds((prev) => [...prev, cid])
  }

  const removeBenchChunk = (cid: string) => {
    setBenchChunkIds((prev) => prev.filter((x) => x !== cid))
  }

  const handleLaunch = async () => {
    if (benchChunkIds.length === 0) {
      pushToast('error', 'Select 1 to 3 benchmark chunks first.')
      return
    }
    setLaunching(true)
    try {
      const effectiveStage = mode === 'matrix_sweep' && stage === 'both' ? 'video' : stage
      const res = await api.createDojoSession(activeProjectId, {
        name: sessionName.trim() || undefined,
        stage: effectiveStage,
        mode,
        chunk_ids: benchChunkIds,
        image_model_id: imgModel,
        video_model_id: vidModel,
        max_iterations: maxIterations,
        target_score: targetScore,
        lock_seed: lockSeed,
        reuse_existing_baseline: reuseBaseline,
        seed_source: seedSource,
        seed_preset_id: seedSource === 'preset' ? seedPresetId || undefined : undefined,
        anchor_mode: anchorMode,
        anchor_strength: anchorStrength,
        allow_param_tuning: allowParams,
        allow_prompt_tuning: allowPrompts,
        allow_model_switching: allowModels,
        reasoning_effort: effort,
        matrix_template_id: mode === 'matrix_sweep' ? selectedTemplate?.id : undefined,
        auto_prune_broken: autoPruneBroken,
        auto_prune_threshold: autoPruneThreshold,
        astra_source_preflight: astraSourcePreflight,
        force_source_preflight: forceSourcePreflight,
      })
      await refreshDojo()
      setActiveSessionId(res.session.id)
      setLeftTab('sessions')
      setSessionName('')
      pushToast('info', `Launched Calibration Dojo: ${res.session.name}`)
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setLaunching(false)
    }
  }

  const handleStopSession = async (sid: string) => {
    try {
      await api.stopDojoSession(sid)
      await refreshDojo()
      pushToast('info', 'Stopped Dojo session.')
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const handleDeleteSession = async (sid: string) => {
    try {
      await api.deleteDojoSession(sid)
      if (activeSessionId === sid) setActiveSessionId(null)
      await refreshDojo()
      pushToast('info', 'Deleted Dojo session & sandboxed renders.')
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const handleRefineFromTrial = async () => {
    if (!activeSession || !selectedTrial || !activeProjectId) return
    const fb = refineFeedback.trim()
    if (!fb) {
      pushToast('error', 'Describe what failed or needs fixing so Astra can target it.')
      return
    }
    setRefining(true)
    try {
      const idxList = activeSession.chunk_ids
        .map((cid) => {
          const ch = chunks.find((c) => c.id === cid)
          return ch ? `#${String(ch.chunk_index).padStart(4, '0')}` : ''
        })
        .filter(Boolean)
        .join(', ')
      const shortLabel = (selectedTrial.variant_label || `Trial`).slice(0, 28)
      const res = await api.createDojoSession(activeProjectId, {
        name: `Refine ${shortLabel} (${idxList || activeSession.stage})`,
        stage: selectedTrial.stage,
        mode: 'hill_climb',
        chunk_ids: activeSession.chunk_ids,
        image_model_id: selectedTrial.stage === 'keyframe' ? (selectedTrial.model_id as ImageModelId) : imgModel,
        video_model_id: selectedTrial.stage === 'video' ? (selectedTrial.model_id as VideoModelId) : vidModel,
        max_iterations: refineMaxIters,
        target_score: targetScore,
        lock_seed: !refineAllowSeedVar,
        reuse_existing_baseline: false,
        seed_source: 'trial',
        seed_trial_id: selectedTrial.id,
        director_feedback: fb,
        anchor_mode: selectedTrial.stage === 'video' ? refineAnchorMode : 'start_only',
        anchor_strength: Number(selectedTrial.params?.anchor_strength ?? 0.75),
        allow_param_tuning: true,
        allow_prompt_tuning: true,
        allow_model_switching: false,
        reasoning_effort: effort,
        auto_prune_broken: autoPruneBroken,
        auto_prune_threshold: autoPruneThreshold,
        astra_source_preflight: refinePreflight,
        force_source_preflight: refinePreflight,
      })
      await refreshDojo()
      setActiveSessionId(res.session.id)
      setLeftTab('sessions')
      setShowRefinePanel(false)
      setRefineFeedback('')
      pushToast('success', `Branched Refine Hill-Climb from "${selectedTrial.variant_label}" (0s parent reuse)`)
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setRefining(false)
    }
  }

  const handleGraduate = async (opts: { promote?: boolean; defaults?: boolean; preset?: boolean }) => {
    if (!activeSession || !selectedTrial) return
    setGraduating(true)
    try {
      const res = await api.graduateDojoWinner(activeSession.id, {
        trial_id: selectedTrial.id,
        promote_to_chunks: Boolean(opts.promote),
        apply_to_project_defaults: Boolean(opts.defaults),
        save_as_preset: Boolean(opts.preset),
        preset_name: gradPresetName.trim() || undefined,
        global_preset: gradGlobal,
        auto_route_enabled: Boolean(opts.preset && gradAutoRoute),
        route_rules:
          opts.preset && gradAutoRoute
            ? {
                scene_types: [gradRouteScene],
                motion_intensities: [gradRouteMotion],
                priority: gradRouteMotion !== '*' ? 20 : 10,
              }
            : undefined,
      })
      await Promise.all([refreshDojo(), refreshActiveProjectData()])
      if (opts.preset) setGradPresetName('')
      pushToast('success', res.actions_taken.join(' · ') || 'Graduated Dojo trial!')
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setGraduating(false)
    }
  }

  const toggleSyncPlay = () => {
    const vids = [srcVidRef.current, champVidRef.current, candVidRef.current].filter(
      (v): v is HTMLVideoElement => Boolean(v),
    )
    if (vids.length === 0) return
    if (playingSync) {
      vids.forEach((v) => v.pause())
      setPlayingSync(false)
    } else {
      vids.forEach((v) => {
        v.currentTime = 0
        v.play().catch(() => {})
      })
      setPlayingSync(true)
    }
  }

  const activeChunkObj = chunks.find((c) => c.id === compareChunkId) || null
  const isAstraAnalysis = (m?: string | null) => {
    const s = (m || '').toLowerCase()
    return s.includes('gpt-') || s.includes('astra')
  }
  const nonAstraBenchCount = benchChunkIds.filter((cid) => {
    const c = chunks.find((x) => x.id === cid)
    return !isAstraAnalysis(c?.analysis?.model_used)
  }).length
  const activeChunkBasePromptInfo = (() => {
    if (!activeChunkObj || !selectedTrial) return null
    const isKf = selectedTrial.stage === 'keyframe'
    if (isKf) {
      if (activeChunkObj.style_prompt_override) {
        return { source: 'override' as const, label: 'Manual Override', text: activeChunkObj.style_prompt_override }
      }
      if (activeChunkObj.analysis?.use_grounded_prompt && activeChunkObj.analysis.recommended_prompt) {
        const astra = isAstraAnalysis(activeChunkObj.analysis.model_used)
        return {
          source: astra ? ('astra' as const) : ('local_vlm' as const),
          label: astra ? `Astra (${activeChunkObj.analysis.model_used})` : `Local VLM (${activeChunkObj.analysis.model_used || 'Qwen'})`,
          text: activeChunkObj.analysis.recommended_prompt,
        }
      }
      return { source: 'default' as const, label: 'Project Default', text: project.default_style_prompt }
    }
    if (activeChunkObj.video_prompt_override) {
      return { source: 'override' as const, label: 'Manual Override', text: activeChunkObj.video_prompt_override }
    }
    if (activeChunkObj.analysis?.use_grounded_video_prompt && activeChunkObj.analysis.recommended_video_prompt) {
      const astra = isAstraAnalysis(activeChunkObj.analysis.model_used)
      return {
        source: astra ? ('astra' as const) : ('local_vlm' as const),
        label: astra ? `Astra (${activeChunkObj.analysis.model_used})` : `Local VLM (${activeChunkObj.analysis.model_used || 'Qwen'})`,
        text: activeChunkObj.analysis.recommended_video_prompt,
      }
    }
    return { source: 'default' as const, label: 'Project Default', text: project.default_video_prompt }
  })()
  const showThreeUp = Boolean(
    selectedTrial && championTrial && selectedTrial.id !== championTrial.id && selectedTrial.stage === championTrial.stage,
  )

  return (
    <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-3">
      <div className="w-full max-w-[1380px] h-[92vh] rounded-2xl bg-[#0f1321] border border-[#2a3456] shadow-2xl flex flex-col overflow-hidden">
        {/* Header */}
        <div className="px-5 py-3 border-b border-[#232b45] bg-[#0b0e18] flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-amber-500/25 via-fuchsia-500/25 to-violet-500/25 border border-amber-400/40 flex items-center justify-center text-amber-300">
              <Flame className="w-4 h-4" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-semibold text-white">Calibration Dojo</h2>
                <span className="px-2 py-0.5 rounded-full bg-fuchsia-500/15 text-fuchsia-200 border border-fuchsia-400/35 text-[10px]">
                  Local Models + Frontier Judge
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                Sandboxed multi-chunk benchmarking, batched Matrix A/B Sweeps, and Frontier-guided Hill-Climbing with 1-click preset graduation.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {!astraReady && (
              <span className="px-2.5 py-1 rounded bg-rose-950/50 border border-rose-500/40 text-[11px] text-rose-200">
                Astra Offline — Codex CLI login required
              </span>
            )}
            <button
              onClick={() => refreshDojo()}
              title="Refresh Dojo sessions"
              className="p-1.5 rounded-lg bg-[#171d31] hover:bg-[#222a45] text-slate-300 border border-[#2c3657] cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={closeDojo}
              className="p-1.5 rounded-lg bg-[#171d31] hover:bg-[#222a45] text-slate-300 cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Main 2-Pane Body */}
        <div className="flex-1 min-h-0 flex overflow-hidden">
          {/* LEFT SIDEBAR: Setup / Sessions / Presets */}
          <aside className="w-[370px] shrink-0 border-r border-[#212842] bg-[#121626] flex flex-col overflow-hidden">
            <div className="p-2 border-b border-[#202740] grid grid-cols-4 gap-1">
              <button
                onClick={() => setLeftTab('new')}
                className={`py-1.5 rounded-md text-[10px] font-semibold cursor-pointer border ${
                  leftTab === 'new'
                    ? 'bg-amber-500/20 text-amber-100 border-amber-400/50'
                    : 'bg-[#171d30] text-slate-400 border-[#252e4c] hover:text-white'
                }`}
              >
                + New
              </button>
              <button
                onClick={() => setLeftTab('sessions')}
                className={`py-1.5 rounded-md text-[10px] font-semibold cursor-pointer border ${
                  leftTab === 'sessions'
                    ? 'bg-violet-500/20 text-violet-100 border-violet-400/50'
                    : 'bg-[#171d30] text-slate-400 border-[#252e4c] hover:text-white'
                }`}
              >
                Runs ({dojoSessions.length})
              </button>
              <button
                onClick={() => setLeftTab('presets')}
                className={`py-1.5 rounded-md text-[10px] font-semibold cursor-pointer border ${
                  leftTab === 'presets'
                    ? 'bg-emerald-500/20 text-emerald-100 border-emerald-400/50'
                    : 'bg-[#171d30] text-slate-400 border-[#252e4c] hover:text-white'
                }`}
              >
                Presets ({calibrationPresets.length})
              </button>
              <button
                onClick={() => setLeftTab('playbook')}
                className={`py-1.5 rounded-md text-[10px] font-semibold cursor-pointer border ${
                  leftTab === 'playbook'
                    ? 'bg-cyan-500/20 text-cyan-100 border-cyan-400/50'
                    : 'bg-[#171d30] text-slate-400 border-[#252e4c] hover:text-white'
                }`}
              >
                Book ({dojoLessons.length})
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-3.5 space-y-3.5 text-xs">
              {leftTab === 'new' && (
                <>
                  {/* Mode Selector */}
                  <div className="space-y-1.5">
                    <label className="block text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
                      Evaluation Mode
                    </label>
                    <div className="grid grid-cols-2 gap-1.5">
                      <button
                        type="button"
                        onClick={() => setMode('hill_climb')}
                        className={`p-2 rounded-lg border text-left cursor-pointer ${
                          mode === 'hill_climb'
                            ? 'bg-violet-600/25 border-violet-400/60 text-white'
                            : 'bg-[#0e121f] border-[#252e4a] text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        <div className="flex items-center gap-1.5 font-semibold text-[11px]">
                          <TrendingUp className="w-3.5 h-3.5 text-violet-300" />
                          Astra Hill-Climb
                        </div>
                        <div className="text-[9px] text-slate-400 mt-0.5 leading-snug">
                          Iterative coaching with strict Keep/Revert ratchet
                        </div>
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setMode('matrix_sweep')
                          if (stage === 'both') setStage('video')
                        }}
                        className={`p-2 rounded-lg border text-left cursor-pointer ${
                          mode === 'matrix_sweep'
                            ? 'bg-cyan-600/25 border-cyan-400/60 text-white'
                            : 'bg-[#0e121f] border-[#252e4a] text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        <div className="flex items-center gap-1.5 font-semibold text-[11px]">
                          <Grid2x2 className="w-3.5 h-3.5 text-cyan-300" />
                          Matrix A/B Sweep
                        </div>
                        <div className="text-[9px] text-slate-400 mt-0.5 leading-snug">
                          Compare 3 presets/models in 1 single Astra call
                        </div>
                      </button>
                    </div>
                  </div>

                  {/* Stage Selector */}
                  <div className="space-y-1.5">
                    <label className="block text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
                      Target Stage
                    </label>
                    <div className="grid grid-cols-3 gap-1">
                      {(['keyframe', 'video', 'both'] as const).map((st) => {
                        const disabled = mode === 'matrix_sweep' && st === 'both'
                        return (
                          <button
                            key={st}
                            type="button"
                            disabled={disabled}
                            onClick={() => setStage(st)}
                            className={`py-1.5 rounded-md text-[11px] font-medium border cursor-pointer disabled:opacity-35 ${
                              stage === st
                                ? 'bg-amber-500/25 border-amber-400/60 text-amber-100'
                                : 'bg-[#0e121f] border-[#252e4a] text-slate-400 hover:text-white'
                            }`}
                          >
                            {st === 'keyframe' ? 'Keyframe' : st === 'video' ? 'Clip' : 'KF → Clip'}
                          </button>
                        )
                      })}
                    </div>
                  </div>

                  {/* Multi-Chunk Benchmark Set (1-3 chunks) */}
                  <div className="p-2.5 rounded-lg bg-[#0d111e] border border-[#242e4d] space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-[10px] uppercase tracking-wider text-cyan-300 font-semibold">
                        Benchmark Chunks ({benchChunkIds.length}/3)
                      </span>
                      <span className="text-[9px] text-slate-400">Multi-chunk prevents overfitting</span>
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {benchChunkIds.map((cid) => {
                        const ch = chunks.find((c) => c.id === cid)
                        return (
                          <span
                            key={cid}
                            className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-cyan-500/15 text-cyan-200 border border-cyan-400/40 font-mono text-[10px]"
                          >
                            #{String(ch?.chunk_index ?? 0).padStart(4, '0')}
                            <button
                              type="button"
                              onClick={() => removeBenchChunk(cid)}
                              className="text-cyan-300/70 hover:text-white cursor-pointer"
                            >
                              <X className="w-2.5 h-2.5" />
                            </button>
                          </span>
                        )
                      })}
                      {benchChunkIds.length === 0 && (
                        <span className="text-[10px] text-slate-500">Pick 1–3 chunks below</span>
                      )}
                    </div>
                    {benchChunkIds.length < 3 && chunks.length > 0 && (
                      <div className="flex gap-1.5">
                        <select
                          value={addChunkId}
                          onChange={(e) => setAddChunkId(e.target.value)}
                          className="flex-1 min-w-0 px-2 py-1 rounded bg-[#14192b] border border-[#2a3354] text-[11px] text-white"
                        >
                          {chunks.map((c) => (
                            <option key={c.id} value={c.id}>
                              Chunk #{String(c.chunk_index).padStart(4, '0')} · S{c.scene_index} ({c.duration_sec.toFixed(1)}s)
                            </option>
                          ))}
                        </select>
                        <button
                          type="button"
                          onClick={() => addBenchChunk(addChunkId)}
                          className="px-2 py-1 rounded bg-cyan-600/30 hover:bg-cyan-600/50 text-cyan-100 border border-cyan-400/45 text-[11px] flex items-center gap-1 cursor-pointer shrink-0"
                        >
                          <Plus className="w-3 h-3" />
                          Add
                        </button>
                      </div>
                    )}
                    {benchChunkIds.some((cid) => chunks.find((c) => c.id === cid)?.direct_override_asset_id) && (
                      <div className="px-2 py-1 rounded bg-amber-950/45 border border-amber-500/45 text-[10px] text-amber-200 leading-snug">
                        Note: A selected chunk has a pinned legacy Direct Override keyframe — Astra now judges look against that target keyframe.
                      </div>
                    )}
                  </div>

                  {/* Mode-specific configuration */}
                  {mode === 'matrix_sweep' ? (
                    <div className="space-y-2 p-2.5 rounded-lg bg-[#0d111e] border border-[#242e4d]">
                      <label className="block text-[10px] uppercase tracking-wider text-cyan-300 font-semibold">
                        Matrix Calibration Template
                      </label>
                      <select
                        value={matrixTemplateId}
                        onChange={(e) => setMatrixTemplateId(e.target.value)}
                        className="w-full px-2 py-1.5 rounded bg-[#14192b] border border-[#2a3354] text-xs text-white"
                      >
                        {stageTemplates.map((t) => (
                          <option key={t.id} value={t.id}>
                            {t.name}
                          </option>
                        ))}
                      </select>
                      {selectedTemplate && (
                        <>
                          <p className="text-[10px] text-slate-400 leading-snug">{selectedTemplate.description}</p>
                          <div className="space-y-1">
                            {selectedTemplate.variants.map((v, i) => (
                              <div
                                key={i}
                                className="px-2 py-1 rounded bg-[#14192b] border border-[#232c4a] text-[10px] text-slate-200 flex items-center justify-between gap-2"
                              >
                                <span className="truncate font-medium">{v.label}</span>
                                <span className="font-mono text-[9px] text-violet-300 shrink-0">{v.model_id}</span>
                              </div>
                            ))}
                          </div>
                        </>
                      )}
                    </div>
                  ) : (
                    <div className="space-y-2.5 p-2.5 rounded-lg bg-[#0d111e] border border-[#242e4d]">
                      <div className="text-[10px] uppercase tracking-wider text-violet-300 font-semibold">
                        Baseline Model & Conservative Budget
                      </div>

                      {(stage === 'keyframe' || stage === 'both') && (
                        <div>
                          <label className="block text-[10px] text-slate-400 mb-0.5">Keyframe Model</label>
                          <select
                            value={imgModel}
                            onChange={(e) => setImgModel(e.target.value as ImageModelId)}
                            className="w-full px-2 py-1 rounded bg-[#14192b] border border-[#2a3354] text-xs text-white"
                          >
                            <option value="flux2_dev">FLUX.2 [dev]</option>
                            <option value="qwen_edit_2511">Qwen-Image-Edit-2511</option>
                          </select>
                        </div>
                      )}

                      {(stage === 'video' || stage === 'both') && (
                        <>
                          <div>
                            <label className="block text-[10px] text-slate-400 mb-0.5">Video Model</label>
                            <select
                              value={vidModel}
                              onChange={(e) => setVidModel(e.target.value as VideoModelId)}
                              className="w-full px-2 py-1 rounded bg-[#14192b] border border-[#2a3354] text-xs text-white"
                            >
                              <option value="ltx23">LTX-2.3 22B</option>
                              <option value="minimax_h3">MiniMax H3 ref2va (FFP + Multi-Ref)</option>
                              <option value="wan22_vace">Wan 2.2 Fun VACE 14B</option>
                            </select>
                          </div>
                          <div className="grid grid-cols-3 gap-1.5">
                            <div className="col-span-2">
                              <label className="block text-[10px] text-slate-400 mb-0.5">Anchor Keyframes</label>
                              <select
                                value={anchorMode}
                                onChange={(e) => setAnchorMode(e.target.value as AnchorMode)}
                                className="w-full px-2 py-1 rounded bg-[#14192b] border border-[#2a3354] text-[11px] text-white"
                              >
                                <option value="start_only">Start Only (Fast Default)</option>
                                <option value="start_end">Start + End (Chained)</option>
                                <option value="start_mid_end">Start + Mid + End (Long/Reveal)</option>
                              </select>
                            </div>
                            <div>
                              <label className="block text-[10px] text-slate-400 mb-0.5">Anchor Str</label>
                              <input
                                type="number"
                                step={0.05}
                                min={0.35}
                                max={0.95}
                                value={anchorStrength}
                                onChange={(e) => setAnchorStrength(Number(e.target.value))}
                                disabled={anchorMode === 'start_only'}
                                className="w-full px-2 py-1 rounded bg-[#14192b] border border-[#2a3354] font-mono text-[11px] text-white disabled:opacity-40"
                              />
                            </div>
                          </div>
                        </>
                      )}

                      <div>
                        <label className="block text-[10px] text-slate-400 mb-0.5">Seed Baseline From (Warm-Start)</label>
                        <select
                          value={seedSource}
                          onChange={(e) => setSeedSource(e.target.value as any)}
                          className="w-full px-2 py-1 rounded bg-[#14192b] border border-[#2a3354] text-[11px] text-white"
                        >
                          <option value="defaults">Chunk / Project Defaults</option>
                          <option value="best_champion">Best Past Champion (Compounding)</option>
                          {calibrationPresets.length > 0 && <option value="preset">Saved Calibration Preset...</option>}
                        </select>
                        {seedSource === 'preset' && calibrationPresets.length > 0 && (
                          <select
                            value={seedPresetId}
                            onChange={(e) => setSeedPresetId(e.target.value)}
                            className="w-full mt-1 px-2 py-1 rounded bg-[#0c0f18] border border-emerald-500/40 text-[11px] text-emerald-200"
                          >
                            <option value="">Choose preset...</option>
                            {calibrationPresets.map((p) => (
                              <option key={p.id} value={p.id}>
                                {p.name} ({p.model_id})
                              </option>
                            ))}
                          </select>
                        )}
                      </div>

                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <label className="block text-[10px] text-slate-400">Max Iterations (2–6)</label>
                          <input
                            type="number"
                            min={2}
                            max={6}
                            value={maxIterations}
                            onChange={(e) => setMaxIterations(Math.max(2, Math.min(6, Number(e.target.value))))}
                            className="w-full mt-0.5 px-2 py-1 rounded bg-[#14192b] border border-[#2a3354] font-mono text-white"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] text-slate-400">Early-Stop Score</label>
                          <input
                            type="number"
                            step={0.5}
                            min={6}
                            max={10}
                            value={targetScore}
                            onChange={(e) => setTargetScore(Number(e.target.value))}
                            className="w-full mt-0.5 px-2 py-1 rounded bg-[#14192b] border border-[#2a3354] font-mono text-white"
                          />
                        </div>
                      </div>

                      <div className="space-y-1 pt-1 border-t border-[#1e2640]">
                        <label
                          className="flex items-center gap-2 text-[11px] text-cyan-200 cursor-pointer"
                          title="Skips Iter 1 local GPU render when the chunk already has an active Swimlane 3 take from the selected model"
                        >
                          <input
                            type="checkbox"
                            checked={reuseBaseline}
                            onChange={(e) => setReuseBaseline(e.target.checked)}
                            className="accent-cyan-400"
                          />
                          Reuse active Swimlane 3 take as Iter 1 baseline (0s render)
                        </label>
                        <label className="flex items-center gap-2 text-[11px] text-slate-300 cursor-pointer">
                          <input type="checkbox" checked={allowParams} onChange={(e) => setAllowParams(e.target.checked)} className="accent-violet-500" />
                          Tune ComfyUI parameters (Canny, CFG, steps, IC-LoRA)
                        </label>
                        <label className="flex items-center gap-2 text-[11px] text-slate-300 cursor-pointer">
                          <input type="checkbox" checked={allowPrompts} onChange={(e) => setAllowPrompts(e.target.checked)} className="accent-violet-500" />
                          Allow surgical prompt / negative refinements
                        </label>
                        <label className="flex items-center gap-2 text-[11px] text-slate-300 cursor-pointer">
                          <input type="checkbox" checked={allowModels} onChange={(e) => setAllowModels(e.target.checked)} className="accent-amber-500" />
                          Allow Astra to test alternate model family
                        </label>
                        <div className="flex items-center justify-between gap-2 pt-0.5">
                          <label
                            className="flex items-center gap-2 text-[11px] text-emerald-200 cursor-pointer"
                            title="Pre-screens Iter ≥2 renders with DIS Optical Flow, SSIM, MUSIQ & Flash detector; skips Astra call if catastrophically broken"
                          >
                            <input
                              type="checkbox"
                              checked={autoPruneBroken}
                              onChange={(e) => setAutoPruneBroken(e.target.checked)}
                              className="accent-emerald-400"
                            />
                            Pre-prune broken renders locally (0 Astra)
                          </label>
                          {autoPruneBroken && (
                            <input
                              type="number"
                              step={0.5}
                              min={1.0}
                              max={7.5}
                              value={autoPruneThreshold}
                              onChange={(e) => setAutoPruneThreshold(Number(e.target.value))}
                              title="Minimum Local QA score (0-10) required before calling Astra"
                              className="w-12 px-1 py-0.5 rounded bg-[#14192b] border border-[#2a3354] text-[10px] font-mono text-emerald-200 text-right"
                            />
                          )}
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Shared scientific controls */}
                  <div className="grid grid-cols-2 gap-2 items-center">
                    <label className="flex items-center gap-1.5 text-[11px] text-slate-300 cursor-pointer">
                      <input type="checkbox" checked={lockSeed} onChange={(e) => setLockSeed(e.target.checked)} className="accent-cyan-500" />
                      Lock seed (causal A/B)
                    </label>
                    <select
                      value={effort}
                      onChange={(e) => setEffort(e.target.value as any)}
                      title="Astra reasoning effort"
                      className="px-2 py-1 rounded bg-[#14192b] border border-[#2a3354] text-[11px] text-slate-200"
                    >
                      <option value="low">Astra: Low effort</option>
                      <option value="medium">Astra: Medium</option>
                      <option value="high">Astra: High effort</option>
                    </select>
                  </div>

                  {/* Pre-Flight Astra Source Analysis */}
                  <div className="p-2 rounded-lg bg-[#0d111e] border border-fuchsia-500/30 space-y-1">
                    <label
                      className="flex items-start gap-2 text-[11px] text-fuchsia-100 cursor-pointer"
                      title="Before rendering Trial 1, GPT-6.3 Astra watches the original source clip and writes a clean grounded base prompt so local models don't inherit local VLM misreads"
                    >
                      <input
                        type="checkbox"
                        checked={astraSourcePreflight}
                        onChange={(e) => setAstraSourcePreflight(e.target.checked)}
                        className="mt-0.5 accent-fuchsia-400"
                      />
                      <span className="leading-snug">
                        <span className="font-semibold">Astra Pre-Flight Source Analysis</span>
                        <span className="block text-[10px] text-slate-400">
                          {nonAstraBenchCount > 0
                            ? `${nonAstraBenchCount} selected chunk${nonAstraBenchCount > 1 ? 's use' : ' uses'} local VLM prompt — replaces misread prompts before Trial 1 (+${nonAstraBenchCount} Astra call${nonAstraBenchCount > 1 ? 's' : ''})`
                            : 'Selected chunk(s) already Astra-analyzed (auto-skips unless forced)'}
                        </span>
                      </span>
                    </label>
                    {astraSourcePreflight && nonAstraBenchCount === 0 && (
                      <label className="flex items-center gap-1.5 pl-5 text-[10px] text-slate-300 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={forceSourcePreflight}
                          onChange={(e) => setForceSourcePreflight(e.target.checked)}
                          className="accent-fuchsia-400"
                        />
                        Force fresh Astra source re-analysis
                      </label>
                    )}
                  </div>

                  <input
                    value={sessionName}
                    onChange={(e) => setSessionName(e.target.value)}
                    placeholder="Optional session name..."
                    className="w-full px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                  />

                  <button
                    type="button"
                    disabled={launching || !astraReady || benchChunkIds.length === 0}
                    onClick={handleLaunch}
                    className="w-full py-2.5 rounded-lg bg-gradient-to-r from-amber-500 via-fuchsia-600 to-violet-600 hover:brightness-110 text-white font-semibold text-xs flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-45 shadow-lg shadow-fuchsia-950/50"
                  >
                    <Flame className="w-4 h-4" />
                    {launching
                      ? 'Launching Dojo...'
                      : mode === 'matrix_sweep'
                        ? `Launch Matrix Sweep (1 Astra call · ${benchChunkIds.length} chunk${benchChunkIds.length > 1 ? 's' : ''})`
                        : `Launch Hill-Climb (≤${maxIterations} Astra calls · ${benchChunkIds.length} chunk${benchChunkIds.length > 1 ? 's' : ''})`}
                  </button>
                </>
              )}

              {leftTab === 'sessions' && (
                <div className="space-y-2">
                  {dojoSessions.length === 0 ? (
                    <div className="py-10 text-center text-slate-500 text-xs">
                      No Dojo sessions yet. Launch a Matrix Sweep or Hill-Climb from "+ New Run".
                    </div>
                  ) : (
                    dojoSessions.map((sess) => {
                      const isSel = sess.id === activeSession?.id
                      const best = sess.trials.reduce((mx, t) => Math.max(mx, t.weighted_score || 0), 0)
                      return (
                        <div
                          key={sess.id}
                          onClick={() => setActiveSessionId(sess.id)}
                          className={`p-2.5 rounded-lg border cursor-pointer space-y-1.5 ${
                            isSel
                              ? 'bg-violet-950/40 border-violet-400/70'
                              : 'bg-[#0e1220] border-[#232c49] hover:border-slate-500'
                          }`}
                        >
                          <div className="flex items-start justify-between gap-2">
                            <div className="font-semibold text-white text-[11px] leading-snug">{sess.name}</div>
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation()
                                handleDeleteSession(sess.id)
                              }}
                              title="Delete Dojo session"
                              className="text-slate-500 hover:text-rose-400 cursor-pointer shrink-0"
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          </div>
                          <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
                            <span
                              className={`px-1.5 py-0.2 rounded font-medium ${
                                sess.status === 'running' || sess.status === 'queued'
                                  ? 'bg-amber-500/20 text-amber-200 border border-amber-400/40'
                                  : sess.status === 'completed'
                                    ? 'bg-emerald-500/20 text-emerald-200 border border-emerald-400/40'
                                    : 'bg-rose-500/20 text-rose-200 border border-rose-400/40'
                              }`}
                            >
                              {sess.status}
                            </span>
                            <span className="text-slate-400">{sess.trials.length} trial(s)</span>
                            {best > 0 && (
                              <span className="text-amber-300 font-mono font-semibold ml-auto">★ {best.toFixed(1)}/10</span>
                            )}
                          </div>
                        </div>
                      )
                    })
                  )}
                </div>
              )}

              {leftTab === 'presets' && (
                <div className="space-y-2">
                  {calibrationPresets.length === 0 ? (
                    <div className="py-10 text-center text-slate-500 text-xs">
                      No saved Calibration Presets yet. Graduate a winning Dojo trial to save reusable recipes here.
                    </div>
                  ) : (
                    calibrationPresets.map((pr) => (
                      <div key={pr.id} className="p-2.5 rounded-lg bg-[#0e1220] border border-[#252f4d] space-y-2">
                        <div className="flex items-start justify-between gap-2">
                          <div>
                            <div className="font-semibold text-emerald-200 text-[11px]">{pr.name}</div>
                            <div className="text-[10px] text-slate-400 font-mono">
                              {pr.stage} · {pr.model_id} {pr.anchor_mode !== 'start_only' ? `· ${pr.anchor_mode}` : ''} {pr.project_id === null ? '· Global' : ''}
                            </div>
                          </div>
                          <button
                            type="button"
                            onClick={async () => {
                              await api.deleteCalibrationPreset(pr.id)
                              await refreshDojo()
                              pushToast('info', `Deleted preset "${pr.name}"`)
                            }}
                            className="text-slate-500 hover:text-rose-400 cursor-pointer"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        </div>
                        {/* Auto-Route Rule Quick Toggle */}
                        {pr.stage === 'video' && (
                          <div className="p-1.5 rounded bg-[#12182b] border border-[#232e50] flex items-center justify-between gap-2 text-[10px]">
                            <label className="flex items-center gap-1.5 text-cyan-200 cursor-pointer">
                              <input
                                type="checkbox"
                                checked={Boolean(pr.auto_route_enabled)}
                                onChange={async (e) => {
                                  await api.updateCalibrationPreset(pr.id, {
                                    auto_route_enabled: e.target.checked,
                                    route_rules: pr.route_rules && Object.keys(pr.route_rules).length > 0
                                      ? pr.route_rules
                                      : { scene_types: ['character_shot'], motion_intensities: ['*'], priority: 10 },
                                  })
                                  await refreshDojo()
                                }}
                                className="accent-cyan-400"
                              />
                              Auto-Route
                            </label>
                            <span className="text-[9px] text-slate-400 font-mono truncate">
                              {(pr.route_rules?.scene_types || ['*']).join(',')} · {(pr.route_rules?.motion_intensities || ['*']).join(',')}
                            </span>
                          </div>
                        )}
                        <div className="flex flex-wrap gap-1">
                          {Object.entries(pr.params).map(([k, v]) => (
                            <span key={k} className="px-1.5 py-0.5 rounded bg-[#161c30] text-[9px] font-mono text-slate-300">
                              {k}={String(v)}
                            </span>
                          ))}
                        </div>
                        <div className="flex gap-1.5">
                          {selectedChunkIds.length > 0 && (
                            <button
                              type="button"
                              onClick={async () => {
                                await api.applyCalibrationPreset(activeProjectId, pr.id, {
                                  scope: 'selected',
                                  chunk_ids: selectedChunkIds,
                                })
                                await refreshActiveProjectData()
                                pushToast('success', `Applied "${pr.name}" to ${selectedChunkIds.length} selected chunk(s)!`)
                              }}
                              className="flex-1 py-1 rounded bg-emerald-600/25 hover:bg-emerald-600/45 text-emerald-100 border border-emerald-400/40 text-[10px] font-medium cursor-pointer"
                            >
                              Apply to Selected ({selectedChunkIds.length})
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={async () => {
                              await api.applyCalibrationPreset(activeProjectId, pr.id, { scope: 'project_defaults' })
                              await refreshActiveProjectData()
                              pushToast('success', `Set "${pr.name}" as Project Default!`)
                            }}
                            className="flex-1 py-1 rounded bg-violet-600/25 hover:bg-violet-600/45 text-violet-100 border border-violet-400/40 text-[10px] font-medium cursor-pointer"
                          >
                            Set Project Default
                          </button>
                        </div>
                      </div>
                    ))
                  )}
                </div>
              )}

              {leftTab === 'playbook' && (
                <div className="space-y-2.5">
                  <div className="p-2.5 rounded-lg bg-[#0d111e] border border-cyan-500/35 space-y-2">
                    <div className="text-[10px] uppercase tracking-wider text-cyan-300 font-semibold">
                      Global Cross-Run Playbook ({dojoLessons.length})
                    </div>
                    <p className="text-[10px] text-slate-400 leading-snug">
                      Auto-distilled after every Dojo run & fed into future Astra evaluations so runs compound instead of repeating dead ends.
                    </p>
                    <div className="grid grid-cols-2 gap-1.5">
                      <select
                        value={newLessonOutcome}
                        onChange={(e) => setNewLessonOutcome(e.target.value as any)}
                        className="px-2 py-1 rounded bg-[#14192b] border border-[#2a3354] text-[10px] text-white"
                      >
                        <option value="worked">✓ Worked Rule</option>
                        <option value="avoid">✕ Avoid Rule</option>
                      </select>
                      <select
                        value={newLessonModel}
                        onChange={(e) => setNewLessonModel(e.target.value)}
                        className="px-2 py-1 rounded bg-[#14192b] border border-[#2a3354] text-[10px] text-white"
                      >
                        <option value="ltx23">LTX-2.3</option>
                        <option value="minimax_h3">MiniMax H3</option>
                        <option value="wan22_vace">Wan 2.2 VACE</option>
                        <option value="flux2_dev">FLUX.2</option>
                        <option value="qwen_edit_2511">Qwen-Edit</option>
                      </select>
                    </div>
                    <div className="flex gap-1.5">
                      <input
                        value={newLessonText}
                        onChange={(e) => setNewLessonText(e.target.value)}
                        placeholder="Pin manual lesson (e.g. Wan 2.2 wins fast head turns)..."
                        className="flex-1 min-w-0 px-2 py-1 rounded bg-[#14192b] border border-[#2a3354] text-[10px] text-white"
                      />
                      <button
                        type="button"
                        disabled={!newLessonText.trim()}
                        onClick={async () => {
                          await api.createDojoLesson(activeProjectId, {
                            stage: newLessonModel === 'flux2_dev' || newLessonModel === 'qwen_edit_2511' ? 'keyframe' : 'video',
                            model_id: newLessonModel,
                            outcome: newLessonOutcome,
                            summary: newLessonText.trim(),
                            global_lesson: true,
                          })
                          setNewLessonText('')
                          await refreshDojo()
                          pushToast('success', 'Pinned global Playbook lesson!')
                        }}
                        className="px-2 py-1 rounded bg-cyan-600/35 hover:bg-cyan-600/55 text-cyan-100 border border-cyan-400/50 text-[10px] cursor-pointer disabled:opacity-40"
                      >
                        Pin
                      </button>
                    </div>
                  </div>

                  {dojoLessons.length === 0 ? (
                    <div className="py-8 text-center text-slate-500 text-xs">
                      Complete a Dojo run to automatically build your global calibration playbook.
                    </div>
                  ) : (
                    dojoLessons.map((les) => (
                      <div
                        key={les.id}
                        className={`p-2 rounded-lg border space-y-1 text-[10px] ${
                          les.outcome === 'worked'
                            ? 'bg-emerald-950/20 border-emerald-500/35'
                            : 'bg-rose-950/20 border-rose-500/35'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-1.5">
                          <div className="flex items-center gap-1.5 flex-wrap">
                            <span
                              className={`px-1.5 py-0.2 rounded font-bold uppercase text-[9px] ${
                                les.outcome === 'worked' ? 'bg-emerald-500/25 text-emerald-200' : 'bg-rose-500/25 text-rose-200'
                              }`}
                            >
                              {les.outcome === 'worked' ? '✓ Worked' : '✕ Avoid'}
                            </span>
                            <span className="font-mono text-slate-300">{les.model_id}</span>
                            <span className="text-slate-400">
                              {les.scene_type}/{les.motion_intensity}
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={async () => {
                              await api.deleteDojoLesson(les.id)
                              await refreshDojo()
                            }}
                            className="text-slate-500 hover:text-rose-400 cursor-pointer shrink-0"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        </div>
                        <p className="text-slate-200 leading-snug">{les.summary}</p>
                      </div>
                    ))
                  )}
                </div>
              )}
            </div>
          </aside>

          {/* RIGHT ARENA: Live Leaderboard, Synchronized Comparator, Rubric & Graduation */}
          <main className="flex-1 min-w-0 flex flex-col overflow-hidden bg-[#0c0f1b]">
            {!activeSession ? (
              <div className="flex-1 flex flex-col items-center justify-center p-8 text-center space-y-3">
                <Trophy className="w-10 h-10 text-amber-400/70" />
                <div className="text-sm font-semibold text-white">Ready to Calibrate Your Local Models</div>
                <p className="text-xs text-slate-400 max-w-md leading-relaxed">
                  Pick 1–3 benchmark chunks on the left, choose <strong className="text-violet-300">Astra Hill-Climb</strong> or a 1-call <strong className="text-cyan-300">Matrix A/B Sweep</strong>, and watch local ComfyUI + GPT-6.3 Astra measure and elevate your output quality in a safe sandbox.
                </p>
              </div>
            ) : (
              <div className="flex-1 overflow-y-auto p-4 space-y-4">
                {/* Session Status Bar */}
                <div className="p-3 rounded-xl bg-[#14192a] border border-[#263052] flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-semibold text-white">{activeSession.name}</span>
                      <span className="px-2 py-0.5 rounded bg-violet-500/20 text-violet-200 border border-violet-400/35 text-[10px] uppercase font-mono">
                        {activeSession.mode === 'matrix_sweep' ? 'Matrix Sweep' : 'Hill-Climb'} · {activeSession.stage}
                      </span>
                      <span className="px-2 py-0.5 rounded bg-fuchsia-500/15 text-fuchsia-200 border border-fuchsia-400/35 text-[10px] font-mono">
                        Astra Calls: {activeSession.astra_calls_used}
                      </span>
                    </div>
                    {activeJob ? (
                      <div className="flex items-center gap-2 text-xs text-amber-200 mt-1">
                        <Activity className="w-3.5 h-3.5 animate-pulse" />
                        <span>{activeJob.stage_label}</span>
                      </div>
                    ) : activeSession.error_message ? (
                      <div className="text-xs text-rose-300 mt-1">{activeSession.error_message}</div>
                    ) : (
                      <div className="text-[11px] text-slate-400 mt-0.5">
                        Benchmark chunks: {activeSession.chunk_ids.map((cid) => {
                          const c = chunks.find((x) => x.id === cid)
                          return c ? `#${String(c.chunk_index).padStart(4, '0')}` : cid
                        }).join(', ')}
                      </div>
                    )}
                    {activeSession.config?.director_feedback && (
                      <div className="mt-1.5 px-2.5 py-1.5 rounded-md bg-amber-950/35 border border-amber-500/40 text-[11px] text-amber-100 leading-snug">
                        <span className="font-semibold text-amber-300">Director Critique Target: </span>
                        {String(activeSession.config.director_feedback)}
                        {activeSession.config.lock_seed === false && (
                          <span className="ml-2 px-1.5 py-0.5 rounded bg-fuchsia-500/20 text-fuchsia-200 font-mono text-[9px]">
                            seed variation ON
                          </span>
                        )}
                      </div>
                    )}
                    {benchChunkIds.some((cid) => chunks.find((c) => c.id === cid)?.direct_override_asset_id) && (
                      <div className="px-2 py-1 rounded bg-amber-950/45 border border-amber-500/45 text-[10px] text-amber-200 leading-snug">
                        Note: A selected chunk has a pinned legacy Direct Override keyframe — Astra now judges look against that target keyframe.
                      </div>
                    )}
                  </div>

                  {(activeSession.status === 'running' || activeSession.status === 'queued') && (
                    <button
                      type="button"
                      onClick={() => handleStopSession(activeSession.id)}
                      className="px-3 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
                    >
                      <Square className="w-3 h-3 fill-current" />
                      Stop Dojo
                    </button>
                  )}
                </div>

                {/* Score Trajectory / Trial Pills */}
                {trials.length > 0 && (
                  <div className="flex gap-2 overflow-x-auto pb-1">
                    {trials.map((t) => {
                      const isSel = t.id === selectedTrial?.id
                      const isChamp = t.id === activeSession.champion_trial_id || t.decision === 'matrix_winner'
                      const isReverted = t.decision === 'reverted'
                      const isPruned = t.decision === 'pruned_local'
                      return (
                        <button
                          key={t.id}
                          type="button"
                          onClick={() => setSelectedTrialId(t.id)}
                          className={`shrink-0 px-3 py-2 rounded-lg border text-left transition-all cursor-pointer min-w-[165px] ${
                            isSel
                              ? 'bg-violet-600/25 border-violet-400 ring-1 ring-violet-400/50'
                              : isChamp
                                ? 'bg-emerald-950/35 border-emerald-500/50 hover:border-emerald-400'
                                : isPruned
                                  ? 'bg-amber-950/25 border-amber-500/35 opacity-80 hover:opacity-100'
                                  : isReverted
                                    ? 'bg-rose-950/20 border-rose-500/35 opacity-80 hover:opacity-100'
                                    : 'bg-[#14192a] border-[#263050] hover:border-slate-400'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-[11px] font-semibold text-white truncate max-w-[120px]">
                              {t.variant_label || `Iter ${t.iteration_index}`}
                            </span>
                            <span
                              className={`text-xs font-mono font-bold ${
                                isChamp ? 'text-emerald-300' : isPruned ? 'text-amber-300' : isReverted ? 'text-rose-300' : 'text-amber-300'
                              }`}
                            >
                              {t.weighted_score.toFixed(1)}
                            </span>
                          </div>
                          <div className="flex items-center justify-between gap-2 text-[9px] text-slate-400 mt-1">
                            <span className="font-mono">{t.model_id} · {t.render_seconds.toFixed(0)}s</span>
                            {isChamp && <span className="text-emerald-300 font-semibold">★ Winner</span>}
                            {isPruned && <span className="text-amber-300 font-semibold">⚡ Pruned</span>}
                            {isReverted && <span className="text-rose-300">↩ Reverted</span>}
                          </div>
                        </button>
                      )
                    })}
                  </div>
                )}

                {/* Visual Comparator */}
                {selectedTrial && (
                  <div className="rounded-xl bg-[#131829] border border-[#252f4f] p-3.5 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5">
                        {activeSession.chunk_ids.map((cid) => {
                          const c = chunks.find((x) => x.id === cid)
                          const isAct = cid === compareChunkId
                          return (
                            <button
                              key={cid}
                              type="button"
                              onClick={() => {
                                setCompareChunkId(cid)
                                setPlayingSync(false)
                              }}
                              className={`px-2 py-1 rounded text-[10px] font-mono border cursor-pointer ${
                                isAct
                                  ? 'bg-cyan-500/25 border-cyan-400 text-cyan-100'
                                  : 'bg-[#0e1220] border-[#252f4d] text-slate-400 hover:text-white'
                              }`}
                            >
                              Chunk #{String(c?.chunk_index ?? 0).padStart(4, '0')}
                            </button>
                          )
                        })}
                      </div>

                      <div className="flex items-center gap-1.5">
                        {activeChunkBasePromptInfo && (
                          <button
                            type="button"
                            onClick={() => setShowBasePromptPreview((v) => !v)}
                            title="Inspect the base prompt fed into ComfyUI for this chunk"
                            className={`px-2 py-1 rounded text-[10px] font-medium border cursor-pointer ${
                              activeChunkBasePromptInfo.source === 'astra'
                                ? 'bg-emerald-950/45 border-emerald-500/40 text-emerald-200'
                                : activeChunkBasePromptInfo.source === 'local_vlm'
                                  ? 'bg-amber-950/45 border-amber-500/45 text-amber-200'
                                  : 'bg-[#0e1220] border-[#263050] text-cyan-200'
                            }`}
                          >
                            Prompt: {activeChunkBasePromptInfo.label} {showBasePromptPreview ? '▴' : '▾'}
                          </button>
                        )}
                        {selectedTrial.stage === 'video' && viewMode === 'side_by_side' && (
                          <button
                            type="button"
                            onClick={toggleSyncPlay}
                            className="px-2.5 py-1 rounded bg-emerald-600/25 hover:bg-emerald-600/45 text-emerald-100 border border-emerald-400/50 text-[11px] font-semibold flex items-center gap-1 cursor-pointer"
                          >
                            {playingSync ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
                            {playingSync ? 'Pause Sync' : 'Play Synced'}
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => setViewMode('side_by_side')}
                          className={`px-2.5 py-1 rounded text-[10px] font-medium border cursor-pointer ${
                            viewMode === 'side_by_side'
                              ? 'bg-violet-600/30 border-violet-400 text-white'
                              : 'bg-[#0e1220] border-[#263050] text-slate-400'
                          }`}
                        >
                          Side-by-Side Player
                        </button>
                        {selectedTrial.has_sheet && (
                          <button
                            type="button"
                            onClick={() => setViewMode('astra_sheet')}
                            className={`px-2.5 py-1 rounded text-[10px] font-medium border cursor-pointer ${
                              viewMode === 'astra_sheet'
                                ? 'bg-fuchsia-600/30 border-fuchsia-400 text-fuchsia-100'
                                : 'bg-[#0e1220] border-[#263050] text-slate-400'
                            }`}
                          >
                            Astra Filmstrip Sheet
                          </button>
                        )}
                      </div>
                    </div>

                    {showBasePromptPreview && activeChunkBasePromptInfo && (
                      <div className="p-2.5 rounded-lg bg-[#0b0e19] border border-[#253052] text-[10px] text-slate-300 space-y-1">
                        <div className="flex items-center justify-between">
                          <span className="font-semibold text-slate-200">
                            Active Chunk Base Prompt ({activeChunkBasePromptInfo.label})
                          </span>
                          {activeChunkBasePromptInfo.source === 'local_vlm' && (
                            <span className="text-amber-300">
                              Local VLM prompt — enable Astra Pre-Flight to replace misread descriptions
                            </span>
                          )}
                        </div>
                        <p className="leading-relaxed text-slate-300 whitespace-pre-wrap">{activeChunkBasePromptInfo.text}</p>
                      </div>
                    )}

                    {viewMode === 'astra_sheet' && selectedTrial.has_sheet ? (
                      <div className="rounded-lg overflow-hidden bg-black border border-[#2a3354]">
                        <img
                          src={mediaUrl.dojoTrialSheet(selectedTrial.id)}
                          alt="Astra comparison sheet"
                          className="w-full max-h-[420px] object-contain"
                        />
                      </div>
                    ) : (
                      <div className={`grid gap-2.5 ${showThreeUp ? 'grid-cols-1 md:grid-cols-3' : 'grid-cols-1 md:grid-cols-2'}`}>
                        {/* Column 1: Original Source */}
                        <div className="rounded-lg overflow-hidden bg-black border border-cyan-500/35">
                          <div className="px-2.5 py-1 bg-[#0e1924] text-[10px] font-semibold text-cyan-200 border-b border-cyan-500/25">
                            ORIGINAL SOURCE · Chunk #{String(activeChunkObj?.chunk_index ?? 0).padStart(4, '0')}
                          </div>
                          {selectedTrial.stage === 'keyframe' ? (
                            <img
                              src={activeChunkObj ? mediaUrl.chunkKeyframe(activeChunkObj.id) : ''}
                              alt="Source keyframe"
                              className="w-full h-56 object-contain"
                            />
                          ) : (
                            <video
                              ref={srcVidRef}
                              key={`src_${compareChunkId}`}
                              src={activeChunkObj ? mediaUrl.chunkSource(activeChunkObj.id) : ''}
                              controls
                              muted
                              loop
                              className="w-full h-56 object-contain"
                            />
                          )}
                        </div>

                        {/* Column 2 (optional): Current Champion */}
                        {showThreeUp && championTrial && (
                          <div className="rounded-lg overflow-hidden bg-black border border-emerald-500/45">
                            <div className="px-2.5 py-1 bg-[#0e2018] text-[10px] font-semibold text-emerald-200 border-b border-emerald-500/25 flex justify-between">
                              <span>★ CHAMPION ({championTrial.variant_label})</span>
                              <span className="font-mono">{championTrial.weighted_score.toFixed(1)}/10</span>
                            </div>
                            {championTrial.stage === 'keyframe' ? (
                              <img
                                src={mediaUrl.dojoTrial(championTrial.id, compareChunkId || undefined)}
                                alt="Champion"
                                className="w-full h-56 object-contain"
                              />
                            ) : (
                              <video
                                ref={champVidRef}
                                key={`ch_${championTrial.id}_${compareChunkId}`}
                                src={mediaUrl.dojoTrial(championTrial.id, compareChunkId || undefined)}
                                controls
                                muted
                                loop
                                className="w-full h-56 object-contain"
                              />
                            )}
                          </div>
                        )}

                        {/* Column 3: Selected Trial */}
                        <div className="rounded-lg overflow-hidden bg-black border border-violet-500/50">
                          <div className="px-2.5 py-1 bg-[#1b122b] text-[10px] font-semibold text-violet-200 border-b border-violet-500/30 flex justify-between">
                            <span>{selectedTrial.variant_label}</span>
                            <span className="font-mono text-amber-300">{selectedTrial.weighted_score.toFixed(1)}/10</span>
                          </div>
                          {selectedTrial.stage === 'keyframe' ? (
                            <img
                              src={mediaUrl.dojoTrial(selectedTrial.id, compareChunkId || undefined)}
                              alt="Candidate"
                              className="w-full h-56 object-contain"
                            />
                          ) : (
                            <video
                              ref={candVidRef}
                              key={`ca_${selectedTrial.id}_${compareChunkId}`}
                              src={mediaUrl.dojoTrial(selectedTrial.id, compareChunkId || undefined)}
                              controls
                              loop
                              onEnded={() => setPlayingSync(false)}
                              className="w-full h-56 object-contain"
                            />
                          )}
                        </div>
                      </div>
                    )}

                    {/* Rubric + Local Metrics + Params Diff */}
                    <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 pt-1">
                      <div className="lg:col-span-5 p-2.5 rounded-lg bg-[#0d111e] border border-[#222b47] space-y-1.5">
                        <div className="text-[10px] uppercase tracking-wider text-fuchsia-300 font-semibold flex items-center justify-between">
                          <span>Frontier 5-Axis Rubric (Frontier Score)</span>
                          <span className="font-mono text-amber-300 text-xs">{selectedTrial.weighted_score.toFixed(2)} / 10</span>
                        </div>
                        {[
                          ['Photorealism', selectedTrial.astra_scores.photorealism],
                          ['Structure & Motion', selectedTrial.astra_scores.structure_fidelity],
                          ['Character Identity', selectedTrial.astra_scores.character_consistency],
                          ['Artifact-Free', selectedTrial.astra_scores.artifact_freedom],
                          ['Temporal Stability', selectedTrial.astra_scores.temporal_stability],
                        ].map(([lbl, val]) => {
                          const num = typeof val === 'number' ? val : 0
                          return (
                            <div key={String(lbl)} className="flex items-center gap-2 text-[10px]">
                              <span className="w-28 text-slate-400 shrink-0">{lbl}</span>
                              <div className="flex-1 h-1.5 rounded-full bg-[#1a2238] overflow-hidden">
                                <div
                                  style={{ width: `${Math.min(100, num * 10)}%` }}
                                  className={`h-full rounded-full ${
                                    num >= 8 ? 'bg-emerald-400' : num >= 6.5 ? 'bg-amber-400' : 'bg-rose-400'
                                  }`}
                                />
                              </div>
                              <span className="w-7 text-right font-mono text-slate-200">{num ? num.toFixed(1) : '—'}</span>
                            </div>
                          )
                        })}
                      </div>

                      <div className="lg:col-span-7 p-2.5 rounded-lg bg-[#0d111e] border border-[#222b47] space-y-2 text-[11px]">
                        <div className="flex flex-wrap items-center gap-2 text-[10px]">
                          <span className="px-2 py-0.5 rounded bg-violet-500/20 text-violet-200 font-mono">
                            {selectedTrial.model_id}
                          </span>
                          <span className="px-2 py-0.5 rounded bg-[#182036] text-slate-300 font-mono flex items-center gap-1">
                            <Gauge className="w-3 h-3 text-cyan-300" />
                            {selectedTrial.render_seconds.toFixed(1)}s
                          </span>
                          {selectedTrial.local_metrics.edge_iou !== undefined && (
                            <span className="px-2 py-0.5 rounded bg-[#182036] text-cyan-200 font-mono">
                              Edge IoU: {selectedTrial.local_metrics.edge_iou}
                            </span>
                          )}
                          {selectedTrial.local_metrics.temporal_flicker !== undefined && (
                            <span className="px-2 py-0.5 rounded bg-[#182036] text-amber-200 font-mono">
                              Flicker: {selectedTrial.local_metrics.temporal_flicker}
                            </span>
                          )}
                          {selectedTrial.local_metrics.color_stability !== undefined && (
                            <span className="px-2 py-0.5 rounded bg-[#182036] text-emerald-200 font-mono">
                              Color Stab: {selectedTrial.local_metrics.color_stability}
                            </span>
                          )}
                          {selectedTrial.local_metrics.local_quality_score !== undefined && (
                            <span className="px-2 py-0.5 rounded bg-emerald-950/50 border border-emerald-500/35 text-emerald-200 font-mono font-semibold">
                              Local QA: {selectedTrial.local_metrics.local_quality_score}/10
                            </span>
                          )}
                          {selectedTrial.local_metrics.flow_warp_error !== undefined && (
                            <span className="px-2 py-0.5 rounded bg-[#182036] text-sky-200 font-mono">
                              Warp Err: {selectedTrial.local_metrics.flow_warp_error}
                            </span>
                          )}
                          {selectedTrial.local_metrics.ssim_score !== undefined && (
                            <span className="px-2 py-0.5 rounded bg-[#182036] text-indigo-200 font-mono">
                              SSIM: {selectedTrial.local_metrics.ssim_score}
                            </span>
                          )}
                          {selectedTrial.local_metrics.musiq_score !== undefined && (
                            <span className="px-2 py-0.5 rounded bg-[#182036] text-fuchsia-200 font-mono">
                              MUSIQ: {selectedTrial.local_metrics.musiq_score}
                            </span>
                          )}
                          {selectedTrial.local_metrics.lpips_distance !== undefined && (
                            <span className="px-2 py-0.5 rounded bg-[#182036] text-purple-200 font-mono">
                              LPIPS: {selectedTrial.local_metrics.lpips_distance}
                            </span>
                          )}
                          {selectedTrial.local_metrics.opening_flash_delta !== undefined && (
                            <span
                              className={`px-2 py-0.5 rounded font-mono ${
                                selectedTrial.local_metrics.opening_flash_delta > 28
                                  ? 'bg-rose-950/60 text-rose-200 border border-rose-500/40'
                                  : 'bg-[#182036] text-slate-300'
                              }`}
                            >
                              Flash Δ: {selectedTrial.local_metrics.opening_flash_delta}
                            </span>
                          )}
                        </div>

                        {selectedTrial.hypothesis && (
                          <div className="text-slate-300">
                            <span className="text-slate-400 font-semibold">Hypothesis: </span>
                            {selectedTrial.hypothesis}
                          </div>
                        )}
                        {selectedTrial.astra_critique && (
                          <div className="text-fuchsia-100/90 leading-snug">
                            <span className="text-fuchsia-300 font-semibold">Frontier Judge: </span>
                            {selectedTrial.astra_critique}
                          </div>
                        )}

                        <div className="flex flex-wrap gap-1 pt-1 border-t border-[#1e2640]">
                          {Object.entries(selectedTrial.params).map(([k, v]) => (
                            <span key={k} className="px-1.5 py-0.5 rounded bg-[#161c30] text-[9px] font-mono text-slate-300">
                              {k}={String(v)}
                            </span>
                          ))}
                        </div>
                        {(selectedTrial.prompt_append || selectedTrial.neg_prompt_append) && (
                          <div className="text-[10px] space-y-0.5 text-slate-300">
                            {selectedTrial.prompt_append && (
                              <div>
                                <span className="text-emerald-300 font-semibold">+Prompt: </span>
                                {selectedTrial.prompt_append}
                              </div>
                            )}
                            {selectedTrial.neg_prompt_append && (
                              <div>
                                <span className="text-rose-300 font-semibold">+Neg: </span>
                                {selectedTrial.neg_prompt_append}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    </div>

                    {/* Graduate Winner Bar */}
                    <div className="p-3 rounded-lg bg-emerald-950/20 border border-emerald-500/35 space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2 flex-1 min-w-[220px]">
                          <Award className="w-4 h-4 text-emerald-400 shrink-0" />
                          <input
                            value={gradPresetName}
                            onChange={(e) => setGradPresetName(e.target.value)}
                            placeholder={`Preset name (default: ${selectedTrial.model_id} ${selectedTrial.weighted_score.toFixed(1)}/10)`}
                            className="flex-1 px-2.5 py-1 rounded bg-[#0c0f18] border border-emerald-500/35 text-xs text-white"
                          />
                          <label className="flex items-center gap-1 text-[10px] text-slate-300 shrink-0 cursor-pointer">
                            <input type="checkbox" checked={gradGlobal} onChange={(e) => setGradGlobal(e.target.checked)} className="accent-emerald-500" />
                            Global
                          </label>
                        </div>

                        <div className="flex flex-wrap items-center gap-1.5">
                          <button
                            type="button"
                            disabled={graduating}
                            onClick={() => handleGraduate({ promote: true })}
                            className="px-3 py-1.5 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-semibold flex items-center gap-1 cursor-pointer disabled:opacity-50"
                          >
                            <Check className="w-3.5 h-3.5" />
                            Promote to Swimlane 3
                          </button>
                          <button
                            type="button"
                            disabled={graduating}
                            onClick={() => handleGraduate({ preset: true })}
                            className="px-3 py-1.5 rounded-md bg-cyan-600/30 hover:bg-cyan-600/50 text-cyan-100 border border-cyan-400/50 text-[11px] font-semibold flex items-center gap-1 cursor-pointer disabled:opacity-50"
                          >
                            <BookmarkCheck className="w-3.5 h-3.5" />
                            Save Preset
                          </button>
                          <button
                            type="button"
                            disabled={graduating}
                            onClick={() => handleGraduate({ defaults: true })}
                            className="px-3 py-1.5 rounded-md bg-violet-600/30 hover:bg-violet-600/50 text-violet-100 border border-violet-400/50 text-[11px] font-semibold flex items-center gap-1 cursor-pointer disabled:opacity-50"
                          >
                            <Sliders className="w-3.5 h-3.5" />
                            Apply to Project Defaults
                          </button>
                        </div>
                      </div>

                      {selectedTrial.stage === 'video' && (
                        <div className="flex flex-wrap items-center gap-2 pt-1.5 border-t border-emerald-500/20 text-[10px]">
                          <label className="flex items-center gap-1.5 text-cyan-200 font-medium cursor-pointer">
                            <input
                              type="checkbox"
                              checked={gradAutoRoute}
                              onChange={(e) => setGradAutoRoute(e.target.checked)}
                              className="accent-cyan-400"
                            />
                            Enable Scene-Type Auto-Route when saving preset:
                          </label>
                          {gradAutoRoute && (
                            <>
                              <select
                                value={gradRouteScene}
                                onChange={(e) => setGradRouteScene(e.target.value)}
                                className="px-2 py-0.5 rounded bg-[#0c0f18] border border-cyan-500/40 text-cyan-100"
                              >
                                <option value="*">Any Scene Type</option>
                                <option value="character_shot">Character Shots</option>
                                <option value="empty_environment">Empty Landscapes</option>
                                <option value="space_or_fx">Space / FX</option>
                                <option value="vehicle_or_ship">Vehicles / Ships</option>
                              </select>
                              <select
                                value={gradRouteMotion}
                                onChange={(e) => setGradRouteMotion(e.target.value)}
                                className="px-2 py-0.5 rounded bg-[#0c0f18] border border-cyan-500/40 text-cyan-100"
                              >
                                <option value="*">Any Motion</option>
                                <option value="high">High Motion</option>
                                <option value="moderate">Moderate Motion</option>
                                <option value="minimal">Minimal Motion</option>
                              </select>
                            </>
                          )}
                        </div>
                      )}
                    </div>
                    {/* Refine This Trial with Director Critique */}
                    <div className="p-3 rounded-lg bg-amber-950/20 border border-amber-500/35 space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2 text-xs text-amber-200 font-semibold">
                          <Sparkles className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                          <span>Refine This Trial with Director Critique</span>
                          <span className="text-[10px] font-normal text-slate-400">
                            (0s parent reuse · 8-frame dense inspection · won&apos;t pollute Playbook)
                          </span>
                        </div>
                        <button
                          type="button"
                          disabled={!astraReady}
                          onClick={() => {
                            if (!showRefinePanel) {
                              setRefineAnchorMode((selectedTrial.params?.anchor_mode as AnchorMode) || 'start_only')
                              setRefinePreflight(!isAstraAnalysis(activeChunkObj?.analysis?.model_used))
                            }
                            setShowRefinePanel((v) => !v)
                          }}
                          className="px-2.5 py-1 rounded-md bg-amber-500/20 hover:bg-amber-500/35 text-amber-100 border border-amber-400/45 text-[11px] font-semibold cursor-pointer disabled:opacity-45"
                        >
                          {showRefinePanel ? 'Hide' : 'Branch & Critique...'}
                        </button>
                      </div>

                      {showRefinePanel && (
                        <div className="space-y-2.5 pt-2 border-t border-amber-500/20">
                          <div>
                            <label className="block text-[10px] text-amber-200/90 mb-1">
                              What looks wrong on &ldquo;{selectedTrial.variant_label}&rdquo; that Astra must fix?
                            </label>
                            <textarea
                              rows={2}
                              value={refineFeedback}
                              onChange={(e) => setRefineFeedback(e.target.value)}
                              placeholder="e.g. Overall look and lighting are great, but an extra limb appears on the robot mid-clip. Keep the Depth+Canny look and fix the limb count."
                              className="w-full p-2 rounded bg-[#0c0f18] border border-amber-500/35 text-[11px] text-white resize-y"
                            />
                          </div>

                          <div className="flex flex-wrap items-center gap-3 text-[11px]">
                            <label
                              className="flex items-center gap-1.5 text-fuchsia-200 cursor-pointer"
                              title="Allows Astra/Dojo to test a fresh seed so anatomical glitches (extra limbs, duplicate heads) escape the same noise basin"
                            >
                              <input
                                type="checkbox"
                                checked={refineAllowSeedVar}
                                onChange={(e) => setRefineAllowSeedVar(e.target.checked)}
                                className="accent-fuchsia-400"
                              />
                              Allow seed variation
                            </label>

                            <label
                              className="flex items-center gap-1.5 text-cyan-200 cursor-pointer"
                              title="Has GPT-6.3 Astra re-analyze the source clip with your critique and replace the chunk's base prompt BEFORE rendering Iter 2"
                            >
                              <input
                                type="checkbox"
                                checked={refinePreflight}
                                onChange={(e) => setRefinePreflight(e.target.checked)}
                                className="accent-cyan-400"
                              />
                              Rewrite chunk base prompt with Astra first (+1 call)
                            </label>

                            {selectedTrial.stage === 'video' && (
                              <div className="flex items-center gap-1.5">
                                <span className="text-[10px] text-slate-400">Anchors:</span>
                                <select
                                  value={refineAnchorMode}
                                  onChange={(e) => setRefineAnchorMode(e.target.value as AnchorMode)}
                                  className="px-2 py-0.5 rounded bg-[#0c0f18] border border-[#2a3354] text-[11px] text-white"
                                >
                                  <option value="start_only">Start Only</option>
                                  <option value="start_end">Start + End (pins pose)</option>
                                  <option value="start_mid_end">Start + Mid + End (strictest)</option>
                                </select>
                              </div>
                            )}

                            <div className="flex items-center gap-1.5">
                              <span className="text-[10px] text-slate-400">Max Iters:</span>
                              <input
                                type="number"
                                min={2}
                                max={5}
                                value={refineMaxIters}
                                onChange={(e) => setRefineMaxIters(Math.max(2, Math.min(5, Number(e.target.value))))}
                                className="w-12 px-1.5 py-0.5 rounded bg-[#0c0f18] border border-[#2a3354] font-mono text-[11px] text-white"
                              />
                            </div>

                            <button
                              type="button"
                              disabled={refining || !refineFeedback.trim() || !astraReady}
                              onClick={handleRefineFromTrial}
                              className="ml-auto px-3.5 py-1.5 rounded-md bg-gradient-to-r from-amber-500 to-fuchsia-600 hover:brightness-110 text-white text-[11px] font-semibold flex items-center gap-1.5 cursor-pointer disabled:opacity-45"
                            >
                              <Flame className="w-3.5 h-3.5" />
                              {refining ? 'Launching Refine Run...' : 'Launch Refine Hill-Climb (0s Parent Reuse)'}
                            </button>
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {trials.length === 0 && (
                  <div className="p-8 rounded-xl bg-[#131829] border border-[#252f4f] text-center space-y-2">
                    <Sparkles className="w-6 h-6 text-amber-300 mx-auto animate-pulse" />
                    <div className="text-xs font-medium text-slate-200">
                      {activeSession.status === 'running' || activeSession.status === 'queued'
                        ? 'Dojo is rendering the first trial in the sandbox...'
                        : 'No trials recorded for this session.'}
                    </div>
                  </div>
                )}
              </div>
            )}
          </main>
        </div>
      </div>
    </div>
  )
}
