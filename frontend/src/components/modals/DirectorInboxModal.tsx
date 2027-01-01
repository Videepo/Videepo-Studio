import { useEffect, useMemo, useState } from 'react'
import {
  CheckCircle2,
  Film,
  Inbox,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  Sparkles,
  Wand2,
  X,
} from 'lucide-react'
import { api } from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'
import type { DirectorInboxItem, SelfImprovementStatus } from '../../types/videepo'

export function DirectorInboxModal() {
  const open = useVideepoStore((s) => s.showDirectorInboxModal)
  const initialTab = useVideepoStore((s) => s.directorInboxInitialTab)
  const setOpen = useVideepoStore((s) => s.setShowDirectorInboxModal)
  const activeProjectId = useVideepoStore((s) => s.activeProjectId)
  const projects = useVideepoStore((s) => s.projects)
  const selectedChunkIds = useVideepoStore((s) => s.selectedChunkIds)
  const characterBible = useVideepoStore((s) => s.characterBible)
  const directorInbox = useVideepoStore((s) => s.directorInbox)
  const seriesPool = useVideepoStore((s) => s.seriesPool)
  const refreshDirectorInbox = useVideepoStore((s) => s.refreshDirectorInbox)
  const refreshSeriesPool = useVideepoStore((s) => s.refreshSeriesPool)
  const refreshActiveProjectData = useVideepoStore((s) => s.refreshActiveProjectData)
  const selectProject = useVideepoStore((s) => s.selectProject)
  const setSheetStudioFormId = useVideepoStore((s) => s.setSheetStudioFormId)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const [tab, setTab] = useState<'inbox' | 'series'>('inbox')
  const [busyId, setBusyId] = useState<string | null>(null)
  const [customNames, setCustomNames] = useState<Record<string, string>>({})
  const [mergeFormPick, setMergeFormPick] = useState<Record<string, string>>({})
  const [runningIntake, setRunningIntake] = useState(false)
  const [runningCastLoop, setRunningCastLoop] = useState(false)
  const [buildingCastSheets, setBuildingCastSheets] = useState(false)
  const [allowFrontierBuild, setAllowFrontierBuild] = useState(true)
  const [evalExistingBuild, setEvalExistingBuild] = useState(false)
  const [localViewModel, setLocalViewModel] = useState<'flux2_dev' | 'qwen_edit_2511'>('flux2_dev')
  const [localTournamentN, setLocalTournamentN] = useState<number>(2)
  const [buildScope, setBuildScope] = useState<'single' | 'characters' | 'all'>('single')
  const [selectedBuildFormId, setSelectedBuildFormId] = useState<string>('')
  const [publishingIntro, setPublishingIntro] = useState(false)
  const [applyingIntro, setApplyingIntro] = useState(false)
  const [flywheel, setFlywheel] = useState<SelfImprovementStatus | null>(null)
  const [distillingFormId, setDistillingFormId] = useState<string | null>(null)
  const [buildingSeriesLora, setBuildingSeriesLora] = useState(false)
  const [trainingSeriesLora, setTrainingSeriesLora] = useState(false)
  const [showTrainingPairs, setShowTrainingPairs] = useState(false)
  const [trainingPairs, setTrainingPairs] = useState<any[]>([])
  const [loadingPairs, setLoadingPairs] = useState(false)
  const [pairFilter, setPairFilter] = useState<'all' | 'keyframe' | 'character_view'>('all')
  const [showLanPanel, setShowLanPanel] = useState(false)
  const [lanUsers, setLanUsers] = useState<any[]>([])
  const [projectShares, setProjectShares] = useState<any[]>([])
  const [bugReports, setBugReports] = useState<any[]>([])
  const [newUsername, setNewUsername] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [newDisplayName, setNewDisplayName] = useState('')
  const [exportingDpo, setExportingDpo] = useState(false)

  const project = projects.find((p) => p.id === activeProjectId) || null

  const allForms = useMemo(() => {
    return (characterBible?.characters || []).flatMap((c) =>
      c.forms.map((f) => ({
        id: f.id,
        label: `${c.name} — ${f.name}`,
        entityCategory: c.entity_category || 'character',
        srcCount: (f.source_media || []).filter((m) => m.view_angle !== 'turnaround_sheet').length,
        tgtCount: (f.target_media || []).filter((m) => m.view_angle !== 'turnaround_sheet').length,
      })),
    )
  }, [characterBible])

  const characterOnlyForms = useMemo(
    () => allForms.filter((f) => f.entityCategory === 'character'),
    [allForms],
  )

  useEffect(() => {
    if (selectedBuildFormId && allForms.some((f) => f.id === selectedBuildFormId)) return
    const best =
      characterOnlyForms.find((f) => f.srcCount > 0 && f.tgtCount < 4) ||
      characterOnlyForms[0] ||
      allForms[0]
    if (best) setSelectedBuildFormId(best.id)
  }, [allForms, characterOnlyForms, selectedBuildFormId])

  useEffect(() => {
    if (!open || !activeProjectId) return
    setTab(initialTab || 'inbox')
    refreshDirectorInbox()
    refreshSeriesPool()
    api
      .getSelfImprovementStatus(activeProjectId)
      .then((res) => setFlywheel(res))
      .catch(() => {})
  }, [open, activeProjectId, initialTab])

  if (!open || !project) return null

  const items = directorInbox?.items || []
  const counts = directorInbox?.counts || {
    action_needed_count: 0,
    fyi_count: 0,
    open_total: 0,
    resolved_total: 0,
  }

  const handleResolve = async (item: DirectorInboxItem, optionId: string) => {
    setBusyId(`${item.id}:${optionId}`)
    try {
      const sug = item.payload?.suggested_character_name
        ? `${item.payload.suggested_character_name} — ${item.payload.suggested_form_name || 'Primary Mode'}`
        : ''
      const nameVal = (customNames[item.id] ?? sug).trim()
      const res = await api.resolveDirectorInboxItem(item.id, {
        option_id: optionId,
        custom_name: optionId === 'create_character' && nameVal ? nameVal : undefined,
        target_form_id:
          optionId === 'merge_existing'
            ? mergeFormPick[item.id] || allForms[0]?.id
            : undefined,
      })
      pushToast('success', res.action_summary || 'Decision applied!')
      await Promise.all([refreshDirectorInbox(), refreshActiveProjectData()])
    } catch (err: any) {
      pushToast('error', err.message || 'Could not apply decision')
    } finally {
      setBusyId(null)
    }
  }

  const handleDismiss = async (itemId: string) => {
    setBusyId(`${itemId}:dismiss`)
    try {
      await api.dismissDirectorInboxItem(itemId)
      await refreshDirectorInbox()
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setBusyId(null)
    }
  }

  const handleRunIntake = async () => {
    setRunningIntake(true)
    try {
      const res = await api.runEpisodeIntake(project.id, {
        detect_credits: true,
        apply_master_intro: true,
        sync_series_cast: true,
      })
      const credN = res.credits?.applied_count || 0
      const introN = res.master_intro?.matched_chunk_ids?.length || 0
      pushToast(
        'success',
        `Intake complete: ${res.identity.series_name}${res.identity.episode_code ? ` (${res.identity.episode_code})` : ''} · ${credN} credits passthrough · ${introN} intro reused`,
      )
      await refreshActiveProjectData()
    } catch (err: any) {
      pushToast('error', err.message || 'Intake pass failed')
    } finally {
      setRunningIntake(false)
    }
  }

  const handleRunRecursiveCast = async () => {
    setRunningCastLoop(true)
    try {
      const res = await api.runRecursiveCastConverge(project.id, {
        include_series_pool: true,
        max_passes: 3,
        min_cluster_size: 2,
        auto_generate_sheets: true,
        use_web_search: true,
      })
      pushToast(
        'success',
        `Cast loop ran ${res.passes_run} pass(es): ${res.auto_matched_sightings} sightings linked, ${res.auto_created_forms.length} character form(s) built!`,
      )
      await Promise.all([refreshDirectorInbox(), refreshActiveProjectData()])
    } catch (err: any) {
      pushToast('error', err.message || 'Recursive cast discovery failed')
    } finally {
      setRunningCastLoop(false)
    }
  }

  const handlePublishMasterIntro = async () => {
    if (selectedChunkIds.length === 0) {
      pushToast('info', 'Select your rendered intro chunks on the timeline first, then click Publish.')
      return
    }
    setPublishingIntro(true)
    try {
      const res = await api.publishMasterIntro(project.id, {
        chunk_ids: selectedChunkIds,
        season_num: project.season_num || 1,
      })
      pushToast(
        'success',
        `Published reusable ${res.master_intro.name} (${res.master_intro.duration_sec.toFixed(1)}s)!`,
      )
      await refreshSeriesPool()
    } catch (err: any) {
      pushToast('error', err.message || 'Master Intro publish failed')
    } finally {
      setPublishingIntro(false)
    }
  }

  const handleApplyMasterIntro = async (masterIntroId?: string) => {
    setApplyingIntro(true)
    try {
      const res = await api.applyMasterIntro(project.id, {
        master_intro_id: masterIntroId,
        materialize_takes: true,
      })
      if (res.matched) {
        pushToast(
          'success',
          `Spliced ${res.master_intro_name} across ${res.matched_chunk_ids.length} intro shots (0 GPU spend)!`,
        )
        await refreshActiveProjectData()
      } else {
        pushToast('info', res.reason || 'No matching intro shots found in this episode.')
      }
    } catch (err: any) {
      pushToast('error', err.message || 'Could not apply Season Master Intro')
    } finally {
      setApplyingIntro(false)
    }
  }

  const handleAutoBuildCastSheets = async () => {
    if (buildScope === 'single' && !selectedBuildFormId) {
      pushToast('info', 'Select a character form to build first.')
      return
    }
    setBuildingCastSheets(true)
    try {
      const res = await api.autoBuildCastSheets(project.id, {
        form_ids: buildScope === 'single' ? [selectedBuildFormId] : undefined,
        characters_only: buildScope !== 'all',
        run_source_scout: true,
        allow_frontier: allowFrontierBuild,
        local_view_model: localViewModel,
        local_candidates_per_angle: localTournamentN,
        pass_threshold: 7.8,
        evaluate_existing_views: evalExistingBuild,
      })
      const pickedLabel =
        buildScope === 'single'
          ? allForms.find((f) => f.id === selectedBuildFormId)?.label || '1 character'
          : `${res.target_form_count} form(s)`
      pushToast(
        'success',
        `Queued 6-Stage Cast Sheet Autopilot for ${pickedLabel} (Source -> Frontier Hero -> Local Views -> QA -> Frontier Fix -> Inbox).`,
      )
      await refreshActiveProjectData()
    } catch (err: any) {
      pushToast('error', err.message || 'Auto-Build Cast Sheets failed to queue')
    } finally {
      setBuildingCastSheets(false)
    }
  }

  const handleDistillLora = async (formId?: string) => {
    setDistillingFormId(formId || 'auto')
    try {
      const res = await api.distillIdleLora(project.id, formId)
      if (res.queued) {
        pushToast('success', `Queued Idle-GPU LoRA distillation for ${res.character_name} — ${res.form_name}!`)
      } else if (res.prepared) {
        pushToast(
          'info',
          `Prepared LoRA dataset (${res.image_count} views) at ${res.dataset_dir}. ${res.trainer_installed ? 'Will train when GPU is idle.' : 'Install ai-toolkit to auto-train.'}`,
        )
      } else {
        pushToast('info', res.reason || 'Not enough target views banked yet.')
      }
      const nextFw = await api.getSelfImprovementStatus(project.id)
      setFlywheel(nextFw)
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setDistillingFormId(null)
    }
  }

  return (
    <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-4xl max-h-[90vh] rounded-2xl bg-[#101422] border border-[#2c3657] shadow-2xl flex flex-col overflow-hidden">
        {/* Header */}
        <div className="px-5 py-3.5 border-b border-[#232b45] bg-[#0c101b] flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-500 via-violet-500 to-fuchsia-500 flex items-center justify-center text-white shadow-md">
              <Inbox className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                <span>Director Inbox & Autonomous Series Hub</span>
                {counts.action_needed_count > 0 && (
                  <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-amber-500/20 text-amber-200 border border-amber-400/40">
                    {counts.action_needed_count} Decision{counts.action_needed_count === 1 ? '' : 's'} Needed
                  </span>
                )}
              </h2>
              <p className="text-[11px] text-slate-400">
                Simple 30-second decisions when automation needs your call — plus concurrent multi-episode intro, credits, and cast tools.
              </p>
            </div>
          </div>
          <button
            onClick={() => setOpen(false)}
            className="p-1.5 rounded-lg bg-[#191f33] hover:bg-[#232b45] text-slate-300 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Tabs */}
        <div className="px-5 pt-2.5 border-b border-[#20273f] bg-[#0d111d] flex items-center gap-2">
          <button
            onClick={() => setTab('inbox')}
            className={`px-3.5 py-2 text-xs font-medium rounded-t-lg border-b-2 transition-colors cursor-pointer ${
              tab === 'inbox'
                ? 'border-cyan-400 text-white bg-[#141a2c]'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            }`}
          >
            1. Decision Cards ({counts.open_total})
          </button>
          <button
            onClick={() => setTab('series')}
            className={`px-3.5 py-2 text-xs font-medium rounded-t-lg border-b-2 transition-colors cursor-pointer ${
              tab === 'series'
                ? 'border-violet-400 text-white bg-[#141a2c]'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            }`}
          >
            2. Series Pool ({seriesPool?.linked_episode_count || 1} Ep) · Master Intro · Self-Improvement
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {tab === 'inbox' ? (
            items.length === 0 ? (
              <div className="rounded-xl bg-[#14192b] border border-[#26304f] p-8 text-center space-y-2">
                <CheckCircle2 className="w-8 h-8 text-emerald-400 mx-auto" />
                <div className="text-sm font-medium text-white">All Clear — Zero Decisions Blocking Automation</div>
                <p className="text-xs text-slate-400 max-w-md mx-auto">
                  Local quality checks and Frontier rescues have handled everything so far. Any stubborn shot or brand-new character that needs your call will appear right here as a 1-sentence card.
                </p>
              </div>
            ) : (
              items.map((item) => {
                const isAction = item.severity === 'action_needed'
                const defaultSuggested = item.payload?.suggested_character_name
                  ? `${item.payload.suggested_character_name} — ${item.payload.suggested_form_name || 'Primary Mode'}`
                  : ''
                return (
                  <div
                    key={item.id}
                    className={`rounded-xl border p-4 space-y-3 ${
                      isAction
                        ? 'bg-[#151b2e] border-amber-500/40 shadow-lg shadow-amber-950/10'
                        : 'bg-[#131829] border-[#263152]'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="flex items-center gap-2">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-semibold uppercase tracking-wide ${
                            isAction
                              ? 'bg-amber-500/20 text-amber-200 border border-amber-400/40'
                              : 'bg-cyan-500/15 text-cyan-200 border border-cyan-400/30'
                          }`}
                        >
                          {isAction ? 'Needs Your Call' : 'Auto-Completed FYI'}
                        </span>
                        <h3 className="text-sm font-semibold text-white">{item.headline}</h3>
                      </div>
                      <button
                        onClick={() => handleDismiss(item.id)}
                        disabled={Boolean(busyId)}
                        className="text-[11px] text-slate-400 hover:text-slate-200 cursor-pointer"
                      >
                        Dismiss
                      </button>
                    </div>

                    {/* Visual Previews */}
                    {item.thumbs.length > 0 && (
                      <div className="grid grid-cols-3 gap-2.5">
                        {item.thumbs.slice(0, 3).map((th, idx) => (
                          <div
                            key={idx}
                            className="rounded-lg overflow-hidden bg-[#0c0f1a] border border-[#252e4c]"
                          >
                            {th.kind === 'video' ? (
                              <video
                                src={th.url}
                                controls
                                loop
                                muted
                                className="w-full h-28 object-contain bg-black"
                              />
                            ) : (
                              <img
                                src={th.url}
                                alt={th.label}
                                className="w-full h-28 object-contain bg-black"
                              />
                            )}
                            <div className="px-2 py-1 text-[10px] text-slate-300 bg-[#101525] truncate">
                              {th.label}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* 1-Sentence Plain-English Summary */}
                    <p className="text-xs text-slate-200 leading-relaxed">{item.what_needed}</p>

                    {/* Optional quick character name / form selector */}
                    {item.category === 'new_character_id' && (
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 pt-1">
                        <div>
                          <label className="block text-[10px] text-slate-400 mb-1">
                            Character &amp; Look Name (editable)
                          </label>
                          <input
                            type="text"
                            value={customNames[item.id] ?? defaultSuggested}
                            onChange={(e) =>
                              setCustomNames((prev) => ({ ...prev, [item.id]: e.target.value }))
                            }
                            placeholder="e.g. Skydrake — Alternate (1)"
                            className="w-full px-2.5 py-1.5 rounded-lg bg-[#0d111d] border border-[#2b3556] text-xs text-white"
                          />
                        </div>
                        {allForms.length > 0 && (
                          <div>
                            <label className="block text-[10px] text-slate-400 mb-1">
                              Or Existing Character (if matching existing)
                            </label>
                            <select
                              value={mergeFormPick[item.id] || allForms[0]?.id || ''}
                              onChange={(e) =>
                                setMergeFormPick((prev) => ({ ...prev, [item.id]: e.target.value }))
                              }
                              className="w-full px-2.5 py-1.5 rounded-lg bg-[#0d111d] border border-[#2b3556] text-xs text-white"
                            >
                              {allForms.map((f) => (
                                <option key={f.id} value={f.id}>
                                  {f.label}
                                </option>
                              ))}
                            </select>
                          </div>
                        )}
                      </div>
                    )}

                    {/* Options */}
                    <div className="flex flex-wrap items-center gap-2 pt-1">
                      {item.options.map((opt) => {
                        const isBusy = busyId === `${item.id}:${opt.id}`
                        return (
                          <button
                            key={opt.id}
                            onClick={() => handleResolve(item, opt.id)}
                            disabled={Boolean(busyId)}
                            className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer ${
                              opt.recommended
                                ? 'bg-emerald-600 hover:bg-emerald-500 text-white shadow'
                                : 'bg-[#1d253d] hover:bg-[#273152] text-slate-200 border border-[#323f66]'
                            }`}
                          >
                            {isBusy && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                            <span>{opt.label}</span>
                          </button>
                        )
                      })}
                      {item.form_id && (
                        <button
                          onClick={() => {
                            setOpen(false)
                            setSheetStudioFormId(item.form_id)
                          }}
                          className="px-3 py-1.5 rounded-lg text-xs text-violet-200 bg-violet-500/15 hover:bg-violet-500/25 border border-violet-500/30 cursor-pointer"
                        >
                          Open in Character Sheet Studio
                        </button>
                      )}
                    </div>

                    {/* What Happens Next */}
                    {item.what_happens_next && (
                      <div className="text-[11px] text-slate-400 pt-0.5">
                        <strong className="text-slate-300">Next:</strong> {item.what_happens_next}
                      </div>
                    )}
                  </div>
                )
              })
            )
          ) : (
            <div className="space-y-4">
              {/* Section 1: Linked Concurrent Multi-Episode Series Pool */}
              <div className="rounded-xl bg-[#14192b] border border-[#273150] p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h3 className="text-xs font-semibold text-white flex items-center gap-2">
                      <Layers className="w-3.5 h-3.5 text-cyan-400" />
                      <span>
                        Concurrent Series Pool: {seriesPool?.series_name || project.series_name || 'Default Series'}
                      </span>
                    </h3>
                    <p className="text-[11px] text-slate-400 mt-0.5">
                      Episodes in the same series automatically share Character Turnaround Sheets, cross-episode Auto-Scout shots, and full-scene Intro parent cuts.
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      onClick={handleRunIntake}
                      disabled={runningIntake}
                      className="px-3 py-1.5 rounded-lg bg-cyan-600/20 hover:bg-cyan-600/35 text-cyan-100 border border-cyan-500/40 text-xs font-medium flex items-center gap-1.5 cursor-pointer"
                    >
                      {runningIntake ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
                      <span>Run Intake & Credits Detector</span>
                    </button>
                    <button
                      onClick={handleRunRecursiveCast}
                      disabled={runningCastLoop}
                      className="px-3 py-1.5 rounded-lg bg-violet-600 hover:bg-violet-500 text-white text-xs font-medium flex items-center gap-1.5 cursor-pointer"
                    >
                      {runningCastLoop ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Wand2 className="w-3.5 h-3.5" />}
                      <span>3-Pass Web Cast Discovery</span>
                    </button>
                  </div>
                </div>

                {/* 6-Stage Autonomous Cast Sheet Builder */}
                <div className="p-3 rounded-lg bg-[#101526] border border-fuchsia-500/30 flex flex-wrap items-center justify-between gap-3">
                  <div className="min-w-0 flex-1">
                    <div className="text-xs font-semibold text-fuchsia-200 flex items-center gap-1.5">
                      <Sparkles className="w-3.5 h-3.5 text-fuchsia-400" />
                      <span>Autonomous Cast Sheet Builder (6-Stage QA Loop)</span>
                    </div>
                    <p className="text-[11px] text-slate-400 mt-0.5">
                      Captures & cleans missing Source Bank crops → generates missing Heroes via Frontier → builds local Cohesive Multi-Angle views → evaluates accuracy → runs Frontier fix/redo on failures → auto-accepts or escalates stubborn angles to Inbox.
                    </p>
                    <div className="flex flex-wrap items-center gap-3 mt-2 text-[11px] text-slate-300">
                      <label className="flex items-center gap-1.5">
                        <span className="text-slate-400">Scope:</span>
                        <select
                          value={buildScope}
                          onChange={(e) => setBuildScope(e.target.value as 'single' | 'characters' | 'all')}
                          className="px-2 py-0.5 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-white"
                        >
                          <option value="single">Single Character Form</option>
                          <option value="characters">All Characters (Skip Ships/Bases)</option>
                          <option value="all">All Entities (Include Ships/Bases)</option>
                        </select>
                      </label>
                      {buildScope === 'single' && (
                        <label className="flex items-center gap-1.5">
                          <span className="text-slate-400">Character:</span>
                          <select
                            value={selectedBuildFormId}
                            onChange={(e) => setSelectedBuildFormId(e.target.value)}
                            className="px-2 py-0.5 rounded bg-[#0c0f18] border border-fuchsia-500/40 text-[11px] text-white max-w-[260px]"
                          >
                            {characterOnlyForms.map((f) => (
                              <option key={f.id} value={f.id}>
                                {f.label} (Src {f.srcCount} · Tgt {f.tgtCount})
                              </option>
                            ))}
                            {allForms
                              .filter((f) => f.entityCategory !== 'character')
                              .map((f) => (
                                <option key={f.id} value={f.id}>
                                  [{f.entityCategory}] {f.label} (Src {f.srcCount} · Tgt {f.tgtCount})
                                </option>
                              ))}
                          </select>
                        </label>
                      )}
                      <label className="flex items-center gap-1.5">
                        <span className="text-slate-400">Local Views:</span>
                        <select
                          value={localViewModel}
                          onChange={(e) => setLocalViewModel(e.target.value as 'flux2_dev' | 'qwen_edit_2511')}
                          className="px-2 py-0.5 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-white"
                        >
                          <option value="flux2_dev">FLUX.2 [dev] (Default)</option>
                          <option value="qwen_edit_2511">Qwen-Edit-2511</option>
                        </select>
                      </label>
                      <label className="flex items-center gap-1.5">
                        <span className="text-slate-400">Local QA Tournament:</span>
                        <select
                          value={localTournamentN}
                          onChange={(e) => setLocalTournamentN(Number(e.target.value))}
                          className="px-2 py-0.5 rounded bg-[#0c0f18] border border-[#2a314a] text-[11px] text-white"
                        >
                          <option value={2}>Best of 2 (Recommended)</option>
                          <option value={3}>Best of 3 (Strictest)</option>
                          <option value={1}>Single Pass (Fast)</option>
                        </select>
                      </label>
                    </div>
                    <div className="flex flex-wrap items-center gap-4 mt-1.5 text-[11px] text-slate-300">
                      <label className="flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={allowFrontierBuild}
                          onChange={(e) => setAllowFrontierBuild(e.target.checked)}
                          className="accent-fuchsia-500"
                        />
                        <span>Use Frontier (Nano Banana) for missing Heroes & failed-view repairs</span>
                      </label>
                      <label className="flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={evalExistingBuild}
                          onChange={(e) => setEvalExistingBuild(e.target.checked)}
                          className="accent-fuchsia-500"
                        />
                        <span>Also re-evaluate existing views</span>
                      </label>
                    </div>
                  </div>
                  <button
                    onClick={handleAutoBuildCastSheets}
                    disabled={buildingCastSheets || (buildScope === 'single' && !selectedBuildFormId)}
                    className="px-3.5 py-2 rounded-lg bg-gradient-to-r from-fuchsia-600 to-violet-600 hover:from-fuchsia-500 hover:to-violet-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow-md shadow-fuchsia-950/40 cursor-pointer disabled:opacity-50 shrink-0"
                  >
                    {buildingCastSheets ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
                    <span>
                      {buildScope === 'single'
                        ? 'Auto-Build Selected Character'
                        : buildScope === 'characters'
                          ? 'Auto-Build Characters Only'
                          : 'Auto-Build All Entities'}
                    </span>
                  </button>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                  {(seriesPool?.episodes || []).map((ep) => (
                    <div
                      key={ep.project_id}
                      onClick={() => {
                        if (!ep.is_current) {
                          selectProject(ep.project_id)
                        }
                      }}
                      className={`p-3 rounded-lg border flex items-center justify-between gap-3 ${
                        ep.is_current
                          ? 'bg-violet-950/35 border-violet-500/50'
                          : 'bg-[#0e1322] border-[#242e4c] hover:border-violet-500/40 cursor-pointer'
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-white truncate flex items-center gap-1.5">
                          {ep.episode_code && (
                            <span className="px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-200 border border-cyan-400/30 text-[10px]">
                              {ep.episode_code}
                            </span>
                          )}
                          <span className="truncate">{ep.name}</span>
                        </div>
                        <div className="text-[11px] text-slate-400 mt-1">
                          {ep.videos_done}/{ep.chunk_count} clips · {ep.credits_chunks} credits passthrough ·{' '}
                          {ep.reused_intro_chunks} intro reused
                        </div>
                      </div>
                      {ep.is_current ? (
                        <span className="text-[10px] px-2 py-0.5 rounded bg-violet-500/20 text-violet-200 shrink-0">
                          Active
                        </span>
                      ) : (
                        <span className="text-[10px] text-cyan-300 shrink-0">Switch →</span>
                      )}
                    </div>
                  ))}
                </div>
              </div>

              {/* Section 2: Reusable Season Master Intro Vault */}
              <div className="rounded-xl bg-[#14192b] border border-[#273150] p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h3 className="text-xs font-semibold text-white flex items-center gap-2">
                      <Film className="w-3.5 h-3.5 text-emerald-400" />
                      <span>Reusable Season Master Intro Vault</span>
                    </h3>
                    <p className="text-[11px] text-slate-400 mt-0.5">
                      Publish Episode 1/2&apos;s finished intro once as a standalone master MP4, then automatically splice it into Episodes 2–26 at $0 GPU cost.
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      onClick={handlePublishMasterIntro}
                      disabled={publishingIntro}
                      className="px-3 py-1.5 rounded-lg bg-emerald-600/20 hover:bg-emerald-600/35 text-emerald-100 border border-emerald-500/40 text-xs font-medium flex items-center gap-1.5 cursor-pointer"
                    >
                      {publishingIntro ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
                      <span>Publish Selected Chunks ({selectedChunkIds.length}) as Season Master</span>
                    </button>
                  </div>
                </div>

                {(seriesPool?.master_intros || []).length === 0 ? (
                  <div className="text-xs text-slate-400 bg-[#0e1322] border border-[#222b46] rounded-lg p-3">
                    No Season Master Intro published yet. Select your rendered opening intro chunks (e.g. #0000–#0034) on the timeline and click <strong>Publish Selected Chunks as Season Master</strong>.
                  </div>
                ) : (
                  <div className="space-y-2">
                    {(seriesPool?.master_intros || []).map((intr) => (
                      <div
                        key={intr.id}
                        className="p-3 rounded-lg bg-[#0e1322] border border-[#242e4c] flex flex-wrap items-center justify-between gap-3"
                      >
                        <div>
                          <div className="text-xs font-medium text-white flex items-center gap-2">
                            <span>{intr.name}</span>
                            <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-200 border border-emerald-500/30">
                              {intr.duration_sec.toFixed(1)}s · {intr.frame_count}f
                            </span>
                          </div>
                          <div className="text-[10px] text-slate-400 mt-0.5 truncate max-w-lg">
                            {intr.file_path}
                          </div>
                        </div>
                        <div className="flex items-center gap-2">
                          <a
                            href={`/api/v1/media/series-intros/${intr.id}`}
                            target="_blank"
                            rel="noreferrer"
                            className="px-2.5 py-1 rounded bg-[#1b233a] hover:bg-[#253050] text-slate-200 text-xs flex items-center gap-1"
                          >
                            <Play className="w-3 h-3" />
                            Preview MP4
                          </a>
                          <button
                            onClick={() => handleApplyMasterIntro(intr.id)}
                            disabled={applyingIntro}
                            className="px-3 py-1 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center gap-1 cursor-pointer"
                          >
                            {applyingIntro && <Loader2 className="w-3 h-3 animate-spin" />}
                            <span>Match & Splice Into Current Episode</span>
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Section 3: Closed-Loop Local Self-Improvement Flywheel */}
              {flywheel && (
                <div className="rounded-xl bg-[#14192b] border border-[#273150] p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <h3 className="text-xs font-semibold text-white flex items-center gap-2">
                        <Sparkles className="w-3.5 h-3.5 text-fuchsia-400" />
                        <span>Recursive Local Self-Improvement Flywheel</span>
                      </h3>
                      <p className="text-[11px] text-slate-400 mt-0.5">
                        Approved Heroes and Frontier-rescued keyframes are automatically banked to distill Character & Style LoRAs during idle GPU hours.
                      </p>
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      <div className="text-xs text-fuchsia-200 bg-fuchsia-950/40 border border-fuchsia-500/30 px-2.5 py-1 rounded-lg">
                        {flywheel.series_target_views_count ?? flywheel.character_pairs} Target Views · {flywheel.taste_lessons_count ?? 0} Taste Rules · {flywheel.preference_pairs_count ?? 0} DPO Pairs
                      </div>
                      {flywheel.splat_capabilities?.has_render_splat && (
                        <span className="text-[10px] px-2 py-1 rounded-lg bg-cyan-950/40 text-cyan-200 border border-cyan-500/30">
                          3D Splat Ready
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Tier 4 Action Bar: Series Style LoRA + DPO Export */}
                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    <button
                      onClick={async () => {
                        setBuildingSeriesLora(true)
                        try {
                          const res = await api.prepareSeriesStyleLora(project.id, 'flux2_dev')
                          if (res.prepared) {
                            pushToast('success', `Built character-only Series Style LoRA bundle (${res.image_count} views, trigger: ${res.trigger_word})!`)
                            const nextFw = await api.getSelfImprovementStatus(project.id)
                            setFlywheel(nextFw)
                          } else {
                            pushToast('info', res.reason || 'Not enough views yet.')
                          }
                        } catch (err: any) {
                          pushToast('error', err.message)
                        } finally {
                          setBuildingSeriesLora(false)
                        }
                      }}
                      disabled={buildingSeriesLora}
                      className="px-3 py-1.5 rounded-lg bg-fuchsia-600/25 hover:bg-fuchsia-600/40 text-fuchsia-100 border border-fuchsia-500/40 text-xs font-medium cursor-pointer"
                    >
                      {buildingSeriesLora ? 'Building Bundle...' : 'Build Series Style LoRA Dataset'}
                    </button>
                    <button
                      onClick={async () => {
                        setTrainingSeriesLora(true)
                        try {
                          const res = await api.trainSeriesStyleLora(project.id, 'flux2_dev', 1200)
                          if (res.queued) {
                            pushToast('success', `Queued Series Style LoRA training (${res.image_count} character views) — will auto-activate into FLUX.2 when done!`)
                            await refreshActiveProjectData()
                          } else {
                            pushToast('info', res.reason || 'Could not queue Series Style LoRA training.')
                          }
                        } catch (err: any) {
                          pushToast('error', err.message)
                        } finally {
                          setTrainingSeriesLora(false)
                        }
                      }}
                      disabled={trainingSeriesLora}
                      className="px-3 py-1.5 rounded-lg bg-gradient-to-r from-fuchsia-600 to-cyan-600 hover:from-fuchsia-500 hover:to-cyan-500 text-white text-xs font-semibold cursor-pointer disabled:opacity-50"
                    >
                      {trainingSeriesLora ? 'Queueing...' : 'Train & Auto-Activate Style LoRA'}
                    </button>
                    <button
                      onClick={async () => {
                        setExportingDpo(true)
                        try {
                          const res = await api.exportDpoPairs(project.id)
                          pushToast('success', `Exported ${res.pair_count} DPO preference pair(s) to ${res.jsonl_path}`)
                        } catch (err: any) {
                          pushToast('error', err.message)
                        } finally {
                          setExportingDpo(false)
                        }
                      }}
                      disabled={exportingDpo}
                      className="px-3 py-1.5 rounded-lg bg-violet-600/20 hover:bg-violet-600/35 text-violet-100 border border-violet-500/35 text-xs font-medium cursor-pointer"
                    >
                      {exportingDpo ? 'Exporting...' : `Export DPO Pairs (${flywheel.preference_pairs_count ?? 0})`}
                    </button>
                    <button
                      onClick={async () => {
                        const next = !showTrainingPairs
                        setShowTrainingPairs(next)
                        if (next) {
                          setLoadingPairs(true)
                          try {
                            const res = await api.listTrainingPairs(project.id, 200)
                            setTrainingPairs(res.items || [])
                          } catch (err: any) {
                            pushToast('error', err.message)
                          } finally {
                            setLoadingPairs(false)
                          }
                        }
                      }}
                      className="px-3 py-1.5 rounded-lg bg-cyan-600/20 hover:bg-cyan-600/35 text-cyan-100 border border-cyan-500/35 text-xs font-medium cursor-pointer"
                    >
                      {showTrainingPairs
                        ? 'Hide Training Pairs'
                        : `Review Training Pairs (${(flywheel as any).total_training_pairs ?? (flywheel as any).training_pairs_count ?? trainingPairs.length})`}
                    </button>
                    <button
                      onClick={async () => {
                        const next = !showLanPanel
                        setShowLanPanel(next)
                        if (next) {
                          try {
                            const [uRes, sRes, bRes] = await Promise.all([
                              api.listUsers(),
                              api.listProjectShares(project.id),
                              api.listBugReports(project.id),
                            ])
                            setLanUsers(uRes.users || [])
                            setProjectShares(sRes.shares || [])
                            setBugReports(bRes.items || [])
                          } catch (err: any) {
                            pushToast('error', err.message || 'Admin access required')
                          }
                        }
                      }}
                      className="px-3 py-1.5 rounded-lg bg-amber-600/20 hover:bg-amber-600/35 text-amber-100 border border-amber-500/35 text-xs font-medium cursor-pointer"
                    >
                      {showLanPanel ? 'Hide LAN Users & Bugs' : 'LAN Users, Sharing & Bug Reports'}
                    </button>
                  </div>

                  {showLanPanel && (
                    <div className="p-3 rounded-lg bg-[#0d111e] border border-amber-500/30 space-y-3 text-xs">
                      <div className="font-semibold text-amber-200">
                        LAN Multi-User Access (Local GPU Only by Default) &amp; Co-Director Sharing
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        <input
                          value={newUsername}
                          onChange={(e) => setNewUsername(e.target.value)}
                          placeholder="username"
                          className="px-2 py-1 rounded bg-[#14192a] border border-[#28324e] text-xs text-white w-28"
                        />
                        <input
                          type="password"
                          value={newPassword}
                          onChange={(e) => setNewPassword(e.target.value)}
                          placeholder="password"
                          className="px-2 py-1 rounded bg-[#14192a] border border-[#28324e] text-xs text-white w-28"
                        />
                        <input
                          value={newDisplayName}
                          onChange={(e) => setNewDisplayName(e.target.value)}
                          placeholder="Display name"
                          className="px-2 py-1 rounded bg-[#14192a] border border-[#28324e] text-xs text-white w-32"
                        />
                        <button
                          onClick={async () => {
                            if (!newUsername.trim() || newPassword.length < 4) {
                              pushToast('error', 'Username and 4+ char password required')
                              return
                            }
                            try {
                              await api.createUser({
                                username: newUsername.trim(),
                                password: newPassword,
                                display_name: newDisplayName.trim() || newUsername.trim(),
                                role: 'creator',
                                monthly_frontier_budget_usd: 0,
                              })
                              setNewUsername('')
                              setNewPassword('')
                              setNewDisplayName('')
                              const uRes = await api.listUsers()
                              setLanUsers(uRes.users || [])
                              pushToast('success', 'Created LAN user (Local GPU Only)')
                            } catch (err: any) {
                              pushToast('error', err.message)
                            }
                          }}
                          className="px-2.5 py-1 rounded bg-emerald-600/30 hover:bg-emerald-500/45 text-emerald-100 border border-emerald-500/40 cursor-pointer"
                        >
                          + Add LAN User
                        </button>
                      </div>

                      <div className="space-y-1">
                        {lanUsers.map((u) => {
                          const shared = projectShares.find((s) => s.user_id === u.id)
                          return (
                            <div
                              key={u.id}
                              className="flex items-center justify-between gap-2 px-2 py-1.5 rounded bg-[#14192a] border border-[#232c47] text-[11px]"
                            >
                              <div>
                                <span className="font-medium text-white">{u.display_name || u.username}</span>{' '}
                                <span className="text-slate-400 font-mono">@{u.username}</span>{' '}
                                <span className="px-1.5 py-0.2 rounded bg-slate-700/50 text-slate-300 text-[9px] uppercase">
                                  {u.role} · {Number(u.monthly_frontier_budget_usd || 0) > 0 ? `$${u.monthly_frontier_budget_usd}/mo` : 'Local GPU Only'}
                                </span>
                              </div>
                              {u.role !== 'admin' && (
                                <button
                                  onClick={async () => {
                                    if (shared) {
                                      await api.removeProjectShare(project.id, u.id)
                                    } else {
                                      await api.upsertProjectShare(project.id, u.id, 'co_director')
                                    }
                                    const sRes = await api.listProjectShares(project.id)
                                    setProjectShares(sRes.shares || [])
                                  }}
                                  className={`px-2 py-0.5 rounded text-[10px] border cursor-pointer ${
                                    shared
                                      ? 'bg-emerald-500/20 text-emerald-200 border-emerald-500/40'
                                      : 'bg-violet-500/20 text-violet-200 border-violet-500/40'
                                  }`}
                                >
                                  {shared ? 'Shared (Co-Director) ×' : 'Share This Project'}
                                </button>
                              )}
                            </div>
                          )
                        })}
                      </div>

                      <div className="pt-2 border-t border-[#232c47] space-y-1.5">
                        <div className="font-semibold text-amber-200 text-[11px]">
                          Per-Chunk Bug &amp; UX Feedback Reports ({bugReports.length})
                        </div>
                        {bugReports.length === 0 ? (
                          <div className="text-[11px] text-slate-400">
                            No bug/UX reports yet — Co-Directors can click Note → Report Videepo Bug on any Swimlane 3 tile.
                          </div>
                        ) : (
                          <div className="space-y-1.5 max-h-48 overflow-y-auto">
                            {bugReports.map((br) => (
                              <div
                                key={br.id}
                                className="p-2 rounded bg-[#14192a] border border-[#25304d] flex items-start justify-between gap-2 text-[11px]"
                              >
                                <div className="space-y-0.5">
                                  <div className="flex items-center gap-1.5 text-[10px]">
                                    <span className="px-1.5 py-0.2 rounded bg-amber-500/20 text-amber-200 uppercase font-semibold">
                                      {br.category}
                                    </span>
                                    {br.chunk_index != null && (
                                      <span className="font-mono text-cyan-200">
                                        #{String(br.chunk_index).padStart(4, '0')}
                                      </span>
                                    )}
                                    <span className="text-slate-400">by {br.author_name}</span>
                                    <span className="text-slate-500">({br.status})</span>
                                  </div>
                                  <div className="text-slate-200">{br.note}</div>
                                </div>
                                {br.status === 'open' && (
                                  <button
                                    onClick={async () => {
                                      await api.patchBugReport(br.id, { status: 'resolved' })
                                      const bRes = await api.listBugReports(project.id)
                                      setBugReports(bRes.items || [])
                                    }}
                                    className="px-2 py-0.5 rounded bg-emerald-600/25 hover:bg-emerald-500/40 text-emerald-200 text-[10px] shrink-0 cursor-pointer"
                                  >
                                    Resolve
                                  </button>
                                )}
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  )}

                  {showTrainingPairs && (
                    <div className="p-3 rounded-lg bg-[#0d111e] border border-cyan-500/30 space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5 text-[11px]">
                          <span className="font-semibold text-cyan-200">
                            Proposed Training Pairs ({trainingPairs.filter((p) => pairFilter === 'all' || p.pair_kind === pairFilter).length})
                          </span>
                          {(['all', 'keyframe', 'character_view'] as const).map((f) => (
                            <button
                              key={f}
                              onClick={() => setPairFilter(f)}
                              className={`px-2 py-0.5 rounded text-[10px] border cursor-pointer ${
                                pairFilter === f
                                  ? 'bg-cyan-500/25 text-cyan-100 border-cyan-400/60'
                                  : 'bg-[#151b2e] text-slate-300 border-[#28324e]'
                              }`}
                            >
                              {f === 'all' ? 'All' : f === 'keyframe' ? 'Keyframes' : 'Char Views'}
                            </button>
                          ))}
                        </div>
                        <button
                          onClick={async () => {
                            const res = await api.pruneTrainingPairs(project.id)
                            pushToast('info', `Pruned ${res.pruned} stale pair(s); ${res.remaining} remaining.`)
                            const refreshed = await api.listTrainingPairs(project.id, 200)
                            setTrainingPairs(refreshed.items || [])
                            const nextFw = await api.getSelfImprovementStatus(project.id)
                            setFlywheel(nextFw)
                          }}
                          className="px-2 py-0.5 rounded bg-amber-500/20 hover:bg-amber-500/35 text-amber-200 border border-amber-500/35 text-[10px] cursor-pointer"
                        >
                          Prune Stale
                        </button>
                      </div>
                      {loadingPairs ? (
                        <div className="text-xs text-slate-400 py-4 text-center">Loading training pairs...</div>
                      ) : (
                        <div className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-5 gap-2 max-h-72 overflow-y-auto pr-1">
                          {trainingPairs
                            .filter((p) => pairFilter === 'all' || p.pair_kind === pairFilter)
                            .map((tp) => (
                              <div
                                key={tp.id}
                                className="rounded-lg bg-[#14192a] border border-[#26304c] overflow-hidden flex flex-col"
                              >
                                <div className="relative aspect-[4/3] bg-black">
                                  {tp.target_url ? (
                                    <img
                                      src={tp.target_url}
                                      alt={tp.pair_kind}
                                      loading="lazy"
                                      className="w-full h-full object-cover"
                                    />
                                  ) : (
                                    <div className="w-full h-full flex items-center justify-center text-[10px] text-rose-300">
                                      Missing
                                    </div>
                                  )}
                                  <button
                                    title="Remove from training dataset"
                                    onClick={async () => {
                                      await api.deleteTrainingPair(tp.id)
                                      setTrainingPairs((prev) => prev.filter((x) => x.id !== tp.id))
                                      const nextFw = await api.getSelfImprovementStatus(project.id)
                                      setFlywheel(nextFw)
                                    }}
                                    className="absolute top-1 right-1 px-1.5 py-0.5 rounded bg-black/75 hover:bg-rose-600 text-[10px] text-white cursor-pointer"
                                  >
                                    ×
                                  </button>
                                </div>
                                <div className="p-1 text-[9px] text-slate-300 space-y-0.5">
                                  <div className="flex items-center justify-between gap-1 font-mono">
                                    <span className="truncate text-cyan-200">
                                      {tp.chunk_index != null ? `#${String(tp.chunk_index).padStart(4, '0')}` : tp.view_angle || tp.pair_kind}
                                    </span>
                                    <span className="text-emerald-300">{tp.quality_score}</span>
                                  </div>
                                  <div className="truncate text-slate-400" title={tp.caption}>
                                    {tp.origin_model}
                                  </div>
                                </div>
                              </div>
                            ))}
                        </div>
                      )}
                    </div>
                  )}

                  {/* Tier 1 Taste Memory Rules */}
                  {(flywheel.taste_lessons || []).length > 0 && (
                    <div className="space-y-1.5 pt-1">
                      <div className="text-[11px] font-semibold text-slate-300">
                        Active Taste Memory Rules (Auto-Injected into Local Prompts &amp; VLM Judge)
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {(flywheel.taste_lessons || []).map((tl) => (
                          <span
                            key={tl.id}
                            title={`Avoid: ${tl.negative_rule}`}
                            className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded bg-[#0e1322] border border-rose-500/30 text-[10px] text-rose-200"
                          >
                            <span>
                              [{tl.form_type || 'all'}/{tl.view_angle || 'all'}] {tl.reason_tag.replace(/_/g, ' ')} ×{tl.weight}
                            </span>
                            <button
                              onClick={async () => {
                                await api.deleteTasteLesson(tl.id)
                                const nextFw = await api.getSelfImprovementStatus(project.id)
                                setFlywheel(nextFw)
                              }}
                              className="text-slate-400 hover:text-white cursor-pointer"
                              title="Remove taste rule"
                            >
                              ✕
                            </button>
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {flywheel.forms.length > 0 && (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                      {flywheel.forms.slice(0, 6).map((f) => (
                        <div
                          key={f.form_id}
                          className="p-2.5 rounded-lg bg-[#0e1322] border border-[#232d4b] flex items-center justify-between gap-2"
                        >
                          <div className="min-w-0">
                            <div className="text-xs font-medium text-white truncate">
                              {f.character_name} — {f.form_name}
                            </div>
                            <div className="text-[10px] text-slate-400">
                              {f.target_view_count} target views ({f.distinct_angles} angles){' '}
                              {f.has_flux_lora ? '· FLUX LoRA Active' : f.ready_for_distillation ? '· Ready to Distill' : ''}
                            </div>
                          </div>
                          {f.ready_for_distillation && !f.has_flux_lora && (
                            <button
                              onClick={() => handleDistillLora(f.form_id)}
                              disabled={Boolean(distillingFormId)}
                              className="px-2.5 py-1 rounded bg-fuchsia-600/25 hover:bg-fuchsia-600/40 text-fuchsia-100 border border-fuchsia-500/40 text-[11px] shrink-0 cursor-pointer"
                            >
                              {distillingFormId === f.form_id ? 'Preparing...' : 'Distill LoRA'}
                            </button>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
