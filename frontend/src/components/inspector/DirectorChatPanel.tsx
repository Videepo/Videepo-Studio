import { useEffect, useRef, useState } from 'react'
import {
  BookOpen,
  BookmarkPlus,
  Check,
  Crosshair,
  Film,
  Image as ImageIcon,
  Layers,
  Loader2,
  MessageSquare,
  Palette,
  RefreshCw,
  Rocket,
  Scissors,
  Send,
  Sliders,
  Sparkles,
  Trash2,
  Undo2,
  X,
} from 'lucide-react'
import { api, mediaUrl, type DirectorChatAction, type DirectorChatMessage, type SeriesLesson } from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'
import type { Chunk, Project } from '../../types/videepo'
import { ChunkSplitPreviewModal } from '../lanes/ChunkSplitPreviewModal'
import { CampaignBanner } from './CampaignBanner'

interface DirectorChatPanelProps {
  project: Project
}

export function DirectorVisualBadge({ visuals }: { visuals: DirectorChatMessage['visual_context'] }) {
  if (!visuals) return null // Older replies do not record attachments.
  const names = { source: 'Source', keyframe: 'KF', clip_strip: 'Clip Strip' }
  const labels: string[] = visuals.flatMap((kind) => kind === 'sheet' ? [] : [names[kind]])
  const sheets = visuals.filter((kind) => kind === 'sheet').length
  if (sheets) labels.push(`${sheets} Style Sheet${sheets === 1 ? '' : 's'}`)
  return (
    <div className="mb-1.5 flex items-center gap-1 text-[10px] font-medium text-cyan-200" title="Sent to Director for this reply">
      <ImageIcon className="w-3 h-3 shrink-0" />
      <span>{labels.join(' + ') || 'Text only'}</span>
    </div>
  )
}

export function requiresDirectApply(action: Pick<DirectorChatAction, 'type' | 'local_fallback'>) {
  return (
    action.local_fallback ||
    [
      'save_series_lesson',
      'flag_split_review',
      'open_split_preview',
      'split_chunk',
      'merge_adjacent_chunks',
      'shift_chunk_boundary',
      'pick_keyframe',
      'rebuild_character_sheet',
      'queue_batch_keyframes',
      'queue_batch_videos',
      'launch_dojo_ab',
      'graduate_dojo_winner',
      'plan_director_campaign',
    ].includes(action.type)
  )
}

export function DirectorChatPanel({ project }: DirectorChatPanelProps) {
  const chunks = useVideepoStore((s) => s.chunks)
  const jobs = useVideepoStore((s) => s.jobs)
  const inspector = useVideepoStore((s) => s.inspector)
  const setInspector = useVideepoStore((s) => s.setInspector)
  const selectedChunkIds = useVideepoStore((s) => s.selectedChunkIds)
  const setSelectedChunkIds = useVideepoStore((s) => s.setSelectedChunkIds)
  const replaceChunk = useVideepoStore((s) => s.replaceChunk)
  const bumpKeyframeCache = useVideepoStore((s) => s.bumpKeyframeCache)
  const upsertJobs = useVideepoStore((s) => s.upsertJobs)
  const refreshActiveProjectData = useVideepoStore((s) => s.refreshActiveProjectData)
  const pushToast = useVideepoStore((s) => s.pushToast)
  const currentUser = useVideepoStore((s) => s.currentUser)
  const canUseFrontier = !currentUser || currentUser.role === 'admin' || Boolean((currentUser as any).can_use_frontier)

  const [messages, setMessages] = useState<DirectorChatMessage[]>([])
  const [loading, setLoading] = useState(false)
  const [sending, setSending] = useState(false)
  const [input, setInput] = useState('')
  const [includeFrame, setIncludeFrame] = useState(true)
  const [includeSheets, setIncludeSheets] = useState(true)
  const [engineMode, setEngineMode] = useState<'auto' | 'local' | 'frontier'>(() => {
    try {
      const saved = window.localStorage.getItem('videepo_director_chat_engine')
      if (saved === 'local' || saved === 'frontier' || saved === 'auto') return saved
    } catch {}
    return 'auto'
  })
  const [busyActionKey, setBusyActionKey] = useState<string | null>(null)
  const [autoChainMsgId, setAutoChainMsgId] = useState<string | null>(null)
  const [splitPreview, setSplitPreview] = useState<{ chunk: Chunk; frame?: number | null } | null>(null)
  const [playbookOpen, setPlaybookOpen] = useState(false)
  const [seriesLessons, setSeriesLessons] = useState<SeriesLesson[]>([])
  const [harnessSkills, setHarnessSkills] = useState<{ id: string; title: string; tags: string[]; priority: number }[]>([])
  const [seriesNameLabel, setSeriesNameLabel] = useState<string>(project.series_name || project.name)
  const [distillingMsgId, setDistillingMsgId] = useState<string | null>(null)
  const [savedMsgIds, setSavedMsgIds] = useState<Record<string, boolean>>({})
  const [auditState, setAuditState] = useState<Awaited<ReturnType<typeof api.getAuditStatus>> | null>(null)
  const [savingProposalIdx, setSavingProposalIdx] = useState<number | null>(null)
  const [campaignRefreshToken, setCampaignRefreshToken] = useState(0)

  const handleEngineMode = (mode: 'auto' | 'local' | 'frontier') => {
    setEngineMode(mode)
    try {
      window.localStorage.setItem('videepo_director_chat_engine', mode)
    } catch {}
  }

  const scrollRef = useRef<HTMLDivElement | null>(null)

  // Resolve currently focused chunk from inspector or single selection
  const activeChunkId =
    inspector.kind === 'output_chunk' || inspector.kind === 'source_chunk'
      ? inspector.chunkId
      : selectedChunkIds.length === 1
        ? selectedChunkIds[0]
        : null
  const activeChunk = activeChunkId ? chunks.find((c) => c.id === activeChunkId) || null : null

  const activeKf = activeChunk
    ? activeChunk.keyframe_takes.find((t) => t.is_active) || null
    : null
  const contextThumbUrl = activeChunk
    ? activeKf
      ? mediaUrl.keyframeTake(activeKf.id)
      : mediaUrl.chunkKeyframe(activeChunk.id)
    : null

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    api
      .listDirectorChatMessages(project.id)
      .then((res) => {
        if (!cancelled) setMessages(res.messages || [])
      })
      .catch((err) => {
        if (!cancelled) pushToast('error', err?.message || 'Failed to load Director Chat')
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    api
      .listSeriesLessons(project.id)
      .then((res) => {
        if (!cancelled) {
          setSeriesLessons(res.lessons || [])
          setHarnessSkills(res.harness_skills || [])
          if (res.series_name) setSeriesNameLabel(res.series_name)
        }
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
  }, [project.id, pushToast])

  useEffect(() => {
    if (!playbookOpen) return
    let cancelled = false
    const poll = () => {
      api
        .getAuditStatus(project.id)
        .then((st) => {
          if (!cancelled) setAuditState(st)
        })
        .catch(() => {})
    }
    poll()
    const timer = window.setInterval(poll, 3500)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [playbookOpen, project.id])

  const handleStartPlaybookScout = async () => {
    try {
      const res = await api.startPlaybookScout(project.id, { use_frontier_synthesis: canUseFrontier, auto_save: false })
      setAuditState((prev) => ({ playbook_scout: res.state, render_audit: prev?.render_audit ?? null }))
      pushToast('info', 'Started Pass 1 Source-Clip Playbook Scout on local vLLM ($0)')
    } catch (err: any) {
      pushToast('error', err?.message || 'Failed to start Playbook Scout')
    }
  }

  const handleStartRenderAudit = async () => {
    try {
      const res = await api.startRenderAudit(project.id, {
        min_stage1_severity: 5,
        max_stage2_candidates: 25,
        use_frontier_stage2: canUseFrontier,
      })
      setAuditState((prev) => ({ playbook_scout: prev?.playbook_scout ?? null, render_audit: res.state }))
      pushToast('info', 'Started Pass 2 Calibrated Render Audit (Local Stage 1 + Frontier Stage 2)')
    } catch (err: any) {
      pushToast('error', err?.message || 'Failed to start Render Audit')
    }
  }

  const handleSaveProposedLesson = async (
    idx: number,
    ls: { title: string; category: SeriesLesson['category']; tags: string[]; lesson_text: string },
  ) => {
    setSavingProposalIdx(idx)
    try {
      const res = await api.createSeriesLesson(project.id, ls)
      setSeriesLessons((prev) => [res.lesson, ...prev])
      pushToast('success', `Saved to ${seriesNameLabel} Playbook: "${ls.title}"`)
    } catch (err: any) {
      pushToast('error', err?.message || 'Failed to save lesson')
    } finally {
      setSavingProposalIdx(null)
    }
  }

  const handleDistillLesson = async (msg: DirectorChatMessage) => {
    if (distillingMsgId) return
    setDistillingMsgId(msg.id)
    try {
      const res = await api.distillSeriesLesson(project.id, {
        message_id: msg.id,
        chunk_id: msg.chunk_id || activeChunk?.id || null,
      })
      setSeriesLessons((prev) => [res.lesson, ...prev])
      setSavedMsgIds((prev) => ({ ...prev, [msg.id]: true }))
      pushToast('success', `Saved to ${seriesNameLabel} Playbook: "${res.lesson.title}"`)
    } catch (err: any) {
      pushToast('error', err?.message || 'Failed to distill Series Lesson')
    } finally {
      setDistillingMsgId(null)
    }
  }

  const handleDeleteLesson = async (lessonId: string) => {
    try {
      await api.deleteSeriesLesson(project.id, lessonId)
      setSeriesLessons((prev) => prev.filter((l) => l.id !== lessonId))
      pushToast('info', 'Removed lesson from Series Playbook')
    } catch (err: any) {
      pushToast('error', err?.message || 'Failed to delete lesson')
    }
  }

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight
    }
  }, [messages.length, sending])

  const handleSend = async (overrideText?: string) => {
    const text = (overrideText ?? input).trim()
    if (!text || sending) return
    if (!overrideText) setInput('')
    setSending(true)
    try {
      const res = await api.sendDirectorChatMessage(project.id, {
        message: text,
        chunk_id: activeChunk?.id || null,
        selected_chunk_ids: selectedChunkIds,
        include_frame: includeFrame,
        include_character_sheets: includeFrame && includeSheets,
        engine_mode: canUseFrontier ? engineMode : 'local',
      })
      setMessages((prev) => [...prev, res.user_message, res.assistant_message])
    } catch (err: any) {
      pushToast('error', err?.message || 'Director Chat request failed')
      if (!overrideText) setInput(text)
    } finally {
      setSending(false)
    }
  }

  const handleApplyAction = async (msgId: string, action: DirectorChatAction) => {
    const key = `${msgId}:${action.id}`
    if (busyActionKey) return
    setBusyActionKey(key)
    try {
      const res = await api.applyDirectorChatAction(project.id, msgId, action.id)
      setMessages((prev) => prev.map((m) => (m.id === msgId ? res.message : m)))
      const lesson = res.lesson
      if (lesson) {
        setSeriesLessons((prev) => [lesson, ...prev.filter((l) => l.id !== lesson.id)])
        setSavedMsgIds((prev) => ({ ...prev, [msgId]: true }))
      }
      if (res.updated_chunk) {
        replaceChunk(res.updated_chunk)
        if (action.frame_offset != null || action.patch?.keyframe_frame_offset != null || action.type === 'activate_keyframe') {
          bumpKeyframeCache(res.updated_chunk.id)
        }
      }
      if (res.queued_jobs?.length) upsertJobs(res.queued_jobs)
      if (res.ui_intent?.kind === 'open_split_preview') {
        const target = chunks.find((c) => c.id === res.ui_intent!.chunk_id)
        if (!target) throw new Error('Reload the project to review this chunk')
        setSplitPreview({ chunk: target, frame: res.ui_intent.split_frame })
      } else if (res.ui_intent?.kind === 'refresh_nle') {
        window.dispatchEvent(new CustomEvent('videepo:nle-refresh', { detail: { projectId: project.id } }))
      } else if (res.ui_intent?.kind === 'jump_to_chunk' && res.ui_intent.chunk_id) {
        const cid = res.ui_intent.chunk_id
        setSelectedChunkIds([cid])
        setInspector({ kind: 'output_chunk', chunkId: cid, tab: 'clip' })
      } else if (res.ui_intent?.kind === 'refresh_characters') {
        refreshActiveProjectData()
      } else if (res.ui_intent?.kind === 'refresh_campaigns') {
        setCampaignRefreshToken((t) => t + 1)
      } else if (res.ui_intent?.kind === 'refresh_project') {
        await refreshActiveProjectData()
        window.dispatchEvent(new CustomEvent('videepo:nle-refresh', { detail: { projectId: project.id } }))
        if (res.ui_intent.chunk_id) {
          const cid = res.ui_intent.chunk_id
          setSelectedChunkIds([cid])
          if (inspector.kind === 'output_chunk') {
            setInspector({ ...inspector, chunkId: cid })
          }
        }
      }
      if (res.action_result?.kind === 'campaign_launched') {
        setCampaignRefreshToken((t) => t + 1)
        pushToast('success', `Launched campaign: ${res.action_result.campaign?.title || action.label}`)
      } else if (res.action_result?.kind === 'dojo_graduation') {
        pushToast(res.action_result.graduated ? 'success' : 'info', res.action_result.reason || `Applied: ${action.label}`)
      } else if (res.action_result?.kind === 'batch_queued') {
        pushToast('success', `Queued ${res.action_result.count} job(s) (${res.action_result.batch_id})`)
      } else if (res.action_result?.kind === 'cut_detection') {
        const top = res.action_result.top_spike
        pushToast(
          'info',
          top
            ? `Cut detector: ${res.action_result.recommended_action} @ f=${top.frame_idx} (MAD=${top.mad_score}, ${top.confidence})`
            : 'Cut detector: no hard cut spike detected',
        )
      } else {
        pushToast('success', `Applied: ${action.label}`)
      }
    } catch (err: any) {
      setAutoChainMsgId(null)
      pushToast('error', err?.message || 'Failed to apply Director action')
    } finally {
      setBusyActionKey(null)
    }
  }

  const handleUndoAction = async (msgId: string, action: DirectorChatAction) => {
    const key = `undo:${msgId}:${action.id}`
    if (busyActionKey) return
    setBusyActionKey(key)
    try {
      const res = await api.undoDirectorChatAction(project.id, msgId, action.id)
      setMessages((prev) => prev.map((m) => (m.id === msgId ? res.message : m)))
      if (res.updated_chunk) {
        replaceChunk(res.updated_chunk)
        if (action.frame_offset != null || action.patch?.keyframe_frame_offset != null) {
          bumpKeyframeCache(res.updated_chunk.id)
        }
      }
      pushToast('info', `Undid: ${action.label}`)
    } catch (err: any) {
      pushToast('error', err?.message || 'Undo failed')
    } finally {
      setBusyActionKey(null)
    }
  }

  const handleClear = async () => {
    if (!messages.length) return
    try {
      await api.clearDirectorChatMessages(project.id)
      setMessages([])
      pushToast('info', 'Cleared Director Chat history')
    } catch (err: any) {
      pushToast('error', err?.message || 'Failed to clear chat')
    }
  }

  const actionIcon = (t: DirectorChatAction['type']) => {
    switch (t) {
      case 'queue_analyze':
        return <Sparkles className="w-3 h-3 text-cyan-300 shrink-0" />
      case 'queue_keyframe':
      case 'pick_keyframe':
      case 'activate_keyframe':
        return <ImageIcon className="w-3 h-3 text-violet-300 shrink-0" />
      case 'save_series_lesson':
        return <BookmarkPlus className="w-3 h-3 text-amber-300 shrink-0" />
      case 'queue_video':
        return <Film className="w-3 h-3 text-emerald-300 shrink-0" />
      case 'open_split_preview':
      case 'split_chunk':
      case 'flag_split_review':
        return <Scissors className="w-3 h-3 text-amber-300 shrink-0" />
      case 'merge_adjacent_chunks':
      case 'shift_chunk_boundary':
        return <Layers className="w-3 h-3 text-amber-300 shrink-0" />
      case 'run_autopilot_scene':
        return <Rocket className="w-3 h-3 text-cyan-300 shrink-0" />
      case 'extract_g1_layer':
        return <Layers className="w-3 h-3 text-fuchsia-300 shrink-0" />
      case 'style_shift_layer':
        return <Palette className="w-3 h-3 text-fuchsia-300 shrink-0" />
      case 'jump_to_chunk':
        return <Crosshair className="w-3 h-3 text-amber-300 shrink-0" />
      case 'update_character_form':
        return <Palette className="w-3 h-3 text-pink-300 shrink-0" />
      case 'update_character_transformation':
        return <RefreshCw className="w-3 h-3 text-amber-300 shrink-0" />
      case 'rebuild_character_sheet':
        return <RefreshCw className="w-3 h-3 text-fuchsia-300 shrink-0" />
      case 'assign_chunk_characters':
        return <Palette className="w-3 h-3 text-emerald-300 shrink-0" />
      case 'detect_chunk_cuts':
        return <Scissors className="w-3 h-3 text-cyan-300 shrink-0" />
      case 'queue_batch_keyframes':
        return <ImageIcon className="w-3 h-3 text-violet-300 shrink-0" />
      case 'queue_batch_videos':
        return <Film className="w-3 h-3 text-emerald-300 shrink-0" />
      case 'launch_dojo_ab':
      case 'graduate_dojo_winner':
      case 'plan_director_campaign':
        return <Rocket className="w-3 h-3 text-amber-300 shrink-0" />
      default:
        return <Sliders className="w-3 h-3 text-sky-300 shrink-0" />
    }
  }

  const getActionGate = (m: DirectorChatMessage, act: DirectorChatAction) => {
    const deps = act.depends_on || []
    if (!deps.length) return { locked: false, reason: '', blocked: false }
    for (const depId of deps) {
      const depIdx = m.actions.findIndex((a) => a.id === depId)
      const stepLabel = depIdx >= 0 ? `Step ${depIdx + 1}` : depId
      if (!m.applied_action_ids.includes(depId)) {
        return { locked: true, reason: `Waiting for ${stepLabel}`, blocked: false }
      }
      const depJobId = m.action_job_ids?.[depId]
      if (depJobId) {
        const job = jobs.find((j) => j.id === depJobId)
        if (job) {
          if (job.status === 'failed' || job.status === 'canceled') {
            return { locked: true, reason: `Blocked: ${stepLabel} ${job.status}`, blocked: true }
          }
          if (job.status !== 'completed') {
            return { locked: true, reason: `Waiting for ${stepLabel} job (${job.status})...`, blocked: false }
          }
        }
      }
    }
    return { locked: false, reason: '', blocked: false }
  }

  // Hands-free sequential chain runner: automatically fires the next unlocked action when previous steps/jobs finish!
  useEffect(() => {
    if (!autoChainMsgId || busyActionKey) return
    const msg = messages.find((m) => m.id === autoChainMsgId)
    if (!msg) {
      setAutoChainMsgId(null)
      return
    }
    const remaining = msg.actions.filter((a) => !msg.applied_action_ids.includes(a.id))
    if (remaining.length === 0) {
      setAutoChainMsgId(null)
      pushToast('success', 'Completed all chained Director steps')
      return
    }
    const nextReady = remaining.find((a) => !requiresDirectApply(a) && !getActionGate(msg, a).locked)
    if (nextReady) {
      handleApplyAction(msg.id, nextReady)
      return
    }
    const anyBlocked = remaining.some((a) => getActionGate(msg, a).blocked)
    if (anyBlocked) {
      setAutoChainMsgId(null)
      pushToast('error', 'Chain paused: a prerequisite GPU job failed')
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoChainMsgId, messages, jobs, busyActionKey])

  const quickStarters = activeChunk
    ? [
        `Diagnose Chunk #${String(activeChunk.chunk_index).padStart(4, '0')} and suggest improvements`,
        `Tighten lip sync & re-render #${String(activeChunk.chunk_index).padStart(4, '0')}`,
        `Try Gemini Omni 1.2 Flash on #${String(activeChunk.chunk_index).padStart(4, '0')}`,
        `Should I split #${String(activeChunk.chunk_index).padStart(4, '0')}?`,
      ]
    : [
        'Summarize project progress and any recent job failures',
        'Which chunks still need keyframes or renders?',
      ]

  return (
    <div className="flex flex-col h-full min-h-0">
      {/* Live Context Strip */}
      <div className="px-3 py-2 border-b border-[#23283d] bg-[#0d101b] flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          {contextThumbUrl ? (
            <img
              src={contextThumbUrl}
              alt=""
              className="w-9 h-6 rounded object-cover border border-[#2a314a] shrink-0 bg-black"
            />
          ) : (
            <div className="w-7 h-6 rounded bg-violet-500/15 border border-violet-500/30 flex items-center justify-center shrink-0">
              <Sparkles className="w-3.5 h-3.5 text-violet-300" />
            </div>
          )}
          <div className="min-w-0">
            <div className="text-[11px] font-semibold text-white truncate">
              {activeChunk
                ? `Chunk #${String(activeChunk.chunk_index).padStart(4, '0')} · S${activeChunk.scene_index}`
                : project.name}
            </div>
            <div className="text-[10px] text-slate-400 truncate">
              {activeChunk
                ? `${activeChunk.original_frame_count}f · ${activeChunk.duration_sec.toFixed(1)}s · ${activeChunk.video_model_override || project.default_video_model}`
                : `${chunks.length} chunks · Project-wide context`}
            </div>
          </div>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={() => setPlaybookOpen((v) => !v)}
            title={`Open ${seriesNameLabel} Series Playbook & Harness Skills`}
            className={`px-1.5 py-0.5 rounded text-[10px] font-semibold flex items-center gap-1 border cursor-pointer ${
              playbookOpen
                ? 'bg-amber-500/25 border-amber-400/50 text-amber-200'
                : 'bg-[#161b2c] hover:bg-[#1f263e] border-[#27304d] text-slate-300'
            }`}
          >
            <BookOpen className="w-3 h-3 text-amber-300" />
            <span>Playbook ({seriesLessons.filter((l) => l.status === 'active').length})</span>
          </button>
          <button
            type="button"
            disabled={!messages.length}
            onClick={handleClear}
            title="Clear chat history for this project"
            className="p-1 rounded text-slate-400 hover:text-rose-300 hover:bg-rose-500/10 disabled:opacity-30 cursor-pointer"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <CampaignBanner
        projectId={project.id}
        refreshToken={campaignRefreshToken}
        onCampaignCompleted={() => {
          api
            .listDirectorChatMessages(project.id)
            .then((res) => setMessages(res.messages || []))
            .catch(() => {})
          refreshActiveProjectData()
        }}
      />

      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 px-3 py-1.5 text-[10px] text-slate-300 bg-[#101423]">
        <label className="flex items-center gap-1 cursor-pointer" title="Include available source, active keyframe and sampled render. Uncheck for text only.">
          <input type="checkbox" className="accent-violet-400" checked={includeFrame}
            onChange={(e) => setIncludeFrame(e.target.checked)} />
          Frames + clip strip
        </label>
        <label className="flex items-center gap-1 cursor-pointer" title="Include up to two primary targets visible at this source anchor">
          <input type="checkbox" className="accent-violet-400" checked={includeFrame && includeSheets}
            disabled={!includeFrame} onChange={(e) => setIncludeSheets(e.target.checked)} />
          Style sheets
        </label>
      </div>

      {/* Collapsible Series Playbook & Harness Skills Drawer */}
      {playbookOpen && (
        <div className="px-3 py-2.5 border-b border-amber-500/30 bg-[#101423] max-h-64 overflow-y-auto space-y-2.5 shrink-0">
          <div className="flex items-center justify-between gap-2">
            <div className="text-[10.5px] font-semibold text-amber-200 flex items-center gap-1.5">
              <BookOpen className="w-3.5 h-3.5 text-amber-300" />
              <span>Series Playbook · {seriesNameLabel}</span>
            </div>
            <button
              type="button"
              onClick={() => setPlaybookOpen(false)}
              className="text-slate-400 hover:text-white cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              disabled={auditState?.playbook_scout?.status === 'running'}
              onClick={handleStartPlaybookScout}
              title="Pass 1: Scan source clips on local vLLM ($0) to propose new Series Playbook lessons"
              className="px-2 py-1 rounded text-[10px] font-semibold bg-amber-500/20 hover:bg-amber-500/30 border border-amber-400/40 text-amber-200 disabled:opacity-50 cursor-pointer"
            >
              {auditState?.playbook_scout?.status === 'running'
                ? `Scouting ${auditState.playbook_scout.scanned}/${auditState.playbook_scout.total}...`
                : 'Scout Sources (Pass 1)'}
            </button>
            <button
              type="button"
              disabled={auditState?.render_audit?.status === 'running'}
              onClick={handleStartRenderAudit}
              title="Pass 2: Local vLLM Stage-1 pre-filter + Frontier Stage-2 adjudication on rendered clips"
              className="px-2 py-1 rounded text-[10px] font-semibold bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/40 text-cyan-200 disabled:opacity-50 cursor-pointer"
            >
              {auditState?.render_audit?.status === 'running'
                ? auditState.render_audit.phase === 'stage2_frontier_adjudication'
                  ? `Adjudicating ${auditState.render_audit.stage2_checked}/${auditState.render_audit.stage2_total}...`
                  : `Auditing ${auditState.render_audit.stage1_scanned}/${auditState.render_audit.stage1_total}...`
                : 'Audit Renders (Pass 2)'}
            </button>
          </div>
          {auditState?.playbook_scout?.status === 'completed' &&
            (auditState.playbook_scout.proposed_lessons?.length || 0) > 0 && (
              <div className="p-2 rounded-lg bg-amber-950/25 border border-amber-500/35 space-y-1.5 text-[10px]">
                <div className="font-semibold text-amber-200">
                  Proposed Playbook Lessons ({auditState.playbook_scout.proposed_lessons!.length})
                </div>
                {auditState.playbook_scout.proposed_lessons!.map((pl, pIdx) => (
                  <div key={pIdx} className="p-1.5 rounded bg-[#0b0e18] border border-[#242c44] space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-white">{pl.title}</span>
                      <button
                        type="button"
                        disabled={savingProposalIdx === pIdx}
                        onClick={() => handleSaveProposedLesson(pIdx, pl)}
                        className="px-1.5 py-0.5 rounded bg-amber-500/25 hover:bg-amber-500/40 text-amber-100 text-[9.5px] font-semibold cursor-pointer shrink-0"
                      >
                        {savingProposalIdx === pIdx ? 'Saving...' : 'Save'}
                      </button>
                    </div>
                    <p className="text-slate-300 leading-snug">{pl.lesson_text}</p>
                  </div>
                ))}
              </div>
            )}
          {auditState?.render_audit?.status === 'completed' && (
            <div className="p-2 rounded-lg bg-cyan-950/25 border border-cyan-500/35 space-y-1.5 text-[10px]">
              <div className="font-semibold text-cyan-200">
                Verified Render Defects: {auditState.render_audit.verified_defects?.length || 0} (filtered{' '}
                {auditState.render_audit.dismissed_false_positives} false positives)
              </div>
              {(auditState.render_audit.verified_defects || []).map((df) => (
                <div key={df.chunk_id} className="p-1.5 rounded bg-[#0b0e18] border border-[#242c44] space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono font-semibold text-rose-200">
                      #{String(df.chunk_index).padStart(4, '0')} · sev {df.severity} · {df.vt_model}
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedChunkIds([df.chunk_id])
                        setInspector({ kind: 'output_chunk', chunkId: df.chunk_id, tab: 'clip' })
                      }}
                      className="px-1.5 py-0.5 rounded bg-cyan-500/25 hover:bg-cyan-500/40 text-cyan-100 text-[9.5px] font-semibold cursor-pointer shrink-0"
                    >
                      Jump
                    </button>
                  </div>
                  <p className="text-slate-300 leading-snug">{df.evidence}</p>
                  {df.recommended_fix && <p className="text-amber-200/90">Fix: {df.recommended_fix}</p>}
                </div>
              ))}
            </div>
          )}
          {seriesLessons.length === 0 ? (
            <div className="text-[10.5px] text-slate-400 leading-relaxed">
              No series lessons saved yet. After a winning Director Chat chain, click{' '}
              <span className="text-amber-200 font-semibold">Save Lesson</span> on the reply to distill it across all{' '}
              {seriesNameLabel} episodes.
            </div>
          ) : (
            <div className="space-y-1.5">
              {seriesLessons.map((ls) => (
                <div
                  key={ls.id}
                  className="p-2 rounded-lg bg-[#0b0e18] border border-[#242c44] space-y-1 text-[10.5px]"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="font-semibold text-white leading-tight">{ls.title}</div>
                    <div className="flex items-center gap-1 shrink-0">
                      <span className="px-1.5 py-0.2 rounded bg-amber-500/15 text-amber-300 text-[9px] font-mono">
                        {ls.category}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleDeleteLesson(ls.id)}
                        title="Delete lesson"
                        className="text-slate-500 hover:text-rose-300 cursor-pointer"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </div>
                  </div>
                  <p className="text-slate-300 leading-snug">{ls.lesson_text}</p>
                  <div className="flex items-center justify-between text-[9px] text-slate-500 font-mono">
                    <span className="truncate">{(ls.tags || []).map((t) => `#${t}`).join(' ')}</span>
                    <span>used {ls.use_count}×</span>
                  </div>
                </div>
              ))}
            </div>
          )}
          {harnessSkills.length > 0 && (
            <div className="pt-1.5 border-t border-[#222940] space-y-1">
              <div className="text-[9.5px] uppercase tracking-wider text-slate-400 font-semibold">
                Active Harness Skills (Built-in · Product-Wide)
              </div>
              <div className="flex flex-wrap gap-1">
                {harnessSkills.map((sk) => (
                  <span
                    key={sk.id}
                    title={sk.tags.join(', ')}
                    className="px-1.5 py-0.5 rounded bg-violet-500/15 border border-violet-500/30 text-[9.5px] text-violet-200"
                  >
                    {sk.title}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Engine Routing Strip: Local ($0) / Auto Spillover / Frontier */}
      <div className="px-3 py-1.5 border-b border-[#23283d] bg-[#0b0e18] flex items-center justify-between gap-2 text-[10px] shrink-0">
        <span className="text-slate-400 font-medium">Engine</span>
        {canUseFrontier ? (
          <div
            className="flex items-center p-0.5 rounded bg-[#141827] border border-[#242c44]"
            title="Auto: runs Local Qwen3-VL 32B ($0) on RTX PRO 6000 and spills over to Gemini 3.8 Flash only if local VRAM is parked/busy"
          >
            {(['auto', 'local', 'frontier'] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => handleEngineMode(m)}
                className={`px-1.5 py-0.5 rounded capitalize cursor-pointer transition-colors ${
                  engineMode === m
                    ? m === 'local'
                      ? 'bg-emerald-600/75 text-white font-semibold'
                      : m === 'frontier'
                        ? 'bg-violet-600/80 text-white font-semibold'
                        : 'bg-sky-600/75 text-white font-semibold'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {m === 'auto' ? 'Auto ($0→API)' : m === 'local' ? 'Local $0' : 'Frontier'}
              </button>
            ))}
          </div>
        ) : (
          <span className="px-2 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 font-semibold">
            Local Qwen3-VL 32B ($0)
          </span>
        )}
      </div>

      {/* Scrollable Message Thread */}
      <div ref={scrollRef} className="flex-1 overflow-y-auto px-3 py-3 space-y-3">
        {loading ? (
          <div className="flex items-center justify-center py-10 text-slate-400 text-xs gap-2">
            <Loader2 className="w-4 h-4 animate-spin text-violet-400" />
            Loading Director Chat...
          </div>
        ) : messages.length === 0 ? (
          <div className="space-y-3 py-2">
            <div className="p-3 rounded-lg bg-[#161a2a] border border-violet-500/25 space-y-1.5">
              <div className="text-xs font-semibold text-violet-200 flex items-center gap-1.5">
                <MessageSquare className="w-3.5 h-3.5 text-violet-400" />
                Videepo Studio Director
              </div>
              <p className="text-[11px] text-slate-300 leading-relaxed">
                Ask questions about any chunk, diagnose render/lip-sync issues, or request prompt tweaks, splits, and
                renders. Review each action before applying. Undo is available for settings and frame picks, not renders.
              </p>
            </div>
            <div className="space-y-1.5">
              <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">Quick Prompts</div>
              {quickStarters.map((q) => (
                <button
                  key={q}
                  type="button"
                  disabled={sending}
                  onClick={() => handleSend(q)}
                  className="w-full text-left px-2.5 py-2 rounded-lg bg-[#141827] hover:bg-[#1b2136] border border-[#242c44] text-[11px] text-slate-200 transition-colors cursor-pointer disabled:opacity-50"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((m) => (
            <div key={m.id} className={`flex flex-col ${m.role === 'user' ? 'items-end' : 'items-start'}`}>
              <div
                className={`max-w-[94%] rounded-xl px-3 py-2 text-[11.5px] leading-relaxed whitespace-pre-wrap break-words ${
                  m.role === 'user'
                    ? 'bg-violet-600/30 border border-violet-400/35 text-violet-50'
                    : 'bg-[#161a2a] border border-[#252d46] text-slate-200'
                }`}
              >
                {(m.chunk_index != null || m.provider_model) && (
                  <div className="text-[9.5px] font-mono text-slate-400 mb-1 flex items-center justify-between gap-2">
                    <span>{m.chunk_index != null ? `#${String(m.chunk_index).padStart(4, '0')}` : ''}</span>
                    {m.provider_model && (
                      <span
                        className={`truncate ${
                          m.provider_model.startsWith('local:')
                            ? 'text-emerald-300/85'
                            : m.provider_model.includes('spillover')
                              ? 'text-amber-300/90'
                              : 'text-violet-300/75'
                        }`}
                      >
                        {m.provider_model}
                      </span>
                    )}
                  </div>
                )}
                {m.role === 'assistant' && <DirectorVisualBadge visuals={m.visual_context} />}
                {m.content}

                {m.role === 'assistant' && m.actions.length > 0 && (
                  <div className="mt-2.5 space-y-1.5 pt-2 border-t border-[#262f4a]">
                    {m.actions.length > 1 && !m.actions.some(requiresDirectApply) && m.actions.some((a) => !m.applied_action_ids.includes(a.id)) && (
                      <div className="flex items-center justify-between gap-2 pb-0.5">
                        <span className="text-[9.5px] uppercase tracking-wider text-slate-400 font-semibold">
                          Ordered Action Plan ({m.applied_action_ids.length}/{m.actions.length})
                        </span>
                        <button
                          type="button"
                          onClick={() => setAutoChainMsgId(autoChainMsgId === m.id ? null : m.id)}
                          className={`px-2 py-0.5 rounded text-[10px] font-semibold flex items-center gap-1 cursor-pointer ${
                            autoChainMsgId === m.id
                              ? 'bg-amber-500/25 border border-amber-400/50 text-amber-200'
                              : 'bg-sky-600/30 hover:bg-sky-500/45 border border-sky-400/45 text-sky-100'
                          }`}
                        >
                          {autoChainMsgId === m.id ? (
                            <>
                              <Loader2 className="w-2.5 h-2.5 animate-spin" />
                              Running Chain... (Stop)
                            </>
                          ) : (
                            <>
                              <Sparkles className="w-2.5 h-2.5" />
                              Run Chain in Order
                            </>
                          )}
                        </button>
                      </div>
                    )}
                    {m.actions.map((act, actIdx) => {
                      const applied = m.applied_action_ids.includes(act.id)
                      const undoable = m.undoable_action_ids.includes(act.id)
                      const applyBusy = busyActionKey === `${m.id}:${act.id}`
                      const undoBusy = busyActionKey === `undo:${m.id}:${act.id}`
                      const gate = applied ? { locked: false, reason: '', blocked: false } : getActionGate(m, act)
                      const ownJobId = m.action_job_ids?.[act.id]
                      const ownJob = ownJobId ? jobs.find((j) => j.id === ownJobId) : null
                      return (
                        <div
                          key={act.id}
                          className={`p-2 rounded-lg border text-[11px] space-y-1.5 ${
                            applied
                              ? 'bg-emerald-950/30 border-emerald-500/40'
                              : gate.blocked
                                ? 'bg-rose-950/25 border-rose-500/40'
                                : gate.locked
                                  ? 'bg-[#0b0e18] border-[#252d46] opacity-75'
                                  : 'bg-[#0e1220] border-sky-500/35'
                          }`}
                        >
                          <div className="flex items-start justify-between gap-2">
                            <div className="flex items-center gap-1.5 font-semibold text-white min-w-0">
                              <span className="px-1.5 py-0.2 rounded bg-[#1b2238] border border-[#2f3b5e] text-[9px] font-mono text-sky-300 shrink-0">
                                {actIdx + 1}
                              </span>
                              {actionIcon(act.type)}
                              <span className="truncate">{act.label}</span>
                            </div>
                            {act.chunk_index != null && (
                              <span className="text-[9.5px] font-mono text-slate-400 shrink-0">
                                #{String(act.chunk_index).padStart(4, '0')}
                              </span>
                            )}
                          </div>
                          {act.summary && <p className="text-[10.5px] text-slate-300 leading-snug">{act.summary}</p>}
                          {act.local_fallback && <p className="text-amber-200">Approve one local FLUX.2 fallback · source-bound</p>}
                          {act.frame_offset != null && <p>Source frame: {act.frame_offset === -1 ? 'Last decoded (−1)' : act.frame_offset}</p>}
                          {act.type === 'split_chunk' && act.split_frame != null && (
                            <p className="text-[10px] font-mono text-amber-200/90">Split at frame {act.split_frame}</p>
                          )}
                          {act.merge_chunk_ids && act.merge_chunk_ids.length > 0 && (
                            <p className="text-[10px] font-mono text-amber-200/90">
                              Merge {act.merge_chunk_ids.length} chunks: {act.merge_chunk_ids.join(' + ')}
                            </p>
                          )}
                          {act.type === 'shift_chunk_boundary' && act.shift_frames != null && act.target_chunk_id && (
                            <p className="text-[10px] font-mono text-amber-200/90">
                              Shift {act.shift_frames}f → {act.target_chunk_id}
                            </p>
                          )}
                          {act.keyframe_take_id && <p>Activate take: {act.keyframe_take_id}</p>}
                          {act.lesson && <p className="text-amber-100">{act.lesson.title} · {act.lesson.lesson_text}</p>}
                          {act.character_id && (
                            <p className="text-[10px] font-mono text-amber-200/90">
                              Character: {act.character_id}
                              {act.transformation_patch?.direction ? ` · ${act.transformation_patch.direction}` : ''}
                            </p>
                          )}
                          {act.transformation_patch && Object.keys(act.transformation_patch).length > 0 && (
                            <details className="text-[10px] text-slate-300">
                              <summary className="cursor-pointer">Review transformation beats</summary>
                              <pre className="whitespace-pre-wrap break-all">
                                {JSON.stringify(act.transformation_patch, null, 2)}
                              </pre>
                            </details>
                          )}
                          {act.form_id && (
                            <p className="text-[10px] font-mono text-pink-200/90">
                              Form: {act.form_id}
                              {act.rebuild_mode ? ` · ${act.rebuild_mode}` : ''}
                            </p>
                          )}
                          {act.design_directive && (
                            <p className="text-[10.5px] text-fuchsia-100/90">Directive: {act.design_directive}</p>
                          )}
                          {act.form_patch && Object.keys(act.form_patch).length > 0 && (
                            <details className="text-[10px] text-slate-300">
                              <summary className="cursor-pointer">Review character form updates</summary>
                              <pre className="whitespace-pre-wrap break-all">{JSON.stringify(act.form_patch, null, 2)}</pre>
                            </details>
                          )}
                          {act.patch && Object.keys(act.patch).length > 0 && (
                            <details className="text-[10px] text-slate-300">
                              <summary className="cursor-pointer">Review settings</summary>
                              <pre className="whitespace-pre-wrap break-all">{JSON.stringify(act.patch, null, 2)}</pre>
                            </details>
                          )}
                          <div className="flex items-center gap-1.5 pt-0.5">
                            {!applied ? (
                              <button
                                type="button"
                                disabled={Boolean(busyActionKey) || gate.locked}
                                onClick={() => handleApplyAction(m.id, act)}
                                className={`flex-1 py-1 px-2 rounded text-[10.5px] font-semibold flex items-center justify-center gap-1 ${
                                  gate.blocked
                                    ? 'bg-rose-500/20 text-rose-300 cursor-not-allowed'
                                    : gate.locked
                                      ? 'bg-slate-800/80 text-slate-400 cursor-not-allowed'
                                      : 'bg-violet-600/80 hover:bg-violet-500 text-white cursor-pointer disabled:opacity-50'
                                }`}
                              >
                                {applyBusy ? (
                                  <Loader2 className="w-3 h-3 animate-spin" />
                                ) : gate.locked && !gate.blocked && gate.reason.includes('job') ? (
                                  <Loader2 className="w-3 h-3 animate-spin text-amber-300" />
                                ) : (
                                  <Sparkles className="w-3 h-3" />
                                )}
                                {applyBusy ? 'Applying...' : gate.locked ? gate.reason : `Apply Step ${actIdx + 1}`}
                              </button>
                            ) : (
                              <>
                                <span className="flex-1 py-1 px-2 rounded bg-emerald-500/20 text-emerald-300 text-[10.5px] font-semibold flex items-center justify-center gap-1">
                                  {ownJob && (ownJob.status === 'queued' || ownJob.status === 'running') ? (
                                    <>
                                      <Loader2 className="w-3 h-3 animate-spin text-amber-300" />
                                      <span className="text-amber-200">Job {ownJob.status}...</span>
                                    </>
                                  ) : (
                                    <>
                                      <Check className="w-3 h-3" />
                                      Applied
                                    </>
                                  )}
                                </span>
                                {undoable && (
                                  <button
                                    type="button"
                                    disabled={Boolean(busyActionKey)}
                                    onClick={() => handleUndoAction(m.id, act)}
                                    className="py-1 px-2 rounded bg-slate-700/60 hover:bg-slate-600/70 text-slate-200 text-[10.5px] font-medium flex items-center gap-1 cursor-pointer disabled:opacity-50"
                                  >
                                    {undoBusy ? (
                                      <Loader2 className="w-3 h-3 animate-spin" />
                                    ) : (
                                      <Undo2 className="w-3 h-3" />
                                    )}
                                    Undo
                                  </button>
                                )}
                              </>
                            )}
                          </div>
                        </div>
                      )
                    })}
                  </div>
                )}
                {m.role === 'assistant' && !m.actions.some((a) => a.type === 'save_series_lesson') && (
                  <div className="mt-2 pt-1.5 border-t border-[#222a42] flex items-center justify-end">
                    <button
                      type="button"
                      disabled={Boolean(distillingMsgId) || savedMsgIds[m.id]}
                      onClick={() => handleDistillLesson(m)}
                      title={`Distill this exchange into a reusable ${seriesNameLabel} Series Playbook lesson`}
                      className={`px-2 py-0.5 rounded text-[10px] font-medium flex items-center gap-1 cursor-pointer transition-colors ${
                        savedMsgIds[m.id]
                          ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/35'
                          : 'bg-[#101424] hover:bg-amber-500/20 text-amber-200/90 border border-amber-500/30 disabled:opacity-50'
                      }`}
                    >
                      {distillingMsgId === m.id ? (
                        <Loader2 className="w-3 h-3 animate-spin" />
                      ) : savedMsgIds[m.id] ? (
                        <Check className="w-3 h-3" />
                      ) : (
                        <BookmarkPlus className="w-3 h-3" />
                      )}
                      {distillingMsgId === m.id
                        ? 'Distilling...'
                        : savedMsgIds[m.id]
                          ? 'Saved to Playbook'
                          : 'Save Lesson'}
                    </button>
                  </div>
                )}
              </div>
            </div>
          ))
        )}

        {sending && (
          <div className="flex items-center gap-2 text-[11px] text-violet-300 px-2 py-1">
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
            Director is thinking...
          </div>
        )}
      </div>

      {/* Bottom Composer */}
      <div className="p-2.5 border-t border-[#23283d] bg-[#0d101b] shrink-0">
        <div className="flex items-end gap-1.5">
          <textarea
            rows={2}
            value={input}
            disabled={sending}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                handleSend()
              }
            }}
            placeholder={
              activeChunk
                ? `Ask Director about #${String(activeChunk.chunk_index).padStart(4, '0')} or any chunk...`
                : 'Ask Director about this project or mention #0094...'
            }
            className="flex-1 resize-none px-2.5 py-2 rounded-lg bg-[#141827] border border-[#28314d] focus:border-violet-400/70 focus:outline-none text-xs text-white placeholder-slate-500"
          />
          <button
            type="button"
            disabled={!input.trim() || sending}
            onClick={() => handleSend()}
            className="h-9 w-9 rounded-lg bg-violet-600 hover:bg-violet-500 text-white flex items-center justify-center shrink-0 cursor-pointer disabled:opacity-40"
            title="Send (Enter)"
          >
            {sending ? <Loader2 className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {splitPreview && (
        <ChunkSplitPreviewModal
          projectId={project.id}
          chunkId={splitPreview.chunk.id}
          chunkIndex={splitPreview.chunk.chunk_index}
          initialSplitFrame={splitPreview.frame}
          onClose={() => {
            setSplitPreview(null)
            refreshActiveProjectData()
          }}
        />
      )}
    </div>
  )
}
