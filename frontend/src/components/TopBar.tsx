import { useState } from 'react'
import {
  Activity,
  Cpu,
  Film,
  Flame,
  FolderPlus,
  Inbox,
  Layers,
  Menu,
  MessageSquarePlus,
  RefreshCw,
  ScanEye,
  Settings,
  Square,
  Sparkles,
  Trash2,
} from 'lucide-react'
import { api } from '../api/client'
import { useVideepoStore } from '../store/useVideepoStore'
import { AppFeedbackModal } from './modals/AppFeedbackModal'

export function TopBar() {
  const health = useVideepoStore((s) => s.health)
  const projects = useVideepoStore((s) => s.projects)
  const activeProjectId = useVideepoStore((s) => s.activeProjectId)
  const jobs = useVideepoStore((s) => s.jobs)
  const refreshHealth = useVideepoStore((s) => s.refreshHealth)
  const setShowNewProjectModal = useVideepoStore((s) => s.setShowNewProjectModal)
  const openDojoModal = useVideepoStore((s) => s.openDojoModal)
  const setShowSettingsModal = useVideepoStore((s) => s.setShowSettingsModal)
  const setShowDirectorInboxModal = useVideepoStore((s) => s.setShowDirectorInboxModal)
  const directorInbox = useVideepoStore((s) => s.directorInbox)
  const seriesPool = useVideepoStore((s) => s.seriesPool)
  const workspaceMode = useVideepoStore((s) => s.workspaceMode)
  const setWorkspaceMode = useVideepoStore((s) => s.setWorkspaceMode)
  const setMobileView = useVideepoStore((s) => s.setMobileView)
  const mobileDrawer = useVideepoStore((s) => s.mobileDrawer)
  const setMobileDrawer = useVideepoStore((s) => s.setMobileDrawer)
  const pushToast = useVideepoStore((s) => s.pushToast)
  const currentUser = useVideepoStore((s) => s.currentUser)
  const isAdmin = !currentUser || currentUser.role === 'admin'
  const [showFeedbackModal, setShowFeedbackModal] = useState(false)
  const [visionActionBusy, setVisionActionBusy] = useState(false)

  const project = projects.find((p) => p.id === activeProjectId) || null
  const activeJobs = jobs.filter((j) => j.status === 'running' || j.status === 'queued')
  const runningJob = activeJobs.find((j) => j.status === 'running') || activeJobs[0] || null
  const activeDojoJob = activeJobs.find((j) => j.job_type === 'dojo') || null
  const inboxActionCount = directorInbox?.counts.action_needed_count ?? project?.stats?.inbox_open_count ?? 0
  const inboxOpenTotal = directorInbox?.counts.open_total ?? project?.stats?.inbox_open_count ?? 0

  const handleStopAll = async () => {
    if (!project) return
    try {
      await api.stopAllJobs(project.id)
      pushToast('info', 'Stopping active render & clearing queue...')
    } catch (err: any) {
      pushToast('error', `Stop failed: ${err.message}`)
    }
  }

  const handleFlushVram = async () => {
    try {
      const updated = await api.freeSystemVram()
      useVideepoStore.setState({ health: updated })
      pushToast(
        'success',
        `Flushed GPU VRAM (${updated.comfyui.vram_free_gb ?? '?'}GB free)`,
      )
    } catch (err: any) {
      pushToast('error', `VRAM flush failed: ${err.message}`)
    }
  }

  const handleVisionPillClick = async () => {
    const v = health?.vision
    if (!v || (v.online && !v.sleeping) || v.starting || !isAdmin) {
      await refreshHealth()
      return
    }
    setVisionActionBusy(true)
    try {
      const res = await api.wakeSystemVision()
      if (res?.health) {
        useVideepoStore.setState({ health: res.health })
      }
      if (res?.health?.vision?.online && !res?.health?.vision?.sleeping) {
        pushToast('success', `Vision VLM ready (${res.health.vision.model})`)
      } else {
        pushToast('info', 'Waking Vision VLM on GPU host (cold start takes ~3–5 min)...')
      }
    } catch (err: any) {
      pushToast('error', `Vision wake failed: ${err?.message || 'GPU agent unreachable'}`)
    } finally {
      setVisionActionBusy(false)
    }
  }

  return (
    <header className="h-12 shrink-0 border-b border-[#23283d] bg-[#10131e] px-2.5 sm:px-4 flex items-center justify-between gap-2 sm:gap-4 select-none">
      {/* Brand + Active Project */}
      <div className="flex items-center gap-2 sm:gap-3 min-w-0 flex-1 overflow-hidden">
        <button
          type="button"
          onClick={() => setMobileDrawer(mobileDrawer === 'left' ? 'none' : 'left')}
          title="Projects & Cast"
          className="lg:hidden p-1.5 rounded-md bg-[#171c2e] hover:bg-[#232b45] text-slate-200 border border-[#2c3450] shrink-0 cursor-pointer"
        >
          <Menu className="w-4 h-4" />
        </button>
        <div className="flex items-center gap-2 shrink-0">
          <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-violet-500 via-fuchsia-500 to-cyan-400 flex items-center justify-center shadow-lg shadow-violet-500/20">
            <Film className="w-4 h-4 text-white" />
          </div>
          <span className="font-semibold tracking-tight text-sm text-white hidden sm:inline">Videepo</span>
          <span className="hidden md:inline text-[10px] uppercase tracking-wider px-1.5 py-0.5 rounded bg-violet-500/15 text-violet-300 border border-violet-500/30 font-medium">
            Studio
          </span>
        </div>

        <div className="h-5 w-px bg-[#242a40] shrink-0 hidden sm:block" />

        {project ? (
          <div className="flex items-center gap-2 min-w-0 overflow-hidden">
            <span className="text-sm font-medium text-slate-100 truncate">{project.name}</span>
            {project.episode_code && (
              <span className="shrink-0 whitespace-nowrap px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-200 border border-cyan-400/35 text-[10px] font-semibold">
                {project.episode_code}
              </span>
            )}
            {(seriesPool?.linked_episode_count || 1) > 1 && (
              <button
                onClick={() => setShowDirectorInboxModal(true, 'series')}
                title="Open Linked Concurrent Series Pool (shared character sheets, cross-episode intro cuts & master intro vault)"
                className="hidden xl:flex shrink-0 whitespace-nowrap items-center gap-1 px-2 py-0.5 rounded-full bg-cyan-950/50 hover:bg-cyan-950/80 text-cyan-200 border border-cyan-500/35 text-[11px] cursor-pointer"
              >
                <Layers className="w-3 h-3 text-cyan-400" />
                <span>Pool: {seriesPool?.linked_episode_count} eps</span>
              </button>
            )}
            <div className="hidden 2xl:flex items-center gap-2 text-[11px] text-slate-400 shrink-0 whitespace-nowrap">
              <span className="px-2 py-0.5 rounded-full bg-[#191e2e] border border-[#262d45]">
                {project.width}×{project.height} · {project.effective_fps}fps
              </span>
              <span className="px-2 py-0.5 rounded-full bg-violet-500/10 text-violet-300 border border-violet-500/25 flex items-center gap-1">
                <Sparkles className="w-3 h-3" />
                {project.default_image_model === 'flux2_dev'
                  ? 'FLUX.2'
                  : project.default_image_model === 'flux2_klein_9b'
                    ? 'FLUX.2 Klein'
                    : 'Qwen-Edit'}{' '}
                +{' '}
                {project.default_video_model === 'ltx23' ? 'LTX-2.3' : 'Wan 2.2'}
              </span>
              {project.stats?.chunk_count > 0 && (
                <span className="text-slate-400">
                  {project.stats.chunk_count} chunks · {project.stats.analyzed_count || 0} analyzed ·{' '}
                  {project.stats.keyframes_done} KF · {project.stats.videos_done} clips
                </span>
              )}
            </div>
          </div>
        ) : (
          <button
            onClick={() => setShowNewProjectModal(true)}
            className="text-xs text-violet-300 hover:text-violet-200 flex items-center gap-1.5 px-2.5 py-1 rounded bg-violet-500/10 border border-violet-500/30 cursor-pointer"
          >
            <FolderPlus className="w-3.5 h-3.5" />
            Create or Import Project
          </button>
        )}
      </div>

      {/* Right Status: Active Queue + ComfyUI Health */}
      <div className="flex items-center gap-2.5 shrink-0">
        {runningJob && (
          <div className="flex items-center gap-2 px-2.5 py-1 rounded-md bg-violet-950/60 border border-violet-500/40 text-xs">
            <Activity className="w-3.5 h-3.5 text-violet-400 animate-pulse shrink-0" />
            <span className="text-violet-100 max-w-[240px] truncate">
              {runningJob.stage_label || runningJob.job_type}
            </span>
            {runningJob.progress_total > 0 && (
              <span className="font-mono text-[11px] text-violet-300">
                {runningJob.progress_current}/{runningJob.progress_total}
              </span>
            )}
            {activeJobs.length > 1 && (
              <span className="text-[10px] px-1.5 py-0.5 rounded bg-violet-500/20 text-violet-200">
                +{activeJobs.length - 1} queued
              </span>
            )}
            <button
              onClick={handleStopAll}
              title="Stop active render & clear queue"
              className="ml-1 px-1.5 py-0.5 rounded bg-rose-500/20 hover:bg-rose-500/40 text-rose-200 border border-rose-500/40 flex items-center gap-1 cursor-pointer transition-colors"
            >
              <Square className="w-2.5 h-2.5 fill-current" />
              Stop
            </button>
          </div>
        )}

        {project && (
          <div className="inline-flex rounded-md bg-[#171c2e] border border-[#272f4b] p-0.5 text-[10px] sm:text-[11px] shrink-0">
            <button
              onClick={() => {
                setWorkspaceMode('editor')
                setMobileView('studio')
              }}
              title="NLE Editor View (continuous timeline, Source/Target wipe monitor, G2+ layers)"
              className={`px-1.5 sm:px-2 py-0.5 rounded transition cursor-pointer ${
                workspaceMode === 'editor'
                  ? 'bg-violet-600 text-white font-medium'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Editor
            </button>
            <button
              onClick={() => {
                setWorkspaceMode('swimlanes')
                setMobileView('studio')
              }}
              title="Classic Swimlanes View (per-chunk orchestration & debugging)"
              className={`px-1.5 sm:px-2 py-0.5 rounded transition cursor-pointer ${
                workspaceMode === 'swimlanes'
                  ? 'bg-violet-600 text-white font-medium'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Swimlanes
            </button>
          </div>
        )}

        {project && (
          <button
            onClick={() => setShowDirectorInboxModal(true, inboxOpenTotal > 0 ? 'inbox' : 'series')}
            title="Open Director Inbox (plain-English 30-second decisions) & Autonomous Series Hub"
            className={`hidden md:flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium border transition-colors cursor-pointer ${
              inboxActionCount > 0
                ? 'bg-amber-500/25 border-amber-400/60 text-amber-100'
                : 'bg-cyan-950/35 border-cyan-500/35 text-cyan-200 hover:bg-cyan-950/60'
            }`}
          >
            <Inbox className={`w-3.5 h-3.5 ${inboxActionCount > 0 ? 'text-amber-300 animate-pulse' : 'text-cyan-400'}`} />
            <span>Series & Inbox</span>
            {inboxOpenTotal > 0 && (
              <span
                className={`px-1.5 py-0.2 rounded-full text-[10px] font-semibold ${
                  inboxActionCount > 0 ? 'bg-amber-400 text-slate-950' : 'bg-cyan-500/30 text-cyan-100'
                }`}
              >
                {inboxOpenTotal}
              </span>
            )}
          </button>
        )}

        {project && isAdmin && (
          <button
            onClick={() => openDojoModal()}
            title="Open Calibration Dojo — automated multi-chunk benchmarking & Astra-guided parameter/model tuning"
            className={`hidden lg:flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium border transition-colors cursor-pointer ${
              activeDojoJob
                ? 'bg-amber-500/25 border-amber-400/60 text-amber-100'
                : 'bg-amber-950/35 border-amber-500/35 text-amber-200 hover:bg-amber-950/60'
            }`}
          >
            <Flame className={`w-3.5 h-3.5 text-amber-400 ${activeDojoJob ? 'animate-pulse' : ''}`} />
            <span>Dojo</span>
          </button>
        )}

        {isAdmin && (health?.frontier || health?.astra) && (
          <button
            onClick={() => setShowSettingsModal(true, 'providers')}
            title={
              health.frontier
                ? `Frontier Providers (${health.frontier.summary_badge}) — Click to configure Gemini Nano Banana & OpenAI Astra`
                : health.astra?.available
                  ? `GPT-6.3 Astra ready (${health.astra.cli_version})`
                  : health.astra?.error || 'Configure Frontier Providers in Studio Settings'
            }
            className={`hidden xl:flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs border transition-colors cursor-pointer ${
              health.frontier?.enabled || health.astra?.available
                ? 'bg-fuchsia-950/40 border-fuchsia-500/35 text-fuchsia-200 hover:bg-fuchsia-950/60'
                : 'bg-[#171c2e] border-[#2c3450] text-slate-400 hover:text-slate-200'
            }`}
          >
            <span
              className={`w-2 h-2 rounded-full ${
                health.frontier?.enabled || health.astra?.available
                  ? 'bg-fuchsia-400 shadow-[0_0_8px_#e879f9]'
                  : 'bg-slate-500'
              }`}
            />
            <Sparkles className="w-3.5 h-3.5 opacity-80" />
            <span>
              {health.frontier
                ? `Frontier: ${health.frontier.summary_badge}`
                : health.astra?.available
                  ? 'Astra 6.3'
                  : 'Local-Only'}
            </span>
          </button>
        )}

        {health?.vision && (
          <button
            type="button"
            disabled={visionActionBusy}
            onClick={handleVisionPillClick}
            title={
              health.vision.starting
                ? `Vision VLM is starting on GPU host (${health.vision.model}) — click to refresh`
                : health.vision.online && !health.vision.sleeping
                  ? `Vision VLM ready (${health.vision.model}) @ ${health.vision.url}`
                  : isAdmin
                    ? `Vision VLM ${health.vision.sleeping ? 'parked (0 VRAM)' : 'offline'} — click to wake on GPU host`
                    : `Vision VLM ${health.vision.sleeping ? 'parked' : 'offline'} (${health.vision.url})`
            }
            className={`hidden lg:flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs border transition-colors cursor-pointer disabled:opacity-60 ${
              health.vision.starting
                ? 'bg-amber-950/45 border-amber-500/40 text-amber-200 hover:bg-amber-950/65'
                : health.vision.online && !health.vision.sleeping
                  ? 'bg-indigo-950/40 border-indigo-500/30 text-indigo-200 hover:bg-indigo-950/60'
                  : 'bg-[#171c2e] border-[#2c3450] text-slate-300 hover:border-indigo-400/50 hover:text-indigo-200'
            }`}
          >
            <span
              className={`w-2 h-2 rounded-full ${
                health.vision.starting
                  ? 'bg-amber-400 animate-pulse'
                  : health.vision.online && !health.vision.sleeping
                    ? 'bg-indigo-400 shadow-[0_0_8px_#818cf8]'
                    : 'bg-slate-500'
              }`}
            />
            <ScanEye className="w-3.5 h-3.5 opacity-80" />
            <span>
              {visionActionBusy
                ? 'Waking Vision...'
                : health.vision.starting
                  ? 'Vision Starting...'
                  : health.vision.online && !health.vision.sleeping
                    ? health.vision.model
                    : health.vision.sleeping
                      ? 'Vision Parked · Wake'
                      : 'Vision Offline · Wake'}
            </span>
          </button>
        )}

        <button
          onClick={refreshHealth}
          title={
            health?.comfyui.online
              ? `${health.comfyui.gpu_name || 'GPU'} (${health.comfyui.vram_free_gb}GB / ${health.comfyui.vram_total_gb}GB free)`
              : health?.comfyui.error || 'ComfyUI unreachable'
          }
          className={`flex items-center gap-2 px-2.5 py-1 rounded-md text-xs border transition-colors cursor-pointer ${
            !health
              ? 'bg-[#171c2e] border-[#2c3450] text-slate-300'
              : health.comfyui.online
                ? 'bg-emerald-950/40 border-emerald-500/30 text-emerald-300 hover:bg-emerald-950/60'
                : 'bg-rose-950/40 border-rose-500/30 text-rose-300 hover:bg-rose-950/60'
          }`}
        >
          <span
            className={`w-2 h-2 rounded-full ${
              !health
                ? 'bg-slate-400 animate-pulse'
                : health.comfyui.online
                  ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]'
                  : 'bg-rose-400'
            }`}
          />
          <Cpu className="w-3.5 h-3.5 opacity-80" />
          <span className="hidden sm:inline">
            {!health
              ? 'Checking ComfyUI...'
              : health.comfyui.online
                ? `ComfyUI ${health.comfyui.comfyui_version || ''} · ${health.comfyui.vram_free_gb ?? '?'}GB free`
                : 'ComfyUI Offline'}
          </span>
          {health?.comfyui.online && health.vram_residency?.flux_ltx_both_warm && (
            <span
              title="Both FLUX.2 and LTX-2.3 are warm in ComfyUI cache (no /free flush between KF & Clip)"
              className="hidden xl:inline px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-200 border border-amber-400/40 text-[10px] font-medium"
            >
              FLUX+LTX Warm
            </span>
          )}
          <RefreshCw className="w-3 h-3 opacity-60" />
        </button>

        {health?.comfyui.online && (
          <button
            onClick={handleFlushVram}
            title="Manually unload cached ComfyUI & Vision models from GPU VRAM"
            className="p-1.5 rounded-md bg-[#171c2e] hover:bg-[#232b45] text-slate-400 hover:text-amber-300 border border-[#2c3450] transition-colors cursor-pointer"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        )}

        <button
          onClick={() => setShowFeedbackModal(true)}
          title="Send Developer Feedback (Bug, UX friction, or Feature Idea)"
          className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-amber-950/35 hover:bg-amber-950/65 text-amber-200 border border-amber-500/35 text-xs font-medium transition-colors cursor-pointer"
        >
          <MessageSquarePlus className="w-3.5 h-3.5 text-amber-300" />
          <span className="hidden md:inline">Feedback</span>
        </button>

        <button
          onClick={() => setShowSettingsModal(true, isAdmin ? 'providers' : 'account')}
          title={
            isAdmin
              ? 'Open Studio Settings — Providers, Routing, Local Engines & Account / LAN Users'
              : 'Account & Password Settings'
          }
          className="p-1.5 rounded-md bg-[#171c2e] hover:bg-[#232b45] text-slate-300 hover:text-violet-300 border border-[#2c3450] transition-colors cursor-pointer"
        >
          <Settings className="w-3.5 h-3.5" />
        </button>
      </div>
      <AppFeedbackModal open={showFeedbackModal} onClose={() => setShowFeedbackModal(false)} />
    </header>
  )
}
