import { useEffect, useState } from 'react'
import { Film, FolderOpen, FolderPlus, Inbox, Layers, Loader2, PlaySquare, Sliders, X } from 'lucide-react'
import { api, createTelemetrySocket } from './api/client'
import { LoginGate } from './components/LoginGate'
import { LeftSidebar } from './components/LeftSidebar'
import { RightInspector } from './components/RightInspector'
import { SwimlaneCanvas } from './components/SwimlaneCanvas'
import { NLEEditorWorkspace } from './components/editor/NLEEditorWorkspace'
import { UpscaleStudioWorkspace } from './components/UpscaleStudioWorkspace'
import { MobileReviewDeck } from './components/MobileReviewDeck'
import { TopBar } from './components/TopBar'
import { AssetUploadModal } from './components/modals/AssetUploadModal'
import { CharacterMergeModal } from './components/modals/CharacterMergeModal'
import { CharacterSheetStudioModal } from './components/modals/CharacterSheetStudioModal'
import { CharacterTriageModal } from './components/modals/CharacterTriageModal'
import { DirectorInboxModal } from './components/modals/DirectorInboxModal'
import { DojoModal } from './components/modals/DojoModal'
import { KeyframeLightboxModal } from './components/modals/KeyframeLightboxModal'
import { NewProjectModal } from './components/modals/NewProjectModal'
import { StudioSettingsModal } from './components/modals/StudioSettingsModal'
import { VideoLightboxModal } from './components/modals/VideoLightboxModal'
import { useVideepoStore } from './store/useVideepoStore'

export function App() {
  const bootstrap = useVideepoStore((s) => s.bootstrap)
  const handleWsEvent = useVideepoStore((s) => s.handleWsEvent)
  const projects = useVideepoStore((s) => s.projects)
  const activeProjectId = useVideepoStore((s) => s.activeProjectId)
  const loadingProject = useVideepoStore((s) => s.loadingProject)
  const workspaceMode = useVideepoStore((s) => s.workspaceMode)
  const mobileDrawer = useVideepoStore((s) => s.mobileDrawer)
  const setMobileDrawer = useVideepoStore((s) => s.setMobileDrawer)
  const mobileView = useVideepoStore((s) => s.mobileView)
  const setMobileView = useVideepoStore((s) => s.setMobileView)
  const setShowDirectorInboxModal = useVideepoStore((s) => s.setShowDirectorInboxModal)
  const directorInbox = useVideepoStore((s) => s.directorInbox)
  const setShowNewProjectModal = useVideepoStore((s) => s.setShowNewProjectModal)
  const setCurrentUser = useVideepoStore((s) => s.setCurrentUser)
  const jobs = useVideepoStore((s) => s.jobs)
  const upsertJobs = useVideepoStore((s) => s.upsertJobs)
  const refreshSingleChunk = useVideepoStore((s) => s.refreshSingleChunk)
  const pushToast = useVideepoStore((s) => s.pushToast)
  const toasts = useVideepoStore((s) => s.toasts)
  const dismissToast = useVideepoStore((s) => s.dismissToast)
  const dismissAllErrors = useVideepoStore((s) => s.dismissAllErrors)
  const [authState, setAuthState] = useState<'checking' | 'authed' | 'login'>('checking')

  // Resizable desktop Left Sidebar & Right Inspector widths (persisted in localStorage)
  const [leftWidth, setLeftWidth] = useState<number>(() => {
    try {
      const saved = JSON.parse(window.localStorage.getItem('videepo_pane_layout_v1') || '{}')
      if (typeof saved.leftWidth === 'number') return Math.max(180, Math.min(440, saved.leftWidth))
    } catch {}
    return 256
  })
  const [rightWidth, setRightWidth] = useState<number>(() => {
    try {
      const saved = JSON.parse(window.localStorage.getItem('videepo_pane_layout_v1') || '{}')
      if (typeof saved.rightWidth === 'number') return Math.max(280, Math.min(640, saved.rightWidth))
    } catch {}
    return 340
  })
  const [resizingSide, setResizingSide] = useState<'left' | 'right' | null>(null)

  useEffect(() => {
    if (!resizingSide) return
    const onMove = (e: MouseEvent) => {
      if (resizingSide === 'left') {
        setLeftWidth(Math.max(180, Math.min(440, Math.round(e.clientX))))
      } else {
        setRightWidth(Math.max(280, Math.min(640, Math.round(window.innerWidth - e.clientX))))
      }
    }
    const onUp = () => setResizingSide(null)
    document.body.style.cursor = 'col-resize'
    document.body.style.userSelect = 'none'
    window.addEventListener('mousemove', onMove)
    window.addEventListener('mouseup', onUp)
    return () => {
      document.body.style.cursor = ''
      document.body.style.userSelect = ''
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mouseup', onUp)
    }
  }, [resizingSide])

  useEffect(() => {
    try {
      const prev = JSON.parse(window.localStorage.getItem('videepo_pane_layout_v1') || '{}')
      window.localStorage.setItem('videepo_pane_layout_v1', JSON.stringify({ ...prev, leftWidth, rightWidth }))
    } catch {}
  }, [leftWidth, rightWidth])

  const activeProject = projects.find((p) => p.id === activeProjectId) || null

  useEffect(() => {
    let cancelled = false
    api
      .getAuthMe()
      .then((res) => {
        if (cancelled) return
        if (res.authenticated) {
          setCurrentUser(res.user || null)
          setAuthState('authed')
          bootstrap()
        } else {
          setCurrentUser(null)
          setAuthState('login')
        }
      })
      .catch(() => {
        if (!cancelled) {
          setAuthState('authed')
          bootstrap()
        }
      })
    return () => {
      cancelled = true
    }
  }, [bootstrap])

  useEffect(() => {
    let ws: WebSocket | null = null
    let timer: number | undefined
    let closed = false

    const connect = () => {
      if (closed) return
      ws = createTelemetrySocket(handleWsEvent)
      ws.onclose = () => {
        if (!closed) {
          timer = window.setTimeout(connect, 2500)
        }
      }
      ws.onerror = () => ws?.close()
    }
    connect()

    return () => {
      closed = true
      if (timer) window.clearTimeout(timer)
      ws?.close()
    }
  }, [handleWsEvent])

  // Cross-pod active-job reconciliation: with 2 K3s replicas, the GPU leader pod may not be
  // the pod holding this browser's WebSocket. While any job is queued/running, poll GET /jobs
  // every 4s so completions/failures never appear stuck on "processing".
  const hasActiveJobs = jobs.some((j) => j.status === 'running' || j.status === 'queued')
  useEffect(() => {
    if (!activeProjectId || !hasActiveJobs) return
    let stopped = false
    const poll = async () => {
      if (stopped) return
      try {
        const list = await api.listJobs(activeProjectId)
        if (stopped || !Array.isArray(list)) return
        const prevMap = new Map(useVideepoStore.getState().jobs.map((j) => [j.id, j]))
        upsertJobs(list)
        for (const j of list) {
          const prev = prevMap.get(j.id)
          if (prev && (prev.status === 'running' || prev.status === 'queued')) {
            if (j.status === 'completed' && j.chunk_id) {
              refreshSingleChunk(j.chunk_id)
            } else if (j.status === 'failed') {
              const chunkTag =
                j.chunk_index != null ? `Chunk #${String(j.chunk_index).padStart(4, '0')} ` : ''
              pushToast(
                'error',
                `${chunkTag}${j.job_type} failed: ${j.error_message || j.stage_label || 'Unknown error'}`,
              )
            }
          }
        }
      } catch {
        // transient network hiccup — next tick retries
      }
    }
    const id = window.setInterval(poll, 4000)
    return () => {
      stopped = true
      window.clearInterval(id)
    }
  }, [activeProjectId, hasActiveJobs, upsertJobs, refreshSingleChunk, pushToast])

  if (authState === 'checking') {
    return (
      <div className="h-screen w-screen flex items-center justify-center bg-[#0c0e16] text-slate-300 gap-2 text-sm">
        <Loader2 className="w-4 h-4 text-violet-400 animate-spin" />
        Connecting to Videepo Studio...
      </div>
    )
  }

  if (authState === 'login') {
    return (
      <LoginGate
        onLoggedIn={() => {
          api.getAuthMe().then((r) => setCurrentUser(r.authenticated ? r.user : null)).catch(() => {})
          setAuthState('authed')
          bootstrap()
        }}
      />
    )
  }

  const isFullWidthNleLayout = Boolean(
    !loadingProject && activeProject && activeProject.project_mode !== 'upscale_only' && workspaceMode === 'editor',
  )

  const desktopLeftPane = (
    <>
      <div style={{ width: `${leftWidth}px` }} className="hidden lg:flex shrink-0 h-full">
        <LeftSidebar />
      </div>
      <div
        onMouseDown={() => setResizingSide('left')}
        onDoubleClick={() => setLeftWidth(256)}
        title="Drag to resize Projects & Cast sidebar (double-click to reset)"
        className={`hidden lg:block w-1.5 -mx-[3px] z-20 shrink-0 cursor-col-resize transition-colors ${
          resizingSide === 'left' ? 'bg-violet-400/80' : 'bg-transparent hover:bg-violet-400/50'
        }`}
      />
    </>
  )

  const desktopRightPane = activeProject ? (
    <>
      <div
        onMouseDown={() => setResizingSide('right')}
        onDoubleClick={() => setRightWidth(340)}
        title="Drag to resize Inspector / Director Chat panel (double-click to reset)"
        className={`hidden lg:block w-1.5 -mx-[3px] z-20 shrink-0 cursor-col-resize transition-colors ${
          resizingSide === 'right' ? 'bg-violet-400/80' : 'bg-transparent hover:bg-violet-400/50'
        }`}
      />
      <div style={{ width: `${rightWidth}px` }} className="hidden lg:flex shrink-0 h-full">
        <RightInspector project={activeProject} />
      </div>
    </>
  ) : null

  return (
    <div className="h-[100dvh] w-screen flex flex-col overflow-hidden bg-[#0c0e16] text-[#e8ecf8]">
      <TopBar />

      <div className="flex-1 min-h-0 flex overflow-hidden relative">
        {/* Desktop LeftSidebar (Resizable — embedded inside NLEEditorWorkspace when in Editor mode so timeline spans full width) */}
        {!isFullWidthNleLayout && desktopLeftPane}

        {/* Mobile/Tablet Slide-Over Left Drawer (Projects & Cast) */}
        {mobileDrawer === 'left' && (
          <div className="lg:hidden fixed inset-0 z-40 flex">
            <div className="relative z-10 h-full flex bg-[#10131e] shadow-2xl border-r border-[#27304d] max-w-[85vw]">
              <LeftSidebar />
              <button
                type="button"
                onClick={() => setMobileDrawer('none')}
                className="absolute top-2 right-2 z-20 p-1.5 rounded-lg bg-[#1a2036] text-slate-200 border border-[#2d385c] cursor-pointer"
                title="Close Projects & Cast"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div
              className="flex-1 bg-black/65 backdrop-blur-xs"
              onClick={() => setMobileDrawer('none')}
            />
          </div>
        )}

        {loadingProject ? (
          <main className="flex-1 studio-dot-grid flex items-center justify-center">
            <div className="flex items-center gap-2.5 text-sm text-slate-300 bg-[#131725] px-4 py-3 rounded-lg border border-[#272f4b]">
              <Loader2 className="w-4 h-4 text-violet-400 animate-spin" />
              Loading project timeline...
            </div>
          </main>
        ) : activeProject ? (
          activeProject.project_mode === 'upscale_only' ? (
            <UpscaleStudioWorkspace project={activeProject} />
          ) : (
            <>
              {/* Mobile Vertical Review Deck (< md when in review mode) */}
              {mobileView === 'review' && (
                <div className="md:hidden flex-1 min-w-0 flex overflow-hidden">
                  <MobileReviewDeck project={activeProject} />
                </div>
              )}

              {/* Full Studio Canvas (always visible on >= md, or on mobile when Timeline tab selected) */}
              <div
                className={`${
                  mobileView === 'review' ? 'hidden md:flex' : 'flex'
                } flex-1 min-w-0 overflow-hidden`}
              >
                {workspaceMode === 'editor' ? (
                  <NLEEditorWorkspace
                    project={activeProject}
                    leftPane={desktopLeftPane}
                    rightPane={desktopRightPane}
                  />
                ) : (
                  <SwimlaneCanvas project={activeProject} />
                )}
              </div>

              {/* Desktop RightInspector (Resizable — embedded inside NLEEditorWorkspace when in Editor mode) */}
              {!isFullWidthNleLayout && desktopRightPane}

              {/* Mobile/Tablet Slide-Over Right Drawer (Inspector) */}
              {mobileDrawer === 'right' && (
                <div className="lg:hidden fixed inset-0 z-40 flex justify-end">
                  <div
                    className="flex-1 bg-black/65 backdrop-blur-xs"
                    onClick={() => setMobileDrawer('none')}
                  />
                  <div className="relative z-10 h-full flex bg-[#111420] shadow-2xl border-l border-[#27304d] max-w-[92vw]">
                    <RightInspector project={activeProject} />
                    <button
                      type="button"
                      onClick={() => setMobileDrawer('none')}
                      className="absolute top-1.5 right-2 z-20 p-1.5 rounded-lg bg-[#1a2036] text-slate-200 border border-[#2d385c] cursor-pointer"
                      title="Close Inspector"
                    >
                      <X className="w-4 h-4" />
                    </button>
                  </div>
                </div>
              )}
            </>
          )
        ) : (
          <main className="flex-1 studio-dot-grid flex items-center justify-center p-6">
            <div className="max-w-md w-full rounded-2xl bg-[#121625]/95 border border-[#262e49] p-7 text-center shadow-2xl space-y-5">
              <div className="w-12 h-12 mx-auto rounded-xl bg-gradient-to-br from-violet-500 via-fuchsia-500 to-cyan-400 flex items-center justify-center shadow-lg shadow-violet-500/25">
                <Film className="w-6 h-6 text-white" />
              </div>
              <div>
                <h1 className="text-lg font-semibold text-white">Welcome to Videepo</h1>
                <p className="text-xs text-slate-400 mt-1.5 leading-relaxed">
                  Direct your ComfyUI video-to-video projects across 4 synchronized swimlanes powered by{' '}
                  <strong className="text-violet-300">FLUX.2 [dev]</strong> &{' '}
                  <strong className="text-emerald-300">LTX-2.3</strong> (with one-click switching to Qwen-Edit & Wan 2.2 VACE).
                </p>
              </div>
              <div className="flex gap-2.5 justify-center">
                <button
                  onClick={() => setShowNewProjectModal(true, 'new')}
                  className="px-4 py-2 rounded-lg bg-violet-600 hover:bg-violet-500 text-xs font-medium text-white flex items-center gap-1.5 cursor-pointer"
                >
                  <FolderPlus className="w-4 h-4" />
                  New Project
                </button>
              </div>
            </div>
          </main>
        )}
      </div>

      {/* Mobile Bottom Navigation Bar */}
      {activeProject && (
        <nav className="lg:hidden shrink-0 border-t border-[#23283d] bg-[#0e111c]/95 backdrop-blur-md px-2 pt-1.5 pb-[max(0.4rem,env(safe-area-inset-bottom))] grid grid-cols-5 gap-1 z-30">
          <button
            type="button"
            onClick={() => {
              setMobileView('review')
              setMobileDrawer('none')
            }}
            className={`py-1 rounded-lg flex flex-col items-center gap-0.5 text-[10px] cursor-pointer ${
              mobileView === 'review' && mobileDrawer === 'none'
                ? 'text-cyan-300 bg-cyan-500/10 font-semibold'
                : 'text-slate-400'
            }`}
          >
            <PlaySquare className="w-4 h-4" />
            <span>Review</span>
          </button>
          <button
            type="button"
            onClick={() => {
              setMobileView('studio')
              setMobileDrawer('none')
            }}
            className={`py-1 rounded-lg flex flex-col items-center gap-0.5 text-[10px] cursor-pointer ${
              mobileView === 'studio' && mobileDrawer === 'none'
                ? 'text-violet-300 bg-violet-500/10 font-semibold'
                : 'text-slate-400'
            }`}
          >
            <Layers className="w-4 h-4" />
            <span>Timeline</span>
          </button>
          <button
            type="button"
            onClick={() => setMobileDrawer(mobileDrawer === 'left' ? 'none' : 'left')}
            className={`py-1 rounded-lg flex flex-col items-center gap-0.5 text-[10px] cursor-pointer ${
              mobileDrawer === 'left' ? 'text-violet-300 bg-violet-500/10 font-semibold' : 'text-slate-400'
            }`}
          >
            <FolderOpen className="w-4 h-4" />
            <span>Projects</span>
          </button>
          <button
            type="button"
            onClick={() => setMobileDrawer(mobileDrawer === 'right' ? 'none' : 'right')}
            className={`py-1 rounded-lg flex flex-col items-center gap-0.5 text-[10px] cursor-pointer ${
              mobileDrawer === 'right' ? 'text-violet-300 bg-violet-500/10 font-semibold' : 'text-slate-400'
            }`}
          >
            <Sliders className="w-4 h-4" />
            <span>Inspect</span>
          </button>
          <button
            type="button"
            onClick={() => {
              setMobileDrawer('none')
              setShowDirectorInboxModal(true, 'inbox')
            }}
            className="py-1 rounded-lg flex flex-col items-center gap-0.5 text-[10px] text-slate-400 relative cursor-pointer"
          >
            <Inbox className="w-4 h-4" />
            <span>Inbox</span>
            {(directorInbox?.counts.open_total ?? 0) > 0 && (
              <span className="absolute top-0.5 right-3 w-2 h-2 rounded-full bg-amber-400" />
            )}
          </button>
        </nav>
      )}

      {/* Global Overlays */}
      <NewProjectModal />
      <AssetUploadModal />
      <CharacterTriageModal />
      <CharacterMergeModal />
      <CharacterSheetStudioModal />
      <DirectorInboxModal />
      <DojoModal />
      <StudioSettingsModal />
      <KeyframeLightboxModal />
      <VideoLightboxModal />

      {/* Toast Stack: transient info/success on top, persistent dismissible error tray on bottom-right */}
      {(() => {
        const infoToasts = toasts.filter((t) => t.kind !== 'error')
        const errorToasts = toasts.filter((t) => t.kind === 'error')
        if (infoToasts.length === 0 && errorToasts.length === 0) return null
        return (
          <div className="fixed bottom-16 lg:bottom-4 right-4 z-[60] flex flex-col gap-2 w-[calc(100vw-2rem)] max-w-sm pointer-events-none">
            {infoToasts.map((t) => (
              <div
                key={t.id}
                className={`pointer-events-auto px-3.5 py-2.5 rounded-lg border text-xs shadow-xl flex items-center justify-between gap-3 ${
                  t.kind === 'success'
                    ? 'bg-emerald-950/95 border-emerald-500/50 text-emerald-100'
                    : 'bg-[#171c2e]/95 border-[#323d5e] text-slate-100'
                }`}
              >
                <span className="leading-snug">{t.message}</span>
                <button
                  onClick={() => dismissToast(t.id)}
                  title="Dismiss"
                  className="text-slate-400 hover:text-white cursor-pointer shrink-0"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}

            {errorToasts.length > 0 && (
              <div className="pointer-events-auto rounded-xl border border-rose-500/55 bg-[#1b0b12]/95 backdrop-blur-md shadow-2xl overflow-hidden flex flex-col max-h-[45vh]">
                <div className="px-3 py-1.5 bg-rose-950/90 border-b border-rose-500/35 flex items-center justify-between gap-2">
                  <span className="text-[11px] font-semibold text-rose-200 tracking-wide">
                    Errors ({errorToasts.length})
                  </span>
                  <button
                    type="button"
                    onClick={dismissAllErrors}
                    className="px-2 py-0.5 rounded bg-rose-500/20 hover:bg-rose-500/35 border border-rose-400/40 text-[10px] font-medium text-rose-100 cursor-pointer"
                  >
                    Dismiss All
                  </button>
                </div>
                <div className="overflow-y-auto divide-y divide-rose-500/20">
                  {errorToasts.map((t) => (
                    <div
                      key={t.id}
                      className="px-3 py-2 text-xs text-rose-100 flex items-start justify-between gap-2.5"
                    >
                      <div className="min-w-0 flex-1 space-y-0.5">
                        <div className="leading-snug break-words">{t.message}</div>
                        {t.createdAt && (
                          <div className="text-[10px] text-rose-300/70 font-mono">
                            {new Date(t.createdAt).toLocaleTimeString([], {
                              hour: 'numeric',
                              minute: '2-digit',
                              second: '2-digit',
                            })}
                          </div>
                        )}
                      </div>
                      <button
                        type="button"
                        onClick={() => dismissToast(t.id)}
                        title="Dismiss error"
                        className="px-1.5 py-0.5 rounded bg-rose-900/60 hover:bg-rose-800/80 text-rose-200 hover:text-white text-[10px] flex items-center gap-0.5 cursor-pointer shrink-0"
                      >
                        <X className="w-3 h-3" />
                        Dismiss
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )
      })()}
    </div>
  )
}

export default App
