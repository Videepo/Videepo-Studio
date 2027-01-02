import { create } from 'zustand'
import { api } from '../api/client'
import {
  patchProjectNavState,
  readLastProjectId,
  readProjectNavState,
  writeLastProjectId,
} from '../utils/sessionMemory'
import type {
  Asset,
  AstraReport,
  AutopilotQualityProfile,
  CalibrationPreset,
  CharacterBibleResponse,
  Chunk,
  DirectorInboxResponse,
  DojoLesson,
  DojoMatrixTemplate,
  DojoSession,
  InspectorTarget,
  JobRecord,
  KeyframeLightboxState,
  MergeOutput,
  OutputInspectorTab,
  Project,
  PromptPreset,
  SeriesPoolSummary,
  SightingsResponse,
  SystemHealth,
  VideoLightboxState,
} from '../types/videepo'

interface Toast {
  id: string
  kind: 'info' | 'success' | 'error'
  message: string
  createdAt?: number
}

interface VideepoState {
  health: SystemHealth | null
  projects: Project[]
  activeProjectId: string | null
  chunks: Chunk[]
  assets: Asset[]
  characterBible: CharacterBibleResponse | null
  sightings: SightingsResponse | null
  astraReports: AstraReport[]
  dojoSessions: DojoSession[]
  dojoTemplates: DojoMatrixTemplate[]
  dojoLessons: DojoLesson[]
  calibrationPresets: CalibrationPreset[]
  presets: PromptPreset[]
  merges: MergeOutput[]
  jobs: JobRecord[]
  directorInbox: DirectorInboxResponse | null
  seriesPool: SeriesPoolSummary | null

  // UI selection & navigation
  selectedChunkIds: string[]
  lastClickedChunkIndex: number | null
  inspector: InspectorTarget
  outputTabByChunk: Record<string, OutputInspectorTab>
  activeMergeId: string | null
  keyframeCacheBust: Record<string, number>
  nleRevisionNonce: number
  scrollToChunkIndex: number | null

  // Overlays & modals
  videoLightbox: VideoLightboxState
  keyframeLightbox: KeyframeLightboxState
  showNewProjectModal: boolean
  newProjectModalTab: 'new' | 'import'
  showAssetModal: boolean
  assetModalDefaultKind: Asset['kind']
  showTriageModal: boolean
  showCharacterMergeModal: boolean
  sheetStudioFormId: string | null
  sheetStudioStyleProfileId: string | null
  showDojoModal: boolean
  dojoInitialChunkIds: string[]
  dojoInitialStage: 'keyframe' | 'video' | 'both'
  showSettingsModal: boolean
  settingsInitialTab: 'providers' | 'routing' | 'local' | 'doctor' | 'account'
  showDirectorInboxModal: boolean
  directorInboxInitialTab: 'inbox' | 'series'
  advancedInspectorMode: boolean
  workspaceMode: 'editor' | 'swimlanes'
  mobileDrawer: 'none' | 'left' | 'right'
  mobileView: 'review' | 'studio'
  autopilotQuality: AutopilotQualityProfile

  // Status
  currentUser: { id: string; username: string; display_name: string; role: string } | null
  loadingProject: boolean
  toasts: Toast[]

  // Actions
  setCurrentUser: (u: { id: string; username: string; display_name: string; role: string } | null) => void
  pushToast: (kind: Toast['kind'], message: string) => void
  dismissToast: (id: string) => void
  dismissAllErrors: () => void
  upsertJobs: (newJobs: JobRecord[]) => void

  bootstrap: () => Promise<void>
  refreshHealth: () => Promise<void>
  selectProject: (projectId: string) => Promise<void>
  refreshActiveProjectData: () => Promise<void>
  refreshCharacters: () => Promise<void>
  refreshSightings: () => Promise<void>
  refreshAstraReports: () => Promise<void>
  refreshDojo: () => Promise<void>
  refreshSingleChunk: (chunkId: string) => Promise<void>
  refreshDirectorInbox: () => Promise<void>
  refreshSeriesPool: () => Promise<void>

  // Selection helpers
  setInspector: (target: InspectorTarget) => void
  setOutputChunkTab: (chunkId: string, tab: OutputInspectorTab) => void
  toggleChunkSelection: (chunkId: string, chunkIndex: number, shiftKey: boolean) => void
  setSelectedChunkIds: (ids: string[]) => void
  selectChunkRangeExpression: (expr: string) => number
  selectAllChunks: () => void
  selectSceneChunks: (sceneIndex: number) => void
  clearChunkSelection: () => void
  setActiveMergeId: (mergeId: string | null) => void
  requestScrollToChunk: (chunkIndex: number | null) => void

  // Modal helpers
  setVideoLightbox: (state: VideoLightboxState) => void
  setKeyframeLightbox: (state: KeyframeLightboxState) => void
  setShowNewProjectModal: (open: boolean, tab?: 'new' | 'import') => void
  openAssetModal: (kind?: Asset['kind']) => void
  closeAssetModal: () => void
  setShowTriageModal: (open: boolean) => void
  setShowCharacterMergeModal: (open: boolean) => void
  setSheetStudioFormId: (formId: string | null, styleProfileId?: string | null) => void
  openDojoModal: (opts?: { chunkIds?: string[]; stage?: 'keyframe' | 'video' | 'both' }) => void
  closeDojoModal: () => void
  setShowSettingsModal: (open: boolean, tab?: 'providers' | 'routing' | 'local' | 'doctor' | 'account') => void
  setShowDirectorInboxModal: (open: boolean, tab?: 'inbox' | 'series') => void
  setWorkspaceMode: (mode: 'editor' | 'swimlanes') => void
  setAdvancedInspectorMode: (advanced: boolean) => void
  setMobileDrawer: (drawer: 'none' | 'left' | 'right') => void
  setMobileView: (view: 'review' | 'studio') => void
  setAutopilotQuality: (q: AutopilotQualityProfile) => void

  // State patchers (from API & WebSocket)
  upsertProject: (proj: Project) => void
  replaceChunk: (chunk: Chunk) => void
  bumpKeyframeCache: (chunkId: string) => void
  handleWsEvent: (evt: { event: string; data: any }) => void
}

export const useVideepoStore = create<VideepoState>((set, get) => ({
  health: null,
  projects: [],
  activeProjectId: null,
  chunks: [],
  assets: [],
  characterBible: null,
  sightings: null,
  astraReports: [],
  dojoSessions: [],
  dojoTemplates: [],
  dojoLessons: [],
  calibrationPresets: [],
  presets: [],
  merges: [],
  jobs: [],
  directorInbox: null,
  seriesPool: null,

  selectedChunkIds: [],
  lastClickedChunkIndex: null,
  inspector: { kind: 'none' },
  outputTabByChunk: {},
  activeMergeId: null,
  keyframeCacheBust: {},
  nleRevisionNonce: 0,
  scrollToChunkIndex: null,

  videoLightbox: null,
  keyframeLightbox: null,
  showNewProjectModal: false,
  newProjectModalTab: 'new',
  showAssetModal: false,
  assetModalDefaultKind: 'character_sheet',
  showTriageModal: false,
  showCharacterMergeModal: false,
  sheetStudioFormId: null,
  sheetStudioStyleProfileId: null,
  showDojoModal: false,
  dojoInitialChunkIds: [],
  dojoInitialStage: 'video',
  showSettingsModal: false,
  settingsInitialTab: 'providers',
  showDirectorInboxModal: false,
  directorInboxInitialTab: 'inbox',
  advancedInspectorMode: (() => {
    try {
      return localStorage.getItem('videepo_advanced_inspector') === '1'
    } catch {
      return false
    }
  })(),
  workspaceMode: (() => {
    try {
      return localStorage.getItem('videepo_workspace_mode') === 'swimlanes' ? 'swimlanes' : 'editor'
    } catch {
      return 'editor'
    }
  })(),
  mobileDrawer: 'none',
  mobileView: 'review',
  autopilotQuality: 'cinema_qa',

  currentUser: null,
  loadingProject: false,
  toasts: [],

  setCurrentUser: (currentUser) => set({ currentUser }),
  pushToast: (kind, message) => {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 6)}`
    const createdAt = Date.now()
    set((s) => {
      if (kind === 'error') {
        const errors = s.toasts.filter((t) => t.kind === 'error').slice(-24)
        const nonErrors = s.toasts.filter((t) => t.kind !== 'error')
        return { toasts: [...nonErrors, ...errors, { id, kind, message, createdAt }] }
      }
      const errors = s.toasts.filter((t) => t.kind === 'error')
      const nonErrors = s.toasts.filter((t) => t.kind !== 'error').slice(-2)
      return { toasts: [...nonErrors, { id, kind, message, createdAt }, ...errors] }
    })
    if (kind !== 'error') {
      setTimeout(() => {
        set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }))
      }, 4500)
    }
  },

  dismissToast: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
  dismissAllErrors: () => set((s) => ({ toasts: s.toasts.filter((t) => t.kind !== 'error') })),
  upsertJobs: (newJobs) => {
    if (!newJobs || newJobs.length === 0) return
    set((s) => {
      let jobs = [...s.jobs]
      for (const job of newJobs) {
        const idx = jobs.findIndex((j) => j.id === job.id)
        if (idx >= 0) jobs[idx] = job
        else jobs = [job, ...jobs]
      }
      return { jobs: jobs.slice(0, 150) }
    })
  },

  refreshHealth: async () => {
    try {
      const health = await api.getHealth()
      set({ health })
    } catch {
      // keep existing
    }
  },

  bootstrap: async () => {
    // Load health in the background — never block project/timeline startup on 6s GPU/model probes!
    void get().refreshHealth()
    try {
      const projects = await api.listProjects()
      set({ projects })
      if (projects.length > 0) {
        const savedId = readLastProjectId()
        const target = savedId && projects.some((p) => p.id === savedId) ? savedId : projects[0].id
        await get().selectProject(target)
      }
    } catch (err: any) {
      get().pushToast('error', `Failed to initialize Videepo: ${err.message}`)
    }
  },

  selectProject: async (projectId) => {
    writeLastProjectId(projectId)
    set({
      activeProjectId: projectId,
      mobileDrawer: 'none',
      loadingProject: true,
      selectedChunkIds: [],
      lastClickedChunkIndex: null,
      inspector: { kind: 'source_video' },
      outputTabByChunk: {},
      activeMergeId: null,
    })
    try {
      // Phase 1 (critical path, ~100ms): unblock the timeline & saved scroll position immediately
      const [proj, chunks, characterBible, jobs] = await Promise.all([
        api.getProject(projectId),
        api.listChunks(projectId),
        api.listCharacters(projectId),
        api.listJobs(projectId),
      ])
      if (get().activeProjectId !== projectId) return

      const savedNav = readProjectNavState(projectId)
      const chunkIdSet = new Set(chunks.map((c) => c.id))
      const restoredSelected = (savedNav.selectedChunkIds || []).filter((id) => chunkIdSet.has(id))
      let restoredInspector: InspectorTarget = { kind: 'source_video' }
      if (savedNav.inspector) {
        const si = savedNav.inspector
        if ((si.kind === 'output_chunk' || si.kind === 'source_chunk') && chunkIdSet.has(si.chunkId)) {
          restoredInspector = si
        } else if (si.kind === 'source_video' || si.kind === 'none') {
          restoredInspector = si
        }
      }
      const lastChunk =
        restoredSelected.length > 0
          ? chunks.find((c) => c.id === restoredSelected[restoredSelected.length - 1])
          : restoredInspector.kind === 'output_chunk' || restoredInspector.kind === 'source_chunk'
            ? chunks.find((c) => c.id === restoredInspector.chunkId)
            : null
      set((s) => ({
        projects: s.projects.map((p) => (p.id === proj.id ? proj : p)),
        chunks,
        characterBible,
        jobs,
        selectedChunkIds: restoredSelected,
        lastClickedChunkIndex: lastChunk ? lastChunk.chunk_index : null,
        inspector: restoredInspector,
        loadingProject: false,
      }))

      // Phase 2 (background hydration): load secondary drawers/modals without blocking first paint
      void Promise.all([
        api.listAssets(projectId).catch(() => []),
        api.listSightings(projectId).catch(() => null),
        api.listAstraReports(projectId).catch(() => []),
        api.listDojoSessions(projectId).catch(() => ({ sessions: [], templates: [] })),
        api.listCalibrationPresets(projectId).catch(() => ({ presets: [] })),
        api.listDojoPlaybook(projectId).catch(() => ({ lessons: [] })),
        api.listPresets(projectId).catch(() => []),
        api.listMerges(projectId).catch(() => []),
        api.getDirectorInbox(projectId).catch(() => null),
        api.getSeriesPool(projectId).catch(() => null),
      ]).then(([assets, sightings, astraReports, dojoData, calPresets, pbData, presets, merges, directorInbox, seriesPool]) => {
        if (get().activeProjectId !== projectId) return
        set((s) => ({
          assets,
          sightings,
          astraReports,
          dojoSessions: dojoData.sessions,
          dojoTemplates: dojoData.templates,
          dojoLessons: pbData.lessons,
          calibrationPresets: calPresets.presets,
          presets,
          merges,
          directorInbox,
          seriesPool,
          activeMergeId: merges.length > 0 ? merges[0].id : null,
          inspector:
            savedNav.inspector && savedNav.inspector.kind === 'merge' && merges.some((m) => m.id === (savedNav.inspector as { kind: 'merge'; mergeId: string }).mergeId)
              ? savedNav.inspector
              : s.inspector,
        }))
      })
    } catch (err: any) {
      set({ loadingProject: false })
      get().pushToast('error', `Failed to load project: ${err.message}`)
    }
  },

  refreshActiveProjectData: async () => {
    const pid = get().activeProjectId
    if (!pid) return
    try {
      const [proj, chunks, assets, characterBible, sightings, astraReports, dojoData, calPresets, pbData, presets, merges, jobs, directorInbox, seriesPool] = await Promise.all([
        api.getProject(pid),
        api.listChunks(pid),
        api.listAssets(pid),
        api.listCharacters(pid),
        api.listSightings(pid),
        api.listAstraReports(pid),
        api.listDojoSessions(pid),
        api.listCalibrationPresets(pid),
        api.listDojoPlaybook(pid),
        api.listPresets(pid),
        api.listMerges(pid),
        api.listJobs(pid),
        api.getDirectorInbox(pid).catch(() => null),
        api.getSeriesPool(pid).catch(() => null),
      ])
      set((s) => ({
        projects: s.projects.some((p) => p.id === proj.id)
          ? s.projects.map((p) => (p.id === proj.id ? proj : p))
          : [proj, ...s.projects],
        chunks,
        assets,
        characterBible,
        sightings,
        astraReports,
        dojoSessions: dojoData.sessions,
        dojoTemplates: dojoData.templates,
        dojoLessons: pbData.lessons,
        calibrationPresets: calPresets.presets,
        presets,
        merges,
        jobs,
        directorInbox,
        seriesPool,
        activeMergeId:
          s.activeMergeId && merges.some((m) => m.id === s.activeMergeId)
            ? s.activeMergeId
            : merges[0]?.id || null,
      }))
    } catch {
      // ignore transient refresh failure
    }
  },

  refreshCharacters: async () => {
    const pid = get().activeProjectId
    if (!pid) return
    try {
      const characterBible = await api.listCharacters(pid)
      set({ characterBible })
    } catch {
      // ignore
    }
  },

  refreshSightings: async () => {
    const pid = get().activeProjectId
    if (!pid) return
    try {
      const [sightings, characterBible] = await Promise.all([
        api.listSightings(pid),
        api.listCharacters(pid),
      ])
      set({ sightings, characterBible })
    } catch {
      // ignore
    }
  },

  refreshAstraReports: async () => {
    const pid = get().activeProjectId
    if (!pid) return
    try {
      const astraReports = await api.listAstraReports(pid)
      set({ astraReports })
    } catch {
      // ignore
    }
  },

  refreshDojo: async () => {
    const pid = get().activeProjectId
    if (!pid) return
    try {
      const [dojoData, calPresets, pbData] = await Promise.all([
        api.listDojoSessions(pid),
        api.listCalibrationPresets(pid),
        api.listDojoPlaybook(pid),
      ])
      set({
        dojoSessions: dojoData.sessions,
        dojoTemplates: dojoData.templates,
        dojoLessons: pbData.lessons,
        calibrationPresets: calPresets.presets,
      })
    } catch {
      // ignore
    }
  },

  refreshSingleChunk: async (chunkId) => {
    const pid = get().activeProjectId
    if (!pid) return
    try {
      const [proj, chunks] = await Promise.all([api.getProject(pid), api.listChunks(pid)])
      set((s) => ({
        projects: s.projects.map((p) => (p.id === proj.id ? proj : p)),
        chunks,
      }))
    } catch {
      // ignore
    }
  },

  setInspector: (inspector) => {
    const chunkId =
      inspector.kind === 'source_chunk' || inspector.kind === 'output_chunk'
        ? inspector.chunkId
        : null
    const pid = get().activeProjectId
    if (pid) patchProjectNavState(pid, { inspector })
    if (inspector.kind === 'output_chunk' && inspector.tab) {
      const explicitTab = inspector.tab
      set((s) => {
        const found = s.chunks.find((c) => c.id === inspector.chunkId)
        return {
          inspector,
          outputTabByChunk: { ...s.outputTabByChunk, [inspector.chunkId]: explicitTab },
          ...(found ? { lastClickedChunkIndex: found.chunk_index } : {}),
        }
      })
      return
    }
    if (chunkId) {
      const found = get().chunks.find((c) => c.id === chunkId)
      set({
        inspector,
        ...(found ? { lastClickedChunkIndex: found.chunk_index } : {}),
      })
    } else {
      set({ inspector })
    }
  },

  setOutputChunkTab: (chunkId, tab) =>
    set((s) => ({
      outputTabByChunk: { ...s.outputTabByChunk, [chunkId]: tab },
      inspector:
        s.inspector.kind === 'output_chunk' && s.inspector.chunkId === chunkId
          ? { kind: 'output_chunk', chunkId, tab }
          : s.inspector,
    })),

  toggleChunkSelection: (chunkId, chunkIndex, shiftKey) => {
    const { chunks, selectedChunkIds, lastClickedChunkIndex } = get()
    if (shiftKey && lastClickedChunkIndex !== null) {
      const lo = Math.min(lastClickedChunkIndex, chunkIndex)
      const hi = Math.max(lastClickedChunkIndex, chunkIndex)
      const rangeIds = chunks
        .filter((c) => c.chunk_index >= lo && c.chunk_index <= hi)
        .map((c) => c.id)
      const merged = Array.from(new Set([...selectedChunkIds, ...rangeIds]))
      set({ selectedChunkIds: merged, lastClickedChunkIndex: chunkIndex })
      return
    }
    const exists = selectedChunkIds.includes(chunkId)
    const next = exists
      ? selectedChunkIds.filter((id) => id !== chunkId)
      : [...selectedChunkIds, chunkId]
    set({ selectedChunkIds: next, lastClickedChunkIndex: chunkIndex })
    const pid = get().activeProjectId
    if (pid) patchProjectNavState(pid, { selectedChunkIds: next })
  },

  setSelectedChunkIds: (ids) => {
    const uniq = Array.from(new Set(ids))
    set({ selectedChunkIds: uniq })
    const pid = get().activeProjectId
    if (pid) patchProjectNavState(pid, { selectedChunkIds: uniq })
  },

  selectChunkRangeExpression: (expr) => {
    const { chunks } = get()
    const targetIndices = new Set<number>()
    for (const token of expr.split(',')) {
      const t = token.trim()
      if (!t) continue
      if (t.includes('-')) {
        const [aStr, bStr] = t.split('-', 2)
        const a = parseInt(aStr.trim(), 10)
        const b = parseInt(bStr.trim(), 10)
        if (!Number.isNaN(a) && !Number.isNaN(b)) {
          const lo = Math.min(a, b)
          const hi = Math.max(a, b)
          for (let i = lo; i <= hi; i++) targetIndices.add(i)
        }
      } else {
        const n = parseInt(t, 10)
        if (!Number.isNaN(n)) targetIndices.add(n)
      }
    }
    if (targetIndices.size === 0) return 0
    const matched = chunks.filter((c) => targetIndices.has(c.chunk_index))
    if (matched.length === 0) return 0
    set({
      selectedChunkIds: matched.map((c) => c.id),
      lastClickedChunkIndex: matched[matched.length - 1].chunk_index,
      scrollToChunkIndex: matched[0].chunk_index,
    })
    return matched.length
  },

  selectAllChunks: () => set((s) => ({ selectedChunkIds: s.chunks.map((c) => c.id) })),

  selectSceneChunks: (sceneIndex) =>
    set((s) => ({
      selectedChunkIds: Array.from(
        new Set([
          ...s.selectedChunkIds,
          ...s.chunks.filter((c) => c.scene_index === sceneIndex).map((c) => c.id),
        ]),
      ),
    })),

  clearChunkSelection: () => set({ selectedChunkIds: [], lastClickedChunkIndex: null }),

  setActiveMergeId: (activeMergeId) => set({ activeMergeId }),
  requestScrollToChunk: (scrollToChunkIndex) => set({ scrollToChunkIndex }),

  setVideoLightbox: (videoLightbox) => set({ videoLightbox }),
  setKeyframeLightbox: (keyframeLightbox) => set({ keyframeLightbox }),
  setShowNewProjectModal: (showNewProjectModal, tab) =>
    set((s) => ({
      showNewProjectModal,
      newProjectModalTab: tab ?? s.newProjectModalTab,
    })),
  openAssetModal: (kind = 'character_sheet') =>
    set({ showAssetModal: true, assetModalDefaultKind: kind }),
  closeAssetModal: () => set({ showAssetModal: false }),
  setShowTriageModal: (showTriageModal) => set({ showTriageModal }),
  setShowCharacterMergeModal: (showCharacterMergeModal) => set({ showCharacterMergeModal }),
  setSheetStudioFormId: (sheetStudioFormId, styleProfileId = null) =>
    set({
      sheetStudioFormId,
      sheetStudioStyleProfileId: sheetStudioFormId ? styleProfileId ?? null : null,
    }),
  openDojoModal: (opts) =>
    set((s) => ({
      showDojoModal: true,
      dojoInitialChunkIds: opts?.chunkIds ?? s.selectedChunkIds.slice(0, 3),
      dojoInitialStage: opts?.stage ?? 'video',
    })),
  closeDojoModal: () => set({ showDojoModal: false }),
  setShowSettingsModal: (open, tab) =>
    set((s) => ({
      showSettingsModal: open,
      settingsInitialTab: tab ?? s.settingsInitialTab,
    })),
  setAdvancedInspectorMode: (advancedInspectorMode) => {
    try {
      localStorage.setItem('videepo_advanced_inspector', advancedInspectorMode ? '1' : '0')
    } catch {
      // ignore
    }
    set({ advancedInspectorMode })
  },
  setWorkspaceMode: (workspaceMode) => {
    try {
      localStorage.setItem('videepo_workspace_mode', workspaceMode)
    } catch {
      // ignore
    }
    set({ workspaceMode })
  },
  setMobileDrawer: (mobileDrawer) => set({ mobileDrawer }),
  setMobileView: (mobileView) => set({ mobileView }),
  setAutopilotQuality: (autopilotQuality) => set({ autopilotQuality }),

  upsertProject: (proj) =>
    set((s) => ({
      projects: s.projects.some((p) => p.id === proj.id)
        ? s.projects.map((p) => (p.id === proj.id ? proj : p))
        : [proj, ...s.projects],
    })),

  replaceChunk: (chunk) =>
    set((s) => ({
      chunks: s.chunks.map((c) => (c.id === chunk.id ? chunk : c)),
    })),

  bumpKeyframeCache: (chunkId) =>
    set((s) => ({
      keyframeCacheBust: { ...s.keyframeCacheBust, [chunkId]: Date.now() },
    })),

  refreshDirectorInbox: async () => {
    const pid = get().activeProjectId
    if (!pid) return
    try {
      const directorInbox = await api.getDirectorInbox(pid)
      set({ directorInbox })
    } catch {
      // keep existing
    }
  },

  refreshSeriesPool: async () => {
    const pid = get().activeProjectId
    if (!pid) return
    try {
      const seriesPool = await api.getSeriesPool(pid)
      set({ seriesPool })
    } catch {
      // keep existing
    }
  },

  setShowDirectorInboxModal: (open, tab) =>
    set((s) => ({
      showDirectorInboxModal: open,
      directorInboxInitialTab: tab || s.directorInboxInitialTab,
    })),

  handleWsEvent: (evt) => {
    const pid = get().activeProjectId
    if (!evt || !evt.event) return

    if (evt.event === 'job_updated') {
      const job = evt.data as JobRecord
      if (job.project_id !== pid) return
      set((s) => {
        const exists = s.jobs.some((j) => j.id === job.id)
        const jobs = exists ? s.jobs.map((j) => (j.id === job.id ? job : j)) : [job, ...s.jobs]
        return { jobs: jobs.slice(0, 150) }
      })
      if (job.status === 'failed') {
        const chunkTag =
          job.chunk_index != null ? `Chunk #${String(job.chunk_index).padStart(4, '0')} ` : ''
        get().pushToast(
          'error',
          `${chunkTag}${job.job_type} failed: ${job.error_message || job.stage_label || 'Unknown error'}`,
        )
      }
      if (job.status === 'canceled') {
        get().pushToast('info', `Stopped ${job.job_type} job`)
      }
    } else if (evt.event === 'project_updated' && evt.data?.project_id === pid) {
      get().refreshActiveProjectData()
      if (evt.data?.reason === 'split_completed') {
        get().pushToast('success', 'Source video split into timeline chunks!')
      }
    } else if (evt.event === 'chunk_updated' && evt.data?.project_id === pid) {
      get().refreshSingleChunk(evt.data.chunk_id)
    } else if (evt.event === 'characters_updated' && evt.data?.project_id === pid) {
      get().refreshCharacters()
      get().pushToast('success', 'Character Sheet Studio generated a new Target Bank view!')
    } else if (evt.event === 'sightings_updated' && evt.data?.project_id === pid) {
      get().refreshSightings()
    } else if (evt.event === 'astra_report_created' && evt.data?.project_id === pid) {
      get().refreshAstraReports()
      const rt = String(evt.data?.report_type || 'report').replace('_', ' ')
      get().pushToast('success', `GPT-6.3 Astra ${rt} ready!`)
    } else if (evt.event === 'dojo_updated' && evt.data?.project_id === pid) {
      get().refreshDojo()
    } else if (evt.event === 'settings_updated') {
      get().refreshHealth()
    } else if (evt.event === 'director_inbox_updated') {
      get().refreshDirectorInbox()
    } else if (evt.event === 'nle_updated' && evt.data?.project_id === pid) {
      set((s) => ({ nleRevisionNonce: s.nleRevisionNonce + 1 }))
      if (evt.data?.clean_plate_take_id && evt.data?.chunk_id) {
        get().refreshSingleChunk(evt.data.chunk_id)
      }
      const tr = evt.data?.track || 'G2'
      get().pushToast(
        'success',
        evt.data?.clean_plate_take_id
          ? `Replacement published onto ${tr} (+ G1 Clean Plate)!`
          : `Style Shift layer published onto ${tr}!`,
      )
    } else if (evt.event === 'merge_created' && evt.data?.project_id === pid) {
      get().refreshActiveProjectData().then(() => {
        if (evt.data?.merge_id) {
          set({ activeMergeId: evt.data.merge_id, inspector: { kind: 'merge', mergeId: evt.data.merge_id } })
        }
        get().pushToast('success', 'Merged video & Side-by-Side reference ready!')
      })
    }
  },
}))

/** Pause all other inline <video> players when a new one starts playing so audio never overlaps. */
export function pauseOtherInlineVideos(current: HTMLVideoElement | null) {
  const all = document.querySelectorAll<HTMLVideoElement>('video[data-inline-player="true"]')
  all.forEach((v) => {
    if (v !== current && !v.paused) {
      v.pause()
    }
  })
}

export function formatTimecode(sec: number): string {
  const s = Math.max(0, sec)
  const mins = Math.floor(s / 60)
  const rem = s - mins * 60
  return `${String(mins).padStart(2, '0')}:${rem.toFixed(1).padStart(4, '0')}`
}

/**
 * Smart per-chunk default tab for Swimlane 3 (Output Chunk):
 *  1) Active running/queued job takes priority (keyframe vs video)
 *  2) Explicit per-chunk tab if the user clicked KF/Clip or toggled the tab on this chunk
 *  3) Natural pipeline progression: rendered clip / favorited keyframe / chained sub-chunk -> 'clip',
 *     otherwise still styling/iterating keyframe -> 'keyframe'.
 */
export function resolveOutputInspectorTab(
  chunk: Chunk,
  explicitTab?: OutputInspectorTab,
  rememberedTab?: OutputInspectorTab,
  activeKfJob?: JobRecord,
  activeVidJob?: JobRecord,
): OutputInspectorTab {
  if (explicitTab) return explicitTab
  if (activeVidJob && (activeVidJob.status === 'running' || activeVidJob.status === 'queued')) return 'clip'
  if (activeKfJob && (activeKfJob.status === 'running' || activeKfJob.status === 'queued')) return 'keyframe'
  if (rememberedTab) return rememberedTab
  if (chunk.video_takes.length > 0) return 'clip'
  const activeKf = chunk.keyframe_takes.find((t) => t.is_active) || chunk.keyframe_takes[0]
  if (activeKf?.is_favorite) return 'clip'
  if (chunk.sub_chunk_index > 0 && chunk.continuity_mode === 'chain') return 'clip'
  return 'keyframe'
}
