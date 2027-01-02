import type {
  AnchorMode,
  Asset,
  AstraReport,
  AutopilotQualityProfile,
  BuiltinStylePreset,
  CalibrationPreset,
  Character,
  CharacterBibleResponse,
  CharacterForm,
  CharacterFormStyleSettings,
  CharacterFormType,
  CharacterMedia,
  CharacterSighting,
  Chunk,
  ControlMode,
  DojoLesson,
  DojoMatrixTemplate,
  DojoSession,
  DuplicateCharacterGroup,
  ImageModelId,
  IntroMatcherScanResponse,
  JobRecord,
  MergeOutput,
  Project,
  PromptPreset,
  RouteRules,
  SightingsResponse,
  StudioImageModelId,
  StudioSettingsResponse,
  StyleProfile,
  StyleShiftBeat,
  StyleShiftBlockingMode,
  StyleShiftPropShape,
  StyleShiftScope,
  StyleShiftTransition,
  SystemDoctorReport,
  SystemHealth,
  VfxCapabilities,
  VfxShotContract,
  VfxVerifyReport,
  VideoModelId,
  ViewAngle,
} from '../types/videepo'

const API_BASE = '/api/v1'

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
      ...(init?.headers || {}),
    },
  })
  if (!res.ok) {
    let msg = `HTTP ${res.status}`
    const rawText = await res.text().catch(() => '')
    if (rawText) {
      try {
        const data = JSON.parse(rawText)
        if (typeof data.detail === 'string') {
          msg = data.detail
        } else if (Array.isArray(data.detail)) {
          msg = data.detail
            .map((e: any) => {
              if (typeof e === 'string') return e
              const loc = Array.isArray(e?.loc) ? e.loc.slice(1).join('.') : ''
              return loc ? `${loc}: ${e?.msg || JSON.stringify(e)}` : e?.msg || JSON.stringify(e)
            })
            .join('; ')
        } else {
          msg = JSON.stringify(data.detail ?? data)
        }
      } catch {
        msg = rawText.slice(0, 300)
      }
    }
    throw new Error(msg)
  }
  return res.json()
}

export const mediaUrl = {
  sourceVideo: (projectId: string, bust?: string | number) =>
    `${API_BASE}/media/source/${projectId}${bust ? `?v=${bust}` : ''}`,
  upscaleVideo: (projectId: string, runId: string, download = false) =>
    `${API_BASE}/projects/${projectId}/upscales/${runId}/video${download ? '?download=true' : ''}`,
  chunkSource: (chunkId: string) => `${API_BASE}/media/chunk-source/${chunkId}`,
  chunkKeyframe: (chunkId: string, bust?: string | number) =>
    `${API_BASE}/media/chunk-keyframe/${chunkId}${bust ? `?v=${bust}` : ''}`,
  keyframeTake: (takeId: string) => `${API_BASE}/media/keyframe-take/${takeId}`,
  videoTake: (takeId: string) => `${API_BASE}/media/video-take/${takeId}`,
  videoTakePoster: (takeId: string) => `${API_BASE}/media/video-take/${takeId}/poster`,
  asset: (assetId: string) => `${API_BASE}/media/asset/${assetId}`,
  characterMedia: (mediaId: string, bust?: string | number) =>
    `${API_BASE}/media/character-media/${mediaId}${bust ? `?v=${bust}` : ''}`,
  sighting: (sightingId: string, mode: 'crop' | 'full' = 'crop', bust?: string | number) => {
    const params = new URLSearchParams()
    if (mode === 'full') params.set('mode', 'full')
    if (bust !== undefined && bust !== '') params.set('v', String(bust))
    const qs = params.toString()
    return `${API_BASE}/media/sighting/${sightingId}${qs ? `?${qs}` : ''}`
  },
  loraDatasetExport: (formId: string) => `${API_BASE}/character-forms/${formId}/lora-dataset/export`,
  merge: (mergeId: string, variant: 'rendered' | 'source_ref') =>
    `${API_BASE}/media/merge/${mergeId}/${variant}`,
  dojoTrial: (trialId: string, chunkId?: string) =>
    `${API_BASE}/media/dojo-trial/${trialId}${chunkId ? `?chunk_id=${encodeURIComponent(chunkId)}` : ''}`,
  dojoTrialSheet: (trialId: string) => `${API_BASE}/media/dojo-trial/${trialId}/sheet`,
  introMatchPreview: (projectId: string, filename: string) =>
    `${API_BASE}/media/intro-match-preview/${projectId}/${encodeURIComponent(filename)}`,
  nleTakeProxy: (takeId: string) => `${API_BASE}/media/nle-proxy/take/${takeId}`,
  nleSourceProxy: (chunkId: string) => `${API_BASE}/media/nle-proxy/source/${chunkId}`,
  nleLayerMedia: (projectId: string, filename: string) =>
    `${API_BASE}/media/nle-layer/${projectId}/${encodeURIComponent(filename)}`,
  nleLayerPreview: (projectId: string, filename: string) =>
    `${API_BASE}/media/nle-layer-preview/${projectId}/${encodeURIComponent(filename)}`,
}

export const api = {
  getHealth: () => req<SystemHealth>('/system/health'),
  getSystemDoctor: (tierOverride?: string) =>
    req<SystemDoctorReport>(
      tierOverride && tierOverride !== 'auto'
        ? `/system/doctor?tier_override=${encodeURIComponent(tierOverride)}`
        : '/system/doctor',
    ),
  freeSystemVram: () => req<SystemHealth>('/system/free-vram', { method: 'POST' }),
  wakeSystemVision: () => req<{ ok: boolean; action: string; health: SystemHealth }>('/system/vision/wake', { method: 'POST' }),
  sleepSystemVision: () => req<{ ok: boolean; health: SystemHealth }>('/system/vision/sleep', { method: 'POST' }),

  // Projects
  listProjects: () => req<Project[]>('/projects'),
  getProject: (projectId: string) => req<Project>(`/projects/${projectId}`),
  createProject: (body: {
    name: string
    description?: string
    project_mode?: 'restyle' | 'upscale_only'
    width?: number
    height?: number
    effective_fps?: number
    max_chunk_frames?: number
    detector?: 'transnetv2' | 'adaptive' | 'content'
    color_match_method?: 'mkl' | 'hm-mvgd-hm' | 'reinhard'
    control_mode?: ControlMode
    whisper_model?: 'tiny.en' | 'base.en' | 'small.en' | 'small' | 'medium.en' | 'medium'
    auto_transcribe?: boolean
    default_image_model?: ImageModelId
    default_video_model?: VideoModelId
  }) => req<Project>('/projects', { method: 'POST', body: JSON.stringify(body) }),
  importProject: (body: {
    name: string
    work_dir: string
    default_image_model?: ImageModelId
    default_video_model?: VideoModelId
  }) =>
    req<{ project: Project; import_summary: Record<string, any> }>('/projects/import', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  updateProject: (projectId: string, patch: Partial<Project>) =>
    req<Project>(`/projects/${projectId}`, { method: 'PATCH', body: JSON.stringify(patch) }),
  deleteProject: (projectId: string) =>
    req<{ deleted: boolean }>(`/projects/${projectId}`, { method: 'DELETE' }),

  // Source Video
  uploadSourceVideo: (projectId: string, file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return req<Project>(`/projects/${projectId}/source/upload`, { method: 'POST', body: fd })
  },
  attachSourceVideo: (projectId: string, filePath: string) =>
    req<Project>(`/projects/${projectId}/source/attach`, {
      method: 'POST',
      body: JSON.stringify({ file_path: filePath }),
    }),
  deleteSourceVideo: (projectId: string, clearChunks = true) =>
    req<Project>(`/projects/${projectId}/source?clear_chunks=${clearChunks}`, { method: 'DELETE' }),
  processSourceVideo: (
    projectId: string,
    opts?: {
      width?: number
      height?: number
      effective_fps?: number
      detector?: 'transnetv2' | 'adaptive' | 'content'
      threshold?: number
      min_scene_frames?: number
      max_chunk_frames?: number
      overwrite?: boolean
    },
  ) =>
    req<{ job: JobRecord }>(`/projects/${projectId}/process`, {
      method: 'POST',
      body: JSON.stringify(opts || {}),
    }),
  transcribeProject: (
    projectId: string,
    opts?: {
      model_size?: 'tiny.en' | 'base.en' | 'small.en' | 'small' | 'medium.en' | 'medium'
      language?: string
      force?: boolean
    },
  ) =>
    req<{ job: JobRecord }>(`/projects/${projectId}/transcribe`, {
      method: 'POST',
      body: JSON.stringify(opts || {}),
    }),
  getTranscript: (projectId: string) =>
    req<{
      available: boolean
      project_id: string
      model_used?: string
      language?: string
      duration_sec?: number
      full_text: string
      segments: { id: number; start: number; end: number; text: string }[]
    }>(`/projects/${projectId}/transcript`),
  projectTranscriptSrtUrl: (projectId: string) => `${API_BASE}/projects/${projectId}/transcript.srt`,
  mergeSubtitlesSrtUrl: (mergeId: string) => `${API_BASE}/merges/${mergeId}/subtitles.srt`,

  // Chunks & Takes
  listChunks: (projectId: string) => req<Chunk[]>(`/projects/${projectId}/chunks`),
  updateChunk: (chunkId: string, patch: Record<string, any>) =>
    req<Chunk>(`/chunks/${chunkId}`, { method: 'PATCH', body: JSON.stringify(patch) }),
  bulkUpdateChunks: (projectId: string, chunkIds: string[], patch: Record<string, any>) =>
    req<{ updated_count: number; chunks: Chunk[] }>(`/projects/${projectId}/chunks/bulk-update`, {
      method: 'POST',
      body: JSON.stringify({ chunk_ids: chunkIds, patch }),
    }),
  previewCoalesceChunks: (
    projectId: string,
    body: { new_max_chunk_frames?: number; exclude_scene_indices?: number[] } = {},
  ) =>
    req<{
      project_id: string
      current_max_chunk_frames: number
      new_max_chunk_frames: number
      before_chunk_count: number
      after_chunk_count: number
      chunks_eliminated: number
      scenes_coalesced: number
      scenes_locked_rendered: number
      locked_scene_indices: number[]
      groups: Array<{
        scene_index: number
        lead_chunk_id: string
        absorbed_chunk_ids: string[]
        chunk_indices: number[]
        before_frames: number[]
        after_frames: number
        start_sec: number
        end_sec: number
        duration_sec: number
      }>
      modified_chunk_ids: string[]
      active_jobs_blocking: boolean
    }>(`/projects/${projectId}/chunks/coalesce-preview`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  coalesceChunks: (
    projectId: string,
    body: {
      new_max_chunk_frames?: number
      exclude_scene_indices?: number[]
      auto_reanalyze_modified?: boolean
      preserve_astra_analyses?: boolean
    } = {},
  ) =>
    req<{
      project_id: string
      before_chunk_count: number
      after_chunk_count: number
      chunks_eliminated: number
      groups_applied: number
      modified_chunk_ids: string[]
      merges_remapped: number
      new_max_chunk_frames: number
      scenes_coalesced: number
      scenes_locked_rendered: number
      locked_scene_indices: number[]
      reanalyze_batch_id: string | null
      reanalyze_queued: number
      skipped_astra_count: number
    }>(`/projects/${projectId}/chunks/coalesce`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  mergeAdjacentChunks: (
    projectId: string,
    body: {
      chunk_ids: string[]
      auto_reanalyze?: boolean
      preserve_astra_analyses?: boolean
      archive_rendered_takes?: boolean
    },
  ) =>
    req<{
      project_id: string
      before_chunk_count: number
      after_chunk_count: number
      chunks_eliminated: number
      groups_applied: number
      modified_chunk_ids: string[]
      merges_remapped: number
      merged_chunk_id: string
      warning: string | null
      reanalyze_batch_id: string | null
      reanalyze_queued: number
      skipped_astra_count: number
    }>(`/projects/${projectId}/chunks/merge-adjacent`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  scanIntroMatches: (
    projectId: string,
    body: {
      chunk_ids: string[]
      extra_project_ids?: string[]
      include_series_pool?: boolean
      min_score?: number
      strong_threshold?: number
    },
  ) =>
    req<IntroMatcherScanResponse>(`/projects/${projectId}/intro-matcher/scan`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  batchUpsertSourceLinks: (
    projectId: string,
    links: Array<{
      child_chunk_id: string
      parent_chunk_id: string
      offset_frames: number
      speed_ratio: number
      derive_mode: 'slice_video' | 'look_ref_rerender'
      audio_mode: 'keep_child' | 'use_parent'
      match_score: number
    }>,
  ) =>
    req<{ project_id: string; saved_count: number }>(`/projects/${projectId}/source-links/batch`, {
      method: 'POST',
      body: JSON.stringify({ links }),
    }),
  patchChunkSourceLink: (
    chunkId: string,
    patch: {
      parent_chunk_id?: string
      offset_frames?: number
      speed_ratio?: number
      derive_mode?: 'slice_video' | 'look_ref_rerender'
      audio_mode?: 'keep_child' | 'use_parent'
      match_score?: number
    },
  ) =>
    req<Chunk>(`/chunks/${chunkId}/source-link`, {
      method: 'PATCH',
      body: JSON.stringify(patch),
    }),
  deleteChunkSourceLink: (chunkId: string) =>
    req<Chunk>(`/chunks/${chunkId}/source-link`, { method: 'DELETE' }),
  deriveChunkFromSourceLink: (chunkId: string) =>
    req<{ derivation: Record<string, any>; chunk: Chunk | null }>(`/chunks/${chunkId}/source-link/derive`, {
      method: 'POST',
    }),
  syncAllSourceLinks: (projectId: string, onlyStaleOrUnsynced = true) =>
    req<{
      project_id: string
      total_links: number
      synced_count: number
      skipped_waiting_parent: number
      skipped_already_synced: number
      errors: Array<{ child_chunk_id: string; error: string }>
    }>(`/projects/${projectId}/source-links/sync-all`, {
      method: 'POST',
      body: JSON.stringify({ only_stale_or_unsynced: onlyStaleOrUnsynced }),
    }),
  pickChunkKeyframe: (chunkId: string, frameOffset: number) =>
    req<Chunk>(`/chunks/${chunkId}/pick-keyframe`, {
      method: 'POST',
      body: JSON.stringify({ frame_offset: frameOffset }),
    }),
  uploadDirectKeyframeOverride: (chunkId: string, file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return req<Chunk>(`/chunks/${chunkId}/keyframe-override/upload`, { method: 'POST', body: fd })
  },
  captureStyleRef: (
    chunkId: string,
    body: {
      frame_mode?: 'first' | 'middle' | 'last' | 'custom'
      frame_offset?: number
      name?: string
      description?: string
    },
  ) =>
    req<Asset>(`/chunks/${chunkId}/capture-style-ref`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  patchKeyframeTake: (takeId: string, patch: { is_favorite?: boolean; is_active?: boolean }) =>
    req<Chunk>(`/keyframe-takes/${takeId}`, { method: 'PATCH', body: JSON.stringify(patch) }),
  deleteKeyframeTake: (takeId: string) =>
    req<Chunk>(`/keyframe-takes/${takeId}`, { method: 'DELETE' }),
  patchVideoTake: (takeId: string, patch: { is_favorite?: boolean; is_active?: boolean }) =>
    req<Chunk>(`/video-takes/${takeId}`, { method: 'PATCH', body: JSON.stringify(patch) }),
  deleteVideoTake: (takeId: string) =>
    req<Chunk>(`/video-takes/${takeId}`, { method: 'DELETE' }),

  // Assets & Presets
  listAssets: (projectId: string) => req<Asset[]>(`/projects/${projectId}/assets`),
  uploadAsset: (
    projectId: string,
    payload: {
      file: File
      kind: Asset['kind']
      name: string
      description?: string
      is_sheet?: boolean
      role?: string
    },
  ) => {
    const fd = new FormData()
    fd.append('file', payload.file)
    fd.append('kind', payload.kind)
    fd.append('name', payload.name)
    fd.append('description', payload.description || '')
    fd.append('is_sheet', String(Boolean(payload.is_sheet)))
    fd.append('role', payload.role || 'character')
    return req<Asset>(`/projects/${projectId}/assets`, { method: 'POST', body: fd })
  },
  updateAsset: (assetId: string, patch: Partial<Asset>) =>
    req<Asset>(`/assets/${assetId}`, { method: 'PATCH', body: JSON.stringify(patch) }),
  deleteAsset: (assetId: string) =>
    req<{ deleted: boolean }>(`/assets/${assetId}`, { method: 'DELETE' }),
  listPresets: (projectId: string) => req<PromptPreset[]>(`/projects/${projectId}/presets`),
  createPreset: (
    projectId: string,
    body: { kind: 'keyframe' | 'video'; name: string; prompt: string; negative_prompt?: string },
  ) => req<PromptPreset>(`/projects/${projectId}/presets`, { method: 'POST', body: JSON.stringify(body) }),
  deletePreset: (presetId: string) =>
    req<{ deleted: boolean }>(`/presets/${presetId}`, { method: 'DELETE' }),

  // Jobs
  listJobs: (projectId: string) => req<JobRecord[]>(`/projects/${projectId}/jobs`),
  queueAnalysis: (
    projectId: string,
    body: {
      mode: 'single' | 'selected' | 'all_unanalyzed' | 'all'
      chunk_ids?: string[]
      vision_model?: string
      preserve_astra_analyses?: boolean
    },
  ) =>
    req<{ batch_id: string | null; queued_count: number; skipped_astra_count?: number; jobs: JobRecord[] }>(
      `/projects/${projectId}/jobs/analyze`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  updateChunkAnalysis: (chunkId: string, patch: Record<string, any>) =>
    req<Chunk>(`/chunks/${chunkId}/analysis`, { method: 'PATCH', body: JSON.stringify(patch) }),
  actOnSheetRecommendation: (chunkId: string, assetId: string, action: 'accept' | 'dismiss') =>
    req<Chunk>(`/chunks/${chunkId}/analysis/recommendation`, {
      method: 'POST',
      body: JSON.stringify({ asset_id: assetId, action }),
    }),
  acceptAllRecommendations: (projectId: string, minConfidence = 0.65) =>
    req<{ accepted_chunks: number }>(
      `/projects/${projectId}/analysis/accept-all?min_confidence=${minConfidence}`,
      { method: 'POST' },
    ),
  queueKeyframes: (
    projectId: string,
    body: {
      mode: 'single' | 'selected' | 'all_ungenerated'
      chunk_ids?: string[]
      model_id?: StudioImageModelId
      params_override?: Record<string, any>
      ignore_direct_override?: boolean
    },
  ) =>
    req<{ batch_id: string | null; queued_count: number; jobs: JobRecord[] }>(
      `/projects/${projectId}/jobs/keyframes`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  queueVideos: (
    projectId: string,
    body: {
      mode: 'single' | 'selected' | 'all_unrendered' | 'all'
      chunk_ids?: string[]
      model_id?: VideoModelId
      params_override?: Record<string, any>
    },
  ) =>
    req<{ batch_id: string | null; queued_count: number; jobs: JobRecord[] }>(
      `/projects/${projectId}/jobs/videos`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  queueAutopilot: (
    projectId: string,
    body: {
      mode: 'selected' | 'scene' | 'all_unrendered'
      chunk_ids?: string[]
      scene_index?: number
      quality_profile?: AutopilotQualityProfile
      auto_retry_limit?: number
      qa_pass_threshold?: number
    },
  ) =>
    req<{ queued: boolean; chunk_count: number; job: JobRecord | null }>(
      `/projects/${projectId}/jobs/autopilot`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  stopJob: (jobId: string) => req<JobRecord>(`/jobs/${jobId}/stop`, { method: 'POST' }),
  stopAllJobs: (projectId: string, jobType?: string) =>
    req<{ stopped_count: number }>(
      `/projects/${projectId}/jobs/stop-all${jobType ? `?job_type=${jobType}` : ''}`,
      { method: 'POST' },
    ),

  // Merges
  listMerges: (projectId: string) => req<MergeOutput[]>(`/projects/${projectId}/merges`),
  createMerge: (
    projectId: string,
    body: {
      name?: string
      scope: 'all_rendered' | 'selected' | 'custom'
      chunk_ids?: string[]
      crf?: number
    },
  ) =>
    req<{ job: JobRecord; chunk_indices: number[] }>(`/projects/${projectId}/merges`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  deleteMerge: (mergeId: string) =>
    req<{ deleted: boolean }>(`/merges/${mergeId}`, { method: 'DELETE' }),
  exportTimeline: async (
    projectId: string,
    body: {
      format: 'otio' | 'fcpxml' | 'edl'
      scope: 'all_rendered' | 'selected' | 'merge'
      merge_id?: string
      chunk_ids?: string[]
      name?: string
      include_source_track?: boolean
      include_alt_takes?: boolean
      preserve_episode_timecode?: boolean
    },
  ) => {
    const res = await fetch(`${API_BASE}/projects/${projectId}/merges/export-timeline`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
    if (!res.ok) {
      let detail = `HTTP ${res.status}`
      try {
        const j = await res.json()
        detail = j.detail || JSON.stringify(j)
      } catch {
        detail = (await res.text()) || detail
      }
      throw new Error(detail)
    }
    const cd = res.headers.get('Content-Disposition') || ''
    const m = /filename="?([^";]+)"?/i.exec(cd)
    const filename = m ? m[1] : `videepo_timeline.${body.format}`
    const blob = await res.blob()
    return { blob, filename }
  },
  reindexCharacterEmbeddings: (projectId: string, force = false) =>
    req<{
      embedding_model: string
      series_name: string
      media_reindexed: number
      sightings_reindexed: number
    }>(`/projects/${projectId}/characters/reindex-embeddings?force=${force}`, {
      method: 'POST',
    }),

  // Characters Bible (Stages A, B, C, D, E)
  listCharacters: (projectId: string) =>
    req<CharacterBibleResponse>(`/projects/${projectId}/characters`),
  listDuplicateCharacters: (projectId: string) =>
    req<{ groups: DuplicateCharacterGroup[]; count: number }>(`/projects/${projectId}/characters/duplicates`),
  mergeCharacters: (body: {
    project_id: string
    target_character_id: string
    source_character_ids: string[]
    new_name?: string
    auto_combine_matching_looks?: boolean
  }) =>
    req<{ result: any; bible: CharacterBibleResponse; duplicates: DuplicateCharacterGroup[] }>('/characters/merge', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  mergeCharacterForms: (body: {
    project_id: string
    target_form_id: string
    source_form_ids: string[]
    new_name?: string
    new_form_type?: CharacterFormType
  }) =>
    req<{ result: any; bible: CharacterBibleResponse; duplicates: DuplicateCharacterGroup[] }>('/character-forms/merge', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  moveCharacterForm: (
    formId: string,
    body: {
      project_id: string
      target_character_id: string
      form_type?: CharacterFormType
      new_name?: string
    },
  ) =>
    req<{ form: CharacterForm; bible: CharacterBibleResponse }>(`/character-forms/${formId}/move`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  createCharacter: (
    projectId: string,
    body: {
      name: string
      entity_category?: 'character' | 'ship' | 'base' | 'prop'
      faction?: string
      notes?: string
      initial_form_name?: string
      initial_form_type?: CharacterFormType
      source_description?: string
      source_style_notes?: string
      target_description?: string
      geometry_mode?: 'silhouette_lock' | 'target_redesign'
      add_to_active_cast?: boolean
    },
  ) =>
    req<{ character_id: string; form_id: string | null; bible: CharacterBibleResponse }>(
      `/projects/${projectId}/characters`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  updateCharacter: (
    characterId: string,
    patch: {
      name?: string
      entity_category?: 'character' | 'ship' | 'base' | 'prop'
      faction?: string
      notes?: string
      transformation_beats?: Character['transformation_beats']
    },
  ) => req<Character>(`/characters/${characterId}`, { method: 'PATCH', body: JSON.stringify(patch) }),
  deleteCharacter: (characterId: string) =>
    req<{ deleted: boolean }>(`/characters/${characterId}`, { method: 'DELETE' }),

  // Target Art Style Profiles & Built-In Presets
  listStylePresets: () =>
    req<{ presets: BuiltinStylePreset[] }>('/style-presets'),
  seedStylePresets: (
    projectId: string,
    body: { preset_keys?: string[]; activate_last?: boolean },
  ) =>
    req<{
      created_count: number
      profiles: StyleProfile[]
      bible: CharacterBibleResponse
    }>(`/projects/${projectId}/style-profiles/seed-presets`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  createStyleProfile: (
    projectId: string,
    body: {
      name: string
      description?: string
      prompt_prefix?: string
      neg_prompt?: string
      preset_key?: string | null
      default_use_char_sheets?: boolean
      accent_color?: string
      activate?: boolean
    },
  ) =>
    req<{ style_profile: StyleProfile; bible: CharacterBibleResponse }>(`/projects/${projectId}/style-profiles`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  updateStyleProfile: (
    profileId: string,
    patch: {
      name?: string
      description?: string
      prompt_prefix?: string
      neg_prompt?: string
      default_use_char_sheets?: boolean
      accent_color?: string
    },
  ) => req<StyleProfile>(`/style-profiles/${profileId}`, { method: 'PATCH', body: JSON.stringify(patch) }),
  deleteStyleProfile: (profileId: string) =>
    req<{ deleted: boolean; fallback_style_profile_id?: string | null }>(`/style-profiles/${profileId}`, {
      method: 'DELETE',
    }),
  activateStyleProfile: (projectId: string, profileId: string) =>
    req<CharacterBibleResponse>(`/projects/${projectId}/style-profiles/${profileId}/activate`, {
      method: 'POST',
    }),

  // Milestone 2: Auto-Scout Source Shots
  scoutSourceShots: (
    projectId: string,
    body?: {
      form_ids?: string[]
      chunk_ids?: string[]
      frames_per_chunk?: number
      auto_fill_threshold?: number
      triage_min_threshold?: number
      max_chunks?: number
      auto_stitch_source_sheets?: boolean
    },
  ) =>
    req<{ job: JobRecord }>(`/projects/${projectId}/characters/scout-shots`, {
      method: 'POST',
      body: JSON.stringify(body || {}),
    }),

  createCharacterForm: (
    characterId: string,
    body: {
      name: string
      form_type: CharacterFormType
      source_description?: string
      source_style_notes?: string
      target_description?: string
      geometry_mode?: 'silhouette_lock' | 'target_redesign'
      add_to_active_cast?: boolean
    },
    projectId?: string,
  ) =>
    req<CharacterForm>(
      `/characters/${characterId}/forms${projectId ? `?project_id=${projectId}` : ''}`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  updateCharacterForm: (
    formId: string,
    patch: {
      name?: string
      form_type?: CharacterFormType
      source_description?: string
      source_style_notes?: string
      target_description?: string
      geometry_mode?: 'silhouette_lock' | 'target_redesign'
      lora_flux_name?: string | null
      lora_video_name?: string | null
      lora_trigger?: string
      lora_strength?: number
      default_style_profile_id?: string | null
      style_profile_id?: string | null
    },
  ) => req<CharacterForm>(`/character-forms/${formId}`, { method: 'PATCH', body: JSON.stringify(patch) }),
  upsertCharacterFormStyle: (
    formId: string,
    styleProfileId: string,
    patch: {
      target_description?: string | null
      geometry_mode?: 'silhouette_lock' | 'target_redesign' | null
      lora_flux_name?: string | null
      lora_video_name?: string | null
      lora_trigger?: string | null
      lora_strength?: number | null
    },
  ) =>
    req<CharacterFormStyleSettings>(
      `/character-forms/${formId}/styles/${encodeURIComponent(styleProfileId)}`,
      { method: 'PUT', body: JSON.stringify(patch) },
    ),
  deleteCharacterForm: (formId: string) =>
    req<{ deleted: boolean }>(`/character-forms/${formId}`, { method: 'DELETE' }),

  toggleProjectCast: (projectId: string, formId: string, active: boolean) =>
    req<CharacterBibleResponse>(`/projects/${projectId}/cast/toggle`, {
      method: 'POST',
      body: JSON.stringify({ form_id: formId, active }),
    }),

  uploadCharacterMedia: (
    formId: string,
    payload: {
      file: File
      bank: 'source' | 'target'
      view_angle?: ViewAngle
      is_sheet?: boolean
      set_primary?: boolean
      style_profile_id?: string
    },
  ) => {
    const fd = new FormData()
    fd.append('file', payload.file)
    fd.append('bank', payload.bank)
    fd.append('view_angle', payload.view_angle || 'three_quarter')
    fd.append('is_sheet', String(Boolean(payload.is_sheet)))
    fd.append('set_primary', String(Boolean(payload.set_primary)))
    if (payload.style_profile_id) fd.append('style_profile_id', payload.style_profile_id)
    return req<CharacterMedia>(`/character-forms/${formId}/media/upload`, { method: 'POST', body: fd })
  },
  captureChunkToCharacterMedia: (
    formId: string,
    body: {
      chunk_id: string
      bank: 'source' | 'target'
      view_angle?: ViewAngle
      source_type?: 'source_keyframe' | 'styled_keyframe' | 'rendered_clip'
      frame_mode?: 'first' | 'middle' | 'last' | 'custom'
      frame_offset?: number
      set_primary?: boolean
      style_profile_id?: string
      crop_bbox?: [number, number, number, number]
    },
  ) =>
    req<CharacterMedia>(`/character-forms/${formId}/media/capture`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  patchCharacterMedia: (
    mediaId: string,
    patch: { is_primary?: boolean; view_angle?: ViewAngle; is_sheet?: boolean; bank?: 'source' | 'target' },
  ) => req<CharacterMedia>(`/character-media/${mediaId}`, { method: 'PATCH', body: JSON.stringify(patch) }),
  deleteCharacterMedia: (mediaId: string, reasonTag?: string, note?: string) => {
    const qs = new URLSearchParams()
    if (reasonTag) qs.set('reason_tag', reasonTag)
    if (note) qs.set('note', note)
    const suffix = qs.toString() ? `?${qs.toString()}` : ''
    return req<{ deleted: boolean; taste_learned?: Record<string, any> }>(
      `/character-media/${mediaId}${suffix}`,
      { method: 'DELETE' },
    )
  },

  // Stage B: Sightings Triage
  listSightings: (projectId: string) => req<SightingsResponse>(`/projects/${projectId}/sightings`),
  resolveSightings: (
    projectId: string,
    body: {
      sighting_ids: string[]
      action:
        | 'confirm'
        | 'reject'
        | 'reassign'
        | 'create_character'
        | 'create_form'
        | 'merge_into_form'
        | 'ignore'
      character_name?: string
      entity_category?: 'character' | 'ship' | 'base' | 'prop'
      faction?: string
      character_id?: string
      form_name?: string
      form_type?: CharacterFormType
      target_form_id?: string
      source_description?: string
      target_description?: string
      add_to_source_bank?: boolean
      source_bank_sighting_ids?: string[]
      discard_sighting_ids?: string[]
      back_propagate?: boolean
    },
  ) =>
    req<{
      resolved_count: number
      discarded_count?: number
      source_bank_added?: number
      resolved_form_id: string | null
      affected_chunk_ids: string[]
      bible: CharacterBibleResponse
    }>(`/projects/${projectId}/sightings/resolve`, { method: 'POST', body: JSON.stringify(body) }),
  updateSightingBBox: (sightingId: string, bbox: [number, number, number, number]) =>
    req<CharacterSighting>(`/sightings/${sightingId}/bbox`, {
      method: 'PATCH',
      body: JSON.stringify({ bbox }),
    }),
  createManualSighting: (
    projectId: string,
    body: {
      chunk_id: string
      bbox: [number, number, number, number]
      label: string
      description?: string
      target_form_id?: string | null
      add_to_source_bank?: boolean
      back_propagate?: boolean
    },
  ) =>
    req<CharacterSighting>(`/projects/${projectId}/sightings/manual`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  locateSightingBoxes: (
    projectId: string,
    body?: { sighting_ids?: string[]; only_missing?: boolean },
  ) =>
    req<{ job: JobRecord | null; target_count: number; unique_frames: number }>(
      `/projects/${projectId}/sightings/locate-boxes`,
      { method: 'POST', body: JSON.stringify(body || { only_missing: true }) },
    ),

  // Stage C: Local Character Sheet Studio
  studioPreviewPrompt: (projectId: string, formId: string, styleProfileId?: string) =>
    req<{
      mode_bucket: string
      overarching_directive: string
      hero_prompt: string
      negative_prompt: string
    }>(
      `/projects/${projectId}/character-forms/${formId}/studio/preview-prompt${styleProfileId ? `?style_profile_id=${encodeURIComponent(styleProfileId)}` : ''}`,
    ),
  assembleSourceSheet: (formId: string) =>
    req<CharacterMedia>(`/character-forms/${formId}/studio/assemble-source-sheet`, { method: 'POST' }),
  stitchTargetSheet: (formId: string, styleProfileId?: string) =>
    req<CharacterMedia>(
      `/character-forms/${formId}/studio/stitch-target-sheet${styleProfileId ? `?style_profile_id=${encodeURIComponent(styleProfileId)}` : ''}`,
      { method: 'POST' },
    ),
  studioGenerateHero: (
    projectId: string,
    formId: string,
    body: {
      source_media_id?: string
      source_chunk_id?: string
      style_ref_media_id?: string
      style_profile_id?: string
      view_angle?: 'front' | 'three_quarter' | 'side' | 'back' | 'closeup' | 'top' | 'wide'
      model_id?: StudioImageModelId
      prompt?: string
      negative_prompt?: string
      count?: number
      seed?: number
      steps?: number
      guidance?: number
      width?: number
      height?: number
    },
  ) =>
    req<{ batch_id: string; queued_count: number; jobs: JobRecord[] }>(
      `/projects/${projectId}/character-forms/${formId}/studio/generate-hero`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  studioGenerateViews: (
    projectId: string,
    formId: string,
    body: {
      hero_media_id: string
      source_media_id?: string
      style_profile_id?: string
      views: ('front' | 'three_quarter' | 'side' | 'back' | 'closeup' | 'top' | 'wide' | 'turnaround_sheet')[]
      model_id?: ImageModelId
      prompt?: string
      negative_prompt?: string
      seed?: number
      steps?: number
      guidance?: number
      width?: number
      height?: number
    },
  ) =>
    req<{ batch_id: string; queued_count: number; jobs: JobRecord[] }>(
      `/projects/${projectId}/character-forms/${formId}/studio/generate-views`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  studioFuseRegion: (
    projectId: string,
    formId: string,
    body: {
      base_media_id: string
      donor_media_id: string
      donor_bbox: [number, number, number, number]
      base_bbox?: [number, number, number, number]
      lock_outside_base_bbox?: boolean
      region_label?: string
      style_profile_id?: string
      model_id?: StudioImageModelId
      custom_prompt?: string
      seed?: number
      steps?: number
      guidance?: number
    },
  ) =>
    req<{ batch_id: string; job: JobRecord }>(
      `/projects/${projectId}/character-forms/${formId}/studio/fuse-region`,
      { method: 'POST', body: JSON.stringify(body) },
    ),

  // GPT-6.3 Astra Strategic Escalation (Subscription-only via Codex CLI)
  listAstraReports: (
    projectId: string,
    opts?: { chunk_id?: string; form_id?: string; report_type?: string },
  ) => {
    const qs = new URLSearchParams()
    if (opts?.chunk_id) qs.set('chunk_id', opts.chunk_id)
    if (opts?.form_id) qs.set('form_id', opts.form_id)
    if (opts?.report_type) qs.set('report_type', opts.report_type)
    const suffix = qs.toString() ? `?${qs.toString()}` : ''
    return req<AstraReport[]>(`/projects/${projectId}/astra/reports${suffix}`)
  },
  astraEscalateChunk: (
    projectId: string,
    body: { chunk_id: string; reasoning_effort?: 'low' | 'medium' | 'high'; apply_keyframe_offset?: boolean },
  ) =>
    req<{ job: JobRecord }>(`/projects/${projectId}/astra/escalate-chunk`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  astraDirectScene: (
    projectId: string,
    body: {
      scene_index?: number
      chunk_ids?: string[]
      reasoning_effort?: 'low' | 'medium' | 'high'
      apply_continuity_links?: boolean
      apply_keyframe_offsets?: boolean
    },
  ) =>
    req<{ job: JobRecord; chunk_count: number }>(`/projects/${projectId}/astra/direct-scene`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  astraDiagnoseOutput: (
    projectId: string,
    body: { chunk_id: string; video_take_id?: string; reasoning_effort?: 'low' | 'medium' | 'high' },
  ) =>
    req<{ job: JobRecord }>(`/projects/${projectId}/astra/diagnose-output`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  astraApplyFix: (
    projectId: string,
    body: { report_id: string; apply_stage?: 'keyframe' | 'clip' | 'both'; auto_render?: boolean },
  ) =>
    req<{ applied_changes: string[]; chunk: Chunk; jobs: JobRecord[] }>(`/projects/${projectId}/astra/apply-fix`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  astraApplyEscalationAndRender: (
    projectId: string,
    body: {
      report_id: string
      apply_keyframe_offset?: boolean
      clear_manual_overrides?: boolean
      auto_render?: boolean
    },
  ) =>
    req<{ applied_changes: string[]; chunk: Chunk; jobs: JobRecord[] }>(
      `/projects/${projectId}/astra/apply-escalation-and-render`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
    ),
  astraCharacterArchitect: (
    projectId: string,
    body: {
      form_id: string
      mode?: 'auto_describe' | 'critique_and_caption'
      sample_chunk_id?: string
      reasoning_effort?: 'low' | 'medium' | 'high'
      apply_descriptions?: boolean
    },
  ) =>
    req<{ job: JobRecord }>(`/projects/${projectId}/astra/character-architect`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  trainFormLora: (
    formId: string,
    body: {
      target_model?: 'flux2_dev' | 'qwen_edit_2511' | 'ltx23' | 'wan22_vace'
      steps?: number
      rank?: number
      learning_rate?: number
      resolution?: number
      trigger_word?: string
      auto_bind?: boolean
    },
    projectId?: string,
  ) =>
    req<{ job: JobRecord; trainer: string }>(
      `/character-forms/${formId}/train-lora${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ''}`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
    ),

  // Calibration Dojo & Presets
  listDojoSessions: (projectId: string) =>
    req<{ sessions: DojoSession[]; templates: DojoMatrixTemplate[] }>(`/projects/${projectId}/dojo/sessions`),
  getDojoSession: (sessionId: string) => req<DojoSession>(`/dojo/sessions/${sessionId}`),
  createDojoSession: (
    projectId: string,
    body: {
      name?: string
      stage: 'keyframe' | 'video' | 'both'
      mode: 'hill_climb' | 'matrix_sweep'
      chunk_ids: string[]
      image_model_id?: ImageModelId
      video_model_id?: VideoModelId
      max_iterations?: number
      target_score?: number
      lock_seed?: boolean
      reuse_existing_baseline?: boolean
      seed_source?: 'defaults' | 'best_champion' | 'preset' | 'trial'
      seed_preset_id?: string
      seed_trial_id?: string
      director_feedback?: string
      anchor_mode?: AnchorMode
      anchor_strength?: number
      allow_param_tuning?: boolean
      allow_prompt_tuning?: boolean
      allow_model_switching?: boolean
      reasoning_effort?: 'low' | 'medium' | 'high'
      matrix_template_id?: string
      auto_prune_broken?: boolean
      auto_prune_threshold?: number
      astra_source_preflight?: boolean
      force_source_preflight?: boolean
    },
  ) =>
    req<{ session: DojoSession; job: JobRecord }>(`/projects/${projectId}/dojo/sessions`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  stopDojoSession: (sessionId: string) =>
    req<DojoSession>(`/dojo/sessions/${sessionId}/stop`, { method: 'POST' }),
  deleteDojoSession: (sessionId: string) =>
    req<{ deleted: boolean }>(`/dojo/sessions/${sessionId}`, { method: 'DELETE' }),
  graduateDojoWinner: (
    sessionId: string,
    body: {
      trial_id?: string
      promote_to_chunks?: boolean
      apply_to_project_defaults?: boolean
      save_as_preset?: boolean
      preset_name?: string
      preset_notes?: string
      global_preset?: boolean
      auto_route_enabled?: boolean
      route_rules?: RouteRules
    },
  ) =>
    req<{ actions_taken: string[]; preset: CalibrationPreset | null; updated_chunks: Chunk[] }>(
      `/dojo/sessions/${sessionId}/graduate`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  listCalibrationPresets: (projectId: string) =>
    req<{ presets: CalibrationPreset[] }>(`/projects/${projectId}/calibration-presets`),
  updateCalibrationPreset: (
    presetId: string,
    patch: {
      name?: string
      notes?: string
      anchor_mode?: AnchorMode
      anchor_strength?: number
      auto_route_enabled?: boolean
      route_rules?: RouteRules
    },
  ) =>
    req<CalibrationPreset>(`/calibration-presets/${presetId}`, {
      method: 'PATCH',
      body: JSON.stringify(patch),
    }),
  deleteCalibrationPreset: (presetId: string) =>
    req<{ deleted: boolean }>(`/calibration-presets/${presetId}`, { method: 'DELETE' }),
  applyCalibrationPreset: (
    projectId: string,
    presetId: string,
    body: {
      scope: 'selected' | 'project_defaults'
      chunk_ids?: string[]
      apply_model?: boolean
      apply_prompt_append?: boolean
    },
  ) =>
    req<{ applied_scope: string; updated_count: number; chunks?: Chunk[]; preset: CalibrationPreset }>(
      `/projects/${projectId}/calibration-presets/${presetId}/apply`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  listDojoPlaybook: (projectId: string) =>
    req<{ lessons: DojoLesson[] }>(`/projects/${projectId}/dojo/playbook`),
  createDojoLesson: (
    projectId: string,
    body: {
      stage: 'keyframe' | 'video'
      model_id: string
      scene_type?: string
      motion_intensity?: string
      anchor_mode?: string
      outcome: 'worked' | 'avoid'
      summary: string
      global_lesson?: boolean
    },
  ) =>
    req<DojoLesson>(`/projects/${projectId}/dojo/playbook`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  deleteDojoLesson: (lessonId: string) =>
    req<{ deleted: boolean }>(`/dojo/playbook/${lessonId}`, { method: 'DELETE' }),
  previewAutoRoute: (projectId: string) =>
    req<{
      by_chunk: Record<string, { preset_id: string; preset_name: string; model_id: string; anchor_mode: AnchorMode }>
      summary_counts: Record<string, number>
    }>(`/projects/${projectId}/auto-route-preview`),

  // Cinematic Restyle / Local VFX Compositor & Verification Harness
  getVfxCapabilities: () => req<VfxCapabilities>('/vfx/capabilities'),
  getChunkVfxContract: (chunkId: string, body?: { custom_brief?: string; include_timeline?: boolean }) =>
    req<VfxShotContract>(`/chunks/${chunkId}/vfx/contract`, {
      method: 'POST',
      body: JSON.stringify(body || {}),
    }),
  verifyChunkVfx: (chunkId: string, takeId?: string) =>
    req<{ take_id: string; version: number; verification: VfxVerifyReport; chunk: Chunk }>(
      `/chunks/${chunkId}/vfx/verify`,
      {
        method: 'POST',
        body: JSON.stringify(takeId ? { take_id: takeId } : {}),
      },
    ),
  uploadChunkVideoTake: async (chunkId: string, file: File) => {
    const form = new FormData()
    form.append('file', file)
    return req<{ take_id: string; version: number; verification: VfxVerifyReport; chunk: Chunk }>(
      `/chunks/${chunkId}/video-takes/upload`,
      {
        method: 'POST',
        body: form,
      },
    )
  },
  queueVfxRestyle: (
    projectId: string,
    body: { chunk_ids: string[]; custom_brief?: string; timeout_sec?: number },
  ) =>
    req<{ batch_id: string; queued_count: number; jobs: JobRecord[] }>(
      `/projects/${projectId}/jobs/vfx-restyle`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
    ),
  queueLocalVfx: (
    projectId: string,
    body: {
      chunk_ids: string[]
      model_id?: 'flux2_dev' | 'qwen_edit_2511'
      max_keys?: number
      steps?: number
      reuse_active_keyframe?: boolean
      quality_preset?: 'standard' | 'cinema'
      custom_brief?: string
    },
  ) =>
    req<{ batch_id: string; queued_count: number; jobs: JobRecord[] }>(
      `/projects/${projectId}/jobs/local-vfx`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
    ),

  // Unified Studio Settings & Frontier Providers
  getStudioSettings: () => req<StudioSettingsResponse>('/system/settings'),
  getLocalLoras: () =>
    req<{
      comfy_online: boolean
      error?: string | null
      default_turbo_id: string
      max_quality_loras: number
      loras: Array<{
        id: string
        filename: string
        label: string
        model_family: string
        role: 'turbo' | 'quality' | 'unassigned'
        enabled: boolean
        builtin: boolean
        is_default_turbo: boolean
        installed: boolean | null
        default_sampler?: string | null
        default_scheduler?: string | null
        default_steps?: number | null
        default_shift_video?: number | null
        default_strength?: number | null
        notes?: string
      }>
      discovered_unassigned: Array<{
        id: string
        filename: string
        label: string
        role: 'unassigned'
        enabled: boolean
        installed: boolean
        looks_h3?: boolean
        notes?: string
      }>
    }>('/system/loras'),
  patchLocalLora: (body: {
    filename: string
    role: 'turbo' | 'quality' | 'unassigned'
    enabled: boolean
    label?: string
    is_default_turbo?: boolean
    default_sampler?: string
    default_scheduler?: string
    default_steps?: number
    default_shift_video?: number
    default_strength?: number
    notes?: string
  }) => req<{ lora: Record<string, any>; registry: Record<string, any> }>('/system/loras', { method: 'PATCH', body: JSON.stringify(body) }),
  getProjectAudit: (projectId: string, maxCandidates = 30) =>
    req<Record<string, any>>(`/projects/${projectId}/audit?max_candidates=${maxCandidates}`),
  detectChunkCuts: (chunkId: string, saveStrip = true) =>
    req<Record<string, any>>(`/chunks/${chunkId}/detect-cuts?save_strip=${saveStrip}`),
  updateStudioSettings: (patch: Record<string, any>) =>
    req<StudioSettingsResponse>('/system/settings', {
      method: 'PATCH',
      body: JSON.stringify(patch),
    }),
  testFrontierConnection: (body: {
    provider: 'google' | 'openai' | 'fal' | 'replicate' | 'wavespeed'
    temp_api_key?: string
  }) =>
    req<{
      ok: boolean
      provider: string
      transport: string
      message: string
      models?: {
        all_models: string[]
        image_models: string[]
        director_models: string[]
        recommended_image_model: string
        recommended_director_model: string
      }
      codex?: Record<string, any>
      details?: Record<string, any>
    }>('/system/frontier/test', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  distillFrontierStyle: (
    projectId: string,
    body: { form_ids?: string[]; profile_name?: string; activate?: boolean },
  ) =>
    req<{ style_profile: StyleProfile; sampled_subjects: string[] }>(
      `/projects/${projectId}/frontier/distill-style`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
    ),

  // Videepo 2.0: Autonomous Series Intake, Master Intro, Director Inbox & Self-Improvement
  runEpisodeIntake: (
    projectId: string,
    body?: {
      detect_credits?: boolean
      apply_master_intro?: boolean
      sync_series_cast?: boolean
      use_vision_ocr?: boolean
    },
  ) =>
    req<{
      identity: Record<string, any>
      credits: { detected_chunk_ids: string[]; detected_indices: number[]; applied_count: number }
      master_intro: Record<string, any>
      series_pool: import('../types/videepo').SeriesPoolSummary
    }>(`/projects/${projectId}/intake/analyze`, {
      method: 'POST',
      body: JSON.stringify(body || {}),
    }),
  getSeriesPool: (projectId: string) =>
    req<import('../types/videepo').SeriesPoolSummary>(`/projects/${projectId}/series-pool`),
  listSeriesIntros: (projectId: string) =>
    req<{ series_name: string; master_intros: import('../types/videepo').SeriesMasterIntro[] }>(
      `/projects/${projectId}/intro/masters`,
    ),
  publishMasterIntro: (
    projectId: string,
    body: { chunk_ids: string[]; season_num?: number; name?: string; allow_source_fallback?: boolean },
  ) =>
    req<{ master_intro: import('../types/videepo').SeriesMasterIntro }>(
      `/projects/${projectId}/intro/publish-master`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  applyMasterIntro: (
    projectId: string,
    body?: { master_intro_id?: string; min_score?: number; materialize_takes?: boolean },
  ) =>
    req<{
      matched: boolean
      master_intro_id?: string
      master_intro_name?: string
      matched_chunk_ids: string[]
      matched_indices?: number[]
      spliced_takes_created?: number
      reason?: string
    }>(`/projects/${projectId}/intro/apply-master`, {
      method: 'POST',
      body: JSON.stringify(body || {}),
    }),
  getDirectorInbox: (projectId: string, status: 'open' | 'resolved' | 'all' = 'open') =>
    req<import('../types/videepo').DirectorInboxResponse>(
      `/projects/${projectId}/director-inbox?status=${status}`,
    ),
  resolveDirectorInboxItem: (
    itemId: string,
    body: { option_id: string; custom_name?: string; target_form_id?: string; note?: string },
  ) =>
    req<{
      item: import('../types/videepo').DirectorInboxItem
      action_summary: string
      queued_jobs: JobRecord[]
    }>(`/director-inbox/${itemId}/resolve`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  dismissDirectorInboxItem: (itemId: string) =>
    req<{ dismissed: boolean; item_id: string }>(`/director-inbox/${itemId}/dismiss`, {
      method: 'POST',
    }),
  checkShotEscalation: (
    projectId: string,
    body: { chunk_id: string; allow_frontier_rescue?: boolean; qa_threshold?: number },
  ) =>
    req<{
      tier: number
      status: string
      qa: Record<string, any>
      inbox_card: import('../types/videepo').DirectorInboxItem | null
    }>(`/projects/${projectId}/escalation/check-shot`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  runRecursiveCastConverge: (
    projectId: string,
    body?: {
      include_series_pool?: boolean
      max_passes?: number
      min_cluster_size?: number
      auto_generate_sheets?: boolean
      use_web_search?: boolean
    },
  ) =>
    req<{
      series_name: string
      series_pool_projects: string[]
      passes_run: number
      auto_matched_sightings: number
      auto_created_forms: Record<string, any>[]
      queued_sheet_jobs: string[]
      inbox_cards_created: number
      remaining_unreviewed: number
    }>(`/projects/${projectId}/characters/recursive-converge`, {
      method: 'POST',
      body: JSON.stringify(body || {}),
    }),
  getSelfImprovementStatus: (projectId: string) =>
    req<import('../types/videepo').SelfImprovementStatus>(
      `/projects/${projectId}/self-improvement/status`,
    ),
  distillIdleLora: (projectId: string, formId?: string) =>
    req<Record<string, any>>(
      `/projects/${projectId}/self-improvement/distill-lora${formId ? `?form_id=${encodeURIComponent(formId)}` : ''}`,
      { method: 'POST' },
    ),
  prepareSeriesStyleLora: (projectId: string, targetModel: string = 'flux2_dev') =>
    req<Record<string, any>>(
      `/projects/${projectId}/self-improvement/series-style-lora?target_model=${encodeURIComponent(targetModel)}`,
      { method: 'POST' },
    ),
  trainSeriesStyleLora: (projectId: string, targetModel: string = 'flux2_dev', steps: number = 1200) =>
    req<Record<string, any>>(
      `/projects/${projectId}/self-improvement/train-series-style-lora?target_model=${encodeURIComponent(targetModel)}&steps=${steps}`,
      { method: 'POST' },
    ),
  exportDpoPairs: (projectId: string) =>
    req<{ exported: boolean; series_name: string; pair_count: number; jsonl_path: string }>(
      `/projects/${projectId}/self-improvement/export-dpo`,
      { method: 'POST' },
    ),
  deleteTasteLesson: (lessonId: string) =>
    req<{ deleted: boolean; id: string }>(`/taste-lessons/${lessonId}`, { method: 'DELETE' }),
  autoBuildCastSheets: (
    projectId: string,
    body?: {
      form_ids?: string[]
      characters_only?: boolean
      run_source_scout?: boolean
      allow_frontier?: boolean
      local_view_model?: 'qwen_edit_2511' | 'flux2_dev'
      local_candidates_per_angle?: number
      pass_threshold?: number
      evaluate_existing_views?: boolean
    },
  ) =>
    req<{ job: Record<string, any>; target_form_count: number }>(
      `/projects/${projectId}/characters/auto-build-sheets`,
      {
        method: 'POST',
        body: JSON.stringify(body || {}),
      },
    ),

  // Phase 2 & 4: Drift Markers, Decision-Model Triage & Character Second Pass
  listDriftMarkers: (projectId: string, status?: string) =>
    req<{ project_id: string; count: number; open_count: number; markers: DriftMarker[] }>(
      `/projects/${projectId}/drift-markers${status ? `?status=${encodeURIComponent(status)}` : ''}`,
    ),
  scanDriftMarkers: (projectId: string, body?: { chunk_ids?: string[]; sample_frames?: number }) =>
    req<{ project_id: string; scanned: number; flagged: number; clean: number; open_markers: number }>(
      `/projects/${projectId}/drift-markers/scan`,
      { method: 'POST', body: JSON.stringify(body || {}) },
    ),
  updateDriftMarker: (markerId: string, status: 'open' | 'accepted' | 'resolved') =>
    req<DriftMarker>(`/drift-markers/${markerId}`, {
      method: 'PATCH',
      body: JSON.stringify({ status }),
    }),
  applyDriftMarkerFix: (markerId: string) =>
    req<{ marker_id: string; action: string; queued_count: number; jobs: Record<string, any>[] }>(
      `/drift-markers/${markerId}/apply-fix`,
      { method: 'POST' },
    ),
  triggerCharacterSecondPass: (
    projectId: string,
    body: {
      form_id: string
      mode?: 'keyframe_only' | 'video_only' | 'keyframe_and_video'
      chunk_ids?: string[]
      use_frontier_anchors?: boolean
    },
  ) =>
    req<{
      project_id: string
      form_id: string
      character_label: string
      target_chunk_count: number
      queued_jobs: number
    }>(`/projects/${projectId}/character-second-pass`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  // Phase 1: Named Export Presets (Base -> Episode -> Character overrides) & Watch Folder
  listExportPresets: (scopeType?: string) =>
    req<{ count: number; presets: ExportPreset[] }>(
      `/export-presets${scopeType ? `?scope_type=${encodeURIComponent(scopeType)}` : ''}`,
    ),
  resolveExportPreset: (params: { base_preset?: string; project_id?: string; character_form_id?: string }) => {
    const qs = new URLSearchParams()
    if (params.base_preset) qs.set('base_preset', params.base_preset)
    if (params.project_id) qs.set('project_id', params.project_id)
    if (params.character_form_id) qs.set('character_form_id', params.character_form_id)
    return req<ResolvedExportPreset>(`/export-presets/resolve?${qs.toString()}`)
  },
  getWatchFolderStatus: () => req<Record<string, any>>('/watch-folder/status'),
  toggleWatchFolder: (enabled: boolean) =>
    req<Record<string, any>>('/watch-folder/toggle', {
      method: 'POST',
      body: JSON.stringify({ enabled }),
    }),
  scanWatchFolderNow: () => req<Record<string, any>>('/watch-folder/scan-now', { method: 'POST' }),

  // Phase 3: Director Feedback, Vision QA & Auto-Pilot Easy Queue
  proposeDirectorFeedback: (
    projectId: string,
    chunkId: string,
    body: { user_note: string; quick_tags?: string[]; frame_index?: number | null },
  ) =>
    req<DirectorFeedbackRecord>(`/projects/${projectId}/chunks/${chunkId}/director-feedback`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  listDirectorFeedback: (projectId: string, chunkId: string) =>
    req<{ items: DirectorFeedbackRecord[] }>(`/projects/${projectId}/chunks/${chunkId}/director-feedback`),
  applyDirectorFeedback: (
    projectId: string,
    chunkId: string,
    feedbackId: string,
    body: {
      apply_tags?: boolean
      apply_prompts?: boolean
      apply_knobs?: boolean
      save_taste_rule?: boolean
      auto_render?: boolean
      render_stage_override?: 'none' | 'keyframe' | 'video' | 'both' | null
    },
  ) =>
    req<{
      feedback_id: string
      status: string
      applied_changes: Record<string, any>
      render_stage: string
      queued_jobs: any[]
      chunk: Chunk
    }>(`/projects/${projectId}/chunks/${chunkId}/director-feedback/${feedbackId}/apply`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  runChunkVisionQA: (projectId: string, chunkId: string, stage: 'auto' | 'keyframe' | 'video' = 'auto') =>
    req<{ qa: VisionQAResult; chunk: Chunk }>(`/projects/${projectId}/chunks/${chunkId}/vision-qa`, {
      method: 'POST',
      body: JSON.stringify({ stage }),
    }),
  previewAutopilotEasy: (projectId: string) =>
    req<{
      easy_ready_count: number
      easy_chunk_ids: string[]
      easy_chunk_indices: number[]
      held_medium_hard_count: number
      already_rendered_count: number
      skipped_policy_count: number
    }>(`/projects/${projectId}/autopilot-easy/preview`),
  queueAutopilotEasy: (
    projectId: string,
    body?: { limit?: number; auto_enable_static_bg_lock?: boolean; include_keyframes?: boolean; include_videos?: boolean },
  ) =>
    req<{
      batch_id: string | null
      queued_chunks: number
      queued_jobs: number
      chunk_indices: number[]
      held_medium_hard_count?: number
    }>(`/projects/${projectId}/jobs/autopilot-easy`, {
      method: 'POST',
      body: JSON.stringify(body || { limit: 10 }),
    }),
  listTrainingPairs: (projectId: string, limit = 200) =>
    req<{
      series_name: string
      count: number
      items: {
        id: string
        pair_kind: string
        origin_model: string
        quality_score: number
        caption: string
        chunk_index?: number | null
        view_angle?: string | null
        target_url?: string | null
        source_url?: string | null
        created_at: string
      }[]
    }>(`/projects/${projectId}/self-improvement/training-pairs?limit=${limit}`),
  deleteTrainingPair: (pairId: string) =>
    req<{ deleted: boolean; pair_id: string }>(`/self-improvement/training-pairs/${pairId}`, { method: 'DELETE' }),
  pruneTrainingPairs: (projectId: string) =>
    req<{ pruned: number; remaining: number }>(`/projects/${projectId}/self-improvement/training-pairs/prune`, {
      method: 'POST',
    }),

  // Phase 1 Multi-User LAN Auth, Co-Director Sharing & Per-Chunk Bug Reports
  getAuthMe: () =>
    req<{
      authenticated: boolean
      user: {
        id: string
        username: string
        display_name: string
        role: 'admin' | 'creator' | 'viewer'
        can_use_frontier: boolean
      } | null
    }>('/auth/me'),
  login: (username: string, password: string) =>
    req<{ authenticated: boolean; user: any }>('/auth/login', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    }),
  logout: () => req<{ authenticated: boolean }>('/auth/logout', { method: 'POST' }),
  changePassword: (current_password: string, new_password: string) =>
    req<{ ok: boolean }>('/auth/change-password', {
      method: 'POST',
      body: JSON.stringify({ current_password, new_password }),
    }),
  listUsers: () => req<{ users: any[] }>('/admin/users'),
  createUser: (body: {
    username: string
    password: string
    display_name?: string
    role?: 'admin' | 'creator' | 'viewer'
    storage_quota_gb?: number
    monthly_frontier_budget_usd?: number
  }) => req<any>('/admin/users', { method: 'POST', body: JSON.stringify(body) }),
  updateUser: (
    userId: string,
    body: {
      display_name?: string
      password?: string
      role?: 'admin' | 'creator' | 'viewer'
      storage_quota_gb?: number
      monthly_frontier_budget_usd?: number
      is_active?: boolean
    },
  ) => req<any>(`/admin/users/${userId}`, { method: 'PATCH', body: JSON.stringify(body) }),
  listProjectShares: (projectId: string) => req<{ shares: any[] }>(`/projects/${projectId}/shares`),
  upsertProjectShare: (projectId: string, userId: string, permission: 'co_director' | 'viewer' = 'co_director') =>
    req<any>(`/projects/${projectId}/shares`, {
      method: 'POST',
      body: JSON.stringify({ user_id: userId, permission }),
    }),
  removeProjectShare: (projectId: string, userId: string) =>
    req<any>(`/projects/${projectId}/shares/${userId}`, { method: 'DELETE' }),
  createBugReport: (
    projectId: string,
    body: { chunk_id?: string | null; chunk_index?: number | null; category: 'bug' | 'ux' | 'quality' | 'idea'; note: string },
  ) =>
    req<any>(`/projects/${projectId}/bug-reports`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  listBugReports: (projectId: string, status?: string) =>
    req<{ items: any[] }>(`/projects/${projectId}/bug-reports${status ? `?status=${status}` : ''}`),
  createAppFeedback: (body: {
    category: 'bug' | 'ux' | 'quality' | 'idea'
    note: string
    project_id?: string | null
    chunk_id?: string | null
    chunk_index?: number | null
    context?: Record<string, any>
  }) =>
    req<any>('/feedback', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  listAppFeedback: (params?: { status?: string; scope?: string }) => {
    const qs = new URLSearchParams()
    if (params?.status) qs.set('status', params.status)
    if (params?.scope) qs.set('scope', params.scope)
    const suffix = qs.toString() ? `?${qs.toString()}` : ''
    return req<{ items: any[] }>(`/feedback${suffix}`)
  },
  patchBugReport: (reportId: string, body: { status?: string; resolution_note?: string }) =>
    req<any>(`/bug-reports/${reportId}`, { method: 'PATCH', body: JSON.stringify(body) }),
  startProjectUpscale: (
    projectId: string,
    body: {
      engine: 'seedvr2_7b_sharp' | 'realesrgan_anime' | 'ultrasharp_4x'
      target_preset: '1080p' | '1440p' | '4k' | '2x'
      color_correction?: 'lab' | 'wavelet' | 'adain' | 'none'
      merge_id?: string | null
    },
  ) => req<{ run: any; job: any }>(`/projects/${projectId}/upscale`, { method: 'POST', body: JSON.stringify(body) }),
  listProjectUpscales: (projectId: string) => req<{ items: any[] }>(`/projects/${projectId}/upscales`),
  deleteProjectUpscale: (projectId: string, runId: string) =>
    req<{ deleted: boolean }>(`/projects/${projectId}/upscales/${runId}`, { method: 'DELETE' }),
  getChunkSplitPreview: (projectId: string, chunkId: string, splitFrame?: number) =>
    req<ChunkSplitPreview>(
      `/projects/${projectId}/chunks/${chunkId}/split-preview${splitFrame != null ? `?split_frame=${splitFrame}` : ''}`,
    ),
  splitChunk: (
    projectId: string,
    chunkId: string,
    body: { split_frame: number; preserve_part_a_takes?: boolean },
  ) =>
    req<{
      project_id: string
      split_frame: number
      split_sec: number
      part_a_chunk_id: string
      part_b_chunk_id: string
      part_a_index: number
      part_b_index: number
      part_a_frames: number
      part_b_frames: number
      before_chunk_count: number
      after_chunk_count: number
    }>(`/projects/${projectId}/chunks/${chunkId}/split`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  getFlowHandoff: (chunkId: string) =>
    req<FlowHandoffResponse>(`/chunks/${chunkId}/flow-handoff`),
  uploadFlowVideoTake: async (chunkId: string, file: File, sourceLabel: 'google_flow' | 'external_vfx' = 'google_flow') => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('source_label', sourceLabel)
    const res = await fetch(`${API_BASE}/chunks/${chunkId}/video-takes/upload`, {
      method: 'POST',
      body: fd,
    })
    if (!res.ok) {
      let msg = `${res.status} ${res.statusText}`
      const raw = await res.text().catch(() => '')
      if (raw) {
        try {
          const parsed = JSON.parse(raw)
          if (parsed?.detail) msg = typeof parsed.detail === 'string' ? parsed.detail : JSON.stringify(parsed.detail)
          else msg = raw.slice(0, 300)
        } catch {
          msg = raw.slice(0, 300)
        }
      }
      throw new Error(msg)
    }
    return (await res.json()) as { take_id: string; version: number; verification: any; chunk: Chunk }
  },
  listDirectorChatMessages: (projectId: string, limit = 60) =>
    req<{ messages: DirectorChatMessage[] }>(`/projects/${projectId}/chat/messages?limit=${limit}`),
  sendDirectorChatMessage: (
    projectId: string,
    body: {
      message: string
      chunk_id?: string | null
      selected_chunk_ids?: string[]
      include_frame?: boolean
      include_character_sheets?: boolean
      engine_mode?: 'auto' | 'local' | 'frontier'
    },
  ) =>
    req<{ user_message: DirectorChatMessage; assistant_message: DirectorChatMessage }>(
      `/projects/${projectId}/chat/messages`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  clearDirectorChatMessages: (projectId: string) =>
    req<{ cleared: boolean }>(`/projects/${projectId}/chat/messages`, { method: 'DELETE' }),
  applyDirectorChatAction: (projectId: string, messageId: string, actionId: string) =>
    req<{
      message: DirectorChatMessage
      lesson?: SeriesLesson | null
      updated_chunk: Chunk | null
      queued_jobs: JobRecord[]
      action_result?: Record<string, any> | null
      ui_intent: {
        kind:
          | 'open_split_preview'
          | 'refresh_nle'
          | 'jump_to_chunk'
          | 'refresh_characters'
          | 'refresh_project'
          | 'refresh_campaigns'
        chunk_id?: string
        form_id?: string
        split_frame?: number | null
      } | null
    }>(`/projects/${projectId}/chat/messages/${messageId}/actions/${actionId}/apply`, { method: 'POST' }),
  // Server-Side Overnight / Autonomous Director Campaigns
  listProjectCampaigns: (projectId: string) =>
    req<{ campaigns: DirectorCampaign[]; active_campaign: DirectorCampaign | null }>(
      `/projects/${projectId}/campaigns`,
    ),
  createProjectCampaign: (
    projectId: string,
    body: {
      title: string
      brief_text?: string
      stages?: Array<{ key: string; type: string; title: string; params?: Record<string, any> }>
      config?: Record<string, any>
      auto_start?: boolean
    },
  ) =>
    req<{ campaign: DirectorCampaign }>(`/projects/${projectId}/campaigns`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  startCampaign: (campaignId: string, configPatch?: Record<string, any>) =>
    req<{ campaign: DirectorCampaign }>(`/campaigns/${campaignId}/start`, {
      method: 'POST',
      body: JSON.stringify({ config_patch: configPatch || null }),
    }),
  pauseCampaign: (campaignId: string) =>
    req<{ campaign: DirectorCampaign }>(`/campaigns/${campaignId}/pause`, { method: 'POST' }),
  resumeCampaign: (campaignId: string) =>
    req<{ campaign: DirectorCampaign }>(`/campaigns/${campaignId}/resume`, { method: 'POST' }),
  stopCampaign: (campaignId: string) =>
    req<{ campaign: DirectorCampaign }>(`/campaigns/${campaignId}/stop`, { method: 'POST' }),
  listCampaignEvents: (campaignId: string, limit = 80) =>
    req<{ events: DirectorCampaignEvent[] }>(`/campaigns/${campaignId}/events?limit=${limit}`),
  undoDirectorChatAction: (projectId: string, messageId: string, actionId: string) =>
    req<{ message: DirectorChatMessage; updated_chunk: Chunk | null }>(
      `/projects/${projectId}/chat/messages/${messageId}/actions/${actionId}/undo`,
      { method: 'POST' },
    ),
  listSeriesLessons: (projectId: string) =>
    req<{
      series_name: string
      lessons: SeriesLesson[]
      harness_skills: { id: string; title: string; tags: string[]; priority: number }[]
    }>(`/projects/${projectId}/series-lessons`),
  distillSeriesLesson: (
    projectId: string,
    body: { message_id?: string | null; chunk_id?: string | null; user_note?: string | null },
  ) =>
    req<{ lesson: SeriesLesson }>(`/projects/${projectId}/series-lessons/distill`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  createSeriesLesson: (
    projectId: string,
    body: {
      title: string
      lesson_text: string
      category?: SeriesLesson['category']
      tags?: string[]
      source_chunk_id?: string | null
      source_message_id?: string | null
    },
  ) =>
    req<{ lesson: SeriesLesson }>(`/projects/${projectId}/series-lessons`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  updateSeriesLesson: (
    projectId: string,
    lessonId: string,
    body: Partial<Pick<SeriesLesson, 'title' | 'lesson_text' | 'category' | 'tags' | 'status'>>,
  ) =>
    req<{ lesson: SeriesLesson }>(`/projects/${projectId}/series-lessons/${lessonId}`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    }),
  deleteSeriesLesson: (projectId: string, lessonId: string) =>
    req<{ ok: boolean; deleted_id: string }>(`/projects/${projectId}/series-lessons/${lessonId}`, {
      method: 'DELETE',
    }),
  getAuditStatus: (projectId: string) =>
    req<{
      playbook_scout: {
        run_id: string
        status: 'running' | 'completed' | 'failed'
        phase: string
        scanned: number
        total: number
        vfx_counts?: Record<string, number>
        camera_counts?: Record<string, number>
        proposed_lessons?: {
          title: string
          category: SeriesLesson['category']
          tags: string[]
          lesson_text: string
        }[]
        saved_lesson_ids?: string[]
        error?: string | null
      } | null
      render_audit: {
        run_id: string
        status: 'running' | 'completed' | 'failed'
        phase: string
        stage1_scanned: number
        stage1_total: number
        stage1_flagged: number
        stage2_checked: number
        stage2_total: number
        stage2_used_frontier: boolean
        dismissed_false_positives: number
        verified_defects?: {
          chunk_id: string
          chunk_index: number
          scene_index: number
          frames: number
          vt_model: string
          vt_version: number
          severity: number
          defects: string[]
          evidence: string
          recommended_fix: string
          adjudicated_by: string
        }[]
        error?: string | null
      } | null
    }>(`/projects/${projectId}/audit/status`),
  startPlaybookScout: (
    projectId: string,
    body?: { chunk_indices?: number[]; max_chunks?: number; use_frontier_synthesis?: boolean; auto_save?: boolean },
  ) =>
    req<{ started: boolean; already_running?: boolean; state: any }>(
      `/projects/${projectId}/audit/playbook-scout`,
      { method: 'POST', body: JSON.stringify(body || {}) },
    ),
  startRenderAudit: (
    projectId: string,
    body?: {
      chunk_indices?: number[]
      min_stage1_severity?: number
      max_stage2_candidates?: number
      use_frontier_stage2?: boolean
    },
  ) =>
    req<{ started: boolean; already_running?: boolean; state: any }>(
      `/projects/${projectId}/audit/render-sweep`,
      { method: 'POST', body: JSON.stringify(body || {}) },
    ),
  // NLE Editorial Sequence, Revisions, Waveforms & Edit Proxies
  getNleSequence: (projectId: string) =>
    req<NleSequenceState>(`/projects/${projectId}/nle/sequence`),
  commitNleRevision: (
    projectId: string,
    body: { summary: string; sync_lock?: boolean; items: NleClipItem[]; layers?: NleLayerItem[] },
  ) =>
    req<NleSequenceState>(`/projects/${projectId}/nle/revisions`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  undoNleRevision: (projectId: string) =>
    req<NleSequenceState>(`/projects/${projectId}/nle/undo`, { method: 'POST' }),
  redoNleRevision: (projectId: string) =>
    req<NleSequenceState>(`/projects/${projectId}/nle/redo`, { method: 'POST' }),
  syncNleChunks: (projectId: string) =>
    req<NleSequenceState>(`/projects/${projectId}/nle/sync-chunks`, { method: 'POST' }),
  getNleWaveform: (projectId: string) =>
    req<NleWaveformData>(`/projects/${projectId}/nle/waveform`),
  backfillNleProxies: (projectId: string, includeSources = true, maxItems = 80) =>
    req<{ created_takes: number; created_sources: number; errors: number; state: NleSequenceState }>(
      `/projects/${projectId}/nle/backfill-proxies?include_sources=${includeSources}&max_items=${maxItems}`,
      { method: 'POST' },
    ),
  renderNleRevision: (projectId: string, body: { name?: string; crf?: number }) =>
    req<{ merge: MergeOutput; duration_sec: number; revision_num: number }>(
      `/projects/${projectId}/nle/render-revision`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  extractNleLayer: (
    projectId: string,
    body: {
      chunk_id: string
      video_take_id?: string | null
      in_frame?: number
      out_frame?: number | null
      start_frame?: number
      track?: string
      mode: 'subject_matte' | 'luma_vfx' | 'chroma_key' | 'sam3_prompt'
      threshold?: number
      feather_px?: number
      key_color?: string
      mask_prompt?: string
      label?: string
    },
  ) =>
    req<{ layer: NleLayerItem; state: NleSequenceState }>(`/projects/${projectId}/nle/layers/extract`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  queueNleStyleShiftLayer: (
    projectId: string,
    body: {
      chunk_id: string
      video_take_id?: string | null
      in_frame?: number | null
      out_frame?: number | null
      start_frame?: number | null
      track?: string
      output_target?: 'layer' | 'video_take'
      scope: StyleShiftScope
      mask_prompt?: string | null
      source_mask_prompt?: string | null
      target_mask_prompt?: string | null
      replacement_prompt?: string | null
      replacement_character_form_id?: string | null
      auto_clean_plate?: boolean
      clean_plate_dilate_px?: number
      blocking_mode?: StyleShiftBlockingMode
      occluder_mask_prompt?: string | null
      prop_shape?: StyleShiftPropShape
      mask_source?: 'base_render' | 'source_clip' | 'composite'
      threshold?: number
      feather_px?: number
      dilate_px?: number
      transition?: StyleShiftTransition
      transition_frames?: number
      beats: StyleShiftBeat[]
      label?: string | null
    },
  ) =>
    req<{
      job: JobRecord
      chunk_id: string
      scope: StyleShiftScope
      track: string
      output_target: 'layer' | 'video_take'
      target_mask_prompt?: string | null
      auto_clean_plate?: boolean
      clean_plate_dilate_px?: number
      beats: StyleShiftBeat[]
    }>(`/projects/${projectId}/nle/layers/style-shift`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  previewNleStyleShiftMask: (
    projectId: string,
    body: {
      chunk_id: string
      video_take_id?: string | null
      in_frame?: number
      out_frame?: number | null
      mask_prompt: string
      mask_source?: 'base_render' | 'source_clip' | 'composite'
      threshold?: number
    },
  ) =>
    req<{
      preview_file: string
      preview_url: string
      mask_prompt: string
      frame_count: number
    }>(`/projects/${projectId}/nle/layers/style-shift/preview-mask`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
}

export interface NleLayerItem {
  id: string
  track: string
  label: string
  source_chunk_id?: string | null
  source_chunk_index?: number | null
  file_name: string
  start_frame: number
  dur_frames: number
  opacity: number
  visible: boolean
  mode: string
}

export interface NleClipItem {
  id: string
  chunk_id: string
  chunk_index: number
  scene_index: number
  video_take_id?: string | null
  in_frame: number
  out_frame: number
  source_frames: number
  label: string
  transition_in_type: 'none' | 'cross_dissolve'
  transition_in_frames: number
}

export interface NleSequenceState {
  sequence: {
    id: string
    project_id: string
    name: string
    fps_num: number
    fps_den: number
    fps: number
    sync_lock: boolean
    current_revision_id: string
    updated_at: string
  }
  revision: {
    id: string
    revision_num: number
    parent_revision_id?: string | null
    summary: string
    created_at: string
    items: NleClipItem[]
    layers?: NleLayerItem[]
    edit_total_frames: number
    orig_total_frames: number
    sync_delta_frames: number
  }
  can_undo: boolean
  can_redo: boolean
  revision_count: number
  has_waveform: boolean
  proxy_stats: {
    rendered_takes: number
    proxied_takes: number
    source_chunks: number
    proxied_sources: number
  }
}

export interface NleWaveformLevel {
  bins_per_sec: number
  peaks: number[]
}

export interface NleWaveformData {
  duration_sec: number
  levels: {
    l0: NleWaveformLevel
    l1: NleWaveformLevel
    l2: NleWaveformLevel
  }
}

export interface DirectorChatAction {
  id: string
  type:
    | 'update_chunk_params'
    | 'queue_keyframe'
    | 'queue_video'
    | 'queue_analyze'
    | 'open_split_preview'
    | 'split_chunk'
    | 'merge_adjacent_chunks'
    | 'shift_chunk_boundary'
    | 'flag_split_review'
    | 'pick_keyframe'
    | 'activate_keyframe'
    | 'save_series_lesson'
    | 'mark_intro_unique'
    | 'run_autopilot_scene'
    | 'extract_g1_layer'
    | 'style_shift_layer'
    | 'jump_to_chunk'
    | 'update_character_form'
    | 'rebuild_character_sheet'
    | 'update_character_transformation'
    | 'assign_chunk_characters'
    | 'detect_chunk_cuts'
    | 'queue_batch_keyframes'
    | 'queue_batch_videos'
    | 'launch_dojo_ab'
    | 'graduate_dojo_winner'
    | 'plan_director_campaign'
  label: string
  summary: string
  chunk_id?: string | null
  chunk_index?: number | null
  chunk_ids?: string[] | null
  merge_chunk_ids?: string[] | null
  target_chunk_id?: string | null
  shift_frames?: number | null
  archive_rendered_takes?: boolean | null
  character_id?: string | null
  form_ids?: string[] | null
  replace_forms?: boolean | null
  ignore_direct_override?: boolean
  batch_mode?: 'all_ungenerated' | 'all_unrendered' | 'selected' | null
  auto_route_quality_lora?: boolean | null
  turbo_lora?: string | null
  dojo_stage?: 'video' | 'keyframe' | null
  dojo_template_id?: string | null
  dojo_session_id?: string | null
  min_frontier_score?: number | null
  min_margin?: number | null
  apply_to_project_defaults?: boolean | null
  save_as_preset?: boolean | null
  campaign_title?: string | null
  campaign_stages?: Array<{ key: string; type: string; title: string; chunk_ids?: string[] | null }> | null
  max_duration_minutes?: number | null
  qa_mode?: 'hybrid' | 'local_only' | 'frontier_only' | null
  frontier_call_cap?: number | null
  allow_autonomous_structural_edits?: boolean | null
  transformation_patch?: {
    direction?: 'alternate_to_primary' | 'primary_to_alternate'
    summary?: string | null
    opening_beat?: string | null
    midpoint_beat?: string | null
    lock_in_beat?: string | null
    anti_morph_negatives?: string | null
    mid_anchor_guidance?: string | null
  } | null
  form_id?: string | null
  form_patch?: {
    target_description?: string | null
    source_description?: string | null
    geometry_mode?: 'silhouette_lock' | 'target_redesign' | null
    pin_source_chunk_id?: string | null
    pin_source_frame_offset?: number | null
    pin_source_view_angle?: 'front' | 'three_quarter' | 'side' | 'back' | 'closeup' | null
  } | null
  design_directive?: string | null
  rebuild_mode?: 'full_redesign' | 'missing_views_only' | null
  allow_frontier?: boolean | null
  model_id?: string | null
  split_frame?: number | null
  extract_mode?: 'subject_matte' | 'luma_vfx' | 'chroma_key' | 'sam3_prompt' | null
  key_color?: string | null
  mask_prompt?: string | null
  shift_scope?: StyleShiftScope | null
  source_mask_prompt?: string | null
  target_mask_prompt?: string | null
  replacement_prompt?: string | null
  replacement_character_form_id?: string | null
  auto_clean_plate?: boolean | null
  clean_plate_dilate_px?: number | null
  depends_on?: string[]
  local_fallback?: boolean
  frame_offset?: number
  keyframe_take_id?: string
  lesson?: Pick<SeriesLesson, 'title' | 'category' | 'tags' | 'lesson_text'>
  patch?: { params?: Chunk['params']; keyframe_frame_offset?: number; [key: string]: unknown }
}

export interface DirectorCampaignStage {
  key: string
  type: 'dojo_ab' | 'editorial_fixes' | 'wave_a_unrendered' | 'wave_b_upgrades' | string
  title: string
  status: 'pending' | 'running' | 'completed' | 'skipped' | 'failed'
  params?: Record<string, any>
  state?: Record<string, any>
}

export interface DirectorCampaign {
  id: string
  project_id: string
  chat_message_id?: string | null
  title: string
  brief_text: string
  status: 'planned' | 'running' | 'paused' | 'stopping' | 'completed' | 'failed' | 'canceled'
  config: Record<string, any>
  stages: DirectorCampaignStage[]
  baseline_snapshot: Record<string, any>
  report: Record<string, any>
  started_at?: string | null
  deadline_at?: string | null
  finished_at?: string | null
  created_at: string
  updated_at: string
}

export interface DirectorCampaignEvent {
  id: string
  campaign_id: string
  stage_key: string
  level: 'info' | 'warning' | 'error' | string
  message: string
  chunk_id?: string | null
  artifact_path?: string | null
  metadata: Record<string, any>
  created_at: string
}

export interface DirectorChatMessage {
  id: string
  project_id: string
  chunk_id?: string | null
  chunk_index?: number | null
  merge_chunk_ids?: string[] | null
  target_chunk_id?: string | null
  shift_frames?: number | null
  archive_rendered_takes?: boolean | null
  role: 'user' | 'assistant'
  content: string
  actions: DirectorChatAction[]
  visual_context?: ('source' | 'keyframe' | 'clip_strip' | 'sheet')[] | null
  applied_action_ids: string[]
  undoable_action_ids: string[]
  action_job_ids?: Record<string, string>
  provider_model: string
  created_at: string
}

export interface SeriesLesson {
  id: string
  owner_user_id: string
  series_name: string
  category: 'character' | 'vfx_layer' | 'lighting' | 'motion' | 'prompting' | 'model_routing'
  tags: string[]
  title: string
  lesson_text: string
  source_project_id?: string | null
  source_chunk_id?: string | null
  source_message_id?: string | null
  confidence: number
  use_count: number
  status: 'active' | 'archived'
  created_at: string
  updated_at: string
}

export interface FlowHandoffResponse {
  chunk_id: string
  chunk_index: number
  project_name: string
  width: number
  height: number
  aspect_ratio: '16:9' | '9:16'
  fps: number
  original_frame_count: number
  duration_sec: number
  recommended_flow_mode: string
  flow_prompt: string
  flow_url: string
  zip_url: string
  assets: {
    role: 'start_frame' | 'end_frame' | 'character_sheet' | 'source_clip'
    label: string
    filename: string
    url: string
  }[]
}

export interface ChunkSplitPreview {
  chunk_id: string
  chunk_index: number
  scene_index: number
  total_frames: number
  fps: number
  start_sec: number
  end_sec: number
  min_split_frame: number
  max_split_frame: number
  recommended_frame: number
  split_frame: number
  split_sec: number
  mad_score: number
  active_jobs_blocking?: boolean
  candidates: { frame_idx: number; timestamp_sec: number; mad_score: number }[]
  part_a: {
    frames: number
    start_sec: number
    end_sec: number
    duration_sec: number
    last_frame_idx: number
    last_frame_data_url: string
  }
  part_b: {
    frames: number
    start_sec: number
    end_sec: number
    duration_sec: number
    first_frame_idx: number
    first_frame_data_url: string
  }
}

export interface VisionQAResult {
  stage: 'keyframe' | 'video'
  status: 'pass' | 'warn' | 'fail'
  score: number
  summary: string
  issues: string[]
  suggested_feedback_note: string
}

export interface DirectorFeedbackPlan {
  diagnosis: string
  confidence: number
  tag_ops: {
    add_form_ids: string[]
    remove_form_ids: string[]
    reason: string
  }
  prompt_ops: {
    style_prompt_append: string
    style_neg_append: string
    video_prompt_append: string
    video_neg_append: string
    clean_stale_analysis_prompts: boolean
  }
  knob_ops: {
    continuity_mode: string
    video_model_override: string
    static_bg_lock: boolean
    reverse_pass: boolean
    canny_low: number
    canny_high: number
    deflicker_strength: number
    stage1_hq: boolean
  }
  render_plan: {
    stage: 'none' | 'keyframe' | 'video' | 'both'
  }
  taste_memory_rule: {
    should_suggest: boolean
    form_id: string
    category: string
    positive: string
    negative: string
  }
  structural_op?: {
    action: 'none' | 'split_chunk' | 'merge_with_next' | 'merge_with_prev'
    split_frame: number
    reason: string
    target_chunk_ids?: string[]
    target_chunk_indices?: number[]
  }
}

export interface DirectorFeedbackRecord {
  id: string
  project_id: string
  chunk_id: string
  user_note: string
  quick_tags: string[]
  frame_index?: number | null
  proposal: DirectorFeedbackPlan
  provider_model: string
  status: 'pending' | 'applied' | 'dismissed'
  applied_changes?: Record<string, any> | null
  created_at: string
  applied_at?: string | null
}

export interface ExportPreset {
  id: string
  name: string
  scope_type: 'base' | 'episode' | 'character'
  scope_id: string
  resolution?: string | null
  codec?: string | null
  crf?: number | null
  fps_mode?: string | null
  audio_codec?: string | null
  destination_dir?: string | null
  verify_checksum: number
  is_default: number
}

export interface ResolvedExportPreset {
  effective: {
    resolution?: string | null
    codec?: string | null
    crf?: number | null
    fps_mode?: string | null
    audio_codec?: string | null
    destination_dir?: string | null
    verify_checksum?: number | null
  }
  base_preset_id: string
  base_preset_name: string
  applied_layers: { scope: string; id: string; name: string }[]
  field_provenance: Record<string, string>
}

export interface DriftMarker {
  id: string
  project_id: string
  chunk_id: string
  chunk_index: number
  video_take_id?: string | null
  keyframe_take_id?: string | null
  timecode_sec: number
  worst_frame_idx: number
  stage: string
  drift_score: number
  edge_score: number
  flicker_score: number
  warp_score: number
  palette_score: number
  failure_pattern: string
  severity: 'warning' | 'critical'
  diagnosis: string
  recommended_fix?: {
    action?: string
    label?: string
    params_patch?: Record<string, any>
  }
  seed?: number | null
  retry_count: number
  status: 'open' | 'accepted' | 'resolved'
  created_at: string
  updated_at: string
}

export function createTelemetrySocket(onMessage: (evt: { event: string; data: any }) => void): WebSocket {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  const ws = new WebSocket(`${proto}//${window.location.host}/api/v1/ws`)
  ws.onmessage = (ev) => {
    try {
      const parsed = JSON.parse(ev.data)
      onMessage(parsed)
    } catch {
      // ignore malformed frames
    }
  }
  return ws
}
