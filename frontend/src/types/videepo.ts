export type ImageModelId = 'flux2_dev' | 'flux2_klein_9b' | 'qwen_edit_2511'
export type StudioImageModelId = ImageModelId | 'frontier_nano_banana' | 'frontier_openai_image' | 'cloud_fal' | 'cloud_replicate' | 'cloud_wavespeed'
export type VideoModelId = 'ltx23' | 'wan22_vace' | 'minimax_h3' | 'cloud_gemini_omni'
export type ChunkProcessingPolicy = 'render' | 'passthrough_credits' | 'reuse_master_intro' | 'skip'
export type ShotDetectorId = 'transnetv2' | 'adaptive' | 'content'
export type ColorMatchMethod = 'mkl' | 'hm-mvgd-hm' | 'reinhard'
export type ControlMode = 'canny' | 'depth' | 'canny_depth' | 'vda_depth' | 'vda_canny_depth'
export type ContextWindowsMode = 'auto' | 'on' | 'off'
export type WhisperModelId = 'tiny.en' | 'base.en' | 'small.en' | 'small' | 'medium.en' | 'medium'
export type SceneType =
  | 'empty_environment'
  | 'space_or_fx'
  | 'character_shot'
  | 'vehicle_or_ship'
  | 'fade_or_dark'

export interface SheetRecommendation {
  asset_id: string
  form_id?: string | null
  name: string
  confidence: number
  detected_angle?: string
  reason: string
  status: 'auto_applied' | 'suggested' | 'accepted' | 'dismissed'
}

export type VisionQuality = 'fast' | 'balanced' | 'high'

export interface ChunkAnalysis {
  id: string
  chunk_id: string
  project_id: string
  status: string
  scene_type: SceneType
  scene_description: string
  lighting_and_setting: string
  recommended_sheets: SheetRecommendation[]
  unregistered_characters: { label: string; description: string }[]
  recommended_prompt: string
  recommended_neg_prompt: string
  use_grounded_prompt: boolean
  camera_motion: string
  motion_description: string
  motion_intensity: 'minimal' | 'moderate' | 'high'
  mid_chunk_entrances: { label: string; description: string }[]
  recommended_video_prompt: string
  recommended_video_neg_prompt: string
  use_grounded_video_prompt: boolean
  video_advisory: string
  model_used: string
  analyzed_at: string
}

export interface ModelSpec {
  id: string
  label: string
  description: string
  default_params: Record<string, any>
}

export interface HarnessProfileInfo {
  profile_id: string
  label: string
  rationale: string
  tier: 'tier_s' | 'tier_a' | 'tier_b' | 'tier_c'
  detected_gpu_name?: string | null
  detected_vram_gb: number
  vision_provider: string
  vision_online: boolean
  strict_local_only: boolean
  allow_frontier: boolean
  allow_frontier_sheets: boolean
  default_keyframe_model: string
  default_video_model: string
  ltx_stage1_mode: string
  qa_mode: 'hybrid' | 'local_only' | 'frontier_only'
  frontier_call_cap: number
  sheet_local_view_model: string
  sheet_target_angles: string[]
  sheet_candidates_per_angle: number
  sheet_max_local_iterations: number
  sheet_pass_threshold: number
  wave_a_batch_size: number
  wave_b_batch_size: number
  qa_sample_per_batch: number
  exclusive_gpu_handoff: boolean
  vision_concurrency: number
  minimax_h3_available: boolean
}

export interface SystemHealth {
  status: string
  comfyui: {
    online: boolean
    url: string
    comfyui_version?: string
    pytorch_version?: string
    gpu_name?: string
    vram_total_gb?: number
    vram_free_gb?: number
    gguf_available?: boolean
    tier_b_models?: Record<string, any>
    low_vram_warnings?: string[]
    error?: string
  }
  hardware_tier?: HardwareTierInfo | null
  harness_profile?: HarnessProfileInfo | null
  vram_residency?: {
    warm_models: string[]
    last_loaded_model: string | null
    gpu_vram_total_gb: number | null
    flux_ltx_both_warm: boolean
  } | null
  vision?: {
    online: boolean
    url: string
    model: string
    provider?: string
    served_model?: string
    available_models?: string[]
    model_ready?: boolean
    sleep_mode_supported?: boolean
    sleeping?: boolean
    starting?: boolean
    remote_gpu_agent?: boolean
    error?: string
  }
  blender?: {
    available: boolean
    transport: 'local' | 'gpu_agent' | 'none'
    version?: string | null
    local_available?: boolean
    remote_available?: boolean
  }
  pose_layering?: Record<string, any>
  astra?: {
    available: boolean
    cli_installed: boolean
    cli_version?: string | null
    auth_present: boolean
    model: string
    transport: string
    label?: string
    provider?: string
    native_video_tool: boolean
    input_mode: string
    max_scene_chunks: number
    error?: string
  }
  frontier?: FrontierHealth
  wave1?: {
    models_dir: string
    offline_mode: boolean
    color_matcher: { available: boolean; methods: ColorMatchMethod[]; default: ColorMatchMethod }
    dinov2_onnx: { runtime_available: boolean; model_cached: boolean; model_path: string; hdbscan_available: boolean }
    transnetv2_onnx: { runtime_available: boolean; model_cached: boolean; model_path: string }
    timeline_export: { available: boolean; formats: ('otio' | 'fcpxml' | 'edl')[] }
    faster_whisper: { available: boolean; default_model: WhisperModelId; device: string; compute_type: string }
  }
  wave2?: {
    depth_anything_v2_onnx: {
      runtime_available: boolean
      model_cached: boolean
      model_path: string
      control_modes: ControlMode[]
      default_control_mode: ControlMode
    }
    video_depth_anything?: {
      docker_available: boolean
      image_present: boolean
      image: string
      model_cached: boolean
      model_path: string
      encoder: string
      input_size: number
      available: boolean
      modes: ControlMode[]
    }
    comfy_core_upgrades: {
      nag_guidance: boolean
      ltx_context_windows: boolean
      wan_context_windows: boolean
      normalize_latent_start: boolean
    }
    dojo_perceptual_qa: {
      optical_flow_warp: boolean
      ssim: boolean
      pyiqa_available: boolean
      auto_prune_supported: boolean
    }
    lora_trainers: {
      comfy_loras_dir: string
      comfy_loras_writable: boolean
      ai_toolkit: {
        installed: boolean
        repo_present: boolean
        venv_ready: boolean
        dir: string
        python: string | null
        supports: string[]
      }
      musubi_tuner: {
        installed: boolean
        repo_present: boolean
        venv_ready: boolean
        dir: string
        python: string | null
        supports: string[]
      }
      setup_script: string
    }
  }
  minimax_h3?: {
    nodes_present?: boolean
    available: boolean
    blocked_reason?: string | null
    fun_controlnet_node: boolean
  }
  models: {
    image: ModelSpec[]
    video: ModelSpec[]
  }
  defaults: {
    image_model: ImageModelId
    video_model: VideoModelId
    vision_url?: string
    vision_model?: string
    legacy_import_workdir: string
    legacy_import_available: boolean
  }
}

export interface SystemDoctorCheck {
  id: string
  title: string
  status: 'pass' | 'warn' | 'fail'
  detail: string
  fix?: string
}

export interface SystemDoctorModelSpec {
  id: string
  label: string
  subfolder: string
  filename: string
  size_gb: number
  required: boolean
  license_family: string
  repo_id?: string
  repo_path?: string
}

export interface SystemDoctorNodeSpec {
  id: string
  name: string
  node_class: string
  repo_url: string
  required: boolean
  purpose: string
}

export interface SystemDoctorBlueprint {
  tier: 'tier_s' | 'tier_a' | 'tier_b' | 'tier_c'
  label: string
  comfyui_flags: string[]
  vision_engine: string
  vision_model: string
  vision_setup_cmd: string
  default_image_model: string
  default_video_model: string
  notes: string
  models: SystemDoctorModelSpec[]
  custom_nodes: SystemDoctorNodeSpec[]
}

export interface SystemDoctorReport {
  os: string
  tier: 'tier_s' | 'tier_a' | 'tier_b' | 'tier_c'
  hardware_tier: HardwareTierInfo
  blueprint: SystemDoctorBlueprint
  summary: {
    pass: number
    warn: number
    fail: number
    ready: boolean
  }
  checks: SystemDoctorCheck[]
  missing_models: SystemDoctorModelSpec[]
  missing_nodes: SystemDoctorNodeSpec[]
  blender?: {
    available: boolean
    transport?: string
    version?: string | null
  }
  next_commands: string[]
}

export type StyleShiftBlockingMode = 'auto' | 'blender_3d' | 'motion_guide_2d'
export type StyleShiftPropShape = 'auto' | 'wheel' | 'box' | 'cylinder'

export interface ProjectStats {
  chunk_count: number
  analyzed_count?: number
  keyframes_done: number
  videos_done: number
  sheet_count: number
  merge_count: number
  credits_chunks?: number
  reused_intro_chunks?: number
  inbox_open_count?: number
}

export interface UpscaleRun {
  id: string
  project_id: string
  source_label: string
  source_path: string
  output_path: string
  engine: 'seedvr2_7b_sharp' | 'realesrgan_anime' | 'ultrasharp_4x'
  target_preset: '1080p' | '1440p' | '4k' | '2x'
  target_width: number
  target_height: number
  color_correction: string
  status: 'queued' | 'running' | 'completed' | 'failed'
  duration_sec: number
  file_size_bytes: number
  error_message: string
  created_at: string
  finished_at?: string | null
}

export interface Project {
  id: string
  name: string
  description: string
  project_mode?: 'restyle' | 'upscale_only'
  source_video_path: string | null
  source_mode: 'none' | 'uploaded' | 'attached'
  source_meta: {
    fps?: number
    total_frames?: number
    width?: number
    height?: number
    duration?: number
    has_audio?: boolean
    file_size_bytes?: number
    filename?: string
  }
  work_dir: string
  width: number
  height: number
  effective_fps: number
  detector: ShotDetectorId
  threshold: number
  min_scene_frames: number
  max_chunk_frames: number
  color_match_method?: ColorMatchMethod
  control_mode?: ControlMode
  whisper_model?: WhisperModelId
  auto_transcribe?: boolean
  transcript_status?: {
    status: string
    model_used: string
    language: string
    duration_sec: number
    srt_path?: string | null
    updated_at: string
  } | null
  default_image_model: ImageModelId
  default_video_model: VideoModelId
  default_style_prompt: string
  default_style_neg: string
  default_video_prompt: string
  default_video_neg: string
  comfy_url: string
  series_name?: string
  season_num?: number | null
  episode_num?: number | null
  episode_code?: string
  episode_title?: string
  intake_summary?: Record<string, any>
  vision_url?: string
  vision_model?: string
  vision_auto_analyze?: boolean
  vision_auto_apply_threshold?: number
  vision_analysis_quality?: VisionQuality
  pipeline_config: Record<string, any>
  external_pipeline_id: string | null
  created_at: string
  updated_at: string
  stats: ProjectStats
}

export interface Asset {
  id: string
  project_id: string
  kind: 'character_sheet' | 'style_ref' | 'direct_override' | 'flf2v_end' | 'flf2v_mid'
  name: string
  file_path: string
  description: string
  is_sheet: boolean
  role: string
  external_pipeline_id?: string | null
  created_at: string
}

export interface PromptPreset {
  id: string
  project_id: string
  kind: 'keyframe' | 'video'
  name: string
  prompt: string
  negative_prompt: string
  created_at: string
}

export interface KeyframeTake {
  id: string
  chunk_id: string
  version: number
  model_id: string
  file_path: string
  prompt_used: string
  neg_prompt_used: string
  params: Record<string, any>
  sheet_ids: string[]
  source_type: 'comfyui' | 'direct_override' | 'chained' | 'derived_from_parent' | 'frontier' | 'external_vfx'
  is_favorite: boolean
  is_active: boolean
  created_at: string
}

export interface VideoTake {
  id: string
  chunk_id: string
  version: number
  model_id: string
  file_path: string
  keyframe_take_id: string | null
  prompt_used: string
  neg_prompt_used: string
  params: Record<string, any>
  source_in_frame?: number | null
  source_out_frame?: number | null
  is_favorite: boolean
  is_active: boolean
  created_at: string
}

export interface ChunkTakeCoverage {
  take_id: string | null
  take_version: number | null
  chunk_range: [number, number]
  take_range: [number, number]
  covered_local_range: [number, number]
  take_trim_offset: number
  covered_frames: number
  total_frames: number
  missing_head_frames: number
  missing_tail_frames: number
  is_complete: boolean
  is_partial: boolean
}

export interface Chunk {
  id: string
  project_id: string
  chunk_index: number
  scene_index: number
  sub_chunk_index: number
  sub_chunk_count: number
  start_sec: number
  end_sec: number
  duration_sec: number
  original_frame_count: number
  source_in_frame?: number | null
  source_out_frame?: number | null
  partial_coverage?: ChunkTakeCoverage | null
  wan_length: number
  ltx_length: number
  source_clip_av_path: string | null
  source_clip_raw_path: string | null
  source_keyframe_path: string | null
  keyframe_frame_offset: number
  continuity_mode: 'chain' | 'independent'
  continuity_stale: boolean
  image_model_override: string | null
  video_model_override: string | null
  style_prompt_override: string | null
  style_neg_override: string | null
  video_prompt_override: string | null
  video_neg_override: string | null
  params: {
    image?: Record<string, any>
    video?: Record<string, any>
  }
  direct_override_asset_id: string | null
  flf2v_end_asset_id: string | null
  flf2v_mid_asset_id?: string | null
  flf2v_mid_frame_idx?: number | null
  extra_vace_ref_asset_id: string | null
  look_ref_chunk_id?: string | null
  look_ref_chunk_index?: number | null
  look_ref_frame_mode?: 'first' | 'middle' | 'last' | 'custom'
  look_ref_frame_offset?: number
  color_match_enabled?: boolean
  color_match_method?: ColorMatchMethod | null
  control_mode?: ControlMode | null
  dialogue_text?: string
  dialogue_segments?: { start: number; end: number; text: string }[]
  processing_policy?: ChunkProcessingPolicy
  policy_reason?: string
  intro_unique?: boolean
  master_intro_id?: string | null
  master_intro_offset_sec?: number
  character_sheet_ids: string[]
  character_form_ids?: string[]
  style_profile_id?: string | null
  character_form_style_overrides?: Record<string, string>
  analysis: ChunkAnalysis | null
  keyframe_takes: KeyframeTake[]
  video_takes: VideoTake[]
  source_link?: ChunkSourceLink | null
  source_segments?: {
    id: string
    segment_order: number
    child_start_frame: number
    child_end_frame: number
    parent_chunk_id: string
    parent_chunk_index: number
    parent_offset_frames: number
    speed_ratio: number
    transition_type: 'cut' | 'crossfade'
    transition_frames: number
    match_score: number
    parent_has_render?: boolean
    is_synced?: boolean
  }[]
  derived_children_count?: number
  shot_archetype?: {
    archetype: string
    label: string
    difficulty: 'easy' | 'medium' | 'hard'
    recommend_static_bg_lock: boolean
    recommend_frontier_kf: boolean
    recommend_hq_stage1: boolean
    recommend_same_scene_chain: boolean
    reasons: string[]
  }
}

export interface ChunkSourceLink {
  id: string
  child_chunk_id: string
  child_project_id: string
  parent_chunk_id: string
  parent_project_id: string
  parent_project_name?: string
  parent_chunk_index: number
  parent_frame_count?: number
  parent_duration_sec?: number
  offset_frames: number
  speed_ratio: number
  derive_mode: 'slice_video' | 'look_ref_rerender'
  audio_mode: 'keep_child' | 'use_parent'
  match_score: number
  source_parent_take_id: string | null
  parent_active_take_id?: string | null
  parent_has_render?: boolean
  parent_has_keyframe?: boolean
  is_synced?: boolean
  is_stale?: boolean
  ready_to_derive?: boolean
  created_at: string
  updated_at: string
}

export interface IntroMatchCandidate {
  parent_chunk_id: string
  parent_project_id: string
  parent_project_name: string
  parent_chunk_index: number
  parent_frame_count: number
  parent_duration_sec: number
  parent_has_render: boolean
  offset_frames: number
  speed_ratio: number
  match_score: number
  preview_path: string | null
}

export interface IntroMatchRow {
  child_chunk_id: string
  child_chunk_index: number
  child_frame_count: number
  child_duration_sec: number
  tier: 'strong' | 'review' | 'unmatched'
  best_match: IntroMatchCandidate | null
  alternates: IntroMatchCandidate[]
  existing_link: Record<string, any> | null
}

export interface IntroMatcherScanResponse {
  project_id: string
  searched_project_ids: string[]
  intro_count: number
  candidate_count: number
  strong_count: number
  review_count: number
  unmatched_count: number
  strong_threshold: number
  min_score: number
  matches: IntroMatchRow[]
}

export interface MergeOutput {
  id: string
  project_id: string
  name: string
  chunk_indices: number[]
  video_take_ids: string[]
  is_contiguous: boolean
  rendered_path: string
  source_ref_path: string
  duration_sec: number
  created_at: string
}

export interface JobRecord {
  id: string
  project_id: string
  batch_id: string | null
  job_type:
    | 'split'
    | 'transcribe'
    | 'analyze'
    | 'locate_boxes'
    | 'scout_shots'
    | 'keyframe'
    | 'video'
    | 'sheet_studio'
    | 'astra'
    | 'dojo'
    | 'autopilot'
    | 'vfx_restyle'
    | 'local_vfx'
    | 'style_shift_layer'
    | 'train_lora'
    | 'merge'
    | 'upscale'
  model_id: string | null
  chunk_id: string | null
  chunk_index: number | null
  status: 'queued' | 'running' | 'completed' | 'canceled' | 'failed'
  comfy_prompt_id: string | null
  progress_current: number
  progress_total: number
  stage_label: string
  error_message: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
}

export interface VfxVerifyReport {
  ok: boolean
  timing_ok: boolean
  geometry_ok: boolean
  color_ok: boolean
  audio_ok: boolean
  frames_compared: number
  source_durations_inferred?: number
  issues: Record<string, any>
  output?: Record<string, any>
  visual_review_required?: boolean
  summary: string
  checked_at?: string
}

export interface VfxCapabilities {
  skill_installed: boolean
  skill_path: string
  vfx_tools_version: string
  vfx_tools_script: string
  python_executable: string
  ffmpeg: { available: boolean; path: string }
  ffprobe: { available: boolean; path: string }
  deps: { numpy: boolean; cv2: boolean; scipy: boolean }
  local_worker_ready: boolean
  astra_codex_ready: boolean
  astra_model: string
}

export interface VfxShotContract {
  schema_version: string
  job_id: string
  project_id: string
  chunk_id: string
  chunk_index: number
  scene_index: number
  input: string
  input_path: string
  source_sha256: string | null
  sdr709_compliant: boolean
  locks: string[]
  timeline: Record<string, any>
  subjects: Array<Record<string, any>>
  active_keyframe_path: string | null
  active_video_take_path: string | null
  deliverable: string
  brief: string
  vfx_tools: {
    version: string
    python: string
    script: string
    skill: string
  }
}

export type OutputInspectorTab = 'keyframe' | 'clip'

export type InspectorTarget =
  | { kind: 'none' }
  | { kind: 'source_video' }
  | { kind: 'source_chunk'; chunkId: string }
  | { kind: 'output_chunk'; chunkId: string; tab?: OutputInspectorTab }
  | { kind: 'merge'; mergeId: string }
  | { kind: 'asset'; assetId: string }
  | { kind: 'character_form'; formId: string }

export type EntityCategory = 'character' | 'ship' | 'base' | 'prop'
export type CharacterFormType =
  | 'primary'
  | 'alternate'
  | 'creature'
  | 'transformation'
  | 'variant'
  | 'accessory'

export function getNextAlternateLookName(
  forms: { name?: string | null; form_type?: string | null }[] = [],
): string {
  const taken = new Set<string>()
  let maxAltNum = 0
  let nonPrimaryCount = 0
  for (const f of forms) {
    const raw = (f.name || '').trim()
    const low = raw.toLowerCase()
    if (low) taken.add(low)
    const m = /^alternate\s*\((\d+)\)$/i.exec(raw)
    if (m) {
      maxAltNum = Math.max(maxAltNum, Number(m[1]) || 0)
    }
    if (f.form_type !== 'accessory' && f.form_type !== 'primary' && low !== 'primary') {
      nonPrimaryCount += 1
    }
  }
  let n = Math.max(1, maxAltNum + 1, nonPrimaryCount + 1)
  while (taken.has(`alternate (${n})`)) {
    n += 1
  }
  return `Alternate (${n})`
}
export type ViewAngle =
  | 'front'
  | 'three_quarter'
  | 'side'
  | 'back'
  | 'closeup'
  | 'top'
  | 'wide'
  | 'turnaround_sheet'
  | 'action'

export interface StyleProfile {
  id: string
  series_name: string
  name: string
  description: string
  prompt_prefix: string
  neg_prompt: string
  is_default: boolean
  preset_key?: string | null
  default_use_char_sheets?: boolean
  accent_color?: string
  created_at: string
  updated_at: string
}

export interface BuiltinStylePreset {
  preset_key: string
  name: string
  tagline: string
  description: string
  prompt_prefix: string
  neg_prompt: string
  default_use_char_sheets: boolean
  accent_color: string
}

export interface CharacterFormStyleSettings {
  style_profile_id: string
  target_description: string
  geometry_mode: GeometryMode
  lora_flux_name: string | null
  lora_video_name: string | null
  lora_trigger: string
  lora_strength: number
  has_override: boolean
}

export type StyleShiftScope = 'full_frame' | 'sam3_mask' | 'sam3_replace'
export type StyleShiftTransition = 'hard_cut' | 'flash_pop' | 'ripple_wipe'

export interface StyleShiftBeat {
  start_frame: number
  end_frame: number
  style_profile_id: string
  reuse_base?: boolean
}

export interface SourceCoverage {
  required_angles: string[]
  covered_angles: string[]
  missing_angles: string[]
  covered_count: number
  required_count: number
  pct: number
}

export interface CharacterMedia {
  id: string
  form_id: string
  bank: 'source' | 'target'
  view_angle: ViewAngle
  file_path: string
  is_primary: boolean
  is_sheet: boolean
  origin: string
  origin_model?: string | null
  source_chunk_id?: string | null
  style_profile_id?: string | null
  quality_score?: number | null
  splat_path?: string | null
  created_at: string
}

export type GeometryMode = 'silhouette_lock' | 'target_redesign'

export interface CharacterForm {
  id: string
  character_id: string
  name: string
  form_type: CharacterFormType
  source_description: string
  source_style_notes?: string
  target_description: string
  geometry_mode?: GeometryMode
  lora_flux_name: string | null
  lora_video_name: string | null
  lora_trigger: string
  lora_strength: number
  default_style_profile_id?: string | null
  legacy_asset_id?: string | null
  created_at: string
  updated_at: string
  source_media: CharacterMedia[]
  target_media: CharacterMedia[]
  target_media_by_style?: Record<string, CharacterMedia[]>
  style_settings_by_style?: Record<string, CharacterFormStyleSettings>
  all_target_media_count?: number
  target_counts_by_style?: Record<string, number>
  source_coverage?: SourceCoverage
  primary_source_media: CharacterMedia | null
  primary_target_media: CharacterMedia | null
  in_active_cast: boolean
  chunk_count: number
}

export interface TransformationBeatSpec {
  summary?: string
  opening_beat?: string
  midpoint_beat?: string
  lock_in_beat?: string
  anti_morph_negatives?: string
  mid_anchor_guidance?: string
}

export interface TransformationBeatsMap {
  alternate_to_primary?: TransformationBeatSpec
  primary_to_alternate?: TransformationBeatSpec
}

export interface Character {
  id: string
  series_name: string
  entity_category?: EntityCategory
  name: string
  faction: string
  notes: string
  transformation_beats?: TransformationBeatsMap
  external_pipeline_id?: string | null
  created_at: string
  updated_at: string
  forms: CharacterForm[]
  has_active_cast_form: boolean
}

export interface CharacterBibleResponse {
  series_name: string
  characters: Character[]
  style_profiles?: StyleProfile[]
  builtin_style_presets?: BuiltinStylePreset[]
  active_style_profile_id?: string
  default_style_profile_id?: string
  active_cast_form_ids: string[]
  unreviewed_sightings_count: number
  duplicate_groups_count?: number
}

export interface DuplicateCharacterGroup {
  recommended_name: string
  target_character_id: string
  source_character_ids: string[]
  member_count: number
  members: {
    id: string
    name: string
    forms: {
      id: string
      name: string
      form_type: CharacterFormType
      media_count: number
      chunk_count: number
    }[]
  }[]
  resulting_looks: {
    name: string
    kind: 'look' | 'accessory'
    duplicate_count: number
    will_combine: boolean
    total_media: number
    total_chunks: number
  }[]
}

export type AutopilotQualityProfile = 'fast' | 'balanced' | 'cinema_qa'

export interface CharacterSighting {
  id: string
  project_id: string
  chunk_id: string
  chunk_index: number
  crop_path: string
  full_frame_path?: string | null
  bbox?: [number, number, number, number] | null
  has_crop?: boolean
  frame_sighting_count?: number
  cluster_id?: string | null
  predicted_form_id?: string | null
  predicted_form_name?: string | null
  predicted_character_name?: string | null
  resolved_form_id?: string | null
  resolved_form_name?: string | null
  resolved_character_name?: string | null
  confidence: number
  label: string
  description: string
  triage_status: 'unreviewed' | 'confirmed' | 'rejected' | 'ignored'
  created_at: string
}

export interface SightingSibling {
  id: string
  chunk_id: string
  chunk_index: number
  label: string
  description: string
  predicted_form_id?: string | null
  predicted_character_name?: string | null
  predicted_form_name?: string | null
  resolved_form_id?: string | null
  resolved_character_name?: string | null
  resolved_form_name?: string | null
  confidence: number
  triage_status: 'unreviewed' | 'confirmed' | 'rejected' | 'ignored'
  bbox?: [number, number, number, number] | null
}

export interface MultiCharacterFrame {
  chunk_id: string
  chunk_index: number
  unreviewed_count: number
  total_frame_sightings: number
  sightings: CharacterSighting[]
}

export interface SightingCluster {
  cluster_id: string
  representative_label: string
  count: number
  sightings: CharacterSighting[]
}

export interface SightingsResponse {
  unknown_clusters: SightingCluster[]
  review_recommendations: CharacterSighting[]
  multi_character_frames: MultiCharacterFrame[]
  frame_siblings: Record<string, SightingSibling[]>
  counts: {
    unknowns: number
    unknown_clusters: number
    recommendations: number
    multi_char_frames: number
    unboxed_count: number
    total_unreviewed: number
    resolved: number
  }
}

export interface AstraReport {
  id: string
  project_id: string
  report_type: 'chunk_escalation' | 'scene_director' | 'output_qa' | 'character_architect'
  chunk_id: string | null
  scene_index: number | null
  video_take_id: string | null
  form_id: string | null
  model_used: string
  payload: Record<string, any>
  created_at: string
}

export interface DojoMatrixTemplate {
  id: string
  name: string
  stage: 'keyframe' | 'video'
  description: string
  variants: {
    label: string
    model_id: string
    params: Record<string, any>
  }[]
}

export interface DojoTrialOutput {
  chunk_id: string
  chunk_index: number
  output_path: string
  render_seconds: number
  local_metrics: Record<string, number>
}

export interface DojoTrial {
  id: string
  session_id: string
  iteration_index: number
  variant_label: string
  stage: 'keyframe' | 'video'
  model_id: string
  params: Record<string, any>
  prompt_append: string
  neg_prompt_append: string
  outputs: DojoTrialOutput[]
  has_sheet: boolean
  render_seconds: number
  local_metrics: Record<string, number>
  astra_scores: {
    photorealism?: number
    structure_fidelity?: number
    character_consistency?: number
    artifact_freedom?: number
    temporal_stability?: number
  }
  weighted_score: number
  decision: 'pending' | 'baseline' | 'champion' | 'reverted' | 'pruned_local' | 'matrix_winner' | 'matrix_candidate'
  hypothesis: string
  astra_critique: string
  created_at: string
}

export interface DojoSession {
  id: string
  project_id: string
  name: string
  stage: 'keyframe' | 'video' | 'both'
  mode: 'hill_climb' | 'matrix_sweep'
  chunk_ids: string[]
  config: Record<string, any>
  status: 'queued' | 'running' | 'completed' | 'canceled' | 'failed'
  job_id: string | null
  champion_trial_id: string | null
  champion_kf_trial_id: string | null
  astra_calls_used: number
  summary: Record<string, any>
  error_message: string | null
  created_at: string
  finished_at: string | null
  trials: DojoTrial[]
}

export type AnchorMode = 'auto' | 'start_only' | 'start_end' | 'start_mid_end'

export interface RouteRules {
  scene_types?: string[]
  motion_intensities?: string[]
  min_frames?: number
  require_mid_entrance?: boolean
  priority?: number
}

export interface CalibrationPreset {
  id: string
  project_id: string | null
  name: string
  stage: 'keyframe' | 'video'
  model_id: string
  params: Record<string, any>
  prompt_append: string
  neg_prompt_append: string
  anchor_mode: AnchorMode
  anchor_strength: number
  auto_route_enabled: boolean
  route_rules: RouteRules
  source_dojo_session_id: string | null
  notes: string
  created_at: string
}

export interface DojoLesson {
  id: string
  project_id: string | null
  stage: 'keyframe' | 'video'
  model_id: string
  scene_type: string
  motion_intensity: string
  anchor_mode: string
  outcome: 'worked' | 'avoid'
  summary: string
  params_snapshot: Record<string, any>
  score_delta: number
  best_score: number
  source_session_id: string | null
  created_at: string
}

export type VideoLightboxState =
  | null
  | {
      mode: 'single'
      title: string
      subtitle?: string
      src: string
    }
  | {
      mode: 'merge'
      merge: MergeOutput
      initialView: 'single' | 'side-by-side' | 'split-wipe'
    }

export type KeyframeLightboxState =
  | null
  | {
      chunkIndex: number
      lane: 'source' | 'styled'
    }

export interface FrontierCapabilityStatus {
  available: boolean
  provider: 'google' | 'openai' | 'fal' | 'replicate' | 'wavespeed' | null
  transport: 'api_key' | 'codex_subscription' | null
  model: string | null
  label: string
}

export interface FrontierUsageSummary {
  month: string
  total_calls: number
  api_calls: number
  subscription_calls: number
  month_est_usd: number
  monthly_soft_cap_usd: number
  remaining_est_usd: number
  cap_reached: boolean
  breakdown: {
    provider: string
    capability: string
    transport: string
    calls: number
    est_usd: number
  }[]
  recent: {
    id: string
    provider: string
    model_id: string
    capability: string
    transport: string
    project_id?: string | null
    job_id?: string | null
    units: number
    est_cost_usd: number
    status: string
    notes: string
    created_at: string
  }[]
}

export interface FrontierHealth {
  enabled: boolean
  strict_local_only: boolean
  summary_badge: string
  providers: {
    google: {
      mode: string
      configured_mode: string
      available: boolean
      api_key_configured: boolean
      api_key_source: string
      api_key_masked: string
      image_model: string
      director_model: string
      cli_installed: boolean
      adc_present: boolean
    }
    openai: {
      mode: string
      available: boolean
      codex_available: boolean
      codex_cli_installed: boolean
      codex_cli_version?: string | null
      codex_auth_present: boolean
      codex_error?: string | null
      api_key_configured: boolean
      api_key_source: string
      api_key_masked: string
      cli_model: string
      api_model: string
      image_model: string
      base_url: string
    }
    fal?: {
      available: boolean
      enabled: boolean
      api_key_configured: boolean
      api_key_source: string
      api_key_masked: string
      image_model: string
      video_model: string
    }
    replicate?: {
      available: boolean
      enabled: boolean
      api_key_configured: boolean
      api_key_source: string
      api_key_masked: string
      image_model: string
      video_model: string
    }
    wavespeed?: {
      available: boolean
      enabled: boolean
      api_key_configured: boolean
      api_key_source: string
      api_key_masked: string
      image_model: string
      video_model: string
    }
  }
  capabilities: {
    image_edit: FrontierCapabilityStatus
    vision_director: FrontierCapabilityStatus
    code_vfx: FrontierCapabilityStatus
  }
  guardrails: {
    allow_api_in_automation: boolean
    monthly_soft_cap_usd: number
    enforce_hard_stop_at_cap: boolean
  }
  usage: FrontierUsageSummary
}

export interface StudioSettingsResponse {
  frontier: {
    strict_local_only: boolean
    google: {
      mode: 'disabled' | 'auto' | 'api_key'
      effective_mode?: string
      image_model: string
      director_model: string
    }
    openai: {
      mode: 'disabled' | 'codex_cli' | 'api_key'
      cli_model: string
      api_model: string
      image_model: string
      base_url: string
    }
    cloud_open?: {
      fal: { enabled: boolean; image_model: string; video_model: string }
      replicate: { enabled: boolean; image_model: string; video_model: string }
      wavespeed: { enabled: boolean; image_model: string; video_model: string }
    }
    hardware?: {
      tier_override: 'auto' | 'tier_s' | 'tier_a' | 'tier_b' | 'tier_c'
      wave_batching: 'auto' | 'on' | 'off'
      remote_comfy_url: string
    }
    routing: {
      image_edit: 'auto' | 'google' | 'fal' | 'replicate' | 'wavespeed' | 'openai_api' | 'disabled'
      vision_director: 'auto_prefer_sub' | 'openai_codex' | 'google' | 'openai_api' | 'disabled'
      code_vfx: 'auto_prefer_sub' | 'openai_codex' | 'google' | 'disabled'
      image_slot?: 'local_comfy' | 'google' | 'fal' | 'replicate' | 'wavespeed' | 'openai_api' | 'remote_comfy'
      video_slot?: 'local_comfy' | 'local_cpu_flow' | 'fal' | 'wavespeed' | 'replicate' | 'remote_comfy'
    }
    guardrails: {
      allow_api_in_automation: boolean
      monthly_soft_cap_usd: number
      enforce_hard_stop_at_cap: boolean
    }
    secrets: {
      gemini_api_key: { configured: boolean; source: string; masked_hint: string }
      openai_api_key: { configured: boolean; source: string; masked_hint: string }
      fal_api_key?: { configured: boolean; source: string; masked_hint: string }
      replicate_api_key?: { configured: boolean; source: string; masked_hint: string }
      wavespeed_api_key?: { configured: boolean; source: string; masked_hint: string }
    }
  }
  frontier_health: FrontierHealth
  hardware_tier?: HardwareTierInfo
  local_engines: {
    comfy_url: string
    comfy_input_dir: string
    comfy_output_dir: string
    comfy_loras_dir: string
    vision_url: string
    vision_model: string
    vllm_container: string
    ai_toolkit_dir: string
    musubi_tuner_dir: string
    env_offline_locked: boolean
  }
}

export interface HardwareTierInfo {
  tier: 'tier_s' | 'tier_a' | 'tier_b' | 'tier_c'
  tier_override: string
  detected_gpu_name: string
  detected_vram_gb: number
  wave_batched_enabled: boolean
  label: string
  strategy: string
  keep_flux_ltx_warm: boolean
  keep_vision_warm_with_flux: boolean
  recommended_quantization: string
  summary: string
}

export interface SeriesMasterIntro {
  id: string
  series_name: string
  season_num: number
  name: string
  file_path: string
  signature_path?: string | null
  duration_sec: number
  frame_count: number
  source_project_id?: string | null
  source_chunk_indices: number[]
  is_default: boolean
  file_exists: boolean
  created_at: string
  updated_at: string
}

export interface SeriesPoolSummary {
  series_name: string
  linked_episode_count: number
  episodes: {
    project_id: string
    name: string
    episode_code: string
    episode_title: string
    season_num: number | null
    episode_num: number | null
    is_current: boolean
    chunk_count: number
    videos_done: number
    credits_chunks: number
    reused_intro_chunks: number
  }[]
  master_intros: SeriesMasterIntro[]
}

export interface DirectorInboxItem {
  id: string
  project_id: string
  series_name: string
  chunk_id: string | null
  form_id: string | null
  category: string
  severity: 'action_needed' | 'info_fyi'
  status: 'open' | 'resolved' | 'dismissed'
  headline: string
  what_needed: string
  what_happens_next: string
  thumbs: { label: string; url: string; kind: 'image' | 'video' }[]
  options: { id: string; label: string; recommended?: boolean }[]
  payload: Record<string, any>
  selected_option_id?: string | null
  resolution_note: string
  created_at: string
  resolved_at?: string | null
}

export interface DirectorInboxResponse {
  series_name: string
  items: DirectorInboxItem[]
  counts: {
    action_needed_count: number
    fyi_count: number
    open_total: number
    resolved_total: number
  }
}

export interface SelfImprovementStatus {
  series_name: string
  total_pairs: number
  keyframe_pairs: number
  character_pairs: number
  series_target_views_count?: number
  series_style_lora_ready: boolean
  series_style_lora_target: number
  taste_lessons_count?: number
  taste_lessons?: {
    id: string
    form_type: string
    view_angle: string
    character_name: string
    reason_tag: string
    positive_rule: string
    negative_rule: string
    weight: number
    updated_at: string
  }[]
  preference_pairs_count?: number
  dpo_ready?: boolean
  dpo_target?: number
  series_loras?: {
    id: string
    lora_type: string
    lora_name: string
    trigger_word: string
    image_count: number
    status: string
    config_path: string
  }[]
  splat_capabilities?: {
    comfy_reachable: boolean
    has_render_splat: boolean
    has_transform_splat: boolean
    has_tripo_splat: boolean
    has_hunyuan3d: boolean
    has_sdpose: boolean
    has_lora_loader: boolean
  }
  forms: {
    form_id: string
    character_name: string
    form_name: string
    target_view_count: number
    distinct_angles: number
    ready_for_distillation: boolean
    has_flux_lora: boolean
    has_video_lora: boolean
  }[]
  trainers: Record<string, any>
}

