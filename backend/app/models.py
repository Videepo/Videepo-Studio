from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator

from . import config

ControlModeLiteral = Literal["canny", "depth", "canny_depth", "vda_depth", "vda_canny_depth"]
ChunkProcessingPolicy = Literal["render", "passthrough_credits", "reuse_master_intro", "skip"]


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: str = ""
    width: int = 960
    height: int = 720
    effective_fps: float = 16.0
    detector: Literal["transnetv2", "adaptive", "content"] = config.DEFAULT_DETECTOR_NEW_PROJECT
    threshold: Optional[float] = None
    min_scene_frames: int = 17
    max_chunk_frames: int = config.DEFAULT_MAX_CHUNK_FRAMES
    color_match_method: Literal["mkl", "hm-mvgd-hm", "reinhard"] = config.DEFAULT_COLOR_MATCH_METHOD
    control_mode: ControlModeLiteral = config.DEFAULT_CONTROL_MODE
    whisper_model: Literal["tiny.en", "base.en", "small.en", "small", "medium.en", "medium"] = config.DEFAULT_WHISPER_MODEL
    auto_transcribe: bool = False
    default_image_model: Literal["flux2_dev", "qwen_edit_2511"] = config.DEFAULT_IMAGE_MODEL
    default_video_model: Literal["ltx23", "wan22_vace", "minimax_h3", "cloud_gemini_omni"] = config.DEFAULT_VIDEO_MODEL
    default_style_prompt: str = config.DEFAULT_STYLE_PROMPT
    default_style_neg: str = config.DEFAULT_STYLE_NEG
    default_video_prompt: str = config.DEFAULT_VIDEO_PROMPT
    default_video_neg: str = config.DEFAULT_VIDEO_NEG
    comfy_url: str = config.DEFAULT_COMFY_URL
    series_name: str = "Default Series"
    project_mode: Literal["restyle", "upscale_only"] = "restyle"
    external_pipeline_id: Optional[str] = None


class ProjectUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    effective_fps: Optional[float] = None
    detector: Optional[Literal["transnetv2", "adaptive", "content"]] = None
    threshold: Optional[float] = None
    min_scene_frames: Optional[int] = None
    max_chunk_frames: Optional[int] = None
    color_match_method: Optional[Literal["mkl", "hm-mvgd-hm", "reinhard"]] = None
    control_mode: Optional[ControlModeLiteral] = None
    whisper_model: Optional[Literal["tiny.en", "base.en", "small.en", "small", "medium.en", "medium"]] = None
    auto_transcribe: Optional[bool] = None
    default_image_model: Optional[Literal["flux2_dev", "qwen_edit_2511"]] = None
    default_video_model: Optional[Literal["ltx23", "wan22_vace", "minimax_h3", "cloud_gemini_omni"]] = None
    default_style_prompt: Optional[str] = None
    default_style_neg: Optional[str] = None
    default_video_prompt: Optional[str] = None
    default_video_neg: Optional[str] = None
    comfy_url: Optional[str] = None
    vision_url: Optional[str] = None
    vision_model: Optional[str] = None
    vision_auto_analyze: Optional[bool] = None
    vision_auto_apply_threshold: Optional[float] = None
    vision_analysis_quality: Optional[Literal["fast", "balanced", "high"]] = None
    series_name: Optional[str] = None
    season_num: Optional[int] = None
    episode_num: Optional[int] = None
    episode_code: Optional[str] = None
    episode_title: Optional[str] = None
    project_mode: Optional[Literal["restyle", "upscale_only"]] = None
    pipeline_config: Optional[Dict[str, Any]] = None


class ProjectImportRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    work_dir: str = config.DEFAULT_LEGACY_IMPORT_WORKDIR
    default_image_model: Literal["flux2_dev", "qwen_edit_2511"] = config.DEFAULT_IMAGE_MODEL
    default_video_model: Literal["ltx23", "wan22_vace", "minimax_h3", "cloud_gemini_omni"] = config.DEFAULT_VIDEO_MODEL


class AttachSourceRequest(BaseModel):
    file_path: str


class ProcessSourceRequest(BaseModel):
    width: Optional[int] = None
    height: Optional[int] = None
    effective_fps: Optional[float] = None
    detector: Optional[Literal["transnetv2", "adaptive", "content"]] = None
    threshold: Optional[float] = None
    min_scene_frames: Optional[int] = None
    max_chunk_frames: Optional[int] = None
    overwrite: bool = False


class ChunkUpdateRequest(BaseModel):
    continuity_mode: Optional[Literal["chain", "independent"]] = None
    image_model_override: Optional[str] = None
    video_model_override: Optional[str] = None
    style_prompt_override: Optional[str] = None
    style_neg_override: Optional[str] = None
    video_prompt_override: Optional[str] = None
    video_neg_override: Optional[str] = None
    params: dict[Literal["image", "video"], dict[str, Any]] | None = Field(
        default=None, description="Merge settings under params.image or params.video, not flat job overrides."
    )
    character_sheet_ids: Optional[List[str]] = None
    character_form_ids: Optional[List[str]] = None
    style_profile_id: Optional[str] = None
    character_form_style_overrides: Optional[Dict[str, Optional[str]]] = None
    direct_override_asset_id: Optional[str] = None
    flf2v_end_asset_id: Optional[str] = None
    flf2v_mid_asset_id: Optional[str] = None
    flf2v_mid_frame_idx: Optional[int] = Field(default=None, ge=1)
    extra_vace_ref_asset_id: Optional[str] = None
    look_ref_chunk_id: Optional[str] = None
    look_ref_frame_mode: Optional[Literal["first", "middle", "last", "custom"]] = None
    look_ref_frame_offset: Optional[int] = Field(default=None, ge=0)
    color_match_enabled: Optional[bool] = None
    color_match_method: Optional[Literal["mkl", "hm-mvgd-hm", "reinhard"]] = None
    control_mode: Optional[ControlModeLiteral] = None
    dialogue_text: Optional[str] = None
    processing_policy: Optional[ChunkProcessingPolicy] = None
    policy_reason: Optional[str] = None
    intro_unique: Optional[bool] = None


class ChunkBulkUpdateRequest(BaseModel):
    chunk_ids: List[str]
    patch: ChunkUpdateRequest


class PickKeyframeFrameRequest(BaseModel):
    frame_offset: int = Field(..., description="Zero-based; -1 selects the last decoded frame. Clamped at both ends.")


class CaptureStyleRefRequest(BaseModel):
    frame_mode: Literal["first", "middle", "last", "custom"] = "last"
    frame_offset: int = Field(default=0, ge=0)
    name: Optional[str] = None
    description: str = ""


class AssetUpdateRequest(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    is_sheet: Optional[bool] = None
    role: Optional[str] = None


class PromptPresetCreate(BaseModel):
    kind: Literal["keyframe", "video"]
    name: str = Field(..., min_length=1, max_length=120)
    prompt: str
    negative_prompt: str = ""


class TakePatchRequest(BaseModel):
    is_favorite: Optional[bool] = None
    is_active: Optional[bool] = None


class QueueKeyframesRequest(BaseModel):
    mode: Literal["single", "selected", "all_ungenerated"]
    chunk_ids: List[str] = Field(default_factory=list)
    model_id: Optional[Literal["flux2_dev", "qwen_edit_2511", "frontier_nano_banana", "frontier_openai_image", "cloud_fal", "cloud_replicate", "cloud_wavespeed"]] = None
    params_override: Optional[Dict[str, Any]] = None
    force: bool = False
    ignore_direct_override: bool = False
    local_fallback: bool = Field(default=False, description="Operator-approved, source-bound local FLUX.2 only")

    @model_validator(mode='after')
    def validate_local_fallback(self):
        if self.local_fallback and (self.model_id != 'flux2_dev' or self.mode != 'single' or len(self.chunk_ids) != 1):
            raise ValueError('Local fallback requires one chunk, single mode and explicit flux2_dev')
        return self


class QueueVideosRequest(BaseModel):
    mode: Literal["single", "selected", "all_unrendered", "all"]
    chunk_ids: List[str] = Field(default_factory=list)
    model_id: Optional[Literal["ltx23", "wan22_vace", "minimax_h3", "cloud_gemini_omni", "cloud_fal", "cloud_replicate", "cloud_wavespeed"]] = None
    params_override: Optional[Dict[str, Any]] = None
    force: bool = False


class QueueAutopilotRequest(BaseModel):
    mode: Literal["selected", "scene", "all_unrendered"] = "selected"
    chunk_ids: List[str] = Field(default_factory=list)
    scene_index: Optional[int] = None
    quality_profile: Literal["fast", "balanced", "cinema_qa"] = "cinema_qa"
    auto_retry_limit: int = Field(default=1, ge=0, le=2)
    qa_pass_threshold: float = Field(default=7.5, ge=5.0, le=9.5)


class QueueAnalysisRequest(BaseModel):
    mode: Literal["single", "selected", "all_unanalyzed", "all"]
    chunk_ids: List[str] = Field(default_factory=list)
    vision_model: Optional[str] = None
    quality: Optional[Literal["fast", "balanced", "high"]] = None
    preserve_astra_analyses: bool = True


class ChunkAnalysisUpdateRequest(BaseModel):
    scene_type: Optional[Literal["empty_environment", "space_or_fx", "character_shot", "vehicle_or_ship", "fade_or_dark"]] = None
    scene_description: Optional[str] = None
    lighting_and_setting: Optional[str] = None
    camera_motion: Optional[str] = None
    motion_description: Optional[str] = None
    motion_intensity: Optional[Literal["minimal", "moderate", "high"]] = None
    use_grounded_prompt: Optional[bool] = None
    use_grounded_video_prompt: Optional[bool] = None
    recommended_prompt: Optional[str] = None
    recommended_neg_prompt: Optional[str] = None
    recommended_video_prompt: Optional[str] = None
    recommended_video_neg_prompt: Optional[str] = None


class SheetRecommendationActionRequest(BaseModel):
    asset_id: str
    action: Literal["accept", "dismiss"]


class ChunkCoalescePreviewRequest(BaseModel):
    new_max_chunk_frames: int = Field(default=161, ge=81, le=241)
    exclude_scene_indices: List[int] = Field(default_factory=list)


class ChunkCoalesceApplyRequest(BaseModel):
    new_max_chunk_frames: int = Field(default=161, ge=81, le=241)
    exclude_scene_indices: List[int] = Field(default_factory=list)
    auto_reanalyze_modified: bool = True
    preserve_astra_analyses: bool = True


class ChunkMergeAdjacentRequest(BaseModel):
    chunk_ids: List[str] = Field(..., min_length=2, max_length=6)
    auto_reanalyze: bool = True
    preserve_astra_analyses: bool = True
    archive_rendered_takes: bool = False


class IntroMatcherScanRequest(BaseModel):
    chunk_ids: List[str] = Field(..., min_length=1)
    extra_project_ids: List[str] = Field(default_factory=list)
    include_series_pool: bool = True
    min_score: float = Field(default=0.68, ge=0.4, le=0.98)
    strong_threshold: float = Field(default=0.85, ge=0.5, le=0.99)


class SourceLinkUpsertItem(BaseModel):
    child_chunk_id: str
    parent_chunk_id: str
    offset_frames: int = Field(default=0, ge=0)
    speed_ratio: float = Field(default=1.0, ge=0.25, le=4.0)
    derive_mode: Literal["slice_video", "look_ref_rerender"] = "slice_video"
    audio_mode: Literal["keep_child", "use_parent"] = "keep_child"
    match_score: float = Field(default=0.0, ge=0.0, le=1.0)


class SourceLinkBatchRequest(BaseModel):
    links: List[SourceLinkUpsertItem] = Field(default_factory=list)


class SourceLinkPatchRequest(BaseModel):
    parent_chunk_id: Optional[str] = None
    offset_frames: Optional[int] = Field(default=None, ge=0)
    speed_ratio: Optional[float] = Field(default=None, ge=0.25, le=4.0)
    derive_mode: Optional[Literal["slice_video", "look_ref_rerender"]] = None
    audio_mode: Optional[Literal["keep_child", "use_parent"]] = None
    match_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class SourceLinkSyncAllRequest(BaseModel):
    only_stale_or_unsynced: bool = True


class MergeCreateRequest(BaseModel):
    name: Optional[str] = None
    scope: Literal["all_rendered", "selected", "custom"] = "all_rendered"
    chunk_ids: List[str] = Field(default_factory=list)
    crf: int = Field(default=18, ge=10, le=30)


class TimelineExportRequest(BaseModel):
    format: Literal["otio", "fcpxml", "edl"] = "fcpxml"
    scope: Literal["all_rendered", "selected", "merge"] = "all_rendered"
    merge_id: Optional[str] = None
    chunk_ids: List[str] = Field(default_factory=list)
    name: Optional[str] = None
    include_source_track: bool = True
    include_alt_takes: bool = False
    preserve_episode_timecode: bool = False


class TranscribeProjectRequest(BaseModel):
    model_size: Optional[Literal["tiny.en", "base.en", "small.en", "small", "medium.en", "medium"]] = None
    language: Optional[str] = None
    force: bool = False


# ---------------------------------------------------------------------------
# Character System (Stages A, B, C, D)
# ---------------------------------------------------------------------------


EntityCategory = Literal["character", "ship", "base", "prop"]
FormTypeLiteral = Literal[
    "primary",
    "alternate",
    "creature",
    "transformation",
    "variant",
    "accessory",
]
ViewAngleLiteral = Literal[
    "front",
    "three_quarter",
    "side",
    "back",
    "closeup",
    "top",
    "wide",
    "turnaround_sheet",
    "action",
]


class StyleProfileCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = ""
    prompt_prefix: str = ""
    neg_prompt: str = ""
    preset_key: Optional[str] = None
    default_use_char_sheets: bool = True
    accent_color: str = "#8b5cf6"
    activate: bool = True


class StyleProfilePresetSeedRequest(BaseModel):
    preset_keys: List[str] = Field(..., min_length=1, max_length=12)
    activate_last: bool = False


class StyleProfileUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    description: Optional[str] = None
    prompt_prefix: Optional[str] = None
    neg_prompt: Optional[str] = None
    default_use_char_sheets: Optional[bool] = None
    accent_color: Optional[str] = None


class CharacterCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=160)
    entity_category: EntityCategory = "character"
    faction: str = ""
    notes: str = ""
    series_name: Optional[str] = None
    initial_form_name: Optional[str] = "Primary"
    initial_form_type: FormTypeLiteral = "primary"
    source_description: str = ""
    source_style_notes: str = ""
    target_description: str = ""
    add_to_active_cast: bool = True


class CharacterUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=160)
    entity_category: Optional[EntityCategory] = None
    faction: Optional[str] = None
    notes: Optional[str] = None
    series_name: Optional[str] = None
    transformation_beats: Optional[Dict[str, Any]] = None


GeometryModeLiteral = Literal["silhouette_lock", "target_redesign"]


class CharacterFormCreate(BaseModel):
    name: Optional[str] = Field(default=None, max_length=160)
    form_type: FormTypeLiteral = "alternate"
    source_description: str = ""
    source_style_notes: str = ""
    target_description: str = ""
    geometry_mode: GeometryModeLiteral = "silhouette_lock"
    lora_flux_name: Optional[str] = None
    lora_video_name: Optional[str] = None
    lora_trigger: str = ""
    lora_strength: float = Field(default=0.85, ge=0.0, le=2.0)
    add_to_active_cast: bool = True


class CharacterFormUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=160)
    form_type: Optional[FormTypeLiteral] = None
    source_description: Optional[str] = None
    source_style_notes: Optional[str] = None
    target_description: Optional[str] = None
    geometry_mode: Optional[GeometryModeLiteral] = None
    default_style_profile_id: Optional[str] = None
    style_profile_id: Optional[str] = None
    lora_flux_name: Optional[str] = None
    lora_video_name: Optional[str] = None
    lora_trigger: Optional[str] = None
    lora_strength: Optional[float] = Field(default=None, ge=0.0, le=2.0)


class CharacterFormStyleUpdate(BaseModel):
    target_description: Optional[str] = None
    geometry_mode: Optional[GeometryModeLiteral] = None
    lora_flux_name: Optional[str] = None
    lora_video_name: Optional[str] = None
    lora_trigger: Optional[str] = None
    lora_strength: Optional[float] = Field(default=None, ge=0.0, le=2.0)


class CharacterMergeRequest(BaseModel):
    project_id: str
    target_character_id: str
    source_character_ids: List[str] = Field(default_factory=list)
    new_name: Optional[str] = None
    auto_combine_matching_looks: bool = True


class CharacterFormMergeRequest(BaseModel):
    project_id: str
    target_form_id: str
    source_form_ids: List[str] = Field(default_factory=list)
    new_name: Optional[str] = None
    new_form_type: Optional[FormTypeLiteral] = None


class CharacterFormMoveRequest(BaseModel):
    project_id: str
    target_character_id: str
    form_type: Optional[FormTypeLiteral] = None
    new_name: Optional[str] = None


class ProjectCastToggleRequest(BaseModel):
    form_id: str
    active: bool


class CharacterMediaPatchRequest(BaseModel):
    is_primary: Optional[bool] = None
    view_angle: Optional[ViewAngleLiteral] = None
    is_sheet: Optional[bool] = None
    bank: Optional[Literal["source", "target"]] = None
    style_profile_id: Optional[str] = None


class CaptureChunkMediaRequest(BaseModel):
    chunk_id: str
    bank: Literal["source", "target"] = "source"
    view_angle: ViewAngleLiteral = "three_quarter"
    source_type: Literal["source_keyframe", "styled_keyframe", "rendered_clip"] = "source_keyframe"
    frame_mode: Literal["first", "middle", "last", "custom"] = "first"
    frame_offset: int = Field(default=0, ge=0)
    set_primary: bool = False
    style_profile_id: Optional[str] = None
    crop_bbox: Optional[List[int]] = None


class SightingResolveRequest(BaseModel):
    sighting_ids: List[str] = Field(default_factory=list)
    action: Literal["confirm", "reject", "reassign", "create_character", "create_form", "merge_into_form", "ignore"]
    character_name: Optional[str] = None
    entity_category: EntityCategory = "character"
    faction: str = ""
    character_id: Optional[str] = None
    form_name: Optional[str] = None
    form_type: FormTypeLiteral = "primary"
    target_form_id: Optional[str] = None
    source_description: Optional[str] = None
    target_description: Optional[str] = None
    add_to_source_bank: bool = True
    source_bank_sighting_ids: Optional[List[str]] = None
    discard_sighting_ids: List[str] = Field(default_factory=list)
    back_propagate: bool = True


class SightingBBoxUpdateRequest(BaseModel):
    bbox: List[int] = Field(..., min_length=4, max_length=4)


class SightingManualCreateRequest(BaseModel):
    chunk_id: str
    bbox: List[int] = Field(..., min_length=4, max_length=4)
    label: str = Field(..., min_length=1, max_length=160)
    description: str = ""
    target_form_id: Optional[str] = None
    add_to_source_bank: bool = True
    back_propagate: bool = True


class SightingLocateBoxesRequest(BaseModel):
    sighting_ids: List[str] = Field(default_factory=list)
    only_missing: bool = True


class ScoutSourceShotsRequest(BaseModel):
    form_ids: List[str] = Field(default_factory=list)
    chunk_ids: List[str] = Field(default_factory=list)
    include_series_pool: bool = True
    frames_per_chunk: int = Field(default=3, ge=1, le=5)
    auto_fill_threshold: float = Field(default=0.85, ge=0.5, le=0.99)
    triage_min_threshold: float = Field(default=0.45, ge=0.1, le=0.9)
    max_chunks: int = Field(default=120, ge=1, le=1000)
    auto_stitch_source_sheets: bool = True


class StudioGenerateHeroRequest(BaseModel):
    source_media_id: Optional[str] = None
    source_chunk_id: Optional[str] = None
    style_ref_media_id: Optional[str] = None
    style_profile_id: Optional[str] = None
    view_angle: Literal["front", "three_quarter", "side", "back", "closeup", "top", "wide"] = "three_quarter"
    model_id: Literal["flux2_dev", "qwen_edit_2511", "frontier_nano_banana", "frontier_openai_image", "cloud_fal", "cloud_replicate", "cloud_wavespeed"] = "flux2_dev"
    prompt: Optional[str] = None
    negative_prompt: Optional[str] = None
    count: int = Field(default=2, ge=1, le=4)
    seed: int = 7823
    steps: int = Field(default=28, ge=10, le=50)
    guidance: float = Field(default=4.0, ge=1.0, le=10.0)
    width: int = Field(default=1024, ge=512, le=1536)
    height: int = Field(default=1024, ge=512, le=1536)


class StudioGenerateViewsRequest(BaseModel):
    hero_media_id: str
    source_media_id: Optional[str] = None
    style_profile_id: Optional[str] = None
    views: List[Literal["front", "three_quarter", "side", "back", "closeup", "top", "wide", "turnaround_sheet"]] = Field(
        default_factory=lambda: ["front", "three_quarter", "side", "back"]
    )
    model_id: Literal["flux2_dev", "qwen_edit_2511"] = "flux2_dev"
    prompt: Optional[str] = None
    negative_prompt: Optional[str] = None
    seed: int = 7823
    steps: int = Field(default=28, ge=10, le=50)
    guidance: float = Field(default=4.0, ge=1.0, le=10.0)
    width: int = Field(default=1024, ge=512, le=1536)
    height: int = Field(default=1024, ge=512, le=1536)


class StudioFuseRegionRequest(BaseModel):
    base_media_id: str
    donor_media_id: str
    donor_bbox: List[int] = Field(..., min_length=4, max_length=4)
    base_bbox: Optional[List[int]] = None
    lock_outside_base_bbox: bool = False
    region_label: str = Field(default="back of the head and helmet", min_length=2, max_length=120)
    style_profile_id: Optional[str] = None
    model_id: Literal["flux2_dev", "qwen_edit_2511", "frontier_nano_banana", "frontier_openai_image", "cloud_fal", "cloud_replicate", "cloud_wavespeed"] = "flux2_dev"
    custom_prompt: Optional[str] = None
    seed: int = 7823
    steps: int = Field(default=28, ge=10, le=50)
    guidance: float = Field(default=4.0, ge=1.0, le=10.0)
    width: int = Field(default=1024, ge=512, le=1536)
    height: int = Field(default=1024, ge=512, le=1536)


# ---------------------------------------------------------------------------
# GPT-6.3 Astra Strategic Escalation (Subscription-only via Codex CLI)
# ---------------------------------------------------------------------------


class AstraEscalateChunkRequest(BaseModel):
    chunk_id: str
    reasoning_effort: Literal["low", "medium", "high"] = "medium"
    apply_keyframe_offset: bool = False


class AstraDirectSceneRequest(BaseModel):
    scene_index: Optional[int] = None
    chunk_ids: List[str] = Field(default_factory=list)
    reasoning_effort: Literal["low", "medium", "high"] = "medium"
    apply_continuity_links: bool = True
    apply_keyframe_offsets: bool = False


class AstraDiagnoseOutputRequest(BaseModel):
    chunk_id: str
    video_take_id: Optional[str] = None
    reasoning_effort: Literal["low", "medium", "high"] = "medium"


class AstraApplyFixRequest(BaseModel):
    report_id: str
    apply_stage: Optional[Literal["keyframe", "clip", "both"]] = None
    auto_render: bool = False


class AstraApplyEscalationRequest(BaseModel):
    report_id: str
    apply_keyframe_offset: bool = True
    clear_manual_overrides: bool = True
    auto_render: bool = True


class AstraCharacterArchitectRequest(BaseModel):
    form_id: str
    mode: Literal["auto_describe", "critique_and_caption"] = "auto_describe"
    sample_chunk_id: Optional[str] = None
    reasoning_effort: Literal["low", "medium", "high"] = "medium"
    apply_descriptions: bool = True


# ---------------------------------------------------------------------------
# Videepo Calibration Dojo (Sandboxed Evaluation, Hill-Climb & Matrix Sweeps)
# ---------------------------------------------------------------------------


class DojoMatrixVariant(BaseModel):
    label: str = Field(..., min_length=1, max_length=80)
    model_id: str
    params: Dict[str, Any] = Field(default_factory=dict)
    prompt_append: str = ""
    neg_prompt_append: str = ""


class DojoSessionCreateRequest(BaseModel):
    name: Optional[str] = None
    stage: Literal["keyframe", "video", "both"] = "video"
    mode: Literal["hill_climb", "matrix_sweep"] = "hill_climb"
    chunk_ids: List[str] = Field(..., min_length=1, max_length=3)
    image_model_id: Optional[Literal["flux2_dev", "qwen_edit_2511"]] = None
    video_model_id: Optional[Literal["ltx23", "wan22_vace", "minimax_h3"]] = None
    max_iterations: int = Field(default=3, ge=2, le=6)
    target_score: float = Field(default=8.5, ge=5.0, le=10.0)
    lock_seed: bool = True
    reuse_existing_baseline: bool = False
    seed_source: Literal["defaults", "best_champion", "preset", "trial"] = "defaults"
    seed_preset_id: Optional[str] = None
    seed_trial_id: Optional[str] = None
    director_feedback: str = Field(default="", max_length=1200)
    anchor_mode: Literal["start_only", "start_end", "start_mid_end"] = "start_only"
    anchor_strength: float = Field(default=0.75, ge=0.35, le=1.0)
    allow_param_tuning: bool = True
    allow_prompt_tuning: bool = True
    allow_model_switching: bool = False
    reasoning_effort: Literal["low", "medium", "high"] = "medium"
    auto_prune_broken: bool = True
    auto_prune_threshold: float = Field(default=3.5, ge=0.0, le=8.0)
    astra_source_preflight: bool = False
    force_source_preflight: bool = False
    matrix_template_id: Optional[str] = None
    custom_variants: List[DojoMatrixVariant] = Field(default_factory=list)


class DojoGraduateRequest(BaseModel):
    trial_id: Optional[str] = None
    promote_to_chunks: bool = False
    apply_to_project_defaults: bool = False
    save_as_preset: bool = False
    preset_name: Optional[str] = None
    preset_notes: str = ""
    global_preset: bool = False
    auto_route_enabled: bool = False
    route_rules: Optional[Dict[str, Any]] = None


class CalibrationPresetCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    stage: Literal["keyframe", "video"]
    model_id: str
    params: Dict[str, Any] = Field(default_factory=dict)
    prompt_append: str = ""
    neg_prompt_append: str = ""
    anchor_mode: Literal["start_only", "start_end", "start_mid_end"] = "start_only"
    anchor_strength: float = Field(default=0.75, ge=0.35, le=1.0)
    auto_route_enabled: bool = False
    route_rules: Dict[str, Any] = Field(default_factory=dict)
    notes: str = ""
    global_preset: bool = False


class CalibrationPresetUpdateRequest(BaseModel):
    name: Optional[str] = None
    notes: Optional[str] = None
    anchor_mode: Optional[Literal["start_only", "start_end", "start_mid_end"]] = None
    anchor_strength: Optional[float] = Field(default=None, ge=0.35, le=1.0)
    auto_route_enabled: Optional[bool] = None
    route_rules: Optional[Dict[str, Any]] = None


class DojoLessonCreateRequest(BaseModel):
    stage: Literal["keyframe", "video"] = "video"
    model_id: str
    scene_type: str = "any"
    motion_intensity: str = "any"
    anchor_mode: str = "start_only"
    outcome: Literal["worked", "avoid"] = "worked"
    summary: str = Field(..., min_length=4, max_length=500)
    global_lesson: bool = True


class ApplyCalibrationPresetRequest(BaseModel):
    scope: Literal["selected", "project_defaults"] = "selected"
    chunk_ids: List[str] = Field(default_factory=list)
    apply_model: bool = True
    apply_prompt_append: bool = True


# ---------------------------------------------------------------------------
# Stage D: One-Click Character LoRA Training Runner (ai-toolkit / musubi-tuner)
# ---------------------------------------------------------------------------


class TrainLoraRequest(BaseModel):
    target_model: Literal["flux2_dev", "qwen_edit_2511", "ltx23", "wan22_vace"] = "flux2_dev"
    steps: int = Field(default=1000, ge=100, le=5000)
    rank: int = Field(default=16, ge=4, le=128)
    learning_rate: float = Field(default=1e-4, ge=1e-6, le=1e-2)
    resolution: int = Field(default=1024, ge=512, le=1536)
    trigger_word: Optional[str] = None
    auto_bind: bool = True


# ---------------------------------------------------------------------------
# Cinematic Restyle / Local VFX Compositor & Verification Harness
# ---------------------------------------------------------------------------


class VfxContractRequest(BaseModel):
    custom_brief: Optional[str] = None
    include_timeline: bool = True


class VfxVerifyRequest(BaseModel):
    take_id: Optional[str] = None


class QueueVfxRestyleRequest(BaseModel):
    chunk_ids: List[str] = Field(..., min_length=1)
    custom_brief: Optional[str] = None
    timeout_sec: int = Field(default=1200, ge=60, le=3600)


class QueueLocalVfxRequest(BaseModel):
    chunk_ids: List[str] = Field(..., min_length=1)
    model_id: Literal["flux2_dev", "qwen_edit_2511"] = "flux2_dev"
    max_keys: int = Field(default=6, ge=2, le=20)
    steps: int = Field(default=28, ge=8, le=50)
    reuse_active_keyframe: bool = True
    quality_preset: Literal["standard", "cinema"] = "standard"
    custom_brief: Optional[str] = None


# ---------------------------------------------------------------------------
# Unified Frontier Settings, Provider Connection Tests & Style Distillation
# ---------------------------------------------------------------------------


class FrontierSettingsPatchRequest(BaseModel):
    strict_local_only: Optional[bool] = None
    google: Optional[Dict[str, Any]] = None
    openai: Optional[Dict[str, Any]] = None
    cloud_open: Optional[Dict[str, Any]] = None
    hardware: Optional[Dict[str, Any]] = None
    routing: Optional[Dict[str, Any]] = None
    guardrails: Optional[Dict[str, Any]] = None
    secrets: Optional[Dict[str, Optional[str]]] = None


class FrontierTestConnectionRequest(BaseModel):
    provider: Literal["google", "openai", "fal", "replicate", "wavespeed"]
    temp_api_key: Optional[str] = None


class FrontierDistillStyleRequest(BaseModel):
    form_ids: List[str] = Field(default_factory=list)
    profile_name: str = Field(default="Distilled Frontier Studio DNA", min_length=2, max_length=80)
    activate: bool = False


# ---------------------------------------------------------------------------
# Videepo 2.0: Autonomous Series Intake, Master Intro, Director Inbox & Cast
# ---------------------------------------------------------------------------


class EpisodeIntakeRequest(BaseModel):
    detect_credits: bool = True
    apply_master_intro: bool = True
    sync_series_cast: bool = True
    use_vision_ocr: bool = False


class PublishMasterIntroRequest(BaseModel):
    chunk_ids: List[str] = Field(..., min_length=1)
    season_num: Optional[int] = None
    name: Optional[str] = None
    allow_source_fallback: bool = False


class ApplyMasterIntroRequest(BaseModel):
    master_intro_id: Optional[str] = None
    min_score: float = Field(default=0.70, ge=0.45, le=0.98)
    materialize_takes: bool = True


class DirectorInboxResolveRequest(BaseModel):
    option_id: str = Field(..., min_length=1, max_length=80)
    custom_name: Optional[str] = None
    target_form_id: Optional[str] = None
    note: str = ""


class ShotEscalationCheckRequest(BaseModel):
    chunk_id: str
    allow_frontier_rescue: bool = True
    qa_threshold: float = Field(default=7.2, ge=4.0, le=9.8)


class RecursiveCastConvergeRequest(BaseModel):
    include_series_pool: bool = True
    max_passes: int = Field(default=3, ge=1, le=5)
    min_cluster_size: int = Field(default=2, ge=1, le=10)
    auto_generate_sheets: bool = True
    use_web_search: bool = True


class MicroDojoValidateRequest(BaseModel):
    chunk_ids: List[str] = Field(default_factory=list)
    candidate_params: Dict[str, Any] = Field(default_factory=dict)
    candidate_lora_name: Optional[str] = None
    stage: Literal["keyframe", "video"] = "keyframe"
    model_id: str = "flux2_dev"


class AutoBuildSheetsRequest(BaseModel):
    form_ids: List[str] = Field(default_factory=list)
    characters_only: bool = True
    run_source_scout: bool = True
    allow_frontier: bool = True
    local_view_model: Literal["flux2_dev", "qwen_edit_2511"] = "flux2_dev"
    local_candidates_per_angle: int = Field(default=2, ge=1, le=3)
    pass_threshold: float = Field(default=7.8, ge=5.0, le=9.5)
    evaluate_existing_views: bool = False
    force_regenerate_hero: bool = False
    replace_existing_views: bool = False
    custom_hero_directive: str = ""


