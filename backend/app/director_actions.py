"""The same bounded action vocabulary for structured providers, local chat and Apply."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .models import (
    ChunkUpdateRequest,
    ControlModeLiteral,
    QueueKeyframesRequest,
    QueueVideosRequest,
)


class _Fields(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False, str_strip_whitespace=True)


class _Image(_Fields):
    seed: int | None = None
    steps: int | None = Field(None, ge=1, le=150)
    cfg: float | None = None
    guidance: float | None = None
    denoise: float | None = Field(None, ge=0, le=1)
    ignore_source: bool | None = None


class _Video(_Fields):
    seed: int | None = None
    steps: int | None = Field(None, ge=1, le=150)
    cfg: float | None = None
    control_mode: ControlModeLiteral | None = None
    canny_low: float | None = Field(None, ge=0, le=1)
    canny_high: float | None = Field(None, ge=0, le=1)
    deflicker_strength: float | None = None
    static_bg_lock: bool | None = None
    ignore_source: bool | None = None
    reverse_pass: bool | None = None
    h3_mode: Literal['ffp', 'motion_transfer', 'style_transfer', 'fun_control'] | None = None
    turbo_lora: str | None = None
    quality_lora: str | None = None
    quality_lora_strength: float | None = Field(None, ge=0.0, le=1.0)
    shift_video: float | None = Field(None, ge=4.0, le=20.0)
    megapixels: float | None = Field(None, ge=0.35, le=1.50)
    stage1_mode: Literal['dev', 'distilled'] | None = None
    omni_mode: str | None = None
    use_char_sheets: bool | None = None
    anchor_strength: float | None = None
    vace_strength: float | None = None
    bidirectional_bridge: bool | None = None
    bridge_ratio: float | None = Field(None, ge=0.18, le=0.70)
    inject_transformation_beats: bool | None = None
    flf2v_motion_guide: bool | None = None
    flf2v_use_mid_anchor: bool | None = None
    extra_ref_asset_ids: list[str] | None = None
    auto_tile: bool | None = None
    tile_max_frames: int | None = Field(None, ge=56, le=241)
    tile_overlap_frames: int | None = Field(None, ge=5, le=73)


class _Params(_Fields):
    image: _Image | None = None
    video: _Video | None = None


class _Patch(_Fields):
    params: _Params | None = None
    video_model_override: str | None = None
    style_prompt_override: str | None = None
    style_neg_override: str | None = None
    video_prompt_override: str | None = None
    video_neg_override: str | None = None
    continuity_mode: Literal['chain', 'independent'] | None = None
    intro_unique: bool | None = None


class Lesson(_Fields):
    title: str = Field(min_length=3, max_length=160)
    lesson_text: str = Field(min_length=5, max_length=1200)
    category: Literal['character', 'vfx_layer', 'lighting', 'motion', 'prompting', 'model_routing'] = 'vfx_layer'
    tags: list[str] = Field(default_factory=list)


class _FormPatch(_Fields):
    target_description: str | None = Field(None, min_length=8, max_length=1200)
    source_description: str | None = Field(None, min_length=8, max_length=1200)
    geometry_mode: Literal['silhouette_lock', 'target_redesign'] | None = None
    pin_source_chunk_id: str | None = None
    pin_source_frame_offset: int | None = None
    pin_source_view_angle: Literal['front', 'three_quarter', 'side', 'back', 'closeup'] | None = None


class _TransformationPatch(_Fields):
    direction: Literal['alternate_to_primary', 'primary_to_alternate'] = 'alternate_to_primary'
    summary: str | None = Field(None, min_length=5, max_length=300)
    opening_beat: str | None = Field(None, min_length=8, max_length=420)
    midpoint_beat: str | None = Field(None, min_length=8, max_length=420)
    lock_in_beat: str | None = Field(None, min_length=8, max_length=420)
    anti_morph_negatives: str | None = Field(None, min_length=3, max_length=350)
    mid_anchor_guidance: str | None = Field(None, min_length=5, max_length=420)


class _DojoVariant(_Fields):
    label: str = Field(min_length=2, max_length=80)
    model_id: str = 'minimax_h3'
    h3_mode: Literal['ffp', 'motion_transfer', 'style_transfer', 'fun_control'] | None = None
    turbo_lora: str | None = None
    quality_lora: str | None = None
    quality_lora_strength: float | None = Field(None, ge=0.0, le=1.0)
    steps: int | None = Field(None, ge=4, le=30)
    shift_video: float | None = Field(None, ge=4.0, le=20.0)


class _CampaignStage(_Fields):
    key: str = Field(min_length=2, max_length=40)
    type: Literal['dojo_ab', 'editorial_fixes', 'wave_a_unrendered', 'wave_b_upgrades']
    title: str = Field(min_length=3, max_length=120)
    chunk_ids: list[str] | None = None


class _StyleShiftBeat(_Fields):
    start_frame: int = Field(..., ge=0)
    end_frame: int = Field(..., gt=0)
    style_profile_id: str | None = None
    reuse_base: bool | None = None


class _Card(_Fields):
    id: str = Field(pattern=r'^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$')
    type: Literal['update_chunk_params', 'queue_keyframe', 'queue_video', 'queue_analyze',
                  'open_split_preview', 'split_chunk', 'merge_adjacent_chunks', 'shift_chunk_boundary',
                  'mark_intro_unique', 'run_autopilot_scene', 'extract_g1_layer', 'style_shift_layer',
                  'jump_to_chunk', 'pick_keyframe', 'activate_keyframe', 'flag_split_review',
                  'save_series_lesson', 'update_character_form', 'rebuild_character_sheet',
                  'update_character_transformation', 'assign_chunk_characters', 'detect_chunk_cuts',
                  'queue_batch_keyframes', 'queue_batch_videos', 'launch_dojo_ab', 'graduate_dojo_winner',
                  'plan_director_campaign']
    label: str = ''
    summary: str = ''
    chunk_id: str | None = None
    chunk_index: int | None = Field(None, ge=0, le=2147483647)
    chunk_ids: list[str] | None = None
    merge_chunk_ids: list[str] | None = None
    target_chunk_id: str | None = None
    shift_frames: int | None = Field(None, ge=1)
    archive_rendered_takes: bool | None = None
    character_id: str | None = None
    transformation_patch: _TransformationPatch | None = None
    form_id: str | None = None
    form_ids: list[str] | None = None
    replace_forms: bool | None = None
    form_patch: _FormPatch | None = None
    design_directive: str | None = Field(None, min_length=5, max_length=800)
    rebuild_mode: Literal['full_redesign', 'missing_views_only'] | None = None
    allow_frontier: bool | None = None
    model_id: str | None = None
    local_fallback: bool = False
    ignore_direct_override: bool = False
    batch_mode: Literal['all_ungenerated', 'all_unrendered', 'selected'] | None = None
    auto_route_quality_lora: bool | None = None
    turbo_lora: str | None = None
    dojo_stage: Literal['video', 'keyframe'] | None = None
    dojo_template_id: str | None = None
    dojo_variants: list[_DojoVariant] | None = None
    dojo_session_id: str | None = None
    min_frontier_score: float | None = Field(None, ge=1.0, le=10.0)
    min_margin: float | None = Field(None, ge=0.0, le=5.0)
    apply_to_project_defaults: bool | None = None
    save_as_preset: bool | None = None
    campaign_title: str | None = Field(None, min_length=3, max_length=140)
    campaign_stages: list[_CampaignStage] | None = None
    max_duration_minutes: int | None = Field(None, ge=15, le=720)
    qa_mode: Literal['hybrid', 'local_only', 'frontier_only'] | None = None
    frontier_call_cap: int | None = Field(None, ge=0, le=200)
    allow_autonomous_structural_edits: bool | None = None
    frame_offset: int | None = None
    keyframe_take_id: str | None = None
    lesson: Lesson | None = None
    split_frame: int | None = Field(None, ge=1)
    extract_mode: Literal['subject_matte', 'luma_vfx', 'chroma_key', 'sam3_prompt'] | None = None
    key_color: str | None = None
    mask_prompt: str | None = None
    shift_scope: Literal['full_frame', 'sam3_mask', 'sam3_replace'] | None = None
    source_mask_prompt: str | None = None
    target_mask_prompt: str | None = None
    replacement_prompt: str | None = None
    replacement_character_form_id: str | None = None
    auto_clean_plate: bool | None = None
    clean_plate_dilate_px: int | None = Field(None, ge=4, le=48)
    blocking_mode: Literal['auto', 'blender_3d', 'motion_guide_2d'] | None = None
    occluder_mask_prompt: str | None = None
    prop_shape: Literal['auto', 'wheel', 'box', 'cylinder'] | None = None
    shift_track: Literal['G2', 'G3', 'G4'] | None = None
    shift_output_target: Literal['layer', 'video_take'] | None = None
    shift_transition: Literal['hard_cut', 'flash_pop', 'ripple_wipe'] | None = None
    shift_transition_frames: int | None = Field(None, ge=1, le=16)
    shift_feather_px: int | None = Field(None, ge=0, le=20)
    shift_dilate_px: int | None = Field(None, ge=-10, le=12)
    shift_beats: list[_StyleShiftBeat] | None = None
    depends_on: list[str] = Field(default_factory=list)
    patch: _Patch | None = None


class _Response(_Fields):
    reply: str
    actions: list[_Card]


def _strict_schema(node: dict) -> dict:
    """OpenAI strict mode requires every property; optional values are nullable."""
    node.pop('default', None)
    node.pop('title', None)
    if 'properties' in node:
        node['required'] = list(node['properties'])
    for key in ('properties', '$defs'):
        for child in node.get(key, {}).values():
            _strict_schema(child)
    for child in node.get('anyOf', []):
        _strict_schema(child)
    return node


DIRECTOR_CHAT_SCHEMA = _strict_schema(_Response.model_json_schema())
_LEGACY_VIDEO = ('canny_low', 'canny_high', 'deflicker_strength', 'static_bg_lock',
                 'ignore_source', 'reverse_pass', 'h3_mode', 'stage1_mode', 'omni_mode')


def _upgrade_patch(raw: dict) -> dict:
    """Read old saved flat knobs, but never accept a flat params object or conflicting values."""
    patch = {k: v for k, v in raw.items() if v is not None}
    legacy = {k: patch.pop(k) for k in _LEGACY_VIDEO if k in patch}
    if legacy:
        params = patch.get('params', {})
        if not isinstance(params, dict) or not isinstance(params.get('video', {}), dict):
            raise ValueError('Invalid video params')
        if legacy.keys() & params.get('video', {}).keys():
            raise ValueError('Conflicting video params')
        patch['params'] = {**params, 'video': {**legacy, **params.get('video', {})}}
    return patch


def normalize_card(conn, project_id: str, default_id: str | None, raw: dict) -> dict:
    data = {**raw}
    if isinstance(data.get('patch'), dict):
        data['patch'] = _upgrade_patch(data['patch'])
        if 'keyframe_frame_offset' in data['patch']:
            if data.get('frame_offset') is not None:
                raise ValueError('Conflicting frame offsets')
            data['frame_offset'] = data['patch'].pop('keyframe_frame_offset')
    card = _Card.model_validate(data)
    action = card.model_dump(exclude_none=True)
    action['label'] = (card.label or card.type.replace('_', ' ').title())[:80]
    action['summary'] = card.summary[:240]

    # Character-level transformation choreography action operates on a series character_id
    if card.type == 'update_character_transformation':
        if not card.character_id:
            raise ValueError('Missing character_id')
        proj_row = conn.execute('SELECT series_name FROM projects WHERE id=?', (project_id,)).fetchone()
        series_name = (proj_row['series_name'] if proj_row else None) or 'Default Series'
        crow = conn.execute(
            'SELECT id, name FROM characters WHERE id = ? AND series_name = ?',
            (card.character_id, series_name),
        ).fetchone()
        if not crow:
            raise ValueError('Unknown character for project series')
        if (
            (card.patch and card.patch.model_dump(exclude_none=True))
            or card.form_id is not None
            or card.form_patch is not None
            or card.design_directive is not None
            or card.rebuild_mode is not None
            or card.allow_frontier is not None
            or card.frame_offset is not None
            or card.lesson is not None
            or card.local_fallback
            or card.merge_chunk_ids is not None
            or card.target_chunk_id is not None
            or card.shift_frames is not None
            or card.archive_rendered_takes is not None
        ):
            raise ValueError('Unexpected fields on update_character_transformation')
        if not card.transformation_patch:
            raise ValueError('Missing transformation_patch')
        tp_dump = card.transformation_patch.model_dump(exclude_none=True)
        content_keys = [k for k in tp_dump if k != 'direction']
        if not content_keys:
            raise ValueError('Empty transformation_patch')
        action.pop('chunk_id', None)
        action.pop('chunk_index', None)
        action['patch'] = {}
        return action

    if card.character_id is not None or card.transformation_patch is not None:
        raise ValueError('Character transformation fields belong only on update_character_transformation')

    # Character Bible target style actions operate on a series form_id rather than a chunk
    is_char_form_action = card.type in ('update_character_form', 'rebuild_character_sheet')
    if is_char_form_action:
        if not card.form_id:
            raise ValueError('Missing character form_id')
        proj_row = conn.execute('SELECT series_name FROM projects WHERE id=?', (project_id,)).fetchone()
        series_name = (proj_row['series_name'] if proj_row else None) or 'Default Series'
        frow = conn.execute(
            """
            SELECT cf.id, c.name AS character_name, cf.name AS form_name
            FROM character_forms cf JOIN characters c ON c.id = cf.character_id
            WHERE cf.id = ? AND c.series_name = ?
            """,
            (card.form_id, series_name),
        ).fetchone()
        if not frow:
            raise ValueError('Unknown character form for project series')
        if (
            (card.patch and card.patch.model_dump(exclude_none=True))
            or card.frame_offset is not None
            or card.lesson is not None
            or card.local_fallback
            or card.merge_chunk_ids is not None
            or card.target_chunk_id is not None
            or card.shift_frames is not None
            or card.archive_rendered_takes is not None
        ):
            raise ValueError('Unexpected chunk fields on character form action')
        if card.type == 'update_character_form':
            if not card.form_patch or not any(
                v is not None for v in card.form_patch.model_dump(exclude_none=True).values()
            ):
                raise ValueError('Empty character form patch')
            if card.form_patch.pin_source_chunk_id:
                prow = conn.execute(
                    'SELECT id FROM chunks WHERE project_id=? AND id=?',
                    (project_id, card.form_patch.pin_source_chunk_id),
                ).fetchone()
                if not prow:
                    raise ValueError('Unknown pin_source_chunk_id for project')
            elif card.form_patch.pin_source_frame_offset is not None or card.form_patch.pin_source_view_angle is not None:
                raise ValueError('pin_source_frame_offset requires pin_source_chunk_id')
            if card.design_directive is not None or card.rebuild_mode is not None or card.allow_frontier is not None:
                raise ValueError('Unexpected rebuild fields on update_character_form')
        else:
            if card.form_patch is not None:
                raise ValueError('Unexpected form_patch on rebuild_character_sheet')
            action['rebuild_mode'] = card.rebuild_mode or 'full_redesign'
        action.pop('chunk_id', None)
        action.pop('chunk_index', None)
        action['patch'] = {}
        return action

    if card.form_id is not None or card.form_patch is not None or card.design_directive is not None or card.rebuild_mode is not None or card.allow_frontier is not None:
        raise ValueError('Character form fields belong only on character form actions')

    # Project-level batch, Dojo & Overnight Campaign actions
    if card.type in ('queue_batch_keyframes', 'queue_batch_videos', 'launch_dojo_ab', 'graduate_dojo_winner', 'plan_director_campaign'):
        if card.type == 'plan_director_campaign':
            stages_in = card.campaign_stages or []
            if not stages_in:
                stages_dump = [
                    {'key': 'wave_a', 'type': 'wave_a_unrendered', 'title': 'Complete Missing Keyframes & Unrendered Clips'},
                    {'key': 'wave_b', 'type': 'wave_b_upgrades', 'title': 'QA Audit & Upgrade Drift / Legacy Clips'},
                ]
            else:
                stages_dump = [s.model_dump(exclude_none=True) for s in stages_in[:6]]
            action['campaign_title'] = (card.campaign_title or card.label or 'Overnight Autonomous Campaign')[:140]
            action['campaign_stages'] = stages_dump
            action['max_duration_minutes'] = int(card.max_duration_minutes or 300)
            action['qa_mode'] = card.qa_mode or 'hybrid'
            action['frontier_call_cap'] = 25 if card.frontier_call_cap is None else int(card.frontier_call_cap)
            action['allow_autonomous_structural_edits'] = True if card.allow_autonomous_structural_edits is None else bool(card.allow_autonomous_structural_edits)
            action.pop('chunk_id', None)
            action.pop('chunk_index', None)
            action['patch'] = {}
            return action
        if card.type == 'queue_batch_keyframes':
            bmode = card.batch_mode or ('selected' if card.chunk_ids else 'all_ungenerated')
            if bmode not in ('all_ungenerated', 'selected'):
                raise ValueError('queue_batch_keyframes requires batch_mode all_ungenerated or selected')
            cids_clean: list[str] = []
            if bmode == 'selected':
                raw_cids = list(dict.fromkeys(card.chunk_ids or []))
                if not raw_cids:
                    raise ValueError('queue_batch_keyframes selected mode requires chunk_ids')
                ph = ','.join('?' for _ in raw_cids)
                found = conn.execute(
                    f'SELECT id FROM chunks WHERE project_id=? AND id IN ({ph}) ORDER BY chunk_index ASC',
                    (project_id, *raw_cids),
                ).fetchall()
                if len(found) != len(raw_cids):
                    raise ValueError('Unknown chunk in queue_batch_keyframes chunk_ids')
                cids_clean = [r['id'] for r in found]
            action['batch_mode'] = bmode
            if cids_clean:
                action['chunk_ids'] = cids_clean
            action['model_id'] = card.model_id or 'frontier_nano_banana'
            action['ignore_direct_override'] = bool(card.ignore_direct_override)
            action.pop('chunk_id', None)
            action.pop('chunk_index', None)
            action['patch'] = {}
            return action

        if card.type == 'queue_batch_videos':
            bmode = card.batch_mode or ('selected' if card.chunk_ids else 'all_unrendered')
            if bmode not in ('all_unrendered', 'selected'):
                raise ValueError('queue_batch_videos requires batch_mode all_unrendered or selected')
            cids_clean = []
            if bmode == 'selected':
                raw_cids = list(dict.fromkeys(card.chunk_ids or []))
                if not raw_cids:
                    raise ValueError('queue_batch_videos selected mode requires chunk_ids')
                ph = ','.join('?' for _ in raw_cids)
                found = conn.execute(
                    f'SELECT id FROM chunks WHERE project_id=? AND id IN ({ph}) ORDER BY chunk_index ASC',
                    (project_id, *raw_cids),
                ).fetchall()
                if len(found) != len(raw_cids):
                    raise ValueError('Unknown chunk in queue_batch_videos chunk_ids')
                cids_clean = [r['id'] for r in found]
            eff_model = card.model_id or 'minimax_h3'
            QueueVideosRequest(mode='all_unrendered', model_id=eff_model)
            action['batch_mode'] = bmode
            if cids_clean:
                action['chunk_ids'] = cids_clean
            action['model_id'] = eff_model
            action['auto_route_quality_lora'] = True if card.auto_route_quality_lora is None else bool(card.auto_route_quality_lora)
            if card.turbo_lora:
                action['turbo_lora'] = card.turbo_lora
            action.pop('chunk_id', None)
            action.pop('chunk_index', None)
            action['patch'] = {}
            return action

        if card.type == 'launch_dojo_ab':
            raw_cids = list(dict.fromkeys(card.chunk_ids or ([card.chunk_id] if card.chunk_id else [])))[:3]
            if not raw_cids:
                raise ValueError('launch_dojo_ab requires 1 to 3 chunk_ids')
            ph = ','.join('?' for _ in raw_cids)
            found = conn.execute(
                f'SELECT id FROM chunks WHERE project_id=? AND id IN ({ph}) ORDER BY chunk_index ASC',
                (project_id, *raw_cids),
            ).fetchall()
            if len(found) != len(raw_cids):
                raise ValueError('Unknown chunk in launch_dojo_ab chunk_ids')
            action['chunk_ids'] = [r['id'] for r in found]
            action['dojo_stage'] = card.dojo_stage or 'video'
            action['model_id'] = card.model_id or 'minimax_h3'
            action.pop('chunk_id', None)
            action.pop('chunk_index', None)
            action['patch'] = {}
            return action

        if card.type == 'graduate_dojo_winner':
            if not card.dojo_session_id:
                raise ValueError('graduate_dojo_winner requires dojo_session_id')
            srow = conn.execute(
                'SELECT id FROM dojo_sessions WHERE id=? AND project_id=?',
                (card.dojo_session_id, project_id),
            ).fetchone()
            if not srow:
                raise ValueError('Unknown dojo_session_id for project')
            action['min_frontier_score'] = 7.5 if card.min_frontier_score is None else float(card.min_frontier_score)
            action['min_margin'] = 0.5 if card.min_margin is None else float(card.min_margin)
            action['apply_to_project_defaults'] = True if card.apply_to_project_defaults is None else bool(card.apply_to_project_defaults)
            action['save_as_preset'] = True if card.save_as_preset is None else bool(card.save_as_preset)
            action.pop('chunk_id', None)
            action.pop('chunk_index', None)
            action['patch'] = {}
            return action

    if card.type == 'merge_adjacent_chunks':
        if (
            (card.patch and card.patch.model_dump(exclude_none=True))
            or card.split_frame is not None
            or card.target_chunk_id is not None
            or card.shift_frames is not None
            or card.frame_offset is not None
            or card.lesson is not None
            or card.keyframe_take_id is not None
            or card.local_fallback
        ):
            raise ValueError('Unexpected fields on merge_adjacent_chunks')
        raw_ids = card.merge_chunk_ids or []
        unique_ids: list[str] = []
        seen_ids: set[str] = set()
        for cid_item in raw_ids:
            if cid_item and cid_item not in seen_ids:
                seen_ids.add(cid_item)
                unique_ids.append(cid_item)
        if len(unique_ids) < 2 or len(unique_ids) > 6:
            raise ValueError('merge_adjacent_chunks requires 2 to 6 distinct chunk IDs')
        ph = ','.join('?' for _ in unique_ids)
        mrows = conn.execute(
            f'SELECT id, chunk_index FROM chunks WHERE project_id=? AND id IN ({ph}) ORDER BY chunk_index ASC',
            (project_id, *unique_ids),
        ).fetchall()
        if len(mrows) != len(unique_ids):
            raise ValueError('Unknown chunk in merge_chunk_ids')
        indices = [int(r['chunk_index']) for r in mrows]
        for idx_i in range(1, len(indices)):
            if indices[idx_i] != indices[idx_i - 1] + 1:
                raise ValueError('merge_chunk_ids must be strictly contiguous')
        action['merge_chunk_ids'] = [r['id'] for r in mrows]
        action['chunk_id'] = mrows[0]['id']
        action['chunk_index'] = int(mrows[0]['chunk_index'])
        action['archive_rendered_takes'] = True if card.archive_rendered_takes is None else bool(card.archive_rendered_takes)
        action['patch'] = {}
        return action

    if card.merge_chunk_ids is not None:
        raise ValueError('merge_chunk_ids belongs only on merge_adjacent_chunks')

    if card.type != 'shift_chunk_boundary' and (card.target_chunk_id is not None or card.shift_frames is not None):
        raise ValueError('Boundary shift fields belong only on shift_chunk_boundary')

    if card.archive_rendered_takes is not None and card.type != 'shift_chunk_boundary':
        raise ValueError('archive_rendered_takes belongs only on merge_adjacent_chunks or shift_chunk_boundary')

    cid = card.chunk_id or (default_id if card.chunk_index is None else None)
    if cid:
        row = conn.execute('SELECT id, chunk_index, original_frame_count FROM chunks WHERE project_id=? AND id=?',
                           (project_id, cid)).fetchone()
    else:
        row = conn.execute('SELECT id, chunk_index, original_frame_count FROM chunks WHERE project_id=? AND chunk_index=?',
                           (project_id, card.chunk_index)).fetchone()
    project_lesson = card.type == 'save_series_lesson' and not cid and card.chunk_index is None
    if not project_lesson and (not row or (card.chunk_index is not None and row['chunk_index'] != card.chunk_index)):
        raise ValueError('Unknown or inconsistent chunk')
    if row:
        action.update(chunk_id=row['id'], chunk_index=row['chunk_index'])
    if card.type == 'assign_chunk_characters':
        if not row:
            raise ValueError('assign_chunk_characters requires a valid chunk')
        proj_row = conn.execute('SELECT series_name FROM projects WHERE id=?', (project_id,)).fetchone()
        series_name = (proj_row['series_name'] if proj_row else None) or 'Default Series'
        raw_fids = list(dict.fromkeys(card.form_ids or []))[:6]
        if not raw_fids and not card.replace_forms:
            raise ValueError('assign_chunk_characters requires at least one form_id (or replace_forms=true)')
        if raw_fids:
            ph = ','.join('?' for _ in raw_fids)
            frows = conn.execute(
                f"""
                SELECT cf.id FROM character_forms cf
                JOIN characters c ON c.id = cf.character_id
                WHERE c.series_name = ? AND cf.id IN ({ph})
                """,
                (series_name, *raw_fids),
            ).fetchall()
            if len(frows) != len(raw_fids):
                raise ValueError('Unknown character form_id for project series')
        action['form_ids'] = raw_fids
        action['replace_forms'] = bool(card.replace_forms)
        action['patch'] = {}
        return action

    if card.form_ids is not None or card.replace_forms is not None:
        raise ValueError('form_ids belongs only on assign_chunk_characters')

    if card.type == 'detect_chunk_cuts':
        if not row:
            raise ValueError('detect_chunk_cuts requires a valid chunk')
        action['patch'] = {}
        return action

    if card.type == 'style_shift_layer':
        from . import style_catalog, style_shift

        if not row:
            raise ValueError('style_shift_layer requires a valid chunk')
        scope = card.shift_scope or (
            'sam3_replace'
            if (card.replacement_prompt or card.replacement_character_form_id)
            else ('sam3_mask' if (card.source_mask_prompt or card.mask_prompt) else 'full_frame')
        )
        eff_src_prompt = (card.source_mask_prompt or card.mask_prompt or '').strip()
        eff_rep_prompt = (card.replacement_prompt or '').strip()
        eff_rep_fid = (card.replacement_character_form_id or '').strip() or None
        if scope == 'sam3_mask' and not eff_src_prompt:
            raise ValueError('style_shift_layer sam3_mask requires mask_prompt')
        if scope == 'sam3_replace':
            if not eff_src_prompt:
                raise ValueError('style_shift_layer sam3_replace requires source_mask_prompt or mask_prompt')
            if not eff_rep_prompt and not eff_rep_fid:
                raise ValueError('style_shift_layer sam3_replace requires replacement_prompt or replacement_character_form_id')
        proj_row = conn.execute(
            'SELECT series_name, active_style_profile_id FROM projects WHERE id=?', (project_id,)
        ).fetchone()
        series_name = (proj_row['series_name'] if proj_row else None) or 'Default Series'
        active_sp_id = (proj_row['active_style_profile_id'] if proj_row else None) or ''
        sp_rows = conn.execute(
            'SELECT id, name, preset_key FROM style_profiles WHERE series_name=?', (series_name,)
        ).fetchall()
        by_id = {r['id']: r['id'] for r in sp_rows}
        by_key = {(r['preset_key'] or '').strip().lower(): r['id'] for r in sp_rows if r['preset_key']}
        by_name = {(r['name'] or '').strip().lower(): r['id'] for r in sp_rows}

        rep_char_name: str | None = None
        if eff_rep_fid:
            frow = conn.execute(
                """
                SELECT cf.id, cf.name AS form_name, c.name AS char_name
                FROM character_forms cf
                JOIN characters c ON c.id = cf.character_id
                WHERE cf.id = ? AND c.series_name = ?
                """,
                (eff_rep_fid, series_name),
            ).fetchone()
            if not frow:
                raise ValueError(f'Unknown replacement_character_form_id for series: {eff_rep_fid}')
            rep_char_name = f"{frow['char_name']} ({frow['form_name']})"

        src_frames = max(1, int(row['original_frame_count'] or 1))
        raw_beats_in = card.shift_beats or []
        if not raw_beats_in:
            if scope == 'sam3_replace' and active_sp_id:
                resolved_beats = [{
                    'start_frame': 0,
                    'end_frame': src_frames,
                    'style_profile_id': active_sp_id,
                    'reuse_base': False,
                }]
            else:
                raise ValueError('style_shift_layer requires at least one beat in shift_beats')
        else:
            resolved_beats = []
            for b in raw_beats_in:
                raw_ref = (b.style_profile_id or '').strip()
                reuse = bool(b.reuse_base)
                resolved_ref = ''
                if raw_ref:
                    if raw_ref in by_id:
                        resolved_ref = raw_ref
                    elif raw_ref.lower() in by_key:
                        resolved_ref = by_key[raw_ref.lower()]
                    elif raw_ref.lower() in by_name:
                        resolved_ref = by_name[raw_ref.lower()]
                    elif style_catalog.get_builtin_preset(raw_ref.lower()):
                        resolved_ref = f'preset:{raw_ref.lower()}'
                    else:
                        raise ValueError(f'Unknown style_profile_id on style_shift_layer beat: {raw_ref}')
                elif not reuse:
                    raise ValueError('style_shift_layer beat requires style_profile_id or reuse_base=true')
                resolved_beats.append({
                    'start_frame': int(b.start_frame),
                    'end_frame': int(b.end_frame),
                    'style_profile_id': resolved_ref or active_sp_id,
                    'reuse_base': reuse,
                })
        norm = style_shift.normalize_style_shift_beats(
            resolved_beats,
            src_frames,
            base_style_id=active_sp_id or None,
            fill_gaps_with_base=(scope == 'full_frame'),
        )
        action['shift_scope'] = scope
        action['shift_track'] = card.shift_track or 'G2'
        action['shift_output_target'] = card.shift_output_target or 'layer'
        action['shift_transition'] = card.shift_transition or 'hard_cut'
        action['shift_transition_frames'] = int(card.shift_transition_frames or 4)
        action['shift_feather_px'] = 3 if card.shift_feather_px is None else int(card.shift_feather_px)
        action['shift_dilate_px'] = 1 if card.shift_dilate_px is None else int(card.shift_dilate_px)
        action['shift_beats'] = norm
        if eff_src_prompt:
            action['mask_prompt'] = eff_src_prompt
            action['source_mask_prompt'] = eff_src_prompt
        if scope == 'sam3_replace':
            action['replacement_prompt'] = eff_rep_prompt or None
            if eff_rep_fid:
                action['replacement_character_form_id'] = eff_rep_fid
            action['target_mask_prompt'] = style_shift.resolve_default_target_mask_prompt(
                card.target_mask_prompt, eff_rep_prompt, rep_char_name
            )
            action['auto_clean_plate'] = True if card.auto_clean_plate is None else bool(card.auto_clean_plate)
            action['clean_plate_dilate_px'] = 16 if card.clean_plate_dilate_px is None else int(card.clean_plate_dilate_px)
            action['blocking_mode'] = card.blocking_mode or 'auto'
            if card.occluder_mask_prompt:
                action['occluder_mask_prompt'] = card.occluder_mask_prompt.strip()
            if card.prop_shape:
                action['prop_shape'] = card.prop_shape
        action['patch'] = {}
        return action

    if (
        card.shift_scope is not None
        or card.source_mask_prompt is not None
        or card.target_mask_prompt is not None
        or card.replacement_prompt is not None
        or card.replacement_character_form_id is not None
        or card.auto_clean_plate is not None
        or card.clean_plate_dilate_px is not None
        or card.blocking_mode is not None
        or card.occluder_mask_prompt is not None
        or card.prop_shape is not None
        or card.shift_track is not None
        or card.shift_output_target is not None
        or card.shift_transition is not None
        or card.shift_beats is not None
    ):
        raise ValueError('Style shift fields belong only on style_shift_layer')

    if card.type == 'split_chunk':
        if card.split_frame is None or card.split_frame < 1:
            raise ValueError('split_chunk requires split_frame >= 1')
        src_frames = int(row['original_frame_count'] or 0) if row else 0
        if src_frames > 1 and card.split_frame >= src_frames:
            raise ValueError('split_frame must be strictly less than chunk frame count')
    if card.type == 'shift_chunk_boundary':
        if card.split_frame is not None:
            raise ValueError('Unexpected split_frame on shift_chunk_boundary')
        if not card.target_chunk_id or card.shift_frames is None or card.shift_frames < 1:
            raise ValueError('shift_chunk_boundary requires target_chunk_id and shift_frames >= 1')
        trow = conn.execute(
            'SELECT id, chunk_index FROM chunks WHERE project_id=? AND id=?',
            (project_id, card.target_chunk_id),
        ).fetchone()
        if not trow:
            raise ValueError('Unknown target_chunk_id for project')
        if abs(int(trow['chunk_index']) - int(row['chunk_index'])) != 1:
            raise ValueError('target_chunk_id must be immediately adjacent to chunk_id')
        src_frames = int(row['original_frame_count'] or 0) if row else 0
        if src_frames > 1 and card.shift_frames >= src_frames:
            raise ValueError('shift_frames must be strictly less than source chunk frame count')
        action['archive_rendered_takes'] = True if card.archive_rendered_takes is None else bool(card.archive_rendered_takes)
    if (card.type == 'save_series_lesson') != (card.lesson is not None):
        raise ValueError('A lesson belongs only on a save card')
    if card.type == 'activate_keyframe' and not conn.execute(
        'SELECT 1 FROM keyframe_takes WHERE id=? AND chunk_id=?', (card.keyframe_take_id, row['id'])
    ).fetchone():
        raise ValueError('Unknown keyframe take for chunk')
    if card.type == 'pick_keyframe' and card.frame_offset is None:
        raise ValueError('Missing source offset')
    if card.frame_offset is not None and card.type not in (
        'pick_keyframe', 'update_chunk_params', 'queue_keyframe', 'queue_video',
    ):
        raise ValueError('Unexpected source offset')
    patch = action.setdefault('patch', {})
    if 'params' in patch:
        patch['params'] = {k: v for k, v in patch['params'].items() if v}
        if not patch['params']:
            patch.pop('params')
    if card.type == 'mark_intro_unique':
        patch['intro_unique'] = True
    if card.type == 'update_chunk_params' and not patch and card.frame_offset is None:
        raise ValueError('Empty chunk update')
    if patch and card.type not in ('update_chunk_params', 'mark_intro_unique', 'queue_keyframe', 'queue_video'):
        raise ValueError('This card cannot edit parameters')
    ChunkUpdateRequest.model_validate(patch)
    if patch.get('video_model_override'):
        QueueVideosRequest(mode='single', chunk_ids=[row['id']], model_id=patch['video_model_override'])
    if card.local_fallback and card.type != 'queue_keyframe':
        raise ValueError('Only a keyframe can use local fallback')
    if card.type == 'queue_keyframe':
        QueueKeyframesRequest(mode='single', chunk_ids=[row['id']], model_id=card.model_id or None,
                              local_fallback=card.local_fallback)
    if card.type == 'queue_video':
        QueueVideosRequest(mode='single', chunk_ids=[row['id']], model_id=card.model_id or None)
    return action


def normalize_plan(conn, project_id: str, default_id: str | None, actions: list) -> list[dict]:
    """Only emit a valid ordered prefix: never drop an invalid edit and queue its retry."""
    result = []
    seen = set()
    previous = {}
    for i, raw in enumerate(actions[:8], 1):
        if not isinstance(raw, dict):
            break
        try:
            card = normalize_card(conn, project_id, default_id, {'id': f'act_{i}', **raw})
        except ValueError:
            break
        if card['id'] in seen or not seen.issuperset(card['depends_on']):
            break
        cid = card.get('chunk_id')
        fid = card.get('form_id')
        char_id = card.get('character_id')
        scope_key = (
            f"char:{char_id}"
            if char_id
            else (f"form:{fid}" if fid else (f"chunk:{cid}" if cid else None))
        )
        if scope_key in previous and not card['depends_on'] and card['type'] in (
            'split_chunk', 'merge_adjacent_chunks', 'shift_chunk_boundary',
            'assign_chunk_characters', 'detect_chunk_cuts',
            'queue_analyze', 'queue_keyframe', 'queue_video', 'extract_g1_layer', 'style_shift_layer', 'rebuild_character_sheet',
        ):
            card['depends_on'] = [previous[scope_key]]
        if scope_key:
            previous[scope_key] = card['id']
        result.append(card)
        seen.add(card['id'])
    return result
