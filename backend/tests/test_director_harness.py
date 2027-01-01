"""Offline harness regressions: real SQLite schema, no model or GPU calls."""
import asyncio
import base64
import io
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import cv2
import httpx
import numpy as np
import pytest
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, ImageDraw
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import astra_client, comfy_client, config, db, job_queue
from app.director_skills import loader
from app.routes import chunks, director_chat, nle


@pytest.fixture
def shot(tmp_path, monkeypatch):
    monkeypatch.delenv('VIDEEPO_DATABASE_URL', raising=False)
    monkeypatch.setattr(config, 'DATABASE_URL', '')
    monkeypatch.setattr(config, 'DB_PATH', tmp_path / 'studio.db')
    db.init_db()
    with db.db_conn() as conn:
        conn.execute("""INSERT INTO projects (id,name,work_dir,width,height,created_at,updated_at)
                        VALUES ('p','Studio',?,120,90,'now','now')""", (str(tmp_path),))
        conn.execute("""INSERT INTO chunks (id,project_id,chunk_index,scene_index,start_sec,end_sec,
                        duration_sec,original_frame_count,wan_length,ltx_length,video_model_override)
                        VALUES ('c','p',1,2,0,1,1,16,17,17,'ltx23')""")
    return tmp_path


@pytest.mark.parametrize(('offset', 'expected'), [(-1, 4), (-2, 3), (-5, 0), (-99, 0), (0, 0), (99, 4)])
def test_pick_uses_decodable_frames_not_manifest_or_header(shot, monkeypatch, offset, expected):
    path = shot / 'raw.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 5, (64, 48))
    assert writer.isOpened()
    for i in range(5):
        writer.write(np.full((48, 64, 3), 40*i, dtype=np.uint8))
    writer.release()
    with db.db_conn() as conn:
        conn.execute('UPDATE chunks SET source_clip_raw_path=?', (str(path),))
    capture = cv2.VideoCapture

    def inaccurate_header(filename):
        cap = Mock(wraps=capture(filename))
        cap.get.return_value = 8
        return cap

    monkeypatch.setattr(cv2, 'VideoCapture', inaccurate_header)
    body = chunks.PickKeyframeFrameRequest(frame_offset=offset)
    result = asyncio.run(chunks.pick_chunk_keyframe('c', body))
    assert result['keyframe_frame_offset'] == expected
    with db.db_conn() as conn:
        row = conn.execute('SELECT * FROM chunks WHERE id=\'c\'').fetchone()
    assert row['keyframe_frame_offset'] == expected
    with Image.open(row['source_keyframe_path']) as frame:
        assert abs(frame.getpixel((0, 0))[0] - 40*expected) <= 2


@pytest.mark.parametrize('size', [(160, 90), (120, 180), (240, 180)])
def test_direct_upload_preserves_center_square(shot, size):
    image = Image.new('RGBA', size, 'black')
    x, y = size[0] // 2, size[1] // 2
    image.paste('white', (x-20, y-20, x+20, y+20))
    buf = io.BytesIO()
    image.save(buf, 'PNG')
    buf.seek(0)
    asyncio.run(chunks.upload_direct_keyframe_override('c', UploadFile(buf)))
    with db.db_conn() as conn:
        take = conn.execute('SELECT * FROM keyframe_takes WHERE is_active=1').fetchone()
    with Image.open(take['file_path']) as result:
        assert result.size == (120, 90) and result.mode == 'RGB'
        radius = 10 if size == (240, 180) else 20
        assert result.convert('L').point(lambda v: 255 if v > 127 else 0).getbbox() == (
            60-radius, 45-radius, 60+radius, 45+radius,
        )


def test_bad_upload_does_not_create_take(shot):
    with pytest.raises(HTTPException) as error:
        asyncio.run(chunks.upload_direct_keyframe_override('c', UploadFile(io.BytesIO(b'bad'))))
    assert error.value.status_code == 400
    assert not list(shot.rglob('*.tmp'))
    with db.db_conn() as conn:
        assert not conn.execute('SELECT id FROM keyframe_takes').fetchall()


def test_qa_labels_endpoint_frames_in_each_clips_timebase(tmp_path, monkeypatch):
    # Equal duration but different frame rates. The first source frame is a brief flash.
    src, out = tmp_path / 'src.avi', tmp_path / 'out.avi'
    for path, fps in [(src, 10), (out, 20)]:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), fps, (64, 48))
        assert writer.isOpened()
        for i in range(fps):
            writer.write(np.full((48, 64, 3), 255 if i == 0 else 0, dtype=np.uint8))
        writer.release()
    labels = []
    draw = ImageDraw.ImageDraw.text

    def record(self, xy, text, *args, **kwargs):
        labels.append(text)
        return draw(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, 'text', record)
    strip = astra_client.build_qa_comparison_filmstrip(src, out, tmp_path / 'qa.jpg', 2)
    with Image.open(strip) as image:
        assert image.getpixel((180, 190))[0] > 240
        assert image.getpixel((180, 466))[0] < 15
    assert 'SRC · F0 (0.00s)' in labels
    assert 'SRC · F9 (0.90s)' in labels
    assert 'OUT · F19 (0.95s)' in labels


def _add_video(conn, version, active=True):
    conn.execute("""INSERT INTO video_takes (id,chunk_id,version,file_path,params_json,is_active,created_at)
                    VALUES (?,'c',?,'unused',?,?,'now')""",
                 (f'v{version}', version, json.dumps({'seed': version, 'canny_low': 0.2,
                                                    'extra': 'not-for-context'}), int(active)))


def test_chat_uses_source_not_inactive_take_and_bounds_attempts(shot, monkeypatch):
    source = shot / 'source.png'
    Image.new('RGB', (12, 12)).save(source)
    with db.db_conn() as conn:
        conn.execute('UPDATE chunks SET source_keyframe_path=?', (str(source),))
        conn.execute("""INSERT INTO keyframe_takes (id,chunk_id,version,file_path,created_at)
                        VALUES ('unused','c',1,'other.png','now')""")
        for version in range(1, 7):
            _add_video(conn, version, active=version == 1)
        conn.execute("""INSERT INTO astra_reports (id,project_id,chunk_id,video_take_id,report_type,
                        payload_json,created_at) VALUES ('a','p','c','v5','output_qa',?,'now')""",
                     (json.dumps({'overall_verdict': 'needs_rerender', 'quality_score': 4}),))
        conn.execute("UPDATE video_takes SET params_json='[]' WHERE id='v4'")
    monkeypatch.setattr(director_chat.auth, 'resolve_user_optional', lambda _: None)
    monkeypatch.setattr(director_chat.frontier, 'get_frontier_settings', dict)
    provider = AsyncMock(return_value=({'reply': 'Inspect boundaries.', 'actions': []}, 'local'))
    monkeypatch.setattr(director_chat, '_run_local_vllm_director_chat', provider)
    for attach in (True, False):
        body = director_chat.DirectorChatSendRequest(message='retry?', chunk_id='c',
                                                     include_frame=attach, engine_mode='local')
        asyncio.run(director_chat.send_director_chat_message('p', body, None))
        kwargs = provider.await_args.kwargs
        assert kwargs['image_paths'] == ([source] if attach else [])
        prompt = kwargs['prompt']
        assert ('FRAME INPUT: source keyframe' if attach else 'FRAME INPUT: none') in prompt
        assert 'ACTIVE_KEYFRAME: none' in prompt and 'ACTIVE_VIDEO_TAKE: v1' in prompt
        assert 'VIDEO ATTEMPTS: 6' in prompt
        assert 'v5 ltx23 QA=needs_rerender 4/10' in prompt
        assert 'v6 ltx23 QA=unreviewed' in prompt and 'seed=6' in prompt
        assert 'seed=2' not in prompt and 'not-for-context' not in prompt
        assert 'ANCHOR IDENTITY CANDIDATES: []' in prompt
        assert 'whole-clip cast' in prompt


@pytest.fixture
def chat(shot, monkeypatch):
    monkeypatch.setattr(director_chat.auth, 'resolve_user_optional', lambda _: None)
    monkeypatch.setattr(director_chat.frontier, 'get_frontier_settings', dict)
    provider = AsyncMock(return_value=({'reply': 'Reviewed', 'actions': []}, 'local'))
    monkeypatch.setattr(director_chat, '_run_local_vllm_director_chat', provider)
    return provider


def _send(**kwargs):
    body = director_chat.DirectorChatSendRequest(message='Review', chunk_id='c', **kwargs)
    return asyncio.run(director_chat.send_director_chat_message('p', body, None))['assistant_message']


def test_chat_route_checks_project_before_sending_artwork(chat, monkeypatch):
    app = FastAPI()
    app.include_router(director_chat.router)
    url = '/api/v1/projects/p/chat/messages'

    async def send():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            return await client.post(url, json={'message': 'Review', 'chunk_id': 'c', 'include_character_sheets': False})

    assert asyncio.run(send()).status_code == 401
    monkeypatch.setattr(director_chat.auth, 'resolve_user_optional', lambda _: {'role': 'user', 'id': 'other'})
    assert asyncio.run(send()).status_code == 403
    chat.assert_not_awaited()
    monkeypatch.setattr(director_chat.auth, 'resolve_user_optional', lambda _: {'role': 'admin', 'id': 'admin'})
    response = asyncio.run(send())
    assert response.status_code == 200 and response.json()['assistant_message']['visual_context'] == []


def test_chat_local_http_payload_preserves_all_five_images_and_action_schema(shot, monkeypatch):
    paths = [shot / f'input{i}.png' for i in range(5)]
    for i, path in enumerate(paths):
        Image.new('RGB', (24, 24), (i*40,)*3).save(path)
    monkeypatch.setattr(director_chat.vision.VisionClient, 'check_health', AsyncMock(return_value={'online': True}))
    post = AsyncMock(return_value=httpx.Response(200, json={'choices': [{'message': {'content': '{"reply":"ok"}'}}]}))
    monkeypatch.setattr(httpx.AsyncClient, 'post', post)
    asyncio.run(director_chat._run_local_vllm_director_chat(
        vision_url='http://test', vision_model='test', prompt='Review', image_paths=paths,
    ))
    prompt, *pictures = post.await_args.kwargs['json']['messages'][0]['content']
    assert 'pick_keyframe' in prompt['text'] and 'save_series_lesson' in prompt['text']
    assert len(pictures) == 5
    for i, item in enumerate(pictures):
        with Image.open(io.BytesIO(base64.b64decode(item['image_url']['url'].split(',')[1]))) as image:
            assert abs(image.getpixel((10, 10))[0] - i*40) <= 2
    schema = director_chat.DIRECTOR_CHAT_SCHEMA
    for node in [schema, *schema['$defs'].values()]:
        assert set(node['required']) == set(node['properties'])
        assert node['additionalProperties'] is False


def _apply(msg, action_id, request=None):
    request = request or Mock()
    request.app.state.ws_hub = None
    return asyncio.run(director_chat.apply_director_chat_action('p', msg['id'], action_id, request))


def test_chat_nested_patch_and_queue_bind_only_their_own_settings(chat):
    params = {'image': {'steps': 12, 'guidance': 3.5}, 'video': {'reverse_pass': True, 'canny_low': 0.1}}
    chat.return_value = ({'reply': 'Plan', 'actions': [
        {'id': 'edit', 'type': 'update_chunk_params', 'patch': {'params': params}},
        {'id': 'kf', 'type': 'queue_keyframe', 'model_id': 'flux2_dev', 'local_fallback': True,
         'patch': {'params': {'image': {'steps': 17}, 'video': None}}},
    ]}, 'local')
    msg = _send()
    assert _apply(msg, 'edit')['updated_chunk']['params'] == params
    request = Mock()
    enqueue = AsyncMock(return_value={'id': 'queued'})
    request.app.state.job_manager.enqueue_job = enqueue
    result = _apply(msg, 'kf', request)
    payload = enqueue.await_args.kwargs['payload']
    assert payload['params_override'] == {'steps': 17}
    assert payload['explicit_model'] and payload['local_fallback']
    assert result['updated_chunk']['params']['image'] == {'steps': 17, 'guidance': 3.5}
    assert result['message']['action_job_ids'] == {'kf': 'queued'}
    with pytest.raises(HTTPException, match='409'):
        _apply(msg, 'kf', request)
    enqueue.assert_awaited_once()


@pytest.mark.parametrize('card', [
    {'type': 'update_chunk_params', 'patch': {'params': {'reverse_pass': True}}},
    {'type': 'queue_video', 'patch': {'params': {'video': {'reverse_pass': 'false'}}}},
    {'type': 'queue_keyframe', 'model_id': 'qwen_edit_2511', 'local_fallback': True},
    {'type': 'queue_keyframe', 'local_fallback': True},
    {'type': 'queue_video', 'local_fallback': True},
    {'type': 'queue_video', 'chunk_id': 'other'},
    {'type': 'jump_to_chunk', 'chunk_index': 'not an index'},
])
def test_chat_invalid_cards_fail_closed_on_send_and_apply(chat, card):
    card['id'] = 'bad'
    chat.return_value = ({'reply': 'Plan', 'actions': [card]}, 'local')
    msg = _send()
    assert not msg['actions']
    with db.db_conn() as conn:
        conn.execute('UPDATE director_chat_messages SET actions_json=? WHERE id=?', (json.dumps([card]), msg['id']))
    with pytest.raises(HTTPException) as exc:
        _apply(msg, 'bad')
    assert exc.value.status_code in (404, 422)


def test_chat_undo_does_not_overwrite_inspector_edits(chat):
    chat.return_value = ({'reply': 'Edit', 'actions': [
        {'type': 'update_chunk_params', 'patch': {'params': {'image': {'steps': 17}}}},
    ]}, 'local')
    msg = _send()
    _apply(msg, 'act_1')
    request = Mock()
    request.app.state.ws_hub = None
    with db.db_conn() as conn:
        conn.execute("UPDATE chunks SET style_prompt_override='later edit'")
    result = asyncio.run(director_chat.undo_director_chat_action('p', msg['id'], 'act_1', request))
    assert result['updated_chunk']['style_prompt_override'] == 'later edit'
    assert not result['updated_chunk']['params'].get('image')
    _apply(msg, 'act_1')
    with db.db_conn() as conn:
        conn.execute('UPDATE chunks SET params_json=?', (json.dumps({'image': {'steps': 23}}),))
    with pytest.raises(HTTPException, match='409'):
        asyncio.run(director_chat.undo_director_chat_action('p', msg['id'], 'act_1', request))


def test_chat_queue_transaction_and_server_prerequisites(chat):
    chat.return_value = ({'reply': 'Render', 'actions': [
        {'type': 'queue_video', 'model_id': 'ltx23', 'patch': {'params': {'video': {'reverse_pass': False}}}},
        {'type': 'extract_g1_layer'},
    ]}, 'local')
    msg = _send()
    request = Mock()
    request.app.state.job_manager.enqueue_job = AsyncMock(side_effect=RuntimeError('unavailable'))
    with pytest.raises(RuntimeError, match='unavailable'):
        _apply(msg, 'act_1', request)
    with db.db_conn() as conn:
        assert conn.execute('SELECT params_json FROM chunks').fetchone()[0] == '{}'
        assert conn.execute('SELECT applied_action_ids_json FROM director_chat_messages WHERE id=?',
                            (msg['id'],)).fetchone()[0] == '[]'
    request.app.state.job_manager = job_queue.JobManager(AsyncMock())
    result = _apply(msg, 'act_1', request)
    job, = result['queued_jobs']
    assert json.loads(job['payload_json'])['params_override'] == {'reverse_pass': False}
    assert result['message']['action_job_ids']['act_1'] == job['id']
    with pytest.raises(HTTPException, match='409'):
        _apply(msg, 'act_2', request)


def test_chat_g1_extract_waits_for_success_and_pins_generated_take(chat, monkeypatch):
    chat.return_value = ({'reply': 'Overlay', 'actions': [
        {'type': 'extract_g1_layer', 'extract_mode': 'sam3_prompt', 'mask_prompt': 'sign'},
    ]}, 'local')
    msg = _send()
    extract = AsyncMock(side_effect=HTTPException(422, 'failed'))
    monkeypatch.setattr(nle, 'extract_nle_transparent_layer', extract)
    with pytest.raises(HTTPException, match='404'):
        _apply(msg, 'act_1')
    extract.assert_not_awaited()
    with db.db_conn() as conn:
        _add_video(conn, 1)
    with pytest.raises(HTTPException, match='422'):
        _apply(msg, 'act_1')
    extract.side_effect = None
    result = _apply(msg, 'act_1')
    assert result['ui_intent']['kind'] == 'refresh_nle'
    assert result['message']['applied_action_ids'] == ['act_1']
    body = extract.await_args.args[1]
    assert (body.mode, body.mask_prompt, body.video_take_id) == ('sam3_prompt', 'sign', 'v1')


def test_chat_cloud_queue_respects_local_only_account(chat, monkeypatch):
    chat.return_value = ({'reply': 'Plan', 'actions': [
        {'type': 'queue_keyframe', 'model_id': 'frontier_openai_image'},
    ]}, 'local')
    msg = _send()
    monkeypatch.setattr(director_chat.auth, 'get_current_user', lambda _: {'role': 'user'})
    request = Mock()
    request.app.state.job_manager.enqueue_job = AsyncMock(return_value={'id': 'queued'})
    with pytest.raises(HTTPException, match='403'):
        _apply(msg, 'act_1', request)
    request.app.state.job_manager.enqueue_job.assert_not_awaited()


def _write_clip(path, count):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 5, (64, 48))
    assert writer.isOpened()
    for i in range(count):
        writer.write(np.full((48, 64, 3), 25*i, dtype=np.uint8))
    writer.release()


@pytest.mark.parametrize('pick', [
    {'type': 'pick_keyframe', 'frame_offset': -1},
    {'type': 'update_chunk_params', 'patch': {'keyframe_frame_offset': -1}},
])
def test_chat_signed_pick_is_atomic_and_undo_restores_source(shot, chat, pick):
    src = shot / 'prior.png'
    Image.new('RGB', (64, 48), 'black').save(src)
    raw = shot / 'raw.avi'
    with db.db_conn() as conn:
        conn.execute('UPDATE chunks SET source_keyframe_path=?,source_clip_raw_path=?', (str(src), str(raw)))
    chat.return_value = ({'reply': 'Pick', 'actions': [pick]}, 'local')
    msg = _send()
    assert msg['actions'][0]['frame_offset'] == -1
    with pytest.raises(HTTPException, match='404'):
        _apply(msg, 'act_1')
    _write_clip(raw, 5)
    result = _apply(msg, 'act_1')
    assert result['updated_chunk']['keyframe_frame_offset'] == 4
    with db.db_conn() as conn:
        path = conn.execute('SELECT source_keyframe_path FROM chunks').fetchone()[0]
    with Image.open(path) as frame:
        assert abs(frame.getpixel((0, 0))[0] - 100) <= 2
    request = Mock()
    request.app.state.ws_hub = None
    undo = asyncio.run(director_chat.undo_director_chat_action('p', msg['id'], 'act_1', request))
    assert undo['updated_chunk']['keyframe_frame_offset'] == 0
    with db.db_conn() as conn:
        assert conn.execute('SELECT source_keyframe_path FROM chunks').fetchone()[0] == str(src)


def test_chat_activation_split_jump_and_lesson(chat):
    with db.db_conn() as conn:
        conn.execute("""INSERT INTO keyframe_takes (id,chunk_id,version,file_path,is_active,created_at)
                        VALUES ('a','c',1,'one',1,'now'),('b','c',2,'two',0,'now')""")
    lesson = {'title': 'Review the final pose', 'category': 'motion', 'tags': ['Exit'],
              'lesson_text': 'Check the last frame before accepting an exit.'}
    chat.return_value = ({'reply': 'Plan', 'actions': [
        {'type': 'activate_keyframe', 'keyframe_take_id': 'b'},
        {'type': 'flag_split_review', 'split_frame': 5},
        {'type': 'jump_to_chunk', 'chunk_index': 1},
        {'type': 'save_series_lesson', 'lesson': lesson},
    ]}, 'local')
    msg = _send()
    assert 'id=b' in chat.await_args.kwargs['prompt']
    takes = _apply(msg, 'act_1')['updated_chunk']['keyframe_takes']
    assert [t['id'] for t in takes if t['is_active']] == ['b']
    assert _apply(msg, 'act_2')['ui_intent'] == {'kind': 'open_split_preview', 'chunk_id': 'c', 'split_frame': 5}
    assert _apply(msg, 'act_3')['ui_intent'] == {'kind': 'jump_to_chunk', 'chunk_id': 'c'}
    saved = _apply(msg, 'act_4')['lesson']
    assert saved['source_message_id'] == msg['id'] and saved['source_chunk_id'] == 'c'
    assert saved['tags'] == ['exit'] and saved['lesson_text'] == lesson['lesson_text']
    assert director_chat.list_series_lessons('p')['lessons'] == [saved]
    with pytest.raises(HTTPException, match='409'):
        _apply(msg, 'act_4')


def test_chat_strip_reaches_decoded_eof_and_frontier(shot, chat, monkeypatch):
    path = shot / 'active.avi'
    _write_clip(path, 9)
    with db.db_conn() as conn:
        _add_video(conn, 1)
        _add_video(conn, 2, active=False)
        conn.execute("UPDATE video_takes SET file_path=? WHERE id='v1'", (str(path),))
    assert _send(include_frame=False)['visual_context'] == []
    assert not (shot / 'chat_strips').exists()
    assert _send()['visual_context'] == ['clip_strip']
    args = chat.await_args.kwargs
    assert '1. [Rendered Clip Strip v1' in args['prompt']
    assert 'F0, F2, F4, F6, F8' in args['prompt']
    strip, = args['image_paths']
    assert strip.parent == shot / 'chat_strips'
    with Image.open(strip) as image:
        for i in range(5):
            assert abs(image.getpixel(((2*i+1)*image.width//10, image.height//2))[0] - 50*i) <= 3
    stamp = strip.stat().st_mtime_ns
    frontier = AsyncMock(return_value={'reply': 'Seen'})
    monkeypatch.setattr(director_chat.frontier, 'run_frontier_vision_director', frontier)
    monkeypatch.setattr(director_chat.frontier, 'resolve_capability_provider', lambda _: {})
    _send(engine_mode='frontier')
    assert frontier.await_args.kwargs['image_paths'] == [strip]
    assert strip.stat().st_mtime_ns == stamp
    _write_clip(path, 2)
    _send()
    assert 'F0, F1' in chat.await_args.kwargs['prompt']
    assert chat.await_args.kwargs['image_paths'] != [strip]
    path.write_bytes(b'bad video')
    assert _send()['visual_context'] == []


def test_chat_attaches_only_occupied_primary_targets_and_remembers_evidence(shot, chat):
    source, kf = shot / 'source.png', shot / 'take.png'
    for path in (source, kf):
        Image.new('RGB', (20, 20)).save(path)
    with db.db_conn() as conn:
        conn.execute('UPDATE chunks SET source_keyframe_path=?', (str(source),))
        conn.execute("""INSERT INTO keyframe_takes (id,chunk_id,version,file_path,is_active,created_at)
                        VALUES ('k','c',1,?,1,'now')""", (str(kf),))
        conn.execute("INSERT INTO characters(id,name,created_at,updated_at) VALUES ('hero','Hero','t','t')")
        matches = []
        for i, form in enumerate(('late', 'tiny', 'missing', 'corrupt', 'source', 'secondary',
                                  'stale', 'first', 'second', 'third')):
            path = shot / f'{form}-ref.png'
            if form == 'corrupt':
                path.write_bytes(b'bad')
            elif form != 'missing':
                Image.new('RGB', (20, 20)).save(path)
            conn.execute("""INSERT INTO character_forms(id,character_id,name,created_at,updated_at)
                            VALUES (?,'hero',?,'t','t')""", (form, form))
            conn.execute("""INSERT INTO character_media(id,form_id,bank,file_path,created_at,is_primary)
                            VALUES (?,?,?,?,'t',?)""", (form, form, 'source' if form == 'source' else 'target',
                                                       str(path), int(form != 'secondary')))
            conn.execute("INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES ('c',?,?)", (form, i))
            matches.append({'form_id': form, 'status': 'accepted', 'anchor_offset': int(form == 'stale'),
                            'bbox_2d': [1, 1, 10, 10] if form == 'tiny' else None})
        conn.execute("""INSERT INTO chunk_analyses (id,project_id,chunk_id,scene_type,
                        recommended_sheets_json,mid_chunk_entrances_json,analyzed_at)
                        VALUES ('a','p','c','character_shot',?,'[{"form_id":"late"}]','t')""", (json.dumps(matches),))
    msg = _send()
    args = chat.await_args.kwargs
    assert args['image_paths'] == [source, kf, shot / 'first-ref.png', shot / 'second-ref.png']
    assert '3. [Established Character Style Sheet: Hero — first]' in args['prompt']
    assert '4. [Established Character Style Sheet: Hero — second]' in args['prompt']
    assert 'head sculpt' in args['prompt']
    assert msg['visual_context'] == ['source', 'keyframe', 'sheet', 'sheet']
    history = asyncio.run(director_chat.list_director_chat_messages('p'))['messages']
    assert next(m for m in history if m['id'] == msg['id'])['visual_context'] == msg['visual_context']
    assert _send(include_character_sheets=False)['visual_context'] == ['source', 'keyframe']
    assert _send(include_frame=False)['visual_context'] == []
    assert chat.await_args.kwargs['image_paths'] == []
    with db.db_conn() as conn:
        conn.execute("UPDATE projects SET active_style_profile_id='current'")
        conn.execute("UPDATE character_media SET style_profile_id='obsolete' WHERE form_id='first'")
        conn.execute("DELETE FROM chunk_character_forms WHERE form_id='second'")
        conn.execute("""INSERT INTO character_sightings(id,project_id,chunk_id,triage_status,resolved_form_id,
                        crop_path,created_at) VALUES ('s','p','c','confirmed','second','crop','now')""")
    _send()
    assert chat.await_args.kwargs['image_paths'] == [source, kf, shot / 'third-ref.png', shot / 'second-ref.png']
    with db.db_conn() as conn:
        conn.execute("UPDATE chunk_analyses SET scene_type='empty_environment'")
    assert _send()['visual_context'] == ['source', 'keyframe']


@pytest.fixture
def image_job(shot, monkeypatch):
    source = shot / 'source.png'
    Image.new('RGB', (120, 90)).save(source)
    with db.db_conn() as conn:
        conn.execute('UPDATE chunks SET source_keyframe_path=?', (str(source),))
    from app import scenery_matcher
    monkeypatch.setattr(scenery_matcher, 'find_best_scenery_swatch_ref', lambda *a, **kw: None)
    monkeypatch.setattr(job_queue.frontier, 'get_frontier_settings', dict)
    monkeypatch.setattr(job_queue.self_improvement, 'bank_training_pair', Mock())
    manager = job_queue.JobManager(AsyncMock())
    monkeypatch.setattr(manager, '_broadcast_job', AsyncMock())
    monkeypatch.setattr(manager, '_mark_job', Mock())
    return manager, {'id': 'j', 'project_id': 'p', 'chunk_id': 'c', 'model_id': 'frontier_openai_image'}


@pytest.mark.parametrize(('scene', 'offset', 'expected'), [
    ('character_shot', 0, ['frm_here', 'style']), ('empty_environment', 0, ['style']),
    ('character_shot', 15, ['style']), (None, 0, ['style']),
])
def test_opening_references_do_not_change_cast(shot, image_job, monkeypatch, scene, offset, expected):
    manager, job = image_job
    src = shot / 'source.png'
    with db.db_conn() as conn:
        conn.execute('UPDATE chunks SET keyframe_frame_offset=?', (offset,))
        if scene:
            recs = [{'asset_id': 'frm_here', 'anchor_offset': 0, 'status': 'accepted'},
                    {'asset_id': 'frm_late', 'anchor_offset': 0, 'status': 'accepted', 'name': 'Late'}]
            conn.execute("""INSERT INTO chunk_analyses (id,project_id,chunk_id,scene_type,
                recommended_sheets_json,mid_chunk_entrances_json,analyzed_at)
                VALUES ('a','p','c',?,?,?, 'now')""", (scene, json.dumps(recs), '[{"label":"Late"}]'))
            if scene == 'character_shot':
                conn.execute("UPDATE chunk_analyses SET recommended_prompt='attach frm_late'")
        conn.execute("INSERT INTO characters(id,name,created_at,updated_at) VALUES ('hero','Hero','t','t')")
        for slot, fid in enumerate(['frm_late', 'frm_here']):
            path = shot / (fid + '.png')
            path.write_bytes(src.read_bytes())
            conn.execute("""INSERT INTO character_forms(id,character_id,name,lora_trigger,lora_flux_name,
                          created_at,updated_at) VALUES (?,'hero',?,?,?,'t','t')""", (fid, fid, fid, fid))
            conn.execute("""INSERT INTO character_media(id,form_id,file_path,created_at,is_primary)
                          VALUES (?,?,?,'t',1)""", (fid, fid, str(path)))
            conn.execute("INSERT INTO chunk_character_forms (chunk_id, form_id, slot) VALUES ('c',?,?)", (fid, slot))
        conn.execute("""INSERT INTO assets(id,project_id,kind,name,file_path,created_at)
                      VALUES ('style','p','style_ref','palette',?,'t')""", (str(src),))
        conn.execute("INSERT INTO chunk_character_sheets VALUES ('c','style',0)")

    async def edit(**kwargs):
        kwargs['output_path'].write_bytes(src.read_bytes())
        return {'provider': 'test'}

    provider = AsyncMock(side_effect=edit)
    monkeypatch.setattr(job_queue.frontier, 'run_frontier_image_edit', provider)
    asyncio.run(manager._run_keyframe_job(job))
    call = provider.await_args.kwargs
    assert call['extra_ref_paths'] == [src if f == 'style' else shot / (f + '.png') for f in expected]
    assert 'frm_late' not in call['prompt']
    assert 'palette' not in call['prompt']
    assert 'style only' in call['prompt']
    assert ('frm_here' in call['prompt']) == ('frm_here' in expected)
    with db.db_conn() as conn:
        assert json.loads(conn.execute('SELECT sheet_ids_json FROM keyframe_takes').fetchone()[0]) == expected
        assert conn.execute('SELECT COUNT(*) FROM chunk_character_forms').fetchone()[0] == 2
        if scene == 'character_shot':
            assert len(job_queue.characters_service.resolve_chunk_sheets_and_loras(conn, 'c')[0]) == 3


def test_legacy_sheet_requires_current_accepted_match(shot):
    path = shot / 'old.png'
    Image.new('RGB', (16, 16)).save(path)
    resolve = job_queue.characters_service.resolve_chunk_sheets_and_loras
    with db.db_conn() as conn:
        conn.execute("""INSERT INTO assets(id,project_id,kind,name,file_path,created_at)
                      VALUES ('old','p','character_sheet','old',?,'t')""", (str(path),))
        conn.execute("INSERT INTO chunk_character_sheets VALUES ('c','old',0)")
        conn.execute("""INSERT INTO chunk_analyses (id,project_id,chunk_id,scene_type,analyzed_at)
                      VALUES ('a','p','c','character_shot','t')""")
        for extra, visible in [({}, False), ({'anchor_offset': 0}, False),
                               ({'anchor_offset': 4, 'status': 'rejected'}, False),
                               ({'anchor_offset': 4, 'bbox_2d': [1, 1, 30, 30]}, False),
                               ({'anchor_offset': 4}, True)]:
            match = {'asset_id': 'old', 'status': 'auto_applied', **extra}
            conn.execute('UPDATE chunk_analyses SET recommended_sheets_json=?', (json.dumps([match]),))
            assert bool(resolve(conn, 'c', anchor_offset=4)[0]) is visible
            assert resolve(conn, 'c')[0][0]['id'] == 'old'


def test_analysis_edit_preserves_only_attached_legacy_anchor_match(shot):
    path = shot / 'sheet.png'
    Image.new('RGB', (16, 16)).save(path)
    recs = [{'asset_id': aid, 'status': 'accepted', 'anchor_offset': 0} for aid in ('old', 'removed')]
    with db.db_conn() as conn:
        conn.execute("""INSERT INTO assets(id,project_id,kind,name,file_path,created_at)
                      VALUES ('old','p','character_sheet','old',?,'t')""", (str(path),))
        conn.execute("""INSERT INTO chunk_analyses (id,project_id,chunk_id,scene_type,analyzed_at,recommended_sheets_json)
                      VALUES ('a','p','c','character_shot','t',?)""", (json.dumps(recs),))
    action = chunks.SheetRecommendationActionRequest(asset_id='old', action='accept')
    accepted = asyncio.run(chunks.act_on_sheet_recommendation('c', action))
    assert accepted['analysis']['recommended_sheets'][0]['status'] == 'accepted'
    edit = chunks.ChunkAnalysisUpdateRequest(camera_motion='slow_pan')
    updated = asyncio.run(chunks.update_chunk_analysis('c', edit))
    matches = updated['analysis']['recommended_sheets']
    assert [m['status'] for m in matches] == ['accepted', 'dismissed']
    with db.db_conn() as conn:
        resolve = job_queue.characters_service.resolve_chunk_sheets_and_loras
        assert [s['id'] for s in resolve(conn, 'c', anchor_offset=0)[0]] == ['old']
        assert not resolve(conn, 'c', anchor_offset=1)[0]


def test_preview_offers_consecutive_evidence_not_a_cut_verdict(monkeypatch):
    from app import chunk_split
    frames = [np.full((12, 16, 3), i, dtype=np.uint8) for i in range(16)]
    detect = Mock(return_value={'_frames': frames, '_mad_scores': {8: 200}, 'total_frames': 16,
                                'fps': 16, 'start_sec': 0, 'end_sec': 1, 'min_split_frame': 4,
                                'max_split_frame': 12, 'recommended_frame': 8})
    monkeypatch.setattr(chunk_split, 'detect_cut_candidates', detect)
    preview = chunk_split.build_split_preview('p', 'c')
    assert preview['requires_review'] is True
    assert preview['part_a']['last_frame_idx'] == 7 and preview['part_b']['first_frame_idx'] == 8
    assert [f['frame_idx'] for f in preview['consecutive_frames']] == list(range(5, 11))
    assert all(f['data_url'].startswith('data:image/jpeg;') for f in preview['consecutive_frames'])
    detect.assert_called_once()


@pytest.mark.parametrize(('status', 'error', 'kind'), [
    (400, {'code': 'moderation_blocked'}, 'safety_refusal'),
    (400, {'message': 'Rejected by our safety system'}, 'safety_refusal'),
    (400, {'message': 'invalid dimensions'}, 'invalid_request'),
    (400, {'message': 'Invalid safety setting value'}, 'invalid_request'),
    (403, {}, 'access_denied'), (429, {}, 'rate_limited'), (500, {}, 'transient'),
    (200, {}, 'no_output'),
])
def test_image_provider_diagnostic_is_safe_and_terminal(tmp_path, monkeypatch, status, error, kind):
    from app.frontier import openai_provider
    post = AsyncMock(return_value=httpx.Response(status, json={'error': error, 'prompt': 'private echo'}))
    monkeypatch.setattr(httpx.AsyncClient, 'post', post)
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(openai_provider.generate_openai_image('unused', 'private echo', tmp_path / 'dest.png'))
    post.assert_awaited_once()
    detail = json.loads(str(caught.value))
    assert detail['kind'] == kind and detail['http_status'] == status
    assert detail['auto_retry'] is False and 'private echo' not in str(caught.value)
    assert ('flux2_dev' in str(caught.value)) == (kind in ('transient', 'rate_limited'))


@pytest.mark.parametrize(('status', 'body', 'kind'), [
    (400, {'error': {'message': 'safety rejection: imageConfig'}}, 'safety_refusal'),
    (200, {'promptFeedback': {'blockReason': 'SAFETY'}}, 'safety_refusal'),
    (200, {'candidates': [{'finishReason': 'IMAGE_SAFETY'}]}, 'safety_refusal'),
    (200, {'candidates': [{'finishReason': 'BLOCKLIST', 'content': {'parts': [{'inlineData': {'data': 'AAAA'}}]}}]}, 'safety_refusal'),
    (503, {}, 'transient'), (429, {}, 'rate_limited'),
])
def test_google_does_not_cycle_models_on_refusal_or_overload(tmp_path, monkeypatch, status, body, kind):
    from app.frontier import google_provider
    monkeypatch.setattr(google_provider, 'resolve_gemini_image_model', AsyncMock(return_value='test'))
    post = AsyncMock(return_value=httpx.Response(status, json=body))
    monkeypatch.setattr(httpx.AsyncClient, 'post', post)
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(google_provider.generate_nano_banana_image('unused', 'p', tmp_path / 'out.png'))
    post.assert_awaited_once()
    assert json.loads(str(caught.value))['kind'] == kind


@pytest.mark.parametrize(('mode', 'expected'), [
    ('missing', 'no_output'), ('invalid', 'no_output'), ('timeout', 'transient'),
    ('http', 'safety_refusal'), ('other', 'provider_error'), ('cancel', None),
    ('bad_payload', 'no_output'), ('oversize', 'no_output'),
])
def test_provider_failure_preserves_previous_take(shot, image_job, monkeypatch, mode, expected):
    manager, job = image_job
    with db.db_conn() as conn:
        conn.execute("""INSERT INTO keyframe_takes(id,chunk_id,version,file_path,is_active,created_at)
                     VALUES ('prior','c',1,'prior.png',1,'now')""")
    stale = shot / 'styled_keyframes/chunk_0001_c/take_002.tmp.png'
    stale.parent.mkdir(parents=True)
    Image.new('RGB', (120, 90)).save(stale)

    async def edit(output_path, **kwargs):
        if mode == 'http':
            httpx.Response(400, request=httpx.Request('POST', 'https://invalid.test'),
                           json={'error': 'content_policy_violation'}).raise_for_status()
        if mode == 'invalid':
            output_path.write_bytes(b'not an image')
        if mode == 'bad_payload':
            raise AttributeError('invalid payload with private echo')
        if mode == 'oversize':
            Image.new('RGB', (240, 180)).save(output_path)
        if mode == 'timeout':
            raise httpx.ReadTimeout('private echo')
        if mode == 'other':
            raise RuntimeError('private echo')
        if mode == 'cancel':
            raise InterruptedError
        return {'provider': 'test'}

    provider = AsyncMock(side_effect=edit)
    monkeypatch.setattr(job_queue.frontier, 'run_frontier_image_edit', provider)
    with pytest.raises(RuntimeError if expected else InterruptedError) as caught:
        asyncio.run(manager._run_keyframe_job(job))
    provider.assert_awaited_once()
    if expected:
        assert json.loads(str(caught.value))['kind'] == expected
        assert 'private echo' not in str(caught.value)
    assert not provider.await_args.kwargs['output_path'].exists()
    with db.db_conn() as conn:
        assert [tuple(r) for r in conn.execute('SELECT id,is_active FROM keyframe_takes')] == [('prior', 1)]


@pytest.mark.parametrize('slot', ['google', 'remote_comfy'])
def test_local_fallback_is_one_explicit_source_bound_job(shot, image_job, monkeypatch, slot):
    from app.routes import jobs
    manager, job = image_job
    request = Mock()
    request.app.state.job_manager.enqueue_job = enqueue = AsyncMock(return_value=job)
    monkeypatch.setattr(jobs.auth, 'get_current_user', lambda _: {})
    body = jobs.QueueKeyframesRequest(mode='single', chunk_ids=['c'], model_id='flux2_dev', local_fallback=True)
    asyncio.run(jobs.queue_keyframe_jobs('p', body, request))
    payload = enqueue.await_args.kwargs['payload']
    assert payload['explicit_model'] and payload['local_fallback']
    job['payload_json'] = json.dumps(payload)
    with db.db_conn() as conn:
        conn.execute('UPDATE chunks SET params_json=?', (json.dumps({'video': {'ignore_source': True}}),))
    settings = {'routing': {'image_slot': slot}, 'hardware': {'remote_comfy_url': 'https://remote.invalid'}}
    monkeypatch.setattr(job_queue.frontier, 'get_frontier_settings', lambda: settings)
    provider = AsyncMock()
    monkeypatch.setattr(job_queue.frontier, 'run_frontier_image_edit', provider)
    client = Mock(input_dir=shot)
    client.is_remote.return_value = False
    client.is_local_or_lan.return_value = True
    client.stage_input_file_async = AsyncMock(return_value='staged')

    async def fetch(_, dest):
        Image.new('RGB', (120, 90)).save(dest)

    client.fetch_output_file_async = fetch
    factory = Mock(return_value=client)
    monkeypatch.setattr(job_queue, 'ComfyClient', factory)
    monkeypatch.setattr(manager, '_ensure_model_loaded', AsyncMock())
    generate = AsyncMock(return_value={'outputs': {'17': {'images': [{}]}}})
    monkeypatch.setattr(manager, '_queue_and_wait_with_oom_retry', generate)
    monkeypatch.setattr(job_queue.media, 'compute_edge_alignment_score', lambda *_: 0.2)
    builder = Mock(return_value={})
    monkeypatch.setattr(job_queue.workflows, 'build_flux2_edit_workflow', builder)
    asyncio.run(manager._run_keyframe_job(job))
    assert factory.call_args.args[0] != 'https://remote.invalid'
    assert not builder.call_args.kwargs['ignore_source']
    generate.assert_awaited_once()
    provider.assert_not_awaited()
    with db.db_conn() as conn:
        saved = conn.execute('SELECT * FROM keyframe_takes').fetchone()
        assert saved['model_id'] == 'flux2_dev'
        assert json.loads(saved['params_json'])['alignment_warning'] is True


def test_local_fallback_rejects_implicit_or_external_route():
    from app.routes import jobs
    for model in (None, 'frontier_openai_image'):
        with pytest.raises(ValidationError):
            jobs.QueueKeyframesRequest(mode='single', chunk_ids=['c'], model_id=model, local_fallback=True)


def test_local_fallback_rejects_remote_project_before_staging(shot, image_job, monkeypatch):
    manager, job = image_job
    job['payload_json'] = json.dumps({'explicit_model': True, 'local_fallback': True, 'model_id': 'flux2_dev'})
    with db.db_conn() as conn:
        conn.execute("UPDATE projects SET comfy_url='https://remote.invalid'")
    load = AsyncMock()
    monkeypatch.setattr(manager, '_ensure_model_loaded', load)
    with pytest.raises(ValueError, match='local ComfyUI'):
        asyncio.run(manager._run_keyframe_job(job))
    load.assert_not_awaited()


def test_inspector_receives_current_grid_after_legacy_split(shot):
    with db.db_conn() as conn:
        conn.execute("UPDATE chunks SET original_frame_count=10,wan_length=49,ltx_length=49")
    current = asyncio.run(chunks.list_chunks('p'))[0]
    assert (current['wan_length'], current['ltx_length']) == (13, 17)


def test_chunk_patch_requires_sections_and_merges_explicit_false(shot):
    for params in ({'reverse_pass': False}, {'video': True}, {'image': {}, 'h3_mode': 'ffp'}):
        with pytest.raises(ValidationError):
            chunks.ChunkUpdateRequest(params=params)
        with pytest.raises(ValidationError):
            chunks.ChunkBulkUpdateRequest(chunk_ids=['c'], patch={'params': params})

    first = {'video': {'seed': 7, 'reverse_pass': True}, 'image': {'seed': 12}}
    asyncio.run(chunks.update_chunk('c', chunks.ChunkUpdateRequest(params=first)))
    patch = {'video': {'reverse_pass': False, 'h3_mode': 'motion_transfer'}}
    result = asyncio.run(chunks.update_chunk('c', chunks.ChunkUpdateRequest(params=patch)))
    assert result['params'] == {'video': {'seed': 7, **patch['video']}, 'image': {'seed': 12}}
    assert asyncio.run(chunks.list_chunks('p'))[0]['params'] == result['params']


@pytest.fixture
def autopilot(shot, monkeypatch):
    manager = job_queue.JobManager(AsyncMock())
    monkeypatch.setattr(manager, '_mark_job', Mock())
    monkeypatch.setattr(manager, '_broadcast_job', AsyncMock())
    monkeypatch.setattr(manager, '_run_keyframe_job', AsyncMock())
    monkeypatch.setattr(job_queue.VisionClient, 'check_health', AsyncMock(return_value={'online': False}))
    monkeypatch.setattr(astra_client, 'check_astra_health', AsyncMock(return_value={'available': True}))
    monkeypatch.setattr(astra_client, 'build_qa_comparison_filmstrip', Mock())
    monkeypatch.setattr(job_queue.escalation_engine, 'evaluate_local_shot_qa',
                        Mock(return_value={'stage': 'keyframe', 'passed': True}))
    monkeypatch.setattr(job_queue.escalation_engine, 'create_shot_review_decision_card', Mock())
    clip = shot / 'clip.mp4'
    clip.touch()
    with db.db_conn() as conn:
        conn.execute('UPDATE chunks SET source_clip_av_path=?', (str(clip),))
        _add_video(conn, 1)
        # A different take's review may sort first, even immediately after writing this review.
        conn.execute("""INSERT INTO astra_reports (id,project_id,chunk_id,video_take_id,report_type,
                        payload_json,created_at) VALUES ('a','p','c','v1','output_qa',?,'9999')""",
                     (json.dumps({'overall_verdict': 'pass', 'quality_score': 10}),))

    async def render(_job):
        with db.db_conn() as conn:
            version = conn.execute('SELECT MAX(version)+1 FROM video_takes').fetchone()[0]
            conn.execute('UPDATE video_takes SET is_active=0')
            _add_video(conn, version)
            conn.execute('UPDATE video_takes SET file_path=? WHERE version=?', (str(clip), version))
        return f'v{version}'

    monkeypatch.setattr(manager, '_run_video_job', render)
    return manager


def _run(manager, profile='cinema_qa', retries=0):
    payload = {'chunk_ids': ['c'], 'quality_profile': profile, 'qa_pass_threshold': 8, 'auto_retry_limit': retries}
    asyncio.run(manager._run_autopilot_job({'project_id': 'p', 'id': 'j', 'payload_json': json.dumps(payload)}))
    return manager._mark_job.call_args.kwargs['stage_label']


@pytest.mark.parametrize('verdict,score,defects,expected', [
    ('pass', 8, [], 1), ('pass', 7, [], 0), ('needs_rerender', 9, [], 0),
    ('pass', 9, [{'severity': 'high'}], 0), ('pass', 79, [], 0),
])
def test_autopilot_checks_this_review_not_latest_chunk_report(autopilot, monkeypatch, verdict, score, defects, expected):
    report = {'overall_verdict': verdict, 'quality_score': score, 'defects': defects,
              'summary': 'current review', 'recommended_fix': {}}
    monkeypatch.setattr(astra_client, 'run_astra_json', AsyncMock(return_value=report))
    assert f'{expected}/1 passed' in _run(autopilot)
    assert job_queue.escalation_engine.create_shot_review_decision_card.call_count == 1 - expected


@pytest.mark.parametrize('invalid', [
    {'quality_score': None}, {'quality_score': True}, {'quality_score': 101},
    {'quality_score': float('nan')}, {'overall_verdict': 'maybe'}, {'defects': [None]},
    {'defects': [{'severity': 'unknown'}]},
])
def test_autopilot_no_fabricated_score(autopilot, monkeypatch, invalid):
    report = {'overall_verdict': 'pass', 'quality_score': 9, 'defects': [], **invalid}
    provider = AsyncMock(return_value=report)
    monkeypatch.setattr(astra_client, 'run_astra_json', provider)
    with pytest.raises(ValueError, match='QA'):
        _run(autopilot, retries=2)
    assert provider.await_count == 1


@pytest.mark.parametrize('second_verdict,passed', [('pass', 1), ('needs_rerender', 0)])
def test_retry_reviews_new_take_and_stops_at_cap(autopilot, monkeypatch, second_verdict, passed):
    provider = AsyncMock(side_effect=[
        {'overall_verdict': 'needs_rerender', 'quality_score': 6, 'defects': []},
        {'overall_verdict': second_verdict, 'quality_score': 9, 'defects': []},
    ])
    monkeypatch.setattr(astra_client, 'run_astra_json', provider)
    monkeypatch.setattr(autopilot, '_autopilot_apply_qa_fix', AsyncMock(return_value=('clip', [])))
    assert f'{passed}/1 passed, 1 auto-retried' in _run(autopilot, retries=1)
    with db.db_conn() as conn:
        reports = conn.execute("SELECT video_take_id, payload_json FROM astra_reports WHERE id!='a' ORDER BY video_take_id")
        assert [(r['video_take_id'], json.loads(r['payload_json'])['quality_score']) for r in reports] == [
            ('v2', 6), ('v3', 9),
        ]


def test_autopilot_stops_when_selection_changes_during_review(autopilot, monkeypatch):
    async def switch_take(**kwargs):
        with db.db_conn() as conn:
            conn.execute("UPDATE video_takes SET is_active = CASE WHEN id='v1' THEN 1 ELSE 0 END")
        return {'overall_verdict': 'pass', 'quality_score': 9, 'defects': []}

    monkeypatch.setattr(astra_client, 'run_astra_json', switch_take)
    with pytest.raises(RuntimeError, match='changed render take'):
        _run(autopilot, retries=1)


def test_autopilot_cannot_reuse_old_take_when_render_returns_nothing(autopilot, monkeypatch):
    monkeypatch.setattr(autopilot, '_run_video_job', AsyncMock(return_value=None))
    with pytest.raises(RuntimeError, match='take'):
        _run(autopilot, 'balanced')


def test_local_keyframe_grade_cannot_pass_a_video(autopilot):
    assert '0/1 passed' in _run(autopilot, 'balanced')


@pytest.mark.parametrize('switch_at', [1, 2])
def test_local_video_grade_stops_on_take_change(autopilot, monkeypatch, switch_at):
    reviews = []

    def review(conn, chunk_id, **kwargs):
        reviews.append(chunk_id)
        if len(reviews) == switch_at:
            conn.execute("UPDATE video_takes SET is_active = CASE WHEN id='v1' THEN 1 ELSE 0 END")
            return {'stage': 'video', 'passed': True}
        return {'stage': 'video', 'passed': False}

    monkeypatch.setattr(job_queue.escalation_engine, 'evaluate_local_shot_qa', review)
    with pytest.raises(RuntimeError, match='changed render take'):
        _run(autopilot, 'balanced', retries=1)
    assert len(reviews) == switch_at
    job_queue.escalation_engine.create_shot_review_decision_card.assert_not_called()


@pytest.mark.parametrize('reverse', [True, False])
def test_director_video_action_carries_explicit_direction_into_queue(shot, reverse):
    knobs = {'reverse_pass': reverse, 'h3_mode': 'motion_transfer'}
    action = {'id': 'a', 'type': 'queue_video', 'model_id': 'minimax_h3',
              'patch': {**knobs, 'continuity_mode': 'independent', 'canny_low': None}}
    with db.db_conn() as conn:
        conn.execute("""INSERT INTO director_chat_messages
                        (id,project_id,chunk_id,role,actions_json,created_at)
                        VALUES ('m','p','c','assistant',?,'now')""", (json.dumps([action]),))
    request = Mock()
    request.app.state.ws_hub = None
    enqueue = AsyncMock(return_value={'id': 'queued'})
    request.app.state.job_manager.enqueue_job = enqueue
    result = asyncio.run(director_chat.apply_director_chat_action('p', 'm', 'a', request))
    assert result['updated_chunk']['params']['video'] == knobs
    # Later inspector edits must not flip the explicit direction of a waiting action.
    assert enqueue.await_args.kwargs['payload']['params_override'] == knobs


@pytest.mark.parametrize('query,skill_id,rule', [
    ('short shot held pose', 'video_model_routing', '10–25'),
    ('title timing over a flash', 'layered_compositing', 'source-timed'),
    ('reverse chronology', 'keyframe_and_reverse_pass', 'direction'),
    ('hard-cut in title montage', 'shot_review', 'open_split_preview'),
    ('retry after QA', 'shot_review', 'jobs[].id'),
    ('CANNY_LOW', 'video_model_routing', '0.30/0.62'),
    ('look_ref_chunk_id', 'video_model_routing', 'color_match_enabled'),
    ('multi-reference composition', 'keyframe_and_reverse_pass', 'off-GPU'),
    ('sam3_prompt', 'layered_compositing', 'alpha'),
])
def test_explicit_intent_beats_workspace_noise(query, skill_id, rule):
    skills = loader.select_harness_skills(query, max_skills=1, context_text='G2 mask alpha logo vfx ltx23 motion')
    assert [s.id for s in skills] == [skill_id]
    assert rule in skills[0].body


def test_skill_limit_exclusions_and_substrings():
    assert loader.select_harness_skills('keyframe', max_skills=0) == []
    # 'render' must not match 'end', nor 'context' match 'text'.
    assert len(loader.select_harness_skills('render context dialogue episode', max_skills=3)) == 2
    assert 'series_distillation' not in {s.id for s in loader.select_harness_skills('distill lesson')}
    assert loader.select_harness_skills('distill lesson', exclude_ids=(), max_skills=1)[0].id == 'series_distillation'


def test_nle_missing_pinned_take_cannot_fall_back_to_source(shot, monkeypatch):
    source = shot / 'source.mp4'
    source.touch()
    with db.db_conn() as conn:
        conn.execute('UPDATE chunks SET source_clip_av_path=?', (str(source),))
        _add_video(conn, 1)  # The row exists but its file is offline.
    monkeypatch.setattr(nle, '_ensure_sequence', Mock(side_effect=AssertionError('wrong input accepted')))
    for take_id in ('missing', 'v1'):
        req = nle.NleExtractLayerRequest(chunk_id='c', video_take_id=take_id, mode='sam3_prompt')
        with pytest.raises(HTTPException) as error:
            asyncio.run(nle.extract_nle_transparent_layer('p', req))
        assert error.value.status_code == 404


def test_qa_uses_linked_not_current_keyframe(autopilot, shot, monkeypatch):
    with db.db_conn() as conn:
        for version in (1, 2):
            path = shot / f'kf{version}.png'
            Image.new('RGB', (10, 10)).save(path)
            conn.execute("""INSERT INTO keyframe_takes (id,chunk_id,version,file_path,is_active,created_at)
                            VALUES (?,'c',?,?,?,'now')""", (f'k{version}', version, str(path), version - 1))
        conn.execute("UPDATE video_takes SET keyframe_take_id='k1', file_path=?", (str(shot / 'clip.mp4'),))
    provider = AsyncMock(return_value={'overall_verdict': 'pass', 'quality_score': 8, 'defects': []})
    monkeypatch.setattr(astra_client, 'run_astra_json', provider)
    asyncio.run(autopilot._astra_diagnose_output({'id': 'j', 'project_id': 'p'},
                                                {'chunk_id': 'c', 'video_take_id': 'v1'}))
    assert provider.await_args.kwargs['image_paths'][1:] == [shot / 'kf1.png']


@pytest.mark.parametrize('override,chain', [({}, False), ({'force_standalone_kf': False}, True)])
def test_same_scene_resolves_settings_before_selecting_anchor(shot, monkeypatch, override, chain):
    frame = shot / 'anchor.png'
    frame.touch()
    with db.db_conn() as conn:
        conn.execute('UPDATE chunks SET params_json=?', (json.dumps({'video': {'force_standalone_kf': True}}),))
        conn.execute("""INSERT INTO chunks (id,project_id,chunk_index,scene_index,start_sec,end_sec,
                        duration_sec,original_frame_count,wan_length,ltx_length)
                        VALUES ('prev','p',0,2,0,1,1,16,17,17)""")
        conn.execute("""INSERT INTO video_takes (id,chunk_id,version,file_path,is_active,created_at)
                        VALUES ('prior','prev',1,?,1,'now')""", (str(frame),))
        conn.execute("""INSERT INTO keyframe_takes (id,chunk_id,version,file_path,is_active,created_at)
                        VALUES ('kf','c',1,?,1,'now')""", (str(frame),))
    extract = Mock(return_value=frame)
    monkeypatch.setattr(job_queue.media, 'extract_last_frame', extract)
    manager = job_queue.JobManager(AsyncMock())
    # Deliberately omit source media: stop after anchor resolution and before any GPU use.
    with pytest.raises(FileNotFoundError, match='Source chunk clip missing'):
        asyncio.run(manager._run_video_job({'project_id': 'p', 'chunk_id': 'c',
                                            'payload_json': json.dumps({'params_override': override})}))
    assert extract.called is chain


def test_sam_uses_configured_endpoint_for_blank_project_url(shot, monkeypatch):
    src = shot / 'source.mp4'
    src.touch()
    with db.db_conn() as conn:
        conn.execute("UPDATE projects SET comfy_url=''")
        conn.execute('UPDATE chunks SET source_clip_av_path=?', (str(src),))
    factory = Mock(side_effect=RuntimeError('stop before staging'))
    monkeypatch.setattr(comfy_client, 'ComfyClient', factory)
    req = nle.NleExtractLayerRequest(chunk_id='c', mode='sam3_prompt')
    with pytest.raises(RuntimeError, match='stop before staging'):
        asyncio.run(nle.extract_nle_transparent_layer('p', req))
    factory.assert_called_once_with(base_url=config.DEFAULT_COMFY_URL)


def test_comfy_client_is_local_or_lan():
    for ok_url in (
        'http://127.0.0.1:8188',
        'http://localhost:8188',
        'https://10.0.0.50:8189',
        'http://10.0.0.15:8188',
        'http://100.64.10.2:8188',
    ):
        assert comfy_client.ComfyClient(ok_url).is_local_or_lan() is True
    for bad_url in (
        'https://remote.invalid',
        'https://abc-8188.proxy.runpod.net',
        'https://8.8.8.8:8188',
    ):
        assert comfy_client.ComfyClient(bad_url).is_local_or_lan() is False


def test_local_fallback_allows_private_lan_comfy_over_http(shot, image_job, monkeypatch):
    manager, job = image_job
    job['payload_json'] = json.dumps({'explicit_model': True, 'local_fallback': True, 'model_id': 'flux2_dev'})
    with db.db_conn() as conn:
        conn.execute("UPDATE projects SET comfy_url='https://10.0.0.50:8189'")
    real_client = comfy_client.ComfyClient('https://10.0.0.50:8189', input_dir=shot / 'nonexistent_input')
    assert real_client.is_remote() is True
    assert real_client.is_local_or_lan() is True
    client = Mock(input_dir=shot / 'nonexistent_input')
    client.is_remote.return_value = True
    client.is_local_or_lan.return_value = True
    client.stage_input_file_async = AsyncMock(return_value='staged_lan')

    async def fetch(_, dest):
        Image.new('RGB', (120, 90)).save(dest)

    client.fetch_output_file_async = fetch
    monkeypatch.setattr(job_queue, 'ComfyClient', Mock(return_value=client))
    monkeypatch.setattr(manager, '_ensure_model_loaded', AsyncMock())
    generate = AsyncMock(return_value={'outputs': {'17': {'images': [{}]}}})
    monkeypatch.setattr(manager, '_queue_and_wait_with_oom_retry', generate)
    monkeypatch.setattr(job_queue.media, 'compute_edge_alignment_score', lambda *_: 0.9)
    monkeypatch.setattr(job_queue.workflows, 'build_flux2_edit_workflow', Mock(return_value={}))
    asyncio.run(manager._run_keyframe_job(job))
    generate.assert_awaited_once()
    with db.db_conn() as conn:
        saved = conn.execute('SELECT model_id, params_json FROM keyframe_takes').fetchone()
        assert saved['model_id'] == 'flux2_dev'
        assert json.loads(saved['params_json'])['local_fallback'] is True


def test_director_chat_legacy_analysis_hint_and_queue_analyze_action(shot, monkeypatch):
    with db.db_conn() as conn:
        conn.execute(
            """INSERT INTO chunk_analyses (id,project_id,chunk_id,status,scene_type,
               recommended_sheets_json,analyzed_at)
               VALUES ('a','p','c','completed','character_shot',?,'t')""",
            (json.dumps([{'form_id': 'frm_old', 'name': 'Legacy Hero', 'confidence': 0.95}]),),
        )
    chat = AsyncMock(return_value=(
        {'reply': 'Refresh analysis to attach anchor-bound sheets.',
         'actions': [{'id': 'act_1', 'type': 'queue_analyze', 'chunk_id': 'c', 'label': 'Refresh Analysis'}]},
        'local',
    ))
    monkeypatch.setattr(director_chat, '_run_local_vllm_director_chat', chat)
    monkeypatch.setattr(director_chat.auth, 'resolve_user_optional', lambda _: None)
    monkeypatch.setattr(director_chat.auth, 'get_current_user', lambda _: {'id': 'u', 'role': 'admin'})
    req = director_chat.DirectorChatSendRequest(message='Review', chunk_id='c', engine_mode='local')
    res = asyncio.run(director_chat.send_director_chat_message('p', req, None))
    assert 'LEGACY_ANALYSIS_STALE' in chat.await_args.kwargs['prompt']
    msg = res['assistant_message']
    assert len(msg['actions']) == 1 and msg['actions'][0]['type'] == 'queue_analyze'

    jm = job_queue.JobManager(AsyncMock())
    app_req = Mock()
    app_req.app.state.job_manager = jm
    app_req.app.state.ws_hub = AsyncMock()
    applied = asyncio.run(director_chat.apply_director_chat_action('p', msg['id'], 'act_1', app_req))
    assert applied['queued_jobs'][0]['job_type'] == 'analyze'
    assert applied['queued_jobs'][0]['chunk_id'] == 'c'
    assert 'act_1' in applied['message']['applied_action_ids']
