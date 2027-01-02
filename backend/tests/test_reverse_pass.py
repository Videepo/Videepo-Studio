"""Exercise the real queue, graphs, FFmpeg and SQLite; replace only inference/staging."""
import asyncio
import json
import shutil
import sys
import wave
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config, db, job_queue, media


def marker(index, *, anchor=False):
    # Eight high-contrast bars survive H.264 and scaling. The lower band identifies the KF.
    frame = np.zeros((64, 128, 3), dtype=np.uint8)
    for bit in range(8):
        if index & (1 << bit):
            frame[:48, bit*16:(bit+1)*16] = 255
    if anchor:
        frame[48:] = 255
    return frame


def number(frame):
    return sum(1 << bit for bit in range(8) if frame[24, bit*16+8, 0] > 128)


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.delenv('VIDEEPO_DATABASE_URL', raising=False)
    monkeypatch.setattr(config, 'DATABASE_URL', '')
    monkeypatch.setattr(config, 'DB_PATH', tmp_path / 'studio.db')
    db.init_db()
    with db.db_conn() as conn:
        conn.execute("""INSERT INTO projects (id,name,work_dir,width,height,effective_fps,created_at,updated_at,
                        pipeline_config_json) VALUES ('p','Studio',?,128,64,16,'now','now','{"smart_auto_rules":false}')""",
                     (str(tmp_path),))
    monkeypatch.setattr(job_queue.frontier, 'get_frontier_settings', dict)
    monkeypatch.setattr(job_queue.gpu_agent_client, 'is_configured', lambda: False)
    monkeypatch.setattr(media, 'compute_h3_dims', lambda *_: (128, 64))
    monkeypatch.setattr(media, 'compute_ltx_stage1_dims', lambda *_: (128, 64))
    client = Mock(input_dir=tmp_path)
    client.is_remote.return_value = False
    client.get_available_nodes = AsyncMock(return_value={
        'LoadAudio', 'LTXVAudioVAEEncode',
        'MiniMaxH3AddGuide', 'MiniMaxH3ReferenceToVideo', 'WanContextWindowsManual', 'LTXVContextWindows',
    })
    client.resolve_output_file.side_effect = Path

    def stage(src, rel):
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        shutil.copyfile(src, tmp_path / rel)
        return rel

    client.stage_input_file.side_effect = stage
    monkeypatch.setattr(job_queue, 'ComfyClient', lambda _: client)
    manager = job_queue.JobManager(AsyncMock())
    monkeypatch.setattr(manager, '_mark_job', Mock())
    monkeypatch.setattr(manager, '_broadcast_job', AsyncMock())
    monkeypatch.setattr(manager, '_ensure_model_loaded', AsyncMock())
    return manager


@pytest.mark.parametrize(('model', 'n', 'reverse', 'predecessor'), [
    ('minimax_h3', 16, True, False),
    ('minimax_h3', 16, True, True),
    ('minimax_h3', 22, True, False),
    ('minimax_h3', 22, True, True),
    ('minimax_h3', 23, True, False),
    ('minimax_h3', 146, True, False),
    ('minimax_h3', 146, True, True),
    ('minimax_h3', 90, True, False),
    ('minimax_h3', 183, False, False),
    ('ltx23', 10, True, False),
    ('ltx23', 17, True, False),
    ('ltx23', 17, False, False),
    ('ltx23', 146, True, False),
    ('wan22_vace', 10, True, False),
    ('wan22_vace', 146, True, False),
    ('wan22_vace', 17, True, False),
])
def test_queue_frame_order(studio, tmp_path, monkeypatch, model, n, reverse, predecessor):
    source = tmp_path / 'src.mp4'
    media.write_frames_mp4([marker(i) for i in range(n)], source, fps=16)
    anchor = tmp_path / 'anchor.png'
    offset = n-1 if reverse else 0
    Image.fromarray(marker(offset, anchor=True)).save(anchor)
    flf = model == 'wan22_vace' and n == 17
    h3_end_asset = model == 'minimax_h3' and n in (22, 23)
    inherit_h3 = h3_end_asset and predecessor
    prior_cloud = n == 16 and predecessor
    audio = model == 'ltx23' and n == 10
    dual_anchor = model == 'ltx23' and n == 17
    sizes = {'minimax_h3': media.next_h3_17n_plus_5(n), 'wan22_vace': media.next_wan_4n_plus_1(n),
             'ltx23': media.next_ltx_8n_plus_1(n)}
    with db.db_conn() as conn:
        if n == 146 and not predecessor:
            conn.execute("UPDATE projects SET pipeline_config_json='{}'")
        conn.execute("""INSERT INTO chunks (id,project_id,chunk_index,scene_index,sub_chunk_index,continuity_mode,
                        start_sec,end_sec,duration_sec,original_frame_count,wan_length,ltx_length,source_clip_raw_path,
                        keyframe_frame_offset) VALUES ('c','p',1,2,1,'chain',0,?,?,?,?,?,?,?)""",
                     (n/16, n/16, n, sizes['wan22_vace'], sizes['ltx23'], str(source), offset))
        conn.execute("""INSERT INTO keyframe_takes (id,chunk_id,version,file_path,is_active,created_at)
                        VALUES ('kf','c',1,?,1,'now')""", (str(anchor),))
        if n == 10:
            # Older manual splits can retain the parent shot's padded lengths.
            conn.execute("UPDATE chunks SET wan_length=49, ltx_length=49 WHERE id='c'")
        if flf or h3_end_asset:
            end = tmp_path / 'end.png'
            anchor.rename(end)
            Image.fromarray(marker(0)).save(anchor)
            conn.execute("""INSERT INTO assets (id,project_id,kind,name,file_path,created_at)
                            VALUES ('end','p','flf2v_end','end',?,'now')""", (str(end),))
            conn.execute("UPDATE chunks SET flf2v_end_asset_id='end',keyframe_frame_offset=0")
            if h3_end_asset and n == 23:
                conn.execute('UPDATE keyframe_takes SET is_active=0')
        if audio:
            tone = tmp_path / 'conditioning.wav'
            with wave.open(str(tone), 'wb') as wav:
                wav.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
                wav.writeframes((8000*np.sin(np.arange(3000*n)*0.1)).astype('<i2').tobytes())
            conn.execute('UPDATE chunks SET source_clip_av_path=?', (str(tone),))
        if predecessor:
            prior = tmp_path / 'prior.mp4'
            media.write_frames_mp4([marker(240)] * 5, prior, fps=16)
            conn.execute("""INSERT INTO chunks (id,project_id,chunk_index,scene_index,start_sec,end_sec,
                            duration_sec,original_frame_count,wan_length,ltx_length)
                            VALUES ('prev','p',0,2,0,1,1,5,5,9)""")
            conn.execute("""INSERT INTO video_takes (id,chunk_id,version,file_path,is_active,created_at)
                            VALUES ('prior','prev',1,?,1,'now')""", (str(prior),))
            if inherit_h3:
                conn.execute("UPDATE projects SET pipeline_config_json='{}',default_video_model='cloud_gemini_omni'")
                conn.execute("UPDATE video_takes SET model_id='minimax_h3' WHERE id='prior'")
            if prior_cloud:
                conn.execute("UPDATE projects SET pipeline_config_json='{}',default_video_model='minimax_h3'")
                conn.execute("UPDATE video_takes SET model_id='cloud_gemini_omni' WHERE id='prior'")
            if inherit_h3 or prior_cloud:
                monkeypatch.setattr(job_queue.frontier, 'run_cloud_video_slot',
                                    AsyncMock(side_effect=AssertionError('unexpected cloud routing')))
                monkeypatch.setattr(media, 'color_match_frames', lambda frames, *a, **kw: frames)

    async def infer(client, graph, *_args, **_kwargs):
        nodes = {node['class_type'] for node in graph.values()}
        if dual_anchor:
            tail = 0 if reverse else n - 1
            if 'SaveImage' in nodes:
                with Image.open(tmp_path / graph['4']['inputs']['image']) as im:
                    assert number(np.array(im)) == tail
                return {'outputs': {'17': {'images': [source]}}}
            assert graph['82']['inputs']['frame_idx'] == n - 1
            with Image.open(tmp_path / graph['80']['inputs']['image']) as im:
                assert number(np.array(im)) == tail
        if audio:
            with wave.open(str(tmp_path / graph['17a']['inputs']['audio']), 'rb') as wav:
                samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2')
            assert max(abs(samples[:6000])) > 100
            assert not samples[-6000:].any()
        if model == 'minimax_h3':
            assert graph['12']['inputs']['length'] == graph['20']['inputs']['length'] == sizes[model]
            if '15_0' not in graph:  # Optional LMS must receive the still-reversed padded result.
                assert n == 90
                repair = tmp_path / graph['10']['inputs']['file']
                assert [number(f) for f in media.extract_frames_rgb(repair)] == list(reversed(range(n)))
                return {'outputs': {'30': {'videos': [str(repair)]}}}
        elif n == 146:
            assert ('LTXVContextWindows' if model == 'ltx23' else 'WanContextWindowsManual') in nodes
        if model != 'minimax_h3':
            lengths = {node['inputs']['length'] for node in graph.values()
                       if node['class_type'] in ('EmptyLTXVLatentVideo', 'WanVaceToVideo')}
            assert lengths == {sizes[model]}
        video, ref, save = {'minimax_h3': ('10', '15_0', '30'), 'ltx23': ('9', '12', '42'),
                            'wan22_vace': ('1', '2', '19')}[model]
        ids = list(reversed(range(n))) if reverse else list(range(n))
        if flf:
            assert 'LoadVideo' not in nodes
            with Image.open(tmp_path / graph['2']['inputs']['image']) as tail:
                assert number(np.asarray(tail)) == 0
            ref = '1'
            frames = [marker(i) for i in ids]
        else:
            frames = media.extract_frames_rgb(tmp_path / graph[video]['inputs']['file'])
            assert media.probe_video(tmp_path / graph[video]['inputs']['file'])['fps'] == (
                24 if model == 'minimax_h3' else 16
            )
        assert [number(f) for f in frames] == ids + [ids[-1]] * (sizes[model] - n)
        with Image.open(tmp_path / graph[ref]['inputs']['image']) as image:
            frames[0] = np.array(image.convert('RGB'))
        assert number(frames[0]) == offset
        if model == 'minimax_h3' and reverse:
            assert 'reverse chronological order' in graph['20']['inputs']['prompt']
            guide = graph[graph['21']['inputs']['image'][0]]
            assert guide['class_type'] == 'ImageBatch'
            assert graph[guide['inputs']['image1'][0]]['inputs']['image'] == [ref, 0]
            assert graph[guide['inputs']['image2'][0]]['inputs'] == {
                'image': ['12', 0], 'batch_index': 1, 'length': sizes[model]-1,
            }
        # Simulate a faithful model with distinct junk in every generated padding slot.
        frames[n:] = [marker(250)] * (sizes[model] - n)
        raw = tmp_path / 'raw.mp4'
        media.write_frames_mp4(frames, raw, fps=24 if model == 'minimax_h3' else 16)
        return {'outputs': {save: {'videos': [str(raw)]}}}

    monkeypatch.setattr(studio, '_queue_and_wait_with_oom_retry', infer)
    auto = AsyncMock(return_value={})
    if dual_anchor:
        async def fetch(_, dst):
            Image.fromarray(marker(0 if reverse else n - 1)).save(dst)

        job_queue.ComfyClient('').fetch_output_file_async = fetch
        monkeypatch.setattr(media, 'compute_edge_alignment_score', lambda *_: 1.0)
    else:
        monkeypatch.setattr(studio, '_ensure_chained_anchor_keyframes', auto)
    params = {'h3_mode': 'motion_transfer', 'reverse_pass': reverse, 'deflicker': predecessor,
              'lms_repair_pass': n == 90,
              'stabilize_exposure': False, 'control_mode': 'canny', 'use_default_quality_loras': False}
    if dual_anchor:
        params['anchor_mode'] = 'start_end'
    payload = {'model_id': model, 'explicit_model': True, 'params_override': params}
    if inherit_h3:
        payload.update(model_id='cloud_gemini_omni', explicit_model=False)
    if prior_cloud:
        payload.update(explicit_model=False)
    take = asyncio.run(studio._run_video_job({'id': 'j', 'project_id': 'p', 'chunk_id': 'c',
                                             'payload_json': json.dumps(payload)}))
    with db.db_conn() as conn:
        row = conn.execute('SELECT * FROM video_takes WHERE id=?', (take,)).fetchone()
    rendered = Path(row['file_path'])
    result = media.extract_frames_rgb(rendered)
    assert [number(f) for f in result] == list(range(n))
    assert [i for i, f in enumerate(result) if f[56, 8, 0] > 128] == [offset]
    assert media.probe_video(rendered)['fps'] == 16
    # H3 uses only the pinned end image; Wan FLF uses both images.
    assert row['keyframe_take_id'] == (None if h3_end_asset else 'kf')
    used = json.loads(row['params_json'])
    if h3_end_asset:
        assert used['flf2v_end_asset_id'] == 'end'
    assert used['reverse_pass'] is reverse
    if predecessor:
        assert used['deflicker'] is True
    if model == 'wan22_vace' and not flf:
        assert used['pin_frame0'] is True
    assert not list(tmp_path.rglob('*_restored.mp4'))
    auto.assert_not_awaited()


@pytest.mark.parametrize('missing', ['inactive', 'offline', 'pinned'])
def test_reverse_cannot_borrow_a_start_pose_for_a_missing_end(studio, tmp_path, monkeypatch, missing):
    start = tmp_path / 'start.png'
    Image.fromarray(marker(0)).save(start)
    source = tmp_path / 'src.mp4'
    media.write_frames_mp4([marker(i) for i in range(16)], source, fps=16)
    with db.db_conn() as conn:
        conn.execute("""INSERT INTO chunks (id,project_id,chunk_index,scene_index,sub_chunk_index,start_sec,
                        end_sec,duration_sec,original_frame_count,wan_length,ltx_length,continuity_mode)
                        VALUES ('prev','p',0,2,0,0,1,1,16,17,17,'chain'),
                               ('c','p',1,2,1,1,2,1,16,17,17,'chain')""")
        conn.execute("""INSERT INTO video_takes (id,chunk_id,version,file_path,is_active,created_at)
                        VALUES ('v','prev',1,?,1,'now')""", (str(start),))
        conn.execute("""INSERT INTO keyframe_takes (id,chunk_id,version,file_path,is_active,created_at)
                        VALUES ('kf','c',1,?,?,'now')""",
                     (str(start) if missing != 'offline' else 'offline.png', int(missing != 'inactive')))
        if missing == 'pinned':
            conn.execute("""INSERT INTO assets (id,project_id,kind,name,file_path,created_at)
                            VALUES ('end','p','flf2v_end','end','offline.png','now')""")
            conn.execute("UPDATE chunks SET flf2v_end_asset_id='end' WHERE id='c'")
        conn.execute("UPDATE chunks SET source_clip_raw_path=? WHERE id='c'", (str(source),))
    extract = Mock(return_value=start)
    monkeypatch.setattr(media, 'extract_last_frame', extract)
    monkeypatch.setattr(studio, '_queue_and_wait_with_oom_retry', AsyncMock(side_effect=AssertionError('submitted')))
    payload = {'model_id': 'minimax_h3', 'params_override': {'reverse_pass': True}}
    with pytest.raises(ValueError, match='end anchor'):
        asyncio.run(studio._run_video_job({'id': 'j', 'project_id': 'p', 'chunk_id': 'c',
                                           'payload_json': json.dumps(payload)}))
    extract.assert_not_called()
    studio._ensure_model_loaded.assert_not_awaited()


def test_h3_short_source_rejected_before_caching(tmp_path):
    source = tmp_path / 'short.mp4'
    media.write_frames_mp4([marker(i) for i in range(8)], source, fps=16)
    dst = tmp_path / 'guide.mp4'
    with pytest.raises(RuntimeError, match='frame count'):
        media.prepare_h3_padded_clip(source, dst, 128, 64, 10)
    assert not dst.exists()


@pytest.mark.parametrize('stabilize', [False, True])
def test_indexed_mux_keeps_terminal_frame_when_episode_audio_ends_early(tmp_path, stabilize):
    model, episode, dst = (tmp_path / name for name in ('model.mp4', 'episode.wav', 'out.mp4'))
    media.write_frames_mp4([marker(i) for i in range(22)], model, fps=24)
    with wave.open(str(episode), 'wb') as wav:
        wav.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
        wav.writeframes(bytes(2 * 48000))  # audio ends six frames before the picture
    media.finalize_rendered_chunk(model, episode, 0, 22/16, 22, 128, 64, 16, dst,
                                  stabilize_exposure=stabilize, frame_indexed=True)
    assert media.has_audio_stream(dst)
    assert [number(f) for f in media.extract_frames_rgb(dst)] == list(range(22))


def test_indexed_mux_rejects_short_model_output(tmp_path):
    model, dst = tmp_path / 'model.mp4', tmp_path / 'out.mp4'
    media.write_frames_mp4([marker(i) for i in range(15)], model, fps=24)
    with pytest.raises(RuntimeError, match='frame count'):
        media.finalize_rendered_chunk(model, None, 0, 1, 16, 128, 64, 16, dst, frame_indexed=True)
    assert not dst.exists()
    assert not dst.with_suffix('.tmp.mp4').exists()


@pytest.mark.parametrize('fps', [16, 24, 30])
def test_h3_frame_clock_round_trip_across_guide_length(tmp_path, fps):
    # Exactly on, then one frame beyond, a 17*k+5 boundary. A longer input
    # must be trimmed before reversal, not allowed to shift the end anchor.
    source, guide, out = (tmp_path / name for name in ('source.mp4', 'guide.mp4', 'out.mp4'))
    media.write_frames_mp4([marker(i) for i in range(92)], source, fps)
    for n in (90, 91):
        media.prepare_h3_padded_clip(source, guide, 128, 64, n, reverse=True)
        media.write_frame_grid(guide, out, n, fps, reverse=True)
        assert [number(f) for f in media.extract_frames_rgb(out)] == list(range(n))
        assert media.probe_video(out)['fps'] == fps
