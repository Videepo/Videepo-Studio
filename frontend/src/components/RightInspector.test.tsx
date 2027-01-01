import { renderToStaticMarkup } from 'react-dom/server'
import { expect, it, vi } from 'vitest'
import type { Chunk, Project, VideoModelId } from '../types/videepo'
import { RightInspector } from './RightInspector'

// The server renderer normally reads Zustand's empty initial snapshot.
vi.mock('../store/useVideepoStore', async (importOriginal) => {
  const store = await importOriginal<typeof import('../store/useVideepoStore')>()
  const state = store.useVideepoStore.getInitialState()
  const chunk = {
    id: 'c', chunk_index: 1, duration_sec: 1, original_frame_count: 16,
    params: { video: { reverse_pass: true } }, video_takes: [], keyframe_takes: [],
    character_sheet_ids: [], character_form_ids: [], analysis: { scene_type: 'empty_environment' },
  } as unknown as Chunk
  return {
    ...store,
    useVideepoStore: (select: (s: typeof state) => unknown) => select({
      ...state, advancedInspectorMode: true, chunks: [chunk],
      inspector: { kind: 'output_chunk', tab: 'clip', chunkId: chunk.id },
    }),
  }
})

it.each<VideoModelId>(['ltx23', 'wan22_vace', 'minimax_h3', 'cloud_gemini_omni'])(
  'exposes a persisted reverse setting only on supported engines: %s', (model) => {
    const project = { id: 'p', default_video_model: model } as Project
    const html = renderToStaticMarkup(<RightInspector project={project} />)
    const checked = html.match(/<input[^>]*checked=""[^>]*>Reverse Pass/g) ?? []
    expect(checked).toHaveLength(model === 'cloud_gemini_omni' ? 0 : 1)
    // Render sends the selected model explicitly even for empty landscapes.
    expect(html.includes('Auto → Local Flow-VFX')).toBe(false)
  },
)
