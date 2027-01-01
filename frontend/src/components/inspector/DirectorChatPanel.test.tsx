import { renderToStaticMarkup } from 'react-dom/server'
import { expect, it } from 'vitest'
import type { Project } from '../../types/videepo'
import { DirectorChatPanel, DirectorVisualBadge, requiresDirectApply } from './DirectorChatPanel'

it('offers both visual controls even for a typed chunk number without a selection', () => {
  const html = renderToStaticMarkup(<DirectorChatPanel project={{ id: 'p', name: 'Studio' } as Project} />)
  expect(html.match(/type="checkbox"[^>]*checked=""/g)).toHaveLength(2)
  expect(html).toContain('Style sheets')
})

it('describes actual attachments, not current toggles, and leaves legacy turns unmarked', () => {
  const full = renderToStaticMarkup(
    <DirectorVisualBadge visuals={['source', 'keyframe', 'clip_strip', 'sheet', 'sheet']} />,
  )
  expect(full).toContain('Source + KF + Clip Strip + 2 Style Sheets')
  expect(renderToStaticMarkup(<DirectorVisualBadge visuals={['sheet']} />)).toContain('1 Style Sheet<')
  expect(renderToStaticMarkup(<DirectorVisualBadge visuals={[]} />)).toContain('Text only')
  expect(renderToStaticMarkup(<DirectorVisualBadge visuals={null} />)).toBe('')
})

it('reserves fallback, split review, sheet redesign and private playbook writes for direct approval', () => {
  expect(requiresDirectApply({ type: 'queue_keyframe', local_fallback: true })).toBe(true)
  expect(requiresDirectApply({ type: 'save_series_lesson' })).toBe(true)
  expect(requiresDirectApply({ type: 'flag_split_review' })).toBe(true)
  expect(requiresDirectApply({ type: 'rebuild_character_sheet' })).toBe(true)
  expect(requiresDirectApply({ type: 'update_character_form' })).toBe(false)
  expect(requiresDirectApply({ type: 'update_character_transformation' })).toBe(false)
  expect(requiresDirectApply({ type: 'queue_video' })).toBe(false)
})
