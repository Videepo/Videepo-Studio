import { describe, expect, it } from 'vitest'
import { getNextAlternateLookName } from './videepo'

describe('getNextAlternateLookName', () => {
  it('defaults to Alternate (1) when a character only has Primary', () => {
    expect(getNextAlternateLookName([])).toBe('Alternate (1)')
    expect(getNextAlternateLookName([{ name: 'Primary', form_type: 'primary' }])).toBe('Alternate (1)')
  })

  it('increments numbered alternates sequentially and respects customized alternate names', () => {
    expect(
      getNextAlternateLookName([
        { name: 'Primary', form_type: 'primary' },
        { name: 'Alternate (1)', form_type: 'alternate' },
      ]),
    ).toBe('Alternate (2)')

    expect(
      getNextAlternateLookName([
        { name: 'Primary', form_type: 'primary' },
        { name: 'Winter Coat', form_type: 'alternate' },
        { name: 'Alternate (2)', form_type: 'alternate' },
      ]),
    ).toBe('Alternate (3)')
  })

  it('ignores accessory items when numbering character looks', () => {
    expect(
      getNextAlternateLookName([
        { name: 'Primary', form_type: 'primary' },
        { name: 'Grappling Hook', form_type: 'accessory' },
      ]),
    ).toBe('Alternate (1)')
  })
})
