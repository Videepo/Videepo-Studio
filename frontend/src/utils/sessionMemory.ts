import type { InspectorTarget } from '../types/videepo'

export interface SavedProjectNavState {
  selectedChunkIds?: string[]
  inspector?: InspectorTarget
  scrollLeft?: number
  playheadSec?: number
  mobileChunkIndex?: number
  mobileFilter?: 'all' | 'rendered' | 'needs_fix' | 'running'
}

const LAST_PROJECT_KEY = 'videepo_last_project_id'
const PROJ_PREFIX = 'videepo_proj_nav_'

export function readLastProjectId(): string | null {
  try {
    return localStorage.getItem(LAST_PROJECT_KEY) || null
  } catch {
    return null
  }
}

export function writeLastProjectId(projectId: string | null): void {
  try {
    if (projectId) localStorage.setItem(LAST_PROJECT_KEY, projectId)
    else localStorage.removeItem(LAST_PROJECT_KEY)
  } catch {
    // ignore storage quota / private mode
  }
}

export function readProjectNavState(projectId: string): SavedProjectNavState {
  try {
    const raw = localStorage.getItem(`${PROJ_PREFIX}${projectId}`)
    if (!raw) return {}
    const parsed = JSON.parse(raw)
    return parsed && typeof parsed === 'object' ? parsed : {}
  } catch {
    return {}
  }
}

export function patchProjectNavState(projectId: string, patch: Partial<SavedProjectNavState>): void {
  if (!projectId) return
  try {
    const cur = readProjectNavState(projectId)
    localStorage.setItem(`${PROJ_PREFIX}${projectId}`, JSON.stringify({ ...cur, ...patch }))
  } catch {
    // ignore
  }
}
