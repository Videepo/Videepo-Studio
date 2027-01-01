import { useState } from 'react'
import {
  Box,
  Building2,
  Check,
  ChevronDown,
  ChevronRight,
  Combine,
  Cpu,
  FolderKanban,
  Image as ImageIcon,
  Layers,
  Loader2,
  Palette,
  Pencil,
  Plus,
  Radar,
  Rocket,
  ScanFace,
  Shield,
  Sliders,
  Sparkles,
  Square,
  Swords,
  Trash2,
  Users,
  Wand2,
} from 'lucide-react'
import { api, mediaUrl } from '../api/client'
import { useVideepoStore } from '../store/useVideepoStore'
import {
  getNextAlternateLookName,
  type Character,
  type CharacterForm,
  type CharacterFormType,
  type EntityCategory,
} from '../types/videepo'

const CATEGORY_META: {
  id: EntityCategory
  label: string
  defaultFormName: string
  defaultFormType: CharacterFormType
}[] = [
  { id: 'character', label: 'Characters', defaultFormName: 'Primary', defaultFormType: 'primary' },
  { id: 'ship', label: 'Ships', defaultFormName: 'Primary', defaultFormType: 'primary' },
  { id: 'base', label: 'Bases & Sets', defaultFormName: 'Primary', defaultFormType: 'primary' },
  { id: 'prop', label: 'Props & Gear', defaultFormName: 'Primary', defaultFormType: 'accessory' },
]

export function LeftSidebar() {
  const projects = useVideepoStore((s) => s.projects)
  const activeProjectId = useVideepoStore((s) => s.activeProjectId)
  const assets = useVideepoStore((s) => s.assets)
  const characterBible = useVideepoStore((s) => s.characterBible)
  const sightings = useVideepoStore((s) => s.sightings)
  const jobs = useVideepoStore((s) => s.jobs)
  const presets = useVideepoStore((s) => s.presets)
  const inspector = useVideepoStore((s) => s.inspector)

  const selectProject = useVideepoStore((s) => s.selectProject)
  const setShowNewProjectModal = useVideepoStore((s) => s.setShowNewProjectModal)
  const openAssetModal = useVideepoStore((s) => s.openAssetModal)
  const setInspector = useVideepoStore((s) => s.setInspector)
  const setShowTriageModal = useVideepoStore((s) => s.setShowTriageModal)
  const setShowCharacterMergeModal = useVideepoStore((s) => s.setShowCharacterMergeModal)
  const setSheetStudioFormId = useVideepoStore((s) => s.setSheetStudioFormId)
  const refreshCharacters = useVideepoStore((s) => s.refreshCharacters)
  const bootstrap = useVideepoStore((s) => s.bootstrap)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const [openSections, setOpenSections] = useState({
    projects: true,
    characters: true,
    vault: false,
    assets: true,
    presets: false,
  })
  const [openCategories, setOpenCategories] = useState<Record<EntityCategory, boolean>>({
    character: true,
    ship: true,
    base: true,
    prop: true,
  })
  const [showAddChar, setShowAddChar] = useState(false)
  const [newCharCategory, setNewCharCategory] = useState<EntityCategory>('character')
  const [newCharName, setNewCharName] = useState('')
  const [newCharFaction, setNewCharFaction] = useState('')
  const [newCharFormName, setNewCharFormName] = useState('Primary')
  const [newCharFormType, setNewCharFormType] = useState<CharacterFormType>('primary')
  const [creatingChar, setCreatingChar] = useState(false)

  const [showNewStyle, setShowNewStyle] = useState(false)
  const [stylePopoverTab, setStylePopoverTab] = useState<'presets' | 'custom'>('presets')
  const [newStyleName, setNewStyleName] = useState('')
  const [newStylePrefix, setNewStylePrefix] = useState('')
  const [creatingStyle, setCreatingStyle] = useState(false)
  const [seedingPresetKey, setSeedingPresetKey] = useState<string | null>(null)
  const [scoutingBusy, setScoutingBusy] = useState(false)

  const [addingFormForCharId, setAddingFormForCharId] = useState<string | null>(null)
  const [newSubFormName, setNewSubFormName] = useState('')
  const [newSubFormType, setNewSubFormType] = useState<CharacterFormType>('alternate')
  const [renamingCharId, setRenamingCharId] = useState<string | null>(null)
  const [renameCharVal, setRenameCharVal] = useState('')

  const duplicateGroupsCount = characterBible?.duplicate_groups_count ?? 0
  const styleProfiles = characterBible?.style_profiles || []
  const builtinStylePresets = characterBible?.builtin_style_presets || []
  const activeStyleProfileId = characterBible?.active_style_profile_id || ''
  const activeStyleProfile = styleProfiles.find((x) => x.id === activeStyleProfileId) || null
  const existingPresetKeys = new Set(styleProfiles.map((sp) => sp.preset_key).filter(Boolean) as string[])
  const missingPresets = builtinStylePresets.filter((p) => !existingPresetKeys.has(p.preset_key))
  const scoutJobs = jobs.filter((j) => j.job_type === 'scout_shots')
  const activeScoutJob = scoutJobs.find((j) => j.status === 'running' || j.status === 'queued')
  const latestScoutJob = activeScoutJob || scoutJobs[0] || null

  const toggle = (key: keyof typeof openSections) =>
    setOpenSections((s) => ({ ...s, [key]: !s[key] }))
  const toggleCategory = (cat: EntityCategory) =>
    setOpenCategories((s) => ({ ...s, [cat]: !s[cat] }))

  const allCharacters = characterBible?.characters || []
  const activeCastChars = allCharacters.filter((c) => c.has_active_cast_form || c.forms.length === 0)
  const vaultOnlyChars = allCharacters.filter((c) => !c.has_active_cast_form && c.forms.length > 0)
  const unreviewedCount =
    sightings?.counts?.total_unreviewed ?? characterBible?.unreviewed_sightings_count ?? 0

  const otherAssets = assets.filter((a) => a.kind !== 'character_sheet')

  const handleActivateStyleProfile = async (profileId: string) => {
    if (!activeProjectId || !profileId) return
    try {
      await api.activateStyleProfile(activeProjectId, profileId)
      await refreshCharacters()
      const sp = styleProfiles.find((x) => x.id === profileId)
      pushToast('success', `Active Target Art Style: ${sp?.name || profileId}`)
    } catch (err: any) {
      pushToast('error', err.message || 'Failed to switch Target Art Style')
    }
  }

  const handleCreateStyleProfile = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!activeProjectId || !newStyleName.trim()) return
    setCreatingStyle(true)
    try {
      await api.createStyleProfile(activeProjectId, {
        name: newStyleName.trim(),
        prompt_prefix: newStylePrefix.trim(),
        activate: true,
      })
      await refreshCharacters()
      pushToast('success', `Created & activated Target Art Style "${newStyleName.trim()}"`)
      setNewStyleName('')
      setNewStylePrefix('')
      setShowNewStyle(false)
    } catch (err: any) {
      pushToast('error', err.message || 'Failed to create Target Art Style')
    } finally {
      setCreatingStyle(false)
    }
  }

  const handleSeedPreset = async (presetKey: string, activate: boolean) => {
    if (!activeProjectId) return
    setSeedingPresetKey(presetKey)
    try {
      const res = await api.seedStylePresets(activeProjectId, {
        preset_keys: [presetKey],
        activate_last: activate,
      })
      await refreshCharacters()
      const preset = builtinStylePresets.find((p) => p.preset_key === presetKey)
      pushToast(
        'success',
        activate
          ? `Added & activated "${preset?.name || presetKey}"`
          : `Added "${preset?.name || presetKey}" (${res.created_count} new)`,
      )
    } catch (err: any) {
      pushToast('error', err.message || 'Failed to add style preset')
    } finally {
      setSeedingPresetKey(null)
    }
  }

  const handleSeedAllPresets = async () => {
    if (!activeProjectId || missingPresets.length === 0) return
    setSeedingPresetKey('__all__')
    try {
      const res = await api.seedStylePresets(activeProjectId, {
        preset_keys: missingPresets.map((p) => p.preset_key),
        activate_last: false,
      })
      await refreshCharacters()
      pushToast('success', `Added ${res.created_count} art style preset(s) to this series`)
    } catch (err: any) {
      pushToast('error', err.message || 'Failed to add style presets')
    } finally {
      setSeedingPresetKey(null)
    }
  }

  const handleQueueAutoScout = async () => {
    if (!activeProjectId) return
    setScoutingBusy(true)
    try {
      await api.scoutSourceShots(activeProjectId, {
        auto_fill_threshold: 0.85,
        triage_min_threshold: 0.45,
        auto_stitch_source_sheets: true,
      })
      pushToast('info', 'Queued Auto-Scout Source Shots (auto-fills >=85%, sends uncertain to Triage)')
    } catch (err: any) {
      pushToast('error', err.message || 'Failed to start Auto-Scout')
    } finally {
      setScoutingBusy(false)
    }
  }

  const handleDeleteProject = async (e: React.MouseEvent, projectId: string, name: string) => {
    e.stopPropagation()
    if (!window.confirm(`Delete project "${name}"? Managed workspace files inside Videepo will be removed.`)) {
      return
    }
    try {
      await api.deleteProject(projectId)
      pushToast('info', `Deleted project "${name}"`)
      await bootstrap()
    } catch (err: any) {
      pushToast('error', `Failed to delete project: ${err.message}`)
    }
  }

  const handleCreateCharacter = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!activeProjectId || !newCharName.trim()) return
    setCreatingChar(true)
    try {
      const catMeta = CATEGORY_META.find((c) => c.id === newCharCategory) || CATEGORY_META[0]
      const res = await api.createCharacter(activeProjectId, {
        name: newCharName.trim(),
        entity_category: newCharCategory,
        faction: newCharFaction.trim(),
        initial_form_name: newCharFormName.trim() || catMeta.defaultFormName,
        initial_form_type: newCharFormType,
        add_to_active_cast: true,
      })
      await refreshCharacters()
      setNewCharName('')
      setNewCharFaction('')
      setNewCharFormName(catMeta.defaultFormName)
      setShowAddChar(false)
      if (res.form_id) {
        setInspector({ kind: 'character_form', formId: res.form_id })
      }
      pushToast('success', `Created ${newCharCategory} "${newCharName.trim()}"`)
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setCreatingChar(false)
    }
  }

  const handleCreateSubForm = async (e: React.FormEvent, charId: string) => {
    e.preventDefault()
    if (!activeProjectId || !newSubFormName.trim()) return
    try {
      const created = await api.createCharacterForm(
        charId,
        {
          name: newSubFormName.trim(),
          form_type: newSubFormType,
          add_to_active_cast: true,
        },
        activeProjectId,
      )
      await refreshCharacters()
      setAddingFormForCharId(null)
      setNewSubFormName('')
      setInspector({ kind: 'character_form', formId: created.id })
      pushToast('success', `Added form "${created.name}"`)
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const renderFormRow = (char: Character, form: CharacterForm) => {
    const selected = inspector.kind === 'character_form' && inspector.formId === form.id
    const thumbMedia = form.primary_target_media || form.primary_source_media
    const isAccessory = form.form_type === 'accessory'
    const hasLora = Boolean(form.lora_flux_name || form.lora_video_name)

    return (
      <div
        key={form.id}
        draggable
        onDragStart={(e) => {
          e.dataTransfer.setData('application/x-videepo-form-id', form.id)
          e.dataTransfer.effectAllowed = 'copy'
        }}
        onClick={() => setInspector({ kind: 'character_form', formId: form.id })}
        title={`Click to inspect ${char.name} (${form.name}) or drag onto any Swimlane 3 card`}
        className={`group flex items-center gap-2 p-1.5 rounded-md cursor-grab active:cursor-grabbing transition-colors border ${
          selected
            ? 'bg-violet-500/18 border-violet-500/50'
            : 'bg-[#151928] border-[#22283f] hover:border-[#39456b]'
        }`}
      >
        {thumbMedia ? (
          <img
            src={mediaUrl.characterMedia(thumbMedia.id)}
            alt={form.name}
            loading="lazy"
            className="w-9 h-9 rounded object-cover bg-black shrink-0 border border-[#2a314a]"
          />
        ) : (
          <div className="w-9 h-9 rounded bg-[#0c0f18] border border-dashed border-[#2f3856] shrink-0 flex items-center justify-center text-slate-500">
            {isAccessory ? <Swords className="w-3.5 h-3.5 text-amber-400/70" /> : <Users className="w-3.5 h-3.5" />}
          </div>
        )}
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-1">
            <span className="text-[11px] font-medium text-slate-100 truncate">{form.name}</span>
            {isAccessory && (
              <span className="text-[8px] px-1 py-0.2 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30 shrink-0">
                Gear
              </span>
            )}
            {hasLora && (
              <span
                title="LoRA bound"
                className="text-[8px] px-1 py-0.2 rounded bg-amber-500/20 text-amber-200 border border-amber-500/35 shrink-0 flex items-center gap-0.5"
              >
                <Cpu className="w-2.5 h-2.5" />
                LoRA
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5 text-[9px] text-slate-400 mt-0.5 flex-wrap">
            <span className={form.source_media.length > 0 ? 'text-cyan-300/90' : 'text-slate-500'}>
              Src {form.source_media.length}
            </span>
            {form.source_coverage && (
              <span
                title={`Source angles covered: ${form.source_coverage.covered_angles.join(', ') || 'none'} | Missing: ${form.source_coverage.missing_angles.join(', ') || 'none'}`}
                className={`px-1 rounded font-mono ${
                  form.source_coverage.covered_count >= form.source_coverage.required_count
                    ? 'bg-emerald-500/20 text-emerald-300'
                    : 'bg-cyan-500/15 text-cyan-200/85'
                }`}
              >
                {form.source_coverage.covered_count}/{form.source_coverage.required_count}
              </span>
            )}
            <span>·</span>
            <span className={form.target_media.length > 0 ? 'text-violet-300/90' : 'text-slate-500'}>
              Tgt {form.target_media.length}
            </span>
            {form.chunk_count > 0 && (
              <>
                <span>·</span>
                <span className="text-emerald-300/80">{form.chunk_count}c</span>
              </>
            )}
          </div>
        </div>
        <div className="flex flex-col gap-0.5 opacity-0 group-hover:opacity-100 transition-opacity shrink-0">
          <button
            onClick={(e) => {
              e.stopPropagation()
              setSheetStudioFormId(form.id)
            }}
            title="Open Local Sheet Studio"
            className="p-0.5 rounded bg-violet-500/20 hover:bg-violet-500/40 text-violet-200 cursor-pointer"
          >
            <Wand2 className="w-2.5 h-2.5" />
          </button>
          <button
            onClick={async (e) => {
              e.stopPropagation()
              if (!activeProjectId) return
              await api.toggleProjectCast(activeProjectId, form.id, !form.in_active_cast)
              await refreshCharacters()
            }}
            title={form.in_active_cast ? 'Remove from Active Cast' : 'Add to Active Cast'}
            className={`p-0.5 rounded cursor-pointer ${
              form.in_active_cast
                ? 'bg-emerald-500/20 text-emerald-300 hover:bg-rose-500/20 hover:text-rose-300'
                : 'bg-[#202740] text-slate-400 hover:text-emerald-300'
            }`}
          >
            <Check className="w-2.5 h-2.5" />
          </button>
        </div>
      </div>
    )
  }

  const pickCharacterAvatarAndPrimaryForm = (char: Character) => {
    const sortedForms = [...char.forms].sort((a, b) => {
      if (b.chunk_count !== a.chunk_count) return b.chunk_count - a.chunk_count
      if (b.target_media.length !== a.target_media.length) return b.target_media.length - a.target_media.length
      return 0
    })
    const defaultForm = sortedForms[0] || null

    // Best-looking portrait cascade (preferring highest-chunk form first, then best Close-Up across forms):
    const findAcross = (pred: (f: CharacterForm) => CharacterForm['target_media'][number] | undefined) => {
      for (const f of sortedForms) {
        const hit = pred(f)
        if (hit) return hit
      }
      return null
    }

    const avatarMedia =
      findAcross((f) => f.target_media.find((m) => m.view_angle === 'closeup' && !m.is_sheet)) ||
      findAcross((f) =>
        f.target_media.find(
          (m) => (m.view_angle === 'front' || m.view_angle === 'three_quarter') && !m.is_sheet,
        ),
      ) ||
      findAcross((f) => f.target_media.find((m) => !m.is_sheet)) ||
      findAcross((f) => f.primary_target_media || f.target_media[0]) ||
      findAcross((f) => f.source_media.find((m) => m.view_angle === 'closeup' && !m.is_sheet)) ||
      findAcross((f) => f.primary_source_media || f.source_media[0]) ||
      null

    return { defaultForm, avatarMedia }
  }

  const renderCharacterGroup = (char: Character) => {
    const { defaultForm, avatarMedia } = pickCharacterAvatarAndPrimaryForm(char)
    const totalChunks = char.forms.reduce((acc, f) => acc + (f.chunk_count || 0), 0)
    const totalTargets = char.forms.reduce((acc, f) => acc + f.target_media.length, 0)
    const isInspected =
      inspector.kind === 'character_form' && char.forms.some((f) => f.id === inspector.formId)

    const handleRenameSubmit = async (e: React.FormEvent) => {
      e.preventDefault()
      if (!renameCharVal.trim()) return
      try {
        await api.updateCharacter(char.id, { name: renameCharVal.trim() })
        setRenamingCharId(null)
        await refreshCharacters()
        pushToast('success', `Renamed character to "${renameCharVal.trim()}"`)
      } catch (err: any) {
        pushToast('error', err.message)
      }
    }

    return (
      <div key={char.id} className="space-y-1">
        <div
          onClick={() => {
            if (renamingCharId === char.id) return
            if (defaultForm) setSheetStudioFormId(defaultForm.id)
          }}
          title={
            defaultForm
              ? `Open ${char.name} in Character Sheet Studio (${char.forms.length} variation${char.forms.length === 1 ? '' : 's'})`
              : char.name
          }
          className={`group/ch flex items-center gap-2.5 p-1.5 rounded-lg border cursor-pointer transition-colors ${
            isInspected
              ? 'bg-violet-500/15 border-violet-500/45 text-white'
              : 'bg-[#121625] border-[#1f253b] hover:border-violet-400/45 hover:bg-[#171c30] text-slate-200'
          }`}
        >
          {/* Close-Up Portrait Avatar */}
          <div className="w-11 h-11 rounded-lg bg-[#0b0e18] border border-[#27304d] overflow-hidden shrink-0 flex items-center justify-center">
            {avatarMedia ? (
              <img
                src={mediaUrl.characterMedia(avatarMedia.id)}
                alt={char.name}
                className="w-full h-full object-cover object-top"
              />
            ) : (
              <ScanFace className="w-5 h-5 text-slate-600" />
            )}
          </div>

          {/* Name & Compact Metadata */}
          <div className="min-w-0 flex-1">
            {renamingCharId === char.id ? (
              <form
                onSubmit={handleRenameSubmit}
                onClick={(e) => e.stopPropagation()}
                className="flex items-center gap-1"
              >
                <input
                  autoFocus
                  value={renameCharVal}
                  onChange={(e) => setRenameCharVal(e.target.value)}
                  onBlur={() => setRenamingCharId(null)}
                  onKeyDown={(e) => {
                    if (e.key === 'Escape') setRenamingCharId(null)
                  }}
                  className="w-full px-1.5 py-0.5 rounded bg-[#0c0f18] border border-violet-500/50 text-xs text-white"
                />
              </form>
            ) : (
              <>
                <div className="text-xs font-semibold text-slate-100 truncate">{char.name}</div>
                <div className="flex items-center gap-1.5 text-[10px] text-slate-400 mt-0.5">
                  <span>
                    {char.forms.length} {char.forms.length === 1 ? 'form' : 'forms'}
                  </span>
                  {totalTargets > 0 && (
                    <>
                      <span>·</span>
                      <span className="text-violet-300/90">Tgt {totalTargets}</span>
                    </>
                  )}
                  {totalChunks > 0 && (
                    <>
                      <span>·</span>
                      <span className="text-emerald-300/85">{totalChunks}c</span>
                    </>
                  )}
                </div>
              </>
            )}
          </div>

          {/* Subtle Hover Actions */}
          <div
            onClick={(e) => e.stopPropagation()}
            className="flex flex-col gap-0.5 opacity-0 group-hover/ch:opacity-100 transition-opacity shrink-0"
          >
            <button
              type="button"
              onClick={() => {
                if (addingFormForCharId === char.id) {
                  setAddingFormForCharId(null)
                } else {
                  setAddingFormForCharId(char.id)
                  setNewSubFormName(getNextAlternateLookName(char.forms))
                  setNewSubFormType('alternate')
                }
              }}
              title={`Add Alternate Look to ${char.name}`}
              className="p-1 rounded hover:bg-[#232b45] text-slate-400 hover:text-cyan-300 cursor-pointer"
            >
              <Plus className="w-3 h-3" />
            </button>
            <button
              type="button"
              onClick={() => {
                setRenamingCharId(char.id)
                setRenameCharVal(char.name)
              }}
              title={`Rename ${char.name}`}
              className="p-1 rounded hover:bg-[#232b45] text-slate-400 hover:text-white cursor-pointer"
            >
              <Pencil className="w-3 h-3" />
            </button>
            {defaultForm && (
              <button
                type="button"
                onClick={() => setInspector({ kind: 'character_form', formId: defaultForm.id })}
                title={`Open ${char.name} in Right Inspector (Descriptions / LoRA)`}
                className="p-1 rounded hover:bg-[#232b45] text-slate-400 hover:text-violet-300 cursor-pointer"
              >
                <Sliders className="w-3 h-3" />
              </button>
            )}
          </div>
        </div>

        {addingFormForCharId === char.id && (
          <form onSubmit={(e) => handleCreateSubForm(e, char.id)} className="p-1.5 rounded bg-[#0c0f18] border border-violet-500/35 space-y-1.5">
            <input
              autoFocus
              value={newSubFormName}
              onChange={(e) => setNewSubFormName(e.target.value)}
              placeholder="e.g. Alternate (1), Custom Look..."
              className="w-full px-1.5 py-1 rounded bg-[#141928] border border-[#2b3454] text-[11px] text-white"
            />
            <div className="flex gap-1">
              <select
                value={newSubFormType}
                onChange={(e) => setNewSubFormType(e.target.value as CharacterFormType)}
                className="flex-1 px-1 py-1 rounded bg-[#141928] border border-[#2b3454] text-[10px] text-slate-200"
              >
                <option value="alternate">Alternate</option>
                <option value="primary">Primary</option>
                <option value="creature">Creature / Organic</option>
                <option value="transformation">Transition / Morph</option>
                <option value="variant">Variant / State</option>
                <option value="accessory">Accessory / Gear</option>
              </select>
              <button
                type="submit"
                className="px-2 py-1 rounded bg-violet-600 hover:bg-violet-500 text-white text-[10px] font-medium cursor-pointer"
              >
                Add
              </button>
            </div>
          </form>
        )}
      </div>
    )
  }

  return (
    <aside className="w-64 lg:w-full shrink-0 border-r border-[#23283d] bg-[#111420] flex flex-col overflow-hidden select-none">
      <div className="flex-1 overflow-y-auto px-2.5 py-3 space-y-4">
        {/* PROJECTS */}
        <section>
          <div className="flex items-center justify-between px-1.5 mb-1.5">
            <button
              onClick={() => toggle('projects')}
              className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400 hover:text-slate-200 cursor-pointer"
            >
              {openSections.projects ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
              <FolderKanban className="w-3.5 h-3.5 text-sky-400" />
              Projects
            </button>
            <button
              onClick={() => setShowNewProjectModal(true)}
              title="New or Import Project"
              className="p-1 rounded hover:bg-[#1f2438] text-slate-400 hover:text-white cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5" />
            </button>
          </div>

          {openSections.projects && (
            <div className="space-y-1">
              {projects.length === 0 ? (
                <button
                  onClick={() => setShowNewProjectModal(true)}
                  className="w-full text-left px-2.5 py-2 rounded-md border border-dashed border-[#2b3350] text-xs text-slate-400 hover:text-slate-200 hover:border-violet-500/50 cursor-pointer"
                >
                  + Create or import a project...
                </button>
              ) : (
                projects.map((p) => {
                  const active = p.id === activeProjectId
                  return (
                    <div
                      key={p.id}
                      onClick={() => selectProject(p.id)}
                      className={`group flex items-center justify-between px-2.5 py-2 rounded-md text-xs cursor-pointer transition-colors ${
                        active
                          ? 'bg-violet-500/15 text-white border border-violet-500/35'
                          : 'text-slate-300 hover:bg-[#1a1f31] border border-transparent'
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="font-medium truncate">{p.name}</div>
                        <div className="text-[10px] text-slate-400 mt-0.5">
                          {p.stats?.chunk_count || 0} chunks · {p.stats?.videos_done || 0} rendered
                        </div>
                      </div>
                      <button
                        onClick={(e) => handleDeleteProject(e, p.id, p.name)}
                        title="Delete project"
                        className="opacity-0 group-hover:opacity-100 p-1 rounded hover:bg-rose-500/20 text-slate-500 hover:text-rose-300 transition-opacity cursor-pointer"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </div>
                  )
                })
              )}
            </div>
          )}
        </section>

        {/* WORLD & CAST BIBLE (Characters, Ships, Bases, Props + Target Style Profiles + Auto-Scout) */}
        {activeProjectId && (
          <section className="space-y-2">
            <div className="flex items-center justify-between px-1.5">
              <button
                onClick={() => toggle('characters')}
                className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400 hover:text-slate-200 cursor-pointer"
              >
                {openSections.characters ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                <Users className="w-3.5 h-3.5 text-violet-400" />
                Cast &amp; World
                <span className="text-[10px] text-slate-500">({allCharacters.length})</span>
              </button>
              <button
                onClick={() => setShowAddChar((v) => !v)}
                title="Add Character, Ship, Base, or Prop to Bible"
                className="p-1 rounded hover:bg-[#1f2438] text-slate-400 hover:text-white cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" />
              </button>
            </div>

            {openSections.characters && (
              <div className="space-y-2">
                {/* Active Target Art Style Profile Switcher */}
                {styleProfiles.length > 0 && (
                  <div className="p-2 rounded-lg bg-[#141828] border border-violet-500/30 space-y-1.5">
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-[9px] uppercase tracking-wider text-violet-300 font-semibold flex items-center gap-1.5">
                        <span
                          className="w-2 h-2 rounded-full shrink-0"
                          style={{ backgroundColor: activeStyleProfile?.accent_color || '#8b5cf6' }}
                        />
                        <Palette className="w-3 h-3" />
                        Project Style
                      </span>
                      <button
                        type="button"
                        onClick={() => setShowNewStyle((v) => !v)}
                        title="Add built-in style presets or create a custom Target Art Style"
                        className="text-[9px] px-1.5 py-0.5 rounded bg-violet-500/20 hover:bg-violet-500/35 text-violet-200 cursor-pointer"
                      >
                        {showNewStyle ? 'Close' : '+ Style'}
                      </button>
                    </div>
                    <select
                      value={activeStyleProfileId}
                      onChange={(e) => handleActivateStyleProfile(e.target.value)}
                      className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2a3352] text-[11px] text-slate-100"
                    >
                      {styleProfiles.map((sp) => (
                        <option key={sp.id} value={sp.id}>
                          {sp.name}
                        </option>
                      ))}
                    </select>
                    {showNewStyle && (
                      <div className="space-y-2 pt-1.5 border-t border-[#232b45]">
                        <div className="grid grid-cols-2 gap-1 p-0.5 rounded bg-[#0b0e17] border border-[#232b45]">
                          <button
                            type="button"
                            onClick={() => setStylePopoverTab('presets')}
                            className={`py-0.5 rounded text-[10px] font-medium cursor-pointer transition-colors ${
                              stylePopoverTab === 'presets'
                                ? 'bg-violet-600/35 text-violet-100 border border-violet-500/40'
                                : 'text-slate-400 hover:text-slate-200'
                            }`}
                          >
                            Presets ({builtinStylePresets.length})
                          </button>
                          <button
                            type="button"
                            onClick={() => setStylePopoverTab('custom')}
                            className={`py-0.5 rounded text-[10px] font-medium cursor-pointer transition-colors ${
                              stylePopoverTab === 'custom'
                                ? 'bg-violet-600/35 text-violet-100 border border-violet-500/40'
                                : 'text-slate-400 hover:text-slate-200'
                            }`}
                          >
                            Custom
                          </button>
                        </div>

                        {stylePopoverTab === 'presets' ? (
                          <div className="space-y-1.5">
                            <div className="max-h-52 overflow-y-auto space-y-1 pr-0.5">
                              {builtinStylePresets.map((preset) => {
                                const alreadyAdded = existingPresetKeys.has(preset.preset_key)
                                const busy = seedingPresetKey === preset.preset_key || seedingPresetKey === '__all__'
                                return (
                                  <div
                                    key={preset.preset_key}
                                    className="p-1.5 rounded bg-[#0c0f18] border border-[#232b45] flex items-start justify-between gap-1.5"
                                  >
                                    <div className="min-w-0 flex-1">
                                      <div className="flex items-center gap-1.5">
                                        <span
                                          className="w-2 h-2 rounded-full shrink-0"
                                          style={{ backgroundColor: preset.accent_color }}
                                        />
                                        <span className="text-[10.5px] font-medium text-slate-100 truncate">
                                          {preset.name}
                                        </span>
                                      </div>
                                      <div className="text-[9px] text-slate-400 leading-snug mt-0.5">
                                        {preset.tagline}
                                      </div>
                                    </div>
                                    {alreadyAdded ? (
                                      <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 text-[9px] shrink-0 flex items-center gap-0.5">
                                        <Check className="w-2.5 h-2.5" />
                                        Added
                                      </span>
                                    ) : (
                                      <button
                                        type="button"
                                        disabled={busy}
                                        onClick={() => handleSeedPreset(preset.preset_key, false)}
                                        title={`Add "${preset.name}" to this series without changing the current project style`}
                                        className="px-1.5 py-0.5 rounded bg-violet-600/30 hover:bg-violet-500/50 text-violet-100 border border-violet-500/40 text-[9px] font-medium shrink-0 cursor-pointer disabled:opacity-40"
                                      >
                                        {busy ? '...' : '+ Add'}
                                      </button>
                                    )}
                                  </div>
                                )
                              })}
                            </div>
                            {missingPresets.length > 1 && (
                              <button
                                type="button"
                                disabled={seedingPresetKey !== null}
                                onClick={handleSeedAllPresets}
                                className="w-full py-1 rounded bg-violet-600/25 hover:bg-violet-600/40 text-violet-200 border border-violet-500/35 text-[10px] font-medium cursor-pointer disabled:opacity-40"
                              >
                                {seedingPresetKey === '__all__'
                                  ? 'Adding Presets...'
                                  : `Add All ${missingPresets.length} Missing Presets`}
                              </button>
                            )}
                          </div>
                        ) : (
                          <form onSubmit={handleCreateStyleProfile} className="space-y-1.5">
                            <input
                              autoFocus
                              required
                              value={newStyleName}
                              onChange={(e) => setNewStyleName(e.target.value)}
                              placeholder="Style name (e.g. Claymation Stop-Motion)"
                              className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2b3454] text-[10px] text-white"
                            />
                            <input
                              value={newStylePrefix}
                              onChange={(e) => setNewStylePrefix(e.target.value)}
                              placeholder="Style art direction prompt prefix..."
                              className="w-full px-2 py-1 rounded bg-[#0c0f18] border border-[#2b3454] text-[10px] text-slate-200"
                            />
                            <div className="flex gap-1">
                              <button
                                type="submit"
                                disabled={creatingStyle}
                                className="flex-1 py-1 rounded bg-violet-600 hover:bg-violet-500 text-white text-[10px] font-medium cursor-pointer"
                              >
                                {creatingStyle ? 'Creating...' : 'Create & Activate'}
                              </button>
                              <button
                                type="button"
                                onClick={() => setShowNewStyle(false)}
                                className="px-2 py-1 rounded bg-[#1b2135] text-slate-400 text-[10px] cursor-pointer"
                              >
                                Cancel
                              </button>
                            </div>
                          </form>
                        )}
                      </div>
                    )}
                  </div>
                )}

                {/* Auto-Scout Source Shots + Triage Inbox + Smart Combine/Cleanup */}
                <div className="space-y-1.5">
                  {activeScoutJob ? (
                    <div className="p-2 rounded-lg bg-cyan-950/40 border border-cyan-500/45 space-y-1">
                      <div className="flex items-center justify-between gap-1 text-[10px] text-cyan-200 font-medium">
                        <span className="flex items-center gap-1 truncate">
                          <Loader2 className="w-3 h-3 animate-spin text-cyan-300 shrink-0" />
                          Auto-Scouting...
                        </span>
                        <button
                          type="button"
                          onClick={() => api.stopJob(activeScoutJob.id)}
                          className="px-1.5 py-0.5 rounded bg-rose-600/80 hover:bg-rose-500 text-white text-[9px] flex items-center gap-0.5 cursor-pointer shrink-0"
                        >
                          <Square className="w-2.5 h-2.5 fill-current" />
                          Stop
                        </button>
                      </div>
                      <div className="text-[9px] text-cyan-100/85 truncate">{activeScoutJob.stage_label}</div>
                    </div>
                  ) : (
                    <button
                      type="button"
                      disabled={scoutingBusy}
                      onClick={handleQueueAutoScout}
                      title="Scan episode chunks with local Vision to auto-fill high-confidence (>=85%) missing Source Bank angles and send uncertain shots to Triage"
                      className="w-full px-2.5 py-2 rounded-lg border bg-cyan-500/15 hover:bg-cyan-500/25 border-cyan-500/40 text-cyan-100 text-[11px] font-medium flex items-center justify-between transition-colors cursor-pointer disabled:opacity-50"
                    >
                      <span className="flex items-center gap-1.5 truncate">
                        {scoutingBusy ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin text-cyan-300 shrink-0" />
                        ) : (
                          <Radar className="w-3.5 h-3.5 text-cyan-300 shrink-0" />
                        )}
                        <span className="truncate">Auto-Scout Source Shots</span>
                      </span>
                      <span className="text-[9px] font-mono text-cyan-200/80">≥85%</span>
                    </button>
                  )}

                  {!activeScoutJob && latestScoutJob && (
                    <div
                      className={`px-2 py-1.5 rounded-md border text-[9px] leading-snug break-words ${
                        latestScoutJob.status === 'failed'
                          ? 'bg-rose-950/40 border-rose-500/40 text-rose-200'
                          : latestScoutJob.status === 'completed'
                            ? 'bg-emerald-950/35 border-emerald-500/35 text-emerald-200'
                            : 'bg-amber-950/35 border-amber-500/35 text-amber-200'
                      }`}
                    >
                      <div className="font-semibold">
                        Last Auto-Scout: {latestScoutJob.status === 'failed' ? 'Failed' : latestScoutJob.status === 'completed' ? 'Done' : 'Stopped'}
                      </div>
                      <div className="opacity-90 mt-0.5">
                        {latestScoutJob.status === 'failed'
                          ? latestScoutJob.error_message || latestScoutJob.stage_label
                          : latestScoutJob.stage_label}
                      </div>
                    </div>
                  )}

                  <button
                    onClick={() => setShowTriageModal(true)}
                    className={`w-full px-2.5 py-2 rounded-lg border text-[11px] font-medium flex items-center justify-between transition-colors cursor-pointer ${
                      unreviewedCount > 0
                        ? 'bg-amber-500/15 hover:bg-amber-500/25 border-amber-500/45 text-amber-100'
                        : 'bg-[#151a2a] hover:bg-[#1b2238] border-[#26304e] text-slate-300'
                    }`}
                  >
                    <span className="flex items-center gap-1.5 truncate">
                      <ScanFace className={`w-3.5 h-3.5 shrink-0 ${unreviewedCount > 0 ? 'text-amber-300' : 'text-cyan-400'}`} />
                      <span className="truncate">Unknowns &amp; Triage</span>
                    </span>
                    <span
                      className={`px-1.5 py-0.2 rounded-full text-[10px] font-mono ${
                        unreviewedCount > 0 ? 'bg-amber-400 text-black font-bold' : 'bg-[#222a44] text-slate-400'
                      }`}
                    >
                      {unreviewedCount}
                    </span>
                  </button>

                  <button
                    onClick={() => setShowCharacterMergeModal(true)}
                    className={`w-full px-2.5 py-1.5 rounded-lg border text-[11px] font-medium flex items-center justify-between transition-colors cursor-pointer ${
                      duplicateGroupsCount > 0
                        ? 'bg-violet-500/15 hover:bg-violet-500/25 border-violet-400/45 text-violet-100'
                        : 'bg-[#131726] hover:bg-[#1b2238] border-[#232b45] text-slate-300'
                    }`}
                  >
                    <span className="flex items-center gap-1.5 truncate">
                      <Combine className="w-3.5 h-3.5 shrink-0 text-violet-300" />
                      <span className="truncate">
                        {duplicateGroupsCount > 0 ? 'Clean Up Duplicates' : 'Combine & Organize'}
                      </span>
                    </span>
                    {duplicateGroupsCount > 0 && (
                      <span className="px-1.5 py-0.2 rounded-full text-[10px] font-mono bg-amber-400 text-black font-bold">
                        {duplicateGroupsCount}
                      </span>
                    )}
                  </button>
                </div>

                {/* Inline New Entity Form */}
                {showAddChar && (
                  <form
                    onSubmit={handleCreateCharacter}
                    className="p-2 rounded-lg bg-[#0d101b] border border-violet-500/40 space-y-1.5"
                  >
                    <div className="text-[10px] font-semibold text-violet-300">New Bible Entry</div>
                    <select
                      value={newCharCategory}
                      onChange={(e) => {
                        const cat = e.target.value as EntityCategory
                        setNewCharCategory(cat)
                        const meta = CATEGORY_META.find((c) => c.id === cat)
                        if (meta) {
                          setNewCharFormName(meta.defaultFormName)
                          setNewCharFormType(meta.defaultFormType)
                        }
                      }}
                      className="w-full px-2 py-1 rounded bg-[#161b2c] border border-[#2a3352] text-[10px] text-white"
                    >
                      <option value="character">Character</option>
                      <option value="ship">Ship / Vehicle</option>
                      <option value="base">Base / Set / Location</option>
                      <option value="prop">Prop / Gear</option>
                    </select>
                    <input
                      autoFocus
                      required
                      value={newCharName}
                      onChange={(e) => setNewCharName(e.target.value)}
                      placeholder={
                        newCharCategory === 'ship'
                          ? 'Ship name (e.g. Hero Ship)'
                          : newCharCategory === 'base'
                            ? 'Base name (e.g. Command Bridge)'
                            : newCharCategory === 'prop'
                              ? 'Prop name (e.g. Signature Prop)'
                              : 'Character name (e.g. Commander)'
                      }
                      className="w-full px-2 py-1 rounded bg-[#161b2c] border border-[#2a3352] text-[11px] text-white"
                    />
                    <input
                      value={newCharFaction}
                      onChange={(e) => setNewCharFaction(e.target.value)}
                      placeholder="Faction / Group (e.g. Vanguards)"
                      className="w-full px-2 py-1 rounded bg-[#161b2c] border border-[#2a3352] text-[11px] text-slate-200"
                    />
                    <div className="grid grid-cols-2 gap-1">
                      <input
                        value={newCharFormName}
                        onChange={(e) => setNewCharFormName(e.target.value)}
                        placeholder="Initial look (e.g. Primary)"
                        className="px-2 py-1 rounded bg-[#161b2c] border border-[#2a3352] text-[10px] text-slate-200"
                      />
                      <select
                        value={newCharFormType}
                        onChange={(e) => setNewCharFormType(e.target.value as CharacterFormType)}
                        className="px-1 py-1 rounded bg-[#161b2c] border border-[#2a3352] text-[10px] text-slate-200"
                      >
                        <option value="primary">Primary</option>
                        <option value="alternate">Alternate</option>
                        <option value="creature">Creature / Organic</option>
                        <option value="transformation">Transition / Morph</option>
                        <option value="variant">Variant / State</option>
                        <option value="accessory">Accessory</option>
                      </select>
                    </div>
                    <div className="flex gap-1 pt-0.5">
                      <button
                        type="submit"
                        disabled={creatingChar}
                        className="flex-1 py-1 rounded bg-violet-600 hover:bg-violet-500 text-white text-[10px] font-medium cursor-pointer"
                      >
                        {creatingChar ? 'Adding...' : 'Create Entry'}
                      </button>
                      <button
                        type="button"
                        onClick={() => setShowAddChar(false)}
                        className="px-2 py-1 rounded bg-[#1b2135] text-slate-400 hover:text-white text-[10px] cursor-pointer"
                      >
                        Cancel
                      </button>
                    </div>
                  </form>
                )}

                {/* Active Episode Cast Grouped by 4 Categories: Characters, Ships, Bases, Props */}
                {activeCastChars.length === 0 ? (
                  <button
                    onClick={() => setShowAddChar(true)}
                    className="w-full text-left px-2.5 py-2 rounded-md border border-dashed border-[#2b3350] text-[11px] text-slate-400 hover:text-slate-200 hover:border-violet-500/50 cursor-pointer"
                  >
                    + Add your first Character, Ship, Base, or Prop...
                  </button>
                ) : (
                  <div className="space-y-2">
                    <div className="flex items-center justify-between px-1 text-[9px] uppercase tracking-wider text-emerald-300/80">
                      <span className="flex items-center gap-1">
                        <Shield className="w-2.5 h-2.5" />
                        Active Episode Cast
                      </span>
                      <span className="text-slate-500">{characterBible?.series_name}</span>
                    </div>
                    {CATEGORY_META.map((cat) => {
                      const items = activeCastChars.filter(
                        (c) => (c.entity_category || 'character') === cat.id,
                      )
                      if (items.length === 0) return null
                      const isOpen = openCategories[cat.id]
                      const CatIcon =
                        cat.id === 'ship'
                          ? Rocket
                          : cat.id === 'base'
                            ? Building2
                            : cat.id === 'prop'
                              ? Box
                              : Users
                      return (
                        <div key={cat.id} className="space-y-1">
                          <button
                            type="button"
                            onClick={() => toggleCategory(cat.id)}
                            className="w-full flex items-center justify-between px-1 py-0.5 text-[10px] uppercase tracking-wider text-slate-300 hover:text-white cursor-pointer"
                          >
                            <span className="flex items-center gap-1.5 font-semibold">
                              {isOpen ? (
                                <ChevronDown className="w-3 h-3 text-slate-400" />
                              ) : (
                                <ChevronRight className="w-3 h-3 text-slate-400" />
                              )}
                              <CatIcon className="w-3 h-3 text-cyan-400/90" />
                              {cat.label}
                              <span className="text-[9px] text-slate-500 font-normal">({items.length})</span>
                            </span>
                          </button>
                          {isOpen && (
                            <div className="space-y-1.5">
                              {items.map((ent) =>
                                cat.id !== 'character' && ent.forms.length === 1
                                  ? renderFormRow(ent, { ...ent.forms[0], name: ent.name })
                                  : renderCharacterGroup(ent),
                              )}
                            </div>
                          )}
                        </div>
                      )
                    })}
                  </div>
                )}

                {/* Series Vault (Inactive in this episode, still searchable) */}
                {vaultOnlyChars.length > 0 && (
                  <div className="pt-1">
                    <button
                      onClick={() => toggle('vault')}
                      className="w-full flex items-center justify-between px-1 py-1 text-[10px] uppercase tracking-wider text-slate-500 hover:text-slate-300 cursor-pointer"
                    >
                      <span className="flex items-center gap-1">
                        {openSections.vault ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
                        Series Vault ({vaultOnlyChars.length})
                      </span>
                    </button>
                    {openSections.vault && (
                      <div className="space-y-1.5 mt-1 opacity-85">
                        {vaultOnlyChars.map(renderCharacterGroup)}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </section>
        )}

        {/* OTHER ASSETS (Style Refs, Direct Overrides, FLF2V End Frames) */}
        {activeProjectId && (
          <section>
            <div className="flex items-center justify-between px-1.5 mb-1.5">
              <button
                onClick={() => toggle('assets')}
                className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400 hover:text-slate-200 cursor-pointer"
              >
                {openSections.assets ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                <Layers className="w-3.5 h-3.5 text-amber-400" />
                Other Assets
                <span className="text-[10px] text-slate-500">({otherAssets.length})</span>
              </button>
              <button
                onClick={() => openAssetModal('style_ref')}
                title="Add Style Ref / Override / FLF2V Asset"
                className="p-1 rounded hover:bg-[#1f2438] text-slate-400 hover:text-white cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" />
              </button>
            </div>

            {openSections.assets && (
              <div className="space-y-1.5">
                {otherAssets.length === 0 ? (
                  <div className="px-2.5 py-1.5 text-[11px] text-slate-500">
                    No style refs, overrides, or end frames yet.
                  </div>
                ) : (
                  otherAssets.map((asset) => {
                    const selected = inspector.kind === 'asset' && inspector.assetId === asset.id
                    const badgeColor =
                      asset.kind === 'style_ref'
                        ? 'text-amber-300 bg-amber-500/15 border-amber-500/30'
                        : asset.kind === 'direct_override'
                          ? 'text-cyan-300 bg-cyan-500/15 border-cyan-500/30'
                          : 'text-emerald-300 bg-emerald-500/15 border-emerald-500/30'
                    return (
                      <div
                        key={asset.id}
                        draggable={asset.kind === 'style_ref'}
                        onDragStart={(e) => {
                          if (asset.kind === 'style_ref') {
                            e.dataTransfer.setData('application/x-videepo-sheet-id', asset.id)
                          }
                        }}
                        onClick={() => setInspector({ kind: 'asset', assetId: asset.id })}
                        className={`flex items-center gap-2 p-1.5 rounded-md cursor-pointer transition-colors border ${
                          selected
                            ? 'bg-amber-500/10 border-amber-500/45'
                            : 'bg-[#171b2a] border-[#23283d] hover:border-[#364063]'
                        }`}
                      >
                        <img
                          src={mediaUrl.asset(asset.id)}
                          alt={asset.name}
                          loading="lazy"
                          className="w-9 h-9 rounded object-cover bg-black shrink-0 border border-[#2a314a]"
                        />
                        <div className="min-w-0 flex-1">
                          <div className="text-xs font-medium text-slate-200 truncate">{asset.name}</div>
                          <span className={`inline-block mt-0.5 text-[9px] px-1.5 py-0.2 rounded border ${badgeColor}`}>
                            {asset.kind.replace('_', ' ')}
                          </span>
                        </div>
                      </div>
                    )
                  })
                )}
              </div>
            )}
          </section>
        )}

        {/* PROMPT PRESETS */}
        {activeProjectId && (
          <section>
            <div className="flex items-center justify-between px-1.5 mb-1.5">
              <button
                onClick={() => toggle('presets')}
                className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400 hover:text-slate-200 cursor-pointer"
              >
                {openSections.presets ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                <Wand2 className="w-3.5 h-3.5 text-emerald-400" />
                Prompt Presets
                <span className="text-[10px] text-slate-500">({presets.length})</span>
              </button>
            </div>
            {openSections.presets && (
              <div className="space-y-1">
                {presets.map((pre) => (
                  <div
                    key={pre.id}
                    className="px-2.5 py-1.5 rounded bg-[#171b2a] border border-[#23283d] text-[11px]"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-medium text-slate-200 truncate">{pre.name}</span>
                      <span className="text-[9px] uppercase text-slate-400">{pre.kind}</span>
                    </div>
                    <p className="text-[10px] text-slate-400 line-clamp-2 mt-0.5">{pre.prompt}</p>
                  </div>
                ))}
              </div>
            )}
          </section>
        )}
      </div>

      {/* Sidebar Footer Hint */}
      <div className="px-3 py-2 border-t border-[#23283d] bg-[#0e111b] text-[10px] text-slate-500 flex items-center justify-between">
        <span className="flex items-center gap-1">
          <Sparkles className="w-3 h-3 text-violet-400" />
          Drag forms onto Lane 3
        </span>
        <span className="flex items-center gap-1">
          <ImageIcon className="w-3 h-3 text-slate-500" />
          Timeline-Ready
        </span>
      </div>
    </aside>
  )
}
