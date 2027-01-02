import { useEffect, useState } from 'react'
import { ArrowRight, CheckCircle2, Combine, Layers, Loader2, Shield, Sparkles, Users, Wrench, X } from 'lucide-react'
import { api } from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'
import type { CharacterFormType, DuplicateCharacterGroup } from '../../types/videepo'

export function CharacterMergeModal() {
  const open = useVideepoStore((s) => s.showCharacterMergeModal)
  const setOpen = useVideepoStore((s) => s.setShowCharacterMergeModal)
  const activeProjectId = useVideepoStore((s) => s.activeProjectId)
  const characterBible = useVideepoStore((s) => s.characterBible)
  const refreshCharacters = useVideepoStore((s) => s.refreshCharacters)
  const refreshActiveProjectData = useVideepoStore((s) => s.refreshActiveProjectData)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const [tab, setTab] = useState<'auto' | 'manual'>('auto')
  const [loading, setLoading] = useState(false)
  const [busy, setBusy] = useState(false)
  const [groups, setGroups] = useState<DuplicateCharacterGroup[]>([])
  const [nameOverrides, setNameOverrides] = useState<Record<string, string>>({})
  const [autoCombineLooks, setAutoCombineLooks] = useState(true)

  // Manual tab state
  const [targetCharId, setTargetCharId] = useState('')
  const [sourceCharIds, setSourceCharIds] = useState<string[]>([])
  const [manualCharNewName, setManualCharNewName] = useState('')

  const [lookCharId, setLookCharId] = useState('')
  const [targetFormId, setTargetFormId] = useState('')
  const [sourceFormIds, setSourceFormIds] = useState<string[]>([])
  const [manualLookNewName, setManualLookNewName] = useState('')

  const [moveFormId, setMoveFormId] = useState('')
  const [moveDestCharId, setMoveDestCharId] = useState('')
  const [moveFormType, setMoveFormType] = useState<CharacterFormType>('transformation')

  const characters = characterBible?.characters || []
  const allForms = characters.flatMap((c) => c.forms.map((f) => ({ ...f, characterName: c.name })))
  const lookChar = characters.find((c) => c.id === lookCharId) || null

  const loadDuplicates = async () => {
    if (!activeProjectId) return
    setLoading(true)
    try {
      const res = await api.listDuplicateCharacters(activeProjectId)
      setGroups(res.groups)
      const names: Record<string, string> = {}
      for (const g of res.groups) {
        names[g.target_character_id] = g.recommended_name
      }
      setNameOverrides(names)
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    if (open && activeProjectId) {
      loadDuplicates()
    }
  }, [open, activeProjectId])

  if (!open || !activeProjectId) return null

  const handleMergeGroup = async (g: DuplicateCharacterGroup) => {
    setBusy(true)
    try {
      const chosenName = (nameOverrides[g.target_character_id] || g.recommended_name).trim()
      const res = await api.mergeCharacters({
        project_id: activeProjectId,
        target_character_id: g.target_character_id,
        source_character_ids: g.source_character_ids,
        new_name: chosenName || undefined,
        auto_combine_matching_looks: autoCombineLooks,
      })
      setGroups(res.duplicates)
      await refreshCharacters()
      await refreshActiveProjectData()
      pushToast(
        'success',
        `Combined into "${res.result.name}" (${res.result.combined_looks?.length || 0} duplicate Look(s) collapsed cleanly)`,
      )
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setBusy(false)
    }
  }

  const handleMergeAllGroups = async () => {
    if (groups.length === 0) return
    setBusy(true)
    try {
      let mergedCount = 0
      for (const g of groups) {
        const chosenName = (nameOverrides[g.target_character_id] || g.recommended_name).trim()
        await api.mergeCharacters({
          project_id: activeProjectId,
          target_character_id: g.target_character_id,
          source_character_ids: g.source_character_ids,
          new_name: chosenName || undefined,
          auto_combine_matching_looks: autoCombineLooks,
        })
        mergedCount += 1
      }
      await loadDuplicates()
      await refreshCharacters()
      await refreshActiveProjectData()
      pushToast('success', `Cleaned up ${mergedCount} duplicate character group(s)!`)
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setBusy(false)
    }
  }

  const handleManualMergeChars = async () => {
    if (!targetCharId || sourceCharIds.length === 0) return
    setBusy(true)
    try {
      const res = await api.mergeCharacters({
        project_id: activeProjectId,
        target_character_id: targetCharId,
        source_character_ids: sourceCharIds,
        new_name: manualCharNewName.trim() || undefined,
        auto_combine_matching_looks: autoCombineLooks,
      })
      setSourceCharIds([])
      setManualCharNewName('')
      setGroups(res.duplicates)
      await refreshCharacters()
      await refreshActiveProjectData()
      pushToast('success', `Merged ${sourceCharIds.length} character(s) into "${res.result.name}"`)
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setBusy(false)
    }
  }

  const handleManualMergeLooks = async () => {
    if (!targetFormId || sourceFormIds.length === 0) return
    setBusy(true)
    try {
      const res = await api.mergeCharacterForms({
        project_id: activeProjectId,
        target_form_id: targetFormId,
        source_form_ids: sourceFormIds,
        new_name: manualLookNewName.trim() || undefined,
      })
      setSourceFormIds([])
      setManualLookNewName('')
      setGroups(res.duplicates)
      await refreshCharacters()
      await refreshActiveProjectData()
      pushToast(
        'success',
        `Combined ${res.result.merged_form_ids.length} Look(s) (${res.result.media_moved} media, ${res.result.chunks_repointed} chunk link(s) preserved)`,
      )
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setBusy(false)
    }
  }

  const handleMoveForm = async () => {
    if (!moveFormId || !moveDestCharId) return
    setBusy(true)
    try {
      await api.moveCharacterForm(moveFormId, {
        project_id: activeProjectId,
        target_character_id: moveDestCharId,
        form_type: moveFormType,
      })
      setMoveFormId('')
      await loadDuplicates()
      await refreshCharacters()
      pushToast('success', 'Moved Look/Accessory to selected Character card')
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-3xl max-h-[88vh] rounded-2xl bg-[#111524] border border-[#2a3352] shadow-2xl flex flex-col overflow-hidden">
        {/* Header */}
        <div className="px-5 py-3.5 border-b border-[#232b45] flex items-center justify-between bg-[#14192b]">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-violet-500/20 border border-violet-400/35 flex items-center justify-center">
              <Combine className="w-4 h-4 text-violet-300" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-white">Organize & Combine Characters</h2>
              <p className="text-[11px] text-slate-400">
                Collapse duplicate character cards, combine matching Looks, and organize Looks vs Accessories with zero data loss.
              </p>
            </div>
          </div>
          <button
            onClick={() => setOpen(false)}
            className="p-1.5 rounded-lg hover:bg-[#232b45] text-slate-400 hover:text-white cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Tabs */}
        <div className="px-5 pt-3 pb-2 border-b border-[#1f2640] flex items-center justify-between gap-2 bg-[#0f1320]">
          <div className="flex gap-1.5">
            <button
              type="button"
              onClick={() => setTab('auto')}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 cursor-pointer ${
                tab === 'auto'
                  ? 'bg-violet-600/30 text-violet-100 border border-violet-400/45'
                  : 'text-slate-400 hover:text-slate-200 border border-transparent'
              }`}
            >
              <Sparkles className="w-3.5 h-3.5" />
              Smart Duplicate Cleanup
              {groups.length > 0 && (
                <span className="px-1.5 py-0.2 rounded-full text-[10px] font-mono bg-amber-400 text-black font-bold">
                  {groups.length}
                </span>
              )}
            </button>
            <button
              type="button"
              onClick={() => setTab('manual')}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 cursor-pointer ${
                tab === 'manual'
                  ? 'bg-cyan-600/25 text-cyan-100 border border-cyan-400/45'
                  : 'text-slate-400 hover:text-slate-200 border border-transparent'
              }`}
            >
              <Layers className="w-3.5 h-3.5" />
              Manual Combine & Move
            </button>
          </div>
          <label className="flex items-center gap-1.5 text-[11px] text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={autoCombineLooks}
              onChange={(e) => setAutoCombineLooks(e.target.checked)}
              className="accent-violet-500"
            />
            Auto-combine matching Look names
          </label>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {tab === 'auto' ? (
            loading ? (
              <div className="py-12 flex items-center justify-center gap-2 text-xs text-slate-400">
                <Loader2 className="w-4 h-4 animate-spin text-violet-400" />
                Scanning Character Bible for duplicates & typos...
              </div>
            ) : groups.length === 0 ? (
              <div className="py-12 text-center space-y-2">
                <CheckCircle2 className="w-8 h-8 text-emerald-400 mx-auto" />
                <div className="text-sm font-medium text-emerald-200">Your Character Bible is clean!</div>
                <p className="text-xs text-slate-400 max-w-md mx-auto">
                  No duplicate character cards or duplicate Look names were detected. You can still use{' '}
                  <button onClick={() => setTab('manual')} className="text-cyan-300 underline cursor-pointer">
                    Manual Combine & Move
                  </button>{' '}
                  to reorganize Looks or Accessories anytime.
                </p>
              </div>
            ) : (
              <>
                <div className="flex items-center justify-between p-3 rounded-xl bg-amber-500/10 border border-amber-500/30">
                  <div className="text-xs text-amber-100">
                    Found <strong>{groups.length}</strong> duplicate character group(s). Distinct Looks (e.g. Primary vs Alternate (1)) stay separate under one card; matching Looks combine automatically.
                  </div>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={handleMergeAllGroups}
                    className="px-3 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-black text-xs font-semibold shrink-0 flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                  >
                    {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Combine className="w-3.5 h-3.5" />}
                    Merge All ({groups.length})
                  </button>
                </div>

                <div className="space-y-3">
                  {groups.map((g) => (
                    <div
                      key={g.target_character_id}
                      className="rounded-xl bg-[#151a2b] border border-[#283252] p-3.5 space-y-2.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2 min-w-0 flex-1">
                          <Users className="w-4 h-4 text-violet-300 shrink-0" />
                          <span className="text-[11px] text-slate-400 shrink-0">Combine into:</span>
                          <input
                            value={nameOverrides[g.target_character_id] ?? g.recommended_name}
                            onChange={(e) =>
                              setNameOverrides((s) => ({ ...s, [g.target_character_id]: e.target.value }))
                            }
                            className="px-2 py-1 rounded bg-[#0c0f18] border border-violet-500/40 text-xs font-semibold text-white w-48"
                          />
                        </div>
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => handleMergeGroup(g)}
                          className="px-3 py-1.5 rounded-lg bg-violet-600 hover:bg-violet-500 text-white text-xs font-medium flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                        >
                          <Combine className="w-3.5 h-3.5" />
                          Merge Group
                        </button>
                      </div>

                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-[11px]">
                        <div className="p-2.5 rounded-lg bg-[#0d101b] border border-[#222a44] space-y-1.5">
                          <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
                            Before ({g.member_count} Character Card{g.member_count > 1 ? 's' : ''})
                          </div>
                          {g.members.map((m) => (
                            <div key={m.id} className="text-slate-300">
                              <span className="font-semibold text-slate-100">{m.name}</span>
                              <span className="text-slate-500"> → </span>
                              {m.forms.map((f) => `${f.name} (${f.media_count}m, ${f.chunk_count}c)`).join(', ')}
                            </div>
                          ))}
                        </div>

                        <div className="p-2.5 rounded-lg bg-emerald-950/20 border border-emerald-500/30 space-y-1.5">
                          <div className="text-[10px] uppercase tracking-wider text-emerald-300 font-semibold">
                            After (1 Character Card → {g.resulting_looks.length} Look/Item{g.resulting_looks.length !== 1 ? 's' : ''})
                          </div>
                          {g.resulting_looks.map((lk) => (
                            <div key={`${lk.kind}_${lk.name}`} className="flex items-center justify-between gap-2 text-slate-200">
                              <span className="flex items-center gap-1.5">
                                {lk.kind === 'accessory' ? (
                                  <Wrench className="w-3 h-3 text-amber-300" />
                                ) : (
                                  <Shield className="w-3 h-3 text-cyan-300" />
                                )}
                                <span className="font-medium">{lk.name}</span>
                                {lk.will_combine && autoCombineLooks && (
                                  <span className="text-[9px] px-1.5 py-0.2 rounded bg-amber-500/20 text-amber-200 border border-amber-500/35">
                                    combines ×{lk.duplicate_count}
                                  </span>
                                )}
                              </span>
                              <span className="text-[10px] font-mono text-slate-400">
                                {lk.total_media}m · {lk.total_chunks}c
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </>
            )
          ) : (
            <div className="space-y-4">
              {/* 1. Manual Merge Characters */}
              <div className="rounded-xl bg-[#151a2b] border border-[#283252] p-4 space-y-3">
                <div className="text-xs font-semibold text-violet-200 flex items-center gap-1.5">
                  <Users className="w-3.5 h-3.5" />
                  1. Combine Multiple Character Cards Into One
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <div className="space-y-1.5">
                    <label className="block text-[10px] text-slate-400">Surviving Character Card</label>
                    <select
                      value={targetCharId}
                      onChange={(e) => {
                        setTargetCharId(e.target.value)
                        setSourceCharIds((s) => s.filter((id) => id !== e.target.value))
                      }}
                      className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2b3454] text-xs text-slate-100"
                    >
                      <option value="">Choose target character...</option>
                      {characters.map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.name} ({c.forms.length} look{c.forms.length !== 1 ? 's' : ''})
                        </option>
                      ))}
                    </select>
                    <input
                      value={manualCharNewName}
                      onChange={(e) => setManualCharNewName(e.target.value)}
                      placeholder="Optional canonical rename (e.g. Stingerox)"
                      className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2b3454] text-xs text-slate-100"
                    />
                  </div>
                  <div className="space-y-1">
                    <label className="block text-[10px] text-slate-400">Fold These Duplicate Cards Into Target</label>
                    <div className="max-h-32 overflow-y-auto rounded bg-[#0c0f18] border border-[#2b3454] p-1.5 space-y-1">
                      {characters
                        .filter((c) => c.id !== targetCharId)
                        .map((c) => (
                          <label key={c.id} className="flex items-center gap-2 text-[11px] text-slate-300 px-1 py-0.5 hover:bg-[#171d31] rounded cursor-pointer">
                            <input
                              type="checkbox"
                              checked={sourceCharIds.includes(c.id)}
                              onChange={(e) =>
                                setSourceCharIds((prev) =>
                                  e.target.checked ? [...prev, c.id] : prev.filter((x) => x !== c.id),
                                )
                              }
                              className="accent-violet-500"
                            />
                            <span className="truncate">
                              {c.name} <span className="text-slate-500">({c.forms.map((f) => f.name).join(', ')})</span>
                            </span>
                          </label>
                        ))}
                    </div>
                  </div>
                </div>
                <button
                  type="button"
                  disabled={busy || !targetCharId || sourceCharIds.length === 0}
                  onClick={handleManualMergeChars}
                  className="px-3 py-1.5 rounded-lg bg-violet-600 hover:bg-violet-500 text-white text-xs font-medium cursor-pointer disabled:opacity-40"
                >
                  Combine {sourceCharIds.length || ''} Character(s)
                </button>
              </div>

              {/* 2. Combine Duplicate Looks inside a Character */}
              <div className="rounded-xl bg-[#151a2b] border border-[#283252] p-4 space-y-3">
                <div className="text-xs font-semibold text-cyan-200 flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5" />
                  2. Combine Duplicate Looks Inside a Character
                </div>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
                  <div>
                    <label className="block text-[10px] text-slate-400 mb-1">Character</label>
                    <select
                      value={lookCharId}
                      onChange={(e) => {
                        setLookCharId(e.target.value)
                        setTargetFormId('')
                        setSourceFormIds([])
                      }}
                      className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2b3454] text-xs text-slate-100"
                    >
                      <option value="">Pick character...</option>
                      {characters.map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.name} ({c.forms.length})
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-400 mb-1">Keep This Look</label>
                    <select
                      value={targetFormId}
                      onChange={(e) => {
                        setTargetFormId(e.target.value)
                        setSourceFormIds((s) => s.filter((x) => x !== e.target.value))
                      }}
                      className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2b3454] text-xs text-slate-100"
                    >
                      <option value="">Target look...</option>
                      {(lookChar?.forms || []).map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.name} ({f.source_media.length + f.target_media.length}m · {f.chunk_count}c)
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-400 mb-1">Rename Combined Look (optional)</label>
                    <input
                      value={manualLookNewName}
                      onChange={(e) => setManualLookNewName(e.target.value)}
                      placeholder="e.g. Alternate (1)"
                      className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2b3454] text-xs text-slate-100"
                    />
                  </div>
                </div>
                {lookChar && lookChar.forms.length > 1 && (
                  <div className="flex flex-wrap gap-2">
                    {lookChar.forms
                      .filter((f) => f.id !== targetFormId)
                      .map((f) => (
                        <label key={f.id} className="flex items-center gap-1.5 px-2 py-1 rounded bg-[#0c0f18] border border-[#2b3454] text-[11px] text-slate-200 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={sourceFormIds.includes(f.id)}
                            onChange={(e) =>
                              setSourceFormIds((prev) =>
                                e.target.checked ? [...prev, f.id] : prev.filter((x) => x !== f.id),
                              )
                            }
                            className="accent-cyan-500"
                          />
                          {f.name} ({f.source_media.length + f.target_media.length}m)
                        </label>
                      ))}
                  </div>
                )}
                <button
                  type="button"
                  disabled={busy || !targetFormId || sourceFormIds.length === 0}
                  onClick={handleManualMergeLooks}
                  className="px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-medium cursor-pointer disabled:opacity-40"
                >
                  Combine Selected Looks
                </button>
              </div>

              {/* 3. Move a Look or Accessory to another Character / Category */}
              <div className="rounded-xl bg-[#151a2b] border border-[#283252] p-4 space-y-3">
                <div className="text-xs font-semibold text-amber-200 flex items-center gap-1.5">
                  <ArrowRight className="w-3.5 h-3.5" />
                  3. Move Look / Accessory to Another Character or Category
                </div>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
                  <div>
                    <label className="block text-[10px] text-slate-400 mb-1">Look or Accessory</label>
                    <select
                      value={moveFormId}
                      onChange={(e) => {
                        setMoveFormId(e.target.value)
                        const f = allForms.find((x) => x.id === e.target.value)
                        if (f) setMoveFormType(f.form_type)
                      }}
                      className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2b3454] text-xs text-slate-100"
                    >
                      <option value="">Choose item...</option>
                      {allForms.map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.characterName} → {f.name} ({f.form_type === 'accessory' ? 'Accessory' : 'Look'})
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-400 mb-1">Destination Character</label>
                    <select
                      value={moveDestCharId}
                      onChange={(e) => setMoveDestCharId(e.target.value)}
                      className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2b3454] text-xs text-slate-100"
                    >
                      <option value="">Destination character...</option>
                      {characters.map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-400 mb-1">Category</label>
                    <select
                      value={moveFormType}
                      onChange={(e) => setMoveFormType(e.target.value as CharacterFormType)}
                      className="w-full px-2 py-1.5 rounded bg-[#0c0f18] border border-[#2b3454] text-xs text-slate-100"
                    >
                      <option value="transformation">Look (Transformation / Mode)</option>
                      <option value="primary">Look (Primary)</option>
                      <option value="variant">Look (Variant)</option>
                      <option value="accessory">Accessory / Gear</option>
                    </select>
                  </div>
                </div>
                <button
                  type="button"
                  disabled={busy || !moveFormId || !moveDestCharId}
                  onClick={handleMoveForm}
                  className="px-3 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-500 text-white text-xs font-medium cursor-pointer disabled:opacity-40"
                >
                  Move Item
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
