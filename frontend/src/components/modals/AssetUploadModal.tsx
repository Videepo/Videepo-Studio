import { useEffect, useState } from 'react'
import { Upload, X } from 'lucide-react'
import { api } from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'
import type { Asset } from '../../types/videepo'

export function AssetUploadModal() {
  const open = useVideepoStore((s) => s.showAssetModal)
  const defaultKind = useVideepoStore((s) => s.assetModalDefaultKind)
  const activeProjectId = useVideepoStore((s) => s.activeProjectId)
  const close = useVideepoStore((s) => s.closeAssetModal)
  const refreshActiveProjectData = useVideepoStore((s) => s.refreshActiveProjectData)
  const setInspector = useVideepoStore((s) => s.setInspector)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const [kind, setKind] = useState<Asset['kind']>(defaultKind)
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [isSheet, setIsSheet] = useState(true)
  const [file, setFile] = useState<File | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    setKind(defaultKind)
    setIsSheet(defaultKind === 'character_sheet')
  }, [defaultKind, open])

  if (!open || !activeProjectId) return null

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!file || !name.trim()) return
    setBusy(true)
    try {
      const created = await api.uploadAsset(activeProjectId, {
        file,
        kind,
        name: name.trim(),
        description: description.trim(),
        is_sheet: isSheet,
        role: kind === 'style_ref' ? 'style' : kind === 'character_sheet' ? 'character' : kind,
      })
      await refreshActiveProjectData()
      setInspector({ kind: 'asset', assetId: created.id })
      pushToast('success', `Uploaded asset "${created.name}"`)
      setName('')
      setDescription('')
      setFile(null)
      close()
    } catch (err: any) {
      pushToast('error', `Upload failed: ${err.message}`)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-md rounded-xl bg-[#131725] border border-[#2a314c] shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-[#23283d]">
          <h2 className="text-sm font-semibold text-white">Add Project Asset / Style Sheet</h2>
          <button onClick={close} className="text-slate-400 hover:text-white cursor-pointer">
            <X className="w-4 h-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-5 space-y-4">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Asset Type</label>
            <select
              value={kind}
              onChange={(e) => setKind(e.target.value as Asset['kind'])}
              className="w-full px-2.5 py-2 rounded-md bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
            >
              <option value="character_sheet">Character Style Sheet / Reference</option>
              <option value="style_ref">Environment / Visual Style Reference</option>
              <option value="direct_override">Direct Hero-Frame Override</option>
              <option value="flf2v_end">FLF2V End Frame (Wan 2.2)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs text-slate-300 mb-1">Name</label>
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g. commander_apex_primary"
              required
              className="w-full px-3 py-2 rounded-md bg-[#0c0f18] border border-[#2a314a] text-sm text-white"
            />
          </div>

          <div>
            <label className="block text-xs text-slate-300 mb-1">
              Visual Description <span className="text-slate-500">(injected into multi-ref prompts)</span>
            </label>
            <textarea
              rows={3}
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="e.g. weathered titanium ranger Commander Apex in matte slate armor with subtle amber visor optics..."
              className="w-full px-3 py-2 rounded-md bg-[#0c0f18] border border-[#2a314a] text-xs text-white resize-none"
            />
          </div>

          {kind === 'character_sheet' && (
            <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={isSheet}
                onChange={(e) => setIsSheet(e.target.checked)}
                className="rounded accent-violet-500"
              />
              Multi-angle turnaround sheet <span className="text-slate-500">(matches visible pose, ignores sheet grid)</span>
            </label>
          )}

          <div>
            <label className="block text-xs text-slate-300 mb-1">Reference Image</label>
            <label className="flex flex-col items-center justify-center gap-1.5 p-4 rounded-lg border border-dashed border-[#343e5e] bg-[#0d101a] hover:border-violet-500/60 cursor-pointer text-xs text-slate-400">
              <Upload className="w-5 h-5 text-violet-400" />
              <span>{file ? file.name : 'Click to select PNG / JPG / WebP'}</span>
              <input
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0] || null
                  setFile(f)
                  if (f && !name) setName(f.name.replace(/\.[^.]+$/, ''))
                }}
              />
            </label>
          </div>

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={close}
              className="px-3.5 py-1.5 rounded-md text-xs text-slate-300 hover:bg-[#1e2336] cursor-pointer"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={busy || !file || !name.trim()}
              className="px-4 py-1.5 rounded-md text-xs font-medium bg-violet-600 hover:bg-violet-500 text-white disabled:opacity-50 cursor-pointer"
            >
              {busy ? 'Uploading...' : 'Save Asset'}
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
