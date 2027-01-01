import { useEffect, useState } from 'react'
import { FolderInput, FolderPlus, X } from 'lucide-react'
import { api } from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'
import type { ImageModelId, ShotDetectorId, VideoModelId } from '../../types/videepo'

export function NewProjectModal() {
  const open = useVideepoStore((s) => s.showNewProjectModal)
  const modalTab = useVideepoStore((s) => s.newProjectModalTab)
  const health = useVideepoStore((s) => s.health)
  const setOpen = useVideepoStore((s) => s.setShowNewProjectModal)
  const upsertProject = useVideepoStore((s) => s.upsertProject)
  const selectProject = useVideepoStore((s) => s.selectProject)
  const pushToast = useVideepoStore((s) => s.pushToast)
  const currentUser = useVideepoStore((s) => s.currentUser)
  const isAdmin = !currentUser || currentUser.role === 'admin'

  const [tab, setTab] = useState<'new' | 'import'>(modalTab)

  useEffect(() => {
    if (open) {
      setTab(modalTab)
    }
  }, [open, modalTab])
  const [name, setName] = useState('')
  const [freshName, setFreshName] = useState('')
  const [projectMode, setProjectMode] = useState<'restyle' | 'upscale_only'>('restyle')
  const [workDir, setWorkDir] = useState('')
  const [width, setWidth] = useState(1280)
  const [height, setHeight] = useState(720)
  const [fps, setFps] = useState(16)
  const [maxChunkFrames, setMaxChunkFrames] = useState(161)
  const [detector, setDetector] = useState<ShotDetectorId>('transnetv2')
  const [imageModel, setImageModel] = useState<ImageModelId>('flux2_dev')
  const [videoModel, setVideoModel] = useState<VideoModelId>('ltx23')
  const [busy, setBusy] = useState(false)

  if (!open) return null

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!freshName.trim()) return
    setBusy(true)
    try {
      const proj = await api.createProject({
        name: freshName.trim(),
        project_mode: projectMode,
        width,
        height,
        effective_fps: fps,
        max_chunk_frames: maxChunkFrames,
        detector,
        default_image_model: imageModel,
        default_video_model: videoModel,
      })
      upsertProject(proj)
      setOpen(false)
      setFreshName('')
      await selectProject(proj.id)
      pushToast('success', `Created project "${proj.name}"`)
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setBusy(false)
    }
  }

  const handleImport = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!name.trim() || !workDir.trim()) return
    setBusy(true)
    try {
      const res = await api.importProject({
        name: name.trim(),
        work_dir: workDir.trim(),
        default_image_model: imageModel,
        default_video_model: videoModel,
      })
      upsertProject(res.project)
      setOpen(false)
      await selectProject(res.project.id)
      const s = res.import_summary
      pushToast(
        'success',
        `Imported ${s.chunks_imported} chunks, ${s.character_sheets_imported} sheets, ${s.keyframes_imported} KF, ${s.rendered_clips_imported} clips!`,
      )
    } catch (err: any) {
      pushToast('error', `Import failed: ${err.message}`)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-lg rounded-xl bg-[#131725] border border-[#2a314c] shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-[#23283d]">
          <h2 className="text-sm font-semibold text-white">Create or Import Videepo Project</h2>
          <button onClick={() => setOpen(false)} className="text-slate-400 hover:text-white cursor-pointer">
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Mode Tabs */}
        {isAdmin && (
        <div className="grid grid-cols-2 border-b border-[#23283d] bg-[#0e111b]">
          <button
            onClick={() => setTab('new')}
            className={`py-2.5 text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer border-b-2 transition-colors ${
              tab === 'new'
                ? 'border-violet-500 text-white bg-[#141827]'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            }`}
          >
            <FolderPlus className="w-3.5 h-3.5" />
            Fresh Project
          </button>
          <button
            onClick={() => setTab('import')}
            className={`py-2.5 text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer border-b-2 transition-colors ${
              tab === 'import'
                ? 'border-violet-500 text-white bg-[#141827]'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            }`}
          >
            <FolderInput className="w-3.5 h-3.5" />
            Import Episode Workspace
          </button>
        </div>
        )}

        {tab === 'new' ? (
          <form onSubmit={handleCreate} className="p-5 space-y-4">
            <div>
              <label className="block text-xs text-slate-300 mb-1">Project Name</label>
              <input
                value={freshName}
                onChange={(e) => setFreshName(e.target.value)}
                placeholder="e.g. Episode 01 — Director's Cut"
                required
                className="w-full px-3 py-2 rounded-md bg-[#0c0f18] border border-[#2a314a] text-sm text-white focus:outline-none focus:border-violet-500"
              />
            </div>

            <div>
              <label className="block text-xs text-slate-300 mb-1.5">Workflow Mode</label>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => setProjectMode('restyle')}
                  className={`p-2.5 rounded-lg border text-left transition cursor-pointer ${
                    projectMode === 'restyle'
                      ? 'bg-violet-500/15 border-violet-400/60 text-white'
                      : 'bg-[#0c0f18] border-[#262e49] text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <div className="text-xs font-semibold">Generative Restyle</div>
                  <div className="text-[10px] text-slate-400 mt-0.5">
                    4-swimlane AI restyle (auto 720p proxy on upload)
                  </div>
                </button>
                <button
                  type="button"
                  onClick={() => setProjectMode('upscale_only')}
                  className={`p-2.5 rounded-lg border text-left transition cursor-pointer ${
                    projectMode === 'upscale_only'
                      ? 'bg-emerald-500/15 border-emerald-400/60 text-white'
                      : 'bg-[#0c0f18] border-[#262e49] text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <div className="text-xs font-semibold">Upscale &amp; Restore Only</div>
                  <div className="text-[10px] text-slate-400 mt-0.5">
                    Direct SeedVR2 7B / 4× upscale to 1080p–4K
                  </div>
                </button>
              </div>
            </div>

            {!isAdmin && (
              <div className="p-2.5 rounded-lg bg-[#0d111d] border border-[#232c47] text-[11px] text-slate-300 leading-relaxed">
                {projectMode === 'upscale_only'
                  ? 'Uses SeedVR2 7B Sharp (FP16) — our highest-quality video restoration & upscaling engine — with 1:1 original audio preservation.'
                  : 'Uses FLUX.2 [dev] for stylized keyframes and LTX-2.3 22B for motion-locked video clips. Uploads automatically size to a fast 720p working proxy.'}
              </div>
            )}

            {isAdmin && projectMode === 'restyle' && (
              <>
            <div className="grid grid-cols-3 gap-3">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Width</label>
                <input
                  type="number"
                  step={16}
                  value={width}
                  onChange={(e) => setWidth(Number(e.target.value))}
                  className="w-full px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Height</label>
                <input
                  type="number"
                  step={16}
                  value={height}
                  onChange={(e) => setHeight(Number(e.target.value))}
                  className="w-full px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Working FPS</label>
                <input
                  type="number"
                  step={1}
                  value={fps}
                  onChange={(e) => setFps(Number(e.target.value))}
                  className="w-full px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Default Image Model</label>
                <select
                  value={imageModel}
                  onChange={(e) => setImageModel(e.target.value as ImageModelId)}
                  className="w-full px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                >
                  <option value="flux2_dev">FLUX.2 [dev] (Default)</option>
                  <option value="qwen_edit_2511">Qwen-Image-Edit-2511</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Default Video Model</label>
                <select
                  value={videoModel}
                  onChange={(e) => {
                    const nextModel = e.target.value as VideoModelId
                    setVideoModel(nextModel)
                    if (nextModel === 'minimax_h3' && maxChunkFrames === 161) {
                      setMaxChunkFrames(0)
                    } else if (nextModel === 'ltx23' && (maxChunkFrames === 124 || maxChunkFrames === 0)) {
                      setMaxChunkFrames(161)
                    }
                  }}
                  className="w-full px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                >
                  <option value="ltx23">LTX-2.3 22B (Default)</option>
                  <option value="minimax_h3">MiniMax H3 ref2va (FFP + Multi-Ref)</option>
                  <option value="wan22_vace">Wan 2.2 Fun VACE 14B</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Shot Boundary Detector</label>
                <select
                  value={detector}
                  onChange={(e) => setDetector(e.target.value as ShotDetectorId)}
                  className="w-full px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                >
                  <option value="transnetv2">TransNetV2 Neural ONNX (Default · 0 VRAM)</option>
                  <option value="adaptive">PySceneDetect Adaptive</option>
                  <option value="content">PySceneDetect Content</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Max Chunk Cap</label>
                <select
                  value={maxChunkFrames}
                  onChange={(e) => setMaxChunkFrames(Number(e.target.value))}
                  className="w-full px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                >
                  <option value={0}>Pure Camera Shots (No Sub-Splits · Auto-Tiled)</option>
                  <option value={124}>124f (~7.8s · MiniMax H3 17k+5 Single-Tile)</option>
                  <option value={107}>107f (~6.7s · MiniMax H3 Action)</option>
                  <option value={141}>141f (~8.8s · MiniMax H3 Long)</option>
                  <option value={161}>161f (~10.1s · LTX-2.3 8k+1 Default)</option>
                  <option value={121}>121f (~7.6s · LTX-2.3)</option>
                  <option value={201}>201f (~12.6s · LTX-2.3 Long)</option>
                  <option value={81}>81f (~5.1s · Legacy)</option>
                </select>
              </div>
            </div>
              </>
            )}

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setOpen(false)}
                className="px-3.5 py-1.5 rounded-md text-xs text-slate-300 hover:bg-[#1e2336] cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={busy}
                className="px-4 py-1.5 rounded-md text-xs font-medium bg-violet-600 hover:bg-violet-500 text-white disabled:opacity-50 cursor-pointer"
              >
                {busy ? 'Creating...' : 'Create Project'}
              </button>
            </div>
          </form>
        ) : (
          <form onSubmit={handleImport} className="p-5 space-y-4">
            <p className="text-xs text-slate-400 leading-relaxed">
              Non-destructively import an existing <code className="text-violet-300">legacy_studio_work</code>{' '}
              workspace (<code className="text-slate-300">manifest.json</code>,{' '}
              <code className="text-slate-300">scene_refs.json</code>, character sheets, keyframes, and clips).
            </p>
            <div>
              <label className="block text-xs text-slate-300 mb-1">Project Name</label>
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
                className="w-full px-3 py-2 rounded-md bg-[#0c0f18] border border-[#2a314a] text-sm text-white focus:outline-none focus:border-violet-500"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-300 mb-1">Existing Workspace Directory</label>
              <input
                value={workDir}
                onChange={(e) => setWorkDir(e.target.value)}
                required
                className="w-full px-3 py-2 rounded-md bg-[#0c0f18] border border-[#2a314a] text-xs font-mono text-slate-200 focus:outline-none focus:border-violet-500"
              />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Default New Keyframes</label>
                <select
                  value={imageModel}
                  onChange={(e) => setImageModel(e.target.value as ImageModelId)}
                  className="w-full px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                >
                  <option value="flux2_dev">FLUX.2 [dev] (Default)</option>
                  <option value="qwen_edit_2511">Qwen-Image-Edit-2511</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Default New Videos</label>
                <select
                  value={videoModel}
                  onChange={(e) => {
                    const nextModel = e.target.value as VideoModelId
                    setVideoModel(nextModel)
                    if (nextModel === 'minimax_h3' && maxChunkFrames === 161) {
                      setMaxChunkFrames(0)
                    } else if (nextModel === 'ltx23' && (maxChunkFrames === 124 || maxChunkFrames === 0)) {
                      setMaxChunkFrames(161)
                    }
                  }}
                  className="w-full px-2.5 py-1.5 rounded bg-[#0c0f18] border border-[#2a314a] text-xs text-white"
                >
                  <option value="ltx23">LTX-2.3 22B (Default)</option>
                  <option value="minimax_h3">MiniMax H3 ref2va (FFP + Multi-Ref)</option>
                  <option value="wan22_vace">Wan 2.2 Fun VACE 14B</option>
                </select>
              </div>
            </div>

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setOpen(false)}
                className="px-3.5 py-1.5 rounded-md text-xs text-slate-300 hover:bg-[#1e2336] cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={busy}
                className="px-4 py-1.5 rounded-md text-xs font-medium bg-violet-600 hover:bg-violet-500 text-white disabled:opacity-50 cursor-pointer"
              >
                {busy ? 'Importing...' : 'Import Workspace'}
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  )
}
