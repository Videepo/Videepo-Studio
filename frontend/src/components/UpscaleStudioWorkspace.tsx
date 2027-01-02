import { useEffect, useRef, useState } from 'react'
import {
  CheckCircle2,
  Download,
  Film,
  Loader2,
  Play,
  Sparkles,
  Trash2,
  Upload,
  Wand2,
  AlertCircle,
} from 'lucide-react'
import { api, mediaUrl } from '../api/client'
import { useVideepoStore } from '../store/useVideepoStore'
import type { Project, UpscaleRun } from '../types/videepo'

const ENGINES = [
  {
    id: 'seedvr2_7b_sharp' as const,
    name: 'SeedVR2 7B Sharp (FP16)',
    badge: 'Recommended · Cinema / 3D / AI Video',
    desc: 'One-step diffusion video restorer with temporal chunk crossfading and color lock. Restores crisp micro-detail with zero flicker.',
  },
  {
    id: 'realesrgan_anime' as const,
    name: 'Real-ESRGAN Anime 6B (4×)',
    badge: '2D Animation & Game Art',
    desc: 'Pixel-faithful crisp line-art upscaling with zero AI hallucination — preserves clean 2D artwork, text, and HUDs.',
  },
  {
    id: 'ultrasharp_4x' as const,
    name: '4× UltraSharp',
    badge: 'Clean Graphics & Live Footage',
    desc: 'Fast general-purpose 4× pixel upscaler for crisp non-generative enhancement.',
  },
]

const TARGETS = [
  { id: '1080p' as const, label: '1080p Full HD' },
  { id: '1440p' as const, label: '1440p (2K)' },
  { id: '4k' as const, label: '4K Ultra HD' },
  { id: '2x' as const, label: '2× Native' },
]

const COLOR_MODES = [
  { id: 'lab' as const, label: 'LAB (Balanced)' },
  { id: 'wavelet' as const, label: 'Wavelet (Crisp)' },
  { id: 'adain' as const, label: 'AdaIN' },
  { id: 'none' as const, label: 'None' },
]

function fmtBytes(n: number) {
  if (!n) return ''
  if (n > 1024 * 1024 * 1024) return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`
  return `${(n / (1024 * 1024)).toFixed(1)} MB`
}

export function UpscaleStudioWorkspace({ project }: { project: Project }) {
  const jobs = useVideepoStore((s) => s.jobs)
  const upsertProject = useVideepoStore((s) => s.upsertProject)
  const pushToast = useVideepoStore((s) => s.pushToast)
  const currentUser = useVideepoStore((s) => s.currentUser)
  const isAdmin = !currentUser || currentUser.role === 'admin'

  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const [uploading, setUploading] = useState(false)
  const [engine, setEngine] = useState<'seedvr2_7b_sharp' | 'realesrgan_anime' | 'ultrasharp_4x'>('seedvr2_7b_sharp')
  const [targetPreset, setTargetPreset] = useState<'1080p' | '1440p' | '4k' | '2x'>('4k')
  const [colorCorrection, setColorCorrection] = useState<'lab' | 'wavelet' | 'adain' | 'none'>('lab')
  const [starting, setStarting] = useState(false)
  const [runs, setRuns] = useState<UpscaleRun[]>([])
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null)

  const activeUpscaleJob = jobs.find(
    (j) =>
      j.project_id === project.id &&
      j.job_type === 'upscale' &&
      (j.status === 'running' || j.status === 'queued'),
  )

  const refreshRuns = async () => {
    try {
      const res = await api.listProjectUpscales(project.id)
      const items = res.items || []
      setRuns(items)
      if (!selectedRunId && items.length > 0) {
        const firstDone = items.find((r) => r.status === 'completed')
        if (firstDone) setSelectedRunId(firstDone.id)
      }
    } catch {
      setRuns([])
    }
  }

  useEffect(() => {
    refreshRuns()
  }, [project.id, activeUpscaleJob?.status])

  const handleUpload = async (file: File) => {
    setUploading(true)
    try {
      const updated = await api.uploadSourceVideo(project.id, file)
      upsertProject(updated)
      pushToast('success', `Uploaded "${file.name}" (${updated.source_meta.width}×${updated.source_meta.height})`)
    } catch (err: any) {
      pushToast('error', `Upload failed: ${err?.message || err}`)
    } finally {
      setUploading(false)
    }
  }

  const handleStartUpscale = async () => {
    setStarting(true)
    try {
      const res = await api.startProjectUpscale(project.id, {
        engine,
        target_preset: targetPreset,
        color_correction: colorCorrection,
      })
      pushToast('info', `Queued ${engine} upscale → ${res.run.target_width}×${res.run.target_height}`)
      await refreshRuns()
    } catch (err: any) {
      pushToast('error', err?.message || 'Failed to start upscale')
    } finally {
      setStarting(false)
    }
  }

  const handleDeleteRun = async (runId: string) => {
    try {
      await api.deleteProjectUpscale(project.id, runId)
      if (selectedRunId === runId) setSelectedRunId(null)
      await refreshRuns()
      pushToast('success', 'Deleted upscale output')
    } catch (err: any) {
      pushToast('error', err?.message || 'Delete failed')
    }
  }

  const activeRun = runs.find((r) => r.id === selectedRunId && r.status === 'completed') || null
  const hasSource = Boolean(project.source_video_path)

  return (
    <main className="flex-1 min-w-0 overflow-y-auto studio-dot-grid p-6">
      <div className="max-w-6xl mx-auto space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <span className="px-2 py-0.5 rounded bg-emerald-500/15 border border-emerald-400/40 text-emerald-200 text-[10px] font-semibold uppercase tracking-wider">
                Upscale &amp; Restore Mode
              </span>
              <h1 className="text-lg font-semibold text-white">{project.name}</h1>
            </div>
            <p className="text-xs text-slate-400 mt-1">
              Direct GPU video upscaling &amp; restoration with 1:1 original audio remux — no generative restyling or chunk tagging required.
            </p>
          </div>
          <div>
            <input
              ref={fileInputRef}
              type="file"
              accept="video/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0]
                if (f) handleUpload(f)
                e.target.value = ''
              }}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={uploading}
              className="px-3.5 py-2 rounded-lg bg-[#182038] hover:bg-[#222c4a] border border-[#2f3d63] text-xs font-medium text-slate-100 flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              {uploading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Upload className="w-3.5 h-3.5 text-cyan-300" />}
              {hasSource ? 'Replace Source Video' : 'Upload Source Video'}
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Left: Source Video & Settings */}
          <div className="lg:col-span-5 space-y-4">
            <div className="rounded-xl bg-[#121625] border border-[#252d47] p-4 space-y-3">
              <div className="flex items-center justify-between">
                <div className="text-xs font-semibold text-cyan-300 flex items-center gap-1.5">
                  <Film className="w-3.5 h-3.5" />
                  1. Source Video
                </div>
                {hasSource && project.source_meta?.width && (
                  <span className="text-[11px] font-mono text-slate-300">
                    {project.source_meta.width}×{project.source_meta.height} ·{' '}
                    {project.source_meta.fps ? project.source_meta.fps.toFixed(2) : '?'}fps
                  </span>
                )}
              </div>

              {hasSource ? (
                <div className="space-y-2">
                  <video
                    controls
                    src={mediaUrl.sourceVideo(project.id, project.updated_at)}
                    className="w-full rounded-lg bg-black max-h-56 object-contain border border-[#222a44]"
                  />
                  <div className="text-[11px] text-slate-400 flex items-center justify-between">
                    <span className="truncate">{project.source_meta?.filename || 'Source MP4'}</span>
                    <span>
                      {project.source_meta?.duration ? `${project.source_meta.duration.toFixed(1)}s` : ''} ·{' '}
                      {project.source_meta?.has_audio ? 'Audio Ready' : 'No Audio'}
                    </span>
                  </div>
                </div>
              ) : (
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={uploading}
                  className="w-full py-10 rounded-lg border border-dashed border-[#344068] bg-[#0c101c] hover:bg-[#101627] text-center space-y-2 cursor-pointer"
                >
                  <Upload className="w-6 h-6 text-cyan-400 mx-auto" />
                  <div className="text-xs font-medium text-slate-200">
                    {uploading ? 'Uploading video...' : 'Click to upload a video to upscale'}
                  </div>
                  <div className="text-[11px] text-slate-500">MP4, MOV, MKV, WebM — original audio preserved 1:1</div>
                </button>
              )}
            </div>

            <div className="rounded-xl bg-[#121625] border border-[#252d47] p-4 space-y-4">
              <div className="text-xs font-semibold text-violet-300 flex items-center gap-1.5">
                <Wand2 className="w-3.5 h-3.5" />
                2. Upscale &amp; Restore Settings
              </div>

              <div className="space-y-2">
                {(isAdmin ? ENGINES : ENGINES.filter((e) => e.id === 'seedvr2_7b_sharp')).map((eng) => (
                  <button
                    key={eng.id}
                    type="button"
                    onClick={() => setEngine(eng.id)}
                    className={`w-full text-left p-2.5 rounded-lg border transition cursor-pointer ${
                      engine === eng.id
                        ? 'bg-violet-500/15 border-violet-400/60'
                        : 'bg-[#0d111e] border-[#232b45] hover:border-[#344068]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-white">{eng.name}</span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#182038] text-cyan-200 border border-[#2a3659]">
                        {eng.badge}
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-400 mt-1 leading-snug">{eng.desc}</p>
                  </button>
                ))}
              </div>

              <div>
                <div className="text-[11px] text-slate-300 mb-1.5 font-medium">Target Resolution</div>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                  {TARGETS.map((t) => (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => setTargetPreset(t.id)}
                      className={`py-1.5 px-2 rounded-lg text-[11px] font-medium border cursor-pointer ${
                        targetPreset === t.id
                          ? 'bg-emerald-500/20 text-emerald-100 border-emerald-400/60'
                          : 'bg-[#0d111e] text-slate-300 border-[#252d48]'
                      }`}
                    >
                      {t.label}
                    </button>
                  ))}
                </div>
              </div>

              {engine === 'seedvr2_7b_sharp' && (
                <div>
                  <div className="text-[11px] text-slate-300 mb-1.5 font-medium">Color Lock Method</div>
                  <div className="grid grid-cols-4 gap-1.5">
                    {COLOR_MODES.map((c) => (
                      <button
                        key={c.id}
                        type="button"
                        onClick={() => setColorCorrection(c.id)}
                        className={`py-1 px-2 rounded text-[11px] border cursor-pointer ${
                          colorCorrection === c.id
                            ? 'bg-cyan-500/20 text-cyan-100 border-cyan-400/50'
                            : 'bg-[#0d111e] text-slate-400 border-[#252d48]'
                        }`}
                      >
                        {c.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {activeUpscaleJob && (
                <div className="p-3 rounded-lg bg-violet-950/45 border border-violet-500/40 space-y-1.5">
                  <div className="flex items-center justify-between text-xs text-violet-100">
                    <span className="flex items-center gap-1.5">
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-violet-300" />
                      {activeUpscaleJob.stage_label || 'Upscaling...'}
                    </span>
                    {activeUpscaleJob.progress_total > 0 && (
                      <span className="font-mono text-[11px] text-violet-300">
                        {activeUpscaleJob.progress_current}/{activeUpscaleJob.progress_total}
                      </span>
                    )}
                  </div>
                  <div className="w-full h-1.5 rounded-full bg-[#1a2038] overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-violet-500 to-emerald-400 transition-all"
                      style={{
                        width:
                          activeUpscaleJob.progress_total > 0
                            ? `${Math.max(8, Math.round((activeUpscaleJob.progress_current / activeUpscaleJob.progress_total) * 100))}%`
                            : '15%',
                      }}
                    />
                  </div>
                </div>
              )}

              <button
                type="button"
                onClick={handleStartUpscale}
                disabled={!hasSource || starting || Boolean(activeUpscaleJob)}
                className="w-full py-2.5 rounded-lg bg-gradient-to-r from-violet-600 to-emerald-600 hover:from-violet-500 hover:to-emerald-500 disabled:opacity-50 text-white text-xs font-semibold flex items-center justify-center gap-2 cursor-pointer shadow-lg shadow-violet-500/20"
              >
                <Sparkles className="w-4 h-4" />
                {starting || activeUpscaleJob ? 'Upscaling in Progress...' : 'Run Upscale & Restore'}
              </button>
            </div>
          </div>

          {/* Right: Output Preview & History */}
          <div className="lg:col-span-7 space-y-4">
            <div className="rounded-xl bg-[#121625] border border-[#252d47] p-4 space-y-3">
              <div className="flex items-center justify-between">
                <div className="text-xs font-semibold text-emerald-300 flex items-center gap-1.5">
                  <Play className="w-3.5 h-3.5" />
                  3. Upscaled Output Preview
                </div>
                {activeRun && (
                  <a
                    href={mediaUrl.upscaleVideo(project.id, activeRun.id, true)}
                    download
                    className="px-3 py-1 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center gap-1.5"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Download MP4 ({fmtBytes(activeRun.file_size_bytes)})
                  </a>
                )}
              </div>

              {activeRun ? (
                <div className="space-y-2">
                  <video
                    key={activeRun.id}
                    controls
                    src={mediaUrl.upscaleVideo(project.id, activeRun.id)}
                    className="w-full rounded-lg bg-black max-h-[420px] object-contain border border-[#222a44]"
                  />
                  <div className="text-[11px] text-slate-300 flex flex-wrap items-center justify-between gap-2">
                    <span>
                      <strong className="text-white">{activeRun.engine}</strong> · {activeRun.target_width}×
                      {activeRun.target_height} ({activeRun.target_preset})
                    </span>
                    <span className="text-slate-400">
                      {activeRun.duration_sec.toFixed(1)}s · {fmtBytes(activeRun.file_size_bytes)}
                    </span>
                  </div>
                </div>
              ) : (
                <div className="py-20 rounded-lg bg-[#0b0e18] border border-[#20273e] text-center space-y-2">
                  <Sparkles className="w-7 h-7 text-slate-600 mx-auto" />
                  <div className="text-xs text-slate-400">
                    Your upscaled video will appear here for instant playback &amp; download.
                  </div>
                </div>
              )}
            </div>

            <div className="rounded-xl bg-[#121625] border border-[#252d47] p-4 space-y-2.5">
              <div className="text-xs font-semibold text-slate-200">Upscale History ({runs.length})</div>
              {runs.length === 0 ? (
                <div className="text-xs text-slate-500">No upscale runs yet on this project.</div>
              ) : (
                <div className="space-y-2">
                  {runs.map((r) => (
                    <div
                      key={r.id}
                      onClick={() => r.status === 'completed' && setSelectedRunId(r.id)}
                      className={`p-2.5 rounded-lg border flex items-center justify-between gap-3 text-xs transition ${
                        selectedRunId === r.id
                          ? 'bg-emerald-950/30 border-emerald-500/50'
                          : 'bg-[#0d111e] border-[#222a44] hover:border-[#344068]'
                      } ${r.status === 'completed' ? 'cursor-pointer' : ''}`}
                    >
                      <div className="min-w-0 space-y-0.5">
                        <div className="flex items-center gap-2 flex-wrap">
                          {r.status === 'completed' ? (
                            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                          ) : r.status === 'failed' ? (
                            <AlertCircle className="w-3.5 h-3.5 text-rose-400 shrink-0" />
                          ) : (
                            <Loader2 className="w-3.5 h-3.5 text-violet-400 animate-spin shrink-0" />
                          )}
                          <span className="font-semibold text-white">{r.engine}</span>
                          <span className="font-mono text-[11px] text-cyan-300">
                            {r.target_width}×{r.target_height}
                          </span>
                          <span className="text-[10px] text-slate-400">{r.source_label}</span>
                        </div>
                        {r.error_message && (
                          <div className="text-[11px] text-rose-300 truncate">{r.error_message}</div>
                        )}
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        {r.status === 'completed' && (
                          <a
                            href={mediaUrl.upscaleVideo(project.id, r.id, true)}
                            download
                            onClick={(e) => e.stopPropagation()}
                            className="p-1.5 rounded bg-emerald-600/25 hover:bg-emerald-600/45 text-emerald-200 border border-emerald-500/35"
                            title="Download MP4"
                          >
                            <Download className="w-3.5 h-3.5" />
                          </a>
                        )}
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation()
                            handleDeleteRun(r.id)
                          }}
                          className="p-1.5 rounded bg-rose-500/15 hover:bg-rose-500/30 text-rose-300 border border-rose-500/30 cursor-pointer"
                          title="Delete run"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </main>
  )
}
