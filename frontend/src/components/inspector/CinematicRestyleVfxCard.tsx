import { useRef, useState } from 'react'
import {
  CheckCircle2,
  ClipboardCopy,
  Cpu,
  FileCheck2,
  Loader2,
  Sparkles,
  Square,
  Upload,
  AlertTriangle,
} from 'lucide-react'
import { api } from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'
import type { Chunk, Project, VfxVerifyReport } from '../../types/videepo'

interface Props {
  project: Project
  chunk: Chunk
  onChunkUpdated: (c: Chunk) => void
  onToast: (kind: 'info' | 'success' | 'error', msg: string) => void
}

export function CinematicRestyleVfxCard({ project, chunk, onChunkUpdated, onToast }: Props) {
  const jobs = useVideepoStore((s) => s.jobs)
  const [verifying, setVerifying] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [copying, setCopying] = useState(false)
  const [queueingVfx, setQueueingVfx] = useState<'local' | 'astra' | null>(null)
  const [localPreset, setLocalPreset] = useState<'standard' | 'cinema'>('standard')
  const [liveReport, setLiveReport] = useState<VfxVerifyReport | null>(null)
  const [showIssues, setShowIssues] = useState(false)
  const fileRef = useRef<HTMLInputElement | null>(null)

  const activeTake = chunk.video_takes.find((t) => t.is_active) || chunk.video_takes[0] || null
  const savedReport: VfxVerifyReport | null =
    liveReport || (activeTake?.params?.vfx_verify as VfxVerifyReport | undefined) || null

  const vfxJobsForChunk = jobs.filter(
    (j) =>
      j.chunk_id === chunk.id &&
      (j.job_type === 'vfx_restyle' || j.job_type === 'local_vfx'),
  )
  const activeVfxJob = vfxJobsForChunk.find(
    (j) => j.status === 'queued' || j.status === 'running',
  )
  const latestVfxJob = activeVfxJob || vfxJobsForChunk[0] || null
  const jobLabel = (jobType: string) =>
    jobType === 'local_vfx' ? 'Local Flow-VFX' : 'Astra Code-VFX'

  const handleQueueLocalVfx = async () => {
    setQueueingVfx('local')
    try {
      await api.queueLocalVfx(project.id, {
        chunk_ids: [chunk.id],
        quality_preset: localPreset,
        max_keys: localPreset === 'cinema' ? 18 : 6,
      })
      onToast(
        'success',
        `Queued Local Flow-VFX v4 [${localPreset === 'cinema' ? 'Cinema Dense' : 'Standard'}] (#${String(chunk.chunk_index).padStart(4, '0')}) — 0 cloud tokens`,
      )
    } catch (err: any) {
      onToast('error', err.message || 'Failed to queue Local Flow-VFX')
    } finally {
      setQueueingVfx(null)
    }
  }

  const handleQueueAstraVfx = async () => {
    setQueueingVfx('astra')
    try {
      await api.queueVfxRestyle(project.id, { chunk_ids: [chunk.id] })
      onToast(
        'success',
        `Queued Astra Code-VFX (#${String(chunk.chunk_index).padStart(4, '0')}) using cinematic-restyle`,
      )
    } catch (err: any) {
      onToast('error', err.message || 'Failed to queue Astra Code-VFX')
    } finally {
      setQueueingVfx(null)
    }
  }

  const handleVerify = async () => {
    if (!activeTake) return
    setVerifying(true)
    try {
      const res = await api.verifyChunkVfx(chunk.id, activeTake.id)
      setLiveReport(res.verification)
      onChunkUpdated(res.chunk)
      onToast(
        res.verification.ok ? 'success' : 'info',
        res.verification.summary,
      )
    } catch (err: any) {
      onToast('error', err.message || 'Verification failed')
    } finally {
      setVerifying(false)
    }
  }

  const handleUploadFile = async (file: File) => {
    setUploading(true)
    try {
      const res = await api.uploadChunkVideoTake(chunk.id, file)
      setLiveReport(res.verification || null)
      onChunkUpdated(res.chunk)
      onToast(
        'success',
        `Imported "${file.name}" as active v${res.version} (${
          res.verification?.ok ? 'Clock & Color Verified' : 'Normalized'
        })`,
      )
    } catch (err: any) {
      onToast('error', err.message || 'Clip upload failed')
    } finally {
      setUploading(false)
      if (fileRef.current) fileRef.current.value = ''
    }
  }

  const handleCopyContract = async () => {
    setCopying(true)
    try {
      const contract = await api.getChunkVfxContract(chunk.id, { include_timeline: false })
      const text = `${contract.brief}\n\n--- SHOT CONTRACT (${contract.job_id}) ---\n${JSON.stringify(
        {
          job_id: contract.job_id,
          input: contract.input,
          source_sha256: contract.source_sha256,
          locks: contract.locks,
          timeline: contract.timeline,
          subjects: contract.subjects.map((s) => ({
            id: s.id,
            name: s.name,
            reference_frame: s.reference_frame,
            first_visible: s.first_visible,
            last_visible: s.last_visible,
          })),
          deliverable: contract.deliverable,
        },
        null,
        2,
      )}`
      await navigator.clipboard.writeText(text)
      onToast('success', `Copied Shot Contract & brief for #${String(chunk.chunk_index).padStart(4, '0')}`)
    } catch (err: any) {
      onToast('error', err.message || 'Failed to build Shot Contract')
    } finally {
      setCopying(false)
    }
  }

  const badgeClass = (ok: boolean) =>
    ok
      ? 'px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/35 text-[9px] font-medium'
      : 'px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-200 border border-amber-500/35 text-[9px] font-medium'

  return (
    <div className="p-2.5 rounded-lg bg-[#14192a] border border-cyan-500/30 space-y-2">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[10px] uppercase tracking-wider text-cyan-300 font-semibold flex items-center gap-1">
          <FileCheck2 className="w-3.5 h-3.5" />
          Cinematic Restyle &amp; VFX Tools
        </span>
        <span className="text-[9px] text-slate-400 font-mono">FLUX.2 Cinema VFX</span>
      </div>

      {/* Primary VFX Actions: 100% Local Flow-VFX vs Astra Code-VFX */}
      {activeVfxJob ? (
        <button
          type="button"
          onClick={() => api.stopJob(activeVfxJob.id)}
          className="w-full py-1.5 px-2 rounded bg-rose-600/80 hover:bg-rose-500 text-white text-[11px] font-medium flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Square className="w-3 h-3 fill-current" />
          Stop {jobLabel(activeVfxJob.job_type)}
        </button>
      ) : (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-[10px] text-slate-400">
            <span>Local Flow-VFX v4 Density</span>
            <div className="inline-flex rounded bg-[#0c0f18] border border-slate-700/70 p-0.5">
              <button
                type="button"
                onClick={() => setLocalPreset('standard')}
                className={`px-1.5 py-0.5 rounded text-[9px] font-medium cursor-pointer ${
                  localPreset === 'standard'
                    ? 'bg-emerald-600/50 text-emerald-100'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Standard (2–6)
              </button>
              <button
                type="button"
                onClick={() => setLocalPreset('cinema')}
                title="Adaptive coverage-driven dense plates (up to 18-20 plates) for 180° orbits & heavy occlusions — 0 cloud tokens"
                className={`px-1.5 py-0.5 rounded text-[9px] font-medium cursor-pointer ${
                  localPreset === 'cinema'
                    ? 'bg-amber-500/40 text-amber-100'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Cinema (Dense)
              </button>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            disabled={queueingVfx !== null}
            onClick={handleQueueLocalVfx}
            title="100% Local GPU Flow-VFX v4 (0 cloud tokens): coverage-adaptive FLUX.2 plates + Jacobian occlusion inpainting + 3D LUT + dark-holdout cinema finish"
            className="py-1.5 px-2 rounded bg-gradient-to-r from-emerald-600/40 to-teal-600/40 hover:from-emerald-600/60 hover:to-teal-600/60 text-emerald-100 border border-emerald-400/40 text-[11px] font-medium flex items-center justify-center gap-1 cursor-pointer disabled:opacity-50"
          >
            {queueingVfx === 'local' ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <Cpu className="w-3 h-3 text-emerald-300" />
            )}
            Local Flow-VFX
          </button>

          <button
            type="button"
            disabled={queueingVfx !== null}
            onClick={handleQueueAstraVfx}
            title="Run adaptive Code-VFX compositor (OpenAI Astra or Google Gemini Pro per Studio Settings) with custom per-shot Python VFX script + local FLUX.2 atlases + BT.709 verify"
            className="py-1.5 px-2 rounded bg-gradient-to-r from-cyan-600/40 to-indigo-600/40 hover:from-cyan-600/60 hover:to-indigo-600/60 text-cyan-100 border border-cyan-400/40 text-[11px] font-medium flex items-center justify-center gap-1 cursor-pointer disabled:opacity-50"
          >
            {queueingVfx === 'astra' ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <Sparkles className="w-3 h-3 text-cyan-300" />
            )}
            Frontier Code-VFX
          </button>
          </div>
        </div>
      )}

      {/* Secondary Utility Actions */}
      <div className="grid grid-cols-3 gap-1">
        <label
          title="Import an external MP4 render (e.g. ChatGPT Astra web) with automatic BT.709 normalize and verification"
          className="py-1 px-1.5 rounded bg-[#182036] hover:bg-[#202b48] text-slate-200 border border-[#2c385c] text-[10px] font-medium flex items-center justify-center gap-1 cursor-pointer"
        >
          {uploading ? <Loader2 className="w-3 h-3 animate-spin text-cyan-300" /> : <Upload className="w-3 h-3 text-cyan-300" />}
          {uploading ? '...' : 'Upload'}
          <input
            ref={fileRef}
            type="file"
            accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.mkv,.webm"
            className="hidden"
            disabled={uploading}
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) handleUploadFile(f)
            }}
          />
        </label>

        <button
          type="button"
          disabled={!activeTake || verifying}
          onClick={handleVerify}
          title="Verify exact rational PTS, frame durations, geometry/SAR, and BT.709 color tags"
          className="py-1 px-1.5 rounded bg-[#161c2e] hover:bg-[#1e2640] text-emerald-200 border border-emerald-500/30 text-[10px] font-medium flex items-center justify-center gap-1 cursor-pointer disabled:opacity-40"
        >
          {verifying ? <Loader2 className="w-3 h-3 animate-spin" /> : <CheckCircle2 className="w-3 h-3 text-emerald-400" />}
          Verify
        </button>

        <button
          type="button"
          disabled={copying}
          onClick={handleCopyContract}
          title="Copy the cinematic-restyle Shot Contract JSON and directorial brief to clipboard"
          className="py-1 px-1.5 rounded bg-[#161c2e] hover:bg-[#1e2640] text-slate-200 border border-[#2b3454] text-[10px] font-medium flex items-center justify-center gap-1 cursor-pointer disabled:opacity-40"
        >
          {copying ? <Loader2 className="w-3 h-3 animate-spin" /> : <ClipboardCopy className="w-3 h-3 text-slate-300" />}
          Contract
        </button>
      </div>

      {latestVfxJob && (
        <div
          className={`text-[10px] rounded px-2 py-1.5 border space-y-1 ${
            latestVfxJob.status === 'running' || latestVfxJob.status === 'queued'
              ? latestVfxJob.job_type === 'local_vfx'
                ? 'text-emerald-100 bg-emerald-950/45 border-emerald-500/40'
                : 'text-cyan-100 bg-cyan-950/45 border-cyan-500/40'
              : latestVfxJob.status === 'failed'
                ? 'text-rose-200 bg-rose-950/45 border-rose-500/45'
                : latestVfxJob.status === 'completed'
                  ? 'text-emerald-200 bg-emerald-950/35 border-emerald-500/35'
                  : 'text-amber-200 bg-amber-950/35 border-amber-500/35'
          }`}
        >
          <div className="flex items-center justify-between gap-1.5">
            <span className="font-semibold flex items-center gap-1">
              {(latestVfxJob.status === 'running' || latestVfxJob.status === 'queued') && (
                <Loader2
                  className={`w-3 h-3 animate-spin shrink-0 ${
                    latestVfxJob.job_type === 'local_vfx' ? 'text-emerald-300' : 'text-cyan-300'
                  }`}
                />
              )}
              {latestVfxJob.status === 'failed' && (
                <AlertTriangle className="w-3 h-3 text-rose-400 shrink-0" />
              )}
              {latestVfxJob.status === 'completed' && (
                <CheckCircle2 className="w-3 h-3 text-emerald-400 shrink-0" />
              )}
              {jobLabel(latestVfxJob.job_type)}:{' '}
              {latestVfxJob.status === 'queued'
                ? 'Queued'
                : latestVfxJob.status === 'running'
                  ? 'Running'
                  : latestVfxJob.status === 'completed'
                    ? 'Completed'
                    : latestVfxJob.status === 'failed'
                      ? 'Failed'
                      : 'Stopped'}
            </span>
            {latestVfxJob.progress_total > 0 && (latestVfxJob.status === 'running' || latestVfxJob.status === 'queued') && (
              <span
                className={`font-mono text-[9px] ${
                  latestVfxJob.job_type === 'local_vfx' ? 'text-emerald-300' : 'text-cyan-300'
                }`}
              >
                {latestVfxJob.progress_current}/{latestVfxJob.progress_total}
              </span>
            )}
          </div>
          {latestVfxJob.stage_label && latestVfxJob.status !== 'failed' && (
            <div className="text-[10px] opacity-90 break-words">{latestVfxJob.stage_label}</div>
          )}
          {latestVfxJob.status === 'failed' && (
            <div className="text-[10px] text-rose-200/95 break-words">
              {latestVfxJob.error_message || latestVfxJob.stage_label || 'Job failed'}
            </div>
          )}
          {(latestVfxJob.status === 'running' || latestVfxJob.status === 'queued') && latestVfxJob.progress_total > 0 && (
            <div className="h-1 w-full rounded bg-black/40 overflow-hidden">
              <div
                className={`h-full transition-all duration-300 ${
                  latestVfxJob.job_type === 'local_vfx' ? 'bg-emerald-400' : 'bg-cyan-400'
                }`}
                style={{
                  width: `${Math.max(8, Math.min(100, Math.round((latestVfxJob.progress_current / latestVfxJob.progress_total) * 100)))}%`,
                }}
              />
            </div>
          )}
        </div>
      )}

      {/* Inline Verification Summary */}
      {savedReport && (
        <div
          className={`p-2 rounded border space-y-1.5 ${
            savedReport.ok
              ? 'bg-emerald-950/30 border-emerald-500/35'
              : 'bg-amber-950/30 border-amber-500/35'
          }`}
        >
          <div className="flex items-center justify-between gap-1">
            <span
              className={`text-[10px] font-semibold flex items-center gap-1 ${
                savedReport.ok ? 'text-emerald-300' : 'text-amber-300'
              }`}
            >
              {savedReport.ok ? (
                <CheckCircle2 className="w-3 h-3 shrink-0" />
              ) : (
                <AlertTriangle className="w-3 h-3 shrink-0" />
              )}
              {savedReport.ok ? 'Exact Clock & Color Verified' : 'Verification Mismatch'}
            </span>
            <span className="text-[9px] font-mono text-slate-400">
              {savedReport.frames_compared}f
            </span>
          </div>

          <div className="flex flex-wrap gap-1">
            <span className={badgeClass(savedReport.timing_ok)}>PTS/Clock</span>
            <span className={badgeClass(savedReport.geometry_ok)}>Geometry</span>
            <span className={badgeClass(savedReport.color_ok)}>BT.709</span>
          </div>

          {!savedReport.ok && savedReport.issues && Object.keys(savedReport.issues).length > 0 && (
            <div>
              <button
                type="button"
                onClick={() => setShowIssues((v) => !v)}
                className="text-[10px] text-amber-300 underline cursor-pointer"
              >
                {showIssues ? 'Hide exact diff' : `Inspect ${Object.keys(savedReport.issues).length} issue(s)`}
              </button>
              {showIssues && (
                <pre className="mt-1 p-1.5 rounded bg-black/50 text-[9px] font-mono text-amber-100/90 overflow-x-auto max-h-32">
                  {JSON.stringify(savedReport.issues, null, 2)}
                </pre>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
