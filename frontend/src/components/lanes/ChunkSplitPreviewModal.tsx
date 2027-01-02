import { useEffect, useState } from 'react'
import { AlertTriangle, ChevronLeft, ChevronRight, Loader2, Scissors, X } from 'lucide-react'
import { api, type ChunkSplitPreview } from '../../api/client'
import { formatTimecode, useVideepoStore } from '../../store/useVideepoStore'

export function ChunkSplitPreviewPanel({
  projectId,
  chunkId,
  chunkIndex,
  initialSplitFrame,
  reason,
  onSplitComplete,
}: {
  projectId: string
  chunkId: string
  chunkIndex: number
  initialSplitFrame?: number | null
  reason?: string
  onSplitComplete: (result: { part_a_chunk_id: string; part_b_chunk_id: string; part_a_index: number; part_b_index: number }) => void
}) {
  const pushToast = useVideepoStore((s) => s.pushToast)
  const selectProject = useVideepoStore((s) => s.selectProject)
  const setInspector = useVideepoStore((s) => s.setInspector)
  const currentUser = useVideepoStore((s) => s.currentUser)

  const [preview, setPreview] = useState<ChunkSplitPreview | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [splitting, setSplitting] = useState(false)
  const [preserveTakes, setPreserveTakes] = useState(true)

  const fetchPreview = async (frame?: number | null) => {
    setLoading(true)
    setError(null)
    try {
      const res = await api.getChunkSplitPreview(projectId, chunkId, frame ?? undefined)
      setPreview(res)
    } catch (err: any) {
      setError(err.message || 'Could not load split preview')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchPreview(initialSplitFrame)
  }, [projectId, chunkId, initialSplitFrame])

  const handleNudge = (delta: number) => {
    if (!preview) return
    const next = Math.max(preview.min_split_frame, Math.min(preview.max_split_frame, preview.split_frame + delta))
    if (next !== preview.split_frame) {
      fetchPreview(next)
    }
  }

  const handleExecuteSplit = async () => {
    if (!preview) return
    setSplitting(true)
    try {
      const res = await api.splitChunk(projectId, chunkId, {
        split_frame: preview.split_frame,
        preserve_part_a_takes: preserveTakes,
      })
      await selectProject(projectId)
      setInspector({ kind: 'source_chunk', chunkId: res.part_a_chunk_id })
      pushToast(
        'success',
        `Split #${String(chunkIndex).padStart(4, '0')} at frame ${res.split_frame} → #${String(res.part_a_index).padStart(4, '0')} (${res.part_a_frames}f) + #${String(res.part_b_index).padStart(4, '0')} (${res.part_b_frames}f)`,
      )
      onSplitComplete(res)
    } catch (err: any) {
      pushToast('error', err.message || 'Chunk split failed')
    } finally {
      setSplitting(false)
    }
  }

  if (loading && !preview) {
    return (
      <div className="p-4 rounded-lg bg-[#0d1222] border border-cyan-500/30 flex items-center justify-center gap-2 text-xs text-cyan-200">
        <Loader2 className="w-4 h-4 animate-spin" />
        Detecting cut boundary &amp; rendering preview...
      </div>
    )
  }

  if (error) {
    return (
      <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/35 text-xs text-rose-200">
        {error}
      </div>
    )
  }

  if (!preview) return null

  const isAdmin = !currentUser || currentUser.role === 'admin'

  return (
    <div className="p-3 rounded-lg bg-[#0e1426] border border-cyan-500/40 space-y-2.5 text-[11px]">
      <div className="flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-1.5 text-cyan-200 font-semibold">
          <Scissors className="w-3.5 h-3.5 text-cyan-400" />
          <span>
            Split Chunk #{String(chunkIndex).padStart(4, '0')} at Frame {preview.split_frame} ({formatTimecode(preview.split_sec)})
          </span>
        </div>
        {isAdmin && (
          <span className="px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 text-[10px] font-mono">
            MAD {preview.mad_score} · {preview.total_frames}f @ {preview.fps}fps
          </span>
        )}
      </div>

      {reason && <p className="text-[11px] text-slate-300 leading-snug">{reason}</p>}

      {preview.active_jobs_blocking && (
        <div className="p-2 rounded bg-amber-500/15 border border-amber-400/40 text-amber-200 flex items-center gap-2 text-[10px]">
          <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
          Jobs are currently queued or running on this project. Wait for them to finish before splitting.
        </div>
      )}

      {/* Side-by-side Before / After boundary frames */}
      <div className="grid grid-cols-2 gap-2">
        <div className="rounded bg-black/70 border border-[#263050] overflow-hidden">
          <div className="px-2 py-1 bg-[#141b30] border-b border-[#242e4d] flex items-center justify-between text-[10px]">
            <span className="font-semibold text-emerald-300">Part A · Last Frame</span>
            <span className="font-mono text-slate-400">
              f{preview.part_a.last_frame_idx} ({preview.part_a.frames}f)
            </span>
          </div>
          <img
            src={preview.part_a.last_frame_data_url}
            alt="Part A last frame"
            className="w-full h-32 object-contain bg-black"
          />
          <div className="px-2 py-1 text-[9px] font-mono text-slate-400 text-center">
            {formatTimecode(preview.part_a.start_sec)} – {formatTimecode(preview.part_a.end_sec)} ({preview.part_a.duration_sec}s)
          </div>
        </div>

        <div className="rounded bg-black/70 border border-[#263050] overflow-hidden">
          <div className="px-2 py-1 bg-[#141b30] border-b border-[#242e4d] flex items-center justify-between text-[10px]">
            <span className="font-semibold text-cyan-300">Part B · First Frame</span>
            <span className="font-mono text-slate-400">
              f{preview.part_b.first_frame_idx} ({preview.part_b.frames}f)
            </span>
          </div>
          <img
            src={preview.part_b.first_frame_data_url}
            alt="Part B first frame"
            className="w-full h-32 object-contain bg-black"
          />
          <div className="px-2 py-1 text-[9px] font-mono text-slate-400 text-center">
            {formatTimecode(preview.part_b.start_sec)} – {formatTimecode(preview.part_b.end_sec)} ({preview.part_b.duration_sec}s)
          </div>
        </div>
      </div>

      {/* Frame Nudge Controls & Top Cut Candidates */}
      <div className="flex items-center justify-between gap-2 flex-wrap pt-0.5">
        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={loading || preview.split_frame <= preview.min_split_frame}
            onClick={() => handleNudge(-1)}
            className="px-2 py-1 rounded bg-[#1a223b] hover:bg-[#243054] disabled:opacity-40 text-slate-200 border border-[#2c385e] text-[10px] font-mono flex items-center gap-0.5 cursor-pointer"
          >
            <ChevronLeft className="w-3 h-3" />
            -1f
          </button>
          <span className="px-2 py-1 rounded bg-[#0a0e1a] border border-[#242e4d] text-[10px] font-mono text-cyan-200 min-w-[68px] text-center">
            {loading ? '...' : `Frame ${preview.split_frame}`}
          </span>
          <button
            type="button"
            disabled={loading || preview.split_frame >= preview.max_split_frame}
            onClick={() => handleNudge(1)}
            className="px-2 py-1 rounded bg-[#1a223b] hover:bg-[#243054] disabled:opacity-40 text-slate-200 border border-[#2c385e] text-[10px] font-mono flex items-center gap-0.5 cursor-pointer"
          >
            +1f
            <ChevronRight className="w-3 h-3" />
          </button>
        </div>

        {preview.candidates.length > 0 && (
          <div className="flex items-center gap-1 flex-wrap">
            <span className="text-[9px] uppercase tracking-wider text-slate-400">Detected cuts:</span>
            {preview.candidates.slice(0, 3).map((c) => (
              <button
                key={c.frame_idx}
                type="button"
                onClick={() => fetchPreview(c.frame_idx)}
                className={`px-1.5 py-0.5 rounded text-[10px] font-mono border cursor-pointer ${
                  c.frame_idx === preview.split_frame
                    ? 'bg-cyan-500/25 text-cyan-100 border-cyan-400/70'
                    : 'bg-[#171e34] text-slate-300 border-[#283252] hover:border-cyan-400/50'
                }`}
              >
                f{c.frame_idx}
                {isAdmin ? ` (${c.mad_score})` : ''}
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="flex items-center justify-between gap-2 pt-1.5 border-t border-[#222c4a] flex-wrap">
        <label className="flex items-center gap-1.5 text-[10px] text-slate-300 cursor-pointer">
          <input
            type="checkbox"
            checked={preserveTakes}
            onChange={(e) => setPreserveTakes(e.target.checked)}
            className="accent-cyan-400"
          />
          Keep Part A Frame-0 keyframe takes
        </label>
        <button
          type="button"
          disabled={splitting || loading || preview.active_jobs_blocking}
          onClick={handleExecuteSplit}
          className="px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-40 text-white text-[11px] font-semibold flex items-center gap-1.5 cursor-pointer"
        >
          {splitting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Scissors className="w-3.5 h-3.5" />}
          {splitting ? 'Splitting...' : `Split Chunk at Frame ${preview.split_frame}`}
        </button>
      </div>
    </div>
  )
}

export function ChunkSplitPreviewModal({
  projectId,
  chunkId,
  chunkIndex,
  initialSplitFrame,
  onClose,
}: {
  projectId: string
  chunkId: string
  chunkIndex: number
  initialSplitFrame?: number | null
  onClose: () => void
}) {
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-[2px] p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-xl rounded-xl bg-[#121626] border border-cyan-500/40 shadow-2xl overflow-hidden text-slate-200"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-4 py-3 bg-[#181d32] border-b border-[#262e49] flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Scissors className="w-4 h-4 text-cyan-300" />
            <span className="text-xs font-semibold text-white">
              Split Source Chunk · #{String(chunkIndex).padStart(4, '0')}
            </span>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded hover:bg-white/10 text-slate-400 hover:text-white cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
        <div className="p-4">
          <ChunkSplitPreviewPanel
            projectId={projectId}
            chunkId={chunkId}
            chunkIndex={chunkIndex}
            initialSplitFrame={initialSplitFrame}
            onSplitComplete={onClose}
          />
        </div>
      </div>
    </div>
  )
}
