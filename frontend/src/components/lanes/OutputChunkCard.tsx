import { useRef, useState } from 'react'
import {
  AlertTriangle,
  Film,
  Image as ImageIcon,
  Link2,
  Loader2,
  Maximize2,
  MessageSquarePlus,
  Pause,
  Play,
  ShieldCheck,
  Sparkles,
  Square,
  Star,
  Volume2,
} from 'lucide-react'
import { api, mediaUrl } from '../../api/client'
import {
  formatTimecode,
  pauseOtherInlineVideos,
  useVideepoStore,
} from '../../store/useVideepoStore'
import type { Chunk, JobRecord } from '../../types/videepo'
import { DirectorFeedbackPopover } from './DirectorFeedbackPopover'

export function OutputChunkCard({
  chunk,
  activeKfJob,
  activeVidJob,
}: {
  chunk: Chunk
  activeKfJob?: JobRecord
  activeVidJob?: JobRecord
}) {
  const inspector = useVideepoStore((s) => s.inspector)
  const assets = useVideepoStore((s) => s.assets)
  const characterBible = useVideepoStore((s) => s.characterBible)
  const activeProjectId = useVideepoStore((s) => s.activeProjectId)
  const setInspector = useVideepoStore((s) => s.setInspector)
  const setOutputChunkTab = useVideepoStore((s) => s.setOutputChunkTab)
  const setKeyframeLightbox = useVideepoStore((s) => s.setKeyframeLightbox)
  const setVideoLightbox = useVideepoStore((s) => s.setVideoLightbox)
  const replaceChunk = useVideepoStore((s) => s.replaceChunk)
  const upsertJobs = useVideepoStore((s) => s.upsertJobs)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const videoRef = useRef<HTMLVideoElement | null>(null)
  // Explicit pause stays on current video frame; explicit Stop or playback completion returns to stylized keyframe.
  const [activated, setActivated] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const [showFeedback, setShowFeedback] = useState(false)
  const [feedbackFrameIdx, setFeedbackFrameIdx] = useState<number | null>(null)
  const [queuingKind, setQueuingKind] = useState<'keyframe' | 'video' | null>(null)

  const isSelected = inspector.kind === 'output_chunk' && inspector.chunkId === chunk.id
  const activeKf = chunk.keyframe_takes.find((t) => t.is_active) || null
  const activeVid = chunk.video_takes.find((t) => t.is_active) || null
  const isChainedSubChunk = chunk.sub_chunk_index > 0 && chunk.continuity_mode === 'chain'

  const kfWorking = Boolean(
    queuingKind === 'keyframe' || (activeKfJob && (activeKfJob.status === 'running' || activeKfJob.status === 'queued')),
  )
  const vidWorking = Boolean(
    queuingKind === 'video' || (activeVidJob && (activeVidJob.status === 'running' || activeVidJob.status === 'queued')),
  )
  const activeJob = vidWorking ? activeVidJob : kfWorking ? activeKfJob : undefined
  const isWorking = kfWorking || vidWorking

  const allForms = (characterBible?.characters || []).flatMap((c) =>
    c.forms.map((f) => ({ id: f.id, label: `${c.name} · ${f.name}` })),
  )
  const attachedForms = (chunk.character_form_ids || [])
    .map((id) => allForms.find((f) => f.id === id))
    .filter(Boolean)
  const attachedStyleRefs = chunk.character_sheet_ids
    .map((id) => assets.find((a) => a.id === id && a.kind !== 'character_sheet'))
    .filter(Boolean)
  const fallbackLegacySheets =
    attachedForms.length === 0
      ? chunk.character_sheet_ids.map((id) => assets.find((a) => a.id === id)).filter(Boolean)
      : attachedStyleRefs

  const shortImgModel = (m?: string | null) => {
    if (m === 'flux2_dev') return 'FLUX.2'
    if (m === 'qwen_edit_2511') return 'Qwen'
    if (m === 'direct_override') return 'Override'
    return m || ''
  }
  const shortVidModel = (m?: string | null) =>
    m === 'derived_slice'
      ? 'Sliced'
      : m === 'master_intro_splice'
        ? 'Master Intro'
        : m === 'astra_vfx'
          ? 'Frontier VFX'
          : m === 'local_vfx'
            ? 'Local VFX'
            : m === 'minimax_h3'
              ? 'MiniMax H3'
              : m === 'wan22_vace'
                ? 'Wan 2.2'
              : m?.startsWith('cloud_')
                ? m.replace('cloud_', '').toUpperCase()
                : 'LTX-2.3'
  const policy = chunk.processing_policy || 'render'
  const isCreditsPassthrough = policy === 'passthrough_credits'
  const isMasterIntroReused = policy === 'reuse_master_intro'

  const handleTogglePolicy = async (e: React.MouseEvent, nextPolicy: 'render' | 'passthrough_credits') => {
    e.stopPropagation()
    try {
      const updated = await api.updateChunk(chunk.id, {
        processing_policy: nextPolicy,
        policy_reason: nextPolicy === 'passthrough_credits' ? 'Manual Pure Passthrough ($0 GPU)' : '',
      } as any)
      replaceChunk(updated)
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const handleRemoveForm = async (e: React.MouseEvent, formId: string, label: string) => {
    e.stopPropagation()
    try {
      const next = (chunk.character_form_ids || []).filter((id) => id !== formId)
      const updated = await api.updateChunk(chunk.id, { character_form_ids: next })
      replaceChunk(updated)
      pushToast('info', `Removed ${label} from Chunk #${String(chunk.chunk_index).padStart(4, '0')}`)
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const handleRemoveLegacySheet = async (e: React.MouseEvent, assetId: string, name: string) => {
    e.stopPropagation()
    try {
      const next = (chunk.character_sheet_ids || []).filter((id) => id !== assetId)
      const updated = await api.updateChunk(chunk.id, { character_sheet_ids: next })
      replaceChunk(updated)
      pushToast('info', `Removed legacy tag "${name}" from Chunk #${String(chunk.chunk_index).padStart(4, '0')}`)
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const handleGenerateKf = async (e: React.MouseEvent) => {
    e.stopPropagation()
    if (!activeProjectId || isWorking) return
    setQueuingKind('keyframe')
    setInspector({ kind: 'output_chunk', chunkId: chunk.id, tab: 'keyframe' })
    try {
      const res: any = await api.queueKeyframes(activeProjectId, { mode: 'single', chunk_ids: [chunk.id] })
      if (Array.isArray(res?.jobs) && res.jobs.length > 0) upsertJobs(res.jobs)
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setQueuingKind(null)
    }
  }

  const handleRenderVid = async (e: React.MouseEvent) => {
    e.stopPropagation()
    if (!activeProjectId || isWorking) return
    setQueuingKind('video')
    setInspector({ kind: 'output_chunk', chunkId: chunk.id, tab: 'clip' })
    try {
      const res: any = await api.queueVideos(activeProjectId, { mode: 'single', chunk_ids: [chunk.id] })
      if (Array.isArray(res?.jobs) && res.jobs.length > 0) upsertJobs(res.jobs)
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setQueuingKind(null)
    }
  }

  const handleStopJob = async (e: React.MouseEvent) => {
    e.stopPropagation()
    if (!activeJob) return
    await api.stopJob(activeJob.id)
  }

  const handleFavorite = async (e: React.MouseEvent) => {
    e.stopPropagation()
    try {
      if (activeVid) {
        const updated = await api.patchVideoTake(activeVid.id, { is_favorite: !activeVid.is_favorite })
        replaceChunk(updated)
      } else if (activeKf) {
        const nextFav = !activeKf.is_favorite
        const updated = await api.patchKeyframeTake(activeKf.id, { is_favorite: nextFav })
        replaceChunk(updated)
        // Favoriting a stylized keyframe signals readiness to move onto the Clip stage
        if (nextFav) {
          setOutputChunkTab(chunk.id, 'clip')
        }
      }
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const handlePlayPause = (e: React.MouseEvent) => {
    e.stopPropagation()
    if (!activeVid) return
    setInspector({ kind: 'output_chunk', chunkId: chunk.id, tab: 'clip' })
    if (!activated) {
      setActivated(true)
      setTimeout(() => {
        if (videoRef.current) {
          pauseOtherInlineVideos(videoRef.current)
          videoRef.current.play().catch(() => {})
        }
      }, 30)
      return
    }
    if (videoRef.current) {
      if (videoRef.current.paused) {
        pauseOtherInlineVideos(videoRef.current)
        videoRef.current.play().catch(() => {})
      } else {
        videoRef.current.pause()
      }
    }
  }

  const handleStopVideo = (e?: React.MouseEvent) => {
    e?.stopPropagation()
    if (videoRef.current) {
      videoRef.current.pause()
      try {
        videoRef.current.currentTime = 0
      } catch {
        // ignore if not seekable
      }
    }
    setPlaying(false)
    setActivated(false)
  }

  const handleDropAsset = async (e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    const formId = e.dataTransfer.getData('application/x-videepo-form-id')
    if (formId) {
      const nextForms = Array.from(new Set([...(chunk.character_form_ids || []), formId])).slice(0, 3)
      try {
        const updated = await api.updateChunk(chunk.id, { character_form_ids: nextForms })
        replaceChunk(updated)
        setInspector({ kind: 'output_chunk', chunkId: chunk.id, tab: 'keyframe' })
        pushToast('success', `Attached character form to Chunk #${String(chunk.chunk_index).padStart(4, '0')}`)
      } catch (err: any) {
        pushToast('error', err.message)
      }
      return
    }
    const sheetId = e.dataTransfer.getData('application/x-videepo-sheet-id')
    if (!sheetId) return
    const next = Array.from(new Set([...chunk.character_sheet_ids, sheetId])).slice(0, 2)
    try {
      const updated = await api.updateChunk(chunk.id, { character_sheet_ids: next })
      replaceChunk(updated)
      setInspector({ kind: 'output_chunk', chunkId: chunk.id, tab: 'keyframe' })
      pushToast('success', `Attached style ref to Chunk #${String(chunk.chunk_index).padStart(4, '0')}`)
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const isStarred = activeVid ? activeVid.is_favorite : Boolean(activeKf?.is_favorite)

  return (
    <div
      onClick={() => setInspector({ kind: 'output_chunk', chunkId: chunk.id })}
      onDragOver={(e) => {
        if (
          e.dataTransfer.types.includes('application/x-videepo-form-id') ||
          e.dataTransfer.types.includes('application/x-videepo-sheet-id')
        ) {
          e.preventDefault()
          setDragOver(true)
        }
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={handleDropAsset}
      className={`h-full rounded-lg border p-2 flex flex-col gap-1.5 cursor-pointer transition-all overflow-hidden ${
        vidWorking
          ? 'rendering-glow border-emerald-400 bg-[#12241f]'
          : kfWorking
            ? 'rendering-glow border-violet-400 bg-[#1a152e]'
            : ''
      } ${
        dragOver
          ? 'border-violet-400 bg-violet-500/20 ring-2 ring-violet-400/50'
          : isSelected
            ? activeVid
              ? 'bg-[#132222] border-emerald-400/80 shadow-md shadow-emerald-950/50'
              : 'bg-[#1a162d] border-violet-400/80 shadow-md shadow-violet-950/50'
            : 'bg-[#131826] border-[#242c44] hover:border-violet-400/50'
      }`}
    >
      {/* TOP MEDIA STAGE: Active Rendered Video (defaults to Stylized Keyframe when stopped/completed) */}
      <div className="relative flex-1 min-h-0 rounded bg-[#0a0c12] overflow-hidden border border-[#232a40] group flex items-center justify-center">
        {activeVid && activated ? (
          <video
            ref={videoRef}
            key={activeVid.id}
            src={mediaUrl.videoTake(activeVid.id)}
            poster={
              activeVid
                ? mediaUrl.videoTakePoster(activeVid.id)
                : activeKf
                  ? mediaUrl.keyframeTake(activeKf.id)
                  : undefined
            }
            data-inline-player="true"
            controls
            onPlay={() => {
              pauseOtherInlineVideos(videoRef.current)
              setPlaying(true)
            }}
            onPause={() => setPlaying(false)}
            onEnded={() => {
              setPlaying(false)
              setActivated(false)
            }}
            onClick={(e) => e.stopPropagation()}
            className="w-full h-full object-contain bg-black"
          />
        ) : activeKf || activeVid ? (
          <div className="w-full h-full relative flex items-center justify-center">
            {activeVid ? (
              <img
                src={mediaUrl.videoTakePoster(activeVid.id)}
                onError={(e) => {
                  const img = e.currentTarget
                  if (img.dataset.fbApplied) return
                  img.dataset.fbApplied = '1'
                  img.src = activeKf ? mediaUrl.keyframeTake(activeKf.id) : mediaUrl.chunkKeyframe(chunk.id)
                }}
                alt={`Rendered clip frame 0 for chunk ${chunk.chunk_index}`}
                loading="lazy"
                className="w-full h-full object-contain"
              />
            ) : activeKf ? (
              <img
                src={mediaUrl.keyframeTake(activeKf.id)}
                alt={`Output chunk ${chunk.chunk_index}`}
                loading="lazy"
                onClick={(e) => {
                  e.stopPropagation()
                  setInspector({ kind: 'output_chunk', chunkId: chunk.id, tab: 'keyframe' })
                  setKeyframeLightbox({ chunkIndex: chunk.chunk_index, lane: 'styled' })
                }}
                className="w-full h-full object-contain"
              />
            ) : (
              <Film className="w-7 h-7 text-emerald-500/40" />
            )}

            {activeVid && (
              <button
                onClick={handlePlayPause}
                title="Play rendered chunk with original audio"
                className="absolute inset-0 m-auto w-9 h-9 rounded-full bg-emerald-500/85 hover:bg-emerald-400 text-slate-950 flex items-center justify-center shadow-lg transition-transform hover:scale-105 cursor-pointer"
              >
                <Play className="w-4 h-4 fill-current ml-0.5" />
              </button>
            )}
          </div>
        ) : isCreditsPassthrough ? (
          <div className="flex flex-col items-center justify-center gap-1.5 text-center px-2">
            <span className="px-2 py-0.5 rounded bg-slate-800/90 border border-slate-600/60 text-[10px] font-medium text-slate-200">
              End Credits · Pure Passthrough
            </span>
            <span className="text-[9px] text-slate-400 leading-tight">
              Original credits spliced at $0 GPU cost
            </span>
            <button
              onClick={(e) => handleTogglePolicy(e, 'render')}
              className="text-[9px] text-violet-300 hover:text-violet-200 underline cursor-pointer"
            >
              Switch to AI Render
            </button>
          </div>
        ) : (
          <div className="flex flex-col items-center justify-center gap-1.5 text-center px-2">
            {isChainedSubChunk ? (
              <>
                <Link2 className="w-4 h-4 text-violet-400/70" />
                <span className="text-[10px] text-slate-400 leading-tight">
                  Chained from prev chunk last frame
                </span>
              </>
            ) : (
              <span className="text-[10px] text-slate-500">No output yet</span>
            )}
            {!isWorking && (
              <div className="flex items-center gap-1.5">
                <button
                  onClick={handleGenerateKf}
                  className="px-2 py-1 rounded bg-violet-600/85 hover:bg-violet-500 text-[10px] font-medium text-white flex items-center gap-1 cursor-pointer"
                >
                  <Sparkles className="w-3 h-3" />
                  Gen KF
                </button>
                {isChainedSubChunk && (
                  <button
                    onClick={handleRenderVid}
                    className="px-2 py-1 rounded bg-emerald-600/85 hover:bg-emerald-500 text-[10px] font-medium text-white flex items-center gap-1 cursor-pointer"
                  >
                    <Film className="w-3 h-3" />
                    Render
                  </button>
                )}
              </div>
            )}
          </div>
        )}

        {/* Top-Left Dual Stage Status Pills */}
        {(activeKf || activeVid || isMasterIntroReused || isCreditsPassthrough || chunk.source_link || (chunk.derived_children_count || 0) > 0) && (
          <div className="absolute top-1.5 left-1.5 flex items-center gap-1 flex-wrap max-w-[175px]">
            {isMasterIntroReused && (
              <span
                title={chunk.policy_reason || 'Reused standalone Season Master Intro ($0 GPU)'}
                className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-emerald-950/90 text-emerald-200 border border-emerald-400/50"
              >
                ★ Season Intro
              </span>
            )}
            {isCreditsPassthrough && (
              <span
                title={chunk.policy_reason || 'End Credits excluded from AI render (Pure Passthrough)'}
                className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-slate-900/90 text-slate-300 border border-slate-500/50"
              >
                Credits $0
              </span>
            )}
            {activeKf && (
              <span
                title={`Active Stylized Keyframe v${activeKf.version} (${shortImgModel(activeKf.model_id)}) · ${chunk.keyframe_takes.length} take(s)`}
                className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-black/75 text-violet-200 border border-violet-500/40"
              >
                KF v{activeKf.version}
              </span>
            )}
            {activeVid && chunk.video_takes.length > 1 ? (
              <select
                value={activeVid.id}
                onClick={(e) => e.stopPropagation()}
                onChange={async (e) => {
                  e.stopPropagation()
                  const nextId = e.target.value
                  if (!nextId || nextId === activeVid.id) return
                  try {
                    const updated = await api.patchVideoTake(nextId, { is_active: true })
                    replaceChunk(updated)
                    setActivated(false)
                    setPlaying(false)
                  } catch (err: any) {
                    pushToast('error', err.message)
                  }
                }}
                title="Switch active rendered clip take version"
                className="text-[9px] font-mono px-1 py-0.5 rounded bg-black/85 text-emerald-200 border border-emerald-500/55 cursor-pointer hover:border-emerald-300 focus:outline-none"
              >
                {chunk.video_takes.map((t) => (
                  <option key={t.id} value={t.id} className="bg-[#0e1220] text-emerald-100">
                    Clip v{t.version} · {shortVidModel(t.model_id)}
                  </option>
                ))}
              </select>
            ) : activeVid ? (
              <span
                title={`Active Rendered Clip v${activeVid.version} (${shortVidModel(activeVid.model_id)}) · ${chunk.video_takes.length} take(s)`}
                className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-black/75 text-emerald-200 border border-emerald-500/45"
              >
                Clip v{activeVid.version} · {shortVidModel(activeVid.model_id)}
              </span>
            ) : null}
            {chunk.source_link && (
              <span
                title={`Linked to Parent #${String(chunk.source_link.parent_chunk_index).padStart(4, '0')} @ f${chunk.source_link.offset_frames} (${chunk.source_link.speed_ratio}x · ${chunk.source_link.derive_mode})`}
                className={`text-[9px] font-mono px-1.5 py-0.5 rounded border ${
                  chunk.source_link.is_stale
                    ? 'bg-amber-500/30 text-amber-100 border-amber-400/60'
                    : chunk.source_link.is_synced
                      ? 'bg-emerald-500/25 text-emerald-100 border-emerald-400/55'
                      : chunk.source_link.ready_to_derive
                        ? 'bg-cyan-500/30 text-cyan-100 border-cyan-400/60'
                        : 'bg-sky-950/85 text-cyan-200 border-cyan-500/45'
                }`}
              >
                {chunk.source_link.is_stale
                  ? `↻ Parent #${String(chunk.source_link.parent_chunk_index).padStart(4, '0')}`
                  : chunk.source_link.is_synced
                    ? `✓ Sliced #${String(chunk.source_link.parent_chunk_index).padStart(4, '0')}`
                    : `⇢ From #${String(chunk.source_link.parent_chunk_index).padStart(4, '0')}`}
              </span>
            )}
            {(chunk.derived_children_count || 0) > 0 && (
              <span
                title={`${chunk.derived_children_count} intro/child chunk(s) derive from this rendered Parent chunk`}
                className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-violet-950/85 text-violet-200 border border-violet-400/50"
              >
                Parent ({chunk.derived_children_count})
              </span>
            )}
            {chunk.direct_override_asset_id && (
              <span
                title="Direct hero-frame override pinned — Keyframe renders will reuse this PNG until unpinned in the Inspector"
                className="text-[9px] px-1.5 py-0.5 rounded bg-amber-500/25 text-amber-200 border border-amber-400/55 font-medium"
              >
                Override Pinned
              </span>
            )}
            {chunk.continuity_stale && (
              <span
                title="Previous sub-chunk changed; re-render recommended for continuity"
                className="text-[9px] px-1 py-0.5 rounded bg-amber-500/25 text-amber-200 border border-amber-400/50 flex items-center gap-0.5"
              >
                <AlertTriangle className="w-2.5 h-2.5" />
                Stale
              </span>
            )}
          </div>
        )}

        {/* Top-Right Hover Actions: Favorite + Large Keyframe Compare + Expand Rendered Video */}
        {(activeKf || activeVid) && (
          <div className="absolute top-1.5 right-1.5 flex items-center gap-1">
            <button
              onClick={handleFavorite}
              title={activeVid ? 'Favorite active rendered clip' : 'Favorite active keyframe'}
              className={`p-1 rounded bg-black/75 border cursor-pointer ${
                isStarred
                  ? 'text-amber-300 border-amber-400/50'
                  : 'text-slate-400 border-white/15 opacity-0 group-hover:opacity-100 hover:text-amber-300'
              }`}
            >
              <Star className={`w-3 h-3 ${isStarred ? 'fill-current' : ''}`} />
            </button>
            {activeKf && (
              <button
                onClick={(e) => {
                  e.stopPropagation()
                  setInspector({ kind: 'output_chunk', chunkId: chunk.id, tab: 'keyframe' })
                  setKeyframeLightbox({ chunkIndex: chunk.chunk_index, lane: 'styled' })
                }}
                title="Compare stylized keyframe vs source (← / → + Spacebar peek)"
                className="p-1 rounded bg-black/75 hover:bg-black/95 text-violet-200 border border-violet-400/35 opacity-0 group-hover:opacity-100 cursor-pointer"
              >
                <ImageIcon className="w-3 h-3" />
              </button>
            )}
            {activeVid && (
              <button
                onClick={(e) => {
                  e.stopPropagation()
                  videoRef.current?.pause()
                  setVideoLightbox({
                    mode: 'single',
                    title: `Output Chunk #${String(chunk.chunk_index).padStart(4, '0')} (v${activeVid.version} · ${shortVidModel(activeVid.model_id)})`,
                    subtitle: `${formatTimecode(chunk.start_sec)} – ${formatTimecode(chunk.end_sec)} · Original Audio`,
                    src: mediaUrl.videoTake(activeVid.id),
                  })
                }}
                title="Expand rendered video in hover viewer"
                className="p-1 rounded bg-black/75 hover:bg-black/95 text-white border border-white/15 opacity-0 group-hover:opacity-100 cursor-pointer"
              >
                <Maximize2 className="w-3 h-3" />
              </button>
            )}
          </div>
        )}

        {/* Active ComfyUI Generation Overlay (Violet for Keyframe, Emerald for Clip) */}
        {isWorking && (
          <div className="absolute inset-0 bg-black/78 backdrop-blur-[1px] flex flex-col items-center justify-center gap-2 p-2">
            <Loader2 className={`w-5 h-5 animate-spin ${vidWorking ? 'text-emerald-400' : 'text-violet-400'}`} />
            <span
              className={`text-[10px] text-center line-clamp-2 ${vidWorking ? 'text-emerald-200' : 'text-violet-200'}`}
            >
              {activeJob ? activeJob.stage_label || activeJob.status : vidWorking ? 'Queuing clip render...' : 'Queuing keyframe...'}
            </span>
            {activeJob && activeJob.progress_total > 0 && (
              <div className="w-full bg-[#1a1f33] rounded-full h-1.5 overflow-hidden">
                <div
                  className={`h-full transition-all ${vidWorking ? 'bg-emerald-400' : 'bg-violet-400'}`}
                  style={{ width: `${Math.min(100, (activeJob.progress_current / activeJob.progress_total) * 100)}%` }}
                />
              </div>
            )}
            {activeJob && (
              <button
                onClick={handleStopJob}
                className="px-2 py-0.5 rounded bg-rose-500/25 hover:bg-rose-500/45 text-rose-200 border border-rose-500/40 text-[10px] flex items-center gap-1 cursor-pointer"
              >
                <Square className="w-2.5 h-2.5 fill-current" />
                Stop
              </button>
            )}
          </div>
        )}
      </div>

      {/* ROW 2: Playback Controls (when rendered) + Quick KF / Clip Trigger Buttons */}
      <div className="flex items-center justify-between gap-1 text-[10px] px-0.5 shrink-0 min-h-[18px]">
        <div className="flex items-center gap-1.5 min-w-0">
          {activeVid ? (
            <>
              <button
                onClick={handlePlayPause}
                title={
                  playing
                    ? 'Pause on current frame'
                    : `Play rendered clip with original audio (${chunk.video_takes.length} take${chunk.video_takes.length === 1 ? '' : 's'})`
                }
                className="text-emerald-300 hover:text-emerald-200 flex items-center gap-1 cursor-pointer shrink-0"
              >
                {playing ? <Pause className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
                {!playing && <span className="text-[9px] text-emerald-300/80">({chunk.video_takes.length}v)</span>}
              </button>
              {activated && (
                <button
                  onClick={handleStopVideo}
                  title="Stop video & return to stylized keyframe"
                  className="text-amber-300 hover:text-amber-200 flex items-center gap-0.5 cursor-pointer shrink-0"
                >
                  <Square className="w-2.5 h-2.5 fill-current" />
                  Stop
                </button>
              )}
            </>
          ) : activeKf ? (
            <span className="text-violet-300/85 truncate flex items-center gap-1">
              {chunk.analysis?.use_grounded_video_prompt && chunk.analysis?.recommended_video_prompt ? (
                <>
                  <ShieldCheck className="w-3 h-3 text-emerald-400 shrink-0" />
                  Ready to render
                </>
              ) : (
                `${chunk.keyframe_takes.length} KF · unrendered`
              )}
            </span>
          ) : (
            <span className="text-slate-500 truncate">
              {chunk.image_model_override ? shortImgModel(chunk.image_model_override) : 'Drop character here'}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {!isWorking && (
            <>
              <button
                onClick={(e) => {
                  e.stopPropagation()
                  const v = videoRef.current
                  if (v && activated && v.duration > 0 && chunk.original_frame_count > 1) {
                    const f = Math.round((v.currentTime / v.duration) * (chunk.original_frame_count - 1))
                    setFeedbackFrameIdx(Math.max(0, Math.min(chunk.original_frame_count - 1, f)))
                  } else {
                    setFeedbackFrameIdx(null)
                  }
                  setShowFeedback(true)
                }}
                title={
                  activeVid?.params?.vision_qa?.score !== undefined
                    ? `Director Note & Vision QA (Score ${activeVid.params.vision_qa.score}/10 — propose tag/prompt/knob fixes)`
                    : activeKf?.params?.vision_qa?.score !== undefined
                      ? `Director Note & Vision QA (KF Score ${activeKf.params.vision_qa.score}/10 — propose tag/prompt/knob fixes)`
                      : 'Director Note & Vision QA (propose tag/prompt/knob fixes)'
                }
                className={`p-0.5 rounded hover:bg-white/10 flex items-center cursor-pointer transition-colors ${
                  (activeVid?.params?.vision_qa?.status || activeKf?.params?.vision_qa?.status) === 'fail'
                    ? 'text-rose-300 hover:text-rose-200'
                    : (activeVid?.params?.vision_qa?.status || activeKf?.params?.vision_qa?.status) === 'warn'
                      ? 'text-amber-300 hover:text-amber-200'
                      : (activeVid?.params?.vision_qa?.status || activeKf?.params?.vision_qa?.status) === 'pass'
                        ? 'text-emerald-300 hover:text-emerald-200'
                        : 'text-cyan-300 hover:text-cyan-200'
                }`}
              >
                <MessageSquarePlus className="w-4 h-4" />
              </button>
              <button
                onClick={handleGenerateKf}
                title="Generate / iterate stylized keyframe"
                className="p-0.5 rounded hover:bg-white/10 text-violet-300 hover:text-violet-200 flex items-center cursor-pointer transition-colors"
              >
                <Sparkles className="w-3.5 h-3.5" />
              </button>
              <button
                onClick={handleRenderVid}
                title="Render / re-render video clip"
                className="p-0.5 rounded hover:bg-white/10 text-emerald-300 hover:text-emerald-200 flex items-center cursor-pointer transition-colors"
              >
                <Film className="w-3.5 h-3.5" />
              </button>
            </>
          )}
        </div>
      </div>

      {/* ROW 3: Continuity Look + Attached Character Forms / Style Refs */}
      <div className="flex items-center gap-1 text-[9px] px-0.5 pt-1 border-t border-[#20263c] min-h-[20px] overflow-hidden shrink-0">
        {chunk.look_ref_chunk_index != null && (
          <span
            title={`Continuity look from Chunk #${String(chunk.look_ref_chunk_index).padStart(4, '0')}${chunk.color_match_enabled ? ' + Color Match' : ''}`}
            className="px-1.5 py-0.2 rounded bg-cyan-500/15 text-cyan-200 border border-cyan-500/35 shrink-0 font-mono"
          >
            ←#{String(chunk.look_ref_chunk_index).padStart(4, '0')}
          </span>
        )}
        {attachedForms.map((f) => (
          <span
            key={f!.id}
            title={f!.label}
            className="inline-flex items-center gap-1 px-1.5 py-0.2 rounded bg-violet-500/20 text-violet-200 border border-violet-500/35 max-w-[110px]"
          >
            <span className="truncate">{f!.label}</span>
            <button
              type="button"
              title={`Remove ${f!.label}`}
              onClick={(e) => handleRemoveForm(e, f!.id, f!.label)}
              className="text-violet-300/70 hover:text-white leading-none px-0.5 rounded hover:bg-violet-500/40 shrink-0"
            >
              ×
            </button>
          </span>
        ))}
        {fallbackLegacySheets.map((s) => (
          <span
            key={s!.id}
            title={`Legacy tag: ${s!.name}`}
            className="inline-flex items-center gap-1 px-1.5 py-0.2 rounded bg-amber-500/15 text-amber-200 border border-amber-500/30 max-w-[104px]"
          >
            <span className="truncate">{s!.name}</span>
            <button
              type="button"
              title={`Remove legacy tag ${s!.name}`}
              onClick={(e) => handleRemoveLegacySheet(e, s!.id, s!.name)}
              className="text-amber-300/75 hover:text-white leading-none px-0.5 rounded hover:bg-amber-500/40 shrink-0"
            >
              ×
            </button>
          </span>
        ))}
        {attachedForms.length === 0 && fallbackLegacySheets.length === 0 && chunk.look_ref_chunk_index == null && (
          <span className="text-slate-500 truncate">No characters attached · Drag from sidebar</span>
        )}
      </div>
      {showFeedback && activeProjectId && (
        <DirectorFeedbackPopover
          projectId={activeProjectId}
          chunk={chunk}
          initialFrameIndex={feedbackFrameIdx}
          onClose={() => setShowFeedback(false)}
        />
      )}
    </div>
  )
}
