import { useRef, useState } from 'react'
import {
  AlertCircle,
  Check,
  Image as ImageIcon,
  Loader2,
  Maximize2,
  MoveHorizontal,
  Pause,
  Play,
  Plus,
  RefreshCw,
  ScanEye,
  Scissors,
  ShieldCheck,
  Square,
  UserCheck,
  Volume2,
  X,
} from 'lucide-react'
import { api, mediaUrl } from '../../api/client'
import {
  formatTimecode,
  pauseOtherInlineVideos,
  useVideepoStore,
} from '../../store/useVideepoStore'
import type { Chunk, JobRecord, SceneType } from '../../types/videepo'
import { ChunkSplitPreviewModal } from './ChunkSplitPreviewModal'

const SCENE_BADGE: Record<SceneType, { label: string; cls: string }> = {
  empty_environment: {
    label: 'Empty Landscape',
    cls: 'bg-teal-500/15 text-teal-300 border-teal-500/35',
  },
  space_or_fx: {
    label: 'Space / FX',
    cls: 'bg-sky-500/15 text-sky-300 border-sky-500/35',
  },
  character_shot: {
    label: 'Character Shot',
    cls: 'bg-indigo-500/20 text-indigo-200 border-indigo-400/40',
  },
  vehicle_or_ship: {
    label: 'Ship / Vehicle',
    cls: 'bg-slate-500/20 text-slate-200 border-slate-400/35',
  },
  fade_or_dark: {
    label: 'Fade / Dark',
    cls: 'bg-amber-500/15 text-amber-300 border-amber-500/35',
  },
}

const CAMERA_LABEL: Record<string, string> = {
  static_locked: 'Static',
  pan_left: 'Pan ←',
  pan_right: 'Pan →',
  tilt_up: 'Tilt ↑',
  tilt_down: 'Tilt ↓',
  zoom_in: 'Zoom +',
  zoom_out: 'Zoom −',
  tracking_follow: 'Track',
  handheld_shake: 'Action',
  cut_or_flash: 'Flash',
}

export function SourceChunkAnalysisCard({
  chunk,
  activeJob,
}: {
  chunk: Chunk
  activeJob?: JobRecord
}) {
  const inspector = useVideepoStore((s) => s.inspector)
  const activeProjectId = useVideepoStore((s) => s.activeProjectId)
  const keyframeCacheBust = useVideepoStore((s) => s.keyframeCacheBust)
  const setInspector = useVideepoStore((s) => s.setInspector)
  const setVideoLightbox = useVideepoStore((s) => s.setVideoLightbox)
  const setKeyframeLightbox = useVideepoStore((s) => s.setKeyframeLightbox)
  const replaceChunk = useVideepoStore((s) => s.replaceChunk)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const videoRef = useRef<HTMLVideoElement | null>(null)
  // activated=true means inline video is active (playing or explicitly paused on current frame).
  // Explicit Stop or video completion sets activated=false, returning to the selected keyframe.
  const [activated, setActivated] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [showSplitModal, setShowSplitModal] = useState(false)

  const isSelected = inspector.kind === 'source_chunk' && inspector.chunkId === chunk.id
  const posterUrl = mediaUrl.chunkKeyframe(chunk.id, keyframeCacheBust[chunk.id])
  const clipUrl = mediaUrl.chunkSource(chunk.id)
  const analysis = chunk.analysis
  const isWorking = activeJob && (activeJob.status === 'running' || activeJob.status === 'queued')

  const handlePlayPause = (e: React.MouseEvent) => {
    e.stopPropagation()
    setInspector({ kind: 'source_chunk', chunkId: chunk.id })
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
        // Explicit pause: stay paused on the exact current frame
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
        // ignore if media not yet seekable
      }
    }
    setPlaying(false)
    setActivated(false)
  }

  const handleAnalyze = async (e: React.MouseEvent) => {
    e.stopPropagation()
    if (!activeProjectId) return
    setInspector({ kind: 'source_chunk', chunkId: chunk.id })
    try {
      await api.queueAnalysis(activeProjectId, { mode: 'single', chunk_ids: [chunk.id] })
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const handleStopAnalysis = async (e: React.MouseEvent) => {
    e.stopPropagation()
    if (!activeJob) return
    await api.stopJob(activeJob.id)
  }

  const handleRecAction = async (
    e: React.MouseEvent,
    assetId: string,
    action: 'accept' | 'dismiss',
  ) => {
    e.stopPropagation()
    try {
      const updated = await api.actOnSheetRecommendation(chunk.id, assetId, action)
      replaceChunk(updated)
      pushToast(
        'success',
        action === 'accept'
          ? 'Attached character & updated Output Chunk grounded prompts'
          : 'Dismissed recommendation',
      )
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  const badge = analysis ? SCENE_BADGE[analysis.scene_type] || SCENE_BADGE.empty_environment : null
  const visibleRecs = (analysis?.recommended_sheets || []).filter((r) => r.status !== 'dismissed')
  const camLabel = analysis?.camera_motion ? CAMERA_LABEL[analysis.camera_motion] || analysis.camera_motion : null
  const hasMidEntrance = (analysis?.mid_chunk_entrances?.length || 0) > 0

  return (
    <div
      onClick={() => setInspector({ kind: 'source_chunk', chunkId: chunk.id })}
      className={`h-full rounded-lg border p-2 flex flex-col gap-1.5 cursor-pointer transition-all overflow-hidden ${
        isWorking ? 'rendering-glow border-indigo-400 bg-[#141930]' : ''
      } ${
        isSelected
          ? 'bg-[#141f30] border-cyan-400/80 shadow-md shadow-cyan-950/50'
          : 'bg-[#131826] border-[#242c44] hover:border-cyan-500/45'
      }`}
    >
      {/* TOP ZONE: Source Video Player (defaults to selected Keyframe when stopped/completed) */}
      <div className="relative h-[146px] shrink-0 rounded bg-black overflow-hidden border border-[#232a40] group">
        {activated ? (
          <video
            ref={videoRef}
            src={clipUrl}
            poster={posterUrl}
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
        ) : (
          <div className="w-full h-full relative flex items-center justify-center">
            <img
              src={posterUrl}
              alt={`Chunk ${chunk.chunk_index} keyframe`}
              loading="lazy"
              className="w-full h-full object-contain"
            />
            <span
              title={`Selected source keyframe offset: Frame #${chunk.keyframe_frame_offset} (editable in Inspector)`}
              className="absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded bg-black/75 text-[9px] font-mono text-amber-300 border border-amber-400/35"
            >
              KF #{chunk.keyframe_frame_offset}
            </span>
            <button
              onClick={handlePlayPause}
              title="Play source chunk with original audio"
              className="absolute inset-0 m-auto w-9 h-9 rounded-full bg-cyan-500/85 hover:bg-cyan-400 text-slate-950 flex items-center justify-center shadow-lg transition-transform hover:scale-105 cursor-pointer"
            >
              <Play className="w-4 h-4 fill-current ml-0.5" />
            </button>
          </div>
        )}

        {/* Top-Right Hover Quick Viewers: Split Chunk + Large Keyframe Browse + Expand Video */}
        <div className="absolute top-1.5 right-1.5 flex items-center gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
          {chunk.original_frame_count >= 8 && activeProjectId && (
            <button
              onClick={(e) => {
                e.stopPropagation()
                videoRef.current?.pause()
                setShowSplitModal(true)
              }}
              title="Split this source chunk into two scenes (visual cut preview)"
              className="p-1 rounded bg-black/75 hover:bg-black/95 text-cyan-200 border border-cyan-400/40 cursor-pointer"
            >
              <Scissors className="w-3 h-3" />
            </button>
          )}
          <button
            onClick={(e) => {
              e.stopPropagation()
              setInspector({ kind: 'source_chunk', chunkId: chunk.id })
              setKeyframeLightbox({ chunkIndex: chunk.chunk_index, lane: 'source' })
            }}
            title="Inspect keyframe in Large Mode (← / → to step timeline)"
            className="p-1 rounded bg-black/75 hover:bg-black/95 text-amber-200 border border-amber-400/35 cursor-pointer"
          >
            <ImageIcon className="w-3 h-3" />
          </button>
          <button
            onClick={(e) => {
              e.stopPropagation()
              videoRef.current?.pause()
              setVideoLightbox({
                mode: 'single',
                title: `Source Chunk #${String(chunk.chunk_index).padStart(4, '0')} (Scene ${chunk.scene_index})`,
                subtitle: `${formatTimecode(chunk.start_sec)} – ${formatTimecode(chunk.end_sec)} · ${chunk.original_frame_count} frames`,
                src: clipUrl,
              })
            }}
            title="Expand video chunk in large hover viewer"
            className="p-1 rounded bg-black/75 hover:bg-black/95 text-white border border-white/15 cursor-pointer"
          >
            <Maximize2 className="w-3 h-3" />
          </button>
        </div>
      </div>

      {/* MIDDLE STRIP: Playback Controls (Play / Pause / Stop-to-KF) + Duration */}
      <div className="flex items-center justify-between gap-1 text-[10px] text-slate-400 px-0.5 shrink-0">
        <span className="flex items-center gap-1 text-cyan-300 font-medium truncate">
          <Volume2 className="w-3 h-3 shrink-0" />
          {chunk.duration_sec.toFixed(2)}s · {chunk.original_frame_count}f
        </span>
        <div className="flex items-center gap-1.5 shrink-0">
          <button
            onClick={handlePlayPause}
            title={playing ? 'Pause on current frame' : 'Play source chunk with audio'}
            className="text-slate-200 hover:text-cyan-300 flex items-center gap-0.5 cursor-pointer"
          >
            {playing ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
            {playing ? 'Pause' : 'Play'}
          </button>
          {activated && (
            <button
              onClick={handleStopVideo}
              title="Stop video & return to selected keyframe"
              className="text-amber-300 hover:text-amber-200 flex items-center gap-0.5 cursor-pointer"
            >
              <Square className="w-2.5 h-2.5 fill-current" />
              Stop
            </button>
          )}
        </div>
      </div>

      {/* LOWER ZONE: Scene, Cast & Motion Analysis */}
      <div className="relative flex-1 min-h-0 pt-1.5 border-t border-[#222940] flex flex-col justify-between gap-1 overflow-hidden">
        {analysis ? (
          <>
            {/* Badges Row */}
            <div className="flex items-center justify-between gap-1 shrink-0">
              <div className="flex items-center gap-1 min-w-0">
                <span className={`text-[9px] font-medium px-1.5 py-0.5 rounded border truncate ${badge!.cls}`}>
                  {badge!.label}
                </span>
                {camLabel && (
                  <span
                    title={`Camera: ${analysis.camera_motion} (${analysis.motion_intensity} motion)`}
                    className="text-[9px] px-1 py-0.5 rounded bg-[#1a2038] text-cyan-200 border border-cyan-500/30 flex items-center gap-0.5 shrink-0"
                  >
                    <MoveHorizontal className="w-2.5 h-2.5" />
                    {camLabel}
                  </span>
                )}
              </div>
              <div className="flex items-center gap-1 shrink-0">
                {(analysis.use_grounded_prompt || analysis.use_grounded_video_prompt) && (
                  <span
                    title={`Grounded prompts active: ${analysis.use_grounded_prompt ? 'Output Keyframe' : ''}${
                      analysis.use_grounded_prompt && analysis.use_grounded_video_prompt ? ' + ' : ''
                    }${analysis.use_grounded_video_prompt ? 'Output Clip' : ''}`}
                    className="text-[9px] px-1 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 flex items-center"
                  >
                    <ShieldCheck className="w-2.5 h-2.5" />
                  </span>
                )}
                {!isWorking && (
                  <button
                    onClick={handleAnalyze}
                    title="Re-analyze keyframe & video motion"
                    className="p-0.5 rounded text-slate-400 hover:text-indigo-300 cursor-pointer"
                  >
                    <RefreshCw className="w-3 h-3" />
                  </button>
                )}
              </div>
            </div>

            {/* Literal Scene + Motion Description */}
            <div className="flex-1 min-h-0 space-y-0.5 overflow-hidden">
              <p className="text-[10px] leading-snug text-slate-200 line-clamp-2">
                {analysis.scene_description || 'No description recorded.'}
              </p>
              {analysis.motion_description && (
                <p className="text-[9px] leading-snug text-cyan-200/80 italic line-clamp-2">
                  ↻ {analysis.motion_description}
                </p>
              )}
            </div>

            {/* Character Tags / Anti-Hallucination Guard */}
            <div className="flex flex-wrap items-center gap-1 min-h-[18px] shrink-0">
              {visibleRecs.length > 0 ? (
                visibleRecs.slice(0, 2).map((rec) => {
                  const applied = rec.status === 'auto_applied' || rec.status === 'accepted'
                  const pct = Math.round(rec.confidence * 100)
                  return (
                    <div
                      key={rec.asset_id}
                      className={`flex items-center gap-1 text-[9px] px-1.5 py-0.5 rounded border max-w-full ${
                        applied
                          ? 'bg-violet-500/20 text-violet-200 border-violet-400/40'
                          : 'bg-indigo-500/15 text-indigo-200 border-indigo-400/40 border-dashed'
                      }`}
                    >
                      {applied ? (
                        <UserCheck className="w-2.5 h-2.5 shrink-0 text-emerald-300" />
                      ) : (
                        <button
                          onClick={(e) => handleRecAction(e, rec.asset_id, 'accept')}
                          title={`Accept ${rec.name} (${pct}%): ${rec.reason}`}
                          className="hover:text-emerald-300 cursor-pointer"
                        >
                          <Plus className="w-2.5 h-2.5" />
                        </button>
                      )}
                      <span className="truncate max-w-[92px]">{rec.name}</span>
                      <span className="font-mono opacity-80">{pct}%</span>
                      <button
                        onClick={(e) => handleRecAction(e, rec.asset_id, 'dismiss')}
                        title="Dismiss / detach recommendation"
                        className="opacity-70 hover:opacity-100 hover:text-rose-300 cursor-pointer"
                      >
                        <X className="w-2.5 h-2.5" />
                      </button>
                    </div>
                  )
                })
              ) : hasMidEntrance ? (
                <span className="text-[9px] px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-200 border border-amber-500/35 flex items-center gap-1 truncate">
                  <AlertCircle className="w-2.5 h-2.5 shrink-0" />
                  Enters mid-shot: {analysis.mid_chunk_entrances[0].label}
                </span>
              ) : analysis.unregistered_characters.length > 0 ? (
                <span className="text-[9px] px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-200 border border-amber-500/35 flex items-center gap-1 truncate">
                  <AlertCircle className="w-2.5 h-2.5 shrink-0" />
                  New: {analysis.unregistered_characters[0].label}
                </span>
              ) : (
                <span className="text-[9px] text-teal-300/85 flex items-center gap-1">
                  <Check className="w-2.5 h-2.5" />
                  No characters · Output guarded
                </span>
              )}
            </div>
          </>
        ) : (
          <div className="flex-1 flex flex-col items-center justify-center gap-1.5 text-center px-2">
            <span className="text-[10px] text-slate-500">Not analyzed yet</span>
            {!isWorking && (
              <button
                onClick={handleAnalyze}
                className="px-2.5 py-1 rounded bg-indigo-600/85 hover:bg-indigo-500 text-[10px] font-medium text-white flex items-center gap-1 cursor-pointer"
              >
                <ScanEye className="w-3 h-3" />
                Analyze Frame + Motion
              </button>
            )}
          </div>
        )}

        {/* Active Analysis Overlay (only covers the analysis area so media above remains visible) */}
        {isWorking && activeJob && (
          <div className="absolute inset-0 bg-[#0d1020]/90 backdrop-blur-[1px] rounded flex flex-col items-center justify-center gap-1.5 p-2">
            <Loader2 className="w-4 h-4 text-indigo-400 animate-spin" />
            <span className="text-[10px] text-indigo-200 text-center line-clamp-2">
              {activeJob.stage_label || 'Analyzing frame & motion...'}
            </span>
            <button
              onClick={handleStopAnalysis}
              className="px-2 py-0.5 rounded bg-rose-500/25 hover:bg-rose-500/45 text-rose-200 border border-rose-500/40 text-[10px] flex items-center gap-1 cursor-pointer"
            >
              <Square className="w-2.5 h-2.5 fill-current" />
              Stop
            </button>
          </div>
        )}
      </div>

      {showSplitModal && activeProjectId && (
        <ChunkSplitPreviewModal
          projectId={activeProjectId}
          chunkId={chunk.id}
          chunkIndex={chunk.chunk_index}
          onClose={() => setShowSplitModal(false)}
        />
      )}
    </div>
  )
}
