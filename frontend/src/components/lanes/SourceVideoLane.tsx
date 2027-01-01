import { useRef, useState } from 'react'
import {
  FileText,
  FileVideo,
  Link2,
  Loader2,
  Maximize2,
  Mic,
  Play,
  Square,
  Trash2,
  UploadCloud,
  Wand2,
} from 'lucide-react'
import { api, mediaUrl } from '../../api/client'
import {
  formatTimecode,
  pauseOtherInlineVideos,
  useVideepoStore,
} from '../../store/useVideepoStore'
import type { Project } from '../../types/videepo'

export function SourceVideoLane({ project }: { project: Project }) {
  const jobs = useVideepoStore((s) => s.jobs)
  const inspector = useVideepoStore((s) => s.inspector)
  const upsertProject = useVideepoStore((s) => s.upsertProject)
  const setInspector = useVideepoStore((s) => s.setInspector)
  const setVideoLightbox = useVideepoStore((s) => s.setVideoLightbox)
  const refreshActiveProjectData = useVideepoStore((s) => s.refreshActiveProjectData)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const [dragOver, setDragOver] = useState(false)
  const [localPath, setLocalPath] = useState('')
  const [busyUpload, setBusyUpload] = useState(false)
  const videoRef = useRef<HTMLVideoElement | null>(null)

  const splitJob = jobs.find(
    (j) => j.job_type === 'split' && (j.status === 'running' || j.status === 'queued'),
  )
  const transcribeJob = jobs.find(
    (j) => j.job_type === 'transcribe' && (j.status === 'running' || j.status === 'queued'),
  )
  const isSelected = inspector.kind === 'source_video'

  const handleFileUpload = async (file: File) => {
    setBusyUpload(true)
    try {
      const updated = await api.uploadSourceVideo(project.id, file)
      upsertProject(updated)
      setInspector({ kind: 'source_video' })
      pushToast('success', `Uploaded "${file.name}"`)
    } catch (err: any) {
      pushToast('error', `Upload failed: ${err.message}`)
    } finally {
      setBusyUpload(false)
    }
  }

  const handleAttachPath = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!localPath.trim()) return
    setBusyUpload(true)
    try {
      const updated = await api.attachSourceVideo(project.id, localPath.trim())
      upsertProject(updated)
      setLocalPath('')
      setInspector({ kind: 'source_video' })
      pushToast('success', `Attached local source video (zero-copy)`)
    } catch (err: any) {
      pushToast('error', `Attach failed: ${err.message}`)
    } finally {
      setBusyUpload(false)
    }
  }

  const handleProcess = async () => {
    try {
      await api.processSourceVideo(project.id, {
        width: project.width,
        height: project.height,
        effective_fps: project.effective_fps,
        detector: project.detector,
        threshold: project.threshold,
        min_scene_frames: project.min_scene_frames,
        max_chunk_frames: project.max_chunk_frames,
      })
      pushToast('info', `Started ${project.detector === 'transnetv2' ? 'TransNetV2' : 'PySceneDetect'} + FFmpeg chunk splitting...`)
    } catch (err: any) {
      pushToast('error', `Process failed: ${err.message}`)
    }
  }

  const handleTranscribe = async () => {
    try {
      const wm = project.whisper_model || 'small.en'
      await api.transcribeProject(project.id, { model_size: wm })
      pushToast('info', `Queued faster-whisper (${wm}, CPU 0 VRAM) dialogue transcription...`)
    } catch (err: any) {
      pushToast('error', `Transcribe failed: ${err.message}`)
    }
  }

  const handleStopSplit = async () => {
    if (!splitJob) return
    await api.stopJob(splitJob.id)
  }

  const handleDeleteSource = async () => {
    const hasChunks = (project.stats?.chunk_count || 0) > 0
    const msg = hasChunks
      ? 'Remove source video and clear its derived timeline chunks?'
      : 'Remove source video from this project?'
    if (!window.confirm(msg)) return
    try {
      const updated = await api.deleteSourceVideo(project.id, true)
      upsertProject(updated)
      await refreshActiveProjectData()
      pushToast('info', 'Removed source video')
    } catch (err: any) {
      pushToast('error', `Delete failed: ${err.message}`)
    }
  }

  return (
    <div
      onClick={() => setInspector({ kind: 'source_video' })}
      className={`h-full w-full rounded-xl border transition-colors p-3 flex items-center gap-4 ${
        isSelected
          ? 'bg-[#151a2a] border-sky-500/50 shadow-lg shadow-sky-950/30'
          : 'bg-[#131724] border-[#242a40] hover:border-[#333d5c]'
      }`}
    >
      {!project.source_video_path ? (
        <div className="flex-1 flex flex-wrap items-center gap-4">
          {/* Drag and Drop Zone */}
          <label
            onDragOver={(e) => {
              e.preventDefault()
              setDragOver(true)
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDragOver(false)
              const f = e.dataTransfer.files?.[0]
              if (f) handleFileUpload(f)
            }}
            className={`flex-1 min-w-[260px] h-[116px] rounded-lg border-2 border-dashed flex flex-col items-center justify-center gap-1.5 cursor-pointer transition-colors ${
              dragOver
                ? 'border-sky-400 bg-sky-500/15 text-sky-200'
                : 'border-[#2e3754] bg-[#0e111b] hover:border-sky-500/60 text-slate-300'
            }`}
          >
            {busyUpload ? (
              <Loader2 className="w-6 h-6 text-sky-400 animate-spin" />
            ) : (
              <UploadCloud className="w-6 h-6 text-sky-400" />
            )}
            <span className="text-xs font-medium">
              {busyUpload ? 'Loading source video...' : 'Drag & drop source video here (or click to upload)'}
            </span>
            <span className="text-[10px] text-slate-500">MP4 · MKV · WebM · MOV</span>
            <input
              type="file"
              accept="video/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0]
                if (f) handleFileUpload(f)
              }}
            />
          </label>

          {/* Zero-Copy Local File Path Attach */}
          <form
            onSubmit={handleAttachPath}
            onClick={(e) => e.stopPropagation()}
            className="w-[340px] max-w-full flex flex-col gap-2 p-3 rounded-lg bg-[#0e111b] border border-[#242a40]"
          >
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-300">
              <Link2 className="w-3.5 h-3.5 text-sky-400" />
              Attach Local Path (Zero-Copy)
            </div>
            <input
              value={localPath}
              onChange={(e) => setLocalPath(e.target.value)}
              placeholder="/data/videepo/sources/episode_01.mp4"
              className="w-full px-2.5 py-1.5 rounded bg-[#141827] border border-[#2a314a] text-xs font-mono text-slate-200 focus:outline-none focus:border-sky-500"
            />
            <button
              type="submit"
              disabled={busyUpload || !localPath.trim()}
              className="self-end px-3 py-1 rounded bg-sky-600 hover:bg-sky-500 text-xs font-medium text-white disabled:opacity-40 cursor-pointer"
            >
              Attach File
            </button>
          </form>
        </div>
      ) : (
        <div className="flex-1 flex items-center gap-4 min-w-0">
          {/* Inline Video Player */}
          <div
            className="relative w-56 h-[120px] shrink-0 rounded-lg overflow-hidden bg-black border border-[#2a324d] group"
            onClick={(e) => e.stopPropagation()}
          >
            <video
              ref={videoRef}
              src={mediaUrl.sourceVideo(project.id, project.updated_at)}
              data-inline-player="true"
              controls
              preload="metadata"
              onPlay={() => pauseOtherInlineVideos(videoRef.current)}
              className="w-full h-full object-contain bg-black"
            />
            <button
              onClick={() => {
                videoRef.current?.pause()
                setVideoLightbox({
                  mode: 'single',
                  title: project.source_meta.filename || project.name,
                  subtitle: `${project.source_meta.width || project.width}×${project.source_meta.height || project.height} · ${project.source_meta.fps || project.effective_fps}fps · ${formatTimecode(project.source_meta.duration || 0)}`,
                  src: mediaUrl.sourceVideo(project.id, project.updated_at),
                })
              }}
              title="Expand source video in large hover viewer"
              className="absolute top-1.5 right-1.5 p-1.5 rounded-md bg-black/70 hover:bg-black/95 text-white border border-white/15 opacity-90 hover:opacity-100 cursor-pointer"
            >
              <Maximize2 className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* Info & Action Bar */}
          <div className="flex-1 min-w-0 flex flex-col justify-between gap-2">
            <div>
              <div className="flex items-center gap-2">
                <FileVideo className="w-4 h-4 text-sky-400 shrink-0" />
                <h4 className="text-sm font-medium text-white truncate">
                  {project.source_meta.filename || project.source_video_path}
                </h4>
                <span className="text-[10px] uppercase px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-300 border border-sky-500/30">
                  {project.source_mode}
                </span>
              </div>
              <div className="text-xs text-slate-400 mt-1 flex flex-wrap items-center gap-3">
                <span>
                  {project.source_meta.width || '?'}×{project.source_meta.height || '?'} @{' '}
                  {project.source_meta.fps ? project.source_meta.fps.toFixed(2) : '?'} fps
                </span>
                <span>Duration: {formatTimecode(project.source_meta.duration || 0)}</span>
                <span>Audio: {project.source_meta.has_audio ? 'Original Track Ready' : 'None'}</span>
                <span>
                  Split Target: {project.width}×{project.height} @ {project.effective_fps}fps (max {project.max_chunk_frames}f)
                </span>
              </div>
            </div>

            {splitJob ? (
              <div className="flex items-center gap-3">
                <div className="flex-1 bg-[#0e111b] rounded-full h-2 overflow-hidden border border-[#262d47]">
                  <div
                    className="bg-sky-400 h-full transition-all duration-300"
                    style={{
                      width:
                        splitJob.progress_total > 0
                          ? `${Math.min(100, (splitJob.progress_current / splitJob.progress_total) * 100)}%`
                          : '25%',
                    }}
                  />
                </div>
                <span className="text-xs text-sky-300 shrink-0">{splitJob.stage_label}</span>
                <button
                  onClick={(e) => {
                    e.stopPropagation()
                    handleStopSplit()
                  }}
                  className="px-2.5 py-1 rounded-md bg-rose-500/20 hover:bg-rose-500/35 text-rose-200 border border-rose-500/40 text-xs flex items-center gap-1 cursor-pointer"
                >
                  <Square className="w-3 h-3 fill-current" />
                  Stop
                </button>
              </div>
            ) : (
              <div className="flex items-center gap-2.5" onClick={(e) => e.stopPropagation()}>
                <button
                  onClick={handleProcess}
                  className="px-3.5 py-1.5 rounded-md bg-sky-600 hover:bg-sky-500 text-white text-xs font-medium flex items-center gap-1.5 shadow-md shadow-sky-900/30 cursor-pointer"
                >
                  <Wand2 className="w-3.5 h-3.5" />
                  {(project.stats?.chunk_count || 0) > 0 ? 'Re-Process Chunks' : 'Process Source Video'}
                </button>

                {project.source_meta.has_audio && (
                  transcribeJob ? (
                    <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-teal-500/15 border border-teal-500/35 text-xs text-teal-200">
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-teal-300" />
                      <span className="max-w-[190px] truncate">{transcribeJob.stage_label}</span>
                      <button
                        onClick={() => api.stopJob(transcribeJob.id)}
                        className="ml-1 text-rose-300 hover:text-rose-200 cursor-pointer"
                        title="Stop transcription"
                      >
                        <Square className="w-3 h-3 fill-current" />
                      </button>
                    </div>
                  ) : (
                    <button
                      onClick={handleTranscribe}
                      title="Transcribe episode dialogue locally with faster-whisper (CPU, 0 VRAM) to ground VLM/Astra motion cues & generate .SRT subtitles"
                      className="px-3 py-1.5 rounded-md bg-teal-600/25 hover:bg-teal-600/40 text-teal-100 border border-teal-500/40 text-xs font-medium flex items-center gap-1.5 cursor-pointer"
                    >
                      <Mic className="w-3.5 h-3.5 text-teal-300" />
                      {project.transcript_status ? 'Re-Transcribe' : 'Transcribe Audio'}
                    </button>
                  )
                )}

                {project.transcript_status && (
                  <a
                    href={api.projectTranscriptSrtUrl(project.id)}
                    download
                    title={`Download episode .SRT (${project.transcript_status.model_used})`}
                    className="px-2.5 py-1.5 rounded-md bg-[#162229] hover:bg-[#1e303a] text-teal-200 border border-teal-500/30 text-xs flex items-center gap-1"
                  >
                    <FileText className="w-3.5 h-3.5" />
                    .SRT
                  </a>
                )}

                <button
                  onClick={() => {
                    if (videoRef.current) {
                      if (videoRef.current.paused) {
                        pauseOtherInlineVideos(videoRef.current)
                        videoRef.current.play().catch(() => {})
                      } else {
                        videoRef.current.pause()
                      }
                    }
                  }}
                  className="px-3 py-1.5 rounded-md bg-[#1c2134] hover:bg-[#252c44] text-slate-200 border border-[#2d3552] text-xs flex items-center gap-1.5 cursor-pointer"
                >
                  <Play className="w-3.5 h-3.5" />
                  Play Inline
                </button>

                <button
                  onClick={handleDeleteSource}
                  title="Delete source video"
                  className="ml-auto px-2.5 py-1.5 rounded-md bg-rose-950/40 hover:bg-rose-500/25 text-rose-300 border border-rose-500/30 text-xs flex items-center gap-1.5 cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Delete
                </button>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
