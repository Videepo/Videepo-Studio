import { useState } from 'react'
import {
  CheckCircle2,
  ChevronDown,
  Combine,
  Download,
  FileText,
  Loader2,
  Maximize2,
  Trash2,
} from 'lucide-react'
import { api } from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'
import { SyncedMergePlayer } from '../modals/VideoLightboxModal'

export function MergeLane() {
  const activeProjectId = useVideepoStore((s) => s.activeProjectId)
  const projects = useVideepoStore((s) => s.projects)
  const activeProject = projects.find((p) => p.id === activeProjectId) || null
  const chunks = useVideepoStore((s) => s.chunks)
  const selectedChunkIds = useVideepoStore((s) => s.selectedChunkIds)
  const merges = useVideepoStore((s) => s.merges)
  const jobs = useVideepoStore((s) => s.jobs)
  const activeMergeId = useVideepoStore((s) => s.activeMergeId)
  const setActiveMergeId = useVideepoStore((s) => s.setActiveMergeId)
  const setInspector = useVideepoStore((s) => s.setInspector)
  const setVideoLightbox = useVideepoStore((s) => s.setVideoLightbox)
  const refreshActiveProjectData = useVideepoStore((s) => s.refreshActiveProjectData)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const [scope, setScope] = useState<'all_rendered' | 'selected'>('all_rendered')
  const [cutName, setCutName] = useState('')
  const [showNleMenu, setShowNleMenu] = useState(false)
  const [exportingNle, setExportingNle] = useState(false)
  const [includeSourceTrack, setIncludeSourceTrack] = useState(true)
  const [includeAltTakes, setIncludeAltTakes] = useState(false)
  const [preserveEpisodeTc, setPreserveEpisodeTc] = useState(false)

  const renderedChunks = chunks.filter((c) => c.video_takes.some((v) => v.is_active))
  const selectedRenderedChunks = chunks.filter(
    (c) => selectedChunkIds.includes(c.id) && c.video_takes.some((v) => v.is_active),
  )

  const targetCount = scope === 'all_rendered' ? renderedChunks.length : selectedRenderedChunks.length
  const mergeJob = jobs.find((j) => j.job_type === 'merge' && (j.status === 'running' || j.status === 'queued'))
  const activeMerge = merges.find((m) => m.id === activeMergeId) || merges[0] || null

  const handleMerge = async () => {
    if (!activeProjectId || targetCount === 0) return
    try {
      await api.createMerge(activeProjectId, {
        scope,
        name: cutName.trim() || undefined,
        chunk_ids: scope === 'selected' ? selectedRenderedChunks.map((c) => c.id) : [],
      })
      setCutName('')
      pushToast('info', `Queued chronological merge of ${targetCount} chunk(s)...`)
    } catch (err: any) {
      pushToast('error', `Merge failed: ${err.message}`)
    }
  }

  const handleExportTimeline = async (format: 'fcpxml' | 'otio' | 'edl') => {
    if (!activeProjectId || targetCount === 0) return
    setExportingNle(true)
    setShowNleMenu(false)
    try {
      const { blob, filename } = await api.exportTimeline(activeProjectId, {
        format,
        scope,
        chunk_ids: scope === 'selected' ? selectedRenderedChunks.map((c) => c.id) : [],
        name: cutName.trim() || undefined,
        include_source_track: includeSourceTrack,
        include_alt_takes: includeAltTakes,
        preserve_episode_timecode: preserveEpisodeTc,
      })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = filename
      document.body.appendChild(a)
      a.click()
      a.remove()
      URL.revokeObjectURL(url)
      pushToast('success', `Exported NLE timeline: ${filename}`)
    } catch (err: any) {
      pushToast('error', `NLE export failed: ${err.message}`)
    } finally {
      setExportingNle(false)
    }
  }

  const handleDeleteMerge = async (e: React.MouseEvent, mergeId: string) => {
    e.stopPropagation()
    if (!window.confirm('Delete this merged video cut?')) return
    try {
      await api.deleteMerge(mergeId)
      await refreshActiveProjectData()
      pushToast('info', 'Deleted merged cut')
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  return (
    <div className="w-full rounded-xl border border-[#262c44] bg-[#131724] p-3.5 flex flex-col gap-3">
      {/* Top Merge Builder Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex rounded-md overflow-hidden border border-[#2a314c] text-xs bg-[#0d1019]">
            <button
              onClick={() => setScope('all_rendered')}
              className={`px-2.5 py-1.5 cursor-pointer ${
                scope === 'all_rendered'
                  ? 'bg-rose-500/20 text-rose-200 font-medium'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              All Rendered ({renderedChunks.length})
            </button>
            <button
              onClick={() => setScope('selected')}
              className={`px-2.5 py-1.5 cursor-pointer ${
                scope === 'selected'
                  ? 'bg-rose-500/20 text-rose-200 font-medium'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Selected Columns ({selectedRenderedChunks.length}/{selectedChunkIds.length} ready)
            </button>
          </div>

          <input
            value={cutName}
            onChange={(e) => setCutName(e.target.value)}
            placeholder="Optional cut label (e.g. Raptorix Spot Check)"
            className="w-60 px-2.5 py-1.5 rounded-md bg-[#0d1019] border border-[#2a314c] text-xs text-slate-200 focus:outline-none focus:border-rose-500"
          />

          <button
            onClick={handleMerge}
            disabled={targetCount === 0 || Boolean(mergeJob)}
            className="px-3.5 py-1.5 rounded-md bg-rose-600 hover:bg-rose-500 disabled:opacity-40 text-white text-xs font-medium flex items-center gap-1.5 shadow-md shadow-rose-950/40 cursor-pointer"
          >
            {mergeJob ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Combine className="w-3.5 h-3.5" />}
            {mergeJob ? mergeJob.stage_label : `Merge ${targetCount} Chunk${targetCount === 1 ? '' : 's'}`}
          </button>

          <div className="relative">
            <button
              onClick={() => setShowNleMenu((v) => !v)}
              disabled={targetCount === 0 || exportingNle}
              title="Export multi-track timeline (.fcpxml / .otio / .edl) for DaVinci Resolve, Final Cut Pro, or Premiere Pro"
              className="px-3 py-1.5 rounded-md bg-[#1a2238] hover:bg-[#232e4c] disabled:opacity-40 text-sky-200 border border-sky-500/35 text-xs font-medium flex items-center gap-1.5 cursor-pointer"
            >
              {exportingNle ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
              Export NLE
              <ChevronDown className="w-3 h-3" />
            </button>
            {showNleMenu && (
              <div className="absolute left-0 top-full mt-1.5 z-40 w-64 rounded-lg bg-[#111626] border border-[#2d3756] shadow-2xl p-2.5 space-y-2 text-xs">
                <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
                  NLE Timeline Options
                </div>
                <label className="flex items-center gap-2 text-[11px] text-slate-200 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={includeSourceTrack}
                    onChange={(e) => setIncludeSourceTrack(e.target.checked)}
                    className="accent-sky-400"
                  />
                  Include V1 Source Reference Track
                </label>
                <label className="flex items-center gap-2 text-[11px] text-slate-200 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={includeAltTakes}
                    onChange={(e) => setIncludeAltTakes(e.target.checked)}
                    className="accent-sky-400"
                  />
                  Include V3 Alternate Takes (Disabled)
                </label>
                <label className="flex items-center gap-2 text-[11px] text-slate-200 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={preserveEpisodeTc}
                    onChange={(e) => setPreserveEpisodeTc(e.target.checked)}
                    className="accent-sky-400"
                  />
                  Lock Episode Timecode (Insert Gaps)
                </label>
                <div className="pt-1.5 border-t border-[#222a42] flex flex-col gap-1">
                  <button
                    onClick={() => handleExportTimeline('fcpxml')}
                    className="w-full text-left px-2.5 py-1.5 rounded bg-sky-600/20 hover:bg-sky-600/35 text-sky-100 border border-sky-500/30 cursor-pointer"
                  >
                    DaVinci Resolve / FCP (<strong>.fcpxml</strong>)
                  </button>
                  <button
                    onClick={() => handleExportTimeline('otio')}
                    className="w-full text-left px-2.5 py-1.5 rounded bg-[#182036] hover:bg-[#212c49] text-slate-100 border border-[#2a3454] cursor-pointer"
                  >
                    OpenTimelineIO (<strong>.otio</strong>)
                  </button>
                  <button
                    onClick={() => handleExportTimeline('edl')}
                    className="w-full text-left px-2.5 py-1.5 rounded bg-[#182036] hover:bg-[#212c49] text-slate-200 border border-[#2a3454] cursor-pointer"
                  >
                    Universal Cut List (<strong>.edl</strong>)
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Merged Cuts Selector */}
        {merges.length > 0 && (
          <div className="flex items-center gap-1.5 flex-wrap">
            {merges.slice(0, 6).map((m) => {
              const selected = activeMerge?.id === m.id
              return (
                <div
                  key={m.id}
                  onClick={() => {
                    setActiveMergeId(m.id)
                    setInspector({ kind: 'merge', mergeId: m.id })
                  }}
                  className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs border cursor-pointer ${
                    selected
                      ? 'bg-rose-500/20 border-rose-500/50 text-rose-100'
                      : 'bg-[#181d2e] border-[#28304a] text-slate-300 hover:border-slate-500'
                  }`}
                >
                  <CheckCircle2 className="w-3 h-3 text-rose-400" />
                  <span className="max-w-[160px] truncate">{m.name}</span>
                  <button
                    onClick={(e) => handleDeleteMerge(e, m.id)}
                    className="text-slate-400 hover:text-rose-300 ml-0.5 cursor-pointer"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </div>
              )
            })}
          </div>
        )}
      </div>

      {/* Active Merge Player */}
      {activeMerge ? (
        <div
          onClick={() => setInspector({ kind: 'merge', mergeId: activeMerge.id })}
          className="relative"
        >
          <div className="flex items-center justify-between mb-1.5">
            <div className="text-xs text-slate-300 flex items-center gap-2">
              <span className="font-medium text-white">{activeMerge.name}</span>
              <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#1a2033] text-slate-400 border border-[#2a324e]">
                {activeMerge.is_contiguous ? 'Contiguous · 1:1 Master Audio' : 'Spot-Check Subset · Matched Sequence'}
              </span>
            </div>
            <div className="flex items-center gap-1.5">
              {activeProject?.transcript_status && (
                <a
                  href={api.mergeSubtitlesSrtUrl(activeMerge.id)}
                  download
                  onClick={(e) => e.stopPropagation()}
                  title="Download time-shifted .SRT subtitles aligned 1:1 to this merged cut"
                  className="px-2.5 py-1 rounded bg-[#162229] hover:bg-[#1e303a] text-xs text-teal-200 border border-teal-500/35 flex items-center gap-1"
                >
                  <FileText className="w-3.5 h-3.5" />
                  Cut .SRT
                </a>
              )}
              <button
                onClick={(e) => {
                  e.stopPropagation()
                  setVideoLightbox({ mode: 'merge', merge: activeMerge, initialView: 'side-by-side' })
                }}
                className="px-2.5 py-1 rounded bg-[#1d2338] hover:bg-[#272f4a] text-xs text-rose-200 border border-rose-500/35 flex items-center gap-1 cursor-pointer"
              >
                <Maximize2 className="w-3.5 h-3.5" />
                Expand Large Compare
              </button>
            </div>
          </div>
          <SyncedMergePlayer key={activeMerge.id} merge={activeMerge} initialView="side-by-side" compact />
        </div>
      ) : (
        <div className="h-28 rounded-lg border border-dashed border-[#2c3450] bg-[#0e111b] flex items-center justify-center text-xs text-slate-500">
          Render one or more chunks in Swimlane 3 (Output Chunk), then click Merge to build your final cut & synchronized Side-by-Side validator.
        </div>
      )}
    </div>
  )
}
