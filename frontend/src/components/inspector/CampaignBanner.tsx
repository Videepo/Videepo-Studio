import { useCallback, useEffect, useState } from 'react'
import { ChevronDown, ChevronUp, Clock, Moon, Pause, Play, Rocket, Square } from 'lucide-react'
import { api, type DirectorCampaign, type DirectorCampaignEvent } from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'

interface CampaignBannerProps {
  projectId: string
  refreshToken: number
  onCampaignCompleted: () => void
}

function formatRemaining(deadlineIso?: string | null): string {
  if (!deadlineIso) return ''
  const ms = new Date(deadlineIso).getTime() - Date.now()
  if (Number.isNaN(ms)) return ''
  if (ms <= 0) return 'cutoff reached'
  const mins = Math.ceil(ms / 60000)
  const h = Math.floor(mins / 60)
  const m = mins % 60
  return h > 0 ? `${h}h ${m}m left` : `${m}m left`
}

export function CampaignBanner({ projectId, refreshToken, onCampaignCompleted }: CampaignBannerProps) {
  const pushToast = useVideepoStore((s) => s.pushToast)
  const [active, setActive] = useState<DirectorCampaign | null>(null)
  const [events, setEvents] = useState<DirectorCampaignEvent[]>([])
  const [expanded, setExpanded] = useState(false)
  const [launcherOpen, setLauncherOpen] = useState(false)
  const [busy, setBusy] = useState(false)

  // Quick Overnight Campaign Launcher defaults (Quality-first!)
  const [durationMin, setDurationMin] = useState(300)
  const [qaMode, setQaMode] = useState<'hybrid' | 'local_only' | 'frontier_only'>('hybrid')
  const [frontierCap, setFrontierCap] = useState(25)
  const [includeDojo, setIncludeDojo] = useState(false)
  const [includeWaveB, setIncludeWaveB] = useState(true)
  const [autoCuts, setAutoCuts] = useState(true)

  const prevStatusRef = useState<{ id: string | null; status: string | null }>({ id: null, status: null })[0]

  const fetchCampaign = useCallback(async () => {
    try {
      const res = await api.listProjectCampaigns(projectId)
      const cur = res.active_campaign
      if (prevStatusRef.id && prevStatusRef.status && ['running', 'stopping'].includes(prevStatusRef.status) && !cur) {
        onCampaignCompleted()
      }
      prevStatusRef.id = cur?.id || null
      prevStatusRef.status = cur?.status || null
      setActive(cur)
      if (cur && expanded) {
        const evRes = await api.listCampaignEvents(cur.id, 30)
        setEvents(evRes.events || [])
      }
    } catch {
      // ignore background poll hiccups
    }
  }, [projectId, expanded, onCampaignCompleted, prevStatusRef])

  useEffect(() => {
    fetchCampaign()
  }, [fetchCampaign, refreshToken])

  useEffect(() => {
    if (!active) return
    const timer = window.setInterval(() => {
      fetchCampaign()
    }, 10000)
    return () => window.clearInterval(timer)
  }, [active, fetchCampaign])

  useEffect(() => {
    if (active && expanded) {
      api
        .listCampaignEvents(active.id, 30)
        .then((r) => setEvents(r.events || []))
        .catch(() => {})
    }
  }, [active, expanded])

  const handleLaunchQuick = async () => {
    setBusy(true)
    try {
      const stages: Array<{ key: string; type: string; title: string }> = []
      if (includeDojo) {
        stages.push({ key: 'dojo_ab', type: 'dojo_ab', title: 'Dojo LoRA A/B + Frontier Score Gate' })
      }
      stages.push({ key: 'wave_a', type: 'wave_a_unrendered', title: 'Wave A: Missing Keyframes & Unrendered Clips' })
      if (includeWaveB) {
        stages.push({ key: 'wave_b', type: 'wave_b_upgrades', title: 'Wave B: Drift & Legacy Model Upgrades' })
      }
      const res = await api.createProjectCampaign(projectId, {
        title: `Overnight Autonomous Run (${Math.round((durationMin / 60) * 10) / 10}h · Quality Default)`,
        brief_text: 'Quality-first MiniMax H3 LightX2V-Silver overnight campaign with Hybrid Visual QA.',
        stages,
        config: {
          max_duration_minutes: durationMin,
          qa_mode: qaMode,
          frontier_call_cap: frontierCap,
          allow_autonomous_structural_edits: autoCuts,
        },
        auto_start: true,
      })
      setActive(res.campaign)
      setLauncherOpen(false)
      pushToast('success', `Launched server-side campaign: ${res.campaign.title}`)
    } catch (err: any) {
      pushToast('error', err?.message || 'Failed to launch campaign')
    } finally {
      setBusy(false)
    }
  }

  if (!active) {
    return (
      <div className="px-3 py-1.5 border-b border-[#23283d] bg-[#0e1220] shrink-0">
        <div className="flex items-center justify-between gap-2">
          <div className="text-[10px] text-slate-400 flex items-center gap-1.5">
            <Moon className="w-3 h-3 text-indigo-300" />
            <span>Server-Side Overnight Campaigns (survives browser close)</span>
          </div>
          <button
            type="button"
            onClick={() => setLauncherOpen((v) => !v)}
            className="px-2 py-0.5 rounded bg-indigo-500/20 hover:bg-indigo-500/30 border border-indigo-400/40 text-indigo-200 text-[10px] font-semibold flex items-center gap-1 cursor-pointer"
          >
            <Rocket className="w-3 h-3" />
            {launcherOpen ? 'Close' : 'Overnight Run'}
          </button>
        </div>

        {launcherOpen && (
          <div className="mt-2 p-2.5 rounded-lg bg-[#13182b] border border-indigo-500/35 space-y-2 text-[11px]">
            <div className="grid grid-cols-3 gap-2">
              <div>
                <label className="block text-[9px] text-slate-400">Time Budget (min)</label>
                <input
                  type="number"
                  min={15}
                  max={720}
                  step={15}
                  value={durationMin}
                  onChange={(e) => setDurationMin(Number(e.target.value))}
                  className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0a0d17] border border-[#2a3352] text-white font-mono text-[11px]"
                />
              </div>
              <div>
                <label className="block text-[9px] text-slate-400">Visual QA Mode</label>
                <select
                  value={qaMode}
                  onChange={(e) => setQaMode(e.target.value as any)}
                  className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0a0d17] border border-[#2a3352] text-white text-[11px]"
                >
                  <option value="hybrid">Hybrid (Local → Frontier)</option>
                  <option value="local_only">Local vLLM Only ($0)</option>
                  <option value="frontier_only">Frontier Vision Only</option>
                </select>
              </div>
              <div>
                <label className="block text-[9px] text-slate-400">Frontier Cap</label>
                <input
                  type="number"
                  min={0}
                  max={200}
                  value={frontierCap}
                  onChange={(e) => setFrontierCap(Number(e.target.value))}
                  className="w-full mt-0.5 px-1.5 py-1 rounded bg-[#0a0d17] border border-[#2a3352] text-white font-mono text-[11px]"
                />
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] text-slate-300">
              <label className="flex items-center gap-1 cursor-pointer">
                <input type="checkbox" checked={includeDojo} onChange={(e) => setIncludeDojo(e.target.checked)} />
                Dojo LoRA A/B (≥7.5 &amp; +0.5 Frontier gate)
              </label>
              <label className="flex items-center gap-1 cursor-pointer">
                <input type="checkbox" checked={includeWaveB} onChange={(e) => setIncludeWaveB(e.target.checked)} />
                Wave B Drift/Legacy Upgrades
              </label>
              <label className="flex items-center gap-1 cursor-pointer">
                <input type="checkbox" checked={autoCuts} onChange={(e) => setAutoCuts(e.target.checked)} />
                High-Confidence Auto-Cuts
              </label>
            </div>
            <div className="flex justify-end">
              <button
                type="button"
                disabled={busy}
                onClick={handleLaunchQuick}
                className="px-3 py-1 rounded bg-emerald-600 hover:bg-emerald-500 text-white font-semibold text-[11px] flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                <Rocket className="w-3 h-3" />
                {busy ? 'Launching...' : 'Approve & Launch Campaign'}
              </button>
            </div>
          </div>
        )}
      </div>
    )
  }

  const runningStage = active.stages.find((s) => s.status === 'running') || active.stages.find((s) => s.status === 'pending')
  const doneStages = active.stages.filter((s) => s.status === 'completed').length
  const frUsed = Number(active.config?.frontier_calls_used || 0)
  const frCap = Number(active.config?.frontier_call_cap || 25)

  return (
    <div className="px-3 py-2 border-b border-indigo-500/40 bg-indigo-950/35 shrink-0 space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <div className="min-w-0 flex items-center gap-1.5">
          <span
            className={`px-1.5 py-0.5 rounded text-[9px] font-bold uppercase ${
              active.status === 'running'
                ? 'bg-emerald-500/25 text-emerald-200 border border-emerald-400/40'
                : active.status === 'paused'
                  ? 'bg-amber-500/25 text-amber-200 border border-amber-400/40'
                  : 'bg-sky-500/25 text-sky-200 border border-sky-400/40'
            }`}
          >
            {active.status}
          </span>
          <span className="text-[11px] font-semibold text-white truncate">{active.title}</span>
        </div>
        <div className="flex items-center gap-1 shrink-0">
          {active.status === 'running' ? (
            <button
              type="button"
              disabled={busy}
              onClick={async () => {
                setBusy(true)
                try {
                  const r = await api.pauseCampaign(active.id)
                  setActive(r.campaign)
                } finally {
                  setBusy(false)
                }
              }}
              title="Pause Campaign"
              className="p-1 rounded bg-[#182038] hover:bg-[#232f52] text-amber-200 cursor-pointer"
            >
              <Pause className="w-3 h-3" />
            </button>
          ) : active.status === 'paused' ? (
            <button
              type="button"
              disabled={busy}
              onClick={async () => {
                setBusy(true)
                try {
                  const r = await api.resumeCampaign(active.id)
                  setActive(r.campaign)
                } finally {
                  setBusy(false)
                }
              }}
              title="Resume Campaign"
              className="p-1 rounded bg-[#182038] hover:bg-[#232f52] text-emerald-200 cursor-pointer"
            >
              <Play className="w-3 h-3" />
            </button>
          ) : null}
          {active.status !== 'stopping' && (
            <button
              type="button"
              disabled={busy}
              onClick={async () => {
                setBusy(true)
                try {
                  const r = await api.stopCampaign(active.id)
                  setActive(r.campaign)
                  pushToast('info', 'Campaign stopping safely after current clip')
                } finally {
                  setBusy(false)
                }
              }}
              title="Stop Safely After Current Clip & Post Report"
              className="p-1 rounded bg-rose-950/60 hover:bg-rose-900/70 text-rose-200 cursor-pointer"
            >
              <Square className="w-3 h-3" />
            </button>
          )}
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="p-1 rounded bg-[#182038] hover:bg-[#232f52] text-slate-300 cursor-pointer"
          >
            {expanded ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
          </button>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5 text-[10px] text-slate-300">
        <span>
          Stage {doneStages}/{active.stages.length}:{' '}
          <strong className="text-indigo-200">{runningStage?.title || 'Finalizing'}</strong>
        </span>
        <span className="flex items-center gap-1 text-slate-400">
          <Clock className="w-2.5 h-2.5" />
          {formatRemaining(active.deadline_at)}
        </span>
        <span className="text-fuchsia-200 font-mono">
          Frontier: {frUsed}/{frCap}
        </span>
      </div>

      {expanded && (
        <div className="mt-1.5 max-h-36 overflow-y-auto rounded bg-[#0a0d17] border border-[#232c47] p-2 space-y-1 text-[10px] font-mono">
          {events.length === 0 ? (
            <div className="text-slate-500">Waiting for worker events...</div>
          ) : (
            events.map((ev) => (
              <div
                key={ev.id}
                className={
                  ev.level === 'error'
                    ? 'text-rose-300'
                    : ev.level === 'warning'
                      ? 'text-amber-200'
                      : 'text-slate-300'
                }
              >
                <span className="text-slate-500">[{ev.stage_key}]</span> {ev.message}
              </div>
            ))
          )}
        </div>
      )}
    </div>
  )
}
