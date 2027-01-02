import { useEffect, useState } from 'react'
import { CheckCircle2, MessageSquarePlus, Send, X } from 'lucide-react'
import { api } from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'

type FeedbackCategory = 'bug' | 'ux' | 'idea' | 'quality'

const CATEGORIES: { id: FeedbackCategory; label: string; hint: string }[] = [
  { id: 'bug', label: 'Bug', hint: 'Something broke, crashed, or behaved unexpectedly' },
  { id: 'ux', label: 'UX / Friction', hint: 'Confusing layout, missing label, awkward flow' },
  { id: 'idea', label: 'Feature Idea', hint: 'New capability or workflow improvement' },
  { id: 'quality', label: 'Output Quality', hint: 'Visual/audio quality or model behavior' },
]

export function AppFeedbackModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const projects = useVideepoStore((s) => s.projects)
  const activeProjectId = useVideepoStore((s) => s.activeProjectId)
  const workspaceMode = useVideepoStore((s) => s.workspaceMode)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const activeProject = projects.find((p) => p.id === activeProjectId) || null

  const [category, setCategory] = useState<FeedbackCategory>('ux')
  const [note, setNote] = useState('')
  const [attachProject, setAttachProject] = useState(true)
  const [submitting, setSubmitting] = useState(false)
  const [recent, setRecent] = useState<any[]>([])
  const [loadingRecent, setLoadingRecent] = useState(false)

  const loadRecent = async () => {
    setLoadingRecent(true)
    try {
      const res = await api.listAppFeedback()
      setRecent((res.items || []).slice(0, 8))
    } catch {
      setRecent([])
    } finally {
      setLoadingRecent(false)
    }
  }

  useEffect(() => {
    if (!open) return
    setAttachProject(Boolean(activeProjectId))
    loadRecent()
  }, [open, activeProjectId])

  if (!open) return null

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!note.trim()) return
    setSubmitting(true)
    try {
      await api.createAppFeedback({
        category,
        note: note.trim(),
        project_id: attachProject && activeProjectId ? activeProjectId : null,
        context: {
          view: activeProject ? workspaceMode : 'welcome',
          viewport: `${window.innerWidth}x${window.innerHeight}`,
          url_path: window.location.pathname,
        },
      })
      setNote('')
      pushToast('success', 'Feedback submitted — thank you!')
      await loadRecent()
    } catch (err: any) {
      pushToast('error', err?.message || 'Failed to submit feedback')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-lg rounded-2xl bg-[#111524] border border-[#2a3354] shadow-2xl overflow-hidden flex flex-col max-h-[85vh]">
        <div className="px-5 py-3.5 border-b border-[#232b45] bg-[#0d111d] flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-amber-500/15 border border-amber-400/35 flex items-center justify-center">
              <MessageSquarePlus className="w-4 h-4 text-amber-300" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-white">Send Developer Feedback</h2>
              <p className="text-[11px] text-slate-400">
                Report a bug, UX friction, or feature idea anywhere in Videepo.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-[#1e253b] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-4 overflow-y-auto">
          <form onSubmit={handleSubmit} className="space-y-3">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
              {CATEGORIES.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  onClick={() => setCategory(c.id)}
                  title={c.hint}
                  className={`px-2.5 py-1.5 rounded-lg text-xs font-medium border transition cursor-pointer ${
                    category === c.id
                      ? 'bg-amber-500/20 text-amber-100 border-amber-400/60'
                      : 'bg-[#161c2f] text-slate-300 border-[#283252] hover:text-white'
                  }`}
                >
                  {c.label}
                </button>
              ))}
            </div>

            <textarea
              rows={4}
              value={note}
              onChange={(e) => setNote(e.target.value)}
              placeholder={CATEGORIES.find((c) => c.id === category)?.hint || 'Describe your feedback...'}
              className="w-full p-3 rounded-lg bg-[#0b0e18] border border-[#2a3354] text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-amber-400 resize-y"
            />

            {activeProject && (
              <label className="flex items-center gap-2 text-[11px] text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={attachProject}
                  onChange={(e) => setAttachProject(e.target.checked)}
                  className="accent-amber-400"
                />
                <span>
                  Attach active project context (<strong className="text-slate-100">{activeProject.name}</strong> ·{' '}
                  {workspaceMode})
                </span>
              </label>
            )}

            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={onClose}
                className="px-3 py-1.5 rounded-lg bg-[#192036] hover:bg-[#232c48] text-slate-300 text-xs cursor-pointer"
              >
                Close
              </button>
              <button
                type="submit"
                disabled={submitting || !note.trim()}
                className="px-4 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-500 disabled:opacity-50 text-white text-xs font-medium flex items-center gap-1.5 cursor-pointer"
              >
                <Send className="w-3.5 h-3.5" />
                {submitting ? 'Sending...' : 'Submit Feedback'}
              </button>
            </div>
          </form>

          <div className="pt-3 border-t border-[#232b45] space-y-2">
            <div className="flex items-center justify-between text-[11px] font-semibold text-slate-300">
              <span>Recent Submitted Feedback ({recent.length})</span>
              {loadingRecent && <span className="text-[10px] text-slate-500">Loading...</span>}
            </div>
            {recent.length === 0 ? (
              <div className="text-[11px] text-slate-500">No feedback submitted yet.</div>
            ) : (
              <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
                {recent.map((item) => (
                  <div
                    key={item.id}
                    className="p-2.5 rounded-lg bg-[#0c101c] border border-[#222a44] text-[11px] space-y-1"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <span className="px-1.5 py-0.2 rounded bg-amber-500/20 text-amber-200 text-[9px] uppercase font-semibold">
                          {item.category}
                        </span>
                        <span className="px-1.5 py-0.2 rounded bg-slate-700/60 text-slate-300 text-[9px] uppercase">
                          {item.scope === 'chunk' ? `Chunk #${item.chunk_index ?? '?'}` : 'App'}
                        </span>
                        {item.project_name && (
                          <span className="text-[10px] text-cyan-300 truncate max-w-[160px]">{item.project_name}</span>
                        )}
                      </div>
                      <span
                        className={`text-[9px] px-1.5 py-0.2 rounded uppercase font-semibold ${
                          item.status === 'resolved'
                            ? 'bg-emerald-500/20 text-emerald-300'
                            : item.status === 'in_progress'
                              ? 'bg-cyan-500/20 text-cyan-300'
                              : 'bg-rose-500/20 text-rose-300'
                        }`}
                      >
                        {item.status}
                      </span>
                    </div>
                    <div className="text-slate-200 whitespace-pre-wrap">{item.note}</div>
                    {item.resolution_note && (
                      <div className="flex items-start gap-1 text-[10px] text-emerald-300 bg-emerald-950/35 border border-emerald-500/25 rounded px-2 py-1">
                        <CheckCircle2 className="w-3 h-3 shrink-0 mt-0.5" />
                        <span>Dev note: {item.resolution_note}</span>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
