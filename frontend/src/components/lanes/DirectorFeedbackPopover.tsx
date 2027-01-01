import { useState } from 'react'
import { Check, Combine, Loader2, ShieldAlert, ShieldCheck, Sparkles, Wand2, X } from 'lucide-react'
import { api, type DirectorFeedbackRecord, type VisionQAResult } from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'
import type { Chunk } from '../../types/videepo'
import { ChunkSplitPreviewPanel } from './ChunkSplitPreviewModal'

const QUICK_CHIPS = [
  'Lip Sync',
  'Wrong Tag',
  'Background Hallucination',
  'Anatomy / Face',
  'Motion Ghosting',
  'Reverse Pass',
  'Split Scene',
  'Merge Next',
]

export function DirectorFeedbackPopover({
  projectId,
  chunk,
  initialFrameIndex,
  onClose,
}: {
  projectId: string
  chunk: Chunk
  initialFrameIndex?: number | null
  onClose: () => void
}) {
  const characterBible = useVideepoStore((s) => s.characterBible)
  const replaceChunk = useVideepoStore((s) => s.replaceChunk)
  const upsertJobs = useVideepoStore((s) => s.upsertJobs)
  const selectProject = useVideepoStore((s) => s.selectProject)
  const pushToast = useVideepoStore((s) => s.pushToast)
  const [mergingStruct, setMergingStruct] = useState(false)

  const activeVid = chunk.video_takes.find((t) => t.is_active) || chunk.video_takes[0] || null
  const activeKf = chunk.keyframe_takes.find((t) => t.is_active) || chunk.keyframe_takes[0] || null
  const existingQa: VisionQAResult | null =
    (activeVid?.params?.vision_qa as VisionQAResult | undefined) ||
    (activeKf?.params?.vision_qa as VisionQAResult | undefined) ||
    null

  const [note, setNote] = useState(existingQa?.suggested_feedback_note || '')
  const [selectedChips, setSelectedChips] = useState<string[]>([])
  const [modeTab, setModeTab] = useState<'fix' | 'bug'>('fix')
  const [bugCategory, setBugCategory] = useState<'bug' | 'ux' | 'quality' | 'idea'>('bug')
  const [submittingBug, setSubmittingBug] = useState(false)
  const [proposing, setProposing] = useState(false)
  const [applying, setApplying] = useState(false)
  const [runningQa, setRunningQa] = useState(false)
  const [qaResult, setQaResult] = useState<VisionQAResult | null>(existingQa)
  const [record, setRecord] = useState<DirectorFeedbackRecord | null>(null)

  const [applyTags, setApplyTags] = useState(true)
  const [applyPrompts, setApplyPrompts] = useState(true)
  const [applyKnobs, setApplyKnobs] = useState(true)
  const [saveTasteRule, setSaveTasteRule] = useState(false)

  const formNameMap = new Map<string, string>()
  for (const c of characterBible?.characters || []) {
    for (const f of c.forms) {
      formNameMap.set(f.id, `${c.name} — ${f.name}`)
    }
  }

  const toggleChip = (chip: string) => {
    setSelectedChips((prev) => (prev.includes(chip) ? prev.filter((x) => x !== chip) : [...prev, chip]))
  }

  const handleRunVisionQa = async () => {
    setRunningQa(true)
    try {
      const res = await api.runChunkVisionQA(projectId, chunk.id, 'auto')
      setQaResult(res.qa)
      replaceChunk(res.chunk)
      if (!note.trim() && res.qa.suggested_feedback_note) {
        setNote(res.qa.suggested_feedback_note)
      }
      pushToast(
        res.qa.status === 'pass' ? 'success' : 'info',
        `Vision QA (${res.qa.stage}): ${res.qa.status.toUpperCase()} (${res.qa.score}/10)`,
      )
    } catch (err: any) {
      pushToast('error', err.message || 'Vision QA failed')
    } finally {
      setRunningQa(false)
    }
  }

  const handlePropose = async () => {
    if (!note.trim() && selectedChips.length === 0) {
      pushToast('error', 'Enter a director note or pick at least one quick chip.')
      return
    }
    setProposing(true)
    try {
      const rec = await api.proposeDirectorFeedback(projectId, chunk.id, {
        user_note: note.trim() || selectedChips.join(', '),
        quick_tags: selectedChips,
        frame_index: initialFrameIndex ?? null,
      })
      setRecord(rec)
      setSaveTasteRule(Boolean(rec.proposal.taste_memory_rule?.should_suggest))
    } catch (err: any) {
      pushToast('error', err.message || 'Failed to build fix proposal')
    } finally {
      setProposing(false)
    }
  }

  const handleApply = async (autoRender: boolean) => {
    if (!record) return
    setApplying(true)
    try {
      const res = await api.applyDirectorFeedback(projectId, chunk.id, record.id, {
        apply_tags: applyTags,
        apply_prompts: applyPrompts,
        apply_knobs: applyKnobs,
        save_taste_rule: saveTasteRule,
        auto_render: autoRender,
      })
      replaceChunk(res.chunk)
      if (Array.isArray(res.queued_jobs) && res.queued_jobs.length > 0) {
        upsertJobs(res.queued_jobs)
      }
      pushToast(
        'success',
        autoRender && res.queued_jobs.length > 0
          ? `Applied director fix & queued ${res.queued_jobs.length} job(s) for #${String(chunk.chunk_index).padStart(4, '0')}`
          : `Applied director fix to #${String(chunk.chunk_index).padStart(4, '0')}`,
      )
      onClose()
    } catch (err: any) {
      pushToast('error', err.message || 'Failed to apply director fix')
    } finally {
      setApplying(false)
    }
  }

  const prop = record?.proposal

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-[2px] p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-xl rounded-xl bg-[#121626] border border-violet-500/40 shadow-2xl overflow-hidden text-slate-200"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-4 py-3 bg-[#181d32] border-b border-[#262e49] flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Wand2 className="w-4 h-4 text-violet-300" />
            <span className="text-xs font-semibold text-white">
              Director Note &amp; Vision QA · Chunk #{String(chunk.chunk_index).padStart(4, '0')}
            </span>
            {initialFrameIndex != null && (
              <span className="px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-200 border border-cyan-500/35 text-[10px] font-mono">
                f{initialFrameIndex}
              </span>
            )}
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={runningQa || (!activeKf && !activeVid)}
              onClick={handleRunVisionQa}
              className="px-2 py-1 rounded bg-cyan-500/15 hover:bg-cyan-500/30 disabled:opacity-40 text-cyan-200 border border-cyan-500/35 text-[10px] font-medium flex items-center gap-1 cursor-pointer"
            >
              {runningQa ? <Loader2 className="w-3 h-3 animate-spin" /> : <ShieldCheck className="w-3 h-3" />}
              Run Vision QA
            </button>
            <button
              type="button"
              onClick={onClose}
              className="p-1 rounded hover:bg-white/10 text-slate-400 hover:text-white cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="p-4 space-y-3 max-h-[75vh] overflow-y-auto">
          <div className="flex items-center gap-1.5 border-b border-[#252d48] pb-2">
            <button
              type="button"
              onClick={() => setModeTab('fix')}
              className={`px-2.5 py-1 rounded text-[11px] font-medium cursor-pointer ${
                modeTab === 'fix'
                  ? 'bg-violet-600/35 text-violet-100 border border-violet-400/50'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Director Fix Plan
            </button>
            <button
              type="button"
              onClick={() => setModeTab('bug')}
              className={`px-2.5 py-1 rounded text-[11px] font-medium cursor-pointer ${
                modeTab === 'bug'
                  ? 'bg-amber-600/30 text-amber-100 border border-amber-400/50'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Report Videepo Bug / UX Feedback
            </button>
          </div>

          {modeTab === 'bug' ? (
            <div className="space-y-3">
              <div className="flex items-center gap-1.5">
                {(['bug', 'ux', 'quality', 'idea'] as const).map((cat) => (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => setBugCategory(cat)}
                    className={`px-2 py-0.5 rounded text-[10px] uppercase tracking-wider border cursor-pointer ${
                      bugCategory === cat
                        ? 'bg-amber-500/25 text-amber-100 border-amber-400/60'
                        : 'bg-[#191f34] text-slate-300 border-[#2b3454]'
                    }`}
                  >
                    {cat}
                  </button>
                ))}
              </div>
              <textarea
                rows={4}
                value={note}
                onChange={(e) => setNote(e.target.value)}
                placeholder="Describe a Videepo bug, UX friction, or quality issue on this chunk (zero GPU/API cost — saved for the Studio Owner to review)..."
                className="w-full p-2.5 rounded-lg bg-[#0b0e18] border border-[#2a3250] text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-amber-400 resize-y"
              />
              <div className="flex justify-end">
                <button
                  type="button"
                  disabled={submittingBug || !note.trim()}
                  onClick={async () => {
                    setSubmittingBug(true)
                    try {
                      await api.createBugReport(projectId, {
                        chunk_id: chunk.id,
                        chunk_index: chunk.chunk_index,
                        category: bugCategory,
                        note: note.trim(),
                      })
                      pushToast('success', `Saved ${bugCategory.toUpperCase()} report for Chunk #${String(chunk.chunk_index).padStart(4, '0')}`)
                      onClose()
                    } catch (err: any) {
                      pushToast('error', err.message || 'Failed to save report')
                    } finally {
                      setSubmittingBug(false)
                    }
                  }}
                  className="px-3 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-500 disabled:opacity-50 text-white text-xs font-medium cursor-pointer"
                >
                  {submittingBug ? 'Saving...' : 'Submit Feedback'}
                </button>
              </div>
            </div>
          ) : (
            <>
          {qaResult && (
            <div
              className={`p-2.5 rounded-lg border text-[11px] space-y-1 ${
                qaResult.status === 'pass'
                  ? 'bg-emerald-500/10 border-emerald-500/35 text-emerald-100'
                  : qaResult.status === 'warn'
                    ? 'bg-amber-500/10 border-amber-500/35 text-amber-100'
                    : 'bg-rose-500/10 border-rose-500/35 text-rose-100'
              }`}
            >
              <div className="flex items-center justify-between gap-2 font-semibold">
                <span className="flex items-center gap-1.5 uppercase tracking-wider text-[10px]">
                  {qaResult.status === 'pass' ? (
                    <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
                  ) : (
                    <ShieldAlert className="w-3.5 h-3.5 text-amber-300" />
                  )}
                  Vision QA ({qaResult.stage}) · {qaResult.status.toUpperCase()} ({qaResult.score}/10)
                </span>
                {qaResult.suggested_feedback_note && qaResult.suggested_feedback_note !== note && (
                  <button
                    type="button"
                    onClick={() => setNote(qaResult.suggested_feedback_note)}
                    className="text-[10px] underline hover:text-white cursor-pointer"
                  >
                    Use QA suggestion
                  </button>
                )}
              </div>
              <p className="text-[11px] opacity-90">{qaResult.summary}</p>
              {qaResult.issues.length > 0 && (
                <ul className="list-disc pl-4 text-[10px] opacity-85 space-y-0.5">
                  {qaResult.issues.map((iss, i) => (
                    <li key={i}>{iss}</li>
                  ))}
                </ul>
              )}
            </div>
          )}

          {/* Quick-issue chips */}
          <div className="flex flex-wrap gap-1.5">
            {QUICK_CHIPS.map((chip) => {
              const active = selectedChips.includes(chip)
              return (
                <button
                  key={chip}
                  type="button"
                  onClick={() => toggleChip(chip)}
                  className={`px-2 py-0.5 rounded-full text-[10px] border cursor-pointer transition-colors ${
                    active
                      ? 'bg-violet-500/30 text-violet-100 border-violet-400/70'
                      : 'bg-[#191f34] text-slate-300 border-[#2b3454] hover:border-violet-400/50'
                  }`}
                >
                  {chip}
                </button>
              )
            })}
          </div>

          <textarea
            rows={3}
            value={note}
            onChange={(e) => setNote(e.target.value)}
            placeholder="Describe what needs fixing (e.g. 'wrong character tag, lip sync is off, lock static background so mountains stop wobbling')..."
            className="w-full p-2.5 rounded-lg bg-[#0b0e18] border border-[#2a3250] text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-violet-400 resize-y"
          />

          <div className="flex items-center justify-end gap-2">
            <button
              type="button"
              disabled={proposing}
              onClick={handlePropose}
              className="px-3 py-1.5 rounded-lg bg-violet-600 hover:bg-violet-500 disabled:opacity-50 text-white text-xs font-medium flex items-center gap-1.5 cursor-pointer"
            >
              {proposing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
              {proposing ? 'Analyzing Chunk...' : 'Propose Fix Plan'}
            </button>
          </div>

          {/* Review-Before-Apply Action Diff Preview */}
          {prop && (
            <div className="p-3 rounded-lg bg-[#161c30] border border-violet-500/35 space-y-2.5 text-[11px]">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[10px] uppercase tracking-wider font-semibold text-violet-300">
                  Proposed Action Diff ({Math.round((prop.confidence || 0.8) * 100)}% conf · {record?.provider_model})
                </span>
                <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-200 border border-emerald-500/35 text-[10px]">
                  Render: {prop.render_plan.stage}
                </span>
              </div>
              <p className="text-slate-200 leading-relaxed">{prop.diagnosis}</p>

              {/* Structural Timeline Skill Preview (Split / Merge) */}
              {prop.structural_op?.action === 'split_chunk' && (
                <ChunkSplitPreviewPanel
                  projectId={projectId}
                  chunkId={chunk.id}
                  chunkIndex={chunk.chunk_index}
                  initialSplitFrame={prop.structural_op.split_frame > 0 ? prop.structural_op.split_frame : undefined}
                  reason={prop.structural_op.reason}
                  onSplitComplete={() => onClose()}
                />
              )}

              {(prop.structural_op?.action === 'merge_with_next' ||
                prop.structural_op?.action === 'merge_with_prev') &&
                prop.structural_op.target_chunk_ids &&
                prop.structural_op.target_chunk_ids.length === 2 && (
                  <div className="p-3 rounded-lg bg-[#0e1426] border border-cyan-500/40 space-y-2 text-[11px]">
                    <div className="flex items-center gap-1.5 text-cyan-200 font-semibold">
                      <Combine className="w-3.5 h-3.5 text-cyan-400" />
                      <span>
                        Merge Chunks{' '}
                        {(prop.structural_op.target_chunk_indices || [])
                          .map((i) => `#${String(i).padStart(4, '0')}`)
                          .join(' + ')}
                      </span>
                    </div>
                    {prop.structural_op.reason && (
                      <p className="text-slate-300 leading-snug">{prop.structural_op.reason}</p>
                    )}
                    <div className="flex justify-end">
                      <button
                        type="button"
                        disabled={mergingStruct}
                        onClick={async () => {
                          setMergingStruct(true)
                          try {
                            await api.mergeAdjacentChunks(projectId, {
                              chunk_ids: prop.structural_op!.target_chunk_ids!,
                              archive_rendered_takes: true,
                            })
                            await selectProject(projectId)
                            pushToast('success', 'Merged adjacent chunks cleanly')
                            onClose()
                          } catch (err: any) {
                            pushToast('error', err.message || 'Chunk merge failed')
                          } finally {
                            setMergingStruct(false)
                          }
                        }}
                        className="px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-40 text-white text-[11px] font-semibold flex items-center gap-1.5 cursor-pointer"
                      >
                        {mergingStruct ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Combine className="w-3.5 h-3.5" />}
                        {mergingStruct ? 'Merging...' : 'Merge Adjacent Chunks'}
                      </button>
                    </div>
                  </div>
                )}

              {/* Tag Ops */}
              {(prop.tag_ops.add_form_ids.length > 0 || prop.tag_ops.remove_form_ids.length > 0) && (
                <label className="flex items-start gap-2 p-2 rounded bg-[#0e1322] border border-[#242d49] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={applyTags}
                    onChange={(e) => setApplyTags(e.target.checked)}
                    className="mt-0.5 accent-violet-400"
                  />
                  <div className="space-y-1 flex-1">
                    <div className="font-semibold text-slate-200">Character Tags</div>
                    <div className="flex flex-wrap gap-1">
                      {prop.tag_ops.add_form_ids.map((id) => (
                        <span key={id} className="px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-200 text-[10px]">
                          + {formNameMap.get(id) || id}
                        </span>
                      ))}
                      {prop.tag_ops.remove_form_ids.map((id) => (
                        <span key={id} className="px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-200 text-[10px]">
                          - {formNameMap.get(id) || id}
                        </span>
                      ))}
                    </div>
                  </div>
                </label>
              )}

              {/* Prompt Ops */}
              {(prop.prompt_ops.style_prompt_append ||
                prop.prompt_ops.style_neg_append ||
                prop.prompt_ops.video_prompt_append ||
                prop.prompt_ops.video_neg_append) && (
                <label className="flex items-start gap-2 p-2 rounded bg-[#0e1322] border border-[#242d49] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={applyPrompts}
                    onChange={(e) => setApplyPrompts(e.target.checked)}
                    className="mt-0.5 accent-violet-400"
                  />
                  <div className="space-y-1 flex-1 text-[10px]">
                    <div className="font-semibold text-[11px] text-slate-200">Prompt Adjustments</div>
                    {prop.prompt_ops.style_prompt_append && (
                      <div className="text-violet-200">+ KF: {prop.prompt_ops.style_prompt_append}</div>
                    )}
                    {prop.prompt_ops.style_neg_append && (
                      <div className="text-rose-200">- KF Neg: {prop.prompt_ops.style_neg_append}</div>
                    )}
                    {prop.prompt_ops.video_prompt_append && (
                      <div className="text-emerald-200">+ Clip: {prop.prompt_ops.video_prompt_append}</div>
                    )}
                    {prop.prompt_ops.video_neg_append && (
                      <div className="text-rose-200">- Clip Neg: {prop.prompt_ops.video_neg_append}</div>
                    )}
                  </div>
                </label>
              )}

              {/* Knob Ops */}
              {(prop.knob_ops.static_bg_lock ||
                prop.knob_ops.reverse_pass ||
                (prop.knob_ops as any).end_anchor_source === 'next_chunk_first_frame' ||
                (prop.knob_ops as any).start_anchor_source === 'prev_chunk_last_frame' ||
                prop.knob_ops.stage1_hq ||
                prop.knob_ops.continuity_mode ||
                prop.knob_ops.video_model_override ||
                prop.knob_ops.canny_low >= 0 ||
                prop.knob_ops.deflicker_strength >= 0) && (
                <label className="flex items-start gap-2 p-2 rounded bg-[#0e1322] border border-[#242d49] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={applyKnobs}
                    onChange={(e) => setApplyKnobs(e.target.checked)}
                    className="mt-0.5 accent-violet-400"
                  />
                  <div className="space-y-1 flex-1">
                    <div className="font-semibold text-slate-200">Knobs &amp; Levers</div>
                    <div className="flex flex-wrap gap-1 text-[10px]">
                      {prop.knob_ops.static_bg_lock && (
                        <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-200">static_bg_lock: ON</span>
                      )}
                      {prop.knob_ops.stage1_hq && (
                        <span className="px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-200">Stage-1 HQ 640×512</span>
                      )}
                      {prop.knob_ops.reverse_pass && (
                        <span className="px-1.5 py-0.5 rounded bg-indigo-500/20 text-indigo-200">reverse_pass: ON</span>
                      )}
                      {(prop.knob_ops as any).end_anchor_source === 'next_chunk_first_frame' && (
                        <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-200">
                          End Anchor ← Next Chunk Frame 0
                        </span>
                      )}
                      {(prop.knob_ops as any).start_anchor_source === 'prev_chunk_last_frame' && (
                        <span className="px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-200">
                          Start Anchor ← Prev Chunk Last Frame
                        </span>
                      )}
                      {prop.knob_ops.continuity_mode && (
                        <span className="px-1.5 py-0.5 rounded bg-slate-600/40 text-slate-200">
                          continuity: {prop.knob_ops.continuity_mode}
                        </span>
                      )}
                      {prop.knob_ops.video_model_override && (
                        <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-200">
                          model: {prop.knob_ops.video_model_override}
                        </span>
                      )}
                      {prop.knob_ops.canny_low >= 0 && (
                        <span className="px-1.5 py-0.5 rounded bg-slate-600/40 text-slate-200">
                          canny: {prop.knob_ops.canny_low}/{prop.knob_ops.canny_high >= 0 ? prop.knob_ops.canny_high : 'auto'}
                        </span>
                      )}
                      {prop.knob_ops.deflicker_strength >= 0 && (
                        <span className="px-1.5 py-0.5 rounded bg-slate-600/40 text-slate-200">
                          deflicker: {prop.knob_ops.deflicker_strength}
                        </span>
                      )}
                    </div>
                  </div>
                </label>
              )}

              {prop.taste_memory_rule?.positive && (
                <label className="flex items-center gap-2 text-[10px] text-amber-200 cursor-pointer pt-0.5">
                  <input
                    type="checkbox"
                    checked={saveTasteRule}
                    onChange={(e) => setSaveTasteRule(e.target.checked)}
                    className="accent-amber-400"
                  />
                  Save as Taste Memory rule ({prop.taste_memory_rule.positive.slice(0, 70)})
                </label>
              )}

              <div className="flex items-center justify-end gap-2 pt-1 border-t border-[#263050]">
                <button
                  type="button"
                  disabled={applying}
                  onClick={() => handleApply(false)}
                  className="px-2.5 py-1.5 rounded bg-[#222a45] hover:bg-[#2c3658] text-slate-100 text-[11px] font-medium flex items-center gap-1 cursor-pointer disabled:opacity-50"
                >
                  <Check className="w-3.5 h-3.5" />
                  Apply Only
                </button>
                <button
                  type="button"
                  disabled={applying || prop.render_plan.stage === 'none'}
                  onClick={() => handleApply(true)}
                  className="px-3 py-1.5 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-medium flex items-center gap-1 cursor-pointer disabled:opacity-50"
                >
                  {applying ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
                  Apply &amp; Re-Roll ({prop.render_plan.stage})
                </button>
              </div>
            </div>
          )}
            </>
          )}
        </div>
      </div>
    </div>
  )
}
