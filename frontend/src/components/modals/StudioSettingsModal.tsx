import { useEffect, useRef, useState } from 'react'
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  KeyRound,
  Loader2,
  Lock,
  RefreshCw,
  Save,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Stethoscope,
  Trash2,
  Users,
  X,
  XCircle,
} from 'lucide-react'
import { api } from '../../api/client'
import { useVideepoStore } from '../../store/useVideepoStore'
import type { StudioSettingsResponse, SystemDoctorReport } from '../../types/videepo'

export function StudioSettingsModal() {
  const open = useVideepoStore((s) => s.showSettingsModal)
  const initialTab = useVideepoStore((s) => s.settingsInitialTab)
  const setOpen = useVideepoStore((s) => s.setShowSettingsModal)
  const activeProjectId = useVideepoStore((s) => s.activeProjectId)
  const projects = useVideepoStore((s) => s.projects)
  const health = useVideepoStore((s) => s.health)
  const refreshHealth = useVideepoStore((s) => s.refreshHealth)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const [tab, setTab] = useState<'providers' | 'routing' | 'local' | 'doctor' | 'account'>('providers')
  const [loading, setLoading] = useState(false)
  const [saving, setSaving] = useState(false)
  const [data, setData] = useState<StudioSettingsResponse | null>(null)
  const [doctorReport, setDoctorReport] = useState<SystemDoctorReport | null>(null)
  const [loadingDoctor, setLoadingDoctor] = useState(false)
  const [doctorTierPreview, setDoctorTierPreview] = useState<'auto' | 'tier_s' | 'tier_a' | 'tier_b' | 'tier_c'>('auto')
  const [copiedId, setCopiedId] = useState<string | null>(null)
  const [copyStatusText, setCopyStatusText] = useState('')
  const copyTimerRef = useRef<number | null>(null)
  const lastCopyAnnounceRef = useRef('')

  // Account, LAN Users, Sharing & Bug Reports state
  const [authUser, setAuthUser] = useState<any | null>(null)
  const [curPw, setCurPw] = useState('')
  const [newOwnPw, setNewOwnPw] = useState('')
  const [confirmOwnPw, setConfirmOwnPw] = useState('')
  const [changingPw, setChangingPw] = useState(false)
  const [lanUsers, setLanUsers] = useState<any[]>([])
  const [projectShares, setProjectShares] = useState<any[]>([])
  const [bugReports, setBugReports] = useState<any[]>([])
  const [newUsername, setNewUsername] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [newDisplayName, setNewDisplayName] = useState('')
  const [resetPwDraft, setResetPwDraft] = useState<Record<string, string>>({})
  const [loadingAccount, setLoadingAccount] = useState(false)

  // Editable draft state
  const [strictLocalOnly, setStrictLocalOnly] = useState(false)
  const [googleMode, setGoogleMode] = useState<'disabled' | 'auto' | 'api_key'>('auto')
  const [googleImageModel, setGoogleImageModel] = useState('auto')
  const [googleDirectorModel, setGoogleDirectorModel] = useState('gemini-3.8-flash')
  const [geminiKeyInput, setGeminiKeyInput] = useState('')
  const [discoveredGeminiImageModels, setDiscoveredGeminiImageModels] = useState<string[]>([])
  const [discoveredGeminiDirectorModels, setDiscoveredGeminiDirectorModels] = useState<string[]>([])

  const [openaiMode, setOpenaiMode] = useState<'disabled' | 'codex_cli' | 'api_key'>('codex_cli')
  const [openaiCliModel, setOpenaiCliModel] = useState('gpt-6.3-astra')
  const [openaiApiModel, setOpenaiApiModel] = useState('gpt-5')
  const [openaiImageModel, setOpenaiImageModel] = useState('gpt-image-1')
  const [openaiBaseUrl, setOpenaiBaseUrl] = useState('https://api.openai.com/v1')
  const [openaiKeyInput, setOpenaiKeyInput] = useState('')

  const [routeImageEdit, setRouteImageEdit] = useState<
    'auto' | 'google' | 'fal' | 'replicate' | 'wavespeed' | 'openai_api' | 'disabled'
  >('auto')
  const [routeVisionDirector, setRouteVisionDirector] = useState<
    'auto_prefer_sub' | 'openai_codex' | 'google' | 'openai_api' | 'disabled'
  >('auto_prefer_sub')
  const [routeCodeVfx, setRouteCodeVfx] = useState<'auto_prefer_sub' | 'openai_codex' | 'google' | 'disabled'>('auto_prefer_sub')
  const [imageSlot, setImageSlot] = useState<
    'local_comfy' | 'google' | 'fal' | 'replicate' | 'wavespeed' | 'openai_api' | 'remote_comfy'
  >('local_comfy')
  const [videoSlot, setVideoSlot] = useState<
    'local_comfy' | 'local_cpu_flow' | 'fal' | 'wavespeed' | 'replicate' | 'remote_comfy'
  >('local_comfy')

  const [tierOverride, setTierOverride] = useState<'auto' | 'tier_s' | 'tier_a' | 'tier_b' | 'tier_c'>('auto')
  const [waveBatching, setWaveBatching] = useState<'auto' | 'on' | 'off'>('auto')
  const [remoteComfyUrl, setRemoteComfyUrl] = useState('')

  const [falKeyInput, setFalKeyInput] = useState('')
  const [falImageModel, setFalImageModel] = useState('fal-ai/flux-pro/kontext')
  const [falVideoModel, setFalVideoModel] = useState('fal-ai/wan-vace-14b')
  const [replicateKeyInput, setReplicateKeyInput] = useState('')
  const [replicateImageModel, setReplicateImageModel] = useState('black-forest-labs/flux-kontext-pro')
  const [replicateVideoModel, setReplicateVideoModel] = useState('wan-video/wan-2.2-i2v-fast')
  const [wavespeedKeyInput, setWavespeedKeyInput] = useState('')
  const [wavespeedImageModel, setWavespeedImageModel] = useState('wavespeed-ai/flux-kontext-dev')
  const [wavespeedVideoModel, setWavespeedVideoModel] = useState('wavespeed-ai/wan-2.2/i2v-720p')
  const [cloudTestMsg, setCloudTestMsg] = useState<Record<string, { ok: boolean; text: string }>>({})
  const [testingCloudProv, setTestingCloudProv] = useState<string | null>(null)

  const [allowApiInAutomation, setAllowApiInAutomation] = useState(false)
  const [monthlySoftCapUsd, setMonthlySoftCapUsd] = useState(40)
  const [enforceHardStopAtCap, setEnforceHardStopAtCap] = useState(true)

  const [testingGoogle, setTestingGoogle] = useState(false)
  const [googleTestMsg, setGoogleTestMsg] = useState<{ ok: boolean; text: string } | null>(null)
  const [testingOpenai, setTestingOpenai] = useState(false)
  const [openaiTestMsg, setOpenaiTestMsg] = useState<{ ok: boolean; text: string } | null>(null)
  const [localLorasData, setLocalLorasData] = useState<Awaited<ReturnType<typeof api.getLocalLoras>> | null>(null)
  const [loadingLoras, setLoadingLoras] = useState(false)

  const refreshLocalLoras = async () => {
    setLoadingLoras(true)
    try {
      const res = await api.getLocalLoras()
      setLocalLorasData(res)
    } catch {
      // ignore offline comfy
    } finally {
      setLoadingLoras(false)
    }
  }

  const refreshDoctor = async (overrideTier?: string) => {
    setLoadingDoctor(true)
    try {
      const res = await api.getSystemDoctor(overrideTier ?? doctorTierPreview)
      setDoctorReport(res)
    } catch (err: any) {
      pushToast('error', `GPU Doctor check failed: ${err.message || 'Unknown error'}`)
    } finally {
      setLoadingDoctor(false)
    }
  }

  const copyCommand = async (id: string, text: string) => {
    if (!text.trim()) return
    let ok = false
    try {
      await navigator.clipboard.writeText(text)
      ok = true
    } catch {
      try {
        const prev = document.activeElement as HTMLElement | null
        const ta = document.createElement('textarea')
        ta.value = text
        ta.setAttribute('readonly', '')
        ta.style.cssText = 'position:fixed;inset-block-start:0;opacity:0'
        document.body.append(ta)
        ta.select()
        ok = document.execCommand('copy')
        ta.remove()
        prev?.focus({ preventScroll: true })
      } catch {
        ok = false
      }
    }
    if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current)
    let msg = ok ? 'Copied' : 'Copy failed'
    if (msg === lastCopyAnnounceRef.current) msg += '\u00A0'
    lastCopyAnnounceRef.current = msg
    setCopiedId(ok ? id : `err:${id}`)
    setCopyStatusText(msg)
    copyTimerRef.current = window.setTimeout(() => {
      setCopiedId(null)
      setCopyStatusText('')
    }, 2000)
  }

  useEffect(() => {
    if (open && tab === 'local') {
      refreshLocalLoras()
    }
    if (open && tab === 'doctor') {
      refreshDoctor(doctorTierPreview)
    }
  }, [open, tab, doctorTierPreview])

  const hydrateDraft = (res: StudioSettingsResponse) => {
    setData(res)
    const f = res.frontier
    setStrictLocalOnly(Boolean(f.strict_local_only))
    setGoogleMode(f.google.mode || 'auto')
    setGoogleImageModel(f.google.image_model || 'auto')
    setGoogleDirectorModel(f.google.director_model || 'gemini-3.8-flash')
    setGeminiKeyInput('')

    setOpenaiMode(f.openai.mode || 'codex_cli')
    setOpenaiCliModel(f.openai.cli_model || 'gpt-6.3-astra')
    setOpenaiApiModel(f.openai.api_model || 'gpt-5')
    setOpenaiImageModel(f.openai.image_model || 'gpt-image-1')
    setOpenaiBaseUrl(f.openai.base_url || 'https://api.openai.com/v1')
    setOpenaiKeyInput('')

    setRouteImageEdit(f.routing.image_edit || 'auto')
    setRouteVisionDirector(f.routing.vision_director || 'auto_prefer_sub')
    setRouteCodeVfx(f.routing.code_vfx || 'auto_prefer_sub')
    setImageSlot(f.routing.image_slot || 'local_comfy')
    setVideoSlot(f.routing.video_slot || 'local_comfy')

    setTierOverride(f.hardware?.tier_override || 'auto')
    setWaveBatching(f.hardware?.wave_batching || 'auto')
    setRemoteComfyUrl(f.hardware?.remote_comfy_url || '')

    setFalKeyInput('')
    setFalImageModel(f.cloud_open?.fal?.image_model || 'fal-ai/flux-pro/kontext')
    setFalVideoModel(f.cloud_open?.fal?.video_model || 'fal-ai/wan-vace-14b')
    setReplicateKeyInput('')
    setReplicateImageModel(f.cloud_open?.replicate?.image_model || 'black-forest-labs/flux-kontext-pro')
    setReplicateVideoModel(f.cloud_open?.replicate?.video_model || 'wan-video/wan-2.2-i2v-fast')
    setWavespeedKeyInput('')
    setWavespeedImageModel(f.cloud_open?.wavespeed?.image_model || 'wavespeed-ai/flux-kontext-dev')
    setWavespeedVideoModel(f.cloud_open?.wavespeed?.video_model || 'wavespeed-ai/wan-2.2/i2v-720p')

    setAllowApiInAutomation(Boolean(f.guardrails.allow_api_in_automation))
    setMonthlySoftCapUsd(Number(f.guardrails.monthly_soft_cap_usd ?? 40))
    setEnforceHardStopAtCap(Boolean(f.guardrails.enforce_hard_stop_at_cap ?? true))
  }

  const refreshAccountPanel = async () => {
    setLoadingAccount(true)
    try {
      const me = await api.getAuthMe()
      const u = me.authenticated ? me.user : null
      setAuthUser(u)
      if (u?.role === 'admin') {
        const uRes = await api.listUsers().catch(() => ({ users: [] }))
        setLanUsers(uRes.users || [])
      }
      const fRes = await api.listAppFeedback().catch(() => ({ items: [] }))
      setBugReports(fRes.items || [])
      if (activeProjectId) {
        const sRes = await api.listProjectShares(activeProjectId).catch(() => ({ shares: [] }))
        setProjectShares(sRes.shares || [])
      }
    } finally {
      setLoadingAccount(false)
    }
  }

  const currentUser = useVideepoStore((s) => s.currentUser)
  const isAdmin = !currentUser || currentUser.role === 'admin'

  useEffect(() => {
    if (!open) return
    setTab(isAdmin ? initialTab || 'providers' : 'account')
    setGoogleTestMsg(null)
    setOpenaiTestMsg(null)
    setLoading(true)
    refreshAccountPanel()
    if (isAdmin) {
      api
        .getStudioSettings()
        .then((res) => hydrateDraft(res))
        .catch((err: any) => pushToast('error', `Failed to load Studio Settings: ${err.message}`))
        .finally(() => setLoading(false))
    } else {
      setLoading(false)
    }
  }, [open, initialTab, isAdmin])

  if (!open) return null

  const handleSave = async () => {
    setSaving(true)
    try {
      const secrets: Record<string, string> = {}
      if (geminiKeyInput.trim()) {
        secrets.gemini_api_key = geminiKeyInput.trim()
      }
      if (openaiKeyInput.trim()) {
        secrets.openai_api_key = openaiKeyInput.trim()
      }
      if (falKeyInput.trim()) secrets.fal_api_key = falKeyInput.trim()
      if (replicateKeyInput.trim()) secrets.replicate_api_key = replicateKeyInput.trim()
      if (wavespeedKeyInput.trim()) secrets.wavespeed_api_key = wavespeedKeyInput.trim()
      const nextGoogleMode = geminiKeyInput.trim() && googleMode === 'disabled' ? 'api_key' : googleMode

      const updated = await api.updateStudioSettings({
        strict_local_only: strictLocalOnly,
        google: {
          mode: nextGoogleMode,
          image_model: googleImageModel.trim() || 'auto',
          director_model: googleDirectorModel.trim() || 'gemini-3.8-flash',
        },
        openai: {
          mode: openaiMode,
          cli_model: openaiCliModel.trim() || 'gpt-6.3-astra',
          api_model: openaiApiModel.trim() || 'gpt-5',
          image_model: openaiImageModel.trim() || 'gpt-image-1',
          base_url: openaiBaseUrl.trim() || 'https://api.openai.com/v1',
        },
        cloud_open: {
          fal: { enabled: true, image_model: falImageModel.trim(), video_model: falVideoModel.trim() },
          replicate: { enabled: true, image_model: replicateImageModel.trim(), video_model: replicateVideoModel.trim() },
          wavespeed: { enabled: true, image_model: wavespeedImageModel.trim(), video_model: wavespeedVideoModel.trim() },
        },
        hardware: {
          tier_override: tierOverride,
          wave_batching: waveBatching,
          remote_comfy_url: remoteComfyUrl.trim(),
        },
        routing: {
          image_edit: routeImageEdit,
          vision_director: routeVisionDirector,
          code_vfx: routeCodeVfx,
          image_slot: imageSlot,
          video_slot: videoSlot,
        },
        guardrails: {
          allow_api_in_automation: allowApiInAutomation,
          monthly_soft_cap_usd: Number(monthlySoftCapUsd),
          enforce_hard_stop_at_cap: enforceHardStopAtCap,
        },
        ...(Object.keys(secrets).length > 0 ? { secrets } : {}),
      })
      hydrateDraft(updated)
      await refreshHealth()
      pushToast('success', 'Saved Studio Settings & refreshed Frontier capabilities!')
    } catch (err: any) {
      pushToast('error', err.message || 'Failed to save Studio Settings')
    } finally {
      setSaving(false)
    }
  }

  const handleClearSecret = async (
    secretName: 'gemini_api_key' | 'openai_api_key' | 'fal_api_key' | 'replicate_api_key' | 'wavespeed_api_key',
  ) => {
    setSaving(true)
    try {
      const updated = await api.updateStudioSettings({
        secrets: { [secretName]: '' },
      })
      hydrateDraft(updated)
      await refreshHealth()
      pushToast('info', `Cleared saved ${secretName} from local DPAPI vault.`)
    } catch (err: any) {
      pushToast('error', err.message)
    } finally {
      setSaving(false)
    }
  }

  const handleTestCloud = async (prov: 'fal' | 'replicate' | 'wavespeed', tempKey: string) => {
    setTestingCloudProv(prov)
    try {
      const res = await api.testFrontierConnection({
        provider: prov,
        temp_api_key: tempKey.trim() || undefined,
      })
      setCloudTestMsg((prev) => ({ ...prev, [prov]: { ok: true, text: res.message } }))
    } catch (err: any) {
      setCloudTestMsg((prev) => ({
        ...prev,
        [prov]: { ok: false, text: err.message || `${prov} connection failed` },
      }))
    } finally {
      setTestingCloudProv(null)
    }
  }

  const handleTestGoogle = async () => {
    setTestingGoogle(true)
    setGoogleTestMsg(null)
    try {
      const res = await api.testFrontierConnection({
        provider: 'google',
        temp_api_key: geminiKeyInput.trim() || undefined,
      })
      setGoogleTestMsg({ ok: true, text: res.message })
      if (res.models) {
        setDiscoveredGeminiImageModels(res.models.image_models || [])
        setDiscoveredGeminiDirectorModels(res.models.director_models || [])
      }
    } catch (err: any) {
      setGoogleTestMsg({ ok: false, text: err.message || 'Gemini connection failed' })
    } finally {
      setTestingGoogle(false)
    }
  }

  const handleTestOpenai = async () => {
    setTestingOpenai(true)
    setOpenaiTestMsg(null)
    try {
      const res = await api.testFrontierConnection({
        provider: 'openai',
        temp_api_key: openaiMode === 'api_key' && openaiKeyInput.trim() ? openaiKeyInput.trim() : undefined,
      })
      setOpenaiTestMsg({ ok: true, text: res.message })
    } catch (err: any) {
      setOpenaiTestMsg({ ok: false, text: err.message || 'OpenAI connection failed' })
    } finally {
      setTestingOpenai(false)
    }
  }

  const fh = data?.frontier_health || health?.frontier || null
  const gemSecret = data?.frontier.secrets.gemini_api_key
  const oaiSecret = data?.frontier.secrets.openai_api_key
  const usage = fh?.usage

  return (
    <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-4xl max-h-[90vh] rounded-2xl bg-[#101422] border border-[#2c3657] shadow-2xl flex flex-col overflow-hidden">
        {/* Header */}
        <div className="px-5 py-3.5 border-b border-[#232b45] bg-[#0c101b] flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-violet-600 via-fuchsia-600 to-cyan-500 flex items-center justify-center text-white shadow-md">
              <Settings className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                <span>Videepo Studio Settings — Local-First Harness & Frontier Providers</span>
                {fh && (
                  <span
                    className={`px-2 py-0.5 rounded text-[10px] font-medium border ${
                      fh.strict_local_only
                        ? 'bg-slate-800 border-slate-600 text-slate-300'
                        : fh.enabled
                          ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-200'
                          : 'bg-[#1a2138] border-[#2e395c] text-slate-300'
                    }`}
                  >
                    {fh.summary_badge}
                  </span>
                )}
              </h2>
              <p className="text-[11px] text-slate-400">
                Local RTX GPU handles 95% of media editing. Connect optional Subscription CLI or API keys to unlock Frontier Co-Pilot tools.
              </p>
            </div>
          </div>
          <button
            onClick={() => setOpen(false)}
            className="p-1.5 rounded-lg bg-[#191f33] hover:bg-[#232b45] text-slate-300 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Navigation Tabs */}
        <div className="px-5 pt-2.5 border-b border-[#20273f] bg-[#0d111d] flex items-center justify-between gap-3">
          <div className="flex items-center gap-1.5">
            {(isAdmin
              ? ([
                  { id: 'providers', label: '1. Frontier Providers' },
                  { id: 'routing', label: '2. Capability Routing' },
                  { id: 'local', label: '3. Local GPU Engines' },
                  { id: 'doctor', label: '4. GPU Doctor' },
                  { id: 'account', label: '5. Account & LAN Users' },
                ] as const)
              : ([{ id: 'account', label: 'Account & Profile' }] as const)
            ).map((t) => (
              <button
                key={t.id}
                onClick={() => setTab(t.id)}
                className={`px-3 py-2 text-xs font-medium border-b-2 transition-colors cursor-pointer ${
                  tab === t.id
                    ? 'border-violet-400 text-white'
                    : 'border-transparent text-slate-400 hover:text-slate-200'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          {isAdmin && (
          <label className="flex items-center gap-2 text-[11px] text-slate-300 pb-2 cursor-pointer">
            <input
              type="checkbox"
              checked={strictLocalOnly}
              disabled={Boolean(data?.local_engines.env_offline_locked)}
              onChange={(e) => setStrictLocalOnly(e.target.checked)}
              className="accent-amber-500"
            />
            <Lock className="w-3 h-3 text-amber-400" />
            <span>Strict Local-Only Mode</span>
          </label>
          )}
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {loading ? (
            <div className="py-16 flex items-center justify-center gap-2 text-xs text-slate-400">
              <Loader2 className="w-4 h-4 animate-spin text-violet-400" />
              Loading Studio Settings...
            </div>
          ) : tab === 'providers' ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {/* GOOGLE GEMINI / NANO BANANA CARD */}
              <div className="p-4 rounded-xl bg-[#14192a] border border-cyan-500/35 flex flex-col justify-between space-y-3.5">
                <div className="space-y-3">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="text-xs font-semibold text-cyan-200 flex items-center gap-1.5">
                        <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
                        Google Gemini & Nano Banana
                      </div>
                      <p className="text-[10px] text-slate-400 mt-0.5">
                        Powers Step 1 Hero Concepts, Swimlane 3 Keyframe Rescue, and optional Native-Video Director via your Google AI Ultra monthly credits.
                      </p>
                    </div>
                    <span
                      className={`px-2 py-0.5 rounded text-[10px] font-medium shrink-0 ${
                        fh?.providers.google.available
                          ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/40'
                          : 'bg-slate-800 text-slate-400 border border-slate-700'
                      }`}
                    >
                      {fh?.providers.google.available ? 'Ready' : 'Not Connected'}
                    </span>
                  </div>

                  <div>
                    <label className="block text-[10px] text-slate-400 mb-1">Connection Mode</label>
                    <select
                      value={googleMode}
                      onChange={(e) => setGoogleMode(e.target.value as any)}
                      className="w-full px-2.5 py-1.5 rounded bg-[#0b0e17] border border-[#2a3454] text-xs text-white"
                    >
                      <option value="auto">Auto (Enable automatically when API key is present)</option>
                      <option value="api_key">Enabled — Gemini API Key (AI Studio / AI Ultra Credits)</option>
                      <option value="disabled">Disabled</option>
                    </select>
                  </div>

                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[10px]">
                      <label className="text-slate-300 flex items-center gap-1">
                        <KeyRound className="w-3 h-3 text-cyan-400" />
                        Gemini API Key (Windows DPAPI Encrypted)
                      </label>
                      {gemSecret?.configured && (
                        <span className="text-emerald-300 font-mono">
                          Saved ({gemSecret.masked_hint} · {gemSecret.source})
                        </span>
                      )}
                    </div>
                    <div className="flex gap-1.5">
                      <input
                        type="password"
                        value={geminiKeyInput}
                        onChange={(e) => setGeminiKeyInput(e.target.value)}
                        placeholder={
                          gemSecret?.configured
                            ? `Stored ${gemSecret.masked_hint} — paste new key to replace`
                            : 'Paste AIza... key from Google AI Studio'
                        }
                        className="flex-1 px-2.5 py-1.5 rounded bg-[#0b0e17] border border-[#2a3454] text-xs text-white font-mono"
                      />
                      {gemSecret?.configured && gemSecret.source === 'vault' && (
                        <button
                          type="button"
                          onClick={() => handleClearSecret('gemini_api_key')}
                          title="Remove saved Gemini API key from local vault"
                          className="px-2 rounded bg-rose-950/50 hover:bg-rose-900/60 border border-rose-500/40 text-rose-200 cursor-pointer"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label className="block text-[10px] text-slate-400 mb-1">Nano Banana Image Model</label>
                      <select
                        value={googleImageModel}
                        onChange={(e) => setGoogleImageModel(e.target.value)}
                        className="w-full px-2 py-1.5 rounded bg-[#0b0e17] border border-[#2a3454] text-[11px] font-mono text-white"
                      >
                        <option value="auto">auto (Nano Banana 3 Best)</option>
                        {Array.from(
                          new Set([
                            'gemini-nano-banana-3',
                            'gemini-3-pro-image-preview',
                            'gemini-3-pro-image',
                            'gemini-3.1-flash-image',
                            'gemini-nano-banana-2.1',
                            'gemini-2.5-flash-image',
                            ...discoveredGeminiImageModels,
                            ...(googleImageModel && googleImageModel !== 'auto' ? [googleImageModel] : []),
                          ]),
                        ).map((m) => (
                          <option key={m} value={m}>
                            {m}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-400 mb-1">Multimodal Director Model</label>
                      <select
                        value={googleDirectorModel}
                        onChange={(e) => setGoogleDirectorModel(e.target.value)}
                        className="w-full px-2 py-1.5 rounded bg-[#0b0e17] border border-[#2a3454] text-[11px] font-mono text-white"
                      >
                        <option value="auto">auto (Best Gemini Pro)</option>
                        {Array.from(
                          new Set([
                            'gemini-3.1-pro-preview',
                            'gemini-3-pro-preview',
                            'gemini-3.8-flash',
                            'gemini-2.5-flash',
                            ...discoveredGeminiDirectorModels,
                            ...(googleDirectorModel && googleDirectorModel !== 'auto' ? [googleDirectorModel] : []),
                          ]),
                        ).map((m) => (
                          <option key={m} value={m}>
                            {m}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                </div>

                <div className="space-y-2 pt-2 border-t border-[#222c47]">
                  <button
                    type="button"
                    disabled={testingGoogle}
                    onClick={handleTestGoogle}
                    className="w-full py-1.5 rounded-lg bg-cyan-600/20 hover:bg-cyan-600/35 border border-cyan-500/45 text-cyan-100 text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                  >
                    {testingGoogle ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
                    Test Gemini / Nano Banana Connection
                  </button>
                  {googleTestMsg && (
                    <div
                      className={`p-2 rounded text-[11px] border ${
                        googleTestMsg.ok
                          ? 'bg-emerald-950/50 border-emerald-500/40 text-emerald-200'
                          : 'bg-rose-950/50 border-rose-500/40 text-rose-200'
                      }`}
                    >
                      {googleTestMsg.text}
                    </div>
                  )}
                </div>
              </div>

              {/* OPENAI / ASTRA CARD */}
              <div className="p-4 rounded-xl bg-[#14192a] border border-fuchsia-500/35 flex flex-col justify-between space-y-3.5">
                <div className="space-y-3">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="text-xs font-semibold text-fuchsia-200 flex items-center gap-1.5">
                        <Sparkles className="w-3.5 h-3.5 text-fuchsia-400" />
                        OpenAI / GPT-6.3 Astra
                      </div>
                      <p className="text-[10px] text-slate-400 mt-0.5">
                        Supports zero-API-spend Subscription CLI (`codex login`) for Escalation, Dojo Judging, Sheet Critique & Code-VFX, or direct OpenAI API key.
                      </p>
                    </div>
                    <span
                      className={`px-2 py-0.5 rounded text-[10px] font-medium shrink-0 ${
                        fh?.providers.openai.available
                          ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/40'
                          : 'bg-slate-800 text-slate-400 border border-slate-700'
                      }`}
                    >
                      {fh?.providers.openai.available ? 'Ready' : 'Offline'}
                    </span>
                  </div>

                  <div>
                    <label className="block text-[10px] text-slate-400 mb-1">Connection Mode</label>
                    <select
                      value={openaiMode}
                      onChange={(e) => setOpenaiMode(e.target.value as any)}
                      className="w-full px-2.5 py-1.5 rounded bg-[#0b0e17] border border-[#2a3454] text-xs text-white"
                    >
                      <option value="codex_cli">Subscription CLI (`codex exec` · $0 API spend)</option>
                      <option value="api_key">OpenAI API Key (`OPENAI_API_KEY`)</option>
                      <option value="disabled">Disabled</option>
                    </select>
                  </div>

                  {openaiMode === 'codex_cli' ? (
                    <div className="space-y-2">
                      <div className="p-2.5 rounded-lg bg-[#0c101c] border border-[#26304e] text-[11px] space-y-1">
                        <div className="flex items-center justify-between">
                          <span className="text-slate-400">Codex CLI Binary:</span>
                          <span className="font-mono text-slate-200">
                            {fh?.providers.openai.codex_cli_installed
                              ? fh.providers.openai.codex_cli_version || 'Installed'
                              : 'Not found on PATH'}
                          </span>
                        </div>
                        <div className="flex items-center justify-between">
                          <span className="text-slate-400">Subscription Login:</span>
                          <span
                            className={
                              fh?.providers.openai.codex_auth_present ? 'text-emerald-300 font-medium' : 'text-amber-300'
                            }
                          >
                            {fh?.providers.openai.codex_auth_present ? 'Authenticated (~/.codex/auth.json)' : 'Run `codex login`'}
                          </span>
                        </div>
                      </div>
                      <div>
                        <label className="block text-[10px] text-slate-400 mb-1">Subscription CLI Model</label>
                        <input
                          value={openaiCliModel}
                          onChange={(e) => setOpenaiCliModel(e.target.value)}
                          className="w-full px-2.5 py-1.5 rounded bg-[#0b0e17] border border-[#2a3454] text-xs font-mono text-white"
                        />
                      </div>
                    </div>
                  ) : openaiMode === 'api_key' ? (
                    <div className="space-y-2.5">
                      <div className="space-y-1">
                        <div className="flex items-center justify-between text-[10px]">
                          <label className="text-slate-300 flex items-center gap-1">
                            <KeyRound className="w-3 h-3 text-fuchsia-400" />
                            OpenAI API Key (DPAPI Encrypted)
                          </label>
                          {oaiSecret?.configured && (
                            <span className="text-emerald-300 font-mono">
                              Saved ({oaiSecret.masked_hint} · {oaiSecret.source})
                            </span>
                          )}
                        </div>
                        <div className="flex gap-1.5">
                          <input
                            type="password"
                            value={openaiKeyInput}
                            onChange={(e) => setOpenaiKeyInput(e.target.value)}
                            placeholder={
                              oaiSecret?.configured
                                ? `Stored ${oaiSecret.masked_hint} — paste new key to replace`
                                : 'Paste sk-... OpenAI API key'
                            }
                            className="flex-1 px-2.5 py-1.5 rounded bg-[#0b0e17] border border-[#2a3454] text-xs text-white font-mono"
                          />
                          {oaiSecret?.configured && oaiSecret.source === 'vault' && (
                            <button
                              type="button"
                              onClick={() => handleClearSecret('openai_api_key')}
                              className="px-2 rounded bg-rose-950/50 hover:bg-rose-900/60 border border-rose-500/40 text-rose-200 cursor-pointer"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          )}
                        </div>
                      </div>
                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <label className="block text-[10px] text-slate-400 mb-1">Director Model</label>
                          <input
                            value={openaiApiModel}
                            onChange={(e) => setOpenaiApiModel(e.target.value)}
                            className="w-full px-2 py-1.5 rounded bg-[#0b0e17] border border-[#2a3454] text-[11px] font-mono text-white"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] text-slate-400 mb-1">Image Model</label>
                          <input
                            value={openaiImageModel}
                            onChange={(e) => setOpenaiImageModel(e.target.value)}
                            className="w-full px-2 py-1.5 rounded bg-[#0b0e17] border border-[#2a3454] text-[11px] font-mono text-white"
                          />
                        </div>
                      </div>
                      <div>
                        <label className="block text-[10px] text-slate-400 mb-1">Base URL</label>
                        <input
                          value={openaiBaseUrl}
                          onChange={(e) => setOpenaiBaseUrl(e.target.value)}
                          className="w-full px-2 py-1.5 rounded bg-[#0b0e17] border border-[#2a3454] text-[11px] font-mono text-slate-300"
                        />
                      </div>
                    </div>
                  ) : (
                    <div className="p-3 rounded bg-[#0c101c] border border-[#232b44] text-[11px] text-slate-400">
                      OpenAI / Astra provider is disabled.
                    </div>
                  )}
                </div>

                <div className="space-y-2 pt-2 border-t border-[#222c47]">
                  <button
                    type="button"
                    disabled={testingOpenai || openaiMode === 'disabled'}
                    onClick={handleTestOpenai}
                    className="w-full py-1.5 rounded-lg bg-fuchsia-600/20 hover:bg-fuchsia-600/35 border border-fuchsia-500/45 text-fuchsia-100 text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                  >
                    {testingOpenai ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
                    Test OpenAI / Codex Connection
                  </button>
                  {openaiTestMsg && (
                    <div
                      className={`p-2 rounded text-[11px] border ${
                        openaiTestMsg.ok
                          ? 'bg-emerald-950/50 border-emerald-500/40 text-emerald-200'
                          : 'bg-rose-950/50 border-rose-500/40 text-rose-200'
                      }`}
                    >
                      {openaiTestMsg.text}
                    </div>
                  )}
                </div>
              </div>
            </div>
          ) : tab === 'routing' ? (
            <div className="space-y-4">
              {/* Universal Execution Slots (Zero-GPU / Cloud / Local Mix & Match) */}
              <div className="p-4 rounded-xl bg-[#14192a] border border-cyan-500/35 space-y-3">
                <div className="text-xs font-semibold text-white">
                  Universal Media Execution Slots (Local GPU · Zero-GPU Cloud · CPU Flow-VFX)
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <div className="p-3 rounded-lg bg-[#0c101c] border border-[#232c48] space-y-1.5">
                    <div className="text-[11px] font-semibold text-cyan-200">Default Image / Keyframe / Sheet Slot</div>
                    <select
                      value={imageSlot}
                      onChange={(e) => setImageSlot(e.target.value as any)}
                      className="w-full px-2 py-1.5 rounded bg-[#14192a] border border-[#2d385c] text-xs text-white"
                    >
                      <option value="local_comfy">Local ComfyUI (FLUX.2 / Qwen-Edit)</option>
                      <option value="google">Google Nano Banana 3 (Gemini API)</option>
                      <option value="fal">fal.ai Serverless (FLUX Kontext / FLUX.2)</option>
                      <option value="replicate">Replicate Serverless (FLUX Kontext)</option>
                      <option value="wavespeed">WaveSpeedAI (Low-Cost FLUX)</option>
                      <option value="openai_api">OpenAI Image API</option>
                      <option value="remote_comfy">Remote ComfyUI URL (RunPod / Cloud GPU)</option>
                    </select>
                  </div>
                  <div className="p-3 rounded-lg bg-[#0c101c] border border-[#232c48] space-y-1.5">
                    <div className="text-[11px] font-semibold text-emerald-200">Default Video Render Slot</div>
                    <select
                      value={videoSlot}
                      onChange={(e) => setVideoSlot(e.target.value as any)}
                      className="w-full px-2 py-1.5 rounded bg-[#14192a] border border-[#2d385c] text-xs text-white"
                    >
                      <option value="local_comfy">Local ComfyUI (LTX-2.3 / Wan 2.2 VACE)</option>
                      <option value="local_cpu_flow">Local CPU Flow-VFX ($0 Cloud Video Spend!)</option>
                      <option value="fal">fal.ai Serverless (Wan 2.2 VACE / LTX)</option>
                      <option value="wavespeed">WaveSpeedAI (~$0.01/s Wan 2.2)</option>
                      <option value="replicate">Replicate Serverless (Wan 2.2)</option>
                      <option value="remote_comfy">Remote ComfyUI URL (RunPod / Cloud GPU)</option>
                    </select>
                  </div>
                </div>

                {/* Top-3 Open-Model Cloud Providers DPAPI Key Matrix */}
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3 pt-2">
                  {(
                    [
                      {
                        id: 'fal' as const,
                        title: '1. fal.ai (#1 Speed)',
                        secKey: 'fal_api_key' as const,
                        val: falKeyInput,
                        setVal: setFalKeyInput,
                        imgM: falImageModel,
                        setImgM: setFalImageModel,
                        vidM: falVideoModel,
                        setVidM: setFalVideoModel,
                        sec: data?.frontier.secrets.fal_api_key,
                      },
                      {
                        id: 'replicate' as const,
                        title: '2. Replicate (#2 Catalog)',
                        secKey: 'replicate_api_key' as const,
                        val: replicateKeyInput,
                        setVal: setReplicateKeyInput,
                        imgM: replicateImageModel,
                        setImgM: setReplicateImageModel,
                        vidM: replicateVideoModel,
                        setVidM: setReplicateVideoModel,
                        sec: data?.frontier.secrets.replicate_api_key,
                      },
                      {
                        id: 'wavespeed' as const,
                        title: '3. WaveSpeedAI (#3 Cost)',
                        secKey: 'wavespeed_api_key' as const,
                        val: wavespeedKeyInput,
                        setVal: setWavespeedKeyInput,
                        imgM: wavespeedImageModel,
                        setImgM: setWavespeedImageModel,
                        vidM: wavespeedVideoModel,
                        setVidM: setWavespeedVideoModel,
                        sec: data?.frontier.secrets.wavespeed_api_key,
                      },
                    ]
                  ).map((cp) => (
                    <div key={cp.id} className="p-3 rounded-lg bg-[#0c101c] border border-[#232c48] space-y-2">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-semibold text-white">{cp.title}</span>
                        {cp.sec?.configured && (
                          <span className="text-[10px] font-mono text-emerald-300">{cp.sec.masked_hint}</span>
                        )}
                      </div>
                      <div className="flex gap-1">
                        <input
                          type="password"
                          value={cp.val}
                          onChange={(e) => cp.setVal(e.target.value)}
                          placeholder={cp.sec?.configured ? `Saved ${cp.sec.masked_hint}` : `Paste ${cp.id} API key`}
                          className="flex-1 px-2 py-1 rounded bg-[#14192a] border border-[#2b3658] text-[11px] text-white font-mono"
                        />
                        {cp.sec?.configured && cp.sec.source === 'vault' && (
                          <button
                            type="button"
                            onClick={() => handleClearSecret(cp.secKey)}
                            className="px-1.5 rounded bg-rose-950/50 border border-rose-500/40 text-rose-200 cursor-pointer"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        )}
                      </div>
                      <input
                        value={cp.imgM}
                        onChange={(e) => cp.setImgM(e.target.value)}
                        title="Image Model Endpoint"
                        className="w-full px-2 py-1 rounded bg-[#111524] border border-[#252f4d] text-[10px] font-mono text-slate-300"
                      />
                      <input
                        value={cp.vidM}
                        onChange={(e) => cp.setVidM(e.target.value)}
                        title="Video Model Endpoint"
                        className="w-full px-2 py-1 rounded bg-[#111524] border border-[#252f4d] text-[10px] font-mono text-slate-300"
                      />
                      <button
                        type="button"
                        onClick={() => handleTestCloud(cp.id, cp.val)}
                        disabled={testingCloudProv === cp.id}
                        className="w-full py-1 rounded bg-[#1a2238] hover:bg-[#232e4d] text-[11px] text-cyan-200 border border-[#2f3c63] cursor-pointer"
                      >
                        {testingCloudProv === cp.id ? 'Testing...' : `Test ${cp.id}`}
                      </button>
                      {cloudTestMsg[cp.id] && (
                        <div
                          className={`text-[10px] p-1.5 rounded ${
                            cloudTestMsg[cp.id].ok ? 'text-emerald-300 bg-emerald-950/40' : 'text-rose-300 bg-rose-950/40'
                          }`}
                        >
                          {cloudTestMsg[cp.id].text}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>

              {/* Capability Routing */}
              <div className="p-4 rounded-xl bg-[#14192a] border border-[#273152] space-y-3">
                <div className="text-xs font-semibold text-white">Capability-to-Provider Routing</div>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                  <div className="p-3 rounded-lg bg-[#0c101c] border border-[#232c48] space-y-1.5">
                    <div className="text-[11px] font-semibold text-cyan-200">1. Hero & Keyframe Artist</div>
                    <div className="text-[10px] text-slate-400">
                      Sheet Studio Step 1 Hero + Swimlane 3 Keyframe Rescue
                    </div>
                    <select
                      value={routeImageEdit}
                      onChange={(e) => setRouteImageEdit(e.target.value as any)}
                      className="w-full px-2 py-1.5 rounded bg-[#14192a] border border-[#2d385c] text-xs text-white"
                    >
                      <option value="auto">Auto (Prefer Google Nano Banana)</option>
                      <option value="google">Google Nano Banana (Gemini API)</option>
                      <option value="fal">fal.ai (`FLUX Kontext`)</option>
                      <option value="replicate">Replicate (`FLUX Kontext`)</option>
                      <option value="wavespeed">WaveSpeedAI (`FLUX`)</option>
                      <option value="openai_api">OpenAI Image API (`gpt-image-1`)</option>
                      <option value="disabled">Disabled (Local ComfyUI Only)</option>
                    </select>
                  </div>

                  <div className="p-3 rounded-lg bg-[#0c101c] border border-[#232c48] space-y-1.5">
                    <div className="text-[11px] font-semibold text-fuchsia-200">2. Multimodal Director & Judge</div>
                    <div className="text-[10px] text-slate-400">
                      Escalate Chunk, Diagnose, Dojo Judge, Sheet Critique & Style DNA
                    </div>
                    <select
                      value={routeVisionDirector}
                      onChange={(e) => setRouteVisionDirector(e.target.value as any)}
                      className="w-full px-2 py-1.5 rounded bg-[#14192a] border border-[#2d385c] text-xs text-white"
                    >
                      <option value="auto_prefer_sub">Auto (Prefer $0 Subscription CLI → API)</option>
                      <option value="openai_codex">OpenAI Astra (`codex` Subscription CLI)</option>
                      <option value="google">Google Gemini Pro (API Key)</option>
                      <option value="openai_api">OpenAI Responses/Chat (API Key)</option>
                      <option value="disabled">Disabled (Local Qwen3-VL Only)</option>
                    </select>
                  </div>

                  <div className="p-3 rounded-lg bg-[#0c101c] border border-[#232c48] space-y-1.5">
                    <div className="text-[11px] font-semibold text-amber-200">3. Sandbox Code-VFX</div>
                    <div className="text-[10px] text-slate-400">
                      Programmatic OpenCV/FFmpeg script synthesis alongside Local Flow-VFX
                    </div>
                    <select
                      value={routeCodeVfx}
                      onChange={(e) => setRouteCodeVfx(e.target.value as any)}
                      className="w-full px-2 py-1.5 rounded bg-[#14192a] border border-[#2d385c] text-xs text-white"
                    >
                      <option value="auto_prefer_sub">Auto (Prefer $0 Codex Sub → Gemini Pro API)</option>
                      <option value="openai_codex">OpenAI Astra (`codex` Subscription CLI)</option>
                      <option value="google">Google Gemini Pro (API Key)</option>
                      <option value="disabled">Disabled (Use 100% Local Flow-VFX)</option>
                    </select>
                  </div>
                </div>
              </div>

              {/* Credit & Automation Guardrails */}
              <div className="p-4 rounded-xl bg-[#14192a] border border-emerald-500/30 space-y-3">
                <div className="flex items-center justify-between">
                  <div className="text-xs font-semibold text-emerald-200 flex items-center gap-1.5">
                    <ShieldCheck className="w-4 h-4 text-emerald-400" />
                    API Credit & Automation Guardrails
                  </div>
                  {usage && (
                    <span className="px-2.5 py-0.5 rounded bg-[#0b101c] border border-[#283354] text-[11px] font-mono text-slate-200">
                      {usage.month}: {usage.api_calls} API call(s) (~${usage.month_est_usd.toFixed(2)}) ·{' '}
                      {usage.subscription_calls} Sub call(s) ($0)
                    </span>
                  )}
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <div className="space-y-2.5 p-3 rounded-lg bg-[#0c101c] border border-[#232c48]">
                    <label className="flex items-start gap-2 text-xs text-slate-200 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={allowApiInAutomation}
                        onChange={(e) => setAllowApiInAutomation(e.target.checked)}
                        className="mt-0.5 accent-emerald-500"
                      />
                      <div>
                        <div className="font-medium">Allow API-billed calls in automated Dojo / Auto-Retry loops</div>
                        <div className="text-[10px] text-slate-400 mt-0.5">
                          OFF by default so API credits (e.g. Google AI Ultra monthly credits) are ONLY spent when you explicitly click a Frontier button. Subscription CLI remains allowed in Dojo.
                        </div>
                      </div>
                    </label>

                    <label className="flex items-center gap-2 text-xs text-slate-200 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={enforceHardStopAtCap}
                        onChange={(e) => setEnforceHardStopAtCap(e.target.checked)}
                        className="accent-emerald-500"
                      />
                      <span>Pause API-billed calls automatically when monthly soft cap is reached</span>
                    </label>
                  </div>

                  <div className="space-y-2 p-3 rounded-lg bg-[#0c101c] border border-[#232c48]">
                    <label className="block text-[11px] text-slate-300">
                      Monthly API Credit Soft Cap (USD — e.g. $40 for AI Ultra 5x, $100 for Ultra 20x)
                    </label>
                    <input
                      type="number"
                      min={0}
                      step={5}
                      value={monthlySoftCapUsd}
                      onChange={(e) => setMonthlySoftCapUsd(Number(e.target.value))}
                      className="w-full px-2.5 py-1.5 rounded bg-[#14192a] border border-[#2d385c] text-xs font-mono text-white"
                    />
                    {usage && (
                      <div className="text-[10px] text-slate-400">
                        Estimated remaining this month:{' '}
                        <strong className="text-emerald-300">${usage.remaining_est_usd.toFixed(2)}</strong> of $
                        {monthlySoftCapUsd.toFixed(2)}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </div>
          ) : tab === 'local' ? (
            <div className="p-4 rounded-xl bg-[#14192a] border border-[#273152] space-y-4 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="font-semibold text-white flex items-center gap-1.5">
                  <Cpu className="w-4 h-4 text-emerald-400" />
                  Adaptive Hardware Tier & VRAM Scheduler (0 GB → 96 GB)
                </div>
                {(data?.hardware_tier || health?.hardware_tier) && (
                  <span className="px-2.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/40 text-emerald-200 text-[11px] font-medium">
                    {(data?.hardware_tier || health?.hardware_tier)?.label}
                  </span>
                )}
              </div>

              {(data?.hardware_tier || health?.hardware_tier) && (
                <div className="p-3 rounded-lg bg-[#0c101c] border border-[#253050] text-[11px] text-slate-300">
                  <div>
                    <strong>Detected GPU:</strong> {(data?.hardware_tier || health?.hardware_tier)?.detected_gpu_name} (
                    {(data?.hardware_tier || health?.hardware_tier)?.detected_vram_gb} GB) ·{' '}
                    <strong>Active Strategy:</strong> {(data?.hardware_tier || health?.hardware_tier)?.summary}
                  </div>
                </div>
              )}

              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                <div className="p-3 rounded-lg bg-[#0c101c] border border-[#232c48] space-y-1">
                  <label className="block text-[11px] font-semibold text-slate-200">Hardware VRAM Tier</label>
                  <select
                    value={tierOverride}
                    onChange={(e) => setTierOverride(e.target.value as any)}
                    className="w-full px-2 py-1.5 rounded bg-[#14192a] border border-[#2d385c] text-xs text-white"
                  >
                    <option value="auto">Auto-Detect From Local GPU</option>
                    <option value="tier_s">Tier S · Workstation (64–96+ GB Dual-Warm)</option>
                    <option value="tier_a">Tier A · Enthusiast (24–48 GB Wave-Batched)</option>
                    <option value="tier_b">Tier B · Consumer (10–16 GB Wave + Quantized)</option>
                    <option value="tier_c">Tier C · Zero-GPU Laptop (Cloud + CPU Flow-VFX)</option>
                  </select>
                </div>
                <div className="p-3 rounded-lg bg-[#0c101c] border border-[#232c48] space-y-1">
                  <label className="block text-[11px] font-semibold text-slate-200">Wave-Batched Phase Queue</label>
                  <select
                    value={waveBatching}
                    onChange={(e) => setWaveBatching(e.target.value as any)}
                    className="w-full px-2 py-1.5 rounded bg-[#14192a] border border-[#2d385c] text-xs text-white"
                  >
                    <option value="auto">Auto (Enabled on 10–48 GB GPUs)</option>
                    <option value="on">Always On (All Vision → All KF → All Video)</option>
                    <option value="off">Off (Strict FIFO Queue Order)</option>
                  </select>
                </div>
                <div className="p-3 rounded-lg bg-[#0c101c] border border-[#232c48] space-y-1">
                  <label className="block text-[11px] font-semibold text-slate-200">
                    Remote ComfyUI URL (RunPod / Cloud Pod)
                  </label>
                  <input
                    value={remoteComfyUrl}
                    onChange={(e) => setRemoteComfyUrl(e.target.value)}
                    placeholder="https://<pod-id>-8188.proxy.runpod.net"
                    className="w-full px-2 py-1.5 rounded bg-[#14192a] border border-[#2d385c] text-[11px] font-mono text-white"
                  />
                </div>
              </div>

              <div className="font-semibold text-white flex items-center gap-1.5 pt-1">
                <Cpu className="w-4 h-4 text-emerald-400" />
                Local-First GPU Backbone Status
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <div className="p-3 rounded-lg bg-[#0c101c] border border-[#232c48] space-y-1">
                  <div className="text-[11px] font-semibold text-emerald-300">ComfyUI Render Engine</div>
                  <div className="text-[11px] text-slate-300 font-mono">{data?.local_engines.comfy_url}</div>
                  <div className="text-[10px] text-slate-400">
                    {health?.comfyui.online
                      ? `Online · ${health.comfyui.gpu_name || 'GPU'} (${health.comfyui.vram_free_gb} / ${health.comfyui.vram_total_gb} GB free)`
                      : 'Offline'}
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-[#0c101c] border border-[#232c48] space-y-1">
                  <div className="text-[11px] font-semibold text-indigo-300">Local Vision VLM (vLLM NVFP4 Sleep/Wake)</div>
                  <div className="text-[11px] text-slate-300 font-mono">
                    {data?.local_engines.vision_url} · {data?.local_engines.vision_model}
                  </div>
                  <div className="text-[10px] text-slate-400">
                    Container: {data?.local_engines.vllm_container} ({health?.vision?.online ? 'Online' : 'Parked'})
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-[#0c101c] border border-[#232c48] space-y-1">
                  <div className="text-[11px] font-semibold text-violet-300">Local LoRA Trainers (Stage D)</div>
                  <div className="text-[10px] text-slate-300 font-mono truncate">
                    ai-toolkit: {data?.local_engines.ai_toolkit_dir}
                  </div>
                  <div className="text-[10px] text-slate-300 font-mono truncate">
                    musubi-tuner: {data?.local_engines.musubi_tuner_dir}
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-[#0c101c] border border-[#232c48] space-y-1">
                  <div className="text-[11px] font-semibold text-cyan-300">Local Secret Vault Location</div>
                  <div className="text-[10px] text-slate-400">
                    Encrypted outside SQLite (`data/secrets/frontier_secrets.json`, gitignored) or Kubernetes Secrets.
                  </div>
                </div>
              </div>

              {/* Dynamic Local MiniMax H3 LoRA Allowlist Registry */}
              <div className="rounded-xl bg-[#0c101c] border border-teal-500/35 p-3.5 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-teal-200 flex items-center gap-1.5">
                      <Sparkles className="w-3.5 h-3.5 text-teal-400" />
                      Local MiniMax H3 LoRA Registry (Quality-First · Max 1 Quality Slot)
                    </div>
                    <div className="text-[10px] text-slate-400">
                      Discovers installed `.safetensors` from ComfyUI without code changes. Tag newly dropped files as Turbo or Quality to enable in Inspector, Dojo, and Director.
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={refreshLocalLoras}
                    disabled={loadingLoras}
                    className="px-2 py-1 rounded bg-[#162038] hover:bg-[#1f2c4a] text-slate-200 text-[11px] flex items-center gap-1 cursor-pointer disabled:opacity-50"
                  >
                    <RefreshCw className={`w-3 h-3 ${loadingLoras ? 'animate-spin' : ''}`} />
                    Rescan
                  </button>
                </div>

                {localLorasData && (
                  <div className="space-y-2">
                    <div className="space-y-1">
                      {localLorasData.loras.map((l) => (
                        <div
                          key={l.filename}
                          className="flex flex-wrap items-center justify-between gap-2 px-2.5 py-1.5 rounded bg-[#12182a] border border-[#232d4a] text-[11px]"
                        >
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center gap-1.5">
                              <span className="font-medium text-white truncate">{l.label}</span>
                              <span className="px-1.5 py-0.5 rounded text-[9px] uppercase bg-teal-500/15 text-teal-200 border border-teal-500/30">
                                {l.role}
                              </span>
                              {l.is_default_turbo && (
                                <span className="px-1.5 py-0.5 rounded text-[9px] bg-amber-500/20 text-amber-200 border border-amber-500/35">
                                  Default
                                </span>
                              )}
                              {l.installed === false && (
                                <span className="px-1.5 py-0.5 rounded text-[9px] bg-rose-500/20 text-rose-200">
                                  Not found in ComfyUI
                                </span>
                              )}
                            </div>
                            <div className="text-[10px] text-slate-400 font-mono truncate">{l.filename}</div>
                          </div>
                          <div className="flex items-center gap-2 shrink-0">
                            {l.role === 'turbo' && !l.is_default_turbo && (
                              <button
                                type="button"
                                onClick={async () => {
                                  await api.patchLocalLora({
                                    filename: l.filename,
                                    role: 'turbo',
                                    enabled: true,
                                    is_default_turbo: true,
                                  })
                                  await refreshLocalLoras()
                                  pushToast('success', `Set ${l.label} as Default Turbo LoRA`)
                                }}
                                className="px-2 py-0.5 rounded bg-[#1d2742] hover:bg-[#27345a] text-[10px] text-amber-200 cursor-pointer"
                              >
                                Set Default
                              </button>
                            )}
                            <label className="flex items-center gap-1 text-[10px] text-slate-300 cursor-pointer">
                              <input
                                type="checkbox"
                                checked={l.enabled}
                                onChange={async (e) => {
                                  await api.patchLocalLora({
                                    filename: l.filename,
                                    role: l.role,
                                    enabled: e.target.checked,
                                  })
                                  await refreshLocalLoras()
                                }}
                              />
                              Enabled
                            </label>
                          </div>
                        </div>
                      ))}
                    </div>

                    {localLorasData.discovered_unassigned.length > 0 && (
                      <div className="pt-1 space-y-1">
                        <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
                          Newly Discovered in ComfyUI (`models/loras`, Disabled until Tagged)
                        </div>
                        {localLorasData.discovered_unassigned.slice(0, 8).map((u) => (
                          <div
                            key={u.filename}
                            className="flex flex-wrap items-center justify-between gap-2 px-2.5 py-1.5 rounded bg-[#101524] border border-dashed border-[#2c3757] text-[11px]"
                          >
                            <span className="font-mono text-[10px] text-slate-300 truncate flex-1">{u.filename}</span>
                            <div className="flex items-center gap-1.5 shrink-0">
                              <button
                                type="button"
                                onClick={async () => {
                                  await api.patchLocalLora({ filename: u.filename, role: 'quality', enabled: true, default_strength: 0.45 })
                                  await refreshLocalLoras()
                                  pushToast('success', `Enabled ${u.filename} as Quality LoRA`)
                                }}
                                className="px-2 py-0.5 rounded bg-teal-600/30 hover:bg-teal-600/50 text-teal-100 text-[10px] cursor-pointer"
                              >
                                + Enable as Quality
                              </button>
                              <button
                                type="button"
                                onClick={async () => {
                                  await api.patchLocalLora({ filename: u.filename, role: 'turbo', enabled: true, default_steps: 8, default_shift_video: 10.0 })
                                  await refreshLocalLoras()
                                  pushToast('success', `Enabled ${u.filename} as Turbo LoRA`)
                                }}
                                className="px-2 py-0.5 rounded bg-violet-600/30 hover:bg-violet-600/50 text-violet-100 text-[10px] cursor-pointer"
                              >
                                + Enable as Turbo
                              </button>
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          ) : tab === 'doctor' ? (
            <div className="space-y-4">
              {/* Doctor Summary Banner */}
              <div className="rounded-xl bg-[#14192a] border border-[#283252] p-4 space-y-3">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="flex items-start gap-2.5">
                    <div className="w-8 h-8 rounded-lg bg-cyan-500/15 border border-cyan-500/35 flex items-center justify-center text-cyan-300 shrink-0">
                      <Stethoscope className="w-4 h-4" />
                    </div>
                    <div>
                      <div className="text-xs font-semibold text-white flex flex-wrap items-center gap-2">
                        <span>Turnkey GPU &amp; Environment Readiness Doctor</span>
                        {doctorReport && (
                          <span className="px-2 py-0.5 rounded bg-violet-500/15 border border-violet-500/35 text-violet-200 text-[10px] font-medium">
                            {doctorReport.blueprint.label}
                          </span>
                        )}
                      </div>
                      <p className="text-[11px] text-slate-400 mt-0.5">
                        {doctorReport
                          ? `${doctorReport.hardware_tier.detected_gpu_name} (${doctorReport.hardware_tier.detected_vram_gb} GB VRAM) · Host OS: ${doctorReport.os}`
                          : 'Inspecting ComfyUI, VRAM flags, custom nodes, tier checkpoints, Vision VLM, and Headless Blender...'}
                      </p>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <label className="sr-only" htmlFor="doctor-tier-preview">
                      Preview tier blueprint
                    </label>
                    <select
                      id="doctor-tier-preview"
                      value={doctorTierPreview}
                      onChange={(e) => setDoctorTierPreview(e.target.value as any)}
                      className="px-2 py-1 rounded bg-[#0c101c] border border-[#2a3454] text-[11px] text-slate-200"
                    >
                      <option value="auto">Detected Tier (Live)</option>
                      <option value="tier_s">Preview Tier S (64–96+ GB)</option>
                      <option value="tier_a">Preview Tier A (24–48 GB)</option>
                      <option value="tier_b">Preview Tier B (10–16 GB)</option>
                      <option value="tier_c">Preview Tier C (Zero-GPU)</option>
                    </select>
                    <button
                      type="button"
                      onClick={() => refreshDoctor(doctorTierPreview)}
                      className="px-2.5 py-1 rounded-md bg-[#1b2238] hover:bg-[#252f4d] border border-[#2d385c] text-[11px] text-slate-200 flex items-center gap-1.5 cursor-pointer"
                    >
                      <RefreshCw className={`w-3 h-3 ${loadingDoctor ? 'animate-spin' : ''}`} />
                      Re-Check
                    </button>
                  </div>
                </div>

                {doctorReport && (
                  <div className="flex flex-wrap items-center gap-2 pt-1 text-[11px]">
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/35 text-emerald-200 font-medium">
                      <CheckCircle2 className="w-3 h-3" aria-hidden="true" />
                      {doctorReport.summary.pass} PASS
                    </span>
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-amber-500/15 border border-amber-500/35 text-amber-200 font-medium">
                      <AlertTriangle className="w-3 h-3" aria-hidden="true" />
                      {doctorReport.summary.warn} WARN
                    </span>
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-rose-500/15 border border-rose-500/35 text-rose-200 font-medium">
                      <XCircle className="w-3 h-3" aria-hidden="true" />
                      {doctorReport.summary.fail} FAIL
                    </span>
                    <span className="text-slate-400 ml-auto text-[10px]">
                      CLI setup: <code className="font-mono text-slate-200">python -m app.doctor --setup</code>
                    </span>
                  </div>
                )}
              </div>

              {/* Shared polite live region for copy confirmations */}
              <div className="sr-only" role="status" aria-live="polite">
                {copyStatusText}
              </div>

              {/* 10-Gate Readiness Checklist */}
              {loadingDoctor && !doctorReport ? (
                <div className="py-10 flex items-center justify-center gap-2 text-xs text-slate-400">
                  <Loader2 className="w-4 h-4 animate-spin text-cyan-400" />
                  Running 10-gate GPU readiness diagnostics...
                </div>
              ) : doctorReport ? (
                <div className="space-y-2">
                  {doctorReport.checks.map((chk) => {
                    const isPass = chk.status === 'pass'
                    const isWarn = chk.status === 'warn'
                    const badgeCls = isPass
                      ? 'bg-emerald-500/15 border-emerald-500/35 text-emerald-200'
                      : isWarn
                        ? 'bg-amber-500/15 border-amber-500/35 text-amber-200'
                        : 'bg-rose-500/15 border-rose-500/35 text-rose-200'
                    const copyKey = `chk:${chk.id}`
                    const isCopied = copiedId === copyKey
                    const isErr = copiedId === `err:${copyKey}`
                    return (
                      <div
                        key={chk.id}
                        className="rounded-lg bg-[#0d111d] border border-[#232c48] p-3 space-y-1.5"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex items-center gap-2 min-w-0">
                            <span
                              className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-[10px] font-semibold uppercase shrink-0 ${badgeCls}`}
                            >
                              {isPass ? (
                                <CheckCircle2 className="w-3 h-3" aria-hidden="true" />
                              ) : isWarn ? (
                                <AlertTriangle className="w-3 h-3" aria-hidden="true" />
                              ) : (
                                <XCircle className="w-3 h-3" aria-hidden="true" />
                              )}
                              {chk.status}
                            </span>
                            <span className="text-xs font-medium text-white truncate">{chk.title}</span>
                          </div>
                        </div>
                        <p className="text-[11px] text-slate-300 leading-relaxed">{chk.detail}</p>
                        {chk.fix && (
                          <div className="flex items-center justify-between gap-2 rounded bg-[#080b13] border border-[#1f2842] px-2.5 py-1.5">
                            <code className="text-[10px] font-mono text-cyan-200 break-all">{chk.fix}</code>
                            <button
                              type="button"
                              onClick={() => copyCommand(copyKey, chk.fix || '')}
                              aria-label={`Copy fix command for ${chk.title}`}
                              className="min-w-[24px] min-h-[24px] px-2 py-1 rounded bg-[#182038] hover:bg-[#243054] border border-[#2f3d68] text-[10px] text-slate-200 inline-flex items-center gap-1 shrink-0 cursor-pointer"
                            >
                              {isCopied ? (
                                <>
                                  <Check className="w-3 h-3 text-emerald-400" aria-hidden="true" />
                                  <span>Copied</span>
                                </>
                              ) : isErr ? (
                                <span>Copy failed</span>
                              ) : (
                                <>
                                  <Copy className="w-3 h-3" aria-hidden="true" />
                                  <span>Copy Fix</span>
                                </>
                              )}
                            </button>
                          </div>
                        )}
                      </div>
                    )
                  })}

                  {/* Secondary Progressive-Disclosure Panels */}
                  <details className="rounded-lg bg-[#14192a] border border-[#283252] p-3">
                    <summary className="text-xs font-semibold text-slate-200 cursor-pointer select-none">
                      Tier Blueprint — ComfyUI Launch Flags &amp; Vision Backend ({doctorReport.blueprint.tier})
                    </summary>
                    <div className="mt-2.5 space-y-2 text-[11px] text-slate-300">
                      <p className="text-slate-400">{doctorReport.blueprint.notes}</p>
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                        <div className="rounded bg-[#0b0e18] border border-[#202944] p-2.5 space-y-1">
                          <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
                            ComfyUI Launch Flags
                          </div>
                          <code className="block font-mono text-[10px] text-emerald-200 break-all">
                            {doctorReport.blueprint.comfyui_flags.length > 0
                              ? `python main.py ${doctorReport.blueprint.comfyui_flags.join(' ')}`
                              : 'Local ComfyUI optional on Tier C'}
                          </code>
                        </div>
                        <div className="rounded bg-[#0b0e18] border border-[#202944] p-2.5 space-y-1">
                          <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
                            Vision VLM Setup ({doctorReport.blueprint.vision_engine})
                          </div>
                          <code className="block font-mono text-[10px] text-indigo-200 break-all">
                            {doctorReport.blueprint.vision_setup_cmd}
                          </code>
                        </div>
                      </div>
                      <div className="flex items-center justify-between gap-2 rounded bg-[#080b13] border border-[#1f2842] px-2.5 py-1.5">
                        <code className="text-[10px] font-mono text-violet-200">
                          .\scripts\setup-videepo.ps1 -Tier {doctorReport.blueprint.tier} -WithBlender
                        </code>
                        <button
                          type="button"
                          onClick={() =>
                            copyCommand(
                              'setup-win',
                              `.\\scripts\\setup-videepo.ps1 -Tier ${doctorReport.blueprint.tier} -WithBlender`,
                            )
                          }
                          aria-label="Copy Windows setup script command"
                          className="min-w-[24px] min-h-[24px] px-2 py-1 rounded bg-[#182038] hover:bg-[#243054] border border-[#2f3d68] text-[10px] text-slate-200 inline-flex items-center gap-1 shrink-0 cursor-pointer"
                        >
                          {copiedId === 'setup-win' ? (
                            <Check className="w-3 h-3 text-emerald-400" aria-hidden="true" />
                          ) : (
                            <Copy className="w-3 h-3" aria-hidden="true" />
                          )}
                          <span>{copiedId === 'setup-win' ? 'Copied' : 'Copy'}</span>
                        </button>
                      </div>
                    </div>
                  </details>

                  <details className="rounded-lg bg-[#14192a] border border-[#283252] p-3">
                    <summary className="text-xs font-semibold text-slate-200 cursor-pointer select-none">
                      Missing Tier Model Checkpoints ({doctorReport.missing_models.length})
                    </summary>
                    <div className="mt-2.5 space-y-2 text-[11px]">
                      {doctorReport.missing_models.length === 0 ? (
                        <p className="text-emerald-300">All required and optional models for this tier are installed.</p>
                      ) : (
                        <>
                          <div className="space-y-1.5">
                            {doctorReport.missing_models.map((m) => (
                              <div
                                key={m.id}
                                className="flex flex-wrap items-center justify-between gap-2 rounded bg-[#0b0e18] border border-[#202944] px-2.5 py-1.5"
                              >
                                <div className="min-w-0">
                                  <div className="text-slate-200 font-medium">
                                    {m.label}{' '}
                                    <span
                                      className={`ml-1 px-1.5 py-0.5 rounded text-[9px] uppercase ${
                                        m.required
                                          ? 'bg-rose-500/20 text-rose-200'
                                          : 'bg-slate-700/60 text-slate-300'
                                      }`}
                                    >
                                      {m.required ? 'Required' : 'Optional'}
                                    </span>
                                  </div>
                                  <div className="font-mono text-[10px] text-slate-400 truncate">
                                    models/{m.subfolder}/{m.filename}
                                  </div>
                                </div>
                                <div className="text-right text-[10px] text-slate-400 shrink-0">
                                  <div>~{m.size_gb} GB</div>
                                  <div>{m.license_family}</div>
                                </div>
                              </div>
                            ))}
                          </div>
                          <div className="flex items-center justify-between gap-2 rounded bg-[#080b13] border border-[#1f2842] px-2.5 py-1.5">
                            <code className="text-[10px] font-mono text-cyan-200">
                              python -m app.doctor --download-models --required-only
                            </code>
                            <button
                              type="button"
                              onClick={() =>
                                copyCommand('dl-models', 'python -m app.doctor --download-models --required-only')
                              }
                              aria-label="Copy model download command"
                              className="min-w-[24px] min-h-[24px] px-2 py-1 rounded bg-[#182038] hover:bg-[#243054] border border-[#2f3d68] text-[10px] text-slate-200 inline-flex items-center gap-1 shrink-0 cursor-pointer"
                            >
                              {copiedId === 'dl-models' ? (
                                <Check className="w-3 h-3 text-emerald-400" aria-hidden="true" />
                              ) : (
                                <Copy className="w-3 h-3" aria-hidden="true" />
                              )}
                              <span>{copiedId === 'dl-models' ? 'Copied' : 'Copy'}</span>
                            </button>
                          </div>
                        </>
                      )}
                    </div>
                  </details>

                  <details className="rounded-lg bg-[#14192a] border border-[#283252] p-3">
                    <summary className="text-xs font-semibold text-slate-200 cursor-pointer select-none">
                      Missing ComfyUI Custom Nodes ({doctorReport.missing_nodes.length})
                    </summary>
                    <div className="mt-2.5 space-y-1.5 text-[11px]">
                      {doctorReport.missing_nodes.length === 0 ? (
                        <p className="text-emerald-300">All required and optional ComfyUI custom nodes are present.</p>
                      ) : (
                        doctorReport.missing_nodes.map((n) => (
                          <div
                            key={n.id}
                            className="flex flex-wrap items-center justify-between gap-2 rounded bg-[#0b0e18] border border-[#202944] px-2.5 py-1.5"
                          >
                            <div>
                              <div className="text-slate-200 font-medium">
                                {n.name}{' '}
                                <span
                                  className={`ml-1 px-1.5 py-0.5 rounded text-[9px] uppercase ${
                                    n.required
                                      ? 'bg-rose-500/20 text-rose-200'
                                      : 'bg-slate-700/60 text-slate-300'
                                  }`}
                                >
                                  {n.required ? 'Required' : 'Optional'}
                                </span>
                              </div>
                              <div className="text-[10px] text-slate-400">{n.purpose}</div>
                            </div>
                            <code className="text-[10px] font-mono text-cyan-300">{n.repo_url}</code>
                          </div>
                        ))
                      )}
                    </div>
                  </details>
                </div>
              ) : null}
            </div>
          ) : (
            <div className="space-y-4">
              {/* My Account & Self-Service Password Change */}
              <div className="rounded-xl bg-[#14192a] border border-[#283252] p-4 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <KeyRound className="w-4 h-4 text-violet-400" />
                    <div>
                      <div className="text-xs font-semibold text-white">
                        My Account &amp; Password
                        {authUser && (
                          <span className="ml-2 font-mono text-[11px] text-violet-300">
                            @{authUser.username} ({authUser.role})
                          </span>
                        )}
                      </div>
                      <div className="text-[11px] text-slate-400">
                        Update your login password for this Videepo instance.
                      </div>
                    </div>
                  </div>
                  {authUser && (
                    <button
                      type="button"
                      onClick={async () => {
                        await api.logout()
                        window.location.reload()
                      }}
                      className="px-2.5 py-1 rounded-md bg-rose-500/15 hover:bg-rose-500/25 text-rose-200 border border-rose-500/35 text-[11px] cursor-pointer"
                    >
                      Sign Out
                    </button>
                  )}
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                  <input
                    type="password"
                    value={curPw}
                    onChange={(e) => setCurPw(e.target.value)}
                    placeholder="Current password"
                    className="px-2.5 py-1.5 rounded bg-[#0c101c] border border-[#28324e] text-xs text-white focus:outline-none focus:border-violet-500"
                  />
                  <input
                    type="password"
                    value={newOwnPw}
                    onChange={(e) => setNewOwnPw(e.target.value)}
                    placeholder="New password (4+ chars)"
                    className="px-2.5 py-1.5 rounded bg-[#0c101c] border border-[#28324e] text-xs text-white focus:outline-none focus:border-violet-500"
                  />
                  <input
                    type="password"
                    value={confirmOwnPw}
                    onChange={(e) => setConfirmOwnPw(e.target.value)}
                    placeholder="Confirm new password"
                    className="px-2.5 py-1.5 rounded bg-[#0c101c] border border-[#28324e] text-xs text-white focus:outline-none focus:border-violet-500"
                  />
                </div>
                <div className="flex justify-end">
                  <button
                    type="button"
                    disabled={changingPw || newOwnPw.length < 4}
                    onClick={async () => {
                      if (newOwnPw !== confirmOwnPw) {
                        pushToast('error', 'New password and confirmation do not match')
                        return
                      }
                      setChangingPw(true)
                      try {
                        await api.changePassword(curPw, newOwnPw)
                        setCurPw('')
                        setNewOwnPw('')
                        setConfirmOwnPw('')
                        pushToast('success', 'Password updated successfully!')
                      } catch (err: any) {
                        pushToast('error', err.message || 'Could not update password')
                      } finally {
                        setChangingPw(false)
                      }
                    }}
                    className="px-3.5 py-1.5 rounded-lg bg-violet-600 hover:bg-violet-500 text-xs font-semibold text-white disabled:opacity-40 cursor-pointer"
                  >
                    {changingPw ? 'Updating...' : 'Update Password'}
                  </button>
                </div>
              </div>

              {/* Admin: LAN Users, Password Resets & Project Sharing */}
              {authUser?.role === 'admin' && (
                <div className="rounded-xl bg-[#14192a] border border-amber-500/35 p-4 space-y-3 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Users className="w-4 h-4 text-amber-300" />
                      <div>
                        <div className="font-semibold text-amber-200">
                          LAN Users, Password Resets &amp; Co-Director Sharing
                        </div>
                        <div className="text-[11px] text-slate-400">
                          New users default to Local GPU Only ($0 cloud budget) with isolated project folders.
                        </div>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={refreshAccountPanel}
                      className="px-2 py-1 rounded bg-[#1b2238] hover:bg-[#252f4d] text-slate-300 text-[11px] flex items-center gap-1 cursor-pointer"
                    >
                      <RefreshCw className={`w-3 h-3 ${loadingAccount ? 'animate-spin' : ''}`} />
                      Refresh
                    </button>
                  </div>

                  <div className="flex flex-wrap gap-1.5">
                    <input
                      value={newUsername}
                      onChange={(e) => setNewUsername(e.target.value)}
                      placeholder="username"
                      className="px-2.5 py-1.5 rounded bg-[#0c101c] border border-[#28324e] text-xs text-white w-32"
                    />
                    <input
                      type="password"
                      value={newPassword}
                      onChange={(e) => setNewPassword(e.target.value)}
                      placeholder="password"
                      className="px-2.5 py-1.5 rounded bg-[#0c101c] border border-[#28324e] text-xs text-white w-32"
                    />
                    <input
                      value={newDisplayName}
                      onChange={(e) => setNewDisplayName(e.target.value)}
                      placeholder="Display name"
                      className="px-2.5 py-1.5 rounded bg-[#0c101c] border border-[#28324e] text-xs text-white w-36"
                    />
                    <button
                      type="button"
                      onClick={async () => {
                        if (!newUsername.trim() || newPassword.length < 4) {
                          pushToast('error', 'Username and 4+ char password required')
                          return
                        }
                        try {
                          await api.createUser({
                            username: newUsername.trim(),
                            password: newPassword,
                            display_name: newDisplayName.trim() || newUsername.trim(),
                            role: 'creator',
                            monthly_frontier_budget_usd: 0,
                          })
                          setNewUsername('')
                          setNewPassword('')
                          setNewDisplayName('')
                          await refreshAccountPanel()
                          pushToast('success', 'Created LAN user (Local GPU Only)')
                        } catch (err: any) {
                          pushToast('error', err.message)
                        }
                      }}
                      className="px-3 py-1.5 rounded bg-emerald-600/30 hover:bg-emerald-500/45 text-emerald-100 border border-emerald-500/40 font-medium cursor-pointer"
                    >
                      + Add LAN User
                    </button>
                  </div>

                  <div className="space-y-1.5">
                    {lanUsers.map((u) => {
                      const shared = projectShares.find((s) => s.user_id === u.id)
                      const activeProjName = projects.find((p) => p.id === activeProjectId)?.name
                      return (
                        <div
                          key={u.id}
                          className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded-lg bg-[#0d111e] border border-[#232c47] text-[11px]"
                        >
                          <div>
                            <span className="font-medium text-white">{u.display_name || u.username}</span>{' '}
                            <span className="text-slate-400 font-mono">@{u.username}</span>{' '}
                            <span className="px-1.5 py-0.2 rounded bg-slate-700/50 text-slate-300 text-[9px] uppercase">
                              {u.role} · {Number(u.monthly_frontier_budget_usd || 0) > 0 ? `$${u.monthly_frontier_budget_usd}/mo` : 'Local GPU Only'}
                            </span>
                          </div>
                          <div className="flex items-center gap-1.5">
                            <input
                              type="password"
                              value={resetPwDraft[u.id] || ''}
                              onChange={(e) => setResetPwDraft((m) => ({ ...m, [u.id]: e.target.value }))}
                              placeholder="New pw..."
                              className="px-2 py-0.5 rounded bg-[#14192a] border border-[#28324e] text-[11px] text-white w-24"
                            />
                            <button
                              type="button"
                              disabled={(resetPwDraft[u.id] || '').length < 4}
                              onClick={async () => {
                                const pw = resetPwDraft[u.id] || ''
                                try {
                                  await api.updateUser(u.id, { password: pw })
                                  setResetPwDraft((m) => ({ ...m, [u.id]: '' }))
                                  pushToast('success', `Password updated for @${u.username}`)
                                } catch (err: any) {
                                  pushToast('error', err.message)
                                }
                              }}
                              className="px-2 py-0.5 rounded bg-cyan-500/20 hover:bg-cyan-500/35 text-cyan-200 border border-cyan-500/35 text-[10px] disabled:opacity-35 cursor-pointer"
                            >
                              Set Password
                            </button>
                            {u.role !== 'admin' && activeProjectId && (
                              <button
                                type="button"
                                onClick={async () => {
                                  if (shared) {
                                    await api.removeProjectShare(activeProjectId, u.id)
                                  } else {
                                    await api.upsertProjectShare(activeProjectId, u.id, 'co_director')
                                  }
                                  await refreshAccountPanel()
                                }}
                                title={activeProjName ? `Toggle sharing "${activeProjName}"` : 'Toggle project sharing'}
                                className={`px-2 py-0.5 rounded text-[10px] border cursor-pointer ${
                                  shared
                                    ? 'bg-emerald-500/20 text-emerald-200 border-emerald-500/40'
                                    : 'bg-violet-500/20 text-violet-200 border-violet-500/40'
                                }`}
                              >
                                {shared ? 'Shared (Co-Director) ×' : 'Share Active Project'}
                              </button>
                            )}
                          </div>
                        </div>
                      )
                    })}
                  </div>

                  <div className="pt-2 border-t border-[#232c47] space-y-2">
                    <div className="flex items-center justify-between gap-2 flex-wrap">
                      <div className="font-semibold text-amber-200 text-[11px]">
                        Developer Feedback Queue ({bugReports.filter((b) => b.status === 'open').length} open /{' '}
                        {bugReports.length} total)
                      </div>
                      {bugReports.length > 0 && (
                        <button
                          type="button"
                          onClick={async () => {
                            const openItems = bugReports.filter((b) => b.status !== 'resolved' && b.status !== 'dismissed')
                            const lines = [
                              `# Videepo Developer Feedback Digest (${openItems.length} open)`,
                              ...openItems.map(
                                (b) =>
                                  `- [${String(b.category || 'bug').toUpperCase()}] (${b.scope === 'chunk' ? `Chunk #${b.chunk_index}` : 'App'}${b.project_name ? ` · ${b.project_name}` : ''}) by ${b.author_name || b.author_user_id}: ${b.note}`,
                              ),
                            ]
                            await navigator.clipboard.writeText(lines.join('\n')).catch(() => {})
                            pushToast('success', `Copied ${openItems.length} open feedback items to clipboard`)
                          }}
                          className="px-2 py-0.5 rounded bg-amber-500/20 hover:bg-amber-500/35 text-amber-200 border border-amber-500/40 text-[10px] cursor-pointer"
                        >
                          Copy Open Digest
                        </button>
                      )}
                    </div>
                    {bugReports.length === 0 ? (
                      <div className="text-[11px] text-slate-400">
                        No feedback or bug reports submitted yet. Users can submit anytime from the top bar Feedback button.
                      </div>
                    ) : (
                      <div className="space-y-1.5 max-h-64 overflow-y-auto pr-1">
                        {bugReports.map((br) => (
                          <div
                            key={br.id}
                            className="flex items-start justify-between gap-2 p-2 rounded bg-[#0d111e] border border-[#232c47] text-[11px]"
                          >
                            <div className="space-y-0.5 min-w-0">
                              <div className="flex items-center gap-1.5 flex-wrap">
                                <span className="px-1.5 py-0.2 rounded bg-amber-500/20 text-amber-200 text-[9px] uppercase font-semibold">
                                  {br.category}
                                </span>
                                <span className="px-1 py-0.2 rounded bg-slate-700/60 text-slate-300 text-[9px] uppercase">
                                  {br.scope === 'chunk' ? `Chunk #${br.chunk_index ?? '?'}` : 'App'}
                                </span>
                                {br.project_name && (
                                  <span className="text-[10px] text-cyan-300 truncate max-w-[140px]">
                                    {br.project_name}
                                  </span>
                                )}
                                <span className="text-slate-400">by {br.author_name || br.author_user_id}</span>
                                <span
                                  className={`text-[9px] px-1 rounded ${
                                    br.status === 'resolved'
                                      ? 'bg-emerald-500/20 text-emerald-300'
                                      : br.status === 'in_progress'
                                        ? 'bg-cyan-500/20 text-cyan-300'
                                        : 'bg-rose-500/20 text-rose-300'
                                  }`}
                                >
                                  {br.status}
                                </span>
                              </div>
                              <div className="text-slate-200 whitespace-pre-wrap">{br.note}</div>
                              {br.resolution_note && (
                                <div className="text-[10px] text-emerald-300">Note: {br.resolution_note}</div>
                              )}
                            </div>
                            {br.status !== 'resolved' && (
                              <div className="flex items-center gap-1 shrink-0">
                                {br.status !== 'in_progress' && (
                                  <button
                                    type="button"
                                    onClick={async () => {
                                      await api.patchBugReport(br.id, { status: 'in_progress' })
                                      await refreshAccountPanel()
                                    }}
                                    className="px-2 py-0.5 rounded bg-cyan-600/25 hover:bg-cyan-600/40 text-cyan-200 border border-cyan-500/35 text-[10px] cursor-pointer"
                                  >
                                    Triage
                                  </button>
                                )}
                                <button
                                  type="button"
                                  onClick={async () => {
                                    await api.patchBugReport(br.id, { status: 'resolved' })
                                    await refreshAccountPanel()
                                  }}
                                  className="px-2 py-0.5 rounded bg-emerald-600/25 hover:bg-emerald-600/40 text-emerald-200 border border-emerald-500/35 text-[10px] cursor-pointer"
                                >
                                  Resolve
                                </button>
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="px-5 py-3 border-t border-[#232b45] bg-[#0c101b] flex items-center justify-between gap-3">
          <div className="text-[11px] text-slate-400 flex items-center gap-1.5">
            {strictLocalOnly ? (
              <>
                <ShieldAlert className="w-3.5 h-3.5 text-amber-400" />
                <span>Strict Local-Only Mode will block all external Frontier network calls.</span>
              </>
            ) : (
              <>
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                <span>Changes take effect immediately across Sheet Studio, Swimlanes & Dojo.</span>
              </>
            )}
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="px-3.5 py-1.5 rounded-lg bg-[#181e31] hover:bg-[#232b45] text-xs text-slate-300 cursor-pointer"
            >
              Close
            </button>
            <button
              type="button"
              disabled={saving}
              onClick={handleSave}
              className="px-4 py-1.5 rounded-lg bg-violet-600 hover:bg-violet-500 text-xs font-semibold text-white flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
              Save Settings
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
