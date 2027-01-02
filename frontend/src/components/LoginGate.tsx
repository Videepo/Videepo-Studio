import { useState } from 'react'
import { Film, Loader2, Lock } from 'lucide-react'
import { api } from '../api/client'

export function LoginGate({ onLoggedIn }: { onLoggedIn: () => void }) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setBusy(true)
    setErr(null)
    try {
      await api.login(username.trim(), password)
      onLoggedIn()
    } catch (ex: any) {
      setErr(ex.message || 'Invalid username or password')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="h-screen w-screen bg-[#0c0e16] text-slate-100 flex items-center justify-center p-6 studio-dot-grid">
      <form
        onSubmit={handleSubmit}
        className="w-full max-w-sm rounded-2xl bg-[#131726] border border-[#28314f] p-6 shadow-2xl space-y-4"
      >
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-violet-500 via-fuchsia-500 to-cyan-400 flex items-center justify-center">
            <Film className="w-5 h-5 text-white" />
          </div>
          <div>
            <h1 className="text-base font-semibold text-white">Videepo Studio</h1>
            <p className="text-[11px] text-slate-400">Private LAN Sign-In</p>
          </div>
        </div>

        {err && (
          <div className="p-2.5 rounded-lg bg-rose-500/15 border border-rose-500/40 text-xs text-rose-200">
            {err}
          </div>
        )}

        <div className="space-y-2.5">
          <div>
            <label className="block text-[11px] text-slate-300 mb-1">Username</label>
            <input
              autoFocus
              required
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder="username"
              className="w-full px-3 py-2 rounded-lg bg-[#0b0e18] border border-[#2a3352] text-sm text-white focus:outline-none focus:border-violet-400"
            />
          </div>
          <div>
            <label className="block text-[11px] text-slate-300 mb-1">Password</label>
            <input
              required
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••••"
              className="w-full px-3 py-2 rounded-lg bg-[#0b0e18] border border-[#2a3352] text-sm text-white focus:outline-none focus:border-violet-400"
            />
          </div>
        </div>

        <button
          type="submit"
          disabled={busy}
          className="w-full py-2 rounded-lg bg-violet-600 hover:bg-violet-500 disabled:opacity-50 text-white text-sm font-medium flex items-center justify-center gap-2 cursor-pointer"
        >
          {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <Lock className="w-4 h-4" />}
          {busy ? 'Signing in...' : 'Sign In'}
        </button>
      </form>
    </div>
  )
}
