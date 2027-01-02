import { useEffect, useState } from 'react'
import { ChevronLeft, ChevronRight, Eye, Star, X } from 'lucide-react'
import { api, mediaUrl } from '../../api/client'
import { formatTimecode, useVideepoStore } from '../../store/useVideepoStore'

export function KeyframeLightboxModal() {
  const lightbox = useVideepoStore((s) => s.keyframeLightbox)
  const chunks = useVideepoStore((s) => s.chunks)
  const keyframeCacheBust = useVideepoStore((s) => s.keyframeCacheBust)
  const setKeyframeLightbox = useVideepoStore((s) => s.setKeyframeLightbox)
  const setInspector = useVideepoStore((s) => s.setInspector)
  const replaceChunk = useVideepoStore((s) => s.replaceChunk)
  const pushToast = useVideepoStore((s) => s.pushToast)

  const [peekSource, setPeekSource] = useState(false)

  const currentIdx = lightbox ? chunks.findIndex((c) => c.chunk_index === lightbox.chunkIndex) : -1
  const chunk = currentIdx >= 0 ? chunks[currentIdx] : null

  const step = (delta: number) => {
    if (!lightbox || currentIdx < 0) return
    const nextIdx = currentIdx + delta
    if (nextIdx < 0 || nextIdx >= chunks.length) return
    const nextChunk = chunks[nextIdx]
    setKeyframeLightbox({ chunkIndex: nextChunk.chunk_index, lane: lightbox.lane })
    setInspector(
      lightbox.lane === 'source'
        ? { kind: 'source_chunk', chunkId: nextChunk.id }
        : { kind: 'output_chunk', chunkId: nextChunk.id, tab: 'keyframe' },
    )
  }

  useEffect(() => {
    if (!lightbox) return
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setKeyframeLightbox(null)
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault()
        step(-1)
      } else if (e.key === 'ArrowRight') {
        e.preventDefault()
        step(1)
      } else if (e.code === 'Space' && lightbox.lane === 'styled') {
        e.preventDefault()
        setPeekSource(true)
      }
    }
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space') setPeekSource(false)
    }
    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('keyup', onKeyUp)
    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('keyup', onKeyUp)
    }
  }, [lightbox, currentIdx, chunks])

  if (!lightbox || !chunk) return null

  const activeTake = chunk.keyframe_takes.find((t) => t.is_active) || chunk.keyframe_takes[0] || null
  const showStyled = lightbox.lane === 'styled' && activeTake && !peekSource
  const imgSrc = showStyled
    ? mediaUrl.keyframeTake(activeTake.id)
    : mediaUrl.chunkKeyframe(chunk.id, keyframeCacheBust[chunk.id])

  const handleToggleFav = async () => {
    if (!activeTake) return
    try {
      const updated = await api.patchKeyframeTake(activeTake.id, { is_favorite: !activeTake.is_favorite })
      replaceChunk(updated)
    } catch (err: any) {
      pushToast('error', err.message)
    }
  }

  return (
    <div
      className="fixed inset-0 z-50 bg-black/85 backdrop-blur-md flex flex-col items-center justify-center p-6"
      onClick={() => setKeyframeLightbox(null)}
    >
      <div
        className="w-full max-w-5xl bg-[#121521] border border-[#2a314c] rounded-xl shadow-2xl overflow-hidden flex flex-col"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="px-4 py-3 border-b border-[#23283d] flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <span className="font-mono text-xs px-2 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30">
              Chunk #{String(chunk.chunk_index).padStart(4, '0')}
            </span>
            <span className="text-xs text-slate-300">
              Scene {chunk.scene_index} · {formatTimecode(chunk.start_sec)} – {formatTimecode(chunk.end_sec)}
            </span>
            <span className="text-xs text-slate-400">
              ({currentIdx + 1} / {chunks.length})
            </span>
          </div>

          <div className="flex items-center gap-2">
            {/* Switch Lane View */}
            <div className="flex rounded-md overflow-hidden border border-[#2b324e] text-xs">
              <button
                onClick={() => setKeyframeLightbox({ chunkIndex: chunk.chunk_index, lane: 'source' })}
                className={`px-2.5 py-1 cursor-pointer ${
                  lightbox.lane === 'source' ? 'bg-amber-500/20 text-amber-200' : 'bg-[#171b2a] text-slate-400'
                }`}
              >
                Source Keyframe
              </button>
              <button
                onClick={() => setKeyframeLightbox({ chunkIndex: chunk.chunk_index, lane: 'styled' })}
                className={`px-2.5 py-1 cursor-pointer ${
                  lightbox.lane === 'styled' ? 'bg-violet-500/20 text-violet-200' : 'bg-[#171b2a] text-slate-400'
                }`}
              >
                Stylized {activeTake ? `(v${activeTake.version})` : '(None)'}
              </button>
            </div>

            {lightbox.lane === 'styled' && activeTake && (
              <>
                <button
                  onMouseDown={() => setPeekSource(true)}
                  onMouseUp={() => setPeekSource(false)}
                  onMouseLeave={() => setPeekSource(false)}
                  className="px-2.5 py-1 rounded-md text-xs bg-[#1c2134] hover:bg-[#252c44] text-slate-200 border border-[#303957] flex items-center gap-1 cursor-pointer"
                  title="Hold Space to compare with original source keyframe"
                >
                  <Eye className="w-3.5 h-3.5" />
                  Hold: Original
                </button>
                <button
                  onClick={handleToggleFav}
                  className={`p-1.5 rounded-md border cursor-pointer ${
                    activeTake.is_favorite
                      ? 'bg-amber-500/20 border-amber-500/40 text-amber-300'
                      : 'bg-[#1c2134] border-[#303957] text-slate-400 hover:text-amber-300'
                  }`}
                  title="Favorite this keyframe take"
                >
                  <Star className={`w-4 h-4 ${activeTake.is_favorite ? 'fill-current' : ''}`} />
                </button>
              </>
            )}

            <button
              onClick={() => setKeyframeLightbox(null)}
              className="p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-[#22283f] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Main Image Stage with Left / Right Arrows */}
        <div className="relative bg-black flex items-center justify-center min-h-[55vh] max-h-[72vh] select-none">
          <button
            onClick={() => step(-1)}
            disabled={currentIdx <= 0}
            className="absolute left-3 z-10 p-2.5 rounded-full bg-black/65 hover:bg-black/90 text-white border border-white/15 disabled:opacity-25 cursor-pointer"
            title="Previous Keyframe (←)"
          >
            <ChevronLeft className="w-6 h-6" />
          </button>

          <img
            src={imgSrc}
            alt={`Chunk ${chunk.chunk_index} keyframe`}
            className="max-h-[70vh] max-w-full object-contain"
          />

          <div className="absolute bottom-3 left-1/2 -translate-x-1/2 px-3 py-1 rounded-full bg-black/75 border border-white/15 text-[11px] text-slate-200">
            {peekSource
              ? 'Comparing: Source Keyframe'
              : showStyled && activeTake
                ? `Stylized v${activeTake.version} · ${activeTake.model_id}`
                : lightbox.lane === 'styled'
                  ? 'No stylized take yet (showing Source Keyframe)'
                  : `Source Keyframe · Frame offset #${chunk.keyframe_frame_offset}`}
          </div>

          <button
            onClick={() => step(1)}
            disabled={currentIdx >= chunks.length - 1}
            className="absolute right-3 z-10 p-2.5 rounded-full bg-black/65 hover:bg-black/90 text-white border border-white/15 disabled:opacity-25 cursor-pointer"
            title="Next Keyframe (→)"
          >
            <ChevronRight className="w-6 h-6" />
          </button>
        </div>

        {/* Footer Hint */}
        <div className="px-4 py-2 bg-[#0e111b] border-t border-[#23283d] flex items-center justify-between text-[11px] text-slate-400">
          <span>Use ← / → arrow keys to step left & right through timeline keyframes</span>
          {lightbox.lane === 'styled' && <span>Hold Space to peek at Source Keyframe · Esc to close</span>}
        </div>
      </div>
    </div>
  )
}
