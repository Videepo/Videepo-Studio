import { useRef, useState } from 'react'
import { Crosshair, Plus } from 'lucide-react'
import type { SightingSibling } from '../../types/videepo'

export const BBOX_PALETTE = [
  { border: '#f59e0b', bg: 'rgba(245, 158, 11, 0.16)', pillBg: '#f59e0b', pillText: '#090b12', badge: 'bg-amber-500 text-black' },
  { border: '#22d3ee', bg: 'rgba(34, 211, 238, 0.16)', pillBg: '#22d3ee', pillText: '#090b12', badge: 'bg-cyan-400 text-black' },
  { border: '#e879f9', bg: 'rgba(232, 121, 249, 0.16)', pillBg: '#e879f9', pillText: '#090b12', badge: 'bg-fuchsia-400 text-black' },
  { border: '#34d399', bg: 'rgba(52, 211, 153, 0.16)', pillBg: '#34d399', pillText: '#090b12', badge: 'bg-emerald-400 text-black' },
  { border: '#fb7185', bg: 'rgba(251, 113, 133, 0.16)', pillBg: '#fb7185', pillText: '#090b12', badge: 'bg-rose-400 text-black' },
]

export function getBBoxColor(index: number) {
  return BBOX_PALETTE[index % BBOX_PALETTE.length]
}

interface SightingBBoxStageProps {
  imageUrl: string
  siblings: SightingSibling[]
  activeSightingId: string | null
  drawMode?: 'none' | 'redraw_active' | 'add_new'
  draftBox?: [number, number, number, number] | null
  maxHeightClass?: string
  onSelectSighting?: (sightingId: string) => void
  onBoxDrawn?: (bbox: [number, number, number, number]) => void
  onCancelDraw?: () => void
}

export function SightingBBoxStage({
  imageUrl,
  siblings,
  activeSightingId,
  drawMode = 'none',
  draftBox = null,
  maxHeightClass = 'max-h-[380px]',
  onSelectSighting,
  onBoxDrawn,
  onCancelDraw,
}: SightingBBoxStageProps) {
  const imgRef = useRef<HTMLImageElement | null>(null)
  const [dragStart, setDragStart] = useState<[number, number] | null>(null)
  const [dragCurrent, setDragCurrent] = useState<[number, number] | null>(null)

  const toNormCoords = (clientX: number, clientY: number): [number, number] | null => {
    const el = imgRef.current
    if (!el) return null
    const rect = el.getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0) return null
    const nx = Math.max(0, Math.min(1000, Math.round(((clientX - rect.left) / rect.width) * 1000)))
    const ny = Math.max(0, Math.min(1000, Math.round(((clientY - rect.top) / rect.height) * 1000)))
    return [nx, ny]
  }

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (drawMode === 'none') return
    e.preventDefault()
    const pt = toNormCoords(e.clientX, e.clientY)
    if (!pt) return
    e.currentTarget.setPointerCapture(e.pointerId)
    setDragStart(pt)
    setDragCurrent(pt)
  }

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragStart) return
    const pt = toNormCoords(e.clientX, e.clientY)
    if (pt) setDragCurrent(pt)
  }

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragStart) return
    const end = toNormCoords(e.clientX, e.clientY) || dragCurrent || dragStart
    try {
      e.currentTarget.releasePointerCapture(e.pointerId)
    } catch {
      // ignore
    }
    const x1 = Math.min(dragStart[0], end[0])
    const y1 = Math.min(dragStart[1], end[1])
    const x2 = Math.max(dragStart[0], end[0])
    const y2 = Math.max(dragStart[1], end[1])
    setDragStart(null)
    setDragCurrent(null)
    if (x2 - x1 >= 20 && y2 - y1 >= 20) {
      onBoxDrawn?.([x1, y1, x2, y2])
    }
  }

  const liveDragBox: [number, number, number, number] | null =
    dragStart && dragCurrent
      ? [
          Math.min(dragStart[0], dragCurrent[0]),
          Math.min(dragStart[1], dragCurrent[1]),
          Math.max(dragStart[0], dragCurrent[0]),
          Math.max(dragStart[1], dragCurrent[1]),
        ]
      : null

  const activeSib = siblings.find((s) => s.id === activeSightingId) || null
  const activeMissingBox = Boolean(activeSib && !activeSib.bbox)

  return (
    <div className="space-y-1.5 select-none">
      {/* Draw mode instructional banner placed ABOVE the image so all 4 edges (0..1000) stay 100% unobstructed */}
      {drawMode !== 'none' && (
        <div className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg bg-cyan-950/90 border border-cyan-400/60 text-[10px] text-cyan-100">
          <span className="flex items-center gap-1.5 font-medium">
            {drawMode === 'add_new' ? <Plus className="w-3.5 h-3.5 text-cyan-300 shrink-0" /> : <Crosshair className="w-3.5 h-3.5 text-cyan-300 shrink-0" />}
            {drawMode === 'add_new'
              ? 'Click and drag anywhere across the full frame (even from the outer border) to box a character'
              : 'Click and drag anywhere across the full frame (even from the outer border) to redraw the box'}
          </span>
          {onCancelDraw && (
            <button
              type="button"
              onClick={onCancelDraw}
              className="px-2 py-0.5 rounded bg-black/40 hover:bg-black/70 text-cyan-200 border border-cyan-400/40 cursor-pointer shrink-0"
            >
              Cancel
            </button>
          )}
        </div>
      )}

      {/* Outer stage receives pointer events too (clamped to exact img rect) so dragging right to edges 0..1000 is effortless */}
      <div
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        className={`relative w-full rounded-xl bg-black border border-[#2a3354] p-2 flex items-center justify-center ${
          drawMode !== 'none' ? 'cursor-crosshair touch-none border-cyan-400/60' : ''
        }`}
      >
        {/* Wrapper shrinks tightly to the full unclipped rendered img so 0-1000 percentage boxes align pixel-perfectly */}
        <div className="relative inline-block leading-none">
          <img
            ref={imgRef}
            src={imageUrl}
            alt="Episode keyframe"
            draggable={false}
            className={`block max-w-full ${maxHeightClass} w-auto h-auto pointer-events-none rounded-sm`}
          />

          {/* Existing bounding boxes */}
          {siblings.map((sib, idx) => {
            if (!sib.bbox) return null
            const [x1, y1, x2, y2] = sib.bbox
            const isActive = sib.id === activeSightingId
            const color = getBBoxColor(idx)
            const isConfirmed = sib.triage_status === 'confirmed'
            const displayLabel =
              sib.resolved_character_name
                ? `${sib.resolved_character_name} (${sib.resolved_form_name || ''})`
                : sib.predicted_character_name
                  ? `${sib.predicted_character_name}? · ${Math.round(sib.confidence * 100)}%`
                  : sib.label

            return (
              <div
                key={sib.id}
                onClick={(e) => {
                  if (drawMode !== 'none') return
                  e.stopPropagation()
                  onSelectSighting?.(sib.id)
                }}
                style={{
                  left: `${x1 / 10}%`,
                  top: `${y1 / 10}%`,
                  width: `${(x2 - x1) / 10}%`,
                  height: `${(y2 - y1) / 10}%`,
                  borderColor: color.border,
                  backgroundColor: isActive ? color.bg : 'transparent',
                  boxShadow: isActive ? `0 0 0 2px rgba(0,0,0,0.7), 0 0 18px ${color.border}66` : 'none',
                }}
                className={`absolute rounded-sm transition-all ${
                  isActive
                    ? 'border-2 z-20'
                    : 'border border-dashed opacity-70 hover:opacity-100 z-10'
                } ${drawMode === 'none' && onSelectSighting ? 'cursor-pointer' : 'pointer-events-none'}`}
              >
                <div
                  style={{
                    backgroundColor: isActive ? color.pillBg : 'rgba(10, 14, 24, 0.88)',
                    color: isActive ? color.pillText : color.border,
                    borderColor: color.border,
                  }}
                  className={`absolute -top-5 left-0 max-w-[200px] truncate px-1.5 py-0.5 rounded text-[9px] font-bold leading-none border whitespace-nowrap ${
                    y1 < 90 ? 'top-0.5 left-0.5' : ''
                  }`}
                >
                  [{idx + 1}] {isConfirmed ? '✓ ' : ''}
                  {displayLabel}
                </div>
              </div>
            )
          })}

          {/* Active draft or live drag rectangle */}
          {(liveDragBox || draftBox) && (() => {
            const [x1, y1, x2, y2] = liveDragBox || draftBox!
            return (
              <div
                style={{
                  left: `${x1 / 10}%`,
                  top: `${y1 / 10}%`,
                  width: `${(x2 - x1) / 10}%`,
                  height: `${(y2 - y1) / 10}%`,
                }}
                className="absolute z-30 border-2 border-cyan-300 bg-cyan-400/20 rounded-sm pointer-events-none shadow-[0_0_16px_rgba(34,211,238,0.55)]"
              >
                <span className="absolute -top-5 left-0 px-1.5 py-0.5 rounded bg-cyan-300 text-black text-[9px] font-bold leading-none whitespace-nowrap">
                  {drawMode === 'add_new' ? 'New Character Box' : 'Updated Box'}
                </span>
              </div>
            )
          })()}
        </div>

        {/* Missing bbox guidance */}
        {drawMode === 'none' && activeMissingBox && (
          <div className="absolute bottom-2 left-2 right-2 z-20 px-2.5 py-1 rounded-md bg-black/80 border border-amber-500/40 text-[10px] text-amber-200 text-center">
            No spatial box yet for this sighting — click <span className="font-semibold">Draw Box</span> or use{' '}
            <span className="font-semibold">Locate Boxes (Vision)</span> in the header to highlight the character.
          </div>
        )}
      </div>
    </div>
  )
}
