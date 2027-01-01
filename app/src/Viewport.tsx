import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { CSSProperties, KeyboardEvent, PointerEvent } from 'react'

type Vec3 = [number, number, number]
type ViewNode = { name: string; coordinates: number[] }
type ViewElement = {
  name: string
  type: string
  nodes: string[]
  render_edges?: number[][]
  render_faces?: number[][]
}
export type ViewportModel = { nodes: ViewNode[]; elements: ViewElement[] }
export type ViewportSelection = { kind: 'node' | 'element'; name: string }
export type ViewportProps = {
  model: ViewportModel
  displacements?: Record<string, number[]>
  scale?: number
  selected?: ViewportSelection | null
  onSelect?: (selection: ViewportSelection | null) => void
  onContextMenu?: (selection: ViewportSelection, clientX: number, clientY: number) => void
  showDeformed?: boolean
  showNodes?: boolean
  supports?: { node: string; dofs: boolean[] }[]
  loads?: { node: string; values: number[] }[]
}
type WorldEdge = { name: string; nodes: [string, string] }
type WorldFace = { name: string; nodes: string[] }
type Scene = {
  positions: Map<string, Vec3>
  deformed: Map<string, Vec3>
  geometry: { edges: WorldEdge[]; faces: WorldFace[] }
  unsupported: string[]
  missing: string[]
}
type Point = { x: number; y: number; d: number }
type ScreenEdge = { name: string; a: Point; b: Point }
type ScreenFace = { name: string; points: Point[]; depth: number }
type ScreenNode = { name: string; p: Point }
type HitGeometry = { nodes: ScreenNode[]; edges: ScreenEdge[]; faces: ScreenFace[] }
type Camera = { azimuth: number; elevation: number; zoom: number; panX: number; panY: number }

const ISO: Camera = { azimuth: Math.PI / 4, elevation: Math.atan(1 / Math.sqrt(2)), zoom: 1, panX: 0, panY: 0 }
const FRONT: Camera = { ...ISO, azimuth: 0, elevation: 0 }
const TOP: Camera = { ...ISO, azimuth: 0, elevation: Math.PI / 2 }
const SIDE: Camera = { ...ISO, azimuth: Math.PI / 2, elevation: 0 }
const COLORS = {
  background: '#101b27', grid: '#233548', line: '#8faeca',
  mesh: 'rgba(89, 145, 184, 0.15)', node: '#b8cde0',
  displaced: '#40d5c0', displacedFace: 'rgba(64, 213, 192, 0.13)',
  selected: '#ffba68', text: '#9eb8cf', support: '#c1a7ec', load: '#f68d89',
}
const viewportStyle: CSSProperties = {
  display: 'flex', flexDirection: 'column', minWidth: 0, minHeight: 0,
  position: 'relative', width: '100%', height: '100%', flex: '1 1 auto',
  border: '1px solid #31485b', borderRadius: 4, overflow: 'hidden',
  background: COLORS.background, color: '#d7e5f2',
  fontFamily: 'inherit',
}
const toolbarStyle: CSSProperties = {
  display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 5,
  minHeight: 38, padding: '5px 8px', background: '#1b2c3d', flex: '0 0 auto',
  borderBottom: '1px solid #344b60', fontSize: 12,
}
const buttonStyle: CSSProperties = {
  background: '#243a4d', color: '#d9e7f3', border: '1px solid #405b72',
  borderRadius: 3, padding: '4px 9px', cursor: 'pointer', fontSize: 12,
}

function vector(values: number[]): Vec3 | null {
  if ((values.length !== 2 && values.length !== 3) || !values.every(Number.isFinite)) return null
  return values.length === 2 ? [values[0], 0, values[1]] : [values[0], values[1], values[2]]
}

function faceIndices(element: ViewElement): number[][] {
  if (element.render_faces?.length) return element.render_faces
  // Only explicitly recognized OpenSees topologies. Unknown multi-node
  // elements must supply render_edges/render_faces; no invented diagonals.
  const type = element.type.toLowerCase()
  if (['stdbrick', 'bbarbrick', 'sspbrick'].includes(type) && element.nodes.length === 8) {
    return [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
  }
  if (['shellmitc4', 'shelldkgq', 'quad', 'sspquad', 'enhancedquad'].includes(type) && element.nodes.length === 4) return [[0, 1, 2, 3]]
  if (['tri31', 'shelldkgt'].includes(type) && element.nodes.length === 3) return [[0, 1, 2]]
  return []
}

function topologyValid(indices: number[], count: number, minimum: number) {
  return indices.length >= minimum && new Set(indices).size === indices.length &&
    indices.every(i => Number.isInteger(i) && i >= 0 && i < count)
}

/** Convert editor model to explicit primitive batches. Missing results are
 * deliberately absent rather than silently rendered as zero displacements. */
export function buildViewportScene(
  model: ViewportModel,
  displacements?: Record<string, number[]>,
  scale = 1,
): Scene {
  const positions = new Map<string, Vec3>()
  const deformed = new Map<string, Vec3>()
  const missing: string[] = []
  for (const node of model.nodes) {
    const p = vector(node.coordinates)
    if (!p) continue
    positions.set(node.name, p)
    if (displacements) {
      const raw = displacements[node.name]
      const u = Array.isArray(raw) && raw.length >= node.coordinates.length ? vector(raw.slice(0, node.coordinates.length)) : null
      if (u && Number.isFinite(scale)) deformed.set(node.name, [p[0] + scale * u[0], p[1] + scale * u[1], p[2] + scale * u[2]])
      else missing.push(node.name)
    }
  }
  const edges: WorldEdge[] = []
  const faces: WorldFace[] = []
  const unsupported: string[] = []
  for (const element of model.elements) {
    if (!element.nodes.every(name => positions.has(name))) {
      unsupported.push(element.name)
      continue
    }
    const polygons = faceIndices(element)
    let invalid = false
    const outlines = new Map<string, [number, number]>()
    const validPolygons: number[][] = []
    for (const polygon of polygons) {
      if (!topologyValid(polygon, element.nodes.length, 3)) { invalid = true; break }
      validPolygons.push(polygon)
      polygon.forEach((a, i) => {
        const b = polygon[(i + 1) % polygon.length]
        outlines.set(a < b ? `${a}:${b}` : `${b}:${a}`, [a, b])
      })
    }
    const elementEdges = element.render_edges?.length ? element.render_edges
      : outlines.size ? [...outlines.values()] : element.nodes.length === 2 ? [[0, 1]] : []
    if (invalid || elementEdges.some(edge => edge.length !== 2 || !topologyValid(edge, element.nodes.length, 2)) ||
        (!validPolygons.length && !elementEdges.length)) {
      unsupported.push(element.name)
      continue
    }
    validPolygons.forEach(poly => faces.push({ name: element.name, nodes: poly.map(i => element.nodes[i]) }))
    elementEdges.forEach(([a, b]) => edges.push({ name: element.name, nodes: [element.nodes[a], element.nodes[b]] }))
  }
  return { positions, deformed, geometry: { edges, faces }, unsupported, missing }
}

function modelBounds(positions: Map<string, Vec3>) {
  if (!positions.size) return { center: [0, 0, 0] as Vec3, span: 1 }
  const low: Vec3 = [Infinity, Infinity, Infinity]
  const high: Vec3 = [-Infinity, -Infinity, -Infinity]
  positions.forEach(p => {
    for (let i = 0; i < 3; i++) {
      low[i] = Math.min(low[i], p[i])
      high[i] = Math.max(high[i], p[i])
    }
  })
  return {
    center: low.map((n, i) => (n + high[i]) / 2) as Vec3,
    span: Math.hypot(...high.map((n, i) => n - low[i])) || 1,
  }
}

function cameraBasis(cam: Camera) {
  const ca = Math.cos(cam.azimuth), sa = Math.sin(cam.azimuth)
  const ce = Math.cos(cam.elevation), se = Math.sin(cam.elevation)
  return {
    right: [ca, sa, 0] as Vec3,
    up: [-sa * se, ca * se, ce] as Vec3,
    eye: [sa * ce, -ca * ce, se] as Vec3,
  }
}
function dot3(a: Vec3, b: Vec3) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
function projectScene(
  positions: Map<string, Vec3>, geometry: Scene['geometry'],
  camera: Camera, size: { width: number; height: number },
  bounds: ReturnType<typeof modelBounds>,
): HitGeometry {
  const basis = cameraBasis(camera)
  const pixelsPerUnit = Math.min(size.width, size.height) * 0.86 / bounds.span * camera.zoom
  const project = (p: Vec3): Point => {
    const rel: Vec3 = [p[0] - bounds.center[0], p[1] - bounds.center[1], p[2] - bounds.center[2]]
    return {
      x: size.width / 2 + camera.panX + pixelsPerUnit * dot3(rel, basis.right),
      y: size.height / 2 + camera.panY - pixelsPerUnit * dot3(rel, basis.up),
      d: dot3(rel, basis.eye),
    }
  }
  const map = new Map<string, Point>()
  positions.forEach((p, name) => map.set(name, project(p)))
  const nodes = [...map].map(([name, p]) => ({ name, p }))
  const edges: ScreenEdge[] = []
  for (const edge of geometry.edges) {
    const a = map.get(edge.nodes[0]), b = map.get(edge.nodes[1])
    if (a && b) edges.push({ name: edge.name, a, b })
  }
  const faces: ScreenFace[] = []
  for (const face of geometry.faces) {
    const points = face.nodes.map(name => map.get(name))
    if (points.every((p): p is Point => p !== undefined)) {
      faces.push({ name: face.name, points, depth: points.reduce((sum, p) => sum + p.d, 0) / points.length })
    }
  }
  faces.sort((a, b) => a.depth - b.depth)
  return { nodes, edges, faces }
}

function drawEdges(ctx: CanvasRenderingContext2D, edges: ScreenEdge[], color: string, width: number) {
  ctx.strokeStyle = color
  ctx.lineWidth = width
  ctx.beginPath()
  for (const { a, b } of edges) {
    ctx.moveTo(a.x, a.y)
    ctx.lineTo(b.x, b.y)
  }
  ctx.stroke()
}
function drawFaces(ctx: CanvasRenderingContext2D, faces: ScreenFace[], color: string) {
  ctx.fillStyle = color
  for (const face of faces) {
    ctx.beginPath()
    face.points.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y))
    ctx.closePath()
    ctx.fill()
  }
}
function drawNodes(ctx: CanvasRenderingContext2D, nodes: ScreenNode[], color: string, radius: number) {
  ctx.fillStyle = color
  ctx.beginPath()
  for (const { p } of nodes) {
    ctx.moveTo(p.x + radius, p.y)
    ctx.arc(p.x, p.y, radius, 0, Math.PI * 2)
  }
  ctx.fill()
}
function drawAxes(ctx: CanvasRenderingContext2D, cam: Camera, height: number) {
  const basis = cameraBasis(cam)
  const originX = 42, originY = height - 44, radius = 28
  const directions: { p: Vec3; color: string; name: string }[] = [
    { p: [1, 0, 0], color: '#fa7979', name: 'X' },
    { p: [0, 1, 0], color: '#85d99a', name: 'Y' },
    { p: [0, 0, 1], color: '#85b6fd', name: 'Z' },
  ]
  ctx.font = '11px system-ui, sans-serif'
  ctx.lineWidth = 1.7
  for (const { p, color, name } of directions) {
    const x = originX + radius * dot3(p, basis.right)
    const y = originY - radius * dot3(p, basis.up)
    ctx.strokeStyle = color; ctx.fillStyle = color
    ctx.beginPath(); ctx.moveTo(originX, originY); ctx.lineTo(x, y); ctx.stroke()
    ctx.fillText(name, x + 6, y - 5)
  }
}

function drawBoundaryConditions(
  ctx: CanvasRenderingContext2D,
  nodes: ScreenNode[],
  camera: Camera,
  is2D: boolean,
  supports: NonNullable<ViewportProps['supports']>,
  loads: NonNullable<ViewportProps['loads']>,
) {
  const screen = new Map(nodes.map(({ name, p }) => [name, p]))
  const basis = cameraBasis(camera)
  ctx.font = '10px system-ui, sans-serif'; ctx.lineWidth = 1.4
  const labels = is2D ? ['X', 'Z', 'R'] : ['X', 'Y', 'Z', 'RX', 'RY', 'RZ']
  for (const support of supports) {
    const p = screen.get(support.node)
    const restrained = labels.filter((_, i) => support.dofs[i])
    if (!p || !restrained.length) continue
    // A labelled restraint marker, not a claim about physical support hardware.
    ctx.strokeStyle = COLORS.support; ctx.fillStyle = COLORS.support
    ctx.beginPath(); ctx.moveTo(p.x, p.y + 4); ctx.lineTo(p.x - 7, p.y + 15)
    ctx.lineTo(p.x + 7, p.y + 15); ctx.closePath(); ctx.stroke()
    ctx.beginPath(); ctx.moveTo(p.x - 11, p.y + 17); ctx.lineTo(p.x + 11, p.y + 17); ctx.stroke()
    ctx.fillText(restrained.length === labels.length ? 'FIXED' : restrained.join(', '), p.x + 9, p.y + 17)
  }
  const ndm = is2D ? 2 : 3
  const magnitude = (values: number[]) => Math.hypot(...values.slice(0, ndm))
  const maxMagnitude = Math.max(0, ...loads.map(l => magnitude(l.values)))
  for (const load of loads) {
    const p = screen.get(load.node)
    if (!p || load.values.length < ndm || !load.values.every(Number.isFinite)) continue
    const v = vector(load.values.slice(0, ndm))
    if (!v) continue
    const mag = magnitude(load.values)
    const sx = dot3(v, basis.right), sy = -dot3(v, basis.up)
    const screenMag = Math.hypot(sx, sy)
    ctx.strokeStyle = COLORS.load; ctx.fillStyle = COLORS.load
    if (mag && screenMag / mag > 0.01) {
      // Length is relative to the largest case force, bounded for legibility.
      const length = 15 + 35 * Math.sqrt(mag / (maxMagnitude || 1))
      const ux = sx / screenMag, uy = sy / screenMag
      const tipX = p.x - ux * 3, tipY = p.y - uy * 3
      ctx.beginPath(); ctx.moveTo(p.x - ux * length, p.y - uy * length); ctx.lineTo(tipX, tipY); ctx.stroke()
      ctx.beginPath(); ctx.moveTo(tipX, tipY)
      ctx.lineTo(tipX - ux * 7 - uy * 4, tipY - uy * 7 + ux * 4)
      ctx.lineTo(tipX - ux * 7 + uy * 4, tipY - uy * 7 - ux * 4)
      ctx.closePath(); ctx.fill()
    } else if (mag) {
      // A force normal to the view is a dot (towards viewer) or cross (away).
      ctx.beginPath(); ctx.arc(p.x, p.y, 7, 0, 2 * Math.PI); ctx.stroke()
      if (dot3(v, basis.eye) > 0) {ctx.beginPath();ctx.arc(p.x,p.y,2,0,2*Math.PI);ctx.fill()}
      else {ctx.beginPath();ctx.moveTo(p.x-3,p.y-3);ctx.lineTo(p.x+3,p.y+3);ctx.moveTo(p.x-3,p.y+3);ctx.lineTo(p.x+3,p.y-3);ctx.stroke()}
    }
    const moments = load.values.slice(ndm)
    const momentLabels = is2D ? ['M'] : ['MX', 'MY', 'MZ']
    const annotation = moments.map((m, i) => m ? `${momentLabels[i] ?? 'M'} ${m > 0 ? '+' : ''}${m.toPrecision(3)}` : '').filter(Boolean).join(' · ')
    if (annotation) ctx.fillText(annotation, p.x + 10, p.y - 10)
  }
}

function distanceToSegment(x: number, y: number, a: Point, b: Point) {
  const dx = b.x - a.x, dy = b.y - a.y
  const t = Math.min(1, Math.max(0, ((x - a.x) * dx + (y - a.y) * dy) / (dx * dx + dy * dy || 1)))
  return { distance: Math.hypot(x - a.x - t * dx, y - a.y - t * dy), depth: a.d + (b.d - a.d) * t }
}
function pointInside(x: number, y: number, points: Point[]) {
  let inside = false
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const a = points[i], b = points[j]
    if ((a.y > y) !== (b.y > y) && x < (b.x - a.x) * (y - a.y) / (b.y - a.y) + a.x) inside = !inside
  }
  return inside
}

/** Screen-space picking: closest marker/line wins, depth breaks ties. Faces
 * are compared front-to-back after an explicit polygon hit test. */
function hitTest(geometry: HitGeometry[], x: number, y: number, includeNodes: boolean): ViewportSelection | null {
  let best: { hit: ViewportSelection; distance: number; depth: number } | null = null
  function candidate(hit: ViewportSelection, distance: number, depth: number) {
    if (distance > 7) return
    if (!best || distance < best.distance - 0.5 || (Math.abs(distance - best.distance) <= 0.5 && depth > best.depth)) {
      best = { hit, distance, depth }
    }
  }
  if (includeNodes) {
    for (const g of geometry) for (const { name, p } of g.nodes) {
      candidate({ kind: 'node', name }, Math.hypot(p.x - x, p.y - y), p.d)
    }
  }
  if (best) return (best as { hit: ViewportSelection }).hit
  for (const g of geometry) for (const { name, a, b } of g.edges) {
    const { distance, depth } = distanceToSegment(x, y, a, b)
    candidate({ kind: 'element', name }, distance, depth)
  }
  if (best) return (best as { hit: ViewportSelection }).hit
  for (const g of geometry) for (const face of g.faces) {
    if (pointInside(x, y, face.points)) candidate({ kind: 'element', name: face.name }, 0, face.depth)
  }
  return best ? (best as { hit: ViewportSelection }).hit : null
}

export default function Viewport({
  model, displacements, scale = 1, selected = null, onSelect, onContextMenu,
  showDeformed = true, showNodes = true, supports, loads,
}: ViewportProps) {
  const scene = useMemo(() => buildViewportScene(model, displacements, scale), [model, displacements, scale])
  const is2D = model.nodes.length > 0 && model.nodes.every(node => node.coordinates.length === 2)
  const bounds = useMemo(() => modelBounds(scene.positions), [scene.positions])
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const bodyRef = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ width: 1, height: 1 })
  const [camera, setCamera] = useState<Camera>(() => is2D ? FRONT : ISO)
  const [dragging, setDragging] = useState(false)
  const gesture = useRef<{ pointer: number; x: number; y: number; moved: boolean; pan: boolean } | null>(null)

  const fit = useCallback((view?: Camera) => {
    setCamera(previous => ({ ...(view ?? previous), zoom: 1, panX: 0, panY: 0 }))
  }, [])
  const zoom = useCallback((factor: number) => {
    setCamera(previous => ({ ...previous, zoom: Math.max(0.08, Math.min(previous.zoom * factor, 100)) }))
  }, [])

  useEffect(() => {
    const body = bodyRef.current
    if (!body) return
    const measure = () => {
      const { width, height } = body.getBoundingClientRect()
      setSize({ width: Math.max(1, width), height: Math.max(1, height) })
    }
    measure()
    const resize = new ResizeObserver(measure)
    resize.observe(body)
    return () => resize.disconnect()
  }, [])
  useEffect(() => { fit(is2D ? FRONT : ISO) }, [is2D, fit])

  const projected = useMemo(() => projectScene(scene.positions, scene.geometry, camera, size, bounds), [scene, camera, size, bounds])
  const projectedDisplaced = useMemo(
    () => showDeformed && displacements ? projectScene(scene.deformed, scene.geometry, camera, size, bounds) : null,
    [scene, showDeformed, displacements, camera, size, bounds],
  )

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ratio = Math.min(window.devicePixelRatio || 1, 2)
    canvas.width = Math.round(size.width * ratio)
    canvas.height = Math.round(size.height * ratio)
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
    ctx.fillStyle = COLORS.background
    ctx.fillRect(0, 0, size.width, size.height)
    // Subtle screen-space drafting guides (not a model coordinate grid).
    ctx.strokeStyle = COLORS.grid
    ctx.lineWidth = 0.5
    ctx.beginPath()
    for (let x = size.width / 2 % 32; x < size.width; x += 32) { ctx.moveTo(x, 0); ctx.lineTo(x, size.height) }
    for (let y = size.height / 2 % 32; y < size.height; y += 32) { ctx.moveTo(0, y); ctx.lineTo(size.width, y) }
    ctx.stroke()
    drawFaces(ctx, projected.faces, COLORS.mesh)
    drawEdges(ctx, projected.edges, COLORS.line, 1.6)
    if (showNodes) drawNodes(ctx, projected.nodes, COLORS.node, 2.4)
    if (projectedDisplaced) {
      drawFaces(ctx, projectedDisplaced.faces, COLORS.displacedFace)
      drawEdges(ctx, projectedDisplaced.edges, COLORS.displaced, 2.2)
      if (showNodes) drawNodes(ctx, projectedDisplaced.nodes, COLORS.displaced, 2.7)
    }
    if (selected) {
      for (const g of [projected, projectedDisplaced].filter(Boolean) as HitGeometry[]) {
        if (selected.kind === 'element') {
          drawFaces(ctx, g.faces.filter(face => face.name === selected.name), 'rgba(255,186,104,0.25)')
          drawEdges(ctx, g.edges.filter(edge => edge.name === selected.name), COLORS.selected, 3.4)
        } else {
          drawNodes(ctx, g.nodes.filter(node => node.name === selected.name), COLORS.selected, 5)
        }
      }
    }
    drawBoundaryConditions(ctx, projected.nodes, camera, is2D, supports ?? [], loads ?? [])
    drawAxes(ctx, camera, size.height)
    if (!scene.positions.size) {
      ctx.fillStyle = COLORS.text; ctx.font = '14px system-ui, sans-serif'; ctx.textAlign = 'center'
      ctx.fillText('Add nodes to begin modeling', size.width / 2, size.height / 2)
    }
  }, [size, projected, projectedDisplaced, showNodes, selected, camera, scene.positions, is2D, supports, loads])

  // Native listener keeps browser scrolling out of the viewport on wheel.
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    function wheel(event: WheelEvent) {
      event.preventDefault()
      zoom(Math.exp(-event.deltaY * 0.0015))
    }
    canvas.addEventListener('wheel', wheel, { passive: false })
    return () => canvas.removeEventListener('wheel', wheel)
  }, [zoom])

  function pointerDown(event: PointerEvent<HTMLCanvasElement>) {
    if (event.button === 2) return // Right-click is reserved for the object context menu.
    event.currentTarget.setPointerCapture(event.pointerId)
    gesture.current = { pointer: event.pointerId, x: event.clientX, y: event.clientY, moved: false, pan: event.shiftKey || event.button !== 0 }
  }
  function pointerMove(event: PointerEvent<HTMLCanvasElement>) {
    const state = gesture.current
    if (!state || state.pointer !== event.pointerId) return
    const dx = event.clientX - state.x, dy = event.clientY - state.y
    if (!state.moved && Math.hypot(dx, dy) < 3) return
    state.x = event.clientX; state.y = event.clientY; state.moved = true
    setDragging(true)
    setCamera(prev => state.pan
      ? { ...prev, panX: prev.panX + dx, panY: prev.panY + dy }
      : { ...prev, azimuth: prev.azimuth - dx * 0.009, elevation: Math.max(-Math.PI / 2, Math.min(Math.PI / 2, prev.elevation + dy * 0.009)) })
  }
  function pointerUp(event: PointerEvent<HTMLCanvasElement>) {
    const state = gesture.current
    if (state && !state.moved && !state.pan) {
      const rect = event.currentTarget.getBoundingClientRect()
      const layers = projectedDisplaced ? [projectedDisplaced, projected] : [projected]
      onSelect?.(hitTest(layers, event.clientX - rect.left, event.clientY - rect.top, showNodes))
    }
    gesture.current = null; setDragging(false)
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
  }
  function keyDown(event: KeyboardEvent<HTMLCanvasElement>) {
    const offset: Record<string, [number, number]> = { ArrowLeft: [-20, 0], ArrowRight: [20, 0], ArrowUp: [0, -20], ArrowDown: [0, 20] }
    if (event.key === 'Escape') onSelect?.(null)
    else if (event.key === '+' || event.key === '=') zoom(1.15)
    else if (event.key === '-') zoom(1 / 1.15)
    else if (event.key.toLowerCase() === 'f') fit()
    else if (offset[event.key]) {
      const [dx, dy] = offset[event.key]
      setCamera(c => ({ ...c, panX: c.panX + dx, panY: c.panY + dy }))
    } else return
    event.preventDefault()
  }
  const missingResults = showDeformed && !!displacements && scene.missing.length > 0
  return (
    <section aria-label="Model viewport" style={viewportStyle}>
      <div style={toolbarStyle} role="toolbar" aria-label="Viewport camera">
        <span style={{ fontWeight: 600, marginRight: 3 }}>MODEL VIEW</span>
        <button type="button" title="Fit model (F)" style={buttonStyle} onClick={() => fit()}>Fit</button>
        <button type="button" title="Isometric view" style={buttonStyle} onClick={() => fit(ISO)}>ISO</button>
        <button type="button" title="Plan (XY)" style={buttonStyle} onClick={() => fit(TOP)}>XY</button>
        <button type="button" title="Front elevation (XZ)" style={buttonStyle} onClick={() => fit(FRONT)}>XZ</button>
        <button type="button" title="Side elevation (YZ)" style={buttonStyle} onClick={() => fit(SIDE)}>YZ</button>
        <button type="button" title="Zoom in" style={buttonStyle} onClick={() => zoom(1.2)}>+</button>
        <button type="button" title="Zoom out" style={buttonStyle} onClick={() => zoom(1 / 1.2)}>−</button>
        <span style={{ marginLeft: 'auto', fontSize: 11, color: '#a7bed3' }}>ORTHOGRAPHIC</span>
      </div>
      <div ref={bodyRef} style={{ flex: '1 1 auto', minHeight: 160, height: '100%', position: 'relative', overflow: 'hidden' }}>
        <canvas
          ref={canvasRef} aria-label="Interactive structural model"
          tabIndex={0} style={{ display: 'block', width: '100%', height: '100%', touchAction: 'none', cursor: dragging ? 'grabbing' : 'crosshair' }}
          onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={pointerUp}
          onPointerCancel={() => { gesture.current = null; setDragging(false) }}
          onContextMenu={event => {
            const rect = event.currentTarget.getBoundingClientRect()
            const layers = projectedDisplaced ? [projectedDisplaced, projected] : [projected]
            const hit = hitTest(layers, event.clientX - rect.left, event.clientY - rect.top, showNodes)
            if (!hit || !onContextMenu) return
            event.preventDefault()
            onSelect?.(hit)
            onContextMenu(hit, event.clientX, event.clientY)
          }} onKeyDown={keyDown}
        />
        <div style={{ position: 'absolute', left: 10, top: 10, pointerEvents: 'none', color: '#aabed0', fontSize: 11, lineHeight: 1.6 }}>
          <div><span style={{ color: COLORS.line }}>●</span> Undeformed</div>
          {!!projectedDisplaced && <div><span style={{ color: COLORS.displaced }}>●</span> Deformed ×{scale}</div>}
          {!!supports?.length && <div><span style={{ color: COLORS.support }}>△</span> Restraints</div>}
          {!!loads?.length && <div><span style={{ color: COLORS.load }}>→</span> Applied forces (normalized)</div>}
          {selected && <div style={{ color: COLORS.selected }}>Selected {selected.kind}: {selected.name}</div>}
          {missingResults && <div role="status" style={{ color: '#ffbd71' }}>{scene.missing.length} node(s) lack results; incomplete deformed elements omitted.</div>}
          {!!scene.unsupported.length && <div role="status" style={{ color: '#ffbd71' }}>{scene.unsupported.length} element(s) missing valid render topology.</div>}
        </div>
      </div>
      <div style={{ ...toolbarStyle, minHeight: 23, fontSize: 11, borderTop: '1px solid #344b60', borderBottom: 0, justifyContent: 'space-between' }}>
        <span>{model.nodes.length} nodes · {model.elements.length} elements · {scene.geometry.edges.length} edges</span>
        <span>Drag orbit · Shift-drag pan · Scroll zoom · Click select</span>
      </div>
    </section>
  )
}
