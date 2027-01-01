import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import type { ReferenceGrid } from "./model"
import type { CSSProperties, KeyboardEvent, PointerEvent } from 'react'
import { drawCandidates, planeGridLines, isOnWorkPlane, planarDistance, planeToScreen, planeToWorld, pointAtLength, resolveWorkPlane, screenToPlane, snapPlanePoint, worldToPlane } from './drawing'
import type { DrawPoint, DrawSettings, PlaneTransform, SnapResult, WorkPlane } from './drawing'
export type { DrawPoint, DrawSettings, WorkPlaneName } from './drawing'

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
  referenceGrids?: ReferenceGrid[]
  displacements?: Record<string, number[]>
  scale?: number
  selected?: ViewportSelection | null
  onSelect?: (selection: ViewportSelection | null) => void
  onContextMenu?: (selection: ViewportSelection, clientX: number, clientY: number) => void
  showDeformed?: boolean
  showNodes?: boolean
  supports?: { node: string; dofs: boolean[] }[]
  loads?: { node: string; values: number[] }[]
  draw?: DrawSettings
  onDrawNode?: (point: DrawPoint) => void
  onDrawMember?: (start: DrawPoint, end: DrawPoint) => void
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
const cameraForWorkPlane = (plane: WorkPlane): Camera => plane.name === 'XY' ? TOP : plane.name === 'YZ' ? SIDE : FRONT
const planeDescription = (plane: WorkPlane): string => plane.dimension === 2 ? 'XZ (2D)' : `${plane.name} · ${'XYZ'[plane.normal!]}=${plane.offset}`
const describeCoordinates = (coordinates: number[]) => coordinates.map((value, i) =>
  `${(coordinates.length === 2 ? 'XZ' : 'XYZ')[i]} ${value.toPrecision(6)}`).join(' · ')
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

function workPlaneBounds(model: ViewportModel, plane: WorkPlane, spacing?: number, grids?: ReferenceGrid[]) {
  let low = [Infinity, Infinity], high = [-Infinity, -Infinity]
  for (const node of model.nodes) {
    if (node.coordinates.length !== plane.dimension || !node.coordinates.every(Number.isFinite)) continue
    const p = worldToPlane(node.coordinates, plane)
    low = low.map((value, i) => Math.min(value, p[i]))
    high = high.map((value, i) => Math.max(value, p[i]))
  }
  planeGridLines(plane, grids).forEach((lines, i) => lines.forEach(line => { low[i]=Math.min(low[i],line.coordinate); high[i]=Math.max(high[i],line.coordinate) }))
  if (low.some(Number.isFinite)) {
    low = low.map(value => Number.isFinite(value) ? value : 0)
    high = high.map(value => Number.isFinite(value) ? value : 0)
  }
  const hasNodes = low.every(Number.isFinite) && high.every(Number.isFinite)
  const localCenter = hasNodes ? low.map((value, i) => value / 2 + high[i] / 2) : [0, 0]
  const world = planeToWorld(localCenter, plane)
  const center: Vec3 = plane.dimension === 2 ? [world[0], 0, world[1]] : [world[0], world[1], world[2]]
  const grid = spacing && Number.isFinite(spacing) && spacing > 0 ? spacing : 1
  const span = hasNodes ? Math.hypot(high[0] - low[0], high[1] - low[1]) : 0
  return { center, span: Math.max(span, 6 * grid) }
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

function drawModelGrid(
  ctx: CanvasRenderingContext2D, transform: PlaneTransform,
  size: { width: number; height: number }, spacing: number,
  named: ReturnType<typeof planeGridLines>,
) {
  if (!(spacing > 0) || !Number.isFinite(spacing) || !(transform.pixelsPerUnit > 0)) return
  const a = screenToPlane(0, size.height, transform)
  const b = screenToPlane(size.width, 0, transform)
  // Keep the exact snap interval even when zoomed far out. Only the display
  // skips minor subdivisions to prevent a dense/slow grid.
  const step = spacing * Math.max(1, Math.ceil(12 / (spacing * transform.pixelsPerUnit)))
  const startX = Math.ceil(a[0] / step), endX = Math.floor(b[0] / step)
  const startZ = Math.ceil(a[1] / step), endZ = Math.floor(b[1] / step)
  ctx.lineWidth = 0.7
  ctx.strokeStyle = COLORS.grid
  ctx.beginPath()
  for (let i = 0; !named[0].length && i <= endX - startX && i < 1000; i++) {
    const x = planeToScreen([(startX + i) * step, 0], transform).x
    ctx.moveTo(x, 0); ctx.lineTo(x, size.height)
  }
  for (let i = 0; !named[1].length && i <= endZ - startZ && i < 1000; i++) {
    const y = planeToScreen([0, (startZ + i) * step], transform).y
    ctx.moveTo(0, y); ctx.lineTo(size.width, y)
  }
  ctx.stroke()
  ctx.save()
  ctx.strokeStyle = '#54738d'; ctx.lineWidth = 1
  ctx.fillStyle = COLORS.text; ctx.font = '11px system-ui'
  named.forEach((lines, axis) => lines.forEach(line => {
    const point = planeToScreen(axis === 0 ? [line.coordinate, 0] : [0, line.coordinate], transform)
    const pos = axis === 0 ? point.x : point.y
    if (pos < 0 || pos > (axis === 0 ? size.width : size.height)) return
    ctx.beginPath()
    if (axis === 0) { ctx.moveTo(pos, 0); ctx.lineTo(pos, size.height); ctx.stroke(); ctx.fillText(line.name, pos + 3, 12) }
    else { ctx.moveTo(0, pos); ctx.lineTo(size.width, pos); ctx.stroke(); ctx.fillText(line.name, 3, pos - 3) }
  }))
  ctx.restore()
  ctx.strokeStyle = '#54738d'; ctx.lineWidth = 1
  ctx.beginPath()
  ctx.moveTo(transform.originX, 0); ctx.lineTo(transform.originX, size.height)
  ctx.moveTo(0, transform.originY); ctx.lineTo(size.width, transform.originY)
  ctx.stroke()
}

/** The transient drafting overlay is independent of the base model canvas.
 * Hovering/snap feedback does not repaint thousands of model members. */
function ConstructionPreview({ transform, start, cursor, plane, size }: {
  transform: PlaneTransform
  start: DrawPoint | null
  cursor: SnapResult | null
  plane: WorkPlane
  size: { width: number; height: number }
}) {
  if (!cursor) return null
  const p = planeToScreen(worldToPlane(cursor.point.coordinates, plane), transform)
  const a = start ? planeToScreen(worldToPlane(start.coordinates, plane), transform) : null
  const color = '#f9d27d'
  return <svg aria-hidden="true" data-viewport-preview="cad" viewBox={`0 0 ${size.width} ${size.height}`}
    style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}>
    <g fill="none" stroke={color} strokeWidth="1.6">
      {a && <>
        <line x1={a.x} y1={a.y} x2={p.x} y2={p.y} strokeDasharray="6 5" />
        <circle cx={a.x} cy={a.y} r="4" />
      </>}
      <path d={`M ${p.x-10} ${p.y} L ${p.x+10} ${p.y} M ${p.x} ${p.y-10} L ${p.x} ${p.y+10}`} />
      {cursor.source === 'endpoint' ? <rect x={p.x-5} y={p.y-5} width="10" height="10" />
        : cursor.source === 'midpoint' ? <path d={`M ${p.x} ${p.y-7} L ${p.x+7} ${p.y+6} L ${p.x-7} ${p.y+6} Z`} />
        : <circle cx={p.x} cy={p.y} r="4" />}
    </g>
    <g fill={color} fontSize="11" fontFamily="system-ui, sans-serif">
      {a && start && <text x={(a.x+p.x)/2+7} y={(a.y+p.y)/2-7}>
        {planarDistance(start.coordinates, cursor.point.coordinates).toPrecision(5)}
      </text>}
      <text x={p.x+13} y={p.y-9}>{cursor.source.toUpperCase()}</text>
    </g>
  </svg>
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
  model, referenceGrids, displacements, scale = 1, selected = null, onSelect, onContextMenu,
  showDeformed = true, showNodes = true, supports, loads, draw, onDrawNode, onDrawMember,
}: ViewportProps) {
  const scene = useMemo(() => buildViewportScene(model, displacements, scale), [model, displacements, scale])
  const dimension = draw?.dimension ?? (model.nodes.some(node => node.coordinates.length === 3) ? 3 : 2)
  const is2D = dimension === 2
  const drawMode = draw?.mode ?? 'select'
  const drawSettings = useMemo<DrawSettings | undefined>(() => draw ? { ...draw, dimension, referenceGrids } : undefined, [draw, dimension, referenceGrids])
  const workPlane = useMemo(() => resolveWorkPlane({ dimension, plane: draw?.plane, offset: draw?.offset }), [dimension, draw?.plane, draw?.offset])
  const planeKey = workPlane ? `${workPlane.dimension}:${workPlane.name}:${workPlane.offset}` : 'invalid'
  const drawing = drawMode !== 'select' && !!workPlane && !!drawSettings
  const bounds = useMemo(() => modelBounds(scene.positions), [scene.positions])
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const meshCanvasRef = useRef<{ canvas: HTMLCanvasElement; ratio: number } | null>(null)
  const bodyRef = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ width: 1, height: 1 })
  const [deviceRatio, setDeviceRatio] = useState(() => window.devicePixelRatio || 1)
  const [camera, setCamera] = useState<Camera>(() => is2D ? FRONT : ISO)
  const [dragging, setDragging] = useState(false)
  const [drawAnchor, setDrawAnchor] = useState<DrawPoint | null>(null)
  const [rawCursor, setRawCursor] = useState<number[] | null>(null)
  const [lengthText, setLengthText] = useState('')
  const [drawMessage, setDrawMessage] = useState('')
  const [frozenBounds, setFrozenBounds] = useState<ReturnType<typeof modelBounds> | null>(null)
  const drawCandidatesList = useMemo(() => drawSettings ? drawCandidates(model, drawSettings) : [], [model, drawSettings])
  const cadBounds = useMemo(() => workPlane ? workPlaneBounds(model, workPlane, draw?.gridSpacing, referenceGrids) : bounds, [model, workPlane, draw?.gridSpacing, bounds, referenceGrids])
  const viewBounds = drawing ? frozenBounds ?? cadBounds : bounds
  const renderCamera = useMemo(() => {
    if (!drawing || !workPlane) return camera
    const orientation = cameraForWorkPlane(workPlane)
    return { ...camera, azimuth: orientation.azimuth, elevation: orientation.elevation }
  }, [camera, drawing, workPlane])
  const planeTransform: PlaneTransform = useMemo(() => {
    const pixelsPerUnit = Math.min(size.width, size.height) * 0.86 / viewBounds.span * camera.zoom
    const center = workPlane
      ? worldToPlane(is2D ? [viewBounds.center[0], viewBounds.center[2]] : viewBounds.center, workPlane)
      : [viewBounds.center[0], viewBounds.center[2]]
    return {
      originX: size.width / 2 + camera.panX - center[0] * pixelsPerUnit,
      originY: size.height / 2 + camera.panY + center[1] * pixelsPerUnit,
      pixelsPerUnit,
    }
  }, [size, camera, viewBounds, workPlane, is2D])
  const snap = useMemo(() => {
    if (!drawing || !drawSettings || !rawCursor) return null
    if (drawAnchor && lengthText.trim()) {
      const typed = pointAtLength(drawAnchor, rawCursor, Number(lengthText), drawSettings, drawCandidatesList)
      if (typed) return typed
    }
    return snapPlanePoint(rawCursor, drawCandidatesList, drawSettings, planeTransform.pixelsPerUnit, drawAnchor)
  }, [drawing, drawSettings, rawCursor, drawCandidatesList, planeTransform.pixelsPerUnit, drawAnchor, lengthText])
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
  // A window can move between displays with different pixel densities.
  // A CSS resize alone is not guaranteed; watch the current resolution too.
  useEffect(() => {
    const measureRatio = () => setDeviceRatio(window.devicePixelRatio || 1)
    const query = window.matchMedia(`(resolution: ${deviceRatio}dppx)`)
    query.addEventListener('change', measureRatio)
    window.addEventListener('resize', measureRatio)
    measureRatio()
    return () => {
      query.removeEventListener('change', measureRatio)
      window.removeEventListener('resize', measureRatio)
    }
  }, [deviceRatio])
  useEffect(() => { fit(is2D ? FRONT : ISO) }, [is2D, fit])
  // Deliberately freeze the CAD work-plane bounds while constructing a model:
  // creating the first node or extending a member must not shift the drawing.
  useLayoutEffect(() => {
    setDrawAnchor(null); setRawCursor(null); setLengthText(''); setDrawMessage('')
    if (drawing && workPlane) {
      setFrozenBounds(cadBounds)
      fit(cameraForWorkPlane(workPlane))
    } else setFrozenBounds(null)
    // Changing mode, plane orientation, or plane offset cancels pending
    // construction. Model updates and snap preferences do not.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [drawMode, drawing, fit, planeKey])
  const fitView = () => {
    if (drawing && workPlane) {
      setFrozenBounds(cadBounds)
      fit(cameraForWorkPlane(workPlane))
    } else fit()
  }

  const allProjected = useMemo(() => projectScene(scene.positions, scene.geometry, renderCamera, size, viewBounds), [scene, renderCamera, size, viewBounds])
  const inPlane = useMemo(() => {
    if (!drawing || !workPlane || is2D) return null
    const names = new Set(model.nodes.filter(n => isOnWorkPlane(n.coordinates, workPlane)).map(n => n.name))
    const positions = new Map([...scene.positions].filter(([name]) => names.has(name)))
    const geometry = {
      edges: scene.geometry.edges.filter(edge => edge.nodes.every(name => names.has(name))),
      faces: scene.geometry.faces.filter(face => face.nodes.every(name => names.has(name))),
    }
    return { positions, geometry, otherNodes: positions.size < scene.positions.size }
  }, [drawing, workPlane, is2D, model, scene])
  const projected = useMemo(() => inPlane
    ? projectScene(inPlane.positions, inPlane.geometry, renderCamera, size, viewBounds)
    : allProjected, [inPlane, allProjected, renderCamera, size, viewBounds])
  const projectedDisplaced = useMemo(
    () => !drawing && showDeformed && displacements ? projectScene(scene.deformed, scene.geometry, renderCamera, size, viewBounds) : null,
    [scene, drawing, showDeformed, displacements, renderCamera, size, viewBounds],
  )


  useEffect(() => {
    // Cache the expensive grid and geometry raster independently from
    // selection, annotations and boundary conditions. Faces remain individually
    // composited: merging translucent polygons would change mesh appearance.
    const canvas = meshCanvasRef.current?.canvas ?? document.createElement('canvas')
    const ratio = Math.min(deviceRatio, 2)
    meshCanvasRef.current = { canvas, ratio }
    canvas.width = Math.round(size.width * ratio)
    canvas.height = Math.round(size.height * ratio)
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
    ctx.fillStyle = COLORS.background
    ctx.fillRect(0, 0, size.width, size.height)
    if (drawing && draw?.gridSpacing !== undefined && workPlane) drawModelGrid(ctx, planeTransform, size, draw.gridSpacing, planeGridLines(workPlane, referenceGrids))
    else {
      // Screen-space guide outside CAD mode; the CAD grid is model-space.
      ctx.strokeStyle = COLORS.grid; ctx.lineWidth = 0.5; ctx.beginPath()
      for (let x = size.width / 2 % 32; x < size.width; x += 32) { ctx.moveTo(x, 0); ctx.lineTo(x, size.height) }
      for (let y = size.height / 2 % 32; y < size.height; y += 32) { ctx.moveTo(0, y); ctx.lineTo(size.width, y) }
      ctx.stroke()
    }
    if (inPlane?.otherNodes) {
      ctx.save()
      ctx.globalAlpha = 0.22
      drawFaces(ctx, allProjected.faces, COLORS.mesh)
      drawEdges(ctx, allProjected.edges, COLORS.line, 1)
      if (showNodes) drawNodes(ctx, allProjected.nodes, COLORS.node, 1.6)
      ctx.restore()
    }
    drawFaces(ctx, projected.faces, COLORS.mesh)
    drawEdges(ctx, projected.edges, COLORS.line, 1.6)
    if (showNodes) drawNodes(ctx, projected.nodes, COLORS.node, 2.4)
    if (projectedDisplaced) {
      drawFaces(ctx, projectedDisplaced.faces, COLORS.displacedFace)
      drawEdges(ctx, projectedDisplaced.edges, COLORS.displaced, 2.2)
      if (showNodes) drawNodes(ctx, projectedDisplaced.nodes, COLORS.displaced, 2.7)
    }
  }, [size, deviceRatio, projected, projectedDisplaced, allProjected, inPlane, showNodes, drawing, draw?.gridSpacing, planeTransform, workPlane, referenceGrids])

  useEffect(() => {
    const canvas = canvasRef.current
    const mesh = meshCanvasRef.current
    if (!canvas || !mesh) return
    const { canvas: raster, ratio } = mesh
    // Reset the drawing state as before, then copy the cached pixels exactly
    // with an identity transform (including fractional CSS dimensions).
    canvas.width = raster.width
    canvas.height = raster.height
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.drawImage(raster, 0, 0)
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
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
    drawBoundaryConditions(ctx, projected.nodes, renderCamera, is2D, supports ?? [], loads ?? [])
    drawAxes(ctx, renderCamera, size.height)
    if (!scene.positions.size && !drawing) {
      ctx.fillStyle = COLORS.text; ctx.font = '14px system-ui, sans-serif'; ctx.textAlign = 'center'
      ctx.fillText('Add nodes to begin modeling', size.width / 2, size.height / 2)
    }
  }, [size, deviceRatio, projected, projectedDisplaced, allProjected, inPlane, showNodes, selected, renderCamera, scene.positions, is2D, supports, loads, drawing, draw?.gridSpacing, planeTransform, workPlane, referenceGrids])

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


  const cancelDraw = () => {
    setDrawAnchor(null); setLengthText(''); setRawCursor(null); setDrawMessage('Construction cancelled')
  }
  function cursorPlane(event: PointerEvent<HTMLCanvasElement>) {
    const rect = event.currentTarget.getBoundingClientRect()
    return screenToPlane(event.clientX - rect.left, event.clientY - rect.top, planeTransform)
  }
  function commitPoint(point: DrawPoint) {
    if (!workPlane || !isOnWorkPlane(point.coordinates, workPlane)) {
      setDrawMessage('Invalid point on this work plane'); return
    }
    if (drawMode === 'node') {
      onDrawNode?.(point); setDrawMessage('Node point submitted'); return
    }
    if (drawMode !== 'beam') return
    if (!drawAnchor) {
      setDrawAnchor(point); setLengthText(''); setDrawMessage('Choose end point or enter length');return
    }
    if (planarDistance(drawAnchor.coordinates, point.coordinates) <= 1e-9) {
      setDrawMessage('Member must have positive length'); return
    }
    onDrawMember?.(drawAnchor, point)
    setDrawAnchor(null); setLengthText(''); setDrawMessage('Member submitted')
  }
  function commitLength() {
    if (!drawing || !drawSettings || !drawAnchor || !rawCursor) return
    const result = pointAtLength(drawAnchor, rawCursor, Number(lengthText), drawSettings, drawCandidatesList)
    if (!result) { setDrawMessage('Move cursor to specify direction and enter a positive length'); return }
    commitPoint(result.point)
  }
  function pointerDown(event: PointerEvent<HTMLCanvasElement>) {
    if (event.button === 2) return // Right-click is reserved for the object context menu.
    event.currentTarget.focus()
    event.currentTarget.setPointerCapture(event.pointerId)
    gesture.current = { pointer: event.pointerId, x: event.clientX, y: event.clientY, moved: false, pan: event.shiftKey || event.button !== 0 }
  }
  function pointerMove(event: PointerEvent<HTMLCanvasElement>) {
    const state = gesture.current
    if (drawing && !state?.pan) setRawCursor(cursorPlane(event))
    if (!state || state.pointer !== event.pointerId) return
    const dx = event.clientX - state.x, dy = event.clientY - state.y
    if (!state.moved && Math.hypot(dx, dy) < 3) return
    state.x = event.clientX; state.y = event.clientY; state.moved = true
    if (drawing && !state.pan) return // left-drag does not orbit a planar drawing
    setDragging(true)
    setCamera(prev => state.pan
      ? { ...prev, panX: prev.panX + dx, panY: prev.panY + dy }
      : { ...prev, azimuth: prev.azimuth - dx * 0.009, elevation: Math.max(-Math.PI / 2, Math.min(Math.PI / 2, prev.elevation + dy * 0.009)) })
  }
  function pointerUp(event: PointerEvent<HTMLCanvasElement>) {
    const state = gesture.current
    if (state && !state.moved && !state.pan) {
      if (drawing && drawSettings) {
        const raw = cursorPlane(event)
        setRawCursor(raw)
        if (drawAnchor && lengthText.trim()) {
          const typed = pointAtLength(drawAnchor, raw, Number(lengthText), drawSettings, drawCandidatesList)
          if (typed) commitPoint(typed.point)
          else setDrawMessage('Enter a positive length and move cursor to specify direction')
        } else {
          const result = snapPlanePoint(raw, drawCandidatesList, drawSettings, planeTransform.pixelsPerUnit, drawAnchor)
          if (result) commitPoint(result.point)
        }
      } else if (drawMode === 'select') {
        const rect = event.currentTarget.getBoundingClientRect()
        const layers = projectedDisplaced ? [projectedDisplaced, projected] : [projected]
        onSelect?.(hitTest(layers, event.clientX - rect.left, event.clientY - rect.top, showNodes))
      }
    }
    gesture.current = null; setDragging(false)
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
  }
  function keyDown(event: KeyboardEvent<HTMLCanvasElement>) {
    const offset: Record<string, [number, number]> = { ArrowLeft: [-20, 0], ArrowRight: [20, 0], ArrowUp: [0, -20], ArrowDown: [0, 20] }
    if (event.key === 'Escape') { if (drawing) cancelDraw(); else onSelect?.(null) }
    else if (drawing && drawAnchor && /^[0-9.eE+-]$/.test(event.key)) setLengthText(text => text + event.key)
    else if (drawing && drawAnchor && event.key === 'Backspace') setLengthText(text => text.slice(0,-1))
    else if (drawing && drawAnchor && event.key === 'Enter') commitLength()
    else if (event.key === '+' || event.key === '=') zoom(1.15)
    else if (event.key === '-') zoom(1 / 1.15)
    else if (event.key.toLowerCase() === 'f') fitView()
    else if (offset[event.key]) {
      const [dx, dy] = offset[event.key]
      setCamera(c => ({ ...c, panX: c.panX + dx, panY: c.panY + dy }))
    } else return
    event.preventDefault()
  }
  const missingResults = !drawing && showDeformed && !!displacements && scene.missing.length > 0
  return (
    <section aria-label="Model viewport" style={viewportStyle}>
      <div style={toolbarStyle} role="toolbar" aria-label="Viewport camera">
        <span style={{ fontWeight: 600, marginRight: 3 }}>MODEL VIEW</span>
        <button type="button" title="Fit model (F)" style={buttonStyle} onClick={fitView}>Fit</button>
        <button type="button" title="Isometric view" style={buttonStyle} disabled={drawing} onClick={() => fit(ISO)}>ISO</button>
        <button type="button" title="Plan (XY)" style={buttonStyle} disabled={drawing && workPlane?.name !== 'XY'} onClick={() => drawing ? fitView() : fit(TOP)}>XY</button>
        <button type="button" title="Front elevation (XZ)" style={buttonStyle} disabled={drawing && workPlane?.name !== 'XZ'} onClick={() => drawing ? fitView() : fit(FRONT)}>XZ</button>
        <button type="button" title="Side elevation (YZ)" style={buttonStyle} disabled={drawing && workPlane?.name !== 'YZ'} onClick={() => drawing ? fitView() : fit(SIDE)}>YZ</button>
        <button type="button" title="Zoom in" style={buttonStyle} onClick={() => zoom(1.2)}>+</button>
        <button type="button" title="Zoom out" style={buttonStyle} onClick={() => zoom(1 / 1.2)}>−</button>
        <span style={{ marginLeft: 'auto', fontSize: 11, color: '#a7bed3' }}>{drawing && workPlane ? `CAD · ${planeDescription(workPlane)}` : "ORTHOGRAPHIC"}</span>
      </div>
      {drawMode !== 'select' && <div style={{ ...toolbarStyle, minHeight: 32, color: '#f9d27d', fontSize: 11 }}>
        {!drawing ? <span role="status">Choose a valid orthogonal work plane and finite offset.</span> : <>
          <strong>{drawMode === 'node' ? 'PLACE NODE' : drawAnchor ? 'BEAM END' : 'BEAM START'}</strong>
          <span>{snap ? `${describeCoordinates(snap.point.coordinates)} · ${snap.source.toUpperCase()}` : 'Move cursor to locate point'}</span>
          {drawAnchor && <label style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 4 }}>Length
            <input aria-label="Member length" inputMode="decimal" type="text" value={lengthText}
              placeholder="type + Enter" onChange={event => setLengthText(event.target.value)}
              style={{ width: 112, color:'#f9d27d',background:'#122332',border:'1px solid #59758a',borderRadius:3,padding:'4px 6px',fontSize:12 }}
              onKeyDown={event => {
                if (event.key === 'Enter') {event.preventDefault();commitLength()}
                if (event.key === 'Escape') {event.preventDefault();cancelDraw();canvasRef.current?.focus()}
              }}
            />
          </label>}
          <button type="button" style={buttonStyle} title="Cancel construction (Escape)" onClick={cancelDraw}>Cancel</button>
        </>}
      </div>}
      <div ref={bodyRef} style={{ flex: '1 1 auto', minHeight: 160, height: '100%', position: 'relative', overflow: 'hidden' }}>
        <canvas
          ref={canvasRef} aria-label="Interactive structural model"
          tabIndex={0} style={{ display: 'block', width: '100%', height: '100%', touchAction: 'none', cursor: dragging ? 'grabbing' : 'crosshair' }}
          onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={pointerUp}
          onPointerCancel={() => { gesture.current = null; setDragging(false) }}
          onContextMenu={event => {
            if (drawing) { event.preventDefault(); cancelDraw(); return }
            const rect = event.currentTarget.getBoundingClientRect()
            const layers = projectedDisplaced ? [projectedDisplaced, projected] : [projected]
            const hit = hitTest(layers, event.clientX - rect.left, event.clientY - rect.top, showNodes)
            if (!hit || !onContextMenu) return
            event.preventDefault()
            onSelect?.(hit)
            onContextMenu(hit, event.clientX, event.clientY)
          }} onKeyDown={keyDown}
        />
        {drawing && workPlane && <ConstructionPreview transform={planeTransform} start={drawAnchor} cursor={snap} plane={workPlane} size={size} />}
        <div style={{ position: 'absolute', left: 10, top: 10, pointerEvents: 'none', color: '#aabed0', fontSize: 11, lineHeight: 1.6 }}>
          <div><span style={{ color: COLORS.line }}>●</span> {drawing ? 'Work-plane geometry (undeformed)' : 'Undeformed'}</div>
          {inPlane?.otherNodes && <div style={{ color: '#9ab2c6' }}>Dimmed: outside plane; only true on-plane points snap.</div>}
          {drawing && showDeformed && displacements && <div style={{ color: '#9ab2c6' }}>Deformed overlay hidden while constructing.</div>}
          {!!projectedDisplaced && <div><span style={{ color: COLORS.displaced }}>●</span> Deformed ×{scale}</div>}
          {!!supports?.length && <div><span style={{ color: COLORS.support }}>△</span> Restraints</div>}
          {!!loads?.length && <div><span style={{ color: COLORS.load }}>→</span> Applied forces (normalized)</div>}
          {selected && <div style={{ color: COLORS.selected }}>Selected {selected.kind}: {selected.name}</div>}
          {drawing && drawMessage && <div role="status" style={{ color:'#f9d27d' }}>{drawMessage}</div>}
          {missingResults && <div role="status" style={{ color: '#ffbd71' }}>{scene.missing.length} node(s) lack results; incomplete deformed elements omitted.</div>}
          {!!scene.unsupported.length && <div role="status" style={{ color: '#ffbd71' }}>{scene.unsupported.length} element(s) missing valid render topology.</div>}
        </div>
      </div>
      <div style={{ ...toolbarStyle, minHeight: 23, fontSize: 11, borderTop: '1px solid #344b60', borderBottom: 0, justifyContent: 'space-between' }}>
        <span>{model.nodes.length} nodes · {model.elements.length} elements · {scene.geometry.edges.length} edges</span>
        <span>{drawing ? "Click locate · Shift-drag pan · Scroll zoom · Esc cancel" : "Drag orbit · Shift-drag pan · Scroll zoom · Click select"}</span>
      </div>
    </section>
  )
}
