import type { ReferenceGrid } from "./model";
/** CAD tools for an orthogonal model-space work plane. */
export type DrawPoint = {
  coordinates: number[]
  node?: string
  midpointElement?: string
}
export type WorkPlaneName = 'XY' | 'XZ' | 'YZ'
export type DrawSettings = {
  mode: 'select' | 'node' | 'beam'
  gridSpacing: number
  snapGrid: boolean
  snapEnds: boolean
  snapMid: boolean
  ortho: boolean
  /** 2D coordinates remain [X,Z]. 3D coordinates are always [X,Y,Z]. */
  dimension?: 2 | 3
  plane?: WorkPlaneName
  /** Absolute orthogonal coordinate: Z for XY, Y for XZ, X for YZ. */
  offset?: number
  referenceGrids?: ReferenceGrid[]
}
export type WorkPlane = {
  dimension: 2 | 3
  name: WorkPlaneName
  offset: number
  axes: readonly [number, number]
  normal: number | null
}
export type SnapResult = {
  point: DrawPoint
  source: 'free' | 'grid' | 'endpoint' | 'midpoint' | 'ortho' | 'length'
}
type DrawModel = {
  nodes: { name: string; coordinates: number[] }[]
  elements: { name: string; nodes: string[] }[]
}
type Candidate = { point: DrawPoint; source: 'endpoint' | 'midpoint' }
export type PlaneTransform = { originX: number; originY: number; pixelsPerUnit: number }
export const planeToScreen = (p: number[], transform: PlaneTransform) => ({
  x: transform.originX + p[0] * transform.pixelsPerUnit,
  y: transform.originY - p[1] * transform.pixelsPerUnit,
})
export const screenToPlane = (x: number, y: number, transform: PlaneTransform): number[] => [
  (x - transform.originX) / transform.pixelsPerUnit,
  (transform.originY - y) / transform.pixelsPerUnit,
]
/** Distance in actual model coordinates, both 2D and 3D. */
export const planarDistance = (a: number[], b: number[]) => a.length === b.length
  ? Math.hypot(...a.map((value, i) => value - b[i]))
  : Infinity

const EPS = 1e-9
const validModelPoint = (p: number[], dim: 2 | 3) => p.length === dim && p.every(Number.isFinite)

/** Resolve an explicit work plane; invalid offsets do not silently become zero. */
export function resolveWorkPlane(settings: Pick<DrawSettings, 'dimension' | 'plane' | 'offset'>): WorkPlane | null {
  if ((settings.dimension ?? 2) === 2) return { dimension: 2, name: 'XZ', offset: 0, axes: [0, 1], normal: null }
  const offset = settings.offset ?? 0
  if (settings.dimension !== 3 || !Number.isFinite(offset)) return null
  switch (settings.plane ?? 'XZ') {
    case 'XY': return { dimension: 3, name: 'XY', offset, axes: [0, 1], normal: 2 }
    case 'XZ': return { dimension: 3, name: 'XZ', offset, axes: [0, 2], normal: 1 }
    case 'YZ': return { dimension: 3, name: 'YZ', offset, axes: [1, 2], normal: 0 }
    default: return null
  }
}

/** Orthographic projection onto plane coordinates (not a connectivity test). */
export const worldToPlane = (p: number[], plane: WorkPlane): number[] => [p[plane.axes[0]], p[plane.axes[1]]]

/** Exact inverse projection onto the selected physical plane. */
export function planeToWorld(p: number[], plane: WorkPlane): number[] {
  if (plane.dimension === 2) return [p[0], p[1]]
  const result = [0, 0, 0]
  result[plane.axes[0]] = p[0]
  result[plane.axes[1]] = p[1]
  result[plane.normal!] = plane.offset
  return result
}

/** Only a true world point at the work-plane ordinate may be snapped. */
export function isOnWorkPlane(p: number[], plane: WorkPlane): boolean {
  if (!validModelPoint(p, plane.dimension)) return false
  if (plane.normal === null) return true
  const value = p[plane.normal]
  // Small absolute numerical tolerance, widened only for machine precision
  // at very large coordinates; never a screen-space normal snap radius.
  const tolerance = Math.max(EPS, Number.EPSILON * Math.max(1, Math.abs(plane.offset), Math.abs(value)) * 8)
  return Math.abs(value - plane.offset) <= tolerance
}

/** Derive exact endpoint and midpoint coordinates. An off-plane projected
 * point cannot appear in the snap index. A crossing member's true midpoint
 * may lie in the plane; retain its member identity for a transactional split. */
export function drawCandidates(model: DrawModel, settings: DrawSettings): Candidate[] {
  const plane = resolveWorkPlane(settings)
  if (!plane) return []
  const candidates: Candidate[] = []
  const nodes = new Map(model.nodes.filter(n => validModelPoint(n.coordinates, plane.dimension)).map(n => [n.name, n.coordinates]))
  if (settings.snapEnds) {
    for (const [name, coordinates] of nodes) {
      if (isOnWorkPlane(coordinates, plane)) candidates.push({ point: { coordinates: [...coordinates], node: name }, source: 'endpoint' })
    }
  }
  if (settings.snapMid) {
    for (const element of model.elements) {
      if (element.nodes.length !== 2) continue
      const a = nodes.get(element.nodes[0]), b = nodes.get(element.nodes[1])
      if (!a || !b || planarDistance(a, b) <= EPS) continue
      const midpoint = a.map((value, i) => value / 2 + b[i] / 2)
      if (isOnWorkPlane(midpoint, plane)) candidates.push({
        point: { coordinates: midpoint, midpointElement: element.name },
        source: 'midpoint',
      })
    }
  }
  return candidates
}

export function planeGridLines(plane: WorkPlane, grids?: ReferenceGrid[]) {
  return [...plane.name].map(axis => grids?.find(grid => grid.axis === axis)?.lines ?? [])
}

function constrained(raw: number[], anchorLocal: number[] | null, ortho: boolean) {
  if (!ortho || !anchorLocal) return { coordinates: [...raw], locked: -1 }
  const [u, v] = anchorLocal
  const du = raw[0] - u, dv = raw[1] - v
  return Math.abs(du) >= Math.abs(dv)
    ? { coordinates: [raw[0], v], locked: 1 }
    : { coordinates: [u, raw[1]], locked: 0 }
}

/** Snap a *local plane* cursor to a point in actual model coordinates.
 * Endpoints win exact ties; orthogonal constraints preserve the anchor's axis.
 * Invalid plane data returns null rather than inventing a model point. */
export function snapPlanePoint(
  raw: number[], candidates: Candidate[], settings: DrawSettings,
  pixelsPerUnit: number, anchor: DrawPoint | null = null,
): SnapResult | null {
  const plane = resolveWorkPlane(settings)
  if (!plane || !validModelPoint(raw, 2) || !Number.isFinite(pixelsPerUnit) || pixelsPerUnit <= 0 ||
      (anchor && !isOnWorkPlane(anchor.coordinates, plane))) return null
  const anchorLocal = anchor ? worldToPlane(anchor.coordinates, plane) : null
  const { coordinates, locked } = constrained(raw, anchorLocal, settings.ortho)
  let best: Candidate | null = null
  let bestDistance = 9 / Math.max(pixelsPerUnit, EPS)
  for (const candidate of candidates) {
    if (!isOnWorkPlane(candidate.point.coordinates, plane)) continue
    const p = worldToPlane(candidate.point.coordinates, plane)
    if (locked >= 0 && Math.abs(p[locked] - coordinates[locked]) > EPS) continue
    const distance = planarDistance(raw, p)
    if (distance < bestDistance) { best = candidate; bestDistance = distance }
  }
  if (best) return best
  if (settings.snapGrid) {
    const g = settings.gridSpacing
    const lines = planeGridLines(plane, settings.referenceGrids)
    let snapped = false
    for (let i = 0; i < 2; i++) {
      if (i === locked) continue
      if (lines[i].length) {
        const coord = coordinates[i]
        coordinates[i] = lines[i].reduce((best, line) =>
          Math.abs(line.coordinate - coord) < Math.abs(best.coordinate - coord) ? line : best).coordinate
        snapped = true
      } else if (Number.isFinite(g) && g > 0) {
        coordinates[i] = Math.round(coordinates[i] / g) * g
        snapped = true
      }
    }
    if (!coordinates.every(Number.isFinite)) return null
    return { point: { coordinates: planeToWorld(coordinates, plane) }, source: snapped ? 'grid' : locked >= 0 ? 'ortho' : 'free' }
  }
  return { point: { coordinates: planeToWorld(coordinates, plane) }, source: locked >= 0 ? 'ortho' : 'free' }
}

/** Typed length is exact in the selected plane, never grid-rounded. Cursor
 * direction is local; the endpoint and any snap identity are actual world data. */
export function pointAtLength(
  anchor: DrawPoint, cursor: number[], length: number,
  settings: DrawSettings, candidates: Candidate[],
): SnapResult | null {
  const plane = resolveWorkPlane(settings)
  if (!plane || !isOnWorkPlane(anchor.coordinates, plane) || !validModelPoint(cursor, 2) ||
      !Number.isFinite(length) || length <= EPS) return null
  const anchorLocal = worldToPlane(anchor.coordinates, plane)
  const { coordinates } = constrained(cursor, anchorLocal, settings.ortho)
  const distance = planarDistance(anchorLocal, coordinates)
  if (!Number.isFinite(distance) || distance <= EPS) return null
  const local = anchorLocal.map((origin, i) => origin + (coordinates[i] - origin) / distance * length)
  if (!local.every(Number.isFinite)) return null
  const p = planeToWorld(local, plane)
  const tolerance = Math.max(EPS, Math.abs(length) * 1e-12)
  const coincident = candidates.find(candidate => isOnWorkPlane(candidate.point.coordinates, plane) &&
    planarDistance(candidate.point.coordinates, p) <= tolerance)
  return coincident ?? { point: { coordinates: p }, source: 'length' }
}
