/** Planar CAD tools. Model coordinates are X,Z, not screen pixels. */
export type DrawPoint = {
  coordinates: number[]
  node?: string
  midpointElement?: string
}
export type DrawSettings = {
  mode: 'select' | 'node' | 'beam'
  gridSpacing: number
  snapGrid: boolean
  snapEnds: boolean
  snapMid: boolean
  ortho: boolean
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
export const planarDistance = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1])

const valid2D = (p: number[]) => p.length === 2 && p.every(Number.isFinite)
const EPS = 1e-9

/** Derive real model endpoints and midpoints only from straight two-node
 * members. Midpoints retain element identity for a transactional split. */
export function drawCandidates(model: DrawModel, settings: DrawSettings): Candidate[] {
  const candidates: Candidate[] = []
  const nodes = new Map(model.nodes.filter(n => valid2D(n.coordinates)).map(n => [n.name, n.coordinates]))
  if (settings.snapEnds) {
    for (const [name, coordinates] of nodes) candidates.push({ point: { coordinates: [...coordinates], node: name }, source: 'endpoint' })
  }
  if (settings.snapMid) {
    for (const element of model.elements) {
      if (element.nodes.length !== 2) continue
      const a = nodes.get(element.nodes[0]), b = nodes.get(element.nodes[1])
      if (!a || !b || planarDistance(a, b) <= EPS) continue
      candidates.push({
        point: { coordinates: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], midpointElement: element.name },
        source: 'midpoint',
      })
    }
  }
  return candidates
}

function constrained(raw: number[], anchor: DrawPoint | null, ortho: boolean) {
  if (!ortho || !anchor) return { coordinates: [...raw], locked: -1 }
  const [x, z] = anchor.coordinates
  const dx = raw[0] - x, dz = raw[1] - z
  return Math.abs(dx) >= Math.abs(dz)
    ? { coordinates: [raw[0], z], locked: 1 }
    : { coordinates: [x, raw[1]], locked: 0 }
}

/** Snap in screen-distance tolerance, preserve exact ortho alignment and
 * model connectivity. Endpoints win exact ties over midpoints. */
export function snapPlanePoint(
  raw: number[], candidates: Candidate[], settings: DrawSettings,
  pixelsPerUnit: number, anchor: DrawPoint | null = null,
): SnapResult {
  const { coordinates, locked } = constrained(raw, anchor, settings.ortho)
  let best: Candidate | null = null
  let bestDistance = 9 / Math.max(pixelsPerUnit, EPS)
  for (const candidate of candidates) {
    const p = candidate.point.coordinates
    if (locked >= 0 && Math.abs(p[locked] - coordinates[locked]) > EPS) continue
    // Compare against the true cursor, not a distant projection onto the
    // ortho axis: a point must actually be near the cursor to attract it.
    const distance = planarDistance(raw, p)
    if (distance < bestDistance) { best = candidate; bestDistance = distance }
  }
  if (best) return best
  if (settings.snapGrid && Number.isFinite(settings.gridSpacing) && settings.gridSpacing > 0) {
    const g = settings.gridSpacing
    for (let i = 0; i < 2; i++) {
      if (i !== locked) coordinates[i] = Math.round(coordinates[i] / g) * g
    }
    return { point: { coordinates }, source: 'grid' }
  }
  return { point: { coordinates }, source: locked >= 0 ? 'ortho' : 'free' }
}

/** Typed length is exact, not rounded to a grid. If it lands exactly on an
 * enabled endpoint/midpoint, preserve that identity, never move the length. */
export function pointAtLength(
  anchor: DrawPoint, cursor: number[], length: number,
  settings: DrawSettings, candidates: Candidate[],
): SnapResult | null {
  if (!Number.isFinite(length) || length <= EPS) return null
  const { coordinates } = constrained(cursor, anchor, settings.ortho)
  const distance = planarDistance(anchor.coordinates, coordinates)
  if (!Number.isFinite(distance) || distance <= EPS) return null
  const p = anchor.coordinates.map((origin, i) => origin + (coordinates[i] - origin) / distance * length)
  // Relative tolerance for coordinates with large magnitudes. It does not
  // create a snap radius in model units or change the requested length.
  const tolerance = Math.max(EPS, Math.abs(length) * 1e-12)
  const coincident = candidates.find(candidate => planarDistance(candidate.point.coordinates, p) <= tolerance)
  return coincident ?? { point: { coordinates: p }, source: 'length' }
}
