/** Exact wire contract for the native-derived, uniform elastic member demand display. */
export type ForceComponent = "Fx" | "Fy" | "Fz" | "Mx" | "My" | "Mz";
export type DemandSample = {
  station: number;
  distance: number;
  actions: Partial<Record<ForceComponent, number>>;
};
export type DemandExtrema = {
  min: number;
  min_station: number;
  min_distance: number;
  max: number;
  max_station: number;
  max_distance: number;
};
export type MemberDemandResponse = {
  member: string;
  case_name: string;
  run_id: string;
  input_sha256: string;
  step_number: number;
  load_factor: number;
  unit_system: string;
  member_length: number;
  local_uniform_load: number[];
  components: ForceComponent[];
  samples: DemandSample[];
  extrema: Partial<Record<ForceComponent, DemandExtrema>>;
  convention: string;
  method: "derived_linear_uniform_member";
};
export const componentLabels: Record<ForceComponent, string> = {
  Fx: "Axial force · local x",
  Fy: "Shear force · local y",
  Fz: "Shear force · local z",
  Mx: "Torsion · about local x",
  My: "Bending moment · about local y",
  Mz: "Bending moment · about local z",
};
const componentNames = new Set<string>(Object.keys(componentLabels));
const finite = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);
const record = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);
const nonempty = (value: unknown): value is string =>
  typeof value === "string" && value.trim().length > 0;
const station = (value: unknown): value is number =>
  finite(value) && value >= 0 && value <= 1;
const close = (a: number, b: number, reference = 0): boolean =>
  Math.abs(a - b) <= Math.max(1e-9, Math.abs(a) * 1e-9, Math.abs(b) * 1e-9, Math.abs(reference) * 1e-9);
function validDistance(distance: unknown, s: number, length: number): distance is number {
  return finite(distance) && distance >= 0 && close(distance, s * length, length);
}
function validExtrema(value: unknown, length: number): value is DemandExtrema {
  if (!record(value)) return false;
  return finite(value.min) && finite(value.max) && value.min <= value.max &&
    station(value.min_station) && station(value.max_station) &&
    validDistance(value.min_distance, value.min_station, length) &&
    validDistance(value.max_distance, value.max_station, length) &&
    (Math.abs(value.min_station - value.max_station) > 1e-12 || close(value.min, value.max));
}
/** Reject missing/inconsistent or unsupported results. Never invent zero forces. */
export function isMemberDemandResponse(value: unknown): value is MemberDemandResponse {
  if (!record(value) || value.method !== "derived_linear_uniform_member") return false;
  const {
    member, case_name, run_id, input_sha256, step_number, load_factor, unit_system,
    member_length, local_uniform_load, components, samples, extrema, convention,
  } = value;
  if (![member, case_name, run_id, input_sha256, unit_system, convention].every(nonempty) ||
      !finite(step_number) || !Number.isInteger(step_number) || step_number < 1 ||
      !finite(load_factor) || load_factor <= 0 || load_factor > 1 ||
      !finite(member_length) || member_length <= 0 ||
      !Array.isArray(components) || !components.length ||
      !components.every(c => typeof c === "string" && componentNames.has(c)) ||
      new Set(components).size !== components.length ||
      !Array.isArray(local_uniform_load) || ![2, 3].includes(local_uniform_load.length) ||
      !local_uniform_load.every(finite) || !Array.isArray(samples) || !samples.length ||
      !record(extrema)) return false;
  const expected = local_uniform_load.length === 2
    ? ["Fx", "Fy", "Mz"] : ["Fx", "Fy", "Fz", "Mx", "My", "Mz"];
  if (components.length !== expected.length || !expected.every(c => components.includes(c))) return false;
  const typedExtrema: Record<string, DemandExtrema> = {};
  for (const name of components) {
    const e = extrema[name];
    if (!validExtrema(e, member_length)) return false;
    typedExtrema[name] = e;
  }
  const stations = new Map<number, Record<string, number>>();
  for (const sample of samples) {
    if (!record(sample) || !station(sample.station) ||
        !validDistance(sample.distance, sample.station, member_length) || !record(sample.actions)) return false;
    const previous = stations.get(sample.station);
    const values: Record<string, number> = {};
    for (const name of components) {
      const numeric = sample.actions[name];
      const e = typedExtrema[name];
      if (!finite(numeric)) return false;
      const reference = Math.max(Math.abs(e.min), Math.abs(e.max));
      if ((numeric < e.min && !close(numeric, e.min, reference)) ||
          (numeric > e.max && !close(numeric, e.max, reference)) ||
          (close(sample.station, e.min_station) && !close(numeric, e.min, reference)) ||
          (close(sample.station, e.max_station) && !close(numeric, e.max, reference)) ||
          (previous && !close(numeric, previous[name], reference))) return false;
      values[name] = numeric;
    }
    stations.set(sample.station, values);
  }
  return true;
}

export type CurvePoint = {
  station: number;
  distance: number;
  value: number;
  sampled: boolean;
  minimum: boolean;
  maximum: boolean;
};
/** Preserve solver-derived sample values and insert the *provided exact* extrema.
 * Straight segments between known stations are only display interpolation. */
export function demandCurve(data: MemberDemandResponse, component: ForceComponent): CurvePoint[] {
  const extrema = data.extrema[component];
  if (!data.components.includes(component) || !extrema) return [];
  const points = new Map<number, CurvePoint>();
  for (const sample of data.samples) {
    const value = sample.actions[component];
    if (!finite(value)) return [];
    points.set(sample.station, {
      station: sample.station, distance: sample.distance, value,
      sampled: true, minimum: false, maximum: false,
    });
  }
  const extremes = [
    {station: extrema.min_station, distance: extrema.min_distance, value: extrema.min, minimum:true, maximum:false},
    {station: extrema.max_station, distance: extrema.max_distance, value: extrema.max, minimum:false, maximum:true},
  ];
  for (const point of extremes) {
    const previousKey = [...points.keys()].find(s => Math.abs(s - point.station) <= 1e-12);
    const previous = previousKey === undefined ? undefined : points.get(previousKey);
    // If a sample is the very same station, the analytical value takes precedence
    // over round-off, but the marker still identifies the original sample.
    if (previousKey !== undefined) points.delete(previousKey);
    points.set(point.station, {
      ...point,
      sampled: previous?.sampled ?? false,
      minimum: point.minimum || (previous?.minimum ?? false),
      maximum: point.maximum || (previous?.maximum ?? false),
    });
  }
  return [...points.values()].sort((a, b) => a.station - b.station);
}

/** Unit labels, not conversions. Only recognize explicit, conventional base-unit pairs. */
export function demandUnits(unitSystem: string, component: ForceComponent) {
  const [force, length] = unitSystem.split(/[,;]/).map(s => s.trim());
  const knownForce = new Set(["N", "kN", "MN", "lbf", "kip", "kips", "lb"]);
  const knownLength = new Set(["m", "cm", "mm", "ft", "in"]);
  const recognized = knownForce.has(force) && knownLength.has(length);
  return {
    demand: recognized ? (component.startsWith("M") ? force + "·" + length : force)
      : component.startsWith("M") ? "model moment units" : "model force units",
    distance: recognized ? length : "model length units",
  };
}
export function formatDemand(value: number, signed = false): string {
  if (Object.is(value, -0) || value === 0) return "0";
  const magnitude = Math.abs(value);
  const text = magnitude >= 1e5 || magnitude < 1e-3
    ? value.toExponential(3) : Number(value.toPrecision(5)).toString();
  return signed && value > 0 ? "+" + text : text;
}
