import { dofLabels, axes, type Project } from "./model";

export type DynamicKind = "modal" | "spectrum";
export type RelativeRequest = { node_i: string; node_j: string; dof: number };
type Vectors = Record<string, number[]>;
type Direction = {
  participation_factor: number;
  effective_mass: number;
  effective_mass_fraction: number | null;
  total_directional_mass: number;
};
type Mode = {
  mode: number;
  period: number;
  eigenvector: Vectors;
  generalized_mass: number;
  directions: Record<string, Direction>;
};
export type DynamicResult = {
  kind: DynamicKind;
  case_name: string;
  modal_case: string;
  mass_source: string;
  unit_system: string;
  model_sha256: string;
  input_sha256: string;
  run_id: string;
  solver_version: string;
  started_utc: string;
  finished_utc: string;
  assumptions: string;
  modes: Mode[];
  spectrum?: {
    method: "SRSS";
    excitation_dof: number;
    limitations: string;
    modal_properties: {
      mode: number;
      period: number;
      spectral_acceleration: number;
      base_shear_magnitude: number;
    }[];
    srss_displacements: Vectors;
    srss_relative_displacements: (RelativeRequest & { value: number })[];
  };
};
export type DynamicRequest = { model: Project; kind: DynamicKind; case_name: string; relative: RelativeRequest[] };
export const dynamicSessionKey = (model: Project, kind: DynamicKind) => JSON.stringify([kind, model]);
const finite = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);
const positive = (x: unknown) => finite(x) && x > 0;
const nonnegative = (x: unknown) => finite(x) && x >= 0;
const hash = (x: unknown) => typeof x === "string" && /^[a-f0-9]{64}$/.test(x);
export function validateDynamicResult(request: DynamicRequest, value: unknown): DynamicResult {
  const r = value as DynamicResult;
  const {model, kind, case_name, relative} = request;
  const spect = model.response_spectrum_cases?.find(c => c.name === case_name);
  const modal = model.modal_cases?.find(c => c.name === (kind === "modal" ? case_name : spect?.modal_case));
  const ndf = dofLabels(model.dimensionality).length;
  const ndm = axes(model.dimensionality).length;
  function vectors(v: Vectors, unsigned = false) {
    return v && Object.keys(v).length === model.nodes.length && model.nodes.every(n =>
      Object.hasOwn(v, n.name) && Array.isArray(v[n.name]) && v[n.name].length === ndf &&
      v[n.name].every(unsigned ? nonnegative : finite));
  }
  const reject = () => { throw Error("Invalid or mismatched native dynamic analysis result."); };
  if (!r || !modal || r.kind !== kind || r.case_name !== case_name || r.modal_case !== modal.name ||
      r.mass_source !== modal.mass_source || r.unit_system !== model.units ||
      !hash(r.model_sha256) || !hash(r.input_sha256) || typeof r.run_id !== "string" || !r.run_id ||
      typeof r.solver_version !== "string" || typeof r.assumptions !== "string" ||
      !Array.isArray(r.modes) || r.modes.length !== modal.num_modes) return reject();
  for (const [i,m] of r.modes.entries()) {
    if (!m || m.mode !== i+1 || !positive(m.period) || !positive(m.generalized_mass) ||
        !vectors(m.eigenvector) || !m.directions) return reject();
    for(let dof=1; dof<=ndm; dof++) {
      const d = m.directions[String(dof)];
      if (!d || !finite(d.participation_factor) || !nonnegative(d.effective_mass) ||
          !nonnegative(d.total_directional_mass) ||
          !(d.effective_mass_fraction === null || nonnegative(d.effective_mass_fraction))) return reject();
    }
  }
  if (kind === "spectrum") {
    const s = r.spectrum;
    if (!spect || !s || s.method !== "SRSS" || s.excitation_dof !== spect.excitation_dof ||
        typeof s.limitations !== "string" || !vectors(s.srss_displacements, true) ||
        !Array.isArray(s.modal_properties) || s.modal_properties.length !== r.modes.length ||
        !s.modal_properties.every((p,i) => p && p.mode === i+1 && positive(p.period) &&
          nonnegative(p.spectral_acceleration) && nonnegative(p.base_shear_magnitude)) ||
        !Array.isArray(s.srss_relative_displacements) ||
        s.srss_relative_displacements.length !== relative.length ||
        !s.srss_relative_displacements.every((p,i) => p && p.node_i === relative[i].node_i &&
          p.node_j === relative[i].node_j && p.dof === relative[i].dof && nonnegative(p.value))) return reject();
  } else if (r.spectrum !== undefined) return reject();
  return r;
}
