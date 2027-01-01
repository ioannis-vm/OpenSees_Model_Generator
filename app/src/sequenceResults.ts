import { dofLabels, type Project, type SequenceCase, type MemberEndActions } from "./model";
import { forceComponents } from "./resultExport";

export type SequenceSample = {
  load_factor: number;
  displacements: Record<string, number[]>;
  reactions: Record<string, number[]>;
  member_end_actions: Record<string, MemberEndActions>;
};
export type StageResult = {
  case_name: string;
  load_scale: number;
  held_cases: string[];
  requested_steps: number;
  completed_steps: number;
  status: "succeeded" | "failed" | "not_run";
  error: string | null;
  samples: SequenceSample[];
};
export type SequenceResult = {
  schema_version: 1;
  kind: "sequence";
  case_name: string;
  unit_system: string;
  model_sha256: string;
  input_sha256: string;
  run_id: string;
  status: "succeeded" | "failed";
  solver_version: string;
  started_utc: string;
  finished_utc: string;
  stages: StageResult[];
};

export function validateSequenceSteps(
  project: Project, sequence: SequenceCase, steps: number[],
): void {
  if (
    steps.length !== sequence.stages.length ||
    steps.some((step) => !Number.isInteger(step) || step < 1 || step > 100)
  )
    throw Error("Provide one integer from 1 to 100 for each stage.");
  const samples = steps.reduce((sum, step) => sum + step, 0);
  if (samples * Math.max(project.nodes.length, project.beams.length) > 50000)
    throw Error("The sequence exceeds cumulative node/member sample limits.");
}

/** Only show complete finite native records matching the requested stage order. */
export function validateSequenceResponse(
  project: Project, sequence: SequenceCase, steps: number[], value: unknown,
): SequenceResult {
  validateSequenceSteps(project, sequence, steps);
  const r = value as SequenceResult;
  const bad = () => new Error("Sequence response is incomplete or does not match the requested model, stages or run settings.");
  if (!r || r.schema_version !== 1 || r.kind !== "sequence" ||
      r.case_name !== sequence.name || r.unit_system !== project.units ||
      !["succeeded", "failed"].includes(r.status) ||
      ![r.run_id, r.solver_version, r.started_utc, r.finished_utc].every(
        (s) => typeof s === "string" && s.length > 0,
      ) ||
      ![r.model_sha256, r.input_sha256].every(
        (s) => typeof s === "string" && /^[0-9a-f]{64}$/.test(s),
      ) ||
      !Array.isArray(r.stages) || r.stages.length !== sequence.stages.length)
    throw bad();
  const nodeNames = project.nodes.map((n) => n.name),
    memberNames = project.beams.map((b) => b.name),
    ndf = dofLabels(project.dimensionality).length,
    components = forceComponents(project.dimensionality);
  const finite = (x: unknown) => typeof x === "number" && Number.isFinite(x);
  const recordMatches = (v: unknown, names: string[]) =>
    !!v && typeof v === "object" && !Array.isArray(v) &&
    Object.keys(v).length === names.length &&
    names.every((n) => Object.hasOwn(v, n));
  const vector = (v: unknown) =>
    Array.isArray(v) && v.length === ndf && v.every(finite);
  let failed = false;
  for (const [i, stage] of r.stages.entries()) {
    const expected = sequence.stages[i];
    const held = sequence.stages.slice(0, i).map((s) => s.case_name);
    if (!stage || stage.case_name !== expected.case_name ||
      stage.load_scale !== (expected.load_scale ?? 1) ||
      !Array.isArray(stage.held_cases) ||
      stage.held_cases.length !== held.length ||
      held.some((name, j) => stage.held_cases[j] !== name) ||
      stage.requested_steps !== steps[i] ||
      !Number.isInteger(stage.completed_steps) || stage.completed_steps < 0 ||
      stage.completed_steps > steps[i] ||
      !Array.isArray(stage.samples) || stage.samples.length !== stage.completed_steps)
      throw bad();
    if (failed) {
      if (stage.status !== "not_run" || stage.completed_steps !== 0) throw bad();
    } else if (stage.status === "failed") {
      if (typeof stage.error !== "string" || !stage.error) throw bad();
      failed = true;
    } else if (stage.status !== "succeeded" || stage.completed_steps !== steps[i])
      throw bad();
    for (const [j, sample] of stage.samples.entries()) {
      if (!sample || !finite(sample.load_factor) ||
          Math.abs(sample.load_factor - (j + 1) / steps[i]) > 1e-8)
        throw bad();
      for (const data of [sample.displacements, sample.reactions]) {
        if (!recordMatches(data, nodeNames) ||
            nodeNames.some((name) => !vector(data[name]))) throw bad();
      }
      const actions = sample.member_end_actions;
      if (!recordMatches(actions, memberNames) ||
          memberNames.some((name) => {
            const ends = actions[name];
            return !ends || [ends.i, ends.j].some(
              (end) => !end || components.some((key) => !finite(end[key])),
            );
          })) throw bad();
    }
  }
  if ((r.status === "succeeded") === failed) throw bad();
  return r;
}
