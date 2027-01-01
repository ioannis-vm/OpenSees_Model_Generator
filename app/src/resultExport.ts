/** Traceable result payloads for engineering post-processing, not design checks. */
import {
  type Result,
  type Dimension,
  type EndActionComponent,
  dofLabels,
  loadLabels,
} from "./model";
import { type ProjectDocument } from "./projectDocument";
import { type PointKind, isPointKind, pointComponents, pointConventions, pointRows } from "./pointResponses";

export type ResultKind = "displacements" | "reactions" | "member_forces" | "element_nodal_actions" | PointKind;
export const forceComponents = (dimension: Dimension): EndActionComponent[] =>
  dimension === "2D Frame"
    ? ["Fx", "Fy", "Mz"]
    : ["Fx", "Fy", "Fz", "Mx", "My", "Mz"];
export const resultConvention = {
  ...pointConventions,
  displacements: "Global nodal translations and rotations; unscaled",
  reactions: "Global nodal reactions; native resisting sign",
  element_nodal_actions: "Native global element nodal resisting forces and moments; NOT stress, section forces, or nodal reactions",
  member_forces:
    "Native local nodal-end resisting actions (i/j); NOT section-force sign convention",
} as const;

/** Ensure result geometry, names, selected case, units, and step count match
 * this document before displaying or exporting any engineering demand. */
export function validateAnalysisResponse(
  document: ProjectDocument,
  result: Result,
): void {
  const { project, analysis } = document;
  if (
    result.case_name !== analysis.caseName ||
    result.unit_system !== project.units ||
    result.steps.length !== analysis.steps
  )
    throw Error(
      "Analysis response does not match the requested case, units, or completed step count.",
    );
  const expectedNodes = new Map(
    project.nodes.map((n) => [n.name, n.coordinates]),
  );
  const expectedBeams = new Map(
    project.beams.map((b) => [b.name, [b.start, b.end]]),
  );
  const expectedNative = new Map<string, {type: string; nodes: string[]}>([
    ...(project.shells ?? []).map((e) => [e.name, {type: "ShellMITC4", nodes: e.nodes}] as const),
    ...(project.bricks ?? []).map((e) => [e.name, {type: "stdBrick", nodes: e.nodes}] as const),
  ]);
  const expectedCount = expectedBeams.size + expectedNative.size;
  const vectorsMatch = (a: unknown, b: number[]) =>
    Array.isArray(a) &&
    a.length === b.length &&
    a.every(
      (v, i) => typeof v === "number" && Number.isFinite(v) && v === b[i],
    );
  if (
    result.model.nodes.length !== expectedNodes.size ||
    new Set(result.model.nodes.map((n) => n.name)).size !==
      expectedNodes.size ||
    result.model.nodes.some(
      (n) =>
        !expectedNodes.has(n.name) ||
        !vectorsMatch(n.coordinates, expectedNodes.get(n.name)!),
    )
  )
    throw Error(
      "Analysis response node geometry does not match the input model.",
    );
  if (
    result.model.elements.length !== expectedCount ||
    new Set(result.model.elements.map((e) => e.name)).size !==
      expectedCount ||
    result.model.elements.some((e) => {
      const native = expectedNative.get(e.name);
      const expected = native?.nodes ?? expectedBeams.get(e.name);
      return (
        !expected ||
        !Array.isArray(e.nodes) ||
        e.nodes.length !== expected.length ||
        (native !== undefined && e.type !== native.type) ||
        (native === undefined && ["ShellMITC4", "stdBrick"].includes(e.type)) ||
        e.nodes.some((n, i) => n !== expected[i])
      );
    })
  )
    throw Error(
      "Analysis response member connectivity does not match the input model.",
    );
  const ndf = dofLabels(project.dimensionality).length;
  const validVector = (v: unknown): boolean =>
    Array.isArray(v) &&
    v.length === ndf &&
    v.every((x) => typeof x === "number" && Number.isFinite(x));
  for (const step of result.steps) {
    if (!(typeof step.label === "string" || typeof step.label === "number"))
      throw Error("Analysis step has no valid recorded label.");
    for (const data of [step.displacements, step.reactions]) {
      if (
        Object.keys(data).length !== expectedNodes.size ||
        [...expectedNodes.keys()].some((name) => !validVector(data[name]))
      )
        throw Error("Analysis response has incomplete or invalid nodal data.");
    }
    const nativeActions = step.element_nodal_actions;
    const validMap = (v: unknown): v is Record<string, unknown> =>
      typeof v === "object" && v !== null && !Array.isArray(v);
    const exactKeys = (v: Record<string, unknown>, names: string[]) =>
      Object.keys(v).length === names.length &&
      names.every((name) => Object.hasOwn(v, name));
    if (nativeActions !== undefined || expectedNative.size) {
      if (!validMap(nativeActions) ||
          !exactKeys(nativeActions, [...expectedNative.keys()]) ||
          [...expectedNative].some(([name, element]) => {
            const data = nativeActions[name];
            return !validMap(data) || !exactKeys(data, element.nodes) ||
              element.nodes.some((node) => !validVector(data[node]));
          })) {
        throw Error("Analysis response has missing, unexpected or invalid native element nodal actions.");
      }
    }
    // Both native response vectors are required for every matching continuum
    // element; native point numbering and completeness are validated before display.
    for (const [data, type, count, width, fields] of [
      [step.shell_point_responses, "ShellMITC4", 4, 8, ["resultants", "deformations"]],
      [step.brick_point_responses, "stdBrick", 8, 6, ["stresses", "strains"]],
    ] as const) {
      const names = [...expectedNative].filter(([, e]) => e.type === type).map(([name]) => name);
      if (data === undefined && names.length === 0) continue;
      if (!validMap(data) || !exactKeys(data, names) || names.some(name => {
        const points = data[name];
        return !Array.isArray(points) || points.length !== count ||
          points.some((p, index) => !validMap(p) || p.point !== index + 1 ||
            fields.some(field => {
              const v = (p as Record<string, unknown>)[field];
              return !Array.isArray(v) || v.length !== width ||
                v.some(x => typeof x !== "number" || !Number.isFinite(x));
            }));
      })) throw Error("Analysis response has missing, unexpected or invalid native integration-point responses.");
    }
    if ((step.member_forces && Object.keys(step.member_forces).length) || (expectedNative.size && expectedBeams.size)) {
      const keys = forceComponents(project.dimensionality);
      if (
        Object.keys(step.member_forces ?? {}).length !== expectedBeams.size ||
        [...expectedBeams.keys()].some((name) => {
          const actions = step.member_forces?.[name];
          return (
            !actions ||
            [actions.i, actions.j].some(
              (end) =>
                !end ||
                keys.some(
                  (k) => typeof end[k] !== "number" || !Number.isFinite(end[k]),
                ),
            )
          );
        })
      )
        throw Error(
          "Analysis response has incomplete or invalid local member-end actions.",
        );
    }
  }
  const p = result.provenance;
  if (p) {
    if (
      p.schema_version !== 1 ||
      p.status !== "succeeded" ||
      p.unit_system !== project.units ||
      p.completed_steps !== analysis.steps ||
      !Number.isFinite(p.final_load_factor) ||
      Math.abs(p.final_load_factor - 1) > 1e-7 ||
      !/^[a-f0-9]{64}$/i.test(p.input_sha256) ||
      !/^[a-f0-9]{64}$/i.test(p.topology_sha256) ||
      typeof p.solver_version !== "string" ||
      typeof p.run_id !== "string"
    )
      throw Error(
        "Analysis provenance does not establish a completed matching solve.",
      );
  }
}

/** The analysis record includes the exact request sent to the local API and
 * its complete returned response, including native solver provenance. */
export function serializeAnalysisRecord(
  document: ProjectDocument,
  result: Result,
): string {
  validateAnalysisResponse(document, result);
  return JSON.stringify(
    {
      format: "osmg-studio-analysis",
      version: 1,
      request: {
        ...document.project,
        case_name: document.analysis.caseName,
        steps: document.analysis.steps,
      },
      response: result,
    },
    null,
    2,
  );
}

/** Escape spreadsheet formula-like string fields; numeric values remain raw. */
function csvCell(value: string | number | undefined): string {
  if (value === undefined) return "";
  if (typeof value === "number") return String(value);
  const safe = /^[\t\r\n ]*[=+\-@]/.test(value) ? "'" + value : value;
  return '"' + safe.replace(/"/g, '""') + '"';
}
export function resultCsv(
  document: ProjectDocument,
  result: Result,
  index: number,
  kind: ResultKind,
): string {
  validateAnalysisResponse(document, result);
  const step = result.steps[index];
  if (!step) throw Error("Requested recorded step does not exist.");
  if (isPointKind(kind)) {
    const rows = pointRows(step, kind);
    if (!rows.length) throw Error("No native integration-point responses were recorded at this step.");
    const header = ["run_id","input_sha256","case_name","recorded_step","step_label","unit_system",
      "result_type","object_name","integration_point","convention","component","component_unit","value"];
    const prefix = [result.provenance?.run_id ?? "",result.provenance?.input_sha256 ?? "",
      result.case_name,index+1,String(step.label),result.unit_system,kind];
    const body = rows.flatMap(row => pointComponents[kind].map((c,i) =>
      [...prefix,row.element,row.point,resultConvention[kind],c.name,c.unit,row.values[i]]));
    return [header,...body].map(row => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
  }
  const components =
    kind === "member_forces"
      ? forceComponents(document.project.dimensionality)
      : kind === "displacements"
        ? dofLabels(document.project.dimensionality)
        : loadLabels(document.project.dimensionality);
  const header = [
    "run_id",
    "input_sha256",
    "case_name",
    "recorded_step",
    "step_label",
    "unit_system",
    "result_type",
    "object_name",
    kind === "element_nodal_actions" ? "node_name" : "end",
    "convention",
    ...components,
  ];
  const prefix = [
    result.provenance?.run_id ?? "",
    result.provenance?.input_sha256 ?? "",
    result.case_name,
    index + 1,
    String(step.label),
    result.unit_system,
    kind,
  ];
  let rows: (string | number | undefined)[][] = [];
  if (kind === "member_forces") {
    if (!step.member_forces || !Object.keys(step.member_forces).length)
      throw Error("No native member-end actions were recorded at this step.");
    rows = Object.entries(step.member_forces).flatMap(([name, actions]) =>
      ["i", "j"].map((end) => [
        ...prefix,
        name,
        end,
        resultConvention[kind],
        ...forceComponents(document.project.dimensionality).map(
          (k) => actions[end as "i" | "j"][k],
        ),
      ]),
    );
  } else if (kind === "element_nodal_actions") {
    if (!step.element_nodal_actions || !Object.keys(step.element_nodal_actions).length)
      throw Error("No native element nodal actions were recorded at this step.");
    rows = result.model.elements.filter(e => Object.hasOwn(step.element_nodal_actions!, e.name))
      .flatMap(e => e.nodes.map(node => [
        ...prefix, e.name, node, resultConvention[kind],
        ...step.element_nodal_actions![e.name][node],
      ]));
  } else {
    rows = Object.entries(step[kind]).map(([name, values]) => [
      ...prefix,
      name,
      "",
      resultConvention[kind],
      ...values,
    ]);
  }
  return (
    [header, ...rows].map((row) => row.map(csvCell).join(",")).join("\r\n") +
    "\r\n"
  );
}
