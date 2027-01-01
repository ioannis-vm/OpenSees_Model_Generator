export type Dimension = "2D Frame" | "3D Frame";
export type Node = { name: string; coordinates: number[] };
export type Section = {
  name: string;
  e_mod: number;
  area: number;
  inertia: number;
  i_y?: number;
  g_mod?: number;
  j_mod?: number;
  weight_per_length?: number;
};
export type Beam = {
  name: string;
  start: string;
  end: string;
  section: string;
};
export type Support = { node: string; dofs: boolean[] };
export type Load = { node: string; values: number[] };
export type MemberLoad = {
  member: string;
  coordinate_system: "global";
  values: number[];
};
export type Case = { name: string; loads: Load[]; member_loads?: MemberLoad[] };
export type LoadCombination = { name: string; factors: Record<string, number> };
export type Project = {
  name: string;
  dimensionality: Dimension;
  units: string;
  nodes: Node[];
  sections: Section[];
  beams: Beam[];
  supports: Support[];
  cases: Case[];
  combinations?: LoadCombination[];
};
export type ViewModel = {
  nodes: Node[];
  elements: {
    name: string;
    type: string;
    nodes: string[];
    render_edges?: number[][];
    render_faces?: number[][];
  }[];
};
export type EndActionComponent = "Fx" | "Fy" | "Fz" | "Mx" | "My" | "Mz";
export type MemberEndActions = {
  i: Partial<Record<EndActionComponent, number>>;
  j: Partial<Record<EndActionComponent, number>>;
};
export type Step = {
  label: string | number;
  displacements: Record<string, number[]>;
  reactions: Record<string, number[]>;
  member_forces?: Record<string, MemberEndActions>;
};
export type AnalysisProvenance = {
  schema_version: 1;
  run_id: string;
  input_sha256: string;
  topology_sha256: string;
  solver_version: string;
  analysis_type: "Static";
  status: "succeeded";
  unit_system: string;
  started_utc: string;
  finished_utc: string;
  completed_steps: number;
  final_load_factor: number;
  analysis_settings: Record<string, unknown>;
};
export type Result = {
  case_name: string;
  unit_system: string;
  model: ViewModel;
  steps: Step[];
  provenance?: AnalysisProvenance | null;
};
export type Selection = { kind: "node" | "element"; name: string };
export type Page =
  | "nodes"
  | "sections"
  | "members"
  | "supports"
  | "loads"
  | "combinations"
  | "results";
export const example: Project = {
  name: "Cantilever · verification model",
  dimensionality: "2D Frame",
  units: "N-m",
  nodes: [
    { name: "N1", coordinates: [0, 0] },
    { name: "N2", coordinates: [0, 3] },
  ],
  sections: [
    {
      name: "S1",
      e_mod: 200e9,
      area: 0.02,
      inertia: 4e-5,
      i_y: 4e-5,
      g_mod: 77e9,
      j_mod: 8e-5,
    },
  ],
  beams: [{ name: "B1", start: "N1", end: "N2", section: "S1" }],
  supports: [{ node: "N1", dofs: [true, true, true] }],
  cases: [
    { name: "WIND", loads: [{ node: "N2", values: [20000, 0, 0] }] },
    { name: "GRAVITY", loads: [{ node: "N2", values: [0, -5000, 0] }] },
  ],
};
export const makeExample = () => structuredClone(example);
export const dofLabels = (dim: Dimension) =>
  dim === "2D Frame"
    ? ["UX", "UZ", "R2D"]
    : ["UX", "UY", "UZ", "RX", "RY", "RZ"];
export const axes = (dim: Dimension) =>
  dim === "2D Frame" ? ["X", "Z"] : ["X", "Y", "Z"];
export const loadLabels = (dim: Dimension) =>
  dim === "2D Frame"
    ? ["FX", "FZ", "M2D"]
    : ["FX", "FY", "FZ", "MX", "MY", "MZ"];
export const viewModel = (project: Project): ViewModel => ({
  nodes: project.nodes,
  elements: project.beams.map((b) => ({
    name: b.name,
    type: "Elastic beam",
    nodes: [b.start, b.end],
  })),
});
export const nextName = (prefix: string, names: string[]) => {
  let i = 1;
  while (names.includes(prefix + i)) i++;
  return prefix + i;
};
export function changeDimension(
  p: Project,
  dimensionality: Dimension,
): Project {
  if (p.dimensionality === dimensionality) return p;
  const to3 = dimensionality === "3D Frame";
  return {
    ...p,
    dimensionality,
    nodes: p.nodes.map((n) => ({
      ...n,
      coordinates: to3
        ? [n.coordinates[0], 0, n.coordinates[1]]
        : [n.coordinates[0], n.coordinates[2]],
    })),
    supports: p.supports.map((s) => ({
      ...s,
      dofs: to3
        ? [s.dofs[0], true, s.dofs[1], true, s.dofs[2], true]
        : [s.dofs[0], s.dofs[2], s.dofs[4]],
    })),
    cases: p.cases.map((c) => ({
      ...c,
      loads: c.loads.map((l) => ({
        ...l,
        values: to3
          ? [l.values[0], 0, l.values[1], 0, -l.values[2], 0]
          : [l.values[0], l.values[2], -l.values[4]],
      })),
      ...(c.member_loads
        ? {
            member_loads: c.member_loads.map((l) => ({
              ...l,
              values: to3
                ? [l.values[0], 0, l.values[1]]
                : [l.values[0], l.values[2]],
            })),
          }
        : {}),
    })),
  };
}
export function validateProject(value: unknown): asserts value is Project {
  if (!value || typeof value !== "object")
    throw Error("Model file must contain an object.");
  const p = value as Project;
  if (
    typeof p.name !== "string" ||
    !p.name.trim() ||
    typeof p.units !== "string" ||
    !p.units.trim() ||
    !["2D Frame", "3D Frame"].includes(p.dimensionality)
  )
    throw Error("Invalid project name, units or dimensionality.");
  if (
    !["nodes", "sections", "beams", "supports", "cases"].every((k) =>
      Array.isArray((p as unknown as Record<string, unknown>)[k]),
    )
  )
    throw Error("Missing model collections.");
  const ndm = axes(p.dimensionality).length,
    ndf = dofLabels(p.dimensionality).length;
  const names = (arr: { name: string }[], label: string) => {
    if (
      arr.some((x) => !x || typeof x.name !== "string" || !x.name.trim()) ||
      new Set(arr.map((x) => x.name)).size !== arr.length
    )
      throw Error("Invalid or duplicate " + label + " name.");
  };
  names(p.nodes, "node");
  names(p.sections, "section");
  names(p.beams, "beam");
  names(p.cases, "case");
  const numericArray = (a: unknown, n: number) =>
    Array.isArray(a) &&
    a.length === n &&
    a.every((x) => typeof x === "number" && Number.isFinite(x));
  if (p.nodes.some((n) => !numericArray(n.coordinates, ndm)))
    throw Error("Invalid node coordinates.");
  if (
    p.sections.some(
      (s) =>
        ![s.e_mod, s.area, s.inertia].every(
          (x) => typeof x === "number" && Number.isFinite(x) && x > 0,
        ),
    )
  )
    throw Error("Section properties must be finite and positive.");
  if (
    p.dimensionality === "3D Frame" &&
    p.sections.some(
      (s) =>
        ![s.i_y, s.g_mod, s.j_mod].every(
          (x) => typeof x === "number" && Number.isFinite(x) && x > 0,
        ),
    )
  )
    throw Error("3D sections require positive Iy, Iz, G and J.");
  const nodes = new Set(p.nodes.map((n) => n.name)),
    sections = new Set(p.sections.map((s) => s.name));
  if (
    p.beams.some(
      (b) =>
        !nodes.has(b.start) ||
        !nodes.has(b.end) ||
        b.start === b.end ||
        !sections.has(b.section),
    )
  )
    throw Error("Invalid beam connectivity or section.");
  const coordinates = new Map(p.nodes.map((n) => [n.name, n.coordinates]));
  const connectivity = new Set<string>();
  for (const beam of p.beams) {
    const a = coordinates.get(beam.start)!,
      b = coordinates.get(beam.end)!;
    if (Math.hypot(...a.map((x, i) => x - b[i])) <= 1e-12)
      throw Error("Zero-length member: " + beam.name + ".");
    const pair = JSON.stringify([beam.start, beam.end].sort());
    if (connectivity.has(pair))
      throw Error("Duplicate member connectivity: " + beam.name + ".");
    connectivity.add(pair);
  }
  if (
    p.supports.some(
      (s) =>
        !nodes.has(s.node) ||
        !Array.isArray(s.dofs) ||
        s.dofs.length !== ndf ||
        s.dofs.some((d) => typeof d !== "boolean"),
    ) ||
    new Set(p.supports.map((s) => s.node)).size !== p.supports.length
  )
    throw Error("Invalid or duplicate supports.");
  if (
    p.cases.some(
      (c) =>
        !Array.isArray(c.loads) ||
        c.loads.some((l) => !nodes.has(l.node) || !numericArray(l.values, ndf)),
    )
  )
    throw Error("Invalid nodal load vector or reference.");
  const beamNames = new Set(p.beams.map((b) => b.name));
  if (
    p.cases.some(
      (c) =>
        c.member_loads !== undefined &&
        (!Array.isArray(c.member_loads) ||
          c.member_loads.some(
            (l) =>
              !l ||
              !beamNames.has(l.member) ||
              l.coordinate_system !== "global" ||
              !numericArray(l.values, ndm),
          )),
    )
  )
    throw Error(
      "Invalid member load. Use finite global force-per-length vectors on existing members.",
    );
  if (p.combinations !== undefined) {
    if (!Array.isArray(p.combinations) || p.combinations.length > 100)
      throw Error(
        "Invalid load combination collection (maximum 100 definitions).",
      );
    names(p.combinations, "combination");
    const caseNames = new Set(p.cases.map((c) => c.name));
    for (const combination of p.combinations) {
      if (
        Object.keys(combination).some(
          (key) => key !== "name" && key !== "factors",
        ) ||
        !combination.factors ||
        typeof combination.factors !== "object" ||
        Array.isArray(combination.factors)
      )
        throw Error("Invalid load combination definition.");
      const factors = Object.entries(combination.factors);
      if (
        !factors.length ||
        factors.length > 50 ||
        !factors.some(([, factor]) => factor !== 0) ||
        factors.some(
          ([name, factor]) =>
            !caseNames.has(name) ||
            typeof factor !== "number" ||
            !Number.isFinite(factor),
        )
      )
        throw Error(
          "Load combinations require finite factors on existing cases and at least one nonzero factor.",
        );
    }
  }
}
/** Rename a model load case and every explicit combination reference atomically. */
export function renameLoadCase(
  project: Project,
  oldName: string,
  newName: string,
): Project {
  if (
    !newName.trim() ||
    !project.cases.some((c) => c.name === oldName) ||
    project.cases.some((c) => c.name === newName && c.name !== oldName)
  )
    throw Error("Load case name must be nonempty and unique.");
  if (oldName === newName) return project;
  return {
    ...project,
    cases: project.cases.map((c) =>
      c.name === oldName ? { ...c, name: newName } : c,
    ),
    ...(project.combinations
      ? {
          combinations: project.combinations.map((c) => ({
            ...c,
            factors: Object.fromEntries(
              Object.entries(c.factors).map(([name, value]) => [
                name === oldName ? newName : name,
                value,
              ]),
            ),
          })),
        }
      : {}),
  };
}
/** Do not silently delete factors when removing a referenced case. */
export function deleteLoadCase(project: Project, name: string): Project {
  if (!project.cases.some((c) => c.name === name))
    throw Error("Load case not found.");
  const references = (project.combinations ?? []).filter((c) =>
    Object.hasOwn(c.factors, name),
  );
  if (references.length)
    throw Error(
      "Remove the case from load combinations first: " +
        references.map((c) => c.name).join(", ") +
        ".",
    );
  return { ...project, cases: project.cases.filter((c) => c.name !== name) };
}
export function isResult(value: unknown): value is Result {
  if (!value || typeof value !== "object") return false;
  const r = value as Result;
  return (
    typeof r.case_name === "string" &&
    typeof r.unit_system === "string" &&
    !!r.model &&
    Array.isArray(r.model.nodes) &&
    Array.isArray(r.model.elements) &&
    Array.isArray(r.steps) &&
    r.steps.length > 0 &&
    r.steps.every((s) => s.displacements && s.reactions)
  );
}

/** A mouse snap from the planar viewport, independent of renderer details. */
export type DrawPoint = {
  coordinates: number[];
  node?: string;
  midpointElement?: string;
};
type DrawResult = { project: Project; selection: Selection; message: string };

/** Apply one complete drawing command. No model arrays are changed in place. */
export function applyDrawing(
  original: Project,
  start: DrawPoint,
  end?: DrawPoint,
  section?: string,
): DrawResult {
  const dimension = axes(original.dimensionality).length;
  if (end && !original.sections.some((s) => s.name === section))
    throw Error("Select an existing elastic section before drawing a member.");
  const points = [start, ...(end ? [end] : [])];
  if (
    points.some(
      (p) =>
        p.coordinates.length !== dimension ||
        !p.coordinates.every(Number.isFinite),
    )
  )
    throw Error(
      "Drawing coordinates must be finite and match the model dimension.",
    );
  const tolerance = Math.max(
    1e-9,
    Number.EPSILON *
      16 *
      Math.max(1, ...points.flatMap((p) => p.coordinates.map(Math.abs))),
  );
  const close = (a: number[], b: number[]) =>
    a.length === dimension &&
    b.length === dimension &&
    Math.hypot(...a.map((x, i) => x - b[i])) <= tolerance;
  if (end && close(start.coordinates, end.coordinates))
    throw Error("Zero-length members are not allowed.");
  const nodes = [...original.nodes],
    beams = [...original.beams];
  let cases = original.cases;
  const splitNames: string[] = [];

  function requireNode(name: string): Node {
    const node = nodes.find((n) => n.name === name);
    if (!node) throw Error("Drawing snap is stale; node no longer exists.");
    return node;
  }
  function existingAt(coords: number[]): Node | undefined {
    const matches = nodes.filter((n) => close(n.coordinates, coords));
    if (matches.length > 1)
      throw Error(
        "Multiple nodes occupy this point. Resolve duplicate nodes before drawing.",
      );
    return matches[0];
  }
  function makeNode(coords: number[]): Node {
    const existing = existingAt(coords);
    if (existing) return existing;
    const node = {
      name: nextName(
        "N",
        nodes.map((n) => n.name),
      ),
      coordinates: [...coords],
    };
    nodes.push(node);
    return node;
  }
  function ensureConnectivity(
    startName: string,
    endName: string,
    skip?: string,
  ) {
    if (
      startName === endName ||
      close(
        requireNode(startName).coordinates,
        requireNode(endName).coordinates,
      )
    )
      throw Error("Zero-length members are not allowed.");
    if (
      beams.some(
        (b) =>
          b.name !== skip &&
          ((b.start === startName && b.end === endName) ||
            (b.start === endName && b.end === startName)),
      )
    )
      throw Error("A member already connects those nodes.");
  }
  function resolve(point: DrawPoint): Node {
    if (point.midpointElement) {
      const index = beams.findIndex((b) => b.name === point.midpointElement);
      if (index < 0)
        throw Error("Drawing snap is stale; member no longer exists.");
      const beam = beams[index],
        a = requireNode(beam.start),
        b = requireNode(beam.end);
      const midpoint = a.coordinates.map(
        (value, i) => value / 2 + b.coordinates[i] / 2,
      );
      if (!close(midpoint, point.coordinates))
        throw Error("Midpoint snap no longer matches its member.");
      const node = makeNode(midpoint);
      ensureConnectivity(beam.start, node.name, beam.name);
      ensureConnectivity(node.name, beam.end, beam.name);
      // Preserve the original name for the first segment so object identity
      // remains useful. Its section is inherited by both connected children.
      const secondName = nextName(
        "B",
        beams.map((v) => v.name),
      );
      beams.splice(
        index,
        1,
        { ...beam, end: node.name },
        { ...beam, name: secondName, start: node.name },
      );
      // Global uniform force per length is unchanged on each child segment.
      // Inheriting its value (not half of it) preserves the total applied
      // distributed load and allows atomic undo/redo of the full operation.
      cases = cases.map((c) => {
        const loads =
          c.member_loads?.filter((l) => l.member === beam.name) ?? [];
        return loads.length
          ? {
              ...c,
              member_loads: [
                ...(c.member_loads ?? []),
                ...loads.map((load) => ({
                  ...load,
                  member: secondName,
                  values: [...load.values],
                })),
              ],
            }
          : c;
      });
      splitNames.push(beam.name + " → " + beam.name + " + " + secondName);
      return node;
    }
    if (point.node) {
      const node = requireNode(point.node);
      if (!close(node.coordinates, point.coordinates))
        throw Error("Endpoint snap no longer matches its node.");
      return node;
    }
    return makeNode(point.coordinates);
  }
  const first = resolve(start);
  let selection: Selection = { kind: "node", name: first.name };
  if (end) {
    const second = resolve(end);
    ensureConnectivity(first.name, second.name);
    const name = nextName(
      "B",
      beams.map((b) => b.name),
    );
    beams.push({
      name,
      start: first.name,
      end: second.name,
      section: section!,
    });
    selection = { kind: "element", name };
  }
  const changed =
    nodes.length !== original.nodes.length ||
    beams.length !== original.beams.length;
  return {
    project: changed ? { ...original, nodes, beams, cases } : original,
    selection,
    message:
      (changed ? (end ? "Drew member " : "Drew node ") : "Reused node ") +
      selection.name +
      (splitNames.length
        ? " · Connected midpoint split: " + splitNames.join(", ")
        : ""),
  };
}
