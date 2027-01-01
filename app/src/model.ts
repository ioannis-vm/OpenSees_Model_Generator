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
};
export type Beam = {
  name: string;
  start: string;
  end: string;
  section: string;
};
export type Support = { node: string; dofs: boolean[] };
export type Load = { node: string; values: number[] };
export type Case = { name: string; loads: Load[] };
export type Project = {
  name: string;
  dimensionality: Dimension;
  units: string;
  nodes: Node[];
  sections: Section[];
  beams: Beam[];
  supports: Support[];
  cases: Case[];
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
export type Step = {
  label: string | number;
  displacements: Record<string, number[]>;
  reactions: Record<string, number[]>;
};
export type Result = {
  case_name: string;
  unit_system: string;
  model: ViewModel;
  steps: Step[];
};
export type Selection = { kind: "node" | "element"; name: string };
export type Page =
  "nodes" | "sections" | "members" | "supports" | "loads" | "results";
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
    })),
  };
}
export function validateProject(value: unknown): asserts value is Project {
  if (!value || typeof value !== "object")
    throw Error("Model file must contain an object.");
  const p = value as Project;
  if (
    typeof p.name !== "string" ||
    typeof p.units !== "string" ||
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
    !p.cases.length ||
    p.cases.some(
      (c) =>
        !Array.isArray(c.loads) ||
        c.loads.some(
          (l) => !nodes.has(l.node) || !numericArray(l.values, ndf),
        ) ||
        new Set(c.loads.map((l) => l.node)).size !== c.loads.length,
    )
  )
    throw Error(
      "Invalid or duplicate nodal loads; at least one case is required.",
    );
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
