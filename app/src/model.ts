import { validateNativeModel, hasNativeElements, hasNativeProperties } from "./nativeModel";
export { hasNativeElements, hasNativeProperties, nativeElementNodeReferences } from "./nativeModel";
export type Dimension = "2D Frame" | "3D Frame" | "3D Solid";
export type ShellSection = { name: string; e_mod: number; poisson: number; thickness: number };
export type SolidMaterial = { name: string; e_mod: number; poisson: number };
export type Shell = { name: string; nodes: string[]; section: string };
export type Brick = { name: string; nodes: string[]; material: string };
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
export type FrameTransformation = "Linear" | "PDelta" | "Corotational";
export const transformations: FrameTransformation[] = [
  "Linear",
  "PDelta",
  "Corotational",
];
export type Beam = {
  name: string;
  start: string;
  end: string;
  section: string;
  transf_type?: FrameTransformation;
  angle?: number;
};
export type Support = { node: string; dofs: boolean[] };
export type Load = { node: string; values: number[] };
export type MemberLoad = {
  member: string;
  coordinate_system: "global";
  values: number[];
};
export type LoadAssignments = { loads: Load[]; member_loads?: MemberLoad[] };
export type LoadPattern = { name: string } & LoadAssignments;
export type Case = {
  name: string;
  pattern_factors?: Record<string, number>;
} & LoadAssignments;
export type LoadCombination = { name: string; factors: Record<string, number> };
export type NodalMass = { node: string; values: number[] };
export type MassSource = { name: string; masses: NodalMass[] };
export type ModalCase = {
  name: string;
  mass_source: string;
  num_modes: number;
};
export type ResponseSpectrumCase = {
  name: string;
  modal_case: string;
  excitation_dof: number;
  periods: number[];
  accelerations: number[];
};
export type SequenceStage = { case_name: string; load_scale?: number };
export type SequenceCase = { name: string; stages: SequenceStage[] };
export type ReferenceGrid = { axis: "X" | "Y" | "Z"; lines: { name: string; coordinate: number }[] };
export type Project = {
  name: string;
  dimensionality: Dimension;
  units: string;
  reference_grids?: ReferenceGrid[];
  nodes: Node[];
  sections: Section[];
  beams: Beam[];
  shell_sections?: ShellSection[];
  shells?: Shell[];
  solid_materials?: SolidMaterial[];
  bricks?: Brick[];
  supports: Support[];
  cases: Case[];
  load_patterns?: LoadPattern[];
  combinations?: LoadCombination[];
  mass_sources?: MassSource[];
  modal_cases?: ModalCase[];
  sequence_cases?: SequenceCase[];
  response_spectrum_cases?: ResponseSpectrumCase[];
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
export type ShellPointResponse = { point: number; resultants: number[]; deformations: number[] };
export type BrickPointResponse = { point: number; stresses: number[]; strains: number[] };
export type Step = {
  label: string | number;
  displacements: Record<string, number[]>;
  reactions: Record<string, number[]>;
  member_forces?: Record<string, MemberEndActions>;
  element_nodal_actions?: Record<string, Record<string, number[]>>;
  shell_point_responses?: Record<string, ShellPointResponse[]>;
  brick_point_responses?: Record<string, BrickPointResponse[]>;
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
  | "native"
  | "supports"
  | "loads"
  | "patterns"
  | "combinations"
  | "dynamics"
  | "sequences"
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
    : dim === "3D Solid" ? ["UX", "UY", "UZ"] : ["UX", "UY", "UZ", "RX", "RY", "RZ"];
export const axes = (dim: Dimension) =>
  dim === "2D Frame" ? ["X", "Z"] : ["X", "Y", "Z"];
export const loadLabels = (dim: Dimension) =>
  dim === "2D Frame"
    ? ["FX", "FZ", "M2D"]
    : dim === "3D Solid" ? ["FX", "FY", "FZ"] : ["FX", "FY", "FZ", "MX", "MY", "MZ"];
export const viewModel = (project: Project): ViewModel => ({
  nodes: project.nodes,
  elements: [...project.beams.map((b) => ({
    name: b.name,
    type: "Elastic beam",
    nodes: [b.start, b.end],
  })), ...((project.shells ?? []).map(e => ({name:e.name,type:"ShellMITC4",nodes:e.nodes}))),
  ...((project.bricks ?? []).map(e => ({name:e.name,type:"stdBrick",nodes:e.nodes})))],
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
  if (p.dimensionality === "3D Solid" || dimensionality === "3D Solid") {
    if (p.nodes.length || p.sections.length || p.beams.length || p.supports.length ||
        hasNativeElements(p) || hasNativeProperties(p) || p.cases.some(c=> c.loads.length || c.member_loads?.length) ||
        p.load_patterns?.some(c=>c.loads.length || c.member_loads?.length) ||
        p.mass_sources?.length || p.modal_cases?.length || p.response_spectrum_cases?.length ||
        p.sequence_cases?.length || p.combinations?.length)
      throw Error("Solid/frame conversion is only available for blank models. Create a new blank Solid model instead.");
    if (dimensionality === "2D Frame" && p.reference_grids?.some(g=>g.axis==="Y"))
      throw Error("Remove the Y reference grid before converting to 2D.");
    return {...p,dimensionality};
  }
  if (hasNativeElements(p) || hasNativeProperties(p))
    throw Error("Remove native element and property definitions before changing dimensionality.");
  if (
    (p.mass_sources?.length ?? 0) ||
    (p.modal_cases?.length ?? 0) ||
    (p.response_spectrum_cases?.length ?? 0)
  )
    throw Error(
      "Dimension conversion is unavailable while mass, modal or spectrum definitions exist. Revise those definitions before converting the model.",
    );
  const to3 = dimensionality === "3D Frame";
  if (!to3 && p.reference_grids?.some(grid => grid.axis === "Y"))
    throw Error("Remove the Y reference grid before converting to 2D.");
  const negate = (value: number) => (value === 0 ? 0 : -value);
  const changeOwner = <T extends LoadAssignments>(c: T): T => ({
    ...c,
    loads: c.loads.map((l) => ({
      ...l,
      values: to3
        ? [l.values[0], 0, l.values[1], 0, negate(l.values[2]), 0]
        : [l.values[0], l.values[2], negate(l.values[4])],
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
  });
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
    beams: p.beams.map((b) => (to3 ? b : { ...b, angle: 0 })),
    cases: p.cases.map(changeOwner),
    ...(p.load_patterns
      ? { load_patterns: p.load_patterns.map(changeOwner) }
      : {}),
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
    !["2D Frame", "3D Frame", "3D Solid"].includes(p.dimensionality)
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
  const grids = p.reference_grids;
  if (grids !== undefined) {
    if (!Array.isArray(grids) || grids.length > 3 || grids.some(grid =>
      !grid || !axes(p.dimensionality).includes(grid.axis) ||
      Object.keys(grid).some(k => k !== "axis" && k !== "lines") ||
      !Array.isArray(grid.lines) || !grid.lines.length || grid.lines.length > 250 ||
      grid.lines.some((line, i) => !line || typeof line.name !== "string" ||
        !line.name.trim() || line.name !== line.name.trim() || line.name.length > 80 ||
        /[<>:"/\\|?*\x00-\x1f\x7f]/.test(line.name) ||
        Object.keys(line).some(k => k !== "name" && k !== "coordinate") ||
        typeof line.coordinate !== "number" || !Number.isFinite(line.coordinate) ||
        (i > 0 && (!(line.coordinate > grid.lines[i-1].coordinate) ||
          !Number.isFinite(line.coordinate - grid.lines[i-1].coordinate)))) ||
      new Set(grid.lines.map(line => line.name)).size !== grid.lines.length) ||
      new Set(grids.map(grid => grid.axis)).size !== grids.length)
      throw Error("Invalid reference grid: unique axes, named finite increasing ordinates required.");
  }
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
    p.sections.some(
      (s) =>
        s.weight_per_length !== undefined &&
        (!Number.isFinite(s.weight_per_length) || s.weight_per_length < 0),
    )
  )
    throw Error("Section weight per length must be finite and nonnegative.");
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
  validateNativeModel(p, coordinates);
  const connectivity = new Set<string>();
  for (const beam of p.beams) {
    if (
      (beam.transf_type !== undefined &&
        !transformations.includes(beam.transf_type)) ||
      (beam.angle !== undefined &&
        (typeof beam.angle !== "number" || !Number.isFinite(beam.angle))) ||
      (ndm === 2 && (beam.angle ?? 0) !== 0)
    )
      throw Error(
        "Invalid frame transformation or local angle on " +
          beam.name +
          ". A 2D angle must be zero.",
      );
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
  const patterns = p.load_patterns === undefined ? [] : p.load_patterns;
  if (!Array.isArray(patterns) || patterns.length > 50)
    throw Error("Invalid load patterns (maximum 50).");
  names(patterns, "load pattern");
  const patternNames = new Set(patterns.map((p) => p.name));
  const owners: LoadAssignments[] = [...p.cases, ...patterns];
  if (
    owners.some(
      (c) =>
        !Array.isArray(c.loads) ||
        c.loads.length > 1000 ||
        c.loads.some(
          (l) => !l || !nodes.has(l.node) || !numericArray(l.values, ndf),
        ),
    )
  )
    throw Error("Invalid nodal load vector or reference.");
  const beamMap = new Map(p.beams.map((b) => [b.name, b]));
  if (
    owners.some(
      (c) =>
        c.member_loads !== undefined &&
        (!Array.isArray(c.member_loads) ||
          c.member_loads.length > 2000 ||
          c.member_loads.some(
            (l) =>
              !l ||
              !beamMap.has(l.member) ||
              l.coordinate_system !== "global" ||
              !numericArray(l.values, ndm) ||
              (beamMap.get(l.member)?.transf_type ?? "Linear") !== "Linear",
          )),
    )
  )
    throw Error(
      "Invalid member load: use finite global force-per-length vectors on existing Linear members.",
    );
  if (
    owners.reduce(
      (count, owner) =>
        count + owner.loads.length + (owner.member_loads?.length ?? 0),
      0,
    ) > 10000
  )
    throw Error("The model exceeds 10,000 load assignments.");
  for (const c of p.cases) {
    if (c.pattern_factors === undefined) continue;
    if (
      !c.pattern_factors ||
      typeof c.pattern_factors !== "object" ||
      Array.isArray(c.pattern_factors)
    )
      throw Error("Invalid case pattern factor map.");
    const factors = Object.entries(c.pattern_factors);
    if (
      factors.length > 50 ||
      factors.some(
        ([name, value]) =>
          !patternNames.has(name) ||
          typeof value !== "number" ||
          !Number.isFinite(value),
      )
    )
      throw Error(
        "Load case pattern factors must be finite and reference existing patterns.",
      );
    if (factors.length && (c.loads.length || (c.member_loads?.length ?? 0)))
      throw Error(
        "A load case cannot mix inline assignments and referenced patterns.",
      );
  }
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
  const masses = p.mass_sources === undefined ? [] : p.mass_sources;
  const modal = p.modal_cases === undefined ? [] : p.modal_cases;
  const spectra =
    p.response_spectrum_cases === undefined ? [] : p.response_spectrum_cases;
  if (
    !Array.isArray(masses) ||
    !Array.isArray(modal) ||
    !Array.isArray(spectra) ||
    [masses, modal, spectra].some((list) => list.length > 50)
  )
    throw Error(
      "Invalid dynamic definitions; each collection accepts up to 50 definitions.",
    );
  names(masses, "mass source");
  names(modal, "modal case");
  names(spectra, "response spectrum case");
  const sequences = p.sequence_cases === undefined ? [] : p.sequence_cases;
  if (!Array.isArray(sequences) || sequences.length > 50)
    throw Error("Invalid sequence cases (maximum 50).");
  names(sequences, "sequence case");
  const staticNames = new Set(p.cases.map((c) => c.name));
  for (const sequence of sequences) {
    if (
      Object.keys(sequence).some((key) => key !== "name" && key !== "stages") ||
      sequence.name.length > 80 ||
      /[<>:"/\\|?*\x00-\x1f\x7f]/.test(sequence.name) ||
      !Array.isArray(sequence.stages) ||
      sequence.stages.length < 1 ||
      sequence.stages.length > 50 ||
      sequence.stages.some(
        (stage) =>
          !stage ||
          Object.keys(stage).some(
            (key) => key !== "case_name" && key !== "load_scale",
          ) ||
          !staticNames.has(stage.case_name) ||
          (stage.load_scale !== undefined &&
            (typeof stage.load_scale !== "number" ||
              !Number.isFinite(stage.load_scale) ||
              stage.load_scale === 0)),
      ) ||
      new Set(sequence.stages.map((stage) => stage.case_name)).size !==
        sequence.stages.length
    )
      throw Error(
        "Sequence cases require ordered distinct existing static cases with finite nonzero signed load scales, without run settings.",
      );
  }
  const allNames = [...p.cases, ...modal, ...spectra, ...sequences].map((c) => c.name);
  if (new Set(allNames).size !== allNames.length)
    throw Error(
      "Static, modal, response spectrum and sequence case names must be unique together.",
    );
  if (
    masses.some(
      (source) =>
        !Array.isArray(source.masses) ||
        source.masses.length > 1000 ||
        source.masses.some(
          (m) =>
            !m ||
            !nodes.has(m.node) ||
            !numericArray(m.values, ndf) ||
            m.values.some((value) => value < 0),
        ) ||
        new Set(source.masses.map((m) => m.node)).size !== source.masses.length,
    ) ||
    masses.reduce((count, source) => count + source.masses.length, 0) > 10000
  )
    throw Error(
      "Mass sources require unique existing nodes and finite nonnegative translational/rotary mass values.",
    );
  const massNames = new Set(masses.map((s) => s.name)),
    modalNames = new Set(modal.map((c) => c.name));
  if (
    modal.some(
      (c) =>
        !massNames.has(c.mass_source) ||
        !Number.isInteger(c.num_modes) ||
        c.num_modes < 1 ||
        c.num_modes > 100,
    )
  )
    throw Error("Modal cases require an existing mass source and 1–100 modes.");
  if (
    spectra.some(
      (c) =>
        !modalNames.has(c.modal_case) ||
        !Number.isInteger(c.excitation_dof) ||
        c.excitation_dof < 1 ||
        c.excitation_dof > ndm ||
        !Array.isArray(c.periods) ||
        !Array.isArray(c.accelerations) ||
        c.periods.length < 2 ||
        c.periods.length > 2000 ||
        c.periods.length !== c.accelerations.length ||
        c.periods.some(
          (x, i) =>
            typeof x !== "number" ||
            !Number.isFinite(x) ||
            x < 0 ||
            (i > 0 && x <= c.periods[i - 1]),
        ) ||
        c.accelerations.some(
          (x) => typeof x !== "number" || !Number.isFinite(x) || x < 0,
        ),
    )
  )
    throw Error(
      "Response spectrum definitions require an existing modal case, translational excitation DOF and paired nonnegative ordinates with strictly increasing periods.",
    );
}
export function allAnalysisCaseNames(project: Project): string[] {
  return [
    ...project.cases,
    ...(project.modal_cases ?? []),
    ...(project.response_spectrum_cases ?? []),
    ...(project.sequence_cases ?? []),
  ].map((c) => c.name);
}
export function renameMassSource(
  project: Project,
  oldName: string,
  newName: string,
): Project {
  const list = project.mass_sources ?? [];
  if (
    !newName.trim() ||
    !list.some((s) => s.name === oldName) ||
    list.some((s) => s.name === newName && s.name !== oldName)
  )
    throw Error("Mass source name must be nonempty and unique.");
  return {
    ...project,
    mass_sources: list.map((s) =>
      s.name === oldName ? { ...s, name: newName } : s,
    ),
    ...(project.modal_cases
      ? {
          modal_cases: project.modal_cases.map((c) =>
            c.mass_source === oldName ? { ...c, mass_source: newName } : c,
          ),
        }
      : {}),
  };
}
export function deleteMassSource(project: Project, name: string): Project {
  if (project.modal_cases?.some((c) => c.mass_source === name))
    throw Error(
      "Remove references from modal cases before deleting this mass source.",
    );
  return {
    ...project,
    mass_sources: (project.mass_sources ?? []).filter((s) => s.name !== name),
  };
}
export function replaceModalCase(
  project: Project,
  oldName: string | undefined,
  next: ModalCase,
): Project {
  if (
    !next.name.trim() ||
    allAnalysisCaseNames(project).some((n) => n === next.name && n !== oldName)
  )
    throw Error(
      "Analysis case name must be unique across static, modal and spectrum definitions.",
    );
  const modal_cases = oldName
    ? (project.modal_cases ?? []).map((c) => (c.name === oldName ? next : c))
    : [...(project.modal_cases ?? []), next];
  const updated = {
    ...project,
    modal_cases,
    ...(project.response_spectrum_cases
      ? {
          response_spectrum_cases: project.response_spectrum_cases.map((c) =>
            c.modal_case === oldName ? { ...c, modal_case: next.name } : c,
          ),
        }
      : {}),
  };
  validateProject(updated);
  return updated;
}
export function deleteModalCase(project: Project, name: string): Project {
  if (project.response_spectrum_cases?.some((c) => c.modal_case === name))
    throw Error(
      "Remove references from spectrum cases before deleting this modal case.",
    );
  return {
    ...project,
    modal_cases: (project.modal_cases ?? []).filter((c) => c.name !== name),
  };
}
export function replaceSpectrumCase(
  project: Project,
  oldName: string | undefined,
  next: ResponseSpectrumCase,
): Project {
  if (
    !next.name.trim() ||
    allAnalysisCaseNames(project).some((n) => n === next.name && n !== oldName)
  )
    throw Error(
      "Analysis case name must be unique across static, modal and spectrum definitions.",
    );
  const response_spectrum_cases = oldName
    ? (project.response_spectrum_cases ?? []).map((c) =>
        c.name === oldName ? next : c,
      )
    : [...(project.response_spectrum_cases ?? []), next];
  const updated = { ...project, response_spectrum_cases };
  validateProject(updated);
  return updated;
}
export function hasPatternFactors(c: Case | undefined): boolean {
  return !!c?.pattern_factors && Object.keys(c.pattern_factors).length > 0;
}
export function renameLoadPattern(
  project: Project,
  oldName: string,
  newName: string,
): Project {
  const patterns = project.load_patterns ?? [];
  if (
    !newName.trim() ||
    !patterns.some((p) => p.name === oldName) ||
    patterns.some((p) => p.name === newName && p.name !== oldName)
  )
    throw Error("Load pattern name must be nonempty and unique.");
  if (oldName === newName) return project;
  return {
    ...project,
    load_patterns: patterns.map((p) =>
      p.name === oldName ? { ...p, name: newName } : p,
    ),
    cases: project.cases.map((c) =>
      c.pattern_factors
        ? {
            ...c,
            pattern_factors: Object.fromEntries(
              Object.entries(c.pattern_factors).map(([name, value]) => [
                name === oldName ? newName : name,
                value,
              ]),
            ),
          }
        : c,
    ),
  };
}
export function deleteLoadPattern(project: Project, name: string): Project {
  const patterns = project.load_patterns ?? [];
  if (!patterns.some((p) => p.name === name))
    throw Error("Load pattern not found.");
  const references = project.cases.filter(
    (c) => c.pattern_factors && Object.hasOwn(c.pattern_factors, name),
  );
  if (references.length)
    throw Error(
      "Remove the pattern reference from load cases first: " +
        references.map((c) => c.name).join(", ") +
        ".",
    );
  return { ...project, load_patterns: patterns.filter((p) => p.name !== name) };
}
export function loadOwners(project: Project): LoadAssignments[] {
  return [...project.cases, ...(project.load_patterns ?? [])];
}

/** Actual case load preview, with the same explicit global pattern factors
 * as the native backend. This computes applied loads, not solver results. */
export function effectiveCaseLoads(project: Project, c: Case): LoadAssignments {
  if (!hasPatternFactors(c))
    return { loads: c.loads, member_loads: c.member_loads ?? [] };
  const nodal = new Map<string, number[]>(),
    member = new Map<string, number[]>();
  function sum(
    target: Map<string, number[]>,
    name: string,
    values: number[],
    factor: number,
  ) {
    const previous = target.get(name) ?? values.map(() => 0);
    const next = values.map((value, i) => previous[i] + value * factor);
    if (next.some((v) => !Number.isFinite(v)))
      throw Error("Scaled load exceeds finite numeric range.");
    target.set(name, next);
  }
  for (const [name, factor] of Object.entries(c.pattern_factors ?? {})) {
    const pattern = project.load_patterns?.find((p) => p.name === name);
    if (!pattern) throw Error("Unknown load pattern: " + name);
    for (const load of pattern.loads)
      sum(nodal, load.node, load.values, factor);
    for (const load of pattern.member_loads ?? [])
      sum(member, load.member, load.values, factor);
  }
  return {
    loads: [...nodal].map(([node, values]) => ({ node, values })),
    member_loads: [...member].map(([member, values]) => ({
      member,
      coordinate_system: "global",
      values,
    })),
  };
}

/** Atomic member edit preserving distributed-load references. */
export function replaceMember(
  project: Project,
  oldName: string,
  next: Beam,
): Project {
  const old = project.beams.find((b) => b.name === oldName);
  if (
    !old ||
    !next.name.trim() ||
    project.beams.some((b) => b.name === next.name && b.name !== oldName)
  )
    throw Error("Member name must be unique and nonempty.");
  if (
    (next.transf_type ?? "Linear") !== "Linear" &&
    loadOwners(project).some((c) =>
      c.member_loads?.some((l) => l.member === oldName),
    )
  )
    throw Error(
      "Non-Linear member transformations do not support uniform member loads. Remove those loads first.",
    );
  // An optional default should not create a model edit merely because a
  // property dialog was opened and confirmed without changing it.
  next = { ...next };
  if (old.transf_type === undefined && next.transf_type === "Linear")
    delete next.transf_type;
  if (old.angle === undefined && next.angle === 0) delete next.angle;
  const mapOwner = <T extends LoadAssignments>(owner: T): T =>
    owner.member_loads
      ? {
          ...owner,
          member_loads: owner.member_loads.map((l) =>
            l.member === oldName ? { ...l, member: next.name } : l,
          ),
        }
      : owner;
  const updated = {
    ...project,
    beams: project.beams.map((b) => (b.name === oldName ? next : b)),
    cases: project.cases.map(mapOwner),
    ...(project.load_patterns
      ? { load_patterns: project.load_patterns.map(mapOwner) }
      : {}),
  };
  validateProject(updated);
  return updated;
}
export function replaceSequenceCase(
  project: Project,
  originalName: string | undefined,
  sequence: SequenceCase,
): Project {
  if (originalName !== undefined &&
    !project.sequence_cases?.some((c) => c.name === originalName))
    throw Error("Sequence case not found.");
  const sequence_cases =
    originalName === undefined
      ? [...(project.sequence_cases ?? []), sequence]
      : (project.sequence_cases ?? []).map((c) =>
          c.name === originalName ? sequence : c,
        );
  const updated = { ...project, sequence_cases };
  validateProject(updated);
  return updated;
}
export function deleteSequenceCase(project: Project, name: string): Project {
  return {
    ...project,
    sequence_cases: (project.sequence_cases ?? []).filter((c) => c.name !== name),
  };
}
/** Rename a model load case and every explicit combination and sequence reference atomically. */
export function renameLoadCase(
  project: Project,
  oldName: string,
  newName: string,
): Project {
  if (
    !newName.trim() ||
    !project.cases.some((c) => c.name === oldName) ||
    allAnalysisCaseNames(project).some(
      (name) => name === newName && name !== oldName,
    )
  )
    throw Error("Load case name must be nonempty and unique.");
  if (oldName === newName) return project;
  return {
    ...project,
    cases: project.cases.map((c) =>
      c.name === oldName ? { ...c, name: newName } : c,
    ),
    ...(project.sequence_cases
      ? {
          sequence_cases: project.sequence_cases.map((sequence) => ({
            ...sequence,
            stages: sequence.stages.map((stage) =>
              stage.case_name === oldName
                ? { ...stage, case_name: newName }
                : stage,
            ),
          })),
        }
      : {}),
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
  const sequences = (project.sequence_cases ?? []).filter((c) =>
    c.stages.some((stage) => stage.case_name === name),
  );
  if (sequences.length)
    throw Error(
      "Remove the case from retained-state sequences first: " +
        sequences.map((c) => c.name).join(", ") +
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
  if (end && original.dimensionality === "3D Solid") throw Error("Frame member drawing is not available in a Solid model.");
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
  let patterns = original.load_patterns;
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
        [...beams.map((v) => v.name), ...(original.shells ?? []).map(e=>e.name), ...(original.bricks ?? []).map(e=>e.name)],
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
      const splitLoads = <T extends LoadAssignments>(c: T): T => {
        const loads =
          c.member_loads?.filter((l) => l.member === beam.name) ?? [];
        return loads.length
          ? {
              ...c,
              member_loads: [
                ...(c.member_loads ?? []),
                ...loads.map((l) => ({
                  ...l,
                  member: secondName,
                  values: [...l.values],
                })),
              ],
            }
          : c;
      };
      cases = cases.map(splitLoads);
      if (patterns) patterns = patterns.map(splitLoads);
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
      [...beams.map((b) => b.name), ...(original.shells ?? []).map(e=>e.name), ...(original.bricks ?? []).map(e=>e.name)],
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
    project: changed
      ? {
          ...original,
          nodes,
          beams,
          cases,
          ...(patterns ? { load_patterns: patterns } : {}),
        }
      : original,
    selection,
    message:
      (changed ? (end ? "Drew member " : "Drew node ") : "Reused node ") +
      selection.name +
      (splitNames.length
        ? " · Connected midpoint split: " + splitNames.join(", ")
        : ""),
  };
}
