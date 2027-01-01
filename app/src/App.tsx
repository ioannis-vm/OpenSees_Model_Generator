import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
  type MouseEvent,
} from "react";
import Viewport from "./Viewport";
import NativeElementsDialog from "./NativeElementsDialog";
import NativeMeshDialog from "./NativeMeshDialog";
import NativeElementResults from "./NativeElementResults";
import PointResponseResults from "./PointResponseResults";
import { isPointKind, pointKinds, pointLabels, hasPointRows } from "./pointResponses";
import { hasNativeElements, hasNativeProperties, nativeElementNodeReferences } from "./nativeModel";
import shellExample from "../../examples/studio_shell.osmg.json";
import solidExample from "../../examples/studio_solid.osmg.json";
import BuildingTemplateDialog from "./BuildingTemplateDialog";
import BulkModelDialog from "./BulkModelDialog";
import CatalogDialog from "./CatalogDialog";
import GridDialog from "./GridDialog";
import DemandDialog from "./DemandDialog";
import { CaseBatchDialog, BatchResults } from "./CaseBatchDialog";
import {
  type ActiveBatch,
  type BatchOptions,
  validateBatchOptions,
  validateCaseBatch,
} from "./batchResults";
import SequenceEditor from "./SequenceEditor";
import DynamicsEditor, { type DynamicsTab } from "./DynamicsEditor";
import VersionHistory from "./VersionHistory";
import { type RevisionInfo, type ProjectSnapshot } from "./projectStore";
import { resolveWorkPlane, isOnWorkPlane, type WorkPlaneName } from "./drawing";
import {
  type DocumentHistory,
  type ProjectDocument,
  type AnalysisConfiguration,
  commitDocument,
  createDocumentHistory,
  isDirty,
  makeDocument,
  markSaved,
  parseProjectFile,
  redoDocument,
  serializeProjectFile,
  undoDocument,
} from "./projectDocument";
import MenuBar, { type MenuGroup } from "./MenuBar";
import {
  LoadCaseDialog,
  AnalysisOptionsDialog,
  LoadCombinationDialog,
  LoadPatternDialog,
  FrameMemberDialog,
} from "./StudioDialogs";
import {
  type ResultKind,
  forceComponents,
  resultConvention,
  validateAnalysisResponse,
  serializeAnalysisRecord,
  resultCsv,
} from "./resultExport";
import {
  type Project,
  type Page,
  type Selection,
  type Result,
  type Dimension,
  type Section,
  type DrawPoint,
  type MemberLoad,
  type LoadAssignments,
  type Beam,
  type FrameTransformation,
  transformations,
  replaceMember,
  hasPatternFactors,
  renameLoadPattern,
  deleteLoadPattern,
  loadOwners,
  effectiveCaseLoads,
  allAnalysisCaseNames,
  renameLoadCase,
  deleteLoadCase,
  applyDrawing,
  makeExample,
  axes,
  dofLabels,
  loadLabels,
  nextName,
  viewModel,
  validateProject,
  isResult,
  changeDimension,
} from "./model";

const labels: Record<Page, string> = {
  nodes: "Nodes",
  sections: "Sections",
  members: "Members",
  native: "Native elements",
  supports: "Supports",
  loads: "Load cases",
  patterns: "Load patterns",
  combinations: "Load combinations",
  dynamics: "Dynamic definitions",
  sequences: "Static sequences",
  results: "Results",
};
const glyphs: Record<Page, string> = {
  nodes: "⬡",
  sections: "▰",
  members: "╱",
  native: "▱",
  supports: "△",
  loads: "↓",
  patterns: "▤",
  combinations: "⊕",
  dynamics: "≈",
  sequences: "⇥",
  results: "≋",
};
const fmt = (x: number | undefined) =>
  x === undefined
    ? "—"
    : Number.isFinite(x)
      ? Number(x.toPrecision(6)).toString()
      : "—";
function downloadText(text: string, fileName: string, mime: string) {
  const a = document.createElement("a");
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  a.href = url;
  a.download = fileName;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
const safeFileName = (name: string) =>
  name.replace(/[^a-z0-9-]+/gi, "_") || "model";
const Numeric = ({
  value,
  onChange,
  onInvalid,
  label,
}: {
  value: number | undefined;
  onChange: (x: number) => void;
  onInvalid: (message: string) => void;
  label: string;
}) => {
  // The committed prop is the source of truth when not editing; an undo,
  // redo or modal OK is therefore displayed in the same render, not an
  // effect later. Draft text exists only for the active field.
  const [draft, setDraft] = useState<string | null>(null);
  const cancel = useRef(false);
  const committed = value === undefined ? "" : String(value);
  const displayed = draft ?? committed;
  const valid = displayed.trim() !== "" && Number.isFinite(Number(displayed));
  function commit() {
    if (cancel.current) {
      cancel.current = false;
      setDraft(null);
      return;
    }
    if (draft !== null) {
      if (!valid)
        onInvalid(label + ": enter a finite number. Previous value retained.");
      else {
        const next = Number(draft);
        if (next !== value) onChange(next);
      }
    }
    setDraft(null);
  }
  return (
    <input
      aria-label={label}
      aria-invalid={!valid}
      title={
        !valid
          ? "Enter a finite number; empty values are not accepted."
          : undefined
      }
      type="number"
      step="any"
      value={displayed}
      onChange={(e) => setDraft(e.currentTarget.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") e.currentTarget.blur();
        if (e.key === "Escape") {
          cancel.current = true;
          e.currentTarget.blur();
        }
      }}
    />
  );
};
const Text = ({
  value,
  onChange,
  label,
}: {
  value: string;
  onChange: (x: string) => void;
  label: string;
}) => {
  const [draft, setDraft] = useState<string | null>(null);
  const cancel = useRef(false);
  return (
    <input
      aria-label={label}
      value={draft ?? value}
      onChange={(e) => setDraft(e.currentTarget.value)}
      onBlur={() => {
        if (!cancel.current && draft !== null && draft.trim() !== value)
          onChange(draft.trim());
        cancel.current = false;
        setDraft(null);
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter") e.currentTarget.blur();
        if (e.key === "Escape") {
          cancel.current = true;
          e.currentTarget.blur();
        }
      }}
    />
  );
};
const Dropdown = ({
  value,
  onChange,
  options,
  label,
}: {
  value: string;
  onChange: (v: string) => void;
  options: string[];
  label: string;
}) => (
  <select
    aria-label={label}
    value={value}
    onChange={(e) => onChange(e.target.value)}
  >
    {options.map((o) => (
      <option key={o}>{o}</option>
    ))}
  </select>
);
const Delete = ({ action, label }: { action: () => void; label: string }) => (
  <button
    className="icon danger"
    type="button"
    aria-label={"Delete " + label}
    title={"Delete " + label}
    onClick={(e) => {
      e.stopPropagation();
      action();
    }}
  >
    ×
  </button>
);
const Table = ({
  heads,
  children,
}: {
  heads: string[];
  children: ReactNode;
}) => (
  <div className="table-scroll">
    <table className="edit-table">
      <thead>
        <tr>
          {heads.map((h, i) => (
            <th key={i}>{h}</th>
          ))}
        </tr>
      </thead>
      <tbody>{children}</tbody>
    </table>
  </div>
);
const updateAt = <T,>(a: T[], i: number, v: T) =>
  a.map((x, j) => (i === j ? v : x));
const removeAt = <T,>(a: T[], i: number) => a.filter((_, j) => i !== j);

export default function App() {
  const [attachedProject, setAttachedProject] = useState<RevisionInfo | null>(
    null,
  );
  const [history, setHistory] = useState<DocumentHistory>(() =>
    createDocumentHistory(makeDocument(makeExample())),
  );
  const historyRef = useRef(history);
  const projectDocument = history.present;
  const project = projectDocument.project;
  const { caseName, steps } = projectDocument.analysis;
  const dirty = isDirty(history);
  const [page, setPage] = useState<Page>("nodes");
  const [selection, setSelection] = useState<Selection | null>({
    kind: "node",
    name: "N2",
  });
  const [result, setResult] = useState<Result | null>(null);
  const [batch, setBatch] = useState<ActiveBatch | null>(null);
  const [step, setStep] = useState(0);
  const [scale, setScale] = useState(30);
  const [showDeformed, setShowDeformed] = useState(true);
  const [showNodes, setShowNodes] = useState(true);
  const [running, setRunning] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [drawMode, setDrawMode] = useState<"select" | "node" | "beam">(
    "select",
  );
  const [gridSpacing, setGridSpacing] = useState(0.5);
  const [workPlane, setWorkPlane] = useState<WorkPlaneName>("XZ");
  const [planeOffset, setPlaneOffset] = useState(0);
  const [snapGrid, setSnapGrid] = useState(true);
  const [snapEnds, setSnapEnds] = useState(true);
  const [snapMid, setSnapMid] = useState(true);
  const [ortho, setOrtho] = useState(false);
  const [drawSection, setDrawSection] = useState("S1");
  const [dialog, setDialog] = useState<
    | "case"
    | "analysis"
    | "batch"
    | "combination"
    | "versions"
    | "pattern"
    | "member"
    | "demand"
    | "building-template"
    | "bulk"
    | "reference-grid"
    | "native-elements"
    | "native-mesh"
    | "catalog"
    | null
  >(null);
  const [combinationName, setCombinationName] = useState<string | undefined>();
  const [patternName, setPatternName] = useState("");
  const [dynamicsTab, setDynamicsTab] = useState<DynamicsTab>("mass");
  const [patternDialogName, setPatternDialogName] = useState<
    string | undefined
  >();
  const [caseDialogName, setCaseDialogName] = useState<string | undefined>();
  const [memberDialogName, setMemberDialogName] = useState<
    string | undefined
  >();
  const [demandMember, setDemandMember] = useState<string | null>(null);
  const [context, setContext] = useState<{
    selection: Selection;
    x: number;
    y: number;
  } | null>(null);
  useEffect(() => {
    const close = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setContext(null);
        setDrawMode("select");
      }
    };
    const click = () => setContext(null);
    window.addEventListener("keydown", close);
    window.addEventListener("click", click);
    return () => {
      window.removeEventListener("keydown", close);
      window.removeEventListener("click", click);
    };
  }, []);
  const invalidNumeric = useRef(false);
  const fileInput = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (!dirty) return;
    const warn = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);
  function updateHistory(next: DocumentHistory) {
    historyRef.current = next;
    setHistory(next);
  }
  function reconcileSelection(p: Project) {
    setSelection((old) =>
      old &&
      (old.kind === "node"
        ? p.nodes.some((n) => n.name === old.name)
        : viewModel(p).elements.some((element) => element.name === old.name))
        ? old
        : null,
    );
  }
  function invalidate() {
    invalidNumeric.current = false;
    setBatch(null);
    setResult(null);
    setStep(0);
    setError("");
  }
  function historyMove(direction: "undo" | "redo") {
    if (running) return;
    const old = historyRef.current;
    const next = direction === "undo" ? undoDocument(old) : redoDocument(old);
    if (next === old) return;
    updateHistory(next);
    invalidate();
    reconcileSelection(next.present.project);
    setDrawMode("select");
    setContext(null);
    setMessage(
      direction === "undo"
        ? "Undo · rerun analysis to refresh results"
        : "Redo · rerun analysis to refresh results",
    );
  }
  function replaceDocument(doc: ProjectDocument, message: string) {
    updateHistory(createDocumentHistory(doc));
    setAttachedProject(null);
    invalidate();
    setSelection(null);
    setDrawMode("select");
    setContext(null);
    setPage("nodes");
    setMessage(message);
  }
  function revisionMetadata(snapshot: ProjectSnapshot): RevisionInfo {
    const { document: _, ...metadata } = snapshot;
    return metadata;
  }
  function committedSnapshot(snapshot: ProjectSnapshot) {
    setAttachedProject(revisionMetadata(snapshot));
    updateHistory(markSaved(historyRef.current));
    setError("");
    setMessage("Model revision " + snapshot.revision + " committed locally");
  }
  function openSnapshot(snapshot: ProjectSnapshot, confirmed = false): boolean {
    const decoded = parseProjectFile(JSON.stringify(snapshot.document));
    if (
      !confirmed &&
      !confirmReplacement("Open stored model revision " + snapshot.revision)
    )
      return false;
    replaceDocument(
      makeDocument(
        decoded.document.project,
        historyRef.current.present.analysis,
      ),
      "Opened stored model revision " + snapshot.revision,
    );
    setAttachedProject(revisionMetadata(snapshot));
    return true;
  }
  function confirmReplacement(action: string) {
    return (
      !isDirty(historyRef.current) ||
      window.confirm(
        action +
          "? Unsaved project edits will be replaced. Save JSON first to keep them.",
      )
    );
  }
  const caseIndex = project.cases.findIndex((c) => c.name === caseName);
  const activeCase = project.cases[caseIndex] || project.cases[0];
  const patterns = project.load_patterns ?? [];
  const activePattern =
    patterns.find((p) => p.name === patternName) ?? patterns[0];
  const memberDialog = project.beams.find((b) => b.name === memberDialogName);
  const appliedLoads = useMemo<LoadAssignments | undefined>(() => {
    try {
      return activeCase ? effectiveCaseLoads(project, activeCase) : undefined;
    } catch {
      /* invalid draft: API validation reports at solve */
      return undefined;
    }
  }, [project, activeCase]);
  const ndm = axes(project.dimensionality).length,
    ndf = dofLabels(project.dimensionality).length;
  const nodeNames = project.nodes.map((n) => n.name),
    sectionNames = project.sections.map((s) => s.name);
  const activeStep = result?.steps[step];
  const currentModel = useMemo(() => result?.model || viewModel(project), [result?.model, project]);
  const isPlanar = project.dimensionality === "2D Frame";
  const isSolid = project.dimensionality === "3D Solid";
  const continuumModel = isSolid || hasNativeElements(project);
  const hasMeshProperty = isSolid ? !!project.solid_materials?.length : !!project.shell_sections?.length;
  const nativeElements = [...(project.shells ?? []), ...(project.bricks ?? [])];
  const selectedBeam = selection?.kind === "element" && project.beams.some(b => b.name === selection.name);
  const normalAxis = workPlane === "XY" ? "Z" : workPlane === "XZ" ? "Y" : "X";
  const normalDatums = project.reference_grids?.find(
    (grid) => grid.axis === normalAxis,
  )?.lines ?? [];
  const selectedDrawSection = sectionNames.includes(drawSection)
    ? drawSection
    : sectionNames[0] || "";
  const activeDrawMode = !running ? drawMode : "select";
  const drawSettings = useMemo(() => ({
    mode: activeDrawMode,
    gridSpacing,
    snapGrid,
    snapEnds,
    snapMid,
    ortho,
    dimension: (isPlanar ? 2 : 3) as 2 | 3,
    plane: isPlanar ? ("XZ" as const) : workPlane,
    offset: isPlanar ? 0 : planeOffset,
  }), [activeDrawMode, gridSpacing, snapGrid, snapEnds, snapMid, ortho, isPlanar, workPlane, planeOffset]);
  useEffect(() => {
    setDrawMode("select");
  }, [project.dimensionality]);
  function changeDrawMode(mode: "select" | "node" | "beam") {
    if (mode !== "select" && running) return;
    if (mode === "beam" && (isSolid || !selectedDrawSection)) {
      fail("Define an elastic section before drawing members.");
      return;
    }
    setDrawMode(mode);
    setError("");
    setMessage(
      mode === "node"
        ? "Draw node · click a point on the " +
            drawSettings.plane +
            " work plane"
        : mode === "beam"
          ? "Draw member · choose the start and end points"
          : "Select objects",
    );
  }
  function draw(start: DrawPoint, end?: DrawPoint) {
    try {
      const plane = resolveWorkPlane(drawSettings);
      if (
        !plane ||
        !isOnWorkPlane(start.coordinates, plane) ||
        (end && !isOnWorkPlane(end.coordinates, plane))
      )
        throw Error("Drawing points must lie on the current work plane.");
      const next = applyDrawing(project, start, end, selectedDrawSection);
      if (next.project !== project) edit(next.project);
      setSelection(next.selection);
      setPage(next.selection.kind === "node" ? "nodes" : "members");
      setMessage(next.message);
      setError("");
    } catch (e) {
      fail(e);
    }
  }

  function edit(
    p: Project,
    settings?: Partial<AnalysisConfiguration>,
    message = "Model edited · run analysis to refresh results",
  ) {
    if (running) return;
    if (hasNativeElements(p) || hasNativeProperties(p) || p.dimensionality === "3D Solid") {
      try { validateProject(p); }
      catch (e) { fail(e); return; }
    }
    const current = historyRef.current;
    const next = commitDocument(
      current,
      makeDocument(p, { ...current.present.analysis, ...settings }),
    );
    if (next === current) return;
    updateHistory(next);
    if (
      next.present.project === current.present.project &&
      batch?.project === next.present.project &&
      batch.response.requested.steps === next.present.analysis.steps
    ) {
      const cached = batch.response.cases.find(
        (c) => c.case_name === next.present.analysis.caseName,
      );
      setError("");
      if (cached?.status === "succeeded") {
        setResult(cached.result);
        setStep(cached.result.steps.length - 1);
        setMessage("Inspecting cached case · " + cached.case_name);
      } else {
        setResult(null);
        setStep(0);
        setMessage(
          cached?.status === "failed"
            ? "Selected case failed · no result available"
            : "Selected case was not included in the batch",
        );
      }
      return;
    }
    invalidate();
    reconcileSelection(p);
    setMessage(message);
  }
  function numericError(message: string) {
    invalidNumeric.current = true;
    fail(message);
  }
  function fail(e: unknown) {
    setError(e instanceof Error ? e.message : String(e));
    setMessage("");
  }
  function rename(
    kind: "nodes" | "sections" | "beams" | "cases",
    i: number,
    name: string,
  ) {
    const old = project[kind][i].name;
    if (old === name) return;
    if (!name || project[kind].some((x) => x.name === name)) {
      fail("Name must be nonempty and unique.");
      return;
    }
    let p = { ...project };
    if (kind === "nodes") {
      p.nodes = project.nodes.map((n, j) => (j === i ? { ...n, name } : n));
      p.beams = project.beams.map((b) => ({
        ...b,
        start: b.start === old ? name : b.start,
        end: b.end === old ? name : b.end,
      }));
      if (project.shells) p.shells = project.shells.map(e => ({...e, nodes:e.nodes.map(node => node === old ? name : node)}));
      if (project.bricks) p.bricks = project.bricks.map(e => ({...e, nodes:e.nodes.map(node => node === old ? name : node)}));
      p.supports = project.supports.map((s) => ({
        ...s,
        node: s.node === old ? name : s.node,
      }));
      p.cases = project.cases.map((c) => ({
        ...c,
        loads: c.loads.map((l) => ({
          ...l,
          node: l.node === old ? name : l.node,
        })),
      }));
      if (project.load_patterns)
        p.load_patterns = project.load_patterns.map((pattern) => ({
          ...pattern,
          loads: pattern.loads.map((l) => ({
            ...l,
            node: l.node === old ? name : l.node,
          })),
        }));
      if (project.mass_sources)
        p.mass_sources = project.mass_sources.map((source) => ({
          ...source,
          masses: source.masses.map((m) =>
            m.node === old ? { ...m, node: name } : m,
          ),
        }));
      if (selection?.kind === "node" && selection.name === old)
        setSelection({ kind: "node", name });
    } else if (kind === "sections") {
      p.sections = project.sections.map((s, j) =>
        j === i ? { ...s, name } : s,
      );
      p.beams = project.beams.map((b) => ({
        ...b,
        section: b.section === old ? name : b.section,
      }));
    } else if (kind === "beams") {
      try {
        p = replaceMember(project, old, { ...project.beams[i], name });
      } catch (e) {
        fail(e);
        return;
      }
      if (selection?.kind === "element" && selection.name === old)
        setSelection({ kind: "element", name });
    } else {
      p = renameLoadCase(project, old, name);
    }
    edit(
      p,
      kind === "cases" && caseName === old ? { caseName: name } : undefined,
    );
  }
  function selectCase(name: string) {
    edit(
      project,
      { caseName: name },
      "Load case selected · run analysis to refresh results",
    );
  }
  function newProject() {
    if (running || !confirmReplacement("Create a new model")) return;
    const p = makeExample();
    p.name = "Untitled model";
    p.nodes = [];
    p.beams = [];
    p.supports = [];
    p.cases = [{ name: "DEAD", loads: [] }];
    replaceDocument(makeDocument(p), "New empty model");
  }
  function newSolidProject() {
    if (running || !confirmReplacement("Create a new solid model")) return;
    const p: Project = { name:"Untitled solid model", dimensionality:"3D Solid", units:project.units,
      nodes:[], sections:[], beams:[], supports:[], cases:[{name:"STATIC",loads:[]}],
      solid_materials:[], bricks:[] };
    replaceDocument(makeDocument(p), "New solid model · 3 translational DOFs");
    setPage("native");
  }
  function loadNativeExample(kind: "shell" | "solid") {
    if (running || !confirmReplacement("Load the " + kind + " example")) return;
    try {
      const decoded = parseProjectFile(JSON.stringify(kind === "shell" ? shellExample : solidExample));
      replaceDocument(makeDocument(decoded.document.project, {caseName:"Axial",steps:2}),
        "Native " + kind + " verification example loaded");
      setPage("native");
    } catch (e) { fail(e); }
  }
  function reset() {
    if (running || !confirmReplacement("Load the example model")) return;
    replaceDocument(makeDocument(makeExample()), "Example loaded");
    setSelection({ kind: "node", name: "N2" });
  }
  function save() {
    if (running) return;
    try {
      const current = historyRef.current;
      const json = serializeProjectFile(current.present);
      const a = document.createElement("a"),
        url = URL.createObjectURL(
          new Blob([json], { type: "application/json" }),
        );
      a.href = url;
      a.download =
        (current.present.project.name.replace(/[^a-z0-9-]+/gi, "_") ||
          "model") + ".osmg.json";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      updateHistory(markSaved(current));
      setMessage("Model saved as JSON");
      setError("");
    } catch (e) {
      fail(e);
    }
  }
  function exportAnalysisRecord() {
    if (!result || running) return;
    try {
      downloadText(
        serializeAnalysisRecord(historyRef.current.present, result),
        safeFileName(project.name) +
          "_" +
          safeFileName(result.case_name) +
          ".osmg-analysis.json",
        "application/json",
      );
      setMessage(
        "Analysis record exported · request, native results and provenance",
      );
    } catch (e) {
      fail(e);
    }
  }
  function openMemberDemand(name?: string) {
    const target =
      name ?? (selection?.kind === "element" ? selection.name : undefined);
    if (!result || !target || !project.beams.some(b=>b.name===target)) {
      fail("Run the analysis and select a member to inspect section demands.");
      return;
    }
    setDemandMember(target);
    setDialog("demand");
  }
  function exportResultCsv(kind: ResultKind) {
    if (!result || running) return;
    try {
      downloadText(
        resultCsv(historyRef.current.present, result, step, kind),
        safeFileName(project.name) +
          "_" +
          safeFileName(result.case_name) +
          "_step" +
          (step + 1) +
          "_" +
          kind +
          ".csv",
        "text/csv;charset=utf-8",
      );
      setMessage("Result table exported with recorded-step and unit metadata");
    } catch (e) {
      fail(e);
    }
  }
  async function load(file: File | undefined) {
    if (!file || running) return;
    try {
      if (file.size > 20 * 1024 * 1024)
        throw Error("Project file exceeds the 20 MiB Studio limit.");
      const decoded = parseProjectFile(await file.text());
      if (!confirmReplacement("Open the selected project")) return;
      replaceDocument(
        decoded.document,
        decoded.migrated
          ? "Legacy model opened · save to upgrade to version 1"
          : "Model opened",
      );
    } catch (e) {
      fail(e);
    } finally {
      if (fileInput.current) fileInput.current.value = "";
    }
  }
  async function analyze() {
    if (invalidNumeric.current) {
      invalidNumeric.current = false;
      return;
    }
    setError("");
    setMessage("");
    setBatch(null);
    setResult(null);
    try {
      validateProject(project);
      if (!activeCase)
        throw Error(
          "Define and select a static load case before running analysis.",
        );
      if (!project.nodes.length || (!project.beams.length && !hasNativeElements(project)))
        throw Error("Create at least one frame, shell or brick element and its nodes before analysis.");
      if (!Number.isInteger(steps) || steps < 1 || steps > 100)
        throw Error("Choose 1–100 static load steps.");
      setDrawMode("select");
      setRunning(true);
      const original = historyRef.current.present;
      const response = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...project, case_name: activeCase.name, steps }),
      });
      const text = await response.text();
      let payload: unknown;
      try {
        payload = JSON.parse(text);
      } catch {
        throw Error(
          "Analysis service returned an invalid response. Ensure the local OSMG server is running.",
        );
      }
      if (!response.ok) {
        const details = payload as {
          error?: unknown;
          detail?: unknown;
          message?: unknown;
        };
        const detail =
          details.error ||
          details.detail ||
          details.message ||
          "Analysis failed.";
        throw Error(
          Array.isArray(detail)
            ? detail.map((d) => d?.msg || String(d)).join(" · ")
            : String(detail),
        );
      }
      if (!isResult(payload)) throw Error("Invalid analysis result schema.");
      validateAnalysisResponse(original, payload);
      if (historyRef.current.present !== original)
        throw Error("Model changed while running; rerun analysis.");
      setResult(payload);
      setStep(payload.steps.length - 1);
      setShowDeformed(true);
      setPage("results");
      setMessage(
        "Analysis completed · " + payload.steps.length + " recorded steps",
      );
    } catch (e) {
      fail(e);
    } finally {
      setRunning(false);
    }
  }

  async function runBatch(options: BatchOptions) {
    if (running) return;
    if (invalidNumeric.current) {
      invalidNumeric.current = false;
      setDialog(null);
      return;
    }
    const original = historyRef.current.present.project;
    try {
      validateProject(original);
      validateBatchOptions(original, options);
      setDialog(null);
      setDrawMode("select");
      setRunning(true);
      invalidate();
      const response = await fetch("/api/analyze-batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: original,
          case_names: options.caseNames,
          all_cases: false,
          steps: options.steps,
          jobs: options.jobs,
        }),
      });
      const payload: unknown = await response.json();
      if (!response.ok) {
        const details = payload as { detail?: unknown };
        const detail = details.detail ?? "Case batch failed.";
        throw Error(
          Array.isArray(detail)
            ? detail.map((d) => d?.msg || String(d)).join(" · ")
            : String(detail),
        );
      }
      const nextBatch = validateCaseBatch(original, options, payload);
      if (historyRef.current.present.project !== original)
        throw Error("Model changed while running; rerun analysis.");
      const selected =
        nextBatch.cases.find(
          (c) => c.status === "succeeded" && c.case_name === caseName,
        ) ??
        nextBatch.cases.find((c) => c.status === "succeeded") ??
        nextBatch.cases.find((c) => c.case_name === caseName) ??
        nextBatch.cases[0];
      updateHistory(
        commitDocument(
          historyRef.current,
          makeDocument(original, {
            caseName: selected.case_name,
            steps: options.steps,
          }),
        ),
      );
      setBatch({ project: original, response: nextBatch });
      if (selected.status === "succeeded") {
        setResult(selected.result);
        setStep(selected.result.steps.length - 1);
        setShowDeformed(true);
      }
      setPage("results");
      setMessage(
        "Batch completed · " +
          nextBatch.succeeded_count +
          " succeeded · " +
          nextBatch.failed_count +
          " failed",
      );
    } catch (e) {
      setDialog(null);
      fail(e);
    } finally {
      setRunning(false);
    }
  }

  const choose = (s: Selection | null) => {
    setSelection(s);
    if (s && page !== "results")
      setPage(s.kind === "node" ? "nodes" : nativeElements.some(e=>e.name===s.name) ? "native" : "members");
  };
  function openContext(s: Selection, x: number, y: number) {
    if (running) return;
    setSelection(s);
    setContext({
      selection: s,
      x: Math.max(8, Math.min(x, window.innerWidth - 234)),
      y: Math.max(8, Math.min(y, window.innerHeight - 210)),
    });
  }
  function tableContext(e: MouseEvent, s: Selection) {
    e.preventDefault();
    openContext(s, e.clientX, e.clientY);
  }
  function deleteObject(s: Selection) {
    if (s.kind === "node") {
      if (
        project.beams.some((b) => b.start === s.name || b.end === s.name) ||
        nativeElementNodeReferences(project,s.name).length > 0 ||
        project.supports.some((r) => r.node === s.name) ||
        loadOwners(project).some((c) =>
          c.loads.some((l) => l.node === s.name),
        ) ||
        project.mass_sources?.some((source) =>
          source.masses.some((m) => m.node === s.name),
        )
      ) {
        fail(
          "Remove members, native elements, supports and loads referencing this node first (including mass assignments).",
        );
        return;
      }
      edit({
        ...project,
        nodes: project.nodes.filter((n) => n.name !== s.name),
      });
    } else {
      if (
        loadOwners(project).some((c) =>
          c.member_loads?.some((l) => l.member === s.name),
        )
      ) {
        fail("Remove distributed loads referencing this member first.");
        return;
      }
      edit({
        ...project,
        beams: project.beams.filter((b) => b.name !== s.name),
        ...(project.shells ? {shells:project.shells.filter(e=>e.name!==s.name)} : {}),
        ...(project.bricks ? {bricks:project.bricks.filter(e=>e.name!==s.name)} : {}),
      });
    }
    setSelection(null);
  }
  function assignSupport(node: string) {
    if (!project.supports.some((s) => s.node === node))
      edit({
        ...project,
        supports: [...project.supports, { node, dofs: Array(ndf).fill(true) }],
      });
    setPage("supports");
  }
  function assignLoad(node: string) {
    if (hasPatternFactors(activeCase)) {
      fail("Assign loads to a reusable load pattern for this case.");
      return;
    }
    if (!activeCase) {
      fail("Define a load case before assigning loads.");
      return;
    }
    if (!activeCase.loads.some((l) => l.node === node))
      edit({
        ...project,
        cases: updateAt(project.cases, caseIndex, {
          ...activeCase,
          loads: [...activeCase.loads, { node, values: Array(ndf).fill(0) }],
        }),
      });
    setPage("loads");
  }
  function addMemberLoad(member?: string) {
    if (hasPatternFactors(activeCase)) {
      fail("Assign loads to a reusable load pattern for this case.");
      return;
    }
    if (!activeCase) {
      fail("Define a load case before assigning distributed loads.");
      return;
    }
    const target =
      member ??
      (selection?.kind === "element" ? selection.name : project.beams[0]?.name);
    if (!target || !project.beams.some((b) => b.name === target)) {
      fail("Create or select a member before assigning a distributed load.");
      return;
    }
    if (
      (project.beams.find((b) => b.name === target)?.transf_type ??
        "Linear") !== "Linear"
    ) {
      fail("Uniform loads require a Linear member transformation.");
      return;
    }
    const newLoad: MemberLoad = {
      member: target,
      coordinate_system: "global",
      values: Array(ndm).fill(0),
    };
    edit({
      ...project,
      cases: updateAt(project.cases, caseIndex, {
        ...activeCase,
        member_loads: [...(activeCase.member_loads ?? []), newLoad],
      }),
    });
    setSelection({ kind: "element", name: target });
    setPage("loads");
  }
  function assignMemberLoad(member: string) {
    if (!activeCase?.member_loads?.some((l) => l.member === member))
      addMemberLoad(member);
    else setPage("loads");
  }
  function patchMemberLoads(loads: MemberLoad[]) {
    edit({
      ...project,
      cases: updateAt(project.cases, caseIndex, {
        ...activeCase,
        member_loads: loads,
      }),
    });
  }
  function patchPatternAssignments(assignments: LoadAssignments) {
    if (!activePattern) {
      fail("Define a load pattern first.");
      return;
    }
    edit({
      ...project,
      load_patterns: patterns.map((p) =>
        p.name === activePattern.name ? { ...p, ...assignments } : p,
      ),
    });
  }
  function patchCaseAssignments(assignments: LoadAssignments) {
    if (!activeCase || hasPatternFactors(activeCase)) {
      fail("Edit the referenced load patterns for this case.");
      return;
    }
    edit({
      ...project,
      cases: updateAt(project.cases, caseIndex, {
        ...activeCase,
        ...assignments,
      }),
    });
  }
  function addPatternNodal(node?: string) {
    if (!activePattern) {
      fail("Define and select a load pattern first.");
      return;
    }
    const target =
      node ??
      nodeNames.find((n) => !activePattern.loads.some((l) => l.node === n));
    if (!target) {
      fail("Create a node or select a node with an existing pattern load.");
      return;
    }
    if (!activePattern.loads.some((l) => l.node === target))
      patchPatternAssignments({
        ...activePattern,
        loads: [
          ...activePattern.loads,
          { node: target, values: Array(ndf).fill(0) },
        ],
      });
    setPage("patterns");
  }
  function addPatternMember(member?: string) {
    if (!activePattern) {
      fail("Define and select a load pattern first.");
      return;
    }
    const target =
      member ??
      (selection?.kind === "element"
        ? selection.name
        : project.beams.find((b) => (b.transf_type ?? "Linear") === "Linear")
            ?.name);
    if (!target) {
      fail("Define or select a Linear frame member.");
      return;
    }
    if (
      (project.beams.find((b) => b.name === target)?.transf_type ??
        "Linear") !== "Linear"
    ) {
      fail("Uniform loads require a Linear member transformation.");
      return;
    }
    patchPatternAssignments({
      ...activePattern,
      member_loads: [
        ...(activePattern.member_loads ?? []),
        {
          member: target,
          coordinate_system: "global",
          values: Array(ndm).fill(0),
        },
      ],
    });
    setPage("patterns");
  }
  function assignPatternMember(member: string) {
    if (activePattern?.member_loads?.some((l) => l.member === member))
      setPage("patterns");
    else addPatternMember(member);
  }
  function openPatternDialog(name?: string) {
    setPatternDialogName(name);
    setDialog("pattern");
  }
  function openCaseDialog(name?: string) {
    setCaseDialogName(name);
    setDialog("case");
  }
  function patchMemberProperty(member: Beam, changes: Partial<Beam>) {
    try {
      edit(replaceMember(project, member.name, { ...member, ...changes }));
    } catch (e) {
      fail(e);
    }
  }
  function editObject(s: Selection) {
    choose(s);
    setPage(s.kind === "node" ? "nodes" : nativeElements.some(e=>e.name===s.name) ? "native" : "members");
    if (s.kind === "element") {
      if(nativeElements.some(e=>e.name===s.name)) {setDialog("native-elements");return;}
      setMemberDialogName(s.name);
      setDialog("member");
      return;
    }
    requestAnimationFrame(() => {
      const label =
        s.kind === "node"
          ? "Node " + s.name + " name"
          : "Member " + s.name + " name";
      Array.from(
        document.querySelectorAll<HTMLInputElement>("input[aria-label]"),
      )
        .find((el) => el.getAttribute("aria-label") === label)
        ?.focus();
    });
  }
  const addNode = () => {
    let name = nextName("N", nodeNames);
    edit({
      ...project,
      nodes: [...project.nodes, { name, coordinates: Array(ndm).fill(0) }],
    });
    choose({ kind: "node", name });
  };
  const addSection = () => {
    if(isSolid) {fail("Define a solid material in Native elements instead.");return;}
    let name = nextName("S", sectionNames);
    edit({
      ...project,
      sections: [
        ...project.sections,
        {
          name,
          e_mod: 200e9,
          area: 0.02,
          inertia: 4e-5,
          i_y: 4e-5,
          g_mod: 77e9,
          j_mod: 8e-5,
        },
      ],
    });
  };
  const addBeam = () => {
    if(isSolid) {fail("Frame beams are not compatible with 3D Solid models.");return;}
    if (nodeNames.length < 2 || !sectionNames.length) {
      fail("Create two nodes and an elastic section first.");
      return;
    }
    let name = nextName(
      "B",
      [...project.beams.map((b) => b.name), ...nativeElements.map(e=>e.name)],
    );
    edit({
      ...project,
      beams: [
        ...project.beams,
        {
          name,
          start: nodeNames[0],
          end: nodeNames[1],
          section: sectionNames[0],
        },
      ],
    });
    choose({ kind: "element", name });
  };
  const addSupport = () => {
    let node = nodeNames.find(
      (n) => !project.supports.some((s) => s.node === n),
    );
    if (!node) {
      fail("All current nodes already have support definitions.");
      return;
    }
    edit({
      ...project,
      supports: [...project.supports, { node, dofs: Array(ndf).fill(true) }],
    });
  };
  const addCase = () => {
    let name = nextName(
      "CASE",
      project.cases.map((c) => c.name),
    );
    edit(
      { ...project, cases: [...project.cases, { name, loads: [] }] },
      { caseName: name },
    );
  };
  const addLoad = () => {
    if (hasPatternFactors(activeCase)) {
      fail("Assign loads to a reusable load pattern for this case.");
      return;
    }
    if (!activeCase) {
      fail("Create a load case first.");
      return;
    }
    const node = nodeNames.find(
      (n) => !activeCase.loads.some((l) => l.node === n),
    );
    if (!node) {
      fail("No unused nodes in this load case.");
      return;
    }
    edit({
      ...project,
      cases: updateAt(project.cases, caseIndex, {
        ...activeCase,
        loads: [...activeCase.loads, { node, values: Array(ndf).fill(0) }],
      }),
    });
  };
  const patchSection = (i: number, key: keyof Section, value: number) =>
    edit({
      ...project,
      sections: updateAt(project.sections, i, {
        ...project.sections[i],
        [key]: value,
      }),
    });
  const sectionProperties =
    project.dimensionality === "2D Frame"
      ? (["e_mod", "area", "inertia", "weight_per_length"] as const)
      : ([
          "e_mod",
          "area",
          "i_y",
          "inertia",
          "g_mod",
          "j_mod",
          "weight_per_length",
        ] as const);
  const sectionHeaders =
    project.dimensionality === "2D Frame"
      ? ["E", "A", "I", "Weight/L"]
      : ["E", "A", "Iy", "Iz", "G", "J", "Weight/L"];
  const isolatedCaseView = page === "sequences" || page === "dynamics";
  const counts: Record<Page, number> = {
    nodes: project.nodes.length,
    sections: project.sections.length,
    members: project.beams.length,
    native: nativeElements.length,
    supports: project.supports.length,
    loads: project.cases.length,
    patterns: patterns.length,
    combinations: project.combinations?.length ?? 0,
    dynamics:
      (project.mass_sources?.length ?? 0) +
      (project.modal_cases?.length ?? 0) +
      (project.response_spectrum_cases?.length ?? 0),
    sequences: project.sequence_cases?.length ?? 0,
    results: result?.steps.length || 0,
  };
  const action =
    page === "nodes"
      ? addNode
      : page === "sections"
        ? isSolid ? undefined : addSection
        : page === "members"
          ? isSolid ? undefined : addBeam
          : page === "native" && !isPlanar
            ? () => setDialog("native-elements")
          : page === "supports"
            ? addSupport
            : page === "loads"
              ? activeCase && !hasPatternFactors(activeCase)
                ? addLoad
                : undefined
              : page === "patterns"
                ? activePattern
                  ? () => addPatternNodal()
                  : undefined
                : page === "combinations" && project.cases.length
                  ? () => {
                      setCombinationName(undefined);
                      setDialog("combination");
                    }
                  : undefined;

  function renderAssignments(
    owner: LoadAssignments,
    patch: (owner: LoadAssignments) => void,
    addMember: () => void,
  ) {
    return (
      <>
        <Table heads={["Node", ...loadLabels(project.dimensionality), ""]}>
          {owner.loads.map((l, i) => (
            <tr key={i}>
              <td>
                <Dropdown
                  label={"Load " + i + " node"}
                  value={l.node}
                  options={nodeNames}
                  onChange={(node) =>
                    patch({
                      ...owner,
                      loads: updateAt(owner.loads, i, { ...l, node }),
                    })
                  }
                />
              </td>
              {l.values.map((v, j) => (
                <td key={j}>
                  <Numeric
                    onInvalid={numericError}
                    label={
                      l.node +
                      " " +
                      loadLabels(project.dimensionality)[j] +
                      (owner.loads.filter((o) => o.node === l.node).length > 1
                        ? " row " + (i + 1)
                        : "")
                    }
                    value={v}
                    onChange={(x) =>
                      patch({
                        ...owner,
                        loads: updateAt(owner.loads, i, {
                          ...l,
                          values: updateAt(l.values, j, x),
                        }),
                      })
                    }
                  />
                </td>
              ))}
              <td>
                <Delete
                  label={"load " + l.node}
                  action={() =>
                    patch({ ...owner, loads: removeAt(owner.loads, i) })
                  }
                />
              </td>
            </tr>
          ))}
        </Table>
        <div className="member-load-heading">
          <div>
            <strong>Uniform member loads</strong>
            <span>Global force per unit length · additive rows</span>
          </div>
          <button className="add" disabled={!project.beams.length} onClick={addMember}>
            + Uniform member load
          </button>
        </div>
        <p className="table-note">
          Global coordinates{" "}
          {project.dimensionality === "2D Frame"
            ? "X, Z (Z is native OpenSees y)"
            : "X, Y, Z"}
          . Signed force/length, not total force. Uniform loads require Linear
          members. Viewport arrows currently show nodal loads only.
        </p>
        <Table
          heads={[
            "Member",
            ...axes(project.dimensionality).map((axis) => "w" + axis),
            "",
          ]}
        >
          {(owner.member_loads ?? []).map((l, i) => (
            <tr key={i}>
              <td>
                <Dropdown
                  label={"Member load " + (i + 1) + " member"}
                  value={l.member}
                  options={project.beams
                    .filter(
                      (b) =>
                        (b.transf_type ?? "Linear") === "Linear" ||
                        b.name === l.member,
                    )
                    .map((b) => b.name)}
                  onChange={(member) =>
                    patch({
                      ...owner,
                      member_loads: updateAt(owner.member_loads ?? [], i, {
                        ...l,
                        member,
                      }),
                    })
                  }
                />
              </td>
              {l.values.map((v, j) => (
                <td key={j}>
                  <Numeric
                    label={
                      l.member +
                      " UDL " +
                      axes(project.dimensionality)[j] +
                      " row " +
                      (i + 1)
                    }
                    value={v}
                    onInvalid={numericError}
                    onChange={(x) =>
                      patch({
                        ...owner,
                        member_loads: updateAt(owner.member_loads ?? [], i, {
                          ...l,
                          values: updateAt(l.values, j, x),
                        }),
                      })
                    }
                  />
                </td>
              ))}
              <td>
                <Delete
                  label={"member load " + (i + 1)}
                  action={() =>
                    patch({
                      ...owner,
                      member_loads: removeAt(owner.member_loads ?? [], i),
                    })
                  }
                />
              </td>
            </tr>
          ))}
        </Table>
      </>
    );
  }
  function renderEditor() {
    if (page === "nodes")
      return (
        <Table heads={["Name", ...axes(project.dimensionality), ""]}>
          {project.nodes.map((n, i) => (
            <tr
              key={n.name}
              className={selection?.name === n.name ? "selected" : ""}
              onClick={() => setSelection({ kind: "node", name: n.name })}
              onContextMenu={(e) =>
                tableContext(e, { kind: "node", name: n.name })
              }
            >
              <td>
                <Text
                  label={"Node " + n.name + " name"}
                  value={n.name}
                  onChange={(v) => rename("nodes", i, v)}
                />
              </td>
              {n.coordinates.map((v, j) => (
                <td key={j}>
                  <Numeric
                    onInvalid={numericError}
                    label={n.name + " " + axes(project.dimensionality)[j]}
                    value={v}
                    onChange={(x) =>
                      edit({
                        ...project,
                        nodes: updateAt(project.nodes, i, {
                          ...n,
                          coordinates: updateAt(n.coordinates, j, x),
                        }),
                      })
                    }
                  />
                </td>
              ))}
              <td>
                <Delete
                  label={n.name}
                  action={() => deleteObject({ kind: "node", name: n.name })}
                />
              </td>
            </tr>
          ))}
        </Table>
      );
    if (page === "sections")
      return (
        <Table heads={["Name", ...sectionHeaders, ""]}>
          {project.sections.map((s, i) => (
            <tr key={s.name}>
              <td>
                <Text
                  label={"Section " + s.name + " name"}
                  value={s.name}
                  onChange={(v) => rename("sections", i, v)}
                />
              </td>
              {sectionProperties.map((key, j) => (
                <td key={key}>
                  <Numeric
                    onInvalid={numericError}
                    label={s.name + " " + sectionHeaders[j]}
                    value={key === "weight_per_length" ? (s[key] ?? 0) : s[key]}
                    onChange={(v) => patchSection(i, key, v)}
                  />
                </td>
              ))}
              <td>
                <Delete
                  label={s.name}
                  action={() => {
                    if (project.beams.some((b) => b.section === s.name)) {
                      fail(
                        "Remove or reassign members using this section first.",
                      );
                      return;
                    }
                    edit({
                      ...project,
                      sections: removeAt(project.sections, i),
                    });
                  }}
                />
              </td>
            </tr>
          ))}
        </Table>
      );
    if (page === "native")
      return (
        <>
          <p className="table-note">ShellMITC4 requires a 3D Frame model and four ordered planar convex nodes. stdBrick requires a separate 3D Solid model and eight ordered rectangular corner nodes. Edit explicit properties and connectivity; no automatic mesh or self-weight.</p>
          <Table heads={["Element","Native type","Property","Ordered connected nodes",""]}>
            {nativeElements.map(e => (
              <tr key={e.name} className={selection?.name===e.name?"selected":""}
                onClick={()=>setSelection({kind:"element",name:e.name})}
                onContextMenu={event=>tableContext(event,{kind:"element",name:e.name})}>
                <td>{e.name}</td><td>{"section" in e ? "ShellMITC4" : "stdBrick"}</td>
                <td>{"section" in e ? e.section : e.material}</td><td>{e.nodes.join(", ")}</td>
                <td><Delete label={e.name} action={()=>deleteObject({kind:"element",name:e.name})}/></td>
              </tr>
            ))}
          </Table>
          {!nativeElements.length && <p className="table-note">Define a shell section or solid material, then select ordered existing nodes using Native elements.</p>}
          <button className="add" disabled={!hasMeshProperty || isPlanar} onClick={()=>setDialog("native-mesh")}>Generate structured mesh…</button>
        </>
      );
    if (page === "members")
      return (
        <Table
          heads={[
            "Name",
            "Start node",
            "End node",
            "Section",
            "Transformation",
            "Angle (rad)",
            "",
          ]}
        >
          {project.beams.map((b, i) => (
            <tr
              key={b.name}
              className={selection?.name === b.name ? "selected" : ""}
              onClick={() => setSelection({ kind: "element", name: b.name })}
              onContextMenu={(e) =>
                tableContext(e, { kind: "element", name: b.name })
              }
            >
              <td>
                <Text
                  label={"Member " + b.name + " name"}
                  value={b.name}
                  onChange={(v) => rename("beams", i, v)}
                />
              </td>
              {(["start", "end", "section"] as const).map((key) => (
                <td key={key}>
                  <Dropdown
                    label={b.name + " " + key}
                    value={b[key]}
                    onChange={(v) => patchMemberProperty(b, { [key]: v })}
                    options={key === "section" ? sectionNames : nodeNames}
                  />
                </td>
              ))}
              <td>
                <Dropdown
                  label={b.name + " transformation"}
                  value={b.transf_type ?? "Linear"}
                  options={transformations}
                  onChange={(v) =>
                    patchMemberProperty(b, {
                      transf_type: v as FrameTransformation,
                    })
                  }
                />
              </td>
              <td>
                {isPlanar ? (
                  "0"
                ) : (
                  <Numeric
                    label={b.name + " local angle radians"}
                    value={b.angle ?? 0}
                    onInvalid={numericError}
                    onChange={(v) => patchMemberProperty(b, { angle: v })}
                  />
                )}
              </td>
              <td>
                <Delete
                  label={b.name}
                  action={() => deleteObject({ kind: "element", name: b.name })}
                />
              </td>
            </tr>
          ))}
        </Table>
      );
    if (page === "supports")
      return (
        <Table heads={["Node", ...dofLabels(project.dimensionality), ""]}>
          {project.supports.map((s, i) => (
            <tr key={i}>
              <td>
                <Dropdown
                  label={"Support " + i + " node"}
                  value={s.node}
                  options={nodeNames.filter(
                    (n) =>
                      n === s.node ||
                      !project.supports.some((o) => o.node === n),
                  )}
                  onChange={(node) =>
                    edit({
                      ...project,
                      supports: updateAt(project.supports, i, { ...s, node }),
                    })
                  }
                />
              </td>
              {s.dofs.map((v, j) => (
                <td key={j} className="checkcell">
                  <input
                    type="checkbox"
                    aria-label={
                      s.node + " fix " + dofLabels(project.dimensionality)[j]
                    }
                    checked={v}
                    onChange={(e) =>
                      edit({
                        ...project,
                        supports: updateAt(project.supports, i, {
                          ...s,
                          dofs: updateAt(s.dofs, j, e.target.checked),
                        }),
                      })
                    }
                  />
                </td>
              ))}
              <td>
                <Delete
                  label={"support " + s.node}
                  action={() =>
                    edit({
                      ...project,
                      supports: removeAt(project.supports, i),
                    })
                  }
                />
              </td>
            </tr>
          ))}
        </Table>
      );
    if (page === "patterns")
      return (
        <>
          <div className="case-tabs">
            {patterns.map((p) => (
              <button
                key={p.name}
                className={activePattern?.name === p.name ? "active" : ""}
                onClick={() => setPatternName(p.name)}
              >
                {p.name}
              </button>
            ))}
            <button className="add" onClick={() => openPatternDialog()}>
              + New pattern
            </button>
          </div>
          {!activePattern ? (
            <div className="empty">
              <strong>No load patterns defined</strong>
              <p>
                Define reusable nodal and uniform load assignments, then
                reference them from named static load cases.
              </p>
            </div>
          ) : (
            <>
              <div className="case-name">
                <span>Pattern name</span>
                <strong>{activePattern.name}</strong>
                <button onClick={() => openPatternDialog(activePattern.name)}>
                  Edit pattern
                </button>
                <button
                  className="danger"
                  onClick={() => {
                    try {
                      edit(deleteLoadPattern(project, activePattern.name));
                      setPatternName("");
                    } catch (e) {
                      fail(e);
                    }
                  }}
                >
                  Delete pattern
                </button>
              </div>
              <p className="table-note">
                Explicit load assignments for this reusable pattern. No
                automatic self-weight is included.
              </p>
              {renderAssignments(activePattern, patchPatternAssignments, () =>
                addPatternMember(),
              )}
            </>
          )}
        </>
      );
    if (page === "loads")
      return (
        <>
          <div className="case-tabs">
            {project.cases.map((c) => (
              <button
                key={c.name}
                className={c.name === caseName ? "active" : ""}
                onClick={() => selectCase(c.name)}
              >
                {c.name}
              </button>
            ))}
            <button className="add" onClick={() => openCaseDialog()}>
              + New case
            </button>
          </div>
          {!activeCase ? (
            <div className="empty">
              <strong>No load cases defined</strong>
              <p>
                Create a named static case before assigning loads or running
                analysis.
              </p>
            </div>
          ) : (
            <>
              <div className="case-name">
                <span>Case name</span>
                <Text
                  label="Active case name"
                  value={activeCase.name}
                  onChange={(v) => rename("cases", caseIndex, v)}
                />
                <button onClick={() => openCaseDialog(activeCase.name)}>
                  Edit case definition…
                </button>
                <button
                  className="danger"
                  onClick={() => {
                    try {
                      const next = deleteLoadCase(project, activeCase.name);
                      edit(next, { caseName: next.cases[0]?.name ?? "" });
                    } catch (e) {
                      fail(e);
                    }
                  }}
                >
                  Delete case
                </button>
              </div>
              {hasPatternFactors(activeCase) ? (
                <>
                  <p className="table-note">
                    Reusable pattern factors applied in this static case. Assign
                    loads under Load patterns; this case cannot mix inline
                    assignments.
                  </p>
                  <Table heads={["Load pattern", "Scale factor"]}>
                    {Object.entries(activeCase.pattern_factors ?? {}).map(
                      ([name, value]) => (
                        <tr key={name}>
                          <td>{name}</td>
                          <td>{fmt(value)}</td>
                        </tr>
                      ),
                    )}
                  </Table>
                </>
              ) : (
                <>
                  {patterns.length > 0 && (
                    <p className="table-note">
                      Legacy inline case, or an empty case. Define pattern
                      factors using Edit case definition when no inline
                      assignments are present.
                    </p>
                  )}
                  {renderAssignments(activeCase, patchCaseAssignments, () =>
                    addMemberLoad(),
                  )}
                </>
              )}
            </>
          )}
        </>
      );
    if (page === "combinations")
      return (
        <>
          <p className="table-note">
            Project-specific factor definitions only. No design code factors are
            assumed. Evaluate combinations through the headless workflow; the
            browser runs individual named cases.
          </p>
          <Table heads={["Combination", "Explicit case factors", ""]}>
            {(project.combinations ?? []).map((c) => (
              <tr key={c.name}>
                <td>{c.name}</td>
                <td>
                  {Object.entries(c.factors)
                    .map(([name, factor]) => factor + " × " + name)
                    .join("  +  ")}
                </td>
                <td>
                  <div className="combo-actions">
                    <button
                      aria-label={"Edit combination " + c.name}
                      onClick={() => {
                        setCombinationName(c.name);
                        setDialog("combination");
                      }}
                    >
                      Edit
                    </button>
                    <Delete
                      label={"combination " + c.name}
                      action={() =>
                        edit({
                          ...project,
                          combinations: (project.combinations ?? []).filter(
                            (v) => v.name !== c.name,
                          ),
                        })
                      }
                    />
                  </div>
                </td>
              </tr>
            ))}
          </Table>
          {!project.combinations?.length && (
            <div className="empty">No combinations defined yet.</div>
          )}
        </>
      );
    if (page === "sequences")
      return continuumModel
        ? <p className="table-note">Retained-state sequence execution is currently supported for frame-only models. Native shell/solid elements support independent static cases.</p>
        : <SequenceEditor project={project} onEdit={edit} onError={fail} />;
    if (page === "dynamics")
      return continuumModel ? <p className="table-note">Modal and response spectrum execution currently supports frame-only models. Native shell/solid elements support independent static cases.</p> : (
        <DynamicsEditor
          project={project}
          tab={dynamicsTab}
          onTab={setDynamicsTab}
          onEdit={edit}
          onError={fail}
          disabled={running}
        />
      );
    const batchPanel = batch && (
      <BatchResults
        batch={batch.response}
        selected={caseName}
        onSelect={selectCase}
      />
    );
    if (!activeStep)
      return (
        <>
          {batchPanel}
          <div className="empty">
            <strong>
              {batch?.response.cases.find((c) => c.case_name === caseName)
                ?.status === "failed"
                ? "Selected case failed · no results available"
                : "No analysis results"}
            </strong>
            <p>
              Select a load case and run the static analysis to inspect nodal
              results.
            </p>
          </div>
        </>
      );
    return (
      <>
        {batchPanel}
        <ResultsTable
          project={project}
          result={result!}
          step={activeStep}
          stepIndex={step}
          onSelect={setSelection}
          selected={selection}
          onExportCsv={exportResultCsv}
          onExportRecord={exportAnalysisRecord}
          onDiagram={() => openMemberDemand()}
        />
      </>
    );
  }
  const menus: MenuGroup[] = [
    {
      label: "File",
      groups: [
        [
          {
            label: "New model…",
            onClick: newProject,
            disabled: running,
            shortcut: "Ctrl+N",
          },
          {
            label: "New building template…",
            onClick: () => setDialog("building-template"),
            disabled: running,
          },
          {
            label: "Open JSON…",
            onClick: () => fileInput.current?.click(),
            disabled: running,
            shortcut: "Ctrl+O",
          },
          {
            label: "Save JSON",
            onClick: save,
            disabled: running,
            shortcut: "Ctrl+S",
          },
        ],
        [
          { label: "Load example", onClick: reset, disabled: running },
          { label: "Load shell example", onClick: () => loadNativeExample("shell"), disabled: running },
          { label: "Load solid example", onClick: () => loadNativeExample("solid"), disabled: running },
          { label: "New solid model…", onClick: newSolidProject, disabled: running },
        ],
        [
          {
            label: "Version history…",
            onClick: () => setDialog("versions"),
            disabled: running,
          },
        ],
        [
          {
            label: "Export analysis record JSON",
            onClick: exportAnalysisRecord,
            disabled: running || !result,
          },
        ],
      ],
    },
    {
      label: "Edit",
      groups: [
        [
          {
            label: "Undo",
            onClick: () => historyMove("undo"),
            disabled: running || !history.past.length,
            shortcut: "Ctrl+Z",
          },
          {
            label: "Redo",
            onClick: () => historyMove("redo"),
            disabled: running || !history.future.length,
            shortcut: "Ctrl+Y",
          },
        ],
        [
          {
            label: "Batch assign / replicate…",
            onClick: () => setDialog("bulk"),
            disabled: running || (!project.nodes.length && !project.beams.length),
          },
          {
            label: "Edit selected object",
            onClick: () => selection && editObject(selection),
            disabled: !selection || running,
          },
          {
            label: "Delete selected object",
            onClick: () => selection && deleteObject(selection),
            disabled: !selection || running,
          },
        ],
      ],
    },
    {
      label: "Select",
      groups: [
        [
          {
            label: "Select objects",
            onClick: () => changeDrawMode("select"),
            checked: activeDrawMode === "select",
          },
          {
            label: "Clear selection",
            onClick: () => setSelection(null),
            disabled: !selection,
          },
        ],
      ],
    },
    {
      label: "Draw",
      groups: [
        [
          {
            label: "Draw node",
            onClick: () => changeDrawMode("node"),
            disabled: running,
            checked: activeDrawMode === "node",
          },
          {
            label: "Draw member",
            onClick: () => changeDrawMode("beam"),
            disabled: running || isSolid,
            checked: activeDrawMode === "beam",
          },
        ],
        [
          {
            label: "Stop drawing",
            onClick: () => changeDrawMode("select"),
            disabled: activeDrawMode === "select",
          },
        ],
      ],
    },
    {
      label: "Define",
      groups: [
        [
          {
            label: "Load cases…",
            onClick: () => openCaseDialog(activeCase?.name),
            disabled: running,
          },
          {
            label: "Load patterns…",
            onClick: () => {
              setPage("patterns");
              openPatternDialog(activePattern?.name);
            },
            disabled: running,
          },
          {
            label: "Load combinations…",
            onClick: () => {
              setPage("combinations");
              setCombinationName(undefined);
              setDialog("combination");
            },
            disabled: running || !project.cases.length,
          },
          {
            label: "Static sequences",
            onClick: () => setPage("sequences"),
            disabled: continuumModel,
          },
          {
            label: "Mass sources",
            disabled: continuumModel,
            onClick: () => {
              setPage("dynamics");
              setDynamicsTab("mass");
            },
          },
          {
            label: "Modal cases",
            disabled: continuumModel,
            onClick: () => {
              setPage("dynamics");
              setDynamicsTab("modal");
            },
          },
          {
            label: "Response spectra",
            disabled: continuumModel,
            onClick: () => {
              setPage("dynamics");
              setDynamicsTab("spectrum");
            },
          },
          {
            label: "Reference grids and levels…",
            onClick: () => setDialog("reference-grid"),
            disabled: running,
          },
          {
            label: "Native elements…",
            onClick: () => setDialog("native-elements"),
            disabled: running || isPlanar,
          },
          {
            label: "Native structured mesh…",
            onClick: () => setDialog("native-mesh"),
            disabled: running || isPlanar || !hasMeshProperty,
          },
          { label: "Elastic sections", onClick: () => setPage("sections"), disabled:isSolid },
          {
            label: "Import W-shape from catalog…",
            onClick: () => setDialog("catalog"),
            disabled: running || isSolid,
          },
          { label: "Supports", onClick: () => setPage("supports") },
        ],
      ],
    },
    {
      label: "Assign",
      groups: [
        [
          {
            label: "Batch assign selected objects…",
            onClick: () => setDialog("bulk"),
            disabled: running || (!project.nodes.length && !project.beams.length),
          },
          {
            label: "Fixed support to selected node",
            onClick: () =>
              selection?.kind === "node" && assignSupport(selection.name),
            disabled: selection?.kind !== "node" || running,
          },
          {
            label: "Nodal load to selected node (inline case)",
            onClick: () =>
              selection?.kind === "node" && assignLoad(selection.name),
            disabled:
              selection?.kind !== "node" ||
              running ||
              hasPatternFactors(activeCase),
          },
          {
            label: "Global UDL to selected member (inline case)",
            onClick: () =>
              selection?.kind === "element" && assignMemberLoad(selection.name),
            disabled:
              !selectedBeam ||
              running ||
              hasPatternFactors(activeCase),
          },
        ],
        [
          {
            label:
              "Nodal load to active pattern" +
              (activePattern ? " · " + activePattern.name : ""),
            onClick: () =>
              selection?.kind === "node" && addPatternNodal(selection.name),
            disabled: !activePattern || selection?.kind !== "node" || running,
          },
          {
            label:
              "Global UDL to active pattern" +
              (activePattern ? " · " + activePattern.name : ""),
            onClick: () =>
              selection?.kind === "element" &&
              assignPatternMember(selection.name),
            disabled:
              !activePattern || !selectedBeam || running,
          },
        ],
      ],
    },
    {
      label: "Analysis",
      groups: [
        [
          {
            label: "Analysis options…",
            onClick: () => setDialog("analysis"),
            disabled: running,
          },
          {
            label: "Set Load Cases to Run…",
            onClick: () => setDialog("batch"),
            disabled: running || !project.cases.length,
          },
          {
            label: "Run static sequence…",
            onClick: () => setPage("sequences"),
            disabled: running || continuumModel || !project.sequence_cases?.length,
          },
          {
            label: "Run analysis",
            onClick: () => void analyze(),
            disabled: running || !activeCase,
            title: !activeCase ? "Define a static load case first" : undefined,
            shortcut: "Ctrl+R",
          },
        ],
        [
          {
            label: "Results",
            onClick: () => setPage("results"),
            disabled: !result && !batch,
          },
        ],
      ],
    },
    {
      label: "View",
      groups: [
        [
          {
            label: "Nodes",
            onClick: () => setShowNodes((v) => !v),
            checked: showNodes,
          },
          {
            label: "Deformed shape",
            onClick: () => setShowDeformed((v) => !v),
            disabled: !result || isolatedCaseView,
            checked: showDeformed && !!result && !isolatedCaseView,
          },
          {
            label: "Show member force diagram…",
            onClick: () => openMemberDemand(),
            disabled: !result || !selectedBeam,
          },
        ],
      ],
    },
    {
      label: "Options",
      groups: [
        [
          {
            label: "Grid snap",
            onClick: () => setSnapGrid((v) => !v),
            checked: snapGrid,
          },
          {
            label: "Endpoint snap",
            onClick: () => setSnapEnds((v) => !v),
            checked: snapEnds,
          },
          {
            label: "Midpoint snap",
            onClick: () => setSnapMid((v) => !v),
            checked: snapMid,
          },
          {
            label: "Orthogonal drawing",
            onClick: () => setOrtho((v) => !v),
            checked: ortho,
          },
        ],
      ],
    },
  ];
  return (
    <div className="studio">
      <header className="top">
        <div className="brand">
          <span className="logo">▱</span>
          <div>
            OSMG <strong>Studio</strong>
            <small>OPEN STRUCTURAL MODELING</small>
          </div>
        </div>
        <div className="project-title">
          <Text
            label="Model name"
            value={project.name}
            onChange={(name) =>
              name
                ? edit({ ...project, name })
                : fail("Model name cannot be empty.")
            }
          />
          <span>
            {project.dimensionality} · {project.units}
            <span
              className={dirty ? "dirty-state dirty" : "dirty-state"}
              aria-label="Project save state"
            >
              {dirty ? "● Unsaved changes" : "No unsaved changes"}
            </span>
            {attachedProject && (
              <span className="dirty-state" title={attachedProject.fingerprint}>
                {" "}
                · {attachedProject.project_id} r{attachedProject.revision}
              </span>
            )}
          </span>
        </div>
        <div className="top-actions">
          <button
            className="history-action"
            aria-label="Undo model edit"
            title="Undo (Ctrl+Z)"
            onClick={() => historyMove("undo")}
            disabled={running || !history.past.length}
          >
            ↶
          </button>
          <button
            className="history-action"
            aria-label="Redo model edit"
            title="Redo (Ctrl+Y)"
            onClick={() => historyMove("redo")}
            disabled={running || !history.future.length}
          >
            ↷
          </button>
          <button onClick={reset} disabled={running}>
            Example
          </button>
          <button onClick={() => fileInput.current?.click()} disabled={running}>
            Open JSON
          </button>
          <input
            type="file"
            ref={fileInput}
            accept=".json,application/json"
            hidden
            onChange={(e) => void load(e.target.files?.[0])}
          />
          <button onClick={save} disabled={running}>
            Save JSON
          </button>
          <button onClick={() => setDialog("versions")} disabled={running}>
            Versions
          </button>
          <button
            className="primary"
            onClick={() => void analyze()}
            disabled={running || !activeCase}
            title={!activeCase ? "Define a static load case first" : undefined}
          >
            {running ? "Solving…" : "▶ Run analysis"}
          </button>
        </div>
      </header>
      <MenuBar menus={menus} />
      <div className="ribbon">
        <span className="ribbon-title">PROJECT</span>
        <label>
          Dimensionality{" "}
          <Dropdown
            label="Dimensionality"
            value={project.dimensionality}
            options={["2D Frame", "3D Frame", "3D Solid"]}
            onChange={(v) => {
              if (running) return;
              if (
                (project.mass_sources?.length ?? 0) ||
                (project.modal_cases?.length ?? 0) ||
                (project.response_spectrum_cases?.length ?? 0)
              ) {
                fail(
                  "Dimension conversion is unavailable while mass, modal or spectrum definitions exist. Revise those definitions first.",
                );
                return;
              }
              if (
                project.dimensionality === "3D Frame" &&
                v === "2D Frame" &&
                !window.confirm(
                  "Convert to XZ plane? Out-of-plane geometry, load components and 3D local angles will be discarded.",
                )
              )
                return;
              try {edit(changeDimension(project, v as Dimension));setSelection(null);}
              catch(e) {fail(e);}
            }}
          />
        </label>
        <label>
          Unit system{" "}
          <Text
            label="Unit system"
            value={project.units}
            onChange={(units) =>
              units
                ? edit({ ...project, units })
                : fail("Unit system cannot be empty.")
            }
          />
        </label>
        <span className="separator" />
        <label>
          Case{" "}
          <Dropdown
            label="Analysis case"
            value={caseName}
            options={project.cases.map((c) => c.name)}
            onChange={selectCase}
          />
        </label>
        <label>
          Steps{" "}
          <Numeric
            onInvalid={numericError}
            label="Static load steps"
            value={steps}
            onChange={(x) => {
              if (!running) {
                if (!Number.isInteger(x) || x < 1 || x > 100) {
                  numericError(
                    "Static load steps must be an integer from 1 to 100. Previous value retained.",
                  );
                  return;
                }
                edit(
                  project,
                  { steps: x },
                  "Analysis steps changed · rerun analysis",
                );
              }
            }}
          />
        </label>
        <span className="ribbon-info">
          {activeCase
            ? "Independent native static · consistent units"
            : "Define a static load case to run analysis"}
        </span>
      </div>
      <div className="layout">
        <aside className="explorer">
          <div className="side-label">MODEL EXPLORER</div>
          <div className="project-card">
            <div className="project-icon">▥</div>
            <div>
              <strong>{project.name}</strong>
              <small>
                {project.dimensionality} · {project.units}
              </small>
            </div>
          </div>
          <nav>
            {(Object.keys(labels) as Page[]).map((k) => (
              <button
                key={k}
                className={page === k ? "nav-row active" : "nav-row"}
                onClick={() => setPage(k)}
              >
                <span className="nav-icon">{glyphs[k]}</span>
                <span>{labels[k]}</span>
                <span className="count">{counts[k]}</span>
              </button>
            ))}
          </nav>
          <div className="side-label workflow-label">MODEL STATUS</div>
          <div className="workflow-status">
            <i className={running ? "running" : result ? "success" : ""} />
            <div>
              <strong>
                {running
                  ? "Solving"
                  : result
                    ? "Results current"
                    : "Ready to edit"}
              </strong>
              <p>
                {result
                  ? result.case_name + " · " + result.steps.length + " steps"
                  : "Build the model and run a load case."}
              </p>
            </div>
          </div>
          <div className="side-foot">
            LOCAL SESSION
            <br />
            <span>OSMG / OpenSeesPy</span>
          </div>
        </aside>
        <main className="workspace">
          <div className="view-title">
            <span>
              <i className="live-dot" /> STRUCTURAL VIEW
            </span>
            <div>
              <label>
                <input
                  type="checkbox"
                  checked={showNodes}
                  onChange={(e) => setShowNodes(e.target.checked)}
                />{" "}
                Nodes
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={showDeformed && !isolatedCaseView}
                  onChange={(e) => setShowDeformed(e.target.checked)}
                  disabled={!result || isolatedCaseView}
                />{" "}
                Deformed
              </label>
              <label>
                Scale{" "}
                <Numeric
                  onInvalid={numericError}
                  value={scale}
                  label="Deformation scale"
                  onChange={(x) => {
                    invalidNumeric.current = false;
                    setScale(Math.max(0, x));
                  }}
                />
              </label>
            </div>
          </div>
          <div className="draw-toolbar" aria-label="Drawing tools">
            <div className="draw-modes">
              <span>DRAW</span>
              <button
                aria-pressed={activeDrawMode === "select"}
                onClick={() => changeDrawMode("select")}
              >
                ↖ Select
              </button>
              <button
                aria-pressed={activeDrawMode === "node"}
                disabled={running}
                onClick={() => changeDrawMode("node")}
              >
                ⊙ Node
              </button>
              <button
                aria-pressed={activeDrawMode === "beam"}
                disabled={running || isSolid}
                onClick={() => changeDrawMode("beam")}
              >
                ╱ Member
              </button>
            </div>
            <>
              {!isPlanar && (
                <>
                  <label>
                    Plane{" "}
                    <Dropdown
                      label="Drawing work plane"
                      value={workPlane}
                      options={["XY", "XZ", "YZ"]}
                      onChange={(v) => setWorkPlane(v as WorkPlaneName)}
                    />
                  </label>
                  <label>
                    {workPlane === "XY" ? "Z" : workPlane === "XZ" ? "Y" : "X"}{" "}
                    offset{" "}
                    <Numeric
                      label="Work plane offset"
                      value={planeOffset}
                      onInvalid={numericError}
                      onChange={setPlaneOffset}
                    />
                  </label>
                  {!!normalDatums.length && (
                    <label>
                      Datum{" "}
                      <select
                        aria-label="Named work plane datum"
                        value={normalDatums.find((line) => line.coordinate === planeOffset)?.name ?? ""}
                        onChange={(e) => {
                          const line = normalDatums.find((datum) => datum.name === e.target.value);
                          if (line) setPlaneOffset(line.coordinate);
                        }}
                      >
                        <option value="">Custom offset</option>
                        {normalDatums.map((line) => (
                          <option value={line.name} key={line.name}>
                            {line.name} ({line.coordinate})
                          </option>
                        ))}
                      </select>
                    </label>
                  )}
                </>
              )}
              <label>
                Grid{" "}
                <Numeric
                  label="Drawing grid spacing"
                  value={gridSpacing}
                  onInvalid={numericError}
                  onChange={(x) => {
                    if (x <= 0) {
                      numericError("Grid spacing must be positive.");
                      return;
                    }
                    setGridSpacing(x);
                    invalidNumeric.current = false;
                  }}
                />
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={snapGrid}
                  onChange={(e) => setSnapGrid(e.target.checked)}
                />{" "}
                Grid snap
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={snapEnds}
                  onChange={(e) => setSnapEnds(e.target.checked)}
                />{" "}
                Ends
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={snapMid}
                  onChange={(e) => setSnapMid(e.target.checked)}
                />{" "}
                Midpoints
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={ortho}
                  onChange={(e) => setOrtho(e.target.checked)}
                />{" "}
                Ortho
              </label>
              <label>
                Section{" "}
                <Dropdown
                  label="Drawing section"
                  value={selectedDrawSection}
                  options={sectionNames}
                  onChange={setDrawSection}
                />
              </label>
            </>
          </div>
          <section className="viewport">
            <Viewport
              model={currentModel}
              referenceGrids={project.reference_grids}
              displacements={
                isolatedCaseView ? undefined : activeStep?.displacements
              }
              scale={scale}
              selected={selection}
              onSelect={choose}
              onContextMenu={openContext}
              supports={project.supports}
              loads={
                isolatedCaseView
                  ? undefined
                  : page === "patterns"
                    ? activePattern?.loads
                    : appliedLoads?.loads
              }
              showDeformed={
                showDeformed &&
                !!result &&
                activeDrawMode === "select" &&
                page !== "patterns" &&
                !isolatedCaseView
              }
              showNodes={showNodes}
              draw={drawSettings}
              onDrawNode={(point) => draw(point)}
              onDrawMember={(start, end) => draw(start, end)}
            />
          </section>
          <div className="view-status">
            <span>
              <i className="legend base" /> Undeformed
            </span>
            {result &&
              showDeformed &&
              activeDrawMode === "select" &&
              page !== "patterns" &&
              !isolatedCaseView && (
                <span>
                  <i className="legend deform" /> Deformed · ×{scale}
                </span>
              )}
            <span>
              <i className="legend selected" /> Selection
            </span>
            <span className="right">
              {page === "sequences"
                ? "Sequence model geometry · "
                : page === "dynamics"
                  ? "Dynamic model geometry · "
                  : page === "patterns" && activePattern
                    ? "Pattern " + activePattern.name + " · "
                    : activeCase
                      ? "Case " + activeCase.name + " · "
                      : ""}
              {project.units} · {project.nodes.length} nodes ·{" "}
              {project.beams.length} members{nativeElements.length ? " · " + nativeElements.length + " native elements" : ""}
            </span>
          </div>
          <section className="editor">
            <div className="editor-head">
              <div>
                <span className="eyebrow">MODEL DATA</span>
                <h2>{labels[page]}</h2>
              </div>
              {action && (
                <button
                  className="primary small"
                  disabled={running}
                  onClick={action}
                >
                  +{" "}
                  {page === "loads" || page === "patterns"
                    ? "Nodal load"
                    : page === "members"
                      ? "Member"
                      : page === "native" ? "Edit native elements" : labels[page].slice(0, -1)}
                </button>
              )}
              {page === "results" && result && (
                <label>
                  Recorded step{" "}
                  <select
                    aria-label="Recorded step"
                    value={step}
                    onChange={(e) => setStep(Number(e.target.value))}
                  >
                    {result.steps.map((s, i) => (
                      <option key={i} value={i}>
                        Step {i + 1} · {s.label}
                      </option>
                    ))}
                  </select>
                </label>
              )}
            </div>
            <fieldset disabled={running}>{renderEditor()}</fieldset>
          </section>
        </main>
        <aside className="inspector">
          <div className="side-label">OBJECT INSPECTOR</div>
          <Inspector
            project={project}
            selection={selection}
            result={isolatedCaseView ? null : result}
            step={step}
          />
          <div className="inspector-note">
            <strong>Analysis scope</strong>
            <p>
              {continuumModel
                ? "Native shell/solid independent static cases. No modal, sequence or response combinations for these elements yet."
                : "Elastic frame members · independent and retained-state static, linear modal and SRSS analysis."}
              {" "}Coordinates, properties, loads and results use the declared consistent unit system. No design checks.
            </p>
          </div>
        </aside>
      </div>
      {context && (
        <div
          className="context-menu"
          role="menu"
          aria-label="Model object actions"
          style={{ left: context.x, top: context.y }}
          onClick={(e) => e.stopPropagation()}
        >
          <div className="context-heading">
            {context.selection.kind === "node" ? "NODE" : "MEMBER"} ·{" "}
            {context.selection.name}
          </div>
          <button
            role="menuitem"
            onClick={() => {
              editObject(context.selection);
              setContext(null);
            }}
          >
            ✎ Edit properties
          </button>
          {context.selection.kind === "node" && (
            <>
              <button
                role="menuitem"
                onClick={() => {
                  assignSupport(context.selection.name);
                  setContext(null);
                }}
              >
                △{" "}
                {project.supports.some((s) => s.node === context.selection.name)
                  ? "Edit support"
                  : "Assign fixed support"}
              </button>
              <button
                role="menuitem"
                disabled={hasPatternFactors(activeCase)}
                onClick={() => {
                  assignLoad(context.selection.name);
                  setContext(null);
                }}
              >
                ↓{" "}
                {activeCase?.loads.some(
                  (l) => l.node === context.selection.name,
                )
                  ? "Edit nodal load"
                  : "Assign nodal load"}
              </button>
            </>
          )}
          {context.selection.kind === "element" && project.beams.some(b=>b.name===context.selection.name) && (
            <button
              role="menuitem"
              disabled={hasPatternFactors(activeCase)}
              onClick={() => {
                assignMemberLoad(context.selection.name);
                setContext(null);
              }}
            >
              ↓{" "}
              {activeCase?.member_loads?.some(
                (l) => l.member === context.selection.name,
              )
                ? "Edit global UDL"
                : "Assign global UDL"}
            </button>
          )}
          {activePattern && (context.selection.kind === "node" || project.beams.some(b=>b.name===context.selection.name)) && (
            <button
              role="menuitem"
              onClick={() => {
                if (context.selection.kind === "node")
                  addPatternNodal(context.selection.name);
                else assignPatternMember(context.selection.name);
                setContext(null);
              }}
            >
              ↓ Assign load to pattern {activePattern.name}
            </button>
          )}
          {result && context.selection.kind === "element" && project.beams.some(b=>b.name===context.selection.name) && (
            <button
              role="menuitem"
              onClick={() => {
                openMemberDemand(context.selection.name);
                setContext(null);
              }}
            >
              ≋ Show member force diagram
            </button>
          )}
          {result && (
            <button
              role="menuitem"
              onClick={() => {
                setPage("results");
                setContext(null);
              }}
            >
              ≋ Inspect results
            </button>
          )}
          <button
            role="menuitem"
            className="danger context-delete"
            onClick={() => {
              deleteObject(context.selection);
              setContext(null);
            }}
          >
            × Delete object
          </button>
        </div>
      )}
      {dialog === "native-mesh" && (
        <NativeMeshDialog project={project} onCancel={()=>setDialog(null)}
          onApply={(model)=>{validateProject(model);edit(model,undefined,"Native structured mesh created");setPage("native");setDrawMode("select");setDialog(null);}} />
      )}
      {dialog === "native-elements" && (
        <NativeElementsDialog project={project} onCancel={()=>setDialog(null)}
          onApply={(model)=>{validateProject(model);edit(model,undefined,"Native element model edited");setPage("native");setDialog(null);}} />
      )}
      {dialog === "reference-grid" && (
        <GridDialog
          project={project}
          onCancel={() => setDialog(null)}
          onAccept={(model) => {
            if (running) return;
            validateProject(model);
            edit(model, undefined, "Reference grids and levels updated");
            setDialog(null);
          }}
        />
      )}
      {dialog === "building-template" && (
        <BuildingTemplateDialog
          onCancel={() => setDialog(null)}
          onCreate={(model) => {
            if (running || !confirmReplacement("Create the generated building")) return;
            validateProject(model);
            edit(model, { caseName: model.cases[0]?.name, steps: 4 },
              "Building template created · run analysis to refresh results");
            setSelection(null);
            setDrawMode("select");
            setContext(null);
            setPage("nodes");
            setDialog(null);
          }}
        />
      )}
      {dialog === "bulk" && (
        <BulkModelDialog
          project={project}
          selected={selection}
          onCancel={() => setDialog(null)}
          onApply={(model) => {
            if (running) return;
            validateProject(model);
            edit(model, undefined, "Batch model edit applied");
            setDrawMode("select");
            setContext(null);
            setDialog(null);
          }}
        />
      )}
      {dialog === "catalog" && (
        <CatalogDialog
          project={project}
          onCancel={() => setDialog(null)}
          onAccept={(section) => {
            if (running) return;
            const updated = { ...project, sections: [...project.sections, section] };
            validateProject(updated);
            edit(updated, undefined, "Catalog section imported");
            setPage("sections");
            setDialog(null);
          }}
        />
      )}
      {dialog === "case" && (
        <LoadCaseDialog
          cases={project.cases}
          patterns={patterns}
          initialCaseName={caseDialogName}
          onCancel={() => setDialog(null)}
          onCommit={({ originalName, name, patternFactors }) => {
            try {
              if (
                allAnalysisCaseNames(project).some(
                  (n) => n === name && n !== originalName,
                )
              )
                throw Error(
                  "Static, modal and spectrum case names must be unique together.",
                );
              let next = project;
              if (originalName) {
                next = renameLoadCase(project, originalName, name);
                next = {
                  ...next,
                  cases: next.cases.map((c) =>
                    c.name === name
                      ? c.pattern_factors === undefined &&
                        !Object.keys(patternFactors).length
                        ? c
                        : { ...c, pattern_factors: patternFactors }
                      : c,
                  ),
                };
              } else
                next = {
                  ...project,
                  cases: [
                    ...project.cases,
                    {
                      name,
                      loads: [],
                      ...(Object.keys(patternFactors).length
                        ? { pattern_factors: patternFactors }
                        : {}),
                    },
                  ],
                };
              edit(next, { caseName: name });
              setDialog(null);
              setPage("loads");
            } catch (e) {
              return e instanceof Error ? e.message : String(e);
            }
          }}
        />
      )}
      {dialog === "pattern" && (
        <LoadPatternDialog
          patterns={patterns}
          initialName={patternDialogName}
          onCancel={() => setDialog(null)}
          onCommit={({ originalName, name }) => {
            try {
              const next = originalName
                ? renameLoadPattern(project, originalName, name)
                : {
                    ...project,
                    load_patterns: [...patterns, { name, loads: [] }],
                  };
              edit(next);
              setPatternName(name);
              setDialog(null);
              setPage("patterns");
            } catch (e) {
              fail(e);
            }
          }}
        />
      )}
      {dialog === "member" && memberDialog && (
        <FrameMemberDialog
          member={memberDialog}
          dimension={project.dimensionality}
          nodeNames={nodeNames}
          sectionNames={sectionNames}
          onCancel={() => setDialog(null)}
          onCommit={(next) => {
            try {
              edit(replaceMember(project, memberDialog.name, next));
              setSelection({ kind: "element", name: next.name });
              setDialog(null);
              return undefined;
            } catch (e) {
              return e instanceof Error ? e.message : String(e);
            }
          }}
        />
      )}
      {dialog === "batch" && (
        <CaseBatchDialog
          project={project}
          currentCase={caseName}
          initialSteps={steps}
          onRun={(options) => void runBatch(options)}
          onCancel={() => setDialog(null)}
        />
      )}
      {dialog === "analysis" && (
        <AnalysisOptionsDialog
          cases={project.cases}
          initialCaseName={activeCase?.name}
          initialSteps={steps}
          onCancel={() => setDialog(null)}
          onCommit={({ caseName: nextCase, steps: nextSteps }) => {
            if (nextCase !== caseName || nextSteps !== steps) {
              edit(
                project,
                { caseName: nextCase, steps: nextSteps },
                "Analysis options updated",
              );
            }
            setDialog(null);
          }}
        />
      )}
      {dialog === "combination" && (
        <LoadCombinationDialog
          cases={project.cases}
          combinations={project.combinations ?? []}
          initialName={combinationName}
          onCancel={() => setDialog(null)}
          onCommit={({ originalName, name, factors }) => {
            const combination = { name, factors };
            const combinations = originalName
              ? (project.combinations ?? []).map((c) =>
                  c.name === originalName ? combination : c,
                )
              : [...(project.combinations ?? []), combination];
            edit({ ...project, combinations });
            setDialog(null);
            setPage("combinations");
          }}
        />
      )}
      {dialog === "versions" && (
        <VersionHistory
          model={project}
          attached={attachedProject}
          dirty={dirty}
          onClose={() => setDialog(null)}
          onCommitted={committedSnapshot}
          onOpen={openSnapshot}
        />
      )}
      {dialog === "demand" && result && demandMember && (
        <DemandDialog
          document={projectDocument}
          result={result}
          member={demandMember}
          stepIndex={step}
          onClose={() => {
            setDialog(null);
            setDemandMember(null);
          }}
        />
      )}
      {error && (
        <div className="error-banner" role="alert">
          <div>
            <strong>Model / analysis warning</strong>
            <p>{error}</p>
          </div>
          <button
            aria-label="Dismiss warning"
            onClick={() => {
              invalidNumeric.current = false;
              setError("");
            }}
          >
            ×
          </button>
        </div>
      )}
      <footer>
        <div role="status">
          {error
            ? "Action requires attention"
            : message ||
              "Ready · define model, assign load cases, run analysis"}
        </div>
        <span>OSMG STUDIO / PREVIEW</span>
      </footer>
    </div>
  );
}

function ResultsTable({
  project,
  result,
  step,
  stepIndex,
  onSelect,
  selected,
  onExportCsv,
  onExportRecord,
  onDiagram,
}: {
  project: Project;
  result: Result;
  step: Result["steps"][number];
  stepIndex: number;
  onSelect: (s: Selection) => void;
  selected: Selection | null;
  onExportCsv: (kind: ResultKind) => void;
  onExportRecord: () => void;
  onDiagram: () => void;
}) {
  const [kind, setKind] = useState<ResultKind>("displacements");
  const hasMember =
    !!step.member_forces && Object.keys(step.member_forces).length > 0;
  const hasNative = !!step.element_nodal_actions && Object.keys(step.element_nodal_actions).length > 0;
  const activeKind =
    (kind === "member_forces" && !hasMember) || (kind === "element_nodal_actions" && !hasNative) ||
    (isPointKind(kind) && !hasPointRows(step, kind)) ? "displacements" : kind;
  const selectedFrame = selected?.kind === "element" && project.beams.some(b=>b.name===selected.name);
  const components = forceComponents(project.dimensionality),
    heads =
      activeKind === "displacements"
        ? dofLabels(project.dimensionality)
        : loadLabels(project.dimensionality);
  const provenance = result.provenance;
  return (
    <>
      <div className="result-tabs">
        <button
          className={activeKind === "displacements" ? "active" : ""}
          onClick={() => setKind("displacements")}
        >
          Displacements
        </button>
        <button
          className={activeKind === "reactions" ? "active" : ""}
          onClick={() => setKind("reactions")}
        >
          Reactions
        </button>
        <button
          className={activeKind === "member_forces" ? "active" : ""}
          disabled={!hasMember}
          onClick={() => setKind("member_forces")}
          title={
            hasMember
              ? "Native local member-end resisting actions"
              : "Member-end actions not recorded"
          }
        >
          Member end actions
        </button>
        <button className={activeKind === "element_nodal_actions" ? "active" : ""}
          disabled={!hasNative} onClick={()=>setKind("element_nodal_actions")}>
          Native element nodal actions
        </button>
        {pointKinds.filter(k => hasPointRows(step,k)).map(k =>
          <button key={k} className={activeKind === k ? "active" : ""} onClick={() => setKind(k)}>
            {pointLabels[k]}
          </button>
        )}
        <span>{result.unit_system} · unscaled</span>
        <button
          className="result-export"
          onClick={() => onExportCsv(activeKind)}
        >
          Export CSV
        </button>
        <button onClick={onExportRecord}>Analysis JSON</button>
        <button
          disabled={!selectedFrame}
          title={
            !selectedFrame
              ? "Select a member in the viewport or end action table"
              : undefined
          }
          onClick={onDiagram}
        >
          Member diagram
        </button>
      </div>
      <div className="result-convention">
        {result.case_name} · recorded step {stepIndex + 1} ·{" "}
        {resultConvention[activeKind]}
      </div>
      {isPointKind(activeKind) ? (
        <PointResponseResults result={result} step={step} kind={activeKind} selection={selected} onSelect={onSelect}/>
      ) : activeKind === "element_nodal_actions" ? (
        <NativeElementResults project={project} result={result} step={step} selection={selected} onSelect={onSelect}/>
      ) : activeKind === "member_forces" ? (
        <Table heads={["Member", "End", ...components]}>
          {Object.entries(step.member_forces ?? {}).flatMap(([name, actions]) =>
            (["i", "j"] as const).map((end) => (
              <tr
                key={name + end}
                onClick={() => onSelect({ kind: "element", name })}
                className={
                  selected?.kind === "element" && selected.name === name
                    ? "selected"
                    : ""
                }
              >
                <td>{name}</td>
                <td>{end}</td>
                {components.map((key) => (
                  <td key={key} className="result-number">
                    {fmt(actions[end][key])}
                  </td>
                ))}
              </tr>
            )),
          )}
        </Table>
      ) : (
        <Table heads={["Node", ...heads]}>
          {Object.entries(step[activeKind]).map(([name, values]) => (
            <tr
              key={name}
              onClick={() => onSelect({ kind: "node", name })}
              className={
                selected?.kind === "node" && selected.name === name
                  ? "selected"
                  : ""
              }
            >
              <td>{name}</td>
              {values.map((v, i) => (
                <td key={i} className="result-number">
                  {fmt(v)}
                </td>
              ))}
            </tr>
          ))}
        </Table>
      )}
      {provenance ? (
        <details className="provenance">
          <summary>
            Analysis provenance · {provenance.solver_version} ·{" "}
            {provenance.status}
          </summary>
          <dl>
            <dt>Run ID</dt>
            <dd>{provenance.run_id}</dd>
            <dt>Input SHA-256</dt>
            <dd>{provenance.input_sha256}</dd>
            <dt>Topology SHA-256</dt>
            <dd>{provenance.topology_sha256}</dd>
            <dt>Started UTC</dt>
            <dd>{provenance.started_utc}</dd>
            <dt>Finished UTC</dt>
            <dd>{provenance.finished_utc}</dd>
            <dt>Completed steps</dt>
            <dd>{provenance.completed_steps}</dd>
            <dt>Final load factor</dt>
            <dd>{provenance.final_load_factor}</dd>
          </dl>
          <pre>{JSON.stringify(provenance.analysis_settings, null, 2)}</pre>
          <p>
            Native solve provenance records analysis execution; it is not
            evidence of design/code compliance.
          </p>
        </details>
      ) : (
        <p className="table-note">
          Solver provenance not provided by this backend version.
        </p>
      )}
    </>
  );
}
function Inspector({
  project,
  selection,
  result,
  step,
}: {
  project: Project;
  selection: Selection | null;
  result: Result | null;
  step: number;
}) {
  if (!selection)
    return (
      <div className="empty">
        <h3>Nothing selected</h3>
        <p>Pick a node or member in the view or data table.</p>
      </div>
    );
  if (selection.kind === "element") {
    const member = project.beams.find((b) => b.name === selection.name);
    if (!member) {
      const native = [...(project.shells ?? []),...(project.bricks ?? [])].find(e=>e.name===selection.name);
      if (!native) return <div className="empty">Object not found</div>;
      return <>
        <h2>{native.name}</h2>
        <span className="type-tag">{"section" in native ? "ShellMITC4" : "stdBrick"}</span>
        <dl><dt>Property</dt><dd>{"section" in native ? native.section : native.material}</dd>
          <dt>Ordered nodes</dt><dd>{native.nodes.join(", ")}</dd></dl>
        {result?.steps[step]?.element_nodal_actions?.[native.name] && <p>Native global nodal resisting actions and integration-point demands are available on the Results tab; not frame diagrams.</p>}
      </>;
    }
    const actions = result?.steps[step]?.member_forces?.[member.name];
    return (
      <>
        <h2>{member.name}</h2>
        <span className="type-tag">ELASTIC BEAM</span>
        <dl>
          <dt>Start node</dt>
          <dd>{member.start}</dd>
          <dt>End node</dt>
          <dd>{member.end}</dd>
          <dt>Section</dt>
          <dd>{member.section}</dd>
          <dt>Transformation</dt>
          <dd>{member.transf_type ?? "Linear"}</dd>
          <dt>Local angle (rad)</dt>
          <dd>{fmt(member.angle ?? 0)}</dd>
        </dl>
        {actions && (
          <>
            <h3>Local end actions</h3>
            <p>Native resisting actions, not section-force signs.</p>
            {(["i", "j"] as const).map((end) => (
              <div key={end}>
                <h3>
                  End {end} · {end === "i" ? member.start : member.end}
                </h3>
                <dl>
                  {forceComponents(project.dimensionality).map((key) => (
                    <div key={key}>
                      <dt>{key}</dt>
                      <dd>{fmt(actions[end][key])}</dd>
                    </div>
                  ))}
                </dl>
              </div>
            ))}
          </>
        )}
      </>
    );
  }
  const n = project.nodes.find((n) => n.name === selection.name);
  if (!n) return <div className="empty">Node not found</div>;
  const vals = result?.steps[step]?.displacements[n.name],
    reactions = result?.steps[step]?.reactions[n.name];
  const support = project.supports.find((s) => s.node === n.name);
  return (
    <>
      <h2>{n.name}</h2>
      <span className="type-tag">NODE</span>
      <h3>Coordinates</h3>
      <dl>
        {n.coordinates.map((v, i) => (
          <div key={i}>
            <dt>{axes(project.dimensionality)[i]}</dt>
            <dd>{fmt(v)}</dd>
          </div>
        ))}
      </dl>
      <h3>Support</h3>
      <p>
        {support
          ? dofLabels(project.dimensionality)
              .filter((_, i) => support.dofs[i])
              .join(", ") || "Free"
          : "Free"}
      </p>
      {vals && (
        <>
          <h3>Displacements</h3>
          <dl>
            {vals.map((v, i) => (
              <div key={i}>
                <dt>{dofLabels(project.dimensionality)[i]}</dt>
                <dd>{fmt(v)}</dd>
              </div>
            ))}
          </dl>
          <small>Recorded step {step + 1} · unscaled</small>
        </>
      )}
      {reactions && (
        <>
          <h3>Reactions</h3>
          <dl>
            {reactions.map((v, i) => (
              <div key={i}>
                <dt>{loadLabels(project.dimensionality)[i]}</dt>
                <dd>{fmt(v)}</dd>
              </div>
            ))}
          </dl>
        </>
      )}
    </>
  );
}
