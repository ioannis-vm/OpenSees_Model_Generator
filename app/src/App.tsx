import {
  useEffect,
  useRef,
  useState,
  type ReactNode,
  type MouseEvent,
} from "react";
import Viewport from "./Viewport";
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
  supports: "Supports",
  loads: "Load cases",
  combinations: "Load combinations",
  results: "Results",
};
const glyphs: Record<Page, string> = {
  nodes: "⬡",
  sections: "▰",
  members: "╱",
  supports: "△",
  loads: "↓",
  combinations: "⊕",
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
    "case" | "analysis" | "combination" | "versions" | null
  >(null);
  const [combinationName, setCombinationName] = useState<string | undefined>();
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
        : p.beams.some((b) => b.name === old.name))
        ? old
        : null,
    );
  }
  function invalidate() {
    invalidNumeric.current = false;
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
  const ndm = axes(project.dimensionality).length,
    ndf = dofLabels(project.dimensionality).length;
  const nodeNames = project.nodes.map((n) => n.name),
    sectionNames = project.sections.map((s) => s.name);
  const activeStep = result?.steps[step];
  const currentModel = result?.model || viewModel(project);
  const isPlanar = project.dimensionality === "2D Frame";
  const selectedDrawSection = sectionNames.includes(drawSection)
    ? drawSection
    : sectionNames[0] || "";
  const activeDrawMode = !running ? drawMode : "select";
  const drawSettings = {
    mode: activeDrawMode,
    gridSpacing,
    snapGrid,
    snapEnds,
    snapMid,
    ortho,
    dimension: (isPlanar ? 2 : 3) as 2 | 3,
    plane: isPlanar ? ("XZ" as const) : workPlane,
    offset: isPlanar ? 0 : planeOffset,
  };
  useEffect(() => {
    setDrawMode("select");
  }, [project.dimensionality]);
  function changeDrawMode(mode: "select" | "node" | "beam") {
    if (mode !== "select" && running) return;
    if (mode === "beam" && !selectedDrawSection) {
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
    const current = historyRef.current;
    const next = commitDocument(
      current,
      makeDocument(p, { ...current.present.analysis, ...settings }),
    );
    if (next === current) return;
    updateHistory(next);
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
      p.beams = project.beams.map((b, j) => (j === i ? { ...b, name } : b));
      p.cases = project.cases.map((c) =>
        c.member_loads
          ? {
              ...c,
              member_loads: c.member_loads.map((l) =>
                l.member === old ? { ...l, member: name } : l,
              ),
            }
          : c,
      );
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
    setResult(null);
    try {
      validateProject(project);
      if (!activeCase)
        throw Error(
          "Define and select a static load case before running analysis.",
        );
      if (!project.nodes.length || !project.beams.length)
        throw Error("Create at least one beam and its nodes before analysis.");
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

  const choose = (s: Selection | null) => {
    setSelection(s);
    if (s && page !== "results")
      setPage(s.kind === "node" ? "nodes" : "members");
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
        project.supports.some((r) => r.node === s.name) ||
        project.cases.some((c) => c.loads.some((l) => l.node === s.name))
      ) {
        fail("Remove members, supports and loads referencing this node first.");
        return;
      }
      edit({
        ...project,
        nodes: project.nodes.filter((n) => n.name !== s.name),
      });
    } else {
      if (
        project.cases.some((c) =>
          c.member_loads?.some((l) => l.member === s.name),
        )
      ) {
        fail("Remove distributed loads referencing this member first.");
        return;
      }
      edit({
        ...project,
        beams: project.beams.filter((b) => b.name !== s.name),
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
  function editObject(s: Selection) {
    choose(s);
    setPage(s.kind === "node" ? "nodes" : "members");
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
    if (nodeNames.length < 2 || !sectionNames.length) {
      fail("Create two nodes and an elastic section first.");
      return;
    }
    let name = nextName(
      "B",
      project.beams.map((b) => b.name),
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
      ? (["e_mod", "area", "inertia"] as const)
      : (["e_mod", "area", "i_y", "inertia", "g_mod", "j_mod"] as const);
  const sectionHeaders =
    project.dimensionality === "2D Frame"
      ? ["E", "A", "I"]
      : ["E", "A", "Iy", "Iz", "G", "J"];
  const counts: Record<Page, number> = {
    nodes: project.nodes.length,
    sections: project.sections.length,
    members: project.beams.length,
    supports: project.supports.length,
    loads: project.cases.length,
    combinations: project.combinations?.length ?? 0,
    results: result?.steps.length || 0,
  };
  const action =
    page === "nodes"
      ? addNode
      : page === "sections"
        ? addSection
        : page === "members"
          ? addBeam
          : page === "supports"
            ? addSupport
            : page === "loads"
              ? addLoad
              : page === "combinations" && project.cases.length
                ? () => {
                    setCombinationName(undefined);
                    setDialog("combination");
                  }
                : undefined;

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
                  action={() => {
                    if (
                      project.beams.some(
                        (b) => b.start === n.name || b.end === n.name,
                      ) ||
                      project.supports.some((s) => s.node === n.name) ||
                      project.cases.some((c) =>
                        c.loads.some((l) => l.node === n.name),
                      )
                    ) {
                      fail(
                        "Remove members, supports and loads referencing this node first.",
                      );
                      return;
                    }
                    edit({ ...project, nodes: removeAt(project.nodes, i) });
                    setSelection(null);
                  }}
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
                    value={s[key]}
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
    if (page === "members")
      return (
        <Table heads={["Name", "Start node", "End node", "Section", ""]}>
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
                    onChange={(v) =>
                      edit({
                        ...project,
                        beams: updateAt(project.beams, i, { ...b, [key]: v }),
                      })
                    }
                    options={key === "section" ? sectionNames : nodeNames}
                  />
                </td>
              ))}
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
            <button className="add" onClick={addCase}>
              + New case
            </button>
          </div>
          {!activeCase && (
            <div className="empty">
              <strong>No load cases defined</strong>
              <p>
                Create a named static case before assigning loads or running
                analysis.
              </p>
            </div>
          )}
          {activeCase && (
            <>
              <div className="case-name">
                <span>Case name</span>
                <Text
                  label="Active case name"
                  value={activeCase.name}
                  onChange={(v) => rename("cases", caseIndex, v)}
                />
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
              <Table
                heads={["Node", ...loadLabels(project.dimensionality), ""]}
              >
                {activeCase.loads.map((l, i) => (
                  <tr key={i}>
                    <td>
                      <Dropdown
                        label={"Load " + i + " node"}
                        value={l.node}
                        options={nodeNames.filter(
                          (n) =>
                            n === l.node ||
                            !activeCase.loads.some((o) => o.node === n),
                        )}
                        onChange={(node) =>
                          edit({
                            ...project,
                            cases: updateAt(project.cases, caseIndex, {
                              ...activeCase,
                              loads: updateAt(activeCase.loads, i, {
                                ...l,
                                node,
                              }),
                            }),
                          })
                        }
                      />
                    </td>
                    {l.values.map((v, j) => (
                      <td key={j}>
                        <Numeric
                          onInvalid={numericError}
                          label={
                            l.node + " " + loadLabels(project.dimensionality)[j]
                          }
                          value={v}
                          onChange={(x) =>
                            edit({
                              ...project,
                              cases: updateAt(project.cases, caseIndex, {
                                ...activeCase,
                                loads: updateAt(activeCase.loads, i, {
                                  ...l,
                                  values: updateAt(l.values, j, x),
                                }),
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
                          edit({
                            ...project,
                            cases: updateAt(project.cases, caseIndex, {
                              ...activeCase,
                              loads: removeAt(activeCase.loads, i),
                            }),
                          })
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
                <button className="add" onClick={() => addMemberLoad()}>
                  + Uniform member load
                </button>
              </div>
              <p className="table-note">
                Global coordinates{" "}
                {project.dimensionality === "2D Frame"
                  ? "X, Z (Z is native OpenSees y)"
                  : "X, Y, Z"}
                . Values are signed force/length, not total force. Member loads
                are listed here; viewport arrows currently show nodal loads
                only.
              </p>
              <Table
                heads={[
                  "Member",
                  ...axes(project.dimensionality).map((axis) => "w" + axis),
                  "",
                ]}
              >
                {(activeCase.member_loads ?? []).map((l, i) => (
                  <tr key={i}>
                    <td>
                      <Dropdown
                        label={"Member load " + (i + 1) + " member"}
                        value={l.member}
                        options={project.beams.map((b) => b.name)}
                        onChange={(member) =>
                          patchMemberLoads(
                            updateAt(activeCase.member_loads ?? [], i, {
                              ...l,
                              member,
                            }),
                          )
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
                            patchMemberLoads(
                              updateAt(activeCase.member_loads ?? [], i, {
                                ...l,
                                values: updateAt(l.values, j, x),
                              }),
                            )
                          }
                        />
                      </td>
                    ))}
                    <td>
                      <Delete
                        label={"member load " + (i + 1)}
                        action={() =>
                          patchMemberLoads(
                            removeAt(activeCase.member_loads ?? [], i),
                          )
                        }
                      />
                    </td>
                  </tr>
                ))}
              </Table>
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
    if (!activeStep)
      return (
        <div className="empty">
          <strong>No analysis results</strong>
          <p>
            Select a load case and run the static analysis to inspect nodal
            results.
          </p>
        </div>
      );
    return (
      <ResultsTable
        project={project}
        result={result!}
        step={activeStep}
        stepIndex={step}
        onSelect={setSelection}
        selected={selection}
        onExportCsv={exportResultCsv}
        onExportRecord={exportAnalysisRecord}
      />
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
        [{ label: "Load example", onClick: reset, disabled: running }],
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
            disabled: running,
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
            onClick: () => setDialog("case"),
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
          { label: "Elastic sections", onClick: () => setPage("sections") },
          { label: "Supports", onClick: () => setPage("supports") },
        ],
      ],
    },
    {
      label: "Assign",
      groups: [
        [
          {
            label: "Fixed support to selected node",
            onClick: () =>
              selection?.kind === "node" && assignSupport(selection.name),
            disabled: selection?.kind !== "node" || running,
          },
          {
            label: "Nodal load to selected node",
            onClick: () =>
              selection?.kind === "node" && assignLoad(selection.name),
            disabled: selection?.kind !== "node" || running,
          },
          {
            label: "Global UDL to selected member",
            onClick: () =>
              selection?.kind === "element" && assignMemberLoad(selection.name),
            disabled: selection?.kind !== "element" || running,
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
            disabled: !result,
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
            disabled: !result,
            checked: showDeformed && !!result,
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
            options={["2D Frame", "3D Frame"]}
            onChange={(v) => {
              if (running) return;
              if (
                project.dimensionality === "3D Frame" &&
                v === "2D Frame" &&
                !window.confirm(
                  "Convert to XZ plane? Out-of-plane geometry and values will be discarded.",
                )
              )
                return;
              edit(changeDimension(project, v as Dimension));
              setSelection(null);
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
            ? "Linear elastic static · consistent units"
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
                  checked={showDeformed}
                  onChange={(e) => setShowDeformed(e.target.checked)}
                  disabled={!result}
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
                disabled={running}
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
              displacements={activeStep?.displacements}
              scale={scale}
              selected={selection}
              onSelect={choose}
              onContextMenu={openContext}
              supports={project.supports}
              loads={activeCase?.loads}
              showDeformed={
                showDeformed && !!result && activeDrawMode === "select"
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
            {result && showDeformed && activeDrawMode === "select" && (
              <span>
                <i className="legend deform" /> Deformed · ×{scale}
              </span>
            )}
            <span>
              <i className="legend selected" /> Selection
            </span>
            <span className="right">
              {project.units} · {project.nodes.length} nodes ·{" "}
              {project.beams.length} members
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
                  {page === "loads"
                    ? "Nodal load"
                    : page === "members"
                      ? "Member"
                      : labels[page].slice(0, -1)}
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
            result={result}
            step={step}
          />
          <div className="inspector-note">
            <strong>Analysis scope</strong>
            <p>
              Elastic beam-column models · linear static analysis. Coordinates,
              section properties, loads and results use the declared consistent
              unit system. No design checks.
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
          {context.selection.kind === "element" && (
            <button
              role="menuitem"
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
      {dialog === "case" && (
        <LoadCaseDialog
          cases={project.cases}
          initialCaseName={activeCase?.name}
          onCancel={() => setDialog(null)}
          onCommit={({ originalName, name }) => {
            if (originalName) {
              const i = project.cases.findIndex((c) => c.name === originalName);
              if (i >= 0) rename("cases", i, name);
            } else {
              edit(
                {
                  ...project,
                  cases: [...project.cases, { name, loads: [] }],
                },
                { caseName: name },
              );
            }
            setDialog(null);
            setPage("loads");
          }}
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
}: {
  project: Project;
  result: Result;
  step: Result["steps"][number];
  stepIndex: number;
  onSelect: (s: Selection) => void;
  selected: Selection | null;
  onExportCsv: (kind: ResultKind) => void;
  onExportRecord: () => void;
}) {
  const [kind, setKind] = useState<ResultKind>("displacements");
  const hasMember =
    !!step.member_forces && Object.keys(step.member_forces).length > 0;
  const activeKind =
    kind === "member_forces" && !hasMember ? "displacements" : kind;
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
        <span>{result.unit_system} · unscaled</span>
        <button
          className="result-export"
          onClick={() => onExportCsv(activeKind)}
        >
          Export CSV
        </button>
        <button onClick={onExportRecord}>Analysis JSON</button>
      </div>
      <div className="result-convention">
        {result.case_name} · recorded step {stepIndex + 1} ·{" "}
        {resultConvention[activeKind]}
      </div>
      {activeKind === "member_forces" ? (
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
    if (!member) return <div className="empty">Object not found</div>;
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
