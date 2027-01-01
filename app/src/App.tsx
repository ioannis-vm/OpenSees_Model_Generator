import {
  useEffect,
  useRef,
  useState,
  type ReactNode,
  type MouseEvent,
} from "react";
import Viewport from "./Viewport";
import MenuBar, { type MenuGroup } from "./MenuBar";
import { LoadCaseDialog, AnalysisOptionsDialog } from "./StudioDialogs";
import {
  type Project,
  type Page,
  type Selection,
  type Result,
  type Dimension,
  type Section,
  type DrawPoint,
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
  results: "Results",
};
const glyphs: Record<Page, string> = {
  nodes: "⬡",
  sections: "▰",
  members: "╱",
  supports: "△",
  loads: "↓",
  results: "≋",
};
const fmt = (x: number | undefined) =>
  x === undefined
    ? "—"
    : Number.isFinite(x)
      ? Number(x.toPrecision(6)).toString()
      : "—";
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
  const [draft, setDraft] = useState(value === undefined ? "" : String(value));
  useEffect(() => setDraft(value === undefined ? "" : String(value)), [value]);
  const valid = draft.trim() !== "" && Number.isFinite(Number(draft));
  function commit() {
    if (!valid) {
      setDraft(value === undefined ? "" : String(value));
      onInvalid(label + ": enter a finite number. Previous value retained.");
    } else {
      const next = Number(draft);
      if (next !== value) onChange(next);
      setDraft(value === undefined ? "" : String(value));
    }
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
      value={draft}
      onChange={(e) => setDraft(e.currentTarget.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") e.currentTarget.blur();
        if (e.key === "Escape")
          setDraft(value === undefined ? "" : String(value));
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
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  return (
    <input
      aria-label={label}
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => {
        if (draft.trim() !== value) onChange(draft.trim());
        setDraft(value === draft.trim() ? draft : value);
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter") e.currentTarget.blur();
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
  const [project, setProject] = useState<Project>(makeExample);
  const [page, setPage] = useState<Page>("nodes");
  const [selection, setSelection] = useState<Selection | null>({
    kind: "node",
    name: "N2",
  });
  const [caseName, setCaseName] = useState("WIND");
  const [steps, setSteps] = useState(4);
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
  const [snapGrid, setSnapGrid] = useState(true);
  const [snapEnds, setSnapEnds] = useState(true);
  const [snapMid, setSnapMid] = useState(true);
  const [ortho, setOrtho] = useState(false);
  const [drawSection, setDrawSection] = useState("S1");
  const [dialog, setDialog] = useState<"case" | "analysis" | null>(null);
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
  const projectRef = useRef(project);
  projectRef.current = project;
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
  const activeDrawMode = isPlanar && !running ? drawMode : "select";
  useEffect(() => {
    if (!isPlanar) setDrawMode("select");
  }, [isPlanar]);
  function changeDrawMode(mode: "select" | "node" | "beam") {
    if (mode !== "select" && (!isPlanar || running)) {
      fail("Direct drawing is available only for 2D frames.");
      return;
    }
    if (mode === "beam" && !selectedDrawSection) {
      fail("Define an elastic section before drawing members.");
      return;
    }
    setDrawMode(mode);
    setError("");
    setMessage(
      mode === "node"
        ? "Draw node · click a point in the XZ viewport"
        : mode === "beam"
          ? "Draw member · choose the start and end points"
          : "Select objects",
    );
  }
  function draw(start: DrawPoint, end?: DrawPoint) {
    try {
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

  function edit(p: Project) {
    if (running) return;
    invalidNumeric.current = false;
    setProject(p);
    setResult(null);
    setStep(0);
    setError("");
    setMessage("Model edited · run analysis to refresh results");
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
      if (selection?.kind === "element" && selection.name === old)
        setSelection({ kind: "element", name });
    } else {
      p.cases = project.cases.map((c, j) => (j === i ? { ...c, name } : c));
      if (caseName === old) setCaseName(name);
    }
    edit(p);
  }
  function selectCase(name: string) {
    if (running) return;
    setCaseName(name);
    setResult(null);
    setStep(0);
    setMessage("Load case selected");
    setError("");
  }
  function newProject() {
    if (
      !window.confirm(
        "Create a new model? Unsaved edits in the current model will be replaced.",
      )
    )
      return;
    const p = makeExample();
    p.name = "Untitled model";
    p.nodes = [];
    p.beams = [];
    p.supports = [];
    p.cases = [{ name: "DEAD", loads: [] }];
    edit(p);
    setCaseName("DEAD");
    setDrawMode("select");
    setSelection(null);
    setPage("nodes");
    setMessage("New empty model");
  }
  function reset() {
    setDrawMode("select");
    const p = makeExample();
    edit(p);
    setCaseName("WIND");
    setPage("nodes");
    setSelection({ kind: "node", name: "N2" });
    setMessage("Example loaded");
  }
  function save() {
    try {
      validateProject(project);
    } catch (e) {
      fail(e);
      return;
    }
    const a = document.createElement("a");
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(project, null, 2)], {
        type: "application/json",
      }),
    );
    a.href = url;
    a.download =
      (project.name.replace(/[^a-z0-9-]+/gi, "_") || "model") + ".osmg.json";
    a.click();
    URL.revokeObjectURL(url);
    setMessage("Model saved as JSON");
  }
  async function load(file: File | undefined) {
    setDrawMode("select");
    if (!file) return;
    try {
      const p: unknown = JSON.parse(await file.text());
      validateProject(p);
      edit(p);
      setCaseName(p.cases[0].name);
      setSelection(null);
      setPage("nodes");
      setMessage("Model opened");
    } catch (e) {
      fail(e);
    }
    if (fileInput.current) fileInput.current.value = "";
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
      if (!project.nodes.length || !project.beams.length)
        throw Error("Create at least one beam and its nodes before analysis.");
      if (!Number.isInteger(steps) || steps < 1 || steps > 100)
        throw Error("Choose 1–100 static load steps.");
      setDrawMode("select");
      setRunning(true);
      const original = project;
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
      if (projectRef.current !== original)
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
    } else
      edit({
        ...project,
        beams: project.beams.filter((b) => b.name !== s.name),
      });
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
    if (!activeCase) return;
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
    edit({ ...project, cases: [...project.cases, { name, loads: [] }] });
    setCaseName(name);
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
                  action={() => {
                    edit({ ...project, beams: removeAt(project.beams, i) });
                    setSelection(null);
                  }}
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
                  disabled={project.cases.length === 1}
                  onClick={() => {
                    const cases = removeAt(project.cases, caseIndex);
                    edit({ ...project, cases });
                    setCaseName(cases[0].name);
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
            </>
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
        step={activeStep}
        onSelect={(name) => setSelection({ kind: "node", name })}
        selected={selection?.name}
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
      ],
    },
    {
      label: "Edit",
      groups: [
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
            disabled: !isPlanar || running,
            checked: activeDrawMode === "node",
          },
          {
            label: "Draw member",
            onClick: () => changeDrawMode("beam"),
            disabled: !isPlanar || running,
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
            disabled: running,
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
            disabled: !isPlanar,
          },
          {
            label: "Endpoint snap",
            onClick: () => setSnapEnds((v) => !v),
            checked: snapEnds,
            disabled: !isPlanar,
          },
          {
            label: "Midpoint snap",
            onClick: () => setSnapMid((v) => !v),
            checked: snapMid,
            disabled: !isPlanar,
          },
          {
            label: "Orthogonal drawing",
            onClick: () => setOrtho((v) => !v),
            checked: ortho,
            disabled: !isPlanar,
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
            onChange={(name) => edit({ ...project, name })}
          />
          <span>
            {project.dimensionality} · {project.units}
          </span>
        </div>
        <div className="top-actions">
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
          <button
            className="primary"
            onClick={() => void analyze()}
            disabled={running}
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
            onChange={(units) => edit({ ...project, units })}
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
                invalidNumeric.current = false;
                setSteps(x);
                setResult(null);
                setMessage("Analysis steps changed · rerun analysis");
              }
            }}
          />
        </label>
        <span className="ribbon-info">
          Linear elastic static · consistent units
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
                disabled={!isPlanar || running}
                onClick={() => changeDrawMode("node")}
              >
                ⊙ Node
              </button>
              <button
                aria-pressed={activeDrawMode === "beam"}
                disabled={!isPlanar || running}
                onClick={() => changeDrawMode("beam")}
              >
                ╱ Member
              </button>
            </div>
            {isPlanar ? (
              <>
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
            ) : (
              <span className="draw-note">
                Direct drawing: 2D XZ only. Edit 3D model geometry in the
                tables.
              </span>
            )}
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
              draw={{
                mode: activeDrawMode,
                gridSpacing,
                snapGrid,
                snapEnds,
                snapMid,
                ortho,
              }}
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
          {result && context.selection.kind === "node" && (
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
              edit({
                ...project,
                cases: [...project.cases, { name, loads: [] }],
              });
              setCaseName(name);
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
              setCaseName(nextCase);
              setSteps(nextSteps);
              setResult(null);
              setStep(0);
              setMessage("Analysis options updated");
            }
            setDialog(null);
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
  step,
  onSelect,
  selected,
}: {
  project: Project;
  step: Result["steps"][number];
  onSelect: (n: string) => void;
  selected?: string;
}) {
  const [kind, setKind] = useState<"displacements" | "reactions">(
    "displacements",
  );
  const heads =
    kind === "displacements"
      ? dofLabels(project.dimensionality)
      : loadLabels(project.dimensionality);
  const data = step[kind];
  return (
    <>
      <div className="result-tabs">
        <button
          className={kind === "displacements" ? "active" : ""}
          onClick={() => setKind("displacements")}
        >
          Displacements
        </button>
        <button
          className={kind === "reactions" ? "active" : ""}
          onClick={() => setKind("reactions")}
        >
          Reactions
        </button>
        <span>{project.units} · unscaled</span>
      </div>
      <Table heads={["Node", ...heads]}>
        {Object.entries(data).map(([name, values]) => (
          <tr
            key={name}
            onClick={() => onSelect(name)}
            className={selected === name ? "selected" : ""}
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
