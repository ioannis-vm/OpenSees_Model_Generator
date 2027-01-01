import { useState } from "react";
import { DesktopDialog } from "./StudioDialogs";
import { validateProject, type Project, type Section } from "./model";
import "./building-template.css";

const properties = [
  ["e_mod", "E"], ["g_mod", "G"], ["area", "A"],
  ["i_y", "Iy"], ["inertia", "Iz"], ["j_mod", "J"],
] as const;
type Property = (typeof properties)[number][0];
type SectionDraft = Record<Property, string> & { name: string };
const makeSection = (name: string): SectionDraft => ({
  name, e_mod: "", g_mod: "", area: "", i_y: "", inertia: "", j_mod: "",
});
function finite(text: string, label: string, positive = false) {
  const number = Number(text);
  if (!text.trim() || !Number.isFinite(number) || (positive && number <= 0)) {
    throw new Error(label + " must be a " + (positive ? "positive " : "") + "finite number.");
  }
  return number;
}
function gridRows(text: string, label: string) {
  const rows = text.trim().split(/\r?\n/).filter((row) => row.trim()).map((row) => {
    const parts = row.trim().split(/\s*,\s*/);
    if (parts.length !== 2 || !/^[A-Za-z0-9_-]{1,20}$/.test(parts[0])) {
      throw new Error(label + ": enter one name,coordinate pair per line (letters, numbers, _ or -).");
    }
    return { name: parts[0], coordinate: finite(parts[1], label) };
  });
  if (rows.length < 2 || new Set(rows.map((row) => row.name)).size !== rows.length ||
      rows.some((row, i) => i > 0 && row.coordinate <= rows[i - 1].coordinate)) {
    throw new Error(label + " requires at least two unique names in strictly increasing coordinate order.");
  }
  return rows;
}
function parseFloors(text: string) {
  return text.trim().split(/\r?\n/).filter((row) => row.trim()).map((row) => {
    const [level, basis, fx, fy, fz, ...extra] = row.trim().split(/\s*,\s*/);
    if (!level || !["total_equal", "total_tributary_area", "per_area"].includes(basis) || extra.length || fz === undefined) {
      throw new Error("Floor load format: level,basis,Fx,Fy,Fz.");
    }
    return { level, basis, values: [finite(fx, "Fx"), finite(fy, "Fy"), finite(fz, "Fz")] };
  });
}

export default function BuildingTemplateDialog({ onCancel, onCreate }: {
  onCancel: () => void;
  onCreate: (project: Project) => void;
}) {
  const [name, setName] = useState("Building frame");
  const [units, setUnits] = useState("");
  const [x, setX] = useState("A,0\nB,6");
  const [y, setY] = useState("1,0\n2,5");
  const [levels, setLevels] = useState("Base,0\nRoof,3.5");
  const [sections, setSections] = useState([makeSection("Frame")]);
  const [role, setRole] = useState([0, 0, 0]);
  const [restraints, setRestraints] = useState([false, false, false, false, false, false]);
  const [caseName, setCaseName] = useState("STATIC");
  const [floorLoads, setFloorLoads] = useState("");
  const [model, setModel] = useState<Project | null>(null);
  const [recipe, setRecipe] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  function invalidate() { setModel(null); setRecipe(null); setError(""); }
  function sectionValue(index: number, key: keyof SectionDraft, value: string) {
    setSections((old) => old.map((section, i) => i === index ? { ...section, [key]: value } : section));
  }
  async function submit() {
    if (busy) return;
    if (model) { onCreate(model); return; }
    setError("");
    setBusy(true);
    try {
      if (!units.trim()) throw new Error("Declare the consistent force-length unit system.");
      if (!restraints.some(Boolean)) throw new Error("Select at least one explicit fixed base DOF.");
      const specification = {
        name, units,
        x_grid: gridRows(x, "X grid"),
        y_grid: gridRows(y, "Y grid"),
        levels: gridRows(levels, "Levels").map(({ name, coordinate }) => ({ name, elevation: coordinate })),
        sections: sections.map((s) => Object.fromEntries([
          ["name", s.name],
          ...properties.map(([key, label]) => [key, finite(s[key], s.name + " " + label, true)]),
        ]) as Section),
        columns: sections[role[0]].name,
        beams_x: sections[role[1]].name,
        beams_y: sections[role[2]].name,
        base_dofs: restraints,
        cases: [{ name: caseName, floor_forces: parseFloors(floorLoads) }],
      };
      const response = await fetch("/api/building-template", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(specification),
      });
      const body = await response.json();
      if (!response.ok) {
        throw new Error(typeof body.detail === "string" ? body.detail :
          (body.detail ?? []).map((d: {loc?: string[]; msg?: string}) =>
            `${d.loc?.join(".")}: ${d.msg}`).join("; ") || "Template expansion failed.");
      }
      validateProject(body);
      setRecipe(JSON.stringify(specification, null, 2));
      setModel(body);
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(false); }
  }
  function downloadRecipe() {
    if (!recipe) return;
    const url = URL.createObjectURL(new Blob([recipe], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = (name.replace(/[^a-z0-9-]+/gi, "_") || "building") + ".recipe.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return <DesktopDialog title="New building template" submitLabel={busy ? "Preparing…" : model ? "Create building" : "Preview"}
    onSubmit={() => { void submit(); }} onCancel={onCancel} error={error}>
    <fieldset className="building-template" disabled={busy} onChange={invalidate}>
      <p>Generate connected, orthogonal 3D elastic frame members. All values must use your declared consistent units. Grid and level labels name the generated nodes and members; they are not live parametric constraints.</p>
      <label>Building name <input value={name} onChange={(e) => setName(e.target.value)} /></label>
      <label>Model units <input value={units} placeholder="e.g. N-m" onChange={(e) => setUnits(e.target.value)} /></label>
      <div className="building-template-grid">
        <label>X grid (name,coordinate)<textarea value={x} rows={4} onChange={(e) => setX(e.target.value)} /></label>
        <label>Y grid (name,coordinate)<textarea value={y} rows={4} onChange={(e) => setY(e.target.value)} /></label>
        <label>Levels (name,elevation)<textarea value={levels} rows={4} onChange={(e) => setLevels(e.target.value)} /></label>
      </div>
      <p>First elevation is the base. Beams connect adjacent grid intersections only at elevated levels. Columns span each consecutive pair of levels.</p>
      {sections.map((s, i) => <fieldset key={i} className="building-template-section"><legend>Section {i + 1}</legend>
        <label>Section {i + 1} name<input value={s.name} onChange={(e) => sectionValue(i, "name", e.target.value)} /></label>
        <div className="building-template-properties">{properties.map(([key, label]) =>
          <label key={key}>Section {i + 1} {label}<input inputMode="decimal" value={s[key]} onChange={(e) => sectionValue(i, key, e.target.value)} /></label>
        )}</div>
      </fieldset>)}
      <button type="button" onClick={() => { setSections((old) => [...old, makeSection("Frame" + (old.length + 1))]); invalidate(); }}
        disabled={sections.length >= 12}>Add section</button>
      <div className="building-template-grid">{["Columns", "X beams", "Y beams"].map((label, i) =>
        <label key={label}>{label} section<select value={role[i]} onChange={(e) => setRole((old) => old.map((v, j) => j === i ? Number(e.target.value) : v))}>
          {sections.map((s, j) => <option key={j} value={j}>{s.name || `Section ${j + 1}`}</option>)}
        </select></label>
      )}</div>
      <fieldset><legend>Fixed base DOFs (all base nodes)</legend>
        <div className="building-template-restraints">{["UX", "UY", "UZ", "RX", "RY", "RZ"].map((dof, i) =>
          <label key={dof}><input type="checkbox" checked={restraints[i]} onChange={(e) =>
            setRestraints((old) => old.map((v, j) => i === j ? e.target.checked : v))} />{dof}</label>
        )}</div>
        <button type="button" onClick={() => { setRestraints(Array(6).fill(true)); invalidate(); }}>Fix all</button>
      </fieldset>
      <label>Static case name<input value={caseName} onChange={(e) => setCaseName(e.target.value)} /></label>
      <label>Optional floor forces (level,basis,Fx,Fy,Fz)<textarea rows={3} value={floorLoads} onChange={(e) => setFloorLoads(e.target.value)} /></label>
      <p>Basis: total_equal (force shared equally), total_tributary_area (force shared by area), per_area (force per area). Signed global components only; leave blank for an empty case. No self-weight, mass, design factors, diaphragms or automatic combinations.</p>
    </fieldset>
    {recipe && <button type="button" onClick={downloadRecipe}>Download model recipe JSON</button>}
    {model && <p role="status" className="building-template-preview">Preview validated: {model.nodes.length} nodes, {model.beams.length} members, {model.supports.length} base supports, {model.cases[0].loads.length} nodal loads. Create building replaces the current model; no analysis is run.</p>}
  </DesktopDialog>;
}
