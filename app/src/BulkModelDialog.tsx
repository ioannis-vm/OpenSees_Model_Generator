import { useEffect, useRef, useState } from "react";
import { DesktopDialog } from "./StudioDialogs";
import { axes, dofLabels, loadLabels, hasNativeElements, validateProject, type Project, type Selection } from "./model";
import "./bulk-model.css";

type Props = {
  project: Project;
  selected?: Selection | null;
  onApply: (project: Project) => void;
  onCancel: () => void;
};

type Preview = {
  model: Project;
  selected_nodes: string[];
  selected_members: string[];
};

function selectedNames(names: string[], name: string) {
  return names.includes(name) ? names.filter((n) => n !== name) : [...names, name];
}
const union = (old: string[], added: string[]) => [...new Set([...old, ...added])];

export default function BulkModelDialog({ project, selected, onApply, onCancel }: Props) {
  const replicationSupported = project.dimensionality !== "3D Solid" && !hasNativeElements(project);
  const [nodes, setNodes] = useState<string[]>(selected?.kind === "node" && project.nodes.some(n => n.name === selected.name) ? [selected.name] : []);
  const [members, setMembers] = useState<string[]>(selected?.kind === "element" && project.beams.some(b => b.name === selected.name) ? [selected.name] : []);
  const [sectionFilter, setSectionFilter] = useState(project.sections[0]?.name ?? "");
  const [elevation, setElevation] = useState("");
  const [kind, setKind] = useState<"assign" | "replicate">("assign");
  const [assignSection, setAssignSection] = useState("");
  const [assignSupports, setAssignSupports] = useState(false);
  const [loadPattern, setLoadPattern] = useState("");
  const [loadMode, setLoadMode] = useState<"add"|"replace">("add");
  const [loadVector, setLoadVector] = useState(loadLabels(project.dimensionality).map(() => "0"));
  const [dofs, setDofs] = useState(dofLabels(project.dimensionality).map(() => false));
  const [offset, setOffset] = useState(axes(project.dimensionality).map(() => "0"));
  const [count, setCount] = useState("1");
  const [copySupports, setCopySupports] = useState(false);
  const [copyLoads, setCopyLoads] = useState(false);
  const [copyMasses, setCopyMasses] = useState(false);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);
  const coordinates = new Map(project.nodes.map((n) => [n.name, n.coordinates]));
  const elevations = [...new Set(project.nodes.map((n) => n.coordinates.at(-1)))].sort((a, b) => Number(a) - Number(b));

  function invalidate(callback: () => void) {
    controller.current?.abort();
    setPreview(null); setError(""); setPending(false);
    callback();
  }

  async function submit() {
    if (preview) {
      onApply(preview.model);
      return;
    }
    if (pending) return;
    setError("");
    try {
      if (!nodes.length && !members.length) throw Error("Select at least one node or member.");
      if (kind === "assign" && !assignSection && !assignSupports && !loadPattern) throw Error("Specify a section, restraint or nodal load assignment.");
      if (kind === "assign" && loadPattern && loadVector.some(v => !v.trim() || !Number.isFinite(Number(v)))) throw Error("Enter a finite signed nodal load component for every DOF.");
      if (kind === "replicate" && !replicationSupported) throw Error("Replication is only supported for frame-only models.");
      if (kind === "replicate" && (offset.some((v) => !v.trim() || !Number.isFinite(Number(v))) || !count.trim() || !Number.isInteger(Number(count)) || Number(count) < 1 || Number(count) > 50)) throw Error("Enter finite translation components and an integer copy count from 1 to 50.");
      const operation = kind === "assign"
        ? { kind, section: assignSection || null, support_dofs: assignSupports ? dofs : null, nodal_load: loadPattern ? {pattern: loadPattern, mode: loadMode, values: loadVector.map(Number)} : null }
        : { kind, offset: offset.map(Number), count: Number(count), copy_supports: copySupports, copy_loads: copyLoads, copy_masses: copyMasses };
      const active = new AbortController();
      controller.current = active; setPending(true);
      const response = await fetch("/api/model-edit", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ model: project, nodes, members, operation }), signal: active.signal});
      const data = await response.json();
      if (!response.ok) throw Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail ?? data));
      validateProject(data.model);
      if (!Array.isArray(data.selected_nodes) || !Array.isArray(data.selected_members)) throw Error("Invalid edit response.");
      if (!active.signal.aborted) setPreview(data as Preview);
    } catch (err) {
      if (!(err instanceof Error && err.name === "AbortError")) setError(err instanceof Error ? err.message : String(err));
    } finally { setPending(false); }
  }

  return <DesktopDialog title="Batch assign / replicate" onCancel={onCancel} onSubmit={submit} error={error} submitLabel={preview ? "Apply model edit" : pending ? "Validating…" : "Preview model edit"}>
    <div className="bulk-controls">
      <p>Select exact object names or add objects by section or horizontal elevation. The selection is for this edit only, not a stored group.</p>
      <div className="bulk-filters">
        <label>Section filter<select aria-label="Section filter" value={sectionFilter} onChange={e => invalidate(() => setSectionFilter(e.target.value))}>
          {project.sections.map(s => <option key={s.name}>{s.name}</option>)}
        </select></label>
        <button type="button" disabled={!project.beams.length || !sectionFilter} onClick={() => invalidate(() => setMembers(union(members, project.beams.filter(b => b.section === sectionFilter).map(b => b.name))))}>Add members by section</button>
        <label>Elevation filter<select aria-label="Elevation filter" value={elevation} onChange={e => invalidate(() => setElevation(e.target.value))}>
          <option value="">Choose elevation</option>{elevations.map(z => <option key={z} value={z}>{z}</option>)}
        </select></label>
        <button type="button" disabled={elevation === ""} onClick={() => invalidate(() => {
          const z = Number(elevation);
          setNodes(union(nodes, project.nodes.filter(n => n.coordinates.at(-1) === z).map(n => n.name)));
          setMembers(union(members, project.beams.filter(b => coordinates.get(b.start)?.at(-1) === z && coordinates.get(b.end)?.at(-1) === z).map(b => b.name)));
        })}>Add nodes and horizontal members</button>
        <button type="button" onClick={() => invalidate(() => { setNodes([]); setMembers([]); })}>Clear selection</button>
      </div>
      <div className="bulk-panes">
        <fieldset><legend>Nodes ({nodes.length} selected)</legend>
          <div role="group" aria-label="Select nodes" className="bulk-object-list">{project.nodes.map(n => <label key={n.name}><input type="checkbox" checked={nodes.includes(n.name)} onChange={() => invalidate(() => setNodes(selectedNames(nodes, n.name)))}/>{n.name}</label>)}</div>
        </fieldset>
        <fieldset><legend>Members ({members.length} selected)</legend>
          <div role="group" aria-label="Select members" className="bulk-object-list">{project.beams.map(b => <label key={b.name}><input type="checkbox" checked={members.includes(b.name)} onChange={() => invalidate(() => setMembers(selectedNames(members, b.name)))}/>{b.name} ({b.section})</label>)}</div>
        </fieldset>
      </div>
      <label>Operation<select aria-label="Operation" value={kind} onChange={e => invalidate(() => setKind(e.target.value as "assign" | "replicate"))}>
        <option value="assign">Batch assign</option><option value="replicate" disabled={!replicationSupported}>Linear replicate</option>
      </select></label>
      {!replicationSupported && <p>Native shell or solid connectivity is not copied by this dialog. Batch restraint and nodal pattern assignments are supported; member section assignments apply only to frame beams.</p>}
      {kind === "assign" ? <>
        <label>Replace section on selected members<select aria-label="Replace section on selected members" disabled={!project.beams.length} value={assignSection} onChange={e => invalidate(() => setAssignSection(e.target.value))}><option value="">Leave unchanged</option>{project.sections.map(s => <option key={s.name}>{s.name}</option>)}</select></label>
        <label><input type="checkbox" checked={assignSupports} onChange={e => invalidate(() => setAssignSupports(e.target.checked))}/>Replace restraint flags on selected nodes</label>
        {assignSupports && <><div className="bulk-dofs">{dofLabels(project.dimensionality).map((d, i) => <label key={d}><input type="checkbox" checked={dofs[i]} onChange={e => invalidate(() => setDofs(dofs.map((v,j) => i===j ? e.target.checked : v)))}/>{d}</label>)}</div><p>Unchecked means free. All unchecked removes the previous restraint entry.</p></>}
        <label>Nodal load pattern<select aria-label="Nodal load pattern" value={loadPattern} onChange={e => invalidate(() => setLoadPattern(e.target.value))}>
          <option value="">Leave unchanged</option>{(project.load_patterns ?? []).map(p => <option key={p.name}>{p.name}</option>)}
        </select></label>
        {loadPattern && <>
          <label>Load assignment mode<select aria-label="Load assignment mode" value={loadMode} onChange={e => invalidate(() => setLoadMode(e.target.value as "add"|"replace"))}>
            <option value="add">Add to existing records</option><option value="replace">Replace all selected-node records in this pattern</option>
          </select></label>
          <p>Signed global vector per selected node in consistent model units ({project.units}). No case factor is applied here.</p>
          <div className="bulk-dofs">{loadLabels(project.dimensionality).map((label,i) => <label key={label}>{label}<input aria-label={`Nodal ${label}`} type="number" step="any" value={loadVector[i]} onChange={e => invalidate(() => setLoadVector(loadVector.map((v,j) => i===j ? e.target.value : v)))}/></label>)}</div>
        </>}
      </> : <>
        <p>Translations use the declared model length units ({project.units}). Selected-member endpoints are included once per copy. Names get suffix .R1, .R2, etc. Existing exact coincident coordinates or names are rejected; the tool does not join or weld nodes.</p>
        <div className="bulk-dofs">{axes(project.dimensionality).map((axis, i) => <label key={axis}>Offset {axis}<input aria-label={`Offset ${axis}`} type="number" step="any" value={offset[i]} onChange={e => invalidate(() => setOffset(offset.map((v,j) => i===j ? e.target.value : v)))}/></label>)}</div>
        <label>Number of copies<input aria-label="Number of copies" type="number" min="1" max="50" value={count} onChange={e => invalidate(() => setCount(e.target.value))}/></label>
        <label><input type="checkbox" checked={copySupports} onChange={e => invalidate(() => setCopySupports(e.target.checked))}/>Copy explicit supports</label>
        <label><input type="checkbox" checked={copyLoads} onChange={e => invalidate(() => setCopyLoads(e.target.checked))}/>Copy existing pattern and inline case loads on copied objects</label>
        <label><input type="checkbox" checked={copyMasses} onChange={e => invalidate(() => setCopyMasses(e.target.checked))}/>Copy explicit nodal masses</label>
        <p>Sections, transformations and member orientation are retained. No implicit loads or self-weight. Copies are independent of the original structure unless you explicitly connect them later.</p>
      </>}
      {preview && <div role="status" className="bulk-preview">Validated candidate: {preview.model.nodes.length} nodes, {preview.model.beams.length} members{hasNativeElements(preview.model) ? `, ${preview.model.shells?.length ?? 0} shells, ${preview.model.bricks?.length ?? 0} bricks` : ""}. {preview.selected_nodes.length} nodes and {preview.selected_members.length} members selected/created. Apply to make one undoable model edit. No analysis or revision is stored.</div>}
    </div>
  </DesktopDialog>;
}
