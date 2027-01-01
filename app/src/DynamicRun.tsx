import { useEffect, useRef, useState } from "react";
import { axes, dofLabels, validateProject, type Project } from "./model";
import {
  validateDynamicResult, type DynamicKind, type RelativeRequest,
  type DynamicRequest, type DynamicResult,
} from "./dynamicResults";
import "./DynamicRun.css";
import { ModeShapeDiagram } from "./ModeShapeDiagram";

const number = (x: number) => String(Number(x.toPrecision(6)));
const pct = (x: number | null) => x === null ? "—" : number(x * 100) + "%";
export default function DynamicRun({project, kind, disabled}: {
  project: Project; kind: DynamicKind; disabled?: boolean;
}) {
  const cases = kind === "modal" ? project.modal_cases ?? [] : project.response_spectrum_cases ?? [];
  const [name,setName] = useState(cases[0]?.name ?? "");
  const [relative,setRelative] = useState<RelativeRequest[]>([]);
  const [result,setResult] = useState<DynamicResult | null>(null);
  const [mode,setMode] = useState(1);
  const [error,setError] = useState("");
  const [busy,setBusy] = useState(false);
  const active = useRef<AbortController | null>(null);
  const labels = dofLabels(project.dimensionality), directions = axes(project.dimensionality);
  useEffect(() => () => { active.current?.abort(); active.current = null; }, []);
  if (!cases.length) return null;
  function invalidate() { setResult(null); setError(""); }
  function changeRelative(index: number, next: RelativeRequest) {
    setRelative(old => old.map((v,i) => i === index ? next : v));
    invalidate();
  }
  async function run() {
    if (active.current) return;
    invalidate();
    setBusy(true);
    const controller = new AbortController();
    active.current = controller;
    try {
      validateProject(project);
      if (relative.some(p => p.node_i === p.node_j)) throw Error("Choose two different nodes for each relative response.");
      const request: DynamicRequest = { model: project, kind, case_name: name, relative: kind === "spectrum" ? relative : [] };
      const response = await fetch("/api/modal-run", {
        method: "POST", headers: {"Content-Type":"application/json"},
        body: JSON.stringify(request), signal: controller.signal,
      });
      let data;
      try { data = await response.json(); } catch { throw Error("Invalid response from the local native analysis service."); }
      if (!response.ok) {
        const detail = data.error ?? data.detail ?? data.message ?? "Native analysis failed.";
        throw Error(Array.isArray(detail) ? detail.map(d => d?.msg ?? String(d)).join(" · ") : String(detail));
      }
      const verified = validateDynamicResult(request, data);
      if (active.current === controller && !controller.signal.aborted) {
        setMode(1); setResult(verified);
      }
    } catch (e) {
      if (!controller.signal.aborted) setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (active.current === controller) { active.current = null; setBusy(false); }
    }
  }
  return <section className="dynamic-run" aria-label={kind === "modal" ? "Modal analysis" : "Response spectrum analysis"}>
    <h3>{kind === "modal" ? "Run Modal Analysis" : "Run Response Spectrum Analysis"}</h3>
    <div className="dynamic-run-controls">
      <label>Analysis case <select aria-label="Dynamic run case" value={name} disabled={busy || disabled}
        onChange={e => { setName(e.target.value); invalidate(); }}>
        {cases.map(c => <option key={c.name}>{c.name}</option>)}
      </select></label>
      <button className="add" disabled={busy || disabled || !name} onClick={run}
        >{busy ? "Running native analysis…" : kind === "modal" ? "Run modal case" : "Run spectrum case"}</button>
    </div>
    {kind === "spectrum" && <div className="dynamic-relative">
      <p className="table-note">Optional relative displacement requests: the solver differences node responses within each mode before SRSS, not differences of nodal peaks. These are lengths or rotations, not drift ratios.</p>
      <button disabled={busy || disabled || project.nodes.length < 2 || relative.length >= 100} onClick={() => {
        setRelative(old => [...old,{node_i:project.nodes[0].name,node_j:project.nodes[1].name,dof:1}]); invalidate();
      }}>+ Relative displacement</button>
      {relative.map((p,i)=><div className="dynamic-run-controls" key={i}>
        {(["node_i","node_j"] as const).map((field,j)=><label key={field}>Node {j===0?"i":"j"} <select aria-label={`Relative ${i+1} node ${j===0?"i":"j"}`} value={p[field]} disabled={busy || disabled}
          onChange={e => changeRelative(i,{...p,[field]:e.target.value})}>{project.nodes.map(n=><option key={n.name}>{n.name}</option>)}</select></label>)}
        <label>DOF <select aria-label={`Relative ${i+1} DOF`} value={p.dof} disabled={busy || disabled}
          onChange={e => changeRelative(i,{...p,dof:Number(e.target.value)})}>{labels.map((d,j)=><option key={d} value={j+1}>{d}</option>)}</select></label>
        <button disabled={busy || disabled} aria-label={`Remove relative request ${i+1}`} onClick={() => {setRelative(old=>old.filter((_,j)=>j!==i));invalidate();}}>×</button>
      </div>)}
    </div>}
    {error && <p role="alert">{error}</p>}
    {busy && <p role="status">Solving current model in native OpenSees.</p>}
    {result && <div className="dynamic-results">
      <h3 role="status">Native {kind === "modal" ? "modal" : "spectrum"} analysis completed · {result.case_name}</h3>
      <p className="table-note">{result.assumptions} Model units: {result.unit_system}. Periods in seconds. Participating mass fractions are relative to the total explicitly assigned directional mass, not a code adequacy check.</p>
      <h4>Modal periods and participating mass</h4>
      <div className="table-scroll"><table className="edit-table" aria-label="Modal periods and participating mass">
        <thead><tr><th>Mode</th><th>Period (s)</th>{directions.flatMap(d=>[<th key={d+"p"}>{d} participation factor</th>,<th key={d+"m"}>{d} effective mass fraction</th>])}</tr></thead>
        <tbody>{result.modes.map(m=><tr key={m.mode}><th>{m.mode}</th><td>{number(m.period)}</td>{directions.flatMap((d,i)=>[<td key={d+"p"}>{number(m.directions[String(i+1)].participation_factor)}</td>,<td key={d+"m"}>{pct(m.directions[String(i+1)].effective_mass_fraction)}</td>])}</tr>)}
        <tr><th colSpan={2}>Included total</th>{directions.flatMap((d,i)=>[<td key={d+"p"}>—</td>,<td key={d+"m"}>{pct(result.modes[0].directions[String(i+1)].effective_mass_fraction === null ? null : result.modes.reduce((sum,m)=>sum+(m.directions[String(i+1)].effective_mass_fraction??0),0))}</td>])}</tr></tbody>
      </table></div>
      <h4>Native mode shape vector</h4>
      <label>Mode <select aria-label="Displayed eigenmode" value={mode} onChange={e=>setMode(Number(e.target.value))}>{result.modes.map(m=><option key={m.mode}>{m.mode}</option>)}</select></label>
      <p className="table-note">Raw eigenvector components; arbitrary native normalization and sign. Not physical displacements or rotations.</p>
      <ModeShapeDiagram project={project} vectors={result.modes[mode-1].eigenvector} />
      <VectorTable vectors={result.modes[mode-1].eigenvector} labels={labels} project={project} title="Native eigenvector" />
      {result.spectrum && <>
        <h4>Response spectrum · SRSS</h4>
        <p className="table-note">{result.spectrum.limitations} Excitation along global {directions[result.spectrum.excitation_dof-1]}. Values are in consistent model units; rotations in radians.</p>
        <div className="table-scroll"><table className="edit-table" aria-label="Modal spectral demand"><thead><tr><th>Mode</th><th>Period (s)</th><th>Sa (length/s²)</th><th>Base shear magnitude (force)</th></tr></thead>
          <tbody>{result.spectrum.modal_properties.map(p=><tr key={p.mode}><td>{p.mode}</td><td>{number(p.period)}</td><td>{number(p.spectral_acceleration)}</td><td>{number(p.base_shear_magnitude)}</td></tr>)}</tbody></table></div>
        <h4>Unsigned SRSS nodal peaks</h4>
        <VectorTable vectors={result.spectrum.srss_displacements} labels={labels.map((l,i)=>l+(i<directions.length?" (length)":" (rad)"))} project={project} title="Unsigned SRSS nodal peaks" />
        {result.spectrum.srss_relative_displacements.length>0 && <div className="table-scroll"><h4>Within-mode relative displacement peaks</h4><table className="edit-table" aria-label="Within-mode relative displacement peaks"><thead><tr><th>Node i</th><th>Node j</th><th>DOF</th><th>Unsigned peak</th></tr></thead>
          <tbody>{result.spectrum.srss_relative_displacements.map((p,i)=><tr key={i}><td>{p.node_i}</td><td>{p.node_j}</td><td>{labels[p.dof-1]} ({p.dof<=directions.length?"length":"rad"})</td><td>{number(p.value)}</td></tr>)}</tbody></table></div>}
      </>}
      <details><summary>Run provenance</summary><dl><dt>Solver</dt><dd>OpenSees {result.solver_version}</dd><dt>Run ID</dt><dd>{result.run_id}</dd><dt>Model SHA-256</dt><dd>{result.model_sha256}</dd><dt>Input SHA-256</dt><dd>{result.input_sha256}</dd><dt>Mass source</dt><dd>{result.mass_source}</dd><dt>Modal case</dt><dd>{result.modal_case}</dd></dl></details>
      <p className="table-note">Session-only results. Model edits, a different case or request, or leaving this panel clear results. Nothing is added to model revisions.</p>
    </div>}
  </section>;
}
function VectorTable({vectors,labels,project,title}:{vectors:Record<string,number[]>;labels:string[];project:Project;title:string}) {
  return <div className="table-scroll"><table className="edit-table" aria-label={title}><thead><tr><th>Node</th>{labels.map(l=><th key={l}>{l}</th>)}</tr></thead><tbody>
    {project.nodes.map(n=><tr key={n.name}><th>{n.name}</th>{vectors[n.name].map((x,i)=><td key={i}>{number(x)}</td>)}</tr>)}
  </tbody></table></div>;
}
