/** Ordered retained-state loading definitions and explicitly separate run settings. */
import { useEffect, useRef, useState } from "react";
import { DesktopDialog } from "./StudioDialogs";
import {
  allAnalysisCaseNames, deleteSequenceCase, dofLabels, loadLabels, nextName,
  replaceSequenceCase, type Project, type SequenceCase,
} from "./model";
import { forceComponents } from "./resultExport";
import { validateSequenceResponse, validateSequenceSteps, type SequenceResult } from "./sequenceResults";
import "./sequence.css";

const fmt = (x: number | undefined) => x === undefined ? "—" : String(Number(x.toPrecision(7)));

function DefinitionDialog({ project, original, onSave, onCancel }: {
  project: Project; original?: SequenceCase;
  onSave: (next: Project, name: string) => void; onCancel: () => void;
}) {
  const [name, setName] = useState(original?.name ?? nextName("SEQ", allAnalysisCaseNames(project)));
  const [rows, setRows] = useState(
    (original?.stages ?? project.cases.slice(0, 1).map((c) => ({case_name: c.name, load_scale: 1})))
      .map((s) => ({ case_name: s.case_name, scale: String(s.load_scale ?? 1) })),
  );
  const [error, setError] = useState("");
  const unused = project.cases.filter((c) => !rows.some((r) => r.case_name === c.name));
  function move(index: number, offset: number) {
    const next = [...rows], target = index + offset;
    if (target < 0 || target >= next.length) return;
    [next[index], next[target]] = [next[target], next[index]];
    setRows(next);
  }
  function patch(index: number, update: Partial<(typeof rows)[number]>) {
    setRows(rows.map((r, j) => index === j ? { ...r, ...update } : r));
  }
  function save() {
    try {
      if (rows.some((r) => !r.scale.trim())) throw Error("Enter a nonzero signed scale for every stage.");
      const sequence = { name: name.trim(), stages: rows.map((r) => ({case_name: r.case_name, load_scale: Number(r.scale)})) };
      onSave(replaceSequenceCase(project, original?.name, sequence), sequence.name);
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
  }
  return (
    <DesktopDialog title={original ? "Edit retained-state sequence" : "Define retained-state sequence"}
      onCancel={onCancel} onSubmit={save} error={error}>
      <label className="sequence-field">Sequence name
        <input aria-label="Sequence name" value={name} onChange={(e) => setName(e.target.value)} />
      </label>
      <p className="sequence-note">Each stage adds its signed static load case to the previously committed native state. Earlier loads remain active. Static cases must be distinct; no implicit gravity or unloading.</p>
      <table className="edit-table">
        <thead><tr><th>Order</th><th>Static case</th><th>Load scale</th><th>Reorder</th><th>Remove</th></tr></thead>
        <tbody>{rows.map((row, i) => <tr key={i}>
          <td>{i + 1}</td>
          <td><select aria-label={`Stage ${i + 1} static case`} value={row.case_name}
            onChange={(e) => patch(i, {case_name: e.target.value})}>
            {project.cases.filter((c) => c.name === row.case_name || unused.includes(c)).map((c) => <option key={c.name}>{c.name}</option>)}
          </select></td>
          <td><input type="number" step="any" value={row.scale} aria-label={`Stage ${i + 1} load scale`}
            onChange={(e) => patch(i, {scale: e.target.value})} /></td>
          <td><div className="sequence-buttons">
            <button type="button" aria-label={`Move stage ${i + 1} up`} disabled={i === 0} onClick={() => move(i, -1)}>↑</button>
            <button type="button" aria-label={`Move stage ${i + 1} down`} disabled={i === rows.length - 1} onClick={() => move(i, 1)}>↓</button>
          </div></td>
          <td><button type="button" aria-label={`Remove stage ${i + 1}`} onClick={() => setRows(rows.filter((_, j) => j !== i))}>×</button></td>
        </tr>)}</tbody>
      </table>
      <button type="button" disabled={!unused.length || rows.length >= 50}
        onClick={() => setRows([...rows, {case_name: unused[0].name, scale: "1"}])}>+ Add stage</button>
    </DesktopDialog>
  );
}

export function SequenceResults({ result, project }: { result: SequenceResult; project: Project }) {
  const [stageIndex, setStageIndex] = useState(Math.max(0, result.stages.filter((s) => s.status !== "not_run").length - 1));
  const stage = result.stages[stageIndex];
  const [sampleIndex, setSampleIndex] = useState(Math.max(0, stage.samples.length - 1));
  const [kind, setKind] = useState<"displacements" | "reactions" | "member_end_actions">("displacements");
  const sample = stage.samples[sampleIndex];
  const select = (i: number) => {
    setStageIndex(i); setSampleIndex(Math.max(0, result.stages[i].samples.length - 1));
  };
  return <section aria-label="Sequence results">
    <h3 className="sequence-title">{result.case_name} · {result.status === "succeeded" ? "Sequence complete" : "Sequence failed — partial results only"}</h3>
    <div className="sequence-note">
      Native total response, not incremental demand or linear combination. Units: {result.unit_system}.
      {result.status === "failed" && " No completed sequence response is available."}
    </div>
    <div className="table-scroll"><table className="edit-table" aria-label="Sequence stage status">
      <thead><tr><th>Stage</th><th>Status</th><th>Completed steps</th><th>Inspect</th></tr></thead>
      <tbody>{result.stages.map((s, i) => <tr className={i === stageIndex ? "selected" : ""} key={s.case_name}>
        <td>{i + 1} · {s.case_name} × {fmt(s.load_scale)}</td>
        <td>{s.status === "not_run" ? "Not run" : s.status === "failed" ? "Failed" : "Succeeded"}</td>
        <td>{s.completed_steps} / {s.requested_steps}</td>
        <td><button onClick={() => select(i)} aria-label={`Inspect stage ${i + 1}`}>Inspect</button></td>
      </tr>)}</tbody>
    </table></div>
    <p className="sequence-note">{stage.status === "not_run"
      ? "This stage was not run; no response is available."
      : "Earlier held cases: " + (stage.held_cases.join(", ") || "none") + "."}</p>
    {stage.error && <p className="sequence-error" role="alert">{stage.error}</p>}
    {!sample ? <div className="empty">No complete converged sample for this stage.</div> : <>
      <div className="case-tabs">
        <label>Recorded sample <select aria-label="Sequence recorded sample" value={sampleIndex}
          onChange={(e) => setSampleIndex(Number(e.target.value))}>
          {stage.samples.map((s, i) => <option key={i} value={i}>Step {i + 1} · stage load factor {fmt(s.load_factor)}</option>)}
        </select></label>
        <span>{stage.status === "failed" ? "Partial converged sample" : "Converged sample"}</span>
      </div>
      <div className="result-tabs">
        {([
          ["displacements", "Nodal displacements"],
          ["reactions", "Nodal reactions"],
          ["member_end_actions", "Member end actions"],
        ] as const).map(([key, title]) => <button key={key} className={kind === key ? "active" : ""}
          onClick={() => setKind(key)}>{title}</button>)}
      </div>
      <p className="sequence-note">{kind === "displacements"
        ? "Total global nodal translations and rotations, unscaled."
        : kind === "reactions"
          ? "Total global nodal reactions, native resisting sign."
          : "Total native local nodal-end resisting actions at i/j, not section-cut sign convention."}</p>
      <div className="table-scroll"><table className="edit-table" aria-label="Sequence native total response">
        {kind === "member_end_actions" ? <>
          <thead><tr><th>Member</th><th>End</th>{forceComponents(project.dimensionality).map((c) => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>{project.beams.flatMap((beam) => (["i", "j"] as const).map((end) => <tr key={beam.name + end}>
            <td>{beam.name}</td><td>{end}</td>{forceComponents(project.dimensionality).map((c) =>
              <td className="result-number" key={c}>{fmt(sample.member_end_actions[beam.name][end][c])}</td>)}
          </tr>))}</tbody>
        </> : <>
          <thead><tr><th>Node</th>{(kind === "displacements" ? dofLabels(project.dimensionality) : loadLabels(project.dimensionality)).map((c) => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>{project.nodes.map((node) => <tr key={node.name}><td>{node.name}</td>
            {sample[kind][node.name].map((n, i) => <td className="result-number" key={i}>{fmt(n)}</td>)}
          </tr>)}</tbody>
        </>}
      </table></div>
    </>}
    <details className="sequence-note"><summary>Run provenance</summary>
      <dl><dt>Run ID</dt><dd>{result.run_id}</dd><dt>Solver</dt><dd>{result.solver_version}</dd>
        <dt>Started</dt><dd>{result.started_utc}</dd><dt>Finished</dt><dd>{result.finished_utc}</dd>
        <dt>Model SHA-256</dt><dd>{result.model_sha256}</dd><dt>Input SHA-256</dt><dd>{result.input_sha256}</dd></dl>
    </details>
  </section>;
}

export default function SequenceEditor({ project, onEdit, onError }: {
  project: Project; onEdit: (p: Project) => void; onError: (e: unknown) => void;
}) {
  const sequences = project.sequence_cases ?? [];
  const [name, setName] = useState("");
  const active = sequences.find((s) => s.name === name) ?? sequences[0];
  const [dialog, setDialog] = useState<"new" | "edit" | null>(null);
  const [counts, setCounts] = useState<Record<string, string>>({});
  const [run, setRun] = useState<{ project: Project; result: SequenceResult } | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  const controller = useRef<AbortController | null>(null);

  // Page unmount, project replacement, undo/redo or any physical edit
  // invalidates pending requests and retained response samples.
  useEffect(() => {
    setRun(null); setError(""); setRunning(false);
    return () => { controller.current?.abort(); controller.current = null; };
  }, [project, active?.name]);

  async function execute() {
    if (!active || running) return;
    const steps = active.stages.map((s) => Number(counts[s.case_name] ?? "4"));
    const abort = new AbortController();
    try {
      validateSequenceSteps(project, active, steps);
      controller.current = abort; setRunning(true); setRun(null); setError("");
      const response = await fetch("/api/sequence-run", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({model: project, case_name: active.name, steps}),
        signal: abort.signal,
      });
      const data = await response.json();
      if (!response.ok) throw Error(
        typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail ?? data),
      );
      const result = validateSequenceResponse(project, active, steps, data);
      if (!abort.signal.aborted) setRun({ project, result });
    } catch (e) {
      if (!abort.signal.aborted) setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (!abort.signal.aborted) setRunning(false);
      if (controller.current === abort) controller.current = null;
    }
  }
  const result = run?.project === project && run.result.case_name === active?.name
    ? run.result : null;
  return <div className="sequence-editor">
    <div className="case-tabs">
      {sequences.map((s) => <button key={s.name} className={active?.name === s.name ? "active" : ""}
        disabled={running} onClick={() => { setName(s.name); setCounts({}); setRun(null); }}>{s.name}</button>)}
      <button className="add" disabled={!project.cases.length || running || sequences.length >= 50} onClick={() => setDialog("new")}>+ New sequence</button>
    </div>
    {!active ? <div className="empty"><strong>No retained-state sequences</strong><p>Define distinct static cases first, then create an ordered loading history.</p></div> : <>
      <div className="case-name">
        <strong>{active.name}</strong>
        <button disabled={running} onClick={() => setDialog("edit")}>Edit sequence…</button>
        <button className="danger" disabled={running} onClick={() => {
          try { onEdit(deleteSequenceCase(project, active.name)); setCounts({}); } catch (e) { onError(e); }
        }}>Delete sequence</button>
      </div>
      <p className="sequence-note">Ordered static load additions. Previously committed loads and native state are retained between stages. This is not a combination of independent results.</p>
      <div className="table-scroll"><table className="edit-table" aria-label="Sequence run settings">
        <thead><tr><th>Stage</th><th>Static case</th><th>Signed scale</th><th>Load steps (run only)</th></tr></thead>
        <tbody>{active.stages.map((s, i) => <tr key={s.case_name}>
          <td>{i + 1}</td><td>{s.case_name}</td><td>{fmt(s.load_scale ?? 1)}</td><td>
            <input type="number" min="1" max="100" step="1" aria-label={`Stage ${i + 1} steps`}
              disabled={running} value={counts[s.case_name] ?? "4"} onChange={(e) => {
                setCounts({...counts, [s.case_name]: e.target.value}); setRun(null); setError("");
              }} />
          </td>
        </tr>)}</tbody>
      </table></div>
      <div className="sequence-actions">
        <button className="primary small" disabled={running} onClick={() => void execute()}>{running ? "Running sequence…" : "Run sequence"}</button>
        <span className="sequence-note">Steps and results are session-only.</span>
      </div>
      {error && <p className="sequence-error" role="alert">{error}</p>}
      {result && <SequenceResults key={result.run_id} result={result} project={project} />}
    </>}
    {dialog && <DefinitionDialog project={project} original={dialog === "edit" ? active : undefined}
      onCancel={() => setDialog(null)} onSave={(next, selected) => {
        onEdit(next); setName(selected); setCounts({}); setDialog(null); setRun(null);
      }} />}
  </div>;
}
