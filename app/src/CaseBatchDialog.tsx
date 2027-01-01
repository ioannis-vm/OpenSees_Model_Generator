import { useState } from "react";
import { DesktopDialog } from "./StudioDialogs";
import { type BatchOptions, type CaseBatchResponse } from "./batchResults";
import type { Project } from "./model";

export function CaseBatchDialog({
  project,
  currentCase,
  initialSteps,
  onRun,
  onCancel,
}: {
  project: Project;
  currentCase: string;
  initialSteps: number;
  onRun: (options: BatchOptions) => void;
  onCancel: () => void;
}) {
  const initial = project.cases.some((c) => c.name === currentCase)
    ? [currentCase]
    : [];
  const [selected, setSelected] = useState(initial);
  const [steps, setSteps] = useState(String(initialSteps));
  const [jobs, setJobs] = useState<1 | 2>(1);
  const [error, setError] = useState("");
  function run() {
    if (!selected.length) {
      setError("Select at least one named static case.");
      return;
    }
    const count = Number(steps);
    if (!steps.trim() || !Number.isInteger(count) || count < 1 || count > 100) {
      setError("Enter an integer from 1 to 100 static load steps.");
      return;
    }
    // Model order is displayed and request order is explicit.
    onRun({
      caseNames: project.cases
        .filter((c) => selected.includes(c.name))
        .map((c) => c.name),
      steps: count,
      jobs,
    });
  }
  return (
    <DesktopDialog
      title="Set Load Cases to Run"
      error={error}
      onSubmit={run}
      onCancel={onCancel}
      submitLabel="Run selected cases"
    >
      <fieldset className="studio-dialog-group">
        <legend>Independent static cases</legend>
        <p className="studio-dialog-note">
          The current case is selected initially; choose any additional cases
          explicitly. Modal/spectrum definitions are not included in this
          browser batch.
        </p>
        <div className="case-batch-tools">
          <button
            type="button"
            onClick={() => setSelected(project.cases.map((c) => c.name))}
          >
            Select all
          </button>
          <button type="button" onClick={() => setSelected([])}>
            Clear
          </button>
          <span>{selected.length} selected</span>
        </div>
        <div className="case-checklist">
          {project.cases.map((c) => (
            <label key={c.name}>
              <input
                aria-label={"Run case " + c.name}
                type="checkbox"
                checked={selected.includes(c.name)}
                onChange={(e) =>
                  setSelected((old) =>
                    e.target.checked
                      ? [...old, c.name]
                      : old.filter((n) => n !== c.name),
                  )
                }
              />
              <strong>{c.name}</strong>
              <small>
                Static ·{" "}
                {Object.keys(c.pattern_factors ?? {}).length
                  ? "pattern factors"
                  : "inline"}
              </small>
            </label>
          ))}
        </div>
        {!project.cases.length && (
          <p className="studio-dialog-note">Define a static case first.</p>
        )}
      </fieldset>
      <fieldset className="studio-dialog-group">
        <legend>Execution settings</legend>
        <div className="studio-dialog-field">
          <label>Load steps</label>
          <input
            aria-label="Batch load steps"
            type="number"
            min="1"
            max="100"
            step="1"
            value={steps}
            onChange={(e) => setSteps(e.target.value)}
          />
        </div>
        <div className="studio-dialog-field">
          <label>Parallel workers</label>
          <select
            aria-label="Batch parallel workers"
            value={jobs}
            onChange={(e) => setJobs(Number(e.target.value) as 1 | 2)}
          >
            <option value="1">1 · sequential</option>
            <option value="2">2 · parallel</option>
          </select>
        </div>
        <p className="studio-dialog-note">
          Each case solves independently. Only converged results can be
          inspected. No results or execution selections become model revisions.
        </p>
      </fieldset>
    </DesktopDialog>
  );
}
export function BatchResults({
  batch,
  selected,
  onSelect,
}: {
  batch: CaseBatchResponse;
  selected: string;
  onSelect: (name: string) => void;
}) {
  return (
    <section className="batch-results" aria-label="Case batch results">
      <div className="batch-results-head">
        <strong>Case batch · {batch.status}</strong>
        <span>
          {batch.succeeded_count} succeeded · {batch.failed_count} failed ·{" "}
          {batch.requested.steps} steps · {batch.requested.jobs} workers
        </span>
        <code title={batch.model_sha256}>
          Model {batch.model_sha256.slice(0, 12)}
        </code>
      </div>
      <div className="batch-case-list">
        {batch.cases.map((entry) => (
          <button
            key={entry.case_name}
            aria-label={"Batch case " + entry.case_name + " " + entry.status}
            aria-pressed={entry.case_name === selected}
            onClick={() => onSelect(entry.case_name)}
          >
            <span
              className={
                entry.status === "succeeded"
                  ? "status-dot ok"
                  : "status-dot bad"
              }
            />
            <strong>{entry.case_name}</strong>
            <span>{entry.status}</span>
            {entry.status === "failed" && (
              <small title={entry.error.message}>
                {entry.error.kind}: {entry.error.message}
              </small>
            )}
          </button>
        ))}
      </div>
      <p>
        Current-session results only. Select a case to inspect its native values
        without re-solving; a failed case has no result. Model edits clear this
        batch.
      </p>
    </section>
  );
}
