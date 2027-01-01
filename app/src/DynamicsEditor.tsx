/** Dynamic definitions and native modal / response spectrum execution. */
import { useState } from "react";
import DynamicRun from "./DynamicRun";
import { dynamicSessionKey } from "./dynamicResults";
import { DesktopDialog } from "./StudioDialogs";
import {
  type Project,
  type MassSource,
  type ModalCase,
  type ResponseSpectrumCase,
  axes,
  dofLabels,
  nextName,
  renameMassSource,
  deleteMassSource,
  replaceModalCase,
  deleteModalCase,
  replaceSpectrumCase,
  allAnalysisCaseNames,
  validateProject,
} from "./model";

export type DynamicsTab = "mass" | "modal" | "spectrum";
type Props = {
  project: Project;
  tab: DynamicsTab;
  onTab: (tab: DynamicsTab) => void;
  onEdit: (project: Project) => void;
  onError: (message: string) => void;
  disabled?: boolean;
};
const nonnegative = (x: number) => Number.isFinite(x) && x >= 0;
const fmt = (x: number) => String(Number(x.toPrecision(7)));

function MassValue({
  value,
  label,
  change,
  error,
}: {
  value: number;
  label: string;
  change: (value: number) => void;
  error: (message: string) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const text = draft ?? String(value),
    valid = text.trim() !== "" && nonnegative(Number(text));
  return (
    <input
      aria-label={label}
      type="number"
      step="any"
      min="0"
      value={text}
      aria-invalid={!valid}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => {
        if (draft !== null) {
          if (valid) change(Number(draft));
          else
            error(
              label +
                ": enter a finite nonnegative value. Previous value retained.",
            );
        }
        setDraft(null);
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter") e.currentTarget.blur();
      }}
    />
  );
}
type DialogState = { kind: DynamicsTab; name?: string };

export default function DynamicsEditor({
  project,
  tab,
  onTab,
  onEdit,
  onError,
  disabled,
}: Props) {
  const masses = project.mass_sources ?? [],
    modal = project.modal_cases ?? [],
    spectra = project.response_spectrum_cases ?? [];
  const [sourceName, setSourceName] = useState("");
  const [dialog, setDialog] = useState<DialogState | null>(null);
  const source = masses.find((m) => m.name === sourceName) ?? masses[0];
  const labels =
    project.dimensionality === "2D Frame"
      ? ["mX", "mZ", "J2D"]
      : ["mX", "mY", "mZ", "JX", "JY", "JZ"];
  function act(fn: () => Project) {
    try {
      onEdit(fn());
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  }
  function updateMass(next: MassSource) {
    onEdit({
      ...project,
      mass_sources: masses.map((s) => (s.name === next.name ? next : s)),
    });
  }
  function addMass() {
    if (!source) return;
    const node = project.nodes.find(
      (n) => !source.masses.some((m) => m.node === n.name),
    );
    if (!node) {
      onError("Create another node, or edit an existing mass assignment.");
      return;
    }
    updateMass({
      ...source,
      masses: [
        ...source.masses,
        {
          node: node.name,
          values: Array(dofLabels(project.dimensionality).length).fill(0),
        },
      ],
    });
  }
  return (
    <div className="dynamics-editor">
      <div className="case-tabs">
        {(
          [
            ["mass", "Mass sources"],
            ["modal", "Modal cases"],
            ["spectrum", "Response spectra"],
          ] as const
        ).map(([key, name]) => (
          <button
            key={key}
            className={tab === key ? "active" : ""}
            onClick={() => onTab(key)}
          >
            {name}
          </button>
        ))}
        <button
          className="add"
          disabled={disabled}
          onClick={() => setDialog({ kind: tab })}
        >
          +{" "}
          {tab === "mass"
            ? "Mass source"
            : tab === "modal"
              ? "Modal case"
              : "Spectrum case"}
        </button>
      </div>
      <p className="table-note">
        Native modal and response spectrum execution uses these model definitions.
        No automatic mass conversion or generated code spectrum.
      </p>
      {tab === "mass" && (
        <>
          <div className="case-tabs">
            {masses.map((s) => (
              <button
                key={s.name}
                className={source?.name === s.name ? "active" : ""}
                onClick={() => setSourceName(s.name)}
              >
                {s.name}
              </button>
            ))}
          </div>
          {source ? (
            <>
              <div className="member-load-heading">
                <strong>{source.name}</strong>
                <div className="combo-actions">
                  <button
                    onClick={() =>
                      setDialog({ kind: "mass", name: source.name })
                    }
                  >
                    Rename source
                  </button>
                  <button
                    className="danger"
                    onClick={() =>
                      act(() => deleteMassSource(project, source.name))
                    }
                  >
                    Delete source
                  </button>
                  <button className="add" onClick={addMass}>
                    + Node mass
                  </button>
                </div>
              </div>
              <p className="table-note">
                Explicit diagonal translational masses and rotary inertias in
                consistent units. Fixed DOF masses and absent active mass block
                native modal execution.
              </p>
              <div className="table-scroll">
                <table className="edit-table">
                  <thead>
                    <tr>
                      <th>Node</th>
                      {labels.map((l) => (
                        <th key={l}>{l}</th>
                      ))}
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {source.masses.map((m, i) => (
                      <tr key={i}>
                        <td>
                          <select
                            aria-label={"Mass assignment " + (i + 1) + " node"}
                            value={m.node}
                            onChange={(e) =>
                              updateMass({
                                ...source,
                                masses: source.masses.map((v, j) =>
                                  j === i ? { ...v, node: e.target.value } : v,
                                ),
                              })
                            }
                          >
                            {project.nodes
                              .filter(
                                (n) =>
                                  n.name === m.node ||
                                  !source.masses.some((s) => s.node === n.name),
                              )
                              .map((n) => (
                                <option key={n.name}>{n.name}</option>
                              ))}
                          </select>
                        </td>
                        {m.values.map((value, j) => (
                          <td key={j}>
                            <MassValue
                              label={m.node + " " + labels[j]}
                              value={value}
                              error={onError}
                              change={(x) =>
                                updateMass({
                                  ...source,
                                  masses: source.masses.map((v, k) =>
                                    k === i
                                      ? {
                                          ...v,
                                          values: v.values.map((old, l) =>
                                            j === l ? x : old,
                                          ),
                                        }
                                      : v,
                                  ),
                                })
                              }
                            />
                          </td>
                        ))}
                        <td>
                          <button
                            className="icon danger"
                            aria-label={"Delete mass " + m.node}
                            onClick={() =>
                              updateMass({
                                ...source,
                                masses: source.masses.filter((_, j) => j !== i),
                              })
                            }
                          >
                            ×
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {!source.masses.length && (
                <div className="empty">No nodal mass assignments yet.</div>
              )}
            </>
          ) : (
            <div className="empty">No explicit mass sources.</div>
          )}
        </>
      )}
      {tab === "modal" && (
        <>
          <div className="table-scroll">
            <table className="edit-table">
              <thead>
                <tr>
                  <th>Modal case</th>
                  <th>Mass source</th>
                  <th>Requested modes</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {modal.map((c) => (
                  <tr key={c.name}>
                    <td>{c.name}</td>
                    <td>{c.mass_source}</td>
                    <td>{c.num_modes}</td>
                    <td>
                      <div className="combo-actions">
                        <button
                          aria-label={"Edit modal case " + c.name}
                          onClick={() =>
                            setDialog({ kind: "modal", name: c.name })
                          }
                        >
                          Edit
                        </button>
                        <button
                          className="icon danger"
                          aria-label={"Delete modal case " + c.name}
                          onClick={() =>
                            act(() => deleteModalCase(project, c.name))
                          }
                        >
                          ×
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {!modal.length && (
            <div className="empty">
              No modal cases defined. Define an explicit mass source before
              adding a modal case.
            </div>
          )}
        </>
      )}
      {tab === "spectrum" && (
        <>
          <div className="table-scroll">
            <table className="edit-table">
              <thead>
                <tr>
                  <th>Spectrum case</th>
                  <th>Modal case</th>
                  <th>Global excitation</th>
                  <th>Ordinates</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {spectra.map((c) => (
                  <tr key={c.name}>
                    <td>{c.name}</td>
                    <td>{c.modal_case}</td>
                    <td>
                      {axes(project.dimensionality)[c.excitation_dof - 1]}
                    </td>
                    <td>{c.periods.length}</td>
                    <td>
                      <div className="combo-actions">
                        <button
                          aria-label={"Edit spectrum case " + c.name}
                          onClick={() =>
                            setDialog({ kind: "spectrum", name: c.name })
                          }
                        >
                          Edit
                        </button>
                        <button
                          className="icon danger"
                          aria-label={"Delete spectrum case " + c.name}
                          onClick={() =>
                            onEdit({
                              ...project,
                              response_spectrum_cases: spectra.filter(
                                (v) => v.name !== c.name,
                              ),
                            })
                          }
                        >
                          ×
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {!spectra.length && (
            <div className="empty">
              No response spectrum definitions. Use project-supplied period and
              acceleration ordinates, not an automatic code spectrum.
            </div>
          )}
        </>
      )}
      {tab !== "mass" && <DynamicRun key={dynamicSessionKey(project, tab)} project={project} kind={tab} disabled={disabled} />}
      {dialog && (
        <DynamicDefinitionDialog
          project={project}
          state={dialog}
          onCancel={() => setDialog(null)}
          onCommit={(next, selectedMass) => {
            onEdit(next);
            if (selectedMass) setSourceName(selectedMass);
            setDialog(null);
          }}
        />
      )}
    </div>
  );
}

function DynamicDefinitionDialog({
  project,
  state,
  onCancel,
  onCommit,
}: {
  project: Project;
  state: DialogState;
  onCancel: () => void;
  onCommit: (project: Project, selectedMass?: string) => void;
}) {
  const sources = project.mass_sources ?? [],
    modal = project.modal_cases ?? [],
    spectra = project.response_spectrum_cases ?? [];
  const oldMass = sources.find((s) => s.name === state.name),
    oldModal = modal.find((s) => s.name === state.name),
    oldSpectrum = spectra.find((s) => s.name === state.name);
  const [name, setName] = useState(
    state.name ??
      nextName(
        state.kind === "mass"
          ? "MASS"
          : state.kind === "modal"
            ? "MODAL"
            : "SPEC",
        state.kind === "mass"
          ? sources.map((s) => s.name)
          : allAnalysisCaseNames(project),
      ),
  );
  const [source, setSource] = useState(oldModal?.mass_source ?? "");
  const [numModes, setNumModes] = useState(
    oldModal ? String(oldModal.num_modes) : "",
  );
  const [modalName, setModalName] = useState(oldSpectrum?.modal_case ?? "");
  const [direction, setDirection] = useState(
    oldSpectrum ? String(oldSpectrum.excitation_dof) : "",
  );
  const [ordinates, setOrdinates] = useState(
    oldSpectrum
      ? oldSpectrum.periods
          .map((x, i) => x + ", " + oldSpectrum.accelerations[i])
          .join("\n")
      : "",
  );
  const [error, setError] = useState("");
  function commit() {
    try {
      const trimmed = name.trim();
      if (!trimmed) throw Error("Enter a nonempty definition name.");
      if (state.kind === "mass") {
        if (sources.some((s) => s.name === trimmed && s.name !== oldMass?.name))
          throw Error("Mass source name must be unique.");
        const next = oldMass
          ? renameMassSource(project, oldMass.name, trimmed)
          : {
              ...project,
              mass_sources: [...sources, { name: trimmed, masses: [] }],
            };
        validateProject(next);
        onCommit(next, trimmed);
        return;
      }
      if (state.kind === "modal") {
        const count = Number(numModes);
        if (
          !numModes.trim() ||
          !Number.isInteger(count) ||
          count < 1 ||
          count > 100
        )
          throw Error("Enter a whole number of modes, 1 through 100.");
        if (!source) throw Error("Choose an explicit mass source.");
        onCommit(
          replaceModalCase(project, oldModal?.name, {
            name: trimmed,
            mass_source: source,
            num_modes: count,
          }),
        );
        return;
      }
      if (!modalName || !direction)
        throw Error(
          "Choose a modal case and translational excitation direction.",
        );
      const rows = ordinates
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter(Boolean);
      if (rows.length < 2 || rows.length > 2000)
        throw Error("Enter 2–2000 period/acceleration pairs.");
      const points = rows.map((row, i) => {
        const fields = row.includes(",")
          ? row.split(",").map((s) => s.trim())
          : row.split(/\s+/);
        if (
          fields.length !== 2 ||
          fields.some((v) => !v.trim() || !nonnegative(Number(v)))
        )
          throw Error(
            "Invalid period/acceleration pair on row " + (i + 1) + ".",
          );
        return fields.map(Number);
      });
      onCommit(
        replaceSpectrumCase(project, oldSpectrum?.name, {
          name: trimmed,
          modal_case: modalName,
          excitation_dof: Number(direction),
          periods: points.map((p) => p[0]),
          accelerations: points.map((p) => p[1]),
        }),
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }
  const title =
    state.kind === "mass"
      ? "Define Mass Source"
      : state.kind === "modal"
        ? "Define Modal Case"
        : "Define Response Spectrum Case";
  return (
    <DesktopDialog
      title={title}
      error={error}
      onSubmit={commit}
      onCancel={onCancel}
    >
      <fieldset className="studio-dialog-group">
        <legend>Named model definition</legend>
        <div className="studio-dialog-field">
          <label>Name</label>
          <input
            aria-label="Dynamic definition name"
            value={name}
            onChange={(e) => setName(e.target.value)}
            autoFocus
          />
        </div>
        {state.kind === "modal" && (
          <>
            <div className="studio-dialog-field">
              <label>Mass source</label>
              <select
                aria-label="Modal mass source"
                value={source}
                onChange={(e) => setSource(e.target.value)}
              >
                <option value="">Select mass source</option>
                {sources.map((s) => (
                  <option key={s.name}>{s.name}</option>
                ))}
              </select>
            </div>
            <div className="studio-dialog-field">
              <label>Number of modes</label>
              <input
                aria-label="Number of modes"
                type="number"
                min="1"
                max="100"
                step="1"
                value={numModes}
                onChange={(e) => setNumModes(e.target.value)}
              />
            </div>
            <p className="studio-dialog-note">
              Unstressed linear eigenvalue case. Specify requested mode count
              explicitly; no default modal target.
            </p>
          </>
        )}
        {state.kind === "spectrum" && (
          <>
            <div className="studio-dialog-field">
              <label>Modal case</label>
              <select
                aria-label="Spectrum modal case"
                value={modalName}
                onChange={(e) => setModalName(e.target.value)}
              >
                <option value="">Select modal case</option>
                {modal.map((c) => (
                  <option key={c.name}>{c.name}</option>
                ))}
              </select>
            </div>
            <div className="studio-dialog-field">
              <label>Excitation</label>
              <select
                aria-label="Spectrum excitation direction"
                value={direction}
                onChange={(e) => setDirection(e.target.value)}
              >
                <option value="">Select global axis</option>
                {axes(project.dimensionality).map((axis, i) => (
                  <option key={axis} value={i + 1}>
                    {axis}
                  </option>
                ))}
              </select>
            </div>
            <label htmlFor="spectrum-data">
              Project-supplied spectrum (period, acceleration)
            </label>
            <textarea
              id="spectrum-data"
              aria-label="Spectrum period and acceleration pairs"
              rows={7}
              value={ordinates}
              onChange={(e) => setOrdinates(e.target.value)}
              placeholder="One pair per line"
            />
            <p className="studio-dialog-note">
              Strictly increasing nonnegative periods and nonnegative
              pseudo-spectral accelerations in model length/time². No code
              spectra are generated.
            </p>
          </>
        )}
        {state.kind === "mass" && (
          <p className="studio-dialog-note">
            Add explicit nodal mass and rotary inertia assignments after
            creating the source. No weight conversion or automatic self mass.
          </p>
        )}
      </fieldset>
    </DesktopDialog>
  );
}
