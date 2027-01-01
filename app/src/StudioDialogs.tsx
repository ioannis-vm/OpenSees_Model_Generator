import {
  useEffect,
  useId,
  useRef,
  useState,
  type FormEvent,
  type ReactNode,
} from "react";
import "./menus.css";
import {
  type Beam,
  type Dimension,
  type FrameTransformation,
  transformations,
} from "./model";

type CaseSummary = {
  name: string;
  loads?: readonly unknown[];
  member_loads?: readonly unknown[];
  pattern_factors?: Record<string, number>;
};
type CaseDialogProps = {
  cases: readonly CaseSummary[];
  initialCaseName?: string;
  onCancel: () => void;
};

export type LoadCaseChange = {
  originalName?: string;
  name: string;
  patternFactors: Record<string, number>;
};
export type AnalysisOptions = { caseName: string; steps: number };

type ModalProps = {
  submitLabel?: string;
  title: string;
  children: ReactNode;
  error?: string;
  onSubmit: () => void;
  onCancel: () => void;
};

export function DesktopDialog({
  title,
  children,
  error,
  onSubmit,
  onCancel,
  submitLabel = "OK",
}: ModalProps) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const errorId = useId();
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (!dialog.open) dialog.showModal();
    return () => {
      if (dialog.open) dialog.close();
    };
  }, []);

  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    onSubmit();
  }

  return (
    <dialog
      ref={ref}
      className="studio-dialog"
      aria-labelledby={titleId}
      aria-describedby={error ? errorId : undefined}
      onCancel={(e) => {
        e.preventDefault();
        onCancel();
      }}
    >
      <form className="studio-dialog-form" onSubmit={submit} noValidate>
        <div className="studio-dialog-title">
          <h2 id={titleId}>{title}</h2>
          <button
            type="button"
            className="studio-dialog-close"
            onClick={onCancel}
            aria-label="Close dialog"
          >
            ×
          </button>
        </div>
        <div className="studio-dialog-body">
          {children}
          {error && (
            <div className="studio-dialog-error" id={errorId} role="alert">
              {error}
            </div>
          )}
        </div>
        <div className="studio-dialog-actions">
          <button type="submit" className="studio-dialog-ok">
            {submitLabel}
          </button>
          <button type="button" onClick={onCancel}>
            Cancel
          </button>
        </div>
      </form>
    </dialog>
  );
}

function uniqueCaseName(cases: readonly CaseSummary[]) {
  let index = 1;
  while (cases.some((item) => item.name === `CASE${index}`)) index++;
  return `CASE${index}`;
}

/** Define a new or rename an existing static load case, without editing until OK. */
export function LoadCaseDialog({
  cases,
  initialCaseName,
  patterns = [],
  onCommit,
  onCancel,
}: CaseDialogProps & {
  patterns?: readonly { name: string }[];
  onCommit: (change: LoadCaseChange) => void | string;
}) {
  const initial =
    cases.find((item) => item.name === initialCaseName)?.name ?? "";
  const [originalName, setOriginalName] = useState(initial);
  const [name, setName] = useState(initial || uniqueCaseName(cases));
  const [factors, setFactors] = useState<Record<string, string>>(() =>
    factorDraft(initial),
  );
  const [error, setError] = useState("");
  const selectorId = useId();
  const nameId = useId();
  const typeId = useId();
  const current = cases.find((item) => item.name === originalName);
  const hasInline = !!current?.loads?.length || !!current?.member_loads?.length;
  function factorDraft(name: string) {
    const values = cases.find((c) => c.name === name)?.pattern_factors ?? {};
    return Object.fromEntries(
      patterns.map((p) => [
        p.name,
        Object.hasOwn(values, p.name) ? String(values[p.name]) : "",
      ]),
    );
  }
  function choose(value: string) {
    setOriginalName(value);
    setName(value || uniqueCaseName(cases));
    setFactors(factorDraft(value));
    setError("");
  }

  function commit() {
    const trimmed = name.trim();
    if (!trimmed) return setError("Enter a load case name.");
    if (
      cases.some((item) => item.name === trimmed && item.name !== originalName)
    ) {
      return setError("A load case with this name already exists.");
    }
    if (originalName && !current)
      return setError("This load case no longer exists.");
    const entered = Object.entries(factors).filter(([, v]) => v.trim() !== "");
    if (entered.some(([, v]) => !Number.isFinite(Number(v))))
      return setError("Pattern factors must be finite numbers.");
    if (hasInline && entered.length)
      return setError(
        "This case has inline loads; remove them before referencing a pattern.",
      );
    const failure = onCommit({
      originalName: originalName || undefined,
      name: trimmed,
      patternFactors: Object.fromEntries(
        entered.map(([pattern, value]) => [pattern, Number(value)]),
      ),
    });
    if (failure) setError(failure);
  }

  return (
    <DesktopDialog
      title="Define Load Case"
      error={error}
      onSubmit={commit}
      onCancel={onCancel}
    >
      <fieldset className="studio-dialog-group">
        <legend>Load case definition</legend>
        <div className="studio-dialog-field">
          <label htmlFor={selectorId}>Load case</label>
          <select
            id={selectorId}
            value={originalName}
            onChange={(e) => choose(e.target.value)}
            autoFocus
          >
            <option value="">(New load case)</option>
            {cases.map((item) => (
              <option key={item.name} value={item.name}>
                {item.name}
              </option>
            ))}
          </select>
        </div>
        <div className="studio-dialog-field">
          <label htmlFor={nameId}>Case name</label>
          <input
            id={nameId}
            value={name}
            onChange={(e) => {
              setName(e.target.value);
              setError("");
            }}
            required
            autoComplete="off"
          />
        </div>
        <div className="studio-dialog-field">
          <label htmlFor={typeId}>Analysis type</label>
          <select id={typeId} disabled value="static">
            <option value="static">Static</option>
          </select>
        </div>
        <p className="studio-dialog-note">
          {current
            ? "Existing nodal loads are preserved when renaming a case."
            : "New cases start with no applied nodal loads."}{" "}
          Assign loads separately.
        </p>
      </fieldset>
      {patterns.length > 0 && (
        <fieldset className="studio-dialog-group">
          <legend>Load patterns and scale factors</legend>
          {hasInline ? (
            <p className="studio-dialog-note">
              This legacy case has explicit inline assignments. Remove those
              assignments before using reusable load patterns. They are never
              silently converted or discarded.
            </p>
          ) : (
            <>
              {patterns.map((pattern) => (
                <div key={pattern.name} className="studio-dialog-field">
                  <label>{pattern.name}</label>
                  <input
                    aria-label={"Pattern factor " + pattern.name}
                    type="number"
                    step="any"
                    value={factors[pattern.name] ?? ""}
                    placeholder="Not included"
                    onChange={(e) =>
                      setFactors((old) => ({
                        ...old,
                        [pattern.name]: e.target.value,
                      }))
                    }
                  />
                </div>
              ))}
              <p className="studio-dialog-note">
                Blank means not included. Enter explicit signed factors,
                including zero if desired. No code factors or automatic
                self-weight are assumed.
              </p>
            </>
          )}
        </fieldset>
      )}
    </DesktopDialog>
  );
}

/** Pick a load case and static load step count; Cancel leaves both unchanged. */
export function AnalysisOptionsDialog({
  cases,
  initialCaseName,
  initialSteps,
  onCommit,
  onCancel,
}: CaseDialogProps & {
  initialSteps: number;
  onCommit: (options: AnalysisOptions) => void;
}) {
  const initial =
    cases.find((item) => item.name === initialCaseName)?.name ??
    cases[0]?.name ??
    "";
  const [caseName, setCaseName] = useState(initial);
  const [steps, setSteps] = useState(String(initialSteps));
  const [error, setError] = useState("");
  const caseId = useId();
  const typeId = useId();
  const stepsId = useId();

  function commit() {
    const count = Number(steps);
    if (!cases.some((item) => item.name === caseName))
      return setError("Select an existing load case.");
    if (!steps.trim() || !Number.isInteger(count) || count < 1 || count > 100) {
      return setError("Enter a whole number of load steps from 1 to 100.");
    }
    onCommit({ caseName, steps: count });
  }

  return (
    <DesktopDialog
      title="Set Analysis Options"
      error={error}
      onSubmit={commit}
      onCancel={onCancel}
    >
      <fieldset className="studio-dialog-group">
        <legend>Analysis case</legend>
        <div className="studio-dialog-field">
          <label htmlFor={caseId}>Load case to run</label>
          <select
            id={caseId}
            value={caseName}
            onChange={(e) => {
              setCaseName(e.target.value);
              setError("");
            }}
            autoFocus
            required
          >
            {cases.map((item) => (
              <option key={item.name} value={item.name}>
                {item.name}
              </option>
            ))}
            {!cases.length && <option value="">No load cases defined</option>}
          </select>
        </div>
        <div className="studio-dialog-field">
          <label htmlFor={typeId}>Analysis type</label>
          <select id={typeId} value="static" disabled>
            <option value="static">Static</option>
          </select>
        </div>
      </fieldset>
      <fieldset className="studio-dialog-group">
        <legend>Load control</legend>
        <div className="studio-dialog-field">
          <label htmlFor={stepsId}>Number of steps</label>
          <input
            id={stepsId}
            type="number"
            min={1}
            max={100}
            step={1}
            required
            value={steps}
            onChange={(e) => {
              setSteps(e.target.value);
              setError("");
            }}
          />
        </div>
        <p className="studio-dialog-note">
          The total load is applied in equal increments.
        </p>
      </fieldset>
    </DesktopDialog>
  );
}

type CombinationDefinition = { name: string; factors: Record<string, number> };
export function LoadCombinationDialog({
  cases,
  combinations,
  initialName,
  onCommit,
  onCancel,
}: {
  cases: readonly CaseSummary[];
  combinations: readonly CombinationDefinition[];
  initialName?: string;
  onCommit: (change: {
    originalName?: string;
    name: string;
    factors: Record<string, number>;
  }) => void;
  onCancel: () => void;
}) {
  const existing = combinations.find((c) => c.name === initialName);
  let suffix = 1;
  while (combinations.some((c) => c.name === `COMB${suffix}`)) suffix++;
  const [name, setName] = useState(existing?.name ?? `COMB${suffix}`);
  const [draft, setDraft] = useState<Record<string, string>>(() =>
    Object.fromEntries(
      cases.map((c) => [
        c.name,
        existing && Object.hasOwn(existing.factors, c.name)
          ? String(existing.factors[c.name])
          : "",
      ]),
    ),
  );
  const [error, setError] = useState("");
  const nameId = useId();
  function commit() {
    const trimmed = name.trim();
    if (
      !trimmed ||
      combinations.some((c) => c.name === trimmed && c.name !== existing?.name)
    ) {
      setError("Enter a nonempty, unique combination name.");
      return;
    }
    const explicit = Object.entries(draft).filter(
      ([, value]) => value.trim() !== "",
    );
    if (explicit.some(([, value]) => !Number.isFinite(Number(value)))) {
      setError("Every entered factor must be a finite number.");
      return;
    }
    const factors = Object.fromEntries(
      explicit.map(([caseName, value]) => [caseName, Number(value)]),
    );
    if (!Object.values(factors).some((value) => value !== 0)) {
      setError("Enter at least one explicit nonzero case factor.");
      return;
    }
    onCommit({ originalName: existing?.name, name: trimmed, factors });
  }
  return (
    <DesktopDialog
      title="Define Load Combination"
      error={error}
      onSubmit={commit}
      onCancel={onCancel}
    >
      <fieldset className="studio-dialog-group">
        <legend>Named combination</legend>
        <div className="studio-dialog-field">
          <label htmlFor={nameId}>Combination name</label>
          <input
            id={nameId}
            value={name}
            onChange={(e) => {
              setName(e.target.value);
              setError("");
            }}
            autoFocus
          />
        </div>
      </fieldset>
      <fieldset className="studio-dialog-group">
        <legend>Project-specific factors</legend>
        {cases.map((c) => (
          <div className="studio-dialog-field" key={c.name}>
            <label htmlFor={nameId + "-" + c.name}>Case {c.name}</label>
            <input
              id={nameId + "-" + c.name}
              aria-label={"Factor " + c.name}
              type="number"
              step="any"
              value={draft[c.name] ?? ""}
              placeholder="Not included"
              onChange={(e) => {
                setDraft((old) => ({ ...old, [c.name]: e.target.value }));
                setError("");
              }}
            />
          </div>
        ))}
        <p className="studio-dialog-note">
          Blank means not included. Enter your own signed factors; no
          code-specific defaults are applied. At least one factor must be
          nonzero.
        </p>
      </fieldset>
      <p className="studio-dialog-note">
        This stores a model definition only. The browser solves individual named
        cases; combined demands are evaluated through the headless workflow.
      </p>
    </DesktopDialog>
  );
}

export function LoadPatternDialog({
  patterns,
  initialName,
  onCommit,
  onCancel,
}: {
  patterns: readonly { name: string }[];
  initialName?: string;
  onCommit: (change: { originalName?: string; name: string }) => void;
  onCancel: () => void;
}) {
  const existing = patterns.find((p) => p.name === initialName);
  let suffix = 1;
  while (patterns.some((p) => p.name === "PATTERN" + suffix)) suffix++;
  const [name, setName] = useState(existing?.name ?? "PATTERN" + suffix),
    [error, setError] = useState("");
  function commit() {
    const trimmed = name.trim();
    if (
      !trimmed ||
      patterns.some((p) => p.name === trimmed && p.name !== existing?.name)
    ) {
      setError("Enter a nonempty unique load pattern name.");
      return;
    }
    onCommit({ originalName: existing?.name, name: trimmed });
  }
  return (
    <DesktopDialog
      title="Define Load Pattern"
      error={error}
      onSubmit={commit}
      onCancel={onCancel}
    >
      <fieldset className="studio-dialog-group">
        <legend>Reusable load assignment</legend>
        <div className="studio-dialog-field">
          <label>Pattern name</label>
          <input
            aria-label="Load pattern name"
            value={name}
            onChange={(e) => {
              setName(e.target.value);
              setError("");
            }}
            autoFocus
          />
        </div>
        <p className="studio-dialog-note">
          A pattern stores explicit nodal and global uniform member loads. Named
          static load cases reference patterns with user-entered scale factors.
          No automatic self-weight or load-type/code behavior is assumed.
        </p>
      </fieldset>
    </DesktopDialog>
  );
}

export function FrameMemberDialog({
  member,
  dimension,
  nodeNames,
  sectionNames,
  onCommit,
  onCancel,
}: {
  member: Beam;
  dimension: Dimension;
  nodeNames: string[];
  sectionNames: string[];
  onCommit: (next: Beam) => string | undefined;
  onCancel: () => void;
}) {
  const [draft, setDraft] = useState(member),
    [angle, setAngle] = useState(String(member.angle ?? 0)),
    [error, setError] = useState("");
  function commit() {
    const value = Number(angle);
    if (!angle.trim() || !Number.isFinite(value)) {
      setError("Local angle must be finite.");
      return;
    }
    if (dimension === "2D Frame" && value !== 0) {
      setError("The local angle must be zero in 2D.");
      return;
    }
    const failure = onCommit({
      ...draft,
      name: draft.name.trim(),
      angle: dimension === "2D Frame" ? 0 : value,
      transf_type: draft.transf_type ?? "Linear",
    });
    if (failure) setError(failure);
  }
  return (
    <DesktopDialog
      title="Frame Member Properties"
      error={error}
      onSubmit={commit}
      onCancel={onCancel}
    >
      <fieldset className="studio-dialog-group">
        <legend>Connectivity and section</legend>
        <div className="studio-dialog-field">
          <label>Member name</label>
          <input
            aria-label="Frame member name"
            value={draft.name}
            onChange={(e) => setDraft({ ...draft, name: e.target.value })}
          />
        </div>
        {(["start", "end", "section"] as const).map((k) => (
          <div className="studio-dialog-field" key={k}>
            <label>{k}</label>
            <select
              aria-label={"Frame member " + k}
              value={draft[k]}
              onChange={(e) => setDraft({ ...draft, [k]: e.target.value })}
            >
              {(k === "section" ? sectionNames : nodeNames).map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          </div>
        ))}
      </fieldset>
      <fieldset className="studio-dialog-group">
        <legend>Native OpenSees geometric transformation</legend>
        <div className="studio-dialog-field">
          <label>Transformation</label>
          <select
            aria-label="Frame transformation"
            value={draft.transf_type ?? "Linear"}
            onChange={(e) =>
              setDraft({
                ...draft,
                transf_type: e.target.value as FrameTransformation,
              })
            }
          >
            {transformations.map((t) => (
              <option key={t}>{t}</option>
            ))}
          </select>
        </div>
        <div className="studio-dialog-field">
          <label>Local angle (rad)</label>
          <input
            aria-label="Frame local angle radians"
            type="number"
            step="any"
            value={dimension === "2D Frame" ? "0" : angle}
            disabled={dimension === "2D Frame"}
            onChange={(e) => setAngle(e.target.value)}
          />
        </div>
        <p className="studio-dialog-note">
          For nonvertical 3D members, the angle rotates the default local y
          (global +Z projected normal to local x) by the right-hand rule about
          i→j local +x. For vertical members it is the horizontal azimuth of
          local z. In 2D angle is fixed at zero.
        </p>
        <p className="studio-dialog-note">
          Linear, PDelta and Corotational are per-member OpenSees
          transformations, not a SAP global nonlinear-analysis setting.
          Non-Linear member uniform loads and derived section-cut diagrams are
          not supported.
        </p>
      </fieldset>
    </DesktopDialog>
  );
}
