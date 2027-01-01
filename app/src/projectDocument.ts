/** Explicit versioned Studio file format and immutable document history.
 *
 * Analysis outputs are transient: they are never embedded in a project file
 * or restored by undo/redo. History and dirty state track model inputs only.
 * Analysis selection and load-step count are convenient session settings, not
 * model revisions. A model edit reconciles the selected case if needed.
 */
import { type Project, validateProject } from "./model";

export const PROJECT_FORMAT = "osmg-studio";
export const PROJECT_VERSION = 1;
export const DEFAULT_STATIC_STEPS = 4;
export const HISTORY_LIMIT = 100;

export type AnalysisConfiguration = { caseName: string; steps: number };
export type ProjectDocument = {
  project: Project;
  analysis: AnalysisConfiguration;
};
type ProjectFile = {
  format: typeof PROJECT_FORMAT;
  version: typeof PROJECT_VERSION;
  project: Project;
  analysis: AnalysisConfiguration;
};
export type DocumentHistory = {
  past: readonly Project[];
  present: ProjectDocument;
  future: readonly Project[];
  savedFingerprint: string;
};

export function makeDocument(
  project: Project,
  analysis?: Partial<AnalysisConfiguration>,
): ProjectDocument {
  const caseName = analysis?.caseName;
  const activeCase =
    caseName && project.cases.some((c) => c.name === caseName)
      ? caseName
      : project.cases[0]?.name;
  if (!activeCase) throw Error("A project needs at least one load case.");
  return {
    project,
    analysis: {
      caseName: activeCase,
      steps: analysis?.steps ?? DEFAULT_STATIC_STEPS,
    },
  };
}

function validateDocument(value: ProjectDocument) {
  validateProject(value.project);
  const a = value.analysis;
  if (
    !a ||
    typeof a !== "object" ||
    Object.keys(a).some((k) => k !== "caseName" && k !== "steps") ||
    typeof a.caseName !== "string" ||
    !value.project.cases.some((c) => c.name === a.caseName) ||
    !Number.isInteger(a.steps) ||
    a.steps < 1 ||
    a.steps > 100
  ) {
    throw Error(
      "Invalid analysis settings: expected an existing case and 1–100 load steps.",
    );
  }
}

export function serializeProjectFile(document: ProjectDocument): string {
  validateDocument(document);
  const file: ProjectFile = {
    format: PROJECT_FORMAT,
    version: PROJECT_VERSION,
    project: document.project,
    analysis: document.analysis,
  };
  return JSON.stringify(file, null, 2);
}

/** Decode versioned files and the original bare-model Studio JSON.
 *
 * Refuse unsupported versions rather than stripping fields or guessing how
 * they map. A legacy bare model has no saved analysis settings, so defaults
 * explicitly use its first case and the original four-load-step default.
 */
export function parseProjectFile(text: string): {
  document: ProjectDocument;
  migrated: boolean;
} {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw Error("This file is not valid JSON.");
  }
  if (!value || typeof value !== "object" || Array.isArray(value))
    throw Error("Project file must contain a JSON object.");
  const input = value as Record<string, unknown>;
  if (
    "format" in input ||
    "version" in input ||
    "project" in input ||
    "schemaVersion" in input ||
    "analysis" in input
  ) {
    if (input.format !== PROJECT_FORMAT)
      throw Error("Unrecognized project file format.");
    if (input.version !== PROJECT_VERSION)
      throw Error(
        "Unsupported OSMG Studio project version: " +
          String(input.version) +
          ".",
      );
    const allowed = new Set(["format", "version", "project", "analysis"]);
    if (Object.keys(input).some((key) => !allowed.has(key)))
      throw Error(
        "Project file has unsupported top-level fields. Open a compatible version rather than losing data.",
      );
    validateProject(input.project);
    const document = {
      project: input.project,
      analysis: input.analysis as AnalysisConfiguration,
    };
    validateDocument(document);
    return { document, migrated: false };
  }
  validateProject(input);
  return { document: makeDocument(input), migrated: true };
}

/** Stable content comparison is needed to recognize a saved revision even if
 * the user undoes and then re-creates an equivalent model. Sorting keys does
 * not change the order of arrays, which is intentionally part of the model.
 */
function stableValue(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(stableValue);
  if (value && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value)
        .filter(([, v]) => v !== undefined)
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([k, v]) => [k, stableValue(v)]),
    );
  }
  return value;
}
function fingerprint(project: Project): string {
  return JSON.stringify(stableValue(project));
}

export function createDocumentHistory(
  document: ProjectDocument,
): DocumentHistory {
  return {
    past: [],
    present: document,
    future: [],
    savedFingerprint: fingerprint(document.project),
  };
}
export function isDirty(history: DocumentHistory): boolean {
  return fingerprint(history.present.project) !== history.savedFingerprint;
}
export function markSaved(history: DocumentHistory): DocumentHistory {
  return { ...history, savedFingerprint: fingerprint(history.present.project) };
}
/** One accepted change is one undo operation. A new edit after Undo drops Redo. */
export function commitDocument(
  history: DocumentHistory,
  document: ProjectDocument,
): DocumentHistory {
  if (fingerprint(document.project) === fingerprint(history.present.project)) {
    // Session configuration alone never creates or clears model revisions.
    if (
      document.analysis.caseName === history.present.analysis.caseName &&
      document.analysis.steps === history.present.analysis.steps
    )
      return history;
    return {
      ...history,
      present: makeDocument(history.present.project, document.analysis),
    };
  }
  return {
    ...history,
    past: [...history.past, history.present.project].slice(-HISTORY_LIMIT),
    present: document,
    future: [],
  };
}
export function undoDocument(history: DocumentHistory): DocumentHistory {
  if (!history.past.length) return history;
  return {
    ...history,
    past: history.past.slice(0, -1),
    present: makeDocument(
      history.past[history.past.length - 1],
      history.present.analysis,
    ),
    future: [history.present.project, ...history.future],
  };
}
export function redoDocument(history: DocumentHistory): DocumentHistory {
  if (!history.future.length) return history;
  return {
    ...history,
    past: [...history.past, history.present.project],
    present: makeDocument(history.future[0], history.present.analysis),
    future: history.future.slice(1),
  };
}
