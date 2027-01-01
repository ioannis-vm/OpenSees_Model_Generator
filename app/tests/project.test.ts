import { test } from "node:test";
import assert from "node:assert/strict";
import {
  makeExample,
  renameLoadCase,
  deleteLoadCase,
  validateProject,
} from "../src/model";
import {
  HISTORY_LIMIT,
  commitDocument,
  createDocumentHistory,
  isDirty,
  makeDocument,
  markSaved,
  parseProjectFile,
  redoDocument,
  serializeProjectFile,
  undoDocument,
} from "../src/projectDocument";

test("versioned project round-trip preserves model and analysis settings", () => {
  const project = makeExample();
  const document = makeDocument(project, { caseName: "GRAVITY", steps: 9 });
  const file = JSON.parse(serializeProjectFile(document));
  assert.equal(file.format, "osmg-studio");
  assert.equal(file.version, 1);
  assert.deepEqual(parseProjectFile(JSON.stringify(file)), {
    document,
    migrated: false,
  });
});

test("legacy projects migrate their first case and explicit default step count", () => {
  const project = makeExample();
  const result = parseProjectFile(JSON.stringify(project));
  assert.equal(result.migrated, true);
  assert.deepEqual(result.document.project, project);
  assert.deepEqual(result.document.analysis, { caseName: "WIND", steps: 4 });
});

test("unknown envelopes, future versions, invalid analysis options and extra data rejected", () => {
  const doc = makeDocument(makeExample());
  const file = JSON.parse(serializeProjectFile(doc));
  assert.throws(() => parseProjectFile("{"), /not valid JSON/);
  assert.throws(
    () => parseProjectFile(JSON.stringify({ ...file, version: 999 })),
    /Unsupported/,
  );
  assert.throws(
    () => parseProjectFile(JSON.stringify({ ...file, format: "foreign" })),
    /Unrecognized/,
  );
  assert.throws(
    () =>
      parseProjectFile(
        JSON.stringify({ ...file, results: { anything: true } }),
      ),
    /unsupported top-level/,
  );
  assert.throws(
    () =>
      parseProjectFile(
        JSON.stringify({
          ...file,
          analysis: { caseName: "UNKNOWN", steps: 4 },
        }),
      ),
    /Invalid analysis settings/,
  );
  assert.throws(
    () =>
      parseProjectFile(
        JSON.stringify({ ...file, analysis: { caseName: "WIND", steps: 0 } }),
      ),
    /Invalid analysis settings/,
  );
  assert.throws(
    () =>
      serializeProjectFile({
        ...doc,
        analysis: { caseName: "WIND", steps: 101 },
      }),
    /Invalid analysis/,
  );
});

test("history marks saved content, undo/redo is stable and branches drop future", () => {
  const base = makeDocument(makeExample());
  const edited = makeDocument(
    { ...base.project, name: "Edited" },
    base.analysis,
  );
  let h = createDocumentHistory(base);
  assert.equal(isDirty(h), false);
  h = commitDocument(h, edited);
  assert.equal(isDirty(h), true);
  h = markSaved(h);
  assert.equal(isDirty(h), false);
  h = undoDocument(h);
  assert.equal(isDirty(h), true);
  assert.equal(h.present.project.name, base.project.name);
  assert.equal(
    commitDocument(h, structuredClone(base)),
    h,
    "no-op must not erase redo",
  );
  h = redoDocument(h);
  assert.equal(isDirty(h), false);
  h = undoDocument(h);
  h = commitDocument(
    h,
    makeDocument({ ...base.project, name: "Branch" }, base.analysis),
  );
  assert.equal(h.future.length, 0);
  assert.equal(isDirty(h), true);
});

test("case rename reverts model only and reconciles selected case while retaining step setting", () => {
  const old = makeDocument(makeExample(), { caseName: "WIND", steps: 4 });
  const project = {
    ...old.project,
    cases: old.project.cases.map((c) =>
      c.name === "WIND" ? { ...c, name: "LATERAL" } : c,
    ),
  };
  const next = makeDocument(project, { caseName: "LATERAL", steps: 7 });
  let h = commitDocument(createDocumentHistory(old), next);
  assert.equal(h.past.length, 1);
  h = undoDocument(h);
  assert.deepEqual(h.present.project, old.project);
  assert.deepEqual(h.present.analysis, { caseName: "WIND", steps: 7 });
  h = redoDocument(h);
  assert.deepEqual(h.present, next);
});

test("history retains at most the bounded number of changes", () => {
  const doc = makeDocument(makeExample());
  let history = createDocumentHistory(doc);
  for (let i = 0; i < HISTORY_LIMIT + 10; i++)
    history = commitDocument(
      history,
      makeDocument({ ...doc.project, name: "Model " + i }, doc.analysis),
    );
  assert.equal(history.past.length, HISTORY_LIMIT);
  assert.equal(history.present.project.name, "Model " + (HISTORY_LIMIT + 9));
});

test("session analysis changes are not dirty and never create or drop model history", () => {
  const old = makeDocument(makeExample());
  let h = createDocumentHistory(old);
  h = commitDocument(
    h,
    makeDocument(old.project, { caseName: "GRAVITY", steps: 12 }),
  );
  assert.equal(isDirty(h), false);
  assert.equal(h.past.length, 0);
  h = commitDocument(
    h,
    makeDocument({ ...old.project, name: "Edited" }, h.present.analysis),
  );
  h = undoDocument(h);
  assert.equal(h.future.length, 1);
  h = commitDocument(
    h,
    makeDocument(h.present.project, { caseName: "WIND", steps: 9 }),
  );
  assert.equal(h.future.length, 1);
  assert.equal(isDirty(h), false);
  h = redoDocument(h);
  assert.equal(h.present.project.name, "Edited");
  assert.deepEqual(h.present.analysis, { caseName: "WIND", steps: 9 });
});

test("project-specific combination definitions roundtrip and case rename is atomic while referenced deletion is blocked", () => {
  const project = makeExample();
  project.combinations = [
    { name: "PROJECT-1", factors: { WIND: 1.25, GRAVITY: -0.3 } },
  ];
  const old = makeDocument(project);
  const serialized = serializeProjectFile(old);
  assert.deepEqual(parseProjectFile(serialized).document, old);
  const renamed = renameLoadCase(project, "WIND", "WIND-X");
  assert.deepEqual(renamed.combinations?.[0].factors, {
    "WIND-X": 1.25,
    GRAVITY: -0.3,
  });
  assert.deepEqual(project.combinations[0].factors, {
    WIND: 1.25,
    GRAVITY: -0.3,
  });
  assert.throws(
    () => deleteLoadCase(renamed, "WIND-X"),
    /load combinations first/,
  );
  const history = commitDocument(
    createDocumentHistory(old),
    makeDocument(renamed, { caseName: "WIND-X" }),
  );
  assert.deepEqual(undoDocument(history).present.project, project);
  assert.throws(
    () =>
      validateProject({
        ...project,
        combinations: [{ name: "Bad", factors: { WIND: 0 } }],
      }),
    /at least one nonzero/,
  );
  assert.throws(
    () =>
      validateProject({
        ...project,
        combinations: [{ name: "Bad", factors: { UNKNOWN: 1 } }],
      }),
    /existing cases/,
  );
  assert.throws(
    () =>
      validateProject({
        ...project,
        combinations: [{ name: "Bad", factors: { WIND: Infinity } }],
      }),
    /finite factors/,
  );
});

test("consistent empty ModelInput drafts round-trip without inventing a load case", () => {
  const decoded = parseProjectFile(
    JSON.stringify({ name: "Draft", dimensionality: "3D Frame", units: "N-m" }),
  );
  assert.deepEqual(decoded.document.project, {
    name: "Draft",
    dimensionality: "3D Frame",
    units: "N-m",
    nodes: [],
    sections: [],
    beams: [],
    supports: [],
    cases: [],
  });
  assert.deepEqual(decoded.document.analysis, { caseName: "", steps: 4 });
  assert.deepEqual(
    parseProjectFile(serializeProjectFile(decoded.document)).document,
    decoded.document,
  );
  const withCase = makeDocument({
    ...decoded.document.project,
    cases: [{ name: "D", loads: [] }],
  });
  const noCase = makeDocument(
    deleteLoadCase(withCase.project, "D"),
    withCase.analysis,
  );
  assert.equal(noCase.analysis.caseName, "");
  assert.deepEqual(noCase.project.cases, []);
  assert.throws(
    () =>
      parseProjectFile(
        JSON.stringify({
          name: "Bad",
          dimensionality: "3D Frame",
          units: "N-m",
          nodes: null,
        }),
      ),
    /Missing model collections/,
  );
});

test("direct headless request loads as model only plus session convenience, never execution fields in project", () => {
  const project = makeExample();
  const parsed = parseProjectFile(
    JSON.stringify({ ...project, case_name: "GRAVITY", steps: 8 }),
  );
  assert.deepEqual(parsed.document.project, project);
  assert.deepEqual(parsed.document.analysis, { caseName: "GRAVITY", steps: 8 });
  assert.ok(
    !("case_name" in parsed.document.project) &&
      !("steps" in parsed.document.project),
  );
  assert.throws(
    () => parseProjectFile(JSON.stringify({ ...project, unknown_results: {} })),
    /unsupported fields/,
  );
});
