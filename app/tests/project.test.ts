import { test } from "node:test";
import assert from "node:assert/strict";
import {
  makeExample,
  renameLoadCase,
  deleteLoadCase,
  validateProject,
  changeDimension,
  renameMassSource,
  deleteMassSource,
  replaceModalCase,
  deleteModalCase,
  replaceSpectrumCase,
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

test("pattern/transform model definitions survive versioned project save and legacy headless request import", () => {
  const project = makeExample();
  project.load_patterns = [
    { name: "P", loads: [{ node: "N2", values: [5, 0, 0] }] },
  ];
  project.cases = [{ name: "Static", loads: [], pattern_factors: { P: 2 } }];
  project.beams[0].transf_type = "Corotational";
  const doc = makeDocument(project, { caseName: "Static", steps: 7 });
  assert.deepEqual(parseProjectFile(serializeProjectFile(doc)).document, doc);
  assert.deepEqual(
    parseProjectFile(
      JSON.stringify({ ...project, case_name: "Static", steps: 7 }),
    ).document,
    doc,
  );
});

test("mass source, modal and response spectrum definitions roundtrip and references remain safe", () => {
  const p = changeDimension(makeExample(), "3D Frame");
  p.mass_sources = [
    {
      name: "MASS",
      masses: [{ node: "N2", values: [1000, 1000, 1000, 0, 0, 0] }],
    },
  ];
  p.modal_cases = [{ name: "MODE", mass_source: "MASS", num_modes: 3 }];
  p.response_spectrum_cases = [
    {
      name: "SPEC",
      modal_case: "MODE",
      excitation_dof: 1,
      periods: [0, 0.5, 1],
      accelerations: [2, 3, 1],
    },
  ];
  validateProject(p);
  const doc = makeDocument(p);
  assert.deepEqual(parseProjectFile(serializeProjectFile(doc)).document, doc);
  const renamed = renameMassSource(p, "MASS", "MASS-NEW");
  assert.equal(renamed.modal_cases?.[0].mass_source, "MASS-NEW");
  assert.throws(
    () => deleteMassSource(renamed, "MASS-NEW"),
    /references from modal/,
  );
  const modal = replaceModalCase(renamed, "MODE", {
    name: "MODE-NEW",
    mass_source: "MASS-NEW",
    num_modes: 2,
  });
  assert.equal(modal.response_spectrum_cases?.[0].modal_case, "MODE-NEW");
  assert.throws(() => deleteModalCase(modal, "MODE-NEW"), /spectrum cases/);
  assert.throws(() => renameLoadCase(modal, "WIND", "MODE-NEW"), /unique/);
  assert.throws(
    () => changeDimension(modal, "2D Frame"),
    /unavailable while mass/,
  );
  assert.throws(
    () =>
      replaceSpectrumCase(modal, "SPEC", {
        name: "SPEC",
        modal_case: "MODE-NEW",
        excitation_dof: 1,
        periods: [1, 0],
        accelerations: [1, 2],
      }),
    /strictly increasing/,
  );
  const bad = structuredClone(p);
  bad.mass_sources![0].masses[0].values[0] = -1;
  assert.throws(() => validateProject(bad), /nonnegative/);
});

test("named construction grids persist and do not constrain geometry", () => {
  const base = makeExample();
  const project = {...base, reference_grids:[{axis:"Z" as const,lines:[{name:"Roof",coordinate:5.7}]}]};
  const parsed = parseProjectFile(serializeProjectFile(makeDocument(project))).document.project;
  assert.deepEqual(parsed.reference_grids,project.reference_grids);
  assert.deepEqual(parsed.nodes,base.nodes);
  const spatial = changeDimension(project,"3D Frame");
  assert.deepEqual(spatial.reference_grids,project.reference_grids);
  assert.throws(()=>changeDimension({...spatial,reference_grids:[{axis:"Y",lines:[{name:"A",coordinate:0}]}]},"2D Frame"),/Remove the Y/);
  assert.throws(()=>validateProject({...project,reference_grids:[{axis:"Z",lines:[{name:"Roof",coordinate:3},{name:"Base",coordinate:0}]}]}),/Invalid reference grid/);
});
