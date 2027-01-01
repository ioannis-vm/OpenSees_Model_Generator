import { test } from "node:test";
import assert from "node:assert/strict";
import { makeExample, type Result } from "../src/model";
import { makeDocument } from "../src/projectDocument";
import {
  resultCsv,
  serializeAnalysisRecord,
  validateAnalysisResponse,
} from "../src/resultExport";

function exampleResult() {
  const document = makeDocument(makeExample(), { steps: 1 });
  const result: Result = {
    case_name: "WIND",
    unit_system: "N-m",
    model: {
      nodes: document.project.nodes,
      elements: [
        { name: "B1", type: "elasticBeamColumn", nodes: ["N1", "N2"] },
      ],
    },
    steps: [
      {
        label: "Step 1 (load factor 1)",
        displacements: { N1: [0, 0, 0], N2: [0.0225, 0, -0.01125] },
        reactions: { N1: [-20000, 0, 60000], N2: [0, 0, 0] },
        member_forces: {
          B1: {
            i: { Fx: 0, Fy: 20000, Mz: 60000 },
            j: { Fx: 0, Fy: -20000, Mz: 0 },
          },
        },
      },
    ],
    provenance: {
      schema_version: 1,
      run_id: "test",
      input_sha256: "a".repeat(64),
      topology_sha256: "b".repeat(64),
      solver_version: "test-only",
      analysis_type: "Static",
      status: "succeeded",
      unit_system: "N-m",
      started_utc: "2026-01-01T00:00:00Z",
      finished_utc: "2026-01-01T00:00:01Z",
      completed_steps: 1,
      final_load_factor: 1,
      analysis_settings: {},
    },
  };
  return { document, result };
}
test("analysis record and CSV retain matching exact case, units, step, raw native demands & provenance", () => {
  const { document, result } = exampleResult();
  validateAnalysisResponse(document, result);
  const json = JSON.parse(serializeAnalysisRecord(document, result));
  assert.equal(json.format, "osmg-studio-analysis");
  assert.deepEqual(json.request, {
    ...document.project,
    case_name: "WIND",
    steps: 1,
  });
  assert.deepEqual(json.response, result);
  const csv = resultCsv(document, result, 0, "member_forces");
  assert.ok(csv.includes("a".repeat(64)));
  assert.ok(csv.includes("Native local nodal-end resisting actions"));
  assert.ok(csv.includes("60000"));
  assert.ok(csv.includes("-20000"));
  assert.equal(csv.split("\r\n").filter(Boolean).length, 3);
});
test("reject incorrect geometry, incomplete nodal or member data, and nonmatching completion", () => {
  const { document, result } = exampleResult();
  const other = structuredClone(result);
  other.model.elements[0].nodes.reverse();
  assert.throws(
    () => validateAnalysisResponse(document, other),
    /connectivity/,
  );
  assert.throws(
    () =>
      validateAnalysisResponse(document, { ...result, case_name: "GRAVITY" }),
    /does not match/,
  );
  const nodal = structuredClone(result);
  delete nodal.steps[0].reactions.N1;
  assert.throws(() => validateAnalysisResponse(document, nodal), /nodal data/);
  const member = structuredClone(result);
  delete member.steps[0].member_forces!.B1.i.Fy;
  assert.throws(() => validateAnalysisResponse(document, member), /member-end/);
  const partial = structuredClone(result);
  partial.provenance!.final_load_factor = 0.5;
  assert.throws(
    () => validateAnalysisResponse(document, partial),
    /completed matching solve/,
  );
});
