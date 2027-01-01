import { test } from "node:test";
import assert from "node:assert/strict";
import { makeExample, replaceSequenceCase, renameLoadCase, deleteLoadCase, deleteSequenceCase, validateProject } from "../src/model";
import { makeDocument, createDocumentHistory, commitDocument, undoDocument, redoDocument, parseProjectFile, serializeProjectFile, isDirty } from "../src/projectDocument";
import { validateSequenceResponse, validateSequenceSteps } from "../src/sequenceResults";

const sequence = {name: "PATH", stages: [{case_name: "GRAVITY", load_scale: 1}, {case_name: "WIND", load_scale: -2}]};
const example = () => replaceSequenceCase(makeExample(), undefined, sequence);

test("ordered signed sequence is model data and survives roundtrip, history and reference rename", () => {
  const prior = createDocumentHistory(makeDocument(makeExample()));
  const project = example();
  const next = commitDocument(prior, makeDocument(project));
  assert.equal(isDirty(next), true);
  assert.deepEqual(parseProjectFile(serializeProjectFile(next.present)).document.project.sequence_cases, [sequence]);
  const undone = undoDocument(next);
  assert.equal(undone.present.project.sequence_cases, undefined);
  assert.deepEqual(redoDocument(undone).present.project.sequence_cases, [sequence]);
  assert.throws(() => deleteLoadCase(project, "WIND"), /sequences first/);
  const renamed = renameLoadCase(project, "WIND", "LATERAL");
  assert.deepEqual(renamed.sequence_cases?.[0].stages, [{case_name:"GRAVITY",load_scale:1},{case_name:"LATERAL",load_scale:-2}]);
  assert.throws(() => renameLoadCase(project, "WIND", "PATH"), /unique/);
  assert.equal(deleteLoadCase(deleteSequenceCase(project, "PATH"), "WIND").cases.length, 1);
});

test("sequence rejects duplicate or missing references, zero/nonfinite scales, collisions, empty stages and execution data", () => {
  for (const bad of [
    { ...sequence, name: "GRAVITY" },
    { ...sequence, stages: [] },
    { ...sequence, stages: [sequence.stages[0], sequence.stages[0]] },
    { ...sequence, stages: [{case_name:"missing",load_scale:1}] },
    { ...sequence, stages: [{case_name:"WIND",load_scale:0}] },
    { ...sequence, stages: [{case_name:"WIND",load_scale:Infinity}] },
    { ...sequence, stages: [{case_name:"WIND",load_scale:1, steps:4}] },
    { ...sequence, result: {} },
  ]) assert.throws(() => validateProject({...makeExample(), sequence_cases:[bad]}));
  assert.throws(() => validateSequenceSteps(example(), sequence, [1]), /integer/);
  assert.throws(() => validateSequenceSteps(example(), sequence, [1,0]), /integer/);
  assert.throws(() => validateSequenceSteps(example(), sequence, [1,1.1]), /integer/);
});

const sample = {
  load_factor: 1,
  displacements: {N1:[0,0,0], N2:[1,2,3]},
  reactions: {N1:[1,2,3], N2:[0,0,0]},
  member_end_actions: {B1:{i:{Fx:1,Fy:2,Mz:3},j:{Fx:4,Fy:5,Mz:6}}},
};
function response() {
  return {
    schema_version:1, kind:"sequence",case_name:"PATH",unit_system:"N-m",
    model_sha256:"a".repeat(64),input_sha256:"b".repeat(64),
    run_id:"run",solver_version:"native",started_utc:"start",finished_utc:"end",
    status:"succeeded",
    stages: [
      {case_name:"GRAVITY",load_scale:1,held_cases:[],requested_steps:1,completed_steps:1,status:"succeeded",error:null,samples:[sample]},
      {case_name:"WIND",load_scale:-2,held_cases:["GRAVITY"],requested_steps:1,completed_steps:1,status:"succeeded",error:null,samples:[sample]},
    ],
  };
}
test("complete native samples or explicitly failed/not-run stages only, never fabricated output", () => {
  const result = response();
  assert.deepEqual(validateSequenceResponse(example(),sequence,[1,1],result),result);
  const failed = {...result,status:"failed",stages:[
    {...result.stages[0], status:"failed",error:"Native failed",completed_steps:0,samples:[]},
    {...result.stages[1],status:"not_run",completed_steps:0,samples:[]},
  ]};
  assert.deepEqual(validateSequenceResponse(example(),sequence,[1,1],failed),failed);
  assert.throws(()=>validateSequenceResponse(example(),sequence,[1,1],{...failed,status:"succeeded"}));
  assert.throws(()=>validateSequenceResponse(example(),sequence,[1,1],{...result,stages:[result.stages[1],result.stages[0]]}));
  assert.throws(()=>validateSequenceResponse(example(),sequence,[1,1],{...result,stages:[result.stages[0], {...result.stages[1],samples:[{...sample, reactions:{N1:[0,0,0]}}]}]}));
});
