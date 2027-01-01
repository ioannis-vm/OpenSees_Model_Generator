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

test("native shell and brick actions validate exact element topology and complete global nodal vectors", () => {
  for (const solid of [false, true]) {
    const project = makeExample();
    project.dimensionality = solid ? "3D Solid" : "3D Frame";
    project.nodes = (solid
      ? [[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]]
      : [[0,0,0],[1,0,0],[1,1,0],[0,1,0]]
    ).map((coordinates,i) => ({name:"P"+i,coordinates}));
    project.beams = [];
    project.sections = [];
    const names = project.nodes.map(n=>n.name);
    if (solid) {
      project.solid_materials = [{name:"M",e_mod:2000,poisson:0.2}];
      project.bricks = [{name:"K",nodes:names,material:"M"}];
    } else {
      project.shell_sections = [{name:"P",e_mod:2000,poisson:0.2,thickness:0.1}];
      project.shells = [{name:"K",nodes:names,section:"P"}];
    }
    project.supports = [];
    project.cases = [{name:"WIND",loads:[]}];
    const document = makeDocument(project,{steps:1});
    const width = solid ? 3 : 6;
    const vectors = Object.fromEntries(names.map((name,i)=>[name,Array.from({length:width},(_,j)=>i+j)]));
    const result: Result = {
      case_name:"WIND",unit_system:project.units,
      model:{nodes:project.nodes,elements:[{name:"K",type:solid?"stdBrick":"ShellMITC4",nodes:names}]},
      steps:[{label:"Step 1",displacements:structuredClone(vectors),reactions:structuredClone(vectors),member_forces:{},element_nodal_actions:{K:vectors}}],
    };
    validateAnalysisResponse(document,result);
    const csv = resultCsv(document,result,0,"element_nodal_actions");
    assert.ok(csv.includes('"node_name"'));
    assert.ok(csv.includes("Native global element nodal resisting"));
    assert.equal(csv.split("\r\n").filter(Boolean).length,names.length+1);
    assert.equal(JSON.parse(serializeAnalysisRecord(document,result)).response.steps[0].element_nodal_actions.K.P0.length,width);
    const mutations: ((r:Result)=>void)[] = [
      r=>{delete r.steps[0].element_nodal_actions},
      r=>{delete r.steps[0].element_nodal_actions!.K.P0},
      r=>{r.steps[0].element_nodal_actions!.K.P0=[1,2]},
      r=>{r.steps[0].element_nodal_actions!.K.P0[0]=Infinity},
      r=>{r.steps[0].element_nodal_actions!.K.Extra=Array(width).fill(0)},
      r=>{r.steps[0].element_nodal_actions!.Extra={}},
    ];
    for(const mutate of mutations) {
      const malformed=structuredClone(result);
      mutate(malformed);
      assert.throws(()=>validateAnalysisResponse(document,malformed),/native element nodal actions/);
    }
    const reversed=structuredClone(result);
    reversed.model.elements[0].nodes.reverse();
    assert.throws(()=>validateAnalysisResponse(document,reversed),/connectivity/);
    const wrongType=structuredClone(result);
    wrongType.model.elements[0].type="elasticBeamColumn";
    assert.throws(()=>validateAnalysisResponse(document,wrongType),/connectivity/);
  }
});

test("mixed shell and frame results preserve separate native and local end action collections", () => {
  const project = makeExample();
  project.dimensionality = "3D Frame";
  project.nodes = [[0,0,0],[1,0,0],[1,1,0],[0,1,0]].map((coordinates,i)=>({name:"P"+i,coordinates}));
  project.shell_sections = [{name:"P",e_mod:2000,poisson:0.2,thickness:0.1}];
  project.shells = [{name:"S",nodes:project.nodes.map(n=>n.name),section:"P"}];
  project.beams = [{name:"B1",start:"P0",end:"P1",section:project.sections[0].name}];
  project.supports = [];
  project.cases = [{name:"WIND",loads:[]}];
  const document = makeDocument(project,{steps:1});
  const nodeMap = Object.fromEntries(project.nodes.map(n=>[n.name,Array(6).fill(0)]));
  const end = {Fx:0,Fy:0,Fz:0,Mx:0,My:0,Mz:0};
  const result: Result = {
    case_name:"WIND",unit_system:project.units,
    model:{nodes:project.nodes,elements:[{name:"S",type:"ShellMITC4",nodes:project.shells[0].nodes},{name:"B1",type:"elasticBeamColumn",nodes:["P0","P1"]}]},
    steps:[{label:"Step 1",displacements:structuredClone(nodeMap),reactions:structuredClone(nodeMap),member_forces:{B1:{i:end,j:end}},element_nodal_actions:{S:nodeMap}}],
  };
  validateAnalysisResponse(document,result);
  const missing = structuredClone(result);
  delete missing.steps[0].member_forces;
  assert.throws(()=>validateAnalysisResponse(document,missing),/member-end/);
  const mislabeled = structuredClone(result);
  mislabeled.steps[0].element_nodal_actions!.B1 = nodeMap;
  assert.throws(()=>validateAnalysisResponse(document,mislabeled),/native element nodal actions/);
  assert.equal(resultCsv(document,result,0,"member_forces").split("\r\n").filter(Boolean).length,3);
  assert.equal(resultCsv(document,result,0,"element_nodal_actions").split("\r\n").filter(Boolean).length,5);
});
