import {test} from "node:test";
import assert from "node:assert/strict";
import {makeExample} from "../src/model";
import {dynamicSessionKey,validateDynamicResult,type DynamicRequest,type DynamicResult} from "../src/dynamicResults";

const project=makeExample();
project.mass_sources=[{name:"M",masses:[{node:"N2",values:[1000,0,0]}]}];
project.modal_cases=[{name:"Modes",mass_source:"M",num_modes:1}];
project.response_spectrum_cases=[{name:"S",modal_case:"Modes",excitation_dof:1,periods:[0,1],accelerations:[2,2]}];
const dir={participation_factor:1,effective_mass:1000,effective_mass_fraction:1,total_directional_mass:1000};
const modal:DynamicResult={
  kind:"modal",case_name:"Modes",modal_case:"Modes",mass_source:"M",unit_system:"N-m",
  model_sha256:"a".repeat(64),input_sha256:"b".repeat(64),run_id:"xyz",solver_version:"3",started_utc:"",finished_utc:"",
  assumptions:"native mode normalization",modes:[{mode:1,period:0.2,eigenvector:{N1:[0,0,0],N2:[1,0,.5]},generalized_mass:1000,
  directions:{"1":dir,"2":{...dir,effective_mass_fraction:null,effective_mass:0,total_directional_mass:0}}}],
};
const request:DynamicRequest={kind:"modal",model:project,case_name:"Modes",relative:[]};
test("dynamic session changes on model or kind changes, not render copies",()=>{
  assert.equal(dynamicSessionKey(project,"modal"),dynamicSessionKey(structuredClone(project),"modal"));
  assert.notEqual(dynamicSessionKey(project,"modal"),dynamicSessionKey(project,"spectrum"));
  const next=structuredClone(project); next.mass_sources![0].masses[0].values[0]=2000;
  assert.notEqual(dynamicSessionKey(project,"modal"),dynamicSessionKey(next,"modal"));
});
test("modal result must match complete model node vectors and selected case",()=>{
  assert.equal(validateDynamicResult(request,modal),modal);
  assert.throws(()=>validateDynamicResult(request,{...modal,case_name:"other"}),/mismatched/);
  const bad=structuredClone(modal);bad.modes[0].eigenvector.N2.pop();
  assert.throws(()=>validateDynamicResult(request,bad),/mismatched/);
});
test("SRSS is unsigned and relative results match exact requested pairs",()=>{
  const pair={node_i:"N1",node_j:"N2",dof:1};
  const req:DynamicRequest={...request,kind:"spectrum",case_name:"S",relative:[pair]};
  const spectrum:DynamicResult={...modal,kind:"spectrum",case_name:"S",spectrum:{
    method:"SRSS",excitation_dof:1,limitations:"Unsigned",modal_properties:[{mode:1,period:.2,spectral_acceleration:2,base_shear_magnitude:2000}],
    srss_displacements:{N1:[0,0,0],N2:[.002,0,0]},srss_relative_displacements:[{...pair,value:.002}],
  }};
  assert.equal(validateDynamicResult(req,spectrum),spectrum);
  const wrong=structuredClone(spectrum);wrong.spectrum!.srss_relative_displacements[0].dof=2;
  assert.throws(()=>validateDynamicResult(req,wrong),/mismatched/);
  wrong.spectrum!.srss_relative_displacements[0].dof=1;wrong.spectrum!.srss_displacements.N2[0]=-1;
  assert.throws(()=>validateDynamicResult(req,wrong),/mismatched/);
});
