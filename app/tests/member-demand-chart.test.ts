import assert from "node:assert/strict";
import { demandCurve, demandUnits, formatDemand, isMemberDemandResponse } from "../src/memberDemand";
import type { MemberDemandResponse } from "../src/memberDemand";

// The simply supported beam analytical fixture mirrors native API contract;
// the separate browser smoke uses the actual derived OpenSees response.
const sparse: MemberDemandResponse = {
  member:"B",case_name:"Dead",run_id:"native-test",input_sha256:"a".repeat(64),
  step_number:1,load_factor:0.5,unit_system:"kN, m, s",member_length:3,
  local_uniform_load:[0,-2],components:["Fx","Fy","Mz"],method:"derived_linear_uniform_member",
  convention:"Native local cut acting on left-hand part from end i; positive Fx is tension.",
  samples:[
    {station:0,distance:0,actions:{Fx:0,Fy:-3,Mz:0}},
    {station:1,distance:3,actions:{Fx:0,Fy:3,Mz:0}},
  ],
  extrema:{
    Fx:{min:0,min_station:0,min_distance:0,max:0,max_station:0,max_distance:0},
    Fy:{min:-3,min_station:0,min_distance:0,max:3,max_station:1,max_distance:3},
    Mz:{min:0,min_station:0,min_distance:0,max:2.25,max_station:0.5,max_distance:1.5},
  },
};
assert.equal(isMemberDemandResponse(sparse),true);
const bending=demandCurve(sparse,"Mz");
assert.deepEqual(bending.map(p=>[p.station,p.value,p.sampled,p.maximum]),[
  [0,0,true,false],[0.5,2.25,false,true],[1,0,true,false],
]);
assert.equal(bending[1].distance,1.5);
// Preserve signed shear instead of incorrectly displaying absolute values.
assert.deepEqual(demandCurve(sparse,"Fy").map(p=>p.value),[-3,3]);
const axial=demandCurve(sparse,"Fx");
assert.equal(axial[0].minimum,true);
assert.equal(axial[0].maximum,true);
assert.deepEqual(demandCurve(sparse,"My"),[]);
assert.deepEqual(demandUnits("kN, m, s","Mz"),{demand:"kN·m",distance:"m"});
assert.deepEqual(demandUnits("custom project units","Fx"),{demand:"model force units",distance:"model length units"});
assert.equal(formatDemand(-3,true),"-3");
assert.equal(formatDemand(2.25,true),"+2.25");
const clone=()=>structuredClone(sparse);
const missing=clone();delete missing.samples[0].actions.Fy;
assert.equal(isMemberDemandResponse(missing),false);
const badStation=clone();badStation.extrema.Mz!.max_distance=2.5;
assert.equal(isMemberDemandResponse(badStation),false);
const contradiction=clone();contradiction.samples[0].actions.Mz=4;
assert.equal(isMemberDemandResponse(contradiction),false);
const wrongMethod={...clone(),method:"nonlinear_unknown"};
assert.equal(isMemberDemandResponse(wrongMethod),false);
const missingComponents=clone();missingComponents.components=["Fx","Mz"];
assert.equal(isMemberDemandResponse(missingComponents),false);
const duplicates=clone();duplicates.samples.push({station:0,distance:0,actions:{Fx:0,Fy:2,Mz:0}});
assert.equal(isMemberDemandResponse(duplicates),false);
const nativeSample=clone();nativeSample.samples.push({station:0.5,distance:1.5,actions:{Fx:0,Fy:0,Mz:2.25}});
assert.equal(isMemberDemandResponse(nativeSample),true);
assert.equal(demandCurve(nativeSample,"Mz").find(p=>p.maximum)?.sampled,true);
console.log("Demand API validation, signed sampling, exact interior extrema, unit labels and malformed response tests passed");
