import { test } from "node:test";
import assert from "node:assert/strict";
import {
  applyDrawing,
  viewModel,
  nativeElementNodeReferences,
  dofLabels,
  loadLabels,
  makeExample,
  changeDimension,
  validateProject,
  effectiveCaseLoads,
  renameLoadPattern,
  deleteLoadPattern,
  replaceMember,
} from "../src/model";

test("endpoint reuse and new node/member commit atomically", () => {
  const project = makeExample(),
    snapshot = structuredClone(project);
  const r = applyDrawing(
    project,
    { coordinates: [0, 3], node: "N2" },
    { coordinates: [4, 3] },
    "S1",
  );
  assert.deepEqual(project, snapshot);
  assert.equal(r.project.nodes.length, 3);
  assert.deepEqual(r.project.beams[1], {
    name: "B2",
    start: "N2",
    end: "N3",
    section: "S1",
  });
  validateProject(r.project);
});

test("midpoint snap creates a connected split, preserves assignment and existing supports/loads", () => {
  const project = makeExample(),
    snapshot = structuredClone(project);
  const r = applyDrawing(
    project,
    { coordinates: [0, 1.5], midpointElement: "B1" },
    { coordinates: [2, 1.5] },
    "S1",
  );
  assert.deepEqual(project, snapshot);
  assert.equal(r.project.nodes.length, 4);
  assert.deepEqual(r.project.beams, [
    { name: "B1", start: "N1", end: "N3", section: "S1" },
    { name: "B2", start: "N3", end: "N2", section: "S1" },
    { name: "B3", start: "N3", end: "N4", section: "S1" },
  ]);
  assert.deepEqual(r.project.supports, project.supports);
  assert.deepEqual(r.project.cases, project.cases);
  validateProject(r.project);
});

test("node drawing on midpoint splits member even if an independent node already occupies the point", () => {
  const project = makeExample();
  project.nodes.push({ name: "N3", coordinates: [0, 1.5] });
  const r = applyDrawing(project, {
    coordinates: [0, 1.5],
    midpointElement: "B1",
  });
  assert.equal(r.project.nodes.length, 3);
  assert.deepEqual(r.selection, { kind: "node", name: "N3" });
  assert.equal(r.project.beams[0].end, "N3");
  assert.equal(r.project.beams[1].start, "N3");
});

test("zero length, duplicate connectivity, stale midpoint and 3D drawing reject without mutating", () => {
  const project = makeExample(),
    snapshot = structuredClone(project);
  assert.throws(
    () =>
      applyDrawing(
        project,
        { coordinates: [0, 0] },
        { coordinates: [0, 0] },
        "S1",
      ),
    /Zero-length/,
  );
  assert.throws(
    () =>
      applyDrawing(
        project,
        { coordinates: [0, 3] },
        { coordinates: [0, 0] },
        "S1",
      ),
    /already connects/,
  );
  assert.throws(
    () => applyDrawing(project, { coordinates: [0, 1], midpointElement: "B1" }),
    /no longer matches/,
  );
  assert.throws(
    () => applyDrawing(project, { coordinates: [0, 0], node: "N2" }),
    /no longer matches/,
  );
  assert.throws(
    () =>
      applyDrawing(changeDimension(project, "3D Frame"), {
        coordinates: [0, 0],
      }),
    /match the model dimension/,
  );
  assert.deepEqual(project, snapshot);
});

test("3D drawing preserves all world axes and splits true midpoint connectivity", () => {
  const project = changeDimension(makeExample(), "3D Frame");
  const result = applyDrawing(
    project,
    { coordinates: [0, 0, 1.5], midpointElement: "B1" },
    { coordinates: [0, 4, 1.5] },
    "S1",
  );
  assert.deepEqual(
    result.project.nodes.find((n) => n.name === "N3")?.coordinates,
    [0, 0, 1.5],
  );
  assert.deepEqual(
    result.project.nodes.find((n) => n.name === "N4")?.coordinates,
    [0, 4, 1.5],
  );
  assert.deepEqual(
    result.project.beams.map((b) => [b.start, b.end]),
    [
      ["N1", "N3"],
      ["N3", "N2"],
      ["N3", "N4"],
    ],
  );
  validateProject(result.project);
});

test("split inherits all additive global uniform loads, preserving force per length", () => {
  const project = makeExample();
  project.cases[0].member_loads = [
    { member: "B1", coordinate_system: "global", values: [2, -4] },
    { member: "B1", coordinate_system: "global", values: [1, 0] },
  ];
  const snapshot = structuredClone(project);
  const result = applyDrawing(project, {
    coordinates: [0, 1.5],
    midpointElement: "B1",
  });
  assert.deepEqual(snapshot, project);
  assert.deepEqual(
    result.project.cases[0].member_loads?.map((l) => [l.member, l.values]),
    [
      ["B1", [2, -4]],
      ["B1", [1, 0]],
      ["B2", [2, -4]],
      ["B2", [1, 0]],
    ],
  );
  validateProject(result.project);
  const three = changeDimension(result.project, "3D Frame");
  assert.deepEqual(three.cases[0].member_loads?.[0].values, [2, 0, -4]);
  assert.deepEqual(
    changeDimension(three, "2D Frame").cases[0].member_loads,
    result.project.cases[0].member_loads,
  );
});

test("explicit reusable patterns combine signed global loads without implicit defaults or inline mixing", () => {
  const p = makeExample();
  p.load_patterns = [
    {
      name: "D",
      loads: [{ node: "N2", values: [3, -4, 0] }],
      member_loads: [
        { member: "B1", coordinate_system: "global", values: [1, -2] },
      ],
    },
    {
      name: "W",
      loads: [
        { node: "N2", values: [5, 0, 0] },
        { node: "N2", values: [2, 0, 0] },
      ],
      member_loads: [
        { member: "B1", coordinate_system: "global", values: [3, 0] },
      ],
    },
  ];
  p.cases = [
    { name: "C", loads: [], pattern_factors: { D: -2, W: 3 } },
    { name: "Zero", loads: [], pattern_factors: { D: 0 } },
  ];
  validateProject(p);
  assert.deepEqual(effectiveCaseLoads(p, p.cases[0]), {
    loads: [{ node: "N2", values: [15, 8, 0] }],
    member_loads: [
      { member: "B1", coordinate_system: "global", values: [7, 4] },
    ],
  });
  assert.deepEqual(
    effectiveCaseLoads(p, p.cases[1]).loads[0].values,
    [0, 0, 0],
  );
  const renamed = renameLoadPattern(p, "D", "Dead");
  assert.deepEqual(renamed.cases[0].pattern_factors, { Dead: -2, W: 3 });
  assert.throws(() => deleteLoadPattern(renamed, "Dead"), /load cases first/);
  const mixed = structuredClone(p);
  mixed.cases[0].loads = [{ node: "N2", values: [1, 0, 0] }];
  assert.throws(() => validateProject(mixed), /cannot mix/);
  const unknown = structuredClone(p);
  unknown.cases[0].pattern_factors = { NotThere: 1 };
  assert.throws(() => validateProject(unknown), /reference existing patterns/);
  const split = applyDrawing(p, {
    coordinates: [0, 1.5],
    midpointElement: "B1",
  });
  assert.deepEqual(
    split.project.load_patterns?.[0].member_loads?.map((l) => l.member),
    ["B1", "B2"],
  );
  assert.deepEqual(
    split.project.cases[0].pattern_factors,
    p.cases[0].pattern_factors,
  );
  assert.deepEqual(
    changeDimension(p, "3D Frame").load_patterns?.[0].loads[0].values,
    [3, 0, -4, 0, 0, 0],
  );
});

test("frame transformation/angle edits preserve pattern and inline UDL references, prohibit unsupported assignments", () => {
  const p = changeDimension(makeExample(), "3D Frame");
  p.load_patterns = [
    {
      name: "P",
      loads: [],
      member_loads: [
        { member: "B1", coordinate_system: "global", values: [1, 0, 0] },
      ],
    },
  ];
  const renamed = replaceMember(p, "B1", {
    ...p.beams[0],
    name: "FRAME",
    angle: Math.PI / 2,
    transf_type: "Linear",
  });
  assert.equal(renamed.load_patterns?.[0].member_loads?.[0].member, "FRAME");
  assert.equal(renamed.beams[0].angle, Math.PI / 2);
  assert.throws(
    () =>
      replaceMember(renamed, "FRAME", {
        ...renamed.beams[0],
        transf_type: "PDelta",
      }),
    /do not support uniform/,
  );
  const split = applyDrawing(renamed, {
    coordinates: [0, 0, 1.5],
    midpointElement: "FRAME",
  });
  assert.equal(split.project.beams[1].angle, Math.PI / 2);
  assert.equal(split.project.beams[1].transf_type ?? "Linear", "Linear");
  assert.ok(
    changeDimension(renamed, "2D Frame").beams.every((b) => b.angle === 0),
  );
  assert.throws(
    () =>
      validateProject({
        ...makeExample(),
        beams: [{ ...makeExample().beams[0], angle: 0.5 }],
      }),
    /2D angle/,
  );
});

test("split preserves nondefault native member transformation with no unsupported UDL", () => {
  const p = changeDimension(makeExample(), "3D Frame");
  p.beams[0] = { ...p.beams[0], transf_type: "Corotational", angle: 0.25 };
  const r = applyDrawing(p, {
    coordinates: [0, 0, 1.5],
    midpointElement: "B1",
  });
  assert.deepEqual(
    r.project.beams.map((b) => [b.transf_type, b.angle]),
    [
      ["Corotational", 0.25],
      ["Corotational", 0.25],
    ],
  );
});

test("native shell connectivity and shell section validation, model topology, and safe conversion",()=>{
  const p=changeDimension(makeExample(),"3D Frame");
  p.nodes=[{name:"A",coordinates:[0,0,0]},{name:"B",coordinates:[1,0,0]},
    {name:"C",coordinates:[1,1,0]},{name:"D",coordinates:[0,1,0]}];
  p.beams=[];p.cases=[];p.supports=[];
  p.shell_sections=[{name:"Wall",e_mod:2000,poisson:0.2,thickness:0.1}];
  p.shells=[{name:"Q1",section:"Wall",nodes:["A","B","C","D"]}];
  validateProject(p);
  assert.deepEqual(viewModel(p).elements,[{name:"Q1",type:"ShellMITC4",nodes:["A","B","C","D"]}]);
  assert.deepEqual(nativeElementNodeReferences(p,"C"),["Q1"]);
  const crossed=structuredClone(p);crossed.shells![0].nodes=["A","C","B","D"];
  assert.throws(()=>validateProject(crossed));
  const warped=structuredClone(p);warped.nodes[3].coordinates[2]=0.1;
  assert.throws(()=>validateProject(warped));
  const invalid=structuredClone(p);invalid.shell_sections![0].poisson=0.5;
  assert.throws(()=>validateProject(invalid));
  const missing=structuredClone(p);missing.shell_sections=[];
  assert.throws(()=>validateProject(missing));
  assert.throws(()=>changeDimension(p,"2D Frame"));
  assert.throws(()=>changeDimension(p,"3D Solid"));
});

test("native brick positive rectangular geometry uses separate translations-only domain",()=>{
  const p=makeExample();p.dimensionality="3D Solid";
  p.nodes=[];p.beams=[];p.sections=[];p.supports=[];p.cases=[];
  for(const z of [0,1]) for(const [x,y] of [[0,0],[2,0],[2,3],[0,3]]) p.nodes.push({name:"N"+(p.nodes.length+1),coordinates:[x,y,z]});
  p.solid_materials=[{name:"Concrete",e_mod:30000,poisson:0.2}];
  p.bricks=[{name:"B",material:"Concrete",nodes:p.nodes.map(n=>n.name)}];
  p.supports=[{node:"N1",dofs:[true,true,true]}];
  p.cases=[{name:"D",loads:[{node:"N8",values:[0,0,-2]}]}];
  validateProject(p);
  assert.deepEqual(dofLabels(p.dimensionality),["UX","UY","UZ"]);
  assert.deepEqual(loadLabels(p.dimensionality),["FX","FY","FZ"]);
  assert.equal(viewModel(p).elements[0].type,"stdBrick");
  const inverted=structuredClone(p);inverted.bricks![0].nodes=[...p.bricks[0].nodes].reverse();
  assert.throws(()=>validateProject(inverted));
  const warped=structuredClone(p);warped.nodes[6].coordinates[0]=1;
  assert.throws(()=>validateProject(warped));
  assert.throws(()=>applyDrawing(p,{coordinates:[0,0,0]},{coordinates:[0,1,0]},"S"));
});

test("a native solid JSON document survives the ordinary Studio round trip", async()=>{
  const {parseProjectFile,serializeProjectFile,makeDocument}=await import("../src/projectDocument");
  const p=makeExample();p.dimensionality="3D Solid";
  p.sections=[];p.beams=[];p.nodes=[];p.supports=[];p.cases=[];
  p.solid_materials=[{name:"M",e_mod:10,poisson:0.25}];
  assert.deepEqual(parseProjectFile(serializeProjectFile(makeDocument(p))).document.project,p);
});
