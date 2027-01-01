import { test } from "node:test";
import assert from "node:assert/strict";
import {
  applyDrawing,
  makeExample,
  changeDimension,
  validateProject,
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
