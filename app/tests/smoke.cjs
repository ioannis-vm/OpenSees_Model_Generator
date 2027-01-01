const { chromium } = require("playwright");
const fs = require("node:fs/promises");
const os = require("node:os");
const path = require("node:path");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: process.env.OSMG_CHROMIUM_ARGS
      ? JSON.parse(process.env.OSMG_CHROMIUM_ARGS)
      : undefined,
  });
  const temp = await fs.mkdtemp(path.join(os.tmpdir(), "osmg-studio-test-"));
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
    acceptDownloads: true,
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") console.log("console error:", m.text());
  });
  await page.goto(process.env.OSMG_STUDIO_URL || "http://127.0.0.1:8765/");
  await page.getByRole("button", { name: "Run analysis" }).waitFor();
  await page.locator("canvas").waitFor();
  await page.getByRole("button", { name: "Run analysis" }).click();
  await page.getByText(/Analysis completed/).waitFor({ timeout: 90000 });
  const step = page.getByLabel("Recorded step");
  assert.equal(await step.inputValue(), "3");
  let inspector = await page.locator(".inspector").innerText();
  assert.ok(inspector.includes("0.0225"), inspector);
  await step.selectOption("0");
  inspector = await page.locator(".inspector").innerText();
  assert.ok(inspector.includes("0.005625"), inspector);
  await step.selectOption("3");
  await page.screenshot({ path: path.join(temp, "results.png") });
  await page.getByRole("button", { name: "Reactions", exact: true }).click();
  assert.match(await page.locator(".editor").innerText(), /-20000/);
  // Model-table context actions are real: right-click a node, go to its
  // existing load and edit the load value, invalidating old results.
  await page.getByRole("button", { name: /Nodes 2/ }).click();
  await page.getByLabel("Node N2 name").click({ button: "right" });
  await page.screenshot({ path: path.join(temp, "context-menu.png") });
  await page.getByRole("menuitem", { name: "Edit nodal load" }).click();
  await page.getByLabel("N2 FX").fill("");
  await page.getByLabel("N2 FX").press("Tab");
  assert.equal(await page.getByLabel("N2 FX").inputValue(), "20000");
  assert.match(
    await page.getByRole("alert").innerText(),
    /Previous value retained/,
  );
  await page.getByRole("button", { name: "Dismiss warning" }).click();
  await page.getByLabel("N2 FX").fill("10000");
  await page.getByRole("button", { name: "Run analysis" }).click();
  await page.getByText(/Analysis completed/).waitFor({ timeout: 90000 });
  inspector = await page.locator(".inspector").innerText();
  assert.ok(inspector.includes("0.01125"), inspector);
  const downloaded = page.waitForEvent("download");
  await page.getByRole("button", { name: "Save JSON" }).click();
  const file = await downloaded;
  const saved = path.join(temp, "saved.osmg.json");
  await file.saveAs(saved);
  const model = JSON.parse(await fs.readFile(saved, "utf8"));
  assert.equal(model.format, "osmg-studio");
  assert.equal(model.version, 1);
  assert.equal(model.project.cases[0].loads[0].values[0], 10000);
  assert.deepEqual(model.analysis, { caseName: "WIND", steps: 4 });
  assert.equal(
    await page.getByLabel("Project save state").innerText(),
    "No unsaved changes",
  );
  await page.getByRole("button", { name: /Load cases/ }).click();
  await page.getByLabel("N2 FX").fill("15000");
  await page.getByLabel("N2 FX").press("Tab");
  assert.match(
    await page.getByLabel("Project save state").innerText(),
    /Unsaved changes/,
  );
  // Refuse to replace an unsaved document, then confirm undo/redo restores
  // the saved revision precisely and invalidates stale results.
  page.once("dialog", (d) => void d.dismiss());
  await page.getByRole("button", { name: "Example", exact: true }).click();
  assert.equal(await page.getByLabel("N2 FX").inputValue(), "15000");
  await page.getByRole("button", { name: "Undo model edit" }).click();
  assert.equal(await page.getByLabel("N2 FX").inputValue(), "10000");
  assert.equal(
    await page.getByLabel("Project save state").innerText(),
    "No unsaved changes",
  );
  await page.getByRole("button", { name: "Redo model edit" }).click();
  assert.equal(await page.getByLabel("N2 FX").inputValue(), "15000");
  await page.locator(".editor-head h2").click();
  await page.keyboard.press("Control+z");
  assert.equal(await page.getByLabel("N2 FX").inputValue(), "10000");
  // The old result is invalid after undo or redo.
  await page.getByRole("button", { name: /Results 0/ }).click();
  assert.match(
    await page.locator(".editor").innerText(),
    /No analysis results/,
  );
  await page.screenshot({ path: path.join(temp, "undo-redo.png") });
  // Unsupported version must leave the current project intact.
  const futurePath = path.join(temp, "future.osmg.json");
  await fs.writeFile(futurePath, JSON.stringify({ ...model, version: 999 }));
  await page.locator("input[type=file]").setInputFiles(futurePath);
  assert.match(
    await page.getByRole("alert").innerText(),
    /Unsupported OSMG Studio project version/,
  );
  await page.getByRole("button", { name: "Dismiss warning" }).click();
  // Original bare-model JSON is a supported legacy import.
  const legacyPath = path.join(temp, "legacy.osmg.json");
  await fs.writeFile(legacyPath, JSON.stringify(model.project));
  await page.locator("input[type=file]").setInputFiles(legacyPath);
  await page.getByText(/Legacy model opened/).waitFor();
  await page.getByRole("button", { name: /Load cases/ }).click();
  assert.equal(await page.getByLabel("N2 FX").inputValue(), "10000");
  assert.equal(
    await page.getByRole("button", { name: "Undo model edit" }).isDisabled(),
    true,
  );
  // Confirm dependency-aware deletion is blocked via the context menu.
  await page.getByRole("button", { name: /Nodes 2/ }).click();
  await page.getByLabel("Node N2 name").click({ button: "right" });
  await page.getByRole("menuitem", { name: "Delete object" }).click();
  assert.match(await page.getByRole("alert").innerText(), /Remove members/);
  await page.getByRole("button", { name: "Example", exact: true }).click();
  await page.locator("input[type=file]").setInputFiles(saved);
  await page.getByText("Model opened", { exact: true }).waitFor();
  await page.getByRole("button", { name: /Load cases/ }).click();
  assert.equal(await page.getByLabel("N2 FX").inputValue(), "10000");
  // Exercise 3D frame conversion with all 6 DOFs and actual backend solve.
  await page.getByRole("button", { name: "Example", exact: true }).click();
  await page.getByLabel("Dimensionality").selectOption("3D Frame");
  await page.getByRole("button", { name: "Run analysis" }).click();
  await page.getByText(/Analysis completed/).waitFor({ timeout: 90000 });
  assert.match(await page.locator(".editor").innerText(), /0.0225/);
  await page.screenshot({ path: path.join(temp, "3d-results.png") });
  // A true 3D work-plane offset must not snap to the projected XY image
  // of an existing node at another elevation.
  await page.getByLabel("Drawing work plane").selectOption("XY");
  await page.getByLabel("Work plane offset").fill("5");
  await page.getByLabel("Work plane offset").press("Tab");
  await page.getByRole("button", { name: "⊙ Node", exact: true }).click();
  await page.getByText("PLACE NODE", { exact: true }).waitFor();
  const planeCanvas = page.getByLabel("Interactive structural model");
  await page.waitForFunction(() => document.body.innerText.includes("CAD"));
  let b3 = await planeCanvas.boundingBox();
  await planeCanvas.click({ position: { x: b3.width / 2, y: b3.height / 2 } });
  await page.getByLabel("N3 Z").waitFor();
  assert.equal(await page.getByLabel("N3 Z").inputValue(), "5");
  await page.screenshot({ path: path.join(temp, "3d-work-plane.png") });
  await page.getByRole("button", { name: "Undo model edit" }).click();
  assert.equal(await page.getByLabel("N3 Z").count(), 0);
  // Draw a connected branch in the YZ plane through the true midpoint.
  await page.getByLabel("Drawing work plane").selectOption("YZ");
  await page.getByLabel("Work plane offset").fill("0");
  await page.getByLabel("Work plane offset").press("Tab");
  await page.getByRole("button", { name: "╱ Member", exact: true }).click();
  await page.getByText("BEAM START", { exact: true }).waitFor();
  b3 = await planeCanvas.boundingBox();
  await planeCanvas.click({ position: { x: b3.width / 2, y: b3.height / 2 } });
  await page.getByLabel("Member length").waitFor();
  b3 = await planeCanvas.boundingBox();
  await page.mouse.move(
    b3.x + b3.width / 2 + b3.height * 0.42,
    b3.y + b3.height / 2,
  );
  await page.getByLabel("Member length").fill("2");
  await page.getByLabel("Member length").press("Enter");
  await page.getByText(/Connected midpoint split/).waitFor();
  await page.getByRole("button", { name: /Nodes 4/ }).click();
  assert.equal(await page.getByLabel("N4 Y").inputValue(), "2");
  assert.equal(await page.getByLabel("N4 Z").inputValue(), "1.5");
  await page.getByRole("button", { name: "Run analysis" }).click();
  await page.getByText(/Analysis completed/).waitFor({ timeout: 90000 });
  assert.match(await page.locator(".editor").innerText(), /0.0225/);
  await page.screenshot({ path: path.join(temp, "3d-drawn-results.png") });
  // Desktop menu dialogs are transactional. Cancel changes neither case
  // nor step settings; OK commits an explicitly chosen value.
  page.once("dialog", (d) => void d.accept());
  await page.getByRole("button", { name: "Example", exact: true }).click();
  await page.getByRole("menuitem", { name: "Analysis", exact: true }).click();
  await page.getByRole("menuitem", { name: "Analysis options…" }).click();
  await page.getByLabel("Number of steps").fill("8");
  await page.screenshot({ path: path.join(temp, "analysis-dialog.png") });
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  assert.equal(await page.getByLabel("Static load steps").inputValue(), "4");
  assert.equal(
    await page.getByRole("button", { name: "Undo model edit" }).isDisabled(),
    true,
  );
  await page.getByRole("menuitem", { name: "Analysis", exact: true }).click();
  await page.getByRole("menuitem", { name: "Analysis options…" }).click();
  await page.getByLabel("Number of steps").fill("3");
  await page.getByRole("button", { name: "OK", exact: true }).click();
  await page.waitForFunction(
    () =>
      document.querySelector('[aria-label="Static load steps"]').value === "3",
  );
  assert.equal(await page.getByLabel("Static load steps").inputValue(), "3");
  assert.equal(
    await page.getByRole("button", { name: "Undo model edit" }).isDisabled(),
    true,
  );
  assert.equal(
    await page.getByLabel("Project save state").innerText(),
    "No unsaved changes",
  );
  await page.getByRole("menuitem", { name: "Define", exact: true }).click();
  await page.getByRole("menuitem", { name: "Load cases…" }).click();
  await page.getByLabel("Load case", { exact: true }).selectOption("");
  await page.getByLabel("Case name", { exact: true }).fill("TEST");
  await page.getByRole("button", { name: "OK", exact: true }).click();
  assert.equal(await page.getByLabel("Analysis case").inputValue(), "TEST");
  await page.getByLabel("Analysis case").selectOption("WIND");

  // The default 3 m cantilever is centered in the 2D XZ view. Draw a
  // horizontal 2 m member from its midpoint, using midpoint snap and
  // typed length. A real connected split must create N3/N4 and B1/B2/B3.
  await page.getByRole("menuitem", { name: "Draw", exact: true }).click();
  await page.screenshot({ path: path.join(temp, "draw-menu.png") });
  await page
    .getByRole("menuitemcheckbox", { name: "Draw member", exact: true })
    .click();
  await page.getByText("BEAM START", { exact: true }).waitFor();
  await page.getByRole("menuitem", { name: "Options", exact: true }).click();
  await page
    .getByRole("menuitemcheckbox", { name: "Orthogonal drawing" })
    .click();
  assert.equal(
    await page.getByLabel("Ortho", { exact: true }).isChecked(),
    true,
  );
  const drawingCanvas = page.getByLabel("Interactive structural model");
  let rect = await drawingCanvas.boundingBox();
  await drawingCanvas.click({
    position: { x: rect.width / 2, y: rect.height / 2 },
  });
  await page.getByLabel("Member length").waitFor();
  rect = await drawingCanvas.boundingBox();
  await page.mouse.move(
    rect.x + rect.width / 2 + rect.height * 0.42,
    rect.y + rect.height / 2,
  );
  await page.getByLabel("Member length").fill("2");
  await page.screenshot({ path: path.join(temp, "drawing-preview.png") });
  await page.getByLabel("Member length").press("Enter");
  await page.getByText(/Connected midpoint split/).waitFor();
  const capture = page.waitForEvent("download");
  await page.getByRole("button", { name: "Save JSON" }).click();
  const drawnFile = await capture;
  const drawnPath = path.join(temp, "drawn.osmg.json");
  await drawnFile.saveAs(drawnPath);
  const drawnFileJson = JSON.parse(await fs.readFile(drawnPath, "utf8"));
  const drawn = drawnFileJson.project;
  assert.deepEqual(drawnFileJson.analysis, { caseName: "WIND", steps: 3 });
  assert.equal(drawn.nodes.length, 4);
  assert.equal(drawn.beams.length, 3);
  assert.deepEqual(
    drawn.nodes.find((n) => n.name === "N3").coordinates,
    [0, 1.5],
  );
  assert.deepEqual(
    drawn.nodes.find((n) => n.name === "N4").coordinates,
    [2, 1.5],
  );
  assert.deepEqual(
    drawn.beams.map((b) => [b.start, b.end]),
    [
      ["N1", "N3"],
      ["N3", "N2"],
      ["N3", "N4"],
    ],
  );
  await page.getByRole("button", { name: "Run analysis" }).click();
  await page.getByText(/Analysis completed/).waitFor({ timeout: 90000 });
  assert.match(await page.locator(".editor").innerText(), /0.0225/);
  await page.screenshot({ path: path.join(temp, "drawn-model-results.png") });
  // Solve a real uniform member load together with the example tip load.
  // Euler-Bernoulli: PL^3/(3EI) + wL^4/(8EI) = 0.02503125 m.
  await page.getByRole("button", { name: "Example", exact: true }).click();
  await page.getByRole("button", { name: /Load cases/ }).click();
  await page
    .getByRole("button", { name: "+ Uniform member load", exact: true })
    .click();
  await page.getByLabel("B1 UDL X row 1").fill("2000");
  await page.getByLabel("B1 UDL X row 1").press("Tab");
  await page.getByRole("button", { name: "Run analysis" }).click();
  await page.getByText(/Analysis completed/).waitFor({ timeout: 90000 });
  await page.getByRole("button", { name: "Member end actions" }).click();
  assert.match(
    await page.locator(".editor").innerText(),
    /NOT section-force sign convention/,
  );
  await page.locator(".provenance summary").click();
  const captureAnalysis = page.waitForEvent("download");
  await page
    .getByRole("button", { name: "Analysis JSON", exact: true })
    .click();
  const nativePath = path.join(temp, "uniform-load.osmg-analysis.json");
  await (await captureAnalysis).saveAs(nativePath);
  const record = JSON.parse(await fs.readFile(nativePath, "utf8"));
  assert.equal(record.format, "osmg-studio-analysis");
  assert.deepEqual(record.request.cases[0].member_loads, [
    { member: "B1", coordinate_system: "global", values: [2000, 0] },
  ]);
  const final = record.response.steps.at(-1);
  assert.ok(Math.abs(final.displacements.N2[0] - 0.02503125) < 1e-7);
  assert.ok(Math.abs(final.reactions.N1[0] + 26000) < 1e-5);
  assert.ok(Math.abs(Math.abs(final.member_forces.B1.i.Fy) - 26000) < 1e-5);
  assert.ok(Math.abs(Math.abs(final.member_forces.B1.i.Mz) - 69000) < 1e-4);
  assert.equal(record.response.provenance.status, "succeeded");
  assert.match(record.response.provenance.input_sha256, /^[a-f0-9]{64}$/);
  const exported = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export CSV", exact: true }).click();
  const csvPath = path.join(temp, "uniform-load-member-end-actions.csv");
  await (await exported).saveAs(csvPath);
  const csv = await fs.readFile(csvPath, "utf8");
  assert.ok(csv.includes(record.response.provenance.input_sha256));
  assert.ok(csv.includes("Native local nodal-end resisting actions"));
  await page.screenshot({ path: path.join(temp, "member-end-actions.png") });
  // Combination definitions are model-only, explicitly entered factors.
  // Cancel leaves them unchanged; rename updates references atomically.
  await page.getByRole("menuitem", { name: "Define", exact: true }).click();
  await page.getByRole("menuitem", { name: "Load combinations…" }).click();
  assert.equal(await page.getByLabel("Factor WIND").inputValue(), "");
  await page.getByLabel("Factor WIND").fill("1.25");
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  assert.match(
    await page.locator(".editor").innerText(),
    /No combinations defined yet/,
  );
  await page.getByRole("menuitem", { name: "Define", exact: true }).click();
  await page.getByRole("menuitem", { name: "Load combinations…" }).click();
  await page.getByLabel("Combination name").fill("PROJECT-1");
  await page.getByLabel("Factor WIND").fill("0");
  await page.getByRole("button", { name: "OK", exact: true }).click();
  assert.match(await page.getByRole("alert").innerText(), /nonzero/);
  await page.getByLabel("Factor WIND").fill("1.25");
  await page.getByLabel("Factor GRAVITY").fill("-0.3");
  await page.screenshot({ path: path.join(temp, "combination-dialog.png") });
  await page.getByRole("button", { name: "OK", exact: true }).click();
  assert.match(await page.locator(".editor").innerText(), /1.25 × WIND/);
  await page.getByRole("button", { name: /Load cases/ }).click();
  await page.getByLabel("Active case name").fill("WIND-X");
  await page.getByLabel("Active case name").press("Tab");
  await page.getByRole("button", { name: "Delete case", exact: true }).click();
  assert.match(
    await page.getByRole("alert").innerText(),
    /load combinations first/,
  );
  await page.getByRole("button", { name: "Dismiss warning" }).click();
  await page.getByRole("button", { name: /Load combinations/ }).click();
  assert.match(await page.locator(".editor").innerText(), /1.25 × WIND-X/);
  await page.getByRole("button", { name: "Undo model edit" }).click();
  assert.match(await page.locator(".editor").innerText(), /1.25 × WIND/);
  await page.getByRole("button", { name: "Redo model edit" }).click();
  assert.match(await page.locator(".editor").innerText(), /1.25 × WIND-X/);
  await page.getByLabel("Analysis case").selectOption("WIND-X");
  const combinationDownload = page.waitForEvent("download");
  await page.getByRole("button", { name: "Save JSON" }).click();
  const combinationPath = path.join(temp, "project-combinations.osmg.json");
  await (await combinationDownload).saveAs(combinationPath);
  const combinationFile = JSON.parse(
    await fs.readFile(combinationPath, "utf8"),
  );
  assert.deepEqual(combinationFile.project.combinations, [
    { name: "PROJECT-1", factors: { "WIND-X": 1.25, GRAVITY: -0.3 } },
  ]);
  await page.screenshot({ path: path.join(temp, "model-combinations.png") });
  // Draft parity: model-only files with omitted/empty collections and no cases
  // must open without adding a fictitious execution case.
  const draftPath = path.join(temp, "empty-draft.json");
  await fs.writeFile(
    draftPath,
    JSON.stringify({
      name: "Empty model draft",
      dimensionality: "3D Frame",
      units: "N-m",
    }),
  );
  await page.locator("input[type=file]").setInputFiles(draftPath);
  await page.getByText(/Legacy model opened/).waitFor();
  assert.equal(
    await page.getByRole("button", { name: "Run analysis" }).isDisabled(),
    true,
  );
  await page.getByRole("button", { name: /Load cases 0/ }).click();
  assert.match(
    await page.locator(".editor").innerText(),
    /No load cases defined/,
  );
  const draftDownload = page.waitForEvent("download");
  await page.getByRole("button", { name: "Save JSON" }).click();
  const savedDraft = path.join(temp, "saved-draft.osmg.json");
  await (await draftDownload).saveAs(savedDraft);
  const emptyProject = JSON.parse(await fs.readFile(savedDraft, "utf8"));
  assert.deepEqual(emptyProject.project.cases, []);
  assert.equal(emptyProject.analysis.caseName, "");
  await page.screenshot({ path: path.join(temp, "empty-draft.png") });
  const health = await (
    await page.request.get(new URL("/api/health", page.url()).href)
  ).json();
  await page.getByRole("button", { name: "Versions", exact: true }).click();
  if (health.project_store !== "enabled") {
    await page
      .getByText("Project store is not configured", { exact: true })
      .waitFor();
    await page.screenshot({
      path: path.join(temp, "version-store-disabled.png"),
    });
  } else await page.getByLabel("New project ID").waitFor();
  await page.getByRole("button", { name: "Close version history" }).click();

  console.log(
    "Browser smoke test: real API solve 2D cantilever 0.0225 m; quarter-step 0.005625 m; reaction -20000 N; edit load and re-solve 0.01125 m; JSON save/load; dependent deletion blocked; 3D solve; menu dialogs; typed-length midpoint drawing; connected-model solve; native member demands and provenance exports; model-only combination definitions, rename/delete safety; page errors",
    errors,
  );
  await browser.close();
  assert.deepEqual(errors, []);
  console.log("Smoke-test artifacts:", temp);
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
